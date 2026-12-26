//! Muse Glimmer 1.5, as `rapidtt/formats/glimmer.py` writes and reads it.

use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;

use super::{joined, Builder, ChatFormat, Input, ModelFamily, Opening, Piece, Prompt};
use crate::error::{bad, EncodingError};
use crate::pyjson;
use crate::reply::{
    drain_marked, grammar_fields, held, unfinished, Grammar, Mark, Marked, ReplyBuffer, Sink,
    TextArguments,
};
use crate::request::{
    check_final, effort_level, thinking_mode, Block, ChatRequest, Message, Role, ThinkingMode,
    ToolCall, ToolDefinition,
};

const BOS: &str = "<|begin_of_text|>";
const END: &str = "<|end_of_text|>";
const EOM: &str = "<|eom|>";
const EOT: &str = "<|eot|>";
const START: &str = "<|start|>";
const MESSAGE: &str = "<|message|>";
const PATCH: &str = "<|patch|>";

const LEVELS: [(&str, &str); 7] = [
    ("none", "low"),
    ("minimal", "low"),
    ("low", "low"),
    ("medium", "medium"),
    ("high", "high"),
    ("xhigh", "xhigh"),
    ("max", "xhigh"),
];
const CUTOFF: &str = "2026-02-28";

const CALL_FORMAT: &str = r#"In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
// Tool metadata
{"name": "", "description": ""}
// Function schemas"#;

const CALL_EXAMPLES: &str = r#"

Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message."#;

#[derive(Clone, Debug, Default)]
pub struct GlimmerFormat {
    /// The date the system message states; today (UTC) when `None`.
    pub current_date: Option<String>,
}

/// Returns text of others, which cannot spell a control token or the place of an image.
fn esc(value: &str) -> String {
    value
        .replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn header(value: &str) -> String {
    esc(value).replace(['\r', '\n'], " ")
}

fn attribute(value: &str) -> String {
    header(value)
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

fn today() -> String {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    civil_date(seconds / 86_400)
}

/// Returns the ISO date of a day counted from 1970-01-01.
fn civil_date(days: u64) -> String {
    // Howard Hinnant's civil_from_days, for dates after the epoch.
    let z = days + 719_468;
    let era = z / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + u64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

/// Returns the line of one tool.
fn function_line(tool: &ToolDefinition) -> String {
    let description = tool.description().unwrap_or("");
    let head = format!(
        "\n{{\"name\": {}, \"description\": ",
        esc(&pyjson::dumps_str(tool.name()))
    );
    if tool
        .function
        .get("defer_loading")
        .is_some_and(pyjson::truthy)
    {
        let note = format!("{description} [deferred: use tool_search to load full schema]");
        return head + &esc(&pyjson::dumps_str(&note)) + ", \"defer_loading\": true}";
    }
    let parameters = match tool.parameters().filter(|p| pyjson::truthy(p)) {
        None => {
            r#"{"type": "object", "properties": {}, "additionalProperties": false}"#.to_string()
        }
        Some(Value::Object(map)) if !map.contains_key("additionalProperties") => {
            let mut text = pyjson::dumps(&Value::Object(map.clone()));
            text.pop();
            text + ", \"additionalProperties\": false}"
        }
        Some(other) => pyjson::dumps(other),
    };
    format!(
        "{head}{}, \"parameters\": {}}}",
        esc(&pyjson::dumps_str(description)),
        esc(&parameters)
    )
}

fn recipients(tools: Option<&[ToolDefinition]>) -> String {
    let mut names = vec!["self".to_string(), "commentary".to_string()];
    let mut text = String::from(
        "Use the appropriate recipient for each message:\n\n\
         - \"self\": private reasoning and tool planning.\n\
         - \"commentary\": user-visible intermediate updates while the assistant will continue working, \
         including messages sent to the user before or between tool calls.\n",
    );
    if let Some(tools) = tools {
        names.push(format!("[func_name] (e.g., {})", header(tools[0].name())));
        text += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    text += "- \"user\": messages that end the assistant turn, such as a completed response or \
             clarification question that waits for the user's reply; do not use for pre-tool updates \
             or partial responses.\n";
    names.push("user".to_string());
    let listed: Vec<String> = names.iter().map(|n| format!("\"{n}\"")).collect();
    format!("{text}\n# Valid recipients: {}.", listed.join(", "))
}

fn system_message(
    instructions: &str,
    tools: Option<&[ToolDefinition]>,
    schema: Option<&Value>,
    effort: &str,
    date: &str,
    cutoff: &str,
) -> String {
    let mut instructions = instructions.to_string();
    for (word, ours) in [
        ("Reasoning effort", "Reasoning strength"),
        ("Reasoning Effort", "Reasoning Strength"),
        ("reasoning effort", "reasoning strength"),
        ("REASONING EFFORT", "REASONING STRENGTH"),
    ] {
        instructions = instructions.replace(word, ours);
    }
    let mut parts = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs"
            .to_string(),
        format!("Knowledge cutoff: {cutoff}."),
    ];
    if !date.is_empty() {
        parts.push(format!("Current date: {date}."));
    }
    let stated = instructions.to_lowercase().contains("reasoning strength:");
    if !instructions.is_empty() {
        parts.push(instructions);
    }
    if let Some(tools) = tools {
        let lines: String = tools.iter().map(function_line).collect();
        parts.push(format!("{CALL_FORMAT}{lines}{CALL_EXAMPLES}"));
    }
    if let Some(schema) = schema {
        parts.push(format!(
            "In your final response to the user's latest message the output must adhere to the \
             following json schema: {}",
            esc(&pyjson::dumps(schema))
        ));
    }
    if !stated {
        let strength = match effort {
            "low" => 8,
            "medium" => 32,
            "high" => 256,
            _ => 512,
        };
        parts.push(format!("Reasoning strength: {strength}."));
    }
    parts.push(recipients(tools));
    parts.join("\n\n")
}

/// Returns the recipient and body of the message that calls a tool.
fn call_message(call: &ToolCall) -> Vec<Piece> {
    let name = &call.function.name;
    let mut body = format!(
        "<atem:function_calls>\n<atem:invoke name=\"{}\">\n",
        attribute(name)
    );
    for (key, value) in call.arguments_object() {
        let text = match &value {
            Value::String(s) => s.clone(),
            Value::Null => "null".into(),
            Value::Bool(b) => b.to_string(),
            Value::Number(n) => pyjson::number(n),
            other => pyjson::dumps(other),
        };
        body += &format!(
            "<atem:parameter name=\"{}\">{}</atem:parameter>\n",
            attribute(&key),
            esc(&text)
        );
    }
    body += "</atem:invoke>\n</atem:function_calls>";
    vec![
        Piece::Text(format!(" to={}", header(name))),
        Piece::Control(MESSAGE),
        Piece::Text(body),
    ]
}

/// Writes an assistant turn; returns the recipient of a message that stays open to be extended.
fn turn(
    b: &mut Builder,
    m: &Message,
    extend: bool,
    more: bool,
) -> Result<Option<&'static str>, EncodingError> {
    let reasoning = esc(m.reasoning.as_deref().unwrap_or(""));
    let text = esc(&m.text(""));
    let message = |to: &str, body: &str| {
        vec![
            Piece::Text(format!(" to={to}")),
            Piece::Control(MESSAGE),
            Piece::Text(body.to_string()),
        ]
    };
    let mut sent = Vec::new();
    if !reasoning.is_empty() {
        sent.push(message("self", &reasoning));
    }
    let calls = !m.tool_calls.is_empty();
    let answers = !text.is_empty() || reasoning.is_empty();
    if calls {
        if extend {
            return bad("a message with tool calls is complete and cannot be extended");
        }
        if !text.is_empty() {
            sent.push(message("commentary", &text));
        }
        sent.extend(m.tool_calls.iter().map(call_message));
    } else if answers {
        sent.push(message("user", &text));
    }
    b.control(START);
    b.text("assistant");
    let count = sent.len();
    for (i, pieces) in sent.into_iter().enumerate() {
        b.pieces.extend(pieces);
        if i + 1 < count {
            b.control(EOM);
            b.control(START);
            b.text("assistant");
        }
    }
    if extend {
        return Ok(Some(if answers { "user" } else { "self" }));
    }
    let whole = if calls { !more } else { answers };
    b.control(if whole { EOT } else { EOM });
    Ok(None)
}

fn content(b: &mut Builder, blocks: &[Block]) {
    for block in blocks {
        match block {
            Block::Text(t) => b.text(esc(t)),
            Block::Image(image) => {
                b.control(PATCH);
                b.images.push(image.clone());
            }
        }
    }
}

impl ChatFormat for GlimmerFormat {
    fn family(&self) -> ModelFamily {
        ModelFamily::Glimmer
    }

    fn render(&self, req: &ChatRequest) -> Result<Prompt, EncodingError> {
        let input = Input::read(req, &["current_date", "cutoff_date"])?;
        let kw = &input.options.kwargs;
        let given = input.options.effort.as_ref();
        let mut thinking = thinking_mode(kw, given, ThinkingMode::Thinking)?.is_thinking();
        let effort = given
            .map(|e| effort_level(e, &LEVELS))
            .transpose()?
            .unwrap_or("xhigh");
        let extend = input.options.extend;
        let mut messages: &[Message] = &input.conversation.messages;
        check_final(messages, extend)?;
        let tools = input.tools.as_deref();

        let first = match messages.first() {
            Some(m) if matches!(m.role, Role::System | Role::Developer) => {
                messages = &messages[1..];
                esc(&m.text(""))
            }
            _ => String::new(),
        };
        let stated = |key: &str| {
            kw.get(key)
                .filter(|v| pyjson::truthy(v))
                .map(pyjson::display)
        };
        let date = stated("current_date")
            .or_else(|| self.current_date.clone())
            .unwrap_or_else(today);
        let cutoff = stated("cutoff_date").unwrap_or_else(|| CUTOFF.to_string());

        let mut b = Builder::default();
        b.control(BOS);
        b.control(START);
        b.text("system");
        b.control(MESSAGE);
        let level = if thinking { effort } else { "low" };
        b.text(system_message(
            &first,
            tools,
            input.schema.as_ref(),
            level,
            &date,
            &cutoff,
        ));
        b.control(EOT);

        let mut names: HashMap<&str, &str> = HashMap::new();
        let mut to = None;
        for (i, m) in messages.iter().enumerate() {
            let last = i == messages.len() - 1;
            match m.role {
                Role::Assistant => {
                    names.extend(
                        m.tool_calls
                            .iter()
                            .filter_map(|c| Some((c.id.as_deref()?, c.function.name.as_str()))),
                    );
                    let more = !last && messages[i + 1].role == Role::Assistant;
                    to = turn(&mut b, m, extend && last, more)?;
                }
                Role::Tool => {
                    let id = m.tool_call_id.as_str();
                    let name = m
                        .name
                        .as_deref()
                        .filter(|n| !n.is_empty())
                        .unwrap_or_else(|| names.get(id).copied().unwrap_or(id));
                    if name.is_empty() {
                        return bad("a tool message needs the tool_call_id of a call");
                    }
                    b.control(START);
                    b.text(format!("tool {}", header(name)));
                    b.control(MESSAGE);
                    b.text(format!("<tool_output name=\"{}\">\n", attribute(name)));
                    content(&mut b, &m.content);
                    b.text("\n</tool_output>");
                    b.control(EOT);
                }
                role => {
                    b.control(START);
                    b.text(role.as_str());
                    b.control(MESSAGE);
                    content(&mut b, &m.content);
                    b.control(EOT);
                }
            }
        }

        let mut forced = None;
        if !extend {
            b.control(START);
            b.text("assistant");
            if let Some(name) = input.forced_call() {
                let mut pieces = Vec::new();
                if thinking {
                    pieces.extend([Piece::Control(START), Piece::Text("assistant".into())]);
                }
                let (recipient, block) = match &name {
                    Some(n) => (
                        header(n),
                        format!(
                            "<atem:function_calls>\n<atem:invoke name=\"{}\">\n",
                            attribute(n)
                        ),
                    ),
                    None => (
                        "tool".into(),
                        "<atem:function_calls>\n<atem:invoke name=\"".into(),
                    ),
                };
                pieces.extend([
                    Piece::Text(format!(" to={recipient}")),
                    Piece::Control(MESSAGE),
                    Piece::Text(block),
                ]);
                forced = Some(joined(&pieces));
                to = thinking.then_some("self");
            } else if !thinking && tools.is_none() {
                to = Some("user");
            }
            if let Some(to) = to {
                b.text(format!(" to={to}"));
                b.control(MESSAGE);
            }
        }
        thinking = thinking && to != Some("user");
        let opening = Opening {
            reasoning: thinking,
            to,
        };
        Ok(b.finish(self.family(), thinking, input.tools, forced, opening))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// Before `<|message|>`.
    Header,
    /// A message to the user, or of reasoning.
    Text,
    /// A message to a tool.
    Calls,
    Invoke,
    Value,
}

const BLOCK: &str = "<atem:function_calls>";
const BLOCK_END: &str = "</atem:function_calls>";
const INVOKE: &str = "<atem:invoke";
const INVOKE_END: &str = "</atem:invoke>";
const PARAMETER: &str = "<atem:parameter";
const PARAMETER_END: &str = "</atem:parameter>";

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Returns `name` of an open tag with that attribute, and the length of the tag.
fn named_tag<'a>(text: &'a str, tag: &str) -> Option<(&'a str, usize)> {
    let rest = text.strip_prefix(tag)?;
    if rest.chars().next().is_none_or(is_word) {
        return None;
    }
    let end = rest.find('>')?;
    let attributes = &rest[..end];
    if attributes.contains('<') {
        return None;
    }
    let name = attributes.match_indices("name=\"").find_map(|(at, key)| {
        if attributes[..at].chars().next_back().is_some_and(is_word) {
            return None;
        }
        let value = &attributes[at + key.len()..];
        value.find('"').filter(|&n| n > 0).map(|n| &value[..n])
    })?;
    Some((name, tag.len() + end + 1))
}

/// Returns whether text without `<|start|>` may still become a header.
fn may_be_header(text: &str) -> bool {
    let text = pyjson::lstrip(text);
    matches!(text, "" | "t" | "to") || text.strip_prefix("to=").is_some_and(is_recipient_tail)
}

/// Returns whether text is a recipient, or part of one, followed by white space only.
fn is_recipient_tail(text: &str) -> bool {
    let end = text
        .find(|c: char| pyjson::is_space(c) || c == '<')
        .unwrap_or(text.len());
    text[end..].chars().all(pyjson::is_space)
}

/// Returns where a header starts behind a text, where the model forgot the `<|eom|>`.
fn header_tail(before: Option<char>, text: &str) -> Option<usize> {
    let mut before = before;
    for (at, c) in text.char_indices() {
        let free = before.is_none_or(pyjson::is_space);
        before = Some(c);
        if !free || c != 't' {
            continue;
        }
        let tail = &text[at..];
        let long = |r: &str| {
            r.split(pyjson::is_space)
                .next()
                .unwrap_or("")
                .chars()
                .count()
                > 256
        };
        if matches!(tail, "t" | "to")
            || tail
                .strip_prefix("to=")
                .is_some_and(|r| is_recipient_tail(r) && !long(r))
        {
            return Some(at);
        }
    }
    None
}

/// Returns the recipient that `to=` names in a header.
fn recipient(header: &str) -> Option<&str> {
    header.match_indices("to=").find_map(|(at, key)| {
        if header[..at].chars().next_back().is_some_and(is_word) {
            return None;
        }
        let rest = &header[at + key.len()..];
        let end = rest
            .find(|c: char| pyjson::is_space(c) || c == '<')
            .unwrap_or(rest.len());
        (end > 0).then(|| &rest[..end])
    })
}

/// Undoes `html.escape()`.
fn unescape(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(at) = rest.find('&') {
        out += &rest[..at];
        rest = &rest[at..];
        let entity = rest.find(';').filter(|&n| n <= 10).and_then(|n| {
            let c = match &rest[1..n] {
                "amp" => '&',
                "lt" => '<',
                "gt" => '>',
                "quot" => '"',
                "apos" => '\'',
                code => {
                    let code = code.strip_prefix('#')?;
                    let number = match code.strip_prefix(['x', 'X']) {
                        Some(hex) => u32::from_str_radix(hex, 16).ok()?,
                        None => code.parse().ok()?,
                    };
                    char::from_u32(number)?
                }
            };
            Some((c, n + 1))
        });
        let (c, length) = entity.unwrap_or(('&', 1));
        out.push(c);
        rest = &rest[length..];
    }
    out + rest
}

struct Machine {
    sink: Sink,
    thinking: bool,
    tools: bool,
    args: TextArguments,
    state: State,
    to: String,
    /// Whether `<|start|>` came before the header; then only `<|message|>` ends it.
    framed: bool,
    /// Between this message and the last one of its kind.
    gap: &'static str,
    /// Last character of this message.
    last: Option<char>,
}

impl Machine {
    fn open(&mut self, to: &str) {
        self.to = to.to_string();
        let called = self.tools && !matches!(to, "self" | "commentary" | "user");
        self.state = if called { State::Calls } else { State::Text };
        self.gap = match to {
            "self" if self.sink.reasoned => "\n",
            "self" => "",
            _ if self.sink.answered => "\n\n",
            _ => "",
        };
        self.last = None;
    }

    fn say(&mut self, text: &str) {
        let Some(last) = text.chars().next_back() else {
            return;
        };
        self.last = Some(last);
        let private = self.to == "self";
        if !private || self.thinking {
            let text = format!("{}{text}", std::mem::take(&mut self.gap));
            if private {
                self.sink.reason(text);
            } else {
                self.sink.content(text);
            }
        }
    }

    /// The model sometimes writes the name of a tool twice, or something else after a dot.
    fn tool(&self, name: &str) -> String {
        let name = unescape(name);
        let Some((head, tail)) = name.split_once('.') else {
            return name;
        };
        let dotted = format!("{head}.");
        if self.args.has_tool(&name)
            || !self.args.has_tool(head)
            || tail != head && self.args.tool_names().any(|k| k.starts_with(&dotted))
        {
            return name;
        }
        head.to_string()
    }

    fn end_call(&mut self) {
        self.sink.args(self.args.close());
        self.sink.complete(true);
    }

    fn abort(&mut self) {
        if self.state == State::Value {
            let json = self.args.end("");
            self.sink.args(json);
        }
        self.end_call();
        self.sink.complete(false);
        self.sink.problem("incomplete tool call");
        self.state = State::Calls;
    }
}

impl Marked for Machine {
    const CONTROLS: &'static [&'static str] = &[BOS, END, EOM, EOT, START, MESSAGE, PATCH];

    fn state(&self) -> u8 {
        self.state as u8
    }

    fn step<'a>(&mut self, text: &'a str, mark: Mark) -> &'a str {
        let header_may_end = matches!(mark, Mark::Pending | Mark::Control(MESSAGE));
        match self.state {
            State::Header => {
                if !self.framed
                    && !pyjson::strip(text).is_empty()
                    && !(header_may_end && may_be_header(text))
                {
                    // An answer without a header.
                    self.open("user");
                }
                text
            }
            State::Text => {
                let tail = header_may_end
                    .then(|| header_tail(self.last, text))
                    .flatten();
                let end = tail.unwrap_or(text.len());
                self.say(&text[..end]);
                &text[end..]
            }
            State::Calls => {
                let text = pyjson::lstrip(text);
                if let Some(rest) = text
                    .strip_prefix(BLOCK)
                    .or_else(|| text.strip_prefix(BLOCK_END))
                {
                    return rest;
                }
                if let Some((name, length)) = named_tag(text, INVOKE) {
                    let name = self.tool(name);
                    self.sink.start(&name, None);
                    self.args.begin_call();
                    self.state = State::Invoke;
                    return &text[length..];
                }
                if !unfinished(text, &[BLOCK, BLOCK_END, INVOKE]) {
                    self.sink.problem("no call in a message to a tool");
                    self.open("user");
                }
                text
            }
            State::Invoke => {
                let text = pyjson::lstrip(text);
                if let Some(rest) = text.strip_prefix(INVOKE_END) {
                    self.end_call();
                    self.state = State::Calls;
                    return rest;
                }
                if let Some((key, length)) = named_tag(text, PARAMETER) {
                    let tool = self.sink.calls.last().map_or("", |c| c.name.as_str());
                    let json = self.args.start(tool, &unescape(key));
                    self.sink.args(json);
                    self.state = State::Value;
                    return &text[length..];
                }
                if !unfinished(text, &[INVOKE_END, PARAMETER]) {
                    self.abort();
                }
                text
            }
            State::Value => {
                if let Some(at) = text.find(PARAMETER_END) {
                    let json = self.args.end(&text[..at]);
                    self.sink.args(json);
                    self.state = State::Invoke;
                    return &text[at + PARAMETER_END.len()..];
                }
                let hold = if mark == Mark::Pending {
                    held(text, PARAMETER_END)
                } else {
                    0
                };
                let at = text.len() - hold;
                let json = self.args.push(&text[..at]);
                self.sink.args(json);
                &text[at..]
            }
        }
    }

    fn mark(&mut self, mark: Mark, left: &str) {
        match mark {
            Mark::Control(MESSAGE) if matches!(self.state, State::Header | State::Text) => {
                let to = recipient(left);
                if self.state == State::Header || to.is_some() {
                    self.open(to.unwrap_or("user"));
                } else {
                    self.say(left);
                }
            }
            Mark::End | Mark::Control(START | EOM | EOT | END) => {
                if matches!(self.state, State::Invoke | State::Value) {
                    self.abort();
                }
                self.state = State::Header;
                self.framed = mark == Mark::Control(START);
            }
            _ => {}
        }
    }
}

pub(crate) struct Parser {
    machine: Machine,
    buf: ReplyBuffer,
    finished: bool,
}

impl Parser {
    pub(crate) fn new(thinking: bool, tools: Option<&[ToolDefinition]>, opening: Opening) -> Self {
        let mut machine = Machine {
            sink: Sink::default(),
            thinking,
            tools: tools.is_some(),
            args: TextArguments::new(tools.unwrap_or_default()),
            state: State::Header,
            to: String::new(),
            framed: false,
            gap: "",
            last: None,
        };
        if let Some(to) = opening.to {
            machine.open(to);
        }
        Parser {
            machine,
            buf: ReplyBuffer::default(),
            finished: false,
        }
    }
}

impl Grammar for Parser {
    grammar_fields!(machine.sink);

    fn drain(&mut self, last: bool) {
        drain_marked(&mut self.machine, &mut self.buf, last);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn dates_are_civil() {
        assert_eq!(super::civil_date(0), "1970-01-01");
        assert_eq!(super::civil_date(20_813), "2026-12-26");
    }
}
