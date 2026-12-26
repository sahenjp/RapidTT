//! Mistral 5, as `rapidtt/formats/mistral5.py` writes and reads it.

use serde_json::{json, Value};

use super::{joined, Builder, ChatFormat, Input, ModelFamily, Opening, Piece, Prompt};
use crate::error::{bad, EncodingError};
use crate::pyjson;
use crate::reply::{drain_marked, grammar_fields, Grammar, Mark, Marked, ReplyBuffer, Sink};
use crate::request::{
    check_final, effort_level, in_call_order, thinking_mode, Answering, Block, ChatRequest,
    ImagePart, Message, Role, ThinkingMode, ToolCall, ToolDefinition,
};

const BOS: &str = "<s>";
const EOS: &str = "</s>";
const INST: &str = "[INST]";
const INST_END: &str = "[/INST]";
const TOOLS: &str = "[AVAILABLE_TOOLS]";
const TOOLS_END: &str = "[/AVAILABLE_TOOLS]";
const RESULT: &str = "[TOOL_RESULTS]";
const RESULT_END: &str = "[/TOOL_RESULTS]";
const CALL: &str = "[TOOL_CALLS]";
const IMAGE: &str = "[IMG]";
const SYSTEM: &str = "[SYSTEM_PROMPT]";
const SYSTEM_END: &str = "[/SYSTEM_PROMPT]";
const ARGS: &str = "[ARGS]";
const THINK: &str = "[THINK]";
const THINK_END: &str = "[/THINK]";
const SETTINGS: &str = "[MODEL_SETTINGS]";
const SETTINGS_END: &str = "[/MODEL_SETTINGS]";

const LEVELS: [(&str, &str); 7] = [
    ("none", "low"),
    ("minimal", "low"),
    ("low", "low"),
    ("medium", "high"),
    ("high", "high"),
    ("xhigh", "high"),
    ("max", "max"),
];

#[derive(Clone, Copy, Debug, Default)]
pub struct Mistral5Format;

enum Part {
    Block(Block),
    Reasoning(String),
}

/// A message after those of one author that follow each other were joined.
struct Turn {
    role: Role,
    parts: Vec<Part>,
    calls: Vec<ToolCall>,
    call_id: String,
}

impl Answering for Turn {
    fn role(&self) -> Role {
        self.role
    }

    fn call_id(&self) -> &str {
        &self.call_id
    }

    fn calls(&self) -> &[ToolCall] {
        &self.calls
    }
}

/// Joins consecutive user or assistant messages; texts that touch get an empty line between.
fn merged(messages: Vec<Message>) -> Vec<Turn> {
    let mut out: Vec<Turn> = Vec::new();
    for m in messages {
        let joins = matches!(m.role, Role::User | Role::Assistant);
        let again = joins && out.last().is_some_and(|t| t.role == m.role);
        if !again {
            out.push(Turn {
                role: m.role,
                parts: Vec::new(),
                calls: Vec::new(),
                call_id: m.tool_call_id,
            });
        }
        let turn = out.last_mut().expect("just pushed");
        if let Some(r) = m.reasoning.filter(|r| !r.is_empty()) {
            turn.parts.push(Part::Reasoning(r));
        }
        let mut gap = if again { "\n\n" } else { "" };
        for block in m.content {
            if let Block::Text(text) = &block {
                if text.is_empty() {
                    continue;
                }
                let joint = std::mem::take(&mut gap);
                if let Some(Part::Block(Block::Text(before))) = turn.parts.last_mut() {
                    before.push_str(joint);
                    before.push_str(text);
                    continue;
                }
            }
            turn.parts.push(Part::Block(block));
        }
        turn.calls.extend(m.tool_calls);
    }
    out
}

/// Returns the arguments as `json.dumps()` writes them; what is no JSON becomes a string.
fn arguments(call: &ToolCall) -> String {
    let given = &call.function.arguments;
    let text = if given.is_empty() { "{}" } else { given };
    match serde_json::from_str::<Value>(text) {
        Ok(value) => pyjson::dumps(&value),
        Err(_) => pyjson::dumps_str(given),
    }
}

fn tool_list(tools: &[ToolDefinition]) -> String {
    let list: Vec<Value> = tools
        .iter()
        .map(|t| {
            let parameters = t.parameters().filter(|p| pyjson::truthy(p)).cloned();
            json!({"type": "function", "function": {
                "name": t.name(),
                "description": t.description().unwrap_or(""),
                "parameters": parameters.unwrap_or_else(|| json!({})),
            }})
        })
        .collect();
    pyjson::dumps(&Value::Array(list))
}

fn settings(effort: &str, schema: Option<&Value>) -> String {
    let mut out = serde_json::Map::new();
    if let Some(schema) = schema {
        // What the release writes for `{"type": "json_object"}`.
        let schema = if *schema == json!({"type": "object"}) {
            json!({"anyOf": [{"type": "object"}, {"type": "array"}]})
        } else {
            schema.clone()
        };
        out.insert("json_schema".into(), schema);
    }
    out.insert("reasoning_effort".into(), Value::String(effort.into()));
    pyjson::dumps(&Value::Object(out))
}

fn part(b: &mut Builder, part: &Part, images: &mut Vec<ImagePart>) {
    match part {
        Part::Block(Block::Text(t)) => b.text(t.clone()),
        Part::Block(Block::Image(image)) => {
            b.control(IMAGE);
            images.push(image.clone());
        }
        Part::Reasoning(r) => {
            b.control(THINK);
            b.text(r.clone());
            b.control(THINK_END);
        }
    }
}

impl ChatFormat for Mistral5Format {
    fn family(&self) -> ModelFamily {
        ModelFamily::Mistral5
    }

    fn render(&self, req: &ChatRequest) -> Result<Prompt, EncodingError> {
        let input = Input::read(req, &[])?;
        let given = input.options.effort.as_ref();
        let thinking =
            thinking_mode(&input.options.kwargs, given, ThinkingMode::Thinking)?.is_thinking();
        let effort = match given {
            _ if !thinking => "low",
            Some(e) => effort_level(e, &LEVELS)?,
            None => "high",
        };
        let extend = input.options.extend;
        check_final(&input.conversation.messages, extend)?;

        let mut head = Vec::new();
        if let Some(tools) = &input.tools {
            head.extend([
                Piece::Control(TOOLS),
                Piece::Text(tool_list(tools)),
                Piece::Control(TOOLS_END),
            ]);
        }
        head.extend([
            Piece::Control(SETTINGS),
            Piece::Text(settings(effort, input.schema.as_ref())),
            Piece::Control(SETTINGS_END),
        ]);

        let turns = in_call_order(merged(input.conversation.messages.clone()));
        let mut b = Builder::default();
        let mut images = Vec::new();
        b.control(BOS);
        for (i, turn) in turns.iter().enumerate() {
            let (open, close) = match turn.role {
                Role::Assistant => {
                    let last = extend && i == turns.len() - 1;
                    if last && !turn.calls.is_empty() {
                        return bad("a message with tool calls is complete and cannot be extended");
                    }
                    match turn.parts.as_slice() {
                        [Part::Block(Block::Text(t))] if last => b.text(t.trim_end_matches(' ')),
                        parts => parts.iter().for_each(|p| part(&mut b, p, &mut images)),
                    }
                    for call in &turn.calls {
                        b.control(CALL);
                        b.text(call.function.name.clone());
                        b.control(ARGS);
                        b.text(arguments(call));
                    }
                    if !last {
                        b.control(EOS);
                    }
                    continue;
                }
                Role::System | Role::Developer => (SYSTEM, SYSTEM_END),
                Role::User => {
                    b.pieces.append(&mut head);
                    (INST, INST_END)
                }
                Role::Tool => (RESULT, RESULT_END),
            };
            b.control(open);
            let is_image = |p: &Part| matches!(p, Part::Block(Block::Image(_)));
            // A single image behind texts goes before them.
            let mut order: Vec<&Part> = turn.parts.iter().collect();
            if order.len() > 1 && order.iter().position(|p| is_image(p)) == Some(order.len() - 1) {
                order.rotate_right(1);
            }
            for p in order {
                part(&mut b, p, &mut images);
            }
            b.control(close);
        }
        b.images = images;

        let mut forced = None;
        let mut opened = false;
        if let Some(name) = input.forced_call().filter(|_| !extend) {
            let mut call = vec![Piece::Control(CALL)];
            if let Some(name) = name {
                call.extend([Piece::Text(name), Piece::Control(ARGS)]);
            }
            forced = Some(joined(&call));
            // Else the model could answer without reasoning, and the call never comes.
            if thinking {
                b.control(THINK);
                opened = true;
            }
        }
        let opening = Opening {
            reasoning: opened,
            to: None,
        };
        Ok(b.finish(self.family(), thinking, input.tools, forced, opening))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Reasoning,
    Content,
    /// Name of a call.
    Name,
    Args,
    /// Behind complete arguments.
    Tail,
}

/// Follows a JSON value as it is written.
///
/// What `feed` returns, with `end` behind it, is valid JSON, so a partial value still is one.
/// Text that is no JSON goes through unchanged.
#[derive(Default)]
struct Json {
    /// Read, but not returned yet.
    text: String,
    at: usize,
    open: Vec<u8>,
    string: bool,
    /// Whether the current or next string is a name in an object.
    key: bool,
    done: bool,
    broken: bool,
}

/// Returns how many bytes of a string body or closing quote start `text`; `None` inside an escape.
fn in_string(text: &[u8]) -> Option<usize> {
    match text {
        [b'"', ..] => Some(1),
        [b'\\', b'u', hex @ ..] => {
            (hex.len() >= 4 && hex[..4].iter().all(u8::is_ascii_hexdigit)).then_some(6)
        }
        [b'\\', next, ..] => Some(1 + utf8_length(*next)),
        [b'\\'] => None,
        _ => Some(
            text.iter()
                .position(|&c| c == b'"' || c == b'\\')
                .unwrap_or(text.len()),
        ),
    }
}

fn utf8_length(first: u8) -> usize {
    match first {
        0xf0.. => 4,
        0xe0.. => 3,
        0xc0.. => 2,
        _ => 1,
    }
}

fn is_scalar(text: &str) -> bool {
    matches!(text, "true" | "false" | "null")
        || serde_json::from_str::<serde::de::IgnoredAny>(text).is_ok()
            && text.starts_with(|c: char| c == '-' || c.is_ascii_digit())
}

impl Json {
    fn feed(&mut self, more: &str) -> String {
        self.text.push_str(more);
        let text = self.text.as_str();
        let (mut at, mut safe) = (self.at, 0);
        while at < text.len() && !self.done && !self.broken {
            let c = text[at..].chars().next().expect("at is a char boundary");
            if self.string {
                let Some(length) = in_string(&text.as_bytes()[at..]) else {
                    break;
                };
                at += length;
                self.string = c != '"';
                if !self.key {
                    safe = at;
                    self.done = !self.string && self.open.is_empty();
                }
            } else if pyjson::is_space(c) {
                at += c.len_utf8();
            } else if c == '"' {
                self.string = true;
                at += 1;
                if !self.key {
                    safe = at;
                }
            } else if c == '{' || c == '[' {
                self.open.push(if c == '[' { b']' } else { b'}' });
                self.key = c == '{';
                at += 1;
                safe = at;
            } else if c == '}' || c == ']' {
                self.broken = self.open.pop() != Some(c as u8);
                self.key = false;
                self.done = self.open.is_empty();
                at += 1;
                safe = at;
            } else if (c == ',' || c == ':') && !self.open.is_empty() {
                self.key = c == ',' && self.open.last() == Some(&b'}');
                at += 1;
            } else {
                let rest = &text[at..];
                let length = rest
                    .find(|c: char| pyjson::is_space(c) || "{}[],:\"".contains(c))
                    .unwrap_or(rest.len());
                let goes_on = length == rest.len();
                if length == 0 || !goes_on && !is_scalar(&rest[..length]) {
                    self.broken = true;
                }
                if length == 0 || goes_on {
                    break; // It may go on.
                }
                at += length;
                safe = at;
                self.done = self.open.is_empty();
            }
        }
        if self.broken {
            self.done = false;
            safe = text.len();
            at = safe;
        }
        self.at = at - safe;
        self.text.drain(..safe).collect()
    }

    /// Returns what closes the value.
    fn end(&self) -> String {
        if self.broken {
            return String::new();
        }
        let mut out = String::from(if self.string && !self.key { "\"" } else { "" });
        out.extend(self.open.iter().rev().map(|&c| c as char));
        out
    }
}

struct Machine {
    sink: Sink,
    thinking: bool,
    tools: bool,
    state: State,
    /// Between two pieces of reasoning.
    gap: &'static str,
    /// Whether there was only white space since the reasoning or the last call.
    blank: bool,
    json: Json,
}

impl Machine {
    fn begin(&mut self, name: &str) {
        self.sink.start(pyjson::strip(name), None);
        self.state = State::Args;
        self.json = Json::default();
    }

    /// Nothing more comes, and the arguments are not complete, or there are none.
    fn abort(&mut self) {
        let written = self
            .sink
            .calls
            .last()
            .is_some_and(|c| !c.arguments.is_empty());
        if written || !pyjson::strip(&self.json.text).is_empty() {
            self.sink.problem("incomplete arguments of a tool call");
        } else {
            self.sink.complete(true);
        }
        let rest = if written {
            self.json.end()
        } else {
            "{}".into()
        };
        self.sink.args(rest);
    }

    /// A control token that makes no sense where it stands is text.
    fn spell(&mut self, token: &str) {
        if self.state == State::Reasoning {
            if self.thinking {
                self.sink.reason(token);
            }
        } else {
            self.state = State::Content;
            self.blank = false;
            self.sink.content(token);
        }
    }
}

impl Marked for Machine {
    const CONTROLS: &'static [&'static str] = &[
        BOS,
        EOS,
        INST,
        INST_END,
        TOOLS,
        TOOLS_END,
        RESULT,
        RESULT_END,
        CALL,
        IMAGE,
        SYSTEM,
        SYSTEM_END,
        ARGS,
        THINK,
        THINK_END,
        SETTINGS,
        SETTINGS_END,
    ];

    fn state(&self) -> u8 {
        self.state as u8
    }

    fn step<'a>(&mut self, text: &'a str, _mark: Mark) -> &'a str {
        match self.state {
            State::Reasoning => {
                if self.thinking {
                    self.sink.reason(format!("{}{text}", self.gap));
                }
                self.gap = "";
                ""
            }
            State::Content => {
                // White space before a call is no answer.
                if self.blank && pyjson::strip(text).is_empty() {
                    return text;
                }
                self.blank = false;
                self.sink.content(text);
                ""
            }
            State::Name => match text.find('{') {
                // The model forgot `[ARGS]`.
                Some(at) => {
                    self.begin(&text[..at]);
                    &text[at..]
                }
                None => text,
            },
            State::Args => {
                let json = self.json.feed(text);
                self.sink.args(json);
                if self.json.done {
                    self.sink.complete(true);
                    self.state = State::Tail;
                    // Only what followed the value is left, and it is a suffix of `text`.
                    let extra = self.json.text.len().min(text.len());
                    return &text[text.len() - extra..];
                }
                ""
            }
            State::Tail => {
                let text = pyjson::lstrip(text);
                if !text.is_empty() {
                    self.sink
                        .problem("text behind the arguments of a tool call");
                    self.state = State::Content;
                }
                text
            }
        }
    }

    fn mark(&mut self, mark: Mark, left: &str) {
        match mark {
            Mark::Control(token @ (CALL | ARGS)) if !self.tools => self.spell(token),
            Mark::Control(ARGS) => {
                if self.state == State::Name {
                    self.begin(left);
                }
            }
            Mark::Control(THINK) => {
                if self.state == State::Content {
                    self.state = State::Reasoning;
                    self.gap = if self.sink.reasoned { "\n" } else { "" };
                }
            }
            Mark::Control(THINK_END) => {
                if self.state == State::Reasoning {
                    self.state = State::Content;
                    self.blank = true;
                }
            }
            Mark::Control(IMAGE) | Mark::Pending => {}
            _ => {
                let call = mark == Mark::Control(CALL);
                match self.state {
                    State::Name => self.sink.problem("incomplete tool call"),
                    State::Args => self.abort(),
                    State::Content if !call && self.sink.calls.is_empty() => {
                        self.sink.content(left)
                    }
                    _ => {}
                }
                if self.state != State::Reasoning || call {
                    self.state = if call { State::Name } else { State::Content };
                    self.blank = true;
                }
            }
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
        let state = if opening.reasoning {
            State::Reasoning
        } else {
            State::Content
        };
        Parser {
            machine: Machine {
                sink: Sink::default(),
                thinking,
                tools: tools.is_some(),
                state,
                gap: "",
                blank: true,
                json: Json::default(),
            },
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
    use super::Json;

    #[test]
    fn partial_json_is_closed_at_every_cut() {
        let whole = r#"{"a": [1.5, true, null, "x\né\u00e9"], "b": {"c": -2e3}}"#;
        let mut json = Json::default();
        let mut out = String::new();
        for c in whole.chars() {
            out += &json.feed(&c.to_string());
            let closed = out.clone() + &json.end();
            let valid = serde_json::from_str::<serde_json::Value>(&closed).is_ok();
            // A name or separator that waits for its value is not returned yet.
            assert!(valid || out.trim_end().ends_with(['{', '[']), "{closed}");
        }
        assert_eq!(out, whole);
        assert!(json.done);
    }
}
