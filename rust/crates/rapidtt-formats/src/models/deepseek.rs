//! DeepSeek-V4.1, as `rapidtt/formats/dsv41_encoding.py` and `deepseek_v41.py` write and read it.

use std::collections::HashMap;

use serde_json::{Map, Value};

use super::{Builder, ChatFormat, Input, ModelFamily, Opening, Prompt};
use crate::error::{bad, EncodingError};
use crate::pyjson;
use crate::reply::{grammar_fields, held, Grammar, ReplyBuffer, Sink};
use crate::request::{
    check_final, flag, thinking_mode, Block, ChatRequest, Message, Role, ThinkingMode, ToolCall,
    ToolDefinition,
};

const BOS: &str = "<｜begin▁of▁sentence｜>";
const EOS: &str = "<｜end▁of▁sentence｜>";
const SYSTEM: &str = "<｜System｜>";
const USER: &str = "<｜User｜>";
const ASSISTANT: &str = "<｜Assistant｜>";
const THINK: &str = "<think>";
const THINK_END: &str = "</think>";
const DSML: &str = "｜DSML｜";
const IMAGE: &str = "<｜deepseek_image｜>";
/// Markers the model may generate, which keep their token IDs in assistant turns.
const GROUNDING: [&str; 8] = [
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
];

const CALLS_OPEN: &str = "<｜DSML｜ calls>";
const CALLS_CLOSE: &str = "</｜DSML｜ calls>";
const INVOKE_OPEN: &str = "<｜DSML｜ invoke";
const INVOKE_CLOSE: &str = "</｜DSML｜ invoke>";
const PARAM_OPEN: &str = "<｜DSML｜ parameter";
const PARAM_CLOSE: &str = "</｜DSML｜ parameter>";
const MARK: &str = "<｜DSML｜";

/// Effort names and their budgets in 1..=100.
const EFFORTS: [(&str, i64); 7] = [
    ("high", 75),
    ("low", 50),
    ("max", 100),
    ("medium", 75),
    ("minimal", 50),
    ("none", 75),
    ("xhigh", 75),
];

#[derive(Clone, Copy, Debug, Default)]
pub struct DeepSeekV41Format;

fn budget(value: &Value) -> Result<i64, EncodingError> {
    let found = match value {
        Value::String(s) => {
            let s = pyjson::strip(s).to_lowercase();
            EFFORTS.iter().find(|(n, _)| *n == s).map(|(_, b)| *b)
        }
        _ => value.as_i64().filter(|n| (1..=100).contains(n)),
    };
    found.ok_or_else(|| {
        let mut message = format!(
            "Invalid reasoning effort: {}, should be int within [1,100]",
            pyjson::display(value)
        );
        if value.is_string() {
            let names: Vec<&str> = EFFORTS.iter().map(|(n, _)| *n).collect();
            message += &format!(" or one of {}", pyjson::repr_list(&names));
        }
        EncodingError::new(message)
    })
}

/// A turn of the prompt; tool results are part of the user turn around them.
enum Turn {
    System(String),
    User(Vec<Part>),
    Assistant(Message),
}

enum Part {
    Block(Block),
    Result { id: String, content: Vec<Block> },
}

fn merge(messages: Vec<Message>) -> Result<Vec<Turn>, EncodingError> {
    let mut turns: Vec<Turn> = Vec::new();
    for m in messages {
        let texts = m.content.iter().filter_map(Block::text);
        if texts
            .chain(m.reasoning.as_deref())
            .any(|t| t.contains(IMAGE))
        {
            return bad(format!(
                "invalid conversation for the DeepSeek-V4.1 encoding: Message content contains image \
                 special token '{IMAGE}'. Images should be provided as image content blocks."
            ));
        }
        let parts = match m.role {
            Role::System | Role::Developer => {
                turns.push(Turn::System(m.text("\n\n")));
                continue;
            }
            Role::Assistant => {
                turns.push(Turn::Assistant(m));
                continue;
            }
            Role::User => m.content.into_iter().map(Part::Block).collect(),
            Role::Tool => vec![Part::Result {
                id: m.tool_call_id,
                content: m.content,
            }],
        };
        match turns.last_mut() {
            Some(Turn::User(before)) => before.extend(parts),
            _ => turns.push(Turn::User(parts)),
        }
    }
    Ok(turns)
}

/// Puts the tool results of each user turn into the order of the calls, in the places they had.
fn sort_results(turns: &mut [Turn]) {
    let mut order: HashMap<String, usize> = HashMap::new();
    for turn in turns {
        match turn {
            Turn::Assistant(m) if !m.tool_calls.is_empty() => {
                order = m
                    .tool_calls
                    .iter()
                    .enumerate()
                    .filter_map(|(i, c)| Some((c.id.clone()?, i)))
                    .collect();
            }
            Turn::User(parts) if !order.is_empty() => {
                let is_result = |p: &Part| matches!(p, Part::Result { .. });
                let places: Vec<usize> =
                    (0..parts.len()).filter(|&i| is_result(&parts[i])).collect();
                let mut results: Vec<Part> = Vec::new();
                for &i in places.iter().rev() {
                    results.push(parts.remove(i));
                }
                results.reverse();
                results.sort_by_key(|p| match p {
                    Part::Result { id, .. } => order.get(id).copied().unwrap_or(0),
                    Part::Block(_) => 0,
                });
                for (i, result) in places.into_iter().zip(results) {
                    parts.insert(i, result);
                }
            }
            _ => {}
        }
    }
}

/// A turn that starts an exchange: user text or images, or a mid-conversation system message.
fn last_user(turns: &[Turn]) -> Option<usize> {
    turns
        .iter()
        .enumerate()
        .rev()
        .find_map(|(i, turn)| match turn {
            Turn::System(_) => (i > 0).then_some(i),
            Turn::User(parts) => {
                let asks = parts.is_empty() || parts.iter().any(|p| matches!(p, Part::Block(_)));
                asks.then_some(i)
            }
            Turn::Assistant(_) => None,
        })
}

/// Text of an assistant turn: grounding markers in it are control tokens.
fn assistant_text(b: &mut Builder, text: &str) {
    let mut rest = text;
    while let Some((at, token)) = GROUNDING
        .iter()
        .filter_map(|&t| rest.find(t).map(|i| (i, t)))
        .min_by_key(|&(i, _)| i)
    {
        b.text(&rest[..at]);
        b.control(token);
        rest = &rest[at + token.len()..];
    }
    b.text(rest);
}

fn blocks(b: &mut Builder, content: &[Block]) {
    for (i, block) in content.iter().enumerate() {
        if i > 0 {
            b.text("\n\n");
        }
        match block {
            Block::Text(t) => b.text(t.clone()),
            Block::Image(image) => {
                b.control(IMAGE);
                b.images.push(image.clone());
            }
        }
    }
}

fn user_parts(b: &mut Builder, parts: &[Part]) {
    for (i, part) in parts.iter().enumerate() {
        if i > 0 {
            b.text("\n\n");
        }
        match part {
            Part::Block(block) => blocks(b, std::slice::from_ref(block)),
            Part::Result { content, .. } => {
                b.text("<tool_result>");
                blocks(b, content);
                b.text("</tool_result>");
            }
        }
    }
}

fn invalid<T>(why: String) -> Result<T, EncodingError> {
    bad(format!(
        "invalid conversation for the DeepSeek-V4.1 encoding: {why}"
    ))
}

/// Returns `namespace::name`, with the namespace that stands in either place.
fn qualified_name(name: &str, namespace: Option<&str>) -> Result<String, EncodingError> {
    let (namespace, bare) = match name.split_once("::") {
        Some((prefix, bare)) => {
            if let Some(given) = namespace.filter(|n| *n != prefix) {
                return invalid(format!("Conflicting tool namespaces: {given} != {prefix}"));
            }
            (Some(prefix), bare)
        }
        None => (namespace, name),
    };
    if bare.contains("::") {
        return invalid(format!("Tool name must not contain '::': {bare}"));
    }
    Ok(match namespace {
        Some(ns) => format!("{ns}::{bare}"),
        None => bare.to_string(),
    })
}

/// Returns the arguments of a call as an object, also where they are JSON of JSON.
fn arguments(call: &ToolCall) -> Map<String, Value> {
    let given = &call.function.arguments;
    let mut value = Value::String(given.clone());
    for _ in 0..2 {
        let Value::String(text) = &value else { break };
        match serde_json::from_str(text) {
            Ok(parsed) => value = parsed,
            Err(_) => break,
        }
    }
    match value {
        Value::Object(map) => map,
        _ => [("arguments".to_string(), Value::String(given.clone()))]
            .into_iter()
            .collect(),
    }
}

fn parameter_tag(b: &mut Builder, close: bool) {
    b.text(if close { "</" } else { "<" });
    b.control(DSML);
    b.text(if close {
        " parameter>"
    } else {
        " parameter name=\""
    });
}

fn tool_calls(b: &mut Builder, calls: &[ToolCall]) -> Result<(), EncodingError> {
    b.text("\n\n<");
    b.control(DSML);
    b.text(" calls>\n");
    for (i, call) in calls.iter().enumerate() {
        if i > 0 {
            b.text("\n");
        }
        let name = qualified_name(&call.function.name, call.namespace.as_deref())?;
        b.text("<");
        b.control(DSML);
        b.text(format!(" invoke name=\"{name}\">\n"));
        for (j, (key, value)) in arguments(call).iter().enumerate() {
            if j > 0 {
                b.text("\n");
            }
            parameter_tag(b, false);
            assistant_text(b, key);
            b.text(format!("\" string=\"{}\">", value.is_string()));
            match value {
                Value::String(s) => assistant_text(b, s),
                other => assistant_text(b, &pyjson::dumps(other)),
            }
            parameter_tag(b, true);
        }
        b.text("\n</");
        b.control(DSML);
        b.text(" invoke>");
    }
    b.text("\n</");
    b.control(DSML);
    b.text(" calls>");
    Ok(())
}

/// Returns the function of a tool as the prompt lists it, with a qualified name.
fn function_schema(tool: &ToolDefinition) -> Result<Value, EncodingError> {
    let mut function = tool.function.clone();
    let namespace = tool
        .namespace
        .as_ref()
        .or_else(|| function.get("namespace"))
        .cloned();
    let ns_name = match &namespace {
        Some(Value::Object(ns)) => ns.get("name").and_then(Value::as_str),
        other => other.as_ref().and_then(Value::as_str),
    };
    let name = qualified_name(tool.name(), ns_name)?;
    function.insert("name".into(), Value::String(name));
    let about = namespace
        .as_ref()
        .and_then(|n| n.get("description")?.as_str());
    if let Some(about) = about.filter(|a| !a.is_empty()) {
        let text = format!("{about}\n{}", tool.description().unwrap_or(""));
        function.insert("description".into(), Value::String(text));
    }
    Ok(Value::Object(
        function
            .into_iter()
            .filter(|(k, _)| k != "namespace")
            .collect(),
    ))
}

fn render_tools(b: &mut Builder, tools: &[ToolDefinition]) -> Result<(), EncodingError> {
    let schemas = tools
        .iter()
        .map(|t| Ok(pyjson::dumps(&function_schema(t)?)))
        .collect::<Result<Vec<_>, EncodingError>>()?
        .join("\n");
    // `~` is the DSML token.
    let lines = |b: &mut Builder, template: &str| {
        for (i, text) in template.split('~').enumerate() {
            if i > 0 {
                b.control(DSML);
            }
            b.text(text);
        }
    };
    lines(
        b,
        "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can \
         invoke tools by writing a \"<~ calls>\" block like the following:\n\n<~ calls>\n<~ invoke \
         name=\"$TOOL_NAME\">\n<~ parameter name=\"$PARAMETER_NAME\" \
         string=\"true|false\">$PARAMETER_VALUE</~ parameter>\n...\n</~ invoke>\n<~ invoke \
         name=\"$TOOL_NAME2\">\n...\n</~ invoke>\n</~ calls>\n\nString parameters should be \
         specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, \
         objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is \
         enabled (triggered by ",
    );
    b.control(THINK);
    b.text("), you MUST output your complete reasoning inside ");
    b.control(THINK);
    b.text("...");
    b.control(THINK_END);
    b.text(" BEFORE any tool calls or final response.\n\nOtherwise, output directly after ");
    b.control(THINK_END);
    b.text(" with tool calls or final response.\n\n### Available Tool Schemas\n\n");
    b.text(schemas);
    b.text(
        "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke \
         tool calls.\n",
    );
    Ok(())
}

impl ChatFormat for DeepSeekV41Format {
    fn family(&self) -> ModelFamily {
        ModelFamily::DeepSeekV41
    }

    fn render(&self, req: &ChatRequest) -> Result<Prompt, EncodingError> {
        let input = Input::read(req, &["drop_thinking"])?;
        let kw = &input.options.kwargs;
        let effort = input.options.effort.as_ref();
        let thinking = thinking_mode(kw, effort, ThinkingMode::Thinking)?.is_thinking();
        let budget = effort.map(budget).transpose()?.unwrap_or(75);
        let drop = flag(kw, "drop_thinking", true)?;
        let extend = input.options.extend;

        let mut messages = input.conversation.messages.clone();
        let has_head = input.tools.is_some() || input.schema.is_some();
        let is_system = |m: &Message| matches!(m.role, Role::System | Role::Developer);
        if has_head && !is_system(&messages[0]) {
            let head = Message {
                role: Role::System,
                content: vec![Block::Text(String::new())],
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: String::new(),
                name: None,
            };
            messages.insert(0, head);
        }
        check_final(&messages, extend)?;
        let mut turns = merge(messages)?;
        sort_results(&mut turns);
        // Reasoning of earlier exchanges stays when tools are declared.
        let drop = drop && input.tools.is_none();
        let last_user = last_user(&turns);

        let mut b = Builder::default();
        b.control(BOS);
        for (i, turn) in turns.iter().enumerate() {
            if i == 0 && (thinking || matches!(turn, Turn::System(_))) {
                b.control(SYSTEM);
            }
            if i == 0 && thinking {
                b.text(format!(
                    "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough \
                     the reasoning)\n\n"
                ));
            }
            match turn {
                Turn::System(content) => {
                    if i > 0 {
                        b.control(SYSTEM);
                    }
                    b.text(content.clone());
                    if i == 0 {
                        if let Some(tools) = &input.tools {
                            b.text("\n\n");
                            render_tools(&mut b, tools)?;
                        }
                        if let Some(schema) = &input.schema {
                            b.text(format!(
                                "\n\n## Response Format:\n\nYou MUST strictly adhere to the following \
                                 schema to reply:\n{}",
                                pyjson::dumps(schema)
                            ));
                        }
                    }
                }
                Turn::User(parts) => {
                    b.control(USER);
                    user_parts(&mut b, parts);
                }
                Turn::Assistant(m) => {
                    if thinking && (!drop || last_user.is_none_or(|u| i > u)) {
                        assistant_text(&mut b, m.reasoning.as_deref().unwrap_or(""));
                        b.control(THINK_END);
                    }
                    assistant_text(&mut b, &m.text("\n\n"));
                    if !m.tool_calls.is_empty() {
                        tool_calls(&mut b, &m.tool_calls)?;
                    }
                    if !(extend && i == turns.len() - 1) {
                        b.control(EOS);
                    }
                }
            }
            let answered_here = matches!(turns.get(i + 1), None | Some(Turn::Assistant(_)));
            let asks = match turn {
                Turn::User(_) => true,
                Turn::System(_) => i > 0,
                Turn::Assistant(_) => false,
            };
            if answered_here && asks {
                b.control(ASSISTANT);
                let open = thinking && (!drop || last_user.is_none_or(|u| i >= u));
                b.control(if open { THINK } else { THINK_END });
            }
        }

        let reasoning = !extend && b.pieces.last() == Some(&super::Piece::Control(THINK));
        let forced = input.forced_call().map(|_| {
            let mut text = format!("\n\n{CALLS_OPEN}\n{INVOKE_OPEN} name=\"");
            if let Some(name) = input.choice.function_name() {
                text += &format!("{name}\">\n");
            }
            text
        });
        let opening = Opening {
            reasoning,
            to: None,
        };
        Ok(b.finish(self.family(), reasoning, input.tools, forced, opening))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Reasoning,
    Content,
    Calls,
    Between,
    Invoke,
    Param,
    After,
    Raw,
}

pub(crate) struct Parser {
    sink: Sink,
    buf: ReplyBuffer,
    finished: bool,
    thinking: bool,
    /// Without tools in the prompt, no call is read.
    tools: bool,
    state: State,
    /// Whether reasoning has started; a leading `<think>` is dropped once.
    started: bool,
    params: usize,
    string: bool,
    pending: String,
}

/// Returns the length of the trailing text that may still become the tool call opener.
fn held_content(buf: &str) -> usize {
    let mut longest = 0;
    for (at, _) in buf.char_indices().rev() {
        let tail = &buf[at..];
        if tail.len() > MARK.len() + 2 {
            break;
        }
        let core = tail.trim_start_matches('\n');
        if tail.len() - core.len() <= 2 && core.len() < MARK.len() && MARK.starts_with(core) {
            longest = tail.len();
        }
    }
    longest
}

/// Returns `NAME` of `name="NAME"`.
fn name_attribute(attributes: &str) -> Option<&str> {
    let rest = pyjson::strip(attributes).strip_prefix("name=\"")?;
    rest.strip_suffix('"').filter(|n| !n.is_empty())
}

/// Returns the name and string flag of `name="NAME" string="true|false"`.
fn parameter_attributes(attributes: &str) -> Option<(&str, bool)> {
    let text = pyjson::strip(attributes);
    let (rest, string) = match text.strip_suffix("string=\"true\"") {
        Some(rest) => (rest, true),
        None => (text.strip_suffix("string=\"false\"")?, false),
    };
    let trimmed = pyjson::rstrip(rest);
    if trimmed.len() == rest.len() {
        return None;
    }
    let name = trimmed.strip_prefix("name=\"")?.strip_suffix('"')?;
    Some((name, string))
}

fn json_or_string(raw: &str) -> String {
    if serde_json::from_str::<Value>(raw).is_ok() {
        raw.to_string()
    } else {
        pyjson::dumps_str(raw)
    }
}

impl Parser {
    pub(crate) fn new(thinking: bool, tools: Option<&[ToolDefinition]>, opening: Opening) -> Self {
        Parser {
            sink: Sink::default(),
            buf: ReplyBuffer::default(),
            finished: false,
            thinking,
            tools: tools.is_some(),
            state: if opening.reasoning {
                State::Reasoning
            } else {
                State::Content
            },
            started: false,
            params: 0,
            string: false,
            pending: String::new(),
        }
    }

    fn reason(&mut self, length: usize) {
        let text: String = self.buf.drain(..length).collect();
        if self.thinking {
            self.sink.reason(text);
        }
    }

    fn content(&mut self, length: usize) {
        let text: String = self.buf.drain(..length).collect();
        self.sink.content(text);
    }

    /// Closes an open call and returns the rest as content; `dropped` discards a truncated tag.
    fn fallback(&mut self, why: &str, dropped: bool) {
        self.sink.problem(why);
        if self.sink.calls.last().is_some_and(|c| !c.complete) {
            if self.state == State::Param {
                if self.string {
                    self.sink.args("\"");
                } else {
                    let value = json_or_string(&std::mem::take(&mut self.pending));
                    self.sink.args(value);
                }
            }
            if matches!(self.state, State::Param | State::Invoke) {
                self.sink.args(if self.params > 0 { "}" } else { "{}" });
            }
        }
        if dropped {
            self.buf.clear();
        }
        self.state = State::Raw;
    }

    fn tag_at(&self, at: usize, tag: &str) -> bool {
        // Only the DSML token is special inside a tool tag.
        match tag.find(DSML) {
            Some(offset) => self.buf.is_control(at + offset, DSML),
            None => self.buf.is_control(at, tag),
        }
    }

    fn starts_tag(&self, tag: &str) -> bool {
        self.buf.starts_with(tag) && self.tag_at(0, tag)
    }

    fn find_tag(&self, tag: &str) -> Option<usize> {
        self.buf
            .match_indices(tag)
            .find_map(|(i, _)| self.tag_at(i, tag).then_some(i))
    }

    fn take(&mut self, tag: &str) -> bool {
        let found = self.starts_tag(tag);
        if found {
            self.buf.drain(..tag.len());
        }
        found
    }

    fn trim(&mut self) {
        let blank = self.buf.len() - pyjson::lstrip(&self.buf).len();
        self.buf.drain(..blank);
    }

    /// Reads one step; false when more text is needed.
    fn step(&mut self, last: bool) -> bool {
        match self.state {
            State::Reasoning => {
                if !self.started {
                    if !self.take(THINK) && !last && THINK.starts_with(&*self.buf) {
                        return false;
                    }
                    self.started = true;
                }
                if let Some(i) = self.find_tag(THINK_END) {
                    self.reason(i);
                    self.buf.drain(..THINK_END.len());
                    self.state = State::Content;
                    return true;
                }
                let hold = if last { 0 } else { held(&self.buf, THINK_END) };
                self.reason(self.buf.len() - hold);
                false
            }
            State::Content => {
                if !self.tools {
                    self.content(self.buf.len());
                    return false;
                }
                if let Some(i) = self.find_tag(MARK) {
                    let text = &self.buf[..i];
                    let text = text
                        .strip_suffix("\n\n")
                        .or_else(|| text.strip_suffix('\n'))
                        .unwrap_or(text);
                    let (length, newlines) = (text.len(), i - text.len());
                    self.content(length);
                    self.buf.drain(..newlines);
                    self.state = State::Calls;
                    return true;
                }
                let hold = if last { 0 } else { held_content(&self.buf) };
                self.content(self.buf.len() - hold);
                false
            }
            State::Calls => {
                // An invoke without the calls wrapper is tolerated.
                if self.take(CALLS_OPEN) || self.starts_tag(INVOKE_OPEN) {
                    self.state = State::Between;
                } else if CALLS_OPEN.starts_with(&*self.buf) || INVOKE_OPEN.starts_with(&*self.buf)
                {
                    if !last {
                        return false;
                    }
                    self.fallback("truncated tool calls opener", true);
                } else {
                    self.fallback("expected <｜DSML｜ calls>", false);
                }
                true
            }
            State::Between => {
                self.trim();
                if self.starts_tag(INVOKE_OPEN) {
                    let Some(end) = self.buf.find('>') else {
                        if !last {
                            return false;
                        }
                        self.fallback("truncated invoke tag", true);
                        return true;
                    };
                    let Some(full) = name_attribute(&self.buf[INVOKE_OPEN.len()..end]) else {
                        self.fallback("invalid invoke name", false);
                        return true;
                    };
                    match full.split_once("::") {
                        Some((namespace, name)) => self.sink.start(name, Some(namespace)),
                        None => self.sink.start(full, None),
                    }
                    self.params = 0;
                    self.buf.drain(..end + 1);
                    self.state = State::Invoke;
                } else if self.take(CALLS_CLOSE) {
                    self.state = State::After;
                } else if self.buf.is_empty() {
                    if last && !self.sink.calls.is_empty() {
                        self.sink.problem("missing </｜DSML｜ calls>");
                    }
                    return false;
                } else if INVOKE_OPEN.starts_with(&*self.buf) || CALLS_CLOSE.starts_with(&*self.buf)
                {
                    if !last {
                        return false;
                    }
                    self.fallback("truncated tool calls block", true);
                } else {
                    self.fallback("unexpected text between tool calls", false);
                }
                true
            }
            State::Invoke => {
                self.trim();
                if self.starts_tag(PARAM_OPEN) {
                    let Some(end) = self.buf.find('>') else {
                        if !last {
                            return false;
                        }
                        self.fallback("truncated parameter tag", true);
                        return true;
                    };
                    let Some((key, string)) =
                        parameter_attributes(&self.buf[PARAM_OPEN.len()..end])
                    else {
                        self.fallback("invalid parameter tag", false);
                        return true;
                    };
                    let open = if self.params == 0 { "{" } else { ", " };
                    let quote = if string { "\"" } else { "" };
                    let json = format!("{open}{}: {quote}", pyjson::dumps_str(key));
                    self.sink.args(json);
                    self.params += 1;
                    self.string = string;
                    self.pending.clear();
                    self.buf.drain(..end + 1);
                    self.state = State::Param;
                } else if self.take(INVOKE_CLOSE) {
                    self.sink.args(if self.params > 0 { "}" } else { "{}" });
                    self.sink.complete(true);
                    self.state = State::Between;
                } else if PARAM_OPEN.starts_with(&*self.buf) || INVOKE_CLOSE.starts_with(&*self.buf)
                {
                    if !last {
                        return false;
                    }
                    self.fallback("truncated invoke", true);
                } else {
                    self.fallback("unexpected text inside invoke", false);
                }
                true
            }
            State::Param => {
                let found = self.find_tag(PARAM_CLOSE);
                let hold = if last {
                    0
                } else {
                    held(&self.buf, PARAM_CLOSE)
                };
                let length = found.unwrap_or(self.buf.len() - hold);
                let chunk: String = self.buf.drain(..length).collect();
                if self.string {
                    self.sink.args(pyjson::escape(&chunk));
                } else {
                    self.pending.push_str(&chunk);
                }
                if found.is_some() {
                    self.buf.drain(..PARAM_CLOSE.len());
                    if self.string {
                        self.sink.args("\"");
                    } else {
                        let value = json_or_string(&std::mem::take(&mut self.pending));
                        self.sink.args(value);
                    }
                    self.state = State::Invoke;
                    return true;
                }
                if last {
                    self.fallback("truncated parameter value", true);
                    return true;
                }
                false
            }
            State::After => {
                let rest = pyjson::lstrip(&self.buf);
                if rest.is_empty() {
                    if last {
                        self.buf.clear();
                    }
                } else if [CALLS_OPEN, INVOKE_OPEN].iter().any(|tag| {
                    rest.starts_with(tag) && self.tag_at(self.buf.len() - rest.len(), tag)
                }) {
                    self.trim();
                    self.state = State::Calls;
                    return true;
                } else if last || !(CALLS_OPEN.starts_with(rest) || INVOKE_OPEN.starts_with(rest)) {
                    // Nothing may follow the calls block; keep it rather than drop it.
                    self.sink.problem("text after tool calls");
                    self.state = State::Raw;
                    return true;
                }
                false
            }
            State::Raw => {
                self.content(self.buf.len());
                false
            }
        }
    }
}

impl Grammar for Parser {
    grammar_fields!(sink);

    fn drain(&mut self, last: bool) {
        while self.step(last) {}
    }
}
