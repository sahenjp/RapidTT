//! Qwen4, as `rapidtt/formats/qwen4.py` writes and reads it.

use serde_json::Value;

use super::{joined, Builder, ChatFormat, Input, ModelFamily, Opening, Piece, Prompt};
use crate::error::{bad, EncodingError};
use crate::pyjson;
use crate::reply::{
    drain_marked, grammar_fields, held, unfinished, Grammar, Mark, Marked, ReplyBuffer, Sink,
    TextArguments,
};
use crate::request::{
    check_final, effort_level, flag, in_call_order, thinking_mode, Block, ChatRequest, Message,
    Role, ThinkingMode, ToolCall, ToolDefinition,
};

const END: &str = "<|endoftext|>";
const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const VISION_START: &str = "<|vision_start|>";
const VISION_END: &str = "<|vision_end|>";
const IMAGE: &str = "<|image_pad|>";
const CALL: &str = "<tool_call>";
const CALL_END: &str = "</tool_call>";
const THINK: &str = "<think>";
const THINK_END: &str = "</think>";

const LEVELS: [(&str, &str); 8] = [
    ("none", "off"),
    ("off", "off"),
    ("minimal", "low"),
    ("low", "low"),
    ("medium", "high"),
    ("high", "high"),
    ("xhigh", "xhigh"),
    ("max", "xhigh"),
];

const TOOLS: &str = "# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
";
const TOOLS_END: &str = "</tools>

If you choose to call a function, use exactly this format:
";
const EXAMPLE: &str = "<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
";
/// The release has no words for it.
const SCHEMA: &str = "Your reply must be JSON that follows this schema, and nothing else:\n";

#[derive(Clone, Copy, Debug, Default)]
pub struct Qwen4Format;

/// Returns the texts without the white space around all of them.
fn trimmed(content: &[Block]) -> Vec<&str> {
    let mut texts: Vec<&str> = content.iter().filter_map(Block::text).collect();
    for text in &mut texts {
        *text = pyjson::lstrip(text);
        if !text.is_empty() {
            break;
        }
    }
    for text in texts.iter_mut().rev() {
        *text = pyjson::rstrip(text);
        if !text.is_empty() {
            break;
        }
    }
    texts
}

fn call(b: &mut Builder, call: &ToolCall) {
    let mut body = format!("<function={}>\n", call.function.name);
    for (key, value) in call.arguments_object() {
        let value = match value {
            Value::String(s) => s,
            other => pyjson::dumps(&other),
        };
        body += &format!("<parameter={key}>\n{value}\n</parameter>\n");
    }
    b.control(CALL);
    b.text("\n");
    b.text(body + "</function>\n");
    b.control(CALL_END);
}

/// Writes a turn that the reply extends; returns whether it goes on as reasoning.
fn open_turn(b: &mut Builder, m: &Message) -> Result<bool, EncodingError> {
    if !m.tool_calls.is_empty() {
        return bad("a message with tool calls is complete and cannot be extended");
    }
    let text = m.text("");
    let reasoning = pyjson::lstrip(m.reasoning.as_deref().unwrap_or(""));
    b.control(THINK);
    if !reasoning.is_empty() && text.is_empty() {
        b.text(reasoning);
        return Ok(true);
    }
    b.text(pyjson::rstrip(reasoning));
    b.control(THINK_END);
    b.text(pyjson::lstrip(&text));
    Ok(false)
}

impl ChatFormat for Qwen4Format {
    fn family(&self) -> ModelFamily {
        ModelFamily::Qwen4
    }

    fn render(&self, req: &ChatRequest) -> Result<Prompt, EncodingError> {
        let input = Input::read(req, &["preserve_thinking"])?;
        let kw = &input.options.kwargs;
        let given = input.options.effort.as_ref();
        let mut effort = given
            .map(|e| effort_level(e, &LEVELS))
            .transpose()?
            .unwrap_or("high");
        let none = Value::String("none".into());
        let off = (effort == "off").then_some(&none);
        if !thinking_mode(kw, off, ThinkingMode::Thinking)?.is_thinking() {
            effort = "off";
        } else if effort == "off" {
            return bad(format!(
                "thinking is on, but the reasoning effort is {}",
                given.map(pyjson::display).unwrap_or_default()
            ));
        }
        let extend = input.options.extend;
        let mut messages = input.conversation.messages.clone();
        check_final(&messages, extend)?;
        if !flag(kw, "preserve_thinking", true)? {
            let last_user = messages
                .iter()
                .rposition(|m| m.role == Role::User)
                .unwrap_or(0);
            messages[..last_user]
                .iter_mut()
                .for_each(|m| m.reasoning = None);
        }

        let mut b = Builder::default();
        b.control(IM_START);
        b.text("system\n");
        b.text(format!("Reasoning effort is set to {effort}."));
        if let Some(tools) = &input.tools {
            b.text("\n\n");
            b.text(TOOLS);
            for tool in tools {
                b.text(pyjson::dumps(&tool.to_value()));
                b.text("\n");
            }
            b.text(TOOLS_END);
            b.control(CALL);
            b.text("\n");
            b.text(EXAMPLE);
            b.control(CALL_END);
        }
        b.control(IM_END);
        b.text("\n");
        if let Some(schema) = &input.schema {
            b.control(IM_START);
            b.text("system\n");
            b.text(format!("{SCHEMA}{}", pyjson::dumps(schema)));
            b.control(IM_END);
            b.text("\n");
        }

        let off = effort == "off";
        let mut reasoning = !off;
        let messages = in_call_order(messages);
        for (i, m) in messages.iter().enumerate() {
            let role = match m.role {
                Role::Developer => Role::System,
                role => role,
            };
            b.control(IM_START);
            b.text(format!("{role}\n"));
            if role == Role::Assistant {
                if extend && i == messages.len() - 1 {
                    reasoning = open_turn(&mut b, m)?;
                    break;
                }
                b.control(THINK);
                b.text(pyjson::strip(m.reasoning.as_deref().unwrap_or("")));
                b.control(THINK_END);
                for text in trimmed(&m.content) {
                    b.text(text);
                }
                for c in &m.tool_calls {
                    call(&mut b, c);
                }
                b.control(IM_END);
                b.text("\n");
                continue;
            }
            for block in &m.content {
                match block {
                    Block::Text(t) => b.text(t.clone()),
                    Block::Image(image) => {
                        b.control(VISION_START);
                        b.control(IMAGE);
                        b.control(VISION_END);
                        b.images.push(image.clone());
                    }
                }
            }
            if role == Role::Tool {
                b.text("\n");
            }
            b.control(IM_END);
            b.text("\n");
        }

        let mut forced = None;
        if !extend {
            b.control(IM_START);
            b.text("assistant\n");
            b.control(THINK);
            if off {
                b.control(THINK_END);
            }
            if let Some(name) = input.forced_call() {
                // "=" and the name are one word for the tokenizer, so a chosen name comes with it.
                let function = name.map_or("<function".into(), |n| format!("<function={n}>\n"));
                forced = Some(joined(&[
                    Piece::Control(CALL),
                    Piece::Text("\n".into()),
                    Piece::Text(function),
                ]));
            }
        }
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
    /// In a call, before its function.
    Head,
    Body,
    Value,
    /// Behind a complete function.
    Tail,
}

const FUNCTION: &str = "<function=";
const FUNCTION_END: &str = "</function>";
const PARAMETER: &str = "<parameter=";
const PARAMETER_END: &str = "</parameter>";
/// What a value holds back; `\0` lets a whole `</function>` line be held.
const HELD: [&str; 5] = [
    PARAMETER_END,
    "\n</parameter>",
    "\n</function>\n\0",
    "\r\n</parameter>",
    "\r\n</function>\n\0",
];

/// Returns the name of `<function=NAME>` and the length of the tag.
fn function_tag(text: &str) -> Option<(&str, usize)> {
    let rest = text.strip_prefix(FUNCTION)?;
    let end = rest.find('>')?;
    let name = pyjson::rstrip(&rest[..end]);
    (!name.is_empty() && !name.contains('\n'))
        .then(|| (pyjson::lstrip(name), FUNCTION.len() + end + 1))
}

fn parameter_tag(text: &str) -> Option<(&str, usize)> {
    let rest = text.strip_prefix(PARAMETER)?;
    let end = rest.find('>')?;
    let key = &rest[..end];
    (!key.contains('\n')).then_some((key, PARAMETER.len() + end + 1))
}

/// Returns where the value ends and how long its end tag is.
fn value_end(text: &str, lined: bool, marked: bool) -> Option<(usize, usize)> {
    let mut found = text.match_indices(PARAMETER_END).filter_map(|(at, tag)| {
        if !lined {
            return Some((at, tag.len()));
        }
        let before = text[..at].strip_suffix('\n')?;
        let before = before.strip_suffix('\r').unwrap_or(before);
        Some((before.len(), at + tag.len() - before.len()))
    });
    found.next().or_else(|| {
        // The model forgot the end of the last parameter.
        text.match_indices('\n')
            .filter(|_| marked)
            .find_map(|(at, _)| {
                let rest = text[at + 1..].strip_prefix(FUNCTION_END)?;
                if !pyjson::strip(rest).is_empty() {
                    return None;
                }
                let start = text[..at].strip_suffix('\r').map_or(at, str::len);
                Some((start, at + 1 - start))
            })
    })
}

struct Machine {
    sink: Sink,
    thinking: bool,
    tools: bool,
    args: TextArguments,
    state: State,
    /// Whether there was only white space since the reasoning or the last call.
    blank: bool,
    /// Whether the value stands in lines of its own.
    lined: bool,
    /// Whether nothing of the value was read yet.
    first: bool,
}

impl Machine {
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
    }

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
        END,
        IM_START,
        IM_END,
        VISION_START,
        VISION_END,
        IMAGE,
        CALL,
        CALL_END,
        THINK,
        THINK_END,
    ];

    fn state(&self) -> u8 {
        self.state as u8
    }

    fn step<'a>(&mut self, text: &'a str, mark: Mark) -> &'a str {
        match self.state {
            State::Reasoning => {
                if self.thinking {
                    self.sink.reason(text);
                }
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
            State::Head => {
                let text = pyjson::lstrip(text);
                if let Some((name, length)) = function_tag(text) {
                    self.sink.start(name, None);
                    self.args.begin_call();
                    self.state = State::Body;
                    return &text[length..];
                }
                if !unfinished(text, &[FUNCTION]) {
                    self.sink.problem("no function in a tool call");
                    self.spell(CALL);
                }
                text
            }
            State::Body => {
                let text = pyjson::lstrip(text);
                if let Some(rest) = text.strip_prefix(FUNCTION_END) {
                    self.end_call();
                    self.state = State::Tail;
                    return rest;
                }
                if let Some((key, length)) = parameter_tag(text) {
                    let rest = &text[length..];
                    if mark == Mark::Pending && matches!(rest, "" | "\r") {
                        return text;
                    }
                    let tool = self.sink.calls.last().map_or("", |c| c.name.as_str());
                    let json = self.args.start(tool, key);
                    self.sink.args(json);
                    self.state = State::Value;
                    self.lined = rest.starts_with('\n') || rest.starts_with("\r\n");
                    self.first = self.lined;
                    return match rest.find('\n') {
                        Some(at) if self.lined => &rest[at..],
                        _ => rest,
                    };
                }
                if !unfinished(text, &[FUNCTION_END, PARAMETER]) {
                    self.abort();
                    self.state = State::Content;
                }
                text
            }
            State::Value => {
                let found = value_end(text, self.lined, mark != Mark::Pending);
                let end = match found {
                    Some((start, _)) => start,
                    None if mark == Mark::Pending => {
                        text.len() - HELD.iter().map(|tag| held(text, tag)).max().unwrap_or(0)
                    }
                    None => text.len(),
                };
                let mut value = &text[..end];
                if self.first && !value.is_empty() {
                    value = &value[1..]; // The line of the name ends.
                    self.first = false;
                }
                let json = match found {
                    Some(_) => self.args.end(value),
                    None => self.args.push(value),
                };
                self.sink.args(json);
                match found {
                    Some((start, length)) => {
                        self.state = State::Body;
                        &text[start + length..]
                    }
                    None => &text[end..],
                }
            }
            State::Tail => {
                let text = pyjson::lstrip(text);
                if function_tag(text).is_some() {
                    self.state = State::Head;
                } else if !text.is_empty() && !unfinished(text, &[FUNCTION]) {
                    self.sink.problem("text behind the function of a tool call");
                    self.state = State::Content;
                }
                text
            }
        }
    }

    fn mark(&mut self, mark: Mark, left: &str) {
        let token = match mark {
            Mark::Control(token) => Some(token),
            _ => None,
        };
        let call = token == Some(CALL) || token == Some(CALL_END);
        if let Some(token) = token.filter(|_| call && !self.tools) {
            return self.spell(token);
        }
        let thought = token == Some(THINK_END);
        let divides = matches!(
            token,
            None | Some(CALL | CALL_END | IM_START | IM_END | END)
        );
        if !(divides || thought && self.state == State::Reasoning) {
            return;
        }
        match self.state {
            State::Head => self.sink.problem("incomplete tool call"),
            State::Body | State::Value => self.abort(),
            State::Content if !call && self.sink.calls.is_empty() => self.sink.content(left),
            _ => {}
        }
        if self.state != State::Reasoning || token == Some(CALL) || thought {
            self.state = if token == Some(CALL) {
                State::Head
            } else {
                State::Content
            };
            self.blank = true;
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
                args: TextArguments::new(tools.unwrap_or_default()),
                state,
                blank: true,
                lined: false,
                first: false,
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
