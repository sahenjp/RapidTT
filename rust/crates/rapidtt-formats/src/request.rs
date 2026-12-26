//! What a request brings, for all formats: OpenAI messages, tools and options, checked and
//! brought into one shape.

use std::collections::{HashMap, HashSet};
use std::fmt;

use serde::de::{self, Deserializer};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::{bad, EncodingError};
use crate::pyjson;

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[serde(rename_all = "lowercase")]
#[derive(Default)]
pub enum Role {
    System,
    Developer,
    #[default]
    User,
    Assistant,
    Tool,
}

impl Role {
    pub fn as_str(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::Developer => "developer",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
    }
}

impl fmt::Display for Role {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// An image reference; accepts both `"url"` and `{"url": ..., "detail": ...}`.
#[derive(Serialize, Clone, Debug, PartialEq, Eq, Default)]
pub struct ImageUrl {
    pub url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

impl<'de> Deserialize<'de> for ImageUrl {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            Url(String),
            Object {
                #[serde(default)]
                url: Option<String>,
                #[serde(default)]
                detail: Option<String>,
            },
        }
        Ok(match Raw::deserialize(deserializer)? {
            Raw::Url(url) => ImageUrl { url, detail: None },
            Raw::Object { url, detail } => ImageUrl {
                url: url.unwrap_or_default(),
                detail,
            },
        })
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(tag = "type")]
pub enum ContentPart {
    #[serde(rename = "text", alias = "input_text", alias = "output_text")]
    Text { text: String },
    #[serde(rename = "image_url")]
    ImageUrl {
        #[serde(default)]
        image_url: ImageUrl,
    },
}

/// Message content as clients send it.
///
/// `Other` keeps anything that is neither a string nor valid parts, so that
/// [`normalize_messages`] can say what is wrong with it (or JSON-encode a tool result).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
    Other(Value),
}

impl From<&str> for MessageContent {
    fn from(text: &str) -> Self {
        MessageContent::Text(text.to_string())
    }
}

impl From<String> for MessageContent {
    fn from(text: String) -> Self {
        MessageContent::Text(text)
    }
}

impl From<Vec<ContentPart>> for MessageContent {
    fn from(parts: Vec<ContentPart>) -> Self {
        MessageContent::Parts(parts)
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct ToolFunction {
    #[serde(default)]
    pub name: String,
    /// JSON text of the arguments; objects that clients send are serialized into it.
    #[serde(default = "empty_object", deserialize_with = "arguments_text")]
    pub arguments: String,
}

fn empty_object() -> String {
    "{}".to_string()
}

fn arguments_text<'de, D: Deserializer<'de>>(deserializer: D) -> Result<String, D::Error> {
    Ok(match Value::deserialize(deserializer)? {
        Value::Null => empty_object(),
        Value::String(s) => s,
        other => serde_json::to_string(&other).map_err(de::Error::custom)?,
    })
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", default = "function_type")]
    pub kind: String,
    pub function: ToolFunction,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub namespace: Option<String>,
}

fn function_type() -> String {
    "function".to_string()
}

impl ToolCall {
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: impl Into<String>,
    ) -> Self {
        let id = id.into();
        ToolCall {
            id: (!id.is_empty()).then_some(id),
            kind: function_type(),
            function: ToolFunction {
                name: name.into(),
                arguments: arguments.into(),
            },
            namespace: None,
        }
    }

    /// Returns the arguments as an object; anything else is wrapped as `{"arguments": text}`.
    pub fn arguments_object(&self) -> Map<String, Value> {
        let given = &self.function.arguments;
        let parsed = if pyjson::strip(given).is_empty() {
            Some(Value::Object(Map::new()))
        } else {
            serde_json::from_str::<Value>(given).ok()
        };
        match parsed {
            Some(Value::Object(map)) => map,
            _ => {
                let mut map = Map::new();
                map.insert("arguments".into(), Value::String(given.clone()));
                map
            }
        }
    }
}

/// A function tool; `function` keeps every field in the order the client wrote it.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct ToolDefinition {
    #[serde(rename = "type", default = "function_type")]
    pub kind: String,
    #[serde(default)]
    pub function: Map<String, Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub namespace: Option<Value>,
}

impl ToolDefinition {
    pub fn function(name: &str, description: &str, parameters: Value) -> Self {
        let mut function = Map::new();
        function.insert("name".into(), Value::String(name.into()));
        function.insert("description".into(), Value::String(description.into()));
        function.insert("parameters".into(), parameters);
        ToolDefinition {
            kind: function_type(),
            function,
            namespace: None,
        }
    }

    pub fn name(&self) -> &str {
        self.function
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
    }

    pub fn description(&self) -> Option<&str> {
        self.function.get("description").and_then(Value::as_str)
    }

    pub fn parameters(&self) -> Option<&Value> {
        self.function.get("parameters")
    }

    /// Returns the tool as JSON in the shape `{"type": "function", "function": {...}}`.
    pub(crate) fn to_value(&self) -> Value {
        let mut out = Map::new();
        out.insert("type".into(), Value::String("function".into()));
        out.insert("function".into(), Value::Object(self.function.clone()));
        if let Some(ns) = &self.namespace {
            out.insert("namespace".into(), ns.clone());
        }
        Value::Object(out)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolChoice {
    None,
    Auto,
    Required,
    Function { name: String },
}

impl ToolChoice {
    /// Returns whether the reply must call a tool.
    pub fn forces_call(&self) -> bool {
        matches!(self, ToolChoice::Required | ToolChoice::Function { .. })
    }

    pub fn function_name(&self) -> Option<&str> {
        match self {
            ToolChoice::Function { name } => Some(name),
            _ => None,
        }
    }
}

impl Serialize for ToolChoice {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            ToolChoice::None => serializer.serialize_str("none"),
            ToolChoice::Auto => serializer.serialize_str("auto"),
            ToolChoice::Required => serializer.serialize_str("required"),
            ToolChoice::Function { name } => serde_json::json!({
                "type": "function", "function": {"name": name}
            })
            .serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for ToolChoice {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        match &value {
            Value::String(s) => match s.as_str() {
                "none" => Ok(ToolChoice::None),
                "auto" => Ok(ToolChoice::Auto),
                "required" => Ok(ToolChoice::Required),
                _ => Err(de::Error::custom(
                    "tool_choice must be 'none', 'auto', 'required' or a named function",
                )),
            },
            Value::Object(map) => {
                let is_function = map.get("type").is_none_or(|t| t == "function");
                let name = match map.get("function") {
                    Some(Value::Object(f)) if is_function => f.get("name"),
                    Some(_) => None,
                    None => map.get("name"),
                };
                match name.and_then(Value::as_str) {
                    Some(n) if !n.is_empty() => Ok(ToolChoice::Function {
                        name: n.to_string(),
                    }),
                    _ => Err(de::Error::custom("named tool_choice needs function.name")),
                }
            }
            _ => Err(de::Error::custom("invalid tool_choice")),
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingMode {
    Thinking,
    Chat,
}

impl ThinkingMode {
    pub fn is_thinking(self) -> bool {
        self == ThinkingMode::Thinking
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
pub struct ChatMessage {
    pub role: Role,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<MessageContent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Aliases of `reasoning_content` that some clients send; only strings count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn new(role: Role, content: impl Into<MessageContent>) -> Self {
        ChatMessage {
            role,
            content: Some(content.into()),
            ..Default::default()
        }
    }

    pub fn system(content: impl Into<MessageContent>) -> Self {
        Self::new(Role::System, content)
    }

    pub fn developer(content: impl Into<MessageContent>) -> Self {
        Self::new(Role::Developer, content)
    }

    pub fn user(content: impl Into<MessageContent>) -> Self {
        Self::new(Role::User, content)
    }

    pub fn assistant(content: impl Into<MessageContent>) -> Self {
        Self::new(Role::Assistant, content)
    }

    pub fn tool(tool_call_id: impl Into<String>, content: impl Into<MessageContent>) -> Self {
        ChatMessage {
            tool_call_id: Some(tool_call_id.into()),
            ..Self::new(Role::Tool, content)
        }
    }

    /// Returns the reasoning of an earlier assistant turn, from any of its aliases.
    pub fn reasoning_text(&self) -> Option<&str> {
        if let Some(r) = &self.reasoning_content {
            return Some(r);
        }
        [&self.reasoning, &self.thinking]
            .into_iter()
            .find_map(|v| v.as_ref().and_then(Value::as_str))
    }
}

/// An OpenAI-style chat completion request, restricted to what prompt rendering reads.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
pub struct ChatRequest {
    #[serde(default)]
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ToolDefinition>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    /// An effort name, or for DeepSeek-V4.1 also a budget in 1..=100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<Value>,
    /// Explicit thinking mode; `chat_template_kwargs` take precedence when they set one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<ThinkingMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_template_kwargs: Option<Map<String, Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<Value>,
    #[serde(default)]
    pub continue_final_message: bool,
}

impl ChatRequest {
    pub fn new(model: impl Into<String>, messages: Vec<ChatMessage>) -> Self {
        ChatRequest {
            model: model.into(),
            messages,
            ..Default::default()
        }
    }

    /// Returns the validated tools, or `None` when there are none.
    pub fn checked_tools(&self) -> Result<Option<Vec<ToolDefinition>>, EncodingError> {
        let Some(tools) = &self.tools else {
            return Ok(None);
        };
        for (i, tool) in tools.iter().enumerate() {
            if tool.kind != "function" {
                return bad(format!("tools[{i}]: only function tools are supported"));
            }
            if tool.name().is_empty() {
                return bad(format!("tools[{i}].function.name is required"));
            }
        }
        Ok((!tools.is_empty()).then(|| tools.clone()))
    }

    /// Returns the tool choice checked against the tools (`auto` when absent).
    pub fn checked_tool_choice(&self) -> Result<ToolChoice, EncodingError> {
        let tools = self.tools.as_deref().unwrap_or_default();
        match self.tool_choice.clone().unwrap_or(ToolChoice::Auto) {
            ToolChoice::Required if tools.is_empty() => bad("tool_choice=required needs tools"),
            ToolChoice::Function { name } if !tools.iter().any(|t| t.name() == name) => {
                bad(format!("tool_choice names an unknown function '{name}'"))
            }
            choice => Ok(choice),
        }
    }

    /// Returns the JSON schema that `response_format` asks for, if any.
    pub fn response_schema(&self) -> Result<Option<Value>, EncodingError> {
        let Some(rf) = &self.response_format else {
            return Ok(None);
        };
        let kind = rf.get("type").and_then(Value::as_str);
        match kind {
            Some("text") => Ok(None),
            Some("json_object") => Ok(Some(serde_json::json!({"type": "object"}))),
            Some("json_schema") => {
                let js = rf.get("json_schema");
                let schema = js.and_then(|j| j.as_object()).map(|j| j.get("schema"));
                match schema {
                    Some(None) => Ok(Some(serde_json::json!({"type": "object"}))),
                    Some(Some(Value::Object(s))) if s.is_empty() => {
                        Ok(Some(serde_json::json!({"type": "object"})))
                    }
                    Some(Some(s @ Value::Object(_))) => Ok(Some(s.clone())),
                    _ => bad("response_format.json_schema.schema must be an object"),
                }
            }
            _ => bad("response_format.type must be 'text', 'json_object' or 'json_schema'"),
        }
    }
}

// ---- options ----------------------------------------------------------------------------------

/// `chat_template_kwargs` and the request fields that can also stand there, merged.
#[derive(Clone, Debug, Default)]
pub(crate) struct TemplateOptions {
    pub kwargs: Map<String, Value>,
    pub effort: Option<Value>,
    pub extend: bool,
}

const COMMON_KWARGS: [&str; 6] = [
    "thinking",
    "enable_thinking",
    "thinking_mode",
    "reasoning_effort",
    "add_generation_prompt",
    "continue_final_message",
];

/// `known`: kwargs that the format accepts beside those of all formats.
pub(crate) fn template_options(
    req: &ChatRequest,
    known: &[&str],
) -> Result<TemplateOptions, EncodingError> {
    let mut kwargs = req.chat_template_kwargs.clone().unwrap_or_default();
    let mut unknown: Vec<&str> = kwargs
        .keys()
        .map(String::as_str)
        .filter(|k| !COMMON_KWARGS.contains(k) && !known.contains(k))
        .collect();
    if !unknown.is_empty() {
        unknown.sort_unstable();
        return bad(format!(
            "unsupported chat_template_kwargs: {}",
            pyjson::repr_list(&unknown)
        ));
    }
    let mut effort = req.reasoning_effort.clone().filter(|v| !v.is_null());
    if effort.is_none() {
        effort = kwargs
            .get("reasoning_effort")
            .cloned()
            .filter(|v| !v.is_null());
    }
    let extend = req.continue_final_message
        || kwargs.get("add_generation_prompt") == Some(&Value::Bool(false))
        || kwargs
            .get("continue_final_message")
            .is_some_and(pyjson::truthy);
    if let Some(mode) = req.thinking {
        let set = ["thinking_mode", "thinking", "enable_thinking"]
            .iter()
            .any(|k| kwargs.get(*k).is_some_and(|v| !v.is_null()));
        if !set {
            let name = if mode.is_thinking() {
                "thinking"
            } else {
                "chat"
            };
            kwargs.insert("thinking_mode".into(), Value::String(name.into()));
        }
    }
    Ok(TemplateOptions {
        kwargs,
        effort,
        extend,
    })
}

pub(crate) fn flag(
    kw: &Map<String, Value>,
    name: &str,
    default: bool,
) -> Result<bool, EncodingError> {
    match kw.get(name) {
        None => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => bad(format!("{name} must be a boolean")),
    }
}

pub(crate) fn thinking_mode(
    kw: &Map<String, Value>,
    effort: Option<&Value>,
    default: ThinkingMode,
) -> Result<ThinkingMode, EncodingError> {
    let mut mode: Option<String> = match kw.get("thinking_mode") {
        None | Some(Value::Null) => None,
        Some(v) => Some(pyjson::display(v)),
    };
    if mode.is_none() {
        for key in ["thinking", "enable_thinking"] {
            match kw.get(key) {
                None | Some(Value::Null) => continue,
                Some(Value::Bool(b)) => {
                    mode = Some(if *b { "thinking" } else { "chat" }.into());
                    break;
                }
                Some(_) => return bad(format!("{key} must be a boolean")),
            }
        }
    }
    let mode = mode.unwrap_or_else(|| {
        if effort.and_then(Value::as_str) == Some("none") {
            "chat".into()
        } else if default.is_thinking() {
            "thinking".into()
        } else {
            "chat".into()
        }
    });
    match mode.as_str() {
        "thinking" => Ok(ThinkingMode::Thinking),
        "chat" => Ok(ThinkingMode::Chat),
        other => bad(format!(
            "Invalid thinking_mode `{other}`, should be \"chat\" or \"thinking\""
        )),
    }
}

/// Returns the model's level for an effort a client names. `levels`: (any name, model's name).
pub(crate) fn effort_level(
    value: &Value,
    levels: &[(&str, &'static str)],
) -> Result<&'static str, EncodingError> {
    let found = value.as_str().and_then(|s| {
        let s = pyjson::strip(s).to_lowercase();
        levels
            .iter()
            .find(|(name, _)| *name == s)
            .map(|(_, level)| *level)
    });
    found.ok_or_else(|| {
        let mut names: Vec<&str> = levels.iter().map(|(n, _)| *n).collect();
        names.sort_unstable();
        EncodingError::new(format!(
            "Invalid reasoning effort: {}, should be one of {}",
            pyjson::display(value),
            pyjson::repr_list(&names)
        ))
    })
}

// ---- messages ---------------------------------------------------------------------------------

/// An image in a message as the client gave it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImagePart {
    /// Where in the request, for errors, e.g. `messages[0].content[1]`.
    pub location: String,
    /// A `data:`, `http:` or `https:` URL.
    pub url: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Block {
    Text(String),
    Image(ImagePart),
}

impl Block {
    pub fn text(&self) -> Option<&str> {
        match self {
            Block::Text(t) => Some(t),
            Block::Image(_) => None,
        }
    }
}

/// A message with only what formats read. String content is a single text block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Message {
    pub role: Role,
    pub content: Vec<Block>,
    /// Reasoning of an earlier assistant turn.
    pub reasoning: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    /// Empty when the client gave none.
    pub tool_call_id: String,
    pub name: Option<String>,
}

impl Message {
    /// Returns the text blocks joined by `joint`; images are skipped.
    pub fn text(&self, joint: &str) -> String {
        let texts: Vec<&str> = self.content.iter().filter_map(Block::text).collect();
        texts.join(joint)
    }
}

/// Checked messages and the images they carry, in prompt order.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Conversation {
    pub messages: Vec<Message>,
    pub images: Vec<ImagePart>,
}

const TEXT_PARTS: [&str; 3] = ["text", "input_text", "output_text"];

/// Checks messages and brings them into one shape.
///
/// Rejects (with the messages of the Python reference) empty conversations, content of the wrong
/// type, images outside user and tool messages, tool calls without names, tool results that do
/// not answer a preceding call, and tool calls that are never answered.
pub fn normalize_messages(messages: &[ChatMessage]) -> Result<Conversation, EncodingError> {
    if messages.is_empty() {
        return bad("messages must be a non-empty array");
    }
    let mut out = Conversation::default();
    for (i, m) in messages.iter().enumerate() {
        let message = normalize_one(m, &format!("messages[{i}]"))?;
        for block in &message.content {
            if let Block::Image(image) = block {
                out.images.push(image.clone());
            }
        }
        out.messages.push(message);
    }
    check_tool_pairing(&out.messages)?;
    Ok(out)
}

fn normalize_one(m: &ChatMessage, place: &str) -> Result<Message, EncodingError> {
    let role = m.role;
    let content = match (&m.content, role) {
        (None, _) => vec![Block::Text(String::new())],
        (Some(MessageContent::Text(s)), _) => vec![Block::Text(s.clone())],
        (Some(MessageContent::Parts(parts)), _) => blocks(parts, place),
        (Some(MessageContent::Other(Value::Null)), _) => vec![Block::Text(String::new())],
        (Some(MessageContent::Other(v @ Value::Array(_))), _) => return Err(parts_error(v, place)),
        (Some(MessageContent::Other(v)), Role::Tool) => vec![Block::Text(pyjson::dumps(v))],
        (Some(MessageContent::Other(_)), Role::User) => {
            return bad(format!(
                "{place}: content must be a string, or text and image parts"
            ))
        }
        (Some(MessageContent::Other(_)), _) => {
            return bad(format!("{place}: content must be a string or text parts"))
        }
    };
    let images_allowed = matches!(role, Role::User | Role::Tool);
    if !images_allowed && content.iter().any(|b| matches!(b, Block::Image(_))) {
        return bad(format!(
            "{place}: images can only be in user messages and tool results"
        ));
    }
    for block in &content {
        if let Block::Image(image) = block {
            if image.url.is_empty() {
                return bad(format!("{}: image_url needs a url", image.location));
            }
        }
    }
    let mut message = Message {
        role,
        content,
        reasoning: None,
        tool_calls: Vec::new(),
        tool_call_id: String::new(),
        name: None,
    };
    match role {
        Role::Tool => {
            message.tool_call_id = m.tool_call_id.clone().unwrap_or_default();
            message.name = m.name.clone();
        }
        Role::Assistant => {
            message.reasoning = m.reasoning_text().map(str::to_string);
            for (j, call) in m.tool_calls.iter().flatten().enumerate() {
                if call.function.name.is_empty() {
                    return bad(format!("{place}.tool_calls[{j}]: expected function.name"));
                }
                let mut call = call.clone();
                call.id = call.id.filter(|id| !id.is_empty());
                message.tool_calls.push(call);
            }
        }
        _ => {}
    }
    Ok(message)
}

fn blocks(parts: &[ContentPart], place: &str) -> Vec<Block> {
    parts
        .iter()
        .enumerate()
        .map(|(j, part)| match part {
            ContentPart::Text { text } => Block::Text(text.clone()),
            ContentPart::ImageUrl { image_url } => Block::Image(ImagePart {
                location: format!("{place}.content[{j}]"),
                url: image_url.url.clone(),
            }),
        })
        .collect()
}

/// Explains why an array did not deserialize as content parts.
fn parts_error(value: &Value, place: &str) -> EncodingError {
    let parts = value.as_array().map(Vec::as_slice).unwrap_or_default();
    for part in parts {
        let Some(obj) = part.as_object() else {
            return EncodingError::new(format!("{place}: content parts must be objects"));
        };
        let kind = obj.get("type").and_then(Value::as_str);
        match kind {
            Some(k) if TEXT_PARTS.contains(&k) => {
                if !obj.get("text").is_some_and(Value::is_string) {
                    return EncodingError::new(format!("{place}: text part without a string text"));
                }
            }
            Some("image_url") => {}
            Some(k @ ("image" | "input_image" | "input_audio" | "file" | "video_url")) => {
                return EncodingError::new(format!(
                    "{place}: {k} content is not supported (text and image_url are)"
                ));
            }
            _ => {
                let shown = match obj.get("type") {
                    Some(Value::String(s)) => format!("'{s}'"),
                    None | Some(Value::Null) => "None".into(),
                    Some(other) => pyjson::display(other),
                };
                return EncodingError::new(format!(
                    "{place}: unsupported content part type {shown}"
                ));
            }
        }
    }
    EncodingError::new(format!(
        "{place}: content must be a string, or text and image parts"
    ))
}

/// Each tool result answers a call of the assistant message before it, and calls are answered.
fn check_tool_pairing(messages: &[Message]) -> Result<(), EncodingError> {
    let mut open: Option<(usize, HashSet<&str>, bool)> = None; // (index, ids, answered)
    for (i, m) in messages.iter().enumerate() {
        match m.role {
            Role::Tool => {
                let Some((_, ids, answered)) = open.as_mut() else {
                    return bad(format!(
                        "messages[{i}]: a tool message must follow an assistant message with tool_calls"
                    ));
                };
                let id = m.tool_call_id.as_str();
                if !id.is_empty() && !ids.is_empty() && !ids.contains(id) {
                    return bad(format!(
                        "messages[{i}]: tool_call_id '{id}' does not match a call of the preceding assistant message"
                    ));
                }
                *answered = true;
            }
            _ => {
                if let Some((at, _, false)) = open {
                    return bad(format!(
                        "messages[{at}]: tool_calls must be followed by tool messages with their results"
                    ));
                }
                open = (m.role == Role::Assistant && !m.tool_calls.is_empty()).then(|| {
                    let ids = m
                        .tool_calls
                        .iter()
                        .filter_map(|c| c.id.as_deref())
                        .collect();
                    (i, ids, false)
                });
            }
        }
    }
    Ok(())
}

/// Checks the end of a conversation: extended turns are assistant turns, answered ones are not.
pub(crate) fn check_final(messages: &[Message], extend: bool) -> Result<(), EncodingError> {
    let last = messages.last().map(|m| m.role);
    if extend && last != Some(Role::Assistant) {
        return bad("continue_final_message requires a final assistant message");
    }
    if last == Some(Role::Assistant) && !extend {
        // Nothing would follow the EOS of a complete turn; ask for an explicit continuation.
        return bad(
            "the final message is an assistant turn; set continue_final_message to extend it",
        );
    }
    Ok(())
}

/// What [`in_call_order`] reads of a message.
pub(crate) trait Answering {
    fn role(&self) -> Role;
    fn call_id(&self) -> &str;
    fn calls(&self) -> &[ToolCall];
}

impl Answering for Message {
    fn role(&self) -> Role {
        self.role
    }

    fn call_id(&self) -> &str {
        &self.tool_call_id
    }

    fn calls(&self) -> &[ToolCall] {
        &self.tool_calls
    }
}

/// Returns tool results sorted into the order of the calls they answer, where all say which.
pub(crate) fn in_call_order<M: Answering>(messages: Vec<M>) -> Vec<M> {
    let mut out = Vec::with_capacity(messages.len());
    let mut run: Vec<M> = Vec::new();
    let mut places: HashMap<String, usize> = HashMap::new();
    let flush = |run: &mut Vec<M>, out: &mut Vec<M>, places: &HashMap<String, usize>| {
        if run.iter().all(|r| places.contains_key(r.call_id())) {
            run.sort_by_key(|r| places[r.call_id()]);
        }
        out.append(run);
    };
    for m in messages {
        if m.role() == Role::Tool {
            run.push(m);
            continue;
        }
        flush(&mut run, &mut out, &places);
        if m.role() == Role::Assistant {
            places.clear();
            for (i, call) in m.calls().iter().enumerate() {
                if let Some(id) = &call.id {
                    places.entry(id.clone()).or_insert(i);
                }
            }
        }
        out.push(m);
    }
    flush(&mut run, &mut out, &places);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn msgs(value: Value) -> Vec<ChatMessage> {
        serde_json::from_value(value).expect("valid messages")
    }

    fn err(value: Value) -> String {
        normalize_messages(&msgs(value)).unwrap_err().to_string()
    }

    #[test]
    fn normalizes_text_images_and_reasoning() {
        let conv = normalize_messages(&msgs(json!([
            {"role": "system", "content": [{"type": "text", "text": "a"}, {"type": "input_text", "text": "b"}]},
            {"role": "user", "content": [
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
                {"type": "image_url", "image_url": "https://x/y.png"}
            ]},
            {"role": "assistant", "content": null, "reasoning": "hmm",
             "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": {"x": 1}}}]},
            {"role": "tool", "tool_call_id": "c1", "content": {"ok": true}}
        ])))
        .unwrap();
        assert_eq!(conv.messages[0].text("\n\n"), "a\n\nb");
        assert_eq!(conv.images.len(), 2);
        assert_eq!(conv.images[0].location, "messages[1].content[1]");
        assert_eq!(conv.images[1].url, "https://x/y.png");
        assert_eq!(conv.messages[2].reasoning.as_deref(), Some("hmm"));
        assert_eq!(
            conv.messages[2].tool_calls[0].function.arguments,
            r#"{"x":1}"#
        );
        assert_eq!(conv.messages[3].text(""), r#"{"ok": true}"#);
    }

    #[test]
    fn rejects_invalid_messages() {
        assert_eq!(err(json!([])), "messages must be a non-empty array");
        assert_eq!(
            err(
                json!([{"role": "assistant", "content": [{"type": "image_url", "image_url": {"url": "u"}}]}])
            ),
            "messages[0]: images can only be in user messages and tool results"
        );
        assert_eq!(
            err(json!([{"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]}])),
            "messages[0]: input_audio content is not supported (text and image_url are)"
        );
        assert_eq!(
            err(json!([{"role": "user", "content": [{"type": "weird"}]}])),
            "messages[0]: unsupported content part type 'weird'"
        );
        assert_eq!(
            err(json!([{"role": "user", "content": ["plain"]}])),
            "messages[0]: content parts must be objects"
        );
        assert_eq!(
            err(json!([{"role": "user", "content": [{"type": "text", "text": 3}]}])),
            "messages[0]: text part without a string text"
        );
        assert_eq!(
            err(json!([{"role": "user", "content": 5}])),
            "messages[0]: content must be a string, or text and image parts"
        );
        assert_eq!(
            err(json!([{"role": "system", "content": {"a": 1}}])),
            "messages[0]: content must be a string or text parts"
        );
        assert_eq!(
            err(json!([{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}])),
            "messages[0].content[0]: image_url needs a url"
        );
        assert_eq!(
            err(json!([{"role": "user", "content": "x"},
                       {"role": "assistant", "tool_calls": [{"function": {"arguments": "{}"}}]}])),
            "messages[1].tool_calls[0]: expected function.name"
        );
    }

    #[test]
    fn rejects_unpaired_tool_messages() {
        assert_eq!(
            err(
                json!([{"role": "user", "content": "x"}, {"role": "tool", "tool_call_id": "a", "content": "r"}])
            ),
            "messages[1]: a tool message must follow an assistant message with tool_calls"
        );
        assert_eq!(
            err(json!([
                {"role": "user", "content": "x"},
                {"role": "assistant", "tool_calls": [{"id": "a", "function": {"name": "f"}}]},
                {"role": "tool", "tool_call_id": "b", "content": "r"}
            ])),
            "messages[2]: tool_call_id 'b' does not match a call of the preceding assistant message"
        );
        assert_eq!(
            err(json!([
                {"role": "user", "content": "x"},
                {"role": "assistant", "tool_calls": [{"id": "a", "function": {"name": "f"}}]},
                {"role": "user", "content": "y"}
            ])),
            "messages[1]: tool_calls must be followed by tool messages with their results"
        );
    }

    #[test]
    fn final_message_rules() {
        let conv = normalize_messages(&[ChatMessage::user("hi")]).unwrap();
        assert!(check_final(&conv.messages, false).is_ok());
        assert_eq!(
            check_final(&conv.messages, true).unwrap_err().to_string(),
            "continue_final_message requires a final assistant message"
        );
        let conv =
            normalize_messages(&[ChatMessage::user("hi"), ChatMessage::assistant("a")]).unwrap();
        assert!(check_final(&conv.messages, true).is_ok());
        assert!(check_final(&conv.messages, false).is_err());
    }

    #[test]
    fn tool_results_follow_call_order() {
        let conv = normalize_messages(&msgs(json!([
            {"role": "user", "content": "x"},
            {"role": "assistant", "tool_calls": [
                {"id": "a", "function": {"name": "f"}}, {"id": "b", "function": {"name": "g"}}]},
            {"role": "tool", "tool_call_id": "b", "content": "B"},
            {"role": "tool", "tool_call_id": "a", "content": "A"},
            {"role": "user", "content": "y"}
        ])))
        .unwrap();
        let ordered = in_call_order(conv.messages);
        let texts: Vec<String> = ordered.iter().map(|m| m.text("")).collect();
        assert_eq!(texts, ["x", "", "A", "B", "y"]);
    }

    #[test]
    fn request_options_and_checks() {
        let req: ChatRequest = serde_json::from_value(json!({
            "model": "m", "messages": [{"role": "user", "content": "x"}],
            "tools": [{"type": "function", "function": {"name": "f"}}],
            "tool_choice": {"type": "function", "function": {"name": "g"}},
            "response_format": {"type": "json_object"},
            "chat_template_kwargs": {"enable_thinking": false, "bogus": 1}
        }))
        .unwrap();
        assert_eq!(
            req.checked_tool_choice().unwrap_err().to_string(),
            "tool_choice names an unknown function 'g'"
        );
        assert_eq!(
            req.response_schema().unwrap(),
            Some(json!({"type": "object"}))
        );
        assert_eq!(
            template_options(&req, &[]).unwrap_err().to_string(),
            "unsupported chat_template_kwargs: ['bogus']"
        );
        let opts = template_options(&req, &["bogus"]).unwrap();
        assert_eq!(
            thinking_mode(&opts.kwargs, None, ThinkingMode::Thinking).unwrap(),
            ThinkingMode::Chat
        );
        assert_eq!(
            thinking_mode(&Map::new(), Some(&json!("none")), ThinkingMode::Thinking).unwrap(),
            ThinkingMode::Chat
        );
        let levels = [("low", "low"), ("high", "high")];
        assert_eq!(effort_level(&json!(" HIGH "), &levels).unwrap(), "high");
        assert_eq!(
            effort_level(&json!("mega"), &levels)
                .unwrap_err()
                .to_string(),
            "Invalid reasoning effort: mega, should be one of ['high', 'low']"
        );
        assert!(serde_json::from_value::<ToolChoice>(json!("sometimes")).is_err());
    }
}
