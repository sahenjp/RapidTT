//! `POST /v1/messages`, translated onto the chat pipeline like `rapidtt/anthropic_adapter.py`.

use std::convert::Infallible;

use axum::response::sse::Event;
use axum::response::{IntoResponse, Response};
use axum::Json;
use rapidtt_formats::{ChatRequest, Delta};
use serde_json::{json, Map, Value};

use crate::error::ApiError;
use crate::generate::{boolean, field, Options, Run};
use crate::{sse, AppState};

/// Returns a content part for a text or image block, `None` for blocks that are left out.
fn part(block: &Value, place: &str) -> Result<Option<Value>, ApiError> {
    match block["type"].as_str() {
        Some("text") => Ok(Some(
            json!({"type": "text", "text": block["text"].as_str().unwrap_or("")}),
        )),
        Some("image") => {
            let source = &block["source"];
            let url = match (source["type"].as_str(), &source["url"], &source["data"]) {
                (Some("url"), Value::String(url), _) => url.clone(),
                (Some("base64"), _, Value::String(data)) => format!("data:;base64,{data}"),
                _ => {
                    return Err(ApiError::bad(format!(
                        "{place}: an image needs a source of type base64 with data, or of type url"
                    )))
                }
            };
            Ok(Some(
                json!({"type": "image_url", "image_url": {"url": url}}),
            ))
        }
        Some("document") => Err(ApiError::bad(format!(
            "{place}: document blocks are not supported"
        ))),
        _ => Ok(None),
    }
}

/// Joins parts into one string, or keeps them as parts when there are images.
fn join(parts: Vec<Value>) -> Value {
    if parts.iter().all(|p| p["type"] == "text") {
        let texts: Vec<&str> = parts.iter().filter_map(|p| p["text"].as_str()).collect();
        Value::String(texts.join("\n\n"))
    } else {
        Value::Array(parts)
    }
}

fn content(value: &Value, place: &str) -> Result<Value, ApiError> {
    match value {
        Value::String(_) => Ok(value.clone()),
        Value::Array(blocks) if blocks.iter().all(Value::is_object) => {
            let mut parts = Vec::new();
            for (i, block) in blocks.iter().enumerate() {
                parts.extend(part(block, &format!("{place}.content[{i}]"))?);
            }
            Ok(join(parts))
        }
        _ => Err(ApiError::bad(format!(
            "{place}: content must be a string or an array of blocks"
        ))),
    }
}

fn tool_result(block: &Value, place: &str) -> Result<Value, ApiError> {
    let mut result = match &block["content"] {
        Value::Null => Value::String(String::new()),
        other => content(other, place)?,
    };
    if block["is_error"] == true {
        result = match result {
            Value::String(text) => Value::String(format!("[tool error] {text}")),
            Value::Array(mut parts) => {
                parts.insert(0, json!({"type": "text", "text": "[tool error]"}));
                Value::Array(parts)
            }
            other => other,
        };
    }
    Ok(
        json!({"role": "tool", "tool_call_id": block["tool_use_id"].as_str().unwrap_or(""),
              "content": result}),
    )
}

fn user_turn(blocks: &[Value], at: usize, out: &mut Vec<Value>) -> Result<(), ApiError> {
    let mut parts = Vec::new();
    for (j, block) in blocks.iter().enumerate() {
        let place = format!("messages[{at}].content[{j}]");
        if block["type"] == "tool_result" {
            out.push(tool_result(block, &place)?);
        } else {
            parts.extend(part(block, &place)?);
        }
    }
    if !parts.is_empty() {
        out.push(json!({"role": "user", "content": join(parts)}));
    }
    Ok(())
}

fn assistant_turn(blocks: &[Value]) -> Value {
    let (mut thought, mut text, mut calls) = (String::new(), String::new(), Vec::new());
    for block in blocks {
        match block["type"].as_str() {
            Some("thinking") => thought.push_str(block["thinking"].as_str().unwrap_or("")),
            Some("text") => text.push_str(block["text"].as_str().unwrap_or("")),
            Some("tool_use") => {
                let input = match &block["input"] {
                    Value::Null => json!({}),
                    other => other.clone(),
                };
                calls.push(
                    json!({"id": block["id"].as_str().unwrap_or(""), "type": "function",
                    "function": {"name": block["name"].as_str().unwrap_or(""),
                                 "arguments": input.to_string()}}),
                );
            }
            _ => {}
        }
    }
    let mut message = json!({"role": "assistant", "content": text});
    if !thought.is_empty() {
        message["reasoning_content"] = json!(thought);
    }
    if !calls.is_empty() {
        message["tool_calls"] = Value::Array(calls);
    }
    message
}

fn messages(body: &Map<String, Value>) -> Result<Vec<Value>, ApiError> {
    let Some(Value::Array(given)) = body.get("messages") else {
        return Err(ApiError::bad("messages must be an array"));
    };
    let mut out = Vec::new();
    if let Some(system) = field(body, "system") {
        let text = content(system, "system")?;
        if !text.is_string() {
            return Err(ApiError::bad(
                "system: images can only be in user messages and tool results",
            ));
        }
        if text != "" {
            out.push(json!({"role": "system", "content": text}));
        }
    }
    for (i, message) in given.iter().enumerate() {
        let role = match message["role"].as_str() {
            Some(role @ ("user" | "assistant")) => role,
            _ => {
                return Err(ApiError::bad(format!(
                    "messages[{i}]: role must be user or assistant"
                )))
            }
        };
        match &message["content"] {
            Value::String(text) => out.push(json!({"role": role, "content": text})),
            Value::Array(blocks) if role == "user" => user_turn(blocks, i, &mut out)?,
            Value::Array(blocks) => out.push(assistant_turn(blocks)),
            _ => {
                return Err(ApiError::bad(format!(
                    "messages[{i}]: content must be a string or an array of blocks"
                )))
            }
        }
    }
    Ok(out)
}

fn tools(value: &Value) -> Result<Vec<Value>, ApiError> {
    let given = value
        .as_array()
        .ok_or_else(|| ApiError::bad("tools must be an array"))?;
    let mut out = Vec::new();
    for (j, tool) in given.iter().enumerate() {
        let name = tool["name"].as_str().filter(|n| !n.is_empty());
        let Some(name) = name else {
            return Err(ApiError::bad(format!("tools[{j}] needs a name")));
        };
        let server_tool = !matches!(tool["type"].as_str(), None | Some("custom"));
        // Server tools have no client-side schema.
        if server_tool && tool.get("input_schema").is_none() {
            continue;
        }
        let schema = match &tool["input_schema"] {
            Value::Null => json!({"type": "object"}),
            other => other.clone(),
        };
        out.push(json!({"type": "function", "function": {"name": name,
            "description": tool["description"].as_str().unwrap_or(""), "parameters": schema}}));
    }
    Ok(out)
}

/// Turns an Anthropic request into an OpenAI-style chat body.
fn to_chat(body: &Map<String, Value>) -> Result<Map<String, Value>, ApiError> {
    let mut chat = Map::new();
    chat.insert("messages".into(), Value::Array(messages(body)?));
    for key in ["model", "max_tokens", "temperature", "top_p", "top_k"] {
        if let Some(value) = field(body, key) {
            chat.insert(key.into(), value.clone());
        }
    }
    if let Some(stops) = field(body, "stop_sequences") {
        chat.insert("stop".into(), stops.clone());
    }
    if let Some(value) = field(body, "tools") {
        let converted = tools(value)?;
        if !converted.is_empty() {
            chat.insert("tools".into(), Value::Array(converted));
        }
    }
    if let Some(Value::Object(choice)) = body.get("tool_choice") {
        let mapped = match choice.get("type").and_then(Value::as_str) {
            Some("any") => json!("required"),
            Some("none") => json!("none"),
            Some("tool") => json!({"type": "function",
                "function": {"name": choice.get("name").cloned().unwrap_or(Value::Null)}}),
            _ => json!("auto"),
        };
        chat.insert("tool_choice".into(), mapped);
        if choice.get("disable_parallel_tool_use") == Some(&Value::Bool(true)) {
            chat.insert("parallel_tool_calls".into(), json!(false));
        }
    }
    if let Some(Value::Object(thinking)) = body.get("thinking") {
        match thinking.get("type").and_then(Value::as_str) {
            Some("enabled") => {
                chat.insert("chat_template_kwargs".into(), json!({"thinking": true}));
                if let Some(budget) = thinking.get("budget_tokens").and_then(Value::as_i64) {
                    let effort = match budget {
                        32_000.. => "max",
                        4096.. => "high",
                        _ => "low",
                    };
                    chat.insert("reasoning_effort".into(), json!(effort));
                    chat.insert("thinking_budget".into(), json!(budget));
                }
            }
            Some("disabled") => {
                chat.insert("chat_template_kwargs".into(), json!({"thinking": false}));
            }
            _ => {}
        }
    }
    Ok(chat)
}

/// Returns a placeholder signature; clients require the field and it is never verified.
fn signature(text: &str) -> String {
    let hash = text.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    });
    format!("rapidtt-{hash:016x}")
}

fn input_object(arguments: &str) -> Value {
    match serde_json::from_str::<Value>(arguments) {
        Ok(value @ Value::Object(_)) => value,
        Ok(other) => json!({"value": other}),
        Err(_) => json!({"arguments": arguments}),
    }
}

fn stop_reason(run: &Run) -> &'static str {
    if run.stop_hit().is_some() {
        "stop_sequence"
    } else if run.hit_length() {
        "max_tokens"
    } else if run.tool_calls().is_empty() {
        "end_turn"
    } else {
        "tool_use"
    }
}

fn usage(run: &Run) -> Value {
    json!({
        "input_tokens": run.prompt_tokens.saturating_sub(run.cached_tokens),
        "output_tokens": run.completion_tokens,
        "cache_read_input_tokens": run.cached_tokens,
        "cache_creation_input_tokens": 0,
    })
}

pub(crate) async fn create(state: AppState, body: Value) -> Result<Response, ApiError> {
    let Value::Object(body) = body else {
        return Err(ApiError::bad("request body must be a JSON object"));
    };
    if body
        .get("max_tokens")
        .and_then(Value::as_u64)
        .is_none_or(|n| n < 1)
    {
        return Err(ApiError::bad(
            "max_tokens is required and must be a positive integer",
        ));
    }
    let stream = boolean(&body, "stream", false)?;
    let chat = to_chat(&body)?;
    let spec = state.engine.model_spec();
    let opts = Options::parse(&chat, state.config.default_temperature, spec)?;
    let chat: ChatRequest = serde_json::from_value(Value::Object(chat))
        .map_err(rapidtt_formats::EncodingError::from)?;
    let model = state.resolve_model(&chat.model)?;
    let run = Run::start(&state, chat, opts).await?;
    let id = format!("msg_{}", uuid::Uuid::new_v4().simple());

    if stream {
        Ok(stream_reply(state, run, id, model))
    } else {
        full_reply(run, id, model).await
    }
}

async fn full_reply(mut run: Run, id: String, model: String) -> Result<Response, ApiError> {
    let mut thought = String::new();
    let mut text = String::new();
    while let Some(step) = run.step().await {
        for delta in step? {
            match delta {
                Delta::Reasoning(t) => thought.push_str(&t),
                Delta::Content(t) => text.push_str(&t),
                _ => {}
            }
        }
    }
    let mut blocks = Vec::new();
    if !thought.is_empty() {
        blocks.push(
            json!({"type": "thinking", "thinking": thought, "signature": signature(&thought)}),
        );
    }
    if !text.is_empty() {
        blocks.push(json!({"type": "text", "text": text}));
    }
    for call in run.tool_calls() {
        blocks.push(json!({"type": "tool_use", "id": call.id, "name": call.name,
                           "input": input_object(&call.arguments)}));
    }
    Ok(Json(json!({
        "id": id, "type": "message", "role": "assistant", "model": model, "content": blocks,
        "stop_reason": stop_reason(&run), "stop_sequence": run.stop_hit(), "usage": usage(&run),
    }))
    .into_response())
}

fn event(kind: &str, mut body: Value) -> Result<Event, Infallible> {
    body["type"] = json!(kind);
    Ok(Event::default().event(kind).data(body.to_string()))
}

#[derive(PartialEq)]
enum Kind {
    Thinking(String),
    Text,
    Tool(String),
}

/// The content block that is open in a stream.
#[derive(Default)]
struct Blocks {
    next: usize,
    open: Option<Kind>,
}

impl Blocks {
    fn close(&mut self) -> Vec<Result<Event, Infallible>> {
        let Some(kind) = self.open.take() else {
            return Vec::new();
        };
        let index = self.next - 1;
        let mut out = Vec::new();
        if let Kind::Thinking(text) = kind {
            out.push(event(
                "content_block_delta",
                json!({"index": index, "delta": {"type": "signature_delta",
                                                 "signature": signature(&text)}}),
            ));
        }
        out.push(event("content_block_stop", json!({"index": index})));
        out
    }

    fn open(&mut self, kind: Kind, block: Value) -> Vec<Result<Event, Infallible>> {
        let mut out = self.close();
        out.push(event(
            "content_block_start",
            json!({"index": self.next, "content_block": block}),
        ));
        self.next += 1;
        self.open = Some(kind);
        out
    }

    fn delta(&self, delta: Value) -> Result<Event, Infallible> {
        event(
            "content_block_delta",
            json!({"index": self.next - 1, "delta": delta}),
        )
    }

    fn push(&mut self, delta: Delta) -> Vec<Result<Event, Infallible>> {
        let mut out = Vec::new();
        match delta {
            Delta::Reasoning(t) => {
                if !matches!(self.open, Some(Kind::Thinking(_))) {
                    out = self.open(
                        Kind::Thinking(String::new()),
                        json!({"type": "thinking", "thinking": ""}),
                    );
                }
                if let Some(Kind::Thinking(all)) = &mut self.open {
                    all.push_str(&t);
                }
                out.push(self.delta(json!({"type": "thinking_delta", "thinking": t})));
            }
            Delta::Content(t) => {
                if self.open != Some(Kind::Text) {
                    out = self.open(Kind::Text, json!({"type": "text", "text": ""}));
                }
                out.push(self.delta(json!({"type": "text_delta", "text": t})));
            }
            Delta::ToolStart { id, name } => {
                let block = json!({"type": "tool_use", "id": id, "name": name, "input": {}});
                out = self.open(Kind::Tool(id), block);
            }
            Delta::ToolArgs { id, arguments } => {
                if matches!(&self.open, Some(Kind::Tool(open)) if *open == id) {
                    out.push(
                        self.delta(json!({"type": "input_json_delta", "partial_json": arguments})),
                    );
                }
            }
        }
        out
    }
}

fn stream_reply(state: AppState, mut run: Run, id: String, model: String) -> Response {
    let events = async_stream::stream! {
        // The first engine chunk tells how much of the prompt was cached.
        let mut next = run.step().await;
        let mut start_usage = usage(&run);
        start_usage["output_tokens"] = json!(0);
        yield event("message_start", json!({"message": {
            "id": id, "type": "message", "role": "assistant", "model": model, "content": [],
            "stop_reason": null, "stop_sequence": null, "usage": start_usage}}));
        let mut blocks = Blocks::default();
        while let Some(step) = next {
            match step {
                Ok(deltas) => {
                    for delta in deltas {
                        for out in blocks.push(delta) {
                            yield out;
                        }
                    }
                }
                Err(err) => {
                    yield event("error", err.anthropic_body());
                    return;
                }
            }
            next = run.step().await;
        }
        for out in blocks.close() {
            yield out;
        }
        yield event("message_delta", json!({
            "delta": {"stop_reason": stop_reason(&run), "stop_sequence": run.stop_hit()},
            "usage": usage(&run)}));
        yield event("message_stop", json!({}));
    };
    sse(events, state.config.heartbeat_secs, || {
        Event::default().event("ping").data(r#"{"type":"ping"}"#)
    })
}
