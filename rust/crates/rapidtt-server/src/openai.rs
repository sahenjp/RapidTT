//! `POST /v1/chat/completions`.

use std::convert::Infallible;

use axum::response::sse::Event;
use axum::response::{IntoResponse, Response};
use axum::Json;
use rapidtt_formats::{ChatRequest, Delta, ParsedToolCall};
use serde_json::{json, Map, Value};

use crate::error::ApiError;
use crate::generate::{boolean, field, Options, Run};
use crate::{now, sse, AppState, ReasoningField};

fn reasoning(mode: ReasoningField, text: &str) -> Map<String, Value> {
    let names: &[&str] = match mode {
        ReasoningField::ReasoningContent => &["reasoning_content"],
        ReasoningField::Reasoning => &["reasoning"],
        ReasoningField::Both => &["reasoning_content", "reasoning"],
    };
    names.iter().map(|n| (n.to_string(), json!(text))).collect()
}

fn delta_object(mode: ReasoningField, delta: &Delta, calls: &[ParsedToolCall]) -> Value {
    let index = |id: &str| calls.iter().position(|c| c.id == id).unwrap_or(0);
    match delta {
        Delta::Reasoning(text) => Value::Object(reasoning(mode, text)),
        Delta::Content(text) => json!({"content": text}),
        Delta::ToolStart { id, name } => {
            let i = index(id);
            let mut call = json!({"index": i, "id": id, "type": "function",
                                  "function": {"name": name, "arguments": ""}});
            if let Some(namespace) = calls.get(i).and_then(|c| c.namespace.as_ref()) {
                call["namespace"] = json!(namespace);
            }
            json!({"tool_calls": [call]})
        }
        Delta::ToolArgs { id, arguments } => {
            json!({"tool_calls": [{"index": index(id), "function": {"arguments": arguments}}]})
        }
    }
}

fn finish_reason(run: &Run) -> &'static str {
    if run.hit_length() {
        "length"
    } else if run.tool_calls().is_empty() {
        "stop"
    } else {
        "tool_calls"
    }
}

fn usage(run: &Run) -> Value {
    json!({
        "prompt_tokens": run.prompt_tokens,
        "completion_tokens": run.completion_tokens,
        "total_tokens": run.prompt_tokens + run.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": run.cached_tokens},
    })
}

/// Brings wire spellings into the shape `ChatRequest` reads.
fn normalize(body: &mut Map<String, Value>) -> Result<(), ApiError> {
    for name in ["model", "continue_final_message"] {
        if body.get(name).is_some_and(Value::is_null) {
            body.remove(name);
        }
    }
    if let Some(Value::Object(thinking)) = body.get("thinking") {
        let mode = match thinking.get("type").and_then(Value::as_str) {
            Some("enabled") => "thinking",
            Some("disabled") => "chat",
            _ => return Err(ApiError::bad("thinking.type must be enabled or disabled")),
        };
        let budget = (mode == "thinking")
            .then(|| thinking.get("budget_tokens").cloned())
            .flatten()
            .filter(|v| !v.is_null());
        body.insert("thinking".into(), json!(mode));
        if let Some(budget) = budget {
            body.entry("thinking_budget").or_insert(budget);
        }
    }
    Ok(())
}

/// Merges a literal `extra_body` of OpenAI SDKs; top-level fields win.
fn merge_extra_body(mut body: Map<String, Value>) -> Map<String, Value> {
    if let Some(Value::Object(extra)) = body.remove("extra_body") {
        for (key, value) in extra {
            body.entry(key).or_insert(value);
        }
    }
    body
}

pub(crate) async fn chat(state: AppState, body: Value) -> Result<Response, ApiError> {
    let Value::Object(body) = body else {
        return Err(ApiError::bad("request body must be a JSON object"));
    };
    let mut body = merge_extra_body(body);
    normalize(&mut body)?;
    let spec = state.engine.model_spec();
    let opts = Options::parse(&body, state.config.default_temperature, spec)?;
    let stream = boolean(&body, "stream", false)?;
    let include_usage = match field(&body, "stream_options") {
        None => false,
        Some(Value::Object(o)) if stream => boolean(o, "include_usage", false)?,
        Some(Value::Object(_)) => {
            return Err(ApiError::bad(
                "stream_options is only allowed with stream=true",
            ))
        }
        Some(_) => return Err(ApiError::bad("stream_options must be an object")),
    };

    let chat: ChatRequest = serde_json::from_value(Value::Object(body))
        .map_err(rapidtt_formats::EncodingError::from)?;
    let model = state.resolve_model(&chat.model)?;
    let run = Run::start(&state, chat, opts).await?;
    let id = format!("chatcmpl-{}", uuid::Uuid::new_v4().simple());

    if stream {
        let include_usage = include_usage || state.config.force_include_usage;
        Ok(stream_reply(state, run, id, model, include_usage))
    } else {
        full_reply(state, run, id, model).await
    }
}

async fn full_reply(
    state: AppState,
    mut run: Run,
    id: String,
    model: String,
) -> Result<Response, ApiError> {
    let mut thought = String::new();
    let mut content = String::new();
    while let Some(step) = run.step().await {
        for delta in step? {
            match delta {
                Delta::Reasoning(text) => thought.push_str(&text),
                Delta::Content(text) => content.push_str(&text),
                _ => {}
            }
        }
    }

    let mut message = Map::new();
    message.insert("role".into(), json!("assistant"));
    let only_calls = content.is_empty() && !run.tool_calls().is_empty();
    message.insert("content".into(), json!((!only_calls).then_some(content)));
    if run.thinking {
        message.extend(reasoning(state.config.reasoning_field, &thought));
    }
    let calls: Vec<Value> = run
        .tool_calls()
        .iter()
        .map(|c| {
            let mut call = json!({"id": c.id, "type": "function",
                                  "function": {"name": c.name, "arguments": c.arguments}});
            if let Some(namespace) = &c.namespace {
                call["namespace"] = json!(namespace);
            }
            call
        })
        .collect();
    if !calls.is_empty() {
        message.insert("tool_calls".into(), Value::Array(calls));
    }
    Ok(Json(json!({
        "id": id,
        "object": "chat.completion",
        "created": now(),
        "model": model,
        "choices": [{"index": 0, "message": message, "logprobs": null,
                     "finish_reason": finish_reason(&run)}],
        "usage": usage(&run),
    }))
    .into_response())
}

fn data(value: &Value) -> Result<Event, Infallible> {
    Ok(Event::default().data(value.to_string()))
}

fn stream_reply(
    state: AppState,
    mut run: Run,
    id: String,
    model: String,
    include_usage: bool,
) -> Response {
    let base =
        json!({"id": id, "object": "chat.completion.chunk", "created": now(), "model": model});
    let chunk = move |delta: Value, finish: Option<&str>| {
        let mut out = base.clone();
        out["choices"] =
            json!([{"index": 0, "delta": delta, "logprobs": null, "finish_reason": finish}]);
        out
    };
    let mode = state.config.reasoning_field;
    let events = async_stream::stream! {
        yield data(&chunk(json!({"role": "assistant", "content": ""}), None));
        while let Some(step) = run.step().await {
            match step {
                Ok(deltas) => {
                    for delta in &deltas {
                        yield data(&chunk(delta_object(mode, delta, run.tool_calls()), None));
                    }
                }
                Err(err) => {
                    yield data(&err.openai_body());
                    yield Ok(Event::default().data("[DONE]"));
                    return;
                }
            }
        }
        yield data(&chunk(json!({}), Some(finish_reason(&run))));
        if include_usage {
            let mut last = chunk(json!({}), None);
            last["choices"] = json!([]);
            last["usage"] = usage(&run);
            yield data(&last);
        }
        yield Ok(Event::default().data("[DONE]"));
    };
    sse(events, state.config.heartbeat_secs, || {
        Event::default().comment("keep-alive")
    })
}
