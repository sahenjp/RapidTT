//! HTTP tests against `build_router` on an ephemeral loopback port.

use std::sync::Arc;
use std::time::Duration;

use rapidtt_core::{
    BoxFuture, EngineHealth, FinishReason, GenerateRequest, InferenceEngine, MockEngine, ModelSpec,
    Result, StreamChunk,
};
use rapidtt_formats::Piece;
use rapidtt_server::{
    build_router, AppState, LoopGuardMode, MockTokenizer, ReasoningField, ServerConfig,
    TokenDecoder, Tokenizer,
};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::mpsc;

const MODEL: &str = "qwen4-35b-a3b";

/// One token per character, so scripted replies can spell markup.
struct CharTokenizer;

impl Tokenizer for CharTokenizer {
    fn encode(&self, pieces: &[Piece]) -> Vec<i32> {
        pieces
            .iter()
            .flat_map(|p| match p {
                Piece::Control(c) => c.chars().collect::<Vec<_>>(),
                Piece::Text(t) => t.chars().collect(),
            })
            .map(|c| c as i32)
            .collect()
    }

    fn decoder(&self) -> Box<dyn TokenDecoder> {
        Box::new(CharDecoder)
    }
}

struct CharDecoder;

impl TokenDecoder for CharDecoder {
    fn push(&mut self, id: i32) -> String {
        char::from_u32(id as u32).into_iter().collect()
    }
}

/// Replies with a fixed text, cut at `max_tokens`.
struct ScriptedEngine {
    inner: MockEngine,
    reply: &'static str,
    cached: usize,
    finish: FinishReason,
}

impl InferenceEngine for ScriptedEngine {
    fn model_name(&self) -> &str {
        self.inner.model_name()
    }

    fn model_spec(&self) -> &'static ModelSpec {
        self.inner.model_spec()
    }

    fn generate_stream(
        &self,
        request: GenerateRequest,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<Result<StreamChunk>>>> {
        let chars: Vec<char> = self.reply.chars().collect();
        let stops = &request.sampling.stop_token_ids;
        let stopped = chars.iter().position(|&c| stops.contains(&(c as i32)));
        let total = stopped
            .map_or(chars.len(), |i| i + 1)
            .min(request.max_tokens);
        let cut = total < chars.len();
        let (tx, rx) = mpsc::channel(total.max(1));
        for (i, c) in chars.into_iter().take(total).enumerate() {
            let finished = i + 1 == total;
            let reason = if stopped == Some(i) {
                FinishReason::Stop
            } else if cut {
                FinishReason::Length
            } else {
                self.finish
            };
            tx.try_send(Ok(StreamChunk {
                token_id: c as i32,
                logprob: None,
                finished,
                finish_reason: finished.then_some(reason),
                reuse_reason: None,
                cached_tokens: if i == 0 { self.cached } else { 0 },
            }))
            .unwrap();
        }
        Box::pin(async move { Ok(rx) })
    }

    fn health(&self) -> BoxFuture<'_, Result<EngineHealth>> {
        self.inner.health()
    }
}

async fn serve(state: AppState) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap().to_string();
    tokio::spawn(async move { axum::serve(listener, build_router(state)).await });
    address
}

async fn mock(config: ServerConfig) -> String {
    let engine = Arc::new(MockEngine::new(MODEL).unwrap());
    let tokenizer = Arc::new(MockTokenizer {
        eos_token_id: engine.model_spec().eos_token_id,
    });
    serve(AppState::new(config, engine, tokenizer).unwrap()).await
}

async fn scripted(reply: &'static str) -> String {
    scripted_with(reply, 0, FinishReason::Eos).await
}

async fn scripted_with(reply: &'static str, cached: usize, finish: FinishReason) -> String {
    scripted_config(ServerConfig::default(), reply, cached, finish).await
}

async fn scripted_config(
    config: ServerConfig,
    reply: &'static str,
    cached: usize,
    finish: FinishReason,
) -> String {
    let engine = Arc::new(ScriptedEngine {
        inner: MockEngine::new(MODEL).unwrap(),
        reply,
        cached,
        finish,
    });
    let state = AppState::new(config, engine, Arc::new(CharTokenizer)).unwrap();
    serve(state).await
}

/// Sends an HTTP/1.0 request, so that the body is unchunked and ends with the connection.
async fn send(
    address: &str,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &str,
) -> (u16, String) {
    let mut request = format!(
        "{method} {path} HTTP/1.0\r\nHost: {address}\r\nContent-Length: {}\r\n",
        body.len()
    );
    for (name, value) in headers {
        request += &format!("{name}: {value}\r\n");
    }
    request += "\r\n";
    request += body;
    let mut stream = TcpStream::connect(address).await.unwrap();
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut reply = String::new();
    stream.read_to_string(&mut reply).await.unwrap();
    let (head, body) = reply.split_once("\r\n\r\n").unwrap();
    let status = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    (status, body.to_string())
}

async fn post(address: &str, path: &str, body: Value) -> (u16, Value) {
    let (status, text) = send(address, "POST", path, &[], &body.to_string()).await;
    (status, serde_json::from_str(&text).unwrap())
}

/// Returns the `(event, data)` pairs of an SSE body.
fn events(body: &str) -> Vec<(String, String)> {
    body.split("\n\n")
        .filter_map(|block| {
            let mut event = String::new();
            let mut data = None;
            for line in block.lines() {
                if let Some(v) = line.strip_prefix("event: ") {
                    event = v.into();
                } else if let Some(v) = line.strip_prefix("data: ") {
                    data = Some(v.to_string());
                }
            }
            Some((event, data?))
        })
        .collect()
}

fn hello(extra: Value) -> Value {
    let mut body = json!({"messages": [{"role": "user", "content": "hello"}], "max_tokens": 5});
    for (k, v) in extra.as_object().unwrap() {
        body[k.as_str()] = v.clone();
    }
    body
}

#[tokio::test(flavor = "multi_thread")]
async fn health_and_models() {
    let address = mock(ServerConfig::default()).await;
    let (status, body) = send(&address, "GET", "/health", &[], "").await;
    let health: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(status, 200);
    assert_eq!(health["status"], "ok");
    assert_eq!(health["model"], MODEL);
    assert_eq!(health["active"], 0);
    assert_eq!(health["queued"], 0);

    let (status, body) = send(&address, "GET", "/v1/models", &[], "").await;
    let models: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(status, 200);
    assert_eq!(models["object"], "list");
    assert_eq!(models["data"][0]["id"], MODEL);
}

#[tokio::test(flavor = "multi_thread")]
async fn chat_completion() {
    let address = mock(ServerConfig::default()).await;
    let (status, reply) = post(&address, "/v1/chat/completions", hello(json!({}))).await;
    assert_eq!(status, 200, "{reply}");
    assert_eq!(reply["object"], "chat.completion");
    assert_eq!(reply["choices"][0]["finish_reason"], "length");
    assert_eq!(reply["usage"]["completion_tokens"], 5);
    let thought = reply["choices"][0]["message"]["reasoning_content"]
        .as_str()
        .unwrap();
    assert!(thought.contains(" t"), "{reply}");
}

#[tokio::test(flavor = "multi_thread")]
async fn chat_completion_stream_with_usage() {
    let address = mock(ServerConfig {
        reasoning_field: ReasoningField::Both,
        ..ServerConfig::default()
    })
    .await;
    let body = hello(json!({"stream": true, "stream_options": {"include_usage": true}}));
    let (status, text) = send(
        &address,
        "POST",
        "/v1/chat/completions",
        &[],
        &body.to_string(),
    )
    .await;
    assert_eq!(status, 200, "{text}");
    let events = events(&text);
    assert_eq!(events.last().unwrap().1, "[DONE]");
    let chunks: Vec<Value> = events[..events.len() - 1]
        .iter()
        .map(|(_, data)| serde_json::from_str(data).unwrap())
        .collect();
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    assert!(chunks.iter().any(|c| {
        let delta = &c["choices"][0]["delta"];
        delta["reasoning"].is_string() && delta["reasoning"] == delta["reasoning_content"]
    }));
    let last = chunks.last().unwrap();
    assert_eq!(last["choices"], json!([]));
    assert_eq!(last["usage"]["completion_tokens"], 5);
    assert_eq!(
        chunks[chunks.len() - 2]["choices"][0]["finish_reason"],
        "length"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn authentication() {
    let address = mock(ServerConfig {
        api_key: Some("secret".into()),
        ..ServerConfig::default()
    })
    .await;
    let body = hello(json!({})).to_string();
    for path in ["/v1/chat/completions", "/v1/messages"] {
        let (status, _) = send(&address, "POST", path, &[], &body).await;
        assert_eq!(status, 401, "{path}");
        let wrong = [("Authorization", "Bearer secre")];
        let (status, _) = send(&address, "POST", path, &wrong, &body).await;
        assert_eq!(status, 401, "{path}");
        for right in [("Authorization", "Bearer secret"), ("x-api-key", "secret")] {
            let (status, reply) = send(&address, "POST", path, &[right], &body).await;
            assert_eq!(status, 200, "{path}: {reply}");
        }
    }
    assert_eq!(send(&address, "GET", "/v1/models", &[], "").await.0, 401);
    assert_eq!(send(&address, "GET", "/health", &[], "").await.0, 200);
}

#[tokio::test(flavor = "multi_thread")]
async fn invalid_requests() {
    let address = mock(ServerConfig {
        strict_model_name: true,
        max_body_bytes: 1024,
        ..ServerConfig::default()
    })
    .await;
    let chat = "/v1/chat/completions";
    for body in [
        json!({"messages": []}),
        json!({}),
        hello(json!({"max_tokens": 0})),
        hello(json!({"temperature": -1})),
        hello(json!({"n": 2})),
        hello(json!({"logprobs": true})),
        hello(json!({"chat_template_kwargs": {"bogus": 1}})),
        hello(json!({"stream_options": {"include_usage": true}})),
    ] {
        let (status, reply) = post(&address, chat, body.clone()).await;
        assert_eq!(status, 400, "{body} -> {reply}");
        assert_eq!(reply["error"]["type"], "invalid_request_error");
    }
    assert_eq!(send(&address, "POST", chat, &[], "{").await.0, 400);
    let (status, reply) = post(&address, chat, hello(json!({"model": "other"}))).await;
    assert_eq!(status, 404);
    assert_eq!(reply["error"]["code"], "model_not_found");
    let big = hello(json!({"user": "x".repeat(2000)})).to_string();
    assert_eq!(send(&address, "POST", chat, &[], &big).await.0, 413);
    assert_eq!(send(&address, "GET", chat, &[], "").await.0, 405);
    assert_eq!(send(&address, "GET", "/nope", &[], "").await.0, 404);

    let (status, reply) = post(&address, "/v1/messages", json!({"messages": []})).await;
    assert_eq!(status, 400);
    assert_eq!(reply["type"], "error");
}

const TOOL_REPLY: &str = "plan</think>\n\nSure.\n\n<tool_call>\n<function=get_weather>\n\
<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call><|im_end|>";

fn weather(extra: Value) -> Value {
    let mut body = json!({
        "max_tokens": 1000,
        "messages": [{"role": "user", "content": "weather?"}],
        "tools": [{"name": "get_weather", "input_schema":
            {"type": "object", "properties": {"city": {"type": "string"}}}}],
    });
    for (k, v) in extra.as_object().unwrap() {
        body[k.as_str()] = v.clone();
    }
    body
}

#[tokio::test(flavor = "multi_thread")]
async fn chat_tool_call() {
    let address = scripted(TOOL_REPLY).await;
    let mut body = weather(json!({}));
    body["tools"] = json!([{"type": "function", "function": {"name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]);
    let (status, reply) = post(&address, "/v1/chat/completions", body).await;
    assert_eq!(status, 200, "{reply}");
    let choice = &reply["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(choice["message"]["reasoning_content"], "plan");
    let call = &choice["message"]["tool_calls"][0]["function"];
    assert_eq!(call["name"], "get_weather");
    let arguments: Value = serde_json::from_str(call["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(arguments, json!({"city": "Paris"}));
}

#[tokio::test(flavor = "multi_thread")]
async fn messages_reply_blocks() {
    let address = scripted(TOOL_REPLY).await;
    let (status, reply) = post(&address, "/v1/messages", weather(json!({}))).await;
    assert_eq!(status, 200, "{reply}");
    assert_eq!(reply["type"], "message");
    assert_eq!(reply["role"], "assistant");
    assert_eq!(reply["stop_reason"], "tool_use");
    let content = reply["content"].as_array().unwrap();
    assert_eq!(content[0]["type"], "thinking");
    assert_eq!(content[0]["thinking"], "plan");
    assert_eq!(content[1]["type"], "text");
    assert_eq!(content[2]["type"], "tool_use");
    assert_eq!(content[2]["input"], json!({"city": "Paris"}));
}

#[tokio::test(flavor = "multi_thread")]
async fn messages_stream() {
    let address = scripted(TOOL_REPLY).await;
    let body = weather(json!({"stream": true})).to_string();
    let (status, text) = send(&address, "POST", "/v1/messages", &[], &body).await;
    assert_eq!(status, 200, "{text}");
    let events: Vec<(String, Value)> = events(&text)
        .into_iter()
        .map(|(e, d)| (e, serde_json::from_str(&d).unwrap()))
        .collect();
    assert_eq!(events.first().unwrap().0, "message_start");
    assert_eq!(events.last().unwrap().0, "message_stop");

    let collect = |kind: &str, field: &str| -> String {
        events
            .iter()
            .filter(|(_, d)| d["delta"]["type"] == kind)
            .filter_map(|(_, d)| d["delta"][field].as_str())
            .collect()
    };
    assert_eq!(collect("thinking_delta", "thinking"), "plan");
    assert!(collect("text_delta", "text").contains("Sure."));
    let input: Value = serde_json::from_str(&collect("input_json_delta", "partial_json")).unwrap();
    assert_eq!(input, json!({"city": "Paris"}));

    let kinds: Vec<&str> = events
        .iter()
        .filter(|(e, _)| e == "content_block_start")
        .filter_map(|(_, d)| d["content_block"]["type"].as_str())
        .collect();
    assert_eq!(kinds, ["thinking", "text", "tool_use"]);
    let stops = events.iter().filter(|(e, _)| e == "content_block_stop");
    assert_eq!(stops.count(), 3);
    let delta = &events[events.len() - 2];
    assert_eq!(delta.0, "message_delta");
    assert_eq!(delta.1["delta"]["stop_reason"], "tool_use");
}

#[tokio::test(flavor = "multi_thread")]
async fn stop_sequences_and_length() {
    let address = scripted("thought</think>\n\nalpha STOP beta<|im_end|>").await;
    let body = hello(json!({"max_tokens": 1000, "stop_sequences": ["STOP"]}));
    let (_, reply) = post(&address, "/v1/messages", body).await;
    assert_eq!(reply["stop_reason"], "stop_sequence", "{reply}");
    assert_eq!(reply["stop_sequence"], "STOP");
    assert_eq!(reply["content"][1]["text"], "\n\nalpha ");

    let (_, reply) = post(&address, "/v1/messages", hello(json!({}))).await;
    assert_eq!(reply["stop_reason"], "max_tokens", "{reply}");
}

#[tokio::test(flavor = "multi_thread")]
async fn forced_tool_choice() {
    let address =
        scripted("\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>").await;
    let choice = json!({"type": "tool", "name": "get_weather"});
    let (status, reply) = post(
        &address,
        "/v1/messages",
        weather(json!({"tool_choice": choice})),
    )
    .await;
    assert_eq!(status, 200, "{reply}");
    assert_eq!(
        reply["content"][0]["input"],
        json!({"city": "Oslo"}),
        "{reply}"
    );

    let thinking = json!({"type": "enabled", "budget_tokens": 8000});
    let (status, _) = post(
        &address,
        "/v1/messages",
        weather(json!({"tool_choice": choice, "thinking": thinking})),
    )
    .await;
    assert_eq!(status, 400);
}

#[tokio::test(flavor = "multi_thread")]
async fn concurrent_requests_queue_for_slots() {
    let address = Arc::new(mock(ServerConfig::default()).await);
    let tasks: Vec<_> = (0..24)
        .map(|_| {
            let address = Arc::clone(&address);
            tokio::spawn(async move {
                post(&address, "/v1/chat/completions", hello(json!({})))
                    .await
                    .0
            })
        })
        .collect();
    for task in tasks {
        assert_eq!(task.await.unwrap(), 200);
    }
}

/// Writes a request and leaves the connection open without reading the reply.
async fn open(address: &str, body: &Value) -> TcpStream {
    let body = body.to_string();
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {address}\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let mut stream = TcpStream::connect(address).await.unwrap();
    stream.write_all(request.as_bytes()).await.unwrap();
    stream
}

async fn wait_for_load(address: &str, active: u64, queued: u64) {
    let wait = async {
        loop {
            let (_, body) = send(address, "GET", "/health", &[], "").await;
            let health: Value = serde_json::from_str(&body).unwrap();
            if health["active"] == active && health["queued"] == queued {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    };
    tokio::time::timeout(Duration::from_secs(30), wait)
        .await
        .unwrap_or_else(|_| panic!("never reached {active} active and {queued} queued"));
}

#[tokio::test(flavor = "multi_thread")]
async fn disconnects_do_not_fail_queued_requests() {
    let address = mock(ServerConfig::default()).await;
    let long = hello(json!({"max_tokens": 500_000, "ignore_eos": true}));
    let mut running = Vec::new();
    for _ in 0..8 {
        running.push(open(&address, &long).await);
    }
    wait_for_load(&address, 8, 0).await;
    let abandoned = open(&address, &long).await;
    wait_for_load(&address, 8, 1).await;
    let patient = {
        let address = address.clone();
        tokio::spawn(async move { post(&address, "/v1/chat/completions", hello(json!({}))).await })
    };
    wait_for_load(&address, 8, 2).await;

    drop(abandoned);
    drop(running);
    let (status, reply) = tokio::time::timeout(Duration::from_secs(30), patient)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(status, 200, "{reply}");
    wait_for_load(&address, 0, 0).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn accepted_spellings() {
    let address = mock(ServerConfig::default()).await;
    for extra in [
        json!({"model": null, "continue_final_message": null}),
        json!({"top_k": 5.0}),
        json!({"thinking": {"type": "enabled"}}),
        json!({"thinking": {"type": "disabled"}}),
        json!({"top_logprobs": 0, "min_tokens": 0}),
    ] {
        let (status, reply) = post(&address, "/v1/chat/completions", hello(extra.clone())).await;
        assert_eq!(status, 200, "{extra} -> {reply}");
    }
    for extra in [
        json!({"min_tokens": -5}),
        json!({"top_logprobs": 2}),
        json!({"top_k": 5.5}),
        json!({"thinking": {"type": "sometimes"}}),
    ] {
        let (status, reply) = post(&address, "/v1/chat/completions", hello(extra.clone())).await;
        assert_eq!(status, 400, "{extra} -> {reply}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn context_boundary_leaves_room_for_the_last_token() {
    let address = scripted("x").await;
    let chat = "/v1/chat/completions";
    let (_, reply) = post(&address, chat, hello(json!({}))).await;
    let prompt = reply["usage"]["prompt_tokens"].as_u64().unwrap();
    let context = MockEngine::new(MODEL).unwrap().model_spec().context_length as u64;
    let room = context + 1 - prompt;
    let (status, reply) = post(&address, chat, hello(json!({"max_tokens": room}))).await;
    assert_eq!(status, 200, "{reply}");
    let (status, _) = post(&address, chat, hello(json!({"max_tokens": room + 1}))).await;
    assert_eq!(status, 400);
}

#[tokio::test(flavor = "multi_thread")]
async fn stop_tokens_and_cancellation() {
    let address = scripted("thought</think>\n\nab#cd").await;
    let body = hello(json!({"max_tokens": 1000, "stop_token_ids": ['#' as i32]}));
    let (_, reply) = post(&address, "/v1/chat/completions", body).await;
    assert_eq!(
        reply["choices"][0]["message"]["content"], "\n\nab",
        "{reply}"
    );
    assert_eq!(reply["choices"][0]["finish_reason"], "stop");

    let address = scripted_with("ab", 0, FinishReason::Cancelled).await;
    let (_, reply) = post(&address, "/v1/chat/completions", hello(json!({}))).await;
    assert_eq!(reply["choices"][0]["finish_reason"], "length", "{reply}");
}

const TWO_CALLS: &str = "plan</think>\n\n<tool_call>\n<function=get_weather>\n\
<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n\
<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call><|im_end|>";

#[tokio::test(flavor = "multi_thread")]
async fn second_tool_call_ends_a_serial_reply() {
    let address = scripted(TWO_CALLS).await;
    let choice = json!({"type": "auto", "disable_parallel_tool_use": true});
    let body = weather(json!({"tool_choice": choice}));
    let (_, reply) = post(&address, "/v1/messages", body).await;
    assert_eq!(reply["stop_reason"], "tool_use", "{reply}");
    let content = reply["content"].as_array().unwrap();
    assert_eq!(
        content.iter().filter(|b| b["type"] == "tool_use").count(),
        1
    );
    let generated = reply["usage"]["output_tokens"].as_u64().unwrap();
    let before_oslo = TWO_CALLS.find("Oslo").unwrap() as u64;
    assert!(generated < before_oslo, "{reply}");
}

#[tokio::test(flavor = "multi_thread")]
async fn tool_only_reply_has_null_content() {
    let address = scripted(TWO_CALLS).await;
    let mut body = weather(json!({}));
    body["tools"] = json!([{"type": "function", "function": {"name": "get_weather"}}]);
    let (_, reply) = post(&address, "/v1/chat/completions", body).await;
    let message = &reply["choices"][0]["message"];
    assert!(message["tool_calls"].is_array(), "{reply}");
    assert_eq!(message["content"], Value::Null, "{reply}");
}

#[tokio::test(flavor = "multi_thread")]
async fn message_start_usage_matches_the_final_usage() {
    let address = scripted_with("thought</think>\n\nok<|im_end|>", 7, FinishReason::Eos).await;
    let body = hello(json!({"stream": true, "max_tokens": 1000})).to_string();
    let (_, text) = send(&address, "POST", "/v1/messages", &[], &body).await;
    let events = events(&text);
    let data = |kind: &str| -> Value {
        let (_, data) = events.iter().find(|(e, _)| e == kind).unwrap();
        serde_json::from_str(data).unwrap()
    };
    let start = &data("message_start")["message"]["usage"];
    let last = &data("message_delta")["usage"];
    assert_eq!(start["cache_read_input_tokens"], 7);
    for name in ["input_tokens", "cache_read_input_tokens"] {
        assert_eq!(start[name], last[name], "{name}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn unknown_message_routes_and_cors() {
    let address = mock(ServerConfig::default()).await;
    let path = "/v1/messages/count_tokens";
    let (status, reply) = post(&address, path, hello(json!({}))).await;
    assert_eq!(status, 404);
    assert_eq!(reply["type"], "error");
    assert_eq!(reply["error"]["type"], "not_found_error");

    let asked = "authorization,x-stainless-lang,openai-project";
    let headers = [
        ("Origin", "http://example.test"),
        ("Access-Control-Request-Method", "POST"),
        ("Access-Control-Request-Headers", asked),
    ];
    let mut stream = TcpStream::connect(&address).await.unwrap();
    let mut request = "OPTIONS /v1/chat/completions HTTP/1.0\r\n".to_string();
    for (name, value) in headers {
        request += &format!("{name}: {value}\r\n");
    }
    request += "\r\n";
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut reply = String::new();
    stream.read_to_string(&mut reply).await.unwrap();
    assert!(
        reply.contains(&format!("access-control-allow-headers: {asked}")),
        "{reply}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn thinking_budget_and_loop_guard() {
    let cfg = ServerConfig {
        thinking_budget: Some("low=3,high=6".into()),
        ..ServerConfig::default()
    };
    let address = scripted_config(
        cfg,
        "abcdefghij</think>\n\nfinal answer<|im_end|>",
        0,
        FinishReason::Eos,
    )
    .await;

    // Default bucket falls back to high (6 reasoning tokens).
    let (status, reply) = post(
        &address,
        "/v1/chat/completions",
        hello(json!({"max_tokens": 100})),
    )
    .await;
    assert_eq!(status, 200, "{reply}");
    assert_eq!(reply["choices"][0]["finish_reason"], "length", "{reply}");
    assert_eq!(
        reply["choices"][0]["message"]["reasoning_content"],
        "abcdef"
    );
    assert_eq!(reply["usage"]["completion_tokens"], 6);

    // Low reasoning effort selects the 3-token budget bucket.
    let (status, reply) = post(
        &address,
        "/v1/chat/completions",
        hello(json!({"max_tokens": 100, "reasoning_effort": "low"})),
    )
    .await;
    assert_eq!(status, 200, "{reply}");
    assert_eq!(reply["choices"][0]["finish_reason"], "length", "{reply}");
    assert_eq!(reply["choices"][0]["message"]["reasoning_content"], "abc");
    assert_eq!(reply["usage"]["completion_tokens"], 3);

    // Replies within the thinking budget complete normally.
    let short_addr = scripted_config(
        ServerConfig {
            thinking_budget: Some("5".into()),
            ..ServerConfig::default()
        },
        "ok</think>\n\nhello<|im_end|>",
        0,
        FinishReason::Eos,
    )
    .await;
    let (status, reply) = post(
        &short_addr,
        "/v1/chat/completions",
        hello(json!({"max_tokens": 100})),
    )
    .await;
    assert_eq!(status, 200, "{reply}");
    assert_eq!(reply["choices"][0]["finish_reason"], "stop", "{reply}");
    assert_eq!(reply["choices"][0]["message"]["reasoning_content"], "ok");
    assert_eq!(reply["choices"][0]["message"]["content"], "\n\nhello");

    // Anthropic per-request thinking.budget_tokens enforces its own cap.
    let (status, reply) = post(
        &address,
        "/v1/messages",
        hello(json!({"max_tokens": 100, "thinking": {"type": "enabled", "budget_tokens": 4}})),
    )
    .await;
    assert_eq!(status, 200, "{reply}");
    assert_eq!(reply["stop_reason"], "max_tokens", "{reply}");
    assert_eq!(reply["content"][0]["thinking"], "abcd");
    assert_eq!(reply["usage"]["output_tokens"], 4);

    // Loop guard stops a repetitive reasoning stream before max_tokens.
    let repeat_reply: &'static str =
        Box::leak(format!("{}</think>done", "abcd".repeat(200)).into_boxed_str());
    let loop_addr = scripted_config(
        ServerConfig {
            loop_guard: LoopGuardMode::Think,
            ..ServerConfig::default()
        },
        repeat_reply,
        0,
        FinishReason::Eos,
    )
    .await;
    let (status, reply) = post(
        &loop_addr,
        "/v1/chat/completions",
        hello(json!({"max_tokens": 900})),
    )
    .await;
    assert_eq!(status, 200, "{reply}");
    assert_eq!(reply["choices"][0]["finish_reason"], "length", "{reply}");
    let out_tokens = reply["usage"]["completion_tokens"].as_u64().unwrap();
    assert!(
        out_tokens < 800,
        "loop guard should halt before full stream: {out_tokens}"
    );
}
