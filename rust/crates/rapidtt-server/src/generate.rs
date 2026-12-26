//! Request-to-engine pipeline shared by both APIs.

use axum::http::StatusCode;
use rapidtt_core::think_guard::GuardReason;
use rapidtt_core::{
    FinishReason, GenerateRequest, ModelSpec, SamplingParams, StreamChunk, ThinkGuard,
};
use rapidtt_formats::{
    ChatRequest, Delta, ParsedToolCall, Prompt, ReplyParser, StopMatcher, ThinkingMode,
};
use serde_json::{Map, Value};
use tokio::sync::mpsc;

use crate::error::ApiError;
use crate::tokenizer::TokenDecoder;
use crate::AppState;

/// Everything of a request beyond what prompt rendering reads.
pub(crate) struct Options {
    pub max_tokens: Option<usize>,
    pub thinking_budget: Option<usize>,
    pub sampling: SamplingParams,
    pub stops: Vec<String>,
    pub include_stop: bool,
    pub parallel_tool_calls: bool,
}

/// Returns a field that is present and not null.
pub(crate) fn field<'a>(body: &'a Map<String, Value>, name: &str) -> Option<&'a Value> {
    body.get(name).filter(|v| !v.is_null())
}

fn number(body: &Map<String, Value>, name: &str, default: f64) -> Result<f64, ApiError> {
    field(body, name).map_or(Ok(default), |v| {
        v.as_f64()
            .ok_or_else(|| ApiError::bad(format!("{name} must be a number")))
    })
}

fn integer(body: &Map<String, Value>, name: &str) -> Result<Option<i64>, ApiError> {
    field(body, name)
        .map(|v| {
            v.as_i64()
                .ok_or_else(|| ApiError::bad(format!("{name} must be an integer")))
        })
        .transpose()
}

/// Like `integer`, but also takes floats without a fraction, such as `5.0`.
fn whole(body: &Map<String, Value>, name: &str) -> Result<Option<i64>, ApiError> {
    let float = field(body, name)
        .filter(|v| v.is_f64())
        .and_then(Value::as_f64);
    match float {
        Some(f) if f.fract() == 0.0 && f.abs() <= i32::MAX.into() => Ok(Some(f as i64)),
        _ => integer(body, name),
    }
}

pub(crate) fn boolean(
    body: &Map<String, Value>,
    name: &str,
    default: bool,
) -> Result<bool, ApiError> {
    field(body, name).map_or(Ok(default), |v| {
        v.as_bool()
            .ok_or_else(|| ApiError::bad(format!("{name} must be a boolean")))
    })
}

fn stop_strings(body: &Map<String, Value>) -> Result<Vec<String>, ApiError> {
    let bad = || ApiError::bad("stop must be a string or an array of at most 64 strings");
    match field(body, "stop") {
        None => Ok(Vec::new()),
        Some(Value::String(s)) => Ok(vec![s.clone()]),
        Some(Value::Array(items)) if items.len() <= 64 => items
            .iter()
            .map(|v| v.as_str().map(str::to_string).ok_or_else(bad))
            .collect(),
        Some(_) => Err(bad()),
    }
}

impl Options {
    pub fn parse(
        body: &Map<String, Value>,
        default_temperature: Option<f64>,
        spec: &ModelSpec,
    ) -> Result<Self, ApiError> {
        let name = if field(body, "max_completion_tokens").is_some() {
            "max_completion_tokens"
        } else {
            "max_tokens"
        };
        let max_tokens = match integer(body, name)? {
            Some(n) if n < 1 => return Err(ApiError::bad("max_tokens must be a positive integer")),
            n => n.map(|n| n as usize),
        };
        let thinking_budget = match integer(body, "thinking_budget")? {
            Some(n) if n < 1 => {
                return Err(ApiError::bad("thinking_budget must be a positive integer"))
            }
            n => n.map(|n| n as usize),
        };
        if whole(body, "n")?.is_some_and(|n| n != 1) {
            return Err(ApiError::bad("only n=1 is supported"));
        }
        if boolean(body, "logprobs", false)? {
            return Err(ApiError::bad("logprobs are not supported"));
        }
        if whole(body, "top_logprobs")?.is_some_and(|n| n != 0) {
            return Err(ApiError::bad("top_logprobs requires logprobs=true"));
        }
        let min_tokens = usize::try_from(whole(body, "min_tokens")?.unwrap_or(0))
            .map_err(|_| ApiError::bad("min_tokens must not be negative"))?;

        let top_k = whole(body, "top_k")?.unwrap_or(spec.default_top_k.into());
        let top_k = i32::try_from(top_k).map_err(|_| ApiError::bad("top_k is out of range"))?;
        let temperature = default_temperature.unwrap_or(spec.default_temperature);
        let mut sampling = SamplingParams {
            temperature: number(body, "temperature", temperature)?,
            top_p: number(body, "top_p", spec.default_top_p)?,
            top_k,
            min_p: number(body, "min_p", spec.default_min_p)?,
            repetition_penalty: number(body, "repetition_penalty", 1.0)?,
            presence_penalty: number(body, "presence_penalty", 0.0)?,
            frequency_penalty: number(body, "frequency_penalty", 0.0)?,
            ignore_eos: boolean(body, "ignore_eos", false)?,
            min_tokens,
            ..SamplingParams::default()
        };
        if let Some(seed) = field(body, "seed") {
            sampling.seed = Some(
                seed.as_u64()
                    .or_else(|| seed.as_i64().map(|s| s as u64))
                    .ok_or_else(|| ApiError::bad("seed must be an integer"))?,
            );
        }
        if let Some(bias) = field(body, "logit_bias") {
            let bias = bias
                .as_object()
                .ok_or_else(|| ApiError::bad("logit_bias must be an object"))?;
            for (key, value) in bias {
                let (Ok(id), Some(value)) = (key.parse::<i32>(), value.as_f64()) else {
                    return Err(ApiError::bad("logit_bias maps token IDs to numbers"));
                };
                sampling.logit_bias.insert(id, value as f32);
            }
        }
        if let Some(ids) = field(body, "stop_token_ids") {
            sampling.stop_token_ids = serde_json::from_value(ids.clone())
                .map_err(|_| ApiError::bad("stop_token_ids must be an array of token IDs"))?;
        }

        Ok(Self {
            max_tokens,
            thinking_budget,
            sampling,
            stops: stop_strings(body)?,
            include_stop: boolean(body, "include_stop_str_in_output", false)?,
            parallel_tool_calls: boolean(body, "parallel_tool_calls", true)?,
        })
    }
}

fn reasoning_effort_value(chat: &ChatRequest) -> Option<u32> {
    let value = chat
        .chat_template_kwargs
        .as_ref()
        .and_then(|kw| kw.get("reasoning_effort"))
        .or(chat.reasoning_effort.as_ref())?;
    if let Some(n) = value.as_u64() {
        return u32::try_from(n).ok();
    }
    match value.as_str()?.trim().to_ascii_lowercase().as_str() {
        "low" | "minimal" => Some(50),
        "medium" | "high" | "xhigh" => Some(75),
        "max" => Some(100),
        _ => None,
    }
}

fn says_thinking(chat: &ChatRequest) -> bool {
    chat.thinking.is_some()
        || chat.reasoning_effort.is_some()
        || chat.chat_template_kwargs.as_ref().is_some_and(|kw| {
            [
                "thinking",
                "enable_thinking",
                "thinking_mode",
                "reasoning_effort",
            ]
            .iter()
            .any(|k| kw.contains_key(*k))
        })
}

fn render(state: &AppState, mut chat: ChatRequest) -> Result<Prompt, ApiError> {
    let chosen = says_thinking(&chat);
    if !chosen {
        chat.thinking = Some(state.config.default_thinking_mode);
    }
    let prompt = state.format.render(&chat)?;
    if prompt.forced.is_none() || !prompt.thinking {
        return Ok(prompt);
    }
    // Forcing a call after reasoning needs a second engine phase, which this server lacks.
    if chosen {
        return Err(ApiError::bad(
            "a tool_choice that forces a call is not supported with thinking; disable thinking",
        ));
    }
    chat.thinking = Some(ThinkingMode::Chat);
    Ok(state.format.render(&chat)?)
}

/// Forwards engine chunks without backpressure, so that slow readers do not hold engine slots.
fn drain(
    mut engine: mpsc::Receiver<rapidtt_core::Result<StreamChunk>>,
) -> mpsc::UnboundedReceiver<rapidtt_core::Result<StreamChunk>> {
    let (tx, rx) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        loop {
            tokio::select! {
                chunk = engine.recv() => {
                    if chunk.is_none_or(|c| tx.send(c).is_err()) {
                        break;
                    }
                }
                () = tx.closed() => break,
            }
        }
    });
    rx
}

/// One reply being generated and parsed.
pub(crate) struct Run {
    rx: mpsc::UnboundedReceiver<rapidtt_core::Result<StreamChunk>>,
    decoder: Box<dyn TokenDecoder>,
    parser: Box<dyn ReplyParser + Send>,
    stop: StopMatcher,
    parallel: bool,
    /// Stop tokens whose text is left out of the reply.
    hidden: Vec<i32>,
    /// Deltas of forced text, sent with the first step.
    pending: Vec<Delta>,
    guard: Option<ThinkGuard>,
    reasoning_tokens: usize,
    in_content: bool,
    max_tokens: usize,
    done: bool,
    length: bool,
    pub thinking: bool,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
}

impl Run {
    pub async fn start(
        state: &AppState,
        chat: ChatRequest,
        opts: Options,
    ) -> Result<Self, ApiError> {
        let effort = reasoning_effort_value(&chat);
        let prompt = render(state, chat)?;
        if !prompt.images.is_empty() {
            return Err(ApiError::bad("images are not supported by this server"));
        }
        let guard = state
            .guard
            .for_request(prompt.thinking, effort, opts.thinking_budget)?;
        let mut tokens = state.tokenizer.encode(&prompt.pieces);
        if let Some(forced) = &prompt.forced {
            tokens.extend(state.tokenizer.encode_model_text(forced));
        }
        let context = state.engine.model_spec().context_length;
        let n = tokens.len();
        // The last generated token is never fed back, so it needs no room.
        let room = (context + 1).saturating_sub(n);
        let max_tokens = opts
            .max_tokens
            .unwrap_or_else(|| state.config.default_max_tokens.min(room).max(1));
        if max_tokens > room {
            return Err(ApiError::bad(format!(
                "This model's maximum context length is {context} tokens. However, you requested \
                 {max_tokens} completion tokens and {n} prompt tokens."
            ))
            .with_code("context_length_exceeded"));
        }

        // A soft bound: the engine owns the queue.
        let queued = state.engine.health().await?.queued_requests;
        if queued >= state.config.max_queue_size.max(1) {
            return Err(ApiError::new(
                StatusCode::TOO_MANY_REQUESTS,
                "the request queue is full",
            ));
        }
        let hidden = if opts.include_stop {
            Vec::new()
        } else {
            opts.sampling.stop_token_ids.clone()
        };
        let engine = state
            .engine
            .generate_stream(GenerateRequest {
                prompt_tokens: tokens,
                max_tokens,
                sampling: opts.sampling,
                images: Vec::new(),
                direct_draw: false,
            })
            .await?;

        let mut parser = prompt.new_reply_parser();
        let pending = prompt
            .forced
            .as_deref()
            .map_or_else(Vec::new, |forced| parser.push(forced));
        Ok(Self {
            rx: drain(engine),
            decoder: state.tokenizer.decoder(),
            parser,
            stop: StopMatcher::new(opts.stops, opts.include_stop),
            parallel: opts.parallel_tool_calls,
            hidden,
            pending,
            guard,
            reasoning_tokens: 0,
            in_content: !prompt.thinking,
            max_tokens,
            done: false,
            length: false,
            thinking: prompt.thinking,
            prompt_tokens: n,
            completion_tokens: 0,
            cached_tokens: 0,
        })
    }

    /// Returns the deltas of the next engine chunk, or `None` after the last.
    pub async fn step(&mut self) -> Option<Result<Vec<Delta>, ApiError>> {
        if self.done {
            return None;
        }
        let mut deltas = std::mem::take(&mut self.pending);
        match self.rx.recv().await {
            Some(Err(err)) => {
                self.done = true;
                return Some(Err(err.into()));
            }
            Some(Ok(chunk)) => {
                self.completion_tokens += 1;
                self.cached_tokens = self.cached_tokens.max(chunk.cached_tokens);
                let before = deltas.len();
                if !self.hidden.contains(&chunk.token_id) {
                    let text = self.stop.push(&self.decoder.push(chunk.token_id));
                    deltas.extend(self.parser.push(&text));
                }
                if let Some(reason) = self.observe_guard(chunk.token_id, &deltas[before..]) {
                    self.length = true;
                    tracing::debug!(
                        ?reason,
                        reasoning_tokens = self.reasoning_tokens,
                        "think guard triggered"
                    );
                    self.close(&mut deltas);
                } else if self.stop.hit().is_some() {
                    self.close(&mut deltas);
                } else if chunk.finished {
                    self.length = matches!(
                        chunk.finish_reason,
                        Some(FinishReason::Length | FinishReason::Cancelled)
                    );
                    self.close(&mut deltas);
                }
            }
            None => {
                self.length = self.completion_tokens >= self.max_tokens;
                self.close(&mut deltas);
            }
        }
        if !self.parallel {
            if !self.done && self.parser.tool_calls().len() > 1 {
                self.close(&mut deltas);
            }
            let first = self.parser.tool_calls().first().map(|c| c.id.clone());
            deltas.retain(|d| match d {
                Delta::ToolStart { id, .. } | Delta::ToolArgs { id, .. } => {
                    Some(id) == first.as_ref()
                }
                _ => true,
            });
        }
        Some(Ok(deltas))
    }

    fn observe_guard(&mut self, token_id: i32, new_deltas: &[Delta]) -> Option<GuardReason> {
        let guard = self.guard.as_mut()?;
        let has_reasoning = new_deltas.iter().any(|d| matches!(d, Delta::Reasoning(_)));
        let has_content = new_deltas.iter().any(|d| !matches!(d, Delta::Reasoning(_)));
        if has_reasoning {
            self.reasoning_tokens += 1;
            if let Some(reason) = guard.reasoning(token_id, self.reasoning_tokens) {
                return Some(reason);
            }
        }
        if has_content {
            self.in_content = true;
            return guard.content(token_id);
        }
        if !has_reasoning && self.in_content {
            return guard.content(token_id);
        }
        None
    }

    fn close(&mut self, deltas: &mut Vec<Delta>) {
        self.done = true;
        // Tells the engine to stop, if it has not finished.
        self.rx.close();
        if self.stop.hit().is_none() {
            let mut rest = self.stop.push(&self.decoder.finish());
            rest.push_str(&self.stop.finish());
            deltas.extend(self.parser.push(&rest));
        }
        deltas.extend(self.parser.finish());
    }

    pub fn tool_calls(&self) -> &[ParsedToolCall] {
        let calls = self.parser.tool_calls();
        if self.parallel {
            calls
        } else {
            &calls[..calls.len().min(1)]
        }
    }

    pub fn stop_hit(&self) -> Option<&str> {
        self.stop.hit()
    }

    /// Returns whether the reply ran out of tokens.
    pub fn hit_length(&self) -> bool {
        self.length
    }
}
