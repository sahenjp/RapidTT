//! OpenAI- and Anthropic-compatible HTTP/SSE server over an `InferenceEngine`.

use std::convert::Infallible;
use std::io;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::rejection::BytesRejection;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, Uri};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::Stream;
use rapidtt_core::{parse_budgets, GuardConfig, InferenceEngine};
use rapidtt_formats::{ChatFormat, ModelFamily};
use serde_json::{json, Value};
use tower_http::cors::{AllowHeaders, AllowOrigin, Any, CorsLayer};
use tower_http::trace::TraceLayer;

mod anthropic;
mod error;
mod generate;
mod openai;
mod tokenizer;

pub use error::ApiError;
pub use rapidtt_core::LoopGuardMode;
pub use rapidtt_formats::ThinkingMode;
pub use tokenizer::{MockTokenizer, TokenDecoder, Tokenizer};

/// Message field that carries reasoning in OpenAI replies.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ReasoningField {
    #[default]
    ReasoningContent,
    Reasoning,
    Both,
}

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub api_key: Option<String>,
    /// Model id to report; `None` uses the engine's.
    pub served_model_name: Option<String>,
    pub strict_model_name: bool,
    pub max_queue_size: usize,
    pub max_body_bytes: usize,
    /// CORS origins; `*` allows any, empty sends no CORS headers.
    pub allowed_origins: Vec<String>,
    /// Overrides the model's own default.
    pub default_temperature: Option<f64>,
    pub default_thinking_mode: ThinkingMode,
    /// Completion budget of requests that set none, clamped to the context.
    pub default_max_tokens: usize,
    pub reasoning_field: ReasoningField,
    /// SSE keep-alive interval; 0 disables it.
    pub heartbeat_secs: u64,
    pub force_include_usage: bool,
    /// Thinking-token cap (`N` or `low=N,high=N,max=N,default=N`); `None` disables.
    pub thinking_budget: Option<String>,
    /// Repetition-loop guard mode; `Off` disables.
    pub loop_guard: LoopGuardMode,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 8001,
            api_key: None,
            served_model_name: None,
            strict_model_name: false,
            max_queue_size: 64,
            max_body_bytes: 256 << 20,
            allowed_origins: vec!["*".into()],
            default_temperature: None,
            default_thinking_mode: ThinkingMode::Thinking,
            default_max_tokens: 4096,
            reasoning_field: ReasoningField::default(),
            heartbeat_secs: 15,
            force_include_usage: false,
            thinking_budget: None,
            loop_guard: LoopGuardMode::Off,
        }
    }
}

#[derive(Clone)]
pub struct AppState {
    config: Arc<ServerConfig>,
    guard: GuardConfig,
    engine: Arc<dyn InferenceEngine>,
    tokenizer: Arc<dyn Tokenizer>,
    format: Arc<dyn ChatFormat + Send + Sync>,
    model: Arc<str>,
    created: u64,
}

impl AppState {
    /// Fails if the engine's model has no chat format or guard settings are invalid.
    pub fn new(
        config: ServerConfig,
        engine: Arc<dyn InferenceEngine>,
        tokenizer: Arc<dyn Tokenizer>,
    ) -> io::Result<Self> {
        let family = ModelFamily::from_model_name(engine.model_name()).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("no chat format for model '{}'", engine.model_name()),
            )
        })?;
        let budgets = parse_budgets(config.thinking_budget.as_deref())
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
        let guard = GuardConfig {
            budgets,
            mode: config.loop_guard,
            ..GuardConfig::default()
        };
        guard
            .validate()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
        let model = config
            .served_model_name
            .as_deref()
            .unwrap_or_else(|| engine.model_name())
            .into();
        Ok(Self {
            config: Arc::new(config),
            guard,
            format: Arc::from(family.format()),
            engine,
            tokenizer,
            model,
            created: now(),
        })
    }

    /// Returns the model name to echo, or 404 for unknown names in strict mode.
    fn resolve_model(&self, requested: &str) -> Result<String, ApiError> {
        if requested.is_empty() || requested == &*self.model {
            Ok(self.model.to_string())
        } else if self.config.strict_model_name {
            Err(ApiError::new(
                StatusCode::NOT_FOUND,
                format!("The model `{requested}` does not exist."),
            )
            .with_code("model_not_found"))
        } else {
            Ok(requested.to_string())
        }
    }

    fn authorize(&self, headers: &HeaderMap) -> Result<(), ApiError> {
        let Some(key) = self.config.api_key.as_deref() else {
            return Ok(());
        };
        let text = |name: &str| headers.get(name).and_then(|v| v.to_str().ok());
        let bearer = text("authorization").and_then(|v| {
            let (scheme, token) = v.split_once(' ')?;
            scheme.eq_ignore_ascii_case("bearer").then(|| token.trim())
        });
        if [bearer, text("x-api-key")]
            .into_iter()
            .flatten()
            .any(|given| same_bytes(given.as_bytes(), key.as_bytes()))
        {
            Ok(())
        } else {
            Err(
                ApiError::new(StatusCode::UNAUTHORIZED, "Incorrect API key provided.")
                    .with_code("invalid_api_key"),
            )
        }
    }
}

/// Compares without an early exit on the first differing byte.
fn same_bytes(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0, |d, (x, y)| d | (x ^ y)) == 0
}

pub(crate) fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

pub(crate) fn sse<S>(events: S, heartbeat_secs: u64, ping: fn() -> Event) -> Response
where
    S: Stream<Item = Result<Event, Infallible>> + Send + 'static,
{
    let stream = Sse::new(events);
    if heartbeat_secs == 0 {
        stream.into_response()
    } else {
        stream
            .keep_alive(
                KeepAlive::new()
                    .interval(Duration::from_secs(heartbeat_secs))
                    .event(ping()),
            )
            .into_response()
    }
}

fn parse_body(body: Result<Bytes, BytesRejection>) -> Result<Value, ApiError> {
    let bytes = body.map_err(|e| ApiError::new(e.status(), e.body_text()))?;
    serde_json::from_slice(&bytes).map_err(|e| ApiError::bad(format!("invalid JSON: {e}")))
}

async fn health(State(state): State<AppState>) -> Response {
    let health = state.engine.health().await;
    let ready = health.as_ref().is_ok_and(|h| h.ready);
    let (active, queued) = health
        .as_ref()
        .map_or((0, 0), |h| (h.active_slots, h.queued_requests));
    let status = if ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (
        status,
        Json(json!({
            "status": if ready { "ok" } else { "unhealthy" },
            "ready": ready,
            "model": &*state.model,
            "context_length": state.engine.model_spec().context_length,
            "active": active,
            "queued": queued,
        })),
    )
        .into_response()
}

async fn models(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(err) = state.authorize(&headers) {
        return err.openai();
    }
    Json(json!({"object": "list", "data": [{
        "id": &*state.model,
        "object": "model",
        "created": state.created,
        "owned_by": "rapidtt",
        "max_model_len": state.engine.model_spec().context_length,
    }]}))
    .into_response()
}

async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let reply = async {
        state.authorize(&headers)?;
        openai::chat(state.clone(), parse_body(body)?).await
    };
    reply.await.unwrap_or_else(|err: ApiError| err.openai())
}

async fn messages(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let reply = async {
        state.authorize(&headers)?;
        anthropic::create(state.clone(), parse_body(body)?).await
    };
    reply.await.unwrap_or_else(|err: ApiError| err.anthropic())
}

/// Picks the error envelope of the API a path belongs to.
fn route_error(path: &str, error: ApiError) -> Response {
    if path == "/v1/messages" || path.starts_with("/v1/messages/") {
        error.anthropic()
    } else {
        error.openai()
    }
}

async fn unknown_route(method: Method, uri: Uri) -> Response {
    let message = format!("unknown route {method} {}", uri.path());
    route_error(uri.path(), ApiError::new(StatusCode::NOT_FOUND, message))
}

async fn wrong_method(method: Method, uri: Uri) -> Response {
    let message = format!("method {method} not allowed for {}", uri.path());
    let error = ApiError::new(StatusCode::METHOD_NOT_ALLOWED, message);
    route_error(uri.path(), error)
}

fn cors(origins: &[String]) -> Option<CorsLayer> {
    if origins.iter().all(|o| o.is_empty()) {
        return None;
    }
    let allow = if origins.iter().any(|o| o == "*") {
        AllowOrigin::from(Any)
    } else {
        AllowOrigin::list(origins.iter().filter_map(|o| HeaderValue::from_str(o).ok()))
    };
    Some(
        CorsLayer::new()
            .allow_origin(allow)
            .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
            // SDKs add `x-stainless-*` headers, and `*` would not cover Authorization.
            .allow_headers(AllowHeaders::mirror_request()),
    )
}

pub fn build_router(state: AppState) -> Router {
    let cors = cors(&state.config.allowed_origins);
    let router = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/messages", post(messages))
        .fallback(unknown_route)
        .method_not_allowed_fallback(wrong_method)
        .layer(DefaultBodyLimit::max(state.config.max_body_bytes))
        .layer(TraceLayer::new_for_http())
        .with_state(state);
    match cors {
        Some(layer) => router.layer(layer),
        None => router,
    }
}

async fn shutdown_signal() {
    if let Err(err) = tokio::signal::ctrl_c().await {
        tracing::error!(%err, "cannot listen for Ctrl-C");
        std::future::pending::<()>().await;
    }
}

/// Serves until Ctrl-C, with the byte-level `MockTokenizer`.
///
/// Engines with a real vocabulary need [`AppState::new`] and [`build_router`].
pub async fn serve(config: ServerConfig, engine: Arc<dyn InferenceEngine>) -> io::Result<()> {
    let tokenizer = Arc::new(MockTokenizer {
        eos_token_id: engine.model_spec().eos_token_id,
    });
    let address = (config.host.clone(), config.port);
    let state = AppState::new(config, engine, tokenizer)?;
    let listener = tokio::net::TcpListener::bind(address).await?;
    tracing::info!(address = %listener.local_addr()?, model = %state.model, "listening");
    axum::serve(listener, build_router(state))
        .with_graceful_shutdown(shutdown_signal())
        .await
}
