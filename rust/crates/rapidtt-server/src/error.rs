//! API errors with OpenAI and Anthropic envelopes.

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use rapidtt_core::CoreError;
use rapidtt_formats::EncodingError;
use serde_json::{json, Value};

#[derive(Debug, Clone)]
pub struct ApiError {
    pub status: StatusCode,
    pub message: String,
    pub code: Option<&'static str>,
}

impl ApiError {
    pub fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
            code: None,
        }
    }

    pub fn bad(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, message)
    }

    pub fn with_code(mut self, code: &'static str) -> Self {
        self.code = Some(code);
        self
    }

    pub fn openai_body(&self) -> Value {
        let kind = if self.status.is_server_error() {
            "server_error"
        } else {
            "invalid_request_error"
        };
        let code = self
            .code
            .map_or_else(|| json!(self.status.as_u16()), |c| json!(c));
        json!({"error": {"message": self.message, "type": kind, "param": null, "code": code}})
    }

    pub fn anthropic_body(&self) -> Value {
        let kind = match self.status.as_u16() {
            400 => "invalid_request_error",
            401 => "authentication_error",
            403 => "permission_error",
            404 => "not_found_error",
            413 => "request_too_large",
            429 => "rate_limit_error",
            503 | 529 => "overloaded_error",
            _ => "api_error",
        };
        json!({"type": "error", "error": {"type": kind, "message": self.message}})
    }

    pub fn openai(&self) -> Response {
        (self.status, Json(self.openai_body())).into_response()
    }

    pub fn anthropic(&self) -> Response {
        (self.status, Json(self.anthropic_body())).into_response()
    }
}

impl From<EncodingError> for ApiError {
    fn from(err: EncodingError) -> Self {
        Self::bad(err.message())
    }
}

impl From<CoreError> for ApiError {
    fn from(err: CoreError) -> Self {
        match err {
            CoreError::InvalidArgument(_) | CoreError::SamplingError(_) => {
                Self::bad(err.to_string())
            }
            _ => Self::new(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
        }
    }
}
