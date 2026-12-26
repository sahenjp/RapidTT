//! Error types for `rapidtt-core`.

use thiserror::Error;

/// Unified error type returned by `rapidtt-core` operations.
#[derive(Debug, Error)]
pub enum CoreError {
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("{context}: expected length at least {expected}, got {actual}")]
    DimensionMismatch {
        context: &'static str,
        expected: usize,
        actual: usize,
    },

    #[error("FFI call {op} failed with status {code}")]
    FfiError { op: &'static str, code: i32 },

    #[error("sampling error: {0}")]
    SamplingError(String),

    #[error("scheduler error: {0}")]
    SchedulerError(String),

    #[error("out of KV pages: {0}")]
    OutOfPages(String),

    #[error("model error: {0}")]
    ModelError(String),

    #[error("engine error: {0}")]
    EngineError(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, CoreError>;
