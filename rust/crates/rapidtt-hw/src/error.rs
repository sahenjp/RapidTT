//! Error types for `rapidtt-hw`.

use thiserror::Error;

/// Unified error type returned by `rapidtt-hw` operations.
#[derive(Debug, Error)]
pub enum HwError {
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("memory budget exceeded: {0}")]
    BudgetExceeded(String),

    #[error("kernel placement failed: {0}")]
    PlacementFailed(String),

    #[error("device not found: {0}")]
    DeviceNotFound(String),

    #[error("DMA error: {0}")]
    DmaError(String),

    #[error("mailbox timed out waiting for {expected} after {timeout_secs:.3}s")]
    MailboxTimeout { expected: u32, timeout_secs: f64 },

    #[error("protocol error: {0}")]
    Protocol(String),

    #[error("ELF error: {0}")]
    Elf(String),

    #[error("core error: {0}")]
    Core(#[from] rapidtt_core::CoreError),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, HwError>;
