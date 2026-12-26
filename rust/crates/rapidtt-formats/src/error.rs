use thiserror::Error;

/// A request that the model's official encoding rejects.
///
/// Every instance is a client error: servers answer it with HTTP 400 and [`EncodingError::message`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{message}")]
pub struct EncodingError {
    message: String,
}

impl EncodingError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    pub fn message(&self) -> &str {
        &self.message
    }
}

impl From<serde_json::Error> for EncodingError {
    fn from(err: serde_json::Error) -> Self {
        Self::new(format!("invalid request: {err}"))
    }
}

pub(crate) fn bad<T>(message: impl Into<String>) -> Result<T, EncodingError> {
    Err(EncodingError::new(message))
}
