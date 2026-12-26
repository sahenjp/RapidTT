//! Async inference engine interface.

use std::future::Future;
use std::pin::Pin;

use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::error::Result;
use crate::models::ModelSpec;
use crate::sampler::{SamplingParams, TokenLogprob};
use crate::scheduler::{FinishReason, ReuseReason};

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateRequest {
    pub prompt_tokens: Vec<i32>,
    pub max_tokens: usize,
    #[serde(default)]
    pub sampling: SamplingParams,
    #[serde(default)]
    pub images: Vec<(usize, usize)>,
    #[serde(default)]
    pub direct_draw: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamChunk {
    pub token_id: i32,
    pub logprob: Option<TokenLogprob>,
    pub finished: bool,
    pub finish_reason: Option<FinishReason>,
    pub reuse_reason: Option<ReuseReason>,
    pub cached_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineHealth {
    pub ready: bool,
    pub model: String,
    pub vocab_size: usize,
    pub context_length: usize,
    pub active_slots: usize,
    pub queued_requests: usize,
}

/// Object-safe asynchronous inference engine trait.
pub trait InferenceEngine: Send + Sync {
    fn model_name(&self) -> &str;
    fn model_spec(&self) -> &'static ModelSpec;
    fn generate_stream(
        &self,
        request: GenerateRequest,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<Result<StreamChunk>>>>;
    fn health(&self) -> BoxFuture<'_, Result<EngineHealth>>;
}
