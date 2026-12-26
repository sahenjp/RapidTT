//! Core RapidTT host runtime: safe kernel ops, sampler, scheduler, model catalog, and engine traits.

pub mod engine;
pub mod error;
mod mock;
pub mod models;
pub mod ops;
pub mod sampler;
pub mod scheduler;

pub use engine::{BoxFuture, EngineHealth, GenerateRequest, InferenceEngine, StreamChunk};
pub use error::{CoreError, Result};
pub use mock::MockEngine;
pub use models::{
    find_model, levels_for_machine, parse_model_spec, LevelFit, MachineInfo, ModelSpec,
    PrecisionLevel, PrecisionProfile, MODELS,
};
pub use sampler::{HostSampler, Pcg64, SamplingParams, TokenLogprob};
pub use scheduler::{
    AdmittedSlot, BatchScheduler, ExecutionMode, FinishReason, ReuseReason, SlotPrefixPool,
    SlotState, StepSlice,
};
