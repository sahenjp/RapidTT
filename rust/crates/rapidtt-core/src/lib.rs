//! Core RapidTT host runtime: safe kernel ops, sampler, scheduler, model catalog, and engine traits.

pub mod engine;
pub mod error;
pub mod host_pool;
mod mock;
pub mod models;
pub mod ops;
pub mod paged_kv;
pub mod prefix_cache;
pub mod radix_kv;
pub mod sampler;
pub mod scheduler;
pub mod think_guard;

pub use engine::{BoxFuture, EngineHealth, GenerateRequest, InferenceEngine, StreamChunk};
pub use error::{CoreError, Result};
pub use host_pool::{HostKVPool, HostReason, KvTransfer};
pub use mock::MockEngine;
pub use models::{
    find_model, levels_for_machine, parse_model_spec, LevelFit, MachineInfo, ModelSpec,
    PrecisionLevel, PrecisionProfile, MODELS,
};
pub use paged_kv::{PagedKVAllocator, INVALID_PAGE};
pub use prefix_cache::{PlanReason, Resident};
pub use radix_kv::{hash_block, RadixKVTree, BLOCK_TOKENS, ROOT_HASH};
pub use sampler::{HostSampler, Pcg64, SamplingParams, TokenLogprob};
pub use scheduler::{
    AdmittedSlot, BatchScheduler, ExecutionMode, FinishReason, ReuseReason, SlotPrefixPool,
    SlotState, StepSlice,
};
pub use think_guard::{
    parse_budgets, BudgetBucket, Budgets, GuardConfig, LoopDetector, LoopGuardMode, ThinkGuard,
};
