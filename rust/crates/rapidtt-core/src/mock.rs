//! Deterministic CPU-only inference for development.

use std::collections::HashMap;
use std::sync::Arc;

use tokio::sync::{mpsc, Mutex};

use crate::engine::{BoxFuture, EngineHealth, GenerateRequest, InferenceEngine, StreamChunk};
use crate::error::{CoreError, Result};
use crate::models::{find_model, ModelSpec};
use crate::ops;
use crate::sampler::HostSampler;
use crate::scheduler::{
    AdmittedSlot, BatchScheduler, FinishReason, DEFAULT_REWIND_LIMIT, DRAFT_WIDTHS,
};

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn prompt_digest(tokens: &[i32]) -> u64 {
    let mut h = 0x517C_C1B7_2722_0A95_u64;
    for &t in tokens {
        h = splitmix64(h ^ (t as u64));
    }
    h
}

/// Generates deterministic synthetic logits using prompt state rotated via `ops::rotate`.
fn synthesize_logits_row(
    logits: &mut [f32],
    eos_token: i32,
    state_head: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    step_seed: u64,
) -> Result<i32> {
    ops::rotate(1, state_head, cos, sin)?;
    let vocab = logits.len();

    let mut best_id = 0i32;
    let mut best_val = f32::NEG_INFINITY;
    for k in 0..8usize {
        let lane = state_head[448 + k * 8];
        let mixed = splitmix64(step_seed ^ (k as u64) ^ (lane.to_bits() as u64));
        let mut tok = ((mixed % ((vocab as u64) - 8)) as i32) + 4;
        if tok == eos_token {
            tok = (tok + 1) % (vocab as i32);
        }
        let score = 4.0 - (k as f32) * 0.45 + (lane.abs() % 0.5);
        logits[tok as usize] = score;
        if score > best_val {
            best_val = score;
            best_id = tok;
        }
    }
    Ok(best_id)
}

struct Job {
    tx: mpsc::Sender<Result<StreamChunk>>,
    sampler: HostSampler,
    prompt_hash: u64,
    state_head: [f32; 512],
    direct_draw: bool,
    max_tokens: usize,
}

struct Queue {
    scheduler: BatchScheduler,
    waiting: HashMap<u64, Job>,
}

impl Queue {
    fn discard_closed(&mut self) {
        self.waiting.retain(|id, job| {
            if job.tx.is_closed() {
                self.scheduler.cancel(*id);
                return false;
            }
            true
        });
    }
}

#[derive(Clone)]
pub struct MockEngine {
    spec: &'static ModelSpec,
    queue: Arc<Mutex<Queue>>,
}

impl MockEngine {
    pub fn new(model_name: &str) -> Result<Self> {
        Self::with_slots(model_name, 8)
    }

    fn with_slots(model_name: &str, slots: usize) -> Result<Self> {
        let spec = find_model(model_name)
            .ok_or_else(|| CoreError::ModelError(format!("unknown model '{model_name}'")))?;
        Ok(Self {
            spec,
            queue: Arc::new(Mutex::new(Queue {
                scheduler: BatchScheduler::new(slots, 1, DEFAULT_REWIND_LIMIT)?,
                waiting: HashMap::new(),
            })),
        })
    }

    fn dispatch(&self, queue: &mut Queue) {
        queue.discard_closed();
        let sched = &mut queue.scheduler;
        // Enqueue validates the prompt and limit required by SlotState::new.
        for entry in sched.admit().expect("validated requests") {
            let mut job = queue.waiting.remove(&entry.request_id).expect("queued job");
            let slot = sched.slot_mut(entry.slot_id).expect("admitted slot");
            slot.fed = slot.prompt.len() - 1;
            tracing::debug!(model = self.spec.id, ?entry, "mock request admitted");
            let engine = self.clone();
            std::thread::spawn(move || {
                let result = engine.run(&mut job, entry);
                if !matches!(result, Ok(true)) {
                    let mut queue = engine.queue.blocking_lock();
                    queue.scheduler.cancel(entry.request_id);
                    queue.scheduler.retire_done();
                    engine.dispatch(&mut queue);
                }
                if let Err(error) = result {
                    let _ = job.tx.blocking_send(Err(error));
                }
            });
        }
    }

    // True means the slot was retired before sending the final chunk.
    fn run(&self, job: &mut Job, entry: AdmittedSlot) -> Result<bool> {
        let spec = self.spec;
        let cos: [f32; 32] = std::array::from_fn(|i| (i as f32 * 0.1).cos());
        let sin: [f32; 32] = std::array::from_fn(|i| (i as f32 * 0.1).sin());
        let draft_width = if spec.supports_dspark {
            DRAFT_WIDTHS[0]
        } else {
            0
        };
        let mut step = 0;
        let mut emitted = 0;
        while emitted < job.max_tokens && !job.tx.is_closed() {
            let n_drafts = draft_width.min(job.max_tokens - emitted - 1);
            let n_rows = n_drafts + 1;
            let mut rows = vec![-6.0; n_rows * spec.vocab_size];
            let mut drafts = Vec::with_capacity(n_drafts);
            for (r, row) in rows.chunks_exact_mut(spec.vocab_size).enumerate() {
                let seed = splitmix64(job.prompt_hash ^ step);
                step += 1;
                let argmax = synthesize_logits_row(
                    row,
                    spec.eos_token_id,
                    &mut job.state_head,
                    &cos,
                    &sin,
                    seed,
                )?;
                if r < n_drafts {
                    drafts.push(argmax);
                }
            }

            let (committed, lps) =
                job.sampler
                    .speculate(&rows, n_rows, &drafts, job.direct_draw)?;
            for (idx, token_id) in committed.into_iter().enumerate() {
                let finish_reason = {
                    let mut queue = self.queue.blocking_lock();
                    let slot = queue
                        .scheduler
                        .slot_mut(entry.slot_id)
                        .expect("active slot");
                    slot.advance_fed(1)?;
                    if !slot.commit(token_id)
                        && job.sampler.params().stop_token_ids.contains(&token_id)
                    {
                        slot.stop(FinishReason::Stop);
                    }
                    let reason = slot.finish;
                    if slot.done {
                        // A full output channel must not delay the next admission.
                        queue.scheduler.retire_done();
                        self.dispatch(&mut queue);
                    }
                    reason
                };
                let finished = finish_reason.is_some();
                let chunk = StreamChunk {
                    token_id,
                    logprob: lps.as_ref().and_then(|v| v.get(idx).cloned()),
                    finished,
                    finish_reason,
                    reuse_reason: (emitted == 0).then_some(entry.reason),
                    cached_tokens: if emitted == 0 { entry.cached_len } else { 0 },
                };
                emitted += 1;
                if job.tx.blocking_send(Ok(chunk)).is_err() || finished {
                    return Ok(finished);
                }
            }
        }
        Ok(false)
    }
}

impl InferenceEngine for MockEngine {
    fn model_name(&self) -> &str {
        self.spec.id
    }

    fn model_spec(&self) -> &'static ModelSpec {
        self.spec
    }

    fn generate_stream(
        &self,
        request: GenerateRequest,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<Result<StreamChunk>>>> {
        Box::pin(async move {
            if request.prompt_tokens.is_empty() {
                return Err(CoreError::InvalidArgument(
                    "prompt_tokens must not be empty".into(),
                ));
            }
            if request.max_tokens == 0 {
                return Err(CoreError::InvalidArgument("max_tokens must be >= 1".into()));
            }
            if request
                .prompt_tokens
                .len()
                .saturating_add(request.max_tokens - 1)
                > self.spec.context_length
            {
                return Err(CoreError::InvalidArgument(
                    "prompt + max_tokens - 1 exceeds context length".into(),
                ));
            }
            for &t in &request.prompt_tokens {
                if t < 0 || (t as usize) >= self.spec.vocab_size {
                    return Err(CoreError::InvalidArgument(format!(
                        "prompt token {t} out of vocab range"
                    )));
                }
            }

            let sampler = HostSampler::new(
                request.sampling,
                self.spec.vocab_size,
                self.spec.eos_token_id,
                self.spec.context_length,
                &request.prompt_tokens,
            )?;
            let mut state_head = [0.25; 512];
            for (lane, token) in state_head[448..].iter_mut().zip(&request.prompt_tokens) {
                *lane = ((token % 97) as f32) * 0.01 + 0.1;
            }
            let prompt_hash = prompt_digest(&request.prompt_tokens);
            let (tx, rx) = mpsc::channel(64);
            let mut queue = self.queue.lock().await;
            let id = queue.scheduler.enqueue(
                request.prompt_tokens,
                request.max_tokens,
                self.spec.eos_token_id,
                sampler.params().ignore_eos,
                !sampler.params().is_greedy(),
                request.images,
            )?;
            queue.waiting.insert(
                id,
                Job {
                    tx,
                    sampler,
                    prompt_hash,
                    state_head,
                    direct_draw: request.direct_draw,
                    max_tokens: request.max_tokens,
                },
            );
            self.dispatch(&mut queue);
            Ok(rx)
        })
    }

    fn health(&self) -> BoxFuture<'_, Result<EngineHealth>> {
        Box::pin(async move {
            let mut queue = self.queue.lock().await;
            queue.discard_closed();
            Ok(EngineHealth {
                ready: true,
                model: self.spec.id.to_string(),
                vocab_size: self.spec.vocab_size,
                context_length: self.spec.context_length,
                active_slots: queue.scheduler.active_count(),
                queued_requests: queue.scheduler.backlog(),
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SamplingParams;
    use tokio::time::{timeout, Duration};

    fn request(max_tokens: usize) -> GenerateRequest {
        GenerateRequest {
            prompt_tokens: vec![10, 11],
            max_tokens,
            sampling: SamplingParams {
                temperature: 0.0,
                ignore_eos: true,
                ..Default::default()
            },
            images: vec![],
            direct_draw: false,
        }
    }

    async fn wait_until(engine: &MockEngine, ready: impl Fn(&BatchScheduler) -> bool) {
        timeout(Duration::from_secs(10), async {
            while !ready(&engine.queue.lock().await.scheduler) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("scheduler did not reach expected state");
    }

    #[tokio::test]
    async fn mock_engine_constructs_and_reports_health() {
        let engine = MockEngine::new("deepseek-v4.1-flash").unwrap();
        let health = engine.health().await.unwrap();
        assert!(health.ready);
        assert_eq!(health.model, engine.model_name());
        assert_eq!(health.vocab_size, 129_280);
    }

    #[tokio::test]
    async fn context_includes_the_last_input_token() {
        let engine = MockEngine::new("deepseek-v4.1-flash").unwrap();
        let mut req = request(1);
        req.prompt_tokens.clear();
        assert!(engine.generate_stream(req.clone()).await.is_err());
        req.prompt_tokens.resize(engine.spec.context_length, 10);
        for limit in [0, 2, usize::MAX] {
            req.max_tokens = limit;
            assert!(matches!(
                engine.generate_stream(req.clone()).await,
                Err(CoreError::InvalidArgument(_))
            ));
        }
        req.max_tokens = 1;
        let mut rx = engine.generate_stream(req).await.unwrap();
        assert!(rx.recv().await.unwrap().unwrap().finished);
    }

    #[tokio::test]
    async fn mock_engine_generates_deterministic_tokens() {
        let engine = MockEngine::new("deepseek-v4.1-flash").unwrap();
        let generate = || async {
            let mut req = request(6);
            req.prompt_tokens = (10..42).collect();
            let mut rx = engine.generate_stream(req).await.unwrap();
            let mut tokens = Vec::new();
            while let Some(item) = rx.recv().await {
                tokens.push(item.unwrap().token_id);
            }
            tokens
        };
        let tokens = generate().await;
        assert_eq!(tokens.len(), 6);
        assert_eq!(tokens, generate().await);
    }

    #[tokio::test]
    async fn queued_requests_resume_after_disconnect_and_normal_retirement() {
        let engine = MockEngine::with_slots("deepseek-v4.1-flash", 1).unwrap();
        let first = engine.generate_stream(request(66)).await.unwrap();
        let cancelled = engine.generate_stream(request(66)).await.unwrap();
        let mut second = engine.generate_stream(request(66)).await.unwrap();
        let mut third = engine.generate_stream(request(1)).await.unwrap();
        assert_eq!(engine.health().await.unwrap().queued_requests, 3);
        drop(cancelled);
        assert_eq!(engine.health().await.unwrap().queued_requests, 2);
        drop(first);
        wait_until(&engine, |s| {
            s.backlog() == 1 && s.slot(0).is_some_and(|slot| slot.generated.len() == 65)
        })
        .await;
        assert!(third.is_empty());
        for i in 1..=66 {
            assert_eq!(second.recv().await.unwrap().unwrap().finished, i == 66);
        }
        wait_until(&engine, |s| s.backlog() == 0 && s.active_count() == 0).await;
        assert!(third.recv().await.unwrap().unwrap().finished);
    }

    #[tokio::test]
    async fn blocked_sender_cannot_hold_or_cancel_a_reused_slot() {
        let engine = MockEngine::with_slots("deepseek-v4.1-flash", 1).unwrap();
        let mut first = engine.generate_stream(request(65)).await.unwrap();
        wait_until(&engine, |s| s.active_count() == 0).await;
        assert_eq!(first.len(), 64);
        let mut second = engine.generate_stream(request(66)).await.unwrap();
        wait_until(&engine, |s| {
            s.slot(0).is_some_and(|slot| slot.generated.len() == 65)
        })
        .await;
        for _ in 0..65 {
            first.recv().await.unwrap().unwrap();
        }
        assert!(first.recv().await.is_none());
        assert_eq!(engine.health().await.unwrap().active_slots, 1);
        for i in 1..=66 {
            assert_eq!(second.recv().await.unwrap().unwrap().finished, i == 66);
        }
        assert!(second.recv().await.is_none());
    }
}
