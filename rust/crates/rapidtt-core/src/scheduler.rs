//! Continuous batching scheduler and KV slot prefix reuse matching `rapidtt/batch_sched.py`.

use std::collections::{HashMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};

pub const PANEL: usize = 32;
pub const PAGE_TOKENS: usize = 4096;
pub const DEFAULT_REWIND_LIMIT: usize = 32;
pub const DEFAULT_GRAIN: usize = 2;
pub const MIN_REUSE: usize = 16;
pub const DRAFT_WIDTHS: [usize; 6] = [5, 4, 2, 2, 1, 1];
pub const MAX_SLOTS: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExecutionMode {
    SoloDspark,
    SoloDsparkSampled,
    MultiDspark,
    MixedPd,
    BatchDecode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FinishReason {
    Eos,
    Length,
    Stop,
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReuseReason {
    Batch,
    SlotHit,
    SlotExtend,
    SlotRewind,
}

/// Active sequence state occupying one KV slot.
#[derive(Debug, Clone)]
pub struct SlotState {
    pub slot_id: usize,
    pub request_id: u64,
    pub prompt: Vec<i32>,
    pub generated: Vec<i32>,
    pub fed: usize,
    pub limit: usize,
    pub eos_token: i32,
    pub ignore_eos: bool,
    pub sampled: bool,
    pub done: bool,
    pub finish: Option<FinishReason>,
    pub images: Vec<(usize, usize)>,
}

impl SlotState {
    pub fn new(
        slot_id: usize,
        request_id: u64,
        prompt: Vec<i32>,
        limit: usize,
        eos_token: i32,
        ignore_eos: bool,
        sampled: bool,
    ) -> Result<Self> {
        if prompt.is_empty() || limit == 0 {
            return Err(CoreError::SchedulerError(
                "a live sequence needs a prompt and at least one token".into(),
            ));
        }
        Ok(Self {
            slot_id,
            request_id,
            prompt,
            generated: Vec::new(),
            fed: 0,
            limit,
            eos_token,
            ignore_eos,
            sampled,
            done: false,
            finish: None,
            images: Vec::new(),
        })
    }

    pub fn known(&self) -> usize {
        self.prompt.len() + self.generated.len()
    }

    pub fn pending(&self) -> usize {
        self.known().saturating_sub(self.fed)
    }

    /// Marks `n` tokens as fed into KV state.
    pub fn advance_fed(&mut self, n: usize) -> Result<()> {
        if self.fed + n > self.known() {
            return Err(CoreError::SchedulerError(
                "fed position exceeds known tokens".into(),
            ));
        }
        self.fed += n;
        Ok(())
    }

    /// Appends one generated token and returns `true` when the sequence finishes.
    pub fn commit(&mut self, token: i32) -> bool {
        self.generated.push(token);
        if !self.ignore_eos && token == self.eos_token {
            self.done = true;
            self.finish = Some(FinishReason::Eos);
        } else if self.generated.len() >= self.limit {
            self.done = true;
            self.finish = Some(FinishReason::Length);
        }
        self.done
    }

    pub fn stop(&mut self, reason: FinishReason) {
        self.done = true;
        self.finish = Some(reason);
    }

    pub fn all_tokens(&self) -> Vec<i32> {
        let mut all = Vec::with_capacity(self.known());
        all.extend_from_slice(&self.prompt);
        all.extend_from_slice(&self.generated);
        all
    }
}

/// Snaps `cached` back to a multiple of `PANEL` (32) if an image span straddles `[low, low + PANEL)`.
pub fn start_of(cached: usize, images: &[(usize, usize)]) -> usize {
    let low = cached - (cached % PANEL);
    if images
        .iter()
        .any(|&(first, stop)| first < low + PANEL && cached < stop)
    {
        low
    } else {
        cached
    }
}

pub fn common_prefix(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

#[derive(Debug, Clone)]
pub struct PrefixEntry {
    pub tokens: Vec<i32>,
    pub hw: usize,
}

/// Idle KV-slot prefix reuse tracker with ring-safe rewind bounds and LRU ordering.
#[derive(Debug, Clone)]
pub struct SlotPrefixPool {
    pub min_reuse: usize,
    limit: usize,
    grain: usize,
    page_tokens: usize,
    entries: HashMap<usize, PrefixEntry>,
    lru: VecDeque<usize>,
}

impl SlotPrefixPool {
    pub fn new(limit: usize, grain: usize, page_tokens: usize) -> Self {
        Self {
            min_reuse: MIN_REUSE,
            limit,
            grain: grain.max(1),
            page_tokens: page_tokens.max(1),
            entries: HashMap::new(),
            lru: VecDeque::new(),
        }
    }

    pub fn record(&mut self, slot: usize, tokens: &[i32], hw: Option<usize>) {
        if tokens.is_empty() {
            self.take(slot);
            return;
        }
        let mark = hw.map_or(tokens.len(), |v| v.max(tokens.len()));
        self.lru.retain(|&s| s != slot);
        self.lru.push_back(slot);
        self.entries.insert(
            slot,
            PrefixEntry {
                tokens: tokens.to_vec(),
                hw: mark,
            },
        );
    }

    pub fn take(&mut self, slot: usize) -> Option<PrefixEntry> {
        self.lru.retain(|&s| s != slot);
        self.entries.remove(&slot)
    }

    /// Evicts the least-recently-used idle slot, if any.
    pub fn pop_lru(&mut self) -> Option<(usize, PrefixEntry)> {
        while let Some(slot) = self.lru.pop_front() {
            if let Some(entry) = self.entries.remove(&slot) {
                return Some((slot, entry));
            }
        }
        None
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.lru.clear();
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Finds the longest ring-safe idle slot prefix for `prompt` among `free_slots`.
    pub fn match_prompt(
        &self,
        prompt: &[i32],
        free_slots: &[usize],
        images: &[(usize, usize)],
        is_shared_page: Option<&dyn Fn(usize) -> bool>,
    ) -> (Option<usize>, usize, ReuseReason) {
        if prompt.len() <= 1 {
            return (None, 0, ReuseReason::Batch);
        }
        let target = prompt.len() - 1;
        if target < self.min_reuse || free_slots.is_empty() {
            return (None, 0, ReuseReason::Batch);
        }

        let mut sorted_slots = free_slots.to_vec();
        sorted_slots.sort_unstable();

        let mut best_slot = None;
        let mut best_p = 0usize;
        let mut best_reason = ReuseReason::Batch;

        for slot in sorted_slots {
            let Some(ent) = self.entries.get(&slot) else {
                continue;
            };
            let mut p = common_prefix(&ent.tokens, &prompt[..target]);
            if p < ent.tokens.len() {
                p -= p % self.grain;
            }
            if !images.is_empty() {
                p = start_of(p, images);
            }
            if let Some(shared) = is_shared_page {
                if !p.is_multiple_of(self.page_tokens) && shared(p / self.page_tokens) {
                    p -= p % self.page_tokens;
                }
            }
            if p < self.min_reuse || ent.hw.saturating_sub(p) > self.limit {
                continue;
            }
            if p > best_p {
                best_slot = Some(slot);
                best_p = p;
                best_reason = if p == target && p == ent.tokens.len() {
                    ReuseReason::SlotHit
                } else if p == ent.tokens.len() {
                    ReuseReason::SlotExtend
                } else {
                    ReuseReason::SlotRewind
                };
            }
        }

        (best_slot, best_p, best_reason)
    }
}

/// Queued inference request waiting for an available KV slot.
#[derive(Debug, Clone)]
pub struct PendingRequest {
    pub request_id: u64,
    pub prompt: Vec<i32>,
    pub limit: usize,
    pub eos_token: i32,
    pub ignore_eos: bool,
    pub sampled: bool,
    pub images: Vec<(usize, usize)>,
}

/// Metadata emitted when a waiting request enters an active KV slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdmittedSlot {
    pub request_id: u64,
    pub slot_id: usize,
    pub cached_len: usize,
    pub reason: ReuseReason,
}

/// One sequence's slice of tokens scheduled in a composed step run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepSlice {
    pub slot_id: usize,
    pub request_id: u64,
    pub rows: usize,
}

/// Chooses the prompt chunk size for `waiting` rows so remaining rows avoid tiny tail steps.
pub fn rows_now(waiting: usize, most: usize, least: usize, seats: usize) -> usize {
    let top = most.min(waiting);
    if top == 0 || most == 0 {
        return 0;
    }
    let fit = |rest: usize| -> bool {
        let lo = rest.saturating_sub(seats);
        (lo..=rest).any(|n| {
            let chunks = n.div_ceil(most);
            least * chunks <= n
        })
    };
    (least..=top)
        .rev()
        .find(|&n| fit(waiting - n))
        .unwrap_or(top)
}

/// Continuous batching scheduler managing active slots, waiting queue, and prefix cache.
pub struct BatchScheduler {
    max_slots: usize,
    ranks: usize,
    next_request_id: u64,
    waiting: VecDeque<PendingRequest>,
    slots: Vec<Option<SlotState>>,
    prefix_pool: SlotPrefixPool,
}

impl BatchScheduler {
    pub fn new(max_slots: usize, ranks: usize, rewind_limit: usize) -> Result<Self> {
        if max_slots == 0 || max_slots > MAX_SLOTS || ranks == 0 {
            return Err(CoreError::SchedulerError(
                "invalid scheduler slot count or rank count".into(),
            ));
        }
        Ok(Self {
            max_slots,
            ranks,
            next_request_id: 1,
            waiting: VecDeque::new(),
            slots: vec![None; max_slots],
            prefix_pool: SlotPrefixPool::new(rewind_limit, DEFAULT_GRAIN, PAGE_TOKENS),
        })
    }

    pub fn enqueue(
        &mut self,
        prompt: Vec<i32>,
        limit: usize,
        eos_token: i32,
        ignore_eos: bool,
        sampled: bool,
        images: Vec<(usize, usize)>,
    ) -> Result<u64> {
        if prompt.is_empty() || limit == 0 {
            return Err(CoreError::SchedulerError(
                "request needs non-empty prompt and limit >= 1".into(),
            ));
        }
        let id = self.next_request_id;
        self.next_request_id += 1;
        self.waiting.push_back(PendingRequest {
            request_id: id,
            prompt,
            limit,
            eos_token,
            ignore_eos,
            sampled,
            images,
        });
        Ok(id)
    }

    pub fn backlog(&self) -> usize {
        self.waiting.len()
    }

    pub fn active_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| s.as_ref().is_some_and(|st| !st.done))
            .count()
    }

    pub fn free_slots(&self) -> Vec<usize> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(idx, s)| if s.is_none() { Some(idx) } else { None })
            .collect()
    }

    pub fn slot(&self, slot_id: usize) -> Option<&SlotState> {
        self.slots.get(slot_id).and_then(|s| s.as_ref())
    }

    pub fn slot_mut(&mut self, slot_id: usize) -> Option<&mut SlotState> {
        self.slots.get_mut(slot_id).and_then(|s| s.as_mut())
    }

    pub fn prefix_pool(&self) -> &SlotPrefixPool {
        &self.prefix_pool
    }

    /// Admits queued requests into free KV slots, reusing prefix matches when safe.
    pub fn admit(&mut self) -> Result<Vec<AdmittedSlot>> {
        let mut admitted = Vec::new();
        while !self.waiting.is_empty() {
            let free = self.free_slots();
            if free.is_empty() {
                break;
            }
            let req = self.waiting.pop_front().expect("waiting non-empty");
            let (matched_slot, cached_len, reason) =
                self.prefix_pool
                    .match_prompt(&req.prompt, &free, &req.images, None);

            let chosen_slot = match matched_slot {
                Some(s) => {
                    self.prefix_pool.take(s);
                    s
                }
                None => {
                    // Prefer slots not holding cached prefixes, or evict LRU cached slot.
                    free.iter()
                        .copied()
                        .find(|s| !self.prefix_pool.entries.contains_key(s))
                        .unwrap_or_else(|| {
                            self.prefix_pool
                                .pop_lru()
                                .map(|(s, _)| s)
                                .unwrap_or(free[0])
                        })
                }
            };

            let mut state = SlotState::new(
                chosen_slot,
                req.request_id,
                req.prompt,
                req.limit,
                req.eos_token,
                req.ignore_eos,
                req.sampled,
            )?;
            state.images = req.images;
            state.fed = cached_len;
            self.slots[chosen_slot] = Some(state);
            admitted.push(AdmittedSlot {
                request_id: req.request_id,
                slot_id: chosen_slot,
                cached_len,
                reason,
            });
        }
        Ok(admitted)
    }

    /// Retires finished slots back to the free list and records their tokens in the prefix pool.
    pub fn retire_done(&mut self) -> Vec<SlotState> {
        let mut retired = Vec::new();
        for slot_idx in 0..self.max_slots {
            let is_done = self.slots[slot_idx].as_ref().is_some_and(|st| st.done);
            if is_done {
                if let Some(st) = self.slots[slot_idx].take() {
                    let tokens = st.all_tokens();
                    let hw = st.fed;
                    self.prefix_pool
                        .record(slot_idx, &tokens[..hw.min(tokens.len())], Some(hw));
                    retired.push(st);
                }
            }
        }
        retired
    }

    /// Cancels a queued or active request by ID.
    pub fn cancel(&mut self, request_id: u64) -> bool {
        if let Some(pos) = self.waiting.iter().position(|r| r.request_id == request_id) {
            self.waiting.remove(pos);
            return true;
        }
        for slot in self.slots.iter_mut().flatten() {
            if slot.request_id == request_id && !slot.done {
                slot.stop(FinishReason::Cancelled);
                return true;
            }
        }
        false
    }

    /// Selects execution mode deterministically from active slots and queue backlog.
    pub fn select_mode(&self, dspark_ready: bool, multi_dspark: bool) -> ExecutionMode {
        let active: Vec<&SlotState> = self
            .slots
            .iter()
            .filter_map(|s| s.as_ref())
            .filter(|s| !s.done)
            .collect();
        let backlog = self.waiting.len();

        if dspark_ready && backlog == 0 && active.len() == 1 && active[0].pending() == 1 {
            return if active[0].sampled {
                ExecutionMode::SoloDsparkSampled
            } else {
                ExecutionMode::SoloDspark
            };
        }
        if dspark_ready
            && multi_dspark
            && backlog == 0
            && (2..=8).contains(&active.len())
            && active.iter().all(|s| s.pending() == 1)
            && self.draft_width(active[0], active.len()) >= 1
        {
            return ExecutionMode::MultiDspark;
        }
        if !active.is_empty() && active.iter().all(|s| s.pending() == 1) {
            return ExecutionMode::BatchDecode;
        }
        ExecutionMode::MixedPd
    }

    fn draft_width(&self, slot: &SlotState, active_count: usize) -> usize {
        if slot.done || slot.pending() != 1 || !(1..=DRAFT_WIDTHS.len()).contains(&active_count) {
            return 0;
        }
        DRAFT_WIDTHS[active_count - 1]
    }

    /// Composes one tick's execution runs (`compose()` port from `batch_sched.py`).
    pub fn plan_step(
        &self,
        micro: usize,
        prefill_only: bool,
        recorded: bool,
    ) -> Result<Vec<Vec<StepSlice>>> {
        if micro == 0 {
            return Err(CoreError::SchedulerError("invalid group width".into()));
        }
        let floor = (micro / 2).max(1);
        let step = self.ranks * micro;
        let active: Vec<&SlotState> = self
            .slots
            .iter()
            .filter_map(|s| s.as_ref())
            .filter(|s| !s.done)
            .collect();

        if active.iter().any(|s| s.pending() < 1) {
            return Err(CoreError::SchedulerError(
                "a live sequence has no unfed token".into(),
            ));
        }

        let decoders: Vec<&SlotState> = active
            .iter()
            .copied()
            .filter(|s| s.pending() == 1)
            .collect();
        let prefill: Vec<&SlotState> = active.iter().copied().filter(|s| s.pending() > 1).collect();

        let fill = |mut rows: Vec<StepSlice>, mut free: usize| -> Vec<StepSlice> {
            for l in &prefill {
                if free == 0 {
                    break;
                }
                let max_take = l.pending() - usize::from(prefill_only);
                let n = max_take.min(free);
                if n > 0 {
                    rows.push(StepSlice {
                        slot_id: l.slot_id,
                        request_id: l.request_id,
                        rows: n,
                    });
                    free -= n;
                }
            }
            rows
        };

        let mut seats = micro.saturating_sub(decoders.len());
        let waiting_rows: usize = prefill.iter().map(|s| s.pending()).sum();
        let rec = recorded && !decoders.is_empty() && !prefill_only;
        let apart = decoders.len() > micro || (!prefill.is_empty() && seats < floor);

        if !apart {
            if rec && !prefill.is_empty() {
                seats = rows_now(
                    waiting_rows,
                    seats,
                    5usize.saturating_sub(decoders.len()).max(1),
                    1,
                );
            }
            let base: Vec<StepSlice> = decoders
                .iter()
                .map(|l| StepSlice {
                    slot_id: l.slot_id,
                    request_id: l.request_id,
                    rows: 1,
                })
                .collect();
            let rows = fill(base, seats);
            return Ok(if rows.is_empty() {
                Vec::new()
            } else {
                vec![rows]
            });
        }

        if rec && seats > 0 && (waiting_rows <= seats || waiting_rows < 6) {
            let base: Vec<StepSlice> = decoders
                .iter()
                .map(|l| StepSlice {
                    slot_id: l.slot_id,
                    request_id: l.request_id,
                    rows: 1,
                })
                .collect();
            return Ok(vec![fill(base, seats)]);
        }

        let mut runs = Vec::new();
        for chunk in decoders.chunks(step) {
            runs.push(
                chunk
                    .iter()
                    .map(|l| StepSlice {
                        slot_id: l.slot_id,
                        request_id: l.request_id,
                        rows: 1,
                    })
                    .collect(),
            );
        }
        if !prefill.is_empty() {
            let limit = if rec {
                rows_now(waiting_rows, micro, 6, seats)
            } else {
                micro
            };
            let chunk = fill(Vec::new(), limit);
            if !chunk.is_empty() {
                runs.push(chunk);
            }
        }
        Ok(runs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_pool_hit_extend_rewind_and_panel_snap() {
        let mut pool = SlotPrefixPool::new(32, 2, 4096);
        let tokens: Vec<i32> = (0..40).collect();
        pool.record(0, &tokens, Some(40));

        // Exact hit (41 tokens -> target 40 == cached 40)
        let mut p_hit = tokens.clone();
        p_hit.push(999);
        let (slot, cached, reason) = pool.match_prompt(&p_hit, &[0, 1], &[], None);
        assert_eq!((slot, cached, reason), (Some(0), 40, ReuseReason::SlotHit));

        // Extend (50 tokens -> target 49 > cached 40)
        let mut p_ext = tokens.clone();
        p_ext.extend(100..110);
        let (slot, cached, reason) = pool.match_prompt(&p_ext, &[0], &[], None);
        assert_eq!(
            (slot, cached, reason),
            (Some(0), 40, ReuseReason::SlotExtend)
        );

        // Rewind to odd position 35 snaps to grain 2 -> 34
        let mut p_rew = tokens[..35].to_vec();
        p_rew.extend(500..505);
        let (slot, cached, reason) = pool.match_prompt(&p_rew, &[0], &[], None);
        assert_eq!(
            (slot, cached, reason),
            (Some(0), 34, ReuseReason::SlotRewind)
        );

        // Image spanning [20, 45) pulls cached 34 back to PANEL multiple 32
        let (slot, cached, _) = pool.match_prompt(&p_rew, &[0], &[(20, 45)], None);
        assert_eq!((slot, cached), (Some(0), 32));
    }

    #[test]
    fn scheduler_admits_plans_and_retires() {
        let mut sched = BatchScheduler::new(4, 2, 32).unwrap();
        let prompt: Vec<i32> = (10..42).collect();
        let req1 = sched
            .enqueue(prompt.clone(), 4, 1, false, false, vec![])
            .unwrap();
        let admitted = sched.admit().unwrap();
        assert_eq!(admitted.len(), 1);
        assert_eq!(admitted[0].request_id, req1);
        assert_eq!(sched.select_mode(true, false), ExecutionMode::MixedPd);

        // Chunked prefill plan
        let runs = sched.plan_step(8, false, false).unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0][0].rows, 8);

        // Finish prefill and transition to decode
        let slot_id = admitted[0].slot_id;
        sched.slot_mut(slot_id).unwrap().advance_fed(31).unwrap();
        assert_eq!(sched.slot(slot_id).unwrap().pending(), 1);
        assert_eq!(sched.select_mode(true, false), ExecutionMode::SoloDspark);

        // Commit EOS and retire into prefix pool
        assert!(sched.slot_mut(slot_id).unwrap().commit(1));
        let retired = sched.retire_done();
        assert_eq!(retired.len(), 1);
        assert_eq!(sched.prefix_pool().len(), 1);
    }

    #[test]
    fn rows_now_matches_batch_sched() {
        assert_eq!(rows_now(13, 8, 6, 0), 7);
        assert_eq!(rows_now(21, 8, 6, 0), 8);
        assert_eq!(rows_now(8, 8, 6, 0), 8);
    }
}
