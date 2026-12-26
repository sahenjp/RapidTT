//! KV of idle and suspended requests in host memory, bounded by a byte budget.
//!
//! A budget of 0 disables the pool. What a slot holds is the business of the
//! [`KvTransfer`] backend; rank synchronization belongs to the link layer.

use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};
use crate::scheduler::{common_prefix, DEFAULT_GRAIN, DEFAULT_REWIND_LIMIT};

pub const DEFAULT_MIN_TOKENS: usize = 512;

/// A slot copied to host memory.
#[derive(Debug, Clone)]
pub struct Packed<P> {
    pub payload: P,
    pub bytes: usize,
}

/// Moves KV state between device slots and host memory.
pub trait KvTransfer {
    type Payload;

    /// Returns the bytes [`Self::pack`] would use for `n` positions.
    fn estimate_bytes(&mut self, n: usize) -> usize;

    fn pack(&mut self, slot: usize, n: usize) -> Result<Packed<Self::Payload>>;

    fn unpack(&mut self, payload: &Self::Payload, dst_slot: usize) -> Result<()>;

    fn supports_paged(&self) -> bool {
        false
    }

    /// Returns the paged size if it is known without copying.
    fn paged_size(&mut self, _n: usize, _pages: &[u32]) -> Option<usize> {
        None
    }

    fn pack_paged(
        &mut self,
        _slot: usize,
        _n: usize,
        _pages: &[u32],
    ) -> Result<Packed<Self::Payload>> {
        Err(CoreError::EngineError("paged KV is not supported".into()))
    }

    fn unpack_paged(
        &mut self,
        _payload: &Self::Payload,
        _dst_slot: usize,
        _dst_pages: &[u32],
    ) -> Result<()> {
        Err(CoreError::EngineError("paged KV is not supported".into()))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HostReason {
    Batch,
    SlotHit,
    SlotExtend,
    SlotRewind,
    OffloadHit,
    OffloadExtend,
    OffloadRewind,
}

/// Where an admitted prompt takes its cached prefix from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Admission {
    Vram {
        slot: usize,
        cached: usize,
        reason: HostReason,
    },
    Offload {
        entry: u64,
        slot: usize,
        cached: usize,
        reason: HostReason,
    },
    Miss,
}

/// A live device-slot prefix competing with host entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VramMatch {
    pub slot: usize,
    pub cached: usize,
    pub reason: HostReason,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct HostStats {
    pub offloads: u64,
    pub offload_bytes: u64,
    pub offload_s: f64,
    pub restores: u64,
    pub restore_bytes: u64,
    pub restore_s: f64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub dedup_hits: u64,
    pub skipped_small: u64,
    pub skipped_too_large: u64,
    pub entries: usize,
    pub swapped_count: usize,
    pub swapped_bytes: usize,
    pub used_bytes: usize,
    pub max_bytes: usize,
    pub min_tokens: usize,
}

struct Entry<P> {
    tokens: Vec<i32>,
    hw: usize,
    paged: bool,
    bytes: usize,
    payload: P,
}

/// Bounded LRU cache of KV state in host RAM.
///
/// Idle entries are evictable; swapped-out entries are pinned until resumed.
pub struct HostKVPool<B: KvTransfer> {
    max_bytes: usize,
    min_tokens: usize,
    rewind_limit: usize,
    backend: B,
    entries: HashMap<u64, Entry<B::Payload>>,
    lru: VecDeque<u64>,
    swaps: HashMap<u64, Entry<B::Payload>>,
    by_tokens: HashMap<Vec<i32>, u64>,
    used_bytes: usize,
    next_id: u64,
    stats: HostStats,
}

impl<B: KvTransfer> HostKVPool<B> {
    pub fn new(max_bytes: usize, backend: B) -> Self {
        Self {
            max_bytes,
            min_tokens: DEFAULT_MIN_TOKENS,
            rewind_limit: DEFAULT_REWIND_LIMIT,
            backend,
            entries: HashMap::new(),
            lru: VecDeque::new(),
            swaps: HashMap::new(),
            by_tokens: HashMap::new(),
            used_bytes: 0,
            next_id: 1,
            stats: HostStats::default(),
        }
    }

    pub fn with_limits(mut self, min_tokens: usize, rewind_limit: usize) -> Result<Self> {
        if min_tokens < 1 || rewind_limit > DEFAULT_REWIND_LIMIT {
            return Err(CoreError::InvalidArgument(format!(
                "min_tokens must be >= 1 and rewind_limit in [0, {DEFAULT_REWIND_LIMIT}]"
            )));
        }
        self.min_tokens = min_tokens;
        self.rewind_limit = rewind_limit;
        Ok(self)
    }

    pub fn is_enabled(&self) -> bool {
        self.max_bytes > 0
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn contains(&self, id: u64) -> bool {
        self.entries.contains_key(&id)
    }

    fn touch(&mut self, id: u64) {
        self.lru.retain(|&e| e != id);
        self.lru.push_back(id);
    }

    /// Evicts one idle entry.
    pub fn delete(&mut self, id: u64) -> bool {
        let Some(entry) = self.entries.remove(&id) else {
            return false;
        };
        self.lru.retain(|&e| e != id);
        self.by_tokens.remove(&entry.tokens);
        self.used_bytes -= entry.bytes;
        self.stats.evictions += 1;
        true
    }

    /// Drops every entry that begins with the first `n` of these tokens.
    pub fn forget(&mut self, tokens: &[i32], n: usize) {
        let stale: Vec<u64> = self
            .lru
            .iter()
            .copied()
            .filter(|id| common_prefix(&self.entries[id].tokens, tokens) >= n)
            .collect();
        for id in stale {
            self.delete(id);
        }
    }

    /// Returns how many LRU entries must go, or `None` if `needed` cannot fit.
    fn plan_evictions(&self, needed: usize) -> Option<usize> {
        if needed > self.max_bytes {
            return None;
        }
        let mut free = self.max_bytes - self.used_bytes;
        let mut count = 0;
        for id in &self.lru {
            if free >= needed {
                break;
            }
            free += self.entries[id].bytes;
            count += 1;
        }
        (free >= needed).then_some(count)
    }

    fn evict_oldest(&mut self, count: usize) {
        for _ in 0..count {
            if let Some(&id) = self.lru.front() {
                self.delete(id);
            }
        }
    }

    /// Finds the longest ring-safe host prefix of `prompt`.
    ///
    /// `start` may move a cut position back, e.g. out of an image span.
    pub fn match_prompt(
        &self,
        prompt: &[i32],
        min_reuse: usize,
        start: Option<&dyn Fn(usize) -> usize>,
    ) -> Option<(u64, usize, HostReason)> {
        let target = prompt.len().saturating_sub(1);
        if !self.is_enabled() || target < min_reuse {
            return None;
        }
        let mut best: Option<(u64, usize, HostReason)> = None;
        for &id in &self.lru {
            let entry = &self.entries[&id];
            let n = entry.tokens.len();
            let mut p = common_prefix(&entry.tokens, &prompt[..target]);
            if p < min_reuse {
                continue;
            }
            // The saved carry belongs to position n - 1; shorter cuts need none.
            if p < n {
                p -= p % DEFAULT_GRAIN;
            }
            if let Some(start) = start {
                p = start(p);
            }
            if p < min_reuse || entry.hw.saturating_sub(p) > self.rewind_limit {
                continue;
            }
            if p > best.map_or(0, |b| b.1) {
                let reason = if p == target && p == n {
                    HostReason::OffloadHit
                } else if p == n {
                    HostReason::OffloadExtend
                } else {
                    HostReason::OffloadRewind
                };
                best = Some((id, p, reason));
            }
        }
        best
    }

    /// Chooses between a live slot, a host entry and a miss.
    pub fn admit(
        &mut self,
        prompt: &[i32],
        free_slots: &[usize],
        vram: Option<VramMatch>,
        cached_slots: &[usize],
        min_reuse: usize,
        start: Option<&dyn Fn(usize) -> usize>,
    ) -> Admission {
        let vram = vram.filter(|v| v.cached > 0);
        let cached = vram.map_or(0, |v| v.cached);
        // Prefer a free slot that holds no live prefix.
        let destination = free_slots
            .iter()
            .filter(|s| !cached_slots.contains(s))
            .min()
            .or_else(|| free_slots.iter().min());
        if let Some(&slot) = destination {
            if let Some((entry, p, reason)) = self.match_prompt(prompt, min_reuse, start) {
                if p > cached {
                    return Admission::Offload {
                        entry,
                        slot,
                        cached: p,
                        reason,
                    };
                }
            }
        }
        match vram {
            Some(VramMatch {
                slot,
                cached,
                reason,
            }) => Admission::Vram {
                slot,
                cached,
                reason,
            },
            None => {
                self.stats.misses += 1;
                Admission::Miss
            }
        }
    }

    fn unpack(
        backend: &mut B,
        stats: &mut HostStats,
        entry: &Entry<B::Payload>,
        dst_slot: usize,
        dst_pages: Option<&[u32]>,
    ) -> Result<Duration> {
        let t0 = Instant::now();
        match dst_pages {
            Some(pages) => backend.unpack_paged(&entry.payload, dst_slot, pages)?,
            None if entry.paged => {
                return Err(CoreError::InvalidArgument(
                    "paged KV restore requires destination pages".into(),
                ))
            }
            None => backend.unpack(&entry.payload, dst_slot)?,
        }
        let dt = t0.elapsed();
        stats.restores += 1;
        stats.restore_bytes += entry.bytes as u64;
        stats.restore_s += dt.as_secs_f64();
        Ok(dt)
    }

    /// Copies an idle entry back into a slot; the entry stays cached.
    ///
    /// The caller must invalidate any draft ring of the destination.
    pub fn restore(
        &mut self,
        id: u64,
        dst_slot: usize,
        dst_pages: Option<&[u32]>,
    ) -> Result<Duration> {
        let entry = self
            .entries
            .get(&id)
            .ok_or_else(|| CoreError::EngineError(format!("missing kv_copies entry {id}")))?;
        let dt = Self::unpack(
            &mut self.backend,
            &mut self.stats,
            entry,
            dst_slot,
            dst_pages,
        )?;
        self.stats.hits += 1;
        self.touch(id);
        Ok(dt)
    }

    /// Returns whether the request is small or ring-safe enough to store.
    fn storable(&mut self, n: usize, hw: usize, pinned: bool) -> bool {
        if n == 0 || (!pinned && n < self.min_tokens) || hw - n > self.rewind_limit {
            self.stats.skipped_small += u64::from(n < self.min_tokens);
            return false;
        }
        true
    }

    fn dedup(&mut self, tokens: &[i32]) -> Option<u64> {
        let id = self.by_tokens.get(tokens).copied()?;
        self.touch(id);
        self.stats.dedup_hits += 1;
        Some(id)
    }

    fn insert(&mut self, entry: Entry<B::Payload>, pinned: bool, t0: Instant) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.used_bytes += entry.bytes;
        self.stats.offloads += 1;
        self.stats.offload_bytes += entry.bytes as u64;
        self.stats.offload_s += t0.elapsed().as_secs_f64();
        if pinned {
            self.swaps.insert(id, entry);
        } else {
            self.by_tokens.insert(entry.tokens.clone(), id);
            self.entries.insert(id, entry);
            self.lru.push_back(id);
        }
        id
    }

    /// Stores an idle prefix from a static slot; `None` when it is skipped.
    pub fn store(&mut self, slot: usize, tokens: &[i32], hw: Option<usize>) -> Result<Option<u64>> {
        let n = tokens.len();
        let hw = hw.map_or(n, |h| h.max(n));
        if !self.is_enabled() {
            self.stats.skipped_small += u64::from(n < self.min_tokens);
            return Ok(None);
        }
        if !self.storable(n, hw, false) {
            return Ok(None);
        }
        if let Some(id) = self.dedup(tokens) {
            return Ok(Some(id));
        }
        let estimate = self.backend.estimate_bytes(n);
        let Some(count) = self.plan_evictions(estimate).filter(|_| estimate > 0) else {
            self.stats.skipped_too_large += u64::from(estimate > self.max_bytes);
            return Ok(None);
        };
        self.evict_oldest(count);
        let t0 = Instant::now();
        let packed = self.backend.pack(slot, n)?;
        if packed.bytes > self.max_bytes - self.used_bytes {
            return Err(CoreError::EngineError(format!(
                "kv_copies exceeded host budget ({} + {} > {})",
                self.used_bytes, packed.bytes, self.max_bytes
            )));
        }
        let entry = Entry {
            tokens: tokens.to_vec(),
            hw,
            paged: false,
            bytes: packed.bytes,
            payload: packed.payload,
        };
        Ok(Some(self.insert(entry, false, t0)))
    }

    /// Stores a paged slot, either as an idle prefix or as a pinned swap.
    fn put_paged(
        &mut self,
        slot: usize,
        tokens: &[i32],
        hw: Option<usize>,
        pages: &[u32],
        pinned: bool,
    ) -> Result<Option<u64>> {
        let n = tokens.len();
        let hw = hw.map_or(n, |h| h.max(n));
        if !self.storable(n, hw, pinned) {
            return Ok(None);
        }
        if !pinned {
            if let Some(id) = self.dedup(tokens) {
                return Ok(Some(id));
            }
        }
        let t0 = Instant::now();
        let pinned_bytes: usize = self.swaps.values().map(|e| e.bytes).sum();
        let mut packed = None;
        let mut size = 0;
        if self.max_bytes > pinned_bytes && self.backend.supports_paged() {
            size = match self.backend.paged_size(n, pages) {
                Some(size) => size,
                None => {
                    let copy = self.backend.pack_paged(slot, n, pages)?;
                    packed.insert(copy).bytes
                }
            };
        }
        let Some(count) = self.plan_evictions(size).filter(|_| size > 0) else {
            self.stats.skipped_too_large += 1;
            return Ok(None);
        };
        self.evict_oldest(count);
        let packed = match packed {
            Some(packed) => packed,
            None => self.backend.pack_paged(slot, n, pages)?,
        };
        if packed.bytes != size || size > self.max_bytes - self.used_bytes {
            return Err(CoreError::EngineError(
                "paged KV transfer size disagrees with budget".into(),
            ));
        }
        let entry = Entry {
            tokens: tokens.to_vec(),
            hw,
            paged: true,
            bytes: size,
            payload: packed.payload,
        };
        Ok(Some(self.insert(entry, pinned, t0)))
    }

    /// Stores an idle prefix from a paged slot.
    pub fn store_paged(
        &mut self,
        slot: usize,
        tokens: &[i32],
        hw: Option<usize>,
        pages: &[u32],
    ) -> Result<Option<u64>> {
        self.put_paged(slot, tokens, hw, pages, false)
    }

    /// Suspends a live request; the entry is pinned until resumed or discarded.
    pub fn swap_out(
        &mut self,
        slot: usize,
        n: usize,
        pages: &[u32],
        tokens: &[i32],
        hw: Option<usize>,
    ) -> Result<Option<u64>> {
        let tokens = tokens.get(..n).ok_or_else(|| {
            CoreError::InvalidArgument("swap length exceeds committed tokens".into())
        })?;
        self.put_paged(slot, tokens, hw, pages, true)
    }

    /// Resumes a swap; ownership is retained if the transfer fails.
    pub fn swap_in(&mut self, id: u64, dst_slot: usize, dst_pages: &[u32]) -> Result<Duration> {
        let entry = self
            .swaps
            .get(&id)
            .ok_or_else(|| CoreError::EngineError(format!("missing KV swap {id}")))?;
        let dt = Self::unpack(
            &mut self.backend,
            &mut self.stats,
            entry,
            dst_slot,
            Some(dst_pages),
        )?;
        self.discard_swap(id);
        Ok(dt)
    }

    pub fn discard_swap(&mut self, id: u64) -> bool {
        let Some(entry) = self.swaps.remove(&id) else {
            return false;
        };
        self.used_bytes -= entry.bytes;
        true
    }

    pub fn stats(&self) -> HostStats {
        HostStats {
            entries: self.entries.len(),
            swapped_count: self.swaps.len(),
            swapped_bytes: self.swaps.values().map(|e| e.bytes).sum(),
            used_bytes: self.used_bytes,
            max_bytes: self.max_bytes,
            min_tokens: self.min_tokens,
            ..self.stats
        }
    }

    /// Releases all host copies.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.lru.clear();
        self.swaps.clear();
        self.by_tokens.clear();
        self.used_bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Payload is the source slot; each position costs one byte.
    #[derive(Default)]
    struct Fake {
        paged: bool,
        fail: bool,
        restored: Vec<(usize, usize)>,
    }

    impl KvTransfer for Fake {
        type Payload = usize;

        fn estimate_bytes(&mut self, n: usize) -> usize {
            n
        }

        fn pack(&mut self, slot: usize, n: usize) -> Result<Packed<usize>> {
            Ok(Packed {
                payload: slot,
                bytes: n,
            })
        }

        fn unpack(&mut self, payload: &usize, dst_slot: usize) -> Result<()> {
            if self.fail {
                return Err(CoreError::EngineError("transfer failed".into()));
            }
            self.restored.push((*payload, dst_slot));
            Ok(())
        }

        fn supports_paged(&self) -> bool {
            self.paged
        }

        fn pack_paged(&mut self, slot: usize, n: usize, _: &[u32]) -> Result<Packed<usize>> {
            self.pack(slot, n)
        }

        fn unpack_paged(&mut self, payload: &usize, dst_slot: usize, _: &[u32]) -> Result<()> {
            self.unpack(payload, dst_slot)
        }
    }

    fn pool(max_bytes: usize) -> HostKVPool<Fake> {
        let backend = Fake {
            paged: true,
            ..Fake::default()
        };
        HostKVPool::new(max_bytes, backend)
            .with_limits(32, 32)
            .unwrap()
    }

    fn tokens(n: usize, seed: i32) -> Vec<i32> {
        (0..n as i32).map(|i| i + seed).collect()
    }

    #[test]
    fn budget_evicts_least_recently_used() {
        let mut p = pool(200);
        let a = p.store(0, &tokens(100, 0), None).unwrap().unwrap();
        let b = p.store(1, &tokens(100, 1000), None).unwrap().unwrap();
        p.restore(a, 3, None).unwrap();
        let c = p.store(2, &tokens(64, 2000), None).unwrap().unwrap();
        assert!(p.contains(a) && !p.contains(b) && p.contains(c));
        let s = p.stats();
        assert_eq!(
            (s.used_bytes, s.entries, s.evictions, s.hits),
            (164, 2, 1, 1)
        );
        assert_eq!(p.backend().restored, [(0, 3)]);
        assert!(p.delete(c) && !p.delete(c));
        assert!(p.restore(c, 0, None).is_err());
    }

    #[test]
    fn skips_small_unsafe_oversized_and_duplicates() {
        let mut p = pool(200);
        assert_eq!(p.store(0, &tokens(31, 0), None).unwrap(), None);
        assert_eq!(p.store(0, &tokens(64, 0), Some(97)).unwrap(), None);
        assert_eq!(p.store(0, &tokens(201, 0), None).unwrap(), None);
        let id = p.store(0, &tokens(64, 0), Some(96)).unwrap();
        assert_eq!(p.store(1, &tokens(64, 0), None).unwrap(), id);
        let s = p.stats();
        assert_eq!(
            (
                s.skipped_small,
                s.skipped_too_large,
                s.dedup_hits,
                s.offloads
            ),
            (1, 1, 1, 1)
        );
        assert_eq!(pool(0).store(0, &tokens(64, 0), None).unwrap(), None);
        assert!(pool(1).with_limits(0, 0).is_err());
        assert!(pool(1).with_limits(1, 33).is_err());
    }

    #[test]
    fn match_cuts_to_grain_within_rewind_limit() {
        let mut p = pool(1000);
        let t = tokens(101, 0);
        let id = p.store(0, &t, None).unwrap().unwrap();
        let prompt = |keep: usize| [&t[..keep], &[-1, -1]].concat();
        let get = |p: &HostKVPool<Fake>, q: Vec<i32>| p.match_prompt(&q, 16, None);
        assert_eq!(
            get(&p, prompt(101)),
            Some((id, 101, HostReason::OffloadExtend))
        );
        assert_eq!(
            get(&p, [&t[..], &[-1]].concat()),
            Some((id, 101, HostReason::OffloadHit))
        );
        assert_eq!(
            get(&p, prompt(71)),
            Some((id, 70, HostReason::OffloadRewind))
        );
        assert_eq!(get(&p, prompt(68)), None);
        assert_eq!(get(&p, prompt(10)), None);
        let back = |x: usize| x - x % 32;
        assert_eq!(
            p.match_prompt(&prompt(101), 16, Some(&back)).map(|m| m.1),
            Some(96)
        );
    }

    #[test]
    fn admit_prefers_the_longer_prefix_and_an_uncached_slot() {
        let mut p = pool(1000);
        let t = tokens(100, 0);
        let entry = p.store(0, &t, None).unwrap().unwrap();
        let prompt = [&t[..], &[-1, -1]].concat();
        let vram = |cached| {
            Some(VramMatch {
                slot: 2,
                cached,
                reason: HostReason::SlotExtend,
            })
        };
        assert_eq!(
            p.admit(&prompt, &[2, 1], vram(50), &[1], 16, None),
            Admission::Offload {
                entry,
                slot: 2,
                cached: 100,
                reason: HostReason::OffloadExtend
            }
        );
        assert!(matches!(
            p.admit(&prompt, &[2], vram(100), &[2], 16, None),
            Admission::Vram { cached: 100, .. }
        ));
        assert_eq!(p.admit(&prompt, &[], None, &[], 16, None), Admission::Miss);
        assert_eq!(p.stats().misses, 1);
    }

    #[test]
    fn swaps_are_pinned_until_resumed() {
        let mut p = pool(200);
        let t = tokens(150, 0);
        let idle = p.store_paged(0, &t[..40], None, &[0]).unwrap().unwrap();
        let swap = p.swap_out(1, 150, &[1], &t, None).unwrap().unwrap();
        assert!(p.contains(idle));
        // Evicting every idle entry still cannot make room beside the swap.
        assert_eq!(p.swap_out(2, 60, &[2], &t, None).unwrap(), None);
        assert!(p.contains(idle));
        assert!(p.swap_out(1, 151, &[1], &t, None).is_err());

        p.backend.fail = true;
        assert!(p.swap_in(swap, 3, &[3]).is_err());
        assert_eq!(p.stats().swapped_count, 1);
        p.backend.fail = false;
        p.swap_in(swap, 3, &[3]).unwrap();
        let s = p.stats();
        assert_eq!((s.swapped_count, s.used_bytes, s.restores), (0, 40, 1));
        assert!(p.restore(idle, 0, None).is_err());
        p.clear();
        assert_eq!(p.stats().used_bytes, 0);
    }

    #[test]
    fn forget_drops_shared_prefixes() {
        let mut p = pool(1000);
        p.store(0, &tokens(64, 0), None).unwrap();
        p.store(1, &tokens(80, 0), None).unwrap();
        let other = p.store(2, &tokens(64, 500), None).unwrap().unwrap();
        p.forget(&tokens(64, 0), 32);
        assert_eq!(p.stats().entries, 1);
        assert!(p.contains(other));
    }
}
