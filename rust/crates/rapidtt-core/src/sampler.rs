//! Host-side speculative verification and logits sampling matching `rapidtt/host_sampler.py`.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::os::raw::c_int;
use std::time::{SystemTime, UNIX_EPOCH};

use rapidtt_sys::{RapidEdit, RapidOptions, RapidResult};
use serde::{Deserialize, Deserializer, Serialize};

use crate::error::{CoreError, Result};

pub const MAX_VOCAB: usize = 1 << 18;
pub const VOCAB_ALIGN: usize = 64;

fn default_one() -> f64 {
    1.0
}

fn deserialize_seed<'de, D>(deserializer: D) -> std::result::Result<Option<u64>, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum SeedVal {
        U(u64),
        I(i64),
    }
    let opt = Option::<SeedVal>::deserialize(deserializer)?;
    Ok(opt.map(|v| match v {
        SeedVal::U(u) => u,
        SeedVal::I(i) => i as u64,
    }))
}

/// Request sampling parameters matching OpenAI/vLLM semantics and `host_sampler.py`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    #[serde(default = "default_one")]
    pub temperature: f64,
    #[serde(default = "default_one")]
    pub top_p: f64,
    #[serde(default)]
    pub top_k: i32,
    #[serde(default)]
    pub min_p: f64,
    #[serde(default = "default_one")]
    pub repetition_penalty: f64,
    #[serde(default)]
    pub presence_penalty: f64,
    #[serde(default)]
    pub frequency_penalty: f64,
    #[serde(default)]
    pub logit_bias: BTreeMap<i32, f32>,
    #[serde(default, deserialize_with = "deserialize_seed")]
    pub seed: Option<u64>,
    #[serde(default)]
    pub logprobs: bool,
    #[serde(default)]
    pub top_logprobs: usize,
    #[serde(default)]
    pub ignore_eos: bool,
    #[serde(default)]
    pub min_tokens: usize,
    #[serde(default)]
    pub stop_token_ids: Vec<i32>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            logit_bias: BTreeMap::new(),
            seed: None,
            logprobs: false,
            top_logprobs: 0,
            ignore_eos: false,
            min_tokens: 0,
            stop_token_ids: Vec::new(),
        }
    }
}

impl SamplingParams {
    /// Returns true when sampling collapses to argmax.
    pub fn is_greedy(&self) -> bool {
        self.temperature == 0.0 || self.top_k == 1
    }

    /// Normalizes `top_k == -1` to `0` and validates parameter ranges against `vocab` and `context`.
    pub fn validate(&mut self, vocab: usize, context: usize) -> Result<()> {
        fn check_finite_range(name: &str, v: f64, lo: f64, hi: f64) -> Result<()> {
            if !v.is_finite() || v < lo || v > hi {
                return Err(CoreError::SamplingError(format!(
                    "{name} must be finite and in [{lo}, {hi}], got {v}"
                )));
            }
            Ok(())
        }

        check_finite_range("temperature", self.temperature, 0.0, 100.0)?;
        check_finite_range("top_p", self.top_p, 0.0, 1.0)?;
        if self.top_p <= 0.0 {
            return Err(CoreError::SamplingError("top_p must be in (0, 1]".into()));
        }
        if self.top_k == -1 {
            self.top_k = 0;
        }
        if self.top_k < 0 || (self.top_k as usize) > vocab {
            return Err(CoreError::SamplingError(format!(
                "top_k must be in [0, {vocab}], got {}",
                self.top_k
            )));
        }
        check_finite_range("min_p", self.min_p, 0.0, 1.0)?;
        check_finite_range("repetition_penalty", self.repetition_penalty, 1e-6, 100.0)?;
        check_finite_range("presence_penalty", self.presence_penalty, -2.0, 2.0)?;
        check_finite_range("frequency_penalty", self.frequency_penalty, -2.0, 2.0)?;
        if self.top_logprobs > 20 {
            return Err(CoreError::SamplingError(format!(
                "top_logprobs must be in [0, 20], got {}",
                self.top_logprobs
            )));
        }
        if self.min_tokens > context {
            return Err(CoreError::SamplingError(format!(
                "min_tokens must be in [0, {context}], got {}",
                self.min_tokens
            )));
        }
        for (&tok, &bias) in &self.logit_bias {
            if tok < 0 || (tok as usize) >= vocab {
                return Err(CoreError::SamplingError(format!(
                    "logit_bias key {tok} is not a valid token ID in [0, {vocab})"
                )));
            }
            if !bias.is_finite() || !(-100.0..=100.0).contains(&bias) {
                return Err(CoreError::SamplingError(format!(
                    "logit_bias value {bias} must be in [-100, 100]"
                )));
            }
        }
        for &tok in &self.stop_token_ids {
            if tok < 0 || (tok as usize) >= vocab {
                return Err(CoreError::SamplingError(format!(
                    "stop_token_id {tok} is not in [0, {vocab})"
                )));
            }
        }
        Ok(())
    }
}

/// Deterministic PCG-XSL-RR-128/64 PRNG with snapshot/restore support.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pcg64 {
    state: u128,
    inc: u128,
}

impl Pcg64 {
    const MUL: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;

    // NumPy SeedSequence for scalar u64 entropy and four uint64 output words.
    fn seed_sequence(seed: u64) -> [u64; 4] {
        const INIT_A: u32 = 0x43b0_d7e5;
        const MULT_A: u32 = 0x931e_8875;
        const INIT_B: u32 = 0x8b51_f9dd;
        const MULT_B: u32 = 0x58f3_8ded;
        const MIX_MULT_L: u32 = 0xca01_f9dd;
        const MIX_MULT_R: u32 = 0x4973_f715;
        const XSHIFT: u32 = 16;

        fn hash(value: u32, key: &mut u32, mult: u32) -> u32 {
            let value = value ^ *key;
            *key = key.wrapping_mul(mult);
            let value = value.wrapping_mul(*key);
            value ^ (value >> XSHIFT)
        }

        let mut key = INIT_A;
        let mut pool =
            [seed as u32, (seed >> 32) as u32, 0, 0].map(|word| hash(word, &mut key, MULT_A));
        for src in 0..pool.len() {
            let source = pool[src];
            for (dst, word) in pool.iter_mut().enumerate() {
                if src != dst {
                    let mixed = MIX_MULT_L
                        .wrapping_mul(*word)
                        .wrapping_sub(MIX_MULT_R.wrapping_mul(hash(source, &mut key, MULT_A)));
                    *word = mixed ^ (mixed >> XSHIFT);
                }
            }
        }

        let mut key = INIT_B;
        std::array::from_fn(|i| {
            let lo = hash(pool[2 * i % 4], &mut key, MULT_B);
            let hi = hash(pool[(2 * i + 1) % 4], &mut key, MULT_B);
            u64::from(lo) | (u64::from(hi) << 32)
        })
    }

    pub fn from_seed(seed: u64) -> Self {
        let [state_hi, state_lo, seq_hi, seq_lo] = Self::seed_sequence(seed);
        let initial = (u128::from(state_hi) << 64) | u128::from(state_lo);
        let sequence = (u128::from(seq_hi) << 64) | u128::from(seq_lo);
        let inc = (sequence << 1) | 1;
        let mut rng = Self {
            state: inc.wrapping_add(initial),
            inc,
        };
        rng.advance();
        rng
    }

    fn advance(&mut self) {
        self.state = self.state.wrapping_mul(Self::MUL).wrapping_add(self.inc);
    }

    pub fn from_os_entropy() -> Self {
        let mut buf = [0u8; 8];
        if let Ok(mut file) = std::fs::File::open("/dev/urandom") {
            use std::io::Read;
            if file.read_exact(&mut buf).is_ok() {
                return Self::from_seed(u64::from_le_bytes(buf));
            }
        }
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9E37_79B9_7F4A_7C15);
        Self::from_seed(nanos ^ 0xA076_1D64_78BD_642F)
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.advance();
        let xorshifted = ((self.state >> 64) ^ self.state) as u64;
        let rot = (self.state >> 122) as u32;
        xorshifted.rotate_right(rot)
    }

    /// Generates a uniform `f64` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    pub fn state(&self) -> u128 {
        self.state
    }

    pub fn set_state(&mut self, state: u128) {
        self.state = state;
    }
}

/// Raw logprob output for a sampled token.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenLogprob {
    pub token: i32,
    pub logprob: f64,
    pub top_logprobs: Vec<(i32, f64)>,
}

thread_local! {
    static ACTIVE_RNG: Cell<*mut Pcg64> = const { Cell::new(std::ptr::null_mut()) };
}

struct RngGuard(*mut Pcg64);

impl Drop for RngGuard {
    fn drop(&mut self) {
        ACTIVE_RNG.with(|c| c.set(self.0));
    }
}

unsafe extern "C" fn tl_random_next() -> f64 {
    ACTIVE_RNG.with(|c| {
        let ptr = c.get();
        debug_assert!(!ptr.is_null());
        unsafe { (&mut *ptr).next_f64() }
    })
}

fn sampler_error_message(code: i32) -> CoreError {
    let msg = match code {
        -1 => "nonfinite logits",
        -2 => "every token is masked",
        -3 => "empty residual distribution",
        _ => "invalid sampler arguments",
    };
    CoreError::SamplingError(format!("{msg} (code {code})"))
}

/// Per-request sampler state holding RNG, token counts, and sorted sparse `RapidEdit` table.
pub struct HostSampler {
    params: SamplingParams,
    vocab: usize,
    eos_token: i32,
    rng: Pcg64,
    counts: HashMap<i32, i32>,
    n_out: usize,
    stop_mask: BTreeSet<i32>,
    opts: RapidOptions,
    penalties: bool,
    seen: BTreeSet<i32>,
    edits: Option<Vec<RapidEdit>>,
}

impl HostSampler {
    /// Creates a sampler for `vocab` logits, `eos_token`, and `context_len`, seeding penalties from `prompt_ids`.
    pub fn new(
        mut params: SamplingParams,
        vocab: usize,
        eos_token: i32,
        context_len: usize,
        prompt_ids: &[i32],
    ) -> Result<Self> {
        if vocab == 0 || vocab > MAX_VOCAB || !vocab.is_multiple_of(VOCAB_ALIGN) {
            return Err(CoreError::SamplingError(format!(
                "vocab {vocab} must be a positive multiple of {VOCAB_ALIGN} <= {MAX_VOCAB}"
            )));
        }
        params.validate(vocab, context_len)?;

        let rng = match params.seed {
            Some(seed) => Pcg64::from_seed(seed),
            None => Pcg64::from_os_entropy(),
        };

        let mut seen = BTreeSet::new();
        if params.repetition_penalty != 1.0 {
            for &id in prompt_ids {
                if id >= 0 && (id as usize) < vocab {
                    seen.insert(id);
                }
            }
        }

        let mut stop_mask = BTreeSet::new();
        stop_mask.insert(eos_token);
        for &id in &params.stop_token_ids {
            stop_mask.insert(id);
        }

        let opts = RapidOptions {
            temp: params.temperature,
            top_p: params.top_p,
            min_p: params.min_p,
            repetition: params.repetition_penalty,
            presence: params.presence_penalty,
            frequency: params.frequency_penalty,
            top_k: params.top_k,
            n_top: if params.logprobs {
                params.top_logprobs as c_int
            } else {
                -1
            },
            vocab: vocab as c_int,
        };

        let penalties = params.repetition_penalty != 1.0
            || params.presence_penalty != 0.0
            || params.frequency_penalty != 0.0;

        Ok(Self {
            params,
            vocab,
            eos_token,
            rng,
            counts: HashMap::new(),
            n_out: 0,
            stop_mask,
            opts,
            penalties,
            seen,
            edits: None,
        })
    }

    pub fn params(&self) -> &SamplingParams {
        &self.params
    }

    pub fn n_out(&self) -> usize {
        self.n_out
    }

    /// Returns the sorted sparse edit slice, rebuilding it if invalidated.
    pub fn edits(&mut self) -> &[RapidEdit] {
        if self.edits.is_none() {
            let mut ids = self.seen.clone();
            ids.extend(self.params.logit_bias.keys().copied());
            if self.penalties {
                ids.extend(self.counts.keys().copied());
            }
            let mask_stops = self.n_out < self.params.min_tokens;
            if mask_stops {
                ids.extend(self.stop_mask.iter().copied());
            }
            let table: Vec<RapidEdit> = ids
                .into_iter()
                .map(|id| {
                    let count = if mask_stops && self.stop_mask.contains(&id) {
                        -2
                    } else if let Some(&c) = self.counts.get(&id) {
                        c
                    } else if self.seen.contains(&id) {
                        0
                    } else {
                        -1
                    };
                    let bias = self.params.logit_bias.get(&id).copied().unwrap_or(0.0);
                    RapidEdit { id, count, bias }
                })
                .collect();
            self.edits = Some(table);
        }
        self.edits.as_deref().unwrap_or(&[])
    }

    /// Updates output token counts and incrementally maintains the sorted `RapidEdit` table.
    pub fn commit_token(&mut self, token: i32) -> Result<()> {
        if token < 0 || (token as usize) >= self.vocab {
            return Err(CoreError::SamplingError(format!(
                "invalid committed token ID {token}"
            )));
        }
        self.n_out += 1;
        let count = {
            let entry = self.counts.entry(token).or_insert(0);
            *entry += 1;
            *entry
        };

        if self.n_out == self.params.min_tokens {
            self.edits = None;
        } else if self.penalties {
            if let Some(edits) = self.edits.as_mut() {
                match edits.binary_search_by_key(&token, |e| e.id) {
                    Ok(idx) => {
                        if edits[idx].count != -2 {
                            edits[idx].count = count;
                        }
                    }
                    Err(idx) => {
                        let bias = self.params.logit_bias.get(&token).copied().unwrap_or(0.0);
                        edits.insert(
                            idx,
                            RapidEdit {
                                id: token,
                                count,
                                bias,
                            },
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// Samples one token from `logits` via `rapid_sample_row` without committing it.
    pub fn sample_row(
        &mut self,
        logits: &[f32],
        draft: Option<i32>,
        u: Option<f64>,
    ) -> Result<(i32, Option<TokenLogprob>)> {
        if logits.len() != self.vocab {
            return Err(CoreError::DimensionMismatch {
                context: "sample_row logits",
                expected: self.vocab,
                actual: logits.len(),
            });
        }
        let u_rand = match u {
            Some(v) => v,
            None if self.params.is_greedy() => 0.0,
            None => self.rng.next_f64(),
        };
        let _ = self.edits();
        let edits = self.edits.as_deref().unwrap_or(&[]);
        let opts = self.opts;
        let mut result = RapidResult {
            pd: 0.0,
            lp: 0.0,
            scores: [0.0; 20],
            ids: [0; 20],
        };

        let rng_ptr: *mut Pcg64 = &mut self.rng;
        let prev = ACTIVE_RNG.with(|c| c.replace(rng_ptr));
        let _guard = RngGuard(prev);

        let tok = unsafe {
            rapidtt_sys::rapid_sample_row(
                logits.as_ptr(),
                edits.as_ptr(),
                edits.len() as c_int,
                &opts,
                draft.unwrap_or(-1),
                -1,
                u_rand,
                Some(tl_random_next),
                &mut result,
            )
        };
        if tok < 0 {
            return Err(sampler_error_message(tok));
        }

        let lp = if self.params.logprobs {
            let n_top = self.params.top_logprobs;
            let top_logprobs = (0..n_top)
                .map(|i| (result.ids[i], result.scores[i]))
                .collect();
            Some(TokenLogprob {
                token: tok,
                logprob: result.lp,
                top_logprobs,
            })
        } else {
            None
        };
        Ok((tok, lp))
    }

    /// Samples a block of direct draws in parallel lanes, returning `None` if row-by-row fallback is needed.
    pub fn sample_batch(&mut self, rows: &[f32], drafts: &[i32]) -> Result<Option<Vec<i32>>> {
        if self.params.logprobs
            || self.params.is_greedy()
            || self.penalties
            || !self.params.logit_bias.is_empty()
            || self.n_out < self.params.min_tokens
        {
            return Ok(None);
        }
        let n_rows = drafts.len() + 1;
        if rows.len() < n_rows * self.vocab {
            return Err(CoreError::DimensionMismatch {
                context: "sample_batch rows",
                expected: n_rows * self.vocab,
                actual: rows.len(),
            });
        }

        let lanes = unsafe { rapidtt_sys::rapid_sample_lanes }.max(1) as usize;
        let saved_state = self.rng.state();
        let draws: Vec<f64> = (0..n_rows).map(|_| self.rng.next_f64()).collect();
        let mut kept = Vec::with_capacity(n_rows);

        let mut at = 0usize;
        while at < n_rows {
            let chunk = (n_rows - at).min(lanes);
            let mut ids = vec![-1 as c_int; chunk];
            let rc = unsafe {
                rapidtt_sys::rapid_sample_rows(
                    rows[at * self.vocab..].as_ptr(),
                    chunk as c_int,
                    &self.opts,
                    draws[at..].as_ptr(),
                    ids.as_mut_ptr(),
                )
            };
            if rc == 0 {
                self.rng.set_state(saved_state);
                return Ok(None);
            }

            let mut mismatch_idx = None;
            for (i, &tok) in ids.iter().enumerate() {
                let d = drafts.get(at + i).copied();
                let is_eos = tok == self.eos_token && !self.params.ignore_eos;
                if Some(tok) != d || is_eos {
                    mismatch_idx = Some(i);
                    break;
                }
            }
            match mismatch_idx {
                Some(end) => {
                    kept.extend_from_slice(&ids[..=end]);
                    break;
                }
                None => kept.extend_from_slice(&ids),
            }
            at += lanes;
        }

        // Restore RNG and consume exactly one uniform per kept token, then fall back if any error occurred.
        self.rng.set_state(saved_state);
        if kept.iter().any(|&t| t < 0) {
            return Ok(None);
        }
        for _ in 0..kept.len() {
            let _ = self.rng.next_f64();
        }
        for &tok in &kept {
            self.commit_token(tok)?;
        }
        Ok(Some(kept))
    }

    /// Runs speculative accept/reject across `[last, *drafts]` logits rows and commits accepted tokens.
    pub fn speculate(
        &mut self,
        rows: &[f32],
        n_rows: usize,
        drafts: &[i32],
        direct_draw: bool,
    ) -> Result<(Vec<i32>, Option<Vec<TokenLogprob>>)> {
        if n_rows < drafts.len() + 1 || rows.len() < n_rows * self.vocab {
            return Err(CoreError::SamplingError(
                "need one logits row per verified input".into(),
            ));
        }

        if direct_draw && drafts.len() >= 5 {
            if let Some(kept) =
                self.sample_batch(&rows[..(drafts.len() + 1) * self.vocab], drafts)?
            {
                return Ok((kept, None));
            }
        }

        let mut outs = Vec::with_capacity(drafts.len() + 1);
        let mut lps = if self.params.logprobs {
            Some(Vec::with_capacity(drafts.len() + 1))
        } else {
            None
        };

        for i in 0..=drafts.len() {
            let d = drafts.get(i).copied();
            let row = &rows[i * self.vocab..(i + 1) * self.vocab];
            let (tok, lp) = self.sample_row(row, if direct_draw { None } else { d }, None)?;
            outs.push(tok);
            self.commit_token(tok)?;
            if let (Some(ref mut list), Some(entry)) = (&mut lps, lp) {
                list.push(entry);
            }
            if Some(tok) != d || (tok == self.eos_token && !self.params.ignore_eos) {
                break;
            }
        }

        Ok((outs, lps))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_params_defaults_and_validation() {
        let mut p = SamplingParams::default();
        assert_eq!(p.temperature, 1.0);
        assert_eq!(p.top_p, 1.0);
        assert_eq!(p.top_k, 0);
        assert_eq!(p.min_p, 0.0);
        assert_eq!(p.repetition_penalty, 1.0);
        assert!(!p.is_greedy());
        assert!(p.validate(129_280, 1_048_576).is_ok());

        let json = r#"{"temperature": 0.0, "top_k": -1, "seed": -42}"#;
        let mut parsed: SamplingParams = serde_json::from_str(json).unwrap();
        assert!(parsed.validate(129_280, 1_048_576).is_ok());
        assert_eq!(parsed.top_k, 0);
        assert_eq!(parsed.seed, Some((-42i64) as u64));
        assert!(parsed.is_greedy());
    }

    #[test]
    fn rejects_nonfinite_sampling_parameters() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for mut params in [
                SamplingParams {
                    temperature: value,
                    ..Default::default()
                },
                SamplingParams {
                    top_p: value,
                    ..Default::default()
                },
                SamplingParams {
                    min_p: value,
                    ..Default::default()
                },
            ] {
                assert!(params.validate(128, 1024).is_err());
            }
        }
    }

    #[test]
    fn pcg64_matches_numpy_default_rng() {
        // numpy.random.default_rng(seed).random(5).view(numpy.uint64)
        for (seed, expected) in [
            (
                0,
                [
                    0x3fe461fd79fb3850,
                    0x3fd1442f7e20b674,
                    0x3fa4fa7b529d9bd0,
                    0x3f90ec9ed84d0bc0,
                    0x3fea064f4f059bca,
                ],
            ),
            (
                42,
                [
                    0x3fe8c43f79a2db24,
                    0x3fdc16959869e47e,
                    0x3feb79a2584ddb42,
                    0x3fe650d6c1c2c011,
                    0x3fb81c01b5339380,
                ],
            ),
            (
                123456789,
                [
                    0x3f9c60ba739a9bc0,
                    0x3fed03afd5b2ba79,
                    0x3fec3460418ae5c0,
                    0x3fe3ff2892295a95,
                    0x3fe94d8925c41c71,
                ],
            ),
            (
                u64::MAX,
                [
                    0x3fe5c2c74f5188ea,
                    0x3feb0ccb3ebe6704,
                    0x3f7e52b195bc2d00,
                    0x3feca04d55e33445,
                    0x3fc081eecc4d67f8,
                ],
            ),
        ] {
            let mut rng = Pcg64::from_seed(seed);
            assert_eq!(
                std::array::from_fn(|_| rng.next_f64().to_bits()),
                expected,
                "seed {seed}"
            );
        }
    }

    #[test]
    fn pcg64_deterministic_and_rollback() {
        let mut a = Pcg64::from_seed(12345);
        let mut b = Pcg64::from_seed(12345);
        for _ in 0..16 {
            let va = a.next_f64();
            assert!((0.0..1.0).contains(&va));
            assert_eq!(va, b.next_f64());
        }
        let saved = a.state();
        let next1 = a.next_f64();
        let next2 = a.next_f64();
        a.set_state(saved);
        assert_eq!(a.next_f64(), next1);
        assert_eq!(a.next_f64(), next2);
    }

    #[test]
    fn sparse_edit_table_stays_sorted() {
        let mut params = SamplingParams {
            repetition_penalty: 1.1,
            min_tokens: 2,
            stop_token_ids: vec![10],
            ..Default::default()
        };
        params.logit_bias.insert(5, 1.5);
        let mut sampler = HostSampler::new(params, 128, 1, 1024, &[20, 3, 20]).unwrap();
        let initial = sampler.edits().to_vec();
        let ids: Vec<i32> = initial.iter().map(|e| e.id).collect();
        assert_eq!(ids, vec![1, 3, 5, 10, 20]);
        assert_eq!(initial[0].count, -2); // eos masked while n_out < min_tokens
        assert_eq!(initial[1].count, 0); // seen in prompt
        assert_eq!(initial[2].count, -1); // bias only

        sampler.commit_token(7).unwrap();
        let after_one: Vec<i32> = sampler.edits().iter().map(|e| e.id).collect();
        assert_eq!(after_one, vec![1, 3, 5, 7, 10, 20]);

        sampler.commit_token(7).unwrap(); // reaches min_tokens == 2 -> invalidates stop mask
        let after_two = sampler.edits().to_vec();
        let ids_two: Vec<i32> = after_two.iter().map(|e| e.id).collect();
        assert_eq!(ids_two, vec![3, 5, 7, 20]);
        assert_eq!(after_two[2].count, 2);
    }
}
