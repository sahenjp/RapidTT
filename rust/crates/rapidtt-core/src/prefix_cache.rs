//! Exact KV prefix reuse for a single resident sequence.
//!
//! Rings keep only the newest rows, so a rewind to `P` is exact only while
//! `hw - P` stays within the limit, `hw` being one past the highest position
//! written since the last full reset. Stale rows past `P` are never read.

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};

pub use crate::scheduler::{common_prefix, DEFAULT_REWIND_LIMIT as REWIND_LIMIT};

/// Why a prompt did or did not reuse resident KV.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanReason {
    /// The whole resident sequence is a prefix of the prompt.
    Extend,
    /// The prompt minus its last token is resident.
    Hit,
    /// Ring-safe rewind into the resident sequence.
    Rewind,
    Miss,
    /// The common prefix is too far behind the ring high-water mark.
    Unsafe,
    Disabled,
    Empty,
}

/// Token IDs with valid KV, plus the ring high-water mark.
#[derive(Debug, Clone)]
pub struct Resident {
    limit: usize,
    tokens: Vec<i32>,
    hw: usize,
}

impl Default for Resident {
    fn default() -> Self {
        Self {
            limit: REWIND_LIMIT,
            tokens: Vec::new(),
            hw: 0,
        }
    }
}

impl Resident {
    pub fn new(limit: usize) -> Result<Self> {
        if limit > REWIND_LIMIT {
            return Err(CoreError::InvalidArgument(format!(
                "rewind limit must be in [0, {REWIND_LIMIT}]"
            )));
        }
        Ok(Self {
            limit,
            ..Self::default()
        })
    }

    pub fn tokens(&self) -> &[i32] {
        &self.tokens
    }

    pub fn high_water(&self) -> usize {
        self.hw
    }

    /// Returns the reusable prefix length, never including the last token.
    pub fn plan(&self, prompt: &[i32], enabled: bool) -> (usize, PlanReason) {
        if !enabled {
            return (0, PlanReason::Disabled);
        }
        if self.tokens.is_empty() {
            return (0, PlanReason::Empty);
        }
        let target = prompt.len().saturating_sub(1);
        let p = common_prefix(&self.tokens, &prompt[..target]);
        if p == 0 {
            (0, PlanReason::Miss)
        } else if self.hw.saturating_sub(p) > self.limit {
            (0, PlanReason::Unsafe)
        } else if p == target {
            (p, PlanReason::Hit)
        } else if p == self.tokens.len() {
            (p, PlanReason::Extend)
        } else {
            (p, PlanReason::Rewind)
        }
    }

    /// Records that `rows` positions from `start` were written.
    pub fn wrote(&mut self, start: usize, rows: usize) {
        self.hw = self.hw.max(start.saturating_add(rows));
    }

    pub fn reset(&mut self) {
        self.tokens.clear();
        self.hw = 0;
    }

    /// Checkpoints the accepted sequence; it may be shorter than what was written.
    pub fn commit(&mut self, tokens: &[i32]) -> Result<()> {
        if self.hw < tokens.len() {
            return Err(CoreError::InvalidArgument(
                "resident tokens beyond the written high-water mark".into(),
            ));
        }
        self.tokens = tokens.to_vec();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resident(tokens: &[i32], hw: usize) -> Resident {
        let mut r = Resident::default();
        r.wrote(0, hw);
        r.commit(tokens).unwrap();
        r
    }

    #[test]
    fn plan_decisions() {
        use PlanReason::*;
        assert_eq!(Resident::default().plan(&[0, 1, 2], true), (0, Empty));
        let r = resident(&[0, 5, 6, 7, 8], 7);
        assert_eq!(r.plan(&[0, 5, 6, 7, 8, 9, 10], true), (5, Extend));
        assert_eq!(r.plan(&[0, 5, 6, 7, 8, 9], true), (5, Hit));
        assert_eq!(r.plan(&[0, 5, 6, 1, 1], true), (3, Rewind));
        assert_eq!(r.plan(&[9, 9, 9], true), (0, Miss));
        assert_eq!(r.plan(&[], true), (0, Miss));
        assert_eq!(r.plan(&[0, 5, 6], false), (0, Disabled));
    }

    #[test]
    fn rewind_bound_is_inclusive() {
        let tokens: Vec<i32> = (0..100).collect();
        let r = resident(&tokens, 105);
        let prompt = |keep: usize| [&tokens[..keep], &[-7, -7]].concat();
        assert_eq!(r.plan(&prompt(73), true), (73, PlanReason::Rewind));
        assert_eq!(r.plan(&prompt(72), true), (0, PlanReason::Unsafe));
        assert!(Resident::new(REWIND_LIMIT + 1).is_err());
    }

    #[test]
    fn rollback_keeps_the_high_water_mark() {
        let mut r = resident(&[1, 2, 3, 4], 4);
        r.commit(&[1, 2]).unwrap();
        assert_eq!((r.tokens().len(), r.high_water()), (2, 4));
        r.wrote(2, 1);
        assert_eq!(r.high_water(), 4);
        assert!(r.commit(&[0; 5]).is_err());
        assert_eq!(r.tokens(), &[1, 2]);
        r.reset();
        assert_eq!((r.tokens().len(), r.high_water()), (0, 0));
    }
}
