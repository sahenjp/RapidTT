//! Thinking-token budgets and repetition-loop detection for replies.
//!
//! Guards only observe committed tokens, so a reply on which none fires is
//! unchanged.

use std::collections::{HashSet, VecDeque};
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BudgetBucket {
    Low,
    High,
    Max,
    Default,
}

impl BudgetBucket {
    pub const ALL: [Self; 4] = [Self::Low, Self::High, Self::Max, Self::Default];
}

/// Maps a reasoning effort (1..=100) to its budget bucket.
pub fn bucket(effort: Option<u32>) -> BudgetBucket {
    match effort {
        None => BudgetBucket::Default,
        Some(0..=50) => BudgetBucket::Low,
        Some(51..=75) => BudgetBucket::High,
        Some(_) => BudgetBucket::Max,
    }
}

/// Per-bucket reasoning-token caps; `None` means uncapped.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Budgets {
    pub low: Option<usize>,
    pub high: Option<usize>,
    pub max: Option<usize>,
    pub default: Option<usize>,
}

impl Budgets {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    pub fn get(&self, bucket: BudgetBucket) -> Option<usize> {
        match bucket {
            BudgetBucket::Low => self.low,
            BudgetBucket::High => self.high,
            BudgetBucket::Max => self.max,
            BudgetBucket::Default => self.default,
        }
    }

    fn set(&mut self, bucket: BudgetBucket, tokens: usize) {
        *match bucket {
            BudgetBucket::Low => &mut self.low,
            BudgetBucket::High => &mut self.high,
            BudgetBucket::Max => &mut self.max,
            BudgetBucket::Default => &mut self.default,
        } = Some(tokens);
    }
}

/// Parses `N` or `low=N,high=N,max=N,default=N`; `off` disables.
pub fn parse_budgets(spec: Option<&str>) -> Result<Budgets> {
    let mut out = Budgets::default();
    let spec = spec.map_or("", str::trim);
    if matches!(spec, "" | "off" | "none" | "0") {
        return Ok(out);
    }
    for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (key, value) = match part.split_once('=') {
            Some((key, value)) => {
                let bucket = match key.trim().to_ascii_lowercase().as_str() {
                    "low" | "minimal" => BudgetBucket::Low,
                    "high" | "medium" | "xhigh" => BudgetBucket::High,
                    "max" => BudgetBucket::Max,
                    "default" => BudgetBucket::Default,
                    other => {
                        return Err(CoreError::InvalidArgument(format!(
                            "thinking budget bucket must be low, high, max or default \
                             (or minimal/medium/xhigh): {other:?}"
                        )))
                    }
                };
                (Some(bucket), value)
            }
            None => (None, part),
        };
        let tokens = value
            .trim()
            .parse::<usize>()
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| {
                CoreError::InvalidArgument(format!(
                    "thinking budget must be a positive integer: {value:?}"
                ))
            })?;
        match key {
            Some(bucket) => out.set(bucket, tokens),
            None => BudgetBucket::ALL
                .into_iter()
                .for_each(|b| out.set(b, tokens)),
        }
    }
    Ok(out)
}

/// Returns the fraction of n-grams that already occurred earlier.
pub fn repeat_fraction(tokens: &[i32], n: usize) -> f64 {
    if n == 0 || tokens.len() < n {
        return 0.0;
    }
    let total = tokens.len() - n + 1;
    let mut seen = HashSet::with_capacity(total);
    let repeated = tokens.windows(n).filter(|g| !seen.insert(*g)).count();
    repeated as f64 / total as f64
}

/// Exact-repetition detector over the last `window` tokens.
#[derive(Debug, Clone)]
pub struct LoopDetector {
    window: usize,
    ngram: usize,
    threshold: f64,
    every: usize,
    buf: VecDeque<i32>,
    seen: usize,
    last: f64,
}

impl LoopDetector {
    pub fn new(window: usize, ngram: usize, threshold: f64, every: usize) -> Result<Self> {
        if !(ngram >= 2 && window > ngram && threshold > 0.0 && threshold <= 1.0 && every >= 1) {
            return Err(CoreError::InvalidArgument(
                "loop guard needs ngram >= 2, window > ngram, 0 < threshold <= 1, every >= 1"
                    .into(),
            ));
        }
        Ok(Self {
            window,
            ngram,
            threshold,
            every,
            buf: VecDeque::new(),
            seen: 0,
            last: 0.0,
        })
    }

    /// Returns `true` when a full window repeats more than the threshold.
    pub fn push(&mut self, token: i32) -> bool {
        if self.buf.len() == self.window {
            self.buf.pop_front();
        }
        self.buf.push_back(token);
        self.seen += 1;
        if self.buf.len() < self.window || !self.seen.is_multiple_of(self.every) {
            return false;
        }
        self.last = repeat_fraction(self.buf.make_contiguous(), self.ngram);
        self.last > self.threshold
    }

    /// Returns the repeat fraction of the last window looked at.
    pub fn last_fraction(&self) -> f64 {
        self.last
    }

    pub fn clear(&mut self) {
        self.buf.clear();
        self.seen = 0;
    }
}

/// Which part of a reply the loop detector watches.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoopGuardMode {
    #[default]
    Off,
    Think,
    All,
}

impl FromStr for LoopGuardMode {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "off" => Ok(Self::Off),
            "think" => Ok(Self::Think),
            "all" => Ok(Self::All),
            _ => Err(CoreError::InvalidArgument(format!(
                "loop guard must be off, think or all: {s:?}"
            ))),
        }
    }
}

/// Server-wide guard settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GuardConfig {
    pub budgets: Budgets,
    pub mode: LoopGuardMode,
    pub window: usize,
    pub ngram: usize,
    pub threshold: f64,
    pub every: usize,
}

impl Default for GuardConfig {
    fn default() -> Self {
        Self {
            budgets: Budgets::default(),
            mode: LoopGuardMode::Off,
            window: 512,
            ngram: 16,
            threshold: 0.5,
            every: 16,
        }
    }
}

impl GuardConfig {
    fn detector(&self) -> Result<LoopDetector> {
        LoopDetector::new(self.window, self.ngram, self.threshold, self.every)
    }

    /// Checks loop settings up front rather than per request.
    pub fn validate(&self) -> Result<()> {
        if self.mode != LoopGuardMode::Off {
            self.detector()?;
        }
        Ok(())
    }

    pub fn is_active(&self) -> bool {
        !self.budgets.is_empty() || self.mode != LoopGuardMode::Off
    }

    /// Returns the cap for an effort; a missing `default` falls back to `high`.
    pub fn budget_for(&self, effort: Option<u32>) -> Option<usize> {
        match bucket(effort) {
            BudgetBucket::Default => self.budgets.default.or(self.budgets.high),
            b => self.budgets.get(b),
        }
    }

    /// Returns a per-choice guard, or `None` when nothing can fire.
    pub fn for_request(
        &self,
        thinking: bool,
        effort: Option<u32>,
        budget: Option<usize>,
    ) -> Result<Option<ThinkGuard>> {
        let cap = if thinking {
            budget.or_else(|| self.budget_for(effort))
        } else {
            None
        };
        let mode = match self.mode {
            LoopGuardMode::Think if !thinking => LoopGuardMode::Off,
            mode => mode,
        };
        if cap.is_none() && mode == LoopGuardMode::Off {
            return Ok(None);
        }
        let detector = match mode {
            LoopGuardMode::Off => None,
            _ => Some(self.detector()?),
        };
        Ok(Some(ThinkGuard {
            budget: cap,
            mode,
            detector,
            in_content: false,
        }))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuardReason {
    Loop,
    Budget,
}

/// Per-choice guard state.
#[derive(Debug, Clone)]
pub struct ThinkGuard {
    budget: Option<usize>,
    mode: LoopGuardMode,
    detector: Option<LoopDetector>,
    in_content: bool,
}

impl ThinkGuard {
    pub fn budget(&self) -> Option<usize> {
        self.budget
    }

    pub fn mode(&self) -> LoopGuardMode {
        self.mode
    }

    pub fn repeat_fraction(&self) -> f64 {
        self.detector
            .as_ref()
            .map_or(0.0, LoopDetector::last_fraction)
    }

    /// Observes a reasoning token; `n_reasoning` counts it.
    pub fn reasoning(&mut self, token: i32, n_reasoning: usize) -> Option<GuardReason> {
        if self.detector.as_mut().is_some_and(|d| d.push(token)) {
            return Some(GuardReason::Loop);
        }
        self.budget
            .filter(|&cap| n_reasoning >= cap)
            .map(|_| GuardReason::Budget)
    }

    /// Observes an answer token.
    pub fn content(&mut self, token: i32) -> Option<GuardReason> {
        if self.mode != LoopGuardMode::All {
            return None;
        }
        let detector = self.detector.as_mut()?;
        if !self.in_content {
            // Reasoning repetitions must not count against the answer.
            self.in_content = true;
            detector.clear();
        }
        detector.push(token).then_some(GuardReason::Loop)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all(n: usize) -> Budgets {
        Budgets {
            low: Some(n),
            high: Some(n),
            max: Some(n),
            default: Some(n),
        }
    }

    fn config(mode: LoopGuardMode) -> GuardConfig {
        GuardConfig {
            mode,
            window: 64,
            ngram: 8,
            every: 4,
            ..GuardConfig::default()
        }
    }

    #[test]
    fn budget_specs() {
        for off in [None, Some(""), Some("off"), Some("none"), Some(" 0 ")] {
            assert!(parse_budgets(off).unwrap().is_empty());
        }
        assert_eq!(parse_budgets(Some("4096")).unwrap(), all(4096));
        let b = parse_budgets(Some("low=100, medium=200,max=300,")).unwrap();
        assert_eq!(
            (b.low, b.high, b.max, b.default),
            (Some(100), Some(200), Some(300), None)
        );
        for bad in ["low=0", "huge=5", "x", "low=-3", "high=4k"] {
            assert!(parse_budgets(Some(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn buckets_and_request_caps() {
        use BudgetBucket::*;
        let efforts = [1, 50, 51, 75, 76, 100].map(|e| bucket(Some(e)));
        assert_eq!(efforts, [Low, Low, High, High, Max, Max]);
        assert_eq!(bucket(None), Default);

        let cfg = GuardConfig {
            budgets: parse_budgets(Some("low=10,high=20")).unwrap(),
            ..GuardConfig::default()
        };
        let caps = [Some(50), Some(75), Some(100), None].map(|e| cfg.budget_for(e));
        assert_eq!(caps, [Some(10), Some(20), None, Some(20)]);
        assert!(GuardConfig::default()
            .for_request(true, Some(75), None)
            .unwrap()
            .is_none());
        assert!(cfg.for_request(false, Some(50), None).unwrap().is_none());
        let mut guard = cfg.for_request(true, Some(50), Some(7)).unwrap().unwrap();
        assert_eq!(guard.budget(), Some(7));
        assert_eq!(guard.reasoning(1, 6), None);
        assert_eq!(guard.reasoning(1, 7), Some(GuardReason::Budget));
        assert_eq!(guard.content(1), None);
    }

    #[test]
    fn detector_fires_only_on_repetition() {
        assert_eq!(repeat_fraction(&[1, 2, 3], 4), 0.0);
        let pairs = [1, 2].repeat(10);
        assert!((repeat_fraction(&pairs, 2) - 17.0 / 19.0).abs() < 1e-12);

        let mut d = LoopDetector::new(64, 8, 0.5, 4).unwrap();
        let fired: Vec<bool> = [1, 2, 3, 4, 5, 6, 7]
            .repeat(20)
            .into_iter()
            .map(|t| d.push(t))
            .collect();
        assert_eq!(fired.iter().position(|&f| f), Some(63));
        assert!(d.last_fraction() > 0.5);

        let mut d = LoopDetector::new(64, 8, 0.5, 4).unwrap();
        assert!((0..1000).all(|t| !d.push(t)));
        for (window, ngram, threshold, every) in [
            (8, 8, 0.5, 1),
            (64, 1, 0.5, 1),
            (64, 8, 0.0, 1),
            (64, 8, 1.5, 1),
            (64, 8, f64::NAN, 1),
            (64, 8, 0.5, 0),
        ] {
            assert!(LoopDetector::new(window, ngram, threshold, every).is_err());
        }
    }

    #[test]
    fn modes_select_what_is_watched() {
        let think = config(LoopGuardMode::Think);
        assert!(think.for_request(false, None, None).unwrap().is_none());
        let mut g = think.for_request(true, None, None).unwrap().unwrap();
        assert!((0..100).any(|i| g.reasoning(i % 3, 1) == Some(GuardReason::Loop)));
        assert!((0..100).all(|i| g.content(i % 3).is_none()));

        let all = config(LoopGuardMode::All);
        let mut g = all.for_request(true, None, None).unwrap().unwrap();
        for i in 0..60 {
            assert_eq!(g.reasoning(i % 3, 1), None);
        }
        // The answer needs a full window of its own.
        let first = (0..100).position(|i| g.content(i % 3).is_some());
        assert_eq!(first, Some(63));
        assert!(all.for_request(false, None, None).unwrap().is_some());

        assert_eq!("all".parse::<LoopGuardMode>().unwrap(), LoopGuardMode::All);
        assert!("on".parse::<LoopGuardMode>().is_err());
        let broken = GuardConfig { window: 4, ..all };
        assert!(broken.validate().is_err());
    }
}
