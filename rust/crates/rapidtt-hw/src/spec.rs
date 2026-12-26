//! Pure-Rust Blackhole hardware, model, precision, layout, state, and budget specs.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use rapidtt_core::{MachineInfo, PrecisionLevel};
use serde::{Deserialize, Serialize};

use crate::error::{HwError, Result};

/// Default hub card index within a rank.
pub const HUB_CARD: usize = 0;
/// Default leaf card index within a 2-card rank.
pub const LEAF_CARD: usize = 1;
/// Total GDDR on baseline Blackhole P150A cards (GiB).
pub const BASELINE_GDDR_GIB: usize = 32;
/// DRAM bank count on Blackhole cards.
pub const BLACKHOLE_DRAM_BANKS: usize = 8;
/// Logical compute grid width on Blackhole P150A.
pub const P150A_GRID_X: u32 = 11;
/// Logical compute grid height on Blackhole P150A.
pub const P150A_GRID_Y: u32 = 10;
/// Total usable Tensix worker cores on Blackhole P150A.
pub const P150A_COMPUTE_CORES: u32 = P150A_GRID_X * P150A_GRID_Y;
/// Usable worker L1 bytes before reserving the kernel ring.
pub const P150A_WORKER_L1_BYTES: u32 = 1_536 * 1024 - 41_888 - 70_688;
/// Default kernel ring bytes for decode traces.
pub const P150A_KERNEL_RING_BYTES: u32 = 20_480;
/// Smaller kernel ring bytes when prefill FIFOs share L1.
pub const P150A_HEADS_KERNEL_RING_BYTES: u32 = 4_096;
/// Trailing L1 guard bytes left free for tile over-reads and semaphores.
pub const P150A_L1_SPARE_BYTES: u32 = 2_048;
/// Difference between simulated and real card GDDR available to NN graphs (bytes).
pub const NN_REAL_GDDR_MARGIN: u64 = 128 << 20;
/// Maximum step rows that ring state planes can rewind.
pub const STATE_STEP_ROWS: usize = 32;
/// Maximum prefill chunk rows for NN models.
pub const STATE_CHUNK_ROWS: usize = 2_048;
/// Row size in u32 words of a compressed V4.1 KV record.
pub const V41_RECORD_WORDS: usize = 384 / 4;
/// Row size in u32 words of a V4.1 index tile.
pub const V41_TILE_WORDS: usize = 1_088 / 4;
/// Host RAM reserve subtracted by the coarse fit estimator (GiB).
const HOST_RAM_RESERVE_GIB: u64 = 18;
/// Per-card reserve subtracted by the coarse fit estimator (bytes).
const CARD_RESERVE_BYTES: u64 = 1_000_000_000;

/// Hardware characteristics of a single Tenstorrent Blackhole card.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CardSpec {
    pub model: String,
    pub grid_x: u32,
    pub grid_y: u32,
    pub dram_banks: usize,
    pub gddr_gib: usize,
    pub worker_l1_bytes: u32,
    pub kernel_ring_bytes: u32,
    pub l1_spare_bytes: u32,
    pub pcie_gen: u32,
    pub pcie_lanes: u32,
}

impl CardSpec {
    /// Baseline Blackhole P150A card (11x10 grid, 32 GiB GDDR, PCIe Gen5 x16).
    pub fn p150a(pcie_gen: u32, pcie_lanes: u32) -> Self {
        Self {
            model: "p150a".to_string(),
            grid_x: P150A_GRID_X,
            grid_y: P150A_GRID_Y,
            dram_banks: BLACKHOLE_DRAM_BANKS,
            gddr_gib: BASELINE_GDDR_GIB,
            worker_l1_bytes: P150A_WORKER_L1_BYTES,
            kernel_ring_bytes: P150A_KERNEL_RING_BYTES,
            l1_spare_bytes: P150A_L1_SPARE_BYTES,
            pcie_gen,
            pcie_lanes,
        }
    }

    /// Blackhole P100 card (28 GiB GDDR).
    pub fn p100(pcie_gen: u32, pcie_lanes: u32) -> Self {
        let mut spec = Self::p150a(pcie_gen, pcie_lanes);
        spec.model = "p100".to_string();
        spec.gddr_gib = 28;
        spec
    }

    /// Total worker Tensix cores on the compute grid.
    pub fn compute_cores(&self) -> u32 {
        self.grid_x * self.grid_y
    }

    /// Total GDDR capacity in bytes.
    pub fn gddr_bytes(&self) -> u64 {
        (self.gddr_gib as u64) << 30
    }

    /// Usable L1 bytes per worker core after kernel ring and guard bytes.
    pub fn usable_l1_bytes(&self) -> u32 {
        self.worker_l1_bytes
            .saturating_sub(self.kernel_ring_bytes)
            .saturating_sub(self.l1_spare_bytes)
    }

    /// Peak PCIe payload bandwidth from host RAM into this card (bytes/s).
    pub fn from_ram_bytes_per_sec(&self) -> f64 {
        (self.pcie_lanes as f64) * 1e9 * (2_f64.powi(self.pcie_gen as i32)) * 128.0 / 130.0 / 8.0
    }
}

/// Host and PCIe cluster topology matching `rapidtt/spec/machine.py`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MachineSpec {
    pub name: String,
    pub hosts: Vec<String>,
    pub cards_per_host: usize,
    pub pcie: Vec<[u32; 2]>,
    pub used: Vec<usize>,
    pub processes: usize,
    pub gddr_gib: usize,
    pub ram_gib: usize,
    pub runtime: PathBuf,
    pub weights: PathBuf,
    #[serde(default)]
    pub releases: BTreeMap<String, PathBuf>,
}

impl MachineSpec {
    /// Creates a synthetic single-host machine with identical P150A slots.
    pub fn local_p150a(cards: usize, ram_gib: usize, pcie: Vec<[u32; 2]>) -> Result<Self> {
        if cards == 0 {
            return Err(HwError::InvalidArgument("cards must be >= 1".into()));
        }
        if pcie.len() < cards {
            return Err(HwError::InvalidArgument(format!(
                "expected at least {cards} PCIe slot descriptors, got {}",
                pcie.len()
            )));
        }
        Ok(Self {
            name: format!("local-1x{cards}"),
            hosts: vec!["localhost".to_string()],
            cards_per_host: cards,
            pcie,
            used: (0..cards).collect(),
            processes: 1,
            gddr_gib: BASELINE_GDDR_GIB,
            ram_gib,
            runtime: PathBuf::from("/opt/rapidtt/runtime"),
            weights: PathBuf::from("/opt/rapidtt/weights"),
            releases: BTreeMap::new(),
        })
    }

    /// Creates a synthetic multi-host machine matching `config/machines/example-*.json`.
    pub fn cluster_p150a(
        hosts: usize,
        cards_per_host: usize,
        ram_gib_per_host: usize,
        pcie: Vec<[u32; 2]>,
    ) -> Result<Self> {
        if hosts == 0 || cards_per_host == 0 {
            return Err(HwError::InvalidArgument(
                "hosts and cards_per_host must be >= 1".into(),
            ));
        }
        if pcie.len() < cards_per_host {
            return Err(HwError::InvalidArgument(format!(
                "expected at least {cards_per_host} PCIe slot descriptors, got {}",
                pcie.len()
            )));
        }
        Ok(Self {
            name: format!("cluster-{hosts}x{cards_per_host}"),
            hosts: (0..hosts).map(|i| format!("host{i}")).collect(),
            cards_per_host,
            pcie,
            used: (0..cards_per_host).collect(),
            processes: 1,
            gddr_gib: BASELINE_GDDR_GIB,
            ram_gib: ram_gib_per_host,
            runtime: PathBuf::from("/opt/rapidtt/runtime"),
            weights: PathBuf::from("/opt/rapidtt/weights"),
            releases: BTreeMap::new(),
        })
    }

    /// Converts a probed `rapidtt_core::MachineInfo` into a `MachineSpec`.
    pub fn from_machine_info(
        name: impl Into<String>,
        info: &MachineInfo,
        layout_ranks: usize,
    ) -> Result<Self> {
        let hosts = info.hosts.len().max(1);
        let processes = layout_ranks.max(1).div_ceil(hosts);
        let cards_per_host = info.cards.max(1);
        let used: Vec<usize> = if info.card_ids.is_empty() {
            (0..cards_per_host).collect()
        } else {
            (0..info.card_ids.len()).collect()
        };
        let pcie = if info.pcie.is_empty() {
            vec![[5, 16]; cards_per_host]
        } else {
            info.pcie.clone()
        };
        Ok(Self {
            name: name.into(),
            hosts: if info.hosts.is_empty() {
                vec!["localhost".to_string()]
            } else {
                info.hosts.clone()
            },
            cards_per_host: info.cards,
            pcie,
            used,
            processes,
            gddr_gib: info.gddr_gib,
            ram_gib: info.ram_gib,
            runtime: info
                .runtime
                .clone()
                .unwrap_or_else(|| PathBuf::from("/opt/rapidtt/runtime")),
            weights: info
                .weights
                .clone()
                .unwrap_or_else(|| PathBuf::from("/opt/rapidtt/weights")),
            releases: info.releases.clone(),
        })
    }

    /// Total cards across all hosts.
    pub fn total_cards(&self) -> usize {
        self.hosts.len() * self.cards_per_host
    }

    /// Host RAM bytes allotted to one engine rank process.
    pub fn ram_bytes_per_process(&self) -> u64 {
        let procs = self.processes.max(1) as u64;
        ((self.ram_gib as u64) << 30) / procs
    }

    /// PCIe bandwidth (bytes/s) from host RAM to logical card index `card`.
    pub fn from_ram_bytes_per_sec(&self, card: usize) -> Result<f64> {
        let slot = *self.used.get(card).ok_or_else(|| {
            HwError::InvalidArgument(format!(
                "card index {card} outside used slots {:?}",
                self.used
            ))
        })?;
        let [generation, lanes] = *self.pcie.get(slot).ok_or_else(|| {
            HwError::InvalidArgument(format!("PCIe slot {slot} missing from descriptor"))
        })?;
        Ok((lanes as f64) * 1e9 * (2_f64.powi(generation as i32)) * 128.0 / 130.0 / 8.0)
    }

    /// Builds a `CardSpec` for logical card index `card`.
    pub fn card_spec(&self, card: usize) -> Result<CardSpec> {
        let slot = *self.used.get(card).ok_or_else(|| {
            HwError::InvalidArgument(format!(
                "card index {card} outside used slots {:?}",
                self.used
            ))
        })?;
        let [generation, lanes] = *self.pcie.get(slot).ok_or_else(|| {
            HwError::InvalidArgument(format!("PCIe slot {slot} missing from descriptor"))
        })?;
        let mut spec = if self.gddr_gib <= 28 {
            CardSpec::p100(generation, lanes)
        } else {
            CardSpec::p150a(generation, lanes)
        };
        spec.gddr_gib = self.gddr_gib;
        Ok(spec)
    }

    /// Loads a `MachineSpec` JSON profile from disk.
    pub fn load_json(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)?;
        Ok(serde_json::from_str(&text)?)
    }

    /// Saves this `MachineSpec` JSON profile to disk.
    pub fn save_json(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, serde_json::to_string_pretty(self)?)?;
        Ok(())
    }
}

/// Supported weight/activation storage formats matching `rapidtt/spec/precision.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FormatKind {
    Bfp2,
    Bfp2T,
    Bfp4,
    Bfp8,
    Bf16,
    Fp32,
    Mxfp4,
}

impl FormatKind {
    /// Nominal bits per weight element.
    pub fn bits(self) -> u32 {
        match self {
            Self::Bfp2 | Self::Bfp2T => 2,
            Self::Bfp4 | Self::Mxfp4 => 4,
            Self::Bfp8 => 8,
            Self::Bf16 => 16,
            Self::Fp32 => 32,
        }
    }

    /// Bytes of one 32x32 tile in this format (including shared exponents).
    pub fn tile_bytes(self) -> u32 {
        match self {
            Self::Bfp2 | Self::Bfp2T => 320,
            Self::Bfp4 | Self::Mxfp4 => 576,
            Self::Bfp8 => 1_088,
            Self::Bf16 => 2_048,
            Self::Fp32 => 4_096,
        }
    }
}

/// Packing modes for DeepSeek V4.1 BFP2 routed experts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ExpertPacking {
    T1792I,
    Tb1920,
}

/// Precision profile mirroring `rapidtt/spec/precision.py`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrecisionSpec {
    pub name: String,
    pub level: PrecisionLevel,
    pub cards_gb: f64,
    pub experts_gb: f64,
    pub kl: f64,
    pub top1: f64,
    pub packing_host: ExpertPacking,
    pub packing_card: ExpertPacking,
    pub placement_policy: String,
    #[serde(default)]
    pub formats: BTreeMap<String, FormatKind>,
}

impl PrecisionSpec {
    /// Default precision spec derived from `rapidtt_core` model catalog values.
    pub fn for_model(model: ModelId, level: PrecisionLevel) -> Result<Self> {
        let core = rapidtt_core::find_model(model.as_str()).ok_or_else(|| {
            HwError::InvalidArgument(format!("model '{}' not in core catalog", model.as_str()))
        })?;
        let profile = core.level(level).ok_or_else(|| {
            HwError::InvalidArgument(format!(
                "model '{}' does not support precision level '{level}'",
                model.as_str()
            ))
        })?;
        let mut formats = BTreeMap::new();
        match model {
            ModelId::DeepSeekV41Flash => {
                let expert_fmt = match level {
                    PrecisionLevel::Compact | PrecisionLevel::Standard => FormatKind::Bfp2,
                    PrecisionLevel::High | PrecisionLevel::Max => FormatKind::Bfp4,
                };
                formats.insert("attention.q_a".into(), FormatKind::Bfp8);
                formats.insert("attention.q_b".into(), FormatKind::Bfp4);
                formats.insert("attention.output_a".into(), FormatKind::Bfp4);
                formats.insert("attention.output_b".into(), FormatKind::Bfp4);
                formats.insert("shared.gate".into(), FormatKind::Bfp4);
                formats.insert("shared.up".into(), FormatKind::Bfp4);
                formats.insert("shared.down".into(), FormatKind::Bfp4);
                formats.insert("ngram".into(), FormatKind::Bfp8);
                formats.insert("head".into(), FormatKind::Bfp8);
                formats.insert("experts".into(), expert_fmt);
                formats.insert("draft.experts".into(), FormatKind::Bfp2);
            }
            ModelId::MuseGlimmer15 | ModelId::Qwen435BA3B => {
                let weight_fmt = match level {
                    PrecisionLevel::High | PrecisionLevel::Max => FormatKind::Bfp8,
                    _ => FormatKind::Bfp4,
                };
                formats.insert("dense".into(), weight_fmt);
                formats.insert("kv".into(), FormatKind::Bfp8);
                formats.insert("head".into(), FormatKind::Bfp8);
            }
            ModelId::Mistral5Nano | ModelId::Mistral5Flash => {
                let expert_fmt = match level {
                    PrecisionLevel::Compact => FormatKind::Bfp2T,
                    _ => FormatKind::Mxfp4,
                };
                formats.insert("dense".into(), FormatKind::Bfp8);
                formats.insert("experts".into(), expert_fmt);
                formats.insert("kv".into(), FormatKind::Bfp8);
                formats.insert("head".into(), FormatKind::Bfp8);
            }
        }
        Ok(Self {
            name: level.as_str().to_string(),
            level,
            cards_gb: profile.cards_gb,
            experts_gb: profile.experts_gb,
            kl: profile.kl,
            top1: profile.top1,
            packing_host: ExpertPacking::T1792I,
            packing_card: ExpertPacking::Tb1920,
            placement_policy: "hot-first".to_string(),
            formats,
        })
    }

    /// Returns the storage format for a named model part.
    pub fn format_for(&self, part: &str) -> Option<FormatKind> {
        self.formats.get(part).copied()
    }

    /// Checks whether chunked prefill supports this profile's formats.
    pub fn against_prefill(&self) -> Vec<String> {
        let mut errors = Vec::new();
        if let Some(fmt) = self.formats.get("attention.output_b") {
            if *fmt != FormatKind::Bfp4 {
                errors.push(format!(
                    "attention.output_b is {fmt:?}; chunked prefill requires Bfp4"
                ));
            }
        }
        errors
    }
}

/// Canonical identifiers for the five supported RapidTT models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ModelId {
    #[serde(rename = "deepseek-v4.1-flash")]
    DeepSeekV41Flash,
    #[serde(rename = "muse-glimmer-1.5")]
    MuseGlimmer15,
    #[serde(rename = "qwen4-35b-a3b")]
    Qwen435BA3B,
    #[serde(rename = "mistral-5-nano")]
    Mistral5Nano,
    #[serde(rename = "mistral-5-flash")]
    Mistral5Flash,
}

impl ModelId {
    /// All five supported model identifiers.
    pub const ALL: [Self; 5] = [
        Self::DeepSeekV41Flash,
        Self::MuseGlimmer15,
        Self::Qwen435BA3B,
        Self::Mistral5Nano,
        Self::Mistral5Flash,
    ];

    /// Canonical string ID matching `rapidtt_core::models::MODELS`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DeepSeekV41Flash => "deepseek-v4.1-flash",
            Self::MuseGlimmer15 => "muse-glimmer-1.5",
            Self::Qwen435BA3B => "qwen4-35b-a3b",
            Self::Mistral5Nano => "mistral-5-nano",
            Self::Mistral5Flash => "mistral-5-flash",
        }
    }

    /// Parses canonical IDs or known aliases.
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim() {
            "deepseek-v4.1-flash" | "deepseek-v4.1-flash-1214" => Ok(Self::DeepSeekV41Flash),
            "muse-glimmer-1.5" => Ok(Self::MuseGlimmer15),
            "qwen4-35b-a3b" => Ok(Self::Qwen435BA3B),
            "mistral-5-nano" => Ok(Self::Mistral5Nano),
            "mistral-5-flash" => Ok(Self::Mistral5Flash),
            other => Err(HwError::InvalidArgument(format!("unknown model '{other}'"))),
        }
    }

    /// Returns whether this model uses the `v41` planner family (`true`) or `nn` (`false`).
    pub fn is_v41(self) -> bool {
        matches!(self, Self::DeepSeekV41Flash)
    }
}

/// Execution graph family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelFamily {
    V41,
    Nn,
}

/// Kind of layer mixer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MixerKind {
    MlaAttention,
    GroupedSliding,
    GroupedFull,
    GroupedSparse,
    LinearDelta,
}

/// Kind of layer FFN.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FfnKind {
    MoE,
    Mixture,
    Dense,
    None,
}

/// Kind of residual connection across layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidualKind {
    HyperConnection,
    Residual,
    GatedStreams,
    ScaledStreams,
}

/// Draft model architecture variant.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DraftKind {
    DSpark {
        layers: usize,
        block: usize,
        taps: Vec<usize>,
        experts: usize,
        top_k: usize,
        markov_rank: usize,
    },
    DFlash2 {
        layers: usize,
        block: usize,
        taps: Vec<usize>,
        conv: usize,
        group: usize,
        candidates: usize,
        rank: usize,
    },
    NextToken {
        layers: usize,
        depth: Option<usize>,
    },
}

/// Vision encoder budget and geometry matching `rapidtt/spec/vision.py`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionBudget {
    pub layers: usize,
    pub dim: usize,
    pub heads: usize,
    pub inner: usize,
    pub patch: usize,
    pub merge: usize,
    pub max_tokens: usize,
    pub min_pixels: usize,
    pub max_side: Option<usize>,
    pub image_token_id: u32,
}

impl VisionBudget {
    /// Maximum patches before spatial merging.
    pub fn max_patches(&self) -> usize {
        self.max_tokens * self.merge * self.merge
    }

    /// Number of image tokens produced by a grid of `(rows, cols)` merged cells.
    pub fn tokens_for_grid(&self, rows: usize, cols: usize) -> Result<usize> {
        let tokens = rows
            .checked_mul(cols)
            .ok_or_else(|| HwError::InvalidArgument("vision grid overflows".into()))?;
        if tokens > self.max_tokens {
            return Err(HwError::BudgetExceeded(format!(
                "image grid {rows}x{cols}={tokens} tokens exceeds limit {}",
                self.max_tokens
            )));
        }
        Ok(tokens)
    }

    /// Estimated BF16 activation/embedding bytes for `tokens` image rows in a hidden width.
    pub fn embedding_bytes(&self, tokens: usize, model_hidden: usize) -> u64 {
        (tokens as u64) * (model_hidden as u64) * 2
    }

    /// Estimated vision encoder weight bytes assuming BF16 parameters.
    pub fn encoder_weight_bytes_bf16(&self) -> u64 {
        let d = self.dim as u64;
        let inner = self.inner as u64;
        let per_layer = 4 * d * d + 3 * d * inner;
        (self.layers as u64) * per_layer * 2
    }
}

/// N-gram/Engram hash and cache budget matching `rapidtt/spec/ngram.py`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NgramBudget {
    pub layers: Vec<usize>,
    pub order: usize,
    pub heads: usize,
    pub dim: usize,
    pub pad_token: u32,
    pub compressed_vocab: usize,
    pub table_rows: Vec<u64>,
    pub conv_kernel: Option<usize>,
    pub prime_start: Option<u64>,
    pub on_card_rows: usize,
    pub on_host_rows: usize,
}

impl NgramBudget {
    /// Number of table rows looked up per token per layer.
    pub fn rows_per_token(&self) -> usize {
        (self.order - 1) * self.heads
    }

    /// Width in BF16 elements of all concatenated rows for one token.
    pub fn row_width_elems(&self) -> usize {
        self.rows_per_token() * self.dim
    }

    /// Bytes of the full backing table on disk (BF16).
    pub fn disk_table_bytes(&self) -> u64 {
        self.table_rows.iter().copied().sum::<u64>() * (self.dim as u64) * 2
    }

    /// Bytes reserved on card for the hot n-gram cache.
    pub fn card_cache_bytes(&self) -> u64 {
        (self.on_card_rows as u64) * (self.dim as u64) * 2
    }

    /// Bytes reserved in host RAM for the warm n-gram cache.
    pub fn host_cache_bytes(&self) -> u64 {
        (self.on_host_rows as u64) * (self.dim as u64) * 2
    }

    /// Derives deterministic splitmix64 odd factors matching `spec/ngram.py::derive`.
    pub fn derive_factors(&self, vocab: usize, seed: u64) -> Vec<Vec<u64>> {
        let most = ((1_u64 << 63) - 1) / (vocab.max(1) as u64) / 2;
        let most = most.max(1);
        (0..self.layers.len())
            .map(|i| {
                (0..self.order)
                    .map(|k| {
                        let raw = seed
                            .wrapping_add(10_007_u64.wrapping_mul(i as u64))
                            .wrapping_add(0x9E37_79B9_7F4A_7C15_u64.wrapping_mul((k + 2) as u64));
                        2 * (splitmix64(raw) % most) + 1
                    })
                    .collect()
            })
            .collect()
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Returns the first `count` primes >= `first`.
pub fn first_primes(first: u64, count: usize) -> Vec<u64> {
    let mut found = Vec::with_capacity(count);
    let mut n = first.max(2);
    if n == 2 && found.len() < count {
        found.push(2);
        n = 3;
    } else if n.is_multiple_of(2) {
        n += 1;
    }
    while found.len() < count {
        if is_prime(n) {
            found.push(n);
        }
        n += 2;
    }
    found
}

fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    if n == 2 {
        return true;
    }
    if n.is_multiple_of(2) {
        return false;
    }
    let mut d = 3_u64;
    while d * d <= n {
        if n.is_multiple_of(d) {
            return false;
        }
        d += 2;
    }
    true
}

/// Full architectural specification for one of the 5 RapidTT models.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelArchSpec {
    pub id: ModelId,
    pub family: ModelFamily,
    pub hidden: usize,
    pub vocab: usize,
    pub context: usize,
    pub depth: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub kv_dim: usize,
    pub q_rank: Option<usize>,
    pub o_groups: Option<usize>,
    pub o_rank: Option<usize>,
    pub sliding_window: Option<usize>,
    pub linear_v_heads: Option<usize>,
    pub linear_k_heads: Option<usize>,
    pub linear_k_dim: Option<usize>,
    pub linear_v_dim: Option<usize>,
    pub linear_conv: Option<usize>,
    pub index_heads: Option<usize>,
    pub index_dim: Option<usize>,
    pub index_topk: Option<usize>,
    pub index_block: Option<usize>,
    pub dense_inner: Option<usize>,
    pub moe_experts: Option<usize>,
    pub moe_top_k: Option<usize>,
    pub moe_inner: Option<usize>,
    pub moe_shared_inner: Option<usize>,
    pub moe_latent: Option<usize>,
    pub moe_clamp: Option<f64>,
    pub residual: ResidualKind,
    pub residual_streams: usize,
    pub sinkhorn_iters: usize,
    pub layer_mixers: Vec<MixerKind>,
    pub layer_ffns: Vec<FfnKind>,
    pub kv_sources: Vec<usize>,
    pub index_sources: Vec<usize>,
    pub candidate_source: Option<usize>,
    pub norm_eps: f64,
    pub softcap: Option<f64>,
    pub draft: Option<DraftKind>,
    pub vision: Option<VisionBudget>,
    pub ngram: Option<NgramBudget>,
}

impl ModelArchSpec {
    /// Returns specs for all 5 supported models.
    pub fn all() -> Vec<Self> {
        ModelId::ALL.into_iter().map(Self::from_id).collect()
    }

    /// Looks up a model architecture spec by string ID or alias.
    pub fn by_id(name: &str) -> Result<Self> {
        Ok(Self::from_id(ModelId::parse(name)?))
    }

    /// Builds the exact architecture spec matching `config/models/*.json` at `370ff22`.
    pub fn from_id(id: ModelId) -> Self {
        match id {
            ModelId::DeepSeekV41Flash => Self {
                id,
                family: ModelFamily::V41,
                hidden: 5_120,
                vocab: 129_280,
                context: 1_048_576,
                depth: 40,
                heads: 64,
                kv_heads: 1,
                head_dim: 512,
                kv_dim: 512,
                q_rank: Some(1_280),
                o_groups: Some(8),
                o_rank: Some(1_024),
                sliding_window: Some(128),
                linear_v_heads: None,
                linear_k_heads: None,
                linear_k_dim: None,
                linear_v_dim: None,
                linear_conv: None,
                index_heads: Some(32),
                index_dim: Some(128),
                index_topk: Some(512),
                index_block: Some(1),
                dense_inner: None,
                moe_experts: Some(384),
                moe_top_k: Some(6),
                moe_inner: Some(2_304),
                moe_shared_inner: Some(2_304),
                moe_latent: None,
                moe_clamp: Some(10.0),
                residual: ResidualKind::HyperConnection,
                residual_streams: 4,
                sinkhorn_iters: 20,
                layer_mixers: vec![MixerKind::MlaAttention; 40],
                layer_ffns: vec![FfnKind::MoE; 40],
                kv_sources: vec![2, 8, 14, 20],
                index_sources: vec![2, 8, 14, 20, 24, 28, 32, 36],
                candidate_source: Some(20),
                norm_eps: 1e-20,
                softcap: None,
                draft: Some(DraftKind::DSpark {
                    layers: 3,
                    block: 5,
                    taps: vec![37, 38, 39],
                    experts: 128,
                    top_k: 3,
                    markov_rank: 256,
                }),
                vision: Some(VisionBudget {
                    layers: 32,
                    dim: 1_024,
                    heads: 16,
                    inner: 2_816,
                    patch: 14,
                    merge: 3,
                    max_tokens: 1_024,
                    min_pixels: 295_936,
                    max_side: None,
                    image_token_id: 129_264,
                }),
                ngram: Some(NgramBudget {
                    layers: vec![1, 14],
                    order: 4,
                    heads: 8,
                    dim: 256,
                    pad_token: 2,
                    compressed_vocab: 99_092,
                    table_rows: vec![384_006_168, 384_016_682],
                    conv_kernel: None,
                    prime_start: None,
                    on_card_rows: 16_384,
                    on_host_rows: 65_536,
                }),
            },
            ModelId::MuseGlimmer15 => {
                let layer_mixers: Vec<MixerKind> = (0..52)
                    .map(|i| {
                        if (i + 1) % 4 == 0 {
                            MixerKind::GroupedFull
                        } else {
                            MixerKind::GroupedSliding
                        }
                    })
                    .collect();
                Self {
                    id,
                    family: ModelFamily::Nn,
                    hidden: 6_656,
                    vocab: 202_048,
                    context: 1_048_576,
                    depth: 52,
                    heads: 32,
                    kv_heads: 2,
                    head_dim: 128,
                    kv_dim: 256,
                    q_rank: None,
                    o_groups: None,
                    o_rank: None,
                    sliding_window: Some(2_048),
                    linear_v_heads: None,
                    linear_k_heads: None,
                    linear_k_dim: None,
                    linear_v_dim: None,
                    linear_conv: None,
                    index_heads: None,
                    index_dim: None,
                    index_topk: None,
                    index_block: None,
                    dense_inner: Some(19_968),
                    moe_experts: None,
                    moe_top_k: None,
                    moe_inner: None,
                    moe_shared_inner: None,
                    moe_latent: None,
                    moe_clamp: None,
                    residual: ResidualKind::Residual,
                    residual_streams: 1,
                    sinkhorn_iters: 0,
                    layer_mixers,
                    layer_ffns: vec![FfnKind::Dense; 52],
                    kv_sources: Vec::new(),
                    index_sources: Vec::new(),
                    candidate_source: None,
                    norm_eps: 1e-5,
                    softcap: Some(20.0),
                    draft: Some(DraftKind::DFlash2 {
                        layers: 5,
                        block: 15,
                        taps: vec![1, 13, 25, 37, 49],
                        conv: 2,
                        group: 16,
                        candidates: 16,
                        rank: 256,
                    }),
                    vision: Some(VisionBudget {
                        layers: 50,
                        dim: 1_536,
                        heads: 16,
                        inner: 8_960,
                        patch: 14,
                        merge: 2,
                        max_tokens: 1_024,
                        min_pixels: 0,
                        max_side: None,
                        image_token_id: 200_092,
                    }),
                    ngram: None,
                }
            }
            ModelId::Qwen435BA3B => {
                let layer_mixers: Vec<MixerKind> = (0..40)
                    .map(|i| {
                        if (i + 1) % 4 == 0 {
                            MixerKind::GroupedSparse
                        } else {
                            MixerKind::LinearDelta
                        }
                    })
                    .collect();
                Self {
                    id,
                    family: ModelFamily::Nn,
                    hidden: 2_048,
                    vocab: 248_320,
                    context: 1_048_576,
                    depth: 40,
                    heads: 16,
                    kv_heads: 2,
                    head_dim: 256,
                    kv_dim: 512,
                    q_rank: None,
                    o_groups: None,
                    o_rank: None,
                    sliding_window: None,
                    linear_v_heads: Some(32),
                    linear_k_heads: Some(16),
                    linear_k_dim: Some(128),
                    linear_v_dim: Some(128),
                    linear_conv: Some(4),
                    index_heads: Some(4),
                    index_dim: Some(128),
                    index_topk: Some(2_048),
                    index_block: Some(4),
                    dense_inner: None,
                    moe_experts: Some(256),
                    moe_top_k: Some(8),
                    moe_inner: Some(512),
                    moe_shared_inner: Some(512),
                    moe_latent: None,
                    moe_clamp: None,
                    residual: ResidualKind::GatedStreams,
                    residual_streams: 4,
                    sinkhorn_iters: 0,
                    layer_mixers,
                    layer_ffns: vec![FfnKind::Mixture; 40],
                    kv_sources: Vec::new(),
                    index_sources: Vec::new(),
                    candidate_source: None,
                    norm_eps: 1e-6,
                    softcap: None,
                    draft: Some(DraftKind::NextToken {
                        layers: 1,
                        depth: None,
                    }),
                    vision: Some(VisionBudget {
                        layers: 27,
                        dim: 1_152,
                        heads: 16,
                        inner: 4_304,
                        patch: 16,
                        merge: 2,
                        max_tokens: 1_024,
                        min_pixels: 0,
                        max_side: None,
                        image_token_id: 248_056,
                    }),
                    ngram: Some(NgramBudget {
                        layers: vec![1], // ple_layer_ids = [2] (1-based)
                        order: 3,
                        heads: 8,
                        dim: 128,
                        pad_token: 248_044,
                        compressed_vocab: 248_320,
                        table_rows: vec![160_000_000],
                        conv_kernel: Some(4),
                        prime_start: Some(10_000_000),
                        on_card_rows: 4_096,
                        on_host_rows: 32_768,
                    }),
                }
            }
            ModelId::Mistral5Nano => {
                let pattern =
                    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
                let (layer_mixers, layer_ffns) = parse_mistral_pattern(pattern);
                Self {
                    id,
                    family: ModelFamily::Nn,
                    hidden: 3_072,
                    vocab: 262_144,
                    context: 1_048_576,
                    depth: layer_mixers.len(),
                    heads: 16,
                    kv_heads: 1,
                    head_dim: 256,
                    kv_dim: 256,
                    q_rank: None,
                    o_groups: None,
                    o_rank: None,
                    sliding_window: None,
                    linear_v_heads: Some(24),
                    linear_k_heads: Some(24),
                    linear_k_dim: Some(128),
                    linear_v_dim: Some(64),
                    linear_conv: Some(4),
                    index_heads: Some(4),
                    index_dim: Some(128),
                    index_topk: Some(2_048),
                    index_block: Some(1),
                    dense_inner: Some(12_288),
                    moe_experts: Some(512),
                    moe_top_k: Some(10),
                    moe_inner: Some(4_096),
                    moe_shared_inner: Some(4_096),
                    moe_latent: Some(768),
                    moe_clamp: Some(16.0),
                    residual: ResidualKind::ScaledStreams,
                    residual_streams: 3,
                    sinkhorn_iters: 0,
                    layer_mixers,
                    layer_ffns,
                    kv_sources: Vec::new(),
                    index_sources: Vec::new(),
                    candidate_source: None,
                    norm_eps: 1e-5,
                    softcap: None,
                    draft: Some(DraftKind::NextToken {
                        layers: 1,
                        depth: Some(3),
                    }),
                    vision: Some(VisionBudget {
                        layers: 30,
                        dim: 2_048,
                        heads: 16,
                        inner: 6_144,
                        patch: 14,
                        merge: 2,
                        max_tokens: 3_025,
                        min_pixels: 0,
                        max_side: Some(1_540),
                        image_token_id: 10,
                    }),
                    ngram: None,
                }
            }
            ModelId::Mistral5Flash => {
                let pattern = "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";
                let (layer_mixers, layer_ffns) = parse_mistral_pattern(pattern);
                Self {
                    id,
                    family: ModelFamily::Nn,
                    hidden: 5_632,
                    vocab: 262_144,
                    context: 1_048_576,
                    depth: layer_mixers.len(),
                    heads: 32,
                    kv_heads: 1,
                    head_dim: 256,
                    kv_dim: 256,
                    q_rank: None,
                    o_groups: None,
                    o_rank: None,
                    sliding_window: None,
                    linear_v_heads: Some(40),
                    linear_k_heads: Some(40),
                    linear_k_dim: Some(128),
                    linear_v_dim: Some(64),
                    linear_conv: Some(4),
                    index_heads: Some(8),
                    index_dim: Some(128),
                    index_topk: Some(2_048),
                    index_block: Some(1),
                    dense_inner: Some(22_528),
                    moe_experts: Some(512),
                    moe_top_k: Some(10),
                    moe_inner: Some(7_168),
                    moe_shared_inner: Some(7_168),
                    moe_latent: Some(1_536),
                    moe_clamp: Some(16.0),
                    residual: ResidualKind::ScaledStreams,
                    residual_streams: 3,
                    sinkhorn_iters: 0,
                    layer_mixers,
                    layer_ffns,
                    kv_sources: Vec::new(),
                    index_sources: Vec::new(),
                    candidate_source: None,
                    norm_eps: 1e-5,
                    softcap: None,
                    draft: Some(DraftKind::NextToken {
                        layers: 1,
                        depth: Some(3),
                    }),
                    vision: Some(VisionBudget {
                        layers: 30,
                        dim: 2_048,
                        heads: 16,
                        inner: 6_144,
                        patch: 14,
                        merge: 2,
                        max_tokens: 3_025,
                        min_pixels: 0,
                        max_side: Some(1_540),
                        image_token_id: 10,
                    }),
                    ngram: None,
                }
            }
        }
    }

    /// Total width across all residual streams (`residual_streams * hidden`).
    pub fn streams_dim(&self) -> usize {
        self.residual_streams * self.hidden
    }

    /// Declares persistent state planes matching `rapidtt/spec/state.py::declare`.
    pub fn declare_state(&self) -> Vec<StatePlane> {
        let mut planes = Vec::new();
        if self.family == ModelFamily::V41 {
            let win = self.sliding_window.unwrap_or(128);
            for l in 0..self.depth {
                planes.push(StatePlane {
                    name: format!("attn.window.{l}"),
                    kind: StateKind::Ring,
                    words: self.kv_dim,
                    ratio: 1,
                    rows: win + STATE_STEP_ROWS,
                    reads: win,
                    panel: (1, 1),
                    carry: false,
                    hub: false,
                    layer: Some(l),
                });
            }
            for &s in &self.kv_sources {
                let ratio = if s < 20 { 2 } else { 1 };
                planes.push(StatePlane {
                    name: format!("attn.global.{s}"),
                    kind: StateKind::Pages,
                    words: V41_RECORD_WORDS,
                    ratio,
                    rows: 0,
                    reads: 0,
                    panel: (1, 1),
                    carry: false,
                    hub: false,
                    layer: Some(s),
                });
                let idx_dim = self.index_dim.unwrap_or(128);
                planes.push(StatePlane {
                    name: format!("attn.tiles.{s}"),
                    kind: StateKind::Pages,
                    words: V41_TILE_WORDS,
                    ratio,
                    rows: 0,
                    reads: 0,
                    panel: (32, idx_dim / 32),
                    carry: false,
                    hub: true,
                    layer: Some(s),
                });
                planes.push(StatePlane {
                    name: format!("attn.keys.{s}"),
                    kind: StateKind::Ring,
                    words: idx_dim,
                    ratio,
                    rows: 256,
                    reads: 32,
                    panel: (1, 1),
                    carry: false,
                    hub: true,
                    layer: Some(s),
                });
                if ratio > 1 {
                    planes.push(StatePlane {
                        name: format!("attn.partial.{s}"),
                        kind: StateKind::Ring,
                        words: 2 * self.kv_dim,
                        ratio,
                        rows: STATE_STEP_ROWS / ratio + 1,
                        reads: 0,
                        panel: (1, 1),
                        carry: true,
                        hub: false,
                        layer: Some(s),
                    });
                }
            }
            if let Some(DraftKind::DSpark { layers, .. }) = &self.draft {
                for i in 0..*layers {
                    planes.push(StatePlane {
                        name: format!("draft.kv.{i}"),
                        kind: StateKind::Ring,
                        words: self.kv_dim,
                        ratio: 1,
                        rows: win + STATE_STEP_ROWS,
                        reads: win,
                        panel: (1, 1),
                        carry: false,
                        hub: true,
                        layer: None,
                    });
                }
            }
            return planes;
        }

        let ngram_layers: &[usize] = self
            .ngram
            .as_ref()
            .map(|n| n.layers.as_slice())
            .unwrap_or(&[]);
        for (l, mixer) in self.layer_mixers.iter().enumerate() {
            match mixer {
                MixerKind::LinearDelta => {
                    planes.push(StatePlane::latest(format!("matrix.{l}"), Some(l)));
                    planes.push(StatePlane::latest(format!("conv.{l}"), Some(l)));
                }
                MixerKind::GroupedSliding => {
                    let win = self.sliding_window.unwrap_or(2_048);
                    planes.push(StatePlane::ring(
                        format!("keys.{l}"),
                        win + STATE_CHUNK_ROWS,
                        win,
                        Some(l),
                    ));
                    planes.push(StatePlane::ring(
                        format!("values.{l}"),
                        win + STATE_CHUNK_ROWS,
                        win,
                        Some(l),
                    ));
                }
                MixerKind::GroupedFull => {
                    planes.push(StatePlane::pages(format!("keys.{l}"), 1, Some(l)));
                    planes.push(StatePlane::pages(format!("values.{l}"), 1, Some(l)));
                }
                MixerKind::GroupedSparse => {
                    planes.push(StatePlane::pages(format!("keys.{l}"), 1, Some(l)));
                    planes.push(StatePlane::pages(format!("values.{l}"), 1, Some(l)));
                    let blk = self.index_block.unwrap_or(1);
                    planes.push(StatePlane::pages(format!("index.{l}"), blk, Some(l)));
                    if blk > 1 {
                        planes.push(StatePlane::ring(
                            format!("block.{l}"),
                            2 * STATE_STEP_ROWS,
                            blk - 1,
                            Some(l),
                        ));
                    }
                }
                MixerKind::MlaAttention => unreachable!(),
            }
            if ngram_layers.contains(&l) {
                planes.push(StatePlane::latest(format!("ngram.{l}"), Some(l)));
            }
        }
        if let Some(draft) = &self.draft {
            match draft {
                DraftKind::DFlash2 { layers, .. } => {
                    let win = self.sliding_window.unwrap_or(2_048);
                    for i in 0..*layers {
                        planes.push(StatePlane::ring(
                            format!("draft.keys.{i}"),
                            win + STATE_CHUNK_ROWS,
                            win,
                            None,
                        ));
                        planes.push(StatePlane::ring(
                            format!("draft.values.{i}"),
                            win + STATE_CHUNK_ROWS,
                            win,
                            None,
                        ));
                    }
                }
                DraftKind::NextToken { layers, .. } => {
                    for i in 0..*layers {
                        planes.push(StatePlane::pages(format!("draft.keys.{i}"), 1, None));
                        planes.push(StatePlane::pages(format!("draft.values.{i}"), 1, None));
                    }
                    planes.push(StatePlane::latest("draft.hidden".to_string(), None));
                }
                DraftKind::DSpark { .. } => {}
            }
        }
        planes
    }
}

fn parse_mistral_pattern(pattern: &str) -> (Vec<MixerKind>, Vec<FfnKind>) {
    let mut mixers = Vec::new();
    let mut ffns = Vec::new();
    for ch in pattern.chars() {
        match ch {
            'M' => {
                mixers.push(MixerKind::LinearDelta);
                ffns.push(FfnKind::None);
            }
            '*' => {
                mixers.push(MixerKind::GroupedSparse);
                ffns.push(FfnKind::None);
            }
            '-' => {
                if let Some(last) = ffns.last_mut() {
                    *last = FfnKind::Dense;
                }
            }
            'E' => {
                if let Some(last) = ffns.last_mut() {
                    *last = FfnKind::Mixture;
                }
            }
            _ => {}
        }
    }
    (mixers, ffns)
}

/// Persistent KV/state plane kind matching `rapidtt/spec/state.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StateKind {
    Pages,
    Ring,
    Latest,
}

/// Declaration of one persistent buffer that survives across steps.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatePlane {
    pub name: String,
    pub kind: StateKind,
    pub words: usize,
    pub ratio: usize,
    pub rows: usize,
    pub reads: usize,
    pub panel: (usize, usize),
    pub carry: bool,
    pub hub: bool,
    pub layer: Option<usize>,
}

impl StatePlane {
    fn pages(name: String, ratio: usize, layer: Option<usize>) -> Self {
        Self {
            name,
            kind: StateKind::Pages,
            words: 0,
            ratio,
            rows: 0,
            reads: 0,
            panel: (1, 1),
            carry: false,
            hub: false,
            layer,
        }
    }

    fn ring(name: String, rows: usize, reads: usize, layer: Option<usize>) -> Self {
        Self {
            name,
            kind: StateKind::Ring,
            words: 0,
            ratio: 1,
            rows,
            reads,
            panel: (1, 1),
            carry: false,
            hub: false,
            layer,
        }
    }

    fn latest(name: String, layer: Option<usize>) -> Self {
        Self {
            name,
            kind: StateKind::Latest,
            words: 0,
            ratio: 1,
            rows: 0,
            reads: 0,
            panel: (1, 1),
            carry: false,
            hub: false,
            layer,
        }
    }

    /// Number of live rows after positions `0..n-1` are written.
    pub fn live_rows(&self, n: usize) -> usize {
        match self.kind {
            StateKind::Latest => {
                if n > 0 {
                    self.rows
                } else {
                    0
                }
            }
            StateKind::Pages | StateKind::Ring => {
                if self.carry {
                    if !n.is_multiple_of(self.ratio.max(1)) {
                        self.rows
                    } else {
                        0
                    }
                } else {
                    let records = n / self.ratio.max(1);
                    let (per, rows) = self.panel;
                    let paneled = records.div_ceil(per.max(1)) * rows;
                    if self.kind == StateKind::Pages {
                        paneled
                    } else {
                        paneled.min(self.rows)
                    }
                }
            }
        }
    }

    /// Positions that can be rewound safely; `None` means arbitrary rewind.
    pub fn rewind(&self) -> Option<usize> {
        match self.kind {
            StateKind::Pages => None,
            StateKind::Latest => Some(0),
            StateKind::Ring => {
                if self.carry {
                    Some((self.rows * self.ratio).saturating_sub(1))
                } else {
                    Some(self.rows.saturating_sub(self.reads) * self.ratio)
                }
            }
        }
    }
}

/// Multi-rank / multi-card placement plan mirroring `rapidtt/spec/layout.py`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayoutPlan {
    pub depth: usize,
    pub heads: usize,
    pub experts: Option<usize>,
    pub ranks: usize,
    pub cards_per_rank: usize,
    pub stages: usize,
    pub expert_shards: usize,
    pub parts: usize,
}

impl LayoutPlan {
    /// Builds and validates a `LayoutPlan` for `model`.
    pub fn new(
        model: &ModelArchSpec,
        ranks: usize,
        cards_per_rank: usize,
        stages: usize,
        expert_shards: usize,
        parts: usize,
    ) -> Result<Self> {
        let shards = ranks * cards_per_rank;
        if ranks == 0 || cards_per_rank == 0 || stages == 0 || expert_shards == 0 || parts == 0 {
            return Err(HwError::InvalidArgument(
                "layout dimensions must all be >= 1".into(),
            ));
        }
        if !model.depth.is_multiple_of(stages)
            || !stages.is_multiple_of(ranks)
            || !expert_shards.is_multiple_of(ranks)
        {
            return Err(HwError::InvalidArgument(format!(
                "{stages} stages and {expert_shards} expert shards do not divide depth {} over {ranks} ranks",
                model.depth
            )));
        }
        if !parts.is_multiple_of(shards) {
            return Err(HwError::InvalidArgument(format!(
                "{parts} parts do not divide over {shards} cards"
            )));
        }
        Ok(Self {
            depth: model.depth,
            heads: model.heads,
            experts: model.moe_experts,
            ranks,
            cards_per_rank,
            stages,
            expert_shards,
            parts,
        })
    }

    /// Standard single-host or 2x2 layout preset for `total_cards` in `{1, 2, 4}`.
    pub fn preset(model: &ModelArchSpec, total_cards: usize) -> Result<Self> {
        let (ranks, cards, stages, shards, parts) = match total_cards {
            1 => (1, 1, 1, 1, 1),
            2 => (1, 2, 1, 1, 2),
            4 => (2, 2, 2, 2, 4),
            other => {
                return Err(HwError::InvalidArgument(format!(
                    "unsupported card count {other}; expected 1, 2, or 4"
                )))
            }
        };
        // Non-divisible depths (e.g. Qwen4=40, Nano=40, Flash=52, Glimmer=52, V41=40) all divide by 2.
        Self::new(model, ranks, cards, stages, shards, parts)
    }

    /// Layout string (`"1x1"`, `"1x2"`, `"2x1"`, `"2x2"`).
    pub fn name(&self) -> String {
        format!("{}x{}", self.ranks, self.cards_per_rank)
    }

    /// Total card shards across all ranks.
    pub fn shards(&self) -> usize {
        self.ranks * self.cards_per_rank
    }

    /// Global shard index for `(rank, card)`.
    pub fn shard(&self, rank: usize, card: usize) -> usize {
        rank * self.cards_per_rank + card
    }

    /// Pipeline stage index for `layer`.
    pub fn stage(&self, layer: usize) -> usize {
        layer * self.stages / self.depth
    }

    /// Owning rank for `layer`.
    pub fn layer_rank(&self, layer: usize) -> usize {
        self.stage(layer) * self.ranks / self.stages
    }

    /// Contiguous layer range assigned to `rank`.
    pub fn layers(&self, rank: usize) -> std::ops::Range<usize> {
        let n = self.depth / self.ranks;
        (n * rank)..(n * (rank + 1))
    }

    /// Owning rank for routed `expert`.
    pub fn expert_rank(&self, expert: usize) -> usize {
        (expert % self.expert_shards) * self.ranks / self.expert_shards
    }

    /// Shared-expert card index within the layer's owning rank.
    pub fn shared_card(&self) -> usize {
        self.cards_per_rank - 1
    }

    /// Attention head range for `part`.
    pub fn heads_of(&self, part: usize) -> std::ops::Range<usize> {
        let n = self.heads / self.parts;
        (n * part)..(n * (part + 1))
    }

    /// Rank that owns token embeddings.
    pub fn embed_rank(&self) -> usize {
        self.layer_rank(0)
    }

    /// Rank that owns the final RMS norm and vocab head.
    pub fn head_rank(&self) -> usize {
        self.layer_rank(self.depth - 1)
    }
}

/// Per-layout measured GDDR headroom table for DeepSeek V4.1 (`rapidtt/spec/room.py`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct V41RoomTable {
    pub left_mib: Vec<Vec<u64>>,
    pub experts_mib: Vec<Vec<u64>>,
    pub plans_mib: Vec<Vec<u64>>,
    pub prefill_mib: Vec<Vec<u64>>,
    pub idle_mib: Vec<Vec<u64>>,
    pub mirror_jobs: Option<Vec<u32>>,
    pub cache_slots: Vec<u32>,
}

/// Measured NN per-card fixed bytes before KV/movable experts (`rapidtt/spec/room.py`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct NnRoomEntry {
    pub page_bytes: u64,
    pub slot_bytes: u64,
    pub saved_without_images_bytes: u64,
    pub fixed_primary_bytes: u64,
    pub fixed_secondary_bytes: Option<u64>,
}

/// Solved GDDR, host RAM, and L1 placement feasibility result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoomFeasibility {
    pub model_id: ModelId,
    pub layout_name: String,
    pub total_cards: usize,
    pub fits: bool,
    pub gddr_per_card_bytes: u64,
    pub gddr_reserved_per_card_bytes: u64,
    pub gddr_available_for_experts_bytes: Vec<u64>,
    pub total_card_budget_bytes: u64,
    pub required_card_bytes: u64,
    pub missing_gddr_bytes: u64,
    pub host_ram_budget_bytes: u64,
    pub host_experts_bytes: u64,
    pub experts_spill_to_gddr_bytes: u64,
    pub usable_l1_per_core_bytes: u32,
    pub cache_slots_per_rank: Vec<u32>,
    pub kv_page_bytes_per_card: u64,
    pub kv_slot_bytes_per_card: u64,
    pub estimated_kv_pages: u64,
}

/// GDDR, Host RAM, and L1 budget solver porting `rapidtt/spec/room.py`.
pub struct RoomBudget;

impl RoomBudget {
    /// Returns the measured DeepSeek V4.1 GDDR room table for `"1x1"`, `"1x2"`, `"2x1"`, or `"2x2"`.
    pub fn v41_table(layout_name: &str) -> Option<V41RoomTable> {
        match layout_name {
            "2x2" => Some(V41RoomTable {
                left_mib: vec![vec![31_007, 30_761], vec![31_020, 30_805]],
                experts_mib: vec![vec![26_999, 27_035], vec![24_314, 25_002]],
                plans_mib: vec![vec![24, 248], vec![56, 76]],
                prefill_mib: vec![vec![808, 624], vec![1_064, 656]],
                idle_mib: vec![vec![552, 376], vec![800, 266]],
                mirror_jobs: Some(vec![700, 1_000]),
                cache_slots: vec![800, 1_000],
            }),
            "1x2" => Some(V41RoomTable {
                left_mib: vec![vec![29_931, 29_423]],
                experts_mib: vec![vec![21_829, 23_151]],
                plans_mib: vec![vec![256, 256]],
                prefill_mib: vec![vec![1_064, 800]],
                idle_mib: vec![vec![0, 0]],
                mirror_jobs: None,
                cache_slots: vec![2_200],
            }),
            "2x1" => Some(V41RoomTable {
                left_mib: vec![vec![29_674], vec![29_680]],
                experts_mib: vec![vec![24_403], vec![19_502]],
                plans_mib: vec![vec![256], vec![256]],
                prefill_mib: vec![vec![808], vec![1_064]],
                idle_mib: vec![vec![0], vec![0]],
                mirror_jobs: None,
                cache_slots: vec![2_000, 2_000],
            }),
            "1x1" => Some(V41RoomTable {
                left_mib: vec![vec![27_235]],
                experts_mib: vec![vec![16_248]],
                plans_mib: vec![vec![256]],
                prefill_mib: vec![vec![1_232]],
                idle_mib: vec![vec![0]],
                mirror_jobs: None,
                cache_slots: vec![2_000],
            }),
            _ => None,
        }
    }

    /// Returns measured NN per-card fixed bytes from `rapidtt/spec/room.py::NN`.
    pub fn nn_entry(model: ModelId, cards: usize) -> Option<NnRoomEntry> {
        match (model, cards) {
            (ModelId::MuseGlimmer15, 1) => Some(NnRoomEntry {
                page_bytes: 28_966_912,
                slot_bytes: 131_465_216,
                saved_without_images_bytes: 2_280_663_040,
                fixed_primary_bytes: 22_876_217_856,
                fixed_secondary_bytes: None,
            }),
            (ModelId::MuseGlimmer15, 2) => Some(NnRoomEntry {
                page_bytes: 14_483_456,
                slot_bytes: 65_732_608,
                saved_without_images_bytes: 2_238_711_808,
                fixed_primary_bytes: 14_476_710_912,
                fixed_secondary_bytes: Some(21_988_086_784),
            }),
            (ModelId::MuseGlimmer15, 4) => Some(NnRoomEntry {
                page_bytes: 14_483_456,
                slot_bytes: 54_591_488,
                saved_without_images_bytes: 2_220_328_960,
                fixed_primary_bytes: 10_333_273_088,
                fixed_secondary_bytes: Some(14_272_904_192),
            }),
            (ModelId::Qwen435BA3B, 1) => Some(NnRoomEntry {
                page_bytes: 50_552_832,
                slot_bytes: 123_047_936,
                saved_without_images_bytes: 106_954_752,
                fixed_primary_bytes: 26_587_582_976,
                fixed_secondary_bytes: None,
            }),
            (ModelId::Qwen435BA3B, 2) => Some(NnRoomEntry {
                page_bytes: 50_552_832,
                slot_bytes: 62_498_816,
                saved_without_images_bytes: 213_909_504,
                fixed_primary_bytes: 16_418_025_984,
                fixed_secondary_bytes: Some(24_653_541_888),
            }),
            (ModelId::Qwen435BA3B, 4) => Some(NnRoomEntry {
                page_bytes: 50_552_832,
                slot_bytes: 32_224_256,
                saved_without_images_bytes: 53_477_376,
                fixed_primary_bytes: 11_008_552_768,
                fixed_secondary_bytes: Some(15_084_105_536),
            }),
            (ModelId::Mistral5Nano, 1) => Some(NnRoomEntry {
                page_bytes: 28_606_464,
                slot_bytes: 135_610_368,
                saved_without_images_bytes: 2_058_485_760,
                fixed_primary_bytes: 8_115_655_680,
                fixed_secondary_bytes: Some(7_121_384_448),
            }),
            (ModelId::Mistral5Nano, 2) => Some(NnRoomEntry {
                page_bytes: 28_606_464,
                slot_bytes: 68_001_792,
                saved_without_images_bytes: 1_954_480_128,
                fixed_primary_bytes: 6_342_970_368,
                fixed_secondary_bytes: Some(5_895_318_528),
            }),
            (ModelId::Mistral5Nano, 4) => Some(NnRoomEntry {
                page_bytes: 28_606_464,
                slot_bytes: 34_197_504,
                saved_without_images_bytes: 1_927_741_440,
                fixed_primary_bytes: 4_836_063_232,
                fixed_secondary_bytes: Some(4_611_601_408),
            }),
            (ModelId::Mistral5Flash, 4) => Some(NnRoomEntry {
                page_bytes: 41_320_448,
                slot_bytes: 71_146_496,
                saved_without_images_bytes: 2_091_984_896,
                fixed_primary_bytes: 9_820_104_704,
                fixed_secondary_bytes: Some(8_925_304_832),
            }),
            _ => None,
        }
    }

    /// Extra cache slots unlocked on `1x2` compact DeepSeek V4.1.
    pub fn extra_slots(layout_name: &str, precision: PrecisionLevel) -> u32 {
        if layout_name == "1x2" && precision == PrecisionLevel::Compact {
            40 * 64 - 2_200
        } else {
            0
        }
    }

    /// Additional GDDR bytes relative to the 32 GiB baseline card.
    pub fn gddr_delta_bytes(gddr_gib: usize) -> i64 {
        ((gddr_gib as i64) - (BASELINE_GDDR_GIB as i64)) << 30
    }

    /// Solves GDDR, Host RAM, and L1 placement feasibility for `(model, precision, machine, layout)`.
    pub fn solve(
        model: &ModelArchSpec,
        precision: &PrecisionSpec,
        machine: &MachineSpec,
        layout: &LayoutPlan,
        with_images: bool,
        slots: usize,
    ) -> Result<RoomFeasibility> {
        let total_cards = layout.shards();
        if total_cards == 0 {
            return Err(HwError::InvalidArgument("layout has 0 cards".into()));
        }
        let gddr_per_card = (machine.gddr_gib as u64) << 30;
        let card_spec = machine
            .card_spec(0)
            .unwrap_or_else(|_| CardSpec::p150a(5, 16));
        let usable_l1 = card_spec.usable_l1_bytes();

        let hosts = machine.hosts.len().max(1) as u64;
        let usable_host_ram_per_host =
            (machine.ram_gib as u64).saturating_sub(HOST_RAM_RESERVE_GIB) << 30;
        let host_ram_budget = hosts.saturating_mul(usable_host_ram_per_host);
        let host_experts_bytes = (precision.experts_gb * 1e9) as u64;
        let experts_spill = host_experts_bytes.saturating_sub(host_ram_budget);

        let per_card_usable = gddr_per_card.saturating_sub(CARD_RESERVE_BYTES);
        let total_card_budget = per_card_usable.saturating_mul(total_cards as u64);
        let required_card_bytes = ((precision.cards_gb * 1e9) as u64).saturating_add(experts_spill);

        if let Some(table) = Self::v41_table(&layout.name()).filter(|_| model.id.is_v41()) {
            let delta = Self::gddr_delta_bytes(machine.gddr_gib);
            let mut avail_experts = Vec::with_capacity(total_cards);
            for row in &table.experts_mib {
                for &mib in row {
                    let bytes = (mib << 20) as i64 + delta;
                    avail_experts.push(bytes.max(0) as u64);
                }
            }
            let reserved =
                gddr_per_card.saturating_sub(avail_experts.iter().copied().min().unwrap_or(0));
            let mut cache_slots = table.cache_slots.clone();
            if let Some(first) = cache_slots.first_mut() {
                *first += Self::extra_slots(&layout.name(), precision.level);
            }
            let missing_gddr = required_card_bytes.saturating_sub(total_card_budget);
            let est_pages = avail_experts.iter().copied().min().unwrap_or(0) / (64 << 20);
            return Ok(RoomFeasibility {
                model_id: model.id,
                layout_name: layout.name(),
                total_cards,
                fits: missing_gddr == 0,
                gddr_per_card_bytes: gddr_per_card,
                gddr_reserved_per_card_bytes: reserved,
                gddr_available_for_experts_bytes: avail_experts,
                total_card_budget_bytes: total_card_budget,
                required_card_bytes,
                missing_gddr_bytes: missing_gddr,
                host_ram_budget_bytes: host_ram_budget,
                host_experts_bytes,
                experts_spill_to_gddr_bytes: experts_spill,
                usable_l1_per_core_bytes: usable_l1,
                cache_slots_per_rank: cache_slots,
                kv_page_bytes_per_card: 64 << 20,
                kv_slot_bytes_per_card: 32 << 20,
                estimated_kv_pages: est_pages,
            });
        }

        if let Some(entry) = Self::nn_entry(model.id, total_cards) {
            let fixed = match precision.level {
                PrecisionLevel::High | PrecisionLevel::Compact => entry
                    .fixed_secondary_bytes
                    .unwrap_or(entry.fixed_primary_bytes),
                _ => entry.fixed_primary_bytes,
            };
            let image_saving = if with_images {
                0
            } else {
                entry.saved_without_images_bytes
            };
            let effective_fixed = fixed
                .saturating_sub(image_saving)
                .saturating_add(NN_REAL_GDDR_MARGIN);
            let slot_need = entry.slot_bytes.saturating_mul(slots.max(1) as u64);
            let spill_per_card = experts_spill.div_ceil(total_cards as u64);
            let need_per_card = effective_fixed
                .saturating_add(slot_need)
                .saturating_add(spill_per_card);
            let free_per_card = gddr_per_card.saturating_sub(need_per_card);
            let missing_per_card = need_per_card.saturating_sub(gddr_per_card);
            let est_pages = free_per_card.checked_div(entry.page_bytes).unwrap_or(0);
            return Ok(RoomFeasibility {
                model_id: model.id,
                layout_name: layout.name(),
                total_cards,
                fits: missing_per_card == 0,
                gddr_per_card_bytes: gddr_per_card,
                gddr_reserved_per_card_bytes: effective_fixed,
                gddr_available_for_experts_bytes: vec![free_per_card; total_cards],
                total_card_budget_bytes: gddr_per_card.saturating_mul(total_cards as u64),
                required_card_bytes: need_per_card.saturating_mul(total_cards as u64),
                missing_gddr_bytes: missing_per_card.saturating_mul(total_cards as u64),
                host_ram_budget_bytes: host_ram_budget,
                host_experts_bytes,
                experts_spill_to_gddr_bytes: experts_spill,
                usable_l1_per_core_bytes: usable_l1,
                cache_slots_per_rank: vec![0; layout.ranks],
                kv_page_bytes_per_card: entry.page_bytes,
                kv_slot_bytes_per_card: entry.slot_bytes,
                estimated_kv_pages: est_pages,
            });
        }

        // Fallback analytical estimate for unmeasured card counts (e.g. Mistral 5 Flash on 1/2 cards).
        let missing_gddr = required_card_bytes.saturating_sub(total_card_budget);
        let free_per_card =
            total_card_budget.saturating_sub(required_card_bytes) / (total_cards as u64);
        Ok(RoomFeasibility {
            model_id: model.id,
            layout_name: layout.name(),
            total_cards,
            fits: missing_gddr == 0,
            gddr_per_card_bytes: gddr_per_card,
            gddr_reserved_per_card_bytes: (required_card_bytes / total_cards as u64)
                .min(gddr_per_card),
            gddr_available_for_experts_bytes: vec![free_per_card; total_cards],
            total_card_budget_bytes: total_card_budget,
            required_card_bytes,
            missing_gddr_bytes: missing_gddr,
            host_ram_budget_bytes: host_ram_budget,
            host_experts_bytes,
            experts_spill_to_gddr_bytes: experts_spill,
            usable_l1_per_core_bytes: usable_l1,
            cache_slots_per_rank: vec![0; layout.ranks],
            kv_page_bytes_per_card: 0,
            kv_slot_bytes_per_card: 0,
            estimated_kv_pages: 0,
        })
    }
}

/// Kernel selection rules mirroring `rapidtt/spec/kernels.py::choose`.
pub fn choose_kernel(
    operation: &str,
    rows: usize,
    lookup: bool,
    alone: bool,
    whole: bool,
    parts: usize,
) -> &'static str {
    match operation {
        "attention.query" => {
            if lookup && whole && !alone && rows >= 3 {
                "split"
            } else if lookup && rows >= 6 {
                "beside"
            } else if (lookup || alone) && rows >= 3 {
                "before"
            } else if rows >= 3 {
                "packet"
            } else {
                "apart"
            }
        }
        "attention.heads" => {
            if (parts == 1 && (4..=8).contains(&rows)) || (parts > 1 && rows <= 6) {
                "crush"
            } else {
                "parts"
            }
        }
        "projection.linear" => {
            if (5..=8).contains(&rows) {
                "pipeline"
            } else {
                "plain"
            }
        }
        "gates.card" => {
            if alone && (4..=8).contains(&rows) {
                "hub"
            } else {
                "leaf"
            }
        }
        "gates" => {
            if rows <= 8 {
                "tail"
            } else {
                "slices"
            }
        }
        "router" => {
            if alone && (4..=8).contains(&rows) {
                "sends"
            } else if rows <= 8 {
                "tail"
            } else {
                "slices"
            }
        }
        "residual" => {
            if rows == 6 {
                "six"
            } else if rows == 7 || rows == 8 {
                "spill"
            } else {
                "any"
            }
        }
        "ngram.gate" => {
            if rows >= 110 {
                "rows"
            } else {
                "split"
            }
        }
        _ => "default",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_five_model_specs_match_upstream_dimensions() {
        let all = ModelArchSpec::all();
        assert_eq!(all.len(), 5);

        let v41 = ModelArchSpec::from_id(ModelId::DeepSeekV41Flash);
        assert_eq!(v41.family, ModelFamily::V41);
        assert_eq!(v41.depth, 40);
        assert_eq!(v41.hidden, 5_120);
        assert_eq!(v41.vocab, 129_280);
        assert_eq!(v41.moe_experts, Some(384));
        assert_eq!(v41.moe_top_k, Some(6));
        assert_eq!(v41.residual_streams, 4);
        assert_eq!(v41.sinkhorn_iters, 20);
        assert_eq!(v41.kv_sources, vec![2, 8, 14, 20]);

        let glimmer = ModelArchSpec::from_id(ModelId::MuseGlimmer15);
        assert_eq!(glimmer.depth, 52);
        assert_eq!(glimmer.hidden, 6_656);
        assert_eq!(glimmer.vocab, 202_048);
        assert!(matches!(
            glimmer.draft,
            Some(DraftKind::DFlash2 { block: 15, .. })
        ));

        let qwen = ModelArchSpec::from_id(ModelId::Qwen435BA3B);
        assert_eq!(qwen.depth, 40);
        assert_eq!(qwen.hidden, 2_048);
        assert_eq!(qwen.vocab, 248_320);
        assert_eq!(
            qwen.layer_mixers
                .iter()
                .filter(|m| **m == MixerKind::GroupedSparse)
                .count(),
            10
        );

        let nano = ModelArchSpec::from_id(ModelId::Mistral5Nano);
        assert_eq!(nano.depth, 40);
        assert_eq!(nano.hidden, 3_072);
        assert_eq!(nano.vocab, 262_144);
        assert_eq!(nano.moe_experts, Some(512));

        let flash = ModelArchSpec::from_id(ModelId::Mistral5Flash);
        assert_eq!(flash.depth, 52);
        assert_eq!(flash.hidden, 5_632);
        assert_eq!(flash.vocab, 262_144);
    }

    #[test]
    fn room_budget_solver_for_1_2_4_cards() {
        let nano = ModelArchSpec::from_id(ModelId::Mistral5Nano);
        let nano_std =
            PrecisionSpec::for_model(ModelId::Mistral5Nano, PrecisionLevel::Standard).unwrap();
        let nano_cmp =
            PrecisionSpec::for_model(ModelId::Mistral5Nano, PrecisionLevel::Compact).unwrap();

        for cards in [1, 2, 4] {
            let machine = MachineSpec::local_p150a(cards, 128, vec![[5, 16]; cards]).unwrap();
            let layout = LayoutPlan::preset(&nano, cards).unwrap();
            let res = RoomBudget::solve(&nano, &nano_std, &machine, &layout, false, 4).unwrap();
            assert!(
                res.fits,
                "nano standard should fit on {cards} cards: {res:?}"
            );
            assert!(res.usable_l1_per_core_bytes > 1_300_000);
            assert_eq!(res.total_cards, cards);

            let cmp_res = RoomBudget::solve(&nano, &nano_cmp, &machine, &layout, false, 4).unwrap();
            assert!(cmp_res.fits, "nano compact should fit on {cards} cards");
        }

        // DeepSeek V4.1 compact on 1x2 unlocks extra slots; 2x2 with 2x128 GiB fits standard.
        let v41 = ModelArchSpec::from_id(ModelId::DeepSeekV41Flash);
        let v41_cmp =
            PrecisionSpec::for_model(ModelId::DeepSeekV41Flash, PrecisionLevel::Compact).unwrap();
        let m1x2 = MachineSpec::local_p150a(2, 160, vec![[5, 16], [4, 4]]).unwrap();
        let l1x2 = LayoutPlan::preset(&v41, 2).unwrap();
        let r1x2 = RoomBudget::solve(&v41, &v41_cmp, &m1x2, &l1x2, false, 1).unwrap();
        assert!(r1x2.fits);
        assert_eq!(r1x2.cache_slots_per_rank, vec![40 * 64]);

        let v41_std =
            PrecisionSpec::for_model(ModelId::DeepSeekV41Flash, PrecisionLevel::Standard).unwrap();
        let m2x2 = MachineSpec::cluster_p150a(2, 2, 128, vec![[5, 16], [4, 4]]).unwrap();
        let l2x2 = LayoutPlan::preset(&v41, 4).unwrap();
        let r2x2 = RoomBudget::solve(&v41, &v41_std, &m2x2, &l2x2, false, 1).unwrap();
        assert!(r2x2.fits);
        assert_eq!(r2x2.cache_slots_per_rank, vec![800, 1_000]);

        // Undersized 1-card machine cannot fit DeepSeek V4.1 max.
        let v41_max =
            PrecisionSpec::for_model(ModelId::DeepSeekV41Flash, PrecisionLevel::Max).unwrap();
        let m1x1 = MachineSpec::local_p150a(1, 32, vec![[5, 16]]).unwrap();
        let l1x1 = LayoutPlan::preset(&v41, 1).unwrap();
        let r1x1 = RoomBudget::solve(&v41, &v41_max, &m1x1, &l1x1, false, 1).unwrap();
        assert!(!r1x1.fits);
        assert!(r1x1.missing_gddr_bytes > 0);
    }

    #[test]
    fn state_planes_and_ngram_primes() {
        let v41 = ModelArchSpec::from_id(ModelId::DeepSeekV41Flash);
        let planes = v41.declare_state();
        assert!(planes.iter().any(|p| p.name == "attn.window.0"));
        assert!(planes
            .iter()
            .any(|p| p.name == "attn.global.2" && p.ratio == 2));
        assert!(planes.iter().any(|p| p.name == "attn.partial.2" && p.carry));
        assert!(planes.iter().any(|p| p.name == "draft.kv.0" && p.hub));

        let ps = first_primes(10, 4);
        assert_eq!(ps, vec![11, 13, 17, 19]);

        let ng = v41.ngram.as_ref().unwrap();
        let factors = ng.derive_factors(v41.vocab, 1234);
        assert_eq!(factors.len(), 2);
        assert!(factors.iter().flatten().all(|&f| f % 2 == 1));
    }

    #[test]
    fn kernel_chooser_and_prefill_checks() {
        assert_eq!(
            choose_kernel("attention.query", 4, true, false, true, 1),
            "split"
        );
        assert_eq!(
            choose_kernel("attention.query", 6, true, true, true, 1),
            "beside"
        );
        assert_eq!(
            choose_kernel("attention.heads", 6, false, false, true, 1),
            "crush"
        );
        assert_eq!(
            choose_kernel("projection.linear", 8, false, true, true, 1),
            "pipeline"
        );
        assert_eq!(choose_kernel("residual", 6, false, true, true, 1), "six");
        assert_eq!(
            choose_kernel("ngram.gate", 128, false, true, true, 1),
            "rows"
        );

        let mut p =
            PrecisionSpec::for_model(ModelId::DeepSeekV41Flash, PrecisionLevel::Standard).unwrap();
        assert!(p.against_prefill().is_empty());
        p.formats
            .insert("attention.output_b".into(), FormatKind::Bfp8);
        assert_eq!(p.against_prefill().len(), 1);
    }

    #[test]
    fn pcie_bandwidth_formula_matches_python() {
        let card = CardSpec::p150a(5, 16);
        let expected = 16.0 * 1e9 * 32.0 * 128.0 / 130.0 / 8.0;
        assert!((card.from_ram_bytes_per_sec() - expected).abs() < 1e-3);
    }
}
