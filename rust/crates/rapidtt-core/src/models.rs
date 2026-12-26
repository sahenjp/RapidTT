//! Catalog of RapidTT models, precision profiles, and host/card hardware probing.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};

const GIB_TO_GB: f64 = 1.073741824;
const CARD_RESERVE_GB: f64 = 1.0;
const HOST_RAM_RESERVE_GIB: f64 = 18.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PrecisionLevel {
    Compact,
    Standard,
    High,
    Max,
}

impl PrecisionLevel {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Compact => "compact",
            Self::Standard => "standard",
            Self::High => "high",
            Self::Max => "max",
        }
    }
}

impl fmt::Display for PrecisionLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for PrecisionLevel {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "compact" => Ok(Self::Compact),
            "standard" => Ok(Self::Standard),
            "high" => Ok(Self::High),
            "max" => Ok(Self::Max),
            other => Err(CoreError::ModelError(format!(
                "unknown precision level '{other}'"
            ))),
        }
    }
}

/// Memory footprint and measured quality of one precision level of a model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrecisionProfile {
    pub level: PrecisionLevel,
    /// Minimum non-offloadable card memory across all cards (GB, 1e9 bytes).
    pub cards_gb: f64,
    /// Offloadable expert memory that can live in host RAM (GB, 1e9 bytes).
    pub experts_gb: f64,
    pub kl: f64,
    pub top1: f64,
}

/// Static specification of a supported RapidTT model.
#[derive(Debug, Clone, Copy)]
pub struct ModelSpec {
    pub id: &'static str,
    pub aliases: &'static [&'static str],
    pub vocab_size: usize,
    pub eos_token_id: i32,
    pub context_length: usize,
    pub default_temperature: f64,
    pub default_top_p: f64,
    pub default_top_k: i32,
    pub default_min_p: f64,
    pub supports_dspark: bool,
    pub levels: &'static [PrecisionProfile],
}

impl ModelSpec {
    pub fn level(&self, level: PrecisionLevel) -> Option<&'static PrecisionProfile> {
        self.levels.iter().find(|p| p.level == level)
    }

    pub fn default_level(&self) -> &'static PrecisionProfile {
        self.level(PrecisionLevel::Standard)
            .unwrap_or(&self.levels[0])
    }
}

static DEEPSEEK_V41_LEVELS: &[PrecisionProfile] = &[
    PrecisionProfile {
        level: PrecisionLevel::Compact,
        cards_gb: 15.0,
        experts_gb: 119.0,
        kl: 0.586,
        top1: 0.7308,
    },
    PrecisionProfile {
        level: PrecisionLevel::Standard,
        cards_gb: 27.0,
        experts_gb: 109.0,
        kl: 0.4882,
        top1: 0.7563,
    },
    PrecisionProfile {
        level: PrecisionLevel::High,
        cards_gb: 49.0,
        experts_gb: 90.0,
        kl: 0.4242,
        top1: 0.7807,
    },
    PrecisionProfile {
        level: PrecisionLevel::Max,
        cards_gb: 60.0,
        experts_gb: 82.0,
        kl: 0.3846,
        top1: 0.8051,
    },
];

static MUSE_GLIMMER_LEVELS: &[PrecisionProfile] = &[
    PrecisionProfile {
        level: PrecisionLevel::Standard,
        cards_gb: 19.5,
        experts_gb: 0.0,
        kl: 0.0191,
        top1: 0.938,
    },
    PrecisionProfile {
        level: PrecisionLevel::High,
        cards_gb: 34.0,
        experts_gb: 0.0,
        kl: 0.0011,
        top1: 0.988,
    },
];

static QWEN4_LEVELS: &[PrecisionProfile] = &[
    PrecisionProfile {
        level: PrecisionLevel::Standard,
        cards_gb: 22.6,
        experts_gb: 0.0,
        kl: 0.0614,
        top1: 0.901,
    },
    PrecisionProfile {
        level: PrecisionLevel::High,
        cards_gb: 39.1,
        experts_gb: 0.0,
        kl: 0.0221,
        top1: 0.945,
    },
];

static MISTRAL5_NANO_LEVELS: &[PrecisionProfile] = &[
    PrecisionProfile {
        level: PrecisionLevel::Compact,
        cards_gb: 4.7,
        experts_gb: 40.9,
        kl: 0.1282,
        top1: 0.855,
    },
    PrecisionProfile {
        level: PrecisionLevel::Standard,
        cards_gb: 5.6,
        experts_gb: 52.5,
        kl: 0.0058,
        top1: 0.963,
    },
];

static MISTRAL5_FLASH_LEVELS: &[PrecisionProfile] = &[
    PrecisionProfile {
        level: PrecisionLevel::Compact,
        cards_gb: 13.6,
        experts_gb: 182.5,
        kl: 0.1971,
        top1: 0.867,
    },
    PrecisionProfile {
        level: PrecisionLevel::Standard,
        cards_gb: 16.3,
        experts_gb: 234.6,
        kl: 0.0093,
        top1: 0.958,
    },
];

pub static MODELS: &[ModelSpec] = &[
    ModelSpec {
        id: "deepseek-v4.1-flash",
        aliases: &["deepseek-v4.1-flash-1214"],
        vocab_size: 129_280,
        eos_token_id: 1,
        context_length: 1_048_576,
        default_temperature: 1.0,
        default_top_p: 1.0,
        default_top_k: 0,
        default_min_p: 0.0,
        supports_dspark: true,
        levels: DEEPSEEK_V41_LEVELS,
    },
    ModelSpec {
        id: "muse-glimmer-1.5",
        aliases: &[],
        vocab_size: 202_048,
        eos_token_id: 200_001,
        context_length: 1_048_576,
        default_temperature: 1.0,
        default_top_p: 0.95,
        default_top_k: 64,
        default_min_p: 0.0,
        supports_dspark: false,
        levels: MUSE_GLIMMER_LEVELS,
    },
    ModelSpec {
        id: "qwen4-35b-a3b",
        aliases: &[],
        vocab_size: 248_320,
        eos_token_id: 248_044,
        context_length: 1_048_576,
        default_temperature: 1.0,
        default_top_p: 0.95,
        default_top_k: 20,
        default_min_p: 0.0,
        supports_dspark: false,
        levels: QWEN4_LEVELS,
    },
    ModelSpec {
        id: "mistral-5-nano",
        aliases: &[],
        vocab_size: 262_144,
        eos_token_id: 2,
        context_length: 1_048_576,
        default_temperature: 1.0,
        default_top_p: 1.0,
        default_top_k: 0,
        default_min_p: 0.005,
        supports_dspark: false,
        levels: MISTRAL5_NANO_LEVELS,
    },
    ModelSpec {
        id: "mistral-5-flash",
        aliases: &[],
        vocab_size: 262_144,
        eos_token_id: 2,
        context_length: 1_048_576,
        default_temperature: 1.0,
        default_top_p: 1.0,
        default_top_k: 0,
        default_min_p: 0.005,
        supports_dspark: false,
        levels: MISTRAL5_FLASH_LEVELS,
    },
];

/// Looks up a model specification by canonical ID or alias.
pub fn find_model(name: &str) -> Option<&'static ModelSpec> {
    let trimmed = name.trim();
    MODELS
        .iter()
        .find(|m| m.id == trimmed || m.aliases.contains(&trimmed))
}

/// Parses `MODEL` or `MODEL:LEVEL`, returning `(spec, level)`.
pub fn parse_model_spec(spec_str: &str) -> Result<(&'static ModelSpec, &'static PrecisionProfile)> {
    let (model_name, level_str) = match spec_str.split_once(':') {
        Some((m, l)) => (m, Some(l)),
        None => (spec_str, None),
    };
    let model = find_model(model_name)
        .ok_or_else(|| CoreError::ModelError(format!("unknown model '{model_name}'")))?;
    let profile = match level_str {
        Some(l) => {
            let lvl = PrecisionLevel::from_str(l)?;
            model.level(lvl).ok_or_else(|| {
                CoreError::ModelError(format!(
                    "model '{}' does not support precision level '{lvl}'",
                    model.id
                ))
            })?
        }
        None => model.default_level(),
    };
    Ok((model, profile))
}

/// Hardware description matching `config/machines/*.json` (`machine.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MachineInfo {
    pub hosts: Vec<String>,
    pub cards: usize,
    #[serde(default)]
    pub pcie: Vec<[u32; 2]>,
    pub gddr_gib: usize,
    pub ram_gib: usize,
    #[serde(default)]
    pub total_ram_gib: usize,
    #[serde(default = "default_arch")]
    pub arch: String,
    #[serde(default)]
    pub card_ids: Vec<usize>,
    #[serde(default)]
    pub card_types: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub releases: BTreeMap<String, PathBuf>,
}

fn default_arch() -> String {
    std::env::consts::ARCH.to_string()
}

fn pcie_gen_from_gts(speed_str: &str) -> u32 {
    let token = speed_str.split_whitespace().next().unwrap_or("");
    let gts: f64 = token.parse().unwrap_or(0.0);
    match gts.round() as u32 {
        2 | 3 => 1,
        5 => 2,
        8 => 3,
        16 => 4,
        32 => 5,
        64 => 6,
        _ => 4,
    }
}

fn parse_meminfo_kb(contents: &str, key: &str) -> Option<usize> {
    contents.lines().find_map(|line| {
        let rest = line.strip_prefix(key)?;
        let val = rest.split_whitespace().next()?;
        val.parse::<usize>().ok()
    })
}

impl MachineInfo {
    /// Probes `/proc/meminfo`, `/dev/tenstorrent/*`, sysfs PCIe metadata, and CPU architecture.
    pub fn probe() -> Result<Self> {
        Self::probe_at(Path::new("/"))
    }

    /// Probes hardware state rooted at `root` (useful for testing against mock sysfs/procfs).
    pub fn probe_at(root: &Path) -> Result<Self> {
        let meminfo_path = root.join("proc/meminfo");
        let (ram_gib, total_ram_gib) = match fs::read_to_string(&meminfo_path) {
            Ok(text) => {
                let avail_kb = parse_meminfo_kb(&text, "MemAvailable:").unwrap_or(0);
                let total_kb = parse_meminfo_kb(&text, "MemTotal:").unwrap_or(0);
                (avail_kb >> 20, total_kb >> 20)
            }
            Err(_) => (0, 0),
        };

        let dev_dir = root.join("dev/tenstorrent");
        let mut card_ids = Vec::new();
        if let Ok(entries) = fs::read_dir(&dev_dir) {
            for entry in entries.flatten() {
                if let Some(name) = entry.file_name().to_str() {
                    if !name.is_empty() && name.chars().all(|c| c.is_ascii_digit()) {
                        if let Ok(id) = name.parse::<usize>() {
                            card_ids.push(id);
                        }
                    }
                }
            }
        }
        card_ids.sort_unstable();

        let mut pcie = Vec::with_capacity(card_ids.len());
        let mut card_types = Vec::with_capacity(card_ids.len());
        for &id in &card_ids {
            let sys_base = root.join(format!("sys/class/tenstorrent/tenstorrent!{id}"));
            let speed =
                fs::read_to_string(sys_base.join("device/current_link_speed")).unwrap_or_default();
            let width_str =
                fs::read_to_string(sys_base.join("device/current_link_width")).unwrap_or_default();
            let card_type = fs::read_to_string(sys_base.join("tt_card_type"))
                .unwrap_or_default()
                .trim()
                .to_string();

            let generation = pcie_gen_from_gts(speed.trim());
            let width: u32 = width_str.trim().parse().unwrap_or(16);
            pcie.push([generation, width]);
            card_types.push(card_type);
        }

        let gddr_gib = if card_types.iter().any(|t| t.starts_with("p100")) {
            28
        } else {
            32
        };

        Ok(Self {
            hosts: vec!["localhost".to_string()],
            cards: card_ids.len(),
            pcie,
            gddr_gib,
            ram_gib,
            total_ram_gib,
            arch: std::env::consts::ARCH.to_string(),
            card_ids,
            card_types,
            runtime: None,
            weights: None,
            releases: BTreeMap::new(),
        })
    }

    /// Loads a `machine.json` profile from disk.
    pub fn load_json(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)?;
        let mut info: Self = serde_json::from_str(&text)?;
        if info.hosts.is_empty() {
            info.hosts.push("localhost".to_string());
        }
        if info.arch.is_empty() {
            info.arch = default_arch();
        }
        Ok(info)
    }

    /// Saves this `MachineInfo` as formatted JSON.
    pub fn save_json(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(self)?;
        fs::write(path, format!("{json}\n"))?;
        Ok(())
    }
}

/// Fit assessment for one `(model, level, card_count)` combination on a machine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LevelFit {
    pub level: PrecisionLevel,
    pub cards: usize,
    pub fits: bool,
    pub missing_gb: f64,
    pub cards_gb: f64,
    pub kl: f64,
    pub top1: f64,
    pub recommended: bool,
}

/// Evaluates all precision levels of `model` against `machine` and marks the recommended fit.
pub fn levels_for_machine(
    model: &ModelSpec,
    machine: &MachineInfo,
    cards_override: Option<usize>,
) -> Result<Vec<LevelFit>> {
    let hosts = machine.hosts.len().max(1);
    let per_host = machine.cards;
    if per_host == 0 {
        return Err(CoreError::ModelError(
            "machine has 0 Tenstorrent cards".into(),
        ));
    }

    let valid_counts: Vec<usize> = [4usize, 2, 1]
        .into_iter()
        .filter(|&n| n % hosts == 0 && (n / hosts) <= per_host)
        .collect();

    let chosen_cards = match cards_override {
        Some(n) => {
            if !valid_counts.contains(&n) {
                return Err(CoreError::ModelError(format!(
                    "cannot run on {n} card(s) with {hosts} host(s) x {per_host} cards"
                )));
            }
            n
        }
        None => *valid_counts
            .first()
            .ok_or_else(|| CoreError::ModelError("no supported card layout fits".into()))?,
    };

    let card_budget_gb =
        (chosen_cards as f64) * ((machine.gddr_gib as f64) * GIB_TO_GB - CARD_RESERVE_GB).max(0.0);
    let ram_budget_gb =
        (hosts as f64) * ((machine.ram_gib as f64) - HOST_RAM_RESERVE_GIB).max(0.0) * GIB_TO_GB;

    let mut fits: Vec<LevelFit> = model
        .levels
        .iter()
        .map(|prof| {
            let experts_spill_gb = (prof.experts_gb - ram_budget_gb).max(0.0);
            let missing_gb = (prof.cards_gb + experts_spill_gb - card_budget_gb).max(0.0);
            LevelFit {
                level: prof.level,
                cards: chosen_cards,
                fits: missing_gb == 0.0,
                missing_gb,
                cards_gb: prof.cards_gb + experts_spill_gb,
                kl: prof.kl,
                top1: prof.top1,
                recommended: false,
            }
        })
        .collect();

    if let Some((best_idx, _)) = fits
        .iter()
        .enumerate()
        .filter(|(_, f)| f.fits)
        .min_by(|(_, a), (_, b)| a.kl.total_cmp(&b.kl))
    {
        fits[best_idx].recommended = true;
    }

    Ok(fits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn catalog_contains_five_models_with_valid_vocabs() {
        assert_eq!(MODELS.len(), 5);
        for m in MODELS {
            assert_eq!(m.vocab_size % 64, 0);
            assert!(m.vocab_size <= 1 << 18);
            assert!(!m.levels.is_empty());
        }
        let (ds, prof) = parse_model_spec("deepseek-v4.1-flash:compact").unwrap();
        assert_eq!(ds.vocab_size, 129_280);
        assert_eq!(prof.level, PrecisionLevel::Compact);
        assert!(find_model("deepseek-v4.1-flash-1214").is_some());
    }

    #[test]
    fn sampling_defaults_match_model_formats() {
        for (id, top_p, top_k, min_p) in [
            ("deepseek-v4.1-flash", 1.0, 0, 0.0),
            ("muse-glimmer-1.5", 0.95, 64, 0.0),
            ("qwen4-35b-a3b", 0.95, 20, 0.0),
            ("mistral-5-nano", 1.0, 0, 0.005),
            ("mistral-5-flash", 1.0, 0, 0.005),
        ] {
            let spec = find_model(id).unwrap();
            assert_eq!(spec.default_temperature, 1.0, "{id}");
            assert_eq!(spec.default_top_p, top_p, "{id}");
            assert_eq!(spec.default_top_k, top_k, "{id}");
            assert_eq!(spec.default_min_p, min_p, "{id}");
        }
    }

    #[test]
    fn probe_and_levels_for_mock_machine() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("rapidtt-probe-test-{nanos}"));
        fs::create_dir_all(root.join("proc")).unwrap();
        fs::create_dir_all(root.join("dev/tenstorrent")).unwrap();
        fs::create_dir_all(root.join("sys/class/tenstorrent/tenstorrent!0/device")).unwrap();
        fs::create_dir_all(root.join("sys/class/tenstorrent/tenstorrent!1/device")).unwrap();

        fs::write(
            root.join("proc/meminfo"),
            "MemTotal:       134217728 kB\nMemAvailable:   127926272 kB\n",
        )
        .unwrap();
        fs::write(root.join("dev/tenstorrent/0"), b"").unwrap();
        fs::write(root.join("dev/tenstorrent/1"), b"").unwrap();
        fs::write(
            root.join("sys/class/tenstorrent/tenstorrent!0/device/current_link_speed"),
            "32.0 GT/s PCIe\n",
        )
        .unwrap();
        fs::write(
            root.join("sys/class/tenstorrent/tenstorrent!0/device/current_link_width"),
            "16\n",
        )
        .unwrap();
        fs::write(
            root.join("sys/class/tenstorrent/tenstorrent!0/tt_card_type"),
            "p150a\n",
        )
        .unwrap();
        fs::write(
            root.join("sys/class/tenstorrent/tenstorrent!1/device/current_link_speed"),
            "16.0 GT/s PCIe\n",
        )
        .unwrap();
        fs::write(
            root.join("sys/class/tenstorrent/tenstorrent!1/device/current_link_width"),
            "8\n",
        )
        .unwrap();
        fs::write(
            root.join("sys/class/tenstorrent/tenstorrent!1/tt_card_type"),
            "p150a\n",
        )
        .unwrap();

        let info = MachineInfo::probe_at(&root).unwrap();
        assert_eq!(info.cards, 2);
        assert_eq!(info.gddr_gib, 32);
        assert_eq!(info.ram_gib, 122);
        assert_eq!(info.pcie, vec![[5, 16], [4, 8]]);

        let json_path = root.join("machine.json");
        info.save_json(&json_path).unwrap();
        let reloaded = MachineInfo::load_json(&json_path).unwrap();
        assert_eq!(reloaded, info);

        let nano = find_model("mistral-5-nano").unwrap();
        let fits = levels_for_machine(nano, &info, None).unwrap();
        assert!(fits.iter().all(|f| f.fits));
        assert!(fits
            .iter()
            .any(|f| f.level == PrecisionLevel::Standard && f.recommended));

        let _ = fs::remove_dir_all(&root);
    }
}
