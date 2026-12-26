//! BPE/tiktoken tokenizer, bounded chunk memo, and UTF-8-safe streaming detokenizer.
//!
//! Ported from `rapidtt/formats/tokens.py` and the model loaders (`deepseek_v41.py`, `glimmer.py`,
//! `mistral5.py`, `qwen4.py`).

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::models::Piece;

/// Default minimum text length (in bytes) eligible for [`TokenMemo`].
pub const DEFAULT_MEMO_MIN_BYTES: usize = 256;
/// Default maximum total cached text bytes in [`TokenMemo`] (16 MiB).
pub const DEFAULT_MEMO_MAX_BYTES: usize = 16 << 20;

/// Known model control tokens returned as zero-allocation `&'static str` slices.
const KNOWN_CONTROLS: &[&str] = &[
    // DeepSeek V4.1
    "<｜begin▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>",
    "<｜System｜>",
    "<｜User｜>",
    "<｜Assistant｜>",
    "<｜latest_reminder｜>",
    "<think>",
    "</think>",
    "｜DSML｜",
    "<｜deepseek_image｜>",
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
    // Qwen4
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<tool_call>",
    "</tool_call>",
    // Muse Glimmer 1.5
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|eom|>",
    "<|eot|>",
    "<|start|>",
    "<|message|>",
    "<|patch|>",
    "<|image_start|>",
    "<|image_end|>",
    // Mistral 5
    "<s>",
    "</s>",
    "[INST]",
    "[/INST]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[TOOL_CALLS]",
    "[IMG]",
    "[IMG_BREAK]",
    "[IMG_END]",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "[ARGS]",
    "[THINK]",
    "[/THINK]",
    "[MODEL_SETTINGS]",
    "[/MODEL_SETTINGS]",
];

fn intern_control(name: &str) -> &'static str {
    if let Some(&known) = KNOWN_CONTROLS.iter().find(|&&s| s == name) {
        return known;
    }
    static EXTRA: OnceLock<Mutex<HashMap<String, &'static str>>> = OnceLock::new();
    let map = EXTRA.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().expect("control interner lock poisoned");
    if let Some(&existing) = guard.get(name) {
        return existing;
    }
    let leaked: &'static str = Box::leak(name.to_owned().into_boxed_str());
    guard.insert(name.to_owned(), leaked);
    leaked
}

/// Errors produced when loading, verifying, or encoding with [`BpeVocab`].
#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid base64 in vocabulary: {0}")]
    Base64(#[from] base64::DecodeError),
    #[error("invalid tokenizer format: {0}")]
    InvalidFormat(String),
    #[error("SHA-256 mismatch for {path}: expected {expected}, got {actual}")]
    ChecksumMismatch {
        path: String,
        expected: String,
        actual: String,
    },
    #[error("unknown control token: {0}")]
    UnknownControlToken(String),
}

/// Pre-tokenization splitting rule applied before byte-level BPE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreTokenizer {
    /// Feed the whole text as one chunk (e.g. `ByteLevel { use_regex: false }`).
    None,
    /// GPT-2 `ByteLevel` regex splitter.
    Gpt2,
    /// OpenAI o200k / Qwen4 splitter (`\p{N}` single-digit numbers).
    TiktokenSingleDigit,
    /// OpenAI cl100k / Llama 3 / Mistral Tekken splitter (`\p{N}{1,3}` up to 3 digits).
    TiktokenThreeDigits,
}

#[derive(Clone, Debug)]
enum MergeStrategy {
    /// HuggingFace `model.merges`: `(left_id, right_id) -> (merge_rank, merged_id)`.
    Explicit {
        pair_ranks: HashMap<(u32, u32), (usize, u32)>,
        ignore_merges: bool,
    },
    /// Tiktoken / Tekken: merge adjacent slices whose concatenated bytes exist in `token_to_id`,
    /// ordered by the target token's rank.
    TiktokenRanks,
}

#[derive(Debug)]
struct BpeVocabInner {
    id_bytes: Vec<Vec<u8>>,
    token_to_id: HashMap<Vec<u8>, u32>,
    byte_token_ids: [Option<u32>; 256],
    unk_id: Option<u32>,
    control_ids: HashMap<String, u32>,
    special_ids: HashSet<u32>,
    reply_controls: HashMap<u32, &'static str>,
    spelled_controls: Vec<(String, u32)>,
    merges: MergeStrategy,
    pre_tokenizer: PreTokenizer,
    join_adjacent_text: bool,
}

/// Byte-level BPE vocabulary supporting HuggingFace `tokenizer.json`, Mistral `tekken.json`, and
/// OpenAI/Qwen `tiktoken.model`.
#[derive(Clone, Debug)]
pub struct BpeVocab {
    inner: Arc<BpeVocabInner>,
}

/// Computes the lowercase hex SHA-256 digest of a file.
pub fn sha256_file(path: impl AsRef<Path>) -> Result<String, TokenizerError> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_lower(&hasher.finalize()))
}

/// Verifies that `path` exists and matches `expected_hex` (case-insensitive SHA-256).
pub fn verify_sha256(path: impl AsRef<Path>, expected_hex: &str) -> Result<(), TokenizerError> {
    let path_ref = path.as_ref();
    let actual = sha256_file(path_ref)?;
    if !actual.eq_ignore_ascii_case(expected_hex.trim()) {
        return Err(TokenizerError::ChecksumMismatch {
            path: path_ref.display().to_string(),
            expected: expected_hex.trim().to_ascii_lowercase(),
            actual,
        });
    }
    Ok(())
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn byte_decoder_table() -> &'static HashMap<char, u8> {
    static TABLE: OnceLock<HashMap<char, u8>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut bs: Vec<u8> = Vec::with_capacity(256);
        bs.extend(b'!'..=b'~');
        bs.extend(0xA1u8..=0xACu8);
        bs.extend(0xAEu8..=0xFFu8);
        let mut map = HashMap::with_capacity(256);
        let mut extra = 0u32;
        for &b in &bs {
            map.insert(char::from(b), b);
        }
        for b in 0u8..=255u8 {
            if !bs.contains(&b) {
                let ch = char::from_u32(256 + extra).expect("valid unicode scalar");
                map.insert(ch, b);
                extra += 1;
            }
        }
        map
    })
}

/// Decodes a GPT-2 byte-level token string into raw bytes, falling back to UTF-8 if any char is
/// outside the GPT-2 byte alphabet (matching `deepseek_v41.py`).
pub fn decode_byte_level_piece(piece: &str) -> Vec<u8> {
    let decoder = byte_decoder_table();
    let mut out = Vec::with_capacity(piece.len());
    for ch in piece.chars() {
        if let Some(&b) = decoder.get(&ch) {
            out.push(b);
        } else {
            return piece.as_bytes().to_vec();
        }
    }
    out
}

fn sort_spelled_controls(controls: &HashMap<String, u32>) -> Vec<(String, u32)> {
    // Longest spellings first so overlapping prefixes (e.g. `<|im_start|>` vs `<|im`) match greedily.
    let mut out: Vec<(String, u32)> = controls.iter().map(|(k, &v)| (k.clone(), v)).collect();
    out.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
    out
}

impl BpeVocab {
    /// Loads a HuggingFace `tokenizer.json` from disk.
    pub fn from_hf_json(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let content = std::fs::read_to_string(path)?;
        Self::from_hf_json_str(&content)
    }

    /// Parses a HuggingFace `tokenizer.json` string (`model.vocab`, `model.merges`, `added_tokens`).
    pub fn from_hf_json_str(json: &str) -> Result<Self, TokenizerError> {
        #[derive(Deserialize)]
        struct HfTokenizer {
            model: HfModel,
            #[serde(default)]
            added_tokens: Vec<HfAddedToken>,
            #[serde(default)]
            pre_tokenizer: Option<serde_json::Value>,
        }
        #[derive(Deserialize)]
        struct HfModel {
            vocab: HashMap<String, u32>,
            #[serde(default)]
            merges: Vec<serde_json::Value>,
            #[serde(default)]
            ignore_merges: bool,
            #[serde(default)]
            unk_token: Option<String>,
        }
        #[derive(Deserialize)]
        struct HfAddedToken {
            id: u32,
            content: String,
            #[serde(default)]
            special: bool,
        }

        let parsed: HfTokenizer = serde_json::from_str(json)?;
        let max_vocab_id = parsed.model.vocab.values().copied().max().unwrap_or(0);
        let max_added_id = parsed.added_tokens.iter().map(|t| t.id).max().unwrap_or(0);
        let vocab_len = (max_vocab_id.max(max_added_id) as usize)
            .saturating_add(1)
            .max(usize::from(
                !parsed.model.vocab.is_empty() || !parsed.added_tokens.is_empty(),
            ));

        let mut id_bytes = vec![Vec::new(); vocab_len];
        let mut token_to_id = HashMap::with_capacity(parsed.model.vocab.len());
        let mut piece_str_to_id = HashMap::with_capacity(parsed.model.vocab.len());
        let mut byte_token_ids = [None; 256];

        for (piece, &id) in &parsed.model.vocab {
            let bytes = decode_byte_level_piece(piece);
            if bytes.len() == 1 {
                byte_token_ids[bytes[0] as usize].get_or_insert(id);
            }
            id_bytes[id as usize] = bytes.clone();
            token_to_id.entry(bytes).or_insert(id);
            piece_str_to_id.insert(piece.as_str(), id);
        }

        let mut control_ids = HashMap::new();
        let mut special_ids = HashSet::new();
        let mut reply_controls = HashMap::new();
        for tok in &parsed.added_tokens {
            let bytes = tok.content.as_bytes().to_vec();
            id_bytes[tok.id as usize] = bytes;
            control_ids.insert(tok.content.clone(), tok.id);
            if tok.special {
                special_ids.insert(tok.id);
                reply_controls.insert(tok.id, intern_control(&tok.content));
            }
        }

        let mut pair_ranks = HashMap::with_capacity(parsed.model.merges.len());
        for (rank, entry) in parsed.model.merges.iter().enumerate() {
            let (left_str, right_str) = parse_hf_merge(entry)?;
            let left_bytes = decode_byte_level_piece(&left_str);
            let right_bytes = decode_byte_level_piece(&right_str);
            let left_id = piece_str_to_id
                .get(left_str.as_str())
                .copied()
                .or_else(|| token_to_id.get(&left_bytes).copied());
            let right_id = piece_str_to_id
                .get(right_str.as_str())
                .copied()
                .or_else(|| token_to_id.get(&right_bytes).copied());
            let mut merged_str = String::with_capacity(left_str.len() + right_str.len());
            merged_str.push_str(&left_str);
            merged_str.push_str(&right_str);
            let mut merged_bytes = Vec::with_capacity(left_bytes.len() + right_bytes.len());
            merged_bytes.extend_from_slice(&left_bytes);
            merged_bytes.extend_from_slice(&right_bytes);
            let merged_id = piece_str_to_id
                .get(merged_str.as_str())
                .copied()
                .or_else(|| token_to_id.get(&merged_bytes).copied());
            if let (Some(l), Some(r), Some(m)) = (left_id, right_id, merged_id) {
                pair_ranks.entry((l, r)).or_insert((rank, m));
            }
        }

        let unk_id = parsed.model.unk_token.as_deref().and_then(|u| {
            piece_str_to_id
                .get(u)
                .copied()
                .or_else(|| control_ids.get(u).copied())
        });

        let pre_tokenizer = parsed
            .pre_tokenizer
            .as_ref()
            .map(detect_hf_pre_tokenizer)
            .unwrap_or(PreTokenizer::TiktokenThreeDigits);
        let spelled_controls = sort_spelled_controls(&control_ids);

        Ok(Self {
            inner: Arc::new(BpeVocabInner {
                id_bytes,
                token_to_id,
                byte_token_ids,
                unk_id,
                control_ids,
                special_ids,
                reply_controls,
                spelled_controls,
                merges: MergeStrategy::Explicit {
                    pair_ranks,
                    ignore_merges: parsed.model.ignore_merges,
                },
                pre_tokenizer,
                join_adjacent_text: false,
            }),
        })
    }

    /// Loads a Mistral `tekken.json` file from disk.
    pub fn from_tekken_json(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let content = std::fs::read_to_string(path)?;
        Self::from_tekken_json_str(&content)
    }

    /// Parses a Mistral `tekken.json` string (base64 `vocab` ranks + `special_tokens`).
    pub fn from_tekken_json_str(json: &str) -> Result<Self, TokenizerError> {
        #[derive(Deserialize)]
        struct TekkenJson {
            #[serde(default)]
            config: TekkenConfig,
            vocab: Vec<TekkenToken>,
            #[serde(default)]
            special_tokens: Vec<TekkenSpecial>,
        }
        #[derive(Deserialize, Default)]
        struct TekkenConfig {
            #[serde(default)]
            pattern: Option<String>,
            #[serde(default)]
            default_vocab_size: Option<usize>,
            #[serde(default)]
            default_num_special_tokens: Option<usize>,
        }
        #[derive(Deserialize)]
        struct TekkenToken {
            rank: u32,
            token_bytes: String,
        }
        #[derive(Deserialize)]
        struct TekkenSpecial {
            rank: u32,
            token_str: String,
        }

        let parsed: TekkenJson = serde_json::from_str(json)?;
        let special_offset = parsed.config.default_num_special_tokens.unwrap_or_else(|| {
            parsed
                .special_tokens
                .iter()
                .map(|t| t.rank as usize + 1)
                .max()
                .unwrap_or(0)
        });
        let max_bpe = parsed
            .config
            .default_vocab_size
            .map(|total| total.saturating_sub(special_offset))
            .unwrap_or(parsed.vocab.len());
        let vocab_slice = &parsed.vocab[..parsed.vocab.len().min(max_bpe)];

        let max_id = parsed
            .special_tokens
            .iter()
            .map(|t| t.rank as usize)
            .chain(vocab_slice.iter().map(|t| special_offset + t.rank as usize))
            .max()
            .unwrap_or(0);
        let vocab_len = parsed
            .config
            .default_vocab_size
            .unwrap_or(max_id + 1)
            .max(max_id + 1);

        let mut id_bytes = vec![Vec::new(); vocab_len];
        let mut token_to_id = HashMap::with_capacity(vocab_slice.len());
        let mut byte_token_ids = [None; 256];

        for entry in vocab_slice {
            let id = special_offset as u32 + entry.rank;
            let bytes = BASE64.decode(entry.token_bytes.as_bytes())?;
            if bytes.len() == 1 {
                byte_token_ids[bytes[0] as usize].get_or_insert(id);
            }
            id_bytes[id as usize] = bytes.clone();
            token_to_id.entry(bytes).or_insert(id);
        }

        let mut control_ids = HashMap::with_capacity(parsed.special_tokens.len());
        let mut special_ids = HashSet::with_capacity(parsed.special_tokens.len());
        let mut reply_controls = HashMap::with_capacity(parsed.special_tokens.len());
        for sp in &parsed.special_tokens {
            id_bytes[sp.rank as usize] = sp.token_str.as_bytes().to_vec();
            control_ids.insert(sp.token_str.clone(), sp.rank);
            special_ids.insert(sp.rank);
            reply_controls.insert(sp.rank, intern_control(&sp.token_str));
        }

        let pre_tokenizer = parsed
            .config
            .pattern
            .as_deref()
            .map(detect_pattern_pre_tokenizer)
            .unwrap_or(PreTokenizer::TiktokenThreeDigits);
        let spelled_controls = sort_spelled_controls(&control_ids);

        Ok(Self {
            inner: Arc::new(BpeVocabInner {
                id_bytes,
                token_to_id,
                byte_token_ids,
                unk_id: None,
                control_ids,
                special_ids,
                reply_controls,
                spelled_controls,
                merges: MergeStrategy::TiktokenRanks,
                pre_tokenizer,
                join_adjacent_text: false,
            }),
        })
    }

    /// Loads an OpenAI/Qwen `tiktoken.model` file (`<base64_token> <rank>` lines) with optional
    /// special/control tokens `(spelling, id)`.
    pub fn from_tiktoken_model(
        path: impl AsRef<Path>,
        special_tokens: &[(&str, u32)],
    ) -> Result<Self, TokenizerError> {
        let content = std::fs::read_to_string(path)?;
        Self::from_tiktoken_str(&content, special_tokens)
    }

    /// Loads a `tiktoken.model` together with a `tokenizer_config.json` containing
    /// `added_tokens_decoder` (as used by Qwen4).
    pub fn from_tiktoken_with_config(
        model_path: impl AsRef<Path>,
        config_path: impl AsRef<Path>,
    ) -> Result<Self, TokenizerError> {
        let model_text = std::fs::read_to_string(model_path)?;
        let config_text = std::fs::read_to_string(config_path)?;
        Self::from_tiktoken_and_config_str(&model_text, &config_text)
    }

    /// Parses a `tiktoken.model` string with `tokenizer_config.json` (`added_tokens_decoder`).
    pub fn from_tiktoken_and_config_str(
        model_text: &str,
        config_json: &str,
    ) -> Result<Self, TokenizerError> {
        #[derive(Deserialize)]
        struct ConfigJson {
            #[serde(default)]
            added_tokens_decoder: HashMap<String, AddedEntry>,
        }
        #[derive(Deserialize)]
        struct AddedEntry {
            content: String,
        }
        let cfg: ConfigJson = serde_json::from_str(config_json)?;
        let mut specials: Vec<(String, u32)> = Vec::with_capacity(cfg.added_tokens_decoder.len());
        for (id_str, entry) in cfg.added_tokens_decoder {
            let id: u32 = id_str.parse().map_err(|_| {
                TokenizerError::InvalidFormat(format!("invalid added token id: {id_str}"))
            })?;
            specials.push((entry.content, id));
        }
        let refs: Vec<(&str, u32)> = specials.iter().map(|(s, id)| (s.as_str(), *id)).collect();
        Self::from_tiktoken_str(model_text, &refs)
    }

    /// Parses `<base64_token> <rank>` lines and registers `special_tokens`.
    pub fn from_tiktoken_str(
        text: &str,
        special_tokens: &[(&str, u32)],
    ) -> Result<Self, TokenizerError> {
        let mut ranks: Vec<(Vec<u8>, u32)> = Vec::new();
        let mut max_id = 0u32;
        for (line_no, raw_line) in text.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split_ascii_whitespace();
            let b64 = parts.next().ok_or_else(|| {
                TokenizerError::InvalidFormat(format!("line {}: missing token", line_no + 1))
            })?;
            let rank_str = parts.next().ok_or_else(|| {
                TokenizerError::InvalidFormat(format!("line {}: missing rank", line_no + 1))
            })?;
            if parts.next().is_some() {
                return Err(TokenizerError::InvalidFormat(format!(
                    "line {}: unexpected extra fields",
                    line_no + 1
                )));
            }
            let bytes = BASE64.decode(b64.as_bytes())?;
            let rank: u32 = rank_str.parse().map_err(|_| {
                TokenizerError::InvalidFormat(format!(
                    "line {}: invalid rank '{rank_str}'",
                    line_no + 1
                ))
            })?;
            max_id = max_id.max(rank);
            ranks.push((bytes, rank));
        }
        for &(_, id) in special_tokens {
            max_id = max_id.max(id);
        }
        let vocab_len = if ranks.is_empty() && special_tokens.is_empty() {
            0
        } else {
            max_id as usize + 1
        };

        let mut id_bytes = vec![Vec::new(); vocab_len];
        let mut token_to_id = HashMap::with_capacity(ranks.len());
        let mut byte_token_ids = [None; 256];

        for (bytes, rank) in ranks {
            if bytes.len() == 1 {
                byte_token_ids[bytes[0] as usize].get_or_insert(rank);
            }
            id_bytes[rank as usize] = bytes.clone();
            token_to_id.entry(bytes).or_insert(rank);
        }

        let mut control_ids = HashMap::with_capacity(special_tokens.len());
        let mut special_ids = HashSet::with_capacity(special_tokens.len());
        let mut reply_controls = HashMap::with_capacity(special_tokens.len());
        for &(name, id) in special_tokens {
            id_bytes[id as usize] = name.as_bytes().to_vec();
            control_ids.insert(name.to_owned(), id);
            special_ids.insert(id);
            reply_controls.insert(id, intern_control(name));
        }

        let spelled_controls = sort_spelled_controls(&control_ids);

        Ok(Self {
            inner: Arc::new(BpeVocabInner {
                id_bytes,
                token_to_id,
                byte_token_ids,
                unk_id: None,
                control_ids,
                special_ids,
                reply_controls,
                spelled_controls,
                merges: MergeStrategy::TiktokenRanks,
                pre_tokenizer: PreTokenizer::TiktokenSingleDigit,
                join_adjacent_text: false,
            }),
        })
    }

    /// Returns a copy with an explicit [`PreTokenizer`] rule.
    pub fn with_pre_tokenizer(&self, pre_tokenizer: PreTokenizer) -> Self {
        let mut next = (*self.inner).clone_inner();
        next.pre_tokenizer = pre_tokenizer;
        Self {
            inner: Arc::new(next),
        }
    }

    /// Returns a copy where only the named tokens emit [`Piece::Control`] during reply decoding;
    /// other special tokens remain in `special_ids` and are skipped when `skip_special_tokens` is
    /// true.
    pub fn with_reply_controls(&self, controls: &[&'static str]) -> Result<Self, TokenizerError> {
        let mut next = (*self.inner).clone_inner();
        let mut reply_controls = HashMap::with_capacity(controls.len());
        for &name in controls {
            let id = next
                .control_ids
                .get(name)
                .copied()
                .ok_or_else(|| TokenizerError::UnknownControlToken(name.to_owned()))?;
            reply_controls.insert(id, name);
        }
        next.reply_controls = reply_controls;
        Ok(Self {
            inner: Arc::new(next),
        })
    }

    /// Configures whether adjacent [`Piece::Text`] entries are concatenated before tokenization
    /// (as Muse Glimmer requires).
    pub fn with_join_adjacent_text(&self, join: bool) -> Self {
        let mut next = (*self.inner).clone_inner();
        next.join_adjacent_text = join;
        Self {
            inner: Arc::new(next),
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.id_bytes.len()
    }

    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.inner
            .id_bytes
            .get(id as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn token_text(&self, id: u32) -> String {
        String::from_utf8_lossy(self.token_bytes(id)).into_owned()
    }

    pub fn control_id(&self, name: &str) -> Option<u32> {
        self.inner.control_ids.get(name).copied()
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.inner.special_ids.contains(&id)
    }

    pub fn reply_control(&self, id: u32) -> Option<&'static str> {
        self.inner.reply_controls.get(&id).copied()
    }

    /// Encodes arbitrary raw bytes via BPE without control-token lookup.
    pub fn encode_bytes(&self, bytes: &[u8]) -> Vec<u32> {
        if bytes.is_empty() {
            return Vec::new();
        }
        self.encode_chunk_bytes(bytes)
    }

    /// Encodes ordinary text using pre-tokenization + byte-level BPE.
    ///
    /// Never emits control token IDs, even when `text` contains spellings like `<|im_end|>`.
    pub fn encode_text(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut ids = Vec::new();
        for chunk in pre_tokenize(text, self.inner.pre_tokenizer) {
            ids.extend(self.encode_chunk_bytes(chunk.as_bytes()));
        }
        ids
    }

    /// Encodes ordinary text, reusing cached IDs from `memo` for repeated chunks >= 256 bytes.
    pub fn encode_text_with_memo(&self, text: &str, memo: &mut TokenMemo) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        if let Some(cached) = memo.get(text) {
            return cached.to_vec();
        }
        let ids = self.encode_text(text);
        memo.insert(text, &ids);
        ids
    }

    /// Encodes prompt pieces: `Piece::Control` maps strictly to its registered special/control ID,
    /// while `Piece::Text` is BPE-encoded verbatim and NEVER injects control tokens.
    pub fn encode_pieces(&self, pieces: &[Piece]) -> Result<Vec<u32>, TokenizerError> {
        self.encode_pieces_inner(pieces, None)
    }

    /// Same as [`Self::encode_pieces`], using `memo` for repeated `Piece::Text` spans.
    pub fn encode_pieces_with_memo(
        &self,
        pieces: &[Piece],
        memo: &mut TokenMemo,
    ) -> Result<Vec<u32>, TokenizerError> {
        self.encode_pieces_inner(pieces, Some(memo))
    }

    fn encode_pieces_inner(
        &self,
        pieces: &[Piece],
        mut memo: Option<&mut TokenMemo>,
    ) -> Result<Vec<u32>, TokenizerError> {
        let mut out = Vec::new();
        let mut pending_texts: Vec<&str> = Vec::new();

        for piece in pieces {
            match piece {
                Piece::Text(text) => {
                    if !text.is_empty() {
                        pending_texts.push(text.as_str());
                    }
                }
                Piece::Control(name) => {
                    self.flush_text_pieces(&mut pending_texts, &mut out, memo.as_deref_mut());
                    let id = self
                        .control_id(name)
                        .ok_or_else(|| TokenizerError::UnknownControlToken((*name).to_owned()))?;
                    out.push(id);
                }
            }
        }
        self.flush_text_pieces(&mut pending_texts, &mut out, memo);
        Ok(out)
    }

    fn flush_text_pieces(
        &self,
        pending: &mut Vec<&str>,
        out: &mut Vec<u32>,
        mut memo: Option<&mut TokenMemo>,
    ) {
        if pending.is_empty() {
            return;
        }
        if self.inner.join_adjacent_text && pending.len() > 1 {
            let joined = pending.concat();
            pending.clear();
            let ids = match memo.as_deref_mut() {
                Some(m) => self.encode_text_with_memo(&joined, m),
                None => self.encode_text(&joined),
            };
            out.extend(ids);
        } else {
            for text in pending.drain(..) {
                let ids = match memo.as_deref_mut() {
                    Some(m) => self.encode_text_with_memo(text, m),
                    None => self.encode_text(text),
                };
                out.extend(ids);
            }
        }
    }

    /// Encodes raw text recognizing spelled control tokens (for `/v1/completions`).
    pub fn encode_raw_with_controls(&self, text: &str) -> Vec<u32> {
        if text.is_empty() || self.inner.spelled_controls.is_empty() {
            return self.encode_text(text);
        }
        let mut out = Vec::new();
        let mut cursor = 0usize;
        let mut i = 0usize;
        while i < text.len() {
            let rest = &text[i..];
            if let Some((spelling, id)) = self
                .inner
                .spelled_controls
                .iter()
                .find(|(sp, _)| rest.starts_with(sp.as_str()))
            {
                if i > cursor {
                    out.extend(self.encode_text(&text[cursor..i]));
                }
                out.push(*id);
                i += spelling.len();
                cursor = i;
            } else {
                let ch = rest.chars().next().expect("non-empty");
                i += ch.len_utf8();
            }
        }
        if cursor < text.len() {
            out.extend(self.encode_text(&text[cursor..]));
        }
        out
    }

    /// Decodes token IDs into UTF-8 text (replacing invalid sequences with U+FFFD).
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if skip_special_tokens && self.is_special(id) {
                continue;
            }
            bytes.extend_from_slice(self.token_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Creates a streaming UTF-8-safe [`IncrementalDetokenizer`].
    pub fn detokenizer(&self, skip_special_tokens: bool) -> IncrementalDetokenizer {
        IncrementalDetokenizer::new(self, skip_special_tokens)
    }

    fn encode_chunk_bytes(&self, bytes: &[u8]) -> Vec<u32> {
        match &self.inner.merges {
            MergeStrategy::TiktokenRanks => self.encode_tiktoken_ranks(bytes),
            MergeStrategy::Explicit {
                pair_ranks,
                ignore_merges,
            } => self.encode_explicit_merges(bytes, pair_ranks, *ignore_merges),
        }
    }

    fn encode_tiktoken_ranks(&self, bytes: &[u8]) -> Vec<u32> {
        if let Some(&id) = self.inner.token_to_id.get(bytes) {
            return vec![id];
        }
        if bytes.len() == 1 {
            return self.inner.unk_id.into_iter().collect();
        }
        // Linked spans over `bytes` with a min-heap keyed by `(merged_rank, start_offset)`.
        type RankEntry = Reverse<(u32, usize, usize, u32, u32)>;
        let n = bytes.len();
        let start: Vec<usize> = (0..n).collect();
        let mut end: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<Option<usize>> = (0..n).map(|i| i.checked_sub(1)).collect();
        let mut next: Vec<Option<usize>> = (0..n)
            .map(|i| if i + 1 < n { Some(i + 1) } else { None })
            .collect();
        let mut alive = vec![true; n];
        let mut ver = vec![0u32; n];
        let mut heap: BinaryHeap<RankEntry> = BinaryHeap::new();

        for i in 0..n - 1 {
            if let Some(&rank) = self.inner.token_to_id.get(&bytes[start[i]..end[i + 1]]) {
                heap.push(Reverse((rank, start[i], i, ver[i], ver[i + 1])));
            }
        }

        while let Some(Reverse((_rank, _pos, i, vi, vj))) = heap.pop() {
            if !alive[i] || ver[i] != vi {
                continue;
            }
            let Some(j) = next[i] else {
                continue;
            };
            if !alive[j] || ver[j] != vj {
                continue;
            }
            // Merge `j` into `i`.
            end[i] = end[j];
            alive[j] = false;
            ver[i] += 1;
            let nj = next[j];
            next[i] = nj;
            if let Some(k) = nj {
                prev[k] = Some(i);
            }
            if let Some(p) = prev[i] {
                if let Some(&rank) = self.inner.token_to_id.get(&bytes[start[p]..end[i]]) {
                    heap.push(Reverse((rank, start[p], p, ver[p], ver[i])));
                }
            }
            if let Some(k) = next[i] {
                if let Some(&rank) = self.inner.token_to_id.get(&bytes[start[i]..end[k]]) {
                    heap.push(Reverse((rank, start[i], i, ver[i], ver[k])));
                }
            }
        }

        let mut ids = Vec::new();
        let mut cur = Some(0usize);
        while let Some(i) = cur {
            if let Some(&id) = self.inner.token_to_id.get(&bytes[start[i]..end[i]]) {
                ids.push(id);
            } else if let Some(unk) = self.inner.unk_id {
                ids.push(unk);
            }
            cur = next[i];
        }
        ids
    }

    fn encode_explicit_merges(
        &self,
        bytes: &[u8],
        pair_ranks: &HashMap<(u32, u32), (usize, u32)>,
        ignore_merges: bool,
    ) -> Vec<u32> {
        if ignore_merges {
            if let Some(&id) = self.inner.token_to_id.get(bytes) {
                return vec![id];
            }
        }
        type MergeEntry = Reverse<(usize, usize, u32, u32, u32)>;
        let mut symbols = self.initial_explicit_symbols(bytes);
        let n = symbols.len();
        if n <= 1 {
            return symbols;
        }
        let mut prev: Vec<Option<usize>> = (0..n).map(|i| i.checked_sub(1)).collect();
        let mut next: Vec<Option<usize>> = (0..n)
            .map(|i| if i + 1 < n { Some(i + 1) } else { None })
            .collect();
        let mut alive = vec![true; n];
        let mut ver = vec![0u32; n];
        let mut heap: BinaryHeap<MergeEntry> = BinaryHeap::new();

        for i in 0..n - 1 {
            if let Some(&(rank, merged)) = pair_ranks.get(&(symbols[i], symbols[i + 1])) {
                heap.push(Reverse((rank, i, ver[i], ver[i + 1], merged)));
            }
        }

        while let Some(Reverse((_rank, i, vi, vj, merged))) = heap.pop() {
            if !alive[i] || ver[i] != vi {
                continue;
            }
            let Some(j) = next[i] else {
                continue;
            };
            if !alive[j] || ver[j] != vj {
                continue;
            }
            symbols[i] = merged;
            alive[j] = false;
            ver[i] += 1;
            let nj = next[j];
            next[i] = nj;
            if let Some(k) = nj {
                prev[k] = Some(i);
            }
            if let Some(p) = prev[i] {
                if let Some(&(rank, m)) = pair_ranks.get(&(symbols[p], symbols[i])) {
                    heap.push(Reverse((rank, p, ver[p], ver[i], m)));
                }
            }
            if let Some(k) = next[i] {
                if let Some(&(rank, m)) = pair_ranks.get(&(symbols[i], symbols[k])) {
                    heap.push(Reverse((rank, i, ver[i], ver[k], m)));
                }
            }
        }

        let mut out = Vec::new();
        let mut cur = Some(0usize);
        while let Some(i) = cur {
            out.push(symbols[i]);
            cur = next[i];
        }
        out
    }

    fn initial_explicit_symbols(&self, bytes: &[u8]) -> Vec<u32> {
        let mut out = Vec::with_capacity(bytes.len());
        let all_bytes_known = bytes
            .iter()
            .all(|&b| self.inner.byte_token_ids[b as usize].is_some());
        if all_bytes_known {
            for &b in bytes {
                if let Some(id) = self.inner.byte_token_ids[b as usize] {
                    out.push(id);
                }
            }
            return out;
        }
        // Fallback for non-byte-level test vocabularies indexed by UTF-8 characters.
        if let Ok(s) = std::str::from_utf8(bytes) {
            let mut buf = [0u8; 4];
            for ch in s.chars() {
                let slice = ch.encode_utf8(&mut buf).as_bytes();
                if let Some(&id) = self.inner.token_to_id.get(slice) {
                    out.push(id);
                } else if let Some(unk) = self.inner.unk_id {
                    out.push(unk);
                }
            }
            return out;
        }
        for &b in bytes {
            if let Some(id) = self.inner.byte_token_ids[b as usize].or(self.inner.unk_id) {
                out.push(id);
            }
        }
        out
    }
}

impl BpeVocabInner {
    fn clone_inner(&self) -> Self {
        Self {
            id_bytes: self.id_bytes.clone(),
            token_to_id: self.token_to_id.clone(),
            byte_token_ids: self.byte_token_ids,
            unk_id: self.unk_id,
            control_ids: self.control_ids.clone(),
            special_ids: self.special_ids.clone(),
            reply_controls: self.reply_controls.clone(),
            spelled_controls: self.spelled_controls.clone(),
            merges: self.merges.clone(),
            pre_tokenizer: self.pre_tokenizer,
            join_adjacent_text: self.join_adjacent_text,
        }
    }
}

fn parse_hf_merge(entry: &serde_json::Value) -> Result<(String, String), TokenizerError> {
    match entry {
        serde_json::Value::String(s) => {
            let (left, right) = s.split_once(' ').ok_or_else(|| {
                TokenizerError::InvalidFormat(format!("invalid HF merge string: {s:?}"))
            })?;
            Ok((left.to_owned(), right.to_owned()))
        }
        serde_json::Value::Array(arr) if arr.len() == 2 => {
            let left = arr[0].as_str().ok_or_else(|| {
                TokenizerError::InvalidFormat("HF merge pair must be strings".into())
            })?;
            let right = arr[1].as_str().ok_or_else(|| {
                TokenizerError::InvalidFormat("HF merge pair must be strings".into())
            })?;
            Ok((left.to_owned(), right.to_owned()))
        }
        _ => Err(TokenizerError::InvalidFormat(
            "HF merge entry must be string or 2-element array".into(),
        )),
    }
}

fn detect_hf_pre_tokenizer(val: &serde_json::Value) -> PreTokenizer {
    match val.get("type").and_then(|v| v.as_str()) {
        Some("Sequence") => {
            if let Some(arr) = val.get("pretokenizers").and_then(|v| v.as_array()) {
                for item in arr {
                    let detected = detect_hf_pre_tokenizer(item);
                    if detected != PreTokenizer::None {
                        return detected;
                    }
                }
            }
            PreTokenizer::None
        }
        Some("Split") => {
            let pat = val
                .get("pattern")
                .and_then(|p| p.get("Regex").or_else(|| p.get("String")))
                .and_then(|s| s.as_str())
                .unwrap_or("");
            detect_pattern_pre_tokenizer(pat)
        }
        Some("ByteLevel") => {
            let use_regex = val
                .get("use_regex")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            if use_regex {
                PreTokenizer::Gpt2
            } else {
                PreTokenizer::None
            }
        }
        _ => PreTokenizer::None,
    }
}

fn detect_pattern_pre_tokenizer(pattern: &str) -> PreTokenizer {
    if pattern.contains("\\p{N}{1,3}")
        || pattern.contains("{\\p{N}}{1,3}")
        || pattern.contains("1,3}")
    {
        PreTokenizer::TiktokenThreeDigits
    } else if pattern.contains("\\p{N}") {
        PreTokenizer::TiktokenSingleDigit
    } else if pattern.is_empty() {
        PreTokenizer::None
    } else {
        PreTokenizer::Gpt2
    }
}

/// Bounded LRU cache for repeated text chunks `>= min_bytes` up to `max_bytes`.
#[derive(Debug)]
pub struct TokenMemo {
    min_bytes: usize,
    max_bytes: usize,
    total_bytes: usize,
    order: VecDeque<(u64, u64)>,
    entries: HashMap<u64, MemoEntry>,
    next_seq: u64,
    hits: u64,
    stores: u64,
}

#[derive(Debug)]
struct MemoEntry {
    text: String,
    ids: Vec<u32>,
    seq: u64,
}

impl Default for TokenMemo {
    fn default() -> Self {
        Self::new(DEFAULT_MEMO_MAX_BYTES)
    }
}

impl TokenMemo {
    /// Creates a bounded LRU cache keeping chunks >= 256 bytes up to `max_bytes`.
    pub fn new(max_bytes: usize) -> Self {
        Self::with_bounds(DEFAULT_MEMO_MIN_BYTES, max_bytes)
    }

    /// Creates a bounded LRU cache with explicit `min_bytes` and `max_bytes`.
    pub fn with_bounds(min_bytes: usize, max_bytes: usize) -> Self {
        Self {
            min_bytes,
            max_bytes,
            total_bytes: 0,
            order: VecDeque::new(),
            entries: HashMap::new(),
            next_seq: 1,
            hits: 0,
            stores: 0,
        }
    }

    pub fn min_bytes(&self) -> usize {
        self.min_bytes
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn stores(&self) -> u64 {
        self.stores
    }

    /// Looks up `text`, promoting it to most-recently-used on a hit.
    pub fn get(&mut self, text: &str) -> Option<&[u32]> {
        if text.len() < self.min_bytes {
            return None;
        }
        let key = text_digest_key(text);
        let hit = self
            .entries
            .get(&key)
            .is_some_and(|entry| entry.text == text);
        if !hit {
            return None;
        }
        let seq = self.next_seq;
        self.next_seq += 1;
        let entry = self.entries.get_mut(&key).expect("checked");
        entry.seq = seq;
        self.order.push_back((key, seq));
        self.compact_order_if_needed();
        self.hits += 1;
        Some(self.entries.get(&key).expect("checked").ids.as_slice())
    }

    /// Inserts `text` -> `ids` if `text.len()` is within `[min_bytes, max_bytes]`.
    pub fn insert(&mut self, text: &str, ids: &[u32]) {
        if text.len() < self.min_bytes || text.len() > self.max_bytes {
            return;
        }
        let key = text_digest_key(text);
        if let Some(existing) = self.entries.get_mut(&key) {
            if existing.text == text {
                existing.ids.clear();
                existing.ids.extend_from_slice(ids);
                let seq = self.next_seq;
                self.next_seq += 1;
                existing.seq = seq;
                self.order.push_back((key, seq));
                self.compact_order_if_needed();
                self.stores += 1;
                return;
            }
            // Hash collision (practically unreachable with 64-bit SHA-256 prefix, still safe).
            self.total_bytes = self.total_bytes.saturating_sub(existing.text.len());
            self.entries.remove(&key);
        }

        let needed = text.len();
        while self.total_bytes + needed > self.max_bytes {
            if !self.evict_one() {
                break;
            }
        }
        if self.total_bytes + needed > self.max_bytes {
            return;
        }
        let seq = self.next_seq;
        self.next_seq += 1;
        self.total_bytes += needed;
        self.entries.insert(
            key,
            MemoEntry {
                text: text.to_owned(),
                ids: ids.to_vec(),
                seq,
            },
        );
        self.order.push_back((key, seq));
        self.stores += 1;
    }

    fn evict_one(&mut self) -> bool {
        while let Some((key, seq)) = self.order.pop_front() {
            if let Some(entry) = self.entries.get(&key) {
                if entry.seq == seq {
                    let len = entry.text.len();
                    self.entries.remove(&key);
                    self.total_bytes = self.total_bytes.saturating_sub(len);
                    return true;
                }
            }
        }
        false
    }

    fn compact_order_if_needed(&mut self) {
        if self.order.len() <= self.entries.len() * 4 + 64 {
            return;
        }
        let entries = &self.entries;
        self.order
            .retain(|&(key, seq)| entries.get(&key).is_some_and(|e| e.seq == seq));
    }
}

fn text_digest_key(text: &str) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    let digest = hasher.finalize();
    u64::from_le_bytes(digest[..8].try_into().expect("8 bytes"))
}

/// Streaming UTF-8-safe incremental token-to-[`Piece`] decoder.
///
/// Multi-byte UTF-8 sequences split across token boundaries are buffered until complete; reply
/// control token IDs flush any pending incomplete UTF-8 bytes (with U+FFFD replacement) and emit
/// [`Piece::Control`].
#[derive(Debug)]
pub struct IncrementalDetokenizer {
    vocab: BpeVocab,
    skip_special_tokens: bool,
    pending: Vec<u8>,
    ids: Vec<u32>,
}

impl IncrementalDetokenizer {
    pub fn new(vocab: &BpeVocab, skip_special_tokens: bool) -> Self {
        Self {
            vocab: vocab.clone(),
            skip_special_tokens,
            pending: Vec::new(),
            ids: Vec::new(),
        }
    }

    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    /// Pushes one generated token ID and returns all complete [`Piece`] items ready to emit.
    pub fn push_token(&mut self, id: u32) -> Vec<Piece> {
        self.ids.push(id);
        let mut out = Vec::new();
        if let Some(control) = self.vocab.reply_control(id) {
            self.flush_pending_lossy(&mut out);
            out.push(Piece::Control(control));
            return out;
        }
        if self.skip_special_tokens && self.vocab.is_special(id) {
            return out;
        }
        self.pending.extend_from_slice(self.vocab.token_bytes(id));
        self.drain_valid_utf8(&mut out);
        out
    }

    /// Pushes a batch of token IDs, merging adjacent [`Piece::Text`] items.
    pub fn push_tokens(&mut self, ids: &[u32]) -> Vec<Piece> {
        let mut out = Vec::new();
        for &id in ids {
            for piece in self.push_token(id) {
                push_merged_piece(&mut out, piece);
            }
        }
        out
    }

    /// Flushes any trailing incomplete UTF-8 bytes as U+FFFD replacement characters.
    pub fn finish(&mut self) -> Vec<Piece> {
        let mut out = Vec::new();
        self.flush_pending_lossy(&mut out);
        out
    }

    fn drain_valid_utf8(&mut self, out: &mut Vec<Piece>) {
        let mut text = String::new();
        let mut consumed = 0usize;
        while consumed < self.pending.len() {
            match std::str::from_utf8(&self.pending[consumed..]) {
                Ok(valid) => {
                    text.push_str(valid);
                    consumed = self.pending.len();
                }
                Err(err) => {
                    let valid_len = err.valid_up_to();
                    if valid_len > 0 {
                        let valid =
                            std::str::from_utf8(&self.pending[consumed..consumed + valid_len])
                                .expect("valid UTF-8 prefix");
                        text.push_str(valid);
                        consumed += valid_len;
                    }
                    if let Some(err_len) = err.error_len() {
                        text.push('\u{FFFD}');
                        consumed += err_len;
                    } else {
                        // Incomplete multi-byte sequence at the tail: keep in `pending`.
                        break;
                    }
                }
            }
        }
        if consumed > 0 {
            self.pending.drain(..consumed);
        }
        if !text.is_empty() {
            out.push(Piece::Text(text));
        }
    }

    fn flush_pending_lossy(&mut self, out: &mut Vec<Piece>) {
        if self.pending.is_empty() {
            return;
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        if !s.is_empty() {
            out.push(Piece::Text(s));
        }
    }
}

fn push_merged_piece(out: &mut Vec<Piece>, piece: Piece) {
    match (out.last_mut(), piece) {
        (Some(Piece::Text(existing)), Piece::Text(more)) => existing.push_str(&more),
        (_, p) => out.push(p),
    }
}

// ---- Pre-tokenization (zero external regex dependencies) -------------------------------------------------

fn pre_tokenize(text: &str, mode: PreTokenizer) -> Vec<&str> {
    match mode {
        PreTokenizer::None => {
            if text.is_empty() {
                Vec::new()
            } else {
                vec![text]
            }
        }
        PreTokenizer::Gpt2 => split_gpt2(text),
        PreTokenizer::TiktokenSingleDigit => split_tiktoken(text, 1),
        PreTokenizer::TiktokenThreeDigits => split_tiktoken(text, 3),
    }
}

fn is_unicode_mark(c: char) -> bool {
    matches!(
        c as u32,
        0x0300..=0x036F
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0x3099..=0x309A
            | 0xFE20..=0xFE2F
    )
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

fn is_letter_or_mark(c: char) -> bool {
    c.is_alphabetic() || is_unicode_mark(c)
}

fn match_contraction_ci(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'\'') {
        return None;
    }
    let rest = &bytes[1..];
    if rest.len() >= 2 {
        let two = [rest[0].to_ascii_lowercase(), rest[1].to_ascii_lowercase()];
        if matches!(&two, b"re" | b"ve" | b"ll") {
            return Some(3);
        }
    }
    if let Some(&one) = rest.first() {
        let lower = one.to_ascii_lowercase();
        if matches!(lower, b's' | b't' | b'm' | b'd') {
            return Some(2);
        }
    }
    None
}

fn match_contraction_gpt2(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'\'') {
        return None;
    }
    let rest = &bytes[1..];
    if rest.starts_with(b"re") || rest.starts_with(b"ve") || rest.starts_with(b"ll") {
        return Some(3);
    }
    if matches!(rest.first(), Some(b's' | b't' | b'm' | b'd')) {
        return Some(2);
    }
    None
}

fn split_gpt2(text: &str) -> Vec<&str> {
    // `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
    let mut chunks = Vec::new();
    let mut i = 0;
    while i < text.len() {
        let rest = &text[i..];
        let ch = rest.chars().next().expect("non-empty");
        if let Some(len) = match_contraction_gpt2(rest) {
            chunks.push(&text[i..i + len]);
            i += len;
        } else if is_letter(ch) || (ch == ' ' && rest[1..].chars().next().is_some_and(is_letter)) {
            let mut end = ch.len_utf8();
            for c in rest[end..].chars() {
                if !is_letter(c) {
                    break;
                }
                end += c.len_utf8();
            }
            chunks.push(&text[i..i + end]);
            i += end;
        } else if ch.is_numeric()
            || (ch == ' ' && rest[1..].chars().next().is_some_and(char::is_numeric))
        {
            let mut end = ch.len_utf8();
            for c in rest[end..].chars() {
                if !c.is_numeric() {
                    break;
                }
                end += c.len_utf8();
            }
            chunks.push(&text[i..i + end]);
            i += end;
        } else if (!ch.is_whitespace() && !is_letter(ch) && !ch.is_numeric())
            || (ch == ' '
                && rest[1..]
                    .chars()
                    .next()
                    .is_some_and(|c| !c.is_whitespace() && !is_letter(c) && !c.is_numeric()))
        {
            let mut end = ch.len_utf8();
            for c in rest[end..].chars() {
                if c.is_whitespace() || is_letter(c) || c.is_numeric() {
                    break;
                }
                end += c.len_utf8();
            }
            chunks.push(&text[i..i + end]);
            i += end;
        } else {
            let ws_len = split_trailing_whitespace(rest);
            chunks.push(&text[i..i + ws_len]);
            i += ws_len;
        }
    }
    chunks
}

fn split_tiktoken(text: &str, max_digits: usize) -> Vec<&str> {
    let mut chunks = Vec::new();
    let mut i = 0;
    while i < text.len() {
        let rest = &text[i..];
        let ch = rest.chars().next().expect("non-empty");
        // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if let Some(len) = match_contraction_ci(rest) {
            chunks.push(&text[i..i + len]);
            i += len;
            continue;
        }
        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if is_letter_or_mark(ch) {
            let mut end = ch.len_utf8();
            for c in rest[end..].chars() {
                if !is_letter_or_mark(c) {
                    break;
                }
                end += c.len_utf8();
            }
            chunks.push(&text[i..i + end]);
            i += end;
            continue;
        }
        if ch != '\r'
            && ch != '\n'
            && !is_letter(ch)
            && !ch.is_numeric()
            && rest[ch.len_utf8()..]
                .chars()
                .next()
                .is_some_and(is_letter_or_mark)
        {
            let mut end = ch.len_utf8();
            for c in rest[end..].chars() {
                if !is_letter_or_mark(c) {
                    break;
                }
                end += c.len_utf8();
            }
            chunks.push(&text[i..i + end]);
            i += end;
            continue;
        }
        // 3. \p{N} or \p{N}{1,3}
        if ch.is_numeric() {
            let mut end = ch.len_utf8();
            for (count, c) in (1usize..).zip(rest[end..].chars()) {
                if count >= max_digits || !c.is_numeric() {
                    break;
                }
                end += c.len_utf8();
            }
            chunks.push(&text[i..i + end]);
            i += end;
            continue;
        }
        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        let punct_match = (!ch.is_whitespace() && !is_letter_or_mark(ch) && !ch.is_numeric())
            || (ch == ' '
                && rest[1..].chars().next().is_some_and(|c| {
                    !c.is_whitespace() && !is_letter_or_mark(c) && !c.is_numeric()
                }));
        if punct_match {
            let mut end = ch.len_utf8();
            for c in rest[end..].chars() {
                if c.is_whitespace() || is_letter_or_mark(c) || c.is_numeric() {
                    break;
                }
                end += c.len_utf8();
            }
            for c in rest[end..].chars() {
                if c != '\r' && c != '\n' {
                    break;
                }
                end += c.len_utf8();
            }
            chunks.push(&text[i..i + end]);
            i += end;
            continue;
        }
        // 5. \s*[\r\n]+
        let mut ws_end = 0usize;
        let mut last_nl_end = None;
        for c in rest.chars() {
            if !c.is_whitespace() {
                break;
            }
            ws_end += c.len_utf8();
            if c == '\r' || c == '\n' {
                last_nl_end = Some(ws_end);
            }
        }
        if let Some(nl_end) = last_nl_end {
            chunks.push(&text[i..i + nl_end]);
            i += nl_end;
            continue;
        }
        // 6 & 7. \s+(?!\S) | \s+
        let ws_len = split_trailing_whitespace(rest);
        chunks.push(&text[i..i + ws_len]);
        i += ws_len;
    }
    chunks
}

fn split_trailing_whitespace(rest: &str) -> usize {
    let mut ws_end = 0usize;
    let mut prev_ws_end = 0usize;
    let mut count = 0usize;
    for c in rest.chars() {
        if !c.is_whitespace() {
            break;
        }
        prev_ws_end = ws_end;
        ws_end += c.len_utf8();
        count += 1;
    }
    if ws_end < rest.len() && count > 1 {
        prev_ws_end
    } else {
        ws_end
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_hf_json() -> String {
        // Byte-level vocab covering ASCII printable + UTF-8 bytes of "😀" (F0 9F 98 80) + "あ" (E3 81 82)
        // plus merges and added control tokens.
        let encoder = build_byte_encoder_map();
        let mut vocab = serde_json::Map::new();
        let mut next_id = 0u32;
        for b in 0u8..=255u8 {
            vocab.insert(encoder[b as usize].to_string(), serde_json::json!(next_id));
            next_id += 1;
        }
        let multi = [
            ("Ġ", "h"),
            ("e", "l"),
            ("l", "o"),
            ("el", "lo"),
            ("Ġh", "ello"),
            ("w", "o"),
            ("r", "l"),
            ("wo", "rl"),
            ("worl", "d"),
            ("Ġ", "world"),
            // UTF-8 emoji 😀: F0 9F 98 80 -> split across 2 tokens [F0, 9F] and [98, 80]
            (&encoder[0xF0].to_string(), &encoder[0x9F].to_string()),
            (&encoder[0x98].to_string(), &encoder[0x80].to_string()),
        ];
        let mut merges = Vec::new();
        for (a, b) in multi {
            let merged = format!("{a}{b}");
            vocab.insert(merged, serde_json::json!(next_id));
            next_id += 1;
            merges.push(serde_json::json!([a, b]));
        }
        let doc = serde_json::json!({
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": merges
            },
            "added_tokens": [
                {"id": 500, "content": "<｜begin▁of▁sentence｜>", "special": true},
                {"id": 501, "content": "<｜end▁of▁sentence｜>", "special": true},
                {"id": 502, "content": "</think>", "special": true},
                {"id": 503, "content": "<|reserved|>", "special": true}
            ],
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": "(?i:'s)|\\p{N}{1,3}"}},
                    {"type": "ByteLevel", "use_regex": false}
                ]
            }
        });
        doc.to_string()
    }

    fn build_byte_encoder_map() -> [char; 256] {
        let dec = byte_decoder_table();
        let mut enc = ['\0'; 256];
        for (&ch, &b) in dec {
            enc[b as usize] = ch;
        }
        enc
    }

    #[test]
    fn byte_level_table_is_bijective() {
        let dec = byte_decoder_table();
        assert_eq!(dec.len(), 256);
        let seen: HashSet<u8> = dec.values().copied().collect();
        assert_eq!(seen.len(), 256);
        let all_bytes: Vec<u8> = (0..=255).collect();
        let enc = build_byte_encoder_map();
        let s: String = all_bytes.iter().map(|&b| enc[b as usize]).collect();
        assert_eq!(decode_byte_level_piece(&s), all_bytes);
    }

    #[test]
    fn hf_json_loading_merges_and_control_isolation() {
        let vocab = BpeVocab::from_hf_json_str(&sample_hf_json()).unwrap();
        assert_eq!(vocab.vocab_size(), 504);
        assert_eq!(vocab.control_id("</think>"), Some(502));
        assert!(vocab.is_special(502));

        // BPE merges " hello" -> single merged token.
        let hello_ids = vocab.encode_text(" hello");
        assert_eq!(hello_ids.len(), 1);
        assert_eq!(vocab.decode(&hello_ids, true), " hello");

        // Piece::Text("</think>") MUST NOT emit control token 502!
        let pieces = vec![
            Piece::Control("<｜begin▁of▁sentence｜>"),
            Piece::Text("</think> hello".into()),
            Piece::Control("</think>"),
        ];
        let encoded = vocab.encode_pieces(&pieces).unwrap();
        assert_eq!(encoded[0], 500);
        assert_eq!(*encoded.last().unwrap(), 502);
        assert!(!encoded[1..encoded.len() - 1].contains(&502));
        assert_eq!(vocab.decode(&encoded, true), "</think> hello");
        assert_eq!(
            vocab.decode(&encoded, false),
            "<｜begin▁of▁sentence｜></think> hello</think>"
        );

        // Unknown control errors cleanly.
        let err = vocab
            .encode_pieces(&[Piece::Control("<|nope|>")])
            .unwrap_err();
        assert!(matches!(err, TokenizerError::UnknownControlToken(_)));
    }

    #[test]
    fn tekken_json_loading_and_ranks() {
        let mut vocab_entries = Vec::new();
        for b in 0u8..=255u8 {
            vocab_entries.push(serde_json::json!({
                "rank": b as u32,
                "token_bytes": BASE64.encode([b]),
            }));
        }
        // Rank 256: "ab", rank 257: "bc", rank 258: "abc".
        vocab_entries.push(serde_json::json!({"rank": 256, "token_bytes": BASE64.encode(b"ab")}));
        vocab_entries.push(serde_json::json!({"rank": 257, "token_bytes": BASE64.encode(b"bc")}));
        vocab_entries.push(serde_json::json!({"rank": 258, "token_bytes": BASE64.encode(b"abc")}));

        let tekken = serde_json::json!({
            "config": {
                "pattern": "[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
                "default_vocab_size": 1260,
                "default_num_special_tokens": 1000
            },
            "special_tokens": [
                {"rank": 1, "token_str": "<s>"},
                {"rank": 2, "token_str": "</s>"},
                {"rank": 34, "token_str": "[THINK]"},
                {"rank": 35, "token_str": "[/THINK]"}
            ],
            "vocab": vocab_entries
        })
        .to_string();

        let vocab = BpeVocab::from_tekken_json_str(&tekken).unwrap();
        assert_eq!(vocab.vocab_size(), 1260);
        assert_eq!(vocab.control_id("[THINK]"), Some(34));
        // "abc" is a single token at rank 258 -> ID 1258.
        assert_eq!(vocab.encode_text("abc"), vec![1258]);
        // "abcd" -> merges "ab" (rank 256, ID 1256) before "bc" (rank 257), then "abc" (1258) + "d" (1100).
        assert_eq!(
            vocab.encode_text("abcd"),
            vec![1258, 1000 + u32::from(b'd')]
        );
        // Digit grouping in 3s: "12345" -> ["123", "45"] -> 5 single-digit byte tokens.
        assert_eq!(
            pre_tokenize("12345", PreTokenizer::TiktokenThreeDigits),
            vec!["123", "45"]
        );
    }

    #[test]
    fn tiktoken_model_and_config_loading() {
        let mut lines = Vec::new();
        for b in 0u8..=255u8 {
            lines.push(format!("{} {}", BASE64.encode([b]), b));
        }
        lines.push(format!("{} 256", BASE64.encode(b"hi")));
        lines.push(format!("{} 257", BASE64.encode(b"!")));
        lines.push(format!("{} 258", BASE64.encode(b"hi!")));
        let model_text = lines.join("\n");

        let config_json = serde_json::json!({
            "added_tokens_decoder": {
                "248044": {"content": "<|endoftext|>"},
                "248045": {"content": "<|im_start|>"},
                "248046": {"content": "<|im_end|>"}
            }
        })
        .to_string();

        let vocab = BpeVocab::from_tiktoken_and_config_str(&model_text, &config_json).unwrap();
        assert_eq!(vocab.vocab_size(), 248047);
        assert_eq!(vocab.control_id("<|im_end|>"), Some(248046));
        assert_eq!(vocab.encode_text("hi!"), vec![256, 33]); // Split into "hi" and "!"
        assert_eq!(vocab.encode_bytes(b"hi!"), vec![258]); // Direct ignore_merges byte chunk
        assert_eq!(vocab.encode_bytes(&[0xFF, 0x00, 0xFE]), vec![255, 0, 254]);
    }

    #[test]
    fn streaming_detokenizer_handles_split_utf8_and_controls() {
        let vocab = BpeVocab::from_hf_json_str(&sample_hf_json())
            .unwrap()
            .with_reply_controls(&["</think>", "<｜end▁of▁sentence｜>"])
            .unwrap();

        // Emoji 😀 is 4 bytes [F0, 9F, 98, 80] merged into two 2-byte tokens: 266 and 267.
        let mut detok = vocab.detokenizer(true);
        assert!(detok.push_token(266).is_empty()); // [F0, 9F] held back!
        assert_eq!(detok.push_token(267), vec![Piece::Text("😀".into())]);

        // 3-byte char 'あ' = [E3, 81, 82] split across 3 single-byte tokens.
        assert!(detok.push_token(0xE3).is_empty());
        assert!(detok.push_token(0x81).is_empty());
        assert_eq!(detok.push_token(0x82), vec![Piece::Text("あ".into())]);

        // Reserved special token 503 is skipped without emitting.
        assert!(detok.push_token(503).is_empty());

        // Incomplete UTF-8 followed by a reply control token flushes replacement then emits Control.
        assert!(detok.push_token(0xE3).is_empty());
        assert_eq!(
            detok.push_token(502),
            vec![Piece::Text("\u{FFFD}".into()), Piece::Control("</think>")]
        );

        // Trailing incomplete sequence flushed by finish().
        assert!(detok.push_token(0xF0).is_empty());
        assert_eq!(detok.finish(), vec![Piece::Text("\u{FFFD}".into())]);
    }

    #[test]
    fn token_memo_bounds_and_lru_eviction() {
        let vocab = BpeVocab::from_hf_json_str(&sample_hf_json()).unwrap();
        let mut memo = TokenMemo::new(600);

        let short = "a".repeat(255);
        assert_eq!(vocab.encode_text_with_memo(&short, &mut memo).len(), 255);
        assert_eq!(memo.len(), 0); // Below 256-byte threshold.

        let a = "a".repeat(300);
        let b = "b".repeat(300);
        let c = "c".repeat(300);

        let ids_a = vocab.encode_text_with_memo(&a, &mut memo);
        let ids_b = vocab.encode_text_with_memo(&b, &mut memo);
        assert_eq!(memo.len(), 2);
        assert_eq!(memo.total_bytes(), 600);

        // Touch `a` so `b` becomes LRU.
        assert_eq!(memo.get(&a), Some(ids_a.as_slice()));
        assert_eq!(memo.hits(), 1);

        // Inserting `c` (300 bytes) evicts `b` to stay within 600-byte cap.
        let _ = vocab.encode_text_with_memo(&c, &mut memo);
        assert!(memo.total_bytes() <= 600);
        assert_eq!(memo.get(&a), Some(ids_a.as_slice()));
        assert_eq!(memo.get(&b), None);
        assert_ne!(ids_a, ids_b);
    }

    #[test]
    fn sha256_verification_works() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("rapidtt_tok_sha_test_{}.txt", std::process::id()));
        std::fs::write(&path, b"rapidtt-test-payload").unwrap();

        let digest = sha256_file(&path).unwrap();
        assert_eq!(digest.len(), 64);
        verify_sha256(&path, &digest.to_ascii_uppercase()).unwrap();

        let err = verify_sha256(&path, &"0".repeat(64)).unwrap_err();
        assert!(matches!(err, TokenizerError::ChecksumMismatch { .. }));

        let _ = std::fs::remove_file(&path);
    }
}
