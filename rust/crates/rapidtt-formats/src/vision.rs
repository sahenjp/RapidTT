//! Pure-Rust vision image decoding, validation, grid planning, resizing, and BF16 patch packing.
//!
//! Ported from `rapidtt/images.py`, `rapidtt/image_input.py`, `rapidtt/image_rows.py`,
//! `rapidtt/spec/vision.py`, `rapidtt/resample.py`, and `native/patches.cpp`.

use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use thiserror::Error;

use crate::models::ModelFamily;

/// Maximum images allowed in one request.
pub const MAX_IMAGES: usize = 100;
/// Maximum encoded image payload size (20 MiB).
pub const MAX_BYTES: usize = 20 << 20;
/// Maximum decoded pixel count (64 megapixels).
pub const MAX_PIXELS: usize = 64_000_000;
/// First synthetic prompt ID assigned to image embedding rows.
pub const FIRST_IMAGE_TOKEN_ID_LIMIT: u32 = 1 << 30;

/// Errors returned while parsing, decoding, planning, or packing vision inputs.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum VisionError {
    #[error("invalid data URI: {0}")]
    InvalidDataUri(String),
    #[error("unsupported or corrupt image: {0}")]
    InvalidImage(String),
    #[error("image exceeds maximum size of {MAX_BYTES} bytes")]
    TooLargeBytes,
    #[error("image has more than {MAX_PIXELS} pixels")]
    TooManyPixels,
    #[error("invalid image geometry: {0}")]
    InvalidGeometry(String),
    #[error("invalid patch parameters: {0}")]
    InvalidPatchParams(String),
}

/// Resampling / padding policy used by each model release.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResizeMode {
    Bicubic,
    Bilinear,
    Lanczos,
    Area,
    PadGray,
}

/// Vision encoder and prompt specification for a model family.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImageSpec {
    pub family: ModelFamily,
    pub patch_size: usize,
    pub merge_size: usize,
    pub temporal_patch_size: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub max_side: Option<usize>,
    pub max_wh_ratio: Option<f64>,
    pub max_tokens: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub image_token_id: u32,
    /// `(start, newline, end)` wrapper token IDs; `None` means the encoder itself emits `START`,
    /// `NEWLINE`, and `END` embedding rows (DeepSeek V4.1).
    pub marks: Option<(Option<u32>, Option<u32>, Option<u32>)>,
    pub resize_mode: ResizeMode,
    pub composite_over_white: bool,
}

impl ImageSpec {
    /// Returns the official vision specification for `family`.
    pub const fn for_family(family: ModelFamily) -> Self {
        match family {
            ModelFamily::Qwen4 => Self::qwen4(),
            ModelFamily::Glimmer => Self::muse_glimmer(),
            ModelFamily::Mistral5 => Self::mistral5(),
            ModelFamily::DeepSeekV41 => Self::deepseek_v41(),
        }
    }

    pub const fn qwen4() -> Self {
        Self {
            family: ModelFamily::Qwen4,
            patch_size: 16,
            merge_size: 2,
            temporal_patch_size: 2,
            min_pixels: 65_536,
            max_pixels: 16_777_216,
            max_side: None,
            max_wh_ratio: Some(200.0),
            max_tokens: 16_384,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
            image_token_id: 248_056,
            marks: Some((None, None, None)),
            resize_mode: ResizeMode::Bicubic,
            composite_over_white: true,
        }
    }

    pub const fn muse_glimmer() -> Self {
        Self {
            family: ModelFamily::Glimmer,
            patch_size: 14,
            merge_size: 2,
            temporal_patch_size: 2,
            min_pixels: 0,
            max_pixels: 4096 * 28 * 28,
            max_side: None,
            max_wh_ratio: None,
            max_tokens: 4096,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
            image_token_id: 200_092,
            marks: Some((Some(200_080), None, Some(200_081))),
            resize_mode: ResizeMode::Lanczos,
            composite_over_white: true,
        }
    }

    pub const fn mistral5() -> Self {
        Self {
            family: ModelFamily::Mistral5,
            patch_size: 14,
            merge_size: 2,
            temporal_patch_size: 1,
            min_pixels: 0,
            max_pixels: 1540 * 1540,
            max_side: Some(1540),
            max_wh_ratio: None,
            max_tokens: 55 * 55,
            mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
            std: [0.268_629_54, 0.261_302_6, 0.275_777_1],
            image_token_id: 10,
            marks: Some((None, Some(12), Some(13))),
            resize_mode: ResizeMode::Area,
            composite_over_white: true,
        }
    }

    pub const fn deepseek_v41() -> Self {
        Self {
            family: ModelFamily::DeepSeekV41,
            patch_size: 14,
            merge_size: 3,
            temporal_patch_size: 1,
            min_pixels: 295_936,
            max_pixels: 1024 * 42 * 42,
            max_side: None,
            max_wh_ratio: None,
            max_tokens: 1024,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
            image_token_id: 129_264,
            marks: None,
            resize_mode: ResizeMode::PadGray,
            composite_over_white: false,
        }
    }
}

/// Kind of each embedding row produced by the vision encoder (`images.py`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageTokenKind {
    Start,
    Cell,
    Newline,
    End,
}

/// Planned grid geometry, coordinates, and token counts for an image (`images.py` `Grid`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageGeometry {
    pub patch_rows: usize,
    pub patch_cols: usize,
    pub resized_height: usize,
    pub resized_width: usize,
    /// `(t, h, w)` grid dimensions (`t = 1` for single images).
    pub grid: (usize, usize, usize),
    pub cell_rows: usize,
    pub cell_cols: usize,
    /// Patch coordinates `(row, col)` in row-major reading order.
    pub patch_coords: Vec<(usize, usize)>,
    /// Number of rows produced by the vision encoder (`Grid.tokens`).
    pub encoder_tokens: usize,
    /// Total tokens placed into the prompt for this image (`Grid.ids(base).len()`).
    pub prompt_tokens: usize,
}

impl ImageGeometry {
    /// Returns the kind of each encoder embedding row (`Grid.kinds()`).
    pub fn token_kinds(&self, spec: &ImageSpec) -> Vec<ImageTokenKind> {
        if spec.marks.is_some() {
            return vec![ImageTokenKind::Cell; self.encoder_tokens];
        }
        let mut kinds = Vec::with_capacity(self.encoder_tokens);
        kinds.push(ImageTokenKind::Start);
        for _ in 0..self.cell_rows {
            kinds.extend(std::iter::repeat_n(ImageTokenKind::Cell, self.cell_cols));
            kinds.push(ImageTokenKind::Newline);
        }
        kinds.push(ImageTokenKind::End);
        kinds
    }

    /// Expands this image into prompt token IDs starting at `base` (`Grid.ids(base)`).
    pub fn expand_ids(&self, base: u32, spec: &ImageSpec) -> Vec<u32> {
        let mut ids = Vec::with_capacity(self.prompt_tokens);
        match spec.marks {
            None => {
                for offset in 0..self.encoder_tokens as u32 {
                    ids.push(base + offset);
                }
            }
            Some((start, newline, end)) => {
                if let Some(s) = start {
                    ids.push(s);
                }
                for r in 0..self.cell_rows {
                    if r > 0 {
                        if let Some(nl) = newline {
                            ids.push(nl);
                        }
                    }
                    let row_start = (r * self.cell_cols) as u32;
                    for c in 0..self.cell_cols as u32 {
                        ids.push(base + row_start + c);
                    }
                }
                if let Some(e) = end {
                    ids.push(e);
                }
            }
        }
        ids
    }
}

/// Replaces each `image_token_id` placeholder in `ids` with the expanded IDs of `images`
/// (`image_input.py` `expand()`).
pub fn expand_prompt_images(
    ids: &[u32],
    image_token_id: u32,
    images: &[(u32, &ImageGeometry)],
    spec: &ImageSpec,
) -> Result<Vec<u32>, VisionError> {
    let mut out = Vec::with_capacity(ids.len());
    let mut at = 0usize;
    for &(base, geom) in images {
        let pos = ids[at..]
            .iter()
            .position(|&id| id == image_token_id)
            .ok_or_else(|| {
                VisionError::InvalidGeometry(
                    "prompt has fewer image tokens than loaded images".into(),
                )
            })?;
        let end = at + pos;
        out.extend_from_slice(&ids[at..end]);
        out.extend(geom.expand_ids(base, spec));
        at = end + 1;
    }
    if at == ids.len() {
        return Err(VisionError::InvalidGeometry(
            "a prompt cannot end with an image".into(),
        ));
    }
    out.extend_from_slice(&ids[at..]);
    Ok(out)
}

/// Plans resized dimensions, `(t, h, w)` grid, patch coordinates, and token counts matching
/// `images.py`.
pub fn plan_image_grid(
    width: usize,
    height: usize,
    spec: &ImageSpec,
) -> Result<ImageGeometry, VisionError> {
    if width == 0 || height == 0 {
        return Err(VisionError::InvalidGeometry(
            "image width and height must be positive".into(),
        ));
    }
    if spec.patch_size == 0 || spec.merge_size == 0 {
        return Err(VisionError::InvalidGeometry(
            "patch_size and merge_size must be positive".into(),
        ));
    }

    let (patch_rows, patch_cols) = match spec.family {
        ModelFamily::DeepSeekV41 => plan_deepseek(width, height, spec),
        ModelFamily::Qwen4 => plan_qwen(width, height, spec)?,
        ModelFamily::Mistral5 => plan_mistral(width, height, spec),
        ModelFamily::Glimmer => plan_muse(width, height, spec),
    };

    let resized_height = patch_rows * spec.patch_size;
    let resized_width = patch_cols * spec.patch_size;
    let cell_rows = patch_rows.div_ceil(spec.merge_size);
    let cell_cols = patch_cols.div_ceil(spec.merge_size);

    let mut patch_coords = Vec::with_capacity(patch_rows * patch_cols);
    for r in 0..patch_rows {
        for c in 0..patch_cols {
            patch_coords.push((r, c));
        }
    }

    let encoder_tokens = if spec.marks.is_some() {
        cell_rows * cell_cols
    } else {
        cell_rows * (cell_cols + 1) + 2
    };

    let prompt_tokens = match spec.marks {
        None => encoder_tokens,
        Some((start, newline, end)) => {
            cell_rows * cell_cols
                + usize::from(start.is_some())
                + newline.map_or(0, |_| cell_rows.saturating_sub(1))
                + usize::from(end.is_some())
        }
    };

    Ok(ImageGeometry {
        patch_rows,
        patch_cols,
        resized_height,
        resized_width,
        grid: (1, patch_rows, patch_cols),
        cell_rows,
        cell_cols,
        patch_coords,
        encoder_tokens,
        prompt_tokens,
    })
}

fn deepseek_tokens(rows: usize, cols: usize, merge: usize) -> usize {
    let cr = rows.div_ceil(merge);
    let cc = cols.div_ceil(merge);
    cr * (cc + 1) + 2
}

fn plan_deepseek(width: usize, height: usize, spec: &ImageSpec) -> (usize, usize) {
    let p = spec.patch_size;
    let m = spec.merge_size;
    let cell = p * m;
    let most = spec.max_tokens.saturating_sub(2);

    let mut w = width as f64;
    let mut h = height as f64;
    if let Some(ratio) = spec.max_wh_ratio {
        if w > h * ratio {
            w = h * ratio;
        }
    }
    if w * h > 0.0 && w * h < spec.min_pixels as f64 {
        let scale = (spec.min_pixels as f64 / (w * h)).sqrt();
        w = (w * scale).floor();
        h = (h * scale).floor();
    }
    let rows = (h / p as f64).ceil() as usize;
    let cols = (w / p as f64).ceil() as usize;
    if deepseek_tokens(rows, cols, m) <= spec.max_tokens {
        return (rows.max(1), cols.max(1));
    }
    let slope = h / w;
    let columns = (most as f64 / slope + 0.25).sqrt() - 0.5;
    let r_est = columns * slope;
    if columns < 1.0 {
        return ((most / 2) * m, m);
    }
    if r_est < 1.0 {
        return (m, (most - 1) * m);
    }
    let scale = (columns.floor() * cell as f64 / w).min(r_est.floor() * cell as f64 / h);
    (
        (h * scale / p as f64).floor() as usize,
        (w * scale / p as f64).floor() as usize,
    )
}

fn plan_qwen(width: usize, height: usize, spec: &ImageSpec) -> Result<(usize, usize), VisionError> {
    let cell = spec.patch_size * spec.merge_size;
    let max_side = width.max(height);
    let min_side = width.min(height);
    if let Some(ratio) = spec.max_wh_ratio {
        if (max_side as f64) > ratio * (min_side as f64) {
            return Err(VisionError::InvalidGeometry(format!(
                "is more than {} times as long as it is wide",
                ratio as usize
            )));
        }
    }
    let mut cells_h = (height as f64 / cell as f64).round_ties_even() as usize;
    let mut cells_w = (width as f64 / cell as f64).round_ties_even() as usize;
    let most = spec.max_tokens.saturating_mul(cell).saturating_mul(cell);
    let area_pixels = cells_h
        .saturating_mul(cells_w)
        .saturating_mul(cell)
        .saturating_mul(cell);
    if area_pixels > most {
        let shrink = ((height as f64 * width as f64) / most as f64).sqrt();
        cells_h = ((height as f64 / shrink / cell as f64).floor() as usize).max(1);
        cells_w = ((width as f64 / shrink / cell as f64).floor() as usize).max(1);
    } else if area_pixels < spec.min_pixels {
        let enlarge = (spec.min_pixels as f64 / (height as f64 * width as f64)).sqrt();
        cells_h = (height as f64 * enlarge / cell as f64).ceil() as usize;
        cells_w = (width as f64 * enlarge / cell as f64).ceil() as usize;
    }
    Ok((cells_h * spec.merge_size, cells_w * spec.merge_size))
}

fn plan_mistral(width: usize, height: usize, spec: &ImageSpec) -> (usize, usize) {
    let cell = spec.patch_size * spec.merge_size;
    let max_side = spec.max_side.unwrap_or(usize::MAX);
    let shrink = (height as f64 / max_side as f64).max(width as f64 / max_side as f64);
    let (h, w) = if shrink > 1.0 {
        (
            ((height as f64 / shrink).round_ties_even() as usize).max(1),
            ((width as f64 / shrink).round_ties_even() as usize).max(1),
        )
    } else {
        (height, width)
    };
    (
        h.div_ceil(cell) * spec.merge_size,
        w.div_ceil(cell) * spec.merge_size,
    )
}

fn plan_muse(width: usize, height: usize, spec: &ImageSpec) -> (usize, usize) {
    let cell = (spec.patch_size * spec.merge_size) as f64;
    let mut rows = height as f64 / cell;
    let mut cols = width as f64 / cell;
    let shape = cols / rows;
    if rows * cols > spec.max_tokens as f64 {
        rows = (spec.max_tokens as f64 / shape).sqrt();
        cols = rows * shape;
    }
    let target = height as f64 / width as f64;
    let row_opts = [rows.floor() as usize, rows.ceil() as usize];
    let col_opts = [cols.floor() as usize, cols.ceil() as usize];
    let mut best: Option<(usize, usize, f64)> = None;
    for &r in &row_opts {
        for &c in &col_opts {
            if r >= 1 && c >= 1 && r * c <= spec.max_tokens {
                let err = (r as f64 / c as f64 - target).abs();
                if best.is_none_or(|(_, _, prev_err)| err < prev_err) {
                    best = Some((r, c, err));
                }
            }
        }
    }
    let (r, c) = match best {
        Some((r, c, _)) => (r, c),
        None => (
            (rows.round_ties_even() as usize).max(1),
            (cols.round_ties_even() as usize).max(1),
        ),
    };
    (r * spec.merge_size, c * spec.merge_size)
}

// ---- Data URI parsing ----------------------------------------------------------------------------------

/// Decoded `data:image/...;base64,...` payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DataUri {
    pub mime_type: String,
    pub bytes: Vec<u8>,
}

/// Parses a `data:image/...;base64,...` URI (`image_input.py` `_embedded()`).
pub fn parse_data_uri(uri: &str) -> Result<DataUri, VisionError> {
    let rest = uri
        .strip_prefix("data:")
        .or_else(|| {
            uri.get(..5)
                .filter(|p| p.eq_ignore_ascii_case("data:"))
                .map(|_| &uri[5..])
        })
        .ok_or_else(|| VisionError::InvalidDataUri("missing data: prefix".into()))?;

    let (head, payload) = rest
        .split_once(',')
        .ok_or_else(|| VisionError::InvalidDataUri("missing ',' separator".into()))?;

    let head_lower = head.to_ascii_lowercase();
    if !head_lower.ends_with(";base64") {
        return Err(VisionError::InvalidDataUri(
            "has a data: URL without ;base64".into(),
        ));
    }
    let mime = head[..head.len() - ";base64".len()]
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if !mime.starts_with("image/") {
        return Err(VisionError::InvalidDataUri(format!(
            "unsupported media type '{mime}'"
        )));
    }

    // Standard base64 with optional ASCII whitespace stripped (as browsers/clients sometimes wrap).
    let compact: Vec<u8> = payload
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if compact.len() / 4 * 3 > MAX_BYTES + 3 {
        return Err(VisionError::TooLargeBytes);
    }
    let bytes = BASE64
        .decode(&compact)
        .map_err(|e| VisionError::InvalidDataUri(format!("broken base64: {e}")))?;
    if bytes.len() > MAX_BYTES {
        return Err(VisionError::TooLargeBytes);
    }
    Ok(DataUri {
        mime_type: mime,
        bytes,
    })
}

// ---- Image inspection & pure-Rust decoding -------------------------------------------------------------

/// Encoded container format recognized from header bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageFormat {
    Ppm,
    Png,
    Jpeg,
    Gif,
    Webp,
}

/// Decoded 8-bit RGB image (`[height, width, 3]`, row-major).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedImage {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

impl DecodedImage {
    /// Wraps raw packed RGB bytes (`width * height * 3`), validating dimensions and pixel budget.
    pub fn from_rgb(width: usize, height: usize, rgb: Vec<u8>) -> Result<Self, VisionError> {
        validate_dimensions(width, height)?;
        let expected = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(3))
            .ok_or(VisionError::TooManyPixels)?;
        if rgb.len() != expected {
            return Err(VisionError::InvalidImage(format!(
                "expected {expected} RGB bytes for {width}x{height}, got {}",
                rgb.len()
            )));
        }
        Ok(Self { width, height, rgb })
    }

    /// Converts packed RGBA bytes (`width * height * 4`) to RGB, either composited over white
    /// (`over_white = true`, matching Qwen4/Mistral5/Glimmer) or dropping alpha (DeepSeek).
    pub fn from_rgba(
        width: usize,
        height: usize,
        rgba: &[u8],
        over_white: bool,
    ) -> Result<Self, VisionError> {
        validate_dimensions(width, height)?;
        let expected = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(4))
            .ok_or(VisionError::TooManyPixels)?;
        if rgba.len() != expected {
            return Err(VisionError::InvalidImage(format!(
                "expected {expected} RGBA bytes for {width}x{height}, got {}",
                rgba.len()
            )));
        }
        let mut rgb = Vec::with_capacity(width * height * 3);
        if over_white {
            for px in rgba.as_chunks::<4>().0 {
                rgb.push(composite_channel_over_white(px[0], px[3]));
                rgb.push(composite_channel_over_white(px[1], px[3]));
                rgb.push(composite_channel_over_white(px[2], px[3]));
            }
        } else {
            for px in rgba.as_chunks::<4>().0 {
                rgb.extend_from_slice(&px[..3]);
            }
        }
        Ok(Self { width, height, rgb })
    }
}

fn composite_channel_over_white(c: u8, alpha: u8) -> u8 {
    let fg = u32::from(c) * u32::from(alpha);
    let bg = 255 * (255 - u32::from(alpha));
    ((fg + bg + 127) / 255) as u8
}

fn validate_dimensions(width: usize, height: usize) -> Result<(), VisionError> {
    if width == 0 || height == 0 {
        return Err(VisionError::InvalidImage(
            "image dimensions must be positive".into(),
        ));
    }
    let pixels = width
        .checked_mul(height)
        .ok_or(VisionError::TooManyPixels)?;
    if pixels > MAX_PIXELS {
        return Err(VisionError::TooManyPixels);
    }
    Ok(())
}

/// Validates container magic bytes and extracts `(format, width, height)` without decoding pixels.
pub fn inspect_image_dimensions(bytes: &[u8]) -> Result<(ImageFormat, usize, usize), VisionError> {
    if bytes.len() > MAX_BYTES {
        return Err(VisionError::TooLargeBytes);
    }
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        let (w, h) = inspect_png_dimensions(bytes)?;
        validate_dimensions(w, h)?;
        return Ok((ImageFormat::Png, w, h));
    }
    if bytes.starts_with(b"P6") || bytes.starts_with(b"P3") {
        let (w, h, _, _) = parse_ppm_header(bytes)?;
        validate_dimensions(w, h)?;
        return Ok((ImageFormat::Ppm, w, h));
    }
    if bytes.starts_with(&[0xFF, 0xD8]) {
        let (w, h) = inspect_jpeg_dimensions(bytes)?;
        validate_dimensions(w, h)?;
        return Ok((ImageFormat::Jpeg, w, h));
    }
    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        if bytes.len() < 10 {
            return Err(VisionError::InvalidImage("truncated GIF header".into()));
        }
        let w = u16::from_le_bytes([bytes[6], bytes[7]]) as usize;
        let h = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        validate_dimensions(w, h)?;
        return Ok((ImageFormat::Gif, w, h));
    }
    if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        let (w, h) = inspect_webp_dimensions(bytes)?;
        validate_dimensions(w, h)?;
        return Ok((ImageFormat::Webp, w, h));
    }
    Err(VisionError::InvalidImage(
        "unrecognized image format (expected PNG, PPM, JPEG, GIF, or WebP)".into(),
    ))
}

/// Decodes a PPM (`P3`/`P6`) or PNG image in pure Rust into 8-bit packed RGB.
pub fn decode_image(bytes: &[u8], over_white: bool) -> Result<DecodedImage, VisionError> {
    if bytes.len() > MAX_BYTES {
        return Err(VisionError::TooLargeBytes);
    }
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return decode_png(bytes, over_white);
    }
    if bytes.starts_with(b"P6") || bytes.starts_with(b"P3") {
        return decode_ppm(bytes);
    }
    Err(VisionError::InvalidImage(
        "pure-Rust decoder supports PNG and PPM (or pass raw RGB/RGBA via DecodedImage)".into(),
    ))
}

fn inspect_png_dimensions(bytes: &[u8]) -> Result<(usize, usize), VisionError> {
    if bytes.len() < 33 {
        return Err(VisionError::InvalidImage("truncated PNG header".into()));
    }
    let len = u32::from_be_bytes(bytes[8..12].try_into().expect("4 bytes"));
    if &bytes[12..16] != b"IHDR" || len < 13 {
        return Err(VisionError::InvalidImage("PNG missing valid IHDR".into()));
    }
    let w = u32::from_be_bytes(bytes[16..20].try_into().expect("4 bytes")) as usize;
    let h = u32::from_be_bytes(bytes[20..24].try_into().expect("4 bytes")) as usize;
    Ok((w, h))
}

fn inspect_jpeg_dimensions(bytes: &[u8]) -> Result<(usize, usize), VisionError> {
    let mut i = 2usize;
    while i + 3 < bytes.len() {
        while i < bytes.len() && bytes[i] != 0xFF {
            i += 1;
        }
        while i < bytes.len() && bytes[i] == 0xFF {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let marker = bytes[i];
        i += 1;
        if marker == 0x00 || marker == 0xD8 || marker == 0xD9 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        if i + 1 >= bytes.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([bytes[i], bytes[i + 1]]) as usize;
        if seg_len < 2 || i + seg_len > bytes.len() {
            return Err(VisionError::InvalidImage("corrupt JPEG segment".into()));
        }
        let is_sof = matches!(
            marker,
            0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF
        );
        if is_sof {
            if seg_len < 7 {
                return Err(VisionError::InvalidImage("truncated JPEG SOF".into()));
            }
            let h = u16::from_be_bytes([bytes[i + 3], bytes[i + 4]]) as usize;
            let w = u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]) as usize;
            return Ok((w, h));
        }
        i += seg_len;
    }
    Err(VisionError::InvalidImage("JPEG missing SOF marker".into()))
}

fn inspect_webp_dimensions(bytes: &[u8]) -> Result<(usize, usize), VisionError> {
    if bytes.len() < 30 {
        return Err(VisionError::InvalidImage("truncated WebP header".into()));
    }
    match &bytes[12..16] {
        b"VP8X" => {
            let w = 1
                + (bytes[24] as usize | ((bytes[25] as usize) << 8) | ((bytes[26] as usize) << 16));
            let h = 1
                + (bytes[27] as usize | ((bytes[28] as usize) << 8) | ((bytes[29] as usize) << 16));
            Ok((w, h))
        }
        b"VP8 " => {
            if bytes[23..26] != [0x9D, 0x01, 0x2A] {
                return Err(VisionError::InvalidImage("invalid VP8 keyframe".into()));
            }
            let w = (u16::from_le_bytes([bytes[26], bytes[27]]) & 0x3FFF) as usize;
            let h = (u16::from_le_bytes([bytes[28], bytes[29]]) & 0x3FFF) as usize;
            Ok((w, h))
        }
        b"VP8L" => {
            if bytes[20] != 0x2F {
                return Err(VisionError::InvalidImage("invalid VP8L signature".into()));
            }
            let bits = u32::from_le_bytes(bytes[21..25].try_into().expect("4 bytes"));
            let w = ((bits & 0x3FFF) + 1) as usize;
            let h = (((bits >> 14) & 0x3FFF) + 1) as usize;
            Ok((w, h))
        }
        _ => Err(VisionError::InvalidImage("unsupported WebP chunk".into())),
    }
}

// ---- PPM decoder ---------------------------------------------------------------------------------------

fn parse_ppm_header(bytes: &[u8]) -> Result<(usize, usize, usize, usize), VisionError> {
    let mut pos = 2usize;
    let mut tokens = [0usize; 3];
    for slot in &mut tokens {
        loop {
            while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if pos < bytes.len() && bytes[pos] == b'#' {
                while pos < bytes.len() && bytes[pos] != b'\n' {
                    pos += 1;
                }
                continue;
            }
            break;
        }
        let start = pos;
        while pos < bytes.len() && !bytes[pos].is_ascii_whitespace() && bytes[pos] != b'#' {
            pos += 1;
        }
        if start == pos {
            return Err(VisionError::InvalidImage("truncated PPM header".into()));
        }
        let s = std::str::from_utf8(&bytes[start..pos])
            .map_err(|_| VisionError::InvalidImage("non-UTF8 PPM header".into()))?;
        *slot = s
            .parse::<usize>()
            .map_err(|_| VisionError::InvalidImage(format!("invalid PPM header value '{s}'")))?;
    }
    if tokens[2] == 0 || tokens[2] > 255 {
        return Err(VisionError::InvalidImage(
            "PPM maxval must be in 1..=255".into(),
        ));
    }
    if pos >= bytes.len() || !bytes[pos].is_ascii_whitespace() {
        return Err(VisionError::InvalidImage(
            "missing whitespace after PPM maxval".into(),
        ));
    }
    Ok((tokens[0], tokens[1], tokens[2], pos + 1))
}

fn decode_ppm(bytes: &[u8]) -> Result<DecodedImage, VisionError> {
    let binary = bytes.starts_with(b"P6");
    let (width, height, maxval, data_start) = parse_ppm_header(bytes)?;
    validate_dimensions(width, height)?;
    let count = width * height * 3;
    let mut rgb = Vec::with_capacity(count);
    if binary {
        let payload = &bytes[data_start..];
        if payload.len() < count {
            return Err(VisionError::InvalidImage("truncated P6 PPM data".into()));
        }
        if maxval == 255 {
            rgb.extend_from_slice(&payload[..count]);
        } else {
            for &v in &payload[..count] {
                rgb.push(((u32::from(v) * 255 + (maxval as u32 / 2)) / maxval as u32) as u8);
            }
        }
    } else {
        let text = std::str::from_utf8(&bytes[data_start..])
            .map_err(|_| VisionError::InvalidImage("non-UTF8 P3 PPM data".into()))?;
        for tok in text.split_ascii_whitespace().take(count) {
            let v: usize = tok
                .parse()
                .map_err(|_| VisionError::InvalidImage("invalid P3 sample".into()))?;
            if v > maxval {
                return Err(VisionError::InvalidImage("P3 sample exceeds maxval".into()));
            }
            rgb.push(((v * 255 + maxval / 2) / maxval) as u8);
        }
        if rgb.len() != count {
            return Err(VisionError::InvalidImage("truncated P3 PPM data".into()));
        }
    }
    Ok(DecodedImage { width, height, rgb })
}

// ---- Pure-Rust PNG + zlib/DEFLATE decoder --------------------------------------------------------------

fn decode_png(bytes: &[u8], over_white: bool) -> Result<DecodedImage, VisionError> {
    let mut pos = 8usize;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut have_ihdr = false;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut trns: Vec<u8> = Vec::new();
    let mut idat = Vec::new();

    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().expect("4 bytes")) as usize;
        let kind = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(len)
            .ok_or_else(|| VisionError::InvalidImage("PNG chunk overflow".into()))?;
        if data_end + 4 > bytes.len() {
            return Err(VisionError::InvalidImage("truncated PNG chunk".into()));
        }
        let chunk = &bytes[data_start..data_end];
        match kind {
            b"IHDR" => {
                if chunk.len() != 13 {
                    return Err(VisionError::InvalidImage("invalid IHDR length".into()));
                }
                width = u32::from_be_bytes(chunk[0..4].try_into().expect("4")) as usize;
                height = u32::from_be_bytes(chunk[4..8].try_into().expect("4")) as usize;
                validate_dimensions(width, height)?;
                bit_depth = chunk[8];
                color_type = chunk[9];
                if chunk[10] != 0 || chunk[11] != 0 {
                    return Err(VisionError::InvalidImage(
                        "unsupported PNG compression/filter".into(),
                    ));
                }
                if chunk[12] != 0 {
                    return Err(VisionError::InvalidImage(
                        "interlaced PNG is not supported".into(),
                    ));
                }
                have_ihdr = true;
            }
            b"PLTE" => {
                if !chunk.len().is_multiple_of(3) {
                    return Err(VisionError::InvalidImage("invalid PLTE length".into()));
                }
                palette = chunk.as_chunks::<3>().0.to_vec();
            }
            b"tRNS" => {
                trns = chunk.to_vec();
            }
            b"IDAT" => {
                idat.extend_from_slice(chunk);
            }
            b"IEND" => break,
            _ => {}
        }
        pos = data_end + 4;
    }

    if !have_ihdr || idat.is_empty() {
        return Err(VisionError::InvalidImage("PNG missing IHDR or IDAT".into()));
    }

    let channels: usize = match color_type {
        0 => 1,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        _ => {
            return Err(VisionError::InvalidImage(
                "unsupported PNG color type".into(),
            ))
        }
    };
    if !matches!(bit_depth, 1 | 2 | 4 | 8 | 16)
        || (color_type == 3 && bit_depth == 16)
        || (matches!(color_type, 2 | 4 | 6) && bit_depth < 8)
    {
        return Err(VisionError::InvalidImage(
            "unsupported PNG bit depth".into(),
        ));
    }

    let bits_per_pixel = channels * usize::from(bit_depth);
    let row_bytes = (width * bits_per_pixel).div_ceil(8);
    let expected_raw = height * (1 + row_bytes);
    let raw = inflate_zlib(&idat, expected_raw)?;
    if raw.len() != expected_raw {
        return Err(VisionError::InvalidImage("PNG IDAT size mismatch".into()));
    }

    let bpp = bits_per_pixel.div_ceil(8);
    let mut prev = vec![0u8; row_bytes];
    let mut curr = vec![0u8; row_bytes];
    let mut rgb = Vec::with_capacity(width * height * 3);

    for r in 0..height {
        let scanline = &raw[r * (1 + row_bytes)..(r + 1) * (1 + row_bytes)];
        unfilter_scanline(scanline[0], &scanline[1..], &prev, &mut curr, bpp)?;
        decode_png_row(
            &curr, width, bit_depth, color_type, &palette, &trns, over_white, &mut rgb,
        )?;
        std::mem::swap(&mut prev, &mut curr);
    }

    Ok(DecodedImage { width, height, rgb })
}

fn unfilter_scanline(
    filter: u8,
    src: &[u8],
    prev: &[u8],
    dst: &mut [u8],
    bpp: usize,
) -> Result<(), VisionError> {
    match filter {
        0 => dst.copy_from_slice(src),
        1 => {
            for i in 0..src.len() {
                let left = if i >= bpp { dst[i - bpp] } else { 0 };
                dst[i] = src[i].wrapping_add(left);
            }
        }
        2 => {
            for i in 0..src.len() {
                dst[i] = src[i].wrapping_add(prev[i]);
            }
        }
        3 => {
            for i in 0..src.len() {
                let left = if i >= bpp { u16::from(dst[i - bpp]) } else { 0 };
                let up = u16::from(prev[i]);
                dst[i] = src[i].wrapping_add(((left + up) / 2) as u8);
            }
        }
        4 => {
            for i in 0..src.len() {
                let a = if i >= bpp { i32::from(dst[i - bpp]) } else { 0 };
                let b = i32::from(prev[i]);
                let c = if i >= bpp {
                    i32::from(prev[i - bpp])
                } else {
                    0
                };
                let p = a + b - c;
                let pa = (p - a).abs();
                let pb = (p - b).abs();
                let pc = (p - c).abs();
                let pred = if pa <= pb && pa <= pc {
                    a
                } else if pb <= pc {
                    b
                } else {
                    c
                };
                dst[i] = src[i].wrapping_add(pred as u8);
            }
        }
        _ => {
            return Err(VisionError::InvalidImage(format!(
                "unknown PNG filter {filter}"
            )))
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_png_row(
    row: &[u8],
    width: usize,
    bit_depth: u8,
    color_type: u8,
    palette: &[[u8; 3]],
    trns: &[u8],
    over_white: bool,
    out: &mut Vec<u8>,
) -> Result<(), VisionError> {
    match (color_type, bit_depth) {
        (0, 8) => {
            for &g in &row[..width] {
                out.extend_from_slice(&[g, g, g]);
            }
        }
        (0, 16) => {
            for c in row[..width * 2].as_chunks::<2>().0 {
                let g = c[0];
                out.extend_from_slice(&[g, g, g]);
            }
        }
        (0, 1 | 2 | 4) => {
            let max = (1u16 << bit_depth) - 1;
            let shift_base = 8 - bit_depth;
            let ppb = 8 / usize::from(bit_depth);
            for x in 0..width {
                let byte = row[x / ppb];
                let shift = shift_base - ((x % ppb) as u8) * bit_depth;
                let v = u16::from((byte >> shift) & (max as u8));
                let g = ((v * 255 + max / 2) / max) as u8;
                out.extend_from_slice(&[g, g, g]);
            }
        }
        (2, 8) => out.extend_from_slice(&row[..width * 3]),
        (2, 16) => {
            for px in row[..width * 6].as_chunks::<6>().0 {
                out.extend_from_slice(&[px[0], px[2], px[4]]);
            }
        }
        (3, 1 | 2 | 4 | 8) => {
            let mask = ((1u16 << bit_depth) - 1) as u8;
            let ppb = 8 / usize::from(bit_depth);
            let shift_base = 8 - bit_depth;
            for x in 0..width {
                let idx = if bit_depth == 8 {
                    row[x] as usize
                } else {
                    let shift = shift_base - ((x % ppb) as u8) * bit_depth;
                    ((row[x / ppb] >> shift) & mask) as usize
                };
                let rgb = *palette.get(idx).ok_or_else(|| {
                    VisionError::InvalidImage("PNG palette index out of bounds".into())
                })?;
                let alpha = trns.get(idx).copied().unwrap_or(255);
                if over_white && alpha < 255 {
                    out.push(composite_channel_over_white(rgb[0], alpha));
                    out.push(composite_channel_over_white(rgb[1], alpha));
                    out.push(composite_channel_over_white(rgb[2], alpha));
                } else {
                    out.extend_from_slice(&rgb);
                }
            }
        }
        (4, 8) => {
            for px in row[..width * 2].as_chunks::<2>().0 {
                let v = if over_white {
                    composite_channel_over_white(px[0], px[1])
                } else {
                    px[0]
                };
                out.extend_from_slice(&[v, v, v]);
            }
        }
        (4, 16) => {
            for px in row[..width * 4].as_chunks::<4>().0 {
                let v = if over_white {
                    composite_channel_over_white(px[0], px[2])
                } else {
                    px[0]
                };
                out.extend_from_slice(&[v, v, v]);
            }
        }
        (6, 8) => {
            for px in row[..width * 4].as_chunks::<4>().0 {
                if over_white {
                    out.push(composite_channel_over_white(px[0], px[3]));
                    out.push(composite_channel_over_white(px[1], px[3]));
                    out.push(composite_channel_over_white(px[2], px[3]));
                } else {
                    out.extend_from_slice(&px[..3]);
                }
            }
        }
        (6, 16) => {
            for px in row[..width * 8].as_chunks::<8>().0 {
                if over_white {
                    out.push(composite_channel_over_white(px[0], px[6]));
                    out.push(composite_channel_over_white(px[2], px[6]));
                    out.push(composite_channel_over_white(px[4], px[6]));
                } else {
                    out.extend_from_slice(&[px[0], px[2], px[4]]);
                }
            }
        }
        _ => {
            return Err(VisionError::InvalidImage(
                "unsupported PNG pixel format".into(),
            ))
        }
    }
    Ok(())
}

// ---- RFC 1950 zlib + RFC 1951 DEFLATE decompressor -----------------------------------------------------

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u32,
    bit_count: u8,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    fn ensure(&mut self, n: u8) -> Result<(), VisionError> {
        while self.bit_count < n {
            if self.byte_pos >= self.data.len() {
                return Err(VisionError::InvalidImage(
                    "unexpected EOF in DEFLATE stream".into(),
                ));
            }
            self.bit_buf |= u32::from(self.data[self.byte_pos]) << self.bit_count;
            self.byte_pos += 1;
            self.bit_count += 8;
        }
        Ok(())
    }

    fn read_bits(&mut self, n: u8) -> Result<u32, VisionError> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure(n)?;
        let val = self.bit_buf & ((1u32 << n) - 1);
        self.bit_buf >>= n;
        self.bit_count -= n;
        Ok(val)
    }

    fn align_to_byte(&mut self) {
        let drop = self.bit_count % 8;
        self.bit_buf >>= drop;
        self.bit_count -= drop;
    }

    fn read_aligned_bytes(&mut self, n: usize) -> Result<&'a [u8], VisionError> {
        self.align_to_byte();
        let buffered_bytes = usize::from(self.bit_count / 8);
        self.byte_pos -= buffered_bytes;
        self.bit_buf = 0;
        self.bit_count = 0;
        let end = self
            .byte_pos
            .checked_add(n)
            .ok_or_else(|| VisionError::InvalidImage("DEFLATE length overflow".into()))?;
        if end > self.data.len() {
            return Err(VisionError::InvalidImage(
                "truncated stored DEFLATE block".into(),
            ));
        }
        let slice = &self.data[self.byte_pos..end];
        self.byte_pos = end;
        Ok(slice)
    }
}

struct HuffmanTree {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffmanTree {
    fn from_lengths(lengths: &[u8]) -> Result<Self, VisionError> {
        let mut counts = [0u16; 16];
        for &len in lengths {
            if len > 15 {
                return Err(VisionError::InvalidImage("DEFLATE code length > 15".into()));
            }
            if len > 0 {
                counts[len as usize] += 1;
            }
        }
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for bits in 1..=15 {
            offsets[bits] = total;
            total += counts[bits];
        }
        let mut symbols = vec![0u16; total as usize];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = offsets[len as usize] as usize;
                offsets[len as usize] += 1;
                symbols[idx] = sym as u16;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, reader: &mut BitReader<'_>) -> Result<u16, VisionError> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..=15 {
            code |= reader.read_bits(1)? as i32;
            let count = i32::from(self.counts[len]);
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(VisionError::InvalidImage(
            "invalid Huffman code in DEFLATE".into(),
        ))
    }
}

fn fixed_trees() -> (HuffmanTree, HuffmanTree) {
    let mut lit_len = [0u8; 288];
    lit_len[..144].fill(8);
    lit_len[144..256].fill(9);
    lit_len[256..280].fill(7);
    lit_len[280..288].fill(8);
    let dist = [5u8; 32];
    (
        HuffmanTree::from_lengths(&lit_len).expect("valid fixed tree"),
        HuffmanTree::from_lengths(&dist).expect("valid fixed dist tree"),
    )
}

fn inflate_zlib(data: &[u8], expected_len: usize) -> Result<Vec<u8>, VisionError> {
    if data.len() < 6 {
        return Err(VisionError::InvalidImage("truncated zlib stream".into()));
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0F) != 8 || !((u16::from(cmf) * 256 + u16::from(flg)).is_multiple_of(31)) {
        return Err(VisionError::InvalidImage("invalid zlib header".into()));
    }
    let mut offset = 2usize;
    if (flg & 0x20) != 0 {
        offset += 4;
    }
    if offset + 4 > data.len() {
        return Err(VisionError::InvalidImage("truncated zlib body".into()));
    }
    let mut reader = BitReader::new(&data[offset..data.len() - 4]);
    let mut out = Vec::with_capacity(expected_len);

    loop {
        let bfinal = reader.read_bits(1)?;
        let btype = reader.read_bits(2)?;
        match btype {
            0 => {
                let hdr = reader.read_aligned_bytes(4)?;
                let len = u16::from_le_bytes([hdr[0], hdr[1]]);
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]);
                if len != !nlen {
                    return Err(VisionError::InvalidImage(
                        "corrupt stored DEFLATE block".into(),
                    ));
                }
                let block = reader.read_aligned_bytes(len as usize)?;
                out.extend_from_slice(block);
            }
            1 | 2 => {
                let (lit_tree, dist_tree) = if btype == 1 {
                    fixed_trees()
                } else {
                    read_dynamic_trees(&mut reader)?
                };
                inflate_huffman(&mut reader, &lit_tree, &dist_tree, &mut out, expected_len)?;
            }
            _ => {
                return Err(VisionError::InvalidImage(
                    "reserved DEFLATE block type".into(),
                ))
            }
        }
        if out.len() > expected_len + 1024 {
            return Err(VisionError::InvalidImage(
                "PNG decompressed past expected size".into(),
            ));
        }
        if bfinal == 1 {
            break;
        }
    }

    let expected_adler = u32::from_be_bytes(data[data.len() - 4..].try_into().expect("4 bytes"));
    if adler32(&out) != expected_adler {
        return Err(VisionError::InvalidImage(
            "zlib Adler-32 checksum mismatch".into(),
        ));
    }
    Ok(out)
}

fn read_dynamic_trees(
    reader: &mut BitReader<'_>,
) -> Result<(HuffmanTree, HuffmanTree), VisionError> {
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let hlit = reader.read_bits(5)? as usize + 257;
    let hdist = reader.read_bits(5)? as usize + 1;
    let hclen = reader.read_bits(4)? as usize + 4;
    let mut cl_lengths = [0u8; 19];
    for &idx in &CL_ORDER[..hclen] {
        cl_lengths[idx] = reader.read_bits(3)? as u8;
    }
    let cl_tree = HuffmanTree::from_lengths(&cl_lengths)?;
    let total = hlit + hdist;
    let mut lengths = Vec::with_capacity(total);
    while lengths.len() < total {
        let sym = cl_tree.decode(reader)?;
        match sym {
            0..=15 => lengths.push(sym as u8),
            16 => {
                let prev = *lengths.last().ok_or_else(|| {
                    VisionError::InvalidImage("DEFLATE repeat with no previous".into())
                })?;
                let rep = reader.read_bits(2)? as usize + 3;
                lengths.extend(std::iter::repeat_n(prev, rep));
            }
            17 => {
                let rep = reader.read_bits(3)? as usize + 3;
                lengths.extend(std::iter::repeat_n(0, rep));
            }
            18 => {
                let rep = reader.read_bits(7)? as usize + 11;
                lengths.extend(std::iter::repeat_n(0, rep));
            }
            _ => {
                return Err(VisionError::InvalidImage(
                    "invalid DEFLATE code length symbol".into(),
                ))
            }
        }
    }
    if lengths.len() != total {
        return Err(VisionError::InvalidImage(
            "DEFLATE code lengths overshoot".into(),
        ));
    }
    Ok((
        HuffmanTree::from_lengths(&lengths[..hlit])?,
        HuffmanTree::from_lengths(&lengths[hlit..])?,
    ))
}

fn inflate_huffman(
    reader: &mut BitReader<'_>,
    lit_tree: &HuffmanTree,
    dist_tree: &HuffmanTree,
    out: &mut Vec<u8>,
    max_len: usize,
) -> Result<(), VisionError> {
    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];

    loop {
        let sym = lit_tree.decode(reader)?;
        match sym {
            0..=255 => out.push(sym as u8),
            256 => return Ok(()),
            257..=285 => {
                let idx = (sym - 257) as usize;
                let len = usize::from(LEN_BASE[idx]) + reader.read_bits(LEN_EXTRA[idx])? as usize;
                let d_sym = dist_tree.decode(reader)? as usize;
                if d_sym >= 30 {
                    return Err(VisionError::InvalidImage(
                        "invalid DEFLATE distance symbol".into(),
                    ));
                }
                let dist =
                    usize::from(DIST_BASE[d_sym]) + reader.read_bits(DIST_EXTRA[d_sym])? as usize;
                if dist == 0 || dist > out.len() {
                    return Err(VisionError::InvalidImage(
                        "invalid DEFLATE back-reference".into(),
                    ));
                }
                for _ in 0..len {
                    let b = out[out.len() - dist];
                    out.push(b);
                }
            }
            _ => {
                return Err(VisionError::InvalidImage(
                    "invalid DEFLATE literal symbol".into(),
                ))
            }
        }
        if out.len() > max_len + 1024 {
            return Err(VisionError::InvalidImage(
                "PNG decompressed past expected size".into(),
            ));
        }
    }
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut a = 1u32;
    let mut b = 0u32;
    for &byte in data {
        a = (a + u32::from(byte)) % MOD;
        b = (b + a) % MOD;
    }
    (b << 16) | a
}

// ---- Resampling (`resample.py` & `image_input.py`) -----------------------------------------------------

/// Resizes packed 8-bit RGB `[src_h, src_w, 3]` to `[dst_h, dst_w, 3]`.
pub fn resize_rgb(
    rgb: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    mode: ResizeMode,
) -> Result<Vec<u8>, VisionError> {
    validate_dimensions(src_w, src_h)?;
    validate_dimensions(dst_w, dst_h)?;
    if rgb.len() != src_w * src_h * 3 {
        return Err(VisionError::InvalidImage("RGB buffer size mismatch".into()));
    }
    if src_w == dst_w && src_h == dst_h {
        return Ok(rgb.to_vec());
    }
    match mode {
        ResizeMode::Bicubic => Ok(resize_torchvision(
            rgb,
            src_w,
            src_h,
            dst_w,
            dst_h,
            FilterKind::Bicubic,
        )),
        ResizeMode::Lanczos => Ok(resize_torchvision(
            rgb,
            src_w,
            src_h,
            dst_w,
            dst_h,
            FilterKind::Lanczos,
        )),
        ResizeMode::Bilinear => Ok(resize_torchvision(
            rgb,
            src_w,
            src_h,
            dst_w,
            dst_h,
            FilterKind::Bilinear,
        )),
        ResizeMode::Area => {
            let f = resize_opencv_area_f32(rgb, src_w, src_h, dst_w, dst_h);
            Ok(f.into_iter()
                .map(|v| v.round_ties_even().clamp(0.0, 255.0) as u8)
                .collect())
        }
        ResizeMode::PadGray => Ok(pad_gray_rgb(rgb, src_w, src_h, dst_w, dst_h)),
    }
}

#[derive(Clone, Copy)]
enum FilterKind {
    Bicubic,
    Bilinear,
    Lanczos,
}

impl FilterKind {
    fn reach(self) -> f64 {
        match self {
            Self::Bilinear => 1.0,
            Self::Bicubic => 2.0,
            Self::Lanczos => 3.0,
        }
    }

    fn eval(self, x: f64) -> f64 {
        let ax = x.abs();
        match self {
            Self::Bilinear => (1.0 - ax).max(0.0),
            Self::Bicubic => {
                let a = -0.5;
                if ax < 1.0 {
                    ((a + 2.0) * ax - (a + 3.0)) * ax * ax + 1.0
                } else if ax < 2.0 {
                    (((ax - 5.0) * ax + 8.0) * ax - 4.0) * a
                } else {
                    0.0
                }
            }
            Self::Lanczos => {
                if ax >= 3.0 {
                    0.0
                } else {
                    sinc(ax) * sinc(ax / 3.0)
                }
            }
        }
    }
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    }
}

fn build_fixed_filter_table(
    src_len: usize,
    dst_len: usize,
    kind: FilterKind,
) -> (u32, Vec<(usize, Vec<i32>)>) {
    let reach = kind.reach();
    let scale = src_len as f64 / dst_len as f64;
    let wide = scale.max(1.0);

    let mut rows = Vec::with_capacity(dst_len);
    let mut max_w = 0.0f64;

    for i in 0..dst_len {
        let center = scale * (i as f64 + 0.5);
        let first = (center - reach * wide + 0.5).max(0.0) as usize;
        let last = ((center + reach * wide + 0.5) as usize).min(src_len);
        let mut weights = Vec::with_capacity(last.saturating_sub(first));
        let mut sum = 0.0f64;
        for at in first..last {
            let w = kind.eval((at as f64 - center + 0.5) / wide);
            sum += w;
            weights.push(w);
        }
        if sum.abs() > 1e-12 {
            for w in &mut weights {
                *w /= sum;
                if *w > max_w {
                    max_w = *w;
                }
            }
        }
        rows.push((first, weights));
    }

    let mut bits = 22u32;
    for b in 1u32..=22 {
        if (0.5 + max_w * ((1u64 << (b + 1)) as f64)) as i64 >= (1i64 << 15) {
            bits = b;
            break;
        }
    }
    let scale_i = (1u64 << bits) as f64;
    let quantized = rows
        .into_iter()
        .map(|(first, ws)| {
            let q: Vec<i32> = ws
                .into_iter()
                .map(|w| {
                    let adj = if w < 0.0 { -0.5 } else { 0.5 };
                    (w * scale_i + adj).trunc() as i32
                })
                .collect();
            (first, q)
        })
        .collect();
    (bits, quantized)
}

fn resize_torchvision(
    rgb: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    kind: FilterKind,
) -> Vec<u8> {
    // Horizontal pass first (matching `resample.py`).
    let horiz = if src_w == dst_w {
        rgb.to_vec()
    } else {
        let (bits, table) = build_fixed_filter_table(src_w, dst_w, kind);
        let half = 1i32 << (bits - 1);
        let mut out = vec![0u8; src_h * dst_w * 3];
        for y in 0..src_h {
            let in_row = &rgb[y * src_w * 3..(y + 1) * src_w * 3];
            let out_row = &mut out[y * dst_w * 3..(y + 1) * dst_w * 3];
            for (x, (first, ws)) in table.iter().enumerate() {
                let mut acc = [half; 3];
                for (k, &w) in ws.iter().enumerate() {
                    if w == 0 {
                        continue;
                    }
                    let px = &in_row[(first + k) * 3..(first + k + 1) * 3];
                    acc[0] += w * i32::from(px[0]);
                    acc[1] += w * i32::from(px[1]);
                    acc[2] += w * i32::from(px[2]);
                }
                out_row[x * 3] = (acc[0] >> bits).clamp(0, 255) as u8;
                out_row[x * 3 + 1] = (acc[1] >> bits).clamp(0, 255) as u8;
                out_row[x * 3 + 2] = (acc[2] >> bits).clamp(0, 255) as u8;
            }
        }
        out
    };

    if src_h == dst_h {
        return horiz;
    }

    let (bits, table) = build_fixed_filter_table(src_h, dst_h, kind);
    let half = 1i32 << (bits - 1);
    let row_len = dst_w * 3;
    let mut out = vec![0u8; dst_h * row_len];
    for (y, (first, ws)) in table.iter().enumerate() {
        let out_row = &mut out[y * row_len..(y + 1) * row_len];
        for x in 0..row_len {
            let mut acc = half;
            for (k, &w) in ws.iter().enumerate() {
                if w != 0 {
                    acc += w * i32::from(horiz[(first + k) * row_len + x]);
                }
            }
            out_row[x] = (acc >> bits).clamp(0, 255) as u8;
        }
    }
    out
}

/// Exact port of `resample.py` `opencv(x, height, width)` (`cv2.INTER_AREA`) in FP32 `[0, 255]`.
pub fn resize_opencv_area_f32(
    rgb: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    if src_w == dst_w && src_h == dst_h {
        return rgb.iter().map(|&v| f32::from(v)).collect();
    }
    let src_f32: Vec<f32> = rgb.iter().map(|&v| f32::from(v)).collect();

    if src_h < dst_h || src_w < dst_w {
        let horiz = area_between_h(&src_f32, src_w, src_h, dst_w);
        return area_between_v(&horiz, dst_w, src_h, dst_h);
    }
    if src_h.is_multiple_of(dst_h) && src_w.is_multiple_of(dst_w) {
        let sy = src_h / dst_h;
        let sx = src_w / dst_w;
        let inv = 1.0f32 / (sy * sx) as f32;
        let mut out = vec![0.0f32; dst_h * dst_w * 3];
        for y in 0..dst_h {
            for x in 0..dst_w {
                let mut sum = [0.0f32; 3];
                for dy in 0..sy {
                    for dx in 0..sx {
                        let idx = ((y * sy + dy) * src_w + (x * sx + dx)) * 3;
                        sum[0] += src_f32[idx];
                        sum[1] += src_f32[idx + 1];
                        sum[2] += src_f32[idx + 2];
                    }
                }
                let o = (y * dst_w + x) * 3;
                out[o] = sum[0] * inv;
                out[o + 1] = sum[1] * inv;
                out[o + 2] = sum[2] * inv;
            }
        }
        return out;
    }

    let horiz = area_averaged_h(&src_f32, src_w, src_h, dst_w);
    area_averaged_v(&horiz, dst_w, src_h, dst_h)
}

fn area_shares(n: usize, m: usize) -> Vec<Vec<(usize, f32)>> {
    let scale = 1.0f64 / (m as f64 / n as f64);
    let mut table = Vec::with_capacity(m);
    for i in 0..m {
        let start = i as f64 * scale;
        let end = start + scale;
        let cell = scale.min(n as f64 - start);
        let last = (end.floor() as usize).min(n - 1);
        let first = (start.ceil() as usize).min(last);
        let mut row = Vec::new();
        if (first as f64) - start > 1e-3 && first > 0 {
            row.push((first - 1, ((first as f64 - start) / cell) as f32));
        }
        for s in first..last {
            row.push((s, (1.0 / cell) as f32));
        }
        if end - (last as f64) > 1e-3 {
            row.push((last, ((end - last as f64).min(1.0).min(cell) / cell) as f32));
        }
        table.push(row);
    }
    table
}

fn area_averaged_h(src: &[f32], src_w: usize, src_h: usize, dst_w: usize) -> Vec<f32> {
    if src_w == dst_w {
        return src.to_vec();
    }
    let shares = area_shares(src_w, dst_w);
    let mut out = vec![0.0f32; src_h * dst_w * 3];
    for y in 0..src_h {
        let in_row = &src[y * src_w * 3..(y + 1) * src_w * 3];
        let out_row = &mut out[y * dst_w * 3..(y + 1) * dst_w * 3];
        for (x, row_shares) in shares.iter().enumerate() {
            let mut sum = [0.0f32; 3];
            for &(s, share) in row_shares {
                sum[0] += in_row[s * 3] * share;
                sum[1] += in_row[s * 3 + 1] * share;
                sum[2] += in_row[s * 3 + 2] * share;
            }
            out_row[x * 3] = sum[0];
            out_row[x * 3 + 1] = sum[1];
            out_row[x * 3 + 2] = sum[2];
        }
    }
    out
}

fn area_averaged_v(src: &[f32], w: usize, src_h: usize, dst_h: usize) -> Vec<f32> {
    if src_h == dst_h {
        return src.to_vec();
    }
    let shares = area_shares(src_h, dst_h);
    let row_len = w * 3;
    let mut out = vec![0.0f32; dst_h * row_len];
    for (y, row_shares) in shares.iter().enumerate() {
        let out_row = &mut out[y * row_len..(y + 1) * row_len];
        for &(s, share) in row_shares {
            let in_row = &src[s * row_len..(s + 1) * row_len];
            for x in 0..row_len {
                out_row[x] += in_row[x] * share;
            }
        }
    }
    out
}

fn between_weights(n: usize, m: usize) -> Vec<(usize, usize, f32)> {
    let back = m as f64 / n as f64;
    (0..m)
        .map(|at| {
            let raw_src = ((at as f64) * (1.0 / back)).floor() as usize;
            let raw_part = ((at + 1) as f64 - (raw_src + 1) as f64 * back) as f32;
            let part = if raw_part <= 0.0 || raw_src >= n - 1 {
                0.0
            } else {
                raw_part - raw_part.floor()
            };
            let s0 = raw_src.min(n - 1);
            let s1 = (s0 + 1).min(n - 1);
            (s0, s1, part)
        })
        .collect()
}

fn area_between_h(src: &[f32], src_w: usize, src_h: usize, dst_w: usize) -> Vec<f32> {
    if src_w == dst_w {
        return src.to_vec();
    }
    let weights = between_weights(src_w, dst_w);
    let mut out = vec![0.0f32; src_h * dst_w * 3];
    for y in 0..src_h {
        let in_row = &src[y * src_w * 3..(y + 1) * src_w * 3];
        let out_row = &mut out[y * dst_w * 3..(y + 1) * dst_w * 3];
        for (x, &(s0, s1, part)) in weights.iter().enumerate() {
            let w0 = 1.0 - part;
            for c in 0..3 {
                out_row[x * 3 + c] = in_row[s0 * 3 + c] * w0 + in_row[s1 * 3 + c] * part;
            }
        }
    }
    out
}

fn area_between_v(src: &[f32], w: usize, src_h: usize, dst_h: usize) -> Vec<f32> {
    if src_h == dst_h {
        return src.to_vec();
    }
    let weights = between_weights(src_h, dst_h);
    let row_len = w * 3;
    let mut out = vec![0.0f32; dst_h * row_len];
    for (y, &(s0, s1, part)) in weights.iter().enumerate() {
        let w0 = 1.0 - part;
        let r0 = &src[s0 * row_len..(s0 + 1) * row_len];
        let r1 = &src[s1 * row_len..(s1 + 1) * row_len];
        let out_row = &mut out[y * row_len..(y + 1) * row_len];
        for x in 0..row_len {
            out_row[x] = r0[x] * w0 + r1[x] * part;
        }
    }
    out
}

/// DeepSeek V4.1 aspect-preserving resize + `(127, 127, 127)` gray padding (`ImageOps.pad`).
fn pad_gray_rgb(rgb: &[u8], src_w: usize, src_h: usize, dst_w: usize, dst_h: usize) -> Vec<u8> {
    let scale = (dst_w as f64 / src_w as f64).min(dst_h as f64 / src_h as f64);
    let fit_w = ((src_w as f64 * scale).round_ties_even() as usize).clamp(1, dst_w);
    let fit_h = ((src_h as f64 * scale).round_ties_even() as usize).clamp(1, dst_h);
    let fitted = if fit_w == src_w && fit_h == src_h {
        rgb.to_vec()
    } else {
        resize_torchvision(rgb, src_w, src_h, fit_w, fit_h, FilterKind::Bicubic)
    };
    let mut canvas = vec![127u8; dst_w * dst_h * 3];
    let offset_x = (dst_w - fit_w) / 2;
    let offset_y = (dst_h - fit_h) / 2;
    for y in 0..fit_h {
        let src_row = &fitted[y * fit_w * 3..(y + 1) * fit_w * 3];
        let dst_idx = ((offset_y + y) * dst_w + offset_x) * 3;
        canvas[dst_idx..dst_idx + fit_w * 3].copy_from_slice(src_row);
    }
    canvas
}

// ---- BF16 patch packing --------------------------------------------------------------------------------

/// Rounds an `f32` to IEEE BFloat16 bits (round-to-nearest-even, NaN-safe; matches `images.py`).
#[inline]
pub fn f32_to_bf16(x: f32) -> u16 {
    let u = x.to_bits();
    if (u & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((u >> 16) | 0x0040) as u16;
    }
    ((u.wrapping_add(0x7FFF).wrapping_add((u >> 16) & 1)) >> 16) as u16
}

fn validate_patch_args(
    len: usize,
    width: usize,
    height: usize,
    patch_size: usize,
    std: [f32; 3],
) -> Result<(), VisionError> {
    if width == 0 || height == 0 || patch_size == 0 {
        return Err(VisionError::InvalidPatchParams(
            "width, height, and patch_size must be positive".into(),
        ));
    }
    if !width.is_multiple_of(patch_size) || !height.is_multiple_of(patch_size) {
        return Err(VisionError::InvalidPatchParams(format!(
            "{width}x{height} is not divisible by patch_size {patch_size}"
        )));
    }
    let expected = width * height * 3;
    if len != expected {
        return Err(VisionError::InvalidPatchParams(format!(
            "expected {expected} RGB elements, got {len}"
        )));
    }
    if std.iter().any(|&s| !s.is_finite() || s == 0.0) {
        return Err(VisionError::InvalidPatchParams(
            "std must be finite and non-zero".into(),
        ));
    }
    Ok(())
}

/// Packs normalized RGB `[height, width, 3]` into BF16 patches `[num_patches, 3, patch_size, patch_size]`
/// in row-major patch reading order (`native/patches.cpp` `rapid_patches`).
pub fn pack_rgb_to_bf16_patches(
    rgb: &[u8],
    width: usize,
    height: usize,
    patch_size: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<Vec<u16>, VisionError> {
    validate_patch_args(rgb.len(), width, height, patch_size, std)?;
    let patch_rows = height / patch_size;
    let patch_cols = width / patch_size;
    let patch_elems = 3 * patch_size * patch_size;
    let mut out = vec![0u16; patch_rows * patch_cols * patch_elems];

    let mut lut = [[0u16; 256]; 3];
    for c in 0..3 {
        let m = mean[c];
        let inv_s = 1.0f32 / std[c];
        for (v, slot) in lut[c].iter_mut().enumerate() {
            *slot = f32_to_bf16(((v as f32 / 255.0) - m) * inv_s);
        }
    }

    for pr in 0..patch_rows {
        for pc in 0..patch_cols {
            let patch_base = (pr * patch_cols + pc) * patch_elems;
            for py in 0..patch_size {
                let img_y = pr * patch_size + py;
                for px in 0..patch_size {
                    let img_x = pc * patch_size + px;
                    let src = (img_y * width + img_x) * 3;
                    for c in 0..3 {
                        let dst = patch_base + (c * patch_size + py) * patch_size + px;
                        out[dst] = lut[c][rgb[src + c] as usize];
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Same as [`pack_rgb_to_bf16_patches`] for FP32 `[0, 255]` pixel values (used by Mistral 5 after
/// `INTER_AREA` FP32 scaling, rounding to BF16 only once after normalization).
pub fn pack_f32_to_bf16_patches(
    rgb_f32: &[f32],
    width: usize,
    height: usize,
    patch_size: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<Vec<u16>, VisionError> {
    validate_patch_args(rgb_f32.len(), width, height, patch_size, std)?;
    let patch_rows = height / patch_size;
    let patch_cols = width / patch_size;
    let patch_elems = 3 * patch_size * patch_size;
    let mut out = vec![0u16; patch_rows * patch_cols * patch_elems];

    for pr in 0..patch_rows {
        for pc in 0..patch_cols {
            let patch_base = (pr * patch_cols + pc) * patch_elems;
            for py in 0..patch_size {
                let img_y = pr * patch_size + py;
                for px in 0..patch_size {
                    let img_x = pc * patch_size + px;
                    let src = (img_y * width + img_x) * 3;
                    for c in 0..3 {
                        let norm = (rgb_f32[src + c] / 255.0 - mean[c]) / std[c];
                        let dst = patch_base + (c * patch_size + py) * patch_size + px;
                        out[dst] = f32_to_bf16(norm);
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Result of end-to-end preprocessing for an encoded image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreprocessedImage {
    pub geometry: ImageGeometry,
    pub bf16_patches: Vec<u16>,
}

/// Decodes an image payload (PPM/PNG), plans its grid, resizes/pads it, and packs BF16 patches.
pub fn preprocess_image(bytes: &[u8], spec: &ImageSpec) -> Result<PreprocessedImage, VisionError> {
    let decoded = decode_image(bytes, spec.composite_over_white)?;
    preprocess_decoded(&decoded, spec)
}

/// Plans grid, resizes/pads, and packs BF16 patches from an already-decoded [`DecodedImage`].
pub fn preprocess_decoded(
    decoded: &DecodedImage,
    spec: &ImageSpec,
) -> Result<PreprocessedImage, VisionError> {
    let geometry = plan_image_grid(decoded.width, decoded.height, spec)?;
    let bf16_patches = if spec.resize_mode == ResizeMode::Area {
        let scaled = resize_opencv_area_f32(
            &decoded.rgb,
            decoded.width,
            decoded.height,
            geometry.resized_width,
            geometry.resized_height,
        );
        pack_f32_to_bf16_patches(
            &scaled,
            geometry.resized_width,
            geometry.resized_height,
            spec.patch_size,
            spec.mean,
            spec.std,
        )?
    } else {
        let mode = match (spec.family, spec.max_wh_ratio) {
            (ModelFamily::DeepSeekV41, Some(r))
                if (decoded.width as f64) >= r * (decoded.height as f64) =>
            {
                ResizeMode::Bicubic
            }
            _ => spec.resize_mode,
        };
        let scaled = resize_rgb(
            &decoded.rgb,
            decoded.width,
            decoded.height,
            geometry.resized_width,
            geometry.resized_height,
            mode,
        )?;
        pack_rgb_to_bf16_patches(
            &scaled,
            geometry.resized_width,
            geometry.resized_height,
            spec.patch_size,
            spec.mean,
            spec.std,
        )?
    };
    Ok(PreprocessedImage {
        geometry,
        bf16_patches,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn specs_match_model_families() {
        let qwen = ImageSpec::for_family(ModelFamily::Qwen4);
        assert_eq!((qwen.patch_size, qwen.merge_size), (16, 2));
        assert_eq!((qwen.min_pixels, qwen.max_tokens), (65_536, 16_384));

        let glimmer = ImageSpec::for_family(ModelFamily::Glimmer);
        assert_eq!((glimmer.patch_size, glimmer.merge_size), (14, 2));
        assert_eq!(glimmer.marks, Some((Some(200_080), None, Some(200_081))));

        let mistral = ImageSpec::for_family(ModelFamily::Mistral5);
        assert_eq!(
            (mistral.patch_size, mistral.merge_size, mistral.max_side),
            (14, 2, Some(1540))
        );
        assert_eq!(mistral.marks, Some((None, Some(12), Some(13))));

        let ds = ImageSpec::for_family(ModelFamily::DeepSeekV41);
        assert_eq!(
            (ds.patch_size, ds.merge_size, ds.min_pixels, ds.max_tokens),
            (14, 3, 295_936, 1024)
        );
        assert_eq!(ds.marks, None);
    }

    #[test]
    fn grid_planning_matches_images_py_across_all_families() {
        // DeepSeek V4.1: 140x98 -> 7x10 patches (98x140 after min_pixels upscale? Wait: 544x544 min_pixels)
        // Test exact 546x546 (exact 13x13 cells = 39x39 patches, >= 295936 min_pixels).
        let ds = ImageSpec::deepseek_v41();
        let g = plan_image_grid(546, 546, &ds).unwrap();
        assert_eq!((g.patch_rows, g.patch_cols), (39, 39));
        assert_eq!((g.cell_rows, g.cell_cols), (13, 13));
        assert_eq!(g.grid, (1, 39, 39));
        assert_eq!(g.encoder_tokens, 13 * (13 + 1) + 2);
        assert_eq!(g.prompt_tokens, g.encoder_tokens);
        assert_eq!(g.patch_coords.len(), 39 * 39);
        assert_eq!(g.patch_coords[0], (0, 0));
        assert_eq!(*g.patch_coords.last().unwrap(), (38, 38));

        let kinds = g.token_kinds(&ds);
        assert_eq!(kinds[0], ImageTokenKind::Start);
        assert_eq!(kinds[14], ImageTokenKind::Newline);
        assert_eq!(*kinds.last().unwrap(), ImageTokenKind::End);

        // Tiny DeepSeek image upscales to >= min_pixels and respects max_tokens.
        let tiny_ds = plan_image_grid(1, 1, &ds).unwrap();
        assert!(tiny_ds.resized_width * tiny_ds.resized_height >= ds.min_pixels);
        assert!(tiny_ds.encoder_tokens <= ds.max_tokens);

        // Extreme DeepSeek image caps within max_tokens = 1024.
        let huge_ds = plan_image_grid(4700, 3700, &ds).unwrap();
        assert!(huge_ds.encoder_tokens <= ds.max_tokens);

        // Qwen4: 640x480 -> cells 15x20 -> patches 30x40; rejects > 200x aspect ratio.
        let qwen = ImageSpec::qwen4();
        let gq = plan_image_grid(640, 480, &qwen).unwrap();
        assert_eq!((gq.patch_rows, gq.patch_cols), (30, 40));
        assert_eq!(gq.encoder_tokens, 15 * 20);
        assert_eq!(gq.expand_ids(300_000, &qwen).len(), 300);
        assert!(plan_image_grid(4000, 7, &qwen).is_err());

        // Mistral 5: 3080x56 shrinks by 2x to 1540x28 -> 55x1 cells = 110x2 patches.
        let mistral = ImageSpec::mistral5();
        let gm = plan_image_grid(3080, 56, &mistral).unwrap();
        assert_eq!((gm.patch_rows, gm.patch_cols), (2, 110));
        assert_eq!((gm.cell_rows, gm.cell_cols), (1, 55));
        assert_eq!(gm.expand_ids(500_000, &mistral).last().copied(), Some(13));
        // 56x3080 -> 2 rows of 1 cell: [base, 12, base+1, 13]
        let gm_tall = plan_image_grid(56, 3080, &mistral).unwrap();
        assert_eq!((gm_tall.cell_rows, gm_tall.cell_cols), (55, 1));
        let ids_tall = gm_tall.expand_ids(500_000, &mistral);
        assert_eq!(ids_tall.len(), 55 * 2);
        assert_eq!(ids_tall[1], 12);
        assert_eq!(*ids_tall.last().unwrap(), 13);

        // Muse Glimmer 1.5: wraps with <|image_start|> (200080) and <|image_end|> (200081).
        let muse = ImageSpec::muse_glimmer();
        let gmu = plan_image_grid(560, 840, &muse).unwrap();
        assert_eq!((gmu.cell_rows, gmu.cell_cols), (30, 20));
        let muse_ids = gmu.expand_ids(250_000, &muse);
        assert_eq!(muse_ids[0], 200_080);
        assert_eq!(*muse_ids.last().unwrap(), 200_081);
        assert_eq!(muse_ids.len(), 602);
    }

    #[test]
    fn expand_prompt_images_replaces_placeholders_and_rejects_trailing_image() {
        let mistral = ImageSpec::mistral5();
        let gm = plan_image_grid(56, 28, &mistral).unwrap(); // 1x2 cells
        let ids = vec![1, mistral.image_token_id, 2];
        let expanded =
            expand_prompt_images(&ids, mistral.image_token_id, &[(100_000, &gm)], &mistral)
                .unwrap();
        assert_eq!(expanded, vec![1, 100_000, 100_001, 13, 2]);

        let trailing = vec![1, mistral.image_token_id];
        assert!(expand_prompt_images(
            &trailing,
            mistral.image_token_id,
            &[(100_000, &gm)],
            &mistral
        )
        .is_err());
    }

    #[test]
    fn data_uri_parsing_and_validation() {
        let payload = b"P6\n1 1\n255\n\x01\x02\x03";
        let uri = format!(
            "data:image/x-portable-pixmap;base64,{}",
            BASE64.encode(payload)
        );
        let parsed = parse_data_uri(&uri).unwrap();
        assert_eq!(parsed.mime_type, "image/x-portable-pixmap");
        assert_eq!(parsed.bytes, payload);

        assert!(parse_data_uri("data:image/png,notbase64").is_err());
        assert!(parse_data_uri("data:text/plain;base64,SGVsbG8=").is_err());
        assert!(parse_data_uri("data:image/png;base64,!!!").is_err());
    }

    #[test]
    fn ppm_and_png_pure_rust_decoding_and_alpha_compositing() {
        // P6 binary PPM
        let ppm = b"P6\n# comment\n2 1\n255\n\x10\x20\x30\x40\x50\x60";
        let dec = decode_image(ppm, true).unwrap();
        assert_eq!((dec.width, dec.height), (2, 1));
        assert_eq!(dec.rgb, vec![0x10, 0x20, 0x30, 0x40, 0x50, 0x60]);

        // P3 ASCII PPM with maxval 15
        let p3 = b"P3\n1 1\n15\n15 0 5\n";
        let dec3 = decode_image(p3, true).unwrap();
        assert_eq!(dec3.rgb, vec![255, 0, 85]);

        // Minimal 2x1 RGBA PNG with Sub filter + zlib stored block
        let raw_scanlines = [
            // row 0: filter=1 (Sub), px0=(100, 0, 0, 255), px1_raw=(0, 0, 0, 0) -> px1=(100, 0, 0, 255)
            1, 100, 0, 0, 255, 0, 0, 0, 0,
        ];
        let png = build_test_png(2, 1, 8, 6, &raw_scanlines);
        let (fmt, w, h) = inspect_image_dimensions(&png).unwrap();
        assert_eq!((fmt, w, h), (ImageFormat::Png, 2, 1));
        let dec_png = decode_image(&png, true).unwrap();
        assert_eq!(dec_png.rgb, vec![100, 0, 0, 100, 0, 0]);

        // Zlib fixed-Huffman compressed 4x2 RGB PNG with Paeth filter (type 4).
        let compressed_png: [u8; 77] = [
            137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 4, 0, 0, 0, 2,
            8, 2, 0, 0, 0, 240, 202, 234, 52, 0, 0, 0, 20, 73, 68, 65, 84, 120, 218, 99, 225, 18,
            145, 99, 133, 1, 22, 6, 46, 17, 56, 7, 0, 11, 131, 0, 189, 185, 125, 233, 66, 0, 0, 0,
            0, 73, 69, 78, 68, 174, 66, 96, 130,
        ];
        let dec_comp = decode_image(&compressed_png, true).unwrap();
        assert_eq!((dec_comp.width, dec_comp.height), (4, 2));
        assert_eq!(
            dec_comp.rgb,
            vec![
                10, 20, 30, 15, 25, 35, 20, 30, 40, 25, 35, 45, 10, 30, 50, 20, 35, 55, 25, 40, 60,
                30, 45, 65,
            ]
        );

        // Semi-transparent RGBA over white vs stripped alpha
        let rgba = [0, 0, 0, 0, 100, 200, 50, 255];
        let over = DecodedImage::from_rgba(2, 1, &rgba, true).unwrap();
        assert_eq!(over.rgb, vec![255, 255, 255, 100, 200, 50]);
        let stripped = DecodedImage::from_rgba(2, 1, &rgba, false).unwrap();
        assert_eq!(stripped.rgb, vec![0, 0, 0, 100, 200, 50]);
    }

    #[test]
    fn bf16_rounding_and_patch_packing() {
        // Halves to even: 1.0f32 -> 0x3F80; NaN stays quiet NaN.
        assert_eq!(f32_to_bf16(0.0), 0x0000);
        assert_eq!(f32_to_bf16(1.0), 0x3F80);
        assert_eq!(f32_to_bf16(-1.0), 0xBF80);
        assert_ne!(f32_to_bf16(f32::NAN) & 0x7FFF, 0);

        // 4x2 image, patch_size = 2 -> 1x2 patches.
        // Pixel (0,0)=(255,0,127), (1,0)=(0,255,0), (2,0)=(0,0,255), ...
        let mut rgb = vec![0u8; 4 * 2 * 3];
        rgb[0..3].copy_from_slice(&[255, 0, 0]); // (0,0) -> +1.0 R, -1.0 G, -1.0 B
        rgb[6..9].copy_from_slice(&[0, 255, 0]); // (2,0) -> patch 1 (0,0): -1.0 R, +1.0 G, -1.0 B

        let packed = pack_rgb_to_bf16_patches(&rgb, 4, 2, 2, [0.5; 3], [0.5; 3]).unwrap();
        let stride = 3 * 2 * 2;
        assert_eq!(packed.len(), 2 * stride);
        // Patch 0: R(0,0)=+1.0 (0x3F80), G(0,0)=-1.0 (0xBF80), B(0,0)=-1.0 (0xBF80)
        assert_eq!(packed[0], f32_to_bf16(1.0));
        assert_eq!(packed[4], f32_to_bf16(-1.0));
        assert_eq!(packed[8], f32_to_bf16(-1.0));
        // Patch 1: R(0,0)=-1.0, G(0,0)=+1.0
        assert_eq!(packed[stride], f32_to_bf16(-1.0));
        assert_eq!(packed[stride + 4], f32_to_bf16(1.0));
    }

    #[test]
    fn resize_and_preprocess_end_to_end() {
        let mut rgb = Vec::with_capacity(4 * 4 * 3);
        for y in 0..4 {
            for x in 0..4 {
                rgb.extend_from_slice(&[(x * 60) as u8, (y * 60) as u8, 128]);
            }
        }
        let bicubic = resize_rgb(&rgb, 4, 4, 8, 8, ResizeMode::Bicubic).unwrap();
        assert_eq!(bicubic.len(), 8 * 8 * 3);
        let bilinear = resize_rgb(&rgb, 4, 4, 6, 6, ResizeMode::Bilinear).unwrap();
        assert_eq!(bilinear.len(), 6 * 6 * 3);
        let area = resize_rgb(&rgb, 4, 4, 2, 2, ResizeMode::Area).unwrap();
        assert_eq!(area.len(), 2 * 2 * 3);
        let padded = resize_rgb(&rgb, 4, 4, 8, 6, ResizeMode::PadGray).unwrap();
        assert_eq!(&padded[0..3], &[127, 127, 127]); // top-left padded gray border

        let decoded = DecodedImage::from_rgb(4, 4, rgb).unwrap();
        let pre = preprocess_decoded(&decoded, &ImageSpec::mistral5()).unwrap();
        assert_eq!(
            (pre.geometry.resized_width, pre.geometry.resized_height),
            (28, 28)
        );
        assert_eq!(pre.bf16_patches.len(), 2 * 2 * 3 * 14 * 14);
    }

    fn build_test_png(
        width: u32,
        height: u32,
        bit_depth: u8,
        color_type: u8,
        raw: &[u8],
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.push(bit_depth);
        ihdr.push(color_type);
        ihdr.extend_from_slice(&[0, 0, 0]);
        push_png_chunk(&mut out, b"IHDR", &ihdr);

        // Wrap raw in valid zlib stored block.
        let mut zlib = vec![0x78, 0x01, 0x01];
        let len = raw.len() as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(raw);
        zlib.extend_from_slice(&adler32(raw).to_be_bytes());
        push_png_chunk(&mut out, b"IDAT", &zlib);
        push_png_chunk(&mut out, b"IEND", &[]);
        out
    }

    fn push_png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(data);
        out.extend_from_slice(&[0, 0, 0, 0]); // CRC ignored by decoder
    }
}
