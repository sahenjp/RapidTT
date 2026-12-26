//! Safe Rust wrappers over `rapidtt-sys` host kernels with slice validation.

use std::os::raw::{c_int, c_void};
use std::os::unix::io::RawFd;
use std::ptr::NonNull;
use std::sync::atomic::AtomicU32;

use crate::error::{CoreError, Result};

const HEAD_DIM: usize = 512;
const ROTATE_CS_LEN: usize = 32;
const BATCH_HEADS: usize = 64;
const HIDDEN_DIM: usize = 5120;
const STREAMS: usize = 4;
const STREAMS_DIM: usize = STREAMS * HIDDEN_DIM;
const HYPER_GATES: usize = 24;
const ROUTED_EXPERTS: usize = 384;
const TOPK_EXPERTS: usize = 6;
const PAGE_ROWS: usize = 256;
const PAGE_WIDTH: usize = 640;
const PAGE_ELEMS: usize = PAGE_ROWS * PAGE_WIDTH;
const TB1920_IN_BYTES: usize = 1792;
const TB1920_OUT_BYTES: usize = 1920;
const ENGRAM_LAYERS: usize = 2;
const ENGRAM_ORDER: usize = 4;
const ENGRAM_HEADS: usize = 24;
const ENGRAM_WIDTH: usize = 256;
const ENGRAM_NUMBERS_LEN: usize = ENGRAM_LAYERS * (ENGRAM_ORDER + 2 * ENGRAM_HEADS);

fn overflow() -> CoreError {
    CoreError::InvalidArgument("dimension exceeds the supported range".into())
}

fn dimension<T: TryFrom<U>, U>(value: U) -> Result<T> {
    T::try_from(value).map_err(|_| overflow())
}

fn product(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or_else(overflow)
}

fn check_len(context: &'static str, expected: usize, actual: usize) -> Result<()> {
    if actual < expected {
        return Err(CoreError::DimensionMismatch {
            context,
            expected,
            actual,
        });
    }
    Ok(())
}

fn check_status(op: &'static str, code: c_int) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(CoreError::FfiError { op, code })
    }
}

/// Rotates the trailing 32 pairs of each 512-float head in-place.
pub fn rotate(rows: usize, x: &mut [f32], c: &[f32], s: &[f32]) -> Result<()> {
    if rows == 0 {
        return Err(CoreError::InvalidArgument("rows must be >= 1".into()));
    }
    let rows_c = c_int::try_from(rows)
        .map_err(|_| CoreError::InvalidArgument("rows overflows c_int".into()))?;
    check_len("rotate x", product(rows, HEAD_DIM)?, x.len())?;
    check_len("rotate cos", ROTATE_CS_LEN, c.len())?;
    check_len("rotate sin", ROTATE_CS_LEN, s.len())?;

    let rc = unsafe { rapidtt_sys::rapid_rotate(rows_c, x.as_mut_ptr(), c.as_ptr(), s.as_ptr()) };
    check_status("rapid_rotate", rc)
}

/// Rotates 64 heads per batch token separated by `stride` floats.
pub fn rotate_batch(
    batch: usize,
    stride: usize,
    x: &mut [f32],
    c: &[f32],
    s: &[f32],
) -> Result<()> {
    if batch == 0 {
        return Err(CoreError::InvalidArgument("batch must be >= 1".into()));
    }
    if stride < BATCH_HEADS * HEAD_DIM {
        return Err(CoreError::InvalidArgument(format!(
            "stride must be >= {}, got {stride}",
            BATCH_HEADS * HEAD_DIM
        )));
    }
    let batch_c = c_int::try_from(batch)
        .map_err(|_| CoreError::InvalidArgument("batch overflows c_int".into()))?;
    product(stride, size_of::<f32>())?;
    let required = product(batch - 1, stride)?
        .checked_add(BATCH_HEADS * HEAD_DIM)
        .ok_or_else(overflow)?;
    check_len("rotate_batch x", required, x.len())?;
    check_len("rotate_batch cos", ROTATE_CS_LEN, c.len())?;
    check_len("rotate_batch sin", ROTATE_CS_LEN, s.len())?;

    let rc = unsafe {
        rapidtt_sys::rapid_rotate_batch(batch_c, stride, x.as_mut_ptr(), c.as_ptr(), s.as_ptr())
    };
    check_status("rapid_rotate_batch", rc)
}

fn validate_combine_lengths(batch: usize, lengths: &[u8], src_len: usize) -> Result<usize> {
    if batch == 0 {
        return Err(CoreError::InvalidArgument("batch must be >= 1".into()));
    }
    if lengths.len() != batch {
        return Err(CoreError::DimensionMismatch {
            context: "combine lengths",
            expected: batch,
            actual: lengths.len(),
        });
    }
    let mut count = 0usize;
    for &n in lengths {
        if n > 6 {
            return Err(CoreError::InvalidArgument(format!(
                "combine row expert count {n} exceeds 6"
            )));
        }
        count = count.checked_add(usize::from(n)).ok_or_else(overflow)?;
    }
    check_len("combine src", product(count, HIDDEN_DIM)?, src_len)?;
    Ok(count)
}

/// Sums routed expert outputs per batch row into `out`.
pub fn combine_out(batch: usize, lengths: &[u8], src: &[f32], out: &mut [f32]) -> Result<usize> {
    let count = validate_combine_lengths(batch, lengths, src.len())?;
    check_len("combine out", product(batch, HIDDEN_DIM)?, out.len())?;
    let batch_c = c_int::try_from(batch)
        .map_err(|_| CoreError::InvalidArgument("batch overflows c_int".into()))?;
    let count_c = c_int::try_from(count)
        .map_err(|_| CoreError::InvalidArgument("count overflows c_int".into()))?;

    let rc = unsafe {
        rapidtt_sys::rapid_combine(
            batch_c,
            count_c,
            lengths.as_ptr(),
            src.as_ptr(),
            out.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if rc < 0 {
        return Err(CoreError::FfiError {
            op: "rapid_combine(out)",
            code: rc,
        });
    }
    Ok(rc as usize)
}

/// Sums routed expert outputs and packs non-empty rows to FP16 wire format.
pub fn combine_wire(batch: usize, lengths: &[u8], src: &[f32], wire: &mut [u8]) -> Result<usize> {
    let count = validate_combine_lengths(batch, lengths, src.len())?;
    let nonempty = lengths.iter().filter(|&&n| n > 0).count();
    check_len(
        "combine wire",
        product(product(nonempty, HIDDEN_DIM)?, 2)?,
        wire.len(),
    )?;
    let batch_c = c_int::try_from(batch)
        .map_err(|_| CoreError::InvalidArgument("batch overflows c_int".into()))?;
    let count_c = c_int::try_from(count)
        .map_err(|_| CoreError::InvalidArgument("count overflows c_int".into()))?;

    let rc = unsafe {
        rapidtt_sys::rapid_combine(
            batch_c,
            count_c,
            lengths.as_ptr(),
            src.as_ptr(),
            std::ptr::null_mut(),
            wire.as_mut_ptr(),
        )
    };
    if rc < 0 {
        return Err(CoreError::FfiError {
            op: "rapid_combine(wire)",
            code: rc,
        });
    }
    Ok(rc as usize)
}

/// Updates 4 residual streams in-place across `batch` rows.
pub fn residual(batch: usize, h: &mut [f32], comb: &[f32], post: &[f32], y: &[f32]) -> Result<()> {
    if batch == 0 {
        return Err(CoreError::InvalidArgument("batch must be >= 1".into()));
    }
    check_len("residual h", product(batch, STREAMS_DIM)?, h.len())?;
    check_len("residual comb", product(batch, 16)?, comb.len())?;
    check_len("residual post", product(batch, STREAMS)?, post.len())?;
    check_len("residual y", product(batch, HIDDEN_DIM)?, y.len())?;
    let batch_c = c_int::try_from(batch)
        .map_err(|_| CoreError::InvalidArgument("batch overflows c_int".into()))?;

    let rc = unsafe {
        rapidtt_sys::rapid_residual(
            batch_c,
            h.as_mut_ptr(),
            comb.as_ptr(),
            post.as_ptr(),
            y.as_ptr(),
        )
    };
    check_status("rapid_residual", rc)
}

/// Selects the top-6 expert IDs (sorted ascending) for each row of 384 scores.
pub fn top6(batch: usize, ranked: &[f32], ids: &mut [i64]) -> Result<()> {
    check_len("top6 ranked", product(batch, ROUTED_EXPERTS)?, ranked.len())?;
    check_len("top6 ids", product(batch, TOPK_EXPERTS)?, ids.len())?;
    let batch_c = c_int::try_from(batch)
        .map_err(|_| CoreError::InvalidArgument("batch overflows c_int".into()))?;

    let rc = unsafe { rapidtt_sys::rapid_top6(batch_c, ranked.as_ptr(), ids.as_mut_ptr()) };
    check_status("rapid_top6", rc)
}

/// Computes hyper-connection gates and 20-iteration Sinkhorn 4x4 matrices.
pub fn hyper(
    batch: usize,
    h: &[f32],
    logits: &[f32],
    scales: &[f32],
    base: &[f32],
    result: &mut [f32],
) -> Result<()> {
    if batch == 0 {
        return Err(CoreError::InvalidArgument("batch must be >= 1".into()));
    }
    check_len("hyper h", product(batch, STREAMS_DIM)?, h.len())?;
    check_len("hyper logits", product(batch, HYPER_GATES)?, logits.len())?;
    check_len("hyper scales", 3, scales.len())?;
    check_len("hyper base", HYPER_GATES, base.len())?;
    check_len("hyper result", product(batch, HYPER_GATES)?, result.len())?;
    let batch_c = c_int::try_from(batch)
        .map_err(|_| CoreError::InvalidArgument("batch overflows c_int".into()))?;

    let rc = unsafe {
        rapidtt_sys::rapid_hyper(
            batch_c,
            h.as_ptr(),
            logits.as_ptr(),
            scales.as_ptr(),
            base.as_ptr(),
            result.as_mut_ptr(),
        )
    };
    check_status("rapid_hyper", rc)
}

/// Walks DFlash-2 candidate tables to produce `blocks * depth` draft token IDs.
#[allow(clippy::too_many_arguments)]
pub fn nn_drafts(
    before: &[f32],
    after: &[f32],
    vocab: usize,
    rank: usize,
    words: &[u32],
    logits: &[f32],
    candidates: usize,
    gates: &[u16],
    width: usize,
    first: &[i64],
    depth: usize,
    out: &mut [i64],
) -> Result<()> {
    if vocab == 0 || rank == 0 || rank > 1024 || width < rank || candidates == 0 || depth == 0 {
        return Err(CoreError::InvalidArgument(
            "invalid nn_drafts geometry".into(),
        ));
    }
    let blocks = first.len();
    let rows = product(blocks, depth.checked_add(1).ok_or_else(overflow)?)?;
    check_len("nn_drafts before", product(vocab, rank)?, before.len())?;
    check_len("nn_drafts after", product(vocab, rank)?, after.len())?;
    check_len("nn_drafts words", product(rows, candidates)?, words.len())?;
    check_len("nn_drafts logits", product(rows, candidates)?, logits.len())?;
    check_len("nn_drafts gates", product(rows, width)?, gates.len())?;
    check_len("nn_drafts out", product(blocks, depth)?, out.len())?;

    let rc = unsafe {
        rapidtt_sys::rapid_nn_drafts(
            before.as_ptr(),
            after.as_ptr(),
            dimension(vocab)?,
            dimension(rank)?,
            words.as_ptr(),
            logits.as_ptr(),
            dimension(candidates)?,
            gates.as_ptr(),
            dimension(width)?,
            first.as_ptr(),
            dimension(blocks)?,
            dimension(depth)?,
            out.as_mut_ptr(),
        )
    };
    check_status("rapid_nn_drafts", rc)
}

/// Transposes 1792-byte T1792-I trit packets into 1920-byte TB1920 packets.
pub fn tb1920(packets: &[u8], out: &mut [u8]) -> Result<()> {
    if !packets.len().is_multiple_of(TB1920_IN_BYTES) {
        return Err(CoreError::InvalidArgument(format!(
            "tb1920 input length {} is not a multiple of {TB1920_IN_BYTES}",
            packets.len()
        )));
    }
    let count = packets.len() / TB1920_IN_BYTES;
    check_len("tb1920 out", product(count, TB1920_OUT_BYTES)?, out.len())?;

    let rc =
        unsafe { rapidtt_sys::rapid_tb1920(packets.as_ptr(), dimension(count)?, out.as_mut_ptr()) };
    check_status("rapid_tb1920", rc)
}

/// Gathers `width` FP16 elements per row ID from paged KV buffers into FP32 `out`.
pub fn gather(
    pages: &[&[u16]],
    count: usize,
    ids: &[i64],
    first: usize,
    width: usize,
    out: &mut [f32],
) -> Result<()> {
    if count == 0 || count > 1_048_576 || ids.is_empty() || ids.len() > 1_048_576 {
        return Err(CoreError::InvalidArgument(
            "invalid gather count/ids".into(),
        ));
    }
    let expected_pages = count.div_ceil(PAGE_ROWS);
    if pages.len() != expected_pages {
        return Err(CoreError::DimensionMismatch {
            context: "gather pages",
            expected: expected_pages,
            actual: pages.len(),
        });
    }
    for (idx, page) in pages.iter().enumerate() {
        if page.len() < PAGE_ELEMS {
            return Err(CoreError::DimensionMismatch {
                context: if idx == 0 {
                    "gather page[0]"
                } else {
                    "gather page"
                },
                expected: PAGE_ELEMS,
                actual: page.len(),
            });
        }
    }
    if first > PAGE_WIDTH || width == 0 || width > PAGE_WIDTH - first || !width.is_multiple_of(8) {
        return Err(CoreError::InvalidArgument(
            "invalid gather first/width slice".into(),
        ));
    }
    check_len("gather out", product(ids.len(), width)?, out.len())?;

    let ptrs: Vec<*const u16> = pages.iter().map(|p| p.as_ptr()).collect();
    let rc = unsafe {
        rapidtt_sys::rapid_gather(
            ptrs.as_ptr(),
            dimension(ptrs.len())?,
            dimension(count)?,
            ids.as_ptr(),
            dimension(ids.len())?,
            dimension(first)?,
            dimension(width)?,
            out.as_mut_ptr(),
        )
    };
    check_status("rapid_gather", rc)
}

/// Converts FP32 activations into BF16 tile-face order for Tensix matrix inputs.
pub fn activation(
    x: &[f32],
    rows: usize,
    groups: usize,
    k: usize,
    height: usize,
    out: &mut [u16],
) -> Result<()> {
    if rows == 0
        || rows > height
        || height > 32
        || (!height.is_multiple_of(16) && height != rows)
        || (groups != 1 && groups != 8)
        || !(256..=8192).contains(&k)
        || !k.is_multiple_of(256)
    {
        return Err(CoreError::InvalidArgument(
            "invalid activation geometry".into(),
        ));
    }
    check_len("activation x", product(product(rows, groups)?, k)?, x.len())?;
    check_len(
        "activation out",
        product(product(groups, k)?, height)?,
        out.len(),
    )?;

    let rc = unsafe {
        rapidtt_sys::rapid_activation(
            x.as_ptr(),
            dimension(rows)?,
            dimension(groups)?,
            dimension(k)?,
            dimension(height)?,
            out.as_mut_ptr(),
        )
    };
    check_status("rapid_activation", rc)
}

/// Untiles FP32 matrix-engine output faces into row-major `[rows, width]`.
pub fn tile_rows(
    src: &[f32],
    height: usize,
    rows: usize,
    width: usize,
    out: &mut [f32],
) -> Result<()> {
    if height == 0
        || height > 32
        || rows == 0
        || rows > height
        || width == 0
        || !width.is_multiple_of(32)
    {
        return Err(CoreError::InvalidArgument(
            "invalid tile_rows geometry".into(),
        ));
    }
    check_len("tile_rows src", product(width, height)?, src.len())?;
    check_len("tile_rows out", product(rows, width)?, out.len())?;

    let rc = unsafe {
        rapidtt_sys::rapid_tile_rows(
            src.as_ptr(),
            dimension(height)?,
            dimension(rows)?,
            width,
            out.as_mut_ptr(),
        )
    };
    check_status("rapid_tile_rows", rc)
}

/// Schedules attention window pieces across Tensix cores, returning max words per core.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    entries: &[i64],
    first: i64,
    last: i64,
    heads: i64,
    cores: i64,
    most: i64,
    block: i64,
    hidden: i64,
    times: i64,
    words: i64,
    out: &mut [u32],
) -> Result<usize> {
    if !entries.len().is_multiple_of(4)
        || heads < 1
        || cores < 1
        || most < 1
        || block < 1
        || times < 1
        || first < 0
        || last < first
        || words < 1
    {
        return Err(CoreError::InvalidArgument(
            "invalid rapid_attention parameters".into(),
        ));
    }
    let count = dimension(entries.len() / 4)?;
    check_len(
        "attention out",
        product(dimension(cores)?, dimension(words)?)?,
        out.len(),
    )?;

    let rc = unsafe {
        rapidtt_sys::rapid_attention(
            entries.as_ptr(),
            count,
            first,
            last,
            heads,
            cores,
            most,
            block,
            hidden,
            times,
            words,
            out.as_mut_ptr(),
        )
    };
    if rc < 0 {
        return Err(CoreError::FfiError {
            op: "rapid_attention",
            code: rc,
        });
    }
    Ok(rc as usize)
}

/// Busy-waits until every atomic word reaches `number` (wrapping) or `seconds` elapse.
///
/// Returns `Ok(true)` if all words arrived, `Ok(false)` on timeout.
pub fn await_words(words: &[&AtomicU32], number: u32, seconds: f64) -> Result<bool> {
    let count = c_int::try_from(words.len())
        .map_err(|_| CoreError::InvalidArgument("words length overflows c_int".into()))?;
    let ptrs: Vec<*const u32> = words.iter().map(|w| w.as_ptr() as *const u32).collect();

    let rc = unsafe { rapidtt_sys::rapid_await(ptrs.as_ptr(), count, number, seconds) };
    match rc {
        0 => Ok(true),
        1 => Ok(false),
        code => Err(CoreError::FfiError {
            op: "rapid_await",
            code,
        }),
    }
}

/// Plans L1 ring offsets for a trace, returning the modeled stall in ns.
///
/// Writes `[arguments, kernels]` offsets per program into `out` (kernels -1: not
/// resent). Returns -1 and leaves `out` untouched when no placement is possible.
pub fn kernel_places_try(
    kernels: &[i32],
    rest: &[u32],
    big: &[u32],
    ring_size: u32,
    out: &mut [i64],
) -> Result<i64> {
    let count = kernels.len();
    for (context, actual) in [("places rest", rest.len()), ("places big", big.len())] {
        if actual != count {
            return Err(CoreError::DimensionMismatch {
                context,
                expected: count,
                actual,
            });
        }
    }
    check_len("places out", product(count, 2)?, out.len())?;
    let count = dimension(count)?;

    Ok(unsafe {
        rapidtt_sys::rapid_kernel_places_try(
            count,
            kernels.as_ptr(),
            rest.as_ptr(),
            big.as_ptr(),
            ring_size,
            out.as_mut_ptr(),
        )
    })
}

/// RAII wrapper for the C engram host/card two-level cache and reader thread.
pub struct EngramHandle {
    ptr: NonNull<c_void>,
    on_host: usize,
    // C copies tokens and numbers but borrows the table until the reader joins.
    _table: Box<[u16]>,
}

// `Engram` synchronizes its background reader thread internally via mutex/atomics;
// mutating methods require `&mut self` for exclusive caller access.
unsafe impl Send for EngramHandle {}

impl EngramHandle {
    /// Creates an engram cache handle, using `rapid_ngram_places`.
    pub fn new(
        tokens: Vec<u64>,
        pad: usize,
        numbers: Vec<u64>,
        on_card: i32,
        on_host: i32,
        limit: i64,
    ) -> Result<Self> {
        if tokens.is_empty() || pad >= tokens.len() {
            return Err(CoreError::InvalidArgument(
                "engram tokens empty or pad out of range".into(),
            ));
        }
        if !(1..=65535).contains(&on_card) || on_host < 1 {
            return Err(CoreError::InvalidArgument(
                "engram cache sizes out of range".into(),
            ));
        }
        check_len("engram numbers", ENGRAM_NUMBERS_LEN, numbers.len())?;

        for layer in numbers[..ENGRAM_NUMBERS_LEN]
            .as_chunks::<{ ENGRAM_ORDER + 2 * ENGRAM_HEADS }>()
            .0
        {
            if layer[ENGRAM_ORDER..ENGRAM_ORDER + ENGRAM_HEADS].contains(&0) {
                return Err(CoreError::InvalidArgument(
                    "engram hash modulus must be positive".into(),
                ));
            }
        }
        let host_rows = dimension(on_host)?;
        let table_len = product(host_rows, ENGRAM_WIDTH)?;
        let mut table = Vec::new();
        table
            .try_reserve_exact(table_len)
            .map_err(|e| CoreError::InvalidArgument(e.to_string()))?;
        table.resize(table_len, 0u16);
        let mut table = table.into_boxed_slice();

        let raw = unsafe {
            rapidtt_sys::rapid_engram_new(
                tokens.as_ptr(),
                dimension(tokens.len())?,
                dimension(pad)?,
                numbers.as_ptr(),
                on_card,
                on_host,
                table.as_mut_ptr(),
                limit,
                Some(rapidtt_sys::rapid_ngram_places),
            )
        };
        let ptr = NonNull::new(raw)
            .ok_or_else(|| CoreError::EngineError("rapid_engram_new returned null".into()))?;
        Ok(Self {
            ptr,
            on_host: host_rows,
            _table: table,
        })
    }

    /// Starts prefetching missing n-gram rows for `tokens.len() / 4` positions.
    pub fn step(&mut self, fd: RawFd, tokens: &[i64]) -> Result<usize> {
        if !tokens.len().is_multiple_of(ENGRAM_ORDER) {
            return Err(CoreError::InvalidArgument(format!(
                "engram step tokens length {} is not a multiple of {ENGRAM_ORDER}",
                tokens.len()
            )));
        }
        let n = dimension(tokens.len() / ENGRAM_ORDER)?;
        let rc =
            unsafe { rapidtt_sys::rapid_engram_step(self.ptr.as_ptr(), fd, tokens.as_ptr(), n) };
        if rc < 0 {
            return Err(CoreError::FfiError {
                op: "rapid_engram_step",
                code: rc,
            });
        }
        Ok(rc as usize)
    }

    /// Emits card gather commands and missing host cache row IDs for a layer slice.
    #[allow(clippy::too_many_arguments)]
    pub fn commands(
        &mut self,
        layer: usize,
        begin: usize,
        n: usize,
        cache: u32,
        upload: u32,
        words: &mut [u32],
        wanted: &mut [i32],
    ) -> Result<usize> {
        if layer >= ENGRAM_LAYERS || n == 0 {
            return Err(CoreError::InvalidArgument(
                "invalid engram layer or row count".into(),
            ));
        }
        let heads = product(n, ENGRAM_HEADS)?;
        // The native loop uses a signed int for the head index.
        c_int::try_from(heads).map_err(|_| overflow())?;
        check_len("engram commands words", product(heads, 2)?, words.len())?;
        check_len("engram commands wanted", heads, wanted.len())?;

        let rc = unsafe {
            rapidtt_sys::rapid_engram_commands(
                self.ptr.as_ptr(),
                dimension(layer)?,
                dimension(begin)?,
                dimension(n)?,
                cache,
                upload,
                words.as_mut_ptr(),
                wanted.as_mut_ptr(),
            )
        };
        if rc < 0 {
            return Err(CoreError::FfiError {
                op: "rapid_engram_commands",
                code: rc,
            });
        }
        Ok(rc as usize)
    }

    /// Waits for `layer` reads to complete and copies the requested host rows into `out`.
    pub fn rows(&mut self, layer: usize, wanted: &[i32], out: &mut [u16]) -> Result<()> {
        if layer >= ENGRAM_LAYERS {
            return Err(CoreError::InvalidArgument("invalid engram layer".into()));
        }
        if wanted
            .iter()
            .any(|&w| !usize::try_from(w).is_ok_and(|row| row < self.on_host))
        {
            return Err(CoreError::InvalidArgument(
                "engram host row out of range".into(),
            ));
        }
        check_len(
            "engram rows out",
            product(wanted.len(), ENGRAM_WIDTH)?,
            out.len(),
        )?;
        let count = c_int::try_from(wanted.len())
            .map_err(|_| CoreError::InvalidArgument("wanted overflows c_int".into()))?;

        let rc = unsafe {
            rapidtt_sys::rapid_engram_rows(
                self.ptr.as_ptr(),
                dimension(layer)?,
                wanted.as_ptr(),
                count,
                out.as_mut_ptr(),
            )
        };
        check_status("rapid_engram_rows", rc)
    }

    /// Waits until the background reader thread finishes all layers of the current step.
    pub fn wait(&mut self) -> Result<()> {
        let rc = unsafe { rapidtt_sys::rapid_engram_wait(self.ptr.as_ptr()) };
        check_status("rapid_engram_wait", rc)
    }

    /// Returns `[hits, misses, again, card_taken, card_rows, host_found, host_reads]`.
    pub fn counts(&self) -> [i64; 7] {
        let mut out = [0i64; 7];
        unsafe { rapidtt_sys::rapid_engram_counts(self.ptr.as_ptr(), out.as_mut_ptr()) };
        out
    }
}

impl Drop for EngramHandle {
    fn drop(&mut self) {
        unsafe { rapidtt_sys::rapid_engram_delete(self.ptr.as_ptr()) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_overflowing_geometry() {
        let stride = usize::MAX / size_of::<f32>() + 1;
        for (batch, stride) in [(1, stride), (5, stride - 1), (6, stride - 1)] {
            assert!(matches!(
                rotate_batch(batch, stride, &mut [], &[], &[]),
                Err(CoreError::InvalidArgument(_))
            ));
        }
        assert!(matches!(
            tile_rows(&[], 32, 1, usize::MAX & !31, &mut []),
            Err(CoreError::InvalidArgument(_))
        ));
        assert!(matches!(
            nn_drafts(
                &[],
                &[],
                1,
                1,
                &[],
                &[],
                1,
                &[],
                1,
                &[0],
                usize::MAX,
                &mut []
            ),
            Err(CoreError::InvalidArgument(_))
        ));
        assert!(matches!(
            dimension::<c_int, _>(usize::MAX),
            Err(CoreError::InvalidArgument(_))
        ));
    }

    #[test]
    fn kernel_places_are_deterministic_and_reject_infeasible() {
        let kernels = [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2];
        let rest = [64; 12];
        let big = [4096; 12];
        let mut first = [0; 24];
        let mut second = [0; 24];
        let late = kernel_places_try(&kernels, &rest, &big, 1 << 16, &mut first).unwrap();
        assert!(late >= 0);
        assert_eq!(
            kernel_places_try(&kernels, &rest, &big, 1 << 16, &mut second).unwrap(),
            late
        );
        assert_eq!(first, second);
        let top = (1 << 16) - 8 * 64;
        for (i, at) in first.as_chunks::<2>().0.iter().enumerate() {
            assert_eq!(at[0], top + (i as i64 % 8) * 64);
            assert!(at[1] == -1 || (0..=top - 4096).contains(&at[1]));
        }

        let mut out = [7; 24];
        for (ids, ring) in [(kernels, 4096), ([-1; 12], 1 << 16)] {
            assert_eq!(
                kernel_places_try(&ids, &rest, &big, ring, &mut out).unwrap(),
                -1
            );
        }
        assert_eq!(out, [7; 24]);
        assert!(matches!(
            kernel_places_try(&kernels, &rest, &big, 1 << 16, &mut out[..23]),
            Err(CoreError::DimensionMismatch { .. })
        ));
    }

    #[test]
    fn engram_rejects_invalid_host_rows() {
        let mut handle =
            EngramHandle::new(vec![0], 0, vec![1; ENGRAM_NUMBERS_LEN], 2, 2, 1).unwrap();
        let mut out = [0; ENGRAM_WIDTH * 2];
        for row in [-1, 2] {
            assert!(matches!(
                handle.rows(0, &[0, row], &mut out),
                Err(CoreError::InvalidArgument(_))
            ));
        }
        handle.rows(0, &[0, 1], &mut out).unwrap();
    }

    #[test]
    fn validation_rejects_short_slices_before_ffi() {
        let mut x = vec![0.0_f32; 10];
        let c = vec![0.0_f32; 32];
        let s = vec![0.0_f32; 32];
        assert!(matches!(
            rotate(1, &mut x, &c, &s),
            Err(CoreError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            rotate(0, &mut x, &c, &s),
            Err(CoreError::InvalidArgument(_))
        ));

        let mut out = vec![0.0_f32; 10];
        assert!(matches!(
            top6(1, &[0.0_f32; 10], &mut [0_i64; 6]),
            Err(CoreError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            tb1920(&[0u8; 100], &mut vec![0u8; 1920]),
            Err(CoreError::InvalidArgument(_))
        ));
        assert!(matches!(
            combine_out(1, &[2, 3], &vec![0.0; 5 * 5120], &mut out),
            Err(CoreError::DimensionMismatch { .. })
        ));
    }
}
