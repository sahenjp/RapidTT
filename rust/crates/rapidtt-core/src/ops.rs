//! Safe Rust wrappers over `rapidtt-sys` host kernels with slice validation.

use std::os::raw::c_int;

use crate::error::{CoreError, Result};

const HEAD_DIM: usize = 512;
const ROTATE_CS_LEN: usize = 32;
const HIDDEN_DIM: usize = 5120;
const STREAMS: usize = 4;
const STREAMS_DIM: usize = STREAMS * HIDDEN_DIM;
const HYPER_GATES: usize = 24;
const ROUTED_EXPERTS: usize = 384;
const TOPK_EXPERTS: usize = 6;
const TB1920_IN_BYTES: usize = 1792;
const TB1920_OUT_BYTES: usize = 1920;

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
            op: "rapid_combine",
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

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_mismatch<T: std::fmt::Debug>(result: Result<T>, name: &str) {
        match result {
            Err(CoreError::DimensionMismatch { context, .. }) => assert_eq!(context, name),
            other => panic!("{name}: expected a dimension mismatch, got {other:?}"),
        }
    }

    fn assert_invalid<T: std::fmt::Debug>(result: Result<T>) {
        assert!(
            matches!(result, Err(CoreError::InvalidArgument(_))),
            "expected an invalid argument, got {result:?}"
        );
    }

    #[test]
    fn rejects_overflowing_geometry() {
        let huge = usize::MAX;
        assert_invalid(rotate(huge, &mut [], &[], &[]));
        assert_invalid(residual(huge, &mut [], &[], &[], &[]));
        assert_invalid(top6(huge, &[], &mut []));
        assert_invalid(hyper(huge, &[], &[], &[], &[], &mut []));
        assert_invalid(product(huge, 2));
        assert_invalid(dimension::<c_int, _>(huge));
    }

    #[test]
    fn rejects_invalid_arguments() {
        assert_invalid(rotate(0, &mut [], &[], &[]));
        assert_invalid(combine_out(0, &[], &[], &mut []));
        assert_invalid(combine_out(1, &[7], &[], &mut []));
        assert_invalid(residual(0, &mut [], &[], &[], &[]));
        assert_invalid(hyper(0, &[], &[], &[], &[], &mut []));
        assert_invalid(tb1920(&[0; 100], &mut [0; TB1920_OUT_BYTES]));
    }

    #[test]
    fn rejects_short_slices() {
        let cs = [0.0; ROTATE_CS_LEN];
        let mut head = [0.0; HEAD_DIM];
        assert_mismatch(rotate(1, &mut head[1..], &cs, &cs), "rotate x");
        assert_mismatch(rotate(1, &mut head, &cs[1..], &cs), "rotate cos");
        assert_mismatch(rotate(1, &mut head, &cs, &cs[1..]), "rotate sin");

        let row = vec![0.0; HIDDEN_DIM];
        let mut out = row.clone();
        assert_mismatch(combine_out(1, &[1, 0], &row, &mut out), "combine lengths");
        assert_mismatch(combine_out(1, &[1], &row[1..], &mut out), "combine src");
        assert_mismatch(combine_out(1, &[1], &row, &mut out[1..]), "combine out");

        let mut h = vec![0.0; STREAMS_DIM];
        let (comb, post) = ([0.0; 16], [0.0; STREAMS]);
        assert_mismatch(residual(1, &mut h[1..], &comb, &post, &row), "residual h");
        assert_mismatch(
            residual(1, &mut h, &comb[1..], &post, &row),
            "residual comb",
        );
        assert_mismatch(
            residual(1, &mut h, &comb, &post[1..], &row),
            "residual post",
        );
        assert_mismatch(residual(1, &mut h, &comb, &post, &row[1..]), "residual y");

        let (ranked, mut ids) = ([0.0; ROUTED_EXPERTS], [0; TOPK_EXPERTS]);
        assert_mismatch(top6(1, &ranked[1..], &mut ids), "top6 ranked");
        assert_mismatch(top6(1, &ranked, &mut ids[1..]), "top6 ids");

        let (g, scales) = ([0.0; HYPER_GATES], [0.0; 3]);
        let mut res = g;
        assert_mismatch(hyper(1, &h[1..], &g, &scales, &g, &mut res), "hyper h");
        assert_mismatch(hyper(1, &h, &g[1..], &scales, &g, &mut res), "hyper logits");
        assert_mismatch(hyper(1, &h, &g, &scales[1..], &g, &mut res), "hyper scales");
        assert_mismatch(hyper(1, &h, &g, &scales, &g[1..], &mut res), "hyper base");
        assert_mismatch(hyper(1, &h, &g, &scales, &g, &mut res[1..]), "hyper result");

        let mut wide = [0; TB1920_OUT_BYTES - 1];
        assert_mismatch(tb1920(&[0; TB1920_IN_BYTES], &mut wide), "tb1920 out");
    }

    #[test]
    fn rotate_turns_only_the_tail_pairs() {
        let mut x: Vec<f32> = (0..2 * HEAD_DIM).map(|i| i as f32).collect();
        let before = x.clone();
        rotate(2, &mut x, &[0.0; ROTATE_CS_LEN], &[1.0; ROTATE_CS_LEN]).unwrap();
        let tail = HEAD_DIM - 2 * ROTATE_CS_LEN;
        for (now, was) in x.chunks(HEAD_DIM).zip(before.chunks(HEAD_DIM)) {
            assert_eq!(now[..tail], was[..tail]);
            for (n, w) in now[tail..].chunks(2).zip(was[tail..].chunks(2)) {
                assert_eq!(n, [-w[1], w[0]]);
            }
        }
    }

    #[test]
    fn combine_sums_each_row_and_zeroes_empty_ones() {
        let src: Vec<f32> = (0..3 * HIDDEN_DIM)
            .map(|i| (1 << (i / HIDDEN_DIM)) as f32)
            .collect();
        let mut out = vec![f32::NAN; 3 * HIDDEN_DIM];
        assert_eq!(combine_out(3, &[2, 0, 1], &src, &mut out).unwrap(), 3);
        for (row, want) in out.chunks(HIDDEN_DIM).zip([3.0, 0.0, 4.0]) {
            assert!(row.iter().all(|&v| v == want));
        }
    }

    #[test]
    fn residual_mixes_streams_and_rejects_non_finite() {
        let mut h: Vec<f32> = (0..STREAMS_DIM)
            .map(|i| (i / HIDDEN_DIM + 1) as f32)
            .collect();
        // Source streams are rows of `comb`: stream 0 receives h0 + 2 * h3.
        let mut comb = [0.0; 16];
        for i in 0..STREAMS {
            comb[i * STREAMS + i] = 1.0;
        }
        comb[3 * STREAMS] = 2.0;
        let post = [1.0, 2.0, 3.0, 4.0];
        let mut y = vec![10.0; HIDDEN_DIM];
        residual(1, &mut h, &comb, &post, &y).unwrap();
        for (stream, want) in h.chunks(HIDDEN_DIM).zip([19.0, 22.0, 33.0, 44.0]) {
            assert!(stream.iter().all(|&v| v == want));
        }

        y[HIDDEN_DIM - 1] = f32::NAN;
        assert!(matches!(
            residual(1, &mut h, &comb, &post, &y),
            Err(CoreError::FfiError { code: -2, .. })
        ));
    }

    #[test]
    fn top6_returns_sorted_ids_per_row() {
        let mut ranked = vec![0.0; 2 * ROUTED_EXPERTS];
        let want = [[3, 17, 100, 255, 256, 383], [0, 1, 8, 64, 200, 382]];
        for (row, ids) in ranked.chunks_mut(ROUTED_EXPERTS).zip(&want) {
            for (rank, &id) in ids.iter().enumerate() {
                row[id as usize] = (10 - rank) as f32;
            }
        }
        let mut ids = [-1; 2 * TOPK_EXPERTS];
        top6(2, &ranked, &mut ids).unwrap();
        assert_eq!(ids[..], want.concat());
    }

    #[test]
    fn hyper_is_uniform_for_zero_logits() {
        let zeros = [0.0; HYPER_GATES];
        let mut result = [f32::NAN; HYPER_GATES];
        let h = vec![1.0; STREAMS_DIM];
        hyper(1, &h, &zeros, &[1.0; 3], &zeros, &mut result).unwrap();
        for (i, v) in result.into_iter().enumerate() {
            let want = [0.5, 1.0, 0.25, 0.25, 0.25, 0.25][i / 4];
            assert!((v - want).abs() < 1e-4, "gate {i}: {v} != {want}");
        }
    }

    #[test]
    fn tb1920_keeps_exponents_and_rejects_bad_trits() {
        // Exponents are the odd 32-bit words of the last 256 input bytes.
        const TAIL: usize = 256;
        let mut packets = [0; 2 * TB1920_IN_BYTES];
        let mut exponents = Vec::new();
        for (i, pair) in packets[2 * TB1920_IN_BYTES - TAIL..]
            .chunks_mut(8)
            .enumerate()
        {
            pair[4..].fill(i as u8 + 1);
            exponents.extend_from_slice(&pair[4..]);
        }
        let mut out = [0xAA; 2 * TB1920_OUT_BYTES];
        tb1920(&packets, &mut out).unwrap();
        let (first, second) = out.split_at(TB1920_OUT_BYTES);
        let body = TB1920_OUT_BYTES - exponents.len();
        assert!(first[..body] == second[..body]);
        assert!(first[body..].iter().all(|&b| b == 0));
        assert_eq!(second[body..], exponents);

        // Five packed trits encode at most 3^5 - 1 = 242.
        packets[0] = 243;
        assert!(matches!(
            tb1920(&packets, &mut out),
            Err(CoreError::FfiError { code: -2, .. })
        ));
        tb1920(&[], &mut []).unwrap();
    }
}
