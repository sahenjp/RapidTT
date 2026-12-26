//! Correctness checks and timings of the native host kernels.

use std::hint::black_box;
use std::time::Instant;

use rapidtt_core::{ops, HostSampler, Result, SamplingParams};

const HEAD: usize = 512;
const HIDDEN: usize = 5120;
const STREAMS: usize = 4;
const GATES: usize = 24;
const EXPERTS: usize = 384;
const PACKETS: usize = 64;
const VOCAB: usize = 129_280;

fn pattern(len: usize) -> Vec<f32> {
    (0..len).map(|i| ((i % 97) as f32 - 48.0) / 97.0).collect()
}

fn ensure(ok: bool, kernel: &str) -> std::result::Result<(), String> {
    if ok {
        Ok(())
    } else {
        Err(format!("{kernel}: wrong result"))
    }
}

fn time(
    name: &str,
    size: &str,
    iters: usize,
    mut call: impl FnMut() -> Result<()>,
) -> std::result::Result<(), String> {
    let start = Instant::now();
    for _ in 0..iters {
        call().map_err(|e| format!("{name}: {e}"))?;
    }
    let micros = start.elapsed().as_secs_f64() * 1e6 / iters as f64;
    println!("{name:<12}{size:<22}{micros:>12.2} us/call");
    Ok(())
}

pub fn run(iters: usize) -> std::result::Result<(), String> {
    let err = |e: rapidtt_core::CoreError| e.to_string();
    println!("{:<12}{:<22}{:>20}", "kernel", "size", "mean time");

    let rows = 64;
    let (cos, sin) = (vec![1.0_f32; 32], vec![0.0_f32; 32]);
    let mut x = pattern(rows * HEAD);
    let before = x.clone();
    ops::rotate(rows, &mut x, &cos, &sin).map_err(err)?;
    ensure(x == before, "rotate")?;
    time("rotate", "64 heads", iters, || {
        ops::rotate(rows, black_box(&mut x), &cos, &sin)
    })?;

    let batch = 32;
    let lengths = vec![6_u8; batch];
    let src = vec![1.0_f32; batch * 6 * HIDDEN];
    let mut out = vec![0.0_f32; batch * HIDDEN];
    ops::combine_out(batch, &lengths, &src, &mut out).map_err(err)?;
    ensure(out.iter().all(|&v| v == 6.0), "combine")?;
    time("combine", "32 rows x 6 experts", iters, || {
        ops::combine_out(batch, &lengths, black_box(&src), &mut out).map(drop)
    })?;

    let mut h = pattern(batch * STREAMS * HIDDEN);
    let comb = vec![0.25_f32; batch * 16];
    let post = vec![0.5_f32; batch * STREAMS];
    let y = pattern(batch * HIDDEN);
    let mut once = h.clone();
    ops::residual(batch, &mut once, &comb, &post, &y).map_err(err)?;
    ensure(once.iter().all(|v| v.is_finite()) && once != h, "residual")?;
    time("residual", "32 rows", iters, || {
        ops::residual(batch, black_box(&mut h), &comb, &post, &y)
    })?;

    let ranked: Vec<f32> = (0..batch * EXPERTS).map(|i| (i % EXPERTS) as f32).collect();
    let mut ids = vec![0_i64; batch * 6];
    ops::top6(batch, &ranked, &mut ids).map_err(err)?;
    ensure(
        ids.chunks(6).all(|c| c == [378, 379, 380, 381, 382, 383]),
        "top6",
    )?;
    time("top6", "32 rows x 384", iters, || {
        ops::top6(batch, black_box(&ranked), &mut ids)
    })?;

    let h = pattern(batch * STREAMS * HIDDEN);
    let logits = pattern(batch * GATES);
    let (scales, base) = ([1.0_f32; 3], pattern(GATES));
    let mut gates = vec![f32::NAN; batch * GATES];
    ops::hyper(batch, &h, &logits, &scales, &base, &mut gates).map_err(err)?;
    ensure(gates.iter().all(|v| v.is_finite()), "hyper")?;
    time("hyper", "32 rows", iters, || {
        ops::hyper(batch, black_box(&h), &logits, &scales, &base, &mut gates)
    })?;

    let packets = vec![0_u8; PACKETS * 1792];
    let mut wide = vec![0_u8; PACKETS * 1920];
    ops::tb1920(&packets, &mut wide).map_err(err)?;
    let first = wide.clone();
    wide.fill(0xAA);
    ops::tb1920(&packets, &mut wide).map_err(err)?;
    ensure(wide == first, "tb1920")?;
    time("tb1920", "64 packets", iters, || {
        ops::tb1920(black_box(&packets), &mut wide)
    })?;

    let params = SamplingParams {
        temperature: 0.0,
        ..SamplingParams::default()
    };
    let mut sampler = HostSampler::new(params, VOCAB, 1, 4096, &[]).map_err(err)?;
    let mut row = pattern(VOCAB);
    row[4242] = 10.0;
    let (token, _) = sampler.sample_row(&row, None, None).map_err(err)?;
    ensure(token == 4242, "sample_row")?;
    time("sample_row", "vocab 129280", iters, || {
        sampler.sample_row(black_box(&row), None, None).map(drop)
    })?;

    println!("all kernel checks passed ({iters} iterations each)");
    Ok(())
}
