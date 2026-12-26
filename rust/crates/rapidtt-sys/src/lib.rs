//! Raw FFI declarations matching `csrc/include/rapidtt_c.h`.

#![allow(non_camel_case_types)]

use std::os::raw::c_int;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RapidEdit {
    pub id: c_int,
    pub count: c_int,
    pub bias: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RapidOptions {
    pub temp: f64,
    pub top_p: f64,
    pub min_p: f64,
    pub repetition: f64,
    pub presence: f64,
    pub frequency: f64,
    pub top_k: c_int,
    pub n_top: c_int,
    pub vocab: c_int,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RapidResult {
    pub pd: f64,
    pub lp: f64,
    pub scores: [f64; 20],
    pub ids: [c_int; 20],
}

pub type RapidRandomFn = Option<unsafe extern "C" fn() -> f64>;

extern "C" {
    pub static rapid_sample_most: c_int;
    pub static rapid_sample_lanes: c_int;

    // vector.c
    pub fn rapid_rotate(rows: c_int, x: *mut f32, c: *const f32, s: *const f32) -> c_int;
    pub fn rapid_combine(
        batch: c_int,
        count: c_int,
        lengths: *const u8,
        src: *const f32,
        out: *mut f32,
        wire: *mut u8,
    ) -> c_int;
    pub fn rapid_residual(
        batch: c_int,
        h: *mut f32,
        comb: *const f32,
        post: *const f32,
        y: *const f32,
    ) -> c_int;

    // hyper.c
    pub fn rapid_top6(batch: c_int, ranked: *const f32, ids: *mut i64) -> c_int;
    pub fn rapid_hyper(
        batch: c_int,
        h: *const f32,
        logits: *const f32,
        scales: *const f32,
        base: *const f32,
        result: *mut f32,
    ) -> c_int;

    // packets.c
    pub fn rapid_tb1920(packets: *const u8, count: i64, out: *mut u8) -> c_int;

    // sampler.c
    pub fn rapid_sample_row(
        raw: *const f32,
        edits: *const RapidEdit,
        n: c_int,
        opts: *const RapidOptions,
        draft: c_int,
        exclude_id: c_int,
        u_rand: f64,
        next: RapidRandomFn,
        out: *mut RapidResult,
    ) -> c_int;
    pub fn rapid_sample_rows(
        input: *const f32,
        n: c_int,
        o: *const RapidOptions,
        u: *const f64,
        output: *mut c_int,
    ) -> c_int;
}
