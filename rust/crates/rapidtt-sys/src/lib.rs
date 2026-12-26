//! Raw FFI declarations matching `csrc/include/rapidtt_c.h`.

#![allow(non_camel_case_types)]

use std::os::raw::{c_char, c_int, c_void};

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

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RapidForm {
    pub cards: c_int,
    pub cores: c_int,
    pub each: c_int,
    pub words: c_int,
    pub reach: f64,
    pub scale: f64,
    pub limit: f64,
    pub order: *const c_int,
}

pub type RapidRandomFn = Option<unsafe extern "C" fn() -> f64>;

pub type RapidEngramReadFn = Option<
    unsafe extern "C" fn(
        fd: c_int,
        keys: *const u64,
        places: *const i32,
        count: i64,
        limit: i64,
        out: *mut u16,
    ) -> c_int,
>;

extern "C" {
    pub static rapid_sample_most: c_int;
    pub static rapid_sample_lanes: c_int;

    // vector.c
    pub fn rapid_rotate(rows: c_int, x: *mut f32, c: *const f32, s: *const f32) -> c_int;
    pub fn rapid_rotate_batch(
        batch: c_int,
        stride: usize,
        x: *mut f32,
        c: *const f32,
        s: *const f32,
    ) -> c_int;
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

    // drafts.c
    pub fn rapid_nn_drafts(
        before: *const f32,
        after: *const f32,
        vocab: i64,
        rank: c_int,
        words: *const u32,
        logits: *const f32,
        candidates: c_int,
        gates: *const u16,
        width: c_int,
        first: *const i64,
        blocks: c_int,
        depth: c_int,
        out: *mut i64,
    ) -> c_int;

    // mail.c
    pub fn rapid_await(words: *const *const u32, count: c_int, number: u32, seconds: f64) -> c_int;

    // rows.c
    pub fn rapid_gather(
        pages: *const *const u16,
        page_count: c_int,
        count: c_int,
        ids: *const i64,
        rows: c_int,
        first: c_int,
        width: c_int,
        out: *mut f32,
    ) -> c_int;
    pub fn rapid_index(
        pages: *const *const u16,
        page_count: c_int,
        count: c_int,
        q: *const f32,
        weights: *const f32,
        output: *mut f32,
    ) -> c_int;
    pub fn rapid_rows(
        kind: c_int,
        input: *const c_char,
        bytes: usize,
        rows: c_int,
        cols: c_int,
        x: *const f32,
        batch: c_int,
        out: *mut f32,
    ) -> c_int;
    pub fn rapid_stream_weights(
        input: *const c_char,
        bytes: usize,
        n: c_int,
        k: c_int,
        out: *mut u16,
        elements: usize,
        column_scale: *const f32,
    ) -> c_int;
    pub fn rapid_bfp_weights(
        bits: c_int,
        src: *const u16,
        bytes: usize,
        out: *mut u8,
        out_bytes: usize,
    ) -> c_int;
    pub fn rapid_tile_rows(
        src: *const f32,
        height: c_int,
        rows: c_int,
        width: usize,
        out: *mut f32,
    ) -> c_int;
    pub fn rapid_activation(
        x: *const f32,
        rows: c_int,
        groups: c_int,
        k: c_int,
        height: c_int,
        out: *mut u16,
    ) -> c_int;

    // packets.c
    pub fn rapid_tb1920(packets: *const u8, count: i64, out: *mut u8) -> c_int;

    // tiles.c
    pub fn rapid_nn_pack(
        x: *const f32,
        down: i64,
        across: i64,
        row: i64,
        column: i64,
        bits: c_int,
        out: *mut u8,
    ) -> c_int;
    pub fn rapid_nn_fit(
        w: *mut f32,
        more: *const f32,
        back: *const f32,
        input: *const i64,
        rows: i64,
        across: i64,
        bits: c_int,
        out: *mut u8,
        stride: i64,
    ) -> c_int;
    pub fn rapid_nn_mxfp4(
        codes: *const u8,
        exponents: *const u8,
        outputs: i64,
        inputs: i64,
        out: *mut u8,
    ) -> c_int;

    // ldlq.c
    pub fn rapid_ldlq(
        w: *const f32,
        w_stride: i64,
        p: *const f32,
        p_stride: i64,
        u: *const f32,
        u_stride: i64,
        bits: *const u8,
        rows: i64,
        cols: c_int,
        q: *mut f32,
        q_stride: i64,
        e: *mut f32,
        e_stride: i64,
    ) -> c_int;
    pub fn rapid_ldlq_up(
        w: *const f32,
        w_stride: i64,
        p: *const f32,
        p_stride: i64,
        u: *const f32,
        u_stride: i64,
        bits: *const u8,
        rows: i64,
        cols: c_int,
        q: *mut f32,
        q_stride: i64,
        e: *mut f32,
        e_stride: i64,
    ) -> c_int;
    pub fn rapid_tiles(
        x: *const f32,
        matrices: i64,
        rows: i64,
        cols: i64,
        bf16: c_int,
        out: *mut c_void,
    ) -> c_int;

    // patches.c
    pub fn rapid_patches(
        pixels: *const c_void,
        levels: *const u16,
        columns: i64,
        side: i64,
        row: *const i64,
        column: *const i64,
        first: i64,
        n: i64,
        size: i64,
        width: i64,
        out: *mut u16,
    ) -> c_int;
    pub fn rapid_places(
        down: *const u16,
        across: *const u16,
        row: *const i64,
        column: *const i64,
        first: i64,
        n: i64,
        size: i64,
        width: i64,
        out: *mut u16,
    ) -> c_int;
    pub fn rapid_pixels(
        pixels: *const c_void,
        bytes: i64,
        columns: i64,
        side: i64,
        row: *const i64,
        column: *const i64,
        first: i64,
        n: i64,
        size: i64,
        out: *mut u16,
    ) -> c_int;
    pub fn rapid_turns(
        down: *const u16,
        across: *const u16,
        row: *const i64,
        column: *const i64,
        first: i64,
        n: i64,
        size: i64,
        width: i64,
        out: *mut u16,
    ) -> c_int;
    pub fn rapid_tokens(
        from: *const u16,
        rows: i64,
        index: *const i64,
        n: i64,
        width: i64,
        out: *mut u16,
    ) -> c_int;
    pub fn rapid_attention(
        entries: *const i64,
        count: i64,
        first: i64,
        last: i64,
        heads: i64,
        cores: i64,
        most: i64,
        block: i64,
        hidden: i64,
        times: i64,
        words: i64,
        out: *mut u32,
    ) -> c_int;

    // live.c
    pub fn rapid_nn_order(
        down: *const u8,
        inner: i64,
        outputs: i64,
        groups: i64,
        slots: *mut u16,
    ) -> f64;
    pub fn rapid_nn_units(
        up: *const u8,
        down: *const u8,
        width: i64,
        inner: i64,
        columns: i64,
        slots: *const u16,
        units: i64,
        out: *mut u8,
        changed: *mut f64,
        up_bytes: u32,
    ) -> c_int;
    pub fn rapid_nn_rows_apart(
        in_: *const u8,
        width: i64,
        units: i64,
        first: *const u8,
        kept: i64,
        out: *mut u8,
        up_bytes: u32,
    ) -> c_int;

    // ngram.c
    pub fn rapid_ngram_places(
        fd: c_int,
        keys: *const u64,
        places: *const i32,
        count: i64,
        limit: i64,
        out: *mut u16,
    ) -> c_int;
    pub fn rapid_ngram_table(
        fd: c_int,
        keys: *const u64,
        count: i64,
        limit: i64,
        stop: *const i32,
        out: *mut u16,
    ) -> i64;

    // ngrams.c
    pub fn rapid_ngram_keys(
        hash: *const u64,
        tokens: *const i64,
        stride: i64,
        count: i64,
        keys: *mut u64,
    ) -> c_int;
    pub fn rapid_ngram_read(
        fd: c_int,
        table: *const u8,
        rows: i64,
        width: c_int,
        keys: *const u64,
        count: i64,
        out: *mut u16,
    ) -> i64;
    pub fn rapid_ngram_load(fd: c_int, table: *mut c_void, bytes: i64, stop: *const c_int)
        -> c_int;
    pub fn rapid_ngram_ahead(fd: c_int, width: c_int, keys: *const u64, count: i64);

    // engram.c
    pub fn rapid_engram_new(
        tokens: *const u64,
        count: i64,
        pad: i64,
        numbers: *const u64,
        on_card: i32,
        on_host: i32,
        table: *mut u16,
        limit: i64,
        read_fn: RapidEngramReadFn,
    ) -> *mut c_void;
    pub fn rapid_engram_delete(e: *mut c_void);
    pub fn rapid_engram_step(e: *mut c_void, fd: c_int, tokens: *const i64, n: c_int) -> c_int;
    pub fn rapid_engram_commands(
        e: *mut c_void,
        layer: c_int,
        begin: c_int,
        n: c_int,
        cache: u32,
        upload: u32,
        words: *mut u32,
        wanted: *mut i32,
    ) -> c_int;
    pub fn rapid_engram_rows(
        e: *mut c_void,
        layer: c_int,
        wanted: *const i32,
        count: c_int,
        out: *mut u16,
    ) -> c_int;
    pub fn rapid_engram_wait(e: *mut c_void) -> c_int;
    pub fn rapid_engram_counts(e: *mut c_void, out: *mut i64);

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
    pub fn rapid_sample_told(
        told: *const *const u32,
        form: *const RapidForm,
        opts: *const RapidOptions,
        u: f64,
    ) -> c_int;
    pub fn rapid_sample_rows(
        input: *const f32,
        n: c_int,
        o: *const RapidOptions,
        u: *const f64,
        output: *mut c_int,
    ) -> c_int;

    // places.c
    pub fn rapid_kernel_places(mode: c_int) -> c_int;
    pub fn rapid_kernel_places_try(
        count: c_int,
        kernels: *const c_int,
        rest: *const u32,
        big: *const u32,
        ring_size: u32,
        out: *mut i64,
    ) -> i64;

    // fabric.c
    pub fn rapid_prefetch_here(rank: c_int, count: c_int);
    pub fn rapid_prefetch_asked() -> c_int;
    pub fn rapid_pair_context(r: c_int, fd_in: c_int, fd_out: c_int) -> c_int;
}
