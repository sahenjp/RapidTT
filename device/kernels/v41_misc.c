// DeepSeek V4.1 compressor, slice, rows, halves, and bandwidth microbenchmarks.
// Pure freestanding C11 targeting Blackhole RV32IM via RapidTT device HAL.

#include "bh_cb.h"
#include "bh_compute.h"
#include "bh_dram.h"
#include "bh_noc.h"
#include "bh_regs.h"
#include "bh_ring.h"

// Blackhole SFPU opcodes absent from bh_regs.h.
#define V41_OPC_SFPABS    0x7Du
#define V41_OPC_SFPAND    0x7Eu
#define V41_OPC_SFPOR     0x7Fu
#define V41_OPC_SFPADD    0x85u
#define V41_OPC_SFPMUL    0x86u
#define V41_OPC_SFPTRANSP 0x8Cu
#define V41_OPC_SFPSHFT2  0x94u
#define V41_SFPSHFT2_ROR1 3u
#define V41_SFP_CC_NONE   4u
#define V41_SFP_ARG_IMM   1u
#define V41_SFP_FMT_I32   4u
#define V41_SFP_MOD_KEEP  BH_SFP_ADDR_MOD_KEEP

// Default compressor geometry (override via -D).
#ifndef V41_DSA_COMPRESS_WIDTH
#define V41_DSA_COMPRESS_WIDTH 512u
#endif
#ifndef V41_ATTN_CONTEXT
#define V41_ATTN_CONTEXT 32768u
#endif
#ifndef V41_ATTN_PREFIX
#define V41_ATTN_PREFIX 16384u
#endif
#ifndef V41_SLICE_CTRL
#define V41_SLICE_CTRL 0
#endif

#define COMP_WIDTH    ((uint32_t)(V41_DSA_COMPRESS_WIDTH))
#define COMP_CAPACITY ((uint32_t)(V41_ATTN_PREFIX))
#define COMP_PAIRED   (COMP_CAPACITY == ((uint32_t)(V41_ATTN_CONTEXT) / 2u))
#define COMP_LATENT   (COMP_WIDTH == 512u)
#define COMP_GATED    (COMP_PAIRED && COMP_LATENT)
#define COMP_GAMMA_AT (COMP_GATED ? 2048u : COMP_WIDTH)
#define COMP_PHASE_AT (COMP_GAMMA_AT + COMP_WIDTH)
#define COMP_TILES    ((COMP_PHASE_AT + 64u + 256u + 1023u) / 1024u)
#define COMP_META_AT  (COMP_TILES * 1024u - 256u)
#define COMP_VECS     (COMP_WIDTH / 32u)

#define COMP_ZERO_BASE 0x1000u  // Firmware-provided zero line in L1.

BH_INLINE uint64_t v41_clock64(void) {
    const uint32_t lo = bh_reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t hi = bh_reg_read(RISCV_DEBUG_REG_WALL_CLOCK_H);
    return ((uint64_t)hi << 32) | lo;
}

BH_INLINE void v41_sfp_load_at(uint32_t lreg, uint32_t row) {
    bh_tt(BH_TT(BH_OPC_SFPLOAD, (lreg << 20) | (V41_SFP_MOD_KEEP << 13) | row));
}

BH_INLINE void v41_sfp_store_at(uint32_t lreg, uint32_t row) {
    bh_tt(BH_TT(BH_OPC_SFPSTORE, (lreg << 20) | (V41_SFP_MOD_KEEP << 13) | row));
}

BH_INLINE void v41_sfp_add(uint32_t b, uint32_t c, uint32_t d, uint32_t mod) {
    bh_tt(BH_TT(V41_OPC_SFPADD, (BH_L_ONE << 16) | (b << 12) | (c << 8) | (d << 4) | mod));
}

BH_INLINE void v41_sfp_mul(uint32_t a, uint32_t b, uint32_t d) {
    bh_tt(BH_TT(V41_OPC_SFPMUL, (a << 16) | (b << 12) | (BH_L_ZERO << 8) | (d << 4)));
}

BH_INLINE void v41_sfp_ror1(uint32_t src, uint32_t dst) {
    bh_tt(BH_TT(V41_OPC_SFPSHFT2, (src << 8) | (dst << 4) | V41_SFPSHFT2_ROR1));
    bh_tt(BH_TT(BH_OPC_SFPNOP, 0));
}

BH_INLINE void v41_sfp_transp(void) {
    bh_tt(BH_TT(V41_OPC_SFPTRANSP, 0));
}

BH_INLINE uint32_t v41_read_cb_word(uint32_t cb, uint32_t tile, uint32_t word) {
    return *bh_l1(bh_cb_read_ptr(cb) + tile * bh_cb_page_bytes(cb) + word * 4u);
}

// Interleaves [cos0..31, sin0..31] into [(cos0,sin0)..(cos31,sin31)].
static void v41_interleave_phase(volatile uint32_t *dst, const volatile uint32_t *src) {
    for (uint32_t i = 0; i < 32u; ++i) {
        dst[2u * i] = src[i];
        dst[2u * i + 1u] = src[i + 32u];
    }
}

// Horizontal sum across each 16-element row (even+odd 8-lane subvectors) in L0.
BH_NOINLINE void v41_sfp_horiz_sum_l0(void) {
    bh_sfp_mov(0, 1);
    bh_sfp_mov(0, 2);
    bh_sfp_mov(0, 3);
    bh_sfp_set(4, 0);
    bh_sfp_set(5, 0);
    bh_sfp_set(6, 0);
    bh_sfp_set(7, 0);
    v41_sfp_transp();
    v41_sfp_add(0, 1, 0, 0);
    v41_sfp_add(2, 3, 2, 0);
    v41_sfp_add(0, 2, 0, 0);
    for (uint32_t s = 4u; s != 0u; s >>= 1) {
        bh_sfp_mov(0, 1);
        for (uint32_t j = 0; j < s; ++j) v41_sfp_ror1(1, 1);
        v41_sfp_add(0, 1, 0, 0);
    }
}

// Clamp Lreg[l] to [lo, hi] using SFPSWAP min/max.
BH_INLINE void v41_sfp_clamp(uint32_t l, uint32_t lo_bits, uint32_t hi_bits, uint32_t tmp) {
    bh_sfp_set(tmp, hi_bits);
    bh_sfp_sort(l, tmp);
    bh_sfp_set(tmp, lo_bits);
    bh_sfp_sort(tmp, l);
}

// Blends previous gated latent/gate pair (vectors 32..47) into 0..15.
BH_NOINLINE void v41_comp_blend_pair(void) {
    const uint32_t gate = 512u / 32u;
    const uint32_t prev = 1024u / 32u;
    bh_math_dst(0);
    bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));
    bh_sfpu_use(BH_SFPU_EXP);
    for (uint32_t i = 0; i < gate; ++i) {
        const uint32_t r_cur = 2u * i;
        const uint32_t r_gate = 2u * (gate + i);
        const uint32_t r_prev = 2u * (prev + i);
        const uint32_t r_pg = 2u * (prev + gate + i);
        v41_sfp_load_at(0, r_pg);
        v41_sfp_load_at(1, r_gate);
        bh_sfp_mad(BH_L_ONE, 1, 0, 0, BH_MAD_NEG_A);  // diff = prev_g - cur_g
        // Preserve sign of diff in L6 via stack slot (DST row 126).
        v41_sfp_store_at(0, 126);
        v41_sfp_load_at(6, 126);
        bh_sfp_mov(0, 5);
        bh_sfp(BH_OPC_SFPSETSGN, 1, 0, 0, 1);  // -|diff|
        v41_sfp_clamp(0, bh_f32_to_u32(-80.0f), bh_f32_to_u32(0.0f), 4);
        bh_sfp_set(7, BH_EXP_ROUNDER);
        bh_sfp_exp_body();  // L2 = exp(-|diff|)
        // sigmoid(diff) = 1/(1+t) if diff>=0 else t/(1+t).
        v41_sfp_add(BH_L_ONE, 2, 1, 0);
        bh_tt(BH_TT(BH_OPC_SFPARECIP, (1 << 8) | (3 << 4)));
        bh_sfp_set(4, 0x40000000u);
        for (uint32_t k = 0; k < 2u; ++k) {
            bh_sfp_mad(1, 3, 4, 5, BH_MAD_NEG_A);
            bh_sfp_mad(3, 5, BH_L_ZERO, 3, 0);
        }
        bh_sfp_if(6, BH_SFP_IF_NEGATIVE);
        v41_sfp_mul(3, 2, 3);
        bh_sfp_endif();
        // out = p * prev + (1 - p) * cur
        v41_sfp_load_at(0, r_prev);
        v41_sfp_load_at(1, r_cur);
        bh_sfp_mad(BH_L_ONE, 3, BH_L_ONE, 4, BH_MAD_NEG_A);
        bh_sfp_mad(3, 0, BH_L_ZERO, 5, 0);
        bh_sfp_mad(4, 1, 5, 5, 0);
        v41_sfp_store_at(5, r_cur);
    }
}

// Computes rsqrt(L0) into L1 using fast magic guess + 2 Newton steps.
BH_NOINLINE void v41_sfp_rsqrt_l0_to_l1(void) {
    bh_sfpu_use(BH_SFPU_RSQRT);
    bh_sfp_mad(0, BH_L_ONE, BH_L_ZERO, 0, 0);
    bh_sfp(BH_OPC_SFPSHFT, 0xFFFu, 0, 1, 5);
    bh_sfp(BH_OPC_SFPIADD, 0, BH_L_PRG0, 1, 6);
    bh_sfp_mad(0, 1, BH_L_ZERO, 2, 0);
    bh_sfp_mad(1, 2, BH_L_ZERO, 3, BH_MAD_NEG_A);
    bh_sfp_mad(BH_L_ONE, 3, BH_L_PRG2, 4, 0);
    bh_sfp_mad(3, 4, BH_L_PRG1, 4, 0);
    bh_sfp_mad(1, 4, BH_L_ZERO, 1, 0);
    bh_sfp_mad(0, 1, BH_L_ZERO, 2, 0);
    bh_sfp_mad(1, 2, BH_L_ONE, 3, BH_MAD_NEG_A);
    bh_sfp(BH_OPC_SFPDIVP2, 0xFFFu, 1, 4, 1);
    bh_sfp_mad(3, 4, 1, 1, 0);
}

// RMS-normalizes vectors [0..COMP_VECS-1], multiplies gamma, and rotates RoPE tail.
BH_NOINLINE void v41_comp_normalize_rotate(void) {
    const uint32_t gamma_vec = COMP_GAMMA_AT / 32u;
    const uint32_t phase_vec = COMP_PHASE_AT / 32u;
    bh_math_dst(0);
    bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));
    bh_sfp_set(0, 0);
    for (uint32_t i = 0; i < COMP_VECS; ++i) {
        v41_sfp_load_at(1, 2u * i);
        bh_sfp_mad(1, 1, 0, 0, 0);
    }
    v41_sfp_horiz_sum_l0();
    bh_sfp_set(2, bh_f32_to_u32(1.0f / (float)COMP_WIDTH));
    bh_sfp_set(3, bh_f32_to_u32(1.0e-20f));
    bh_sfp_mad(0, 2, 3, 0, 0);
    v41_sfp_rsqrt_l0_to_l1();
    v41_sfp_store_at(1, 2u * (COMP_META_AT / 32u));  // Spill inv across loop.
    for (uint32_t i = 0; i < COMP_VECS; ++i) {
        v41_sfp_load_at(0, 2u * i);
        v41_sfp_load_at(1, 2u * (COMP_META_AT / 32u));
        v41_sfp_load_at(2, 2u * (gamma_vec + i));
        v41_sfp_mul(0, 1, 0);
        v41_sfp_mul(0, 2, 0);
        v41_sfp_store_at(0, 2u * i);
    }
    // Rotate last 64 dims (2 vectors: even=real, odd=imag) by interleaved (cos, sin).
    const uint32_t src_v = COMP_VECS - 2u;
    const uint32_t dst_v = COMP_LATENT ? COMP_VECS : src_v;
    v41_sfp_load_at(0, 2u * src_v);
    v41_sfp_load_at(1, 2u * (src_v + 1u));
    v41_sfp_load_at(2, 2u * phase_vec);
    v41_sfp_load_at(3, 2u * (phase_vec + 1u));
    bh_sfp_mad(1, 3, BH_L_ZERO, 4, BH_MAD_NEG_A);
    bh_sfp_mad(0, 2, 4, 4, 0);  // x*c - y*s
    bh_sfp_mad(1, 2, BH_L_ZERO, 5, 0);
    bh_sfp_mad(0, 3, 5, 5, 0);  // x*s + y*c
    v41_sfp_store_at(4, 2u * dst_v);
    v41_sfp_store_at(5, 2u * (dst_v + 1u));
}

// Compressor compute kernel: optional gated pair blend, RMS norm, and RoPE tail.
void v41_compressor_compute_main(void) {
    const uint32_t tasks = bh_get_arg_u32(0);
    bh_compute_hw_startup(0, 0, 16);
    bh_copy_init(0);
    for (uint32_t i = 0; i < tasks; ++i) {
        bh_cb_wait_front(0, COMP_TILES);
        const bool merge = COMP_GATED && (v41_read_cb_word(0, COMP_TILES - 1u, COMP_META_AT % 1024u) != 0u);
        bh_tile_regs_acquire();
        for (uint32_t t = 0; t < COMP_TILES; ++t) bh_copy_tile(0, t, t);
        bh_cb_pop_front(0, COMP_TILES);
        if (bh_is_math()) {
            if (merge) v41_comp_blend_pair();
            v41_comp_normalize_rotate();
        }
        bh_tile_regs_commit();
        bh_cb_reserve_back(16, 1);
        bh_tile_regs_wait();
        bh_pack_tile(0, 16);
        bh_tile_regs_release();
        bh_cb_push_back(16, 1);
    }
}

// Compressor IO kernel: mover 0 (NCRISC) fetches row/ctrl/gamma/carry; mover 1 writes cache.
void v41_compressor_io_main(void) {
    const uint32_t bytes = COMP_WIDTH * 4u;
    const uint32_t first_row = bh_graph_first();
    const uint32_t total_rows = bh_graph_tasks();
    const uint32_t stride = bh_graph_stride();

    if (bh_noc_index() == 0u) {
        const bh_dram_accessor_t ctrl = bh_graph_mem(0, 1024u);
        const bh_dram_accessor_t src = bh_graph_mem(1, bytes);
        const uint64_t norm = bh_dram_noc_addr(&(const bh_dram_accessor_t){bh_graph_arg(2), bytes}, 0, 0);
        const uint32_t slots_idx = COMP_GATED ? 7u : (COMP_LATENT ? 5u : 4u);
        const uint32_t slots = bh_graph_arg(slots_idx);
        const uint32_t gate_off = COMP_GATED ? bh_graph_arg(slots_idx + 1u) : 0u;
        const bh_dram_accessor_t partial = bh_dram_init(COMP_GATED ? bh_graph_arg(5) : 0u, 4096u);

        for (uint32_t row = first_row; row < total_rows; row += stride) {
            bh_cb_reserve_back(0, COMP_TILES);
            bh_cb_reserve_back(8, 1);
            const uint32_t base = bh_cb_write_ptr(0);
            const uint32_t s8 = bh_cb_write_ptr(8);
            BH_L1_PTR buf = bh_l1(base);
            BH_L1_PTR meta = buf + COMP_META_AT;
            bh_noc_async_read(bh_dram_noc_addr(&ctrl, row, 0), base + COMP_META_AT * 4u, 1024u);
            bh_noc_async_read(bh_dram_noc_addr(&src, row, 0), base, bytes);
            bh_noc_async_read(norm, base + COMP_GAMMA_AT * 4u, bytes);
            bh_noc_read_barrier();

            const uint32_t pos = meta[0];
            const uint32_t slot = meta[1];
            const uint32_t prev_p1 = meta[2];
            const bool valid = pos < (uint32_t)V41_ATTN_CONTEXT && slot < slots;
            const uint32_t index = COMP_PAIRED ? (pos / 2u) : pos;
            const bool publish = valid && (!COMP_PAIRED || (pos & 1u));
            if (COMP_GATED && valid) {
                bh_noc_async_read(bh_dram_noc_addr(&src, row + gate_off, 0), base + bytes, bytes);
                bh_noc_read_barrier();
                const uint32_t carry = slot * 17u + (index % 17u);
                if (publish) {
                    if (prev_p1) {
                        const uint32_t prev = prev_p1 - 1u;
                        bh_noc_async_read(bh_dram_noc_addr(&src, prev, 0), base + 4096u, bytes);
                        bh_noc_async_read(bh_dram_noc_addr(&src, prev + gate_off, 0), base + 4096u + bytes, bytes);
                    } else {
                        bh_noc_async_read(bh_dram_noc_addr(&partial, carry, 0), base + 4096u, 4096u);
                    }
                    bh_noc_read_barrier();
                } else {
                    bh_noc_async_write(base, bh_dram_noc_addr(&partial, carry, 0), 4096u);
                    bh_noc_write_barrier();
                }
            }
            v41_interleave_phase(buf + COMP_PHASE_AT, meta + (COMP_PAIRED ? 144u : 80u));
            const uint32_t page = publish ? (slot * COMP_CAPACITY + index + 1u) : 0u;
            meta[0] = page;
            *bh_l1(s8) = page;
            bh_settle(s8);
            bh_cb_push_back(0, COMP_TILES);
            bh_cb_push_back(8, 1);
        }
    } else {
        const bh_dram_accessor_t cache = bh_graph_mem(3, bytes);
        const bh_dram_accessor_t norm_out = bh_graph_mem(4, bytes);
        for (uint32_t row = first_row; row < total_rows; row += stride) {
            bh_cb_wait_front(8, 1);
            const uint32_t page = *bh_l1(bh_cb_read_ptr(8));
            bh_cb_pop_front(8, 1);
            bh_cb_wait_front(16, 1);
            const uint32_t out = bh_cb_read_ptr(16);
            if (COMP_LATENT) {
                bh_noc_async_write(out, bh_dram_noc_addr(&norm_out, row, 0), bytes);
                if (page) {
                    bh_noc_async_write(out, bh_dram_noc_addr(&cache, page - 1u, 0), bytes - 256u);
                    bh_noc_async_write(out + bytes, bh_dram_noc_addr(&cache, page - 1u, bytes - 256u), 256u);
                }
                bh_noc_write_barrier();
            } else if (page) {
                bh_noc_async_write(out, bh_dram_noc_addr(&cache, page - 1u, 0), bytes);
                bh_noc_write_barrier();
            }
            bh_cb_pop_front(16, 1);
        }
    }
}

// Column slice copy and tensor-parallel repack between row-major and linear wire pages.
void v41_slice_main(void) {
    const uint32_t src_page = bh_graph_arg(2);
    const uint32_t dst_page = bh_graph_arg(3);
    const uint32_t width = bh_graph_arg(4);
    const uint32_t block = bh_graph_arg(5);
    const uint32_t src_off = bh_graph_arg(6);
    const uint32_t dst_off = bh_graph_arg(7);
    const bh_dram_accessor_t src = bh_graph_mem(0, src_page);
    const bh_dram_accessor_t dst = bh_graph_mem(1, dst_page);
    const uint32_t buf = bh_cb_write_ptr(bh_noc_index());
    for (uint32_t t = bh_graph_first(); t < bh_graph_tasks(); t += bh_graph_stride()) {
        const uint32_t i = t * block;
        const uint64_t from = (src_off == 0xFFFFFFFFu)
            ? bh_dram_noc_addr(&src, i / src_page, i % src_page)
            : bh_dram_noc_addr(&src, i / width, src_off + (i % width));
        const uint64_t to = (dst_off == 0xFFFFFFFFu)
            ? bh_dram_noc_addr(&dst, i / dst_page, i % dst_page)
            : bh_dram_noc_addr(&dst, i / width, dst_off + (i % width));
        bh_noc_async_read(from, buf, block);
        bh_noc_read_barrier();
        bh_noc_async_write(buf, to, block);
        bh_noc_write_barrier();
    }
}

// Copies a contiguous slice of rows with optional control-link rebasing.
void v41_rows_main(void) {
    const uint32_t pitch = bh_graph_arg(2);
    const uint32_t block = bh_graph_arg(3);
    const uint32_t from = bh_graph_arg(4);
    const uint32_t to = bh_graph_arg(5);
    const uint32_t tasks = bh_graph_tasks();
    const bh_dram_accessor_t src = bh_graph_mem(0, pitch);
    const bh_dram_accessor_t dst = bh_graph_mem(1, pitch);
    const uint32_t buf_addr = bh_cb_write_ptr(bh_noc_index());
    BH_L1_PTR buf = bh_l1(buf_addr);
    for (uint32_t i = bh_graph_first(); i < tasks; i += bh_graph_stride()) {
        const uint32_t page = (i * block) / pitch;
        const uint32_t off = (i * block) % pitch;
        bh_noc_async_read(bh_dram_noc_addr(&src, from + page, off), buf_addr, block);
        bh_noc_read_barrier();
#if V41_SLICE_CTRL
        bh_invalidate_l1();
        for (uint32_t j = 2u; j <= 3u; ++j) {
            const uint32_t link = buf[j];
            buf[j] = (link > from && link <= from + tasks) ? (link - from) : 0u;
        }
#else
        (void)buf;
#endif
        bh_noc_async_write(buf_addr, bh_dram_noc_addr(&dst, to + page, off), block);
        bh_noc_write_barrier();
    }
}

// Concatenates two equal K halves in 2 KiB pages for O_b.
void v41_halves_main(void) {
    const uint32_t buf = bh_cb_write_ptr(bh_noc_index());
    const uint32_t src_pitch = bh_graph_arg(3);
    const uint32_t dst_pitch = bh_graph_arg(4);
    const uint32_t tasks = bh_graph_tasks();
    const uint32_t half = tasks / 2u;
    const bh_dram_accessor_t s0 = bh_graph_mem(0, src_pitch);
    const bh_dram_accessor_t s1 = bh_graph_mem(1, src_pitch);
    const bh_dram_accessor_t dst = bh_graph_mem(2, dst_pitch);
    if (src_pitch == 2048u && dst_pitch == 2048u) {
        for (uint32_t t = bh_graph_first(); t < tasks; t += bh_graph_stride()) {
            const uint64_t from = (t < half) ? bh_dram_noc_addr(&s0, t, 0) : bh_dram_noc_addr(&s1, t - half, 0);
            bh_noc_async_read(from, buf, 2048u);
            bh_noc_read_barrier();
            bh_noc_async_write(buf, bh_dram_noc_addr(&dst, t, 0), 2048u);
            bh_noc_write_barrier();
        }
    } else {
        for (uint32_t t = bh_graph_first(); t < tasks; t += bh_graph_stride()) {
            const uint32_t idx = (t < half) ? t : (t - half);
            const uint32_t i = idx * 2048u;
            const uint32_t j = t * 2048u;
            const bh_dram_accessor_t *src = (t < half) ? &s0 : &s1;
            bh_noc_async_read(bh_dram_noc_addr(src, i / src_pitch, i % src_pitch), buf, 2048u);
            bh_noc_read_barrier();
            bh_noc_async_write(buf, bh_dram_noc_addr(&dst, j / dst_pitch, j % dst_pitch), 2048u);
            bh_noc_write_barrier();
        }
    }
}

// Issues a PCIe NOC read splitting at 16 KiB bursts and 32-bit carry boundaries.
static void v41_pcie_read(uint32_t xy, uint64_t src, uint32_t dst, uint32_t bytes) {
    while (bytes) {
        uint32_t burst = bytes < BH_NOC_MAX_BURST ? bytes : BH_NOC_MAX_BURST;
        const uint32_t until_carry = 0u - (uint32_t)src;
        if (until_carry && until_carry < burst) burst = until_carry;
        // Bit 60 marks translated PCIe addressing on Blackhole.
        const uint64_t addr = (1ULL << 60) | ((uint64_t)xy << BH_NOC_COORD_SHIFT) | (src & 0xFFFFFFFFFULL);
        bh_noc_async_read(addr, dst, burst);
        src += burst;
        dst += burst;
        bytes -= burst;
    }
}

// PCIe host-pinned DMA -> L1 bandwidth microbenchmark.
void speed_host_main(void) {
    const uint32_t task = bh_graph_first();
    if (task >= bh_graph_tasks()) return;
    const uint32_t segment = bh_graph_arg(3);
    const uint32_t chunk = bh_graph_arg(4);
    const uint32_t k = bh_graph_arg(5);
    const uint32_t total = bh_graph_arg(6);
    const uint32_t stride = bh_graph_arg(7);
    const uint32_t fill = bh_graph_arg(8);
    const uint32_t ring = bh_graph_arg(9);
    const uint32_t base = bh_graph_arg(10);
    const uint32_t page = bh_graph_arg(11);
    const uint32_t sink_pages = bh_graph_arg(12);
    const bh_dram_accessor_t table = bh_graph_mem(0, 64u);
    const bh_dram_accessor_t out = bh_graph_mem(1, 64u);
    const bh_dram_accessor_t sink = bh_graph_mem(2, page);
    const uint32_t row_addr = bh_cb_write_ptr(bh_noc_index());
    BH_L1_PTR row = bh_l1(row_addr);

    bh_noc_async_read(bh_dram_noc_addr(&table, segment, 0), row_addr, 64u);
    bh_noc_read_barrier();
    const uint32_t xy = row[2];
    const uint32_t length = row[3];
    const uint64_t origin = ((uint64_t)row[1] << 32) | row[0];
    const uint32_t dst0 = row_addr + 64u;
    const uint32_t start = base + task * stride;
    uint32_t offset = start, done = 0, at = 0, groups = 0, sinkp = task * 61u;

    const uint64_t t0 = v41_clock64();
    while (done < total && chunk && k) {
        const uint32_t first = fill ? 0u : at;
        if (fill) at = 0;
        uint32_t got = 0;
        for (uint32_t j = 0; j < k && done < total; ++j) {
            const uint32_t n = (total - done < chunk) ? (total - done) : chunk;
            if (offset + n > length) offset = start % 4096u;
            if (at + n > ring) at = 0;
            v41_pcie_read(xy, origin + offset, dst0 + at, n);
            offset += n;
            at += n;
            done += n;
            got += n;
        }
        bh_noc_read_barrier();
        if (fill) {
            for (uint32_t p = 0; p + page <= got; p += page) {
                bh_noc_async_write(dst0 + first + p, bh_dram_noc_addr(&sink, sinkp % sink_pages, 0), page);
                ++sinkp;
            }
            bh_noc_write_barrier();
        }
        ++groups;
    }
    const uint64_t t1 = v41_clock64();

    row[0] = (uint32_t)t0;
    row[1] = (uint32_t)(t0 >> 32);
    row[2] = (uint32_t)t1;
    row[3] = (uint32_t)(t1 >> 32);
    row[4] = done;
    row[5] = groups;
    row[6] = task;
    row[7] = bh_noc_index();
    bh_settle(row_addr + 28u);
    bh_noc_async_write(row_addr, bh_dram_noc_addr(&out, task, 0), 64u);
    bh_noc_write_barrier();
}

#define GDDR_META_BYTES 8192u

BH_INLINE uint32_t v41_word_hash(uint32_t i) {
    return (i * 2654435761u) ^ 0x5BD1E995u;
}

static void v41_gddr_finish(uint32_t id, uint32_t depth, uint32_t check, uint32_t cap,
                            uint32_t piece, BH_L1_PTR meta, uint32_t *counts, uint32_t *errors) {
    if (depth > 1u) bh_noc_read_barrier_trid(1u + (id % depth));
    else bh_noc_read_barrier();
    if (check) {
        bh_invalidate_l1();
        const uint32_t slot = (id % depth) * cap;
        for (uint32_t k = 0; k < counts[id % depth]; ++k) {
            const uint32_t dst = meta[3u * (slot + k)];
            if (*bh_l1(dst) != meta[3u * (slot + k) + 1u]) ++(*errors);
            if (*bh_l1(dst + piece - 4u) != meta[3u * (slot + k) + 2u]) ++(*errors);
        }
    }
    counts[id % depth] = 0;
}

// GDDR -> L1 weight-streaming bandwidth microbenchmark with optional trid pipelining.
void speed_gddr_main(void) {
    const uint32_t side = bh_get_arg_u32(0);
    const uint32_t base = bh_get_arg_u32(1);
    const uint32_t pitch = bh_get_arg_u32(2);
    const uint32_t res_base = bh_get_arg_u32(3);
    const uint32_t res_row = bh_get_arg_u32(4);
    const uint32_t first = bh_get_arg_u32(5);
    const uint32_t units = bh_get_arg_u32(6);
    const uint32_t blocks = bh_get_arg_u32(7);
    const uint32_t stride = bh_get_arg_u32(8);
    const uint32_t step = bh_get_arg_u32(9);
    const uint32_t req_units = bh_get_arg_u32(10);
    const uint32_t parts = bh_get_arg_u32(11);
    const uint32_t owner = bh_get_arg_u32(12);
    const uint32_t window = bh_get_arg_u32(13);
    const uint32_t depth = bh_get_arg_u32(14);
    const uint32_t check = bh_get_arg_u32(15);

    const bh_dram_accessor_t w = bh_dram_init(base, pitch);
    const bh_dram_accessor_t res = bh_dram_init(res_base, 128u);
    const uint32_t ring = (bh_cb_write_ptr(side) + 63u) & ~63u;
    BH_L1_PTR rec = bh_l1(ring);
    BH_L1_PTR meta = bh_l1(ring + 128u);
    const uint32_t slots = ring + 128u + GDDR_META_BYTES;

    const uint32_t request_bytes = req_units * pitch;
    const uint32_t piece = request_bytes / parts;
    const uint32_t pitch_words = pitch / 4u;
    const uint32_t per_window = window * parts;
    const bool alternates = (owner == 4u) || (blocks == 0u) || ((blocks % window) == 0u);
    const uint32_t cap = (owner <= 1u) ? per_window
        : (owner == 3u) ? (per_window / 2u)
        : alternates ? (((window + 1u) / 2u) * parts) : per_window;
    const uint32_t requests = units / req_units;

    uint32_t pieces = 0, errors = 0;
    uint32_t wid = 0, oldest = 0, in_win = 0, wslot = 0, owned = 0;
    uint32_t counts[16] = {0};
    uint32_t page = first, stripe_page = first, b = 0;

    const uint64_t t0 = v41_clock64();
    for (uint32_t r = 0; r < requests; ++r) {
        if (in_win == 0u && depth > 1u) {
            if (wid - oldest == depth) {
                v41_gddr_finish(oldest, depth, check, cap, piece, meta, counts, &errors);
                ++oldest;
            }
            bh_noc_read_set_trid(1u + (wid % depth));
        }
        for (uint32_t q = 0; q < parts; ++q) {
            bool mine;
            if (owner == 0u) mine = (side == 0u);
            else if (owner == 1u) mine = (side == 1u);
            else if (owner == 2u) mine = (((blocks ? b : r) & 1u) == side);
            else if (owner == 3u) mine = ((q & 1u) == side);
            else mine = ((r & 1u) == side);
            if (!mine) continue;
            const uint32_t slot = wslot * cap + owned;
            const uint32_t dst = slots + slot * piece;
            const uint32_t offset = (req_units == 1u) ? (q * piece) : 0u;
            bh_noc_async_read(bh_dram_noc_addr(&w, page, offset), dst, piece);
            if (check) {
                const uint32_t head = page * pitch_words + offset / 4u;
                const uint32_t tail = (req_units == 1u)
                    ? (head + piece / 4u - 1u)
                    : ((page + step * (req_units - 1u)) * pitch_words + pitch_words - 1u);
                meta[3u * slot] = dst;
                meta[3u * slot + 1u] = v41_word_hash(head);
                meta[3u * slot + 2u] = v41_word_hash(tail);
            }
            ++owned;
            ++pieces;
        }
        if (blocks) {
            page += step;
            if (++b == blocks) {
                b = 0;
                stripe_page += stride;
                page = stripe_page;
            }
        } else {
            page += step * req_units;
        }
        if (++in_win == window) {
            counts[wslot] = owned;
            ++wid;
            if (++wslot == depth) wslot = 0;
            in_win = 0;
            owned = 0;
            if (depth == 1u) {
                v41_gddr_finish(oldest, depth, check, cap, piece, meta, counts, &errors);
                ++oldest;
            }
        }
    }
    if (in_win) {
        counts[wslot] = owned;
        ++wid;
        if (depth == 1u) {
            v41_gddr_finish(oldest, depth, check, cap, piece, meta, counts, &errors);
            ++oldest;
        }
    }
    while (oldest < wid) {
        v41_gddr_finish(oldest, depth, check, cap, piece, meta, counts, &errors);
        ++oldest;
    }
    bh_noc_read_barrier();
    if (depth > 1u) bh_noc_read_set_trid(0);
    const uint64_t t1 = v41_clock64();

    rec[0] = requests ? (uint32_t)t0 : 0u;
    rec[1] = requests ? (uint32_t)(t0 >> 32) : 0u;
    rec[2] = requests ? (uint32_t)t1 : 0u;
    rec[3] = requests ? (uint32_t)(t1 >> 32) : 0u;
    rec[4] = pieces;
    rec[5] = errors;
    rec[6] = side;
    rec[7] = bh_noc_index();
    rec[8] = BH_NUM_DRAM_BANKS;
    for (uint32_t i = 0; i < 8u; ++i)
        rec[9u + i] = (i < BH_NUM_DRAM_BANKS) ? bh_launch()->dram_xy[bh_noc_index()][i] : 0u;
    bh_settle(ring + 64u);
    bh_noc_async_write(ring, bh_dram_noc_addr(&res, res_row, 0), 128u);
    bh_noc_write_barrier();
}
