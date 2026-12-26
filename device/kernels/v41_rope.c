// DeepSeek V4.1 decoupled RoPE, SFPU grid products, and FPU row/band products.
// Pure freestanding C11 targeting Blackhole RV32IM via RapidTT device HAL.

#include "bh_cb.h"
#include "bh_compute.h"
#include "bh_dram.h"
#include "bh_noc.h"
#include "bh_regs.h"
#include "bh_ring.h"

#define V41_OPC_SFPAND    0x7Eu
#define V41_OPC_SFPADD    0x85u
#define V41_OPC_SFPMUL    0x86u
#define V41_OPC_SFPTRANSP 0x8Cu
#define V41_OPC_SFPSHFT2  0x94u
#define V41_SFPSHFT2_ROR1 3u
#define V41_SFP_ARG_IMM   1u
#define V41_SFP_ARG_VC    4u
#define V41_SFP_MOD_KEEP  BH_SFP_ADDR_MOD_KEEP
#define V41_SFP_CC_NONE   4u
#define V41_SFP_CC_GTE0   8u

#ifndef V41_DSA_INVERSE
#define V41_DSA_INVERSE 0
#endif
#ifndef V41_ATTN_CONTEXT
#define V41_ATTN_CONTEXT 32768u
#endif
#ifndef V41_ATTN_PREFIX
#define V41_ATTN_PREFIX 16384u
#endif
#ifndef V41_VEC_HC
#define V41_VEC_HC 0
#endif

#define ROPE_PHASE_OFF ((V41_ATTN_PREFIX ? 80u : 16u) * 4u)
#define ROPE_COEFFS    128u
#define ROPE_HEAD      512u
#define ROPE_DATA_VEC  (ROPE_COEFFS / 32u)
#define ROPE_HEADS     64u

BH_INLINE void rp_sfp_load(uint32_t lreg, uint32_t row) {
    bh_tt(BH_TT(BH_OPC_SFPLOAD, (lreg << 20) | (V41_SFP_MOD_KEEP << 13) | row));
}

BH_INLINE void rp_sfp_store(uint32_t lreg, uint32_t row) {
    bh_tt(BH_TT(BH_OPC_SFPSTORE, (lreg << 20) | (V41_SFP_MOD_KEEP << 13) | row));
}

BH_INLINE void rp_sfp_add(uint32_t b, uint32_t c, uint32_t d) {
    bh_tt(BH_TT(V41_OPC_SFPADD, (BH_L_ONE << 16) | (b << 12) | (c << 8) | (d << 4)));
}

BH_INLINE void rp_sfp_mul(uint32_t a, uint32_t b, uint32_t d) {
    bh_tt(BH_TT(V41_OPC_SFPMUL, (a << 16) | (b << 12) | (BH_L_ZERO << 8) | (d << 4)));
}

BH_INLINE void rp_sfp_ror1(uint32_t src, uint32_t dst) {
    bh_tt(BH_TT(V41_OPC_SFPSHFT2, (src << 8) | (dst << 4) | V41_SFPSHFT2_ROR1));
    bh_tt(BH_TT(BH_OPC_SFPNOP, 0));
}

BH_INLINE void rp_sfp_transp(void) {
    bh_tt(BH_TT(V41_OPC_SFPTRANSP, 0));
}

static void rp_interleave_phase(uint32_t base) {
    BH_L1_PTR dst = bh_l1(base);
    for (uint32_t i = 0; i < 32u; ++i) {
        dst[2u * i] = dst[64u + i];
        dst[2u * i + 1u] = dst[96u + i];
    }
}

// Decoupled RoPE IO: mover 0 reads coeffs/phase + head tiles; mover 1 writes rotated output.
void v41_rope_io_main(void) {
    const bool inverse = V41_DSA_INVERSE != 0;
    const uint32_t m = ROPE_HEADS < 32u ? ROPE_HEADS : 32u;
    const bh_dram_accessor_t aux = bh_graph_mem(0, inverse ? 1024u : ROPE_COEFFS * 4u);
    const bh_dram_accessor_t src = bh_graph_mem(1, inverse ? (m * 128u) : (34560u * 4u));
    const bh_dram_accessor_t dst = bh_graph_mem(2, inverse ? 8192u : 2048u);

    for (uint32_t task = bh_graph_first(); task < bh_graph_tasks(); task += bh_graph_stride()) {
        const uint32_t r = task / ROPE_HEADS;
        if (bh_noc_index() == 0u) {
            bh_cb_reserve_back(0, 1);
            const uint32_t p = bh_cb_write_ptr(0);
            const uint32_t x = p + ROPE_COEFFS * 4u;
            if (inverse) {
                bh_cb_reserve_back(8, 1);
                bh_noc_async_read(bh_dram_noc_addr(&aux, r, 0), bh_cb_write_ptr(8), 64u);
                bh_noc_async_read(bh_dram_noc_addr(&aux, r, ROPE_PHASE_OFF), p + 256u, 256u);
                const uint32_t line = ((task % m) / 16u) * 2048u + (task % 16u) * 64u;
                for (uint32_t i = 0; i < 16u; ++i) {
                    const uint32_t page = (task / m) * 16u + i;
                    bh_noc_async_read(bh_dram_noc_addr(&src, page, line), x + i * 128u, 64u);
                    bh_noc_async_read(bh_dram_noc_addr(&src, page, line + 1024u), x + i * 128u + 64u, 64u);
                }
                bh_noc_read_barrier();
                rp_interleave_phase(p);
                bh_settle(p + 252u);
                bh_cb_push_back(8, 1);
            } else {
                bh_noc_async_read(bh_dram_noc_addr(&aux, r, 0), p, ROPE_COEFFS * 4u);
                bh_noc_async_read(bh_dram_noc_addr(&src, r, (task % ROPE_HEADS) * 2048u), x, 2048u);
                bh_noc_read_barrier();
            }
            bh_cb_push_back(0, 1);
        } else {
            bh_cb_wait_front(16, 1);
            const uint32_t p = bh_cb_read_ptr(16);
            if (inverse) {
                bh_cb_wait_front(8, 1);
                BH_L1_PTR meta = bh_l1(bh_cb_read_ptr(8));
                const bool valid = meta[0] < (uint32_t)V41_ATTN_CONTEXT && meta[1] < bh_graph_arg(3);
                bh_cb_pop_front(8, 1);
                if (valid)
                    bh_noc_async_write(p + ROPE_COEFFS * 2u, bh_dram_noc_addr(&dst, task / 8u, (task % 8u) * 1024u), 1024u);
            } else {
                bh_noc_async_write(p + ROPE_COEFFS * 4u, bh_dram_noc_addr(&dst, task, 0), 2048u);
            }
            bh_noc_write_barrier();
            bh_cb_pop_front(16, 1);
        }
    }
}

// Forward (RMS scale + RoPE tail) or inverse RoPE rotation on DST tile 0.
static void rp_rotate_math(void) {
    const bool inverse = V41_DSA_INVERSE != 0;
    const uint32_t vecs = ROPE_HEAD / 32u;
    const uint32_t tail = ROPE_DATA_VEC + vecs - 2u;
    bh_math_dst(0);
    bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));
    if (!inverse) {
        rp_sfp_load(2, 4u);  // Broadcast inverse RMS at vector 2.
        for (uint32_t i = 0; i < vecs; ++i) {
            rp_sfp_load(0, 2u * (ROPE_DATA_VEC + i));
            rp_sfp_mul(0, 2, 0);
            rp_sfp_store(0, 2u * (ROPE_DATA_VEC + i));
        }
    }
    rp_sfp_load(0, 2u * tail);
    rp_sfp_load(1, 2u * (tail + 1u));
    rp_sfp_load(2, 0);
    rp_sfp_load(3, 2);
    if (inverse) bh_sfp(BH_OPC_SFPSETSGN, 1, 3, 3, 1);  // Negate sin for inverse.
    bh_sfp_mad(1, 3, BH_L_ZERO, 4, BH_MAD_NEG_A);
    bh_sfp_mad(0, 2, 4, 4, 0);  // a*c - b*s
    bh_sfp_mad(1, 2, BH_L_ZERO, 5, 0);
    bh_sfp_mad(0, 3, 5, 5, 0);  // a*s + b*c
    rp_sfp_store(4, 2u * tail);
    rp_sfp_store(5, 2u * (tail + 1u));
}

// Decoupled RoPE compute kernel: CB 0 -> rotate -> CB 16.
void v41_rope_compute_main(void) {
    const uint32_t tasks = bh_get_arg_u32(0);
    bh_compute_hw_startup(0, 0, 16);
    bh_copy_init(0);
    for (uint32_t task = 0; task < tasks; ++task) {
        bh_cb_wait_front(0, 1);
        bh_tile_regs_acquire();
        bh_copy_tile(0, 0, 0);
        bh_cb_pop_front(0, 1);
        if (bh_is_math()) rp_rotate_math();
        bh_tile_regs_commit();
        bh_cb_reserve_back(16, 1);
        bh_tile_regs_wait();
        bh_pack_tile(0, 16);
        bh_tile_regs_release();
        bh_cb_push_back(16, 1);
    }
}

// DST layout for SFPU grid dot64: [0] inputs, [1] weights, [2] spill, [3] sums.
#define SG_SPILL 128u
#define SG_SUMS  192u

// Accumulates 64-wide FP32 dot product across 4 outputs using lane swap + transpose.
static void sg_dot64(uint32_t face, uint32_t input, uint32_t band) {
    const uint32_t w = 64u + band;
    rp_sfp_load(4, input + band);
    rp_sfp_load(5, input + band + 2u);
    bh_sfp(BH_OPC_SFPSHFT, 28u, 15u, 6u, V41_SFP_ARG_IMM | V41_SFP_ARG_VC);  // LTILEID >> 4 sign
    bh_sfp_if(6, BH_SFP_IF_NEGATIVE);
    bh_sfp(BH_OPC_SFPSWAP, 0, 5, 4, 0);
    bh_sfp_endif();
    rp_sfp_ror1(5, 5);
    rp_sfp_load(0, w);
    rp_sfp_ror1(5, 5);
    rp_sfp_load(1, w + 16u);
    rp_sfp_ror1(5, 5);
    rp_sfp_load(2, w + 32u);
    rp_sfp_ror1(5, 5);
    rp_sfp_load(3, w + 48u);
    bh_sfp_if(6, BH_SFP_IF_NEGATIVE);
    bh_sfp(BH_OPC_SFPSWAP, 0, 5, 4, 0);
    bh_sfp_endif();

    rp_sfp_mul(4, 3, 3);
    rp_sfp_mul(4, 0, 0);
    rp_sfp_mul(4, 1, 1);
    rp_sfp_mul(4, 2, 2);
    rp_sfp_store(3, SG_SPILL);
    rp_sfp_load(4, w + 2u);
    rp_sfp_load(3, w + 18u);
    rp_sfp_load(6, w + 34u);
    rp_sfp_load(7, w + 50u);
    rp_sfp_mul(5, 4, 4);
    rp_sfp_mul(5, 6, 6);
    rp_sfp_mul(5, 7, 7);
    rp_sfp_mul(5, 3, 5);
    rp_sfp_load(3, SG_SPILL);

    rp_sfp_transp();
    rp_sfp_store(7, SG_SPILL);
    rp_sfp_load(7, SG_SUMS + face);
    rp_sfp_add(7, 0, 7);
    rp_sfp_add(7, 4, 7);
    rp_sfp_add(7, 1, 7);
    rp_sfp_add(7, 5, 7);
    rp_sfp_load(0, SG_SPILL);
    rp_sfp_add(7, 2, 7);
    rp_sfp_add(7, 6, 7);
    rp_sfp_add(7, 3, 7);
    rp_sfp_add(7, 0, 7);
    rp_sfp_store(7, SG_SUMS + face);
}

// Left-to-right FP32 fold over 8 lanes per output subvector.
static void sg_fold_math(uint32_t rows) {
    bh_math_dst(0);
    bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));
    for (uint32_t face = 0; face < 16u * rows; face += 16u) {
        rp_sfp_load(0, SG_SUMS + face);
        bh_sfp_mov(0, 1);
        for (uint32_t j = 0; j < 4u; ++j) rp_sfp_ror1(1, 1);
        bh_sfp_set(2, 0);
        for (uint32_t pair = 0; pair < 4u; ++pair) {
            if (pair) rp_sfp_ror1(2, 2);
            rp_sfp_add(2, 0, 2);
            rp_sfp_add(2, 1, 2);
        }
        rp_sfp_store(2, SG_SUMS + face);
    }
}

// SFPU grid vector-matrix product compute kernel (CB 0 x CB 1 -> CB 16).
void v41_sfpu_grid_compute_main(void) {
    const uint32_t blocks = bh_get_arg_u32(0);
    const uint32_t rows = bh_get_arg_u32(1);
    bh_compute_hw_startup(0, 0, 16);
    bh_copy_init(0);
    bh_tile_regs_acquire();
    for (uint32_t b = 0; b < blocks; ++b) {
        if ((b & 3u) == 0u) {
            bh_cb_wait_front(0, 1);
            bh_copy_tile(0, 0, 0);
            bh_cb_pop_front(0, 1);
        }
        bh_cb_wait_front(1, 1);
        bh_copy_tile(1, 0, 1);
        bh_cb_pop_front(1, 1);
        if (bh_is_math()) {
            const uint32_t off = (b & 3u) * 16u;
            bh_math_dst(0);
            bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));
            for (uint32_t face = 0; face < 16u * rows; face += 16u) {
                if (b == 0u) rp_sfp_store(BH_L_ZERO, SG_SUMS + face);
                sg_dot64(face, face + off, 0u);
                sg_dot64(face, face + off, 4u);
                sg_dot64(face, face + off, 8u);
                sg_dot64(face, face + off, 12u);
            }
        }
    }
    if (bh_is_math()) sg_fold_math(rows);
    bh_tile_regs_commit();
    bh_cb_reserve_back(16, 1);
    bh_tile_regs_wait();
    bh_pack_tile(3, 16);
    bh_tile_regs_release();
    bh_cb_push_back(16, 1);
}

BH_INLINE void rp_sfp_and(uint32_t vb, uint32_t vc, uint32_t vd, uint32_t mod1) {
    bh_tt(BH_TT(V41_OPC_SFPAND, (vb << 12) | (vc << 8) | (vd << 4) | mod1));
}

// Prepares FPU activation high/low BF16 planes (for non-HC router) and row poison flag.
static void fp_prepare_math(uint32_t half_pages) {
    bh_math_dst(0);
    bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));
    for (uint32_t half = 0; half < 2u; ++half) {
        bh_sfp_set(4, 0);  // bad flag
        for (uint32_t f = 0; f < 8u * half_pages; ++f) {
            for (uint32_t parity = 0; parity < 2u; ++parity) {
                const uint32_t i = 4u * f + 2u * half + parity;
                rp_sfp_load(0, 2u * i);
                // Unbiased exp >= 128 marks inf or NaN; latch row poison.
                bh_sfp(BH_OPC_SFPEXEXP, 0, 0, 1, 0);
                bh_sfp(BH_OPC_SFPIADD, 0xF80u, 1, 1, V41_SFP_ARG_IMM | V41_SFP_CC_GTE0);
                bh_sfp_mov(BH_L_ONE, 4);
                bh_sfp_endif();
                if (!V41_VEC_HC) {
                    // Round-to-nearest-even split into high BF16 plane and residual plane.
                    bh_sfp(BH_OPC_SFPSHFT, 0xFF0u, 0, 3, V41_SFP_ARG_IMM | V41_SFP_ARG_VC);
                    bh_sfp_set(6, 1u);
                    rp_sfp_and(6, 3, 3, 1);
                    bh_sfp(BH_OPC_SFPIADD, 0, 3, 3, V41_SFP_CC_NONE);
                    bh_sfp_set(2, 0x7FFFu);
                    bh_sfp(BH_OPC_SFPIADD, 0, 2, 3, V41_SFP_CC_NONE);
                    bh_sfp(BH_OPC_SFPIADD, 0, 0, 3, V41_SFP_CC_NONE);
                    bh_sfp_set(6, 0xFFFF0000u);
                    rp_sfp_and(6, 3, 3, 1);  // hi
                    bh_sfp_mad(BH_L_ONE, 3, 0, 2, BH_MAD_NEG_A);  // x - hi
                    rp_sfp_store(3, 2u * i);
                    rp_sfp_store(2, 2u * (i + 32u));
                }
            }
        }
        for (uint32_t off = 4u; off != 0u; off >>= 1) {
            bh_sfp_mov(4, 1);
            for (uint32_t j = 0; j < off; ++j) rp_sfp_ror1(1, 1);
            rp_sfp_add(4, 1, 4);
        }
        rp_sfp_store(4, 2u * (64u + 2u * half));
        rp_sfp_store(4, 2u * (65u + 2u * half));
    }
}

// Folds partial FPU matmul bands (40 partials for HC, 5 for router) into tile 0.
static void fp_fold_math(uint32_t page) {
    const uint32_t stride = V41_VEC_HC ? 2u : 4u;
    const uint32_t count = V41_VEC_HC ? (page == 2u ? 8u : 16u) : 5u;
    bh_math_dst(0);
    bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));
    for (uint32_t j = 0; j < stride; ++j) {
        rp_sfp_load(0, 2u * (32u + j));
        for (uint32_t i = 1u; i < count; ++i) {
            rp_sfp_load(1, 2u * (32u + j + i * stride));
            rp_sfp_add(0, 1, 0);
        }
        if (page) {
            rp_sfp_load(1, 2u * j);
            rp_sfp_add(0, 1, 0);
        }
        rp_sfp_store(0, 2u * j);
    }
}

// FPU products compute kernel: packs activation planes, multiplies weights, folds partials.
void v41_fpu_products_compute_main(void) {
    const uint32_t role = bh_get_arg_u32(0);
    const uint32_t half_pages = V41_VEC_HC ? 2u : 1u;
    if (role == 0u) {
        // Activation preparation & poison check.
        bh_compute_hw_startup(5, 5, 17);
        bh_copy_init(5);
        for (uint32_t cb = 5u; cb <= 6u; ++cb) {
            bh_cb_wait_front(cb, half_pages);
            bh_tile_regs_acquire();
            for (uint32_t i = 0; i < half_pages; ++i) bh_copy_tile(cb, i, i);
            bh_cb_pop_front(cb, half_pages);
            if (bh_is_math()) fp_prepare_math(half_pages);
            bh_tile_regs_commit();
            bh_cb_reserve_back(17, 3);
            bh_tile_regs_wait();
            bh_pack_tile(0, 17);
            bh_pack_tile(1, 17);
            bh_pack_tile(2, 17);
            bh_tile_regs_release();
            bh_cb_push_back(17, 3);
        }
    } else if (role == 1u) {
        // Block matmul worker (CB 0 activations x CB 1 weights -> CB 16).
        const uint32_t kt = bh_get_arg_u32(1);
        bh_compute_hw_startup(1, 0, 16);
        bh_matmul_init(0, 1, 1, 1, 1, kt);
        bh_tile_regs_acquire();
        for (uint32_t k = 0; k < kt; ++k) {
            bh_cb_wait_front(0, 1);
            bh_cb_wait_front(1, 1);
            bh_matmul_block(0, 1, 0, 0, 0, 1, 1, kt);
            bh_cb_pop_front(0, 1);
            bh_cb_pop_front(1, 1);
        }
        bh_tile_regs_commit();
        bh_cb_reserve_back(16, 1);
        bh_tile_regs_wait();
        bh_pack_tile(0, 16);
        bh_tile_regs_release();
        bh_cb_push_back(16, 1);
    } else {
        // Band reducer: folds incoming partials from CB 7 into CB 16.
        const uint32_t pages = V41_VEC_HC ? 3u : 1u;
        bh_compute_hw_startup(7, 7, 16);
        bh_copy_init(7);
        bh_tile_regs_acquire();
        for (uint32_t p = 0; p < pages; ++p) {
            bh_cb_wait_front(7, 1);
            bh_copy_tile(7, 0, 1);
            bh_cb_pop_front(7, 1);
            if (bh_is_math()) fp_fold_math(p);
        }
        bh_tile_regs_commit();
        bh_cb_reserve_back(16, 1);
        bh_tile_regs_wait();
        bh_pack_tile(0, 16);
        bh_tile_regs_release();
        bh_cb_push_back(16, 1);
    }
}
