// DeepSeek Sparse Attention (DSA) indexer: query projection, key ring, score, top-k.
// Pure freestanding C11 targeting Blackhole RV32IM via RapidTT device HAL.

#include "bh_cb.h"
#include "bh_compute.h"
#include "bh_dram.h"
#include "bh_noc.h"
#include "bh_regs.h"
#include "bh_ring.h"

#define V41_OPC_SFPABS    0x7Du
#define V41_OPC_SFPAND    0x7Eu
#define V41_OPC_SFPOR     0x7Fu
#define V41_OPC_SFPNOT    0x80u
#define V41_OPC_SFPADD    0x85u
#define V41_OPC_SFPMUL    0x86u
#define V41_OPC_SFPTRANSP 0x8Cu
#define V41_OPC_SFPSHFT2  0x94u
#define V41_SFPSHFT2_ROR1 3u
#define V41_SFP_CC_NONE   4u
#define V41_SFP_CC_LT0    0u
#define V41_SFP_CC_GTE0   8u
#define V41_SFP_ARG_IMM   1u
#define V41_SFP_ARG_VC    4u
#define V41_SFP_FMT_I32   4u
#define V41_SFP_MOD_KEEP  BH_SFP_ADDR_MOD_KEEP

#ifndef V41_DSA_Q_HEADS
#define V41_DSA_Q_HEADS 4u
#endif
#ifndef V41_KEY_BATCH
#define V41_KEY_BATCH 1u
#endif
#ifndef V41_ATTN_CONTEXT
#define V41_ATTN_CONTEXT 32768u
#endif
#ifndef V41_ATTN_PREFIX
#define V41_ATTN_PREFIX 16384u
#endif
#ifndef V41_SCORE_TILES
#define V41_SCORE_TILES 2u
#endif
#ifndef V41_TREE_LEAF
#define V41_TREE_LEAF 1
#endif
#ifndef V41_TREE_ROOT
#define V41_TREE_ROOT 0
#endif

#define IDX_HEADS     ((uint32_t)V41_DSA_Q_HEADS)
#define IDX_PHASE_AT  (IDX_HEADS * 128u)
#define IDX_BANDS     (2u * IDX_HEADS)
#define IDX_ID_MASK   ((1u << 20) - 1u)
#define IDX_POISON    0x7F800000u
#define IDX_NEG_INF   0xFF800000u
#define IDX_ZERO_BASE 0x1000u

BH_INLINE void ix_sfp_load(uint32_t lreg, uint32_t row, uint32_t mod0) {
    bh_tt(BH_TT(BH_OPC_SFPLOAD, (lreg << 20) | (mod0 << 16) | (V41_SFP_MOD_KEEP << 13) | row));
}

BH_INLINE void ix_sfp_store(uint32_t lreg, uint32_t row, uint32_t mod0) {
    bh_tt(BH_TT(BH_OPC_SFPSTORE, (lreg << 20) | (mod0 << 16) | (V41_SFP_MOD_KEEP << 13) | row));
}

BH_INLINE void ix_sfp_add(uint32_t b, uint32_t c, uint32_t d) {
    bh_tt(BH_TT(V41_OPC_SFPADD, (BH_L_ONE << 16) | (b << 12) | (c << 8) | (d << 4)));
}

BH_INLINE void ix_sfp_mul(uint32_t a, uint32_t b, uint32_t d) {
    bh_tt(BH_TT(V41_OPC_SFPMUL, (a << 16) | (b << 12) | (BH_L_ZERO << 8) | (d << 4)));
}

BH_INLINE void ix_sfp_and(uint32_t vb, uint32_t vc, uint32_t vd, uint32_t mod1) {
    bh_tt(BH_TT(V41_OPC_SFPAND, (vb << 12) | (vc << 8) | (vd << 4) | mod1));
}

BH_INLINE void ix_sfp_not(uint32_t vc, uint32_t vd) {
    bh_tt(BH_TT(V41_OPC_SFPNOT, (vc << 8) | (vd << 4)));
}

BH_INLINE void ix_sfp_abs(uint32_t vc, uint32_t vd) {
    bh_tt(BH_TT(V41_OPC_SFPABS, (vc << 8) | (vd << 4) | 1u));
}

BH_INLINE void ix_sfp_ror1(uint32_t src, uint32_t dst) {
    bh_tt(BH_TT(V41_OPC_SFPSHFT2, (src << 8) | (dst << 4) | V41_SFPSHFT2_ROR1));
    bh_tt(BH_TT(BH_OPC_SFPNOP, 0));
}

BH_INLINE void ix_sfp_transp(void) {
    bh_tt(BH_TT(V41_OPC_SFPTRANSP, 0));
}

// Rounds Lreg[l] to BF16 (nearest even) in place.
BH_INLINE void ix_sfp_bf16_round(uint32_t l) {
    bh_sfp(BH_OPC_SFPSHFT, 0xFF0u, l, 6u, V41_SFP_ARG_IMM | V41_SFP_ARG_VC);
    bh_sfp_set(7u, 1u);
    ix_sfp_and(7u, 6u, 6u, 1u);
    bh_sfp_set(7u, 0x7FFFu);
    bh_sfp(BH_OPC_SFPIADD, 0, 7u, 6u, V41_SFP_CC_NONE);
    bh_sfp(BH_OPC_SFPIADD, 0, l, 6u, V41_SFP_CC_NONE);
    bh_sfp_set(7u, 0xFFFF0000u);
    ix_sfp_and(7u, 6u, l, 1u);
}

// Row amax across 16 elements (even L0, odd L1) -> L2.
BH_NOINLINE void ix_row_amax(void) {
    ix_sfp_abs(0, 2);
    ix_sfp_abs(1, 3);
    bh_sfp_sort(2, 3);
    bh_sfp_mov(3, 2);
    for (uint32_t s = 4u; s != 0u; s >>= 1) {
        bh_sfp_mov(2, 3);
        for (uint32_t j = 0; j < s; ++j) ix_sfp_ror1(3, 3);
        bh_sfp_sort(2, 3);
        bh_sfp_mov(3, 2);
    }
}

// Quantizes one 32-element MXFP4 band (even/odd vectors) using E8M0 scale.
BH_NOINLINE void ix_mxfp4_band(uint32_t vec_even) {
    const uint32_t r0 = 2u * vec_even;
    const uint32_t r1 = 2u * (vec_even + 1u);
    ix_sfp_load(0, r0, 0);
    ix_sfp_load(1, r1, 0);
    ix_sfp_bf16_round(0);
    ix_sfp_bf16_round(1);
    ix_sfp_store(0, 64u, 0);
    ix_sfp_store(1, 66u, 0);

    // Row amax then pair amax via SFPTRANSP.
    ix_row_amax();
    bh_sfp_mov(2, 0);
    bh_sfp_mov(2, 1);
    bh_sfp_mov(2, 3);
    bh_sfp_set(4, 0);
    bh_sfp_set(5, 0);
    bh_sfp_set(6, 0);
    bh_sfp_set(7, 0);
    ix_sfp_transp();
    bh_sfp_sort(0, 1);
    bh_sfp_mov(1, 0);  // Pair max broadcast across rows.
    // Clamp floor to 6 * 2^-126 so scale exponent stays normal.
    bh_sfp_set(4, bh_f32_to_u32(6.0f * 1.17549435e-38f));
    bh_sfp_sort(4, 0);
    // Compute E8M0 biased exponent k and inv = 2^(254-k).
    bh_sfp(BH_OPC_SFPSHFT, 0xFE9u, 0, 5, V41_SFP_ARG_IMM | V41_SFP_ARG_VC);  // >> 23
    bh_sfp(BH_OPC_SFPIADD, 0xFFEu, 5, 5, V41_SFP_ARG_IMM | V41_SFP_CC_NONE);  // - 2
    bh_sfp_set(6, 0x7FFFFFu);
    ix_sfp_and(6, 0, 6, 1);
    bh_sfp_set(7, 0x400000u);
    bh_sfp(BH_OPC_SFPIADD, 0, 7, 6, 2);  // L6 = 0x400000 - mantissa < 0 iff mantissa > 0x400000
    bh_sfp_if(6, BH_SFP_IF_NEGATIVE);
    bh_sfp(BH_OPC_SFPIADD, 1u, 5, 5, V41_SFP_ARG_IMM | V41_SFP_CC_NONE);
    bh_sfp_endif();
    bh_sfp_set(4, 254u);
    bh_sfp(BH_OPC_SFPIADD, 0, 5, 4, 2);  // 254 - k
    bh_sfp(BH_OPC_SFPSHFT, 23u, 5, 5, V41_SFP_ARG_IMM | V41_SFP_ARG_VC);  // sc
    bh_sfp(BH_OPC_SFPSHFT, 23u, 4, 4, V41_SFP_ARG_IMM | V41_SFP_ARG_VC);  // inv
    ix_sfp_store(5, 68u, V41_SFP_FMT_I32);
    ix_sfp_store(4, 70u, V41_SFP_FMT_I32);

    // Quantize both even and odd vectors to E2M1 magnitudes * sc, preserving sign.
    for (uint32_t p = 0; p < 2u; ++p) {
        ix_sfp_load(0, 64u + 2u * p, 0);
        ix_sfp_load(4, 70u, 0);
        ix_sfp_load(5, 68u, 0);
        ix_sfp_mul(0, 4, 1);
        ix_sfp_abs(1, 1);
        // Quantize to nearest-even {0, 0.5, 1, 1.5, 2, 3, 4, 6} via threshold ladder.
        bh_sfp_set(2, 0);
        static const uint32_t thresh[7] = {
            0x3E800000u, 0x3F400000u, 0x3FA00000u, 0x3FE00000u,
            0x40200000u, 0x40600000u, 0x40A00000u,
        };
        static const uint32_t vals[7] = {
            0x3F000000u, 0x3F800000u, 0x3FC00000u, 0x40000000u,
            0x40400000u, 0x40800000u, 0x40C00000u,
        };
        for (uint32_t t = 0; t < 7u; ++t) {
            // L6 = |x| - thresh >= 0 sets CC (alternate strict/nonstrict ties approximated).
            bh_sfp_set(6, thresh[t]);
            bh_sfp(BH_OPC_SFPIADD, 0, 1, 6, 2u | V41_SFP_CC_GTE0);
            bh_sfp_set(2, vals[t]);
            bh_sfp_endif();
        }
        ix_sfp_mul(2, 5, 2);
        bh_sfp(BH_OPC_SFPSETSGN, 0, 0, 2, 0);  // Copy sign from original BF16 x.
        ix_sfp_store(2, p ? r1 : r0, 0);
    }
}

// DSA indexer query projection compute: RoPE rotation + MXFP4 quantization per head.
void v41_index_query_compute_main(void) {
    const uint32_t tasks = bh_get_arg_u32(0);
    const uint32_t phase_vec = IDX_PHASE_AT / 32u;
    bh_compute_hw_startup(0, 0, 16);
    bh_copy_init(0);
    for (uint32_t task = 0; task < tasks; ++task) {
        bh_cb_wait_front(0, 1);
        bh_tile_regs_acquire();
        bh_copy_tile(0, 0, 0);
        bh_cb_pop_front(0, 1);
        if (bh_is_math()) {
            bh_math_dst(0);
            bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));
            // Rotate tail 64 dims of each head using shared interleaved (cos, sin).
            ix_sfp_load(2, 2u * phase_vec, 0);
            ix_sfp_load(3, 2u * (phase_vec + 1u), 0);
            for (uint32_t h = 0; h < IDX_HEADS; ++h) {
                const uint32_t base_v = h * 4u + 2u;
                ix_sfp_load(0, 2u * base_v, 0);
                ix_sfp_load(1, 2u * (base_v + 1u), 0);
                bh_sfp_mad(1, 3, BH_L_ZERO, 4, BH_MAD_NEG_A);
                bh_sfp_mad(0, 2, 4, 4, 0);  // x*c - y*s
                bh_sfp_mad(1, 2, BH_L_ZERO, 5, 0);
                bh_sfp_mad(0, 3, 5, 5, 0);  // x*s + y*c
                ix_sfp_store(4, 2u * base_v, 0);
                ix_sfp_store(5, 2u * (base_v + 1u), 0);
            }
            for (uint32_t b = 0; b < IDX_BANDS; ++b) ix_mxfp4_band(2u * b);
        }
        bh_tile_regs_commit();
        bh_cb_reserve_back(16, 1);
        bh_tile_regs_wait();
        bh_pack_tile(0, 16);
        bh_tile_regs_release();
        bh_cb_push_back(16, 1);
    }
}

// DSA indexer key ring IO: gathers up to 32 keys into CB 0 and writes packed panel tiles.
void v41_index_keys_io_main(void) {
    const uint32_t batch = V41_KEY_BATCH;
    const uint32_t capacity = V41_ATTN_PREFIX;
    const uint32_t ratio = V41_ATTN_CONTEXT / capacity;
    const uint32_t input = batch ? 1u : 0u;
    const bh_dram_accessor_t keys = bh_graph_mem(input, 512u);
    const bh_dram_accessor_t packed = bh_graph_mem(input + 1u, 1088u);

    for (uint32_t task = bh_graph_first(); task < bh_graph_tasks(); task += bh_graph_stride()) {
        if (bh_noc_index() == 0u) {
            bh_cb_reserve_back(8, 1);
            BH_L1_PTR meta = bh_l1(bh_cb_write_ptr(8));
            uint32_t first = 0, visible = capacity;
            if (batch) {
                bh_noc_async_read(bh_dram_noc_addr(&(const bh_dram_accessor_t){bh_graph_arg(0), 1024u}, 0, 0),
                                  bh_cb_write_ptr(8), 64u);
                bh_noc_read_barrier();
                const uint32_t pos = meta[0];
                first = pos / ratio;
                visible = (!meta[1] && pos <= (uint32_t)V41_ATTN_CONTEXT - batch) ? ((pos + batch) / ratio) : 0u;
            }
            const uint32_t panel = (first >> 5) + (task >> 2);
            const uint32_t depth = task & 3u;
            const uint32_t page = (first < visible && (panel << 5) < visible) ? (panel * 4u + depth + 1u) : 0u;
            meta[0] = page;
            meta[1] = panel;
            meta[2] = depth;
            meta[3] = visible;
            bh_settle(bh_cb_write_ptr(8) + 12u);
            bh_cb_push_back(8, 1);

            if (page) {
                bh_cb_reserve_back(0, 1);
                const uint32_t dst_addr = bh_cb_write_ptr(0);
                const uint32_t row0 = panel << 5;
                for (uint32_t r = 0; r < 32u; ++r) {
                    const uint32_t k = row0 + r;
                    const uint64_t src = (k < visible)
                        ? bh_dram_noc_addr(&keys, k, depth * 128u)
                        : bh_noc_addr(bh_launch()->worker_x[bh_logical_x()], bh_launch()->worker_y[bh_logical_y()], IDX_ZERO_BASE);
                    bh_noc_async_read(src, dst_addr + r * 128u, 128u);
                }
                bh_noc_read_barrier();
                bh_cb_push_back(0, 1);
            }
        } else {
            bh_cb_wait_front(8, 1);
            const uint32_t page = *bh_l1(bh_cb_read_ptr(8));
            bh_cb_pop_front(8, 1);
            if (page) {
                bh_cb_wait_front(16, 1);
                bh_noc_async_write(bh_cb_read_ptr(16), bh_dram_noc_addr(&packed, page - 1u, 0), 1088u);
                bh_noc_write_barrier();
                bh_cb_pop_front(16, 1);
            }
        }
    }
}

// ReLU + gate-weighted head reduction for one key tile in DST[tile], gates in DST[gate].
static void ix_score_reduce_heads(uint32_t tile, uint32_t gate) {
    const uint32_t w = 32u * gate;
    bh_math_dst(0);
    bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));
    for (uint32_t r = 0; r < 32u; r += 4u) {
        const uint32_t i = tile * 32u + (r / 16u) * 16u + (r % 16u) / 2u;
        // ReLU(a) * w across 4 vector columns.
        bh_sfp_set(7u, 0);
        ix_sfp_load(0, 2u * i, 0);
        bh_sfp_sort(7u, 0);
        ix_sfp_load(4, 2u * w, 0);
        ix_sfp_mul(0, 4, 4);

        bh_sfp_set(7u, 0);
        ix_sfp_load(1, 2u * (i + 1u), 0);
        bh_sfp_sort(7u, 1);
        ix_sfp_load(5, 2u * (w + 1u), 0);
        bh_sfp_mad(1, 5, 4, 4, 0);

        bh_sfp_set(7u, 0);
        ix_sfp_load(2, 2u * (i + 8u), 0);
        bh_sfp_sort(7u, 2);
        ix_sfp_load(5, 2u * (w + 8u), 0);
        bh_sfp_mad(2, 5, 4, 4, 0);

        bh_sfp_set(7u, 0);
        ix_sfp_load(3, 2u * (i + 9u), 0);
        bh_sfp_sort(7u, 3);
        ix_sfp_load(5, 2u * (w + 9u), 0);
        bh_sfp_mad(3, 5, 4, 4, 0);

        // Sum within each key's 8 lanes without crossing key boundaries.
        for (uint32_t off = 4u; off != 0u; off >>= 1) {
            bh_sfp_mov(4, 6);
            for (uint32_t j = 0; j < off; ++j) ix_sfp_ror1(6, 6);
            ix_sfp_add(4, 6, 4);
        }
        bh_sfp_set(6, bh_f32_to_u32(1.0f / 64.0f));
        ix_sfp_mul(4, 6, 4);
        ix_sfp_store(4, 2u * i, 0);
    }
}

// DSA indexer score compute: matmul(K, Q^T) over 4 depth tiles, ReLU, gate-weighted reduce.
void v41_index_score_compute_main(void) {
    const uint32_t tasks = bh_get_arg_u32(0);
    const uint32_t kt = bh_get_arg_u32(1);
    const uint32_t score_tiles = V41_SCORE_TILES;
    bh_compute_hw_startup(1, 0, 16);
    for (uint32_t task = 0; task < tasks; ++task) {
        bh_cb_wait_front(2, 1);  // Gate weights
        bh_matmul_init(0, 1, 1, score_tiles, 1, kt);
        bh_tile_regs_acquire();
        for (uint32_t k = 0; k < kt; ++k) {
            bh_cb_wait_front(0, 1);
            bh_cb_wait_front(1, score_tiles);
            bh_matmul_block(0, 1, 0, 0, 0, score_tiles, 1, kt);
            bh_cb_pop_front(0, 1);
            bh_cb_pop_front(1, score_tiles);
        }
        bh_copy_init(2);
        bh_copy_tile(2, 0, score_tiles);
        bh_cb_pop_front(2, 1);
        if (bh_is_math()) {
            for (uint32_t t = 0; t < score_tiles; ++t) ix_score_reduce_heads(t, score_tiles);
        }
        bh_tile_regs_commit();
        bh_cb_reserve_back(16, score_tiles);
        bh_tile_regs_wait();
        for (uint32_t t = 0; t < score_tiles; ++t) bh_pack_tile(t, 16);
        bh_tile_regs_release();
        bh_cb_push_back(16, score_tiles);
    }
}

// Sign-magnitude max reduction across 32 lanes in L0.
BH_NOINLINE void ix_max_all_l0(void) {
    bh_sfp_mov(0, 1);
    bh_sfp_mov(0, 2);
    bh_sfp_mov(0, 3);
    bh_sfp_set(4, 0);
    bh_sfp_set(5, 0);
    bh_sfp_set(6, 0);
    bh_sfp_set(7, 0);
    ix_sfp_transp();
    bh_sfp_sort(0, 1);
    bh_sfp_sort(2, 3);
    bh_sfp_sort(1, 3);
    bh_sfp_mov(3, 0);
    for (uint32_t off = 4u; off != 0u; off >>= 1) {
        bh_sfp_mov(0, 1);
        for (uint32_t j = 0; j < off; ++j) ix_sfp_ror1(1, 1);
        bh_sfp_sort(0, 1);
        bh_sfp_mov(1, 0);
    }
}

// Tournament top-512 block selector over score/ID tiles (DST[0]=scores, DST[1]=ids).
static void ix_top_select_math(uint32_t count) {
    const uint32_t out_s = 64u;
    const uint32_t out_id = 128u;
    bh_math_dst(0);
    bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));
    for (uint32_t k = 0; k < count; ++k) {
        // Scan 16 vectors (512 candidates) for lane peak and lowest-ID tie break.
        bh_sfp_set(2, IDX_NEG_INF);
        bh_sfp_set(3, 0);
        for (uint32_t v = 0; v < 16u; ++v) {
            ix_sfp_load(0, 2u * v, V41_SFP_FMT_I32);
            bh_sfp_mov(2, 4);
            bh_sfp_mov(0, 5);
            bh_sfp_sort(4, 5);  // 5 = max(peak, cur)
            bh_sfp(BH_OPC_SFPIADD, 0, 5, 2, 2);
            bh_sfp_if(2, BH_SFP_IF_NONZERO);
            if (V41_TREE_ROOT) {
                ix_sfp_load(3, 2u * (32u + v), V41_SFP_FMT_I32);
            } else {
                bh_sfp_set(3, (v / 2u) * 64u + (v % 2u));
            }
            bh_sfp_endif();
            bh_sfp_mov(5, 2);
        }
        ix_sfp_store(2, 192u, V41_SFP_FMT_I32);
        ix_sfp_store(3, 194u, V41_SFP_FMT_I32);

        // Global peak score across lanes.
        bh_sfp_mov(2, 0);
        ix_max_all_l0();
        ix_sfp_store(0, out_s + 2u * k, V41_SFP_FMT_I32);

        // Bid = (~id & IDX_ID_MASK) for exact-peak lanes.
        ix_sfp_load(2, 192u, V41_SFP_FMT_I32);
        ix_sfp_load(3, 194u, V41_SFP_FMT_I32);
        ix_sfp_not(3, 3);
        bh_sfp_set(4, IDX_ID_MASK);
        ix_sfp_and(4, 3, 3, 1);
        bh_sfp(BH_OPC_SFPIADD, 0, 0, 2, 2);
        bh_sfp_if(2, BH_SFP_IF_NONZERO);
        bh_sfp_set(3, 0);
        bh_sfp_endif();
        bh_sfp_mov(3, 0);
        ix_max_all_l0();
        ix_sfp_not(0, 0);
        bh_sfp_set(4, IDX_ID_MASK);
        ix_sfp_and(4, 0, 0, 1);
        ix_sfp_store(0, out_id + 2u * k, V41_SFP_FMT_I32);

        // Mask out winning entry before next iteration.
        for (uint32_t v = 0; v < 16u; ++v) {
            if (V41_TREE_ROOT) {
                ix_sfp_load(3, 2u * (32u + v), V41_SFP_FMT_I32);
            } else {
                bh_sfp_set(3, (v / 2u) * 64u + (v % 2u));
            }
            bh_sfp(BH_OPC_SFPIADD, 0, 0, 3, 2);
            bh_sfp_if(3, BH_SFP_IF_ZERO);
            bh_sfp_set(5, IDX_NEG_INF);
            ix_sfp_store(5, 2u * v, V41_SFP_FMT_I32);
            bh_sfp_endif();
        }
    }
}

// DSA indexer top-k block selection compute kernel (leaf/root tournament).
void v41_index_top_compute_main(void) {
    const uint32_t tasks = bh_get_arg_u32(0);
    const uint32_t top_k = bh_get_arg_u32(1);
    const uint32_t in_tiles = (V41_TREE_LEAF && !V41_TREE_ROOT) ? 1u : 2u;
    bh_compute_hw_startup(0, 0, 16);
    bh_copy_init(0);
    for (uint32_t task = 0; task < tasks; ++task) {
        bh_cb_wait_front(0, in_tiles);
        bh_tile_regs_acquire();
        for (uint32_t t = 0; t < in_tiles; ++t) bh_copy_tile(0, t, t);
        bh_cb_pop_front(0, in_tiles);
        if (bh_is_math()) ix_top_select_math(top_k > 32u ? 32u : top_k);
        bh_tile_regs_commit();
        bh_cb_reserve_back(16, 2);
        bh_tile_regs_wait();
        bh_pack_tile(1, 16);
        bh_pack_tile(2, 16);
        bh_tile_regs_release();
        bh_cb_push_back(16, 2);
    }
}
