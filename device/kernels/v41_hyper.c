// DeepSeek V4.1 4-stream hyper-connections: RMS norm, gates, 4x4 Sinkhorn, combine/update.
// Pure freestanding C11 targeting Blackhole RV32IM via RapidTT device HAL.

#include "bh_cb.h"
#include "bh_compute.h"
#include "bh_dram.h"
#include "bh_noc.h"
#include "bh_regs.h"
#include "bh_ring.h"

#define V41_OPC_SFPADD    0x85u
#define V41_OPC_SFPMUL    0x86u
#define V41_OPC_SFPTRANSP 0x8Cu
#define V41_OPC_SFPSHFT2  0x94u
#define V41_SFPSHFT2_ROR1 3u
#define V41_SFP_MOD_KEEP  BH_SFP_ADDR_MOD_KEEP

#define HC_STREAMS    4u
#define HC_WIDTH      (HC_STREAMS * 5120u)
#define HC_GATE_WORDS 32u
#define HC_TILE_WORDS 1024u
#define HC_TILES      (HC_WIDTH / HC_TILE_WORDS)
#define HC_STRIP      64u
#define HC_BIAS_AT    HC_STRIP
#define HC_SCALE_AT   (2u * HC_STRIP)
#define HC_SCRATCH    (3u * HC_STRIP)
#define HC_EPS_BITS   0x358637BDu  // 1e-6f
#define HC_RMS_EPS    0x1EB5817Fu  // 1e-20f

// Hyper-stream combine mode (override via -D).
#ifndef V41_HC_COMBINE_UPDATE
#define V41_HC_COMBINE_UPDATE 1
#endif
#ifndef V41_HC_COMBINE_COLLAPSE
#define V41_HC_COMBINE_COLLAPSE 1
#endif
#ifndef V41_HC_BANDS
#define V41_HC_BANDS 80u
#endif
#ifndef V41_HC_SPAN
#define V41_HC_SPAN 5u
#endif

#define HC_LANES     (2u * (uint32_t)V41_HC_SPAN)
#define HC_MIX_BYTES ((uint32_t)V41_HC_SPAN * 64u * 4u)
#define HC_BRANCH    4u
#define HC_UPDATED   (((uint32_t)V41_HC_SPAN == 1u) ? 6u : 32u)
#define HC_GATES     ((uint32_t)V41_HC_SPAN * 5u)
#define HC_COLLAPSED (HC_UPDATED + HC_STREAMS * (uint32_t)V41_HC_SPAN)
#define HC_SQUARES   (HC_COLLAPSED + (uint32_t)V41_HC_SPAN)

BH_INLINE uint32_t hc_even(uint32_t row, uint32_t lane) {
    return 16u * row + 2u * lane;
}

BH_INLINE void hc_sfp_load(uint32_t lreg, uint32_t row) {
    bh_tt(BH_TT(BH_OPC_SFPLOAD, (lreg << 20) | (V41_SFP_MOD_KEEP << 13) | row));
}

BH_INLINE void hc_sfp_store(uint32_t lreg, uint32_t row) {
    bh_tt(BH_TT(BH_OPC_SFPSTORE, (lreg << 20) | (V41_SFP_MOD_KEEP << 13) | row));
}

BH_INLINE void hc_sfp_add(uint32_t b, uint32_t c, uint32_t d, uint32_t mod) {
    bh_tt(BH_TT(V41_OPC_SFPADD, (BH_L_ONE << 16) | (b << 12) | (c << 8) | (d << 4) | mod));
}

BH_INLINE void hc_sfp_mul(uint32_t a, uint32_t b, uint32_t d) {
    bh_tt(BH_TT(V41_OPC_SFPMUL, (a << 16) | (b << 12) | (BH_L_ZERO << 8) | (d << 4)));
}

BH_INLINE void hc_sfp_ror1(uint32_t src, uint32_t dst) {
    bh_tt(BH_TT(V41_OPC_SFPSHFT2, (src << 8) | (dst << 4) | V41_SFPSHFT2_ROR1));
    bh_tt(BH_TT(BH_OPC_SFPNOP, 0));
}

BH_INLINE void hc_sfp_transp(void) {
    bh_tt(BH_TT(V41_OPC_SFPTRANSP, 0));
}

// Sums each 4-column row segment in Lreg[src] into Lreg[dst].
BH_NOINLINE void hc_row_sum(uint32_t src, uint32_t dst) {
    bh_sfp_mov(src, dst);
    bh_sfp_mov(dst, 6);
    hc_sfp_ror1(6, 6);
    hc_sfp_ror1(6, 6);
    hc_sfp_add(dst, 6, dst, 0);
    bh_sfp_mov(dst, 6);
    hc_sfp_ror1(6, 6);
    hc_sfp_add(dst, 6, dst, 0);
}

// Sums 4 rows per column using SFPTRANSP; result in L0..L3 -> L0.
BH_NOINLINE void hc_col_sum_to_l0(uint32_t src) {
    bh_sfp_mov(src, 0);
    bh_sfp_mov(src, 1);
    bh_sfp_mov(src, 2);
    bh_sfp_mov(src, 3);
    bh_sfp_set(4, 0);
    bh_sfp_set(5, 0);
    bh_sfp_set(6, 0);
    bh_sfp_set(7, 0);
    hc_sfp_transp();
    hc_sfp_add(0, 1, 0, 0);
    hc_sfp_add(2, 3, 2, 0);
    hc_sfp_add(0, 2, 0, 0);
}

// Reciprocal 1/L0 -> L3 with 2 Newton iterations.
BH_NOINLINE void hc_recip_l0_to_l3(void) {
    bh_tt(BH_TT(BH_OPC_SFPARECIP, (0 << 8) | (3 << 4)));
    bh_sfp_set(4, 0x40000000u);  // 2.0f
    for (uint32_t i = 0; i < 2u; ++i) {
        bh_sfp_mad(0, 3, 4, 5, BH_MAD_NEG_A);
        bh_sfp_mad(3, 5, BH_L_ZERO, 3, 0);
    }
}

// Accumulates sum of squares of DST tile 1 (32 vectors) into DST scratch vector.
BH_NOINLINE void hc_squares_math(uint32_t partial_row, uint32_t state_row, bool first) {
    bh_math_dst(0);
    bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));
    bh_sfp_set(4, 0);
    bh_sfp_set(5, 0);
    for (uint32_t i = 0; i < (HC_TILE_WORDS / 32u); i += 2u) {
        hc_sfp_load(0, state_row + 2u * i);
        hc_sfp_load(1, state_row + 2u * (i + 1u));
        bh_sfp_mad(0, 0, 4, 4, 0);
        bh_sfp_mad(1, 1, 5, 5, 0);
    }
    hc_sfp_add(4, 5, 0, 0);
    if (!first) {
        hc_sfp_load(1, partial_row);
        hc_sfp_add(0, 1, 0, 0);
    }
    hc_sfp_store(0, partial_row);
}

// Computes rsqrt(mean(H^2) + 1e-20) and applies affine scale+bias to gate logits.
BH_NOINLINE void hc_affine_math(uint32_t partial_row) {
    bh_math_dst(0);
    bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));
    hc_sfp_load(0, partial_row);
    hc_col_sum_to_l0(0);
    bh_sfp_mov(0, 1);
    for (uint32_t j = 0; j < 4u; ++j) hc_sfp_ror1(1, 1);
    hc_sfp_add(0, 1, 0, 0);
    hc_row_sum(0, 0);
    bh_sfp_set(2, bh_f32_to_u32(1.0f / (float)HC_WIDTH));
    bh_sfp_set(3, HC_RMS_EPS);
    bh_sfp_mad(0, 2, 3, 0, 0);
    // rsqrt via magic constant + 2 Newton steps.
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
    hc_sfp_store(1, partial_row);

    for (uint32_t i = 0; i < 2u; ++i) {
        hc_sfp_load(0, 2u * i);
        hc_sfp_load(1, partial_row);
        hc_sfp_load(2, 2u * (HC_SCALE_AT / 32u + i));
        hc_sfp_load(3, 2u * (HC_BIAS_AT / 32u + i));
        hc_sfp_mul(0, 1, 0);
        bh_sfp_mad(0, 2, 3, 0, 0);
        hc_sfp_store(0, 2u * i);
    }
}

// Applies pre/post sigmoid gates (with +eps on pre, *2 on post) and 20-step 4x4 Sinkhorn.
BH_NOINLINE void hc_activate_sinkhorn_math(void) {
    bh_math_dst(0);
    bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));
    bh_sfpu_use(BH_SFPU_EXP);

    // Pre/post gate vector 0: sigmoid(clamp(x, -80, 80)).
    hc_sfp_load(0, 0);
    bh_sfp_set(5, bh_f32_to_u32(80.0f));
    bh_sfp_sort(0, 5);
    bh_sfp_set(5, bh_f32_to_u32(-80.0f));
    bh_sfp_sort(5, 0);
    hc_sfp_store(0, 126);
    bh_sfp(BH_OPC_SFPSETSGN, 1, 0, 0, 1);
    bh_sfp_set(7, BH_EXP_ROUNDER);
    bh_sfp_exp_body();  // L2 = exp(-|x|)
    hc_sfp_add(BH_L_ONE, 2, 0, 0);
    hc_recip_l0_to_l3();
    hc_sfp_load(5, 126);
    bh_sfp_if(5, BH_SFP_IF_NEGATIVE);
    hc_sfp_mul(3, 2, 3);
    bh_sfp_endif();
    bh_sfp_set(4, HC_EPS_BITS);
    hc_sfp_add(3, 4, 3, 0);  // Pre lanes get +eps; post lanes scale by 2.
    hc_sfp_store(3, 0);

    // Comb matrix vector 1: row-wise softmax stability + 20 rounds of Sinkhorn.
    hc_sfp_load(0, 2);
    for (uint32_t s = 2u; s != 0u; s >>= 1) {
        bh_sfp_mov(0, 1);
        for (uint32_t j = 0; j < s; ++j) hc_sfp_ror1(1, 1);
        bh_sfp_sort(0, 1);
        bh_sfp_mov(1, 0);
    }
    hc_sfp_load(1, 2);
    bh_sfp_mad(BH_L_ONE, 0, 1, 0, BH_MAD_NEG_A);  // x - max
    bh_sfp_set(7, BH_EXP_ROUNDER);
    bh_sfp_exp_body();
    hc_sfp_store(2, 2);

    for (uint32_t it = 0; it < 20u; ++it) {
        // Row normalize.
        hc_sfp_load(1, 2);
        hc_row_sum(1, 0);
        bh_sfp_set(4, HC_EPS_BITS);
        hc_sfp_add(0, 4, 0, 0);
        hc_recip_l0_to_l3();
        hc_sfp_load(1, 2);
        hc_sfp_mul(1, 3, 1);
        if (it == 0u) hc_sfp_add(1, 4, 1, 0);
        hc_sfp_store(1, 2);
        // Column normalize.
        hc_col_sum_to_l0(1);
        bh_sfp_set(4, HC_EPS_BITS);
        hc_sfp_add(0, 4, 0, 0);
        hc_recip_l0_to_l3();
        hc_sfp_load(1, 2);
        hc_sfp_mul(1, 3, 1);
        hc_sfp_store(1, 2);
    }
}

// Compute kernel for 4-stream hyper-connection gate logits -> pre/post/Sinkhorn matrix.
void v41_hyper_gates_compute_main(void) {
    const uint32_t tasks = bh_get_arg_u32(0);
    const uint32_t partial_row = 2u * (HC_SCRATCH / 32u);
    const uint32_t state_row = 2u * (HC_TILE_WORDS / 32u);
    bh_compute_hw_startup(0, 0, 16);
    bh_copy_init(0);
    for (uint32_t task = 0; task < tasks; ++task) {
        bh_tile_regs_acquire();
        bh_cb_wait_front(0, 1);
        bh_copy_tile(0, 0, 0);
        bh_cb_pop_front(0, 1);
        for (uint32_t t = 0; t < HC_TILES; ++t) {
            bh_cb_wait_front(1, 1);
            bh_copy_tile(1, 0, 1);
            bh_cb_pop_front(1, 1);
            if (bh_is_math()) hc_squares_math(partial_row, state_row, t == 0u);
        }
        if (bh_is_math()) {
            hc_affine_math(partial_row);
            hc_activate_sinkhorn_math();
        }
        bh_tile_regs_commit();
        bh_cb_reserve_back(16, 1);
        bh_tile_regs_wait();
        bh_pack_tile(0, 16);
        bh_tile_regs_release();
        bh_cb_push_back(16, 1);
    }
}

// Distributes one source stream s across 4 updated streams weighted by Sinkhorn row/col.
static void hc_combine_math(void) {
    bh_math_dst(0);
    bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));
    if (V41_HC_COMBINE_UPDATE) {
        for (uint32_t s = 0; s < HC_STREAMS; ++s) {
            const uint32_t coeff_vec = HC_GATES + 1u + s;
            for (uint32_t i = 0; i < HC_LANES; ++i) {
                hc_sfp_load(0, 2u * (s * HC_LANES + i));
                hc_sfp_load(1, 2u * coeff_vec);
                hc_sfp_mul(0, 1, 0);
                hc_sfp_store(0, 2u * (HC_UPDATED + s * HC_LANES + i));
            }
        }
        // Add branch output gated by post weights.
        for (uint32_t i = 0; i < (HC_LANES * HC_STREAMS); ++i) {
            hc_sfp_load(0, 2u * (HC_UPDATED + i));
            hc_sfp_load(1, 2u * (HC_BRANCH * HC_LANES + (i % HC_LANES)));
            hc_sfp_load(2, 2u * (HC_GATES + 1u));
            bh_sfp_mad(1, 2, 0, 0, 0);
            hc_sfp_store(0, 2u * (HC_UPDATED + i));
        }
    }
    if (V41_HC_COMBINE_COLLAPSE) {
        hc_sfp_load(4, 2u * HC_GATES);
        const uint32_t src = V41_HC_COMBINE_UPDATE ? HC_UPDATED : 0u;
        for (uint32_t i = 0; i < HC_LANES; ++i) {
            hc_sfp_load(0, 2u * (src + i));
            hc_sfp_mul(0, 4, 3);
            for (uint32_t s = 1u; s < HC_STREAMS; ++s) {
                hc_sfp_load(0, 2u * (src + i + s * HC_LANES));
                bh_sfp_mad(0, 4, 3, 3, 0);
            }
            hc_sfp_store(3, 2u * (HC_COLLAPSED + i));
            // Partial RMS sum of squares per column.
            hc_sfp_mul(3, 3, 0);
            hc_row_sum(0, 0);
            hc_sfp_store(0, 2u * (HC_SQUARES + i));
        }
    }
}

// Compute kernel for 4-stream Sinkhorn combine, residual update, and collapse partials.
void v41_hyper_combine_compute_main(void) {
    const uint32_t tasks = bh_get_arg_u32(0);
    const uint32_t inputs = 2u;
    const uint32_t outputs = ((uint32_t)V41_HC_SPAN > 1u) ? 2u : 1u;
    bh_compute_hw_startup(0, 0, 16);
    bh_copy_init(0);
    for (uint32_t task = 0; task < tasks; ++task) {
        bh_cb_wait_front(0, inputs);
        bh_tile_regs_acquire();
        for (uint32_t i = 0; i < inputs; ++i) bh_copy_tile(0, i, i);
        bh_cb_pop_front(0, inputs);
        if (bh_is_math()) hc_combine_math();
        bh_tile_regs_commit();
        bh_cb_reserve_back(16, outputs);
        bh_tile_regs_wait();
        const uint32_t first = ((uint32_t)V41_HC_SPAN == 1u) ? 0u : 2u;
        for (uint32_t i = 0; i < outputs; ++i) bh_pack_tile(first + i, 16);
        bh_tile_regs_release();
        bh_cb_push_back(16, outputs);
    }
}

// IO kernel for hyper-connection gates: mover 0 reads state/logits/bias/scale; mover 1 writes gates.
void v41_hyper_io_main(void) {
    const bh_dram_accessor_t state = bh_graph_mem(0, HC_WIDTH * 4u);
    const bh_dram_accessor_t scale_mem = bh_graph_mem(1, 64u);
    const bh_dram_accessor_t bias_mem = bh_graph_mem(2, HC_GATE_WORDS * 4u);
    const bh_dram_accessor_t gates = bh_graph_mem(3, HC_GATE_WORDS * 4u);

    for (uint32_t row = bh_graph_first(); row < bh_graph_tasks(); row += bh_graph_stride()) {
        if (bh_noc_index() == 0u) {
            bh_cb_reserve_back(0, 1);
            const uint32_t tile_addr = bh_cb_write_ptr(0);
            BH_L1_PTR tile = bh_l1(tile_addr);
            BH_L1_PTR logits = tile + HC_SCRATCH;
            BH_L1_PTR bias = logits + HC_GATE_WORDS;
            BH_L1_PTR scale = bias + HC_GATE_WORDS;

            bh_noc_async_read(bh_dram_noc_addr(&gates, row, 0), tile_addr + HC_SCRATCH * 4u, HC_GATE_WORDS * 4u);
            bh_noc_async_read(bh_dram_noc_addr(&bias_mem, 0, 0), tile_addr + (HC_SCRATCH + HC_GATE_WORDS) * 4u, HC_GATE_WORDS * 4u);
            bh_noc_async_read(bh_dram_noc_addr(&scale_mem, 0, 0), tile_addr + (HC_SCRATCH + 2u * HC_GATE_WORDS) * 4u, 64u);
            bh_noc_read_barrier();

            for (uint32_t r = 0; r < HC_STREAMS; ++r) {
                for (uint32_t k = 0; k < 8u; ++k) {
                    const uint32_t i = hc_even(r, k);
                    const uint32_t j = 8u + HC_STREAMS * r + (k % HC_STREAMS);
                    tile[i] = logits[k];
                    tile[i + 1u] = logits[j];
                    tile[HC_BIAS_AT + i] = bias[k];
                    tile[HC_BIAS_AT + i + 1u] = bias[j];
                    tile[HC_SCALE_AT + i] = scale[k / HC_STREAMS];
                    tile[HC_SCALE_AT + i + 1u] = scale[2];
                }
            }
            bh_settle(tile_addr + (HC_SCALE_AT + 63u) * 4u);
            bh_cb_push_back(0, 1);

            for (uint32_t t = 0; t < HC_TILES; ++t) {
                bh_cb_reserve_back(1, 1);
                bh_noc_async_read(bh_dram_noc_addr(&state, row, t * HC_TILE_WORDS * 4u),
                                  bh_cb_write_ptr(1), HC_TILE_WORDS * 4u);
                bh_noc_read_barrier();
                bh_cb_push_back(1, 1);
            }
        } else {
            bh_cb_wait_front(16, 1);
            const uint32_t out_addr = bh_cb_read_ptr(16);
            BH_L1_PTR src = bh_l1(out_addr);
            BH_L1_PTR dst = src + HC_SCRATCH;
            for (uint32_t k = 0; k < 8u; ++k) dst[k] = src[hc_even(0, k)];
            for (uint32_t r = 0; r < HC_STREAMS; ++r)
                for (uint32_t c = 0; c < HC_STREAMS; ++c)
                    dst[8u + r * HC_STREAMS + c] = src[hc_even(r, c) + 1u];
            for (uint32_t k = 24u; k < HC_GATE_WORDS; ++k) dst[k] = 0;
            bh_settle(out_addr + (HC_SCRATCH + HC_GATE_WORDS - 1u) * 4u);
            bh_noc_async_write(out_addr + HC_SCRATCH * 4u, bh_dram_noc_addr(&gates, row, 0), HC_GATE_WORDS * 4u);
            bh_noc_write_barrier();
            bh_cb_pop_front(16, 1);
        }
    }
}
