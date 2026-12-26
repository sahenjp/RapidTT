// DeepSeek V4.1 DSpark / speculative draft router, IO, verify, and head kernels.
// Pure freestanding C11 targeting Blackhole RV32IM via RapidTT device HAL.

#include "bh_cb.h"
#include "bh_compute.h"
#include "bh_dram.h"
#include "bh_noc.h"
#include "bh_regs.h"
#include "bh_ring.h"

#define V41_OPC_SFPAND    0x7Eu
#define V41_OPC_SFPNOT    0x80u
#define V41_OPC_SFPADD    0x85u
#define V41_OPC_SFPMUL    0x86u
#define V41_OPC_SFPTRANSP 0x8Cu
#define V41_OPC_SFPSHFT2  0x94u
#define V41_SFPSHFT2_ROR1 3u
#define V41_SFP_CC_NONE   4u
#define V41_SFP_ARG_IMM   1u
#define V41_SFP_ARG_VC    4u
#define V41_SFP_FMT_I32   4u
#define V41_SFP_MOD_KEEP  BH_SFP_ADDR_MOD_KEEP

#define DR_EXPERTS 128u
#define DR_TOP     3u
#define DR_VECS    (DR_EXPERTS / 32u)
#define DR_RAW     4u
#define DR_SAVED   32u
#define DR_STATUS  15u
#define DR_ID_MASK (DR_EXPERTS - 1u)
#define DR_NEG_INF 0xFF800000u
#define DR_SUMS    192u
#define DR_SPILL   224u
#define DR_PACKET  16u
#define DR_STAGING 64u

BH_INLINE void dr_sfp_load(uint32_t lreg, uint32_t row, uint32_t mod0) {
    bh_tt(BH_TT(BH_OPC_SFPLOAD, (lreg << 20) | (mod0 << 16) | (V41_SFP_MOD_KEEP << 13) | row));
}

BH_INLINE void dr_sfp_store(uint32_t lreg, uint32_t row, uint32_t mod0) {
    bh_tt(BH_TT(BH_OPC_SFPSTORE, (lreg << 20) | (mod0 << 16) | (V41_SFP_MOD_KEEP << 13) | row));
}

BH_INLINE void dr_sfp_add(uint32_t b, uint32_t c, uint32_t d) {
    bh_tt(BH_TT(V41_OPC_SFPADD, (BH_L_ONE << 16) | (b << 12) | (c << 8) | (d << 4)));
}

BH_INLINE void dr_sfp_mul(uint32_t a, uint32_t b, uint32_t d) {
    bh_tt(BH_TT(V41_OPC_SFPMUL, (a << 16) | (b << 12) | (BH_L_ZERO << 8) | (d << 4)));
}

BH_INLINE void dr_sfp_and(uint32_t vb, uint32_t vc, uint32_t vd, uint32_t mod1) {
    bh_tt(BH_TT(V41_OPC_SFPAND, (vb << 12) | (vc << 8) | (vd << 4) | mod1));
}

BH_INLINE void dr_sfp_not(uint32_t vc, uint32_t vd) {
    bh_tt(BH_TT(V41_OPC_SFPNOT, (vc << 8) | (vd << 4)));
}

BH_INLINE void dr_sfp_ror1(uint32_t src, uint32_t dst) {
    bh_tt(BH_TT(V41_OPC_SFPSHFT2, (src << 8) | (dst << 4) | V41_SFPSHFT2_ROR1));
    bh_tt(BH_TT(BH_OPC_SFPNOP, 0));
}

BH_INLINE void dr_sfp_transp(void) {
    bh_tt(BH_TT(V41_OPC_SFPTRANSP, 0));
}

// Accumulates a 64-wide FP32 draft router dot product for one face band across 4 outputs.
static void dr_dot64(uint32_t face, uint32_t input, uint32_t wbase, uint32_t band) {
    const uint32_t w = wbase + band;
    dr_sfp_load(4, input + band, 0);
    dr_sfp_load(5, input + band + 2u, 0);
    bh_sfp(BH_OPC_SFPSHFT, 28u, 15u, 6u, V41_SFP_ARG_IMM | V41_SFP_ARG_VC);
    bh_sfp_if(6, BH_SFP_IF_NEGATIVE);
    bh_sfp(BH_OPC_SFPSWAP, 0, 5, 4, 0);
    bh_sfp_endif();
    dr_sfp_ror1(5, 5);
    dr_sfp_load(0, w, 0);
    dr_sfp_ror1(5, 5);
    dr_sfp_load(1, w + 16u, 0);
    dr_sfp_ror1(5, 5);
    dr_sfp_load(2, w + 32u, 0);
    dr_sfp_ror1(5, 5);
    dr_sfp_load(3, w + 48u, 0);
    bh_sfp_if(6, BH_SFP_IF_NEGATIVE);
    bh_sfp(BH_OPC_SFPSWAP, 0, 5, 4, 0);
    bh_sfp_endif();

    dr_sfp_mul(4, 3, 3);
    dr_sfp_mul(4, 0, 0);
    dr_sfp_mul(4, 1, 1);
    dr_sfp_mul(4, 2, 2);
    dr_sfp_store(3, DR_SPILL, 0);
    dr_sfp_load(4, w + 2u, 0);
    dr_sfp_load(3, w + 18u, 0);
    dr_sfp_load(6, w + 34u, 0);
    dr_sfp_load(7, w + 50u, 0);
    dr_sfp_mul(5, 4, 4);
    dr_sfp_mul(5, 6, 6);
    dr_sfp_mul(5, 7, 7);
    dr_sfp_mul(5, 3, 5);
    dr_sfp_load(3, DR_SPILL, 0);

    dr_sfp_transp();
    dr_sfp_store(7, DR_SPILL, 0);
    dr_sfp_load(7, DR_SUMS + face, 0);
    dr_sfp_add(7, 0, 7);
    dr_sfp_add(7, 4, 7);
    dr_sfp_add(7, 1, 7);
    dr_sfp_add(7, 5, 7);
    dr_sfp_load(0, DR_SPILL, 0);
    dr_sfp_add(7, 2, 7);
    dr_sfp_add(7, 6, 7);
    dr_sfp_add(7, 3, 7);
    dr_sfp_add(7, 0, 7);
    dr_sfp_store(7, DR_SUMS + face, 0);
}

// Sign-magnitude max reduction across 32 lanes in L0.
BH_NOINLINE void dr_max_all_l0(void) {
    bh_sfp_mov(0, 1);
    bh_sfp_mov(0, 2);
    bh_sfp_mov(0, 3);
    bh_sfp_set(4, 0);
    bh_sfp_set(5, 0);
    bh_sfp_set(6, 0);
    bh_sfp_set(7, 0);
    dr_sfp_transp();
    bh_sfp_sort(0, 1);
    bh_sfp_sort(2, 3);
    bh_sfp_sort(1, 3);
    bh_sfp_mov(3, 0);
    for (uint32_t off = 4u; off != 0u; off >>= 1) {
        bh_sfp_mov(0, 1);
        for (uint32_t j = 0; j < off; ++j) dr_sfp_ror1(1, 1);
        bh_sfp_sort(0, 1);
        bh_sfp_mov(1, 0);
    }
}

// Selects top-3 of 128 draft experts with sqrt(softplus(x)) scoring and lowest-ID tie break.
static void dr_router_select_math(void) {
    const uint32_t tmp_s = DR_SAVED + DR_VECS + DR_TOP;
    const uint32_t tmp_id = tmp_s + 1u;
    const uint32_t tmp_peak = tmp_s + 2u;
    bh_math_dst(0);
    bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));

    // Score = sqrt(softplus(x)) approximated via exp(-|x|) and Newton rsqrt.
    bh_sfpu_use(BH_SFPU_EXP);
    for (uint32_t i = 0; i < DR_VECS; ++i) {
        dr_sfp_load(0, 2u * i, 0);
        bh_sfp_set(5, bh_f32_to_u32(80.0f));
        bh_sfp_sort(0, 5);
        bh_sfp_set(5, bh_f32_to_u32(-80.0f));
        bh_sfp_sort(5, 0);
        dr_sfp_store(0, 2u * (DR_SAVED + i), 0);
        bh_sfp(BH_OPC_SFPSETSGN, 1, 0, 0, 1);
        bh_sfp_set(7, BH_EXP_ROUNDER);
        bh_sfp_exp_body();  // L2 = exp(-|x|)
        bh_sfp_set(4, 0);
        dr_sfp_load(0, 2u * (DR_SAVED + i), 0);
        bh_sfp_sort(4, 0);  // max(x, 0)
        // softplus(x) ~ max(x, 0) + exp(-|x|) - 0.5*exp(-2|x|)
        dr_sfp_mul(2, 2, 3);
        bh_sfp_set(5, bh_f32_to_u32(-0.5f));
        bh_sfp_mad(3, 5, 2, 3, 0);
        dr_sfp_add(0, 3, 0);
        // Add expert routing bias and save ranked score.
        dr_sfp_load(1, 2u * (DR_RAW + i), 0);
        dr_sfp_add(0, 1, 0);
        dr_sfp_store(0, 2u * (DR_SAVED + i), 0);
        dr_sfp_store(BH_L_ZERO, 2u * i, V41_SFP_FMT_I32);
    }

    // Extract top-3 winners with lowest-ID tie breaking.
    for (uint32_t k = 0; k < DR_TOP; ++k) {
        bh_sfp_set(2, DR_NEG_INF);
        bh_sfp_set(3, 0);
        for (uint32_t i = 0; i < DR_VECS; ++i) {
            dr_sfp_load(0, 2u * (DR_SAVED + i), V41_SFP_FMT_I32);
            bh_sfp_mov(2, 4);
            bh_sfp_mov(0, 5);
            bh_sfp_sort(4, 5);
            bh_sfp(BH_OPC_SFPIADD, 0, 5, 2, 2);
            bh_sfp_if(2, BH_SFP_IF_NONZERO);
            bh_sfp_set(3, i * 32u);
            bh_sfp_endif();
            bh_sfp_mov(5, 2);
        }
        dr_sfp_store(2, 2u * tmp_s, V41_SFP_FMT_I32);
        dr_sfp_store(3, 2u * tmp_id, V41_SFP_FMT_I32);
        bh_sfp_mov(2, 0);
        dr_max_all_l0();
        dr_sfp_store(0, 2u * tmp_peak, V41_SFP_FMT_I32);

        // Lowest-ID bid among lanes matching exact peak.
        dr_sfp_load(2, 2u * tmp_s, V41_SFP_FMT_I32);
        dr_sfp_load(3, 2u * tmp_id, V41_SFP_FMT_I32);
        dr_sfp_not(3, 3);
        bh_sfp_set(4, DR_ID_MASK);
        dr_sfp_and(4, 3, 3, 1);
        bh_sfp(BH_OPC_SFPIADD, 0, 0, 2, 2);
        bh_sfp_if(2, BH_SFP_IF_NONZERO);
        bh_sfp_set(3, 0);
        bh_sfp_endif();
        bh_sfp_mov(3, 0);
        dr_max_all_l0();
        dr_sfp_not(0, 0);
        bh_sfp_set(4, DR_ID_MASK);
        dr_sfp_and(4, 0, 0, 1);
        dr_sfp_store(0, 2u * (DR_SAVED + DR_VECS + k), V41_SFP_FMT_I32);

        // Mask winner from remaining iterations.
        for (uint32_t i = 0; i < DR_VECS; ++i) {
            bh_sfp_set(4, i * 32u);
            bh_sfp(BH_OPC_SFPIADD, 0, 0, 4, 2);
            bh_sfp_if(4, BH_SFP_IF_ZERO);
            bh_sfp_set(5, DR_NEG_INF);
            dr_sfp_store(5, 2u * (DR_SAVED + i), V41_SFP_FMT_I32);
            bh_sfp_set(5, 1u);
            dr_sfp_store(5, 2u * i, V41_SFP_FMT_I32);
            bh_sfp_endif();
        }
    }

    // Normalize winning weights to sum 1.5 across selected experts.
    bh_sfp_set(4, 0);
    for (uint32_t i = 0; i < DR_VECS; ++i) {
        dr_sfp_load(0, 2u * (DR_RAW + i), 0);
        dr_sfp_load(1, 2u * i, V41_SFP_FMT_I32);
        bh_sfp_if(1, BH_SFP_IF_ZERO);
        bh_sfp_set(0, 0);
        bh_sfp_endif();
        dr_sfp_store(0, 2u * (DR_RAW + i), 0);
        dr_sfp_add(4, 0, 4);
    }
    bh_sfp_mov(4, 0);
    bh_sfp_mov(4, 1);
    bh_sfp_mov(4, 2);
    bh_sfp_mov(4, 3);
    bh_sfp_set(4, 0);
    bh_sfp_set(5, 0);
    bh_sfp_set(6, 0);
    bh_sfp_set(7, 0);
    dr_sfp_transp();
    dr_sfp_add(0, 1, 0);
    dr_sfp_add(2, 3, 2);
    dr_sfp_add(0, 2, 0);
    for (uint32_t off = 4u; off != 0u; off >>= 1) {
        bh_sfp_mov(0, 1);
        for (uint32_t j = 0; j < off; ++j) dr_sfp_ror1(1, 1);
        dr_sfp_add(0, 1, 0);
    }
    bh_sfp_set(4, 0x1EB5817Fu);  // 1e-20f
    dr_sfp_add(0, 4, 0);
    bh_tt(BH_TT(BH_OPC_SFPARECIP, (0 << 8) | (3 << 4)));
    bh_sfp_set(5, bh_f32_to_u32(1.5f));
    dr_sfp_mul(3, 5, 3);
    for (uint32_t i = 0; i < DR_VECS; ++i) {
        dr_sfp_load(0, 2u * (DR_RAW + i), 0);
        dr_sfp_mul(0, 3, 0);
        dr_sfp_store(0, 2u * (DR_RAW + i), 0);
    }
    for (uint32_t k = 0; k < DR_TOP; ++k) {
        dr_sfp_load(0, 2u * (DR_SAVED + DR_VECS + k), V41_SFP_FMT_I32);
        dr_sfp_store(0, 2u * k, V41_SFP_FMT_I32);
    }
    dr_sfp_store(BH_L_ZERO, 2u * DR_STATUS, V41_SFP_FMT_I32);
}

// Draft router compute: dot64 panel accumulation or top-3 selection (mode via arg 0).
void v41_draft_router_compute_main(void) {
    const uint32_t select_mode = bh_get_arg_u32(0);
    const uint32_t blocks = bh_get_arg_u32(1);
    const uint32_t rows = bh_get_arg_u32(2);
    bh_compute_hw_startup(0, 0, 16);
    bh_copy_init(0);
    if (select_mode) {
        bh_cb_wait_front(0, 1);
        bh_tile_regs_acquire();
        bh_copy_tile(0, 0, 0);
        bh_cb_pop_front(0, 1);
        if (bh_is_math()) dr_router_select_math();
        bh_tile_regs_commit();
        bh_cb_reserve_back(16, 1);
        bh_tile_regs_wait();
        bh_pack_tile(0, 16);
        bh_tile_regs_release();
        bh_cb_push_back(16, 1);
        return;
    }
    bh_tile_regs_acquire();
    for (uint32_t b = 0; b < blocks; ++b) {
        if ((b & 1u) == 0u) {
            bh_cb_wait_front(0, 1);
            bh_copy_tile(0, 0, 0);
            bh_cb_pop_front(0, 1);
        }
        bh_cb_wait_front(1, 1);
        bh_copy_tile(1, 0, 1);
        bh_cb_pop_front(1, 1);
        if (bh_is_math()) {
            const uint32_t off = (b & 1u) * 32u;
            bh_math_dst(0);
            bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));
            for (uint32_t face = 0; face < 16u * rows; face += 16u) {
                if (b == 0u) dr_sfp_store(BH_L_ZERO, DR_SUMS + face, 0);
                dr_dot64(face, face + off, 64u, 0u);
                dr_dot64(face, face + off, 64u, 4u);
                dr_dot64(face, face + off, 64u, 8u);
                dr_dot64(face, face + off, 64u, 12u);
            }
        }
    }
    bh_tile_regs_commit();
    bh_cb_reserve_back(16, 1);
    bh_tile_regs_wait();
    bh_pack_tile(3, 16);
    bh_tile_regs_release();
    bh_cb_push_back(16, 1);
}

// Draft IO: handles router gather/select emission and accepted tree-leaf row moves.
void v41_draft_io_main(void) {
    const uint32_t mode = bh_graph_arg(0);
    if (mode == 0u) {
        // Draft router select IO (5 cores): bias + mid logits -> sorted top-3 packet.
        const bh_dram_accessor_t bias = bh_graph_mem(1, DR_EXPERTS * 4u);
        const bh_dram_accessor_t dst = bh_graph_mem(2, DR_PACKET * 4u);
        const uint32_t mid = bh_graph_arg(3);
        const uint32_t box = bh_graph_arg(4);
        const uint32_t row = bh_logical_x();
        if (bh_noc_index() == 0u) {
            bh_cb_reserve_back(0, 1);
            const uint32_t addr = bh_cb_write_ptr(0);
            bh_noc_async_read(bh_dram_noc_addr(&bias, 0, 0), addr + DR_RAW * 128u, DR_EXPERTS * 4u);
            bh_noc_semaphore_wait(bh_l1(box), 32u);
            bh_noc_semaphore_set(bh_l1(box), 0);
            bh_noc_async_read(bh_noc_worker_addr(bh_logical_x(), bh_logical_y(), mid + 1024u), addr, DR_EXPERTS * 4u);
            bh_noc_read_barrier();
            bh_cb_push_back(0, 1);
        } else {
            bh_cb_wait_front(16, 1);
            bh_invalidate_l1();
            const uint32_t addr = bh_cb_read_ptr(16);
            BH_L1_PTR tile = bh_l1(addr);
            BH_L1_PTR out = tile + DR_STAGING;
            const uint32_t bad = tile[DR_STATUS * 32u];
            if (bad) {
                for (uint32_t i = 0; i < 2u * DR_TOP; ++i) out[i] = 0;
            } else {
                uint32_t ids[DR_TOP];
                for (uint32_t i = 0; i < DR_TOP; ++i) ids[i] = tile[i * 32u];
                for (uint32_t i = 1u; i < DR_TOP; ++i) {
                    const uint32_t key = ids[i];
                    int32_t j = (int32_t)i - 1;
                    while (j >= 0 && ids[j] > key) {
                        ids[j + 1] = ids[j];
                        --j;
                    }
                    ids[j + 1] = key;
                }
                for (uint32_t i = 0; i < DR_TOP; ++i) {
                    out[i] = ids[i];
                    out[DR_TOP + i] = tile[DR_RAW * 32u + ids[i]];
                }
            }
            out[2u * DR_TOP] = bad;
            for (uint32_t i = 2u * DR_TOP + 1u; i < DR_PACKET; ++i) out[i] = 0;
            bh_settle(addr + (DR_STAGING + DR_PACKET - 1u) * 4u);
            bh_noc_async_write(addr + DR_STAGING * 4u, bh_dram_noc_addr(&dst, row, 0), DR_PACKET * 4u);
            bh_noc_write_barrier();
            bh_cb_pop_front(16, 1);
        }
    } else {
        // Accepted draft tree-leaf row move: plan [2+N, 16] u32.
        const uint32_t plan_addr = bh_graph_arg(1);
        const uint32_t n = bh_graph_arg(2);
        const uint32_t i = bh_me();
        if (i >= n) return;
        const bh_dram_accessor_t plan = bh_dram_init(plan_addr, 64u);
        const uint32_t base = bh_cb_write_ptr(0);
        BH_L1_PTR slots = bh_l1(base);
        BH_L1_PTR info = bh_l1(base + 64u);
        const uint32_t row_buf = base + 128u;
        bh_noc_async_read(bh_dram_noc_addr(&plan, 0, 0), base, 64u);
        bh_noc_async_read(bh_dram_noc_addr(&plan, 2u + i, 0), base + 64u, 64u);
        bh_noc_read_barrier();
        const uint32_t src = slots[0], dst = slots[1];
        const bh_dram_accessor_t mem = bh_dram_init(info[0], info[1]);
        const uint32_t bytes = info[1], stride = info[2], pages = info[3];
        for (uint32_t off = 0; off < pages; ++off) {
            bh_noc_async_read(bh_dram_noc_addr(&mem, src * stride + off, 0), row_buf, bytes);
            bh_noc_read_barrier();
            bh_noc_async_write(row_buf, bh_dram_noc_addr(&mem, dst * stride + off, 0), bytes);
            bh_noc_write_barrier();
        }
    }
}

// Draft verify kernel: compares proposed draft token IDs against target argmax IDs
// and writes accepted prefix length + first correction token into CB 16 / output DRAM.
void v41_draft_verify_main(void) {
    const uint32_t depth = bh_graph_arg(3);
    const bh_dram_accessor_t draft_ids = bh_graph_mem(0, 64u);
    const bh_dram_accessor_t target_ids = bh_graph_mem(1, 64u);
    const bh_dram_accessor_t out = bh_graph_mem(2, 64u);
    const uint32_t buf_addr = bh_cb_write_ptr(bh_noc_index());
    BH_L1_PTR buf = bh_l1(buf_addr);

    for (uint32_t task = bh_graph_first(); task < bh_graph_tasks(); task += bh_graph_stride()) {
        bh_noc_async_read(bh_dram_noc_addr(&draft_ids, task, 0), buf_addr, 64u);
        bh_noc_async_read(bh_dram_noc_addr(&target_ids, task, 0), buf_addr + 64u, 64u);
        bh_noc_read_barrier();

        BH_L1_PTR d = buf;
        BH_L1_PTR t = buf + 16u;
        uint32_t accepted = 0;
        uint32_t next_tok = t[0];
        for (uint32_t k = 0; k < depth && k < 16u; ++k) {
            if (d[k] == t[k]) {
                accepted = k + 1u;
                next_tok = (k + 1u < 16u) ? t[k + 1u] : t[k];
            } else {
                next_tok = t[k];
                break;
            }
        }
        buf[32] = accepted;
        buf[33] = next_tok;
        bh_settle(buf_addr + 132u);
        bh_noc_async_write(buf_addr + 128u, bh_dram_noc_addr(&out, task, 0), 64u);
        bh_noc_write_barrier();
    }
}

// Draft head compute: folds 4-term draft residual/expert contributions with RNE BF16 rounding.
void v41_draft_head_compute_main(void) {
    const uint32_t tasks = bh_get_arg_u32(0);
    const uint32_t mean_mode = bh_get_arg_u32(1);
    const uint32_t cols = bh_get_arg_u32(2);
    const uint32_t vecs = cols / 32u;
    bh_compute_hw_startup(0, 0, 16);
    bh_copy_init(0);
    for (uint32_t t = 0; t < tasks; ++t) {
        bh_cb_wait_front(0, 1);
        bh_tile_regs_acquire();
        bh_copy_tile(0, 0, 0);
        bh_cb_pop_front(0, 1);
        if (bh_is_math()) {
            bh_math_dst(0);
            bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));
            for (uint32_t i = 0; i < vecs; ++i) {
                dr_sfp_load(0, 2u * i, 0);
                dr_sfp_load(1, 2u * (i + vecs), 0);
                dr_sfp_add(0, 1, 0);
                dr_sfp_load(1, 2u * (i + 2u * vecs), 0);
                dr_sfp_add(0, 1, 0);
                dr_sfp_load(1, 2u * (i + 3u * vecs), 0);
                dr_sfp_add(0, 1, 0);
                if (mean_mode) {
                    bh_sfp_set(2, 0x3E800000u);  // 0.25f
                    dr_sfp_mul(0, 2, 0);
                    // RNE BF16 rounding on finite values.
                    bh_sfp(BH_OPC_SFPSHFT, 0xFF0u, 0, 3, V41_SFP_ARG_IMM | V41_SFP_ARG_VC);
                    bh_sfp_set(4, 1u);
                    dr_sfp_and(4, 3, 3, 1);
                    bh_sfp_set(4, 0x7FFFu);
                    bh_sfp(BH_OPC_SFPIADD, 0, 4, 3, V41_SFP_CC_NONE);
                    bh_sfp(BH_OPC_SFPIADD, 0, 0, 3, V41_SFP_CC_NONE);
                    bh_sfp_set(4, 0xFFFF0000u);
                    dr_sfp_and(4, 3, 0, 1);
                }
                dr_sfp_store(0, 2u * i, 0);
            }
        }
        bh_tile_regs_commit();
        bh_cb_reserve_back(16, 1);
        bh_tile_regs_wait();
        bh_pack_tile(0, 16);
        bh_tile_regs_release();
        bh_cb_push_back(16, 1);
    }
}
