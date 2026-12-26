// DeepSeek V4.1 greedy argmax, NVFP4 record decode, row pick, and status gather.
// Pure freestanding C11 targeting Blackhole RV32IM via RapidTT device HAL.

#include "bh_cb.h"
#include "bh_compute.h"
#include "bh_dram.h"
#include "bh_noc.h"
#include "bh_regs.h"
#include "bh_ring.h"

#define V41_OPC_SFPAND    0x7Eu
#define V41_OPC_SFPOR     0x7Fu
#define V41_OPC_SFPNOT    0x80u
#define V41_OPC_SFPMUL    0x86u
#define V41_OPC_SFPTRANSP 0x8Cu
#define V41_OPC_SFPSHFT2  0x94u
#define V41_SFPSHFT2_ROR1 3u
#define V41_SFP_CC_NONE   4u
#define V41_SFP_CC_LT0    0u
#define V41_SFP_ARG_IMM   1u
#define V41_SFP_ARG_VC    4u
#define V41_SFP_FMT_I32   4u
#define V41_SFP_MOD_KEEP  BH_SFP_ADDR_MOD_KEEP
#define V41_SFP_IF_LT0    BH_SFP_IF_NEGATIVE
#define V41_SFP_IF_EQ0    BH_SFP_IF_ZERO
#define V41_SFP_IF_NE0    BH_SFP_IF_NONZERO

// Compile-time sampling configuration (override via -D).
#ifndef V41_SAMPLE_CHECK
#define V41_SAMPLE_CHECK 0
#endif
#ifndef V41_SAMPLE_MERGE
#define V41_SAMPLE_MERGE 0
#endif
#ifndef V41_SAMPLE_WIDTH
#define V41_SAMPLE_WIDTH 32768u
#endif
#ifndef V41_SAMPLE_PARTS
#define V41_SAMPLE_PARTS 128u
#endif
#ifndef V41_SAMPLE_OFFSET
#define V41_SAMPLE_OFFSET 0u
#endif

#define SAMPLE_CHECK  (V41_SAMPLE_CHECK)
#define SAMPLE_MERGE  (V41_SAMPLE_MERGE)
#define SAMPLE_WIDTH  ((uint32_t)(V41_SAMPLE_WIDTH))
#define SAMPLE_PARTS  ((uint32_t)(V41_SAMPLE_PARTS))
#define SAMPLE_SPAN   (((SAMPLE_WIDTH + 64u * SAMPLE_PARTS - 1u) / (64u * SAMPLE_PARTS)) * 64u)
#define SAMPLE_BYTES  (SAMPLE_PARTS * 8u)
#define SAMPLE_POISON 0x7F800000u
#define SAMPLE_IDMASK ((1u << 17) - 1u)

#define SAMPLE_LANE_SCORE 2u
#define SAMPLE_LANE_ID    4u
#define SAMPLE_BIDS       6u

BH_INLINE void gr_sfp_load(uint32_t lreg, uint32_t row, uint32_t mod0) {
    bh_tt(BH_TT(BH_OPC_SFPLOAD, (lreg << 20) | (mod0 << 16) | (V41_SFP_MOD_KEEP << 13) | row));
}

BH_INLINE void gr_sfp_store(uint32_t lreg, uint32_t row, uint32_t mod0) {
    bh_tt(BH_TT(BH_OPC_SFPSTORE, (lreg << 20) | (mod0 << 16) | (V41_SFP_MOD_KEEP << 13) | row));
}

BH_INLINE void gr_sfp_and(uint32_t vb, uint32_t vc, uint32_t vd, uint32_t mod1) {
    bh_tt(BH_TT(V41_OPC_SFPAND, (vb << 12) | (vc << 8) | (vd << 4) | mod1));
}

BH_INLINE void gr_sfp_or(uint32_t vb, uint32_t vc, uint32_t vd, uint32_t mod1) {
    bh_tt(BH_TT(V41_OPC_SFPOR, (vb << 12) | (vc << 8) | (vd << 4) | mod1));
}

BH_INLINE void gr_sfp_not(uint32_t vc, uint32_t vd) {
    bh_tt(BH_TT(V41_OPC_SFPNOT, (vc << 8) | (vd << 4)));
}

BH_INLINE void gr_sfp_mul(uint32_t a, uint32_t b, uint32_t d) {
    bh_tt(BH_TT(V41_OPC_SFPMUL, (a << 16) | (b << 12) | (BH_L_ZERO << 8) | (d << 4)));
}

BH_INLINE void gr_sfp_ror1(uint32_t src, uint32_t dst) {
    bh_tt(BH_TT(V41_OPC_SFPSHFT2, (src << 8) | (dst << 4) | V41_SFPSHFT2_ROR1));
    bh_tt(BH_TT(BH_OPC_SFPNOP, 0));
}

BH_INLINE void gr_sfp_transp(void) {
    bh_tt(BH_TT(V41_OPC_SFPTRANSP, 0));
}

// Sign-magnitude max of a and b into dst (preserves total order including subnormals).
BH_INLINE void gr_sfp_max_smag(uint32_t a, uint32_t b, uint32_t dst) {
    bh_sfp_mov(a, dst);
    bh_sfp_mov(b, 7);
    bh_sfp_sort(dst, 7);
    bh_sfp_mov(7, dst);
}

// Reduces L0 across all 32 lanes via SFPTRANSP + 3 subvector rotations; result in L0.
BH_NOINLINE void gr_sfp_max_all_l0(void) {
    bh_sfp_mov(0, 1);
    bh_sfp_mov(0, 2);
    bh_sfp_mov(0, 3);
    bh_sfp_set(4, 0);
    bh_sfp_set(5, 0);
    bh_sfp_set(6, 0);
    bh_sfp_set(7, 0);
    gr_sfp_transp();
    bh_sfp_sort(0, 1);  // 1 = max(0,1)
    bh_sfp_sort(2, 3);  // 3 = max(2,3)
    bh_sfp_sort(1, 3);  // 3 = max(0..3)
    bh_sfp_mov(3, 0);
    for (uint32_t off = 4u; off != 0u; off >>= 1) {
        bh_sfp_mov(0, 1);
        for (uint32_t j = 0; j < off; ++j) gr_sfp_ror1(1, 1);
        bh_sfp_sort(0, 1);
        bh_sfp_mov(1, 0);
    }
}

// Greedy argmax IO: mover 0 reads vocab window or shard pairs; mover 1 writes result.
void v41_greedy_io_main(void) {
    const bh_dram_accessor_t src = bh_graph_mem(0, SAMPLE_MERGE ? SAMPLE_BYTES : SAMPLE_WIDTH * 4u);
    const bh_dram_accessor_t dst =
        bh_graph_mem(1, !SAMPLE_MERGE ? SAMPLE_BYTES : SAMPLE_CHECK ? 64u : bh_graph_tasks() * 4u);
    for (uint32_t task = bh_graph_first(); task < bh_graph_tasks(); task += bh_graph_stride()) {
        const uint32_t row = SAMPLE_MERGE ? task : (task / SAMPLE_PARTS);
        const uint32_t part = task % SAMPLE_PARTS;
        if (bh_noc_index() == 0u) {
            const uint32_t start = (part * (SAMPLE_WIDTH / 16u) / SAMPLE_PARTS) * 16u;
            const uint32_t base = SAMPLE_MERGE ? 0u : (start < SAMPLE_WIDTH - SAMPLE_SPAN ? start : SAMPLE_WIDTH - SAMPLE_SPAN);
            bh_cb_reserve_back(0, 1);
            bh_noc_async_read(bh_dram_noc_addr(&src, row, base * 4u), bh_cb_write_ptr(0),
                              SAMPLE_MERGE ? SAMPLE_BYTES : SAMPLE_SPAN * 4u);
            if (!SAMPLE_MERGE && !SAMPLE_CHECK) {
                bh_cb_reserve_back(9, 1);
                const uint32_t id_addr = bh_cb_write_ptr(9);
                *bh_l1(id_addr) = base + (uint32_t)V41_SAMPLE_OFFSET;
                bh_settle(id_addr);
                bh_cb_push_back(9, 1);
            }
            bh_noc_read_barrier();
            bh_cb_push_back(0, 1);
        } else {
            bh_cb_wait_front(16, 1);
            const uint32_t addr = bh_cb_read_ptr(16);
            if (!SAMPLE_MERGE) {
                bh_noc_async_write(addr + ((part * 8u) % 64u), bh_dram_noc_addr(&dst, row, part * 8u), 8u);
            } else if (SAMPLE_CHECK) {
                bh_noc_async_write(addr, bh_dram_noc_addr(&dst, row, 0), 64u);
            } else {
                bh_noc_async_write(addr + ((row * 4u) % 64u), bh_dram_noc_addr(&dst, 0, row * 4u), 4u);
            }
            bh_noc_write_barrier();
            bh_cb_pop_front(16, 1);
        }
    }
}

// Per-vector argmax scan, exact-peak tie-breaking on lowest token ID, and poison propagation.
BH_NOINLINE void gr_reduce_math(uint32_t base) {
    const uint32_t vectors = SAMPLE_MERGE ? (SAMPLE_PARTS / 32u) : (SAMPLE_SPAN / 32u);
    bh_math_dst(0);
    bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));
    // L2 = peak, L3 = best id, L4 = mask/tmp.
    bh_sfp_set(2, 0xFF800000u);  // -inf
    bh_sfp_set(3, 0);
    bh_sfp_set(5, 0x7FFFFFFFu);
    bh_sfp_set(6, SAMPLE_POISON);
    for (uint32_t i = 0; i < vectors; ++i) {
        gr_sfp_load(0, 2u * (SAMPLE_MERGE ? (2u * i) : i), V41_SFP_FMT_I32);
        if (SAMPLE_CHECK) {
            gr_sfp_and(5, 0, 0, 1);
            gr_sfp_max_smag(2, 0, 2);
        } else {
            if (!SAMPLE_MERGE) {
                gr_sfp_and(5, 0, 1, 1);  // L1 = |bits|
                bh_sfp_if(1, V41_SFP_IF_EQ0);
                bh_sfp_set(0, 0);
                bh_sfp_endif();
                // Any nonfinite magnitude (>= poison) forces +inf poison.
                bh_sfp_set(6, SAMPLE_POISON);
                bh_sfp(BH_OPC_SFPIADD, 0, 1, 6, 2u | 8u);  // |bits| - poison >= 0
                bh_sfp_set(0, SAMPLE_POISON);
                bh_sfp_endif();
                bh_sfp_set(6, SAMPLE_POISON);
            }
            gr_sfp_max_smag(2, 0, 4);
            bh_sfp(BH_OPC_SFPIADD, 0, 4, 2, 2);
            bh_sfp_if(2, V41_SFP_IF_NE0);
            if (SAMPLE_MERGE) {
                gr_sfp_load(3, 2u * (2u * i + 1u), V41_SFP_FMT_I32);
            } else {
                bh_sfp_set(3, (i / 2u) * 64u + (i % 2u));
            }
            bh_sfp_endif();
            bh_sfp_mov(4, 2);
        }
    }
    if (!SAMPLE_MERGE && !SAMPLE_CHECK) {
        bh_sfp_set(4, base);
        bh_sfp(BH_OPC_SFPIADD, 0, 4, 3, V41_SFP_CC_NONE);
        bh_tt(BH_TT(BH_OPC_SFPNOP, 0));
    }
    gr_sfp_store(2, 2u * SAMPLE_LANE_SCORE, V41_SFP_FMT_I32);
    if (!SAMPLE_CHECK) gr_sfp_store(3, 2u * SAMPLE_LANE_ID, V41_SFP_FMT_I32);

    // Pass 2: reduce lane scores across all 32 lanes.
    gr_sfp_load(0, 2u * SAMPLE_LANE_SCORE, V41_SFP_FMT_I32);
    gr_sfp_max_all_l0();
    if (SAMPLE_CHECK && SAMPLE_MERGE) {
        bh_sfp_set(2, SAMPLE_POISON);
        bh_sfp_set(3, 0);
        bh_sfp(BH_OPC_SFPIADD, 0, 0, 2, 2);
        bh_sfp_if(2, V41_SFP_IF_LT0);
        bh_sfp_set(3, 0xFFFFFFFFu);
        bh_sfp_endif();
        gr_sfp_store(3, 0, V41_SFP_FMT_I32);
        bh_sfp_set(3, 0);
        gr_sfp_store(3, 2, V41_SFP_FMT_I32);
        return;
    }
    gr_sfp_store(0, 0, V41_SFP_FMT_I32);
    if (SAMPLE_CHECK) {
        bh_sfp_set(3, 0);
        gr_sfp_store(3, 2, V41_SFP_FMT_I32);
        return;
    }

    // Bid (~id & mask) only for lanes matching exact peak; max bid gives min ID.
    gr_sfp_load(2, 2u * SAMPLE_LANE_SCORE, V41_SFP_FMT_I32);
    gr_sfp_load(3, 2u * SAMPLE_LANE_ID, V41_SFP_FMT_I32);
    gr_sfp_not(3, 3);
    bh_sfp_set(4, SAMPLE_IDMASK);
    gr_sfp_and(4, 3, 3, 1);
    bh_sfp(BH_OPC_SFPIADD, 0, 0, 2, 2);
    bh_sfp_if(2, V41_SFP_IF_NE0);
    bh_sfp_set(3, 0);
    bh_sfp_endif();
    gr_sfp_store(3, 2u * SAMPLE_BIDS, V41_SFP_FMT_I32);

    // Pass 3: reduce bids across lanes.
    gr_sfp_load(0, 2u * SAMPLE_BIDS, V41_SFP_FMT_I32);
    gr_sfp_max_all_l0();
    gr_sfp_not(0, 0);
    bh_sfp_set(4, SAMPLE_IDMASK);
    gr_sfp_and(4, 0, 0, 1);
    if (SAMPLE_MERGE) {
        gr_sfp_load(2, 0, V41_SFP_FMT_I32);
        bh_sfp_set(4, SAMPLE_POISON);
        bh_sfp(BH_OPC_SFPIADD, 0, 4, 2, 2);
        bh_sfp_if(2, V41_SFP_IF_EQ0);
        bh_sfp_set(0, 0xFFFFFFFFu);
        bh_sfp_endif();
        gr_sfp_store(0, 0, V41_SFP_FMT_I32);
    }
    gr_sfp_store(0, 2, V41_SFP_FMT_I32);
}

// Greedy argmax compute kernel operating on CB 0 -> CB 16.
void v41_greedy_compute_main(void) {
    const uint32_t tasks = bh_get_arg_u32(0);
    bh_compute_hw_startup(0, 0, 16);
    bh_copy_init(0);
    for (uint32_t task = 0; task < tasks; ++task) {
        uint32_t base = 0;
        if (!SAMPLE_MERGE && !SAMPLE_CHECK) {
            bh_cb_wait_front(9, 1);
            base = *bh_l1(bh_cb_read_ptr(9));
            bh_cb_pop_front(9, 1);
        }
        bh_cb_wait_front(0, 1);
        bh_tile_regs_acquire();
        bh_copy_tile(0, 0, 0);
        bh_cb_pop_front(0, 1);
        if (bh_is_math()) gr_reduce_math(base);
        bh_tile_regs_commit();
        bh_cb_reserve_back(16, 1);
        bh_tile_regs_wait();
        bh_pack_tile(0, 16);
        bh_tile_regs_release();
        bh_cb_push_back(16, 1);
    }
}

// Broadcasts 4 BF16/FP32 scales from image vectors (img, img+1) into out+{1,3,..,15}.
BH_NOINLINE void rec_broadcast_scales(uint32_t img_vec, uint32_t out_vec) {
    for (uint32_t p = 0; p < 2u; ++p) {
        gr_sfp_load(0, 2u * (img_vec + p), 0);
        // Zero upper half, rotate 4, sum; split halves for 4-way broadcast across rows.
        gr_sfp_load(1, 2u * (img_vec + p), 0);
        bh_sfp_mov(0, 2);
        for (uint32_t j = 0; j < 4u; ++j) gr_sfp_ror1(2, 2);
        bh_sfp_mad(BH_L_ONE, 0, 2, 0, 0);
        for (uint32_t k = 0; k < 4u; ++k) {
            bh_sfp_mov(0, 3);
            for (uint32_t j = 0; j < (k & 3u); ++j) gr_sfp_ror1(3, 3);
            gr_sfp_store(3, 2u * (out_vec + 8u * p + 2u * k + 1u), 0);
        }
    }
}

// Decodes E2M1 nibble magnitudes in L0 (0..7) -> {0,0.5,1,1.5,2,3,4,6} scaled by L3 -> L2.
BH_NOINLINE void rec_decode_e2m1_nibbles(uint32_t dst_row) {
    bh_sfp_set(4, 0x3F000000u);  // 0.5f
    bh_sfp_set(5, 7u);
    gr_sfp_and(5, 0, 1, 1);  // mag = w & 7
    bh_sfp(BH_OPC_SFPSHFT, 22u, 1, 2, V41_SFP_ARG_IMM | V41_SFP_ARG_VC);
    bh_sfp(BH_OPC_SFPIADD, 0, 4, 2, V41_SFP_CC_NONE);
    // mag < 2 -> 0.5f; mag == 0 -> 0.0f.
    bh_sfp(BH_OPC_SFPIADD, 0xFFEu, 1, 1, V41_SFP_CC_LT0);
    bh_sfp_mov(4, 2);
    bh_sfp_endif();
    bh_sfp(BH_OPC_SFPIADD, 0xFFFu, 1, 1, V41_SFP_CC_LT0);
    bh_sfp_mov(BH_L_ZERO, 2);
    bh_sfp_endif();
    gr_sfp_mul(2, 3, 2);
    bh_sfp_set(5, 8u);
    gr_sfp_and(5, 0, 1, 1);
    bh_sfp(BH_OPC_SFPSHFT, 28u, 1, 1, V41_SFP_ARG_IMM | V41_SFP_ARG_VC);
    gr_sfp_or(1, 2, 2, 1);
    gr_sfp_store(2, dst_row, V41_SFP_FMT_I32);
}

// Decodes 16 packed NVFP4 records (CB 0: uint32 codes, CB 1: BF16 scales) into 4 FP32 tiles (CB 16).
void v41_record_values_compute_main(void) {
    const uint32_t tasks = bh_get_arg_u32(0);
    bh_compute_hw_startup(0, 0, 16);
    bh_copy_init(0);
    for (uint32_t task = 0; task < tasks; ++task) {
        bh_cb_wait_front(0, 1);
        bh_cb_wait_front(1, 1);
        bh_tile_regs_acquire();
        bh_copy_tile(0, 0, 0);
        bh_copy_tile(1, 0, 1);
        bh_cb_pop_front(0, 1);
        bh_cb_pop_front(1, 1);
        if (bh_is_math()) {
            bh_math_dst(0);
            bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));
            for (uint32_t k = 0; k < 4u; ++k) {
                const uint32_t codes = 2u * k;
                const uint32_t image = 32u + codes;
                const uint32_t out = 64u + 16u * k;
                rec_broadcast_scales(image, out);
                gr_sfp_load(6, 2u * codes, V41_SFP_FMT_I32);
                gr_sfp_load(7, 2u * (codes + 1u), V41_SFP_FMT_I32);
                for (uint32_t t = 0; t < 8u; ++t) {
                    gr_sfp_load(3, 2u * (out + 2u * t + 1u), 0);
                    bh_sfp_mov(6, 0);
                    rec_decode_e2m1_nibbles(2u * (out + 2u * t));
                    bh_sfp_mov(7, 0);
                    rec_decode_e2m1_nibbles(2u * (out + 2u * t + 1u));
                    if (t < 7u) {
                        bh_sfp(BH_OPC_SFPSHFT, 0xFFCu, 6, 6, V41_SFP_ARG_IMM | V41_SFP_ARG_VC);
                        bh_sfp(BH_OPC_SFPSHFT, 0xFFCu, 7, 7, V41_SFP_ARG_IMM | V41_SFP_ARG_VC);
                    }
                }
            }
        }
        bh_tile_regs_commit();
        bh_cb_reserve_back(16, 4);
        bh_tile_regs_wait();
        for (uint32_t t = 0; t < 4u; ++t) bh_pack_tile(2u + t, 16);
        bh_tile_regs_release();
        bh_cb_push_back(16, 4);
    }
}

// Copies one row from src starting at page into a single-row dst buffer.
void v41_pick_main(void) {
    const uint32_t t = bh_graph_first();
    if (t >= bh_graph_tasks()) return;
    const uint32_t src_page = bh_graph_arg(2);
    const uint32_t dst_page = bh_graph_arg(3);
    const uint32_t page = bh_graph_arg(4);
    const uint32_t block = bh_graph_arg(5);
    const uint32_t at = t * block;
    const bh_dram_accessor_t src = bh_graph_mem(0, src_page);
    const bh_dram_accessor_t dst = bh_graph_mem(1, dst_page);
    const uint32_t l1 = bh_cb_write_ptr(bh_noc_index());
    bh_noc_async_read(bh_dram_noc_addr(&src, page + at / src_page, at % src_page), l1, block);
    bh_noc_read_barrier();
    bh_noc_async_write(l1, bh_dram_noc_addr(&dst, at / dst_page, at % dst_page), block);
    bh_noc_write_barrier();
}

// Scans 40-layer routing status lines against coverage bitmasks; publishes first miss.
void v41_status_gather_main(void) {
    const uint32_t layers = 40u;
    const uint32_t experts = 384u;
    const uint32_t predict = bh_graph_arg(2u + layers);
    const uint32_t batch = bh_graph_arg(3u + layers);
    const bh_dram_accessor_t coverage = bh_graph_mem(0, 64u);
    const bh_dram_accessor_t ids = bh_graph_mem(1, predict ? (batch * 4u) : 64u);
    const uint32_t buf_addr = bh_cb_write_ptr(bh_noc_index());
    BH_L1_PTR masks = bh_l1(buf_addr);
    BH_L1_PTR rows = masks + layers * 16u;

    const uint32_t group = (2u * layers) / batch;
    for (uint32_t first = 0; first < layers; first += group) {
        const uint32_t end = (first + group < layers) ? (first + group) : layers;
        BH_L1_PTR row = rows;
        for (uint32_t l = first; l < end; ++l) {
            bh_noc_async_read(bh_dram_noc_addr(&coverage, l, 0), buf_addr + l * 64u, 64u);
            const bh_dram_accessor_t route = bh_graph_mem(2u + l, 128u);
            for (uint32_t r = 0; r < batch; ++r, row += 16)
                bh_noc_async_read(bh_dram_noc_addr(&route, r, 0), (uint32_t)(uintptr_t)row, 64u);
        }
        bh_noc_read_barrier();

        row = rows;
        for (uint32_t l = first; l < end; ++l) {
            BH_L1_PTR mask = masks + 16u * l;
            for (uint32_t r = 0; r < batch; ++r, row += 16) {
                if (row[12]) continue;
                for (uint32_t k = 0; k < 6u; ++k) {
                    const uint32_t eid = row[k];
                    if (eid >= experts || (mask[eid / 32u] & (1u << (eid % 32u)))) continue;
                    row[0] = (uint32_t)(-2) - (l * experts + eid);
                    bh_settle((uint32_t)(uintptr_t)row);
                    bh_noc_async_write((uint32_t)(uintptr_t)row, bh_dram_noc_addr(&ids, 0, 0), 4u);
                    bh_noc_write_barrier();
                    return;
                }
            }
        }
    }
}
