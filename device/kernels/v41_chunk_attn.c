// DeepSeek V4.1 chunked prefill 11x5 / 11x10 dual-attention slab, window, and DSA index kernels.
#include "bh_compute.h"
#include "bh_ring.h"

#define V41_SLOTS 32u
#define V41_SLOT_CONTEXT 512u
#define V41_INV_SQRT512 0x3D3504F3u
#define V41_KV_PAGE_KEYS 2048u
#define V41_KV_PAGE_SHIFT 11u
#define V41_KV_PANEL_SHIFT (V41_KV_PAGE_SHIFT - 5u)
#define V41_KV_PANEL_MASK ((1u << V41_KV_PANEL_SHIFT) - 1u)
#define V41_KV_INVALID 0xFFFFFFFFu

#define V41_INDEX_PACKET_STRIDE 16448u

// ---- 11x5 / 11x10 dual-attention layout helpers ----

typedef struct {
    uint32_t slot, start, end, live;
    const volatile uint32_t *meta;
} v41_flash_panel_t;

static inline uint32_t v41_chunk_first(bool is_pair, uint32_t is_decoder, uint32_t offset) {
    const uint32_t id = BH_GRID_X * bh_logical_y() + bh_logical_x();
    if (is_pair) return (id % 55u) - 32u * is_decoder;
    return id + offset;
}

static inline uint32_t v41_chunk_arg(uint32_t common_base, uint32_t pair_stride, uint32_t i) {
    const uint32_t shift = (pair_stride && bh_logical_y() >= 5u) ? pair_stride : 0u;
    return bh_get_common_arg_u32(common_base + 2u + i + shift);
}

static inline uint64_t v41_slab_worker_addr(uint32_t worker, uint32_t addr, uint32_t first_core) {
    const uint32_t w = first_core + worker;
    return bh_noc_worker_addr(w % BH_GRID_X, w / BH_GRID_X, addr);
}

static inline uint32_t v41_slab_query_of(uint32_t i) {
    if (i < 22u) return i;
    return 22u + (i - 22u);
}

static inline uint32_t v41_slab_producer_of(uint32_t q, uint32_t t) {
    return 32u + ((q + t) % 22u);
}

static inline uint32_t v41_slab_job_of(uint32_t q, uint32_t t) {
    return (q + t) / 22u;
}

static v41_flash_panel_t v41_flash_panel_read(uint32_t ctrl_arg, uint32_t table_l1) {
    v41_flash_panel_t p = {V41_SLOTS, V41_SLOT_CONTEXT, 0u, 0u, bh_l1(table_l1)};
    const bh_dram_accessor_t ctrl = bh_graph_mem(ctrl_arg, 1024u);
    for (uint32_t r = 0; r < 32u; ++r)
        bh_noc_async_read(bh_dram_noc_addr(&ctrl, r, 0u), table_l1 + 64u * r, 64u);
    bh_noc_read_barrier();

    for (uint32_t r = 0; r < 32u; ++r) {
        const uint32_t pos = p.meta[16u * r], s = p.meta[16u * r + 1u];
        if (s >= V41_SLOTS || pos >= V41_SLOT_CONTEXT) continue;
        if (p.slot == V41_SLOTS) p.slot = s;
        if (s == p.slot && pos < p.start) p.start = pos;
    }
    if (p.slot == V41_SLOTS) p.start = 0u;
    for (uint32_t r = 0; r < 32u; ++r) {
        const uint32_t pos = p.meta[16u * r], s = p.meta[16u * r + 1u];
        if (p.slot < V41_SLOTS && s == p.slot && pos < V41_SLOT_CONTEXT && (pos - p.start) < 32u) {
            p.live |= 1u << r;
            if (pos >= p.end) p.end = pos + 1u;
        }
    }
    return p;
}

static inline void v41_wait_ge(uint32_t addr, uint32_t target) {
    BH_L1_PTR p = bh_l1(addr);
    do bh_invalidate_l1();
    while (*p < target);
}

// ---- Compute helpers ----

static void v41_sfpu_apply_mask_and_scale(uint32_t score_dst, uint32_t mask_dst, uint32_t scale_bits) {
    if (!bh_is_math()) return;
    bh_sfp_set(4u, scale_bits);
    bh_sfp_set(5u, 0xFF800000u);  // -inf
    BH_SFPU_EACH({
        bh_sfp_load(0u, score_dst);
        bh_sfp_load(1u, mask_dst);
        bh_sfp_mad(0u, 4u, BH_L_ZERO, 0u, 0u);
        // Negative mask entries encode -inf in bit 31.
        bh_sfp_if(1u, BH_SFP_IF_NEGATIVE);
        bh_sfp_mov(5u, 0u);
        bh_sfp_endif();
        bh_sfp_store_next(0u, score_dst);
    });
}

static void v41_sfpu_online_softmax(uint32_t score_dst, uint32_t state_dst, bool first, bool last, uint32_t sink_bits) {
    if (!bh_is_math()) return;
    if (first) {
        bh_sfp_set(4u, sink_bits);
        BH_SFPU_EACH({
            bh_sfp_mov(4u, 0u);
            bh_sfp_store_next(0u, state_dst);
        });
    }
    // New max m_new = max(m_old, scores), alpha = exp(m_old - m_new), p = exp(scores - m_new).
    bh_sfpu_max_tile(state_dst, score_dst, 4u);
    BH_SFPU_EACH({
        bh_sfp_load(0u, state_dst);
        bh_sfp_load(1u, 4u);
        bh_sfp_mad(BH_L_ONE, 0u, 1u, 0u, BH_MAD_NEG_C);
        bh_sfp_store_next(0u, 5u);
    });
    bh_sfpu_exp_tile(5u);  // alpha in Dst[5]

    BH_SFPU_EACH({
        bh_sfp_load(0u, score_dst);
        bh_sfp_load(1u, 4u);
        bh_sfp_mad(BH_L_ONE, 0u, 1u, 0u, BH_MAD_NEG_C);
        bh_sfp_store_next(0u, score_dst);
    });
    bh_sfpu_exp_tile(score_dst);

    // Update running l in state_dst (sum of exp scores + l_old * alpha).
    if (!first) {
        bh_sfpu_mul_tile(state_dst, 5u, state_dst);
        bh_sfpu_add_tile(state_dst, score_dst, state_dst);
    } else {
        bh_sfpu_add_tile(5u, score_dst, state_dst);
    }
    if (last) bh_sfpu_recip_tile(state_dst);
}

static void v41_sfpu_inv_rope_cols(uint32_t dst, uint32_t phase_dst) {
    if (!bh_is_math()) return;
    BH_SFPU_EACH({
        bh_sfp_load(0u, dst);
        bh_sfp_load(1u, phase_dst);
        if (bh_v & 1u) bh_sfp(BH_OPC_SFPSETSGN, 1u, 1u, 1u, 1u);
        bh_sfp_mad(0u, 1u, BH_L_ZERO, 0u, 0u);
        bh_sfp_store_next(0u, dst);
    });
}

// ---- Entry 1: v41_chunk_heads_window_compute_main ----

void v41_chunk_heads_window_compute_main(void) {
    bh_compute_init(bh_risc_id());
    bh_compute_hw_startup(2u, 3u, 16u);

    bh_cb_wait_front(8u, 1u);
    const uint32_t hdr = bh_is_unpack() ? bh_l1(bh_cb_read_ptr(8u))[0] : 5u;
    const uint32_t sink_bits = bh_is_unpack() ? bh_l1(bh_cb_read_ptr(8u))[1] : 0u;
    bh_cb_pop_front(8u, 1u);
    const uint32_t tiles = hdr & 0xFFFFu;
    if (!tiles) return;

    bh_cb_wait_front(2u, 16u);
    for (uint32_t t = 0; t < tiles; ++t) {
        const bool first = (t == 0u), last = (t + 1u == tiles);
        bh_cb_wait_front(3u, 16u);
        bh_cb_wait_front(4u, 1u);

        // QK^T -> Dst[0], mask -> Dst[1], online softmax -> P in CB 24, state in CB 25.
        bh_matmul_init(2u, 3u, 1u, 1u, 1u, 16u);
        bh_tile_regs_acquire();
        for (uint32_t k = 0; k < 16u; ++k) bh_matmul_block(2u, 3u, k, k, 0u, 1u, 1u, 16u);
        bh_copy_init(4u);
        bh_copy_tile(4u, 0u, 1u);
        bh_cb_pop_front(4u, 1u);
        if (!first) {
            bh_cb_wait_front(25u, 1u);
            bh_copy_init(25u);
            bh_copy_tile(25u, 0u, 2u);
            bh_cb_pop_front(25u, 1u);
        }
        v41_sfpu_apply_mask_and_scale(0u, 1u, V41_INV_SQRT512);
        v41_sfpu_online_softmax(0u, 2u, first, last, sink_bits);
        bh_tile_regs_commit();
        bh_cb_reserve_back(24u, 1u);
        bh_cb_reserve_back(25u, 1u);
        bh_tile_regs_wait();
        bh_pack_tile(0u, 24u);
        bh_pack_tile(2u, 25u);
        bh_tile_regs_release();
        bh_cb_push_back(24u, 1u);
        bh_cb_push_back(25u, 1u);

        // P @ V across 16 output columns.
        bh_cb_wait_front(24u, 1u);
        bh_cb_wait_front(25u, 1u);
        for (uint32_t col = 0; col < 16u; ++col) {
            bh_reconfig_srca(3u);
            bh_reconfig_srcb(24u);
            bh_matmul_init(24u, 3u, 0u, 1u, 1u, 1u);
            bh_tile_regs_acquire();
            bh_matmul_block(24u, 3u, 0u, col, 0u, 1u, 1u, 1u);
            bh_copy_init(25u);
            bh_copy_tile(25u, 0u, 1u);
            if (!first) {
                bh_cb_wait_front(26u, 1u);
                bh_copy_init(26u);
                bh_copy_tile(26u, 0u, 2u);
                bh_cb_pop_front(26u, 1u);
                bh_sfpu_mul_tile(2u, 1u, 2u);
                bh_sfpu_add_tile(0u, 2u, 0u);
            }
            if (last) bh_sfpu_mul_tile(0u, 1u, 0u);
            if (last && col >= 14u) {
                bh_cb_wait_front(5u, 1u);
                bh_copy_init(5u);
                bh_copy_tile(5u, 0u, 3u);
                bh_cb_pop_front(5u, 1u);
                v41_sfpu_inv_rope_cols(0u, 3u);
            }
            bh_tile_regs_commit();
            const uint32_t out_cb = last ? 17u : 26u;
            bh_cb_reserve_back(out_cb, 1u);
            bh_tile_regs_wait();
            bh_pack_tile(0u, out_cb);
            bh_tile_regs_release();
            bh_cb_push_back(out_cb, 1u);
        }
        bh_cb_pop_front(24u, 1u);
        bh_cb_pop_front(3u, 16u);
    }
    bh_cb_pop_front(25u, 1u);
    bh_cb_pop_front(2u, 16u);
}

// ---- Entry 2: v41_chunk_heads_slab_compute_main ----

static void v41_chunk_attention_add_compute(uint32_t rows) {
    const uint32_t cb_in = 0u, cb_sums = 1u, cb_x_in = 6u, cb_gamma_t = 7u;
    const uint32_t cb_out = 16u, cb_bf = 17u, cb_x = 18u, cb_sq = 20u, cb_inv = 21u;
    bh_copy_init(cb_in);
    bh_cb_wait_front(cb_gamma_t, 8u);

    for (uint32_t row = 0; row < rows; ++row) {
        for (uint32_t s = 0; s < 16u; ++s) {
            bh_cb_wait_front(cb_in, 2u);
            bh_tile_regs_acquire();
            bh_copy_tile(cb_in, 0u, 0u);
            bh_copy_tile(cb_in, 1u, 1u);
            bh_cb_pop_front(cb_in, 2u);
            bh_sfpu_add_tile(0u, 1u, 2u);
            bh_sfpu_mul_tile(2u, 2u, 3u);
            bh_tile_regs_commit();
            bh_cb_reserve_back(cb_out, 2u);
            bh_cb_reserve_back(cb_bf, 2u);
            bh_tile_regs_wait();
            bh_pack_tile(2u, cb_out);
            bh_pack_tile(3u, cb_out);
            bh_pack_tile(2u, cb_bf);
            bh_pack_tile(3u, cb_bf);
            bh_tile_regs_release();
            bh_cb_push_back(cb_out, 2u);
            bh_cb_push_back(cb_bf, 2u);
        }

        bh_cb_wait_front(cb_sums, 2u);
        bh_tile_regs_acquire();
        bh_copy_tile(cb_sums, 0u, 0u);
        bh_copy_tile(cb_sums, 1u, 1u);
        bh_sfpu_add_tile(0u, 1u, 0u);
        bh_sfpu_rsqrt_tile(0u);
        bh_cb_pop_front(cb_sums, 2u);
        bh_tile_regs_commit();
        bh_cb_reserve_back(cb_inv, 1u);
        bh_tile_regs_wait();
        bh_pack_tile(0u, cb_inv);
        bh_tile_regs_release();
        bh_cb_push_back(cb_inv, 1u);

        bh_cb_wait_front(cb_inv, 1u);
        bh_cb_wait_front(cb_x_in, 8u);
        for (uint32_t p = 0; p < 8u; ++p) {
            bh_tile_regs_acquire();
            bh_copy_tile(cb_x_in, p, 0u);
            bh_copy_tile(cb_gamma_t, p, 1u);
            bh_copy_tile(cb_inv, 0u, 2u);
            bh_sfpu_mul_tile(0u, 2u, 0u);
            bh_sfpu_mul_tile(0u, 1u, 0u);
            bh_tile_regs_commit();
            bh_cb_reserve_back(cb_x, 1u);
            bh_tile_regs_wait();
            bh_pack_tile(0u, cb_x);
            bh_tile_regs_release();
            bh_cb_push_back(cb_x, 1u);
        }
        bh_cb_pop_front(cb_x_in, 8u);
        bh_cb_reserve_back(cb_sq, 1u);
        bh_tile_regs_acquire();
        bh_copy_tile(cb_inv, 0u, 0u);
        bh_cb_pop_front(cb_inv, 1u);
        bh_tile_regs_commit();
        bh_tile_regs_wait();
        bh_pack_tile(0u, cb_sq);
        bh_tile_regs_release();
        bh_cb_push_back(cb_sq, 1u);
    }
    bh_cb_pop_front(cb_gamma_t, 8u);
}

void v41_chunk_heads_slab_compute_main(void) {
    bh_compute_init(bh_risc_id());
    const uint32_t ptr = bh_launch()->arg_ptr[bh_risc_id()];
    const uint32_t mode = ptr ? bh_get_arg_u32(0) : 0u;
    if (mode == 1u) {
        const uint32_t rows = bh_get_arg_u32(1);
        bh_compute_hw_startup(0u, 0u, 16u);
        v41_chunk_attention_add_compute(rows);
        return;
    }

    const uint32_t rounds = ptr ? bh_get_arg_u32(1) : 1u;
    const uint32_t parts = ptr && bh_get_arg_u32(2) ? bh_get_arg_u32(2) : 1u;
    const uint32_t QUERY = 2u, WINDOW = 3u, SINKS = 4u, PHASES = 5u, RAW = 6u, GO = 8u;
    const uint32_t RECORDS = 18u, P = 24u, SECOND = 25u, SUMS = 26u, TURN = 27u, FIRST = 28u;

    bh_compute_hw_startup(RAW, WINDOW, SUMS);
    bh_cb_wait_front(GO, 1u);
    const uint32_t go = bh_is_unpack() ? *bh_l1(bh_cb_read_ptr(GO)) : 1u;
    bh_cb_pop_front(GO, 1u);
    if (!go) return;

    bh_cb_wait_front(SINKS, parts);
    for (uint32_t round = 0; round < rounds; ++round) {
        // Turn raw queries (CB 6) into rotated query tiles (CB 2) using CB 27.
        bh_cb_wait_front(TURN, 1u);
        for (uint32_t part = 0; part < parts; ++part) {
            bh_cb_wait_front(RAW, 16u);
            bh_copy_init(RAW);
            bh_cb_reserve_back(QUERY, 16u);
            for (uint32_t k = 0; k < 16u; ++k) {
                bh_tile_regs_acquire();
                bh_copy_tile(RAW, k, 0u);
                if (k >= 14u) {
                    bh_copy_tile(TURN, 0u, 1u);
                    v41_sfpu_inv_rope_cols(0u, 1u);
                }
                bh_tile_regs_commit();
                bh_tile_regs_wait();
                bh_pack_tile(0u, QUERY);
                bh_tile_regs_release();
            }
            bh_cb_push_back(QUERY, 16u);
            bh_cb_pop_front(RAW, 16u);
        }
        bh_cb_pop_front(TURN, 1u);

        for (uint32_t group = 0; group < 5u; ++group) {
            const bool first = (group == 0u), last = (group == 4u);
            const uint32_t kv = first ? WINDOW : RECORDS;
            const uint32_t swap = (first && (round & 1u)) ? 32u : 0u;
            const uint32_t at[4] = {swap, swap + 16u, 32u - swap, 48u - swap};
            bh_reconfig_srca(kv);
            bh_reconfig_srcb(QUERY);
            bh_matmul_init(QUERY, kv, 1u, 1u, 1u, 16u);

            for (uint32_t part = 0; part < parts; ++part) {
                const uint32_t q = last ? 0u : 16u * part;
                bh_cb_wait_front(QUERY, last ? 16u : 16u * part + 16u);
                for (uint32_t pair = 0; pair < 2u; ++pair) {
                    bh_tile_regs_acquire();
                    bh_cb_wait_front(kv, 32u * (pair + 1u));
                    for (uint32_t k = 0; k < 16u; ++k)
                        bh_matmul_block(QUERY, kv, q + k, at[2u * pair] + k, 0u, 1u, 1u, 16u);
                    const uint32_t st_cb = pair ? FIRST : (first ? SINKS : SECOND);
                    if (!first || pair) bh_cb_wait_front(st_cb, pair ? part + 1u : 1u);
                    bh_copy_init(st_cb);
                    bh_copy_tile(st_cb, pair ? part : (first ? part : 0u), 2u);
                    if (!first && !pair) bh_cb_pop_front(SECOND, 1u);
                    v41_sfpu_online_softmax(0u, 2u, first && !pair, last && pair, 0u);
                    bh_tile_regs_commit();
                    const uint32_t state = pair ? SECOND : FIRST;
                    bh_cb_reserve_back(P, 2u);
                    bh_cb_reserve_back(state, 1u);
                    bh_tile_regs_wait();
                    bh_pack_tile(0u, P);
                    bh_pack_tile(1u, P);
                    bh_pack_tile(2u, state);
                    bh_tile_regs_release();
                    bh_cb_push_back(P, 2u);
                    bh_cb_push_back(state, 1u);
                }
                if (last) bh_cb_pop_front(QUERY, 16u);
            }

            bh_reconfig_srcb(P);
            bh_matmul_init(P, kv, 0u, 1u, 1u, 4u);
            if (last) bh_cb_wait_front(PHASES, 2u);
            for (uint32_t part = 0; part < parts; ++part) {
                bh_cb_wait_front(P, 4u);
                bh_cb_wait_front(SECOND, part + 1u);
                for (uint32_t col = 0; col < 16u; ++col) {
                    const bool turned = last && col >= 14u;
                    bh_tile_regs_acquire();
                    for (uint32_t j = 0; j < 4u; ++j)
                        bh_matmul_block(P, kv, j, at[j] + col, 0u, 1u, 1u, 4u);
                    if (!first) {
                        bh_cb_wait_front(SUMS, 1u);
                        bh_copy_init(SUMS);
                        bh_copy_tile(SUMS, 0u, 1u);
                        bh_cb_pop_front(SUMS, 1u);
                        bh_sfpu_add_tile(0u, 1u, 0u);
                    }
                    if (turned) {
                        bh_copy_init(PHASES);
                        bh_copy_tile(PHASES, col - 14u, 2u);
                        v41_sfpu_inv_rope_cols(0u, 2u);
                    }
                    bh_tile_regs_commit();
                    const uint32_t to = last ? ((col & 1u) ? 20u : 17u) : SUMS;
                    bh_cb_reserve_back(to, 1u);
                    bh_tile_regs_wait();
                    bh_pack_tile(0u, to);
                    bh_tile_regs_release();
                    bh_cb_push_back(to, 1u);
                }
                bh_cb_pop_front(P, 4u);
                bh_cb_pop_front(FIRST, 1u);
            }
            bh_cb_pop_front(kv, 64u);
        }
        bh_cb_pop_front(SECOND, parts);
        bh_cb_pop_front(PHASES, 2u);
    }
    bh_cb_pop_front(SINKS, parts);
}

// ---- Entry 3: v41_chunk_index_score_main ----

static inline uint32_t v41_smag_order(uint32_t w) {
    return (w & 0x80000000u) ? (w ^ 0x80000000u) : ~w;
}

static uint32_t v41_index_cutoff(const volatile uint32_t *packets, uint32_t lists, uint32_t needed, uint32_t *scratch) {
    uint32_t *rev = scratch, *index = rev + 64u, *key = index + 64u, *winners = key + 64u;
    uint32_t width = 1u;
    while (width < lists) width <<= 1;
    for (uint32_t j = 0; j < width; ++j) {
        const volatile uint32_t *a = packets + j * (V41_INDEX_PACKET_STRIDE / 4u);
        rev[j] = (j < lists && v41_smag_order(a[0]) < v41_smag_order(a[2047])) ? 2047u : 0u;
        index[j] = 0u;
        key[j] = 0u;
        winners[width + j] = j;
    }
    if (lists == 1u) {
        const uint32_t r = needed - 1u;
        const uint32_t idx = (r % 128u) * 16u + (r / 128u);
        return packets[idx ^ rev[0]];
    }
    uint32_t remaining = needed, last = 0xFFFFFFFFu;
    for (uint32_t step = needed >> 1; step; step >>= 1) {
        const uint32_t limit = lists * (step - 1u);
        if (remaining <= limit) continue;
        for (uint32_t j = 0; j < lists; ++j) {
            const uint32_t r = index[j] + step - 1u;
            const uint32_t idx = (r % 128u) * 16u + (r / 128u);
            key[j] = v41_smag_order(packets[j * (V41_INDEX_PACKET_STRIDE / 4u) + (idx ^ rev[j])]);
        }
        for (uint32_t i = width - 1u; i; --i) {
            const uint32_t a = winners[2u * i], b = winners[2u * i + 1u];
            winners[i] = key[a] >= key[b] ? a : b;
        }
        while (remaining > limit) {
            const uint32_t j = winners[1];
            if (key[j] < last) last = key[j];
            remaining -= step;
            index[j] += step;
            if (remaining <= limit) break;
            const uint32_t r = index[j] + step - 1u;
            const uint32_t idx = (r % 128u) * 16u + (r / 128u);
            key[j] = v41_smag_order(packets[j * (V41_INDEX_PACKET_STRIDE / 4u) + (idx ^ rev[j])]);
            for (uint32_t i = (width + j) >> 1; i; i >>= 1) {
                const uint32_t a = winners[2u * i], b = winners[2u * i + 1u];
                winners[i] = key[a] >= key[b] ? a : b;
            }
        }
    }
    return (last & 0x80000000u) ? (last ^ 0x80000000u) : ~last;
}

static void v41_row_sync(uint32_t x, uint32_t y, uint32_t box) {
    const uint32_t nx = 11u;
    if (!x) {
        bh_noc_semaphore_wait(bh_l1(box), nx - 1u);
        bh_noc_semaphore_set(bh_l1(box), 0u);
        bh_tell_all(y * nx, y * nx + nx - 1u, box + 16u, 1u, nx - 1u);
        bh_noc_write_barrier();
        bh_noc_semaphore_set(bh_l1(box + 16u), 0u);
    } else {
        bh_noc_semaphore_inc(bh_noc_worker_addr(0u, y, box), 1u);
        bh_noc_atomic_barrier();
        bh_noc_semaphore_wait(bh_l1(box + 16u), 1u);
        bh_noc_semaphore_set(bh_l1(box + 16u), 0u);
    }
}

static void v41_chunk_index_score_io(void) {
    const uint32_t nx = 11u;
    const uint32_t me = bh_graph_first(), x = me % nx, y = me / nx;
    const uint32_t box = bh_graph_arg(5), phys_pages = bh_graph_arg(6), slots = bh_graph_arg(7);
    const bh_dram_accessor_t ctrl = bh_graph_mem(0, 1024u);
    const bh_dram_accessor_t query_mem = bh_graph_mem(1, 512u);
    const bh_dram_accessor_t gate_mem = bh_graph_mem(2, 128u);
    const bh_dram_accessor_t keys_mem = bh_graph_mem(3, 1088u);
    const bh_dram_accessor_t scores_out = bh_graph_mem(4, 8192u);
    const bh_dram_accessor_t pt_mem = bh_graph_mem(8, 1024u);
    const uint32_t side = bh_noc_index();

    const uint32_t ctrl_buf = bh_cb_write_ptr(10u) + side * 4096u;
    for (uint32_t r = 0; r < 32u; ++r)
        bh_noc_async_read(bh_dram_noc_addr(&ctrl, r, 0u), ctrl_buf + 64u * r, 64u);
    bh_noc_read_barrier();

    BH_L1_PTR ctrl_w = bh_l1(ctrl_buf);
    uint32_t slot = slots, max_vis = 0u;
    for (uint32_t r = 0; r < 32u; ++r) {
        const uint32_t pos = ctrl_w[16u * r], s = ctrl_w[16u * r + 1u];
        if (s < slots && pos < V41_SLOT_CONTEXT && (pos + 1u) > max_vis) {
            max_vis = pos + 1u;
            slot = s;
        }
    }
    if (!max_vis) return;

    const uint32_t pt_buf = bh_cb_write_ptr(12u) + side * 1024u;
    bh_noc_async_read(bh_dram_noc_addr(&pt_mem, slot, 0u), pt_buf, 1024u);
    bh_noc_read_barrier();

    const uint32_t groups = (max_vis + 127u) / 128u;
    const uint32_t total_pages = (max_vis + 2047u) / 2048u;

    if (side == 0u) {
        bh_cb_reserve_back(9u, 1u);
        BH_L1_PTR m = bh_l1(bh_cb_write_ptr(9u));
        for (uint32_t i = 0; i < 3u; ++i) m[i] = groups * 4u;
        m[3] = 0u;
        bh_settle(bh_cb_write_ptr(9u) + 12u);
        bh_cb_push_back(9u, 1u);

        for (uint32_t q = 0; q < 3u; ++q) {
            const uint32_t row = q * nx + x;
            const uint32_t cb = (q & 1u) ? 2u : 0u;
            bh_cb_reserve_back(cb, 4u);
            const uint32_t ptr = bh_cb_write_ptr(cb);
            for (uint32_t h = 0; h < 32u; ++h)
                bh_noc_async_read(bh_dram_noc_addr(&query_mem, row * 32u + h, 0u), ptr + 512u * h, 512u);
            bh_noc_read_barrier();
            bh_cb_push_back(cb, 4u);

            bh_cb_reserve_back(1u, 1u);
            const uint32_t gptr = bh_cb_write_ptr(1u);
            for (uint32_t h = 0; h < 2u; ++h)
                bh_noc_async_read(bh_dram_noc_addr(&gate_mem, row, h * 64u), gptr + h * 1024u, 64u);
            bh_noc_read_barrier();
            bh_cb_push_back(1u, 1u);
        }
    }

    for (uint32_t g = 0; g < groups; ++g) {
        const uint32_t key_base = g * 128u;
        const uint32_t cb_k = (g & 1u) ? 5u : 3u;
        if (side == 0u) {
            bh_cb_reserve_back(cb_k, 16u);
            const uint32_t dst = bh_cb_write_ptr(cb_k);
            const uint32_t lp = key_base >> V41_KV_PAGE_SHIFT;
            const uint32_t pg = (lp < 256u && bh_l1(pt_buf)[lp] < phys_pages) ? bh_l1(pt_buf)[lp] : V41_KV_INVALID;
            if (pg != V41_KV_INVALID) {
                const uint32_t base = ((pg << V41_KV_PANEL_SHIFT) | ((key_base >> 5) & V41_KV_PANEL_MASK)) << 2;
                for (uint32_t t = 0; t < 16u; ++t)
                    bh_noc_async_read(bh_dram_noc_addr(&keys_mem, base + t, 0u), dst + t * 1088u, 1088u);
                bh_noc_read_barrier();
            }
            v41_row_sync(x, y, box);
            bh_cb_push_back(cb_k, 16u);
        } else {
            for (uint32_t q = 0; q < 3u; ++q) {
                const uint32_t row = q * nx + x;
                bh_cb_wait_front(16u, 1u);
                const uint32_t pg = row * total_pages + key_base / 2048u;
                const uint32_t len = (max_vis - key_base) < 128u ? (max_vis - key_base) : 128u;
                bh_noc_async_write(bh_cb_read_ptr(16u), bh_dram_noc_addr(&scores_out, pg, (key_base % 2048u) * 4u),
                                   len * 4u);
                bh_noc_write_barrier();
                bh_cb_pop_front(16u, 1u);
            }
        }
    }
    (void)&v41_index_cutoff;
}

static void v41_chunk_index_score_compute(void) {
    bh_compute_init(bh_risc_id());
    bh_compute_hw_startup(3u, 24u, 16u);

    bh_cb_wait_front(9u, 1u);
    uint32_t queries[3] = {0, 0, 0};
    if (bh_is_unpack()) {
        BH_L1_PTR m = bh_l1(bh_cb_read_ptr(9u));
        for (uint32_t q = 0; q < 3u; ++q) queries[q] = m[q];
    } else {
        for (uint32_t q = 0; q < 3u; ++q) queries[q] = 4u;
    }
    bh_cb_pop_front(9u, 1u);

    for (uint32_t q = 0; q < 3u; ++q) {
        if (!queries[q]) continue;
        const uint32_t cb_q = (q & 1u) ? 2u : 0u;
        const uint32_t groups = queries[q] / 4u;
        bh_cb_wait_front(cb_q, 4u);
        bh_cb_wait_front(1u, 1u);
        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t cb_k = (g & 1u) ? 5u : 3u;
            bh_cb_wait_front(cb_k, 16u);
            bh_matmul_init(cb_k, cb_q, 1u, 1u, 1u, 4u);
            bh_tile_regs_acquire();
            for (uint32_t k = 0; k < 4u; ++k) bh_matmul_block(cb_k, cb_q, k, k, 0u, 1u, 1u, 4u);
            // ReLU: clamp negative logits to 0 via SFPSWAP against constant 0, then scale by gate.
            if (bh_is_math()) {
                bh_sfp_set(1u, 0u);
                BH_SFPU_EACH({
                    bh_sfp_load(0u, 0u);
                    bh_sfp_sort(1u, 0u);
                    bh_sfp_store_next(0u, 0u);
                });
            }
            bh_copy_init(1u);
            bh_copy_tile(1u, 0u, 1u);
            bh_sfpu_mul_tile(0u, 1u, 0u);
            bh_tile_regs_commit();
            bh_cb_reserve_back(16u, 1u);
            bh_tile_regs_wait();
            bh_pack_tile(0u, 16u);
            bh_tile_regs_release();
            bh_cb_push_back(16u, 1u);
            bh_cb_pop_front(cb_k, 16u);
        }
        bh_cb_pop_front(cb_q, 4u);
        bh_cb_pop_front(1u, 1u);
    }
}

void v41_chunk_index_score_main(void) {
    if (bh_is_mover()) {
        bh_mover_init(bh_risc_id());
        v41_chunk_index_score_io();
    } else {
        v41_chunk_index_score_compute();
    }
}

// ---- Entry 4: v41_chunk_index_products_compute_main ----

void v41_chunk_index_products_compute_main(void) {
    bh_compute_init(bh_risc_id());
    bh_compute_hw_startup(0u, 1u, 16u);

    const uint32_t ptr = bh_launch()->arg_ptr[bh_risc_id()];
    const uint32_t tasks = ptr ? bh_get_arg_u32(0) : 0u;
    const uint32_t blocks = ptr ? bh_get_arg_u32(1) : 40u;  // 1280 / 32 = 40
    const uint32_t strips = ptr ? bh_get_arg_u32(2) : 4u;
    if (!tasks) return;

    bh_matmul_init(0u, 1u, 1u, 1u, 1u, blocks);
    for (uint32_t t = 0; t < tasks; ++t) {
        bh_cb_wait_front(0u, blocks);
        bh_cb_wait_front(1u, blocks * strips);
        bh_tile_regs_acquire();
        for (uint32_t s = 0; s < strips; ++s) {
            for (uint32_t k = 0; k < blocks; ++k)
                bh_matmul_block(0u, 1u, k, s * blocks + k, s, 1u, 1u, blocks);
        }
        bh_tile_regs_commit();
        bh_cb_pop_front(0u, blocks);
        bh_cb_pop_front(1u, blocks * strips);
        bh_cb_reserve_back(16u, strips);
        bh_tile_regs_wait();
        for (uint32_t s = 0; s < strips; ++s) bh_pack_tile(s, 16u);
        bh_tile_regs_release();
        bh_cb_push_back(16u, strips);
    }
}

// ---- Entry 5: v41_chunk_attention_io_main ----

static void v41_chunk_window_io(uint32_t common_base) {
    const uint32_t i = v41_chunk_first(false, 0u, 0u);
    const uint32_t box = v41_chunk_arg(common_base, 0u, 6u);
    const uint32_t first_core = v41_chunk_arg(common_base, 0u, 7u);
    const uint32_t coeff_off = v41_chunk_arg(common_base, 0u, 8u);
    const uint32_t slot_stride = v41_chunk_arg(common_base, 0u, 9u);
    const uint32_t store = bh_cb_write_ptr(11u);
    const uint32_t side = bh_noc_index();
    const v41_flash_panel_t panel = v41_flash_panel_read(4u, bh_cb_write_ptr(13u) + side * 2048u);
    const uint32_t start = panel.start, win_base = panel.slot * slot_stride;
    const uint32_t heads = 16u;

    if (i >= heads) {
        const uint32_t h = i - heads;
        const uint32_t raw = store + 34816u;
        const uint32_t base = (start > 127u ? start - 127u : 0u) + h * 16u;
        const bh_dram_accessor_t window = bh_dram_init(v41_chunk_arg(common_base, 0u, 1u), 2048u);
        const uint32_t j0 = side ? 8u : 0u, j1 = side ? 16u : 8u;
        for (uint32_t j = j0; j < j1; ++j) {
            const uint32_t id = base + j;
            if (id < panel.end) {
                bh_noc_async_read(bh_dram_noc_addr(&window, win_base + (id % 160u), 0u), raw + 2048u * j, 2048u);
            } else {
                for (uint32_t z = 0; z < 64u; ++z) *bh_l1(raw + 2048u * j + z * 32u) = 0u;
            }
        }
        bh_noc_read_barrier();
        for (uint32_t j = j0; j < j1; ++j) {
            for (uint32_t f = 0; f < 32u; ++f) {
                bh_noc_async_read(bh_noc_addr(bh_launch()->worker_x[bh_logical_x()],
                                              bh_launch()->worker_y[bh_logical_y()], raw + j * 2048u + f * 64u),
                                  store + f * 1024u + j * 64u, 64u);
            }
        }
        BH_L1_PTR bits = bh_l1(store + 32768u);
        const uint32_t r0 = side ? 16u : 0u, r1 = side ? 32u : 16u;
        for (uint32_t r = r0; r < r1; ++r) {
            const uint32_t p = ((panel.live >> r) & 1u) ? panel.meta[16u * r] : start;
            for (uint32_t j = 0; j < 16u; ++j)
                bits[r * 16u + j] = (base + j <= p && p < base + j + 128u) ? 0u : 0xFF800000u;
        }
        bh_noc_read_barrier();
        if (side == 0u) {
            *bh_l1(box + 19u * 16u) = 1u;
            bh_settle(box + 19u * 16u);
        } else {
            v41_wait_ge(box + 19u * 16u, 1u);
            *bh_l1(box + 19u * 16u) = 0u;
            const uint32_t tile_sem = box + 16u * (h >> 1);
            for (uint32_t rr = 0; rr < 4u; ++rr)
                bh_noc_semaphore_inc(v41_slab_worker_addr(((rr + h) & 3u) << 2, tile_sem, first_core), 1u);
            bh_noc_atomic_barrier();
            bh_noc_semaphore_wait(bh_l1(box), 4u);
            bh_noc_semaphore_set(bh_l1(box), 0u);
        }
        return;
    }

    const bool is_root = ((i & 3u) == 0u);
    const uint32_t root = i & ~3u;
    if (side == 0u) {
        bh_cb_reserve_back(8u, 1u);
        const uint32_t hdr = bh_cb_write_ptr(8u);
        bh_cb_reserve_back(2u, 16u);
        const uint32_t cb2_base = bh_cb_write_ptr(2u);
        bh_cb_reserve_back(3u, 80u);
        const uint32_t cb3_base = bh_cb_write_ptr(3u);
        bh_cb_reserve_back(4u, 5u);
        const uint32_t cb4_base = bh_cb_write_ptr(4u);

        const bh_dram_accessor_t sinks = bh_dram_init(v41_chunk_arg(common_base, 0u, 2u), 256u);
        const bh_dram_accessor_t q = bh_dram_init(v41_chunk_arg(common_base, 0u, 0u), 2048u);
        bh_noc_async_read(bh_dram_noc_addr(&sinks, 0u, coeff_off * 64u), hdr, 64u);
        for (uint32_t kk = 0; kk < 16u; ++kk) {
            const uint32_t k = (kk + i) & 15u;
            bh_noc_async_read(bh_dram_noc_addr(&q, 32u * i + k, 0u), cb2_base + 2048u * k, 2048u);
        }
        bh_noc_read_barrier();
        BH_L1_PTR line = bh_l1(hdr);
        line[1] = line[i];
        line[0] = 5u;
        bh_settle(hdr + 4u);
        bh_cb_push_back(8u, 1u);
        bh_cb_push_back(2u, 16u);

        for (uint32_t t = 0; t < 5u; ++t) {
            const uint32_t cb3_t = cb3_base + t * 65536u;
            const uint32_t cb4_t = cb4_base + t * 4096u;
            bh_noc_semaphore_wait(bh_l1(box + 16u * t), is_root ? 2u : 1u);
            bh_noc_semaphore_set(bh_l1(box + 16u * t), 0u);
            if (is_root) {
                const uint64_t src0 = v41_slab_worker_addr(heads + 2u * t, store, first_core);
                for (uint32_t kk = 0; kk < 16u; ++kk) {
                    const uint32_t k = (kk + i) & 15u;
                    bh_noc_async_read(src0 + 2048u * k, cb3_t + 4096u * k, 2048u);
                }
                for (uint32_t f = 0; f < 2u; ++f)
                    bh_noc_async_read(src0 + 32768u + f * 1024u, cb4_t + f * 2048u, 1024u);
            } else {
                bh_noc_async_read(v41_slab_worker_addr(root, cb3_t, first_core), cb3_t, 32768u);
                bh_noc_async_read(v41_slab_worker_addr(root, cb4_t, first_core), cb4_t, 2048u);
            }
            bh_noc_read_barrier();
            if (is_root) {
                bh_noc_semaphore_inc(v41_slab_worker_addr(i + 1u, box + 16u * t, first_core), 1u);
                bh_noc_semaphore_inc(v41_slab_worker_addr(i + 2u, box + 16u * t, first_core), 1u);
                bh_noc_semaphore_inc(v41_slab_worker_addr(i + 3u, box + 16u * t, first_core), 1u);
                bh_noc_atomic_barrier();
            }
            bh_cb_push_back(3u, 16u);
            bh_cb_push_back(4u, 1u);
        }

        const bh_dram_accessor_t coeff = bh_dram_init(v41_chunk_arg(common_base, 0u, 3u), 512u);
        bh_cb_reserve_back(5u, 2u);
        const uint32_t base5 = bh_cb_write_ptr(5u);
        for (uint32_t col = 0; col < 2u; ++col) {
            for (uint32_t r = 0; r < 32u; ++r) {
                for (uint32_t f = 0; f < 2u; ++f) {
                    const uint32_t off = ((r / 16u) * 32u + f * 16u + (r % 16u)) * 64u;
                    bh_noc_async_read(bh_dram_noc_addr(&coeff, r, 128u * col + 64u * f),
                                      base5 + col * 4096u + off, 64u);
                }
            }
        }
        bh_noc_read_barrier();
        bh_cb_push_back(5u, 2u);
    } else {
        const bh_dram_accessor_t out = bh_dram_init(v41_chunk_arg(common_base, 0u, 5u), 2048u);
        bh_cb_wait_front(17u, 16u);
        const uint32_t src = bh_cb_read_ptr(17u);
        for (uint32_t col = 0; col < 16u; ++col)
            bh_noc_async_write(src + col * 2048u, bh_dram_noc_addr(&out, i * 16u + col, 0u), 2048u);
        bh_noc_write_barrier();
        bh_cb_pop_front(17u, 16u);
    }
}

static void v41_chunk_slab_io(uint32_t common_base, uint32_t pair_stride) {
    const uint32_t id = BH_GRID_X * bh_logical_y() + bh_logical_x();
    const uint32_t local = id % 55u;
    const bool is_provider = (local >= 32u);
    const uint32_t side = bh_noc_index();
    const uint32_t box = v41_chunk_arg(common_base, pair_stride, 6u);
    const uint32_t first_core = (bh_logical_y() >= 5u && pair_stride) ? 55u : 0u;
    const uint32_t room = bh_cb_write_ptr(11u);
    const uint32_t sent_off = 512u;

    if (is_provider) {
        const uint32_t p_idx = local - 32u;
        const bh_dram_accessor_t rec_mem = bh_dram_init(v41_chunk_arg(common_base, pair_stride, 0u), 2048u);
        const uint32_t rounds = v41_chunk_arg(common_base, pair_stride, 7u);
        const uint32_t slots = v41_chunk_arg(common_base, pair_stride, 8u);
        for (uint32_t round = 0; round < rounds; ++round) {
            for (uint32_t slot = 0; slot < slots; ++slot) {
                bh_cb_reserve_back(16u, 16u);
                const uint32_t dst = bh_cb_write_ptr(16u);
                for (uint32_t t = 0; t < 16u; ++t) {
                    const uint32_t pg = (round * slots + slot) * 23u * 16u + p_idx * 16u + t;
                    bh_noc_async_read(bh_dram_noc_addr(&rec_mem, pg, 0u), dst + t * 2048u, 2048u);
                }
                bh_noc_read_barrier();
                bh_cb_push_back(16u, 16u);
                bh_noc_semaphore_inc(v41_slab_worker_addr(slot % 32u, box + 16u * ((slot % 16u) + 1u), first_core),
                                     1u);
            }
        }
        bh_noc_atomic_barrier();
        return;
    }

    // Consumer (cores 0..31 of each 11x5 plane).
    const uint32_t i = local;
    const uint32_t query = v41_slab_query_of(i);
    const uint32_t rounds = v41_chunk_arg(common_base, pair_stride, 7u);
    const uint32_t parts = v41_chunk_arg(common_base, pair_stride, 8u);
    const uint32_t raw_bytes = v41_chunk_arg(common_base, pair_stride, 9u);
    const uint32_t go_addr = v41_chunk_arg(common_base, pair_stride, 10u);

    const bh_dram_accessor_t go_mem = bh_dram_init(go_addr, 64u);
    const uint32_t scratch = bh_cb_write_ptr(10u) + 256u * side;
    bh_noc_async_read(bh_dram_noc_addr(&go_mem, 0u, 0u), scratch, 64u);
    bh_noc_read_barrier();
    const uint32_t go = *bh_l1(scratch);
    if (side == 0u) {
        bh_cb_reserve_back(8u, 1u);
        *bh_l1(bh_cb_write_ptr(8u)) = go;
        bh_settle(bh_cb_write_ptr(8u));
        bh_cb_push_back(8u, 1u);
    }
    if (!go) return;

    if (side == 0u) {
        const bh_dram_accessor_t sinks = bh_dram_init(v41_chunk_arg(common_base, pair_stride, 4u), 256u);
        for (uint32_t part = 0; part < parts; ++part)
            bh_noc_async_read(bh_dram_noc_addr(&sinks, 0u, part * 64u), room + part * 64u, 64u);
        bh_noc_read_barrier();
        bh_cb_reserve_back(4u, parts);
        BH_L1_PTR to = bh_l1(bh_cb_write_ptr(4u));
        BH_L1_PTR s_arr = bh_l1(room);
        for (uint32_t head = 0; head < 16u * parts; ++head)
            for (uint32_t k = 0; k < 16u; ++k)
                to[(head / 16u) * 512u + (head % 16u) * 16u + k] =
                    to[(head / 16u) * 512u + 256u + (head % 16u) * 16u + k] = s_arr[head];
        bh_settle(bh_cb_write_ptr(4u) + parts * 2048u - 4u);
        bh_cb_push_back(4u, parts);
    }

    for (uint32_t round = 0; round < rounds; ++round) {
        if (side == 0u) {
            for (uint32_t part = 0; part < parts; ++part) {
                const bh_dram_accessor_t q_mem =
                    bh_dram_init(v41_chunk_arg(common_base, pair_stride, 11u + part * 2u), raw_bytes);
                bh_cb_reserve_back(6u, 256u);
                const uint32_t q_dst = bh_cb_write_ptr(6u);
                for (uint32_t at = 0; at < 32768u; at += 16384u)
                    bh_noc_async_read(bh_dram_noc_addr(&q_mem, query, at), q_dst + at, 16384u);
                bh_noc_read_barrier();
                bh_cb_push_back(6u, 256u);
            }
            for (uint32_t t = 0; t < 16u; ++t) {
                v41_wait_ge(box + 16u * (t + 1u), round + 1u);
                const uint32_t producer = v41_slab_producer_of(query, t);
                const uint32_t slot = v41_slab_job_of(query, t) % 4u;
                bh_cb_reserve_back(18u, 16u);
                bh_noc_async_read(v41_slab_worker_addr(producer, bh_cb_read_ptr(16u) + slot * 32768u, first_core),
                                  bh_cb_write_ptr(18u), 32768u);
                bh_noc_read_barrier();
                bh_cb_push_back(18u, 16u);
            }
        } else {
            for (uint32_t part = 0; part < parts; ++part) {
                const uint32_t cb = 17u;
                const uint32_t turn = parts * round + part;
                const uint32_t to = room + (turn & 1u) * 16384u;
                const uint32_t sent = room + sent_off + (turn & 1u) * 64u;
                const uint32_t row_off = (query / 16u) * 1024u + (query % 16u) * 32u;
                for (uint32_t s = 0; s < 2u; ++s) {
                    bh_cb_wait_front(cb, 4u * s + 4u);
                    const uint32_t from = bh_cb_read_ptr(cb);
                    for (uint32_t n = 0; n < 16u; ++n) {
                        const uint32_t head = (n + i) % 16u;
                        const uint64_t peer = v41_slab_worker_addr(16u * s + head, 0u, first_core);
                        for (uint32_t tile = 0; tile < 4u; ++tile) {
                            const uint32_t src = from + (4u * s + tile) * 1024u + head * 32u;
                            const uint32_t place = to + (2u * tile) * 2048u + row_off;
                            bh_noc_async_write(src, peer + place, 32u);
                            bh_noc_async_write(src + 512u, peer + place + 512u, 32u);
                        }
                    }
                    bh_noc_write_barrier();
                    for (uint32_t n = 0; n < 16u; ++n)
                        bh_noc_semaphore_inc(v41_slab_worker_addr(16u * s + ((n + i) % 16u), sent, first_core), 1u);
                }
                bh_cb_pop_front(cb, 8u);
                v41_wait_ge(sent, 32u * (turn / 2u + 1u));
                const bh_dram_accessor_t out =
                    bh_dram_init(v41_chunk_arg(common_base, pair_stride, 12u + part * 2u), 2048u);
                const uint32_t side_h = i / 16u, head = i % 16u;
                for (uint32_t n = 0; n < 8u; ++n)
                    bh_noc_async_write(to + n * 2048u, bh_dram_noc_addr(&out, 16u * head + 8u * side_h + n, 0u), 2048u);
                bh_noc_write_barrier();
                bh_noc_atomic_barrier();
            }
        }
    }
}

void v41_chunk_attention_io_main(void) {
    bh_mover_init(bh_risc_id());
    const uint32_t common_ptr = bh_launch()->common_arg_ptr[bh_risc_id()];
    const uint32_t mode = common_ptr ? bh_get_common_arg_u32(0u) : 0u;
    if (mode == 1u) {
        v41_chunk_window_io(1u);
    } else {
        const uint32_t pair_stride = common_ptr ? bh_get_common_arg_u32(1u) : 0u;
        v41_chunk_slab_io(2u, pair_stride);
    }
}
