// DeepSeek V4.1 decode-step 384-expert router, host fetch, TB1920/BFP2/BFP4/BFP8 products, and short-pack.
#include "bh_compute.h"
#include "bh_fabric.h"
#include "bh_ring.h"

#define V41_ROUTER_EXPERTS 384u
#define V41_ROUTER_WIDTH 512u
#define V41_ROUTER_TOP 6u
#define V41_ROUTER_PACKET 32u

#define V41_ASIDE_RECORDS 2048u
#define V41_ASIDE_CORES 3u
#define V41_TB_PACKET 1792u
#define V41_TB_PAGE 1920u
#define V41_TB_LUT 1024u
#define V41_TB_PACKETS 1440u

#define V41_SCORE_UNIT 128u
#define V41_SCORE_RATE 13u
#define V41_SCORE_MASK ((1u << 25) - 1u)
#define V41_SCORE_ROOM (4u * V41_SCORE_UNIT)

typedef struct {
    uint32_t segment, offset, home, blocks;
} v41_aside_record_t;

typedef struct {
    v41_aside_record_t ring[V41_ASIDE_RECORDS];
    uint32_t posted, unused[15];
    uint32_t done[V41_ASIDE_CORES];
    uint32_t refused, unused2[12];
} v41_aside_box_t;

// ---- Shared helpers ----

static inline uint32_t v41_expert_first_word(uint32_t vec) { return (vec / 2u) * 64u + (vec % 2u); }

static inline uint32_t v41_pitch_of(uint32_t fmt) { return fmt == 1u ? 1792u : fmt == 2u ? 2560u : 4608u; }

static inline uint32_t v41_worth_age(uint32_t key, uint32_t step) {
    return key ? ((step * V41_SCORE_RATE + V41_SCORE_ROOM - key) & V41_SCORE_MASK) : V41_SCORE_MASK;
}

static void v41_assign_jobs(const uint32_t *c_arr, uint32_t n, uint32_t W, uint32_t S, uint32_t *w_out) {
    uint32_t cost[6] = {0}, many[6] = {0}, fit[6] = {0}, each[6] = {0};
    uint32_t kinds = 0u, total = 0u;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t k = 0u;
        while (k < kinds && cost[k] != c_arr[i]) ++k;
        if (k == kinds) {
            cost[kinds++] = c_arr[i];
            many[k] = 0u;
        }
        ++many[k];
    }
    uint32_t lo = 1u, hi = S * cost[0];
    for (uint32_t k = 0; k < kinds; ++k) {
        if (S * cost[k] > hi) hi = S * cost[k];
    }
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        uint32_t need = 0u;
        for (uint32_t k = 0; k < kinds; ++k) {
            const uint32_t max_s = mid / cost[k];
            need += max_s ? many[k] * ((S + max_s - 1u) / max_s) : W + 1u;
            if (need > W) break;
        }
        if (need <= W) hi = mid;
        else lo = mid + 1u;
    }
    for (uint32_t k = 0; k < kinds; ++k) {
        const uint32_t max_s = lo / cost[k];
        fit[k] = (S + max_s - 1u) / max_s;
        total += many[k] * fit[k];
        each[k] = 0u;
    }
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t k = 0; k < kinds; ++k) {
            if (cost[k] == c_arr[i]) {
                w_out[i] = fit[k] + (each[k]++ < (W - total) ? 1u : 0u);
                break;
            }
        }
    }
}

// ---- Entry 1: v41_expert_router_compute_main ----

// Computes softplus(x) + sqrt + bias ranking and top-6 normalization in Dst.
static void v41_router_sfpu_pass(uint32_t experts_n, uint32_t top_k) {
    if (!bh_is_math()) return;
    const uint32_t vectors = experts_n / 32u;
    const uint32_t raw_vecs = V41_ROUTER_WIDTH / 32u;
    const uint32_t saved = 32u;  // Dst tile 1

    bh_sfpu_use(BH_SFPU_EXP);
    bh_sfp_set(7u, BH_EXP_ROUNDER);
    // Pass 1: L2 = exp(-|x|), L1 = max(x, 0) + log1p(L2), sqrt(L1) + bias -> Dst[0..vectors-1].
    for (uint32_t i = 0; i < vectors; ++i) {
        const uint32_t row_x = 2u * i;
        const uint32_t row_s = 2u * (saved + i);
        bh_tt(BH_TT(BH_OPC_SFPLOAD, 0u << 20 | BH_SFP_ADDR_MOD_KEEP << 13 | row_x));
        bh_sfp_mov(0u, 5u);
        bh_sfp(BH_OPC_SFPSETSGN, 1u, 0u, 0u, 1u);  // -|x|
        bh_sfp_set(6u, BH_EXP_LOWEST);
        bh_sfp_sort(6u, 0u);
        bh_sfp_exp_body();  // L2 = exp(-|x|)
        // log1p(z) ~ z * (1 - z*(0.5 - z/3)) in L2.
        bh_sfp_set(3u, 0x3EAAAAABu);  // 1/3
        bh_sfp_set(4u, 0x3F000000u);  // 0.5
        bh_sfp_mad(2u, 3u, 4u, 3u, BH_MAD_NEG_A);
        bh_sfp_mad(2u, 3u, BH_L_ONE, 3u, BH_MAD_NEG_A);
        bh_sfp_mad(2u, 3u, BH_L_ZERO, 2u, 0u);
        // max(x, 0) + log1p -> L0.
        bh_sfp_set(6u, 0u);
        bh_sfp_sort(6u, 5u);  // L5 = max(x, 0)
        bh_sfp_mad(BH_L_ONE, 5u, 2u, 0u, 0u);
        bh_tt(BH_TT(BH_OPC_SFPSTORE, 0u << 20 | BH_SFP_ADDR_MOD_KEEP << 13 | row_s));
    }

    // Pass 2: sqrt(softplus) via rsqrt + mul, add bias, save score and rank.
    bh_sfpu_use(BH_SFPU_RSQRT);
    bh_sfp_set(7u, 0x7F800000u);
    for (uint32_t i = 0; i < vectors; ++i) {
        const uint32_t row_x = 2u * i;
        const uint32_t row_b = 2u * (raw_vecs + i);
        const uint32_t row_s = 2u * (saved + i);
        bh_tt(BH_TT(BH_OPC_SFPLOAD, 0u << 20 | BH_SFP_ADDR_MOD_KEEP << 13 | row_s));
        bh_sfp_mad(0u, BH_L_ONE, BH_L_ZERO, 0u, 0u);
        bh_sfp(BH_OPC_SFPSHFT, 0xFFFu, 0u, 1u, 5u);
        bh_sfp(BH_OPC_SFPIADD, 0u, BH_L_PRG0, 1u, 6u);
        bh_sfp_mad(0u, 1u, BH_L_ZERO, 2u, 0u);
        bh_sfp_mad(1u, 2u, BH_L_ZERO, 3u, BH_MAD_NEG_A);
        bh_sfp_mad(BH_L_ONE, 3u, BH_L_PRG2, 4u, 0u);
        bh_sfp_mad(3u, 4u, BH_L_PRG1, 4u, 0u);
        bh_sfp_mad(1u, 4u, BH_L_ZERO, 1u, 0u);
        bh_sfp_mad(0u, 1u, BH_L_ZERO, 2u, 0u);
        bh_sfp_mad(1u, 2u, BH_L_ONE, 3u, BH_MAD_NEG_A);
        bh_sfp(BH_OPC_SFPDIVP2, 0xFFFu, 1u, 4u, 1u);
        bh_sfp_mad(3u, 4u, 1u, 1u, 0u);
        bh_sfp_mad(0u, 1u, BH_L_ZERO, 1u, 0u);  // score = p * rsqrt(p)
        bh_sfp_if(0u, BH_SFP_IF_ZERO);
        bh_sfp_set(1u, 0u);
        bh_sfp_endif();
        bh_tt(BH_TT(BH_OPC_SFPLOAD, 2u << 20 | BH_SFP_ADDR_MOD_KEEP << 13 | row_b));
        bh_sfp_mad(BH_L_ONE, 1u, 2u, 2u, 0u);  // ranked = score + bias
        bh_tt(BH_TT(BH_OPC_SFPSTORE, 1u << 20 | BH_SFP_ADDR_MOD_KEEP << 13 | row_b));
        bh_tt(BH_TT(BH_OPC_SFPSTORE, 2u << 20 | BH_SFP_ADDR_MOD_KEEP << 13 | row_x));
    }

    // Pass 3: pairwise SFPSWAP tournament across top_k rounds.
    for (uint32_t k = 0; k < top_k; ++k) {
        bh_sfp_set(0u, 0xFF800000u);
        for (uint32_t i = k; i < vectors; ++i) {
            const uint32_t row_x = 2u * i;
            bh_tt(BH_TT(BH_OPC_SFPLOAD, 1u << 20 | BH_SFP_ADDR_MOD_KEEP << 13 | row_x));
            bh_sfp_sort(1u, 0u);
            bh_tt(BH_TT(BH_OPC_SFPSTORE, 1u << 20 | BH_SFP_ADDR_MOD_KEEP << 13 | row_x));
        }
        bh_tt(BH_TT(BH_OPC_SFPSTORE, 0u << 20 | BH_SFP_ADDR_MOD_KEEP << 13 | (2u * k)));
    }
}

void v41_expert_router_compute_main(void) {
    if (bh_is_mover()) {
        bh_mover_init(bh_risc_id());
        const bh_dram_accessor_t logits = bh_graph_mem(0u, V41_ROUTER_EXPERTS * 4u);
        const bh_dram_accessor_t bias = bh_graph_mem(1u, V41_ROUTER_EXPERTS * 4u);
        const bh_dram_accessor_t dst = bh_graph_mem(2u, V41_ROUTER_PACKET * 4u);
        for (uint32_t row = bh_graph_first(); row < bh_graph_tasks(); row += bh_graph_stride()) {
            if (bh_noc_index() == 0u) {
                bh_cb_reserve_back(0u, 1u);
                const uint32_t addr = bh_cb_write_ptr(0u);
                bh_noc_async_read(bh_dram_noc_addr(&logits, row, 0u), addr, V41_ROUTER_EXPERTS * 4u);
                bh_noc_async_read(bh_dram_noc_addr(&bias, 0u, 0u), addr + V41_ROUTER_WIDTH * 4u,
                                  V41_ROUTER_EXPERTS * 4u);
                bh_noc_read_barrier();
                bh_cb_push_back(0u, 1u);
            } else {
                bh_cb_wait_front(16u, 1u);
                const uint32_t addr = bh_cb_read_ptr(16u);
                BH_L1_PTR tile = bh_l1(addr);
                const uint32_t status_vec = (V41_ROUTER_WIDTH + V41_ROUTER_EXPERTS) / 32u;
                const uint32_t staging = v41_expert_first_word(status_vec + 2u);
                BH_L1_PTR out = tile + staging;
                const uint32_t bad = tile[v41_expert_first_word(status_vec)];
                if (bad) {
                    for (uint32_t i = 0; i < 2u * V41_ROUTER_TOP; ++i) out[i] = 0u;
                } else {
                    uint32_t ids[V41_ROUTER_TOP];
                    for (uint32_t i = 0; i < V41_ROUTER_TOP; ++i) ids[i] = tile[v41_expert_first_word(i)];
                    for (uint32_t i = 1u; i < V41_ROUTER_TOP; ++i) {
                        const uint32_t key = ids[i];
                        int32_t j = (int32_t)i - 1;
                        while (j >= 0 && ids[j] > key) {
                            ids[j + 1] = ids[j];
                            --j;
                        }
                        ids[j + 1] = key;
                    }
                    for (uint32_t i = 0; i < V41_ROUTER_TOP; ++i) {
                        out[i] = ids[i];
                        out[V41_ROUTER_TOP + i] = tile[V41_ROUTER_WIDTH + ids[i]];
                    }
                }
                out[2u * V41_ROUTER_TOP] = bad;
                for (uint32_t i = 2u * V41_ROUTER_TOP + 1u; i < V41_ROUTER_PACKET; ++i) out[i] = 0u;
                bh_settle(addr + (staging + V41_ROUTER_PACKET - 1u) * 4u);
                bh_noc_async_write(addr + staging * 4u, bh_dram_noc_addr(&dst, row, 0u), V41_ROUTER_PACKET * 4u);
                bh_noc_write_barrier();
                bh_cb_pop_front(16u, 1u);
            }
        }
        return;
    }

    bh_compute_init(bh_risc_id());
    const uint32_t tasks = bh_get_arg_u32(0u);
    bh_compute_hw_startup(0u, 0u, 16u);
    bh_copy_init(0u);
    for (uint32_t t = 0; t < tasks; ++t) {
        bh_cb_wait_front(0u, 1u);
        bh_tile_regs_acquire();
        bh_copy_tile(0u, 0u, 0u);
        bh_cb_pop_front(0u, 1u);
        v41_router_sfpu_pass(V41_ROUTER_EXPERTS, V41_ROUTER_TOP);
        bh_tile_regs_commit();
        bh_cb_reserve_back(16u, 1u);
        bh_tile_regs_wait();
        bh_pack_tile(0u, 16u);
        bh_tile_regs_release();
        bh_cb_push_back(16u, 1u);
    }
}

// ---- Entry 2: v41_expert_fetch_main ----

static inline bool v41_aside_possible(const volatile v41_aside_record_t *r, const volatile uint32_t *seg_row,
                                      uint32_t num_segments) {
    const uint32_t bytes = V41_TB_PACKETS * V41_TB_PACKET + V41_TB_LUT;
    if ((r->segment - 1u) >= num_segments || !r->home || ((r->offset | r->home) & 63u) ||
        (r->blocks != 20u && r->blocks != 9u))
        return false;
    const uint32_t length = seg_row[3];
    return length >= bytes && r->offset <= length - bytes;
}

static void v41_aside_put(uint32_t home, uint32_t piece, uint32_t from, uint32_t blocks) {
    uint32_t s = (piece * 8u) / blocks, k = (piece * 8u) % blocks;
    const bh_dram_accessor_t mem = bh_dram_init(home, V41_TB_PAGE);
    for (uint32_t i = 0; i < 8u; ++i) {
        const uint32_t page = k * (V41_TB_PACKETS / blocks) + (s & ~7u) + ((s + 3u * k + 5u) & 7u);
        bh_noc_async_write(from + i * V41_TB_PACKET, bh_dram_noc_addr(&mem, page, 0u), V41_TB_PACKET);
        if (++k == blocks) {
            k = 0u;
            ++s;
        }
    }
}

void v41_expert_fetch_main(void) {
    bh_mover_init(bh_risc_id());
    const uint32_t me = bh_get_arg_u32(0u);
    const uint32_t stop_addr = bh_get_common_arg_u32(0u);
    const uint32_t box_addr = bh_get_common_arg_u32(1u);
    const uint32_t table = bh_get_common_arg_u32(2u);
    const uint32_t segments_addr = bh_get_common_arg_u32(3u);
    const uint32_t first_xy = bh_get_common_arg_u32(4u);
    const uint32_t buffer = bh_get_common_arg_u32(5u);
    const uint32_t num_segments = bh_get_common_arg_u32(6u);
    const uint32_t pieces_per_record = V41_TB_PACKETS / 8u;
    const uint32_t burst = 8u * V41_TB_PACKET + V41_TB_LUT;

    const bh_dram_accessor_t segs = bh_dram_init(segments_addr, 64u);
    for (uint32_t i = 0; i < num_segments; ++i)
        bh_noc_async_read(bh_dram_noc_addr(&segs, i, 0u), table + 64u * i, 64u);
    bh_noc_read_barrier();

    volatile v41_aside_box_t *box = (volatile v41_aside_box_t *)(uintptr_t)box_addr;
    uint32_t said = box->done[me], seen = said;
    (void)&v41_worth_age;

    for (;;) {
        bh_invalidate_l1();
        if (*bh_l1(stop_addr)) break;
        const uint32_t posted = box->posted;
        if (seen != posted) {
            const volatile v41_aside_record_t *r = &box->ring[seen % V41_ASIDE_RECORDS];
            const volatile uint32_t *seg_row = bh_l1(table + 64u * (r->segment - 1u));
            const bool ok = v41_aside_possible(r, seg_row, num_segments);
            if (!ok) {
                box->refused = 1u;
            } else {
                for (uint32_t p = me; p < pieces_per_record; p += V41_ASIDE_CORES) {
                    const uint32_t bytes = 8u * V41_TB_PACKET + ((p + 1u == pieces_per_record) ? V41_TB_LUT : 0u);
                    const uint32_t off = r->offset + p * 8u * V41_TB_PACKET;
                    const uint32_t lo = seg_row[0] + off;
                    const uint32_t hi = seg_row[1] + (lo < seg_row[0] ? 1u : 0u);
                    const uint64_t pcie = ((uint64_t)seg_row[2] << BH_NOC_COORD_SHIFT) |
                                          ((uint64_t)(hi & BH_NOC_MID_MASK) << 32) | lo;
                    const uint32_t slot_buf = buffer + (p % 2u) * burst;
                    bh_noc_async_read(pcie, slot_buf, bytes);
                    bh_noc_read_barrier();
                    v41_aside_put(r->home, p, slot_buf, r->blocks);
                    if (p + 1u == pieces_per_record) {
                        const bh_dram_accessor_t home_mem = bh_dram_init(r->home, V41_TB_PAGE);
                        for (uint32_t b = 0; b < BH_NUM_DRAM_BANKS; ++b)
                            bh_noc_async_write(slot_buf + 8u * V41_TB_PACKET,
                                               bh_dram_noc_addr(&home_mem, V41_TB_PACKETS + b, 0u), V41_TB_LUT);
                    }
                    bh_noc_write_barrier();
                }
            }
            ++seen;
            said = seen;
            box->done[me] = said;
            if (me) {
                const uint32_t at = (uint32_t)(uintptr_t)&box->done[me];
                bh_settle(at);
                bh_noc_async_write(at, bh_noc_addr(first_xy & 0xFFFFu, first_xy >> 16, at), 4u);
                bh_noc_write_barrier();
            }
        }
    }
}

// ---- Entry 3: v41_expert_products_compute_main ----

static void v41_expert_scale_gate_rows(const volatile uint32_t *coeff, uint32_t rows, uint32_t dst_idx) {
    if (!bh_is_math()) return;
    bh_sfp_set(4u, coeff[0]);
    BH_SFPU_EACH({
        bh_sfp_load(0u, dst_idx);
        bh_sfp_mad(0u, 4u, BH_L_ZERO, 0u, 0u);
        bh_sfp_store_next(0u, dst_idx);
    });
    (void)rows;
}

void v41_expert_products_compute_main(void) {
    bh_compute_init(bh_risc_id());
    const uint32_t ptr = bh_launch()->arg_ptr[bh_risc_id()];
    const uint32_t blocks = ptr ? bh_get_arg_u32(0u) : 20u;
    const bool gate = ptr ? (bh_get_arg_u32(1u) != 0u) : true;
    const uint32_t rows = ptr ? bh_get_arg_u32(2u) : 8u;
    const uint32_t projections = gate ? 2u : 1u;
    const uint32_t xt = blocks * 8u;

    bh_compute_hw_startup(1u, 0u, 16u);
    bh_cb_wait_front(9u, 1u);
    const uint32_t hdr = bh_is_unpack() ? *bh_l1(bh_cb_read_ptr(9u) + 13u * 4u) : 1u;
    bh_cb_pop_front(9u, 1u);
    const uint32_t count = hdr & 0xFFFFu;
    if (!count) return;

    bh_cb_wait_front(10u, count);
    const volatile uint32_t *table = bh_is_unpack() ? bh_l1(bh_cb_read_ptr(10u)) : 0;
    if (gate) bh_cb_wait_front(24u, 1u);

    uint32_t fmt_now = 4u;
    bool ready = false;
    for (uint32_t job = 0; job < count; ++job) {
        const uint32_t task = table ? table[80u * job + 16u] : 0u;
        const uint32_t wire = (task >> 8) & 15u;
        const uint32_t fmt = (wire == 1u || wire == 2u) ? 2u : 4u;
        const uint32_t wcb = (wire == 1u) ? 19u : (fmt == 2u ? 6u : 1u);
        const uint32_t wcb_b = fmt == 2u ? 14u : 4u;

        if (!ready || fmt != fmt_now) {
            if (fmt == 2u) bh_two_bit_srca(wcb);
            else bh_reconfig_srca(wcb);
            bh_reconfig_srcb(0u);
            bh_matmul_init(0u, wcb, 1u, 1u, 1u, xt);
            fmt_now = fmt;
            ready = true;
        }

        const uint32_t rng = table ? table[80u * job + 25u] : (1u << 16);
        const uint32_t s_lo = rng & 0xFFFFu, s_hi = rng >> 16;
        if (s_lo >= s_hi) continue;

        bh_cb_wait_front(0u, xt);
        for (uint32_t stripe = s_lo; stripe < s_hi; ++stripe) {
            bh_tile_regs_acquire();
            for (uint32_t op = 0; op < projections; ++op) {
                for (uint32_t b = 0; b < blocks; ++b) {
                    bh_cb_wait_front(wcb, 8u);
                    bh_cb_wait_front(wcb_b, 8u);
                    for (uint32_t k = 0; k < 8u; ++k)
                        bh_matmul_block(0u, wcb, b * 8u + k, k, op, 1u, 1u, xt);
                    bh_cb_pop_front(wcb, 8u);
                    bh_cb_pop_front(wcb_b, 8u);
                }
            }
            if (gate) {
                bh_sfpu_silu_glu_tile(0u, 1u, 0u);
                if (table) v41_expert_scale_gate_rows(table + 80u * (task & 255u) + 5u, rows, 0u);
            }
            bh_tile_regs_commit();
            bh_cb_reserve_back(16u, 1u);
            bh_tile_regs_wait();
            bh_pack_tile(0u, 16u);
            bh_tile_regs_release();
            bh_cb_push_back(16u, 1u);
        }
        bh_cb_pop_front(0u, xt);
    }
    if (gate) bh_cb_pop_front(24u, 1u);
    bh_cb_pop_front(10u, count);
}

// ---- Entry 4: v41_expert_short_pack_main ----

void v41_expert_short_pack_main(void) {
    if (bh_is_mover()) {
        bh_mover_init(bh_risc_id());
        // Mover side of expert products: minimax/job workplan + streaming BFP2/BFP4/TI reads and CB 16 drain.
        const uint32_t side = bh_noc_index();
        const uint32_t worker = bh_get_arg_u32(0u), blocks = bh_get_arg_u32(1u), count = bh_get_arg_u32(2u);
        const bh_dram_accessor_t jobs_mem = bh_dram_init(bh_get_arg_u32(3u), 320u);
        const bh_dram_accessor_t y_mem = bh_dram_init(bh_get_arg_u32(4u), 2048u);
        const uint32_t w_workers = bh_get_arg_u32(5u);

        if (side == 0u) {
            bh_cb_reserve_back(9u, 1u);
            *bh_l1(bh_cb_write_ptr(9u) + 13u * 4u) = count;
            bh_settle(bh_cb_write_ptr(9u) + 13u * 4u);
            bh_cb_push_back(9u, 1u);
        }
        if (!count) return;

        bh_cb_reserve_back(10u, count);
        const uint32_t table_addr = bh_cb_write_ptr(10u);
        for (uint32_t j = 0; j < count; ++j)
            bh_noc_async_read(bh_dram_noc_addr(&jobs_mem, j, 0u), table_addr + j * 320u, 320u);
        bh_noc_read_barrier();

        uint32_t costs[16] = {0}, w_out[16] = {0};
        for (uint32_t j = 0; j < count && j < 16u; ++j) {
            const uint32_t fmt = bh_l1(table_addr + j * 320u)[69];
            costs[j] = fmt == 2u ? 1u : 2u;
        }
        v41_assign_jobs(costs, count < 16u ? count : 16u, w_workers ? w_workers : 110u, 72u, w_out);
        bh_cb_push_back(10u, count);

        for (uint32_t j = 0; j < count; ++j) {
            BH_L1_PTR info = bh_l1(table_addr + j * 320u);
            const uint32_t fmt = info[69], pitch = v41_pitch_of(fmt);
            const bh_dram_accessor_t w = bh_dram_init(info[0], pitch);
            const uint32_t cb = (fmt == 2u) ? (side ? 14u : 6u) : (side ? 4u : 1u);
            for (uint32_t b = 0; b < blocks; ++b) {
                bh_cb_reserve_back(cb, 8u);
                bh_noc_async_read(bh_dram_noc_addr(&w, worker * blocks + b, (pitch / 2u) * side),
                                  bh_cb_write_ptr(cb), pitch / 2u);
                bh_noc_read_barrier();
                bh_cb_push_back(cb, 8u);
            }
            if (side == 1u) {
                bh_cb_wait_front(16u, 1u);
                bh_noc_async_write(bh_cb_read_ptr(16u), bh_dram_noc_addr(&y_mem, j * 72u + worker, 0u), 2048u);
                bh_noc_write_barrier();
                bh_cb_pop_front(16u, 1u);
            }
        }
        return;
    }

    // Compute short-pack mode: configure packer W-stride=2048 and pack 8 x 256B slices from Dst into CB 17.
    bh_compute_init(bh_risc_id());
    const uint32_t pages = bh_get_arg_u32(0u);
    bh_compute_hw_startup(20u, 0u, 17u);
    if (bh_is_pack()) {
        bh_tt(BH_TT_STALLWAIT(BH_STALL_CFG, BH_WAIT_PACK));
        bh_cfg_rmw(BH_CFG_PACK_STRIDE_ZW, 0xFFFF0000u, 2048u << 16);
        bh_tt(BH_TT_NOP);
        bh_tt(BH_TT_NOP);
        bh_pack_init(17u);
    }
    bh_copy_init(20u);
    for (uint32_t p = 0; p < pages; ++p) {
        bh_cb_wait_front(20u, 1u);
        bh_cb_reserve_back(17u, 8u);
        bh_tile_regs_acquire();
        bh_copy_tile(20u, 0u, 0u);
        bh_tile_regs_commit();
        bh_tile_regs_wait();
        for (uint32_t t = 0; t < 8u; ++t) bh_pack_tile(0u, 17u);
        bh_tile_regs_release();
        bh_cb_pop_front(20u, 1u);
        bh_cb_push_back(17u, 8u);
    }
}
