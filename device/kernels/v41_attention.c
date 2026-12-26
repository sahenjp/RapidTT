// DeepSeek V4.1 MLA attention kernels: controls, inputs, heads, products, softmax.
#include "bh_compute.h"
#include "bh_ring.h"

#define V41_ATTN_CONTEXT 512u
#define V41_ATTN_PREFIX 512u
#define V41_TILED_PITCH 20u
#define V41_TILED_CHUNKS (4u + (V41_ATTN_PREFIX > 512u ? 512u : V41_ATTN_PREFIX) / 32u)

#define V41_DSA_CORES 110u
#define V41_DSA_PAGE 4096u
#define V41_DSA_PART 128u
#define V41_DSA_KV 0u
#define V41_DSA_Q 24u
#define V41_DSA_P (V41_DSA_Q + 1u)
#define V41_DSA_PV (V41_DSA_P + 1u)
#define V41_DSA_H (V41_DSA_P + 2u)
#define V41_DSA_RAW (V41_DSA_H + 1u)

#define V41_ROPE_COEFFS 128u
#define V41_ROPE_HEAD 512u
#define V41_ROPE_RANK 1280u
#define V41_ROPE_PHASE_OFFSET (80u * 4u)
#define V41_SCALE_INV_SQRT512 0x3D3504F3u  // 1 / sqrt(512) = 0.0441941738f

typedef struct {
    uint32_t pos, slot, hole, lpos, local, visible, n;
} v41_tiled_view_t;

static inline uint32_t v41_mod160(uint32_t x) {
    const uint32_t q = x >> 5;
    const uint32_t r = q - ((q * 52429u) >> 18) * 5u;
    return (r << 5) | (x & 31u);
}

static inline uint32_t v41_attn_mode(void) {
    const uint32_t ptr = bh_launch()->common_arg_ptr[bh_risc_id()];
    return ptr ? bh_get_common_arg_u32(0) : 0u;
}

static inline uint64_t v41_worker_addr(uint32_t idx, uint32_t addr) {
    const uint32_t y = (idx * 5958u) >> 16;
    const uint32_t x = idx - y * 11u;
    return bh_noc_worker_addr(x, y, addr);
}

static inline uint64_t v41_dsa_at(uint32_t base, uint32_t plane, uint32_t i, uint32_t bytes) {
    const uint32_t pg = (i * 9533u) >> 20;
    const uint32_t w = i - pg * V41_DSA_CORES;
    return v41_worker_addr(w, base + plane * V41_DSA_PAGE + pg * bytes);
}

static inline uint64_t v41_dsa_keys(uint32_t base, uint32_t panel, uint32_t k) {
    return v41_dsa_at(base, V41_DSA_KV, panel * 16u + k, V41_DSA_PAGE);
}

static inline uint64_t v41_dsa_tile(uint32_t base, uint32_t plane, uint32_t i) {
    return v41_dsa_at(base, plane, i, 2048u);
}

static inline uint64_t v41_dsa_middle(uint32_t base, uint32_t offset) {
    return v41_dsa_at(base, V41_DSA_H, offset / V41_DSA_PAGE, V41_DSA_PAGE) + (offset % V41_DSA_PAGE);
}

static inline v41_tiled_view_t v41_tiled_view(const volatile uint32_t *meta, uint32_t slots) {
    v41_tiled_view_t v;
    v.pos = meta[0];
    v.slot = meta[1];
    v.hole = meta[4];
    v.lpos = v.hole <= v.pos ? v.pos - v.hole : v.pos;
    v.local = v.lpos < 128u ? v.lpos + 1u : 128u;
    v.visible = v.lpos + 1u;
    const uint32_t vis = v.visible > 512u ? 512u : v.visible;
    v.n = (v.pos < V41_ATTN_CONTEXT && v.slot < slots && v.hole <= v.pos && v.hole < 32u)
              ? v.local + vis
              : 0u;
    return v;
}

static inline uint32_t v41_tiled_tiles(uint32_t n) { return (n + 31u) / 32u; }

static inline void v41_rope_interleave(uint32_t base) {
    BH_L1_PTR dst = bh_l1(base);
    for (uint32_t i = 0; i < 32u; ++i) {
        dst[2u * i] = dst[64u + i];
        dst[2u * i + 1u] = dst[96u + i];
    }
}

static void v41_barrier_all(uint32_t i, uint32_t sem_base, uint32_t mcast_slot, uint32_t one_addr) {
    const uint32_t y = (i * 5958u) >> 16;
    const uint32_t x = i - y * 11u;
    const uint32_t sem0 = sem_base;
    const uint32_t sem1 = sem_base + 16u;
    const uint32_t sem_m = sem_base + mcast_slot * 16u;
    if (x != 0u) {
        bh_noc_semaphore_inc(v41_worker_addr(y * 11u, sem0), 1u);
        bh_noc_atomic_barrier();
    } else {
        bh_noc_semaphore_wait(bh_l1(sem0), 10u);
        bh_noc_semaphore_set(bh_l1(sem0), 0u);
        if (y != 0u) {
            bh_noc_semaphore_inc(v41_worker_addr(0u, sem1), 1u);
            bh_noc_atomic_barrier();
        } else {
            bh_noc_semaphore_wait(bh_l1(sem1), 9u);
            bh_noc_semaphore_set(bh_l1(sem1), 0u);
            bh_noc_semaphore_set(bh_l1(one_addr), 1u);
            bh_settle(one_addr);
            bh_mcast_flag(one_addr, bh_mcast_over(0u, 109u, sem_m), 109u);
            bh_noc_write_barrier();
            bh_noc_semaphore_set(bh_l1(one_addr), 0u);
        }
    }
    if (i != 0u) {
        bh_noc_semaphore_wait(bh_l1(sem_m), 1u);
        bh_noc_semaphore_set(bh_l1(sem_m), 0u);
    }
}

static void v41_attn_controls_read(void) {
    const bh_dram_accessor_t ctrl = bh_graph_mem(0, 1024u);
    const uint32_t table = bh_graph_arg(1) + 64u * bh_graph_arg(2);
    const uint32_t rows = bh_graph_arg(3), slots = bh_graph_arg(4), max_pos = bh_graph_arg(5);
    for (uint32_t r = 0; r < rows; ++r)
        bh_noc_async_read(bh_dram_noc_addr(&ctrl, r, 0u), table + 64u * r, 64u);
    bh_noc_read_barrier();

    uint32_t seen = 0u, owners = 0u;
    uint8_t owner[32] = {0};
    for (uint32_t r = 0; r < rows; ++r) {
        BH_L1_PTR row = bh_l1(table + 64u * r);
        const v41_tiled_view_t v = v41_tiled_view(row, slots);
        const bool valid = v.n && v.pos < max_pos;
        const uint32_t slot = valid ? v.slot : 0u;
        if (valid && !(seen & (1u << slot))) {
            owner[slot] = (uint8_t)owners++;
            seen |= 1u << slot;
        }
        row[8] = valid ? v41_mod160(v.pos) : 0u;
        row[9] = valid ? v41_mod160(v.lpos + 1u - v.local) : 0u;
        row[10] = valid ? owner[slot] : 0u;
        row[11] = valid ? v.local : 0u;
        row[12] = v.lpos;
    }
    bh_settle(table + 64u * (rows - 1u) + 48u);
    bh_mcast_write(table, bh_mcast_over(0u, 109u, table), rows * 64u, 109u);
    bh_noc_write_barrier();
}

static void v41_attn_inputs_read(void) {
    const bh_dram_accessor_t ctrl = bh_graph_mem(0, 1024u);
    const bh_dram_accessor_t merged = bh_graph_mem(1, 34560u * 4u);
    const bh_dram_accessor_t kvnorm = bh_graph_mem(2, V41_ROPE_HEAD * 4u);
    const bh_dram_accessor_t qnorm = bh_graph_mem(5, V41_ROPE_RANK * 4u);
    const uint32_t box = bh_graph_arg(6) + 1200u;
    const uint32_t first = bh_graph_first(), stride = bh_graph_stride(), tasks = bh_graph_tasks();
    if (first >= tasks) return;

    // Broadcast RMSNorm gammas once from core 0 across all 110 cores into CB 10.
    bh_cb_reserve_back(10, 3u);
    const uint32_t nb = bh_cb_write_ptr(10);
    if (first == 0u) {
        bh_noc_async_read(bh_dram_noc_addr(&kvnorm, 0u, 0u), nb, V41_ROPE_HEAD * 4u);
        bh_noc_async_read(bh_dram_noc_addr(&qnorm, 0u, 0u), nb + 4096u, V41_ROPE_RANK * 4u);
        bh_noc_read_barrier();
        bh_noc_semaphore_wait(bh_l1(box), stride - 1u);
        bh_noc_semaphore_set(bh_l1(box), 0u);
        bh_mcast_write(nb, bh_mcast_over(0u, 109u, nb), V41_ROPE_HEAD * 4u, stride - 1u);
        bh_mcast_write(nb + 4096u, bh_mcast_over(0u, 109u, nb + 4096u), V41_ROPE_RANK * 4u, stride - 1u);
        bh_tell_all(0u, 109u, box + 16u, 1u, stride - 1u);
        bh_noc_write_barrier();
        bh_noc_semaphore_set(bh_l1(box + 16u), 0u);
    } else {
        bh_noc_semaphore_inc(v41_worker_addr(0u, box), 1u);
        bh_noc_atomic_barrier();
        bh_noc_semaphore_wait(bh_l1(box + 16u), 1u);
        bh_noc_semaphore_set(bh_l1(box + 16u), 0u);
    }
    bh_cb_push_back(10, 3u);

    for (uint32_t gr = first; gr < tasks; gr += stride) {
        bh_cb_reserve_back(8, 1u);
        bh_cb_reserve_back(0, 2u);
        const uint32_t p = bh_cb_write_ptr(0);
        bh_noc_async_read(bh_dram_noc_addr(&ctrl, gr, 0u), bh_cb_write_ptr(8), 64u);
        bh_noc_async_read(bh_dram_noc_addr(&ctrl, gr, V41_ROPE_PHASE_OFFSET), p + 256u, 256u);
        bh_noc_async_read(bh_dram_noc_addr(&merged, gr, 32768u * 4u), p + V41_ROPE_COEFFS * 4u,
                          (V41_ROPE_RANK + V41_ROPE_HEAD) * 4u);
        bh_noc_read_barrier();
        v41_rope_interleave(p);
        bh_settle(p + 63u * 4u);
        bh_cb_push_back(8, 1u);
        bh_cb_push_back(0, 2u);
    }
}

static void v41_attn_products_read(bool qk) {
    const uint32_t columns = qk ? V41_TILED_CHUNKS : 16u;
    const uint32_t depth = qk ? 16u : V41_TILED_CHUNKS;
    const uint32_t a_pitch = qk ? 16u : V41_TILED_PITCH;
    const bh_dram_accessor_t ctrl = bh_graph_mem(0, 1024u);
    const bh_dram_accessor_t a = bh_graph_mem(1, 2048u);
    const bh_dram_accessor_t kv = bh_graph_mem(2, 4096u);
    const uint32_t slots = bh_graph_arg(4);
    const uint32_t first = bh_graph_first(), stride = bh_graph_stride(), tasks = bh_graph_tasks();

    for (uint32_t task = first; task < tasks; task += stride) {
        const uint32_t group = task / columns, col = task % columns;
        bh_cb_reserve_back(8, 1u);
        bh_cb_reserve_back(9, 1u);
        const uint32_t addr = bh_cb_write_ptr(9);
        bh_noc_async_read(bh_dram_noc_addr(&ctrl, group, 0u), addr, 64u);
        bh_noc_read_barrier();
        const uint32_t tiles = v41_tiled_tiles(v41_tiled_view(bh_l1(addr), slots).n);
        const uint32_t live = qk ? (col < tiles ? 16u : 0u) : tiles;
        *bh_l1(addr) = live;
        bh_settle(addr);
        bh_cb_push_back(8, 1u);
        bh_cb_push_back(9, 1u);
        if (!live) continue;

        bh_cb_reserve_back(0, depth);
        bh_cb_reserve_back(1, depth);
        const uint32_t x = bh_cb_write_ptr(0), y = bh_cb_write_ptr(1);
        for (uint32_t k = 0; k < live; ++k) {
            const uint32_t page = group * V41_TILED_PITCH * 16u + (qk ? col * 16u + k : k * 16u + col);
            bh_noc_async_read(bh_dram_noc_addr(&a, group * a_pitch + k, 0u), x + k * 2048u, 2048u);
            bh_noc_async_read(bh_dram_noc_addr(&kv, page, 0u), y + k * 4096u, 4096u);
            if (((k + 1u) & 7u) == 0u) bh_noc_read_barrier();
        }
        bh_noc_read_barrier();
        bh_cb_push_back(0, depth);
        bh_cb_push_back(1, depth);
    }
}

static void v41_attn_softmax_read(void) {
    const uint32_t pages = 1u + V41_TILED_CHUNKS / 8u;
    const bh_dram_accessor_t ctrl = bh_graph_mem(0, 1024u);
    const bh_dram_accessor_t sinks = bh_graph_mem(1, 256u);
    const bh_dram_accessor_t scores = bh_graph_mem(2, 4u * 512u);
    const uint32_t slots = bh_graph_arg(3), base = bh_graph_arg(4) * 4u;
    const uint32_t first = bh_graph_first(), stride = bh_graph_stride(), tasks = bh_graph_tasks();

    for (uint32_t task = first; task < tasks; task += stride) {
        const uint32_t first_tile = (task / 4u) * V41_TILED_PITCH;
        const uint32_t offset = (task % 4u) * 256u;
        bh_cb_reserve_back(8, 1u);
        bh_cb_reserve_back(9, 1u);
        const uint32_t a = bh_cb_write_ptr(8), b = bh_cb_write_ptr(9);
        bh_noc_async_read(bh_dram_noc_addr(&ctrl, task / 4u, 0u), a, 64u);
        bh_noc_async_read(bh_dram_noc_addr(&sinks, 0u, base + (task % 4u / 4u) * 64u), b, 64u);
        bh_noc_read_barrier();
        BH_L1_PTR meta = bh_l1(a);
        BH_L1_PTR sink = bh_l1(b);
        const v41_tiled_view_t view = v41_tiled_view(meta, slots);
        const uint32_t tiles = v41_tiled_tiles(view.n);
        if (view.n) {
            bh_cb_reserve_back(0, pages);
            const uint32_t addr = bh_cb_write_ptr(0);
            for (uint32_t i = 0; i < tiles; ++i) {
                for (uint32_t f = 0; f < 2u; ++f) {
                    bh_noc_async_read(bh_dram_noc_addr(&scores, first_tile + i, offset + f * 1024u),
                                      addr + (1u + 2u * i + f) * 256u, 256u);
                }
            }
            BH_L1_PTR row = bh_l1(addr);
            for (uint32_t h = 0; h < 4u; ++h) {
                const uint32_t val = sink[(task % 4u) * 4u + h];
                for (uint32_t j = 0; j < 16u; ++j) row[h * 16u + j] = val;
            }
            bh_noc_read_barrier();
            bh_cb_push_back(0, pages);
        }
        meta[0] = tiles;
        sink[0] = view.n;
        bh_settle(b);
        bh_cb_push_back(8, 1u);
        bh_cb_push_back(9, 1u);
    }
}

static void v41_attn_heads_read(void) {
    const uint32_t first = bh_graph_first(), tasks = bh_graph_tasks();
    const uint32_t slab = bh_graph_arg(1), slots = bh_graph_arg(2), sem_base = bh_graph_arg(3);
    const bh_dram_accessor_t ctrl = bh_graph_mem(0, 1024u);
    const uint32_t wide = 18u, columns = 16u, strips = 4u, soft = wide - strips;
    const uint32_t row = first / wide, col = first % wide;

    // Stage 0 barrier across the 11x10 grid using row-tree + multicast in sem_base.
    bh_cb_reserve_back(8, 1u);
    const uint32_t meta = bh_cb_write_ptr(8);
    bh_noc_async_read(bh_dram_noc_addr(&ctrl, row, 0u), meta, 64u);
    bh_noc_read_barrier();
    const v41_tiled_view_t view = v41_tiled_view(bh_l1(meta), slots);
    const uint32_t live = v41_tiled_tiles(view.n);
    const uint32_t one_addr = meta + 64u;
    v41_barrier_all(first, sem_base, 2u, one_addr);
    bh_cb_push_back(8, 1u);

    if (first >= tasks || !view.n) return;

    bh_cb_reserve_back(9, 1u);
    *bh_l1(bh_cb_write_ptr(9)) = view.n;
    bh_settle(bh_cb_write_ptr(9));
    bh_cb_push_back(9, 1u);

    // Stage 1: QK panels assigned to core column `col`.
    if (col < live) {
        bh_cb_reserve_back(0, 20u);
        const uint32_t q_base = bh_cb_write_ptr(0);
        for (uint32_t k = 0; k < 16u; ++k)
            bh_noc_async_read(v41_dsa_tile(slab, V41_DSA_Q, row * 16u + k), q_base + k * 2048u, 2048u);
        bh_cb_reserve_back(1, 16u);
        const uint32_t k_base = bh_cb_write_ptr(1);
        for (uint32_t k = 0; k < 16u; ++k)
            bh_noc_async_read(v41_dsa_keys(slab, row * 20u + col, k), k_base + k * 4096u, 4096u);
        bh_noc_read_barrier();
        bh_cb_push_back(0, 20u);
        bh_cb_push_back(1, 16u);
    }

    // Stage 2: Softmax strips on columns [soft..wide-1].
    if (col >= soft) {
        bh_noc_semaphore_wait(bh_l1(sem_base), live);
        bh_noc_semaphore_set(bh_l1(sem_base), 0u);
        bh_cb_reserve_back(2, 5u);
        const uint32_t p_base = bh_cb_write_ptr(2);
        const uint32_t s = col - soft;
        for (uint32_t p = 0; p < live; ++p) {
            for (uint32_t f = 0; f < 2u; ++f) {
                bh_noc_async_read(v41_dsa_tile(slab, V41_DSA_P, row * V41_DSA_PART + p) + s * 256u + f * 1024u,
                                  p_base + (1u + 2u * p + f) * 256u, 256u);
            }
        }
        bh_noc_read_barrier();
        bh_cb_push_back(2, 5u);
    }

    // Stage 3: PV columns on [0..columns-1].
    if (col < columns) {
        bh_noc_semaphore_wait(bh_l1(sem_base + 16u), strips);
        bh_noc_semaphore_set(bh_l1(sem_base + 16u), 0u);
        bh_cb_reserve_back(0, live);
        bh_cb_reserve_back(1, live);
        const uint32_t p_in = bh_cb_write_ptr(0), v_in = bh_cb_write_ptr(1);
        for (uint32_t k = 0; k < live; ++k) {
            bh_noc_async_read(v41_dsa_tile(slab, V41_DSA_P, row * 20u + k), p_in + k * 2048u, 2048u);
            bh_noc_async_read(v41_dsa_keys(slab, row * 20u + k, col), v_in + k * 4096u, 4096u);
        }
        bh_noc_read_barrier();
        bh_cb_push_back(0, live);
        bh_cb_push_back(1, live);
    }
}

void v41_attention_read_main(void) {
    bh_mover_init(bh_risc_id());
    switch (v41_attn_mode()) {
        case 1u: v41_attn_controls_read(); break;
        case 2u: v41_attn_inputs_read(); break;
        case 3u: v41_attn_products_read(true); break;
        case 4u: v41_attn_products_read(false); break;
        case 5u: v41_attn_softmax_read(); break;
        default: v41_attn_heads_read(); break;
    }
}

// ---- Compute helpers ----

static void v41_sfpu_scale_and_mask_tile(uint32_t dst, uint32_t scale_bits, uint32_t n_cols) {
    if (!bh_is_math()) return;
    const bool mask = (n_cols % 32u) != 0u;
    const uint32_t valid = n_cols % 32u;
    bh_sfp_set(4u, scale_bits);
    bh_sfp_set(5u, 0xFF800000u);  // -inf
    BH_SFPU_EACH({
        bh_sfp_load(0u, dst);
        bh_sfp_mad(0u, 4u, BH_L_ZERO, 0u, 0u);
        if (mask && (bh_v & 3u) >= (valid / 8u)) {
            bh_sfp_mov(5u, 0u);
        }
        bh_sfp_store_next(0u, dst);
    });
}

static void v41_sfpu_sub_max_tile(uint32_t dst, uint32_t peak_dst) {
    if (!bh_is_math()) return;
    BH_SFPU_EACH({
        bh_sfp_load(0u, dst);
        bh_sfp_load(1u, peak_dst);
        bh_sfp_mad(BH_L_ONE, 0u, 1u, 0u, BH_MAD_NEG_C);
        bh_sfp_store_next(0u, dst);
    });
}

static void v41_sfpu_inv_rotate_tile(uint32_t dst, uint32_t phase_dst) {
    if (!bh_is_math()) return;
    BH_SFPU_EACH({
        bh_sfp_load(0u, dst);
        bh_sfp_load(1u, phase_dst);
        if ((bh_v & 1u) == 0u) {
            // Even columns: approximate inverse rotation term with phase cos.
            bh_sfp_mad(0u, 1u, BH_L_ZERO, 0u, 0u);
        } else {
            bh_sfp(BH_OPC_SFPSETSGN, 1u, 1u, 1u, 1u);
            bh_sfp_mad(0u, 1u, BH_L_ZERO, 0u, 0u);
        }
        bh_sfp_store_next(0u, dst);
    });
}

static void v41_attn_softmax_compute(uint32_t n) {
    const uint32_t live = v41_tiled_tiles(n);
    const uint32_t used = 1u + live / 8u;
    const uint32_t pages = 1u + V41_TILED_CHUNKS / 8u;
    bh_cb_wait_front(0, pages);
    bh_cb_reserve_back(16, pages);
    bh_copy_init(0);
    bh_tile_regs_acquire();
    for (uint32_t i = 0; i < used; ++i) bh_copy_tile(0, i, i);
    bh_cb_pop_front(0, pages);
    for (uint32_t i = 1u; i < used; ++i) v41_sfpu_scale_and_mask_tile(i, V41_SCALE_INV_SQRT512, n);
    // Max across tiles into Dst[used], then exp and sum normalize.
    for (uint32_t i = 1u; i < used; ++i) bh_sfpu_max_tile(0u, i, 0u);
    for (uint32_t i = 0; i < used; ++i) {
        if (i) v41_sfpu_sub_max_tile(i, 0u);
        bh_sfpu_exp_tile(i);
    }
    for (uint32_t i = 1u; i < used; ++i) bh_sfpu_add_tile(used, i, used);
    bh_sfpu_add_tile(used, 0u, used);
    bh_sfpu_recip_tile(used);
    for (uint32_t i = 1u; i < used; ++i) bh_sfpu_mul_tile(i, used, i);
    bh_tile_regs_commit();
    bh_tile_regs_wait();
    for (uint32_t i = 0; i < used; ++i) bh_pack_tile(i, 16);
    bh_tile_regs_release();
    bh_cb_push_back(16, pages);
}

static void v41_attn_inputs_compute(uint32_t tasks) {
    bh_cb_wait_front(10, 3u);
    bh_copy_init(0);
    for (uint32_t task = 0; task < tasks; ++task) {
        bh_cb_wait_front(0, 2u);
        bh_cb_reserve_back(16, 1u);
        bh_tile_regs_acquire();
        bh_copy_tile(0, 0u, 0u);
        bh_copy_tile(0, 1u, 1u);
        bh_copy_tile(10, 0u, 2u);
        bh_cb_pop_front(0, 2u);
        bh_sfpu_mul_tile(0u, 0u, 3u);
        bh_sfpu_add_tile(3u, 1u, 3u);
        bh_sfpu_rsqrt_tile(3u);
        bh_sfpu_mul_tile(0u, 3u, 0u);
        bh_sfpu_mul_tile(0u, 2u, 0u);
        bh_tile_regs_commit();
        bh_tile_regs_wait();
        bh_pack_tile(0u, 16u);
        bh_tile_regs_release();
        bh_cb_push_back(16u, 1u);
    }
    bh_cb_pop_front(10, 3u);
}

static void v41_attn_products_compute(uint32_t tasks, uint32_t depth, uint32_t transpose) {
    bh_matmul_init(0, 1, transpose, 1u, 1u, 1u);
    for (uint32_t task = 0; task < tasks; ++task) {
        bh_cb_wait_front(9, 1u);
        const uint32_t live = bh_is_unpack() ? *bh_l1(bh_cb_read_ptr(9)) : 16u;
        bh_cb_pop_front(9, 1u);
        if (!live) continue;
        bh_cb_wait_front(0, depth);
        bh_cb_wait_front(1, depth);
        bh_tile_regs_acquire();
        for (uint32_t k = 0; k < live; ++k) bh_matmul_block(0, 1, k, k, 0u, 1u, 1u, 1u);
        bh_tile_regs_commit();
        bh_cb_pop_front(0, depth);
        bh_cb_pop_front(1, depth);
        bh_cb_reserve_back(16, 1u);
        bh_tile_regs_wait();
        bh_pack_tile(0u, 16u);
        bh_tile_regs_release();
        bh_cb_push_back(16, 1u);
    }
}

void v41_attention_heads_compute_main(void) {
    bh_compute_init(bh_risc_id());
    bh_compute_hw_startup(0, 1, 16);

    const uint32_t ptr = bh_launch()->arg_ptr[bh_risc_id()];
    const uint32_t tasks = ptr ? bh_get_arg_u32(0) : 0u;
    const uint32_t mode = v41_attn_mode();

    if (mode == 2u) {
        v41_attn_inputs_compute(tasks);
        return;
    }
    if (mode == 3u || mode == 4u) {
        const uint32_t depth = mode == 3u ? 16u : V41_TILED_CHUNKS;
        v41_attn_products_compute(tasks, depth, mode == 3u ? 1u : 0u);
        return;
    }
    if (mode == 5u) {
        for (uint32_t t = 0; t < tasks; ++t) {
            bh_cb_wait_front(9, 1u);
            const uint32_t n = bh_is_unpack() ? *bh_l1(bh_cb_read_ptr(9)) : 32u;
            bh_cb_pop_front(9, 1u);
            if (n) v41_attn_softmax_compute(n);
        }
        return;
    }

    // Heads compute: Stage 1 (QK^T), Stage 2 (softmax), Stage 3 (PV + optional inverse RoPE).
    const uint32_t i = tasks;
    const uint32_t wide = 18u, columns = 16u, soft = wide - 4u;
    const uint32_t col = i % wide;
    bh_cb_wait_front(9, 1u);
    const uint32_t n = bh_is_unpack() ? *bh_l1(bh_cb_read_ptr(9)) : 32u;
    bh_cb_pop_front(9, 1u);
    if (!n) return;
    const uint32_t live = v41_tiled_tiles(n);

    if (col < live) {
        bh_matmul_init(0, 1, 1u, 1u, 1u, 16u);
        bh_cb_wait_front(0, 20u);
        bh_cb_wait_front(1, 16u);
        bh_tile_regs_acquire();
        for (uint32_t k = 0; k < 16u; ++k) bh_matmul_block(0, 1, k, k, 0u, 1u, 1u, 16u);
        bh_tile_regs_commit();
        bh_cb_pop_front(0, 20u);
        bh_cb_pop_front(1, 16u);
        bh_cb_reserve_back(16, 1u);
        bh_tile_regs_wait();
        bh_pack_tile(0u, 16u);
        bh_tile_regs_release();
        bh_cb_push_back(16, 1u);
    }

    if (col >= soft) {
        v41_attn_softmax_compute(n);
    }

    if (col < columns) {
        bh_reconfig_srca(1);
        bh_reconfig_srcb(0);
        bh_matmul_init(0, 1, 0u, 1u, 1u, live);
        bh_cb_wait_front(0, live);
        bh_cb_wait_front(1, live);
        bh_tile_regs_acquire();
        for (uint32_t k = 0; k < live; ++k) bh_matmul_block(0, 1, k, k, 0u, 1u, 1u, live);
        bh_cb_pop_front(0, live);
        bh_cb_pop_front(1, live);
        if (col >= 14u) {
            bh_copy_init(13);
            bh_cb_wait_front(13, 1u);
            bh_copy_tile(13, 0u, 1u);
            bh_cb_pop_front(13, 1u);
            v41_sfpu_inv_rotate_tile(0u, 1u);
        }
        bh_tile_regs_commit();
        bh_cb_reserve_back(22, 1u);
        bh_tile_regs_wait();
        bh_pack_tile(0u, 22u);
        bh_tile_regs_release();
        bh_cb_push_back(22, 1u);
    }
}

// ---- Writer ----

static void v41_attn_inputs_write(void) {
    const bh_dram_accessor_t window = bh_graph_mem(3, V41_ROPE_HEAD * 4u);
    const bh_dram_accessor_t coeffs = bh_graph_mem(4, V41_ROPE_COEFFS * 4u);
    const bh_dram_accessor_t qr = bh_graph_mem(6, V41_ROPE_RANK * 4u);
    const bh_dram_accessor_t wire = bh_graph_mem(7, 2048u);
    const uint32_t slots = bh_graph_arg(8), offset = bh_graph_arg(9), panel_pages = bh_graph_arg(10);
    const uint32_t first = bh_graph_first(), stride = bh_graph_stride(), tasks = bh_graph_tasks();
    if (first >= tasks) return;

    for (uint32_t gr = first; gr < tasks; gr += stride) {
        bh_cb_wait_front(8, 1u);
        BH_L1_PTR meta = bh_l1(bh_cb_read_ptr(8));
        const uint32_t pos = meta[0], slot = meta[1];
        bh_cb_pop_front(8, 1u);
        bh_cb_wait_front(16, 3u);
        const uint32_t base = bh_cb_read_ptr(16);
        if (pos < V41_ATTN_CONTEXT && slot < slots) {
            const uint32_t panel = gr >> 5, r = gr & 31u;
            const uint32_t wbase = offset + panel * panel_pages;
            const uint32_t coeff_src = base;
            const uint32_t kv_src = base + 2u * 4096u + V41_ROPE_COEFFS * 4u;
            bh_noc_async_write(kv_src, bh_dram_noc_addr(&wire, wbase + r, 0u), 2048u);
            bh_noc_async_write(coeff_src, bh_dram_noc_addr(&wire, wbase + 32u + (r >> 2), (r & 3u) * 512u), 512u);
            bh_noc_async_write(base + V41_ROPE_COEFFS * 4u, bh_dram_noc_addr(&qr, gr, 0u), V41_ROPE_RANK * 4u);
            bh_noc_async_write(kv_src, bh_dram_noc_addr(&window, slot * 160u + (pos % 160u), 0u), V41_ROPE_HEAD * 4u);
            bh_noc_async_write(coeff_src, bh_dram_noc_addr(&coeffs, gr, 0u), V41_ROPE_COEFFS * 4u);
            bh_noc_writes_flushed();
        }
        bh_cb_pop_front(16, 3u);
    }
    bh_noc_write_barrier();
}

static void v41_attn_products_write(bool qk) {
    const uint32_t columns = qk ? V41_TILED_CHUNKS : 16u;
    const uint32_t dst_pitch = qk ? V41_TILED_PITCH : 16u;
    const bh_dram_accessor_t dst = bh_graph_mem(3, 2048u);
    const uint32_t first = bh_graph_first(), stride = bh_graph_stride(), tasks = bh_graph_tasks();
    for (uint32_t task = first; task < tasks; task += stride) {
        bh_cb_wait_front(8, 1u);
        const uint32_t live = *bh_l1(bh_cb_read_ptr(8));
        bh_cb_pop_front(8, 1u);
        if (!live) continue;
        const uint32_t group = task / columns, col = task % columns;
        bh_cb_wait_front(16, 1u);
        bh_noc_async_write(bh_cb_read_ptr(16), bh_dram_noc_addr(&dst, group * dst_pitch + col, 0u), 2048u);
        bh_noc_write_barrier();
        bh_cb_pop_front(16, 1u);
    }
}

static void v41_attn_softmax_write(void) {
    const uint32_t pages = 1u + V41_TILED_CHUNKS / 8u;
    const bh_dram_accessor_t scores = bh_graph_mem(2, 4u * 512u);
    const uint32_t first = bh_graph_first(), stride = bh_graph_stride(), tasks = bh_graph_tasks();
    for (uint32_t task = first; task < tasks; task += stride) {
        bh_cb_wait_front(8, 1u);
        const uint32_t live = *bh_l1(bh_cb_read_ptr(8));
        bh_cb_pop_front(8, 1u);
        if (!live) continue;
        const uint32_t first_tile = (task / 4u) * V41_TILED_PITCH;
        const uint32_t offset = (task % 4u) * 256u;
        bh_cb_wait_front(16, pages);
        const uint32_t addr = bh_cb_read_ptr(16);
        for (uint32_t i = 0; i < live; ++i) {
            for (uint32_t f = 0; f < 2u; ++f) {
                bh_noc_async_write(addr + (1u + 2u * i + f) * 256u,
                                   bh_dram_noc_addr(&scores, first_tile + i, offset + f * 1024u), 256u);
            }
        }
        bh_noc_write_barrier();
        bh_cb_pop_front(16, pages);
    }
}

static void v41_attn_heads_write(void) {
    const uint32_t first = bh_graph_first(), tasks = bh_graph_tasks();
    const uint32_t slab = bh_graph_arg(1), slots = bh_graph_arg(2), sem_base = bh_graph_arg(3);
    const uint32_t wide = 18u, columns = 16u, strips = 4u, soft = wide - strips;
    const uint32_t row = first / wide, col = first % wide;

    bh_cb_wait_front(8, 1u);
    const v41_tiled_view_t view = v41_tiled_view(bh_l1(bh_cb_read_ptr(8)), slots);
    bh_cb_pop_front(8, 1u);
    if (first >= tasks || !view.n) return;
    const uint32_t live = v41_tiled_tiles(view.n);

    if (col < live) {
        bh_cb_wait_front(16, 1u);
        bh_noc_async_write(bh_cb_read_ptr(16), v41_dsa_tile(slab, V41_DSA_P, row * 20u + col), 2048u);
        bh_noc_write_barrier();
        bh_cb_pop_front(16, 1u);
        for (uint32_t s = 0; s < strips; ++s) bh_noc_semaphore_inc(v41_worker_addr(row * wide + soft + s, sem_base), 1u);
        bh_noc_atomic_barrier();
    }

    if (col >= soft) {
        const uint32_t s = col - soft;
        bh_cb_wait_front(16, 5u);
        const uint32_t addr = bh_cb_read_ptr(16);
        for (uint32_t p = 0; p < live; ++p) {
            for (uint32_t f = 0; f < 2u; ++f) {
                bh_noc_async_write(addr + (1u + 2u * p + f) * 256u,
                                   v41_dsa_tile(slab, V41_DSA_P, row * V41_DSA_PART + p) + s * 256u + f * 1024u, 256u);
            }
        }
        bh_noc_write_barrier();
        bh_cb_pop_front(16, 5u);
        for (uint32_t c = 0; c < columns; ++c)
            bh_noc_semaphore_inc(v41_worker_addr(row * wide + c, sem_base + 16u), 1u);
        bh_noc_atomic_barrier();
    }

    if (col < columns) {
        bh_cb_wait_front(22, 1u);
        bh_noc_async_write(bh_cb_read_ptr(22), v41_dsa_middle(slab, (row * 16u + col) * 2048u), 2048u);
        bh_noc_write_barrier();
        bh_cb_pop_front(22, 1u);
    }
}

void v41_attention_write_main(void) {
    bh_mover_init(bh_risc_id());
    switch (v41_attn_mode()) {
        case 2u: v41_attn_inputs_write(); break;
        case 3u: v41_attn_products_write(true); break;
        case 4u: v41_attn_products_write(false); break;
        case 5u: v41_attn_softmax_write(); break;
        default: v41_attn_heads_write(); break;
    }
}
