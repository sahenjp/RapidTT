// DeepSeek V4.1 weight streaming, L1 weight prefetch, Engram cache/gates, and paged KV delta writes.
#include "bh_compute.h"
#include "bh_ring.h"

#define V41_ENGRAM_WIDTH 5120u
#define V41_ENGRAM_TILE 1024u
#define V41_ENGRAM_STRIPES (V41_ENGRAM_WIDTH / V41_ENGRAM_TILE)
#define V41_ENGRAM_STREAMS 4u
#define V41_ENGRAM_HEADS 24u
#define V41_ENGRAM_BYTES 512u

#define V41_STASH_LINE 64u
#define V41_KV_PAGE_KEYS 2048u
#define V41_KV_PAGE_SHIFT 11u
#define V41_KV_PAGE_MASK (V41_KV_PAGE_KEYS - 1u)
#define V41_KV_PANEL_SHIFT (V41_KV_PAGE_SHIFT - 5u)
#define V41_KV_PANEL_MASK ((1u << V41_KV_PANEL_SHIFT) - 1u)
#define V41_KV_INVALID 0xFFFFFFFFu

// ---- Shared helpers ----

static inline uint64_t v41_grid_addr(uint32_t w, uint32_t addr) {
    return bh_noc_worker_addr(w % BH_WIDE, w / BH_WIDE, addr);
}

static uint32_t v41_pt_page(const volatile uint32_t *pt, uint32_t logical_key, uint32_t phys_pages) {
    const uint32_t lp = logical_key >> V41_KV_PAGE_SHIFT;
    if (!pt || lp >= 256u) return V41_KV_INVALID;
    const uint32_t pg = pt[lp];
    return pg < phys_pages ? pg : V41_KV_INVALID;
}

static inline uint32_t v41_pt_panel(uint32_t phys_page, uint32_t logical_panel) {
    return (phys_page << V41_KV_PANEL_SHIFT) | (logical_panel & V41_KV_PANEL_MASK);
}

// ---- Entry 1: v41_weight_stream_main ----

typedef struct {
    bh_dram_accessor_t w, up;
    bool gate;
    uint32_t pages, pitch, half, side;
    uint32_t bursts, halves, stride, depth, slots, cb;
    uint32_t total, first_stripe, base;
    uint32_t issued, pushed, in_stripe, slot, id_issue, id_push, there;
} v41_proj_stream_t;

static void v41_proj_issue(v41_proj_stream_t *s) {
    const uint32_t burst_tiles = s->pages * 8u;
    const uint32_t burst_bytes = s->pages * s->pitch;
    bh_cb_reserve_back(s->cb, (s->issued - s->pushed + 1u) * burst_tiles);
    if (s->issued == 0u) s->base = bh_cb_write_ptr(s->cb);
    const uint32_t dst = s->base + s->slot * burst_bytes;
    if (s->issued >= s->there) {
        bh_noc_read_set_trid(s->id_issue);
        const bool second = s->gate && s->in_stripe >= s->halves;
        const bh_dram_accessor_t *acc = second ? &s->up : &s->w;
        const uint32_t page = s->first_stripe * s->stride + (second ? s->in_stripe - s->halves : s->in_stripe) * s->pages;
        for (uint32_t j = 0; j < s->pages; ++j)
            bh_noc_async_read(bh_dram_noc_addr(acc, page + j, s->half * s->side), dst + j * s->pitch + s->half * s->side,
                              s->half);
    }
    ++s->issued;
    if (++s->in_stripe == s->bursts) {
        s->in_stripe = 0u;
        s->first_stripe += bh_graph_stride();
    }
    if (++s->slot == s->slots) s->slot = 0u;
    if (++s->id_issue > s->depth) s->id_issue = 1u;
}

static void v41_proj_step(v41_proj_stream_t *s) {
    const uint32_t burst_tiles = s->pages * 8u;
    bh_noc_read_barrier_trid(s->id_push);
    bh_cb_push_back(s->cb, burst_tiles);
    ++s->pushed;
    if (++s->id_push > s->depth) s->id_push = 1u;
    if (s->issued < s->total) v41_proj_issue(s);
}

static void v41_weight_stream_io(void) {
    const uint32_t side = bh_noc_index();
    const uint32_t blocks = bh_get_arg_u32(0), mode = bh_get_arg_u32(1);
    const uint32_t pitch = bh_get_arg_u32(2), stripes = bh_get_arg_u32(3);
    const uint32_t first_stripe = bh_get_arg_u32(4), count = bh_get_arg_u32(5);
    const bh_dram_accessor_t x = bh_dram_init(bh_get_arg_u32(6), 2048u);
    const bh_dram_accessor_t y = bh_dram_init(bh_get_arg_u32(7), 2048u);
    const bh_dram_accessor_t jobs = bh_dram_init(bh_get_arg_u32(8), 256u);
    const bool gate = mode == 1u;
    const uint32_t pages_per_burst = blocks >= 4u ? 4u : blocks;
    const uint32_t meta = bh_cb_write_ptr(7u + side);
    const uint32_t xt = blocks * 8u;

    for (uint32_t job = 0; job < count; ++job) {
        bh_noc_async_read(bh_dram_noc_addr(&jobs, job, 0u), meta, 256u);
        bh_noc_read_barrier();
        BH_L1_PTR info = bh_l1(meta);

        if (side == 1u && gate) {
            bh_cb_reserve_back(10, 1u);
            bh_noc_async_read(bh_dram_noc_addr(&jobs, job, 0u), bh_cb_write_ptr(10), 256u);
            bh_noc_read_barrier();
            bh_cb_push_back(10, 1u);
        }

        if (side == 0u) {
            bh_cb_reserve_back(0, xt);
            const uint32_t dst = bh_cb_write_ptr(0);
            for (uint32_t k = 0; k < xt; ++k)
                bh_noc_async_read(bh_dram_noc_addr(&x, k, 0u), dst + k * 2048u, 2048u);
            bh_noc_read_barrier();
            bh_cb_push_back(0, xt);
        }

        v41_proj_stream_t ps = {
            .w = bh_dram_init(info[0], pitch),
            .up = bh_dram_init(info[1], pitch),
            .gate = gate,
            .pages = pages_per_burst,
            .pitch = pitch,
            .half = pitch / 2u,
            .side = side,
            .bursts = (blocks / pages_per_burst) * (gate ? 2u : 1u),
            .halves = blocks / pages_per_burst,
            .stride = blocks | 1u,
            .depth = 2u,
            .slots = 4u,
            .cb = side ? 4u : 1u,
            .total = stripes * (blocks / pages_per_burst) * (gate ? 2u : 1u),
            .first_stripe = first_stripe,
            .base = 0u,
            .issued = 0u,
            .pushed = 0u,
            .in_stripe = 0u,
            .slot = 0u,
            .id_issue = 1u,
            .id_push = 1u,
            .there = 0u,
        };
        while (ps.issued < ps.total && ps.issued < ps.depth) v41_proj_issue(&ps);
        for (uint32_t s = 0; s < stripes; ++s) {
            for (uint32_t b = 0; b < ps.bursts; ++b) v41_proj_step(&ps);
            if (side == 1u) {
                bh_cb_wait_front(16, 1u);
                bh_noc_async_write(bh_cb_read_ptr(16), bh_dram_noc_addr(&y, first_stripe + s, 0u), 2048u);
                bh_noc_write_barrier();
                bh_cb_pop_front(16, 1u);
            }
        }
        bh_noc_read_set_trid(0u);
        if (side == 0u) {
            bh_cb_wait_front(0, xt);
            bh_cb_pop_front(0, xt);
        }
    }
}

static void v41_weight_stream_compute(void) {
    bh_compute_init(bh_risc_id());
    const uint32_t blocks = bh_get_arg_u32(0), stripes = bh_get_arg_u32(1);
    const uint32_t gate = bh_get_arg_u32(2), count = bh_get_arg_u32(3);
    const uint32_t bfp2 = bh_get_arg_u32(4);
    const uint32_t projections = gate ? 2u : 1u, tiles_per_page = 8u, xt = blocks * tiles_per_page;
    const uint32_t wcb = bfp2 ? 6u : 1u, wcb_b = bfp2 ? 14u : 4u;

    bh_compute_hw_startup(wcb, 0u, 16u);
    if (bfp2) bh_two_bit_srca(wcb);
    bh_matmul_init(0u, wcb, 1u, 1u, 1u, xt);

    for (uint32_t job = 0; job < count; ++job) {
        if (gate) bh_cb_wait_front(10, 1u);
        for (uint32_t stripe = 0; stripe < stripes; ++stripe) {
            bh_tile_regs_acquire();
            for (uint32_t op = 0; op < projections; ++op) {
                for (uint32_t b = 0; b < blocks; ++b) {
                    bh_cb_wait_front(wcb, tiles_per_page);
                    bh_cb_wait_front(wcb_b, tiles_per_page);
                    bh_cb_wait_front(0u, (b + 1u) * tiles_per_page);
                    for (uint32_t k = 0; k < tiles_per_page; ++k)
                        bh_matmul_block(0u, wcb, b * tiles_per_page + k, k, op, 1u, 1u, xt);
                    bh_cb_pop_front(wcb, tiles_per_page);
                    bh_cb_pop_front(wcb_b, tiles_per_page);
                }
            }
            if (gate) bh_sfpu_silu_glu_tile(0u, 1u, 0u);
            bh_tile_regs_commit();
            bh_cb_reserve_back(16u, 1u);
            bh_tile_regs_wait();
            bh_pack_tile(0u, 16u);
            bh_tile_regs_release();
            bh_cb_push_back(16u, 1u);
        }
        bh_cb_wait_front(0u, xt);
        bh_cb_pop_front(0u, xt);
        if (gate) bh_cb_pop_front(10, 1u);
    }
}

void v41_weight_stream_main(void) {
    if (bh_is_mover()) {
        bh_mover_init(bh_risc_id());
        v41_weight_stream_io();
    } else {
        v41_weight_stream_compute();
    }
}

// ---- Entry 2: v41_weight_prefetch_main ----

static inline uint32_t v41_stash_of(uint32_t i, uint32_t what) {
    return bh_get_common_arg_u32(1u + i * 7u + what);
}

static inline uint32_t v41_stash_pages(uint32_t i) {
    const uint32_t all = (bh_get_arg_u32(i) >> 16) * v41_stash_of(i, 1u);
    const uint32_t most = v41_stash_of(i, 6u);
    return all < most ? all : most;
}

static inline uint32_t v41_stash_page(uint32_t i, uint32_t n, uint32_t *address) {
    const uint32_t blocks = v41_stash_of(i, 1u);
    const uint32_t stripe = (bh_get_arg_u32(i) & 0xFFFFu) + n / blocks;
    const uint32_t k = v41_stash_of(i, 3u) ? n + stripe : n;
    *address = v41_stash_of(i, 0u);
    return stripe * (blocks + v41_stash_of(i, 2u)) + (k % blocks);
}

void v41_weight_prefetch_main(void) {
    bh_mover_init(bh_risc_id());
    const uint32_t side = bh_noc_index(), depth = 2u;
    const uint32_t matrices = bh_get_common_arg_u32(1u) & 0xFFu;
    const uint32_t stash_cb = 2u, most_pages = bh_get_common_arg_u32(2u);
    const uint32_t goes_on = bh_get_common_arg_u32(3u);
    const uint32_t base = bh_cb_write_ptr(stash_cb), start = bh_clock();
    const uint32_t alone = (matrices && v41_stash_pages(0u)) ? 0u : bh_get_common_arg_u32(0u);
    const uint32_t told_sem = bh_semaphore_addr(0u);

    uint32_t there[16] = {0}, last[16] = {0}, whose[2] = {0};
    bh_invalidate_l1();
    for (uint32_t i = 0; i < matrices && i < 16u; ++i) {
        last[i] = v41_stash_pages(i);
        there[i] = (goes_on && last[i]) ? bh_l1(base + v41_stash_of(i, 5u))[side] : 0u;
    }

    uint32_t asked = 0u, landed = 0u, i = 0u, next = there[0];
    while (i < matrices && next == last[i]) next = (++i < matrices) ? there[i] : 0u;

    for (;;) {
        if (landed != asked && bh_noc_trid_done(1u + (landed % depth))) {
            ++there[whose[landed % depth]];
            ++landed;
        }
        bh_invalidate_l1();
        const bool over = (i == matrices) || (most_pages && asked == most_pages) || (*bh_l1(told_sem) != 0u);
        if (over) {
            if (landed == asked) break;
        } else if ((asked - landed) < depth && (bh_clock() - start) >= alone) {
            uint32_t address = 0u;
            const uint32_t size = v41_stash_of(i, 4u), half = size / 2u;
            const uint32_t p = v41_stash_page(i, next, &address);
            const bh_dram_accessor_t mem = bh_dram_init(address, size);
            bh_noc_read_set_trid(1u + (asked % depth));
            bh_noc_async_read(bh_dram_noc_addr(&mem, p, half * side),
                              base + v41_stash_of(i, 5u) + V41_STASH_LINE + next * size + half * side, half);
            whose[asked % depth] = i;
            ++asked;
            ++next;
            while (i < matrices && next == last[i]) next = (++i < matrices) ? there[i] : 0u;
        }
    }
    bh_noc_read_set_trid(0u);
    for (uint32_t m = 0; m < matrices && m < 16u; ++m) {
        if (last[m]) bh_l1(base + v41_stash_of(m, 5u))[side] = there[m];
    }
}

// ---- Entry 3: v41_engram_io_main ----

static void v41_engram_gather_io(void) {
    const bh_dram_accessor_t indices = bh_graph_mem(0, V41_ENGRAM_HEADS * 8u);
    const bh_dram_accessor_t cache = bh_graph_mem(1, V41_ENGRAM_BYTES);
    const bh_dram_accessor_t output = bh_graph_mem(2, V41_ENGRAM_HEADS * V41_ENGRAM_BYTES);
    const uint32_t line = bh_cb_write_ptr(bh_noc_index());
    const uint32_t data = line + 64u;
    BH_L1_PTR lw = bh_l1(line);

    for (uint32_t i = bh_graph_first(); i < bh_graph_tasks(); i += bh_graph_stride()) {
        const uint32_t row = i / V41_ENGRAM_HEADS, head = i % V41_ENGRAM_HEADS;
        bh_noc_async_read(bh_dram_noc_addr(&indices, row, (head / 8u) * 64u), line, 64u);
        bh_noc_read_barrier();
        const uint32_t off = 2u * (head % 8u);
        const bh_dram_accessor_t src = bh_dram_init(lw[off], V41_ENGRAM_BYTES);
        const uint32_t pages = lw[off + 1u], fill = pages >> 16;
        bh_noc_async_read(bh_dram_noc_addr(&src, pages & 0xFFFFu, 0u), data, V41_ENGRAM_BYTES);
        bh_noc_read_barrier();
        if (fill) bh_noc_async_write(data, bh_dram_noc_addr(&cache, fill - 1u, 0u), V41_ENGRAM_BYTES);
        bh_noc_async_write(data, bh_dram_noc_addr(&output, row, head * V41_ENGRAM_BYTES), V41_ENGRAM_BYTES);
        bh_noc_write_barrier();
    }
}

void v41_engram_io_main(void) {
    bh_mover_init(bh_risc_id());
    if (bh_graph_arg(6) == 0u) {
        v41_engram_gather_io();
        return;
    }

    // Fused Engram gates IO: BRISC multicasts 80 KiB weight to CB 2 and streams v/h; NCRISC streams k and writes h.
    const uint32_t bytes = V41_ENGRAM_WIDTH * 4u, chunk = V41_ENGRAM_TILE * 4u;
    const uint32_t W = bh_graph_stride(), w = bh_graph_first(), T = bh_graph_tasks();
    const uint32_t q_div = T / W, q_rem = T - q_div * W;
    const uint32_t lo = w * q_div + (w < q_rem ? w : q_rem);
    const uint32_t cnt = q_div + (w < q_rem ? 1u : 0u);
    const bh_dram_accessor_t h_mem = bh_graph_mem(0, V41_ENGRAM_STREAMS * bytes);
    const bh_dram_accessor_t kv_mem = bh_graph_mem(1, (V41_ENGRAM_STREAMS + 1u) * bytes);
    const bh_dram_accessor_t weight = bh_graph_mem(2, bytes);
    const uint32_t box = bh_graph_arg(3), gx = bh_graph_arg(4), gy = bh_graph_arg(5);

    if (bh_risc_id() == BH_RISC_BRISC) {
        bh_cb_reserve_back(2, V41_ENGRAM_STREAMS * V41_ENGRAM_STRIPES);
        const uint32_t w_base = bh_cb_write_ptr(2);
        if (W == 1u) {
            for (uint32_t s = 0; s < V41_ENGRAM_STREAMS; ++s)
                for (uint32_t p = 0; p < V41_ENGRAM_STRIPES; ++p)
                    bh_noc_async_read(bh_dram_noc_addr(&weight, s, p * chunk),
                                      w_base + (s * V41_ENGRAM_STRIPES + p) * chunk, chunk);
            bh_noc_read_barrier();
        } else if (w == 0u) {
            for (uint32_t s = 0; s < V41_ENGRAM_STREAMS; ++s)
                for (uint32_t p = 0; p < V41_ENGRAM_STRIPES; ++p)
                    bh_noc_async_read(bh_dram_noc_addr(&weight, s, p * chunk),
                                      w_base + (s * V41_ENGRAM_STRIPES + p) * chunk, chunk);
            bh_noc_read_barrier();
            bh_noc_semaphore_wait(bh_l1(box), W - 1u);
            bh_noc_semaphore_set(bh_l1(box), 0u);
            const uint32_t last_core = (gy - 1u) * BH_WIDE + (gx - 1u);
            for (uint32_t off = 0; off < V41_ENGRAM_STREAMS * V41_ENGRAM_STRIPES * chunk; off += 16384u)
                bh_mcast_write(w_base + off, bh_mcast_over(0u, last_core, w_base + off), 16384u, W - 1u);
            bh_tell_all(0u, last_core, box + 64u, 1u, W - 1u);
            bh_noc_write_barrier();
            bh_noc_semaphore_set(bh_l1(box + 64u), 0u);
        } else {
            bh_noc_semaphore_inc(v41_grid_addr(0u, box), 1u);
            bh_noc_atomic_barrier();
            bh_noc_semaphore_wait(bh_l1(box + 64u), 1u);
            bh_noc_semaphore_set(bh_l1(box + 64u), 0u);
        }
        if (!cnt) return;
        bh_cb_push_back(2, V41_ENGRAM_STREAMS * V41_ENGRAM_STRIPES);

        for (uint32_t idx = 0; idx < cnt; ++idx) {
            const uint32_t row = lo + idx;
            bh_cb_reserve_back(3, V41_ENGRAM_STRIPES);
            const uint32_t vp = bh_cb_write_ptr(3);
            for (uint32_t p = 0; p < V41_ENGRAM_STRIPES; ++p)
                bh_noc_async_read(bh_dram_noc_addr(&kv_mem, row, V41_ENGRAM_STREAMS * bytes + p * chunk),
                                  vp + p * chunk, chunk);
            bh_noc_read_barrier();
            bh_cb_push_back(3, V41_ENGRAM_STRIPES);
            for (uint32_t s = 0; s < V41_ENGRAM_STREAMS; ++s) {
                bh_cb_reserve_back(0, V41_ENGRAM_STRIPES);
                const uint32_t hp = bh_cb_write_ptr(0);
                for (uint32_t p = 0; p < V41_ENGRAM_STRIPES; ++p)
                    bh_noc_async_read(bh_dram_noc_addr(&h_mem, row, s * bytes + p * chunk), hp + p * chunk, chunk);
                bh_noc_read_barrier();
                bh_cb_push_back(0, V41_ENGRAM_STRIPES);
            }
        }
    } else {
        if (!cnt) return;
        for (uint32_t idx = 0; idx < cnt; ++idx) {
            const uint32_t row = lo + idx;
            for (uint32_t s = 0; s < V41_ENGRAM_STREAMS; ++s) {
                bh_cb_reserve_back(1, V41_ENGRAM_STRIPES);
                const uint32_t kp = bh_cb_write_ptr(1);
                for (uint32_t p = 0; p < V41_ENGRAM_STRIPES; ++p)
                    bh_noc_async_read(bh_dram_noc_addr(&kv_mem, row, s * bytes + p * chunk), kp + p * chunk, chunk);
                bh_noc_read_barrier();
                bh_cb_push_back(1, V41_ENGRAM_STRIPES);

                bh_cb_wait_front(16, V41_ENGRAM_STRIPES);
                const uint32_t src = bh_cb_read_ptr(16);
                for (uint32_t p = 0; p < V41_ENGRAM_STRIPES; ++p)
                    bh_noc_async_write(src + p * chunk, bh_dram_noc_addr(&h_mem, row, s * bytes + p * chunk), chunk);
                bh_noc_write_barrier();
                bh_cb_pop_front(16, V41_ENGRAM_STRIPES);
            }
        }
    }
}

// ---- Entry 4: v41_engram_compute_main ----

void v41_engram_compute_main(void) {
    bh_compute_init(bh_risc_id());
    const uint32_t cnt = bh_get_arg_u32(0);
    if (!cnt) return;

    bh_compute_hw_startup(0u, 0u, 16u);
    bh_copy_init(0u);
    bh_cb_wait_front(2u, V41_ENGRAM_STREAMS * V41_ENGRAM_STRIPES);

    for (uint32_t idx = 0; idx < cnt; ++idx) {
        bh_cb_wait_front(3u, V41_ENGRAM_STRIPES);
        for (uint32_t s = 0; s < V41_ENGRAM_STREAMS; ++s) {
            bh_cb_wait_front(0u, V41_ENGRAM_STRIPES);
            bh_cb_wait_front(1u, V41_ENGRAM_STRIPES);
            for (uint32_t p = 0; p < V41_ENGRAM_STRIPES; ++p) {
                if (p > 0u) bh_cb_wait_front(4u, 1u);
                bh_tile_regs_acquire();
                bh_copy_tile(0u, p, 0u);
                bh_copy_tile(1u, p, 1u);
                bh_copy_tile(2u, s * V41_ENGRAM_STRIPES + p, 2u);
                if (p > 0u) {
                    bh_copy_tile(4u, 0u, 3u);
                    bh_cb_pop_front(4u, 1u);
                }
                // Accumulate moments (h^2, k^2, h*k*w) across stripes into Dst[4..6].
                bh_sfpu_mul_tile(0u, 0u, 4u);
                bh_sfpu_mul_tile(1u, 1u, 5u);
                bh_sfpu_mul_tile(0u, 1u, 6u);
                bh_sfpu_mul_tile(6u, 2u, 6u);
                if (p > 0u) bh_sfpu_add_tile(4u, 3u, 4u);
                if (p + 1u == V41_ENGRAM_STRIPES) {
                    bh_sfpu_rsqrt_tile(4u);
                    bh_sfpu_rsqrt_tile(5u);
                    bh_sfpu_mul_tile(6u, 4u, 6u);
                    bh_sfpu_mul_tile(6u, 5u, 4u);
                }
                bh_tile_regs_commit();
                bh_cb_reserve_back(4u, 1u);
                bh_tile_regs_wait();
                bh_pack_tile(4u, 4u);
                bh_tile_regs_release();
                bh_cb_push_back(4u, 1u);
            }
            bh_cb_pop_front(1u, V41_ENGRAM_STRIPES);
            bh_cb_wait_front(4u, 1u);
            bh_cb_reserve_back(16u, V41_ENGRAM_STRIPES);
            for (uint32_t p = 0; p < V41_ENGRAM_STRIPES; ++p) {
                bh_tile_regs_acquire();
                bh_copy_tile(0u, p, 0u);
                bh_copy_tile(3u, p, 1u);
                bh_copy_tile(4u, 0u, 2u);
                bh_sfpu_mul_tile(1u, 2u, 1u);
                bh_sfpu_add_tile(0u, 1u, 0u);
                bh_tile_regs_commit();
                bh_tile_regs_wait();
                bh_pack_tile(0u, 16u);
                bh_tile_regs_release();
            }
            bh_cb_push_back(16u, V41_ENGRAM_STRIPES);
            bh_cb_pop_front(0u, V41_ENGRAM_STRIPES);
            bh_cb_pop_front(4u, 1u);
        }
        bh_cb_pop_front(3u, V41_ENGRAM_STRIPES);
    }
    bh_cb_pop_front(2u, V41_ENGRAM_STREAMS * V41_ENGRAM_STRIPES);
}

// ---- Entry 5: v41_kv_write_main ----

void v41_kv_write_main(void) {
    bh_mover_init(bh_risc_id());
    const uint32_t kind = bh_get_arg_u32(0);  // 0 follower, 1 refresh, 2 full, 3 paired
    const uint32_t offset = bh_get_arg_u32(1);
    const uint32_t panel_pages = bh_get_arg_u32(2);
    const uint32_t step = bh_get_arg_u32(3);
    const uint32_t slots = bh_get_arg_u32(4);
    const uint32_t phys_pages = bh_get_arg_u32(5);
    const uint32_t max_pos = bh_get_arg_u32(6);
    const uint32_t n_rows = step << 5;
    const uint32_t ncores = 110u;
    const uint32_t side = bh_noc_index();
    const uint32_t cid = bh_me();

    const bh_dram_accessor_t ctrl = bh_dram_init(bh_get_arg_u32(7), 1024u);
    const bh_dram_accessor_t packet = bh_dram_init(bh_get_arg_u32(8), 2048u);
    const bh_dram_accessor_t window = bh_dram_init(bh_get_arg_u32(9), 2048u);
    const bh_dram_accessor_t coeffs = bh_dram_init(bh_get_arg_u32(10), 512u);
    const bh_dram_accessor_t holds = bh_dram_init(bh_get_arg_u32(11), 2048u);
    const bh_dram_accessor_t selected = bh_dram_init(bh_get_arg_u32(12), 2048u);
    const bh_dram_accessor_t values = bh_dram_init(bh_get_arg_u32(13), 4096u);
    const bh_dram_accessor_t pt_mem = bh_dram_init(bh_get_arg_u32(14), 1024u);
    const uint32_t box = bh_get_arg_u32(15) + 1200u;

    const uint32_t cb0_base = bh_cb_write_ptr(0);
    const uint32_t my_scratch = bh_cb_write_ptr(side);
    const uint32_t tbl_off = (step > 8u) ? (n_rows << 3) : 2048u;

    // Core 0 gathers control rows and multicasts (pos, meta) table into CB 0 of all 110 cores.
    if (side == 0u) {
        if (cid == 0u) {
            const uint32_t tmp_ctrl = my_scratch + tbl_off;
            for (uint32_t gr = 0; gr < n_rows; ++gr)
                bh_noc_async_read(bh_dram_noc_addr(&ctrl, gr, 0u), tmp_ctrl + (gr << 6), 64u);
            bh_noc_read_barrier();
            BH_L1_PTR tbl = bh_l1(cb0_base);
            for (uint32_t gr = 0; gr < n_rows; ++gr) {
                BH_L1_PTR m = bh_l1(tmp_ctrl + (gr << 6));
                const uint32_t pos = m[0], slot = m[1];
                uint32_t meta = 0u;
                if (slot < slots && pos < max_pos)
                    meta = 0x80000000u | (slot << 8) | (pos % 160u);
                tbl[2u * gr] = pos;
                tbl[2u * gr + 1u] = meta;
            }
            bh_settle(cb0_base + (n_rows ? (2u * n_rows - 1u) * 4u : 0u));
            bh_noc_semaphore_wait(bh_l1(box), ncores - 1u);
            bh_noc_semaphore_set(bh_l1(box), 0u);
            bh_mcast_write(cb0_base, bh_mcast_over(0u, ncores - 1u, cb0_base), n_rows * 8u, ncores - 1u);
            bh_tell_all(0u, ncores - 1u, box + 16u, 1u, ncores - 1u);
            bh_noc_write_barrier();
            bh_noc_semaphore_set(bh_l1(box + 16u), 0u);
        } else {
            bh_noc_semaphore_inc(v41_grid_addr(0u, box), 1u);
            bh_noc_atomic_barrier();
            bh_noc_semaphore_wait(bh_l1(box + 16u), 1u);
            bh_noc_semaphore_set(bh_l1(box + 16u), 0u);
        }
    } else {
        if (cid == 0u) {
            bh_noc_semaphore_wait(bh_l1(box + 16u), 1u);
            bh_noc_semaphore_set(bh_l1(box + 48u), 1u);
        } else {
            bh_noc_semaphore_wait(bh_l1(box + 48u), 1u);
        }
    }
    bh_invalidate_l1();

    // Update window ring on cores 0..79 (NOC 0: 0..79, NOC 1: 80..159).
    if (cid < 80u) {
        const uint32_t s = side ? (cid + 80u) : cid;
        const uint32_t buf = (side == 0u) ? (my_scratch + tbl_off) : my_scratch;
        bh_noc_async_read(bh_dram_noc_addr(&window, s, 0u), buf, 2048u);
        bh_noc_read_barrier();
        BH_L1_PTR tbl = bh_l1(cb0_base);
        bool dirty = false;
        for (uint32_t p = 0; p < step; ++p) {
            const uint32_t wbase = offset + p * panel_pages;
            for (uint32_t r = 0; r < 32u; ++r) {
                const uint32_t meta = tbl[2u * ((p << 5) + r) + 1u];
                if ((meta & 0x80000000u) && (meta & 0xFFu) == s) {
                    bh_noc_async_read(bh_dram_noc_addr(&packet, wbase + r, 0u), buf, 2048u);
                    bh_noc_read_barrier();
                    dirty = true;
                }
            }
        }
        if (dirty) {
            bh_noc_async_write(buf, bh_dram_noc_addr(&window, s, 0u), 2048u);
            bh_noc_write_barrier();
        }
    }

    // Cores 80..109 update coeffs, holds, and paged KV value/selected slots.
    if (cid >= 80u) {
        BH_L1_PTR tbl = bh_l1(cb0_base);
        const uint32_t pt_buf = my_scratch + 2048u;
        uint32_t cached_slot = V41_KV_INVALID;
        for (uint32_t gr = cid - 80u; gr < n_rows; gr += 30u) {
            const uint32_t pos = tbl[2u * gr], meta = tbl[2u * gr + 1u];
            if (!(meta & 0x80000000u)) continue;
            const uint32_t slot = (meta >> 8) & 0xFFu;
            const uint32_t panel = gr >> 5, r = gr & 31u;
            const uint32_t wbase = offset + panel * panel_pages;
            bh_noc_async_read(bh_dram_noc_addr(&packet, wbase + 32u + (r >> 2), (r & 3u) * 512u), my_scratch, 512u);
            bh_noc_read_barrier();
            bh_noc_async_write(my_scratch, bh_dram_noc_addr(&coeffs, gr, 0u), 512u);
            if (kind >= 1u) {
                bh_noc_async_read(bh_dram_noc_addr(&packet, wbase + r, 0u), my_scratch, 2048u);
                bh_noc_read_barrier();
                bh_noc_async_write(my_scratch, bh_dram_noc_addr(&holds, gr, 0u), 2048u);
            }
            if (kind >= 2u && phys_pages > 0u) {
                if (cached_slot != slot) {
                    cached_slot = slot;
                    bh_noc_async_read(bh_dram_noc_addr(&pt_mem, slot, 0u), pt_buf, 1024u);
                    bh_noc_read_barrier();
                }
                const uint32_t pg = v41_pt_page(bh_l1(pt_buf), pos, phys_pages);
                if (pg != V41_KV_INVALID) {
                    const uint32_t key_row = (pg << V41_KV_PAGE_SHIFT) | (pos & V41_KV_PAGE_MASK);
                    const uint32_t panel_pg = v41_pt_panel(pg, pos >> 5);
                    bh_noc_async_write(my_scratch, bh_dram_noc_addr(&values, key_row, 0u), 2048u);
                    bh_noc_async_write(my_scratch, bh_dram_noc_addr(&selected, panel_pg, 0u), 2048u);
                }
            }
            bh_noc_write_barrier();
        }
    }
}
