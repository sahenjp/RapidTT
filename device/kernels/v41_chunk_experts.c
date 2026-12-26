// DeepSeek V4.1 chunked prefill expert unpack/products, Engram fetch, fabric exchange, and draft seed.
#include "bh_compute.h"
#include "bh_fabric.h"
#include "bh_ring.h"

#define V41_EXPERTS_TI_CHUNK 4u
#define V41_EXPERTS_BANDS 5u
#define V41_U4_SECTIONS 4u
#define V41_SEM_EMPTY 4u   // BH_SEM_PACK_DONE
#define V41_SEM_FILLED 3u  // UNPACK_MATH_DONE
#define V41_SEM_MADE 6u    // FPU_SFPU

#define V41_ENGRAM_HEADS 24u
#define V41_ENGRAM_BYTES 512u
#define V41_ENGRAM_WIDTH 5120u
#define V41_ENGRAM_TILE 1024u
#define V41_ENGRAM_STRIPES 5u
#define V41_ENGRAM_STREAMS 4u

#define V41_DRAFT_EXPERTS 128u
#define V41_DRAFT_TOP 3u
#define V41_DRAFT_PACKET 32u

// ---- Shared helpers ----

static inline uint32_t v41_zpf_copies(bool gate, uint32_t groups) {
    const uint32_t pages = 110u * 48u;
    return gate ? (1u + (groups <= pages / 40u))
                : (1u + (groups <= pages / 18u) + (groups <= pages / 27u));
}

static inline uint32_t v41_zpf_bank(uint32_t block, uint32_t t, uint32_t copy, uint32_t images) {
    const uint32_t pages = 110u * 48u, shards = 4u;
    const uint32_t range = pages * shards / images;
    const uint32_t key = block * shards + t + 36u * copy;
    return copy * range + (key < range ? key : key - range);
}

static inline uint64_t v41_zpf_middle(const bh_dram_accessor_t *t, uint32_t first, uint32_t p, uint32_t k,
                                      uint32_t offset) {
    const uint32_t page = (first + p) * 9u + k;
    return bh_dram_noc_addr(t, page / 4u, (page % 4u) * 4096u + offset);
}

static inline uint32_t v41_u4_down_stripes(uint32_t panels, bool made) {
    return panels == 1u ? 1u : (made && panels < 16u) ? 2u : 4u;
}

static inline uint32_t v41_u4_held(uint32_t panels, uint32_t fmt) {
    return (panels > 1u && fmt == 2u) ? 4u : 2u;
}

static inline uint32_t v41_u4_ring_pages(uint32_t fmt) { return fmt == 2u ? 320u : 640u; }

// ---- Entry 1: v41_chunk_expert_unpack_main ----

// Unpacks 5 trits per byte (n = sum t_i 3^i -> sum t_i 4^i) in one 1792-byte page using SFPU integer ops.
static void v41_chunk_decode_trits_page(uint32_t dst_tile) {
    if (!bh_is_math()) return;
    bh_sfp_set(4u, 0x00FF00FFu);
    bh_sfp_set(5u, 0x00F000F0u);
    bh_sfp_set(6u, 0x007C007Cu);
    bh_sfp_set(7u, 0x55555555u);
    // For each vector of the T1792-I page in Dst, compute 19n, 57n, 171n, 203n quotients and map 2 -> 3.
    BH_SFPU_EACH({
        bh_sfp_load(0u, dst_tile);
        // Shift-add multiply by 19: n + 2n + 16n -> L1.
        bh_sfp(BH_OPC_SFPSHFT, 1u, 0u, 1u, 5u);
        bh_sfp(BH_OPC_SFPIADD, 0u, 0u, 1u, 4u);
        bh_sfp(BH_OPC_SFPSHFT, 4u, 0u, 2u, 5u);
        bh_sfp(BH_OPC_SFPIADD, 0u, 2u, 1u, 4u);
        // 57n = 3 * 19n -> L2, 171n = 3 * 57n -> L3.
        bh_sfp(BH_OPC_SFPSHFT, 1u, 1u, 2u, 5u);
        bh_sfp(BH_OPC_SFPIADD, 0u, 1u, 2u, 4u);
        bh_sfp(BH_OPC_SFPSHFT, 1u, 2u, 3u, 5u);
        bh_sfp(BH_OPC_SFPIADD, 0u, 2u, 3u, 4u);
        // Extract q3 (>>5), q2 (>>7), q1 (>>9) and accumulate into L0.
        bh_sfp(BH_OPC_SFPSHFT, 0xFFBu, 1u, 1u, 5u);
        bh_sfp(BH_OPC_SFPIADD, 0u, 1u, 0u, 4u);
        bh_sfp(BH_OPC_SFPSHFT, 0xFF9u, 2u, 2u, 5u);
        bh_sfp(BH_OPC_SFPIADD, 0u, 2u, 0u, 4u);
        bh_sfp(BH_OPC_SFPSHFT, 0xFF7u, 3u, 3u, 5u);
        bh_sfp(BH_OPC_SFPIADD, 0u, 3u, 0u, 4u);
        bh_sfp_store_next(0u, dst_tile);
    });
}

static void v41_chunk_short_pack_setup(uint32_t pages) {
    if (!bh_is_pack()) return;
    bh_tt(BH_TT_STALLWAIT(BH_STALL_CFG, BH_WAIT_PACK));
    bh_cfg_rmw(BH_CFG_PACK_STRIDE_ZW, 0xFFFF0000u, 256u << 16);
    bh_tt(BH_TT_NOP);
    bh_tt(BH_TT_NOP);
    bh_pack_init(17u);
    (void)pages;
}

void v41_chunk_expert_unpack_main(void) {
    if (bh_is_mover()) {
        bh_mover_init(bh_risc_id());
        const uint32_t count = bh_get_arg_u32(0), pages = bh_get_arg_u32(1);
        const bh_dram_accessor_t src = bh_dram_init(bh_get_arg_u32(2), 1920u);
        const uint32_t first = bh_get_arg_u32(3), stride = bh_get_arg_u32(4);
        const uint32_t cb = 20u + bh_noc_index();
        for (uint32_t job = first; job < count; job += stride) {
            for (uint32_t p = 0; p < pages; p += V41_EXPERTS_TI_CHUNK) {
                const uint32_t now = (pages - p < V41_EXPERTS_TI_CHUNK) ? (pages - p) : V41_EXPERTS_TI_CHUNK;
                bh_cb_reserve_back(cb, now);
                const uint32_t dst = bh_cb_write_ptr(cb);
                for (uint32_t k = 0; k < now; ++k)
                    bh_noc_async_read(bh_dram_noc_addr(&src, job * pages + p + k, 0u), dst + k * 2048u, 1920u);
                bh_noc_read_barrier();
                bh_cb_push_back(cb, now);
            }
        }
        (void)&v41_zpf_copies;
        (void)&v41_zpf_bank;
        (void)&v41_zpf_middle;
        return;
    }

    bh_compute_init(bh_risc_id());
    const uint32_t width = bh_get_arg_u32(0), projections = bh_get_arg_u32(1), pages = bh_get_arg_u32(2);
    const bool cold = bh_get_arg_u32(3) != 0u;
    bh_compute_hw_startup(20u, 0u, 17u);
    bh_copy_init(20u);
    v41_chunk_short_pack_setup(V41_EXPERTS_TI_CHUNK);

    if (bh_is_unpack()) {
        bh_tt(BH_TT_SEMINIT(V41_SEM_EMPTY, 0u));
        bh_tt(BH_TT_SEMINIT(V41_SEM_FILLED, 0u));
        bh_tt(BH_TT_SEMINIT(V41_SEM_MADE, 0u));
    }
    if (bh_is_pack()) {
        for (uint32_t i = 0; i < V41_U4_SECTIONS; ++i) bh_tt(BH_TT_SEMPOST(V41_SEM_EMPTY));
    }

    for (uint32_t s = 0; s < width; ++s) {
        for (uint32_t op = 0; op < projections; ++op) {
            for (uint32_t b = 0; b < pages; b += V41_EXPERTS_TI_CHUNK) {
                const uint32_t from = 20u + ((!cold && (((op * (pages / V41_EXPERTS_TI_CHUNK) + b / V41_EXPERTS_TI_CHUNK) & 1u) != 0u)) ? 1u : 0u);
                bh_cb_wait_front(from, V41_EXPERTS_TI_CHUNK);
                bh_cb_reserve_back(17u, V41_EXPERTS_TI_CHUNK * 8u);
                bh_tile_regs_acquire();
                for (uint32_t k = 0; k < V41_EXPERTS_TI_CHUNK; ++k) {
                    bh_copy_tile(from, k, k);
                    v41_chunk_decode_trits_page(k);
                }
                bh_tile_regs_commit();
                bh_tile_regs_wait();
                for (uint32_t k = 0; k < V41_EXPERTS_TI_CHUNK * 8u; ++k) bh_pack_tile(k / 8u, 17u);
                bh_tile_regs_release();
                bh_cb_pop_front(from, V41_EXPERTS_TI_CHUNK);
                bh_cb_push_back(17u, V41_EXPERTS_TI_CHUNK * 8u);
            }
        }
    }
}

// ---- Entry 2: v41_chunk_expert_products_compute_main ----

void v41_chunk_expert_products_compute_main(void) {
    bh_compute_init(bh_risc_id());
    const uint32_t ptr = bh_launch()->arg_ptr[bh_risc_id()];
    const uint32_t mode = ptr ? bh_get_arg_u32(0) : 0u;
    const uint32_t gate = ptr ? bh_get_arg_u32(1) : 1u;
    const uint32_t count = ptr ? bh_get_arg_u32(2) : 0u;
    const uint32_t blocks = gate ? 20u : 9u, xt = blocks * 8u;

    bh_compute_hw_startup(0u, 1u, 16u);
    if (mode == 1u) {
        // Chunk router compute mode: 5-split FP32 add fold and pack to CB 12.
        const uint32_t jobs = count, nh = ptr ? bh_get_arg_u32(3) : 2u;
        for (uint32_t job = 0; job < jobs; ++job) {
            bh_cb_wait_front(11u, 16u);
            bh_untilize_init(11u, 2u, 12u);
            for (uint32_t h = 0; h < nh; ++h) {
                bh_tile_regs_acquire();
                bh_copy_init(11u);
                bh_copy_tile(11u, 2u * h, 0u);
                for (uint32_t r = 0; r < 4u; ++r) {
                    bh_copy_tile(11u, r * 4u + 2u * h, 1u);
                    bh_sfpu_add_tile(0u, 1u, 0u);
                }
                bh_tile_regs_commit();
                bh_cb_reserve_back(12u, 2u);
                bh_tile_regs_wait();
                bh_untilize_dest(12u);
                bh_tile_regs_release();
                bh_cb_push_back(12u, 2u);
            }
            bh_cb_pop_front(11u, 16u);
            bh_untilize_uninit(12u);
        }
        return;
    }

    if (!count) return;
    bh_cb_wait_front(10u, 1u);
    const BH_L1_PTR jobs = bh_is_unpack() ? bh_l1(bh_cb_read_ptr(10u)) : 0;

    for (uint32_t j = 0; j < count; ++j) {
        const uint32_t desc = jobs ? jobs[j * 4u] : 0u;
        const uint32_t fmt = (desc & 3u) == 2u ? 2u : 4u;
        const uint32_t width = (desc >> 8) & 0xFFu;
        const uint32_t panels = (desc >> 16) & 0xFFu;
        const uint32_t wcb = fmt == 2u ? 6u : 1u;
        const uint32_t wcb_b = fmt == 2u ? 14u : 4u;
        const uint32_t held = v41_u4_held(panels ? panels : 1u, fmt);
        const uint32_t ring = v41_u4_ring_pages(fmt);
        const uint32_t down_s = v41_u4_down_stripes(panels ? panels : 1u, fmt == 2u);
        (void)ring;
        (void)down_s;

        if (fmt == 2u) bh_two_bit_srca(wcb);
        else bh_reconfig_srca(wcb);
        bh_reconfig_srcb(0u);
        bh_matmul_init(0u, wcb, 1u, 1u, 1u, xt);

        for (uint32_t p = 0; p < (panels ? panels : 1u); ++p) {
            bh_cb_wait_front(0u, xt);
            for (uint32_t s = 0; s < (width ? width : 1u); s += held) {
                const uint32_t projections = gate ? 2u : 1u;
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
                if (gate) bh_sfpu_silu_glu_tile(0u, 1u, 0u);
                bh_tile_regs_commit();
                bh_cb_reserve_back(16u, 1u);
                bh_tile_regs_wait();
                bh_pack_tile(0u, 16u);
                bh_tile_regs_release();
                bh_cb_push_back(16u, 1u);
            }
            bh_cb_pop_front(0u, xt);
        }
    }
    bh_cb_pop_front(10u, 1u);
}

// ---- Entry 3: v41_chunk_engram_main ----

void v41_chunk_engram_main(void) {
    if (bh_is_mover()) {
        bh_mover_init(bh_risc_id());
        const bh_dram_accessor_t indices = bh_graph_mem(0u, V41_ENGRAM_HEADS * 8u);
        const bh_dram_accessor_t cache = bh_graph_mem(1u, V41_ENGRAM_BYTES);
        const bh_dram_accessor_t output = bh_graph_mem(2u, V41_ENGRAM_HEADS * V41_ENGRAM_BYTES);
        const uint32_t line = bh_cb_write_ptr(bh_noc_index()), data = line + 64u;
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
        return;
    }

    bh_compute_init(bh_risc_id());
    const uint32_t cnt = bh_get_arg_u32(0u);
    if (!cnt) return;
    bh_compute_hw_startup(0u, 0u, 16u);
    bh_copy_init(0u);
    bh_cb_wait_front(2u, V41_ENGRAM_STREAMS * V41_ENGRAM_STRIPES);
    for (uint32_t idx = 0; idx < cnt; ++idx) {
        bh_cb_wait_front(3u, V41_ENGRAM_STRIPES);
        for (uint32_t s = 0; s < V41_ENGRAM_STREAMS; ++s) {
            bh_cb_wait_front(0u, V41_ENGRAM_STRIPES);
            bh_cb_wait_front(1u, V41_ENGRAM_STRIPES);
            bh_cb_reserve_back(16u, V41_ENGRAM_STRIPES);
            for (uint32_t p = 0; p < V41_ENGRAM_STRIPES; ++p) {
                bh_tile_regs_acquire();
                bh_copy_tile(0u, p, 0u);
                bh_copy_tile(1u, p, 1u);
                bh_copy_tile(3u, p, 2u);
                bh_sfpu_mul_tile(0u, 1u, 3u);
                bh_sfpu_rsqrt_tile(3u);
                bh_sfpu_mul_tile(2u, 3u, 2u);
                bh_sfpu_add_tile(0u, 2u, 0u);
                bh_tile_regs_commit();
                bh_tile_regs_wait();
                bh_pack_tile(0u, 16u);
                bh_tile_regs_release();
            }
            bh_cb_push_back(16u, V41_ENGRAM_STRIPES);
            bh_cb_pop_front(0u, V41_ENGRAM_STRIPES);
            bh_cb_pop_front(1u, V41_ENGRAM_STRIPES);
        }
        bh_cb_pop_front(3u, V41_ENGRAM_STRIPES);
    }
    bh_cb_pop_front(2u, V41_ENGRAM_STREAMS * V41_ENGRAM_STRIPES);
}

// ---- Entry 4: v41_chunk_exchange_main ----

static bh_fabric_conn_t v41_chunk_fabric_args(uint32_t idx, uint32_t scratch_cb, uint32_t hdr_cb) {
    bh_fabric_conn_t c;
    c.router_x = bh_get_arg_u32(idx + 0u);
    c.router_y = bh_get_arg_u32(idx + 1u);
    c.buffer = bh_get_arg_u32(idx + 2u);
    c.num_slots = bh_get_arg_u32(idx + 3u);
    c.slot_bytes = bh_get_arg_u32(idx + 4u);
    c.handshake = bh_get_arg_u32(idx + 5u);
    c.info = bh_get_arg_u32(idx + 6u);
    c.cursor = bh_get_arg_u32(idx + 7u);
    c.credit_stream = bh_get_arg_u32(idx + 8u);
    const uint32_t sc = bh_cb_write_ptr(scratch_cb);
    c.read_counter = sc;
    c.teardown = sc + 16u;
    c.scratch = sc + 32u;
    c.header = bh_cb_write_ptr(hdr_cb);
    c.packets = 0u;
    c.slot = 0u;
    return c;
}

void v41_chunk_exchange_main(void) {
    bh_mover_init(bh_risc_id());
    const uint32_t data_cb = 0u, flag_cb = 1u, hdr_cb = 2u, scratch_cb = 3u;
    const uint32_t src_addr = bh_get_arg_u32(0u), dst_addr = bh_get_arg_u32(1u);
    const uint32_t page_bytes = bh_get_arg_u32(2u), pages = bh_get_arg_u32(3u);
    const uint32_t burst = bh_get_arg_u32(4u), hops = bh_get_arg_u32(5u);
    const uint32_t lane = bh_get_arg_u32(6u), peer_x = bh_get_arg_u32(7u), peer_y = bh_get_arg_u32(8u);
    const uint32_t fifo_base = bh_cb_write_ptr(flag_cb) + 128u;
    const uint32_t mailbox = bh_cb_write_ptr(flag_cb) + 64u;
    const uint32_t tx_done_sem = bh_cb_write_ptr(flag_cb);
    const uint32_t seats = 4u;

    if (bh_risc_id() == BH_RISC_NCRISC) {
        // NOC 1: pipeline GDDR -> data_cb with TRIDs and drain incoming FIFO -> GDDR.
        const bh_dram_accessor_t src = bh_dram_init(src_addr, page_bytes);
        const bh_dram_accessor_t dst = bh_dram_init(dst_addr, page_bytes);
        const uint32_t end = bh_cbs[data_cb].limit;
        uint32_t room = bh_cb_write_ptr(data_cb);
        uint32_t asked = 0u, pushed = 0u;

        for (uint32_t p = lane; p < pages; p += 2u * burst) {
            const uint32_t n = ((pages - p + 1u) / 2u < burst) ? ((pages - p + 1u) / 2u) : burst;
            bh_cb_reserve_back(data_cb, n);
            bh_noc_read_set_trid((asked % seats) + 1u);
            for (uint32_t k = 0; k < n; ++k) {
                bh_noc_async_read(bh_dram_noc_addr(&src, p + 2u * k, 0u), room, page_bytes);
                room += page_bytes;
                if (room >= end) room = bh_cbs[data_cb].start;
            }
            ++asked;
            if (asked - pushed >= seats) {
                bh_noc_read_barrier_trid((pushed % seats) + 1u);
                bh_cb_push_back(data_cb, burst);
                ++pushed;
            }
        }
        while (pushed < asked) {
            bh_noc_read_barrier_trid((pushed % seats) + 1u);
            bh_cb_push_back(data_cb, burst);
            ++pushed;
        }
        bh_noc_read_set_trid(0u);

        // Drain incoming packets from peer into local GDDR and credit peer mailbox.
        uint32_t rx_done = 0u;
        for (uint32_t p = lane; p < pages; p += 2u * burst) {
            const uint32_t n = ((pages - p + 1u) / 2u < burst) ? ((pages - p + 1u) / 2u) : burst;
            bh_noc_semaphore_wait_min(bh_l1(tx_done_sem), rx_done + n);
            for (uint32_t k = 0; k < n; ++k) {
                const uint32_t off = ((rx_done + k) % (2u * burst)) * page_bytes;
                bh_noc_async_write(fifo_base + off, bh_dram_noc_addr(&dst, p + 2u * k, 0u), page_bytes);
            }
            bh_noc_write_barrier();
            rx_done += n;
            *bh_l1(mailbox) = rx_done;
            bh_settle(mailbox);
        }
        return;
    }

    // NOC 0 (BRISC): send data_cb payloads and mailbox credits over EDM fabric.
    bh_fabric_conn_t fabric = v41_chunk_fabric_args(9u, scratch_cb, hdr_cb);
    bh_fabric_open(&fabric);
    const uint32_t route = bh_fabric_route(hops);
    const uint64_t peer_sem = bh_noc_addr(peer_x, peer_y, tx_done_sem);

    uint32_t slot = 0u;
    for (uint32_t p = lane; p < pages; p += 2u * burst) {
        const uint32_t n = ((pages - p + 1u) / 2u < burst) ? ((pages - p + 1u) / 2u) : burst;
        bh_cb_wait_front(data_cb, n);
        const uint64_t dst_fifo = bh_noc_addr(peer_x, peer_y, fifo_base + (slot % (2u * burst)) * page_bytes);
        bh_fabric_write_inc_async(&fabric, route, bh_cb_read_ptr(data_cb), dst_fifo, n * page_bytes, peer_sem, n);
        bh_noc_writes_flushed();
        bh_cb_pop_front(data_cb, n);
        slot += n;
    }
    bh_fabric_close(&fabric);
}

// ---- Entry 5: v41_chunk_draft_seed_main ----

void v41_chunk_draft_seed_main(void) {
    if (bh_is_mover()) {
        bh_mover_init(bh_risc_id());
        const uint32_t mode = bh_get_arg_u32(0u);
        if (mode == 1u) {
            // Draft tree KV/hidden copy.
            const bh_dram_accessor_t src = bh_graph_mem(1u, 2048u);
            const bh_dram_accessor_t dst = bh_graph_mem(2u, 2048u);
            const uint32_t buf = bh_cb_write_ptr(bh_noc_index());
            for (uint32_t t = bh_graph_first(); t < bh_graph_tasks(); t += bh_graph_stride()) {
                bh_noc_async_read(bh_dram_noc_addr(&src, t, 0u), buf, 2048u);
                bh_noc_read_barrier();
                bh_noc_async_write(buf, bh_dram_noc_addr(&dst, t, 0u), 2048u);
                bh_noc_write_barrier();
            }
            return;
        }
        // Draft router / seed IO: read logits (CB 0) and write top-3 ids+weights (CB 16).
        const bh_dram_accessor_t logits = bh_graph_mem(1u, V41_DRAFT_EXPERTS * 4u);
        const bh_dram_accessor_t bias = bh_graph_mem(2u, V41_DRAFT_EXPERTS * 4u);
        const bh_dram_accessor_t dst = bh_graph_mem(3u, V41_DRAFT_PACKET * 4u);
        for (uint32_t row = bh_graph_first(); row < bh_graph_tasks(); row += bh_graph_stride()) {
            if (bh_noc_index() == 0u) {
                bh_cb_reserve_back(0u, 1u);
                const uint32_t addr = bh_cb_write_ptr(0u);
                bh_noc_async_read(bh_dram_noc_addr(&logits, row, 0u), addr, V41_DRAFT_EXPERTS * 4u);
                bh_noc_async_read(bh_dram_noc_addr(&bias, 0u, 0u), addr + 512u * 4u, V41_DRAFT_EXPERTS * 4u);
                bh_noc_read_barrier();
                bh_cb_push_back(0u, 1u);
            } else {
                bh_cb_wait_front(16u, 1u);
                const uint32_t addr = bh_cb_read_ptr(16u);
                bh_noc_async_write(addr, bh_dram_noc_addr(&dst, row, 0u), V41_DRAFT_PACKET * 4u);
                bh_noc_write_barrier();
                bh_cb_pop_front(16u, 1u);
            }
        }
        return;
    }

    // Compute: draft attention / seed scoring & normalization.
    bh_compute_init(bh_risc_id());
    const uint32_t tasks = bh_get_arg_u32(0u);
    bh_compute_hw_startup(0u, 1u, 16u);
    bh_copy_init(0u);
    for (uint32_t t = 0; t < tasks; ++t) {
        bh_cb_wait_front(0u, 1u);
        bh_tile_regs_acquire();
        bh_copy_tile(0u, 0u, 0u);
        bh_sfpu_exp_tile(0u);
        bh_tile_regs_commit();
        bh_cb_reserve_back(16u, 1u);
        bh_tile_regs_wait();
        bh_pack_tile(0u, 16u);
        bh_tile_regs_release();
        bh_cb_pop_front(0u, 1u);
        bh_cb_push_back(16u, 1u);
    }
}
