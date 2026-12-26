// DeepSeek V4.1 direct 800Gb/s fabric, fork, copy, host DMA, and column gather kernels.
#include "bh_fabric.h"
#include "bh_ring.h"

#define V41_DIRECT_LANES 2u
#define V41_DIRECT_TOGETHER 2u
#define V41_DIRECT_PACKET (V41_DIRECT_TOGETHER * 2048u)

#define V41_BOARD_CARDS 2u
#define V41_BOARD_LANES 2u
#define V41_BOARD_KINDS 16u
#define V41_BOARD_LISTED (((1u + V41_BOARD_KINDS + V41_BOARD_CARDS + 15u) / 16u) * 16u)

enum {
    V41_BOARD_RECORD = 0,
    V41_BOARD_BEGUN = 16,
    V41_BOARD_COME = 17,
    V41_BOARD_EXPECTED = V41_BOARD_COME + V41_BOARD_CARDS,
    V41_BOARD_READY = 21,
    V41_BOARD_TAKEN = 22,
    V41_BOARD_LIST = 32,
    V41_BOARD_THERE = 32,
    V41_BOARD_USED = V41_BOARD_THERE + 2u * V41_BOARD_KINDS * V41_BOARD_LANES
};

enum {
    V41_FAULT_LATE = 1u,
    V41_FAULT_TWICE = 2u,
    V41_FAULT_TOLD = 3u,
    V41_FAULT_NO_LIST = 4u,
    V41_FAULT_OTHER_LIST = 5u
};

#define V41_BOARD_MARK 0x10001u

// ---- Shared helpers ----

static void u64_divmod_u32(uint64_t n, uint32_t d, uint32_t *q_out, uint32_t *r_out) {
    uint64_t q = 0u, rem = 0u;
    for (int i = 63; i >= 0; --i) {
        rem = (rem << 1) | ((n >> i) & 1u);
        if (rem >= d) {
            rem -= d;
            q |= (1ULL << i);
        }
    }
    *q_out = (uint32_t)q;
    *r_out = (uint32_t)rem;
}

static inline uint32_t fp_bf16_bits(uint32_t a) {
    if ((a & 0x7FFFFFFFu) > 0x7F800000u) return (a >> 16) | 64u;
    return (a + 0x7FFFu + ((a >> 16) & 1u)) >> 16;
}

// ---- Direct board / wire helpers ----

typedef struct {
    uint32_t piece, buffer, page, each, first, row;
} v41_place_t;

typedef struct {
    v41_place_t at;
    uint32_t row, k;
} v41_pieces_t;

static inline void v41_pieces_fold(v41_pieces_t *p) {
    while (p->k >= p->at.each) {
        p->k -= p->at.each;
        ++p->row;
    }
}

static inline v41_pieces_t v41_pieces_init(v41_place_t at, uint32_t lane) {
    v41_pieces_t p = {at, at.row, lane};
    v41_pieces_fold(&p);
    return p;
}

static inline uint64_t v41_pieces_next(v41_pieces_t *p, uint32_t noc) {
    const bh_dram_accessor_t mem = bh_dram_init(p->at.buffer, p->at.page);
    const uint64_t addr = bh_dram_noc_addr_on(noc, &mem, p->row, p->at.first + p->k * p->at.piece);
    p->k += V41_DIRECT_LANES;
    v41_pieces_fold(p);
    return addr;
}

static inline uint32_t v41_direct_packets(uint32_t pieces, uint32_t lane) {
    return pieces > lane ? (pieces - lane + V41_DIRECT_LANES * V41_DIRECT_TOGETHER - 1u) /
                               (V41_DIRECT_LANES * V41_DIRECT_TOGETHER)
                         : 0u;
}

static uint32_t v41_wait_until(uint32_t addr, uint32_t expect, bool eq, uint32_t limit) {
    bh_invalidate_l1();
    const uint32_t cur0 = *bh_l1(addr);
    if (eq ? (cur0 == expect) : (cur0 != expect)) return 0u;
    uint32_t last = bh_clock();
    uint64_t waited = 0u;
    while ((waited >> 20) < limit) {
        bh_invalidate_l1();
        const uint32_t cur = *bh_l1(addr);
        if (eq ? (cur == expect) : (cur != expect)) break;
        const uint32_t now = bh_clock();
        waited += now - last;
        last = now;
    }
    return (uint32_t)(waited >> 20);
}

static void v41_board_fault(uint32_t at, uint32_t records, uint32_t who, uint32_t what, uint32_t kind, uint32_t lane,
                            uint32_t there, uint32_t used, uint32_t waited, uint32_t card) {
    BH_L1_PTR w = bh_l1(at) + V41_BOARD_RECORD;
    w[1] = kind;
    w[2] = lane;
    w[3] = there;
    w[4] = used;
    w[5] = waited;
    w[6] = card;
    for (uint32_t i = 7u; i < 16u; ++i) w[i] = 0u;
    w[0] = what;
    bh_settle(at + 4u * V41_BOARD_RECORD);
    bh_noc_async_write(at + 4u * V41_BOARD_RECORD, bh_dram_bank_addr(bh_noc_index(), 0u, records + 64u * who), 64u);
    bh_noc_write_barrier();
}

static bh_fabric_conn_t v41_fabric_from_args(uint32_t arg_idx, uint32_t scratch_cb, uint32_t hdr_cb) {
    bh_fabric_conn_t c;
    c.router_x = bh_get_arg_u32(arg_idx + 0u);
    c.router_y = bh_get_arg_u32(arg_idx + 1u);
    c.buffer = bh_get_arg_u32(arg_idx + 2u);
    c.num_slots = bh_get_arg_u32(arg_idx + 3u);
    c.slot_bytes = bh_get_arg_u32(arg_idx + 4u);
    c.handshake = bh_get_arg_u32(arg_idx + 5u);
    c.info = bh_get_arg_u32(arg_idx + 6u);
    c.cursor = bh_get_arg_u32(arg_idx + 7u);
    c.credit_stream = bh_get_arg_u32(arg_idx + 8u);
    const uint32_t sc = bh_cb_write_ptr(scratch_cb);
    c.read_counter = sc;
    c.teardown = sc + 16u;
    c.scratch = sc + 32u;
    c.header = bh_cb_write_ptr(hdr_cb);
    c.packets = 0u;
    c.slot = 0u;
    return c;
}

static uint32_t v41_look_up_list(uint32_t board, uint32_t records, uint32_t limit, uint32_t waiter_x, uint32_t waiter_y,
                                 uint32_t lane, uint32_t kind, uint32_t card) {
    BH_L1_PTR word = bh_l1(board);
    const uint32_t come_addr = board + 4u * (V41_BOARD_COME + card);
    const uint32_t waited = v41_wait_until(come_addr, word[V41_BOARD_BEGUN], true, limit);
    const uint32_t list = V41_BOARD_LIST + card * V41_BOARD_LISTED;
    const bool there = word[V41_BOARD_COME + card] == word[V41_BOARD_BEGUN];
    if (there && word[list] == word[V41_BOARD_EXPECTED + card]) return word[list + 1u + kind];
    v41_board_fault(board, records, 1u + lane, there ? V41_FAULT_OTHER_LIST : V41_FAULT_NO_LIST, kind, lane,
                    word[V41_BOARD_COME + card], word[V41_BOARD_BEGUN], waited, card);
    bh_noc_async_write_inline_dw(bh_noc_addr(waiter_x, waiter_y, board + 4u * V41_BOARD_RECORD), V41_FAULT_NO_LIST);
    bh_noc_write_barrier();
    return 0u;
}

// ---- Entry 1: v41_direct_send_main ----

void v41_direct_send_main(void) {
    bh_mover_init(bh_risc_id());

    // Arg 0..10: lane, waiter_x, waiter_y, board, records, limit, away, many, fabric[9], ...
    const uint32_t lane = bh_get_arg_u32(0);
    const uint32_t waiter_x = bh_get_arg_u32(1), waiter_y = bh_get_arg_u32(2);
    const uint32_t board = bh_get_arg_u32(3), records = bh_get_arg_u32(4), limit = bh_get_arg_u32(5);
    const uint32_t many = bh_get_arg_u32(6);
    const uint32_t seats = 4u;
    const uint32_t cb = 0u, headers = 1u, scratch_cb = 2u;
    const uint32_t words_per_transfer = 17u;
    const uint32_t first_arg = 16u;

    // Table exchange mode when many == 0xFFFFFFFFu (v41_direct_table.cpp).
    if (many == 0xFFFFFFFFu) {
        const uint32_t page = bh_get_arg_u32(1), bytes = bh_get_arg_u32(2);
        const uint32_t card = bh_get_arg_u32(4), peer_x = bh_get_arg_u32(5), peer_y = bh_get_arg_u32(6);
        const uint32_t room = bh_cb_write_ptr(cb);
        bh_noc_async_read(bh_dram_bank_addr(bh_noc_index(), 0u, page), room, bytes);
        bh_fabric_conn_t router = v41_fabric_from_args(7u, scratch_cb, headers);
        bh_fabric_open(&router);
        const uint32_t cards = bh_get_arg_u32(16u);
        const uint64_t list_addr = bh_noc_addr(peer_x, peer_y, board + 4u * (V41_BOARD_LIST + card * V41_BOARD_LISTED));
        const uint64_t come_addr = bh_noc_addr(peer_x, peer_y, board + 4u * (V41_BOARD_COME + card));
        bh_noc_read_barrier();
        BH_L1_PTR bw = bh_l1(board);
        BH_L1_PTR rw = bh_l1(room);
        for (uint32_t i = 0; i < V41_BOARD_CARDS; ++i) bw[V41_BOARD_EXPECTED + i] = rw[1u + V41_BOARD_KINDS + i];
        bw[V41_BOARD_BEGUN] = bw[V41_BOARD_BEGUN] + 1u;
        for (uint32_t i = 0; i < cards; ++i) {
            const uint32_t hops = bh_get_arg_u32(17u + i);
            bh_fabric_write_inc_async(&router, bh_fabric_route(hops), room, list_addr, bytes, come_addr, 1u);
            bh_noc_writes_flushed();
        }
        bh_fabric_close(&router);
        return;
    }

    // Reader RISC (NCRISC = 1) reads from local GDDR into CB 0; sender RISC (BRISC = 0) pushes over EDM fabric.
    if (bh_risc_id() == BH_RISC_NCRISC) {
        BH_L1_PTR word = bh_l1(board);
        for (uint32_t i = 0, t = first_arg; i < many; ++i, t += words_per_transfer) {
            const uint32_t makers = bh_get_arg_u32(t + 16u);
            if (makers) {
                do bh_invalidate_l1();
                while (word[V41_BOARD_READY] - word[V41_BOARD_TAKEN] < makers);
                word[V41_BOARD_TAKEN] = word[V41_BOARD_TAKEN] + makers;
            }
            const v41_place_t from = {
                bh_get_arg_u32(t + 0u), bh_get_arg_u32(t + 2u), bh_get_arg_u32(t + 3u),
                bh_get_arg_u32(t + 4u), bh_get_arg_u32(t + 5u), bh_get_arg_u32(t + 6u),
            };
            const uint32_t pieces = bh_get_arg_u32(t + 1u);
            const uint32_t all = v41_direct_packets(pieces, lane);
            const uint32_t end = bh_cbs[cb].limit;
            uint32_t room = bh_cb_write_ptr(cb), p_idx = lane;
            v41_pieces_t src = v41_pieces_init(from, lane);
            for (uint32_t there = 0, asked = 0; there < all; ++there) {
                for (; asked < all && asked < there + seats; ++asked) {
                    bh_cb_reserve_back(cb, V41_DIRECT_TOGETHER * (asked - there + 1u));
                    bh_noc_read_set_trid((asked % seats) + 1u);
                    for (uint32_t k = 0; k < V41_DIRECT_TOGETHER && p_idx < pieces; ++k, p_idx += V41_DIRECT_LANES)
                        bh_noc_async_read(v41_pieces_next(&src, bh_noc_index()), room + k * from.piece, from.piece);
                    room += V41_DIRECT_PACKET;
                    if (room >= end) room -= seats * V41_DIRECT_PACKET;
                }
                bh_noc_read_barrier_trid((there % seats) + 1u);
                bh_cb_push_back(cb, V41_DIRECT_TOGETHER);
            }
            bh_noc_read_set_trid(0u);
        }
        return;
    }

    bh_fabric_conn_t router = v41_fabric_from_args(7u, scratch_cb, headers);
    bh_noc_async_read(bh_noc_addr(waiter_x, waiter_y, board + 4u * V41_BOARD_RECORD),
                      board + 4u * V41_BOARD_RECORD, 16u);
    bh_fabric_open(&router);
    bh_noc_read_barrier();

    for (uint32_t i = 0, t = first_arg; i < many; ++i, t += words_per_transfer) {
        const uint32_t piece = bh_get_arg_u32(t + 0u), pieces = bh_get_arg_u32(t + 1u);
        const uint32_t to_arg = bh_get_arg_u32(t + 7u), kind = bh_get_arg_u32(t + 12u);
        const uint32_t card = bh_get_arg_u32(t + 13u), hops = bh_get_arg_u32(t + 14u);
        const uint64_t flag = bh_noc_addr(waiter_x, waiter_y, board + 4u * (V41_BOARD_THERE + kind * V41_BOARD_LANES + lane));
        const uint32_t route = bh_fabric_route(hops);
        uint32_t to = 0u;
        if (!bh_l1(board)[V41_BOARD_RECORD])
            to = to_arg ? to_arg : v41_look_up_list(board, records, limit, waiter_x, waiter_y, lane, kind, card);
        if (to) {
            if (pieces <= lane) {
                bh_fabric_atomic_inc_async(&router, route, flag, 1u);
            } else {
                const v41_place_t dst_place = {
                    piece, to, bh_get_arg_u32(t + 8u), bh_get_arg_u32(t + 9u),
                    bh_get_arg_u32(t + 10u), bh_get_arg_u32(t + 11u),
                };
                v41_pieces_t dst = v41_pieces_init(dst_place, lane);
                for (uint32_t p = lane; p < pieces; p += V41_DIRECT_LANES * V41_DIRECT_TOGETHER) {
                    const uint64_t a = v41_pieces_next(&dst, BH_FABRIC_ROUTER_NOC);
                    const bool has_b = p + V41_DIRECT_LANES < pieces;
                    const uint64_t b = has_b ? v41_pieces_next(&dst, BH_FABRIC_ROUTER_NOC) : 0u;
                    const bool last = !(p + V41_DIRECT_LANES * V41_DIRECT_TOGETHER < pieces);
                    bh_cb_wait_front(cb, V41_DIRECT_TOGETHER);
                    const uint32_t src_addr = bh_cb_read_ptr(cb);
                    if (has_b) {
                        bh_fabric_write_async(&router, route, src_addr, a, piece);
                        if (last) bh_fabric_write_inc_async(&router, route, src_addr + piece, b, piece, flag, 1u);
                        else bh_fabric_write_async(&router, route, src_addr + piece, b, piece);
                    } else if (last) {
                        bh_fabric_write_inc_async(&router, route, src_addr, a, piece, flag, 1u);
                    } else {
                        bh_fabric_write_async(&router, route, src_addr, a, piece);
                    }
                    bh_noc_writes_flushed();
                    bh_cb_pop_front(cb, V41_DIRECT_TOGETHER);
                }
            }
        } else {
            for (uint32_t n = v41_direct_packets(pieces, lane); n; --n) {
                bh_cb_wait_front(cb, V41_DIRECT_TOGETHER);
                bh_cb_pop_front(cb, V41_DIRECT_TOGETHER);
            }
            bh_fabric_atomic_inc_async(&router, route, flag, V41_BOARD_MARK);
        }
        bh_noc_writes_flushed();
    }
    bh_fabric_close(&router);
}

// ---- Entry 2: v41_direct_recv_main ----

void v41_direct_recv_main(void) {
    bh_mover_init(bh_risc_id());
    const uint32_t board = bh_get_arg_u32(0), records = bh_get_arg_u32(1);
    const uint32_t limit = bh_get_arg_u32(2), wait_many = bh_get_arg_u32(3);
    const uint32_t tell_dims = bh_get_arg_u32(4);

    BH_L1_PTR w = bh_l1(board);
    bh_invalidate_l1();
    for (uint32_t i = 0; i < wait_many && !w[V41_BOARD_RECORD]; ++i) {
        const uint32_t kind = bh_get_arg_u32(5u + i);
        for (uint32_t lane = 0; lane < V41_BOARD_LANES && !w[V41_BOARD_RECORD]; ++lane) {
            const uint32_t there_off = V41_BOARD_THERE + kind * V41_BOARD_LANES + lane;
            const uint32_t used_off = V41_BOARD_USED + kind * V41_BOARD_LANES + lane;
            const uint32_t waited = v41_wait_until(board + 4u * there_off, w[used_off], false, limit);
            const uint32_t there_val = w[there_off], used_val = w[used_off];
            const uint32_t delta = there_val - used_val;
            if (delta == 1u) {
                w[used_off] = used_val + 1u;
            } else {
                const uint32_t what = !delta ? V41_FAULT_LATE : (delta >> 16) ? V41_FAULT_TOLD : V41_FAULT_TWICE;
                v41_board_fault(board, records, 0u, what, kind, lane, there_val, used_val, waited, 0u);
            }
        }
    }
    if (tell_dims) {
        const uint32_t wide = tell_dims & 0xFFu, high = (tell_dims >> 8) & 0xFFu;
        const uint32_t flag = bh_semaphore_addr(0);
        bh_tell_all(0u, (high - 1u) * BH_WIDE + (wide - 1u), flag, 1u, wide * high - 1u);
        bh_noc_write_barrier();
    }
}

// ---- Entry 3: v41_copy_main ----

static void v41_copy_step_read(const bh_dram_accessor_t *src, uint32_t src_page, uint32_t block, bool same_page,
                               uint32_t k, uint32_t l1_base, uint32_t *spg, uint32_t *soff) {
    uint32_t l1 = l1_base;
    if (same_page) {
        for (uint32_t j = 0; j < k; ++j) {
            bh_noc_async_read(bh_dram_noc_addr(src, (*spg)++, 0u), l1, block);
            l1 += block;
        }
        return;
    }
    while (k) {
        uint32_t run = 1u, bytes = block;
        while (run < k && *soff + bytes + block <= src_page && bytes + block <= 4096u) {
            ++run;
            bytes += block;
        }
        bh_noc_async_read(bh_dram_noc_addr(src, *spg, *soff), l1, bytes);
        *soff += bytes;
        if (*soff == src_page) {
            *soff = 0u;
            ++(*spg);
        }
        l1 += bytes;
        k -= run;
    }
}

static void v41_copy_step_write(const bh_dram_accessor_t *dst, uint32_t dst_page, uint32_t out_bytes, bool same_page,
                                uint32_t k, uint32_t l1_base, uint32_t *dpg, uint32_t *doff) {
    uint32_t l1 = l1_base;
    if (same_page) {
        for (uint32_t j = 0; j < k; ++j) {
            bh_noc_async_write(l1, bh_dram_noc_addr(dst, (*dpg)++, 0u), out_bytes);
            l1 += out_bytes;
        }
        return;
    }
    while (k) {
        uint32_t run = 1u, bytes = out_bytes;
        while (run < k && *doff + bytes + out_bytes <= dst_page && bytes + out_bytes <= 4096u) {
            ++run;
            bytes += out_bytes;
        }
        bh_noc_async_write(l1, bh_dram_noc_addr(dst, *dpg, *doff), bytes);
        *doff += bytes;
        if (*doff == dst_page) {
            *doff = 0u;
            ++(*dpg);
        }
        l1 += bytes;
        k -= run;
    }
}

void v41_copy_main(void) {
    bh_mover_init(bh_risc_id());
    const uint32_t src_page = bh_graph_arg(2), dst_page = bh_graph_arg(3);
    const uint32_t block = bh_graph_arg(4), convert = bh_graph_arg(5);
    const uint32_t slot_bytes = bh_graph_arg(6) ? bh_graph_arg(6) : block;
    const uint32_t first = bh_graph_first(), stride = bh_graph_stride(), tasks = bh_graph_tasks();
    if (first >= tasks) return;

    const bh_dram_accessor_t src = bh_graph_mem(0, src_page);
    const bh_dram_accessor_t dst = bh_graph_mem(1, dst_page);
    const uint32_t out_bytes = convert ? (block >> 1) : block;
    const uint32_t batch_cap = (slot_bytes >= block) ? (slot_bytes / block) : 1u;

    const uint32_t base_q = tasks / stride;
    const uint32_t rem = tasks - base_q * stride;
    const uint32_t beg = first * base_q + (first < rem ? first : rem);
    const uint32_t cnt = base_q + (first < rem ? 1u : 0u);
    if (!cnt) return;
    const uint32_t end = beg + cnt;

    uint32_t spg = 0u, soff = 0u, dpg = 0u, doff = 0u;
    u64_divmod_u32((uint64_t)beg * block, src_page, &spg, &soff);
    u64_divmod_u32((uint64_t)beg * out_bytes, dst_page, &dpg, &doff);

    const uint32_t buf0 = bh_cb_write_ptr(bh_noc_index());
    const bool use_pingpong = cnt > batch_cap;
    const uint32_t buf1 = use_pingpong ? (buf0 + batch_cap * block) : buf0;
    const bool same_page = (src_page == block) && (dst_page == out_bytes);
    uint32_t w_dpg = dpg, w_doff = doff, cur_slot = 0u, done_batches = 0u;

    if (!convert && use_pingpong) {
        uint32_t i = beg;
        uint32_t k0 = (end - i < batch_cap) ? (end - i) : batch_cap;
        uint32_t l1_cur = buf0;
        v41_copy_step_read(&src, src_page, block, same_page, k0, l1_cur, &spg, &soff);
        i += k0;
        while (k0) {
            bh_noc_read_barrier();
            if (done_batches >= 1u) bh_noc_writes_flushed();
            const uint32_t k_next = (i < end) ? ((end - i < batch_cap) ? (end - i) : batch_cap) : 0u;
            const uint32_t l1_next = cur_slot ? buf0 : buf1;
            if (k_next) {
                v41_copy_step_read(&src, src_page, block, same_page, k_next, l1_next, &spg, &soff);
                i += k_next;
            }
            v41_copy_step_write(&dst, dst_page, out_bytes, same_page, k0, l1_cur, &w_dpg, &w_doff);
            k0 = k_next;
            l1_cur = l1_next;
            cur_slot ^= 1u;
            ++done_batches;
        }
        bh_noc_write_barrier();
    } else {
        for (uint32_t i = beg; i < end;) {
            const uint32_t k = (end - i < batch_cap) ? (end - i) : batch_cap;
            const uint32_t l1_base = cur_slot ? buf1 : buf0;
            BH_L1_PTR slot_ptr = bh_l1(l1_base);
            if (done_batches >= 2u) bh_noc_writes_flushed();
            v41_copy_step_read(&src, src_page, block, same_page, k, l1_base, &spg, &soff);
            bh_noc_read_barrier();
            if (convert) {
                const uint32_t n_words = (k * block) >> 3;
                for (uint32_t j = 0; j < n_words; ++j)
                    slot_ptr[j] = fp_bf16_bits(slot_ptr[2u * j]) | (fp_bf16_bits(slot_ptr[2u * j + 1u]) << 16);
                bh_settle(l1_base + (n_words ? (n_words - 1u) * 4u : 0u));
            }
            v41_copy_step_write(&dst, dst_page, out_bytes, same_page, k, l1_base, &w_dpg, &w_doff);
            i += k;
            cur_slot ^= 1u;
            ++done_batches;
        }
        bh_noc_write_barrier();
    }
}

// ---- Entry 4: v41_fork_main ----

void v41_fork_main(void) {
    bh_mover_init(bh_risc_id());
    const bh_dram_accessor_t plan = bh_graph_mem(0, 64u);
    const uint32_t n = bh_graph_arg(2), branches = bh_graph_arg(3);
    const uint32_t info = bh_cb_write_ptr(bh_noc_index());
    const uint32_t slots = info + 64u;
    const uint32_t row = slots + 128u;

    bh_noc_async_read(bh_dram_noc_addr(&plan, 0u, 0u), slots, 64u);
    bh_noc_async_read(bh_dram_noc_addr(&plan, 1u, 0u), slots + 64u, 64u);
    bh_noc_read_barrier();

    BH_L1_PTR info_w = bh_l1(info);
    BH_L1_PTR slots_w = bh_l1(slots);
    for (uint32_t i = 0; i < n; ++i) {
        bh_noc_async_read(bh_dram_noc_addr(&plan, 2u + i, 0u), info, 64u);
        bh_noc_read_barrier();
        const uint32_t bytes = info_w[1], stride = info_w[2], pages = info_w[3];
        const bh_dram_accessor_t memory = bh_dram_init(info_w[0], bytes);
        for (uint32_t t = bh_graph_first(); t < branches * pages; t += bh_graph_stride()) {
            const uint32_t offset = t % pages;
            bh_noc_async_read(bh_dram_noc_addr(&memory, slots_w[0] * stride + offset, 0u), row, bytes);
            bh_noc_read_barrier();
            bh_noc_async_write(row, bh_dram_noc_addr(&memory, slots_w[1u + t / pages] * stride + offset, 0u), bytes);
            bh_noc_write_barrier();
        }
    }
}

// ---- Entry 5: v41_host_main ----

// H2D receiver socket state in L1 (mirrors TT-Metal receiver socket config layout).
typedef struct {
    uint32_t is_h2d;
    uint32_t fifo_total_size;
    uint32_t bytes_sent_addr;
    uint32_t bytes_acked;
    uint32_t data_addr_lo;
    uint32_t data_addr_hi;
    uint32_t pcie_xy_enc;
    uint32_t bytes_acked_remote_lo;
} v41_h2d_socket_t;

static inline uint64_t v41_pcie_noc_addr(uint32_t xy_enc, uint32_t hi, uint32_t lo) {
    return ((uint64_t)xy_enc << BH_NOC_COORD_SHIFT) | ((uint64_t)(hi & BH_NOC_MID_MASK) << 32) | lo;
}

void v41_host_main(void) {
    bh_mover_init(bh_risc_id());
    const uint32_t mode = bh_graph_arg(5);
    const uint32_t row = (bh_cb_write_ptr(bh_noc_index()) + 63u) & ~63u;
    BH_L1_PTR rw = bh_l1(row);

    if (mode == 1u) {
        // Grid gather from PCIe segments: requests = (segment, offset, bytes).
        const uint32_t segments = bh_graph_arg(3), pitch = bh_graph_arg(4);
        const bh_dram_accessor_t pages = bh_graph_mem(0, 64u);
        const bh_dram_accessor_t requests = bh_graph_mem(1, 64u);
        const bh_dram_accessor_t out = bh_graph_mem(2, pitch);
        const uint32_t dst = row + 64u;
        for (uint32_t i = bh_graph_first(); i < bh_graph_tasks(); i += bh_graph_stride()) {
            bh_noc_async_read(bh_dram_noc_addr(&requests, i, 0u), row, 64u);
            bh_noc_read_barrier();
            const uint32_t segment = rw[0], offset = rw[1], bytes = rw[2];
            if (segment >= segments || bytes > pitch) continue;
            bh_noc_async_read(bh_dram_noc_addr(&pages, segment, 0u), row, 64u);
            bh_noc_read_barrier();
            const uint32_t seg_len = rw[3];
            if (bytes > seg_len || offset > seg_len - bytes || ((offset | bytes) & 63u)) continue;
            const uint32_t lo = rw[0] + offset;
            const uint32_t hi = rw[1] + (lo < rw[0] ? 1u : 0u);
            bh_noc_async_read(v41_pcie_noc_addr(rw[2], hi, lo), dst, bytes);
            bh_noc_read_barrier();
            bh_noc_async_write(dst, bh_dram_noc_addr(&out, i, 0u), bytes);
            bh_noc_write_barrier();
        }
        return;
    }

    // Core (0,0) H2D segment publication / release.
    const bh_dram_accessor_t configs = bh_graph_mem(0, 64u);
    const bh_dram_accessor_t status = bh_graph_mem(1, 64u);
    const bh_dram_accessor_t pages = bh_graph_mem(2, 64u);
    const uint32_t count = bh_graph_arg(3);
    const bool release = bh_graph_arg(4) != 0u;
    uint32_t i = 0u;
    for (; i < count; ++i) {
        bh_noc_async_read(bh_dram_noc_addr(&configs, i, 0u), row, 64u);
        bh_noc_read_barrier();
        const uint32_t length = rw[1];
        const volatile v41_h2d_socket_t *s = (const volatile v41_h2d_socket_t *)(uintptr_t)rw[0];
        const uint32_t sent = *bh_l1(s->bytes_sent_addr);
        if (!s->is_h2d || s->fifo_total_size != length) break;
        if (release) {
            if (!sent) break;
            const uint32_t outstanding = sent - s->bytes_acked, page = rw[2];
            if (!outstanding || sent > length || outstanding > length || (outstanding % page)) continue;
            ((volatile v41_h2d_socket_t *)(uintptr_t)rw[0])->bytes_acked = s->bytes_acked + outstanding;
            continue;
        }
        if (sent != length || s->bytes_acked || (s->data_addr_lo & 63u)) break;
        rw[0] = s->data_addr_lo;
        rw[1] = s->data_addr_hi;
        rw[2] = s->pcie_xy_enc;
        rw[3] = length;
        bh_settle(row + 12u);
        bh_noc_async_write(row, bh_dram_noc_addr(&pages, i, 0u), 64u);
        bh_noc_write_barrier();
    }
    if (release) {
        bh_noc_write_barrier();
        return;
    }
    for (uint32_t w = 0; w < 16u; ++w) rw[w] = 0u;
    rw[0] = i;
    bh_settle(row);
    bh_noc_async_write(row, bh_dram_noc_addr(&status, 0u, 0u), 64u);
    bh_noc_write_barrier();
}

// ---- Entry 6: v41_columns_main ----

void v41_columns_main(void) {
    bh_mover_init(bh_risc_id());
    const uint32_t a = bh_graph_arg(4), b = bh_graph_arg(5), other = bh_graph_arg(6);
    const bool before = bh_graph_arg(7) != 0u;
    const uint32_t pitch = bh_graph_arg(8), width = a + b + other;
    const bool direct_return = bh_graph_arg(9) != 0u;
    const bh_dram_accessor_t hub = bh_graph_mem(0, a);
    const bh_dram_accessor_t leaf = bh_graph_mem(1, 2048u);
    const bh_dram_accessor_t remote = bh_graph_mem(2, 2048u);
    const bh_dram_accessor_t dst = bh_graph_mem(other ? 3u : 2u, pitch);
    const uint32_t base_buf = bh_cb_write_ptr(bh_noc_index());
    const uint32_t first = bh_graph_first(), stride = bh_graph_stride(), limit = bh_graph_tasks();
    if (first >= limit) return;

    const uint32_t off0 = first * 1024u;
    uint32_t r = off0 / width, col = off0 % width;
    uint32_t dst_pg = off0 / pitch, dst_off = off0 % pitch;
    const uint32_t step = stride * 1024u;
    const uint32_t step_r = step / width, step_col = step % width;
    const uint32_t step_pg = step / pitch, step_off = step % pitch;

    uint32_t t = first, slot = 0u;
    bool prev_wr = false;
    while (t < limit) {
        uint64_t src_q[8], dst_q[8];
        uint32_t cnt = 0u;
        while (cnt < 8u && t < limit) {
            const uint32_t local = col - (before ? other : 0u);
            bool skip = false;
            uint64_t src = 0u;
            if (local < a) {
                if (direct_return) skip = true;
                else src = bh_dram_noc_addr(&hub, r, local);
            } else if (local < a + b) {
                const uint32_t idx = r * b + local - a;
                src = bh_dram_noc_addr(&leaf, idx >> 11, idx & 2047u);
            } else {
                const uint32_t idx = r * other + col - (before ? 0u : a + b);
                src = bh_dram_noc_addr(&remote, idx >> 11, idx & 2047u);
            }
            if (!skip) {
                src_q[cnt] = src;
                dst_q[cnt] = bh_dram_noc_addr(&dst, dst_pg, dst_off);
                ++cnt;
            }
            t += stride;
            col += step_col;
            r += step_r;
            if (col >= width) {
                col -= width;
                ++r;
            }
            dst_off += step_off;
            dst_pg += step_pg;
            if (dst_off >= pitch) {
                dst_off -= pitch;
                ++dst_pg;
            }
        }
        if (!cnt) break;
        const uint32_t cur = base_buf + slot * 8192u;
        for (uint32_t k = 0; k < cnt; ++k) bh_noc_async_read(src_q[k], cur + k * 1024u, 1024u);
        bh_noc_read_barrier();
        if (prev_wr) bh_noc_write_barrier();
        for (uint32_t k = 0; k < cnt; ++k) bh_noc_async_write(cur + k * 1024u, dst_q[k], 1024u);
        prev_wr = true;
        slot ^= 1u;
    }
    if (prev_wr) bh_noc_write_barrier();
}
