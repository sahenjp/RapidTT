// All-reduce over cards on the Ethernet fabric, host mailbox, letters to weight senders and lending of KV pages.
// Condensed port of nn_wire*, nn_mail*, nn_letter.cpp and nn_lend.cpp.
#include "bh_compute.h"
#include "bh_fabric.h"
#include "bh_ring.h"

// ---- Sum over cards ----
// Core i takes tiles i, i + CORES, ... Each card sends its tiles to the same core of all others, into slot `card` of
// their room, and counts their semaphore up. CB_ROOM holds cards x tiles-per-core pages.
enum { W_SOURCE, W_TARGET, W_TILES, W_CORES, W_CARDS, W_ME, W_CONN, W_HOPS };  // HOPS: one per card, links away
enum { WCB_ROOM = 0, WCB_SUM = 16 };
enum { SEM_WIRE_ARRIVED = 0 };

static uint32_t wire_each(void) {
    const uint32_t tiles = bh_get_common_arg_u32(W_TILES), cores = bh_get_common_arg_u32(W_CORES);
    return (tiles + cores - 1) / cores;
}
static uint32_t wire_mine(uint32_t me) {
    const uint32_t tiles = bh_get_common_arg_u32(W_TILES), cores = bh_get_common_arg_u32(W_CORES);
    return me < tiles ? (tiles - me + cores - 1) / cores : 0;
}

// The connection to the router, written by the host as the words of a bh_fabric_conn_t.
static void load_connection(uint32_t address, bh_fabric_conn_t *c) {
    BH_L1_PTR w = bh_l1(address);
    *c = (bh_fabric_conn_t){.router_x = w[0], .router_y = w[1], .buffer = w[2], .num_slots = w[3], .slot_bytes = w[4],
                            .handshake = w[5], .info = w[6], .cursor = w[7], .credit_stream = w[8],
                            .read_counter = w[9], .teardown = w[10], .scratch = w[11], .header = w[12]};
}

void nn_wire_send_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t me = bh_me(), cards = bh_get_common_arg_u32(W_CARDS), card = bh_get_common_arg_u32(W_ME),
                   each = wire_each(), mine = wire_mine(me), bytes = bh_cb_page_bytes(WCB_ROOM);
    const bh_dram_accessor_t source = bh_dram_init(bh_get_common_arg_u32(W_SOURCE), bytes);
    const uint32_t room = bh_cb_write_ptr(WCB_ROOM), own = room + card * each * bytes;
    for (uint32_t i = 0; i < mine; ++i) bh_dram_read_page(&source, me + i * bh_get_common_arg_u32(W_CORES), own + i * bytes);
    bh_noc_read_barrier();
    if (mine) bh_tell(me, bh_semaphore_addr(SEM_WIRE_ARRIVED), 1);  // Own tiles count like a card's.

    bh_fabric_conn_t c;
    load_connection(bh_get_arg_u32(0), &c);
    bh_fabric_open(&c);
    const uint64_t arrived = bh_noc_worker_addr(bh_logical_x(), bh_logical_y(), bh_semaphore_addr(SEM_WIRE_ARRIVED));
    for (uint32_t to = 0; to < cards; ++to) {
        if (to == card) continue;
        const uint32_t route = bh_fabric_route(bh_get_common_arg_u32(W_HOPS + to));
        for (uint32_t i = 0; i < mine; ++i)
            bh_fabric_write_inc_async(&c, route, own + i * bytes,
                                      bh_noc_worker_addr(bh_logical_x(), bh_logical_y(), own + i * bytes), bytes,
                                      arrived, 1);
    }
    bh_noc_writes_flushed();
    bh_fabric_close(&c);
    bh_noc_atomic_barrier();
}

// Waits for all cards, hands the room to the adder and writes the sums.
void nn_wire_recv_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t me = bh_me(), cards = bh_get_common_arg_u32(W_CARDS), each = wire_each(), mine = wire_mine(me);
    if (!mine) return;
    bh_until(bh_semaphore_addr(SEM_WIRE_ARRIVED), (cards - 1) * mine + 1);
    bh_cb_reserve_back(WCB_ROOM, cards * each);
    bh_cb_push_back(WCB_ROOM, cards * each);
    const bh_dram_accessor_t target = bh_dram_init(bh_get_common_arg_u32(W_TARGET), bh_cb_page_bytes(WCB_SUM));
    for (uint32_t i = 0; i < mine; ++i) {
        bh_cb_wait_front(WCB_SUM, 1);
        bh_dram_write_page(&target, me + i * bh_get_common_arg_u32(W_CORES), bh_cb_read_ptr(WCB_SUM));
        bh_noc_write_barrier();
        bh_cb_pop_front(WCB_SUM, 1);
    }
}

void nn_wire_reduce_main(uint32_t risc) {
    bh_compute_init(risc);
    const uint32_t cards = bh_get_common_arg_u32(W_CARDS), each = wire_each(), mine = wire_mine(bh_me());
    if (!mine) return;
    bh_compute_hw_startup(WCB_ROOM, WCB_ROOM, WCB_SUM);
    bh_cb_wait_front(WCB_ROOM, cards * each);
    bh_copy_init(WCB_ROOM);
    for (uint32_t i = 0; i < mine; ++i) {
        bh_tile_regs_acquire();
        bh_copy_tile(WCB_ROOM, i, 0);
        for (uint32_t c = 1; c < cards; ++c) {
            bh_copy_tile(WCB_ROOM, c * each + i, 1);
            bh_sfpu_add_tile(0, 1, 0);
        }
        bh_tile_regs_commit();
        bh_tile_regs_wait();
        bh_cb_reserve_back(WCB_SUM, 1);
        bh_pack_tile(0, WCB_SUM);
        bh_tile_regs_release();
        bh_cb_push_back(WCB_SUM, 1);
    }
    bh_cb_pop_front(WCB_ROOM, cards * each);
}

// ---- Host mailbox ----
// Sends all pages of some tensors to host memory, then a line with the number of this program's letter.
enum { M_AREA, M_ANSWER, M_NUMBER, M_PCIE_XY, M_TENSORS, M_ROOM, M_LIST };  // LIST: {address, page bytes, pages}...
enum { MAIL_LINE = 64, MAIL_AT_WORD = 5 };                                    // Words 5, 6 of the area: host base

static uint64_t host_addr(uint32_t pcie_xy, uint32_t area, uint32_t offset) {
    BH_L1_PTR w = bh_l1(area) + MAIL_AT_WORD;
    const uint64_t at = ((uint64_t)w[1] << 32 | w[0]) + offset;
    return (uint64_t)pcie_xy << BH_NOC_COORD_SHIFT | at;
}

void nn_mail_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t room = bh_cb_write_ptr(0), capacity = bh_get_common_arg_u32(M_ROOM);
    uint64_t to = host_addr(bh_get_common_arg_u32(M_PCIE_XY), bh_get_common_arg_u32(M_AREA),
                            bh_get_common_arg_u32(M_ANSWER));
    for (uint32_t t = 0; t < bh_get_common_arg_u32(M_TENSORS); ++t) {
        const uint32_t size = bh_get_common_arg_u32(M_LIST + 3 * t + 1), pages = bh_get_common_arg_u32(M_LIST + 3 * t + 2);
        const bh_dram_accessor_t buffer = bh_dram_init(bh_get_common_arg_u32(M_LIST + 3 * t), size);
        for (uint32_t i = 0; i < pages;) {
            uint32_t bytes = 0;
            for (; i < pages && bytes + size <= capacity; ++i, bytes += size) bh_dram_read_page(&buffer, i, room + bytes);
            bh_noc_read_barrier();
            bh_noc_async_write(room, to, bytes);
            bh_noc_writes_flushed();
            to += bytes;
        }
    }
    BH_L1_PTR stamp = bh_l1(room);
    const uint32_t number = *bh_l1(bh_get_common_arg_u32(M_NUMBER));
    for (uint32_t i = 0; i < MAIL_LINE / 4; ++i) stamp[i] = number;
    bh_settle(room + MAIL_LINE - 4);
    bh_noc_write_barrier();  // The number must not overtake the pages.
    bh_noc_async_write(room, to, MAIL_LINE);
    bh_noc_write_barrier();
}

// ---- Letter ----
// Writes a letter to the L1 of 16 weight senders, once the earlier one has been read everywhere.
enum { T_LATER, T_TO, T_SENDERS, T_AFTER = T_SENDERS + 16, T_WORDS, T_LETTER };  // SENDERS: y << 16 | x

void nn_letter_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t start = bh_clock();
    while (bh_clock() - start < bh_get_common_arg_u32(T_LATER)) {}
    const uint32_t letter = bh_cb_write_ptr(31), words = bh_get_common_arg_u32(T_WORDS),
                   after = bh_get_common_arg_u32(T_AFTER);
    if (after) {
        // A nonzero word on each of the first 16 cores means all senders have read the previous letter.
        bool ready;
        do {
            for (uint32_t i = 0; i < 16; ++i) bh_noc_async_read(bh_core_addr(i, after & ~15u), letter + 16 * i, 16);
            bh_noc_read_barrier();
            ready = true;
            for (uint32_t i = 0; i < 16; ++i) ready &= *bh_l1(letter + 16 * i + (after & 15)) != 0;
        } while (!ready);
    }
    for (uint32_t i = 0; i < words; ++i) bh_l1(letter)[i] = bh_get_common_arg_u32(T_LETTER + i);
    bh_settle(letter + 4 * (words - 1));
    const uint32_t to = bh_get_common_arg_u32(T_TO);
    for (uint32_t i = 0; i < 16; ++i) {
        const uint32_t sender = bh_get_common_arg_u32(T_SENDERS + i);
        bh_noc_async_write(letter, bh_noc_addr(sender & 0xFFFF, sender >> 16, to), 4 * words);
    }
    bh_noc_writes_flushed();
}

// ---- Lending of KV pages ----
// Core 0 asks the cores that carry experts to leave the KV, waits for them, then all cores zero the new pages.
enum { D_BOX, D_PAGES, D_FIRST, D_COUNT, D_CORES, D_CARRIERS, D_POSTED, D_SLOTS, D_POST_BYTES, D_PARTS, D_CARRY_XY };
enum { LEND_BURST = BH_NOC_MAX_BURST };
enum { SEM_LEND_GO = 0 };

// Core i < D_CARRIERS carries; D_CARRY_XY has y << 16 | x of each. PARTS {address, page bytes} pairs follow.
static uint64_t carrier(uint32_t k, uint32_t address) {
    const uint32_t xy = bh_get_common_arg_u32(D_CARRY_XY + k);
    return bh_noc_addr(xy & 0xFFFF, xy >> 16, address);
}

void nn_lend_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t me = bh_me(), buffer = bh_cb_write_ptr(0), go = bh_semaphore_addr(SEM_LEND_GO),
                   first = bh_get_common_arg_u32(D_FIRST), count = bh_get_common_arg_u32(D_COUNT),
                   cores = bh_get_common_arg_u32(D_CORES), carriers = bh_get_common_arg_u32(D_CARRIERS);
    if (!me) {
        const uint32_t box = bh_get_common_arg_u32(D_BOX), posted = bh_get_common_arg_u32(D_POSTED);
        BH_L1_PTR said = bh_l1(buffer);  // {posts, -, -, done}, then the post
        bh_noc_async_read(carrier(0, box + posted), buffer, 16);
        bh_noc_read_barrier();
        const uint32_t n = said[0];
        said[4] = BH_CARRY_LEND;
        said[5] = bh_get_common_arg_u32(D_PAGES);
        bh_settle(buffer + 20);
        const uint32_t slot = n % bh_get_common_arg_u32(D_SLOTS) * bh_get_common_arg_u32(D_POST_BYTES);
        for (uint32_t k = 0; k < carriers; ++k) bh_noc_async_write(buffer + 16, carrier(k, box + slot), 16);
        bh_noc_write_barrier();
        for (uint32_t k = 0; k < carriers; ++k) bh_noc_semaphore_inc(carrier(k, box + posted), 1);
        bh_noc_atomic_barrier();
        do {
            bh_noc_async_read(carrier(0, box + posted), buffer, 16);
            bh_noc_read_barrier();
        } while (said[3] != n + 1);
        bh_tell_all(0, cores - 1, go, 1, cores - 1);
        bh_noc_write_barrier();
    } else {
        bh_until(go, 1);
    }
    if (!count) return;
    for (uint32_t at = 0; at < LEND_BURST; at += 4) *bh_l1(buffer + at) = 0;
    bh_settle(buffer + LEND_BURST - 4);
    uint32_t turn = me;  // The pieces go to the cores one after the other.
    for (uint32_t k = 0; k < bh_get_common_arg_u32(D_PARTS); ++k) {
        const uint32_t page = bh_get_common_arg_u32(D_CARRY_XY + carriers + 2 * k + 1),
                       begin = bh_get_common_arg_u32(D_CARRY_XY + carriers + 2 * k) + first * page;
        const uint32_t bytes = count * page, pieces = BH_NUM_DRAM_BANKS * ((bytes + LEND_BURST - 1) / LEND_BURST);
        for (; turn < pieces; turn += cores) {
            const uint32_t offset = turn / BH_NUM_DRAM_BANKS * LEND_BURST, left = bytes - offset;
            bh_noc_async_write(buffer, bh_dram_bank_addr(bh_noc_index(), turn % BH_NUM_DRAM_BANKS, begin + offset),
                               left < LEND_BURST ? left : LEND_BURST);
        }
        turn -= pieces;
    }
    bh_noc_write_barrier();
}
