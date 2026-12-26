// RapidTT's shared device primitives: flags, multicast trees, the ring of weights, time marks, sums over
// the cards, posts of experts that live in host RAM, and the arguments of graph programs.
//
// Core i stands in logical column i % BH_WIDE and row i / BH_WIDE. Addresses in L1 that several cores use
// are the same on all of them.
#ifndef BH_RING_H
#define BH_RING_H

#include "bh_cb.h"
#include "bh_dram.h"
#include "bh_noc.h"

#ifndef BH_WIDE
#define BH_WIDE BH_GRID_X
#endif

// ---- Cores ----
BH_INLINE uint32_t bh_me(void) { return BH_WIDE * bh_logical_y() + bh_logical_x(); }
BH_INLINE uint64_t bh_core_addr(uint32_t core, uint32_t address) {
    return bh_noc_worker_addr(core % BH_WIDE, core / BH_WIDE, address);
}

// ---- Flags ----
// A flag counts up; the waiting side remembers how far it is. L1 takes writes in four streams without an
// order between them, so a flag can overtake the data ahead of it: wait for the acknowledgements first.
BH_INLINE void bh_raise(uint32_t core, uint32_t flag, uint32_t by) {
    bh_noc_semaphore_inc(bh_core_addr(core, flag), by);
}
BH_INLINE void bh_until(uint32_t flag, uint32_t value) { bh_noc_semaphore_wait_min(bh_l1(flag), value); }
// "What I have written is there."
BH_INLINE void bh_tell(uint32_t core, uint32_t flag, uint32_t by) {
    bh_noc_write_barrier();
    bh_raise(core, flag, by);
}

// ---- Multicast ----
// All cores of the rectangle with these upper left and lower right corners.
BH_INLINE uint64_t bh_mcast_over(uint32_t first, uint32_t last, uint32_t address) {
    if (bh_noc_index()) {
        const uint32_t t = first;
        first = last;
        last = t;
    }
    const volatile bh_launch_t *l = bh_launch();
    return bh_noc_mcast_addr(l->worker_x[first % BH_WIDE], l->worker_y[first / BH_WIDE], l->worker_x[last % BH_WIDE],
                             l->worker_y[last / BH_WIDE], address);
}
BH_INLINE uint32_t bh_mcast_count(uint32_t first, uint32_t last) {
    return (last / BH_WIDE - first / BH_WIDE + 1) * (last % BH_WIDE - first % BH_WIDE + 1);
}
BH_INLINE void bh_mcast_write(uint32_t source, uint64_t over, uint32_t bytes, uint32_t dests) {
    bh_noc_async_write_mcast(source, over, bytes, dests);
}
// The word at `source` has to stay unchanged until the next write barrier.
BH_INLINE void bh_mcast_flag(uint32_t source, uint64_t over, uint32_t dests) {
    bh_noc_semaphore_set_mcast(source, over, dests);
}
// Sets a flag on a rectangle behind the data that this core has sent there. dests: without this core.
BH_INLINE void bh_tell_all(uint32_t first, uint32_t last, uint32_t flag, uint32_t value, uint32_t dests) {
    bh_noc_write_barrier();
    *bh_l1(flag) = value;
    bh_settle(flag);
    bh_mcast_flag(flag, bh_mcast_over(first, last, flag), dests);
}

// ---- Ring of weights ----
// The GDDR side fills a ring in L1 with weights. Both sides count units of 16 bytes on a page of words:
//   2 start of the ring   4 where the next block to take stands   6, 7, 8, 9 offsets in the page of:
//   the NOC x and y of the sender, units sent, units taken, and the sender's copy of units taken
// The receiver runs on NOC 0: at a sender NOC 1 leads to the GDDR and not to the core.
typedef struct {
    uint32_t at, count;  // Place in the ring, and units ahead of it since the program began
} bh_ring_place_t;

typedef struct {
    BH_L1_PTR page;
    BH_L1_PTR sent;
    BH_L1_PTR taken;
    uint64_t sender;
    uint32_t bytes, units, whole, gap;  // Of a block; end of the last whole block; units behind it
    uint32_t delay, due;
    uint32_t start, owed, most, told;
    bh_ring_place_t in, out;
} bh_ring_blocks_t;

// The sender may fill so many units more.
BH_INLINE void bh_ring_tell(uint32_t config, uint32_t units) {
    if (!units) return;
    BH_L1_PTR page = bh_l1(config);
    BH_L1_PTR other = bh_l1(config + page[6]);
    bh_noc_semaphore_inc(bh_noc_addr(other[0], other[1], config + page[9]), units);
}

// Hands back what senders were not told while programs read weights themselves. args: the first common
// argument of three per ring: number of its cores, its page, its units.
BH_INLINE void bh_ring_resume(uint32_t self, uint32_t rings, uint32_t args) {
    for (; rings; --rings, args += 3)
        if (self < bh_get_common_arg_u32(args))
            bh_ring_tell(bh_get_common_arg_u32(args + 1), bh_get_common_arg_u32(args + 2));
}

BH_INLINE void bh_ring_step(const bh_ring_blocks_t *r, bh_ring_place_t *p) {
    p->at += r->bytes;
    p->count += r->units;
    if (p->at == r->whole) {
        p->at = 0;
        p->count += r->gap;
    }
}
BH_INLINE void bh_ring_known(bh_ring_blocks_t *r, uint32_t now) {
    const uint32_t known = now < r->most ? now : r->most;
    if (known != r->told) bh_noc_semaphore_inc(r->sender, known - r->told);
    r->told = known;
}

// Begins to take `number` blocks of `bytes` each from a ring of `all` bytes. Blocks stand at multiples of
// their size and none crosses the end. delay: clocks that the last block of a credit is held back, for a
// reader that could reach its bytes before they land; 0 for none. args: the first of five common
// arguments: page, where the last program ended, where these blocks begin, units owed, units to hold.
BH_NOINLINE void bh_ring_begin(bh_ring_blocks_t *r, uint32_t all, uint32_t bytes, uint32_t delay, uint32_t number,
                               uint32_t args) {
    const uint32_t config = bh_get_common_arg_u32(args), before = bh_get_common_arg_u32(args + 1),
                   first = bh_get_common_arg_u32(args + 2);
    r->bytes = bytes;
    r->units = bytes / 16;
    r->whole = all / bytes * bytes;
    r->gap = (all - r->whole) / 16;
    r->delay = delay;
    r->due = 0;
    r->told = 0;
    r->page = bh_l1(config);
    r->sent = bh_l1(config + r->page[7]);
    r->taken = bh_l1(config + r->page[8]);
    BH_L1_PTR other = bh_l1(config + r->page[6]);
    r->sender = bh_noc_addr(other[0], other[1], config + r->page[9]);
    r->start = *r->taken;
    while (r->page[4] != before) bh_invalidate_l1();  // The step before has not given back its blocks.
    r->in.at = first - r->page[2];
    r->in.count = (first < before ? all - (before - first) : first - before) / 16;
    r->out = r->in;
    r->owed = bh_get_common_arg_u32(args + 3);
    r->most = r->owed + r->in.count + number * r->units + (r->in.at + number * bytes) / r->whole * r->gap -
              bh_get_common_arg_u32(args + 4);
    bh_ring_known(r, r->owed);
}

// Whether the next block has come. It stands at bh_ring_block() until bh_ring_done().
BH_INLINE bool bh_ring_next(bh_ring_blocks_t *r) {
    bh_invalidate_l1();
    const uint32_t received = *r->sent - r->start;
    if (r->delay && r->due) {
        if (received == r->in.count && (int32_t)(bh_clock() - r->due) < 0) return false;
        r->due = 0;
        return true;
    }
    if (received < r->in.count + r->units) return false;
    bh_ring_step(r, &r->in);
    if (r->delay && received == r->in.count) {
        r->due = (bh_clock() + r->delay) | 1;  // Never 0, which means that no block is held back.
        return false;
    }
    return true;
}
// The oldest block that was not given back, in L1.
BH_INLINE uint32_t bh_ring_block(const bh_ring_blocks_t *r) { return r->page[2] + r->out.at; }
// Nobody needs the oldest n blocks any more.
BH_INLINE void bh_ring_done(bh_ring_blocks_t *r, uint32_t n) {
    while (n--) bh_ring_step(r, &r->out);
    *r->taken = r->start + r->out.count;
    r->page[4] = r->page[2] + r->out.at;
    bh_ring_known(r, r->owed + r->out.count);
}

// ---- Marks ----
// With BH_MARKS, the address of a table with 16 words per processor, bh_mark(i) notes the clock there.
typedef struct {
    uint32_t clocks, since;
} bh_span_t;
#ifdef BH_MARKS
BH_INLINE void bh_mark_value(uint32_t i, uint32_t value) { bh_l1(BH_MARKS)[16 * bh_risc_id() + i] = value; }
BH_INLINE void bh_mark(uint32_t i) { bh_mark_value(i, bh_clock()); }
BH_INLINE void bh_span_begin(bh_span_t *s) { s->since = bh_clock(); }
BH_INLINE void bh_span_end(bh_span_t *s) { s->clocks += bh_clock() - s->since; }
// Notes the length of the span as a time after mark 0.
BH_INLINE void bh_mark_span(uint32_t i, const bh_span_t *s) {
    bh_mark_value(i, bh_l1(BH_MARKS)[16 * bh_risc_id()] + s->clocks);
}
#else
BH_INLINE void bh_mark(uint32_t i) { (void)i; }
BH_INLINE void bh_span_begin(bh_span_t *s) { (void)s; }
BH_INLINE void bh_span_end(bh_span_t *s) { (void)s; }
BH_INLINE void bh_mark_span(uint32_t i, const bh_span_t *s) { (void)i, (void)s; }
#endif

// ---- Sums over the cards ----
// The words that a line of a sum keeps in L1 between programs, behind them the places of its packets.
enum {
    BH_SUM_ME = 0,
    BH_SUM_PLACE = 1,
    BH_SUM_MAIL = 5,
    BH_SUM_WAY = 8,
    BH_SUM_COUNT = 64,
    BH_SUM_LEFT = 76,
    BH_SUM_CLOSED = 80,
    BH_SUM_CURSOR = 84,
    BH_SUM_SENDERS = 88,
    BH_SUM_STAMP = 96,
    BH_SUM_HEADERS = 112,
    BH_SUM_READY = 240,
    BH_SUM_HEAD = 304
};
#define BH_SUM_STAMP_BYTES 64

// The number of this processor's next sum.
BH_INLINE uint32_t bh_sum_next(uint32_t area, uint32_t processor) {
    BH_L1_PTR count = bh_l1(area) + BH_SUM_COUNT + 4 * processor;
    const uint32_t sum = *count + 1;
    *count = sum;
    return sum;
}
// Where the last `bytes` bytes of a place are. Even and odd sums have places of their own.
BH_INLINE uint32_t bh_sum_landing(uint32_t area, uint32_t sum, uint32_t places, uint32_t place, uint32_t packet,
                                  uint32_t bytes) {
    return area + 4 * BH_SUM_HEAD + ((sum & 1) * places + place + 1) * packet - bytes;
}
// A packet ends with its number in each 16 of 64 bytes, one for each stream in which L1 takes it: it is
// complete when all four are there.
BH_INLINE void bh_sum_stamp(uint32_t address, uint32_t sum) {
    for (uint32_t i = 0; i < 16; i += 4) bh_l1(address)[i] = sum;
    bh_settle(address + 48);
}
BH_INLINE bool bh_sum_here(uint32_t stamp, uint32_t sum) {
    BH_L1_PTR at = bh_l1(stamp);
    bh_invalidate_l1();
    return at[0] == sum && at[4] == sum && at[8] == sum && at[12] == sum;
}

// ---- Experts in host RAM ----
// Posts tell the carrying cores which experts to bring. In place of the address of a missing one, a
// multiple of 64, stand its units and which card brings it.
#define BH_CARRY_CORES 4
#define BH_CARRY_SLOTS 4
#define BH_CARRY_HEAD 8  // Bytes of a post ahead of its 16-bit expert numbers
#define BH_CARRY_EACH 8  // Every so many-th missing expert comes to the card with the slow slot.
#define BH_CARRY_NONE 0xFFFFFFFFu
#define BH_CARRY_CHUNK 0x80000000u
#define BH_CARRY_GUESS 0x40000000u
#define BH_CARRY_OVER (BH_CARRY_CHUNK | 0xFFFF)
#define BH_CARRY_LEND (BH_CARRY_CHUNK | 0xFFFE)
// most: experts of a table at most
#define BH_CARRY_POST_BYTES(most) ((BH_CARRY_HEAD + 2 * (most) + 63) / 64 * 64)
#define BH_CARRY_BOX_BYTES(most) (BH_CARRY_SLOTS * BH_CARRY_POST_BYTES(most) + 64)

BH_INLINE uint32_t bh_carry_away(uint32_t units, bool slow) { return units << 2 | (slow ? 2 : 1); }
BH_INLINE bool bh_carry_is_away(uint32_t address) { return (address & 3) == 1 || (address & 3) == 2; }
BH_INLINE bool bh_carry_slowly(uint32_t nth) { return nth % BH_CARRY_EACH == BH_CARRY_EACH - 1; }

// ---- Graph programs ----
// Tasks first, first+stride, ... and then pointers. Chunk programs (BH_CHUNK_COMMON: index of their first
// common argument) derive `first` from the place of the core; others get it as an argument.
//   BH_CHUNK_PAIR    two attentions side by side: rows 5..9 use pointers that many further on, and
//                    BH_CHUNK_DECODER is 1 for the providers behind the 32 consumers
//   BH_CHUNK_OFFSET  added to the number of the core
#ifdef BH_CHUNK_COMMON
BH_INLINE uint32_t bh_graph_first(void) {
    const uint32_t id = BH_GRID_X * bh_logical_y() + bh_logical_x();
#if defined(BH_CHUNK_PAIR)
    return id % 55 - 32 * BH_CHUNK_DECODER;
#elif defined(BH_CHUNK_OFFSET)
    return id + BH_CHUNK_OFFSET;
#else
    return id;
#endif
}
BH_INLINE uint32_t bh_graph_stride(void) { return bh_get_common_arg_u32(BH_CHUNK_COMMON); }
BH_INLINE uint32_t bh_graph_tasks(void) { return bh_get_common_arg_u32(BH_CHUNK_COMMON + 1); }
BH_INLINE uint32_t bh_graph_arg(uint32_t i) {
#ifdef BH_CHUNK_PAIR
    if (bh_logical_y() >= 5) i += BH_CHUNK_PAIR;
#endif
    return bh_get_common_arg_u32(BH_CHUNK_COMMON + 2 + i);
}
#else
BH_INLINE uint32_t bh_graph_first(void) { return bh_get_arg_u32(0); }
BH_INLINE uint32_t bh_graph_stride(void) { return bh_get_arg_u32(1); }
BH_INLINE uint32_t bh_graph_tasks(void) { return bh_get_arg_u32(2); }
BH_INLINE uint32_t bh_graph_arg(uint32_t i) { return bh_get_arg_u32(3 + i); }
#endif
// The interleaved buffer whose address is pointer i.
BH_INLINE bh_dram_accessor_t bh_graph_mem(uint32_t i, uint32_t page_bytes) {
    return bh_dram_init(bh_graph_arg(i), page_bytes);
}

#endif
