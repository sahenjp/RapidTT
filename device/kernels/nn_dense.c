// Products of lines with matrices in GDDR: dense, single columns, second looks, and the small movers around them.
//
// Every core of the output computes its own columns of tiles over all inputs. The root collects the input in
// pieces and multicasts them over both NOCs in turn; meanwhile each core reads its weights block by block.
//
// The NN_* options are set per kernel with -D, so one build serves one kernel: several share option names.
// Every entry point takes the BH_RISC_* it runs on, which -DBH_RISC overrides.
#include "bh_cb.h"
#include "bh_compute.h"
#include "bh_dram.h"
#include "bh_noc.h"
#include "bh_ring.h"

// ---- Options shared by several kernels ----
#ifndef NN_FIRST
#define NN_FIRST 0  // First core of the product; for nn_before the word of the field `first` in the table
#endif
#ifndef NN_ROWS
#define NN_ROWS 8
#endif
#ifndef NN_EACH
#define NN_EACH 1  // Tiles of the line on a core
#endif
#ifndef NN_COLUMNS
#define NN_COLUMNS 8
#endif
#ifndef NN_INPUTS
#define NN_INPUTS 1
#endif
#ifndef NN_TALL
#define NN_TALL 0
#endif
#ifndef NN_ROOT
#define NN_ROOT 0
#endif
#ifndef NN_LAST
#define NN_LAST 109
#endif
#ifndef NN_CARDS
#define NN_CARDS 1
#endif
#ifndef NN_COMMONS
#define NN_COMMONS 8
#endif
#ifndef NN_WORDS
#define NN_WORDS 1024
#endif
#ifndef NN_TOLD
#define NN_TOLD 0  // Rings whose senders stand still until this core has its weights
#endif
#ifndef NN_BROUGHT
#define NN_BROUGHT 0  // Blocks that the memory delivers by itself
#endif
#ifndef NN_HEIGHT
#define NN_HEIGHT 32
#endif
#ifndef NN_RING
#define NN_RING 0  // Bytes of the ring of weights, or rows of the ring in nn_before
#endif
#ifndef NN_PAGE
#define NN_PAGE 2048
#endif
#ifndef NN_DIVIDED
#define NN_DIVIDED 0
#endif
#ifndef NN_POSITION
#define NN_POSITION 4
#endif

// ---- Options of the dense product ----
#ifndef NN_FOLDS
#define NN_FOLDS 1  // Cores with the same columns, each with a part of the inputs
#endif
#ifndef NN_FIRST_ONES
#define NN_FIRST_ONES 1
#endif
#ifndef NN_ONE_LINE
#define NN_ONE_LINE 0
#endif
#ifndef NN_ROWS0
#define NN_ROWS0 32
#endif
#ifndef NN_ROWS1
#define NN_ROWS1 0
#endif
#ifndef NN_ORDER
#define NN_ORDER 1
#endif
#ifndef NN_STAMPED
#define NN_STAMPED 0
#endif
#ifndef NN_PORTION
#define NN_PORTION 8
#endif
#ifndef NN_ACT
#define NN_ACT 0  // 1 silu, 2 squared relu, 3 gated silu
#endif
#ifndef NN_BLOCK
#define NN_BLOCK 4
#endif
#ifndef NN_TILE
#define NN_TILE 2048
#endif
#ifndef NN_TILE_Y
#define NN_TILE_Y 2048
#endif
#ifndef NN_LINES
#define NN_LINES 32
#endif
#ifndef NN_COMPUTES
#define NN_COMPUTES 1
#endif
#ifndef NN_TWO
#define NN_TWO 0  // Bit i: matrix i has BFP2 tiles
#endif
#ifndef NN_STORED0
#define NN_STORED0 NN_ROWS0
#endif
#ifndef NN_STORED1
#define NN_STORED1 NN_ROWS1
#endif
#ifndef NN_SIZE0
#define NN_SIZE0 576
#endif
#ifndef NN_SIZE1
#define NN_SIZE1 576
#endif
#ifndef NN_SIZE
#define NN_SIZE 576
#endif
#ifndef NN_EACH0
#define NN_EACH0 1
#endif
#ifndef NN_EACH1
#define NN_EACH1 0
#endif
#ifndef NN_WHOLE0
#define NN_WHOLE0 0
#endif
#ifndef NN_WHOLE1
#define NN_WHOLE1 0
#endif
#ifndef NN_WAITING
#define NN_WAITING 1
#endif
#ifndef NN_AHEAD
#define NN_AHEAD 2
#endif
#ifndef NN_SLOTS0
#define NN_SLOTS0 2
#endif
#ifndef NN_SLOTS1
#define NN_SLOTS1 2
#endif
#ifndef NN_PACE
#define NN_PACE 0
#endif
#ifndef NN_READING
#define NN_READING 0
#endif
#ifndef NN_SPAN
#define NN_SPAN 110
#endif
#ifndef NN_ONE
#define NN_ONE 0
#endif
#ifndef NN_DEEP
#define NN_DEEP 0
#endif
#ifndef NN_NEAR
#define NN_NEAR 0  // Rows of weights that stand in a table in L1
#endif
#ifndef NN_SPLIT
#define NN_SPLIT 0
#endif
#ifndef NN_THEIRS
#define NN_THEIRS 0
#endif
#ifndef NN_THEIR_TILES
#define NN_THEIR_TILES 0
#endif
#ifndef NN_THEIR_ROWS
#define NN_THEIR_ROWS 0
#endif
#ifndef NN_FAR
#define NN_FAR 0
#endif
#ifndef NN_HOME
#define NN_HOME 0
#endif
#ifndef NN_BLANKS
#define NN_BLANKS 0
#endif
#ifndef NN_REFILL
#define NN_REFILL 0
#endif
#ifndef NN_REFILL1
#define NN_REFILL1 0
#endif
#ifndef NN_BYTES
#define NN_BYTES 2048
#endif
#ifndef NN_BYTES1
#define NN_BYTES1 64
#endif
#ifndef NN_SKIP
#define NN_SKIP 0
#endif
#ifndef NN_SKIP1
#define NN_SKIP1 0
#endif

// ---- Options of the best words of a row ----
#ifndef NN_K
#define NN_K 0  // Words that are wanted of each row; 0 for a product whose outputs go to a line
#endif
#ifndef NN_BAR
#define NN_BAR 0  // Bits of an FP32: how much worse than the first word others may be
#endif
#ifndef NN_LATE
#define NN_LATE 0
#endif
#ifndef NN_GAP
#define NN_GAP 0
#endif
#ifndef NN_PREFIX
#define NN_PREFIX 0
#endif
#ifndef NN_VOCABULARY
#define NN_VOCABULARY (NN_CARDS * NN_WORDS)
#endif
#ifndef NN_HOMES
#define NN_HOMES 8
#endif
#ifndef NN_BUSY
#define NN_BUSY 110
#endif

// ---- Options of nn_again ----
#ifndef NN_MANY
#define NN_MANY 4
#endif
#ifndef NN_WORKERS
#define NN_WORKERS 32
#endif
#ifndef NN_APART
#define NN_APART 3
#endif
#ifndef NN_ALL
#define NN_ALL 110
#endif
#ifndef NN_REACH
#define NN_REACH 0x3F800000
#endif

// ---- Options of nn_column ----
#ifndef NN_PERIOD
#define NN_PERIOD 1
#endif
#ifndef NN_SHARE
#define NN_SHARE 1
#endif
#ifndef NN_CAST
#define NN_CAST 0
#endif
#ifndef NN_SPLIT_PAGE
#define NN_SPLIT_PAGE 0  // Bytes of a page that come over NOC 0; 0 for half of them
#endif
#ifndef NN_LATER
#define NN_LATER 0
#endif
#ifndef NN_OUTPUTS
#define NN_OUTPUTS 1
#endif
#ifndef NN_EACH_OUT
#define NN_EACH_OUT 1
#endif
#ifndef NN_PARTS_OWN
#define NN_PARTS_OWN 0
#endif
#ifndef NN_PARTS_FIRST
#define NN_PARTS_FIRST 0
#endif
#ifndef NN_PARTS_EACH
#define NN_PARTS_EACH 1
#endif
#ifndef NN_DESTS
#define NN_DESTS 1
#endif

// ---- Options of the other movers ----
#ifndef NN_RINGS
#define NN_RINGS 1
#endif
#ifndef NN_CHUNK
#define NN_CHUNK 0
#endif
#ifndef NN_SLOT
#define NN_SLOT 36
#endif
#ifndef NN_ALONE
#define NN_ALONE 0
#endif
#ifndef NN_EXPONENTS
#define NN_EXPONENTS 0
#endif
#ifndef NN_TURN
#define NN_TURN 0
#endif
#ifndef NN_TOKEN
#define NN_TOKEN 4
#endif

#define MIN(a, b) ((a) < (b) ? (a) : (b))

// ---- Movers ----
BH_INLINE uint32_t common(uint32_t i) { return bh_get_common_arg_u32(i); }
BH_INLINE uint64_t dram_page(uint32_t buffer, uint32_t size, uint32_t page, uint32_t offset) {
    const bh_dram_accessor_t a = bh_dram_init(buffer, size);
    return bh_dram_noc_addr(&a, page, offset);
}
// A read counts only once it has left the command buffer.
BH_INLINE bool read_came(uint32_t id) {
    return !bh_reg_read(BH_NOC_REG(bh_noc_index(), BH_NOC_BUF_RD, BH_NOC_CMD_CTRL)) && bh_noc_trid_done(id);
}
BH_INLINE void movers_done(void) {
    bh_noc_write_barrier();
    bh_noc_atomic_barrier();
}

// ==== Layout of a dense product ====
enum {
    INPUTS = NN_INPUTS,  // Matrices that stand one below the other
    TOTAL = NN_ROWS0 + NN_ROWS1,
    PORTION = NN_PORTION,
    STAMP_BYTES = NN_STAMPED ? 64 : 0,
    OF_PART = TOTAL / NN_ORDER,
    OPERANDS = NN_ACT == 3 ? 2 : 1,  // Columns of weights for one of the output, side by side
    COLUMNS = NN_COLUMNS,
    WIDTH = COLUMNS < 8 ? COLUMNS : 8,  // Columns of a group; the last one can be narrower
    BLOCK = NN_BLOCK,
    TILES = BLOCK * WIDTH,
    FOLDS = NN_FOLDS,
    FIRST_ONES = NN_FIRST_ONES,
    HALVES = COLUMNS % OPERANDS,  // Two neighbours share a pair of columns.
    CB_X = 0,                     // And 1: the pieces of each NOC
    CB_OTHER = 6,                 // Sums from other cores, in FP32
    CB_Y = 16,
    CB_GIFT = 17  // Sums for another core
};
static const uint16_t dense_rows[2] = {NN_ROWS0, NN_ROWS1};

BH_INLINE uint32_t dense_cb_w(uint32_t input, uint32_t side) { return 2 + (NN_RING ? 0 : 2 * input + side); }
// Input k is number dense_inside(k) of its NOC, k / PORTION % 2.
BH_INLINE uint32_t dense_inside(uint32_t k) { return k / (2 * PORTION) * PORTION + k % PORTION; }
// How many of the first n inputs come over this NOC
BH_INLINE uint32_t dense_arrived(uint32_t noc, uint32_t n) {
    const uint32_t rest = n % (2 * PORTION), before = noc * PORTION;
    return n / (2 * PORTION) * PORTION + (rest < before ? 0 : MIN(rest - before, (uint32_t)PORTION));
}
BH_INLINE uint32_t dense_stamps(uint32_t k) { return k / (2 * PORTION) * STAMP_BYTES; }
// Parts come last one first: the cores of the first part wait for the sums of the others.
BH_INLINE uint32_t dense_when(uint32_t k) { return (NN_ORDER - 1 - k / OF_PART) * OF_PART + k % OF_PART; }
BH_INLINE uint32_t dense_used(uint32_t input) { return dense_rows[input] / FOLDS; }
BH_INLINE uint32_t dense_blocks(uint32_t input) { return (dense_used(input) + BLOCK - 1) / BLOCK; }
BH_INLINE uint32_t dense_outputs(bool left) { return left ? COLUMNS / 2 + 1 : COLUMNS / 2; }

// ==== The best words of a row ====
// Numbers stand as keys: integers in the order that the numbers have by sign and magnitude. A key is ahead of
// its word, and lists begin with the best one; of equal ones the first word wins.
#define KEY_LEAST INT32_MIN  // Of what is no word
enum {
    PICK_MANY = NN_K ? NN_K : 1,
    PICK_LIST = 2 * PICK_MANY,
    PICK_SLOT = (4 * PICK_LIST + 15) & ~15,  // The NOC wants the same place in 16 on both sides.
    PICK_BYTES = 4 * PICK_LIST,
    PICK_PAGE = (PICK_BYTES + 63) & ~63,
    PICK_HEIGHT = NN_TALL ? 32 : 8,  // Rows of a tile of outputs
    PICK_GROUPS = (COLUMNS + WIDTH - 1) / WIDTH,
    PICK_REST = COLUMNS - (PICK_GROUPS - 1) * WIDTH,
    CB_ROOM = 17,
    CB_LISTS = 18,
    CB_PEAKS = 18,
    // With NN_BAR: the largest key of every eight words, the best one of each row, and room for lists
    PEAKS_OF_ROW = (4 * COLUMNS + 7) & ~7,
    PEAKS_HALF = (4 * (PICK_HEIGHT / 2) + 15) & ~15,
    PEAKS_HIGHS = 4 * PEAKS_OF_ROW * PICK_HEIGHT,
    PEAKS_LISTS = PEAKS_HIGHS + 2 * PEAKS_HALF
};
typedef volatile int32_t *keys_t;
typedef struct {
    int32_t key[PICK_MANY];
    uint32_t word[PICK_MANY];
} best_t;

BH_INLINE keys_t keys_at(uint32_t address) { return (keys_t)(uintptr_t)address; }
BH_INLINE int32_t key_of(uint32_t bits) { return (int32_t)(bits & 1u << 31 ? bits ^ INT32_MAX : bits); }
BH_INLINE uint32_t bits_of(int32_t key) { return key < 0 ? (uint32_t)key ^ INT32_MAX : (uint32_t)key; }
BH_INLINE uint32_t peaks_high(uint32_t row) { return PEAKS_HIGHS + row % 2 * PEAKS_HALF + row / 2 * 4; }

BH_INLINE void best_clear(best_t *b) {
    for (uint32_t i = 0; i < PICK_MANY; ++i) b->key[i] = KEY_LEAST, b->word[i] = 0;
}
BH_INLINE void best_load(best_t *b, keys_t from) {
    for (uint32_t i = 0; i < PICK_MANY; ++i) b->key[i] = from[2 * i], b->word[i] = (uint32_t)from[2 * i + 1];
}
BH_INLINE void best_store(const best_t *b, uint32_t to) {
    keys_t at = keys_at(to);
    for (uint32_t i = 0; i < PICK_MANY; ++i) at[2 * i] = b->key[i], at[2 * i + 1] = (int32_t)b->word[i];
    bh_settle(to + 4 * PICK_LIST - 4);
}
BH_INLINE int32_t best_last(const best_t *b) { return b->key[PICK_MANY - 1]; }
BH_NOINLINE void best_insert(best_t *b, int32_t key, uint32_t word) {
    uint32_t i = PICK_MANY - 1;
    for (; i && b->key[i - 1] < key; --i) b->key[i] = b->key[i - 1], b->word[i] = b->word[i - 1];
    b->key[i] = key, b->word[i] = word;
}
BH_NOINLINE void best_merge(best_t *b, keys_t from) {
    for (uint32_t i = 0; i < PICK_MANY && from[2 * i] > best_last(b); ++i)
        best_insert(b, from[2 * i], (uint32_t)from[2 * i + 1]);
}
// L1 answers late but to many at a time, so eight keys are asked for together.
BH_INLINE int32_t load_eight(keys_t from, uint32_t step, int32_t x[8]) {
    for (uint32_t i = 0; i < 8; ++i) x[i] = from[step * i];
    int32_t most = x[0];
    for (uint32_t i = 1; i < 8; ++i) most = x[i] > most ? x[i] : most;
    return most;
}
// Number `eight` of the groups of eight words of row r, in tiles that stand one behind the other
BH_INLINE keys_t keys_eight(keys_t tiles, uint32_t rows, uint32_t r, uint32_t eight) {
    const uint32_t face = 16 * MIN(rows, 16u);
    return tiles + eight / 4 * 32 * rows + (r / 16 * 2 + eight % 4 / 2) * face + r % 16 * 16 + eight % 2 * 8;
}
// Puts the words of eight keys above `under` into the list. first: the word of the first one
BH_INLINE uint32_t best_scan_eight(best_t *b, keys_t from, uint32_t first, int32_t under) {
    int32_t x[8];
    uint32_t found = 0;
    if (load_eight(from, 1, x) <= (best_last(b) > under ? best_last(b) : under)) return 0;
    for (uint32_t i = 0; i < 8; ++i)
        if (x[i] > under && x[i] > best_last(b)) best_insert(b, x[i], first + i), ++found;
    return found;
}
BH_NOINLINE void best_scan(best_t *b, keys_t tiles, uint32_t rows, uint32_t count, uint32_t r, uint32_t first) {
    for (uint32_t e = 0; e < 4 * count; ++e) best_scan_eight(b, keys_eight(tiles, rows, r, e), first + 8 * e, KEY_LEAST);
}
// Notes the largest key of every eight words of row r in the tiles from `at` on.
BH_NOINLINE int32_t peaks_note(keys_t tiles, uint32_t at, uint32_t count, uint32_t r, keys_t peaks, int32_t high) {
    int32_t x[8];
    for (uint32_t e = 4 * at; e < 4 * (at + count); ++e) {
        const int32_t most = load_eight(keys_eight(tiles, PICK_HEIGHT, r, e), 1, x);
        peaks[e] = most;
        if (most > high) high = most;
    }
    return high;
}

// a - b of finite numbers in FP32, rounded to the nearest: the target has no FPU.
BH_NOINLINE uint32_t f32_sub(uint32_t a, uint32_t b) {
    const uint32_t sign = 1u << 31;
    b ^= sign;
    if ((a & ~sign) < (b & ~sign)) {
        const uint32_t t = a;
        a = b;
        b = t;
    }
    uint32_t s = a & sign;
    int32_t e = (int32_t)(a >> 23 & 0xFF);
    const int32_t f = (int32_t)(b >> 23 & 0xFF);
    if (e == 0xFF || !f) return e ? a : 0;  // Subnormals count as 0.
    uint32_t x = ((a & 0x7FFFFF) | 0x800000) << 3, y = ((b & 0x7FFFFF) | 0x800000) << 3;
    const uint32_t d = (uint32_t)(e - f);
    y = d > 27 ? 1 : d ? y >> d | ((y << (32 - d)) != 0) : y;
    x = (a ^ b) & sign ? x - y : x + y;
    if (!x) return 0;
    for (; x < 1u << 26; x <<= 1) --e;
    if (x >= 1u << 27) x = x >> 1 | (x & 1), ++e;
    if (e <= 0) return s;
    x = (x + 3 + (x >> 3 & 1)) >> 3;
    const uint32_t bits = ((uint32_t)e << 23) + (x - 0x800000);
    return s | (bits > 0x7F800000 ? 0x7F800000 : bits);
}

// ==== The input of a dense product, on the movers ====
BH_INLINE uint32_t input_mine(void) { return dense_arrived(bh_noc_index(), TOTAL); }
BH_INLINE uint32_t input_pieces(void) { return (input_mine() + PORTION - 1) / PORTION; }
BH_INLINE uint32_t input_tiles_of(uint32_t p) { return MIN(input_mine() - p * PORTION, (uint32_t)PORTION); }
BH_INLINE uint32_t input_place(uint32_t room, uint32_t p) { return room + p * (PORTION * NN_TILE + STAMP_BYTES); }
BH_INLINE BH_L1_PTR input_stamp(uint32_t room, uint32_t p) {
    return bh_l1(input_place(room, p) + input_tiles_of(p) * NN_TILE);
}
// L1 takes a packet in four streams: with a word in each of them the whole packet is there.
BH_INLINE void stamp_write(BH_L1_PTR stamp, uint32_t value) {
    stamp[0] = stamp[4] = stamp[8] = stamp[12] = value;
    bh_settle((uint32_t)(uintptr_t)(stamp + 12));
}
BH_INLINE bool stamp_there(BH_L1_PTR s) { return s[0] && s[4] && s[8] && s[12]; }

// Clears old stamps and tells the root, which sends nothing before all cores have done so.
BH_NOINLINE void input_expect(uint32_t room, uint32_t ready) {
    const uint32_t pieces = input_pieces();
    if (!NN_STAMPED || !pieces) return;
    for (uint32_t p = 0; p < pieces; ++p) stamp_write(input_stamp(room, p), 0);
    bh_raise(NN_ROOT, ready, 1);
}
BH_INLINE bool input_here(uint32_t room, uint32_t ready, uint32_t p) {
    return NN_STAMPED ? stamp_there(input_stamp(room, p)) : p < *bh_l1(ready);
}

// Asks for `count` tiles of a line with `each` tiles on a core, from tile t on.
BH_NOINLINE void input_take(uint32_t each, uint32_t line, uint32_t t, uint32_t count, uint32_t to) {
    while (count) {
        const uint32_t core = t / each, at = t % each, most = BH_NOC_MAX_BURST / NN_TILE;
        uint32_t some = MIN(each - at, most);
        some = MIN(some, count);
        bh_noc_async_read(bh_core_addr(core, line + at * NN_TILE), to, some * NN_TILE);
        t += some, count -= some, to += some * NN_TILE;
    }
}
BH_NOINLINE void input_ask(uint32_t room, uint32_t p) {
    // Of a line with the inputs of all cards this one takes its own.
    const uint32_t card = NN_WHOLE0 || NN_WHOLE1 ? *bh_l1(common(0)) : 0;
    const uint32_t skip0 = card * NN_WHOLE0 / NN_CARDS * NN_ROWS0, skip1 = card * NN_WHOLE1 / NN_CARDS * NN_ROWS1;
    const uint32_t begin = (2 * p + bh_noc_index()) * PORTION, end = begin + input_tiles_of(p), to = input_place(room, p);
    if (INPUTS == 2 && !NN_ONE_LINE) {
        const uint32_t first = begin >= NN_ROWS0 ? 0 : MIN(end, (uint32_t)NN_ROWS0) - begin;
        if (first) input_take(NN_EACH0, common(1), skip0 + begin, first, to);
        if (begin + first < end)
            input_take(NN_EACH1 ? NN_EACH1 : 1, common(2), skip1 + begin + first - NN_ROWS0, end - begin - first,
                       to + first * NN_TILE);
        return;
    }
    // A piece can hold the end of one part and the beginning of the next.
    for (uint32_t k = begin, stop; k < end; k = stop) {
        stop = MIN((k / OF_PART + 1) * OF_PART, end);
        input_take(NN_EACH0, common(1), skip0 + dense_when(k), stop - k, to + (k - begin) * NN_TILE);
    }
}

// The root: brings each piece from the cores that have it and multicasts it while the next ones come.
BH_NOINLINE void input_cast(uint32_t room, uint32_t ready) {
    const uint32_t dests = NN_LAST + 1 - (NN_ROOT <= NN_LAST), pieces = input_pieces();
    if (NN_STAMPED) {
        const uint32_t ids = 15;
        bool clean = false;
        for (uint32_t asked = 0, sent = 0; sent < pieces;) {
            if (asked < pieces && asked - sent < ids) {
                bh_noc_read_set_trid(1 + asked % ids);
                input_ask(room, asked++);
            }
            if (!read_came(1 + sent % ids)) continue;
            if (!clean) {
                bh_mark(4);
                bh_until(ready, NN_WAITING);
                clean = true;
            }
            const uint32_t from = input_place(room, sent);
            stamp_write(input_stamp(room, sent), 1);
            bh_mcast_write(from, bh_mcast_over(0, NN_LAST, from), input_tiles_of(sent) * NN_TILE + STAMP_BYTES, dests);
            ++sent;
        }
    } else {
        bh_noc_read_set_trid(1);
        input_ask(room, 0);
        for (uint32_t p = 0; p < pieces; ++p) {
            if (p + 1 < pieces) {
                bh_noc_read_set_trid(1 + (p + 1) % 2);
                input_ask(room, p + 1);
            }
            while (!read_came(1 + p % 2)) {}
            if (p == 0) bh_mark(4);
            const uint32_t from = input_place(room, p);
            bh_mcast_write(from, bh_mcast_over(0, NN_LAST, from), input_tiles_of(p) * NN_TILE, dests);
            bh_tell_all(0, NN_LAST, ready, p + 1, dests);
        }
    }
    bh_noc_read_set_trid(0);
    bh_mark(5);
}

// ==== Weights of a dense product, on the movers ====
// With NN_RING the memory pushes the blocks into a ring in L1, and BRISC hands them over.
typedef struct {
    bh_ring_blocks_t blocks;
    uint32_t here, used;
    uint16_t popped;
} pushed_t;

BH_INLINE bool pushed_done(const pushed_t *s) { return bh_noc_index() || s->used == NN_STORED0 / BLOCK; }
BH_NOINLINE void pushed_begin(pushed_t *s) {
    s->here = s->used = 0;
    s->popped = 0;
    if (bh_noc_index()) return;
    s->popped = (uint16_t)bh_reg_read(bh_cb_acked_reg(dense_cb_w(0, 0)));
    bh_ring_begin(&s->blocks, NN_RING, TILES * NN_SIZE0, 0, NN_STORED0 / BLOCK, 3 + INPUTS);
}
BH_NOINLINE void pushed_poll(pushed_t *s) {
    const uint32_t cb = dense_cb_w(0, 0);
    if (bh_noc_index()) return;
    if (s->here < NN_STORED0 / BLOCK && bh_ring_next(&s->blocks)) {
        bh_cb_push_back(cb, TILES);
        bh_mark(++s->here == 1 ? 6 : 7);
    }
    if (s->used == s->here) return;
    const uint32_t now = (uint16_t)(bh_reg_read(bh_cb_acked_reg(cb)) - s->popped) / TILES;
    if (now != s->used) bh_ring_done(&s->blocks, now - s->used);
    s->used = now;
}

// Otherwise the two movers read every other block. Cores near a port of the memory would get theirs first and
// leave the others behind, so a block is asked for NN_PACE clocks after the last one at the earliest.
typedef struct {
    uint64_t door[BH_NUM_DRAM_BANKS];
    uint32_t mine, base[2], slot[2];
    uint32_t row, input, at, turn;  // The next block: first row, input, first column of its group
    uint32_t opened, closed, due;
    uint32_t local, drafts, area, there;
    uint8_t kind[16];
} stream_t;

BH_INLINE void stream_seek(stream_t *s) {
    while (s->at < COLUMNS && s->turn % 2 != bh_noc_index()) {
        ++s->turn;
        if ((s->row += BLOCK) < dense_used(s->input)) continue;
        s->row = 0;
        if (++s->input < INPUTS) continue;
        s->input = 0;
        s->at += WIDTH;
    }
}
BH_INLINE void stream_advance(stream_t *s) {
    ++s->turn;
    if ((s->row += BLOCK) >= dense_used(s->input)) {
        s->row = 0;
        if (++s->input == INPUTS) s->input = 0, s->at += WIDTH;
    }
    stream_seek(s);
}
BH_NOINLINE void stream_begin(stream_t *s, uint32_t self, uint32_t now) {
    const uint32_t behind = 3 + INPUTS + 3 * NN_TOLD;
    s->mine = self - NN_FIRST;
    for (uint32_t i = 0; i < INPUTS; ++i) s->base[i] = bh_cb_write_ptr(dense_cb_w(i, bh_noc_index()));
    for (uint32_t b = 0; b < BH_NUM_DRAM_BANKS; ++b) s->door[b] = bh_dram_bank_addr(bh_noc_index(), b, 0);
    s->slot[0] = s->slot[1] = 0;
    s->row = s->input = s->at = s->turn = s->opened = s->closed = 0;
    s->due = now;
    s->local = NN_NEAR && NN_SPLIT ? bh_get_arg_u32(*bh_l1(common(0))) : 0;
    // How many of the first columns are in the table of the drafts
    s->drafts = NN_THEIRS ? (NN_THEIR_TILES - s->mine + NN_SPAN - 1) / NN_SPAN : 0;
    s->area = NN_BROUGHT ? common(behind) : 0;
    s->there = NN_BROUGHT ? common(behind + 1) + 4 * bh_noc_index() : 0;
    stream_seek(s);
}
BH_INLINE bool stream_done(const stream_t *s) { return s->at >= COLUMNS && s->closed == s->opened; }

BH_INLINE uint64_t stream_local(uint32_t address) { return bh_core_addr(bh_me(), address); }
// The place of the next block in GDDR, from its column 0 on
BH_INLINE uint64_t stream_source(const stream_t *s, uint32_t bytes) {
    // A piece has the columns of a core and BLOCK rows, or all rows with NN_DEEP. The banks have them in turn.
    const uint32_t below = s->row + (NN_ONE && s->input ? NN_ROWS0 : 0);
    const uint32_t piece = NN_DEEP ? s->mine : below / BLOCK * NN_SPAN + s->mine;
    const uint32_t stored = NN_ONE || !s->input ? NN_STORED0 : NN_STORED1;
    const uint32_t whole = (NN_DEEP ? stored : BLOCK) * COLUMNS * bytes;
    return s->door[piece % BH_NUM_DRAM_BANKS] + common(3 + s->input) + piece / BH_NUM_DRAM_BANKS * whole +
           (NN_DEEP ? below * COLUMNS * bytes : 0);
}
// The first columns stand in the table of the drafts (buffer 8), the others in one of this product (7).
// Returns whether nothing had to come from GDDR.
BH_INLINE bool stream_read_theirs(const stream_t *s, uint32_t to, uint32_t wide, uint32_t bytes) {
    const uint32_t at = s->at, end = at + wide, before = s->input ? NN_ROWS0 : 0;
    uint32_t theirs = at > s->drafts ? at : s->drafts, ours = at > NN_THEIRS ? at : NN_THEIRS;
    theirs = MIN(theirs, end), ours = MIN(ours, end);
    const bool left = theirs > at && before + s->row < NN_THEIR_ROWS, right = ours < end && before + s->row < NN_NEAR;
    const uint32_t from = left ? theirs : at, until = right ? ours : end, each = COLUMNS - NN_THEIRS;
    if (left)
        bh_noc_async_read(stream_local(bh_cb_read_ptr(8) + before * NN_THEIRS * NN_SIZE0 +
                                       (s->row * NN_THEIRS + at) * bytes),
                          to, (theirs - at) * bytes);
    if (right)
        bh_noc_async_read(stream_local(bh_cb_read_ptr(7) + before * each * NN_SIZE0 +
                                       (s->row * each + ours - NN_THEIRS) * bytes),
                          to + (ours - at) * bytes, (end - ours) * bytes);
    if (from >= until) return true;
    bh_noc_async_read(stream_source(s, bytes) + from * bytes, to + (from - at) * bytes, (until - from) * bytes);
    return false;
}
// Asks for the next block, if it is time for it and there is room.
BH_NOINLINE void stream_open(stream_t *s) {
    if (s->at >= COLUMNS || s->opened - s->closed == NN_AHEAD || (int32_t)(bh_clock() - s->due) < 0) return;
    const uint32_t input = s->input, cb = dense_cb_w(input, bh_noc_index()), bytes = input ? NN_SIZE1 : NN_SIZE0;
    uint32_t waiting = 1;
    for (uint32_t i = s->closed; i < s->opened; ++i) waiting += s->kind[i % NN_AHEAD] == input;
    if (bh_cb_pages_free(cb) < waiting * TILES) return;
    const bool brought = s->turn < NN_BROUGHT;
    if (brought && *bh_l1(s->there) <= s->opened) return;

    const uint32_t wide = MIN(COLUMNS - s->at, (uint32_t)WIDTH), high = MIN(dense_used(input) - s->row, (uint32_t)BLOCK);
    const uint32_t count = high * wide * bytes, to = s->base[input] + s->slot[input] * TILES * bytes;
    const uint32_t near_rows = input ? (NN_NEAR < NN_ROWS0 ? 0 : NN_NEAR - NN_ROWS0) : MIN(NN_NEAR, NN_ROWS0);
    const bool near = s->row < near_rows;
    const uint32_t table = NN_NEAR ? bh_cb_read_ptr(7) + (input ? NN_ROWS0 * COLUMNS * NN_SIZE0 : 0) : 0;
    bool here = true;
    bh_noc_read_set_trid(1 + s->opened % NN_AHEAD);
    if (NN_THEIRS) {
        here = stream_read_theirs(s, to, wide, bytes);
    } else if (NN_SPLIT && near && s->local != ~0u) {
        // The columns are on one or two cores of the draft head, NN_SPLIT on each.
        const uint32_t each = NN_SPLIT ? NN_SPLIT : 1, other = (s->local + s->at) / each, offset = (s->local + s->at) % each;
        const uint32_t start = table + s->row * each * bytes, first = MIN((each - offset) * bytes, count);
        bh_noc_async_read(bh_core_addr(other, start + offset * bytes), to, first);
        if (first < count) bh_noc_async_read(bh_core_addr(other + 1, start), to + first, count - first);
    } else if (!NN_SPLIT && near) {
        bh_noc_async_read(stream_local(table + (s->row * COLUMNS + s->at) * bytes), to, count);
    } else if (brought) {
        const uint32_t place = (input ? dense_blocks(0) * TILES * NN_SIZE0 : 0) + s->row / BLOCK * TILES * bytes;
        bh_noc_async_read(stream_local(s->area + place), to, count);
    } else {
        here = false;
        const uint64_t from = stream_source(s, bytes) + s->at * bytes;
        const uint32_t step = count > 8704 ? (count / 2 + 63) & ~63u : count;
        for (uint32_t i = 0; i < count; i += step) bh_noc_async_read(from + i, to + i, MIN(count - i, step));
    }
    if (++s->slot[input] == (input ? NN_SLOTS1 : NN_SLOTS0)) s->slot[input] = 0;
    s->kind[s->opened++ % NN_AHEAD] = (uint8_t)input;
    if (!here) s->due += NN_PACE;
    stream_advance(s);
}
// Gives the oldest block to the compute kernel, if it is there.
BH_INLINE void stream_close(stream_t *s) {
    if (s->closed == s->opened || !read_came(1 + s->closed % NN_AHEAD)) return;
    bh_cb_push_back(dense_cb_w(s->kind[s->closed % NN_AHEAD], bh_noc_index()), TILES);
    ++s->closed;
    bh_mark(s->closed == 1 ? 6 : 7);
}

// ==== What becomes of the outputs, on NCRISC ====
// `count` outputs go to the cores of the line that have its tiles from `from` on.
BH_NOINLINE void dense_bring(uint32_t from, uint32_t count) {
    bh_cb_wait_front(CB_Y, count);
    for (uint32_t t = 0; t < count; ++t)
        bh_noc_async_write(bh_cb_read_ptr(CB_Y) + t * NN_TILE_Y,
                           bh_core_addr((from + t) / NN_EACH, common(NN_COMMONS - 1) + (from + t) % NN_EACH * NN_TILE_Y),
                           NN_TILE_Y);
}
// A pair on two cores: the right one gives the sum of its first column to the left one.
BH_NOINLINE void dense_finish_halves(uint32_t self, uint32_t flag) {
    const bool left = self % 2 == 0;
    const uint32_t there = bh_cb_write_ptr(CB_OTHER);
    if (left) {
        bh_until(flag, 1);
        bh_cb_push_back(CB_OTHER, 1);
    } else {
        bh_cb_wait_front(CB_GIFT, 1);
        bh_noc_async_write(bh_cb_read_ptr(CB_GIFT), bh_core_addr(self - 1, there), 128 * NN_LINES);
        bh_tell(self - 1, flag, 1);
    }
    dense_bring(self / 2 * COLUMNS + (left ? 0 : dense_outputs(true)), dense_outputs(left));
}
// The cores behind the first part of the inputs send their sums to those of the first part.
BH_NOINLINE void dense_unfold(uint32_t self, uint32_t flag) {
    const uint32_t there = bh_cb_write_ptr(CB_OTHER), part = (self - NN_FIRST) / FIRST_ONES;
    const uint32_t to = NN_FIRST + (self - NN_FIRST) % FIRST_ONES, bytes = COLUMNS * 128 * NN_LINES;
    if (part) {
        bh_cb_wait_front(CB_GIFT, COLUMNS);
        bh_noc_async_write(bh_cb_read_ptr(CB_GIFT), bh_core_addr(to, there + (part - 1) * bytes), bytes);
        bh_tell(to, flag, 1);
    } else {
        bh_until(flag, FOLDS - 1);
        bh_cb_push_back(CB_OTHER, (FOLDS - 1) * COLUMNS);
    }
}
// The outputs belong to other cores, and behind the last ones stand NN_BLANKS zeros. room: free by now
BH_NOINLINE void dense_send_far(uint32_t self, uint32_t room) {
    const uint32_t nth = self - NN_FIRST, blanks = NN_HOME + FIRST_ONES * COLUMNS;
    if (nth < FIRST_ONES) dense_bring(NN_HOME + nth * COLUMNS, COLUMNS);
    if (nth != FIRST_ONES - 1 || !NN_BLANKS) return;
    bh_noc_writes_flushed();
    for (uint32_t i = 0; i < NN_TILE_Y / 4; ++i) bh_l1(room)[i] = 0;
    bh_settle(room + NN_TILE_Y - 4);
    for (uint32_t t = blanks; t < blanks + NN_BLANKS; ++t)
        bh_noc_async_write(room, bh_core_addr(t / NN_EACH, common(NN_COMMONS - 1) + t % NN_EACH * NN_TILE_Y), NN_TILE_Y);
}

// ==== The best words, from all cores to the homes of the rows, on the movers ====
BH_INLINE uint32_t pick_card(void) { return NN_CARDS == 1 ? 0 : *bh_l1(common(0)); }

// The rows go home, one half over each NOC.
BH_NOINLINE void pick_send(uint32_t self, uint32_t room, uint32_t count) {
    const uint32_t side = bh_noc_index(), found = bh_cb_read_ptr(CB_Y), lists = bh_cb_write_ptr(CB_LISTS);
    const uint32_t first = pick_card() * NN_WORDS + 32 * (self * NN_EACH + COLUMNS - PICK_REST);
    bh_cb_wait_front(CB_Y, NN_K == 1 ? (PICK_GROUPS > 1 ? 2 : 1) : PICK_REST);
    bh_mark(9);
    for (uint32_t row = side; row < NN_LINES; row += 2) {
        const uint64_t to = bh_core_addr(row % NN_HOMES, room + PICK_SLOT * (row / NN_HOMES * NN_BUSY + self));
        uint32_t from = lists + PICK_SLOT * row;
        if (NN_K == 1) {
            // The last group is in the second tile. Of equal ones the earlier.
            from = found + 64 * row;
            if (PICK_GROUPS > 1 && keys_at(from)[16 * NN_LINES] > keys_at(from)[0]) from += 64 * NN_LINES;
        } else {
            best_t best;
            if (PICK_GROUPS > 1) best_load(&best, keys_at(from));
            else best_clear(&best);
            best_scan(&best, keys_at(found), NN_LINES, PICK_REST, row, first);
            best_store(&best, from);
        }
        bh_noc_async_write(from, to, PICK_BYTES);
    }
    bh_noc_write_barrier();
    bh_mark(10);
    for (uint32_t row = side; row < NN_LINES; row += 2) bh_raise(row % NN_HOMES, count, 1);
}
// from: the slots of a row, one for each core
BH_NOINLINE void pick_choose(uint32_t row, uint32_t from, uint32_t to, uint32_t result) {
    const uint32_t step = PICK_SLOT / 4;
    best_t best;
    best_clear(&best);
    uint32_t i = 0;
    for (; i + 8 <= NN_BUSY; i += 8) {
        int32_t x[8];
        if (load_eight(keys_at(from) + step * i, step, x) <= best_last(&best)) continue;
        for (uint32_t k = 0; k < 8; ++k)
            if (x[k] > best_last(&best)) best_merge(&best, keys_at(from) + step * (i + k));
    }
    for (; i < NN_BUSY; ++i) best_merge(&best, keys_at(from) + step * i);
    // A draft reads two ranges of the vocabulary.
    for (uint32_t k = 0; NN_GAP && k < PICK_MANY; ++k)
        if (best.word[k] >= (uint32_t)NN_PREFIX) best.word[k] += NN_GAP;
    const bool alone = NN_K == 1 && NN_CARDS == 1;
    if (alone) {
        *bh_l1(to) = best.word[0];
        bh_settle(to);
    } else {
        best_store(&best, to);
    }
    bh_noc_async_write(to, dram_page(result, PICK_PAGE, row, 0), alone ? 4 : PICK_BYTES);
}
BH_NOINLINE void pick_finish(uint32_t self, uint32_t result) {
    const uint32_t room = bh_cb_write_ptr(CB_ROOM), count = bh_semaphore_addr(2);
    if (NN_COMPUTES) pick_send(self, room, count);
    if (bh_noc_index() || self >= NN_HOMES) return;
    const uint32_t mine = (NN_LINES - self + NN_HOMES - 1) / NN_HOMES;
    uint32_t to = (room + PICK_SLOT * mine * NN_BUSY + 63) & ~63u;  // Congruent to the pages in GDDR
    bh_until(count, mine * NN_BUSY);
    bh_mark(11);
    for (uint32_t k = 0; k < mine; ++k, to += PICK_PAGE)
        pick_choose(self + k * NN_HOMES, room + PICK_SLOT * k * NN_BUSY, to, result);
    bh_mark(12);
}

// With NN_BAR all cores first tell the root their best key of each row, and it says how large a key has to be to
// count. Then each core lists only what is larger. Room: the bars of each NOC with a stamp behind them, the best
// keys of all cores at the root, the lists at home.
enum { BARS = 64 + 64, PICK_HALF = NN_LINES / 2, PICK_BEHIND = 2 * BARS + 2 * NN_BUSY * PEAKS_HALF };

// The key of what is NN_BAR less
BH_INLINE int32_t pick_bar(int32_t best) {
    return best == KEY_LEAST ? KEY_LEAST : key_of(f32_sub(bits_of(best), (uint32_t)NN_BAR)) - 1;
}
// If NN_K cores have a word above some key, nothing below it is among the best. Counts the best words of the
// cores in 8 to 16 steps and returns the larger one of such a key and `under`.
BH_NOINLINE int32_t pick_higher(int32_t under, int32_t best, keys_t from, uint32_t step) {
    if (NN_BUSY < PICK_MANY || best == KEY_LEAST) return under;
    const uint32_t range = (uint32_t)best - (uint32_t)under;
    uint32_t shift = 0;
    while (range >> shift >= 16) ++shift;
    uint32_t count[17];
    for (uint32_t i = 0; i < 17; ++i) count[i] = 0;
    for (uint32_t c = 0; c < NN_BUSY; ++c) {
        const int32_t x = from[c * step];
        if (x > under) ++count[((uint32_t)x - (uint32_t)under) >> shift];
    }
    for (uint32_t i = 17, all = 0; i--;)
        if ((all += count[i]) >= PICK_MANY) return i ? (int32_t)((uint32_t)under + (i << shift) - 1) : under;
    return under;
}
BH_NOINLINE bool pick_root_bars(uint32_t room, uint32_t said, uint32_t stand, uint32_t mine, uint32_t result) {
    const uint32_t side = bh_noc_index();
    int32_t best[PICK_HALF];
    for (uint32_t i = 0; i < PICK_HALF; ++i) best[i] = KEY_LEAST;
    for (uint32_t c = 0; c < NN_BUSY; ++c)
        for (uint32_t i = 0; i < mine; ++i) {
            const int32_t x = keys_at(stand + c * PEAKS_HALF)[i];
            if (x > best[i]) best[i] = x;
        }
    if (NN_LATE) {
        // The cards compare their best ones before anybody looks for words.
        const uint32_t to = ((room + PICK_BEHIND + 63) & ~63u) + 32 * NN_LINES * side;
        for (uint32_t i = 0; i < PICK_HALF; ++i) {
            bh_l1(to + 64 * i)[0] = (uint32_t)best[i];
            bh_l1(to + 64 * i)[1] = 0;
        }
        bh_settle(to + 64 * (PICK_HALF - 1) + 4);
        for (uint32_t i = 0; i < PICK_HALF; ++i)
            bh_noc_async_write(to + 64 * i, dram_page(result, 64, 2 * i + side, 0), 8);
        return true;
    }
    for (uint32_t i = 0; i < mine; ++i)
        keys_at(said)[i] = pick_higher(pick_bar(best[i]), best[i], keys_at(stand) + i, PEAKS_HALF / 4);
    stamp_write(bh_l1(said + 64), 1);
    bh_mcast_write(said, bh_mcast_over(0, NN_LAST, said), BARS, NN_LAST + 1 - (NN_ROOT <= NN_LAST));
    return false;
}
BH_NOINLINE void pick_list_above(uint32_t self, uint32_t row, int32_t under, uint32_t room) {
    const uint32_t peaks = bh_cb_write_ptr(CB_PEAKS), from = peaks + PEAKS_LISTS + PICK_SLOT * row;
    const uint32_t first = pick_card() * NN_WORDS + 32 * self * NN_EACH;
    keys_t of = keys_at(peaks) + PEAKS_OF_ROW * row, tiles = keys_at(bh_cb_read_ptr(CB_Y));
    best_t best;
    uint32_t found = 0;
    best_clear(&best);
    for (uint32_t e = 0; e < PEAKS_OF_ROW; e += 8) {
        int32_t x[8];
        load_eight(of + e, 1, x);
        for (uint32_t k = 0; k < 8; ++k)
            if (x[k] > under && x[k] > best_last(&best))
                found += best_scan_eight(&best, keys_eight(tiles, PICK_HEIGHT, row, e + k), first + 8 * (e + k), under);
    }
    best_store(&best, from);
    found = MIN(found, (uint32_t)PICK_MANY);
    // The first KEY_LEAST ends a list.
    bh_noc_async_write(from,
                       bh_core_addr(row % NN_HOMES, room + PICK_BEHIND + PICK_SLOT * (row / NN_HOMES * NN_BUSY + self)),
                       MIN((uint32_t)PICK_SLOT, (8 * (found + 1) + 15) & ~15u));
}
BH_NOINLINE void pick_finish_bar(uint32_t self, uint32_t result) {
    const uint32_t side = bh_noc_index(), room = bh_cb_write_ptr(CB_ROOM), told = bh_semaphore_addr(2 + side);
    const uint32_t count = bh_semaphore_addr(4), table = common(NN_COMMONS - 2), n = table ? *bh_l1(table) : NN_LINES;
    const uint32_t mine = n > side ? (n - side + 1) / 2 : 0, said = room + BARS * side;
    const uint32_t stand = room + 2 * BARS + NN_BUSY * PEAKS_HALF * side, peaks = bh_cb_write_ptr(CB_PEAKS);
    if (NN_COMPUTES) {
        stamp_write(bh_l1(said + 64), 0);
        bh_cb_wait_front(CB_Y, COLUMNS);
        bh_mark(9);
        for (uint32_t row = side; row < 2 * mine; row += 2) {
            keys_t of = keys_at(peaks) + PEAKS_OF_ROW * row, high = keys_at(peaks + peaks_high(row));
            *high = peaks_note(keys_at(bh_cb_read_ptr(CB_Y)), COLUMNS - PICK_REST, PICK_REST, row, of,
                               PICK_GROUPS > 1 ? *high : KEY_LEAST);
            for (uint32_t e = 4 * COLUMNS; e < PEAKS_OF_ROW; ++e) of[e] = KEY_LEAST;
            bh_settle(peaks + peaks_high(row));
        }
        if (mine) bh_noc_async_write(peaks + peaks_high(side), bh_core_addr(NN_ROOT, stand + self * PEAKS_HALF), PEAKS_HALF);
        bh_tell(NN_ROOT, told, 1);
    }
    if (self == NN_ROOT) {
        bh_until(told, NN_BUSY);
        if (pick_root_bars(room, said, stand, mine, result)) return;
    }
    if (NN_LATE) return;
    if (NN_COMPUTES) {
        do bh_invalidate_l1();
        while (!stamp_there(bh_l1(said + 64)));
        bh_mark(10);
        for (uint32_t i = 0; i < mine; ++i) pick_list_above(self, 2 * i + side, keys_at(said)[i], room);
        bh_noc_write_barrier();
        for (uint32_t i = 0; i < mine; ++i) bh_raise((2 * i + side) % NN_HOMES, count, 1);
    }
    if (side || self >= NN_HOMES) return;
    const uint32_t here = (NN_LINES - self + NN_HOMES - 1) / NN_HOMES;
    uint32_t to = (room + PICK_BEHIND + PICK_SLOT * here * NN_BUSY + 63) & ~63u, some = 0;
    for (uint32_t k = 0; k < here; ++k) some += self + k * NN_HOMES < n;
    bh_until(count, some * NN_BUSY);
    bh_mark(11);
    for (uint32_t k = 0; k < here; ++k, to += PICK_PAGE) {
        if (k < some) {
            pick_choose(self + k * NN_HOMES, room + PICK_BEHIND + PICK_SLOT * k * NN_BUSY, to, result);
            continue;
        }
        best_t none;  // A row that the step does not have
        best_clear(&none);
        best_store(&none, to);
        bh_noc_async_write(to, dram_page(result, PICK_PAGE, self + k * NN_HOMES, 0), PICK_BYTES);
    }
    bh_mark(12);
}

// ==== Kernel: the movers of a dense product ====
// The draft head keeps its columns packed: a page of a matrix has all columns of this core for a row of tiles.
BH_NOINLINE void dense_refill(void) {
    static const uint32_t rows[2] = {NN_REFILL, NN_REFILL1}, bytes[2] = {NN_BYTES, NN_BYTES1}, skip[2] = {NN_SKIP, NN_SKIP1};
    uint32_t to = common(0);
    for (uint32_t m = 0; m < 2; to += rows[m] * bytes[m], ++m)
        for (uint32_t row = bh_noc_index(); row < rows[m]; row += 2)
            bh_noc_async_read(dram_page(common(1 + m), skip[m] + bytes[m], row * NN_SPAN + bh_me(), skip[m]),
                              to + row * bytes[m], bytes[m]);
    bh_noc_read_barrier();
}
// Lets the memory go on once this core has its weights. One that reads none waits as long as the others need.
BH_INLINE void dense_told(uint32_t self, uint32_t start) {
    if (!NN_TOLD || bh_noc_index()) return;
    while (!NN_COMPUTES && bh_clock() - start < (uint32_t)NN_READING) {}
    bh_ring_resume(self, NN_TOLD, 3 + (NN_COMPUTES ? INPUTS : 0));
}

void nn_dense_io_main(uint32_t risc) {
    bh_mover_init(risc);
    if (NN_REFILL) {
        dense_refill();
        return;
    }
    bh_mark(0);
    const uint32_t side = bh_noc_index(), start = bh_clock(), self = bh_me(), pieces = input_pieces();
    const uint32_t room = bh_cb_write_ptr(CB_X + side), ready = bh_semaphore_addr(side);
    if (NN_COMPUTES) {
        pushed_t pushed;
        stream_t stream;
        if (self != NN_ROOT) input_expect(room, ready);
        if (NN_RING) pushed_begin(&pushed);
        else stream_begin(&stream, self, start);
        if (self == NN_ROOT && pieces) input_cast(room, ready);
        for (uint32_t there = 0; there < pieces || !(NN_RING ? pushed_done(&pushed) : stream_done(&stream));) {
            if (NN_RING) {
                pushed_poll(&pushed);
            } else {
                stream_open(&stream);
                stream_close(&stream);
            }
            bh_invalidate_l1();
            if (there < pieces && input_here(room, ready, there)) {
                bh_cb_push_back(CB_X + side, input_tiles_of(there));
                bh_mark(there ? 3 : 2);
                ++there;
            }
        }
        bh_noc_read_set_trid(0);
        if (NN_BROUGHT && !NN_RING) *bh_l1(stream.there) = 0;  // For the next product
        dense_told(self, start);
        if (HALVES && side) dense_finish_halves(self, bh_semaphore_addr(2));
        if (FOLDS > 1 && side) dense_unfold(self, bh_semaphore_addr(2));
        if (NN_FAR && side) dense_send_far(self, room);
    } else {
        if (self == NN_ROOT && pieces) input_cast(room, ready);
        dense_told(self, start);
    }
    if (NN_SPLIT) {
        // One row per home. Each processor merges one half of it, in place.
        const uint32_t lists = bh_cb_write_ptr(CB_ROOM), count = bh_semaphore_addr(2);
        if (NN_COMPUTES) pick_send(self, lists, count);
        if (self < NN_HOMES) {
            bh_until(count, 2 * NN_BUSY);
            const uint32_t first = lists + side * NN_BUSY * PICK_SLOT;
            pick_choose(2 * self + side, first, first, common(NN_COMMONS - 1));
        }
    } else if (NN_K && NN_BAR) {
        pick_finish_bar(self, common(NN_COMMONS - 1));
    } else if (NN_K) {
        pick_finish(self, common(NN_COMMONS - 1));
    }
    movers_done();
    bh_mark(8);
}

// ==== Compute ====
#define OPC_SFPAND 0x7E
#define OPC_SFPXOR 0x8D
#define OPC_SFPSHFT2 0x94
#define L_LANE 15  // Constant register with twice the number of the lane
#define SFP_IF_NOT_NEGATIVE 4

BH_INLINE void sfp_load_row(uint32_t l, uint32_t row) {
    bh_tt(BH_TT(BH_OPC_SFPLOAD, l << 20 | BH_SFP_ADDR_MOD_KEEP << 13 | row));
}
// Integers go to Dst with all their bits: mode 4.
BH_INLINE void sfp_store_int(uint32_t l, uint32_t row) {
    bh_tt(BH_TT(BH_OPC_SFPSTORE, l << 20 | 4 << 16 | BH_SFP_ADDR_MOD_KEEP << 13 | row));
}
// The column of a lane in the vector of the even ones: 0, 2, ... 14
BH_INLINE void sfp_column(uint32_t l, uint32_t tmp) {
    bh_sfp_set(tmp, 14);
    bh_sfp_mov(L_LANE, l);
    bh_sfp(OPC_SFPAND, 0, tmp, l, 0);
}
BH_INLINE void sfp_nop(void) { bh_sfp(BH_OPC_SFPNOP, 0, 0, 0, 0); }
// d gets what stands a lane before in the row.
BH_INLINE void sfp_turn(uint32_t c, uint32_t d) {
    bh_sfp(OPC_SFPSHFT2, 0, c, d, 3);
    sfp_nop();
}
BH_INLINE void sfpu_begin(void) {
    bh_math_dst(0);
    bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));
}
// Row of Dst that holds vector i of a tile, in the order of the rows, halves and odd columns
BH_INLINE uint32_t sfpu_row(uint32_t tile, uint32_t four, uint32_t right, uint32_t odd) {
    return 64 * tile + 32 * (four / 4) + 4 * (four % 4) + 16 * right + 2 * odd;
}

BH_INLINE void act_tile(uint32_t a, uint32_t b) {
    if (NN_ACT == 1) bh_sfpu_silu_tile(a);
    if (NN_ACT == 2) bh_sfpu_relu2_tile(a);
    if (NN_ACT == 3) bh_sfpu_silu_glu_tile(a, b, a);
}

// ---- The best words of a group of columns ----
typedef struct {
    uint32_t first, count;  // The word of the first column, and how many columns have one
} words_t;
BH_INLINE words_t pick_words(uint32_t at, uint32_t tiles) {
    const uint32_t before = pick_card() * NN_WORDS, first = 32 * (bh_me() * NN_EACH + at);
    const uint32_t left = (uint32_t)NN_VOCABULARY > before ? NN_VOCABULARY - before : 0;
    const uint32_t end = MIN(left, (uint32_t)NN_WORDS);
    return (words_t){before + first, end <= first ? 0 : MIN(end - first, 32 * tiles)};
}
// Fills the columns behind the first `count` with the lowest number, sign and all magnitude bits.
BH_NOINLINE void pick_cut(uint32_t tiles, uint32_t count) {
    bh_sfp_set(1, ~0u);
    for (uint32_t t = count / 32; t < tiles; ++t)
        for (uint32_t four = 0; four < PICK_HEIGHT / 4; ++four)
            for (uint32_t k = 0; k < 4; ++k) {
                const uint32_t row = sfpu_row(t, four, k / 2, k % 2), left = t == count / 32 ? count % 32 : 0;
                const int32_t limit = (int32_t)left - (int32_t)(16 * (k / 2) + k % 2);
                if (limit > 14) continue;
                if (limit > 0) {
                    sfp_column(2, 3);
                    bh_sfp(BH_OPC_SFPIADD, (uint32_t)-limit, 2, 2, 5);
                    bh_sfp_if(2, SFP_IF_NOT_NEGATIVE);
                    sfp_store_int(1, row);
                    bh_sfp_endif();
                } else {
                    sfp_store_int(1, row);
                }
            }
}
// The numbers in register l become keys. Needs INT32_MAX in L7.
BH_INLINE void sfp_key(uint32_t l) {
    bh_sfp_if(l, BH_SFP_IF_NEGATIVE);
    bh_sfp(OPC_SFPXOR, 0, 7, l, 0);
    bh_sfp_endif();
}
BH_INLINE void sfp_largest_of_row(uint32_t l, uint32_t tmp) {
    for (uint32_t by = 4; by; by /= 2) {
        bh_sfp_mov(l, tmp);
        for (uint32_t i = 0; i < by; ++i) sfp_turn(tmp, tmp);
        bh_sfp_sort(tmp, l);
        sfp_nop();
    }
}
// Tile 0 gets the best key of each row in its even columns and the word in the odd ones.
BH_NOINLINE void pick_find(uint32_t tiles, words_t w) {
    bh_sfp_set(7, INT32_MAX);
    for (uint32_t four = 0; four < PICK_HEIGHT / 4; ++four) {
        if (!w.count) {
            bh_sfp_set(0, 1u << 31);
            sfp_store_int(0, 4 * four);
            sfp_store_int(BH_L_ZERO, 4 * four + 2);
            continue;
        }
        sfp_load_row(0, sfpu_row(0, four, 0, 0));
        bh_sfp_mov(BH_L_ZERO, 1);
        for (uint32_t i = 1; i < 4 * tiles; ++i) {
            sfp_load_row(2, sfpu_row(i / 4, four, i % 4 / 2, i % 2));
            bh_sfp_mad(BH_L_ONE, 0, 2, 3, BH_MAD_NEG_C);  // best - x is below 0 where x is better.
            bh_sfp_if(3, BH_SFP_IF_NEGATIVE);
            bh_sfp_mov(2, 0);
            bh_sfp_set(1, 32 * (i / 4) + 16 * (i % 4 / 2) + i % 2);
            bh_sfp_endif();
        }
        bh_sfp_mov(0, 4);
        sfp_largest_of_row(4, 3);
        // Of the lanes with the largest number the lowest word: with the sign it is the largest one.
        sfp_column(5, 6);
        bh_sfp(BH_OPC_SFPIADD, 0, 1, 5, 4);
        bh_sfp_set(6, 1u << 31 | w.first);
        bh_sfp(BH_OPC_SFPIADD, 0, 6, 5, 4);
        bh_sfp(OPC_SFPXOR, 0, 4, 0, 0);
        bh_sfp_if(0, BH_SFP_IF_NONZERO);
        bh_sfp_set(5, ~0u);
        bh_sfp_endif();
        sfp_largest_of_row(5, 3);
        bh_sfp(OPC_SFPAND, 0, 7, 5, 0);
        sfp_key(4);
        sfp_store_int(4, 4 * four);
        sfp_store_int(5, 4 * four + 2);
    }
}
BH_NOINLINE void pick_math(uint32_t tiles, words_t w) {
    sfpu_begin();
    if (w.count < 32 * tiles && (NN_K > 1 || w.count)) pick_cut(tiles, w.count);
    if (NN_K == 1) {
        pick_find(tiles, w);
        return;
    }
    bh_sfp_set(7, INT32_MAX);
    for (uint32_t i = 0; i < tiles * PICK_HEIGHT; ++i) {
        const uint32_t v = i % PICK_HEIGHT, row = sfpu_row(i / PICK_HEIGHT, v / 4, v % 4 / 2, v % 2);
        sfp_load_row(0, row);
        sfp_key(0);
        sfp_store_int(0, row);
    }
}
// On PACK: what the packer has written of a group goes to the best ones so far.
BH_NOINLINE void pick_keep(uint32_t at) {
    bh_tensix_sync();
    bh_invalidate_l1();
    const uint32_t tiles = bh_cb_write_ptr(CB_Y);
    if (NN_BAR) {
        const uint32_t peaks = bh_cb_write_ptr(CB_PEAKS), table = common(1), live = table ? *bh_l1(table) : PICK_HEIGHT;
        for (uint32_t r = 0; r < live && r < PICK_HEIGHT; ++r) {
            keys_t high = keys_at(peaks + peaks_high(r));
            *high = peaks_note(keys_at(tiles), at, WIDTH, r, keys_at(peaks) + PEAKS_OF_ROW * r, at ? *high : KEY_LEAST);
            bh_settle(peaks + peaks_high(r));
        }
    } else if (NN_K == 1) {
        keys_t best = keys_at(tiles);
        for (uint32_t r = 0; r < 16 * PICK_HEIGHT; r += 16) {
            if (best[16 * PICK_HEIGHT + r] <= best[r]) continue;  // Of equal ones the earlier stays.
            best[r] = best[16 * PICK_HEIGHT + r];
            best[r + 1] = best[16 * PICK_HEIGHT + r + 1];
        }
        bh_settle(tiles);
    } else {
        const uint32_t lists = bh_cb_write_ptr(CB_LISTS), first = pick_words(at, WIDTH).first;
        for (uint32_t r = 0; r < PICK_HEIGHT; ++r) {
            best_t best;
            if (at) best_load(&best, keys_at(lists + PICK_SLOT * r));
            else best_clear(&best);
            best_scan(&best, keys_at(tiles), PICK_HEIGHT, WIDTH, r, first);
            best_store(&best, lists + PICK_SLOT * r);
        }
    }
}
BH_NOINLINE void pick_group(uint32_t at) {
    const bool last = at + WIDTH >= COLUMNS;
    const uint32_t tiles = last ? PICK_REST : WIDTH;
    if (bh_is_math()) pick_math(tiles, pick_words(at, tiles));
    bh_tile_regs_commit();
    if (at == 0) bh_cb_reserve_back(CB_Y, NN_K == 1 ? 2 : NN_BAR ? COLUMNS : WIDTH);
    bh_tile_regs_wait();
    if (NN_K == 1) bh_pack_tile_at(0, CB_Y, at > 0);
    else
        for (uint32_t t = 0; t < tiles; ++t) bh_pack_tile_at(t, CB_Y, (NN_BAR ? at : 0) + t);
    bh_tile_regs_release();
    if (last) bh_cb_push_back(CB_Y, NN_BAR ? COLUMNS : NN_K > 1 ? PICK_REST : at ? 2 : 1);
    else if (bh_is_pack() && (NN_K > 1 || at)) pick_keep(at);
}

// ---- The product ----
// Dst keeps the sums over all inputs until the columns of a group are done: with eight columns in FP32 it needs
// BH_DST_ACCUM and BH_DST_SYNC_FULL.
BH_INLINE void dense_write(uint32_t cb, uint32_t count, uint32_t step) {
    bh_tile_regs_commit();
    bh_cb_reserve_back(cb, count);
    bh_tile_regs_wait();
    for (uint32_t t = 0; t < count; ++t) bh_pack_tile(t * step, cb);
    bh_tile_regs_release();
    bh_cb_push_back(cb, count);
}
BH_NOINLINE void dense_write_halves(void) {
    const bool left = bh_me() % 2 == 0;
    for (uint32_t c = !left; c + 1 < COLUMNS; c += 2) act_tile(c, c + 1);
    if (left) {
        bh_cb_wait_front(CB_OTHER, 1);
        bh_copy_init(CB_OTHER);
        bh_copy_tile(CB_OTHER, 0, COLUMNS);
        act_tile(COLUMNS - 1, COLUMNS);
    }
    bh_tile_regs_commit();
    bh_tile_regs_wait();
    for (uint32_t c = !left; c < COLUMNS; c += 2) bh_pack_tile(c, CB_Y);
    if (!left) {
        bh_reconfig_pack(CB_GIFT);
        bh_pack_tile(0, CB_GIFT);
        bh_cb_push_back(CB_GIFT, 1);
    }
    bh_tile_regs_release();
    bh_cb_push_back(CB_Y, dense_outputs(left));
}
// Adds what the cores of the other parts have sent.
BH_NOINLINE void dense_take_others(void) {
    const uint32_t count = (FOLDS - 1) * COLUMNS;
    bh_cb_wait_front(CB_OTHER, count);
    bh_copy_init(CB_OTHER);
    for (uint32_t t = 0; t < count; ++t) bh_copy_tile(CB_OTHER, t, COLUMNS + t);
    for (uint32_t t = 0; t < count; ++t) bh_sfpu_add_tile(t % COLUMNS, COLUMNS + t, t % COLUMNS);
}
BH_INLINE void dense_wait_input(uint32_t rows) {
    for (uint32_t noc = 0; noc < 2; ++noc) {
        const uint32_t n = dense_arrived(noc, rows);
        if (n) bh_cb_wait_front(CB_X + noc, n);
    }
}
// Rows row..row+high of a matrix, whose weights stand in buffer w, times their inputs. base: input of row 0
BH_INLINE void dense_block(uint32_t w, uint32_t base, uint32_t row, uint32_t high, uint32_t wide, bool first) {
    for (uint32_t k = 0, steps; k < high; k += steps) {
        const uint32_t from = dense_when(base + row + k), cb = CB_X + from / PORTION % 2;
        const uint32_t left = PORTION - from % PORTION, rest = OF_PART - (base + row + k) % OF_PART;
        steps = MIN(left, high - k);
        steps = MIN(steps, rest);
        dense_wait_input(from + steps);
        if (first && k == 0) bh_mark(1);
        // Stamps stand between the pieces.
        if (bh_is_unpack()) bh_cbs[cb].read += dense_stamps(from);
        for (uint32_t s = 0; s < steps; ++s)
            bh_matmul_block(cb, w, dense_inside(from) + s, (k + s) * wide, 0, wide, 1, 1);
        if (bh_is_unpack()) bh_cbs[cb].read -= dense_stamps(from);
    }
}
BH_INLINE void dense_init(uint32_t input, uint32_t wide) {
    bh_matmul_init(CB_X, dense_cb_w(input, 0), 0, wide, 1, 1);
    if (NN_TWO >> input & 1) bh_two_bit_srca(dense_cb_w(input, 0));
}

void nn_dense_compute_main(uint32_t risc) {
    bh_compute_init(risc);
    bh_mark(0);
    if (!NN_COMPUTES) {
        // Zeros where the line has no matrix
        bh_compute_hw_startup(CB_X, CB_X, CB_Y);
        for (uint32_t at = 0; at < NN_EACH; at += 8) {
            bh_tile_regs_acquire();
            dense_write(CB_Y, MIN(NN_EACH - at, 8), 1);
        }
        bh_mark(2);
        return;
    }
    const uint32_t part = FOLDS > 1 ? (bh_me() - NN_FIRST) / FIRST_ONES * dense_used(0) : 0;
    bh_compute_hw_startup(dense_cb_w(0, 0), CB_X, part ? CB_GIFT : CB_Y);
    dense_init(0, WIDTH);
    if (NN_RING && bh_is_unpack()) {
        // The buffer of the weights is the ring, from the first block of this matrix on.
        bh_cb_t *cb = &bh_cbs[dense_cb_w(0, 0)];
        cb->start = common(0);
        cb->limit = common(0) + NN_RING / (TILES * NN_SIZE0) * (TILES * NN_SIZE0);
        cb->read = common(1);
    }
    bh_span_t weights = {0, 0};
    uint32_t turn = 0;
    for (uint32_t at = 0, last = WIDTH; at < COLUMNS; at += WIDTH) {
        const uint32_t wide = MIN(COLUMNS - at, (uint32_t)WIDTH);
        bh_tile_regs_acquire();
        for (uint32_t input = 0, base = part; input < INPUTS; base += dense_rows[input], ++input) {
            if (INPUTS == 2 || wide != last) {
                dense_init(input, wide);
                last = wide;
            }
            for (uint32_t row = 0; row < dense_used(input); row += BLOCK, ++turn) {
                const uint32_t w = dense_cb_w(input, turn % 2);
                bh_span_begin(&weights);
                bh_cb_wait_front(w, TILES);
                bh_span_end(&weights);
                dense_block(w, base, row, MIN(dense_used(input) - row, (uint32_t)BLOCK), wide, turn == 0);
                bh_cb_pop_front(w, TILES);
            }
        }
        if (HALVES) {
            dense_write_halves();
            continue;
        }
        if (FOLDS > 1) {
            if (part) {
                dense_write(CB_GIFT, COLUMNS, 1);
                continue;
            }
            dense_take_others();
        }
        for (uint32_t c = 0; c < wide; c += OPERANDS) act_tile(c, c + 1);
        if (NN_K) pick_group(at);
        else dense_write(CB_Y, wide / OPERANDS, OPERANDS);
    }
    bh_mark_span(3, &weights);
    // Zeros behind the rows of the matrix
    for (; NN_RING && turn < NN_STORED0 / BLOCK; ++turn) {
        bh_cb_wait_front(dense_cb_w(0, 0), TILES);
        bh_cb_pop_front(dense_cb_w(0, 0), TILES);
    }
    bh_mark(2);
}

// ==== A core that computes one column of tiles of a product by itself ====
// It takes x from the line, or from two casters with NN_CAST, and its column of the matrix from GDDR. Both movers
// bring a part of every page, each over its own NOC, and hand it over in a buffer of its own; the two buffers
// have the same memory. Of every NN_PERIOD cores NN_SHARE compute, from NN_FIRST on.
enum {
    COLUMN_PAGE = 8,                                               // Tiles of a page
    COLUMN_PIECE = (NN_INPUTS / COLUMN_PAGE + 3) / 4 * COLUMN_PAGE,  // Of x
    COLUMN_ASKED = 15                                              // Transaction ID of the reads of x
};
BH_INLINE uint32_t column_number(uint32_t core) {
    return (core - NN_FIRST) / NN_PERIOD * NN_SHARE + (core - NN_FIRST) % NN_PERIOD;
}
// The i-th of n cores begins with another tile than the others, so that not all stand at the same door.
BH_NOINLINE void column_ask(uint32_t x, uint32_t to, uint32_t i, uint32_t n) {
    if (!NN_CAST) {
        bh_noc_read_set_trid(COLUMN_ASKED);
        for (uint32_t k = 0; k < NN_INPUTS; ++k) {
            const uint32_t t = (k + i * NN_INPUTS / n) % NN_INPUTS;
            bh_noc_async_read(bh_core_addr(t / NN_EACH, x + t % NN_EACH * NN_BYTES), to + t * NN_BYTES, NN_BYTES);
        }
    }
    bh_mark(1);
}
// The input that goes with page p of the matrix. The two casters have a flag each.
BH_INLINE void column_give_x(uint32_t cb, uint32_t p) {
    if (!NN_CAST) {
        if (!p) bh_cb_push_back(cb, NN_INPUTS);
        return;
    }
    const uint32_t piece = COLUMN_PIECE ? COLUMN_PIECE : 1, i = p * COLUMN_PAGE / piece;
    if (p * COLUMN_PAGE % piece) return;
    bh_until(bh_semaphore_addr(1 + i % 2), 1 + i / 2);
    bh_cb_push_back(cb, MIN(NN_INPUTS - p * COLUMN_PAGE, piece));
}
BH_INLINE void column_hand_over(uint32_t cb, uint32_t p, uint32_t depth, bool with_x) {
    if (!p) bh_noc_read_barrier_trid(COLUMN_ASKED);
    if (with_x) column_give_x(0, p);
    if (!p) bh_mark(2);
    if (depth) bh_noc_read_barrier_trid(1 + p % depth);
    bh_cb_push_back(cb, COLUMN_PAGE);
}
// Column i of the matrix. An odd number of pages lets the columns begin in different banks.
BH_NOINLINE void column_read(uint32_t cb, uint32_t matrix, uint32_t i, bool with_x) {
    const uint32_t pages = NN_INPUTS / COLUMN_PAGE, stride = pages | 1, depth = NN_CAST ? 6 : 14;
    bh_cb_reserve_back(cb, NN_INPUTS);
    if (NN_BROUGHT) {
        // The memory has brought the column already and counts its pages in this word.
        bh_noc_read_set_trid(0);
        bh_noc_read_barrier_trid(COLUMN_ASKED);
        bh_until(matrix, pages);
        for (uint32_t p = 0; p < pages; ++p) column_hand_over(cb, p, 0, with_x);
        bh_mark(3);
        return;
    }
    const uint32_t split = NN_SPLIT_PAGE ? NN_SPLIT_PAGE : NN_PAGE / 2;
    const uint32_t offset = bh_noc_index() * split, part = bh_noc_index() ? NN_PAGE - split : split;
    const uint32_t to = bh_cb_write_ptr(cb) + offset;
    for (uint32_t p = 0; p < pages; ++p) {
        if (p >= depth) column_hand_over(cb, p - depth, depth, with_x);
        bh_noc_read_set_trid(1 + p % depth);
        bh_noc_async_read(dram_page(matrix, NN_PAGE, i * stride + p, offset), to + p * NN_PAGE, part);
    }
    for (uint32_t p = pages > depth ? pages - depth : 0; p < pages; ++p) column_hand_over(cb, p, depth, with_x);
    bh_noc_read_set_trid(0);
    bh_mark(3);
}

BH_NOINLINE void column_io(void) {
    bh_mark(0);
    const uint32_t start = bh_clock(), matrix = common(1), i = column_number(bh_me());
    if (bh_noc_index() == 1) {
        while (bh_clock() - start < (uint32_t)NN_LATER) {}
        column_read(2, matrix, i, false);
        return;
    }
    bh_cb_reserve_back(0, NN_INPUTS);
    column_ask(common(0), bh_cb_write_ptr(0), i, NN_OUTPUTS);
    while (bh_clock() - start < (uint32_t)NN_LATER) {}
    column_read(1, matrix, i, true);
    if (NN_TOLD) bh_ring_resume(bh_me(), NN_TOLD, NN_COMMONS - 3 * NN_TOLD);
    bh_cb_wait_front(16, 1);
    if (NN_BROUGHT) {
        // Both movers have seen the word, and the next pages come only when somebody asks for them.
        *bh_l1(matrix) = 0;
        bh_settle(matrix);
    }
    uint32_t core = i / NN_EACH_OUT, at = i % NN_EACH_OUT;
    if (NN_PARTS_OWN) {
        core = NN_PARTS_FIRST + i / NN_PARTS_EACH;
        at = *bh_l1(common(3)) * NN_PARTS_EACH + i % NN_PARTS_EACH;
    }
    bh_noc_async_write(bh_cb_read_ptr(16), bh_core_addr(core, common(2) + at * NN_BYTES), NN_BYTES);
    movers_done();
    bh_mark(4);
}

// The casters of x: the mover on NOC `side` brings every other piece and gives it to all cores of the rectangle.
BH_INLINE uint32_t cast_end(uint32_t p) { return MIN((p + 1) * COLUMN_PIECE, (uint32_t)NN_INPUTS); }
BH_NOINLINE void column_cast(void) {
    bh_mark(0);
    const uint32_t side = bh_noc_index(), line = common(0), room = bh_cb_write_ptr(0);
    bh_cb_reserve_back(0, NN_INPUTS);
    for (uint32_t p = side; p * COLUMN_PIECE < NN_INPUTS; p += 2) {
        bh_noc_read_set_trid(1 + p / 2);
        for (uint32_t k = p * COLUMN_PIECE, stop; k < cast_end(p); k = stop) {
            stop = MIN(k + NN_EACH - k % NN_EACH, cast_end(p));
            bh_noc_async_read(bh_core_addr(k / NN_EACH, line + k % NN_EACH * NN_BYTES), room + k * NN_BYTES,
                              (stop - k) * NN_BYTES);
        }
    }
    bh_mark(1);
    bh_noc_read_set_trid(0);
    for (uint32_t p = side; p * COLUMN_PIECE < NN_INPUTS; p += 2) {
        const uint32_t k = p * COLUMN_PIECE, from = room + k * NN_BYTES;
        while (!read_came(1 + p / 2)) {}
        bh_mcast_write(from, bh_mcast_over(NN_FIRST, NN_LAST, from), (cast_end(p) - k) * NN_BYTES, NN_DESTS);
        bh_tell_all(NN_FIRST, NN_LAST, bh_semaphore_addr(1 + side), 1 + p / 2, NN_DESTS);
        if (p == side) bh_mark(2);
    }
    bh_noc_write_barrier();
    bh_mark(3);
    // No two casters on NOC 0 at once: the next one waits for what this core computes, and x is committed to that
    // only when all replies of the first caster are there.
    if (side == 0) {
        bh_raise(NN_ROOT, bh_semaphore_addr(3), 1);
        if (NN_TOLD) bh_ring_resume(bh_me(), NN_TOLD, 1);
        bh_noc_atomic_barrier();
    } else {
        bh_until(bh_semaphore_addr(3), 1);
        bh_cb_push_back(0, NN_INPUTS);
    }
}

void nn_column_io_main(uint32_t risc) {
    bh_mover_init(risc);
#ifdef NN_CASTER
    column_cast();
#else
    column_io();
#endif
}

void nn_column_compute_main(uint32_t risc) {
    bh_compute_init(risc);
    bh_compute_hw_startup(1, 0, 16);
    bh_matmul_init(0, 1, 0, 1, 1, NN_INPUTS);
    bh_tile_regs_acquire();
    for (uint32_t k = 0; k < NN_INPUTS; k += COLUMN_PAGE) {
        // Buffers 1 and 2 are the same memory: a page is there when both movers have said so.
        for (uint32_t cb = 0; cb < 3; ++cb) bh_cb_wait_front(cb, k + COLUMN_PAGE);
        for (uint32_t i = k; i < k + COLUMN_PAGE; ++i) bh_matmul_block(0, 1, i, i, 0, 1, 1, NN_INPUTS);
    }
    dense_write(16, 1, 1);
}

// ==== The best words of a coarse product once more, with the matrix itself ====
// Every row has a list of its best NN_MANY words by a copy of the matrix in fewer bits. A core reads the column of
// each word that is not much worse than the first one, and sends what the word gets to the home of the row.
// Unit u is word u / NN_ROWS of the list of row u % NN_ROWS.
enum {
    AGAIN_HEIGHT = NN_TILE / 64 ? NN_TILE / 64 : 1,
    AGAIN_UNITS = NN_ROWS * NN_MANY,
    AGAIN_MINE = (AGAIN_UNITS + NN_WORKERS - 1) / NN_WORKERS,
    AGAIN_HOMES = NN_ROWS < NN_ALL ? NN_ROWS : NN_ALL,
    AGAIN_LIST = (8 * NN_MANY + 63) & ~63,
    AGAIN_CB_W = 2,
    AGAIN_CB_LISTS = 4,
    AGAIN_CB_PLAN = 5,
    AGAIN_CB_ROOM = 6
};
typedef struct {
    uint32_t row, place, word;
} unit_t;
typedef struct {
    unit_t unit[AGAIN_MINE];
    uint32_t count, all;  // Units to compute come first.
} again_plan_t;

BH_INLINE bool again_worker(uint32_t self) { return self % NN_APART == 0 && self / NN_APART < NN_WORKERS; }
BH_INLINE uint32_t again_first(void) { return bh_noc_index() ? PORTION : 0; }
BH_INLINE uint32_t again_count(uint32_t noc) { return noc ? TOTAL - PORTION : PORTION; }

BH_NOINLINE void again_make_plan(again_plan_t *p, uint32_t self) {
    const uint32_t room = bh_cb_write_ptr(AGAIN_CB_LISTS) + bh_noc_index() * AGAIN_MINE * AGAIN_LIST;
    p->count = p->all = 0;
    for (uint32_t u = self; u < AGAIN_UNITS; u += NN_WORKERS) {
        p->unit[p->all] = (unit_t){u % NN_ROWS, u / NN_ROWS, 0};
        bh_noc_async_read(dram_page(common(2), AGAIN_LIST, u % NN_ROWS, 0), room + AGAIN_LIST * p->all++, AGAIN_LIST);
    }
    bh_noc_read_barrier();
    const uint32_t live = common(5) ? *bh_l1(common(5)) : NN_ROWS;
    unit_t left[AGAIN_MINE];
    uint32_t others = 0;
    for (uint32_t i = 0; i < p->all; ++i) {
        keys_t from = keys_at(room + AGAIN_LIST * i);
        unit_t u = p->unit[i];
        const int32_t first = from[0], key = from[2 * u.place];
        u.word = (uint32_t)from[2 * u.place + 1];
        bool near = u.row < live && key != KEY_LEAST;
        // Even a full list of ties in the copy can have a single winner in the matrix itself.
        if (near) near = key_of(f32_sub(bits_of(first), bits_of(key))) <= key_of((uint32_t)NN_REACH);
        if (near) p->unit[p->count++] = u;
        else left[others++] = u;
    }
    for (uint32_t i = 0; i < others; ++i) p->unit[p->count + i] = left[i];
}
// The inputs of this NOC in the column of tiles that has this word
BH_NOINLINE void again_read(uint32_t word) {
    const uint32_t side = bh_noc_index(), first = again_first(), count = again_count(side), piece = BLOCK * COLUMNS * NN_SIZE;
    const uint32_t column = (word - pick_card() * NN_WORDS) / 32, core = column / COLUMNS, at = column % COLUMNS;
    bh_cb_reserve_back(AGAIN_CB_W + side, count);
    uint32_t to = bh_cb_write_ptr(AGAIN_CB_W + side);
    for (uint32_t i = first; i < first + count; ++i, to += NN_SIZE)
        bh_noc_async_read(dram_page(common(3), piece, i / BLOCK * NN_SPAN + core, (i % BLOCK * COLUMNS + at) * NN_SIZE), to,
                          NN_SIZE);
    bh_noc_read_barrier();
    bh_cb_push_back(AGAIN_CB_W + side, count);
}
BH_INLINE uint32_t again_slot(uint32_t row, uint32_t place) {
    return bh_cb_write_ptr(AGAIN_CB_ROOM) + 16 * (row / AGAIN_HOMES * NN_MANY + place);
}
BH_INLINE void again_answer(const unit_t *u, uint32_t out, int32_t key) {
    bh_l1(out)[0] = (uint32_t)key;
    bh_l1(out)[1] = u->word;
    bh_settle(out + 4);
    bh_noc_async_write(out, bh_core_addr(u->row % AGAIN_HOMES, again_slot(u->row, u->place)), 16);
}
// Takes a tile of outputs from the compute kernel and answers with the number of the unit's word.
BH_INLINE void again_take(const unit_t *u, uint32_t out) {
    const uint32_t c = u->word % 32, r = u->row;
    bh_cb_wait_front(CB_Y, 1);
    const uint32_t at = AGAIN_HEIGHT == 8 ? c / 16 * 128 + r * 16 + c % 16 : (r / 16 * 2 + c / 16) * 256 + r % 16 * 16 + c % 16;
    again_answer(u, out, key_of(bh_l1(bh_cb_read_ptr(CB_Y))[at]));
    bh_cb_pop_front(CB_Y, 1);
}
// The best word of a row, to its page of the result
BH_NOINLINE void again_finish(uint32_t row) {
    const uint32_t behind = 16 * ((NN_ROWS + AGAIN_HOMES - 1) / AGAIN_HOMES * NN_MANY);
    const uint32_t to = bh_cb_write_ptr(AGAIN_CB_ROOM) + behind + 64 * (row / AGAIN_HOMES);
    int32_t best = KEY_LEAST;
    uint32_t word = 0;
    for (uint32_t i = 0; i < NN_MANY; ++i) {
        keys_t that = keys_at(again_slot(row, i));
        const int32_t key = that[0];
        const uint32_t w = (uint32_t)that[1];
        if (key > best || (key == best && w < word)) best = key, word = w;
    }
    if (NN_GAP && word >= (uint32_t)NN_PREFIX) word += NN_GAP;
    if (NN_CARDS > 1) bh_l1(to)[0] = (uint32_t)best;
    bh_l1(to)[NN_CARDS > 1] = word;
    bh_settle(to + 4 * (NN_CARDS > 1));
    bh_noc_async_write(to, dram_page(common(4), 64, row, 0), NN_CARDS == 1 ? 4 : 8);
}
BH_NOINLINE void again_work(uint32_t self, uint32_t ready, uint32_t come) {
    const uint32_t side = bh_noc_index(), out = bh_cb_write_ptr(AGAIN_CB_LISTS) + 2 * AGAIN_MINE * AGAIN_LIST;
    again_plan_t plan;
    again_make_plan(&plan, self / NN_APART);
    bh_mark(1);
    if (side == 0) {
        *bh_l1(bh_cb_write_ptr(AGAIN_CB_PLAN)) = plan.count;
        bh_settle(bh_cb_write_ptr(AGAIN_CB_PLAN));
        bh_cb_push_back(AGAIN_CB_PLAN, 1);
        for (uint32_t i = plan.count; i < plan.all; ++i) again_answer(&plan.unit[i], out + 16 * i, KEY_LEAST);
    }
    uint32_t told = 0;
    for (uint32_t i = 0; i < plan.count; ++i) {
        again_read(plan.unit[i].word);
        if (i == 0) {
            bh_mark(2);
            bh_until(ready, input_pieces());
            bh_cb_push_back(CB_X + side, again_count(side));
            bh_mark(3);
        }
        for (; side == 0 && bh_cb_pages_available(CB_Y); ++told) again_take(&plan.unit[told], out + 16 * told);
    }
    if (side) return;
    for (; told < plan.count; ++told) again_take(&plan.unit[told], out + 16 * told);
    bh_noc_write_barrier();
    bh_mark(4);
    for (uint32_t i = 0; i < plan.all; ++i) bh_raise(plan.unit[i].row % AGAIN_HOMES, come, 1);
}

// The input comes as one piece on each NOC, so NN_STAMPED has to be off.
void nn_again_io_main(uint32_t risc) {
    bh_mover_init(risc);
    bh_mark(0);
    const uint32_t side = bh_noc_index(), self = bh_me(), ready = bh_semaphore_addr(side), come = bh_semaphore_addr(2);
    if (self == NN_ROOT) input_cast(bh_cb_write_ptr(CB_X + side), ready);
    if (again_worker(self)) again_work(self, ready, come);
    if (side == 0 && self < AGAIN_HOMES) {
        const uint32_t here = (NN_ROWS - self + AGAIN_HOMES - 1) / AGAIN_HOMES;
        bh_until(come, here * NN_MANY);
        for (uint32_t k = 0; k < here; ++k) again_finish(self + k * AGAIN_HOMES);
        bh_mark(5);
    }
    movers_done();
    bh_mark(6);
}

void nn_again_compute_main(uint32_t risc) {
    bh_compute_init(risc);
    if (!again_worker(bh_me())) return;
    bh_compute_hw_startup(AGAIN_CB_W, CB_X, CB_Y);
    bh_matmul_init(CB_X, AGAIN_CB_W, 0, 1, 1, 1);
    // UNPACK sees the buffer and tells the others how many products there are.
    uint32_t count = 0;
    if (bh_is_unpack()) {
        bh_cb_wait_front(AGAIN_CB_PLAN, 1);
        count = *bh_l1(bh_cb_read_ptr(AGAIN_CB_PLAN));
        bh_reg_write(BH_TENSIX_MAILBOX(2), count);
        bh_reg_write(BH_TENSIX_MAILBOX(3), count);
    } else {
        count = bh_reg_read(BH_TENSIX_MAILBOX(1));
    }
    for (uint32_t n = 0; n < count; ++n) {
        bh_tile_regs_acquire();
        for (uint32_t s = 0; s < 2; ++s) {
            const uint32_t inputs = again_count(s);
            if (!inputs) continue;
            bh_cb_wait_front(CB_X + s, inputs);
            bh_cb_wait_front(AGAIN_CB_W + s, inputs);
            for (uint32_t i = 0; i < inputs; ++i) bh_matmul_block(CB_X + s, AGAIN_CB_W + s, i, i, 0, 1, 1, 1);
            bh_cb_pop_front(AGAIN_CB_W + s, inputs);
        }
        dense_write(CB_Y, 1, 1);
    }
}

// ==== Rings of weights that nobody uses this time ====
// Tells the memory of room in NN_RINGS rings that it does not know of yet, takes units out of them and throws
// these away: from all rings at once, because the memory pushes for them in turn. Three common arguments for each
// ring: its page, the units of room, and those to take.
void nn_ahead_main(uint32_t risc) {
    bh_mover_init(risc);
    BH_L1_PTR sent[NN_RINGS];
    BH_L1_PTR taken[NN_RINGS];
    uint32_t rest[NN_RINGS], left = 0;
    for (uint32_t r = 0; r < NN_RINGS; ++r) {
        const uint32_t config = common(3 * r);
        sent[r] = bh_l1(config + bh_l1(config)[7]);
        taken[r] = bh_l1(config + bh_l1(config)[8]);
        bh_ring_tell(config, common(3 * r + 1));
        rest[r] = common(3 * r + 2);
        left += rest[r] > 0;
    }
    while (left) {
        bh_invalidate_l1();
        for (uint32_t r = 0; r < NN_RINGS; ++r) {
            const uint32_t there = *sent[r] - *taken[r], n = MIN(there, rest[r]);
            if (!n) continue;
            *taken[r] = *taken[r] + n;
            bh_ring_tell(common(3 * r), n);
            rest[r] -= n;
            left -= rest[r] == 0;
        }
    }
    bh_noc_atomic_barrier();
}

// ==== Single rows of tiles in BF16 ====
#define ROW_NONE 0xFFFFFFFFu  // Position of a row that is not there
enum { ROW_HALF = 32, ROW_WHOLE = 64, ROW_TILE = 2048 };

// Where the left half of a row is in a tile of 32 rows or of 8. The right half is a face further.
BH_INLINE uint32_t row_left(uint32_t row, uint32_t height) {
    return height == 32 ? (row / 16 * 32 + row % 16) * ROW_HALF : row * ROW_HALF;
}
BH_INLINE uint32_t row_face(uint32_t height) { return (height == 32 ? 16 : 8) * ROW_HALF; }
BH_INLINE void row_copy(uint32_t to, uint32_t from) {
    for (uint32_t i = 0; i < ROW_HALF / 4; ++i) bh_l1(to)[i] = bh_l1(from)[i];
}
BH_NOINLINE void row_put(uint32_t tile, uint32_t height, uint32_t row, uint32_t from) {
    row_copy(tile + row_left(row, height), from);
    row_copy(tile + row_left(row, height) + row_face(height), from + ROW_HALF);
}
BH_NOINLINE void row_take(uint32_t tile, uint32_t height, uint32_t row, uint32_t to) {
    row_copy(to, tile + row_left(row, height));
    row_copy(to + ROW_HALF, tile + row_left(row, height) + row_face(height));
}
BH_NOINLINE void row_clear(uint32_t tile, uint32_t height, uint32_t row) {
    for (uint32_t i = 0; i < ROW_HALF / 4; ++i)
        bh_l1(tile + row_left(row, height))[i] = bh_l1(tile + row_left(row, height) + row_face(height))[i] = 0;
}

// ==== The row before each row of a step ====
// The ring in GDDR has the last NN_RING rows of every slot by position, a page for 32 columns.
BH_INLINE uint64_t before_kept(uint32_t slot, uint32_t column, uint32_t position) {
    const uint32_t ring = NN_RING ? NN_RING : 1;
    return dram_page(common(0), ring * ROW_WHOLE, slot * NN_COLUMNS + column, position % ring * ROW_WHOLE);
}
// The rows of the last tile of a chunk go to the ring, and the one above it. A chunk starts with a tile.
BH_NOINLINE void before_chunk(BH_L1_PTR table, uint32_t room) {
    const uint32_t count = table[0], slot = table[2], x = common(2), first = (count - 1) & ~31u, position = table[3] + first;
    const uint32_t line = room + 2 * ROW_TILE, above = line + 32 * ROW_WHOLE;
    for (uint32_t c = bh_me() * NN_EACH; c < (bh_me() + 1) * NN_EACH && c < NN_COLUMNS; ++c) {
        if (first) bh_noc_async_read(dram_page(x, ROW_TILE, (first / 32 - 1) * NN_COLUMNS + c, 0), room, ROW_TILE);
        bh_noc_async_read(dram_page(x, ROW_TILE, first / 32 * NN_COLUMNS + c, 0), room + ROW_TILE, ROW_TILE);
        bh_noc_read_barrier();
        if (first) row_take(room, 32, 31, above);
        for (uint32_t r = 0; r < count - first; ++r) row_take(room + ROW_TILE, 32, r, line + r * ROW_WHOLE);
        bh_settle(above + ROW_WHOLE - 4);
        bh_settle(line + (count - first) * ROW_WHOLE - 4);
        if (first) bh_noc_async_write(above, before_kept(slot, c, position - 1), ROW_WHOLE);
        bh_noc_async_write(line, before_kept(slot, c, position), (count - first) * ROW_WHOLE);
        bh_noc_write_barrier();
    }
}
BH_INLINE bool before_is_there(uint32_t position) { return position != ROW_NONE && position; }
BH_NOINLINE void before_step(BH_L1_PTR table, uint32_t room) {
    BH_L1_PTR position = table + NN_POSITION;
    BH_L1_PTR slot = table + NN_SLOT;
    BH_L1_PTR first = table + NN_FIRST;
    const uint32_t columns = bh_me() * NN_EACH;
    for (uint32_t e = 0, at = room; e < NN_EACH; ++e)
        for (uint32_t r = 0; r < NN_ROWS; ++r, at += ROW_WHOLE)
            if (before_is_there(position[r]) && (NN_ALONE || first[r] == r))
                bh_noc_async_read(before_kept(slot[r], columns + e, position[r] - 1), at, ROW_WHOLE);
    bh_noc_read_barrier();
    for (uint32_t e = 0, at = room; e < NN_EACH; ++e, at += NN_ROWS * ROW_WHOLE) {
        const uint32_t y = bh_cb_write_ptr(16) + e * NN_HEIGHT * ROW_WHOLE;
        const uint32_t x = NN_ALONE ? 0 : bh_cb_read_ptr(0) + e * NN_HEIGHT * ROW_WHOLE;
        for (uint32_t r = 0; r < NN_HEIGHT; ++r) {
            if (r >= NN_ROWS || !before_is_there(position[r])) {
                row_clear(y, NN_HEIGHT, r);
            } else if (!NN_ALONE && first[r] != r) {  // The row before is in x.
                const uint32_t to = y + row_left(r, NN_HEIGHT), from = x + row_left(r - 1, NN_HEIGHT);
                row_copy(to, from);
                row_copy(to + row_face(NN_HEIGHT), from + row_face(NN_HEIGHT));
            } else {
                row_put(y, NN_HEIGHT, r, at + r * ROW_WHOLE);
            }
        }
        for (uint32_t r = 0; !NN_ALONE && r < NN_ROWS; ++r) {
            if (position[r] == ROW_NONE) continue;
            row_take(x, NN_HEIGHT, r, at + r * ROW_WHOLE);
            bh_settle(at + (r + 1) * ROW_WHOLE - 4);
            bh_noc_async_write(at + r * ROW_WHOLE, before_kept(slot[r], columns + e, position[r]), ROW_WHOLE);
        }
    }
}

void nn_before_main(uint32_t risc) {
    bh_mover_init(risc);
    BH_L1_PTR table = bh_l1(common(1));
    const uint32_t room = bh_cb_write_ptr(1);
    if (NN_CHUNK) before_chunk(table, room);
    else before_step(table, room);
    bh_noc_write_barrier();
}

// ==== The last row of a chunk ====
enum {
    LAST_FACES = NN_EXPONENTS ? 64 : 0,           // Exponents of a BFP8 tile, ahead of its numbers
    LAST_BYTES = NN_EXPONENTS ? 16 : NN_PAGE / 64  // Of 16 numbers
};
// 16 numbers to BF16
BH_NOINLINE void last_give(uint32_t to, uint32_t from, uint32_t exponent) {
    volatile uint16_t *out = (volatile uint16_t *)(uintptr_t)to;
    if (!NN_EXPONENTS && LAST_BYTES == ROW_HALF) {
        row_copy(to, from);
        return;
    }
    for (uint32_t i = 0; i < 16; ++i) {
        if (NN_EXPONENTS) {
            // A sign and 7 bits that count units of 2^(exponent-127-6)
            const uint32_t x = ((volatile uint8_t *)(uintptr_t)from)[i];
            uint32_t size = x & 0x7F, e = exponent;
            while (size && size < 0x40) size <<= 1, --e;
            out[i] = (uint16_t)(size && (int32_t)e > 0 ? (x & 0x80) << 8 | e << 7 | (size & 0x3F) << 1 : 0);
        } else {
            const uint32_t x = bh_l1(from)[i];  // FP32, to the nearest, of two to the even one
            out[i] = (uint16_t)((x + 0x7FFF + (x >> 16 & 1)) >> 16);
        }
    }
}
// The last row of a chunk becomes the first one of a line, whose other rows are zeros.
BH_NOINLINE void last_line(void) {
    const uint32_t room = bh_cb_write_ptr(0), out = bh_cb_write_ptr(16), from = common(2);
    const uint32_t row = *bh_l1(common(1)) - 1, card = *bh_l1(common(0)), tall = NN_TALL ? NN_TALL : 1;
    for (uint32_t i = 0; i < NN_EACH * NN_HEIGHT * ROW_WHOLE / 4; ++i) bh_l1(out)[i] = 0;
    if (!NN_DIVIDED || row / NN_ROWS == card) {
        const uint32_t first = row % NN_ROWS / 32 % tall * NN_COLUMNS, line = row % 32, mine = bh_me() * NN_EACH;
        const uint32_t at = LAST_FACES + (line / 16 * 32 + line % 16) * LAST_BYTES;
        for (uint32_t e = 0; e < NN_EACH && mine + e < NN_COLUMNS; ++e) {
            const uint32_t to = room + 192 * e, page = first + mine + e;
            // GDDR gives 64 bytes at a time.
            for (uint32_t right = 0; right < 2; ++right)
                bh_noc_async_read(dram_page(from, NN_PAGE, page, (at + right * 16 * LAST_BYTES) & ~63u), to + 64 * right, 64);
            if (NN_EXPONENTS) bh_noc_async_read(dram_page(from, NN_PAGE, page, 0), to + 128, 64);
        }
        bh_noc_read_barrier();
        for (uint32_t e = 0; e < NN_EACH && mine + e < NN_COLUMNS; ++e)
            for (uint32_t right = 0; right < 2; ++right) {
                const volatile uint8_t *exponents = (const volatile uint8_t *)(uintptr_t)(room + 192 * e + 128);
                last_give(out + e * NN_HEIGHT * ROW_WHOLE + right * row_face(NN_HEIGHT),
                          room + 192 * e + 64 * right + (at + right * 16 * LAST_BYTES) % 64,
                          NN_EXPONENTS ? exponents[line / 16 * 32 + line % 16 + 16 * right] : 0);
            }
    }
    bh_settle(out + NN_EACH * NN_HEIGHT * ROW_WHOLE - 4);
}
// The 32 rows of a chunk that hold its last one, from tensors in GDDR to smaller ones there. The pages of all
// small tensors are counted through, and a core has every NN_WORKERS-th of them.
BH_NOINLINE void last_rows(void) {
    const uint32_t tensors = (NN_COMMONS - 2) / 5, row = *bh_l1(common(1)) - 1;
    if (NN_DIVIDED && row / NN_ROWS != *bh_l1(common(0))) return;  // Another card has it.
    for (uint32_t save = 0; save < 2; ++save) {
        uint32_t i = bh_me(), at = bh_cb_write_ptr(0);
        for (uint32_t t = 0; t < tensors; ++t) {
            const uint32_t what = 2 + 5 * t, size = common(what + 2), across = common(what + 3), all = common(what + 4);
            for (; i < all; i += NN_WORKERS, at += size) {
                const uint32_t page = (i / across * (NN_ROWS / 32) + row % NN_ROWS / 32) * across + i % across;
                if (save) bh_noc_async_write(at, dram_page(common(what + 1), size, i, 0), size);
                else bh_noc_async_read(dram_page(common(what), size, page, 0), at, size);
            }
            i -= all;
        }
        if (save) bh_noc_write_barrier();
        else bh_noc_read_barrier();
    }
}

// With NN_LAST_ROWS it copies whole rows of tiles, otherwise it makes a line of the last row.
void nn_last_main(uint32_t risc) {
    bh_mover_init(risc);
#ifdef NN_LAST_ROWS
    last_rows();
#else
    last_line();
#endif
}

// ==== The table of the rows some positions further on ====
BH_INLINE uint32_t follow_moved(uint32_t position, uint32_t by) {
    return position == ROW_NONE || (int32_t)(position + by) < 0 ? ROW_NONE : position + by;
}
// Core 0 makes the new table, with other tokens if there are some, and gives it to all others.
void nn_follow_main(uint32_t risc) {
    bh_mover_init(risc);
    BH_L1_PTR from = bh_l1(common(0));
    const uint32_t to = common(1), by = common(2), tokens = common(3);
    BH_L1_PTR table = bh_l1(to);
    for (uint32_t i = 0; i < NN_WORDS; ++i) table[i] = from[i];
    table[3] = follow_moved(from[3], by);
    for (uint32_t r = 0; r < NN_ROWS; ++r) table[NN_POSITION + r] = follow_moved(from[NN_POSITION + r], by);
    // The rows of a step are text, also behind an image whose last row has three other numbers.
    for (uint32_t r = 0; NN_TURN && r < NN_ROWS; ++r) table[NN_TURN + r] = follow_moved(from[NN_TURN + r], by);
    if (tokens) {
        const uint32_t room = bh_cb_write_ptr(0);
        for (uint32_t r = 0; r < NN_ROWS; ++r) bh_noc_async_read(dram_page(tokens, 64, r, 0), room + 64 * r, 64);
        bh_noc_read_barrier();
        for (uint32_t r = 0; r < NN_ROWS; ++r) table[NN_TOKEN + r] = *bh_l1(room + 64 * r);
    }
    bh_settle(to + 4 * ((tokens ? NN_TOKEN : NN_TURN ? NN_TURN : NN_POSITION) + NN_ROWS - 1));
    bh_mcast_write(to, bh_mcast_over(0, NN_LAST, to), 4 * NN_WORDS, NN_LAST);
    bh_noc_write_barrier();
}
