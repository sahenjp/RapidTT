// N-gram / Engram lookup: key search, weighted readback, gated n-gram mixing, nearest-row search.
// Condensed port of nn_lookup*, nn_ngrams*, nn_near*. Keys are compared as integers; all float math is on the FPU.
#include "bh_compute.h"
#include "bh_ring.h"

enum { TILE_ELEMS = 1024, LOOK_MAX_ROWS = 32 };

BH_INLINE int32_t float_key(uint32_t bits) { return (int32_t)(bits ^ (uint32_t)((int32_t)bits >> 31 & INT32_MAX)); }
BH_INLINE uint32_t tile_word(uint32_t r, uint32_t c) { return ((r / 16 * 2 + c / 16) * 256) + r % 16 * 16 + c % 16; }

static void fill_tile(uint32_t at, uint32_t bits) {
    for (uint32_t i = 0; i < TILE_ELEMS; ++i) bh_l1(at)[i] = bits;
    bh_settle(at + 4 * (TILE_ELEMS - 1));
}
static void push_filled(uint32_t cb, uint32_t bits) {
    bh_cb_reserve_back(cb, 1);
    fill_tile(bh_cb_write_ptr(cb), bits);
    bh_cb_push_back(cb, 1);
}

// ---- Compute helpers ----
static void pack_push(uint32_t dst, uint32_t cb) {
    bh_reconfig_pack(cb);
    bh_cb_reserve_back(cb, 1);
    bh_pack_tile(dst, cb);
    bh_tile_regs_release();
    bh_cb_push_back(cb, 1);
}
// out = a[ta] * b[tb], 32x32 tiles.
static void product(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t out, uint32_t transpose) {
    bh_matmul_init(a, b, transpose, 1, 1, 1);
    bh_tile_regs_acquire();
    bh_matmul_block(a, b, ta, tb, 0, 1, 1, 1);
    bh_tile_regs_commit();
    bh_tile_regs_wait();
    pack_push(0, out);
}
static void load_tile(uint32_t cb, uint32_t tile, uint32_t dst) {
    bh_copy_init(cb);
    bh_copy_tile(cb, tile, dst);
}

// Softmax of each row of `s`. `ones` doubles as the reduce scaler; the rest are one-tile scratch buffers.
typedef struct {
    uint32_t s, ones, neg_ones, top, shifted, sum, out;
} softmax_t;

static void softmax_tile(const softmax_t *m) {
    bh_reduce_init(m->s, m->ones, BH_REDUCE_ROW);
    bh_tile_regs_acquire();
    bh_reduce_max_tile(m->s, m->ones, 0, 0, BH_REDUCE_ROW);
    bh_tile_regs_commit();
    bh_tile_regs_wait();
    pack_push(0, m->top);
    bh_reduce_uninit();

    bh_cb_wait_front(m->top, 1);
    product(m->top, m->neg_ones, 0, 0, m->shifted, 0);  // -max in all columns
    bh_cb_pop_front(m->top, 1);
    bh_cb_wait_front(m->shifted, 1);
    bh_tile_regs_acquire();
    load_tile(m->s, 0, 0);
    load_tile(m->shifted, 0, 1);
    bh_sfpu_add_tile(0, 1, 0);
    bh_sfpu_exp_tile(0);
    bh_tile_regs_commit();
    bh_tile_regs_wait();
    bh_cb_pop_front(m->shifted, 1);
    pack_push(0, m->shifted);

    bh_cb_wait_front(m->shifted, 1);
    product(m->shifted, m->ones, 0, 0, m->sum, 0);  // Row sums in all columns
    bh_cb_wait_front(m->sum, 1);
    bh_tile_regs_acquire();
    load_tile(m->sum, 0, 1);
    bh_sfpu_recip_tile(1);
    load_tile(m->shifted, 0, 0);
    bh_sfpu_mul_tile(0, 1, 0);
    bh_tile_regs_commit();
    bh_tile_regs_wait();
    pack_push(0, m->out);
    bh_cb_pop_front(m->shifted, 1);
    bh_cb_pop_front(m->sum, 1);
}

// ---- Lookup: search keys, then weigh the values of the best positions ----
// Keys and values are one 32x32 tile per 32 positions. A program answers one query row, in row 0 of its output.
enum { L_QUERY, L_KEYS, L_VALUES, L_OUT, L_TILES, L_ROW, L_BUDGET, L_HOST_LO, L_HOST_HI, L_PCIE_XY, L_IN_HOST };
enum { LCB_QUERY = 0, LCB_KEYS = 1, LCB_VALUES = 2, LCB_SCORES = 3, LCB_CHOSEN = 4, LCB_ONES = 5, LCB_WEIGHTS = 6,
       LCB_SCRATCH = 7, LCB_SUMS = 8, LCB_PICKED = 9, LCB_NEG = 10, LCB_TOP = 11, LCB_HITS = 12, LCB_OUT = 16 };

// Reads tile i of the keys or values: interleaved in GDDR, or behind each other in host memory.
static void read_record(uint32_t which, uint32_t i, uint32_t bytes, uint32_t l1) {
    if (which == L_VALUES && bh_get_common_arg_u32(L_IN_HOST)) {
        const uint64_t at = ((uint64_t)bh_get_common_arg_u32(L_HOST_HI) << 32 | bh_get_common_arg_u32(L_HOST_LO)) +
                            (uint64_t)i * bytes;
        bh_noc_async_read((uint64_t)bh_get_common_arg_u32(L_PCIE_XY) << BH_NOC_COORD_SHIFT | at, l1, bytes);
        return;
    }
    const bh_dram_accessor_t a = bh_dram_init(bh_get_common_arg_u32(which), bytes);
    bh_dram_read_page(&a, i, l1);
}

// Scores all key tiles against the query tile.
static void search_keys(void) {
    const uint32_t tiles = bh_get_common_arg_u32(L_TILES);
    bh_compute_hw_startup(LCB_KEYS, LCB_QUERY, LCB_SCORES);
    bh_cb_wait_front(LCB_QUERY, 1);
    for (uint32_t t = 0; t < tiles; ++t) {
        bh_cb_wait_front(LCB_KEYS, 1);
        product(LCB_QUERY, LCB_KEYS, 0, 0, LCB_SCORES, 1);  // Q x K^T
        bh_cb_pop_front(LCB_KEYS, 1);
    }
    bh_cb_pop_front(LCB_QUERY, 1);
}

void nn_lookup_search_main(uint32_t risc) {
    bh_compute_init(risc);
    search_keys();
}

// Compute kernel of a full lookup: the search, then softmax over the chosen scores and the weighted sum of
// their values. A core is initialised once per program, so this cannot follow nn_lookup_search_main().
void nn_lookup_weigh_main(uint32_t risc) {
    bh_compute_init(risc);
    search_keys();
    bh_compute_hw_startup(LCB_ONES, LCB_CHOSEN, LCB_WEIGHTS);
    bh_cb_wait_front(LCB_CHOSEN, 1);
    bh_cb_wait_front(LCB_ONES, 1);
    bh_cb_wait_front(LCB_NEG, 1);
    const softmax_t m = {LCB_CHOSEN, LCB_ONES, LCB_NEG, LCB_TOP, LCB_SCRATCH, LCB_SUMS, LCB_WEIGHTS};
    softmax_tile(&m);
    bh_cb_wait_front(LCB_WEIGHTS, 1);
    bh_cb_wait_front(LCB_PICKED, 1);
    product(LCB_WEIGHTS, LCB_PICKED, 0, 0, LCB_OUT, 0);  // weights x chosen values
    bh_cb_pop_front(LCB_WEIGHTS, 1);
    bh_cb_pop_front(LCB_PICKED, 1);
}

typedef struct {
    int32_t key;
    uint32_t at;
} hit_t;

// Keeps the best `budget` {key, position} pairs in L1 at `best`.
static void hit_see(BH_L1_PTR best, uint32_t budget, int32_t key, uint32_t at) {
    if (key <= (int32_t)best[2 * (budget - 1)]) return;
    uint32_t i = budget - 1;
    for (; i && key > (int32_t)best[2 * (i - 1)]; --i) best[2 * i] = best[2 * i - 2], best[2 * i + 1] = best[2 * i - 1];
    best[2 * i] = (uint32_t)key;
    best[2 * i + 1] = at;
}

void nn_lookup_io_main(uint32_t risc) {
    bh_mover_init(risc);
    if (risc != BH_RISC_BRISC) return;
    const uint32_t tiles = bh_get_common_arg_u32(L_TILES), row = bh_get_common_arg_u32(L_ROW),
                   budget = bh_get_common_arg_u32(L_BUDGET) > 32 ? 32 : bh_get_common_arg_u32(L_BUDGET);
    const uint32_t key_bytes = bh_cb_page_bytes(LCB_KEYS), value_bytes = bh_cb_page_bytes(LCB_VALUES);
    BH_L1_PTR table = bh_l1(bh_get_common_arg_u32(L_QUERY));  // Query tile, FP32, already in L1 of this core
    push_filled(LCB_ONES, bh_f32_to_u32(1.0f));
    push_filled(LCB_NEG, bh_f32_to_u32(-1.0f));

    bh_cb_reserve_back(LCB_QUERY, 1);
    const uint32_t query = bh_cb_write_ptr(LCB_QUERY);
    for (uint32_t i = 0; i < TILE_ELEMS; ++i) bh_l1(query)[i] = table[i];
    bh_settle(query + 4 * (TILE_ELEMS - 1));
    bh_cb_push_back(LCB_QUERY, 1);

    bh_cb_reserve_back(LCB_HITS, 1);
    BH_L1_PTR best = bh_l1(bh_cb_write_ptr(LCB_HITS));
    for (uint32_t k = 0; k < budget; ++k) best[2 * k] = (uint32_t)INT32_MIN, best[2 * k + 1] = 0;

    for (uint32_t t = 0; t < tiles; ++t) {
        bh_cb_reserve_back(LCB_KEYS, 1);
        read_record(L_KEYS, t, key_bytes, bh_cb_write_ptr(LCB_KEYS));
        bh_noc_read_barrier();
        bh_cb_push_back(LCB_KEYS, 1);
        bh_cb_wait_front(LCB_SCORES, 1);
        bh_invalidate_l1();
        BH_L1_PTR scores = bh_l1(bh_cb_read_ptr(LCB_SCORES));
        for (uint32_t c = 0; c < 32; ++c) hit_see(best, budget, float_key(scores[tile_word(row, c)]), 32 * t + c);
        bh_cb_pop_front(LCB_SCORES, 1);
    }

    // Row 0 has the chosen scores, -1e30 where there is none. Other rows are 0 to stay finite.
    bh_cb_reserve_back(LCB_CHOSEN, 1);
    const uint32_t chosen = bh_cb_write_ptr(LCB_CHOSEN);
    fill_tile(chosen, 0);
    for (uint32_t k = 0; k < 32; ++k) {
        const uint32_t bits = k < budget ? best[2 * k] : (uint32_t)INT32_MIN;
        bh_l1(chosen)[tile_word(0, k)] = (int32_t)bits == INT32_MIN ? bh_f32_to_u32(-1.0e30f)
                                                                    : bits ^ ((uint32_t)((int32_t)bits >> 31) & INT32_MAX);
    }
    bh_settle(chosen + 4 * (TILE_ELEMS - 1));
    bh_cb_push_back(LCB_CHOSEN, 1);

    // Row k of the picked tile is the value of hit k.
    bh_cb_reserve_back(LCB_PICKED, 1);
    const uint32_t picked = bh_cb_write_ptr(LCB_PICKED), staging = bh_cb_write_ptr(LCB_VALUES);
    uint32_t held = UINT32_MAX;
    for (uint32_t k = 0; k < 32; ++k) {
        const uint32_t at = k < budget ? best[k * 2 + 1] : 0;
        if (at / 32 != held) {
            held = at / 32;
            read_record(L_VALUES, held, value_bytes, staging);
            bh_noc_read_barrier();
        }
        for (uint32_t c = 0; c < 32; ++c) bh_l1(picked)[tile_word(k, c)] = k < budget ? bh_l1(staging)[tile_word(at % 32, c)] : 0;
    }
    bh_settle(picked + 4 * (TILE_ELEMS - 1));
    bh_cb_push_back(LCB_PICKED, 1);

    bh_cb_wait_front(LCB_OUT, 1);
    const bh_dram_accessor_t out = bh_dram_init(bh_get_common_arg_u32(L_OUT), bh_cb_page_bytes(LCB_OUT));
    bh_dram_write_page(&out, bh_me(), bh_cb_read_ptr(LCB_OUT));
    bh_noc_write_barrier();
    bh_cb_pop_front(LCB_OUT, 1);
}

// ---- N-grams ----
// Core c holds hidden columns c of STREAMS streams; taps mix the last three rows behind a sigmoid gate.
enum { G_LINE, G_EACH, G_KEY, G_VALUE, G_WEIGHTS, G_PARTS, G_PAST };
enum { NG_STREAMS = 4, NG_TAPS = 4 };
enum { GCB_STATE = 0, GCB_KEY = 1, GCB_VALUE = 2, GCB_TAPS = 4, GCB_ONES = 7, GCB_PAST = 8, GCB_NEG = 9, GCB_KEPT = 16 };

void nn_ngrams_read_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t c = bh_me(), line = bh_get_common_arg_u32(G_LINE), each = bh_get_common_arg_u32(G_EACH),
                   parts = bh_get_common_arg_u32(G_PARTS);
    const uint32_t bytes = bh_cb_page_bytes(GCB_KEY), tap = bh_cb_page_bytes(GCB_TAPS),
                   past = bh_cb_page_bytes(GCB_PAST), history = NG_STREAMS * (NG_TAPS - 1);
    bh_cb_reserve_back(GCB_KEY, NG_STREAMS);
    bh_cb_reserve_back(GCB_VALUE, 1);
    bh_cb_reserve_back(GCB_TAPS, history);
    bh_cb_reserve_back(GCB_PAST, history);
    for (uint32_t s = 0; s < NG_STREAMS; ++s) {
        const uint32_t tile = bh_get_common_arg_u32(G_KEY) + s * parts + c;
        bh_noc_async_read(bh_core_addr(tile / each, line + tile % each * bytes), bh_cb_write_ptr(GCB_KEY) + s * bytes, bytes);
    }
    const uint32_t value = bh_get_common_arg_u32(G_VALUE) + c;
    bh_noc_async_read(bh_core_addr(value / each, line + value % each * bytes), bh_cb_write_ptr(GCB_VALUE), bytes);
    const bh_dram_accessor_t w = bh_dram_init(bh_get_common_arg_u32(G_WEIGHTS), history * tap),
                             old = bh_dram_init(bh_get_common_arg_u32(G_PAST), history * past);
    bh_dram_read_page(&w, c, bh_cb_write_ptr(GCB_TAPS));
    bh_dram_read_page(&old, c, bh_cb_write_ptr(GCB_PAST));
    bh_noc_read_barrier();
    bh_cb_push_back(GCB_KEY, NG_STREAMS);
    bh_cb_push_back(GCB_VALUE, 1);
    bh_cb_push_back(GCB_TAPS, history);
    bh_cb_push_back(GCB_PAST, history);
    push_filled(GCB_ONES, bh_f32_to_u32(1.0f));
    push_filled(GCB_NEG, bh_f32_to_u32(-1.0f));
}

// out = state + value * sigmoid(sum of tap_t * past_t), one stream per tile.
void nn_ngrams_compute_main(uint32_t risc) {
    bh_compute_init(risc);
    bh_compute_hw_startup(GCB_STATE, GCB_TAPS, GCB_KEPT);
    bh_cb_wait_front(GCB_STATE, NG_STREAMS);
    bh_cb_wait_front(GCB_VALUE, 1);
    bh_cb_wait_front(GCB_TAPS, NG_STREAMS * (NG_TAPS - 1));
    bh_cb_wait_front(GCB_PAST, NG_STREAMS * (NG_TAPS - 1));
    bh_cb_wait_front(GCB_ONES, 1);
    bh_cb_wait_front(GCB_NEG, 1);
    for (uint32_t s = 0; s < NG_STREAMS; ++s) {
        // Dst0 = -x
        bh_tile_regs_acquire();
        for (uint32_t t = 0; t < NG_TAPS - 1; ++t) {
            const uint32_t i = s * (NG_TAPS - 1) + t, d = t ? 1 : 0;
            load_tile(GCB_PAST, i, d);
            load_tile(GCB_TAPS, i, 2);
            bh_sfpu_mul_tile(d, 2, d);
            if (t) bh_sfpu_add_tile(0, 1, 0);
        }
        load_tile(GCB_NEG, 0, 1);
        bh_sfpu_mul_tile(0, 1, 0);
        bh_sfpu_exp_tile(0);
        load_tile(GCB_ONES, 0, 1);
        bh_sfpu_add_tile(0, 1, 0);
        bh_sfpu_recip_tile(0);  // 1 / (1 + exp(-x))
        load_tile(GCB_VALUE, 0, 1);
        bh_sfpu_mul_tile(0, 1, 0);
        load_tile(GCB_STATE, s, 1);
        bh_sfpu_add_tile(0, 1, 0);
        bh_tile_regs_commit();
        bh_tile_regs_wait();
        pack_push(0, GCB_KEPT);
    }
    bh_cb_pop_front(GCB_STATE, NG_STREAMS);
    bh_cb_pop_front(GCB_VALUE, 1);
    bh_cb_pop_front(GCB_TAPS, NG_STREAMS * (NG_TAPS - 1));
    bh_cb_pop_front(GCB_PAST, NG_STREAMS * (NG_TAPS - 1));
}

// ---- Nearest rows ----
// Core i multiplies column tiles i*each.. of a matrix with the input; the best column of each row goes to its home core.
enum { N_X, N_MATRIX, N_RESULT, N_ROWS, N_COLUMNS, N_SPAN, N_CORES, N_INNER, N_BARS };
enum { NCB_X = 0, NCB_W = 1, NCB_HOME = 6, NCB_Y = 16 };
enum { SEM_NEAR_COME = 2 };

void nn_near_io_main(uint32_t risc) {
    bh_mover_init(risc);
    if (risc != BH_RISC_BRISC) return;
    const uint32_t self = bh_me(), rows = bh_get_common_arg_u32(N_ROWS), columns = bh_get_common_arg_u32(N_COLUMNS),
                   span = bh_get_common_arg_u32(N_SPAN), cores = bh_get_common_arg_u32(N_CORES),
                   inner = bh_get_common_arg_u32(N_INNER);
    const uint32_t homes = rows < cores ? rows : cores;
    const bool works = self < span, home = self < homes;
    if (!works && !home) return;
    const uint32_t come = bh_semaphore_addr(SEM_NEAR_COME);

    bh_cb_reserve_back(NCB_HOME, 1);
    const uint32_t scratch = bh_cb_write_ptr(NCB_HOME);
    const bh_dram_accessor_t bars = bh_dram_init(bh_get_common_arg_u32(N_BARS), 4 * LOOK_MAX_ROWS);
    bh_dram_read_page(&bars, 0, scratch);
    bh_noc_read_barrier();
    int32_t bar[LOOK_MAX_ROWS], key[LOOK_MAX_ROWS];
    uint32_t word[LOOK_MAX_ROWS];
    for (uint32_t r = 0; r < rows && r < LOOK_MAX_ROWS; ++r) bar[r] = (int32_t)bh_l1(scratch)[r], key[r] = INT32_MIN, word[r] = 0;

    // Results of the senders: slot(row, core) = 16 bytes behind the bars.
    const uint32_t slots = scratch + 4 * LOOK_MAX_ROWS;
    if (works) {
        const uint32_t each = (columns + span - 1) / span, size = bh_cb_page_bytes(NCB_W);
        const bh_dram_accessor_t x = bh_dram_init(bh_get_common_arg_u32(N_X), bh_cb_page_bytes(NCB_X)),
                                 matrix = bh_dram_init(bh_get_common_arg_u32(N_MATRIX), size);
        bh_cb_reserve_back(NCB_X, inner);
        for (uint32_t k = 0; k < inner; ++k) bh_dram_read_page(&x, k, bh_cb_write_ptr(NCB_X) + k * x.page_bytes);
        bh_noc_read_barrier();
        bh_cb_push_back(NCB_X, inner);
        for (uint32_t c = self * each; c < (self + 1) * each && c < columns; ++c) {
            bh_cb_reserve_back(NCB_W, inner);
            for (uint32_t k = 0; k < inner; ++k) bh_dram_read_page(&matrix, k * columns + c, bh_cb_write_ptr(NCB_W) + k * size);
            bh_noc_read_barrier();
            bh_cb_push_back(NCB_W, inner);
            bh_cb_wait_front(NCB_Y, 1);
            bh_invalidate_l1();
            BH_L1_PTR y = bh_l1(bh_cb_read_ptr(NCB_Y));
            for (uint32_t r = 0; r < rows; ++r)
                for (uint32_t i = 0; i < 32; ++i) {
                    const int32_t k = float_key(y[tile_word(r, i)]);
                    if (k > bar[r] && k > key[r]) key[r] = k, word[r] = 32 * c + i;  // Of equal ones the first
                }
            bh_cb_pop_front(NCB_Y, 1);
        }
        const uint32_t out = bh_cb_write_ptr(NCB_Y);
        for (uint32_t r = 0; r < rows; ++r) {
            BH_L1_PTR o = bh_l1(out) + 4 * r;
            o[0] = (uint32_t)key[r];
            o[1] = word[r];
            bh_settle(out + 16 * r + 4);
            bh_noc_async_write(out + 16 * r, bh_core_addr(r % homes, slots + 16 * (r / homes * span + self)), 16);
        }
        bh_noc_write_barrier();
        for (uint32_t h = 0; h < homes; ++h) bh_raise(h, come, 1);
    }
    if (home) {
        bh_until(come, span);
        bh_invalidate_l1();
        const bh_dram_accessor_t result = bh_dram_init(bh_get_common_arg_u32(N_RESULT), 64);
        const uint32_t to = slots + 16 * ((rows + homes - 1) / homes * span);
        for (uint32_t r = self; r < rows; r += homes) {
            int32_t best = INT32_MIN;
            uint32_t at = 0;
            for (uint32_t c = 0; c < span; ++c) {
                BH_L1_PTR s = bh_l1(slots + 16 * (r / homes * span + c));
                if ((int32_t)s[0] > best || ((int32_t)s[0] == best && s[1] < at)) best = (int32_t)s[0], at = s[1];
            }
            BH_L1_PTR out = bh_l1(to + 64 * (r / homes));
            out[0] = (uint32_t)best;
            out[1] = at;
            bh_settle(to + 64 * (r / homes) + 4);
            bh_noc_async_write(to + 64 * (r / homes), bh_dram_noc_addr(&result, r, 0), 8);
        }
    }
    bh_noc_write_barrier();
    bh_noc_atomic_barrier();
}

// One matrix column tile at a time, against the whole input.
void nn_near_compute_main(uint32_t risc) {
    bh_compute_init(risc);
    const uint32_t self = bh_me(), columns = bh_get_common_arg_u32(N_COLUMNS), span = bh_get_common_arg_u32(N_SPAN),
                   inner = bh_get_common_arg_u32(N_INNER);
    if (self >= span) return;
    const uint32_t each = (columns + span - 1) / span;
    bh_compute_hw_startup(NCB_W, NCB_X, NCB_Y);
    bh_matmul_init(NCB_X, NCB_W, 0, 1, 1, inner);
    bh_cb_wait_front(NCB_X, inner);
    for (uint32_t c = self * each; c < (self + 1) * each && c < columns; ++c) {
        bh_cb_wait_front(NCB_W, inner);
        bh_tile_regs_acquire();
        for (uint32_t k = 0; k < inner; ++k) bh_matmul_block(NCB_X, NCB_W, k, k, 0, 1, 1, inner);
        bh_tile_regs_commit();
        bh_tile_regs_wait();
        bh_cb_reserve_back(NCB_Y, 1);
        bh_pack_tile(0, NCB_Y);
        bh_tile_regs_release();
        bh_cb_push_back(NCB_Y, 1);
        bh_cb_pop_front(NCB_W, inner);
    }
    bh_cb_pop_front(NCB_X, inner);
}
