// MoE router, expert up/down matmuls and top-k merge. Condensed port of nn_route*, nn_experts*, nn_pick*.
//
// Movers take their RISC id and use NOC 0 (BRISC) unless noted. Common arguments are the enums below; the tiles
// that carry logits, shares and sums are FP32 or BF16 as the host configures their buffers.
#include "bh_compute.h"
#include "bh_ring.h"

enum { TILE_ELEMS = 1024, BFP_PAGE_TILES = 8, MOE_MAX_CHOSEN = 16 };

// Sign-magnitude float bits as an integer that sorts like the float.
BH_INLINE int32_t float_key(uint32_t bits) { return (int32_t)(bits ^ (uint32_t)((int32_t)bits >> 31 & INT32_MAX)); }
// Word of (row, column) in an FP32 tile of four 16x16 faces.
BH_INLINE uint32_t tile_word(uint32_t r, uint32_t c) { return ((r / 16 * 2 + c / 16) * 256) + r % 16 * 16 + c % 16; }

static void fill_tile(uint32_t at, uint32_t bits) {
    for (uint32_t i = 0; i < TILE_ELEMS; ++i) bh_l1(at)[i] = bits;
    bh_settle(at + 4 * (TILE_ELEMS - 1));
}

// ---- Router ----
enum {
    R_X, R_TABLE, R_MATRIX, R_BIAS, R_PLACES, R_ROWS, R_EXPERTS, R_CHOSEN, R_INPUTS, R_COLUMNS
};  // PLACES: per expert {address, units}. INPUTS: tiles of x (kt). COLUMNS: cores with 32 experts.
enum { RCB_X = 0, RCB_MATRIX = 1, RCB_BIAS = 2, RCB_OFFERS = 3, RCB_VALUES = 6, RCB_SCALER = 7, RCB_NEG_ONES = 8,
       RCB_PLACES = 9, RCB_TOP = 10, RCB_SHIFTED = 11, RCB_SUMS = 12, RCB_ONES = 13, RCB_SCORES = 16, RCB_SHARES = 17 };
enum { SEM_ROUTE_OFFERS = 0, SEM_ROUTE_TABLE = 1 };

typedef struct {
    int32_t key[MOE_MAX_CHOSEN];
    uint32_t value[MOE_MAX_CHOSEN], who[MOE_MAX_CHOSEN];
} best_t;

static void best_clear(best_t *b, uint32_t k) {
    for (uint32_t i = 0; i < k; ++i) b->key[i] = INT32_MIN, b->value[i] = 0, b->who[i] = UINT32_MAX;
}
// Keeps the k largest keys in order; of equal ones the smaller number first.
static void best_see(best_t *b, uint32_t k, int32_t key, uint32_t value, uint32_t who) {
    if (key < b->key[k - 1] || (key == b->key[k - 1] && who >= b->who[k - 1])) return;
    uint32_t i = k - 1;
    for (; i && (key > b->key[i - 1] || (key == b->key[i - 1] && who < b->who[i - 1])); --i)
        b->key[i] = b->key[i - 1], b->value[i] = b->value[i - 1], b->who[i] = b->who[i - 1];
    b->key[i] = key, b->value[i] = value, b->who[i] = who;
}

// Offers of one core: rows x chosen x {key, value, expert}.
static void route_score_core(uint32_t column, uint32_t root) {
    const uint32_t rows = bh_get_common_arg_u32(R_ROWS), chosen = bh_get_common_arg_u32(R_CHOSEN),
                   inputs = bh_get_common_arg_u32(R_INPUTS);
    const bh_dram_accessor_t x = bh_dram_init(bh_get_common_arg_u32(R_X), bh_cb_page_bytes(RCB_X));
    const bh_dram_accessor_t matrix = bh_dram_init(bh_get_common_arg_u32(R_MATRIX), bh_cb_page_bytes(RCB_MATRIX));
    const bool biased = bh_get_common_arg_u32(R_BIAS) != 0;

    bh_cb_reserve_back(RCB_X, inputs);
    bh_cb_reserve_back(RCB_MATRIX, inputs);
    for (uint32_t k = 0; k < inputs; ++k) {
        bh_dram_read_page(&x, k, bh_cb_write_ptr(RCB_X) + k * x.page_bytes);
        bh_dram_read_page(&matrix, column * inputs + k, bh_cb_write_ptr(RCB_MATRIX) + k * matrix.page_bytes);
    }
    if (biased) {
        const bh_dram_accessor_t bias = bh_dram_init(bh_get_common_arg_u32(R_BIAS), bh_cb_page_bytes(RCB_BIAS));
        bh_cb_reserve_back(RCB_BIAS, 1);
        bh_dram_read_page(&bias, column, bh_cb_write_ptr(RCB_BIAS));
    }
    bh_noc_read_barrier();
    bh_cb_push_back(RCB_X, inputs);
    bh_cb_push_back(RCB_MATRIX, inputs);
    if (biased) bh_cb_push_back(RCB_BIAS, 1);

    // Tile 0: score to choose by. Tile 1 (biased only): value of the expert.
    bh_cb_wait_front(RCB_SCORES, biased ? 2 : 1);
    bh_invalidate_l1();
    const uint32_t scores = bh_cb_read_ptr(RCB_SCORES);
    const uint32_t values = scores + (biased ? bh_cb_page_bytes(RCB_SCORES) : 0);
    bh_cb_reserve_back(RCB_OFFERS, 1);
    const uint32_t offers = bh_cb_write_ptr(RCB_OFFERS), bytes = rows * chosen * 12;
    for (uint32_t r = 0; r < rows; ++r) {
        best_t best;
        best_clear(&best, chosen);
        for (uint32_t c = 0; c < 32; ++c) {
            const uint32_t w = tile_word(r, c);
            best_see(&best, chosen, float_key(bh_l1(scores)[w]), bh_l1(values)[w], 32 * column + c);
        }
        for (uint32_t k = 0; k < chosen; ++k) {
            bh_l1(offers)[(r * chosen + k) * 3] = (uint32_t)best.key[k];
            bh_l1(offers)[(r * chosen + k) * 3 + 1] = best.value[k];
            bh_l1(offers)[(r * chosen + k) * 3 + 2] = best.who[k];
        }
    }
    bh_settle(offers + bytes - 4);
    bh_noc_async_write(offers, bh_core_addr(root, offers + column * ((bytes + 15) & ~15u)), bytes);
    bh_tell(root, bh_semaphore_addr(SEM_ROUTE_OFFERS), 1);
    bh_noc_atomic_barrier();
    bh_cb_pop_front(RCB_SCORES, biased ? 2 : 1);
}

// Merges the offers, has the shares computed and sends the table of chosen experts to all cores.
// Table: {count, rows, number, away}, then per expert {address, expert, units, 0, weight[rows]}.
static void route_root(uint32_t columns, uint32_t cores) {
    const uint32_t rows = bh_get_common_arg_u32(R_ROWS), chosen = bh_get_common_arg_u32(R_CHOSEN),
                   experts = bh_get_common_arg_u32(R_EXPERTS), table = bh_get_common_arg_u32(R_TABLE);
    const uint32_t stride = (rows * chosen * 12 + 15) & ~15u, wide = 4 + rows;
    const bh_dram_accessor_t places = bh_dram_init(bh_get_common_arg_u32(R_PLACES), bh_cb_page_bytes(RCB_PLACES));

    bh_cb_reserve_back(RCB_PLACES, 1);
    const uint32_t place = bh_cb_write_ptr(RCB_PLACES);
    bh_dram_read_page(&places, 0, place);

    // Softmax helpers: a row-sum scaler of ones and a tile of -1 and +1 to broadcast column 0.
    bh_cb_reserve_back(RCB_SCALER, 1);
    fill_tile(bh_cb_write_ptr(RCB_SCALER), bh_f32_to_u32(1.0f));
    bh_cb_push_back(RCB_SCALER, 1);
    bh_cb_reserve_back(RCB_NEG_ONES, 1);
    fill_tile(bh_cb_write_ptr(RCB_NEG_ONES), bh_f32_to_u32(-1.0f));
    bh_cb_push_back(RCB_NEG_ONES, 1);
    bh_cb_reserve_back(RCB_ONES, 1);
    fill_tile(bh_cb_write_ptr(RCB_ONES), bh_f32_to_u32(1.0f));
    bh_cb_push_back(RCB_ONES, 1);

    bh_until(bh_semaphore_addr(SEM_ROUTE_OFFERS), columns);
    bh_noc_read_barrier();
    bh_cb_reserve_back(RCB_OFFERS, 1);
    const uint32_t offers = bh_cb_write_ptr(RCB_OFFERS);

    // Chosen experts of each row, in L1 behind the offers: too large for a stack.
    BH_L1_PTR who = bh_l1(offers + columns * stride);
    bh_cb_reserve_back(RCB_VALUES, 1);
    const uint32_t values = bh_cb_write_ptr(RCB_VALUES);
    fill_tile(values, bh_f32_to_u32(-1.0e30f));  // exp() of it is 0.
    for (uint32_t r = 0; r < rows; ++r) {
        best_t best;
        best_clear(&best, chosen);
        for (uint32_t c = 0; c < columns; ++c) {
            BH_L1_PTR from = bh_l1(offers + c * stride) + r * chosen * 3;
            for (uint32_t k = 0; k < chosen; ++k) best_see(&best, chosen, (int32_t)from[3 * k], from[3 * k + 1], from[3 * k + 2]);
        }
        for (uint32_t k = 0; k < chosen; ++k) {
            bh_l1(values)[tile_word(r, k)] = best.value[k];
            who[r * chosen + k] = best.who[k];
        }
    }
    bh_settle(values + 4 * (TILE_ELEMS - 1));
    bh_cb_push_back(RCB_VALUES, 1);

    // Experts in the order of their numbers, so that all cards agree.
    BH_L1_PTR out = bh_l1(table);
    uint32_t count = 0;
    uint32_t used[32];
    for (uint32_t i = 0; i < 32; ++i) used[i] = 0;
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t k = 0; k < chosen; ++k) used[who[r * chosen + k] / 32] |= 1u << who[r * chosen + k] % 32;
    for (uint32_t e = 0; e < experts && e < 1024; ++e) {
        if (!(used[e / 32] >> e % 32 & 1)) continue;
        BH_L1_PTR to = out + 4 + count++ * wide;
        to[0] = bh_l1(place)[2 * e];
        to[1] = e;
        to[2] = bh_l1(place)[2 * e + 1];
        to[3] = 0;
        for (uint32_t r = 0; r < rows; ++r) to[4 + r] = 0;
    }
    bh_cb_wait_front(RCB_SHARES, 1);
    bh_invalidate_l1();
    const uint32_t shares = bh_cb_read_ptr(RCB_SHARES);
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t k = 0; k < chosen; ++k) {
            uint32_t i = 0;
            while (i < count && out[4 + i * wide + 1] != who[r * chosen + k]) ++i;
            if (i < count) out[4 + i * wide + 4 + r] = bh_l1(shares)[tile_word(r, k)];
        }
    bh_cb_pop_front(RCB_SHARES, 1);
    out[0] = count;
    out[1] = rows;
    out[2] = 0;
    out[3] = 0;
    bh_settle(table + 4 * (4 + count * wide) - 4);
    bh_mcast_write(table, bh_mcast_over(0, cores - 1, table), 4 * (4 + count * wide), cores - 1);
    bh_tell_all(0, cores - 1, bh_semaphore_addr(SEM_ROUTE_TABLE), 1, cores - 1);
    bh_noc_write_barrier();
}

// Per-core args: {role, column, root, cores}. role 0 scores 32 experts, 1 is the root.
void nn_route_io_main(uint32_t risc) {
    bh_mover_init(risc);
    if (risc != BH_RISC_BRISC) return;
    if (bh_get_arg_u32(0) == 0) route_score_core(bh_get_arg_u32(1), bh_get_arg_u32(2));
    else route_root(bh_get_common_arg_u32(R_COLUMNS), bh_get_arg_u32(3));
}

// out = a[ta] * b[tb] on the FPU for one 32x32 product.
static void product(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t out) {
    bh_matmul_init(a, b, 0, 1, 1, 1);
    bh_tile_regs_acquire();
    bh_matmul_block(a, b, ta, tb, 0, 1, 1, 1);
    bh_tile_regs_commit();
    bh_tile_regs_wait();
    bh_reconfig_pack(out);
    bh_cb_reserve_back(out, 1);
    bh_pack_tile(0, out);
    bh_tile_regs_release();
    bh_cb_push_back(out, 1);
}

// exp(values - rowmax) / rowsum, using only copy, reduce, matmul and SFPU.
static void softmax_rows(void) {
    bh_cb_wait_front(RCB_VALUES, 1);
    bh_cb_wait_front(RCB_SCALER, 1);
    bh_reduce_init(RCB_VALUES, RCB_SCALER, BH_REDUCE_ROW);
    bh_tile_regs_acquire();
    bh_reduce_max_tile(RCB_VALUES, RCB_SCALER, 0, 0, BH_REDUCE_ROW);
    bh_tile_regs_commit();
    bh_tile_regs_wait();
    bh_reconfig_pack(RCB_TOP);
    bh_cb_reserve_back(RCB_TOP, 1);
    bh_pack_tile(0, RCB_TOP);
    bh_tile_regs_release();
    bh_cb_push_back(RCB_TOP, 1);
    bh_reduce_uninit();

    // -max in all columns
    bh_cb_wait_front(RCB_NEG_ONES, 1);
    product(RCB_TOP, RCB_NEG_ONES, 0, 0, RCB_SHIFTED);
    bh_cb_pop_front(RCB_TOP, 1);
    bh_cb_wait_front(RCB_SHIFTED, 1);

    bh_copy_init(RCB_VALUES);
    bh_tile_regs_acquire();
    bh_copy_tile(RCB_VALUES, 0, 0);
    bh_copy_init(RCB_SHIFTED);
    bh_copy_tile(RCB_SHIFTED, 0, 1);
    bh_sfpu_add_tile(0, 1, 0);
    bh_sfpu_exp_tile(0);
    bh_tile_regs_commit();
    bh_tile_regs_wait();
    bh_cb_pop_front(RCB_SHIFTED, 1);
    bh_reconfig_pack(RCB_SHIFTED);
    bh_cb_reserve_back(RCB_SHIFTED, 1);
    bh_pack_tile(0, RCB_SHIFTED);
    bh_tile_regs_release();
    bh_cb_push_back(RCB_SHIFTED, 1);
    bh_cb_pop_front(RCB_VALUES, 1);

    // Row sums in all columns, then their reciprocals
    bh_cb_wait_front(RCB_SHIFTED, 1);
    bh_cb_wait_front(RCB_ONES, 1);
    product(RCB_SHIFTED, RCB_ONES, 0, 0, RCB_SUMS);
    bh_cb_wait_front(RCB_SUMS, 1);
    bh_copy_init(RCB_SUMS);
    bh_tile_regs_acquire();
    bh_copy_tile(RCB_SUMS, 0, 1);
    bh_sfpu_recip_tile(1);
    bh_copy_init(RCB_SHIFTED);
    bh_copy_tile(RCB_SHIFTED, 0, 0);
    bh_sfpu_mul_tile(0, 1, 0);
    bh_tile_regs_commit();
    bh_tile_regs_wait();
    bh_reconfig_pack(RCB_SHARES);
    bh_cb_reserve_back(RCB_SHARES, 1);
    bh_pack_tile(0, RCB_SHARES);
    bh_tile_regs_release();
    bh_cb_push_back(RCB_SHARES, 1);
    bh_cb_pop_front(RCB_SUMS, 1);
    bh_cb_pop_front(RCB_SHIFTED, 1);
}

void nn_route_compute_main(uint32_t risc) {
    bh_compute_init(risc);
    if (bh_get_arg_u32(0) != 0) {
        bh_compute_hw_startup(RCB_ONES, RCB_VALUES, RCB_SHARES);
        softmax_rows();
        return;
    }
    const uint32_t inputs = bh_get_common_arg_u32(R_INPUTS);
    const bool biased = bh_get_common_arg_u32(R_BIAS) != 0;
    bh_compute_hw_startup(RCB_MATRIX, RCB_X, RCB_SCORES);
    bh_matmul_init(RCB_X, RCB_MATRIX, 0, 1, 1, inputs);
    bh_cb_wait_front(RCB_X, inputs);
    bh_cb_wait_front(RCB_MATRIX, inputs);
    bh_tile_regs_acquire();
    for (uint32_t k = 0; k < inputs; ++k) bh_matmul_block(RCB_X, RCB_MATRIX, k, k, 0, 1, 1, inputs);
    if (biased) {
        bh_cb_wait_front(RCB_BIAS, 1);
        bh_copy_init(RCB_BIAS);
        bh_copy_tile(RCB_BIAS, 0, 1);
        bh_sfpu_add_tile(0, 1, 2);  // score = logit + bias; tile 0 stays the value
    }
    bh_tile_regs_commit();
    bh_tile_regs_wait();
    bh_reconfig_pack(RCB_SCORES);
    bh_cb_reserve_back(RCB_SCORES, biased ? 2 : 1);
    bh_pack_tile(biased ? 2 : 0, RCB_SCORES);
    if (biased) bh_pack_tile(0, RCB_SCORES);
    bh_tile_regs_release();
    bh_cb_push_back(RCB_SCORES, biased ? 2 : 1);
    bh_cb_pop_front(RCB_X, inputs);
    bh_cb_pop_front(RCB_MATRIX, inputs);
}

// ---- Experts ----
// A unit is `columns` inner columns of an expert: up as width rows of columns*(1+gated) tiles, then down as
// eight pieces of columns rows of width/8 tiles. Page p (8 tiles) of unit u is in bank (p+u)%8.
// Limits of Dst: width <= 64, columns*(1+gated) <= 8 and columns <= 7.
enum { E_Z, E_Y, E_TABLE, E_WIDTH, E_COLUMNS, E_GATED, E_CORES, E_TILE };
enum { ECB_Z = 0, ECB_UP = 1, ECB_DOWN = 2, ECB_HIDDEN = 3, ECB_SHARE = 4, ECB_PARTS = 6, ECB_Y = 16, ECB_SUM = 17 };
enum { SEM_EXPERT_PARTS = 0, SEM_EXPERT_TABLE = SEM_ROUTE_TABLE };

typedef struct {
    uint32_t address, expert, unit, row_words;
    BH_L1_PTR share;
} unit_t;

// Unit number n over all experts of the table, in table order.
static bool unit_of(uint32_t table, uint32_t n, unit_t *u) {
    BH_L1_PTR t = bh_l1(table);
    const uint32_t count = t[0], wide = 4 + t[1];
    for (uint32_t i = 0; i < count; ++i) {
        BH_L1_PTR e = t + 4 + i * wide;
        if (n < e[2]) {
            *u = (unit_t){e[0], e[1], n, t[1], e + 4};
            return true;
        }
        n -= e[2];
    }
    return false;
}
// Core i takes units i, 2*cores-1-i, 2*cores+i, ...: the long ones are not followed by a long one.
BH_INLINE uint32_t spread_unit(uint32_t core, uint32_t cores, uint32_t turn) {
    return turn * cores + (turn & 1 ? cores - 1 - core : core);
}

static void read_tiles(const unit_t *u, uint32_t first, uint32_t count, uint32_t tile_bytes, uint32_t l1) {
    const uint32_t noc = bh_noc_index(), page = BFP_PAGE_TILES * tile_bytes;
    for (uint32_t t = first; t < first + count;) {
        const uint32_t p = t / BFP_PAGE_TILES, offset = t % BFP_PAGE_TILES;
        uint32_t n = BFP_PAGE_TILES - offset;
        if (n > first + count - t) n = first + count - t;
        bh_noc_async_read(bh_dram_bank_addr(noc, (p + u->unit) % BH_NUM_DRAM_BANKS,
                                            u->address + u->unit * page + p / BH_NUM_DRAM_BANKS * page + offset * tile_bytes),
                          l1 + (t - first) * tile_bytes, n * tile_bytes);
        t += n;
    }
}

// Number of units of all experts.
static uint32_t unit_total(uint32_t table) {
    BH_L1_PTR t = bh_l1(table);
    uint32_t total = 0;
    for (uint32_t i = 0; i < t[0]; ++i) total += t[4 + i * (4 + t[1]) + 2];
    return total;
}

void nn_experts_io_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t width = bh_get_common_arg_u32(E_WIDTH), columns = bh_get_common_arg_u32(E_COLUMNS),
                   cores = bh_get_common_arg_u32(E_CORES), table = bh_get_common_arg_u32(E_TABLE),
                   tile = bh_get_common_arg_u32(E_TILE);
    const uint32_t outs = columns * (1 + bh_get_common_arg_u32(E_GATED)), piece = width / 8, me = bh_me();
    bh_until(bh_semaphore_addr(SEM_EXPERT_TABLE), 1);
    const uint32_t total = unit_total(table);

    if (risc == BH_RISC_BRISC) {
        const bh_dram_accessor_t z = bh_dram_init(bh_get_common_arg_u32(E_Z), bh_cb_page_bytes(ECB_Z));
        bh_cb_reserve_back(ECB_Z, width);
        for (uint32_t t = 0; t < width; ++t) bh_dram_read_page(&z, t, bh_cb_write_ptr(ECB_Z) + t * z.page_bytes);
        bh_noc_read_barrier();
        bh_cb_push_back(ECB_Z, width);
    }
    uint32_t turn = 0;
    for (;; ++turn) {
        unit_t u;
        const uint32_t n = spread_unit(me, cores, turn);
        if (n >= total || !unit_of(table, n, &u)) break;
        if (risc == BH_RISC_BRISC) {
            for (uint32_t k = 0; k < width; ++k) {  // one row of up per step of the inner dimension
                bh_cb_reserve_back(ECB_UP, outs);
                read_tiles(&u, k * outs, outs, tile, bh_cb_write_ptr(ECB_UP));
                bh_noc_read_barrier();
                bh_cb_push_back(ECB_UP, outs);
            }
            for (uint32_t p = 0; p < width / piece; ++p)
                for (uint32_t k = 0; k < columns; ++k) {
                    bh_cb_reserve_back(ECB_DOWN, piece);
                    read_tiles(&u, width * outs + (p * columns + k) * piece, piece, tile, bh_cb_write_ptr(ECB_DOWN));
                    bh_noc_read_barrier();
                    bh_cb_push_back(ECB_DOWN, piece);
                }
        } else {
            // The weight of each row, in all columns of a tile.
            bh_cb_reserve_back(ECB_SHARE, 1);
            const uint32_t at = bh_cb_write_ptr(ECB_SHARE);
            for (uint32_t r = 0; r < 32; ++r)
                for (uint32_t c = 0; c < 32; ++c) bh_l1(at)[tile_word(r, c)] = r < u.row_words ? u.share[r] : 0;
            bh_settle(at + 4 * (TILE_ELEMS - 1));
            bh_cb_push_back(ECB_SHARE, 1);
        }
    }

    // Output tile t is owned by core t % cores, which adds up the parts of all cores.
    const uint32_t part = bh_cb_page_bytes(ECB_Y), landing = bh_cb_write_ptr(ECB_PARTS);
    if (risc == BH_RISC_NCRISC) {
        bh_cb_wait_front(ECB_Y, width);
        const uint32_t from = bh_cb_read_ptr(ECB_Y);
        for (uint32_t t = 0; t < width; ++t)
            bh_noc_async_write(from + t * part, bh_core_addr(t % cores, landing + (me * ((width + cores - 1) / cores) + t / cores) * part), part);
        bh_noc_write_barrier();
        for (uint32_t c = 0; c < cores && c < width; ++c) bh_raise(c, bh_semaphore_addr(SEM_EXPERT_PARTS), 1);
        bh_noc_atomic_barrier();
        if (me < width) {
            const uint32_t mine = (width - me + cores - 1) / cores;
            const bh_dram_accessor_t y = bh_dram_init(bh_get_common_arg_u32(E_Y), bh_cb_page_bytes(ECB_SUM));
            bh_until(bh_semaphore_addr(SEM_EXPERT_PARTS), cores);
            bh_cb_reserve_back(ECB_PARTS, cores * ((width + cores - 1) / cores));
            bh_cb_push_back(ECB_PARTS, cores * ((width + cores - 1) / cores));
            for (uint32_t i = 0; i < mine; ++i) {
                bh_cb_wait_front(ECB_SUM, 1);
                bh_dram_write_page(&y, i * cores + me, bh_cb_read_ptr(ECB_SUM));
                bh_noc_write_barrier();
                bh_cb_pop_front(ECB_SUM, 1);
            }
        }
    }
}

// Sums the parts of all cores for each owned output tile.
static void experts_sum_parts(uint32_t width, uint32_t cores, uint32_t me) {
    if (me >= width) return;
    const uint32_t each = (width + cores - 1) / cores, mine = (width - me + cores - 1) / cores;
    bh_cb_wait_front(ECB_PARTS, cores * each);
    bh_copy_init(ECB_PARTS);
    for (uint32_t i = 0; i < mine; ++i) {
        bh_tile_regs_acquire();
        bh_copy_tile(ECB_PARTS, i, 0);
        for (uint32_t c = 1; c < cores; ++c) {
            bh_copy_tile(ECB_PARTS, c * each + i, 1);
            bh_sfpu_add_tile(0, 1, 0);
        }
        bh_tile_regs_commit();
        bh_tile_regs_wait();
        bh_reconfig_pack(ECB_SUM);
        bh_cb_reserve_back(ECB_SUM, 1);
        bh_pack_tile(0, ECB_SUM);
        bh_tile_regs_release();
        bh_cb_push_back(ECB_SUM, 1);
    }
    bh_cb_pop_front(ECB_PARTS, cores * each);
}

void nn_experts_compute_main(uint32_t risc) {
    bh_compute_init(risc);
    const uint32_t width = bh_get_common_arg_u32(E_WIDTH), columns = bh_get_common_arg_u32(E_COLUMNS),
                   gated = bh_get_common_arg_u32(E_GATED), cores = bh_get_common_arg_u32(E_CORES),
                   table = bh_get_common_arg_u32(E_TABLE);
    const uint32_t outs = columns * (1 + gated), piece = width / 8, me = bh_me();
    bh_compute_hw_startup(ECB_UP, ECB_Z, ECB_HIDDEN);
    bh_noc_semaphore_wait_min(bh_l1(bh_semaphore_addr(SEM_EXPERT_TABLE)), 1);
    const uint32_t total = unit_total(table);
    bh_cb_wait_front(ECB_Z, width);
    bool any = false;
    for (uint32_t turn = 0; spread_unit(me, cores, turn) < total; ++turn) {
        // h = silu(gate) * up, or silu(up)
        bh_matmul_init(ECB_Z, ECB_UP, 0, outs, 1, width);
        bh_tile_regs_acquire();
        for (uint32_t k = 0; k < width; ++k) {
            bh_cb_wait_front(ECB_UP, outs);
            bh_matmul_block(ECB_Z, ECB_UP, k, 0, 0, outs, 1, width);
            bh_cb_pop_front(ECB_UP, outs);
        }
        for (uint32_t c = 0; c < columns; ++c)
            if (gated) bh_sfpu_silu_glu_tile(c, columns + c, c);
            else bh_sfpu_silu_tile(c);
        // Weighting h by the share of its row weighs the output; tile `columns` is free by now.
        bh_cb_wait_front(ECB_SHARE, 1);
        bh_copy_init(ECB_SHARE);
        bh_copy_tile(ECB_SHARE, 0, columns);
        for (uint32_t c = 0; c < columns; ++c) bh_sfpu_mul_tile(c, columns, c);
        bh_tile_regs_commit();
        bh_tile_regs_wait();
        bh_reconfig_pack(ECB_HIDDEN);
        bh_cb_reserve_back(ECB_HIDDEN, columns);
        for (uint32_t c = 0; c < columns; ++c) bh_pack_tile(c, ECB_HIDDEN);
        bh_tile_regs_release();
        bh_cb_push_back(ECB_HIDDEN, columns);

        // y += h x down, added in L1 by the packer after the first unit
        bh_cb_wait_front(ECB_HIDDEN, columns);
        for (uint32_t p = 0; p < width / piece; ++p) {
            bh_matmul_init(ECB_HIDDEN, ECB_DOWN, 0, piece, 1, columns);
            bh_tile_regs_acquire();
            for (uint32_t k = 0; k < columns; ++k) {
                bh_cb_wait_front(ECB_DOWN, piece);
                bh_matmul_block(ECB_HIDDEN, ECB_DOWN, k, 0, 0, piece, 1, columns);
                bh_cb_pop_front(ECB_DOWN, piece);
            }
            bh_tile_regs_commit();
            bh_tile_regs_wait();
            bh_reconfig_pack(ECB_Y);
            bh_pack_l1_acc(any);
            bh_cb_reserve_back(ECB_Y, width);
            for (uint32_t c = 0; c < piece; ++c) bh_pack_tile_at(c, ECB_Y, p * piece + c);
            bh_pack_l1_acc(false);
            bh_tile_regs_release();
        }
        bh_cb_pop_front(ECB_HIDDEN, columns);
        bh_cb_pop_front(ECB_SHARE, 1);
        any = true;
    }
    if (bh_is_pack() && !any) {  // A core without units still sends zeros.
        bh_cb_reserve_back(ECB_Y, width);
        for (uint32_t i = 0; i < width * bh_cbs[ECB_Y].page_bytes / 4; ++i) bh_l1(bh_cb_write_ptr(ECB_Y))[i] = 0;
    }
    bh_cb_push_back(ECB_Y, width);
    bh_cb_pop_front(ECB_Z, width);
    bh_compute_hw_startup(ECB_PARTS, ECB_PARTS, ECB_SUM);
    experts_sum_parts(width, cores, me);
}

// ---- Top-k over cards (nn_pick_all) ----
// Lists hold {key, word} pairs, best first. Args: lists, words, keys (0: none), rows, rows per core, many, cards.
enum { P_LISTS, P_WORDS, P_KEYS, P_ROWS, P_EACH, P_MANY, P_CARDS };
enum { PCB_ROOM = 0 };

void nn_pick_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t rows = bh_get_common_arg_u32(P_ROWS), each = bh_get_common_arg_u32(P_EACH),
                   many = bh_get_common_arg_u32(P_MANY), cards = bh_get_common_arg_u32(P_CARDS);
    const uint32_t first = bh_me() * each, mine = first >= rows ? 0 : rows - first < each ? rows - first : each;
    if (!mine || many > MOE_MAX_CHOSEN) return;
    const uint32_t page = (8 * many + 63) & ~63u, half = (4 * many + 63) & ~63u, room = bh_cb_write_ptr(PCB_ROOM);
    const bh_dram_accessor_t lists = bh_dram_init(bh_get_common_arg_u32(P_LISTS), page),
                             words = bh_dram_init(bh_get_common_arg_u32(P_WORDS), half);
    const uint32_t keys_at = bh_get_common_arg_u32(P_KEYS);
    for (uint32_t i = 0; i < mine; ++i)
        for (uint32_t c = 0; c < cards; ++c) bh_dram_read_page(&lists, (first + i) * cards + c, room + (i * cards + c) * page);
    bh_noc_read_barrier();
    for (uint32_t i = 0; i < mine; ++i) {
        best_t best;
        best_clear(&best, many);
        for (uint32_t c = 0; c < cards; ++c) {
            BH_L1_PTR list = bh_l1(room + (i * cards + c) * page);
            for (uint32_t k = 0; k < many; ++k) best_see(&best, many, (int32_t)list[2 * k], (uint32_t)list[2 * k], list[2 * k + 1]);
        }
        const uint32_t out = room + mine * cards * page + i * 2 * half;
        for (uint32_t k = 0; k < many; ++k) bh_l1(out)[k] = best.who[k], bh_l1(out + half)[k] = best.value[k];
        bh_settle(out + half + 4 * (many - 1));
        bh_noc_async_write(out, bh_dram_noc_addr(&words, first + i, 0), 4 * many);
        if (keys_at) {
            const bh_dram_accessor_t keys = bh_dram_init(keys_at, half);
            bh_noc_async_write(out + half, bh_dram_noc_addr(&keys, first + i, 0), 4 * many);
        }
    }
    bh_noc_write_barrier();
}
