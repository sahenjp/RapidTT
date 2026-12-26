// Residual add with RMS norm over all cores, stream mixing, and sums across cores.
// Condensed port of nn_residual*, nn_streams*, nn_sum*. FP32 tiles; constants come from the host as float bits.
#include "bh_compute.h"
#include "bh_ring.h"

enum { TILE_ELEMS = 1024, MAX_STREAMS = 3, MAX_EACH = 8 };
enum { SEM_PARTS = 0, SEM_FACTOR = 1 };

static void push_filled(uint32_t cb, uint32_t bits) {
    bh_cb_reserve_back(cb, 1);
    const uint32_t at = bh_cb_write_ptr(cb);
    for (uint32_t i = 0; i < TILE_ELEMS; ++i) bh_l1(at)[i] = bits;
    bh_settle(at + 4 * (TILE_ELEMS - 1));
    bh_cb_push_back(cb, 1);
}
static void read_tiles(uint32_t cb, uint32_t address, uint32_t first, uint32_t n) {
    const bh_dram_accessor_t a = bh_dram_init(address, bh_cb_page_bytes(cb));
    bh_cb_reserve_back(cb, n);
    for (uint32_t i = 0; i < n; ++i) bh_dram_read_page(&a, first + i, bh_cb_write_ptr(cb) + i * a.page_bytes);
    bh_noc_read_barrier();
    bh_cb_push_back(cb, n);
}
static void write_tiles(uint32_t cb, uint32_t address, uint32_t first, uint32_t n) {
    const bh_dram_accessor_t a = bh_dram_init(address, bh_cb_page_bytes(cb));
    bh_cb_wait_front(cb, n);
    for (uint32_t i = 0; i < n; ++i) bh_dram_write_page(&a, first + i, bh_cb_read_ptr(cb) + i * a.page_bytes);
    bh_noc_write_barrier();
    bh_cb_pop_front(cb, n);
}
static void load_tile(uint32_t cb, uint32_t tile, uint32_t dst) {
    bh_copy_init(cb);
    bh_copy_tile(cb, tile, dst);
}
static void pack_push(uint32_t cb) {
    bh_tile_regs_commit();
    bh_tile_regs_wait();
    bh_reconfig_pack(cb);
    bh_cb_reserve_back(cb, 1);
    bh_pack_tile(0, cb);
    bh_tile_regs_release();
    bh_cb_push_back(cb, 1);
}

// ---- RMS norm over the parts that the cores hold ----
// Each core: column 0 of a tile has the sums of squares of its rows. The root adds these, and sends all cores a tile
// with 1/rms of each row in all columns.
enum { CB_ONES = 7, CB_SQUARES = 3, CB_SUM = 4, CB_PARTS = 5, CB_FACTOR = 6, CB_MEAN = 8, CB_TOTAL = 9, CB_COLUMN = 10 };

// cb_in holds n tiles; leaves them there.
static void sum_squares(uint32_t cb_in, uint32_t n) {
    bh_cb_wait_front(cb_in, n);
    bh_tile_regs_acquire();
    for (uint32_t i = 0; i < n; ++i) {
        load_tile(cb_in, i, 1);
        bh_sfpu_mul_tile(1, 1, 1);
        if (i) bh_sfpu_add_tile(0, 1, 0);
        else {
            load_tile(cb_in, i, 0);
            bh_sfpu_mul_tile(0, 0, 0);
        }
    }
    pack_push(CB_SQUARES);
    bh_cb_wait_front(CB_SQUARES, 1);
    bh_cb_wait_front(CB_ONES, 1);
    bh_reduce_init(CB_SQUARES, CB_ONES, BH_REDUCE_ROW);
    bh_tile_regs_acquire();
    bh_reduce_sum_tile(CB_SQUARES, CB_ONES, 0, 0, BH_REDUCE_ROW);
    pack_push(CB_SUM);
    bh_reduce_uninit();
    bh_cb_pop_front(CB_SQUARES, 1);
}

// Root: adds `cores` tiles of CB_PARTS; MEAN holds 1/width, TOTAL epsilon.
static void factors(uint32_t cores) {
    bh_cb_wait_front(CB_PARTS, cores);
    bh_cb_wait_front(CB_MEAN, 1);
    bh_cb_wait_front(CB_TOTAL, 1);
    bh_tile_regs_acquire();
    load_tile(CB_PARTS, 0, 0);
    for (uint32_t c = 1; c < cores; ++c) {
        load_tile(CB_PARTS, c, 1);
        bh_sfpu_add_tile(0, 1, 0);
    }
    load_tile(CB_MEAN, 0, 1);
    bh_sfpu_mul_tile(0, 1, 0);
    load_tile(CB_TOTAL, 0, 1);
    bh_sfpu_add_tile(0, 1, 0);
    bh_sfpu_rsqrt_tile(0);
    pack_push(CB_COLUMN);
    bh_cb_pop_front(CB_PARTS, cores);
    bh_cb_wait_front(CB_COLUMN, 1);
    bh_matmul_init(CB_COLUMN, CB_ONES, 0, 1, 1, 1);  // Column 0 to all columns
    bh_tile_regs_acquire();
    bh_matmul_block(CB_COLUMN, CB_ONES, 0, 0, 0, 1, 1, 1);
    pack_push(CB_FACTOR);
    bh_cb_pop_front(CB_COLUMN, 1);
}

// out = in * factor for n tiles. CB_FACTOR is never popped: the root's mover may still have to send it.
static void apply_factor(uint32_t cb_in, uint32_t n, uint32_t cb_out) {
    bh_cb_wait_front(CB_FACTOR, 1);
    for (uint32_t i = 0; i < n; ++i) {
        bh_tile_regs_acquire();
        load_tile(cb_in, i, 0);
        load_tile(CB_FACTOR, 0, 1);
        bh_sfpu_mul_tile(0, 1, 0);
        pack_push(cb_out);
    }
}

// Mover half: sends the sums to the root, and takes part in the factor multicast. cores count the workers.
static void norm_exchange(uint32_t root, uint32_t cores) {
    const uint32_t parts = bh_cb_write_ptr(CB_PARTS), factor = bh_cb_write_ptr(CB_FACTOR),
                   bytes = bh_cb_page_bytes(CB_SUM), me = bh_me();
    const uint32_t arrived = bh_semaphore_addr(SEM_PARTS), ready = bh_semaphore_addr(SEM_FACTOR);
    bh_cb_wait_front(CB_SUM, 1);
    bh_noc_async_write(bh_cb_read_ptr(CB_SUM), bh_core_addr(root, parts + me * bytes), bytes);
    bh_tell(root, arrived, 1);
    if (me == root) {
        bh_until(arrived, cores);
        bh_cb_reserve_back(CB_PARTS, cores);
        bh_cb_push_back(CB_PARTS, cores);
        bh_cb_wait_front(CB_FACTOR, 1);
        const uint32_t size = bh_cb_page_bytes(CB_FACTOR);
        bh_mcast_write(bh_cb_read_ptr(CB_FACTOR), bh_mcast_over(0, cores - 1, factor), size, cores - 1);
        bh_tell_all(0, cores - 1, ready, 1, cores - 1);
    } else {
        bh_until(ready, 1);
        bh_cb_reserve_back(CB_FACTOR, 1);
        bh_cb_push_back(CB_FACTOR, 1);
    }
    bh_cb_pop_front(CB_SUM, 1);
    bh_noc_write_barrier();
    bh_noc_atomic_barrier();
}

static void norm_constants(uint32_t root, uint32_t mean_bits, uint32_t eps_bits) {
    push_filled(CB_ONES, bh_f32_to_u32(1.0f));
    if (bh_me() == root) {
        push_filled(CB_MEAN, mean_bits);
        push_filled(CB_TOTAL, eps_bits);
    }
}

// ---- Residual ----
enum { R_X, R_Y, R_OUT, R_EACH, R_CORES, R_ROOT, R_MEAN, R_EPS, R_SCALE };
enum { RCB_X = 0, RCB_Y = 1, RCB_SCALE = 2, RCB_ADDED = 11, RCB_OUT = 16 };

void nn_residual_io_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t each = bh_get_common_arg_u32(R_EACH), cores = bh_get_common_arg_u32(R_CORES),
                   root = bh_get_common_arg_u32(R_ROOT), me = bh_me();
    if (risc == BH_RISC_BRISC) {
        norm_constants(root, bh_get_common_arg_u32(R_MEAN), bh_get_common_arg_u32(R_EPS));
        read_tiles(RCB_X, bh_get_common_arg_u32(R_X), me * each, each);
        read_tiles(RCB_Y, bh_get_common_arg_u32(R_Y), me * each, each);
        push_filled(RCB_SCALE, bh_get_common_arg_u32(R_SCALE));
        norm_exchange(root, cores);
    } else {
        write_tiles(RCB_OUT, bh_get_common_arg_u32(R_OUT), me * each, each);
    }
}

// out = (x + y * scale) / rms
void nn_residual_compute_main(uint32_t risc) {
    bh_compute_init(risc);
    const uint32_t each = bh_get_common_arg_u32(R_EACH), cores = bh_get_common_arg_u32(R_CORES),
                   root = bh_get_common_arg_u32(R_ROOT);
    bh_compute_hw_startup(CB_ONES, RCB_X, RCB_OUT);
    bh_cb_wait_front(RCB_X, each);
    bh_cb_wait_front(RCB_Y, each);
    bh_cb_wait_front(RCB_SCALE, 1);
    for (uint32_t i = 0; i < each; ++i) {
        bh_tile_regs_acquire();
        load_tile(RCB_Y, i, 0);
        load_tile(RCB_SCALE, 0, 1);
        bh_sfpu_mul_tile(0, 1, 0);
        load_tile(RCB_X, i, 1);
        bh_sfpu_add_tile(0, 1, 0);
        pack_push(RCB_ADDED);
    }
    sum_squares(RCB_ADDED, each);
    if (bh_logical_y() * BH_WIDE + bh_logical_x() == root) factors(cores);
    apply_factor(RCB_ADDED, each, RCB_OUT);
    bh_cb_pop_front(RCB_ADDED, each);
    bh_cb_pop_front(RCB_X, each);
    bh_cb_pop_front(RCB_Y, each);
    bh_cb_pop_front(RCB_SCALE, 1);
}

// ---- Streams ----
// state[s] = state[s] * stay[s] + update * put[s], and line = a state0 + b state1 + c state2, normed.
enum { S_STATE, S_UPDATE, S_LINE, S_EACH, S_CORES, S_ROOT, S_MEAN, S_EPS, S_COUNT, S_STAY, S_PUT = S_STAY + MAX_STREAMS,
       S_READ = S_PUT + MAX_STREAMS };
enum { TCB_STATE = 0, TCB_UPDATE = 1, TCB_STAY = 2, TCB_PUT = 12, TCB_READ = 13, TCB_KEPT = 14, TCB_MIX = 11, TCB_LINE = 17 };

void nn_streams_io_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t each = bh_get_common_arg_u32(S_EACH), cores = bh_get_common_arg_u32(S_CORES),
                   root = bh_get_common_arg_u32(S_ROOT), count = bh_get_common_arg_u32(S_COUNT), me = bh_me();
    if (risc == BH_RISC_BRISC) {
        norm_constants(root, bh_get_common_arg_u32(S_MEAN), bh_get_common_arg_u32(S_EPS));
        for (uint32_t s = 0; s < count; ++s) push_filled(TCB_STAY, bh_get_common_arg_u32(S_STAY + s));
        for (uint32_t s = 0; s < count; ++s) push_filled(TCB_PUT, bh_get_common_arg_u32(S_PUT + s));
        for (uint32_t s = 0; s < count; ++s) push_filled(TCB_READ, bh_get_common_arg_u32(S_READ + s));
        read_tiles(TCB_STATE, bh_get_common_arg_u32(S_STATE), me * count * each, count * each);
        read_tiles(TCB_UPDATE, bh_get_common_arg_u32(S_UPDATE), me * each, each);
        norm_exchange(root, cores);
    } else {
        write_tiles(TCB_KEPT, bh_get_common_arg_u32(S_STATE), me * count * each, count * each);
        write_tiles(TCB_LINE, bh_get_common_arg_u32(S_LINE), me * each, each);
    }
}

void nn_streams_compute_main(uint32_t risc) {
    bh_compute_init(risc);
    const uint32_t each = bh_get_common_arg_u32(S_EACH), cores = bh_get_common_arg_u32(S_CORES),
                   root = bh_get_common_arg_u32(S_ROOT), count = bh_get_common_arg_u32(S_COUNT);
    bh_compute_hw_startup(CB_ONES, TCB_STATE, TCB_LINE);
    bh_cb_wait_front(TCB_STAY, count);
    bh_cb_wait_front(TCB_PUT, count);
    bh_cb_wait_front(TCB_READ, count);
    bh_cb_wait_front(TCB_STATE, count * each);
    bh_cb_wait_front(TCB_UPDATE, each);
    for (uint32_t e = 0; e < each; ++e) {
        bh_tile_regs_acquire();
        for (uint32_t s = 0; s < count; ++s) {
            load_tile(TCB_STATE, s * each + e, s);
            load_tile(TCB_STAY, s, 4);
            bh_sfpu_mul_tile(s, 4, s);
            load_tile(TCB_UPDATE, e, 4);
            load_tile(TCB_PUT, s, 5);
            bh_sfpu_mul_tile(4, 5, 4);
            bh_sfpu_add_tile(s, 4, s);
        }
        load_tile(TCB_READ, 0, 4);
        bh_sfpu_mul_tile(0, 4, 3);
        for (uint32_t s = 1; s < count; ++s) {
            load_tile(TCB_READ, s, 4);
            bh_sfpu_mul_tile(s, 4, 5);
            bh_sfpu_add_tile(3, 5, 3);
        }
        bh_tile_regs_commit();
        bh_tile_regs_wait();
        bh_cb_reserve_back(TCB_KEPT, count);
        for (uint32_t s = 0; s < count; ++s) bh_pack_tile(s, TCB_KEPT);
        bh_cb_reserve_back(TCB_MIX, 1);
        bh_pack_tile(3, TCB_MIX);
        bh_tile_regs_release();
        bh_cb_push_back(TCB_KEPT, count);
        bh_cb_push_back(TCB_MIX, 1);
    }
    sum_squares(TCB_MIX, each);
    if (bh_logical_y() * BH_WIDE + bh_logical_x() == root) factors(cores);
    apply_factor(TCB_MIX, each, TCB_LINE);
    bh_cb_pop_front(TCB_MIX, each);
    bh_cb_pop_front(TCB_STATE, count * each);
    bh_cb_pop_front(TCB_UPDATE, each);
}

// ---- Sum ----
// Cores send their tiles to the root, which adds them and gives all cores the result. The cores fill a rectangle.
enum { U_IN, U_OUT, U_TILES, U_CORES, U_ROOT };
enum { UCB_PART = 0, UCB_PARTS = 1, UCB_LINE = 16 };

void nn_sum_io_main(uint32_t risc) {
    bh_mover_init(risc);
    if (risc != BH_RISC_BRISC) return;
    const uint32_t tiles = bh_get_common_arg_u32(U_TILES), cores = bh_get_common_arg_u32(U_CORES),
                   root = bh_get_common_arg_u32(U_ROOT), me = bh_me();
    const uint32_t bytes = bh_cb_page_bytes(UCB_PART), parts = bh_cb_write_ptr(UCB_PARTS),
                   line = bh_cb_write_ptr(UCB_LINE), arrived = bh_semaphore_addr(SEM_PARTS),
                   ready = bh_semaphore_addr(SEM_FACTOR);
    read_tiles(UCB_PART, bh_get_common_arg_u32(U_IN), me * tiles, tiles);
    bh_noc_async_write(bh_cb_read_ptr(UCB_PART), bh_core_addr(root, parts + me * tiles * bytes), tiles * bytes);
    bh_tell(root, arrived, 1);
    if (me == root) {
        bh_until(arrived, cores);
        bh_cb_reserve_back(UCB_PARTS, cores * tiles);
        bh_cb_push_back(UCB_PARTS, cores * tiles);
        bh_cb_wait_front(UCB_LINE, tiles);
        const uint32_t size = tiles * bh_cb_page_bytes(UCB_LINE);
        bh_mcast_write(bh_cb_read_ptr(UCB_LINE), bh_mcast_over(0, cores - 1, line), size, cores - 1);
        bh_tell_all(0, cores - 1, ready, 1, cores - 1);
        write_tiles(UCB_LINE, bh_get_common_arg_u32(U_OUT), 0, tiles);
    } else {
        bh_until(ready, 1);
        bh_cb_reserve_back(UCB_LINE, tiles);  // The result stays in L1 for the next program.
        bh_cb_push_back(UCB_LINE, tiles);
    }
    bh_cb_pop_front(UCB_PART, tiles);
    bh_noc_write_barrier();
    bh_noc_atomic_barrier();
}

void nn_sum_compute_main(uint32_t risc) {
    bh_compute_init(risc);
    const uint32_t tiles = bh_get_common_arg_u32(U_TILES), cores = bh_get_common_arg_u32(U_CORES),
                   root = bh_get_common_arg_u32(U_ROOT);
    if (bh_logical_y() * BH_WIDE + bh_logical_x() != root) return;
    bh_compute_hw_startup(UCB_PARTS, UCB_PARTS, UCB_LINE);
    bh_cb_wait_front(UCB_PARTS, cores * tiles);
    for (uint32_t t = 0; t < tiles; ++t) {
        bh_tile_regs_acquire();
        load_tile(UCB_PARTS, t, 0);
        for (uint32_t c = 1; c < cores; ++c) {
            load_tile(UCB_PARTS, c * tiles + t, 1);
            bh_sfpu_add_tile(0, 1, 0);
        }
        pack_push(UCB_LINE);
    }
    bh_cb_pop_front(UCB_PARTS, cores * tiles);
}
