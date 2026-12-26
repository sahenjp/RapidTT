// Entry stage: the state of each row from the ring of kept rows, its RMS norm over four streams, and the same for
// prefill chunks. Condensed port of nn_entry*.
#include "bh_compute.h"
#include "bh_ring.h"

enum { TILE_ELEMS = 1024, ENTRY_STREAMS = 4, ENTRY_ROWS = 32, ENTRY_HALF = 32, ENTRY_STREAM_ROW = 64 };
enum { ENTRY_RING = 64, ENTRY_ROW_BYTES = ENTRY_STREAMS * ENTRY_STREAM_ROW };
#define ENTRY_NONE 0xFFFFFFFFu

BH_INLINE uint32_t tile_word(uint32_t r, uint32_t c) { return ((r / 16 * 2 + c / 16) * 256) + r % 16 * 16 + c % 16; }
// Byte offset of the left half of row r in a BF16 tile; the right half is one face (512 bytes) on.
BH_INLINE uint32_t row_left(uint32_t r) { return r / 16 * 1024 + r % 16 * 32; }

static void copy_words(uint32_t to, uint32_t from, uint32_t bytes) {
    for (uint32_t i = 0; i < bytes; i += 4) *bh_l1(to + i) = *bh_l1(from + i);
}
static void clear_words(uint32_t to, uint32_t bytes) {
    for (uint32_t i = 0; i < bytes; i += 4) *bh_l1(to + i) = 0;
}
static void put_row(uint32_t tile, uint32_t r, uint32_t from) {
    copy_words(tile + row_left(r), from, ENTRY_HALF);
    copy_words(tile + row_left(r) + 512, from + ENTRY_HALF, ENTRY_HALF);
}
static void take_row(uint32_t tile, uint32_t r, uint32_t to) {
    copy_words(to, tile + row_left(r), ENTRY_HALF);
    copy_words(to + ENTRY_HALF, tile + row_left(r) + 512, ENTRY_HALF);
}
static void clear_row(uint32_t tile, uint32_t r) {
    clear_words(tile + row_left(r), ENTRY_HALF);
    clear_words(tile + row_left(r) + 512, ENTRY_HALF);
}

// ---- Decode step ----
// The table has position, slot and first of the rows at the word offsets given. A row's state is taken from the
// ring at position - 1, or from the row before it in the step.
enum { E_TABLE, E_SCALE, E_KEPT, E_OUT, E_POSITION = E_OUT + ENTRY_STREAMS, E_SLOT, E_FIRST, E_ROWS, E_PARTS,
       E_HAS_BEFORE, E_HAS_NORM, E_MEAN, E_EPS };  // MEAN: 1 / width; both as float bits
enum { ECB_STATE = 0, ECB_SCALE = 1, ECB_ROOM = 2, ECB_ONES = 5, ECB_MEAN = 6, ECB_EPS = 7, ECB_FACTOR = 8,
       ECB_SQUARE = 9, ECB_SUM = 10, ECB_NORMED = 16 };

// Constant tiles of the norm, in the buffers that the decode and chunk programs share.
static void norm_constants(uint32_t mean_bits, uint32_t eps_bits) {
    const uint32_t cbs[3] = {ECB_ONES, ECB_MEAN, ECB_EPS};
    const uint32_t bits[3] = {bh_f32_to_u32(1.0f), mean_bits, eps_bits};
    for (uint32_t i = 0; i < 3; ++i) {
        bh_cb_reserve_back(cbs[i], 1);
        const uint32_t at = bh_cb_write_ptr(cbs[i]);
        for (uint32_t w = 0; w < TILE_ELEMS; ++w) bh_l1(at)[w] = bits[i];
        bh_settle(at + 4 * (TILE_ELEMS - 1));
        bh_cb_push_back(cbs[i], 1);
    }
}

static uint64_t kept_addr(const bh_dram_accessor_t *ring, uint32_t slot, uint32_t position) {
    const uint32_t page = slot * bh_get_common_arg_u32(E_PARTS) + bh_me();
    return bh_dram_noc_addr(ring, page, position % ENTRY_RING * ENTRY_ROW_BYTES);
}

void nn_entry_io_main(uint32_t risc) {
    bh_mover_init(risc);
    if (risc != BH_RISC_BRISC) return;
    const uint32_t rows = bh_get_common_arg_u32(E_ROWS), has_norm = bh_get_common_arg_u32(E_HAS_NORM);
    const bh_dram_accessor_t ring = bh_dram_init(bh_get_common_arg_u32(E_KEPT), ENTRY_RING * ENTRY_ROW_BYTES);
    if (has_norm) {
        norm_constants(bh_get_common_arg_u32(E_MEAN), bh_get_common_arg_u32(E_EPS));
        const bh_dram_accessor_t scale = bh_dram_init(bh_get_common_arg_u32(E_SCALE), bh_cb_page_bytes(ECB_SCALE));
        bh_cb_reserve_back(ECB_STATE, ENTRY_STREAMS);
        bh_cb_push_back(ECB_STATE, ENTRY_STREAMS);  // The step before has left it there.
        bh_cb_reserve_back(ECB_SCALE, ENTRY_STREAMS);
        for (uint32_t s = 0; s < ENTRY_STREAMS; ++s)
            bh_dram_read_page(&scale, bh_me() * ENTRY_STREAMS + s,
                              bh_cb_write_ptr(ECB_SCALE) + s * scale.page_bytes);
        bh_noc_read_barrier();
        bh_cb_push_back(ECB_SCALE, ENTRY_STREAMS);
    }
    if (!bh_get_common_arg_u32(E_HAS_BEFORE)) return;

    BH_L1_PTR table = bh_l1(bh_get_common_arg_u32(E_TABLE));
    BH_L1_PTR position = table + bh_get_common_arg_u32(E_POSITION);
    BH_L1_PTR slot = table + bh_get_common_arg_u32(E_SLOT);
    BH_L1_PTR first = table + bh_get_common_arg_u32(E_FIRST);
    const uint32_t room = bh_cb_write_ptr(ECB_ROOM);
    for (uint32_t r = 0; r < rows; ++r)
        if (position[r] != ENTRY_NONE && position[r] && (!has_norm || first[r] == r))
            bh_noc_async_read(kept_addr(&ring, slot[r], position[r] - 1), room + r * ENTRY_ROW_BYTES, ENTRY_ROW_BYTES);
    bh_noc_read_barrier();

    uint32_t normed = 0;
    if (has_norm) {
        bh_cb_wait_front(ECB_NORMED, ENTRY_STREAMS);
        normed = bh_cb_read_ptr(ECB_NORMED);
    }
    const uint32_t tile = bh_cb_page_bytes(ECB_STATE);
    for (uint32_t s = 0; s < ENTRY_STREAMS; ++s) {
        const uint32_t to = bh_get_common_arg_u32(E_OUT + s);
        for (uint32_t r = 0; r < ENTRY_ROWS; ++r) {
            const bool there = r < rows && position[r] != ENTRY_NONE && position[r];
            if (!there) clear_row(to, r);
            else if (!has_norm || first[r] == r) put_row(to, r, room + r * ENTRY_ROW_BYTES + s * ENTRY_STREAM_ROW);
            else {
                copy_words(to + row_left(r), normed + s * tile + row_left(r - 1), ENTRY_HALF);
                copy_words(to + row_left(r) + 512, normed + s * tile + row_left(r - 1) + 512, ENTRY_HALF);
            }
        }
    }
    if (!has_norm) return;
    for (uint32_t r = 0; r < rows; ++r) {
        if (position[r] == ENTRY_NONE) continue;
        const uint32_t at = room + r * ENTRY_ROW_BYTES;
        for (uint32_t s = 0; s < ENTRY_STREAMS; ++s) take_row(normed + s * tile, r, at + s * ENTRY_STREAM_ROW);
        bh_settle(at + ENTRY_ROW_BYTES - 4);
        bh_noc_async_write(at, kept_addr(&ring, slot[r], position[r]), ENTRY_ROW_BYTES);
    }
    bh_noc_write_barrier();
}

// ---- Compute helpers ----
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

// Sum of squares of `n` tiles of cb, reduced along the rows into column 0 of a new tile of ECB_SUM.
static void row_squares(uint32_t cb, uint32_t n) {
    bh_cb_wait_front(cb, n);
    bh_tile_regs_acquire();
    for (uint32_t i = 0; i < n; ++i) {
        load_tile(cb, i, i ? 1 : 0);
        bh_sfpu_mul_tile(i ? 1 : 0, i ? 1 : 0, i ? 1 : 0);
        if (i) bh_sfpu_add_tile(0, 1, 0);
    }
    pack_push(ECB_SQUARE);
    bh_cb_wait_front(ECB_SQUARE, 1);
    bh_reduce_init(ECB_SQUARE, ECB_ONES, BH_REDUCE_ROW);
    bh_tile_regs_acquire();
    bh_reduce_sum_tile(ECB_SQUARE, ECB_ONES, 0, 0, BH_REDUCE_ROW);
    pack_push(ECB_SUM);
    bh_reduce_uninit();
    bh_cb_pop_front(ECB_SQUARE, 1);
}

// 1 / sqrt(sum * mean + eps) of column 0, broadcast to all columns, into ECB_FACTOR.
static void inverse_rms(void) {
    bh_cb_wait_front(ECB_SUM, 1);
    bh_cb_wait_front(ECB_MEAN, 1);
    bh_cb_wait_front(ECB_EPS, 1);
    bh_tile_regs_acquire();
    load_tile(ECB_SUM, 0, 0);
    load_tile(ECB_MEAN, 0, 1);
    bh_sfpu_mul_tile(0, 1, 0);
    load_tile(ECB_EPS, 0, 1);
    bh_sfpu_add_tile(0, 1, 0);
    bh_sfpu_rsqrt_tile(0);
    bh_cb_pop_front(ECB_SUM, 1);
    pack_push(ECB_SUM);
    bh_cb_wait_front(ECB_SUM, 1);
    bh_matmul_init(ECB_SUM, ECB_ONES, 0, 1, 1, 1);
    bh_tile_regs_acquire();
    bh_matmul_block(ECB_SUM, ECB_ONES, 0, 0, 0, 1, 1, 1);
    pack_push(ECB_FACTOR);
    bh_cb_pop_front(ECB_SUM, 1);
}

// out_s = in_s * scale_s * factor for the four streams from tile `first` on.
static void scale_streams(uint32_t cb_in, uint32_t first, uint32_t cb_scale) {
    bh_cb_wait_front(ECB_FACTOR, 1);
    for (uint32_t s = 0; s < ENTRY_STREAMS; ++s) {
        bh_tile_regs_acquire();
        load_tile(cb_in, first + s, 0);
        load_tile(cb_scale, s, 1);
        bh_sfpu_mul_tile(0, 1, 0);
        load_tile(ECB_FACTOR, 0, 1);
        bh_sfpu_mul_tile(0, 1, 0);
        pack_push(ECB_NORMED);
    }
}

void nn_entry_compute_main(uint32_t risc) {
    bh_compute_init(risc);
    bh_compute_hw_startup(ECB_ONES, ECB_STATE, ECB_NORMED);
    bh_cb_wait_front(ECB_ONES, 1);
    bh_cb_wait_front(ECB_SCALE, ENTRY_STREAMS);
    row_squares(ECB_STATE, ENTRY_STREAMS);
    inverse_rms();
    scale_streams(ECB_STATE, 0, ECB_SCALE);
    bh_cb_pop_front(ECB_FACTOR, 1);
    bh_cb_pop_front(ECB_STATE, ENTRY_STREAMS);
    bh_cb_pop_front(ECB_SCALE, ENTRY_STREAMS);
}

// ---- Prefill chunk ----
// A row of tiles has `parts` places. n = rmsnorm(h + y * take) * scale over all places and streams of the row; the
// last two rows of the chunk are kept for the next one.
enum { C_H, C_Y, C_TAKE, C_SCALE, C_N, C_KEPT, C_TALL, C_PARTS, C_END_TABLE, C_CARD, C_MEAN, C_EPS };
enum { CCB_H = 0, CCB_Y = 1, CCB_TAKE = 2, CCB_SCALE = 3, CCB_NOTHING = 4, CCB_NEW = 17, CCB_NORMED = 16 };
enum { BLOCK = 8 };

static uint32_t chunk_page(uint32_t stream_tile_row, uint32_t parts, uint32_t place) {
    return stream_tile_row * parts + place;
}

void nn_entry_chunk_read_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t first = bh_get_arg_u32(0), last = bh_get_arg_u32(1), tall = bh_get_common_arg_u32(C_TALL),
                   parts = bh_get_common_arg_u32(C_PARTS), self = bh_me();
    const uint32_t size = bh_cb_page_bytes(CCB_H);
    const bh_dram_accessor_t h = bh_dram_init(bh_get_common_arg_u32(C_H), size),
                             y = bh_dram_init(bh_get_common_arg_u32(C_Y), bh_cb_page_bytes(CCB_Y)),
                             take = bh_dram_init(bh_get_common_arg_u32(C_TAKE), bh_cb_page_bytes(CCB_TAKE)),
                             scale = bh_dram_init(bh_get_common_arg_u32(C_SCALE), bh_cb_page_bytes(CCB_SCALE));
    norm_constants(bh_get_common_arg_u32(C_MEAN), bh_get_common_arg_u32(C_EPS));
    bh_cb_reserve_back(CCB_SCALE, ENTRY_STREAMS);
    for (uint32_t i = 0; i < ENTRY_STREAMS; ++i)
        bh_dram_read_page(&scale, i, bh_cb_write_ptr(CCB_SCALE) + i * scale.page_bytes);
    bh_noc_read_barrier();
    bh_cb_push_back(CCB_SCALE, ENTRY_STREAMS);

    for (uint32_t row = first; row < last; ++row)
        for (uint32_t b = 0; b < parts / BLOCK; ++b) {
            if (!b) {
                bh_cb_reserve_back(CCB_TAKE, 1);
                bh_dram_read_page(&take, row, bh_cb_write_ptr(CCB_TAKE));
            }
            bh_cb_reserve_back(CCB_H, BLOCK * ENTRY_STREAMS);
            bh_cb_reserve_back(CCB_Y, BLOCK);
            for (uint32_t i = 0; i < BLOCK; ++i) {
                const uint32_t c = (i + self) % BLOCK;  // Every core begins at another bank.
                for (uint32_t s = 0; s < ENTRY_STREAMS; ++s)
                    bh_dram_read_page(&h, chunk_page(s * tall + row, parts, b * BLOCK + c),
                                      bh_cb_write_ptr(CCB_H) + size * (ENTRY_STREAMS * c + s));
                bh_dram_read_page(&y, chunk_page(row, parts, b * BLOCK + c), bh_cb_write_ptr(CCB_Y) + y.page_bytes * c);
            }
            bh_noc_read_barrier();
            if (!b) bh_cb_push_back(CCB_TAKE, 1);
            bh_cb_push_back(CCB_H, BLOCK * ENTRY_STREAMS);
            bh_cb_push_back(CCB_Y, BLOCK);
        }
}

void nn_entry_chunk_compute_main(uint32_t risc) {
    bh_compute_init(risc);
    const uint32_t rows = bh_get_arg_u32(1) - bh_get_arg_u32(0), parts = bh_get_common_arg_u32(C_PARTS);
    bh_compute_hw_startup(ECB_ONES, CCB_H, CCB_NORMED);
    bh_cb_wait_front(ECB_ONES, 1);
    bh_cb_wait_front(CCB_SCALE, ENTRY_STREAMS);
    for (uint32_t t = 0; t < rows; ++t) {
        bh_cb_wait_front(CCB_TAKE, 1);
        for (uint32_t b = 0; b < parts / BLOCK; ++b) {
            bh_cb_wait_front(CCB_H, BLOCK * ENTRY_STREAMS);
            bh_cb_wait_front(CCB_Y, BLOCK);
            for (uint32_t i = 0; i < BLOCK * ENTRY_STREAMS; ++i) {
                bh_tile_regs_acquire();
                load_tile(CCB_Y, i / ENTRY_STREAMS, 0);
                load_tile(CCB_TAKE, 0, 1);
                bh_sfpu_mul_tile(0, 1, 0);
                load_tile(CCB_H, i, 1);
                bh_sfpu_add_tile(0, 1, 0);
                pack_push(CCB_NEW);
            }
            bh_cb_pop_front(CCB_H, BLOCK * ENTRY_STREAMS);
            bh_cb_pop_front(CCB_Y, BLOCK);
        }
        row_squares(CCB_NEW, parts * ENTRY_STREAMS);
        inverse_rms();
        for (uint32_t c = 0; c < parts; ++c) scale_streams(CCB_NEW, c * ENTRY_STREAMS, CCB_SCALE);
        bh_cb_pop_front(ECB_FACTOR, 1);
        bh_cb_pop_front(CCB_NEW, parts * ENTRY_STREAMS);
        bh_cb_pop_front(CCB_TAKE, 1);
    }
}

void nn_entry_chunk_save_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t first = bh_get_arg_u32(0), last = bh_get_arg_u32(1), tall = bh_get_common_arg_u32(C_TALL),
                   parts = bh_get_common_arg_u32(C_PARTS), self = bh_me();
    const uint32_t size = bh_cb_page_bytes(CCB_NORMED), nothing = bh_cb_write_ptr(CCB_NOTHING);
    const bh_dram_accessor_t n = bh_dram_init(bh_get_common_arg_u32(C_N), size),
                             kept = bh_dram_init(bh_get_common_arg_u32(C_KEPT), size);
    const uint32_t end = (*bh_l1(bh_get_common_arg_u32(C_END_TABLE)) - 1) / 32,
                   card = *bh_l1(bh_get_common_arg_u32(C_CARD));
    clear_words(nothing, size);
    bh_settle(nothing + size - 4);
    for (uint32_t t = first; t < last; ++t)
        for (uint32_t b = 0; b < parts / BLOCK; ++b) {
            bh_cb_wait_front(CCB_NORMED, BLOCK * ENTRY_STREAMS);
            const uint32_t from = bh_cb_read_ptr(CCB_NORMED);
            for (uint32_t i = 0; i < BLOCK; ++i) {
                const uint32_t c = (i + self) % BLOCK;
                for (uint32_t s = 0; s < ENTRY_STREAMS; ++s)
                    bh_dram_write_page(&n, chunk_page(s * tall + t, parts, b * BLOCK + c),
                                       from + size * (ENTRY_STREAMS * c + s));
            }
            for (uint32_t w = 0; w < 2; ++w) {
                const bool there = end + w > 0;  // A chunk of one row of tiles has none before it.
                const uint32_t row = there ? end + w - 1 : 0;
                if (t != row % tall) continue;
                for (uint32_t i = 0; i < BLOCK * ENTRY_STREAMS; ++i)
                    bh_dram_write_page(&kept, (i % ENTRY_STREAMS * 2 + w) * parts + b * BLOCK + i / ENTRY_STREAMS,
                                       there && row / tall == card ? from + size * i : nothing);
            }
            bh_noc_writes_flushed();
            bh_cb_pop_front(CCB_NORMED, BLOCK * ENTRY_STREAMS);
        }
    bh_noc_write_barrier();
}
