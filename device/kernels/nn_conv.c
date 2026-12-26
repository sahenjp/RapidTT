// Depthwise 2-tap convolution over rows of a line.
// Ports nn_conv.hpp, nn_conv_io.cpp, and nn_conv_compute.cpp to freestanding C11.
#include "bh_compute.h"
#include "bh_ring.h"

#ifndef NN_ROWS
#define NN_ROWS 32
#endif
#ifndef NN_EACH
#define NN_EACH 1
#endif
#ifndef NN_WIDE
#define NN_WIDE BH_WIDE
#endif
#ifndef NN_AT
#define NN_AT 0
#endif
#ifndef NN_GROUPS
#define NN_GROUPS 16
#endif
#ifndef NN_EACH_IN
#define NN_EACH_IN 1
#endif
#ifndef NN_MOST
#define NN_MOST 32
#endif

_Static_assert(NN_ROWS == 8 || NN_ROWS == 32, "NN_ROWS must be 8 or 32");
_Static_assert(NN_EACH >= 1 && NN_EACH <= 2, "NN_EACH must be 1 or 2");

enum {
    CONV_TILE_BYTES = NN_ROWS * 64,
    CONV_ROW_BYTES = 32,
    CONV_HALF_ROWS = NN_ROWS < 16 ? NN_ROWS : 16,
    CONV_ROW_GROUPS = NN_ROWS / 4
};
enum {
    CONV_CB_X = 0,
    CONV_CB_BEFORE = 1,
    CONV_CB_CHANGE = 2,
    CONV_CB_BASE = 3,
    CONV_CB_OUT = 16
};

#define CONV_OPC_SFPTRANSP 0x8Cu
#define CONV_OPC_SFPSHFT2  0x94u
#define CONV_OPC_SFPAND    0x7Eu
#define CONV_L_LANE        15u

// Row index (in 16-datum rows) of (row, right half) inside a tile.
BH_INLINE uint32_t conv_line_place(uint32_t row, uint32_t right) {
    return NN_ROWS == 32 ? ((row / 16) * 2 + right) * 16 + (row % 16) : 8 * right + row;
}

// Dst row holding vector (g, k) of `tile`. k: left/right half (bit 1), even/odd columns (bit 0).
BH_INLINE uint32_t conv_vec_row(uint32_t tile, uint32_t g, uint32_t k) {
    const uint32_t vec = NN_ROWS == 32 ? 16 * (g / 4) + 8 * (k / 2) + 2 * (g % 4) + (k % 2)
                                       : 4 * (k / 2) + 2 * g + (k % 2);
    return 64 * tile + 2 * vec;
}

BH_INLINE void conv_sfp_load(uint32_t l, uint32_t row) {
    bh_tt(BH_TT(BH_OPC_SFPLOAD, l << 20 | BH_SFP_ADDR_MOD_KEEP << 13 | row));
}

BH_INLINE void conv_sfp_store(uint32_t l, uint32_t row) {
    if (!BH_DST_ACCUM) bh_tt(BH_TT(BH_OPC_SFPSTOCHRND, BH_L_ZERO << 12 | l << 8 | l << 4 | 1));
    bh_tt(BH_TT(BH_OPC_SFPSTORE, l << 20 | BH_SFP_ADDR_MOD_KEEP << 13 | row));
}

BH_INLINE void conv_sfp_turn(uint32_t src, uint32_t dst) {
    bh_sfp(CONV_OPC_SFPSHFT2, 0, src, dst, 3);
    bh_sfp(BH_OPC_SFPNOP, 0, 0, 0, 0);
}

// Broadcasts lane `which` of each row in registers `x` and `y` to all lanes.
BH_INLINE void conv_sfp_only(uint32_t x, uint32_t y, uint32_t which, uint32_t tmp_a, uint32_t tmp_b) {
    bh_sfp_set(tmp_b, 14);
    bh_sfp_mov(CONV_L_LANE, tmp_a);
    bh_sfp(CONV_OPC_SFPAND, 0, tmp_b, tmp_a, 0);
    bh_sfp_set(tmp_b, 2 * which);
    bh_sfp(BH_OPC_SFPNOP, 0, 0, 0, 0);
    bh_sfp(BH_OPC_SFPIADD, 0, tmp_b, tmp_a, 6);
    bh_sfp(BH_OPC_SFPNOP, 0, 0, 0, 0);
    bh_sfp_if(tmp_a, BH_SFP_IF_NONZERO);
    bh_sfp_mov(BH_L_ZERO, x);
    bh_sfp_mov(BH_L_ZERO, y);
    bh_sfp_endif();
    for (uint32_t by = 4; by; by >>= 1) {
        bh_sfp_mov(x, tmp_a);
        bh_sfp_mov(y, tmp_b);
        for (uint32_t i = 0; i < by; ++i) {
            conv_sfp_turn(tmp_a, tmp_a);
            conv_sfp_turn(tmp_b, tmp_b);
        }
        bh_sfp_mad(tmp_a, BH_L_ONE, x, x, 0);
        bh_sfp_mad(tmp_b, BH_L_ONE, y, y, 0);
    }
}

// Transposes 2 * NN_EACH packed base-kernel rows starting at `tile` into rows 0..3 / 4..7.
BH_NOINLINE void conv_spread(uint32_t tile) {
    if (!bh_is_math()) return;
    bh_math_dst(0);
    bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));
    for (uint32_t g = NN_EACH; g--;) {
        conv_sfp_load(0, conv_vec_row(tile, g, 0));
        conv_sfp_load(4, conv_vec_row(tile, g, 1));
        for (uint32_t r = 1; r < 4; ++r) {
            bh_sfp_mov(0, r);
            bh_sfp_mov(4, 4 + r);
        }
        bh_tt(BH_TT(CONV_OPC_SFPTRANSP, 0));
        for (uint32_t row = 0; row < 4; ++row) {
            const uint32_t idx = 4 * g + row;
            const uint32_t dst_tile = tile + (idx % (2 * NN_EACH)) / 2;
            const uint32_t dst_g = idx / (2 * NN_EACH);
            const uint32_t dst_k = (row & 1) * 2;
            conv_sfp_store(row, conv_vec_row(dst_tile, dst_g, dst_k));
            conv_sfp_store(4 + row, conv_vec_row(dst_tile, dst_g, dst_k + 1));
        }
    }
}

// DST: 0.. x, 2.. before, 4..5 changes, 6.. base kernels. Writes result into 0...
BH_NOINLINE void conv_sfpu(uint32_t column) {
    if (!bh_is_math()) return;
    bh_math_dst(0);
    bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));
    for (uint32_t g = 0; g < CONV_ROW_GROUPS; ++g) {
        for (uint32_t half = 0; half < 2 * NN_EACH; ++half) {
            const uint32_t e = half / 2, right = half % 2;
            // L0: own change, L1: previous-row change; L6/L7 are temporaries.
            conv_sfp_load(0, conv_vec_row(4, g, right));
            conv_sfp_load(1, conv_vec_row(5, g, right));
            conv_sfp_only(0, 1, column / 2 + e, 6, 7);
            for (uint32_t odd = 0; odd < 2; ++odd) {
                const uint32_t k = 2 * right + odd;
                conv_sfp_load(2, conv_vec_row(6 + e, 0, k));
                conv_sfp_load(3, conv_vec_row(6 + e, 1, k));
                conv_sfp_load(4, conv_vec_row(e, g, k));
                conv_sfp_load(5, conv_vec_row(2 + e, g, k));
                bh_sfp_mad(2, BH_L_ONE, 0, 2, 0);
                bh_sfp_mad(3, BH_L_ONE, 1, 3, 0);
                bh_sfp_mad(2, 4, BH_L_ZERO, 2, 0);
                bh_sfp_mad(3, 5, 2, 3, 0);
                conv_sfp_store(3, conv_vec_row(e, g, k));
            }
        }
    }
}

static void conv_copy_from(uint32_t cb, uint32_t n, uint32_t dst) {
    bh_cb_wait_front(cb, n);
    bh_copy_init(cb);
    for (uint32_t t = 0; t < n; ++t) bh_copy_tile(cb, t, dst + t);
}

void nn_conv_io_main(uint32_t risc) {
    bh_mover_init(risc);
    bh_mark(0);
    BH_L1_PTR table = bh_l1(bh_get_common_arg_u32(0));
    const uint32_t x = bh_get_common_arg_u32(1);
    const uint32_t changes = bh_get_common_arg_u32(2);
    const uint32_t before = bh_cb_write_ptr(CONV_CB_BEFORE);
    const uint32_t change = bh_cb_write_ptr(CONV_CB_CHANGE);
    const uint32_t me = bh_me();
    bh_invalidate_l1();

    for (uint32_t tap = 0; tap < 2; ++tap) {
        const uint32_t column = NN_AT + tap * NN_GROUPS + me * NN_EACH * 2;
        const uint32_t tile = column / 32;
        const uint32_t from = changes + (tile % NN_EACH_IN) * CONV_TILE_BYTES;
        for (uint32_t r = 0; r < NN_ROWS; r += CONV_HALF_ROWS) {
            bh_noc_async_read(bh_core_addr(tile / NN_EACH_IN,
                                           from + CONV_ROW_BYTES * conv_line_place(r, (column % 32) / 16)),
                              change + tap * CONV_TILE_BYTES + CONV_ROW_BYTES * conv_line_place(r, 0),
                              CONV_HALF_ROWS * CONV_ROW_BYTES);
        }
    }

    for (uint32_t e = 0; e < NN_EACH; ++e) {
        const uint64_t from = bh_core_addr(me, x + e * CONV_TILE_BYTES);
        for (uint32_t right = 0; right < 2; ++right) {
            for (uint32_t r = 0; r < NN_ROWS; r += CONV_HALF_ROWS) {
                const uint32_t to = before + e * CONV_TILE_BYTES + CONV_ROW_BYTES * conv_line_place(r, right);
                if (r) bh_noc_async_read(from + CONV_ROW_BYTES * conv_line_place(r - 1, right), to, CONV_ROW_BYTES);
                bh_noc_async_read(from + CONV_ROW_BYTES * conv_line_place(r, right), to + CONV_ROW_BYTES,
                                  (CONV_HALF_ROWS - 1) * CONV_ROW_BYTES);
            }
        }
    }

    bh_cb_push_back(CONV_CB_X, NN_EACH);
    bh_mark(1);
    bh_noc_read_barrier();
    bh_mark(2);
    bh_cb_push_back(CONV_CB_CHANGE, 2);

    // Zero rows that start a new run and have no predecessor.
    const uint32_t first = 4 + 3 * NN_MOST;
    uint32_t last = 0;
    bool wrote = false;
    for (uint32_t r = 0; r < table[0]; ++r) {
        if (table[first + r] != r) continue;
        for (uint32_t e = 0; e < NN_EACH; ++e) {
            for (uint32_t right = 0; right < 2; ++right) {
                const uint32_t addr = before + e * CONV_TILE_BYTES + CONV_ROW_BYTES * conv_line_place(r, right);
                BH_L1_PTR a = bh_l1(addr);
                for (uint32_t w = 0; w < CONV_ROW_BYTES / 4; ++w) a[w] = 0;
                last = addr + CONV_ROW_BYTES - 4;
                wrote = true;
            }
        }
    }
    if (wrote) bh_settle(last);
    bh_cb_push_back(CONV_CB_BEFORE, NN_EACH);
    bh_mark(3);
}

void nn_conv_compute_main(uint32_t risc) {
    bh_compute_init(risc);
    bh_compute_hw_startup(CONV_CB_X, CONV_CB_X, CONV_CB_OUT);
    bh_tile_regs_acquire();
    conv_copy_from(CONV_CB_X, NN_EACH, 0);
    conv_copy_from(CONV_CB_BEFORE, NN_EACH, 2);
    conv_copy_from(CONV_CB_CHANGE, 2, 4);
    if (bh_is_unpack()) bh_cbs[CONV_CB_BASE].read = bh_get_common_arg_u32(0);
    bh_copy_tile(CONV_CB_BASE, 0, 6);
    bh_mark(1);
    conv_spread(6);
    conv_sfpu((bh_me() * NN_EACH * 2) % 16);
    bh_tile_regs_commit();
    bh_cb_reserve_back(CONV_CB_OUT, NN_EACH);
    bh_tile_regs_wait();
    for (uint32_t e = 0; e < NN_EACH; ++e) bh_pack_tile(e, CONV_CB_OUT);
    bh_tile_regs_release();
    bh_cb_push_back(CONV_CB_OUT, NN_EACH);
    bh_mark(2);
}
