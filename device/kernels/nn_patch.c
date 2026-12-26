// Vision tower: patch embedding, windowed attention over patches, and the merger MLP.
// Condensed port of nn_patch*, nn_vision*. All math runs on the FPU; weights and Q scaling come ready from the host.
#include "bh_compute.h"
#include "bh_ring.h"

enum { TILE_ELEMS = 1024 };

BH_INLINE uint32_t tile_word(uint32_t r, uint32_t c) { return ((r / 16 * 2 + c / 16) * 256) + r % 16 * 16 + c % 16; }

static void push_filled(uint32_t cb, uint32_t bits) {
    bh_cb_reserve_back(cb, 1);
    const uint32_t at = bh_cb_write_ptr(cb);
    for (uint32_t i = 0; i < TILE_ELEMS; ++i) bh_l1(at)[i] = bits;
    bh_settle(at + 4 * (TILE_ELEMS - 1));
    bh_cb_push_back(cb, 1);
}

// Reads `n` consecutive tiles from an interleaved buffer into a circular buffer.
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

// ---- Compute helpers ----
static void load_tile(uint32_t cb, uint32_t tile, uint32_t dst) {
    bh_copy_init(cb);
    bh_copy_tile(cb, tile, dst);
}
// Packs Dst tiles 0..n-1 to n new pages of cb and releases Dst.
static void pack_push(uint32_t cb, uint32_t n) {
    bh_tile_regs_commit();
    bh_tile_regs_wait();
    bh_reconfig_pack(cb);
    bh_cb_reserve_back(cb, n);
    for (uint32_t i = 0; i < n; ++i) bh_pack_tile(i, cb);
    bh_tile_regs_release();
    bh_cb_push_back(cb, n);
}
// out (1 x ct tiles) = a (1 x kt) * b (kt x ct), for tiles of a and b that are at the front.
static void matmul(uint32_t a, uint32_t b, uint32_t ct, uint32_t kt, uint32_t transpose) {
    bh_matmul_init(a, b, transpose, ct, 1, kt);
    bh_tile_regs_acquire();
    for (uint32_t k = 0; k < kt; ++k) bh_matmul_block(a, b, k, k * ct, 0, ct, 1, kt);
}

// ---- Patch embedding ----
enum { PE_PIXELS, PE_WEIGHTS, PE_POSITIONS, PE_OUT, PE_PATCH_TILES, PE_INPUTS, PE_WIDTH_TILES };
enum { PCB_X = 0, PCB_W = 1, PCB_POS = 2, PCB_OUT = 16 };

// Each core embeds the patch tiles bh_me() + i * cores.
static uint32_t patch_cores(void) { return bh_get_arg_u32(0); }

void nn_patch_io_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t tiles = bh_get_common_arg_u32(PE_PATCH_TILES), inputs = bh_get_common_arg_u32(PE_INPUTS),
                   width = bh_get_common_arg_u32(PE_WIDTH_TILES), cores = patch_cores();
    if (risc == BH_RISC_BRISC) {
        read_tiles(PCB_W, bh_get_common_arg_u32(PE_WEIGHTS), 0, inputs * width);
        for (uint32_t t = bh_me(); t < tiles; t += cores) {
            read_tiles(PCB_X, bh_get_common_arg_u32(PE_PIXELS), t * inputs, inputs);
            read_tiles(PCB_POS, bh_get_common_arg_u32(PE_POSITIONS), t * width, width);
        }
    } else {
        for (uint32_t t = bh_me(); t < tiles; t += cores)
            write_tiles(PCB_OUT, bh_get_common_arg_u32(PE_OUT), t * width, width);
    }
}

// out = pixels * weights + position, 7 output tiles per pass: the eighth Dst tile takes the position.
void nn_patch_embed_compute_main(uint32_t risc) {
    bh_compute_init(risc);
    const uint32_t tiles = bh_get_common_arg_u32(PE_PATCH_TILES), inputs = bh_get_common_arg_u32(PE_INPUTS),
                   width = bh_get_common_arg_u32(PE_WIDTH_TILES), cores = patch_cores();
    bh_compute_hw_startup(PCB_W, PCB_X, PCB_OUT);
    bh_cb_wait_front(PCB_W, inputs * width);
    for (uint32_t t = bh_me(); t < tiles; t += cores) {
        bh_cb_wait_front(PCB_X, inputs);
        bh_cb_wait_front(PCB_POS, width);
        for (uint32_t c = 0; c < width; c += 7) {
            const uint32_t n = width - c < 7 ? width - c : 7;
            bh_matmul_init(PCB_X, PCB_W, 0, n, 1, inputs);
            bh_tile_regs_acquire();
            // Weights are kt x width tiles: a block takes n of a row of them.
            for (uint32_t k = 0; k < inputs; ++k) bh_matmul_block(PCB_X, PCB_W, k, k * width + c, 0, n, 1, inputs);
            for (uint32_t i = 0; i < n; ++i) {
                load_tile(PCB_POS, c + i, n);
                bh_sfpu_add_tile(i, n, i);
            }
            pack_push(PCB_OUT, n);
        }
        bh_cb_pop_front(PCB_X, inputs);
        bh_cb_pop_front(PCB_POS, width);
    }
    bh_cb_pop_front(PCB_W, inputs * width);
}

// ---- Windowed attention ----
// A window has at most 32 patches, one tile row. Q, K and V of head h and window w: kt tiles each, 32 patches by
// the head dimension. Q is scaled by 1/sqrt(dim) already.
enum { A_Q, A_K, A_V, A_OUT, A_WINDOWS, A_HEADS, A_KT, A_COUNTS, A_CORES };
enum { ACB_Q = 0, ACB_K = 1, ACB_V = 2, ACB_MASK = 3, ACB_ONES = 4, ACB_NEG = 5, ACB_S = 8,
       ACB_P = 9, ACB_PV = 10, ACB_TOP = 11, ACB_SUM = 12, ACB_SHIFT = 13, ACB_OUT = 16 };

void nn_patch_attend_rows_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t windows = bh_get_common_arg_u32(A_WINDOWS), heads = bh_get_common_arg_u32(A_HEADS),
                   kt = bh_get_common_arg_u32(A_KT), cores = bh_get_common_arg_u32(A_CORES);
    if (risc != BH_RISC_BRISC) {
        for (uint32_t i = bh_me(); i < windows * heads; i += cores)
            write_tiles(ACB_OUT, bh_get_common_arg_u32(A_OUT), i * kt, kt);
        return;
    }
    push_filled(ACB_ONES, bh_f32_to_u32(1.0f));
    push_filled(ACB_NEG, bh_f32_to_u32(-1.0f));
    const bh_dram_accessor_t counts = bh_dram_init(bh_get_common_arg_u32(A_COUNTS), 64);
    for (uint32_t i = bh_me(); i < windows * heads; i += cores) {
        const uint32_t w = i / heads;
        bh_cb_reserve_back(ACB_MASK, 1);
        const uint32_t mask = bh_cb_write_ptr(ACB_MASK);
        bh_noc_async_read(bh_dram_noc_addr(&counts, w / 16, 0), mask, 64);
        bh_noc_read_barrier();
        const uint32_t patches = bh_l1(mask)[w % 16];
        // Padding keys get -1e30, which the softmax turns into 0.
        for (uint32_t r = 0; r < 32; ++r)
            for (uint32_t c = 0; c < 32; ++c) bh_l1(mask)[tile_word(r, c)] = c < patches ? 0 : bh_f32_to_u32(-1.0e30f);
        bh_settle(mask + 4 * (TILE_ELEMS - 1));
        bh_cb_push_back(ACB_MASK, 1);
        read_tiles(ACB_Q, bh_get_common_arg_u32(A_Q), i * kt, kt);
        read_tiles(ACB_K, bh_get_common_arg_u32(A_K), i * kt, kt);
        read_tiles(ACB_V, bh_get_common_arg_u32(A_V), i * kt, kt);
    }
}

// out = softmax(Q K^T + mask) V
static void attend(uint32_t kt) {
    bh_cb_wait_front(ACB_Q, kt);
    bh_cb_wait_front(ACB_K, kt);
    bh_cb_wait_front(ACB_MASK, 1);
    bh_matmul_init(ACB_Q, ACB_K, 1, 1, 1, kt);
    bh_tile_regs_acquire();
    for (uint32_t k = 0; k < kt; ++k) bh_matmul_block(ACB_Q, ACB_K, k, k, 0, 1, 1, kt);
    load_tile(ACB_MASK, 0, 1);
    bh_sfpu_add_tile(0, 1, 0);
    pack_push(ACB_S, 1);
    bh_cb_pop_front(ACB_MASK, 1);

    // Shift by the row maximum before exp().
    bh_cb_wait_front(ACB_S, 1);
    bh_reduce_init(ACB_S, ACB_ONES, BH_REDUCE_ROW);
    bh_tile_regs_acquire();
    bh_reduce_max_tile(ACB_S, ACB_ONES, 0, 0, BH_REDUCE_ROW);
    pack_push(ACB_TOP, 1);
    bh_reduce_uninit();
    bh_cb_wait_front(ACB_TOP, 1);
    matmul(ACB_TOP, ACB_NEG, 1, 1, 0);
    pack_push(ACB_SHIFT, 1);
    bh_cb_pop_front(ACB_TOP, 1);
    bh_cb_wait_front(ACB_SHIFT, 1);
    bh_tile_regs_acquire();
    load_tile(ACB_S, 0, 0);
    load_tile(ACB_SHIFT, 0, 1);
    bh_sfpu_add_tile(0, 1, 0);
    bh_sfpu_exp_tile(0);
    pack_push(ACB_P, 1);
    bh_cb_pop_front(ACB_SHIFT, 1);
    bh_cb_pop_front(ACB_S, 1);

    // O = P V, then divided by the row sums of P.
    bh_cb_wait_front(ACB_P, 1);
    bh_cb_wait_front(ACB_V, kt);
    matmul(ACB_P, ACB_V, kt, 1, 0);
    pack_push(ACB_PV, kt);
    matmul(ACB_P, ACB_ONES, 1, 1, 0);
    pack_push(ACB_SUM, 1);
    bh_cb_pop_front(ACB_P, 1);
    bh_cb_wait_front(ACB_SUM, 1);
    bh_cb_wait_front(ACB_PV, kt);
    for (uint32_t c = 0; c < kt; ++c) {
        bh_tile_regs_acquire();
        load_tile(ACB_SUM, 0, 1);
        bh_sfpu_recip_tile(1);
        load_tile(ACB_PV, c, 0);
        bh_sfpu_mul_tile(0, 1, 0);
        pack_push(ACB_OUT, 1);
    }
    bh_cb_pop_front(ACB_SUM, 1);
    bh_cb_pop_front(ACB_PV, kt);
    bh_cb_pop_front(ACB_V, kt);
    bh_cb_pop_front(ACB_Q, kt);
    bh_cb_pop_front(ACB_K, kt);
}

void nn_patch_attend_compute_main(uint32_t risc) {
    bh_compute_init(risc);
    const uint32_t windows = bh_get_common_arg_u32(A_WINDOWS), heads = bh_get_common_arg_u32(A_HEADS),
                   kt = bh_get_common_arg_u32(A_KT), cores = bh_get_common_arg_u32(A_CORES);
    bh_compute_hw_startup(ACB_K, ACB_Q, ACB_OUT);
    bh_cb_wait_front(ACB_ONES, 1);
    bh_cb_wait_front(ACB_NEG, 1);
    for (uint32_t i = bh_me(); i < windows * heads; i += cores) attend(kt);
}

// ---- Merger ----
// y = gelu(x W1) W2, with gelu(h) taken as h sigmoid(1.702 h).
enum { V_X, V_W1, V_W2, V_OUT, V_TILES, V_IN, V_HIDDEN, V_OUTPUTS, V_CORES };
enum { VCB_X = 0, VCB_W1 = 1, VCB_W2 = 2, VCB_H = 3, VCB_GELU = 4, VCB_ONES = 5, VCB_SLOPE = 6, VCB_OUT = 16 };

void nn_vision_io_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t tiles = bh_get_common_arg_u32(V_TILES), in = bh_get_common_arg_u32(V_IN),
                   hidden = bh_get_common_arg_u32(V_HIDDEN), outputs = bh_get_common_arg_u32(V_OUTPUTS),
                   cores = bh_get_common_arg_u32(V_CORES);
    if (risc != BH_RISC_BRISC) {
        for (uint32_t t = bh_me(); t < tiles; t += cores)
            write_tiles(VCB_OUT, bh_get_common_arg_u32(V_OUT), t * outputs, outputs);
        return;
    }
    push_filled(VCB_ONES, bh_f32_to_u32(1.0f));
    push_filled(VCB_SLOPE, bh_f32_to_u32(-1.702f));
    read_tiles(VCB_W1, bh_get_common_arg_u32(V_W1), 0, in * hidden);
    read_tiles(VCB_W2, bh_get_common_arg_u32(V_W2), 0, hidden * outputs);
    for (uint32_t t = bh_me(); t < tiles; t += cores) read_tiles(VCB_X, bh_get_common_arg_u32(V_X), t * in, in);
}

void nn_vision_compute_main(uint32_t risc) {
    bh_compute_init(risc);
    const uint32_t tiles = bh_get_common_arg_u32(V_TILES), in = bh_get_common_arg_u32(V_IN),
                   hidden = bh_get_common_arg_u32(V_HIDDEN), outputs = bh_get_common_arg_u32(V_OUTPUTS),
                   cores = bh_get_common_arg_u32(V_CORES);
    bh_compute_hw_startup(VCB_W1, VCB_X, VCB_OUT);
    bh_cb_wait_front(VCB_W1, in * hidden);
    bh_cb_wait_front(VCB_W2, hidden * outputs);
    bh_cb_wait_front(VCB_ONES, 1);
    bh_cb_wait_front(VCB_SLOPE, 1);
    for (uint32_t t = bh_me(); t < tiles; t += cores) {
        bh_cb_wait_front(VCB_X, in);
        for (uint32_t c = 0; c < hidden; ++c) {
            bh_matmul_init(VCB_X, VCB_W1, 0, 1, 1, in);
            bh_tile_regs_acquire();
            for (uint32_t k = 0; k < in; ++k) bh_matmul_block(VCB_X, VCB_W1, k, k * hidden + c, 0, 1, 1, in);
            pack_push(VCB_H, 1);
            bh_cb_wait_front(VCB_H, 1);
            bh_tile_regs_acquire();
            load_tile(VCB_H, 0, 1);
            load_tile(VCB_SLOPE, 0, 2);
            bh_sfpu_mul_tile(1, 2, 0);
            bh_sfpu_exp_tile(0);
            load_tile(VCB_ONES, 0, 2);
            bh_sfpu_add_tile(0, 2, 0);
            bh_sfpu_recip_tile(0);  // sigmoid(1.702 h)
            bh_sfpu_mul_tile(0, 1, 0);
            pack_push(VCB_GELU, 1);
            bh_cb_pop_front(VCB_H, 1);
        }
        bh_cb_wait_front(VCB_GELU, hidden);
        for (uint32_t c = 0; c < outputs; ++c) {
            bh_matmul_init(VCB_GELU, VCB_W2, 0, 1, 1, hidden);
            bh_tile_regs_acquire();
            for (uint32_t k = 0; k < hidden; ++k) bh_matmul_block(VCB_GELU, VCB_W2, k, k * outputs + c, 0, 1, 1, hidden);
            pack_push(VCB_OUT, 1);
        }
        bh_cb_pop_front(VCB_GELU, hidden);
        bh_cb_pop_front(VCB_X, in);
    }
}
