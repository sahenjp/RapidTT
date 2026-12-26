// Attention kernels: decode-step slab attention, chunked long-run attention, KV cache keep,
// draft context key preparation, and RoPE angle generation.
// Ports nn_attn*, nn_attn_long*, nn_attn_keep*, nn_context*, and nn_angles*.
#include "bh_cb.h"
#include "bh_compute.h"
#include "bh_dram.h"
#include "bh_noc.h"
#include "bh_regs.h"
#include "bh_ring.h"

// ---- Compile-time options ----
#ifndef NN_BLOCK
#define NN_BLOCK 0
#endif
#ifndef NN_GATED
#define NN_GATED 0
#endif
#ifndef NN_HEADS
#define NN_HEADS 16
#endif
#ifndef NN_KV
#define NN_KV 2
#endif
#ifndef NN_MOST
#define NN_MOST 32
#endif
#ifndef NN_WIDE
#define NN_WIDE BH_GRID_X
#endif
#ifndef NN_DOWN
#define NN_DOWN BH_GRID_Y
#endif
#ifndef NN_NUMBERS
#define NN_NUMBERS 4
#endif
#ifndef NN_TILE
#define NN_TILE 32
#endif
#ifndef NN_EACH_IN
#define NN_EACH_IN 4
#endif
#ifndef NN_EACH_OUT
#define NN_EACH_OUT 4
#endif
#ifndef NN_AT_Q
#define NN_AT_Q 0
#endif
#ifndef NN_AT_GATE
#define NN_AT_GATE 0
#endif
#ifndef NN_AT_K
#define NN_AT_K 0
#endif
#ifndef NN_AT_V
#define NN_AT_V 0
#endif
#ifndef NN_COLUMNS
#define NN_COLUMNS 32
#endif
#ifndef NN_TALL
#define NN_TALL 1
#endif
#ifndef NN_WINDOW
#define NN_WINDOW 512
#endif
#ifndef NN_TURNED
#define NN_TURNED 0
#endif
#ifndef NN_BYTES_X
#define NN_BYTES_X 2048
#endif
#ifndef NN_LOOSE_KEYS
#define NN_LOOSE_KEYS 0
#endif
#ifndef NN_LOOSE_VALUES
#define NN_LOOSE_VALUES 0
#endif
#ifndef NN_AMONG
#define NN_AMONG 110
#endif
#ifndef NN_REACH
#define NN_REACH 0
#endif
#ifndef NN_HEIGHT
#define NN_HEIGHT 128
#endif
#ifndef NN_ROWS
#define NN_ROWS 32
#endif
#ifndef NN_EACH
#define NN_EACH 1
#endif
#ifndef NN_L1_BANKS
#define NN_L1_BANKS (BH_GRID_X * BH_GRID_Y)
#endif

_Static_assert(NN_HEADS % NN_KV == 0 && (NN_HEADS / NN_KV) % 4 == 0 && (NN_HEADS / NN_KV) <= 32,
               "invalid head share");
_Static_assert(NN_KV > 0 && NN_KV <= NN_DOWN && NN_WINDOW % 32 == 0, "invalid KV or window");
_Static_assert(NN_ROWS == 8 || NN_ROWS == 32, "NN_ROWS must be 8 or 32");

// ---- Shared SFPU opcodes & helpers ----
#define ATTN_OPC_SFPAND    0x7Eu
#define ATTN_OPC_SFPADD    0x85u
#define ATTN_OPC_SFPMUL    0x86u
#define ATTN_OPC_SFPSHFT2  0x94u
#define ATTN_LREG_LANE     15u
#define ATTN_SFP_IF_LT0    BH_SFP_IF_NEGATIVE
#define ATTN_SFP_IF_GE0    4u
#define ATTN_SFP_IF_EQ0    BH_SFP_IF_ZERO

BH_INLINE uint32_t attn_up(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }
BH_INLINE uint32_t attn_min(uint32_t a, uint32_t b) { return a < b ? a : b; }
BH_INLINE uint32_t attn_grid_me(void) { return NN_WIDE * bh_logical_y() + bh_logical_x(); }

BH_INLINE void attn_clear_l1(uint32_t addr, uint32_t bytes) {
    for (uint32_t i = 0; i < bytes; i += 4u) *bh_l1(addr + i) = 0u;
    bh_settle(addr + bytes - 4u);
}

BH_INLINE uint64_t attn_l1_page(uint32_t buffer, uint32_t size, uint32_t i, uint32_t offset) {
    return bh_core_addr(i % NN_L1_BANKS, buffer + (i / NN_L1_BANKS) * size + offset);
}

BH_INLINE uint64_t attn_dram_page(uint32_t buffer, uint32_t size, uint32_t page, uint32_t offset) {
    const bh_dram_accessor_t a = bh_dram_init(buffer, size);
    return bh_dram_noc_addr(&a, page, offset);
}

// Wait until L1 counter reaches `value` (handles 32-bit wrap).
BH_INLINE void attn_until(uint32_t sem_addr, uint32_t value) {
    bh_noc_semaphore_wait_min(bh_l1(sem_addr), value);
}

BH_INLINE bool attn_read_came(uint32_t id) {
    return !bh_reg_read(BH_NOC_REG(bh_noc_index(), BH_NOC_BUF_RD, BH_NOC_CMD_CTRL)) && bh_noc_trid_done(id);
}

// ---- Past runs & KV cache layout (nn_past.hpp) ----
enum { PAST_PAGE_ROWS = 128, PAST_BFP8_BYTES = 1088 };

typedef struct {
    uint32_t first, rows, start, slot;
} past_run_t;

BH_INLINE uint32_t past_places(uint32_t rows) {
    uint32_t log = rows > 1u ? 2u : 0u;
    while ((1u << log) < rows) ++log;
    return log;
}

BH_INLINE past_run_t past_table_from(BH_L1_PTR w, uint32_t most, uint32_t row) {
    const uint32_t total = w[0];
    BH_L1_PTR position = w + 4u + most;
    BH_L1_PTR slot = w + 4u + 2u * most;
    BH_L1_PTR first = w + 4u + 3u * most;
    uint32_t end = row + 1u;
    while (end < total && first[end] == row) ++end;
    return (past_run_t){row, end - row, position[row], slot[row]};
}

BH_INLINE past_run_t past_table_next(BH_L1_PTR w, uint32_t most, past_run_t r) {
    return past_table_from(w, most, r.first + r.rows < w[0] ? r.first + r.rows : 0u);
}

BH_INLINE past_run_t past_table_run(BH_L1_PTR w, uint32_t most, uint32_t i) {
    past_run_t r = past_table_from(w, most, 0u);
    while (i--) r = past_table_next(w, most, r);
    return r;
}

BH_INLINE uint32_t past_cache_tile(BH_L1_PTR pages, uint32_t wide, uint32_t window, uint32_t heads,
                                   uint32_t slot, uint32_t head, uint32_t t) {
    const uint32_t page = window ? slot : pages[slot * wide + t / PAST_PAGE_ROWS];
    return ((page * heads + head) * PAST_PAGE_ROWS + t % PAST_PAGE_ROWS) * 4u;
}

BH_INLINE uint32_t past_place(uint32_t row, uint32_t right) {
    return (row / 16u * 2u + right) * 16u + row % 16u;
}

// Writes `run.rows` BFP8 rows of keys and values into DRAM cache pages.
static void past_put(past_run_t run, uint32_t skip, BH_L1_PTR pages, uint32_t wide, uint32_t window,
                     uint32_t keys, uint32_t values, uint32_t head, uint32_t heads, uint32_t from,
                     uint32_t lines, uint32_t height) {
    const bool big = height == 32u;
    const uint32_t header = big ? 64u : 16u, size = header + height * 32u;
    const uint32_t whole = big ? 16u : 8u;
    for (uint32_t i = 0, n; i < run.rows; i += n) {
        const uint32_t r = skip + i, row = (run.start + i) % 32u;
        n = whole - r % whole;
        if (n > 16u - row % 16u) n = 16u - row % 16u;
        if (n > run.rows - i) n = run.rows - i;
        // Stage all exponents before issuing NOC writes so one L1 settle covers the batch.
        for (uint32_t t = 0; t < 8u * heads; ++t) {
            for (uint32_t right = 0; right < 2u; ++right) {
                const uint32_t src_off = big ? past_place(r, right) : 8u * right + r;
                const uint32_t f = from + t * size + src_off;
                const uint32_t g = lines + 64u * t + past_place(row, right);
                for (uint32_t b = 0; b < n; ++b)
                    *((volatile uint8_t *)(uintptr_t)(g + b)) = *((volatile uint8_t *)(uintptr_t)(f + b));
            }
        }
        bh_settle((lines + 64u * (8u * heads - 1u) + past_place(row, 1u) + n - 1u) & ~3u);
        for (uint32_t t = 0; t < 8u * heads; ++t) {
            const uint32_t source = from + t * size, line = lines + 64u * t;
            const uint32_t tile = past_cache_tile(pages, wide, window, heads, run.slot, head + t / 8u, (run.start + i) / 32u) + t % 4u;
            const uint64_t to = attn_dram_page(t % 8u < 4u ? keys : values, PAST_BFP8_BYTES, tile, 0u);
            for (uint32_t right = 0; right < 2u; ++right) {
                const uint32_t f = big ? past_place(r, right) : 8u * right + r;
                const uint32_t g = past_place(row, right);
                bh_noc_async_write(line + g, to + g, n);
                bh_noc_async_write(source + header + 16u * f, to + 64u + 16u * g, 16u * n);
            }
        }
        bh_noc_writes_flushed();
    }
}

// ---- Line & Rotary SFPU primitives (nn_line.hpp, nn_rotary.hpp, nn_sigmoid.hpp) ----
enum { LINE_ROWS = NN_ROWS, LINE_BIG = (NN_ROWS == 32), LINE_GROUPS = NN_ROWS / 4 };

BH_INLINE uint32_t line_place(uint32_t row, uint32_t right) {
    return LINE_BIG ? (row / 16u * 2u + right) * 16u + row % 16u : 8u * right + row;
}

BH_INLINE uint32_t line_at(uint32_t tile, uint32_t g, uint32_t k) {
    return 32u * tile + (LINE_BIG ? 16u * (g / 4u) + 8u * (k / 2u) + 2u * (g % 4u) + k % 2u
                                  : 4u * (k / 2u) + 2u * g + k % 2u);
}

BH_INLINE void sfp_load_v(uint32_t l, uint32_t vec) {
    bh_tt(BH_TT(BH_OPC_SFPLOAD, l << 20 | BH_SFP_ADDR_MOD_KEEP << 13 | (2u * vec)));
}

BH_INLINE void sfp_store_v(uint32_t l, uint32_t vec) {
    bh_tt(BH_TT(BH_OPC_SFPSTORE, l << 20 | BH_SFP_ADDR_MOD_KEEP << 13 | (2u * vec)));
}

BH_INLINE void sfp_nop(void) { bh_sfp(BH_OPC_SFPNOP, 0u, 0u, 0u, 0u); }

BH_INLINE void sfp_ror1(uint32_t src, uint32_t dst) {
    bh_sfp(ATTN_OPC_SFPSHFT2, 0u, src, dst, 3u);
    sfp_nop();
}

BH_INLINE void sfp_base(uint32_t first_vec) {
    bh_tt(BH_TT_SETC16(BH_THREAD_MATH_DEST_BASE,
                       2u * first_vec + (!BH_DST_SYNC_FULL && bh_dest_half ? BH_DST_HALF_ROWS : 0u)));
}

BH_INLINE void sfpu_begin_math(void) {
    bh_math_dst(0u);
    bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));
}

BH_INLINE void sfpu_begin_pack(uint32_t tile) {
    bh_tt(BH_TT_SETC16(BH_THREAD_MATH_DEST_BASE, tile * BH_DST_ROWS_PER_TILE + (bh_dest_half ? BH_DST_HALF_ROWS : 0u)));
    bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));
}

// Initialize SFPU state on PACK when PACK executes SFPU ops directly.
BH_NOINLINE void sfpu_init_pack(void) {
    if (!bh_is_pack()) return;
    bh_addr_mod(BH_SFP_ADDR_MOD_KEEP, 0u, 0u, 0u);
    bh_addr_mod(BH_SFP_ADDR_MOD_NEXT, 0u, 0u, 2u);
    bh_tt(BH_TT(BH_OPC_SFPENCC, 3u << 12 | 10u));
    bh_tt(BH_TT_NOP);
    bh_tt(BH_TT(BH_OPC_SFPLOADI, 0xBF80u));
    bh_tt(BH_TT(BH_OPC_SFPCONFIG, 11u << 4));
}

BH_INLINE void sfpu_sum_row(uint32_t reg, uint32_t tmp) {
    for (uint32_t by = 4u; by; by /= 2u) {
        bh_sfp_mov(reg, tmp);
        for (uint32_t i = 0; i < by; ++i) sfp_ror1(tmp, tmp);
        bh_sfp_mad(BH_L_ONE, reg, tmp, reg, 0u);
    }
}

// Exact line::rsqrt(x) on LREG `x` using temporaries y, c, rest (all distinct from x).
BH_INLINE void sfpu_line_rsqrt(uint32_t x, uint32_t y, uint32_t c, uint32_t rest) {
    bh_sfp(BH_OPC_SFPSHFT, 0xFFFu, x, y, 5u);
    bh_sfp(BH_OPC_SFPIADD, 0u, BH_L_PRG0, y, 6u);
    bh_sfp_mad(x, y, BH_L_ZERO, c, 0u);
    bh_sfp_mad(y, c, BH_L_ZERO, c, 0u);           // c = x * y * y
    bh_sfp_mad(c, BH_L_ONE, BH_L_PRG2, rest, BH_MAD_NEG_C);  // rest = c - prg2
    bh_sfp_mad(rest, c, BH_L_PRG1, rest, 0u);
    bh_sfp_mad(y, rest, BH_L_ZERO, y, 0u);
    bh_sfp_mad(x, y, BH_L_ZERO, c, 0u);
    bh_sfp_mad(y, c, BH_L_ONE, rest, BH_MAD_NEG_A);  // rest = 1 - x * y * y
    bh_sfp_set(c, 0x3F000000u);                    // 0.5f
    bh_sfp_mad(y, c, BH_L_ZERO, c, 0u);
    bh_sfp_mad(c, rest, y, y, 0u);
    bh_sfp_mov(y, x);
}

enum { ROTARY_NOTHING = 0, ROTARY_ANGLES = 1, ROTARY_FACTORS = 2 };

// Rotary prepare on DST tiles 0..3 (with 4..7 holding angles or factors when `by != 0`).
BH_NOINLINE void attn_rotary_prepare(bool norm, uint32_t by, uint32_t groups, uint32_t scale_bits, uint32_t eps_bits) {
    if (!bh_is_math() && !bh_is_pack()) return;
    if (norm) bh_sfpu_use(BH_SFPU_RSQRT);
    if (bh_is_math()) sfpu_begin_math();
    else sfpu_begin_pack(0u);

    for (uint32_t g = 0; g < groups; ++g) {
        sfp_base(line_at(0u, g, 0u));
        if (norm) {
            bh_sfp_mov(BH_L_ZERO, 0u);
            bh_sfp_mov(BH_L_ZERO, 1u);
            for (uint32_t i = 0; i < 8u; ++i) {
                sfp_load_v(2u, line_at(i / 2u, 0u, (i % 2u) * 2u));
                sfp_load_v(3u, line_at(i / 2u, 0u, (i % 2u) * 2u + 1u));
                bh_sfp_mad(2u, 2u, 0u, 0u, 0u);
                bh_sfp_mad(3u, 3u, 1u, 1u, 0u);
            }
            bh_sfp_mad(BH_L_ONE, 0u, 1u, 0u, 0u);
            sfpu_sum_row(0u, 1u);
            bh_sfp_set(2u, 0x3C000000u);  // 1/128
            bh_sfp_set(3u, eps_bits);
            bh_sfp_mad(0u, 2u, 3u, 0u, 0u);
            sfpu_line_rsqrt(0u, 1u, 2u, 3u);
            bh_sfp_set(4u, scale_bits);
            bh_sfp_mad(0u, 4u, BH_L_ZERO, 6u, 0u);
        } else {
            bh_sfp_set(6u, scale_bits);
        }
        // L6 holds `inverse`. Transform tiles 0..3 using tiles 4..7 if `by != ROTARY_NOTHING`.
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t t = i / 4u, k = i % 4u;
            sfp_load_v(0u, line_at(t, 0u, k));
            sfp_load_v(1u, line_at(2u + t, 0u, k));
            if (by != ROTARY_NOTHING) {
                sfp_load_v(2u, line_at(4u + t, 0u, k));
                sfp_load_v(3u, line_at(6u + t, 0u, k));
                if (by == ROTARY_FACTORS) {
                    bh_sfp_mad(0u, 2u, BH_L_ZERO, 0u, 0u);
                    bh_sfp_mad(1u, 3u, BH_L_ZERO, 1u, 0u);
                } else {
                    bh_sfp_mad(1u, 3u, BH_L_ZERO, 4u, BH_MAD_NEG_A);  // -y*b
                    bh_sfp_mad(0u, 2u, 4u, 4u, 0u);                   // x*a - y*b
                    bh_sfp_mad(1u, 2u, BH_L_ZERO, 5u, 0u);            // y*a
                    bh_sfp_mad(0u, 3u, 5u, 1u, 0u);                   // x*b + y*a
                    bh_sfp_mov(4u, 0u);
                }
            }
            if (norm) {
                bh_sfp_mad(0u, 6u, BH_L_ZERO, 0u, 0u);
                bh_sfp_mad(1u, 6u, BH_L_ZERO, 1u, 0u);
            }
            sfp_store_v(0u, line_at(t, 0u, k));
            sfp_store_v(1u, line_at(2u + t, 0u, k));
        }
    }
    sfp_base(0u);
}

// ---- Fast powers on PACK (nn_fast_powers.hpp) ----
// Schraudolph 2^(factor * x): fast 6-instr/vec path or parabola-corrected fine path.
// Uses PRG0..2 (LREG12..14) and LREG11 (`v`) on PACK.
#define FP_PARABOLA_U 0xC03E147Bu  // -2.97f
#define FP_PARABOLA_V 0x40C73B64u  // 6.226f
#define FP_SFPSTOCHRND_U16 6u

static void fast_powers_constants(bool fine, uint32_t factor_bits) {
    if (!bh_is_pack()) return;
    const float f = bh_u32_to_f32(factor_bits);
    bh_sfp_program(BH_L_PRG0, bh_f32_to_u32(256.0f * f));
    bh_sfp_program(BH_L_PRG1, bh_f32_to_u32(32500.818f));
    if (fine) {
        bh_sfp_program(BH_L_PRG2, FP_PARABOLA_U);
        bh_sfp_program(11u, FP_PARABOLA_V);
    }
}

static void fast_powers_end(void) {
    if (bh_is_pack()) bh_sfp_program(11u, 0xBF800000u);
}

static void fast_powers_record(bool fine) {
    if (!bh_is_pack()) return;
    bh_tt(BH_TT_REPLAY(0u, fine ? 13u : 6u, 1u));
    bh_tt(BH_TT(BH_OPC_SFPLOAD, 0u << 20 | BH_SFP_ADDR_MOD_KEEP << 13 | 0u));
    bh_sfp_mad(BH_L_PRG0, 0u, BH_L_PRG1, 0u, 0u);
    sfp_nop();
    bh_tt(BH_TT(BH_OPC_SFPSTOCHRND, BH_L_ZERO << 12 | 0u << 8 | 0u << 4 | FP_SFPSTOCHRND_U16));
    bh_sfp(BH_OPC_SFPSHFT, 15u, 0u, 0u, 1u);
    if (!fine) {
        bh_tt(BH_TT(BH_OPC_SFPSTORE, 0u << 20 | BH_SFP_ADDR_MOD_NEXT << 13 | 0u));
        return;
    }
    bh_sfp(BH_OPC_SFPSETEXP, 127u, 0u, 4u, 1u);
    bh_sfp_mad(BH_L_ONE, 4u, BH_L_PRG2, 5u, 0u);
    sfp_nop();
    bh_sfp_mad(5u, 4u, 11u, 5u, 0u);
    sfp_nop();
    bh_sfp_mad(0u, 5u, BH_L_ZERO, 0u, 0u);
    sfp_nop();
    bh_tt(BH_TT(BH_OPC_SFPSTORE, 0u << 20 | BH_SFP_ADDR_MOD_NEXT << 13 | 0u));
}

static void fast_powers_raise(uint32_t first, uint32_t tiles) {
    for (uint32_t t = 0; t < tiles; ++t) {
        sfpu_begin_pack(first + t);
        for (uint32_t f = 0; f < 4u; ++f) {
            for (uint32_t v = 0; v < 8u; ++v) bh_tt(BH_TT_REPLAY(0u, 6u, 0u));
            bh_tt(BH_TT_SETRWC(0u, BH_RWC_D, 8u, BH_RWC_D));
            bh_tt(BH_TT_SETRWC(0u, BH_RWC_D, 8u, BH_RWC_D));
        }
        bh_tt(BH_TT_SETRWC(0u, 0u, 0u, BH_RWC_D));
    }
    sfp_base(0u);
}

static void fast_powers_raise_fine(uint32_t first, uint32_t vectors) {
    sfpu_begin_pack(first);
    for (uint32_t i = 0; i < vectors; ++i) {
        bh_tt(BH_TT_REPLAY(0u, 13u, 0u));
        if ((i & 7u) == 7u) {
            bh_tt(BH_TT_SETRWC(0u, BH_RWC_D, 8u, BH_RWC_D));
            bh_tt(BH_TT_SETRWC(0u, BH_RWC_D, 8u, BH_RWC_D));
        }
    }
    bh_tt(BH_TT_SETRWC(0u, 0u, 0u, BH_RWC_D));
    sfp_base(0u);
}

// ---- Half-sync & fast products helpers (nn_products.hpp) ----
// Switches between full-Dst and two-half Dst synchronization dynamically.
static void attn_halves(bool yes) {
    if (bh_is_math()) {
        bh_tensix_sync();
        while (bh_sem_read(BH_SEM_MATH_PACK)) {}
        bh_tt(BH_TT_SEMINIT(BH_SEM_MATH_PACK, yes ? 2u : 1u));
        bh_dest_half = 0u;
        bh_math_dst(0u);
    }
    if (bh_is_pack()) {
        bh_tensix_sync();
        bh_dest_half = 0u;
        bh_pack_select_half();
    }
}

BH_INLINE void half_regs_commit(void) {
    if (!bh_is_math()) return;
    bh_tt(BH_TT_STALLWAIT(BH_STALL_SYNC, BH_WAIT_MATH | BH_WAIT_SFPU));
    bh_tt(BH_TT_SEMPOST(BH_SEM_MATH_PACK));
    bh_dest_half ^= 1u;
    bh_tt(BH_TT_STALLWAIT(BH_STALL_CFG, BH_WAIT_MATH | BH_WAIT_SFPU));
    bh_math_dst(0u);
}

BH_INLINE void half_regs_release(void) {
    if (!bh_is_pack()) return;
    bh_tt(BH_TT_STALLWAIT(BH_STALL_MATH, BH_WAIT_PACK));
    // Bit 19..20 = 2 clears only half `bh_dest_half`.
    bh_tt(BH_TT(BH_OPC_ZEROACC, 2u << 19 | BH_DST_ACCUM << 18 | 1u << 14 | bh_dest_half));
    bh_tt(BH_TT_SEMGET(BH_SEM_MATH_PACK));
    bh_dest_half ^= 1u;
    bh_pack_select_half();
}

static void attn_products_begin(uint32_t left, uint32_t right) {
    bh_matmul_init(left, right, 1u, 4u, 1u, 4u);
    if (bh_is_math()) {
        const uint32_t cr = BH_AM_SRC_CR, dst_cr = BH_AM_DST_CR;
        bh_addr_mod(0u, 0u, 8u, 8u);
        bh_addr_mod(1u, 32u, cr, 8u);
        bh_addr_mod(2u, cr, 32u | cr, 8u);
        bh_addr_mod(4u, 16u | cr, 48u | cr, dst_cr);
        bh_addr_mod(3u, BH_AM_SRC_CLR | cr, BH_AM_SRC_CLR | cr, BH_AM_DST_CLR | BH_AM_FID_CLR);
        bh_addr_mod(5u, BH_AM_SRC_CLR | cr, BH_AM_SRC_CLR | cr, BH_AM_DST_CLR | dst_cr | BH_AM_FID(2u));
    }
}

BH_INLINE void attn_products_turned(bool yes) {
    if (bh_is_unpack()) {
        bh_tt(BH_TT_STALLWAIT(BH_STALL_CFG, BH_WAIT_UNPACK0));
        bh_cfg_rmw(BH_CFG_UNP_A_OUT, 1u << 8, (uint32_t)yes << 8);
    }
    if (bh_is_math()) {
        const uint32_t cr = BH_AM_SRC_CR, dst_cr = BH_AM_DST_CR;
        bh_addr_mod(1u, yes ? 32u : 16u, cr, 8u);
        bh_addr_mod(4u, (yes ? 16u : 32u) | cr, 48u | cr, dst_cr);
    }
}

BH_INLINE void attn_left_times_right(uint32_t left_addr, uint32_t right_addr, uint32_t wide) {
    if (!bh_is_unpack()) return;
    bh_unpack_context_wait();
    bh_cfg_write(BH_CFG_UNP_A_BASE + bh_unpack_context, right_addr);
    bh_cfg_write(BH_CFG_UNP_B_BASE + bh_unpack_context, left_addr);
    bh_unpack_context_go();
    bh_tt(BH_TT_UNPACR(1u, 0u, BH_UNPACR_TILE));
    bh_tt(BH_TT_MOP(0u, wide, bh_unpack_context ? 0xFFFFu : 0u));
    bh_unpack_context_next();
}

BH_NOINLINE void attn_products_multiply(bool fine, uint32_t steps, uint32_t wide) {
    if (!bh_is_math()) return;
    for (uint32_t k = 0; k < steps; ++k) {
        for (uint32_t t = 0; t < wide; ++t) {
            bh_math_dst(t);
            if (fine) {
                bh_tt(BH_TT_REPLAY(BH_REPLAY_FPU, 15u, 0u));
                bh_tt(BH_TT_MVMUL(0u, 5u));
            }
            bh_tt(BH_TT_REPLAY(BH_REPLAY_FPU, 15u, 0u));
            bh_tt(BH_TT_MVMUL(t + 1u < wide ? 1u : 3u, 3u));
        }
    }
    bh_math_dst(0u);
    bh_obey_throttle(16u * (1u + (uint32_t)fine) * steps * wide);
}

BH_INLINE void attn_packer(uint32_t cb, bool add) {
    bh_reconfig_pack(cb);
    bh_pack_l1_acc(add);
}

BH_INLINE void attn_copy_from(uint32_t cb, uint32_t first, uint32_t n, uint32_t dst) {
    bh_reconfig_srca(cb);
    bh_copy_init(cb);
    for (uint32_t t = 0; t < n; ++t) bh_copy_tile(cb, first + t, dst + t);
}

BH_INLINE void attn_pack_to(uint32_t cb, uint32_t first, uint32_t n, uint32_t dst) {
    bh_reconfig_pack(cb);
    for (uint32_t t = 0; t < n; ++t) bh_pack_tile_at(dst + t, cb, first + t);
}

// ================================================================================================
// 1. Decode-step Attention (nn_attn.hpp, nn_attn_io.hpp, nn_attn_read.cpp, nn_attn_move.cpp, nn_attn_compute.cpp)
// ================================================================================================
enum {
    ATTN_HEADS = NN_HEADS,
    ATTN_KV = NN_KV,
    ATTN_SHARE = NN_HEADS / NN_KV,
    ATTN_MOST = NN_MOST,
    ATTN_ACROSS = NN_WIDE,
    ATTN_DOWN = NN_DOWN,
    ATTN_BATCH = 4,
    ATTN_ROOM = 4,
    ATTN_NUMBERS_MOST = NN_NUMBERS,
    ATTN_HOME_MOST = (ATTN_KV * ((ATTN_SHARE * ATTN_MOST + 31u) / 32u) + ATTN_DOWN - 2u) / (ATTN_DOWN - 1u),
    ATTN_PART_TILES = 5,
    ATTN_PARTS_MOST = 80,
    ATTN_FIRST_MOST = 22,
    ATTN_GATES_MOST = 4 * ATTN_HOME_MOST,
    ATTN_GIVES_MOST = 32,
    ATTN_TILE_BYTES = 2048,
    ATTN_ROW_BYTES = 32,
    ATTN_HEIGHT = NN_TILE,
    ATTN_LINE_BYTES = ATTN_HEIGHT * 64,
    ATTN_BATCH_TILES = 8 * ATTN_BATCH,
    ATTN_BATCH_BYTES = ATTN_BATCH_TILES * PAST_BFP8_BYTES
};

enum {
    ACB_Q = 0, ACB_K = 1, ACB_V = 2, ACB_GATE = 3, ACB_TURN = 4, ACB_TURNED = 5,
    ACB_QUERY = 6, ACB_NEW = 7, ACB_OLD = 8, ACB_WEIGHT = 9, ACB_SUM = 10,
    ACB_PART = 11, ACB_PARTS = 12, ACB_LINE = 13, ACB_OPEN = 14, ACB_FACTORS = 15,
    ACB_OUT = 16, ACB_NORMED = 17, ACB_MORE = 20
};

enum {
    ASEM_COME = 0, ASEM_Q = 1, ASEM_GATE = 2, ASEM_TURNED = 3, ASEM_QUERY = 4,
    ASEM_NEW = 5, ASEM_PARTS = 6, ASEM_MORE = 7, ASEM_THERE = 8, ASEM_READ = 9,
    ASEM_FREE = 10
};

typedef struct { uint32_t run, core; } attn_seat_t;

BH_INLINE attn_seat_t attn_seat(uint32_t i, uint32_t runs) {
    const uint32_t wide = ATTN_ACROSS / runs, x = i % ATTN_ACROSS;
    return (attn_seat_t){x / wide, x % wide + wide * (i / ATTN_ACROSS)};
}
BH_INLINE uint32_t attn_core_of(uint32_t run, uint32_t wide, uint32_t i) {
    return ATTN_ACROSS * (i / wide) + run * wide + i % wide;
}
BH_INLINE uint64_t attn_seat_at(uint32_t run, uint32_t wide, uint32_t i, uint32_t address) {
    uint32_t y = 0u;
    while (i >= wide) i -= wide, ++y;
    return bh_noc_worker_addr(run * wide + i, y, address);
}

typedef struct { uint32_t log; } attn_stack_t;
BH_INLINE uint32_t stack_tall(attn_stack_t s) { return ((ATTN_SHARE << s.log) + 31u) >> 5; }
BH_INLINE uint32_t stack_place(attn_stack_t s, uint32_t h) { return (h << s.log) & 31u; }
BH_INLINE uint32_t stack_tile(attn_stack_t s, uint32_t h) { return (h << s.log) >> 5; }
BH_INLINE uint32_t stack_head(attn_stack_t s, uint32_t r) { return r << (5u - s.log); }
BH_INLINE uint32_t stack_heads(attn_stack_t s, uint32_t r) {
    const uint32_t rest = ATTN_SHARE - stack_head(s, r);
    return rest < (32u >> s.log) ? rest : (32u >> s.log);
}
BH_INLINE uint32_t stack_groups(attn_stack_t s, uint32_t r) { return attn_up(stack_heads(s, r) << s.log, 4u); }

typedef struct { uint32_t all, count; } attn_deal_t;
BH_INLINE attn_deal_t attn_deal_init(uint32_t all, uint32_t cores) {
    return (attn_deal_t){all, all < cores ? all : cores - 1u};
}
BH_INLINE uint32_t deal_core(attn_deal_t d, uint32_t i) { return 1u + (i < d.count ? i : i % d.count); }
BH_INLINE uint32_t deal_place(attn_deal_t d, uint32_t i) { return i < d.count ? 0u : i / d.count; }
BH_INLINE uint32_t deal_of(attn_deal_t d, uint32_t core) {
    return core && core <= d.count ? (d.all - core) / d.count + 1u : 0u;
}
BH_INLINE uint32_t deal_piece(attn_deal_t d, uint32_t core, uint32_t place) {
    return core - 1u + place * d.count;
}

typedef struct {
    attn_deal_t deal;
    attn_stack_t stack;
    uint32_t tall;
} attn_homes_t;

BH_INLINE attn_homes_t attn_homes_init(uint32_t rows, uint32_t cores) {
    const attn_stack_t s = {past_places(rows)};
    const uint32_t t = stack_tall(s);
    return (attn_homes_t){attn_deal_init(ATTN_KV * t, cores), s, t};
}

typedef struct {
    attn_deal_t deal;
    uint32_t log, columns;
} attn_ends_t;

BH_INLINE uint32_t ends_wide(uint32_t stacked, uint32_t cores) {
    return 4u * stacked < cores ? 0u : 2u * stacked < cores ? 1u : 2u;
}
BH_INLINE attn_ends_t attn_ends_init(const attn_homes_t *h, uint32_t cores) {
    const uint32_t w = ends_wide(h->deal.all, cores);
    return (attn_ends_t){attn_deal_init(h->deal.all << (2u - w), cores), w, 1u << w};
}
BH_INLINE uint32_t ends_result(const attn_ends_t *e, uint32_t n, uint32_t col) { return (4u * n + col) >> e->log; }
BH_INLINE uint32_t ends_stacked(const attn_ends_t *e, uint32_t r) { return (r << e->log) >> 2; }
BH_INLINE uint32_t ends_column(const attn_ends_t *e, uint32_t r) { return (r << e->log) & 3u; }

typedef struct {
    attn_stack_t stack;
    uint32_t tall, wide, from, to, every, each, sets, strip, span, members, first;
    bool alone;
} attn_plan_t;

static attn_plan_t attn_plan_init(past_run_t run, uint32_t runs, uint32_t window, const attn_ends_t *ends) {
    attn_plan_t p = {0};
    p.stack.log = past_places(run.rows);
    p.tall = stack_tall(p.stack);
    p.wide = ATTN_ACROSS / runs;
    p.to = (run.start + 31u) / 32u;
    p.from = window && run.start >= window ? (run.start + 1u - window) / 32u : 0u;
    const uint32_t seen = p.to - p.from, below = ATTN_DOWN - 1u;
    const uint32_t limit_ = ATTN_PARTS_MOST / ((ends->columns + 1u) * deal_of(ends->deal, 1u));
    const uint32_t limit = limit_ < ATTN_FIRST_MOST ? limit_ : ATTN_FIRST_MOST;
    for (p.every = 1u, p.sets = ATTN_KV; p.sets > below; p.every *= 2u) p.sets = attn_up(p.sets, 2u);
    const uint32_t begin = 12u, tile = stack_groups(p.stack, 0u) > 4u ? 11u : 8u;
    const uint32_t queries = 200u, pass = 90u, read = 40u + runs * ATTN_KV * seen;
    uint32_t least = ~0u;
    for (uint32_t e = 1u; e <= p.tall && p.every * e <= ATTN_NUMBERS_MOST; e *= 2u) {
        const uint32_t numbers = p.every * e, s = p.tall / e, above = below / (s * p.sets);
        uint32_t m = attn_up(seen + ATTN_BATCH, ATTN_BATCH);
        if (m > above * p.wide) m = above * p.wide;
        while (m) {
            const uint32_t mine = attn_up(seen + ATTN_BATCH, m), rest = mine % ATTN_BATCH;
            const uint32_t scan = numbers * (mine / ATTN_BATCH * (begin + ATTN_BATCH * tile) + (rest ? begin + rest * tile : 0u));
            uint32_t cost = (queries + scan > read ? queries + scan : read) + scan / 8u;
            for (uint32_t row = (m - 1u) / limit; row; row = (row - 1u) / (ATTN_NUMBERS_MOST / numbers))
                cost += pass + 10u * numbers;
            if (cost < least) least = cost, p.each = e, p.strip = s, p.span = above, p.members = m;
            if (m <= limit) break;
            m = limit;
        }
    }
    p.first = p.members < limit ? p.members : limit;
    p.alone = runs == 1u && p.sets * p.strip < p.wide;
    return p;
}

BH_INLINE uint32_t plan_numbers(const attn_plan_t *p) { return p->every * p->each; }
BH_INLINE uint32_t plan_groups(const attn_plan_t *p) { return p->sets * p->strip; }
BH_INLINE uint32_t plan_group(const attn_plan_t *p, uint32_t v, uint32_t s) { return v / p->every * p->strip + s / p->each; }
BH_INLINE uint32_t plan_number(const attn_plan_t *p, uint32_t v, uint32_t s) { return (v % p->every) * p->each + s % p->each; }
BH_INLINE uint32_t plan_core(const attn_plan_t *p, uint32_t group, uint32_t member) {
    return (1u + (group / p->strip * p->span + member / p->wide) * p->strip + group % p->strip) * p->wide + member % p->wide;
}
BH_INLINE uint32_t plan_caster(const attn_plan_t *p, uint32_t group) { return p->alone ? 1u + group : 0u; }
BH_INLINE bool plan_straight(const attn_plan_t *p) { return p->alone && plan_numbers(p) == 1u; }
BH_INLINE uint32_t plan_rows(const attn_plan_t *p) { return attn_up(p->members, p->wide); }

typedef struct {
    bool works, newest;
    uint32_t group, member, head, row, from, to, upper, lower, fan, more;
} attn_part_t;

static attn_part_t attn_part_init(const attn_plan_t *p, uint32_t core) {
    attn_part_t pt = {0};
    const uint32_t x = core % p->wide, y = core / p->wide;
    if (!y) return pt;
    const uint32_t above = (y - 1u) / p->strip, s = (y - 1u) % p->strip, set = above / p->span;
    pt.member = (above % p->span) * p->wide + x;
    if (set >= p->sets || pt.member >= p->members) return pt;
    pt.works = true;
    pt.group = set * p->strip + s;
    pt.head = set * p->every;
    pt.row = s * p->each;
    const uint32_t seen = p->to - p->from, all = seen + (uint32_t)(p->members > 1u) * ATTN_BATCH;
    const uint32_t f = all * pt.member / p->members, t = all * (pt.member + 1u) / p->members;
    pt.from = p->from + (f < seen ? f : seen);
    pt.to = p->from + (t < seen ? t : seen);
    pt.upper = core - s * p->wide;
    pt.lower = pt.upper + (p->strip - 1u) * p->wide;
    pt.fan = ATTN_NUMBERS_MOST / plan_numbers(p);
    for (uint32_t row = pt.member / p->first * pt.fan + 1u;
         pt.more < pt.fan && row * p->first + pt.member % p->first < p->members; ++row)
        ++pt.more;
    pt.newest = pt.member + 1u == p->members;
    return pt;
}

BH_INLINE uint32_t attn_spot(uint32_t rows, uint32_t row) {
    return rows == 32u ? (row / 16u) * 1024u + (row % 16u) * ATTN_ROW_BYTES : row * ATTN_ROW_BYTES;
}

static void attn_send_rows(uint32_t rows_a, uint32_t rows_b, uint32_t a, uint32_t i, uint64_t b, uint32_t j, uint32_t n) {
    const uint32_t of_a = rows_a == 32u ? 16u : rows_a, of_b = rows_b == 32u ? 16u : rows_b;
    const uint32_t face_a = rows_a == 32u ? 512u : rows_a * ATTN_ROW_BYTES;
    const uint32_t face_b = rows_b == 32u ? 512u : rows_b * ATTN_ROW_BYTES;
    while (n) {
        uint32_t m = n;
        const uint32_t ra = of_a - i % of_a, rb = of_b - j % of_b;
        if (ra < m) m = ra;
        if (rb < m) m = rb;
        const uint32_t from = a + attn_spot(rows_a, i);
        const uint64_t to = b + attn_spot(rows_b, j);
        bh_noc_async_write(from, to, m * ATTN_ROW_BYTES);
        bh_noc_async_write(from + face_a, to + face_b, m * ATTN_ROW_BYTES);
        i += m, j += m, n -= m;
    }
}

typedef struct {
    past_run_t run;
    attn_part_t me;
    BH_L1_PTR pages;
    uint32_t pages_wide, window;
    uint32_t slab, wide, strip, here, base, each, batches;
    uint32_t next, read, come, gone, other;
    bool reading;
} attn_old_t;

BH_INLINE bool old_over_1(const attn_old_t *o, uint32_t j) { return (0x49u >> ((j + o->me.member) & 7u)) & 1u; }
BH_INLINE bool old_reader(const attn_old_t *o) { return o->here == o->me.lower; }
BH_INLINE bool old_up_to(uint32_t sem, uint32_t val) { return (int32_t)(*bh_l1(bh_semaphore_addr(sem)) - val) >= 0; }
BH_INLINE void old_skip(attn_old_t *o) {
    while (o->next < o->batches && old_over_1(o, o->next) != (bh_noc_index() == 1u)) ++o->next;
}

static void old_init(attn_old_t *o, past_run_t run, const attn_plan_t *p, attn_part_t me, uint32_t slab,
                     uint32_t here, uint32_t window) {
    o->run = run;
    o->me = me;
    o->pages = bh_l1(bh_get_common_arg_u32(2u));
    o->pages_wide = bh_get_common_arg_u32(3u);
    o->window = window;
    o->slab = slab;
    o->wide = p->wide;
    o->strip = p->strip;
    o->here = here;
    o->base = bh_cb_write_ptr(ACB_OLD);
    o->each = attn_up(me.to - me.from, ATTN_BATCH);
    o->batches = p->every * o->each;
    o->next = o->read = o->come = o->gone = o->other = 0u;
    o->reading = false;
    if (old_reader(o)) old_skip(o);
    else o->next = o->batches;
}

BH_INLINE bool old_busy(const attn_old_t *o) {
    return bh_noc_index() == 0u ? o->next < o->batches : o->come < o->batches || o->gone + ATTN_ROOM < o->batches;
}

static void old_begin(attn_old_t *o, uint32_t j) {
    const uint32_t keys = bh_get_common_arg_u32(4u), values = bh_get_common_arg_u32(5u);
    const uint32_t head = o->me.head + j / o->each, row = o->me.from + (j % o->each) * ATTN_BATCH;
    const uint32_t to = o->base + (j % ATTN_ROOM) * ATTN_BATCH_BYTES;
    for (uint32_t b = 0; b < ATTN_BATCH && row + b < o->me.to; ++b) {
        const uint32_t page = past_cache_tile(o->pages, o->pages_wide, o->window, ATTN_KV, o->run.slot, head, row + b);
        for (uint32_t c = 0; c < 4u; ++c) {
            bh_noc_async_read(attn_dram_page(keys, PAST_BFP8_BYTES, page + c, 0u),
                              to + (c * ATTN_BATCH + b) * PAST_BFP8_BYTES, PAST_BFP8_BYTES);
            bh_noc_async_read(attn_dram_page(values, PAST_BFP8_BYTES, page + c, 0u),
                              to + (4u * ATTN_BATCH + 4u * b + c) * PAST_BFP8_BYTES, PAST_BFP8_BYTES);
        }
    }
    o->reading = true;
}

static void old_bring(attn_old_t *o) {
    const uint32_t noc = bh_noc_index();
    if (o->reading && bh_noc_status(noc, BH_NIU_RD_RESP_RECEIVED) == bh_noc_counts[noc].reads) {
        bh_invalidate_l1();
        o->reading = false;
        ++o->read;
        ++o->next;
        old_skip(o);
        if (noc == 0u) {
            const uint32_t f = bh_semaphore_addr(ASEM_READ);
            *bh_l1(f) = o->read;
            bh_settle(f);
        }
    }
    if (!o->reading && o->next < o->batches &&
        (o->next < ATTN_ROOM || old_up_to(ASEM_FREE + o->next % ATTN_ROOM, (o->next / ATTN_ROOM) * o->strip)))
        old_begin(o, o->next);
}

static void old_poll(attn_old_t *o, bool do_mcast) {
    if (old_reader(o)) old_bring(o);
    if (bh_noc_index() == 0u) return;
    const bool ready = old_reader(o)
                           ? (old_over_1(o, o->come) ? o->come < o->next : old_up_to(ASEM_READ, o->other + 1u))
                           : old_up_to(ASEM_THERE, o->come + 1u);
    if (o->come < o->batches && ready) {
        if (old_reader(o)) {
            o->other += !old_over_1(o, o->come);
            if (do_mcast && o->strip > 1u) {
                const uint32_t first = attn_core_of(o->slab, o->wide, o->me.upper);
                const uint32_t last = attn_core_of(o->slab, o->wide, o->me.lower);
                const uint32_t at = o->base + (o->come % ATTN_ROOM) * ATTN_BATCH_BYTES;
                bh_mcast_write(at, bh_mcast_over(first, last, at), ATTN_BATCH_BYTES, o->strip - 1u);
                bh_tell_all(first, last, bh_semaphore_addr(ASEM_THERE), o->come + 1u, o->strip - 1u);
            }
        }
        bh_cb_push_back(ACB_OLD, ATTN_BATCH_TILES);
        ++o->come;
    }
    if (o->gone < o->come && bh_cb_pages_free(ACB_OLD) >= (ATTN_ROOM - (o->come - o->gone) + 1u) * ATTN_BATCH_TILES) {
        if (o->gone + ATTN_ROOM < o->batches)
            bh_raise(attn_core_of(o->slab, o->wide, o->me.lower), bh_semaphore_addr(ASEM_FREE + o->gone % ATTN_ROOM), 1u);
        ++o->gone;
    }
}

static void attn_deliver(past_run_t run, const attn_homes_t *homes, const attn_ends_t *ends, uint32_t core) {
    const uint32_t line = bh_get_common_arg_u32(7u), mine = deal_of(ends->deal, core), from = bh_cb_read_ptr(ACB_OUT);
    struct {
        uint64_t to;
        uint32_t from, place, result;
    } gives[ATTN_GIVES_MOST];
    uint32_t count = 0u;
    for (uint32_t i = 0; i < mine; ++i) {
        const uint32_t r = deal_piece(ends->deal, core, i), n = ends_stacked(ends, r);
        const uint32_t s = n % homes->tall, first = (n / homes->tall) * ATTN_SHARE + stack_head(homes->stack, s);
        const uint32_t all = stack_heads(homes->stack, s);
        for (uint32_t j = bh_noc_index(); j < all; j += 2u) {
            const uint32_t h = (j + run.first) % all, column = 4u * (first + h) + ends_column(ends, r);
            for (uint32_t c = 0; c < ends->columns; ++c) {
                gives[count].to = bh_core_addr((column + c) / NN_EACH_OUT, line + ((column + c) % NN_EACH_OUT) * ATTN_LINE_BYTES);
                gives[count].from = from + (i * ends->columns + c) * ATTN_TILE_BYTES;
                gives[count].place = stack_place(homes->stack, h);
                gives[count].result = i;
                ++count;
            }
        }
    }
    for (uint32_t i = 0; i < count; ++i) {
        bh_cb_wait_front(ACB_OUT, ends->columns * (gives[i].result + 1u));
        attn_send_rows(32u, ATTN_HEIGHT, gives[i].from, gives[i].place, gives[i].to, run.first, run.rows);
    }
}

void nn_attn_read_main(uint32_t risc) {
    bh_mover_init(risc);
    bh_mark(0u);
    BH_L1_PTR table = bh_l1(bh_get_common_arg_u32(0u));
    const uint32_t window = bh_get_common_arg_u32(1u);
    bh_invalidate_l1();
    const uint32_t runs = table[1];
    const attn_seat_t seat = attn_seat(bh_me(), runs);
    if (seat.run >= runs) return;
    const uint32_t wide = ATTN_ACROSS / runs;
    const past_run_t run = past_table_run(table, ATTN_MOST, seat.run);
    const attn_homes_t homes = attn_homes_init(run.rows, wide * ATTN_DOWN);
    if (!seat.core || deal_of(homes.deal, seat.core)) {
        for (uint32_t t = 0; t < 4u; ++t) {
            if (bh_get_common_arg_u32(10u))
                bh_noc_async_read(attn_l1_page(bh_get_common_arg_u32(8u), 2u * ATTN_TILE_BYTES, 4u * seat.run + t, 0u),
                                  bh_cb_write_ptr(ACB_TURN) + 2u * t * ATTN_TILE_BYTES, 2u * ATTN_TILE_BYTES);
            if (NN_BLOCK)
                bh_noc_async_read(attn_dram_page(bh_get_common_arg_u32(9u), ATTN_TILE_BYTES, seat.core ? t : 4u + t, 0u),
                                  bh_cb_write_ptr(ACB_FACTORS) + t * ATTN_TILE_BYTES, ATTN_TILE_BYTES);
        }
        bh_noc_read_barrier();
        if (bh_get_common_arg_u32(10u)) bh_cb_push_back(ACB_TURN, 4u);
        if (NN_BLOCK) bh_cb_push_back(ACB_FACTORS, 4u);
        bh_mark(1u);
        if (!seat.core) return;
    }
    const attn_ends_t ends = attn_ends_init(&homes, wide * ATTN_DOWN);
    const attn_plan_t plan = attn_plan_init(run, runs, window, &ends);
    const attn_part_t me = attn_part_init(&plan, seat.core);
    if (me.works) {
        attn_old_t old;
        old_init(&old, run, &plan, me, seat.run, seat.core, window);
        while (old_busy(&old)) {
            bh_invalidate_l1();
            old_poll(&old, true);
        }
        bh_mark(2u);
    }
    if (deal_of(ends.deal, seat.core)) attn_deliver(run, &homes, &ends, seat.core);
    bh_noc_write_barrier();
    bh_noc_atomic_barrier();
    bh_mark(3u);
}

// ---- nn_attn_move_main helpers ----
typedef struct {
    uint64_t to[ATTN_DOWN];
    uint32_t pieces, cores;
} attn_casts_t;

static void attn_casts_find(attn_casts_t *c, const attn_plan_t *p, uint32_t slab, uint32_t first, uint32_t groups) {
    c->pieces = p->strip > 1u ? plan_rows(p) : 1u;
    c->cores = (p->strip > 1u ? 1u : plan_rows(p)) * p->wide;
    for (uint32_t g = 0, i = 0; g < groups; ++g) {
        for (uint32_t k = 0; k < c->pieces; ++k, ++i) {
            const uint32_t at = plan_core(p, first + g, k * p->wide);
            c->to[i] = bh_mcast_over(attn_core_of(slab, p->wide, at),
                                     attn_core_of(slab, p->wide, at + c->cores - 1u), 0u);
        }
    }
}

typedef struct { uint64_t to[4 * ATTN_NUMBERS_MOST]; } attn_gives_t;

static void attn_gives_find(attn_gives_t *g, const attn_ends_t *ends, const attn_plan_t *p,
                            const attn_part_t *me, uint32_t slab) {
    const uint32_t numbers = plan_numbers(p);
    if (me->member >= p->first) {
        const uint32_t row = me->member / p->first - 1u;
        const uint32_t places = bh_cb_write_ptr(ACB_MORE) + (row % me->fan) * numbers * ATTN_PART_TILES * ATTN_TILE_BYTES;
        g->to[0] = attn_seat_at(slab, p->wide, plan_core(p, me->group, (row / me->fan) * p->first + me->member % p->first), places);
        return;
    }
    const uint32_t parts = bh_cb_write_ptr(ACB_PARTS), size = (ends->columns + 1u) * ATTN_TILE_BYTES;
    for (uint32_t i = 0, k = 0; i < numbers; ++i) {
        for (uint32_t c = 0; c < 4u; c += ends->columns) {
            const uint32_t r = ends_result(ends, (me->head + i / p->each) * p->tall + me->row + i % p->each, c);
            g->to[k++] = attn_seat_at(slab, p->wide, deal_core(ends->deal, r),
                                      parts + (deal_place(ends->deal, r) * p->first + me->member) * size);
        }
    }
}

static uint32_t attn_stacked_send(uint64_t lead_stub, bool is_q, uint32_t runs, uint32_t slab, uint32_t wide,
                                  past_run_t run, const attn_homes_t *homes, const attn_ends_t *ends,
                                  const uint32_t *from_arr, const uint32_t *to_arr, const uint32_t *head_arr,
                                  const uint32_t *col_arr, uint32_t count, uint32_t sem, const attn_deal_t *deal,
                                  uint32_t tiles, BH_L1_PTR news, uint32_t told) {
    (void)lead_stub;
    (void)runs;
    uint64_t to = 0u;
    uint32_t of = ~0u, sent = 0u;
    for (uint32_t t = 0; t < count; ++t, ++sent) {
        const uint32_t h = head_arr[t] % ATTN_SHARE;
        const uint32_t n = (head_arr[t] / ATTN_SHARE) * homes->tall + stack_tile(homes->stack, h);
        const uint32_t p = is_q ? n : ends_result(ends, n, col_arr[t]);
        if (p != of) {
            if (sent) {
                const uint64_t fl = (to & ~0xFFFFFFFFULL) | bh_semaphore_addr(sem);
                news[4u * told] = (uint32_t)fl;
                news[4u * told + 1u] = (uint32_t)(fl >> 32);
                news[4u * told + 2u] = sent;
                ++told;
            }
            to = attn_seat_at(slab, wide, deal_core(*deal, p), tiles * ATTN_TILE_BYTES * deal_place(*deal, p));
            of = p;
            sent = 0u;
        }
        attn_send_rows(ATTN_HEIGHT, 32u, from_arr[t], run.first,
                       to + to_arr[t] + (col_arr[t] % tiles) * ATTN_TILE_BYTES,
                       stack_place(homes->stack, h), run.rows);
    }
    if (sent) {
        const uint64_t fl = (to & ~0xFFFFFFFFULL) | bh_semaphore_addr(sem);
        news[4u * told] = (uint32_t)fl;
        news[4u * told + 1u] = (uint32_t)(fl >> 32);
        news[4u * told + 2u] = sent;
        ++told;
    }
    return told;
}

static void attn_move_send(BH_L1_PTR table, uint32_t first, uint32_t count) {
    const uint32_t runs = table[1], wide = ATTN_ACROSS / runs, line = bh_get_common_arg_u32(6u);
    const uint32_t q = bh_cb_write_ptr(ACB_Q), k = bh_cb_write_ptr(ACB_K), v = bh_cb_write_ptr(ACB_V),
                   gate = bh_cb_write_ptr(ACB_GATE);
    uint32_t q_from[NN_EACH_IN], q_to[NN_EACH_IN], q_head[NN_EACH_IN], q_col[NN_EACH_IN];
    uint32_t g_from[NN_EACH_IN], g_to[NN_EACH_IN], g_head[NN_EACH_IN], g_col[NN_EACH_IN];
    uint32_t nat_from[NN_EACH_IN], nat_to[NN_EACH_IN];
    uint32_t n_q = 0u, n_gate = 0u, n_natural = 0u;
    for (uint32_t t = 0; t < count; ++t) {
        const uint32_t col = first + t, from = line + t * ATTN_LINE_BYTES;
        const uint32_t to_q = col - (uint32_t)NN_AT_Q, to_gate = col - (uint32_t)NN_AT_GATE;
        const uint32_t to_k = col - (uint32_t)NN_AT_K, to_v = col - (uint32_t)NN_AT_V;
        if (to_q < 4u * ATTN_HEADS) {
            q_from[n_q] = from;
            q_to[n_q] = q + (to_q % 4u) * ATTN_TILE_BYTES;
            q_head[n_q] = to_q / 4u;
            q_col[n_q] = 0u;
            ++n_q;
        } else if (NN_GATED && to_gate < 4u * ATTN_HEADS) {
            g_from[n_gate] = from;
            g_to[n_gate] = gate;
            g_head[n_gate] = to_gate / 4u;
            g_col[n_gate] = to_gate % 4u;
            ++n_gate;
        } else if (to_k < 4u * ATTN_KV) {
            nat_from[n_natural] = from;
            nat_to[n_natural] = k + to_k * ATTN_TILE_BYTES;
            ++n_natural;
        } else if (to_v < 4u * ATTN_KV) {
            nat_from[n_natural] = from;
            nat_to[n_natural] = v + to_v * ATTN_TILE_BYTES;
            ++n_natural;
        }
    }
    BH_L1_PTR news = bh_l1(bh_cb_write_ptr(ACB_LINE));
    uint32_t told = 0u, i = bh_me() % runs;
    past_run_t run = past_table_run(table, ATTN_MOST, i);
    for (uint32_t n = 0; n < runs; ++n, i = i + 1u < runs ? i + 1u : 0u, run = past_table_next(table, ATTN_MOST, run)) {
        const attn_homes_t homes = attn_homes_init(run.rows, wide * ATTN_DOWN);
        if (n_natural) {
            const uint64_t lead = attn_seat_at(i, wide, 0u, 0u);
            for (uint32_t t = 0; t < n_natural; ++t)
                attn_send_rows(ATTN_HEIGHT, 32u, nat_from[t], run.first, lead + nat_to[t], 0u, run.rows);
            const uint64_t fl = (lead & ~0xFFFFFFFFULL) | bh_semaphore_addr(ASEM_COME);
            news[4u * told] = (uint32_t)fl;
            news[4u * told + 1u] = (uint32_t)(fl >> 32);
            news[4u * told + 2u] = n_natural;
            ++told;
        }
        told = attn_stacked_send(0u, true, runs, i, wide, run, &homes, NULL, q_from, q_to, q_head, q_col, n_q,
                                 ASEM_Q, &homes.deal, 4u, news, told);
        if (n_gate) {
            const attn_ends_t ends = attn_ends_init(&homes, wide * ATTN_DOWN);
            told = attn_stacked_send(0u, false, runs, i, wide, run, &homes, &ends, g_from, g_to, g_head, g_col,
                                     n_gate, ASEM_GATE, &ends.deal, ends.columns, news, told);
        }
    }
    bh_noc_write_barrier();
    for (uint32_t idx = 0; idx < told; ++idx)
        bh_noc_semaphore_inc((uint64_t)news[4u * idx + 1u] << 32 | news[4u * idx], news[4u * idx + 2u]);
}

static void attn_cast_queries(const attn_casts_t *casts, uint32_t g, uint32_t from, uint32_t query, uint32_t bytes) {
    const uint32_t fl_addr = bh_semaphore_addr(ASEM_QUERY);
    for (uint32_t i = 0; i < casts->pieces; ++i)
        bh_mcast_write(from, casts->to[g * casts->pieces + i] | query, bytes, casts->cores);
    bh_noc_write_barrier();
    *bh_l1(fl_addr) = 1u;
    bh_settle(fl_addr);
    for (uint32_t i = 0; i < casts->pieces; ++i)
        bh_mcast_flag(fl_addr, casts->to[g * casts->pieces + i] | fl_addr, casts->cores);
}

static void attn_move_serve(past_run_t run, const attn_homes_t *homes, const attn_ends_t *ends,
                            const attn_plan_t *p, const attn_part_t *me, uint32_t slab,
                            uint32_t core, uint32_t window, attn_gives_t *gives) {
    const uint32_t wide = p->wide, numbers = plan_numbers(p);
    const uint32_t query = bh_cb_write_ptr(ACB_QUERY), query_bytes = 4u * ATTN_TILE_BYTES;
    const bool straight = plan_straight(p);

    bool natural = !core, given = !core;
    const uint32_t mine = deal_of(homes->deal, core);
    uint32_t columns = 0u, turned = 0u;
    for (uint32_t i = 0; i < mine; ++i)
        columns += 4u * stack_heads(homes->stack, deal_piece(homes->deal, core, i) % homes->tall);
    bool q = mine > 0u;

    const uint32_t groups = p->alone ? (core && core <= plan_groups(p) ? 1u : 0u) : (core ? 0u : plan_groups(p));
    bool casting = groups && !straight, unknown = groups > 0u;
    attn_casts_t casts;

    const uint32_t results = deal_of(ends->deal, core);
    uint32_t gates = 0u;
    for (uint32_t i = 0; i < results; ++i)
        gates += ends->columns * stack_heads(homes->stack, ends_stacked(ends, deal_piece(ends->deal, core, i)) % homes->tall);
    bool gate = NN_GATED && results;

    bool asked = me->works, newest = me->works && me->newest;
    attn_old_t old;
    old_init(&old, run, p, *me, slab, core, window);
    const bool reads = me->works && core == me->lower;

    while (natural || given || q || turned < mine || casting || gate || asked || newest || (reads && old_busy(&old))) {
        bh_invalidate_l1();
        if (natural && *bh_l1(bh_semaphore_addr(ASEM_COME)) == 8u * ATTN_KV) {
            bh_cb_push_back(ACB_K, 4u * ATTN_KV);
            bh_cb_push_back(ACB_V, 4u * ATTN_KV);
            natural = false;
            bh_mark(2u);
        }
        if (q && *bh_l1(bh_semaphore_addr(ASEM_Q)) == columns) {
            bh_cb_push_back(ACB_Q, 4u * ATTN_HOME_MOST);
            q = false;
        }
        if (unknown && !natural && !q) {
            attn_casts_find(&casts, p, slab, p->alone ? core - 1u : 0u, groups);
            unknown = false;
        }
        if (given && !natural && bh_cb_pages_available(ACB_NEW) >= 8u * ATTN_KV) {
            const uint32_t from = bh_cb_read_ptr(ACB_NEW), bytes = 8u * p->every * PAST_BFP8_BYTES;
            for (uint32_t g = 0; g < plan_groups(p); ++g) {
                const uint64_t to = attn_seat_at(slab, wide, plan_core(p, g, p->members - 1u), 0u);
                bh_noc_async_write(from + (g / p->strip) * bytes, to + from, bytes);
            }
            bh_noc_write_barrier();
            for (uint32_t g = 0; g < plan_groups(p); ++g) {
                const uint64_t to = attn_seat_at(slab, wide, plan_core(p, g, p->members - 1u), 0u);
                bh_noc_semaphore_inc(to + bh_semaphore_addr(ASEM_NEW), 1u);
            }
            given = false;
            bh_mark(3u);
        }
        if (turned < mine && bh_cb_pages_available(ACB_TURNED) >= 4u) {
            const uint32_t from = bh_cb_read_ptr(ACB_TURNED);
            if (straight) {
                attn_cast_queries(&casts, 0u, from, query, numbers * query_bytes);
            } else {
                const uint32_t n = deal_piece(homes->deal, core, turned);
                const uint32_t group = plan_group(p, n / homes->tall, n % homes->tall);
                const uint32_t to = query + ((p->alone ? 0u : group * numbers) + plan_number(p, n / homes->tall, n % homes->tall)) * query_bytes;
                const uint64_t caster = attn_seat_at(slab, wide, plan_caster(p, group), 0u);
                bh_noc_async_write(from, caster + to, query_bytes);
                bh_noc_write_barrier();
                bh_noc_semaphore_inc(caster + bh_semaphore_addr(ASEM_TURNED), 1u);
            }
            bh_noc_write_barrier();
            bh_cb_pop_front(ACB_TURNED, 4u);
            if (++turned == mine) bh_mark(5u);
        }
        if (casting && !unknown && *bh_l1(bh_semaphore_addr(ASEM_TURNED)) == groups * numbers) {
            bh_mark(4u);
            for (uint32_t g = 0; g < groups; ++g)
                attn_cast_queries(&casts, g, query + g * numbers * query_bytes, query, numbers * query_bytes);
            casting = false;
        }
        if (gate && *bh_l1(bh_semaphore_addr(ASEM_GATE)) == gates) {
            bh_cb_push_back(ACB_GATE, ATTN_GATES_MOST);
            gate = false;
        }
        if (newest && *bh_l1(bh_semaphore_addr(ASEM_NEW))) {
            bh_cb_push_back(ACB_NEW, 8u * ATTN_KV);
            newest = false;
        }
        if (asked && *bh_l1(bh_semaphore_addr(ASEM_QUERY))) {
            bh_cb_push_back(ACB_QUERY, 4u * numbers);
            asked = false;
            bh_mark(6u);
            attn_gives_find(gives, ends, p, me, slab);
        }
        if (reads) old_poll(&old, false);
    }
}

static void attn_move_pass(const attn_homes_t *homes, const attn_ends_t *ends, const attn_plan_t *p,
                           const attn_part_t *me, const attn_gives_t *gives) {
    const uint32_t numbers = plan_numbers(p), part_bytes = ATTN_PART_TILES * ATTN_TILE_BYTES;
    if (me->more) {
        attn_until(bh_semaphore_addr(ASEM_MORE), me->more);
        bh_cb_push_back(ACB_MORE, ATTN_NUMBERS_MOST * ATTN_PART_TILES + 1u);
    }
    if (me->member >= p->first) {
        for (uint32_t i = 0; i < numbers; ++i) {
            bh_cb_wait_front(ACB_PART, ATTN_PART_TILES);
            bh_noc_async_write(bh_cb_read_ptr(ACB_PART), gives->to[0] + i * part_bytes, part_bytes);
            bh_noc_writes_flushed();
            bh_cb_pop_front(ACB_PART, ATTN_PART_TILES);
        }
        bh_noc_write_barrier();
        bh_noc_semaphore_inc((gives->to[0] & ~0xFFFFFFFFULL) | bh_semaphore_addr(ASEM_MORE), 1u);
        return;
    }
    const uint32_t some = ends->columns, pieces = 4u >> ends->log;
    for (uint32_t i = 0; i < numbers; ++i) {
        bh_cb_wait_front(ACB_PART, ATTN_PART_TILES);
        const uint32_t from = bh_cb_read_ptr(ACB_PART);
        const bool half = stack_groups(homes->stack, me->row + i % p->each) <= 4u;
        for (uint32_t k = 0; k < pieces; ++k) {
            const uint64_t to = gives->to[i * pieces + k];
            if (!half) {
                bh_noc_async_write(from + k * some * ATTN_TILE_BYTES, to, some * ATTN_TILE_BYTES);
                bh_noc_async_write(from + 4u * ATTN_TILE_BYTES, to + some * ATTN_TILE_BYTES, ATTN_TILE_BYTES);
            } else {
                for (uint32_t t = 0; t < some; ++t)
                    bh_noc_async_write(from + (k * some + t) * ATTN_TILE_BYTES, to + t * ATTN_TILE_BYTES, ATTN_TILE_BYTES / 2u);
                bh_noc_async_write(from + 4u * ATTN_TILE_BYTES, to + some * ATTN_TILE_BYTES, ATTN_TILE_BYTES / 2u);
            }
        }
        bh_noc_writes_flushed();
        bh_cb_pop_front(ACB_PART, ATTN_PART_TILES);
    }
    bh_noc_write_barrier();
    for (uint32_t k = 0; k < numbers * pieces; ++k)
        bh_noc_semaphore_inc((gives->to[k] & ~0xFFFFFFFFULL) | bh_semaphore_addr(ASEM_PARTS), 1u);
}

void nn_attn_move_main(uint32_t risc) {
    bh_mover_init(risc);
    bh_mark(0u);
    BH_L1_PTR table = bh_l1(bh_get_common_arg_u32(0u));
    const uint32_t window = bh_get_common_arg_u32(1u), first = bh_me() * NN_EACH_IN;
    bh_invalidate_l1();
    const uint32_t runs = table[1];
    const attn_seat_t seat = attn_seat(bh_me(), runs);
    if (first < NN_COLUMNS)
        attn_move_send(table, first, NN_COLUMNS - first < NN_EACH_IN ? NN_COLUMNS - first : NN_EACH_IN);
    bh_mark(1u);
    if (seat.run < runs) {
        const past_run_t run = past_table_run(table, ATTN_MOST, seat.run);
        const uint32_t wide = ATTN_ACROSS / runs;
        const attn_homes_t homes = attn_homes_init(run.rows, wide * ATTN_DOWN);
        const attn_ends_t ends = attn_ends_init(&homes, wide * ATTN_DOWN);
        const attn_plan_t plan = attn_plan_init(run, runs, window, &ends);
        const attn_part_t me = attn_part_init(&plan, seat.core);
        const uint32_t results = deal_of(ends.deal, seat.core);
        if (me.more)
            attn_clear_l1(bh_cb_write_ptr(ACB_MORE) + ATTN_NUMBERS_MOST * ATTN_PART_TILES * bh_cb_page_bytes(ACB_MORE),
                          bh_cb_page_bytes(ACB_MORE));
        if (results)
            attn_clear_l1(bh_cb_write_ptr(ACB_PARTS) + ATTN_PARTS_MOST * bh_cb_page_bytes(ACB_PARTS),
                          bh_cb_page_bytes(ACB_PARTS));

        attn_gives_t gives;
        attn_move_serve(run, &homes, &ends, &plan, &me, seat.run, seat.core, window, &gives);
        if (!seat.core && !NN_BLOCK) {
            bh_invalidate_l1();
            past_put(run, 0u, bh_l1(bh_get_common_arg_u32(2u)), bh_get_common_arg_u32(3u), window,
                     bh_get_common_arg_u32(4u), bh_get_common_arg_u32(5u), 0u, ATTN_KV,
                     bh_cb_read_ptr(ACB_NEW), bh_cb_write_ptr(ACB_LINE), 32u);
        }
        if (me.works) {
            attn_move_pass(&homes, &ends, &plan, &me, &gives);
            bh_mark(7u);
        }
        if (results) {
            attn_until(bh_semaphore_addr(ASEM_PARTS), results * plan.first);
            bh_cb_push_back(ACB_PARTS, ATTN_PARTS_MOST + 1u);
            bh_mark(8u);
            attn_deliver(run, &homes, &ends, seat.core);
        }
    }
    bh_noc_write_barrier();
    bh_noc_atomic_barrier();
    bh_mark(9u);
}

// ---- nn_attn_compute_main ----
// Sigmoid(x, y) via 2^(factor*x) on MATH using PRG0..2 (powers_init).
static void sfpu_powers_init(void) {
    bh_sfp_program(BH_L_PRG0, bh_f32_to_u32(12582912.0f));
    bh_sfp_program(BH_L_PRG1, bh_f32_to_u32(0.70313643f));
    bh_sfp_program(BH_L_PRG2, bh_f32_to_u32(0.23832334f));
}

// Computes 2^L[r] in place for r = x, y using temps a, b, c, d.
static void sfpu_powers_two(uint32_t x, uint32_t y, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    bh_sfp_mad(BH_L_ONE, x, BH_L_PRG0, a, 0u);     // n = x + prg0
    bh_sfp_mad(BH_L_ONE, y, BH_L_PRG0, b, 0u);
    bh_sfp_mad(BH_L_ONE, BH_L_PRG0, a, c, BH_MAD_NEG_C);  // prg0 - n
    bh_sfp_mad(BH_L_ONE, BH_L_PRG0, b, d, BH_MAD_NEG_C);
    bh_sfp_mad(BH_L_ONE, x, c, x, 0u);             // f = x + (prg0 - n)
    bh_sfp_mad(BH_L_ONE, y, d, y, 0u);
    bh_sfp_mad(x, BH_L_PRG2, BH_L_PRG1, c, 0u);
    bh_sfp_mad(y, BH_L_PRG2, BH_L_PRG1, d, 0u);
    bh_sfp_mad(c, x, BH_L_ONE, c, 0u);             // p = (prg2*f + prg1)*f + 1
    bh_sfp_mad(d, y, BH_L_ONE, d, 0u);
    bh_sfp(BH_OPC_SFPSHFT, 23u, a, a, 5u);
    bh_sfp(BH_OPC_SFPSHFT, 23u, b, b, 5u);
    bh_sfp(BH_OPC_SFPIADD, 0u, a, c, 4u);
    bh_sfp(BH_OPC_SFPIADD, 0u, b, d, 4u);
    bh_sfp_mov(c, x);
    bh_sfp_mov(d, y);
}

static void sfpu_clamp_sym(uint32_t r, uint32_t limit_reg, uint32_t neg_reg) {
    bh_sfp_sort(r, limit_reg);  // limit_reg = max, r = min
    bh_sfp_sort(neg_reg, r);    // r = max(neg, r)
}

static void sfpu_sigmoids_pair(uint32_t x, uint32_t y) {
    bh_sfp_set(2u, bh_f32_to_u32(-1.4426950f));
    bh_sfp_mad(x, 2u, BH_L_ZERO, x, 0u);
    bh_sfp_mad(y, 2u, BH_L_ZERO, y, 0u);
    bh_sfp_set(3u, bh_f32_to_u32(120.0f));
    bh_sfp_set(4u, bh_f32_to_u32(-120.0f));
    sfpu_clamp_sym(x, 3u, 4u);
    bh_sfp_set(3u, bh_f32_to_u32(120.0f));
    bh_sfp_set(4u, bh_f32_to_u32(-120.0f));
    sfpu_clamp_sym(y, 3u, 4u);
    sfpu_powers_two(x, y, 2u, 3u, 4u, 5u);
    bh_sfp_set(2u, bh_f32_to_u32(1.0004f));
    bh_sfp_mad(x, 2u, BH_L_ONE, x, 0u);
    bh_sfp_mad(y, 2u, BH_L_ONE, y, 0u);
    bh_sfp(BH_OPC_SFPARECIP, 0u, x, 2u, 0u);
    bh_sfp(BH_OPC_SFPARECIP, 0u, y, 3u, 0u);
    bh_sfp_set(4u, 0x40000000u);  // 2.0f
    bh_sfp_mad(x, 2u, 4u, 5u, BH_MAD_NEG_A);
    bh_sfp_mad(2u, 5u, BH_L_ZERO, x, 0u);
    bh_sfp_mad(y, 3u, 4u, 5u, BH_MAD_NEG_A);
    bh_sfp_mad(3u, 5u, BH_L_ZERO, y, 0u);
}

static void attn_open_gates(uint32_t groups, uint32_t tiles) {
    if (!bh_is_math()) return;
    sfpu_powers_init();
    bh_sfpu_loaded = 0u;
    sfpu_begin_math();
    for (uint32_t g = 0; g < groups; ++g) {
        for (uint32_t t = 0; t < tiles; ++t) {
            sfp_base(line_at(t, g, 0u));
            for (uint32_t k = 0; k < 4u; k += 2u) {
                sfp_load_v(0u, line_at(0u, 0u, k));
                sfp_load_v(1u, line_at(0u, 0u, k + 1u));
                sfpu_sigmoids_pair(0u, 1u);
                sfp_store_v(0u, line_at(0u, 0u, k));
                sfp_store_v(1u, line_at(0u, 0u, k + 1u));
            }
        }
    }
    sfp_base(0u);
}

static void attn_divide_out(uint32_t groups, uint32_t tiles) {
    if (!bh_is_math()) return;
    sfpu_begin_math();
    for (uint32_t g = 0; g < groups; ++g) {
        sfp_base(line_at(0u, g, 0u));
        sfp_load_v(0u, line_at(tiles, 0u, 0u));
        sfp_load_v(1u, line_at(tiles, 0u, 1u));
        sfp_load_v(2u, line_at(tiles, 0u, 2u));
        sfp_load_v(3u, line_at(tiles, 0u, 3u));
        bh_sfp_mad(BH_L_ONE, 0u, 1u, 0u, 0u);
        bh_sfp_mad(BH_L_ONE, 2u, 3u, 2u, 0u);
        bh_sfp_mad(BH_L_ONE, 0u, 2u, 0u, 0u);
        sfpu_sum_row(0u, 1u);
        bh_sfp(BH_OPC_SFPARECIP, 0u, 0u, 1u, 0u);
        bh_sfp_set(3u, 0x40000000u);
        for (uint32_t i = 0; i < 2u; ++i) {
            bh_sfp_mad(0u, 1u, 3u, 2u, BH_MAD_NEG_A);
            bh_sfp_mad(1u, 2u, BH_L_ZERO, 1u, 0u);
        }
        for (uint32_t i = 0; i < 4u * tiles; ++i) {
            const uint32_t to = line_at(i / 4u, 0u, i % 4u);
            sfp_load_v(0u, to);
            bh_sfp_mad(0u, 1u, BH_L_ZERO, 0u, 0u);
            sfp_store_v(0u, to);
        }
    }
    sfp_base(0u);
}

static void attn_times_out(uint32_t groups, uint32_t tiles) {
    if (!bh_is_math()) return;
    sfpu_begin_math();
    for (uint32_t g = 0; g < groups; ++g) {
        sfp_base(line_at(0u, g, 0u));
        for (uint32_t i = 0; i < 4u * tiles; ++i) {
            const uint32_t to = line_at(i / 4u, 0u, i % 4u);
            sfp_load_v(0u, to);
            sfp_load_v(1u, 32u * tiles + to);
            bh_sfp_mad(0u, 1u, BH_L_ZERO, 0u, 0u);
            sfp_store_v(0u, to);
        }
    }
    sfp_base(0u);
}

// Masks causal / sliding window positions in Dst on PACK.
static void attn_hide_lanes(uint32_t lreg, int32_t first, int32_t limit, bool before, bool moves, uint32_t row_off) {
    // col = (vConstTileId & 14) + first - (moves ? (vConstTileId >> 4) : 0)
    bh_sfp_set(4u, 14u);
    bh_sfp_mov(ATTN_LREG_LANE, 5u);
    bh_sfp(ATTN_OPC_SFPAND, 0u, 4u, 5u, 0u);
    if (moves) {
        bh_sfp(BH_OPC_SFPSHFT, 0xFFCu, ATTN_LREG_LANE, 4u, 5u);  // >> 4
        bh_sfp(BH_OPC_SFPIADD, 0u, 5u, 4u, 6u);                  // L4 = L5 - L4 (Wait: c - d = col - row!)
        bh_sfp_mov(4u, 5u);
    }
    const int32_t adj = first - (int32_t)row_off - limit;
    bh_sfp(BH_OPC_SFPIADD, (uint32_t)adj & 0xFFFu, 5u, 5u, 5u);
    bh_sfp_if(5u, before ? ATTN_SFP_IF_LT0 : ATTN_SFP_IF_GE0);
    bh_sfp_mov(BH_L_ZERO, lreg);
    bh_sfp_endif();
}

static void attn_weigh(uint32_t n, uint32_t groups, uint32_t places, int32_t lowest, int32_t highest, bool grows) {
    if (!bh_is_pack()) return;
    if (groups > 4u) fast_powers_raise_fine(0u, 32u * n);
    else for (uint32_t t = 0; t < n; ++t) fast_powers_raise_fine(t, 16u);
    if (lowest + (int32_t)places <= 1 && highest >= (int32_t)(32u * n)) return;
    const bool four = places > 1u;
    for (uint32_t t = 0; t < n; ++t) {
        for (uint32_t g = 0; g < groups; ++g) {
            const int32_t r = (int32_t)((4u * g) & (places - 1u));
            const int32_t low = lowest + r - (int32_t)(32u * t);
            const int32_t high = highest + (grows ? r : 0) - (int32_t)(32u * t);
            const bool cut_low = low + 3 * (int32_t)four > 0, cut_high = high < 32;
            if (!cut_low && !cut_high) continue;
            for (uint32_t right = 0; right < 2u; ++right) {
                const uint32_t base_row = (bh_dest_half ? BH_DST_HALF_ROWS : 0u) +
                                          64u * t + 32u * (g / 4u) + 16u * right + 4u * (g % 4u);
                bh_tt(BH_TT_SETC16(BH_THREAD_MATH_DEST_BASE, base_row));
                bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));
                sfp_load_v(0u, 0u);
                sfp_load_v(1u, 1u);
                if (cut_low) {
                    attn_hide_lanes(0u, 16 * (int32_t)right, low, true, four, 0u);
                    attn_hide_lanes(1u, 16 * (int32_t)right, low, true, four, 1u);
                }
                if (cut_high) {
                    attn_hide_lanes(0u, 16 * (int32_t)right, high, false, four && grows, 0u);
                    attn_hide_lanes(1u, 16 * (int32_t)right, high, false, four && grows, 1u);
                }
                sfp_store_v(0u, 0u);
                sfp_store_v(1u, 1u);
            }
        }
    }
    sfp_base(0u);
}

static void attn_push_cb(uint32_t cb, uint32_t n, uint32_t dst) {
    bh_cb_reserve_back(cb, n);
    bh_tile_regs_wait();
    if (bh_is_pack()) attn_pack_to(cb, 0u, n, dst);
    bh_cb_push_back(cb, n);
}

static void attn_norm_block(uint32_t cb, uint32_t first, uint32_t groups, uint32_t scale_bits, uint32_t eps_bits) {
    bh_tile_regs_acquire();
    attn_copy_from(cb, first, 4u, 0u);
    attn_copy_from(ACB_FACTORS, 0u, 4u, 4u);
    if (bh_is_math()) attn_rotary_prepare(true, ROTARY_FACTORS, groups, scale_bits, eps_bits);
    bh_tile_regs_commit();
    attn_push_cb(ACB_NORMED, 4u, 0u);
    bh_tile_regs_release();
    bh_cb_wait_front(ACB_NORMED, 4u);
}

static void attn_finish_rows(uint32_t groups, bool turned, uint32_t scale_bits, uint32_t eps_bits) {
    if (!bh_is_math()) return;
    if (turned) attn_rotary_prepare(!NN_BLOCK, ROTARY_ANGLES, groups, scale_bits, eps_bits);
    else if (!NN_BLOCK) attn_rotary_prepare(!NN_BLOCK, ROTARY_NOTHING, groups, scale_bits, eps_bits);
}

static void attn_lead_compute(past_run_t run, bool turned, uint32_t eps_bits) {
    bh_cb_wait_front(ACB_K, 4u * ATTN_KV);
    bh_cb_wait_front(ACB_V, 4u * ATTN_KV);
    if (turned) bh_cb_wait_front(ACB_TURN, 4u);
    bh_mark(1u);
    bh_cb_reserve_back(ACB_NEW, 8u * ATTN_KV);
    const uint32_t one = bh_f32_to_u32(1.0f);
    for (uint32_t v = 0; v < ATTN_KV; ++v) {
        const uint32_t groups = attn_up(run.rows, 4u);
        if (NN_BLOCK) attn_norm_block(ACB_K, 4u * v, groups, one, eps_bits);
        bh_tile_regs_acquire();
        attn_copy_from(NN_BLOCK ? ACB_NORMED : ACB_K, NN_BLOCK ? 0u : 4u * v, 4u, 0u);
        if (turned) attn_copy_from(ACB_TURN, 0u, 4u, 4u);
        attn_finish_rows(groups, turned, one, eps_bits);
        bh_tile_regs_commit();
        bh_tile_regs_wait();
        if (bh_is_pack()) attn_pack_to(ACB_NEW, 8u * v, 4u, 0u);
        bh_tile_regs_release();
        if (NN_BLOCK) bh_cb_pop_front(ACB_NORMED, 4u);
        bh_tile_regs_acquire();
        attn_copy_from(ACB_V, 4u * v, 4u, 0u);
        bh_tile_regs_commit();
        bh_tile_regs_wait();
        if (bh_is_pack()) attn_pack_to(ACB_NEW, 8u * v + 4u, 4u, 0u);
        bh_tile_regs_release();
    }
    bh_cb_push_back(ACB_NEW, 8u * ATTN_KV);
    bh_mark(2u);
}

static void attn_prepare_compute(const attn_homes_t *homes, uint32_t core, bool turned,
                                 uint32_t scale_bits, uint32_t eps_bits) {
    const uint32_t mine = deal_of(homes->deal, core);
    if (turned) bh_cb_wait_front(ACB_TURN, 4u);
    bh_cb_wait_front(ACB_Q, 4u * mine);
    bh_mark(1u);
    for (uint32_t i = 0, n = core - 1u; i < mine; ++i, n += homes->deal.count) {
        const uint32_t groups = stack_groups(homes->stack, n % homes->tall);
        if (NN_BLOCK) attn_norm_block(ACB_Q, 4u * i, groups, scale_bits, eps_bits);
        bh_tile_regs_acquire();
        attn_copy_from(NN_BLOCK ? ACB_NORMED : ACB_Q, NN_BLOCK ? 0u : 4u * i, 4u, 0u);
        if (turned) attn_copy_from(ACB_TURN, 0u, 4u, 4u);
        attn_finish_rows(groups, turned, scale_bits, eps_bits);
        bh_tile_regs_commit();
        attn_push_cb(ACB_TURNED, 4u, 0u);
        bh_tile_regs_release();
        if (NN_BLOCK) bh_cb_pop_front(ACB_NORMED, 4u);
    }
    bh_mark(2u);
}

static void attn_gates_compute(const attn_homes_t *homes, const attn_ends_t *ends, uint32_t core) {
    const uint32_t tiles = deal_of(ends->deal, core) * ends->columns;
    bh_cb_wait_front(ACB_GATE, tiles);
    for (uint32_t t = 0; t < tiles; t += 4u) {
        const uint32_t n = tiles - t < 4u ? tiles - t : 4u;
        bh_tile_regs_acquire();
        attn_copy_from(ACB_GATE, t, n, 0u);
        attn_open_gates(stack_groups(homes->stack, 0u), n);
        bh_tile_regs_commit();
        attn_push_cb(ACB_OPEN, n, 0u);
        bh_tile_regs_release();
    }
}

typedef struct {
    uint32_t keys, values, stride, n;
    int32_t lowest, highest;
    bool grows;
} attn_look_t;

typedef struct {
    attn_look_t at;
    uint32_t sums;
    bool last, once, fresh;
} attn_open_t;

BH_INLINE uint32_t attn_tile_addr(uint32_t cb, uint32_t i) {
    return bh_tensix_addr(bh_cbs[cb].read + i * bh_cbs[cb].page_bytes);
}

static void attn_score(attn_stack_t stack, uint32_t query, uint32_t sums, uint32_t row, attn_look_t at, bool fresh) {
    attn_products_turned(true);
    bh_cb_reserve_back(ACB_WEIGHT, ATTN_BATCH);
    bh_tile_regs_acquire();
    if (bh_is_unpack()) {
        for (uint32_t k = 0; k < 4u; ++k)
            attn_left_times_right(attn_tile_addr(ACB_QUERY, query + k),
                                  at.keys + k * at.stride * (bh_cbs[ACB_OLD].page_bytes / 16u), at.n);
    }
    attn_products_multiply(true, 4u, at.n);
    half_regs_commit();
    bh_tile_regs_wait();
    if (bh_is_pack()) {
        attn_weigh(at.n, stack_groups(stack, row), 1u << stack.log, at.lowest, at.highest, at.grows);
        bh_tt(BH_TT_STALLWAIT(BH_STALL_PACK, BH_WAIT_SFPU));
        attn_packer(ACB_WEIGHT, false);
        for (uint32_t t = 0; t < at.n; ++t) bh_pack_tile_at(t, ACB_WEIGHT, t);
        attn_packer(ACB_SUM, !fresh);
        for (uint32_t t = 0; t < at.n; ++t) {
            bh_pack_tile_at(t, ACB_SUM, sums + 4u);
            if (fresh && t == 0u) attn_packer(ACB_SUM, true);
        }
    }
    half_regs_release();
    bh_cb_push_back(ACB_WEIGHT, ATTN_BATCH);
}

static void attn_gather(const attn_open_t *o) {
    bh_cb_wait_front(ACB_WEIGHT, ATTN_BATCH);
    attn_products_turned(false);
    bh_tile_regs_acquire();
    if (bh_is_unpack()) {
        const uint32_t step = bh_cbs[ACB_OLD].page_bytes / 16u;
        for (uint32_t k = 0; k < o->at.n; ++k)
            attn_left_times_right(attn_tile_addr(ACB_WEIGHT, k), o->at.values + 4u * k * step, 4u);
    }
    attn_products_multiply(true, o->at.n, 4u);
    half_regs_commit();
    bh_tile_regs_wait();
    if (bh_is_pack()) {
        const uint32_t dst_cb = o->once ? ACB_PART : ACB_SUM;
        attn_packer(dst_cb, !o->fresh);
        for (uint32_t t = 0; t < 4u; ++t) bh_pack_tile_at(t, dst_cb, o->sums + t);
    }
    half_regs_release();
    bh_cb_pop_front(ACB_WEIGHT, ATTN_BATCH);
    if (o->last) bh_cb_pop_front(ACB_OLD, 8u * ATTN_BATCH);
}

// Accumulates `n` slices from `cb` into Dst[0..tiles-1] using scratch tile `tiles + 1` (or `5`).
static void attn_add_parts(uint32_t cb, uint32_t tiles, uint32_t first, uint32_t step, uint32_t n, uint32_t scratch) {
    if (!n) return;
    bh_copy_init(cb);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t t = 0; t < tiles; ++t) {
            bh_copy_tile(cb, tiles * (first + i * step) + t, scratch);
            bh_sfpu_add_tile(t, scratch, t);
        }
    }
}

static void attn_member_compute(past_run_t run, const attn_plan_t *p, const attn_part_t *me, uint32_t window) {
    const uint32_t numbers = plan_numbers(p);
    const bool once = numbers <= 2u && attn_up(me->to - me->from, ATTN_BATCH) + me->newest == 1u && !me->more;
    bh_cb_reserve_back(ACB_SUM, ATTN_PART_TILES * numbers);
    if (once) bh_cb_reserve_back(ACB_PART, ATTN_PART_TILES * numbers);
    bh_cb_wait_front(ACB_QUERY, 4u * numbers);
    bh_mark(3u);
    attn_halves(true);
    sfpu_init_pack();
    attn_products_begin(ACB_QUERY, ACB_OLD);
    fast_powers_constants(true, bh_f32_to_u32(1.0f));
    fast_powers_record(true);

    attn_open_t open = {0};
    bool any = false;
    uint32_t taken = 0u, kept = 0u;
    const uint32_t tile_step = bh_is_math() ? 0u : bh_cbs[ACB_OLD].page_bytes / 16u;
    for (uint32_t h = 0; h < p->every; ++h) {
        bool fresh = true;
        for (uint32_t t = me->from; t < me->to; t += ATTN_BATCH, ++taken) {
            const uint32_t n = me->to - t < ATTN_BATCH ? me->to - t : ATTN_BATCH;
            uint32_t first = 0u;
            if (bh_is_unpack())
                first = bh_tensix_addr(bh_cbs[ACB_OLD].start + (taken % ATTN_ROOM) * 8u * ATTN_BATCH * bh_cbs[ACB_OLD].page_bytes);
            bh_cb_wait_front(ACB_OLD, 8u * ATTN_BATCH * (++kept));
            const attn_look_t at = {
                first, first + 4u * ATTN_BATCH * tile_step, ATTN_BATCH, n,
                window ? (int32_t)(run.start + 1u - window - 32u * t) : -(1 << 20),
                (int32_t)(run.start - 32u * t), false
            };
            for (uint32_t s = 0; s < p->each; ++s) {
                const uint32_t num = h * p->each + s;
                attn_score(p->stack, 4u * num, ATTN_PART_TILES * num, me->row + s, at, fresh);
                if (any) {
                    attn_gather(&open);
                    kept -= open.last;
                }
                open = (attn_open_t){at, ATTN_PART_TILES * num, s + 1u == p->each, once, fresh};
                any = true;
            }
            fresh = false;
        }
        if (me->newest) {
            bh_cb_wait_front(ACB_NEW, 8u * ATTN_KV);
            const uint32_t first = bh_is_unpack() ? attn_tile_addr(ACB_NEW, 8u * h) : 0u;
            const attn_look_t at = {
                first, first + 4u * tile_step, 1u, 1u,
                -(1 << 20), NN_BLOCK ? (int32_t)run.rows : 1, !NN_BLOCK
            };
            for (uint32_t s = 0; s < p->each; ++s) {
                const uint32_t num = h * p->each + s;
                attn_score(p->stack, 4u * num, ATTN_PART_TILES * num, me->row + s, at, fresh);
                if (any) {
                    attn_gather(&open);
                    kept -= open.last;
                }
                open = (attn_open_t){at, ATTN_PART_TILES * num, false, once, fresh};
                any = true;
            }
        }
    }
    if (any) attn_gather(&open);
    if (bh_is_pack()) attn_packer(ACB_SUM, false);
    fast_powers_end();
    attn_halves(false);
    bh_cb_push_back(ACB_SUM, ATTN_PART_TILES * numbers);
    bh_mark(4u);
    bh_cb_wait_front(ACB_SUM, ATTN_PART_TILES * numbers);
    if (me->more) bh_cb_wait_front(ACB_MORE, ATTN_PART_TILES * ATTN_NUMBERS_MOST + 1u);
    for (uint32_t i = 0; i < numbers; ++i) {
        bh_tile_regs_acquire();
        if (once) {
            attn_copy_from(ACB_SUM, ATTN_PART_TILES * i + 4u, 1u, 0u);
            bh_tile_regs_commit();
            bh_tile_regs_wait();
            if (bh_is_pack()) attn_pack_to(ACB_PART, 4u, 1u, 0u);
            bh_cb_push_back(ACB_PART, ATTN_PART_TILES);
            bh_tile_regs_release();
            continue;
        }
        attn_copy_from(ACB_SUM, ATTN_PART_TILES * i, ATTN_PART_TILES, 0u);
        attn_add_parts(ACB_MORE, ATTN_PART_TILES, i, numbers, me->more, ATTN_PART_TILES);
        bh_tile_regs_commit();
        attn_push_cb(ACB_PART, ATTN_PART_TILES, 0u);
        bh_tile_regs_release();
    }
    bh_mark(5u);
}

static void attn_finish_compute(const attn_plan_t *p, const attn_homes_t *homes, const attn_ends_t *ends, uint32_t core) {
    const uint32_t mine = deal_of(ends->deal, core), tiles = ends->columns;
    bh_cb_wait_front(ACB_PARTS, ATTN_PARTS_MOST + 1u);
    if (NN_GATED) bh_cb_wait_front(ACB_OPEN, tiles * mine);
    bh_mark(6u);
    for (uint32_t i = 0; i < mine; ++i) {
        const uint32_t groups = stack_groups(homes->stack, ends_stacked(ends, deal_piece(ends->deal, core, i)) % homes->tall);
        bh_tile_regs_acquire();
        attn_add_parts(ACB_PARTS, tiles + 1u, i * p->first, 1u, p->first, tiles + 1u);
        attn_divide_out(groups, tiles);
        if (NN_GATED) {
            attn_copy_from(ACB_OPEN, i * tiles, tiles, tiles);
            attn_times_out(groups, tiles);
        }
        bh_tile_regs_commit();
        attn_push_cb(ACB_OUT, tiles, 0u);
        bh_tile_regs_release();
    }
}

void nn_attn_compute_main(uint32_t risc) {
    bh_compute_init(risc);
    bh_mark(0u);
    BH_L1_PTR table = bh_l1(bh_get_common_arg_u32(0u));
    const uint32_t window = bh_get_common_arg_u32(1u);
    const bool turned = bh_get_common_arg_u32(2u) != 0u;
    const uint32_t scale_bits = bh_get_common_arg_u32(3u), eps_bits = bh_get_common_arg_u32(4u);
    bh_invalidate_l1();
    const uint32_t runs = table[1];
    const attn_seat_t seat = attn_seat(attn_grid_me(), runs);
    if (seat.run >= runs) return;
    const past_run_t run = past_table_run(table, ATTN_MOST, seat.run);
    const attn_homes_t homes = attn_homes_init(run.rows, (ATTN_ACROSS / runs) * ATTN_DOWN);
    const attn_ends_t ends = attn_ends_init(&homes, (ATTN_ACROSS / runs) * ATTN_DOWN);
    const uint32_t core = seat.core;
    bh_compute_hw_startup(ACB_QUERY, ACB_OLD, ACB_WEIGHT);
    if (!core || deal_of(homes.deal, core)) {
        if (NN_BLOCK) bh_cb_wait_front(ACB_FACTORS, 4u);
        if (!core) {
            attn_lead_compute(run, turned, eps_bits);
            return;
        }
        attn_prepare_compute(&homes, core, turned, scale_bits, eps_bits);
    }
    if (NN_GATED && deal_of(ends.deal, core)) attn_gates_compute(&homes, &ends, core);
    const attn_plan_t plan = attn_plan_init(run, runs, window, &ends);
    const attn_part_t me = attn_part_init(&plan, core);
    if (me.works) attn_member_compute(run, &plan, &me, window);
    if (deal_of(ends.deal, core)) attn_finish_compute(&plan, &homes, &ends, core);
    bh_mark(9u);
}

// ================================================================================================
// 2. Chunked Long-Run Attention (nn_attn_long.hpp, nn_attn_long_move/cast/compute.cpp)
// ================================================================================================
enum {
    LONG_HEADS = NN_HEADS,
    LONG_KV = NN_KV,
    LONG_SHARE = NN_HEADS / NN_KV,
    LONG_TALL = NN_TALL,
    LONG_PART = NN_WIDE * (NN_DOWN / NN_KV),
    LONG_WORKERS = LONG_PART - 1,
    LONG_BATCH = 16,
    LONG_PLACES = 3,
    LONG_TOGETHER = 4,
    LONG_WINDOW = NN_WINDOW / 32,
    LONG_SUMS = 5,
    LONG_WAYS_MOST = 4,
    LONG_AHEAD = 8,
    LONG_TURNS_AHEAD = 2,
    LONG_BFP8 = 1088,
    LONG_FP32 = 4096,
    LONG_OF_X = NN_BYTES_X
};

enum {
    LCB_QUERY = 0, LCB_OLD = 1, LCB_WEIGHT = 2, LCB_SUM = 3, LCB_READY = 4,
    LCB_X = 5, LCB_GATE = 6, LCB_TURN = 7, LCB_NORMED = 8, LCB_SHARE = 9,
    LCB_SHARES = 10, LCB_OUT = 16
};

enum { LSEM_THERE = 0, LSEM_FREE = 1, LSEM_SHARES = 4 };

typedef struct {
    uint32_t slot, start, tiles, from, seen, batches;
} long_chunk_t;

static long_chunk_t long_chunk_init(uint32_t table) {
    BH_L1_PTR w = bh_l1(table);
    long_chunk_t c;
    c.slot = w[2];
    c.start = w[3] / 32u;
    c.tiles = attn_up(w[0], 32u);
    c.from = (LONG_WINDOW != 0u) && c.start > LONG_WINDOW ? c.start - LONG_WINDOW : 0u;
    c.seen = c.start + c.tiles - c.from;
    c.batches = attn_up(c.seen, LONG_BATCH);
    return c;
}
BH_INLINE bool chunk_cut(const long_chunk_t *c, uint32_t t) { return (LONG_WINDOW != 0u) && c->start + t >= LONG_WINDOW; }
BH_INLINE uint32_t chunk_first(const long_chunk_t *c, uint32_t t) {
    return chunk_cut(c, t) ? c->start + t - LONG_WINDOW - c->from : 0u;
}
BH_INLINE uint32_t chunk_own(const long_chunk_t *c, uint32_t t) { return c->start + t - c->from; }

typedef struct {
    uint32_t round, units, ways;
} long_last_t;

static long_last_t long_last_init(const long_chunk_t *c) {
    long_last_t l;
    l.round = attn_up(LONG_SHARE * c->tiles, LONG_WORKERS) - 1u;
    l.units = LONG_SHARE * c->tiles - l.round * LONG_WORKERS;
    l.ways = LONG_WORKERS / l.units;
    const uint32_t batches = (chunk_own(c, 0u) - chunk_first(c, 0u)) / LONG_BATCH + 1u;
    if (l.ways > LONG_WAYS_MOST) l.ways = LONG_WAYS_MOST;
    if (l.ways > batches) l.ways = batches;
    return l;
}
BH_INLINE uint32_t last_busy(long_last_t l) { return l.round ? LONG_WORKERS : l.units * l.ways; }
BH_INLINE uint32_t last_place(long_last_t l, uint32_t w) { return l.round % 2u ? LONG_WORKERS - 1u - w : w; }

typedef struct {
    uint32_t worker, tiles, count, turn, ways, hand, dealt;
    long_last_t last;
} long_units_t;

static long_units_t long_units_init(uint32_t worker, const long_chunk_t *c) {
    long_units_t u = {0};
    u.worker = worker;
    u.tiles = c->tiles;
    u.last = long_last_init(c);
    u.count = u.last.round;
    u.ways = 1u;
    const uint32_t place = last_place(u.last, worker);
    if (place < u.last.units * u.last.ways) {
        ++u.count;
        u.turn = place / u.last.units;
        u.ways = u.last.ways;
    }
    if (NN_TURNED) {
        for (u.hand = 2u; u.hand; --u.hand) {
            u.dealt = (u.last.round >> u.hand & ~1u) << u.hand;
            if (u.dealt) break;
        }
    }
    return u;
}

BH_INLINE uint32_t units_number(const long_units_t *u, uint32_t i) {
    if (i < u->dealt) {
        const uint32_t round = i >> u->hand;
        return ((round * LONG_WORKERS + (round % 2u ? LONG_WORKERS - 1u - u->worker : u->worker)) << u->hand) +
               (i & ((1u << u->hand) - 1u));
    }
    return i * LONG_WORKERS + (i == u->last.round ? last_place(u->last, u->worker) % u->last.units
                                                  : (i % 2u ? LONG_WORKERS - 1u - u->worker : u->worker));
}
BH_INLINE uint32_t units_owner(const long_units_t *u) {
    return last_place(u->last, last_place(u->last, u->worker) % u->last.units);
}
BH_INLINE bool units_sees(const long_units_t *u, uint32_t idx, uint32_t b) { return idx || b % u->ways == u->turn; }
BH_INLINE uint32_t units_head(const long_units_t *u, uint32_t idx) { return units_number(u, u->count - 1u - idx) % LONG_SHARE; }
BH_INLINE uint32_t units_row(const long_units_t *u, uint32_t idx) { return u->tiles - 1u - units_number(u, u->count - 1u - idx) / LONG_SHARE; }
BH_INLINE bool units_again(const long_units_t *u, uint32_t idx) {
    return idx && idx < u->count && units_row(u, idx) == units_row(u, idx - 1u);
}

void nn_attn_long_move_main(uint32_t risc) {
    bh_mover_init(risc);
    bh_mark(0u);
    bh_invalidate_l1();
    const long_chunk_t c = long_chunk_init(bh_get_common_arg_u32(0u));
    const uint32_t v = bh_me() / LONG_PART, core = bh_me() % LONG_PART;
    if (v >= LONG_KV) return;
    if (!core) {
        BH_L1_PTR pages = bh_l1(bh_get_common_arg_u32(1u));
        const uint32_t wide = bh_get_common_arg_u32(2u), keys = bh_get_common_arg_u32(3u), values = bh_get_common_arg_u32(4u);
        for (uint32_t t = 0; t < c.seen; t += LONG_BATCH) {
            bh_cb_reserve_back(LCB_OLD, 8u * LONG_BATCH);
            const uint32_t to = bh_cb_write_ptr(LCB_OLD);
            for (uint32_t b = 0; b < LONG_BATCH && t + b < c.seen; ++b) {
                const uint32_t page = past_cache_tile(pages, wide, LONG_WINDOW, LONG_KV, c.slot, v, c.from + t + b);
                for (uint32_t i = 0; i < 4u; ++i) {
                    bh_noc_async_read(attn_dram_page(keys, PAST_BFP8_BYTES, page + i, 0u),
                                      to + (i * LONG_BATCH + b) * PAST_BFP8_BYTES, PAST_BFP8_BYTES);
                    bh_noc_async_read(attn_dram_page(values, PAST_BFP8_BYTES, page + i, 0u),
                                      to + (4u * LONG_BATCH + 4u * b + i) * PAST_BFP8_BYTES, PAST_BFP8_BYTES);
                }
            }
            bh_noc_read_barrier();
            bh_cb_push_back(LCB_OLD, 8u * LONG_BATCH);
        }
    } else {
        const long_units_t units = long_units_init(core - 1u, &c);
        if (!units.count) {
            bh_mark(1u);
            return;
        }
        const uint32_t head = v * LONG_SHARE, first = v * LONG_PART + 1u;
        const uint32_t x = bh_get_common_arg_u32(5u), gates = bh_get_common_arg_u32(6u), out = bh_get_common_arg_u32(7u);
        const uint32_t begin = units.turn ? 1u : 0u;
        for (uint32_t u = begin; u <= units.count; ++u) {
            if (u < units.count) {
                bh_cb_reserve_back(LCB_GATE, 4u);
                const uint32_t to = bh_cb_write_ptr(LCB_GATE);
                const uint32_t from = units_row(&units, u) * NN_COLUMNS + gates + 4u * (head + units_head(&units, u));
                for (uint32_t t = 0; t < 4u; ++t)
                    bh_noc_async_read(attn_dram_page(x, LONG_OF_X, from + t, 0u), to + t * LONG_OF_X, LONG_OF_X);
                bh_noc_read_barrier();
                bh_cb_push_back(LCB_GATE, 4u);
            }
            if (u == begin) {
                const uint32_t bytes = LONG_SUMS * LONG_FP32;
                if (units.turn) {
                    bh_cb_wait_front(LCB_SHARE, 1u);
                    bh_noc_async_write(bh_cb_write_ptr(LCB_SUM),
                                       bh_core_addr(first + units_owner(&units),
                                                    bh_cb_write_ptr(LCB_SHARES) + (units.turn - 1u) * bytes),
                                       bytes);
                    bh_tell(first + units_owner(&units), bh_semaphore_addr(LSEM_SHARES), 1u);
                } else if (units.ways > 1u) {
                    attn_until(bh_semaphore_addr(LSEM_SHARES), units.ways - 1u);
                    bh_cb_push_back(LCB_SHARES, LONG_SUMS * (LONG_WAYS_MOST - 1u));
                }
                continue;
            }
            bh_cb_wait_front(LCB_OUT, 4u);
            const uint32_t from = bh_cb_read_ptr(LCB_OUT);
            const uint32_t to = 4u * (units_row(&units, u - 1u) * LONG_HEADS + head + units_head(&units, u - 1u));
            for (uint32_t t = 0; t < 4u; ++t)
                bh_noc_async_write(from + t * LONG_BFP8, attn_dram_page(out, LONG_BFP8, to + t, 0u), LONG_BFP8);
            bh_noc_writes_flushed();
            bh_cb_pop_front(LCB_OUT, 4u);
        }
        bh_noc_write_barrier();
        bh_noc_atomic_barrier();
    }
    bh_mark(1u);
}

void nn_attn_long_cast_main(uint32_t risc) {
    bh_mover_init(risc);
    bh_mark(0u);
    bh_invalidate_l1();
    const long_chunk_t c = long_chunk_init(bh_get_common_arg_u32(0u));
    const uint32_t me = bh_me(), v = me / LONG_PART, core = me % LONG_PART;
    if (v >= LONG_KV) return;
    if (!core) {
        const uint32_t bytes = 8u * LONG_BATCH * PAST_BFP8_BYTES, there = bh_semaphore_addr(LSEM_THERE);
        const uint32_t busy = last_busy(long_last_init(&c));
        for (uint32_t j = 0; j < c.batches; ++j) {
            bh_cb_wait_front(LCB_OLD, 8u * LONG_BATCH);
            attn_until(bh_semaphore_addr(LSEM_FREE + j % LONG_PLACES), (j / LONG_PLACES) * busy);
            const uint32_t from = bh_cb_read_ptr(LCB_OLD);
            bh_mcast_write(from, bh_mcast_over(me, me + LONG_PART - 1u, from), bytes, LONG_PART - 1u);
            bh_tell_all(me, me + LONG_PART - 1u, there, j + 1u, LONG_PART - 1u);
            bh_cb_pop_front(LCB_OLD, 8u * LONG_BATCH);
        }
        bh_noc_write_barrier();
    } else {
        const long_units_t units = long_units_init(core - 1u, &c);
        if (!units.count) {
            bh_mark(1u);
            return;
        }
        const uint32_t source = v * LONG_PART, head = v * LONG_SHARE;
        BH_L1_PTR there = bh_l1(bh_semaphore_addr(LSEM_THERE));
        const uint32_t x = bh_get_common_arg_u32(1u), queries = bh_get_common_arg_u32(2u);
        const uint32_t angles = NN_TURNED ? bh_get_common_arg_u32(3u) : 0u;
        const uint32_t to_x = bh_cb_write_ptr(LCB_X), to_turn = NN_TURNED ? bh_cb_write_ptr(LCB_TURN) : 0u;
        uint32_t come = 0u, gone = 0u, asked = 0u, read = 0u, rows_asked = 0u, rows_read = 0u;
        const uint32_t noc = bh_noc_index();
        while (gone < c.batches || read < units.count) {
            bh_invalidate_l1();
            if (come < *there) {
                bh_cb_push_back(LCB_OLD, 8u * LONG_BATCH);
                ++come;
            }
            if (gone < come && bh_cb_pages_free(LCB_OLD) >= (LONG_PLACES - (come - gone) + 1u) * 8u * LONG_BATCH) {
                if (gone + LONG_PLACES < c.batches)
                    bh_raise(source, bh_semaphore_addr(LSEM_FREE + gone % LONG_PLACES), 1u);
                ++gone;
            }
            if (read < asked && bh_noc_status(noc, BH_NIU_RD_RESP_RECEIVED) == bh_noc_counts[noc].reads) {
                bh_invalidate_l1();
                if (rows_read < rows_asked) bh_cb_push_back(LCB_TURN, 4u * (rows_asked - rows_read));
                bh_cb_push_back(LCB_X, 4u * (asked - read));
                read = asked;
                rows_read = rows_asked;
            }
            if (read < asked) continue;
            for (; asked < units.count && bh_cb_pages_free(LCB_X) >= 4u * (asked - read + 1u); ++asked) {
                const uint32_t row = units_row(&units, asked), from = row * NN_COLUMNS + queries + 4u * (head + units_head(&units, asked));
                if (NN_TURNED && !units_again(&units, asked)) {
                    if (bh_cb_pages_free(LCB_TURN) < 4u * (rows_asked - rows_read + 1u)) break;
                    const uint32_t to = to_turn + 4u * (rows_asked % LONG_TURNS_AHEAD) * LONG_FP32;
                    for (uint32_t t = 0; t < 4u; ++t)
                        bh_noc_async_read(attn_l1_page(angles, LONG_FP32, 4u * row + t, 0u), to + t * LONG_FP32, LONG_FP32);
                    ++rows_asked;
                }
                for (uint32_t t = 0; t < 4u; ++t)
                    bh_noc_async_read(attn_dram_page(x, LONG_OF_X, from + t, 0u),
                                      to_x + (4u * (asked % LONG_AHEAD) + t) * LONG_OF_X, LONG_OF_X);
            }
        }
        bh_noc_atomic_barrier();
    }
    bh_mark(1u);
}

// ---- nn_attn_long_compute_main ----
typedef struct {
    uint32_t batch, unit, from, to;
    int32_t own, oldest;
    bool fresh;
} long_look_t;

static void long_hide(uint32_t t, bool behind) {
    if (!bh_is_pack()) return;
    sfpu_begin_pack(t);
    // diagonal = (vConstTileId & 14) - (vConstTileId >> 4)
    bh_sfp_set(1u, 14u);
    bh_sfp_mov(ATTN_LREG_LANE, 2u);
    bh_sfp(ATTN_OPC_SFPAND, 0u, 1u, 2u, 0u);
    bh_sfp(BH_OPC_SFPSHFT, 0xFFCu, ATTN_LREG_LANE, 3u, 5u);
    bh_sfp(BH_OPC_SFPIADD, 0u, 2u, 3u, 6u);  // L3 = col - row
    for (uint32_t g = 0; g < 8u; ++g) {
        for (uint32_t k = 0; k < 4u; ++k) {
            const int32_t after = 4 * (int32_t)g - 16 * (int32_t)(k / 2u) - (int32_t)(k % 2u);
            // If behind: zero where diag > after (i.e. after - diag < 0 -> diag - after - 1 >= 0).
            // Else: zero where diag <= after (i.e. diag - after - 1 < 0).
            bh_sfp_mov(3u, 4u);
            bh_sfp(BH_OPC_SFPIADD, (uint32_t)(-after - 1) & 0xFFFu, 4u, 4u, 5u);
            bh_sfp_if(4u, behind ? ATTN_SFP_IF_GE0 : ATTN_SFP_IF_LT0);
            sfp_store_v(BH_L_ZERO, line_at(0u, g, k));
            bh_sfp_endif();
        }
    }
    sfp_base(0u);
    fast_powers_record(false);
}

static void long_add_up(uint32_t n) {
    if (!bh_is_pack()) return;
    sfpu_begin_pack(0u);
    for (uint32_t t = 0; t < n; ++t) {
        for (uint32_t g = 0; g < LINE_GROUPS; ++g) {
            sfp_base(line_at(t, g, 0u));
            sfp_load_v(0u, line_at(0u, 0u, 0u));
            sfp_load_v(1u, line_at(0u, 0u, 1u));
            sfp_load_v(2u, line_at(0u, 0u, 2u));
            sfp_load_v(3u, line_at(0u, 0u, 3u));
            bh_sfp_mad(BH_L_ONE, 0u, 1u, 0u, 0u);
            bh_sfp_mad(BH_L_ONE, 2u, 3u, 2u, 0u);
            bh_sfp_mad(BH_L_ONE, 0u, 2u, 0u, 0u);
            sfpu_sum_row(0u, 1u);
            for (uint32_t k = 0; k < 4u; ++k) sfp_store_v(0u, line_at(0u, 0u, k));
        }
    }
    sfp_base(0u);
}

static void long_divide_init(void) {
    if (!bh_is_pack()) return;
    fast_powers_constants(false, bh_f32_to_u32(-1.4426950f));
    bh_sfp_program(BH_L_PRG2, bh_f32_to_u32(64000.0f));
}

static void long_divide_pack(void) {
    if (!bh_is_pack()) return;
    sfpu_begin_pack(0u);
    for (uint32_t g = 0; g < LINE_GROUPS; ++g) {
        sfp_base(line_at(0u, g, 0u));
        sfp_load_v(5u, line_at(1u, 0u, 0u));  // sum
        for (uint32_t k = 0; k < 4u; k += 2u) {
            sfp_load_v(0u, line_at(2u, 0u, k));
            sfp_load_v(1u, line_at(2u, 0u, k + 1u));
            bh_sfp_mad(0u, BH_L_PRG0, BH_L_PRG1, 0u, 0u);
            bh_sfp_mad(1u, BH_L_PRG0, BH_L_PRG1, 1u, 0u);
            bh_sfp_mov(BH_L_PRG2, 2u);
            bh_sfp_sort(0u, 2u);  // x = min(x, 64000)
            bh_sfp_mov(BH_L_PRG2, 2u);
            bh_sfp_sort(1u, 2u);
            bh_sfp_mov(BH_L_ZERO, 2u);
            bh_sfp_sort(2u, 0u);  // x = max(x, 0)
            bh_sfp_mov(BH_L_ZERO, 2u);
            bh_sfp_sort(2u, 1u);
            bh_tt(BH_TT(BH_OPC_SFPSTOCHRND, BH_L_ZERO << 12 | 0u << 8 | 0u << 4 | FP_SFPSTOCHRND_U16));
            bh_tt(BH_TT(BH_OPC_SFPSTOCHRND, BH_L_ZERO << 12 | 1u << 8 | 1u << 4 | FP_SFPSTOCHRND_U16));
            bh_sfp(BH_OPC_SFPSHFT, 15u, 0u, 0u, 5u);
            bh_sfp(BH_OPC_SFPSHFT, 15u, 1u, 1u, 5u);
            bh_sfp_mad(0u, 5u, 5u, 0u, 0u);
            bh_sfp_mad(1u, 5u, 5u, 1u, 0u);
            bh_sfp(BH_OPC_SFPARECIP, 0u, 0u, 0u, 0u);
            bh_sfp(BH_OPC_SFPARECIP, 0u, 1u, 1u, 0u);
            sfp_load_v(2u, line_at(0u, 0u, k));
            sfp_load_v(3u, line_at(0u, 0u, k + 1u));
            bh_sfp_mad(2u, 0u, BH_L_ZERO, 0u, 0u);
            bh_sfp_mad(3u, 1u, BH_L_ZERO, 1u, 0u);
            sfp_store_v(0u, line_at(0u, 0u, k));
            sfp_store_v(1u, line_at(0u, 0u, k + 1u));
        }
    }
    sfp_base(0u);
}

static void long_turn_pack(void) {
    if (!bh_is_pack()) return;
    sfpu_begin_pack(0u);
    for (uint32_t g = 0; g < LINE_GROUPS; ++g) {
        sfp_base(line_at(0u, g, 0u));
        for (uint32_t k = 0; k < 4u; ++k) {
            sfp_load_v(0u, line_at(0u, 0u, k));
            sfp_load_v(1u, line_at(1u, 0u, k));
            sfp_load_v(2u, line_at(2u, 0u, k));
            sfp_load_v(3u, line_at(3u, 0u, k));
            bh_sfp_mad(1u, 3u, BH_L_ZERO, 4u, BH_MAD_NEG_A);
            bh_sfp_mad(0u, 2u, 4u, 4u, 0u);
            sfp_store_v(4u, line_at(0u, 0u, k));
            bh_sfp_mad(1u, 2u, BH_L_ZERO, 4u, 0u);
            bh_sfp_mad(0u, 3u, 4u, 4u, 0u);
            sfp_store_v(4u, line_at(1u, 0u, k));
        }
    }
    sfp_base(0u);
}

typedef struct {
    uint32_t copied;
    uint32_t scale_bits, eps_bits;
} long_state_t;

static void long_copy(long_state_t *st, uint32_t cb, uint32_t from, uint32_t to) {
    if (cb != st->copied) {
        bh_reconfig_srca(cb);
        bh_copy_init(cb);
        st->copied = cb;
    }
    bh_copy_tile(cb, from, to);
}

static void long_again(long_state_t *st) {
    fast_powers_constants(false, st->scale_bits);
    fast_powers_record(false);
    bh_reconfig_srca(LCB_OLD);
    attn_products_begin(LCB_QUERY, LCB_OLD);
    st->copied = ~0u;
}

static void long_settle(void) {
    bh_cb_reserve_back(LCB_READY, 1u);
    bh_cb_push_back(LCB_READY, 1u);
    bh_cb_wait_front(LCB_READY, 1u);
    bh_cb_pop_front(LCB_READY, 1u);
}

static void long_norm(long_state_t *st) {
    const uint32_t to = NN_TURNED ? LCB_NORMED : LCB_QUERY;
    bh_cb_wait_front(LCB_X, 4u);
    bh_tile_regs_acquire();
    for (uint32_t t = 0; t < 4u; ++t) long_copy(st, LCB_X, t, t);
    half_regs_commit();
    bh_cb_pop_front(LCB_X, 4u);
    bh_cb_reserve_back(to, 4u);
    bh_tile_regs_wait();
    if (bh_is_pack()) {
        attn_rotary_prepare(true, ROTARY_NOTHING, LINE_GROUPS, bh_f32_to_u32(1.0f), st->eps_bits);
        bh_tt(BH_TT_STALLWAIT(BH_STALL_PACK, BH_WAIT_SFPU));
        attn_packer(to, false);
        for (uint32_t t = 0; t < 4u; ++t) bh_pack_tile_at(t, to, t);
    }
    half_regs_release();
    bh_cb_push_back(to, 4u);
}

static void long_turn_unit(long_state_t *st, bool stay) {
    bh_cb_wait_front(LCB_NORMED, 4u);
    bh_cb_wait_front(LCB_TURN, 4u);
    bh_cb_reserve_back(LCB_QUERY, 4u);
    for (uint32_t h = 0; h < 2u; ++h) {
        bh_tile_regs_acquire();
        for (uint32_t half = 0; half < 2u; ++half) long_copy(st, LCB_NORMED, 2u * half + h, half);
        for (uint32_t sin = 0; sin < 2u; ++sin) bh_copy_tile(LCB_TURN, 2u * sin + h, 2u + sin);
        half_regs_commit();
        bh_tile_regs_wait();
        if (bh_is_pack()) {
            long_turn_pack();
            bh_tt(BH_TT_STALLWAIT(BH_STALL_PACK, BH_WAIT_SFPU));
            attn_packer(LCB_QUERY, false);
            for (uint32_t half = 0; half < 2u; ++half) bh_pack_tile_at(half, LCB_QUERY, 2u * half + h);
        }
        half_regs_release();
    }
    bh_cb_pop_front(LCB_NORMED, 4u);
    if (!stay) bh_cb_pop_front(LCB_TURN, 4u);
    bh_cb_push_back(LCB_QUERY, 4u);
}

static void long_prepare(long_state_t *st, const long_units_t *units, uint32_t first, uint32_t some) {
    for (uint32_t normed = 0u, turned = 0u; normed < some || turned < some;) {
        if (!NN_TURNED || (normed < some && normed < turned + 2u)) {
            long_norm(st);
            ++normed;
            if (!NN_TURNED) ++turned;
        } else {
            ++turned;
            long_turn_unit(st, units_again(units, first + turned));
        }
    }
    long_again(st);
}

static void long_score(long_look_t look, uint32_t batches_addr, bool adds) {
    attn_products_turned(true);
    bh_cb_wait_front(LCB_QUERY, 4u * look.unit + 4u);
    bh_cb_reserve_back(LCB_WEIGHT, LONG_BATCH);
    bool fresh = look.fresh;
    if (adds && bh_is_pack()) attn_packer(LCB_WEIGHT, false);
    const uint32_t batch_step = bh_is_unpack() ? bh_cbs[LCB_OLD].page_bytes / 16u : 0u;
    for (uint32_t b = look.from / LONG_TOGETHER * LONG_TOGETHER; b < look.to; b += LONG_TOGETHER) {
        bh_tile_regs_acquire();
        if (bh_is_unpack()) {
            for (uint32_t k = 0; k < 4u; ++k)
                attn_left_times_right(attn_tile_addr(LCB_QUERY, 4u * look.unit + k),
                                      batches_addr + ((look.batch % LONG_PLACES) * 8u * LONG_BATCH + b + k * LONG_BATCH) * batch_step,
                                      4u);
        }
        attn_products_multiply(!NN_LOOSE_KEYS, 4u, 4u);
        half_regs_commit();
        bh_tile_regs_wait();
        const uint32_t from = b < look.from ? look.from - b : 0u;
        const uint32_t to = look.to - b < LONG_TOGETHER ? look.to - b : LONG_TOGETHER;
        if (bh_is_pack()) {
            fast_powers_raise(from, to - from);
            if (look.own >= (int32_t)(b + from) && look.own < (int32_t)(b + to)) long_hide((uint32_t)(look.own - (int32_t)b), true);
            if (look.oldest >= (int32_t)(b + from) && look.oldest < (int32_t)(b + to)) long_hide((uint32_t)(look.oldest - (int32_t)b), false);
            bh_tt(BH_TT_STALLWAIT(BH_STALL_PACK, BH_WAIT_SFPU));
            if (!adds) attn_packer(LCB_WEIGHT, false);
            for (uint32_t t = from; t < to; ++t) bh_pack_tile_at(t, LCB_WEIGHT, b + t);
            if (!adds) {
                attn_packer(LCB_SUM, !fresh);
                for (uint32_t t = from; t < to; ++t) {
                    bh_pack_tile_at(t, LCB_SUM, LONG_SUMS * look.unit + 4u);
                    if (fresh) attn_packer(LCB_SUM, true);
                    fresh = false;
                }
            }
        }
        half_regs_release();
    }
    bh_cb_push_back(LCB_WEIGHT, LONG_BATCH);
}

static void long_gather(long_look_t look, uint32_t batches_addr, bool adds) {
    const uint32_t count = look.to - look.from;
    bh_cb_wait_front(LCB_WEIGHT, LONG_BATCH);
    attn_products_turned(false);
    bh_tile_regs_acquire();
    if (bh_is_unpack()) {
        const uint32_t batch_step = bh_cbs[LCB_OLD].page_bytes / 16u;
        for (uint32_t t = look.from; t < look.to; ++t)
            attn_left_times_right(attn_tile_addr(LCB_WEIGHT, t),
                                  batches_addr + ((look.batch % LONG_PLACES) * 8u * LONG_BATCH + 4u * LONG_BATCH + 4u * t) * batch_step,
                                  4u);
    }
    attn_products_multiply(!NN_LOOSE_VALUES, count, 4u);
    half_regs_commit();
    bh_tile_regs_wait();
    if (bh_is_pack()) {
        attn_packer(LCB_SUM, !look.fresh);
        for (uint32_t t = 0; t < 4u; ++t) bh_pack_tile_at(t, LCB_SUM, LONG_SUMS * look.unit + t);
    }
    half_regs_release();
    if (adds) {
        bh_tile_regs_acquire();
        bh_copy_init(LCB_WEIGHT);
        for (uint32_t i = 0; i < count; ++i) {
            bh_copy_tile(LCB_WEIGHT, look.from + i, i ? 1u : 0u);
            if (i) bh_sfpu_add_tile(0u, 1u, 0u);
        }
        half_regs_commit();
        bh_tile_regs_wait();
        if (bh_is_pack()) bh_pack_tile_at(0u, LCB_SUM, LONG_SUMS * look.unit + 4u);
        half_regs_release();
    }
    bh_cb_pop_front(LCB_WEIGHT, LONG_BATCH);
}

static void long_take(long_state_t *st, uint32_t shares) {
    bh_cb_wait_front(LCB_SHARES, LONG_SUMS * (LONG_WAYS_MOST - 1u));
    if (bh_is_pack()) attn_packer(LCB_SUM, true);
    for (uint32_t i = 0; i < shares; ++i) {
        for (uint32_t t = 0; t < LONG_SUMS; t += 4u) {
            bh_tile_regs_acquire();
            for (uint32_t k = t; k < LONG_SUMS && k < t + 4u; ++k) long_copy(st, LCB_SHARES, LONG_SUMS * i + k, k - t);
            half_regs_commit();
            bh_tile_regs_wait();
            if (bh_is_pack()) {
                for (uint32_t k = t; k < LONG_SUMS && k < t + 4u; ++k) bh_pack_tile_at(k - t, LCB_SUM, k);
            }
            half_regs_release();
        }
    }
}

static void long_finish(long_state_t *st, uint32_t first, uint32_t end) {
    long_settle();
    if (bh_is_pack()) attn_packer(LCB_SUM, false);
    for (uint32_t u = first; u < end; u += 4u) {
        const uint32_t n = end - u < 4u ? end - u : 4u;
        bh_tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) long_copy(st, LCB_SUM, LONG_SUMS * (u + i) + 4u, i);
        half_regs_commit();
        bh_tile_regs_wait();
        if (bh_is_pack()) {
            long_add_up(n);
            bh_tt(BH_TT_STALLWAIT(BH_STALL_PACK, BH_WAIT_SFPU));
            for (uint32_t i = 0; i < n; ++i) bh_pack_tile_at(i, LCB_SUM, LONG_SUMS * (u + i) + 4u);
        }
        half_regs_release();
    }
    long_settle();
    long_divide_init();
    if (bh_is_pack()) attn_packer(LCB_OUT, false);
    for (uint32_t u = first; u < end; ++u) {
        bh_cb_wait_front(LCB_GATE, 4u);
        bh_cb_reserve_back(LCB_OUT, 4u);
        for (uint32_t t = 0; t < 4u; ++t) {
            bh_tile_regs_acquire();
            if (t % 2u) long_copy(st, LCB_GATE, t, 2u);
            long_copy(st, LCB_SUM, LONG_SUMS * u + t, 0u);
            long_copy(st, LCB_SUM, LONG_SUMS * u + 4u, 1u);
            if (!(t % 2u)) long_copy(st, LCB_GATE, t, 2u);
            half_regs_commit();
            bh_tile_regs_wait();
            if (bh_is_pack()) {
                long_divide_pack();
                bh_tt(BH_TT_STALLWAIT(BH_STALL_PACK, BH_WAIT_SFPU));
                bh_pack_tile_at(0u, LCB_OUT, t);
            }
            half_regs_release();
        }
        bh_cb_pop_front(LCB_GATE, 4u);
        bh_cb_push_back(LCB_OUT, 4u);
    }
    long_again(st);
}

void nn_attn_long_compute_main(uint32_t risc) {
    bh_compute_init(risc);
    bh_mark(0u);
    bh_invalidate_l1();
    const long_chunk_t c = long_chunk_init(bh_get_common_arg_u32(0u));
    const uint32_t me = attn_grid_me(), core = me % LONG_PART;
    if (me >= LONG_KV * LONG_PART || !core) return;
    const long_units_t units = long_units_init(core - 1u, &c);
    if (!units.count) return;
    const bool adds = NN_LOOSE_KEYS && NN_LOOSE_VALUES;
    long_state_t st = {~0u, bh_get_common_arg_u32(1u), bh_get_common_arg_u32(2u)};
    bh_compute_hw_startup(LCB_QUERY, LCB_OLD, LCB_WEIGHT);
    attn_halves(true);
    sfpu_init_pack();
    fast_powers_constants(false, st.scale_bits);
    fast_powers_record(false);
    attn_products_begin(LCB_QUERY, LCB_OLD);
    const uint32_t batches_addr = bh_is_unpack() ? bh_tensix_addr(bh_cbs[LCB_OLD].read) : 0u;
    bh_cb_reserve_back(LCB_SUM, LONG_SUMS * units.count);

    long_look_t last = {0};
    bool open = false, kept = false;
    for (uint32_t j = 0u, done = 0u, ready = 0u; j < c.batches; ++j) {
        uint32_t some = 0u;
        while (ready + some < units.count && chunk_first(&c, units_row(&units, ready + some)) < LONG_BATCH * (j + 1u))
            ++some;
        if (some) long_prepare(&st, &units, ready, some);
        ready += some;
        bh_cb_wait_front(LCB_OLD, 8u * LONG_BATCH * (1u + (uint32_t)kept));
        if (j == 0u) bh_mark(1u);
        bool any = false;
        for (uint32_t u = done; u < units.count; ++u) {
            const uint32_t t = units_row(&units, u), first = chunk_first(&c, t), own = chunk_own(&c, t), begin = LONG_BATCH * j;
            if (own < begin || first >= begin + LONG_BATCH || !units_sees(&units, u, j - first / LONG_BATCH)) continue;
            const long_look_t look = {
                j, u, first < begin ? 0u : first - begin,
                own - begin < LONG_BATCH ? own - begin + 1u : LONG_BATCH,
                (int32_t)(own - begin), chunk_cut(&c, t) ? (int32_t)(first - begin) : -1,
                j - first / LONG_BATCH == (u ? 0u : units.turn)
            };
            long_score(look, batches_addr, adds);
            if (open) long_gather(last, batches_addr, adds);
            if (kept) bh_cb_pop_front(LCB_OLD, 8u * LONG_BATCH);
            last = look;
            open = any = true;
            kept = false;
        }
        uint32_t t_done = units_row(&units, done), last_done = chunk_own(&c, t_done) / LONG_BATCH;
        const uint32_t end_done = (done || !units.turn)
                                      ? last_done
                                      : last_done - (last_done - chunk_first(&c, t_done) / LONG_BATCH + units.ways - units.turn) % units.ways;
        if (any && j + 1u < c.batches && end_done != j) {
            kept = true;
            continue;
        }
        if (open) long_gather(last, batches_addr, adds);
        bh_cb_pop_front(LCB_OLD, 8u * LONG_BATCH * (1u + (uint32_t)kept));
        open = kept = false;
        uint32_t through = done;
        while (through < units.count) {
            const uint32_t tt = units_row(&units, through), lt = chunk_own(&c, tt) / LONG_BATCH;
            const uint32_t ed = (through || !units.turn)
                                    ? lt
                                    : lt - (lt - chunk_first(&c, tt) / LONG_BATCH + units.ways - units.turn) % units.ways;
            if (ed != j) break;
            ++through;
        }
        if (through == done) continue;
        if (!done && units.turn) {
            bh_cb_reserve_back(LCB_SHARE, 1u);
            bh_cb_push_back(LCB_SHARE, 1u);
            ++done;
        } else if (!done && units.ways > 1u) {
            long_take(&st, units.ways - 1u);
        }
        if (done < through) long_finish(&st, done, through);
        done = through;
    }
    bh_mark(2u);
}

// ================================================================================================
// 3. KV Cache Keep (nn_attn_keep.hpp, nn_attn_keep_read/compute/write.cpp)
// ================================================================================================
enum {
    KEEP_KV = NN_KV,
    KEEP_BF16 = 2048,
    KEEP_FP32 = 4096,
    KEEP_BFP8 = 1088,
    KCB_X = 0, KCB_TURN = 1, KCB_FACTORS = 2, KCB_NORMED = 3, KCB_OLD = 4, KCB_KEPT = 16
};

typedef struct { uint32_t first, end; } keep_share_t;
BH_INLINE keep_share_t keep_share_init(uint32_t core, uint32_t rows) {
    const uint32_t all = ((rows + 31u) / 32u) * 2u * KEEP_KV;
    return (keep_share_t){core * all / NN_AMONG, (core + 1u) * all / NN_AMONG};
}

typedef struct { uint32_t row, head; bool value; } keep_piece_t;
BH_INLINE keep_piece_t keep_piece_init(uint32_t n) {
    return (keep_piece_t){n / (2u * KEEP_KV), n % KEEP_KV, (n / KEEP_KV) % 2u != 0u};
}

void nn_attn_keep_read_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t x = bh_get_common_arg_u32(1u);
    bh_invalidate_l1();
    const keep_share_t mine = keep_share_init(bh_me(), *bh_l1(bh_get_common_arg_u32(0u)));
    if (NN_BLOCK) {
        for (uint32_t t = 0; t < 4u; ++t)
            bh_noc_async_read(attn_dram_page(bh_get_common_arg_u32(5u), KEEP_BF16, 4u + t, 0u),
                              bh_cb_write_ptr(KCB_FACTORS) + t * KEEP_BF16, KEEP_BF16);
        bh_noc_read_barrier();
        bh_cb_push_back(KCB_FACTORS, 4u);
    }
    uint32_t last = ~0u;
    for (uint32_t n = mine.first; n < mine.end; ++n) {
        const keep_piece_t p = keep_piece_init(n);
        const uint32_t first = p.row * NN_COLUMNS + bh_get_common_arg_u32(2u + (uint32_t)p.value) + 4u * p.head;
        const bool angles = NN_TURNED && !p.value && p.row != last;
        bh_cb_reserve_back(KCB_X, 4u);
        for (uint32_t t = 0; t < 4u; ++t)
            bh_noc_async_read(attn_dram_page(x, NN_BYTES_X, first + t, 0u),
                              bh_cb_write_ptr(KCB_X) + t * NN_BYTES_X, NN_BYTES_X);
        if (angles) {
            bh_cb_reserve_back(KCB_TURN, 4u);
            for (uint32_t t = 0; t < 4u; ++t)
                bh_noc_async_read(attn_l1_page(bh_get_common_arg_u32(4u), KEEP_FP32, 4u * p.row + t, 0u),
                                  bh_cb_write_ptr(KCB_TURN) + t * KEEP_FP32, KEEP_FP32);
            last = p.row;
        }
        bh_noc_read_barrier();
        if (angles) bh_cb_push_back(KCB_TURN, 4u);
        bh_cb_push_back(KCB_X, 4u);
    }
}

static void keep_copy_from(uint32_t cb, uint32_t dst) {
    bh_cb_wait_front(cb, 4u);
    attn_copy_from(cb, 0u, 4u, dst);
}

static void keep_pack_to(uint32_t cb) {
    bh_tile_regs_commit();
    bh_cb_reserve_back(cb, 4u);
    bh_tile_regs_wait();
    if (bh_is_pack()) attn_pack_to(cb, 0u, 4u, 0u);
    bh_tile_regs_release();
    bh_cb_push_back(cb, 4u);
}

void nn_attn_keep_compute_main(uint32_t risc) {
    bh_compute_init(risc);
    const uint32_t eps_bits = bh_get_common_arg_u32(1u);
    bh_invalidate_l1();
    const keep_share_t mine = keep_share_init(attn_grid_me(), *bh_l1(bh_get_common_arg_u32(0u)));
    bh_compute_hw_startup(KCB_X, KCB_X, KCB_KEPT);
    uint32_t last = ~0u;
    const uint32_t one = bh_f32_to_u32(1.0f);
    for (uint32_t n = mine.first; n < mine.end; ++n) {
        const keep_piece_t p = keep_piece_init(n);
        if (NN_TURNED && !p.value && p.row != last) {
            if (last != ~0u) bh_cb_pop_front(KCB_TURN, 4u);
            last = p.row;
        }
        bh_tile_regs_acquire();
        keep_copy_from(KCB_X, 0u);
        if (!p.value) {
            if (NN_BLOCK) {
                keep_copy_from(KCB_FACTORS, 4u);
                if (bh_is_math()) attn_rotary_prepare(true, ROTARY_FACTORS, LINE_GROUPS, one, eps_bits);
                keep_pack_to(KCB_NORMED);
                bh_tile_regs_acquire();
                keep_copy_from(KCB_NORMED, 0u);
                bh_cb_pop_front(KCB_NORMED, 4u);
            }
            if (NN_TURNED) {
                keep_copy_from(KCB_TURN, 4u);
                if (bh_is_math()) attn_rotary_prepare(!NN_BLOCK, ROTARY_ANGLES, LINE_GROUPS, one, eps_bits);
            } else if (!NN_BLOCK && bh_is_math()) {
                attn_rotary_prepare(true, ROTARY_NOTHING, LINE_GROUPS, one, eps_bits);
            }
        }
        keep_pack_to(KCB_KEPT);
        bh_cb_pop_front(KCB_X, 4u);
    }
}

static void keep_fill_up(uint32_t tiles, uint32_t cache, uint32_t place, uint32_t have) {
    const uint32_t old = bh_cb_write_ptr(KCB_OLD);
    for (uint32_t t = 0; t < 4u; ++t)
        bh_noc_async_read(attn_dram_page(cache, KEEP_BFP8, place + t, 0u), old + t * KEEP_BFP8, KEEP_BFP8);
    bh_noc_read_barrier();
    for (uint32_t t = 0; t < 4u; ++t) {
        const uint32_t from = old + t * KEEP_BFP8, to = tiles + t * KEEP_BFP8;
        for (uint32_t r = have; r < 32u; ++r) {
            for (uint32_t right = 0; right < 2u; ++right) {
                const uint32_t half = 16u * ((r / 16u) * 2u + right) + r % 16u;
                *((volatile uint8_t *)(uintptr_t)(to + half)) = *((volatile uint8_t *)(uintptr_t)(from + half));
                for (uint32_t i = 0; i < 4u; ++i)
                    bh_l1(to + 64u + 16u * half)[i] = bh_l1(from + 64u + 16u * half)[i];
            }
        }
        bh_settle(to + KEEP_BFP8 - 4u);
    }
}

void nn_attn_keep_write_main(uint32_t risc) {
    bh_mover_init(risc);
    BH_L1_PTR table = bh_l1(bh_get_common_arg_u32(0u));
    BH_L1_PTR pages = bh_l1(bh_get_common_arg_u32(1u));
    bh_invalidate_l1();
    const uint32_t rows = table[0], slot = table[2], start = table[3], again = table[4];
    const keep_share_t mine = keep_share_init(bh_me(), rows);
    for (uint32_t n = mine.first; n < mine.end; ++n) {
        const keep_piece_t p = keep_piece_init(n);
        const uint32_t row = start / 32u + p.row;
        const uint32_t page = NN_REACH ? pages[slot * NN_REACH + row / NN_HEIGHT] : slot;
        const uint32_t have = rows - 32u * p.row;
        const uint32_t to = bh_get_common_arg_u32(2u + (uint32_t)p.value);
        const uint32_t place = 4u * ((page * KEEP_KV + p.head) * NN_HEIGHT + row % NN_HEIGHT);
        bh_cb_wait_front(KCB_KEPT, 4u);
        const uint32_t from = bh_cb_read_ptr(KCB_KEPT);
        if (have < 32u) keep_fill_up(from, to, place, have);
        if (32u * p.row >= again) {
            for (uint32_t t = 0; t < 4u; ++t)
                bh_noc_async_write(from + t * KEEP_BFP8, attn_dram_page(to, KEEP_BFP8, place + t, 0u), KEEP_BFP8);
        }
        bh_noc_writes_flushed();
        bh_cb_pop_front(KCB_KEPT, 4u);
    }
    bh_noc_write_barrier();
}

// ================================================================================================
// 4. Draft Context Keys (nn_context.hpp, nn_context_read/move/compute.cpp)
// ================================================================================================
enum { CCB_KEY = 0, CCB_VALUE = 1, CCB_FACTORS = 2, CCB_TURN = 3, CCB_NORMED = 4, CCB_LINES = 5, CCB_OUT = 16 };

void nn_context_read_main(uint32_t risc) {
    bh_mover_init(risc);
    BH_L1_PTR table = bh_l1(bh_get_common_arg_u32(0u));
    bh_invalidate_l1();
    bh_cb_reserve_back(CCB_TURN, 4u);
    bh_cb_reserve_back(CCB_FACTORS, 4u);
    const uint32_t turns = bh_cb_write_ptr(CCB_TURN), factors = bh_cb_write_ptr(CCB_FACTORS);
    past_run_t run = past_table_from(table, NN_MOST, 0u);
    for (uint32_t i = 0; i < table[1]; ++i, run = past_table_next(table, NN_MOST, run)) {
        for (uint32_t r = 0, n; r < run.rows; r += n) {
            const uint32_t row = run.first + r, rest = LINE_BIG ? 16u - row % 16u : 8u - row;
            n = run.rows - r;
            if (n > rest) n = rest;
            if (n > 16u - r % 16u) n = 16u - r % 16u;
            for (uint32_t t = 0; t < 4u; ++t) {
                for (uint32_t right = 0; right < 2u; ++right) {
                    bh_noc_async_read(attn_l1_page(bh_get_common_arg_u32(1u), 4096u, 4u * i + t,
                                                   64u * ((r / 16u * 2u + right) * 16u + r % 16u)),
                                      turns + t * LINE_ROWS * 128u + 64u * line_place(row, right), 64u * n);
                }
            }
        }
    }
    const uint32_t faces = LINE_BIG ? 4u : 2u, face = LINE_ROWS * 64u / faces;
    for (uint32_t t = 0; t < 4u; ++t) {
        for (uint32_t i = 0; i < faces; ++i) {
            bh_noc_async_read(attn_dram_page(bh_get_common_arg_u32(2u), 2048u, 4u * (bh_me() / NN_KV) + t, 512u * i),
                              factors + t * LINE_ROWS * 64u + face * i, face);
        }
    }
    bh_noc_read_barrier();
    bh_cb_push_back(CCB_TURN, 4u);
    bh_cb_push_back(CCB_FACTORS, 4u);
}

void nn_context_move_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t tile_bytes = LINE_ROWS * 64u;
    BH_L1_PTR table = bh_l1(bh_get_common_arg_u32(0u));
    const uint32_t x = bh_get_common_arg_u32(1u), layer = bh_me() / NN_KV, head = bh_me() % NN_KV, mine = 2u + 4u * layer;
    for (uint32_t what = 0; what < 2u; ++what) {
        const uint32_t cb = what ? CCB_VALUE : CCB_KEY, first = bh_get_common_arg_u32(mine + what) + 4u * head;
        bh_cb_reserve_back(cb, 4u);
        for (uint32_t t = 0; t < 4u; ++t)
            bh_noc_async_read(bh_core_addr((first + t) / NN_EACH, x + ((first + t) % NN_EACH) * tile_bytes),
                              bh_cb_write_ptr(cb) + t * tile_bytes, tile_bytes);
        bh_noc_read_barrier();
        bh_cb_push_back(cb, 4u);
    }
    bh_cb_wait_front(CCB_OUT, 8u);
    bh_invalidate_l1();
    past_run_t run = past_table_from(table, NN_MOST, 0u);
    for (uint32_t i = 0; i < table[1]; ++i, run = past_table_next(table, NN_MOST, run)) {
        past_put(run, run.first, NULL, 0u, NN_WINDOW, bh_get_common_arg_u32(mine + 2u),
                 bh_get_common_arg_u32(mine + 3u), head, 1u, bh_cb_read_ptr(CCB_OUT),
                 bh_cb_write_ptr(CCB_LINES), LINE_ROWS);
    }
    bh_noc_write_barrier();
}

void nn_context_compute_main(uint32_t risc) {
    bh_compute_init(risc);
    const uint32_t eps_bits = bh_get_common_arg_u32(0u), one = bh_f32_to_u32(1.0f);
    bh_compute_hw_startup(CCB_KEY, CCB_KEY, CCB_NORMED);
    bh_tile_regs_acquire();
    keep_copy_from(CCB_KEY, 0u);
    keep_copy_from(CCB_FACTORS, 4u);
    if (bh_is_math()) attn_rotary_prepare(true, ROTARY_FACTORS, LINE_GROUPS, one, eps_bits);
    keep_pack_to(CCB_NORMED);
    bh_tile_regs_acquire();
    keep_copy_from(CCB_NORMED, 0u);
    keep_copy_from(CCB_TURN, 4u);
    if (bh_is_math()) attn_rotary_prepare(false, ROTARY_ANGLES, LINE_GROUPS, one, 0u);
    keep_pack_to(CCB_OUT);
    bh_tile_regs_acquire();
    keep_copy_from(CCB_VALUE, 0u);
    keep_pack_to(CCB_OUT);
}

// ================================================================================================
// 5. RoPE Angles (nn_angles.hpp, nn_angles_read/compute/write.cpp)
// ================================================================================================
enum { ANC_NEAR = 0, ANC_FAR = 1, ANC_OUT = 16, ANGLES_HALF_BYTES = 64, ANGLES_HALVES = 8 };

void nn_angles_read_main(uint32_t risc) {
    bh_mover_init(risc);
    BH_L1_PTR table = bh_l1(bh_get_common_arg_u32(0u));
    bh_invalidate_l1();
    if (bh_me() >= table[1]) return;
    const past_run_t run = past_table_run(table, NN_MOST, bh_me());
    const uint32_t near = bh_get_common_arg_u32(1u), far = bh_get_common_arg_u32(2u);
    const uint32_t a = run.start / 32u, b = run.start % 32u, rows = 1u << past_places(run.rows);
    bh_cb_reserve_back(ANC_NEAR, 4u);
    bh_cb_reserve_back(ANC_FAR, 4u);
    for (uint32_t h = 0; h < ANGLES_HALVES; ++h) {
        const uint32_t at = (h / 2u) * 4096u + (h % 2u) * 1024u, to = bh_cb_write_ptr(ANC_NEAR) + at;
        for (uint32_t r = 0; r < 4u; ++r)
            bh_noc_async_read(attn_dram_page(far, ANGLES_HALVES * ANGLES_HALF_BYTES, a, h * ANGLES_HALF_BYTES),
                              bh_cb_write_ptr(ANC_FAR) + at + r * ANGLES_HALF_BYTES, ANGLES_HALF_BYTES);
        if (rows == 1u) {
            for (uint32_t r = 0; r < 4u; ++r)
                bh_noc_async_read(attn_dram_page(near, 64u * ANGLES_HALF_BYTES, h, b * ANGLES_HALF_BYTES),
                                  to + r * ANGLES_HALF_BYTES, ANGLES_HALF_BYTES);
        } else {
            const uint32_t n = rows < 16u ? rows : 16u;
            bh_noc_async_read(attn_dram_page(near, 64u * ANGLES_HALF_BYTES, h, b * ANGLES_HALF_BYTES),
                              to, n * ANGLES_HALF_BYTES);
            if (rows == 32u)
                bh_noc_async_read(attn_dram_page(near, 64u * ANGLES_HALF_BYTES, h, (b + 16u) * ANGLES_HALF_BYTES),
                                  to + 2048u, 16u * ANGLES_HALF_BYTES);
        }
    }
    bh_noc_read_barrier();
    bh_cb_push_back(ANC_NEAR, 4u);
    bh_cb_push_back(ANC_FAR, 4u);
}

static void angles_turn(uint32_t some) {
    if (!bh_is_math()) return;
    sfpu_begin_math();
    for (uint32_t g = LINE_GROUPS; g--;) {
        for (uint32_t t = 0; t < 2u; ++t) {
            for (uint32_t k = 0; k < 4u; ++k) {
                const uint32_t from = line_at(t, g & (some - 1u), k);
                const uint32_t to = line_at(t, g, k);
                const uint32_t far = line_at(4u + t, 0u, k);
                sfp_load_v(0u, from);        // c
                sfp_load_v(1u, 64u + from);  // s
                sfp_load_v(2u, far);         // a
                sfp_load_v(3u, 64u + far);   // b
                bh_sfp_mad(1u, 3u, BH_L_ZERO, 4u, BH_MAD_NEG_A);
                bh_sfp_mad(0u, 2u, 4u, 4u, 0u);  // c*a - s*b
                sfp_store_v(4u, to);
                bh_sfp_mad(1u, 2u, BH_L_ZERO, 4u, 0u);
                bh_sfp_mad(0u, 3u, 4u, 4u, 0u);  // s*a + c*b
                sfp_store_v(4u, 64u + to);
            }
        }
    }
    sfp_base(0u);
}

void nn_angles_compute_main(uint32_t risc) {
    bh_compute_init(risc);
    BH_L1_PTR table = bh_l1(bh_get_common_arg_u32(0u));
    bh_invalidate_l1();
    const uint32_t me = attn_grid_me();
    if (me >= table[1]) return;
    const uint32_t log = past_places(past_table_run(table, NN_MOST, me).rows);
    bh_compute_hw_startup(ANC_NEAR, ANC_NEAR, ANC_OUT);
    bh_copy_init(ANC_NEAR);
    bh_cb_wait_front(ANC_NEAR, 4u);
    bh_cb_wait_front(ANC_FAR, 4u);
    bh_tile_regs_acquire();
    for (uint32_t t = 0; t < 4u; ++t) bh_copy_tile(ANC_NEAR, t, t);
    for (uint32_t t = 0; t < 4u; ++t) bh_copy_tile(ANC_FAR, t, 4u + t);
    angles_turn(log ? 1u << (log - 2u) : 1u);
    bh_tile_regs_commit();
    attn_push_cb(ANC_OUT, 4u, 0u);
    bh_tile_regs_release();
}

void nn_angles_write_main(uint32_t risc) {
    bh_mover_init(risc);
    BH_L1_PTR table = bh_l1(bh_get_common_arg_u32(0u));
    bh_invalidate_l1();
    if (bh_me() >= table[1]) return;
    bh_cb_wait_front(ANC_OUT, 4u);
    for (uint32_t t = 0; t < 4u; ++t)
        bh_noc_async_write(bh_cb_read_ptr(ANC_OUT) + t * 4096u,
                           attn_l1_page(bh_get_common_arg_u32(1u), 4096u, 4u * bh_me() + t, 0u), 4096u);
    bh_noc_write_barrier();
}
