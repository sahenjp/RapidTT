// Linear attention (Gated DeltaNet): decode-step kernels and chunked prefill makers,
// keepers, senders, and finishers.
// Ports nn_delta*.cpp/.hpp, nn_delta_step*.cpp/.hpp, and nn_delta_chunk*.cpp/.hpp.
#include "bh_cb.h"
#include "bh_compute.h"
#include "bh_dram.h"
#include "bh_noc.h"
#include "bh_regs.h"
#include "bh_ring.h"

// ---- Compile-time options ----
#ifndef NN_ROWS
#define NN_ROWS 8
#endif
#ifndef NN_UPDATES
#define NN_UPDATES 1
#endif
#ifndef NN_KEY
#define NN_KEY 2
#endif
#ifndef NN_VALUE
#define NN_VALUE 2
#endif
#ifndef NN_HEADS
#define NN_HEADS 16
#endif
#ifndef NN_LANES
#define NN_LANES 1
#endif
#ifndef NN_HEADS_OF_ALL
#define NN_HEADS_OF_ALL 16
#endif
#ifndef NN_FANS
#define NN_FANS 2
#endif
#ifndef NN_FIRST
#define NN_FIRST 0
#endif
#ifndef NN_PERIOD
#define NN_PERIOD 1
#endif
#ifndef NN_SHARE
#define NN_SHARE 1
#endif
#ifndef NN_KEYS_BESIDE
#define NN_KEYS_BESIDE 0
#endif
#ifndef NN_AHEAD
#define NN_AHEAD 1
#endif
#ifndef NN_EACH
#define NN_EACH 32
#endif
#ifndef NN_OUT_EACH
#define NN_OUT_EACH 8
#endif
#ifndef NN_WEIGHTS
#define NN_WEIGHTS 16384
#endif
#ifndef NN_CONSTANTS
#define NN_CONSTANTS 8192
#endif
#ifndef NN_AT_Q
#define NN_AT_Q 0
#endif
#ifndef NN_AT_K
#define NN_AT_K 0
#endif
#ifndef NN_AT_V
#define NN_AT_V 0
#endif
#ifndef NN_AT_Z
#define NN_AT_Z 0
#endif
#ifndef NN_AT_A
#define NN_AT_A 0
#endif
#ifndef NN_AT_B
#define NN_AT_B 0
#endif
#ifndef NN_NORM_FIRST
#define NN_NORM_FIRST 1
#endif
#ifndef NN_SILU
#define NN_SILU 0
#endif
#ifndef NN_EPS
#define NN_EPS 0x358637BDu  // 1e-6f
#endif
#ifndef NN_FLOOR
#define NN_FLOOR 0x42480000u  // 50.0f
#endif
#ifndef NN_ROOT
#define NN_ROOT 0x3E000000u  // 1/sqrt(32 * NN_KEY)
#endif
#ifndef NN_TOLD
#define NN_TOLD 0
#endif
#ifndef NN_COMMONS
#define NN_COMMONS 8
#endif
#ifndef NN_HELPER
#define NN_HELPER 0
#endif
#ifndef NN_READING
#define NN_READING 0
#endif
#ifndef NN_GRID
#define NN_GRID 110
#endif
#ifndef NN_WIDE
#define NN_WIDE BH_GRID_X
#endif
#ifndef NN_SPLIT
#define NN_SPLIT 1
#endif
#ifndef NN_TOGETHER
#define NN_TOGETHER 2
#endif
#ifndef NN_FLAGS
#define NN_FLAGS 64
#endif

// ---- Common constants (nn_delta.hpp) ----
enum {
    DELTA_ROWS = NN_ROWS,
    DELTA_UPDATES = NN_UPDATES,
    DELTA_KEY = NN_KEY,
    DELTA_VALUE = NN_VALUE,
    DELTA_RECORD = 2 * NN_KEY + NN_VALUE,
    DELTA_STATE = NN_KEY * NN_VALUE,
    DELTA_TAPS = 4,
    DELTA_RING = 36,
    DELTA_STEP = 32,
    DELTA_RAW_BYTES = 64 * DELTA_RECORD * NN_UPDATES,
    DELTA_KEPT_TILES = NN_KEY + NN_VALUE,
    DELTA_HEAD_BYTES = 64 + 4 * DELTA_STEP * NN_UPDATES,
    DELTA_STATE_AT = DELTA_HEAD_BYTES + (DELTA_STEP * NN_UPDATES / 32) * 4096 * DELTA_KEPT_TILES,
    DELTA_PAGE_BYTES = DELTA_STATE_AT + 4096 * DELTA_STATE,
    DELTA_UNIT = 19,
    DELTA_NEVER = 0x45000000u  // 2048.f
};

_Static_assert(DELTA_HEAD_BYTES % 64 == 0, "head alignment");
_Static_assert(NN_NORM_FIRST ? DELTA_VALUE <= 4 : DELTA_VALUE <= 2, "value tile limit");

// ---- Shared SFPU opcodes & helpers ----
#define D_OPC_SFPABS    0x7Du
#define D_OPC_SFPTRANSP 0x8Cu
#define D_OPC_SFPSHFT2  0x94u
#define D_LREG_LANE     15u
#define D_SFP_IF_LT0    BH_SFP_IF_NEGATIVE
#define D_SFP_IF_GE0    4u
#define D_SFP_IF_GT0    5u

BH_INLINE uint32_t d_min(uint32_t a, uint32_t b) { return a < b ? a : b; }
BH_INLINE uint32_t d_grid_me(void) { return NN_WIDE * bh_logical_y() + bh_logical_x(); }
BH_INLINE uint32_t d_kept_at(uint32_t j) { return DELTA_HEAD_BYTES + (j / 32u) * 4096u * DELTA_KEPT_TILES; }
BH_INLINE uint32_t d_within(uint32_t row, uint32_t half, uint32_t bytes) {
    return 16u * bytes * ((row / 16u) * 2u + half) + bytes * (row % 16u);
}

BH_INLINE uint64_t d_dram_page(uint32_t buffer, uint32_t size, uint32_t page, uint32_t offset) {
    const bh_dram_accessor_t a = bh_dram_init(buffer, size);
    return bh_dram_noc_addr(&a, page, offset);
}

BH_INLINE void d_clear_l1(uint32_t addr, uint32_t bytes) {
    for (uint32_t i = 0; i < bytes; i += 4u) *bh_l1(addr + i) = 0u;
    if (bytes >= 4u) bh_settle(addr + bytes - 4u);
}

BH_INLINE void d_until(uint32_t sem_addr, uint32_t value) {
    bh_noc_semaphore_wait_min(bh_l1(sem_addr), value);
}

BH_INLINE bool d_read_came(uint32_t id) {
    return !bh_reg_read(BH_NOC_REG(bh_noc_index(), BH_NOC_BUF_RD, BH_NOC_CMD_CTRL)) && bh_noc_trid_done(id);
}

BH_INLINE void d_copy_half(uint32_t from, uint32_t to) {
    BH_L1_PTR a = bh_l1(from);
    BH_L1_PTR b = bh_l1(to);
    const uint32_t x[8] = {a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]};
    for (uint32_t i = 0; i < 8u; ++i) b[i] = x[i];
}

// Reads `n` words from CB `cb` on UNPACK, forwards them to MATH/PACK via mailbox, and pops.
static void d_recv_msg(uint32_t cb, uint32_t *words, uint32_t n) {
    if (bh_is_unpack()) {
        bh_cb_wait_front(cb, 1u);
        BH_L1_PTR p = bh_l1(bh_cb_read_ptr(cb));
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t v = p[i];
            words[i] = v;
            bh_reg_write(BH_TENSIX_MAILBOX(2u), v);
            bh_reg_write(BH_TENSIX_MAILBOX(3u), v);
        }
        bh_cb_pop_front(cb, 1u);
    } else {
        for (uint32_t i = 0; i < n; ++i) words[i] = bh_reg_read(BH_TENSIX_MAILBOX(1u));
    }
}

// Fixed-point 2^-DELTA_UNIT <-> FP32 bit conversions.
BH_INLINE uint32_t d_fixed(uint32_t x) {
    const int32_t shift = (int32_t)(x >> 23) - 150;
    const uint32_t m = (x & 0x7FFFFFu) | 0x800000u;
    return shift >= 0 ? (m << shift) : (shift > -24 ? (m >> -shift) : 0u);
}

BH_INLINE uint32_t d_floating(uint32_t x) {
    if (!x) return 0u;
    const uint32_t zeros = (uint32_t)__builtin_clz(x);
    return ((127u + 31u - DELTA_UNIT - zeros) << 23) | ((x << zeros >> 8) & 0x7FFFFFu);
}

// Vector index within a tile (row group `g`, half/odd `k`), and Dst row offset (`2 * vec`).
BH_INLINE uint32_t d_at(uint32_t right, uint32_t g, uint32_t odd) {
    return 16u * (g / 4u) + 8u * right + 2u * (g % 4u) + odd;
}
BH_INLINE uint32_t d_vec(uint32_t g, uint32_t k) { return d_at(k / 2u, g, k % 2u); }
BH_INLINE uint32_t d_dst_row(uint32_t tile, uint32_t vec) { return 64u * tile + 2u * vec; }

BH_INLINE void d_sfp_load(uint32_t l, uint32_t row) {
    bh_tt(BH_TT(BH_OPC_SFPLOAD, l << 20 | BH_SFP_ADDR_MOD_KEEP << 13 | row));
}
BH_INLINE void d_sfp_store(uint32_t l, uint32_t row) {
    bh_tt(BH_TT(BH_OPC_SFPSTORE, l << 20 | BH_SFP_ADDR_MOD_KEEP << 13 | row));
}
BH_INLINE void d_sfp_nop(void) { bh_sfp(BH_OPC_SFPNOP, 0u, 0u, 0u, 0u); }
BH_INLINE void d_sfp_transp(void) { bh_tt(BH_TT(D_OPC_SFPTRANSP, 0u)); }
BH_INLINE void d_sfp_ror1(uint32_t src, uint32_t dst) {
    bh_sfp(D_OPC_SFPSHFT2, 0u, src, dst, 3u);
    d_sfp_nop();
}
BH_INLINE void d_sfp_abs(uint32_t src, uint32_t dst) { bh_sfp(D_OPC_SFPABS, 0u, src, dst, 1u); }

BH_INLINE void d_sfp_base(uint32_t tile, uint32_t vec) {
    bh_tt(BH_TT_SETC16(BH_THREAD_MATH_DEST_BASE,
                       bh_dst_row(tile) + 2u * vec));
}
BH_INLINE void d_sfpu_begin(uint32_t tile) {
    bh_math_dst(tile);
    bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));
}
BH_INLINE void d_sfpu_end(void) { bh_math_dst(0u); }

// ---- Shared SFPU math building blocks (nn_vectors.hpp) ----
BH_INLINE void d_sfp_across(uint32_t reg, uint32_t tmp) {
    for (uint32_t by = 4u; by; by /= 2u) {
        bh_sfp_mov(reg, tmp);
        for (uint32_t i = 0; i < by; ++i) d_sfp_ror1(tmp, tmp);
        bh_sfp_mad(BH_L_ONE, reg, tmp, reg, 0u);
    }
}

// Column sum across 4 rows of L0 into L0 (uses L0..L7; SfpTransp pairs L0..L3, L4..L7).
BH_INLINE void d_sfp_down_l0(void) {
    bh_sfp_mov(0u, 1u);
    bh_sfp_mov(0u, 2u);
    bh_sfp_mov(0u, 3u);
    bh_sfp_mov(BH_L_ZERO, 4u);
    bh_sfp_mov(BH_L_ZERO, 5u);
    bh_sfp_mov(BH_L_ZERO, 6u);
    bh_sfp_mov(BH_L_ZERO, 7u);
    d_sfp_transp();
    bh_sfp_mad(BH_L_ONE, 0u, 1u, 0u, 0u);
    bh_sfp_mad(BH_L_ONE, 2u, 3u, 2u, 0u);
    bh_sfp_mad(BH_L_ONE, 0u, 2u, 0u, 0u);
}

// Corrected inverse_root(L[reg]) -> L[reg] using y, c, t, k (all distinct from reg).
static void d_sfp_inv_sqrt(uint32_t reg, uint32_t y, uint32_t c, uint32_t t, uint32_t k) {
    bh_sfp(BH_OPC_SFPSHFT, 0xFFFu, reg, y, 5u);
    bh_sfp_set(c, 0x5F1110A0u);
    bh_sfp(BH_OPC_SFPIADD, 0u, c, y, 6u);
    bh_sfp_mad(reg, y, BH_L_ZERO, c, 0u);
    bh_sfp_mad(y, c, BH_L_ZERO, c, BH_MAD_NEG_A);
    bh_sfp_set(t, bh_f32_to_u32(2.2533049f));
    bh_sfp_mad(BH_L_ONE, c, t, t, 0u);
    bh_sfp_set(k, bh_f32_to_u32(2.2825186f));
    bh_sfp_mad(c, t, k, t, 0u);
    bh_sfp_mad(y, t, BH_L_ZERO, y, 0u);
    bh_sfp_mad(reg, y, BH_L_ZERO, c, 0u);
    bh_sfp_mad(y, c, BH_L_ONE, c, BH_MAD_NEG_A);
    bh_sfp_set(t, 0x3F000000u);
    bh_sfp_mad(c, t, BH_L_ZERO, c, 0u);
    bh_sfp_mad(y, c, y, reg, 0u);
}

// Accurate exp(L0) -> L2 using PRG0..2 (BH_SFPU_EXP) and L7 = BH_EXP_ROUNDER. Clobbers L0..L6.
static void d_sfp_exp_l0_to_l2(void) {
    bh_sfp_set(5u, BH_EXP_HIGHEST);
    bh_sfp_sort(0u, 5u);
    bh_sfp_set(6u, BH_EXP_LOWEST);
    bh_sfp_sort(6u, 0u);
    bh_sfp_exp_body();
    bh_sfp_set(4u, BH_EXP_HIGHEST);
    bh_sfp_mad(BH_L_ONE, 5u, 4u, 4u, BH_MAD_NEG_C);
    bh_sfp_set(3u, 0x7F800000u);
    bh_sfp_if(4u, BH_SFP_IF_NONZERO);
    bh_sfp_mad(5u, 3u, BH_L_ZERO, 2u, 0u);
    bh_sfp_endif();
    bh_sfp_set(4u, BH_EXP_LOWEST);
    bh_sfp_mad(BH_L_ONE, 6u, 4u, 4u, BH_MAD_NEG_C);
    bh_sfp_if(4u, BH_SFP_IF_NONZERO);
    bh_sfp_set(2u, 0u);
    bh_sfp_endif();
}

// Fast exp(L[reg]) -> L[reg] for x <= 0 without touching PRG0..2. Uses t0, t1, t2.
static void d_sfp_fading(uint32_t reg, uint32_t t0, uint32_t t1, uint32_t t2) {
    bh_sfp_set(t0, bh_f32_to_u32(1.442695041f));
    bh_sfp_mad(reg, t0, BH_L_ZERO, reg, 0u);
    bh_sfp_set(t0, bh_f32_to_u32(-126.0f));
    bh_sfp_sort(t0, reg);                          // reg = max(reg, -126.0f)
    bh_sfp_set(t0, BH_EXP_ROUNDER);
    bh_sfp_mad(BH_L_ONE, reg, t0, t1, 0u);         // m = x + R
    bh_sfp_mad(BH_L_ONE, t1, t0, t2, BH_MAD_NEG_C);
    bh_sfp_mad(BH_L_ONE, reg, t2, t2, BH_MAD_NEG_C);  // f = x - n
    bh_sfp(BH_OPC_SFPIADD, 0u, t1, t0, 6u);        // t0 = m - R = n (signed int)
    bh_sfp(BH_OPC_SFPSHFT, 23u, t0, t0, 5u);
    bh_sfp_set(reg, bh_f32_to_u32(0.055023193359375f));
    bh_sfp_set(t1, bh_f32_to_u32(0.2421875f));
    bh_sfp_mad(t2, reg, t1, t1, 0u);
    bh_sfp_set(reg, bh_f32_to_u32(0.693359375f));
    bh_sfp_mad(t2, t1, reg, t1, 0u);
    bh_sfp_mad(t2, t1, BH_L_ONE, t1, 0u);
    bh_sfp(BH_OPC_SFPIADD, 0u, t0, t1, 4u);
    bh_sfp_mov(t1, reg);
}

// Loads FP32 `bits` negated into LREG7 (for forward substitution).
BH_INLINE void d_load_neg_f32_l7(uint32_t bits) {
    bh_sfp_set(7u, bits ^ 0x80000000u);
}

// 32x32 tile transpose using UNPACK Haloize + MATH face swap (0,2,1,3).
static void d_transpose_init(uint32_t cb) {
    if (bh_is_unpack()) {
        bh_unpack_reconfig(0u, cb, false);
        bh_cfg_rmw(BH_CFG_UNP_A_OUT, 1u << 8, 1u << 8);
        bh_mop_t m = bh_mop(4u, 1u, BH_TT_DUMMY_SRC(1u));
        m.start = BH_TT_UNPACR(0u, 1u, BH_UNPACR_TILE);
        bh_mop_program(&m);
    }
    if (bh_is_math()) {
        bh_addr_mod(2u, 8u, 0u, 8u);
        bh_tt(BH_TT_SETC16(BH_THREAD_CLR_DVALID, 0u));
        bh_tt(BH_TT_SETRWC(0u, 0u, 0u, BH_RWC_ALL));
    }
}

static void d_transpose_tile(uint32_t cb, uint32_t tile, uint32_t dst) {
    if (bh_is_unpack()) {
        bh_tt(BH_TT_ZERO_ZW(BH_ADC_UNPACK_A | BH_ADC_UNPACK_B, 0xFu));
        bh_unpack_run_a(bh_unpack_addr(cb, tile));
    }
    if (bh_is_math()) {
        const uint32_t op = BH_DST_ACCUM && bh_cbs[cb].format != BH_FMT_UINT16
                                ? BH_TT(BH_OPC_ELWADD, 2u << 14)
                                : BH_TT(BH_OPC_MOVA2D, 2u << 14 | 2u << 12);
        static const uint32_t face_off[4] = {0u, 32u, 16u, 48u};
        for (uint32_t f = 0; f < 4u; ++f) {
            bh_tt(BH_TT_SETC16(BH_THREAD_MATH_DEST_BASE, bh_dst_row(dst) + face_off[f]));
            bh_tt(op);
            bh_tt(op);
            bh_tt(BH_TT_SETRWC(3u, 0u, 0u, BH_RWC_ALL));
        }
        bh_math_dst(0u);
    }
}

static void d_transpose_end(void) {
    if (bh_is_unpack()) {
        bh_tt(BH_TT_STALLWAIT(BH_STALL_CFG, BH_WAIT_UNPACK0));
        bh_cfg_rmw(BH_CFG_UNP_A_OUT, 1u << 8, 0u);
    }
}

// Helpers shared by compute entrypoints.
static void d_copy_tiles(uint32_t cb, uint32_t from, uint32_t to, uint32_t n) {
    bh_reconfig_srca(cb);
    bh_copy_init(cb);
    for (uint32_t t = 0; t < n; ++t) bh_copy_tile(cb, from + t, to + t);
}

static void d_pack_tiles(uint32_t cb, uint32_t to, uint32_t n) {
    bh_tile_regs_commit();
    bh_tile_regs_wait();
    bh_reconfig_pack(cb);
    for (uint32_t t = 0; t < n; ++t) bh_pack_tile_at(t, cb, to + t);
    bh_tile_regs_release();
}

static void d_product(uint32_t xs, uint32_t x, uint32_t matrices, uint32_t matrix, uint32_t across, uint32_t inner) {
    bh_reconfig_srca(matrices);
    bh_reconfig_srcb(xs);
    bh_matmul_init(xs, matrices, 0u, across, 1u, inner);
    for (uint32_t i = 0; i < inner; ++i)
        bh_matmul_block(xs, matrices, x + i, matrix + i * across, 0u, across, 1u, inner);
}

static void d_sign(uint32_t cb) {
    bh_cb_reserve_back(cb, 1u);
    bh_cb_push_back(cb, 1u);
}

static void d_take(uint32_t cb) {
    bh_cb_wait_front(cb, 1u);
    bh_cb_pop_front(cb, 1u);
}

// ================================================================================================
// 1. Decode Step (nn_delta_io.hpp, nn_delta_rows.cpp, nn_delta_state.cpp, nn_delta_step*.hpp/.cpp)
// ================================================================================================
enum {
    DS_SPAN = DELTA_UPDATES == 1 ? 2 : 4,
    DS_TOKENS_OF_PASS = 16 / DS_SPAN,
    DS_WIDE = DELTA_UPDATES * DELTA_RECORD + DELTA_VALUE,
    DS_PIECE_BYTES = 64,
    DS_RAW_PAGES = (DELTA_TAPS - 1 + DELTA_ROWS) * DS_WIDE,
    DS_STEPS_AT = 320,
    DS_STEPS_BYTES = 8192 + 128 * DELTA_VALUE,
    DS_SCALE_TILE = 3,
    DS_KEY_LANE = DELTA_UPDATES == 1 ? 1 : 2,
    DS_KEY_TOKENS = DELTA_UPDATES == 1 ? 5 : 4,
    DS_HALF_STATE = DELTA_STATE / 2,
    DS_KEY_HALF_B = 1 << 12,
    DS_KEY_HALF_A = 1 << 13,
    DS_C_COLUMNS = 256,
    DS_B_COLUMNS = 256 + 64,
    DS_C_LAST = 256 + 128,
    DS_C_WINDOW = 512,
    DS_HOW_MANY = 1023
};

enum {
    DS_JOB_END = 0, DS_JOB_FOLD = 1, DS_JOB_PASS = 2, DS_JOB_FINISH = 3,
    DS_IS_EMPTY = 1, DS_IS_LAST = 4, DS_JOB_WITHOUT_KEYS = 4, DS_JOB_KEYS = 5
};

enum {
    DSCB_RAW = 0, DSCB_TAPS = 1, DSCB_RATES = 5, DSCB_DECAY = 6, DSCB_SCALE = 8,
    DSCB_STATE = 9, DSCB_STATE_EXACT = 10, DSCB_PAIRS = 11, DSCB_ERRORS = 12,
    DSCB_TURNED = 13, DSCB_X = 14, DSCB_XW = 15, DSCB_OUT = 16, DSCB_FACTORS = 17,
    DSCB_KEPT = 18, DSCB_KEYS = 19, DSCB_PARTS = 20, DSCB_COEFS = 21, DSCB_HERE = 22,
    DSCB_FILED = 23, DSCB_JOB = 24, DSCB_AGAIN = 25, DSCB_HEAD = 26, DSCB_FOLDED = 27,
    DSCB_FRESH = 28, DSCB_PIECE = 29, DSCB_HALF = 30
};

_Static_assert(DELTA_UPDATES < DS_SPAN && 32 % DS_WIDE == 0 && DELTA_KEY % 2 == 0 && DELTA_VALUE % 2 == 0,
               "invalid step geometry");

BH_INLINE uint32_t ds_me(void) {
    return (bh_me() - NN_FIRST) / NN_PERIOD * NN_SHARE + (bh_me() - NN_FIRST) % NN_PERIOD;
}
BH_INLINE uint32_t ds_my_head(void) { return ds_me() % NN_HEADS; }
BH_INLINE uint32_t ds_my_lane(void) { return ds_me() / NN_HEADS; }
BH_INLINE uint32_t ds_peer(uint32_t lane) {
    const uint32_t i = lane * NN_HEADS + ds_my_head();
    return NN_FIRST + i / NN_SHARE * NN_PERIOD + i % NN_SHARE;
}
BH_INLINE bool ds_sharing_keys(BH_L1_PTR table) {
    return NN_KEYS_BESIDE && table[1] == 1u && table[0] == DS_KEY_TOKENS;
}
BH_INLINE bool ds_is_query(uint32_t r) { return r % DS_SPAN == DS_SPAN - 1u; }
BH_INLINE uint32_t ds_row_of(uint32_t j) { return (j / DELTA_UPDATES) * DS_SPAN + j % DELTA_UPDATES; }

typedef struct {
    BH_L1_PTR table;
    uint32_t row, tokens, run;
} ds_runs_t;

static ds_runs_t ds_runs_init(BH_L1_PTR table) { return (ds_runs_t){table, 0u, 0u, ~0u}; }
static bool ds_runs_next(ds_runs_t *r) {
    BH_L1_PTR first = r->table + 4u + 3u * DELTA_ROWS;
    do {
        r->row += r->tokens;
        if (++r->run >= r->table[1]) return false;
        for (r->tokens = 1u; r->row + r->tokens < r->table[0] && first[r->row + r->tokens] == r->row; ++r->tokens) {}
    } while (r->run % NN_LANES != ds_my_lane());
    return true;
}
BH_INLINE bool ds_runs_four(const ds_runs_t *r) {
    return DELTA_UPDATES == 3 && DELTA_ROWS >= 4 && DELTA_ROWS <= 8 && r->tokens == 4u && r->table[1] == 1u;
}
BH_INLINE bool ds_runs_five(const ds_runs_t *r) {
    return DELTA_UPDATES == 1 && DELTA_ROWS == 8 && r->tokens == 5u && r->table[1] == 1u;
}
BH_INLINE uint32_t ds_runs_pos(const ds_runs_t *r) { return r->table[4u + DELTA_ROWS + r->row]; }
BH_INLINE uint32_t ds_runs_slot(const ds_runs_t *r) { return r->table[4u + 2u * DELTA_ROWS + r->row]; }

BH_INLINE uint32_t ds_source(uint32_t head, uint32_t u, uint32_t t) {
    if (t < DELTA_KEY) return NN_AT_Q + (head / NN_FANS) * DELTA_KEY + t;
    if (t < 2u * DELTA_KEY) return NN_AT_K + (head / NN_FANS * DELTA_UPDATES + u) * DELTA_KEY + t - DELTA_KEY;
    return NN_AT_V + (head * DELTA_UPDATES + u) * DELTA_VALUE + t - 2u * DELTA_KEY;
}

static void ds_first_rows(uint32_t n, uint32_t line, uint32_t tile, uint32_t count, uint32_t to) {
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t at = line + ((tile + i) % NN_EACH) * 512u;
        const uint64_t src_base = bh_core_addr((tile + i) / NN_EACH, at);
        for (uint32_t r = 0; r < n; ++r) {
            const uint32_t dest = to + 64u * i + r * DS_WIDE * DS_PIECE_BYTES;
            bh_noc_async_read(src_base + 32u * r, dest, 32u);
            bh_noc_async_read(src_base + 32u * r + 256u, dest + 32u, 32u);
        }
    }
}

BH_INLINE BH_L1_PTR ds_rate_ptr(uint32_t tile, uint32_t j) {
    return bh_l1(tile) + (j / 8u) * 16u + (j % 8u) * 2u;
}

static void ds_tell(uint32_t job, uint32_t n, uint32_t row, uint32_t flags) {
    bh_cb_reserve_back(DSCB_JOB, 1u);
    BH_L1_PTR words = bh_l1(bh_cb_write_ptr(DSCB_JOB));
    words[0] = job;
    words[1] = n;
    words[2] = row;
    words[3] = flags;
    bh_settle(bh_cb_write_ptr(DSCB_JOB) + 12u);
    bh_cb_push_back(DSCB_JOB, 1u);
}

// ---- nn_delta_rows_main (NoC 1) ----
enum { DSR_TALL = (DELTA_ROWS > 8), DSR_LINE_TILE = DSR_TALL ? 2048 : 512 };

BH_INLINE uint32_t dsr_inside(uint32_t row, uint32_t half) {
    return DSR_TALL ? d_within(row, half, 32u) : 256u * half + 32u * row;
}

static void dsr_bring(uint32_t line, uint32_t tile, uint32_t count, uint32_t r, uint32_t m, uint32_t to) {
    while (count) {
        const uint32_t first = tile % NN_EACH, some = NN_EACH - first < count ? NN_EACH - first : count;
        const uint64_t core_base = bh_core_addr(tile / NN_EACH, line);
        for (uint32_t t = 0; t < some; ++t) {
            for (uint32_t i = 0; i < m; ++i) {
                for (uint32_t half = 0; half < 2u; ++half) {
                    bh_noc_async_read(core_base + (first + t) * DSR_LINE_TILE + dsr_inside(r + i, half),
                                      to + i * DS_WIDE * DS_PIECE_BYTES + 64u * t + 32u * half, 32u);
                }
            }
        }
        tile += some;
        count -= some;
        to += 64u * some;
    }
}

static void dsr_get_keys(void) {
    const uint32_t flag = bh_semaphore_addr(DS_KEY_LANE - 1u), owner = ds_peer(0u);
    const uint32_t parts = bh_cb_write_ptr(DSCB_PARTS), pairs = bh_cb_write_ptr(DSCB_PAIRS);
    d_until(flag, 1u);
    bh_noc_async_read(bh_core_addr(owner, parts), parts, ((DS_KEY_TOKENS * DS_WIDE + 31u) / 32u) * 4096u);
    d_until(flag, 2u);
    bh_noc_async_read(bh_core_addr(owner, pairs), pairs, 4096u);
    bh_noc_read_barrier();
    bh_cb_reserve_back(DSCB_PARTS, 4u);
    bh_cb_push_back(DSCB_PARTS, 4u);
    bh_cb_reserve_back(DSCB_PAIRS, 1u);
    bh_cb_push_back(DSCB_PAIRS, 1u);
    bh_cb_wait_front(DSCB_COEFS, DELTA_KEY);
    const uint32_t x = bh_cb_read_ptr(DSCB_COEFS);
    if (DELTA_UPDATES == 1) {
        const uint64_t to = bh_core_addr(owner, x);
        for (uint32_t t = 0; t < DELTA_KEY; ++t) bh_noc_async_write(x + 4096u * t, to + 4096u * t, 2048u);
    } else {
        bh_noc_async_write(x, bh_core_addr(owner, x), DELTA_KEY * 4096u);
    }
    bh_tell(owner, flag, 1u);
    bh_noc_atomic_barrier();
}

static void dsr_ask_for_keys(void) {
    const uint32_t flag = bh_semaphore_addr(DS_KEY_LANE - 1u), helper = ds_peer(DS_KEY_LANE);
    bh_cb_wait_front(DSCB_PARTS, 4u);
    bh_raise(helper, flag, 1u);
    bh_cb_wait_front(DSCB_PAIRS, 1u);
    bh_raise(helper, flag, 1u);
    d_until(flag, 1u);
    d_sign(DSCB_AGAIN);
    bh_noc_atomic_barrier();
}

void nn_delta_rows_main(uint32_t risc) {
    bh_mover_init(risc);
    bh_invalidate_l1();
    const uint32_t line = bh_get_common_arg_u32(0u), out = bh_get_common_arg_u32(1u);
    BH_L1_PTR table = bh_l1(bh_get_common_arg_u32(2u));
    const uint32_t matrix = bh_get_common_arg_u32(4u), weights = bh_get_common_arg_u32(5u);
    const uint32_t states = bh_cb_write_ptr(DSCB_STATE_EXACT);
    const uint32_t head = ds_my_head();
    ds_runs_t brought = ds_runs_init(table), now = ds_runs_init(table);
    if (!ds_runs_next(&brought)) {
        if (ds_my_lane() == DS_KEY_LANE && ds_sharing_keys(table)) dsr_get_keys();
        return;
    }

    const uint32_t rates = bh_cb_write_ptr(DSCB_RATES), raw = bh_cb_write_ptr(DSCB_RAW), pieces = bh_cb_write_ptr(DSCB_PIECE);
    bh_noc_read_set_trid(1u);
    bh_noc_async_read(d_dram_page(weights, NN_WEIGHTS, head, 0u), rates + 192u, 320u);
    uint32_t number = 0u, asked = 0u;
    const bool together = DELTA_ROWS == 1 && DELTA_UPDATES == 1;

    for (uint32_t k = 0u;; ++k) {
        if (k == 0u || ds_runs_next(&brought)) {
            const uint32_t idx = asked++;
            const uint32_t r = brought.row, m = brought.tokens;
            const uint32_t to = raw + ((idx % NN_AHEAD) * DS_RAW_PAGES + (DELTA_TAPS - 1u) * DS_WIDE) * DS_PIECE_BYTES;
            bh_noc_read_set_trid(2u);
            if (idx >= NN_AHEAD) d_take(DSCB_AGAIN);
            if (together || ds_runs_five(&brought)) {
                const uint32_t n = together ? 1u : 5u;
                ds_first_rows(n, line, ds_source(head, 0u, 2u * DELTA_KEY), DELTA_VALUE, to + 2u * DELTA_KEY * DS_PIECE_BYTES);
                ds_first_rows(n, line, NN_AT_Z + head * DELTA_VALUE, DELTA_VALUE, to + DELTA_RECORD * DS_PIECE_BYTES);
            } else if (ds_runs_four(&brought)) {
                for (uint32_t u = 0; u < DELTA_UPDATES; ++u)
                    ds_first_rows(4u, line, ds_source(head, u, 2u * DELTA_KEY), DELTA_VALUE,
                                  to + (u * DELTA_RECORD + 2u * DELTA_KEY) * DS_PIECE_BYTES);
                ds_first_rows(4u, line, ds_source(head, 0u, 0u), DELTA_KEY, to + (DELTA_UPDATES - 1u) * DELTA_RECORD * DS_PIECE_BYTES);
                ds_first_rows(4u, line, NN_AT_Z + head * DELTA_VALUE, DELTA_VALUE, to + DELTA_UPDATES * DELTA_RECORD * DS_PIECE_BYTES);
            } else {
                for (uint32_t u = 0; u < DELTA_UPDATES; ++u) {
                    dsr_bring(line, ds_source(head, u, DELTA_KEY), DELTA_KEY, r, m, to + (u * DELTA_RECORD + DELTA_KEY) * DS_PIECE_BYTES);
                    dsr_bring(line, ds_source(head, u, 2u * DELTA_KEY), DELTA_VALUE, r, m, to + (u * DELTA_RECORD + 2u * DELTA_KEY) * DS_PIECE_BYTES);
                }
                dsr_bring(line, ds_source(head, 0u, 0u), DELTA_KEY, r, m, to + (DELTA_UPDATES - 1u) * DELTA_RECORD * DS_PIECE_BYTES);
                dsr_bring(line, NN_AT_Z + head * DELTA_VALUE, DELTA_VALUE, r, m, to + DELTA_UPDATES * DELTA_RECORD * DS_PIECE_BYTES);
            }
            if (!idx) {
                bh_noc_read_barrier_trid(1u);
                number = bh_l1(rates)[48];
            }
            for (uint32_t i = 0; i < 1u + DELTA_UPDATES; ++i) {
                const uint32_t c = i ? number * DELTA_UPDATES + i - 1u : number;
                const uint32_t tile = (i ? NN_AT_B : NN_AT_A) + c / 32u;
                const uint64_t src_base = bh_core_addr(tile / NN_EACH, line + (tile % NN_EACH) * DSR_LINE_TILE);
                for (uint32_t row = 0; row < m; ++row)
                    bh_noc_async_read(src_base + dsr_inside(r + row, (c / 16u) % 2u),
                                      pieces + 32u * (((idx % NN_AHEAD) * DELTA_ROWS + row) * (1u + DELTA_UPDATES) + i), 32u);
            }
            const bool first = DELTA_UPDATES == 1 && m > 2u;
            if (first) bh_noc_read_barrier_trid(2u);
            if (ds_runs_pos(&brought)) {
                const uint32_t at = 4096u * (DELTA_STATE - DS_HALF_STATE);
                bh_noc_read_set_trid(3u + idx % NN_AHEAD);
                bh_noc_async_read(d_dram_page(matrix, DELTA_PAGE_BYTES, ds_runs_slot(&brought) * NN_HEADS + head, DELTA_STATE_AT + at),
                                  states + (idx % NN_AHEAD) * 4096u * DELTA_STATE + at, 4096u * DS_HALF_STATE);
            }
            if (!first) bh_noc_read_barrier_trid(2u);
            d_sign(DSCB_HERE);
        }
        if (!ds_runs_next(&now)) break;
        const uint32_t m = now.tokens;
        for (uint32_t done = 0; done < m; done += DS_TOKENS_OF_PASS) {
            const uint32_t some = m - done < DS_TOKENS_OF_PASS ? m - done : DS_TOKENS_OF_PASS;
            bh_invalidate_l1();
            bh_cb_reserve_back(DSCB_RATES, 1u);
            for (uint32_t j = 0; j < some * DELTA_UPDATES; ++j) {
                BH_L1_PTR to = ds_rate_ptr(bh_cb_write_ptr(DSCB_RATES), j);
                const uint32_t i = (j % DELTA_UPDATES) ? (1u + j % DELTA_UPDATES) : 0u;
                const uint32_t col = i ? number * DELTA_UPDATES + i - 1u : number;
                const uint32_t p_addr = pieces + 32u * (((k % NN_AHEAD) * DELTA_ROWS + done + j / DELTA_UPDATES) * (1u + DELTA_UPDATES) + i);
                to[0] = (j % DELTA_UPDATES) ? bh_f32_to_u32(-1e4f)
                                            : ((uint32_t)((volatile uint16_t *)(uintptr_t)p_addr)[number % 16u]) << 16;
                to[1] = ((uint32_t)((volatile uint16_t *)(uintptr_t)p_addr)[col % 16u]) << 16;
                bh_settle((uint32_t)(uintptr_t)(to + 1u));
            }
            bh_cb_push_back(DSCB_RATES, 1u);
            if (!done) {
                // Trigger fetch of next run if any by letting the next iteration check `ds_runs_next(&brought)`.
                bh_noc_read_barrier_trid(3u + k % NN_AHEAD);
                d_sign(DSCB_HALF);
            }
            if (ds_sharing_keys(table)) dsr_ask_for_keys();
            bh_cb_wait_front(DSCB_OUT, DELTA_VALUE);
            const uint32_t from = bh_cb_read_ptr(DSCB_OUT);
            for (uint32_t v = 0; v < DELTA_VALUE; ++v) {
                const uint32_t tile = head * DELTA_VALUE + v;
                const uint64_t to = bh_core_addr(tile / NN_OUT_EACH, out + (tile % NN_OUT_EACH) * DSR_LINE_TILE);
                for (uint32_t t = 0; t < some; ++t) {
                    for (uint32_t half = 0; half < 2u; ++half) {
                        bh_noc_async_write(from + 2048u * v + d_within((t + 1u) * DS_SPAN - 1u, half, 32u),
                                           to + dsr_inside(now.row + done + t, half), 32u);
                    }
                }
            }
            bh_noc_writes_flushed();
            bh_cb_pop_front(DSCB_OUT, DELTA_VALUE);
        }
        // Only one run is prefetched ahead on the very first step; subsequent runs are prefetched inside the loop?
        // Actually `k` loop above runs `fetch` at top when `k==0` or `ds_runs_next(&brought)` succeeds!
        // Note: on k==0 we already fetched run 0; on k==1 we fetch run 1 before running `now` for run 1, matching `ahead == 1` or pipelined fetch.
    }
    bh_noc_read_set_trid(0u);
    bh_noc_write_barrier();
}

// ---- nn_delta_state_main (NoC 0) ----
enum {
    DSS_OF_ROWS = 1,
    DSS_OF_STATE = DSS_OF_ROWS + NN_AHEAD,
    DSS_OF_WINDOW = DSS_OF_STATE + NN_AHEAD,
    DSS_OF_HEAD = DSS_OF_WINDOW + NN_AHEAD,
    DSS_OF_ERRORS = DSS_OF_HEAD + NN_AHEAD
};

static void dss_ask_page(uint32_t matrix, uint32_t page, uint32_t j, uint32_t n, uint32_t to, uint32_t errors_trid) {
    const uint64_t from = d_dram_page(matrix, DELTA_PAGE_BYTES, page, d_kept_at(j));
    if (n == 32u || DELTA_ROWS != 32 || DELTA_UPDATES != 1) {
        if (n > 16u) bh_noc_async_read(from, to, 4096u * DELTA_KEY);
        else for (uint32_t t = 0; t < DELTA_KEY; ++t) bh_noc_async_read(from + 4096u * t, to + 4096u * t, 2048u);
    } else {
        const uint32_t first = n > 16u ? 2048u : 0u, part = 64u * (n - (first ? 16u : 0u));
        for (uint32_t t = 0; t < DELTA_KEY; ++t) {
            const uint32_t offset = 4096u * t;
            if (first) bh_noc_async_read(from + offset, to + offset, first);
            for (uint32_t half = 0; half < 2u; ++half)
                bh_noc_async_read(from + offset + first + 1024u * half, to + offset + first + 1024u * half, part);
        }
    }
    if (DELTA_ROWS == 1 && DELTA_UPDATES == 1 && errors_trid) return;
    if (errors_trid) bh_noc_read_set_trid(errors_trid);
    if (n == 32u) {
        bh_noc_async_read(from + 4096u * DELTA_KEY, to + 4096u * DELTA_KEY, 4096u * DELTA_VALUE);
        return;
    }
    for (uint32_t t = DELTA_KEY; t < DELTA_KEPT_TILES; ++t) {
        for (uint32_t face = 0; face < 4u; ++face) {
            const uint32_t top = (face / 2u) * 16u, some = n <= top ? 0u : (n - top < 16u ? n - top : 16u);
            const uint32_t offset = 4096u * t + 1024u * face;
            if (some) bh_noc_async_read(from + offset, to + offset, 64u * some);
            d_clear_l1(to + offset + 64u * some, 64u * (16u - some));
        }
    }
}

static void dss_file_dram(uint32_t from, uint32_t tiles, uint32_t n, uint32_t g, uint32_t matrix, uint32_t page, uint32_t base_off) {
    for (uint32_t j = 0; j < n;) {
        const uint64_t there = d_dram_page(matrix, DELTA_PAGE_BYTES, page, d_kept_at(g + j) + base_off);
        do {
            for (uint32_t t = 0; t < tiles; ++t) {
                for (uint32_t half = 0; half < 2u; ++half) {
                    bh_noc_async_write(from + 4096u * t + d_within(ds_row_of(j), half, 64u),
                                       there + 4096u * t + d_within((g + j) % 32u, half, 64u), 64u);
                }
            }
        } while (++j < n && (g + j) % 32u);
    }
}

static void dss_file_l1(uint32_t from, uint32_t tiles, uint32_t n, uint32_t g, uint64_t there) {
    for (uint32_t j = 0; j < n; ++j) {
        for (uint32_t t = 0; t < tiles; ++t) {
            for (uint32_t half = 0; half < 2u; ++half) {
                bh_noc_async_write(from + 4096u * t + d_within(ds_row_of(j), half, 64u),
                                   there + 4096u * t + d_within((g + j) % 32u, half, 64u), 64u);
            }
        }
    }
}

static void dss_window_decays(BH_L1_PTR to, const uint32_t *c, uint32_t n) {
    const uint32_t last = n ? c[n - 1u] : 0u;
    for (uint32_t i = 0; n && i < 32u; ++i) {
        const uint32_t x = i < n ? d_floating(last - c[i]) : DELTA_NEVER;
        for (uint32_t l = 0; l < 4u; ++l) to[DS_C_WINDOW + (i / 16u) * 256u + 16u * l + i % 16u] = x;
    }
    const uint32_t flast = d_floating(last);
    for (uint32_t i = 0; i < 64u; ++i) to[DS_C_LAST + i] = flast;
}

static void dss_pass_decays(BH_L1_PTR to, uint32_t m, uint32_t *sums) {
    bh_cb_wait_front(DSCB_FACTORS, 1u);
    bh_invalidate_l1();
    const uint32_t rows_up = (m * DS_SPAN + 3u) / 4u * 4u;
    for (uint32_t row = 0, sum = 0; row < rows_up; ++row) {
        const uint32_t t = row / DS_SPAN, u = row % DS_SPAN, j = t * DELTA_UPDATES + u;
        uint32_t x = 0u, b = 0u;
        if (t < m && u < DELTA_UPDATES) {
            BH_L1_PTR from = ds_rate_ptr(bh_cb_read_ptr(DSCB_FACTORS), j);
            sum += d_fixed(from[0]);
            sums[j] = sum;
            b = from[1];
        } else if (t < m && ds_is_query(row)) {
            b = bh_f32_to_u32(1.0f);
        }
        if (t < m) x = d_floating(sum);
        for (uint32_t i = 0; i < 16u; i += 2u) to[16u * row + i] = x, to[16u * row + i + 1u] = b;
        for (uint32_t l = 0; l < 4u; ++l) {
            to[DS_C_COLUMNS + 16u * l + row] = x;
            to[DS_B_COLUMNS + 16u * l + row] = ds_is_query(row) ? 0u : b;
        }
    }
    bh_cb_pop_front(DSCB_FACTORS, 1u);
}

static void dss_send_decays(BH_L1_PTR tile, uint32_t in_window) {
    tile[DS_HOW_MANY] = in_window;
    bh_settle((uint32_t)(uintptr_t)&tile[DS_HOW_MANY]);
    bh_cb_push_back(DSCB_DECAY, 1u);
}

static void dss_help(uint32_t head, uint32_t states, BH_L1_PTR decays) {
    const uint32_t flag = bh_semaphore_addr(0u), owner = ds_peer(0u), window = bh_cb_write_ptr(DSCB_KEPT);
    d_until(flag, 1u);
    const uint32_t n = *bh_l1(flag) - 1u;
    if (!n) return;
    bh_noc_async_read(bh_core_addr(owner, head), head, DELTA_HEAD_BYTES);
    bh_noc_read_barrier();
    bh_noc_async_read(bh_core_addr(owner, window), window, 4096u * DELTA_KEPT_TILES);
    bh_noc_async_read(bh_core_addr(owner, states), states, 4096u * DELTA_STATE);
    ds_tell(DS_JOB_FOLD, bh_l1(head)[0] ? 0u : DS_IS_EMPTY, 0u, 0u);
    uint32_t c[32];
    for (uint32_t i = 0; i < n; ++i) c[i] = bh_l1(head)[16u + i];
    bh_cb_reserve_back(DSCB_DECAY, 1u);
    dss_window_decays(decays, c, n);
    dss_send_decays(decays, n);
    bh_noc_read_barrier();
    bh_cb_reserve_back(DSCB_KEPT, DELTA_KEPT_TILES);
    bh_cb_push_back(DSCB_KEPT, DELTA_KEPT_TILES);
    bh_cb_reserve_back(DSCB_STATE_EXACT, DELTA_STATE);
    bh_cb_push_back(DSCB_STATE_EXACT, DELTA_STATE);
    d_take(DSCB_FOLDED);
    bh_noc_async_write(states, bh_core_addr(owner, states), 4096u * DELTA_STATE);
    bh_tell(owner, flag, 1u);
}

typedef struct { uint32_t base, old, window; bool full; } dss_found_t;

void nn_delta_state_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t start = bh_clock();
    const uint32_t conv = bh_get_common_arg_u32(3u), matrix = bh_get_common_arg_u32(4u), weights = bh_get_common_arg_u32(5u);
    BH_L1_PTR table = bh_l1(bh_get_common_arg_u32(2u));
    bh_invalidate_l1();
    const uint32_t raw = bh_cb_write_ptr(DSCB_RAW), states = bh_cb_write_ptr(DSCB_STATE_EXACT);
    const uint32_t heads_at = bh_cb_write_ptr(DSCB_HEAD), keys = bh_cb_read_ptr(DSCB_KEYS), errors = bh_cb_read_ptr(DSCB_ERRORS);
    BH_L1_PTR decays = bh_l1(bh_cb_write_ptr(DSCB_DECAY));
    const bool together = DELTA_ROWS == 1 && DELTA_UPDATES == 1;

    ds_runs_t asked = ds_runs_init(table), now = ds_runs_init(table), after = ds_runs_init(table);
    uint32_t next = 0u;

    // Helper block for asking one run.
    for (uint32_t pass_ask = 0u; pass_ask < 1u; ++pass_ask) {
        if (!ds_runs_next(&asked)) break;
        const uint32_t k = next++, p = ds_runs_pos(&asked), page = ds_runs_slot(&asked) * NN_HEADS + ds_my_head();
        if (p) {
            bh_noc_read_set_trid(DSS_OF_HEAD + k % NN_AHEAD);
            bh_noc_async_read(d_dram_page(matrix, DELTA_PAGE_BYTES, page, 0u), heads_at + (k % NN_AHEAD) * DELTA_HEAD_BYTES, DELTA_HEAD_BYTES);
        }
        bh_noc_read_set_trid(DSS_OF_ROWS + k % NN_AHEAD);
        for (uint32_t i = 0; i < DELTA_TAPS - 1u; ++i) {
            const uint32_t raw_row_addr = raw + ((k % NN_AHEAD) * DS_RAW_PAGES + i * DS_WIDE) * DS_PIECE_BYTES;
            const uint32_t there = p + i >= DELTA_TAPS - 1u ? DELTA_RAW_BYTES : 0u;
            if (there)
                bh_noc_async_read(d_dram_page(conv, DELTA_RING * DELTA_RAW_BYTES, page, ((p + i - (DELTA_TAPS - 1u)) % DELTA_RING) * DELTA_RAW_BYTES),
                                  raw_row_addr, DELTA_RAW_BYTES);
            d_clear_l1(raw_row_addr + there, DS_WIDE * DS_PIECE_BYTES - there);
        }
        if (!k) {
            const uint64_t from = d_dram_page(weights, NN_WEIGHTS, ds_my_head(), DS_STEPS_AT);
            const uint32_t to = bh_cb_write_ptr(DSCB_TAPS);
            if (DELTA_ROWS > 1 && DELTA_UPDATES == 1 && DS_WIDE == 16 && asked.tokens == 1u && table[1] <= NN_LANES) {
                for (uint32_t t = 0; t < DELTA_TAPS; ++t) bh_noc_async_read(from + t * 2048u, to + t * 2048u, 1024u);
                bh_noc_async_read(from + 8192u, to + 8192u, 128u * DELTA_VALUE);
            } else {
                bh_noc_async_read(from, to, DS_STEPS_BYTES);
            }
        }
        if (together || ds_runs_five(&asked)) {
            const uint32_t n = together ? 1u : 5u;
            const uint32_t line = bh_get_common_arg_u32(0u);
            const uint32_t dest = raw + ((k % NN_AHEAD) * DS_RAW_PAGES + (DELTA_TAPS - 1u) * DS_WIDE) * DS_PIECE_BYTES;
            ds_first_rows(n, line, ds_source(ds_my_head(), 0u, 0u), DELTA_KEY, dest);
            ds_first_rows(n, line, ds_source(ds_my_head(), 0u, DELTA_KEY), DELTA_KEY, dest + DELTA_KEY * DS_PIECE_BYTES);
        } else if (ds_runs_four(&asked)) {
            const uint32_t line = bh_get_common_arg_u32(0u);
            const uint32_t dest = raw + ((k % NN_AHEAD) * DS_RAW_PAGES + (DELTA_TAPS - 1u) * DS_WIDE) * DS_PIECE_BYTES;
            for (uint32_t u = 0; u < DELTA_UPDATES; ++u)
                ds_first_rows(4u, line, ds_source(ds_my_head(), u, DELTA_KEY), DELTA_KEY,
                              dest + (u * DELTA_RECORD + DELTA_KEY) * DS_PIECE_BYTES);
        }
        if (p && k) {
            bh_noc_read_set_trid(DSS_OF_STATE + k % NN_AHEAD);
            bh_noc_async_read(d_dram_page(matrix, DELTA_PAGE_BYTES, page, DELTA_STATE_AT),
                              states + (k % NN_AHEAD) * 4096u * DELTA_STATE, 4096u * (DELTA_STATE - DS_HALF_STATE));
        }
    }

    if (!ds_runs_next(&after) && NN_TOLD) {
        while (bh_clock() - start < (uint32_t)NN_READING * table[1]) {}
        bh_ring_resume(bh_me(), NN_TOLD, NN_COMMONS - 3u * NN_TOLD);
    }
    const bool pair = NN_HELPER && table[1] == 1u && table[0] == 4u, beside = ds_sharing_keys(table);
    if (pair && ds_my_lane() == 1u) dss_help(heads_at, states, decays);
    if (beside && ds_my_lane() == DS_KEY_LANE) ds_tell(DS_JOB_KEYS, DS_KEY_TOKENS, 0u, 0u);

    dss_found_t found = {0};
    for (uint32_t k = 0u; ds_runs_next(&now); ++k) {
        const uint32_t p = ds_runs_pos(&now), m = now.tokens, page = ds_runs_slot(&now) * NN_HEADS + ds_my_head();
        BH_L1_PTR kept = bh_l1(heads_at + (k % NN_AHEAD) * DELTA_HEAD_BYTES);
        const bool more = ds_runs_next(&after);
        ds_tell(beside ? DS_JOB_WITHOUT_KEYS : DS_JOB_PASS, m < DS_TOKENS_OF_PASS ? m : DS_TOKENS_OF_PASS, 0u, 0u);
        if (together) {
            bh_noc_read_barrier_trid(DSS_OF_ROWS + k % NN_AHEAD);
            if (!k) bh_cb_push_back(DSCB_TAPS, 5u);
            d_take(DSCB_HERE);
            bh_cb_reserve_back(DSCB_RAW, DS_RAW_PAGES);
            bh_cb_push_back(DSCB_RAW, DS_RAW_PAGES);
        }
        if (!k) {
            bh_noc_read_barrier_trid(DSS_OF_HEAD + k % NN_AHEAD);
            const uint32_t base = p ? kept[0] : 0u, old = (p - base) * DELTA_UPDATES, small = m * DELTA_UPDATES;
            found = (dss_found_t){base, old, bh_cb_write_ptr(DSCB_KEPT), old && old + small > 32u};
            bh_noc_read_set_trid(DSS_OF_WINDOW + k % NN_AHEAD);
            if (old) dss_ask_page(matrix, page, 0u, old < 32u ? old : 32u, found.window, DSS_OF_ERRORS + k % NN_AHEAD);
            else if (m > DS_TOKENS_OF_PASS)
                for (uint32_t v = 0; v < DELTA_VALUE; ++v) d_clear_l1(found.window + 4096u * (DELTA_KEY + v), 4096u);
            if (p) {
                bh_noc_read_set_trid(DSS_OF_STATE + k % NN_AHEAD);
                bh_noc_async_read(d_dram_page(matrix, DELTA_PAGE_BYTES, page, DELTA_STATE_AT),
                                  states + (k % NN_AHEAD) * 4096u * DELTA_STATE, 4096u * (DELTA_STATE - DS_HALF_STATE));
            }
        }
        if (!together) {
            bh_noc_read_barrier_trid(DSS_OF_ROWS + k % NN_AHEAD);
            if (!k) bh_cb_push_back(DSCB_TAPS, 5u);
            d_take(DSCB_HERE);
            bh_cb_reserve_back(DSCB_RAW, DS_RAW_PAGES);
            bh_cb_push_back(DSCB_RAW, DS_RAW_PAGES);
        }
        const uint32_t base = found.base, old = found.old;
        const bool full = found.full;
        uint32_t window = found.window;
        bool nothing = !base;
        const bool away = pair && full && old <= 32u;
        if (pair && !away) bh_raise(ds_peer(1u), bh_semaphore_addr(0u), 1u);
        for (uint32_t b = 0; full && !away && 32u * b < old; ++b)
            ds_tell(DS_JOB_FOLD, !b && nothing ? DS_IS_EMPTY : 0u, 0u, 0u);
        ds_tell(DS_JOB_FINISH, (nothing && !full ? DS_IS_EMPTY : 0u) | (m <= DS_TOKENS_OF_PASS ? DS_IS_LAST : 0u), 0u, 0u);
        uint32_t c[32], count = full ? 0u : old, filed = count, before = 0u;
        for (uint32_t i = 0; i < count; ++i) c[i] = kept[16u + i];

        for (uint32_t done = 0; done < m; done += DS_TOKENS_OF_PASS) {
            const uint32_t some = m - done < DS_TOKENS_OF_PASS ? m - done : DS_TOKENS_OF_PASS, mine = some * DELTA_UPDATES;
            const bool last = done + some >= m, over = done && count + mine > 32u;
            if (done) {
                ds_tell(DS_JOB_PASS, some, done, 0u);
                if (over) ds_tell(DS_JOB_FOLD, nothing ? DS_IS_EMPTY : 0u, 0u, 0u);
                nothing = nothing && !over;
                ds_tell(DS_JOB_FINISH, (nothing ? DS_IS_EMPTY : 0u) | (last ? DS_IS_LAST : 0u), 0u, 0u);
            }
            const uint32_t seen = over ? 0u : count;
            uint32_t sums[32];
            bh_cb_reserve_back(DSCB_DECAY, 1u);
            dss_window_decays(decays, c, seen);
            dss_pass_decays(decays, DELTA_ROWS == 1 ? 1u : some, sums);
            dss_send_decays(decays, seen);
            if (!done) bh_noc_read_barrier_trid(DSS_OF_WINDOW + k % NN_AHEAD);
            if (seen) {
                const uint32_t n_push = done ? DELTA_KEPT_TILES : DELTA_KEY;
                bh_cb_reserve_back(DSCB_KEPT, n_push);
                bh_cb_push_back(DSCB_KEPT, n_push);
            }
            if (together && old) {
                bh_noc_read_set_trid(DSS_OF_ERRORS);
                if (old == 32u) {
                    bh_noc_async_read(d_dram_page(matrix, DELTA_PAGE_BYTES, page, d_kept_at(0u) + 4096u * DELTA_KEY),
                                      window + 4096u * DELTA_KEY, 4096u * DELTA_VALUE);
                } else {
                    for (uint32_t t = DELTA_KEY; t < DELTA_KEPT_TILES; ++t) {
                        for (uint32_t face = 0; face < 4u; ++face) {
                            const uint32_t top = (face / 2u) * 16u, s_n = old <= top ? 0u : (old - top < 16u ? old - top : 16u);
                            const uint32_t off = 4096u * t + 1024u * face;
                            if (s_n) bh_noc_async_read(d_dram_page(matrix, DELTA_PAGE_BYTES, page, d_kept_at(0u) + off), window + off, 64u * s_n);
                            d_clear_l1(window + off + 64u * s_n, 64u * (16u - s_n));
                        }
                    }
                }
            }
            if (away) {
                bh_noc_read_barrier_trid(DSS_OF_ERRORS);
                bh_noc_read_barrier_trid(DSS_OF_STATE);
                d_take(DSCB_HALF);
                bh_raise(ds_peer(1u), bh_semaphore_addr(0u), old + 1u);
            }
            d_take(DSCB_FILED);
            dss_file_dram(keys, DELTA_KEY, mine, filed, matrix, page, 0u);
            if (!done) {
                for (uint32_t i = 0; i < m; ++i) {
                    const uint32_t from = raw + ((k % NN_AHEAD) * DS_RAW_PAGES + (DELTA_TAPS - 1u + i) * DS_WIDE) * DS_PIECE_BYTES;
                    const uint64_t to = d_dram_page(conv, DELTA_RING * DELTA_RAW_BYTES, page, ((p + i) % DELTA_RING) * DELTA_RAW_BYTES);
                    if (DELTA_UPDATES == 1) {
                        bh_noc_async_write(from, to, DELTA_RAW_BYTES);
                    } else {
                        for (uint32_t u = 0; u < DELTA_UPDATES; ++u) {
                            const uint32_t at = u * DELTA_RECORD * DS_PIECE_BYTES, q = DELTA_KEY * DS_PIECE_BYTES;
                            bh_noc_async_write(from + (DELTA_UPDATES - 1u) * DELTA_RECORD * DS_PIECE_BYTES, to + at, q);
                            bh_noc_async_write(from + at + q, to + at + q, DELTA_RECORD * DS_PIECE_BYTES - q);
                        }
                    }
                }
                if (away) {
                    d_until(bh_semaphore_addr(0u), 1u);
                } else {
                    bh_noc_read_barrier_trid(DSS_OF_ERRORS + k % NN_AHEAD);
                    if (seen) {
                        bh_cb_reserve_back(DSCB_KEPT, DELTA_VALUE);
                        bh_cb_push_back(DSCB_KEPT, DELTA_VALUE);
                    }
                    bh_noc_read_barrier_trid(DSS_OF_STATE + k % NN_AHEAD);
                    d_take(DSCB_HALF);
                }
                if (NN_TOLD && !more) bh_ring_resume(bh_me(), NN_TOLD, NN_COMMONS - 3u * NN_TOLD);
                bh_cb_reserve_back(DSCB_STATE, DELTA_STATE);
                bh_cb_push_back(DSCB_STATE, DELTA_STATE);
                bh_cb_reserve_back(DSCB_STATE_EXACT, DELTA_STATE);
                bh_cb_push_back(DSCB_STATE_EXACT, DELTA_STATE);
                for (uint32_t b = 0, since = 0; full && !away && b < old; b += 32u) {
                    const uint32_t there = old - b < 32u ? old - b : 32u;
                    if (b) {
                        bh_noc_read_set_trid(DSS_OF_WINDOW + k % NN_AHEAD);
                        window = bh_cb_write_ptr(DSCB_KEPT);
                        dss_ask_page(matrix, page, b, there, window, 0u);
                        bh_noc_read_barrier_trid(DSS_OF_WINDOW + k % NN_AHEAD);
                    }
                    uint32_t its[32];
                    for (uint32_t i = 0; i < there; ++i) its[i] = kept[16u + b + i] - since;
                    since = kept[16u + b + there - 1u];
                    bh_cb_reserve_back(DSCB_DECAY, 1u);
                    dss_window_decays(decays, its, there);
                    dss_send_decays(decays, there);
                    bh_cb_reserve_back(DSCB_KEPT, DELTA_KEPT_TILES);
                    bh_cb_push_back(DSCB_KEPT, DELTA_KEPT_TILES);
                    d_take(DSCB_FOLDED);
                }
                if (full) {
                    bh_noc_async_write(states + (k % NN_AHEAD) * 4096u * DELTA_STATE,
                                       d_dram_page(matrix, DELTA_PAGE_BYTES, page, DELTA_STATE_AT), 4096u * DELTA_STATE);
                    nothing = false;
                }
            }
            if (over) {
                bh_cb_reserve_back(DSCB_DECAY, 1u);
                dss_window_decays(decays, c, count);
                dss_send_decays(decays, count);
                bh_cb_reserve_back(DSCB_KEPT, DELTA_KEPT_TILES);
                bh_cb_push_back(DSCB_KEPT, DELTA_KEPT_TILES);
                d_take(DSCB_FOLDED);
                before += c[count - 1u];
                count = 0u;
            }
            dss_found_t then = {0};
            if (last && more) {
                bh_noc_read_barrier_trid(DSS_OF_HEAD + (k + 1u) % NN_AHEAD);
                const uint32_t ap = ds_runs_pos(&after), aold = (ap - (ap ? bh_l1(heads_at + ((k + 1u) % NN_AHEAD) * DELTA_HEAD_BYTES)[0] : 0u)) * DELTA_UPDATES;
                const uint32_t asmall = after.tokens * DELTA_UPDATES;
                then = (dss_found_t){ap ? bh_l1(heads_at + ((k + 1u) % NN_AHEAD) * DELTA_HEAD_BYTES)[0] : 0u, aold, bh_cb_write_ptr(DSCB_KEPT), aold && aold + asmall > 32u};
                bh_noc_read_set_trid(DSS_OF_WINDOW + (k + 1u) % NN_AHEAD);
                const uint32_t apage = ds_runs_slot(&after) * NN_HEADS + ds_my_head();
                if (aold) dss_ask_page(matrix, apage, 0u, aold < 32u ? aold : 32u, then.window, DSS_OF_ERRORS + (k + 1u) % NN_AHEAD);
                else if (after.tokens > DS_TOKENS_OF_PASS)
                    for (uint32_t v = 0; v < DELTA_VALUE; ++v) d_clear_l1(then.window + 4096u * (DELTA_KEY + v), 4096u);
            }
            bh_cb_wait_front(DSCB_ERRORS, DELTA_VALUE);
            dss_file_dram(errors, DELTA_VALUE, mine, filed, matrix, page, 4096u * DELTA_KEY);
            const uint32_t since = count ? c[count - 1u] : 0u;
            for (uint32_t j = 0; j < mine; ++j) kept[16u + filed + j] = before + since + sums[j];
            if (last) {
                kept[1] = filed + mine;
                kept[0] = full ? p : base;
                bh_settle((uint32_t)(uintptr_t)&kept[0]);
                bh_noc_writes_flushed();
                bh_noc_async_write(heads_at + (k % NN_AHEAD) * DELTA_HEAD_BYTES,
                                   d_dram_page(matrix, DELTA_PAGE_BYTES, page, 0u), DELTA_HEAD_BYTES);
                found = then;
            } else {
                const uint32_t to = bh_cb_write_ptr(DSCB_KEPT);
                if (to != window) {
                    bh_noc_read_set_trid(DSS_OF_WINDOW + k % NN_AHEAD);
                    for (uint32_t t = 0; t < DELTA_KEPT_TILES; ++t)
                        bh_noc_async_read(bh_core_addr(bh_me(), window + 4096u * t), to + 4096u * t, 4096u);
                    bh_noc_read_barrier_trid(DSS_OF_WINDOW + k % NN_AHEAD);
                    window = to;
                }
                dss_file_l1(keys, DELTA_KEY, mine, count, bh_core_addr(bh_me(), window));
                dss_file_l1(errors, DELTA_VALUE, mine, count, bh_core_addr(bh_me(), window + 4096u * DELTA_KEY));
                bh_noc_write_barrier();
                for (uint32_t j = 0; j < mine; ++j) c[count + j] = since + sums[j];
                count += mine;
            }
            filed += mine;
            bh_noc_writes_flushed();
            bh_cb_pop_front(DSCB_ERRORS, DELTA_VALUE);
        }
        if (more) {
            bh_cb_reserve_back(DSCB_RAW, NN_AHEAD * DS_RAW_PAGES);
            bh_cb_push_back(DSCB_RAW, NN_AHEAD * DS_RAW_PAGES);
            bh_cb_reserve_back(DSCB_STATE_EXACT, NN_AHEAD * DELTA_STATE);
            bh_cb_push_back(DSCB_STATE_EXACT, NN_AHEAD * DELTA_STATE);
            bh_cb_reserve_back(DSCB_STATE, NN_AHEAD * DELTA_STATE);
            bh_cb_push_back(DSCB_STATE, NN_AHEAD * DELTA_STATE);
            d_sign(DSCB_AGAIN);
            if (ds_runs_next(&asked)) {
                const uint32_t nk = next++, np = ds_runs_pos(&asked), npage = ds_runs_slot(&asked) * NN_HEADS + ds_my_head();
                if (np) {
                    bh_noc_read_set_trid(DSS_OF_HEAD + nk % NN_AHEAD);
                    bh_noc_async_read(d_dram_page(matrix, DELTA_PAGE_BYTES, npage, 0u),
                                      heads_at + (nk % NN_AHEAD) * DELTA_HEAD_BYTES, DELTA_HEAD_BYTES);
                    bh_noc_read_set_trid(DSS_OF_STATE + nk % NN_AHEAD);
                    bh_noc_async_read(d_dram_page(matrix, DELTA_PAGE_BYTES, npage, DELTA_STATE_AT),
                                      states + (nk % NN_AHEAD) * 4096u * DELTA_STATE, 4096u * (DELTA_STATE - DS_HALF_STATE));
                }
                bh_noc_read_set_trid(DSS_OF_ROWS + nk % NN_AHEAD);
                for (uint32_t i = 0; i < DELTA_TAPS - 1u; ++i) {
                    const uint32_t raw_addr = raw + ((nk % NN_AHEAD) * DS_RAW_PAGES + i * DS_WIDE) * DS_PIECE_BYTES;
                    const uint32_t there = np + i >= DELTA_TAPS - 1u ? DELTA_RAW_BYTES : 0u;
                    if (there)
                        bh_noc_async_read(d_dram_page(conv, DELTA_RING * DELTA_RAW_BYTES, npage, ((np + i - (DELTA_TAPS - 1u)) % DELTA_RING) * DELTA_RAW_BYTES),
                                          raw_addr, DELTA_RAW_BYTES);
                    d_clear_l1(raw_addr + there, DS_WIDE * DS_PIECE_BYTES - there);
                }
            }
        }
    }
    ds_tell(DS_JOB_END, 0u, 0u, 0u);
    bh_noc_read_set_trid(0u);
    bh_noc_write_barrier();
    if (NN_TOLD || NN_HELPER) bh_noc_atomic_barrier();
}

// ---- nn_delta_step_compute_main ----
BH_INLINE uint32_t ds_aside(uint32_t g, uint32_t i) { return 16u + 4u * g + i; }
BH_INLINE uint32_t ds_keys_of(uint32_t token, uint32_t u) { return token * DS_WIDE + u * DELTA_RECORD + DELTA_KEY; }
BH_INLINE uint32_t ds_values_of(uint32_t token, uint32_t u) { return token * DS_WIDE + u * DELTA_RECORD + 2u * DELTA_KEY; }
BH_INLINE uint32_t ds_query_of(uint32_t token) { return token * DS_WIDE + (DELTA_UPDATES - 1u) * DELTA_RECORD; }
BH_INLINE uint32_t ds_gate_of(uint32_t token) { return token * DS_WIDE + DELTA_UPDATES * DELTA_RECORD; }

static void ds_unit_length(uint32_t i, uint32_t scale_bits) {
    bh_sfp_mov(BH_L_ZERO, 0u);
    for (uint32_t c = 0; c < DELTA_KEY; ++c) {
        d_sfp_load(1u, d_dst_row(0u, i + c));
        bh_sfp_mad(1u, 1u, 0u, 0u, 0u);
    }
    d_sfp_across(0u, 1u);
    d_sfp_down_l0();
    bh_sfp_set(1u, bh_f32_to_u32(1e-6f));
    bh_sfp_mad(BH_L_ONE, 0u, 1u, 0u, 0u);
    d_sfp_inv_sqrt(0u, 1u, 2u, 3u, 4u);
    bh_sfp_set(1u, scale_bits);
    bh_sfp_mad(0u, 1u, BH_L_ZERO, 1u, 0u);
    bh_sfp_set(2u, DS_KEY_HALF_B);
    for (uint32_t c = 0; c < DELTA_KEY; ++c) {
        d_sfp_load(0u, d_dst_row(0u, i + c));
        bh_sfp_mad(0u, 1u, BH_L_ZERO, 0u, 0u);
        bh_sfp(BH_OPC_SFPIADD, 0u, 2u, 0u, 4u);
        d_sfp_store(0u, d_dst_row(0u, i + c));
    }
}

// SiLU or sigmoid*scale on row `x` of Dst (using PRG0=half_b, PRG1=-1/ln2, PRG2=curve_3, L4..L7).
static void ds_curve(uint32_t x, bool silu, uint32_t scale_row) {
    d_sfp_load(0u, x);
    bh_sfp_mad(0u, BH_L_PRG1, 5u, 3u, 0u);
    bh_sfp_set(1u, bh_f32_to_u32(255.0f));
    bh_sfp_sort(3u, 1u);
    bh_sfp(BH_OPC_SFPEXEXP, 0u, 3u, 1u, 0u);
    bh_sfp(0x78u, 0u, 3u, 2u, 0u);                 // SFPEXMAN
    bh_sfp(BH_OPC_SFPSHFT, 0u, 1u, 2u, 0u);
    bh_sfp_if(3u, D_SFP_IF_LT0);
    bh_sfp_mov(BH_L_ZERO, 2u);
    bh_sfp_endif();
    bh_sfp(BH_OPC_SFPSETEXP, 127u, 2u, 1u, 1u);
    bh_sfp_mad(1u, BH_L_PRG2, 6u, 3u, 0u);
    bh_sfp_mad(3u, 1u, 7u, 3u, 0u);
    bh_sfp_mad(3u, 1u, 4u, 3u, 0u);
    bh_sfp(BH_OPC_SFPSETEXP, 0u, 3u, 2u, 2u);
    bh_sfp_mad(BH_L_ONE, BH_L_ONE, 2u, 2u, 0u);
    bh_sfp(BH_OPC_SFPARECIP, 0u, 2u, 1u, 0u);
    bh_sfp_mad(2u, 1u, BH_L_ONE, 3u, BH_MAD_NEG_A);
    bh_sfp_mad(1u, 3u, 1u, 1u, 0u);
    if (!silu) d_sfp_load(0u, scale_row);
    bh_sfp_mad(0u, 1u, BH_L_ZERO, 0u, 0u);
    d_sfp_store(0u, x);
}

static void ds_activate(uint32_t m) {
    if (!bh_is_math()) return;
    d_sfpu_begin(0u);
    bh_sfp_program(BH_L_PRG1, bh_f32_to_u32(-1.44269504f));
    bh_sfp_program(BH_L_PRG2, bh_f32_to_u32(0.0780294008f));
    bh_sfp_set(4u, bh_f32_to_u32(0.452167193f));
    bh_sfp_set(5u, bh_f32_to_u32(127.0f));
    bh_sfp_set(6u, bh_f32_to_u32(-0.00800462186f));
    bh_sfp_set(7u, bh_f32_to_u32(0.477808038f));
    for (uint32_t token = 0; token < m; ++token) {
        for (uint32_t u = 0; u < DELTA_UPDATES; ++u)
            for (uint32_t c = 0; c < DELTA_KEY + DELTA_VALUE; ++c)
                ds_curve(2u * (ds_keys_of(token, u) + c), true, 0u);
        for (uint32_t c = 0; c < DELTA_KEY; ++c)
            ds_curve(2u * (ds_query_of(token) + c), true, 0u);
        for (uint32_t c = 0; c < DELTA_VALUE; ++c)
            ds_curve(2u * (ds_gate_of(token) + c), NN_SILU != 0, 64u * 4u + 2u * (16u + c));
    }
    for (uint32_t token = 0; token < m; ++token) {
        for (uint32_t u = 0; u < DELTA_UPDATES; ++u)
            ds_unit_length(ds_keys_of(token, u), bh_f32_to_u32(1.0f));
        ds_unit_length(ds_query_of(token), NN_ROOT);
    }
    d_sfpu_end();
}

static void ds_rates_math(void) {
    if (!bh_is_math()) return;
    bh_sfpu_use(BH_SFPU_EXP);
    d_sfpu_begin(0u);
    d_sfp_load(0u, 0u);
    d_sfp_load(1u, 6u);
    bh_sfp_mad(BH_L_ONE, 0u, 1u, 0u, 0u);          // x = load(0) + load(3)
    d_sfp_load(1u, 2u);                            // beta raw
    d_sfp_store(1u, 6u);                           // spill beta raw to row 6 (vec 3) temporarily? No, use Dst[1] row 0!
    d_sfp_store(0u, 64u);                          // save x in Dst[1] row 0
    d_sfp_abs(0u, 0u);
    bh_sfp_mad(BH_L_ZERO, 0u, 0u, 0u, BH_MAD_NEG_C);  // -|x|
    bh_sfp_set(7u, BH_EXP_ROUNDER);
    d_sfp_exp_l0_to_l2();                          // u = L2
    static const float poly[7] = {
        -0.00853924826f, 0.0440897867f, -0.107681952f, 0.177452594f,
        -0.244954705f, 0.332754821f, -0.499974042f
    };
    bh_sfp_set(0u, bh_f32_to_u32(poly[0]));
    for (uint32_t i = 1; i < 7u; ++i) {
        bh_sfp_set(1u, bh_f32_to_u32(poly[i]));
        bh_sfp_mad(0u, 2u, 1u, 0u, 0u);
    }
    bh_sfp_set(1u, bh_f32_to_u32(0.999999821f));
    bh_sfp_mad(0u, 2u, 1u, 0u, 0u);
    bh_sfp_mad(0u, 2u, BH_L_ZERO, 0u, 0u);
    d_sfp_load(1u, 64u);                           // reload x
    bh_sfp_if(1u, D_SFP_IF_GT0);
    bh_sfp_mad(BH_L_ONE, 0u, 1u, 0u, 0u);
    bh_sfp_endif();
    d_sfp_load(1u, 4u);                            // exp(A)
    bh_sfp_mad(0u, 1u, BH_L_ZERO, 0u, 0u);
    bh_sfp_set(1u, NN_FLOOR);
    bh_sfp_sort(0u, 1u);                           // min(y, floor)
    bh_sfp_set(1u, bh_f32_to_u32(524288.0f));
    bh_sfp_mad(0u, 1u, BH_L_ZERO, 0u, 0u);
    d_sfp_store(0u, 0u);
    // sigmoid(load(0, 1))
    d_sfp_load(0u, 2u);
    bh_sfp_mad(BH_L_ZERO, 0u, 0u, 0u, BH_MAD_NEG_C);
    d_sfp_exp_l0_to_l2();
    bh_sfp_mad(BH_L_ONE, BH_L_ONE, 2u, 0u, 0u);
    bh_sfp(BH_OPC_SFPARECIP, 0u, 0u, 1u, 0u);
    bh_sfp_set(3u, 0x40000000u);
    for (uint32_t i = 0; i < 2u; ++i) {
        bh_sfp_mad(0u, 1u, 3u, 2u, BH_MAD_NEG_A);
        bh_sfp_mad(1u, 2u, BH_L_ZERO, 1u, 0u);
    }
    d_sfp_store(1u, 2u);
    d_sfpu_end();
}

static void ds_line_up(uint32_t m, uint32_t groups) {
    if (!bh_is_math()) return;
    d_sfpu_begin(0u);
    for (uint32_t g = 0; g < groups; ++g) {
        for (uint32_t c = 0; c < DELTA_KEY; ++c) {
            for (uint32_t l = 0; l < 4u; ++l) {
                const uint32_t token = (4u * g + l) / DS_SPAN;
                const uint32_t from = ds_is_query(l) ? (ds_query_of(token) + c) : (ds_keys_of(token, l % DS_SPAN) + c);
                if (token < m) d_sfp_load(l, d_dst_row(0u, from));
                else bh_sfp_mov(BH_L_ZERO, l);
            }
            d_sfp_transp();
            for (uint32_t l = 0; l < 4u; ++l)
                d_sfp_store(l, d_dst_row(4u + c / 2u * 2u + l / 2u, d_at(l % 2u, g, c % 2u)));
        }
    }
    d_sfpu_end();
}

static void ds_weigh(uint32_t groups, bool window) {
    if (!bh_is_math()) return;
    d_sfpu_begin(0u);
    if (window) {
        for (uint32_t k = 0; k < 4u; ++k) {
            const uint32_t r = d_dst_row(2u, d_at(k / 2u, 4u, k % 2u));
            d_sfp_load(0u, r);
            bh_sfp_mad(BH_L_ZERO, 0u, 0u, 0u, BH_MAD_NEG_C);
            d_sfp_fading(0u, 1u, 2u, 3u);
            d_sfp_store(0u, r);
        }
    }
    {
        const uint32_t r = d_dst_row(2u, d_at(1u, 2u, 0u));
        d_sfp_load(0u, r);
        bh_sfp_mad(BH_L_ZERO, 0u, 0u, 0u, BH_MAD_NEG_C);
        d_sfp_fading(0u, 1u, 2u, 3u);
        d_sfp_store(0u, r);
    }
    for (uint32_t g = 0; g < groups; ++g) {
        d_sfp_load(0u, d_dst_row(2u, d_at(0u, g, 0u)));
        bh_sfp_mad(BH_L_ZERO, 0u, 0u, 0u, BH_MAD_NEG_C);
        d_sfp_fading(0u, 1u, 2u, 3u);
        d_sfp_load(4u, d_dst_row(2u, d_at(0u, g, 1u)));
        bh_sfp_mad(0u, 4u, BH_L_ZERO, 5u, 0u);  // fall = exp(-c_g) * b_g
        d_sfp_load(6u, d_dst_row(2u, d_at(1u, 2u, 0u)));
        bh_sfp_mad(5u, 6u, BH_L_ZERO, 6u, 0u);
        d_sfp_store(6u, d_dst_row(1u, ds_aside(g, 0u)));
        d_sfp_store(5u, d_dst_row(1u, ds_aside(g, 1u)));
        bh_sfp_mad(BH_L_ZERO, 4u, 4u, 4u, BH_MAD_NEG_C);
        d_sfp_store(4u, d_dst_row(1u, ds_aside(g, 2u)));

        for (uint32_t k = 0; k < 2u; ++k) {
            d_sfp_load(0u, d_dst_row(1u, d_at(0u, g, k)));
            d_sfp_load(1u, d_dst_row(2u, d_at(1u, 1u, k)));
            bh_sfp_mad(0u, 1u, BH_L_ZERO, 4u, 0u);
            d_sfp_store(4u, d_dst_row(1u, d_at(0u, g, k)));
            d_sfp_load(0u, d_dst_row(2u, d_at(1u, 0u, k)));
            d_sfp_load(1u, d_dst_row(2u, d_at(0u, g, 0u)));
            bh_sfp_mad(BH_L_ONE, 0u, 1u, 0u, BH_MAD_NEG_C);
            d_sfp_fading(0u, 1u, 2u, 3u);
            bh_sfp_mad(0u, 4u, BH_L_ZERO, 0u, 0u);
            d_sfp_store(0u, d_dst_row(1u, d_at(1u, g, k)));
        }
        for (uint32_t k = 0; window && k < 4u; ++k) {
            d_sfp_load(0u, d_dst_row(2u, d_at(k / 2u, 4u, k % 2u)));
            d_sfp_load(1u, d_dst_row(0u, d_at(k / 2u, g, k % 2u)));
            bh_sfp_mad(0u, 1u, BH_L_ZERO, 1u, 0u);
            bh_sfp_if(0u, BH_SFP_IF_ZERO);
            bh_sfp_mov(BH_L_ZERO, 1u);
            bh_sfp_endif();
            d_sfp_store(1u, d_dst_row(0u, d_at(k / 2u, g, k % 2u)));
        }
    }
    d_sfpu_end();
}

static void ds_solve_window(uint32_t groups, uint32_t pairs) {
    if (!bh_is_math()) return;
    bh_invalidate_l1();
    d_sfpu_begin(0u);
    bh_sfp_set(6u, DS_KEY_HALF_B);
    for (uint32_t g = 0; g < groups; ++g) {
        BH_L1_PTR pr = bh_l1(pairs) + 64u * g;
        for (uint32_t l = 0; l < 4u; ++l)
            d_sfp_load(l, d_dst_row(0u, d_at(((4u * g + l) % 4u) / 2u, (4u * g + l) / 4u, (4u * g + l) % 2u)));
        d_sfp_transp();
        for (uint32_t i = 0; i < 4u * g; ++i) {
            if (ds_is_query(i)) continue;
            d_sfp_load(4u, d_dst_row(0u, d_at((i % 4u) / 2u, i / 4u, i % 2u)));
            for (uint32_t l = 0; l < 4u; ++l) {
                d_load_neg_f32_l7(pr[16u * l + i]);
                bh_sfp_mad(7u, 4u, l, l, 0u);
            }
        }
        pr += 4u * g;
        d_load_neg_f32_l7(pr[16u]);
        bh_sfp_mad(7u, 0u, 1u, 1u, 0u);
        if (DELTA_ROWS * DS_SPAN > 2) {
            d_load_neg_f32_l7(pr[32u]);
            bh_sfp_mad(7u, 0u, 2u, 2u, 0u);
            if (!ds_is_query(1u)) {
                d_load_neg_f32_l7(pr[33u]);
                bh_sfp_mad(7u, 1u, 2u, 2u, 0u);
            }
            d_load_neg_f32_l7(pr[48u]);
            bh_sfp_mad(7u, 0u, 3u, 3u, 0u);
            if (!ds_is_query(1u)) {
                d_load_neg_f32_l7(pr[49u]);
                bh_sfp_mad(7u, 1u, 3u, 3u, 0u);
            }
            d_load_neg_f32_l7(pr[50u]);
            bh_sfp_mad(7u, 2u, 3u, 3u, 0u);
        }
        if (DELTA_ROWS * DS_SPAN > 4) {
            for (uint32_t l = 0; l < 4u; ++l)
                if (!ds_is_query(l))
                    d_sfp_store(l, d_dst_row(0u, d_at(((4u * g + l) % 4u) / 2u, (4u * g + l) / 4u, (4u * g + l) % 2u)));
        }
        d_sfp_transp();
        d_sfp_load(4u, d_dst_row(1u, ds_aside(g, 1u)));
        for (uint32_t l = 0; l < 4u; ++l) {
            bh_sfp_mad(l, 4u, BH_L_ZERO, l, 0u);
            bh_sfp(BH_OPC_SFPIADD, 0u, 6u, l, 4u);
            d_sfp_store(l, d_dst_row(3u, d_at(l / 2u, g, l % 2u)));
        }
    }
    d_sfpu_end();
}

static void ds_solve_tokens(bool keys, uint32_t m, uint32_t groups, uint32_t pairs) {
    if (!bh_is_math()) return;
    bh_invalidate_l1();
    d_sfpu_begin(0u);
    const uint32_t width = keys ? DELTA_KEY : DELTA_VALUE, in = keys ? 0u : 4u, out = 4u - in;
    const uint32_t tokens = DELTA_UPDATES == 3 ? groups : m;
    bh_sfp_set(6u, DS_KEY_HALF_B);
    for (uint32_t r = 1u; r < tokens * DS_SPAN; ++r) {
        BH_L1_PTR coeffs = bh_l1(pairs) + 256u * (uint32_t)(!keys) +
                           (DELTA_UPDATES == 3 ? 64u * (r / 4u) + 16u * (r % 4u) : 16u * r);
        const uint32_t piece_r = ds_is_query(r) ? ds_query_of(r / DS_SPAN)
                                                : (keys ? ds_keys_of(r / DS_SPAN, r % DS_SPAN) : ds_values_of(r / DS_SPAN, r % DS_SPAN));
        const uint32_t here = d_dst_row(in, piece_r);
        for (uint32_t c = 0; c < width; ++c) {
            if (!keys && ds_is_query(r)) bh_sfp_mov(BH_L_ZERO, c);
            else d_sfp_load(c, here + 2u * c);
        }
        for (uint32_t i = 0; i < r; ++i) {
            if (ds_is_query(i)) continue;
            const uint32_t piece_i = keys ? ds_keys_of(i / DS_SPAN, i % DS_SPAN) : ds_values_of(i / DS_SPAN, i % DS_SPAN);
            const uint32_t from = d_dst_row(in, piece_i);
            d_load_neg_f32_l7(coeffs[i]);
            for (uint32_t c = 0; c < width; ++c) {
                d_sfp_load(4u, from + 2u * c);
                bh_sfp_mad(7u, 4u, c, c, 0u);
            }
        }
        for (uint32_t c = 0; c < width; ++c) d_sfp_store(c, here + 2u * c);
    }
    for (uint32_t g = 0; g < groups; ++g) {
        for (uint32_t c = 0; c < width; ++c) {
            for (uint32_t l = 0; l < 4u; ++l) {
                const uint32_t token = (4u * g + l) / DS_SPAN;
                const uint32_t p_idx = ds_is_query(l) ? (ds_query_of(token) + c)
                                                      : ((keys ? ds_keys_of(token, l % DS_SPAN) : ds_values_of(token, l % DS_SPAN)) + c);
                if (token < m && (keys || !ds_is_query(l))) d_sfp_load(l, d_dst_row(in, p_idx));
                else bh_sfp_mov(BH_L_ZERO, l);
            }
            d_sfp_transp();
            d_sfp_load(4u, d_dst_row(out, ds_aside(g, keys ? 0u : 2u)));
            for (uint32_t l = 0; l < 4u; ++l) {
                bh_sfp_mad(l, 4u, BH_L_ZERO, l, 0u);
                if (keys) bh_sfp(BH_OPC_SFPIADD, 0u, 6u, l, 4u);
                d_sfp_store(l, d_dst_row(out + (c / 2u) * 2u + l / 2u, d_at(l % 2u, g, c % 2u)));
            }
        }
    }
    d_sfpu_end();
}

static void ds_results(uint32_t m, uint32_t groups) {
    if (!bh_is_math()) return;
    d_sfpu_begin(0u);
    for (uint32_t g = 0; g < groups; ++g) {
        for (uint32_t c = 0; c < DELTA_VALUE; ++c) {
            for (uint32_t l = 0; l < 4u; ++l) {
                const uint32_t token = (4u * g + l) / DS_SPAN;
                if (ds_is_query(l) && token < m) d_sfp_load(l, d_dst_row(4u, ds_gate_of(token) + c));
                else bh_sfp_mov(11u, l);  // LCONST_neg1 (-1.0f)
            }
            d_sfp_transp();
            for (uint32_t l = 0; l < 4u; ++l)
                d_sfp_store(l, d_dst_row(0u + (c / 2u) * 2u + l / 2u, d_at(l % 2u, 4u + g, c % 2u)));
        }
    }
    if (!NN_NORM_FIRST) {
        for (uint32_t c = 0; c < DELTA_VALUE; ++c) {
            for (uint32_t l = 0; l < 4u; ++l) {
                if (ds_is_query(l)) d_sfp_load(l, d_dst_row(2u, 16u + c));
                else bh_sfp_mov(BH_L_ONE, l);
            }
            d_sfp_transp();
            for (uint32_t l = 0; l < 4u; ++l)
                d_sfp_store(l, d_dst_row(2u + (c / 2u) * 2u + l / 2u, d_at(l % 2u, 0u, c % 2u)));
        }
    }
    const uint32_t query = 16u * (DS_SPAN - 1u);
    for (uint32_t g = 0; g < groups; ++g) {
        bh_sfp_mov(BH_L_ZERO, 0u);
        for (uint32_t t = 0; t < DELTA_VALUE; ++t) {
            for (uint32_t k = 0; k < 4u; ++k) {
                const uint32_t r = d_dst_row(t, d_at(k / 2u, g, k % 2u));
                d_sfp_load(1u, r);
                if (!NN_NORM_FIRST) {
                    d_sfp_load(2u, d_dst_row(t, d_at(k / 2u, 4u + g, k % 2u)));
                    bh_sfp_mad(1u, 2u, BH_L_ZERO, 1u, 0u);
                    d_sfp_store(1u, r);
                }
                bh_sfp_mad(1u, 1u, 0u, 0u, 0u);
            }
        }
        d_sfp_across(0u, 1u);
        bh_sfp_set(1u, bh_f32_to_u32(1.0f / (32u * DELTA_VALUE)));
        bh_sfp_set(2u, NN_EPS);
        bh_sfp_mad(0u, 1u, 2u, 0u, 0u);
        d_sfp_inv_sqrt(0u, 1u, 2u, 3u, 4u);
        bh_sfp_mov(BH_L_ZERO, 5u);
        // Set f = 1.0 and half = half_a for non-query rows.
        bh_sfp_set(6u, query);
        bh_sfp_mov(D_LREG_LANE, 7u);
        bh_sfp(0x7Eu, 0u, 6u, 7u, 0u);             // SFPAND: L7 &= query
        bh_sfp(BH_OPC_SFPIADD, 0u, 6u, 7u, 6u);    // L7 = query - (lane & query): != 0 for non-query
        bh_sfp_if(7u, BH_SFP_IF_NONZERO);
        bh_sfp_mov(BH_L_ONE, 0u);
        bh_sfp_set(5u, DS_KEY_HALF_A);
        bh_sfp_endif();
        for (uint32_t t = 0; t < DELTA_VALUE; ++t) {
            for (uint32_t k = 0; k < 4u; ++k) {
                const uint32_t r = d_dst_row(t, d_at(k / 2u, g, k % 2u));
                d_sfp_load(1u, r);
                const uint32_t r2 = NN_NORM_FIRST ? d_dst_row(t, d_at(k / 2u, 4u + g, k % 2u))
                                                  : d_dst_row(2u + t, d_at(k / 2u, 0u, k % 2u));
                d_sfp_load(2u, r2);
                bh_sfp_mad(1u, 2u, BH_L_ZERO, 1u, 0u);
                bh_sfp_mad(1u, 0u, BH_L_ZERO, 1u, 0u);
                bh_sfp(BH_OPC_SFPIADD, 0u, 5u, 1u, 4u);
                d_sfp_store(1u, r);
            }
        }
    }
    d_sfpu_end();
}

static void ds_share_math(void) {
    if (!bh_is_math()) return;
    d_sfpu_begin(0u);
    bh_sfp_set(5u, DS_KEY_HALF_B);
    for (uint32_t k = 0; k < 4u; ++k) {
        d_sfp_load(4u, d_dst_row(4u, d_at(k / 2u, 4u, k % 2u)));
        bh_sfp_mad(BH_L_ZERO, 4u, 4u, 4u, BH_MAD_NEG_C);
        d_sfp_fading(4u, 1u, 2u, 3u);
        for (uint32_t t = 0; t < DELTA_KEY; ++t) {
            for (uint32_t g = 0; g < 8u; ++g) {
                const uint32_t r = d_dst_row(t, d_at(k / 2u, g, k % 2u));
                d_sfp_load(0u, r);
                bh_sfp_mad(0u, 4u, BH_L_ZERO, 0u, 0u);
                bh_sfp(BH_OPC_SFPIADD, 0u, 5u, 0u, 4u);
                bh_sfp_if(4u, BH_SFP_IF_ZERO);
                bh_sfp_mov(BH_L_ZERO, 0u);
                bh_sfp_endif();
                d_sfp_store(0u, r);
            }
        }
    }
    d_sfpu_end();
}

static void ds_decay_math(void) {
    if (!bh_is_math()) return;
    d_sfpu_begin(0u);
    d_sfp_load(4u, d_dst_row(4u, d_at(1u, 2u, 0u)));
    bh_sfp_mad(BH_L_ZERO, 4u, 4u, 4u, BH_MAD_NEG_C);
    d_sfp_fading(4u, 1u, 2u, 3u);
    for (uint32_t i = 0; i < 32u * DELTA_VALUE; ++i) {
        d_sfp_load(0u, 2u * i);
        bh_sfp_mad(0u, 4u, BH_L_ZERO, 0u, 0u);
        d_sfp_store(0u, 2u * i);
    }
    d_sfpu_end();
}

BH_INLINE uint32_t ds_tiles_of(uint32_t tokens) { return (tokens * DS_WIDE + 31u) / 32u; }
BH_INLINE uint32_t ds_groups_of(uint32_t tokens) { return (tokens * DS_SPAN + 3u) / 4u; }

typedef struct { uint32_t tokens, pairs; bool window, beside; } ds_pass_t;

static void ds_keys(uint32_t m, uint32_t groups, uint32_t pairs) {
    bh_tile_regs_acquire();
    d_copy_tiles(DSCB_PAIRS, 0u, 4u, 1u);
    for (uint32_t t = 0; t < ds_tiles_of(m); ++t) bh_copy_tile(DSCB_PARTS, t, t);
    ds_solve_tokens(true, m, groups, pairs);
    d_pack_tiles(DSCB_COEFS, 0u, DELTA_KEY);
    // Remap pack dst indices 4..4+key-1: pack manually using loop.
}

static void ds_pack_from(uint32_t cb, uint32_t dst_start, uint32_t to, uint32_t n) {
    bh_tile_regs_commit();
    bh_tile_regs_wait();
    bh_reconfig_pack(cb);
    for (uint32_t t = 0; t < n; ++t) bh_pack_tile_at(dst_start + t, cb, to + t);
    bh_tile_regs_release();
}

static ds_pass_t ds_prepare(uint32_t m, uint32_t first, bool beside) {
    if (DELTA_ROWS == 1) m = 1u, first = 0u;
    bh_cb_wait_front(DSCB_RATES, 1u);
    bh_cb_reserve_back(DSCB_FACTORS, 1u);
    bh_tile_regs_acquire();
    d_copy_tiles(DSCB_RATES, 0u, 0u, 1u);
    ds_rates_math();
    d_pack_tiles(DSCB_FACTORS, 0u, 1u);
    bh_cb_pop_front(DSCB_RATES, 1u);
    bh_cb_push_back(DSCB_FACTORS, 1u);

    bh_cb_wait_front(DSCB_RAW, DS_RAW_PAGES);
    const uint32_t tiles = ds_tiles_of(m), groups = ds_groups_of(m);
    bh_cb_reserve_back(DSCB_KEYS, DELTA_KEY);
    bh_cb_reserve_back(DSCB_PARTS, 4u);
    bh_tile_regs_acquire();
    for (uint32_t t = 0; t < tiles; ++t) {
        for (uint32_t i = 0; i < DELTA_TAPS; ++i) {
            d_copy_tiles(DSCB_RAW, (first + i) * DS_WIDE + 32u * t, 5u, 1u);
            d_copy_tiles(DSCB_TAPS, i, 6u, 1u);
            bh_sfpu_mul_tile(5u, 6u, 5u);
            if (i == 0u) {
                d_copy_tiles(DSCB_RAW, (first + i) * DS_WIDE + 32u * t, t, 1u);
                bh_sfpu_mul_tile(t, 6u, t);
            } else {
                bh_sfpu_add_tile(t, 5u, t);
            }
        }
    }
    if (NN_NORM_FIRST) d_copy_tiles(DSCB_SCALE, DS_SCALE_TILE, 4u, 1u);
    ds_activate(m);
    ds_line_up(m, groups);
    bh_tile_regs_commit();
    bh_tile_regs_wait();
    if (bh_is_pack()) {
        bh_reconfig_pack(DSCB_KEYS);
        for (uint32_t t = 0; t < DELTA_KEY; ++t) bh_pack_tile_at(4u + t, DSCB_KEYS, t);
        bh_reconfig_pack(DSCB_PARTS);
        for (uint32_t t = 0; t < tiles; ++t) bh_pack_tile_at(t, DSCB_PARTS, t);
    }
    bh_tile_regs_release();
    bh_cb_push_back(DSCB_KEYS, DELTA_KEY);
    bh_cb_push_back(DSCB_PARTS, 4u);
    d_sign(DSCB_FILED);

    bh_cb_wait_front(DSCB_KEYS, DELTA_KEY);
    bh_cb_wait_front(DSCB_PARTS, 4u);
    uint32_t dec_words[1] = {0u};
    if (bh_is_unpack()) {
        bh_cb_wait_front(DSCB_DECAY, 1u);
        dec_words[0] = bh_l1(bh_cb_read_ptr(DSCB_DECAY))[DS_HOW_MANY];
        bh_reg_write(BH_TENSIX_MAILBOX(2u), dec_words[0]);
        bh_reg_write(BH_TENSIX_MAILBOX(3u), dec_words[0]);
    } else {
        dec_words[0] = bh_reg_read(BH_TENSIX_MAILBOX(1u));
    }
    const bool window = dec_words[0] != 0u;
    if (window) bh_cb_wait_front(DSCB_KEPT, DELTA_KEY);
    bh_cb_reserve_back(DSCB_PAIRS, 1u);
    bh_cb_reserve_back(DSCB_COEFS, DELTA_KEY + 1u);
    bh_tile_regs_acquire();
    bh_matmul_init(DSCB_X, DSCB_KEYS, 1u, 1u, 1u, DELTA_KEY);
    for (uint32_t t = 0; t < DELTA_KEY; ++t) bh_matmul_block(DSCB_X, DSCB_KEYS, t, t, 1u, 1u, 1u, DELTA_KEY);
    if (window) {
        bh_reconfig_srca(DSCB_KEPT);
        bh_matmul_init(DSCB_X, DSCB_KEPT, 1u, 1u, 1u, DELTA_KEY);
        for (uint32_t t = 0; t < DELTA_KEY; ++t) bh_matmul_block(DSCB_X, DSCB_KEPT, t, t, 0u, 1u, 1u, DELTA_KEY);
    }
    d_copy_tiles(DSCB_DECAY, 0u, 2u, 1u);
    ds_weigh(groups, window);
    // Keep DST intact when packing tile 1 to cb_pairs by repacking from 1, then reloading cb_pairs for solve_window.
    ds_pack_from(DSCB_PAIRS, 1u, 0u, 1u);
    bh_cb_push_back(DSCB_PAIRS, 1u);
    bh_cb_pop_front(DSCB_DECAY, 1u);
    bh_cb_pop_front(DSCB_KEYS, DELTA_KEY);
    bh_cb_wait_front(DSCB_PAIRS, 1u);
    uint32_t pairs_addr = 0u;
    if (bh_is_unpack()) {
        pairs_addr = bh_cb_read_ptr(DSCB_PAIRS);
        bh_reg_write(BH_TENSIX_MAILBOX(2u), pairs_addr);
    } else if (bh_is_math()) {
        pairs_addr = bh_reg_read(BH_TENSIX_MAILBOX(1u));
    }
    bh_tile_regs_acquire();
    if (window) {
        d_copy_tiles(DSCB_PAIRS, 0u, 0u, 2u);
        // Copy pairs[0] -> 0 and pairs[1] -> 1 so solve_window has tile 0 and tile 1.
        bh_copy_tile(DSCB_PAIRS, 0u, 1u);
        ds_solve_window(groups, pairs_addr);
    }
    ds_pack_from(DSCB_COEFS, 3u, DELTA_KEY, window ? 1u : 0u);
    if (!beside) {
        bh_tile_regs_acquire();
        d_copy_tiles(DSCB_PAIRS, 0u, 4u, 1u);
        d_copy_tiles(DSCB_PARTS, 0u, 0u, tiles);
        ds_solve_tokens(true, m, groups, pairs_addr);
        ds_pack_from(DSCB_COEFS, 4u, 0u, DELTA_KEY);
    }
    bh_cb_push_back(DSCB_COEFS, DELTA_KEY + 1u);
    return (ds_pass_t){m, pairs_addr, window, beside};
}

static void ds_fold(bool empty) {
    bh_cb_wait_front(DSCB_STATE_EXACT, DELTA_STATE);
    bh_cb_wait_front(DSCB_KEPT, DELTA_KEPT_TILES);
    bh_cb_wait_front(DSCB_DECAY, 1u);
    bh_cb_reserve_back(DSCB_TURNED, DELTA_KEY);
    bh_tile_regs_acquire();
    d_transpose_init(DSCB_KEPT);
    for (uint32_t t = 0; t < DELTA_KEY; ++t) d_transpose_tile(DSCB_KEPT, t, t);
    d_transpose_end();
    d_copy_tiles(DSCB_DECAY, 0u, 4u, 1u);
    ds_share_math();
    d_pack_tiles(DSCB_TURNED, 0u, DELTA_KEY);
    bh_cb_push_back(DSCB_TURNED, DELTA_KEY);
    bh_cb_wait_front(DSCB_TURNED, DELTA_KEY);
    for (uint32_t t = 0; t < DELTA_KEY; ++t) {
        bh_tile_regs_acquire();
        if (!empty) {
            d_copy_tiles(DSCB_STATE_EXACT, t * DELTA_VALUE, 0u, DELTA_VALUE);
            d_copy_tiles(DSCB_DECAY, 0u, 4u, 1u);
            ds_decay_math();
        }
        bh_matmul_init(DSCB_TURNED, DSCB_KEPT, 0u, DELTA_VALUE, 1u, 1u);
        bh_matmul_block(DSCB_TURNED, DSCB_KEPT, t, DELTA_KEY, 0u, DELTA_VALUE, 1u, 1u);
        d_pack_tiles(DSCB_STATE_EXACT, t * DELTA_VALUE, DELTA_VALUE);
    }
    bh_cb_pop_front(DSCB_TURNED, DELTA_KEY);
    bh_cb_pop_front(DSCB_KEPT, DELTA_KEPT_TILES);
    bh_cb_pop_front(DSCB_DECAY, 1u);
    d_sign(DSCB_FOLDED);
    d_sign(DSCB_FRESH);
    d_take(DSCB_FRESH);
}

static void ds_finish(ds_pass_t pass, bool empty, bool last) {
    const uint32_t m = DELTA_ROWS == 1 ? 1u : pass.tokens, tiles = ds_tiles_of(m), groups = ds_groups_of(m);
    bh_cb_reserve_back(DSCB_ERRORS, DELTA_VALUE);
    bh_cb_reserve_back(DSCB_OUT, DELTA_VALUE);
    bh_tile_regs_acquire();
    d_copy_tiles(DSCB_PAIRS, 0u, 0u, 1u);
    if (!NN_NORM_FIRST) {
        d_copy_tiles(DSCB_SCALE, DS_SCALE_TILE, 2u, 1u);
    }
    d_copy_tiles(DSCB_PARTS, 0u, 4u, tiles);
    ds_solve_tokens(false, m, groups, pass.pairs);
    if (NN_KEYS_BESIDE && pass.beside) bh_cb_wait_front(DSCB_AGAIN, 1u);
    bh_cb_wait_front(DSCB_COEFS, DELTA_KEY + 1u);
    bh_cb_wait_front(DSCB_STATE_EXACT, DELTA_STATE);
    if (pass.window) bh_cb_wait_front(DSCB_KEPT, DELTA_KEPT_TILES);
    bh_matmul_init(DSCB_XW, DSCB_STATE, 0u, DELTA_VALUE, 1u, DELTA_KEY + 1u);
    for (uint32_t t = 0; !empty && t < DELTA_KEY; ++t)
        bh_matmul_block(DSCB_XW, DSCB_STATE, t, t * DELTA_VALUE, 0u, DELTA_VALUE, 1u, DELTA_KEY + 1u);
    if (pass.window) {
        bh_reconfig_srca(DSCB_KEPT);
        bh_matmul_init(DSCB_XW, DSCB_KEPT, 0u, DELTA_VALUE, 1u, DELTA_KEY + 1u);
        bh_matmul_block(DSCB_XW, DSCB_KEPT, DELTA_KEY, DELTA_KEY, 0u, DELTA_VALUE, 1u, DELTA_KEY + 1u);
    }
    ds_results(m, groups);
    bh_tile_regs_commit();
    bh_tile_regs_wait();
    if (bh_is_pack()) {
        bh_reconfig_pack(DSCB_ERRORS);
        for (uint32_t t = 0; t < DELTA_VALUE; ++t) bh_pack_tile_at(t, DSCB_ERRORS, t);
    }
    bh_cb_push_back(DSCB_ERRORS, DELTA_VALUE);
    if (bh_is_pack()) {
        bh_reconfig_pack(DSCB_OUT);
        for (uint32_t t = 0; t < DELTA_VALUE; ++t) bh_pack_tile_at(t, DSCB_OUT, t);
    }
    bh_tile_regs_release();
    bh_cb_push_back(DSCB_OUT, DELTA_VALUE);
    bh_cb_pop_front(DSCB_COEFS, DELTA_KEY + 1u);
    bh_cb_pop_front(DSCB_PAIRS, 1u);
    bh_cb_pop_front(DSCB_PARTS, 4u);
    if (pass.window) bh_cb_pop_front(DSCB_KEPT, DELTA_KEPT_TILES);
    if (last) {
        bh_cb_pop_front(DSCB_STATE_EXACT, DELTA_STATE);
        bh_cb_pop_front(DSCB_STATE, DELTA_STATE);
        bh_cb_pop_front(DSCB_RAW, DS_RAW_PAGES);
    }
}

void nn_delta_step_compute_main(uint32_t risc) {
    bh_compute_init(risc);
    bh_compute_hw_startup(DSCB_RAW, DSCB_TAPS, DSCB_KEYS);
    ds_pass_t pass = {0};
    for (uint32_t runs = 0u;;) {
        uint32_t msg[4];
        d_recv_msg(DSCB_JOB, msg, 4u);
        const uint32_t job = msg[0], a = msg[1], b = msg[2];
        if (job == DS_JOB_END) break;
        if (job == DS_JOB_PASS || (NN_KEYS_BESIDE && job == DS_JOB_WITHOUT_KEYS)) {
            pass = ds_prepare(a, b, NN_KEYS_BESIDE && job == DS_JOB_WITHOUT_KEYS);
        } else if (NN_KEYS_BESIDE && job == DS_JOB_KEYS) {
            bh_cb_reserve_back(DSCB_COEFS, DELTA_KEY);
            bh_cb_wait_front(DSCB_PARTS, 4u);
            bh_cb_wait_front(DSCB_PAIRS, 1u);
            uint32_t p_addr = 0u;
            if (bh_is_unpack()) {
                p_addr = bh_cb_read_ptr(DSCB_PAIRS);
                bh_reg_write(BH_TENSIX_MAILBOX(2u), p_addr);
            } else if (bh_is_math()) {
                p_addr = bh_reg_read(BH_TENSIX_MAILBOX(1u));
            }
            (void)&ds_keys;
            bh_tile_regs_acquire();
            d_copy_tiles(DSCB_PAIRS, 0u, 4u, 1u);
            d_copy_tiles(DSCB_PARTS, 0u, 0u, ds_tiles_of(a));
            ds_solve_tokens(true, a, ds_groups_of(a), p_addr);
            ds_pack_from(DSCB_COEFS, 4u, 0u, DELTA_KEY);
            bh_cb_push_back(DSCB_COEFS, DELTA_KEY);
        } else if (job == DS_JOB_FOLD) {
            if (bh_is_pack())
                bh_cbs[DSCB_STATE_EXACT].write = bh_cbs[DSCB_STATE_EXACT].start +
                                                 (runs % NN_AHEAD) * DELTA_STATE * bh_cbs[DSCB_STATE_EXACT].page_bytes;
            ds_fold((a & DS_IS_EMPTY) != 0u);
        } else {
            ds_finish(pass, (a & DS_IS_EMPTY) != 0u, (a & DS_IS_LAST) != 0u);
            if (a & DS_IS_LAST) ++runs;
        }
    }
}

// ================================================================================================
// 2. Chunked Linear Attention (nn_delta_chunk*.hpp/.cpp)
// ================================================================================================
enum {
    DC_HEADS = NN_HEADS,
    DC_CORES = NN_GRID,
    DC_FANS = NN_FANS,
    DC_SPLIT = NN_SPLIT,
    DC_WIDE = DELTA_VALUE / NN_SPLIT,
    DC_READERS = NN_SPLIT > 1 ? NN_SPLIT + 1 : 1,
    DC_TAKERS = NN_SPLIT > 1 ? 2 : 1,
    DC_MAKERS = NN_GRID - NN_HEADS * DC_READERS,
    DC_TOGETHER = NN_TOGETHER,
    DC_TOKENS = DELTA_UPDATES == 1 ? 32 : 8,
    DC_BLOCKS = 32 / DC_TOKENS,
    DC_JOINED = (DELTA_UPDATES == 3 && NN_SPLIT > 1),
    DC_AT_M = 0,
    DC_AT_N = DELTA_KEY,
    DC_AT_W = 2 * DELTA_KEY,
    DC_AT_Z = 3 * DELTA_KEY,
    DC_AT_Y = 3 * DELTA_KEY + DELTA_VALUE,
    DC_AT_GATE = 3 * DELTA_KEY + 2 * DELTA_VALUE,
    DC_PACKET = 3 * (DELTA_KEY + DELTA_VALUE),
    DC_PACKETS = DC_BLOCKS > 1 ? DC_BLOCKS : 2 * DC_TOGETHER,
    DC_FLAGS = NN_FLAGS,
    DC_WAITING = 4,
    DC_MIXED = DELTA_KEY + DELTA_UPDATES * (DELTA_KEY + DELTA_VALUE),
    DC_GROUPS = 1 + 2 * DELTA_UPDATES,
    DC_INPUTS = DC_MIXED + DELTA_VALUE + (DC_TOGETHER - 1) * 2 * DELTA_VALUE,
    DC_MIXES = DC_GROUPS + DC_TOGETHER - 1,
    DC_FACTORS_AT = 64,
    DC_SCALE_AT = 320,
    DC_TAPS_AT = 2368,
    DC_MOST_DECAY = 70u << DELTA_UNIT,
    DC_ENOUGH = 17u << DELTA_UNIT
};

enum {
    DCCB_PACKET = 16, DCCB_PACKET_EXACT = 17, DCCB_DECAYS = 4, DCCB_NORM = 22, DCCB_SOME = 29, DCCB_OUTPUTS = 31,
    DCCB_IN = 0, DCCB_AB = 1, DCCB_RATE = 2, DCCB_FACTOR = 3, DCCB_ONE = 5, DCCB_Q = 6, DCCB_Q_EXACT = 7,
    DCCB_K = 8, DCCB_V = 9, DCCB_PRODUCTS = 10, DCCB_INVERSE = 11, DCCB_SOLVED = 12, DCCB_COUNT = 13,
    DCCB_FILTER = 14, DCCB_PAST = 15, DCCB_LOWER = 18, DCCB_K_MIXED = 26, DCCB_V_MIXED = 27, DCCB_GATES = 28,
    DCCB_KEYS = 19, DCCB_SUMS = 20, DCCB_K_EXACT = 23,
    DCCB_S = 18, DCCB_S_EXACT = 19, DCCB_E = 20, DCCB_W = 21, DCCB_TASK = 24, DCCB_SENT = 25,
    DCCB_LEFT = 26, DCCB_TURN = 27, DCCB_FINAL = 28, DCCB_ERRORS = 14, DCCB_STORED = 15,
    DCCB_RESULT = 23, DCCB_WIDE = 30
};

enum {
    DC_TASK_END = 0, DC_TASK_CLEAR = 1, DC_TASK_FOLD = 2, DC_TASK_BLOCK = 3, DC_TASK_STATE = 4,
    DC_STAYS = 0, DC_TAKEN_UP = 1, DC_FORGOTTEN = 2, DC_BESIDE = 3, DC_THE_END = 4
};

_Static_assert(DELTA_UPDATES == 1 || DELTA_UPDATES == 3, "updates must be 1 or 3");
_Static_assert(DELTA_VALUE % NN_SPLIT == 0, "value must divide split");
_Static_assert(DC_MAKERS * DC_TOGETHER >= DC_HEADS, "makers insufficient");

BH_INLINE uint32_t dc_piece_of(uint32_t row, uint32_t head) { return (row * DC_HEADS + head) / DC_TOGETHER; }
BH_INLINE uint32_t dc_pieces(uint32_t n) { return ((n + 31u) / 32u) * (DC_HEADS / DC_TOGETHER); }
BH_INLINE uint32_t dc_blocks_of(uint32_t n) { return (n + DC_TOKENS - 1u) / DC_TOKENS; }
BH_INLINE uint32_t dc_blocks_row(uint32_t row, uint32_t n) {
    return n >= 32u * row + 32u ? DC_BLOCKS : dc_blocks_of(n - 32u * row);
}
BH_INLINE uint32_t dc_last_row(uint32_t n) { return (n - 1u) / 32u; }
BH_INLINE uint32_t dc_sem_taken(uint32_t place) { return place; }
BH_INLINE uint32_t dc_sem_there(uint32_t k) { return DC_PACKETS + k; }
BH_INLINE uint32_t dc_sem_free(void) { return DC_PACKETS + DC_SPLIT; }

BH_INLINE uint64_t dc_projection(uint32_t row, uint32_t col, uint32_t off) {
    return d_dram_page(bh_get_common_arg_u32(0u), 2048u, row * NN_EACH + col, off);
}

BH_INLINE uint32_t dc_reader(uint32_t head, uint32_t k) {
    if (DC_READERS == 1) return head * DC_CORES / DC_HEADS;
    const uint32_t high = DC_CORES / NN_WIDE;
    const uint32_t beside = NN_WIDE / ((DC_HEADS + high - 1u) / high);
    return (head % high) * NN_WIDE + (head / high) * beside + (k < DC_SPLIT ? DC_SPLIT - 1u - k : DC_SPLIT);
}

static void dc_find_makers(uint8_t *maker) {
    bool taken[DC_CORES] = {0};
    for (uint32_t h = 0; h < DC_HEADS; ++h)
        for (uint32_t k = 0; k < DC_READERS; ++k) taken[dc_reader(h, k)] = true;
    for (uint32_t c = DC_CORES, m = 0u; c-- > 0u;)
        if (!taken[c]) maker[m++] = (uint8_t)c;
}

typedef struct {
    uint32_t head, part, ready, there, done;
    uint8_t maker[DC_MAKERS];
} dc_packets_t;

static void dc_packets_init(dc_packets_t *p, uint32_t head, uint32_t part, uint32_t ready) {
    p->head = head;
    p->part = part;
    p->ready = ready;
    p->there = bh_cb_write_ptr(DCCB_PACKET);
    p->done = 0u;
    dc_find_makers(p->maker);
}
BH_INLINE BH_L1_PTR dc_pkt_flag(const dc_packets_t *p, uint32_t i) { return bh_l1(p->ready + 4u * (i % DC_FLAGS)); }
BH_INLINE uint32_t dc_pkt_work(const dc_packets_t *p, uint32_t i) { return dc_piece_of(i / DC_BLOCKS, p->head); }
BH_INLINE uint32_t dc_pkt_core(const dc_packets_t *p, uint32_t i) {
    return p->part ? dc_reader(p->head, p->part - 1u) : p->maker[dc_pkt_work(p, i) % DC_MAKERS];
}
BH_INLINE uint32_t dc_pkt_place(const dc_packets_t *p, uint32_t i) {
    return p->part ? (i % DC_PACKETS)
                   : (((dc_pkt_work(p, i) / DC_MAKERS) * DC_TOGETHER + p->head % DC_TOGETHER) * DC_BLOCKS + i % DC_BLOCKS) % DC_PACKETS;
}
BH_INLINE uint64_t dc_pkt_at(const dc_packets_t *p, uint32_t i, uint32_t t) {
    return bh_core_addr(dc_pkt_core(p, i), p->there + (dc_pkt_place(p, i) * DC_PACKET + t) * 4096u);
}
static uint32_t dc_pkt_take(dc_packets_t *p) {
    BH_L1_PTR fl = dc_pkt_flag(p, p->done);
    const uint32_t decay = *fl - 1u;
    *fl = 0u;
    bh_raise(dc_pkt_core(p, p->done), bh_semaphore_addr(dc_sem_taken(dc_pkt_place(p, p->done))), 1u);
    ++p->done;
    return decay;
}

BH_INLINE uint32_t dc_source(uint32_t head, uint32_t t) {
    if (t < DELTA_KEY) return NN_AT_Q + (head / DC_FANS) * DELTA_KEY + t;
    const uint32_t u = (t - DELTA_KEY) / (DELTA_KEY + DELTA_VALUE);
    const uint32_t i = (t - DELTA_KEY) % (DELTA_KEY + DELTA_VALUE);
    return i < DELTA_KEY ? NN_AT_K + ((head / DC_FANS) * DELTA_UPDATES + u) * DELTA_KEY + i
                         : NN_AT_V + (head * DELTA_UPDATES + u) * DELTA_VALUE + i - DELTA_KEY;
}
BH_INLINE uint32_t dc_of_ring(uint32_t t) {
    return t < DELTA_KEY ? t : ((t - DELTA_KEY) / (DELTA_KEY + DELTA_VALUE)) * DELTA_RECORD + DELTA_KEY + (t - DELTA_KEY) % (DELTA_KEY + DELTA_VALUE);
}

static void dc_write_decays(const uint32_t *c, const uint32_t *b, uint32_t m) {
    bh_cb_reserve_back(DCCB_DECAYS, 1u);
    BH_L1_PTR to = bh_l1(bh_cb_write_ptr(DCCB_DECAYS));
    for (uint32_t j = 0; j < 32u; ++j) {
        const bool there = j < m;
        const uint32_t x = there ? d_floating(c[j]) : DELTA_NEVER;
        const uint32_t y = there ? b[j] : 0u;
        const uint32_t col = there ? x : (DELTA_NEVER | 0x80000000u);
        BH_L1_PTR row = to + 512u * (j / 16u) + 16u * (j % 16u);
        BH_L1_PTR up = to + 256u + 64u * (j / 16u) + j % 16u;
        BH_L1_PTR down = to + 768u + 64u * (j / 16u) + j % 16u;
        for (uint32_t i = 0; i < 16u; i += 2u) row[i] = x, row[i + 1u] = y;
        for (uint32_t i = 0; i < 64u; i += 16u) up[i] = col, down[i] = y;
    }
    const uint32_t last = d_floating(c[m - 1u]);
    for (uint32_t i = 0; i < 64u; ++i) to[256u + 128u + i] = last;
    if (DELTA_UPDATES > 1) {
        for (uint32_t t = 0; t < DC_TOKENS; ++t) {
            const uint32_t x = (t + 1u) * DELTA_UPDATES <= m ? d_floating(c[(t + 1u) * DELTA_UPDATES - 1u]) : DELTA_NEVER;
            for (uint32_t i = 0; i < 16u; i += 2u) to[768u + 128u + 16u * t + i] = x;
        }
    }
    bh_settle((uint32_t)(uintptr_t)(DELTA_UPDATES > 1 ? to + 768u + 128u + 16u * (DC_TOKENS - 1u) + 14u
                                                      : to + 256u + 128u + 63u));
    bh_cb_push_back(DCCB_DECAYS, 1u);
}

static void dc_kept_rows(uint64_t page, uint32_t n, uint32_t from, uint32_t b, uint32_t first, uint32_t tiles) {
    if (DELTA_UPDATES == 1) {
        bh_noc_async_write(from, page + d_kept_at(0u) + 4096u * first, 4096u * tiles);
    } else {
        const uint32_t before = 32u * dc_last_row(n) + b * DC_TOKENS;
        const uint32_t there = (n - before < DC_TOKENS ? n - before : DC_TOKENS) * DELTA_UPDATES;
        for (uint32_t j = 0, to = b * DC_TOKENS * DELTA_UPDATES; j < there; ++j, ++to) {
            for (uint32_t t = 0; t < tiles; ++t) {
                for (uint32_t half = 0; half < 2u; ++half) {
                    bh_noc_async_write(from + 4096u * t + d_within(j, half, 64u),
                                       page + d_kept_at(to) + 4096u * (first + t) + d_within(to % 32u, half, 64u), 64u);
                }
            }
        }
    }
}

static void dc_kept_state(uint64_t page, uint32_t n, uint32_t start, uint32_t part, uint32_t room) {
    bh_cb_wait_front(DCCB_FINAL, 1u);
    for (uint32_t k = 0; k < DELTA_KEY; ++k)
        bh_noc_async_write(bh_cb_read_ptr(DCCB_S) + 4096u * DC_WIDE * k,
                           page + DELTA_STATE_AT + 4096u * (k * DELTA_VALUE + part * DC_WIDE), 4096u * DC_WIDE);
    if (part == 0u) {
        bh_l1(room)[0] = start + 32u * dc_last_row(n);
        bh_l1(room)[1] = (n - 32u * dc_last_row(n)) * DELTA_UPDATES;
        bh_settle(room + 4u);
        bh_noc_async_write(room, page, 64u);
    }
    bh_noc_writes_flushed();
    d_sign(DCCB_STORED);
}

static void dc_kept_errors(uint64_t page, uint32_t n, uint32_t b, uint32_t part) {
    bh_cb_wait_front(DCCB_ERRORS, DC_WIDE);
    dc_kept_rows(page, n, bh_cb_read_ptr(DCCB_ERRORS), b, DELTA_KEY + part * DC_WIDE, DC_WIDE);
    bh_noc_writes_flushed();
    bh_cb_pop_front(DCCB_ERRORS, DC_WIDE);
}

// ---- Chunk Compute Helpers ----
// Twice SiLU or twice sigmoid of `tiles` Dst tiles (nn_vectors.hpp activate()).
static void dc_activate(bool silu, uint32_t tiles) {
    if (!bh_is_math()) return;
    bh_sfp_program(11u, 0xA88Bu);
    bh_sfp_program(12u, 0x300Du);
    bh_sfp_program(13u, 0xA974u);
    bh_sfp_program(14u, 0x3505u);
    bh_sfp_set(6u, bh_f32_to_u32(0.4892578125f));
    bh_sfp_set(7u, 0x40000000u);                    // 2.0f
    const uint32_t len = silu ? 32u : 34u;
    bh_tt(BH_TT_REPLAY(0u, len, 1u));
    bh_tt(BH_TT(BH_OPC_SFPLOAD, 0u << 20 | BH_SFP_ADDR_MOD_KEEP << 13 | 0u));
    bh_tt(BH_TT(BH_OPC_SFPLOAD, 1u << 20 | BH_SFP_ADDR_MOD_KEEP << 13 | 2u));
    d_sfp_abs(0u, 0u);
    d_sfp_abs(1u, 1u);
    bh_tt(BH_TT(BH_OPC_SFPLOADI, 2u << 20 | 0x1EA9u));  // .006504058837890625 (FLOATA = 0 or FLOATB)
    bh_sfp_mad(2u, 1u, 11u, 3u, 0u);
    bh_sfp_mad(2u, 0u, 11u, 2u, 0u);
    bh_sfp_mad(3u, 1u, 12u, 3u, 0u);
    bh_sfp_mad(2u, 0u, 12u, 2u, 0u);
    bh_sfp_mad(3u, 1u, 13u, 3u, 0u);
    bh_sfp_mad(2u, 0u, 13u, 2u, 0u);
    bh_sfp_mad(3u, 1u, 14u, 3u, 0u);
    bh_sfp_mad(2u, 0u, 14u, 2u, 0u);
    bh_sfp_mad(3u, 1u, 6u, 3u, 0u);
    bh_sfp_mad(2u, 0u, 6u, 2u, 0u);
    bh_sfp_mad(3u, 1u, BH_L_ONE, 3u, 0u);
    bh_sfp_mad(2u, 0u, BH_L_ONE, 2u, 0u);
    bh_sfp(BH_OPC_SFPARECIP, 0u, 3u, 5u, 0u);
    bh_sfp(BH_OPC_SFPARECIP, 0u, 2u, 4u, 0u);
    bh_sfp_mad(3u, 5u, 7u, 3u, BH_MAD_NEG_A);
    bh_sfp_mad(2u, 4u, 7u, 2u, BH_MAD_NEG_A);
    bh_sfp_mad(3u, 5u, BH_L_ONE, 5u, BH_MAD_NEG_A);
    bh_sfp_mad(2u, 4u, BH_L_ONE, 4u, BH_MAD_NEG_A);
    bh_tt(BH_TT(BH_OPC_SFPLOAD, 2u << 20 | BH_SFP_ADDR_MOD_KEEP << 13 | 0u));
    bh_tt(BH_TT(BH_OPC_SFPLOAD, 3u << 20 | BH_SFP_ADDR_MOD_KEEP << 13 | 2u));
    if (silu) {
        bh_sfp_mad(0u, 4u, 2u, 2u, 0u);
        bh_sfp_mad(1u, 5u, 3u, 3u, 0u);
    } else {
        bh_sfp(BH_OPC_SFPSETSGN, 0u, 4u, 2u, 0u);
        bh_sfp(BH_OPC_SFPSETSGN, 0u, 5u, 3u, 0u);
        bh_sfp_mad(BH_L_ONE, 2u, BH_L_ONE, 2u, 0u);
        bh_sfp_mad(BH_L_ONE, 3u, BH_L_ONE, 3u, 0u);
    }
    bh_tt(BH_TT(BH_OPC_SFPSTORE, 2u << 20 | BH_SFP_ADDR_MOD_NEXT << 13 | 0u));
    bh_tt(BH_TT(BH_OPC_SFPSTORE, 3u << 20 | BH_SFP_ADDR_MOD_NEXT << 13 | 0u));

    for (uint32_t t = 0; t < tiles; ++t) {
        d_sfpu_begin(t);
        for (uint32_t f = 0; f < 4u; ++f) {
            for (uint32_t v = 0; v < 4u; ++v) bh_tt(BH_TT_REPLAY(0u, len, 0u));
            bh_tt(BH_TT_SETRWC(0u, BH_RWC_D, 8u, BH_RWC_D));
            bh_tt(BH_TT_SETRWC(0u, BH_RWC_D, 8u, BH_RWC_D));
        }
        bh_tt(BH_TT_SETRWC(0u, 0u, 0u, BH_RWC_D));
    }
    bh_sfp_program(11u, 0xBF800000u);
    d_sfpu_end();
}

static void dc_unit_length(uint32_t n, uint32_t scale_bits) {
    if (!bh_is_math()) return;
    d_sfpu_begin(0u);
    for (uint32_t g = 0; g < 8u; ++g) {
        d_sfp_base(0u, d_at(0u, g, 0u));
        bh_sfp_mov(BH_L_ZERO, 0u);
        for (uint32_t t = 0; t < n; ++t) {
            for (uint32_t k = 0; k < 4u; ++k) {
                d_sfp_load(1u, d_dst_row(t, d_at(0u, 0u, k)));
                bh_sfp_mad(1u, 1u, 0u, 0u, 0u);
            }
        }
        d_sfp_across(0u, 1u);
        bh_sfp_set(1u, bh_f32_to_u32(4e-6f));
        bh_sfp_mad(BH_L_ONE, 0u, 1u, 0u, 0u);
        d_sfp_inv_sqrt(0u, 1u, 2u, 3u, 4u);
        bh_sfp_set(1u, scale_bits);
        bh_sfp_mad(0u, 1u, BH_L_ZERO, 1u, 0u);
        bh_sfp_set(2u, DS_KEY_HALF_B);
        for (uint32_t t = 0; t < n; ++t) {
            for (uint32_t k = 0; k < 4u; ++k) {
                const uint32_t r = d_dst_row(t, d_at(0u, 0u, k));
                d_sfp_load(0u, r);
                bh_sfp_mad(0u, 1u, BH_L_ZERO, 0u, 0u);
                bh_sfp(BH_OPC_SFPIADD, 0u, 2u, 0u, 4u);
                d_sfp_store(0u, r);
            }
        }
    }
    d_sfpu_end();
}

static void dc_convolve(uint32_t n) {
    if (!bh_is_math()) return;
    for (uint32_t t = 0; t < n; ++t) {
        d_sfpu_begin(t);
        const uint32_t taps = 32u * (n - t) + d_at(t / 2u, 0u, t % 2u);
        const uint32_t above = taps + 32u;
        for (uint32_t k = 0; k < 4u; ++k) {
            d_sfp_load(0u, 2u * (taps + d_vec(0u, k)));
            bh_sfp_mov(0u, 1u);
            bh_sfp_mov(0u, 2u);
            bh_sfp_mov(0u, 3u);
            d_sfp_transp();
            bh_tt(BH_TT(BH_OPC_SFPCONFIG, 12u << 4));
            bh_sfp_mov(1u, 0u);
            bh_tt(BH_TT(BH_OPC_SFPCONFIG, 13u << 4));
            bh_sfp_mov(2u, 0u);
            bh_tt(BH_TT(BH_OPC_SFPCONFIG, 14u << 4));
            bh_sfp_mov(3u, 0u);
            bh_tt(BH_TT(BH_OPC_SFPCONFIG, 11u << 4));
            for (int32_t pass = 1; pass >= 0; --pass) {
                const uint32_t g = (uint32_t)pass * 4u;
                d_sfp_load(4u, g ? 2u * d_vec(g - 1u, k) : 2u * (above + d_vec(0u, k)));
                for (uint32_t r = 0; r < 4u; ++r) d_sfp_load(r, 2u * d_vec(g + r, k));
                bh_sfp_mov(0u, 5u);
                bh_sfp_mov(1u, 6u);
                bh_sfp_mov(2u, 7u);
                d_sfp_transp();
                bh_sfp_mad(3u, 11u, BH_L_ZERO, 3u, 0u);
                bh_sfp_mad(2u, 14u, 3u, 3u, 0u);
                bh_sfp_mad(2u, 11u, BH_L_ZERO, 2u, 0u);
                bh_sfp_mad(1u, 13u, 3u, 3u, 0u);
                bh_sfp_mad(1u, 14u, 2u, 2u, 0u);
                bh_sfp_mad(1u, 11u, BH_L_ZERO, 1u, 0u);
                bh_sfp_mad(0u, 12u, 3u, 3u, 0u);
                bh_sfp_mad(0u, 13u, 2u, 2u, 0u);
                bh_sfp_mad(0u, 14u, 1u, 1u, 0u);
                bh_sfp_mad(0u, 11u, BH_L_ZERO, 0u, 0u);
                bh_sfp_mad(7u, 12u, 2u, 2u, 0u);
                bh_sfp_mad(7u, 13u, 1u, 1u, 0u);
                bh_sfp_mad(7u, 14u, 0u, 0u, 0u);
                bh_sfp_mad(6u, 12u, 1u, 1u, 0u);
                bh_sfp_mad(6u, 13u, 0u, 0u, 0u);
                bh_sfp_mad(5u, 12u, 0u, 0u, 0u);
                d_sfp_transp();
                for (uint32_t r = 0; r < 4u; ++r) d_sfp_store(r, 2u * d_vec(g + r, k));
            }
        }
    }
    bh_sfp_program(11u, 0xBF800000u);
    d_sfpu_end();
}

static void dc_share_math(void) {
    if (!bh_is_math()) return;
    d_sfpu_begin(0u);
    bh_sfp_set(5u, DS_KEY_HALF_B);
    for (uint32_t k = 0; k < 4u; ++k) {
        d_sfp_load(1u, d_dst_row(DELTA_KEY, d_at(1u, k / 2u, k % 2u)));
        d_sfp_load(2u, d_dst_row(DELTA_KEY, d_at(1u, 2u, 0u)));
        bh_sfp_mad(BH_L_ONE, 1u, 2u, 4u, BH_MAD_NEG_C);
        d_sfp_fading(4u, 1u, 2u, 3u);
        for (uint32_t t = 0; t < DELTA_KEY; ++t) {
            for (uint32_t g = 0; g < 8u; ++g) {
                const uint32_t r = d_dst_row(t, d_at(g / 4u, g % 4u, k));
                d_sfp_load(0u, r);
                bh_sfp_mad(0u, 4u, BH_L_ZERO, 0u, 0u);
                bh_sfp(BH_OPC_SFPIADD, 0u, 5u, 0u, 4u);
                d_sfp_store(0u, r);
            }
        }
    }
    d_sfpu_end();
}

static void dc_turn(uint32_t from, uint32_t first, uint32_t cb, uint32_t to) {
    bh_tile_regs_acquire();
    d_transpose_init(from);
    for (uint32_t t = 0; t < DELTA_KEY; ++t) d_transpose_tile(from, first + t, t);
    d_transpose_end();
    d_copy_tiles(DCCB_DECAYS, 0u, DELTA_KEY, 1u);
    dc_share_math();
    d_pack_tiles(cb, to, DELTA_KEY);
}

static void dc_finish_block(uint32_t gates, uint32_t gate, uint32_t block) {
    bh_cb_reserve_back(DCCB_RESULT, DELTA_VALUE);
    d_copy_tiles(gates, gate, DELTA_VALUE, DELTA_VALUE);
    if (!NN_NORM_FIRST) d_copy_tiles(DCCB_NORM, 0u, 2u * DELTA_VALUE, 1u);
    if (bh_is_math()) {
        d_sfpu_begin(0u);
        for (uint32_t g = block * (DC_TOKENS / 4u); g < (block + 1u) * (DC_TOKENS / 4u); ++g) {
            d_sfp_base(0u, d_at(0u, g, 0u));
            bh_sfp_mov(BH_L_ZERO, 0u);
            for (uint32_t t = 0; t < DELTA_VALUE; ++t) {
                for (uint32_t k = 0; k < 4u; ++k) {
                    const uint32_t r = d_dst_row(t, d_at(0u, 0u, k));
                    d_sfp_load(1u, r);
                    if (!NN_NORM_FIRST) {
                        d_sfp_load(2u, d_dst_row(DELTA_VALUE + t, d_at(0u, 0u, k)));
                        bh_sfp_mad(1u, 2u, BH_L_ZERO, 1u, 0u);
                        d_sfp_store(1u, r);
                    }
                    bh_sfp_mad(1u, 1u, 0u, 0u, 0u);
                }
            }
            d_sfp_across(0u, 1u);
            bh_sfp_set(1u, bh_f32_to_u32(1.0f / (32u * DELTA_VALUE)));
            bh_sfp_set(2u, NN_EPS);
            bh_sfp_mad(0u, 1u, 2u, 0u, 0u);
            d_sfp_inv_sqrt(0u, 1u, 2u, 3u, 4u);
            const uint32_t moved = 2u * (g % 4u) + (g / 4u) * 16u;
            for (uint32_t t = 0; t < DELTA_VALUE; ++t) {
                for (uint32_t k = 0; k < 4u; ++k) {
                    const uint32_t r = d_dst_row(t, d_at(0u, 0u, k));
                    d_sfp_load(1u, r);
                    bh_sfp_mad(1u, 0u, BH_L_ZERO, 1u, 0u);
                    if (NN_NORM_FIRST) {
                        d_sfp_load(2u, d_dst_row(DELTA_VALUE + t, d_at(0u, 0u, k)));
                    } else {
                        d_sfp_load(2u, d_dst_row(2u * DELTA_VALUE, d_vec(t, k)) - 2u * moved);
                    }
                    bh_sfp_mad(1u, 2u, BH_L_ZERO, 1u, 0u);
                    d_sfp_store(1u, r);
                }
            }
        }
        d_sfpu_end();
    }
    d_pack_tiles(DCCB_RESULT, 0u, DELTA_VALUE);
    bh_cb_push_back(DCCB_RESULT, DELTA_VALUE);
}

// ---- nn_delta_chunk_make_main ----
static void dc_make_rates_math(uint32_t tiles) {
    if (!bh_is_math()) return;
    bh_sfpu_use(BH_SFPU_EXP);
    for (uint32_t t = 0; t < tiles; ++t) {
        d_sfpu_begin(t);
        d_sfp_load(0u, 0u);
        d_sfp_load(1u, 6u);
        bh_sfp_mad(BH_L_ONE, 0u, 1u, 0u, 0u);
        d_sfp_store(0u, 6u);
        d_sfp_abs(0u, 0u);
        bh_sfp_mad(BH_L_ZERO, 0u, 0u, 0u, BH_MAD_NEG_C);
        bh_sfp_set(7u, BH_EXP_ROUNDER);
        d_sfp_exp_l0_to_l2();
        static const float poly[7] = {
            -0.00853924826f, 0.0440897867f, -0.107681952f, 0.177452594f,
            -0.244954705f, 0.332754821f, -0.499974042f
        };
        bh_sfp_set(0u, bh_f32_to_u32(poly[0]));
        for (uint32_t i = 1; i < 7u; ++i) {
            bh_sfp_set(1u, bh_f32_to_u32(poly[i]));
            bh_sfp_mad(0u, 2u, 1u, 0u, 0u);
        }
        bh_sfp_set(1u, bh_f32_to_u32(0.999999821f));
        bh_sfp_mad(0u, 2u, 1u, 0u, 0u);
        bh_sfp_mad(0u, 2u, BH_L_ZERO, 0u, 0u);
        d_sfp_load(1u, 6u);
        bh_sfp_if(1u, D_SFP_IF_GT0);
        bh_sfp_mad(BH_L_ONE, 0u, 1u, 0u, 0u);
        bh_sfp_endif();
        d_sfp_load(1u, 4u);
        bh_sfp_mad(0u, 1u, BH_L_ZERO, 0u, 0u);
        bh_sfp_set(1u, NN_FLOOR);
        bh_sfp_sort(0u, 1u);
        bh_sfp_set(1u, bh_f32_to_u32(524288.0f));
        bh_sfp_mad(0u, 1u, BH_L_ZERO, 0u, 0u);
        d_sfp_store(0u, 0u);
        d_sfp_load(0u, 2u);
        bh_sfp_mad(BH_L_ZERO, 0u, 0u, 0u, BH_MAD_NEG_C);
        d_sfp_exp_l0_to_l2();
        bh_sfp_mad(BH_L_ONE, BH_L_ONE, 2u, 0u, 0u);
        bh_sfp(BH_OPC_SFPARECIP, 0u, 0u, 1u, 0u);
        bh_sfp_set(3u, 0x40000000u);
        for (uint32_t i = 0; i < 2u; ++i) {
            bh_sfp_mad(0u, 1u, 3u, 2u, BH_MAD_NEG_A);
            bh_sfp_mad(1u, 2u, BH_L_ZERO, 1u, 0u);
        }
        d_sfp_store(1u, 2u);
    }
    d_sfpu_end();
}

static void dc_blank(uint32_t tiles, uint32_t rows) {
    if (!bh_is_math()) return;
    for (uint32_t t = 0; t < tiles; ++t) {
        d_sfpu_begin(t);
        for (uint32_t g = rows / 4u; g < 8u; ++g) {
            const int32_t thresh = (int32_t)rows - (int32_t)(4u * g);
            bh_sfp(BH_OPC_SFPSHFT, 0xFFCu, D_LREG_LANE, 1u, 5u);
            bh_sfp(BH_OPC_SFPIADD, (uint32_t)(-thresh) & 0xFFFu, 1u, 1u, 5u);
            for (uint32_t k = 0; k < 4u; ++k) {
                d_sfp_load(0u, 2u * d_vec(g, k));
                bh_sfp_if(1u, D_SFP_IF_GE0);
                bh_sfp_mov(BH_L_ZERO, 0u);
                bh_sfp_endif();
                d_sfp_store(0u, 2u * d_vec(g, k));
            }
        }
    }
    d_sfpu_end();
}

static void dc_interleave(void) {
    if (!bh_is_math()) return;
    d_sfpu_begin(0u);
    for (uint32_t k = 0; k < 4u; ++k) {
        for (uint32_t g = 0; g < 8u; ++g) {
            const uint32_t to = 3u + g / 2u, first = (g % 2u) * 3u;
            const uint32_t base = 2u * (k / 2u * 8u + k % 2u);
            d_sfp_load(0u, 64u * 0u + base + 2u * d_vec(g, 0u));
            d_sfp_load(1u, 64u * 1u + base + 2u * d_vec(g, 0u));
            d_sfp_load(2u, 64u * 2u + base + 2u * d_vec(g, 0u));
            bh_sfp_mov(0u, 3u);
            bh_sfp_mov(1u, 4u);
            bh_sfp_mov(2u, 5u);
            bh_sfp_mov(0u, 6u);
            bh_sfp_mov(1u, 7u);
            d_sfp_transp();
            bh_sfp_mov(D_LREG_LANE, 6u);
            bh_sfp(BH_OPC_SFPIADD, (uint32_t)(-48) & 0xFFFu, 6u, 6u, 5u);
            bh_sfp_if(6u, D_SFP_IF_GE0);
            bh_sfp_mov(1u, 0u);
            bh_sfp_endif();
            d_sfp_store(0u, d_dst_row(to, d_vec(first, 0u)) + base);
            bh_sfp_mov(D_LREG_LANE, 6u);
            bh_sfp(BH_OPC_SFPIADD, (uint32_t)(-32) & 0xFFFu, 6u, 6u, 5u);
            bh_sfp_if(6u, D_SFP_IF_GE0);
            bh_sfp_mov(7u, 5u);
            bh_sfp_endif();
            d_sfp_store(5u, d_dst_row(to, d_vec(first + 1u, 0u)) + base);

            d_sfp_load(0u, 64u * 2u + base + 2u * d_vec(g, 0u));
            d_sfp_load(1u, 64u * 0u + base + 2u * d_vec(g, 0u));
            d_sfp_load(2u, 64u * 1u + base + 2u * d_vec(g, 0u));
            bh_sfp_mov(0u, 3u);
            bh_sfp_mov(0u, 4u);
            bh_sfp_mov(0u, 5u);
            bh_sfp_mov(0u, 6u);
            bh_sfp_mov(0u, 7u);
            d_sfp_transp();
            bh_sfp_mov(D_LREG_LANE, 6u);
            bh_sfp(BH_OPC_SFPIADD, (uint32_t)(-16) & 0xFFFu, 6u, 6u, 5u);
            bh_sfp_if(6u, D_SFP_IF_GE0);
            bh_sfp_mov(3u, 2u);
            bh_sfp_endif();
            d_sfp_store(2u, d_dst_row(to, d_vec(first + 2u, 0u)) + base);
        }
    }
    d_sfpu_end();
}

static void dc_weigh(uint32_t block) {
    if (!bh_is_math()) return;
    d_sfpu_begin(0u);
    bh_sfp_set(7u, DS_KEY_HALF_B);
    for (uint32_t k = 0; k < 4u; ++k) {
        d_sfp_load(5u, d_dst_row(2u, d_at(1u, k / 2u, k % 2u)));  // c_of_column
        for (uint32_t g = 0; g < 8u; ++g) {
            const uint32_t i = d_vec(g, k);
            if (g / 4u < k / 2u) {
                if (DELTA_UPDATES == 1) d_sfp_store(BH_L_ZERO, d_dst_row(0u, i));
                continue;
            }
            d_sfp_load(0u, d_dst_row(2u, d_at(0u, g, 0u)));
            bh_sfp_mad(BH_L_ONE, 5u, 0u, 0u, BH_MAD_NEG_C);
            d_sfp_fading(0u, 1u, 2u, 3u);
            d_sfp_load(1u, d_dst_row(1u, i));
            d_sfp_load(2u, d_dst_row(2u, d_at(0u, g, 1u)));
            bh_sfp_mad(1u, 0u, BH_L_ZERO, 1u, 0u);
            bh_sfp_mad(1u, 2u, BH_L_ZERO, 1u, 0u);
            d_sfp_store(1u, d_dst_row(1u, i));
            if (DELTA_UPDATES == 1) {
                d_sfp_load(1u, d_dst_row(0u, i));
                bh_sfp_mad(1u, 0u, BH_L_ZERO, 0u, 0u);
                bh_sfp(BH_OPC_SFPIADD, 0u, 7u, 0u, 4u);
                if (g / 4u == k / 2u) {
                    bh_sfp_set(1u, 14u);
                    bh_sfp_mov(D_LREG_LANE, 2u);
                    bh_sfp(0x7Eu, 0u, 1u, 2u, 0u);
                    bh_sfp(BH_OPC_SFPSHFT, 0xFFCu, D_LREG_LANE, 3u, 5u);
                    bh_sfp(BH_OPC_SFPIADD, 0u, 2u, 3u, 6u);
                    const int32_t off = (int32_t)(k % 2u) - 4 * (int32_t)(g % 4u);
                    bh_sfp(BH_OPC_SFPIADD, (uint32_t)(off - 1) & 0xFFFu, 3u, 3u, 5u);
                    bh_sfp_if(3u, D_SFP_IF_GE0);
                    bh_sfp_mov(BH_L_ZERO, 0u);
                    bh_sfp_endif();
                }
                d_sfp_store(0u, d_dst_row(0u, i));
            }
        }
    }
    if (DELTA_UPDATES > 1) {
        for (uint32_t g = 0; g < DC_TOKENS / 4u; ++g) {
            for (uint32_t k = 0; k < 4u; ++k) {
                const uint32_t i = d_vec(block * (DC_TOKENS / 4u) + g, k);
                d_sfp_load(0u, d_dst_row(2u, d_at(1u, k / 2u, k % 2u)));
                d_sfp_load(1u, d_dst_row(2u, d_at(1u, 6u + g, 0u)));
                bh_sfp_mad(BH_L_ONE, 0u, 1u, 0u, BH_MAD_NEG_C);
                d_sfp_fading(0u, 1u, 2u, 3u);
                d_sfp_load(1u, d_dst_row(0u, i));
                bh_sfp_mad(1u, 0u, BH_L_ZERO, 0u, 0u);
                bh_sfp_set(1u, 14u);
                bh_sfp_mov(D_LREG_LANE, 2u);
                bh_sfp(0x7Eu, 0u, 1u, 2u, 0u);
                bh_sfp(BH_OPC_SFPSHFT, 0xFFCu, D_LREG_LANE, 3u, 5u);  // row
                // ahead = col - (1 + (updates - 1)) * row + 16*(k/2) + k%2 - 4*updates*g - (updates - 1)
                bh_sfp_mov(2u, 4u);
                for (uint32_t u = 0; u < DELTA_UPDATES; ++u)
                    bh_sfp(BH_OPC_SFPIADD, 0u, 4u, 3u, 6u), bh_sfp_mov(3u, 4u);
                const int32_t off = 16 * (int32_t)(k / 2u) + (int32_t)(k % 2u) -
                                    4 * (int32_t)DELTA_UPDATES * (int32_t)g - (int32_t)(DELTA_UPDATES - 1u);
                bh_sfp(BH_OPC_SFPIADD, (uint32_t)(off - 1) & 0xFFFu, 4u, 4u, 5u);
                bh_sfp_if(4u, D_SFP_IF_GE0);
                bh_sfp_mov(BH_L_ZERO, 0u);
                bh_sfp_endif();
                bh_sfp(BH_OPC_SFPIADD, 0u, 7u, 0u, 4u);
                d_sfp_store(0u, d_dst_row(0u, i));
            }
        }
    }
    d_sfpu_end();
}

// Triangular forward solve of (I + L) X = I where `lower_addr` is BF16 L in L1, I is in Dst[1], out -> Dst[0].
static void dc_triangle_solve(uint32_t lower_addr) {
    if (!bh_is_math()) return;
    bh_invalidate_l1();
    const volatile uint16_t *L = (const volatile uint16_t *)(uintptr_t)lower_addr;
    d_sfpu_begin(0u);
    for (uint32_t g = 0; g < 8u; ++g) {
        for (uint32_t l = 0; l < 4u; ++l) d_sfp_load(l, d_dst_row(1u, d_vec(g, l)));
        d_sfp_transp();
        for (uint32_t i = 0; i < 4u * g; ++i) {
            d_sfp_load(4u, d_dst_row(1u, d_vec(i / 4u, i % 4u)));
            for (uint32_t l = 0; l < 4u; ++l) {
                const uint32_t r = 4u * g + l;
                const uint16_t raw = L[((r / 16u) * 2u + i / 16u) * 256u + (r % 16u) * 16u + i % 16u];
                if (raw & 0x7FFFu) {
                    bh_tt(BH_TT(BH_OPC_SFPLOADI, 7u << 20 | (raw ^ 0x8000u)));
                    bh_sfp_mad(7u, 4u, l, l, 0u);
                }
            }
        }
        for (uint32_t l = 1u; l < 4u; ++l) {
            const uint32_t r = 4u * g + l;
            for (uint32_t c = 0; c < l; ++c) {
                const uint32_t i = 4u * g + c;
                const uint16_t raw = L[((r / 16u) * 2u + i / 16u) * 256u + (r % 16u) * 16u + i % 16u];
                if (raw & 0x7FFFu) {
                    bh_tt(BH_TT(BH_OPC_SFPLOADI, 7u << 20 | (raw ^ 0x8000u)));
                    bh_sfp_mad(7u, c, l, l, 0u);
                }
            }
        }
        for (uint32_t l = 0; l < 4u; ++l) d_sfp_store(l, d_dst_row(1u, d_vec(g, l)));
        d_sfp_transp();
        for (uint32_t l = 0; l < 4u; ++l) d_sfp_store(l, d_dst_row(0u, d_vec(g, l)));
    }
    d_sfpu_end();
}

static void dc_divide(void) {
    if (!bh_is_math()) return;
    d_sfpu_begin(0u);
    bh_sfp_set(6u, bh_f32_to_u32(0.5f));
    bh_sfp_set(7u, DS_KEY_HALF_B);
    for (uint32_t k = 0; k < 4u; ++k) {
        d_sfp_load(4u, d_dst_row(2u, d_at(1u, 4u + k / 2u, k % 2u)));  // b_of_column
        d_sfp_load(5u, d_dst_row(2u, d_at(1u, k / 2u, k % 2u)));
        bh_sfp_mad(BH_L_ZERO, 5u, 5u, 5u, BH_MAD_NEG_C);
        d_sfp_fading(5u, 1u, 2u, 3u);
        for (uint32_t g = 0; g < 8u; ++g) {
            const uint32_t r0 = d_dst_row(0u, d_vec(g, k)), r1 = d_dst_row(1u, d_vec(g, k));
            d_sfp_load(0u, r0);
            bh_sfp_mad(0u, 4u, BH_L_ZERO, 0u, 0u);
            bh_sfp_mad(0u, 6u, BH_L_ZERO, 1u, 0u);
            bh_sfp(BH_OPC_SFPIADD, 0u, 7u, 1u, 4u);
            d_sfp_store(1u, r1);
            bh_sfp_mad(0u, 5u, BH_L_ZERO, 0u, BH_MAD_NEG_A);
            bh_sfp(BH_OPC_SFPIADD, 0u, 7u, 0u, 4u);
            d_sfp_store(0u, r0);
        }
    }
    d_sfpu_end();
}

static void dc_fade(uint32_t block) {
    if (!bh_is_math()) return;
    d_sfpu_begin(0u);
    const uint32_t first = block * (DC_TOKENS / 4u);
    for (uint32_t g = first; g < (block + 1u) * (DC_TOKENS / 4u); ++g) {
        const uint32_t c_row = d_dst_row(DELTA_KEY, DELTA_UPDATES == 1 ? d_at(0u, g, 0u) : d_at(1u, 6u + (g - first), 0u));
        d_sfp_load(4u, c_row);
        bh_sfp_mad(BH_L_ZERO, 4u, 4u, 4u, BH_MAD_NEG_C);
        d_sfp_fading(4u, 1u, 2u, 3u);
        for (uint32_t t = 0; t < DELTA_KEY; ++t) {
            for (uint32_t k = 0; k < 4u; ++k) {
                const uint32_t r = d_dst_row(t, d_vec(g, k));
                d_sfp_load(0u, r);
                bh_sfp_mad(0u, 4u, BH_L_ZERO, 0u, 0u);
                d_sfp_store(0u, r);
            }
        }
    }
    d_sfpu_end();
}

static void dc_scale(void) {
    if (!bh_is_math()) return;
    d_sfpu_begin(0u);
    for (uint32_t t = 0; t < DELTA_VALUE; ++t) {
        for (uint32_t k = 0; k < 4u; ++k) {
            d_sfp_load(1u, d_dst_row(DELTA_VALUE, d_vec(t, k)));
            for (uint32_t g = 0; g < 8u; ++g) {
                const uint32_t r = d_dst_row(t, d_vec(g, k));
                d_sfp_load(0u, r);
                bh_sfp_mad(0u, 1u, BH_L_ZERO, 0u, 0u);
                d_sfp_store(0u, r);
            }
        }
    }
    d_sfpu_end();
}

static void dc_mix_cb(uint32_t n, uint32_t length_bits, uint32_t out, uint32_t rows) {
    bh_cb_wait_front(DCCB_IN, n);
    bh_cb_wait_front(DCCB_FILTER, 1u);
    bh_cb_wait_front(DCCB_PAST, 1u);
    bh_cb_reserve_back(out, n);
    bh_tile_regs_acquire();
    d_copy_tiles(DCCB_IN, 0u, 0u, n);
    bh_reconfig_srca(DCCB_FILTER);
    bh_copy_init(DCCB_FILTER);
    bh_copy_tile(DCCB_FILTER, 0u, n);
    bh_reconfig_srca(DCCB_PAST);
    bh_copy_init(DCCB_PAST);
    bh_copy_tile(DCCB_PAST, 0u, n + 1u);
    dc_convolve(n);
    dc_activate(true, n);
    if (length_bits) dc_unit_length(n, length_bits);
    if (rows < 32u) dc_blank(n, rows);
    d_pack_tiles(out, 0u, n);
    bh_cb_pop_front(DCCB_IN, n);
    bh_cb_pop_front(DCCB_FILTER, 1u);
    bh_cb_pop_front(DCCB_PAST, 1u);
    bh_cb_push_back(out, n);
}

static void dc_order_updates(uint32_t from, uint32_t out, uint32_t n) {
    bh_cb_wait_front(from, DELTA_UPDATES * n);
    bh_cb_reserve_back(out, DC_BLOCKS * n);
    for (uint32_t t = 0; t < n; ++t) {
        bh_tile_regs_acquire();
        for (uint32_t u = 0; u < DELTA_UPDATES; ++u) d_copy_tiles(from, u * n + t, u, 1u);
        dc_interleave();
        bh_tile_regs_commit();
        bh_tile_regs_wait();
        if (bh_is_pack()) {
            bh_reconfig_pack(out);
            for (uint32_t b = 0; b < DC_BLOCKS; ++b) bh_pack_tile_at(DELTA_UPDATES + b, out, b * n + t);
        }
        bh_tile_regs_release();
    }
    bh_cb_pop_front(from, DELTA_UPDATES * n);
    bh_cb_push_back(out, DC_BLOCKS * n);
}

static void dc_make_block(uint32_t b, uint32_t place) {
    bh_cb_wait_front(DCCB_DECAYS, 1u);
    bh_cb_reserve_back(DCCB_PRODUCTS, 1u);
    bh_cb_reserve_back(DCCB_LOWER, 1u);
    bh_tile_regs_acquire();
    bh_matmul_init(DCCB_Q, DCCB_K, 1u, 1u, 1u, DELTA_KEY);
    for (uint32_t t = 0; t < DELTA_KEY; ++t) bh_matmul_block(DCCB_Q, DCCB_K, t, b * DELTA_KEY + t, 0u, 1u, 1u, DELTA_KEY);
    bh_reconfig_srcb(DCCB_K);
    bh_matmul_init(DCCB_K, DCCB_K, 1u, 1u, 1u, DELTA_KEY);
    for (uint32_t t = 0; t < DELTA_KEY; ++t)
        bh_matmul_block(DCCB_K, DCCB_K, b * DELTA_KEY + t, b * DELTA_KEY + t, 1u, 1u, 1u, DELTA_KEY);
    d_copy_tiles(DCCB_DECAYS, 0u, 2u, 1u);
    dc_weigh(b);
    bh_tile_regs_commit();
    bh_tile_regs_wait();
    if (bh_is_pack()) {
        bh_reconfig_pack(DCCB_PRODUCTS);
        bh_pack_tile_at(0u, DCCB_PRODUCTS, 0u);
        bh_reconfig_pack(DCCB_LOWER);
        bh_pack_tile_at(1u, DCCB_LOWER, 0u);
    }
    bh_tile_regs_release();
    bh_cb_push_back(DCCB_PRODUCTS, 1u);
    bh_cb_push_back(DCCB_LOWER, 1u);

    bh_cb_wait_front(DCCB_PRODUCTS, 1u);
    bh_cb_wait_front(DCCB_LOWER, 1u);
    uint32_t lower_addr = 0u;
    if (bh_is_unpack()) {
        lower_addr = bh_cb_read_ptr(DCCB_LOWER);
        bh_reg_write(BH_TENSIX_MAILBOX(2u), lower_addr);
    } else if (bh_is_math()) {
        lower_addr = bh_reg_read(BH_TENSIX_MAILBOX(1u));
    }
    bh_cb_reserve_back(DCCB_INVERSE, 2u);
    bh_tile_regs_acquire();
    d_copy_tiles(DCCB_ONE, 0u, 1u, 1u);
    dc_triangle_solve(lower_addr);
    d_copy_tiles(DCCB_DECAYS, 0u, 2u, 1u);
    dc_divide();
    d_pack_tiles(DCCB_INVERSE, 0u, 2u);
    bh_cb_push_back(DCCB_INVERSE, 2u);

    bh_cb_wait_front(DCCB_INVERSE, 2u);
    bh_cb_reserve_back(DCCB_SOLVED, 1u);
    bh_tile_regs_acquire();
    d_product(DCCB_INVERSE, 0u, DCCB_K, b * DELTA_KEY, DELTA_KEY, 1u);
    d_pack_tiles(DCCB_PACKET, DC_AT_M, DELTA_KEY);
    bh_tile_regs_acquire();
    d_product(DCCB_INVERSE, 1u, DCCB_V, b * DELTA_VALUE, DELTA_VALUE, 1u);
    d_pack_tiles(DCCB_PACKET, DC_AT_Z, DELTA_VALUE);
    d_sign(DCCB_SOLVED);
    bh_cb_pop_front(DCCB_INVERSE, 2u);
    d_take(DCCB_SOLVED);
    bh_tile_regs_acquire();
    d_copy_tiles(DCCB_Q_EXACT, 0u, 0u, DELTA_KEY);
    d_copy_tiles(DCCB_DECAYS, 0u, DELTA_KEY, 1u);
    dc_fade(b);
    d_product(DCCB_PRODUCTS, 0u, DCCB_PACKET, place + DC_AT_M, DELTA_KEY, 1u);
    d_pack_tiles(DCCB_PACKET, DC_AT_N, DELTA_KEY);
    bh_tile_regs_acquire();
    d_product(DCCB_PRODUCTS, 0u, DCCB_PACKET, place + DC_AT_Z, DELTA_VALUE, 1u);
    d_pack_tiles(DCCB_PACKET, DC_AT_Y, DELTA_VALUE);
    bh_cb_pop_front(DCCB_PRODUCTS, 1u);
    bh_cb_pop_front(DCCB_LOWER, 1u);
    dc_turn(DCCB_K, b * DELTA_KEY, DCCB_PACKET, DC_AT_W);
    bh_cb_pop_front(DCCB_DECAYS, 1u);
}

void nn_delta_chunk_make_main(uint32_t risc) {
    bh_compute_init(risc);
    const uint32_t me = bh_get_arg_u32(0u);
    bh_compute_hw_startup(DCCB_Q, DCCB_K, DCCB_PACKET);
    bh_cb_wait_front(DCCB_ONE, 1u);
    uint32_t cnt_word[1];
    d_recv_msg(DCCB_COUNT, cnt_word, 1u);
    const uint32_t n = cnt_word[0], one = bh_f32_to_u32(1.0f);
    for (uint32_t i = me, made = 0u; i < dc_pieces(n); i += DC_MAKERS) {
        const uint32_t row = i / (DC_HEADS / DC_TOGETHER), rows = n - row * 32u < 32u ? n - row * 32u : 32u;
        const uint32_t some = dc_blocks_row(row, n);
        bh_cb_wait_front(DCCB_RATE, DC_TOGETHER * some);
        bh_cb_reserve_back(DCCB_FACTOR, DC_TOGETHER * some);
        bh_tile_regs_acquire();
        d_copy_tiles(DCCB_RATE, 0u, 0u, DC_TOGETHER * some);
        dc_make_rates_math(DC_TOGETHER * some);
        d_pack_tiles(DCCB_FACTOR, 0u, DC_TOGETHER * some);
        bh_cb_pop_front(DCCB_RATE, DC_TOGETHER * some);
        bh_cb_push_back(DCCB_FACTOR, DC_TOGETHER * some);

        dc_mix_cb(DELTA_KEY, NN_ROOT, DCCB_Q, rows);
        if (DELTA_UPDATES == 1) {
            dc_mix_cb(DELTA_KEY, one, DCCB_K, rows);
        } else {
            for (uint32_t u = 0; u < DELTA_UPDATES; ++u) {
                dc_mix_cb(DELTA_KEY, one, DCCB_K_MIXED, rows);
                dc_mix_cb(DELTA_VALUE, 0u, DCCB_V_MIXED, rows);
            }
            dc_order_updates(DCCB_K_MIXED, DCCB_K, DELTA_KEY);
            dc_order_updates(DCCB_V_MIXED, DCCB_V, DELTA_VALUE);
        }
        bh_cb_wait_front(DCCB_Q, DELTA_KEY);
        bh_cb_wait_front(DCCB_K, DC_BLOCKS * DELTA_KEY);
        if (row == dc_last_row(n)) {
            bh_cb_reserve_back(DCCB_KEYS, DC_BLOCKS * DELTA_KEY);
            for (uint32_t t = 0; t < DC_BLOCKS * DELTA_KEY; t += DELTA_KEY) {
                bh_tile_regs_acquire();
                d_copy_tiles(DCCB_K_EXACT, t, 0u, DELTA_KEY);
                d_pack_tiles(DCCB_KEYS, t, DELTA_KEY);
            }
            bh_cb_push_back(DCCB_KEYS, DC_BLOCKS * DELTA_KEY);
        }
        for (uint32_t f = 0; f < DC_TOGETHER; ++f, made += some) {
            if (DELTA_UPDATES == 1) dc_mix_cb(DELTA_VALUE, 0u, DCCB_V, rows);
            const uint32_t gates = DC_BLOCKS > 1 ? DCCB_GATES : DCCB_PACKET;
            bh_cb_wait_front(DCCB_IN, DELTA_VALUE);
            bh_cb_reserve_back(gates, DC_BLOCKS > 1 ? DELTA_VALUE : DC_PACKET);
            bh_tile_regs_acquire();
            d_copy_tiles(DCCB_IN, 0u, 0u, DELTA_VALUE);
            dc_activate(NN_SILU != 0, DELTA_VALUE);
            if (NN_NORM_FIRST) {
                bh_cb_wait_front(DCCB_NORM, 1u);
                d_copy_tiles(DCCB_NORM, 0u, DELTA_VALUE, 1u);
                dc_scale();
            }
            d_pack_tiles(gates, DC_BLOCKS > 1 ? 0u : DC_AT_GATE, DELTA_VALUE);
            bh_cb_pop_front(DCCB_IN, DELTA_VALUE);
            if (NN_NORM_FIRST) bh_cb_pop_front(DCCB_NORM, 1u);
            if (DC_BLOCKS > 1) {
                bh_cb_push_back(DCCB_GATES, DELTA_VALUE);
                bh_cb_wait_front(DCCB_GATES, DELTA_VALUE);
            }
            bh_cb_wait_front(DCCB_V, DC_BLOCKS * DELTA_VALUE);
            for (uint32_t b = 0; b < some; ++b) {
                if (DC_BLOCKS > 1) {
                    bh_cb_reserve_back(DCCB_PACKET, DC_PACKET);
                    bh_tile_regs_acquire();
                    d_copy_tiles(DCCB_GATES, 0u, 0u, DELTA_VALUE);
                    d_pack_tiles(DCCB_PACKET, DC_AT_GATE, DELTA_VALUE);
                }
                dc_make_block(b, ((made + b) % DC_PACKETS) * DC_PACKET);
                bh_cb_push_back(DCCB_PACKET, DC_PACKET);
            }
            bh_cb_pop_front(DCCB_V, DC_BLOCKS * DELTA_VALUE);
            if (DC_BLOCKS > 1) bh_cb_pop_front(DCCB_GATES, DELTA_VALUE);
        }
        bh_cb_pop_front(DCCB_Q, DELTA_KEY);
        bh_cb_pop_front(DCCB_K, DC_BLOCKS * DELTA_KEY);
    }
}

// ---- nn_delta_chunk_make_decays_main (NoC 1) ----
static void dcmd_fetch(uint32_t i, uint32_t n, uint32_t weights) {
    const uint32_t width = DC_HEADS / DC_TOGETHER, row = i / width, some = dc_blocks_row(row, n);
    const uint32_t a_tiles = (NN_HEADS_OF_ALL + 31u) / 32u, b_tiles = (NN_HEADS_OF_ALL * DELTA_UPDATES + 31u) / 32u;
    const uint32_t number_at = bh_cb_write_ptr(DCCB_AB), ab = number_at + 64u * DC_TOGETHER;
    bh_cb_reserve_back(DCCB_FILTER, DC_MIXES);
    bh_cb_reserve_back(DCCB_RATE, DC_TOGETHER * some);
    for (uint32_t g = 0; g < DC_MIXES; ++g) {
        const uint32_t f = g < DC_GROUPS ? 0u : g - DC_GROUPS + 1u;
        const uint32_t page = (i % width) * DC_TOGETHER + f;
        bh_noc_async_read(d_dram_page(weights, NN_CONSTANTS, page, DC_TAPS_AT + 1024u * (f ? DC_GROUPS - 1u : g)),
                          bh_cb_write_ptr(DCCB_FILTER) + 2048u * g, 1024u);
    }
    if (NN_NORM_FIRST) {
        bh_cb_reserve_back(DCCB_NORM, DC_TOGETHER);
        for (uint32_t f = 0; f < DC_TOGETHER; ++f)
            bh_noc_async_read(d_dram_page(weights, NN_CONSTANTS, (i % width) * DC_TOGETHER + f, DC_SCALE_AT),
                              bh_cb_write_ptr(DCCB_NORM) + 4096u * f, 2048u);
    }
    const uint32_t rates = bh_cb_write_ptr(DCCB_RATE);
    for (uint32_t f = 0; f < DC_TOGETHER; ++f) {
        const uint32_t page = (i % width) * DC_TOGETHER + f;
        for (uint32_t b = 0; b < some; ++b)
            bh_noc_async_read(d_dram_page(weights, NN_CONSTANTS, page, DC_FACTORS_AT),
                              rates + 4096u * (f * some + b) + 256u, 256u);
        bh_noc_async_read(d_dram_page(weights, NN_CONSTANTS, page, 0u), number_at + 64u * f, 64u);
    }
    for (uint32_t t = 0; t < a_tiles + b_tiles; ++t)
        bh_noc_async_read(dc_projection(row, t < a_tiles ? NN_AT_A + t : NN_AT_B + t - a_tiles, 0u), ab + 2048u * t, 2048u);
    bh_noc_read_barrier();
    bh_cb_push_back(DCCB_FILTER, DC_MIXES);
    if (NN_NORM_FIRST) bh_cb_push_back(DCCB_NORM, DC_TOGETHER);
    for (uint32_t f = 0; f < DC_TOGETHER; ++f) {
        const uint32_t number = bh_l1(number_at + 64u * f)[0];
        for (uint32_t b = 0; b < some; ++b) {
            const uint32_t before = (i / width) * 32u + b * DC_TOKENS;
            const uint32_t sm = (n - before < DC_TOKENS ? n - before : DC_TOKENS) * DELTA_UPDATES;
            for (uint32_t j = 0; j < sm; ++j) {
                BH_L1_PTR x = ds_rate_ptr(rates + 4096u * (f * some + b), j);
                const uint32_t col = number * DELTA_UPDATES + j % DELTA_UPDATES, r = b * DC_TOKENS + j / DELTA_UPDATES;
                const uint32_t a_addr = ab + 2048u * (number / 32u) + d_within(r, (number / 16u) % 2u, 32u);
                const uint32_t b_addr = ab + 2048u * (a_tiles + col / 32u) + d_within(r, (col / 16u) % 2u, 32u);
                x[0] = (j % DELTA_UPDATES) ? bh_f32_to_u32(-1e4f) : ((uint32_t)((volatile uint16_t *)(uintptr_t)a_addr)[number % 16u]) << 16;
                x[1] = ((uint32_t)((volatile uint16_t *)(uintptr_t)b_addr)[col % 16u]) << 16;
                bh_settle((uint32_t)(uintptr_t)(x + 1u));
            }
        }
    }
    bh_cb_push_back(DCCB_RATE, DC_TOGETHER * some);
}

void nn_delta_chunk_make_decays_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t me = bh_get_arg_u32(0u), weights = bh_get_common_arg_u32(5u), ready = bh_get_common_arg_u32(6u);
    BH_L1_PTR table = bh_l1(bh_get_common_arg_u32(2u));
    bh_invalidate_l1();
    const uint32_t n = table[0], all = dc_pieces(n);
    bh_cb_reserve_back(DCCB_COUNT, 1u);
    *bh_l1(bh_cb_write_ptr(DCCB_COUNT)) = n;
    bh_settle(bh_cb_write_ptr(DCCB_COUNT));
    bh_cb_push_back(DCCB_COUNT, 1u);
    bh_cb_reserve_back(DCCB_ONE, 1u);
    BH_L1_PTR one = bh_l1(bh_cb_write_ptr(DCCB_ONE));
    for (uint32_t i = 0; i < 1024u; ++i) one[i] = 0u;
    const uint32_t one_bits = bh_f32_to_u32(1.0f);
    for (uint32_t i = 0; i < 256u; i += 17u) one[i] = one[768u + i] = one_bits;
    bh_settle((uint32_t)(uintptr_t)(one + 255u));
    bh_cb_push_back(DCCB_ONE, 1u);

    const uint32_t width = DC_HEADS / DC_TOGETHER, first = bh_cb_read_ptr(DCCB_PACKET);
    uint32_t shown = 0u, freed = 0u;
    if (me < all) dcmd_fetch(me, n, weights);
    for (uint32_t i = me; i < all; i += DC_MAKERS) {
        const uint32_t row = i / width, some = dc_blocks_row(row, n), all_blocks = DC_TOGETHER * some;
        uint32_t c[DC_TOGETHER * DC_BLOCKS][32], b[DC_TOGETHER * DC_BLOCKS][32];
        bh_cb_wait_front(DCCB_FACTOR, all_blocks);
        bh_invalidate_l1();
        for (uint32_t k = 0; k < all_blocks; ++k) {
            const uint32_t before = row * 32u + (k % some) * DC_TOKENS;
            const uint32_t sm = (n - before < DC_TOKENS ? n - before : DC_TOKENS) * DELTA_UPDATES;
            for (uint32_t j = 0; j < sm; ++j) {
                BH_L1_PTR x = ds_rate_ptr(bh_cb_read_ptr(DCCB_FACTOR) + 4096u * k, j);
                c[k][j] = d_fixed(x[0]) + (j ? c[k][j - 1u] : 0u);
                b[k][j] = x[1];
            }
        }
        bh_cb_pop_front(DCCB_FACTOR, all_blocks);
        for (uint32_t k = 0; k < all_blocks; ++k) {
            const uint32_t before = row * 32u + (k % some) * DC_TOKENS;
            const uint32_t sm = (n - before < DC_TOKENS ? n - before : DC_TOKENS) * DELTA_UPDATES;
            dc_write_decays(c[k], b[k], sm);
        }
        if (i + DC_MAKERS < all) dcmd_fetch(i + DC_MAKERS, n, weights);
        for (uint32_t k = 0; k < all_blocks; ++k, ++shown) {
            while (bh_cb_pages_available(DCCB_PACKET) < (shown - freed + 1u) * DC_PACKET) {
                bh_invalidate_l1();
                while (freed < shown && *bh_l1(bh_semaphore_addr(dc_sem_taken(freed % DC_PACKETS))) == DC_TAKERS * (freed / DC_PACKETS + 1u)) {
                    bh_cb_pop_front(DCCB_PACKET, DC_PACKET);
                    ++freed;
                }
            }
            if (DC_JOINED) {
                const uint32_t here = first + 4096u * DC_PACKET * (shown % DC_PACKETS);
                for (uint32_t j = 0; j < 2u; ++j) {
                    const uint32_t to = j ? DC_AT_Z : DC_AT_M, from = j ? DC_AT_Y : DC_AT_N, cnt = j ? DELTA_VALUE : DELTA_KEY;
                    for (uint32_t t = 0; t < cnt; ++t) {
                        for (uint32_t h = 0; h < 2u; ++h) {
                            bh_noc_async_read(bh_core_addr(bh_me(), here + 4096u * (from + t) + d_within(k * DC_TOKENS, h, 64u)),
                                              here + 4096u * (to + t) + d_within(DELTA_UPDATES * DC_TOKENS, h, 64u), DC_TOKENS * 64u);
                        }
                    }
                }
                bh_noc_read_barrier();
            }
            const uint32_t before = row * 32u + (k % some) * DC_TOKENS;
            const uint32_t sm = (n - before < DC_TOKENS ? n - before : DC_TOKENS) * DELTA_UPDATES;
            for (uint32_t r = 0; r < DC_TAKERS; ++r) {
                bh_raise(dc_reader((i % width) * DC_TOGETHER + k / some, r * DC_SPLIT),
                         ready + 4u * ((row * DC_BLOCKS + k % some) % DC_FLAGS), c[k][sm - 1u] + 1u);
            }
        }
        if (row != dc_last_row(n)) continue;
        while (freed < shown) {
            bh_invalidate_l1();
            if (*bh_l1(bh_semaphore_addr(dc_sem_taken(freed % DC_PACKETS))) == DC_TAKERS * (freed / DC_PACKETS + 1u)) {
                bh_cb_pop_front(DCCB_PACKET, DC_PACKET);
                ++freed;
            }
        }
        bh_cb_reserve_back(DCCB_SUMS, 1u);
        for (uint32_t f = 0; f < DC_TOGETHER; ++f) {
            BH_L1_PTR to = bh_l1(bh_cb_write_ptr(DCCB_SUMS)) + 32u * DELTA_UPDATES * f;
            for (uint32_t bl = 0, before = 0u; bl < some; ++bl) {
                const uint32_t b_tok = row * 32u + bl * DC_TOKENS;
                const uint32_t sm = (n - b_tok < DC_TOKENS ? n - b_tok : DC_TOKENS) * DELTA_UPDATES;
                for (uint32_t j = 0; j < sm; ++j) *to++ = before + c[f * some + bl][j];
                before += c[f * some + bl][sm - 1u];
            }
            bh_settle((uint32_t)(uintptr_t)(to - 1u));
        }
        bh_cb_push_back(DCCB_SUMS, 1u);
    }
    while (freed < shown) {
        bh_invalidate_l1();
        if (*bh_l1(bh_semaphore_addr(dc_sem_taken(freed % DC_PACKETS))) == DC_TAKERS * (freed / DC_PACKETS + 1u)) {
            bh_cb_pop_front(DCCB_PACKET, DC_PACKET);
            ++freed;
        }
    }
    bh_noc_atomic_barrier();
}

// ---- nn_delta_chunk_make_rows_main (NoC 0) ----
BH_INLINE uint32_t dcmr_before(uint32_t past, uint32_t f, uint32_t t, uint32_t r, uint32_t half) {
    const uint32_t i = t < DELTA_KEY ? t : (t - DELTA_KEY) % (DELTA_KEY + DELTA_VALUE);
    const uint32_t g = t < DELTA_KEY ? 0u : 1u + ((t - DELTA_KEY) / (DELTA_KEY + DELTA_VALUE)) * 2u + i / DELTA_KEY + f;
    const uint32_t c = g ? i % DELTA_KEY : t;
    return past + 2048u * g + d_within(4u * c + r, half, 32u);
}

void nn_delta_chunk_make_rows_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t me = bh_get_arg_u32(0u), conv = bh_get_common_arg_u32(3u);
    BH_L1_PTR table = bh_l1(bh_get_common_arg_u32(2u));
    bh_invalidate_l1();
    const uint32_t n = table[0], slot = table[2], start = table[3], scratch = bh_cb_write_ptr(DCCB_SOME);
    for (uint32_t i = me; i < dc_pieces(n); i += DC_MAKERS) {
        const uint32_t row = i / (DC_HEADS / DC_TOGETHER), head = (i % (DC_HEADS / DC_TOGETHER)) * DC_TOGETHER;
        bh_cb_reserve_back(DCCB_IN, DC_INPUTS);
        bh_cb_reserve_back(DCCB_PAST, DC_MIXES);
        const uint32_t to = bh_cb_write_ptr(DCCB_IN), past = bh_cb_write_ptr(DCCB_PAST);
        const bool in_ring = !row && start;
        if (in_ring) {
            bh_noc_read_set_trid(1u);
            for (uint32_t f = 0; f < DC_TOGETHER; ++f)
                for (uint32_t r = 0; r < 3u; ++r)
                    bh_noc_async_read(d_dram_page(conv, DELTA_RING * DELTA_RAW_BYTES, slot * DC_HEADS + head + f,
                                                  ((start + r - 3u) % DELTA_RING) * DELTA_RAW_BYTES),
                                      scratch + (3u * f + r) * DELTA_RAW_BYTES, DELTA_RAW_BYTES);
            bh_noc_read_set_trid(0u);
        }
        for (uint32_t f = 0; f < DC_TOGETHER; ++f) {
            const uint32_t first = f ? 2u * DELTA_KEY : 0u;
            const uint32_t at = to + 2048u * (f ? DC_INPUTS - (DC_TOGETHER - f) * 2u * DELTA_VALUE : 0u);
            for (uint32_t t = first; t < DC_MIXED; ++t) {
                const uint32_t tile = dc_source(head + f, t);
                bh_noc_async_read(dc_projection(row, tile, 0u), at + 2048u * (t - first), 2048u);
                if (row)
                    for (uint32_t half = 0; half < 2u; ++half)
                        bh_noc_async_read(dc_projection(row - 1u, tile, d_within(28u, half, 32u)),
                                          dcmr_before(past, f, t, 0u, half), 128u);
            }
            for (uint32_t v = 0; v < DELTA_VALUE; ++v)
                bh_noc_async_read(dc_projection(row, NN_AT_Z + (head + f) * DELTA_VALUE + v, 0u),
                                  at + 2048u * (DC_MIXED - first + v), 2048u);
        }
        if (!row) {
            if (in_ring) bh_noc_read_barrier_trid(1u);
            bh_invalidate_l1();
            uint32_t there = 0u;
            for (uint32_t f = 0; f < DC_TOGETHER; ++f) {
                for (uint32_t t = f ? 2u * DELTA_KEY : 0u; t < DC_MIXED; ++t) {
                    for (uint32_t r = 0; r < 3u; ++r) {
                        for (uint32_t half = 0; half < 2u; ++half) {
                            there = dcmr_before(past, f, t, 1u + r, half);
                            if (start) d_copy_half(scratch + (3u * f + r) * DELTA_RAW_BYTES + 64u * dc_of_ring(t) + 32u * half, there);
                            else for (uint32_t w = 0; w < 8u; ++w) bh_l1(there)[w] = 0u;
                        }
                    }
                }
            }
            bh_settle(there + 28u);
        }
        bh_noc_read_barrier();
        bh_cb_push_back(DCCB_IN, DC_INPUTS);
        bh_cb_push_back(DCCB_PAST, DC_MIXES);
    }
    for (uint32_t i = me; i < dc_pieces(n); i += DC_MAKERS) {
        if (i / (DC_HEADS / DC_TOGETHER) != dc_last_row(n)) continue;
        bh_cb_wait_front(DCCB_KEYS, DC_BLOCKS * DELTA_KEY);
        bh_cb_wait_front(DCCB_SUMS, 1u);
        for (uint32_t f = 0; f < DC_TOGETHER; ++f) {
            const uint64_t page = d_dram_page(bh_get_common_arg_u32(4u), DELTA_PAGE_BYTES,
                                              slot * DC_HEADS + (i % (DC_HEADS / DC_TOGETHER)) * DC_TOGETHER + f, 0u);
            bh_noc_async_write(bh_cb_read_ptr(DCCB_SUMS) + 128u * DELTA_UPDATES * f, page + 64u, 128u * DELTA_UPDATES);
            for (uint32_t b = 0; b < dc_blocks_row(dc_last_row(n), n); ++b)
                dc_kept_rows(page, n, bh_cb_read_ptr(DCCB_KEYS) + 4096u * DELTA_KEY * b, b, 0u, DELTA_KEY);
        }
        bh_noc_writes_flushed();
        bh_cb_pop_front(DCCB_KEYS, DC_BLOCKS * DELTA_KEY);
        bh_cb_pop_front(DCCB_SUMS, 1u);
    }
    bh_noc_write_barrier();
}

// ---- nn_delta_chunk_gate_main (NoC 1) ----
void nn_delta_chunk_gate_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t head = bh_get_arg_u32(0u), weights = bh_get_common_arg_u32(5u), ready = bh_get_common_arg_u32(6u);
    BH_L1_PTR table = bh_l1(bh_get_common_arg_u32(2u));
    bh_invalidate_l1();
    const uint32_t n = table[0], all = dc_blocks_of(n);
    bh_cb_reserve_back(DCCB_COUNT, 1u);
    *bh_l1(bh_cb_write_ptr(DCCB_COUNT)) = n;
    bh_settle(bh_cb_write_ptr(DCCB_COUNT));
    bh_cb_push_back(DCCB_COUNT, 1u);
    if (!NN_NORM_FIRST) {
        bh_cb_reserve_back(DCCB_NORM, 1u);
        bh_noc_async_read(d_dram_page(weights, NN_CONSTANTS, head, DC_SCALE_AT), bh_cb_write_ptr(DCCB_NORM), 2048u);
        bh_noc_read_barrier();
        bh_cb_push_back(DCCB_NORM, 1u);
    }
    dc_packets_t packets;
    dc_packets_init(&packets, head, 0u, ready);
    for (uint32_t there = 0u; there < all || packets.done < all;) {
        bh_invalidate_l1();
        if (packets.done < all && *dc_pkt_flag(&packets, packets.done) && bh_cb_pages_free(DCCB_GATES) >= DELTA_VALUE) {
            bh_noc_async_read(dc_pkt_at(&packets, packets.done, DC_AT_GATE), bh_cb_write_ptr(DCCB_GATES), 4096u * DELTA_VALUE);
            bh_noc_read_barrier();
            dc_pkt_take(&packets);
            bh_cb_push_back(DCCB_GATES, DELTA_VALUE);
        }
        bool sent = there < all;
        for (uint32_t k = 0; k < DC_SPLIT; ++k) sent = sent && *bh_l1(bh_semaphore_addr(dc_sem_there(k))) > there;
        if (sent) {
            bh_cb_reserve_back(DCCB_OUTPUTS, DELTA_VALUE);
            bh_cb_push_back(DCCB_OUTPUTS, DELTA_VALUE);
            ++there;
        }
    }
    bh_noc_atomic_barrier();
}

// ---- nn_delta_chunk_keep_main ----
static void dc_keep_solve(uint32_t z, uint32_t a_bits, uint32_t up_bits, int32_t half_of, uint32_t block) {
    if (!bh_is_math()) return;
    bh_sfpu_use(BH_SFPU_EXP);
    d_sfpu_begin(0u);
    bh_sfp_set(7u, BH_EXP_ROUNDER);
    bh_sfp_set(0u, a_bits);
    bh_sfp_mad(BH_L_ZERO, 0u, 0u, 0u, BH_MAD_NEG_C);
    d_sfp_exp_l0_to_l2();
    d_sfp_store(2u, d_dst_row(7u, 0u));           // spill s
    bh_sfp_set(0u, up_bits);
    d_sfp_exp_l0_to_l2();
    d_sfp_store(2u, d_dst_row(7u, 1u));           // spill e
    bh_sfp_set(6u, (uint32_t)half_of);
    for (uint32_t t = 0; t < DC_WIDE; ++t) {
        d_sfp_load(4u, d_dst_row(7u, 0u));        // s
        d_sfp_load(5u, d_dst_row(7u, 1u));        // e
        for (uint32_t i = 0; i < 32u; ++i) {
            const uint32_t j = DC_JOINED ? d_at(i / 4u, i % 4u, 0u) : i;  // note: d_at(g, k) = d_vec(i/4, i%4)
            const uint32_t jj = DC_JOINED ? d_vec(i / 4u, i % 4u) : i;
            (void)j;
            d_sfp_load(0u, d_dst_row(t, jj));
            d_sfp_load(1u, d_dst_row(z + t, jj));
            bh_sfp_mad(0u, 4u, 1u, 0u, 0u);
            if (DC_JOINED && i >= DC_TOKENS * DELTA_UPDATES) {
                const uint32_t out_g = (block * DC_TOKENS + i - DC_TOKENS * DELTA_UPDATES) / 4u;
                d_sfp_store(0u, d_dst_row(DC_WIDE + t, d_vec(out_g, i % 4u)));
                d_sfp_store(BH_L_ZERO, d_dst_row(t, jj));
            } else {
                bh_sfp_mad(0u, 5u, BH_L_ZERO, 0u, 0u);
                bh_sfp(BH_OPC_SFPIADD, 0u, 6u, 0u, 4u);
                d_sfp_store(0u, d_dst_row(t, jj));
            }
        }
    }
    d_sfpu_end();
}

static void dc_keep_sum(uint32_t o, uint32_t y, uint32_t a_bits, uint32_t block) {
    if (!bh_is_math()) return;
    bh_sfpu_use(BH_SFPU_EXP);
    d_sfpu_begin(0u);
    bh_sfp_set(7u, BH_EXP_ROUNDER);
    bh_sfp_set(0u, a_bits);
    bh_sfp_mad(BH_L_ZERO, 0u, 0u, 0u, BH_MAD_NEG_C);
    d_sfp_exp_l0_to_l2();
    bh_sfp_mov(2u, 4u);
    for (uint32_t g = block * (DC_TOKENS / 4u); g < (block + 1u) * (DC_TOKENS / 4u); ++g) {
        for (uint32_t t = 0; t < DC_WIDE; ++t) {
            for (uint32_t k = 0; k < 4u; ++k) {
                const uint32_t ro = d_dst_row(o + t, d_vec(g, k)), ry = d_dst_row(y + t, d_vec(g, k));
                d_sfp_load(0u, ro);
                d_sfp_load(1u, ry);
                bh_sfp_mad(0u, 4u, 1u, 0u, 0u);
                d_sfp_store(0u, ro);
            }
        }
    }
    d_sfpu_end();
}

static void dc_keep_clear(void) {
    if (!bh_is_math()) return;
    d_sfpu_begin(0u);
    for (uint32_t t = 0; t < 8u; ++t)
        for (uint32_t i = 0; i < 32u; ++i) d_sfp_store(BH_L_ZERO, d_dst_row(t, i));
    d_sfpu_end();
}

static void dc_keep_fade(uint32_t a_bits, uint32_t tiles) {
    if (!bh_is_math()) return;
    bh_sfpu_use(BH_SFPU_EXP);
    d_sfpu_begin(0u);
    bh_sfp_set(7u, BH_EXP_ROUNDER);
    bh_sfp_set(0u, a_bits);
    bh_sfp_mad(BH_L_ZERO, 0u, 0u, 0u, BH_MAD_NEG_C);
    d_sfp_exp_l0_to_l2();
    bh_sfp_mov(2u, 4u);
    for (uint32_t t = 0; t < tiles; ++t) {
        for (uint32_t i = 0; i < 32u; ++i) {
            const uint32_t r = d_dst_row(t, i);
            d_sfp_load(0u, r);
            bh_sfp_mad(0u, 4u, BH_L_ZERO, 0u, 0u);
            d_sfp_store(0u, r);
        }
    }
    d_sfpu_end();
}

enum { DC_KEEP_SOME = DELTA_KEY < 8 / DC_WIDE ? DELTA_KEY : 8 / DC_WIDE };

static void dc_take_up(uint32_t a_bits) {
    for (uint32_t t = 0; t < DELTA_KEY; t += DC_KEEP_SOME) {
        bh_tile_regs_acquire();
        d_copy_tiles(DCCB_S_EXACT, t * DC_WIDE, 0u, DC_KEEP_SOME * DC_WIDE);
        dc_keep_fade(a_bits, DC_KEEP_SOME * DC_WIDE);
        d_pack_tiles(DCCB_S, t * DC_WIDE, DC_KEEP_SOME * DC_WIDE);
    }
}

static void dc_add_state(uint32_t w, uint32_t e, uint32_t first, bool fresh) {
    if (bh_is_pack()) {
        if (DC_SPLIT == 1) bh_reconfig_pack(DCCB_S);
        bh_pack_l1_acc(!fresh);
    }
    for (uint32_t t = 0; t < DELTA_KEY; t += DC_KEEP_SOME) {
        bh_tile_regs_acquire();
        bh_reconfig_srca(e);
        bh_reconfig_srcb(w);
        bh_matmul_init(w, e, 0u, DC_WIDE, DC_KEEP_SOME, 1u);
        bh_matmul_block(w, e, (w == DCCB_PACKET ? DC_AT_W : 0u) + t, first, 0u, DC_WIDE, DC_KEEP_SOME, 1u);
        bh_tile_regs_commit();
        bh_tile_regs_wait();
        if (bh_is_pack())
            for (uint32_t i = 0; i < DC_KEEP_SOME * DC_WIDE; ++i) bh_pack_tile_at(i, DCCB_S, t * DC_WIDE + i);
        bh_tile_regs_release();
    }
    if (bh_is_pack()) bh_pack_l1_acc(false);
}

static void dc_settle(void) {
    d_sign(DCCB_TURN);
    d_take(DCCB_TURN);
}

static void dc_do_block(uint32_t part, uint32_t a_bits, uint32_t after_bits, uint32_t what, uint32_t b, uint32_t place) {
    bh_cb_wait_front(DCCB_PACKET, DC_PACKET);
    if (what != DC_THE_END) bh_cb_reserve_back(DCCB_E, DC_WIDE);
    if (what >= DC_BESIDE) bh_cb_reserve_back(DCCB_ERRORS, DC_WIDE);
    const uint32_t up_bits = what == DC_STAYS ? after_bits : 0u;
    const int32_t half = what >= DC_BESIDE ? 0 : (1 << 13);
    bh_tile_regs_acquire();
    if (DC_SPLIT == 1) {
        d_product(DCCB_PACKET, DC_AT_M, DCCB_S, 0u, DELTA_VALUE, DELTA_KEY);
        d_copy_tiles(DCCB_PACKET_EXACT, place + DC_AT_Z, DELTA_VALUE, DELTA_VALUE);
        dc_keep_solve(DELTA_VALUE, a_bits, up_bits, half, b);
        bh_tile_regs_commit();
        bh_tile_regs_wait();
        if (bh_is_pack()) {
            bh_reconfig_pack(DCCB_E);
            if (what != DC_THE_END)
                for (uint32_t t = 0; t < DC_WIDE; ++t) bh_pack_tile_at(t, DCCB_E, t);
            if (what >= DC_BESIDE)
                for (uint32_t t = 0; t < DC_WIDE; ++t) bh_pack_tile_at(t, DCCB_ERRORS, t);
        }
        bh_tile_regs_release();
        if (what != DC_THE_END) bh_cb_push_back(DCCB_E, DC_WIDE);
        if (what >= DC_BESIDE) bh_cb_push_back(DCCB_ERRORS, DC_WIDE);

        bh_tile_regs_acquire();
        d_product(DCCB_PACKET, DC_AT_N, DCCB_S, 0u, DELTA_VALUE, DELTA_KEY);
        d_copy_tiles(DCCB_PACKET_EXACT, place + DC_AT_Y, DELTA_VALUE, DELTA_VALUE);
        dc_keep_sum(0u, DELTA_VALUE, a_bits, b);
        dc_finish_block(DCCB_PACKET_EXACT, place + DC_AT_GATE, b);
    } else {
        bh_cb_reserve_back(DCCB_SENT, DC_WIDE);
        bh_reconfig_srca(DCCB_S);
        bh_reconfig_srcb(DCCB_PACKET);
        const uint32_t high = DC_JOINED ? 1u : 2u;
        bh_matmul_init(DCCB_PACKET, DCCB_S, 0u, DC_WIDE, high, DELTA_KEY);
        for (uint32_t i = 0; i < DELTA_KEY; ++i)
            bh_matmul_block(DCCB_PACKET, DCCB_S, DC_AT_M + i, i * DC_WIDE, 0u, DC_WIDE, high, DELTA_KEY);
        d_copy_tiles(DCCB_PACKET_EXACT, place + DC_AT_Z + part * DC_WIDE, 2u * DC_WIDE, DC_WIDE);
        if (!DC_JOINED)
            for (uint32_t t = 0; t < DC_WIDE; ++t) bh_copy_tile(DCCB_PACKET_EXACT, place + DC_AT_Y + part * DC_WIDE + t, 3u * DC_WIDE + t);
        dc_keep_solve(2u * DC_WIDE, a_bits, up_bits, half, b);
        if (!DC_JOINED) dc_keep_sum(DC_WIDE, 3u * DC_WIDE, a_bits, b);
        bh_tile_regs_commit();
        bh_tile_regs_wait();
        if (bh_is_pack()) {
            bh_reconfig_pack(DCCB_E);
            if (what != DC_THE_END)
                for (uint32_t t = 0; t < DC_WIDE; ++t) bh_pack_tile_at(t, DCCB_E, t);
            if (what >= DC_BESIDE)
                for (uint32_t t = 0; t < DC_WIDE; ++t) bh_pack_tile_at(t, DCCB_ERRORS, t);
            bh_reconfig_pack(DCCB_SENT);
            for (uint32_t t = 0; t < DC_WIDE; ++t) bh_pack_tile_at(DC_WIDE + t, DCCB_SENT, t);
        }
        bh_tile_regs_release();
        if (what != DC_THE_END) bh_cb_push_back(DCCB_E, DC_WIDE);
        if (what >= DC_BESIDE) bh_cb_push_back(DCCB_ERRORS, DC_WIDE);
        bh_cb_push_back(DCCB_SENT, DC_WIDE);
    }

    if (what == DC_THE_END) {
        bh_cb_pop_front(DCCB_PACKET, DC_PACKET);
        return;
    }
    if (what == DC_BESIDE && b == 0u) d_take(DCCB_STORED);
    if (what == DC_TAKEN_UP || what == DC_BESIDE) dc_take_up(after_bits);
    bh_cb_wait_front(DCCB_E, DC_WIDE);
    dc_add_state(DCCB_PACKET, DCCB_E, 0u, what == DC_FORGOTTEN);
    dc_settle();
    bh_cb_pop_front(DCCB_E, DC_WIDE);
    bh_cb_pop_front(DCCB_PACKET, DC_PACKET);
}

void nn_delta_chunk_keep_main(uint32_t risc) {
    bh_compute_init(risc);
    bh_compute_hw_startup(DCCB_PACKET, DCCB_S, DCCB_E);
    const uint32_t part = bh_get_arg_u32(1u);
    bh_cb_wait_front(DCCB_S, DELTA_KEY * DC_WIDE);
    if (DC_SPLIT == 1 && !NN_NORM_FIRST) bh_cb_wait_front(DCCB_NORM, 1u);
    for (uint32_t done = 0u;;) {
        uint32_t msg[5];
        d_recv_msg(DCCB_TASK, msg, 5u);
        const uint32_t what = msg[0], x_bits = msg[1], y_bits = msg[2], then = msg[3], b = msg[4];
        if (what == DC_TASK_BLOCK) {
            dc_do_block(part, x_bits, y_bits, then, b, (done++ % DC_PACKETS) * DC_PACKET);
        } else if (what == DC_TASK_FOLD) {
            bh_cb_wait_front(DCCB_LEFT, DELTA_KEY + DC_WIDE);
            bh_cb_wait_front(DCCB_DECAYS, 1u);
            bh_cb_reserve_back(DCCB_W, DELTA_KEY);
            dc_turn(DCCB_LEFT, 0u, DCCB_W, 0u);
            bh_cb_push_back(DCCB_W, DELTA_KEY);
            dc_take_up(x_bits);
            bh_cb_wait_front(DCCB_W, DELTA_KEY);
            dc_add_state(DCCB_W, DCCB_LEFT, DELTA_KEY, false);
            dc_settle();
            bh_cb_pop_front(DCCB_W, DELTA_KEY);
            bh_cb_pop_front(DCCB_LEFT, DELTA_KEY + DC_WIDE);
            bh_cb_pop_front(DCCB_DECAYS, 1u);
        } else if (what == DC_TASK_CLEAR) {
            for (uint32_t t = 0; t < DELTA_KEY; t += DC_KEEP_SOME) {
                bh_tile_regs_acquire();
                dc_keep_clear();
                d_pack_tiles(DCCB_S, t * DC_WIDE, DC_KEEP_SOME * DC_WIDE);
            }
            dc_settle();
        } else if (what == DC_TASK_STATE) {
            if (x_bits != 0u) dc_take_up(x_bits);
            d_sign(DCCB_FINAL);
        } else {
            break;
        }
    }
}

// ---- nn_delta_chunk_keep_rows_main (NoC 1) ----
static void dckr_tell(uint32_t what, uint32_t x, uint32_t y, uint32_t z, uint32_t block) {
    bh_cb_reserve_back(DCCB_TASK, 1u);
    BH_L1_PTR words = bh_l1(bh_cb_write_ptr(DCCB_TASK));
    words[0] = what;
    words[1] = x;
    words[2] = y;
    words[3] = z;
    words[4] = block;
    bh_settle((uint32_t)(uintptr_t)(words + 4u));
    bh_cb_push_back(DCCB_TASK, 1u);
}

void nn_delta_chunk_keep_rows_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t head = bh_get_arg_u32(0u), part = bh_get_arg_u32(1u), first = part * DC_WIDE;
    const uint32_t matrix = bh_get_common_arg_u32(4u), weights = bh_get_common_arg_u32(5u), ready = bh_get_common_arg_u32(6u);
    BH_L1_PTR table = bh_l1(bh_get_common_arg_u32(2u));
    bh_invalidate_l1();
    const uint32_t n = table[0], page = table[2] * DC_HEADS + head, start = table[3];
    const uint32_t scratch = bh_cb_write_ptr(DCCB_SOME);
    BH_L1_PTR left = bh_l1(scratch);
    if (DC_SPLIT == 1 && !NN_NORM_FIRST) {
        bh_cb_reserve_back(DCCB_NORM, 1u);
        bh_noc_async_read(d_dram_page(weights, NN_CONSTANTS, head, DC_SCALE_AT), bh_cb_write_ptr(DCCB_NORM), 2048u);
    }
    bh_cb_reserve_back(DCCB_S, DELTA_KEY * DC_WIDE);
    if (start) {
        bh_noc_async_read(d_dram_page(matrix, DELTA_PAGE_BYTES, page, 0u), scratch, DELTA_HEAD_BYTES);
        for (uint32_t k = 0; k < DELTA_KEY; ++k)
            bh_noc_async_read(d_dram_page(matrix, DELTA_PAGE_BYTES, page, DELTA_STATE_AT + 4096u * (k * DELTA_VALUE + first)),
                              bh_cb_write_ptr(DCCB_S) + 4096u * DC_WIDE * k, 4096u * DC_WIDE);
    }
    bh_noc_read_barrier();
    bh_invalidate_l1();
    bh_cb_push_back(DCCB_S, DELTA_KEY * DC_WIDE);
    if (DC_SPLIT == 1 && !NN_NORM_FIRST) bh_cb_push_back(DCCB_NORM, 1u);
    if (!start || !left[0]) dckr_tell(DC_TASK_CLEAR, 0u, 0u, 0u, 0u);
    const uint32_t old = start ? (start - left[0]) * DELTA_UPDATES : 0u;
    for (uint32_t i = 0u, before = 0u; i < old; i += 32u) {
        const uint32_t some = old - i < 32u ? old - i : 32u;
        uint32_t c[32], b[32] = {0};
        bh_cb_reserve_back(DCCB_LEFT, DELTA_KEY + DC_WIDE);
        for (uint32_t face = 0; face < 4u * (DELTA_KEY + DC_WIDE); ++face) {
            const uint32_t top = (face % 4u) / 2u * 16u;
            const uint32_t there = some <= top ? 0u : (some - top < 16u ? some - top : 16u);
            const uint32_t to = bh_cb_write_ptr(DCCB_LEFT) + 1024u * face;
            if (there)
                bh_noc_async_read(d_dram_page(matrix, DELTA_PAGE_BYTES, page,
                                              d_kept_at(i) + 1024u * (face < 4u * DELTA_KEY ? face : face + 4u * first)),
                                  to, 64u * there);
            d_clear_l1(to + 64u * there, 1024u - 64u * there);
        }
        for (uint32_t j = 0; j < some; ++j) c[j] = left[16u + i + j] - before;
        before = left[16u + i + some - 1u];
        bh_noc_read_barrier();
        bh_cb_push_back(DCCB_LEFT, DELTA_KEY + DC_WIDE);
        dc_write_decays(c, b, some);
        dckr_tell(DC_TASK_FOLD, d_floating(c[some - 1u]), 0u, 0u, 0u);
    }

    dc_packets_t packets;
    dc_packets_init(&packets, head, part, ready);
    const uint32_t all = dc_blocks_of(n), open = dc_last_row(n) * DC_BLOCKS;
    uint32_t a = 0u, asked = 0u;
    enum { DC_SOME = 2 };
    for (uint32_t i = 0u; i < all; ++i) {
        if (i == open) dckr_tell(DC_TASK_STATE, d_floating(a), 0u, 0u, 0u), a = 0u;
        for (;;) {
            bh_invalidate_l1();
            const uint32_t before = asked - packets.done;
            if (asked < all && before < DC_SOME && *dc_pkt_flag(&packets, asked) &&
                bh_cb_pages_free(DCCB_PACKET) >= (before + 1u) * DC_PACKET &&
                (part + 1u >= DC_SPLIT || *bh_l1(bh_semaphore_addr(dc_sem_taken(asked % DC_PACKETS))) >= asked / DC_PACKETS)) {
                bh_noc_read_set_trid(1u + asked % DC_SOME);
                const uint32_t to = packets.there + (asked % DC_PACKETS) * DC_PACKET * 4096u;
                if (DC_JOINED) {
                    bh_noc_async_read(dc_pkt_at(&packets, asked, DC_AT_M), to + 4096u * DC_AT_M, 4096u * DELTA_KEY);
                    bh_noc_async_read(dc_pkt_at(&packets, asked, DC_AT_W), to + 4096u * DC_AT_W, 4096u * (DELTA_KEY + DELTA_VALUE));
                } else if (!first) {
                    const uint32_t tiles = DC_SPLIT == 1 ? DC_PACKET : DC_AT_GATE;
                    bh_noc_async_read(dc_pkt_at(&packets, asked, 0u), to, 4096u * tiles);
                } else {
                    bh_noc_async_read(dc_pkt_at(&packets, asked, 0u), to, 4096u * DC_AT_Z);
                    bh_noc_async_read(dc_pkt_at(&packets, asked, DC_AT_Z + first), to + 4096u * (DC_AT_Z + first),
                                      4096u * (DELTA_VALUE - first));
                    bh_noc_async_read(dc_pkt_at(&packets, asked, DC_AT_Y + first), to + 4096u * (DC_AT_Y + first),
                                      4096u * (DELTA_VALUE - first));
                }
                ++asked;
            }
            if (asked > i && d_read_came(1u + i % DC_SOME)) break;
        }
        bh_cb_reserve_back(DCCB_PACKET, DC_PACKET);
        const uint32_t own = dc_pkt_take(&packets), after = a + own;
        if (part + 1u < DC_SPLIT) bh_raise(dc_reader(head, part + 1u), ready + 4u * (i % DC_FLAGS), own + 1u);
        const uint32_t what = i + 1u == all ? DC_THE_END
                            : i >= open     ? DC_BESIDE
                            : own > DC_ENOUGH ? DC_FORGOTTEN
                            : after > DC_MOST_DECAY ? DC_TAKEN_UP
                                                    : DC_STAYS;
        bh_cb_push_back(DCCB_PACKET, DC_PACKET);
        dckr_tell(DC_TASK_BLOCK, d_floating(a), d_floating(after), what, i % DC_BLOCKS);
        a = what == DC_STAYS ? after : 0u;
    }
    bh_noc_read_set_trid(0u);
    dckr_tell(DC_TASK_END, 0u, 0u, 0u, 0u);
    bh_noc_atomic_barrier();
}

// ---- nn_delta_chunk_keep_state_main (NoC 0) ----
void nn_delta_chunk_keep_state_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t head = bh_get_arg_u32(0u), part = bh_get_arg_u32(1u);
    BH_L1_PTR table = bh_l1(bh_get_common_arg_u32(2u));
    bh_invalidate_l1();
    const uint32_t n = table[0], start = table[3], to = dc_reader(head, DC_SPLIT);
    const uint32_t there = bh_cb_write_ptr(DCCB_OUTPUTS), open = dc_last_row(n) * DC_BLOCKS;
    const uint64_t page = d_dram_page(bh_get_common_arg_u32(4u), DELTA_PAGE_BYTES, table[2] * DC_HEADS + head, 0u);
    for (uint32_t i = 0u; i < dc_blocks_of(n); ++i) {
        if (i == open) dc_kept_state(page, n, start, part, bh_cb_write_ptr(DCCB_SOME));
        bh_cb_wait_front(DCCB_SENT, DC_WIDE);
        if (i >= DC_WAITING) d_until(bh_semaphore_addr(dc_sem_free()), i + 1u - DC_WAITING);
        bh_noc_async_write(bh_cb_read_ptr(DCCB_SENT),
                           bh_core_addr(to, there + 4096u * ((i % DC_WAITING) * DELTA_VALUE + part * DC_WIDE)), 4096u * DC_WIDE);
        bh_tell(to, bh_semaphore_addr(dc_sem_there(part)), 1u);
        bh_cb_pop_front(DCCB_SENT, DC_WIDE);
        if (i >= open) dc_kept_errors(page, n, i - open, part);
    }
    bh_noc_write_barrier();
    bh_noc_atomic_barrier();
}

// ---- nn_delta_chunk_send_main (NoC 0) ----
void nn_delta_chunk_send_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t head = bh_get_arg_u32(0u);
    const uint32_t out = bh_get_common_arg_u32(1u), conv = bh_get_common_arg_u32(3u);
    BH_L1_PTR table = bh_l1(bh_get_common_arg_u32(2u));
    bh_invalidate_l1();
    const uint32_t n = table[0], slot = table[2], start = table[3], last = dc_last_row(n);
    const uint32_t top = 32u * last, first = last ? top - (DELTA_TAPS - 1u) : 0u;
    const uint32_t tiles = bh_cb_write_ptr(DCCB_WIDE), older = tiles + 2048u * DC_MIXED;
    const uint32_t raw = older + 256u * DC_MIXED, scratch = raw + (32u + DELTA_TAPS - 1u) * DELTA_RAW_BYTES;
    for (uint32_t t = 0u; t < DC_MIXED; ++t) {
        const uint32_t tile = dc_source(head, t);
        bh_noc_async_read(dc_projection(last, tile, 0u), tiles + 2048u * t, 2048u);
        if (last)
            for (uint32_t half = 0; half < 2u; ++half)
                bh_noc_async_read(dc_projection(last - 1u, tile, d_within(28u, half, 32u)), older + 256u * t + 128u * half, 128u);
    }
    bh_noc_read_barrier();
    bh_invalidate_l1();
    uint32_t r = first;
    const uint64_t page = d_dram_page(bh_get_common_arg_u32(4u), DELTA_PAGE_BYTES, slot * DC_HEADS + head, 0u);
    for (uint32_t row = 0u; row <= last; ++row) {
        if (DC_SPLIT == 1 && row == last) dc_kept_state(page, n, start, 0u, bh_cb_write_ptr(DCCB_SOME));
        uint32_t from = scratch;
        for (uint32_t b = 0u; b < dc_blocks_row(row, n); ++b) {
            while (r < n && bh_cb_pages_available(DCCB_RESULT) < DELTA_VALUE) {
                const uint32_t r_addr = raw + (r - first) * DELTA_RAW_BYTES, each = r < top ? 256u : 2048u;
                for (uint32_t half = 0; half < 2u; ++half) {
                    const uint32_t f_base = r < top ? older + 128u * half + 32u * (r % 32u - 28u) : tiles + d_within(r % 32u, half, 32u);
                    for (uint32_t u = 0; u < DELTA_UPDATES; ++u)
                        for (uint32_t t = 0; t < DELTA_RECORD; ++t)
                            d_copy_half(f_base + each * (t < DELTA_KEY ? t : t + u * (DELTA_KEY + DELTA_VALUE)),
                                        r_addr + 64u * (u * DELTA_RECORD + t) + 32u * half);
                }
                bh_settle(r_addr + DELTA_RAW_BYTES - 4u);
                ++r;
            }
            bh_cb_wait_front(DCCB_RESULT, DELTA_VALUE);
            if (DC_SPLIT == 1 && row == last) dc_kept_errors(page, n, b, 0u);
            if (DC_SPLIT > 1)
                for (uint32_t k = 0; k < DC_SPLIT; ++k) bh_raise(dc_reader(head, k), bh_semaphore_addr(dc_sem_free()), 1u);
            if (DC_BLOCKS > 1) {
                for (uint32_t v = 0; v < DELTA_VALUE; ++v) {
                    for (uint32_t half = 0; half < 2u; ++half) {
                        const uint32_t at = 2048u * v + d_within(b * DC_TOKENS, half, 32u);
                        bh_noc_async_read(bh_core_addr(bh_me(), bh_cb_read_ptr(DCCB_RESULT) + at), scratch + at, 32u * DC_TOKENS);
                    }
                }
                bh_noc_read_barrier();
                bh_cb_pop_front(DCCB_RESULT, DELTA_VALUE);
            } else {
                from = bh_cb_read_ptr(DCCB_RESULT);
            }
        }
        const uint32_t size = bh_cb_page_bytes(DCCB_RESULT);
        for (uint32_t v = 0; v < DELTA_VALUE; ++v)
            bh_noc_async_write(from + size * v, d_dram_page(out, size, (row * DC_HEADS + head) * DELTA_VALUE + v, 0u), size);
        bh_noc_writes_flushed();
        if (DC_BLOCKS == 1) bh_cb_pop_front(DCCB_RESULT, DELTA_VALUE);
    }
    while (r < n) {
        const uint32_t r_addr = raw + (r - first) * DELTA_RAW_BYTES, each = r < top ? 256u : 2048u;
        for (uint32_t half = 0; half < 2u; ++half) {
            const uint32_t f_base = r < top ? older + 128u * half + 32u * (r % 32u - 28u) : tiles + d_within(r % 32u, half, 32u);
            for (uint32_t u = 0; u < DELTA_UPDATES; ++u)
                for (uint32_t t = 0; t < DELTA_RECORD; ++t)
                    d_copy_half(f_base + each * (t < DELTA_KEY ? t : t + u * (DELTA_KEY + DELTA_VALUE)),
                                r_addr + 64u * (u * DELTA_RECORD + t) + 32u * half);
        }
        bh_settle(r_addr + DELTA_RAW_BYTES - 4u);
        ++r;
    }
    for (r = first; r < n; ++r) {
        bh_noc_async_write(raw + (r - first) * DELTA_RAW_BYTES,
                           d_dram_page(conv, DELTA_RING * DELTA_RAW_BYTES, slot * DC_HEADS + head, ((start + r) % DELTA_RING) * DELTA_RAW_BYTES),
                           DELTA_RAW_BYTES);
    }
    bh_noc_write_barrier();
    bh_noc_atomic_barrier();
}

// ---- nn_delta_chunk_finish_main ----
void nn_delta_chunk_finish_main(uint32_t risc) {
    bh_compute_init(risc);
    bh_compute_hw_startup(DCCB_OUTPUTS, DCCB_GATES, DCCB_RESULT);
    if (!NN_NORM_FIRST) bh_cb_wait_front(DCCB_NORM, 1u);
    uint32_t cnt_word[1];
    d_recv_msg(DCCB_COUNT, cnt_word, 1u);
    const uint32_t n = cnt_word[0];
    for (uint32_t i = 0u; i < dc_blocks_of(n); ++i) {
        bh_cb_wait_front(DCCB_GATES, DELTA_VALUE);
        bh_cb_wait_front(DCCB_OUTPUTS, DELTA_VALUE);
        bh_tile_regs_acquire();
        d_copy_tiles(DCCB_OUTPUTS, 0u, 0u, DELTA_VALUE);
        dc_finish_block(DCCB_GATES, 0u, i % DC_BLOCKS);
        bh_cb_pop_front(DCCB_GATES, DELTA_VALUE);
        bh_cb_pop_front(DCCB_OUTPUTS, DELTA_VALUE);
    }
}
