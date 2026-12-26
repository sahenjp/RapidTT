// Embedding lookup (step and chunk) and logit selection for token sampling.
// Ports nn_embed*.hpp/.cpp and nn_draw*.hpp/.cpp to freestanding C11.
#include "bh_compute.h"
#include "bh_ring.h"

#ifndef NN_EACH
#define NN_EACH 1
#endif
#ifndef NN_MINE
#define NN_MINE 1
#endif
#ifndef NN_COLUMNS
#define NN_COLUMNS 1
#endif
#ifndef NN_HEIGHT
#define NN_HEIGHT 32
#endif
#ifndef NN_FIELD
#define NN_FIELD 4
#endif
#ifndef NN_TALL
#define NN_TALL 1
#endif
#ifndef NN_SHARES
#define NN_SHARES 1
#endif
#ifndef NN_PIECE
#define NN_PIECE 1
#endif
#ifndef NN_END
#define NN_END 0
#endif
#ifndef NN_PCIE_XY
#define NN_PCIE_XY 0
#endif
#ifndef NN_ROWS
#define NN_ROWS 32
#endif
#ifndef NN_PARTS
#define NN_PARTS 1
#endif
#ifndef NN_WIDE
#define NN_WIDE BH_WIDE
#endif
#ifndef NN_LAST
#define NN_LAST (NN_PARTS - 1)
#endif
#ifndef NN_WORDS
#define NN_WORDS (NN_PARTS * NN_EACH)
#endif
#ifndef NN_VOCABULARY
#define NN_VOCABULARY NN_WORDS
#endif
#ifndef NN_MOST
#define NN_MOST 32
#endif
#ifndef NN_CAP
#define NN_CAP 0
#endif
#ifndef NN_REACH
#define NN_REACH 12
#endif

// ---- Shared row helpers (nn_rows.hpp) ----
enum { ROW_HALF = 32, ROW_WHOLE = 64 };

BH_INLINE uint32_t row_left(uint32_t row, uint32_t height) {
    return height == 32 ? ((row / 16) * 32 + (row % 16)) * ROW_HALF : row * ROW_HALF;
}
BH_INLINE uint32_t row_face(uint32_t height) { return (height == 32 ? 16 : 8) * ROW_HALF; }

static void row_copy_words(uint32_t to, uint32_t from, uint32_t bytes) {
    BH_L1_PTR a = bh_l1(to);
    BH_L1_PTR b = bh_l1(from);
    for (uint32_t i = 0; i < bytes / 4; ++i) a[i] = b[i];
}
static void row_put(uint32_t tile, uint32_t height, uint32_t row, uint32_t from) {
    const uint32_t off = row_left(row, height);
    row_copy_words(tile + off, from, ROW_HALF);
    row_copy_words(tile + off + row_face(height), from + ROW_HALF, ROW_HALF);
}
static void row_clear(uint32_t tile, uint32_t height, uint32_t row) {
    const uint32_t off = row_left(row, height);
    BH_L1_PTR a = bh_l1(tile + off);
    BH_L1_PTR b = bh_l1(tile + off + row_face(height));
    for (uint32_t i = 0; i < ROW_HALF / 4; ++i) a[i] = b[i] = 0;
}

// ---- Embedding fetch (nn_embed.hpp) ----
enum { EMBED_ROW_BYTES = 64 * NN_MINE };

#ifdef NN_SHIFT
// Host PCIe read on VC 3 so requests do not wait behind DRAM reads on VC 1.
static void embed_pcie_read(uint64_t from, uint32_t to, uint32_t bytes) {
    const uint32_t noc = bh_noc_index();
    const uint32_t ctrl = BH_NOC_CMD_RESP_MARKED | BH_NOC_CMD_VC_STATIC | BH_NOC_CMD_VC(3);
    bh_noc_buf_wait(noc, BH_NOC_BUF_RD);
    bh_noc_set(noc, BH_NOC_BUF_RD, BH_NOC_CTRL, ctrl);
    while (bytes) {
        uint32_t now = bytes < BH_NOC_MAX_BURST ? bytes : BH_NOC_MAX_BURST;
        const uint32_t carry = 0u - (uint32_t)from;
        if (carry && carry < now) now = carry;
        bh_noc_buf_wait(noc, BH_NOC_BUF_RD);
        bh_noc_set(noc, BH_NOC_BUF_RD, BH_NOC_RET_LO, to);
        bh_noc_set(noc, BH_NOC_BUF_RD, BH_NOC_TARG_LO, (uint32_t)from);
        bh_noc_set(noc, BH_NOC_BUF_RD, BH_NOC_TARG_MID, (uint32_t)(from >> 32));
        bh_noc_set(noc, BH_NOC_BUF_RD, BH_NOC_TARG_XY, (uint32_t)NN_PCIE_XY);
        bh_noc_set(noc, BH_NOC_BUF_RD, BH_NOC_AT_LEN_BE, now);
        bh_noc_set(noc, BH_NOC_BUF_RD, BH_NOC_CMD_CTRL, 1);
        ++bh_noc_counts[noc].reads;
        from += now, to += now, bytes -= now;
    }
    bh_noc_buf_wait(noc, BH_NOC_BUF_RD);
    bh_noc_set(noc, BH_NOC_BUF_RD, BH_NOC_CTRL,
               BH_NOC_CMD_RESP_MARKED | BH_NOC_CMD_VC_STATIC | BH_NOC_CMD_VC(BH_NOC_VC_UNICAST));
}
#endif

static void embed_fetch(uint32_t table, uint32_t token, uint32_t offset, uint32_t to, uint32_t bytes) {
#ifdef NN_SHIFT
    if (bh_noc_index() == 0) {
        BH_L1_PTR x = bh_l1(table) + 2 * (token >> NN_SHIFT);
        const uint64_t from = ((uint64_t)x[1] << 32 | x[0]) + (token & ((1u << NN_SHIFT) - 1)) * EMBED_ROW_BYTES + offset;
        const uint32_t end = 0u - (uint32_t)from;
        const uint32_t first = end && end < bytes ? end : bytes;
        embed_pcie_read(from, to, first);
        if (first < bytes) embed_pcie_read(from + first, to + first, bytes - first);
        return;
    }
#endif
    const bh_dram_accessor_t a = bh_dram_init(table, EMBED_ROW_BYTES);
    bh_noc_async_read(bh_dram_noc_addr(&a, token, offset), to, bytes);
}

void nn_embed_main(uint32_t risc) {
    bh_mover_init(risc);
    bh_invalidate_l1();
    BH_L1_PTR words = bh_l1(bh_get_common_arg_u32(2));
    BH_L1_PTR tokens = words + NN_FIELD;
    const uint32_t table = bh_get_common_arg_u32(0);
    const uint32_t room = bh_cb_write_ptr(0), out = bh_cb_write_ptr(16);
    const int32_t each = NN_EACH, mine = NN_MINE, all = each * ROW_WHOLE;
    const int32_t before = mine == NN_COLUMNS ? 0 : (int32_t)(*bh_l1(bh_get_common_arg_u32(1)) * (uint32_t)mine);
    const int32_t first = (int32_t)bh_me() * each - before;
    const int32_t left = mine - first;
    const int32_t lo = first < 0 ? -first : 0;
    const int32_t hi = left < each ? left : each;
    const uint32_t n = words[0];

    if (lo < hi) {
        for (uint32_t r = 0; r < n; ++r) {
            embed_fetch(table, tokens[r], (uint32_t)(ROW_WHOLE * (first + lo)),
                        room + r * (uint32_t)all + (uint32_t)(lo * ROW_WHOLE), (uint32_t)(ROW_WHOLE * (hi - lo)));
        }
    }
    bh_noc_read_barrier();
    for (int32_t e = 0; e < each; ++e) {
        const uint32_t tile = out + (uint32_t)e * NN_HEIGHT * ROW_WHOLE;
        for (uint32_t r = 0; r < n; ++r) {
            if (e >= lo && e < hi) row_put(tile, NN_HEIGHT, r, room + r * (uint32_t)all + (uint32_t)e * ROW_WHOLE);
            else row_clear(tile, NN_HEIGHT, r);
        }
    }
#if NN_EACH > 0
    if (n) bh_settle(out + (uint32_t)(NN_EACH - 1) * NN_HEIGHT * ROW_WHOLE + row_left(n - 1, NN_HEIGHT) + row_face(NN_HEIGHT));
#endif
}

void nn_embed_chunk_main(uint32_t risc) {
    bh_mover_init(risc);
    enum { CB_ROWS = 0, CB_TOKENS = 1, CB_TILES = 16, WIDTH = 64, MINE_BYTES = NN_MINE * WIDTH };
    const uint32_t first = bh_get_arg_u32(0), last = bh_get_arg_u32(1);

    if (bh_noc_index() == 1) {
        const bh_dram_accessor_t dst = bh_dram_init(bh_get_common_arg_u32(3), 2048);
        for (uint32_t t = first * NN_MINE; t < last * NN_MINE; t += NN_PIECE) {
            bh_cb_wait_front(CB_TILES, NN_PIECE);
            const uint32_t ptr = bh_cb_read_ptr(CB_TILES);
            for (uint32_t i = 0; i < NN_PIECE; ++i) bh_dram_write_page(&dst, t + i, ptr + 2048 * i);
            bh_noc_writes_flushed();
            bh_cb_pop_front(CB_TILES, NN_PIECE);
        }
        bh_noc_write_barrier();
        return;
    }

    const uint32_t card = *bh_l1(bh_get_common_arg_u32(1));
    const uint32_t before = NN_MINE == NN_COLUMNS ? 0 : card * MINE_BYTES;
    const uint32_t start = NN_SHARES > 1 ? card * NN_TALL : 0;
    const uint32_t tokens = bh_cb_write_ptr(CB_TOKENS);
    const bh_dram_accessor_t tok_mem = bh_dram_init(bh_get_common_arg_u32(2), 4 * 32 * NN_TALL * NN_SHARES);
    const uint32_t embed_base = bh_get_common_arg_u32(0);
    const bh_dram_accessor_t extra = bh_dram_init(NN_END ? bh_get_common_arg_u32(4) : 0, WIDTH * NN_COLUMNS);

    for (uint32_t t = first; t < last; ++t) {
        bh_noc_async_read(bh_dram_noc_addr(&tok_mem, 0, 128 * (start + t)), tokens, 128);
        bh_noc_read_barrier();
        bh_cb_reserve_back(CB_ROWS, NN_MINE);
        uint32_t to = bh_cb_write_ptr(CB_ROWS);
        for (uint32_t r = 0; r < 32; ++r, to += MINE_BYTES) {
            const uint32_t token = bh_l1(tokens)[r];
            if (NN_END && token >= NN_END) bh_noc_async_read(bh_dram_noc_addr(&extra, token - NN_END, before), to, MINE_BYTES);
            else embed_fetch(embed_base, token, 0, to, MINE_BYTES);
        }
        bh_noc_read_barrier();
        bh_cb_push_back(CB_ROWS, NN_MINE);
    }
}

void nn_embed_tiles_main(uint32_t risc) {
    bh_compute_init(risc);
    enum { CB_ROWS = 0, CB_TILES = 16, WIDTH_BYTES = 64 };
    const uint32_t count = bh_get_arg_u32(0);
    bh_compute_hw_startup(CB_ROWS, CB_ROWS, CB_TILES);
    bh_tilize_init(CB_ROWS, NN_MINE, CB_TILES);
    for (uint32_t t = 0; t < count; ++t) {
        bh_cb_wait_front(CB_ROWS, NN_MINE);
        for (uint32_t c = 0; c < NN_MINE; c += NN_PIECE) {
            bh_cb_reserve_back(CB_TILES, NN_PIECE);
            bh_tilize_block(CB_ROWS, NN_PIECE, CB_TILES);
            bh_cb_push_back(CB_TILES, NN_PIECE);
            if (bh_is_unpack()) bh_cbs[CB_ROWS].read += NN_PIECE * WIDTH_BYTES;
        }
        if (bh_is_unpack()) bh_cbs[CB_ROWS].read -= NN_MINE * WIDTH_BYTES;
        bh_cb_pop_front(CB_ROWS, NN_MINE);
    }
}

// ---- Logit selection (nn_draw.hpp, nn_draw_io.cpp, nn_draw_compute.cpp) ----
_Static_assert((NN_ROWS == 8 || NN_ROWS == 32) && ((NN_EACH + 31) / 32) <= 4, "invalid draw geometry");

enum {
    DRAW_MOST = 13,
    DRAW_TOLD = 64,
    DRAW_NONE = 0x7F80u,
    DRAW_MASKS = (NN_EACH + 31) / 32,
    DRAW_LINES = (NN_PARTS + NN_WIDE - 1) / NN_WIDE,
    DRAW_ALL = NN_WIDE + DRAW_LINES,
    DRAW_OWN = DRAW_ALL + 1,
    DRAW_SIZE = 4 * 32,
    DRAW_LOWEST = 0xFF800000u,
    DRAW_BEYOND = 0x71800000u,
    DRAW_ONE_E6 = 0x49742400u
};
enum {
    DRAW_CB_X = 0,
    DRAW_CB_ROW = 1,
    DRAW_CB_ROOM = 2,
    DRAW_CB_TOLD = 3,
    DRAW_CB_BEST = 16,
    DRAW_CB_SUMS = 17,
    DRAW_CB_FOUND = 18
};

#define DRAW_OPC_SFPEXMAN 0x78u
#define DRAW_OPC_SFPAND   0x7Eu
#define DRAW_OPC_SFPOR    0x7Fu
#define DRAW_OPC_SFPCAST  0x90u
#define DRAW_OPC_SFPSHFT2 0x94u
#define DRAW_L_LANE       15u

BH_INLINE uint32_t draw_tiles(uint32_t card, uint32_t self) {
    const uint32_t first = card * NN_WORDS + self * NN_EACH;
    const uint32_t end = (card + 1) * NN_WORDS < NN_VOCABULARY ? (card + 1) * NN_WORDS : NN_VOCABULARY;
    if (first >= end) return 0;
    return end - first < NN_EACH ? end - first : NN_EACH;
}

BH_INLINE uint32_t draw_place(uint32_t row, uint32_t col) {
    return (row / 16 * 2 + col / 16) * 256 + row % 16 * 16 + col % 16;
}

// Orders IEEE-754 float bits as signed integers so max matches floating-point order.
BH_INLINE int32_t draw_order(uint32_t x) { return (int32_t)((int32_t)x < 0 ? x ^ 0x7FFFFFFFu : x); }

// Pure-integer IEEE-754 (a - b) rounded to BF16 to avoid soft-float libgcc calls on rv32im.
static uint32_t draw_f32_sub_bf16(uint32_t a, uint32_t b) {
    uint32_t sa = a >> 31, ea = (a >> 23) & 0xFFu, ma = a & 0x7FFFFFu;
    uint32_t sb = (b >> 31) ^ 1u, eb = (b >> 23) & 0xFFu, mb = b & 0x7FFFFFu;
    if (ea == 0xFFu || eb == 0xFFu) {
        if (ea == 0xFFu && ma) return 0x7FC0u;
        if (eb == 0xFFu && mb) return 0x7FC0u;
        if (ea == 0xFFu && eb == 0xFFu) return sa == sb ? (sa << 15 | 0x7F80u) : 0x7FC0u;
        return ea == 0xFFu ? (sa << 15 | 0x7F80u) : (sb << 15 | 0x7F80u);
    }
    if (ea == 0) ma = 0; else ma |= 0x800000u;
    if (eb == 0) mb = 0; else mb |= 0x800000u;
    if (ea < eb || (ea == eb && ma < mb)) {
        uint32_t ts = sa; sa = sb; sb = ts;
        uint32_t te = ea; ea = eb; eb = te;
        uint32_t tm = ma; ma = mb; mb = tm;
    }
    if (!ma) return 0;
    const uint32_t shift = ea - eb;
    // Shift with 3 guard/round/sticky bits.
    ma <<= 3;
    uint32_t mb_s;
    if (shift >= 27) mb_s = mb != 0;
    else {
        const uint32_t shifted = mb << 3;
        const uint32_t sticky = (shift > 0 && (shifted & ((1u << shift) - 1u))) ? 1u : 0u;
        mb_s = (shifted >> shift) | sticky;
    }
    uint32_t res_m;
    if (sa == sb) {
        res_m = ma + mb_s;
        if (res_m & (1u << 27)) {
            const uint32_t sticky = res_m & 1u;
            res_m = (res_m >> 1) | sticky;
            ++ea;
        }
    } else {
        res_m = ma - mb_s;
        if (!res_m) return 0;
        const uint32_t lz = (uint32_t)__builtin_clz(res_m);
        if (lz > 5) {
            const uint32_t sh = lz - 5;
            if (ea <= sh) return 0;
            res_m <<= sh;
            ea -= sh;
        }
    }
    if (ea >= 0xFFu) return sa << 15 | 0x7F80u;
    const uint32_t f32 = (sa << 31) | (ea << 23) | ((res_m >> 3) & 0x7FFFFFu);
    return (f32 + 0x8000u) >> 16;
}

static void draw_largest(uint32_t from, uint32_t n, uint32_t to) {
    bh_invalidate_l1();
    for (uint32_t r = 0; r < NN_ROWS; ++r) {
        int32_t best = draw_order(bh_l1(from)[r]);
        for (uint32_t i = 1; i < n; ++i) {
            const int32_t cand = draw_order(bh_l1(from + DRAW_SIZE * i)[r]);
            if (cand > best) best = cand;
        }
        bh_l1(to)[r] = (uint32_t)draw_order((uint32_t)best);
    }
    bh_settle(to + 4 * (NN_ROWS - 1));
}

static void draw_send(uint32_t from, uint32_t core, uint32_t to, uint32_t flag) {
    bh_noc_async_write(from, bh_core_addr(core, to), 4 * NN_ROWS);
    bh_tell(core, flag, 1);
}

static void draw_agree(uint32_t self, bool has_words) {
    const uint32_t room = bh_cb_write_ptr(DRAW_CB_ROOM);
    const uint32_t mine = room + DRAW_SIZE * DRAW_OWN;
    const uint32_t result = room + DRAW_SIZE * DRAW_ALL;
    const uint32_t x = self % NN_WIDE;
    const uint32_t of_row = bh_semaphore_addr(0), of_all = bh_semaphore_addr(1), ready = bh_semaphore_addr(2);

    if (has_words) bh_cb_wait_front(DRAW_CB_BEST, 1);
    bh_invalidate_l1();
    BH_L1_PTR best = bh_l1(bh_cb_read_ptr(DRAW_CB_BEST));
    for (uint32_t r = 0; r < NN_ROWS; ++r) bh_l1(mine)[r] = has_words ? best[draw_place(r, 0)] : DRAW_LOWEST;
    bh_settle(mine + 4 * (NN_ROWS - 1));
    draw_send(mine, self - x, room + DRAW_SIZE * x, of_row);
    if (x == 0) {
        const uint32_t n = NN_WIDE < (NN_PARTS - self) ? NN_WIDE : (NN_PARTS - self);
        bh_until(of_row, n);
        draw_largest(room, n, mine);
        draw_send(mine, 0, room + DRAW_SIZE * (NN_WIDE + self / NN_WIDE), of_all);
    }
    if (self == 0) {
        bh_until(of_all, DRAW_LINES);
        draw_largest(room + DRAW_SIZE * NN_WIDE, DRAW_LINES, result);
        bh_mcast_write(result, bh_mcast_over(0, NN_LAST, result), 4 * NN_ROWS, NN_LAST);
        bh_tell_all(0, NN_LAST, ready, 1, NN_LAST);
    }
    bh_until(ready, 1);
    if (!has_words) return;

    bh_cb_reserve_back(DRAW_CB_ROW, 1);
    BH_L1_PTR tile = bh_l1(bh_cb_write_ptr(DRAW_CB_ROW));
    BH_L1_PTR heat = bh_l1(bh_get_common_arg_u32(1));
    for (uint32_t r = 0; r < NN_ROWS; r += 16)
        for (uint32_t i = 0; i < 256; ++i) tile[draw_place(r, 0) + i] = 0;
    for (uint32_t r = 0; r < NN_ROWS; ++r) {
        const bool wanted = r < NN_MOST && heat[r];
        tile[draw_place(r, 0)] = wanted ? bh_l1(result)[r] : DRAW_BEYOND;
        tile[draw_place(r, 1)] = wanted ? heat[r] : DRAW_ONE_E6;
    }
    bh_settle(bh_cb_write_ptr(DRAW_CB_ROW) + 4 * draw_place(NN_ROWS - 1, 1));
    bh_cb_push_back(DRAW_CB_ROW, 1);
}

static void draw_tell(uint32_t self, uint32_t tiles_ptr, uint32_t n) {
    const uint32_t stage = bh_cb_write_ptr(DRAW_CB_TOLD);
    const bh_dram_accessor_t front = bh_dram_init(bh_get_common_arg_u32(2), DRAW_TOLD * NN_PARTS);
    const uint32_t largest = bh_cb_write_ptr(DRAW_CB_ROOM) + DRAW_SIZE * DRAW_ALL;
    if (n) {
        bh_cb_wait_front(DRAW_CB_SUMS, 1);
        bh_cb_wait_front(DRAW_CB_FOUND, DRAW_MASKS);
    }
    bh_invalidate_l1();
    BH_L1_PTR sums = bh_l1(bh_cb_read_ptr(DRAW_CB_SUMS));
    BH_L1_PTR found = bh_l1(bh_cb_read_ptr(DRAW_CB_FOUND));
    for (uint32_t r = bh_noc_index(); r < NN_ROWS; r += 2) {
        BH_L1_PTR to = bh_l1(stage + DRAW_TOLD * r);
        const uint32_t best = bh_l1(largest)[r];
        uint32_t named = 0, left_out = DRAW_NONE;
        for (uint32_t t = 0; t < n; ++t) {
            for (uint32_t bits = found[(t / 32) * 1024 + draw_place(r, t % 32)]; bits; bits &= bits - 1) {
                const uint32_t c = (uint32_t)__builtin_ctz(bits);
                const uint32_t elem = NN_ROWS == 32 ? draw_place(r, c) : (c / 16) * 128 + r * 16 + (c % 16);
                const uint32_t diff = draw_f32_sub_bf16(best, bh_l1(tiles_ptr)[t * 32 * NN_ROWS + elem]);
                const uint32_t word = (32 * t + c) << 16 | diff;
                uint32_t at = named;
                if (named < DRAW_MOST) {
                    ++named;
                } else {
                    uint32_t least = word;
                    for (uint32_t i = 0; i < DRAW_MOST; ++i) {
                        const uint32_t other = to[3 + i], a = other & 0xFFFFu, b = least & 0xFFFFu;
                        if (a > b || (a == b && other > least)) least = other, at = i;
                    }
                    if ((least & 0xFFFFu) < left_out) left_out = least & 0xFFFFu;
                    if (at == DRAW_MOST) continue;
                }
                to[3 + at] = word;
            }
        }
        to[0] = left_out << 16 | named;
        to[1] = n ? sums[draw_place(r, 0)] : 0;
        to[2] = n ? best : 0;
        bh_settle(stage + DRAW_TOLD * r + 8);
        bh_noc_async_write(stage + DRAW_TOLD * r, bh_dram_noc_addr(&front, r, DRAW_TOLD * self), DRAW_TOLD);
    }
}

void nn_draw_io_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t self = bh_me();
    const uint32_t n = draw_tiles(*bh_l1(bh_get_common_arg_u32(0)), self);
    const uint32_t tiles_ptr = bh_cb_read_ptr(DRAW_CB_X);
    if (bh_noc_index() == 0) {
        bh_cb_push_back(DRAW_CB_X, NN_EACH);
        draw_agree(self, n > 0);
    } else {
        const uint32_t bytes = 32 * NN_ROWS * 4;
        const bh_dram_accessor_t out = bh_dram_init(bh_get_common_arg_u32(3), bytes);
        for (uint32_t t = 0; t < NN_EACH; ++t) bh_dram_write_page(&out, self * NN_EACH + t, tiles_ptr + t * bytes);
    }
    draw_tell(self, tiles_ptr, n);
    bh_noc_write_barrier();
    bh_noc_atomic_barrier();
}

// ---- Draw compute SFPU helpers ----
enum {
    DRAW_GROUPS = NN_ROWS / 4,
    DRAW_T_X = 0,
    DRAW_T_SUMS = 1,
    DRAW_T_ROW = 2,
    DRAW_T_BITS = 3,
    DRAW_T_FOUND = 4
};
#define DRAW_DOUBLINGS 1.44269504f

BH_INLINE uint32_t draw_vec_row(uint32_t tile, uint32_t g, uint32_t k) {
    const uint32_t vec = NN_ROWS == 32 ? 16 * (g / 4) + 8 * (k / 2) + 2 * (g % 4) + (k % 2)
                                       : 4 * (k / 2) + 2 * g + (k % 2);
    return 64 * tile + 2 * vec;
}

BH_INLINE void draw_sfp_load(uint32_t l, uint32_t row) {
    bh_tt(BH_TT(BH_OPC_SFPLOAD, l << 20 | BH_SFP_ADDR_MOD_KEEP << 13 | row));
}
BH_INLINE void draw_sfp_store_f(uint32_t l, uint32_t row) {
    bh_tt(BH_TT(BH_OPC_SFPSTORE, l << 20 | BH_SFP_ADDR_MOD_KEEP << 13 | row));
}
BH_INLINE void draw_sfp_store_i(uint32_t l, uint32_t row) {
    bh_tt(BH_TT(BH_OPC_SFPSTORE, l << 20 | 4u << 16 | BH_SFP_ADDR_MOD_KEEP << 13 | row));
}
BH_INLINE void draw_sfp_turn(uint32_t src, uint32_t dst) {
    bh_sfp(DRAW_OPC_SFPSHFT2, 0, src, dst, 3);
    bh_sfp(BH_OPC_SFPNOP, 0, 0, 0, 0);
}
BH_INLINE void draw_sfp_column(uint32_t dst, uint32_t tmp) {
    bh_sfp_set(tmp, 14);
    bh_sfp_mov(DRAW_L_LANE, dst);
    bh_sfp(DRAW_OPC_SFPAND, 0, tmp, dst, 0);
}
BH_INLINE void draw_sfp_begin(void) {
    bh_math_dst(0);
    bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));
}

// Broadcasts lane 0 across all 8 lanes of each row using register `tmp`.
BH_INLINE void draw_sfp_across(uint32_t x, uint32_t tmp) {
    draw_sfp_column(tmp, x == 6 ? 7 : 6);
    bh_sfp_if(tmp, BH_SFP_IF_NONZERO);
    bh_sfp_mov(BH_L_ZERO, x);
    bh_sfp_endif();
    for (uint32_t by = 4; by; by >>= 1) {
        bh_sfp_mov(x, tmp);
        for (uint32_t i = 0; i < by; ++i) draw_sfp_turn(tmp, tmp);
        bh_sfp_mad(tmp, BH_L_ONE, x, x, 0);
    }
}

// Computes 2^L0 into `dst` (low accuracy sufficient for sampling weights). Uses L0, `t1`, `t2`, `t3`.
BH_INLINE void draw_sfp_two_to(uint32_t src, uint32_t dst, uint32_t t1, uint32_t t2, uint32_t t3) {
    bh_sfp_set(t1, bh_f32_to_u32(127.0f));
    bh_sfp_mad(src, BH_L_ONE, t1, t1, 0);
    bh_sfp(DRAW_OPC_SFPEXMAN, 0, t1, t2, 0);  // implicit 1
    bh_sfp(BH_OPC_SFPEXEXP, 0, t1, t3, 0);
    bh_sfp(BH_OPC_SFPSHFT, 0, t3, t2, 1);
    bh_sfp(DRAW_OPC_SFPEXMAN, 0, t2, t1, 1);  // fractional mantissa bits
    bh_sfp(DRAW_OPC_SFPCAST, 0, t1, t1, 0);
    bh_sfp_set(t3, bh_f32_to_u32(1.1920929e-7f));
    bh_sfp_mad(t1, t3, BH_L_ZERO, t1, 0);
#if NN_CAP
    bh_sfp_set(t3, bh_f32_to_u32(1.8671305e-3f));
    bh_sfp_set(dst, bh_f32_to_u32(9.0170298e-3f));
    bh_sfp_mad(t1, t3, dst, t3, 0);
    bh_sfp_set(dst, bh_f32_to_u32(5.5799913e-2f));
    bh_sfp_mad(t3, t1, dst, t3, 0);
    bh_sfp_set(dst, bh_f32_to_u32(0.24016444f));
    bh_sfp_mad(t3, t1, dst, t3, 0);
    bh_sfp_set(dst, bh_f32_to_u32(0.6931513f));
    bh_sfp_mad(t3, t1, dst, t3, 0);
    bh_sfp_mad(t3, t1, BH_L_ONE, t1, 0);
#else
    bh_sfp_set(t3, bh_f32_to_u32(0.2275644f));
    bh_sfp_set(dst, bh_f32_to_u32(0.6931472f));
    bh_sfp_mad(t1, t3, dst, t3, 0);
    bh_sfp_mad(t3, t1, BH_L_ONE, t1, 0);
#endif
    bh_sfp(BH_OPC_SFPEXEXP, 0, t2, t3, 1);  // biased exponent
    bh_sfp(BH_OPC_SFPSETEXP, 0, t1, dst, 0);
}

#if NN_CAP
// tanh(gain * x) in place on `reg`. Uses `t1..t5`.
BH_INLINE void draw_sfp_squash(uint32_t reg, uint32_t scale_bits) {
    bh_sfp_set(5, scale_bits);
    bh_sfp_mad(reg, 5, BH_L_ZERO, 1, 0);
    draw_sfp_two_to(1, 2, 3, 4, 5);
    bh_sfp_mad(2, BH_L_ONE, BH_L_ONE, 2, 0);
    bh_sfp(BH_OPC_SFPARECIP, 0, 2, 3, 0);
    bh_sfp_set(4, 0x40000000u);
    for (uint32_t i = 0; i < 2; ++i) {
        bh_sfp_mad(2, 3, 4, 5, BH_MAD_NEG_A);
        bh_sfp_mad(3, 5, BH_L_ZERO, 3, 0);
    }
    bh_sfp_set(4, 0x40000000u);
    bh_sfp_set(5, 0xBF800000u);
    bh_sfp_mad(3, 4, 5, reg, 0);
}
#endif

static void draw_compare(bool first) {
    if (!bh_is_math()) return;
    draw_sfp_begin();
    for (uint32_t g = 0; g < DRAW_GROUPS; ++g) {
        draw_sfp_load(0, draw_vec_row(DRAW_T_X, g, 0));
        for (uint32_t k = 1; k < 4; ++k) {
            draw_sfp_load(1, draw_vec_row(DRAW_T_X, g, k));
            bh_sfp_sort(1, 0);  // L0 = max(L0, L1)
        }
        if (!first) {
            draw_sfp_load(1, draw_vec_row(DRAW_T_SUMS, g, 0));
            bh_sfp_sort(1, 0);
        }
        draw_sfp_store_f(0, draw_vec_row(DRAW_T_SUMS, g, 0));
    }
}

static void draw_finish(void) {
    if (!bh_is_math()) return;
    draw_sfp_begin();
    for (uint32_t g = 0; g < DRAW_GROUPS; ++g) {
        draw_sfp_load(0, draw_vec_row(DRAW_T_SUMS, g, 0));
        for (uint32_t by = 4; by; by >>= 1) {
            bh_sfp_mov(0, 1);
            for (uint32_t i = 0; i < by; ++i) draw_sfp_turn(1, 1);
            bh_sfp_sort(1, 0);
        }
        draw_sfp_store_f(0, draw_vec_row(DRAW_T_SUMS, g, 0));
    }
}

static void draw_prepare(uint32_t cap_scale_bits, uint32_t heat_scale_bits) {
    (void)cap_scale_bits;
    if (!bh_is_math()) return;
    draw_sfp_begin();
    for (uint32_t g = 0; g < DRAW_GROUPS; ++g) {
        draw_sfp_load(0, draw_vec_row(DRAW_T_ROW, g, 0));
        draw_sfp_across(0, 6);
#if NN_CAP
        draw_sfp_squash(0, cap_scale_bits);
#endif
        draw_sfp_store_f(0, draw_vec_row(DRAW_T_ROW, g, 0));

        draw_sfp_load(0, draw_vec_row(DRAW_T_ROW, g, 1));
        draw_sfp_across(0, 6);
        bh_sfp_set(1, heat_scale_bits);
        bh_sfp_mad(0, 1, BH_L_ZERO, 0, 0);
        draw_sfp_store_f(0, draw_vec_row(DRAW_T_ROW, g, 1));

        draw_sfp_store_f(BH_L_ZERO, draw_vec_row(DRAW_T_SUMS, g, 0));
        for (uint32_t k = 0; k < 4; ++k) {
            draw_sfp_column(0, 1);
            bh_sfp_set(2, 16 * (k / 2) + (k % 2));
            bh_sfp(BH_OPC_SFPIADD, 0, 2, 0, 4);
            bh_sfp(BH_OPC_SFPNOP, 0, 0, 0, 0);
            bh_sfp_set(1, 1);
            bh_sfp(BH_OPC_SFPSHFT, 0, 0, 1, 1);
            draw_sfp_store_i(1, draw_vec_row(DRAW_T_BITS, g, k));
            for (uint32_t m = 0; m < DRAW_MASKS; ++m)
                draw_sfp_store_i(BH_L_ZERO, draw_vec_row(DRAW_T_FOUND + m, g, k));
        }
    }
}

static void draw_weigh(uint32_t t, uint32_t cap_scale_bits) {
    (void)cap_scale_bits;
    if (!bh_is_math()) return;
    const uint32_t place = 64 * (DRAW_T_FOUND + t / 32) + 16 * ((t % 32) / 16) + 2 * (t % 2);
    const uint32_t lane = (t % 16) & 14u;
    const uint32_t thresh = bh_f32_to_u32(-(float)NN_REACH * DRAW_DOUBLINGS);
    const uint32_t clamp_lo = bh_f32_to_u32(-125.0f);

    draw_sfp_begin();
    for (uint32_t g = 0; g < DRAW_GROUPS; ++g) {
        draw_sfp_load(6, draw_vec_row(DRAW_T_ROW, g, 0));  // largest
        draw_sfp_load(7, draw_vec_row(DRAW_T_ROW, g, 1));  // heat * log2(e)
        bh_sfp_mov(BH_L_ZERO, 2);  // found mask
        for (uint32_t k = 0; k < 4; ++k) {
            draw_sfp_load(0, draw_vec_row(DRAW_T_X, g, k));
#if NN_CAP
            draw_sfp_squash(0, cap_scale_bits);
#endif
            bh_sfp_mad(BH_L_ONE, 0, 6, 0, BH_MAD_NEG_C);
            bh_sfp_mad(0, 7, BH_L_ZERO, 0, 0);
            draw_sfp_store_f(0, draw_vec_row(DRAW_T_X, g, k));
            bh_sfp_set(3, thresh);
            bh_sfp_mad(BH_L_ONE, 0, 3, 3, BH_MAD_NEG_C);
            bh_sfp_if(3, 4);  // non-negative
            draw_sfp_load(4, draw_vec_row(DRAW_T_BITS, g, k));
            bh_sfp(DRAW_OPC_SFPOR, 0, 4, 2, 0);
            bh_sfp_endif();
        }
        for (uint32_t by = 4; by; by >>= 1) {
            bh_sfp_mov(2, 3);
            for (uint32_t i = 0; i < by; ++i) draw_sfp_turn(3, 3);
            bh_sfp(DRAW_OPC_SFPOR, 0, 3, 2, 0);
        }
        draw_sfp_column(3, 4);
        bh_sfp_set(4, lane);
        bh_sfp(BH_OPC_SFPNOP, 0, 0, 0, 0);
        bh_sfp(BH_OPC_SFPIADD, 0, 4, 3, 6);
        bh_sfp(BH_OPC_SFPNOP, 0, 0, 0, 0);
        bh_sfp_if(3, BH_SFP_IF_ZERO);
        draw_sfp_store_i(2, place + draw_vec_row(0, g, 0));
        bh_sfp_endif();

        draw_sfp_load(0, draw_vec_row(DRAW_T_SUMS, g, 0));
        for (uint32_t k = 0; k < 4; ++k) {
            draw_sfp_load(1, draw_vec_row(DRAW_T_X, g, k));
            bh_sfp_set(2, clamp_lo);
            bh_sfp_sort(2, 1);  // L1 = max(L1, -125)
            draw_sfp_two_to(1, 3, 4, 5, 6);
            bh_sfp_mad(0, BH_L_ONE, 3, 0, 0);
        }
        draw_sfp_store_f(0, draw_vec_row(DRAW_T_SUMS, g, 0));
    }
}

static void draw_whole(void) {
    if (!bh_is_math()) return;
    draw_sfp_begin();
    for (uint32_t g = 0; g < DRAW_GROUPS; ++g) {
        draw_sfp_load(0, draw_vec_row(DRAW_T_SUMS, g, 0));
        for (uint32_t by = 4; by; by >>= 1) {
            bh_sfp_mov(0, 1);
            for (uint32_t i = 0; i < by; ++i) draw_sfp_turn(1, 1);
            bh_sfp_mad(0, BH_L_ONE, 1, 0, 0);
        }
        draw_sfp_store_f(0, draw_vec_row(DRAW_T_SUMS, g, 0));
    }
}

static void draw_pack_one(uint32_t cb) {
    bh_tile_regs_commit();
    bh_cb_reserve_back(cb, 1);
    bh_tile_regs_wait();
    bh_pack_tile(DRAW_T_SUMS, cb);
    bh_tile_regs_release();
    bh_cb_push_back(cb, 1);
}

void nn_draw_compute_main(uint32_t risc) {
    bh_compute_init(risc);
    const uint32_t card = *bh_l1(bh_get_common_arg_u32(0));
    const uint32_t n = draw_tiles(card, bh_me());
    if (n == 0) return;

    uint32_t cap_scale = 0;
    uint32_t heat_scale = bh_f32_to_u32(DRAW_DOUBLINGS);
#if NN_CAP
    // Soft-cap scales arrive pre-folded as float bits in common args 1 (-2*log2(e)*gain) and 2 (log2(e)*limit).
    cap_scale = bh_get_common_arg_u32(1);
    heat_scale = bh_get_common_arg_u32(2);
#endif

    bh_compute_hw_startup(DRAW_CB_X, DRAW_CB_BEST, DRAW_CB_BEST);
    bh_cb_wait_front(DRAW_CB_X, NN_EACH);
    bh_tile_regs_acquire();
    bh_copy_init(DRAW_CB_X);
    for (uint32_t t = 0; t < n; ++t) {
        bh_copy_tile(DRAW_CB_X, t, DRAW_T_X);
        draw_compare(t == 0);
    }
    draw_finish();
    draw_pack_one(DRAW_CB_BEST);

    bh_cb_wait_front(DRAW_CB_ROW, 1);
    bh_tile_regs_acquire();
    bh_copy_init(DRAW_CB_ROW);
    bh_copy_tile(DRAW_CB_ROW, 0, DRAW_T_ROW);
    draw_prepare(cap_scale, heat_scale);
    bh_copy_init(DRAW_CB_X);
    for (uint32_t t = 0; t < n; ++t) {
        bh_copy_tile(DRAW_CB_X, t, DRAW_T_X);
        draw_weigh(t, cap_scale);
    }
    draw_whole();
    bh_tile_regs_commit();
    bh_cb_reserve_back(DRAW_CB_SUMS, 1);
    bh_cb_reserve_back(DRAW_CB_FOUND, DRAW_MASKS);
    bh_tile_regs_wait();
    bh_pack_tile(DRAW_T_SUMS, DRAW_CB_SUMS);
    bh_reconfig_pack(DRAW_CB_FOUND);
    for (uint32_t m = 0; m < DRAW_MASKS; ++m) bh_pack_tile_at(DRAW_T_FOUND + m, DRAW_CB_FOUND, m);
    bh_tile_regs_release();
    bh_cb_push_back(DRAW_CB_SUMS, 1);
    bh_cb_push_back(DRAW_CB_FOUND, DRAW_MASKS);
}
