// Gated residual mixing (decode/model and chunked prefill): io, compute, chunk io, chunk compute.
// Ports nn_gated*.cpp/.hpp and nn_gated_chunk*.cpp/.hpp (plus nn_sum*.hpp/.cpp when NN_PREFIX != 0).
#include "bh_cb.h"
#include "bh_compute.h"
#include "bh_dram.h"
#include "bh_fabric.h"
#include "bh_noc.h"
#include "bh_regs.h"
#include "bh_ring.h"

// ---- Compile-time options ----
#ifndef NN_ROWS
#define NN_ROWS 32
#endif
#ifndef NN_PARTS
#define NN_PARTS 16
#endif
#ifndef NN_RANK
#define NN_RANK 4
#endif
#ifndef NN_UPDATE
#define NN_UPDATE 1
#endif
#ifndef NN_INJECTS
#define NN_INJECTS 1
#endif
#ifndef NN_READ
#define NN_READ 1
#endif
#ifndef NN_ROLE
#define NN_ROLE 0
#endif
#ifndef NN_GROUPS
#define NN_GROUPS (NN_ROWS == 8 ? 1 : NN_ROWS / 4)
#endif
#ifndef NN_PREFIX
#define NN_PREFIX 0
#endif
#ifndef NN_RING
#define NN_RING 0
#endif
#ifndef NN_BLOCK
#define NN_BLOCK 16384
#endif
#ifndef NN_MORE
#define NN_MORE 0
#endif
#ifndef NN_COMMONS
#define NN_COMMONS 8
#endif
#ifndef NN_WIDE
#define NN_WIDE 4
#endif
#ifndef NN_HIGH
#define NN_HIGH 4
#endif
#ifndef NN_TALL
#define NN_TALL 32
#endif
#ifndef NN_TAKES
#define NN_TAKES 1
#endif
#ifndef NN_YS
#define NN_YS 1
#endif
#ifndef NN_STORES
#define NN_STORES 1
#endif
#ifndef NN_ELEMENTS
#define NN_ELEMENTS 3
#endif
#ifndef NN_EPS
#define NN_EPS 0x358637BDu  // 1e-6f
#endif
#ifndef NN_EARLY
#define NN_EARLY 2
#endif
#ifndef NN_LATE
#define NN_LATE 2
#endif
#ifndef NN_GROUP
#define NN_GROUP 4
#endif
#ifndef NN_WRITES
#define NN_WRITES 8
#endif
#ifndef NN_CHANNEL
#define NN_CHANNEL 0
#endif

// Multi-card sum options (used when NN_PREFIX != 0)
#ifndef NN_CARDS
#define NN_CARDS 4
#endif
#ifndef NN_LINE
#define NN_LINE NN_PARTS
#endif
#ifndef NN_EACH
#define NN_EACH 4
#endif
#ifndef NN_TILE
#define NN_TILE NN_ROWS
#endif
#ifndef NN_LINKS
#define NN_LINKS 2
#endif
#ifndef NN_LANES
#define NN_LANES 2
#endif
#ifndef NN_PLACES
#define NN_PLACES 4
#endif
#ifndef NN_SEATS
#define NN_SEATS 4
#endif
#ifndef NN_STEPS
#define NN_STEPS 1
#endif
#ifndef NN_VALUE
#define NN_VALUE 2
#endif
#ifndef NN_HEADER
#define NN_HEADER 48
#endif
#ifndef NN_PACKET
#define NN_PACKET 4096
#endif
#ifndef NN_ADDED
#define NN_ADDED NN_LINE
#endif
#ifndef NN_LINE_IN
#define NN_LINE_IN 0
#endif

// ---- Shared SFPU & Tensix primitives ----
#define G_OPC_SFPABS    0x7Du
#define G_OPC_SFPAND    0x7Eu
#define G_OPC_SFPTRANSP 0x8Cu
#define G_OPC_SFPSHFT2  0x94u
#define G_LREG_LANE     15u

enum {
    G_HALF_B = 1u << 12,
    G_HALF_A = 1u << 13,
    G_HALF_7 = 1u << 16,
    G_SEVEN_BITS = 0xFFFE0000u
};

BH_INLINE uint32_t g_at(uint32_t right, uint32_t four, uint32_t odd) {
    return 16u * (four / 4u) + 8u * right + 2u * (four % 4u) + odd;
}
BH_INLINE uint32_t g_vec(uint32_t four, uint32_t k) { return g_at(k / 2u, four, k % 2u); }
BH_INLINE uint32_t g_row(uint32_t tile, uint32_t vec) { return 64u * tile + 2u * vec; }

BH_INLINE void g_sfp_load(uint32_t l, uint32_t row) {
    bh_tt(BH_TT(BH_OPC_SFPLOAD, l << 20 | BH_SFP_ADDR_MOD_KEEP << 13 | row));
}
BH_INLINE void g_sfp_store(uint32_t l, uint32_t row) {
    bh_tt(BH_TT(BH_OPC_SFPSTORE, l << 20 | BH_SFP_ADDR_MOD_KEEP << 13 | row));
}
BH_INLINE void g_sfp_nop(void) { bh_sfp(BH_OPC_SFPNOP, 0u, 0u, 0u, 0u); }
BH_INLINE void g_sfp_abs(uint32_t src, uint32_t dst) { bh_sfp(G_OPC_SFPABS, 0u, src, dst, 1u); }
BH_INLINE void g_sfp_and(uint32_t src, uint32_t dst) { bh_sfp(G_OPC_SFPAND, 0u, src, dst, 0u); }
BH_INLINE void g_sfp_ror1(uint32_t src, uint32_t dst) { bh_sfp(G_OPC_SFPSHFT2, 0u, src, dst, 3u); g_sfp_nop(); }
BH_INLINE void g_sfp_transp(void) { bh_tt(BH_TT(G_OPC_SFPTRANSP, 0u)); }
BH_INLINE void g_sfp_add(uint32_t a, uint32_t b, uint32_t dst) { bh_sfp_mad(BH_L_ONE, a, b, dst, 0u); }
BH_INLINE void g_sfp_mul(uint32_t a, uint32_t b, uint32_t dst) { bh_sfp_mad(a, b, BH_L_ZERO, dst, 0u); }
BH_INLINE void g_sfp_recip(uint32_t src, uint32_t dst) { bh_sfp(BH_OPC_SFPARECIP, 0u, src, dst, 0u); }

BH_INLINE void g_sfpu_begin(uint32_t tile) {
    bh_math_dst(tile);
    bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));
}
BH_INLINE void g_sfpu_end(void) { bh_math_dst(0u); }

BH_INLINE void g_sfpu_init_pack(void) {
    if (!bh_is_pack()) return;
    bh_addr_mod(BH_SFP_ADDR_MOD_KEEP, 0u, 0u, 0u);
    bh_addr_mod(BH_SFP_ADDR_MOD_NEXT, 0u, 0u, 2u);
    bh_tt(BH_TT(BH_OPC_SFPENCC, 3u << 12 | 10u));
    bh_tt(BH_TT_NOP);
    bh_tt(BH_TT(BH_OPC_SFPLOADI, 0xBF80u));
    bh_tt(BH_TT(BH_OPC_SFPCONFIG, 11u << 4));
}

BH_INLINE void g_sfpu_begin_pack(uint32_t tile) {
    bh_tt(BH_TT_SETC16(BH_THREAD_MATH_DEST_BASE,
                       tile * BH_DST_ROWS_PER_TILE + (bh_dest_half ? BH_DST_HALF_ROWS : 0u)));
    bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));
}

BH_INLINE void g_sfp_base_vec(uint32_t first_vec) {
    bh_tt(BH_TT_SETC16(BH_THREAD_MATH_DEST_BASE,
                       2u * first_vec + (!BH_DST_SYNC_FULL && bh_dest_half ? BH_DST_HALF_ROWS : 0u)));
}

BH_INLINE void g_sfp_turned(uint32_t src, uint32_t dst, uint32_t n) {
    bh_sfp_mov(src, dst);
    for (uint32_t i = 0; i < n; ++i) g_sfp_ror1(dst, dst);
}

BH_INLINE void g_sfp_across(uint32_t reg, uint32_t tmp) {
    for (uint32_t by = 4u; by; by /= 2u) {
        g_sfp_turned(reg, tmp, by);
        g_sfp_add(reg, tmp, reg);
    }
}

// Rounds FP32 bits toward nearest BF16/TF32-truncated representation by adding `half`.
BH_INLINE void g_sfp_nearest(uint32_t reg, uint32_t tmp, uint32_t half, uint32_t mask) {
    bh_sfp_set(tmp, half);
    bh_sfp(BH_OPC_SFPIADD, 0u, reg, tmp, 4u);
    bh_sfp_mov(tmp, reg);
    if (mask != 0xFFFFFFFFu) {
        bh_sfp_set(tmp, mask);
        g_sfp_and(tmp, reg);
    }
}

// 1/sqrt(L[reg]) -> L[reg] using scratch L[y], L[c], L[t], L[k] (distinct from reg).
static void g_sfp_inv_sqrt(uint32_t reg, uint32_t y, uint32_t c, uint32_t t, uint32_t k) {
    bh_sfp(BH_OPC_SFPSHFT, 0xFFFu, reg, y, 5u);
    bh_sfp_set(c, 0x5F1110A0u);
    bh_sfp(BH_OPC_SFPIADD, 0u, c, y, 6u);
    g_sfp_mul(reg, y, c);
    bh_sfp_mad(y, c, BH_L_ZERO, c, BH_MAD_NEG_A);
    bh_sfp_set(t, bh_f32_to_u32(2.2533049f));
    g_sfp_add(c, t, t);
    bh_sfp_set(k, bh_f32_to_u32(2.2825186f));
    bh_sfp_mad(c, t, k, t, 0u);
    g_sfp_mul(y, t, y);
    g_sfp_mul(reg, y, c);
    bh_sfp_mad(y, c, BH_L_ONE, c, BH_MAD_NEG_A);
    bh_sfp_set(t, 0x3F000000u);
    g_sfp_mul(y, t, t);
    bh_sfp_mad(t, c, y, reg, 0u);
}

// Degree-6 rational polynomial on |x| for 2*sigmoid or 2*silu -> L[reg]. Uses L0..L7 + PRG0..2.
static void g_sfp_activate_reg(uint32_t reg, bool silu) {
    // Load polynomial constants into PRG0..2 while keeping L0..L7 for values.
    bh_sfpu_loaded = 0u;
    bh_sfp_program(BH_L_PRG0, bh_f32_to_u32(0.006504058837890625f));
    bh_sfp_program(BH_L_PRG1, bh_f32_to_u32(-0.035491943359375f));
    bh_sfp_program(BH_L_PRG2, bh_f32_to_u32(0.1265869140625f));

    // Move input to L6 so L0..L5 are free for polynomial + Newton.
    bh_sfp_mov(reg, 6u);
    g_sfp_abs(6u, 1u);
    bh_sfp_mad(BH_L_PRG0, 1u, BH_L_PRG1, 2u, 0u);
    bh_sfp_mad(2u, 1u, BH_L_PRG2, 2u, 0u);
    bh_sfp_set(3u, bh_f32_to_u32(-0.0426025390625f));
    bh_sfp_mad(2u, 1u, 3u, 2u, 0u);
    bh_sfp_set(3u, bh_f32_to_u32(0.313720703125f));
    bh_sfp_mad(2u, 1u, 3u, 2u, 0u);
    bh_sfp_set(3u, bh_f32_to_u32(0.4892578125f));
    bh_sfp_mad(2u, 1u, 3u, 2u, 0u);
    bh_sfp_mad(2u, 1u, BH_L_ONE, 2u, 0u);
    g_sfp_recip(2u, 3u);
    bh_sfp_set(4u, 0x40000000u);  // 2.0f
    bh_sfp_mad(2u, 3u, 4u, 5u, BH_MAD_NEG_A);       // 2 - q * r
    bh_sfp_mad(3u, 5u, BH_L_ONE, 3u, BH_MAD_NEG_A); // 1 - r * (2 - q * r)
    if (silu) {
        bh_sfp_mad(1u, 3u, 6u, reg, 0u);
    } else {
        bh_sfp(BH_OPC_SFPSETSGN, 0u, 6u, 3u, 0u);
        g_sfp_nop();
        bh_sfp_mad(BH_L_ONE, 3u, BH_L_ONE, reg, 0u);
    }
}

// 2*sigmoid(u / scale) * m accumulated into L[acc] (degree-5 polynomial for gated mix).
// `c0..c4` are exact IEEE FP32 constants for the degree-5 denominator.
static void g_sfp_mix_one(uint32_t u_reg, uint32_t m_reg, uint32_t acc_reg, bool first,
                          uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t c4) {
    // Assumes u in L0, m in L1, scratch in L2..L5 ( caller guarantees reg numbering ).
    bh_sfp_mov(u_reg, 6u);
    g_sfp_abs(6u, 2u);
    bh_sfp_set(3u, c0);
    bh_sfp_set(4u, c1);
    bh_sfp_mad(3u, 2u, 4u, 3u, 0u);
    bh_sfp_set(4u, c2);
    bh_sfp_mad(3u, 2u, 4u, 3u, 0u);
    bh_sfp_set(4u, c3);
    bh_sfp_mad(3u, 2u, 4u, 3u, 0u);
    bh_sfp_set(4u, c4);
    bh_sfp_mad(3u, 2u, 4u, 3u, 0u);
    bh_sfp_mad(3u, 2u, BH_L_ONE, 3u, 0u);  // q(|u|)
    g_sfp_recip(3u, 4u);
    if (c0 == bh_f32_to_u32(0.02874755859375f)) {
        // Compute path: 1 - r * (2 - q * r)
        bh_sfp_set(5u, 0x40000000u);
        bh_sfp_mad(3u, 4u, 5u, 5u, BH_MAD_NEG_A);
        bh_sfp_mad(4u, 5u, BH_L_ONE, 4u, BH_MAD_NEG_A);
    } else {
        // Chunk path: 1 - r
        bh_sfp_mad(4u, BH_L_ONE, BH_L_ONE, 4u, BH_MAD_NEG_A);
    }
    bh_sfp(BH_OPC_SFPSETSGN, 0u, 6u, 4u, 0u);
    g_sfp_nop();
    if (first) bh_sfp_mad(4u, m_reg, m_reg, acc_reg, 0u);
    else {
        bh_sfp_mad(4u, m_reg, acc_reg, acc_reg, 0u);
        g_sfp_add(m_reg, acc_reg, acc_reg);
    }
}

static void g_zero_dst_tile(uint32_t tile) {
    if (!bh_is_math()) return;
    g_sfpu_begin(tile);
    for (uint32_t v = 0; v < 32u; ++v) g_sfp_store(BH_L_ZERO, 2u * v);
    g_sfpu_end();
    bh_tt(BH_TT_STALLWAIT(BH_STALL_MATH, BH_WAIT_SFPU));
}

static bool g_read_came(uint32_t id) {
    return !bh_reg_read(BH_NOC_REG(bh_noc_index(), BH_NOC_BUF_RD, BH_NOC_CMD_CTRL)) && bh_noc_trid_done(id);
}

BH_INLINE void g_set_read_vc(uint32_t vc) {
    const uint32_t noc = bh_noc_index();
    bh_noc_buf_wait(noc, BH_NOC_BUF_RD);
    bh_noc_set(noc, BH_NOC_BUF_RD, BH_NOC_CTRL,
               BH_NOC_CMD_RESP_MARKED | BH_NOC_CMD_VC_STATIC | BH_NOC_CMD_VC(vc));
}

static void g_copy_tiles(uint32_t cb, uint32_t from, uint32_t to, uint32_t n) {
    bh_reconfig_srca(cb);
    bh_copy_init(cb);
    for (uint32_t i = 0; i < n; ++i) bh_copy_tile(cb, from + i, to + i);
}

static void g_pack_to(uint32_t cb, uint32_t first, uint32_t n) {
    bh_tile_regs_commit();
    bh_cb_reserve_back(cb, n);
    bh_tile_regs_wait();
    bh_reconfig_pack(cb);
    for (uint32_t i = 0; i < n; ++i) bh_pack_tile_at(first + i, cb, i);
    bh_tile_regs_release();
    bh_cb_push_back(cb, n);
}

// ================================================================================================
// 0. Optional Multi-Card All-Reduce (nn_sum.hpp / nn_sum_send.cpp when NN_PREFIX != 0)
// ================================================================================================
#if NN_PREFIX != 0
enum {
    GS_CARDS = NN_CARDS, GS_CORES = NN_LINE, GS_EACH = NN_EACH, GS_TILE = NN_TILE,
    GS_ADDED = NN_ADDED, GS_LINKS = NN_LINKS, GS_LANES = NN_LANES,
    GS_PLACES = NN_PLACES, GS_SEATS = NN_SEATS, GS_STEPS = NN_STEPS,
    GS_INPUTS = GS_STEPS == 2 ? 2 : GS_CARDS,
    GS_VALUE = NN_VALUE, GS_HEADER = NN_HEADER, GS_PACKET = NN_PACKET,
    GS_STAMP = BH_SUM_STAMP_BYTES, GS_WHOLE = 32 * GS_VALUE * GS_TILE,
    GS_SEAT = GS_HEADER + GS_PACKET, GS_FULL = 128, GS_END = GS_CORES % NN_WIDE
};
enum { GSARG_LINE, GSARG_AREA, GSARG_ROWS, GSARG_SUM, GSARG_CUTS };
enum { GSCB_PART = 0, GSCB_LINE = 1, GSCB_OUT = 2, GSCB_TWO = 3 };

BH_INLINE uint32_t gs_arg(uint32_t i) { return bh_get_common_arg_u32(i); }
BH_INLINE BH_L1_PTR gs_area(uint32_t i) { return bh_l1(gs_arg(GSARG_AREA)) + i; }

typedef struct {
    uint32_t rows, sent, bytes;
    uint32_t wide, together, across, share, size;
} gs_cut_t;

BH_INLINE gs_cut_t gs_make_cut(void) {
    gs_cut_t c;
    const uint32_t tbl = gs_arg(GSARG_ROWS);
    c.rows = tbl ? *bh_l1(tbl) : GS_TILE;
    c.sent = GS_TILE == 32u ? (c.rows > 16u ? 32u : 16u) : (c.rows ? c.rows : 1u);
    c.bytes = 32u * GS_VALUE * GS_EACH * c.sent;
    const uint32_t cut = gs_arg(GSARG_CUTS + (GS_TILE == 32u ? c.sent / 32u : c.sent - 1u));
    c.wide = cut & 0xFFu;
    c.together = (cut >> 8) & 0xFFu;
    c.across = (cut >> 16) & 0xFFu;
    c.share = cut >> 24;
    c.size = c.wide * c.bytes + GS_STAMP;
    return c;
}

BH_INLINE uint32_t gs_cut_in(const gs_cut_t *c, uint32_t y, uint32_t x) {
    const uint32_t left = (y < GS_CORES / NN_WIDE ? (uint32_t)NN_WIDE : (uint32_t)GS_END) - x;
    return left < c->wide ? left : c->wide;
}

BH_INLINE uint32_t gs_link(uint32_t y, uint32_t step) { return (y ^ step) & 1u; }
BH_INLINE uint32_t gs_partner(uint32_t link) { return *gs_area(BH_SUM_ME) ^ (1u << link); }
BH_INLINE uint32_t gs_wanted(uint32_t y, uint32_t step) {
    return GS_STEPS == 1u ? ((1u << GS_PLACES) - 1u) : (1u << *gs_area(BH_SUM_PLACE + gs_partner(gs_link(y, step))));
}

BH_INLINE uint32_t gs_parts_ptr(void) {
#ifdef NN_BESIDE
    if (bh_me() >= GS_ADDED) return gs_arg(NN_BESIDE) + *gs_area(BH_SUM_ME) * GS_EACH * GS_WHOLE;
#endif
    return (NN_LINE_IN != 0u) ? bh_cb_write_ptr(NN_LINE_IN) : gs_arg(GSARG_LINE);
}

BH_INLINE uint32_t gs_addr_packet(BH_L1_PTR to, uint32_t landing, const gs_cut_t *cut, uint32_t y, uint32_t x, uint32_t pieces) {
    const uint32_t first = y * NN_WIDE + x;
    uint32_t many = 0u;
    for (; many < pieces && y * NN_WIDE + x < GS_CORES; ++many) {
        const uint64_t there = bh_core_addr(y * NN_WIDE + x, landing);
        to[2u * many] = (uint32_t)there;
        to[2u * many + 1u] = (uint32_t)(there >> 32);
        x += cut->wide;
        if (x >= NN_WIDE) { x = 0u; ++y; }
    }
    to[8] = (cut->size << 16) | cut->size;
    to[9] = (0x55u << 24) | (many << 16) | cut->size;
    to[10] = ((many > 1u ? 4u : 0u) << 16) | (many * cut->size);
    const uint32_t last = y * NN_WIDE + x;
    return (last < GS_CORES ? last : (uint32_t)GS_CORES) - first;
}

BH_INLINE void gs_bring(uint32_t sum, const gs_cut_t *cut, uint32_t y, uint32_t x, uint32_t nth, uint32_t before, uint32_t step) {
    const uint32_t area = gs_arg(GSARG_AREA);
    uint32_t lane = 0u, piece = y * cut->across + nth;
    for (; piece >= cut->share; piece -= cut->share) ++lane;
    const uint32_t number = (piece * (cut->together == 3u ? 86u : (256u >> (cut->together / 2u)))) >> 8;
    const uint32_t part = piece - number * cut->together;
    const uint32_t at = bh_cb_write_ptr(GSCB_OUT) + number * GS_SEAT;
    const uint32_t rows = at + GS_HEADER + part * cut->size;
    const uint32_t line = gs_parts_ptr();
    const uint32_t size = GS_TILE == 32u && cut->sent < GS_TILE ? GS_WHOLE / 2u
                          : cut->sent == GS_TILE ? cut->bytes : 16u * GS_VALUE * cut->sent;
    const uint32_t first = GS_STEPS == 1u ? 0u : gs_link(y, step);
    const uint32_t behind = GS_STEPS == 1u ? (uint32_t)GS_LINKS : first + 1u;
    const uint32_t start = x - before, last = gs_cut_in(cut, y, start) - 1u;
    uint32_t count[GS_LINKS];
    if (before == last) bh_sum_stamp(area + 4u * BH_SUM_STAMP, sum);
    for (uint32_t l = first; l < behind; ++l) {
        const uint64_t there = bh_core_addr(*gs_area(BH_SUM_SENDERS + l * GS_LANES + lane), 0u);
        uint32_t from = line, to = rows + before * cut->bytes;
        const uint32_t end = to + cut->bytes;
        for (; to < end; to += size) {
            bh_noc_async_write(from, there + to, size);
            from += GS_TILE == 32u ? GS_WHOLE : GS_WHOLE / 2u;
        }
        count[l] = 1u;
        if (before == last)
            bh_noc_async_write(area + 4u * BH_SUM_STAMP, there + rows + cut->size - GS_STAMP, GS_STAMP);
        const uint32_t writer = (l - first < last) ? (l - first) : last;
        if (part || before != writer) continue;
        const uint32_t hdr_addr = area + 4u * (BH_SUM_HEADERS + 32u * ((GS_STEPS - 1u) * GS_LINKS + l));
        BH_L1_PTR h = bh_l1(hdr_addr);
        const uint32_t left = cut->share - piece, place = *gs_area(BH_SUM_WAY + 16u * l + 6u);
        const uint32_t landing = bh_sum_landing(area, sum, GS_PLACES, place, GS_PACKET, cut->size);
        const uint32_t givers = gs_addr_packet(h, landing, cut, y, start, left < cut->together ? left : cut->together);
        bh_settle(hdr_addr + 40u);
        bh_noc_async_write(hdr_addr, there + at, GS_HEADER);
        count[l] = GS_FULL + 1u - givers;
    }
    bh_noc_write_barrier();
    *gs_area(BH_SUM_LEFT) = 2u * sum + step;
    for (uint32_t l = first; l < behind; ++l)
        bh_tell(*gs_area(BH_SUM_SENDERS + l * GS_LANES + lane), area + 4u * (BH_SUM_READY + number), count[l]);
}

BH_INLINE void gs_pass_on(uint32_t sum, uint32_t size, uint32_t others, uint32_t wanted) {
    const uint32_t area = gs_arg(GSARG_AREA), self = bh_me();
    while (wanted) {
        bh_invalidate_l1();
        for (uint32_t p = 0; p < GS_PLACES; ++p) {
            if (!(wanted >> p & 1u)) continue;
            const uint32_t stamp = bh_sum_landing(area, sum, GS_PLACES, p, GS_PACKET, GS_STAMP);
            if (!bh_sum_here(stamp, sum)) continue;
            const uint32_t piece = bh_sum_landing(area, sum, GS_PLACES, p, GS_PACKET, size);
            bh_mcast_write(piece, bh_mcast_over(self, self + others, piece), size, others);
            wanted ^= 1u << p;
        }
    }
    bh_noc_write_barrier();
}

BH_INLINE void gs_move(void) {
    const uint32_t area = gs_arg(GSARG_AREA), sum = bh_sum_next(area, 0u), self = bh_me();
    if (self >= GS_CORES) return;
    const gs_cut_t cut = gs_make_cut();
    const uint32_t y = bh_logical_y(), x = bh_logical_x();
    uint32_t nth = 0u, before = x;
    for (; before >= cut.wide; before -= cut.wide) ++nth;
    for (uint32_t step = 0; step < GS_STEPS; ++step) {
        if (step) {
            bh_cb_wait_front(GSCB_TWO, 1u);
            bh_cb_pop_front(GSCB_TWO, 1u);
        }
        gs_bring(sum, &cut, y, x, nth, before, step);
        const uint32_t in_piece = gs_cut_in(&cut, y, x);
        if (!before && in_piece > 1u) gs_pass_on(sum, cut.size, in_piece - 1u, gs_wanted(y, step));
    }
#ifdef NN_BESIDE
    if (self >= GS_ADDED) {
        const uint32_t mine = *gs_area(BH_SUM_ME), bytes = 32u * GS_VALUE * cut.sent;
        for (uint32_t card = 0; card < GS_CARDS; ++card) {
            if (card == mine) continue;
            const uint32_t place = *gs_area(BH_SUM_PLACE + card);
            while (!bh_sum_here(bh_sum_landing(area, sum, GS_PLACES, place, GS_PACKET, GS_STAMP), sum)) {}
            for (uint32_t e = 0; e < GS_EACH; ++e) {
                const uint32_t from = bh_sum_landing(area, sum, GS_PLACES, place, GS_PACKET, cut.size) + before * cut.bytes + e * bytes;
                const uint32_t to = gs_arg(NN_BESIDE) + card * GS_EACH * GS_WHOLE + e * GS_WHOLE;
                if (GS_TILE == 8u) {
                    bh_noc_async_write(from, bh_core_addr(self, to), bytes / 2u);
                    bh_noc_async_write(from + bytes / 2u, bh_core_addr(self, to + GS_WHOLE / 2u), bytes / 2u);
                } else {
                    bh_noc_async_write(from, bh_core_addr(self, to), bytes);
                }
            }
        }
        bh_noc_write_barrier();
    }
#endif
    bh_noc_atomic_barrier();
}

BH_INLINE void gs_send(void) {
    const uint32_t area = gs_arg(GSARG_AREA), self = bh_me();
    bh_sum_next(area, 1u);
    uint32_t number = 0u;
    while (number < GS_LINKS * GS_LANES && *gs_area(BH_SUM_SENDERS + number) != self) ++number;
    if (number >= GS_LINKS * GS_LANES) return;

    // Host populates the 13-word bh_fabric_conn_t descriptor at the WAY channel slot address.
    const uint32_t desc_addr = *gs_area(BH_SUM_WAY + 16u * (number / GS_LANES) + 7u + number % GS_LANES);
    BH_L1_PTR w = bh_l1(desc_addr);
    bh_fabric_conn_t router = {
        .router_x = w[0], .router_y = w[1], .buffer = w[2], .num_slots = w[3], .slot_bytes = w[4],
        .handshake = w[5], .info = w[6], .cursor = w[7], .credit_stream = w[8],
        .read_counter = w[9], .teardown = w[10], .scratch = w[11], .header = w[12]
    };
    bh_fabric_open(&router);

    const gs_cut_t cut = gs_make_cut();
    const uint32_t line = (GS_CORES / NN_WIDE) * cut.across + (GS_END + cut.wide - 1u) / cut.wide;
    const uint32_t first = (number % GS_LANES) * cut.share;
    const uint32_t mine = first >= line ? 0u : (line - first < cut.share ? line - first : cut.share);
    const uint32_t out = bh_cb_write_ptr(GSCB_OUT);
    uint32_t left = (mine + cut.together - 1u) / cut.together;
    uint8_t packets[GS_SEATS];
    for (uint32_t n = 0; n < left; ++n) packets[n] = (uint8_t)n;

    for (uint32_t i = 0u; left;) {
        if (i >= left) { i = 0u; bh_invalidate_l1(); }
        const uint32_t n = packets[i], at = out + n * GS_SEAT;
        BH_L1_PTR ready = gs_area(BH_SUM_READY + n);
        if (*ready != GS_FULL) { ++i; continue; }
        *ready = 0u;
        packets[i] = packets[--left];
        const uint32_t total = GS_HEADER + (bh_l1(at)[10] & 0xFFFFu);
        while (!bh_fabric_free_slots(&router)) {}
        const uint64_t slot = bh_fabric_router_addr(&router, router.buffer + router.slot * router.slot_bytes);
        bh_noc_async_write(at, slot, total);
        bh_noc_async_write_inline_dw(
            bh_fabric_router_addr(&router, BH_STREAM_REG(router.credit_stream, BH_STREAM_SPACE_UPDATE)),
            0u - (1u << BH_STREAM_SPACE_INC_SHIFT));
        ++router.packets;
        if (++router.slot == router.num_slots) router.slot = 0u;
    }
    bh_fabric_close(&router);
    bh_noc_write_barrier();
}

BH_INLINE void gs_unpack_fetch(uint32_t from, uint32_t to) {
    if (bh_is_unpack()) {
        bh_tt(BH_TT_ZERO_ZW(BH_ADC_UNPACK_A | BH_ADC_UNPACK_B, 0xFu));
        bh_unpack_run_a(bh_tensix_addr(from));
    }
    if (bh_is_math()) {
        bh_math_dst(to);
        bh_mop_run();
        bh_tt(BH_TT_SETRWC(0u, 0u, 0u, BH_RWC_D));
    }
}

BH_INLINE void gs_add(void) {
    uint32_t sum = 0u;
    const uint32_t area = gs_arg(GSARG_AREA);
    if (bh_is_unpack()) sum = bh_sum_next(area, 2u);
    const uint32_t self = bh_me(), line = gs_arg(GSARG_LINE);
    if (self >= GS_CORES) return;
    const gs_cut_t cut = gs_make_cut();
    const uint32_t before = self % NN_WIDE % cut.wide * cut.bytes, mine = *gs_area(BH_SUM_ME);
    for (uint32_t step = 0u; step < GS_STEPS; ++step) {
        const uint32_t other = GS_STEPS == 1u ? 0u : gs_partner(gs_link(self / NN_WIDE, step));
        if (GS_STEPS == 2u && bh_is_unpack()) {
            const uint32_t place = *gs_area(BH_SUM_PLACE + other);
            const uint32_t stamp = bh_sum_landing(area, sum, GS_PLACES, place, GS_PACKET, GS_STAMP);
            while (*gs_area(BH_SUM_LEFT) != 2u * sum + step || !bh_sum_here(stamp, sum)) {}
        }
        for (uint32_t e = 0u; e < GS_EACH; ++e) {
            bh_tile_regs_acquire();
            for (uint32_t turn = 0u; turn < GS_INPUTS; ++turn) {
                const uint32_t i = GS_STEPS == 1u ? (turn ^ mine) : turn;
                const uint32_t card = GS_STEPS == 1u ? i : (i ? (other | mine) : (other & mine));
                const bool ours = card == mine;
                uint32_t from = line + e * GS_WHOLE;
                if (!ours) {
                    const uint32_t place = *gs_area(BH_SUM_PLACE + card);
                    if (GS_STEPS == 1u && !e && bh_is_unpack()) {
                        const uint32_t stamp = bh_sum_landing(area, sum, GS_PLACES, place, GS_PACKET, GS_STAMP);
                        while (*gs_area(BH_SUM_LEFT) != 2u * sum + step || !bh_sum_here(stamp, sum)) {}
                    }
                    from = bh_sum_landing(area, sum, GS_PLACES, place, GS_PACKET, cut.size) + before + e * 32u * GS_VALUE * cut.sent;
                }
                if (GS_TILE == 8u) {
                    gs_unpack_fetch(from, 2u * i);
                    gs_unpack_fetch(from + (ours ? GS_WHOLE / 2u : 16u * GS_VALUE * cut.sent), 2u * i + 1u);
                } else {
                    gs_unpack_fetch(from, i);
                }
            }
            if (bh_is_math()) {
                g_sfpu_begin(0u);
                for (uint32_t g = 0u; g < GS_TILE / 4u; ++g) {
                    const int32_t there = (int32_t)cut.rows - (int32_t)(4u * g);
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const uint32_t right = k / 2u, odd = k % 2u;
                        const uint32_t to = GS_TILE == 8u ? (4u * right + 2u * g + odd) : (16u * (g / 4u) + 8u * right + 2u * (g % 4u) + odd);
                        if (there > 0) {
                            const uint32_t v0 = GS_TILE == 8u ? (32u * right + 2u * g + odd) : to;
                            g_sfp_load(0u, 2u * v0);
                            for (uint32_t c = 1u; c < GS_INPUTS; ++c) {
                                const uint32_t vc = GS_TILE == 8u ? (32u * (2u * c + right) + 2u * g + odd) : (32u * c + to);
                                g_sfp_load(1u, 2u * vc);
                                g_sfp_add(0u, 1u, 0u);
                            }
                            if (there < 4) {
                                bh_sfp_set(1u, (uint32_t)(-(int32_t)(16u * (uint32_t)there)));
                                bh_sfp(BH_OPC_SFPIADD, 0u, G_LREG_LANE, 1u, 4u);
                                bh_sfp_if(1u, 4u);  // vConstTileId >= 16 * there
                                bh_sfp_mov(BH_L_ZERO, 0u);
                                bh_sfp_endif();
                            }
                        } else {
                            bh_sfp_mov(BH_L_ZERO, 0u);
                        }
                        g_sfp_store(0u, 2u * to);
                    }
                }
                g_sfpu_end();
            }
            bh_tile_regs_commit();
            bh_tile_regs_wait();
            if (bh_is_pack()) bh_pack_run(0u, gs_arg(GSARG_SUM) + e * 64u * GS_TILE);
            bh_tile_regs_release();
        }
        if (step + 1u < GS_STEPS) {
            bh_cb_reserve_back(GSCB_TWO, 1u);
            bh_cb_push_back(GSCB_TWO, 1u);
        }
    }
}
#endif

// ================================================================================================
// 1. Gated Residual Mixing (nn_gated*.cpp/.hpp -> nn_gated_io_main, nn_gated_compute_main)
// ================================================================================================
enum {
    G_STREAMS = 4,
    G_ROWS = NN_ROWS,
    G_PARTS = NN_PARTS,
    G_RANK = NN_RANK,
    G_TEAMS = G_PARTS / G_STREAMS,
    G_BATCH = G_RANK / 2,
    G_BLOCKS = G_ROWS > 16 ? 2 : 1,
    G_BLOCK = 256,
    G_MESSAGES = G_PARTS * G_BLOCK / 4096,
    G_PAGE = 8,
    G_PAGES = G_STREAMS * G_RANK / G_PAGE,
    G_STAMP = 64,
    G_GROUPS = NN_GROUPS,
    G_ARGUMENTS = NN_PREFIX + 2 + 2 * G_PAGES
};

_Static_assert(G_PARTS % G_STREAMS == 0 && G_RANK % 2 == 0, "invalid gated parts/rank");
_Static_assert(G_MESSAGES == 1 || G_MESSAGES % 2 == 0, "invalid gated message count");
_Static_assert(G_GROUPS * 4 == G_ROWS || (G_GROUPS == 1 && G_ROWS == 8), "invalid gated groups");

enum {
    GCB_DOWN = 4, GCB_UP = 5, GCB_SEND = 6, GCB_RECEIVED = 7,
    GCB_FACTORS = 8, GCB_MIX = 9, GCB_TAKE = 10, GCB_TEAM = 11,
    GCB_TEAMS = 12, GCB_SQUARES_IN = 13, GCB_TAKES_IN = 14, GCB_FOUR = 15,
    GCB_KEPT = 16, GCB_SQUARES = 17, GCB_NORMED = 18, GCB_PART = 20, GCB_LINE = 21,
    GCB_SUM = 22, GCB_COLUMN = 23, GCB_TAKES = 24, GCB_FACTORS_OUT = 25, GCB_TAKE_OUT = 26,
    GCB_STATE = 27, GCB_SCALE = 28, GCB_INJECT = 29, GCB_UPDATE = 30
};

enum { G_ROOT = G_PARTS, G_FIRST_COLUMN = G_PARTS + 1, G_FIRST_SUM = G_FIRST_COLUMN + G_RANK };
enum { GTBL_COUNT = 0, GTBL_PAGES = 4, GTBL_HERE = 12 };
enum { GSEM_SQUARES = 0, GSEM_TAKES = 1 };

BH_INLINE BH_L1_PTR g_table(uint32_t i) {
    return bh_l1(bh_get_common_arg_u32(NN_PREFIX)) + i;
}

static uint32_t g_next(uint32_t processor) {
    const uint32_t n = *g_table(GTBL_COUNT + processor) + 1u;
    *g_table(GTBL_COUNT + processor) = n;
    return n;
}

BH_INLINE void g_count_sum(void) {
#if NN_PREFIX != 0
    bh_sum_next(gs_arg(GSARG_AREA), 0u);
    bh_sum_next(gs_arg(GSARG_AREA), 1u);
    bh_sum_next(gs_arg(GSARG_AREA), 2u);
#endif
}

BH_INLINE uint32_t g_room(uint32_t cb) { return bh_cb_page_bytes(cb) + G_STAMP; }
BH_INLINE uint32_t g_together(uint32_t cb) { return 16384u / g_room(cb); }

static void g_sign(uint32_t cb, uint32_t i, uint32_t n, uint32_t number) {
    const uint32_t rm = g_room(cb), sz = bh_cb_page_bytes(cb), base = bh_cb_write_ptr(cb);
    for (; i < n; ++i) {
        const uint32_t addr = base + i * rm + sz;
        bh_sum_stamp(addr, number);
    }
}

static bool g_here(uint32_t cb, uint32_t i, uint32_t number) {
    const uint32_t addr = bh_cb_write_ptr(cb) + i * g_room(cb) + bh_cb_page_bytes(cb);
    return bh_sum_here(addr, number);
}

BH_INLINE uint32_t g_count(uint32_t cb, uint32_t i, uint32_t n, uint32_t number) {
    bh_invalidate_l1();
    while (i < n && g_here(cb, i, number)) ++i;
    return i;
}

BH_INLINE bool g_cast(uint32_t cb, uint32_t n, uint32_t number) {
    bh_invalidate_l1();
    const uint32_t tg = g_together(cb);
    for (uint32_t i = 0u; i < n; i += tg) {
        const uint32_t idx = (n - i < tg ? n : i + tg) - 1u;
        if (!g_here(cb, idx, number)) return false;
    }
    return true;
}

static void g_give(uint32_t from, uint32_t core, uint32_t cb, uint32_t i) {
    const uint32_t rm = g_room(cb);
    bh_noc_async_write(from, bh_core_addr(core, bh_cb_write_ptr(cb) + i * rm), rm);
}

static void g_exchange(uint32_t c, uint32_t first, uint32_t last) {
    const uint32_t from = bh_cb_read_ptr(GCB_SEND), team = (c / G_STREAMS) * G_STREAMS;
    const uint32_t rm = g_room(GCB_SEND);
    for (uint32_t s = first; s < last; ++s) g_give(from + s * rm, team + s, GCB_RECEIVED, c - team);
}

static void g_share(uint32_t c, uint32_t first) {
    const uint32_t from = bh_cb_read_ptr(GCB_PART), rm = g_room(GCB_PART);
    for (uint32_t j = first; j < first + G_RANK / 2u; ++j)
        g_give(from + j * rm, G_FIRST_SUM + j * G_STREAMS + (c % G_STREAMS), GCB_TEAM, c / G_STREAMS);
}

typedef struct {
    uint32_t number, start, asked, come, mine;
#if NN_RING != 0
    bh_ring_blocks_t blocks;
#endif
} g_weights_t;

static void g_weights_init(g_weights_t *w, uint32_t number) {
    w->number = number;
    w->start = bh_clock();
    w->asked = 0u;
    w->come = 0u;
#if NN_RING != 0
    w->mine = 2u * G_PAGES + NN_MORE;
    bh_ring_begin(&w->blocks, NN_RING, NN_BLOCK, 192u, w->mine, NN_COMMONS - 5u);
#else
    w->mine = (*g_table(GTBL_PAGES) >> 31) == bh_noc_index() ? 2u * G_PAGES : 0u;
    if (w->mine) {
        g_set_read_vc((*g_table(GTBL_PAGES) >> 28) & 3u);
        const uint32_t bytes = G_PAGE * bh_cb_page_bytes(GCB_DOWN);
        const uint32_t at = *g_table(GTBL_PAGES) & 0x0FFFFFFFu;
        const bh_dram_accessor_t dram = bh_dram_init(bh_get_common_arg_u32(NN_PREFIX + 1u), bytes);
        bh_noc_read_set_trid(1u);
        bh_dram_read_page(&dram, at, bh_cb_write_ptr(GCB_DOWN));
        if (++w->asked >= w->mine) {
            g_set_read_vc(BH_NOC_VC_UNICAST);
            bh_noc_read_set_trid(0u);
        }
    }
#endif
}

static bool g_weights_look(g_weights_t *w) {
#if NN_RING != 0
    if (w->come < w->mine && bh_ring_next(&w->blocks)) {
        if (w->come < 2u * G_PAGES) {
            *g_table(GTBL_HERE + w->come) = w->number;
            bh_mark(9u + w->come / G_PAGES);
        }
        ++w->come;
    }
    return w->come < w->mine;
#else
    if (w->asked < w->mine && (bh_clock() - w->start) >= bh_get_common_arg_u32(NN_PREFIX + 2u + w->asked)) {
        const uint32_t p = w->asked;
        const uint32_t cb = p < G_PAGES ? GCB_DOWN : GCB_UP;
        const uint32_t bytes = G_PAGE * bh_cb_page_bytes(cb);
        const uint32_t at = *g_table(GTBL_PAGES + p) & 0x0FFFFFFFu;
        const bh_dram_accessor_t dram = bh_dram_init(bh_get_common_arg_u32(NN_PREFIX + 1u), bytes);
        bh_noc_read_set_trid(1u + p);
        bh_dram_read_page(&dram, at, bh_cb_write_ptr(cb) + (p % G_PAGES) * bytes);
        if (++w->asked >= w->mine) {
            g_set_read_vc(BH_NOC_VC_UNICAST);
            bh_noc_read_set_trid(0u);
        }
    }
    if (w->come < w->asked && g_read_came(1u + w->come)) {
        *g_table(GTBL_HERE + w->come) = w->number;
        bh_mark(9u + w->come / G_PAGES);
        ++w->come;
    }
    return w->come < w->mine;
#endif
}

static void g_io_mover(void) {
#if NN_ROLE == 0
    bh_mark(0u);
    const uint32_t c = bh_me(), place = c % G_STREAMS, first = (c / G_STREAMS % 2u) * (G_RANK / 2u);
    if (NN_UPDATE != 2u) bh_cb_push_back(GCB_STATE, G_STREAMS + 1u);
#if NN_PREFIX == 0
    if (NN_UPDATE != 0u) bh_cb_push_back(GCB_UPDATE, 1u);
#endif
#if NN_READ != 0
    const uint32_t number = g_next(0u);
    g_weights_t weights;
    g_weights_init(&weights, number);
#if NN_PREFIX != 0
    gs_move();
    bh_mark(2u);
#endif
    g_sign(GCB_SEND, place, G_STREAMS, number);
    g_sign(GCB_PART, first, first + G_RANK / 2u, number);

    while (bh_cb_pages_available(GCB_SQUARES) < 1u) g_weights_look(&weights);
    const uint32_t squares = bh_cb_read_ptr(GCB_SQUARES);
    bh_mark(1u);
    for (uint32_t b = 0u; b < G_BLOCKS; ++b)
        bh_noc_async_write(squares + b * G_BLOCK,
                           bh_core_addr(G_ROOT, bh_cb_write_ptr(GCB_SQUARES_IN) + (b * G_PARTS + c) * G_BLOCK), G_BLOCK);

    while (bh_cb_pages_available(GCB_SEND) < G_STREAMS) g_weights_look(&weights);
    g_exchange(c, place, G_STREAMS);
    while (bh_noc_status(bh_noc_index(), BH_NIU_NONPOSTED_WR_SENT) != bh_noc_counts[bh_noc_index()].writes_sent)
        g_weights_look(&weights);
    bh_invalidate_l1();
    bh_tell(G_ROOT, bh_semaphore_addr(GSEM_SQUARES), 1u);
    bh_mark(5u);

    while (bh_cb_pages_available(GCB_PART) < G_RANK) g_weights_look(&weights);
    bh_mark(4u);
    g_share(c, first);
#if NN_RING != 0
    bh_ring_done(&weights.blocks, G_PAGES);
#endif
    while (!g_cast(GCB_FACTORS, 1u, number)) g_weights_look(&weights);
    const uint32_t state_tile = bh_cb_page_bytes(GCB_FACTORS);
    if (!(NN_INJECTS != 0u)) {
        bh_noc_async_write(
            bh_cb_write_ptr(GCB_FACTORS),
            bh_noc_worker_addr(bh_logical_x(), bh_logical_y(),
                               bh_get_common_arg_u32(G_ARGUMENTS) + G_STREAMS * (G_ROWS == 16u ? 2u : 1u) * state_tile),
            state_tile);
    }
    bh_cb_push_back(GCB_FACTORS, 1u);
    bh_mark(3u);

    uint32_t columns = 0u;
    bool take = (NN_INJECTS != 0u), takes = (NN_INJECTS != 0u), told = !(NN_INJECTS != 0u);
    while (columns < G_RANK || take || takes) {
        g_weights_look(&weights);
        if (columns < G_RANK && g_cast(GCB_MIX, G_BATCH, number)) {
            bh_cb_push_back(GCB_MIX, G_BATCH);
            columns += G_BATCH;
            bh_mark(7u);
        }
        if (takes && told &&
            bh_noc_status(bh_noc_index(), BH_NIU_NONPOSTED_WR_SENT) == bh_noc_counts[bh_noc_index()].writes_sent) {
            bh_invalidate_l1();
            bh_tell(G_ROOT, bh_semaphore_addr(GSEM_TAKES), 1u);
            takes = false;
        }
        if (!told && bh_cb_pages_available(GCB_TAKES) >= 1u) {
            const uint32_t takes_ptr = bh_cb_read_ptr(GCB_TAKES);
            for (uint32_t b = 0u; b < G_BLOCKS; ++b)
                bh_noc_async_write(takes_ptr + b * G_BLOCK,
                                   bh_core_addr(G_ROOT, bh_cb_write_ptr(GCB_TAKES_IN) + (b * G_PARTS + c) * G_BLOCK),
                                   G_BLOCK);
            told = true;
            bh_mark(6u);
        }
        if (take && g_cast(GCB_TAKE, 1u, number)) {
            const uint32_t tbytes = bh_cb_page_bytes(GCB_TAKE);
            bh_noc_async_write(
                bh_cb_write_ptr(GCB_TAKE),
                bh_noc_worker_addr(bh_logical_x(), bh_logical_y(),
                                   bh_get_common_arg_u32(G_ARGUMENTS) + G_STREAMS * (G_ROWS == 16u ? 2u : 1u) * tbytes),
                tbytes);
            take = false;
        }
    }
    while (g_weights_look(&weights)) {}
#if NN_RING != 0
    while (bh_cb_pages_available(GCB_LINE) < 1u) {}
    bh_ring_done(&weights.blocks, weights.mine - G_PAGES);
#endif
    bh_noc_write_barrier();
    bh_noc_atomic_barrier();
    bh_mark(8u);
#endif
#elif NN_ROLE == 4
    g_count_sum();
#elif NN_ROLE == 1
    bh_mark(0u);
    g_count_sum();
    const uint32_t last = bh_get_common_arg_u32(G_ARGUMENTS + 1u), number = g_next(0u);
    g_sign(GCB_FACTORS_OUT, 0u, 1u, number);
    g_sign(GCB_TAKE_OUT, 0u, 1u, number);
    uint32_t columns = 0u, sent = 0u;
    bool squares = true, factors = true, takes = (NN_INJECTS != 0u), take = (NN_INJECTS != 0u);
    while (factors || sent < G_RANK || take) {
        bh_invalidate_l1();
        if (squares && *bh_l1(bh_semaphore_addr(GSEM_SQUARES)) == G_PARTS) {
            bh_cb_push_back(GCB_SQUARES_IN, G_BLOCKS * G_MESSAGES);
            squares = false;
            bh_mark(11u);
        }
        if (factors && bh_cb_pages_available(GCB_FACTORS_OUT) >= 1u) {
            const uint32_t rm = g_room(GCB_FACTORS), most = g_together(GCB_FACTORS) * rm;
            const uint32_t from = bh_cb_read_ptr(GCB_FACTORS_OUT), to = bh_cb_write_ptr(GCB_FACTORS);
            for (uint32_t at = 0u, all = rm; at < all; at += most)
                bh_mcast_write(from + at, bh_mcast_over(0u, last, to + at), all - at < most ? all - at : most,
                               bh_mcast_count(0u, last) - 1u);
            factors = false;
            bh_mark(12u);
        }
        if (sent < G_RANK && (columns = g_count(GCB_MIX, columns, sent + G_BATCH, number)) == sent + G_BATCH) {
            const uint32_t rm = g_room(GCB_MIX), most = g_together(GCB_MIX) * rm;
            const uint32_t off = sent * rm, from = bh_cb_write_ptr(GCB_MIX) + off, to = bh_cb_write_ptr(GCB_MIX) + off;
            for (uint32_t at = 0u, all = G_BATCH * rm; at < all; at += most)
                bh_mcast_write(from + at, bh_mcast_over(0u, last, to + at), all - at < most ? all - at : most,
                               bh_mcast_count(0u, last) - 1u);
            sent += G_BATCH;
            bh_mark(13u);
        }
        if (takes && *bh_l1(bh_semaphore_addr(GSEM_TAKES)) == G_PARTS) {
            bh_cb_push_back(GCB_TAKES_IN, G_BLOCKS * G_MESSAGES);
            takes = false;
        }
        if (take && bh_cb_pages_available(GCB_TAKE_OUT) >= 1u) {
            const uint32_t rm = g_room(GCB_TAKE), most = g_together(GCB_TAKE) * rm;
            const uint32_t from = bh_cb_read_ptr(GCB_TAKE_OUT), to = bh_cb_write_ptr(GCB_TAKE);
            for (uint32_t at = 0u, all = rm; at < all; at += most)
                bh_mcast_write(from + at, bh_mcast_over(0u, last, to + at), all - at < most ? all - at : most,
                               bh_mcast_count(0u, last) - 1u);
            take = false;
            bh_mark(14u);
        }
    }
    bh_noc_write_barrier();
#elif NN_ROLE == 2
    bh_mark(0u);
    g_count_sum();
    const uint32_t number = g_next(0u);
    g_sign(GCB_COLUMN, 0u, 1u, number);
    while (!g_cast(GCB_FACTORS, 1u, number)) {}
    bh_cb_push_back(GCB_FACTORS, 1u);
    for (uint32_t s = 0u; s < G_STREAMS;) {
        s = g_count(GCB_TEAMS, s, G_STREAMS, number);
        if (s > 0u) bh_mark(15u);
    }
    bh_cb_wait_front(GCB_COLUMN, 1u);
    g_give(bh_cb_read_ptr(GCB_COLUMN), G_ROOT, GCB_MIX, bh_me() - G_FIRST_COLUMN);
    bh_mark(15u);
    bh_noc_write_barrier();
#else
    bh_mark(0u);
    g_count_sum();
    const uint32_t number = g_next(0u), j = bh_me() - G_FIRST_SUM;
    g_sign(GCB_SUM, 0u, 1u, number);
    bh_cb_wait_front(GCB_SUM, 1u);
    bh_mark(2u);
    g_give(bh_cb_read_ptr(GCB_SUM), G_FIRST_COLUMN + j / G_STREAMS, GCB_TEAMS, j % G_STREAMS);
    bh_noc_write_barrier();
#endif
}

static void g_io_weights(void) {
    bh_mark(0u);
    const uint32_t first = 15u;
    const uint32_t c = bh_me(), place = c % G_STREAMS, off = (1u - c / G_STREAMS % 2u) * (G_RANK / 2u);
    const uint32_t number = g_next(1u);
    const bh_dram_accessor_t dram = bh_dram_init(bh_get_common_arg_u32(G_ARGUMENTS), 1536u);
    const uint64_t small = bh_dram_noc_addr(&dram, c, 0u);
    const uint32_t scale = bh_cb_write_ptr(GCB_SCALE), inject = bh_cb_write_ptr(GCB_INJECT);
    bh_noc_read_set_trid(first);
    bh_noc_async_read(small, scale, 256u);
    bh_noc_async_read(small + 256u, scale + 1024u, 256u);
    bh_noc_async_read(small + 512u, inject, 512u);
    bh_noc_async_read(small + 1024u, inject + 1024u, 512u);
    bh_noc_read_set_trid(0u);
#if NN_RING == 0
    g_weights_t weights;
    g_weights_init(&weights, number);
#endif
#if NN_PREFIX != 0
    gs_send();
    bh_mark(3u);
#endif
    g_sign(GCB_SEND, 0u, place, number);
    g_sign(GCB_PART, off, off + G_RANK / 2u, number);
    bool more = true, waiting = true, sends = (place != 0u), shares = true;
    while (more || waiting || sends || shares) {
#if NN_RING != 0
        more = false;
#else
        more = g_weights_look(&weights);
#endif
        if (sends && bh_cb_pages_available(GCB_SEND) >= G_STREAMS) {
            g_exchange(c, 0u, place);
            sends = false;
        }
        if (shares && bh_cb_pages_available(GCB_PART) >= G_RANK) {
            g_share(c, off);
            shares = false;
        }
        if (waiting && g_read_came(first)) {
            bh_cb_push_back(GCB_SCALE, 1u);
            bh_cb_push_back(GCB_INJECT, 1u);
            waiting = false;
            bh_mark(1u);
        }
    }
    bh_noc_write_barrier();
}

void nn_gated_io_main(uint32_t risc) {
    bh_mover_init(risc);
    if (risc == BH_RISC_BRISC) g_io_mover();
    else g_io_weights();
}

// ---- nn_gated_compute_main ----
enum { G_LOST = 0x3F80B780u };  // 1.0056f (approximated cleanly via bh_f32_to_u32 in runtime)

BH_INLINE uint32_t g_of_message(uint32_t b, uint32_t odd) { return 2u * b + odd; }
BH_INLINE uint32_t g_of_quad(uint32_t s, uint32_t g) { return g_at(s / 2u, g, s % 2u); }
BH_INLINE uint32_t g_stream_vec(uint32_t s, uint32_t g, uint32_t k) {
    return G_ROWS == 8u ? (8u * s + 4u * (k / 2u) + 2u * g + (k % 2u)) : g_at(k / 2u, g, k % 2u);
}

static void g_math_write_one(uint32_t s) {
    const uint32_t src_tile = G_ROWS == 8u ? 3u : s;
    for (uint32_t g = 0u; g < G_GROUPS; ++g) {
        const uint32_t t_vec = G_ROWS == 8u ? (24u + 4u * (s / 2u) + 2u * g + (s % 2u)) : g_of_quad(s, g);
        g_sfp_load(2u, g_row(5u, t_vec));
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t dst_vec = g_at(k / 2u, g, k % 2u);
            const uint32_t sv = g_stream_vec(s, g, k);
            g_sfp_load(0u, g_row(src_tile, sv));
            if (NN_UPDATE == 1u) {
                g_sfp_load(1u, g_row(4u, dst_vec));
                bh_sfp_mad(1u, 2u, 0u, 0u, 0u);
            }
            g_sfp_store(0u, g_row(s, dst_vec));
            if (G_GROUPS == 1u) g_sfp_store(BH_L_ZERO, g_row(s, dst_vec + 2u));
        }
    }
}

static void g_math_set(void) {
    if (!bh_is_math()) return;
    g_sfpu_begin(0u);
    for (uint32_t i = 0u; i < 4u * G_GROUPS; ++i) {
        const uint32_t k = g_at(i % 4u / 2u, i / 4u, i % 2u);
        g_sfp_load(0u, g_row(4u, k));
        for (uint32_t s = 0u; s < G_STREAMS; ++s) {
            g_sfp_store(0u, g_row(s, k));
            if (G_GROUPS == 1u) g_sfp_store(BH_L_ZERO, g_row(s, k + 2u));
        }
    }
    g_sfpu_end();
}

// Accumulates squared row across 4 cols into L[out] with pairwise row shuffle into `all`.
static void g_math_place(uint32_t dst_all, uint32_t x, uint32_t g) {
    g_sfp_turned(x, 3u, 4u);
    g_sfp_add(x, 3u, x);
    g_sfp_turned(x, 3u, 2u);
    g_sfp_add(x, 3u, x);
    if (g % 4u == 0u) bh_sfp_mov(x, dst_all);
    else {
        bh_sfp_set(3u, 12u);
        bh_sfp_mov(G_LREG_LANE, 4u);
        g_sfp_and(3u, 4u);
        bh_sfp(BH_OPC_SFPIADD, (uint32_t)(-(int32_t)(4u * (g % 4u))) & 0xFFFu, 4u, 4u, 5u);
        bh_sfp_if(4u, BH_SFP_IF_ZERO);
        bh_sfp_mov(x, dst_all);
        bh_sfp_endif();
    }
}

BH_INLINE void g_math_squares_of(uint32_t all_reg, uint32_t odd, uint32_t g) {
    uint32_t s = odd;
    g_sfp_load(0u, g_row(s, g_at(0u, g, 0u)));
    g_sfp_mul(0u, 0u, 1u);
    for (uint32_t k = 1u; k < 4u; ++k) {
        g_sfp_load(0u, g_row(s, g_at(k / 2u, g, k % 2u)));
        bh_sfp_mad(0u, 0u, 1u, 1u, 0u);
    }
    g_sfp_turned(1u, 3u, 1u);
    g_sfp_add(1u, 3u, 1u);

    s = odd + 2u;
    g_sfp_load(0u, g_row(s, g_at(0u, g, 0u)));
    g_sfp_mul(0u, 0u, 2u);
    for (uint32_t k = 1u; k < 4u; ++k) {
        g_sfp_load(0u, g_row(s, g_at(k / 2u, g, k % 2u)));
        bh_sfp_mad(0u, 0u, 2u, 2u, 0u);
    }
    g_sfp_turned(2u, 3u, 1u);
    g_sfp_add(2u, 3u, 2u);

    bh_sfp_set(3u, 2u);
    bh_sfp_mov(G_LREG_LANE, 4u);
    g_sfp_and(3u, 4u);
    bh_sfp_if(4u, BH_SFP_IF_NONZERO);
    bh_sfp_mov(2u, 1u);
    bh_sfp_endif();
    g_math_place(all_reg, 1u, g);
}

BH_INLINE void g_math_squares(void) {
    if (!bh_is_math()) return;
    g_sfpu_begin(0u);
    for (uint32_t b = 0u; b < G_BLOCKS; ++b) {
        for (uint32_t odd = 0u; odd < 2u; ++odd) {
            g_math_squares_of(5u, odd, 4u * b);
            if (G_GROUPS > 1u) g_math_squares_of(5u, odd, 4u * b + 1u);
            if (G_GROUPS > 2u) {
                g_math_squares_of(5u, odd, 4u * b + 2u);
                g_math_squares_of(5u, odd, 4u * b + 3u);
            }
            g_sfp_store(5u, g_row(6u, g_of_message(b, odd)));
        }
    }
    g_sfpu_end();
}

BH_INLINE void g_math_norm(void) {
    if (!bh_is_math()) return;
    g_sfpu_begin(0u);
    bh_sfp_set(2u, bh_f32_to_u32(1.0056f));
    for (uint32_t s = 0u; s < G_STREAMS; ++s) {
        const uint32_t src_tile = G_ROWS == 8u ? 3u : s;
        for (uint32_t g = 0u; g < G_GROUPS; ++g) {
            g_sfp_load(1u, g_row(4u, g_of_quad(s, g)));
            g_sfp_mul(1u, 2u, 1u);
            for (uint32_t k = 0u; k < 4u; ++k) {
                g_sfp_load(0u, g_row(src_tile, g_stream_vec(s, g, k)));
                g_sfp_mul(0u, 1u, 0u);
                g_sfp_store(0u, g_row(s, g_at(k / 2u, g, k % 2u)));
            }
        }
    }
    g_sfpu_end();
}

BH_INLINE void g_math_takes_of(uint32_t all_reg, uint32_t odd, uint32_t g) {
    g_sfp_load(1u, g_row(0u, g_at(0u, g, odd)));
    bh_sfp_set(2u, 12u);
    for (uint32_t s = 1u; s < G_STREAMS; ++s) {
        bh_sfp_mov(G_LREG_LANE, 3u);
        g_sfp_and(2u, 3u);
        bh_sfp(BH_OPC_SFPIADD, (uint32_t)(-(int32_t)(4u * s)) & 0xFFFu, 3u, 3u, 5u);
        bh_sfp_if(3u, BH_SFP_IF_ZERO);
        g_sfp_load(1u, g_row(s, g_at(0u, g, odd)));
        bh_sfp_endif();
    }
    g_math_place(all_reg, 1u, g);
}

BH_INLINE void g_math_takes(void) {
    if (!bh_is_math()) return;
    g_sfpu_begin(0u);
    for (uint32_t b = 0u; b < G_BLOCKS; ++b) {
        g_math_takes_of(5u, 0u, 4u * b);
        if (G_GROUPS > 1u) g_math_takes_of(5u, 0u, 4u * b + 1u);
        if (G_GROUPS > 2u) {
            g_math_takes_of(5u, 0u, 4u * b + 2u);
            g_math_takes_of(5u, 0u, 4u * b + 3u);
        }
        g_math_takes_of(6u, 1u, 4u * b);
        if (G_GROUPS > 1u) g_math_takes_of(6u, 1u, 4u * b + 1u);
        if (G_GROUPS > 2u) {
            g_math_takes_of(6u, 1u, 4u * b + 2u);
            g_math_takes_of(6u, 1u, 4u * b + 3u);
        }
        g_sfp_store(5u, g_row(0u, g_of_message(b, 0u)));
        g_sfp_store(6u, g_row(0u, g_of_message(b, 1u)));
    }
    g_sfpu_end();
}

BH_INLINE void g_math_scale(void) {
    if (!bh_is_math()) return;
    g_sfpu_begin(0u);
    for (uint32_t right = 0u; right < 2u; ++right) {
        g_sfp_load(0u, g_row(5u, g_at(right, 0u, 0u)));
        bh_sfp_mov(0u, 1u); bh_sfp_mov(0u, 2u); bh_sfp_mov(0u, 3u);
        g_sfp_load(4u, g_row(5u, g_at(right, 0u, 1u)));
        bh_sfp_mov(4u, 5u); bh_sfp_mov(4u, 6u); bh_sfp_mov(4u, 7u);
        g_sfp_transp();
        for (uint32_t s = 0u; s < G_STREAMS; ++s) {
            g_sfp_store(s, g_row(5u, g_at(right, s, 0u)));
            g_sfp_store(4u + s, g_row(5u, g_at(right, s, 1u)));
        }
    }
    for (uint32_t s = 0u; s < G_STREAMS; ++s) {
        const uint32_t src_tile = G_ROWS == 8u ? 3u : s;
        g_sfp_load(1u, g_row(5u, g_at(0u, s, 0u)));
        g_sfp_load(2u, g_row(5u, g_at(0u, s, 1u)));
        g_sfp_load(3u, g_row(5u, g_at(1u, s, 0u)));
        g_sfp_load(4u, g_row(5u, g_at(1u, s, 1u)));
        for (uint32_t g = 0u; g < G_GROUPS; ++g) {
            g_sfp_load(5u, g_row(4u, g_of_quad(s, g)));
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t dst_v = g_at(k / 2u, g, k % 2u);
                const uint32_t src_v = g_stream_vec(s, g, k);
                g_sfp_load(0u, g_row(src_tile, src_v));
                g_sfp_mul(5u, 1u + k, 6u);
                g_sfp_mul(0u, 6u, 0u);
                g_sfp_store(0u, g_row(s, dst_v));
            }
        }
    }
    // Clear tiles 4..7 zero flags on rows for the upcoming FPU matmul.
    for (uint32_t g = 0u; g < G_ROWS / 4u; ++g) {
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t vec = g_at(k / 2u, g, k % 2u);
            for (uint32_t t = 4u; t < 8u; ++t) g_sfp_store(BH_L_ZERO, g_row(t, vec));
        }
    }
    g_sfpu_end();
    bh_tt(BH_TT_STALLWAIT(BH_STALL_MATH, BH_WAIT_SFPU));
}

BH_INLINE void g_math_mix(void) {
    if (!bh_is_math()) return;
    g_sfpu_begin(0u);
    const uint32_t c0 = bh_f32_to_u32(0.02874755859375f);
    const uint32_t c1 = bh_f32_to_u32(-0.09124755859375f);
    const uint32_t c2 = bh_f32_to_u32(0.266357421875f);
    const uint32_t c3 = bh_f32_to_u32(0.137451171875f);
    const uint32_t c4 = bh_f32_to_u32(0.52001953125f);
    for (uint32_t i = 0u; i < 2u * G_GROUPS; ++i) {
        const uint32_t g = i / 2u, r = i % 2u;
        const uint32_t vec0 = (r ? 8u : 0u) + 2u * g;
        for (uint32_t odd = 0u; odd < 2u; ++odd) {
            const uint32_t vec = vec0 + odd;
            for (uint32_t s = 0u; s < G_STREAMS; ++s) {
                g_sfp_load(0u, g_row(4u + s, vec));
                g_sfp_load(1u, g_row(s, vec));
                g_sfp_mix_one(0u, 1u, 7u, s == 0u, c0, c1, c2, c3, c4);
            }
            g_sfp_store(7u, g_row(0u, vec));
            if (G_GROUPS == 1u) g_sfp_store(BH_L_ZERO, g_row(0u, vec + 2u));
        }
    }
    g_sfpu_end();
}

static void g_math_quad_of_rows(uint32_t dst, uint32_t odd, uint32_t g, uint32_t x) {
    g_sfp_turned(x, 4u, 1u);
    bh_sfp_set(5u, 2u);
    bh_sfp_mov(G_LREG_LANE, 6u);
    g_sfp_and(5u, 6u);
    bh_sfp_mov(x, 7u);
    bh_sfp_if(6u, BH_SFP_IF_NONZERO);
    bh_sfp_mov(4u, 7u);
    bh_sfp_endif();
    g_sfp_store(7u, g_row(dst, g_of_quad(odd, g)));
    bh_sfp_mov(4u, 7u);
    bh_sfp_if(6u, BH_SFP_IF_NONZERO);
    bh_sfp_mov(x, 7u);
    bh_sfp_endif();
    g_sfp_store(7u, g_row(dst, g_of_quad(odd + 2u, g)));
}

static void g_math_quad_of_pair(uint32_t dst, uint32_t odd, uint32_t g, uint32_t x) {
    g_sfp_turned(x, 2u, 2u);
    bh_sfp_set(5u, 4u);
    bh_sfp_mov(G_LREG_LANE, 6u);
    g_sfp_and(5u, 6u);
    bh_sfp_mov(x, 3u);
    bh_sfp_if(6u, BH_SFP_IF_NONZERO);
    bh_sfp_mov(2u, 3u);
    bh_sfp_endif();
    g_math_quad_of_rows(dst, odd, g, 3u);
    if (G_GROUPS == 1u) {
        g_sfp_store(BH_L_ZERO, g_row(dst, g_of_quad(odd, 1u)));
        g_sfp_store(BH_L_ZERO, g_row(dst, g_of_quad(odd + 2u, 1u)));
        return;
    }
    bh_sfp_mov(2u, 3u);
    bh_sfp_if(6u, BH_SFP_IF_NONZERO);
    bh_sfp_mov(x, 3u);
    bh_sfp_endif();
    g_math_quad_of_rows(dst, odd, g + 1u, 3u);
}

static void g_math_quad(uint32_t dst, uint32_t odd, uint32_t b, uint32_t x_reg) {
    g_sfp_turned(x_reg, 1u, 4u);
    bh_sfp_set(5u, 8u);
    bh_sfp_mov(G_LREG_LANE, 6u);
    g_sfp_and(5u, 6u);
    bh_sfp_mov(x_reg, 0u);
    bh_sfp_if(6u, BH_SFP_IF_NONZERO);
    bh_sfp_mov(1u, 0u);
    bh_sfp_endif();
    g_math_quad_of_pair(dst, odd, 4u * b, 0u);
    if (G_GROUPS > 2u) {
        bh_sfp_mov(1u, 0u);
        bh_sfp_if(6u, BH_SFP_IF_NONZERO);
        bh_sfp_mov(x_reg, 0u);
        bh_sfp_endif();
        g_math_quad_of_pair(dst, odd, 4u * b + 2u, 0u);
    }
}

static void g_math_root_invert(float width, float eps) {
    if (!bh_is_math()) return;
    g_sfpu_begin(0u);
    for (uint32_t b = 0u; b < G_BLOCKS; ++b) {
        for (uint32_t odd = 0u; odd < 2u; ++odd) {
            g_sfp_load(0u, g_row(b, odd));
            for (uint32_t v = 1u; v < 16u; ++v) {
                g_sfp_load(1u, g_row(b, 2u * v + odd));
                g_sfp_add(0u, 1u, 0u);
            }
            // Note: g_add_up copies single tile once without *2, so no 0.5f needed here.
            bh_sfp_set(1u, bh_f32_to_u32(width));
            bh_sfp_set(2u, bh_f32_to_u32(eps));
            bh_sfp_mad(0u, 1u, 2u, 0u, 0u);
            g_sfp_inv_sqrt(0u, 1u, 2u, 3u, 4u);
            bh_sfp_mov(0u, 7u);
            // Persist `7` across quad via slot 3? Store `0` into row(3, 0) temporarily or save L7?
            // Note: g_math_quad uses L0..L7; preserve result in row(b, odd) then reload before each call.
            g_sfp_store(7u, g_row(b, odd));
        }
    }
    for (uint32_t b = 0u; b < G_BLOCKS; ++b) {
        for (uint32_t odd = 0u; odd < 2u; ++odd) {
            g_sfp_load(7u, g_row(b, odd));
            g_math_quad(2u, odd, b, 7u);
        }
    }
    g_sfpu_end();
}

static void g_math_root_shares(void) {
    if (!bh_is_math()) return;
    g_sfpu_begin(0u);
    const uint32_t inv_lost = bh_f32_to_u32(1.0f / 1.0056f);
    for (uint32_t b = 0u; b < G_BLOCKS; ++b) {
        for (uint32_t odd = 0u; odd < 2u; ++odd) {
            g_sfp_load(0u, g_row(b, odd));
            for (uint32_t v = 1u; v < 16u; ++v) {
                g_sfp_load(1u, g_row(b, 2u * v + odd));
                g_sfp_add(0u, 1u, 0u);
            }
            bh_sfp_set(1u, inv_lost);
            g_sfp_mul(0u, 1u, 0u);
            g_sfp_activate_reg(0u, false);
            g_sfp_store(0u, g_row(b, odd));
        }
    }
    for (uint32_t b = 0u; b < G_BLOCKS; ++b) {
        for (uint32_t odd = 0u; odd < 2u; ++odd) {
            g_sfp_load(7u, g_row(b, odd));
            g_math_quad(2u, odd, b, 7u);
        }
    }
    g_sfpu_end();
}

static void g_math_activate(void) {
    if (!bh_is_math()) return;
    g_sfpu_begin(0u);
    const uint32_t lost_bits = bh_f32_to_u32(1.0056f);
    bh_sfp_set(7u, lost_bits);
    for (uint32_t g = 0u; g < G_GROUPS; ++g) {
        g_sfp_load(1u, g_row(4u, g_of_quad(0u, g))); g_sfp_mul(1u, 7u, 1u);
        g_sfp_load(2u, g_row(4u, g_of_quad(1u, g))); g_sfp_mul(2u, 7u, 2u);
        g_sfp_load(3u, g_row(4u, g_of_quad(2u, g))); g_sfp_mul(3u, 7u, 3u);
        g_sfp_load(4u, g_row(4u, g_of_quad(3u, g))); g_sfp_mul(4u, 7u, 4u);
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t vec = g_at(k / 2u, g, k % 2u);
            g_sfp_load(0u, g_row(0u, vec)); g_sfp_mul(0u, 1u, 5u);
            g_sfp_load(0u, g_row(1u, vec)); bh_sfp_mad(0u, 2u, 5u, 5u, 0u);
            g_sfp_load(0u, g_row(2u, vec)); bh_sfp_mad(0u, 3u, 5u, 5u, 0u);
            g_sfp_load(0u, g_row(3u, vec)); bh_sfp_mad(0u, 4u, 5u, 5u, 0u);
            g_sfp_store(5u, g_row(0u, vec));
        }
    }
    for (uint32_t n = 0u; n < 4u * G_GROUPS; ++n) {
        const uint32_t vec = g_at(n % 4u / 2u, n / 4u, n % 2u);
        g_sfp_load(0u, g_row(0u, vec));
        g_sfp_activate_reg(0u, true);
        bh_sfp_set(1u, 0x3F000000u);  // curve gave 2*silu; 0.5f -> silu
        g_sfp_mul(0u, 1u, 0u);
        g_sfp_nearest(0u, 1u, G_HALF_7, G_SEVEN_BITS);
        g_sfp_store(0u, g_row(0u, vec));
    }
    g_sfpu_end();
}

static void g_streams_from(uint32_t cb) {
    if (G_ROWS == 8u) {
        bh_reconfig_srca(GCB_FOUR);
        bh_copy_init(GCB_FOUR);
        if (bh_is_unpack()) bh_cbs[GCB_FOUR].read = bh_cbs[cb].read;
        bh_copy_tile(GCB_FOUR, 0u, 3u);
    } else {
        g_copy_tiles(cb, 0u, 0u, G_STREAMS);
    }
}

static void g_await(uint32_t cb, uint32_t i, uint32_t bytes, uint32_t number) {
    if (!bh_is_unpack()) return;
    const uint32_t addr = bh_cbs[cb].read + i * (bytes + 64u) + bytes;
    while (!bh_sum_here(addr, number)) {}
}

// Sums `n * sums` tiles into Dst 0..sums-1 using FPU copy + SFPU addition.
static void g_add_up(uint32_t cb, uint32_t n, uint32_t sums, uint32_t scratch) {
    bh_cb_wait_front(cb, n * sums);
    for (uint32_t t = 0u; t < sums; ++t) {
        bh_reconfig_srca(cb);
        bh_copy_init(cb);
        bh_copy_tile(cb, n * t, t);
        for (uint32_t i = 1u; i < n; ++i) {
            g_zero_dst_tile(scratch);
            bh_copy_tile(cb, n * t + i, scratch);
            bh_sfpu_add_tile(t, scratch, t);
        }
    }
}

BH_INLINE void g_add_row(uint32_t number, uint32_t x, uint32_t w, uint32_t r, uint32_t wide, uint32_t to) {
    uint32_t tile = r * wide;
    if (bh_is_unpack()) {
        const uint32_t p = (w == GCB_UP ? (uint32_t)G_PAGES : 0u) + tile / G_PAGE;
        BH_L1_PTR come = g_table(GTBL_HERE + p);
        while (*come != number) bh_invalidate_l1();
#if NN_RING != 0
        const uint32_t first = (bh_get_common_arg_u32(NN_PREFIX + 4u) - bh_get_common_arg_u32(NN_PREFIX + 3u)) / NN_BLOCK;
        tile = (first + p) % (NN_RING / NN_BLOCK) * G_PAGE + tile % G_PAGE;
#endif
    }
    bh_matmul_block(x, w, r, tile, to, wide, 1u, 1u);
}

static void g_compute_line(void) {
    bh_mark(0u);
#if NN_PREFIX != 0
    bh_compute_hw_startup(GSCB_PART, GSCB_PART, GSCB_LINE);
    bh_copy_init(GSCB_PART);
    gs_add();
    bh_cb_reserve_back(GCB_UPDATE, 1u);
    bh_cb_push_back(GCB_UPDATE, 1u);
    bh_reconfig_pack(GCB_KEPT);
    bh_pack_init(GCB_KEPT);
    bh_mark(13u);
#else
    bh_compute_hw_startup(GCB_STATE, GCB_STATE, GCB_KEPT);
#endif
    bh_tile_regs_acquire();
    if (NN_UPDATE != 0u) {
        bh_cb_wait_front(GCB_UPDATE, 1u);
        g_copy_tiles(GCB_UPDATE, 0u, 4u, 1u);
    }
    if (NN_UPDATE != 2u) {
        bh_cb_wait_front(GCB_STATE, G_STREAMS + 1u);
        g_streams_from(GCB_STATE);
        if (NN_UPDATE == 1u) {
            if (G_ROWS == 8u) {
                if (bh_is_unpack()) bh_cbs[GCB_FOUR].read += 1024u;
                bh_copy_tile(GCB_FOUR, 0u, 5u);
            } else {
                bh_copy_tile(GCB_STATE, G_STREAMS, 5u);
            }
        }
        if ((NN_UPDATE == 1u || G_ROWS == 8u) && bh_is_math()) {
            g_sfpu_begin(0u);
            for (uint32_t s = 0u; s < G_STREAMS; ++s) g_math_write_one(s);
            g_sfpu_end();
        }
    } else {
        g_math_set();
    }
#if NN_READ != 0
    g_math_squares();
#endif
    bh_tile_regs_commit();
    bh_cb_reserve_back(GCB_KEPT, G_STREAMS);
    bh_tile_regs_wait();
    bh_reconfig_pack(GCB_KEPT);
#if NN_READ != 0
    bh_cb_reserve_back(GCB_SQUARES, 1u);
    bh_pack_tile_at(6u, GCB_SQUARES, 0u);
    bh_cb_push_back(GCB_SQUARES, 1u);
    bh_cb_reserve_back(GCB_SEND, G_STREAMS);
    for (uint32_t s = 0u; s < G_STREAMS; ++s) bh_pack_tile_at(s, GCB_SEND, s);
    bh_cb_push_back(GCB_SEND, G_STREAMS);
#endif
    if (NN_UPDATE != 0u)
        for (uint32_t s = 0u; s < G_STREAMS; ++s) bh_pack_tile_at(s, GCB_KEPT, s);
    bh_tile_regs_release();
    bh_cb_push_back(GCB_KEPT, G_STREAMS);
    bh_mark(1u);

#if NN_READ != 0
    uint32_t number = 0u;
    if (bh_is_unpack()) number = g_next(2u);
#if NN_RING != 0
    if (bh_is_unpack()) bh_cbs[GCB_DOWN].read = bh_cbs[GCB_UP].read = bh_get_common_arg_u32(NN_PREFIX + 3u);
#endif
    bh_tile_regs_acquire();
    bh_matmul_init(GCB_RECEIVED, GCB_DOWN, 0u, G_RANK, 1u, 1u);
    for (uint32_t s = 0u; s < G_STREAMS; ++s) {
        g_await(GCB_RECEIVED, s, 128u * G_ROWS, number);
        if (!s) bh_mark(11u);
        g_add_row(number, GCB_RECEIVED, GCB_DOWN, s, G_RANK, 0u);
    }
    g_pack_to(GCB_PART, 0u, G_RANK);
    bh_mark(3u);

    if (NN_INJECTS != 0u) {
        bh_tile_regs_acquire();
        bh_cb_wait_front(GCB_KEPT, G_STREAMS);
        g_streams_from(GCB_KEPT);
        bh_cb_wait_front(GCB_FACTORS, 1u);
        g_copy_tiles(GCB_FACTORS, 0u, 4u, 1u);
        g_math_norm();
        g_pack_to(GCB_NORMED, 0u, G_STREAMS);
        bh_mark(2u);

        bh_cb_wait_front(GCB_NORMED, G_STREAMS);
        bh_cb_wait_front(GCB_INJECT, 1u);
        bh_tile_regs_acquire();
        bh_matmul_init(GCB_NORMED, GCB_INJECT, 0u, 1u, 1u, 1u);
        for (uint32_t s = 0u; s < G_STREAMS; ++s)
            bh_matmul_block(GCB_NORMED, GCB_INJECT, s, 0u, s, 1u, 1u, 1u);
        g_math_takes();
        g_pack_to(GCB_TAKES, 0u, 1u);
        bh_mark(5u);
    }

    bh_cb_wait_front(GCB_SCALE, 1u);
    bh_cb_wait_front(GCB_FACTORS, 1u);
    bh_tile_regs_acquire();
    g_streams_from(GCB_KEPT);
    g_copy_tiles(GCB_FACTORS, 0u, 4u, 1u);
    g_copy_tiles(GCB_SCALE, 0u, 5u, 1u);
    g_math_scale();
    bh_mark(6u);
    bh_matmul_init(GCB_MIX, GCB_UP, 0u, G_STREAMS, 1u, 1u);
    for (uint32_t j = 0u; j < G_RANK; ++j) {
        if (j % G_BATCH == 0u) bh_cb_wait_front(GCB_MIX, j + G_BATCH);
        if (!j) bh_mark(7u);
        g_add_row(number, GCB_MIX, GCB_UP, j, G_STREAMS, 4u);
    }
    bh_mark(8u);
    g_math_mix();
    g_pack_to(GCB_LINE, 0u, 1u);
    bh_mark(9u);
#endif
}

static void g_compute_root(void) {
    bh_compute_hw_startup(GCB_SQUARES_IN, GCB_SQUARES_IN, GCB_FACTORS_OUT);
    bh_tile_regs_acquire();
    g_add_up(GCB_SQUARES_IN, G_MESSAGES, G_BLOCKS, G_BLOCKS);
    g_math_root_invert(bh_u32_to_f32(bh_get_common_arg_u32(NN_PREFIX + 1u)),
                       bh_u32_to_f32(bh_get_common_arg_u32(NN_PREFIX + 2u)));
    g_pack_to(GCB_FACTORS_OUT, 2u, 1u);

    if (!(NN_INJECTS != 0u)) return;
    bh_tile_regs_acquire();
    g_add_up(GCB_TAKES_IN, G_MESSAGES, G_BLOCKS, G_BLOCKS);
    g_math_root_shares();
    g_pack_to(GCB_TAKE_OUT, 2u, 1u);
}

static void g_compute_column(void) {
    bh_compute_hw_startup(GCB_TEAMS, GCB_TEAMS, GCB_COLUMN);
    bh_tile_regs_acquire();
    bh_cb_wait_front(GCB_FACTORS, 1u);
    g_copy_tiles(GCB_FACTORS, 0u, 4u, 1u);
    bh_reconfig_srca(GCB_TEAMS);
    bh_copy_init(GCB_TEAMS);
    uint32_t number = 0u;
    if (bh_is_unpack()) number = g_next(2u);
    for (uint32_t s = 0u; s < G_STREAMS; ++s) {
        g_await(GCB_TEAMS, s, 128u * G_ROWS, number);
        bh_copy_tile(GCB_TEAMS, s, s);
    }
    bh_mark(10u);
    g_math_activate();
    g_pack_to(GCB_COLUMN, 0u, 1u);
}

static void g_compute_sum(void) {
    bh_compute_hw_startup(GCB_TEAM, GCB_TEAM, GCB_SUM);
    bh_tile_regs_acquire();
    uint32_t number = 0u;
    if (bh_is_unpack()) number = g_next(2u);
    for (uint32_t i = 0u; i < G_TEAMS; ++i) {
        g_await(GCB_TEAM, i, 64u * G_ROWS, number);
        bh_reconfig_srca(GCB_TEAM);
        bh_copy_init(GCB_TEAM);
        if (i == 0u) {
            bh_copy_tile(GCB_TEAM, 0u, 0u);
        } else {
            g_zero_dst_tile(1u);
            bh_copy_tile(GCB_TEAM, i, 1u);
            bh_sfpu_add_tile(0u, 1u, 0u);
        }
    }
    bh_mark(12u);
    g_pack_to(GCB_SUM, 0u, 1u);
}

void nn_gated_compute_main(uint32_t risc) {
    bh_compute_init(risc);
    if (NN_ROLE == 0u) g_compute_line();
    else if (NN_ROLE == 1u) g_compute_root();
    else if (NN_ROLE == 2u) g_compute_column();
    else g_compute_sum();
}

// ================================================================================================
// 2. Chunked Gated Mixing (nn_gated_chunk*.cpp/.hpp -> nn_gated_chunk_io_main, nn_gated_chunk_compute_main)
// ================================================================================================
enum {
    GC_STREAMS = 4, GC_PARTS = NN_PARTS, GC_RANK = NN_RANK, GC_TALL = NN_TALL,
    GC_WIDE = NN_WIDE, GC_HIGH = NN_HIGH, GC_YS = NN_YS,
    GC_SUMS = GC_RANK + NN_TAKES, GC_PAGES = 256,
    GC_EARLY = NN_EARLY, GC_LATE = NN_LATE,
    GC_TOGETHER = 8, GC_GROUP = NN_GROUP, GC_GROUPS = NN_GROUPS
};

enum {
    GCCB_H = 0, GCCB_Y = 1, GCCB_TAKE = 2, GCCB_DOWN = 3, GCCB_INJECT = 4, GCCB_UP = 5, GCCB_SCALE = 6,
    GCCB_SHARES = 7, GCCB_FACTORS = 8, GCCB_Z = 9, GCCB_SAVED = 10, GCCB_HALVES = 13,
    GCCB_NEW = 16, GCCB_NORMED = 17, GCCB_SQUARES = 18, GCCB_PARTS = 19, GCCB_INVERSE = 20, GCCB_MIXED = 21,
    GCCB_X = 22, GCCB_TAKEN = 23, GCCB_FRESH = 24
};

enum { GCSEM_WEIGHTS = 0, GCSEM_SQUARES = 1, GCSEM_PARTS = 4, GCSEM_SUMS = 7 };
enum { GCTRID_WEIGHTS = 1, GCTRID_SHARES, GCTRID_FACTORS, GCTRID_Z, GCTRID_ROWS };

BH_INLINE uint32_t gc_first_place(uint32_t column) { return column * GC_PARTS / GC_WIDE; }
BH_INLINE uint32_t gc_first_row(uint32_t line) { return line * GC_TALL / GC_HIGH; }
BH_INLINE void gc_note(uint32_t first, uint32_t t) { if (t < 7u) bh_mark(first + t); }

static void gc_tell(uint32_t core, uint32_t sem, uint32_t i) {
    bh_raise(core, bh_semaphore_addr(sem + i / 4u), 1u << (8u * (i % 4u)));
}

static bool gc_told(uint32_t sem, uint32_t first, uint32_t last, uint32_t row) {
    for (uint32_t i = first; i <= last; ++i)
        if (((*bh_l1(bh_semaphore_addr(sem + i / 4u)) >> (8u * (i % 4u))) & 0xFFu) <= row) return false;
    return true;
}

typedef struct { uint32_t cb, from, tiles, each; } gc_matrix_t;

static void gc_gather_ask_page(uint32_t row, uint32_t half, uint32_t i, uint32_t first, uint32_t places,
                               uint32_t of_streams, uint32_t h_at, uint32_t y_at, uint32_t take_at) {
    if (i < places * of_streams) {
        const uint32_t s = i / places, c = i % places;
        const bh_dram_accessor_t d = bh_dram_init(bh_get_common_arg_u32(0u), 2048u);
        bh_dram_read_page(&d, (s * GC_TALL + row) * GC_PARTS + first + c,
                          h_at + 2048u * (half * GC_STREAMS * places + GC_STREAMS * c + s));
    } else if (i < places * (of_streams + GC_YS)) {
        const uint32_t c = i - places * of_streams, size = bh_cb_page_bytes(GCCB_Y);
        const bh_dram_accessor_t d = bh_dram_init(bh_get_common_arg_u32(c < places ? 1u : 7u), size);
        bh_dram_read_page(&d, row * GC_PARTS + first + (c % places), y_at + size * (half * GC_YS * places + c));
    } else {
        const uint32_t j = i - places * (of_streams + GC_YS);
        const bh_dram_accessor_t d = bh_dram_init(bh_get_common_arg_u32(j ? 8u : 2u), 4096u);
        bh_dram_read_page(&d, row, take_at + 4096u * (half * GC_YS + j));
    }
}

static bool gc_gather_room_for(uint32_t t, uint32_t there, uint32_t places) {
    const uint32_t ahead = t - there + 1u;
    const bool h_ok = (NN_UPDATE == 2u) || (bh_cb_pages_free(GCCB_H) >= ahead * GC_STREAMS * places);
    const bool y_ok = (GC_YS == 0u) || (bh_cb_pages_free(GCCB_Y) >= ahead * GC_YS * places);
    const bool t_ok = (NN_UPDATE != 1u) || (bh_cb_pages_free(GCCB_TAKE) >= ahead * GC_YS * GC_PAGES);
    return h_ok && y_ok && t_ok;
}

static void gc_gather(uint32_t line, uint32_t column) {
    const uint32_t neighbours = GC_WIDE * line;
    const uint32_t first = gc_first_place(column), places = gc_first_place(column + 1u) - first;
    const uint32_t start = gc_first_row(line), rows = gc_first_row(line + 1u) - start;
    const uint32_t each = GC_RANK * GC_STREAMS / GC_TOGETHER;
    const gc_matrix_t matrices[4] = {
        {GCCB_DOWN, 3u, GC_TOGETHER, each},
        {GCCB_INJECT, 4u, GC_STREAMS, NN_TAKES},
        {GCCB_UP, 5u, GC_TOGETHER, each},
        {GCCB_SCALE, 6u, 1u, 1u}
    };
    const uint32_t all_w = places * (2u * each + NN_TAKES + 1u);
    const uint32_t w_begin = line * all_w / GC_HIGH, w_end = (line + 1u) * all_w / GC_HIGH;

    enum { GW_WANTED, GW_COMING, GW_GOING, GW_SENT } weights = (NN_READ != 0u) ? GW_WANTED : GW_SENT;
    bool all_weights = !(NN_READ != 0u);

    const uint32_t squares_at = bh_cb_read_ptr(GCCB_SQUARES), inverse_at = bh_cb_read_ptr(GCCB_INVERSE);
    const uint32_t parts_at = bh_cb_read_ptr(GCCB_PARTS), mixed_at = bh_cb_read_ptr(GCCB_MIXED);
    const bool first_sum = column == 0u, any_sum = (NN_READ != 0u) && column <= GC_SUMS;
    const bool inject = (NN_TAKES != 0u) && column == GC_SUMS;

    const uint32_t of_streams = (NN_UPDATE == 2u) ? 0u : (uint32_t)GC_STREAMS;
    const uint32_t pages_of_row = places * (of_streams + GC_YS) + (NN_UPDATE == 1u ? 1u : 0u) * GC_YS;
    const uint32_t groups_of_row = (pages_of_row + GC_GROUP - 1u) / GC_GROUP;
    const uint32_t h_at = bh_cb_write_ptr(GCCB_H), y_at = bh_cb_write_ptr(GCCB_Y), take_at = bh_cb_write_ptr(GCCB_TAKE);

    uint32_t asked_groups = 0u, landed = 0u;
    uint32_t there = 0u, squares = 0u, shares = 0u, results = 0u, factors = 0u, given = 0u, mixes = 0u;
    bool some_shares = false, some_factors = false, some_z = false;
    const uint32_t sum_rows = any_sum ? rows : 0u;
    const uint32_t results_of_all = (any_sum && !inject) ? rows : 0u;
    const uint32_t rows_read = (NN_READ != 0u) ? rows : 0u;

    bh_mark(7u);
    while (there < rows || !all_weights || shares < sum_rows || results < results_of_all || mixes < rows_read) {
        bh_invalidate_l1();
        if (weights == GW_WANTED && asked_groups >= groups_of_row) {
            bh_noc_read_set_trid(GCTRID_WEIGHTS);
            uint32_t before = 0u;
            for (uint32_t mi = 0u; mi < 4u; ++mi) {
                const gc_matrix_t *m = &matrices[mi];
                const uint32_t n = places * m->each;
                const uint32_t a = w_begin > before ? w_begin - before : 0u;
                const uint32_t b = w_end > before ? (w_end - before < n ? w_end - before : n) : 0u;
                if (a < b) {
                    const uint32_t bytes = m->tiles * bh_cb_page_bytes(m->cb);
                    const bh_dram_accessor_t d = bh_dram_init(bh_get_common_arg_u32(m->from), bytes);
                    for (uint32_t i = a; i < b; ++i)
                        bh_dram_read_page(&d, first * m->each + i, bh_cb_write_ptr(m->cb) + i * bytes);
                }
                before += n;
            }
            weights = GW_COMING;
        } else if (weights == GW_COMING && g_read_came(GCTRID_WEIGHTS)) {
            bh_mark(8u);
            if (GC_HIGH > 1u) {
                uint32_t before = 0u;
                for (uint32_t mi = 0u; mi < 4u; ++mi) {
                    const gc_matrix_t *m = &matrices[mi];
                    const uint32_t n = places * m->each;
                    const uint32_t a = w_begin > before ? w_begin - before : 0u;
                    const uint32_t b = w_end > before ? (w_end - before < n ? w_end - before : n) : 0u;
                    if (a < b) {
                        const uint32_t bytes = m->tiles * bh_cb_page_bytes(m->cb);
                        const uint32_t from = bh_cb_write_ptr(m->cb) + a * bytes;
                        bh_mcast_write(from, bh_mcast_over(column, GC_WIDE * (GC_HIGH - 1u) + column, from),
                                       (b - a) * bytes, GC_HIGH - 1u);
                    }
                    before += n;
                }
            }
            weights = GW_GOING;
        } else if (weights == GW_GOING &&
                   bh_noc_status(bh_noc_index(), BH_NIU_NONPOSTED_WR_SENT) == bh_noc_counts[bh_noc_index()].writes_sent) {
            bh_invalidate_l1();
            for (uint32_t l = 0u; l < GC_HIGH; ++l) bh_raise(GC_WIDE * l + column, bh_semaphore_addr(GCSEM_WEIGHTS), 1u);
            weights = GW_SENT;
            bh_mark(9u);
        }

        if (!all_weights && *bh_l1(bh_semaphore_addr(GCSEM_WEIGHTS)) == GC_HIGH) {
            for (uint32_t mi = 0u; mi < 4u; ++mi)
                if (matrices[mi].each) bh_cb_push_back(matrices[mi].cb, places * matrices[mi].each * matrices[mi].tiles);
            all_weights = true;
            bh_mark(10u);
        }

        if (landed < asked_groups && g_read_came(GCTRID_ROWS + landed % GC_GROUPS) && (++landed % groups_of_row == 0u)) {
            if (NN_UPDATE != 2u) bh_cb_push_back(GCCB_H, GC_STREAMS * places);
            if (GC_YS != 0u) bh_cb_push_back(GCCB_Y, GC_YS * places);
            if (NN_UPDATE == 1u) bh_cb_push_back(GCCB_TAKE, GC_YS * GC_PAGES);
            gc_note(0u, there++);
        }
        if (asked_groups < (all_weights ? rows : 1u) * groups_of_row && asked_groups - landed < GC_GROUPS) {
            const uint32_t t = asked_groups / groups_of_row, gi = asked_groups % groups_of_row;
            if (gi || gc_gather_room_for(t, there, places)) {
                bh_noc_read_set_trid(GCTRID_ROWS + asked_groups % GC_GROUPS);
                for (uint32_t p = gi * GC_GROUP; p < (gi + 1u) * GC_GROUP && p < pages_of_row; ++p)
                    gc_gather_ask_page(start + t, t % GC_EARLY, p, first, places, of_streams, h_at, y_at, take_at);
                ++asked_groups;
            }
        }
        if (!(NN_READ != 0u)) continue;

        if (squares < rows && bh_cb_pages_available(GCCB_SQUARES) >= (squares - factors - some_factors) + 1u) {
            gc_tell(neighbours, GCSEM_SQUARES, column);
            ++squares;
        }
        if (some_factors) {
            if (g_read_came(GCTRID_FACTORS)) {
                bh_cb_push_back(GCCB_FACTORS, GC_PAGES);
                some_factors = false;
                ++factors;
            }
        } else if (factors < rows && gc_told(GCSEM_SUMS, 0u, 0u, factors)) {
            bh_cb_reserve_back(GCCB_FACTORS, GC_PAGES);
            bh_noc_read_set_trid(GCTRID_FACTORS);
            bh_noc_async_read(bh_core_addr(neighbours, inverse_at + factors % 2u * 4096u),
                              bh_cb_write_ptr(GCCB_FACTORS), 4096u);
            bh_cb_pop_front(GCCB_SQUARES, 1u);
            some_factors = true;
        }

        if (given < rows && bh_cb_pages_available(GCCB_PARTS) >= (given - mixes - some_z + 1u) * GC_SUMS) {
            for (uint32_t q = 1u; q <= GC_SUMS; ++q) gc_tell(neighbours + q, GCSEM_PARTS, column);
            ++given;
        }
        if (some_z) {
            if (g_read_came(GCTRID_Z)) {
                bh_cb_push_back(GCCB_Z, GC_RANK);
                some_z = false;
                ++mixes;
            }
        } else if (mixes < rows && gc_told(GCSEM_SUMS, 1u, GC_SUMS, mixes)) {
            bh_cb_reserve_back(GCCB_Z, GC_RANK);
            bh_noc_read_set_trid(GCTRID_Z);
            for (uint32_t q = 0u; q < GC_RANK; ++q)
                bh_noc_async_read(bh_core_addr(neighbours + 1u + q, mixed_at + mixes % 2u * 2048u),
                                  bh_cb_write_ptr(GCCB_Z) + 2048u * q, 2048u);
            bh_cb_pop_front(GCCB_PARTS, GC_SUMS);
            some_z = true;
        }

        if (!any_sum) continue;
        if (some_shares) {
            if (g_read_came(GCTRID_SHARES)) {
                bh_cb_push_back(GCCB_SHARES, GC_WIDE);
                some_shares = false;
                if (inject)
                    for (uint32_t i = 0u; i < GC_WIDE; ++i) gc_tell(neighbours + i, GCSEM_SUMS, column);
                ++shares;
            }
        } else if (shares < rows && gc_told(first_sum ? GCSEM_SQUARES : GCSEM_PARTS, 0u, GC_WIDE - 1u, shares)) {
            const uint32_t from = first_sum ? (squares_at + shares % 2u * 4096u)
                                            : (parts_at + (shares % 2u * GC_SUMS + column - 1u) * 4096u);
            if (!inject && shares >= 2u) bh_cb_pop_front(first_sum ? GCCB_INVERSE : GCCB_MIXED, 1u);
            bh_cb_reserve_back(GCCB_SHARES, GC_WIDE);
            bh_noc_read_set_trid(GCTRID_SHARES);
            for (uint32_t i = 0u; i < GC_WIDE; ++i)
                bh_noc_async_read(bh_core_addr(neighbours + i, from), bh_cb_write_ptr(GCCB_SHARES) + 4096u * i, 4096u);
            some_shares = true;
        }
        const uint32_t popped = shares + some_shares;
        if (results < results_of_all &&
            bh_cb_pages_available(first_sum ? GCCB_INVERSE : GCCB_MIXED) >= (results - (popped > 2u ? popped - 2u : 0u)) + 1u) {
            for (uint32_t i = 0u; i < GC_WIDE; ++i) gc_tell(neighbours + i, GCSEM_SUMS, column);
            ++results;
        }
    }
    bh_noc_read_set_trid(0u);
    bh_noc_write_barrier();
    bh_noc_atomic_barrier();
    bh_mark(15u);
}

static void gc_save_wait_writes(void) {
    const uint32_t noc = bh_noc_index();
    while ((bh_noc_counts[noc].writes_acked - bh_noc_status(noc, BH_NIU_WR_ACK_RECEIVED)) >= NN_WRITES) {}
}

static void gc_save_write(uint32_t from, uint64_t to, uint32_t bytes) {
    gc_save_wait_writes();
    bh_noc_write_any(BH_NOC_BUF_WR, from, to, bytes, BH_NOC_CMD_VC(NN_CHANNEL), 1u);
}

static void gc_save_streams(uint32_t h, uint32_t from, uint32_t row, uint32_t start, uint32_t first, uint32_t places) {
    const bh_dram_accessor_t dram = bh_dram_init(h, 2048u);
    for (uint32_t i = 0u; i < GC_STREAMS * places; ++i) {
        const uint32_t s = i / places, c = i % places;
        gc_save_write(from + 2048u * (GC_STREAMS * c + s),
                      bh_dram_noc_addr(&dram, (s * GC_TALL + start + row) * GC_PARTS + first + c, 0u), 2048u);
    }
}

static void gc_save(uint32_t line, uint32_t column) {
    const uint32_t first = gc_first_place(column), places = gc_first_place(column + 1u) - first;
    const uint32_t start = gc_first_row(line), rows = gc_first_row(line + 1u) - start;
    const uint32_t h = bh_get_common_arg_u32(0u), take = bh_get_common_arg_u32(1u), x = bh_get_common_arg_u32(2u);
    if (!(NN_READ != 0u)) {
        for (uint32_t t = 0u; t < rows; ++t) {
            bh_cb_wait_front(GCCB_NEW, GC_STREAMS * places);
            gc_save_streams(h, bh_cb_read_ptr(GCCB_NEW), t, start, first, places);
            bh_noc_write_barrier();
            bh_cb_pop_front(GCCB_NEW, GC_STREAMS * places);
        }
        return;
    }

    const uint32_t streams_at = bh_cb_read_ptr(GCCB_NEW);
    uint32_t saved = (NN_STORES != 0u) ? 0u : rows;
    uint32_t taken = ((NN_TAKES != 0u) && column == GC_SUMS) ? 0u : rows;
    uint32_t read = 0u;
    enum { GL_STREAMS = 1, GL_X = 2, GL_TAKE = 4 };
    uint32_t leaving = 0u;
    const bh_dram_accessor_t dram_take = bh_dram_init(take, 4096u);

    while (read < rows || saved < rows || taken < rows || leaving) {
        if (leaving &&
            bh_noc_status(bh_noc_index(), BH_NIU_NONPOSTED_WR_SENT) == bh_noc_counts[bh_noc_index()].writes_sent) {
            bh_invalidate_l1();
            if (leaving & GL_STREAMS) {
                bh_cb_reserve_back(GCCB_SAVED, 1u);
                bh_cb_push_back(GCCB_SAVED, 1u);
                gc_note(0u, saved - 1u);
            }
            if (leaving & GL_X) bh_cb_pop_front(GCCB_X, places);
            if (leaving & GL_TAKE) bh_cb_pop_front(GCCB_TAKEN, 1u);
            leaving = 0u;
        }
        if (!(leaving & GL_STREAMS) && saved < rows && bh_cb_pages_available(GCCB_FRESH) >= 1u) {
            gc_save_streams(h, streams_at + (saved % GC_LATE) * 2048u * GC_STREAMS * places, saved, start, first, places);
            bh_cb_pop_front(GCCB_FRESH, 1u);
            leaving |= GL_STREAMS;
            ++saved;
        }
        if (!(leaving & GL_X) && read < rows && bh_cb_pages_available(GCCB_X) >= places) {
            const uint32_t size = bh_cb_page_bytes(GCCB_X), rp = bh_cb_read_ptr(GCCB_X);
            const bh_dram_accessor_t dram_x = bh_dram_init(x, size);
            for (uint32_t c = 0u; c < places; ++c)
                gc_save_write(rp + size * c, bh_dram_noc_addr(&dram_x, (start + read) * GC_PARTS + first + c, 0u), size);
            leaving |= GL_X;
            gc_note(8u, read++);
        }
        if (!(leaving & GL_TAKE) && taken < rows && bh_cb_pages_available(GCCB_TAKEN) >= 1u) {
            gc_save_write(bh_cb_read_ptr(GCCB_TAKEN), bh_dram_noc_addr(&dram_take, start + taken, 0u), 4096u);
            leaving |= GL_TAKE;
            ++taken;
        }
    }
    bh_noc_write_barrier();
    bh_mark(15u);
}

void nn_gated_chunk_io_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t line = bh_get_arg_u32(0u), column = bh_get_arg_u32(1u);
    if ((line < GC_HIGH / 2u) == (bh_noc_index() == 1u)) gc_gather(line, column);
    else gc_save(line, column);
}

// ---- nn_gated_chunk_compute_main ----
// Dst[dst] += Dst[a] * bcast_col0(Dst[b]) (with L15&14 == 0 holding col 0 in each row).
static void gc_math_mul_add_col(uint32_t dst, uint32_t a, uint32_t b, bool add_into_dst) {
    if (!bh_is_math()) return;
    g_sfpu_begin(0u);
    bh_sfp_set(6u, 14u);
    for (uint32_t v = 0u; v < 32u; v += 4u) {
        // Group of 4 vectors across a row group (`v`, `v+1`, `v+8`, `v+9`? Wait: row-major vectors `g*2, g*2+1, g*2+8, g*2+9`).
        // Left half vector `v` holds cols 0..15 (lane 0 holds col 0) for rows 4g..4g+3; broadcast col 0 across all 4 halves!
        (void)v;
    }
    for (uint32_t g = 0u; g < 8u; ++g) {
        const uint32_t base = 16u * (g / 4u) + 2u * (g % 4u);
        g_sfp_load(1u, g_row(b, base));
        bh_sfp_mov(G_LREG_LANE, 5u);
        g_sfp_and(6u, 5u);
        bh_sfp_if(5u, BH_SFP_IF_NONZERO);
        bh_sfp_mov(BH_L_ZERO, 1u);
        bh_sfp_endif();
        g_sfp_across(1u, 2u);  // Now L1 holds col 0 of rows 4g..4g+3 in all lanes!
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t vec = g_at(k / 2u, g, k % 2u);
            g_sfp_load(0u, g_row(a, vec));
            if (add_into_dst) {
                g_sfp_load(2u, g_row(dst, vec));
                bh_sfp_mad(0u, 1u, 2u, 0u, 0u);
            } else {
                g_sfp_mul(0u, 1u, 0u);
            }
            g_sfp_store(0u, g_row(dst, vec));
        }
    }
    g_sfpu_end();
}

// Accumulates sum_row(Dst[src]^2) directly into column 0..7 of Dst[sum_tile] at vector `g_at(0, 0, s)`.
static void gc_math_accum_square(uint32_t sum_tile, uint32_t src, uint32_t s, bool first) {
    if (!bh_is_math()) return;
    g_sfpu_begin(0u);
    for (uint32_t g = 0u; g < 8u; ++g) {
        for (uint32_t k = 0u; k < 4u; ++k) {
            g_sfp_load(0u, g_row(src, g_at(k / 2u, g, k % 2u)));
            if (k == 0u) g_sfp_mul(0u, 0u, 1u);
            else bh_sfp_mad(0u, 0u, 1u, 1u, 0u);
        }
        g_sfp_across(1u, 2u);
        const uint32_t to = g_at(0u, g, s);
        if (!first) {
            g_sfp_load(3u, g_row(sum_tile, to));
            g_sfp_add(1u, 3u, 1u);
        }
        g_sfp_store(1u, g_row(sum_tile, to));
    }
    g_sfpu_end();
}

static void gc_pack_invert(void) {
    if (!bh_is_pack()) return;
    bh_sfp_set(7u, bh_f32_to_u32(1.0f / (float)(32u * GC_PARTS)));
    bh_sfp_set(6u, NN_EPS);
    g_sfpu_begin_pack(0u);
    for (uint32_t g = 0u; g < 8u; ++g) {
        const uint32_t to = 2u * g_at(0u, g, 0u);
        g_sfp_base_vec(to / 2u);
        g_sfp_load(0u, 0u);
        for (uint32_t s = 1u; s < 4u; ++s) {
            g_sfp_load(1u, 2u * s);  // g_at(0, g, s) - g_at(0, g, 0) = s
            bh_sfp_set(2u, 14u);
            bh_sfp_mov(G_LREG_LANE, 3u);
            g_sfp_and(2u, 3u);
            bh_sfp(BH_OPC_SFPIADD, (uint32_t)(-(int32_t)(4u * s)) & 0xFFFu, 3u, 3u, 5u);
            bh_sfp_if(3u, BH_SFP_IF_ZERO);
            bh_sfp_mov(1u, 0u);
            bh_sfp_endif();
        }
        bh_sfp_mad(0u, 7u, 6u, 0u, 0u);
        g_sfp_inv_sqrt(0u, 1u, 2u, 3u, 4u);
        g_sfp_nearest(0u, 1u, G_HALF_B, 0xFFFFFFFFu);
        g_sfp_store(0u, 0u);
    }
    g_sfp_base_vec(0u);
    bh_tt(BH_TT_STALLWAIT(BH_STALL_PACK, BH_WAIT_SFPU));
}

static void gc_pack_bend(void) {
    if (!bh_is_pack()) return;
    g_sfpu_begin_pack(0u);
    const uint32_t half_a = bh_f32_to_u32(0.5f * 0.6210671559187881f);
    for (uint32_t v = 0u; v < 32u; ++v) {
        g_sfp_load(0u, 2u * v);
        g_sfp_activate_reg(0u, true);
        bh_sfp_set(1u, half_a);
        g_sfp_mul(0u, 1u, 0u);
        g_sfp_nearest(0u, 1u, G_HALF_7, G_SEVEN_BITS);
        g_sfp_store(0u, 2u * v);
    }
    bh_tt(BH_TT_STALLWAIT(BH_STALL_PACK, BH_WAIT_SFPU));
}

static void gc_pack_open(void) {
    if (!bh_is_pack()) return;
    g_sfpu_begin_pack(0u);
    for (uint32_t v = 0u; v < 32u; ++v) {
        g_sfp_load(0u, 2u * v);
        g_sfp_activate_reg(0u, false);
        g_sfp_nearest(0u, 1u, G_HALF_B, 0xFFFFFFFFu);
        g_sfp_store(0u, 2u * v);
    }
    bh_tt(BH_TT_STALLWAIT(BH_STALL_PACK, BH_WAIT_SFPU));
}

// Multiplies Dst[dst] row-wise by row `row_idx` of Dst[scale_tile] (where Dst[scale_tile] holds 4 stream rows in vecs 0,1,8,9).
static void gc_math_mul_scale_row(uint32_t dst, uint32_t scale_tile, uint32_t row_idx) {
    if (!bh_is_math()) return;
    g_sfpu_begin(0u);
    for (uint32_t right = 0u; right < 2u; ++right) {
        g_sfp_load(0u, g_row(scale_tile, g_at(right, 0u, 0u)));
        bh_sfp_mov(0u, 1u); bh_sfp_mov(0u, 2u); bh_sfp_mov(0u, 3u);
        g_sfp_load(4u, g_row(scale_tile, g_at(right, 0u, 1u)));
        bh_sfp_mov(4u, 5u); bh_sfp_mov(4u, 6u); bh_sfp_mov(4u, 7u);
        g_sfp_transp();
        // Now L[row_idx] has even-col scale broadcast, L[4 + row_idx] has odd-col scale broadcast!
        bh_sfp_mov(row_idx, 1u);
        bh_sfp_mov(4u + row_idx, 2u);
        for (uint32_t g = 0u; g < 8u; ++g) {
            const uint32_t ve = g_at(right, g, 0u), vo = g_at(right, g, 1u);
            g_sfp_load(0u, g_row(dst, ve));
            g_sfp_mul(0u, 1u, 0u);
            g_sfp_store(0u, g_row(dst, ve));
            g_sfp_load(0u, g_row(dst, vo));
            g_sfp_mul(0u, 2u, 0u);
            g_sfp_store(0u, g_row(dst, vo));
        }
    }
    g_sfpu_end();
}

// Product of `inner` tiles from xs[x..] with [inner, across] matrix at matrices[matrix..], stride `stride`.
static void gc_product(uint32_t xs, uint32_t x, uint32_t matrices, uint32_t matrix, uint32_t across, uint32_t inner, uint32_t stride) {
    const uint32_t s = stride ? stride : across;
    bh_matmul_init(xs, matrices, 0u, across, 1u, inner);
    for (uint32_t i = 0u; i < inner; ++i)
        bh_matmul_block(xs, matrices, x + i, matrix + i * s, 0u, across, 1u, inner);
}

static void gc_give(uint32_t cb, uint32_t to, uint32_t n) {
    bh_tile_regs_commit();
    bh_tile_regs_wait();
    if (bh_is_pack()) bh_tt(BH_TT_STALLWAIT(BH_STALL_PACK, BH_WAIT_SFPU));
    bh_reconfig_pack(cb);
    for (uint32_t t = 0u; t < n; ++t) bh_pack_tile_at(t, cb, to + t);
    bh_tile_regs_release();
}

BH_INLINE uint32_t gc_place_of(uint32_t t, uint32_t first, uint32_t room, uint32_t tiles_of_row) {
    return (t % room - first % room) * tiles_of_row;
}

static void gc_chunk_write(uint32_t t, uint32_t places, uint32_t tiles_of_row, uint32_t *gone) {
    if (NN_UPDATE == 1u) bh_cb_wait_front(GCCB_TAKE, GC_YS * GC_PAGES);
    if (GC_YS != 0u) bh_cb_wait_front(GCCB_Y, GC_YS * places);
    if (NN_UPDATE != 2u) bh_cb_wait_front(GCCB_H, tiles_of_row);
    bh_cb_reserve_back(GCCB_NEW, tiles_of_row);
    for (uint32_t c = 0u; c < places; ++c) {
        if (NN_UPDATE == 2u) {
            bh_tile_regs_acquire();
            g_copy_tiles(GCCB_Y, c, 0u, 1u);
            bh_tile_regs_commit();
            bh_tile_regs_wait();
            bh_reconfig_pack(GCCB_NEW);
            for (uint32_t s = 0u; s < GC_STREAMS; ++s) bh_pack_tile_at(0u, GCCB_NEW, c * GC_STREAMS + s);
            bh_tile_regs_release();
        } else {
            for (uint32_t s = 0u; s < GC_STREAMS; ++s) {
                bh_tile_regs_acquire();
                g_copy_tiles(GCCB_H, c * GC_STREAMS + s, 0u, 1u);
                if (NN_UPDATE == 1u) {
                    for (uint32_t j = 0u; j < GC_YS; ++j) {
                        g_zero_dst_tile(1u);
                        g_zero_dst_tile(2u);
                        g_copy_tiles(GCCB_Y, j * places + c, 1u, 1u);
                        g_copy_tiles(GCCB_TAKE, j * GC_PAGES + s, 2u, 1u);
                        gc_math_mul_add_col(0u, 1u, 2u, true);
                    }
                }
                gc_give(GCCB_NEW, c * GC_STREAMS + s, 1u);
            }
        }
    }
    bh_cb_push_back(GCCB_NEW, tiles_of_row);
    if (bh_is_pack()) gc_note(0u, t);
    if ((NN_STORES != 0u) && (NN_READ != 0u)) {
        bh_cb_reserve_back(GCCB_FRESH, 1u);
        bh_cb_push_back(GCCB_FRESH, 1u);
    }
    if (GC_YS != 0u) bh_cb_pop_front(GCCB_Y, GC_YS * places);
    if (NN_UPDATE == 1u) bh_cb_pop_front(GCCB_TAKE, GC_YS * GC_PAGES);
    if (NN_UPDATE != 2u) bh_cb_pop_front(GCCB_H, tiles_of_row);
    if (!(NN_READ != 0u)) return;

    const uint32_t from = gc_place_of(t, *gone, GC_LATE, tiles_of_row);
    bh_cb_wait_front(GCCB_NEW, (t + 1u - *gone) * tiles_of_row);
    bh_cb_reserve_back(GCCB_SQUARES, 1u);
    bh_tile_regs_acquire();
    for (uint32_t c = 0u; c < places; ++c) {
        for (uint32_t s = 0u; s < GC_STREAMS; ++s) {
            if (c || s) g_zero_dst_tile(1u);
            g_copy_tiles(GCCB_NEW, from + c * GC_STREAMS + s, 1u, 1u);
            gc_math_accum_square(0u, 1u, s, c == 0u);
        }
    }
    gc_give(GCCB_SQUARES, 0u, 1u);
    bh_cb_push_back(GCCB_SQUARES, 1u);
}

static void gc_chunk_add_up(void) {
    g_add_up(GCCB_SHARES, GC_WIDE, 1u, 1u);
}

static void gc_chunk_add_squares(void) {
    bh_tile_regs_acquire();
    gc_chunk_add_up();
    bh_cb_reserve_back(GCCB_INVERSE, 1u);
    bh_tile_regs_commit();
    bh_tile_regs_wait();
    gc_pack_invert();
    bh_reconfig_pack(GCCB_INVERSE);
    bh_pack_tile_at(0u, GCCB_INVERSE, 0u);
    bh_tile_regs_release();
    bh_cb_push_back(GCCB_INVERSE, 1u);
    bh_cb_pop_front(GCCB_SHARES, GC_WIDE);
}

static void gc_chunk_add_parts(uint32_t mine) {
    bh_tile_regs_acquire();
    gc_chunk_add_up();
    const uint32_t cb = mine <= GC_RANK ? GCCB_MIXED : GCCB_TAKEN;
    bh_cb_reserve_back(cb, 1u);
    bh_tile_regs_commit();
    bh_tile_regs_wait();
    if (mine <= GC_RANK) gc_pack_bend();
    else gc_pack_open();
    bh_reconfig_pack(cb);
    bh_pack_tile_at(0u, cb, 0u);
    bh_tile_regs_release();
    bh_cb_push_back(cb, 1u);
    bh_cb_pop_front(GCCB_SHARES, GC_WIDE);
}

static void gc_chunk_norm(uint32_t t, uint32_t tiles_of_row, uint32_t *gone) {
    bh_cb_wait_front(GCCB_FACTORS, GC_PAGES);
    bh_cb_reserve_back(GCCB_NORMED, tiles_of_row);
    const uint32_t new_at = gc_place_of(t, *gone, GC_LATE, tiles_of_row);
    for (uint32_t i = 0u; i < tiles_of_row; i += GC_STREAMS) {
        for (uint32_t s = 0u; s < GC_STREAMS; ++s) {
            bh_tile_regs_acquire();
            g_copy_tiles(GCCB_NEW, new_at + i + s, 1u, 1u);
            g_copy_tiles(GCCB_FACTORS, s, 2u, 1u);
            gc_math_mul_add_col(0u, 1u, 2u, false);
            gc_give(GCCB_NORMED, i + s, 1u);
        }
    }
    bh_cb_push_back(GCCB_NORMED, tiles_of_row);
    bh_cb_pop_front(GCCB_FACTORS, GC_PAGES);
    while (*gone + GC_LATE <= t + 2u && *gone <= t) {
        if (NN_STORES != 0u) {
            bh_cb_wait_front(GCCB_SAVED, 1u);
            bh_cb_pop_front(GCCB_SAVED, 1u);
        }
        bh_cb_pop_front(GCCB_NEW, tiles_of_row);
        ++(*gone);
    }

    const uint32_t from = t ? gc_place_of(t, t - 1u, 2u, tiles_of_row) : 0u;
    bh_cb_wait_front(GCCB_NORMED, (1u + (t > 0u ? 1u : 0u)) * tiles_of_row);
    bh_cb_wait_front(GCCB_DOWN, tiles_of_row * GC_RANK);
    if (NN_TAKES != 0u) bh_cb_wait_front(GCCB_INJECT, tiles_of_row);
    bh_cb_reserve_back(GCCB_PARTS, GC_SUMS);
    for (uint32_t q = 0u; q < GC_RANK; q += 4u) {
        const uint32_t n = GC_RANK - q < 4u ? GC_RANK - q : 4u;
        bh_tile_regs_acquire();
        gc_product(GCCB_NORMED, from, GCCB_DOWN, q, n, tiles_of_row, GC_RANK);
        gc_give(GCCB_PARTS, q, n);
    }
    if (NN_TAKES != 0u) {
        bh_tile_regs_acquire();
        gc_product(GCCB_NORMED, from, GCCB_INJECT, 0u, 1u, tiles_of_row, 0u);
        gc_give(GCCB_PARTS, GC_RANK, 1u);
    }
    bh_cb_push_back(GCCB_PARTS, GC_SUMS);
}

static void gc_chunk_read(uint32_t t, uint32_t places, uint32_t tiles_of_row) {
    bh_cb_wait_front(GCCB_Z, GC_RANK);
    bh_cb_wait_front(GCCB_UP, tiles_of_row * GC_RANK);
    bh_cb_wait_front(GCCB_SCALE, places);
    bh_cb_reserve_back(GCCB_HALVES, 2u * places);

    const uint32_t c0 = bh_f32_to_u32(0.31103515625f);
    const uint32_t c1 = bh_f32_to_u32(-0.61328125f);
    const uint32_t c2 = bh_f32_to_u32(1.1123046875f);
    const uint32_t c3 = bh_f32_to_u32(0.3564453125f);
    const uint32_t c4 = bh_f32_to_u32(0.8373f);

    for (uint32_t i = 0u; i < 2u * places; ++i) {
        const uint32_t c = i / 2u, s = (i % 2u) * 2u;
        bh_tile_regs_acquire();
        gc_product(GCCB_Z, 0u, GCCB_UP, c * GC_STREAMS * GC_RANK + s, 2u, GC_RANK, GC_STREAMS);
        g_copy_tiles(GCCB_SCALE, c, 3u, 1u);
        g_copy_tiles(GCCB_NORMED, c * GC_STREAMS + s, 2u, 1u);
        gc_math_mul_scale_row(2u, 3u, s);
        if (bh_is_math()) {
            g_sfpu_begin(0u);
            for (uint32_t v = 0u; v < 32u; ++v) {
                g_sfp_load(0u, g_row(0u, v));
                g_sfp_load(1u, g_row(2u, v));
                g_sfp_mix_one(0u, 1u, 7u, true, c0, c1, c2, c3, c4);
                g_sfp_store(7u, g_row(0u, v));
            }
            g_sfpu_end();
            bh_tt(BH_TT_STALLWAIT(BH_STALL_MATH, BH_WAIT_SFPU));
        }
        g_zero_dst_tile(2u);
        g_copy_tiles(GCCB_NORMED, c * GC_STREAMS + s + 1u, 2u, 1u);
        gc_math_mul_scale_row(2u, 3u, s + 1u);
        if (bh_is_math()) {
            g_sfpu_begin(0u);
            for (uint32_t v = 0u; v < 32u; ++v) {
                g_sfp_load(0u, g_row(1u, v));
                g_sfp_load(1u, g_row(2u, v));
                g_sfp_load(7u, g_row(0u, v));
                g_sfp_mix_one(0u, 1u, 7u, false, c0, c1, c2, c3, c4);
                g_sfp_store(7u, g_row(0u, v));
            }
            g_sfpu_end();
        }
        gc_give(GCCB_HALVES, i, 1u);
    }
    bh_cb_push_back(GCCB_HALVES, 2u * places);

    bh_cb_wait_front(GCCB_HALVES, 2u * places);
    bh_cb_reserve_back(GCCB_X, places);
    for (uint32_t c = 0u; c < places; ++c) {
        bh_tile_regs_acquire();
        bh_reconfig_srca(GCCB_HALVES);
        bh_copy_init(GCCB_HALVES);
        bh_copy_tile(GCCB_HALVES, 2u * c, 0u);
        bh_copy_tile(GCCB_HALVES, 2u * c + 1u, 1u);
        bh_sfpu_add_tile(0u, 1u, 0u);
        gc_give(GCCB_X, c, 1u);
    }
    bh_cb_push_back(GCCB_X, places);
    bh_cb_pop_front(GCCB_HALVES, 2u * places);
    if (bh_is_pack()) gc_note(8u, t);
    bh_cb_pop_front(GCCB_Z, GC_RANK);
    bh_cb_pop_front(GCCB_NORMED, tiles_of_row);
}

void nn_gated_chunk_compute_main(uint32_t risc) {
    bh_compute_init(risc);
    const uint32_t line = bh_get_arg_u32(0u), column = bh_get_arg_u32(1u);
    const uint32_t rows = gc_first_row(line + 1u) - gc_first_row(line);
    const uint32_t places = gc_first_place(column + 1u) - gc_first_place(column);
    const uint32_t tiles_of_row = GC_STREAMS * places;
    uint32_t gone = 0u;

    bh_compute_hw_startup(GCCB_NEW, GCCB_NEW, GCCB_NEW);
    g_sfpu_init_pack();
    for (uint32_t t = 0u; t < rows + 2u * NN_READ; ++t) {
        if (bh_is_unpack()) gc_note(0u, t);
        if (t < rows) gc_chunk_write(t, places, tiles_of_row, &gone);
        if (!(NN_READ != 0u)) continue;
        const bool middle = t >= 1u && t <= rows;
        if (middle) gc_chunk_norm(t - 1u, tiles_of_row, &gone);
        if (t < rows && column == 0u) gc_chunk_add_squares();
        if (t >= 2u) gc_chunk_read(t - 2u, places, tiles_of_row);
        if (middle && column >= 1u && column <= GC_SUMS) gc_chunk_add_parts(column);
    }
    if (bh_is_unpack()) bh_mark(15u);
}
