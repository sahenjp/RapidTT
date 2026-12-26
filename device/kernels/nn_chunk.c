// Chunk matmul across groups of cores and host-RAM expert carrier engine.
// Ports nn_chunk*.hpp/.cpp and nn_carry*.hpp/.cpp to freestanding C11.
#include "bh_compute.h"
#include "bh_ring.h"

// ---- Chunk options ----
#ifndef NN_INPUTS
#define NN_INPUTS 1
#endif
#ifndef NN_BLOCK
#define NN_BLOCK 1
#endif
#ifndef NN_ROWS
#define NN_ROWS 1
#endif
#ifndef NN_TURNS
#define NN_TURNS 1
#endif
#ifndef NN_PASSES
#define NN_PASSES 1
#endif
#ifndef NN_STRIPS
#define NN_STRIPS 1
#endif
#ifndef NN_GROUPS
#define NN_GROUPS 1
#endif
#ifndef NN_GROUP
#define NN_GROUP 2
#endif
#ifndef NN_SLOTS
#define NN_SLOTS 2
#endif
#ifndef NN_COLUMNS
#define NN_COLUMNS 1
#endif
#ifndef NN_ACT
#define NN_ACT 0
#endif
#ifndef NN_FIRST
#define NN_FIRST 0
#endif
#ifndef NN_SHARE
#define NN_SHARE 1
#endif
#ifndef NN_DEEP
#define NN_DEEP 0
#endif
#ifndef NN_WIDTH
#define NN_WIDTH 1
#endif
#ifndef NN_HOLD
#define NN_HOLD 1
#endif
#ifndef NN_FOLDS
#define NN_FOLDS 1
#endif
#ifndef NN_SPAN
#define NN_SPAN 1
#endif
#ifndef NN_HIGH
#define NN_HIGH 1
#endif
#ifndef NN_STORED
#define NN_STORED 1
#endif
#ifndef NN_TILE_W
#define NN_TILE_W 2048
#endif
#ifndef NN_TILE_X
#define NN_TILE_X 2048
#endif
#ifndef NN_TILE_Y
#define NN_TILE_Y 2048
#endif
#ifndef NN_PACE
#define NN_PACE 0
#endif
#ifndef NN_TALL
#define NN_TALL 1
#endif
#ifndef NN_WIDE
#define NN_WIDE BH_WIDE
#endif
#ifndef NN_JOINED
#define NN_JOINED 1
#endif
#ifndef NN_STAGE
#define NN_STAGE 2
#endif
#ifndef NN_PARTS0
#define NN_PARTS0 0
#endif
#ifndef NN_PARTS1
#define NN_PARTS1 0
#endif
#ifndef NN_INPUTS0
#define NN_INPUTS0 NN_INPUTS
#endif
#ifndef NN_CARDS
#define NN_CARDS 1
#endif
#ifndef NN_WORKERS
#define NN_WORKERS 1
#endif
#ifndef NN_SPLIT
#define NN_SPLIT 0
#endif

// ---- Carry options ----
#ifndef NN_BYTES
#define NN_BYTES 4096
#endif
#ifndef NN_WHOLE
#define NN_WHOLE 4096
#endif
#ifndef NN_EXPERTS
#define NN_EXPERTS 64
#endif
#ifndef NN_READS
#define NN_READS 1
#endif
#ifndef NN_LAYERS
#define NN_LAYERS 4
#endif
#ifndef NN_RING
#define NN_RING 64
#endif
#ifndef NN_SPARE
#define NN_SPARE 8
#endif
#ifndef NN_SEATS
#define NN_SEATS 0
#endif
#ifndef NN_KINDS
#define NN_KINDS 1
#endif
#ifndef NN_POST
#define NN_POST 16
#endif
#ifndef NN_KNOWN
#define NN_KNOWN (256 * 1024)
#endif
#ifndef NN_SIMULATED
#define NN_SIMULATED 0
#endif
#ifndef NN_PLACES
#define NN_PLACES 4096
#endif
#ifndef NN_SLOW
#define NN_SLOW 0
#endif
#ifndef NN_ALL
#define NN_ALL 110
#endif
#ifndef NN_PCIE_XY
#define NN_PCIE_XY 0
#endif

// ---- Shared NOC helpers with explicit VC and transaction ID ----
enum { CHUNK_VC = 3 };

BH_INLINE void ck_set_trid(uint32_t buf, uint32_t id) {
    const uint32_t noc = bh_noc_index();
    bh_noc_buf_wait(noc, buf);
    bh_noc_set(noc, buf, BH_NOC_PACKET_TAG, BH_NOC_TAG_TRID(id));
}

BH_INLINE void ck_read_trid_vc(uint64_t src, uint32_t dst, uint32_t bytes, uint32_t trid, uint32_t vc) {
    const uint32_t noc = bh_noc_index();
    bh_noc_buf_wait(noc, BH_NOC_BUF_RD);
    bh_noc_set(noc, BH_NOC_BUF_RD, BH_NOC_CTRL,
               BH_NOC_CMD_RESP_MARKED | BH_NOC_CMD_VC_STATIC | BH_NOC_CMD_VC(vc));
    bh_noc_set(noc, BH_NOC_BUF_RD, BH_NOC_PACKET_TAG, BH_NOC_TAG_TRID(trid));
    bh_noc_set(noc, BH_NOC_BUF_RD, BH_NOC_RET_LO, dst);
    bh_noc_set_targ(noc, BH_NOC_BUF_RD, src);
    bh_noc_set(noc, BH_NOC_BUF_RD, BH_NOC_AT_LEN_BE, bytes);
    bh_noc_set(noc, BH_NOC_BUF_RD, BH_NOC_CMD_CTRL, 1);
    ++bh_noc_counts[noc].reads;
}

BH_INLINE void ck_write_trid_vc(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t trid, uint32_t vc, bool posted) {
    const uint32_t noc = bh_noc_index();
    const uint32_t resp = posted ? 0u : BH_NOC_CMD_RESP_MARKED;
    bh_noc_buf_wait(noc, BH_NOC_BUF_WR);
    bh_noc_set(noc, BH_NOC_BUF_WR, BH_NOC_CTRL,
               BH_NOC_CMD_WR | resp | BH_NOC_CMD_VC_STATIC | BH_NOC_CMD_VC(vc));
    bh_noc_set(noc, BH_NOC_BUF_WR, BH_NOC_PACKET_TAG, BH_NOC_TAG_TRID(trid));
    bh_noc_set(noc, BH_NOC_BUF_WR, BH_NOC_TARG_LO, src);
    bh_noc_set_ret(noc, BH_NOC_BUF_WR, dst);
    bh_noc_set(noc, BH_NOC_BUF_WR, BH_NOC_AT_LEN_BE, bytes);
    bh_noc_set(noc, BH_NOC_BUF_WR, BH_NOC_CMD_CTRL, 1);
    if (!posted) {
        ++bh_noc_counts[noc].writes_sent;
        ++bh_noc_counts[noc].writes_acked;
    }
}

BH_INLINE void ck_mcast_trid(uint32_t buf, uint32_t src, uint64_t dst, uint32_t bytes, uint32_t dests, uint32_t trid) {
    const uint32_t noc = bh_noc_index();
    bh_noc_buf_wait(noc, buf);
    bh_noc_set(noc, buf, BH_NOC_CTRL,
               BH_NOC_CMD_WR | BH_NOC_CMD_RESP_MARKED | BH_NOC_CMD_BRCST | BH_NOC_CMD_VC_STATIC |
                   BH_NOC_CMD_VC(BH_NOC_VC_MCAST));
    bh_noc_set(noc, buf, BH_NOC_PACKET_TAG, BH_NOC_TAG_TRID(trid));
    bh_noc_set(noc, buf, BH_NOC_TARG_LO, src);
    bh_noc_set_ret(noc, buf, dst);
    bh_noc_set(noc, buf, BH_NOC_AT_LEN_BE, bytes);
    bh_noc_set(noc, buf, BH_NOC_CMD_CTRL, 1);
    ++bh_noc_counts[noc].writes_sent;
    bh_noc_counts[noc].writes_acked += dests;
}

// ============================================================================
// Chunk matmul (nn_chunk.hpp, nn_chunk_io.cpp, nn_chunk_root.cpp, nn_chunk_compute.cpp)
// ============================================================================

enum {
    CK_BLOCKS = NN_INPUTS / NN_BLOCK,
    CK_PIECE = NN_ROWS * NN_BLOCK,
    CK_PIECES = NN_PASSES * NN_TURNS * CK_BLOCKS,
    CK_OPERANDS = NN_ACT == 3 ? 2 : 1,
    CK_OUTPUTS = NN_COLUMNS / CK_OPERANDS,
    CK_WEIGHTS = NN_BLOCK * NN_COLUMNS,
    CK_UPRIGHT = NN_DEEP && NN_WIDTH == 1,
    CK_BESIDE = CK_UPRIGHT ? NN_BLOCK : 1,
    CK_BELOW = CK_UPRIGHT ? 1 : NN_COLUMNS,
    CK_LOADS = NN_PASSES * CK_BLOCKS,
    CK_BOTH_Y = NN_INPUTS <= 40,
    CK_CB_X = 0,
    CK_CB_W = 1,
    CK_CB_READ = 2,
    CK_CB_SUMS = 3,
    CK_CB_Y = 16,
    CK_F_THERE = 0,
    CK_F_GIVEN = 1,
    CK_F_USED = 2,
    CK_F_FREE = 3
};

BH_INLINE uint32_t ck_root_of(uint32_t core) { return core / NN_GROUP * NN_GROUP; }
BH_INLINE uint32_t ck_number(uint32_t core) { return core % NN_GROUP - 1; }

typedef struct {
    uint32_t cb, tiles, times;
    uint16_t seen;
} ck_taken_t;

static void ck_taken_init(ck_taken_t *t, uint32_t cb, uint32_t tiles) {
    t->cb = cb;
    t->tiles = tiles;
    t->times = 0;
    t->seen = (uint16_t)bh_reg_read(bh_cb_acked_reg(cb));
}

static uint32_t ck_taken_now(ck_taken_t *t) {
    const uint32_t acked = bh_reg_read(bh_cb_acked_reg(t->cb));
    while ((uint16_t)(acked - t->seen) >= t->tiles) {
        t->seen = (uint16_t)(t->seen + t->tiles);
        ++t->times;
    }
    return t->times;
}

typedef struct {
    uint32_t self, base, asked, came, gone, due;
    bool fed, feeds;
    ck_taken_t taken;
    bh_dram_accessor_t mem;
} ck_weights_t;

static void ck_weights_init(ck_weights_t *w, uint32_t self) {
    w->self = self;
    w->base = bh_cb_write_ptr(CK_CB_W);
    w->fed = self >= NN_GROUP;
    w->feeds = self + NN_GROUP < NN_GROUPS * NN_GROUP;
    w->asked = w->came = w->gone = 0;
    w->due = bh_clock();
    ck_taken_init(&w->taken, CK_CB_W, CK_WEIGHTS);
    const uint32_t stand = NN_DEEP ? (NN_INPUTS / NN_FOLDS) : NN_HIGH;
    const uint32_t whole = (NN_DEEP ? NN_STORED : NN_HIGH) * NN_WIDTH * NN_TILE_W;
    w->mem = bh_dram_init(bh_get_common_arg_u32(0), whole);
    (void)stand;
}

static void ck_weights_ask(ck_weights_t *w) {
    const uint32_t size = CK_WEIGHTS * NN_TILE_W;
    const uint32_t part = NN_INPUTS / NN_FOLDS;
    const uint32_t side_by_side = NN_SPAN / NN_FOLDS;
    const uint32_t stand = NN_DEEP ? part : NN_HIGH;
    const uint32_t pass = w->asked / CK_BLOCKS;
    const uint32_t from = (w->asked % CK_BLOCKS) * NN_BLOCK;
    const uint32_t begin = (pass * NN_SHARE + ck_number(w->self) - NN_FIRST) * NN_COLUMNS;
    const uint32_t to = w->base + (w->asked % NN_HOLD) * size;
    const uint32_t trid = 1 + w->asked % 2;

    for (uint32_t c = 0, n; c < NN_COLUMNS; c += n) {
        const uint32_t column = begin + c;
        const uint32_t side = column / NN_WIDTH, in = column % NN_WIDTH;
        n = NN_COLUMNS - c < NN_WIDTH - in ? NN_COLUMNS - c : NN_WIDTH - in;
        if (column >= side_by_side * NN_WIDTH) {
            if (column / CK_OPERANDS < bh_get_common_arg_u32(4)) {
                for (uint32_t k = 0; k < NN_BLOCK; ++k) {
                    BH_L1_PTR dst = bh_l1(to + (k * CK_BELOW + c * CK_BESIDE) * NN_TILE_W);
                    for (uint32_t i = 0; i < n * NN_TILE_W / 4; ++i) dst[i] = 0;
                }
            }
            continue;
        }
        const uint32_t most = (n == CK_BELOW && n == NN_WIDTH) ? BH_NOC_MAX_BURST / (n * NN_TILE_W) : 1;
        for (uint32_t k = 0, high; k < NN_BLOCK; k += high) {
            const uint32_t row = from + k, inside = row % part, left = part - inside, next = stand - inside % stand;
            high = NN_BLOCK - k < left ? NN_BLOCK - k : left;
            if (high > next) high = next;
            if (high > most) high = most;
            const uint32_t p = (inside / stand) * NN_SPAN + (row / part) * side_by_side + side;
            const uint64_t at = bh_dram_noc_addr(&w->mem, p, (inside % stand * NN_WIDTH + in) * NN_TILE_W);
            ck_read_trid_vc(at, to + (k * CK_BELOW + c * CK_BESIDE) * NN_TILE_W, high * n * NN_TILE_W, trid,
                            BH_NOC_VC_UNICAST);
        }
    }
    ++w->asked;
    w->due += NN_PACE;
}

static void ck_weights_step(ck_weights_t *w) {
    const uint32_t size = CK_WEIGHTS * NN_TILE_W;
    bh_invalidate_l1();
    uint32_t used = ck_taken_now(&w->taken);
    if (w->feeds) {
        const uint32_t there = *bh_l1(bh_semaphore_addr(CK_F_USED));
        if (there < used) used = there;
    }
    if (w->fed && used > w->gone) bh_raise(w->self - NN_GROUP, bh_semaphore_addr(CK_F_USED), used - w->gone);
    w->gone = used;

    if (!w->fed && w->asked < CK_LOADS && w->asked - w->came < 2 && w->asked - w->gone < NN_HOLD &&
        (int32_t)(bh_clock() - w->due) >= 0) {
        ck_weights_ask(w);
    }
    const uint32_t came_trid = 1 + w->came % 2;
    const bool ready = w->fed ? (w->came < *bh_l1(bh_semaphore_addr(CK_F_GIVEN)))
                              : (w->came < w->asked && bh_noc_trid_done(came_trid));
    if (ready) {
        const uint32_t from = w->base + (w->came % NN_HOLD) * size;
        if (w->feeds) {
            for (uint32_t at = 0; at < size; at += BH_NOC_MAX_BURST) {
                const uint32_t now = size - at < BH_NOC_MAX_BURST ? size - at : BH_NOC_MAX_BURST;
                ck_write_trid_vc(from + at, bh_core_addr(w->self + NN_GROUP, from + at), now, 0, CHUNK_VC, false);
            }
        }
        bh_cb_push_back(CK_CB_W, CK_WEIGHTS);
        if (w->feeds) bh_tell(w->self + NN_GROUP, bh_semaphore_addr(CK_F_GIVEN), 1);
        ++w->came;
    }
}

typedef struct {
    uint32_t self, y, wide, at, many, gone;
    uint32_t last[BH_NUM_DRAM_BANKS];
} ck_outputs_t;

static void ck_outputs_init(ck_outputs_t *o, uint32_t self) {
    o->self = self;
    o->y = bh_get_common_arg_u32(1);
    o->wide = bh_get_common_arg_u32(2);
    o->at = bh_get_common_arg_u32(3);
    o->many = bh_get_common_arg_u32(4);
    o->gone = 0;
    for (uint32_t b = 0; b < BH_NUM_DRAM_BANKS; ++b) o->last[b] = 0;
    if (CK_BOTH_Y) {
        if (((self % NN_WIDE) < (NN_WIDE + 1) / 2) != (bh_noc_index() == 1)) {
            o->gone = NN_PASSES * NN_TURNS;
            return;
        }
        const uint32_t top = (self / NN_GROUP) * NN_TURNS * NN_ROWS;
        const uint32_t end = top + NN_TURNS * NN_ROWS < NN_TALL ? top + NN_TURNS * NN_ROWS : NN_TALL;
        const uint32_t tail = o->wide % BH_NUM_DRAM_BANKS ? BH_NUM_DRAM_BANKS : 1;
        for (uint32_t pass = 0; pass < NN_PASSES; ++pass) {
            const uint32_t begin = (pass * NN_SHARE + ck_number(self) - NN_FIRST) * CK_OUTPUTS;
            for (uint32_t row = top + tail < end ? end - tail : top; row < end; ++row) {
                for (uint32_t c = 0; c < CK_OUTPUTS && begin + c < o->many; ++c) {
                    const uint32_t tile = row * o->wide + o->at + begin + c;
                    o->last[tile % BH_NUM_DRAM_BANKS] = tile;
                }
            }
        }
    }
}

static void ck_outputs_step(ck_outputs_t *o) {
    const uint32_t all = NN_PASSES * NN_TURNS;
    const uint32_t tiles = NN_ROWS * CK_OUTPUTS;
    if (o->gone == all || bh_cb_pages_available(CK_CB_Y) < tiles) return;
    const uint32_t row = ((o->self / NN_GROUP) * NN_TURNS + o->gone % NN_TURNS) * NN_ROWS;
    const uint32_t begin = ((o->gone / NN_TURNS) * NN_SHARE + ck_number(o->self) - NN_FIRST) * CK_OUTPUTS;
    const bh_dram_accessor_t mem = bh_dram_init(o->y, NN_TILE_Y);
    uint32_t from = bh_cb_read_ptr(CK_CB_Y);
    for (uint32_t r = 0; r < NN_ROWS; ++r) {
        for (uint32_t c = 0; c < CK_OUTPUTS; ++c, from += NN_TILE_Y) {
            if (begin + c < o->many && row + r < NN_TALL) {
                const uint32_t tile = (row + r) * o->wide + o->at + begin + c;
                const bool wait_ack = !CK_BOTH_Y || tile == o->last[tile % BH_NUM_DRAM_BANKS];
                ck_write_trid_vc(from, bh_dram_noc_addr(&mem, tile, 0), NN_TILE_Y, 0, CHUNK_VC, !wait_ack);
            }
        }
    }
    bh_noc_writes_flushed();
    bh_cb_pop_front(CK_CB_Y, tiles);
    ++o->gone;
}

void nn_chunk_io_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t self = bh_me();
    ck_outputs_t y;
    ck_outputs_init(&y, self);
    if (bh_noc_index() == 1) {
        BH_L1_PTR there = bh_l1(bh_semaphore_addr(CK_F_THERE));
        const uint32_t mine = ck_root_of(self);
        ck_taken_t taken;
        ck_taken_init(&taken, CK_CB_X, CK_PIECE);
        for (uint32_t came = 0, free = 0; free < CK_PIECES || (CK_BOTH_Y && y.gone < NN_PASSES * NN_TURNS);) {
            if (CK_BOTH_Y) ck_outputs_step(&y);
            bh_invalidate_l1();
            for (; (int32_t)(*there - came) > 0; ++came) bh_cb_push_back(CK_CB_X, CK_PIECE);
            for (const uint32_t now = ck_taken_now(&taken); free < now; ++free)
                bh_raise(mine, bh_semaphore_addr(CK_F_FREE + free % NN_SLOTS), 1);
        }
        if (CK_BOTH_Y) bh_noc_write_barrier();
        bh_noc_atomic_barrier();
        return;
    }
    ck_weights_t w;
    ck_weights_init(&w, self);
    while (w.gone < CK_LOADS || y.gone < NN_PASSES * NN_TURNS) {
        ck_weights_step(&w);
        ck_outputs_step(&y);
    }
    ck_set_trid(BH_NOC_BUF_RD, 0);
    bh_noc_write_barrier();
    bh_noc_atomic_barrier();
}

// Root NOC 1: bank-grouped reads alternating RD and WR command buffers (WR saved/restored).
static void ck_root_read(void) {
    const uint32_t run = NN_JOINED * NN_BLOCK;
    const uint32_t runs = CK_PIECES / NN_JOINED;
    const uint32_t ahead = NN_STAGE > 1 ? NN_STAGE - 1 : 1;
    const uint32_t across = CK_BLOCKS / NN_STRIPS / NN_JOINED;
    const uint32_t part[2] = {NN_INPUTS0, NN_INPUTS - NN_INPUTS0};
    const uint32_t parts[2] = {NN_PARTS0, NN_PARTS1};
    uint32_t x[2], wide[2], skipped[2];
    for (uint32_t i = 0; i < 2; ++i) {
        x[i] = bh_get_common_arg_u32(2 * i);
        wide[i] = bh_get_common_arg_u32(2 * i + 1);
        skipped[i] = parts[i] ? (*bh_l1(bh_get_common_arg_u32(4)) * parts[i] / NN_CARDS * part[i]) : 0;
    }
    const uint32_t first = (bh_me() / NN_GROUP) * NN_TURNS * NN_ROWS;
    const uint32_t base = bh_cb_write_ptr(CK_CB_READ);
    const uint32_t noc = bh_noc_index();

    // Save WR command buffer state before borrowing it as a second read queue.
    const uint32_t saved_lo = bh_reg_read(BH_NOC_REG(noc, BH_NOC_BUF_WR, BH_NOC_RET_LO));
    const uint32_t saved_mid = bh_reg_read(BH_NOC_REG(noc, BH_NOC_BUF_WR, BH_NOC_RET_MID));
    const uint32_t saved_xy = bh_reg_read(BH_NOC_REG(noc, BH_NOC_BUF_WR, BH_NOC_RET_XY));
    const uint32_t saved_ctrl = bh_reg_read(BH_NOC_REG(noc, BH_NOC_BUF_WR, BH_NOC_CTRL));
    const uint32_t saved_tag = bh_reg_read(BH_NOC_REG(noc, BH_NOC_BUF_WR, BH_NOC_PACKET_TAG));
    bh_noc_set(noc, BH_NOC_BUF_WR, BH_NOC_RET_MID, 0);
    bh_noc_set(noc, BH_NOC_BUF_WR, BH_NOC_RET_XY, bh_reg_read(BH_NOC_REG(noc, BH_NOC_BUF_RD, BH_NOC_RET_XY)));

    uint32_t buf = BH_NOC_BUF_RD;
    for (uint32_t asked = 0, came = 0; came < runs;) {
        if (asked < runs && asked - came < ahead && bh_cb_pages_free(CK_CB_READ) >= (asked - came + 1) * NN_ROWS * run) {
            const uint32_t n = asked++;
            const uint32_t trid = 1 + n % ahead;
            const uint32_t top = first + ((n / across) % NN_TURNS) * NN_ROWS;
            const uint32_t from = ((n / across / NN_TURNS) % NN_STRIPS) * (NN_INPUTS / NN_STRIPS) + (n % across) * run;
            const uint32_t to = base + (n % NN_STAGE) * NN_ROWS * run * NN_TILE_X;
            const uint32_t ctrl = BH_NOC_CMD_RESP_MARKED | BH_NOC_CMD_VC_STATIC | BH_NOC_CMD_VC(CHUNK_VC);
            for (uint32_t b = 0; b < BH_NUM_DRAM_BANKS; ++b) {
                const uint64_t door = bh_dram_bank_addr(noc, b, 0);
                for (uint32_t r = 0; r < NN_ROWS; ++r) {
                    const uint32_t row = top + r < NN_TALL ? top + r : NN_TALL - 1;
                    for (uint32_t i = (from >= NN_INPUTS0 ? 1u : 0u); i < (NN_INPUTS0 < NN_INPUTS ? 2u : 1u); ++i) {
                        const uint32_t before = i ? NN_INPUTS0 : 0;
                        const uint32_t begin = i && from < NN_INPUTS0 ? NN_INPUTS0 : from;
                        const uint32_t end = (i || from + run < NN_INPUTS0) ? from + run : NN_INPUTS0;
                        const uint32_t page = row * wide[i] + skipped[i] + begin - before;
                        const uint32_t lack = (b - page) % BH_NUM_DRAM_BANKS;
                        uint32_t at = (uint32_t)door + x[i] + ((page + lack) / BH_NUM_DRAM_BANKS) * NN_TILE_X;
                        uint32_t there = to + (r * run + begin - from + lack) * NN_TILE_X;
                        for (uint32_t k = begin + lack; k < end;
                             k += BH_NUM_DRAM_BANKS, at += NN_TILE_X, there += BH_NUM_DRAM_BANKS * NN_TILE_X) {
                            bh_noc_buf_wait(noc, buf);
                            bh_noc_set(noc, buf, BH_NOC_CTRL, ctrl);
                            bh_noc_set(noc, buf, BH_NOC_PACKET_TAG, BH_NOC_TAG_TRID(trid));
                            bh_noc_set(noc, buf, BH_NOC_RET_LO, there);
                            bh_noc_set_targ(noc, buf, (door & ~0xFFFFFFFFULL) | at);
                            bh_noc_set(noc, buf, BH_NOC_AT_LEN_BE, NN_TILE_X);
                            bh_noc_set(noc, buf, BH_NOC_CMD_CTRL, 1);
                            ++bh_noc_counts[noc].reads;
                            buf = (buf == BH_NOC_BUF_RD) ? BH_NOC_BUF_WR : BH_NOC_BUF_RD;
                        }
                    }
                }
            }
        }
        if (came < asked && bh_noc_trid_done(1 + came % ahead)) {
            bh_cb_push_back(CK_CB_READ, NN_ROWS * run);
            ++came;
        }
    }
    bh_noc_buf_wait(noc, BH_NOC_BUF_RD);
    bh_noc_buf_wait(noc, BH_NOC_BUF_WR);
    bh_noc_set(noc, BH_NOC_BUF_WR, BH_NOC_RET_LO, saved_lo);
    bh_noc_set(noc, BH_NOC_BUF_WR, BH_NOC_RET_MID, saved_mid);
    bh_noc_set(noc, BH_NOC_BUF_WR, BH_NOC_RET_XY, saved_xy);
    bh_noc_set(noc, BH_NOC_BUF_WR, BH_NOC_CTRL, saved_ctrl);
    bh_noc_set(noc, BH_NOC_BUF_WR, BH_NOC_PACKET_TAG, saved_tag);
    ck_set_trid(BH_NOC_BUF_RD, 0);
}

// Root NOC 0: pipelined multicast of pieces with per-packet transaction IDs.
static void ck_root_give(void) {
    const uint32_t size = CK_PIECE * NN_TILE_X;
    const uint32_t most = (BH_NOC_MAX_BURST / NN_TILE_X) * NN_TILE_X;
    const uint32_t packets = (size + most - 1) / most;
    const uint32_t others = NN_GROUP - 1;
    const uint32_t numbers = 14, of_flags = 15;
    const uint32_t first = bh_me(), last = first + NN_GROUP - 1;
    const uint32_t from = bh_cb_read_ptr(CK_CB_READ), there = bh_semaphore_addr(CK_F_THERE);
    const uint64_t room = bh_mcast_over(first, last, bh_cb_write_ptr(CK_CB_X));
    const uint64_t flag = bh_mcast_over(first, last, there);
    uint32_t full[16];
    for (uint32_t i = 0; i < 16; ++i) ((volatile uint32_t *)full)[i] = 0;
    const uint32_t noc = bh_noc_index();

    uint32_t n = 0, k = 0, sent = 0, landed = 0, told = 0;
    while (told < CK_PIECES) {
        bh_invalidate_l1();
        if (n < CK_PIECES && sent - landed < numbers &&
            (k || (bh_cb_pages_available(CK_CB_READ) >= (n - told + 1) * CK_PIECE &&
                   (int32_t)(*bh_l1(bh_semaphore_addr(CK_F_FREE + n % NN_SLOTS)) - (n / NN_SLOTS) * NN_WORKERS) >= 0))) {
            const uint32_t number = 1 + sent % numbers, at = k * most;
            const uint32_t len = k + 1 == packets ? size - at : most;
            ck_mcast_trid(BH_NOC_BUF_WR, from + (n % (NN_STAGE * NN_JOINED)) * size + at,
                          room + (n % NN_SLOTS) * size + at, len, others, number);
            full[number] = (full[number] + 1 - others) & 255u;
            ++sent;
            if (++k == packets) k = 0, ++n;
        }
        while (landed < sent) {
            const uint32_t id = 1 + landed % numbers;
            if ((bh_noc_status(noc, BH_NIU_OUTSTANDING_ID(id)) & 255u) != full[id]) break;
            ++landed;
        }
        const uint32_t whole = landed / packets;
        if (whole != told && (bh_noc_status(noc, BH_NIU_OUTSTANDING_ID(of_flags)) & 255u) == full[of_flags]) {
            *bh_l1(there) = whole;
            bh_settle(there);
            ck_mcast_trid(BH_NOC_BUF_WR_REG, there, flag, 4, others, of_flags);
            full[of_flags] = (full[of_flags] + 1 - others) & 255u;
            bh_cb_pop_front(CK_CB_READ, (whole - told) * CK_PIECE);
            told = whole;
        }
    }
    bh_noc_write_barrier();
    ck_set_trid(BH_NOC_BUF_WR, 0);
    ck_set_trid(BH_NOC_BUF_WR_REG, 0);
}

void nn_chunk_root_main(uint32_t risc) {
    bh_mover_init(risc);
    if (bh_noc_index()) ck_root_read();
    else ck_root_give();
}

static void ck_activate(uint32_t t, uint32_t operands) {
    (void)t;
    (void)operands;
#if NN_ACT == 1
    bh_sfpu_silu_tile(t);
#elif NN_ACT == 2
    bh_sfpu_relu2_tile(t);
#elif NN_ACT == 3
    bh_sfpu_silu_glu_tile(t, t + 1, t);
#endif
}

void nn_chunk_compute_main(uint32_t risc) {
    bh_compute_init(risc);
    bh_compute_hw_startup(CK_CB_W, CK_CB_X, CK_CB_Y);
    bh_matmul_init(CK_CB_X, CK_CB_W, 0, NN_COLUMNS, 1, NN_BLOCK);
    if (NN_STRIPS > 1) bh_reconfig_pack(CK_CB_SUMS);

    for (uint32_t pass = 0; pass < NN_PASSES * NN_STRIPS; ++pass) {
        const uint32_t strip = NN_PASSES == 1 ? pass : pass % NN_STRIPS;
        for (uint32_t turn = 0; turn < NN_TURNS; ++turn) {
            const bool last = turn + 1 == NN_TURNS;
            bh_tile_regs_acquire();
            if (NN_STRIPS > 1) {
                if (NN_PASSES > 1 && pass && !strip && !turn) bh_reconfig_pack(CK_CB_SUMS);
                if (strip) {
                    const uint32_t n = NN_ROWS * NN_COLUMNS;
                    bh_cb_wait_front(CK_CB_SUMS, n);
                    bh_copy_init(CK_CB_SUMS);
                    for (uint32_t i = 0; i < n; ++i) bh_copy_tile(CK_CB_SUMS, i, i);
                    bh_cb_pop_front(CK_CB_SUMS, n);
                    bh_matmul_init(CK_CB_X, CK_CB_W, 0, NN_COLUMNS, 1, NN_BLOCK);
                }
            }
            for (uint32_t b = 0; b < CK_BLOCKS / NN_STRIPS; ++b) {
                const uint32_t at = last ? 0 : b * CK_WEIGHTS;
                bh_cb_wait_front(CK_CB_X, CK_PIECE);
                bh_cb_wait_front(CK_CB_W, at + CK_WEIGHTS);
                for (uint32_t r = 0; r < NN_ROWS; ++r) {
                    bh_matmul_block(CK_CB_X, CK_CB_W, r * NN_BLOCK, at, r * NN_COLUMNS, NN_COLUMNS, 1, NN_BLOCK);
                }
                bh_cb_pop_front(CK_CB_X, CK_PIECE);
                if (last) bh_cb_pop_front(CK_CB_W, CK_WEIGHTS);
            }
            if (NN_STRIPS > 1 && strip + 1 < NN_STRIPS) {
                const uint32_t n = NN_ROWS * NN_COLUMNS;
                bh_tile_regs_commit();
                bh_cb_reserve_back(CK_CB_SUMS, n);
                bh_tile_regs_wait();
                for (uint32_t t = 0; t < n; ++t) bh_pack_tile(t, CK_CB_SUMS);
                bh_tile_regs_release();
                bh_cb_push_back(CK_CB_SUMS, n);
                continue;
            }
            if (NN_STRIPS > 1 && !turn) bh_reconfig_pack(CK_CB_Y);
            if (!NN_SPLIT) {
                for (uint32_t t = 0; t < NN_ROWS * NN_COLUMNS; t += CK_OPERANDS) ck_activate(t, CK_OPERANDS);
            }
            bh_tile_regs_commit();
            bh_cb_reserve_back(CK_CB_Y, NN_ROWS * CK_OUTPUTS);
            bh_tile_regs_wait();
            if (NN_SPLIT) {
                for (uint32_t t = 0; t < NN_ROWS * NN_COLUMNS; t += CK_OPERANDS) ck_activate(t, CK_OPERANDS);
                if (NN_ACT && bh_is_pack()) bh_tt(BH_TT_STALLWAIT(BH_STALL_PACK, BH_WAIT_SFPU));
            }
            for (uint32_t t = 0; t < NN_ROWS * CK_OUTPUTS; ++t) bh_pack_tile(t * CK_OPERANDS, CK_CB_Y);
            bh_tile_regs_release();
            bh_cb_push_back(CK_CB_Y, NN_ROWS * CK_OUTPUTS);
        }
    }
}

// ============================================================================
// Host-RAM expert carrier (nn_carry.hpp, nn_carry_state.hpp, nn_carry_copy.hpp, nn_carry.cpp, nn_carry_over.cpp)
// ============================================================================

enum {
    CY_USED = BH_CARRY_CORES,
    CY_SLOTS = BH_CARRY_SLOTS,
    CY_NEWS = 16 * NN_POST,
    CY_POST_BYTES = BH_CARRY_POST_BYTES(NN_POST),
    CY_POSTED = CY_SLOTS * CY_POST_BYTES,
    CY_READS = NN_READS ? 1 : 0,
    CY_PARTED = NN_BYTES != NN_WHOLE,
    CY_OFTEN = 32,
    CY_TABLE_BYTES = 16 * NN_EXPERTS,
    CY_PLACES_BYTES = 8 * NN_EXPERTS + 64,
    CY_NOTES = 16,
    CY_ALL = NN_LAYERS * NN_EXPERTS,
    CY_KEPT = NN_RING > NN_SPARE ? NN_RING - NN_SPARE : 1,
    CY_RING = CY_KEPT + NN_SPARE,
    CY_PLACES = CY_RING + NN_SEATS,
    CY_BLOCKS = (CY_PLACES + 31) / 32,
    CY_TURNS = NN_LAYERS > 2 ? NN_LAYERS - 2 : 0,
    CY_NOBODY = 0xFFFFFFFFu,
    CY_FAR = 0xFFFFu,
    CY_HERE = 0xFFFEu,
    CY_OCTAVE = 256,
    CY_HALF = 16,
    CY_LOOK = 32,
    CY_PARTS = 8,
    CY_FEW = 16,
    CY_SOON = 4,
    CY_NEVER = -(1 << 29),
    CY_WORTH = 3 * CY_OCTAVE,
    CY_STEADY = 1167,
    CY_OFTEN_KEY = CY_STEADY - 2 * CY_OCTAVE,
    CY_EVEN = 32,
    CY_TIP = 8,
    CY_ONE = 256,
    CY_ALWAYS = 0xFFu,
    CY_CALM = 0xFEu,
    CY_PICTURES = 0xFDu,
    CY_BURST = BH_NOC_MAX_BURST,
    CY_TOGETHER = CY_READS ? 8 : 1,
    CY_LOADS = CY_READS ? 4 : 2,
    CY_WINDOW = CY_READS ? 8 : 2,
    CY_ISSUES = 32,
    CY_ROUTER_TRID = 15,
    CY_STATE_BYTES = 4 * (CY_ALL + CY_PLACES + 2 * CY_BLOCKS + 2 * NN_LAYERS) +
                     2 * (CY_ALL + NN_SPARE + (NN_SPARE % 2)) + 2 * CY_ALL + ((CY_PLACES + 3) / 4) * 4,
    CY_STAGE_AT = 2 * CY_ALL,
    CY_TABLE_AT = CY_STAGE_AT + ((4 * NN_POST + 15) / 16) * 16,
    CY_PLACES_AT = CY_TABLE_AT + CY_TABLE_BYTES / 4,
    CY_NOTE_AT = CY_PLACES_AT + CY_PLACES_BYTES / 4,
    CY_SPOT_AT = CY_NOTE_AT + 16 * CY_NOTES,
    CY_DUE_AT = CY_SPOT_AT + CY_PLACES,
    CY_JOB_AT = CY_DUE_AT + CY_PLACES,
    CY_WAIT_AT = CY_JOB_AT + 4 * CY_RING,
    CY_PAGE_AT = CY_WAIT_AT + NN_POST,
    CY_STATE_AT = CY_PAGE_AT + NN_LAYERS,
    CY_ORDER_AT = CY_STATE_AT + CY_STATE_BYTES / 4,
    CY_UNITS_AT = CY_ORDER_AT + NN_EXPERTS / 2
};

// log2(2^a + 2^b) - max(a, b) scaled by CY_OCTAVE = 256, sampled every 16 steps.
static const uint16_t cy_together_lut[160] = {
    256, 248, 240, 233, 225, 218, 211, 204, 198, 191, 185, 178, 172, 166, 161, 155,
    150, 144, 139, 134, 130, 125, 120, 116, 112, 108, 104, 100,  96,  93,  89,  86,
     82,  79,  76,  73,  70,  68,  65,  63,  60,  58,  55,  53,  51,  49,  47,  45,
     44,  42,  40,  38,  37,  35,  34,  33,  31,  30,  29,  28,  26,  25,  24,  23,
     22,  21,  21,  20,  19,  18,  17,  17,  16,  15,  15,  14,  13,  13,  12,  12,
     11,  11,  10,  10,  10,   9,   9,   8,   8,   8,   7,   7,   7,   7,   6,   6,
      6,   5,   5,   5,   5,   5,   4,   4,   4,   4,   4,   4,   3,   3,   3,   3,
      3,   3,   3,   3,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,
      1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,
      1,   1,   1,   1,   1,   1,   1,   1,   1,   0,   0,   0,   0,   0,   0,   0,
};

BH_INLINE uint32_t cy_together(uint32_t apart) {
    return apart < 16 * 160 - 8 ? cy_together_lut[(apart + 8) / 16] : 0;
}

BH_INLINE int32_t cy_log2(uint32_t x) {
    const uint32_t lz = (uint32_t)__builtin_clz(x);
    return (int32_t)(CY_OCTAVE * (31 - lz) + ((x << lz) << 1 >> 24));
}

BH_INLINE uint32_t cy_pages_of(uint32_t rows, uint32_t longest) {
    return rows >= 32 * longest ? longest : (rows + 31) / 32;
}

static void cy_order_by_table(BH_L1_PTR table, volatile uint16_t *order) {
    uint16_t begin[130];
    for (uint32_t k = 0; k < 130; ++k) ((volatile uint16_t *)begin)[k] = 0;
    for (uint32_t e = 0; e < NN_EXPERTS; ++e) ++begin[128 - cy_pages_of(table[4 * e + 3], 128) + 1];
    for (uint32_t k = 1; k < 130; ++k) begin[k] = (uint16_t)(begin[k] + begin[k - 1]);
    for (uint32_t e = 0; e < NN_EXPERTS; ++e) order[begin[128 - cy_pages_of(table[4 * e + 3], 128)]++] = (uint16_t)e;
}

static void cy_order_by_lately(uint32_t layer, const volatile uint16_t *where, const volatile uint8_t *lately,
                               volatile uint16_t *order) {
    uint16_t begin[258];
    for (uint32_t k = 0; k < 258; ++k) ((volatile uint16_t *)begin)[k] = 0;
    for (uint32_t e = 0; e < NN_EXPERTS; ++e) {
        const uint32_t w = where[layer * NN_EXPERTS + e] == CY_FAR ? 32u * lately[layer * NN_EXPERTS + e] : 0u;
        ++begin[256 - cy_pages_of(w, 256) + 1];
    }
    for (uint32_t k = 1; k < 258; ++k) begin[k] = (uint16_t)(begin[k] + begin[k - 1]);
    for (uint32_t e = 0; e < NN_EXPERTS; ++e) {
        const uint32_t w = where[layer * NN_EXPERTS + e] == CY_FAR ? 32u * lately[layer * NN_EXPERTS + e] : 0u;
        order[begin[256 - cy_pages_of(w, 256)]++] = (uint16_t)e;
    }
}

typedef struct {
    uint32_t ring, seats, hand, fresh, chair, best, worst;
    int32_t most, least, level;
} cy_kind_t;

typedef struct {
    uint32_t job, piece, count, end;
} cy_load_t;

typedef struct {
    uint32_t me, box, late, counts, marks, buffer;
    BH_L1_PTR away;
    BH_L1_PTR stage;
    BH_L1_PTR table;
    BH_L1_PTR places;
    BH_L1_PTR note;
    BH_L1_PTR spot;
    BH_L1_PTR due;
    BH_L1_PTR job;
    BH_L1_PTR wait;
    BH_L1_PTR page;
    BH_L1_PTR issue;
    volatile uint16_t *order;
    volatile uint8_t *units;
    // State arrays
    BH_L1_PTR key;
    BH_L1_PTR owner;
    BH_L1_PTR of_step;
    BH_L1_PTR of_chunk;
    BH_L1_PTR lean;
    BH_L1_PTR load;
    volatile uint16_t *where, *early;
    volatile uint8_t *lately, *kind, *till;
    cy_kind_t of[NN_KINDS + 1];
    uint32_t time, posts, next, quiet, sweep, until, sight, sort, last;
    uint32_t coming, seat, exchanges, ahead, guesses, foreseen, soon[CY_SOON], pages;
    bool owed, pictures;
    // Copy pipeline
    cy_load_t load_q[CY_LOADS];
    uint32_t begun, sent, ended, cp_job, cp_piece, cp_done;
    bool cp_open, cp_rests;
    // Progress
    uint32_t taken, jobs, done, copied, told, marked;
    uint32_t step_waits, step_told;
    uint32_t chunk_post, chunk_before, chunk_waits, chunk_told;
} cy_t;

static void cy_kind_init(cy_kind_t *k, uint32_t ring, uint32_t seats) {
    k->ring = k->hand = k->fresh = ring;
    k->seats = k->chair = CY_RING + seats;
    k->best = k->worst = CY_NOBODY;
    k->most = k->least = 0;
    k->level = CY_NEVER;
}

static void cy_clear_bits(BH_L1_PTR used) {
    for (uint32_t b = 0; b < CY_BLOCKS; ++b) used[b] = 0;
}
static void cy_use_bit(BH_L1_PTR used, uint32_t place) {
    used[place / 32] = used[place / 32] | (1u << (place % 32));
}
BH_INLINE bool cy_calm(const cy_t *c) { return c->quiet == 2 * NN_LAYERS; }
BH_INLINE bool cy_open(const cy_t *c, uint32_t place) {
    const uint32_t u = c->till[place];
    return u == CY_CALM ? cy_calm(c) : u == CY_PICTURES ? !c->pictures : u >= c->pages;
}
BH_INLINE bool cy_free(const cy_t *c, uint32_t place) {
    return !((c->of_step[place / 32] | c->of_chunk[place / 32]) >> (place % 32) & 1u) && cy_open(c, place);
}
BH_INLINE bool cy_beside(const cy_t *c, uint32_t id) { return c->where[id] >= CY_RING && c->where[id] != CY_FAR; }
BH_INLINE int32_t cy_count(const cy_t *c, uint32_t id) { return (int32_t)(c->key[id] - c->time); }
BH_INLINE bool cy_mine(uint32_t place) { return (place < CY_RING) == (bool)CY_READS; }
BH_INLINE bool cy_comes(const cy_t *c, uint32_t place) { return (int32_t)(c->due[place] - c->done) > 0; }

static void cy_touch(cy_t *c, uint32_t id, int32_t more) {
    const uint32_t now = c->time + (uint32_t)more, was = c->key[id];
    const int32_t apart = (int32_t)(now - was);
    c->key[id] = apart < 0 ? was + cy_together((uint32_t)(-apart)) : now + cy_together((uint32_t)apart);
}

static void cy_weigh(cy_t *c, uint32_t layer, int32_t ring, int32_t seats) {
    int32_t wl = (int32_t)c->lean[layer], wo = (int32_t)c->load[layer];
    c->lean[layer] = (uint32_t)(wl + (CY_ONE * (ring - seats) - wl) / 16);
    c->load[layer] = (uint32_t)(wo + (CY_ONE * (ring + seats) - wo) / 16);
}

static int32_t cy_leans(const cy_t *c, uint32_t id, int32_t part, int32_t some) {
    const int32_t more = (int32_t)c->lean[id / NN_EXPERTS];
    const int32_t most = (int32_t)c->load[id / NN_EXPERTS] / part + some;
    return more > most ? 1 : more < -most ? -1 : 0;
}

static void cy_shift(cy_t *c, uint32_t id, int32_t sign) {
    const int32_t rare = (CY_STEADY - cy_count(c, id)) / CY_OCTAVE;
    if (rare < 9) {
        c->lean[id / NN_EXPERTS] =
            (uint32_t)((int32_t)c->lean[id / NN_EXPERTS] + sign * (2 * CY_ONE >> (rare > 0 ? rare : 0)));
    }
}

static void cy_put(cy_t *c, uint32_t id, uint32_t place) {
    if (c->owner[place] != CY_NOBODY) c->where[c->owner[place]] = CY_FAR;
    c->owner[place] = id;
    c->where[id] = (uint16_t)place;
}

static uint32_t cy_job_pieces(const cy_t *c, uint32_t job) {
    const uint32_t bytes = c->job[4 * (job % CY_RING) + 3] * NN_BYTES;
    return BH_NUM_DRAM_BANKS * ((bytes + CY_BURST - 1) / CY_BURST);
}

static void cy_next_piece(const cy_t *c, uint32_t *job, uint32_t *piece) {
    const uint32_t all = cy_job_pieces(c, *job);
    if ((*piece += CY_USED) >= all) {
        *piece -= all;
        ++(*job);
    }
}

static void cy_read_piece(const cy_t *c, uint32_t job, uint32_t r, uint32_t to, uint32_t trid) {
    BH_L1_PTR j = c->job + 4 * (job % CY_RING);
    if (j[0] == BH_CARRY_NONE) return;
    const uint32_t bytes = j[3] * NN_BYTES;
    const uint32_t offset_in_bank = (r / BH_NUM_DRAM_BANKS) * CY_BURST;
    const uint32_t size = bytes - offset_in_bank < CY_BURST ? bytes - offset_in_bank : CY_BURST;
    const uint32_t whole = j[3] * NN_WHOLE;
    const uint32_t offset = (r % BH_NUM_DRAM_BANKS) * whole + offset_in_bank;
#if NN_SIMULATED
    const uint32_t page = 4096;
    for (uint32_t at = j[1] + offset, left = size, n; left; at += n, to += n, left -= n) {
        n = left < page - at % page ? left : page - at % page;
        const uint64_t addr = bh_dram_bank_addr(bh_noc_index(), (at / page) % BH_NUM_DRAM_BANKS,
                                                j[2] + (at / page / BH_NUM_DRAM_BANKS) * page + (at % page));
        ck_read_trid_vc(addr, to, n, trid, BH_NOC_VC_UNICAST);
    }
#else
    uint64_t src = ((uint64_t)j[2] << 32 | j[1]) + offset;
    uint32_t left = size;
    while (left) {
        uint32_t burst = left < CY_BURST ? left : CY_BURST;
        const uint32_t carry = 0u - (uint32_t)src;
        if (carry && carry < burst) burst = carry;
        const uint32_t noc = bh_noc_index();
        bh_noc_buf_wait(noc, BH_NOC_BUF_RD);
        bh_noc_set(noc, BH_NOC_BUF_RD, BH_NOC_CTRL,
                   BH_NOC_CMD_RESP_MARKED | BH_NOC_CMD_VC_STATIC | BH_NOC_CMD_VC(CHUNK_VC));
        bh_noc_set(noc, BH_NOC_BUF_RD, BH_NOC_PACKET_TAG, BH_NOC_TAG_TRID(trid));
        bh_noc_set(noc, BH_NOC_BUF_RD, BH_NOC_RET_LO, to);
        bh_noc_set(noc, BH_NOC_BUF_RD, BH_NOC_TARG_LO, (uint32_t)src);
        bh_noc_set(noc, BH_NOC_BUF_RD, BH_NOC_TARG_MID, (uint32_t)(src >> 32));
        bh_noc_set(noc, BH_NOC_BUF_RD, BH_NOC_TARG_XY, (uint32_t)NN_PCIE_XY);
        bh_noc_set(noc, BH_NOC_BUF_RD, BH_NOC_AT_LEN_BE, burst);
        bh_noc_set(noc, BH_NOC_BUF_RD, BH_NOC_CMD_CTRL, 1);
        ++bh_noc_counts[noc].reads;
        src += burst;
        to += burst;
        left -= burst;
    }
#endif
}

static uint32_t cy_copies_coming(const cy_t *c) {
    uint32_t n = 0;
    const uint32_t noc = bh_noc_index();
    for (uint32_t k = c->sent; k != c->begun + (uint32_t)c->cp_open; ++k) {
        n += bh_noc_status(noc, BH_NIU_OUTSTANDING_ID(1 + k % CY_LOADS));
    }
    return n;
}

static void cy_copies_step(cy_t *c) {
    c->cp_rests = true;
    bool more = false;
    if (c->ended != c->sent && bh_noc_trid_done(1 + c->ended % CY_LOADS)) {
        const uint32_t end = c->load_q[c->ended++ % CY_LOADS].end;
        more = end != c->cp_done;
        c->cp_done = end;
        c->cp_rests = false;
    }
    if (c->sent != c->begun && bh_noc_trid_done(1 + c->sent % CY_LOADS)) {
        const cy_load_t *l = &c->load_q[c->sent % CY_LOADS];
        const uint32_t trid = 1 + c->sent % CY_LOADS;
        const uint32_t room = c->buffer + (c->sent % CY_LOADS) * CY_TOGETHER * CY_BURST;
        uint8_t last[BH_NUM_DRAM_BANKS] = {0};
        for (uint32_t k = 0, j = l->job, r = l->piece; k < l->count; ++k, cy_next_piece(c, &j, &r)) {
            if (c->job[4 * (j % CY_RING)] != BH_CARRY_NONE) last[r % BH_NUM_DRAM_BANKS] = (uint8_t)(k + 1);
        }
        for (uint32_t k = 0, j = l->job, r = l->piece; k < l->count; ++k, cy_next_piece(c, &j, &r)) {
            BH_L1_PTR jd = c->job + 4 * (j % CY_RING);
            if (jd[0] == BH_CARRY_NONE) continue;
            const uint32_t bank = r % BH_NUM_DRAM_BANKS;
            const uint32_t offset = (r / BH_NUM_DRAM_BANKS) * CY_BURST;
            const uint32_t bytes = jd[3] * NN_BYTES;
            const uint32_t size = bytes - offset < CY_BURST ? bytes - offset : CY_BURST;
            const uint64_t to = bh_dram_bank_addr(bh_noc_index(), bank, jd[0] + offset);
            ck_write_trid_vc(room + k * CY_BURST, to, size, trid, CHUNK_VC, last[bank] != k + 1);
        }
        ck_set_trid(BH_NOC_BUF_WR, 0);
        ++c->sent;
        c->cp_rests = false;
    }
    if (c->begun - c->ended != CY_LOADS && c->cp_job != c->jobs) {
        cy_load_t *l = &c->load_q[c->begun % CY_LOADS];
        if (!c->cp_open) {
            l->job = c->cp_job;
            l->piece = c->cp_piece;
            l->count = 0;
            c->cp_open = true;
        }
        const uint32_t trid = 1 + c->begun % CY_LOADS;
        const uint32_t room = c->buffer + (c->begun % CY_LOADS) * CY_TOGETHER * CY_BURST;
        while (c->cp_job != c->jobs && l->count < CY_TOGETHER &&
               (CY_WINDOW == CY_TOGETHER * CY_LOADS || cy_copies_coming(c) < CY_WINDOW)) {
            cy_read_piece(c, c->cp_job, c->cp_piece, room + l->count++ * CY_BURST, trid);
            cy_next_piece(c, &c->cp_job, &c->cp_piece);
            c->cp_rests = false;
        }
        ck_set_trid(BH_NOC_BUF_RD, 0);
        if (c->cp_job == c->jobs || l->count == CY_TOGETHER) {
            c->load_q[c->begun++ % CY_LOADS].end = c->cp_job;
            c->cp_open = false;
        }
    }
    if (more) {
        for (uint32_t k = 0; k < CY_USED; ++k) {
            bh_noc_semaphore_inc(bh_core_addr(k, c->marks + 16 * c->me), c->cp_done - c->marked);
        }
        c->marked = c->cp_done;
    }
}

static void cy_count_done(cy_t *c) {
    uint32_t least = bh_l1(c->marks)[0];
    for (uint32_t k = 1; k < CY_USED; ++k) {
        const uint32_t his = bh_l1(c->marks + 16 * k)[0];
        if ((int32_t)(his - least) < 0) least = his;
    }
    c->done = least;
}

static void cy_routers_know(void) {
    while (!bh_noc_trid_done(CY_ROUTER_TRID)) {}
}

static void cy_tell_routers(cy_t *c, uint32_t id) {
    if (!NN_SEATS || c->me) return;
    if (c->told && c->told % CY_NOTES == 0) cy_routers_know();
    const uint32_t place = c->where[id];
    const uint32_t to = c->page[id / NN_EXPERTS] + 8 * (id % NN_EXPERTS);
    BH_L1_PTR x = c->note + 16 * (c->told++ % CY_NOTES) + (to % 64) / 4;
    x[0] = place == CY_FAR ? bh_carry_away(c->units[id], !CY_READS)
                           : !cy_mine(place) ? 0
                           : CY_READS ? BH_CARRY_NONE
                           : c->spot[place];
    x[1] = (place == CY_FAR ? CY_READS : cy_mine(place)) ? c->units[id] : 0;
    bh_settle((uint32_t)(uintptr_t)(x + 1));
    ck_write_trid_vc((uint32_t)(uintptr_t)x, bh_dram_bank_addr(bh_noc_index(), 0, to), 8, CY_ROUTER_TRID, CHUNK_VC,
                     false);
    ck_set_trid(BH_NOC_BUF_WR, 0);
}

static void cy_give_up(cy_t *c, uint32_t place, uint32_t id) {
    if (cy_mine(place) && c->jobs - c->due[place] < CY_RING) {
        c->job[4 * ((c->due[place] - 1) % CY_RING)] = BH_CARRY_NONE;
    }
    if (id != CY_NOBODY) cy_tell_routers(c, id);
}

static void cy_finish_place(cy_t *c, uint32_t place) {
    while (cy_comes(c, place)) {
        bh_invalidate_l1();
        cy_copies_step(c);
        cy_count_done(c);
    }
}

static void cy_copy_to(cy_t *c, uint32_t id, uint32_t place) {
    while (c->jobs - c->cp_done >= CY_RING) cy_copies_step(c);
    BH_L1_PTR to = c->job + 4 * (c->jobs % CY_RING);
    to[0] = c->spot[place];
    to[1] = c->away[2 * id];
    to[2] = c->away[2 * id + 1];
    to[3] = c->units[id];
    ++c->jobs;
    c->copied += c->units[id];
}

static void cy_bring(cy_t *c, uint32_t id, uint32_t place) {
    const uint32_t gone = c->owner[place];
    cy_put(c, id, place);
    if (gone != id) {
        if (cy_mine(place)) {
            cy_finish_place(c, place);
            cy_copy_to(c, id, place);
            c->due[place] = c->jobs;
        }
        if (gone != CY_NOBODY) cy_tell_routers(c, gone);
    }
    cy_tell_routers(c, id);
}

static uint32_t cy_least_used(const cy_t *c, uint32_t *at, uint32_t first, uint32_t end) {
    uint32_t best = CY_NOBODY;
    int32_t least = 0;
    for (uint32_t i = first, looked = 0; i < end && looked < CY_LOOK; ++i) {
        const uint32_t place = *at < end ? *at : first;
        *at = place + 1;
        if (!cy_free(c, place)) continue;
        const uint32_t id = c->owner[place];
        if (id == CY_NOBODY) return place;
        if (place >= CY_RING && id == c->coming) continue;
        const int32_t cnt = cy_count(c, id);
        if (!looked++ || cnt < least) {
            best = place;
            least = cnt;
        }
    }
    return best;
}

static uint32_t cy_find_of(cy_t *c, uint32_t k) {
    const uint32_t end = (k + 1 == NN_KINDS && cy_calm(c)) ? CY_RING : c->of[k + 1].ring;
    const uint32_t place = cy_least_used(c, &c->of[k].hand, c->of[k].ring, end);
    if (place == CY_NOBODY) return place;
    if (c->owner[place] == CY_NOBODY) c->of[k].level = CY_NEVER;
    else {
        const int32_t cnt = cy_count(c, c->owner[place]);
        if (c->of[k].level == CY_NEVER) c->of[k].level = cnt;
        else c->of[k].level += (cnt - c->of[k].level) / 4;
    }
    return place;
}

static uint32_t cy_find(cy_t *c, uint32_t id) {
    for (uint32_t k = c->kind[id]; k < NN_KINDS; ++k) {
        const uint32_t p = cy_find_of(c, k);
        if (p != CY_NOBODY) return p;
    }
    return CY_RING;
}

static uint32_t cy_find_seat(cy_t *c, uint32_t id) {
    if (id == c->coming) return c->seat;
    for (uint32_t k = c->kind[id]; k < NN_KINDS; ++k) {
        const uint32_t p = cy_least_used(c, &c->of[k].chair, c->of[k].seats, c->of[k + 1].seats);
        if (p != CY_NOBODY) return p;
    }
    return CY_PLACES;
}

static uint32_t cy_spare(cy_t *c) {
    for (uint32_t i = 0; i < NN_SPARE; ++i) {
        const uint32_t place = c->next;
        c->next = c->next + 1 == CY_RING ? CY_KEPT : c->next + 1;
        if (cy_free(c, place)) return place;
    }
    return CY_RING;
}

static uint32_t cy_find_for_chunk(cy_t *c, bool often, uint32_t id) {
    const uint32_t k = c->kind[id], end = c->of[k + 1].ring;
    uint32_t *fresh = &c->of[k].fresh;
    while (*fresh < end && !(c->owner[*fresh] == CY_NOBODY && cy_open(c, *fresh))) ++(*fresh);
    if (*fresh < end) return *fresh;
    uint32_t place = often ? cy_find_of(c, k) : CY_NOBODY;
    if (place == CY_NOBODY) place = cy_spare(c);
    return place == CY_RING ? cy_find(c, id) : place;
}

static void cy_tell(const cy_t *c, uint32_t first, uint32_t count) {
    for (uint32_t k = c->me; k < NN_ALL; k += CY_USED) {
        ck_write_trid_vc((uint32_t)(uintptr_t)(c->stage + 4 * first), bh_core_addr(k, c->late + 16 * first),
                         16 * count, 0, CHUNK_VC, false);
    }
}

static void cy_tell_news(const cy_t *c) {
    BH_L1_PTR x = c->issue + 4 * (c->chunk_told % CY_ISSUES);
    x[0] = c->chunk_post + 1;
    x[1] = c->chunk_told;
    bh_settle((uint32_t)(uintptr_t)(x + 1));
    for (uint32_t k = c->me; k < NN_ALL; k += CY_USED) {
        ck_write_trid_vc((uint32_t)(uintptr_t)x, bh_core_addr(k, c->late + CY_NEWS), 16, 0, CHUNK_VC, false);
    }
}

static void cy_tell_done(cy_t *c) {
    if (c->step_told == c->step_waits && c->chunk_told == c->chunk_waits) return;
    cy_count_done(c);
    while (c->step_told < c->step_waits && !cy_comes(c, c->wait[c->step_told] >> 16)) {
        cy_tell(c, c->wait[c->step_told++] & 0xFFFFu, 1);
    }
    const uint32_t n = c->done - c->chunk_before;
    if (c->chunk_told == c->chunk_waits || n == c->chunk_told) return;
    c->chunk_told = n < c->chunk_waits ? n : c->chunk_waits;
    cy_tell_news(c);
}

static void cy_close(cy_t *c) {
    for (uint32_t p = 0; p < CY_PLACES; ++p) {
        const uint32_t id = c->owner[p];
        if (id == CY_NOBODY || cy_open(c, p)) continue;
        c->owner[p] = CY_NOBODY;
        if (id == c->coming && p == c->seat) c->coming = CY_NOBODY;
        else c->where[id] = CY_FAR;
        cy_give_up(c, p, id);
    }
}

static void cy_go_on(cy_t *c, uint32_t some) {
    if (NN_SEATS == 0) {
        (void)some;
        return;
    }
    uint32_t p = c->sight;
    if (p < CY_RING) {
        const uint32_t end = c->until * CY_RING / CY_PARTS;
        for (; p < end && some; ++p, --some) {
            const uint32_t id = c->owner[p];
            if (id == CY_NOBODY || id == c->coming) continue;
            const int32_t cnt = cy_count(c, id);
            cy_kind_t *k = &c->of[NN_KINDS > 1 ? c->kind[id] : 0];
            if (cnt < k->level) continue;
            const int32_t first = 1 << 24;
            const int32_t to = cy_leans(c, id, CY_EVEN, 0);
            const int32_t by = to > 0 ? first + cnt : to < 0 ? -first - cnt : cnt;
            if (k->best == CY_NOBODY || by > k->most) {
                k->best = id;
                k->most = by;
            }
        }
        c->sight = p;
        if (p < end) return;
        p = CY_RING + c->sweep * NN_SEATS / CY_PARTS;
    }
    const uint32_t end = CY_RING + c->until * NN_SEATS / CY_PARTS;
    for (; p < end && some; ++p, --some) {
        while (p >= c->of[c->sort + 1].seats) ++c->sort;
        cy_kind_t *k = &c->of[c->sort];
        if (!cy_open(c, p) || (c->coming != CY_NOBODY && p == c->seat)) continue;
        int32_t cnt = c->owner[p] == CY_NOBODY ? CY_NEVER : cy_count(c, c->owner[p]);
        if (cnt > CY_OFTEN_KEY && cy_leans(c, c->owner[p], CY_TIP, 2 * CY_ONE) < 0 &&
            c->owner[p] / NN_EXPERTS != c->last) {
            cnt = CY_NEVER - 1 - cnt;
        }
        if (k->worst == CY_NOBODY || cnt < k->least) {
            k->worst = p;
            k->least = cnt;
        }
    }
    c->sight = p;
    if (p < end) return;
    c->owed = false;
    c->sweep = c->until;
    if (c->sweep < CY_PARTS) return;
    c->sweep = 0;

    if (c->coming != CY_NOBODY) {
        if (c->where[c->coming] < CY_RING) c->owner[c->where[c->coming]] = CY_NOBODY;
        c->where[c->coming] = (uint16_t)c->seat;
        while (!c->me && cy_mine(c->seat) && cy_comes(c, c->seat)) {
            bh_invalidate_l1();
            cy_copies_step(c);
            cy_count_done(c);
        }
        cy_tell_routers(c, c->coming);
        c->coming = CY_NOBODY;
    }
    uint32_t which = NN_KINDS;
    int32_t gain = 0;
    for (uint32_t k = 0; k < NN_KINDS; ++k) {
        const uint32_t best = c->of[k].best, worst = c->of[k].worst;
        if (best == CY_NOBODY || worst == CY_NOBODY || c->where[best] >= CY_RING || !cy_free(c, worst)) continue;
        const bool tips = c->of[k].least < CY_NEVER;
        const int32_t more = tips ? -c->of[k].least
                                  : c->of[k].level - (c->owner[worst] == CY_NOBODY ? CY_NEVER : cy_count(c, c->owner[worst]));
        if ((tips || more >= CY_WORTH) && (which == NN_KINDS || more > gain)) {
            which = k;
            gain = more;
        }
    }
    if (which != NN_KINDS) {
        c->coming = c->of[which].best;
        c->seat = c->of[which].worst;
        ++c->exchanges;
        const uint32_t gone = c->owner[c->seat];
        c->owner[c->seat] = c->coming;
        cy_shift(c, c->coming, -1);
        if (gone != CY_NOBODY) {
            c->where[gone] = CY_FAR;
            cy_shift(c, gone, 1);
        }
        if (cy_mine(c->seat)) {
            cy_finish_place(c, c->seat);
            cy_copy_to(c, c->coming, c->seat);
            c->due[c->seat] = c->jobs;
        }
        if (gone != CY_NOBODY) cy_tell_routers(c, gone);
    }
    if (!c->owed) cy_routers_know();
}

static void cy_init(cy_t *c) {
    c->me = bh_get_arg_u32(0);
    c->box = bh_get_common_arg_u32(1);
    c->late = bh_get_common_arg_u32(2);
    c->counts = bh_get_common_arg_u32(3);
    c->marks = bh_get_common_arg_u32(4);
    c->buffer = bh_get_common_arg_u32(5);
    BH_L1_PTR base = bh_l1(bh_get_common_arg_u32(6));
    c->away = base;
    c->stage = base + CY_STAGE_AT;
    c->table = base + CY_TABLE_AT;
    c->places = base + CY_PLACES_AT;
    c->note = base + CY_NOTE_AT;
    c->spot = base + CY_SPOT_AT;
    c->due = base + CY_DUE_AT;
    c->job = base + CY_JOB_AT;
    c->wait = base + CY_WAIT_AT;
    c->page = base + CY_PAGE_AT;
    c->order = (volatile uint16_t *)(base + CY_ORDER_AT);
    c->units = (volatile uint8_t *)(base + CY_UNITS_AT);
    c->issue = bh_l1(bh_get_common_arg_u32(10));

    c->key = base + CY_STATE_AT;
    c->owner = c->key + CY_ALL;
    c->of_step = c->owner + CY_PLACES;
    c->of_chunk = c->of_step + CY_BLOCKS;
    c->lean = c->of_chunk + CY_BLOCKS;
    c->load = c->lean + NN_LAYERS;
    c->where = (volatile uint16_t *)(c->load + NN_LAYERS);
    c->early = c->where + CY_ALL;
    c->lately = (volatile uint8_t *)(c->early + NN_SPARE + (NN_SPARE % 2));
    c->kind = c->lately + CY_ALL;
    c->till = c->kind + CY_ALL;

    c->time = 64 * CY_OCTAVE;
    c->posts = 0;
    c->next = CY_KEPT;
    c->quiet = 0;
    c->sweep = c->until = 0;
    c->owed = false;
    c->sight = c->sort = c->last = 0;
    c->coming = CY_NOBODY;
    c->seat = c->exchanges = c->ahead = c->guesses = c->foreseen = 0;
    c->pages = CY_ALWAYS;
    c->pictures = false;
    c->begun = c->sent = c->ended = c->cp_job = c->cp_done = 0;
    c->cp_piece = c->me;
    c->cp_open = false;
    c->cp_rests = true;
    c->taken = c->jobs = c->done = c->copied = c->told = c->marked = 0;
    c->step_waits = c->step_told = 0;
    c->chunk_post = c->chunk_before = c->chunk_waits = c->chunk_told = 0;

    for (uint32_t i = 0; i < CY_ALL; ++i) c->key[i] = 0, c->lately[i] = 0, c->kind[i] = 0;
    for (uint32_t p = 0; p < CY_PLACES; ++p) c->owner[p] = CY_NOBODY, c->till[p] = CY_ALWAYS, c->due[p] = 0;
    for (uint32_t k = 0; k < NN_SPARE; ++k) c->early[k] = 0;
    for (uint32_t l = 0; l < NN_LAYERS; ++l) c->lean[l] = c->load[l] = 0;
    for (uint32_t s = 0; s < CY_SOON; ++s) c->soon[s] = 0;
    cy_clear_bits(c->of_step);
    cy_clear_bits(c->of_chunk);
    for (uint32_t k = 0; k <= NN_KINDS; ++k) cy_kind_init(&c->of[k], k ? CY_KEPT : 0, k ? NN_SEATS : 0);

    const bh_dram_accessor_t far = bh_dram_init(bh_get_common_arg_u32(7), 8 * NN_EXPERTS);
    const bh_dram_accessor_t spots = bh_dram_init(bh_get_common_arg_u32(8), NN_PLACES);
    for (uint32_t l = 0; l < NN_LAYERS; ++l) {
        bh_dram_read_page(&far, l, (uint32_t)(uintptr_t)(c->away + 2 * l * NN_EXPERTS));
    }
    bh_dram_read_page(&spots, 0, c->buffer);
    bh_noc_read_barrier();

    for (uint32_t i = 0; i < CY_ALL; ++i) {
        c->where[i] = (c->away[2 * i] == BH_CARRY_NONE && c->away[2 * i + 1] == BH_CARRY_NONE) ? CY_HERE : CY_FAR;
    }
    BH_L1_PTR from = bh_l1(c->buffer);
    BH_L1_PTR sizes = from + CY_RING + 2 * NN_SEATS + NN_LAYERS;
    BH_L1_PTR room = sizes + 2 * (NN_KINDS + 1);
    const volatile uint8_t *theirs = (const volatile uint8_t *)(room + NN_KINDS);
    const volatile uint8_t *tills = theirs + CY_ALL;
    for (uint32_t p = 0; p < CY_PLACES; ++p) c->spot[p] = from[p];
    for (uint32_t l = 0; l < NN_LAYERS; ++l) c->page[l] = from[CY_RING + 2 * NN_SEATS + l];
    for (uint32_t k = 0; k <= NN_KINDS; ++k) cy_kind_init(&c->of[k], sizes[k], sizes[NN_KINDS + 1 + k]);
    for (uint32_t i = 0; i < CY_ALL; ++i) {
        c->units[i] = theirs[i];
        uint32_t k = 0;
        while (k + 1 < NN_KINDS && room[k] < theirs[i]) ++k;
        c->kind[i] = (uint8_t)k;
    }
    for (uint32_t p = 0; p < CY_PLACES; ++p) c->till[p] = tills[p];
    for (uint32_t q = 0; q < NN_SEATS; ++q) {
        if (from[CY_RING + NN_SEATS + q] != CY_NOBODY) cy_put(c, from[CY_RING + NN_SEATS + q], CY_RING + q);
    }
}

static void cy_take_step(cy_t *c, uint32_t layer, uint32_t count, volatile uint16_t *name) {
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t id = layer * NN_EXPERTS + name[i], place = c->where[id];
        if (!c->me) bh_l1(c->counts)[id] = bh_l1(c->counts)[id] + 1;
        if (place < CY_HERE) cy_use_bit(c->of_step, place);
    }
    uint32_t index = 0, here = 0, waits = 0, missing = 0;
    uint32_t on_way[(NN_POST + 31) / 32] = {0};
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t id = layer * NN_EXPERTS + name[i];
        uint32_t place = c->where[id];
        const bool new_here = place == CY_FAR;
        if (new_here) {
            place = (NN_SLOW && layer < CY_TURNS && bh_carry_slowly(missing++)) ? cy_find_seat(c, id) : cy_find(c, id);
            cy_bring(c, id, place);
            cy_use_bit(c->of_step, place);
            cy_copies_step(c);
        }
        if (!cy_mine(place) || (place >= CY_RING && !new_here)) continue;
        if (cy_comes(c, place)) {
            uint32_t w = waits++;
            for (; w && (int32_t)(c->due[c->wait[w - 1] >> 16] - c->due[place]) > 0; --w) c->wait[w] = c->wait[w - 1];
            c->wait[w] = index | (place << 16);
            on_way[index / 32] |= 1u << (index % 32);
        } else {
            ++here;
        }
        BH_L1_PTR x = c->stage + 4 * index++;
        x[0] = c->taken + 1;
        x[1] = c->spot[place];
        x[2] = CY_PARTED ? c->away[2 * id] : 0;
        x[3] = CY_PARTED ? c->away[2 * id + 1] : 0;
    }
    c->step_waits = waits;
    c->step_told = 0;
    if (index) bh_settle((uint32_t)(uintptr_t)(c->stage + 4 * index - 1));
    if (here) {
        for (uint32_t i = 0; i < index;) {
            uint32_t end = i;
            while (end < index && !(on_way[end / 32] >> (end % 32) & 1u)) ++end;
            if (end > i) cy_tell(c, i, end - i);
            i = end + 1;
        }
    }
    uint32_t on_seats = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t id = layer * NN_EXPERTS + name[i];
        cy_touch(c, id, 0);
        if (cy_beside(c, id)) ++on_seats;
    }
    cy_weigh(c, layer, (int32_t)(count - on_seats), (int32_t)on_seats);
    if (++c->posts == NN_LAYERS) {
        c->posts = 0;
        c->time += CY_OCTAVE / CY_HALF;
    }
    if (c->quiet < 2 * NN_LAYERS) ++c->quiet;
    if (NN_SEATS && layer < CY_TURNS) {
        if (!c->sweep) {
            for (uint32_t k = 0; k < NN_KINDS; ++k) c->of[k].best = c->of[k].worst = CY_NOBODY;
        }
        const uint32_t some = count < CY_FEW ? 1u : 2u, left = CY_PARTS - c->sweep;
        c->owed = true;
        c->sight = c->sweep * CY_RING / CY_PARTS;
        c->sort = 0;
        c->until = c->sweep + (some < left ? some : left);
        c->last = (layer + (left - 1) / some) % (CY_TURNS ? CY_TURNS : 1);
    }
}

static void cy_drop_early_unless_chunk(cy_t *c, uint32_t layer, bool drop_all) {
    for (uint32_t k = 0; k < c->ahead; ++k) {
        const uint32_t place = c->early[k], id = c->owner[place];
        if (id != CY_NOBODY) {
            if (!drop_all && id / NN_EXPERTS == layer && c->table[4 * (id % NN_EXPERTS) + 3]) continue;
            c->where[id] = CY_FAR;
            c->owner[place] = CY_NOBODY;
        }
        cy_give_up(c, place, id);
    }
    c->ahead = 0;
}

static void cy_take_chunk(cy_t *c, uint32_t layer, uint32_t theirs, uint32_t rows, uint32_t from) {
    const uint32_t here = (uint32_t)(uintptr_t)c->places;
    uint32_t last = here;
    bh_noc_async_read(bh_dram_bank_addr(bh_noc_index(), 0, theirs), here, CY_PLACES_BYTES);
    bh_noc_async_read(bh_dram_bank_addr(bh_noc_index(), 0, from), (uint32_t)(uintptr_t)c->table, CY_TABLE_BYTES);
    bh_noc_read_barrier();

    uint32_t unseats[(NN_EXPERTS + 31) / 32] = {0};
    if (NN_SEATS) {
        for (uint32_t e = 0; e < NN_EXPERTS; ++e) {
            const uint32_t id = layer * NN_EXPERTS + e;
            if (c->table[4 * e + 3] && cy_calm(c) && cy_beside(c, id) && c->till[c->where[id]] == CY_CALM) {
                unseats[e / 32] |= 1u << (e % 32);
            }
        }
    }
    cy_clear_bits(c->of_chunk);
    const bool closes = cy_calm(c);
    c->quiet = 0;
    if (closes) cy_close(c);
    cy_drop_early_unless_chunk(c, layer, false);

    while (c->done != c->jobs) {
        bh_invalidate_l1();
        cy_copies_step(c);
        cy_count_done(c);
    }
    c->chunk_before = c->done;
    for (uint32_t e = 0; e < NN_EXPERTS; ++e) {
        const uint32_t id = layer * NN_EXPERTS + e, many = c->table[4 * e + 3], place = c->where[id];
        c->lately[id] = (uint8_t)(many < 255 ? many : 255);
        if (!many) continue;
        if (!c->me) bh_l1(c->counts)[id] = bh_l1(c->counts)[id] + many;
        if (place < CY_HERE) {
            cy_use_bit(c->of_chunk, place);
            const uint32_t n = c->units[id];
            c->places[2 * e] = c->spot[place] | (uint32_t)(CY_PARTED && place < CY_RING);
            c->places[2 * e + 1] = !cy_mine(place) ? 0
                                 : cy_comes(c, place) ? (n | ((c->due[place] - c->done) << 16))
                                 : n;
            last = (uint32_t)(uintptr_t)(c->places + 2 * e + 1);
        }
        cy_touch(c, id, cy_log2(many) - cy_log2(rows) + CY_STEADY);
    }
    cy_order_by_table(c->table, c->order);
    for (uint32_t k = 0; k < NN_EXPERTS; ++k) {
        const uint32_t e = c->order[k], id = layer * NN_EXPERTS + e, n = c->table[4 * e + 3];
        if (!n) break;
        if (c->where[id] != CY_FAR) continue;
        const uint32_t place = (unseats[e / 32] >> (e % 32) & 1u) ? cy_find_seat(c, id)
                                                                 : cy_find_for_chunk(c, n * CY_OFTEN >= rows, id);
        cy_bring(c, id, place);
        cy_use_bit(c->of_chunk, place);
        const uint32_t u = c->units[id];
        c->places[2 * e] = c->spot[place] | (uint32_t)(CY_PARTED && place < CY_RING);
        c->places[2 * e + 1] = !cy_mine(place) ? 0
                             : cy_comes(c, place) ? (u | ((c->due[place] - c->done) << 16))
                             : u;
        last = (uint32_t)(uintptr_t)(c->places + 2 * e + 1);
        if (k % 8 == 7) cy_copies_step(c);
    }
    bh_settle(last);
    bh_noc_async_write(here, bh_dram_bank_addr(bh_noc_index(), c->me, bh_get_common_arg_u32(9)), CY_PLACES_BYTES);
    bh_noc_write_barrier();
    c->chunk_post = c->taken;
    c->chunk_waits = c->jobs - c->chunk_before;
    c->chunk_told = 0;
    cy_tell_news(c);
    for (uint32_t k = 0; k < 4; ++k) cy_copies_step(c);

    if (layer + 1 < NN_LAYERS) {
        const uint32_t nl = layer + 1;
        cy_order_by_lately(nl, c->where, c->lately, c->order);
        for (uint32_t k = 0; k < NN_EXPERTS && c->ahead < NN_SPARE; ++k) {
            const uint32_t id = nl * NN_EXPERTS + c->order[k];
            if (c->where[id] != CY_FAR || !c->lately[id]) break;
            const uint32_t place = cy_spare(c);
            if (place == CY_RING) break;
            cy_use_bit(c->of_chunk, place);
            c->early[c->ahead++] = (uint16_t)place;
            ++c->guesses;
            cy_bring(c, id, place);
            cy_copies_step(c);
            cy_tell_done(c);
        }
    }
}

static void cy_take(cy_t *c, BH_L1_PTR post) {
    const uint32_t what = post[0], count = post[1];
    volatile uint16_t *name = (volatile uint16_t *)(post + 2);
    cy_count_done(c);
    if ((what & (BH_CARRY_CHUNK | BH_CARRY_GUESS)) == BH_CARRY_GUESS) {
        const uint32_t layer = what & ~BH_CARRY_GUESS;
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t place = c->where[layer * NN_EXPERTS + name[i]];
            if (place < CY_HERE) cy_use_bit(c->of_step, place);
        }
        for (uint32_t i = 0; i < count && c->foreseen < CY_SOON; ++i) {
            const uint32_t id = layer * NN_EXPERTS + name[i];
            if (c->where[id] != CY_FAR) continue;
            const uint32_t place = cy_find(c, id);
            if (place == CY_RING) break;
            cy_use_bit(c->of_step, place);
            c->soon[c->foreseen++] = place;
            ++c->guesses;
            cy_bring(c, id, place);
            cy_copies_step(c);
            cy_tell_done(c);
        }
        cy_routers_know();
        return;
    }
    cy_clear_bits(c->of_step);
    bh_noc_writes_flushed();
    for (uint32_t k = 0; k < c->foreseen; ++k) {
        const uint32_t place = c->soon[k], id = c->owner[place];
        if (id == CY_NOBODY) continue;
        bool wanted = false;
        if (!(what & BH_CARRY_CHUNK)) {
            for (uint32_t i = 0; i < count; ++i) {
                if (what * NN_EXPERTS + name[i] == id) {
                    wanted = true;
                    break;
                }
            }
        }
        if (wanted) continue;
        c->where[id] = CY_FAR;
        c->owner[place] = CY_NOBODY;
        cy_give_up(c, place, id);
    }
    c->foreseen = 0;

    if (what == BH_CARRY_OVER) {
        cy_clear_bits(c->of_chunk);
        cy_drop_early_unless_chunk(c, 0, true);
    } else if (what == BH_CARRY_LEND) {
        c->pages = count & 255u;
        c->pictures = (count & 256u) != 0;
        cy_close(c);
        for (uint32_t p = 0; p < CY_PLACES; ++p) {
            if (!cy_open(c, p)) cy_finish_place(c, p);
        }
    } else if (what & BH_CARRY_CHUNK) {
        cy_take_chunk(c, what & ~BH_CARRY_CHUNK, count, post[2], post[3]);
    } else {
        cy_take_step(c, what, count, name);
    }
    cy_routers_know();
}

void nn_carry_main(uint32_t risc) {
    bh_mover_init(risc);
    cy_t c;
    cy_init(&c);
    BH_L1_PTR stop = bh_l1(bh_get_common_arg_u32(0));
    BH_L1_PTR posted = bh_l1(c.box + CY_POSTED);
    for (;;) {
        bh_invalidate_l1();
        if (posted[0] != c.taken) {
            while (c.owed) {
                bh_invalidate_l1();
                cy_copies_step(&c);
                cy_tell_done(&c);
                cy_go_on(&c, 16);
            }
            cy_take(&c, bh_l1(c.box + (c.taken % CY_SLOTS) * CY_POST_BYTES));
            ++c.taken;
            if (!c.owed) {
                posted[1] = c.jobs;
                posted[2] = c.exchanges;
                posted[4] = c.guesses;
                posted[5] = c.copied;
                posted[3] = c.taken;
            }
        }
        cy_copies_step(&c);
        cy_tell_done(&c);
        if (c.owed && c.cp_rests) {
            cy_go_on(&c, 16);
            if (!c.owed) {
                posted[1] = c.jobs;
                posted[2] = c.exchanges;
                posted[4] = c.guesses;
                posted[5] = c.copied;
                posted[3] = c.taken;
            }
        }
        if (stop[0]) break;
    }
    if (c.cp_open) {
        c.load_q[c.begun++ % CY_LOADS].end = c.cp_job;
        c.cp_open = false;
    }
    while (c.begun != c.ended) cy_copies_step(&c);
    bh_noc_read_barrier();
    bh_noc_write_barrier();
    bh_noc_atomic_barrier();
    stop[1] = 1;
}

void nn_carry_over_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t box = bh_get_common_arg_u32(0), post = bh_cb_write_ptr(0);
    // Aside cores are addressed in logical order starting from core 0 in the carrier grid.
    bh_noc_async_read(bh_core_addr(0, box + CY_POSTED), post, 16);
    bh_noc_read_barrier();
    const uint32_t n = bh_l1(post)[0];
    bh_l1(post)[0] = BH_CARRY_OVER;
    bh_settle(post);
    for (uint32_t k = 0; k < CY_USED; ++k) {
        bh_noc_async_write(post, bh_core_addr(k, box + (n % CY_SLOTS) * CY_POST_BYTES), 64);
    }
    bh_noc_write_barrier();
    for (uint32_t k = 0; k < CY_USED; ++k) {
        bh_noc_semaphore_inc(bh_core_addr(k, box + CY_POSTED), 1);
    }
    bh_noc_atomic_barrier();
}
