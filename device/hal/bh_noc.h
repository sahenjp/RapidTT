// NOC data movement for BRISC and NCRISC: reads, writes, multicasts, atomics and their barriers.
//
// A transfer returns before it is done. Coordinates are those of the NOC's ID translation, the same on
// both NOCs. bh_mover_init() of bh_cb.h has to run first.
#ifndef BH_NOC_H
#define BH_NOC_H

#include "bh_regs.h"

// Responses that this RISC waits for, compared with the counters of the NOC interface.
typedef struct {
    uint32_t reads, writes_sent, writes_acked, atomics;
} bh_noc_counts_t;
BH_STATE bh_noc_counts_t bh_noc_counts[BH_NUM_NOCS];

BH_INLINE uint32_t bh_noc_index(void) {
#ifdef BH_NOC_INDEX
    return BH_NOC_INDEX;
#else
    return bh_risc_id() == BH_RISC_NCRISC;
#endif
}

// ---- Arguments and place of this core ----
BH_INLINE uint32_t bh_get_arg_addr(uint32_t i) { return bh_launch()->arg_ptr[bh_risc_id()] + 4 * i; }
BH_INLINE uint32_t bh_get_common_arg_addr(uint32_t i) { return bh_launch()->common_arg_ptr[bh_risc_id()] + 4 * i; }
BH_INLINE uint32_t bh_get_arg_u32(uint32_t i) { return *bh_l1(bh_get_arg_addr(i)); }
BH_INLINE uint32_t bh_get_common_arg_u32(uint32_t i) { return *bh_l1(bh_get_common_arg_addr(i)); }
BH_INLINE uint32_t bh_logical_x(void) { return bh_launch()->logical_x; }
BH_INLINE uint32_t bh_logical_y(void) { return bh_launch()->logical_y; }
BH_INLINE uint32_t bh_semaphore_addr(uint32_t id) { return bh_launch()->sem_base + id * BH_SEM_STRIDE; }

// ---- Addresses ----
BH_INLINE uint64_t bh_noc_xy_addr(uint32_t xy, uint32_t address) {
    return (uint64_t)(xy << (BH_NOC_COORD_SHIFT - 32)) << 32 | address;
}
BH_INLINE uint64_t bh_noc_addr(uint32_t x, uint32_t y, uint32_t address) {
    return bh_noc_xy_addr(y << BH_NOC_COORD_BITS | x, address);
}
// The rectangle from the first to the last corner in the direction of the NOC: right and down on NOC 0,
// left and up on NOC 1. bh_mcast_over() of bh_ring.h picks the corners.
BH_INLINE uint64_t bh_noc_mcast_addr(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t address) {
    return bh_noc_xy_addr(y0 << 3 * BH_NOC_COORD_BITS | x0 << 2 * BH_NOC_COORD_BITS | y1 << BH_NOC_COORD_BITS | x1,
                          address);
}
BH_INLINE uint64_t bh_noc_worker_addr(uint32_t logical_x, uint32_t logical_y, uint32_t address) {
    return bh_noc_addr(bh_launch()->worker_x[logical_x], bh_launch()->worker_y[logical_y], address);
}

// ---- Command buffers ----
BH_INLINE uint32_t bh_noc_status(uint32_t noc, uint32_t counter) {
    return bh_reg_read(BH_NOC_REG(noc, 0, BH_NOC_STATUS(counter)));
}
BH_INLINE void bh_noc_set(uint32_t noc, uint32_t buf, uint32_t offset, uint32_t value) {
    bh_reg_write(BH_NOC_REG(noc, buf, offset), value);
}
BH_INLINE void bh_noc_buf_wait(uint32_t noc, uint32_t buf) {
    while (bh_reg_read(BH_NOC_REG(noc, buf, BH_NOC_CMD_CTRL))) {}
}
BH_INLINE void bh_noc_set_targ(uint32_t noc, uint32_t buf, uint64_t address) {
    bh_noc_set(noc, buf, BH_NOC_TARG_LO, (uint32_t)address);
    bh_noc_set(noc, buf, BH_NOC_TARG_MID, (uint32_t)(address >> 32) & BH_NOC_MID_MASK);
    bh_noc_set(noc, buf, BH_NOC_TARG_XY, (uint32_t)(address >> BH_NOC_COORD_SHIFT) & BH_NOC_COORD_MASK);
}
BH_INLINE void bh_noc_set_ret(uint32_t noc, uint32_t buf, uint64_t address) {
    bh_noc_set(noc, buf, BH_NOC_RET_LO, (uint32_t)address);
    bh_noc_set(noc, buf, BH_NOC_RET_MID, (uint32_t)(address >> 32) & BH_NOC_MID_MASK);
    bh_noc_set(noc, buf, BH_NOC_RET_XY, (uint32_t)(address >> BH_NOC_COORD_SHIFT) & BH_NOC_COORD_MASK);
}

BH_NOINLINE void bh_noc_init(void) {
    for (uint32_t noc = 0; noc < BH_NUM_NOCS; ++noc) {
        const uint32_t me = bh_reg_read(BH_NOC_REG(noc, 0, BH_NOC_CFG_ID_LOGICAL)) & 0xFFF;
        bh_noc_set_targ(noc, BH_NOC_BUF_WR, bh_noc_xy_addr(me, 0));
        bh_noc_set_targ(noc, BH_NOC_BUF_WR_REG, bh_noc_xy_addr(me, 0));
        bh_noc_set_ret(noc, BH_NOC_BUF_AT, bh_noc_xy_addr(me, BH_L1_ATOMIC_RET_ADDR));
        bh_noc_set_ret(noc, BH_NOC_BUF_RD, bh_noc_xy_addr(me, 0));
        bh_noc_set(noc, BH_NOC_BUF_RD, BH_NOC_CTRL,
                   BH_NOC_CMD_RESP_MARKED | BH_NOC_CMD_VC_STATIC | BH_NOC_CMD_VC(BH_NOC_VC_UNICAST));
        bh_noc_set(noc, BH_NOC_BUF_RD, BH_NOC_PACKET_TAG, 0);
        bh_noc_counts[noc].reads = bh_noc_status(noc, BH_NIU_RD_RESP_RECEIVED);
        bh_noc_counts[noc].writes_sent = bh_noc_status(noc, BH_NIU_NONPOSTED_WR_SENT);
        bh_noc_counts[noc].writes_acked = bh_noc_status(noc, BH_NIU_WR_ACK_RECEIVED);
        bh_noc_counts[noc].atomics = bh_noc_status(noc, BH_NIU_ATOMIC_RESP_RECEIVED);
    }
}

// ---- Barriers ----
BH_INLINE void bh_noc_read_barrier(void) {
    const uint32_t noc = bh_noc_index();
    while (bh_noc_status(noc, BH_NIU_RD_RESP_RECEIVED) != bh_noc_counts[noc].reads) {}
    bh_invalidate_l1();
}
// All writes have landed.
BH_INLINE void bh_noc_write_barrier(void) {
    const uint32_t noc = bh_noc_index();
    while (bh_noc_status(noc, BH_NIU_WR_ACK_RECEIVED) != bh_noc_counts[noc].writes_acked) {}
    bh_invalidate_l1();
}
// All writes have left this core, so their sources may change.
BH_INLINE void bh_noc_writes_flushed(void) {
    const uint32_t noc = bh_noc_index();
    while (bh_noc_status(noc, BH_NIU_NONPOSTED_WR_SENT) != bh_noc_counts[noc].writes_sent) {}
    bh_invalidate_l1();
}
BH_INLINE void bh_noc_atomic_barrier(void) {
    const uint32_t noc = bh_noc_index();
    while (bh_noc_status(noc, BH_NIU_ATOMIC_RESP_RECEIVED) != bh_noc_counts[noc].atomics) {}
    bh_invalidate_l1();
}

// ---- Reads ----
// Source and destination agree modulo 16 for L1, modulo 64 for GDDR and PCIe.
BH_INLINE void bh_noc_async_read(uint64_t source, uint32_t destination, uint32_t bytes) {
    const uint32_t noc = bh_noc_index();
    while (bytes) {
        const uint32_t now = bytes < BH_NOC_MAX_BURST ? bytes : BH_NOC_MAX_BURST;
        bh_noc_buf_wait(noc, BH_NOC_BUF_RD);
        bh_noc_set(noc, BH_NOC_BUF_RD, BH_NOC_RET_LO, destination);
        bh_noc_set_targ(noc, BH_NOC_BUF_RD, source);
        bh_noc_set(noc, BH_NOC_BUF_RD, BH_NOC_AT_LEN_BE, now);
        bh_noc_set(noc, BH_NOC_BUF_RD, BH_NOC_CMD_CTRL, 1);
        ++bh_noc_counts[noc].reads;
        source += now, destination += now, bytes -= now;
    }
}
// Following reads carry this transaction ID, 1..15, until it is set to 0 again.
BH_INLINE void bh_noc_read_set_trid(uint32_t id) {
    const uint32_t noc = bh_noc_index();
    bh_noc_buf_wait(noc, BH_NOC_BUF_RD);
    bh_noc_set(noc, BH_NOC_BUF_RD, BH_NOC_PACKET_TAG, BH_NOC_TAG_TRID(id));
}
BH_INLINE bool bh_noc_trid_done(uint32_t id) { return !bh_noc_status(bh_noc_index(), BH_NIU_OUTSTANDING_ID(id)); }
BH_INLINE void bh_noc_read_barrier_trid(uint32_t id) {
    while (!bh_noc_trid_done(id)) {}
    bh_invalidate_l1();
}

// ---- Writes ----
BH_INLINE void bh_noc_write_any(uint32_t buf, uint32_t source, uint64_t destination, uint32_t bytes, uint32_t ctrl,
                                uint32_t dests) {
    const uint32_t noc = bh_noc_index();
    while (bytes) {
        const uint32_t now = bytes < BH_NOC_MAX_BURST ? bytes : BH_NOC_MAX_BURST;
        bh_noc_buf_wait(noc, buf);
        bh_noc_set(noc, buf, BH_NOC_CTRL, BH_NOC_CMD_WR | BH_NOC_CMD_RESP_MARKED | BH_NOC_CMD_VC_STATIC | ctrl);
        bh_noc_set(noc, buf, BH_NOC_TARG_LO, source);
        bh_noc_set_ret(noc, buf, destination);
        bh_noc_set(noc, buf, BH_NOC_AT_LEN_BE, now);
        bh_noc_set(noc, buf, BH_NOC_CMD_CTRL, 1);
        ++bh_noc_counts[noc].writes_sent;
        bh_noc_counts[noc].writes_acked += dests;
        source += now, destination += now, bytes -= now;
    }
}
BH_INLINE void bh_noc_async_write(uint32_t source, uint64_t destination, uint32_t bytes) {
    bh_noc_write_any(BH_NOC_BUF_WR, source, destination, bytes, BH_NOC_CMD_VC(BH_NOC_VC_UNICAST), 1);
}

// `dests`: how many cores receive it, without this one, which never does.
//
// Multicasts do not reserve their path: on Blackhole a refused reservation can lose a flit and hang the
// NOC. In exchange, multicasts of different senders whose trees meet can block each other. All that are
// in flight on one NOC need either a single sender, trees without a common link, or senders of one row
// (or column) that each cover exactly that row (column).
BH_INLINE void bh_noc_async_write_mcast(uint32_t source, uint64_t destination, uint32_t bytes, uint32_t dests) {
    bh_noc_write_any(BH_NOC_BUF_WR, source, destination, bytes, BH_NOC_CMD_BRCST | BH_NOC_CMD_VC(BH_NOC_VC_MCAST),
                     dests);
}
// A word of L1 for all of a rectangle. It has to keep its value until the writes are flushed.
BH_INLINE void bh_noc_semaphore_set_mcast(uint32_t source, uint64_t destination, uint32_t dests) {
    bh_noc_write_any(BH_NOC_BUF_WR_REG, source, destination, 4, BH_NOC_CMD_BRCST | BH_NOC_CMD_VC(BH_NOC_VC_MCAST),
                     dests);
}

// Writes one word to a register or to L1 of another core.
BH_INLINE void bh_noc_async_write_inline_dw(uint64_t destination, uint32_t value) {
    const uint32_t noc = bh_noc_index();
    if ((uint32_t)destination >= BH_NOC_REG_SPACE) {
        bh_noc_buf_wait(noc, BH_NOC_BUF_WR_REG);
        bh_noc_set(noc, BH_NOC_BUF_WR_REG, BH_NOC_AT_DATA, value);
        bh_noc_set(noc, BH_NOC_BUF_WR_REG, BH_NOC_CTRL,
                   BH_NOC_CMD_WR | BH_NOC_CMD_WR_INLINE | BH_NOC_CMD_RESP_MARKED | BH_NOC_CMD_VC_STATIC |
                       BH_NOC_CMD_VC(BH_NOC_VC_UNICAST));
        const uint32_t local_xy = bh_reg_read(BH_NOC_REG(noc, BH_NOC_BUF_WR_REG, BH_NOC_TARG_XY));
        bh_noc_set_targ(noc, BH_NOC_BUF_WR_REG, destination);
        bh_noc_set(noc, BH_NOC_BUF_WR_REG, BH_NOC_AT_LEN_BE, 0xF);  // Ignored for registers
        bh_noc_set(noc, BH_NOC_BUF_WR_REG, BH_NOC_CMD_CTRL, 1);
        bh_noc_buf_wait(noc, BH_NOC_BUF_WR_REG);
        // Inline writes name the destination where other writes name this core.
        bh_noc_set(noc, BH_NOC_BUF_WR_REG, BH_NOC_TARG_MID, 0);
        bh_noc_set(noc, BH_NOC_BUF_WR_REG, BH_NOC_TARG_XY, local_xy);
        ++bh_noc_counts[noc].writes_sent;
        ++bh_noc_counts[noc].writes_acked;
        return;
    }
    // An inline write to L1 can stop the receiving NOC interface for good on Blackhole, so the word goes
    // through a slot in the L1 of this core.
    const uint32_t slot =
        BH_L1_INLINE_ADDR + 32 * bh_risc_id() + 16 * noc + ((uint32_t)destination & (BH_L1_ALIGN - 1));
    bh_noc_writes_flushed();
    *bh_l1(slot) = value;
    bh_settle(slot);
    bh_noc_async_write(slot, destination, 4);
}

// ---- Semaphores ----
BH_INLINE void bh_noc_semaphore_inc(uint64_t address, uint32_t by) {
    const uint32_t noc = bh_noc_index();
    bh_noc_buf_wait(noc, BH_NOC_BUF_AT);
    bh_noc_set_targ(noc, BH_NOC_BUF_AT, address);
    bh_noc_set(noc, BH_NOC_BUF_AT, BH_NOC_CTRL,
               BH_NOC_CMD_AT | BH_NOC_CMD_RESP_MARKED | BH_NOC_CMD_VC_STATIC | BH_NOC_CMD_VC(BH_NOC_VC_UNICAST));
    // Wraps at 2^32 and adds to the word of the 16-byte line that the address names.
    bh_noc_set(noc, BH_NOC_BUF_AT, BH_NOC_AT_LEN_BE,
               BH_NOC_AT_INCR_GET | 31 << 2 | ((uint32_t)address >> 2 & 3));
    bh_noc_set(noc, BH_NOC_BUF_AT, BH_NOC_AT_DATA, by);
    bh_noc_set(noc, BH_NOC_BUF_AT, BH_NOC_CMD_CTRL, 1);
    ++bh_noc_counts[noc].atomics;
}
BH_INLINE void bh_noc_semaphore_set(BH_L1_PTR semaphore, uint32_t value) { *semaphore = value; }
BH_INLINE void bh_noc_semaphore_wait(BH_L1_PTR semaphore, uint32_t value) {
    do bh_invalidate_l1();
    while (*semaphore != value);
}
// Until it has reached the value. Counts may pass 2^32.
BH_INLINE void bh_noc_semaphore_wait_min(BH_L1_PTR semaphore, uint32_t value) {
    do bh_invalidate_l1();
    while ((int32_t)(*semaphore - value) < 0);
}

#endif
