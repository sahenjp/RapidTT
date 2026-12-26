// Circular buffers between the RISCs of a core: page counters in stream registers, data in L1.
//
// The movers may fill and drain any buffer. Of the compute processors UNPACK drains and PACK fills;
// calls on the others do nothing, so one compute source serves all three. Pointers are byte addresses.
//
// The counts of all calls for one buffer have to add up to whole rounds of it: pages never wrap inside
// a push or a pop.
#ifndef BH_CB_H
#define BH_CB_H

#include "bh_noc.h"
#include "bh_regs.h"

typedef struct {
    uint32_t start, limit, page_bytes, num_pages;
    uint32_t read, write;
    uint32_t packed;            // Bytes that PACK has written behind `write` and not yet pushed
    uint16_t received, acked;   // What this RISC itself has pushed and popped
    uint8_t format, face_rows, num_faces;
} bh_cb_t;
BH_STATE bh_cb_t bh_cbs[BH_NUM_CBS];

BH_INLINE uint32_t bh_cb_received_reg(uint32_t cb) { return BH_STREAM_REG(cb, BH_STREAM_CB_RECEIVED); }
BH_INLINE uint32_t bh_cb_acked_reg(uint32_t cb) { return BH_STREAM_REG(cb, BH_STREAM_CB_ACKED); }

// Empties all buffers. For one RISC of the core, while the others do not use them yet.
BH_NOINLINE void bh_cb_reset_counters(void) {
    for (uint32_t cb = 0; cb < BH_NUM_CBS; ++cb) {
        bh_reg_write(bh_cb_received_reg(cb), 0);
        bh_reg_write(bh_cb_acked_reg(cb), 0);
    }
}

// Takes over the configuration of the host. All counters have to be 0 at that time.
BH_NOINLINE void bh_cb_init(void) {
    bh_invalidate_l1();
    const uint32_t mask = bh_launch()->cb_mask;
    for (uint32_t i = 0; i < BH_NUM_CBS; ++i) {
        if (!(mask >> i & 1)) continue;
        const volatile bh_cb_config_t *from = &bh_launch()->cb[i];
        bh_cb_t *cb = &bh_cbs[i];
        cb->start = cb->read = cb->write = from->address;
        cb->limit = from->address + from->bytes;
        cb->page_bytes = from->page_bytes;
        cb->num_pages = from->num_pages;
        cb->format = (uint8_t)from->format;
        cb->face_rows = (uint8_t)from->face_rows;
        cb->num_faces = (uint8_t)from->num_faces;
        cb->packed = 0;
        cb->received = cb->acked = 0;
    }
}

// First call of a BRISC or NCRISC kernel.
BH_INLINE void bh_mover_init(uint32_t risc) {
    bh_set_risc_id(risc);
    bh_noc_init();
    bh_cb_init();
}

BH_INLINE bool bh_cb_reads(void) { return bh_is_mover() || bh_is_unpack(); }
BH_INLINE bool bh_cb_writes(void) { return bh_is_mover() || bh_is_pack(); }

BH_INLINE uint32_t bh_cb_read_ptr(uint32_t cb) { return bh_cbs[cb].read; }
BH_INLINE uint32_t bh_cb_write_ptr(uint32_t cb) { return bh_cbs[cb].write; }
BH_INLINE uint32_t bh_cb_page_bytes(uint32_t cb) { return bh_cbs[cb].page_bytes; }

// Pages that this RISC can read. Counters are 16 bits wide and wrap.
BH_INLINE uint32_t bh_cb_pages_available(uint32_t cb) {
    const uint32_t acked = bh_is_mover() ? bh_reg_read(bh_cb_acked_reg(cb)) : bh_cbs[cb].acked;
    return (uint16_t)(bh_reg_read(bh_cb_received_reg(cb)) - acked);
}
// Pages that this RISC can write.
BH_INLINE uint32_t bh_cb_pages_free(uint32_t cb) {
    const uint32_t received = bh_is_mover() ? bh_reg_read(bh_cb_received_reg(cb)) : bh_cbs[cb].received;
    return bh_cbs[cb].num_pages - (uint16_t)(received - bh_reg_read(bh_cb_acked_reg(cb)));
}

BH_INLINE void bh_cb_wait_front(uint32_t cb, uint32_t pages) {
    if (!bh_cb_reads()) return;
    while (bh_cb_pages_available(cb) < pages) {}
    bh_invalidate_l1();
}
BH_INLINE void bh_cb_reserve_back(uint32_t cb, uint32_t pages) {
    if (!bh_cb_writes()) return;
    while (bh_cb_pages_free(cb) < pages) {}
}

// Sets a counter once the Tensix unit is done with the pages: this RISC runs ahead of the instructions
// that it has pushed. gpr: one that nothing else uses.
BH_INLINE void bh_cb_store_counter(uint32_t reg, uint32_t value, uint32_t gpr, uint32_t wait) {
    bh_reg_write(BH_INSTRN_BUF_BASE, BH_OPC_SETDMAREG << 24 | (value & 0xFFFF) << 8 | 2 * gpr);
    bh_reg_write(BH_INSTRN_BUF_BASE, BH_OPC_STALLWAIT << 24 | BH_STALL_THCON << 15 | wait);
    bh_reg_write(BH_INSTRN_BUF_BASE, (uint32_t)BH_OPC_STOREREG << 24 | gpr << 18 | (reg >> 2 & 0x3FFFF));
}

BH_INLINE void bh_cb_pop_front(uint32_t cb, uint32_t pages) {
    if (!bh_cb_reads()) return;
    bh_cb_t *b = &bh_cbs[cb];
    const uint32_t reg = bh_cb_acked_reg(cb);
    if (bh_is_mover()) {
        bh_reg_write(reg, bh_reg_read(reg) + pages);
    } else {
        b->acked = (uint16_t)(b->acked + pages);
        bh_cb_store_counter(reg, b->acked, 4, BH_WAIT_UNPACK);
    }
    b->read += pages * b->page_bytes;
    if (b->read >= b->limit) b->read = b->start;
}
BH_INLINE void bh_cb_push_back(uint32_t cb, uint32_t pages) {
    if (!bh_cb_writes()) return;
    bh_cb_t *b = &bh_cbs[cb];
    const uint32_t reg = bh_cb_received_reg(cb);
    if (bh_is_mover()) {
        bh_reg_write(reg, bh_reg_read(reg) + pages);
    } else {
        b->received = (uint16_t)(b->received + pages);
        bh_cb_store_counter(reg, b->received, 24, BH_WAIT_PACK);
        b->packed = 0;
    }
    b->write += pages * b->page_bytes;
    if (b->write >= b->limit) b->write = b->start;
}

#endif
