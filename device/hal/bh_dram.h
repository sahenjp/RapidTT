// Interleaved buffers in the GDDR: page i is in bank i % BH_NUM_DRAM_BANKS.
#ifndef BH_DRAM_H
#define BH_DRAM_H

#include "bh_noc.h"

typedef struct {
    uint32_t base;        // Address of page 0, the same in all banks
    uint32_t page_bytes;  // Distance of two pages of a bank, a multiple of 64
} bh_dram_accessor_t;

BH_INLINE bh_dram_accessor_t bh_dram_init(uint32_t base, uint32_t page_bytes) {
    return (bh_dram_accessor_t){base, page_bytes};
}

// Each NOC has ports of its own to a bank and must not use those of the other one.
BH_INLINE uint64_t bh_dram_bank_addr(uint32_t noc, uint32_t bank, uint32_t address) {
    return bh_noc_xy_addr(bh_launch()->dram_xy[noc][bank], address + bh_launch()->dram_offset[bank]);
}
BH_INLINE uint64_t bh_dram_noc_addr_on(uint32_t noc, const bh_dram_accessor_t *a, uint32_t page, uint32_t offset) {
    const uint32_t bank = page % BH_NUM_DRAM_BANKS, row = page / BH_NUM_DRAM_BANKS;
    return bh_dram_bank_addr(noc, bank, a->base + row * a->page_bytes + offset);
}
BH_INLINE uint64_t bh_dram_noc_addr(const bh_dram_accessor_t *a, uint32_t page, uint32_t offset) {
    return bh_dram_noc_addr_on(bh_noc_index(), a, page, offset);
}

// The L1 address of a read is congruent to that in the GDDR modulo 64, that of a write modulo 16.
BH_INLINE void bh_dram_read_page(const bh_dram_accessor_t *a, uint32_t page, uint32_t l1) {
    bh_noc_async_read(bh_dram_noc_addr(a, page, 0), l1, a->page_bytes);
}
BH_INLINE void bh_dram_write_page(const bh_dram_accessor_t *a, uint32_t page, uint32_t l1) {
    bh_noc_async_write(l1, bh_dram_noc_addr(a, page, 0), a->page_bytes);
}

#endif
