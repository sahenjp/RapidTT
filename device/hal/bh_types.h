// Freestanding base types, bit casts and compile-time configuration.
#ifndef BH_TYPES_H
#define BH_TYPES_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define BH_INLINE static inline __attribute__((always_inline, unused))
#define BH_NOINLINE static __attribute__((noinline, unused))
#define BH_STATE static __attribute__((unused))

// L1 is shared with the NOC and the other RISCs of the core: every access is volatile.
#define BH_L1_PTR volatile uint32_t *
#define BH_REG_PTR volatile uint32_t *

BH_INLINE BH_L1_PTR bh_l1(uint32_t address) { return (BH_L1_PTR)(uintptr_t)address; }
BH_INLINE uint32_t bh_reg_read(uint32_t address) { return *(BH_REG_PTR)(uintptr_t)address; }
BH_INLINE void bh_reg_write(uint32_t address, uint32_t value) { *(BH_REG_PTR)(uintptr_t)address = value; }

typedef union {
    float f;
    uint32_t u;
} bh_f32_bits_t;

BH_INLINE uint32_t bh_f32_to_u32(float x) { return ((bh_f32_bits_t){.f = x}).u; }
BH_INLINE float bh_u32_to_f32(uint32_t x) { return ((bh_f32_bits_t){.u = x}).f; }

// ---- Configuration: each may be set per kernel with -D ----

// BH_RISC (a BH_RISC_* value) fixes the processor at compile time and removes the code of the others.
// Without it one object serves all five and bh_mover_init() or bh_compute_init() says which one it runs on.

// BH_NOC_INDEX fixes the NOC. Without it BRISC uses NOC 0 and NCRISC uses NOC 1.

#ifndef BH_DST_ACCUM
#define BH_DST_ACCUM 0  // 1: Dst holds 32-bit datums, half as many tiles.
#endif

#ifndef BH_DST_SYNC_FULL
#define BH_DST_SYNC_FULL 0  // 1: math and pack take turns on all of Dst instead of its halves.
#endif

#ifndef BH_MATH_FIDELITY
#define BH_MATH_FIDELITY 4  // FPU phases: 0 (LoFi), 2, 3 or 4.
#endif

// HiFi2 runs phases 0 and 2 instead of 0 and 1. Exact for BFP4/BFP2 weights, which have no low bits.
#ifndef BH_BFP_PHASE2
#define BH_BFP_PHASE2 0
#endif

#ifndef BH_NUM_DRAM_BANKS
#define BH_NUM_DRAM_BANKS 8
#endif

#if BH_MATH_FIDELITY != 0 && BH_MATH_FIDELITY != 2 && BH_MATH_FIDELITY != 3 && BH_MATH_FIDELITY != 4
#error "BH_MATH_FIDELITY must be 0, 2, 3 or 4"
#endif
#if BH_BFP_PHASE2 && BH_MATH_FIDELITY != 2
#error "BH_BFP_PHASE2 needs BH_MATH_FIDELITY 2"
#endif

#endif
