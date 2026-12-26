// RV32IM routines that push Tensix instructions, order memory and read the clock.
#include "bh_regs.h"

    .section .text.bh_asm, "ax", @progbits
    .option norvc

    .macro FUNC name
    .globl \name
    .type \name, @function
    .p2align 2
\name:
    .endm

    .macro END name
    .size \name, . - \name
    .endm

    // Pushes a0 behind all earlier loads and stores, and returns.
    .macro PUSH_RET
    li      t0, BH_INSTRN_BUF_BASE
    fence   iorw, iorw
    sw      a0, 0(t0)
    ret
    .endm

FUNC bh_asm_tensix_push
    PUSH_RET
END bh_asm_tensix_push

FUNC bh_asm_stallwait
    slli    a0, a0, 15
    or      a0, a0, a1
    li      t1, BH_OPC_STALLWAIT << 24
    or      a0, a0, t1
    PUSH_RET
END bh_asm_stallwait

FUNC bh_asm_mvmul
    slli    a0, a0, 22
    slli    a1, a1, 19
    slli    a2, a2, 14
    or      a0, a0, a1
    or      a0, a0, a2
    or      a0, a0, a3
    li      t1, BH_OPC_MVMUL << 24
    or      a0, a0, t1
    PUSH_RET
END bh_asm_mvmul

    // flags: bits 14..0 of the instruction, BH_UNPACR_*.
FUNC bh_asm_unpacr
    slli    a0, a0, 23
    slli    a1, a1, 15
    or      a0, a0, a1
    or      a0, a0, a2
    li      t1, BH_OPC_UNPACR << 24
    or      a0, a0, t1
    PUSH_RET
END bh_asm_unpacr

FUNC bh_asm_pacr
    slli    a0, a0, 15
    slli    a1, a1, 12
    or      a0, a0, a1
    or      a0, a0, a2
    li      t1, BH_OPC_PACR << 24
    or      a0, a0, t1
    PUSH_RET
END bh_asm_pacr

    // dst_idx: a row of Dst relative to the current tile. The Dst counter stays.
FUNC bh_asm_sfpload
    slli    a0, a0, 20
    slli    a1, a1, 16
    or      a0, a0, a1
    or      a0, a0, a2
    li      t1, (BH_OPC_SFPLOAD << 24) | (BH_SFP_ADDR_MOD_KEEP << 13)
    or      a0, a0, t1
    PUSH_RET
END bh_asm_sfpload

FUNC bh_asm_sfpstore
    slli    a0, a0, 20
    slli    a1, a1, 16
    or      a0, a0, a1
    or      a0, a0, a2
    li      t1, (BH_OPC_SFPSTORE << 24) | (BH_SFP_ADDR_MOD_KEEP << 13)
    or      a0, a0, t1
    PUSH_RET
END bh_asm_sfpstore

    // LReg[dst] = LReg[a] * LReg[b] + LReg[c]
FUNC bh_asm_sfpmad
    slli    a0, a0, 16
    slli    a1, a1, 12
    slli    a2, a2, 8
    slli    a3, a3, 4
    or      a0, a0, a1
    or      a0, a0, a2
    or      a0, a0, a3
    or      a0, a0, a4
    li      t1, BH_OPC_SFPMAD << 24
    or      a0, a0, t1
    PUSH_RET
END bh_asm_sfpmad

    // SFPEXEXP: the exponent of LReg[src] as an integer, not the exponential function.
FUNC bh_asm_sfpexp
    slli    a0, a0, 8
    slli    a1, a1, 4
    or      a0, a0, a1
    or      a0, a0, a2
    li      t1, BH_OPC_SFPEXEXP << 24
    or      a0, a0, t1
    PUSH_RET
END bh_asm_sfpexp

FUNC bh_asm_sfplz
    slli    a0, a0, 8
    slli    a1, a1, 4
    or      a0, a0, a1
    or      a0, a0, a2
    li      t1, BH_OPC_SFPLZ << 24
    or      a0, a0, t1
    PUSH_RET
END bh_asm_sfplz

    // On Blackhole a fence also drops the lines of the L1 data cache.
FUNC bh_asm_invalidate_l1
    fence   iorw, iorw
    ret
END bh_asm_invalidate_l1

FUNC bh_asm_wall_clock_lo
    li      t0, RISCV_DEBUG_REG_WALL_CLOCK_L
    lw      a0, 0(t0)
    ret
END bh_asm_wall_clock_lo

    // Spins for at least a0 cycles of the wall clock, also across its wrap.
FUNC bh_asm_pause
    li      t0, RISCV_DEBUG_REG_WALL_CLOCK_L
    lw      t1, 0(t0)
1:  lw      t2, 0(t0)
    sub     t2, t2, t1
    bltu    t2, a0, 1b
    ret
END bh_asm_pause

    // A freestanding compiler may still call these two for structs and loops.
    .weak memcpy
    .type memcpy, @function
    .p2align 2
memcpy:
    mv      t0, a0
    beqz    a2, 2f
1:  lbu     t1, 0(a1)
    sb      t1, 0(t0)
    addi    a1, a1, 1
    addi    t0, t0, 1
    addi    a2, a2, -1
    bnez    a2, 1b
2:  ret
END memcpy

    .weak memset
    .type memset, @function
    .p2align 2
memset:
    mv      t0, a0
    beqz    a2, 2f
1:  sb      a1, 0(t0)
    addi    t0, t0, 1
    addi    a2, a2, -1
    bnez    a2, 1b
2:  ret
END memset
