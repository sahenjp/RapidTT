// Bare-metal RV32IM startup for Blackhole Tensix cores.
#include "bh_regs.h"

#ifndef BH_RISC
#define BH_RISC BH_RISC_BRISC
#endif
#if BH_RISC < 0 || BH_RISC >= BH_NUM_RISCS
#error "invalid BH_RISC"
#endif

    .globl __bh_risc, __bh_num_riscs
    .equ __bh_risc, BH_RISC
    .equ __bh_num_riscs, BH_NUM_RISCS

    .section .text.entry, "ax", @progbits
    .option norvc
    .p2align 2
    .globl _start
    .type _start, @function
_start:
    la      sp, _stack_top
    la      t0, __bss_start
    la      t1, __bss_end
.Lzero:
    bgeu    t0, t1, .Lboot
    sw      zero, 0(t0)
    addi    t0, t0, 4
    j       .Lzero
.Lboot:
    li      a0, BH_RISC
    call    bh_boot_init
    call    kernel_main
    fence   iorw, iorw
1:
    j       1b
    .size _start, . - _start
