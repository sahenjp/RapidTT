// AVX2/F16C kernels matching native/vector.cpp (-ffp-contract=off).

        .text

        // Separate products: even lanes a-b, odd lanes a+b.
        // Swapped cs[0..5] live in ymm2..ymm7; cs[6..7] live at 0(%rsp), 32(%rsp).
        // %rax points 128 bytes into the tail so all 8 offsets [-128..+96] use disp8.
        .macro  ROTATE_REG_LOAD off, cs, scs, next_off
        vmovsldup %ymm0, %ymm1
        vmovshdup %ymm0, %ymm0
        vmulps  %ymm\cs, %ymm1, %ymm1
        vmulps  %ymm\scs, %ymm0, %ymm0
        vaddsubps %ymm0, %ymm1, %ymm1
        vmovups \next_off(%rax), %ymm0
        vmovups %ymm1, \off(%rax)
        .endm

        .macro  ROTATE_MEM_LOAD off, cs, sp_off, next_off
        vmovsldup %ymm0, %ymm1
        vmovshdup %ymm0, %ymm0
        vmulps  %ymm\cs, %ymm1, %ymm1
        vmulps  \sp_off(%rsp), %ymm0, %ymm0
        vaddsubps %ymm0, %ymm1, %ymm1
        .if \next_off < 128
        vmovups \next_off(%rax), %ymm0
        .endif
        vmovups %ymm1, \off(%rax)
        .endm

// int rapid_asm_rotate_heads(int batch, size_t stride, int rows, float *x,
//                            const float *c, const float *s)
// Returns -1 on invalid arguments, 0 otherwise.
        .globl  rapid_asm_rotate_heads
        .hidden rapid_asm_rotate_heads
        .type   rapid_asm_rotate_heads, @function
        .p2align 4
rapid_asm_rotate_heads:
        .cfi_startproc
        cmpl    $1, %edi
        jl      9f
        cmpl    $1, %edx
        jl      9f
        testq   %rcx, %rcx
        jz      9f
        testq   %r8, %r8
        jz      9f
        testq   %r9, %r9
        jz      9f
        pushq   %rbp
        .cfi_def_cfa_offset 16
        .cfi_offset %rbp, -16
        movq    %rsp, %rbp
        .cfi_def_cfa_register %rbp
        andq    $-32, %rsp
        subq    $64, %rsp               // 2 spilled pre-permuted cs vectors (32B aligned)
        // ymm8..ymm15: [c0 s0 c1 s1 | c2 s2 c3 s3] per group of 4 pairs.
        .macro  LOADCS i, dst
        vmovups 16*\i(%r8), %xmm0
        vmovups 16*\i(%r9), %xmm1
        vunpcklps %xmm1, %xmm0, %xmm2
        vunpckhps %xmm1, %xmm0, %xmm3
        vinsertf128 $1, %xmm3, %ymm2, %ymm\dst
        .endm
        LOADCS  0, 8
        LOADCS  1, 9
        LOADCS  2, 10
        LOADCS  3, 11
        LOADCS  4, 12
        LOADCS  5, 13
        LOADCS  6, 14
        LOADCS  7, 15
        vpermilps $0xb1, %ymm8, %ymm2
        vpermilps $0xb1, %ymm9, %ymm3
        vpermilps $0xb1, %ymm10, %ymm4
        vpermilps $0xb1, %ymm11, %ymm5
        vpermilps $0xb1, %ymm12, %ymm6
        vpermilps $0xb1, %ymm13, %ymm7
        vpermilps $0xb1, %ymm14, %ymm0
        vmovaps %ymm0, (%rsp)
        vpermilps $0xb1, %ymm15, %ymm0
        vmovaps %ymm0, 32(%rsp)
        salq    $2, %rsi                // stride in bytes
        leaq    1920(%rcx), %rcx        // tail+128B of first head: +448 floats + 128B
1:      movq    %rcx, %rax
        movl    %edx, %r10d
        .p2align 4
2:
        vmovups -128(%rax), %ymm0
        ROTATE_REG_LOAD -128, 8, 2, -96
        ROTATE_REG_LOAD -96, 9, 3, -64
        ROTATE_REG_LOAD -64, 10, 4, -32
        ROTATE_REG_LOAD -32, 11, 5, 0
        ROTATE_REG_LOAD 0, 12, 6, 32
        ROTATE_REG_LOAD 32, 13, 7, 64
        ROTATE_MEM_LOAD 64, 14, 0, 96
        ROTATE_MEM_LOAD 96, 15, 32, 128
        addq    $2048, %rax             // 512 floats per head
        decl    %r10d
        jnz     2b
        addq    %rsi, %rcx
        decl    %edi
        jnz     1b
        vzeroupper
        movq    %rbp, %rsp
        .cfi_def_cfa %rsp, 16
        popq    %rbp
        .cfi_def_cfa_offset 8
        .cfi_restore %rbp
        xorl    %eax, %eax
        ret
9:      movl    $-1, %eax
        ret
        .cfi_endproc
        .size   rapid_asm_rotate_heads, .-rapid_asm_rotate_heads

        // Wire-mode specialized 16-float (2-vector) loop for n in 1..6.
        // Preserves exact tail sum ((+0 + row1) + ...) then head + sum.
        .macro  WIRE_LOOP n
        .p2align 4
.Lwire_\n:
        xorl    %eax, %eax
        xorl    %edi, %edi
        .p2align 4
1:
        .if \n == 1
        vmovups (%rsi,%rax), %ymm0
        vmovups 32(%rsi,%rax), %ymm2
        .else
        vaddps  (%r8,%rax), %ymm6, %ymm0
        vaddps  32(%r8,%rax), %ymm6, %ymm2
        .if \n >= 3
        vaddps  (%r9,%rax), %ymm0, %ymm0
        vaddps  32(%r9,%rax), %ymm2, %ymm2
        .endif
        .if \n >= 4
        vaddps  (%r10,%rax), %ymm0, %ymm0
        vaddps  32(%r10,%rax), %ymm2, %ymm2
        .endif
        .if \n >= 5
        vaddps  (%r11,%rax), %ymm0, %ymm0
        vaddps  32(%r11,%rax), %ymm2, %ymm2
        .endif
        .if \n >= 6
        vaddps  (%rdx,%rax), %ymm0, %ymm0
        vaddps  32(%rdx,%rax), %ymm2, %ymm2
        .endif
        vmovups (%rsi,%rax), %ymm1
        vmovups 32(%rsi,%rax), %ymm7
        vaddps  %ymm0, %ymm1, %ymm0
        vaddps  %ymm2, %ymm7, %ymm2
        .endif
        vandps  %ymm4, %ymm0, %ymm1
        vandps  %ymm4, %ymm2, %ymm7
        vcmpps  $0x15, %ymm5, %ymm1, %ymm1      // _CMP_NLT_UQ
        vcmpps  $0x15, %ymm5, %ymm7, %ymm7
        vorps   %ymm1, %ymm3, %ymm3
        vorps   %ymm7, %ymm8, %ymm8
        vcvtps2ph $8, %ymm0, %xmm1
        vcvtps2ph $8, %ymm2, %xmm7
        vmovdqu %xmm1, (%rcx,%rdi)
        vmovdqu %xmm7, 16(%rcx,%rdi)
        addq    $32, %rdi
        addq    $64, %rax
        cmpq    $20480, %rax
        jb      1b
        jmp     .Lwire_done
        .endm

        // Out-mode specialized 16-float (2-vector) loop for n in 1..6.
        // Preserves exact left-to-right sum from +0.0f.
        .macro  OUT_LOOP n
        .p2align 4
.Lout_\n:
        xorl    %eax, %eax
        .p2align 4
1:      vaddps  (%rsi,%rax), %ymm6, %ymm0
        vaddps  32(%rsi,%rax), %ymm6, %ymm2
        .if \n >= 2
        vaddps  (%r8,%rax), %ymm0, %ymm0
        vaddps  32(%r8,%rax), %ymm2, %ymm2
        .endif
        .if \n >= 3
        vaddps  (%r9,%rax), %ymm0, %ymm0
        vaddps  32(%r9,%rax), %ymm2, %ymm2
        .endif
        .if \n >= 4
        vaddps  (%r10,%rax), %ymm0, %ymm0
        vaddps  32(%r10,%rax), %ymm2, %ymm2
        .endif
        .if \n >= 5
        vaddps  (%r11,%rax), %ymm0, %ymm0
        vaddps  32(%r11,%rax), %ymm2, %ymm2
        .endif
        .if \n >= 6
        vaddps  (%rcx,%rax), %ymm0, %ymm0
        vaddps  32(%rcx,%rax), %ymm2, %ymm2
        .endif
        vmovups %ymm0, (%rdx,%rax)
        vmovups %ymm2, 32(%rdx,%rax)
        addq    $64, %rax
        cmpq    $20480, %rax
        jb      1b
        vzeroupper
        xorl    %eax, %eax
        ret
        .endm

// int rapid_asm_combine_row(int n, const float *src, float *out, uint8_t *wire)
        .globl  rapid_asm_combine_row
        .hidden rapid_asm_combine_row
        .type   rapid_asm_combine_row, @function
        .p2align 4
rapid_asm_combine_row:
        .cfi_startproc
        testq   %rcx, %rcx
        jz      .Lout_mode
        // Wire mode: empty rows are not sent.
        testl   %edi, %edi
        jle     .Lret_zero
        vpcmpeqd %ymm4, %ymm4, %ymm4
        vpsrld  $1, %ymm4, %ymm4        // abs mask
        vbroadcastss .Llimit(%rip), %ymm5
        vxorps  %xmm3, %xmm3, %xmm3     // bad lanes (even vectors)
        vxorps  %xmm8, %xmm8, %xmm8     // bad lanes (odd vectors)
        vxorps  %xmm6, %xmm6, %xmm6     // +0.0f
        cmpl    $6, %edi
        ja      .Lwire_generic
        leaq    20480(%rsi), %r8
        leaq    40960(%rsi), %r9
        leaq    20480(%r9), %r10
        leaq    40960(%r9), %r11
        leaq    20480(%r11), %rdx
        leaq    .Lwire_tbl(%rip), %rax
        movslq  -4(%rax,%rdi,4), %rdi
        addq    %rdi, %rax
        jmp     *%rax

        WIRE_LOOP 1
        WIRE_LOOP 2
        WIRE_LOOP 3
        WIRE_LOOP 4
        WIRE_LOOP 5
        WIRE_LOOP 6

.Lwire_generic:
        movslq  %edi, %r8
        imulq   $20480, %r8, %r8
        xorl    %eax, %eax
1:      vxorps  %xmm0, %xmm0, %xmm0
        leaq    (%rsi,%rax), %r9
        movl    $20480, %r10d
2:      vaddps  (%r9,%r10), %ymm0, %ymm0
        addq    $20480, %r10
        cmpq    %r8, %r10
        jb      2b
        vmovups (%rsi,%rax), %ymm1
        vaddps  %ymm0, %ymm1, %ymm0
        vandps  %ymm4, %ymm0, %ymm1
        vcmpps  $0x15, %ymm5, %ymm1, %ymm1
        vorps   %ymm1, %ymm3, %ymm3
        vcvtps2ph $8, %ymm0, %xmm1
        movq    %rax, %r9
        shrq    $1, %r9
        vmovdqu %xmm1, (%rcx,%r9)
        addq    $32, %rax
        cmpq    $20480, %rax
        jb      1b

.Lwire_done:
        vorps   %ymm8, %ymm3, %ymm3
        xorl    %eax, %eax
        vmovmskps %ymm3, %r9d
        testl   %r9d, %r9d
        setnz   %al
        vzeroupper
        ret

        // Out mode: left-to-right from +0.
        .p2align 4
.Lout_mode:
        vxorps  %xmm6, %xmm6, %xmm6
        testl   %edi, %edi
        jle     .Lout_0
        cmpl    $6, %edi
        ja      .Lout_generic
        leaq    20480(%rsi), %r8
        leaq    40960(%rsi), %r9
        leaq    20480(%r9), %r10
        leaq    40960(%r9), %r11
        leaq    20480(%r11), %rcx
        leaq    .Lout_tbl(%rip), %rax
        movslq  -4(%rax,%rdi,4), %rdi
        addq    %rdi, %rax
        jmp     *%rax

        .p2align 4
.Lout_0:
        xorl    %eax, %eax
        .p2align 4
1:      vmovups %ymm6, (%rdx,%rax)
        vmovups %ymm6, 32(%rdx,%rax)
        addq    $64, %rax
        cmpq    $20480, %rax
        jb      1b
        vzeroupper
.Lret_zero:
        xorl    %eax, %eax
        ret

        OUT_LOOP 1
        OUT_LOOP 2
        OUT_LOOP 3
        OUT_LOOP 4
        OUT_LOOP 5
        OUT_LOOP 6

.Lout_generic:
        movslq  %edi, %r8
        imulq   $20480, %r8, %r8
        xorl    %eax, %eax
6:      vxorps  %xmm0, %xmm0, %xmm0
        leaq    (%rsi,%rax), %r9
        xorl    %r10d, %r10d
7:      vaddps  (%r9,%r10), %ymm0, %ymm0
        addq    $20480, %r10
        cmpq    %r8, %r10
        jb      7b
        vmovups %ymm0, (%rdx,%rax)
        addq    $32, %rax
        cmpq    $20480, %rax
        jb      6b
        vzeroupper
        xorl    %eax, %eax
        ret
        .cfi_endproc
        .size   rapid_asm_combine_row, .-rapid_asm_combine_row

// int rapid_asm_residual_row(float *x, const float *c, const float *post,
//                            const float *y)
        .globl  rapid_asm_residual_row
        .hidden rapid_asm_residual_row
        .type   rapid_asm_residual_row, @function
        .p2align 4
rapid_asm_residual_row:
        .cfi_startproc
        subq    $640, %rsp              // 16 c and 4 post broadcasts
        .cfi_adjust_cfa_offset 640
        .irp    i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        vbroadcastss 4*\i(%rsi), %ymm0
        vmovups %ymm0, 32*\i(%rsp)
        .endr
        .irp    i,0,1,2,3
        vbroadcastss 4*\i(%rdx), %ymm0
        vmovups %ymm0, 512+32*\i(%rsp)
        .endr
        vpcmpeqd %ymm8, %ymm8, %ymm8
        vpsrld  $1, %ymm8, %ymm8        // abs mask
        vbroadcastss .Linf(%rip), %ymm9
        vxorps  %xmm7, %xmm7, %xmm7     // bad lanes
        xorl    %eax, %eax
1:      vmovups (%rdi,%rax), %ymm0
        vmovups 20480(%rdi,%rax), %ymm1
        vmovups 40960(%rdi,%rax), %ymm2
        vmovups 61440(%rdi,%rax), %ymm3
        vmovups (%rcx,%rax), %ymm4
        .irp    t,0,1,2,3
        vmulps  32*\t(%rsp), %ymm0, %ymm5
        vfmadd231ps 128+32*\t(%rsp), %ymm1, %ymm5
        vfmadd231ps 256+32*\t(%rsp), %ymm2, %ymm5
        vfmadd231ps 384+32*\t(%rsp), %ymm3, %ymm5
        vmulps  512+32*\t(%rsp), %ymm4, %ymm6
        vaddps  %ymm6, %ymm5, %ymm5
        vandps  %ymm8, %ymm5, %ymm6
        vcmpps  $0x15, %ymm9, %ymm6, %ymm6      // _CMP_NLT_UQ
        vorps   %ymm6, %ymm7, %ymm7
        vmovups %ymm5, 20480*\t(%rdi,%rax)
        .endr
        addq    $32, %rax
        cmpq    $20480, %rax
        jb      1b
        xorl    %eax, %eax
        vmovmskps %ymm7, %ecx
        testl   %ecx, %ecx
        setnz   %al
        vzeroupper
        addq    $640, %rsp
        .cfi_adjust_cfa_offset -640
        ret
        .cfi_endproc
        .size   rapid_asm_residual_row, .-rapid_asm_residual_row

        .section .rodata
        .p2align 2
.Lwire_tbl:
        .long   .Lwire_1 - .Lwire_tbl
        .long   .Lwire_2 - .Lwire_tbl
        .long   .Lwire_3 - .Lwire_tbl
        .long   .Lwire_4 - .Lwire_tbl
        .long   .Lwire_5 - .Lwire_tbl
        .long   .Lwire_6 - .Lwire_tbl
.Lout_tbl:
        .long   .Lout_1 - .Lout_tbl
        .long   .Lout_2 - .Lout_tbl
        .long   .Lout_3 - .Lout_tbl
        .long   .Lout_4 - .Lout_tbl
        .long   .Lout_5 - .Lout_tbl
        .long   .Lout_6 - .Lout_tbl
.Llimit:
        .float  65520.0
.Linf:
        .long   0x7f800000

        .section .note.GNU-stack,"",@progbits
