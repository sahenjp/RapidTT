// AVX2/F16C kernels matching native/vector.cpp (-ffp-contract=off).

        .text

        // Separate products: even lanes a-b, odd lanes a+b.
        .macro  ROTATE i, cs
        vmovups 32*\i(%rax), %ymm0
        vmovsldup %ymm0, %ymm1
        vmovshdup %ymm0, %ymm2
        vmulps  %ymm\cs, %ymm1, %ymm1
        vpermilps $0xb1, %ymm\cs, %ymm3
        vmulps  %ymm3, %ymm2, %ymm2
        vaddsubps %ymm2, %ymm1, %ymm1
        vmovups %ymm1, 32*\i(%rax)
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
        salq    $2, %rsi                // stride in bytes
        leaq    1792(%rcx), %rcx        // tail of the first head: +448 floats
1:      movq    %rcx, %rax
        movl    %edx, %r10d
2:
        ROTATE  0, 8
        ROTATE  1, 9
        ROTATE  2, 10
        ROTATE  3, 11
        ROTATE  4, 12
        ROTATE  5, 13
        ROTATE  6, 14
        ROTATE  7, 15
        addq    $2048, %rax             // 512 floats per head
        decl    %r10d
        jnz     2b
        addq    %rsi, %rcx
        decl    %edi
        jnz     1b
        vzeroupper
        xorl    %eax, %eax
        ret
9:      movl    $-1, %eax
        ret
        .cfi_endproc
        .size   rapid_asm_rotate_heads, .-rapid_asm_rotate_heads

// int rapid_asm_combine_row(int n, const float *src, float *out, uint8_t *wire)
        .globl  rapid_asm_combine_row
        .hidden rapid_asm_combine_row
        .type   rapid_asm_combine_row, @function
        .p2align 4
rapid_asm_combine_row:
        .cfi_startproc
        movslq  %edi, %r8
        imulq   $20480, %r8, %r8        // bytes in n rows
        testq   %rcx, %rcx
        jz      5f
        // Wire mode: empty rows are not sent.
        testl   %edi, %edi
        jle     8f
        vpcmpeqd %ymm4, %ymm4, %ymm4
        vpsrld  $1, %ymm4, %ymm4        // abs mask
        vbroadcastss .Llimit(%rip), %ymm5
        vxorps  %xmm3, %xmm3, %xmm3     // bad lanes
        xorl    %eax, %eax              // byte offset in row
1:      vxorps  %xmm0, %xmm0, %xmm0
        cmpl    $1, %edi
        je      3f
        leaq    (%rsi,%rax), %r9
        movl    $20480, %r10d
2:      vaddps  (%r9,%r10), %ymm0, %ymm0
        addq    $20480, %r10
        cmpq    %r8, %r10
        jb      2b
        // Head is added after the tail sum, as add.reduceat does.
        vmovups (%rsi,%rax), %ymm1
        vaddps  %ymm0, %ymm1, %ymm0
        jmp     4f
3:      vmovups (%rsi,%rax), %ymm0
4:      vandps  %ymm4, %ymm0, %ymm1
        vcmpps  $0x15, %ymm5, %ymm1, %ymm1      // _CMP_NLT_UQ
        vorps   %ymm1, %ymm3, %ymm3
        vcvtps2ph $8, %ymm0, %xmm1
        movq    %rax, %r9
        shrq    $1, %r9
        vmovdqu %xmm1, (%rcx,%r9)
        addq    $32, %rax
        cmpq    $20480, %rax
        jb      1b
        xorl    %eax, %eax
        vmovmskps %ymm3, %r9d
        testl   %r9d, %r9d
        setnz   %al
        vzeroupper
        ret
        // Out mode: left-to-right from +0.
5:      xorl    %eax, %eax
6:      vxorps  %xmm0, %xmm0, %xmm0
        testl   %edi, %edi
        jle     10f
        leaq    (%rsi,%rax), %r9
        xorl    %r10d, %r10d
7:      vaddps  (%r9,%r10), %ymm0, %ymm0
        addq    $20480, %r10
        cmpq    %r8, %r10
        jb      7b
10:     vmovups %ymm0, (%rdx,%rax)
        addq    $32, %rax
        cmpq    $20480, %rax
        jb      6b
        vzeroupper
8:      xorl    %eax, %eax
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
.Llimit:
        .float  65520.0
.Linf:
        .long   0x7f800000

        .section .note.GNU-stack,"",@progbits
