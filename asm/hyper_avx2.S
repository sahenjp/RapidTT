// AVX2/FMA kernels matching native/hyper.cpp.

        .text

// Jumps to \no unless %xmm0 ranks strictly above \b (NaN ranks last).
        .macro  UNLESS_BETTER b, no
        vmovss  \b, %xmm1
        vucomiss %xmm1, %xmm0
        ja      .Lyes\@
        vucomiss %xmm1, %xmm1
        jnp     \no
        vucomiss %xmm0, %xmm0
        jp      \no
.Lyes\@:
        .endm

// void rapid_asm_top6_row(const float *row, int64_t *out_ids)
// Red zone: int top[6] at -24(%rsp).
        .globl  rapid_asm_top6_row
        .hidden rapid_asm_top6_row
        .type   rapid_asm_top6_row, @function
        .p2align 4
rapid_asm_top6_row:
        .cfi_startproc
        xorl    %ecx, %ecx              // i
.Lnext:
        cmpl    $6, %ecx
        jl      .Lcandidate
        movslq  -4(%rsp), %rax          // top[5]
        testl   $7, %ecx
        jz      .Lblock
.Lscalar:
        vmovss  (%rdi,%rcx,4), %xmm0
        UNLESS_BETTER "(%rdi,%rax,4)", .Lskip
        movl    $5, %edx                // pos
        jmp     .Lshift
        // Skip 8 lanes at once while none beats a non-NaN threshold.
.Lblock:
        cmpl    $384, %ecx
        jae     .Lsort
        vbroadcastss (%rdi,%rax,4), %ymm2
        vucomiss %xmm2, %xmm2
        jp      .Lscalar
        vmovups (%rdi,%rcx,4), %ymm3
        vcmpps  $0x1e, %ymm2, %ymm3, %ymm3      // _CMP_GT_OQ
        vmovmskps %ymm3, %edx
        testl   %edx, %edx
        jnz     .Lscalar
        addl    $8, %ecx
        jmp     .Lblock
.Lcandidate:
        vmovss  (%rdi,%rcx,4), %xmm0
        movl    %ecx, %edx              // pos = i
.Lshift:
        testl   %edx, %edx
        jz      .Lplace
        movslq  -28(%rsp,%rdx,4), %r8   // top[pos-1]
        UNLESS_BETTER "(%rdi,%r8,4)", .Lplace
        movl    %r8d, -24(%rsp,%rdx,4)
        decl    %edx
        jmp     .Lshift
.Lplace:
        movl    %ecx, -24(%rsp,%rdx,4)
.Lskip:
        incl    %ecx
        cmpl    $384, %ecx
        jb      .Lnext
        // Insertion sort of the winning IDs.
.Lsort:
        movl    $1, %ecx
1:      movl    -24(%rsp,%rcx,4), %eax
        movl    %ecx, %edx
2:      movl    -28(%rsp,%rdx,4), %r8d
        cmpl    %eax, %r8d
        jle     3f
        movl    %r8d, -24(%rsp,%rdx,4)
        decl    %edx
        jnz     2b
3:      movl    %eax, -24(%rsp,%rdx,4)
        incl    %ecx
        cmpl    $6, %ecx
        jb      1b
        .irp    k,0,1,2,3,4,5
        movslq  -24+4*\k(%rsp), %rax
        movq    %rax, 8*\k(%rsi)
        .endr
        vzeroupper
        ret
        .cfi_endproc
        .size   rapid_asm_top6_row, .-rapid_asm_top6_row

// float rapid_asm_sum_sq_20480(const float *x)
        .globl  rapid_asm_sum_sq_20480
        .hidden rapid_asm_sum_sq_20480
        .type   rapid_asm_sum_sq_20480, @function
        .p2align 4
rapid_asm_sum_sq_20480:
        .cfi_startproc
        vxorps  %ymm0, %ymm0, %ymm0
        vxorps  %ymm1, %ymm1, %ymm1
        vxorps  %ymm2, %ymm2, %ymm2
        vxorps  %ymm3, %ymm3, %ymm3
        xorl    %eax, %eax
1:      vmovups (%rdi,%rax), %ymm4
        vmovups 32(%rdi,%rax), %ymm5
        vmovups 64(%rdi,%rax), %ymm6
        vmovups 96(%rdi,%rax), %ymm7
        vfmadd231ps %ymm4, %ymm4, %ymm0
        vfmadd231ps %ymm5, %ymm5, %ymm1
        vfmadd231ps %ymm6, %ymm6, %ymm2
        vfmadd231ps %ymm7, %ymm7, %ymm3
        addq    $128, %rax
        cmpq    $81920, %rax
        jb      1b
        vaddps  %ymm1, %ymm0, %ymm0
        vaddps  %ymm3, %ymm2, %ymm2
        vaddps  %ymm2, %ymm0, %ymm0
        vextractf128 $1, %ymm0, %xmm1
        vaddps  %xmm1, %xmm0, %xmm0
        vmovhlps %xmm0, %xmm0, %xmm1
        vaddps  %xmm1, %xmm0, %xmm0
        vmovshdup %xmm0, %xmm1
        vaddss  %xmm1, %xmm0, %xmm0
        vzeroupper
        ret
        .cfi_endproc
        .size   rapid_asm_sum_sq_20480, .-rapid_asm_sum_sq_20480

// _MM_TRANSPOSE4_PS on xmm0..xmm3; clobbers xmm5..xmm8.
        .macro  TRANSPOSE4
        vunpcklps %xmm1, %xmm0, %xmm5
        vunpcklps %xmm3, %xmm2, %xmm6
        vunpckhps %xmm1, %xmm0, %xmm7
        vunpckhps %xmm3, %xmm2, %xmm8
        vmovlhps %xmm6, %xmm5, %xmm0
        vmovhlps %xmm5, %xmm6, %xmm1
        vmovlhps %xmm8, %xmm7, %xmm2
        vmovhlps %xmm7, %xmm8, %xmm3
        .endm

// Divides each lane by its sum over xmm0..xmm3 plus epsilon (xmm4).
        .macro  NORMALIZE
        vaddps  %xmm1, %xmm0, %xmm5
        vaddps  %xmm2, %xmm5, %xmm5
        vaddps  %xmm3, %xmm5, %xmm5
        vaddps  %xmm4, %xmm5, %xmm5
        vdivps  %xmm5, %xmm0, %xmm0
        vdivps  %xmm5, %xmm1, %xmm1
        vdivps  %xmm5, %xmm2, %xmm2
        vdivps  %xmm5, %xmm3, %xmm3
        .endm

// void rapid_asm_sinkhorn_4x4(float *p)
        .globl  rapid_asm_sinkhorn_4x4
        .hidden rapid_asm_sinkhorn_4x4
        .type   rapid_asm_sinkhorn_4x4, @function
        .p2align 4
rapid_asm_sinkhorn_4x4:
        .cfi_startproc
        vmovups (%rdi), %xmm0
        vmovups 16(%rdi), %xmm1
        vmovups 32(%rdi), %xmm2
        vmovups 48(%rdi), %xmm3
        vbroadcastss .Leps(%rip), %xmm4
        // Iteration 0 runs the second pass only.
        NORMALIZE
        movl    $19, %eax
        .p2align 4
1:      TRANSPOSE4
        NORMALIZE
        TRANSPOSE4
        NORMALIZE
        decl    %eax
        jnz     1b
        vmovups %xmm0, (%rdi)
        vmovups %xmm1, 16(%rdi)
        vmovups %xmm2, 32(%rdi)
        vmovups %xmm3, 48(%rdi)
        vzeroupper
        ret
        .cfi_endproc
        .size   rapid_asm_sinkhorn_4x4, .-rapid_asm_sinkhorn_4x4

        .section .rodata
        .p2align 2
.Leps:
        .float  1.0e-6

        .section .note.GNU-stack,"",@progbits
