// AVX2 kernels matching native/drafts.cpp (-ffp-contract=off).

        .text

// float rapid_asm_draft_dot(const float *gate, const float *to, int rank)
// Products are 8-wide; adds stay in element order, as the C++ build rounds.
        .globl  rapid_asm_draft_dot
        .hidden rapid_asm_draft_dot
        .type   rapid_asm_draft_dot, @function
        .p2align 4
rapid_asm_draft_dot:
        .cfi_startproc
        vxorps  %xmm0, %xmm0, %xmm0
        movslq  %edx, %rdx
        xorl    %eax, %eax
        movq    %rdx, %rcx
        andq    $-8, %rcx
        jle     2f
1:      vmovups (%rdi,%rax,4), %ymm1
        vmulps  (%rsi,%rax,4), %ymm1, %ymm1
        vextractf128 $1, %ymm1, %xmm2
        .irp    x,1,2
        vaddss  %xmm\x, %xmm0, %xmm0
        vmovshdup %xmm\x, %xmm3
        vaddss  %xmm3, %xmm0, %xmm0
        vmovhlps %xmm\x, %xmm\x, %xmm3
        vaddss  %xmm3, %xmm0, %xmm0
        vshufps $0xff, %xmm\x, %xmm\x, %xmm3
        vaddss  %xmm3, %xmm0, %xmm0
        .endr
        addq    $8, %rax
        cmpq    %rcx, %rax
        jl      1b
2:      cmpq    %rdx, %rax
        jge     3f
        vmovss  (%rdi,%rax,4), %xmm1
        vmulss  (%rsi,%rax,4), %xmm1, %xmm1
        vaddss  %xmm1, %xmm0, %xmm0
        incq    %rax
        jmp     2b
3:      vzeroupper
        ret
        .cfi_endproc
        .size   rapid_asm_draft_dot, .-rapid_asm_draft_dot

// void rapid_asm_bf16_mul_f32(const uint16_t *gates_row,
//                             const float *before_row, float *dst, int rank)
        .globl  rapid_asm_bf16_mul_f32
        .hidden rapid_asm_bf16_mul_f32
        .type   rapid_asm_bf16_mul_f32, @function
        .p2align 4
rapid_asm_bf16_mul_f32:
        .cfi_startproc
        movslq  %ecx, %rcx
        xorl    %eax, %eax
        movq    %rcx, %r8
        andq    $-8, %r8
        jle     2f
1:      vpmovzxwd (%rdi,%rax,2), %ymm0
        vpslld  $16, %ymm0, %ymm0
        vmulps  (%rsi,%rax,4), %ymm0, %ymm0
        vmovups %ymm0, (%rdx,%rax,4)
        addq    $8, %rax
        cmpq    %r8, %rax
        jl      1b
2:      cmpq    %rcx, %rax
        jge     3f
        movzwl  (%rdi,%rax,2), %r9d
        shll    $16, %r9d
        vmovd   %r9d, %xmm0
        vmulss  (%rsi,%rax,4), %xmm0, %xmm0
        vmovss  %xmm0, (%rdx,%rax,4)
        incq    %rax
        jmp     2b
3:      vzeroupper
        ret
        .cfi_endproc
        .size   rapid_asm_bf16_mul_f32, .-rapid_asm_bf16_mul_f32

        .section .note.GNU-stack,"",@progbits
