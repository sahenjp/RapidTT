// F16C/AVX2 row conversions matching native/rows.cpp.

        .text

// void rapid_asm_f16_to_f32_row(const uint16_t *src, float *dst, int width)
        .globl  rapid_asm_f16_to_f32_row
        .hidden rapid_asm_f16_to_f32_row
        .type   rapid_asm_f16_to_f32_row, @function
        .p2align 4
rapid_asm_f16_to_f32_row:
        .cfi_startproc
        movslq  %edx, %rdx
        xorl    %eax, %eax
        movq    %rdx, %rcx
        andq    $-8, %rcx
        jle     2f
1:      vcvtph2ps (%rdi,%rax,2), %ymm0
        vmovups %ymm0, (%rsi,%rax,4)
        addq    $8, %rax
        cmpq    %rcx, %rax
        jl      1b
2:      cmpq    %rdx, %rax
        jge     3f
        movzwl  (%rdi,%rax,2), %ecx
        vmovd   %ecx, %xmm0
        vcvtph2ps %xmm0, %xmm0
        vmovss  %xmm0, (%rsi,%rax,4)
        incq    %rax
        jmp     2b
3:      vzeroupper
        ret
        .cfi_endproc
        .size   rapid_asm_f16_to_f32_row, .-rapid_asm_f16_to_f32_row

// void rapid_asm_f32_to_bf16_rne(const float *src, uint16_t *dst, int count)
// word = (bits + 0x7fff + (bits >> 16 & 1)) >> 16, wrapping at 32 bits.
        .globl  rapid_asm_f32_to_bf16_rne
        .hidden rapid_asm_f32_to_bf16_rne
        .type   rapid_asm_f32_to_bf16_rne, @function
        .p2align 4
rapid_asm_f32_to_bf16_rne:
        .cfi_startproc
        movslq  %edx, %rdx
        xorl    %eax, %eax
        movq    %rdx, %rcx
        andq    $-8, %rcx
        jle     2f
        vpcmpeqd %ymm2, %ymm2, %ymm2
        vpsrld  $31, %ymm2, %ymm3       // 1
        vpsrld  $17, %ymm2, %ymm2       // 0x7fff
1:      vmovdqu (%rdi,%rax,4), %ymm0
        vpsrld  $16, %ymm0, %ymm1
        vpand   %ymm3, %ymm1, %ymm1
        vpaddd  %ymm2, %ymm1, %ymm1
        vpaddd  %ymm1, %ymm0, %ymm0
        vpsrld  $16, %ymm0, %ymm0
        vextracti128 $1, %ymm0, %xmm1
        vpackusdw %xmm1, %xmm0, %xmm0
        vmovdqu %xmm0, (%rsi,%rax,2)
        addq    $8, %rax
        cmpq    %rcx, %rax
        jl      1b
2:      cmpq    %rdx, %rax
        jge     3f
        movl    (%rdi,%rax,4), %ecx
        movl    %ecx, %r8d
        shrl    $16, %r8d
        andl    $1, %r8d
        leal    0x7fff(%rcx,%r8), %ecx
        shrl    $16, %ecx
        movw    %cx, (%rsi,%rax,2)
        incq    %rax
        jmp     2b
3:      vzeroupper
        ret
        .cfi_endproc
        .size   rapid_asm_f32_to_bf16_rne, .-rapid_asm_f32_to_bf16_rne

        .section .note.GNU-stack,"",@progbits
