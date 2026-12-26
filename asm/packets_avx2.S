// AVX2 TB1920 packet repack matching page() in native/packets.cpp.
// Vectors are 32 words (128 bytes). Stack: p[14] deinterleaved input,
// m[15] mantissas and fifth trits, o[14] new packet.

        .set    P, 0
        .set    M, P + 14*128
        .set    O, M + 15*128
        .set    FRAME, O + 14*128

        .text

// count = (x >= k1) + (x >= k2); x -= count * k1. Clobbers ymm1, ymm2, ymm7.
        .macro  DIGIT k1, k2, count
        vpmaxub %ymm\k1, %ymm0, %ymm1
        vpcmpeqb %ymm0, %ymm1, %ymm1
        vpmaxub %ymm\k2, %ymm0, %ymm2
        vpcmpeqb %ymm0, %ymm2, %ymm2
        vpand   %ymm\k1, %ymm1, %ymm7
        vpsubb  %ymm7, %ymm0, %ymm0
        vpand   %ymm\k1, %ymm2, %ymm7
        vpsubb  %ymm7, %ymm0, %ymm0
        vpaddb  %ymm2, %ymm1, %ymm1
        vpxor   %xmm7, %xmm7, %xmm7
        vpsubb  %ymm1, %ymm7, %ymm\count
        .endm

// Trit value to sign-magnitude field: v | v >> 1, per byte.
        .macro  FIELD reg
        vpsrlw  $1, %ymm\reg, %ymm7
        vpand   .Lhalf(%rip), %ymm7, %ymm7
        vpor    %ymm7, %ymm\reg, %ymm\reg
        .endm

// Unpacks 32 five-trit bytes; fifth trit goes to field \i of its byte.
        .macro  TRITS src, four, fifth, i
        vmovdqu \src(%rsp), %ymm0
        DIGIT   8, 9, 3                 // e: 81
        DIGIT   10, 11, 4               // d: 27
        DIGIT   12, 13, 5               // c: 9
        DIGIT   14, 15, 6               // b: 3
        FIELD   0
        FIELD   3
        FIELD   4
        FIELD   5
        FIELD   6
        // four = ((d << 2 | c) << 2 | b) << 2 | x
        .irp    d,5,6,0
        vpaddb  %ymm4, %ymm4, %ymm4
        vpaddb  %ymm4, %ymm4, %ymm4
        vpor    %ymm\d, %ymm4, %ymm4
        .endr
        vmovdqu %ymm4, \four(%rsp)
        .if     \i
        vpsllw  $(2*\i), %ymm3, %ymm3
        vpor    \fifth(%rsp), %ymm3, %ymm3
        .endif
        vmovdqu %ymm3, \fifth(%rsp)
        .endm

// One lane chunk of row triple \r: offsets of o[first], o[second], o[signs].
        .macro  MERGE r, first, second, signs, at
        vmovdqu M+(3*\r)*128+\at(%rsp), %ymm0   // c0
        vmovdqu M+(3*\r+1)*128+\at(%rsp), %ymm1 // c1
        vmovdqu M+(3*\r+2)*128+\at(%rsp), %ymm2 // c2
        vpsrld  $1, %ymm2, %ymm3
        vpand   %ymm15, %ymm3, %ymm3            // s2
        vpand   %ymm0, %ymm3, %ymm4             // e0 = s2 & c0
        vpandn  %ymm3, %ymm0, %ymm5
        vpand   %ymm15, %ymm5, %ymm5            // e1 = s2 & ~c0 & low
        vpslld  $1, %ymm4, %ymm6                // e0 << 1
        vpor    %ymm6, %ymm4, %ymm7             // both0
        vpslld  $1, %ymm5, %ymm8                // e1 << 1
        vpor    %ymm8, %ymm5, %ymm9             // both1
        vpandn  %ymm0, %ymm7, %ymm10
        vpor    %ymm6, %ymm10, %ymm10
        vpandn  %ymm10, %ymm9, %ymm10
        vpand   %ymm9, %ymm1, %ymm11
        vpor    %ymm11, %ymm10, %ymm10
        vmovdqu %ymm10, O+\first*128+\at(%rsp)
        vpandn  %ymm1, %ymm9, %ymm10
        vpor    %ymm8, %ymm10, %ymm10
        vmovdqu %ymm10, O+\second*128+\at(%rsp)
        vpand   %ymm15, %ymm2, %ymm10
        vpandn  %ymm10, %ymm3, %ymm10           // c2 & low & ~s2
        vpsrld  $1, %ymm0, %ymm11
        vpand   %ymm11, %ymm4, %ymm11           // e0 & c0 >> 1
        vpor    %ymm11, %ymm10, %ymm10
        .if     \r % 2
        vpslld  $1, %ymm10, %ymm10
        .endif
        vpor    O+\signs*128+\at(%rsp), %ymm10, %ymm10
        vmovdqu %ymm10, O+\signs*128+\at(%rsp)
        .endm

// int rapid_asm_tb1920_packet(const uint8_t *packet, uint8_t *out)
// Returns 1 if any of the first 1536 trit bytes is >= 243, 0 otherwise.
        .globl  rapid_asm_tb1920_packet
        .hidden rapid_asm_tb1920_packet
        .type   rapid_asm_tb1920_packet, @function
        .p2align 4
rapid_asm_tb1920_packet:
        .cfi_startproc
        pushq   %rbp
        .cfi_def_cfa_offset 16
        .cfi_offset %rbp, -16
        movq    %rsp, %rbp
        .cfi_def_cfa_register %rbp
        andq    $-32, %rsp
        // Probe so the frame cannot jump over a 4 KiB guard page.
        subq    $4096, %rsp
        orq     $0, (%rsp)
        subq    $(FRAME - 4096), %rsp

        // Deinterleave first 6 blocks (1536 bytes) while tracking max trit byte.
        vpxor   %xmm14, %xmm14, %xmm14
        vpxor   %xmm15, %xmm15, %xmm15
        leaq    P(%rsp), %rdx
        movl    $6, %ecx
1:
        vmovups 0(%rdi), %ymm0
        vmovups 32(%rdi), %ymm1
        vpmaxub %ymm0, %ymm14, %ymm14
        vpmaxub %ymm1, %ymm15, %ymm15
        vshufps $0x88, %ymm1, %ymm0, %ymm2
        vshufps $0xdd, %ymm1, %ymm0, %ymm3
        vpermq  $0xd8, %ymm2, %ymm2
        vpermq  $0xd8, %ymm3, %ymm3
        vmovdqu %ymm2, 0(%rdx)
        vmovdqu %ymm3, 128(%rdx)
        vmovups 64(%rdi), %ymm0
        vmovups 96(%rdi), %ymm1
        vpmaxub %ymm0, %ymm14, %ymm14
        vpmaxub %ymm1, %ymm15, %ymm15
        vshufps $0x88, %ymm1, %ymm0, %ymm2
        vshufps $0xdd, %ymm1, %ymm0, %ymm3
        vpermq  $0xd8, %ymm2, %ymm2
        vpermq  $0xd8, %ymm3, %ymm3
        vmovdqu %ymm2, 32(%rdx)
        vmovdqu %ymm3, 160(%rdx)
        vmovups 128(%rdi), %ymm0
        vmovups 160(%rdi), %ymm1
        vpmaxub %ymm0, %ymm14, %ymm14
        vpmaxub %ymm1, %ymm15, %ymm15
        vshufps $0x88, %ymm1, %ymm0, %ymm2
        vshufps $0xdd, %ymm1, %ymm0, %ymm3
        vpermq  $0xd8, %ymm2, %ymm2
        vpermq  $0xd8, %ymm3, %ymm3
        vmovdqu %ymm2, 64(%rdx)
        vmovdqu %ymm3, 192(%rdx)
        vmovups 192(%rdi), %ymm0
        vmovups 224(%rdi), %ymm1
        vpmaxub %ymm0, %ymm14, %ymm14
        vpmaxub %ymm1, %ymm15, %ymm15
        vshufps $0x88, %ymm1, %ymm0, %ymm2
        vshufps $0xdd, %ymm1, %ymm0, %ymm3
        vpermq  $0xd8, %ymm2, %ymm2
        vpermq  $0xd8, %ymm3, %ymm3
        vmovdqu %ymm2, 96(%rdx)
        vmovdqu %ymm3, 224(%rdx)
        addq    $256, %rdi
        addq    $256, %rdx
        decl    %ecx
        jnz     1b

        vpmaxub %ymm14, %ymm15, %ymm15
        vpsubusb .Lk242(%rip), %ymm15, %ymm15
        xorl    %r8d, %r8d
        vptest  %ymm15, %ymm15
        setnz   %r8b

        // Block 6 (bytes 1536..1791): raw mantissa tail and exponents (not 5-trit).
        .irp    k,0,1,2,3
        vmovups 64*\k(%rdi), %ymm0
        vmovups 64*\k+32(%rdi), %ymm1
        vshufps $0x88, %ymm1, %ymm0, %ymm2
        vshufps $0xdd, %ymm1, %ymm0, %ymm3
        vpermq  $0xd8, %ymm2, %ymm2
        vpermq  $0xd8, %ymm3, %ymm3
        vmovdqu %ymm2, 32*\k(%rdx)
        vmovdqu %ymm3, 128+32*\k(%rdx)
        .endr

        vpbroadcastb .Lk81(%rip), %ymm8
        vpbroadcastb .Lk162(%rip), %ymm9
        vpbroadcastb .Lk27(%rip), %ymm10
        vpbroadcastb .Lk54(%rip), %ymm11
        vpbroadcastb .Lk9(%rip), %ymm12
        vpbroadcastb .Lk18(%rip), %ymm13
        vpbroadcastb .Lk3(%rip), %ymm14
        vpbroadcastb .Lk6(%rip), %ymm15
        TRITS   P+0, M+0, M+1536, 0
        TRITS   P+32, M+32, M+1568, 0
        TRITS   P+64, M+64, M+1600, 0
        TRITS   P+96, M+96, M+1632, 0
        TRITS   P+128, M+128, M+1536, 1
        TRITS   P+160, M+160, M+1568, 1
        TRITS   P+192, M+192, M+1600, 1
        TRITS   P+224, M+224, M+1632, 1
        TRITS   P+256, M+256, M+1536, 2
        TRITS   P+288, M+288, M+1568, 2
        TRITS   P+320, M+320, M+1600, 2
        TRITS   P+352, M+352, M+1632, 2
        TRITS   P+384, M+384, M+1536, 3
        TRITS   P+416, M+416, M+1568, 3
        TRITS   P+448, M+448, M+1600, 3
        TRITS   P+480, M+480, M+1632, 3
        TRITS   P+512, M+512, M+1664, 0
        TRITS   P+544, M+544, M+1696, 0
        TRITS   P+576, M+576, M+1728, 0
        TRITS   P+608, M+608, M+1760, 0
        TRITS   P+640, M+640, M+1664, 1
        TRITS   P+672, M+672, M+1696, 1
        TRITS   P+704, M+704, M+1728, 1
        TRITS   P+736, M+736, M+1760, 1
        TRITS   P+768, M+768, M+1664, 2
        TRITS   P+800, M+800, M+1696, 2
        TRITS   P+832, M+832, M+1728, 2
        TRITS   P+864, M+864, M+1760, 2
        TRITS   P+896, M+896, M+1664, 3
        TRITS   P+928, M+928, M+1696, 3
        TRITS   P+960, M+960, M+1728, 3
        TRITS   P+992, M+992, M+1760, 3
        TRITS   P+1024, M+1024, M+1792, 0
        TRITS   P+1056, M+1056, M+1824, 0
        TRITS   P+1088, M+1088, M+1856, 0
        TRITS   P+1120, M+1120, M+1888, 0
        TRITS   P+1152, M+1152, M+1792, 1
        TRITS   P+1184, M+1184, M+1824, 1
        TRITS   P+1216, M+1216, M+1856, 1
        TRITS   P+1248, M+1248, M+1888, 1
        TRITS   P+1280, M+1280, M+1792, 2
        TRITS   P+1312, M+1312, M+1824, 2
        TRITS   P+1344, M+1344, M+1856, 2
        TRITS   P+1376, M+1376, M+1888, 2
        TRITS   P+1408, M+1408, M+1792, 3
        TRITS   P+1440, M+1440, M+1824, 3
        TRITS   P+1472, M+1472, M+1856, 3
        TRITS   P+1504, M+1504, M+1888, 3

        // o[13] is the last raw vector of mantissa bytes; o[2], o[7], o[12] collect signs.
        vpxor   %xmm0, %xmm0, %xmm0
        vmovdqu %ymm0, O+256(%rsp)
        vmovdqu %ymm0, O+896(%rsp)
        vmovdqu %ymm0, O+1536(%rsp)
        vmovdqu %ymm0, O+288(%rsp)
        vmovdqu %ymm0, O+928(%rsp)
        vmovdqu %ymm0, O+1568(%rsp)
        vmovdqu %ymm0, O+320(%rsp)
        vmovdqu %ymm0, O+960(%rsp)
        vmovdqu %ymm0, O+1600(%rsp)
        vmovdqu %ymm0, O+352(%rsp)
        vmovdqu %ymm0, O+992(%rsp)
        vmovdqu %ymm0, O+1632(%rsp)
        vmovdqu P+1536(%rsp), %ymm0
        vmovdqu %ymm0, O+1664(%rsp)
        vmovdqu P+1568(%rsp), %ymm0
        vmovdqu %ymm0, O+1696(%rsp)
        vmovdqu P+1600(%rsp), %ymm0
        vmovdqu %ymm0, O+1728(%rsp)
        vmovdqu P+1632(%rsp), %ymm0
        vmovdqu %ymm0, O+1760(%rsp)
        vpbroadcastd .Llow(%rip), %ymm15
        MERGE   0, 0, 1, 2, 0
        MERGE   0, 0, 1, 2, 32
        MERGE   0, 0, 1, 2, 64
        MERGE   0, 0, 1, 2, 96
        MERGE   1, 3, 4, 2, 0
        MERGE   1, 3, 4, 2, 32
        MERGE   1, 3, 4, 2, 64
        MERGE   1, 3, 4, 2, 96
        MERGE   2, 5, 6, 7, 0
        MERGE   2, 5, 6, 7, 32
        MERGE   2, 5, 6, 7, 64
        MERGE   2, 5, 6, 7, 96
        MERGE   3, 8, 9, 7, 0
        MERGE   3, 8, 9, 7, 32
        MERGE   3, 8, 9, 7, 64
        MERGE   3, 8, 9, 7, 96
        MERGE   4, 10, 11, 12, 0
        MERGE   4, 10, 11, 12, 32
        MERGE   4, 10, 11, 12, 64
        MERGE   4, 10, 11, 12, 96

        // Interleave vector pairs back into 7 blocks.
        leaq    O(%rsp), %rdx
        movl    $7, %ecx
2:
        vmovdqu 0(%rdx), %ymm0
        vmovdqu 128(%rdx), %ymm1
        vpunpckldq %ymm1, %ymm0, %ymm2
        vpunpckhdq %ymm1, %ymm0, %ymm3
        vperm2i128 $0x20, %ymm3, %ymm2, %ymm0
        vperm2i128 $0x31, %ymm3, %ymm2, %ymm1
        vmovdqu %ymm0, 0(%rsi)
        vmovdqu %ymm1, 32(%rsi)
        vmovdqu 32(%rdx), %ymm0
        vmovdqu 160(%rdx), %ymm1
        vpunpckldq %ymm1, %ymm0, %ymm2
        vpunpckhdq %ymm1, %ymm0, %ymm3
        vperm2i128 $0x20, %ymm3, %ymm2, %ymm0
        vperm2i128 $0x31, %ymm3, %ymm2, %ymm1
        vmovdqu %ymm0, 64(%rsi)
        vmovdqu %ymm1, 96(%rsi)
        vmovdqu 64(%rdx), %ymm0
        vmovdqu 192(%rdx), %ymm1
        vpunpckldq %ymm1, %ymm0, %ymm2
        vpunpckhdq %ymm1, %ymm0, %ymm3
        vperm2i128 $0x20, %ymm3, %ymm2, %ymm0
        vperm2i128 $0x31, %ymm3, %ymm2, %ymm1
        vmovdqu %ymm0, 128(%rsi)
        vmovdqu %ymm1, 160(%rsi)
        vmovdqu 96(%rdx), %ymm0
        vmovdqu 224(%rdx), %ymm1
        vpunpckldq %ymm1, %ymm0, %ymm2
        vpunpckhdq %ymm1, %ymm0, %ymm3
        vperm2i128 $0x20, %ymm3, %ymm2, %ymm0
        vperm2i128 $0x31, %ymm3, %ymm2, %ymm1
        vmovdqu %ymm0, 192(%rsi)
        vmovdqu %ymm1, 224(%rsi)
        addq    $256, %rdx
        addq    $256, %rsi
        decl    %ecx
        jnz     2b

        // Exponent bytes pass through at offset 1792.
        vmovdqu P+1664(%rsp), %ymm0
        vmovdqu %ymm0, 0(%rsi)
        vmovdqu P+1696(%rsp), %ymm0
        vmovdqu %ymm0, 32(%rsi)
        vmovdqu P+1728(%rsp), %ymm0
        vmovdqu %ymm0, 64(%rsi)
        vmovdqu P+1760(%rsp), %ymm0
        vmovdqu %ymm0, 96(%rsi)
        vzeroupper
        movl    %r8d, %eax
        leave
        .cfi_def_cfa %rsp, 8
        ret
        .cfi_endproc
        .size   rapid_asm_tb1920_packet, .-rapid_asm_tb1920_packet

        .section .rodata
        .p2align 5
.Lhalf:
        .fill   32, 1, 0x7f
.Lk242:
        .fill   32, 1, 242
        .p2align 2
.Llow:
        .long   0x55555555
.Lk81:
        .byte   81
.Lk162:
        .byte   162
.Lk27:
        .byte   27
.Lk54:
        .byte   54
.Lk9:
        .byte   9
.Lk18:
        .byte   18
.Lk3:
        .byte   3
.Lk6:
        .byte   6

        .section .note.GNU-stack,"",@progbits
