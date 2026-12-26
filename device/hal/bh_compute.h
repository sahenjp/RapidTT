// Tensix compute for UNPACK, MATH and PACK: matmul, copy, tilize, untilize, reduce, SFPU and packing.
//
// One source serves all three processors: each call does the part of the processor it runs on and nothing
// on the others. bh_compute_init() comes first, then bh_compute_hw_startup() before any other call. An
// operation needs its init again after the init of another one. SFPU functions need none.
//
// Tiles have 32 columns and 32 rows (four faces), or 16 and fewer rows (two faces). Tile indices of
// inputs count from the read pointer of their buffer.
#ifndef BH_COMPUTE_H
#define BH_COMPUTE_H

#include "bh_cb.h"
#include "bh_regs.h"

// ---- Instructions ----
#define BH_TT(opcode, params) ((uint32_t)(opcode) << 24 | (uint32_t)(params))
BH_INLINE void bh_tt(uint32_t insn) { bh_reg_write(BH_INSTRN_BUF_BASE, insn); }

#define BH_TT_NOP BH_TT(BH_OPC_NOP, 0)
#define BH_TT_DMANOP BH_TT(BH_OPC_DMANOP, 0)
#define BH_TT_STALLWAIT(units, conditions) BH_TT(BH_OPC_STALLWAIT, (units) << 15 | (conditions))
#define BH_TT_SETC16(reg, value) BH_TT(BH_OPC_SETC16, (reg) << 16 | (value))
#define BH_TT_WRCFG(gpr, reg) BH_TT(BH_OPC_WRCFG, (gpr) << 16 | (reg))
#define BH_TT_RDCFG(gpr, reg) BH_TT(BH_OPC_RDCFG, (gpr) << 16 | (reg))
// half: 0 for the low 16 bits of the GPR, 1 for the high ones
#define BH_TT_SETDMAREG(gpr, half, value) BH_TT(BH_OPC_SETDMAREG, ((value) & 0xFFFF) << 8 | (2 * (gpr) + (half)))
#define BH_TT_ADDDMAREG(to, b, a) BH_TT(BH_OPC_ADDDMAREG, (to) << 12 | (b) << 6 | (a))
#define BH_TT_MULDMAREG(to, b, a) BH_TT(BH_OPC_MULDMAREG, (to) << 12 | (b) << 6 | (a))
#define BH_TT_SEMINIT(sem, most) BH_TT(BH_OPC_SEMINIT, (most) << 20 | 4 << (sem))
#define BH_TT_SEMPOST(sem) BH_TT(BH_OPC_SEMPOST, 4 << (sem))
#define BH_TT_SEMGET(sem) BH_TT(BH_OPC_SEMGET, 4 << (sem))
#define BH_TT_SEMWAIT(units, sem, condition) BH_TT(BH_OPC_SEMWAIT, (units) << 15 | 4 << (sem) | (condition))
#define BH_TT_REPLAY(start, len, record) BH_TT(BH_OPC_REPLAY, (start) << 14 | (len) << 4 | (record))
#define BH_TT_MOP(kind, count, mask) BH_TT(BH_OPC_MOP, (kind) << 23 | ((count) - 1) << 16 | (mask))

// Address counters of the unpackers and the packer.
// fields: 1 x (or z) and 2 y (or w) of the source, 4 and 8 those of the destination
#define BH_ADC_UNPACK_A 1
#define BH_ADC_UNPACK_B 2
#define BH_ADC_PACK 4
#define BH_TT_ZERO_XY(client, fields) BH_TT(BH_OPC_SETADCXY, (client) << 21 | (fields))
#define BH_TT_ZERO_ZW(client, fields) BH_TT(BH_OPC_SETADCZW, (client) << 21 | (fields))
#define BH_TT_X_END(client, end) BH_TT(BH_OPC_SETADCXX, (client) << 21 | (end) << 10)

// Counters of the FPU. clear: 1 frees SrcA, 2 SrcB; set: 1 SrcA, 2 SrcB, 4 Dst, 8 fidelity phase
#define BH_TT_SETRWC(clear, carry, d, set) BH_TT(BH_OPC_SETRWC, (clear) << 22 | (carry) << 18 | (d) << 14 | (set))
#define BH_RWC_D 4
#define BH_RWC_ALL 0xF

#define BH_TT_MVMUL(clear, mod) BH_TT(BH_OPC_MVMUL, (clear) << 22 | (mod) << 14)
#define BH_TT_UNPACR(src, z, flags) BH_TT(BH_OPC_UNPACR, (src) << 23 | (z) << 15 | (flags))
#define BH_TT_ZERO_SRC(src) BH_TT(BH_OPC_UNPACR_NOP, (src) << 23 | 1)
#define BH_TT_DUMMY_SRC(src) BH_TT(BH_OPC_UNPACR_NOP, (src) << 23 | 1 << 8 | 1)
#define BH_TT_PACR(strided, mod, interfaces, concat, last) \
    BH_TT(BH_OPC_PACR, (strided) << 17 | (mod) << 15 | (interfaces) << 8 | (concat) << 4 | (last))

#define BH_UNPACR_TILE (BH_UNPACR_THREAD_CONTEXT | BH_UNPACR_SET_DVALID | BH_UNPACR_LAST)
#define BH_UNPACR_PART (BH_UNPACR_THREAD_CONTEXT | BH_UNPACR_LAST)
#define BH_Z_NEXT_BOTH 0x11  // Next face in L1 and in the register

// Semaphores of the Tensix unit
#define BH_SEM_MATH_PACK 1
#define BH_SEM_UNPACK_TO_DEST 2
#define BH_SEM_PACK_DONE 4
#define BH_SEM_UNPACK_SYNC 5
#define BH_SEM_MATH_DONE 7
#define BH_ON_ZERO 1
#define BH_ON_MAX 2

// GPRs
#define BH_GPR_ZERO 0
#define BH_GPR_UNPACK_TMP 12
#define BH_GPR_UNPACK_TMP_LO 18
#define BH_GPR_TILE_SIZE_A 36
#define BH_GPR_TILE_SIZE_B 37
#define BH_GPR_KT_DIM 38
#define BH_GPR_UNPACK_STRIDE 52
#define BH_GPR_DEST_LO 4
#define BH_GPR_DEST_HI 8
#define BH_GPR_OUTPUT_ADDR 12
#define BH_GPR_PACK_TMP0 28
#define BH_GPR_PACK_TMP1 29
#define BH_GPR_PACK_TMP_LO 30
#define BH_GPR_OUTPUT_STEP 50

// Configuration words that the threads share
#define BH_CFG_ALU_OVERRIDE 0
#define BH_CFG_ALU 1  // Bits 0..2 stochastic rounding, 15..16 unsigned, 25..28 Dst format, 29..30 FP32, 31 INT8
#define BH_CFG_ZERO_FLAG_RELU 2
#define BH_CFG_PACK_STRIDE_XY 12
#define BH_CFG_PACK_STRIDE_ZW 13
#define BH_CFG_PACK_STRIDE_ZW_L1 15
#define BH_CFG_PACK_DEST_READ 18
#define BH_CFG_PACK_FACE_SETS 19
#define BH_CFG_PACK_ROW_SETS0 20
#define BH_CFG_PACK_ROW_SETS1 21
#define BH_CFG_PACK_EDGE0 24
#define BH_CFG_PACK_EDGE1 25
#define BH_CFG_PACK_COUNTERS 28
#define BH_CFG_PACK_GLOBAL 40
#define BH_CFG_UNP_ADD_DEST 50
#define BH_CFG_UNP_A_STRIDE_Z 57
#define BH_CFG_UNP_B_STRIDE_Z 59
#define BH_CFG_UNP_A_DESC 64
#define BH_CFG_PACK_SECTION 68
#define BH_CFG_PACK_L1_ADDR 69
#define BH_CFG_PACK_FORMAT 70
#define BH_CFG_A_FLAGS 71  // Bit 19 L1 accumulation, 20 and 24..31 exponent threshold, 22 and 23 FP8
#define BH_CFG_UNP_A_OUT 72
#define BH_CFG_UNP_A_TARGET 73
#define BH_CFG_UNP_A_BASE 76
#define BH_CFG_UNP_A_DEST 84
#define BH_CFG_UNP_A_X_DIM 86
#define BH_CFG_UNP_B_DESC 112
#define BH_CFG_B_FLAGS 119
#define BH_CFG_UNP_B_OUT 120
#define BH_CFG_UNP_B_BASE 124
#define BH_CFG_PACK_DEST_OFFSET 180
#define BH_CFG_ICACHE_INVALIDATE 185
#define BH_CFG_DEST_ACCESS 220

// Configuration of one thread, for SETC16
#define BH_THREAD_MATH_DEST_BASE 1
#define BH_THREAD_SRCA_BASE 5
#define BH_THREAD_CLR_DVALID 7
#define BH_THREAD_ADDR_MOD_AB 12
#define BH_THREAD_ADDR_MOD_DST 28
#define BH_THREAD_ADDR_MOD_PACK 37
#define BH_THREAD_UNPACK_CONTEXT 41
#define BH_THREAD_ADDR_MOD_BIAS 47

// ---- State of this processor ----
BH_STATE uint32_t bh_dest_half;       // MATH, PACK: which half of Dst is theirs
BH_STATE uint32_t bh_unpack_context;  // UNPACK: which of two sets of addresses is next
BH_STATE uint32_t bh_sfpu_loaded;     // MATH: whose constants the SFPU has

BH_INLINE void bh_cfg_write(uint32_t reg, uint32_t value) { bh_reg_write(BH_TENSIX_CFG_BASE + 4 * reg, value); }
// Changes the masked bits, in order with the other instructions of this thread.
BH_INLINE void bh_cfg_rmw(uint32_t reg, uint32_t mask, uint32_t value) {
    for (uint32_t i = 0; i < 4; ++i)
        if (mask >> 8 * i & 0xFF)
            bh_tt(BH_TT(BH_OPC_RMWCIB0 + i, (mask >> 8 * i & 0xFF) << 16 | (value >> 8 * i & 0xFF) << 8 | reg));
}
// Around changes of words in which several threads have bits
#define BH_TT_LOCK_CFG BH_TT(BH_OPC_ATGETM, 0)
#define BH_TT_UNLOCK_CFG BH_TT(BH_OPC_ATRELM, 0)

// Waits until the Tensix unit has done everything that this thread has pushed.
BH_INLINE void bh_tensix_sync(void) {
    bh_reg_write(BH_PCBUF_TENSIX_SYNC, 0);
    bh_settle(BH_PCBUF_TENSIX_SYNC);
}
BH_INLINE uint32_t bh_sem_read(uint32_t sem) { return bh_reg_read(BH_PCBUF_SEM(sem)); }
BH_INLINE void bh_sem_post(uint32_t sem) { bh_reg_write(BH_PCBUF_SEM(sem), 0); }
BH_INLINE void bh_sem_get(uint32_t sem) { bh_reg_write(BH_PCBUF_SEM(sem), 1); }

// The loop that bh_mop_run() starts: outer times {start, inner times {op0, op1}, end0, end1}. In the last
// round of the inner loop `last_inner` replaces its last instruction, in the very last one `last_outer`.
typedef struct {
    uint32_t outer, inner, start, end0, end1, op0, op1, last_outer, last_inner;
} bh_mop_t;
BH_INLINE bh_mop_t bh_mop(uint32_t outer, uint32_t inner, uint32_t op) {
    return (bh_mop_t){outer, inner, BH_TT_NOP, BH_TT_NOP, BH_TT_NOP, op, BH_TT_NOP, op, op};
}
BH_INLINE void bh_mop_sync(void) {
    bh_reg_write(BH_PCBUF_MOP_SYNC, 0);
    bh_settle(BH_PCBUF_MOP_SYNC);
}
BH_INLINE void bh_mop_word(uint32_t i, uint32_t value) { bh_reg_write(BH_MOP_CFG_BASE + 4 * i, value); }
BH_NOINLINE void bh_mop_program(const bh_mop_t *m) {
    bh_mop_sync();
    bh_mop_word(0, m->outer);
    bh_mop_word(1, m->inner);
    bh_mop_word(2, m->start);
    bh_mop_word(3, m->end0);
    bh_mop_word(4, m->end1);
    bh_mop_word(5, m->op0);
    bh_mop_word(6, m->op1);
    bh_mop_word(7, m->last_outer);
    bh_mop_word(8, m->last_inner);
}
BH_INLINE void bh_mop_run(void) { bh_tt(BH_TT_MOP(1, 1, 0)); }

// What an instruction with address modifier i does to the counters. SrcA and SrcB: increment, up to 63,
// and BH_AM_SRC_*. Dst: increment, up to 1023, and BH_AM_DST_*, BH_AM_FID*. CR: from the carried value,
// which moves along.
#define BH_AM_SRC_CR 0x40
#define BH_AM_SRC_CLR 0x80
#define BH_AM_DST_CR 0x400
#define BH_AM_DST_CLR 0x800
#define BH_AM_FID(increment) ((increment) << 13)
#define BH_AM_FID_CLR (4 << 13)
BH_INLINE void bh_addr_mod(uint32_t i, uint32_t a, uint32_t b, uint32_t dst) {
    bh_tt(BH_TT_SETC16(BH_THREAD_ADDR_MOD_AB + i, a | b << 8));
    bh_tt(BH_TT_SETC16(BH_THREAD_ADDR_MOD_DST + i, dst));
    bh_tt(BH_TT_SETC16(BH_THREAD_ADDR_MOD_BIAS + i, 0));
}
// Of the packer. Rows of Dst and of L1: increment, up to 15, or BH_AM_PACK_CLR. Face of Dst: 1 next, 2 first
#define BH_AM_PACK_CLR 0x20
BH_INLINE void bh_addr_mod_pack(uint32_t i, uint32_t y_dst_reg, uint32_t y_l1, uint32_t z_dst_reg) {
    bh_tt(BH_TT_SETC16(BH_THREAD_ADDR_MOD_PACK + i, y_dst_reg | y_l1 << 6 | z_dst_reg << 12));
}

BH_INLINE void bh_set_gpr(uint32_t gpr, uint32_t value) {
    bh_tt(BH_TT_SETDMAREG(gpr, 0, value));
    bh_tt(BH_TT_SETDMAREG(gpr, 1, value >> 16));
}
// How many datums a client moves per instruction: `rows` rows of a face
BH_INLINE void bh_adc_rows(uint32_t client, uint32_t rows) { bh_tt(BH_TT_X_END(client, rows * BH_FACE_C - 1)); }

// ---- Formats ----
// The unpackers and the packer take the low four bits of a format.
BH_INLINE uint32_t bh_format_bits(uint32_t format) { return format & 0xF; }
BH_INLINE bool bh_format_is_32bit(uint32_t format) {
    return format == BH_FMT_FP32 || format == BH_FMT_INT32 || format == BH_FMT_UINT32;
}
// 32-bit datums go to Dst without a detour through SrcA, which holds 19 bits, if Dst has 32.
BH_INLINE bool bh_format_to_dest(uint32_t format) { return BH_DST_ACCUM && bh_format_is_32bit(format); }
BH_INLINE uint32_t bh_format_in_src(uint32_t format) {
    if (format != BH_FMT_FP32) return format;
    return BH_DST_ACCUM ? BH_FMT_TF32 : BH_FMT_BF16;
}
BH_INLINE uint32_t bh_format_in_dest(uint32_t format) {
    if (format == BH_FMT_BFP4_B || format == BH_FMT_BFP2_B) return BH_FMT_BFP8_B;
    if (format == BH_FMT_FP32 && !BH_DST_ACCUM) return BH_FMT_BF16;
    return format;
}
// Bytes of a datum in a register. BFP counts as one.
BH_INLINE uint32_t bh_format_stride(uint32_t format) {
    const uint32_t kind = format & 3;
    return kind == 0 ? 4 : kind == 1 ? 2 : 1;
}
BH_INLINE uint32_t bh_tile_rows(uint32_t cb) { return bh_cbs[cb].face_rows * (bh_cbs[cb].num_faces > 2 ? 2 : 1); }
// Addresses for the unpackers and the packer: in units of 16 bytes, less one
BH_INLINE uint32_t bh_tensix_addr(uint32_t address) { return address / 16 - 1; }
BH_INLINE uint32_t bh_unpack_addr(uint32_t cb, uint32_t tile) {
    return bh_tensix_addr(bh_cbs[cb].read + tile * bh_cbs[cb].page_bytes);
}

// ---- Start of a core and of a processor ----
// Once after reset, on BRISC, before the other processors start
BH_NOINLINE void bh_core_boot(void) {
    bh_reg_write(0xFFB12240, 0);     // Dst without clock gating
    bh_reg_write(0xFFB11024, 0x3F);  // The movers of the TDMA with it
    bh_cfg_write(BH_CFG_ICACHE_INVALIDATE, 0x1F);
    bh_tt(BH_TT(BH_OPC_ZEROACC, 3 << 19));       // All of Dst
    bh_tt(BH_TT(BH_OPC_SFPENCC, 3 << 12 | 10));  // SFPU lanes follow their flags, and all are set.
    bh_tt(BH_TT_NOP);
    bh_tt(BH_TT(BH_OPC_SFPLOADI, 0xBF80));       // Its constant register 11 is -1.
    bh_tt(BH_TT(BH_OPC_SFPCONFIG, 11 << 4));
    bh_tt(BH_TT_SEMINIT(BH_SEM_MATH_PACK, 1));
    bh_tt(BH_TT_SEMINIT(BH_SEM_UNPACK_TO_DEST, 1));
    bh_tt(BH_TT_SEMINIT(BH_SEM_MATH_DONE, 1));
    bh_tt(BH_TT_SEMINIT(BH_SEM_PACK_DONE, 1));
    bh_cb_reset_counters();
}

// Keeps the loads and stores of this RISC in order, and its loads out of the L1 data cache. Once per RISC
// after reset
BH_NOINLINE void bh_configure_csr(void) {
    __asm__ volatile(
        ".option push\n"
        ".option arch, +zicsr\n"
        "csrrs zero, 0x7c0, %0\n"  // No branch prediction while instruction gathering goes off
        "fence\n"
        "csrrs zero, 0x7c0, %1\n"
        "csrrc zero, 0x7c0, %0\n"
        "fence\n"
        ".option pop"
        :
        : "r"(1 << 1), "r"(1 << 18 | 1 << 3 | 1 << 0)
        : "memory");
}

// First call of a compute kernel
BH_NOINLINE void bh_compute_init(uint32_t risc) {
    bh_set_risc_id(risc);
    bh_cb_init();
    bh_tensix_sync();
    for (uint32_t i = 0; i < 64; ++i) bh_reg_write(BH_REGFILE_BASE + 4 * i, 0);
    bh_dest_half = 0;
    bh_unpack_context = 0;
    bh_sfpu_loaded = 0;
}

// ---- Unpackers ----
BH_INLINE void bh_unpack_format(uint32_t src, uint32_t in, uint32_t out, uint32_t tile_bytes) {
    bh_tt(BH_TT_STALLWAIT(BH_STALL_CFG, src ? BH_WAIT_UNPACK1 : BH_WAIT_UNPACK0));
    bh_cfg_rmw(src ? BH_CFG_UNP_B_DESC : BH_CFG_UNP_A_DESC, 0xF, bh_format_bits(in));
    bh_cfg_rmw(src ? BH_CFG_UNP_B_OUT : BH_CFG_UNP_A_OUT, 0xF, bh_format_bits(out));
    bh_tt(BH_TT_SETDMAREG(src ? BH_GPR_TILE_SIZE_B : BH_GPR_TILE_SIZE_A, 0, tile_bytes / 16));
}
// Format and shape of the tiles that go to SrcA (0) or SrcB (1) from now on
BH_NOINLINE void bh_unpack_reconfig(uint32_t src, uint32_t cb, bool to_dest) {
    const bh_cb_t *b = &bh_cbs[cb];
    const uint32_t out = to_dest ? b->format : bh_format_in_src(b->format), face = b->face_rows * BH_FACE_C;
    bh_unpack_format(src, b->format, out, b->page_bytes);
    bh_cfg_rmw(src ? BH_CFG_UNP_B_STRIDE_Z : BH_CFG_UNP_A_STRIDE_Z, 0xFFFF,
               BH_FACE_R * BH_FACE_C * bh_format_stride(out));
    if (src) bh_cfg_rmw(BH_CFG_UNP_B_DESC, 0xFFFF0000, face << 16);
    else bh_cfg_rmw(BH_CFG_UNP_A_X_DIM, 0xFFFFFFFF, face | face << 16);
    bh_cfg_rmw((src ? BH_CFG_UNP_B_DESC : BH_CFG_UNP_A_DESC) + 1, 0xFFFF0000, (uint32_t)b->num_faces << 16);
    bh_adc_rows(src ? BH_ADC_UNPACK_B : BH_ADC_UNPACK_A, b->face_rows);
}
BH_INLINE void bh_reconfig_srca(uint32_t cb) {
    if (bh_is_unpack()) bh_unpack_reconfig(0, cb, false);
}
BH_INLINE void bh_reconfig_srcb(uint32_t cb) {
    if (bh_is_unpack()) bh_unpack_reconfig(1, cb, false);
}
// SrcA takes the tiles of this buffer as BFP2_b, although it is configured with another format. Its pages
// have 320 bytes. Any other reconfiguration of SrcA ends it, also that in bh_matmul_init().
BH_INLINE void bh_two_bit_srca(uint32_t cb) {
    if (bh_is_unpack()) bh_unpack_format(0, BH_FMT_BFP2_B, BH_FMT_BFP2_B, bh_cbs[cb].page_bytes);
}

BH_NOINLINE void bh_unpack_startup(uint32_t cb_a, uint32_t cb_b) {
    const bh_cb_t *a = &bh_cbs[cb_a], *b = &bh_cbs[cb_b];
    const uint32_t out_a = bh_format_in_src(a->format), out_b = bh_format_in_src(b->format);
    const uint32_t face_a = a->face_rows * BH_FACE_C, face_b = b->face_rows * BH_FACE_C;
    while (bh_sem_read(BH_SEM_UNPACK_SYNC)) {}
    bh_tt(BH_TT_ZERO_XY(BH_ADC_UNPACK_A | BH_ADC_UNPACK_B, 0xB));
    bh_tt(BH_TT_ZERO_ZW(BH_ADC_UNPACK_A | BH_ADC_UNPACK_B, 0xF));
    bh_cfg_write(BH_CFG_UNP_A_STRIDE_Z, BH_FACE_R * BH_FACE_C * bh_format_stride(out_a));
    bh_cfg_write(BH_CFG_UNP_B_STRIDE_Z, BH_FACE_R * BH_FACE_C * bh_format_stride(out_b));
    bh_tt(BH_TT_LOCK_CFG);
    bh_cfg_rmw(BH_CFG_ALU_OVERRIDE, 0x7FFF, 0);
    bh_cfg_rmw(BH_CFG_ALU, 0x18007, 0);
    bh_cfg_rmw(BH_CFG_ZERO_FLAG_RELU, 1, out_a == BH_FMT_UINT16 || out_b == BH_FMT_UINT16);
    bh_cfg_rmw(BH_CFG_A_FLAGS, 1 << 22, 0);
    bh_cfg_rmw(BH_CFG_B_FLAGS, 1 << 22, 0);
    bh_tt(BH_TT_UNLOCK_CFG);
    bh_cfg_write(BH_CFG_UNP_A_DESC, bh_format_bits(a->format) | 1 << 4);
    bh_cfg_write(BH_CFG_UNP_A_DESC + 1, 1 | (uint32_t)a->num_faces << 16);
    bh_cfg_write(BH_CFG_UNP_B_DESC, bh_format_bits(b->format) | 1 << 4 | face_b << 16);
    bh_cfg_write(BH_CFG_UNP_B_DESC + 1, 1 | (uint32_t)b->num_faces << 16);
    bh_cfg_write(BH_CFG_UNP_A_OUT, bh_format_bits(out_a) | 2 << 4);
    bh_cfg_write(BH_CFG_UNP_A_OUT + 1, 0x000F000F);
    bh_cfg_write(BH_CFG_UNP_B_OUT, bh_format_bits(out_b) | 2 << 4);
    bh_cfg_write(BH_CFG_UNP_B_OUT + 1, 0x000F000F);
    bh_adc_rows(BH_ADC_UNPACK_A, a->face_rows);
    bh_adc_rows(BH_ADC_UNPACK_B, b->face_rows);
    bh_cfg_write(BH_CFG_UNP_A_DEST, 0x00400040);
    bh_cfg_write(BH_CFG_UNP_A_X_DIM, face_a | face_a << 16);
    bh_tt(BH_TT_SETC16(BH_THREAD_SRCA_BASE, 4));
    bh_cfg_write(BH_CFG_UNP_ADD_DEST, 1 << 8);
    bh_unpack_context = 0;
    bh_tt(BH_TT_SETC16(BH_THREAD_UNPACK_CONTEXT, 0));
    bh_tt(BH_TT_SETDMAREG(BH_GPR_TILE_SIZE_A, 0, a->page_bytes / 16));
    bh_tt(BH_TT_SETDMAREG(BH_GPR_TILE_SIZE_B, 0, b->page_bytes / 16));
}

// The unpackers take their addresses from one of two contexts, so this RISC can be a step ahead of them.
BH_INLINE void bh_unpack_context_wait(void) {
    while (bh_sem_read(BH_SEM_UNPACK_SYNC) >= 2) {}
}
BH_INLINE void bh_unpack_context_go(void) {
    bh_sem_post(BH_SEM_UNPACK_SYNC);
    bh_tt(BH_TT_STALLWAIT(BH_STALL_UNPACK, BH_WAIT_TRISC_CFG));
}
BH_INLINE void bh_unpack_context_flip(void) {
    bh_unpack_context ^= 1;
    bh_tt(BH_TT_SETC16(BH_THREAD_UNPACK_CONTEXT, bh_unpack_context ? 0x0101 : 0));
}
BH_INLINE void bh_unpack_context_next(void) {
    bh_tt(BH_TT_SEMGET(BH_SEM_UNPACK_SYNC));
    bh_unpack_context_flip();
}
// Unpacks from `address` to SrcA with the loop that was programmed last.
BH_INLINE void bh_unpack_run_a(uint32_t address) {
    bh_unpack_context_wait();
    bh_cfg_write(BH_CFG_UNP_A_BASE + bh_unpack_context, address);
    bh_unpack_context_go();
    bh_mop_run();
    bh_unpack_context_next();
}

// ---- Dst ----
#define BH_DST_ROWS_PER_TILE 64
BH_INLINE uint32_t bh_dst_row(uint32_t tile) {
    return tile * BH_DST_ROWS_PER_TILE + (bh_dest_half ? BH_DST_HALF_ROWS : 0);
}
BH_INLINE void bh_math_dst(uint32_t tile) { bh_tt(BH_TT_SETC16(BH_THREAD_MATH_DEST_BASE, bh_dst_row(tile))); }

// Dst goes back and forth: MATH acquires and commits it, PACK waits for it and releases it.
BH_INLINE void bh_tile_regs_acquire(void) {
    if (bh_is_math())
        bh_tt(BH_TT_SEMWAIT(BH_STALL_MATH | BH_STALL_SFPU | BH_STALL_SYNC, BH_SEM_MATH_PACK, BH_ON_MAX));
}
BH_INLINE void bh_tile_regs_commit(void) {
    if (!bh_is_math()) return;
    bh_tt(BH_TT_STALLWAIT(BH_STALL_SYNC, BH_WAIT_MATH | BH_WAIT_SFPU));
    bh_tt(BH_TT_SEMPOST(BH_SEM_MATH_PACK));
    if (BH_DST_SYNC_FULL) return;
    bh_dest_half ^= 1;
    bh_tt(BH_TT_STALLWAIT(BH_STALL_CFG, BH_WAIT_MATH | BH_WAIT_SFPU));
    bh_math_dst(0);
}
BH_INLINE void bh_tile_regs_wait(void) {
    if (bh_is_pack()) bh_tt(BH_TT_SEMWAIT(BH_STALL_TDMA, BH_SEM_MATH_PACK, BH_ON_ZERO));
}
BH_INLINE void bh_pack_select_half(void) {
    bh_tt(BH_TT_WRCFG(bh_dest_half ? BH_GPR_DEST_HI : BH_GPR_DEST_LO, BH_CFG_PACK_DEST_OFFSET));
    bh_tt(BH_TT_DMANOP);
    bh_tt(BH_TT_DMANOP);
}
// Clears Dst, too: products add up in it.
BH_INLINE void bh_tile_regs_release(void) {
    if (!bh_is_pack()) return;
    bh_tt(BH_TT_STALLWAIT(BH_STALL_MATH, BH_WAIT_PACK));
    bh_tt(BH_TT(BH_OPC_ZEROACC, (BH_DST_SYNC_FULL ? 3 : 2) << 19 | BH_DST_ACCUM << 18 | 1 << 14 | bh_dest_half));
    bh_tt(BH_TT_SEMGET(BH_SEM_MATH_PACK));
    if (BH_DST_SYNC_FULL) return;
    bh_dest_half ^= 1;
    bh_pack_select_half();
}

// ---- Math ----
BH_NOINLINE void bh_math_startup(uint32_t cb_a, uint32_t cb_b) {
    const uint32_t a = bh_cbs[cb_a].format, b = bh_cbs[cb_b].format;
    const bool int32 = a == BH_FMT_INT32 || b == BH_FMT_INT32;
    bh_tensix_sync();
    while (bh_sem_read(BH_SEM_MATH_PACK)) {}  // PACK still reads what was there before.
    bh_tt(BH_TT_SEMINIT(BH_SEM_MATH_PACK, BH_DST_SYNC_FULL ? 1 : 2));
    bh_dest_half = 0;
    bh_math_dst(0);
    bh_cfg_rmw(BH_CFG_DEST_ACCESS, 1 << 3, 0);
    bh_tt(BH_TT_STALLWAIT(BH_STALL_CFG, BH_WAIT_MATH));
    bh_tt(BH_TT_LOCK_CFG);
    bh_cfg_rmw(BH_CFG_ALU, 0xE0000000, (uint32_t)int32 << 31 | (uint32_t)(BH_DST_ACCUM * 3) << 29);
    bh_tt(BH_TT_UNLOCK_CFG);
    if (int32 || (BH_DST_ACCUM && (a == BH_FMT_UINT16 || b == BH_FMT_UINT16)))
        bh_reg_write(RISCV_DEBUG_REG_DBG_FEATURE_DISABLE, 1 << 11);
    // For the SFPU. Nothing else uses these two.
    bh_addr_mod(BH_SFP_ADDR_MOD_KEEP, 0, 0, 0);
    bh_addr_mod(BH_SFP_ADDR_MOD_NEXT, 0, 0, 2);
}

// Lets the packer take rows of two faces at a time, for tilize and untilize. It stays on.
BH_NOINLINE void bh_math_remap(void) {
    bh_tensix_sync();
    while (bh_sem_read(BH_SEM_MATH_PACK)) {}
    bh_cfg_rmw(BH_CFG_DEST_ACCESS, 3, 3);
}

// If the card takes too much power at its lowest clock, its firmware asks for a third of the products with
// an odd number in L1. Then this waits until the FPU is done and twice the clocks that it has needed.
BH_INLINE void bh_obey_throttle(uint32_t clocks) {
    if (!bh_is_math() || !(*bh_l1(BH_L1_THROTTLE_ADDR) & 1)) return;
    bh_tensix_sync();
    bh_asm_pause(2 * clocks);
}

// ---- Packer ----
BH_NOINLINE void bh_pack_strides(uint32_t format, bool two_faces) {
    const uint32_t row = BH_FACE_C * bh_format_stride(format), face = BH_FACE_R * row;
    bh_set_gpr(BH_GPR_PACK_TMP0, row << 16);
    bh_set_gpr(BH_GPR_PACK_TMP1, 4 * face << 16 | (two_faces ? 2 * face : face));
    bh_tt(BH_TT_STALLWAIT(BH_STALL_CFG, BH_WAIT_THCON));
    bh_tt(BH_TT_WRCFG(BH_GPR_PACK_TMP0, BH_CFG_PACK_STRIDE_XY));
    bh_tt(BH_TT_WRCFG(BH_GPR_PACK_TMP1, BH_CFG_PACK_STRIDE_ZW));
    bh_tt(BH_TT_NOP);
    bh_tt(BH_TT_NOP);
}

BH_INLINE uint32_t bh_pack_format_word(const bh_cb_t *b) {
    return 1 | bh_format_bits(b->format) << 4 | bh_format_bits(bh_format_in_dest(b->format)) << 8;
}
BH_INLINE uint32_t bh_pack_section_word(const bh_cb_t *b) {
    return (b->face_rows < BH_FACE_R ? 1u : b->num_faces) << 16;
}
BH_INLINE uint32_t bh_pack_read_word(const bh_cb_t *b) {
    return BH_DST_ACCUM || bh_format_is_32bit(bh_format_in_dest(b->format));
}

// Format of the tiles that are packed from now on. A buffer whose tiles have another shape needs
// bh_pack_init(), too.
BH_NOINLINE void bh_reconfig_pack(uint32_t cb) {
    if (!bh_is_pack()) return;
    const bh_cb_t *b = &bh_cbs[cb];
    const uint32_t in = bh_format_bits(bh_format_in_dest(b->format));
    bh_tt(BH_TT_SETDMAREG(BH_GPR_PACK_TMP_LO, 0, bh_pack_format_word(b)));
    bh_tt(BH_TT_STALLWAIT(BH_STALL_CFG, BH_WAIT_PACK | BH_WAIT_THCON));
    bh_tt(BH_TT_WRCFG(BH_GPR_PACK_TMP_LO, BH_CFG_PACK_FORMAT));
    bh_cfg_rmw(BH_CFG_PACK_DEST_READ, 0xF, bh_pack_read_word(b));
    bh_cfg_rmw(BH_CFG_PACK_SECTION, 0xFFFF0000, bh_pack_section_word(b));
    bh_tt(BH_TT_LOCK_CFG);
    bh_cfg_rmw(BH_CFG_ALU, 0x1E000000, in << 25);
    bh_tt(BH_TT_UNLOCK_CFG);
    bh_pack_strides(in, false);
    bh_adc_rows(BH_ADC_PACK, 1);
}

// With it on, tiles are added to what stands in L1.
BH_INLINE void bh_pack_l1_acc(bool enable) {
    if (!bh_is_pack()) return;
    bh_tt(BH_TT_STALLWAIT(BH_STALL_CFG, BH_WAIT_PACK));
    bh_cfg_rmw(BH_CFG_A_FLAGS, 1 << 19, (uint32_t)enable << 19);
    bh_cfg_rmw(BH_CFG_PACK_GLOBAL, 1, enable);
}

// The loop that packs a tile with the shape of this buffer
BH_NOINLINE void bh_pack_init(uint32_t cb) {
    if (!bh_is_pack()) return;
    const uint32_t rows = bh_cbs[cb].face_rows, interfaces = rows == 1 ? 1 : rows == 2 ? 3 : 0;
    bh_addr_mod_pack(0, 4, 4, 0);
    bh_addr_mod_pack(1, BH_AM_PACK_CLR, BH_AM_PACK_CLR, 2);
    bh_addr_mod_pack(2, BH_AM_PACK_CLR, 4, 1);
    bh_mop_t m = bh_mop(bh_cbs[cb].num_faces, rows < 4 ? 1 : rows / 4, BH_TT_PACR(0, 0, interfaces, 0, 0));
    m.last_inner = BH_TT_PACR(0, 2, interfaces, 0, 0);
    m.last_outer = BH_TT_PACR(0, 1, interfaces, 0, 1);
    bh_mop_program(&m);
    bh_pack_strides(bh_format_bits(bh_format_in_dest(bh_cbs[cb].format)), false);
    bh_adc_rows(BH_ADC_PACK, 1);
}

BH_NOINLINE void bh_pack_startup(uint32_t cb) {
    const bh_cb_t *b = &bh_cbs[cb];
    bh_tt(BH_TT_STALLWAIT(BH_STALL_PACK, BH_WAIT_PACK));
    bh_tensix_sync();
    bh_tt(BH_TT_LOCK_CFG);
    bh_cfg_rmw(BH_CFG_A_FLAGS, 1 << 23, 0);
    bh_cfg_rmw(BH_CFG_ALU, 0x1E000000, bh_format_bits(bh_format_in_dest(b->format)) << 25);
    bh_cfg_rmw(BH_CFG_ALU_OVERRIDE, 0x7C00, 0);
    bh_cfg_rmw(BH_CFG_ZERO_FLAG_RELU, 0x3FFFFC, 0);
    bh_tt(BH_TT_UNLOCK_CFG);
    bh_cfg_rmw(BH_CFG_A_FLAGS, 0xFF100000, 0);
    bh_cfg_write(BH_CFG_PACK_SECTION, bh_pack_section_word(b));
    bh_cfg_write(BH_CFG_PACK_FORMAT, bh_pack_format_word(b));
    bh_pack_l1_acc(false);
    bh_cfg_write(BH_CFG_PACK_DEST_READ, bh_pack_read_word(b));
    bh_cfg_write(BH_CFG_PACK_COUNTERS, 1 << 8);
    bh_cfg_write(BH_CFG_PACK_EDGE0, 0xFFFF);
    bh_cfg_write(BH_CFG_PACK_ROW_SETS0, 0);
    bh_cfg_write(BH_CFG_PACK_FACE_SETS, 0);
    bh_pack_init(cb);
    bh_tensix_sync();
    bh_dest_half = 0;
    bh_tt(BH_TT_STALLWAIT(BH_STALL_TDMA | BH_STALL_THCON, BH_WAIT_PACK));
    bh_tt(BH_TT_SETDMAREG(BH_GPR_DEST_LO, 0, 0));
    bh_tt(BH_TT_SETDMAREG(BH_GPR_DEST_HI, 0, BH_DST_HALF_ROWS));
    bh_tt(BH_TT_STALLWAIT(BH_STALL_CFG, BH_WAIT_THCON));
    bh_pack_select_half();
    bh_tt(BH_TT_ZERO_XY(BH_ADC_PACK, 0xB));
    bh_tt(BH_TT_ZERO_ZW(BH_ADC_PACK, 0xF));
}

BH_INLINE void bh_pack_from(uint32_t tile) { bh_tt(BH_TT(BH_OPC_SETADC, BH_ADC_PACK << 21 | 3 << 18 | tile)); }
BH_INLINE void bh_pack_to(uint32_t address) {
    const uint32_t to = bh_tensix_addr(address);
    bh_tt(BH_TT_SETDMAREG(BH_GPR_OUTPUT_ADDR, 0, to));
    bh_tt(BH_TT_SETDMAREG(BH_GPR_OUTPUT_ADDR, 1, to >> 16 | 0x8000));  // Bit 31 marks a new address.
    bh_tt(BH_TT_STALLWAIT(BH_STALL_CFG, BH_WAIT_THCON));
    bh_tt(BH_TT_WRCFG(BH_GPR_OUTPUT_ADDR, BH_CFG_PACK_L1_ADDR));
    bh_tt(BH_TT_SETDMAREG(BH_GPR_OUTPUT_ADDR, 1, to >> 16));
    bh_tt(BH_TT_DMANOP);
}
BH_INLINE void bh_pack_run(uint32_t dst, uint32_t address) {
    bh_pack_from(dst);
    bh_pack_to(address);
    bh_mop_run();
    bh_tt(BH_TT_ZERO_ZW(BH_ADC_PACK, 5));
}
// Packs tile `dst` of Dst to page `page` behind the write pointer.
BH_INLINE void bh_pack_tile_at(uint32_t dst, uint32_t cb, uint32_t page) {
    if (bh_is_pack()) bh_pack_run(dst, bh_cbs[cb].write + page * bh_cbs[cb].page_bytes);
}
// Packs it behind all that this call has packed since the last push.
BH_INLINE void bh_pack_tile(uint32_t dst, uint32_t cb) {
    if (!bh_is_pack()) return;
    bh_pack_run(dst, bh_cbs[cb].write + bh_cbs[cb].packed);
    bh_cbs[cb].packed += bh_cbs[cb].page_bytes;
}

// ---- Startup ----
// For matmul SrcA takes the weights, its second operand, and SrcB the inputs.
BH_NOINLINE void bh_compute_hw_startup(uint32_t cb_srca, uint32_t cb_srcb, uint32_t cb_out) {
    if (bh_is_unpack()) bh_unpack_startup(cb_srca, cb_srcb);
    if (bh_is_math()) bh_math_startup(cb_srca, cb_srcb);
    if (bh_is_pack()) bh_pack_startup(cb_out);
}

// ---- Matmul ----
// An FPU instruction multiplies 8 rows of SrcB (in0) with a face of SrcA (in1). The operand that belongs
// to the longer side of the output stays in its register while tiles of the other one pass by.
#define BH_REPLAY_FPU 16  // The upper half of the 32 places for instructions that REPLAY repeats

// A tile whose faces have fewer than 16 rows goes to SrcB face by face, each to its usual place.
BH_INLINE void bh_unpack_srcb(uint32_t cb) {
    if (bh_cbs[cb].face_rows == BH_FACE_R) {
        bh_tt(BH_TT_UNPACR(1, 0, BH_UNPACR_TILE));
        return;
    }
    bh_tt(BH_TT_ZERO_SRC(1));
    bh_tt(BH_TT_UNPACR(1, BH_Z_NEXT_BOTH, BH_UNPACR_PART));
    bh_tt(BH_TT_UNPACR(1, BH_Z_NEXT_BOTH, BH_UNPACR_TILE));
    bh_tt(BH_TT_ZERO_ZW(BH_ADC_UNPACK_B, 5));
}

BH_NOINLINE void bh_matmul_unpack_init(uint32_t in0, uint32_t in1, uint32_t transpose, uint32_t ct, uint32_t rt,
                                       uint32_t kt) {
    const bool keep_b = ct >= rt, part = bh_cbs[in0].face_rows < BH_FACE_R;
    const uint32_t half = !keep_b && part ? 9 : 6;
    bh_cfg_rmw(BH_CFG_UNP_A_OUT, 1 << 8, transpose << 8);
    bh_tt(BH_TT_ZERO_ZW(BH_ADC_UNPACK_A | BH_ADC_UNPACK_B, 0xF));
    bh_adc_rows(BH_ADC_UNPACK_A, bh_cbs[in1].num_faces * bh_cbs[in1].face_rows);
    bh_adc_rows(BH_ADC_UNPACK_B, bh_cbs[in0].face_rows * (part ? 1u : bh_cbs[in0].num_faces));
    bh_tt(BH_TT_SETDMAREG(BH_GPR_KT_DIM, 0, kt));
    // A step for each context: a tile, and its address moves on to the next one.
    bh_tt(BH_TT_REPLAY(0, 2 * half, 1));
    for (uint32_t context = 0; context < 2; ++context) {
        const uint32_t base = (keep_b ? BH_CFG_UNP_A_BASE : BH_CFG_UNP_B_BASE) + context;
        const uint32_t step = keep_b ? BH_GPR_TILE_SIZE_A : BH_GPR_UNPACK_TMP_LO;
        if (keep_b) bh_tt(BH_TT_UNPACR(0, 0, BH_UNPACR_TILE));
        else bh_unpack_srcb(in0);
        bh_tt(BH_TT_RDCFG(BH_GPR_UNPACK_TMP, base));
        bh_tt(BH_TT_ADDDMAREG(BH_GPR_UNPACK_TMP, BH_GPR_UNPACK_TMP, step));
        bh_tt(BH_TT_STALLWAIT(BH_STALL_CFG, BH_WAIT_THCON));
        bh_tt(BH_TT_WRCFG(BH_GPR_UNPACK_TMP, base));
        bh_tt(BH_TT_NOP);
    }
    // The other kind of loop: a mask picks one of two instructions for each step, here the context's.
    bh_mop_sync();
    for (uint32_t i = 1; i < 9; ++i) bh_mop_word(i, 0);
    bh_mop_word(3, BH_TT_REPLAY(0, half, 0));
    bh_mop_word(7, BH_TT_REPLAY(half, half, 0));
}

BH_NOINLINE void bh_matmul_math_init(uint32_t in0, uint32_t transpose, uint32_t ct, uint32_t rt) {
    const bool small = bh_cbs[in0].num_faces <= 2, part = bh_cbs[in0].face_rows < BH_FACE_R;
    const uint32_t frees = ct >= rt ? 1 : 2, next_face = transpose ? 32 : 16;
    const uint32_t cr = BH_AM_SRC_CR, dst_cr = BH_AM_DST_CR;
    bh_addr_mod(0, 0, 8, 8);
    bh_addr_mod(1, next_face, cr, 8);
    if (part) {
        bh_addr_mod(2, next_face, 0, 16);
        bh_addr_mod(4, transpose ? 16 | cr : 16, 16, BH_AM_DST_CLR);
    } else if (small) {
        bh_addr_mod(2, next_face, cr, 8);
        bh_addr_mod(4, transpose ? 16 | cr : 16, 16 | cr, dst_cr);
    } else {
        bh_addr_mod(2, cr, 32 | cr, 8);
        bh_addr_mod(4, transpose ? 16 | cr : 32 | cr, 48 | cr, dst_cr);  // SrcB wraps from 32 to 16.
    }
    bh_addr_mod(5, BH_AM_SRC_CLR | cr, BH_AM_SRC_CLR | cr,
                BH_AM_DST_CLR | dst_cr | BH_AM_FID(BH_MATH_FIDELITY == 0 ? 0 : BH_BFP_PHASE2 ? 2 : 1));

    // The modifiers of the products of a phase, four bits each, the first one lowest
    const uint32_t length = part ? 4 : small ? 8 : 16;
    const uint32_t first = part ? 0x5242 : small ? 0x50104020 : 0x40102010, second = 0x50102010;
    bh_tt(BH_TT_REPLAY(BH_REPLAY_FPU, length, 1));
    for (uint32_t i = 0; i < length; ++i) {
        const bool last = i + 1 == length;
        bh_tt(BH_TT_MVMUL(BH_MATH_FIDELITY == 0 && last ? frees : 0, (i < 8 ? first : second) >> 4 * (i % 8) & 0xF));
    }
    bh_mop_t m = bh_mop(1, BH_MATH_FIDELITY ? BH_MATH_FIDELITY : 1, BH_TT_REPLAY(BH_REPLAY_FPU, length, 0));
    if (BH_MATH_FIDELITY) m.end0 = BH_TT_SETRWC(frees, 0, 0, BH_RWC_ALL);
    bh_mop_program(&m);
    bh_tt(BH_TT_SETRWC(0, 0, 0, BH_RWC_ALL));
}

// For products of rt x kt tiles of in0 with kt x ct tiles of in1, which have 32 rows. transpose: 1 if the
// tiles of in1 are stored transposed. Sets the formats of SrcA and SrcB, too.
BH_INLINE void bh_matmul_init(uint32_t in0, uint32_t in1, uint32_t transpose, uint32_t ct, uint32_t rt, uint32_t kt) {
    bh_reconfig_srca(in1);
    bh_reconfig_srcb(in0);
    if (bh_is_unpack()) bh_matmul_unpack_init(in0, in1, transpose, ct, rt, kt);
    if (bh_is_math()) bh_matmul_math_init(in0, transpose, ct, rt);
}

// One step of the inner dimension: the column of in0 from tile0 on, every kt-th tile, times the row of in1
// from tile1 on, one after the other. Adds to the rt x ct tiles of Dst from `dst` on.
BH_NOINLINE void bh_matmul_block(uint32_t in0, uint32_t in1, uint32_t tile0, uint32_t tile1, uint32_t dst, uint32_t ct,
                                 uint32_t rt, uint32_t kt) {
    const bool keep_b = ct >= rt;
    const uint32_t turns = keep_b ? rt : ct, steps = keep_b ? ct : rt;
    if (bh_is_unpack()) {
        if (!keep_b) bh_tt(BH_TT_MULDMAREG(BH_GPR_UNPACK_TMP_LO, BH_GPR_TILE_SIZE_B, BH_GPR_KT_DIM));
        for (uint32_t t = 0; t < turns; ++t) {
            bh_unpack_context_wait();
            bh_cfg_write(BH_CFG_UNP_A_BASE + bh_unpack_context, bh_unpack_addr(in1, tile1 + (keep_b ? 0 : t)));
            bh_cfg_write(BH_CFG_UNP_B_BASE + bh_unpack_context, bh_unpack_addr(in0, tile0 + (keep_b ? t * kt : 0)));
            bh_unpack_context_go();
            if (keep_b) bh_unpack_srcb(in0);
            else bh_tt(BH_TT_UNPACR(0, 0, BH_UNPACR_TILE));
            bh_tt(BH_TT_MOP(0, steps, bh_unpack_context ? 0xFFFF : 0));
            bh_unpack_context_next();
        }
    }
    if (bh_is_math()) {
        for (uint32_t t = 0; t < turns; ++t) {
            for (uint32_t s = 0; s < steps; ++s) {
                bh_math_dst(dst + (keep_b ? t * ct + s : s * ct + t));
                bh_mop_run();
            }
            bh_tt(BH_TT_SETRWC(keep_b ? 2 : 1, 0, 0, BH_RWC_ALL));
        }
        bh_obey_throttle((BH_MATH_FIDELITY ? BH_MATH_FIDELITY : 1) * bh_tile_rows(in0) / 2 * ct * rt);
    }
}

// ---- Copy ----
BH_NOINLINE void bh_copy_math_init(uint32_t format, uint32_t faces, uint32_t rows) {
    bh_addr_mod(3, 0, 0, 0);
    bh_addr_mod(0, 1, 0, 1);
    bh_addr_mod(2, 8, 0, 8);
    bh_mop_t m = bh_mop(faces, rows / 8,
                        BH_DST_ACCUM && format != BH_FMT_UINT16 ? BH_TT(BH_OPC_ELWADD, 2 << 14)
                                                                : BH_TT(BH_OPC_MOVA2D, 2 << 14 | 2 << 12));
    m.end0 = BH_TT_SETRWC(3, 0, 0, 3);
    bh_mop_program(&m);
    bh_tt(BH_TT_SETC16(BH_THREAD_CLR_DVALID, 0));
    bh_tt(BH_TT_SETRWC(0, 0, 0, BH_RWC_ALL));
}

// For tiles from this buffer to Dst. Sets the format of SrcA, too. With BH_DST_ACCUM 32-bit tiles keep all
// bits on their way; bh_matmul_init() or bh_reconfig_srca() turns that off again. 32-bit integers need
// BH_DST_ACCUM.
BH_NOINLINE void bh_copy_init(uint32_t cb) {
    const uint32_t format = bh_cbs[cb].format, faces = bh_cbs[cb].num_faces;
    if (bh_is_unpack()) {
        const bool to_dest = bh_format_to_dest(format);
        bh_unpack_reconfig(0, cb, to_dest);
        bh_cfg_rmw(BH_CFG_UNP_A_OUT, 1 << 8, 0);
        bh_mop_t m = bh_mop(faces, 1, to_dest ? BH_TT_UNPACR(0, BH_Z_NEXT_BOTH, BH_UNPACR_PART) : BH_TT_DUMMY_SRC(1));
        if (!to_dest) m.start = BH_TT_UNPACR(0, 1, BH_UNPACR_TILE);
        bh_mop_program(&m);
    }
    if (bh_is_math()) bh_copy_math_init(format, faces, BH_FACE_R);
}

// The parts of UNPACK and MATH for a tile that does not pass through SrcA. MATH names the place in Dst.
BH_NOINLINE void bh_copy_to_dest_unpack(uint32_t address, uint32_t format) {
    const uint32_t context = bh_unpack_context, target = 0x10u << context, shift = 16 * context;
    bh_unpack_context_wait();
    bh_cfg_write(BH_CFG_UNP_A_BASE + context, address);
    bh_sem_post(BH_SEM_UNPACK_SYNC);
    const uint32_t to = 16 * (4 + bh_reg_read(BH_TENSIX_MAILBOX(2)));
    bh_tt(BH_TT_SETC16(BH_THREAD_SRCA_BASE, 0));
    bh_tt(BH_TT_RDCFG(BH_GPR_UNPACK_STRIDE, BH_CFG_UNP_A_STRIDE_Z));
    bh_tt(BH_TT_SETDMAREG(BH_GPR_UNPACK_TMP_LO, 0, BH_FACE_R * BH_FACE_C * bh_format_stride(format)));
    bh_tt(BH_TT_WRCFG(BH_GPR_UNPACK_TMP_LO, BH_CFG_UNP_A_STRIDE_Z));
    bh_cfg_rmw(BH_CFG_UNP_A_TARGET, target, target);
    bh_cfg_rmw(BH_CFG_UNP_A_DEST, 0xFFFFu << shift, to << shift);
    bh_tt(BH_TT_SEMWAIT(BH_STALL_UNPACK, BH_SEM_UNPACK_TO_DEST, BH_ON_MAX));
    bh_tt(BH_TT_STALLWAIT(BH_STALL_UNPACK, BH_WAIT_TRISC_CFG));
    bh_mop_run();
    bh_tt(BH_TT_SEMGET(BH_SEM_UNPACK_SYNC));
    bh_tt(BH_TT_STALLWAIT(BH_STALL_SYNC, BH_WAIT_UNPACK0));
    bh_tt(BH_TT_SEMPOST(BH_SEM_UNPACK_TO_DEST));
    bh_tt(BH_TT_WRCFG(BH_GPR_UNPACK_STRIDE, BH_CFG_UNP_A_STRIDE_Z));
    bh_cfg_rmw(BH_CFG_UNP_A_TARGET, target, 0);
    bh_cfg_rmw(BH_CFG_UNP_A_DEST, 0xFFFFu << shift, 0x40u << shift);
    bh_tt(BH_TT_SETC16(BH_THREAD_SRCA_BASE, 4));
    bh_unpack_context_flip();
}
BH_NOINLINE void bh_copy_to_dest_math(uint32_t dst, uint32_t faces) {
    bh_tt(BH_TT_SEMWAIT(BH_STALL_SYNC, BH_SEM_MATH_DONE, BH_ON_MAX));
    bh_tt(BH_TT_STALLWAIT(BH_STALL_SYNC, BH_WAIT_MATH | BH_WAIT_SFPU));
    bh_tt(BH_TT_SEMPOST(BH_SEM_MATH_DONE));
    while (!bh_sem_read(BH_SEM_MATH_DONE)) {}
    bh_sem_get(BH_SEM_MATH_DONE);
    bh_reg_write(BH_TENSIX_MAILBOX(1), bh_dst_row(dst));
    bh_tt(BH_TT_SEMWAIT(BH_STALL_SYNC, BH_SEM_UNPACK_TO_DEST, BH_ON_ZERO));
    bh_tt(BH_TT_STALLWAIT(BH_STALL_SYNC, BH_WAIT_MATH | BH_WAIT_SFPU));
    bh_tt(BH_TT_SEMGET(BH_SEM_UNPACK_TO_DEST));
    // Rows that were cleared read as zero until this, whatever the unpacker has written.
    for (uint32_t f = 0; f < faces; ++f)
        bh_tt(BH_TT(BH_OPC_ZEROACC, 1 << 19 | 1 << 18 | 1 << 17 | 3 << 14 | (dst & 3) << 2 | f));
}

BH_INLINE void bh_copy_tile(uint32_t cb, uint32_t tile, uint32_t dst) {
    const bool to_dest = bh_format_to_dest(bh_cbs[cb].format);
    if (bh_is_unpack()) {
        bh_tt(BH_TT_ZERO_ZW(BH_ADC_UNPACK_A | BH_ADC_UNPACK_B, 0xF));
        if (to_dest) bh_copy_to_dest_unpack(bh_unpack_addr(cb, tile), bh_cbs[cb].format);
        else bh_unpack_run_a(bh_unpack_addr(cb, tile));
    }
    if (bh_is_math()) {
        if (to_dest) {
            bh_copy_to_dest_math(dst, bh_cbs[cb].num_faces);
            return;
        }
        bh_math_dst(dst);
        bh_mop_run();
        bh_tt(BH_TT_SETRWC(0, 0, 0, BH_RWC_D));
    }
}

// ---- Tilize: rows of `ct` tiles in L1 to tiles ----
// For BF16, UINT16 and FP32, and tiles of 32x32. FP32 passes through SrcA, so it keeps 10 bits of mantissa
// with BH_DST_ACCUM and 7 without.
BH_NOINLINE void bh_tilize_init(uint32_t in, uint32_t ct, uint32_t out) {
    const uint32_t format = bh_cbs[in].format, datums = BH_TILE_R * BH_TILE_C;
    if (bh_is_unpack()) {
        const uint32_t row = ct * BH_TILE_C * bh_format_stride(format) / 16;
        bh_unpack_reconfig(0, in, false);
        bh_set_gpr(BH_GPR_UNPACK_TMP, bh_format_bits(bh_format_in_src(format)) | 2 << 4 | 1 << 9 | row << 16);
        bh_tt(BH_TT_STALLWAIT(BH_STALL_CFG, BH_WAIT_THCON));
        bh_tt(BH_TT_WRCFG(BH_GPR_UNPACK_TMP, BH_CFG_UNP_A_OUT));
        // A tile goes to SrcA as one face of 64 rows.
        bh_cfg_rmw(BH_CFG_UNP_A_X_DIM, 0xFFFFFFFF, datums | datums << 16);
        bh_cfg_rmw(BH_CFG_UNP_A_DESC, 0xFFFF0000, datums << 16);
        bh_cfg_rmw(BH_CFG_UNP_A_DESC + 1, 0xFFFF0000, 1 << 16);
        bh_adc_rows(BH_ADC_UNPACK_A, 64);
        bh_mop_t m = bh_mop(1, 1, BH_TT_DUMMY_SRC(1));
        m.start = BH_TT_UNPACR(0, 1, BH_UNPACR_TILE);
        bh_mop_program(&m);
    }
    if (bh_is_math()) {
        bh_math_remap();
        bh_copy_math_init(format, 1, 64);
    }
    if (bh_is_pack()) {
        // In Dst the tile stands row by row, so a face is every other half row.
        const uint32_t in_dest = bh_format_bits(bh_format_in_dest(bh_cbs[out].format));
        bh_reconfig_pack(out);
        bh_addr_mod_pack(0, 4, 2, 0);
        bh_addr_mod_pack(1, BH_AM_PACK_CLR, BH_AM_PACK_CLR, 0);
        bh_addr_mod_pack(2, BH_AM_PACK_CLR, BH_AM_PACK_CLR, 1);
        bh_tt(BH_TT_REPLAY(0, 15, 1));
        for (uint32_t i = 0; i < 15; ++i) bh_tt(BH_TT_PACR(0, i == 7, i < 8 ? 5 : 10, 1, 0));
        bh_mop_t m = bh_mop(2, 1, BH_TT_REPLAY(0, 15, 0));
        m.op1 = m.last_inner = BH_TT_PACR(0, 2, 10, 0, 0);
        m.last_outer = BH_TT_PACR(0, 2, 10, 0, 1);
        m.end0 = BH_TT(BH_OPC_SETADCZW, BH_ADC_PACK << 21 | 2 << 12 | 4);
        bh_mop_program(&m);
        bh_pack_strides(in_dest, true);
        bh_set_gpr(BH_GPR_PACK_TMP1, BH_FACE_R * BH_FACE_C * bh_format_stride(in_dest));
        bh_tt(BH_TT_STALLWAIT(BH_STALL_CFG, BH_WAIT_THCON));
        bh_tt(BH_TT_WRCFG(BH_GPR_PACK_TMP1, BH_CFG_PACK_STRIDE_ZW_L1));
        bh_tt(BH_TT_NOP);
        bh_tt(BH_TT_NOP);
        bh_adc_rows(BH_ADC_PACK, 1);
    }
}
// A row of ct tiles. Takes Dst and gives it back; the caller waits, pops, reserves and pushes.
BH_NOINLINE void bh_tilize_block(uint32_t in, uint32_t ct, uint32_t out) {
    const uint32_t step = BH_TILE_C * bh_format_stride(bh_cbs[in].format);
    for (uint32_t t = 0; t < ct; ++t) {
        if (bh_is_unpack()) {
            bh_tt(BH_TT_ZERO_ZW(BH_ADC_UNPACK_A, 0xF));
            bh_unpack_run_a(bh_tensix_addr(bh_cbs[in].read + t * step));
        }
        bh_tile_regs_acquire();
        if (bh_is_math()) {
            bh_math_dst(0);
            bh_mop_run();
            bh_tt(BH_TT_SETRWC(0, 0, 0, BH_RWC_D));
        }
        bh_tile_regs_commit();
        bh_tile_regs_wait();
        bh_pack_tile_at(0, out, t);
        bh_tile_regs_release();
    }
}
BH_NOINLINE void bh_tilize_uninit(uint32_t in, uint32_t out) {
    if (bh_is_unpack()) {
        bh_tt(BH_TT_STALLWAIT(BH_STALL_THCON, BH_WAIT_UNPACK));
        bh_set_gpr(BH_GPR_UNPACK_TMP, bh_format_bits(bh_format_in_src(bh_cbs[in].format)) | 2 << 4);
        bh_tt(BH_TT_STALLWAIT(BH_STALL_CFG, BH_WAIT_THCON));
        bh_tt(BH_TT_WRCFG(BH_GPR_UNPACK_TMP, BH_CFG_UNP_A_OUT));
        bh_unpack_reconfig(0, in, false);
    }
    bh_pack_init(out);
}

// ---- Untilize: tiles to rows of `ct` tiles in L1 ----
// ct: at most 8, or 4 with BH_DST_ACCUM, for a row of tiles has to fit into Dst. `out` has a format with 16
// or 32 bits.
BH_NOINLINE void bh_untilize_init(uint32_t in, uint32_t ct, uint32_t out) {
    bh_copy_init(in);
    if (bh_is_math()) bh_math_remap();
    if (!bh_is_pack()) return;
    const uint32_t rows = bh_cbs[out].face_rows, wide = bh_cbs[out].num_faces == 1 ? 1 : 2;
    const uint32_t interfaces = wide == 1 ? 1 : 3;
    bh_reconfig_pack(out);
    bh_addr_mod_pack(0, 0, 0, 0);
    bh_tt(BH_TT_REPLAY(BH_REPLAY_FPU, 4, 1));
    bh_tt(BH_TT_ADDDMAREG(BH_GPR_OUTPUT_ADDR, BH_GPR_OUTPUT_ADDR, BH_GPR_OUTPUT_STEP));
    bh_tt(BH_TT_STALLWAIT(BH_STALL_CFG, BH_WAIT_THCON));
    bh_tt(BH_TT_WRCFG(BH_GPR_OUTPUT_ADDR, BH_CFG_PACK_L1_ADDR));
    bh_tt(BH_TT_NOP);
    // For each row of a face: this row of all tiles, then on to the next row of the output
    bh_mop_t m = bh_mop(rows, ct, BH_TT(BH_OPC_INCADCZW, BH_ADC_PACK << 21 | 1 << 9));
    m.start = BH_TT(BH_OPC_ADDRCRZW, BH_ADC_PACK << 21 | 2);
    m.op1 = BH_TT_PACR(1, 0, interfaces, 0, 0);
    m.last_inner = m.last_outer = BH_TT_PACR(1, 0, interfaces, 0, 1);
    m.end0 = BH_TT(BH_OPC_INCADCXY, BH_ADC_PACK << 21 | 1 << 9);
    m.end1 = BH_TT_REPLAY(BH_REPLAY_FPU, 4, 0);
    bh_mop_program(&m);
    bh_cfg_rmw(BH_CFG_PACK_STRIDE_ZW, 0xFFFF,
               2 * rows * BH_FACE_C * bh_format_stride(bh_format_in_dest(bh_cbs[out].format)));
    bh_tt(BH_TT_SETDMAREG(BH_GPR_OUTPUT_STEP, 0,
                          ct * wide * BH_FACE_C * bh_format_stride(bh_cbs[out].format) / 16));
    bh_adc_rows(BH_ADC_PACK, 1);
}
// Packs the tiles from 0 on in Dst as rows to the write pointer.
BH_NOINLINE void bh_untilize_dest(uint32_t out) {
    if (!bh_is_pack()) return;
    bh_pack_to(bh_cbs[out].write);
    bh_tt(BH_TT_ZERO_ZW(BH_ADC_PACK, 1));
    bh_pack_from(15);  // The loop steps on ahead of each tile, and 15 wraps to 0.
    bh_tt(BH_TT_ZERO_XY(BH_ADC_PACK, 3));
    for (uint32_t pair = 0; pair < (bh_cbs[out].num_faces > 2 ? 2u : 1u); ++pair) {
        bh_mop_run();
        bh_tt(BH_TT(BH_OPC_INCADCZW, BH_ADC_PACK << 21 | 1 << 6));
        bh_tt(BH_TT_ZERO_XY(BH_ADC_PACK, 2));
    }
    bh_tt(BH_TT_ZERO_ZW(BH_ADC_PACK, 5));
    bh_pack_from(0);
}
// A row of ct tiles. Takes Dst and gives it back; the caller waits, pops, reserves and pushes.
BH_NOINLINE void bh_untilize_block(uint32_t in, uint32_t ct, uint32_t out) {
    bh_tile_regs_acquire();
    for (uint32_t t = 0; t < ct; ++t) bh_copy_tile(in, t, t);
    bh_tile_regs_commit();
    bh_tile_regs_wait();
    bh_untilize_dest(out);
    bh_tile_regs_release();
}
BH_INLINE void bh_untilize_uninit(uint32_t out) {
    bh_reconfig_pack(out);
    bh_pack_init(out);
}

// ---- Reduce ----
// The sum or the maximum of each row, of each column or of a whole tile, in the first column, the first row
// or the first datum. The rest of the packed tile is 0. The first row of each face of `scaler`, a tile, has
// the factor. Tiles have faces of 16 rows.
#define BH_REDUCE_ROW 0
#define BH_REDUCE_COL 1
#define BH_REDUCE_SCALAR 2

BH_NOINLINE void bh_reduce_init(uint32_t cb, uint32_t scaler, uint32_t dim) {
    if (bh_is_unpack()) {
        bh_unpack_reconfig(0, cb, false);
        bh_unpack_reconfig(1, scaler, false);
        bh_cfg_rmw(BH_CFG_UNP_A_OUT, 1 << 8, (uint32_t)(dim == BH_REDUCE_ROW) << 8);
        bh_adc_rows(BH_ADC_UNPACK_B, 1);
        bh_tt(BH_TT_REPLAY(0, 2, 1));
        bh_tt(BH_TT_UNPACR(0, 1, BH_UNPACR_TILE));
        bh_tt(BH_TT_UNPACR(1, 1, BH_UNPACR_TILE));
        bh_mop_t m = bh_mop(1, bh_cbs[cb].num_faces, BH_TT_REPLAY(0, 2, 0));
        if (dim == BH_REDUCE_SCALAR) {
            m.op1 = m.op0;
            m.op0 = BH_TT_ZERO_SRC(0);
        }
        bh_mop_program(&m);
    }
    if (bh_is_math()) {
        const uint32_t row = dim == BH_REDUCE_SCALAR ? 4 : 0;
        bh_addr_mod(0, 0, 0, BH_AM_FID_CLR);
        bh_addr_mod(1, 0, 1, 1);
        bh_addr_mod(2, 0, 8, 8);
        bh_addr_mod(3, 0, 0, BH_AM_FID(BH_MATH_FIDELITY ? 1 : 0));
        // The fidelity phases of a sum
        bh_mop_t m = bh_mop(1, BH_MATH_FIDELITY ? BH_MATH_FIDELITY : 1, BH_TT(BH_OPC_GAPOOL, 1 << 19 | 3 << 15 | row));
        m.last_inner = m.last_outer = BH_TT(BH_OPC_GAPOOL, 1 << 19 | row);
        bh_mop_program(&m);
        bh_tt(BH_TT_SETC16(BH_THREAD_CLR_DVALID, 0));
        bh_tt(BH_TT_SETRWC(0, 0, 0, BH_RWC_ALL));
    }
    if (bh_is_pack()) {
        // Of these faces the packer takes the columns of a second mask, of the others none.
        const uint32_t faces = dim == BH_REDUCE_ROW ? 0x55 : dim == BH_REDUCE_COL ? 0x5 : 0x1;
        bh_set_gpr(BH_GPR_PACK_TMP0, faces << 17);
        bh_tt(BH_TT_SETDMAREG(BH_GPR_PACK_TMP_LO, 0, dim == BH_REDUCE_COL ? 0xFFFF : 1));
        bh_set_gpr(BH_GPR_PACK_TMP1, dim == BH_REDUCE_ROW ? 0x55555555 : 1);
        bh_tt(BH_TT_STALLWAIT(BH_STALL_CFG, BH_WAIT_PACK | BH_WAIT_THCON));
        bh_tt(BH_TT_WRCFG(BH_GPR_PACK_TMP0, BH_CFG_PACK_EDGE0));
        bh_tt(BH_TT_WRCFG(BH_GPR_PACK_TMP_LO, BH_CFG_PACK_EDGE1));
        bh_tt(BH_TT_WRCFG(BH_GPR_PACK_TMP1, BH_CFG_PACK_ROW_SETS1));
        bh_cfg_rmw(BH_CFG_PACK_COUNTERS, 0xFF00, BH_FACE_R << 8);  // The masks begin anew after each face.
        bh_tt(BH_TT_NOP);
        bh_tt(BH_TT_NOP);
    }
}
// Before the packer takes whole tiles again
BH_NOINLINE void bh_reduce_uninit(void) {
    if (!bh_is_pack()) return;
    bh_set_gpr(BH_GPR_PACK_TMP0, 0xFFFF);
    bh_tt(BH_TT_STALLWAIT(BH_STALL_CFG, BH_WAIT_PACK | BH_WAIT_THCON));
    bh_tt(BH_TT_WRCFG(BH_GPR_PACK_TMP0, BH_CFG_PACK_EDGE0));
    bh_tt(BH_TT_WRCFG(BH_GPR_PACK_TMP0, BH_CFG_PACK_EDGE1));
    bh_tt(BH_TT_WRCFG(BH_GPR_ZERO, BH_CFG_PACK_ROW_SETS0));
    bh_tt(BH_TT_WRCFG(BH_GPR_ZERO, BH_CFG_PACK_ROW_SETS1));
    bh_cfg_rmw(BH_CFG_PACK_COUNTERS, 0xFF00, 1 << 8);
    bh_tt(BH_TT_NOP);
    bh_tt(BH_TT_NOP);
}

// The columns of the face in SrcA into a row of Dst: 4 for a whole tile, else 0. clear: 3 frees the sources.
BH_INLINE void bh_reduce_pool(bool max, uint32_t clear, uint32_t row) {
    if (max) {
        bh_tt(BH_TT(BH_OPC_GMPOOL, clear << 22 | 1 << 19 | row));
    } else if (BH_MATH_FIDELITY) {
        bh_mop_run();
        if (clear) bh_tt(BH_TT(BH_OPC_CLEARDVALID, clear << 22));
    } else {
        bh_tt(BH_TT(BH_OPC_GAPOOL, clear << 22 | 1 << 19 | row));
    }
}
// Row 0 of a face of Dst becomes its column 0, through SrcB.
BH_INLINE void bh_reduce_turn_row(void) {
    bh_tt(BH_TT_SETRWC(0, BH_RWC_D, 0, 3));
    bh_tt(BH_TT(BH_OPC_MOVD2B, 16 << 17));
    bh_tt(BH_TT(BH_OPC_TRNSPSRCB, 0));
    bh_tt(BH_TT(BH_OPC_MOVD2B, 16 << 17));
    bh_tt(BH_TT(BH_OPC_SETRWC, 2 << 18 | 8 << 10 | 2));
    bh_tt(BH_TT(BH_OPC_SETRWC, 2 << 18 | 8 << 10 | 2));
    bh_tt(BH_TT(BH_OPC_ZEROSRC, 1 << 3 | 1));
    bh_tt(BH_TT(BH_OPC_ELWADD, 2 << 14));
    bh_tt(BH_TT(BH_OPC_ELWADD, 2 << 14));
}
BH_NOINLINE void bh_reduce_math(bool max, uint32_t faces, uint32_t dst, uint32_t dim) {
    const uint32_t down = BH_TT_SETRWC(0, BH_RWC_D, 8, BH_RWC_D), wide = faces > 1 ? 2 : 1, high = faces > 2 ? 2 : 1;
    bh_math_dst(dst);
    if (dim == BH_REDUCE_ROW) {
        for (uint32_t h = 0; h < high; ++h) {
            if (h) {
                for (uint32_t i = 0; i < 3; ++i) bh_tt(down);
                bh_tt(BH_TT_SETRWC(3, BH_RWC_D, 8, BH_RWC_D | 2));
            }
            if (wide > 1) bh_reduce_pool(max, 3, 0);
            bh_reduce_pool(max, 0, 0);
            bh_reduce_turn_row();
        }
        bh_tt(BH_TT_SETRWC(3, 0, 0, BH_RWC_D | 2));
    } else if (dim == BH_REDUCE_COL) {
        for (uint32_t h = 0; h < high; ++h) {
            bh_reduce_pool(max, 0, 0);
            if (wide > 1) {
                bh_tt(down);
                bh_tt(BH_TT_SETRWC(3, BH_RWC_D, 8, BH_RWC_D));
                bh_reduce_pool(max, 0, 0);
            }
            bh_tt(BH_TT_SETRWC(3, 0, 0, BH_RWC_D | 1));
        }
    } else {
        for (uint32_t f = 1; f < faces; ++f) bh_reduce_pool(max, 3, 4);
        bh_reduce_pool(max, 0, 4);
        // The 16 columns, turned into one, go to SrcA and are pooled once more, into one datum.
        bh_tt(BH_TT_SETRWC(0, BH_RWC_D, 0, 3));
        bh_tt(BH_TT(BH_OPC_MOVD2B, 16 << 17 | 4));
        bh_tt(BH_TT(BH_OPC_GATESRCRST, 3));
        bh_tt(BH_TT(BH_OPC_TRNSPSRCB, 0));
        bh_tt(BH_TT(BH_OPC_GATESRCRST, 3));
        for (uint32_t r = 0; r < 16; r += 4) bh_tt(BH_TT(BH_OPC_MOVB2A, r << 17 | 2 << 12 | (16 + r)));
        bh_tt(BH_TT(BH_OPC_GATESRCRST, 3));
        bh_tt(BH_TT(BH_OPC_ZEROACC, 4));
        if (!max)
            for (uint32_t i = 1; i < BH_MATH_FIDELITY; ++i) bh_tt(BH_TT(BH_OPC_GAPOOL, 1 << 19 | 3 << 15));
        bh_tt(BH_TT(max ? BH_OPC_GMPOOL : BH_OPC_GAPOOL, 3 << 22 | 1 << 19));
    }
}
BH_NOINLINE void bh_reduce_tile(bool max, uint32_t cb, uint32_t scaler, uint32_t tile, uint32_t dst, uint32_t dim) {
    if (bh_is_unpack()) {
        bh_tt(BH_TT_ZERO_ZW(BH_ADC_UNPACK_A | BH_ADC_UNPACK_B, 0xF));
        bh_unpack_context_wait();
        bh_cfg_write(BH_CFG_UNP_A_BASE + bh_unpack_context, bh_unpack_addr(cb, tile));
        bh_cfg_write(BH_CFG_UNP_B_BASE + bh_unpack_context, bh_unpack_addr(scaler, 0));
        bh_unpack_context_go();
        bh_mop_run();
        bh_unpack_context_next();
    }
    if (bh_is_math()) bh_reduce_math(max, bh_cbs[cb].num_faces, dst, dim);
}
// dim: the one of bh_reduce_init()
BH_INLINE void bh_reduce_max_tile(uint32_t cb, uint32_t scaler, uint32_t tile, uint32_t dst, uint32_t dim) {
    bh_reduce_tile(true, cb, scaler, tile, dst, dim);
}
BH_INLINE void bh_reduce_sum_tile(uint32_t cb, uint32_t scaler, uint32_t tile, uint32_t dst, uint32_t dim) {
    bh_reduce_tile(false, cb, scaler, tile, dst, dim);
}

// ---- SFPU: functions of whole tiles in Dst, on MATH ----
// A vector has 32 datums, the even or the odd columns of four rows; a tile has 32 vectors. The result of an
// SFPMAD comes a cycle late. The hardware waits for it, except where SFPIADD, SFPSHFT, SFPSETEXP or SFPSETSGN
// read their own destination, SFPCONFIG reads L0 or SFPSWAP reads anything: these need an SFPNOP between.
//
// Without BH_DST_ACCUM results are rounded to BF16, which turns NaN into inf.
#define BH_L_ZERO 9  // Constant registers
#define BH_L_ONE 10
#define BH_L_PRG0 12  // Programmable ones
#define BH_L_PRG1 13
#define BH_L_PRG2 14
#define BH_MAD_NEG_A 1
#define BH_MAD_NEG_C 2
#define BH_SFP_IF_NEGATIVE 0  // By the sign bit, so -0 is negative, too
#define BH_SFP_IF_NONZERO 2   // By all bits, so -0 is not zero
#define BH_SFP_IF_ZERO 6

BH_INLINE void bh_sfp(uint32_t opcode, uint32_t imm, uint32_t c, uint32_t d, uint32_t mod) {
    bh_tt(BH_TT(opcode, (imm & 0xFFF) << 12 | c << 8 | d << 4 | mod));
}
BH_INLINE void bh_sfp_load(uint32_t l, uint32_t tile) {
    bh_tt(BH_TT(BH_OPC_SFPLOAD, l << 20 | BH_SFP_ADDR_MOD_KEEP << 13 | tile * BH_DST_ROWS_PER_TILE));
}
// Stores and moves on to the next vector.
BH_INLINE void bh_sfp_store_next(uint32_t l, uint32_t tile) {
    if (!BH_DST_ACCUM) bh_tt(BH_TT(BH_OPC_SFPSTOCHRND, BH_L_ZERO << 12 | l << 8 | l << 4 | 1));
    bh_tt(BH_TT(BH_OPC_SFPSTORE, l << 20 | BH_SFP_ADDR_MOD_NEXT << 13 | tile * BH_DST_ROWS_PER_TILE));
}
// d = a*b + c
BH_INLINE void bh_sfp_mad(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t mod) {
    bh_tt(BH_TT(BH_OPC_SFPMAD, a << 16 | b << 12 | c << 8 | d << 4 | mod));
}
BH_INLINE void bh_sfp_set(uint32_t l, uint32_t bits) {
    if (!(bits & 0xFFFF)) {
        bh_tt(BH_TT(BH_OPC_SFPLOADI, l << 20 | bits >> 16));
        return;
    }
    bh_tt(BH_TT(BH_OPC_SFPLOADI, l << 20 | 10 << 16 | (bits & 0xFFFF)));
    bh_tt(BH_TT(BH_OPC_SFPLOADI, l << 20 | 8 << 16 | bits >> 16));
}
// Uses L0.
BH_INLINE void bh_sfp_program(uint32_t constant, uint32_t bits) {
    bh_sfp_set(0, bits);
    bh_tt(BH_TT(BH_OPC_SFPCONFIG, constant << 4));
}
BH_INLINE void bh_sfp_mov(uint32_t from, uint32_t to) { bh_sfp(BH_OPC_SFPMOV, 0, from, to, 0); }
// low becomes the smaller one and high the larger one. NaN is above inf.
BH_INLINE void bh_sfp_sort(uint32_t low, uint32_t high) { bh_sfp(BH_OPC_SFPSWAP, 0, high, low, 1); }
// Up to bh_sfp_endif() only the lanes in which register l is so change.
BH_INLINE void bh_sfp_if(uint32_t l, uint32_t condition) { bh_sfp(BH_OPC_SFPSETCC, 0, l, 0, condition); }
BH_INLINE void bh_sfp_endif(void) { bh_sfp(BH_OPC_SFPENCC, 0, 0, 0, 0); }

// Runs its body for each vector of a tile.
#define BH_SFPU_EACH(...)                                                     \
    do {                                                                      \
        bh_math_dst(0);                                                       \
        bh_tt(BH_TT_STALLWAIT(BH_STALL_SFPU, BH_WAIT_MATH));                  \
        for (uint32_t bh_f = 0; bh_f < 4; ++bh_f) {                           \
            for (uint32_t bh_v = 0; bh_v < 8; ++bh_v) { __VA_ARGS__ }         \
            bh_tt(BH_TT_SETRWC(0, BH_RWC_D, 8, BH_RWC_D));                    \
            bh_tt(BH_TT_SETRWC(0, BH_RWC_D, 8, BH_RWC_D));                    \
        }                                                                     \
        bh_tt(BH_TT_SETRWC(0, 0, 0, BH_RWC_D));                               \
    } while (0)

#define BH_SFPU_EXP 1
#define BH_SFPU_RSQRT 2
#define BH_SFPU_RELU2 3
// Loads the constants of a function, unless they are there.
BH_NOINLINE void bh_sfpu_use(uint32_t function) {
    if (bh_sfpu_loaded == function) return;
    bh_sfpu_loaded = function;
    if (function == BH_SFPU_EXP) {
        bh_sfp_program(BH_L_PRG0, 0x3FB8AA3B);  // 1/ln 2
        bh_sfp_program(BH_L_PRG1, 0xBF317200);  // -ln 2, its upper bits: exact times any exponent
        bh_sfp_program(BH_L_PRG2, 0xB5BFBE8E);  // -ln 2, the rest
    } else if (function == BH_SFPU_RSQRT) {
        bh_sfp_program(BH_L_PRG0, 0x5F1110A0);
        bh_sfp_program(BH_L_PRG1, bh_f32_to_u32(2.2825186f));
        bh_sfp_program(BH_L_PRG2, bh_f32_to_u32(2.2533049f));
    } else {
        bh_sfp_program(BH_L_PRG0, bh_f32_to_u32(.16555948f / 256));
        bh_sfp_program(BH_L_PRG1, bh_f32_to_u32(.0093235855f / 65536));
        bh_sfp_program(BH_L_PRG2, bh_f32_to_u32(.99970848f / 256));
    }
}

#define BH_EXP_HIGHEST 0x42B17217  // 88.72283. exp of anything above is inf.
#define BH_EXP_LOWEST 0xC2AEAC4F   // -87.33654. exp of anything below is subnormal, here 0.
#define BH_EXP_ROUNDER 0x4B400000  // 2^23 + 2^22. Added to a small number it leaves an integer in the mantissa.

// L2 = exp(L0) for L0 from BH_EXP_LOWEST to BH_EXP_HIGHEST, with BH_EXP_ROUNDER in L7. Uses L0..L4.
// x = k ln 2 + r with |r| <= ln 2 / 2, and exp(r) as its series up to r^7
BH_INLINE void bh_sfp_exp_body(void) {
    bh_sfp_mad(0, BH_L_PRG0, 7, 1, 0);
    bh_sfp_mov(7, 3);
    bh_sfp_mad(BH_L_ONE, 1, 7, 2, BH_MAD_NEG_C);
    bh_sfp(BH_OPC_SFPIADD, 0, 1, 3, 6);  // L3 = L1 - L3, k as an integer
    bh_sfp_mad(2, BH_L_PRG1, 0, 0, 0);
    bh_sfp_mad(2, BH_L_PRG2, 0, 0, 0);
    bh_sfp_set(1, 0x39500D01);  // 1/7!
    bh_sfp_set(4, 0x3AB60B61);
    bh_sfp_mad(1, 0, 4, 1, 0);
    bh_sfp_set(4, 0x3C088889);
    bh_sfp_mad(1, 0, 4, 1, 0);
    bh_sfp_set(4, 0x3D2AAAAB);
    bh_sfp_mad(1, 0, 4, 1, 0);
    bh_sfp_set(4, 0x3E2AAAAB);
    bh_sfp_mad(1, 0, 4, 1, 0);
    bh_sfp_set(4, 0x3F000000);
    bh_sfp_mad(1, 0, 4, 1, 0);
    bh_sfp_mad(1, 0, BH_L_ONE, 1, 0);
    bh_sfp_mad(1, 0, BH_L_ONE, 1, 0);
    bh_sfp(BH_OPC_SFPEXEXP, 0, 1, 2, 1);
    bh_sfp(BH_OPC_SFPIADD, 0, 3, 2, 4);
    bh_sfp(BH_OPC_SFPSETEXP, 0, 1, 2, 0);
}

BH_NOINLINE void bh_sfpu_exp_tile(uint32_t dst) {
    if (!bh_is_math()) return;
    bh_sfpu_use(BH_SFPU_EXP);
    bh_sfp_set(7, BH_EXP_ROUNDER);
    BH_SFPU_EACH({
        bh_sfp_load(0, dst);
        bh_sfp_set(5, BH_EXP_HIGHEST);
        bh_sfp_sort(0, 5);
        bh_sfp_set(6, BH_EXP_LOWEST);
        bh_sfp_sort(6, 0);
        bh_sfp_exp_body();
        // L5 and L6 have moved from the limits where x is beyond them.
        bh_sfp_set(4, BH_EXP_HIGHEST);
        bh_sfp_mad(BH_L_ONE, 5, 4, 4, BH_MAD_NEG_C);
        bh_sfp_set(3, 0x7F800000);
        bh_sfp_if(4, BH_SFP_IF_NONZERO);
        bh_sfp_mad(5, 3, BH_L_ZERO, 2, 0);  // inf, and NaN stays NaN
        bh_sfp_endif();
        bh_sfp_set(4, BH_EXP_LOWEST);
        bh_sfp_mad(BH_L_ONE, 6, 4, 4, BH_MAD_NEG_C);
        bh_sfp_if(4, BH_SFP_IF_NONZERO);
        bh_sfp_set(2, 0);
        bh_sfp_endif();
        bh_sfp_store_next(2, dst);
    });
}

// silu(x) = x / (1 + exp(-x)). times: another tile that it is multiplied with, if `glu`
BH_INLINE void bh_sfpu_silu_any(uint32_t x, uint32_t times, uint32_t out, bool glu) {
    bh_sfpu_use(BH_SFPU_EXP);
    bh_sfp_set(7, BH_EXP_ROUNDER);
    BH_SFPU_EACH({
        bh_sfp_load(0, x);
        bh_sfp_set(6, BH_EXP_LOWEST);
        bh_sfp_sort(6, 0);  // So that -inf gives almost 0 and not NaN
        bh_sfp_mov(0, 5);
        bh_sfp(BH_OPC_SFPSETSGN, 1, 0, 0, 1);  // L0 = -|x|, for which nothing overflows
        bh_sfp_set(6, BH_EXP_LOWEST);
        bh_sfp_sort(6, 0);
        bh_sfp_exp_body();
        // With t = exp(-|x|) it is x/(1+t), and x t/(1+t) for negative x.
        bh_sfp_if(5, BH_SFP_IF_NEGATIVE);
        bh_sfp_mad(5, 2, BH_L_ZERO, 5, 0);
        bh_sfp_endif();
        bh_sfp_mad(BH_L_ONE, BH_L_ONE, 2, 1, 0);
        bh_sfp_set(4, 0x40000000);
        bh_sfp(BH_OPC_SFPARECIP, 0, 1, 3, 0);
        for (uint32_t i = 0; i < 2; ++i) {  // Newton: y (2 - d y)
            bh_sfp_mad(1, 3, 4, 6, BH_MAD_NEG_A);
            bh_sfp_mad(3, 6, BH_L_ZERO, 3, 0);
        }
        bh_sfp_mad(5, 3, BH_L_ZERO, 0, 0);
        if (glu) {
            bh_sfp_load(1, times);
            bh_sfp_mad(0, 1, BH_L_ZERO, 0, 0);
        }
        bh_sfp_store_next(0, out);
    });
}
BH_NOINLINE void bh_sfpu_silu_tile(uint32_t dst) {
    if (bh_is_math()) bh_sfpu_silu_any(dst, dst, dst, false);
}
// out = silu(gate) * up
BH_NOINLINE void bh_sfpu_silu_glu_tile(uint32_t gate, uint32_t up, uint32_t out) {
    if (bh_is_math()) bh_sfpu_silu_any(gate, up, out, true);
}

// relu(16 tanh(x/16))^2, off by .03 % at most, for x up to 10^6. With u = x/16 it is 256 q/(1+q) and
// q = sinh(u)^2 = (u S)^2, where S is a short polynomial in u^2: what that is off for large x is lost in the
// quotient.
BH_NOINLINE void bh_sfpu_relu2_tile(uint32_t dst) {
    if (!bh_is_math()) return;
    bh_sfpu_use(BH_SFPU_RELU2);
    BH_SFPU_EACH({
        bh_sfp_load(0, dst);
        bh_sfp_set(1, 0);
        bh_sfp_sort(1, 0);
        bh_sfp_mad(0, 0, BH_L_ZERO, 0, 0);
        bh_sfp_mad(0, BH_L_PRG1, BH_L_PRG0, 1, 0);
        bh_sfp_mad(1, 0, BH_L_ONE, 1, 0);
        bh_sfp_mad(1, 1, BH_L_ZERO, 1, 0);
        bh_sfp_mad(0, 1, BH_L_ZERO, 0, 0);
        bh_sfp_mad(0, BH_L_PRG2, BH_L_ONE, 1, 0);
        bh_sfp(BH_OPC_SFPARECIP, 0, 1, 2, 0);
        bh_sfp_mad(1, 2, BH_L_ONE, 3, BH_MAD_NEG_A);
        bh_sfp_mad(2, 3, 2, 2, 0);
        bh_sfp_mad(0, 2, BH_L_ZERO, 0, 0);
        bh_sfp_store_next(0, dst);
    });
}

BH_NOINLINE void bh_sfpu_recip_tile(uint32_t dst) {
    if (!bh_is_math()) return;
    BH_SFPU_EACH({
        bh_sfp_load(0, dst);
        bh_sfp(BH_OPC_SFPARECIP, 0, 0, 1, 0);
        // With e = 1 - x y it is y (1 + e + e^2 + e^3).
        bh_sfp_mad(0, 1, BH_L_ONE, 2, BH_MAD_NEG_A);
        bh_sfp_mad(2, 2, 2, 3, 0);
        bh_sfp_mad(3, 2, 2, 3, 0);
        bh_sfp(BH_OPC_SFPNOP, 0, 0, 0, 0);
        bh_sfp_sort(3, BH_L_ONE);  // At 0 and inf e is NaN: 1 in its place keeps y.
        bh_sfp_mad(3, 1, 1, 0, 0);
        bh_sfp_store_next(0, dst);
    });
}

// 1/sqrt(x): inf at 0, 0 at inf, NaN below 0
BH_NOINLINE void bh_sfpu_rsqrt_tile(uint32_t dst) {
    if (!bh_is_math()) return;
    bh_sfpu_use(BH_SFPU_RSQRT);
    bh_sfp_set(7, 0x7F800000);
    BH_SFPU_EACH({
        bh_sfp_load(0, dst);
        bh_sfp_mad(0, BH_L_ONE, BH_L_ZERO, 0, 0);     // -0 becomes 0.
        bh_sfp(BH_OPC_SFPSHFT, 0xFFF, 0, 1, 5);       // L1 = bits of x >> 1
        bh_sfp(BH_OPC_SFPIADD, 0, BH_L_PRG0, 1, 6);   // L1 = magic - L1, a guess
        bh_sfp_mad(0, 1, BH_L_ZERO, 2, 0);
        bh_sfp_mad(1, 2, BH_L_ZERO, 3, BH_MAD_NEG_A);
        bh_sfp_mad(BH_L_ONE, 3, BH_L_PRG2, 4, 0);
        bh_sfp_mad(3, 4, BH_L_PRG1, 4, 0);
        bh_sfp_mad(1, 4, BH_L_ZERO, 1, 0);
        // Newton: y + y/2 (1 - x y^2)
        bh_sfp_mad(0, 1, BH_L_ZERO, 2, 0);
        bh_sfp_mad(1, 2, BH_L_ONE, 3, BH_MAD_NEG_A);
        bh_sfp(BH_OPC_SFPDIVP2, 0xFFF, 1, 4, 1);
        bh_sfp_mad(3, 4, 1, 1, 0);
        bh_sfp_mov(0, 5);
        bh_sfp(BH_OPC_SFPIADD, 0, 7, 5, 6);  // Bits of inf less bits of x: 0 for inf, inf for 0
        bh_sfp_if(5, BH_SFP_IF_ZERO);
        bh_sfp_mov(5, 1);
        bh_sfp_endif();
        bh_sfp_if(0, BH_SFP_IF_ZERO);
        bh_sfp_mov(5, 1);
        bh_sfp_endif();
        bh_sfp_if(0, BH_SFP_IF_NEGATIVE);
        bh_sfp_set(1, 0x7FC00000);
        bh_sfp_endif();
        bh_sfp_store_next(1, dst);
    });
}

BH_NOINLINE void bh_sfpu_add_tile(uint32_t a, uint32_t b, uint32_t out) {
    if (!bh_is_math()) return;
    BH_SFPU_EACH({
        bh_sfp_load(0, a);
        bh_sfp_load(1, b);
        bh_sfp_mad(0, BH_L_ONE, 1, 0, 0);
        bh_sfp_store_next(0, out);
    });
}
BH_NOINLINE void bh_sfpu_mul_tile(uint32_t a, uint32_t b, uint32_t out) {
    if (!bh_is_math()) return;
    BH_SFPU_EACH({
        bh_sfp_load(0, a);
        bh_sfp_load(1, b);
        bh_sfp_mad(0, 1, BH_L_ZERO, 0, 0);
        bh_sfp_store_next(0, out);
    });
}
BH_NOINLINE void bh_sfpu_max_tile(uint32_t a, uint32_t b, uint32_t out) {
    if (!bh_is_math()) return;
    BH_SFPU_EACH({
        bh_sfp_load(0, a);
        bh_sfp_load(1, b);
        bh_sfp_sort(0, 1);
        bh_sfp_store_next(1, out);
    });
}

#endif
