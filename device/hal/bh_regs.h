// Blackhole P150A memory map, register fields and Tensix encodings. Usable from C and from .S files.
#ifndef BH_REGS_H
#define BH_REGS_H

// ---- Chip ----
#define BH_GRID_X 11
#define BH_GRID_Y 10
#define BH_NUM_NOCS 2
#define BH_CLOCKS_PER_US 1350

// ---- Processors of a Tensix core ----
#define BH_RISC_BRISC 0
#define BH_RISC_NCRISC 1
#define BH_RISC_UNPACK 2
#define BH_RISC_MATH 3
#define BH_RISC_PACK 4
#define BH_NUM_RISCS 5

// ---- L1 ----
#define BH_L1_BASE 0x0
#define BH_L1_SIZE (1536 * 1024)
#define BH_L1_ATOMIC_RET_ADDR 0x4   // Returned values of NOC atomics land here.
#define BH_L1_THROTTLE_ADDR 0x10    // Written by the ARC firmware: odd asks for fewer products.
#define BH_L1_INLINE_ADDR 0x20      // Four 16-byte slots: [BRISC, NCRISC][NOC].
#define BH_L1_MAILBOX_BASE 0x60     // bh_launch_t, filled by the host before the RISCs start.

// Byte offsets in bh_launch_t. The host writes the same layout.
#define BH_LAUNCH_LOGICAL_X 0x00
#define BH_LAUNCH_LOGICAL_Y 0x04
#define BH_LAUNCH_SEM_BASE 0x08
#define BH_LAUNCH_CB_MASK 0x0C
#define BH_LAUNCH_ARG_PTR 0x10         // One word per RISC: L1 address of its arguments.
#define BH_LAUNCH_COMMON_ARG_PTR 0x24  // One word per RISC: L1 address of the common arguments.
#define BH_LAUNCH_WORKER_X 0x38        // One byte per logical column: its NOC x.
#define BH_LAUNCH_WORKER_Y 0x48        // One byte per logical row: its NOC y.
#define BH_LAUNCH_DRAM_XY 0x58         // uint16_t [NOC][bank]: y << 6 | x of the bank's port for that NOC.
#define BH_LAUNCH_DRAM_OFFSET 0x78     // uint32_t [bank]
#define BH_LAUNCH_CB_CONFIG 0x98       // bh_cb_config_t [32]
#define BH_LAUNCH_BYTES 0x498

#define BH_L1_ARG_PTR_ADDR(risc) (BH_L1_MAILBOX_BASE + BH_LAUNCH_ARG_PTR + 4 * (risc))
#define BH_L1_COMMON_ARG_PTR_ADDR(risc) (BH_L1_MAILBOX_BASE + BH_LAUNCH_COMMON_ARG_PTR + 4 * (risc))
#define BH_SEM_STRIDE 16

// ---- Tensix MMIO ----
#define BH_REGFILE_BASE 0xFFE00000     // 64 GPRs of this thread
#define BH_INSTRN_BUF_BASE 0xFFE40000  // Instruction FIFO of this thread
#define BH_PCBUF_BASE 0xFFE80000       // Synchronization and semaphores, not the instruction FIFO
#define BH_PCBUF_TENSIX_SYNC (BH_PCBUF_BASE + 4)
#define BH_PCBUF_MOP_SYNC (BH_PCBUF_BASE + 8)
#define BH_PCBUF_SEM(i) (BH_PCBUF_BASE + 4 * (8 + (i)))
#define BH_TENSIX_MAILBOX(thread) (0xFFEC0000 + 0x1000 * (thread))  // 1 unpack, 2 math, 3 pack
#define BH_TENSIX_CFG_BASE 0xFFEF0000
#define BH_MOP_CFG_BASE 0xFFB80000

// ---- Debug registers ----
#define RISCV_DEBUG_REG_DBG_FEATURE_DISABLE 0xFFB12068
#define RISCV_DEBUG_REG_WALL_CLOCK_L 0xFFB121F0  // Reading it latches the high half.
#define RISCV_DEBUG_REG_WALL_CLOCK_H 0xFFB121F8

// ---- NOC ----
#define BH_NOC0_BASE 0xFFB20000
#define BH_NOC1_BASE 0xFFB30000
#define BH_NOC_STRIDE 0x10000
#define BH_NOC_CMD_BUF_STRIDE 0x800
#define BH_NOC_REG(noc, buf, offset) (BH_NOC0_BASE + (noc) * BH_NOC_STRIDE + (buf) * BH_NOC_CMD_BUF_STRIDE + (offset))

#define BH_NOC_TARG_LO 0x00
#define BH_NOC_TARG_MID 0x04
#define BH_NOC_TARG_XY 0x08
#define BH_NOC_RET_LO 0x0C
#define BH_NOC_RET_MID 0x10
#define BH_NOC_RET_XY 0x14
#define BH_NOC_PACKET_TAG 0x18
#define BH_NOC_CTRL 0x1C
#define BH_NOC_AT_LEN_BE 0x20
#define BH_NOC_AT_DATA 0x28
#define BH_NOC_CMD_CTRL 0x40
#define BH_NOC_CFG_ID_LOGICAL (0x100 + 4 * 0x12)
#define BH_NOC_STATUS(counter) (0x200 + 4 * (counter))

#define BH_NIU_ATOMIC_RESP_RECEIVED 0x0
#define BH_NIU_WR_ACK_RECEIVED 0x1
#define BH_NIU_RD_RESP_RECEIVED 0x2
#define BH_NIU_NONPOSTED_WR_SENT 0xA
#define BH_NIU_OUTSTANDING_ID(id) (0x10 + (id))

#define BH_NOC_CMD_AT 0x1
#define BH_NOC_CMD_WR 0x2
#define BH_NOC_CMD_WR_INLINE 0x8
#define BH_NOC_CMD_RESP_MARKED 0x10
#define BH_NOC_CMD_BRCST 0x20
#define BH_NOC_CMD_VC_STATIC 0x80
#define BH_NOC_CMD_VC(vc) ((vc) << 13)
#define BH_NOC_CMD_BRCST_SRC_INCLUDE 0x20000
#define BH_NOC_AT_INCR_GET 0x1000
#define BH_NOC_TAG_TRID(id) ((id) << 10)

// Command buffers of a RISC on its NOC.
#define BH_NOC_BUF_WR 0
#define BH_NOC_BUF_RD 1
#define BH_NOC_BUF_WR_REG 2
#define BH_NOC_BUF_AT 3

#define BH_NOC_VC_UNICAST 1
#define BH_NOC_VC_MCAST 4
#define BH_NOC_MAX_BURST 16384
#define BH_NOC_COORD_SHIFT 36
#define BH_NOC_COORD_BITS 6
#define BH_NOC_COORD_MASK 0xFFFFFF
#define BH_NOC_MID_MASK 0x1000000F     // Local bits 32..35, and bit 60 for PCIe.
#define BH_NOC_REG_SPACE 0xFF000000    // Remote addresses from here on are registers, not L1.
#define BH_DRAM_READ_ALIGN 64
#define BH_L1_ALIGN 16

// ---- NOC overlay streams: free registers that count circular buffer pages and router credits ----
#define BH_STREAM_REG(stream, reg) (0xFFB40000 + (stream) * 0x1000 + (reg) * 4)
#define BH_STREAM_CB_ACKED 8
#define BH_STREAM_CB_RECEIVED 10
#define BH_STREAM_SPACE_UPDATE 270
#define BH_STREAM_SPACE_INC_SHIFT 6

// ---- Tiles and circular buffers ----
#define BH_TILE_R 32
#define BH_TILE_C 32
#define BH_FACE_R 16
#define BH_FACE_C 16
#define BH_NUM_CBS 32
#define BH_DST_HALF_ROWS 512

// ---- Tensix opcodes ----
#define BH_OPC_MOP 0x01
#define BH_OPC_NOP 0x02
#define BH_OPC_REPLAY 0x04
#define BH_OPC_ZEROACC 0x10
#define BH_OPC_ZEROSRC 0x11
#define BH_OPC_MOVA2D 0x12
#define BH_OPC_MOVB2D 0x13
#define BH_OPC_TRNSPSRCB 0x16
#define BH_OPC_MOVD2B 0x0A
#define BH_OPC_MOVB2A 0x0B
#define BH_OPC_MVMUL 0x26
#define BH_OPC_ELWADD 0x28
#define BH_OPC_GMPOOL 0x33
#define BH_OPC_GAPOOL 0x34
#define BH_OPC_GATESRCRST 0x35
#define BH_OPC_CLEARDVALID 0x36
#define BH_OPC_SETRWC 0x37
#define BH_OPC_PACR 0x41
#define BH_OPC_UNPACR 0x42
#define BH_OPC_UNPACR_NOP 0x43
#define BH_OPC_SETDMAREG 0x45
#define BH_OPC_SETADC 0x50
#define BH_OPC_SETADCXY 0x51
#define BH_OPC_INCADCXY 0x52
#define BH_OPC_SETADCZW 0x54
#define BH_OPC_INCADCZW 0x55
#define BH_OPC_ADDRCRZW 0x56
#define BH_OPC_ADDDMAREG 0x58
#define BH_OPC_MULDMAREG 0x5A
#define BH_OPC_SETADCXX 0x5E
#define BH_OPC_DMANOP 0x60
#define BH_OPC_STOREREG 0x67
#define BH_OPC_SFPLOAD 0x70
#define BH_OPC_SFPLOADI 0x71
#define BH_OPC_SFPSTORE 0x72
#define BH_OPC_SFPDIVP2 0x76
#define BH_OPC_SFPEXEXP 0x77
#define BH_OPC_SFPIADD 0x79
#define BH_OPC_SFPSHFT 0x7A
#define BH_OPC_SFPSETCC 0x7B
#define BH_OPC_SFPMOV 0x7C
#define BH_OPC_SFPLZ 0x81
#define BH_OPC_SFPSETEXP 0x82
#define BH_OPC_SFPMAD 0x84
#define BH_OPC_SFPSETSGN 0x89
#define BH_OPC_SFPENCC 0x8A
#define BH_OPC_SFPSTOCHRND 0x8E
#define BH_OPC_SFPNOP 0x8F
#define BH_OPC_SFPCONFIG 0x91
#define BH_OPC_SFPSWAP 0x92
#define BH_OPC_SFPARECIP 0x99
#define BH_OPC_ATGETM 0xA0
#define BH_OPC_ATRELM 0xA1
#define BH_OPC_STALLWAIT 0xA2
#define BH_OPC_SEMINIT 0xA3
#define BH_OPC_SEMPOST 0xA4
#define BH_OPC_SEMGET 0xA5
#define BH_OPC_SEMWAIT 0xA6
#define BH_OPC_WRCFG 0xB0
#define BH_OPC_RDCFG 0xB1
#define BH_OPC_SETC16 0xB2
#define BH_OPC_RMWCIB0 0xB3  // RMWCIB1..3 follow.

// Units that STALLWAIT and SEMWAIT block, and conditions that STALLWAIT waits for.
#define BH_STALL_TDMA 0x1
#define BH_STALL_SYNC 0x2
#define BH_STALL_PACK 0x4
#define BH_STALL_UNPACK 0x8
#define BH_STALL_THCON 0x20
#define BH_STALL_MATH 0x40
#define BH_STALL_CFG 0x80
#define BH_STALL_SFPU 0x100
#define BH_WAIT_THCON 0x1
#define BH_WAIT_UNPACK0 0x2
#define BH_WAIT_UNPACK1 0x4
#define BH_WAIT_UNPACK 0x6
#define BH_WAIT_PACK 0x8
#define BH_WAIT_MATH 0x10
#define BH_WAIT_TRISC_CFG 0x400
#define BH_WAIT_SFPU 0x800

// Low 15 bits of UNPACR, the `flags` of bh_asm_unpacr().
#define BH_UNPACR_THREAD_CONTEXT 0x80
#define BH_UNPACR_SET_DVALID 0x40
#define BH_UNPACR_LAST 0x1

#define BH_SFP_ADDR_MOD_KEEP 7  // SFPU loads and stores that leave the Dst counter alone
#define BH_SFP_ADDR_MOD_NEXT 6  // ... and that move on to the next vector

#ifndef __ASSEMBLER__
#include "bh_types.h"

typedef enum {
    BH_FMT_FP32 = 0,
    BH_FMT_FP16_A = 1,
    BH_FMT_TF32 = 4,  // Only in SrcA and SrcB: FP32 without its low 13 mantissa bits.
    BH_FMT_BF16 = 5,
    BH_FMT_FP16_B = 5,
    BH_FMT_BFP8_B = 6,
    BH_FMT_BFP4_B = 7,
    BH_FMT_INT32 = 8,
    BH_FMT_UINT16 = 9,
    BH_FMT_BFP2_B = 15,
    BH_FMT_UINT32 = 24
} bh_format_t;

// One circular buffer as the host configures it.
typedef struct {
    uint32_t address;     // Bytes, a multiple of 16
    uint32_t bytes;       // num_pages * page_bytes
    uint32_t num_pages;
    uint32_t page_bytes;  // Of a tile, a multiple of 16
    uint32_t format;      // bh_format_t of the tiles in L1
    uint32_t face_rows;   // 1, 2, 4, 8 or 16
    uint32_t num_faces;   // 1, 2 or 4
    uint32_t reserved;
} bh_cb_config_t;

typedef struct {
    uint32_t logical_x, logical_y;
    uint32_t sem_base;
    uint32_t cb_mask;
    uint32_t arg_ptr[BH_NUM_RISCS];
    uint32_t common_arg_ptr[BH_NUM_RISCS];
    uint8_t worker_x[16];
    uint8_t worker_y[16];
    uint16_t dram_xy[BH_NUM_NOCS][8];
    uint32_t dram_offset[8];
    bh_cb_config_t cb[BH_NUM_CBS];
} bh_launch_t;

_Static_assert(offsetof(bh_launch_t, sem_base) == BH_LAUNCH_SEM_BASE, "launch layout");
_Static_assert(offsetof(bh_launch_t, cb_mask) == BH_LAUNCH_CB_MASK, "launch layout");
_Static_assert(offsetof(bh_launch_t, arg_ptr) == BH_LAUNCH_ARG_PTR, "launch layout");
_Static_assert(offsetof(bh_launch_t, common_arg_ptr) == BH_LAUNCH_COMMON_ARG_PTR, "launch layout");
_Static_assert(offsetof(bh_launch_t, worker_x) == BH_LAUNCH_WORKER_X, "launch layout");
_Static_assert(offsetof(bh_launch_t, worker_y) == BH_LAUNCH_WORKER_Y, "launch layout");
_Static_assert(offsetof(bh_launch_t, dram_xy) == BH_LAUNCH_DRAM_XY, "launch layout");
_Static_assert(offsetof(bh_launch_t, dram_offset) == BH_LAUNCH_DRAM_OFFSET, "launch layout");
_Static_assert(offsetof(bh_launch_t, cb) == BH_LAUNCH_CB_CONFIG, "launch layout");
_Static_assert(sizeof(bh_launch_t) == BH_LAUNCH_BYTES, "launch layout");
_Static_assert(BH_NUM_DRAM_BANKS <= 8, "launch layout");

BH_INLINE const volatile bh_launch_t *bh_launch(void) {
    return (const volatile bh_launch_t *)(uintptr_t)BH_L1_MAILBOX_BASE;
}

// bh_tensix_asm.S
void bh_asm_tensix_push(uint32_t insn);
void bh_asm_stallwait(uint32_t block_mask, uint32_t cond_mask);
void bh_asm_mvmul(uint32_t clr, uint32_t broadcast, uint32_t addr_mod, uint32_t dst);
void bh_asm_unpacr(uint32_t which, uint32_t addr_mod, uint32_t flags);
void bh_asm_pacr(uint32_t addr_mod, uint32_t zero_write, uint32_t last);
void bh_asm_sfpload(uint32_t lreg, uint32_t mod0, uint32_t dst_idx);
void bh_asm_sfpstore(uint32_t lreg, uint32_t mod0, uint32_t dst_idx);
void bh_asm_sfpmad(uint32_t a, uint32_t b, uint32_t c, uint32_t dst, uint32_t mod1);
void bh_asm_sfpexp(uint32_t src, uint32_t dst, uint32_t mod1);
void bh_asm_sfplz(uint32_t src, uint32_t dst, uint32_t mod1);
void bh_asm_invalidate_l1(void);
uint32_t bh_asm_wall_clock_lo(void);
void bh_asm_pause(uint32_t cycles);

#ifdef BH_RISC
BH_INLINE uint32_t bh_risc_id(void) { return BH_RISC; }
BH_INLINE void bh_set_risc_id(uint32_t risc) { (void)risc; }
#else
BH_STATE uint32_t bh_risc_state;
BH_INLINE uint32_t bh_risc_id(void) { return bh_risc_state; }
BH_INLINE void bh_set_risc_id(uint32_t risc) { bh_risc_state = risc; }
#endif
BH_INLINE bool bh_is_mover(void) { return bh_risc_id() <= BH_RISC_NCRISC; }
BH_INLINE bool bh_is_unpack(void) { return bh_risc_id() == BH_RISC_UNPACK; }
BH_INLINE bool bh_is_math(void) { return bh_risc_id() == BH_RISC_MATH; }
BH_INLINE bool bh_is_pack(void) { return bh_risc_id() == BH_RISC_PACK; }

BH_INLINE void bh_invalidate_l1(void) { __asm__ volatile("fence iorw, iorw" : : : "memory"); }
BH_INLINE uint32_t bh_clock(void) { return bh_reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L); }

// Holds this RISC until its last store to `address` is in L1. A store to L1 and one to a register,
// such as the order to send that data, can overtake each other; a load that is used cannot.
BH_INLINE void bh_settle(uint32_t address) {
    const uint32_t there = *bh_l1(address);
    __asm__ volatile("and x0, x0, %0" : : "r"(there) : "memory");
}

#endif  // __ASSEMBLER__
#endif
