// Hardware microbenchmarks and ordering/alignment tests.
// Ports nn_bench.cpp and nn_bench_compute.cpp to freestanding C11.
#include "bh_compute.h"
#include "bh_ring.h"

#ifndef NN_KIND
#define NN_KIND 0
#endif
#ifndef NN_ROUNDS
#define NN_ROUNDS 16
#endif
#ifndef NN_FLAGS
#define NN_FLAGS 0
#endif
#ifndef NN_CB
#define NN_CB 0
#endif
#ifndef NN_AT
#define NN_AT 0
#endif
#ifndef NN_INSIDE
#define NN_INSIDE 1
#endif
#ifndef NN_SOURCES
#define NN_SOURCES 1
#endif
#ifndef NN_OFFSET
#define NN_OFFSET 0
#endif
#ifndef NN_PAIRS
#define NN_PAIRS 0
#endif
#ifndef NN_WIDE
#define NN_WIDE BH_WIDE
#endif
#ifndef NN_DEEP
#define NN_DEEP 1
#endif

// ---- Mover benchmarks ----
#if NN_KIND == 0
void nn_bench_io_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t root = bh_get_common_arg_u32(0), first = bh_get_common_arg_u32(1);
    const uint32_t last = bh_get_common_arg_u32(2), bytes = bh_get_common_arg_u32(3);
    const uint32_t packet = bh_get_common_arg_u32(4), table = bh_get_common_arg_u32(5);
    const uint32_t go = bh_semaphore_addr(NN_FLAGS), done = bh_semaphore_addr(NN_FLAGS + 1);
    const uint32_t self = bh_me(), room = bh_cb_write_ptr(NN_CB), out = table + 4 * NN_AT;
    const uint32_t cores = bh_mcast_count(first, last);

    if (self == root) {
        const uint32_t dests = cores - NN_INSIDE;
        const uint32_t flag = bh_semaphore_addr(NN_FLAGS + 2);
        for (uint32_t r = 1; r <= NN_ROUNDS; ++r) {
            for (uint32_t at = 0; at < bytes; at += packet) {
                bh_l1(room + at)[0] = r;
                bh_l1(room + at + packet - 4)[0] = r + at;
            }
            *bh_l1(flag) = r;
            bh_settle(flag);
            const uint32_t start = bh_clock();
            for (uint32_t at = 0; at < bytes; at += packet) {
                bh_mcast_write(room + at, bh_mcast_over(first, last, room + at), packet, dests);
            }
            bh_noc_writes_flushed();
            const uint32_t sent = bh_clock();
            bh_mcast_flag(flag, bh_mcast_over(first, last, go), dests);
            bh_until(done, r * dests);
            const uint32_t end = bh_clock();
            bh_l1(out)[2 * r - 2] = sent - start;
            bh_l1(out)[2 * r - 1] = end - start;
            bh_noc_write_barrier();
        }
    } else {
        uint32_t errors = 0;
        for (uint32_t r = 1; r <= NN_ROUNDS; ++r) {
            bh_until(go, r);
            for (uint32_t at = 0; at < bytes; at += packet) {
                errors += (bh_l1(room + at)[0] != r) || (bh_l1(room + at + packet - 4)[0] != r + at);
            }
            bh_raise(root, done, 1);
        }
        bh_l1(out)[0] = errors;
        bh_noc_atomic_barrier();
    }
}

#elif NN_KIND == 1
void nn_bench_io_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t root = bh_get_common_arg_u32(0), first = bh_get_common_arg_u32(1);
    const uint32_t last = bh_get_common_arg_u32(2), bytes = bh_get_common_arg_u32(3);
    const uint32_t piece = bh_get_common_arg_u32(4), table = bh_get_common_arg_u32(5);
    const uint32_t sources = bh_get_common_arg_u32(6);
    const uint32_t go = bh_semaphore_addr(0), done = bh_semaphore_addr(1), flag = bh_semaphore_addr(2);
    const uint32_t self = bh_me(), room = bh_cb_write_ptr(NN_CB), out = table + 4 * NN_AT;
    const uint32_t cores = bh_mcast_count(first, last), pieces = bytes / piece;
    uint64_t from[NN_SOURCES];
    for (uint32_t s = 0; s < sources; ++s) from[s] = bh_core_addr(s, room);

    for (uint32_t r = 1; r <= NN_ROUNDS; ++r) {
        const uint32_t start = bh_clock();
        if (self == root) {
            *bh_l1(flag) = r;
            bh_settle(flag);
            bh_mcast_flag(flag, bh_mcast_over(first, last, go), cores - 1);
        } else {
            bh_until(go, r);
        }
        uint32_t s = self % sources;
        for (uint32_t p = 0; p < pieces; ++p) {
            bh_noc_async_read(from[s] + (p / sources) * piece, room + NN_OFFSET + p * piece, piece);
            if (++s == sources) s = 0;
        }
        bh_noc_read_barrier();
        if (self == root) {
            bh_until(done, r * (cores - 1));
            bh_l1(out)[r - 1] = bh_clock() - start;
            bh_noc_write_barrier();
        } else {
            bh_raise(root, done, 1);
        }
    }
    bh_noc_atomic_barrier();
}

#elif NN_KIND == 2
void nn_bench_io_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t root = bh_get_common_arg_u32(0), last = bh_get_common_arg_u32(1);
    const uint32_t buffer = bh_get_common_arg_u32(2), size = bh_get_common_arg_u32(3);
    const uint32_t runs = bh_get_common_arg_u32(4), run = bh_get_common_arg_u32(5);
    const uint32_t stride = bh_get_common_arg_u32(6), table = bh_get_common_arg_u32(7);
    const uint32_t halves = bh_get_common_arg_u32(8), window = bh_get_common_arg_u32(9);
    const uint32_t ahead = bh_get_common_arg_u32(10), apart = bh_get_common_arg_u32(11);
    const uint32_t noc = bh_noc_index(), self = bh_me(), cores = last + 1;
    const uint32_t go = bh_semaphore_addr(0), done = bh_semaphore_addr(1), flag = bh_semaphore_addr(2);
    const uint32_t room = bh_cb_write_ptr(noc), out = table + 4 * NN_AT;
    const uint32_t bytes = halves ? size / 2 : size, offset = halves * noc * bytes;
    const bh_dram_accessor_t mem = bh_dram_init(buffer + offset, size);

    for (uint32_t r = 1; r <= NN_ROUNDS; ++r) {
        const uint32_t start = bh_clock();
        if (self == root && noc == 0) {
            *bh_l1(flag) = r;
            bh_settle(flag);
            bh_mcast_flag(flag, bh_mcast_over(0, last, go), cores - 1);
        } else {
            bh_until(self == root ? flag : go, r);
        }
        uint32_t line = self * apart, id = 1, in = 0, slot = 0, open = 0, old = 1, turn = 0;
        bh_noc_read_set_trid(id);
        for (uint32_t k = 0; k < runs; ++k, line += stride, turn ^= (run % 2 == 0)) {
            for (uint32_t j = 0; j < run; ++j, turn ^= 1) {
                if (!halves && turn != noc) continue;
                bh_noc_async_read(bh_dram_noc_addr(&mem, line + j, 0), room + slot * bytes, bytes);
                ++slot;
                if (++in == window) {
                    in = 0;
                    if (++open == ahead) {
                        bh_noc_read_barrier_trid(old);
                        old = old == ahead ? 1 : old + 1;
                        --open;
                    }
                    id = id == ahead ? 1 : id + 1;
                    if (slot == window * ahead) slot = 0;
                    bh_noc_read_set_trid(id);
                }
            }
        }
        for (uint32_t i = 1; i <= ahead; ++i) bh_noc_read_barrier_trid(i);
        if (self == root && noc == 0) {
            bh_until(done, r * (2 * cores - 1));
            bh_l1(out)[r - 1] = bh_clock() - start;
            bh_noc_write_barrier();
        } else {
            bh_raise(root, done, 1);
        }
    }
    bh_noc_read_set_trid(0);
    bh_noc_atomic_barrier();
}

#elif NN_KIND == 3
void nn_bench_io_main(uint32_t risc) {
    bh_mover_init(risc);
    const bh_dram_accessor_t mem = bh_dram_init(bh_get_common_arg_u32(0), 128);
    const uint32_t table = bh_get_common_arg_u32(1);
    const uint32_t room = (bh_cb_write_ptr(NN_CB) + 63) & ~63u;
    volatile uint8_t *want = (volatile uint8_t *)(uintptr_t)room;
    volatile uint8_t *from = want + 128, *got = want + 256;
    const uint64_t there = bh_dram_noc_addr(&mem, bh_me(), 0);
    static const uint32_t sizes[7] = {1, 2, 4, 8, 16, 32, 64};

    for (uint32_t i = 0; i < 128; ++i) want[i] = 0xA5u;
    bh_settle(room + 124);
    bh_noc_async_write(room, there, 128);
    bh_noc_write_barrier();
    uint32_t seed = 1, writes = 0;
    for (uint32_t s = 0; s < 7; ++s) {
        uint32_t wrong = 0;
        for (uint32_t at = 0; at + sizes[s] <= 128; ++at) {
            if ((at % sizes[s]) && sizes[s] > 2) continue;
            for (uint32_t i = 0; i < 128; ++i) from[i] = (uint8_t)(seed = seed * 197 + 13);
            for (uint32_t i = 0; i < sizes[s]; ++i) want[at + i] = from[at + i];
            bh_noc_async_write(room + 128 + at, there + at, sizes[s]);
            bh_noc_write_barrier();
            bh_noc_async_read(there, room + 256, 128);
            bh_noc_read_barrier();
            bool same = true;
            for (uint32_t i = 0; i < 128; ++i) same = same && (got[i] == want[i]);
            wrong += !same;
            ++writes;
        }
        bh_l1(table)[s] = wrong;
    }
    bh_l1(table)[7] = writes;
}

#elif NN_KIND == 5
void nn_bench_io_main(uint32_t risc) {
    bh_mover_init(risc);
    bh_l1(bh_get_common_arg_u32(0))[0] = bh_clock();
}

#elif NN_KIND == 6
void nn_bench_io_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t wait = bh_get_common_arg_u32(0);
    for (const uint32_t start = bh_clock(); bh_clock() - start < wait;) {}
}

#elif NN_KIND == 7
// Tests whether a semaphore flag overtakes data writes across L1's four 16-byte columns.
enum { B7_BYTES = 0, B7_PACKET, B7_HOW, B7_LOAD, B7_TABLE };
enum { B7_ANSWERED = 1, B7_AHEAD = 2 };
enum { B7_EARLY = 0, B7_WRONG, B7_NEVER, B7_LONGEST, B7_CLOCKS, B7_COLUMNS = 16, B7_BANK = 126, B7_ORDER };
enum { B7_BEGIN = 1u << 30, B7_STOP = 1u << 31, B7_DONE = 4, B7_SAID = 5, B7_LAST = 109 };

BH_INLINE uint32_t b7_line(uint32_t addr) { return (addr + 63) & ~63u; }
BH_INLINE uint32_t b7_value(uint32_t round, uint32_t i) { return (round % 4) << 24 | i; }

void nn_bench_io_main(uint32_t risc) {
    bh_mover_init(risc);
    const uint32_t self = bh_me(), bytes = bh_get_common_arg_u32(B7_BYTES);
    const uint32_t packet = bh_get_common_arg_u32(B7_PACKET), how = bh_get_common_arg_u32(B7_HOW);
    const uint32_t room = b7_line(bh_cb_write_ptr(0));
    BH_L1_PTR out = bh_l1(bh_get_common_arg_u32(B7_TABLE));

    if (NN_PAIRS ? (self / NN_WIDE) % 2 == 0 : self == 0) {
        out[B7_ORDER] = B7_STOP;
        const uint32_t others = NN_PAIRS ? 1u : bh_mcast_count(0, B7_LAST) - 1;
        const uint32_t source = b7_line(bh_cb_write_ptr(1)), word = bh_semaphore_addr(B7_SAID);
        const uint64_t there = NN_PAIRS ? bh_core_addr(self + NN_WIDE, 0) : bh_mcast_over(0, B7_LAST, 0);
        const uint32_t answers = bh_semaphore_addr(B7_DONE);
        for (uint32_t v = 0; v < 4; ++v)
            for (uint32_t i = 0; i < bytes / 4; ++i) bh_l1(source + v * bytes)[i] = b7_value(v, i);
        bh_settle(source + 4 * bytes - 4);
        bh_until(answers, others);
        uint64_t clocks = 0;
        for (uint32_t r = 1; r <= NN_ROUNDS; ++r) {
            for (const uint32_t start = bh_clock(); bh_clock() - start < (37 * r & 127);) {}
            const uint32_t from = source + (r % 4) * bytes, flag = bh_semaphore_addr(r % 4);
            const uint32_t next = (r + 3) / 4, first = how == B7_AHEAD ? bytes - packet : bytes;
            *bh_l1(word) = next;
            bh_settle(word);
            const uint32_t start = bh_clock();
            for (uint32_t at = 0; at < first; at += packet) {
                if (NN_PAIRS) bh_noc_async_write(from + at, there + room + at, packet);
                else bh_mcast_write(from + at, there + room + at, packet, others);
            }
            if (how == B7_ANSWERED) {
                if (NN_PAIRS) bh_tell(self + NN_WIDE, flag, 1);
                else bh_tell_all(0, B7_LAST, flag, next, others);
            } else {
                bh_noc_writes_flushed();
                if (NN_PAIRS) bh_noc_semaphore_inc(there + flag, 1);
                else bh_mcast_flag(word, there + flag, others);
            }
            for (uint32_t at = first; at < bytes; at += packet) {
                if (NN_PAIRS) bh_noc_async_write(from + at, there + room + at, packet);
                else bh_mcast_write(from + at, there + room + at, packet, others);
            }
            bh_until(answers, (r + 1) * others);
            clocks += bh_clock() - start;
            bh_noc_write_barrier();
        }
        out[B7_CLOCKS] = (uint32_t)clocks;
        out[B7_CLOCKS + 1] = (uint32_t)(clocks >> 32);
        bh_noc_atomic_barrier();
        return;
    }

    const uint32_t sender = NN_PAIRS ? self - NN_WIDE : 0;
    BH_L1_PTR data = bh_l1(room);
    BH_L1_PTR end = data + bytes / 4 - 16;
    for (uint32_t i = 0; i < bytes / 4; ++i) data[i] = b7_value(0, i);
    bh_settle(room + bytes - 4);
    out[B7_BANK] = b7_line(bh_cb_write_ptr(2));
    out[B7_ORDER] = B7_BEGIN | bh_get_common_arg_u32(B7_LOAD);
    bh_raise(sender, bh_semaphore_addr(B7_DONE), 1);

    uint32_t early = 0, wrong = 0, never = 0, longest = 0;
    for (uint32_t r = 1; r <= NN_ROUNDS; ++r) {
        const uint32_t turn = (r / 4) % 4, next = (r + 3) / 4;
        BH_L1_PTR flag = bh_l1(bh_semaphore_addr(r % 4));
        BH_L1_PTR p0 = end + 4 * turn;
        BH_L1_PTR p1 = end + 4 * ((turn + 1) % 4);
        BH_L1_PTR p2 = end + 4 * ((turn + 2) % 4);
        BH_L1_PTR p3 = end + 4 * ((turn + 3) % 4);
        const uint32_t f0 = b7_value(r, (uint32_t)(p0 - data));
        const uint32_t f1 = b7_value(r, (uint32_t)(p1 - data));
        const uint32_t f2 = b7_value(r, (uint32_t)(p2 - data));
        const uint32_t f3 = b7_value(r, (uint32_t)(p3 - data));
        uint32_t now, a, b, c, d;
        do {
            bh_invalidate_l1();
            now = *flag, a = *p0, b = *p1, c = *p2, d = *p3;
        } while (now != next);
        const uint32_t start = bh_clock();
        if ((a - f0) | (b - f1) | (c - f2) | (d - f3)) {
            const uint32_t seen[4] = {a, b, c, d};
            uint32_t took;
            do {
                bh_invalidate_l1();
                a = *p0, b = *p1, c = *p2, d = *p3;
                took = bh_clock() - start;
            } while (((a - f0) | (b - f1) | (c - f2) | (d - f3)) && took < (1u << 20));
            ++early;
            never += took >= (1u << 20);
            if (took > longest) longest = took;
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t column = (turn + i) % 4;
                if (seen[i] == b7_value(r, (uint32_t)(end + 4 * column - data))) continue;
                wrong += seen[i] != b7_value(r - 1, (uint32_t)(end + 4 * column - data));
                ++out[B7_COLUMNS + (bh_semaphore_addr(r % 4) / 16) % 4 * 4 + column];
            }
        }
        if (r % 4096 == 0 || r == NN_ROUNDS) {
            for (uint32_t i = 0; i < bytes / 4; ++i) wrong += data[i] != b7_value(r, i);
        }
        bh_raise(sender, bh_semaphore_addr(B7_DONE), 1);
    }
    out[B7_EARLY] = early;
    out[B7_WRONG] = wrong;
    out[B7_NEVER] = never;
    out[B7_LONGEST] = longest;
    out[B7_ORDER] = B7_STOP;
    bh_noc_atomic_barrier();
}

#else
void nn_bench_io_main(uint32_t risc) { (void)risc; }
#endif

// ---- Compute benchmarks ----
#if NN_KIND == 7
static uint32_t b7_order(void) {
    if (bh_is_unpack()) {
        BH_L1_PTR table = bh_l1(bh_get_common_arg_u32(0));
        uint32_t now;
        do {
            bh_invalidate_l1();
            now = table[B7_ORDER];
        } while (!now);
        bh_reg_write(BH_TENSIX_MAILBOX(2), now);
        bh_reg_write(BH_TENSIX_MAILBOX(3), now);
        return now;
    }
    return bh_reg_read(BH_TENSIX_MAILBOX(1));
}

void nn_bench_compute_main(uint32_t risc) {
    bh_compute_init(risc);
    bh_compute_hw_startup(4, 3, 5);
    if (bh_is_math()) {
        bh_addr_mod(0, 0, 0, 0);
        bh_addr_mod(1, 16, 16, 16);
    }
    for (uint32_t now; (now = b7_order()) != B7_STOP;) {
        if (now & 1u) {
            for (uint32_t k = 0; k < 16; ++k) {
                bh_tile_regs_acquire();
                for (uint32_t i = 0; i < 4; ++i) {
                    if (bh_is_unpack()) {
                        bh_tt(BH_TT_ZERO_ZW(BH_ADC_UNPACK_A | BH_ADC_UNPACK_B, 0xF));
                        bh_unpack_context_wait();
                        bh_cfg_write(BH_CFG_UNP_A_BASE + bh_unpack_context, bh_unpack_addr(4, i));
                        bh_cfg_write(BH_CFG_UNP_B_BASE + bh_unpack_context, bh_unpack_addr(3, i));
                        bh_unpack_context_go();
                        bh_tt(BH_TT_UNPACR(0, 0, BH_UNPACR_TILE));
                        bh_tt(BH_TT_UNPACR(1, 0, BH_UNPACR_TILE));
                        bh_unpack_context_next();
                    }
                    if (bh_is_math()) {
                        bh_math_dst(i);
                        for (uint32_t r = 0; r < 4; ++r) bh_tt(BH_TT(BH_OPC_ELWADD, 1u << 14));
                        bh_tt(BH_TT_SETRWC(3, 0, 0, BH_RWC_ALL));
                    }
                }
                bh_tile_regs_commit();
                bh_tile_regs_wait();
                for (uint32_t i = 0; i < 4; ++i) bh_pack_tile_at(i, 5, i);
                bh_tile_regs_release();
            }
        }
        if (now & 2u) {
            BH_L1_PTR table = bh_l1(bh_get_common_arg_u32(0));
            BH_L1_PTR bank = bh_l1(table[B7_BANK]) + 4 * ((bh_clock() / 1024) % 16);
            const uint32_t tid = bh_risc_id() - BH_RISC_UNPACK;
            for (uint32_t i = 0; i < 64; ++i) bank[64 * i + tid] = i;
        }
    }
}

#elif NN_KIND == 8
void nn_bench_compute_main(uint32_t risc) {
    bh_compute_init(risc);
    enum { COLS = 6 };
    BH_L1_PTR table = bh_l1(bh_get_common_arg_u32(0));
    const uint32_t sums = bh_get_common_arg_u32(1);
    const uint32_t period = bh_get_common_arg_u32(2);
    const uint32_t begin = bh_clock();
    bh_compute_hw_startup(1, 0, 2);
    bh_matmul_init(0, 1, 0, COLS, 1, NN_DEEP);
    if (bh_is_math()) table[0] = 0;
    for (uint32_t i = 0, due = 0; i < sums; ++i) {
        bh_tile_regs_acquire();
        if (bh_is_math()) {
            bh_invalidate_l1();
            if (*bh_l1(BH_L1_THROTTLE_ADDR) & 1u) table[0] = i + 1;
        }
        for (uint32_t k = 0; k < 8; ++k) {
            bh_matmul_block(0, 1, 0, 0, 0, COLS, 1, NN_DEEP);
            if (bh_is_math()) {
                for (due += period; (int32_t)(bh_clock() - begin - due) < 0;) {}
            }
        }
        bh_tile_regs_commit();
        bh_tile_regs_wait();
        for (uint32_t t = 0; t < COLS; ++t) bh_pack_tile_at(t, 2, t);
        bh_tile_regs_release();
    }
}

#else
void nn_bench_compute_main(uint32_t risc) { (void)risc; }
#endif
