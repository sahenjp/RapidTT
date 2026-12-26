// Data movement: moves and pages between buffers, host parcels and the vault, lines and pieces, and the feeders of
// weight rings. Condensed port of nn_moves, nn_page*, nn_parcel, nn_pieces, nn_lines, nn_push*, nn_ring*, nn_vault.
// All of these run on BRISC (NOC 0).
#include "bh_ring.h"

enum { MOVE_WORDS = 16, MOVE_BYTES = 64, MAIL_LINE = 64, MAIL_AT_WORD = 5 };

static uint64_t host_at(uint32_t pcie_xy, uint32_t lo, uint32_t hi, uint64_t offset) {
    return (uint64_t)pcie_xy << BH_NOC_COORD_SHIFT | (((uint64_t)hi << 32 | lo) + offset);
}
BH_INLINE bool mover_start(uint32_t risc) {
    bh_mover_init(risc);
    return risc == BH_RISC_BRISC;
}

// ---- Parts of pages between buffers ----
// A move: {from, to, bytes, first page there, first page here, pages, page bytes there, page bytes here}.
enum { V_TABLE, V_MOVES, V_ROOM, V_CORES };

void nn_moves_main(uint32_t risc) {
    if (!mover_start(risc)) return;
    const bh_dram_accessor_t table = bh_dram_init(bh_get_common_arg_u32(V_TABLE), MOVE_BYTES);
    const uint32_t room = bh_cb_write_ptr(0), data = room + MOVE_BYTES, space = bh_get_common_arg_u32(V_ROOM),
                   cores = bh_get_common_arg_u32(V_CORES);
    for (uint32_t m = 0; m < bh_get_common_arg_u32(V_MOVES); ++m) {
        bh_dram_read_page(&table, m, room);
        bh_noc_read_barrier();
        BH_L1_PTR w = bh_l1(room);
        const uint32_t from = w[0], to = w[1], size = w[2], there = w[3], here = w[4], pages = w[5];
        const bh_dram_accessor_t src = bh_dram_init(from, w[6]), dst = bh_dram_init(to, w[7]);
        const uint32_t together = space / size;
        if (!together) return;
        for (uint32_t i = bh_me(); i < pages; i += together * cores) {
            for (uint32_t k = 0, p = i; k < together && p < pages; ++k, p += cores)
                bh_noc_async_read(bh_dram_noc_addr(&src, there + p, 0), data + k * size, size);
            bh_noc_read_barrier();
            for (uint32_t k = 0, p = i; k < together && p < pages; ++k, p += cores)
                bh_noc_async_write(data + k * size, bh_dram_noc_addr(&dst, here + p, 0), size);
            bh_noc_write_barrier();
        }
    }
}

// ---- A range of pages to the same places of another buffer ----
enum { PG_FROM, PG_TO, PG_PAGE, PG_TOGETHER };

void nn_pages_main(uint32_t risc) {
    if (!mover_start(risc)) return;
    const uint32_t first = bh_get_arg_u32(0), end = bh_get_arg_u32(1), page = bh_get_common_arg_u32(PG_PAGE),
                   together = bh_get_common_arg_u32(PG_TOGETHER), room = bh_cb_write_ptr(0);
    const bh_dram_accessor_t src = bh_dram_init(bh_get_common_arg_u32(PG_FROM), page),
                             dst = bh_dram_init(bh_get_common_arg_u32(PG_TO), page);
    for (uint32_t i = first; i < end; i += together) {
        const uint32_t n = end - i < together ? end - i : together;
        for (uint32_t k = 0; k < n; ++k) bh_dram_read_page(&src, i + k, room + k * page);
        bh_noc_read_barrier();
        for (uint32_t k = 0; k < n; ++k) bh_dram_write_page(&dst, i + k, room + k * page);
        bh_noc_write_barrier();
    }
}

// ---- Parcel from host memory ----
// Waits for the number of this program's letter behind the parcel, spreads the pages, and returns the line.
enum { PA_PCIE, PA_HOST_LO, PA_HOST_HI, PA_NUMBER, PA_BUFFER, PA_PAGES, PA_PAGE, PA_TOGETHER };

void nn_parcel_main(uint32_t risc) {
    if (!mover_start(risc)) return;
    const uint32_t size = bh_get_common_arg_u32(PA_PAGE), pages = bh_get_common_arg_u32(PA_PAGES),
                   together = bh_get_common_arg_u32(PA_TOGETHER), room = bh_cb_write_ptr(0);
    const uint32_t line = room + together * size, number = *bh_l1(bh_get_common_arg_u32(PA_NUMBER));
    const uint64_t from = host_at(bh_get_common_arg_u32(PA_PCIE), bh_get_common_arg_u32(PA_HOST_LO),
                                  bh_get_common_arg_u32(PA_HOST_HI), 0);
    const bh_dram_accessor_t tensor = bh_dram_init(bh_get_common_arg_u32(PA_BUFFER), size);
    const uint32_t start = bh_clock();
    bool late = false;
    for (;;) {
        bh_noc_async_read(from + (uint64_t)pages * size, line, MAIL_LINE);
        bh_noc_read_barrier();
        if ((int32_t)(bh_l1(line)[MAIL_LINE / 4 - 1] - number) >= 0) break;
        late = true;
    }
    bh_l1(line)[0] = late ? bh_clock() - start : 0;  // The wait, in the receipt; its last word stays the number.
    bh_settle(line);
    for (uint32_t i = 0; i < pages; i += together) {
        const uint32_t n = pages - i < together ? pages - i : together;
        bh_noc_async_read(from + (uint64_t)i * size, room, n * size);
        bh_noc_read_barrier();
        for (uint32_t k = 0; k < n; ++k) bh_dram_write_page(&tensor, i + k, room + k * size);
        bh_noc_writes_flushed();
    }
    bh_noc_async_write(line, from + (uint64_t)pages * size + MAIL_LINE, MAIL_LINE);
    bh_noc_write_barrier();
}

// ---- 32 rows of a chunk become a line ----
enum { PI_LINE, PI_CHUNK, PI_PIECE, PI_EACH, PI_TILES };

void nn_pieces_main(uint32_t risc) {
    if (!mover_start(risc)) return;
    enum { TILE = 2048 };
    const uint32_t line = bh_get_common_arg_u32(PI_LINE), piece = bh_get_common_arg_u32(PI_PIECE),
                   each = bh_get_common_arg_u32(PI_EACH), tiles = bh_get_common_arg_u32(PI_TILES), me = bh_me();
    if (me * each >= tiles) return;
    const bh_dram_accessor_t chunk = bh_dram_init(bh_get_common_arg_u32(PI_CHUNK), TILE);
    for (uint32_t i = 0; i < each; ++i) {
        const uint32_t t = me * each + i, to = line + i * TILE;
        if (t < tiles) bh_dram_read_page(&chunk, piece * tiles + t, to);
        else
            for (uint32_t w = 0; w < TILE; w += 4) *bh_l1(to + w) = 0;  // Behind the end of a line are zeros.
    }
    bh_noc_read_barrier();
}

// ---- A line as 32x32 tiles in GDDR ----
enum { LI_LINE, LI_EACH, LI_TILES, LI_TENSOR, LI_ROWS };

void nn_lines_main(uint32_t risc) {
    if (!mover_start(risc)) return;
    enum { PAGE = 2048 };
    const uint32_t eight = bh_get_common_arg_u32(LI_ROWS) == 8;
    const uint32_t half = eight ? 256 : 1024, apart = eight ? 512 : 1024;  // Half a tile of the line; halves in GDDR
    const uint32_t line = bh_get_common_arg_u32(LI_LINE), each = bh_get_common_arg_u32(LI_EACH),
                   tiles = bh_get_common_arg_u32(LI_TILES), room = bh_cb_write_ptr(0), first = bh_me() * each;
    const bh_dram_accessor_t tensor = bh_dram_init(bh_get_common_arg_u32(LI_TENSOR), PAGE);
    for (uint32_t i = 0; i < PAGE; i += 4) *bh_l1(room + i) = 0;
    for (uint32_t t = first; t < first + each && t < tiles; ++t) {
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t from = line + (2 * (t - first) + h) * half, to = room + h * apart;
            for (uint32_t i = 0; i < half; i += 4) *bh_l1(to + i) = *bh_l1(from + i);
            bh_settle(to + half - 4);
        }
        bh_dram_write_page(&tensor, t, room);
        bh_noc_write_barrier();
    }
}

// ---- Tell weight senders which experts come ----
// The post lists the experts whose units are ready; all cores get the mask of units to expect.
enum { PU_TABLE, PU_LATE, PU_FLAG, PU_ROWS, PU_CORES, PU_LETTER_TO, PU_SENDERS };  // SENDERS: 16 words y << 16 | x
enum { LETTER_MOST = 16 };

void nn_push_main(uint32_t risc) {
    if (!mover_start(risc)) return;
    BH_L1_PTR table = bh_l1(bh_get_common_arg_u32(PU_TABLE));
    BH_L1_PTR late = bh_l1(bh_get_common_arg_u32(PU_LATE));
    const uint32_t flag = bh_get_common_arg_u32(PU_FLAG), rows = bh_get_common_arg_u32(PU_ROWS),
                   cores = bh_get_common_arg_u32(PU_CORES);
    const uint32_t count = table[0], here = count - table[3], post = table[2];
    BH_L1_PTR letter = bh_l1(bh_cb_write_ptr(31));
    uint32_t entries = 0, sides = 0, next = 0, bits[4] = {0, 0, 0, 0};
    for (uint32_t i = 0; i < count && next < cores && entries < LETTER_MOST; ++i) {
        BH_L1_PTR entry = table + 4 + i * (4 + rows);
        const uint32_t first = next, units = entry[2];
        if (!units) continue;  // The other card computes it.
        next += units;
        uint32_t address = entry[0];
        if (i >= here) {
            BH_L1_PTR note = late + 4 * (i - here);
            if (note[0] != post) continue;  // Not there yet; its cores read for themselves.
            address = note[1];
        }
        const uint32_t end = next < cores ? next : cores, n = end - first;
        BH_L1_PTR pair = letter + 4 + entries / 2 * 4;
        pair[0] = 1;
        pair[1 + entries % 2] = address;
        pair[3] = (entries % 2 ? pair[3] : 0) | (first | n << 8) << 16 * (entries % 2);
        ++entries;
        sides |= n > 1 ? 3 : 1u << (first % 2);
        for (uint32_t b = first; b < end && b < 128; ++b) bits[b / 32] |= 1u << b % 32;
    }
    if (sides == 3) {  // Each of the two senders of a bank has a core.
        letter[0] = 1;
        letter[1] = entries;
        letter[2] = bh_get_common_arg_u32(PU_LETTER_TO);
        letter[3] = flag;
        bh_settle(bh_cb_write_ptr(31) + 12);
        for (uint32_t k = 0; k < 16; ++k) {
            const uint32_t sender = bh_get_common_arg_u32(PU_SENDERS + k);
            bh_noc_async_write(bh_cb_write_ptr(31), bh_noc_addr(sender & 0xFFFF, sender >> 16, letter[2]),
                               16 * (1 + (entries + 1) / 2));
        }
        bh_noc_writes_flushed();
    }
    const uint32_t mask = flag + 16;
    for (uint32_t i = 0; i < 4; ++i) bh_l1(mask)[i] = sides == 3 ? bits[i] : 0;
    bh_settle(mask + 12);
    bh_mcast_write(mask, bh_mcast_over(0, cores - 1, mask), 16, cores - 1);
    bh_noc_write_barrier();
}

// ---- Weight ring feeder ----
// Feeds blocks from GDDR into the ring of one core, the sender side of bh_ring_blocks_t. Units are 16 bytes.
// The receiver adds room to the word at `granted` in this core's L1; `sent` counts what has gone, gaps included.
enum { RF_WEIGHTS, RF_BLOCK, RF_BLOCKS, RF_RING_BASE, RF_RING_BYTES, RF_GRANTED, RF_SENT_PAGE, RF_INITIAL };

void nn_ring_feed_main(uint32_t risc) {
    if (!mover_start(risc)) return;
    const uint32_t bytes = bh_get_common_arg_u32(RF_BLOCK), blocks = bh_get_common_arg_u32(RF_BLOCKS),
                   base = bh_get_common_arg_u32(RF_RING_BASE), all = bh_get_common_arg_u32(RF_RING_BYTES),
                   granted = bh_get_common_arg_u32(RF_GRANTED), initial = bh_get_common_arg_u32(RF_INITIAL);
    const uint32_t whole = all / bytes * bytes, gap = (all - whole) / 16, units = bytes / 16;
    const uint32_t target = bh_get_arg_u32(0), sent_at = bh_get_common_arg_u32(RF_SENT_PAGE);  // Receiver core; its word
    const uint32_t staging = bh_cb_write_ptr(0);
    const bh_dram_accessor_t weights = bh_dram_init(bh_get_common_arg_u32(RF_WEIGHTS), bytes);
    uint32_t at = 0, sent = 0;
    for (uint32_t i = 0; i < blocks; ++i) {
        const uint32_t cost = at + bytes == whole ? units + gap : units;
        while ((int32_t)(initial + *bh_l1(granted) - (sent + cost)) < 0) bh_invalidate_l1();
        bh_dram_read_page(&weights, i, staging);
        bh_noc_read_barrier();
        bh_noc_async_write(staging, bh_core_addr(target, base + at), bytes);
        at += bytes;
        if (at == whole) at = 0;
        sent += cost;
        bh_tell(target, sent_at, cost);  // The count must not overtake the block.
        bh_noc_atomic_barrier();
    }
}

// ---- Vault: planes in GDDR and host memory ----
// A move: {plane, part bytes, first page, pages, page bytes, host lo, host hi}.
enum { VA_TABLE, VA_MOVES, VA_ROOM, VA_PAGE, VA_CORES, VA_SAVE, VA_PCIE };

void nn_vault_main(uint32_t risc) {
    if (!mover_start(risc)) return;
    const uint32_t moves = bh_get_common_arg_u32(VA_MOVES), page = bh_get_common_arg_u32(VA_PAGE),
                   space = bh_get_common_arg_u32(VA_ROOM), cores = bh_get_common_arg_u32(VA_CORES);
    const uint32_t table = bh_cb_write_ptr(0), data = table + ((MOVE_WORDS * 4 * moves + page - 1) / page) * page;
    const bh_dram_accessor_t list = bh_dram_init(bh_get_common_arg_u32(VA_TABLE), page);
    for (uint32_t at = 0; at < MOVE_WORDS * 4 * moves; at += page) bh_dram_read_page(&list, at / page, table + at);
    bh_noc_read_barrier();
    uint32_t group = bh_me();  // The next group of this core, counted over all moves
    for (uint32_t m = 0; m < moves; ++m) {
        BH_L1_PTR w = bh_l1(table + MOVE_WORDS * 4 * m);
        const uint32_t size = w[1], first = w[2], pages = w[3], together = space / size;
        if (!together) return;
        const uint32_t groups = (pages + together - 1) / together;
        const bh_dram_accessor_t plane = bh_dram_init(w[0], w[4]);
        for (; group < groups; group += cores) {
            const uint32_t i = group * together, n = pages - i < together ? pages - i : together;
            const uint64_t host = host_at(bh_get_common_arg_u32(VA_PCIE), w[5], w[6], (uint64_t)i * size);
            if (bh_get_common_arg_u32(VA_SAVE)) {
                for (uint32_t k = 0; k < n; ++k)
                    bh_noc_async_read(bh_dram_noc_addr(&plane, first + i + k, 0), data + k * size, size);
                bh_noc_read_barrier();
                bh_noc_async_write(data, host, n * size);
            } else {
                bh_noc_async_read(host, data, n * size);
                bh_noc_read_barrier();
                for (uint32_t k = 0; k < n; ++k)
                    bh_noc_async_write(data + k * size, bh_dram_noc_addr(&plane, first + i + k, 0), size);
            }
            bh_noc_writes_flushed();  // The next group takes the same room.
        }
        group -= groups;
    }
    bh_noc_write_barrier();
}
