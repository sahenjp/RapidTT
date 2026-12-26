// Packets to other cards through the Ethernet routers (EDM), for BRISC and NCRISC.
//
// This is the worker's side of the EDM protocol. The routers themselves are firmware on the Ethernet
// cores, which has to run already. A connection belongs to one worker at a time.
//
// A packet is a header and its payload in one slot of the router's buffer. Words of the header:
//   0..9  the command for the NOC of the receiving card
//   10    payload bytes | command type << 16
//   11..  the route. Headers of 48 bytes (1D fabric) hold one word, which the calls below fill in.
//         In larger ones (2D fabric) whoever prepares the header writes these words, once.
#ifndef BH_FABRIC_H
#define BH_FABRIC_H

#include "bh_noc.h"

#ifndef BH_FABRIC_HEADER_BYTES
#define BH_FABRIC_HEADER_BYTES 48
#endif
_Static_assert(BH_FABRIC_HEADER_BYTES >= 48 && BH_FABRIC_HEADER_BYTES % 16 == 0, "header size");

// Routers write on this NOC: a GDDR address for another card is that of bh_dram_noc_addr_on() with it.
#define BH_FABRIC_ROUTER_NOC 1

#define BH_FABRIC_CMD_WRITE 0
#define BH_FABRIC_CMD_ATOMIC_INC 2
#define BH_FABRIC_CMD_WRITE_ATOMIC_INC 3

// Offsets in the worker information of a sender channel.
#define BH_EDM_INFO_CREDIT_ADDR 0
#define BH_EDM_INFO_TEARDOWN_ADDR 16
#define BH_EDM_INFO_WORKER_XY 32
#define BH_EDM_INFO_READ_COUNTER 48
#define BH_EDM_OPEN 1
#define BH_EDM_CLOSE 2

typedef struct {
    // The router's sender channel, from the host
    uint32_t router_x, router_y;
    uint32_t buffer;        // Its slots in the router's L1
    uint32_t num_slots;
    uint32_t slot_bytes;    // Header and payload
    uint32_t handshake;     // Address of the connection state
    uint32_t info;          // Address of the worker information
    uint32_t cursor;        // Address of {packets, slot} between two connections
    uint32_t credit_stream; // Stream register that counts free slots
    // L1 of this core, each 16 bytes on a multiple of 16. The router writes the first two.
    uint32_t read_counter;
    uint32_t teardown;
    uint32_t scratch;
    uint32_t header;        // BH_FABRIC_HEADER_BYTES
    // State
    uint32_t packets, slot;
} bh_fabric_conn_t;

BH_INLINE uint64_t bh_fabric_router_addr(const bh_fabric_conn_t *c, uint32_t address) {
    return bh_noc_addr(c->router_x, c->router_y, address);
}

// The route to the card `hops` links away, 1..16. Two bits per hop: 2 passes on, 1 writes.
BH_INLINE uint32_t bh_fabric_route(uint32_t hops) { return 0x6AAAAAAAu >> 2 * (16 - hops); }
// To the `range` cards from `start` hops away on. 3 writes and passes on.
BH_INLINE uint32_t bh_fabric_route_mcast(uint32_t start, uint32_t range) {
    uint32_t route = bh_fabric_route(start + range - 1);
    for (uint32_t hop = start; hop < start + range - 1; ++hop) route |= 3u << 2 * (hop - 1);
    return route;
}

BH_NOINLINE void bh_fabric_open(bh_fabric_conn_t *c) {
    *bh_l1(c->teardown) = 0;
    bh_settle(c->teardown);
    bh_noc_async_read(bh_fabric_router_addr(c, c->cursor), c->scratch, 16);
    bh_noc_async_read(bh_fabric_router_addr(c, c->info + BH_EDM_INFO_READ_COUNTER), c->read_counter, 4);
    bh_noc_async_write_inline_dw(bh_fabric_router_addr(c, c->info + BH_EDM_INFO_CREDIT_ADDR), c->read_counter);
    bh_noc_async_write_inline_dw(bh_fabric_router_addr(c, c->info + BH_EDM_INFO_TEARDOWN_ADDR), c->teardown);
    const uint32_t me = bh_reg_read(BH_NOC_REG(bh_noc_index(), 0, BH_NOC_CFG_ID_LOGICAL));
    bh_noc_async_write_inline_dw(bh_fabric_router_addr(c, c->info + BH_EDM_INFO_WORKER_XY),
                                 (me >> BH_NOC_COORD_BITS & 63) << 16 | (me & 63));
    bh_noc_read_barrier();
    c->packets = bh_l1(c->scratch)[0];
    c->slot = bh_l1(c->scratch)[1];
    // The router uses the addresses as soon as it sees the handshake.
    bh_noc_write_barrier();
    bh_noc_async_write_inline_dw(bh_fabric_router_addr(c, c->handshake), BH_EDM_OPEN);
}

BH_NOINLINE void bh_fabric_close(bh_fabric_conn_t *c) {
    bh_noc_async_write_inline_dw(bh_fabric_router_addr(c, c->cursor), c->packets);
    bh_noc_async_write_inline_dw(bh_fabric_router_addr(c, c->cursor + 4), c->slot);
    bh_noc_write_barrier();
    bh_noc_async_write_inline_dw(bh_fabric_router_addr(c, c->handshake), BH_EDM_CLOSE);
    bh_noc_write_barrier();
    bh_noc_semaphore_wait(bh_l1(c->teardown), 1);
}

BH_INLINE uint32_t bh_fabric_free_slots(const bh_fabric_conn_t *c) {
    bh_invalidate_l1();
    const uint32_t used = c->packets - *bh_l1(c->read_counter);
    return used >= c->num_slots ? 0 : c->num_slots - used;
}

// The words of the command are in the header already.
BH_NOINLINE void bh_fabric_send(bh_fabric_conn_t *c, uint32_t route, uint32_t command, uint32_t source,
                                uint32_t bytes) {
    BH_L1_PTR header = bh_l1(c->header);
    header[10] = bytes | command << 16;
    if (BH_FABRIC_HEADER_BYTES == 48) header[11] = route;
    while (!bh_fabric_free_slots(c)) {}
    bh_settle(c->header + (BH_FABRIC_HEADER_BYTES == 48 ? 44 : 40));
    const uint64_t slot = bh_fabric_router_addr(c, c->buffer + c->slot * c->slot_bytes);
    bh_noc_async_write(source, slot + BH_FABRIC_HEADER_BYTES, bytes);
    bh_noc_async_write(c->header, slot, BH_FABRIC_HEADER_BYTES);
    // One slot less
    bh_noc_async_write_inline_dw(
        bh_fabric_router_addr(c, BH_STREAM_REG(c->credit_stream, BH_STREAM_SPACE_UPDATE)),
        0u - (1u << BH_STREAM_SPACE_INC_SHIFT));
    ++c->packets;
    if (++c->slot == c->num_slots) c->slot = 0;
}

BH_INLINE void bh_fabric_header_addr(BH_L1_PTR words, uint64_t address) {
    words[0] = (uint32_t)address;
    words[1] = (uint32_t)(address >> 32);
}

// Writes to `destination`, an address for the router's NOC on the receiving card. The source has to stay
// until bh_noc_writes_flushed().
BH_NOINLINE void bh_fabric_write_async(bh_fabric_conn_t *c, uint32_t route, uint32_t source, uint64_t destination,
                                       uint32_t bytes) {
    const uint32_t most = c->slot_bytes - BH_FABRIC_HEADER_BYTES;
    while (bytes) {
        const uint32_t now = bytes < most ? bytes : most;
        bh_noc_writes_flushed();  // The last packet's header has left.
        bh_fabric_header_addr(bh_l1(c->header), destination);
        bh_fabric_send(c, route, BH_FABRIC_CMD_WRITE, source, now);
        source += now, destination += now, bytes -= now;
    }
}

// Counts up a semaphore on the receiving card once all writes of earlier packets have landed there.
BH_NOINLINE void bh_fabric_atomic_inc_async(bh_fabric_conn_t *c, uint32_t route, uint64_t semaphore, uint32_t by) {
    BH_L1_PTR header = bh_l1(c->header);
    bh_noc_writes_flushed();
    bh_fabric_header_addr(header, semaphore);
    header[2] = by;
    header[3] = 1;
    bh_fabric_send(c, route, BH_FABRIC_CMD_ATOMIC_INC, 0, 0);
}

// One packet that writes and then counts up a semaphore on the same card.
BH_NOINLINE void bh_fabric_write_inc_async(bh_fabric_conn_t *c, uint32_t route, uint32_t source, uint64_t destination,
                                           uint32_t bytes, uint64_t semaphore, uint32_t by) {
    BH_L1_PTR header = bh_l1(c->header);
    bh_noc_writes_flushed();
    bh_fabric_header_addr(header, destination);
    bh_fabric_header_addr(header + 2, semaphore);
    header[4] = by;
    header[5] = 1;
    bh_fabric_send(c, route, BH_FABRIC_CMD_WRITE_ATOMIC_INC, source, bytes);
}

// The same write on `range` cards in a line, the first of them `start` hops away. 1D fabric only.
BH_INLINE void bh_fabric_mcast_async(bh_fabric_conn_t *c, uint32_t start, uint32_t range, uint32_t source,
                                     uint64_t destination, uint32_t bytes) {
    bh_fabric_write_async(c, bh_fabric_route_mcast(start, range), source, destination, bytes);
}

#endif
