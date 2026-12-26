#include "rapidtt_c.h"

#include <errno.h>
#include <stdatomic.h>

// Mesh row of this host; only a TT-Metal build has a hook that reads it back.
static atomic_int row, cards, asked;

void rapid_prefetch_here(int rank, int count) {
    atomic_store_explicit(&row, rank, memory_order_relaxed);
    atomic_store_explicit(&cards, count, memory_order_release);
}

int rapid_prefetch_asked(void) {
    return atomic_load_explicit(&asked, memory_order_relaxed);
}

int rapid_pair_context(int r, int in, int out) {
    (void)r;
    (void)in;
    (void)out;
    return -ENOSYS;
}
