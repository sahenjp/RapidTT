#define _POSIX_C_SOURCE 200809L

#include "rapidtt_c.h"

#include <immintrin.h>
#include <stdatomic.h>
#include <time.h>

static double elapsed_seconds(struct timespec start) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)(now.tv_sec - start.tv_sec) +
           (double)(now.tv_nsec - start.tv_nsec) * 1e-9;
}

// Busy-wait on host mailbox words without sleeping until each reaches number.
int rapid_await(const uint32_t *const *words, int count, uint32_t number,
                double seconds) {
    if (count < 0 || (count > 0 && !words)) return -1;
    for (int i = 0; i < count; ++i) {
        if (!words[i]) return -1;
    }
    struct timespec start;
    clock_gettime(CLOCK_MONOTONIC, &start);
    for (int i = 0; i < count; ++i) {
        const _Atomic uint32_t *word = (const _Atomic uint32_t *)words[i];
        for (uint32_t n = 1;
             (int32_t)(atomic_load_explicit(word, memory_order_acquire) - number) < 0;
             ++n) {
            _mm_pause();
            if ((n % 1024u) == 0u && elapsed_seconds(start) > seconds) {
                return 1;
            }
        }
    }
    return 0;
}
