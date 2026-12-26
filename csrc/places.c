#include "rapidtt_c.h"

#include <immintrin.h>
#include <math.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define NONE (-1)
#define QUEUED 7  // Programs a core can know of besides the running one.
// Per-kernel run times are unknown; average over cases spanning 1.5 to 40 us.
#define CASES 8
#define TRIES 6000

// Dispatcher timings in us, fitted to long gaps between programs of 12 traced steps.
static const double tells = 2.4, sends = 1.13, per_byte = 2.3e-5;
static const double knows = .47, goes = .16, next_gap = .11;

typedef struct {
    int kernels;
    uint32_t rest, big;
    double send_cost;
} Program;

// What the dispatcher is told for one program.
typedef struct {
    int kernels, until;
} Sent;

typedef struct {
    int count, different;
    Program *programs;
    uint32_t *bytes;
    uint64_t *end_at;  // Scratch for different > 64.
    double *us;        // Transposed CASES columns: us[k * CASES + c], 32-byte aligned.
    double *ends;      // Shifted by +CASES: ends[-CASES..-1] == 0, ends[i*CASES+c] = end + knows.
    int *last;         // Scratch, one per kernel set.
    char *there;       // Scratch, one per kernel set.
} Steps;

static int max_int(int a, int b) { return a > b ? a : b; }

static uint32_t draw(uint32_t *state, uint32_t n) {
    *state = *state * 1664525u + 1013904223u;
    return (uint32_t)((uint64_t)*state * n >> 32);
}

// Evaluates all 8 timing cases simultaneously in AVX2 with exact IEEE-754 FP64 ordering.
static double late_mean(const Steps *steps, const Sent *sent) {
    const int count = steps->count;
    const Program *programs = steps->programs;
    const double *us = steps->us;
    double *ends = steps->ends;

    const double told0_s = tells + (sent[0].kernels ? programs[0].send_cost : 0.0);
    const double start0_s = told0_s + goes;
    const __m256d v_start0 = _mm256_set1_pd(start0_s);
    const __m256d v_knows = _mm256_set1_pd(knows);
    const __m256d v_tells = _mm256_set1_pd(tells);
    const __m256d v_goes = _mm256_set1_pd(goes);
    const __m256d v_next_gap = _mm256_set1_pd(next_gap);

    const double *u0 = us + (size_t)programs[0].kernels * CASES;
    __m256d end0 = _mm256_add_pd(v_start0, _mm256_load_pd(u0));
    __m256d end1 = _mm256_add_pd(v_start0, _mm256_load_pd(u0 + 4));
    _mm256_store_pd(ends, _mm256_add_pd(end0, v_knows));
    _mm256_store_pd(ends + 4, _mm256_add_pd(end1, v_knows));

    __m256d told0 = _mm256_set1_pd(told0_s);
    __m256d told1 = told0;
    __m256d all0 = _mm256_setzero_pd();
    __m256d all1 = all0;

    for (int i = 1; i < count; ++i) {
        // ends[-CASES..-1] is 0.0 so until == NONE (-1) loads 0 without a branch.
        const ptrdiff_t u_off = (ptrdiff_t)sent[i].until * CASES;
        const __m256d until0 = _mm256_load_pd(ends + u_off);
        const __m256d until1 = _mm256_load_pd(ends + u_off + 4);
        told0 = _mm256_max_pd(_mm256_add_pd(told0, v_tells), until0);
        told1 = _mm256_max_pd(_mm256_add_pd(told1, v_tells), until1);
        if (sent[i].kernels) {
            const __m256d v_sc = _mm256_set1_pd(programs[i].send_cost);
            told0 = _mm256_add_pd(told0, v_sc);
            told1 = _mm256_add_pd(told1, v_sc);
        }
        const __m256d start0 = _mm256_max_pd(_mm256_add_pd(end0, v_next_gap),
                                             _mm256_add_pd(told0, v_goes));
        const __m256d start1 = _mm256_max_pd(_mm256_add_pd(end1, v_next_gap),
                                             _mm256_add_pd(told1, v_goes));
        all0 = _mm256_add_pd(all0, _mm256_sub_pd(_mm256_sub_pd(start0, end0), v_next_gap));
        all1 = _mm256_add_pd(all1, _mm256_sub_pd(_mm256_sub_pd(start1, end1), v_next_gap));
        const double *ui = us + (size_t)programs[i].kernels * CASES;
        end0 = _mm256_add_pd(start0, _mm256_load_pd(ui));
        end1 = _mm256_add_pd(start1, _mm256_load_pd(ui + 4));
        _mm256_store_pd(ends + (size_t)i * CASES, _mm256_add_pd(end0, v_knows));
        _mm256_store_pd(ends + (size_t)i * CASES + 4, _mm256_add_pd(end1, v_knows));
    }

    _Alignas(32) double lanes[CASES];
    _mm256_store_pd(lanes, all0);
    _mm256_store_pd(lanes + 4, all1);
    double sum = 0.0;
    for (int c = 0; c < CASES; ++c) sum += lanes[c];
    return sum / CASES;
}

// Evaluates fixed offsets: a kernel set is resent after any overlapping set has run.
static double place(const Steps *steps, const uint32_t *at, Sent *sent, double *out_cost_bytes) {
    const int count = steps->count;
    const int different = steps->different;
    const Program *programs = steps->programs;
    const uint32_t *bytes = steps->bytes;
    int waited = NONE;
    double cost_bytes = 0.0;

    if (different <= 64) {
        uint64_t end_at[64];
        uint64_t overlap[64];
        int last[64];
        for (int k = 0; k < different; ++k) {
            end_at[k] = (uint64_t)at[k] + bytes[k];
            overlap[k] = 0;
            last[k] = NONE;
        }
        for (int a = 0; a < different; ++a) {
            const uint64_t a_at = at[a], a_end = end_at[a];
            for (int b = a + 1; b < different; ++b) {
                if (a_at < end_at[b] && at[b] < a_end) {
                    overlap[a] |= 1ULL << b;
                    overlap[b] |= 1ULL << a;
                }
            }
        }
        uint64_t there_mask = 0;
        for (int i = 0; i < count; ++i) {
            const int k = programs[i].kernels;
            const uint64_t k_bit = 1ULL << k;
            const int send = bytes[k] && !(there_mask & k_bit);
            int until = NONE;
            if (send) {
                uint64_t m = overlap[k];
                there_mask &= ~m;
                while (m) {
                    const int other = __builtin_ctzll(m);
                    m &= m - 1;
                    until = max_int(until, last[other]);
                }
                cost_bytes += (double)programs[i].big;
            }
            there_mask |= k_bit;
            last[k] = i;
            int big = until;
            if (i >= QUEUED) big = max_int(big, i - QUEUED);
            const int w = big > waited ? big : NONE;
            waited = max_int(waited, w);
            sent[i] = (Sent){send, w};
        }
    } else {
        uint64_t *end_at = steps->end_at;
        int *last = steps->last;
        char *there = steps->there;
        for (int k = 0; k < different; ++k) {
            end_at[k] = (uint64_t)at[k] + bytes[k];
            last[k] = NONE;
        }
        memset(there, 0, (size_t)different);
        for (int i = 0; i < count; ++i) {
            const int k = programs[i].kernels;
            const int send = bytes[k] && !there[k];
            int until = NONE;
            if (send) {
                const uint64_t k_at = at[k], k_end = end_at[k];
                for (int other = 0; other < different; ++other)
                    if (other != k && k_at < end_at[other] && at[other] < k_end) {
                        until = max_int(until, last[other]);
                        there[other] = 0;
                    }
                cost_bytes += (double)programs[i].big;
            }
            there[k] = 1;
            last[k] = i;
            int big = until;
            if (i >= QUEUED) big = max_int(big, i - QUEUED);
            const int w = big > waited ? big : NONE;
            waited = max_int(waited, w);
            sent[i] = (Sent){send, w};
        }
    }

    *out_cost_bytes = cost_bytes;
    return late_mean(steps, sent);
}

// The argument ring sits on top, one slot per queued program, so nobody waits for it.
// Returns -1 if the largest kernels do not fit below it.
static int64_t best(const Steps *steps, uint32_t size, int64_t *out) {
    const int count = steps->count, different = steps->different;
    const uint32_t *bytes = steps->bytes;
    uint32_t most = 0, largest = 0, next_at = 0;
    for (int i = 0; i < count; ++i)
        if (steps->programs[i].rest > most) most = steps->programs[i].rest;
    for (int k = 0; k < different; ++k)
        if (bytes[k] > largest) largest = bytes[k];
    const uint64_t ring = (uint64_t)(QUEUED + 1) * most;
    if (ring > size || largest > size - ring) return -1;
    const uint32_t top = (uint32_t)(size - ring);

    int64_t result = -1;
    uint32_t *at = calloc((size_t)different, sizeof *at);
    uint32_t *chosen = calloc((size_t)different, sizeof *chosen);
    Sent *sent = calloc((size_t)count, sizeof *sent);
    Sent *found = calloc((size_t)count, sizeof *found);
    if (!at || !chosen || !sent || !found) goto done;

    for (int k = 0; k < different; ++k) {
        at[k] = (uint64_t)next_at + bytes[k] > top ? 0 : next_at;
        next_at = at[k] + bytes[k];
    }
    double cost_bytes = 0.0;
    double found_late = place(steps, at, found, &cost_bytes);
    memcpy(chosen, at, (size_t)different * sizeof *at);
    double mine = found_late + 1e-6 * cost_bytes, least = mine;
    uint32_t state = 1;
    for (int t = 0; t < TRIES && different > 1; ++t) {
        const int k = (int)draw(&state, (uint32_t)different);
        const int other = (int)draw(&state, (uint32_t)different);
        const uint32_t old_k = at[k], old_other = at[other];
        if (draw(&state, 4) == 0) {
            at[k] = old_other;
            at[other] = old_k;
        } else if (k == other) {
            at[k] = draw(&state, 2) ? 0 : top - bytes[k];
        } else if (draw(&state, 2)) {
            const uint64_t end = (uint64_t)old_other + bytes[other];
            if (end > top) continue;
            at[k] = (uint32_t)end;
        } else {
            at[k] = old_other - (bytes[k] < old_other ? bytes[k] : old_other);
        }
        if ((uint64_t)at[k] + bytes[k] > top || (uint64_t)at[other] + bytes[other] > top) {
            at[k] = old_k;
            at[other] = old_other;
            continue;
        }
        const double late = place(steps, at, sent, &cost_bytes);
        const double c = late + 1e-6 * cost_bytes;
        const double warm = 4. * (1. - (double)t / TRIES) * (1. - (double)t / TRIES) + 1e-3;
        if (c > mine && draw(&state, 1 << 20) >= (1 << 20) * exp((mine - c) / warm)) {
            at[k] = old_k;
            at[other] = old_other;
            continue;
        }
        mine = c;
        if (c < least) {
            least = c;
            found_late = late;
            Sent *tmp = found;
            found = sent;
            sent = tmp;
            memcpy(chosen, at, (size_t)different * sizeof *at);
        }
    }
    for (int i = 0; i < count; ++i) {
        out[2 * (size_t)i] = (int64_t)top + (int64_t)(i % (QUEUED + 1)) * most;
        out[2 * (size_t)i + 1] =
            found[i].kernels ? (int64_t)chosen[steps->programs[i].kernels] : NONE;
    }
    result = (int64_t)(1e3 * found_late);

done:
    free(at);
    free(chosen);
    free(sent);
    free(found);
    return result;
}

static atomic_int wanted;

int rapid_kernel_places(int mode) {
    atomic_store(&wanted, mode != 0);
    return 0;  // No allocator hook in the C library, so no trace is ever re-placed.
}

int64_t rapid_kernel_places_try(int count, const int *kernels, const uint32_t *rest,
                                const uint32_t *big, uint32_t ring_size, int64_t *out) {
    if (count < 1 || !kernels || !rest || !big || !out) return -1;
    int different = 0;
    for (int i = 0; i < count; ++i) {
        if (kernels[i] < 0 || kernels[i] == INT32_MAX) return -1;
        different = max_int(different, kernels[i] + 1);
    }

    int64_t result = -1;
    double *ends_base = aligned_alloc(32, (size_t)(count + 1) * CASES * sizeof(double));
    Steps steps = {.count = count, .different = different};
    steps.programs = calloc((size_t)count, sizeof *steps.programs);
    steps.bytes = calloc((size_t)different, sizeof *steps.bytes);
    steps.end_at = different > 64 ? calloc((size_t)different, sizeof *steps.end_at) : NULL;
    steps.us = aligned_alloc(32, (size_t)different * CASES * sizeof *steps.us);
    steps.ends = ends_base ? ends_base + CASES : NULL;
    steps.last = different > 64 ? calloc((size_t)different, sizeof *steps.last) : NULL;
    steps.there = different > 64 ? calloc((size_t)different, sizeof *steps.there) : NULL;
    if (!steps.programs || !steps.bytes || !steps.us || !ends_base ||
        (different > 64 && (!steps.end_at || !steps.last || !steps.there)))
        goto done;

    memset(ends_base, 0, CASES * sizeof(double));
    for (int i = 0; i < count; ++i) {
        steps.programs[i] = (Program){kernels[i], rest[i], big[i],
                                      sends + per_byte * (double)big[i]};
        steps.bytes[kernels[i]] = big[i];
    }
    uint32_t state = 1;
    for (int c = 0; c < CASES; ++c)
        for (int k = 0; k < different; ++k)
            steps.us[(size_t)k * CASES + (size_t)c] =
                1.5 * exp(draw(&state, 1 << 20) / (double)(1 << 20) * log(40 / 1.5));
    result = best(&steps, ring_size, out);

done:
    free(steps.programs);
    free(steps.bytes);
    free(steps.end_at);
    free(steps.us);
    free(ends_base);
    free(steps.last);
    free(steps.there);
    return result;
}
