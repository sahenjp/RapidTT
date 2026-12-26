#include "rapidtt_c.h"

#include <math.h>
#include <stdatomic.h>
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
} Program;

// What the dispatcher is told for one program.
typedef struct {
    int kernels, first, until;
} Sent;

typedef struct {
    int count, different;
    Program *programs;
    uint32_t *bytes;
    double *us;    // CASES rows of `different` run times.
    double *ends;  // Scratch, one per program.
    int *last;     // Scratch, one per kernel set.
    char *there;   // Scratch, one per kernel set.
} Steps;

static int max_int(int a, int b) { return a > b ? a : b; }
static double max_double(double a, double b) { return a < b ? b : a; }

static uint32_t draw(uint32_t *state, uint32_t n) {
    *state = *state * 1664525u + 1013904223u;
    return (uint32_t)((uint64_t)*state * n >> 32);
}

// Mirrors allocate_trace_programs_on_subdevice(): the program the dispatcher waits for.
static Sent add_wait(int *last, int i, int big, int kernels) {
    if (i >= QUEUED) big = max_int(big, i - QUEUED);
    const int until = big > *last ? big : NONE;
    *last = max_int(*last, until);
    return (Sent){kernels, !i, until};
}

static double late_case(const Steps *steps, const Sent *sent, const double *us) {
    double all = 0, told = 0, end = 0;
    double *ends = steps->ends;
    for (int i = 0; i < steps->count; ++i) {
        const double until = sent[i].until == NONE ? 0. : ends[sent[i].until] + knows;
        if (sent[i].first) told = max_double(told, until);
        told = max_double(told + tells, until);
        if (sent[i].kernels) told += sends + per_byte * steps->programs[i].big;
        const double start = i ? max_double(end + next_gap, told + goes) : told + goes;
        if (i) all += start - end - next_gap;
        ends[i] = end = start + us[steps->programs[i].kernels];
    }
    return all;
}

static double late_mean(const Steps *steps, const Sent *sent) {
    double all = 0;
    for (int c = 0; c < CASES; ++c)
        all += late_case(steps, sent, steps->us + (size_t)c * (size_t)steps->different);
    return all / CASES;
}

// Evaluates fixed offsets: a kernel set is resent after any overlapping set has run.
static double place(const Steps *steps, const uint32_t *at, Sent *sent) {
    const int different = steps->different;
    const uint32_t *bytes = steps->bytes;
    int *last = steps->last;
    char *there = steps->there;
    for (int k = 0; k < different; ++k) last[k] = NONE;
    memset(there, 0, (size_t)different);
    int waited = NONE;
    for (int i = 0; i < steps->count; ++i) {
        const int k = steps->programs[i].kernels;
        const int send = bytes[k] && !there[k];
        int until = NONE;
        if (send)
            for (int other = 0; other < different; ++other)
                if (other != k && (uint64_t)at[k] < (uint64_t)at[other] + bytes[other] &&
                    (uint64_t)at[other] < (uint64_t)at[k] + bytes[k]) {
                    until = max_int(until, last[other]);
                    there[other] = 0;
                }
        there[k] = 1;
        last[k] = i;
        sent[i] = add_wait(&waited, i, until, send);
    }
    return late_mean(steps, sent);
}

// Stall plus a small penalty on bytes sent.
static double cost(const Steps *steps, const Sent *sent, double late) {
    double all = 0;
    for (int i = 0; i < steps->count; ++i)
        all += sent[i].kernels * (double)steps->programs[i].big;
    return late + 1e-6 * all;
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
    uint32_t *before = calloc((size_t)different, sizeof *before);
    uint32_t *chosen = calloc((size_t)different, sizeof *chosen);
    Sent *sent = calloc((size_t)count, sizeof *sent);
    Sent *found = calloc((size_t)count, sizeof *found);
    if (!at || !before || !chosen || !sent || !found) goto done;

    for (int k = 0; k < different; ++k) {
        at[k] = (uint64_t)next_at + bytes[k] > top ? 0 : next_at;
        next_at = at[k] + bytes[k];
    }
    double found_late = place(steps, at, found);
    memcpy(chosen, at, (size_t)different * sizeof *at);
    double mine = cost(steps, found, found_late), least = mine;
    uint32_t state = 1;
    for (int t = 0; t < TRIES && different > 1; ++t) {
        memcpy(before, at, (size_t)different * sizeof *at);
        const int k = (int)draw(&state, (uint32_t)different);
        const int other = (int)draw(&state, (uint32_t)different);
        if (draw(&state, 4) == 0) {
            const uint32_t held = at[k];
            at[k] = at[other];
            at[other] = held;
        } else if (k == other) {
            at[k] = draw(&state, 2) ? 0 : top - bytes[k];
        } else if (draw(&state, 2)) {
            const uint64_t end = (uint64_t)at[other] + bytes[other];
            if (end > top) continue;
            at[k] = (uint32_t)end;
        } else {
            at[k] = at[other] - (bytes[k] < at[other] ? bytes[k] : at[other]);
        }
        if ((uint64_t)at[k] + bytes[k] > top || (uint64_t)at[other] + bytes[other] > top) {
            memcpy(at, before, (size_t)different * sizeof *at);
            continue;
        }
        const double late = place(steps, at, sent);
        const double c = cost(steps, sent, late);
        const double warm = 4. * (1. - (double)t / TRIES) * (1. - (double)t / TRIES) + 1e-3;
        if (c > mine && draw(&state, 1 << 20) >= (1 << 20) * exp((mine - c) / warm)) {
            memcpy(at, before, (size_t)different * sizeof *at);
            continue;
        }
        mine = c;
        if (c < least) {
            least = c;
            found_late = late;
            memcpy(found, sent, (size_t)count * sizeof *sent);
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
    free(before);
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
    Steps steps = {.count = count, .different = different};
    steps.programs = calloc((size_t)count, sizeof *steps.programs);
    steps.bytes = calloc((size_t)different, sizeof *steps.bytes);
    steps.us = calloc((size_t)different, CASES * sizeof *steps.us);
    steps.ends = calloc((size_t)count, sizeof *steps.ends);
    steps.last = calloc((size_t)different, sizeof *steps.last);
    steps.there = calloc((size_t)different, sizeof *steps.there);
    if (!steps.programs || !steps.bytes || !steps.us || !steps.ends || !steps.last ||
        !steps.there)
        goto done;

    for (int i = 0; i < count; ++i) {
        steps.programs[i] = (Program){kernels[i], rest[i], big[i]};
        steps.bytes[kernels[i]] = big[i];
    }
    uint32_t state = 1;
    for (size_t i = 0; i < CASES * (size_t)different; ++i)
        steps.us[i] = 1.5 * exp(draw(&state, 1 << 20) / (double)(1 << 20) * log(40 / 1.5));
    result = best(&steps, ring_size, out);

done:
    free(steps.programs);
    free(steps.bytes);
    free(steps.us);
    free(steps.ends);
    free(steps.last);
    free(steps.there);
    return result;
}
