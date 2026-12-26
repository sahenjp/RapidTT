// Parity suite: runs identical inputs through two RapidTT libraries and compares
// statuses and outputs. With one library it checks contracts and determinism.
//
// Usage: rapidtt_parity_test <ref.so> [cand.so] [--skip-missing] [--ulp N] [--filter text]
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rapidtt_c.h"

#define COUNT(a) (sizeof(a) / sizeof *(a))

// X(name, return type, parameter types...)
#define RAPID_API(X) \
    X(rapid_rotate, int, int, float *, const float *, const float *) \
    X(rapid_combine, int, int, int, const uint8_t *, const float *, float *, uint8_t *) \
    X(rapid_residual, int, int, float *, const float *, const float *, const float *) \
    X(rapid_top6, int, int, const float *, int64_t *) \
    X(rapid_hyper, int, int, const float *, const float *, const float *, const float *, float *) \
    X(rapid_tb1920, int, const uint8_t *, int64_t, uint8_t *) \
    X(rapid_sample_row, int, const float *, const RapidEdit *, int, const RapidOptions *, int, \
      int, double, RapidRandomFn, RapidResult *) \
    X(rapid_sample_rows, int, const float *, int, const RapidOptions *, const double *, int *)

#define X(name, ret, ...) typedef ret (*name##_fn)(__VA_ARGS__);
RAPID_API(X)
#undef X

// The operand of _Generic is not evaluated, so this links against no library.
#define X(name, ret, ...) \
    _Static_assert(_Generic(&name, name##_fn: 1, default: 0), #name " differs from rapidtt_c.h");
RAPID_API(X)
#undef X

typedef struct {
    void *handle;
    const char *path;
#define X(name, ret, ...) name##_fn name;
    RAPID_API(X)
#undef X
    const int *rapid_sample_most, *rapid_sample_lanes;
} Api;

static void find(const Api *api, const char *name, void *slot) {
    void *symbol = dlsym(api->handle, name);
    memcpy(slot, &symbol, sizeof symbol);
}

static Api load(const char *path) {
    Api api = {.path = path, .handle = dlopen(path, RTLD_NOW | RTLD_LOCAL)};
    if (!api.handle) {
        fprintf(stderr, "dlopen(%s): %s\n", path, dlerror());
        exit(2);
    }
#define X(name, ret, ...) find(&api, #name, &api.name);
    RAPID_API(X)
#undef X
    find(&api, "rapid_sample_most", &api.rapid_sample_most);
    find(&api, "rapid_sample_lanes", &api.rapid_sample_lanes);
    return api;
}

static int g_ulp;
static bool g_skip_missing;
static int g_checks, g_failures, g_skips;
static const char *g_section = "";

__attribute__((format(printf, 2, 3))) static void expect(bool ok, const char *format, ...) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    printf("  FAIL %s: ", g_section);
    va_list args;
    va_start(args, format);
    vprintf(format, args);
    va_end(args);
    putchar('\n');
}

// Formats into one of a few rotating buffers, enough for the names of one check.
__attribute__((format(printf, 1, 2))) static const char *fmt(const char *format, ...) {
    static char buffers[8][256];
    static unsigned turn;
    char *out = buffers[turn++ % COUNT(buffers)];
    va_list args;
    va_start(args, format);
    vsnprintf(out, sizeof buffers[0], format, args);
    va_end(args);
    return out;
}

static bool need(const char *fn, bool a, bool b) {
    if (a && b) return true;
    if (g_skip_missing) {
        ++g_skips;
        printf("  skip %s (missing in %s)\n", fn, a ? "candidate" : "reference");
        return false;
    }
    expect(false, "missing symbol %s in %s", fn, a ? "candidate" : "reference");
    return false;
}
#define NEED(fn) \
    if (!need(#fn, L[0]->fn != NULL, L[1]->fn != NULL)) return

#define EACH(s) for (int s = 0; s < 2; ++s)

// Buffers sit between guard bytes and are released after every test.
enum { FRONT = 80, BACK = 64, GUARD = 0xa5 };  // 80: payloads are aligned to 16 bytes only.

typedef struct {
    uint8_t *base;
    size_t bytes;
} Block;
static Block *g_blocks;
static size_t g_block_count, g_block_room;

static void *grab(size_t bytes, int fill) {
    if (g_block_count == g_block_room) {
        g_block_room = g_block_room ? 2 * g_block_room : 256;
        g_blocks = realloc(g_blocks, g_block_room * sizeof *g_blocks);
    }
    uint8_t *base = aligned_alloc(64, (FRONT + bytes + BACK + 63) / 64 * 64);
    if (!g_blocks || !base) {
        fprintf(stderr, "out of memory\n");
        exit(2);
    }
    memset(base, GUARD, FRONT);
    memset(base + FRONT, fill, bytes);
    memset(base + FRONT + bytes, GUARD, BACK);
    g_blocks[g_block_count++] = (Block){base, bytes};
    return base + FRONT;
}
#define NEW(type, n) ((type *)grab((size_t)(n) * sizeof(type), 0))
#define FILLED(type, n, byte) ((type *)grab((size_t)(n) * sizeof(type), byte))

static void *copy(const void *from, size_t bytes) {
    return memcpy(grab(bytes, 0), from, bytes);
}
#define COPY(from, n) copy(from, (size_t)(n) * sizeof *(from))

static void release(void) {
    size_t broken = 0;
    for (size_t i = 0; i < g_block_count; ++i) {
        const Block b = g_blocks[i];
        bool ok = true;
        for (size_t k = 0; k < FRONT; ++k) ok = ok && b.base[k] == GUARD;
        for (size_t k = 0; k < BACK; ++k) ok = ok && b.base[FRONT + b.bytes + k] == GUARD;
        broken += !ok;
        free(b.base);
    }
    expect(broken == 0, "%zu buffers were written out of bounds", broken);
    g_block_count = 0;
}

enum { ANY = INT_MIN };  // No particular status is expected.

typedef struct {
    int ulp;
    double abs;
} Tol;
static const Tol EXACT = {0, 0};
static Tol numeric(void) { return (Tol){g_ulp, 0}; }

typedef struct {
    int ret;
    void *data;
} Out;

static uint32_t f32_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

static int64_t ulps(float a, float b) {
    int32_t i, j;
    memcpy(&i, &a, 4);
    memcpy(&j, &b, 4);
    const int64_t x = i < 0 ? (int64_t)INT32_MIN - i : i, y = j < 0 ? (int64_t)INT32_MIN - j : j;
    return x > y ? x - y : y - x;
}

static bool float_ok(float a, float b, Tol tol) {
    if (f32_bits(a) == f32_bits(b)) return true;
    if (tol.ulp == 0 && tol.abs == 0) return false;
    if (isnan(a) || isnan(b)) return false;
    if (tol.abs > 0 && fabs((double)a - (double)b) <= tol.abs) return true;
    return ulps(a, b) <= tol.ulp;
}

static void compare_status(const char *name, int a, int b, int expected) {
    expect(a == b, "%s: status %d vs %d", name, a, b);
    if (expected != ANY)
        expect(a == expected, "%s: reference status %d != %d", name, a, expected);
}

static void compare_floats(const char *name, const Out o[2], size_t n, Tol tol, int expected) {
    compare_status(name, o[0].ret, o[1].ret, expected);
    const float *a = o[0].data, *b = o[1].data;
    size_t i = 0;
    while (i < n && float_ok(a[i], b[i], tol)) ++i;
    if (i == n) expect(true, "%s", name);
    else
        expect(false, "%s: [%zu] %.9g vs %.9g (%lld ulp)", name, i, (double)a[i], (double)b[i],
               (long long)ulps(a[i], b[i]));
}

static void compare_bytes(const char *name, const Out o[2], size_t n, size_t size, int expected) {
    compare_status(name, o[0].ret, o[1].ret, expected);
    const uint8_t *a = o[0].data, *b = o[1].data;
    size_t i = 0;
    while (i < n && memcmp(a + i * size, b + i * size, size) == 0) ++i;
    expect(i == n, "%s: first byte difference at element %zu", name, i);
}
#define COMPARE(name, o, n, type, expected) \
    compare_bytes(name, o, (size_t)(n), sizeof(type), expected)

// Compares only the status of one call, for error paths where outputs are unspecified.
#define STATUS(name, expected, ...) \
    do { \
        int status_[2]; \
        EACH(s_) status_[s_] = (int)L[s_]->__VA_ARGS__; \
        compare_status(name, status_[0], status_[1], expected); \
    } while (0)

typedef struct {
    uint64_t state;
} Rng;

static uint64_t draw(Rng *r) {  // SplitMix64
    uint64_t z = r->state += 0x9e3779b97f4a7c15u;
    z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9u;
    z = (z ^ z >> 27) * 0x94d049bb133111ebu;
    return z ^ z >> 31;
}
static uint32_t below(Rng *r, uint32_t n) { return (uint32_t)(draw(r) % n); }
static double unit(Rng *r) { return (double)(draw(r) >> 11) * 0x1p-53; }
static float normal(Rng *r, float scale) {
    const double radius = sqrt(-2 * log(1 - unit(r)));
    return (float)(scale * radius * cos(6.283185307179586 * unit(r)));
}
static float *floats(Rng *r, size_t n, float scale) {
    float *v = NEW(float, n);
    for (size_t i = 0; i < n; ++i) v[i] = normal(r, scale);
    return v;
}

static void t_rotate(const Api *const L[2]) {
    NEED(rapid_rotate);
    Rng r = {1};
    static const int row_counts[] = {1, 3, 64, 0};
    for (size_t t = 0; t < COUNT(row_counts); ++t) {
        const int rows = row_counts[t];
        const size_t n = (size_t)(rows ? rows : 1) * 512;
        const float *x = floats(&r, n, 1), *c = floats(&r, 32, 1), *sn = floats(&r, 32, 1);
        Out o[2];
        EACH(s) {
            float *y = COPY(x, n);
            o[s] = (Out){L[s]->rapid_rotate(rows, y, c, sn), y};
        }
        compare_floats(fmt("rotate rows=%d", rows), o, n, EXACT, rows ? 0 : -1);
    }
}

enum { WIDE = 5120, COMBINE_BATCH = 6, COMBINE_COUNT = 12, COMBINE_SENT = 4 };

static void combine_out(const Api *const L[2], const uint8_t *lengths, const float *src, Out o[2]) {
    EACH(s) {
        float *y = FILLED(float, COMBINE_BATCH * WIDE, 0xbf);
        o[s] = (Out){L[s]->rapid_combine(COMBINE_BATCH, COMBINE_COUNT, lengths, src, y, NULL), y};
    }
}
static void combine_wire(const Api *const L[2], const uint8_t *lengths, const float *src,
                         Out o[2]) {
    EACH(s) {
        uint8_t *y = FILLED(uint8_t, COMBINE_SENT * 2 * WIDE + 64, 0xcd);
        o[s] = (Out){L[s]->rapid_combine(COMBINE_BATCH, COMBINE_COUNT, lengths, src, NULL, y), y};
    }
}

static void t_combine(const Api *const L[2]) {
    NEED(rapid_combine);
    Rng r = {2};
    static const uint8_t lengths[COMBINE_BATCH] = {2, 0, 6, 1, 3, 0};
    static const uint8_t too_long[COMBINE_BATCH] = {7};
    static const uint8_t mismatch[COMBINE_BATCH] = {1, 1, 1, 1};  // Of 12.
    const size_t n = COMBINE_COUNT * WIDE;
    const float *src = floats(&r, n, 4.f);
    Out o[2];
    combine_out(L, lengths, src, o);
    compare_floats("combine out", o, COMBINE_BATCH * WIDE, numeric(), COMBINE_BATCH);
    combine_wire(L, lengths, src, o);
    COMPARE("combine wire", o, COMBINE_SENT * 2 * WIDE + 64, uint8_t, COMBINE_SENT);

    float *big = COPY(src, n);
    big[0] = 70000.f;  // Row 0 of the peer path sums above the FP16 maximum.
    combine_wire(L, lengths, big, o);
    compare_status("combine wire overflow", o[0].ret, o[1].ret, -2);
    float *nan = COPY(src, n);
    nan[2 * WIDE + 17] = NAN;  // Row 2 sums to NaN.
    combine_wire(L, lengths, nan, o);
    compare_status("combine wire NaN", o[0].ret, o[1].ret, -2);
    combine_out(L, lengths, nan, o);
    compare_floats("combine out NaN passes through", o, COMBINE_BATCH * WIDE, numeric(), ANY);

    combine_out(L, too_long, src, o);
    compare_status("combine length > 6", o[0].ret, o[1].ret, -1);
    combine_wire(L, mismatch, src, o);
    compare_status("combine count mismatch", o[0].ret, o[1].ret, -1);
    float *o1 = NEW(float, WIDE);
    uint8_t *w1 = NEW(uint8_t, 2 * WIDE);
    STATUS("combine both outputs", -1, rapid_combine(1, 1, lengths, src, o1, w1));
    STATUS("combine no outputs", -1, rapid_combine(1, 1, lengths, src, NULL, NULL));
}

static void t_residual(const Api *const L[2]) {
    NEED(rapid_residual);
    Rng r = {3};
    static const int batches[] = {1, 3, 10};
    static const float bad[] = {0, INFINITY, NAN};
    for (size_t t = 0; t < COUNT(batches); ++t) {
        const int batch = batches[t];
        const size_t n = (size_t)batch * 20480;
        const float *h = floats(&r, n, 1), *comb = floats(&r, (size_t)batch * 16, .5f),
                    *post = floats(&r, (size_t)batch * 4, 1), *y = floats(&r, (size_t)batch * WIDE, 1);
        for (size_t k = 0; k < COUNT(bad); ++k) {
            Out o[2];
            EACH(s) {
                float *x = COPY(h, n);
                if (k) x[(size_t)(batch - 1) * 20480 + 7000] = bad[k];
                o[s] = (Out){L[s]->rapid_residual(batch, x, comb, post, y), x};
            }
            const char *name = fmt("residual batch=%d with %g", batch, (double)bad[k]);
            if (k) compare_status(name, o[0].ret, o[1].ret, -2);
            else compare_floats(name, o, n, numeric(), 0);
        }
    }
    float *h = NEW(float, 20480), *y = NEW(float, WIDE), *few = NEW(float, 16);
    STATUS("residual batch=0", -1, rapid_residual(0, h, few, few, y));
}

static void t_top6(const Api *const L[2]) {
    NEED(rapid_top6);
    Rng r = {4};
    enum { BATCH = 9, WIDTH = 384 };
    float *ranked = floats(&r, BATCH * WIDTH, 1);
    static const int tied[] = {10, 200, 201, 383, 5, 100, 7, 8};
    for (int i = 0; i < WIDTH; ++i) {
        ranked[1 * WIDTH + i] = 2.f;  // All ties: ids 0..5.
        ranked[2 * WIDTH + i] = NAN;
        ranked[3 * WIDTH + i] = -(float)(i % 17) - 1.f;
        if (i % 3 == 0) ranked[4 * WIDTH + i] = NAN;
        ranked[6 * WIDTH + i] = (float)(WIDTH - 1 - i);
        ranked[8 * WIDTH + i] = i < 6 ? NAN : (float)(i % 4);
    }
    for (size_t i = 0; i < COUNT(tied); ++i) ranked[5 * WIDTH + tied[i]] = 9.f;  // Tie at the cutoff.
    float *v = ranked + 7 * WIDTH;
    v[3] = v[300] = v[301] = INFINITY;
    v[9] = -INFINITY;

    Out o[2];
    EACH(s) {
        int64_t *ids = FILLED(int64_t, BATCH * 6, 0xff);
        o[s] = (Out){L[s]->rapid_top6(BATCH, ranked, ids), ids};
    }
    COMPARE("top6", o, BATCH * 6, int64_t, 0);
    EACH(s) {
        const int64_t *ids = o[s].data;
        for (int row = 0; row < BATCH; ++row) {
            bool ok = ids[row * 6] >= 0 && ids[row * 6 + 5] < WIDTH;
            for (int i = 1; i < 6; ++i) ok = ok && ids[row * 6 + i - 1] <= ids[row * 6 + i];
            expect(ok, "top6 ids ascend within range in row %d", row);
        }
        for (int i = 0; i < 6; ++i) {
            expect(ids[6 + i] == i, "top6 ties keep the lowest ids");
            expect(ids[6 * 6 + i] == i, "top6 finds the largest values");
        }
    }
    int64_t *ids = NEW(int64_t, 6);
    STATUS("top6 batch=-1", -1, rapid_top6(-1, ranked, ids));
    STATUS("top6 batch=0", 0, rapid_top6(0, ranked, ids));
}

static void t_hyper(const Api *const L[2]) {
    NEED(rapid_hyper);
    Rng r = {5};
    static const int batches[] = {1, 3, 9};
    static const float scales[] = {.5f, .7f, .9f};
    for (size_t t = 0; t < COUNT(batches); ++t) {
        const int batch = batches[t];
        const size_t n = (size_t)batch * 24;
        const float *h = floats(&r, (size_t)batch * 20480, 1), *logits = floats(&r, n, 2.f),
                    *base = floats(&r, 24, .3f);
        Out o[2];
        EACH(s) {
            float *y = NEW(float, n);
            o[s] = (Out){L[s]->rapid_hyper(batch, h, logits, scales, base, y), y};
        }
        compare_floats(fmt("hyper batch=%d", batch), o, n, (Tol){8, 1e-6}, 0);
        // Rows of the Sinkhorn matrix sum to ~1 after the last pass.
        const float *y = o[1].data;
        for (int row = 0; row < batch; ++row)
            for (int k = 0; k < 4; ++k) {
                float sum = 0;
                for (int j = 0; j < 4; ++j) sum += y[row * 24 + 8 + k * 4 + j];
                expect(fabsf(sum - 1.f) < 1e-3f, "hyper candidate Sinkhorn row sums to %g",
                       (double)sum);
            }
    }
    float *d = NEW(float, 24);
    STATUS("hyper batch=0", -1, rapid_hyper(0, d, d, d, d, d));
}

static void t_tb1920(const Api *const L[2]) {
    NEED(rapid_tb1920);
    Rng r = {7};
    enum { PACKETS = 5, IN = 1792, OUT = 1920 };
    uint8_t *packets = NEW(uint8_t, PACKETS * IN);
    for (size_t i = 0; i < PACKETS * IN; ++i) packets[i] = (uint8_t)below(&r, 243);
    static const int counts[] = {PACKETS, 0};
    for (size_t t = 0; t < COUNT(counts); ++t) {
        Out o[2];
        EACH(s) {
            uint8_t *y = FILLED(uint8_t, PACKETS * OUT, 0xee);
            o[s] = (Out){L[s]->rapid_tb1920(packets, counts[t], y), y};
        }
        COMPARE(fmt("tb1920 count=%d", counts[t]), o, PACKETS * OUT, uint8_t, 0);
    }
    uint8_t *y = NEW(uint8_t, PACKETS * OUT);
    STATUS("tb1920 count<0", -1, rapid_tb1920(packets, -1, y));
    packets[2 * IN + 100] = 250;
    STATUS("tb1920 byte >= 243", -2, rapid_tb1920(packets, PACKETS, y));
}

static bool near(double a, double b) { return a == b || fabs(a - b) <= 1e-9 * fmax(1, fabs(a)); }

enum { VOCAB = 1024 };

typedef struct {
    rapid_sample_row_fn fn;
    const float *logits;
    const RapidEdit *edits;
    int edit_count;
    RapidOptions options;
    double u;
    int id;
    RapidResult result;
} RowCall;

static void *sample_on_thread(void *p) {
    RowCall *c = p;
    c->id = c->fn(c->logits, c->edits, c->edit_count, &c->options, -1, -1, c->u, NULL, &c->result);
    return NULL;
}

static void t_sampler(const Api *const L[2]) {
    NEED(rapid_sample_most);
    NEED(rapid_sample_lanes);
    NEED(rapid_sample_row);
    NEED(rapid_sample_rows);
    compare_status("rapid_sample_most", *L[0]->rapid_sample_most, *L[1]->rapid_sample_most,
                   1 << 18);
    compare_status("rapid_sample_lanes", *L[0]->rapid_sample_lanes, *L[1]->rapid_sample_lanes, 6);
    Rng r = {18};
    const float *logits = floats(&r, VOCAB, 3.f);
    // Sorted by id.
    static const RapidEdit edits[] = {
        {3, 0, 0.f},     {17, 4, 0.f},   {40, 1, 1.f},   {250, 2, 0.f},
        {512, -1, -4.f}, {700, -2, 0.f}, {701, -2, 0.f}, {999, -1, 2.5f},
    };
    const int edit_count = (int)COUNT(edits);
    static const struct {
        const char *name;
        RapidOptions options;
        bool edited;
    } cases[] = {
        {"greedy", {0, 1, 0, 1, 0, 0, 0, -1, VOCAB}, false},
        {"greedy logprobs", {0, 1, 0, 1, 0, 0, 0, 5, VOCAB}, false},
        {"greedy edits", {0, 1, 0, 1.3, .2, .1, 0, 3, VOCAB}, true},
        {"top_k=1", {.9, 1, 0, 1, 0, 0, 1, -1, VOCAB}, false},
        {"temperature", {.8, 1, 0, 1, 0, 0, 0, -1, VOCAB}, false},
        {"top_k", {.8, 1, 0, 1, 0, 0, 50, -1, VOCAB}, false},
        {"top_k top_p", {.8, .9, 0, 1, 0, 0, 50, 2, VOCAB}, false},
        {"top_p", {1.1, .85, 0, 1, 0, 0, 0, -1, VOCAB}, false},
        {"min_p", {.7, 1, .05, 1, 0, 0, 0, -1, VOCAB}, false},
        {"min_p top_p", {.7, .95, .02, 1, 0, 0, 0, 4, VOCAB}, false},
        {"penalties+edits", {.9, .95, .01, 1.2, .3, .2, 100, 3, VOCAB}, true},
        {"top_k edits", {.6, 1, 0, 1.1, 0, .1, 20, -1, VOCAB}, true},
    };
    static const double draws[] = {0.003, 0.31, 0.77, 0.999};
    for (size_t t = 0; t < COUNT(cases); ++t)
        for (size_t d = 0; d < COUNT(draws); ++d) {
            const RapidOptions *opts = &cases[t].options;
            const bool edited = cases[t].edited;
            RapidResult got[2] = {{0}};
            int id[2];
            EACH(s)
                id[s] = L[s]->rapid_sample_row(logits, edited ? edits : NULL,
                                               edited ? edit_count : 0, opts, -1, -1, draws[d],
                                               NULL, &got[s]);
            const char *name = fmt("sample_row %s u=%g", cases[t].name, draws[d]);
            expect(id[0] == id[1], "%s: id %d vs %d", name, id[0], id[1]);
            expect(id[0] >= 0 && id[0] < VOCAB, "%s: reference id %d", name, id[0]);
            if (id[0] == id[1] && id[0] >= 0 && opts->n_top >= 0) {
                bool ok = near(got[0].lp, got[1].lp);
                for (int k = 0; k < opts->n_top; ++k)
                    ok = ok && got[0].ids[k] == got[1].ids[k] &&
                         near(got[0].scores[k], got[1].scores[k]);
                expect(ok, "%s: logprobs", name);
            }
            if (opts->temp == 0) expect(near(got[0].pd, got[1].pd), "%s: pd", name);
        }

    const RapidOptions greedy = {0, 1, 0, 1, 0, 0, 0, -1, VOCAB};
    const RapidOptions warm = {.8, 1, 0, 1, 0, 0, 0, -1, VOCAB};
    int best = 0;
    for (int i = 1; i < VOCAB; ++i)
        if (logits[i] > logits[best]) best = i;
    RapidResult got = {0};
    EACH(s) {
        const int id = L[s]->rapid_sample_row(logits, NULL, 0, &greedy, best, -1, .5, NULL, &got);
        expect(id == best && got.pd == 1., "sample_row draft equals argmax (%d vs %d)", id, best);
    }
    STATUS("sample_row greedy excluded argmax", -3,
           rapid_sample_row(logits, NULL, 0, &greedy, -1, best, .5, NULL, &got));
    RapidOptions odd = greedy;
    odd.vocab = 1000;
    STATUS("sample_row vocab not multiple of 64", -4,
           rapid_sample_row(logits, NULL, 0, &odd, -1, -1, .5, NULL, &got));
    float *nan = COPY(logits, VOCAB);
    nan[10] = NAN;
    STATUS("sample_row NaN logits", ANY,
           rapid_sample_row(nan, NULL, 0, &warm, -1, -1, .5, NULL, &got));

    // Rows draw independently; the last row is constant to hit the uniform path.
    enum { N = 4 };
    static const RapidOptions row_options[] = {{0, 1, 0, 1, 0, 0, 0, -1, VOCAB},
                                               {.8, .9, 0, 1, 0, 0, 40, -1, VOCAB},
                                               {1., 1, 0, 1, 0, 0, 0, -1, VOCAB}};
    static const double u[N] = {.12, .55, .91, .33};
    for (size_t t = 0; t < COUNT(row_options); ++t) {
        float *rows = floats(&r, N * VOCAB, 2.5f);
        for (int i = 0; i < VOCAB; ++i) rows[3 * VOCAB + i] = 1.5f;
        Out o[2];
        EACH(s) {
            int *ids = FILLED(int, N, 0xff);
            o[s] = (Out){L[s]->rapid_sample_rows(rows, N, &row_options[t], u, ids), ids};
        }
        COMPARE(fmt("sample_rows temp=%g", row_options[t].temp), o, N, int, 1);
    }
    int *ids = NEW(int, N);
    // Older references do not check this and write past the end.
    const int many = L[1]->rapid_sample_rows(logits, *L[1]->rapid_sample_lanes + 1, &greedy, u, ids);
    expect(many == -1, "sample_rows too many rows: status %d", many);

    // Regression: rapid_sample_row must run on a thread with a stack of 256 KiB.
    RowCall call = {.fn = L[1]->rapid_sample_row,
                    .logits = logits,
                    .edits = edits,
                    .edit_count = edit_count,
                    .options = {.85, .92, .01, 1.15, .2, .1, 0, 5, VOCAB},
                    .u = .42,
                    .id = -99};
    RowCall wanted = call;
    wanted.fn = L[0]->rapid_sample_row;
    sample_on_thread(&wanted);
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    const int set = pthread_attr_setstacksize(&attr, 256 * 1024);
    pthread_t thread;
    const int created = pthread_create(&thread, &attr, sample_on_thread, &call);
    pthread_attr_destroy(&attr);
    expect(set == 0 && created == 0, "sample_row 256 KiB pthread_create (set=%d create=%d)", set,
           created);
    if (created == 0) {
        pthread_join(thread, NULL);
        expect(call.id == wanted.id && near(call.result.lp, wanted.result.lp),
               "sample_row 256 KiB pthread matches reference (%d vs %d)", call.id, wanted.id);
    }
}

static const struct {
    const char *name;
    void (*run)(const Api *const L[2]);
} tests[] = {
    {"rotate", t_rotate},
    {"combine", t_combine},
    {"residual", t_residual},
    {"top6", t_top6},
    {"hyper", t_hyper},
    {"tb1920", t_tb1920},
    {"sampler", t_sampler},
};

int main(int argc, char **argv) {
    if (argc < 2 || argv[1][0] == '-') {
        fprintf(stderr,
                "usage: %s <ref.so> [cand.so] [--skip-missing] [--ulp N] [--filter text]\n",
                argv[0]);
        return 2;
    }
    const char *ref_path = argv[1], *cand_path = argv[1], *filter = "";
    int i = 2;
    if (argc >= 3 && argv[2][0] != '-') cand_path = argv[i++];
    for (; i < argc; ++i) {
        if (strcmp(argv[i], "--skip-missing") == 0) {
            g_skip_missing = true;
        } else if (strcmp(argv[i], "--ulp") == 0 && i + 1 < argc) {
            char *end;
            const long n = strtol(argv[++i], &end, 10);
            if (end == argv[i] || *end || n < 0 || n > INT_MAX) {
                fprintf(stderr, "--ulp takes a number from 0, not '%s'\n", argv[i]);
                return 2;
            }
            g_ulp = (int)n;
        } else if (strcmp(argv[i], "--filter") == 0 && i + 1 < argc) {
            filter = argv[++i];
        } else {
            fprintf(stderr, "unknown argument %s\n", argv[i]);
            return 2;
        }
    }
    setvbuf(stdout, NULL, _IOLBF, 0);  // Keeps the last lines if a library crashes.
    const Api a = load(ref_path), b = load(cand_path);
    const Api *const both[2] = {&a, &b};

    int ran = 0;
    for (size_t t = 0; t < COUNT(tests); ++t) {
        if (!strstr(tests[t].name, filter)) continue;
        ++ran;
        g_section = tests[t].name;
        const int failures = g_failures;
        tests[t].run(both);
        release();
        printf("[%s] %s\n", g_failures == failures ? " ok " : "FAIL", tests[t].name);
    }
    free(g_blocks);
    if (ran == 0) {
        fprintf(stderr, "error: filter '%s' matched 0 tests\n", filter);
        return 1;
    }
    printf("\n%d checks, %d failures, %d skipped (reference: %s, candidate: %s)\n", g_checks,
           g_failures, g_skips, ref_path, cand_path);
    return g_failures ? 1 : 0;
}
