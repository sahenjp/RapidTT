// Parity suite: runs identical inputs through two RapidTT libraries and compares
// statuses and outputs. With one library it checks contracts and determinism.
//
// Usage: rapidtt_parity_test <ref.so> [cand.so] [--skip-missing] [--ulp N] [--filter text]
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "rapidtt_c.h"

#define COUNT(a) (sizeof(a) / sizeof *(a))

// X(name, return type, parameter types...)
#define RAPID_API(X) \
    X(rapid_rotate, int, int, float *, const float *, const float *) \
    X(rapid_rotate_batch, int, int, size_t, float *, const float *, const float *) \
    X(rapid_combine, int, int, int, const uint8_t *, const float *, float *, uint8_t *) \
    X(rapid_residual, int, int, float *, const float *, const float *, const float *) \
    X(rapid_top6, int, int, const float *, int64_t *) \
    X(rapid_hyper, int, int, const float *, const float *, const float *, const float *, float *) \
    X(rapid_nn_drafts, int, const float *, const float *, int64_t, int, const uint32_t *, \
      const float *, int, const uint16_t *, int, const int64_t *, int, int, int64_t *) \
    X(rapid_await, int, const uint32_t *const *, int, uint32_t, double) \
    X(rapid_gather, int, const uint16_t *const *, int, int, const int64_t *, int, int, int, \
      float *) \
    X(rapid_index, int, const uint16_t *const *, int, int, const float *, const float *, float *) \
    X(rapid_rows, int, int, const char *, size_t, int, int, const float *, int, float *) \
    X(rapid_stream_weights, int, const char *, size_t, int, int, uint16_t *, size_t, \
      const float *) \
    X(rapid_bfp_weights, int, int, const uint16_t *, size_t, uint8_t *, size_t) \
    X(rapid_tile_rows, int, const float *, int, int, size_t, float *) \
    X(rapid_activation, int, const float *, int, int, int, int, uint16_t *) \
    X(rapid_tb1920, int, const uint8_t *, int64_t, uint8_t *) \
    X(rapid_nn_pack, int, const float *, int64_t, int64_t, int64_t, int64_t, int, uint8_t *) \
    X(rapid_nn_fit, int, float *, const float *, const float *, const int64_t *, int64_t, \
      int64_t, int, uint8_t *, int64_t) \
    X(rapid_nn_mxfp4, int, const uint8_t *, const uint8_t *, int64_t, int64_t, uint8_t *) \
    X(rapid_ldlq, int, const float *, int64_t, const float *, int64_t, const float *, int64_t, \
      const uint8_t *, int64_t, int, float *, int64_t, float *, int64_t) \
    X(rapid_ldlq_up, int, const float *, int64_t, const float *, int64_t, const float *, \
      int64_t, const uint8_t *, int64_t, int, float *, int64_t, float *, int64_t) \
    X(rapid_tiles, int, const float *, int64_t, int64_t, int64_t, int, void *) \
    X(rapid_patches, int, const void *, const uint16_t *, int64_t, int64_t, const int64_t *, \
      const int64_t *, int64_t, int64_t, int64_t, int64_t, uint16_t *) \
    X(rapid_places, int, const uint16_t *, const uint16_t *, const int64_t *, const int64_t *, \
      int64_t, int64_t, int64_t, int64_t, uint16_t *) \
    X(rapid_pixels, int, const void *, int64_t, int64_t, int64_t, const int64_t *, \
      const int64_t *, int64_t, int64_t, int64_t, uint16_t *) \
    X(rapid_turns, int, const uint16_t *, const uint16_t *, const int64_t *, const int64_t *, \
      int64_t, int64_t, int64_t, int64_t, uint16_t *) \
    X(rapid_tokens, int, const uint16_t *, int64_t, const int64_t *, int64_t, int64_t, \
      uint16_t *) \
    X(rapid_attention, int, const int64_t *, int64_t, int64_t, int64_t, int64_t, int64_t, \
      int64_t, int64_t, int64_t, int64_t, int64_t, uint32_t *) \
    X(rapid_nn_order, double, const uint8_t *, int64_t, int64_t, int64_t, uint16_t *) \
    X(rapid_nn_units, int, const uint8_t *, const uint8_t *, int64_t, int64_t, int64_t, \
      const uint16_t *, int64_t, uint8_t *, double *, uint32_t) \
    X(rapid_nn_rows_apart, int, const uint8_t *, int64_t, int64_t, const uint8_t *, int64_t, \
      uint8_t *, uint32_t) \
    X(rapid_ngram_places, int, int, const uint64_t *, const int32_t *, int64_t, int64_t, \
      uint16_t *) \
    X(rapid_ngram_table, int64_t, int, const uint64_t *, int64_t, int64_t, const int32_t *, \
      uint16_t *) \
    X(rapid_ngram_keys, int, const uint64_t *, const int64_t *, int64_t, int64_t, uint64_t *) \
    X(rapid_ngram_read, int64_t, int, const uint8_t *, int64_t, int, const uint64_t *, int64_t, \
      uint16_t *) \
    X(rapid_ngram_load, int, int, void *, int64_t, const volatile int *) \
    X(rapid_ngram_ahead, void, int, int, const uint64_t *, int64_t) \
    X(rapid_engram_new, void *, const uint64_t *, int64_t, int64_t, const uint64_t *, int32_t, \
      int32_t, uint16_t *, int64_t, RapidEngramReadFn) \
    X(rapid_engram_delete, void, void *) \
    X(rapid_engram_step, int, void *, int, const int64_t *, int) \
    X(rapid_engram_commands, int, void *, int, int, int, uint32_t, uint32_t, uint32_t *, \
      int32_t *) \
    X(rapid_engram_rows, int, void *, int, const int32_t *, int, uint16_t *) \
    X(rapid_engram_wait, int, void *) \
    X(rapid_engram_counts, void, void *, int64_t *) \
    X(rapid_sample_row, int, const float *, const RapidEdit *, int, const RapidOptions *, int, \
      int, double, RapidRandomFn, RapidResult *) \
    X(rapid_sample_told, int, const uint32_t *const *, const RapidForm *, const RapidOptions *, \
      double) \
    X(rapid_sample_rows, int, const float *, int, const RapidOptions *, const double *, int *) \
    X(rapid_kernel_places, int, int) \
    X(rapid_kernel_places_try, int64_t, int, const int *, const uint32_t *, const uint32_t *, \
      uint32_t, int64_t *) \
    X(rapid_prefetch_here, void, int, int) \
    X(rapid_prefetch_asked, int, void) \
    X(rapid_pair_context, int, int, int, int)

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

// For symbols an external reference may lack; the candidate must still have them.
static bool optional(const Api *const L[2], int s, const char *fn, bool there) {
    if (there) return true;
    const bool reference = s == 0;
    if (reference && L[0]->handle == L[1]->handle) return false;  // Reported for the candidate.
    if (reference || g_skip_missing) {
        ++g_skips;
        printf("  skip %s (missing in %s)\n", fn, reference ? "reference" : "candidate");
    } else {
        expect(false, "missing symbol %s in candidate", fn);
    }
    return false;
}
#define HAS(s, fn) optional(L, s, #fn, L[s]->fn != NULL)

// Buffers sit between guard bytes and are released after every test.
enum { FRONT = 80, BACK = 64, GUARD = 0xa5 };  // 80: payloads are aligned to 16 bytes only.

typedef struct {
    uint8_t *base;
    size_t bytes;
} Block;
static Block *g_blocks;
static size_t g_block_count, g_block_room;
static int g_files[16];
static size_t g_file_count;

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
    while (g_file_count) close(g_files[--g_file_count]);
}

// Returns an unlinked file with this content, closed after the test, or -1.
static int temp_file(const void *content, size_t bytes) {
    const char *dir = getenv("TMPDIR");
    char name[PATH_MAX];
    const int length =
        snprintf(name, sizeof name, "%s/rapidtt-parity-XXXXXX", dir && *dir ? dir : "/tmp");
    if (length >= (int)sizeof name || g_file_count == COUNT(g_files)) return -1;
    const int fd = mkstemp(name);
    if (fd < 0) return -1;
    unlink(name);
    g_files[g_file_count++] = fd;
    for (size_t done = 0; done < bytes;) {
        const ssize_t n = write(fd, (const char *)content + done, bytes - done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return -1;
        done += (size_t)n;
    }
    fsync(fd);
    lseek(fd, 0, SEEK_SET);
    return fd;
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
static uint16_t bf16_bits(float f) { return (uint16_t)(f32_bits(f) >> 16); }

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
static float uniform(Rng *r, float lo, float hi) { return lo + (hi - lo) * (float)unit(r); }
static float normal(Rng *r, float scale) {
    const double radius = sqrt(-2 * log(1 - unit(r)));
    return (float)(scale * radius * cos(6.283185307179586 * unit(r)));
}
static float *floats(Rng *r, size_t n, float scale) {
    float *v = NEW(float, n);
    for (size_t i = 0; i < n; ++i) v[i] = normal(r, scale);
    return v;
}
static uint8_t *bytes_of(Rng *r, size_t n) {
    uint8_t *v = NEW(uint8_t, n);
    for (size_t i = 0; i < n; ++i) v[i] = (uint8_t)draw(r);
    return v;
}
static uint16_t *bf16s(Rng *r, size_t n) {
    uint16_t *v = NEW(uint16_t, n);
    for (size_t i = 0; i < n; ++i) v[i] = bf16_bits(normal(r, 2.f));
    return v;
}
static uint16_t *halves(Rng *r, size_t n) {
    uint16_t *v = NEW(uint16_t, n);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t sign = below(r, 2), exponent = below(r, 31), mantissa = below(r, 1024);
        v[i] = (uint16_t)(sign << 15 | exponent << 10 | mantissa);
    }
    return v;
}
static int64_t *ids_below(Rng *r, size_t n, int64_t bound) {
    int64_t *v = NEW(int64_t, n);
    for (size_t i = 0; i < n; ++i) v[i] = (int64_t)(draw(r) % (uint64_t)bound);
    return v;
}
static int *shuffled(Rng *r, int n) {
    int *v = NEW(int, n);
    for (int i = 0; i < n; ++i) v[i] = i;
    for (int i = n - 1; i > 0; --i) {
        const int k = (int)below(r, (uint32_t)i + 1), held = v[i];
        v[i] = v[k];
        v[k] = held;
    }
    return v;
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static void t_rotate(const Api *const L[2]) {
    NEED(rapid_rotate);
    NEED(rapid_rotate_batch);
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
    static const int batches[] = {1, 3, 5};
    for (size_t t = 0; t < COUNT(batches); ++t) {
        const int batch = batches[t];
        const size_t stride = 64 * 512 + 192, n = (size_t)(batch - 1) * stride + 64 * 512;
        const float *x = floats(&r, n, 1), *c = floats(&r, 32, 1), *sn = floats(&r, 32, 1);
        for (int is_short = 0; is_short < 2; ++is_short) {
            Out o[2];
            EACH(s) {
                float *y = COPY(x, n);
                o[s] = (Out){L[s]->rapid_rotate_batch(batch, is_short ? 100 : stride, y, c, sn), y};
            }
            compare_floats(fmt("rotate_batch batch=%d%s", batch, is_short ? " short stride" : ""),
                           o, n, EXACT, is_short ? -1 : 0);
        }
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

static void t_drafts(const Api *const L[2]) {
    NEED(rapid_nn_drafts);
    Rng r = {6};
    static const struct {
        int64_t vocab;
        int rank, candidates, width, blocks, depth;
    } shapes[] = {{1000, 16, 5, 24, 3, 4}, {257, 64, 1, 64, 1, 1}, {4096, 33, 8, 40, 5, 7}};
    for (size_t t = 0; t < COUNT(shapes); ++t) {
        const int64_t vocab = shapes[t].vocab;
        const int rank = shapes[t].rank, candidates = shapes[t].candidates,
                  width = shapes[t].width, blocks = shapes[t].blocks, depth = shapes[t].depth;
        const size_t rows = (size_t)blocks * (size_t)(depth + 1), n = rows * (size_t)candidates;
        const float *before = floats(&r, (size_t)vocab * (size_t)rank, .3f),
                    *after = floats(&r, (size_t)vocab * (size_t)rank, .3f),
                    *logits = floats(&r, n, 2.f);
        uint32_t *words = NEW(uint32_t, n);
        for (size_t i = 0; i < n; ++i) words[i] = below(&r, (uint32_t)vocab);
        const uint16_t *gates = bf16s(&r, rows * (size_t)width);
        const int64_t *first = ids_below(&r, (size_t)blocks, vocab);
        const size_t drafted = (size_t)blocks * (size_t)depth;
        Out o[2];
        EACH(s) {
            int64_t *y = FILLED(int64_t, drafted, 0xff);
            o[s] = (Out){L[s]->rapid_nn_drafts(before, after, vocab, rank, words, logits,
                                               candidates, gates, width, first, blocks, depth, y),
                         y};
        }
        COMPARE(fmt("nn_drafts vocab=%d rank=%d", (int)vocab, rank), o, drafted, int64_t, 0);
        bool inside = true;
        for (size_t i = 0; i < drafted; ++i) {
            const int64_t id = ((const int64_t *)o[1].data)[i];
            inside = inside && id >= 0 && id < vocab;
        }
        expect(inside, "nn_drafts words are in the vocabulary");

        int64_t *y = NEW(int64_t, drafted);
        uint32_t *bad = COPY(words, n);
        bad[n / 2] = (uint32_t)vocab;
        STATUS("nn_drafts word out of range", -2,
               rapid_nn_drafts(before, after, vocab, rank, bad, logits, candidates, gates, width,
                               first, blocks, depth, y));
        int64_t *bad_first = COPY(first, blocks);
        bad_first[0] = vocab;
        STATUS("nn_drafts first out of range", -2,
               rapid_nn_drafts(before, after, vocab, rank, words, logits, candidates, gates, width,
                               bad_first, blocks, depth, y));
    }
    float *f = NEW(float, 64);
    uint32_t *w = NEW(uint32_t, 8);
    uint16_t *g = NEW(uint16_t, 64);
    int64_t *first = NEW(int64_t, 1), *y = NEW(int64_t, 4);
    STATUS("nn_drafts rank=0", -1, rapid_nn_drafts(f, f, 8, 0, w, f, 1, g, 4, first, 1, 1, y));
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

static void t_gather_index(const Api *const L[2]) {
    NEED(rapid_gather);
    NEED(rapid_index);
    Rng r = {8};
    enum { TOTAL = 700, PAGES = (TOTAL + 255) / 256, ROWS = 50, FIRST = 64, WIDTH = 128 };
    const uint16_t *pages[PAGES + 1] = {0};
    for (int p = 0; p < PAGES; ++p) pages[p] = halves(&r, 256 * 640);
    int64_t *ids = ids_below(&r, ROWS, TOTAL);
    Out o[2];
    EACH(s) {
        float *y = FILLED(float, ROWS * WIDTH, 0xbf);
        o[s] = (Out){L[s]->rapid_gather(pages, PAGES, TOTAL, ids, ROWS, FIRST, WIDTH, y), y};
    }
    compare_floats("gather", o, ROWS * WIDTH, EXACT, 0);
    float *y = NEW(float, ROWS * WIDTH);
    STATUS("gather bad width", -1, rapid_gather(pages, PAGES, TOTAL, ids, ROWS, FIRST, 12, y));
    STATUS("gather bad page count", -1,
           rapid_gather(pages, PAGES + 1, TOTAL, ids, ROWS, FIRST, WIDTH, y));
    ids[3] = TOTAL;
    STATUS("gather id out of range", -2,
           rapid_gather(pages, PAGES, TOTAL, ids, ROWS, FIRST, WIDTH, y));

    const float *q = floats(&r, 128 * 32, .2f), *weights = floats(&r, 32, 1);
    EACH(s) {
        float *z = NEW(float, PAGES * 256);
        o[s] = (Out){L[s]->rapid_index(pages, PAGES, TOTAL, q, weights, z), z};
    }
    compare_floats("index", o, PAGES * 256, numeric(), 0);
}

static void t_rows(const Api *const L[2]) {
    NEED(rapid_rows);
    Rng r = {9};
    enum { ROWS = 40, COLS = 64 };
    const uint16_t *bf = bf16s(&r, ROWS * COLS);
    const float *fp = floats(&r, ROWS * COLS, 1), *x = floats(&r, 5 * COLS, 1);
    static const int kinds[] = {30, 0}, batches[] = {1, 3, 5};
    for (size_t t = 0; t < COUNT(kinds); ++t) {
        const int kind = kinds[t];
        const char *data = kind == 30 ? (const char *)bf : (const char *)fp;
        const size_t bytes = ROWS * COLS * (kind == 30 ? 2 : 4);
        Out o[2];
        EACH(s) {
            float *y = NEW(float, ROWS * COLS);
            o[s] = (Out){L[s]->rapid_rows(kind, data, bytes, ROWS, COLS, NULL, 1, y), y};
        }
        compare_floats(fmt("rows widen kind=%d", kind), o, ROWS * COLS, EXACT, 0);
        if (kind == 0)
            expect(memcmp(o[1].data, fp, bytes) == 0, "rows copies float32 values unchanged");
        for (size_t b = 0; b < COUNT(batches); ++b) {
            const int batch = batches[b];
            EACH(s) {
                float *y = NEW(float, ROWS * batch);
                o[s] = (Out){L[s]->rapid_rows(kind, data, bytes, ROWS, COLS, x, batch, y), y};
            }
            compare_floats(fmt("rows multiply kind=%d batch=%d", kind, batch), o,
                           (size_t)(ROWS * batch), numeric(), 0);
        }
    }
    float *y = NEW(float, ROWS * COLS);
    const char *data = (const char *)fp;
    const size_t bytes = ROWS * COLS * 4;
    STATUS("rows bad kind", -2, rapid_rows(7, data, bytes, ROWS, COLS, NULL, 1, y));
    STATUS("rows bad bytes", -3, rapid_rows(0, data, 12, ROWS, COLS, NULL, 1, y));
    STATUS("rows batch>1 without x", -1, rapid_rows(0, data, bytes, ROWS, COLS, NULL, 2, y));
}

static void t_stream_bfp_tiles(const Api *const L[2]) {
    NEED(rapid_stream_weights);
    NEED(rapid_bfp_weights);
    NEED(rapid_tile_rows);
    NEED(rapid_activation);
    Rng r = {10};
    Out o[2];
    {
        enum { N = 64, K = 512, ELEMENTS = N / 32 * (K / 256 | 1) * 8192 };
        const char *w = (const char *)bf16s(&r, N * K);
        const float *scale = floats(&r, K, .5f);
        for (int scaled = 0; scaled < 2; ++scaled) {
            EACH(s) {
                uint16_t *y = FILLED(uint16_t, ELEMENTS, 0xbe);
                o[s] = (Out){L[s]->rapid_stream_weights(w, N * K * 2, N, K, y, ELEMENTS,
                                                        scaled ? scale : NULL),
                             y};
            }
            COMPARE(scaled ? "stream_weights column_scale" : "stream_weights", o, ELEMENTS,
                    uint16_t, 0);
        }
        uint16_t *y = NEW(uint16_t, ELEMENTS);
        STATUS("stream_weights n%32", -1,
               rapid_stream_weights(w, N * K * 2, 40, K, y, ELEMENTS, NULL));
    }
    for (int bits = 8; bits >= 4; bits -= 4) {
        const size_t bytes = 32768, n = bytes / 2048 * (64 + 128 * (size_t)bits);
        uint16_t *src = bf16s(&r, bytes / 2);
        // Zero exponents exercise the shared maximum.
        for (size_t i = 0; i < 40; ++i) src[i * 97 % (bytes / 2)] = 0;
        EACH(s) {
            uint8_t *y = FILLED(uint8_t, n, 0x77);
            o[s] = (Out){L[s]->rapid_bfp_weights(bits, src, bytes, y, n), y};
        }
        COMPARE(fmt("bfp_weights bits=%d", bits), o, n, uint8_t, 0);
        uint8_t *y = NEW(uint8_t, n);
        STATUS("bfp_weights bad out_bytes", -2, rapid_bfp_weights(bits, src, bytes, y, 100));
        STATUS("bfp_weights bad bytes", -1, rapid_bfp_weights(bits, src, 1000, y, n));
    }
    static const int tiled[][2] = {{32, 32}, {32, 20}, {20, 13}};
    for (size_t t = 0; t < COUNT(tiled); ++t) {
        const int height = tiled[t][0], rows = tiled[t][1];
        const size_t width = 96, n = (size_t)rows * width;
        const float *src = floats(&r, width * (size_t)height + 2048, 1);
        EACH(s) {
            float *y = NEW(float, n);
            o[s] = (Out){L[s]->rapid_tile_rows(src, height, rows, width, y), y};
        }
        compare_floats(fmt("tile_rows h=%d rows=%d", height, rows), o, n, EXACT, 0);
    }
    static const struct {
        int rows, groups, k, height;
    } acts[] = {{7, 8, 512, 16}, {7, 1, 256, 7}, {32, 8, 256, 32}, {20, 1, 512, 32}};
    for (size_t t = 0; t < COUNT(acts); ++t) {
        const int rows = acts[t].rows, groups = acts[t].groups, k = acts[t].k,
                  height = acts[t].height;
        const float *x = floats(&r, (size_t)(rows * groups * k), 3.f);
        const size_t n = (size_t)(groups * k * height);
        EACH(s) {
            uint16_t *y = FILLED(uint16_t, n, 0x5a);
            o[s] = (Out){L[s]->rapid_activation(x, rows, groups, k, height, y), y};
        }
        COMPARE(fmt("activation rows=%d groups=%d height=%d", rows, groups, height), o, n,
                uint16_t, 0);
        uint16_t *y = NEW(uint16_t, n);
        STATUS("activation rows>height", -1,
               rapid_activation(x, height + 1, groups, k, height, y));
    }
}

static float *weights_like(Rng *r, size_t n) {
    float *v = floats(r, n, .05f);
    for (size_t i = 0; i < n; i += 37) v[i] *= 20.f;
    for (size_t i = 5; i < n; i += 211) v[i] = 0.f;
    return v;
}

static void t_nn_pack_fit(const Api *const L[2]) {
    NEED(rapid_nn_pack);
    NEED(rapid_nn_fit);
    NEED(rapid_nn_mxfp4);
    Rng r = {11};
    Out o[2];
    {
        enum { DOWN = 2, ACROSS = 3 };
        const float *x = weights_like(&r, DOWN * 32 * ACROSS * 32);
        static const int widths[] = {2, 4, 8};
        for (size_t t = 0; t < COUNT(widths); ++t)
            for (int by_column = 0; by_column < 2; ++by_column) {
                const int bits = widths[t];
                const size_t n = DOWN * ACROSS * (size_t)(64 + 128 * bits);
                const int64_t row = by_column ? 1 : ACROSS * 32, column = by_column ? DOWN * 32 : 1;
                EACH(s) {
                    uint8_t *y = FILLED(uint8_t, n, 0x33);
                    o[s] = (Out){L[s]->rapid_nn_pack(x, DOWN, ACROSS, row, column, bits, y), y};
                }
                COMPARE(fmt("nn_pack %s-major bits=%d", by_column ? "column" : "row", bits), o, n,
                        uint8_t, 0);
            }
        uint8_t *y = NEW(uint8_t, 1000);
        STATUS("nn_pack bad bits", -1, rapid_nn_pack(x, 1, 1, 32, 1, 3, y));
    }
    {
        enum { ROWS = 64, ACROSS = 2, STRIDE = 3, N = ROWS * ACROSS * 32 };
        const float *w0 = weights_like(&r, N), *more = floats(&r, N, .01f),
                    *back = floats(&r, ROWS * ROWS, .02f);
        const int *order = shuffled(&r, ROWS);
        int64_t *input = NEW(int64_t, ROWS);
        for (int i = 0; i < ROWS; ++i) input[i] = order[i];
        static const int widths[] = {2, 4, 5, 8};
        for (size_t t = 0; t < COUNT(widths); ++t) {
            const int bits = widths[t];
            const size_t n = ROWS / 32 * STRIDE * (size_t)(64 + 128 * (bits == 5 ? 8 : bits));
            Out weights[2];
            EACH(s) {
                float *w = COPY(w0, N);
                uint8_t *y = FILLED(uint8_t, n, 0x11);
                const int ret =
                    L[s]->rapid_nn_fit(w, more, back, input, ROWS, ACROSS, bits, y, STRIDE);
                weights[s] = (Out){ret, w};
                o[s] = (Out){ret, y};
            }
            compare_floats(fmt("nn_fit weights bits=%d", bits), weights, N, numeric(), 0);
            COMPARE(fmt("nn_fit tiles bits=%d", bits), o, n, uint8_t, 0);
        }
    }
    {
        enum { OUTPUTS = 64, INPUTS = 96, N = INPUTS / 32 * (OUTPUTS / 32) * 576 };
        const uint8_t *codes = bytes_of(&r, OUTPUTS * INPUTS / 2);
        uint8_t *exponents = bytes_of(&r, OUTPUTS * INPUTS / 32);
        for (int i = 0; i < OUTPUTS * INPUTS / 32; ++i)
            exponents[i] = (uint8_t)(110 + exponents[i] % 20);
        EACH(s) {
            uint8_t *y = FILLED(uint8_t, N, 0x44);
            o[s] = (Out){L[s]->rapid_nn_mxfp4(codes, exponents, OUTPUTS, INPUTS, y), y};
        }
        COMPARE("nn_mxfp4", o, N, uint8_t, 0);
        exponents[0] = 253;
        const uint8_t *ones = FILLED(uint8_t, OUTPUTS * INPUTS / 2, 0x11);
        uint8_t *y = NEW(uint8_t, N);
        STATUS("nn_mxfp4 exponent overflow", -2,
               rapid_nn_mxfp4(ones, exponents, OUTPUTS, INPUTS, y));
    }
}

static void t_ldlq(const Api *const L[2]) {
    NEED(rapid_ldlq);
    NEED(rapid_ldlq_up);
    NEED(rapid_tiles);
    Rng r = {12};
    Out o[2];
    for (int cols = 16; cols <= 48; cols += 16) {
        enum { ROWS = 19 };
        const int ws = cols + 8, us = cols + 4;
        const size_t n = (size_t)(ROWS * cols);
        const float *w = floats(&r, (size_t)(ROWS * ws), .1f),
                    *p = floats(&r, (size_t)(ROWS * ws), .02f);
        float *u = floats(&r, (size_t)(cols * us), .05f);
        for (int j = 0; j < cols; ++j) u[j * us + j] = uniform(&r, .8f, 1.5f);
        uint8_t *bits = NEW(uint8_t, ROWS);
        for (int i = 0; i < ROWS; ++i) bits[i] = below(&r, 2) ? 2 : 4;
        for (int mode = 0; mode < 4; ++mode) {
            const bool up = mode & 1, use_p = mode & 2;
            EACH(s) {
                float *q = NEW(float, 2 * n);
                const rapid_ldlq_fn fn = up ? L[s]->rapid_ldlq_up : L[s]->rapid_ldlq;
                o[s] = (Out){fn(w, ws, use_p ? p : NULL, ws, u, us, bits, ROWS, cols, q, cols,
                                q + n, cols),
                             q};
            }
            compare_floats(fmt("ldlq%s cols=%d%s", up ? "_up" : "", cols, use_p ? " p" : ""), o,
                           2 * n, numeric(), 0);
        }
        bits[2] = 8;
        float *q = NEW(float, n), *e = NEW(float, n);
        STATUS("ldlq bad bits", -2,
               rapid_ldlq(w, ws, NULL, 0, u, us, bits, ROWS, cols, q, cols, e, cols));
    }
    enum { MATRICES = 2, ROWS = 64, COLS = 96 };
    const float *x = floats(&r, MATRICES * ROWS * COLS, 1);
    for (int bf16 = 0; bf16 < 2; ++bf16) {
        const size_t n = MATRICES * ROWS * COLS * (bf16 ? 2 : 4);
        EACH(s) {
            uint8_t *y = FILLED(uint8_t, n, 0x66);
            o[s] = (Out){L[s]->rapid_tiles(x, MATRICES, ROWS, COLS, bf16, y), y};
        }
        COMPARE(fmt("tiles bf16=%d", bf16), o, n, uint8_t, 0);
        uint8_t *y = NEW(uint8_t, n);
        STATUS("tiles rows%32", -1, rapid_tiles(x, MATRICES, 33, COLS, bf16, y));
    }
}

static void t_patches(const Api *const L[2]) {
    NEED(rapid_patches);
    NEED(rapid_places);
    NEED(rapid_pixels);
    NEED(rapid_turns);
    NEED(rapid_tokens);
    Rng r = {13};
    Out o[2];
    {
        enum { COLUMNS = 3, SIDE = 4, GRID = 2, N = 5, FIRST = 2, SIZE = 10, WIDTH = 64 };
        const size_t pixels = GRID * SIDE * 3 * SIDE * COLUMNS + 64;
        const uint16_t *levels = bf16s(&r, 256), *pix16 = bf16s(&r, pixels);
        const uint8_t *pix8 = bytes_of(&r, pixels);
        const int64_t *row = ids_below(&r, N, GRID), *col = ids_below(&r, N, COLUMNS);
        for (int u8 = 0; u8 < 2; ++u8) {
            EACH(s) {
                uint16_t *y = FILLED(uint16_t, SIZE * WIDTH, 0xaa);
                o[s] = (Out){L[s]->rapid_patches(u8 ? (const void *)pix8 : pix16,
                                                 u8 ? levels : NULL, COLUMNS, SIDE, row, col,
                                                 FIRST, N, SIZE, WIDTH, y),
                             y};
            }
            COMPARE(u8 ? "patches uint8+levels" : "patches bf16", o, SIZE * WIDTH, uint16_t, 0);
        }
        uint16_t *y = NEW(uint16_t, SIZE * 10);
        STATUS("patches narrow width", -1,
               rapid_patches(pix16, NULL, COLUMNS, SIDE, row, col, FIRST, N, SIZE, 10, y));
    }
    {
        enum { WIDTH = 32, N = 6, FIRST = 1, SIZE = 9, DOWN = 4, ACROSS = 5 };
        const uint16_t *down = bf16s(&r, DOWN * WIDTH), *across = bf16s(&r, ACROSS * WIDTH);
        const int64_t *row = ids_below(&r, N, DOWN), *col = ids_below(&r, N, ACROSS);
        EACH(s) {
            uint16_t *y = FILLED(uint16_t, SIZE * WIDTH, 0x12);
            o[s] = (Out){
                L[s]->rapid_places(down, across, row, col, FIRST, N, SIZE, WIDTH, y), y};
        }
        COMPARE("places", o, SIZE * WIDTH, uint16_t, 0);
    }
    for (int side = 4; side <= 8; side += 4) {
        enum { COLUMNS = 3, GRID = 2, N = 5, FIRST = 3, SIZE = 64 };
        const size_t pixels = (size_t)(GRID * side * 3 * side * COLUMNS) + 64,
                     n = (size_t)(SIZE * side * ((3 * side + 15) / 16) * 16);
        const uint8_t *pix8 = bytes_of(&r, pixels);
        const uint16_t *pix16 = bf16s(&r, pixels);
        const int64_t *row = ids_below(&r, N, GRID), *col = ids_below(&r, N, COLUMNS);
        for (int bytes = 1; bytes <= 2; ++bytes) {
            EACH(s) {
                uint16_t *y = FILLED(uint16_t, n, 0x99);
                o[s] = (Out){L[s]->rapid_pixels(bytes == 1 ? (const void *)pix8 : pix16, bytes,
                                                COLUMNS, side, row, col, FIRST, N, SIZE, y),
                             y};
            }
            COMPARE(fmt("pixels side=%d bytes=%d", side, bytes), o, n, uint16_t, 0);
        }
    }
    {
        enum { WIDTH = 64, N = 5, FIRST = 4, SIZE = 64, DOWN = 4, ACROSS = 5 };
        const uint16_t *down = bf16s(&r, DOWN * WIDTH), *across = bf16s(&r, ACROSS * WIDTH);
        const int64_t *row = ids_below(&r, N, DOWN), *col = ids_below(&r, N, ACROSS);
        EACH(s) {
            uint16_t *y = FILLED(uint16_t, SIZE * WIDTH, 0x43);
            o[s] =
                (Out){L[s]->rapid_turns(down, across, row, col, FIRST, N, SIZE, WIDTH, y), y};
        }
        COMPARE("turns", o, SIZE * WIDTH, uint16_t, 0);
        uint16_t *y = NEW(uint16_t, SIZE * WIDTH);
        STATUS("turns width%32", -1, rapid_turns(down, across, row, col, FIRST, N, SIZE, 40, y));
    }
    {
        enum { ROWS = 20, WIDTH = 48, N = 7 };
        const uint16_t *from = bf16s(&r, ROWS * WIDTH);
        int64_t *index = ids_below(&r, N, ROWS);
        EACH(s) {
            uint16_t *y = NEW(uint16_t, N * WIDTH);
            o[s] = (Out){L[s]->rapid_tokens(from, ROWS, index, N, WIDTH, y), y};
        }
        COMPARE("tokens", o, N * WIDTH, uint16_t, 0);
        uint16_t *y = NEW(uint16_t, N * WIDTH);
        index[2] = ROWS;
        STATUS("tokens index out of range", -1, rapid_tokens(from, ROWS, index, N, WIDTH, y));
    }
}

static void t_attention(const Api *const L[2]) {
    NEED(rapid_attention);
    static const int64_t entries[] = {16, 0, 16, 0, 32, 0, 16, 0, 32, 16, 48, 1, 64, 0, 64, 2};
    static const struct {
        int64_t first, last, heads, cores, most, block, hidden, times, words;
    } cases[] = {{0, 64, 4, 8, 4, 8, 0, 1, 4096},
                 {8, 60, 2, 5, 3, 16, 2, 3, 4096},
                 {0, 64, 4, 8, 4, 8, 0, 1, 4}};
    for (size_t t = 0; t < COUNT(cases); ++t) {
        const size_t n = (size_t)(cases[t].cores * cases[t].words);
        Out o[2];
        EACH(s) {
            uint32_t *y = FILLED(uint32_t, n, 0xde);
            o[s] = (Out){L[s]->rapid_attention(entries, 4, cases[t].first, cases[t].last,
                                               cases[t].heads, cases[t].cores, cases[t].most,
                                               cases[t].block, cases[t].hidden, cases[t].times,
                                               cases[t].words, y),
                         y};
        }
        COMPARE(fmt("attention heads=%d words=%d", (int)cases[t].heads, (int)cases[t].words), o, n,
                uint32_t, ANY);
    }
    uint32_t *y = NEW(uint32_t, 64);
    static const int64_t bad[] = {16, 4, 4, 0};
    STATUS("attention empty range", -1, rapid_attention(bad, 1, 0, 16, 1, 1, 1, 8, 0, 1, 16, y));
}

static void t_experts(const Api *const L[2]) {
    NEED(rapid_nn_mxfp4);
    NEED(rapid_nn_order);
    NEED(rapid_nn_units);
    NEED(rapid_nn_rows_apart);
    Rng r = {14};
    enum {
        WIDTH = 8, INNER = 384, OUTPUTS = WIDTH * 32, COLUMNS = 12, UNITS = 2,
        GROUPS = UNITS * COLUMNS * 2, SLOTS = COLUMNS * 32, KEPT = 192
    };
    uint8_t *codes = bytes_of(&r, OUTPUTS * INNER / 2);
    for (int out = 0; out < OUTPUTS; ++out)
        for (int i = 0; i < INNER; ++i)
            if ((i * 7 + i / 32) % 5 == 0)  // Dead inner values: zero codes in every output.
                codes[(out * INNER + i) / 2] &= i % 2 ? 0x0f : 0xf0;
    uint8_t *exponents = bytes_of(&r, OUTPUTS * INNER / 32);
    for (int i = 0; i < OUTPUTS * INNER / 32; ++i)
        exponents[i] = (uint8_t)(120 + exponents[i] % 9);
    uint8_t *down = NEW(uint8_t, INNER / 32 * WIDTH * 576);
    const int built = L[0]->rapid_nn_mxfp4(codes, exponents, OUTPUTS, INNER, down);
    expect(built == 0, "experts: could not build down tiles (%d)", built);
    if (built != 0) return;

    double error[2];
    uint16_t *slots[2];
    EACH(s) {
        slots[s] = NEW(uint16_t, GROUPS * 16);
        error[s] = L[s]->rapid_nn_order(down, INNER, OUTPUTS, GROUPS, slots[s]);
    }
    expect(error[0] >= 0 && fabs(error[0] - error[1]) <= 1e-9 * fmax(1, fabs(error[0])),
           "nn_order error %.17g vs %.17g", error[0], error[1]);
    expect(memcmp(slots[0], slots[1], GROUPS * 16 * sizeof(uint16_t)) == 0, "nn_order slots");
    uint16_t *few = NEW(uint16_t, 3 * 16);
    STATUS("nn_order too few groups", 1, rapid_nn_order(down, INNER, OUTPUTS, 3, few) < 0);

    static const uint32_t up_sizes[] = {576, 320};
    for (size_t t = 0; t < COUNT(up_sizes); ++t) {
        const uint32_t up_bytes = up_sizes[t];
        const uint8_t *up = bytes_of(&r, WIDTH * (INNER / 32) * (size_t)up_bytes);
        const size_t n = UNITS * 2 * COLUMNS * WIDTH * 576;
        Out o[2];
        double changed[2][2] = {{-1, -1}, {-1, -1}};
        EACH(s) {
            uint8_t *y = FILLED(uint8_t, n, 0x55);
            o[s] = (Out){L[s]->rapid_nn_units(up, down, WIDTH, INNER, COLUMNS, slots[0], UNITS, y,
                                              changed[s], up_bytes),
                         y};
        }
        COMPARE(fmt("nn_units up_bytes=%u", up_bytes), o, n, uint8_t, 0);
        expect(fabs(changed[0][0] - changed[1][0]) < 1e-9 &&
                   fabs(changed[0][1] - changed[1][1]) < 1e-9,
               "nn_units changed");

        const uint8_t *units = o[0].data;
        uint8_t *first = NEW(uint8_t, UNITS * SLOTS / 8);
        for (int u = 0; u < UNITS; ++u) {
            const int *order = shuffled(&r, SLOTS);
            for (int k = 0; k < KEPT; ++k)
                first[(u * SLOTS + order[k]) / 8] |= (uint8_t)(1u << order[k] % 8);
        }
        const size_t page = 4 * ((size_t)up_bytes + 576), upper = 96 * (size_t)up_bytes / 8 + 768;
        const size_t bytes = 8 * (UNITS * (upper + SLOTS * WIDTH * 16 / 8) + 2 * page);
        for (int some = 0; some < 2; ++some) {
            EACH(s) {
                uint8_t *y = NEW(uint8_t, bytes);
                o[s] = (Out){L[s]->rapid_nn_rows_apart(units, WIDTH, UNITS, some ? first : NULL,
                                                       some ? KEPT : 0, y, up_bytes),
                             y};
            }
            COMPARE(fmt("nn_rows_apart up_bytes=%u %s", up_bytes, some ? "first" : "all"), o,
                    bytes, uint8_t, 0);
        }
        uint8_t *y = NEW(uint8_t, 16);
        STATUS("nn_rows_apart bad up_bytes", -1,
               rapid_nn_rows_apart(units, WIDTH, UNITS, NULL, 0, y, 17));
    }
}

// E4M3FN rows: 256 values plus 8 scales per 264 bytes, 15 rows per 4 KiB page.
static uint8_t *e4m3_file(Rng *r, int rows, size_t *bytes) {
    const int pages = (rows + 14) / 15;
    *bytes = (size_t)pages * 4096;
    uint8_t *file = NEW(uint8_t, *bytes);
    for (int p = 0; p < pages; ++p)
        for (int k = 0; k < 15; ++k) {
            uint8_t *row = file + p * 4096 + k * 264;
            for (int i = 0; i < 256; ++i) {
                row[i] = (uint8_t)draw(r);
                if ((row[i] & 127) == 127) row[i] &= 0xfe;  // No NaN.
            }
            for (int i = 0; i < 8; ++i) row[256 + i] = (uint8_t)(100 + below(r, 40));
        }
    return file;
}

static uint64_t *keys_below(Rng *r, size_t n, uint32_t bound) {
    uint64_t *v = NEW(uint64_t, n);
    for (size_t i = 0; i < n; ++i) v[i] = below(r, bound);
    return v;
}

static void t_ngram_files(const Api *const L[2]) {
    NEED(rapid_ngram_places);
    NEED(rapid_ngram_table);
    NEED(rapid_ngram_keys);
    Rng r = {15};
    Out o[2];
    {
        enum { STRIDE = 2, N = 10, KEYS = N * 2 * 2 };
        uint64_t hash[] = {3,   2,   0,   100, 99, 7,    11,   13,
                           101, 103, 107, 109, 0,  1000, 2000, 3000};
        int64_t *tokens = NEW(int64_t, 2 + N * STRIDE);
        for (int i = 0; i < 2 + N * STRIDE; ++i)
            tokens[i] = below(&r, 5) == 0 ? 0 : below(&r, 130);
        EACH(s) {
            uint64_t *y = FILLED(uint64_t, KEYS, 0xff);
            o[s] = (Out){L[s]->rapid_ngram_keys(hash, tokens, STRIDE, N, y), y};
        }
        COMPARE("ngram_keys", o, KEYS, uint64_t, 0);
        hash[0] = 1;
        uint64_t *y = NEW(uint64_t, KEYS);
        STATUS("ngram_keys order<2", -1, rapid_ngram_keys(hash, tokens, STRIDE, N, y));
    }
    enum { ROWS = 100, N = 40, OUT = N * 256 };
    size_t bytes;
    const uint8_t *file = e4m3_file(&r, ROWS, &bytes);
    const int fd = temp_file(file, bytes);
    expect(fd >= 0, "could not create temp file");
    if (fd < 0) return;
    uint64_t *keys = keys_below(&r, N, ROWS);
    const int *places = shuffled(&r, N);
    EACH(s) {
        uint16_t *y = FILLED(uint16_t, OUT, 0xff);
        o[s] = (Out){L[s]->rapid_ngram_places(fd, keys, places, N, ROWS, y), y};
    }
    COMPARE("ngram_places", o, OUT, uint16_t, 0);
    uint16_t *scratch = NEW(uint16_t, OUT);
    STATUS("ngram_places fd<0", -1, rapid_ngram_places(-1, keys, places, N, ROWS, scratch));
    keys[5] = ROWS;
    STATUS("ngram_places key >= limit", -2,
           rapid_ngram_places(fd, keys, places, N, ROWS, scratch));

    const uint64_t *repeats = keys_below(&r, N, 12);
    const int32_t go_on = 0;
    EACH(s) {
        uint16_t *y = FILLED(uint16_t, OUT, 0xff);
        o[s] = (Out){(int)L[s]->rapid_ngram_table(fd, repeats, N, ROWS, &go_on, y), y};
    }
    COMPARE("ngram_table", o, OUT, uint16_t, ANY);
    expect(o[0].ret > 0 && o[0].ret <= 12, "ngram_table distinct rows %d", o[0].ret);
}

static void t_ngram_read(const Api *const L[2]) {
    NEED(rapid_ngram_read);
    Rng r = {16};
    enum { WIDTH = 256, SCALES = WIDTH / 16, SIZE = SCALES + WIDTH, ROWS = 50 };
    uint8_t *file = bytes_of(&r, ROWS * SIZE);
    for (int row = 0; row < ROWS; ++row)
        for (int g = 0; g < SCALES; ++g) file[row * SIZE + g] = (uint8_t)(30 + below(&r, 70));
    const int fd = temp_file(file, ROWS * SIZE);
    expect(fd >= 0, "could not create temp file");
    if (fd < 0) return;
    static const int counts[] = {300, 2500};
    for (size_t t = 0; t < COUNT(counts); ++t) {
        const int count = counts[t];
        const size_t n = (size_t)count * WIDTH;
        const uint64_t *keys = keys_below(&r, (size_t)count, ROWS);
        Out o[2][2];
        for (int memory = 0; memory < 2; ++memory) {
            EACH(s) {
                uint16_t *y = FILLED(uint16_t, n, 0xff);
                const int64_t got = L[s]->rapid_ngram_read(fd, memory ? file : NULL, ROWS, WIDTH,
                                                           keys, count, y);
                o[memory][s] = (Out){got < 0 ? -1 : 0, y};
            }
            COMPARE(fmt("ngram_read %s count=%d", memory ? "memory" : "file", count), o[memory],
                    n, uint16_t, 0);
        }
        expect(memcmp(o[0][0].data, o[1][1].data, n * sizeof(uint16_t)) == 0,
               "ngram_read file and memory paths agree");
    }
    const uint64_t bad = ROWS;
    uint16_t *y = NEW(uint16_t, WIDTH);
    STATUS("ngram_read key out of range", -EINVAL,
           rapid_ngram_read(fd, NULL, ROWS, WIDTH, &bad, 1, y));
}

static int load_file(const Api *api, int fd, const uint8_t *content, size_t bytes, int stop_now) {
    void *mapped = mmap(NULL, bytes, PROT_READ, MAP_SHARED, fd, 0);
    if (mapped == MAP_FAILED) return -EIO;
    const volatile int stop = stop_now;
    const int ret = api->rapid_ngram_load(fd, mapped, (int64_t)bytes, &stop);
    if (ret == 0)
        expect(memcmp(mapped, content, bytes) == 0, "ngram_load mapped bytes match (%zu)", bytes);
    munmap(mapped, bytes);
    return ret;
}

static void t_ngram_load_ahead(const Api *const L[2]) {
    NEED(rapid_ngram_load);
    NEED(rapid_ngram_ahead);
    NEED(rapid_ngram_read);
    Rng r = {160};
    // One chunk (< 4 MiB), and several that threads share.
    static const size_t sizes[] = {64 * 1024, 5 * 1024 * 1024};
    for (size_t t = 0; t < COUNT(sizes); ++t) {
        const size_t bytes = sizes[t];
        const uint8_t *content = bytes_of(&r, bytes);
        const int fd = temp_file(content, bytes);
        expect(fd >= 0, "could not create temp file");
        if (fd < 0) return;
        for (int stop = 0; stop < 2; ++stop) {
            int ret[2];
            EACH(s) ret[s] = load_file(L[s], fd, content, bytes, stop);
            compare_status(fmt("ngram_load stop=%d bytes=%zu", stop, bytes), ret[0], ret[1],
                           stop ? -ECANCELED : 0);
        }
    }
    {
        const size_t bytes = 4096;
        void *anon = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        expect(anon != MAP_FAILED, "ngram_load: could not map a page");
        if (anon != MAP_FAILED) {
            const volatile int stop = 0;
            STATUS("ngram_load bad fd", -EBADF,
                   rapid_ngram_load(-1, anon, (int64_t)bytes, &stop));
            munmap(anon, bytes);
        }
    }
    enum { WIDTH = 256, SIZE = WIDTH / 16 + WIDTH, ROWS = 32, N = 4 };
    const uint8_t *file = bytes_of(&r, ROWS * SIZE);
    const int fd = temp_file(file, ROWS * SIZE);
    expect(fd >= 0, "could not create temp file");
    if (fd < 0) return;
    static const uint64_t keys[N] = {0, 7, 15, 31};
    Out o[2];
    EACH(s) {
        L[s]->rapid_ngram_ahead(fd, WIDTH, keys, N);
        L[s]->rapid_ngram_ahead(fd, WIDTH, keys, 0);
        L[s]->rapid_ngram_ahead(fd, WIDTH, NULL, 0);
        L[s]->rapid_ngram_ahead(fd, WIDTH, keys, -1);
    }
    EACH(s) {
        uint16_t *y = FILLED(uint16_t, N * WIDTH, 0xff);
        const int64_t got = L[s]->rapid_ngram_read(fd, NULL, ROWS, WIDTH, keys, N, y);
        o[s] = (Out){got < 0 ? -1 : 0, y};
    }
    COMPARE("ngram_ahead then read", o, N * WIDTH, uint16_t, 0);
}

enum {
    LAYERS = 2, HEADS = 24, ORDER = 4, HEAD_ROWS = 40, LIMIT = HEADS * HEAD_ROWS,
    TOKENS = 1000, STEPS = 3, STEP_N = 2, ROW = 256, FULL = -20001,
    COMMANDS_CACHE = 0x1000, COMMANDS_UPLOAD = 0x2000
};

typedef struct {
    uint64_t *tokens, *numbers;
    int64_t steps[STEPS][STEP_N * ORDER];
    int fd;
} Engram;

static void *engram_open(const Api *api, const Engram *f, int32_t slots_card, int32_t slots_host,
                         uint16_t *table, RapidEngramReadFn read_fn) {
    return api->rapid_engram_new(f->tokens, TOKENS, 0, f->numbers, slots_card, slots_host, table,
                                 LIMIT, read_fn);
}

typedef struct {
    uint32_t words[STEP_N * HEADS * 2];
    int32_t wanted[STEP_N * HEADS];
    int pages, status;
    uint16_t *rows;
} Layer;

// Asks for the commands of one layer, then for the rows they want uploaded.
static Layer engram_layer(const Api *api, void *e, int layer, int n) {
    Layer got = {.status = -1};
    memset(got.words, 0xff, sizeof got.words);
    memset(got.wanted, 0xff, sizeof got.wanted);
    got.pages = api->rapid_engram_commands(e, layer, 0, n, COMMANDS_CACHE, COMMANDS_UPLOAD,
                                           got.words, got.wanted);
    expect(got.pages <= n * HEADS, "engram layer wants %d of at most %d rows", got.pages,
           n * HEADS);
    if (got.pages > n * HEADS) got.pages = 0;
    if (got.pages > 0) {
        got.rows = NEW(uint16_t, got.pages * ROW);
        got.status = api->rapid_engram_rows(e, layer, got.wanted, got.pages, got.rows);
    }
    return got;
}

static void same_layer(const char *name, const Layer *a, const Layer *b) {
    expect(a->pages == b->pages && a->status == b->status, "%s: pages %d vs %d, status %d vs %d",
           name, a->pages, b->pages, a->status, b->status);
    expect(memcmp(a->words, b->words, sizeof a->words) == 0, "%s: words", name);
    expect(memcmp(a->wanted, b->wanted, sizeof a->wanted) == 0, "%s: wanted rows", name);
    if (a->pages == b->pages && a->pages > 0)
        expect(memcmp(a->rows, b->rows, (size_t)a->pages * ROW * sizeof(uint16_t)) == 0,
               "%s: decoded rows", name);
}

static void engram_trace(const Api *const L[2], const Engram *f) {
    void *e[2];
    EACH(s) {
        uint16_t *table = NEW(uint16_t, 256 * ROW);
        e[s] = engram_open(L[s], f, 128, 256, table, L[s]->rapid_ngram_places);
    }
    expect(e[0] && e[1], "engram_new");
    for (int step = 0; step < STEPS && e[0] && e[1]; ++step) {
        int reads[2], waited[2];
        EACH(s) {
            reads[s] = L[s]->rapid_engram_step(e[s], f->fd, f->steps[step], STEP_N);
            waited[s] = L[s]->rapid_engram_wait(e[s]);
        }
        compare_status(fmt("engram_step %d", step), reads[0], reads[1], ANY);
        compare_status(fmt("engram_wait %d", step), waited[0], waited[1], 0);
        if (step == 0) expect(reads[0] > 0, "engram first step reads rows");
        for (int layer = 0; layer < LAYERS; ++layer) {
            Layer got[2];
            EACH(s) got[s] = engram_layer(L[s], e[s], layer, STEP_N);
            same_layer(fmt("engram step %d layer %d", step, layer), &got[0], &got[1]);
            if (step == 0)
                expect(got[0].pages > 0 && got[0].status == 0, "engram first step uploads rows");
        }
        int64_t counts[2][7] = {{0}};
        EACH(s) L[s]->rapid_engram_counts(e[s], counts[s]);
        expect(memcmp(counts[0], counts[1], sizeof counts[0]) == 0, "engram step %d counts", step);
    }
    static const int64_t negative[ORDER] = {-1, 0, 0, 0};
    if (e[0] && e[1]) {
        STATUS("engram_step negative token", -1, rapid_engram_step(e[s_], f->fd, negative, 1));
        STATUS("engram_commands bad layer", -1,
               rapid_engram_commands(e[s_], 5, 0, 1, 0, 0, NULL, NULL));
    }
    EACH(s) if (e[s]) L[s]->rapid_engram_delete(e[s]);

    uint16_t *table = NEW(uint16_t, ROW);
    EACH(s) {
        void *none = L[s]->rapid_engram_new(NULL, 0, 0, f->numbers, 1, 1, table, 1,
                                            L[s]->rapid_ngram_places);
        expect(!none, "engram_new rejects null tokens");
        if (none) L[s]->rapid_engram_delete(none);
    }
}

// Holds back the second read, which is of layer 1. The callback carries no context.
static struct {
    RapidEngramReadFn read;
    pthread_mutex_t mutex;
    pthread_cond_t changed;
    int calls;
    bool allowed, entered, done;
} gate = {.mutex = PTHREAD_MUTEX_INITIALIZER, .changed = PTHREAD_COND_INITIALIZER};

static int gated_read(int fd, const uint64_t *keys, const int32_t *places, int64_t count,
                      int64_t limit, uint16_t *out) {
    pthread_mutex_lock(&gate.mutex);
    const bool held = gate.calls++ == 1;
    if (held) {
        gate.entered = true;
        // The time limit ends the test if rows() of layer 0 waits for this read.
        struct timespec until;
        clock_gettime(CLOCK_REALTIME, &until);
        until.tv_sec += 2;
        while (!gate.allowed && pthread_cond_timedwait(&gate.changed, &gate.mutex, &until) == 0) {
        }
    }
    pthread_mutex_unlock(&gate.mutex);
    const int ret = gate.read(fd, keys, places, count, limit, out);
    if (held) {
        pthread_mutex_lock(&gate.mutex);
        gate.done = true;
        pthread_mutex_unlock(&gate.mutex);
    }
    return ret;
}

// Regression: rows() of layer 0 must complete while the read of layer 1 is blocked.
static void engram_overlap(const Api *const L[2], const Engram *f) {
    Layer got[2][LAYERS];
    EACH(s) {
        const char *label = s ? "candidate" : "reference";
        gate.read = L[s]->rapid_ngram_places;
        gate.calls = 0;
        gate.allowed = gate.entered = gate.done = false;
        uint16_t *table = NEW(uint16_t, 256 * ROW);
        void *e = engram_open(L[s], f, 128, 256, table, gated_read);
        expect(e != NULL, "engram overlap %s: engram_new", label);
        if (!e) return;
        const int reads = L[s]->rapid_engram_step(e, f->fd, f->steps[0], STEP_N);
        expect(reads > 0, "engram overlap %s: step scheduled reads (%d)", label, reads);
        got[s][0] = engram_layer(L[s], e, 0, STEP_N);
        pthread_mutex_lock(&gate.mutex);
        const bool overlapped = !gate.done;
        gate.allowed = true;
        pthread_cond_broadcast(&gate.changed);
        pthread_mutex_unlock(&gate.mutex);
        expect(got[s][0].status == 0 && overlapped,
               "engram overlap %s: layer 0 rows() returned before layer 1 finished", label);
        got[s][1] = engram_layer(L[s], e, 1, STEP_N);
        expect(got[s][1].status == 0 && L[s]->rapid_engram_wait(e) == 0,
               "engram overlap %s: layer 1 rows() and wait succeeded", label);
        expect(gate.entered, "engram overlap %s: layer 1 read ran in background", label);
        L[s]->rapid_engram_delete(e);
    }
    for (int layer = 0; layer < LAYERS; ++layer)
        same_layer(fmt("engram overlap layer %d", layer), &got[0][layer], &got[1][layer]);
}

// Regression: step() after FULL must not take host slots that were never read for hits.
static void engram_full(const Api *api, const Engram *f) {
    enum { SLOTS = 64 };
    Layer clean[LAYERS], after[LAYERS];
    uint16_t *table = NEW(uint16_t, SLOTS * ROW);
    void *e = engram_open(api, f, SLOTS, SLOTS, table, api->rapid_ngram_places);
    expect(e != NULL, "engram FULL baseline: engram_new");
    if (!e) return;
    const int clean_reads = api->rapid_engram_step(e, f->fd, f->steps[0], 1);
    expect(clean_reads > 0 && api->rapid_engram_wait(e) == 0, "engram FULL baseline reads rows");
    for (int layer = 0; layer < LAYERS; ++layer) {
        clean[layer] = engram_layer(api, e, layer, 1);
        expect(clean[layer].status == 0, "engram FULL baseline rows");
    }
    api->rapid_engram_delete(e);

    table = FILLED(uint16_t, SLOTS * ROW, 0xbe);
    e = engram_open(api, f, SLOTS, SLOTS, table, api->rapid_ngram_places);
    expect(e != NULL, "engram FULL: engram_new");
    if (!e) return;
    const int full = api->rapid_engram_step(e, f->fd, f->steps[0], STEP_N);
    expect(full == FULL, "engram FULL triggered (%d)", full);
    const int reads = api->rapid_engram_step(e, f->fd, f->steps[0], 1);
    expect(reads == clean_reads, "engram post-FULL step reads all rows (%d vs %d)", reads,
           clean_reads);
    expect(api->rapid_engram_wait(e) == 0, "engram post-FULL wait succeeded");
    int64_t counts[7] = {0};
    api->rapid_engram_counts(e, counts);
    expect(counts[5] == 0, "engram post-FULL has 0 unpopulated host hits (found=%lld)",
           (long long)counts[5]);
    for (int layer = 0; layer < LAYERS; ++layer) {
        after[layer] = engram_layer(api, e, layer, 1);
        expect(after[layer].status == 0, "engram post-FULL rows() succeeded");
        const bool same =
            after[layer].pages == clean[layer].pages && after[layer].pages > 0 &&
            memcmp(after[layer].rows, clean[layer].rows,
                   (size_t)clean[layer].pages * ROW * sizeof(uint16_t)) == 0;
        expect(same, "engram post-FULL decoded rows of layer %d match clean run", layer);
    }
    api->rapid_engram_delete(e);
}

static void t_engram(const Api *const L[2]) {
    NEED(rapid_engram_new);
    NEED(rapid_engram_delete);
    NEED(rapid_engram_step);
    NEED(rapid_engram_commands);
    NEED(rapid_engram_rows);
    NEED(rapid_engram_wait);
    NEED(rapid_engram_counts);
    NEED(rapid_ngram_places);
    Rng r = {17};
    Engram f;
    f.tokens = NEW(uint64_t, TOKENS);
    for (int i = 0; i < TOKENS; ++i) f.tokens[i] = draw(&r) | 1;
    f.numbers = NEW(uint64_t, LAYERS * (ORDER + 2 * HEADS));
    uint64_t *number = f.numbers;
    for (int layer = 0; layer < LAYERS; ++layer) {
        for (int i = 0; i < ORDER; ++i) *number++ = draw(&r) | 1;
        for (int h = 0; h < HEADS; ++h) *number++ = HEAD_ROWS;
        for (int h = 0; h < HEADS; ++h) *number++ = (uint64_t)h * HEAD_ROWS;
    }
    // The second step shares half of its tokens with the first; the third repeats the first.
    for (int i = 0; i < STEP_N * ORDER; ++i) {
        f.steps[0][i] = f.steps[2][i] = below(&r, 900);
        f.steps[1][i] = i < ORDER ? f.steps[0][i] : below(&r, 900);
    }
    size_t bytes;
    const uint8_t *file = e4m3_file(&r, LIMIT, &bytes);
    f.fd = temp_file(file, bytes);
    expect(f.fd >= 0, "could not create temp file");
    if (f.fd < 0) return;
    engram_trace(L, &f);
    engram_overlap(L, &f);
    engram_full(L[1], &f);  // Older references have this bug.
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

enum { CARDS = 2, CORES = 4, EVERY = 4, ENTRY = 16, CARD_WORDS = CORES * EVERY * 32 };

typedef struct {
    float largest, unlisted, sum;  // unlisted: largest minus the best value not listed.
    int count;
    struct {
        uint16_t offset;
        float below;
    } words[4];
} CoreSpec;

static uint32_t *pack_card(const CoreSpec cores[CORES]) {
    uint32_t *card = NEW(uint32_t, CORES * ENTRY);
    for (int core = 0; core < CORES; ++core) {
        const CoreSpec *c = &cores[core];
        uint32_t *w = card + core * ENTRY;
        w[0] = (uint32_t)bf16_bits(c->unlisted) << 16 | (uint32_t)c->count;
        w[1] = f32_bits(c->sum);
        w[2] = f32_bits(c->largest);
        for (int i = 0; i < c->count; ++i)
            w[3 + i] = (uint32_t)c->words[i].offset << 16 | bf16_bits(c->words[i].below);
    }
    return card;
}

#define NO_WORDS {0.f, INFINITY, 0.f, 0, {{0, 0.f}}}

static void t_sample_told(const Api *const L[2]) {
    NEED(rapid_sample_told);
    static const CoreSpec cores0[CORES] = {
        {10.f, 4.5f, 2.15f, 4, {{5, 0.f}, {19, .4f}, {44, 1.2f}, {100, 2.5f}}},
        {9.f, 3.8f, .65f, 3, {{2, 0.f}, {33, .7f}, {70, 1.9f}}},
        {8.5f, INFINITY, .12f, 2, {{11, 0.f}, {65, .5f}}},
        NO_WORDS,
    };
    static const CoreSpec cores1[CORES] = {
        {9.8f, 4.2f, 1.4f, 3, {{1, 0.f}, {31, .3f}, {64, 1.1f}}},
        {10.f, 4.f, 1.8f, 2, {{12, 0.f}, {55, .9f}}},  // Ties with offset 5 of card 0, core 0.
        NO_WORDS,
        {7.5f, 2.5f, .08f, 1, {{8, 0.f}}},
    };
    static const CoreSpec nothing[CORES] = {NO_WORDS, NO_WORDS, NO_WORDS, NO_WORDS};
    const uint32_t *card0 = pack_card(cores0), *card1 = pack_card(cores1),
                   *empty = pack_card(nothing);
    const uint32_t *told[CARDS] = {card0, card1};

    int order[CARDS * CARD_WORDS / 32];
    for (int i = 0; i < (int)COUNT(order); ++i) order[i] = (int)COUNT(order) - 1 - i;
    const RapidForm forms[] = {
        {CARDS, CORES, EVERY, CARD_WORDS, 12., 1., 0., NULL},
        {CARDS, CORES, EVERY, CARD_WORDS, 12., 1., 0., order},
        {CARDS, CORES, EVERY, CARD_WORDS, 12., 1., 30., NULL},
        {CARDS, CORES, EVERY, CARD_WORDS, 1.5, 1., 0., NULL},  // Tight reach forces -5.
    };
    enum { TOLD_VOCAB = CARDS * CARD_WORDS };
    static const RapidOptions options[] = {
        {0., 1., 0., 1., 0., 0., 0, -1, TOLD_VOCAB}, {.8, 1., 0., 1., 0., 0., 1, -1, TOLD_VOCAB},
        {.8, .9, 0., 1., 0., 0., 0, -1, TOLD_VOCAB}, {.8, .95, .02, 1., 0., 0., 8, -1, TOLD_VOCAB},
        {1.1, 1., 0., 1., 0., 0., 4, -1, TOLD_VOCAB},
    };
    static const double draws[] = {.01, .27, .61, .99};
    int decided = 0, unsure = 0;
    for (size_t f = 0; f < COUNT(forms); ++f)
        for (size_t k = 0; k < COUNT(options); ++k)
            for (size_t d = 0; d < COUNT(draws); ++d) {
                int id[2];
                EACH(s) id[s] = L[s]->rapid_sample_told(told, &forms[f], &options[k], draws[d]);
                compare_status(fmt("sample_told f=%zu o=%zu u=%g", f, k, draws[d]), id[0], id[1],
                               ANY);
                expect(id[1] < TOLD_VOCAB, "sample_told id %d is in the vocabulary", id[1]);
                decided += id[0] >= 0;
                unsure += id[0] == -5;
            }
    expect(decided > 0 && unsure > 0, "sample_told exercised decisive (%d) and -5 fallback (%d)",
           decided, unsure);

    const uint32_t *half[CARDS] = {empty, card1};
    STATUS("sample_told one empty card", ANY, rapid_sample_told(half, &forms[0], &options[2], .2));
    static const int bad_cards[] = {0, 9};
    for (size_t t = 0; t < COUNT(bad_cards); ++t) {
        RapidForm bad = forms[0];
        bad.cards = bad_cards[t];
        STATUS(fmt("sample_told cards=%d", bad.cards), -4,
               rapid_sample_told(told, &bad, &options[0], .5));
    }
    const uint32_t *none[CARDS] = {empty, empty};
    STATUS("sample_told all empty", -4, rapid_sample_told(none, &forms[0], &options[0], .5));

    uint32_t *broken = COPY(card0, CORES * ENTRY);
    const uint32_t *told_broken[CARDS] = {broken, card1};
    broken[0] = (card0[0] & 0xffff0000u) | 14u;
    STATUS("sample_told n>13", -4, rapid_sample_told(told_broken, &forms[0], &options[0], .5));
    broken[0] = card0[0];
    broken[2] = f32_bits(NAN);
    STATUS("sample_told NaN logit", -1, rapid_sample_told(told_broken, &forms[0], &options[0], .5));
    broken[2] = card0[2];
    broken[1] = f32_bits(INFINITY);
    STATUS("sample_told Inf sum", -1, rapid_sample_told(told_broken, &forms[0], &options[2], .5));
}

static void *write_later(void *p) {
    uint32_t *words = p;
    usleep(5000);
    for (int i = 0; i < 3; ++i) __atomic_store_n(&words[i], 9u, __ATOMIC_RELEASE);
    return NULL;
}

static void t_await(const Api *const L[2]) {
    NEED(rapid_await);
    uint32_t storage[3] = {5, 6, 7};
    const uint32_t *words[] = {&storage[0], &storage[1], &storage[2]};
    STATUS("await wraparound compare", ANY, rapid_await(words, 3, UINT32_MAX, .01));
    EACH(s) {
        for (uint32_t i = 0; i < 3; ++i) storage[i] = 5 + i;
        expect(L[s]->rapid_await(words, 3, 5, .5) == 0, "await passes immediately");
        expect(L[s]->rapid_await(words, 0, 100, .5) == 0, "await with no words");
        const double start = now();
        const int status = L[s]->rapid_await(words, 3, 8, .02);
        const double waited = now() - start;
        expect(status == 1 && waited >= .02 && waited < 2., "await times out with %d after %gs",
               status, waited);
        pthread_t writer;
        const int created = pthread_create(&writer, NULL, write_later, storage);
        expect(created == 0, "await: could not start a thread");
        if (created != 0) continue;
        expect(L[s]->rapid_await(words, 3, 9, 5.) == 0, "await sees later writes");
        pthread_join(writer, NULL);
    }
}

static uint64_t fnv(const int64_t *v, size_t n) {
    uint64_t hash = 0xcbf29ce484222325u;
    for (size_t i = 0; i < n; ++i)
        for (int shift = 0; shift < 64; shift += 8)
            hash = (hash ^ ((uint64_t)v[i] >> shift & 255)) * 0x100000001b3u;
    return hash;
}

static void t_trace_planner(const Api *const L[2]) {
    bool has[2];
    EACH(s) has[s] = HAS(s, rapid_kernel_places_try);
    Rng r = {19};
    // Stalls and offset hashes of the C++ TracePlanner for the same integer inputs.
    static const struct {
        int programs, kernels;
        uint32_t ring;
        int64_t late;
        uint64_t hash;
    } cases[] = {{12, 4, 1u << 20, 959, 0xe2429bf2b67acb81u},
                 {60, 9, 1u << 20, 2282, 0x8b6a0379b08cdd6cu},
                 {339, 23, 1500u * 1024, 1233, 0xeabcb2c4fbab8e66u}};
    for (size_t t = 0; t < COUNT(cases); ++t) {
        const int programs = cases[t].programs;
        uint32_t sizes[32];
        for (int k = 0; k < cases[t].kernels; ++k) sizes[k] = 2048 + below(&r, 60000);
        int *kernels = NEW(int, programs);
        uint32_t *rest = NEW(uint32_t, programs), *big = NEW(uint32_t, programs);
        for (int i = 0; i < programs; ++i) {
            kernels[i] = (int)below(&r, (uint32_t)cases[t].kernels);
            rest[i] = 256 + below(&r, 2048);
            big[i] = sizes[kernels[i]];
        }
        EACH(s) {
            if (!has[s]) continue;
            int64_t late[2], *at[2];
            for (int again = 0; again < 2; ++again) {
                at[again] = FILLED(int64_t, 2 * programs, 0xfe);
                late[again] = L[s]->rapid_kernel_places_try(programs, kernels, rest, big,
                                                            cases[t].ring, at[again]);
            }
            const size_t n = 2 * (size_t)programs;
            const uint64_t hash = fnv(at[0], n);
            expect(late[0] == late[1] && memcmp(at[0], at[1], n * sizeof(int64_t)) == 0,
                   "places_try is deterministic, programs=%d (%s)", programs, L[s]->path);
            expect(late[0] == cases[t].late, "places_try stall %lld != %lld, programs=%d (%s)",
                   (long long)late[0], (long long)cases[t].late, programs, L[s]->path);
            expect(hash == cases[t].hash, "places_try offsets %#llx != %#llx, programs=%d (%s)",
                   (unsigned long long)hash, (unsigned long long)cases[t].hash, programs,
                   L[s]->path);
            // Kernels stay below the argument ring, and are sent before their first use.
            bool inside = true, sent[32] = {false};
            for (int i = 0; i < programs; ++i) {
                const int64_t arguments = at[0][2 * i], kernel = at[0][2 * i + 1];
                inside = inside && arguments >= 0 && arguments + rest[i] <= cases[t].ring;
                if (kernel == -1) inside = inside && sent[kernels[i]];
                else inside = inside && kernel >= 0 && kernel + big[i] <= arguments;
                sent[kernels[i]] = true;
            }
            expect(inside, "places_try regions are within bounds, programs=%d (%s)", programs,
                   L[s]->path);
        }
    }
    EACH(s) {
        if (has[s]) {
            static const int kernels[] = {0, 1}, negative[] = {0, -1};
            static const uint32_t rest[] = {1024, 1024}, big[] = {4u << 20, 1024};
            int64_t at[4];
            expect(L[s]->rapid_kernel_places_try(2, kernels, rest, big, 1u << 20, at) == -1,
                   "places_try rejects kernels above the ring size");
            if (s == 1)
                expect(L[s]->rapid_kernel_places_try(2, negative, rest, rest, 1u << 20, at) == -1,
                       "places_try rejects negative kernel ids");
        }
        if (HAS(s, rapid_kernel_places)) {
            // Off again afterwards; no trace has been placed in this process.
            const int on = L[s]->rapid_kernel_places(1), off = L[s]->rapid_kernel_places(0);
            expect(on == 0 && off == 0, "kernel_places counts no traces (%d, %d)", on, off);
        }
    }
}

static void t_fabric(const Api *const L[2]) {
    EACH(s) {
        const bool here = HAS(s, rapid_prefetch_here), asked = HAS(s, rapid_prefetch_asked);
        if (here && asked) {
            const int before = L[s]->rapid_prefetch_asked();
            expect(before == 0, "fabric has seen no queries (%d)", before);
            L[s]->rapid_prefetch_here(2, 4);
            expect(L[s]->rapid_prefetch_asked() == before, "prefetch_here is not a query");
            L[s]->rapid_prefetch_here(0, 0);
            expect(L[s]->rapid_prefetch_asked() == before, "prefetch_here(0, 0) is not a query");
        }
        if (HAS(s, rapid_pair_context)) {
            const int ret = L[s]->rapid_pair_context(0, -1, -1);
            expect(ret == -ENOSYS, "pair_context is ENOSYS without TT-Metal (%d)", ret);
        }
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
    {"nn_drafts", t_drafts},
    {"tb1920", t_tb1920},
    {"gather/index", t_gather_index},
    {"rows", t_rows},
    {"stream/bfp/tile_rows/activation", t_stream_bfp_tiles},
    {"nn_pack/nn_fit/nn_mxfp4", t_nn_pack_fit},
    {"ldlq/tiles", t_ldlq},
    {"patches/places/pixels/turns/tokens", t_patches},
    {"attention", t_attention},
    {"nn_order/units/rows_apart", t_experts},
    {"ngram keys/places/table", t_ngram_files},
    {"ngram_read", t_ngram_read},
    {"ngram_load/ahead", t_ngram_load_ahead},
    {"engram", t_engram},
    {"sampler", t_sampler},
    {"sample_told", t_sample_told},
    {"await", t_await},
    {"TracePlanner", t_trace_planner},
    {"fabric state", t_fabric},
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
