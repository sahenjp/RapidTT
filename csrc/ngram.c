// Rows of the n-gram table: 256 E4M3FN values and their 8 UE8M0 scales, 15 rows
// per 4 KiB page.
#define _GNU_SOURCE
#include "rapidtt_c.h"

#include <errno.h>
#include <linux/io_uring.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

enum { PAGE = 4096, PER_PAGE = 15, ROW = 264, WIDTH = 256, DEPTH = 64, RINGS = 4 };
enum {
    BOUNDS = -2,
    CUT = -3,
    INEXACT = -10001,
    NONFINITE = -10002,
    STOPPED = -10003,
};
// IORING_SETUP_* of Linux 6.0 and 6.1, which the headers of Ubuntu 22.04 lack.
static const unsigned SINGLE_ISSUER = 1u << 12, DEFER_TASKRUN = 1u << 13;

static uint32_t lut[65536];

// A nonzero product has four significant bits at most, and its smallest
// magnitude is 2^-136. Integer arithmetic keeps it exact under FTZ/DAZ.
static uint32_t product(int value, int scale) {
    const uint32_t sign = (uint32_t)(value >> 7) << 31;
    const int mag = value & 127;
    if (mag == 127 || scale == 255) return 0x7fc00000;
    if (!mag) return sign;
    int exp = scale + (mag >> 3 > 1 ? mag >> 3 : 1) - 7;
    int mant = (mag & 7) + (mag >= 8 ? 8 : 0);
    while (mant < 8) {
        mant <<= 1;
        --exp;
    }
    if (exp >= 255) return sign | 0x7f800000;
    if (exp <= 0) return sign | (uint32_t)mant << (19 + exp);
    return sign | (uint32_t)exp << 23 | (uint32_t)(mant - 8) << 20;
}

__attribute__((constructor)) static void fill_lut(void) {
    for (int i = 0; i < 65536; ++i) lut[i] = product(i & 255, i >> 8);
}

static int decode(const uint8_t *src, uint16_t *out) {
    uint32_t bad = 0, low = 0;
    for (int b = 0; b < 8; ++b) {
        const uint32_t *table = lut + 256 * src[WIDTH + b];
        for (int j = 32 * b; j < 32 * b + 32; ++j) {
            const uint32_t u = table[src[j]];
            bad |= (u & 0x7f800000) == 0x7f800000;
            low |= u;
            out[j] = (uint16_t)(u >> 16);
        }
    }
    return bad ? NONFINITE : low & 65535 ? INEXACT : 0;
}

static off_t page_of(uint64_t key) { return (off_t)(key / PER_PAGE * PAGE); }

static int read_all(int fd, void *data, int size, off_t offset) {
    ssize_t n;
    do {
        n = pread(fd, data, (size_t)size, offset);
    } while (n < 0 && errno == EINTR);
    return n < 0 ? -errno : n != size ? CUT : 0;
}

static bool inside(const uint64_t *keys, int64_t count, int64_t limit) {
    for (int64_t i = 0; i < count; ++i)
        if (keys[i] >= (uint64_t)limit || keys[i] / PER_PAGE > INT64_MAX / PAGE)
            return false;
    return true;
}

// Where the rows go. places: of each key, or NULL if each is at its own index.
// next: where else the row of a key stands, a list that ends with -1, or NULL.
typedef struct Target {
    const uint64_t *keys;
    const int32_t *places, *next;
    uint16_t *out;
} Target;

static int put(const Target *t, int32_t i, const uint8_t *page) {
    uint16_t *to = t->out + (int64_t)(t->places ? t->places[i] : i) * WIDTH;
    const int said = decode(page + t->keys[i] % PER_PAGE * ROW, to);
    if (t->next)
        for (int32_t j = t->next[i]; j >= 0; j = t->next[j])
            memcpy(t->out + (int64_t)j * WIDTH, to, WIDTH * sizeof *to);
    return said;
}

// Keeps many pages at a time on their way from the drive, for one system call
// every few of them. Only the thread that made a ring may use it.
typedef struct Ring {
    struct io_uring_params p;
    int fd;
    void *queues, *entries;
    size_t queue_bytes, entry_bytes;
    uint8_t *room;
} Ring;

static _Thread_local Ring *thread_ring;
static pthread_key_t ring_key;
static bool ring_key_made;

static void ring_delete(void *of) {
    Ring *r = of;
    if (r->queues != MAP_FAILED) munmap(r->queues, r->queue_bytes);
    if (r->entries != MAP_FAILED) munmap(r->entries, r->entry_bytes);
    if (r->fd >= 0) close(r->fd);
    free(r->room);
    free(r);
}

__attribute__((constructor)) static void make_ring_key(void) {
    ring_key_made = !pthread_key_create(&ring_key, ring_delete);
}

// No thread may call ring_delete() once the library is unloaded.
__attribute__((destructor)) static void delete_ring_key(void) {
    if (ring_key_made) pthread_key_delete(ring_key);
}

static unsigned *ring_word(const Ring *r, unsigned offset) {
    return (unsigned *)((char *)r->queues + offset);
}

static void ring_open(Ring *r) {
    r->queues = r->entries = MAP_FAILED;
    r->p.flags = SINGLE_ISSUER | DEFER_TASKRUN;
    r->fd = (int)syscall(__NR_io_uring_setup, DEPTH, &r->p);
    if (r->fd < 0) return;
    const size_t sq = r->p.sq_off.array + r->p.sq_entries * sizeof(unsigned);
    const size_t cq =
        r->p.cq_off.cqes + r->p.cq_entries * sizeof(struct io_uring_cqe);
    r->queue_bytes = sq < cq ? cq : sq;
    r->entry_bytes = r->p.sq_entries * sizeof(struct io_uring_sqe);
    r->queues = mmap(NULL, r->queue_bytes, PROT_READ | PROT_WRITE,
                     MAP_SHARED | MAP_POPULATE, r->fd, IORING_OFF_SQ_RING);
    r->entries = mmap(NULL, r->entry_bytes, PROT_READ | PROT_WRITE,
                      MAP_SHARED | MAP_POPULATE, r->fd, IORING_OFF_SQES);
    r->room = aligned_alloc(PAGE, (size_t)DEPTH * PAGE);
}

// Returns the ring of this thread, or NULL where the kernel does not have it,
// or does not let us.
static Ring *ring_here(void) {
    Ring *r = thread_ring;
    if (!r) {
        if (!ring_key_made || !(r = calloc(1, sizeof *r))) return NULL;
        ring_open(r);
        if (pthread_setspecific(ring_key, r)) {
            ring_delete(r);
            return NULL;
        }
        thread_ring = r;
    }
    const bool open = r->fd >= 0 && r->queues != MAP_FAILED &&
                      r->entries != MAP_FAILED && r->room;
    return open ? r : NULL;
}

// Reads the pages of keys[wanted[0..count)]. Returns the first error, or 0.
static int ring_read(Ring *r, int fd, const Target *t, const int32_t *wanted,
                     int64_t count, const int32_t *stop) {
    const unsigned mask = *ring_word(r, r->p.sq_off.ring_mask);
    const unsigned seen = *ring_word(r, r->p.cq_off.ring_mask);
    unsigned *sq_tail = ring_word(r, r->p.sq_off.tail);
    unsigned *cq_head = ring_word(r, r->p.cq_off.head);
    unsigned *cq_tail = ring_word(r, r->p.cq_off.tail);
    unsigned *submit = ring_word(r, r->p.sq_off.array);
    struct io_uring_sqe *sqes = r->entries;
    const struct io_uring_cqe *cqes =
        (const struct io_uring_cqe *)ring_word(r, r->p.cq_off.cqes);
    int32_t of[DEPTH];  // what a place in `room` is for
    unsigned empty[DEPTH];
    unsigned places = DEPTH, away = 0;
    unsigned queued = 0;  // that the kernel does not know of yet
    for (unsigned i = 0; i < DEPTH; ++i) empty[i] = i;
    int error = 0;
    int64_t next = 0;
    while (true) {
        if (!error && __atomic_load_n(stop, __ATOMIC_RELAXED)) error = STOPPED;
        unsigned tail = *sq_tail;
        while (!error && places && next < count) {
            const unsigned place = empty[--places], at = tail & mask;
            of[place] = wanted[next++];
            struct io_uring_sqe *s = &sqes[at];
            memset(s, 0, sizeof *s);
            s->opcode = IORING_OP_READ;
            s->fd = fd;
            s->off = (uint64_t)page_of(t->keys[of[place]]);
            s->addr = (uint64_t)(uintptr_t)(r->room + (size_t)place * PAGE);
            s->len = PAGE;
            s->user_data = place;
            submit[at] = at;
            ++tail;
            ++queued;
            ++away;
        }
        __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
        if (!away) return error;
        const long n = syscall(__NR_io_uring_enter, r->fd, queued,
                               away < DEPTH / 8 ? away : DEPTH / 8,
                               IORING_ENTER_GETEVENTS, NULL, 0);
        if (n >= 0) {
            queued -= (unsigned)n;
        } else if (errno != EINTR && errno != EAGAIN && errno != EBUSY) {
            // Leaked on purpose: what is still on its way writes there.
            r->room = NULL;
            return error ? error : -errno;
        }
        unsigned head = *cq_head;
        const unsigned end = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
        for (; head != end; ++head) {
            const struct io_uring_cqe *c = &cqes[head & seen];
            const unsigned place = (unsigned)c->user_data;
            const int said =
                c->res < 0       ? c->res
                : c->res != PAGE ? CUT
                                 : put(t, of[place], r->room + (size_t)place * PAGE);
            if (said && !error) error = said;
            empty[places++] = place;
            --away;
        }
        __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
    }
}

// Four rings of 64 get all that the drive gives, 765,000 pages a second. More on
// their way would only let a step wait longer for its rows.
static int read_pages(int fd, const Target *t, const int32_t *wanted,
                      int64_t count, const int32_t *stop) {
    int error = 0, none = 0;
#pragma omp parallel for schedule(static, 1) num_threads(RINGS) \
    reduction(min : error) reduction(+ : none)
    for (int r = 0; r < RINGS; ++r) {
        const int64_t first = count * r / RINGS, end = count * (r + 1) / RINGS;
        Ring *ring = ring_here();
        if (!ring)
            none = 1;
        else if (first < end)
            error = ring_read(ring, fd, t, wanted + first, end - first, stop);
    }
    if (none && !error) {
        const int threads = (int)(count < 64 ? count : 64);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads) \
    reduction(min : error)
        for (int64_t k = 0; k < count; ++k) {
            _Alignas(PAGE) uint8_t data[PAGE];
            int said = STOPPED;
            if (!__atomic_load_n(stop, __ATOMIC_RELAXED))
                said = read_all(fd, data, PAGE, page_of(t->keys[wanted[k]]));
            if (!said) said = put(t, wanted[k], data);
            if (said < error) error = said;
        }
    }
    return error;
}

/// Reads BF16 rows for a step, each to its place in a table of them.
/// fd is open with O_DIRECT. Usable only on success: -1 args, -2 bounds, -3 short
/// read, -10001 inexact, -10002 nonfinite, otherwise -errno.
int rapid_ngram_places(int fd, const uint64_t *keys, const int32_t *places,
                       int64_t count, int64_t limit, uint16_t *out) {
    if (fd < 0 || !keys || !places || !out || count <= 0 || count > 1048576 ||
        limit <= 0)
        return -1;
    if (!inside(keys, count, limit)) return BOUNDS;
    static const int32_t go_on = 0;
    int32_t *all = malloc((size_t)count * sizeof *all);
    if (!all) return -ENOMEM;
    for (int32_t i = 0; i < count; ++i) all[i] = i;
    const Target target = {keys, places, NULL, out};
    const int error = read_pages(fd, &target, all, count, &go_on);
    free(all);
    return error;
}

/// Reads the rows of a chunk of a prompt, repeated keys only once.
/// Returns how many rows it has read, or an error as above; -10003 if another
/// thread has set `stop`.
int64_t rapid_ngram_table(int fd, const uint64_t *keys, int64_t count,
                          int64_t limit, const int32_t *stop, uint16_t *out) {
    if (fd < 0 || !keys || !stop || !out || count <= 0 || count > 1048576 ||
        limit <= 0)
        return -1;
    if (!inside(keys, count, limit)) return BOUNDS;
    const int bits = 64 - __builtin_clzll((uint64_t)count) + 1;
    const size_t size = (size_t)1 << bits;
    int64_t result = -ENOMEM;
    int32_t *rows = malloc((size_t)count * sizeof *rows);
    int32_t *next = malloc((size_t)count * sizeof *next);
    int32_t *seen = malloc(size * sizeof *seen);
    if (rows && next && seen) {
        memset(next, -1, (size_t)count * sizeof *next);
        memset(seen, -1, size * sizeof *seen);
        int64_t found = 0;
        for (int32_t i = 0; i < count; ++i) {
            size_t at = keys[i] * 0x9e3779b97f4a7c15u >> (64 - bits);
            while (seen[at] >= 0 && keys[seen[at]] != keys[i])
                at = (at + 1) & (size - 1);
            if (seen[at] < 0) {
                rows[found++] = seen[at] = i;
            } else {
                next[i] = next[seen[at]];
                next[seen[at]] = i;
            }
        }
        free(seen);
        seen = NULL;
        const Target target = {keys, NULL, next, out};
        const int error = read_pages(fd, &target, rows, found, stop);
        result = error ? error : found;
    }
    free(seen);
    free(next);
    free(rows);
    return result;
}
