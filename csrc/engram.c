// The rows of the n-gram table that a step needs: which of them the card has,
// which ones the host, and the others from the file.
//
// Both caches give away the row that nobody has used for the longest time, never
// one that the step itself uses. rapid_engram_step() finds a place in the cache of
// the host for what neither has, and a thread begins to read it there, first for
// the first layer. Then rapid_engram_commands() gives the card its commands, layer
// by layer, and rapid_engram_rows() what the card lacks, once it is there.
#define _GNU_SOURCE
#include "rapidtt_c.h"

#include <errno.h>
#include <immintrin.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { LAYERS = 2, ORDER = 4, HEADS = 24, WIDTH = 256 };
enum { BAD = -1, FULL = -20001, LOST = -20002 };
// The rows of a draft are asked for so long behind those of the tokens ahead of
// it, and to wake up would take the thread .1 ms.
static const int64_t AWAKE_NS = 2000000;

typedef struct Place {
    uint64_t key;
    int32_t older, newer;
    uint32_t step;
} Place;

typedef struct Slot {
    uint64_t key;
    int32_t place;  // -1: free
} Slot;

// places: a ring in the order of their use, with places[size] between the newest
// and the oldest one. slots: a key is in the first free slot from its home on.
typedef struct Cache {
    int32_t size, used;
    int shift;
    size_t mask;
    Place *places;
    Slot *slots;
    int64_t taken;  // from a key that was there before
} Cache;

static size_t home(const Cache *c, uint64_t key) {
    return key * 0x9e3779b97f4a7c15u >> c->shift;
}

static void newest(Cache *c, int32_t at) {
    Place *places = c->places, *ends = &places[c->size];
    places[at].older = ends->older;
    places[at].newer = c->size;
    places[ends->older].newer = at;
    ends->older = at;
}

static void leave(Cache *c, int32_t at) {
    const Place p = c->places[at];
    c->places[p.older].newer = p.newer;
    c->places[p.newer].older = p.older;
}

static void forget(Cache *c, uint64_t key) {
    Slot *slots = c->slots;
    const size_t mask = c->mask;
    size_t hole = home(c, key);
    while (slots[hole].key != key) hole = (hole + 1) & mask;
    // Who would not be found behind the hole goes into it.
    for (size_t i = (hole + 1) & mask; slots[i].place >= 0; i = (i + 1) & mask)
        if (((i - home(c, slots[i].key)) & mask) >= ((i - hole) & mask)) {
            slots[hole] = slots[i];
            hole = i;
        }
    slots[hole].place = -1;
}

static void cache_clear(Cache *c) {
    c->used = 0;
    c->places[c->size].older = c->places[c->size].newer = c->size;
    for (size_t i = 0; i <= c->mask; ++i) c->slots[i] = (Slot){0, -1};
}

static bool cache_init(Cache *c, int32_t size) {
    size_t many = 2;
    c->size = size;
    c->shift = 63;
    for (; many < 2 * (size_t)size; many *= 2) --c->shift;
    c->mask = many - 1;
    c->places = calloc((size_t)size + 1, sizeof *c->places);
    c->slots = malloc(many * sizeof *c->slots);
    if (!c->places || !c->slots) return false;
    cache_clear(c);
    return true;
}

static void cache_free(Cache *c) {
    free(c->places);
    free(c->slots);
}

// Most of this is not in the caches of the processor, so it hears first what comes.
static void soon(const Cache *c, uint64_t key) {
    __builtin_prefetch(&c->slots[home(c, key)]);
}

static void soon_take(const Cache *c, size_t many) {
    int32_t at = c->used < c->size ? c->size : c->places[c->size].newer;
    for (; many && at != c->size; --many, at = c->places[at].newer)
        soon(c, c->places[at].key);
}

static int32_t find(const Cache *c, uint64_t key) {
    for (size_t i = home(c, key); c->slots[i].place >= 0; i = (i + 1) & c->mask)
        if (c->slots[i].key == key) return c->slots[i].place;
    return -1;
}

// Returns whether the step has not used it before.
static bool use(Cache *c, int32_t at, uint32_t now) {
    if (c->places[at].step == now) return false;
    c->places[at].step = now;
    leave(c, at);
    newest(c, at);
    return true;
}

// Finds a place for a key that has none. Returns -1 if the step uses them all.
static int32_t take(Cache *c, uint64_t key, uint32_t now) {
    int32_t at = c->used;
    if (c->used < c->size) {
        ++c->used;
    } else {
        at = c->places[c->size].newer;
        if (c->places[at].step == now) return -1;
        forget(c, c->places[at].key);
        leave(c, at);
        ++c->taken;
    }
    size_t i = home(c, key);
    while (c->slots[i].place >= 0) i = (i + 1) & c->mask;
    c->slots[i] = (Slot){key, at};
    c->places[at].key = key;
    c->places[at].step = now;
    newest(c, at);
    return at;
}

typedef struct Layer {
    uint64_t factor[ORDER], rows[HEADS], first[HEADS];
} Layer;

typedef struct Upload {
    uint32_t address, page, step;
} Upload;

typedef struct Engram {
    uint64_t *tokens;  // compressed IDs
    int64_t token_count, pad, limit;
    Layer layer[LAYERS];
    Cache card, host;
    uint16_t *table;  // the cache of the host
    RapidEngramReadFn read;
    size_t key_count, key_room;  // of a layer of the step
    uint64_t *keys[LAYERS];
    // For a place on the card: where its row comes from in the step that takes it.
    Upload *uploads;
    uint32_t now;
    // What the thread reads, one layer after the other, and how many rows there
    // are with those of each layer.
    uint64_t *cold;
    int32_t *places;
    size_t upto[LAYERS];
    int file;
    int said[LAYERS];  // 0, or an error of the layer or of one before it
    atomic_int there;  // so many layers have their rows, or there was an error
    bool over;
    pthread_mutex_t mutex;
    pthread_cond_t change;
    pthread_t reader;
    // Of the card: rows that it had, that it got, and that a step needed twice.
    int64_t hits, misses, again;
    // Of the host: rows that the card lacked, in its memory and in the file.
    int64_t found, reads;
} Engram;

static int there_now(Engram *e, memory_order order) {
    return atomic_load_explicit(&e->there, order);
}

static int64_t clock_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static void *work(void *of) {
    Engram *e = of;
    pthread_mutex_lock(&e->mutex);
    while (true) {
        while (!e->over && there_now(e, memory_order_relaxed) >= LAYERS)
            pthread_cond_wait(&e->change, &e->mutex);
        if (e->over) break;
        int error = 0;
        for (int l = there_now(e, memory_order_relaxed); l < LAYERS; ++l) {
            pthread_mutex_unlock(&e->mutex);
            const size_t first = l ? e->upto[l - 1] : 0;
            if (!error && first < e->upto[l])
                error = e->read(e->file, e->cold + first, e->places + first,
                                (int64_t)(e->upto[l] - first), e->limit, e->table);
            e->said[l] = error;
            pthread_mutex_lock(&e->mutex);
            atomic_store_explicit(&e->there, l + 1, memory_order_release);
            pthread_cond_broadcast(&e->change);
        }
        pthread_mutex_unlock(&e->mutex);
        const int64_t end = clock_ns() + AWAKE_NS;
        while (there_now(e, memory_order_relaxed) == LAYERS && clock_ns() < end)
            for (int i = 0; i < 32; ++i) _mm_pause();
        pthread_mutex_lock(&e->mutex);
    }
    pthread_mutex_unlock(&e->mutex);
    return NULL;
}

static void wait_for(Engram *e, int layer) {
    // Spins some 100 us and more: to sleep and wake up would take as long again.
    for (int i = 0; i < 100000 && there_now(e, memory_order_acquire) <= layer; ++i)
        _mm_pause();
    if (there_now(e, memory_order_acquire) > layer) return;
    pthread_mutex_lock(&e->mutex);
    while (there_now(e, memory_order_relaxed) <= layer)
        pthread_cond_wait(&e->change, &e->mutex);
    pthread_mutex_unlock(&e->mutex);
}

// Only while the thread does not read: its rows would go to places of others.
static void forget_all(Engram *e) {
    cache_clear(&e->card);
    cache_clear(&e->host);
}

// Waits until the thread has read everything for this layer and those before it.
// Returns 0, or its error. Then neither cache can be trusted, and both are cleared.
static int wait_layer(Engram *e, int layer) {
    wait_for(e, layer);
    const int error = e->said[layer];
    if (error) {
        wait_for(e, LAYERS - 1);  // the later layers get the same error
        forget_all(e);
        memset(e->said, 0, sizeof e->said);
    }
    return error;
}

static bool reserve(Engram *e, size_t count) {
    if (count <= e->key_room) return true;
    for (int l = 0; l < LAYERS; ++l) {
        uint64_t *keys = realloc(e->keys[l], count * sizeof *keys);
        if (!keys) return false;
        e->keys[l] = keys;
    }
    uint64_t *cold = realloc(e->cold, LAYERS * count * sizeof *cold);
    if (!cold) return false;
    e->cold = cold;
    int32_t *places = realloc(e->places, LAYERS * count * sizeof *places);
    if (!places) return false;
    e->places = places;
    e->key_room = count;
    return true;
}

static bool hash_keys(Engram *e, const int64_t *last, int n) {
    for (int i = 0; i < n; ++i) {
        uint64_t id[ORDER];
        bool image = false;  // no n-gram reaches over one
        for (int j = 0; j < ORDER; ++j) {
            const int64_t t = last[(int64_t)i * ORDER + j];
            if (t < 0) return false;
            image |= t >= e->token_count;
            id[j] = e->tokens[image ? e->pad : t];
        }
        for (int l = 0; l < LAYERS; ++l) {
            const Layer *layer = &e->layer[l];
            uint64_t *keys = e->keys[l] + (size_t)i * HEADS;
            uint64_t code = id[0] * layer->factor[0];
            for (int j = 1; j < ORDER; ++j) {
                code ^= id[j] * layer->factor[j];
                const int end = j * HEADS / (ORDER - 1);
                for (int h = (j - 1) * HEADS / (ORDER - 1); h < end; ++h)
                    keys[h] = layer->first[h] + code % layer->rows[h];
            }
        }
    }
    return true;
}

static void engram_free(Engram *e) {
    for (int l = 0; l < LAYERS; ++l) free(e->keys[l]);
    free(e->cold);
    free(e->places);
    free(e->uploads);
    free(e->tokens);
    cache_free(&e->card);
    cache_free(&e->host);
    free(e);
}

static bool start(Engram *e) {
    if (pthread_mutex_init(&e->mutex, NULL)) return false;
    if (!pthread_cond_init(&e->change, NULL)) {
        if (!pthread_create(&e->reader, NULL, work, e)) return true;
        pthread_cond_destroy(&e->change);
    }
    pthread_mutex_destroy(&e->mutex);
    return false;
}

/// Makes the caches and their thread. Returns NULL on bad arguments or no memory.
/// numbers: for each layer the factors of the tokens, the last one first, for each
/// head how many rows it has, and the first of them. table: room for on_host rows.
/// limit: the rows of the file.
void *rapid_engram_new(const uint64_t *tokens, int64_t count, int64_t pad,
                       const uint64_t *numbers, int32_t on_card,
                       int32_t on_host, uint16_t *table, int64_t limit,
                       RapidEngramReadFn read_fn) {
    if (!tokens || pad < 0 || pad >= count || !numbers || on_card < 1 ||
        on_card > 65535 || on_host < 1 || !table || !read_fn)
        return NULL;
    Engram *e = calloc(1, sizeof *e);
    if (!e) return NULL;
    e->token_count = count;
    e->pad = pad;
    e->limit = limit;
    e->table = table;
    e->read = read_fn;
    e->file = -1;
    atomic_init(&e->there, LAYERS);
    memcpy(e->layer, numbers, sizeof e->layer);
    for (int l = 0; l < LAYERS; ++l)
        for (int h = 0; h < HEADS; ++h)
            if (e->layer[l].rows[h] == 0) {
                engram_free(e);
                return NULL;
            }
    e->tokens = malloc((size_t)count * sizeof *e->tokens);
    e->uploads = calloc((size_t)on_card, sizeof *e->uploads);
    if (!e->tokens || !e->uploads || !cache_init(&e->card, on_card) ||
        !cache_init(&e->host, on_host)) {
        engram_free(e);
        return NULL;
    }
    memcpy(e->tokens, tokens, (size_t)count * sizeof *e->tokens);
    if (!start(e)) {
        engram_free(e);
        return NULL;
    }
    return e;
}

/// Waits for the thread, then frees everything.
void rapid_engram_delete(void *of) {
    Engram *e = of;
    if (!e) return;
    wait_for(e, LAYERS - 1);
    pthread_mutex_lock(&e->mutex);
    e->over = true;
    pthread_mutex_unlock(&e->mutex);
    pthread_cond_broadcast(&e->change);
    pthread_join(e->reader, NULL);
    pthread_cond_destroy(&e->change);
    pthread_mutex_destroy(&e->mutex);
    engram_free(e);
}

/// Starts a step for n texts, given the last four tokens of each, last one first.
/// Returns how many rows the thread reads now, or -1 for a token below 0, -20001
/// for more rows than a cache has places, or an error of the read before this one.
int rapid_engram_step(void *of, int fd, const int64_t *tokens, int n) {
    Engram *e = of;
    if (!e) return BAD;
    const int error = wait_layer(e, LAYERS - 1);
    if (error) return error;
    if (n < 0 || (n > 0 && !tokens)) return BAD;
    const size_t key_count = (size_t)n * HEADS;
    if (!reserve(e, key_count)) return -ENOMEM;
    const uint32_t now = ++e->now;
    e->key_count = 0;  // no commands for a step that fails here
    if (!hash_keys(e, tokens, n)) return BAD;
    e->key_count = key_count;
    for (int l = 0; l < LAYERS; ++l)
        for (size_t i = 0; i < key_count; ++i) {
            soon(&e->card, e->keys[l][i]);
            soon(&e->host, e->keys[l][i]);
        }
    // First what is there already, so that nothing takes its place.
    size_t cold = 0;
    for (int l = 0; l < LAYERS; ++l) {
        for (size_t i = 0; i < key_count; ++i) {
            const uint64_t key = e->keys[l][i];
            int32_t at;
            if ((at = find(&e->card, key)) >= 0)
                use(&e->card, at, now);
            else if ((at = find(&e->host, key)) >= 0)
                e->found += use(&e->host, at, now);
            else
                e->cold[cold++] = key;
        }
        e->upto[l] = cold;
    }
    soon_take(&e->host, cold);
    soon_take(&e->card, cold);
    size_t count = 0, from = 0;
    for (int l = 0; l < LAYERS; ++l) {
        for (; from < e->upto[l]; ++from) {
            const uint64_t key = e->cold[from];
            if (find(&e->host, key) >= 0) continue;  // twice in this step
            const int32_t row = take(&e->host, key, now);
            if (row < 0) {
                // The rows that have a place by now will never be read.
                forget_all(e);
                e->key_count = 0;
                return FULL;
            }
            e->cold[count] = key;
            e->places[count++] = row;
        }
        e->upto[l] = count;
    }
    e->reads += (int64_t)count;
    if (count) {
        e->file = fd;
        // Without rows for the first layer nobody waits for the thread.
        pthread_mutex_lock(&e->mutex);
        atomic_store_explicit(&e->there, e->upto[0] ? 0 : 1, memory_order_release);
        pthread_mutex_unlock(&e->mutex);
        pthread_cond_broadcast(&e->change);
    }
    return (int)count;
}

/// Writes the commands [n][24][2] for rows of the step, from `begin` on.
/// Two words: a buffer, and a page of it in the lower half. In the upper half the
/// place on the card where the row goes as well, plus one. What the card lacks
/// comes in the pages of `upload`, `wanted`: their places in the cache of the host.
/// Returns how many, or an error.
int rapid_engram_commands(void *of, int l, int begin, int n, uint32_t cache,
                          uint32_t upload, uint32_t *words, int32_t *wanted) {
    Engram *e = of;
    if (!e || !words || !wanted || l < 0 || l >= LAYERS || begin < 0 ||
        n < 1 || ((size_t)begin + (size_t)n) * HEADS > e->key_count)
        return BAD;
    const uint32_t now = e->now;
    const uint64_t *keys = e->keys[l] + (size_t)begin * HEADS;
    int pages = 0;
    for (size_t i = 0; i < (size_t)n * HEADS; ++i, words += 2) {
        int32_t at = find(&e->card, keys[i]);
        if (at < 0) {
            const int32_t row = find(&e->host, keys[i]);
            if (row < 0) return LOST;
            if (pages >= 65536) return BAD;
            if ((at = take(&e->card, keys[i], now)) < 0) {
                // The caller drops these commands, so no row gets to its place.
                cache_clear(&e->card);
                return FULL;
            }
            use(&e->host, row, now);
            e->uploads[at] = (Upload){upload, (uint32_t)pages, now};
            words[0] = upload;
            words[1] = (uint32_t)(at + 1) << 16 | (uint32_t)pages;
            wanted[pages++] = row;
        } else if (e->uploads[at].step == now) {
            words[0] = e->uploads[at].address;
            words[1] = e->uploads[at].page;
            ++e->again;
        } else {
            use(&e->card, at, now);
            words[0] = cache;
            words[1] = (uint32_t)at;
            ++e->hits;
        }
    }
    e->misses += pages;
    return pages;
}

/// Copies rows of the cache of the host once those of the layer are there.
int rapid_engram_rows(void *of, int layer, const int32_t *wanted, int count,
                      uint16_t *out) {
    Engram *e = of;
    if (!e || layer < 0 || layer >= LAYERS || count < 0 ||
        (count > 0 && (!wanted || !out)))
        return BAD;
    for (int i = 0; i < count; ++i)
        if (wanted[i] < 0 || wanted[i] >= e->host.size) return BAD;
    const int error = wait_layer(e, layer);
    if (error) return error;
    for (int i = 0; i < count; ++i)
        memcpy(out + (size_t)i * WIDTH, e->table + (size_t)wanted[i] * WIDTH,
               WIDTH * sizeof *out);
    return 0;
}

/// Waits until the thread has read everything. Returns 0, or its error.
int rapid_engram_wait(void *of) {
    if (!of) return BAD;
    return wait_layer(of, LAYERS - 1);
}

/// Writes seven counts: hits, misses, again, taken, rows on the card, found, reads.
void rapid_engram_counts(void *of, int64_t *out) {
    const Engram *e = of;
    if (!e || !out) return;
    const int64_t all[] = {e->hits,      e->misses, e->again, e->card.taken,
                           e->card.used, e->found,  e->reads};
    memcpy(out, all, sizeof all);
}
