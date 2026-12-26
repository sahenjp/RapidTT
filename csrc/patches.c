// Host side of the image encoder: patches as BF16 rows or 32x32 tiles, and the
// plan that shares the rows of its attention among the cores.
#include "rapidtt_c.h"
#include "internal.h"

#include <errno.h>
#include <immintrin.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

enum {
    PART = 256,  // patches for a thread at least: 0.1 ms
    MOST_THREADS = 4,
    HALF = 16,
    FACE = HALF * HALF,
    TILE = 32,
};

static inline int64_t max_i64(int64_t a, int64_t b) { return a < b ? b : a; }

static int threads_for(int64_t parts) {
    return (int)(parts < 1 ? 1 : parts > MOST_THREADS ? MOST_THREADS : parts);
}

static void zero(uint16_t *out, int64_t count) {
    if (count > 0) memset(out, 0, (size_t)count * sizeof *out);
}

static void clear_other_rows(int64_t first, int64_t n, int64_t size,
                             int64_t width, uint16_t *out) {
    zero(out, first * width);
    zero(out + (first + n) * width, (size - first - n) * width);
}

// Writes the red of a patch in reading order, then its green, then its blue.
static void colors_u8(const uint8_t *at, const uint16_t *levels, int64_t line,
                      int64_t side, uint16_t *out) {
    for (int64_t y = 0; y < side; ++y, at += line)
        for (int64_t x = 0; x < side; ++x)
            for (int64_t c = 0; c < 3; ++c)
                out[(c * side + y) * side + x] = levels[at[3 * x + c]];
}

static void colors_u16(const uint16_t *at, int64_t line, int64_t side,
                       uint16_t *out) {
    for (int64_t y = 0; y < side; ++y, at += line)
        for (int64_t x = 0; x < side; ++x)
            for (int64_t c = 0; c < 3; ++c)
                out[(c * side + y) * side + x] = at[3 * x + c];
}

// Locates 16 numbers of a row within its tiles of four 16x16 faces.
static inline uint16_t *piece_at(uint16_t *out, int64_t pieces, int64_t row,
                                 int64_t piece) {
    const int64_t tile = row / TILE * (pieces / 2) + piece / 2;
    const int64_t face = tile * 4 + row % TILE / HALF * 2 + piece % 2;
    return out + face * FACE + row % HALF * HALF;
}

static void clear_other_pieces(int64_t first, int64_t n, int64_t size,
                               int64_t pieces, uint16_t *out) {
    for (int64_t row = 0; row < size; ++row) {
        if (row == first) row += n;
        for (int64_t piece = 0; piece < pieces && row < size; ++piece)
            zero(piece_at(out, pieces, row, piece), HALF);
    }
}

// Maps eight bytes to BF16 bits from -1 to 1, rounding to nearest even.
static inline __m256i level(__m128i eight) {
    __m256 x = _mm256_div_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(eight)),
                             _mm256_set1_ps(255));
    // Keep these steps apart: the releases round after each of them.
    x = _mm256_sub_ps(x, _mm256_set1_ps(.5f));
    x = _mm256_add_ps(x, x);
    return rapid_bf16_rne(x);
}

static inline void piece_u8(const uint8_t *from, uint16_t *to) {
    const __m128i x = _mm_loadu_si128((const __m128i *)from);
    const __m256i both =
        _mm256_packus_epi32(level(x), level(_mm_srli_si128(x, 8)));
    _mm256_storeu_si256((__m256i *)to, _mm256_permute4x64_epi64(both, 0xd8));
}

static void pixel_tiles(const void *pixels, int64_t bytes, int64_t columns,
                        int64_t side, const int64_t *row, const int64_t *column,
                        int64_t first, int64_t n, int64_t size, uint16_t *out) {
    const int64_t numbers = 3 * side, line = numbers * columns;
    const int64_t across = (numbers + HALF - 1) / HALF, rest = numbers % HALF;
    const int64_t pieces = side * across;
    clear_other_pieces(first, n, size, pieces, out);
#pragma omp parallel for schedule(static) num_threads(threads_for(n / PART))
    for (int64_t i = 0; i < n; ++i)
        for (int64_t p = 0; p < pieces; ++p) {
            uint16_t *to = piece_at(out, pieces, first + i, p);
            const int64_t at = (row[i] * side + p / across) * line +
                               column[i] * numbers + p % across * HALF;
            const uint8_t *from = (const uint8_t *)pixels + at * bytes;
            // The pixels behind a line belong to others, or are not there.
            const int64_t count = rest && p % across == across - 1 ? rest : HALF;
            if (bytes == 2) {
                memcpy(to, from, (size_t)count * 2);
            } else if (count == HALF) {
                piece_u8(from, to);
            } else {
                uint8_t some[HALF] = {0};
                memcpy(some, from, (size_t)count);
                piece_u8(some, to);
            }
            zero(to + count, HALF - count);
        }
}

/// Writes patches as BF16 rows [size, width], zeros where no patch is.
/// With levels the pixels are bytes, and levels has their BF16 values.
int rapid_patches(const void *pixels, const uint16_t *levels, int64_t columns,
                  int64_t side, const int64_t *row, const int64_t *column,
                  int64_t first, int64_t n, int64_t size, int64_t width,
                  uint16_t *out) {
    const int64_t numbers = 3 * side * side, line = 3 * side * columns;
    if (!pixels || !row || !column || !out || side < 1 || first < 0 || n < 0 ||
        first + n > size || width < numbers)
        return -1;
    clear_other_rows(first, n, size, width, out);
#pragma omp parallel for schedule(static) num_threads(threads_for(n / PART))
    for (int64_t i = 0; i < n; ++i) {
        uint16_t *to = out + (first + i) * width;
        const int64_t at = row[i] * side * line + column[i] * side * 3;
        if (levels)
            colors_u8((const uint8_t *)pixels + at, levels, line, side, to);
        else
            colors_u16((const uint16_t *)pixels + at, line, side, to);
        zero(to + numbers, width - numbers);
    }
    return 0;
}

/// Joins the place of each patch down and across into rows [size, width].
/// Where one of the two has numbers, the other one must have zeros.
int rapid_places(const uint16_t *down, const uint16_t *across,
                 const int64_t *row, const int64_t *column, int64_t first,
                 int64_t n, int64_t size, int64_t width, uint16_t *out) {
    if (!down || !across || !row || !column || !out || first < 0 || n < 0 ||
        first + n > size || width < 1)
        return -1;
    clear_other_rows(first, n, size, width, out);
#pragma omp parallel for schedule(static) num_threads(threads_for(n / PART))
    for (int64_t i = 0; i < n; ++i) {
        const uint16_t *a = down + row[i] * width;
        const uint16_t *b = across + column[i] * width;
        uint16_t *to = out + (first + i) * width;
        for (int64_t k = 0; k < width; ++k) to[k] = a[k] | b[k];
    }
    return 0;
}

/// Writes patches line by line as tiles, each line padded to a whole piece.
/// @param bytes - Of a pixel's number: 2 for BF16, 1 for 0 to 255.
int rapid_pixels(const void *pixels, int64_t bytes, int64_t columns,
                 int64_t side, const int64_t *row, const int64_t *column,
                 int64_t first, int64_t n, int64_t size, uint16_t *out) {
    if (!pixels || !row || !column || !out || side < 1 ||
        side * ((3 * side + HALF - 1) / HALF) % 2 || first < 0 || n < 0 ||
        first + n > size || size % TILE || (bytes != 1 && bytes != 2))
        return -1;
    pixel_tiles(pixels, bytes, columns, side, row, column, first, n, size, out);
    return 0;
}

/// Writes what rapid_places() does, but as tiles.
int rapid_turns(const uint16_t *down, const uint16_t *across,
                const int64_t *row, const int64_t *column, int64_t first,
                int64_t n, int64_t size, int64_t width, uint16_t *out) {
    if (!down || !across || !row || !column || !out || first < 0 || n < 0 ||
        first + n > size || size % TILE || width < TILE || width % TILE)
        return -1;
    const int64_t pieces = width / HALF;
    clear_other_pieces(first, n, size, pieces, out);
#pragma omp parallel for schedule(static) num_threads(threads_for(n / PART))
    for (int64_t i = 0; i < n; ++i)
        for (int64_t p = 0; p < pieces; ++p) {
            const uint16_t *a = down + row[i] * width + p * HALF;
            const uint16_t *b = across + column[i] * width + p * HALF;
            uint16_t *to = piece_at(out, pieces, first + i, p);
            for (int64_t k = 0; k < HALF; ++k) to[k] = a[k] | b[k];
        }
    return 0;
}

/// Gathers rows index[0..n) of `from`, which has `rows` rows.
int rapid_tokens(const uint16_t *from, int64_t rows, const int64_t *index,
                 int64_t n, int64_t width, uint16_t *out) {
    if (!from || !index || !out || width < 1) return -1;
    for (int64_t i = 0; i < n; ++i)
        if (index[i] < 0 || index[i] >= rows) return -1;
#pragma omp parallel for schedule(static) num_threads(threads_for(n * width >> 18))
    for (int64_t i = 0; i < n; ++i)
        memcpy(out + i * width, from + index[i] * width,
               (size_t)width * sizeof *out);
    return 0;
}

// The rows of all heads stand one behind the other, and each core gets a fair
// share of the next ones, in as many passes as its room demands. In a pass the
// first core with a head and window reads the keys, and the others take them
// from core to core as a binary tree. A core that gives keys begins with these,
// so that no two cores wait for each other.

typedef struct Window {
    int64_t first, rows, keys, zero;
    const int64_t *ranges;
    int64_t count;
} Window;

typedef struct Piece {
    int64_t head, window, first, rows;
} Piece;

typedef struct Page {
    uint32_t *words;
    int64_t used, room;
} Page;

typedef struct Core {
    int64_t rows;
    int64_t before;  // blocks that it has had in the passes so far
    int64_t once;    // blocks in this pass, each time
    int64_t lead, giver, takers;
    int64_t begin, count, now_count;  // its pieces, and those of this pass
    Page page;
} Core;

static const int64_t NO_TILE = 0xffffffff;
// Work that is as much as so many keys: the end of a row, and one more piece.
enum { AGAIN = 8, ACROSS = 16 };

static int64_t work(const Window *w) { return (w->keys + 3) / 4 * 4 + AGAIN; }

// Finds tile 0 of the keys in a window: all of the first range come first, then
// a block of each other one in turn.
static int64_t zero_of(const Window *w, int64_t block) {
    const int64_t *range = w->ranges;
    if (range[1] == 0) return 0;
    int64_t before = range[2] - range[1];
    for (int64_t r = 1; r < w->count; ++r) {
        range += 4;
        if (range[1] == 0) return before;
        before += rapid_min_i64(block, range[2] - range[1]);
    }
    return NO_TILE;
}

// Gives each core pieces with no more work than `limit`. Returns whether that
// is enough for all rows. Writes them only if `out`.
static bool share(const Window *windows, int64_t window_count, int64_t heads,
                  int64_t core_count, int64_t limit, Core *cores, Piece *out) {
    int64_t core = 0, used = 0, pieces = 0, all = 0;
    for (int64_t h = 0; h < heads; ++h)
        for (int64_t w = 0; w < window_count; ++w)
            for (int64_t at = 0; at < windows[w].rows;) {
                const int64_t each = work(&windows[w]);
                const int64_t start = used + (pieces ? ACROSS : 0);
                const int64_t fits = (limit - start) / each;
                if (start >= limit || fits < 1) {
                    if (!pieces || ++core == core_count) return false;
                    used = pieces = 0;
                    continue;
                }
                const int64_t n = rapid_min_i64(fits, windows[w].rows - at);
                if (out) {
                    if (!pieces) cores[core].begin = all;
                    out[all] = (Piece){h, w, at, n};
                    ++cores[core].count;
                }
                used = start + n * each;
                at += n;
                ++pieces;
                ++all;
            }
    return true;
}

static bool same(const Piece *a, const Piece *b) {
    return a->head == b->head && a->window == b->window;
}

// Counts the words behind the room, too: the caller learns how many it needs.
static inline void push(Page *page, int64_t value) {
    if (page->used < page->room) page->words[page->used] = (uint32_t)value;
    ++page->used;
}

static int64_t blocks_of(const Window *windows, const Piece *p, int64_t block) {
    return (windows[p->window].keys + block - 1) / block;
}

static bool plan_pass(const Window *windows, Core *cores, int64_t core_count,
                      const Piece *pieces, Piece *now, int64_t block,
                      int64_t pass, int64_t passes) {
    for (int64_t c = 0; c < core_count; ++c) {
        Core *core = &cores[c];
        const int64_t from = core->rows * pass / passes;
        const int64_t to = core->rows * (pass + 1) / passes;
        core->now_count = 0;
        for (int64_t i = 0, at = 0; i < core->count; ++i) {
            const Piece *p = &pieces[core->begin + i];
            const int64_t a = max_i64(from, at), b = rapid_min_i64(to, at + p->rows);
            if (a < b)
                now[core->begin + core->now_count++] =
                    (Piece){p->head, p->window, p->first + a - at, b - a};
            at += p->rows;
        }
        core->takers = 0;
    }
    for (int64_t c = 0; c < core_count; ++c) {
        Core *core = &cores[c];
        core->lead = core->giver = c;
        if (!c || !core->now_count || !core[-1].now_count) continue;
        const Core *left = core - 1;
        if (same(&now[core->begin], &now[left->begin + left->now_count - 1])) {
            core->lead = left->now_count == 1 ? left->lead : c - 1;
            core->giver = core->lead + (c - core->lead - 1) / 2;
            ++cores[core->giver].takers;
        }
    }
    for (int64_t c = 0; c < core_count; ++c) {
        Core *core = &cores[c];
        Piece *mine = now + core->begin;
        // The piece that others wait for, always the last one, comes first.
        if (core->takers && core->now_count > 1) {
            const Piece last = mine[core->now_count - 1];
            memmove(mine + 1, mine, (size_t)(core->now_count - 1) * sizeof *mine);
            mine[0] = last;
        }
        core->once = 0;
        for (int64_t i = 0; i < core->now_count; ++i)
            core->once += blocks_of(windows, &mine[i], block);
    }
    for (int64_t c = 0; c < core_count; ++c) {
        Core *core = &cores[c];
        Page *page = &core->page;
        const Piece *mine = now + core->begin;
        const Core *giver = &cores[core->giver];
        push(page, core->now_count);
        for (int64_t i = 0; i < core->now_count; ++i) {
            const Piece *p = &mine[i];
            const Window *w = &windows[p->window];
            const int64_t blocks = blocks_of(windows, p, block);
            const bool takes = giver != core && same(p, &now[giver->begin]);
            const bool gives = core->takers && i == 0;
            // With other counts its blocks would not be equally far apart.
            if (gives && blocks > 2)
                for (int64_t k = 0; k < core->now_count; ++k)
                    if (blocks_of(windows, &mine[k], block) != blocks)
                        return false;
            push(page, p->head);
            push(page, w->first + p->first);
            push(page, p->rows);
            push(page, w->keys);
            push(page, w->zero);
            push(page, takes ? 1 + core->giver : 0);
            push(page, takes ? giver->before : 0);
            push(page, takes ? giver->now_count : 0);
            push(page, takes ? giver->once : 0);
            push(page, gives ? core->takers : 0);
            push(page, w->count);
            for (int64_t r = 0; r < w->count; ++r)
                for (int64_t k = 1; k < 4; ++k) push(page, w->ranges[4 * r + k]);
        }
    }
    return true;
}

static void *array(int64_t count, size_t size) {
    return calloc(count > 0 ? (size_t)count : 1, size);
}

/// Plans which rows of which heads each core computes, and whence its keys come.
/// Rows [first, last) of a card. entries [count, 4]: the row behind some rows,
/// the first tile of keys that they see, the one behind the last, who sends them.
/// Returns the words that a core needs at most; if more than `words`, or on a
/// negative error, `out` [cores, words] is left as it was.
int rapid_attention(const int64_t *entries, int64_t count, int64_t first,
                    int64_t last, int64_t heads, int64_t cores, int64_t most,
                    int64_t block, int64_t hidden, int64_t times, int64_t words,
                    uint32_t *out) {
    if (!entries || count < 0 || (words > 0 && !out) || heads < 1 || cores < 1 ||
        most < 1 || block < 1 || times < 1 || first < 0 || last < first)
        return -1;
    int64_t result = -ENOMEM;
    const int64_t room = max_i64(words, 0);
    Piece *pieces = NULL, *now = NULL;
    uint32_t *pages = NULL;
    int64_t size;
    Window *windows = array(count, sizeof *windows);
    Core *plan = array(cores, sizeof *plan);
    if (!windows || !plan) goto done;

    int64_t window_count = 0, total = 0, largest = 0;
    for (int64_t i = 0, before = 0; i < count;) {
        const int64_t end = entries[4 * i], from = max_i64(before, first);
        Window w = {from, rapid_min_i64(end, last) - from, 0, 0, entries + 4 * i, 0};
        for (; i < count && entries[4 * i] == end; ++i, ++w.count) {
            if (entries[4 * i + 2] <= entries[4 * i + 1]) {
                result = -1;
                goto done;
            }
            w.keys += entries[4 * i + 2] - entries[4 * i + 1];
        }
        w.zero = zero_of(&w, block);
        before = end;
        if (w.rows < 1) continue;
        windows[window_count++] = w;
        total += heads * w.rows * work(&w);
        largest = max_i64(largest, work(&w));
    }
    // A piece ends with its head and window, or with its core.
    if (__builtin_mul_overflow(window_count, heads, &size) ||
        __builtin_add_overflow(size, cores, &size))
        goto done;
    pieces = array(size, sizeof *pieces);
    now = array(size, sizeof *now);
    if (__builtin_mul_overflow(cores, room, &size)) goto done;
    pages = array(size, sizeof *pages);
    if (!pieces || !now || !pages) goto done;

    int64_t low = max_i64(largest, (total + cores - 1) / cores), high = low;
    while (!share(windows, window_count, heads, cores, high, NULL, NULL))
        high += low;
    while (low < high) {  // the least share with which all rows have a core
        const int64_t middle = (low + high) / 2;
        if (share(windows, window_count, heads, cores, middle, NULL, NULL))
            high = middle;
        else
            low = middle + 1;
    }
    share(windows, window_count, heads, cores, high, plan, pieces);

    int64_t passes = 1;
    for (int64_t c = 0; c < cores; ++c) {
        for (int64_t i = 0; i < plan[c].count; ++i)
            plan[c].rows += pieces[plan[c].begin + i].rows;
        passes = max_i64(passes, (plan[c].rows + most - 1) / most);
    }
    for (int64_t c = 0; c < cores; ++c) {
        plan[c].page = (Page){pages + c * room, 0, room};
        push(&plan[c].page, passes);
        push(&plan[c].page, hidden);
    }
    for (int64_t pass = 0; pass < passes; ++pass) {
        if (!plan_pass(windows, plan, cores, pieces, now, block, pass, passes)) {
            result = -1;
            goto done;
        }
        for (int64_t c = 0; c < cores; ++c)
            plan[c].before += times * plan[c].once;
    }
    result = 0;
    for (int64_t c = 0; c < cores; ++c)
        result = max_i64(result, plan[c].page.used);
    if (result <= words && words > 0)
        memcpy(out, pages, (size_t)(cores * words) * sizeof *out);
done:
    free(pages);
    free(now);
    free(pieces);
    free(plan);
    free(windows);
    return (int)result;
}
