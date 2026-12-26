// Experts some of whose inner values do nothing: their column of `down` is 0 in
// the release, and a card needs neither that column nor their row of `up`.
//
// In mxfp4 an exponent is for 32 inputs of an output, in a tile for 16. So the
// inner values that are left go into groups of 16, and where a group has some of
// several blocks, it gets the exponent with the least error for each output.
#include "rapidtt_c.h"
#include "internal.h"

#include <errno.h>
#include <immintrin.h>
#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

// An exponent can be DEEPEST below that of its group or more, or up to WAYS-1
// above it: the group has the largest one, or one or two less.
enum {
    SIDE = 32,
    LINE = 16,
    TILE_BYTES = 576,
    BFP2_BYTES = 320,
    DEEPEST = 7,
    WAYS = 3,
    DEPTHS = DEEPEST + WAYS,
    NOBODY = 0xffff,
};

static const float scale_of[WAYS] = {1, 1 / 4.f, 1 / 16.f};
// By the codes of a tile: 5 is -.5 and 7 is 1.5, and 8 more changes the sign.
static const float worth[16] = {0, 1,  2,  3,  4,  -.5f, 6,  1.5f,
                                0, -1, -2, -3, -4, .5f,  -6, -1.5f};
static const float steps[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
static const uint8_t code_of[2][8] = {  // [negative][step]
    {0, 13, 1, 7, 2, 3, 4, 6},
    {0, 5, 9, 15, 10, 11, 12, 14}};

// By [depth][code]: the next values below and above one of a block whose exponent
// is so far below that of its group, how far they are in units of the group
// (below <= 0 <= above), and the square of the smaller distance.
static struct {
    uint8_t low[DEPTHS][16], high[DEPTHS][16];
    float below[DEPTHS][16], above[DEPTHS][16], error[DEPTHS][16];
} table;

static inline int min_int(int a, int b) { return b < a ? b : a; }
static inline int max_int(int a, int b) { return a < b ? b : a; }

__attribute__((constructor)) static void fill_table(void) {
    for (int d = 0; d < DEPTHS; ++d)
        for (int c = 0; c < 16; ++c) {
            const float x = ldexpf(worth[c], -(d - WAYS + 1)), size = fabsf(x);
            int k = 0;
            while (k < 7 && steps[k + 1] <= size) ++k;
            const int up = steps[k] == size || k == 7 ? k : k + 1;
            const bool negative = x < 0;
            const uint8_t near = code_of[negative][k];
            const uint8_t far = code_of[negative][up];
            const uint8_t low = negative ? far : near;
            const uint8_t high = negative ? near : far;
            const float below = worth[low] - x, above = worth[high] - x;
            const float a = fabsf(below), b = fabsf(above), e = b < a ? b : a;
            table.low[d][c] = low;
            table.high[d][c] = high;
            table.below[d][c] = below;
            table.above[d][c] = above;
            table.error[d][c] = e * e;
        }
}

static inline int depth_of(int group, int one) {
    return min_int(group - one + WAYS - 1, DEPTHS - 1);
}

// Returns 2^k, for k from -126 on.
static inline float power(int k) {
    const uint32_t bits = (uint32_t)(max_int(k, -126) + 127) << 23;
    float x;
    memcpy(&x, &bits, sizeof x);
    return x;
}

// The codes of `down` [inputs][outputs], and the exponents of its blocks
// [inputs/16][outputs].
typedef struct Open {
    uint8_t *code, *exponent;
    int64_t outputs;
} Open;

static void open_free(Open *x) {
    free(x->code);
    free(x->exponent);
}

// down: tiles [inputs/32][outputs/32]
static bool open_down(const uint8_t *down, int64_t inputs, int64_t outputs,
                      Open *x) {
    const size_t blocks = (size_t)(inputs / LINE * outputs);
    x->outputs = outputs;
    x->code = malloc(blocks * LINE + 1);
    x->exponent = malloc(blocks + 1);
    if (!x->code || !x->exponent) return false;
    for (int64_t i = 0; i < inputs / SIDE; ++i)
        for (int64_t j = 0; j < outputs / SIDE; ++j) {
            const uint8_t *tile = down + (i * (outputs / SIDE) + j) * TILE_BYTES;
            for (int64_t g = 0; g < 64; ++g) {
                const int64_t output = j * SIDE + g / 32 * 16 + g % 16;
                const int64_t first = i * SIDE + g / 16 % 2 * LINE;
                x->exponent[first / LINE * outputs + output] = tile[g];
                const uint8_t *from = tile + 64 + 8 * g;
                for (int64_t k = 0; k < LINE; ++k)
                    x->code[(first + k) * outputs + output] =
                        from[k / 2] >> k % 2 * 4 & 15;
            }
        }
    return true;
}

static inline const uint8_t *codes(const Open *x, int64_t input) {
    return x->code + input * x->outputs;
}

static inline const uint8_t *exponents(const Open *x, int64_t input) {
    return x->exponent + input / LINE * x->outputs;
}

// Finds the largest exponent of those inputs that are not 0, for every output.
static void largest(const Open *x, const uint16_t *who, int64_t count,
                    uint8_t *restrict most) {
    memset(most, 0, (size_t)x->outputs);
    for (int64_t k = 0; k < count; ++k) {
        if (who[k] == NOBODY) continue;
        const uint8_t *code = codes(x, who[k]), *exponent = exponents(x, who[k]);
        for (int64_t o = 0; o < x->outputs; ++o) {
            const uint8_t e = code[o] & 7 ? exponent[o] : 0;
            most[o] = most[o] < e ? e : most[o];
        }
    }
}

// off[way][output] += the errors of these inputs if the group has the exponent
// most-way, in units of 4^most.
static void errors(const Open *x, const uint16_t *who, int64_t count,
                   const uint8_t *most, float *off) {
    for (int64_t k = 0; k < count; ++k) {
        if (who[k] == NOBODY) continue;
        const uint8_t *code = codes(x, who[k]), *exponent = exponents(x, who[k]);
        for (int way = 0; way < WAYS; ++way) {
            float *to = off + way * x->outputs;
            for (int64_t o = 0; o < x->outputs; ++o)
                if (code[o] & 7)
                    to[o] += scale_of[way] *
                             table.error[depth_of(most[o] - way, exponent[o])]
                                        [code[o]];
        }
    }
}

// Inputs that share an exponent: the largest one for every output, and the error
// with another one, [depth][output] in units of the square of that one. The
// errors of two of them add up to that of both.
typedef struct Some {
    int count;
    uint16_t who[LINE];
    uint8_t *most;
    float *off;
} Some;

static void some_fill(Some *s, const Open *x) {
    const int64_t outputs = x->outputs;
    memset(s->off, 0, (size_t)(DEPTHS * outputs) * sizeof *s->off);
    largest(x, s->who, s->count, s->most);
    for (int k = 0; k < s->count; ++k) {
        const uint8_t *code = codes(x, s->who[k]);
        const uint8_t *exponent = exponents(x, s->who[k]);
        for (int d = 0; d < DEPTHS; ++d)
            for (int64_t o = 0; o < outputs; ++o)
                if (code[o] & 7)
                    s->off[d * outputs + o] +=
                        table.error[min_int(d + s->most[o] - exponent[o],
                                            DEPTHS - 1)][code[o]];
    }
}

// Returns the error if both have one exponent, the best one for each output.
static double both(const Some *a, const Some *b, int64_t outputs, float share) {
    const uint8_t *restrict a_most = a->most, *restrict b_most = b->most;
    const float *restrict a_off = a->off, *restrict b_off = b->off;
    double sum = 0;
#pragma omp simd reduction(+ : sum)
    for (int64_t o = 0; o < outputs; ++o) {
        const int most = max_int(a_most[o], b_most[o]);
        float least = 1e30f;
        for (int way = 0; way < WAYS; ++way) {
            const int da = min_int(most - way - a_most[o] + WAYS - 1, DEPTHS - 1);
            const int db = min_int(most - way - b_most[o] + WAYS - 1, DEPTHS - 1);
            const float off = scale_of[way] * (a_off[da * outputs + o] +
                                               share * b_off[db * outputs + o]);
            least = off < least ? off : least;
        }
        sum += least * power(2 * (most - 127));
    }
    return sum;
}

// In place: an entry of `a` depends only on those of its depth and deeper ones.
static void join(Some *a, const Some *b, int64_t outputs) {
    memcpy(a->who + a->count, b->who, (size_t)b->count * sizeof *b->who);
    a->count += b->count;
    for (int64_t o = 0; o < outputs; ++o) {
        const int most = max_int(a->most[o], b->most[o]);
        const int up_a = most - a->most[o], up_b = most - b->most[o];
        a->most[o] = (uint8_t)most;
        for (int d = 0; d < DEPTHS; ++d)
            a->off[d * outputs + o] =
                a->off[min_int(d + up_a, DEPTHS - 1) * outputs + o] +
                b->off[min_int(d + up_b, DEPTHS - 1) * outputs + o];
    }
}

static void some_erase(Some *rest, int64_t *count, int64_t at) {
    --*count;
    memmove(rest + at, rest + at + 1, (size_t)(*count - at) * sizeof *rest);
}

/// Finds which inner value stands where, so that `down` changes least.
/// slots [groups*16] get their numbers, or 0xffff where nobody is.
/// down: the tiles of an expert, [inner/32][outputs/32].
/// Returns the error as a part of the sum of squares, or a negative number: -2
/// if there are not slots enough for all that do something.
double rapid_nn_order(const uint8_t *down, int64_t inner, int64_t outputs,
                      int64_t groups, uint16_t *slots) {
    if (!down || !slots || inner < SIDE || inner % SIDE || outputs < SIDE ||
        outputs % SIDE || groups < 0 || inner >= NOBODY)
        return -1;
    double result = -ENOMEM;
    // One more for the part of a block that goes into a group.
    const int64_t blocks = inner / SIDE;
    const size_t each = (size_t)((blocks + 1) * outputs);
    Open x = {0};
    uint8_t *live = calloc((size_t)inner, 1);
    Some *rest = malloc((size_t)(blocks + 1) * sizeof *rest);
    float *offs = malloc(each * DEPTHS * sizeof *offs + 1);
    uint8_t *mosts = malloc(each + 1);
    if (!live || !rest || !offs || !mosts || !open_down(down, inner, outputs, &x))
        goto done;
    result = -2;

    double all = 0;
    for (int64_t i = 0; i < inner; ++i) {
        const uint8_t *code = codes(&x, i), *exponent = exponents(&x, i);
        for (int64_t o = 0; o < outputs; ++o)
            if (code[o] & 7) {
                live[i] = 1;
                all += ldexpf(worth[code[o]] * worth[code[o]],
                              2 * (exponent[o] - 127));
            }
    }
    if (groups > 0) memset(slots, 0xff, (size_t)(groups * LINE) * sizeof *slots);
    Some part = {0, {0}, mosts + blocks * outputs, offs + blocks * DEPTHS * outputs};
    int64_t rests = 0, made = 0, left = 0;
    for (int64_t b = 0; b < blocks; ++b) {
        uint16_t who[SIDE];
        int count = 0, from = 0;
        for (int64_t i = b * SIDE; i < (b + 1) * SIDE; ++i)
            if (live[i]) who[count++] = (uint16_t)i;
        for (; count - from >= LINE; from += LINE) {  // of one block: no change
            if (made == groups) goto done;
            memcpy(slots + LINE * made++, who + from, LINE * sizeof *who);
        }
        count -= from;
        left += count;
        if (!count) continue;
        Some *s = &rest[rests];
        s->count = count;
        s->most = mosts + rests * outputs;
        s->off = offs + rests * DEPTHS * outputs;
        memcpy(s->who, who + from, (size_t)count * sizeof *who);
        some_fill(s, &x);
        ++rests;
    }
    int64_t spare = (groups - made) * LINE - left;  // slots that nobody needs
    if (spare < 0) goto done;
    double error = 0;
    while (rests) {
        // The largest one begins, and gets those that fit best to it. As long as
        // there are slots to spare, one that is nearly full stays alone.
        int64_t first = 0;
        for (int64_t k = 1; k < rests; ++k)
            if (rest[k].count > rest[first].count) first = k;
        Some group = rest[first];
        some_erase(rest, &rests, first);
        double now = 0;
        int64_t room = LINE - group.count;
        if (rests <= groups - made - 1) {  // a group for each of the others
            spare -= room;
            room = 0;
        }
        while (room && rests) {
            if (room <= 2 && spare >= room) {
                spare -= room;
                break;
            }
            int64_t best = 0;
            double least = 0;
            for (int64_t k = 0; k < rests; ++k) {
                const int64_t n = rapid_min_i64(room, rest[k].count);
                const float share = (float)n / (float)rest[k].count;
                const double c =
                    (both(&group, &rest[k], outputs, share) - now) / (double)n;
                if (!k || c < least) {
                    best = k;
                    least = c;
                }
            }
            Some *b = &rest[best];
            const int n = (int)rapid_min_i64(room, b->count);
            if (n < b->count) {
                part.count = n;
                memcpy(part.who, b->who, (size_t)n * sizeof *part.who);
                some_fill(&part, &x);
                b->count -= n;
                memmove(b->who, b->who + n, (size_t)b->count * sizeof *b->who);
                some_fill(b, &x);
                now = both(&group, &part, outputs, 1);
                join(&group, &part, outputs);
            } else {
                now = both(&group, b, outputs, 1);
                join(&group, b, outputs);
                some_erase(rest, &rests, best);
            }
            room -= n;
        }
        if (made == groups) goto done;
        error += now;
        memcpy(slots + LINE * made++, group.who,
               (size_t)group.count * sizeof *slots);
    }
    result = all != 0 ? error / all : 0;
done:
    open_free(&x);
    free(mosts);
    free(offs);
    free(rest);
    free(live);
    return result;
}

// Locates tile t of unit u: the pages of a unit begin in bank u.
static inline int64_t place_of(int64_t u, int64_t t, int64_t unit) {
    enum { PAGE = 8, BANKS = 8 };
    const int64_t p = t / PAGE;
    const int64_t bank = (p % BANKS + u) % BANKS;
    return ((u * unit / PAGE + p / BANKS * BANKS + bank) * PAGE + t % PAGE) *
           TILE_BYTES;
}

__attribute__((always_inline)) static inline void move_up(
    const uint8_t *up, int64_t width, int64_t inner, int64_t columns,
    const uint16_t *slots, int64_t tiles, uint8_t *out, const int64_t size) {
    const int64_t bytes = (size - 64) / 64;  // of 16 inputs of one output
    const int64_t unit = 2 * columns * width;
    for (int64_t j = 0; j < tiles; ++j)
        for (int64_t k = 0; k < width; ++k) {
            uint8_t *to =
                out + place_of(j / columns, k * columns + j % columns, unit);
            memset(to, 0, TILE_BYTES);
            for (int64_t s = 0; s < SIDE; ++s) {
                const uint16_t i = slots[j * SIDE + s];
                if (i == NOBODY) continue;
                const uint8_t *from = up + (k * (inner / SIDE) + i / SIDE) * size;
                for (int64_t half = 0; half < 2; ++half) {
                    const int64_t g = s / 16 * 32 + half * 16 + s % 16;
                    const int64_t h = i % SIDE / 16 * 32 + half * 16 + i % 16;
                    to[g] = from[h];
                    memcpy(to + 64 + bytes * g, from + 64 + bytes * h,
                           (size_t)bytes);
                }
            }
        }
}

/// Makes the units of an expert as the cards have them.
/// up [width][inner/32] in mxfp4 or bfp2, down [inner/32][width] in mxfp4, slots
/// [units*columns*32]: which inner value stands where. out: [units*2*columns*width]
/// tiles of 576 bytes. changed, if not NULL: which part of the values of `down` is
/// not that of the release, and the error as a part of the sum of the squares.
int rapid_nn_units(const uint8_t *up, const uint8_t *down, int64_t width,
                   int64_t inner, int64_t columns, const uint16_t *slots,
                   int64_t units, uint8_t *out, double *changed,
                   uint32_t up_bytes) {
    if (up_bytes != TILE_BYTES && up_bytes != BFP2_BYTES) return -1;
    if (!up || !down || !slots || !out || width < 8 || width % 8 ||
        inner < SIDE || inner % SIDE || columns < 1 || units < 1)
        return -1;
    const int64_t outputs = width * SIDE, tiles = units * columns;
    const int64_t unit = 2 * columns * width;
    if (unit % 64) return -1;
    for (int64_t k = 0; k < tiles * SIDE; ++k)
        if (slots[k] != NOBODY && slots[k] >= inner) return -2;
    int result = -ENOMEM;
    Open x = {0};
    uint8_t *most = malloc((size_t)outputs);
    uint8_t *code = malloc((size_t)(LINE * outputs));
    float *off = malloc((size_t)(WAYS * outputs) * sizeof *off);
    // The sum of the errors of an output until now. All inner values are positive.
    float *bias = calloc((size_t)outputs, sizeof *bias);
    if (!most || !code || !off || !bias || !open_down(down, inner, outputs, &x))
        goto done;
    if (up_bytes == TILE_BYTES)
        move_up(up, width, inner, columns, slots, tiles, out, TILE_BYTES);
    else
        move_up(up, width, inner, columns, slots, tiles, out, BFP2_BYTES);

    double wrong = 0, all = 0;
    int64_t moved = 0, count = 0;
    for (int64_t g = 0; g < tiles * 2; ++g) {
        const uint16_t *who = slots + g * LINE;
        largest(&x, who, LINE, most);
        memset(code, 0, (size_t)(LINE * outputs));
        int blocks = 0, last = NOBODY;
        for (int64_t k = 0; k < LINE; ++k)
            if (who[k] != NOBODY && who[k] / SIDE != last) {
                last = who[k] / SIDE;
                ++blocks;
            }
        // The exponents of one block are right for all that come from it.
        if (blocks > 1) {
            memset(off, 0, (size_t)(WAYS * outputs) * sizeof *off);
            errors(&x, who, LINE, most, off);
            for (int64_t o = 0; o < outputs; ++o) {
                if (!most[o]) continue;
                int way = 0;
                for (int w = 1; w < WAYS; ++w)
                    if (off[w * outputs + o] < off[way * outputs + o]) way = w;
                wrong += off[way * outputs + o] * power(2 * (most[o] - 127));
                most[o] = (uint8_t)(most[o] - way);
            }
        }
        for (int64_t k = 0; k < LINE; ++k) {
            if (who[k] == NOBODY) continue;
            const uint8_t *c = codes(&x, who[k]), *e = exponents(&x, who[k]);
            uint8_t *to = code + k * outputs;
            if (changed)
                for (int64_t o = 0; o < outputs; ++o) {
                    count += (c[o] & 7) != 0;
                    all += worth[c[o]] * worth[c[o]] * power(2 * (e[o] - 127));
                }
            if (blocks == 1) {
                memcpy(to, c, (size_t)outputs);
                continue;
            }
            for (int64_t o = 0; o < outputs; ++o) {
                if (!(c[o] & 7)) continue;
                const int d = depth_of(most[o], e[o]);
                const float below = table.below[d][c[o]];
                const float above = table.above[d][c[o]];
                const bool higher = -below != above ? -below > above : bias[o] < 0;
                to[o] = higher ? table.high[d][c[o]] : table.low[d][c[o]];
                bias[o] += (higher ? above : below) * power(most[o] - 127);
                moved += below != 0 || above != 0;
            }
        }
        // Piece after piece of the outputs, in each the rows of all columns.
        for (int64_t j = 0; j < width; ++j) {
            const int64_t piece = width / 8, row = g / 2 % columns;
            const int64_t tile = columns * width +
                                 (j / piece * columns + row) * piece + j % piece;
            uint8_t *to = out + place_of(g / 2 / columns, tile, unit);
            if (g % 2 == 0) memset(to, 0, TILE_BYTES);
            for (int64_t o = 0; o < SIDE; ++o) {
                const int64_t h = o / 16 * 32 + g % 2 * 16 + o % 16;
                uint8_t *packed = to + 64 + 8 * h, any = 0;
                for (int64_t k = 0; k < LINE; ++k) {
                    const uint8_t c = code[k * outputs + j * SIDE + o];
                    packed[k / 2] |= (uint8_t)(c << k % 2 * 4);
                    any |= c;
                }
                to[h] = any ? most[j * SIDE + o] : 0;
            }
        }
    }
    if (changed) {
        changed[0] = count ? (double)moved / (double)count : 0;
        changed[1] = all != 0 ? wrong / all : 0;
    }
    result = 0;
done:
    open_free(&x);
    free(bias);
    free(off);
    free(code);
    free(most);
    return result;
}

// Writes n bytes from there on in a bank, which can go on in its next page.
static inline void put(uint8_t *out, int64_t page_bytes, int64_t bank, int64_t at,
                       const uint8_t *from, int64_t n) {
    while (n) {
        const int64_t in_page = at % page_bytes;
        const int64_t now = rapid_min_i64(n, page_bytes - in_page);
        memcpy(out + (at / page_bytes * 8 + bank) * page_bytes + in_page, from,
               (size_t)now);
        from += now;
        at += now;
        n -= now;
    }
}

static inline __m128i load_half(const uint8_t *from) {
    return _mm_loadl_epi64((const __m128i *)from);
}

// Interleaves the exponents of tiles j and j+2 with those of j+4 and j+6. A word
// holds two adjacent outputs of each.
static inline void exponent_words(const uint8_t *const some[8], int64_t j,
                                  int64_t face, uint8_t *out) {
    __m128i in[4];
    for (int k = 0; k < 4; ++k)
        in[k] = _mm_loadu_si128((const __m128i *)(some[j + 2 * k] + 16 * face));
    const __m128i ab[2] = {_mm_unpacklo_epi16(in[0], in[1]),
                           _mm_unpackhi_epi16(in[0], in[1])};
    const __m128i de[2] = {_mm_unpacklo_epi16(in[2], in[3]),
                           _mm_unpackhi_epi16(in[2], in[3])};
    __m128i *to = (__m128i *)out;
    for (int n = 0; n < 2; ++n) {
        _mm_storeu_si128(to + 2 * n, _mm_unpacklo_epi32(ab[n], de[n]));
        _mm_storeu_si128(to + 2 * n + 1, _mm_unpackhi_epi32(ab[n], de[n]));
    }
}

// Turns eight adjacent outputs of a tile, 16 slots each, into a word for each of
// the 16 slots, `row` bytes apart.
static inline void slot_words(const uint8_t *from, uint8_t *to, int64_t row) {
    __m128i in[4];
    for (int k = 0; k < 4; ++k)
        in[k] = _mm_unpacklo_epi8(load_half(from + 16 * k),
                                  load_half(from + 16 * k + 8));
    const __m128i ab[2] = {_mm_unpacklo_epi16(in[0], in[1]),
                           _mm_unpackhi_epi16(in[0], in[1])};
    const __m128i ef[2] = {_mm_unpacklo_epi16(in[2], in[3]),
                           _mm_unpackhi_epi16(in[2], in[3])};
    const __m128i pairs[4] = {
        _mm_unpacklo_epi32(ab[0], ef[0]), _mm_unpackhi_epi32(ab[0], ef[0]),
        _mm_unpacklo_epi32(ab[1], ef[1]), _mm_unpackhi_epi32(ab[1], ef[1])};
    const __m128i low = _mm_set1_epi8(15), merge = _mm_set1_epi16(0x1001);
    for (int64_t k = 0; k < 4; ++k) {
        // Eight bytes for the slots 4k, 4k+1, and eight for 4k+2, 4k+3. The even
        // slot is in the lower half of each byte.
        const __m128i even = _mm_maddubs_epi16(_mm_and_si128(pairs[k], low), merge);
        const __m128i odd = _mm_maddubs_epi16(
            _mm_and_si128(_mm_srli_epi16(pairs[k], 4), low), merge);
        _Alignas(16) uint32_t words[4];
        _mm_store_si128((__m128i *)words, _mm_packus_epi16(even, odd));
        for (int64_t n = 0; n < 4; ++n)
            memcpy(to + (4 * k + n) * row, words + (n % 2 * 2 + n / 2), 4);
    }
}

// In a bank stand for every unit 12 tiles of `up` and 768 bytes of the exponents
// of `down`, then for every unit those of its rows that come first, and then for
// every unit the others. Piece x of `up` and of the exponents, and row x of unit
// u, are in bank (x+u)%8.
__attribute__((always_inline)) static inline int apart(
    const uint8_t *in, int64_t width, int64_t units, const uint8_t *first,
    int64_t kept, uint8_t *out, const int64_t up_bytes) {
    enum { BANKS = 8, ALL = 192, HALF = ALL / 2, OF_EXPONENTS = 768 };
    const int64_t of_up = HALF * up_bytes / BANKS, upper = of_up + OF_EXPONENTS;
    const int64_t page_bytes = 4 * (up_bytes + TILE_BYTES);
    if (!in || !out || width < 8 || width % 8 || HALF % width || units < 1)
        return -1;
    const int64_t columns = HALF / width, slots = columns * SIDE;
    const int64_t row = width * SIDE / 2, piece = width / 8;
    if (!first) kept = slots;
    if (kept < 0 || kept > slots || kept % BANKS) return -1;
    const int64_t near = kept / BANKS * row, far = (slots - kept) / BANKS * row;
    int result = -ENOMEM;
    uint8_t *rows = calloc((size_t)(slots * row), 1);
    uint8_t *exponent = calloc((size_t)(2 * columns * width * SIDE), 1);
    if (!rows || !exponent) goto done;
    for (int64_t u = 0; u < units; ++u) {
        for (int64_t t = 0; t < HALF; ++t)
            put(out, page_bytes, (t / 12 + u) % BANKS,
                u * upper + t % 12 * up_bytes, in + place_of(u, t, ALL), up_bytes);
        for (int64_t c = 0; c < columns; ++c)
            for (int64_t i = 0; i < width / 8; ++i) {
                const uint8_t *some[8];  // the tiles of 8*32 outputs
                for (int64_t j = 0; j < 8; ++j) {
                    const int64_t t = 8 * i + j;
                    const int64_t tile =
                        HALF + (t / piece * columns + c) * piece + t % piece;
                    some[j] = in + place_of(u, tile, ALL);
                }
                for (int64_t face = 0; face < 4; ++face) {
                    // A group of 16 slots, and a half of 32 outputs.
                    const int64_t g = 2 * c + face % 2, part = face / 2;
                    for (int64_t j = 0; j < 2; ++j)
                        exponent_words(some, j, face,
                                       exponent + g * width * SIDE + i * 256 +
                                           (2 * j + part) * 64);
                    for (int64_t j = 0; j < 8; ++j)
                        for (int64_t o = 0; o < 16; o += 8)
                            slot_words(some[j] + 64 + 8 * (16 * face + o),
                                       rows + 16 * g * row + i * 128 + j * 16 +
                                           part * 8 + o / 2,
                                       row);
                }
            }
        for (int64_t x = 0; x < BANKS; ++x)
            put(out, page_bytes, (x + u) % BANKS, u * upper + of_up,
                exponent + x * OF_EXPONENTS, OF_EXPONENTS);
        for (int64_t s = 0, early = 0, late = kept; s < slots; ++s) {
            const int64_t bit = u * slots + s;
            const bool soon = !first || (first[bit / 8] >> s % 8 & 1);
            const int64_t i = soon ? early++ : late++;
            if (i == slots || (i < kept) != (i < early)) {
                result = -2;
                goto done;
            }
            const int64_t at =
                units * upper + (i < kept ? u * near + i / BANKS * row
                                          : units * near + u * far +
                                                (i - kept) / BANKS * row);
            put(out, page_bytes, (i + u) % BANKS, at, rows + s * row, row);
        }
    }
    result = 0;
done:
    free(exponent);
    free(rows);
    return result;
}

/// Lays out an expert so that a step reads single rows of `down`.
/// in: units of 192 tiles as rapid_nn_units() gives them. out: pages of 4,608
/// bytes (3,584 for bfp2) to the eight banks in turns. first [units][inner values
/// of a unit]: bits, `kept` of each unit are 1, and these rows come first. NULL:
/// all of them do. Returns -2 if the bits are not `kept` for each unit.
int rapid_nn_rows_apart(const uint8_t *in, int64_t width, int64_t units,
                        const uint8_t *first, int64_t kept, uint8_t *out,
                        uint32_t up_bytes) {
    if (up_bytes == TILE_BYTES)
        return apart(in, width, units, first, kept, out, TILE_BYTES);
    if (up_bytes == BFP2_BYTES)
        return apart(in, width, units, first, kept, out, BFP2_BYTES);
    return -1;
}
