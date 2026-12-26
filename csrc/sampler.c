// Draws one token from a row of logits. All scratch is per calling thread. Only
// the sparse edits cross the ABI. V is the length of a row: the vocabulary, a
// multiple of 64.
//
// A seed must keep its tokens, so every rounding here matters. ISO C mode forbids
// the compiler the fused operations that the draws were defined with: they are
// explicit, and the result does not depend on -ffp-contract.
#define _GNU_SOURCE
#include "rapidtt_c.h"

#include <errno.h>
#include <float.h>
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

__m256 _ZGVdN8v_expf(__m256);  // libmvec
__m256d _ZGVdN4v_exp(__m256d) __attribute__((const));

enum { MOST = 1 << 18, BINS = 8192, SMALL = 512, BLOCK = 64, LANES = 6 };
_Static_assert(MOST % BLOCK == 0, "a row is a number of blocks");

const int rapid_sample_most = MOST;
const int rapid_sample_lanes = LANES;

typedef struct Scratch {
    _Alignas(64) float x[MOST];
    float w[MOST];
    double mass[BINS], blocks[MOST / BLOCK];
    int ids[MOST];
} Scratch;

// On the heap: as static TLS it would not fit into the stack of a small thread.
static _Thread_local Scratch *work;
static pthread_key_t work_key;
static pthread_once_t work_once = PTHREAD_ONCE_INIT;
static bool work_key_made;

static void work_delete(void *of) {
    work = NULL;  // a later destructor of this thread may draw again
    free(of);
}

static void make_work_key(void) {
    work_key_made = !pthread_key_create(&work_key, work_delete);
}

// No thread may call work_delete() once the library is unloaded. The priority
// lets pool_close() join its threads first, which still free theirs.
__attribute__((destructor(101))) static void delete_work_key(void) {
    if (work_key_made) pthread_key_delete(work_key);
}

static bool work_here(void) {
    if (work) return true;
    pthread_once(&work_once, make_work_key);
    if (!work_key_made) return false;
    Scratch *made = aligned_alloc(_Alignof(Scratch), sizeof *made);
    if (!made) return false;
    if (pthread_setspecific(work_key, made)) {
        free(made);
        return false;
    }
    work = made;
    return true;
}

// These keep the first argument on a tie or NaN, unlike fmin() and fmax().
static inline double min_double(double a, double b) { return b < a ? b : a; }
static inline double max_double(double a, double b) { return a < b ? b : a; }

static inline void swap(int *a, int *b) {
    const int t = *a;
    *a = *b;
    *b = t;
}

// Orders by falling logit, then by rising ID: no two tokens are alike.
static inline bool before(const float *x, int a, int b) {
    return x[a] > x[b] || (x[a] == x[b] && a < b);
}

// ---- Heaps, sort and selection as in libstdc++ ----
// The order in which nth_element() leaves its elements decides draws, so these
// follow its steps exactly. A heap has its last element in the order on top.

static void push_heap(const float *x, int *ids, int hole, int top, int value) {
    int parent = (hole - 1) / 2;
    while (hole > top && before(x, ids[parent], value)) {
        ids[hole] = ids[parent];
        hole = parent;
        parent = (hole - 1) / 2;
    }
    ids[hole] = value;
}

static void adjust_heap(const float *x, int *ids, int hole, int n, int value) {
    const int top = hole;
    int child = hole;
    while (child < (n - 1) / 2) {
        child = 2 * (child + 1);
        if (before(x, ids[child], ids[child - 1])) --child;
        ids[hole] = ids[child];
        hole = child;
    }
    if ((n & 1) == 0 && child == (n - 2) / 2) {
        child = 2 * (child + 1);
        ids[hole] = ids[child - 1];
        hole = child - 1;
    }
    push_heap(x, ids, hole, top, value);
}

static void make_heap(const float *x, int *ids, int n) {
    for (int parent = (n - 2) / 2; n > 1 && parent >= 0; --parent)
        adjust_heap(x, ids, parent, n, ids[parent]);
}

static void sort_heap(const float *x, int *ids, int n) {
    while (n > 1) {
        const int value = ids[--n];
        ids[n] = ids[0];
        adjust_heap(x, ids, 0, n, value);
    }
}

static void heap_select(const float *x, int *ids, int middle, int n) {
    make_heap(x, ids, middle);
    for (int i = middle; i < n; ++i)
        if (before(x, ids[i], ids[0])) {
            const int value = ids[i];
            ids[i] = ids[0];
            adjust_heap(x, ids, 0, middle, value);
        }
}

static void insertion_sort(const float *x, int *ids, int n) {
    for (int i = 1; i < n; ++i) {
        const int value = ids[i];
        int at = i;
        for (; at > 0 && before(x, value, ids[at - 1]); --at) ids[at] = ids[at - 1];
        ids[at] = value;
    }
}

static void median_to_first(const float *x, int *ids, int a, int b, int c) {
    int median;
    if (before(x, ids[a], ids[b]))
        median = before(x, ids[b], ids[c]) ? b : before(x, ids[a], ids[c]) ? c : a;
    else
        median = before(x, ids[a], ids[c]) ? a : before(x, ids[b], ids[c]) ? c : b;
    swap(&ids[0], &ids[median]);
}

static int partition_pivot(const float *x, int *ids, int n) {
    median_to_first(x, ids, 1, n / 2, n - 1);
    const int pivot = ids[0];
    int first = 1, last = n;
    while (true) {
        while (before(x, ids[first], pivot)) ++first;
        --last;
        while (before(x, pivot, ids[last])) --last;
        if (first >= last) return first;
        swap(&ids[first], &ids[last]);
        ++first;
    }
}

static int depth_limit(int n) { return 2 * (31 - __builtin_clz((unsigned)n)); }

static void select_nth(const float *x, int *ids, int nth, int n) {
    if (!n || nth == n) return;
    for (int depth = depth_limit(n); n > 3; --depth) {
        if (!depth) {
            heap_select(x, ids, nth + 1, n);
            swap(&ids[0], &ids[nth]);
            return;
        }
        const int cut = partition_pivot(x, ids, n);
        if (cut <= nth) {
            ids += cut;
            nth -= cut;
            n -= cut;
        } else {
            n = cut;
        }
    }
    insertion_sort(x, ids, n);
}

static void sort_deep(const float *x, int *ids, int n, int depth) {
    while (n > 16) {
        if (!depth--) {
            make_heap(x, ids, n);
            sort_heap(x, ids, n);
            return;
        }
        const int cut = partition_pivot(x, ids, n);
        sort_deep(x, ids + cut, n - cut, depth);
        n = cut;
    }
}

static void sort_ids(const float *x, int *ids, int n) {
    if (n < 2) return;
    sort_deep(x, ids, n, depth_limit(n));
    insertion_sort(x, ids, n);
}

static double edited(const float *raw, const RapidEdit *e,
                     const RapidOptions *opt) {
    double v = (double)raw[e->id] + e->bias;
    if (e->count >= 0) v = v > 0 ? v / opt->repetition : v * opt->repetition;
    if (e->count > 0)
        v -= __builtin_fma(opt->frequency, e->count, opt->presence);
    return v;
}

// Kept out-of-line so the 4-way accumulators fit in YMM registers without spills.
__attribute__((noinline)) static int peak_dense(const float *raw, int V,
                                                float *raw_max) {
    const __m256 neg_inf = _mm256_set1_ps(-INFINITY);
    const __m256i magnitude = _mm256_set1_epi32(0x7fffffff);
    const __m256i step32 = _mm256_set1_epi32(32);
    __m256 high0 = neg_inf, high1 = neg_inf, high2 = neg_inf, high3 = neg_inf;
    __m256i arg0 = _mm256_setzero_si256(), arg1 = arg0, arg2 = arg0, arg3 = arg0;
    __m256i inv = _mm256_setzero_si256(), idx = inv;
    // V is always a multiple of BLOCK (64), hence a multiple of 32.
    for (int i = 0; i < V; i += 32) {
        __m256 v = _mm256_loadu_ps(raw + i);
        inv = _mm256_max_epi32(
            inv, _mm256_and_si256(_mm256_castps_si256(v), magnitude));
        arg0 = _mm256_blendv_epi8(
            arg0, idx, _mm256_castps_si256(_mm256_cmp_ps(v, high0, _CMP_GT_OQ)));
        high0 = _mm256_max_ps(high0, v);

        v = _mm256_loadu_ps(raw + i + 8);
        inv = _mm256_max_epi32(
            inv, _mm256_and_si256(_mm256_castps_si256(v), magnitude));
        arg1 = _mm256_blendv_epi8(
            arg1, idx, _mm256_castps_si256(_mm256_cmp_ps(v, high1, _CMP_GT_OQ)));
        high1 = _mm256_max_ps(high1, v);

        v = _mm256_loadu_ps(raw + i + 16);
        inv = _mm256_max_epi32(
            inv, _mm256_and_si256(_mm256_castps_si256(v), magnitude));
        arg2 = _mm256_blendv_epi8(
            arg2, idx, _mm256_castps_si256(_mm256_cmp_ps(v, high2, _CMP_GT_OQ)));
        high2 = _mm256_max_ps(high2, v);

        v = _mm256_loadu_ps(raw + i + 24);
        inv = _mm256_max_epi32(
            inv, _mm256_and_si256(_mm256_castps_si256(v), magnitude));
        arg3 = _mm256_blendv_epi8(
            arg3, idx, _mm256_castps_si256(_mm256_cmp_ps(v, high3, _CMP_GT_OQ)));
        high3 = _mm256_max_ps(high3, v);

        idx = _mm256_add_epi32(idx, step32);
    }
    if (_mm256_movemask_epi8(
            _mm256_cmpgt_epi32(inv, _mm256_set1_epi32(0x7f7fffff))))
        return -1;
    // Compare all 32 (value, id) candidates so cross-lane ties keep the smallest ID.
    float val[4][8];
    int lane[4][8];
    _mm256_storeu_ps(val[0], high0);
    _mm256_storeu_ps(val[1], high1);
    _mm256_storeu_ps(val[2], high2);
    _mm256_storeu_ps(val[3], high3);
    _mm256_storeu_si256((__m256i *)lane[0], arg0);
    _mm256_storeu_si256((__m256i *)lane[1], arg1);
    _mm256_storeu_si256((__m256i *)lane[2], arg2);
    _mm256_storeu_si256((__m256i *)lane[3], arg3);
    float best_val = val[0][0];
    int best = lane[0][0];
    for (int k = 0; k < 4; ++k) {
        const int off = k * 8;
        for (int j = 0; j < 8; ++j) {
            const float v = val[k][j];
            const int id = lane[k][j] + off + j;
            if (v > best_val || (v == best_val && id < best)) {
                best_val = v;
                best = id;
            }
        }
    }
    *raw_max = best_val;
    return isfinite(best_val) ? best : -2;
}

// Streams the raw words exactly once, and applies edits only to the vectors that
// have some. Each SIMD lane keeps its first maximum.
// count of an edit: -2 mask, -1 bias only, 0 prompt, >0 of the output.
// Returns -1 if a word is not finite, -2 if nothing is left.
__attribute__((always_inline)) static inline int peak(
    const bool sparse, const float *raw, const RapidEdit *edit, int left,
    const RapidOptions *opt, float *raw_max) {
    if (!sparse) return peak_dense(raw, opt->vocab, raw_max);
    const __m256i magnitude = _mm256_set1_epi32(0x7fffffff);
    float *const edited_row = work->x;
    __m256 high = _mm256_set1_ps(-INFINITY), original = high;
    __m256i arg = _mm256_setzero_si256(), invalid = arg;
    for (int i = 0; i < opt->vocab; i += 8) {
        __m256 v = _mm256_loadu_ps(raw + i);
        invalid = _mm256_max_epi32(
            invalid, _mm256_and_si256(_mm256_castps_si256(v), magnitude));
        original = _mm256_max_ps(original, v);
        _mm256_store_ps(edited_row + i, v);
        if (left && edit->id < i + 8) {
            do {
                edited_row[edit->id] =
                    edit->count == -2 ? -INFINITY
                                      : (float)edited(raw, edit, opt);
                ++edit;
                --left;
            } while (left && edit->id < i + 8);
            v = _mm256_load_ps(edited_row + i);
        }
        const __m256 gt = _mm256_cmp_ps(v, high, _CMP_GT_OQ);
        arg = _mm256_blendv_epi8(arg, _mm256_set1_epi32(i),
                                 _mm256_castps_si256(gt));
        high = _mm256_max_ps(high, v);
    }
    if (_mm256_movemask_epi8(
            _mm256_cmpgt_epi32(invalid, _mm256_set1_epi32(0x7f7fffff))))
        return -1;
    int lane[8], best = 0;
    float raw_high[8];
    _mm256_storeu_si256((__m256i *)lane, arg);
    _mm256_storeu_ps(raw_high, original);
    *raw_max = raw_high[0];
    for (int j = 1; j < 8; ++j)
        if (*raw_max < raw_high[j]) *raw_max = raw_high[j];
    for (int j = 0; j < 8; ++j)
        if (before(edited_row, lane[j] + j, best)) best = lane[j] + j;
    return isfinite(edited_row[best]) ? best : -2;
}

// Finds the first k in order, with a bounded heap and a SIMD cutoff. A later ID
// cannot win a cutoff tie.
static void leaders(int V, const float *x, int k, int *ids) {
    for (int i = 0; i < k; ++i) ids[i] = i;
    make_heap(x, ids, k);
    int i = k;
    for (; i + 8 <= V; i += 8) {
        const __m256 above =
            _mm256_cmp_ps(_mm256_loadu_ps(x + i), _mm256_set1_ps(x[ids[0]]),
                          _CMP_GT_OQ);
        unsigned mask = (unsigned)_mm256_movemask_ps(above);
        for (; mask; mask &= mask - 1) {
            const int id = i + __builtin_ctz(mask);
            if (x[id] > x[ids[0]]) adjust_heap(x, ids, 0, k, id);
        }
    }
    for (; i < V; ++i)
        if (x[i] > x[ids[0]]) adjust_heap(x, ids, 0, k, i);
    sort_heap(x, ids, k);
}

// Compares 64 elements with the pivot. Bit 0 is that which the scan meets first.
__attribute__((always_inline)) static inline uint64_t misplaced(
    const float *x, const int *ids, __m256 pivot, const bool left) {
    const __m256i reverse = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    uint64_t mask = 0;
#pragma GCC unroll 8
    for (int j = 0; j < 64; j += 8) {
        __m256i index =
            _mm256_loadu_si256((const __m256i *)(ids + (left ? j : 56 - j)));
        if (!left) index = _mm256_permutevar8x32_epi32(index, reverse);
        const __m256 v = _mm256_i32gather_ps(x, index, 4);
        const __m256 found = left ? _mm256_cmp_ps(v, pivot, _CMP_LE_OQ)
                                  : _mm256_cmp_ps(v, pivot, _CMP_GE_OQ);
        mask |= (uint64_t)_mm256_movemask_ps(found) << j;
    }
    return mask;
}

static void swap_reversed(int *a, int *b) {
    const __m256i reverse = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    for (int j = 0; j < 64; j += 8) {
        __m256i *u = (__m256i *)(a + j), *v = (__m256i *)(b + 56 - j);
        const __m256i from_u =
            _mm256_permutevar8x32_epi32(_mm256_loadu_si256(u), reverse);
        const __m256i from_v =
            _mm256_permutevar8x32_epi32(_mm256_loadu_si256(v), reverse);
        _mm256_storeu_si256(u, from_v);
        _mm256_storeu_si256(v, from_u);
    }
}

// With top_p=1 the draw follows the order in which NumPy 1.26 partitions, before
// any sort: the sampler was in NumPy once, and a seed keeps its tokens. This is
// its median-of-three indirect selection, with a bounded fallback.
static void partition_ids(int V, const float *x, int k, int *ids) {
#define HIGHER(i, j) (x[ids[i]] > x[ids[j]])
    for (int i = 0; i < V; ++i) ids[i] = i;
    int lo = 0, hi = V - 1;
    if (k < 3) {
        for (int i = 0; i <= k; ++i) {
            int n = i;
            for (int j = i + 1; j < V; ++j)
                if (HIGHER(j, n)) n = j;
            swap(&ids[n], &ids[i]);
        }
        return;
    }
    for (int tries = 0; lo + 1 < hi; ++tries) {
        if (tries == 32) {
            select_nth(x, ids + lo, k - lo, hi + 1 - lo);
            return;
        }
        const int mid = (lo + hi) / 2;
        if (HIGHER(hi, mid)) swap(&ids[hi], &ids[mid]);
        if (HIGHER(hi, lo)) swap(&ids[hi], &ids[lo]);
        if (HIGHER(lo, mid)) swap(&ids[lo], &ids[mid]);
        swap(&ids[mid], &ids[lo + 1]);
        int a = lo + 1, b = hi;
        // On large partitions, compare 64 indices per side before pairing
        // misplaced elements. Process swaps in the scalar scan order.
        const __m256 pivot = _mm256_set1_ps(x[ids[lo]]);
        int l = a + 1, r = b - 64;
        uint64_t low = 0, high = 0;
        while (l + 64 <= r) {
            if (!low) {
                low = misplaced(x, ids + l, pivot, true);
                if (!low) {
                    a = l + 63;
                    l += 64;
                    continue;
                }
            }
            if (!high) {
                high = misplaced(x, ids + r, pivot, false);
                if (!high) {
                    b = r;
                    r -= 64;
                    continue;
                }
            }
            if ((low & high) == UINT64_MAX) {  // flat rows
                swap_reversed(ids + l, ids + r);
                low = high = 0;
            }
            while (low && high) {
                a = l + __builtin_ctzll(low);
                b = r + 63 - __builtin_ctzll(high);
                swap(&ids[a], &ids[b]);
                low &= low - 1;
                high &= high - 1;
            }
            if (!low) {
                a = l + 63;
                l += 64;
            }
            if (!high) {
                b = r;
                r -= 64;
            }
        }
        while (true) {
            do ++a;
            while (HIGHER(a, lo));
            do --b;
            while (HIGHER(lo, b));
            if (a > b) break;
            swap(&ids[a], &ids[b]);
        }
        swap(&ids[b], &ids[lo]);
        if (b >= k) hi = b - 1;
        if (b <= k) lo = a;
    }
    if (lo + 1 == hi && HIGHER(hi, lo)) swap(&ids[lo], &ids[hi]);
#undef HIGHER
}

// Preserves the membership of a tie that straddles the top-k boundary of
// partition_ids(). For ordinary inputs a heap avoids partitioning the vocabulary.
static void ordered_top(int V, const float *x, int k) {
    int *ids = work->ids;
    if (k <= 512) {
        leaders(V, x, k + 1, ids);
        if (x[ids[k - 1]] != x[ids[k]]) return;
    }
    partition_ids(V, x, k - 1, ids);
    sort_ids(x, ids, k);
}

static double raw_normalizer(int V, const float *x, float mx) {
    // exp(-746) rounds to zero even in double; preserve lane addition order.
    const __m256d top = _mm256_set1_pd(mx), least = _mm256_set1_pd(-746);
    __m256d acc = _mm256_setzero_pd();
    // V is always a multiple of BLOCK (64), hence a multiple of 16.
    for (int i = 0; i < V; i += 16) {
        const __m256d d0 =
            _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(x + i)), top);
        const __m256d d1 =
            _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(x + i + 4)), top);
        const __m256d d2 =
            _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(x + i + 8)), top);
        const __m256d d3 =
            _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(x + i + 12)), top);
        const __m256d v0 = _mm256_cmp_pd(d0, least, _CMP_GT_OQ);
        const __m256d v1 = _mm256_cmp_pd(d1, least, _CMP_GT_OQ);
        const __m256d v2 = _mm256_cmp_pd(d2, least, _CMP_GT_OQ);
        const __m256d v3 = _mm256_cmp_pd(d3, least, _CMP_GT_OQ);
        const int m0 = _mm256_movemask_pd(v0);
        const int m1 = _mm256_movemask_pd(v1);
        const int m2 = _mm256_movemask_pd(v2);
        const int m3 = _mm256_movemask_pd(v3);
        if (__builtin_expect((m0 & m1 & m2 & m3) == 0xf, 1)) {
            acc = _mm256_add_pd(acc, _ZGVdN4v_exp(d0));
            acc = _mm256_add_pd(acc, _ZGVdN4v_exp(d1));
            acc = _mm256_add_pd(acc, _ZGVdN4v_exp(d2));
            acc = _mm256_add_pd(acc, _ZGVdN4v_exp(d3));
        } else {
            if (m0)
                acc = _mm256_add_pd(
                    acc, _mm256_and_pd(v0, _ZGVdN4v_exp(_mm256_and_pd(d0, v0))));
            if (m1)
                acc = _mm256_add_pd(
                    acc, _mm256_and_pd(v1, _ZGVdN4v_exp(_mm256_and_pd(d1, v1))));
            if (m2)
                acc = _mm256_add_pd(
                    acc, _mm256_and_pd(v2, _ZGVdN4v_exp(_mm256_and_pd(d2, v2))));
            if (m3)
                acc = _mm256_add_pd(
                    acc, _mm256_and_pd(v3, _ZGVdN4v_exp(_mm256_and_pd(d3, v3))));
        }
    }
    double lane[4], sum = 0;
    _mm256_storeu_pd(lane, acc);
    for (int i = 0; i < 4; ++i) sum += lane[i];
    return mx + log(sum);
}

static void raw_logprobs(int V, const float *x, float mx, int tok, int k,
                         bool flat, RapidResult *out) {
    const double lse = flat ? mx + log((double)V) : raw_normalizer(V, x, mx);
    out->lp = x[tok] - lse;
    if (!k) return;
    ordered_top(V, x, k);
    memcpy(out->ids, work->ids, (size_t)k * sizeof *out->ids);
    for (int i = 0; i < k; ++i) out->scores[i] = x[out->ids[i]] - lse;
}

// Positive float bits are monotonic, so coarse bins group contiguous ranks. Only
// the bins with the cutoff and the draw are resolved in exact order.
enum { BASE = (0x3f800000 >> 15) - (BINS - 1) };

static inline int bucket(float v) {
    uint32_t bits;
    memcpy(&bits, &v, sizeof bits);
    const int b = (int)(bits >> 15) - BASE;
    return b < 0 ? 0 : b > BINS - 1 ? BINS - 1 : b;
}

static int members(int V, const float *x, int b) {
    const float *weights = work->w;
    int *ids = work->ids, n = 0;
    const __m256i target = _mm256_set1_epi32(BASE + b);
    for (int i = 0; i < V; i += 8) {
        const __m256 w = _mm256_load_ps(weights + i);
        const __m256i key = _mm256_srli_epi32(_mm256_castps_si256(w), 15);
        __m256i eq = _mm256_cmpeq_epi32(key, target);
        if (!b)
            eq = _mm256_andnot_si256(
                _mm256_cmpgt_epi32(key, target),
                _mm256_castps_si256(
                    _mm256_cmp_ps(w, _mm256_setzero_ps(), _CMP_GT_OQ)));
        unsigned mask = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(eq));
        for (; mask; mask &= mask - 1) ids[n++] = i + __builtin_ctz(mask);
    }
    for (int i = 1; i < n; ++i)
        if (before(x, ids[i], ids[i - 1])) {
            sort_ids(x, ids, n);
            break;
        }
    return n;
}

typedef struct Draw {
    int draft, exclude;
    double u;
    RapidRandomFn next;
    RapidResult *out;
} Draw;

// Decides on the draft, and delays the second random number until a rejection.
static bool accepted(Draw *d, double mass, double weight) {
    d->out->pd = weight / mass;
    if (d->draft < 0) return false;
    if (d->u < d->out->pd) return true;
    d->u = d->next();
    return false;
}

// Finds the position in the original CDF, skipping the excluded interval. Returns
// -1 if the draft is accepted.
static double position(Draw *d, double mass, double pre, double weight) {
    if (accepted(d, mass, weight)) return -1;
    const double t = d->u * (mass - weight);
    return t >= pre ? t + weight : t;
}

static int draw_listed(Draw *d, int n, double mass, double p) {
    const float *w = work->w;
    const int *ids = work->ids;
    double sum = 0, pre = 0, weight = 0;
    int end = 0;
    for (; end < n; ++end) {
        const int id = ids[end];
        if (id == d->exclude) {
            pre = sum;
            weight = w[id];
        }
        sum += w[id];
        if (p < 1 && sum >= mass * (p - 1.e-12)) {
            ++end;
            break;
        }
    }
    if (sum <= 0 || (d->draft < 0 && sum <= weight)) return -3;
    const double target = position(d, sum, pre, weight);
    if (target < 0) return d->draft;
    double acc = 0;
    int last = -3;
    for (int j = 0; j < end; ++j) {
        const int id = ids[j];
        if (id != d->exclude && w[id] > 0) last = id;
        acc += w[id];
        if (acc > target && id != d->exclude) return id;
    }
    return last;
}

// Detects a tied row, which has unit weights throughout and needs no exponents.
// Checks the endpoints first so ordinary rows need no second scan.
static bool uniform(int V, const float *x, float mx) {
    if (x[0] != mx || x[V - 1] != mx) return false;
    const __m256 top = _mm256_set1_ps(mx);
    // V is always a multiple of BLOCK (64), hence a multiple of 32.
    for (int i = 0; i < V; i += 32) {
        const __m256 n0 = _mm256_cmp_ps(_mm256_loadu_ps(x + i), top, _CMP_NEQ_OQ);
        const __m256 n1 =
            _mm256_cmp_ps(_mm256_loadu_ps(x + i + 8), top, _CMP_NEQ_OQ);
        const __m256 n2 =
            _mm256_cmp_ps(_mm256_loadu_ps(x + i + 16), top, _CMP_NEQ_OQ);
        const __m256 n3 =
            _mm256_cmp_ps(_mm256_loadu_ps(x + i + 24), top, _CMP_NEQ_OQ);
        if (_mm256_movemask_ps(
                _mm256_or_ps(_mm256_or_ps(n0, n1), _mm256_or_ps(n2, n3))))
            return false;
    }
    return true;
}

static int uniform_draw(int V, const float *x, double p, Draw *d) {
    int kept = V;
    if (p < 1) {
        // At exact boundaries, reproduce NumPy's left-to-right CDF.
        double cum = 0;
        kept = 0;
        do {
            cum += 1. / V;
            ++kept;
        } while (cum < p - 1.e-12 && kept < V);
        if (kept <= 4096) {
            const int some = V < 4096 ? V : 4096;
            partition_ids(V, x, some - 1, work->ids);
            sort_ids(x, work->ids, some);
            for (int j = 0; j < kept; ++j) work->w[work->ids[j]] = 1;
            return draw_listed(d, kept, kept, 1.);
        }
    }
    const int skip = d->exclude;
    const double weight = skip >= 0 && skip < kept ? 1. : 0.;
    const double target = position(d, kept, skip, weight);
    if (target < 0) return d->draft;
    return (int)target < kept - 1 ? (int)target : kept - 1;
}

// Weighs the whole row into work->w and returns the sum. For a nucleus it collects
// up to SMALL and a few sharp candidates, otherwise the sum of each block.
__attribute__((always_inline)) static inline double weigh(
    const bool nucleus, const float *x, float mx, const RapidOptions *opt,
    int *candidates) {
    float *weights = work->w;
    int *ids = work->ids, n = 0;
    const __m256 top = _mm256_set1_ps(mx);
    const __m256 inv = _mm256_set1_ps((float)min_double(1. / opt->temp, FLT_MAX));
    const float lo = (float)opt->min_p;
    double total = 0;
    for (int start = 0; start < opt->vocab; start += BLOCK) {
        __m256d left = _mm256_setzero_pd(), right = left;
        for (int i = start; i < start + BLOCK; i += 8) {
            const __m256 d =
                _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), top), inv);
            const __m256 valid = _mm256_cmp_ps(d, _mm256_set1_ps(-104), _CMP_GT_OQ);
            __m256 w = _mm256_and_ps(valid, _ZGVdN8v_expf(_mm256_and_ps(d, valid)));
            if (lo > 0)
                w = _mm256_and_ps(w,
                                  _mm256_cmp_ps(w, _mm256_set1_ps(lo), _CMP_GE_OQ));
            _mm256_store_ps(weights + i, w);
            left = _mm256_add_pd(left, _mm256_cvtps_pd(_mm256_castps256_ps128(w)));
            right =
                _mm256_add_pd(right, _mm256_cvtps_pd(_mm256_extractf128_ps(w, 1)));
            if (nucleus && n < SMALL) {
                unsigned mask = (unsigned)_mm256_movemask_ps(
                    _mm256_cmp_ps(w, _mm256_set1_ps(1.e-4f), _CMP_GE_OQ));
                for (; mask; mask &= mask - 1) ids[n++] = i + __builtin_ctz(mask);
            }
        }
        double lane[4];
        _mm256_storeu_pd(lane, _mm256_add_pd(left, right));
        const double sum = (lane[0] + lane[1]) + (lane[2] + lane[3]);
        if (!nucleus) work->blocks[start / BLOCK] = sum;
        total += sum;
    }
    *candidates = n;
    return total;
}

// Draws from the whole distribution, in the order of the IDs.
static int sample_all(const float *x, float mx, const RapidOptions *opt, Draw *d) {
    int none;
    const double total = weigh(false, x, mx, opt, &none);
    const float *w = work->w;
    const int skip = d->exclude;
    const double weight = skip >= 0 ? w[skip] : 0;
    if (total <= weight && d->draft < 0) return -3;
    if (accepted(d, total, weight)) return d->draft;
    const double target = d->u * (total - weight);
    double acc = 0;
    int last = -3;
    for (int j = 0; j < opt->vocab / BLOCK; ++j) {
        const double s =
            work->blocks[j] - (skip >= 0 && skip / BLOCK == j ? weight : 0);
        if (s <= 0) continue;
        if (acc + s > target) {
            for (int i = j * BLOCK; i < (j + 1) * BLOCK; ++i) {
                if (i == skip || !(w[i] > 0)) continue;
                last = i;
                acc += w[i];
                if (acc > target) return i;
            }
            return last;
        }
        acc += s;
    }
    return last;
}

// Draws from the first tokens in order that together have the part top_p.
static int sample_nucleus(const float *x, float mx, const RapidOptions *opt,
                          Draw *d) {
    const int V = opt->vocab, skip = d->exclude;
    int n;
    const double total = weigh(true, x, mx, opt, &n);
    const float *w = work->w;
    int *ids = work->ids;
    double *bins = work->mass;
    if (n < SMALL) {
        double mass = 0;
        for (int i = 0; i < n; ++i) mass += w[ids[i]];
        if (mass >= total * opt->top_p) {
            sort_ids(x, ids, n);
            return draw_listed(d, n, total, opt->top_p);
        }
    }
    memset(bins, 0, sizeof work->mass);
    for (int i = 0; i < V; ++i)
        if (w[i] > 0) bins[bucket(w[i])] += w[i];
    const double cutoff = total * (opt->top_p - 1.e-12);
    int b = BINS - 1;
    double prefix = 0;
    while (b > 0 && prefix + bins[b] < cutoff) prefix += bins[b--];
    n = members(V, x, b);
    int kept = 0, last = -1;
    while (kept < n) {
        last = ids[kept++];
        prefix += w[last];
        if (prefix >= cutoff) break;
    }
    const bool included =
        skip >= 0 && last >= 0 && (skip == last || before(x, skip, last));
    const double weight = included ? w[skip] : 0;
    if (prefix <= weight && d->draft < 0) return -3;
    if (accepted(d, prefix, weight)) return d->draft;
    const double target = d->u * (prefix - weight);
    double acc = 0;
    for (int j = BINS - 1; j >= b; --j) {
        const double s =
            bins[j] - (weight != 0 && bucket(w[skip]) == j ? weight : 0);
        if (j == b || acc + s > target) {
            const int count = j == b ? kept : members(V, x, j);
            int token = -3;
            for (int t = 0; t < count; ++t) {
                if (ids[t] == skip) continue;
                token = ids[t];
                acc += w[token];
                if (acc > target) break;
            }
            return token;
        }
        acc += s;
    }
    return -3;
}

static int sample_top_k(const float *x, int best, const RapidOptions *opt,
                        Draw *d) {
    const int k = opt->top_k;
    int *ids = work->ids, keep = 0;
    if (opt->top_p == 1)
        partition_ids(opt->vocab, x, k - 1, ids);
    else
        ordered_top(opt->vocab, x, k);
    double mass = 0;
    for (int i = 0; i < k; ++i) {
        const int j = ids[i];
        const float w = (float)exp(((double)x[j] - x[best]) / opt->temp);
        if (w > 0 && w >= opt->min_p) {
            ids[keep++] = j;
            work->w[j] = w;
            mass += w;
        }
    }
    return draw_listed(d, keep, mass, opt->top_p);
}

/// Draws a token from raw logits, after edits sorted by ID.
/// draft: a proposal to accept or reject, or -1. exclude_id: never drawn, or -1.
/// next: called at most once, on a rejection. Returns the token, or -1 for words
/// that are not finite, -2 and -3 if nothing is left to draw, -4 for bad options,
/// -ENOMEM without memory for the scratch of the thread.
int rapid_sample_row(const float *raw, const RapidEdit *edits, int n,
                     const RapidOptions *opts, int draft, int exclude_id,
                     double u_rand, RapidRandomFn next, RapidResult *out) {
    if (!raw || !opts || !out || n < 0 || (n > 0 && !edits) || opts->temp < 0.0)
        return -1;
    const RapidOptions opt = *opts;
    const int V = opt.vocab;
    if (V < BLOCK || V > MOST || V % BLOCK || draft >= V || exclude_id >= V ||
        opt.n_top > 20 || opt.top_k > V)
        return -4;
    const bool greedy = opt.temp == 0 || opt.top_k == 1;
    if (!greedy && draft >= 0 && !next) return -1;
    for (int i = 0; i < n; ++i)
        if (edits[i].id < 0 || edits[i].id >= V) return -1;
    // Unedited greedy draws with n_top <= 0 never touch thread-local scratch.
    if ((n || !greedy || opt.n_top > 0) && !work_here()) return -ENOMEM;
    const float *x = n ? work->x : raw;
    float raw_max;
    int id = n ? peak(true, raw, edits, n, &opt, &raw_max)
               : peak(false, raw, edits, n, &opt, &raw_max);
    if (id < 0) return id;
    const bool truncate_k = opt.top_k > 0 && opt.top_k < V;
    const bool flat = !n && ((!greedy && !truncate_k) || opt.n_top >= 0) &&
                      uniform(V, raw, raw_max);
    if (greedy) {
        out->pd = id == draft;
        if (id == exclude_id) return -3;
    } else {
        Draw d = {draft, draft >= 0 ? draft : exclude_id, u_rand, next, out};
        if (truncate_k)
            id = sample_top_k(x, id, &opt, &d);
        else if (flat)
            id = uniform_draw(V, x, opt.top_p, &d);
        else if (opt.top_p < 1)
            id = sample_nucleus(x, x[id], &opt, &d);
        else
            id = sample_all(x, x[id], &opt, &d);
    }
    if (id >= 0 && opt.n_top >= 0)
        raw_logprobs(V, raw, raw_max, id, opt.n_top, flat, out);
    return id;
}

// ---- What the cards tell of a row ----
// Every core names words, all that are at most e^reach times less likely than the
// first one of its card, but not more than it has places, and says how much
// smaller they are than the first one. It says the same of the best one that it
// had no place for, and what all of its words weigh.

enum { PLACES = 13, ENTRY = 16, MOST_CARDS = 8 };

typedef struct Word {
    double x, weight;
    int id;
} Word;

static double number(uint32_t bits) {
    float y;
    memcpy(&y, &bits, sizeof y);
    return y;
}

static double cap(double x, const RapidForm *f) {
    return f->limit > 0 ? f->limit * tanh(f->scale * x / f->limit) : x;
}

static bool word_before(const Word *a, const Word *b) {
    return a->x > b->x || (a->x == b->x && a->id < b->id);
}

static int compare_words(const void *a, const void *b) {
    return word_before(b, a) - word_before(a, b);
}

// Sums the first words that together have the part top_p of the mass: `most` is
// the weight of a word that is not known, at most.
static double nucleus_mass(const Word *named, int n, double mass, double top_p,
                           bool whole, bool upper, double most, double high) {
    const double end = mass * (top_p - 1.e-12);
    double sum = 0;
    for (int i = 0; i < n; ++i)
        if ((sum += named[i].weight) >= end) return sum;
    return whole ? sum : upper ? min_double(end + most, high) : end;
}

static int draw_told(const uint32_t *const *told, const RapidForm *f,
                     const RapidOptions *opts, double u, Word *named) {
    const bool greedy = opts->temp == 0 || opts->top_k == 1;
    const double heat = greedy ? 1 : (float)min_double(1 / opts->temp, 1.e6);
    double best = -INFINITY, known = -INFINITY;
    double sums[MOST_CARDS], first[MOST_CARDS];
    int count = 0;
    for (int c = 0; c < f->cards; ++c) {
        sums[c] = 0;
        first[c] = -INFINITY;
        for (int core = 0; core < f->cores; ++core) {
            const uint32_t *w = told[c] + ENTRY * core;
            const int n = w[0] & 0xffff;
            const double largest = number(w[2]);
            if (n > PLACES) return -4;
            sums[c] += number(w[1]);
            known = max_double(known, cap(largest - number(w[0] & 0xffff0000), f));
            for (int i = 0; i < n; ++i) {
                const double x = cap(largest - number(w[3 + i] << 16), f);
                if (!isfinite(x)) return -1;
                const int at =
                    c * f->words + core * f->each * 32 + (int)(w[3 + i] >> 16);
                const int id = f->order ? 32 * f->order[at / 32] + at % 32 : at;
                named[count++] = (Word){x, 0, id};
                first[c] = max_double(first[c], x);
            }
        }
        if (!isfinite(sums[c])) return -1;
        best = max_double(best, first[c]);
    }
    if (!count) return -4;
    if (greedy) {
        const Word *top = named;
        for (int i = 1; i < count; ++i)
            if (word_before(&named[i], top)) top = &named[i];
        return top->id;
    }
    double all = 0;  // what all words weigh
    for (int c = 0; c < f->cards; ++c) {
        if (first[c] == -INFINITY) continue;  // a card without words
        all = __builtin_fma(sums[c], exp((first[c] - best) * heat), all);
        // The cards compute with a few digits less.
        known = max_double(known, first[c] - (f->reach - .01) / heat);
    }
    // Only above `known` we have all words. Each other one weighs `most` or less.
    int above = 0;
    for (int i = 0; i < count; ++i)
        if (named[i].x > known) named[above++] = named[i];
    count = above;
    qsort(named, (size_t)count, sizeof *named, compare_words);
    const double most = exp((known - best) * heat);
    // What the words weigh that top_k and min_p leave: from low to high.
    double low = 0;
    int n = 0;
    for (; n < count && (opts->top_k <= 0 || n < opts->top_k); ++n) {
        named[n].weight = exp((named[n].x - best) * heat);
        if (named[n].weight < opts->min_p) break;
        low += named[n].weight;
    }
    // Whether these are all of them.
    const bool whole = n < count || n == opts->top_k || opts->min_p > most;
    const bool cut_off = opts->top_k > 0 && opts->top_k < opts->vocab;
    const double high =
        whole     ? low
        : cut_off ? min_double(all, __builtin_fma(opts->top_k - n, most, low))
                  : all;
    if (!cut_off && opts->min_p <= 0) low = high;
    const double least =
        u * nucleus_mass(named, n, low, opts->top_p, whole, false, most, high);
    const double largest =
        u * nucleus_mass(named, n, high, opts->top_p, whole, true, most, high);
    double sum = 0;
    for (int i = 0; i < n; ++i) {
        sum += named[i].weight;
        if (sum > least) return sum > largest ? named[i].id : -5;
    }
    return whole && n ? named[n - 1].id : -5;
}

/// Finds the word that u draws, as rapid_sample_row() does with top_p < 1.
/// told: for every card its cores, 16 words each. Returns -5 if this does not say
/// which one, and it takes the whole row.
int rapid_sample_told(const uint32_t *const *told, const RapidForm *form,
                      const RapidOptions *opts, double u) {
    if (!told || !form || !opts) return -1;
    if (form->cards < 1 || form->cards > MOST_CARDS || form->cores < 1) return -4;
    for (int c = 0; c < form->cards; ++c)
        if (!told[c]) return -1;
    const size_t most = (size_t)form->cards * (size_t)form->cores * PLACES;
    Word *named = malloc(most * sizeof *named);
    if (!named) return -5;
    const int id = draw_told(told, form, opts, u, named);
    free(named);
    return id;
}

// ---- Rows at the same time ----
// A direct draw has no second random number, so independent rows can share the
// exact scalar algorithm. The caller lends its input pages through the join.

static struct {
    pthread_mutex_t clients, mutex;
    pthread_cond_t start, done;
    unsigned generation;
    int pending, n;
    bool stopping;
    const float *rows;
    const RapidOptions *opts;
    const double *draws;
    int *ids;
    int threads;
    pthread_t thread[LANES - 1];
} pool = {.clients = PTHREAD_MUTEX_INITIALIZER,
          .mutex = PTHREAD_MUTEX_INITIALIZER,
          .start = PTHREAD_COND_INITIALIZER,
          .done = PTHREAD_COND_INITIALIZER};
static pthread_once_t pool_once = PTHREAD_ONCE_INIT;

static void draw_lane(int i) {
    if (i >= pool.n) return;
    RapidResult unused = {0};
    pool.ids[i] = rapid_sample_row(pool.rows + (int64_t)pool.opts->vocab * i, NULL,
                                   0, pool.opts, -1, -1, pool.draws[i], NULL,
                                   &unused);
}

static void *lane(void *of) {
    const int i = (int)(intptr_t)of;
    unsigned seen = 0;
    pthread_mutex_lock(&pool.mutex);
    while (true) {
        while (!pool.stopping && pool.generation == seen)
            pthread_cond_wait(&pool.start, &pool.mutex);
        if (pool.stopping) break;
        seen = pool.generation;
        pthread_mutex_unlock(&pool.mutex);
        draw_lane(i);
        pthread_mutex_lock(&pool.mutex);
        if (--pool.pending == 0) pthread_cond_signal(&pool.done);
    }
    pthread_mutex_unlock(&pool.mutex);
    return NULL;
}

// Also at exit, and before the library with the code of the threads is unloaded.
__attribute__((destructor)) static void pool_close(void) {
    pthread_mutex_lock(&pool.mutex);
    pool.stopping = true;
    pthread_mutex_unlock(&pool.mutex);
    pthread_cond_broadcast(&pool.start);
    while (pool.threads) pthread_join(pool.thread[--pool.threads], NULL);
}

static void pool_open(void) {
    for (int i = 1; i < LANES; ++i) {
        if (pthread_create(&pool.thread[i - 1], NULL, lane, (void *)(intptr_t)i)) {
            pool_close();
            return;
        }
        ++pool.threads;
    }
}

/// Draws a token from each of n rows, up to rapid_sample_lanes.
/// Returns 1, or 0 if there are no threads for it.
int rapid_sample_rows(const float *input, int n, const RapidOptions *o,
                      const double *u, int *output) {
    if (!input || !o || !u || !output || n < 0 || n > rapid_sample_lanes)
        return -1;
    pthread_once(&pool_once, pool_open);
    pthread_mutex_lock(&pool.clients);
    pthread_mutex_lock(&pool.mutex);
    const bool open = !pool.stopping;
    if (open) {
        pool.rows = input;
        pool.n = n;
        pool.opts = o;
        pool.draws = u;
        pool.ids = output;
        pool.pending = LANES - 1;
        ++pool.generation;
        pthread_mutex_unlock(&pool.mutex);
        pthread_cond_broadcast(&pool.start);
        draw_lane(0);
        pthread_mutex_lock(&pool.mutex);
        while (pool.pending) pthread_cond_wait(&pool.done, &pool.mutex);
    }
    pthread_mutex_unlock(&pool.mutex);
    pthread_mutex_unlock(&pool.clients);
    return open;
}
