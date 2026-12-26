#include "rapidtt_c.h"
#include "internal.h"

#include <immintrin.h>
#include <math.h>
#include <string.h>

enum { LDLQ_LANES = 8, LDLQ_GROUP = 16, LDLQ_MOST = 128 };

static inline __m256 round_lane(__m256 a, __m256 unit, __m256 inverse_unit,
                                __m256 top) {
    const __m256 q = _mm256_round_ps(_mm256_mul_ps(a, inverse_unit),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return _mm256_mul_ps(_mm256_min_ps(q, top), unit);
}

static void quantize(int first_step, __m256 *x, __m256 *error, const float *u,
                     int64_t stride, const float *inverse, const int *bits,
                     int cols) {
    const __m256 magnitude = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 sign = _mm256_castsi256_ps(_mm256_set1_epi32((int)0x80000000u));
    _Alignas(32) int fraction[LDLQ_LANES];
    _Alignas(32) float largest[LDLQ_LANES];
    for (int l = 0; l < LDLQ_LANES; ++l) {
        fraction[l] = bits[l] - 2;
        largest[l] = (float)((1 << (bits[l] - 1)) - 1);
    }
    const __m256i shift = _mm256_load_si256((const __m256i *)fraction);
    const __m256 top = _mm256_load_ps(largest);
    for (int first = 0; first < cols; first += LDLQ_GROUP) {
        __m256 *w = x + first;
        const float *block = u + (int64_t)first * stride + first;
        __m256 peak = _mm256_set1_ps(1e-30f);
        for (int j = 0; j < LDLQ_GROUP; ++j) {
            peak = _mm256_max_ps(peak, _mm256_and_ps(w[j], magnitude));
        }
        const __m256i raw = _mm256_castps_si256(peak);
        __m256i exponent = _mm256_sub_epi32(_mm256_srli_epi32(raw, 23),
                                            _mm256_set1_epi32(127));
        // Match log2f() rounding up just below a power of two.
        const __m256i below = _mm256_cmpgt_epi32(
            _mm256_and_si256(raw, _mm256_set1_epi32(0x7fffff)),
            _mm256_set1_epi32(0x7fffff - 64));
        if (!_mm256_testz_si256(below, below)) {
            _Alignas(32) float value[LDLQ_LANES];
            _Alignas(32) int floors[LDLQ_LANES];
            _mm256_store_ps(value, peak);
            for (int l = 0; l < LDLQ_LANES; ++l) {
                floors[l] = (int)floorf(log2f(value[l]));
            }
            exponent = _mm256_load_si256((const __m256i *)floors);
        }
        __m256 least = _mm256_set1_ps(INFINITY);
        __m256i best = exponent;
        for (int step = first_step; step <= 1; ++step) {
            const __m256i e = _mm256_add_epi32(exponent, _mm256_set1_epi32(step));
            const __m256i k = _mm256_sub_epi32(e, shift);
            const __m256 unit = rapid_power_of_two(k);
            const __m256 inverse_unit = rapid_power_of_two(
                _mm256_sub_epi32(_mm256_setzero_si256(), k));
            __m256 sum = _mm256_setzero_ps();
            for (int j = 0; j < LDLQ_GROUP; ++j) {
                const __m256 a = _mm256_and_ps(w[j], magnitude);
                const __m256 d = _mm256_sub_ps(round_lane(a, unit, inverse_unit, top), a);
                sum = _mm256_add_ps(sum, _mm256_mul_ps(d, d));
            }
            const __m256 better = _mm256_cmp_ps(sum, least, _CMP_LT_OQ);
            least = _mm256_blendv_ps(least, sum, better);
            best = _mm256_castps_si256(
                _mm256_blendv_ps(_mm256_castsi256_ps(best), _mm256_castsi256_ps(e), better));
        }
        const __m256i k = _mm256_sub_epi32(best, shift);
        const __m256 unit = rapid_power_of_two(k);
        const __m256 inverse_unit = rapid_power_of_two(
            _mm256_sub_epi32(_mm256_setzero_si256(), k));
        for (int j = 0; j < LDLQ_GROUP; ++j) {
            const __m256 a = round_lane(_mm256_and_ps(w[j], magnitude), unit, inverse_unit, top);
            const __m256 q = _mm256_or_ps(a, _mm256_and_ps(w[j], sign));
            const __m256 e = _mm256_mul_ps(_mm256_sub_ps(w[j], q), _mm256_set1_ps(inverse[first + j]));
            w[j] = q;
            error[first + j] = e;
            for (int i = j + 1; i < LDLQ_GROUP; ++i) {
                w[i] = _mm256_sub_ps(w[i], _mm256_mul_ps(e, _mm256_set1_ps(block[(int64_t)j * stride + i])));
            }
        }
        for (int i = first + LDLQ_GROUP; i < cols; ++i) {
            __m256 sum = _mm256_setzero_ps();
            for (int j = 0; j < LDLQ_GROUP; ++j) {
                sum = _mm256_add_ps(
                    sum, _mm256_mul_ps(error[first + j],
                                       _mm256_set1_ps(u[(int64_t)(first + j) * stride + i])));
            }
            x[i] = _mm256_sub_ps(x[i], sum);
        }
    }
}

static int ldlq_impl(int first_step, const float *w, int64_t w_stride,
                     const float *p, int64_t p_stride, const float *u,
                     int64_t u_stride, const uint8_t *bits, int64_t rows,
                     int cols, float *q, int64_t q_stride, float *e,
                     int64_t e_stride) {
    if (!w || !u || !bits || !q || !e || rows < 1 || cols < LDLQ_GROUP ||
        cols > LDLQ_MOST || (cols % LDLQ_GROUP)) {
        return -1;
    }
    for (int64_t r = 0; r < rows; ++r) {
        if (bits[r] != 2 && bits[r] != 4) return -2;
    }
    float inverse[LDLQ_MOST];
    for (int j = 0; j < cols; ++j) inverse[j] = 1.0f / u[(int64_t)j * u_stride + j];
    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < rows; r += LDLQ_LANES) {
        const int live = (rows - r) < LDLQ_LANES ? (int)(rows - r) : LDLQ_LANES;
        __m256 x[LDLQ_MOST];
        __m256 error[LDLQ_MOST];
        _Alignas(32) float lane[LDLQ_LANES];
        int row_bits[LDLQ_LANES];
        for (int l = 0; l < LDLQ_LANES; ++l) {
            const int idx = l < (live - 1) ? l : (live - 1);
            row_bits[l] = bits[r + idx];
        }
        for (int c = 0; c < cols; ++c) {
            for (int l = 0; l < LDLQ_LANES; ++l) {
                const int idx = l < (live - 1) ? l : (live - 1);
                const int64_t row = r + idx;
                lane[l] = p ? w[row * w_stride + c] - p[row * p_stride + c]
                            : w[row * w_stride + c];
            }
            x[c] = _mm256_load_ps(lane);
        }
        quantize(first_step, x, error, u, u_stride, inverse, row_bits, cols);
        for (int c = 0; c < cols; ++c) {
            _mm256_store_ps(lane, x[c]);
            for (int l = 0; l < live; ++l) q[(r + l) * q_stride + c] = lane[l];
            _mm256_store_ps(lane, error[c]);
            for (int l = 0; l < live; ++l) e[(r + l) * e_stride + c] = lane[l];
        }
    }
    return 0;
}

int rapid_ldlq(const float *w, int64_t w_stride, const float *p,
               int64_t p_stride, const float *u, int64_t u_stride,
               const uint8_t *bits, int64_t rows, int cols, float *q,
               int64_t q_stride, float *e, int64_t e_stride) {
    return ldlq_impl(-1, w, w_stride, p, p_stride, u, u_stride, bits, rows, cols,
                     q, q_stride, e, e_stride);
}

int rapid_ldlq_up(const float *w, int64_t w_stride, const float *p,
                  int64_t p_stride, const float *u, int64_t u_stride,
                  const uint8_t *bits, int64_t rows, int cols, float *q,
                  int64_t q_stride, float *e, int64_t e_stride) {
    return ldlq_impl(0, w, w_stride, p, p_stride, u, u_stride, bits, rows, cols,
                     q, q_stride, e, e_stride);
}

int rapid_tiles(const float *x, int64_t matrices, int64_t rows, int64_t cols,
                int bf16, void *out) {
    if (!x || !out || matrices < 1 || rows < 32 || (rows % 32) || cols < 32 ||
        (cols % 32)) {
        return -1;
    }
    const int64_t down = rows / 32;
    const int64_t across = cols / 32;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int64_t m = 0; m < matrices; ++m) {
        for (int64_t i = 0; i < down; ++i) {
            for (int64_t j = 0; j < across; ++j) {
                for (int line = 0; line < 64; ++line) {
                    const int64_t row = i * 32 + line / 32 * 16 + line % 16;
                    const int64_t col = j * 32 + line / 16 % 2 * 16;
                    const float *from = x + (m * rows + row) * cols + col;
                    const int64_t to = ((m * down + i) * across + j) * 1024 + line * 16;
                    if (!bf16) {
                        memcpy((float *)out + to, from, 16u * sizeof(float));
                        continue;
                    }
                    const __m256i both = _mm256_packus_epi32(
                        rapid_bf16_rne(_mm256_loadu_ps(from)),
                        rapid_bf16_rne(_mm256_loadu_ps(from + 8)));
                    _mm256_storeu_si256((__m256i *)((uint16_t *)out + to),
                                        _mm256_permute4x64_epi64(both, 0xd8));
                }
            }
        }
    }
    return 0;
}
