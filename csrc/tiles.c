#include "rapidtt_c.h"
#include "internal.h"

#include <immintrin.h>
#include <string.h>

enum { TILE_SIDE = 32, TILE_GROUP = 16, FIT_MOST = 512 };

// Preserve numpy.sum pairwise reduction order.
static float sum_pair(__m256 low, __m256 high) {
    const __m256 v = _mm256_add_ps(low, high);
    const __m256 h = _mm256_hadd_ps(v, v);
    const __m128 lo = _mm256_castps256_ps128(h);
    const __m128 hi = _mm256_extractf128_ps(h, 1);
    return (_mm_cvtss_f32(lo) + _mm_cvtss_f32(_mm_movehdup_ps(lo))) +
           (_mm_cvtss_f32(hi) + _mm_cvtss_f32(_mm_movehdup_ps(hi)));
}

static int round_group(const float *x, int bits, __m256i code[2], int below) {
    const __m256 magnitude = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 a[2] = {
        _mm256_and_ps(_mm256_loadu_ps(x), magnitude),
        _mm256_and_ps(_mm256_loadu_ps(x + 8), magnitude),
    };
    __m256 peak = _mm256_max_ps(a[0], a[1]);
    peak = _mm256_max_ps(peak, _mm256_permute2f128_ps(peak, peak, 1));
    peak = _mm256_max_ps(peak, _mm256_shuffle_ps(peak, peak, 0x4e));
    peak = _mm256_max_ps(peak, _mm256_shuffle_ps(peak, peak, 0xb1));
    const uint32_t raw = (uint32_t)_mm_cvtsi128_si32(
        _mm_castps_si128(_mm256_castps256_ps128(peak)));
    const int exponent = (int)(raw >> 23) - 127;
    if (exponent < -100) {
        code[0] = code[1] = _mm256_setzero_si256();
        return -1000;
    }
    const __m256 top = _mm256_set1_ps((float)((1 << (bits - 1)) - 1));
    const int fraction = bits - 2;
    float least = 0.f;
    int chosen = exponent;
    __m256 kept[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
    for (int e = exponent - below; e <= exponent + 1; ++e) {
        const __m256 unit = rapid_power_of_two(_mm256_set1_epi32(e - fraction));
        const __m256 inverse = rapid_power_of_two(_mm256_set1_epi32(fraction - e));
        __m256 m[2];
        __m256 d[2];
        for (int i = 0; i < 2; ++i) {
            m[i] = _mm256_min_ps(
                _mm256_round_ps(_mm256_mul_ps(a[i], inverse),
                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
                top);
            d[i] = _mm256_sub_ps(_mm256_mul_ps(m[i], unit), a[i]);
            d[i] = _mm256_mul_ps(d[i], d[i]);
        }
        const float off = sum_pair(d[0], d[1]);
        if (e == exponent - below || off < least) {
            least = off;
            chosen = e;
            kept[0] = m[0];
            kept[1] = m[1];
        }
    }
    for (int i = 0; i < 2; ++i) code[i] = _mm256_cvtps_epi32(kept[i]);
    return chosen;
}

static int round_line(const float *x, int bits, uint8_t *tile, int64_t line,
                      __m256i code[2], int below) {
    const int size = 2 * bits;
    const int e = round_group(x, bits, code, below);
    _Alignas(32) uint32_t c[TILE_GROUP];
    int live = 0;
    for (int i = 0; i < 2; ++i) {
        const __m256i nonzero = _mm256_cmpgt_epi32(code[i], _mm256_setzero_si256());
        live |= !_mm256_testz_si256(nonzero, nonzero);
        const __m256i sign = _mm256_and_si256(
            _mm256_srli_epi32(_mm256_loadu_si256((const __m256i *)(x + 8 * i)), 31),
            nonzero);
        _mm256_store_si256((__m256i *)(c + 8 * i),
                           _mm256_or_si256(code[i], _mm256_slli_epi32(sign, bits - 1)));
    }
    int biased = e + 127;
    if (biased < 0) biased = 0;
    if (biased > 254) biased = 254;
    tile[line] = live ? (uint8_t)biased : 0;
    uint8_t *to = tile + 64 + line * size;
    memset(to, 0, (size_t)size);
    for (int i = 0; i < TILE_GROUP; ++i) {
        to[i * bits / 8] |= (uint8_t)(c[i] << (i * bits % 8));
    }
    return e;
}

static void round_tile(const float *x, int bits, uint8_t *out) {
    __m256i code[2];
    for (int line = 0; line < 64; ++line) {
        round_line(x + (line / 32 * 16 + line % 16) * TILE_SIDE + line / 16 % 2 * TILE_GROUP,
                   bits, out, line, code, 0);
    }
}

int rapid_nn_pack(const float *x, int64_t down, int64_t across, int64_t row,
                  int64_t column, int bits, uint8_t *out) {
    if (!x || !out || down < 1 || across < 1 ||
        (bits != 2 && bits != 4 && bits != 8)) {
        return -1;
    }
    const int64_t bytes = 64 + 128 * bits;
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < down; ++i) {
        for (int64_t j = 0; j < across; ++j) {
            _Alignas(32) float tile[TILE_SIDE * TILE_SIDE];
            const float *from = x + (i * row + j * column) * TILE_SIDE;
            if (column == 1) {
                for (int64_t r = 0; r < TILE_SIDE; ++r) {
                    memcpy(tile + r * TILE_SIDE, from + r * row,
                           TILE_SIDE * sizeof(float));
                }
            } else {
                for (int64_t c = 0; c < TILE_SIDE; ++c) {
                    for (int64_t r = 0; r < TILE_SIDE; ++r) {
                        tile[r * TILE_SIDE + c] = from[r * row + c * column];
                    }
                }
            }
            round_tile(tile, bits, out + (i * across + j) * bytes);
        }
    }
    return 0;
}

// Rounds to five significant bits (ties to even) for LoFi weight products.
static __m256 five_bits(__m256 x) {
    const __m256i raw = _mm256_castps_si256(x);
    const __m256i odd = _mm256_and_si256(_mm256_srli_epi32(raw, 19), _mm256_set1_epi32(1));
    const __m256i up = _mm256_add_epi32(_mm256_add_epi32(raw, _mm256_set1_epi32((1 << 18) - 1)), odd);
    return _mm256_castsi256_ps(_mm256_and_si256(up, _mm256_set1_epi32(-(1 << 19))));
}

int rapid_nn_fit(float *w, const float *more, const float *back,
                 const int64_t *input, int64_t rows, int64_t across, int bits,
                 uint8_t *out, int64_t stride) {
    if (!w || !more || !back || !input || !out || rows < 1 || rows > FIT_MOST ||
        across < 1 || across > stride ||
        (bits != 2 && bits != 4 && bits != 5 && bits != 8)) {
        return -1;
    }
    const int five = (bits == 5);
    if (five) bits = 8;
    for (int64_t j = 0; j < 2 * across; ++j) {
        _Alignas(32) float error[FIT_MOST][TILE_GROUP];
        _Alignas(32) float x[TILE_GROUP];
        for (int64_t i = rows - 1; i >= 0; --i) {
            const int64_t at = i * across * TILE_SIDE + j * TILE_GROUP;
            __m256 part[4][2];
            for (int h = 0; h < 2; ++h) {
                part[0][h] = _mm256_add_ps(_mm256_loadu_ps(w + at + 8 * h),
                                           _mm256_loadu_ps(more + at + 8 * h));
                part[1][h] = part[2][h] = part[3][h] = _mm256_setzero_ps();
            }
            for (int64_t k = i + 1; k < rows; ++k) {
                const __m256 share = _mm256_broadcast_ss(back + i * rows + k);
                for (int h = 0; h < 2; ++h) {
                    part[k % 4][h] = _mm256_fmadd_ps(
                        share, _mm256_load_ps(error[k] + 8 * h), part[k % 4][h]);
                }
            }
            for (int h = 0; h < 2; ++h) {
                const __m256 want = _mm256_add_ps(
                    _mm256_add_ps(part[0][h], part[1][h]),
                    _mm256_add_ps(part[2][h], part[3][h]));
                _mm256_store_ps(x + 8 * h, five ? five_bits(want) : want);
            }
            __m256i code[2];
            const int64_t row = input[i] % TILE_SIDE;
            const int64_t line = row / 16 * 32 + (j % 2) * 16 + row % 16;
            const int e = round_line(
                x, bits,
                out + (input[i] / TILE_SIDE * stride + j / 2) * (64 + 128 * bits),
                line, code, bits <= 4);
            const __m256 unit = e < -126 ? _mm256_setzero_ps() : rapid_power_of_two(_mm256_set1_epi32(e - bits + 2));
            for (int h = 0; h < 2; ++h) {
                const __m256 sign = _mm256_and_ps(_mm256_load_ps(x + 8 * h),
                                                  _mm256_set1_ps(-0.0f));
                const __m256 rounded = _mm256_or_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(code[h]), unit), sign);
                const __m256 off = _mm256_sub_ps(_mm256_loadu_ps(w + at + 8 * h), rounded);
                _mm256_store_ps(error[i] + 8 * h, off);
                _mm256_storeu_ps(w + at + 8 * h, off);
            }
        }
    }
    return 0;
}

int rapid_nn_mxfp4(const uint8_t *codes, const uint8_t *exponents,
                   int64_t outputs, int64_t inputs, uint8_t *out) {
    if (!codes || !exponents || !out || outputs < 1 || inputs < 1 ||
        (outputs % TILE_SIDE) || (inputs % TILE_SIDE)) {
        return -1;
    }
    // Maps release E2M1 codes to local representation without negative zero.
    const __m128i here = _mm_setr_epi8(0, 13, 1, 7, 2, 3, 4, 6,
                                       0, 5, 9, 15, 10, 11, 12, 14);
    const uint64_t low = 0x0f0f0f0f0f0f0f0fu;
    const int64_t across = outputs / TILE_SIDE;
    int bad = 0;
    #pragma omp parallel for schedule(static) reduction(+:bad)
    for (int64_t i = 0; i < inputs / TILE_SIDE; ++i) {
        for (int64_t j = 0; j < across; ++j) {
            uint8_t *tile = out + (i * across + j) * 576;
            for (int64_t line = 0; line < 64; ++line) {
                const int64_t output = j * TILE_SIDE + line / 32 * 16 + line % 16;
                uint64_t c;
                memcpy(&c, codes + (output * inputs + i * TILE_SIDE + line / 16 % 2 * TILE_GROUP) / 2, 8);
                const __m128i x = _mm_shuffle_epi8(
                    here, _mm_set_epi64x((long long)((c >> 4) & low), (long long)(c & low)));
                c = ((uint64_t)_mm_extract_epi64(x, 1) << 4) | (uint64_t)_mm_cvtsi128_si64(x);
                memcpy(tile + 64 + line * 8, &c, 8);
                const int e = exponents[output * inputs / TILE_SIDE + i] + 2;
                bad += (c != 0 && e > 254);
                tile[line] = c ? (uint8_t)e : 0;
            }
        }
    }
    return bad ? -2 : 0;
}
