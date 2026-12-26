#include "rapidtt_c.h"
#include "internal.h"

#include <immintrin.h>
#include <string.h>

static inline void store_bf16_16(__m256 lo, __m256 hi, uint16_t *dst) {
    const __m256i packed = _mm256_permute4x64_epi64(
        _mm256_packus_epi32(rapid_bf16_rne(lo), rapid_bf16_rne(hi)), 0xd8);
    _mm256_storeu_si256((__m256i *)dst, packed);
}

int rapid_gather(const uint16_t *const *pages, int page_count, int count,
                 const int64_t *ids, int rows, int first, int width,
                 float *out) {
    if (!pages || !ids || !out || count <= 0 || count > 1048576 || rows <= 0 ||
        rows > 1048576 || page_count != (count + 255) / 256 || first < 0 ||
        first > 640 || width <= 0 || width > 640 - first || (width % 8)) {
        return -1;
    }
    for (int p = 0; p < page_count; ++p) {
        if (!pages[p]) return -1;
    }
    for (int i = 0; i < rows; ++i) {
        if (ids[i] < 0 || ids[i] >= count) return -2;
    }
    #pragma omp parallel for schedule(static) if (rows >= 4096)
    for (int i = 0; i < rows; ++i) {
        const int row = (int)ids[i];
        const uint16_t *src = pages[row / 256] + (row % 256) * 640 + first;
        float *dst = out + (size_t)i * (size_t)width;
        int j = 0;
        for (; j + 16 <= width; j += 16) {
            const __m256 a = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + j)));
            const __m256 b = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + j + 8)));
            _mm256_storeu_ps(dst + j, a);
            _mm256_storeu_ps(dst + j + 8, b);
        }
        if (j < width) {
            _mm256_storeu_ps(dst + j, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + j))));
        }
    }
    return 0;
}

int rapid_index(const uint16_t *const *pages, int page_count, int count,
                const float *q, const float *weights, float *output) {
    if (!pages || !q || !weights || !output || count <= 0 || count > 1048576 ||
        page_count != (count + 255) / 256) {
        return -1;
    }
    for (int p = 0; p < page_count; ++p) {
        if (!pages[p]) return -1;
    }
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < page_count; ++p) {
        const uint16_t *page = pages[p];
        const int n = (count - 256 * p) < 256 ? (count - 256 * p) : 256;
        for (int r = 0; r < n; r += 2) {
            _Alignas(32) float key[2][128];
            for (int lane = 0; lane < 2; ++lane) {
                const int idx = (n - 1) < (r + lane) ? (n - 1) : (r + lane);
                const uint16_t *k = page + idx * 640 + 512;
                for (int i = 0; i < 128; i += 8) {
                    const __m128i v = _mm_loadu_si128((const __m128i *)(k + i));
                    _mm256_store_ps(key[lane] + i, _mm256_cvtph_ps(v));
                }
            }
            __m256 acc[2][4];
            for (int lane = 0; lane < 2; ++lane) {
                for (int j = 0; j < 4; ++j) acc[lane][j] = _mm256_setzero_ps();
            }
            for (int i = 0; i < 128; ++i) {
                const __m256 a = _mm256_set1_ps(key[0][i]);
                const __m256 b = _mm256_set1_ps(key[1][i]);
                for (int j = 0; j < 4; ++j) {
                    const __m256 x = _mm256_loadu_ps(q + 32 * i + 8 * j);
                    acc[0][j] = _mm256_fmadd_ps(x, a, acc[0][j]);
                    acc[1][j] = _mm256_fmadd_ps(x, b, acc[1][j]);
                }
            }
            for (int lane = 0; lane < 2 && r + lane < n; ++lane) {
                __m256 total = _mm256_setzero_ps();
                for (int j = 0; j < 4; ++j) {
                    const __m256 pos = _mm256_max_ps(acc[lane][j], _mm256_setzero_ps());
                    total = _mm256_fmadd_ps(pos, _mm256_loadu_ps(weights + 8 * j), total);
                }
                _Alignas(32) float tmp[8];
                _mm256_store_ps(tmp, total);
                float value = 0.f;
                for (int j = 0; j < 8; ++j) value += tmp[j];
                output[p * 256 + r + lane] = value;
            }
        }
    }
    return 0;
}

enum { ROWS_KIND_FP32 = 0, ROWS_KIND_BF16 = 30 };

static size_t row_bytes(int kind, int cols) {
    if (kind == ROWS_KIND_BF16) return (size_t)cols * 2u;
    if (kind == ROWS_KIND_FP32) return (size_t)cols * 4u;
    return 0u;
}

static inline __m256 load_fp32(const char *row, int i) {
    return _mm256_loadu_ps((const float *)(row + 4 * i));
}

static inline __m256 load_bf16(const char *row, int i) {
    const __m128i v = _mm_loadu_si128((const __m128i *)(row + 2 * i));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16));
}

#define DEFINE_DOT(name, batch, load_fn)                                           \
    static inline void name(const char *row, int cols, const float *x, float *y,   \
                            int rows) {                                            \
        __m256 sums[batch];                                                        \
        for (int b = 0; b < (batch); ++b) sums[b] = _mm256_setzero_ps();           \
        for (int k = 0; k < cols; k += 8) {                                        \
            const __m256 weight = load_fn(row, k);                                 \
            for (int b = 0; b < (batch); ++b) {                                    \
                const __m256 xv = _mm256_loadu_ps(x + (size_t)b * (size_t)cols + k); \
                sums[b] = _mm256_add_ps(sums[b], _mm256_mul_ps(weight, xv));       \
            }                                                                      \
        }                                                                          \
        for (int b = 0; b < (batch); ++b) {                                        \
            _Alignas(32) float lanes[8];                                           \
            _mm256_store_ps(lanes, sums[b]);                                       \
            float result = 0.f;                                                    \
            for (int j = 0; j < 8; ++j) result += lanes[j];                        \
            y[(size_t)b * (size_t)rows] = result;                                  \
        }                                                                          \
    }

DEFINE_DOT(dot_bf16_8, 8, load_bf16)
DEFINE_DOT(dot_bf16_4, 4, load_bf16)
DEFINE_DOT(dot_bf16_2, 2, load_bf16)
DEFINE_DOT(dot_bf16_1, 1, load_bf16)

DEFINE_DOT(dot_fp32_8, 8, load_fp32)
DEFINE_DOT(dot_fp32_4, 4, load_fp32)
DEFINE_DOT(dot_fp32_2, 2, load_fp32)
DEFINE_DOT(dot_fp32_1, 1, load_fp32)

#define DEFINE_MULTIPLY(name, prefix)                                              \
    static void name(const char *row, int cols, const float *x, float *y,          \
                     int rows, int batch) {                                        \
        size_t i = 0;                                                              \
        for (; batch >= 8; batch -= 8) {                                           \
            prefix##_8(row, cols, x + i * (size_t)cols, y + i * (size_t)rows, rows); \
            i += 8;                                                                \
        }                                                                          \
        if (batch & 4) {                                                           \
            prefix##_4(row, cols, x + i * (size_t)cols, y + i * (size_t)rows, rows); \
            i += 4;                                                                \
        }                                                                          \
        if (batch & 2) {                                                           \
            prefix##_2(row, cols, x + i * (size_t)cols, y + i * (size_t)rows, rows); \
            i += 2;                                                                \
        }                                                                          \
        if (batch & 1) {                                                           \
            prefix##_1(row, cols, x + i * (size_t)cols, y + i * (size_t)rows, rows); \
        }                                                                          \
    }

DEFINE_MULTIPLY(multiply_bf16, dot_bf16)
DEFINE_MULTIPLY(multiply_fp32, dot_fp32)

static void widen_fp32(const char *row, int cols, float *out) {
    memcpy(out, row, (size_t)cols * 4u);
}

static void widen_bf16(const char *row, int cols, float *out) {
    for (int i = 0; i < cols; ++i) {
        uint16_t v;
        memcpy(&v, row + 2 * i, sizeof v);
        const uint32_t bits = (uint32_t)v << 16;
        memcpy(out + i, &bits, sizeof bits);
    }
}

int rapid_rows(int kind, const char *input, size_t bytes, int rows, int cols,
               const float *x, int batch, float *out) {
    if (!input || !out || rows < 1 || cols < 1 || cols > 32768 || batch < 1 ||
        (x ? (cols % 8) : (batch != 1))) {
        return -1;
    }
    const size_t stride = row_bytes(kind, cols);
    if (!stride) return -2;
    if (stride * (size_t)rows != bytes) return -3;
    #pragma omp parallel for schedule(static) if ((size_t)rows * (size_t)cols * (size_t)batch >= 131072u)
    for (int r = 0; r < rows; ++r) {
        const char *row = input + (size_t)r * stride;
        if (x && kind == ROWS_KIND_BF16) multiply_bf16(row, cols, x, out + r, rows, batch);
        else if (x) multiply_fp32(row, cols, x, out + r, rows, batch);
        else if (kind == ROWS_KIND_BF16) widen_bf16(row, cols, out + (size_t)r * (size_t)cols);
        else widen_fp32(row, cols, out + (size_t)r * (size_t)cols);
    }
    return 0;
}

int rapid_stream_weights(const char *input, size_t bytes, int n, int k,
                         uint16_t *out, size_t elements,
                         const float *column_scale) {
    const size_t stride = (size_t)k * 2u;
    const size_t pitch = ((size_t)(k / 256) | 1u) * (size_t)8192u;
    if (!input || !out || n <= 0 || (n % 32) || k <= 0 || (k % 256) || k > 8192 ||
        elements != (size_t)(n / 32) * pitch) {
        return -1;
    }
    if (stride * (size_t)n != bytes) return -3;
    #pragma omp parallel for schedule(static)
    for (int stripe = 0; stripe < n / 32; ++stripe) {
        uint16_t *base = out + (size_t)stripe * pitch;
        for (int r = 0; r < 32; ++r) {
            uint16_t *line = base + (r / 16) * 512 + (r % 16) * 16;
            const char *row = input + ((size_t)stripe * 32u + (size_t)r) * stride;
            for (int c = 0; c < k; c += 16) {
                uint16_t *dst = line + (c / 32) * 1024 + ((c % 32) / 16) * 256;
                if (column_scale) {
                    const __m256 lo = _mm256_mul_ps(load_bf16(row, c),
                                                    _mm256_loadu_ps(column_scale + c));
                    const __m256 hi = _mm256_mul_ps(load_bf16(row, c + 8),
                                                    _mm256_loadu_ps(column_scale + c + 8));
                    store_bf16_16(lo, hi, dst);
                } else {
                    memcpy(dst, row + (size_t)c * 2u, 16u * sizeof(uint16_t));
                }
            }
        }
        const size_t used = (size_t)32u * (size_t)k;
        memset(base + used, 0, (pitch - used) * sizeof(uint16_t));
    }
    return 0;
}

static void bfp_tile(const uint16_t *src, uint8_t *tile, int bits) {
    const int sign = 1 << (bits - 1);
    for (int row = 0; row < 64; ++row, src += 16) {
        int shared = 0;
        for (int i = 0; i < 16; ++i) {
            const int exp = (src[i] >> 7) & 255;
            if (exp > shared) shared = exp;
        }
        tile[row] = (uint8_t)shared;
        uint8_t codes[16];
        for (int i = 0; i < 16; ++i) {
            const int exp = (src[i] >> 7) & 255;
            const int m = exp ? 128 + (src[i] & 127) : 0;
            // Shift >= 9 rounds every BF16 significand to zero.
            const int raw_shift = 9 - bits + shared - exp;
            const int shift = raw_shift < 9 ? raw_shift : 9;
            const int bias = (1 << (shift - 1)) - 1 + ((m >> shift) & 1);
            const int shifted = (m + bias) >> shift;
            const int q = shifted < (sign - 1) ? shifted : (sign - 1);
            codes[i] = (uint8_t)((q && (src[i] & 0x8000)) ? (q | sign) : q);
        }
        uint8_t *out = tile + 64 + row * 2 * bits;
        if (bits == 8) {
            memcpy(out, codes, 16);
        } else {
            for (int j = 0; j < 8; ++j) {
                out[j] = (uint8_t)(codes[2 * j] | (codes[2 * j + 1] << 4));
            }
        }
    }
}

int rapid_bfp_weights(int bits, const uint16_t *src, size_t bytes, uint8_t *out,
                      size_t out_bytes) {
    if ((bits != 4 && bits != 8) || !src || !out || !bytes || (bytes % 16384u)) {
        return -1;
    }
    const size_t tiles = bytes / 2048u;
    const size_t pitch = 64u + 128u * (size_t)bits;
    if (out_bytes != tiles * pitch) return -2;
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < tiles; ++i) {
        bfp_tile(src + i * 1024u, out + i * pitch, bits);
    }
    return 0;
}

int rapid_tile_rows(const float *src, int height, int rows, size_t width,
                    float *out) {
    if (!src || !out || height < 1 || height > 32 || rows < 1 || rows > height ||
        !width || (width % 32u)) {
        return -1;
    }
    #pragma omp parallel for schedule(static) if ((size_t)rows * width >= 262144u)
    for (size_t c = 0; c < width; c += 32u) {
        const float *tile = src + c * (size_t)height;
        for (int r = 0; r < rows; ++r) {
            const float *line = tile + (r / 16) * 512 + (r % 16) * 16;
            float *dst = out + (size_t)r * width + c;
            memcpy(dst, line, 16u * sizeof(float));
            const int rem = height - (r / 16) * 16;
            const int face_rows = rem < 16 ? rem : 16;
            memcpy(dst + 16, line + face_rows * 16, 16u * sizeof(float));
        }
    }
    return 0;
}

// Packs activations into face order; overhanging right-face rows use left tail.
int rapid_activation(const float *x, int rows, int groups, int k, int height,
                     uint16_t *out) {
    if (!x || !out || rows < 1 || rows > height || height > 32 ||
        ((height % 16) && height != rows) ||
        (groups != 1 && groups != 8) || k < 256 || k > 8192 || (k % 256)) {
        return -1;
    }
    for (int g = 0; g < groups; ++g) {
        for (int i = 0; i < k; i += 32) {
            uint16_t *tile = out + (size_t)(g * k + i) * (size_t)height;
            if (height == 32 || height == 16) {
                const float *src_base = x + (size_t)g * (size_t)k + i;
                const size_t row_stride = (size_t)groups * (size_t)k;
                for (int r = 0; r < rows; ++r) {
                    const float *src = src_base + (size_t)r * row_stride;
                    uint16_t *line = tile + (r >> 4) * 512 + (r & 15) * 16;
                    store_bf16_16(_mm256_loadu_ps(src), _mm256_loadu_ps(src + 8), line);
                    store_bf16_16(_mm256_loadu_ps(src + 16), _mm256_loadu_ps(src + 24), line + 256);
                }
            } else {
                for (int r = 0; r < rows; ++r) {
                    const float *src = x + (size_t)(r * groups + g) * (size_t)k + i;
                    uint16_t *line = tile + (r / 16) * 512 + (r % 16) * 16;
                    const int rem = height - (r / 16) * 16;
                    const int h = rem < 16 ? rem : 16;
                    const int right = (r % 16 >= 2 * h - 16) ? (h < (16 - h) ? h : (16 - h)) : 16;
                    store_bf16_16(_mm256_loadu_ps(src), _mm256_loadu_ps(src + 8), line);
                    store_bf16_16(_mm256_loadu_ps(src + 16), _mm256_loadu_ps(src + 24),
                                  line + right * 16);
                }
            }
            for (int r = rows; r < height; ++r) {
                uint16_t *line = tile + (r / 16) * 512 + (r % 16) * 16;
                memset(line, 0, 32);
                memset(line + 256, 0, 32);
            }
        }
    }
    return 0;
}
