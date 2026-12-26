// Which rows of the n-gram table the last tokens of a text look up, and these
// rows in BF16. A row of the file is `width` numbers in BFP8: the exponents of
// its groups of 16, then a byte for every number.
#define _GNU_SOURCE
#include "rapidtt_c.h"

#include <errno.h>
#include <fcntl.h>
#include <immintrin.h>
#include <stdbool.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/uio.h>
#include <unistd.h>

#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif

enum { MOST = 1024 };  // bytes of a row

// 7-bit magnitudes with their signs, times 2^(exponent-127-6): exact in BF16.
// A group that is not zero has an exponent of 27 at least.
static void decode(const uint8_t *row, int width, uint16_t *out) {
    const uint8_t *codes = row + width / 16;
    const __m256i magnitude = _mm256_set1_epi32(127);
    const __m256i sign = _mm256_set1_epi32(128);
    for (int g = 0; g < width / 16; ++g, codes += 16, out += 16) {
        const int exponent = (row[g] > 7 ? row[g] : 7) - 6;
        const __m256 unit = _mm256_castsi256_ps(_mm256_set1_epi32(exponent << 23));
        __m256i half[2];
        for (int i = 0; i < 2; ++i) {
            const __m256i c = _mm256_cvtepu8_epi32(
                _mm_loadl_epi64((const __m128i *)(codes + 8 * i)));
            const __m256 x = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_and_si256(c, magnitude)), unit);
            half[i] = _mm256_or_si256(
                _mm256_srli_epi32(_mm256_castps_si256(x), 16),
                _mm256_slli_epi32(_mm256_and_si256(c, sign), 8));
        }
        _mm256_storeu_si256(
            (__m256i *)out,
            _mm256_permute4x64_epi64(_mm256_packus_epi32(half[0], half[1]), 0xd8));
    }
}

static inline void fetch(const uint8_t *row, int size) {
    for (int b = 0; b < size + 63; b += 64)
        _mm_prefetch((const char *)row + (b < size - 1 ? b : size - 1),
                     _MM_HINT_T0);
}

// The rows are anywhere in memory, so later ones are fetched ahead of decoding.
static void copy_some(const uint8_t *table, int size, int width,
                      const uint64_t *keys, int64_t count, uint16_t *out) {
    for (int64_t i = 0; i < 16 && i < count; ++i)
        fetch(table + keys[i] * (uint64_t)size, size);
    for (int64_t i = 0; i < count; ++i) {
        if (i + 16 < count) fetch(table + keys[i + 16] * (uint64_t)size, size);
        decode(table + keys[i] * (uint64_t)size, width, out + i * width);
    }
}

static int64_t read_some(int fd, int size, int width, const uint64_t *keys,
                         int64_t count, uint16_t *out) {
    uint8_t row[MOST];
    int64_t missing[256], misses = 0;
    for (int64_t first = 0; first < count; first += 256) {
        const int64_t end = first + 256 < count ? first + 256 : count;
        int n = 0;
        for (int64_t i = first; i < end; ++i) {
            const struct iovec v = {row, (size_t)size};
            if (preadv2(fd, &v, 1, (off_t)keys[i] * size, RWF_NOWAIT) == size)
                decode(row, width, out + i * width);
            else
                missing[n++] = i;
        }
        // The others are not in memory. The disk reads them all at the same time.
        for (int j = 0; j < n; ++j)
            posix_fadvise(fd, (off_t)keys[missing[j]] * size, size,
                          POSIX_FADV_WILLNEED);
        for (int j = 0; j < n; ++j) {
            const int64_t i = missing[j];
            ssize_t got;
            do {
                got = pread(fd, row, (size_t)size, (off_t)keys[i] * size);
            } while (got < 0 && errno == EINTR);
            if (got != size) return got < 0 ? -errno : -EIO;
            decode(row, width, out + i * width);
        }
        misses += n;
    }
    return misses;
}

/// Writes the rows [count, (order-1)*heads] for tokens[order-1 + i*stride].
/// hash: order, heads, pad, known, other, then factors [order], primes and offsets
/// [(order-1)*heads]. Tokens from `known` on count as `other`, and everything
/// before a `pad`, the end of a text, is `pad`.
int rapid_ngram_keys(const uint64_t *hash, const int64_t *tokens,
                     int64_t stride, int64_t count, uint64_t *keys) {
    if (!hash || !tokens || !keys || stride < 1 || count < 1 || hash[0] < 2 ||
        hash[1] < 1)
        return -1;
    const int order = (int)hash[0], heads = (int)hash[1];
    const uint64_t pad = hash[2], known = hash[3], other = hash[4];
    const uint64_t *factors = hash + 5, *primes = factors + order;
    const uint64_t *offsets = primes + (order - 1) * heads;
    for (int64_t r = 0; r < count; ++r) {
        const int64_t *at = tokens + order - 1 + r * stride;
        uint64_t code = 0;
        bool ended = false;
        for (int i = 0; i < order; ++i) {
            uint64_t token = ended ? pad : (uint64_t)at[-i];
            if (token >= known) token = other;
            ended |= i && token == pad;
            code ^= token * factors[i];
            if (!i) continue;
            for (int h = 0; h < heads; ++h) {
                const int j = (i - 1) * heads + h;
                *keys++ = offsets[j] + code % primes[j];
            }
        }
    }
    return 0;
}

/// Reads rows `keys` as BF16 [count, width].
/// Returns how many came from the disk, or a negative error.
/// @param table - The whole mapped file if it is in memory, else NULL.
int64_t rapid_ngram_read(int fd, const uint8_t *table, int64_t rows, int width,
                         const uint64_t *keys, int64_t count, uint16_t *out) {
    const int size = width / 16 + width;
    if (!keys || !out || rows <= 0 || width < 16 || width % 16 || size > MOST ||
        count < 1)
        return -EINVAL;
    for (int64_t i = 0; i < count; ++i)
        if (keys[i] >= (uint64_t)rows) return -EINVAL;
    // A step stays on its core, a chunk of a prompt does not.
    const int parts = (int)(count / 1024 + 1 < 8 ? count / 1024 + 1 : 8);
    int64_t found[8] = {0};
#pragma omp parallel for num_threads(parts) if (parts > 1)
    for (int p = 0; p < parts; ++p) {
        const int64_t first = count * p / parts, end = count * (p + 1) / parts;
        const uint64_t *some = keys + first;
        uint16_t *to = out + first * width;
        if (table)
            copy_some(table, size, width, some, end - first, to);
        else
            found[p] = read_some(fd, size, width, some, end - first, to);
    }
    int64_t misses = 0;
    for (int p = 0; p < parts; ++p) {
        if (found[p] < 0) return found[p];
        misses += found[p];
    }
    return misses;
}

/// Brings a mapped file into memory and waits until it is there.
/// Returns 0 or a negative error, -ECANCELED once *stop is set.
int rapid_ngram_load(int fd, void *table, int64_t bytes,
                     const volatile int *stop) {
    if (!table || !stop || bytes <= 0) return -EINVAL;
    const int64_t step = 4 << 20;
    // A page that has gone comes back alone.
    if (madvise(table, (size_t)bytes, MADV_RANDOM)) return -errno;
    // A fault on this mapping reads a page at a time. Read contiguous runs into
    // the file cache before installing their page entries.
    int error = 0;
#pragma omp parallel num_threads(2) if (bytes > step) reduction(min : error)
    {
        uint8_t *buffer = malloc((size_t)(bytes < step ? bytes : step));
        if (!buffer) error = -ENOMEM;
#pragma omp for schedule(static)
        for (int64_t at = 0; at < bytes; at += step) {
            if (*stop) error = -ECANCELED;
            if (error < 0) continue;
            const int64_t n = bytes - at < step ? bytes - at : step;
            ssize_t got;
            do {
                got = pread(fd, buffer, (size_t)n, at);
            } while (got < 0 && errno == EINTR);
            if (got != n)
                error = got < 0 ? -errno : -EIO;
            else if (madvise((char *)table + at, (size_t)n, MADV_POPULATE_READ))
                error = -errno;
        }
        free(buffer);
    }
    return error;
}

/// Starts to read those of the rows `keys` that are not in memory.
void rapid_ngram_ahead(int fd, int width, const uint64_t *keys, int64_t count) {
    if (count <= 0 || !keys || width <= 0) return;
    const int size = width / 16 + width;
    for (int64_t i = 0; i < count; ++i)
        posix_fadvise(fd, (off_t)keys[i] * size, size, POSIX_FADV_WILLNEED);
}
