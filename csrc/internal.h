// Helpers that more than one file of the library uses. Not part of the ABI.
#ifndef RAPIDTT_C_INTERNAL_H
#define RAPIDTT_C_INTERNAL_H

#include <immintrin.h>
#include <stdint.h>

static inline int64_t rapid_min_i64(int64_t a, int64_t b) {
    return b < a ? b : a;
}

/// Returns 2^k for each lane. k: from -126 to 127.
static inline __m256 rapid_power_of_two(__m256i k) {
    return _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_add_epi32(k, _mm256_set1_epi32(127)), 23));
}

/// Rounds to nearest even BF16 bits, in the lower half of each lane.
static inline __m256i rapid_bf16_rne(__m256 x) {
    const __m256i u = _mm256_castps_si256(x);
    const __m256i odd =
        _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    const __m256i up = _mm256_add_epi32(u, _mm256_set1_epi32(0x7fff));
    return _mm256_srli_epi32(_mm256_add_epi32(up, odd), 16);
}

#endif  // RAPIDTT_C_INTERNAL_H
