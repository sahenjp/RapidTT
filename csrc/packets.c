#include "rapidtt_c.h"
#include "rapidtt_asm.h"

#include <immintrin.h>

// The first 1536 bytes hold 12 vectors of packed 5-trit bytes (valid: 0..242).
static int valid_trits_1536(const uint8_t *packet) {
    __m256i mx = _mm256_setzero_si256();
    for (int off = 0; off < 1536; off += 32) {
        const __m256i v = _mm256_loadu_si256((const __m256i *)(packet + off));
        mx = _mm256_max_epu8(mx, v);
    }
    const __m256i excess = _mm256_subs_epu8(mx, _mm256_set1_epi8((char)242));
    return _mm256_testz_si256(excess, excess);
}

int rapid_tb1920(const uint8_t *packets, int64_t count, uint8_t *out) {
    if (count < 0 || (count && (!packets || !out))) return -1;
    int bad = 0;
    #pragma omp parallel for reduction(|:bad) schedule(static) if(count >= 64)
    for (int64_t i = 0; i < count; ++i) {
        const uint8_t *pkt = packets + i * 1792;
        bad |= !valid_trits_1536(pkt);
        rapid_asm_tb1920_packet(pkt, out + i * 1920);
    }
    return bad ? -2 : 0;
}
