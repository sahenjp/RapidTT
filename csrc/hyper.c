#include "rapidtt_c.h"
#include "rapidtt_asm.h"

#include <immintrin.h>
#include <math.h>

int rapid_top6(int batch, const float *ranked, int64_t *ids) {
    if (batch < 0 || !ranked || !ids) return -1;
    for (int r = 0; r < batch; ++r) {
        rapid_asm_top6_row(ranked + (size_t)r * 384u, ids + (size_t)r * 6u);
    }
    return 0;
}

int rapid_hyper(int batch, const float *h, const float *logits,
                const float *scales, const float *base, float *result) {
    if (batch <= 0 || !h || !logits || !scales || !base || !result) return -1;
    #pragma omp parallel for schedule(static) if(batch >= 8)
    for (int r = 0; r < batch; ++r) {
        float *dest = result + (size_t)r * 24u;
        const float *x = h + (size_t)r * 20480u;
        const float sq = rapid_asm_sum_sq_20480(x);
        // Use sqrtss directly to avoid libm domain checks on the positive sum.
        const float norm = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(sq / 20480.f + 1.e-20f)));
        for (int i = 0; i < 24; ++i) {
            const int si = (i / 4) < 2 ? (i / 4) : 2;
            dest[i] = logits[(size_t)r * 24u + (size_t)i] / norm * scales[si] + base[i];
        }
        for (int i = 0; i < 8; ++i) {
            float t = -dest[i];
            if (t < -80.f) t = -80.f;
            if (t > 80.f) t = 80.f;
            const float gate = 1.f / (1.f + expf(t));
            dest[i] = i < 4 ? gate + 1.e-6f : 2.f * gate;
        }
        float *p = dest + 8;
        for (int j = 0; j < 4; ++j) {
            float *a = p + j * 4;
            float m = a[0];
            if (a[1] > m) m = a[1];
            if (a[2] > m) m = a[2];
            if (a[3] > m) m = a[3];
            for (int k = 0; k < 4; ++k) a[k] = expf(a[k] - m);
            const float den = a[0] + a[1] + a[2] + a[3] + 1.e-6f;
            for (int k = 0; k < 4; ++k) a[k] = a[k] / den + 1.e-6f;
        }
        rapid_asm_sinkhorn_4x4(p);
    }
    return 0;
}
