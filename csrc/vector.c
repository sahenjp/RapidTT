#include "rapidtt_c.h"
#include "rapidtt_asm.h"

int rapid_rotate(int rows, float *x, const float *c, const float *s) {
    if (rows < 1 || !x || !c || !s) return -1;
    return rapid_asm_rotate_heads(1, 0, rows, x, c, s);
}

// Q shares a projection with Q_a and KV; skip those columns between tokens.
int rapid_rotate_batch(int batch, size_t stride, float *x, const float *c,
                       const float *s) {
    if (batch < 1 || stride < 64u * 512u || !x || !c || !s) return -1;
    return rapid_asm_rotate_heads(batch, stride, 64, x, c, s);
}

// Reduces pre-filtered rows in routing order; wire mode skips empty sums.
int rapid_combine(int batch, int count, const uint8_t *lengths,
                  const float *src, float *out, uint8_t *wire) {
    if (batch < 1 || count < 0 || !lengths || !src || (!out == !wire)) return -1;
    int first = 0;
    int sent = 0;
    int bad = 0;
    for (int r = 0; r < batch; ++r) {
        const int n = lengths[r];
        if (n > 6 || n > count - first) return -1;
        if (!n && wire) continue;
        float *dst = out ? out + (size_t)r * 5120u : NULL;
        uint8_t *pkt = wire ? wire + (size_t)sent * 10240u : NULL;
        bad |= rapid_asm_combine_row(n, src + (size_t)first * 5120u, dst, pkt);
        first += n;
        ++sent;
    }
    if (first != count) return -1;
    return bad ? -2 : sent;
}

int rapid_residual(int batch, float *h, const float *comb, const float *post,
                   const float *y) {
    if (batch < 1 || !h || !comb || !post || !y) return -1;
    int invalid = 0;
    #pragma omp parallel for reduction(|:invalid) schedule(static) if(batch >= 8)
    for (int b = 0; b < batch; ++b) {
        invalid |= rapid_asm_residual_row(h + (size_t)b * 20480u,
                                          comb + (size_t)b * 16u,
                                          post + (size_t)b * 4u,
                                          y + (size_t)b * 5120u);
    }
    return invalid ? -2 : 0;
}
