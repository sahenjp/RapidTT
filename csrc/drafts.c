#include "rapidtt_c.h"
#include "rapidtt_asm.h"

#include <math.h>

int rapid_nn_drafts(const float *before, const float *after, int64_t vocab,
                    int rank, const uint32_t *words, const float *logits,
                    int candidates, const uint16_t *gates, int width,
                    const int64_t *first, int blocks, int depth, int64_t *out) {
    if (!before || !after || !words || !logits || !gates || !first || !out ||
        vocab < 1 || rank < 1 || rank > 1024 || width < rank || candidates < 1 ||
        blocks < 0 || depth < 1) {
        return -1;
    }
    const int64_t stride = (int64_t)depth + 1;
    const int64_t rows = (int64_t)blocks * stride;
    for (int64_t i = 0; i < rows * candidates; ++i) {
        if ((uint64_t)words[i] >= (uint64_t)vocab) return -2;
        __builtin_prefetch(after + (int64_t)words[i] * rank);
    }
    for (int b = 0; b < blocks; ++b) {
        int64_t last = first[b];
        if (last < 0 || last >= vocab) return -2;
        for (int d = 0; d < depth; ++d) {
            const int64_t row = (int64_t)b * stride + 1 + d;
            _Alignas(32) float gate[1024];
            rapid_asm_bf16_mul_f32(gates + row * width, before + last * rank,
                                   gate, rank);
            float most = -INFINITY;
            last = words[row * candidates];
            for (int c = 0; c < candidates; ++c) {
                const uint32_t word = words[row * candidates + c];
                const float *to = after + (int64_t)word * rank;
                const float sum = rapid_asm_draft_dot(gate, to, rank);
                const float all = logits[row * candidates + c] + sum;
                if (all > most) {
                    most = all;
                    last = word;
                }
            }
            out[(int64_t)b * depth + d] = last;
        }
    }
    return 0;
}
