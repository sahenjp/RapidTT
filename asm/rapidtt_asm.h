#ifndef RAPIDTT_ASM_H
#define RAPIDTT_ASM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Rotates the last 32 pairs of each 512-float head without FMA contraction.
int rapid_asm_rotate_heads(int batch, size_t stride, int rows, float *x,
                           const float *c, const float *s);

// Reduces n rows of 5120 floats; packs FP16 to wire when wire != NULL.
// Returns 1 on FP16 overflow/NaN (wire mode), 0 otherwise.
int rapid_asm_combine_row(int n, const float *src, float *out, uint8_t *wire);

// Updates four 5120-float residual streams for one batch element in-place.
// Returns 1 if any output lane is Inf or NaN, 0 otherwise.
int rapid_asm_residual_row(float *x, const float *c, const float *post,
                           const float *y);

// Selects top-6 indices from 384 floats (ties keep smaller ID, NaNs last),
// then writes the 6 winning indices sorted ascending to out_ids.
void rapid_asm_top6_row(const float *row, int64_t *out_ids);

// Computes sum of squares of 20480 floats via single-accumulator AVX2 FMA.
float rapid_asm_sum_sq_20480(const float *x);

// Runs 20-iteration in-register 4x4 Sinkhorn normalization with 1e-6 epsilon.
void rapid_asm_sinkhorn_4x4(float *p);

// Computes float32 dot product over rank elements (AVX2 + scalar tail).
float rapid_asm_draft_dot(const float *gate, const float *to, int rank);

// Widens BF16 gates_row to float32 and multiplies elementwise by before_row.
void rapid_asm_bf16_mul_f32(const uint16_t *gates_row, const float *before_row,
                            float *dst, int rank);

// Converts width IEEE-754 FP16 values to FP32 using F16C.
void rapid_asm_f16_to_f32_row(const uint16_t *src, float *dst, int width);

// Converts count FP32 values to BF16 with round-to-nearest-even (AVX2).
void rapid_asm_f32_to_bf16_rne(const float *src, uint16_t *dst, int count);

// Unpacks and transposes one 1792-byte TB1920 trit packet into 1920 bytes.
// Returns 1 if any of the first 1536 trit bytes is >= 243, 0 otherwise.
int rapid_asm_tb1920_packet(const uint8_t *packet, uint8_t *out);

#ifdef __cplusplus
}
#endif

#endif // RAPIDTT_ASM_H
