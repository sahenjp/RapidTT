#ifndef RAPIDTT_C_H
#define RAPIDTT_C_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Sampler structs & constants (ABI-compatible with native/sampler.cpp) ----

typedef struct RapidEdit {
    int id;
    int count;
    float bias;
} RapidEdit;

typedef struct RapidOptions {
    double temp;
    double top_p;
    double min_p;
    double repetition;
    double presence;
    double frequency;
    int top_k;
    int n_top;
    int vocab;
} RapidOptions;

typedef struct RapidResult {
    double pd;
    double lp;
    double scores[20];
    int ids[20];
} RapidResult;

typedef double (*RapidRandomFn)(void);

extern const int rapid_sample_most;
extern const int rapid_sample_lanes;

// ---- vector.c ----
int rapid_rotate(int rows, float *x, const float *c, const float *s);
int rapid_combine(int batch, int count, const uint8_t *lengths,
                  const float *src, float *out, uint8_t *wire);
int rapid_residual(int batch, float *h, const float *comb, const float *post,
                   const float *y);

// ---- hyper.c ----
int rapid_top6(int batch, const float *ranked, int64_t *ids);
int rapid_hyper(int batch, const float *h, const float *logits,
                const float *scales, const float *base, float *result);

// ---- packets.c ----
int rapid_tb1920(const uint8_t *packets, int64_t count, uint8_t *out);

// ---- sampler.c ----
int rapid_sample_row(const float *raw, const RapidEdit *edits, int n,
                     const RapidOptions *opts, int draft, int exclude_id,
                     double u_rand, RapidRandomFn next, RapidResult *out);
int rapid_sample_rows(const float *input, int n, const RapidOptions *o,
                      const double *u, int *output);

#ifdef __cplusplus
}
#endif

#endif // RAPIDTT_C_H
