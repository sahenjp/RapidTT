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

typedef struct RapidForm {
    int cards;
    int cores;
    int each;
    int words;
    double reach;
    double scale;
    double limit;
    const int *order;
} RapidForm;

typedef double (*RapidRandomFn)(void);

typedef int (*RapidEngramReadFn)(int fd, const uint64_t *keys,
                                 const int32_t *places, int64_t count,
                                 int64_t limit, uint16_t *out);

extern const int rapid_sample_most;
extern const int rapid_sample_lanes;

// ---- vector.c ----
int rapid_rotate(int rows, float *x, const float *c, const float *s);
int rapid_rotate_batch(int batch, size_t stride, float *x, const float *c,
                       const float *s);
int rapid_combine(int batch, int count, const uint8_t *lengths,
                  const float *src, float *out, uint8_t *wire);
int rapid_residual(int batch, float *h, const float *comb, const float *post,
                   const float *y);

// ---- hyper.c ----
int rapid_top6(int batch, const float *ranked, int64_t *ids);
int rapid_hyper(int batch, const float *h, const float *logits,
                const float *scales, const float *base, float *result);

// ---- drafts.c ----
int rapid_nn_drafts(const float *before, const float *after, int64_t vocab,
                    int rank, const uint32_t *words, const float *logits,
                    int candidates, const uint16_t *gates, int width,
                    const int64_t *first, int blocks, int depth, int64_t *out);

// ---- mail.c ----
int rapid_await(const uint32_t *const *words, int count, uint32_t number,
                double seconds);

// ---- rows.c ----
int rapid_gather(const uint16_t *const *pages, int page_count, int count,
                 const int64_t *ids, int rows, int first, int width,
                 float *out);
int rapid_index(const uint16_t *const *pages, int page_count, int count,
                const float *q, const float *weights, float *output);
int rapid_rows(int kind, const char *input, size_t bytes, int rows, int cols,
               const float *x, int batch, float *out);
int rapid_stream_weights(const char *input, size_t bytes, int n, int k,
                         uint16_t *out, size_t elements,
                         const float *column_scale);
int rapid_bfp_weights(int bits, const uint16_t *src, size_t bytes, uint8_t *out,
                      size_t out_bytes);
int rapid_tile_rows(const float *src, int height, int rows, size_t width,
                    float *out);
int rapid_activation(const float *x, int rows, int groups, int k, int height,
                     uint16_t *out);

// ---- packets.c ----
int rapid_tb1920(const uint8_t *packets, int64_t count, uint8_t *out);

// ---- tiles.c ----
int rapid_nn_pack(const float *x, int64_t down, int64_t across, int64_t row,
                  int64_t column, int bits, uint8_t *out);
int rapid_nn_fit(float *w, const float *more, const float *back,
                 const int64_t *input, int64_t rows, int64_t across, int bits,
                 uint8_t *out, int64_t stride);
int rapid_nn_mxfp4(const uint8_t *codes, const uint8_t *exponents,
                   int64_t outputs, int64_t inputs, uint8_t *out);

// ---- ldlq.c ----
int rapid_ldlq(const float *w, int64_t w_stride, const float *p,
               int64_t p_stride, const float *u, int64_t u_stride,
               const uint8_t *bits, int64_t rows, int cols, float *q,
               int64_t q_stride, float *e, int64_t e_stride);
int rapid_ldlq_up(const float *w, int64_t w_stride, const float *p,
                  int64_t p_stride, const float *u, int64_t u_stride,
                  const uint8_t *bits, int64_t rows, int cols, float *q,
                  int64_t q_stride, float *e, int64_t e_stride);
int rapid_tiles(const float *x, int64_t matrices, int64_t rows, int64_t cols,
                int bf16, void *out);

// ---- patches.c ----
int rapid_patches(const void *pixels, const uint16_t *levels, int64_t columns,
                  int64_t side, const int64_t *row, const int64_t *column,
                  int64_t first, int64_t n, int64_t size, int64_t width,
                  uint16_t *out);
int rapid_places(const uint16_t *down, const uint16_t *across,
                 const int64_t *row, const int64_t *column, int64_t first,
                 int64_t n, int64_t size, int64_t width, uint16_t *out);
int rapid_pixels(const void *pixels, int64_t bytes, int64_t columns,
                 int64_t side, const int64_t *row, const int64_t *column,
                 int64_t first, int64_t n, int64_t size, uint16_t *out);
int rapid_turns(const uint16_t *down, const uint16_t *across,
                const int64_t *row, const int64_t *column, int64_t first,
                int64_t n, int64_t size, int64_t width, uint16_t *out);
int rapid_tokens(const uint16_t *from, int64_t rows, const int64_t *index,
                 int64_t n, int64_t width, uint16_t *out);
int rapid_attention(const int64_t *entries, int64_t count, int64_t first,
                    int64_t last, int64_t heads, int64_t cores, int64_t most,
                    int64_t block, int64_t hidden, int64_t times, int64_t words,
                    uint32_t *out);

// ---- live.c ----
double rapid_nn_order(const uint8_t *down, int64_t inner, int64_t outputs,
                      int64_t groups, uint16_t *slots);
int rapid_nn_units(const uint8_t *up, const uint8_t *down, int64_t width,
                   int64_t inner, int64_t columns, const uint16_t *slots,
                   int64_t units, uint8_t *out, double *changed,
                   uint32_t up_bytes);
int rapid_nn_rows_apart(const uint8_t *in, int64_t width, int64_t units,
                        const uint8_t *first, int64_t kept, uint8_t *out,
                        uint32_t up_bytes);

// ---- ngram.c ----
int rapid_ngram_places(int fd, const uint64_t *keys, const int32_t *places,
                       int64_t count, int64_t limit, uint16_t *out);
int64_t rapid_ngram_table(int fd, const uint64_t *keys, int64_t count,
                          int64_t limit, const int32_t *stop, uint16_t *out);

// ---- ngrams.c ----
int rapid_ngram_keys(const uint64_t *hash, const int64_t *tokens,
                     int64_t stride, int64_t count, uint64_t *keys);
int64_t rapid_ngram_read(int fd, const uint8_t *table, int64_t rows, int width,
                         const uint64_t *keys, int64_t count, uint16_t *out);
int rapid_ngram_load(int fd, void *table, int64_t bytes,
                     const volatile int *stop);
void rapid_ngram_ahead(int fd, int width, const uint64_t *keys, int64_t count);

// ---- engram.c ----
void *rapid_engram_new(const uint64_t *tokens, int64_t count, int64_t pad,
                       const uint64_t *numbers, int32_t on_card,
                       int32_t on_host, uint16_t *table, int64_t limit,
                       RapidEngramReadFn read_fn);
void rapid_engram_delete(void *e);
int rapid_engram_step(void *e, int fd, const int64_t *tokens, int n);
int rapid_engram_commands(void *e, int layer, int begin, int n, uint32_t cache,
                          uint32_t upload, uint32_t *words, int32_t *wanted);
int rapid_engram_rows(void *e, int layer, const int32_t *wanted, int count,
                      uint16_t *out);
int rapid_engram_wait(void *e);
void rapid_engram_counts(void *e, int64_t *out);

// ---- sampler.c ----
int rapid_sample_row(const float *raw, const RapidEdit *edits, int n,
                     const RapidOptions *opts, int draft, int exclude_id,
                     double u_rand, RapidRandomFn next, RapidResult *out);
int rapid_sample_told(const uint32_t *const *told, const RapidForm *form,
                      const RapidOptions *opts, double u);
int rapid_sample_rows(const float *input, int n, const RapidOptions *o,
                      const double *u, int *output);

// ---- places.c ----
// Stores the toggle; returns the number of traces re-placed (always 0 here).
int rapid_kernel_places(int mode);
// Returns modeled stall in ns, or -1 if infeasible. out: two entries per program.
int64_t rapid_kernel_places_try(int count, const int *kernels,
                                const uint32_t *rest, const uint32_t *big,
                                uint32_t ring_size, int64_t *out);

// ---- fabric.c ----
void rapid_prefetch_here(int rank, int count);
int rapid_prefetch_asked(void);
int rapid_pair_context(int r, int in, int out);

#ifdef __cplusplus
}
#endif

#endif // RAPIDTT_C_H
