// Parity suite: runs identical inputs through two RapidTT libraries (reference librapidtt.so
// and the C/ASM librapidtt_c.so) and compares statuses and outputs.
//
// Usage: rapidtt_parity_test <ref.so> <candidate.so> [--skip-missing] [--ulp N] [--filter text]
#include <dlfcn.h>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "rapidtt/fabric_bridge.hpp"
#include "rapidtt/places_bridge.hpp"
#include "rapidtt_c.h"

namespace {

#define RAPID_API(X)           \
    X(rapid_rotate)            \
    X(rapid_rotate_batch)      \
    X(rapid_combine)           \
    X(rapid_residual)          \
    X(rapid_top6)              \
    X(rapid_hyper)             \
    X(rapid_nn_drafts)         \
    X(rapid_await)             \
    X(rapid_gather)            \
    X(rapid_index)             \
    X(rapid_rows)              \
    X(rapid_stream_weights)    \
    X(rapid_bfp_weights)       \
    X(rapid_tile_rows)         \
    X(rapid_activation)        \
    X(rapid_tb1920)            \
    X(rapid_nn_pack)           \
    X(rapid_nn_fit)            \
    X(rapid_nn_mxfp4)          \
    X(rapid_ldlq)              \
    X(rapid_ldlq_up)           \
    X(rapid_tiles)             \
    X(rapid_patches)           \
    X(rapid_places)            \
    X(rapid_pixels)            \
    X(rapid_turns)             \
    X(rapid_tokens)            \
    X(rapid_attention)         \
    X(rapid_nn_order)          \
    X(rapid_nn_units)          \
    X(rapid_nn_rows_apart)     \
    X(rapid_ngram_places)      \
    X(rapid_ngram_table)       \
    X(rapid_ngram_keys)        \
    X(rapid_ngram_read)        \
    X(rapid_ngram_load)        \
    X(rapid_ngram_ahead)       \
    X(rapid_engram_new)        \
    X(rapid_engram_delete)     \
    X(rapid_engram_step)       \
    X(rapid_engram_commands)   \
    X(rapid_engram_rows)       \
    X(rapid_engram_wait)       \
    X(rapid_engram_counts)     \
    X(rapid_sample_row)        \
    X(rapid_sample_told)       \
    X(rapid_sample_rows)       \
    X(rapid_kernel_places_try)

struct Api {
    void* handle = nullptr;
    std::string path;
#define X(name) decltype(&::name) name = nullptr;
    RAPID_API(X)
#undef X
};

Api load(const char* path) {
    Api api;
    api.path = path;
    api.handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!api.handle) {
        std::fprintf(stderr, "dlopen(%s): %s\n", path, dlerror());
        std::exit(2);
    }
#define X(name) api.name = reinterpret_cast<decltype(api.name)>(dlsym(api.handle, #name));
    RAPID_API(X)
#undef X
    return api;
}

int g_ulp = 0;
bool g_skip_missing = false;

struct Tol {
    int ulp = 0;
    double abs = 0;
};
Tol numeric() { return {g_ulp, 0}; }

struct Checker {
    int checks = 0, failures = 0, skips = 0;
    std::string section;

    void begin(const char* name) {
        section = name;
        section_failures_ = failures;
    }
    void end() {
        std::printf("[%s] %s\n", failures == section_failures_ ? " ok " : "FAIL", section.c_str());
    }
    void expect(bool ok, const std::string& what) {
        ++checks;
        if (!ok) {
            ++failures;
            std::printf("  FAIL %s: %s\n", section.c_str(), what.c_str());
        }
    }

private:
    int section_failures_ = 0;
} T;

std::string num(long long v) { return std::to_string(v); }

bool need(const char* fn, bool a, bool b) {
    if (a && b) return true;
    if (g_skip_missing) {
        ++T.skips;
        std::printf("  skip %s (missing in %s)\n", fn, a ? "candidate" : "reference");
        return false;
    }
    T.expect(false, std::string("missing symbol ") + fn + (a ? " in candidate" : " in reference"));
    return false;
}
#define NEED(fn)                                  \
    if (!need(#fn, A.fn != nullptr, B.fn != nullptr)) \
    return

template <class T_>
struct Result {
    int ret = 0;
    std::vector<T_> data;
};

int64_t ordered(float f) {
    int32_t i;
    std::memcpy(&i, &f, 4);
    return i < 0 ? int64_t(INT32_MIN) - i : i;
}

bool float_ok(float a, float b, Tol tol) {
    if (std::memcmp(&a, &b, 4) == 0) return true;
    if (tol.ulp == 0 && tol.abs == 0) return false;
    if (std::isnan(a) || std::isnan(b)) return false;
    if (tol.abs > 0 && std::fabs(double(a) - double(b)) <= tol.abs) return true;
    return std::llabs(ordered(a) - ordered(b)) <= tol.ulp;
}

void compare(const std::string& name, const Result<float>& a, const Result<float>& b, Tol tol = {},
             std::optional<int> expect = std::nullopt) {
    T.expect(a.ret == b.ret, name + ": status " + num(a.ret) + " vs " + num(b.ret));
    if (expect) T.expect(a.ret == *expect, name + ": reference status " + num(a.ret) + " != " + num(*expect));
    if (a.data.size() != b.data.size()) return T.expect(false, name + ": size mismatch");
    for (size_t i = 0; i < a.data.size(); ++i)
        if (!float_ok(a.data[i], b.data[i], tol)) {
            char buf[160];
            std::snprintf(buf, sizeof buf, "%s: [%zu] %.9g vs %.9g (%lld ulp)", name.c_str(), i,
                          double(a.data[i]), double(b.data[i]),
                          (long long)std::llabs(ordered(a.data[i]) - ordered(b.data[i])));
            return T.expect(false, buf);
        }
    T.expect(true, name);
}

template <class E>
void compare(const std::string& name, const Result<E>& a, const Result<E>& b,
             std::optional<int> expect = std::nullopt) {
    T.expect(a.ret == b.ret, name + ": status " + num(a.ret) + " vs " + num(b.ret));
    if (expect) T.expect(a.ret == *expect, name + ": reference status " + num(a.ret) + " != " + num(*expect));
    if (a.data.size() != b.data.size()) return T.expect(false, name + ": size mismatch");
    if (a.data.empty()) return;
    for (size_t i = 0; i < a.data.size(); ++i)
        if (std::memcmp(&a.data[i], &b.data[i], sizeof(E)) != 0)
            return T.expect(false, name + ": first byte difference at element " + num(i));
    T.expect(true, name);
}

// Compares only the status, for error paths where outputs are unspecified.
void compare_status(const std::string& name, int a, int b, std::optional<int> expect = std::nullopt) {
    T.expect(a == b, name + ": status " + num(a) + " vs " + num(b));
    if (expect) T.expect(a == *expect, name + ": reference status " + num(a) + " != " + num(*expect));
}

struct Rng {
    std::mt19937_64 g;
    explicit Rng(uint64_t seed) : g(seed) {}
    uint32_t below(uint32_t n) { return uint32_t(g() % n); }
    int range(int lo, int hi) { return lo + int(below(uint32_t(hi - lo + 1))); }
    float normal(float scale = 1.f) {
        return std::normal_distribution<float>(0.f, scale)(g);
    }
    float uniform(float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(g); }
    std::vector<float> floats(size_t n, float scale = 1.f) {
        std::vector<float> v(n);
        for (auto& x : v) x = normal(scale);
        return v;
    }
    std::vector<uint8_t> bytes(size_t n) {
        std::vector<uint8_t> v(n);
        for (auto& x : v) x = uint8_t(g());
        return v;
    }
    uint16_t bf16() {
        const float f = normal(2.f);
        uint32_t u;
        std::memcpy(&u, &f, 4);
        return uint16_t(u >> 16);
    }
    uint16_t half() {
        const uint32_t sign = below(2), exp = below(31), mant = below(1024);
        return uint16_t(sign << 15 | exp << 10 | mant);
    }
    std::vector<uint16_t> bf16s(size_t n) {
        std::vector<uint16_t> v(n);
        for (auto& x : v) x = bf16();
        return v;
    }
    std::vector<uint16_t> halves(size_t n) {
        std::vector<uint16_t> v(n);
        for (auto& x : v) x = half();
        return v;
    }
    std::vector<int64_t> ids(size_t n, int64_t bound) {
        std::vector<int64_t> v(n);
        for (auto& x : v) x = int64_t(g() % uint64_t(bound));
        return v;
    }
};

void t_rotate(const Api& A, const Api& B) {
    NEED(rapid_rotate);
    NEED(rapid_rotate_batch);
    Rng r(1);
    for (int rows : {1, 3, 64}) {
        const auto x0 = r.floats(size_t(rows) * 512), c = r.floats(32), s = r.floats(32);
        auto run = [&](const Api& L) {
            Result<float> o{0, x0};
            o.ret = L.rapid_rotate(rows, o.data.data(), c.data(), s.data());
            return o;
        };
        compare("rotate rows=" + num(rows), run(A), run(B), {}, 0);
    }
    {
        const auto x0 = r.floats(512), c = r.floats(32), s = r.floats(32);
        auto run = [&](const Api& L) {
            Result<float> o{0, x0};
            o.ret = L.rapid_rotate(0, o.data.data(), c.data(), s.data());
            return o;
        };
        compare("rotate rows=0", run(A), run(B), {}, -1);
    }
    for (int batch : {1, 3, 5}) {
        const size_t stride = 64 * 512 + 192;
        const auto x0 = r.floats(size_t(batch - 1) * stride + 64 * 512), c = r.floats(32), s = r.floats(32);
        auto run = [&](const Api& L, size_t st) {
            Result<float> o{0, x0};
            o.ret = L.rapid_rotate_batch(batch, st, o.data.data(), c.data(), s.data());
            return o;
        };
        compare("rotate_batch batch=" + num(batch), run(A, stride), run(B, stride), {}, 0);
        compare("rotate_batch short stride", run(A, 100), run(B, 100), {}, -1);
    }
}

void t_combine(const Api& A, const Api& B) {
    NEED(rapid_combine);
    Rng r(2);
    const std::vector<uint8_t> lengths = {2, 0, 6, 1, 3, 0};
    const int batch = int(lengths.size()), count = 12, sent = 4;
    const auto src0 = r.floats(size_t(count) * 5120, 4.f);
    auto out_mode = [&](const Api& L, const std::vector<uint8_t>& len, const std::vector<float>& src) {
        Result<float> o{0, std::vector<float>(size_t(batch) * 5120, -1.f)};
        o.ret = L.rapid_combine(batch, count, len.data(), src.data(), o.data.data(), nullptr);
        return o;
    };
    auto wire_mode = [&](const Api& L, const std::vector<uint8_t>& len, const std::vector<float>& src) {
        Result<uint8_t> o{0, std::vector<uint8_t>(size_t(sent) * 10240 + 64, 0xcd)};
        o.ret = L.rapid_combine(batch, count, len.data(), src.data(), nullptr, o.data.data());
        return o;
    };
    compare("combine out", out_mode(A, lengths, src0), out_mode(B, lengths, src0), numeric(), batch);
    compare("combine wire", wire_mode(A, lengths, src0), wire_mode(B, lengths, src0), sent);

    auto big = src0;
    big[0] = 70000.f;  // Row 0 of the peer path sums above the FP16 maximum.
    {
        const auto a = wire_mode(A, lengths, big), b = wire_mode(B, lengths, big);
        compare_status("combine wire overflow", a.ret, b.ret, -2);
    }
    auto nan = src0;
    nan[size_t(2) * 5120 + 17] = std::numeric_limits<float>::quiet_NaN();  // Row 2 sums to NaN.
    compare_status("combine wire NaN", wire_mode(A, lengths, nan).ret, wire_mode(B, lengths, nan).ret, -2);
    compare("combine out NaN passes through", out_mode(A, lengths, nan), out_mode(B, lengths, nan), numeric());

    const std::vector<uint8_t> too_long = {7, 0, 0, 0, 0, 0};
    compare_status("combine length > 6", out_mode(A, too_long, src0).ret, out_mode(B, too_long, src0).ret, -1);
    const std::vector<uint8_t> mismatch = {1, 1, 1, 1, 1, 1};
    compare_status("combine count mismatch", wire_mode(A, mismatch, src0).ret, wire_mode(B, mismatch, src0).ret, -1);
    std::vector<float> o1(5120);
    std::vector<uint8_t> w1(10240);
    compare_status("combine both outputs",
                   A.rapid_combine(1, 1, lengths.data(), src0.data(), o1.data(), w1.data()),
                   B.rapid_combine(1, 1, lengths.data(), src0.data(), o1.data(), w1.data()), -1);
    compare_status("combine no outputs",
                   A.rapid_combine(1, 1, lengths.data(), src0.data(), nullptr, nullptr),
                   B.rapid_combine(1, 1, lengths.data(), src0.data(), nullptr, nullptr), -1);
}

void t_residual(const Api& A, const Api& B) {
    NEED(rapid_residual);
    Rng r(3);
    for (int batch : {1, 3, 10}) {
        const auto h0 = r.floats(size_t(batch) * 20480), comb = r.floats(size_t(batch) * 16, .5f),
                   post = r.floats(size_t(batch) * 4), y = r.floats(size_t(batch) * 5120);
        auto run = [&](const Api& L, std::vector<float> h) {
            Result<float> o{0, std::move(h)};
            o.ret = L.rapid_residual(batch, o.data.data(), comb.data(), post.data(), y.data());
            return o;
        };
        compare("residual batch=" + num(batch), run(A, h0), run(B, h0), numeric(), 0);
        for (float bad : {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
            auto h = h0;
            h[size_t(batch - 1) * 20480 + 7000] = bad;
            compare_status(std::string("residual ") + (std::isnan(bad) ? "NaN" : "Inf") + " batch=" + num(batch),
                           run(A, h).ret, run(B, h).ret, -2);
        }
    }
    std::vector<float> h(20480), comb(16), post(4), y(5120);
    compare_status("residual batch=0", A.rapid_residual(0, h.data(), comb.data(), post.data(), y.data()),
                   B.rapid_residual(0, h.data(), comb.data(), post.data(), y.data()), -1);
}

void t_top6(const Api& A, const Api& B) {
    NEED(rapid_top6);
    Rng r(4);
    const int batch = 9;
    std::vector<float> ranked(size_t(batch) * 384);
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    for (int row = 0; row < batch; ++row) {
        float* v = &ranked[size_t(row) * 384];
        for (int i = 0; i < 384; ++i) v[i] = r.normal();
        switch (row) {
        case 1: std::fill(v, v + 384, 2.f); break;              // All ties: ids 0..5.
        case 2: std::fill(v, v + 384, nan); break;              // All NaN.
        case 3: for (int i = 0; i < 384; ++i) v[i] = -float(i % 17) - 1.f; break;
        case 4: for (int i = 0; i < 384; i += 3) v[i] = nan; break;
        case 5: for (int i : {10, 200, 201, 383, 5, 100, 7, 8}) v[i] = 9.f; break;  // Tie across the cutoff.
        case 6: for (int i = 0; i < 384; ++i) v[i] = float(383 - i); break;
        case 7: v[3] = inf; v[9] = -inf; v[300] = inf; v[301] = inf; break;
        case 8: for (int i = 0; i < 384; ++i) v[i] = (i < 6) ? nan : float(i % 4); break;
        default: break;
        }
    }
    auto run = [&](const Api& L) {
        Result<int64_t> o{0, std::vector<int64_t>(size_t(batch) * 6, -7)};
        o.ret = L.rapid_top6(batch, ranked.data(), o.data.data());
        return o;
    };
    const auto a = run(A), b = run(B);
    compare("top6", a, b, 0);
    for (int row = 0; row < batch; ++row)
        T.expect(std::is_sorted(a.data.begin() + row * 6, a.data.begin() + row * 6 + 6), "top6 ids ascending");
    std::vector<int64_t> ids(6);
    compare_status("top6 batch=-1", A.rapid_top6(-1, ranked.data(), ids.data()),
                   B.rapid_top6(-1, ranked.data(), ids.data()), -1);
    compare_status("top6 batch=0", A.rapid_top6(0, ranked.data(), ids.data()),
                   B.rapid_top6(0, ranked.data(), ids.data()), 0);
}

void t_hyper(const Api& A, const Api& B) {
    NEED(rapid_hyper);
    Rng r(5);
    for (int batch : {1, 3, 9}) {
        const auto h = r.floats(size_t(batch) * 20480), logits = r.floats(size_t(batch) * 24, 2.f),
                   base = r.floats(24, .3f);
        const std::vector<float> scales = {.5f, .7f, .9f};
        auto run = [&](const Api& L) {
            Result<float> o{0, std::vector<float>(size_t(batch) * 24, 0.f)};
            o.ret = L.rapid_hyper(batch, h.data(), logits.data(), scales.data(), base.data(), o.data.data());
            return o;
        };
        const auto a = run(A), b = run(B);
        compare("hyper batch=" + num(batch), a, b, {8, 1e-6}, 0);
        // Rows of the Sinkhorn matrix sum to ~1 after the last pass.
        for (int row = 0; row < batch; ++row)
            for (int k = 0; k < 4; ++k) {
                float s = 0;
                for (int j = 0; j < 4; ++j) s += b.data[size_t(row) * 24 + 8 + k * 4 + j];
                T.expect(std::fabs(s - 1.f) < 1e-3f, "hyper candidate Sinkhorn row sums to 1");
            }
    }
    std::vector<float> d(24);
    compare_status("hyper batch=0", A.rapid_hyper(0, d.data(), d.data(), d.data(), d.data(), d.data()),
                   B.rapid_hyper(0, d.data(), d.data(), d.data(), d.data(), d.data()), -1);
}

uint16_t bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return uint16_t(u >> 16);
}

void t_drafts(const Api& A, const Api& B) {
    NEED(rapid_nn_drafts);
    Rng r(6);
    struct Shape { int64_t vocab; int rank, candidates, width, blocks, depth; };
    for (const Shape& s : {Shape{1000, 16, 5, 24, 3, 4}, Shape{257, 64, 1, 64, 1, 1}, Shape{4096, 33, 8, 40, 5, 7}}) {
        const int rows = s.blocks * (s.depth + 1);
        const auto before = r.floats(size_t(s.vocab) * s.rank, .3f), after = r.floats(size_t(s.vocab) * s.rank, .3f),
                   logits = r.floats(size_t(rows) * s.candidates, 2.f);
        std::vector<uint32_t> words(size_t(rows) * s.candidates);
        for (auto& w : words) w = r.below(uint32_t(s.vocab));
        std::vector<uint16_t> gates(size_t(rows) * s.width);
        for (auto& g : gates) g = bf16_bits(r.normal());
        const auto first = r.ids(size_t(s.blocks), s.vocab);
        auto run = [&](const Api& L, const std::vector<uint32_t>& w, const std::vector<int64_t>& f) {
            Result<int64_t> o{0, std::vector<int64_t>(size_t(s.blocks) * s.depth, -9)};
            o.ret = L.rapid_nn_drafts(before.data(), after.data(), s.vocab, s.rank, w.data(), logits.data(),
                                      s.candidates, gates.data(), s.width, f.data(), s.blocks, s.depth,
                                      o.data.data());
            return o;
        };
        const std::string tag = " vocab=" + num(s.vocab) + " rank=" + num(s.rank);
        compare("nn_drafts" + tag, run(A, words, first), run(B, words, first), 0);
        auto bad = words;
        bad[bad.size() / 2] = uint32_t(s.vocab);
        compare_status("nn_drafts word out of range" + tag, run(A, bad, first).ret, run(B, bad, first).ret, -2);
        auto bad_first = first;
        bad_first[0] = s.vocab;
        compare_status("nn_drafts first out of range" + tag, run(A, words, bad_first).ret,
                       run(B, words, bad_first).ret, -2);
    }
    std::vector<float> f(64);
    std::vector<uint32_t> w(8);
    std::vector<uint16_t> g(64);
    std::vector<int64_t> first(1), out(4);
    compare_status("nn_drafts rank=0",
                   A.rapid_nn_drafts(f.data(), f.data(), 8, 0, w.data(), f.data(), 1, g.data(), 4, first.data(), 1, 1, out.data()),
                   B.rapid_nn_drafts(f.data(), f.data(), 8, 0, w.data(), f.data(), 1, g.data(), 4, first.data(), 1, 1, out.data()), -1);
}

void t_tb1920(const Api& A, const Api& B) {
    NEED(rapid_tb1920);
    Rng r(7);
    const int count = 5;
    std::vector<uint8_t> packets(size_t(count) * 1792);
    for (auto& b : packets) b = uint8_t(r.below(243));
    auto run = [&](const Api& L, const std::vector<uint8_t>& in, int64_t n) {
        Result<uint8_t> o{0, std::vector<uint8_t>(size_t(count) * 1920 + 16, 0xee)};
        o.ret = L.rapid_tb1920(in.data(), n, o.data.data());
        return o;
    };
    compare("tb1920 valid", run(A, packets, count), run(B, packets, count), 0);
    auto bad = packets;
    bad[2 * 1792 + 100] = 250;
    compare_status("tb1920 byte >= 243", run(A, bad, count).ret, run(B, bad, count).ret, -2);
    compare("tb1920 count=0", run(A, packets, 0), run(B, packets, 0), 0);
    compare_status("tb1920 count<0", run(A, packets, -1).ret, run(B, packets, -1).ret, -1);
}

void t_gather_index(const Api& A, const Api& B) {
    NEED(rapid_gather);
    NEED(rapid_index);
    Rng r(8);
    const int count = 700, page_count = (count + 255) / 256;
    std::vector<std::vector<uint16_t>> storage;
    std::vector<const uint16_t*> pages;
    for (int p = 0; p < page_count; ++p) {
        storage.push_back(r.halves(256 * 640));
        pages.push_back(storage.back().data());
    }
    const int rows = 50, first = 64, width = 128;
    auto ids = r.ids(rows, count);
    auto run = [&](const Api& L, const std::vector<int64_t>& id, int pc, int w) {
        Result<float> o{0, std::vector<float>(size_t(rows) * 128, -1.f)};
        o.ret = L.rapid_gather(pages.data(), pc, count, id.data(), rows, first, w, o.data.data());
        return o;
    };
    compare("gather", run(A, ids, page_count, width), run(B, ids, page_count, width), {}, 0);
    auto bad = ids;
    bad[3] = count;
    compare_status("gather id out of range", run(A, bad, page_count, width).ret, run(B, bad, page_count, width).ret, -2);
    compare_status("gather bad width", run(A, ids, page_count, 12).ret, run(B, ids, page_count, 12).ret, -1);
    compare_status("gather bad page count", run(A, ids, page_count + 1, width).ret,
                   run(B, ids, page_count + 1, width).ret, -1);

    const auto q = r.floats(128 * 32, .2f), weights = r.floats(32, 1.f);
    auto index = [&](const Api& L) {
        Result<float> o{0, std::vector<float>(size_t(page_count) * 256, 0.f)};
        o.ret = L.rapid_index(pages.data(), page_count, count, q.data(), weights.data(), o.data.data());
        return o;
    };
    compare("index", index(A), index(B), numeric(), 0);
}

void t_rows(const Api& A, const Api& B) {
    NEED(rapid_rows);
    Rng r(9);
    const int rows = 40, cols = 64;
    const auto bf = r.bf16s(size_t(rows) * cols);
    const auto fp = r.floats(size_t(rows) * cols);
    const auto x = r.floats(size_t(5) * cols);
    for (int kind : {30, 0}) {
        const char* data = kind == 30 ? reinterpret_cast<const char*>(bf.data()) : reinterpret_cast<const char*>(fp.data());
        const size_t bytes = size_t(rows) * cols * (kind == 30 ? 2 : 4);
        auto widen = [&](const Api& L) {
            Result<float> o{0, std::vector<float>(size_t(rows) * cols, 0.f)};
            o.ret = L.rapid_rows(kind, data, bytes, rows, cols, nullptr, 1, o.data.data());
            return o;
        };
        compare("rows widen kind=" + num(kind), widen(A), widen(B), {}, 0);
        for (int batch : {1, 3, 5}) {
            auto mul = [&](const Api& L) {
                Result<float> o{0, std::vector<float>(size_t(rows) * batch, 0.f)};
                o.ret = L.rapid_rows(kind, data, bytes, rows, cols, x.data(), batch, o.data.data());
                return o;
            };
            compare("rows multiply kind=" + num(kind) + " batch=" + num(batch), mul(A), mul(B), numeric(), 0);
        }
    }
    std::vector<float> out(size_t(rows) * cols);
    compare_status("rows bad kind", A.rapid_rows(7, reinterpret_cast<const char*>(fp.data()), fp.size() * 4, rows, cols, nullptr, 1, out.data()),
                   B.rapid_rows(7, reinterpret_cast<const char*>(fp.data()), fp.size() * 4, rows, cols, nullptr, 1, out.data()), -2);
    compare_status("rows bad bytes", A.rapid_rows(0, reinterpret_cast<const char*>(fp.data()), 12, rows, cols, nullptr, 1, out.data()),
                   B.rapid_rows(0, reinterpret_cast<const char*>(fp.data()), 12, rows, cols, nullptr, 1, out.data()), -3);
    compare_status("rows batch>1 without x", A.rapid_rows(0, reinterpret_cast<const char*>(fp.data()), fp.size() * 4, rows, cols, nullptr, 2, out.data()),
                   B.rapid_rows(0, reinterpret_cast<const char*>(fp.data()), fp.size() * 4, rows, cols, nullptr, 2, out.data()), -1);
}

void t_stream_bfp_tiles(const Api& A, const Api& B) {
    NEED(rapid_stream_weights);
    NEED(rapid_bfp_weights);
    NEED(rapid_tile_rows);
    NEED(rapid_activation);
    Rng r(10);
    {
        const int n = 64, k = 512;
        const auto w = r.bf16s(size_t(n) * k);
        const auto scale = r.floats(k, .5f);
        const size_t pitch = size_t(k / 256 | 1) * 8192, elements = size_t(n / 32) * pitch;
        auto run = [&](const Api& L, const float* cs, int nn) {
            Result<uint16_t> o{0, std::vector<uint16_t>(elements, 0xbeef)};
            o.ret = L.rapid_stream_weights(reinterpret_cast<const char*>(w.data()), w.size() * 2, nn, k,
                                           o.data.data(), elements, cs);
            return o;
        };
        compare("stream_weights", run(A, nullptr, n), run(B, nullptr, n), 0);
        compare("stream_weights column_scale", run(A, scale.data(), n), run(B, scale.data(), n), 0);
        compare_status("stream_weights n%32", run(A, nullptr, 40).ret, run(B, nullptr, 40).ret, -1);
    }
    for (int bits : {8, 4}) {
        const size_t bytes = 32768, tiles = bytes / 2048, pitch = 64 + 128 * size_t(bits);
        auto src = r.bf16s(bytes / 2);
        for (size_t i = 0; i < 40; ++i) src[i * 97 % src.size()] = 0;  // Zero exponents exercise the shared maximum.
        auto run = [&](const Api& L, size_t out_bytes, size_t in_bytes) {
            Result<uint8_t> o{0, std::vector<uint8_t>(tiles * pitch + 32, 0x77)};
            o.ret = L.rapid_bfp_weights(bits, src.data(), in_bytes, o.data.data(), out_bytes);
            return o;
        };
        compare("bfp_weights bits=" + num(bits), run(A, tiles * pitch, bytes), run(B, tiles * pitch, bytes), 0);
        compare_status("bfp_weights bad out_bytes", run(A, 100, bytes).ret, run(B, 100, bytes).ret, -2);
        compare_status("bfp_weights bad bytes", run(A, tiles * pitch, 1000).ret, run(B, tiles * pitch, 1000).ret, -1);
    }
    for (auto [height, rows] : {std::pair{32, 32}, std::pair{32, 20}, std::pair{20, 13}}) {
        const size_t width = 96;
        const auto src = r.floats(width * height + 2048);
        auto run = [&](const Api& L) {
            Result<float> o{0, std::vector<float>(size_t(rows) * width, 0.f)};
            o.ret = L.rapid_tile_rows(src.data(), height, rows, width, o.data.data());
            return o;
        };
        compare("tile_rows h=" + num(height) + " rows=" + num(rows), run(A), run(B), {}, 0);
    }
    struct Act { int rows, groups, k, height; };
    for (const Act& a : {Act{7, 8, 512, 16}, Act{7, 1, 256, 7}, Act{32, 8, 256, 32}, Act{20, 1, 512, 32}}) {
        const auto x = r.floats(size_t(a.rows) * a.groups * a.k, 3.f);
        auto run = [&](const Api& L, int rows) {
            Result<uint16_t> o{0, std::vector<uint16_t>(size_t(a.groups) * a.k * a.height + 64, 0x5a5a)};
            o.ret = L.rapid_activation(x.data(), rows, a.groups, a.k, a.height, o.data.data());
            return o;
        };
        compare("activation rows=" + num(a.rows) + " groups=" + num(a.groups) + " height=" + num(a.height),
                run(A, a.rows), run(B, a.rows), 0);
        compare_status("activation rows>height", run(A, a.height + 1).ret, run(B, a.height + 1).ret, -1);
    }
}

std::vector<float> weights_like(Rng& r, size_t n) {
    auto v = r.floats(n, .05f);
    for (size_t i = 0; i < n; i += 37) v[i] *= 20.f;
    for (size_t i = 5; i < n; i += 211) v[i] = 0.f;
    return v;
}

void t_nn_pack_fit(const Api& A, const Api& B) {
    NEED(rapid_nn_pack);
    NEED(rapid_nn_fit);
    NEED(rapid_nn_mxfp4);
    Rng r(11);
    const int64_t down = 2, across = 3;
    const auto x = weights_like(r, size_t(down * 32 * across * 32));
    for (int bits : {2, 4, 8}) {
        const size_t bytes = size_t(64 + 128 * bits);
        auto run = [&](const Api& L, int64_t row, int64_t column) {
            Result<uint8_t> o{0, std::vector<uint8_t>(size_t(down * across) * bytes, 0x33)};
            o.ret = L.rapid_nn_pack(x.data(), down, across, row, column, bits, o.data.data());
            return o;
        };
        compare("nn_pack row-major bits=" + num(bits), run(A, across * 32, 1), run(B, across * 32, 1), 0);
        compare("nn_pack column-major bits=" + num(bits), run(A, 1, down * 32), run(B, 1, down * 32), 0);
    }
    {
        std::vector<uint8_t> out(1000);
        compare_status("nn_pack bad bits", A.rapid_nn_pack(x.data(), 1, 1, 32, 1, 3, out.data()),
                       B.rapid_nn_pack(x.data(), 1, 1, 32, 1, 3, out.data()), -1);
    }

    const int64_t rows = 64, fit_across = 2, stride = 3;
    const auto w0 = weights_like(r, size_t(rows * fit_across * 32)), more = r.floats(size_t(rows * fit_across * 32), .01f),
               back = r.floats(size_t(rows * rows), .02f);
    std::vector<int64_t> input(rows);
    std::iota(input.begin(), input.end(), 0);
    std::shuffle(input.begin(), input.end(), r.g);
    for (int bits : {2, 4, 5, 8}) {
        const size_t tile_bytes = size_t(64 + 128 * (bits == 5 ? 8 : bits));
        const size_t tiles = size_t(rows / 32) * stride;
        auto run = [&](const Api& L) {
            Result<float> w_res{0, w0};
            Result<uint8_t> out_res{0, std::vector<uint8_t>(tiles * tile_bytes, 0x11)};
            const int ret = L.rapid_nn_fit(w_res.data.data(), more.data(), back.data(), input.data(), rows, fit_across,
                                           bits, out_res.data.data(), stride);
            w_res.ret = ret;
            out_res.ret = ret;
            return std::pair{std::move(w_res), std::move(out_res)};
        };
        const auto [wa, oa] = run(A);
        const auto [wb, ob] = run(B);
        compare("nn_fit weights bits=" + num(bits), wa, wb, numeric(), 0);
        compare("nn_fit tiles bits=" + num(bits), oa, ob, 0);
    }

    const int64_t outputs = 64, inputs = 96;
    const auto codes = r.bytes(size_t(outputs * inputs / 2));
    auto exps = r.bytes(size_t(outputs * inputs / 32));
    for (auto& e : exps) e = uint8_t(110 + e % 20);
    const size_t tiles = size_t(inputs / 32 * (outputs / 32));
    auto run = [&](const Api& L, const std::vector<uint8_t>& e) {
        Result<uint8_t> o{0, std::vector<uint8_t>(tiles * 576, 0x44)};
        o.ret = L.rapid_nn_mxfp4(codes.data(), e.data(), outputs, inputs, o.data.data());
        return o;
    };
    compare("nn_mxfp4", run(A, exps), run(B, exps), 0);
    auto hot = exps;
    hot[0] = 253;
    std::vector<uint8_t> all_codes(codes.size(), 0x11);
    {
        std::vector<uint8_t> out(tiles * 576);
        compare_status("nn_mxfp4 exponent overflow",
                       A.rapid_nn_mxfp4(all_codes.data(), hot.data(), outputs, inputs, out.data()),
                       B.rapid_nn_mxfp4(all_codes.data(), hot.data(), outputs, inputs, out.data()), -2);
    }
}

void t_ldlq(const Api& A, const Api& B) {
    NEED(rapid_ldlq);
    NEED(rapid_ldlq_up);
    NEED(rapid_tiles);
    Rng r(12);
    for (int cols : {16, 32, 48}) {
        const int64_t rows = 19, ws = cols + 8, us = cols + 4;
        const auto w = r.floats(size_t(rows * ws), .1f), p = r.floats(size_t(rows * ws), .02f);
        auto u = r.floats(size_t(cols * us), .05f);
        for (int j = 0; j < cols; ++j) u[size_t(j) * us + j] = r.uniform(.8f, 1.5f);
        std::vector<uint8_t> bits(rows);
        for (auto& b : bits) b = r.below(2) ? 2 : 4;
        for (bool use_p : {false, true}) {
            for (bool up : {false, true}) {
                auto run = [&](const Api& L) {
                    Result<float> o{0, std::vector<float>(size_t(2 * rows * cols), 0.f)};
                    float* q = o.data.data();
                    float* e = q + rows * cols;
                    auto fn = up ? L.rapid_ldlq_up : L.rapid_ldlq;
                    o.ret = fn(w.data(), ws, use_p ? p.data() : nullptr, ws, u.data(), us, bits.data(), rows, cols, q,
                               cols, e, cols);
                    return o;
                };
                compare(std::string(up ? "ldlq_up" : "ldlq") + " cols=" + num(cols) + (use_p ? " p" : ""), run(A), run(B),
                        numeric(), 0);
            }
        }
        auto bad_bits = bits;
        bad_bits[2] = 8;
        std::vector<float> q(size_t(rows * cols)), e(size_t(rows * cols));
        compare_status("ldlq bad bits",
                       A.rapid_ldlq(w.data(), ws, nullptr, 0, u.data(), us, bad_bits.data(), rows, cols, q.data(), cols, e.data(), cols),
                       B.rapid_ldlq(w.data(), ws, nullptr, 0, u.data(), us, bad_bits.data(), rows, cols, q.data(), cols, e.data(), cols), -2);
    }
    const int64_t matrices = 2, rows = 64, cols = 96;
    const auto x = r.floats(size_t(matrices * rows * cols));
    for (int bf16 : {0, 1}) {
        auto run = [&](const Api& L, int64_t nrows) {
            Result<uint8_t> o{0, std::vector<uint8_t>(size_t(matrices * rows * cols) * (bf16 ? 2 : 4), 0x66)};
            o.ret = L.rapid_tiles(x.data(), matrices, nrows, cols, bf16, o.data.data());
            return o;
        };
        compare("tiles bf16=" + num(bf16), run(A, rows), run(B, rows), 0);
        compare_status("tiles rows%32", run(A, 33).ret, run(B, 33).ret, -1);
    }
}

void t_patches(const Api& A, const Api& B) {
    NEED(rapid_patches);
    NEED(rapid_places);
    NEED(rapid_pixels);
    NEED(rapid_turns);
    NEED(rapid_tokens);
    Rng r(13);
    {
        const int64_t columns = 3, side = 4, grid_rows = 2, n = 5, first = 2, size = 10, width = 64;
        const int64_t height = grid_rows * side, line = 3 * side * columns;
        const auto levels = r.bf16s(256);
        const auto bytes8 = r.bytes(size_t(height * line) + 64);
        const auto pix16 = r.bf16s(size_t(height * line) + 64);
        std::vector<int64_t> row(n), col(n);
        for (int i = 0; i < n; ++i) row[i] = r.below(grid_rows), col[i] = r.below(columns);
        auto run = [&](const Api& L, bool u8) {
            Result<uint16_t> o{0, std::vector<uint16_t>(size_t(size * width), 0xaaaa)};
            o.ret = L.rapid_patches(u8 ? static_cast<const void*>(bytes8.data()) : pix16.data(), u8 ? levels.data() : nullptr,
                                    columns, side, row.data(), col.data(), first, n, size, width, o.data.data());
            return o;
        };
        compare("patches uint8+levels", run(A, true), run(B, true), 0);
        compare("patches bf16", run(A, false), run(B, false), 0);
        std::vector<uint16_t> out(size_t(size * 10));
        compare_status("patches narrow width",
                       A.rapid_patches(pix16.data(), nullptr, columns, side, row.data(), col.data(), first, n, size, 10, out.data()),
                       B.rapid_patches(pix16.data(), nullptr, columns, side, row.data(), col.data(), first, n, size, 10, out.data()), -1);
    }
    {
        const int64_t width = 32, n = 6, first = 1, size = 9, drows = 4, dcols = 5;
        const auto down = r.bf16s(size_t(drows * width)), across = r.bf16s(size_t(dcols * width));
        std::vector<int64_t> row(n), col(n);
        for (int i = 0; i < n; ++i) row[i] = r.below(drows), col[i] = r.below(dcols);
        auto run = [&](const Api& L) {
            Result<uint16_t> o{0, std::vector<uint16_t>(size_t(size * width), 0x1234)};
            o.ret = L.rapid_places(down.data(), across.data(), row.data(), col.data(), first, n, size, width, o.data.data());
            return o;
        };
        compare("places", run(A), run(B), 0);
    }
    for (int64_t side : {4, 8}) {
        const int64_t columns = 3, grid_rows = 2, n = 5, first = 3, size = 64;
        const int64_t numbers = 3 * side, line = numbers * columns;
        const int64_t across = (numbers + 15) / 16, pieces = side * across;
        const auto bytes8 = r.bytes(size_t(grid_rows * side * line) + 64);
        const auto pix16 = r.bf16s(size_t(grid_rows * side * line) + 64);
        std::vector<int64_t> row(n), col(n);
        for (int i = 0; i < n; ++i) row[i] = r.below(grid_rows), col[i] = r.below(columns);
        for (int bytes : {1, 2}) {
            auto run = [&](const Api& L) {
                Result<uint16_t> o{0, std::vector<uint16_t>(size_t(size * pieces * 16), 0x9999)};
                o.ret = L.rapid_pixels(bytes == 1 ? static_cast<const void*>(bytes8.data()) : pix16.data(), bytes, columns,
                                       side, row.data(), col.data(), first, n, size, o.data.data());
                return o;
            };
            compare("pixels side=" + num(side) + " bytes=" + num(bytes), run(A), run(B), 0);
        }
    }
    {
        const int64_t width = 64, n = 5, first = 4, size = 64, drows = 4, dcols = 5;
        const auto down = r.bf16s(size_t(drows * width)), across = r.bf16s(size_t(dcols * width));
        std::vector<int64_t> row(n), col(n);
        for (int i = 0; i < n; ++i) row[i] = r.below(drows), col[i] = r.below(dcols);
        auto run = [&](const Api& L, int64_t w) {
            Result<uint16_t> o{0, std::vector<uint16_t>(size_t(size * width), 0x4321)};
            o.ret = L.rapid_turns(down.data(), across.data(), row.data(), col.data(), first, n, size, w, o.data.data());
            return o;
        };
        compare("turns", run(A, width), run(B, width), 0);
        compare_status("turns width%32", run(A, 40).ret, run(B, 40).ret, -1);
    }
    {
        const int64_t rows = 20, width = 48, n = 7;
        const auto from = r.bf16s(size_t(rows * width));
        auto index = r.ids(n, rows);
        auto run = [&](const Api& L, const std::vector<int64_t>& idx) {
            Result<uint16_t> o{0, std::vector<uint16_t>(size_t(n * width), 0)};
            o.ret = L.rapid_tokens(from.data(), rows, idx.data(), n, width, o.data.data());
            return o;
        };
        compare("tokens", run(A, index), run(B, index), 0);
        index[2] = rows;
        compare_status("tokens index out of range", run(A, index).ret, run(B, index).ret, -1);
    }
}

void t_attention(const Api& A, const Api& B) {
    NEED(rapid_attention);
    const std::vector<int64_t> entries = {16, 0, 16, 0, 32, 0, 16, 0, 32, 16, 48, 1, 64, 0, 64, 2};
    struct Cfg { int64_t first, last, heads, cores, most, block, hidden, times, words; };
    for (const Cfg& c : {Cfg{0, 64, 4, 8, 4, 8, 0, 1, 4096}, Cfg{8, 60, 2, 5, 3, 16, 2, 3, 4096},
                         Cfg{0, 64, 4, 8, 4, 8, 0, 1, 4}}) {
        auto run = [&](const Api& L) {
            Result<uint32_t> o{0, std::vector<uint32_t>(size_t(c.cores * c.words), 0xdeadbeef)};
            o.ret = L.rapid_attention(entries.data(), 4, c.first, c.last, c.heads, c.cores, c.most, c.block, c.hidden,
                                      c.times, c.words, o.data.data());
            return o;
        };
        compare("attention heads=" + num(c.heads) + " words=" + num(c.words), run(A), run(B));
    }
    std::vector<uint32_t> out(64);
    const std::vector<int64_t> bad = {16, 4, 4, 0};
    compare_status("attention empty range",
                   A.rapid_attention(bad.data(), 1, 0, 16, 1, 1, 1, 8, 0, 1, 16, out.data()),
                   B.rapid_attention(bad.data(), 1, 0, 16, 1, 1, 1, 8, 0, 1, 16, out.data()), -1);
}

void t_experts(const Api& A, const Api& B) {
    NEED(rapid_nn_mxfp4);
    NEED(rapid_nn_order);
    NEED(rapid_nn_units);
    NEED(rapid_nn_rows_apart);
    Rng r(14);
    const int64_t width = 8, inner = 384, outputs = width * 32, columns = 12, units = 2;
    auto codes = r.bytes(size_t(outputs * inner / 2));
    for (int64_t o = 0; o < outputs; ++o)
        for (int64_t i = 0; i < inner; ++i)
            if ((i * 7 + i / 32) % 5 == 0) {  // Dead inner values: zero codes in every output.
                uint8_t& byte = codes[size_t(o * inner + i) / 2];
                byte &= (i % 2) ? 0x0f : 0xf0;
            }
    auto exps = r.bytes(size_t(outputs * inner / 32));
    for (auto& e : exps) e = uint8_t(120 + e % 9);
    std::vector<uint8_t> down(size_t(inner / 32 * (outputs / 32)) * 576);
    if (A.rapid_nn_mxfp4(codes.data(), exps.data(), outputs, inner, down.data()) != 0)
        return T.expect(false, "experts: could not build down tiles");

    const int64_t groups = units * columns * 2;
    auto order = [&](const Api& L, int64_t g) {
        Result<uint16_t> o{0, std::vector<uint16_t>(size_t(g * 16), 0x0101)};
        o.ret = int(L.rapid_nn_order(down.data(), inner, outputs, g, o.data.data()) < 0 ? -1 : 0);
        return o;
    };
    {
        std::vector<uint16_t> sa(size_t(groups * 16)), sb(sa);
        const double e1 = A.rapid_nn_order(down.data(), inner, outputs, groups, sa.data());
        const double e2 = B.rapid_nn_order(down.data(), inner, outputs, groups, sb.data());
        T.expect(e1 >= 0 && std::fabs(e1 - e2) <= 1e-9 * std::max(1.0, std::fabs(e1)),
                 "nn_order error " + std::to_string(e1) + " vs " + std::to_string(e2));
        T.expect(sa == sb, "nn_order slots");
    }
    compare_status("nn_order too few groups", order(A, 3).ret, order(B, 3).ret, -1);

    std::vector<uint16_t> slots(size_t(groups * 16));
    A.rapid_nn_order(down.data(), inner, outputs, groups, slots.data());
    for (uint32_t up_bytes : {576u, 320u}) {
        const auto up = r.bytes(size_t(width * (inner / 32)) * up_bytes);
        auto run = [&](const Api& L, std::vector<uint8_t>& produced, double* changed) {
            produced.assign(size_t(units * 2 * columns * width) * 576, 0x55);
            return L.rapid_nn_units(up.data(), down.data(), width, inner, columns, slots.data(), units, produced.data(),
                                    changed, up_bytes);
        };
        std::vector<uint8_t> oa, ob;
        double ca[2] = {-1, -1}, cb[2] = {-1, -1};
        const int ra = run(A, oa, ca), rb = run(B, ob, cb);
        compare_status("nn_units up_bytes=" + num(up_bytes), ra, rb, 0);
        T.expect(oa == ob, "nn_units tiles up_bytes=" + num(up_bytes));
        T.expect(std::fabs(ca[0] - cb[0]) < 1e-9 && std::fabs(ca[1] - cb[1]) < 1e-9, "nn_units changed");

        const int64_t slot_count = columns * 32, kept = 192;
        std::vector<uint8_t> first(size_t(units * slot_count / 8), 0);
        for (int64_t u = 0; u < units; ++u) {
            std::vector<int> idx(slot_count);
            std::iota(idx.begin(), idx.end(), 0);
            std::shuffle(idx.begin(), idx.end(), r.g);
            for (int64_t k = 0; k < kept; ++k) {
                const int64_t s = idx[k];
                first[size_t((u * slot_count + s) / 8)] |= uint8_t(1u << (s % 8));
            }
        }
        const size_t page_bytes = 4 * (up_bytes + 576), of_up = size_t(96 * up_bytes / 8), upper = of_up + 768;
        const size_t out_bytes = 8 * (size_t(units) * (upper + size_t(slot_count) * width * 16 / 8) + 2 * page_bytes);
        for (const uint8_t* f : std::array<const uint8_t*, 2>{nullptr, first.data()}) {
            auto apart = [&](const Api& L) {
                Result<uint8_t> o{0, std::vector<uint8_t>(out_bytes, 0)};
                o.ret = L.rapid_nn_rows_apart(oa.data(), width, units, f, f ? kept : 0, o.data.data(), up_bytes);
                return o;
            };
            compare(std::string("nn_rows_apart up_bytes=") + num(up_bytes) + (f ? " first" : " all"), apart(A), apart(B), 0);
        }
        std::vector<uint8_t> out(16);
        compare_status("nn_rows_apart bad up_bytes", A.rapid_nn_rows_apart(oa.data(), width, units, nullptr, 0, out.data(), 17),
                       B.rapid_nn_rows_apart(oa.data(), width, units, nullptr, 0, out.data(), 17), -1);
    }
}

struct TempFile {
    int fd = -1;
    std::string path;
    explicit TempFile(const std::vector<uint8_t>& content) {
        char name[] = "/tmp/rapidtt-parity-XXXXXX";
        fd = mkstemp(name);
        path = name;
        if (fd < 0) return;
        size_t done = 0;
        while (done < content.size()) {
            const ssize_t n = write(fd, content.data() + done, content.size() - done);
            if (n <= 0) break;
            done += size_t(n);
        }
        fsync(fd);
        lseek(fd, 0, SEEK_SET);
    }
    ~TempFile() {
        if (fd >= 0) close(fd);
        if (!path.empty()) unlink(path.c_str());
    }
};

// E4M3FN rows: 256 values plus 8 scales per 264 bytes, 15 rows per 4 KiB page.
std::vector<uint8_t> e4m3_file(Rng& r, int rows) {
    const int pages = (rows + 14) / 15;
    std::vector<uint8_t> file(size_t(pages) * 4096, 0);
    for (int p = 0; p < pages; ++p)
        for (int k = 0; k < 15; ++k) {
            uint8_t* row = &file[size_t(p) * 4096 + size_t(k) * 264];
            for (int i = 0; i < 256; ++i) {
                uint8_t b = uint8_t(r.below(256));
                if ((b & 127) == 127) b &= 0xfe;
                row[i] = b;
            }
            for (int i = 0; i < 8; ++i) row[256 + i] = uint8_t(100 + r.below(40));
        }
    return file;
}

void t_ngram_files(const Api& A, const Api& B) {
    NEED(rapid_ngram_places);
    NEED(rapid_ngram_table);
    NEED(rapid_ngram_keys);
    NEED(rapid_ngram_read);
    Rng r(15);
    {
        const std::vector<uint64_t> hash = {3, 2, 0, 100, 99, 7, 11, 13, 101, 103, 107, 109, 0, 1000, 2000, 3000};
        const int64_t stride = 2, count = 10;
        std::vector<int64_t> tokens(size_t(2 + count * stride));
        for (auto& t : tokens) t = r.below(5) == 0 ? 0 : r.below(130);
        auto run = [&](const Api& L, const std::vector<uint64_t>& h) {
            Result<uint64_t> o{0, std::vector<uint64_t>(size_t(count * 2 * 2), 0xffff)};
            o.ret = L.rapid_ngram_keys(h.data(), tokens.data(), stride, count, o.data.data());
            return o;
        };
        compare("ngram_keys", run(A, hash), run(B, hash), 0);
        auto bad = hash;
        bad[0] = 1;
        compare_status("ngram_keys order<2", run(A, bad).ret, run(B, bad).ret, -1);
    }
    const int rows = 100;
    const auto file = e4m3_file(r, rows);
    TempFile tmp(file);
    if (tmp.fd < 0) return T.expect(false, "could not create temp file");
    const int64_t count = 40;
    std::vector<uint64_t> keys(count);
    for (auto& k : keys) k = r.below(rows);
    std::vector<int32_t> places(count);
    std::iota(places.begin(), places.end(), 0);
    std::shuffle(places.begin(), places.end(), r.g);
    auto place_run = [&](const Api& L, int fd, const std::vector<uint64_t>& k) {
        Result<uint16_t> o{0, std::vector<uint16_t>(size_t(count) * 256, 0xffff)};
        o.ret = L.rapid_ngram_places(fd, k.data(), places.data(), count, rows, o.data.data());
        return o;
    };
    compare("ngram_places", place_run(A, tmp.fd, keys), place_run(B, tmp.fd, keys), 0);
    auto oob = keys;
    oob[5] = rows;
    compare_status("ngram_places key >= limit", place_run(A, tmp.fd, oob).ret, place_run(B, tmp.fd, oob).ret, -2);
    compare_status("ngram_places fd<0", place_run(A, -1, keys).ret, place_run(B, -1, keys).ret, -1);

    std::vector<uint64_t> repeats(count);
    for (auto& k : repeats) k = r.below(12);
    const int32_t go_on = 0;
    auto table_run = [&](const Api& L) {
        Result<uint16_t> o{0, std::vector<uint16_t>(size_t(count) * 256, 0xffff)};
        o.ret = int(L.rapid_ngram_table(tmp.fd, repeats.data(), count, rows, &go_on, o.data.data()));
        return o;
    };
    const auto ta = table_run(A), tb = table_run(B);
    compare("ngram_table", ta, tb);
    T.expect(ta.ret > 0 && ta.ret <= 12, "ngram_table distinct rows " + num(ta.ret));
}

void t_ngram_read(const Api& A, const Api& B) {
    NEED(rapid_ngram_read);
    Rng r(16);
    const int width = 256, size = width / 16 + width, rows = 50;
    std::vector<uint8_t> file(size_t(rows) * size);
    for (int row = 0; row < rows; ++row) {
        uint8_t* p = &file[size_t(row) * size];
        for (int g = 0; g < width / 16; ++g) p[g] = uint8_t(30 + r.below(70));
        for (int i = 0; i < width; ++i) p[width / 16 + i] = uint8_t(r.below(256));
    }
    TempFile tmp(file);
    if (tmp.fd < 0) return T.expect(false, "could not create temp file");
    for (int64_t count : {300, 2500}) {
        std::vector<uint64_t> keys(static_cast<size_t>(count));
        for (auto& k : keys) k = r.below(rows);
        auto run = [&](const Api& L, const uint8_t* table) {
            Result<uint16_t> o{0, std::vector<uint16_t>(size_t(count) * width, 0xffff)};
            o.ret = int(L.rapid_ngram_read(tmp.fd, table, rows, width, keys.data(), count, o.data.data()) < 0 ? -1 : 0);
            return o;
        };
        compare("ngram_read file count=" + num(count), run(A, nullptr), run(B, nullptr), 0);
        compare("ngram_read memory count=" + num(count), run(A, file.data()), run(B, file.data()), 0);
        const auto from_file = run(A, nullptr), from_memory = run(B, file.data());
        T.expect(from_file.data == from_memory.data, "ngram_read file and memory paths agree");
    }
    std::vector<uint64_t> bad = {uint64_t(rows)};
    std::vector<uint16_t> out(width);
    const int64_t ra = A.rapid_ngram_read(tmp.fd, nullptr, rows, width, bad.data(), 1, out.data());
    const int64_t rb = B.rapid_ngram_read(tmp.fd, nullptr, rows, width, bad.data(), 1, out.data());
    compare_status("ngram_read key out of range", int(ra), int(rb), -EINVAL);
}

void t_ngram_load_ahead(const Api& A, const Api& B) {
    NEED(rapid_ngram_load);
    NEED(rapid_ngram_ahead);
    NEED(rapid_ngram_read);
    Rng r(160);
    // Exercise both single-chunk (< 4 MiB) and multi-chunk (> 4 MiB OpenMP) loads.
    for (size_t bytes : {size_t(64 * 1024), size_t(5 * 1024 * 1024)}) {
        const auto content = r.bytes(bytes);
        TempFile tmp(content);
        if (tmp.fd < 0) return T.expect(false, "ngram_load: could not create temp file");
        auto run_load = [&](const Api& L, int stop_val, bool check_bytes) {
            void* mapped = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, tmp.fd, 0);
            if (mapped == MAP_FAILED) return -EIO;
            volatile int stop = stop_val;
            const int rc = L.rapid_ngram_load(tmp.fd, mapped, int64_t(bytes), &stop);
            if (check_bytes && rc == 0)
                T.expect(std::memcmp(mapped, content.data(), bytes) == 0,
                         "ngram_load mapped bytes match file (" + num(int64_t(bytes)) + ")");
            munmap(mapped, bytes);
            return rc;
        };
        const std::string tag = " bytes=" + num(int64_t(bytes));
        compare_status("ngram_load" + tag, run_load(A, 0, true), run_load(B, 0, true), 0);
        compare_status("ngram_load early stop" + tag, run_load(A, 1, false), run_load(B, 1, false), -ECANCELED);
    }
    {
        const size_t bytes = 4096;
        void* anon = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (anon != MAP_FAILED) {
            volatile int stop = 0;
            compare_status("ngram_load bad fd",
                           A.rapid_ngram_load(-1, anon, int64_t(bytes), &stop),
                           B.rapid_ngram_load(-1, anon, int64_t(bytes), &stop), -EBADF);
            munmap(anon, bytes);
        }
    }
    {
        const int width = 256, row_bytes = width / 16 + width, rows = 32;
        const auto file = r.bytes(size_t(rows) * row_bytes);
        TempFile tmp(file);
        if (tmp.fd < 0) return T.expect(false, "ngram_ahead: could not create temp file");
        const std::vector<uint64_t> keys = {0, 7, 15, 31};
        for (const Api* L : {&A, &B}) {
            L->rapid_ngram_ahead(tmp.fd, width, keys.data(), int64_t(keys.size()));
            L->rapid_ngram_ahead(tmp.fd, width, keys.data(), 0);
            L->rapid_ngram_ahead(tmp.fd, width, nullptr, 0);
            L->rapid_ngram_ahead(tmp.fd, width, keys.data(), -1);
        }
        auto read_after = [&](const Api& L) {
            Result<uint16_t> o{0, std::vector<uint16_t>(keys.size() * width, 0xffff)};
            o.ret = int(L.rapid_ngram_read(tmp.fd, nullptr, rows, width, keys.data(), int64_t(keys.size()),
                                           o.data.data()) < 0
                            ? -1
                            : 0);
            return o;
        };
        compare("ngram_ahead then read", read_after(A), read_after(B), 0);
    }
}

constexpr int kLayers = 2, kHeads = 24, kOrder = 4;

struct EngramFixture {
    std::vector<uint64_t> tokens, numbers;
    std::vector<uint8_t> file;
    int rows_per_head = 40;
    int64_t limit = 0;
    explicit EngramFixture(Rng& r) {
        tokens.resize(1000);
        for (auto& t : tokens) t = r.g() | 1;
        for (int l = 0; l < kLayers; ++l) {
            for (int i = 0; i < kOrder; ++i) numbers.push_back(r.g() | 1);
            for (int h = 0; h < kHeads; ++h) numbers.push_back(uint64_t(rows_per_head));
            for (int h = 0; h < kHeads; ++h) numbers.push_back(uint64_t(h * rows_per_head));
        }
        limit = int64_t(kHeads) * rows_per_head;
        file = e4m3_file(r, int(limit));
    }
};

// Drives three steps and records every observable output, in order.
std::vector<int64_t> engram_trace(const Api& L, const EngramFixture& f, const std::vector<std::vector<int64_t>>& steps,
                                  int fd) {
    std::vector<int64_t> trace;
    std::vector<uint16_t> table(size_t(256) * 256, 0);
    void* e = L.rapid_engram_new(f.tokens.data(), int64_t(f.tokens.size()), 0, f.numbers.data(), 128, 256, table.data(),
                                 f.limit, L.rapid_ngram_places);
    if (!e) return {-999};
    for (const auto& tokens : steps) {
        const int n = int(tokens.size() / kOrder);
        trace.push_back(L.rapid_engram_step(e, fd, tokens.data(), n));
        trace.push_back(L.rapid_engram_wait(e));
        for (int layer = 0; layer < kLayers; ++layer) {
            std::vector<uint32_t> words(size_t(n) * kHeads * 2, 0xffffffffu);
            std::vector<int32_t> wanted(size_t(n) * kHeads, -1);
            const int pages = L.rapid_engram_commands(e, layer, 0, n, 0x1000, 0x2000, words.data(), wanted.data());
            trace.push_back(pages);
            for (auto w : words) trace.push_back(w);
            if (pages > 0) {
                std::vector<uint16_t> out(size_t(pages) * 256, 0);
                trace.push_back(L.rapid_engram_rows(e, layer, wanted.data(), pages, out.data()));
                for (int i = 0; i < pages; ++i) trace.push_back(wanted[size_t(i)]);
                for (auto v : out) trace.push_back(v);
            }
        }
        int64_t counts[7] = {};
        L.rapid_engram_counts(e, counts);
        trace.insert(trace.end(), counts, counts + 7);
    }
    L.rapid_engram_delete(e);
    return trace;
}

std::vector<std::vector<int64_t>> engram_steps(Rng& r) {
    std::vector<std::vector<int64_t>> steps;
    std::vector<int64_t> base(8);
    for (auto& t : base) t = r.below(900);
    steps.push_back(base);
    auto overlap = base;
    for (size_t i = 4; i < 8; ++i) overlap[i] = r.below(900);
    steps.push_back(overlap);
    steps.push_back(base);
    return steps;
}

void t_engram(const Api& A, const Api& B) {
    NEED(rapid_engram_new);
    NEED(rapid_engram_delete);
    NEED(rapid_engram_step);
    NEED(rapid_engram_commands);
    NEED(rapid_engram_rows);
    NEED(rapid_engram_wait);
    NEED(rapid_engram_counts);
    NEED(rapid_ngram_places);
    Rng r(17);
    const EngramFixture f(r);
    TempFile tmp(f.file);
    if (tmp.fd < 0) return T.expect(false, "could not create temp file");
    const auto steps = engram_steps(r);
    const auto ta = engram_trace(A, f, steps, tmp.fd), tb = engram_trace(B, f, steps, tmp.fd);
    T.expect(ta.size() > 100 && ta[0] > 0, "engram reference trace is non-trivial");
    T.expect(ta == tb, "engram trace (step/commands/rows/counts)");

    std::vector<uint16_t> table(256 * 256);
    void* none = A.rapid_engram_new(nullptr, 0, 0, f.numbers.data(), 1, 1, table.data(), 1, A.rapid_ngram_places);
    void* none_b = B.rapid_engram_new(nullptr, 0, 0, f.numbers.data(), 1, 1, table.data(), 1, B.rapid_ngram_places);
    T.expect(none == nullptr && none_b == nullptr, "engram_new rejects null tokens");

    void* ea = A.rapid_engram_new(f.tokens.data(), int64_t(f.tokens.size()), 0, f.numbers.data(), 128, 256, table.data(), f.limit, A.rapid_ngram_places);
    void* eb = B.rapid_engram_new(f.tokens.data(), int64_t(f.tokens.size()), 0, f.numbers.data(), 128, 256, table.data(), f.limit, B.rapid_ngram_places);
    const std::vector<int64_t> negative = {-1, 0, 0, 0};
    if (ea && eb) {
        compare_status("engram_step negative token", A.rapid_engram_step(ea, tmp.fd, negative.data(), 1),
                       B.rapid_engram_step(eb, tmp.fd, negative.data(), 1), -1);
        compare_status("engram_commands bad layer",
                       A.rapid_engram_commands(ea, 5, 0, 1, 0, 0, nullptr, nullptr),
                       B.rapid_engram_commands(eb, 5, 0, 1, 0, 0, nullptr, nullptr), -1);
    }
    if (ea) A.rapid_engram_delete(ea);
    if (eb) B.rapid_engram_delete(eb);

    // Regression: layer 0 rows() must complete while layer 1's read is still blocked.
    {
        struct OverlapGate {
            RapidEngramReadFn real_read = nullptr;
            std::mutex mu;
            std::condition_variable cv;
            int call_index = 0;
            bool allow_layer1 = false;
            bool layer1_entered = false;
            bool layer1_done = false;
        };
        static OverlapGate* g_gate = nullptr;
        auto gated_read = [](int fd, const uint64_t* keys, const int32_t* places, int64_t count,
                             int64_t limit, uint16_t* out) -> int {
            OverlapGate* gate = g_gate;
            int idx = 0;
            {
                std::lock_guard<std::mutex> lock(gate->mu);
                idx = gate->call_index++;
            }
            if (idx == 1) {
                std::unique_lock<std::mutex> lock(gate->mu);
                gate->layer1_entered = true;
                gate->cv.notify_all();
                gate->cv.wait_for(lock, std::chrono::seconds(2), [&] { return gate->allow_layer1; });
            }
            const int rc = gate->real_read(fd, keys, places, count, limit, out);
            if (idx == 1) {
                std::lock_guard<std::mutex> lock(gate->mu);
                gate->layer1_done = true;
                gate->cv.notify_all();
            }
            return rc;
        };
        auto run_overlap = [&](const Api& L, const std::string& label) {
            OverlapGate gate;
            gate.real_read = L.rapid_ngram_places;
            g_gate = &gate;
            std::vector<uint16_t> tbl(size_t(256) * 256, 0);
            void* e = L.rapid_engram_new(f.tokens.data(), int64_t(f.tokens.size()), 0, f.numbers.data(), 128, 256,
                                         tbl.data(), f.limit, gated_read);
            std::vector<uint16_t> both;
            if (!e) {
                T.expect(false, label + ": engram_new failed");
                g_gate = nullptr;
                return both;
            }
            const auto& tok = steps[0];
            const int n = int(tok.size() / kOrder);
            const int reads = L.rapid_engram_step(e, tmp.fd, tok.data(), n);
            T.expect(reads > 0, label + ": step scheduled reads");

            std::vector<uint32_t> w0(size_t(n) * kHeads * 2);
            std::vector<int32_t> want0(size_t(n) * kHeads);
            const int p0 = L.rapid_engram_commands(e, 0, 0, n, 0x1000, 0x2000, w0.data(), want0.data());
            std::vector<uint16_t> out0(size_t(std::max(p0, 0)) * 256, 0);
            const int r0 = p0 > 0 ? L.rapid_engram_rows(e, 0, want0.data(), p0, out0.data()) : -1;
            bool overlapped = false;
            {
                std::lock_guard<std::mutex> lock(gate.mu);
                overlapped = !gate.layer1_done;
                gate.allow_layer1 = true;
            }
            gate.cv.notify_all();
            T.expect(r0 == 0 && overlapped, label + ": layer 0 rows() returned before layer 1 finished");

            std::vector<uint32_t> w1(size_t(n) * kHeads * 2);
            std::vector<int32_t> want1(size_t(n) * kHeads);
            const int p1 = L.rapid_engram_commands(e, 1, 0, n, 0x1000, 0x2000, w1.data(), want1.data());
            std::vector<uint16_t> out1(size_t(std::max(p1, 0)) * 256, 0);
            const int r1 = p1 > 0 ? L.rapid_engram_rows(e, 1, want1.data(), p1, out1.data()) : -1;
            T.expect(r1 == 0 && L.rapid_engram_wait(e) == 0, label + ": layer 1 rows() and wait succeeded");
            T.expect(gate.layer1_entered, label + ": layer 1 read ran in background");
            both.insert(both.end(), out0.begin(), out0.end());
            both.insert(both.end(), out1.begin(), out1.end());
            L.rapid_engram_delete(e);
            g_gate = nullptr;
            return both;
        };
        const auto oa = run_overlap(A, "engram overlap ref");
        const auto ob = run_overlap(B, "engram overlap cand");
        T.expect(!oa.empty() && oa == ob, "engram overlapped layer-0/layer-1 rows match");
    }

    // Regression: step() after FULL (-20001) must not treat unpopulated host slots as hits.
    {
        const int32_t cap = 64;
        const std::vector<int64_t> small_step(steps[0].begin(), steps[0].begin() + kOrder);
        std::vector<int64_t> big_step = steps[0];
        auto run_clean = [&](const Api& L) {
            std::vector<uint16_t> tbl(size_t(cap) * 256, 0);
            void* e = L.rapid_engram_new(f.tokens.data(), int64_t(f.tokens.size()), 0, f.numbers.data(), cap, cap,
                                         tbl.data(), f.limit, L.rapid_ngram_places);
            std::vector<uint16_t> rows;
            int reads = -1;
            if (e) {
                reads = L.rapid_engram_step(e, tmp.fd, small_step.data(), 1);
                L.rapid_engram_wait(e);
                for (int layer = 0; layer < kLayers; ++layer) {
                    std::vector<uint32_t> words(size_t(kHeads) * 2);
                    std::vector<int32_t> wanted(kHeads);
                    const int p = L.rapid_engram_commands(e, layer, 0, 1, 0x1000, 0x2000, words.data(), wanted.data());
                    if (p > 0) {
                        std::vector<uint16_t> out(size_t(p) * 256, 0);
                        L.rapid_engram_rows(e, layer, wanted.data(), p, out.data());
                        rows.insert(rows.end(), out.begin(), out.end());
                    }
                }
                L.rapid_engram_delete(e);
            }
            return std::pair{reads, std::move(rows)};
        };
        const auto [clean_reads, clean_rows] = run_clean(B);
        T.expect(clean_reads > 0 && !clean_rows.empty(), "engram FULL baseline non-empty");

        std::vector<uint16_t> tbl(size_t(cap) * 256, 0xbeef);
        void* e = B.rapid_engram_new(f.tokens.data(), int64_t(f.tokens.size()), 0, f.numbers.data(), cap, cap,
                                     tbl.data(), f.limit, B.rapid_ngram_places);
        if (e) {
            const int full_rc = B.rapid_engram_step(e, tmp.fd, big_step.data(), 2);
            T.expect(full_rc == -20001, "engram FULL triggered (" + num(full_rc) + ")");
            const int rec_reads = B.rapid_engram_step(e, tmp.fd, small_step.data(), 1);
            T.expect(rec_reads == clean_reads,
                     "engram post-FULL step reads all rows (" + num(rec_reads) + " vs " + num(clean_reads) + ")");
            T.expect(B.rapid_engram_wait(e) == 0, "engram post-FULL wait succeeded");
            int64_t counts[7] = {};
            B.rapid_engram_counts(e, counts);
            T.expect(counts[5] == 0, "engram post-FULL has 0 unpopulated host hits (found=" + num(counts[5]) + ")");
            std::vector<uint16_t> rec_rows;
            for (int layer = 0; layer < kLayers; ++layer) {
                std::vector<uint32_t> words(size_t(kHeads) * 2);
                std::vector<int32_t> wanted(kHeads);
                const int p = B.rapid_engram_commands(e, layer, 0, 1, 0x1000, 0x2000, words.data(), wanted.data());
                if (p > 0) {
                    std::vector<uint16_t> out(size_t(p) * 256, 0);
                    T.expect(B.rapid_engram_rows(e, layer, wanted.data(), p, out.data()) == 0,
                             "engram post-FULL rows() succeeded");
                    rec_rows.insert(rec_rows.end(), out.begin(), out.end());
                }
            }
            T.expect(rec_rows == clean_rows, "engram post-FULL decoded rows match clean run");
            B.rapid_engram_delete(e);
        }
    }
}

bool near_d(double a, double b) { return a == b || std::fabs(a - b) <= 1e-9 * std::max(1.0, std::fabs(a)); }

void t_sampler(const Api& A, const Api& B) {
    NEED(rapid_sample_row);
    NEED(rapid_sample_rows);
    Rng r(18);
    const int vocab = 1024;
    const auto logits = r.floats(vocab, 3.f);
    const std::vector<RapidEdit> edits = {
        {3, 0, 0.f},     {17, 4, 0.f},    {40, 1, 1.f},   {250, 2, 0.f},
        {512, -1, -4.f}, {700, -2, 0.f},  {701, -2, 0.f}, {999, -1, 2.5f},
    };
    struct Case { const char* name; RapidOptions o; bool with_edits; };
    const Case cases[] = {
        {"greedy", {0, 1, 0, 1, 0, 0, 0, -1, vocab}, false},
        {"greedy logprobs", {0, 1, 0, 1, 0, 0, 0, 5, vocab}, false},
        {"greedy edits", {0, 1, 0, 1.3, .2, .1, 0, 3, vocab}, true},
        {"top_k=1", {.9, 1, 0, 1, 0, 0, 1, -1, vocab}, false},
        {"temperature", {.8, 1, 0, 1, 0, 0, 0, -1, vocab}, false},
        {"top_k", {.8, 1, 0, 1, 0, 0, 50, -1, vocab}, false},
        {"top_k top_p", {.8, .9, 0, 1, 0, 0, 50, 2, vocab}, false},
        {"top_p", {1.1, .85, 0, 1, 0, 0, 0, -1, vocab}, false},
        {"min_p", {.7, 1, .05, 1, 0, 0, 0, -1, vocab}, false},
        {"min_p top_p", {.7, .95, .02, 1, 0, 0, 0, 4, vocab}, false},
        {"penalties+edits", {.9, .95, .01, 1.2, .3, .2, 100, 3, vocab}, true},
        {"top_k edits", {.6, 1, 0, 1.1, 0, .1, 20, -1, vocab}, true},
    };
    for (const Case& c : cases)
        for (double u : {0.003, 0.31, 0.77, 0.999}) {
            auto run = [&](const Api& L) {
                RapidResult res{};
                const int id = L.rapid_sample_row(logits.data(), c.with_edits ? edits.data() : nullptr,
                                                  c.with_edits ? int(edits.size()) : 0, &c.o, -1, -1, u, nullptr, &res);
                return std::pair{id, res};
            };
            const auto [ia, ra] = run(A);
            const auto [ib, rb] = run(B);
            const std::string name = std::string("sample_row ") + c.name + " u=" + std::to_string(u);
            T.expect(ia == ib, name + ": id " + num(ia) + " vs " + num(ib));
            T.expect(ia >= 0, name + ": reference id " + num(ia));
            if (ia == ib && ia >= 0 && c.o.n_top >= 0) {
                bool ok = near_d(ra.lp, rb.lp);
                for (int k = 0; k < c.o.n_top; ++k) ok = ok && ra.ids[k] == rb.ids[k] && near_d(ra.scores[k], rb.scores[k]);
                T.expect(ok, name + ": logprobs");
            }
            if (c.o.temp == 0) T.expect(near_d(ra.pd, rb.pd), name + ": pd");
        }
    {
        const RapidOptions greedy = {0, 1, 0, 1, 0, 0, 0, -1, vocab};
        int best = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
        RapidResult ra{}, rb{};
        const int ia = A.rapid_sample_row(logits.data(), nullptr, 0, &greedy, best, -1, 0.5, nullptr, &ra);
        const int ib = B.rapid_sample_row(logits.data(), nullptr, 0, &greedy, best, -1, 0.5, nullptr, &rb);
        T.expect(ia == ib && ra.pd == rb.pd && ra.pd == 1.0, "sample_row draft equals argmax");
        compare_status("sample_row greedy excluded argmax",
                       A.rapid_sample_row(logits.data(), nullptr, 0, &greedy, -1, best, 0.5, nullptr, &ra),
                       B.rapid_sample_row(logits.data(), nullptr, 0, &greedy, -1, best, 0.5, nullptr, &rb), -3);
    }
    {
        const RapidOptions bad = {0, 1, 0, 1, 0, 0, 0, -1, 1000};
        RapidResult res{};
        compare_status("sample_row vocab not multiple of 64",
                       A.rapid_sample_row(logits.data(), nullptr, 0, &bad, -1, -1, .5, nullptr, &res),
                       B.rapid_sample_row(logits.data(), nullptr, 0, &bad, -1, -1, .5, nullptr, &res), -4);
        auto nan = logits;
        nan[10] = std::numeric_limits<float>::quiet_NaN();
        const RapidOptions o = {.8, 1, 0, 1, 0, 0, 0, -1, vocab};
        compare_status("sample_row NaN logits",
                       A.rapid_sample_row(nan.data(), nullptr, 0, &o, -1, -1, .5, nullptr, &res),
                       B.rapid_sample_row(nan.data(), nullptr, 0, &o, -1, -1, .5, nullptr, &res));
    }
    // Rows draw independently; the last row is constant to hit the uniform path.
    for (const RapidOptions& o : {RapidOptions{0, 1, 0, 1, 0, 0, 0, -1, vocab}, RapidOptions{.8, .9, 0, 1, 0, 0, 40, -1, vocab},
                                  RapidOptions{1.0, 1, 0, 1, 0, 0, 0, -1, vocab}}) {
        const int n = 4;
        auto rows = r.floats(size_t(n) * vocab, 2.5f);
        std::fill(rows.begin() + 3 * vocab, rows.end(), 1.5f);
        const std::vector<double> u = {.12, .55, .91, .33};
        auto run = [&](const Api& L) {
            Result<int> out{0, std::vector<int>(n, -99)};
            out.ret = L.rapid_sample_rows(rows.data(), n, &o, u.data(), out.data.data());
            return out;
        };
        compare("sample_rows temp=" + std::to_string(o.temp), run(A), run(B), 1);
    }

    // Regression: rapid_sample_row must run cleanly on a small-stack (256 KiB) pthread.
    {
        struct ThreadArgs {
            decltype(B.rapid_sample_row) fn;
            const float* logits;
            const RapidEdit* edits;
            int n_edits;
            RapidOptions opts;
            double u;
            int id;
            RapidResult res;
        };
        const RapidOptions o = {.85, .92, .01, 1.15, .2, .1, 0, 5, vocab};
        RapidResult ref_res{};
        const int ref_id = A.rapid_sample_row(logits.data(), edits.data(), int(edits.size()), &o, -1, -1, 0.42,
                                              nullptr, &ref_res);
        ThreadArgs args{B.rapid_sample_row, logits.data(), edits.data(), int(edits.size()), o, 0.42, -99, {}};
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        const int set_rc = pthread_attr_setstacksize(&attr, 256 * 1024);
        pthread_t th{};
        const int create_rc = pthread_create(
            &th, &attr,
            [](void* p) -> void* {
                auto* a = static_cast<ThreadArgs*>(p);
                a->id = a->fn(a->logits, a->edits, a->n_edits, &a->opts, -1, -1, a->u, nullptr, &a->res);
                return nullptr;
            },
            &args);
        pthread_attr_destroy(&attr);
        T.expect(set_rc == 0 && create_rc == 0,
                 "sample_row 256 KiB pthread_create (set=" + num(set_rc) + " create=" + num(create_rc) + ")");
        if (create_rc == 0) {
            pthread_join(th, nullptr);
            T.expect(args.id == ref_id && near_d(args.res.lp, ref_res.lp),
                     "sample_row 256 KiB pthread matches reference");
        }
    }
}

uint32_t f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

void t_sample_told(const Api& A, const Api& B) {
    NEED(rapid_sample_told);
    constexpr int kCards = 2, kCores = 4, kEach = 4, kEntry = 16;
    constexpr int kWordsPerCard = kCores * kEach * 32;  // 512
    constexpr int kVocab = kCards * kWordsPerCard;      // 1024

    struct CoreSpec {
        float largest;
        float unlisted_delta;
        float sum;
        std::vector<std::pair<uint16_t, float>> words;  // (local offset, delta from largest)
    };
    auto pack_card = [&](const std::array<CoreSpec, kCores>& cores) {
        std::vector<uint32_t> buf(size_t(kCores) * kEntry, 0);
        for (int core = 0; core < kCores; ++core) {
            uint32_t* w = buf.data() + size_t(core) * kEntry;
            const auto& cs = cores[size_t(core)];
            w[0] = (uint32_t(bf16_bits(cs.unlisted_delta)) << 16) | uint32_t(cs.words.size());
            w[1] = f32_bits(cs.sum);
            w[2] = f32_bits(cs.largest);
            for (size_t i = 0; i < cs.words.size(); ++i)
                w[3 + i] = (uint32_t(cs.words[i].first) << 16) | uint32_t(bf16_bits(cs.words[i].second));
        }
        return buf;
    };

    const float inf = std::numeric_limits<float>::infinity();
    const auto card0 = pack_card({{
        {10.0f, 4.5f, 2.15f, {{5, 0.0f}, {19, 0.4f}, {44, 1.2f}, {100, 2.5f}}},
        {9.0f, 3.8f, 0.65f, {{2, 0.0f}, {33, 0.7f}, {70, 1.9f}}},
        {8.5f, inf, 0.12f, {{11, 0.0f}, {65, 0.5f}}},
        {0.0f, inf, 0.0f, {}},
    }});
    const auto card1 = pack_card({{
        {9.8f, 4.2f, 1.40f, {{1, 0.0f}, {31, 0.3f}, {64, 1.1f}}},
        {10.0f, 4.0f, 1.80f, {{12, 0.0f}, {55, 0.9f}}},  // Exact tie with card0 core0 offset 5.
        {0.0f, inf, 0.0f, {}},
        {7.5f, 2.5f, 0.08f, {{8, 0.0f}}},
    }});
    const uint32_t* told_both[] = {card0.data(), card1.data()};

    std::vector<int> order(kVocab / 32);
    std::iota(order.begin(), order.end(), 0);
    std::reverse(order.begin(), order.end());

    const RapidForm forms[] = {
        {kCards, kCores, kEach, kWordsPerCard, 12.0, 1.0, 0.0, nullptr},
        {kCards, kCores, kEach, kWordsPerCard, 12.0, 1.0, 0.0, order.data()},
        {kCards, kCores, kEach, kWordsPerCard, 12.0, 1.0, 30.0, nullptr},
        {kCards, kCores, kEach, kWordsPerCard, 1.5, 1.0, 0.0, nullptr},  // Tight reach forces -5 fallback.
    };
    const RapidOptions opts[] = {
        {0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0, -1, kVocab},
        {0.8, 1.0, 0.0, 1.0, 0.0, 0.0, 1, -1, kVocab},
        {0.8, 0.9, 0.0, 1.0, 0.0, 0.0, 0, -1, kVocab},
        {0.8, 0.95, 0.02, 1.0, 0.0, 0.0, 8, -1, kVocab},
        {1.1, 1.0, 0.0, 1.0, 0.0, 0.0, 4, -1, kVocab},
    };
    int saw_decisive = 0, saw_fallback = 0;
    for (size_t fi = 0; fi < std::size(forms); ++fi) {
        for (size_t oi = 0; oi < std::size(opts); ++oi) {
            for (double u : {0.01, 0.27, 0.61, 0.99}) {
                const int ra = A.rapid_sample_told(told_both, &forms[fi], &opts[oi], u);
                const int rb = B.rapid_sample_told(told_both, &forms[fi], &opts[oi], u);
                compare_status("sample_told f=" + num(int64_t(fi)) + " o=" + num(int64_t(oi)) +
                                   " u=" + std::to_string(u),
                               ra, rb);
                if (ra >= 0) ++saw_decisive;
                if (ra == -5) ++saw_fallback;
            }
        }
    }
    T.expect(saw_decisive > 0 && saw_fallback > 0,
             "sample_told exercised decisive (" + num(saw_decisive) + ") and -5 fallback (" + num(saw_fallback) + ")");

    // Card with zero named words alongside a populated card.
    const auto empty_card = pack_card({{
        {0.0f, inf, 0.0f, {}}, {0.0f, inf, 0.0f, {}}, {0.0f, inf, 0.0f, {}}, {0.0f, inf, 0.0f, {}},
    }});
    const uint32_t* told_half[] = {empty_card.data(), card1.data()};
    compare_status("sample_told one empty card",
                   A.rapid_sample_told(told_half, &forms[0], &opts[2], 0.2),
                   B.rapid_sample_told(told_half, &forms[0], &opts[2], 0.2));

    // Error paths: invalid cards, n > 13, all-empty, non-finite logit, non-finite sum.
    RapidForm bad_cards0 = forms[0];
    bad_cards0.cards = 0;
    compare_status("sample_told cards=0",
                   A.rapid_sample_told(told_both, &bad_cards0, &opts[0], 0.5),
                   B.rapid_sample_told(told_both, &bad_cards0, &opts[0], 0.5), -4);
    RapidForm bad_cards9 = forms[0];
    bad_cards9.cards = 9;
    compare_status("sample_told cards=9",
                   A.rapid_sample_told(told_both, &bad_cards9, &opts[0], 0.5),
                   B.rapid_sample_told(told_both, &bad_cards9, &opts[0], 0.5), -4);

    const uint32_t* told_empty[] = {empty_card.data(), empty_card.data()};
    compare_status("sample_told all empty",
                   A.rapid_sample_told(told_empty, &forms[0], &opts[0], 0.5),
                   B.rapid_sample_told(told_empty, &forms[0], &opts[0], 0.5), -4);

    auto too_many = card0;
    too_many[0] = (too_many[0] & 0xffff0000u) | 14u;
    const uint32_t* told_many[] = {too_many.data(), card1.data()};
    compare_status("sample_told n>13",
                   A.rapid_sample_told(told_many, &forms[0], &opts[0], 0.5),
                   B.rapid_sample_told(told_many, &forms[0], &opts[0], 0.5), -4);

    auto nan_card = card0;
    nan_card[2] = f32_bits(std::numeric_limits<float>::quiet_NaN());
    const uint32_t* told_nan[] = {nan_card.data(), card1.data()};
    compare_status("sample_told NaN logit",
                   A.rapid_sample_told(told_nan, &forms[0], &opts[0], 0.5),
                   B.rapid_sample_told(told_nan, &forms[0], &opts[0], 0.5), -1);

    auto inf_sum = card0;
    inf_sum[1] = f32_bits(inf);
    const uint32_t* told_inf[] = {inf_sum.data(), card1.data()};
    compare_status("sample_told Inf sum",
                   A.rapid_sample_told(told_inf, &forms[0], &opts[2], 0.5),
                   B.rapid_sample_told(told_inf, &forms[0], &opts[2], 0.5), -1);
}

void t_await(const Api& A, const Api& B) {
    NEED(rapid_await);
    std::vector<uint32_t> storage = {5, 6, 7};
    const uint32_t* words[] = {&storage[0], &storage[1], &storage[2]};
    for (const Api* L : {&A, &B}) {
        T.expect(L->rapid_await(words, 3, 5, 0.5) == 0, "await passes immediately");
        T.expect(L->rapid_await(words, 0, 100, 0.5) == 0, "await with no words");
        const auto t0 = std::chrono::steady_clock::now();
        const int status = L->rapid_await(words, 3, 8, 0.02);
        const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        T.expect(status == 1 && waited >= 0.02 && waited < 2.0, "await times out with 1 after " + std::to_string(waited) + "s");
        std::thread writer([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            for (auto& w : storage) __atomic_store_n(&w, 9u, __ATOMIC_RELEASE);
        });
        T.expect(L->rapid_await(words, 3, 9, 5.0) == 0, "await sees later writes");
        writer.join();
        storage = {5, 6, 7};
    }
    T.expect(A.rapid_await(words, 3, UINT32_MAX, 0.01) == B.rapid_await(words, 3, UINT32_MAX, 0.01),
             "await wraparound compare agrees");
}

void t_trace_planner(const Api& A, const Api& B) {
    using namespace rapidtt::places;
    Rng r(19);
    struct Case { int programs, kernels; uint32_t ring; };
    for (const Case& c : {Case{12, 4, 1u << 20}, Case{60, 9, 1u << 20}, Case{339, 23, 1500u * 1024}}) {
        std::vector<uint32_t> kernel_bytes(c.kernels);
        for (auto& b : kernel_bytes) b = 2048 + r.below(60000);
        std::vector<ProgramSpec> specs(c.programs);
        std::vector<int> kernels(c.programs);
        std::vector<uint32_t> rest(c.programs), big(c.programs);
        for (int i = 0; i < c.programs; ++i) {
            kernels[i] = int(r.below(uint32_t(c.kernels)));
            rest[i] = 256 + r.below(2048);
            big[i] = kernel_bytes[kernels[i]];
            specs[i] = {kernels[i], rest[i], big[i]};
        }
        const auto plan = TracePlanner(specs, c.ring).plan();
        const auto again = TracePlanner(specs, c.ring).plan();
        const std::string tag = " programs=" + num(c.programs) + " kernels=" + num(c.kernels);
        T.expect(plan.has_value(), "TracePlanner fits" + tag);
        T.expect(plan && again && plan->at == again->at && plan->late_ns == again->late_ns,
                 "TracePlanner deterministic" + tag);
        for (const Api* L : {&A, &B}) {
            if (!L->rapid_kernel_places_try) continue;
            std::vector<int64_t> at(size_t(c.programs) * 2, -5);
            const int64_t late = L->rapid_kernel_places_try(c.programs, kernels.data(), rest.data(), big.data(), c.ring, at.data());
            T.expect(plan && late == plan->late_ns, "TracePlanner late_ns matches " + L->path + tag + ": " + num(late));
            bool same = plan.has_value();
            for (int i = 0; same && i < c.programs; ++i) same = at[2 * i] == plan->at[i][0] && at[2 * i + 1] == plan->at[i][1];
            T.expect(same, "TracePlanner offsets match " + L->path + tag);
        }
        if (plan) {
            // Kernel regions must stay inside the ring below the argument slots.
            bool inside = true;
            for (int i = 0; i < c.programs; ++i)
                if (plan->at[i][1] != kNone && plan->at[i][1] + int64_t(big[i]) > plan->at[i][0]) inside = false;
            T.expect(inside, "TracePlanner kernels stay below the argument ring" + tag);
        }
    }
    const std::vector<ProgramSpec> huge = {{0, 1024, 4u << 20}, {1, 1024, 1024}};
    T.expect(!TracePlanner(huge, 1u << 20).plan().has_value(), "TracePlanner too-large kernel yields no plan");
    for (const Api* L : {&A, &B}) {
        if (!L->rapid_kernel_places_try) continue;
        const int k[] = {0, 1};
        const uint32_t rest[] = {1024, 1024}, big[] = {4u << 20, 1024};
        int64_t at[4];
        T.expect(L->rapid_kernel_places_try(2, k, rest, big, 1u << 20, at) == -1, "places_try too large returns -1");
    }
}

void t_fabric() {
    namespace fab = rapidtt::fabric;
    if (fab::kWithTtMetal) return;
    const int before = fab::prefetch_asked();
    T.expect(!fab::record_prefetch_request().has_value(), "fabric defers while no row is set");
    fab::prefetch_here(2, 4);
    const auto mine = fab::record_prefetch_request();
    T.expect(mine && mine->row == 2 && mine->cards == 4, "fabric answers with this host's row");
    T.expect(fab::prefetch_asked() == before + 2, "fabric counts every query");
    fab::prefetch_here(0, 0);
    T.expect(!fab::record_prefetch_request().has_value(), "fabric defers again once cards == 0");
    T.expect(fab::pair_context(0, 0, 1) == -ENOSYS, "pair_context is ENOSYS without TT-Metal");
}

struct Test {
    const char* name;
    std::function<void(const Api&, const Api&)> run;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <candidate.so> [other.so] [--skip-missing] [--ulp N] [--filter text]\n",
                     argv[0]);
        return 2;
    }
    const char* ref_path = argv[1];
    const char* cand_path = argv[1];
    int arg_start = 2;
    if (argc >= 3 && argv[2][0] != '-') {
        cand_path = argv[2];
        arg_start = 3;
    }
    std::string filter;
    for (int i = arg_start; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--skip-missing") g_skip_missing = true;
        else if (a == "--ulp" && i + 1 < argc) g_ulp = std::atoi(argv[++i]);
        else if (a == "--filter" && i + 1 < argc) filter = argv[++i];
        else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    const Api A = load(ref_path), B = load(cand_path);

    const Test tests[] = {
        {"rotate", t_rotate},
        {"combine", t_combine},
        {"residual", t_residual},
        {"top6", t_top6},
        {"hyper", t_hyper},
        {"nn_drafts", t_drafts},
        {"tb1920", t_tb1920},
        {"gather/index", t_gather_index},
        {"rows", t_rows},
        {"stream/bfp/tile_rows/activation", t_stream_bfp_tiles},
        {"nn_pack/nn_fit/nn_mxfp4", t_nn_pack_fit},
        {"ldlq/tiles", t_ldlq},
        {"patches/places/pixels/turns/tokens", t_patches},
        {"attention", t_attention},
        {"nn_order/units/rows_apart", t_experts},
        {"ngram keys/places/table", t_ngram_files},
        {"ngram_read", t_ngram_read},
        {"ngram_load/ahead", t_ngram_load_ahead},
        {"engram", t_engram},
        {"sampler", t_sampler},
        {"sample_told", t_sample_told},
        {"await", t_await},
        {"TracePlanner", t_trace_planner},
        {"fabric state", [](const Api&, const Api&) { t_fabric(); }},
    };
    int ran = 0;
    for (const Test& t : tests) {
        if (!filter.empty() && std::string(t.name).find(filter) == std::string::npos) continue;
        ++ran;
        T.begin(t.name);
        t.run(A, B);
        T.end();
    }
    if (ran == 0) {
        std::fprintf(stderr, "error: filter '%s' matched 0 tests\n", filter.c_str());
        return 1;
    }
    std::printf("\n%d checks, %d failures, %d skipped (reference: %s, candidate: %s)\n", T.checks, T.failures, T.skips,
                ref_path, cand_path);
    return T.failures ? 1 : 0;
}
