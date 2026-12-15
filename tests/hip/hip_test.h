// ember — tests/hip shared helpers (P1a, items 5-6).
//
// The CPU references here mirror the kernels' math in plain scalar C++.
// Selection-style comparisons (router ids, sampler candidate sets) are
// BIT-EXACT because both sides select on exact fp32 bits; value
// comparisons use tolerances because reduction orders differ.
#pragma once

#include "../cpu/harness.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace hip_test {

// Deterministic xorshift RNG (same stream shape as bench/micro's MicroRng,
// independent seed so the tests do not collide with the bench vectors).
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed = 0xC0FFEE123456789ull) : s(seed ? seed : 1) {}
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * float((double)(next() >> 11) * (1.0 / 9007199254740992.0));
    }
    float normal() { // rough N(0,1): sum of uniforms
        float v = 0.0f;
        for (int i = 0; i < 4; ++i) v += uniform(-0.5f, 0.5f);
        return v * 1.7320508f;
    }
};

// bf16 quantise (round-to-nearest-even, matches ggml f32->bf16) so the
// kernels' BF16 weights are exercised like real checkpoints.
inline uint16_t f32_to_bf16(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return uint16_t(bits >> 16);
}
inline float bf16_to_f32(uint16_t b) {
    uint32_t bits = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline std::vector<uint16_t> f32_vec_to_bf16(const std::vector<float>& v) {
    std::vector<uint16_t> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = f32_to_bf16(v[i]);
    return o;
}

inline bool close_rel(float a, float b, double rel, double abs) {
    const double d = std::fabs(double(a) - double(b));
    const double m = std::fabs(double(b));
    return d <= abs || d <= rel * m;
}

// max |a-b| relative to max|b| over n elements
inline bool vec_close(const float* a, const float* b, size_t n, double rel, double abs,
                      size_t* bad_at = nullptr) {
    for (size_t i = 0; i < n; ++i) {
        if (!close_rel(a[i], b[i], rel, abs)) {
            if (bad_at) *bad_at = i;
            return false;
        }
    }
    return true;
}

inline bool bits_equal(const void* a, const void* b, size_t bytes) {
    return std::memcmp(a, b, bytes) == 0;
}

inline std::vector<float> rand_vec(Rng& r, size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = r.uniform(lo, hi);
    return v;
}

inline std::vector<uint16_t> rand_bf16(Rng& r, size_t n, float lo, float hi) {
    return f32_vec_to_bf16(rand_vec(r, n, lo, hi));
}

} // namespace hip_test
