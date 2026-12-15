// ember — FITQ v1.0 weight container + normative reference decoder.
//
// Spec: FITQ v1.0 (container version 1, meta.snapshot "1.0"); plan: docs/FITQ_PLAN.md.
//
// This header has two layers:
//
//  1. Header-only decode primitives (namespace ember::fitq), usable from host C++ AND
//     from HIP device code (EMBER_FITQ_HD). The HIP kernels (src/hip/fitq_core.h) and the
//     x86-64 cold-expert pool (src/cpu/cpu_moe_fitq.cpp) call the SAME SWAR value-word
//     functions and the SAME epilogue, so GPU, every CPU ISA tier and this reference agree
//     bit for bit wherever the arithmetic is integer or a fixed fp32 sequence:
//       * §6.2 / §6.3 value words (u32 SWAR), §6.6 reference ring decoder (any ring),
//       * fp16 -> fp32 (exact), §6.7 value arithmetic,
//       * §7.1 Hadamard: in-place radix-2 butterflies in ASCENDING stride order (fp32),
//         then one multiply by fl32(1/sqrt(b)) (exact table: 2^-k or fl32(sqrt2)*2^-k),
//       * §9.2 A8 per-vector activation quantisation,
//       * §9.3 integer epilogue  y~ = float(256*acc - c256*sum_a) * (amax/127 * unit / 256) * s_row
//         with the 256*acc term in int64 (|acc| <= K*255*127 overflows int32 once scaled).
//     Define EMBER_FITQ_DEVICE_ONLY before including to get only this layer (HIP TUs).
//
//  2. The container reader (FitqFile) and the WeightSource adapter (FitqWeightSource),
//     implemented in src/core/fitq.cpp: header/padding/JSON checks, meta.signature,
//     meta.weights_sha256, optional full tensor_sha256 + zero-gap payload verification,
//     meta.source_files, strict §11.1 refusals, ModelSpec from meta.model.config +
//     table_const records, canonical Ember names through meta.names.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define EMBER_FITQ_HD __host__ __device__
#else
#define EMBER_FITQ_HD
#endif

namespace ember::fitq {

// ---------------------------------------------------------------------------
// Code types (§6.1 table). Code ids are Ember-internal (the file names codes by string).
// ---------------------------------------------------------------------------
enum Code : uint8_t {
    kT2 = 0, kT2p5 = 1, kT3 = 2, kT3p5 = 3, kT4 = 4, kT5 = 5, kT6 = 6,
    kPlain8 = 7,      // not a trellis code: the `plain8` storage kind, used by the kernels
    kNumTrellis = 7,
    kInvalid = 255,
};

struct CodeInfo {
    const char* name;
    uint8_t  L;          // state window bits
    uint8_t  kS;         // bits per step (kS_c + 4 f for split codes)
    uint8_t  W;          // u32 words per 256-value tile
    uint8_t  kS_c;       // coarse bits per step (split) | == kS (monolithic)
    uint8_t  f_bits;     // fine bits per weight (0 = monolithic SyAv)
    uint8_t  is_q2;      // split-trellis Q2 (t3p5)
    uint8_t  sc;
    uint8_t  delta;
    uint8_t  W_c;        // coarse words per tile
    uint8_t  q_max;      // largest decoded value
    int32_t  c256;       // centre * 256
    double   bits;       // nominal bits per weight
};

// name, L, kS, W, kS_c, f, q2, sc, delta, W_c, q_max, c256, bits
inline constexpr CodeInfo kCodes[7] = {
    {"t2",   32,  8, 16,  8, 0, 0, 0, 0, 16, 255, 32347, 2.0},
    {"t2p5", 32, 10, 20, 10, 0, 0, 0, 0, 20, 255, 32347, 2.5},
    {"t3",   32, 12, 24, 12, 0, 0, 0, 0, 24, 255, 32347, 3.0},
    {"t3p5", 24, 14, 28,  6, 2, 1, 1, 4, 12,  42,  5376, 3.5},
    {"t4",   32, 16, 32,  8, 2, 0, 1, 4, 16,  57,  7296, 4.0},
    {"t5",   32, 20, 40,  8, 3, 0, 4, 7, 16, 229, 29312, 5.0},
    {"t6",   32, 24, 48,  8, 4, 0, 4, 3, 16, 225, 28800, 6.0},
};

inline int code_by_name(const char* name) {
    for (int k = 0; k < 7; ++k) {
        if (std::strcmp(kCodes[k].name, name) == 0) return k;
    }
    return -1;
}

// Compile-time code constants (device templates).
template <int C>
struct CodeT {
    static_assert(C >= 0 && C <= 7, "bad FITQ code");
    static constexpr bool kPlain = C == kPlain8;
    static constexpr int kL = kPlain ? 0 : kCodes[kPlain ? 0 : C].L;
    static constexpr int kKs = kPlain ? 0 : kCodes[kPlain ? 0 : C].kS;
    static constexpr int kW = kPlain ? 0 : kCodes[kPlain ? 0 : C].W;
    static constexpr int kKsC = kPlain ? 0 : kCodes[kPlain ? 0 : C].kS_c;
    static constexpr int kF = kPlain ? 0 : kCodes[kPlain ? 0 : C].f_bits;
    static constexpr bool kQ2 = kPlain ? false : kCodes[kPlain ? 0 : C].is_q2 != 0;
    static constexpr uint32_t kSc = kPlain ? 0u : kCodes[kPlain ? 0 : C].sc;
    static constexpr uint32_t kDelta = kPlain ? 0u : kCodes[kPlain ? 0 : C].delta;
    static constexpr int kWc = kPlain ? 0 : kCodes[kPlain ? 0 : C].W_c;
    static constexpr int32_t kC256 = kPlain ? 32768 : kCodes[kPlain ? 0 : C].c256;
    static constexpr bool kSplit = kF != 0;
};

EMBER_FITQ_HD inline int32_t code_c256(int code) {
    switch (code) {
        case kT2: case kT2p5: case kT3: return 32347;
        case kT3p5: return 5376;
        case kT4: return 7296;
        case kT5: return 29312;
        case kT6: return 28800;
        default: return 32768; // plain8: q = u - 128
    }
}

// ---------------------------------------------------------------------------
// §6.2 / §6.3 SWAR value words (u32 wrapping arithmetic)
// ---------------------------------------------------------------------------
EMBER_FITQ_HD inline uint32_t syav_k_even(uint32_t odd_lane) {
    return odd_lane ? 0x1CBE79B1u : 0x229C08B7u;
}
EMBER_FITQ_HD inline uint32_t syav_k_odd(uint32_t odd_lane) {
    return odd_lane ? 0xEF93FDEDu : 0x1721C301u;
}
EMBER_FITQ_HD inline uint32_t split_k0_even(uint32_t odd_lane) {
    return odd_lane ? 0x67BC822Du : 0xA4B0A0D3u;
}
EMBER_FITQ_HD inline uint32_t split_k0_odd(uint32_t odd_lane) {
    return odd_lane ? 0xED744423u : 0x56A38BFBu;
}
EMBER_FITQ_HD inline uint32_t split_k1_even(uint32_t odd_lane) {
    return odd_lane ? 0x30541CA5u : 0xCA260199u;
}
EMBER_FITQ_HD inline uint32_t split_k1_odd(uint32_t odd_lane) {
    return odd_lane ? 0x6764AA37u : 0xE0A3BAE7u;
}

EMBER_FITQ_HD inline uint32_t syav_k(uint32_t phase) {
    return phase == 0u ? 0x229C08B7u : phase == 1u ? 0x1721C301u : phase == 2u ? 0x1CBE79B1u : 0xEF93FDEDu;
}
EMBER_FITQ_HD inline uint32_t split_k0(uint32_t phase) {
    return phase == 0u ? 0xA4B0A0D3u : phase == 1u ? 0x56A38BFBu : phase == 2u ? 0x67BC822Du : 0xED744423u;
}
EMBER_FITQ_HD inline uint32_t split_k1(uint32_t phase) {
    return phase == 0u ? 0xCA260199u : phase == 1u ? 0xE0A3BAE7u : phase == 2u ? 0x30541CA5u : 0x6764AA37u;
}

EMBER_FITQ_HD inline uint32_t word_syav_k(uint32_t x, uint32_t k) {
    const uint32_t r1 = x * k;
    const uint32_t y = r1 & 0x87878787u;
    return (y + (y << 4)) + r1;
}
EMBER_FITQ_HD inline uint32_t coarse_q2_k(uint32_t x, uint32_t k0) {
    const uint32_t A = x * k0;
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
}
EMBER_FITQ_HD inline uint32_t coarse_q3_k(uint32_t x, uint32_t k0, uint32_t k1) {
    const uint32_t A = x * k0;
    const uint32_t B = x * k1;
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

// r = (r1 & M) * 0x11 + r1, written as the shift-add identity (§9.3 note).
EMBER_FITQ_HD inline uint32_t word_syav(uint32_t x, uint32_t t) {
    return word_syav_k(x, syav_k(t & 3u));
}
EMBER_FITQ_HD inline uint32_t coarse_q2(uint32_t x, uint32_t t) {
    return coarse_q2_k(x, split_k0(t & 3u));
}
EMBER_FITQ_HD inline uint32_t coarse_q3(uint32_t x, uint32_t t) {
    return coarse_q3_k(x, split_k0(t & 3u), split_k1(t & 3u));
}
EMBER_FITQ_HD inline uint32_t fine_word(const uint32_t* wf, uint32_t t, int f_bits) {
    if (f_bits == 2) return (wf[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
    if (f_bits == 3) {
        const uint32_t g = t >> 3, s = t & 7u;
        const uint32_t* u = wf + 3u * g;
        switch (s) {
            case 0: return u[0] & 0x07070707u;
            case 1: return (u[0] >> 3) & 0x07070707u;
            case 2: return u[1] & 0x07070707u;
            case 3: return (u[1] >> 3) & 0x07070707u;
            case 4: return u[2] & 0x07070707u;
            case 5: return (u[2] >> 3) & 0x07070707u;
            case 6: return ((u[0] >> 6) & 0x03030303u) | ((u[1] >> 4) & 0x04040404u);
            default: return ((u[1] >> 7) & 0x01010101u) | ((u[2] >> 5) & 0x06060606u);
        }
    }
    if (f_bits == 4) {
        const uint32_t u = wf[t >> 1];
        return (t & 1u) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
    }
    return 0u;
}

// 32-bit window [start, start + 32) of an MSB-first circular stream whose bit length is a
// whole number of words (every 256-value tile: B = 32 * nwords). `sh` == 0 is legal.
EMBER_FITQ_HD inline uint32_t window32(uint32_t w0, uint32_t w1, uint32_t sh) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
    return (sh == 0u) ? w0 : __builtin_amdgcn_alignbit(w0, w1, 32u - sh);
#else
    return uint32_t(((uint64_t(w0) << 32) | uint64_t(w1)) >> (32u - sh));
#endif
}

// Value word of step t (0..63) of one 256-value TILE (fast path: B is a multiple of 32,
// so the ring wraps at a word boundary). Bit-identical to decode_ring() for tiles.
template <int C>
EMBER_FITQ_HD inline uint32_t tile_step(const uint32_t* w, uint32_t t) {
    using K = CodeT<C>;
    static_assert(!K::kPlain, "plain8 has no stream");
    constexpr uint32_t kStepBits = uint32_t(K::kKsC);
    constexpr uint32_t kWords = uint32_t(K::kSplit ? K::kWc : K::kW);
    constexpr uint32_t kB = 32u * kWords;
    const uint32_t e = (t + 1u) * kStepBits;        // window ends just before bit e
    const uint32_t start = (e + kB - 32u) % kB;     // 32-bit window ending at e
    const uint32_t sw = start >> 5, sh = start & 31u;
    const uint32_t x32 = window32(w[sw], w[(sw + 1u) % kWords], sh);
    if constexpr (!K::kSplit) {
        return word_syav(x32, t);
    } else {
        uint32_t x = x32;
        if constexpr (K::kL < 32) x &= ((1u << K::kL) - 1u);
        const uint32_t c = K::kQ2 ? coarse_q2(x, t) : coarse_q3(x, t);
        const uint32_t fv = fine_word(w + K::kWc, t, K::kF);
        return K::kSc * c + K::kDelta * fv;
    }
}

EMBER_FITQ_HD inline uint32_t tile_step_rt(int code, const uint32_t* w, uint32_t t) {
    switch (code) {
        case kT2: return tile_step<kT2>(w, t);
        case kT2p5: return tile_step<kT2p5>(w, t);
        case kT3: return tile_step<kT3>(w, t);
        case kT3p5: return tile_step<kT3p5>(w, t);
        case kT4: return tile_step<kT4>(w, t);
        case kT5: return tile_step<kT5>(w, t);
        default: return tile_step<kT6>(w, t);
    }
}

// ---------------------------------------------------------------------------
// Floats
// ---------------------------------------------------------------------------
EMBER_FITQ_HD inline float bits_to_f32(uint32_t u) {
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}
EMBER_FITQ_HD inline uint32_t f32_to_bits(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, 4);
    return u;
}

// fp16 bits -> fp32 (exact, subnormals included; §6.6 f16_to_f32)
EMBER_FITQ_HD inline float f16_to_f32(uint16_t h) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
    _Float16 hf;
    __builtin_memcpy(&hf, &h, 2);
    return float(hf);
#else
    uint32_t s = uint32_t(h >> 15) << 31, e = (uint32_t(h) >> 10) & 31u, m = uint32_t(h) & 1023u, f;
    if (e == 31u) {
        f = s | 0x7F800000u | (m << 13);
    } else if (e) {
        f = s | ((e + 112u) << 23) | (m << 13);
    } else if (!m) {
        f = s;
    } else {
        e = 113u;
        while (!(m & 1024u)) {
            m <<= 1;
            e--;
        }
        f = s | (e << 23) | ((m & 1023u) << 13);
    }
    return bits_to_f32(f);
#endif
}

// fp32 -> fp16 bits, round to nearest even (writers / tests).
inline uint16_t f32_to_f16(float x) {
    const uint32_t u = f32_to_bits(x);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t ex = (u >> 23) & 0xFFu;
    uint32_t man = u & 0x7FFFFFu;
    if (ex == 0xFFu) return uint16_t(sign | 0x7C00u | (man ? 0x200u : 0u));
    int32_t e = int32_t(ex) - 127 + 15;
    if (e >= 31) return uint16_t(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return uint16_t(sign);
        man |= 0x800000u;
        const uint32_t shift = uint32_t(14 - e);
        uint32_t half = man >> shift;
        const uint32_t rem = man & ((1u << shift) - 1u);
        const uint32_t mid = 1u << (shift - 1u);
        if (rem > mid || (rem == mid && (half & 1u))) ++half;
        return uint16_t(sign | half);
    }
    uint32_t half = (uint32_t(e) << 10) | (man >> 13);
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
    return uint16_t(sign | half);
}

// fl32(1/sqrt(b)) for b = 2^k, exactly: 2^-(k/2), or fl32(sqrt(1/2)) * 2^-((k-1)/2).
EMBER_FITQ_HD inline float inv_sqrt_pow2(uint32_t b) {
    uint32_t k = 0;
    while ((1u << k) < b) ++k;
    const uint32_t half = k >> 1;
    const uint32_t mant = (k & 1u) ? 0x3504F3u : 0u; // fl32(0.70710678) = 0x3F3504F3
    const uint32_t exp = (k & 1u) ? (126u - half) : (127u - half);
    return bits_to_f32((exp << 23) | mant);
}

// §9.3 epilogue (one row, one token). acc = sum_j a_j q[r,j] (exact int32);
// num = 256 acc - c256 sum_a exactly in int64; y~ = ((float(num) * k) * s_row) with
// k = (amax/127 * unit) * 2^-8. Products only: no FMA contraction can change it.
EMBER_FITQ_HD inline float epilogue(int32_t acc, int32_t sum_a, int32_t c256, float amax127,
                                    float unit, float srow) {
    const int64_t num = int64_t(acc) * 256 - int64_t(c256) * int64_t(sum_a);
    const float k = (amax127 * unit) * 0.00390625f;
    return (float(num) * k) * srow;
}

// §6.7 rotated-basis weight of one packed value
EMBER_FITQ_HD inline float packed_weight(int code, uint32_t q, float unit, uint16_t s_row) {
    const float c = float(double(code_c256(code)) / 256.0);
    const float v = (float(q) - c) * unit;
    return v * f16_to_f32(s_row);
}

} // namespace ember::fitq

#ifndef EMBER_FITQ_DEVICE_ONLY

#include "ember/mini_json.h"
#include "ember/weight_source.h"

#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__HIPCC__) && !defined(__CUDACC__) && \
    (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#include <immintrin.h>
#define EMBER_FITQ_HOST_X86 1
#endif

namespace ember::fitq {

// ---------------------------------------------------------------------------
// §6.6 reference ring decoder (any ring of 32*m values; tiles are rings of 256)
// ---------------------------------------------------------------------------
inline uint32_t stream_bit(const uint32_t* w, long B, long x) {
    x %= B;
    if (x < 0) x += B;
    return (w[x >> 5] >> (31 - (x & 31))) & 1u;
}
inline uint32_t window_bits(const uint32_t* w, long B, long e, int L) {
    uint32_t s = 0;
    for (int i = 0; i < L; i++) s = (s << 1) | stream_bit(w, B, e - L + i);
    return s;
}

// Words a ring of nvals values occupies: ceil(nvals/4 * kS / 32).
inline uint32_t ring_words(int code, uint32_t nvals) {
    return (nvals / 4u * kCodes[code].kS + 31u) / 32u;
}

// 0 iff nvals is a positive multiple of 32 and every pad bit of the ring is zero (§5.6, §6.3).
inline int check_pad_bits(int code, const uint32_t* w, uint32_t nvals) {
    if (nvals == 0 || (nvals & 31u)) return 3;
    const CodeInfo& c = kCodes[code];
    const long n_steps = long(nvals / 4u);
    if (c.f_bits) {
        const long B_c = n_steps * c.kS_c;
        const int W_c = int((B_c + 31L) / 32L);
        const int cpad = int(32L * W_c - B_c);
        return (cpad && (w[W_c - 1] & ((1u << cpad) - 1u))) ? 1 : 0;
    }
    const long B = n_steps * c.kS;
    const int nw = int((B + 31L) / 32L);
    const int pad = int(32L * nw - B);
    return (pad && (w[nw - 1] & ((1u << pad) - 1u))) ? 1 : 0;
}

inline void decode_ring(int code, const uint32_t* w, uint32_t nvals, uint8_t* q) {
    const CodeInfo& c = kCodes[code];
    const uint32_t n_steps = nvals / 4u;
    if (c.f_bits) {
        const long B_c = long(n_steps) * c.kS_c;
        const uint32_t W_c = uint32_t((B_c + 31L) / 32L);
        const uint32_t* wf = w + W_c;
        for (uint32_t t = 0; t < n_steps; t++) {
            const uint32_t x = window_bits(w, B_c, long(t + 1) * c.kS_c, c.L);
            const uint32_t cv = c.is_q2 ? coarse_q2(x, t) : coarse_q3(x, t);
            const uint32_t fv = fine_word(wf, t, c.f_bits);
            const uint32_t r = uint32_t(c.sc) * cv + uint32_t(c.delta) * fv;
            for (uint32_t v = 0; v < 4; v++) q[4 * t + v] = uint8_t(r >> (8 * v));
        }
        return;
    }
    const long B = long(n_steps) * c.kS;
    for (uint32_t t = 0; t < n_steps; t++) {
        const uint32_t r = word_syav(window_bits(w, B, long(t + 1) * c.kS, c.L), t);
        for (uint32_t v = 0; v < 4; v++) q[4 * t + v] = uint8_t(r >> (8 * v));
    }
}

// Fast tile decode (256 values, tile order: p = 16 * row + col).
inline void decode_tile(int code, const uint32_t* w, uint8_t q[256]) {
    for (uint32_t t = 0; t < 64; ++t) {
        const uint32_t r = tile_step_rt(code, w, t);
        q[4 * t + 0] = uint8_t(r);
        q[4 * t + 1] = uint8_t(r >> 8);
        q[4 * t + 2] = uint8_t(r >> 16);
        q[4 * t + 3] = uint8_t(r >> 24);
    }
}

// ---------------------------------------------------------------------------
// §7 rotation (fp32, deterministic ascending-stride butterflies)
// ---------------------------------------------------------------------------
inline bool sign_bit(const uint32_t* signs, uint32_t i) {
    return signs && ((signs[i >> 5] >> (i & 31u)) & 1u);
}

struct A8Stats {
    float   amax127 = 0.f; // fl32(amax / 127)
    int32_t sum = 0;       // sum_j a_j
};

struct MatrixView {
    int             code = kInvalid;    // kT2..kT6 or kPlain8
    const void*     data = nullptr;     // tile streams (u32) | plain8 bytes [N][K]
    const uint16_t* s_row = nullptr;    // fp16 [N]
    const uint32_t* out_signs = nullptr;
    const uint32_t* in_signs = nullptr; // the input group's signs (for rotate_quantize)
    float           unit = 1.0f;        // packed unit (1 for plain8)
    uint32_t        N = 0, K = 0;
    uint32_t        rot_in = 1, rot_out = 1;
};

#ifdef EMBER_FITQ_HOST_X86
namespace detail {

struct HostSimdFeat {
    bool avx2 = false;
    bool avx2_f16c = false;
    bool avx512 = false;
};

inline const HostSimdFeat& host_simd_feat() {
    static const HostSimdFeat feat = []() {
        HostSimdFeat s;
        unsigned a = 0, b = 0, c = 0, d = 0;
        if (!__get_cpuid(1, &a, &b, &c, &d)) return s;
        const bool osxsave = ((c >> 27) & 1u) != 0;
        const bool f16c = ((c >> 29) & 1u) != 0;
        const bool fma = ((c >> 12) & 1u) != 0;
        bool os_ymm = false, os_zmm = false;
        if (osxsave) {
            unsigned lo = 0, hi = 0;
            __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
            os_ymm = (lo & 0x6u) == 0x6u;
            os_zmm = (lo & 0xE6u) == 0xE6u;
        }
        if (__get_cpuid_count(7, 0, &a, &b, &c, &d)) {
            const bool avx2 = ((b >> 5) & 1u) != 0;
            const bool avx512f = ((b >> 16) & 1u) != 0;
            const bool avx512dq = ((b >> 17) & 1u) != 0;
            const bool avx512bw = ((b >> 30) & 1u) != 0;
            const bool avx512vl = ((b >> 31) & 1u) != 0;
            s.avx2 = os_ymm && avx2 && fma;
            s.avx2_f16c = s.avx2 && f16c;
            s.avx512 = os_zmm && avx512f && avx512dq && avx512bw && avx512vl && f16c;
        }
        return s;
    }();
    return feat;
}

__attribute__((target("avx2,fma"))) inline __m256 apply_signs8_avx2(__m256 x, const uint32_t* signs,
                                                                     uint32_t i) {
    const uint32_t m8 = (signs[i >> 5] >> (i & 24u)) & 0xFFu;
    const __m256i sh = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
    const __m256i sbit = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32(int(m8)), sh),
                                          _mm256_set1_epi32(int(0x80000000u)));
    return _mm256_xor_ps(x, _mm256_castsi256_ps(sbit));
}

__attribute__((target("avx2,fma"))) inline void had_blocks_avx2(const float* src, float* dst, uint32_t n,
                                                                uint32_t b, const uint32_t* pre_signs,
                                                                const uint32_t* post_signs) {
    const __m256 sign_odd = _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
    const __m256 sign_hi2 = _mm256_setr_ps(0.0f, 0.0f, -0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f);
    const __m256 sign_hi4 = _mm256_setr_ps(0.0f, 0.0f, 0.0f, 0.0f, -0.0f, -0.0f, -0.0f, -0.0f);
    const __m256 vinv = _mm256_set1_ps(inv_sqrt_pow2(b));

    if (b <= 8u) {
        for (uint32_t j = 0; j < n; j += 8u) {
            __m256 x = _mm256_loadu_ps(src + j);
            if (pre_signs) x = apply_signs8_avx2(x, pre_signs, j);
            {
                const __m256 p = _mm256_moveldup_ps(x);
                const __m256 q = _mm256_movehdup_ps(x);
                x = _mm256_add_ps(p, _mm256_xor_ps(q, sign_odd));
            }
            if (b >= 4u) {
                const __m256 p = _mm256_permute_ps(x, 0x44);
                const __m256 q = _mm256_permute_ps(x, 0xEE);
                x = _mm256_add_ps(p, _mm256_xor_ps(q, sign_hi2));
            }
            if (b >= 8u) {
                const __m256 lo = _mm256_permute2f128_ps(x, x, 0x00);
                const __m256 hi = _mm256_permute2f128_ps(x, x, 0x11);
                x = _mm256_add_ps(lo, _mm256_xor_ps(hi, sign_hi4));
            }
            x = _mm256_mul_ps(x, vinv);
            if (post_signs) x = apply_signs8_avx2(x, post_signs, j);
            _mm256_storeu_ps(dst + j, x);
        }
        return;
    }

    for (uint32_t j = 0; j < n; j += 8u) {
        __m256 x = _mm256_loadu_ps(src + j);
        if (pre_signs) x = apply_signs8_avx2(x, pre_signs, j);
        {
            const __m256 p = _mm256_moveldup_ps(x);
            const __m256 q = _mm256_movehdup_ps(x);
            x = _mm256_add_ps(p, _mm256_xor_ps(q, sign_odd));
        }
        {
            const __m256 p = _mm256_permute_ps(x, 0x44);
            const __m256 q = _mm256_permute_ps(x, 0xEE);
            x = _mm256_add_ps(p, _mm256_xor_ps(q, sign_hi2));
        }
        {
            const __m256 lo = _mm256_permute2f128_ps(x, x, 0x00);
            const __m256 hi = _mm256_permute2f128_ps(x, x, 0x11);
            x = _mm256_add_ps(lo, _mm256_xor_ps(hi, sign_hi4));
        }
        _mm256_storeu_ps(dst + j, x);
    }
    for (uint32_t s = 8u; s < b; s <<= 1) {
        for (uint32_t base = 0; base < n; base += 2u * s) {
            for (uint32_t i = base; i < base + s; i += 8u) {
                const __m256 va = _mm256_loadu_ps(dst + i);
                const __m256 vc = _mm256_loadu_ps(dst + i + s);
                _mm256_storeu_ps(dst + i, _mm256_add_ps(va, vc));
                _mm256_storeu_ps(dst + i + s, _mm256_sub_ps(va, vc));
            }
        }
    }
    for (uint32_t i = 0; i < n; i += 8u) {
        __m256 x = _mm256_mul_ps(_mm256_loadu_ps(dst + i), vinv);
        if (post_signs) x = apply_signs8_avx2(x, post_signs, i);
        _mm256_storeu_ps(dst + i, x);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,f16c,avx2,fma"))) inline __m512
apply_signs16_avx512(__m512 x, const uint32_t* signs, uint32_t i) {
    const uint16_t m16 = uint16_t((signs[i >> 5] >> (i & 16u)) & 0xFFFFu);
    const __m512 neg0 = _mm512_set1_ps(-0.0f);
    return _mm512_mask_xor_ps(x, __mmask16(m16), x, neg0);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,f16c,avx2,fma"))) inline void
had_blocks_avx512(const float* src, float* dst, uint32_t n, uint32_t b, const uint32_t* pre_signs,
                  const uint32_t* post_signs) {
    const __m512 sign_odd = _mm512_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f,
                                           0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
    const __m512 sign_hi2 = _mm512_setr_ps(0.0f, 0.0f, -0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f,
                                           0.0f, 0.0f, -0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f);
    const __m512 sign_hi4 = _mm512_setr_ps(0.0f, 0.0f, 0.0f, 0.0f, -0.0f, -0.0f, -0.0f, -0.0f,
                                           0.0f, 0.0f, 0.0f, 0.0f, -0.0f, -0.0f, -0.0f, -0.0f);
    const __m512 sign_hi8 = _mm512_setr_ps(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                                           -0.0f, -0.0f, -0.0f, -0.0f, -0.0f, -0.0f, -0.0f, -0.0f);
    const __m512 vinv = _mm512_set1_ps(inv_sqrt_pow2(b));

    if (b <= 16u) {
        for (uint32_t j = 0; j < n; j += 16u) {
            __m512 x = _mm512_loadu_ps(src + j);
            if (pre_signs) x = apply_signs16_avx512(x, pre_signs, j);
            {
                const __m512 p = _mm512_moveldup_ps(x);
                const __m512 q = _mm512_movehdup_ps(x);
                x = _mm512_add_ps(p, _mm512_xor_ps(q, sign_odd));
            }
            if (b >= 4u) {
                const __m512 p = _mm512_permute_ps(x, 0x44);
                const __m512 q = _mm512_permute_ps(x, 0xEE);
                x = _mm512_add_ps(p, _mm512_xor_ps(q, sign_hi2));
            }
            if (b >= 8u) {
                const __m512 lo = _mm512_shuffle_f32x4(x, x, 0xA0);
                const __m512 hi = _mm512_shuffle_f32x4(x, x, 0xF5);
                x = _mm512_add_ps(lo, _mm512_xor_ps(hi, sign_hi4));
            }
            if (b >= 16u) {
                const __m512 lo = _mm512_shuffle_f32x4(x, x, 0x44);
                const __m512 hi = _mm512_shuffle_f32x4(x, x, 0xEE);
                x = _mm512_add_ps(lo, _mm512_xor_ps(hi, sign_hi8));
            }
            x = _mm512_mul_ps(x, vinv);
            if (post_signs) x = apply_signs16_avx512(x, post_signs, j);
            _mm512_storeu_ps(dst + j, x);
        }
        return;
    }

    for (uint32_t j = 0; j < n; j += 16u) {
        __m512 x = _mm512_loadu_ps(src + j);
        if (pre_signs) x = apply_signs16_avx512(x, pre_signs, j);
        {
            const __m512 p = _mm512_moveldup_ps(x);
            const __m512 q = _mm512_movehdup_ps(x);
            x = _mm512_add_ps(p, _mm512_xor_ps(q, sign_odd));
        }
        {
            const __m512 p = _mm512_permute_ps(x, 0x44);
            const __m512 q = _mm512_permute_ps(x, 0xEE);
            x = _mm512_add_ps(p, _mm512_xor_ps(q, sign_hi2));
        }
        {
            const __m512 lo = _mm512_shuffle_f32x4(x, x, 0xA0);
            const __m512 hi = _mm512_shuffle_f32x4(x, x, 0xF5);
            x = _mm512_add_ps(lo, _mm512_xor_ps(hi, sign_hi4));
        }
        {
            const __m512 lo = _mm512_shuffle_f32x4(x, x, 0x44);
            const __m512 hi = _mm512_shuffle_f32x4(x, x, 0xEE);
            x = _mm512_add_ps(lo, _mm512_xor_ps(hi, sign_hi8));
        }
        _mm512_storeu_ps(dst + j, x);
    }
    for (uint32_t s = 16u; s < b; s <<= 1) {
        for (uint32_t base = 0; base < n; base += 2u * s) {
            for (uint32_t i = base; i < base + s; i += 16u) {
                const __m512 va = _mm512_loadu_ps(dst + i);
                const __m512 vc = _mm512_loadu_ps(dst + i + s);
                _mm512_storeu_ps(dst + i, _mm512_add_ps(va, vc));
                _mm512_storeu_ps(dst + i + s, _mm512_sub_ps(va, vc));
            }
        }
    }
    for (uint32_t i = 0; i < n; i += 16u) {
        __m512 x = _mm512_mul_ps(_mm512_loadu_ps(dst + i), vinv);
        if (post_signs) x = apply_signs16_avx512(x, post_signs, i);
        _mm512_storeu_ps(dst + i, x);
    }
}

__attribute__((target("avx2,fma"))) inline A8Stats quantize_a8_avx2(const float* xt, uint32_t K,
                                                                     int8_t* q) {
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 vmax = _mm256_setzero_ps();
    uint32_t j = 0;
    for (; j + 8u <= K; j += 8u) {
        vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(xt + j), abs_mask));
    }
    const __m128 lo = _mm256_castps256_ps128(vmax);
    const __m128 hi = _mm256_extractf128_ps(vmax, 1);
    __m128 m4 = _mm_max_ps(lo, hi);
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 0x55));
    float amax = _mm_cvtss_f32(m4);
    for (; j < K; ++j) amax = std::fmax(amax, std::fabs(xt[j]));
    amax = std::fmax(amax, 1e-8f);
    const float s = 127.0f / amax;
    A8Stats st;
    st.amax127 = amax / 127.0f;

    const __m256 vs = _mm256_set1_ps(s);
    const __m256 vp127 = _mm256_set1_ps(127.0f);
    const __m256 vn127 = _mm256_set1_ps(-127.0f);
    __m256i vsum = _mm256_setzero_si256();
    j = 0;
    for (; j + 8u <= K; j += 8u) {
        __m256 r = _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xt + j), vs),
                                   _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        r = _mm256_max_ps(_mm256_min_ps(r, vp127), vn127);
        const __m256i vi = _mm256_cvtps_epi32(r);
        vsum = _mm256_add_epi32(vsum, vi);
        const __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(vi),
                                            _mm256_extracti128_si256(vi, 1));
        const __m128i p8 = _mm_packs_epi16(p16, p16);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(q + j), p8);
    }
    const __m128i slo = _mm256_castsi256_si128(vsum);
    const __m128i shi = _mm256_extracti128_si256(vsum, 1);
    __m128i s4 = _mm_add_epi32(slo, shi);
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
    int32_t sum = _mm_cvtsi128_si32(s4);
    for (; j < K; ++j) {
        float r = std::rint(xt[j] * s);
        r = std::fmin(std::fmax(r, -127.0f), 127.0f);
        q[j] = int8_t(r);
        sum += int32_t(q[j]);
    }
    st.sum = sum;
    return st;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,f16c,avx2,fma"))) inline A8Stats
quantize_a8_avx512(const float* xt, uint32_t K, int8_t* q) {
    const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    __m512 vmax = _mm512_setzero_ps();
    uint32_t j = 0;
    for (; j + 16u <= K; j += 16u) {
        vmax = _mm512_max_ps(vmax, _mm512_and_ps(_mm512_loadu_ps(xt + j), abs_mask));
    }
    float amax = _mm512_reduce_max_ps(vmax);
    for (; j < K; ++j) amax = std::fmax(amax, std::fabs(xt[j]));
    amax = std::fmax(amax, 1e-8f);
    const float s = 127.0f / amax;
    A8Stats st;
    st.amax127 = amax / 127.0f;

    const __m512 vs = _mm512_set1_ps(s);
    const __m512 vp127 = _mm512_set1_ps(127.0f);
    const __m512 vn127 = _mm512_set1_ps(-127.0f);
    __m512i vsum = _mm512_setzero_si512();
    j = 0;
    for (; j + 16u <= K; j += 16u) {
        __m512 r = _mm512_roundscale_ps(_mm512_mul_ps(_mm512_loadu_ps(xt + j), vs),
                                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        r = _mm512_max_ps(_mm512_min_ps(r, vp127), vn127);
        const __m512i vi = _mm512_cvtps_epi32(r);
        vsum = _mm512_add_epi32(vsum, vi);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q + j), _mm512_cvtepi32_epi8(vi));
    }
    int32_t sum = _mm512_reduce_add_epi32(vsum);
    for (; j < K; ++j) {
        float r = std::rint(xt[j] * s);
        r = std::fmin(std::fmax(r, -127.0f), 127.0f);
        q[j] = int8_t(r);
        sum += int32_t(q[j]);
    }
    st.sum = sum;
    return st;
}

__attribute__((target("avx2,fma,f16c"))) inline void finish_rows_avx2(const MatrixView& m,
                                                                       const int32_t* acc,
                                                                       const A8Stats& st,
                                                                       float* y) {
    const int32_t c256 = code_c256(m.code);
    const float unit = m.code == kPlain8 ? 1.0f : m.unit;
    const int64_t bias = int64_t(c256) * int64_t(st.sum);
    const float k = (st.amax127 * unit) * 0.00390625f;
    const __m256i vbias = _mm256_set1_epi64x(bias);
    const __m256i vmagic_i = _mm256_set1_epi64x(0x4338000000000000LL);
    const __m256d vmagic_d = _mm256_castsi256_pd(vmagic_i);
    const __m256 vk = _mm256_set1_ps(k);

    uint32_t r = 0;
    for (; r + 8u <= m.N; r += 8u) {
        const __m128i a_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(acc + r));
        const __m128i a_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(acc + r + 4u));
        const __m256i q0 = _mm256_cvtepi32_epi64(a_lo);
        const __m256i q1 = _mm256_cvtepi32_epi64(a_hi);
        const __m256i n0 = _mm256_sub_epi64(_mm256_slli_epi64(q0, 8), vbias);
        const __m256i n1 = _mm256_sub_epi64(_mm256_slli_epi64(q1, 8), vbias);
        const __m256d d0 = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_add_epi64(n0, vmagic_i)), vmagic_d);
        const __m256d d1 = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_add_epi64(n1, vmagic_i)), vmagic_d);
        const __m128 f0 = _mm256_cvtpd_ps(d0);
        const __m128 f1 = _mm256_cvtpd_ps(d1);
        const __m256 fnum = _mm256_insertf128_ps(_mm256_castps128_ps256(f0), f1, 1);
        const __m128i sh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(m.s_row + r));
        const __m256 sr = _mm256_cvtph_ps(sh);
        _mm256_storeu_ps(y + r, _mm256_mul_ps(_mm256_mul_ps(fnum, vk), sr));
    }
    for (; r < m.N; ++r) {
        y[r] = epilogue(acc[r], st.sum, c256, st.amax127, unit, f16_to_f32(m.s_row[r]));
    }
    if (m.rot_out > 1u) {
        if ((m.N & 7u) == 0u) {
            had_blocks_avx2(y, y, m.N, m.rot_out, nullptr, m.out_signs);
        } else {
            for (uint32_t s = 1u; s < m.rot_out; s <<= 1) {
                for (uint32_t base = 0; base < m.N; base += 2u * s) {
                    for (uint32_t i = base; i < base + s; ++i) {
                        const float a = y[i], c = y[i + s];
                        y[i] = a + c;
                        y[i + s] = a - c;
                    }
                }
            }
            const float inv = inv_sqrt_pow2(m.rot_out);
            for (uint32_t i = 0; i < m.N; ++i) {
                const float v = y[i] * inv;
                y[i] = sign_bit(m.out_signs, i) ? -v : v;
            }
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,f16c,avx2,fma"))) inline void
finish_rows_avx512(const MatrixView& m, const int32_t* acc, const A8Stats& st, float* y) {
    const int32_t c256 = code_c256(m.code);
    const float unit = m.code == kPlain8 ? 1.0f : m.unit;
    const int64_t bias = int64_t(c256) * int64_t(st.sum);
    const float k = (st.amax127 * unit) * 0.00390625f;
    const __m512i vbias = _mm512_set1_epi64(bias);
    const __m512 vk = _mm512_set1_ps(k);

    uint32_t r = 0;
    for (; r + 16u <= m.N; r += 16u) {
        const __m512i q0 = _mm512_cvtepi32_epi64(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + r)));
        const __m512i q1 = _mm512_cvtepi32_epi64(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + r + 8u)));
        const __m512i n0 = _mm512_sub_epi64(_mm512_slli_epi64(q0, 8), vbias);
        const __m512i n1 = _mm512_sub_epi64(_mm512_slli_epi64(q1, 8), vbias);
        const __m256 f0 = _mm512_cvtepi64_ps(n0);
        const __m256 f1 = _mm512_cvtepi64_ps(n1);
        const __m512 fnum = _mm512_insertf32x8(_mm512_castps256_ps512(f0), f1, 1);
        const __m512 sr = _mm512_cvtph_ps(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(m.s_row + r)));
        _mm512_storeu_ps(y + r, _mm512_mul_ps(_mm512_mul_ps(fnum, vk), sr));
    }
    for (; r < m.N; ++r) {
        y[r] = epilogue(acc[r], st.sum, c256, st.amax127, unit, f16_to_f32(m.s_row[r]));
    }
    if (m.rot_out > 1u) {
        if ((m.N & 15u) == 0u) {
            had_blocks_avx512(y, y, m.N, m.rot_out, nullptr, m.out_signs);
        } else if ((m.N & 7u) == 0u) {
            had_blocks_avx2(y, y, m.N, m.rot_out, nullptr, m.out_signs);
        } else {
            for (uint32_t s = 1u; s < m.rot_out; s <<= 1) {
                for (uint32_t base = 0; base < m.N; base += 2u * s) {
                    for (uint32_t i = base; i < base + s; ++i) {
                        const float a = y[i], c = y[i + s];
                        y[i] = a + c;
                        y[i + s] = a - c;
                    }
                }
            }
            const float inv = inv_sqrt_pow2(m.rot_out);
            for (uint32_t i = 0; i < m.N; ++i) {
                const float v = y[i] * inv;
                y[i] = sign_bit(m.out_signs, i) ? -v : v;
            }
        }
    }
}

} // namespace detail
#endif // EMBER_FITQ_HOST_X86

// had_b on every consecutive block of b of v[0..n): unscaled butterflies for strides
// 1, 2, ..., b/2, then one multiply by fl32(1/sqrt(b)).
inline void had_blocks(float* v, uint32_t n, uint32_t b) {
    if (b <= 1) return;
#ifdef EMBER_FITQ_HOST_X86
    const auto& feat = detail::host_simd_feat();
    if (feat.avx512 && (n & 15u) == 0u) {
        detail::had_blocks_avx512(v, v, n, b, nullptr, nullptr);
        return;
    }
    if (feat.avx2 && (n & 7u) == 0u) {
        detail::had_blocks_avx2(v, v, n, b, nullptr, nullptr);
        return;
    }
#endif
    for (uint32_t s = 1; s < b; s <<= 1) {
        for (uint32_t base = 0; base < n; base += 2 * s) {
            for (uint32_t i = base; i < base + s; ++i) {
                const float a = v[i], c = v[i + s];
                v[i] = a + c;
                v[i + s] = a - c;
            }
        }
    }
    const float inv = inv_sqrt_pow2(b);
    for (uint32_t i = 0; i < n; ++i) v[i] = v[i] * inv;
}

// R(x) = had_b(sigma (.) x)   (in place)
inline void rotate(float* v, uint32_t n, const uint32_t* signs, uint32_t b) {
    if (b <= 1) return;
#ifdef EMBER_FITQ_HOST_X86
    const auto& feat = detail::host_simd_feat();
    if (feat.avx512 && (n & 15u) == 0u) {
        detail::had_blocks_avx512(v, v, n, b, signs, nullptr);
        return;
    }
    if (feat.avx2 && (n & 7u) == 0u) {
        detail::had_blocks_avx2(v, v, n, b, signs, nullptr);
        return;
    }
#endif
    for (uint32_t i = 0; i < n; ++i) {
        if (sign_bit(signs, i)) v[i] = -v[i];
    }
    had_blocks(v, n, b);
}

// R^-1(y) = sigma (.) had_b(y)   (in place)
inline void unrotate(float* v, uint32_t n, const uint32_t* signs, uint32_t b) {
    if (b <= 1) return;
#ifdef EMBER_FITQ_HOST_X86
    const auto& feat = detail::host_simd_feat();
    if (feat.avx512 && (n & 15u) == 0u) {
        detail::had_blocks_avx512(v, v, n, b, nullptr, signs);
        return;
    }
    if (feat.avx2 && (n & 7u) == 0u) {
        detail::had_blocks_avx2(v, v, n, b, nullptr, signs);
        return;
    }
#endif
    had_blocks(v, n, b);
    for (uint32_t i = 0; i < n; ++i) {
        if (sign_bit(signs, i)) v[i] = -v[i];
    }
}

// §9.2 step 2 on an already rotated vector: a_j = clamp(RNE(x~_j * fl32(127/amax)), -127, 127)
inline A8Stats quantize_a8(const float* xt, uint32_t K, int8_t* q) {
#ifdef EMBER_FITQ_HOST_X86
    const auto& feat = detail::host_simd_feat();
    if (feat.avx512 && K >= 16u) return detail::quantize_a8_avx512(xt, K, q);
    if (feat.avx2 && K >= 8u) return detail::quantize_a8_avx2(xt, K, q);
#endif
    float amax = 0.0f;
    for (uint32_t j = 0; j < K; ++j) amax = std::fmax(amax, std::fabs(xt[j]));
    amax = std::fmax(amax, 1e-8f);
    const float s = 127.0f / amax;
    A8Stats st;
    st.amax127 = amax / 127.0f;
    int32_t sum = 0;
    for (uint32_t j = 0; j < K; ++j) {
        float r = std::rint(xt[j] * s);
        r = std::fmin(std::fmax(r, -127.0f), 127.0f);
        q[j] = int8_t(r);
        sum += int32_t(q[j]);
    }
    st.sum = sum;
    return st;
}

// R_in then A8. `xt` receives R_in(x) (may alias x).
inline A8Stats rotate_quantize(const float* x, uint32_t K, const uint32_t* signs, uint32_t rot,
                               float* xt, int8_t* q) {
#ifdef EMBER_FITQ_HOST_X86
    const auto& feat = detail::host_simd_feat();
    if (rot > 1u) {
        if (feat.avx512 && (K & 15u) == 0u) {
            detail::had_blocks_avx512(x, xt, K, rot, signs, nullptr);
            return detail::quantize_a8_avx512(xt, K, q);
        }
        if (feat.avx2 && (K & 7u) == 0u) {
            detail::had_blocks_avx2(x, xt, K, rot, signs, nullptr);
            return detail::quantize_a8_avx2(xt, K, q);
        }
    }
#endif
    if (xt != x) std::memcpy(xt, x, size_t(K) * sizeof(float));
    rotate(xt, K, signs, rot);
    return quantize_a8(xt, K, q);
}

// ---------------------------------------------------------------------------
// Matrix view + reference A8 GEMV (the oracle for GPU and every CPU ISA tier)
// ---------------------------------------------------------------------------

inline uint64_t matrix_data_bytes(const MatrixView& m) {
    if (m.code == kPlain8) return uint64_t(m.N) * m.K;
    return uint64_t(m.N / 16) * (m.K / 16) * kCodes[m.code].W * 4u;
}

// acc[r] = sum_j a[j] * q[r][j] for every row (int32, exact). Scalar oracle.
inline void ref_accumulate(const MatrixView& m, const int8_t* a, int32_t* acc) {
    const uint32_t nt = m.K / 16;
    if (m.code == kPlain8) {
        const uint8_t* u = static_cast<const uint8_t*>(m.data);
        for (uint32_t r = 0; r < m.N; ++r) {
            int32_t s = 0;
            const uint8_t* row = u + uint64_t(r) * m.K;
            for (uint32_t j = 0; j < m.K; ++j) s += int32_t(row[j]) * int32_t(a[j]);
            acc[r] = s;
        }
        return;
    }
    const uint32_t W = kCodes[m.code].W;
    const uint32_t* st = static_cast<const uint32_t*>(m.data);
    uint8_t q[256];
    for (uint32_t ti = 0; ti < m.N / 16; ++ti) {
        int32_t racc[16] = {};
        for (uint32_t tj = 0; tj < nt; ++tj) {
            decode_ring(m.code, st + (uint64_t(ti) * nt + tj) * W, 256, q);
            for (uint32_t r = 0; r < 16; ++r) {
                for (uint32_t c = 0; c < 16; ++c) {
                    racc[r] += int32_t(q[16 * r + c]) * int32_t(a[16 * tj + c]);
                }
            }
        }
        for (uint32_t r = 0; r < 16; ++r) acc[16 * ti + r] = racc[r];
    }
}

// y[r] = R_out^-1(epilogue(acc))  (the shared fp32 tail of every implementation)
inline void finish_rows(const MatrixView& m, const int32_t* acc, const A8Stats& st, float* y) {
#ifdef EMBER_FITQ_HOST_X86
    const auto& feat = detail::host_simd_feat();
    if (feat.avx512 && m.N >= 16u) {
        detail::finish_rows_avx512(m, acc, st, y);
        return;
    }
    if (feat.avx2_f16c && m.N >= 8u) {
        detail::finish_rows_avx2(m, acc, st, y);
        return;
    }
#endif
    const int32_t c256 = code_c256(m.code);
    const float unit = m.code == kPlain8 ? 1.0f : m.unit;
    for (uint32_t r = 0; r < m.N; ++r) {
        y[r] = epilogue(acc[r], st.sum, c256, st.amax127, unit, f16_to_f32(m.s_row[r]));
    }
    unrotate(y, m.N, m.out_signs, m.rot_out);
}

inline void ref_gemv_a8(const MatrixView& m, const int8_t* a, const A8Stats& st, float* y) {
    std::vector<int32_t> acc(m.N);
    ref_accumulate(m, a, acc.data());
    finish_rows(m, acc.data(), st, y);
}

// ---------------------------------------------------------------------------
// Tables (§5.3, §5.6) and exact tensors (§5.4)
// ---------------------------------------------------------------------------
inline void decode_int8row_row(const uint8_t* u8, const uint16_t* scale, uint32_t d, uint64_t r,
                               float* out) {
    const float s = f16_to_f32(scale[r]);
    const uint8_t* row = u8 + r * d;
    for (uint32_t c = 0; c < d; ++c) out[c] = s * float(int32_t(row[c]) - 128);
}

// Words per packedrow row: S = floor(d/256) * W + w_t.
inline uint32_t packedrow_stride_words(int code, uint32_t d) {
    const uint32_t tail = d % 256u;
    return (d / 256u) * kCodes[code].W + (tail ? ring_words(code, tail) : 0u);
}

// Decodes row r. Returns false (and writes nothing useful) when a tail pad bit is set.
inline bool decode_packedrow_row(int code, const uint32_t* streams, const uint16_t* scale,
                                 float unit, uint32_t d, uint64_t r, float* out) {
    const uint32_t S = packedrow_stride_words(code, d);
    const uint32_t* row = streams + r * S;
    const float srow = f16_to_f32(scale[r]);
    const float c = float(double(code_c256(code)) / 256.0);
    uint8_t q[256];
    uint32_t col = 0;
    const uint32_t full = d / 256u;
    for (uint32_t p = 0; p < full; ++p) {
        decode_ring(code, row + p * kCodes[code].W, 256, q);
        for (uint32_t k = 0; k < 256; ++k) out[col++] = ((float(q[k]) - c) * unit) * srow;
    }
    const uint32_t tail = d % 256u;
    if (tail) {
        const uint32_t* tw = row + full * kCodes[code].W;
        if (check_pad_bits(code, tw, tail) != 0) return false;
        decode_ring(code, tw, tail, q);
        for (uint32_t k = 0; k < tail; ++k) out[col++] = ((float(q[k]) - c) * unit) * srow;
    }
    return true;
}

// Item size of a FITQ exact dtype (0 = unknown).
uint32_t exact_item_size(const std::string& dtype);
// Element `i` of an exact tensor as fp32 (RNE). Throws on unknown dtype.
float exact_to_f32(const std::string& dtype, const uint8_t* data, uint64_t i);
// I64 elements (table_const).
std::vector<int64_t> exact_i64(const std::string& dtype, const uint8_t* data, uint64_t n);

// §7.4 original-basis weight of a packed/plain8 matrix, computed from W~ (fp32) in fp64:
// W = diag(sigma_out) had_out W~ had_in diag(sigma_in), rounded once to fp32. [N][K].
std::vector<float> original_basis(const MatrixView& m);
// Same, from rotated-basis weights W~ (fp32, [N][K]) given directly.
std::vector<float> original_basis_from_rotated(const std::vector<float>& wt, uint32_t N, uint32_t K,
                                               const uint32_t* in_signs, uint32_t rot_in,
                                               const uint32_t* out_signs, uint32_t rot_out);
// Rotated-basis weights W~ (fp32) [N][K].
std::vector<float> rotated_basis(const MatrixView& m);

// ---------------------------------------------------------------------------
// Container
// ---------------------------------------------------------------------------
enum class Kind : uint8_t { Packed, Plain8, Int8Row, PackedRow, Exact, Signs, Unknown };
const char* kind_name(Kind k);

struct Part {
    std::string name;
    uint64_t    offset = 0;   // from the payload start
    uint64_t    nbytes = 0;
};

struct Record {
    std::string  name;
    Kind         kind = Kind::Unknown;
    std::string  kind_str;
    std::string  role;
    int64_t      layer = -1;
    std::vector<uint64_t> shape;
    std::vector<Part>     parts;      // sorted by part name
    // packed / packedrow
    int          code = -1;
    float        unit = 1.0f;
    std::string  effort;
    // packed / plain8
    uint32_t     rot_in = 1, rot_out = 1;
    std::string  sign_in;             // empty == null
    // exact
    std::string  dtype;
    // signs
    uint64_t     n = 0;
    uint32_t     block = 1;
    // unknown records (kept, checked for layout + sha256, never used)
    std::string  unknown_reason;

    const Part* part(const std::string& pname) const;
};

struct OpenOptions {
    bool verify_payload_sha256 = false; // every tensor_sha256 (reads the whole payload)
    bool verify_gaps = false;           // zero gap bytes between parts (opt-in / EMBER_FITQ_VERIFY=1)
    bool verify_values = false;         // s_row/scale finite non-zero, unused sign bits, BOOL bytes
    bool allow_partial = false;         // accept meta.partial != null (unit tests / layer cuts)
    bool verify_source_files = true;    // sha256 of the listed sidecars this reader uses
    unsigned threads = 8;               // payload verification threads (<= 8)
    // Sidecars this reader uses (checked when listed in meta.source_files).
    std::vector<std::string> used_source_files = {"config.json", "tokenizer.json",
                                                  "tokenizer_config.json", "chat_template.jinja",
                                                  "tiktoken.model"};
};

class FitqFile {
public:
    // `path`: a .fitq file or a folder holding exactly one *.fitq. Throws
    // std::runtime_error("fitq: <path>: <field>: <reason>") on every §11.1 refusal.
    static std::unique_ptr<FitqFile> open(const std::string& path, const OpenOptions& opt = {});
    ~FitqFile();
    FitqFile(const FitqFile&) = delete;
    FitqFile& operator=(const FitqFile&) = delete;

    const std::string& path() const { return path_; }          // the .fitq file
    const std::string& model_dir() const { return dir_; }
    uint64_t file_size() const { return size_; }
    uint64_t payload_offset() const { return 16 + header_len_; }
    const std::string& header_text() const { return text_; }   // JSON without padding
    const mjson::Value& header() const { return *root_; }
    const mjson::Value& meta() const { return *meta_; }
    const std::string& weights_sha256() const { return weights_sha256_; }
    const std::string& signature() const { return signature_; }

    // meta.names
    const std::string& name_layers() const { return names_[0]; }
    const std::string& name_experts() const { return names_[1]; }
    const std::string& name_embedding() const { return names_[2]; }
    const std::string& name_head() const { return names_[3]; }

    const std::vector<Record>& records() const { return records_; }
    const Record* find(const std::string& name) const;
    // Throws naming the record unless it exists and is known.
    const Record& require(const std::string& name) const;
    // Records skipped as unknown: (name, reason).
    std::vector<std::pair<std::string, std::string>> skipped() const;

    const uint8_t* part_data(const Record& r, const std::string& part, uint64_t* nbytes = nullptr) const;
    uint64_t part_file_offset(const Record& r, const std::string& part) const;

    // §4.2.1 tensor_sha256 + zero gaps across the whole payload (open() runs it when
    // OpenOptions::verify_payload_sha256). Throws naming the first bad record.
    void verify_payload(unsigned threads = 8) const;

    // Matrix view of a packed / plain8 record (sign_in resolved). Throws otherwise.
    MatrixView matrix(const std::string& name) const;

private:
    FitqFile() = default;
    void parse_and_check(const OpenOptions& opt);
    void check_values(const Record& r) const;
    [[noreturn]] void refuse(const std::string& field, const std::string& why) const;

    std::string path_, dir_;
    int         fd_ = -1;
    uint8_t*    map_ = nullptr;
    uint64_t    size_ = 0;
    uint64_t    header_len_ = 0;
    std::string text_;
    std::unique_ptr<mjson::Value> root_;
    const mjson::Value* meta_ = nullptr;
    std::string weights_sha256_, signature_;
    std::string names_[4];
    std::vector<Record> records_;
    std::unordered_map<std::string, size_t> index_;
};

// ---------------------------------------------------------------------------
// FITQ -> Ember canonical names (docs/FITQ_PLAN.md §1.3)
// ---------------------------------------------------------------------------
// Returns the canonical name for a FITQ record name, or the input unchanged when no rule
// applies (vision tower, MTP records, unknown models).
std::string canonical_name(const std::string& fitq_name, const std::string& layers_prefix,
                           const std::string& experts_module, const std::string& embedding_name,
                           const std::string& head_name);

class FitqWeightSource final : public WeightSource {
public:
    explicit FitqWeightSource(std::unique_ptr<FitqFile> f);

    ContainerKind kind() const override { return ContainerKind::Fitq; }
    const std::string& path() const override { return file_->path(); }
    std::string model_dir() const override { return file_->model_dir(); }
    bool norm_needs_plus_one() const override { return true; }
    bool gdn_v_grouped() const override { return true; }
    bool ssm_a_is_alog() const override { return true; }

    ModelSpec build_model_spec() const override;
    const std::vector<TensorDesc>& tensors() const override { return descs_; }
    const TensorDesc* find_tensor(const std::string& canonical) const override;
    WeightView tensor_view(const std::string& canonical) const override;
    const uint32_t* find_signs(const std::string& sign_name, uint32_t* out_n = nullptr,
                               uint16_t* out_block = nullptr) const override;
    std::vector<WeightView> ngram_table_shards() const override;
    Tokenizer load_tokenizer() const override;
    ChatTemplate detect_chat_template() const override;
    uint64_t weights_fingerprint() const override;

    const FitqFile& file() const { return *file_; }
    const Record& record_of(const std::string& canonical) const;

private:
    std::unique_ptr<FitqFile> file_;
    std::vector<TensorDesc> descs_;
    std::unordered_map<std::string, size_t> by_canonical_;
};

std::unique_ptr<FitqWeightSource> open_fitq_weight_source(const std::string& path,
                                                          const OpenOptions& opt = {});

// ModelSpec from an HF config object (meta.model.config; text_config when nested) plus
// the table_const hash constants (empty vectors when the model has no n-gram table).
ModelSpec model_spec_from_hf_config(const mjson::Value& config, uint32_t vocab_rows,
                                    const std::vector<int64_t>& layer_multipliers,
                                    const std::vector<int64_t>& head_offsets,
                                    const std::vector<int64_t>& head_vocab_sizes,
                                    uint32_t n_mtp_layers);

} // namespace ember::fitq

#endif // EMBER_FITQ_DEVICE_ONLY
