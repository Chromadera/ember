// ember — FITQ v1.0 device core (header-only; included by kernels_fitq_*.hip).
//
//   * dev_tile_step<C>: SWAR value word of step t of one 16x16 tile, all seven trellis codes
//     (window = one 64-bit funnel shift; the t5 fine word is branchless so lanes with
//     different step phases never diverge). Bit-identical to fitq::decode_ring for tiles.
//   * rows_block<C, MAXM>: RB = max(16, rot_out) rows x M tokens of W~ . a in a 256-thread
//     workgroup: 8 waves = (RB/16 tile rows) x (8 / (RB/16) K splits); lane (r = lane/2,
//     h = lane%2) owns tile row r, steps 4r+2h, 4r+2h+1 (8 columns) of every tile it visits;
//     __builtin_amdgcn_sudot4(u8 q, i8 a) accumulates in int32 (exact, order-free); the
//     split partials are summed in LDS in a fixed order; §9.3 epilogue (int64 256*acc);
//     fused R_out^-1: add-only butterflies (ascending stride) + fl32(1/sqrt b) + sigma_out.
//   * rotate_quant_row: R_in + §9.2 A8 of one vector through LDS blocks of <= 4096.
//
// The arithmetic mirrors include/ember/fitq.h (ref_gemv_a8, rotate_quantize) operation by
// operation, so results are bit-identical to the CPU reference.
#pragma once

#define EMBER_FITQ_DEVICE_ONLY
#include "ember/fitq.h"
#include "ember/kernels_fitq.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#define EMBER_FITQ_LAUNCH(kern, grid, block, smem, stream, ...)                                   \
    do {                                                                                         \
        kern<<<(grid), (block), (smem), (stream)>>>(__VA_ARGS__);                                \
        const hipError_t e_ = hipGetLastError();                                                 \
        if (e_ != hipSuccess) {                                                                  \
            throw std::runtime_error(std::string("HIP launch error at ") + __FILE__ + ":" +      \
                                     std::to_string(__LINE__) + ": " #kern ": " +                \
                                     hipGetErrorString(e_));                                     \
        }                                                                                        \
    } while (0)

namespace ember::fitqdev {

using namespace ::ember::fitq;

constexpr uint32_t kThreads = 256; // 8 wave32s
constexpr uint32_t kWaves = kThreads / 32;
constexpr uint32_t kMaxRotIn = 4096;
constexpr uint32_t kMaxRotOut = 128;

__device__ __forceinline__ int sudot4_u8i8(uint32_t q_u8x4, int a_i8x4, int acc) {
    return __builtin_amdgcn_sudot4(/*a_signed=*/false, int(q_u8x4), /*b_signed=*/true, a_i8x4, acc,
                                   /*clamp=*/false);
}

// t5 fine word without a per-lane switch (s = t & 7 differs across the lanes of a wave).
__device__ __forceinline__ uint32_t fine_f3(const uint32_t* wf, uint32_t t) {
    const uint32_t* u = wf + 3u * (t >> 3);
    const uint32_t s = t & 7u;
    const uint32_t u0 = u[0], u1 = u[1], u2 = u[2];
    const uint32_t pick = (s >> 1) == 0u ? u0 : ((s >> 1) == 1u ? u1 : u2);
    const uint32_t lo = (pick >> (3u * (s & 1u))) & 0x07070707u;
    const uint32_t s6 = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
    const uint32_t s7 = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
    return s < 6u ? lo : (s == 6u ? s6 : s7);
}

template <int C>
__device__ __forceinline__ uint32_t dev_tile_step(const uint32_t* __restrict__ w, uint32_t t) {
    using K = CodeT<C>;
    constexpr uint32_t kStepBits = uint32_t(K::kKsC);
    constexpr uint32_t kWords = uint32_t(K::kSplit ? K::kWc : K::kW);
    constexpr uint32_t kB = 32u * kWords;
    const uint32_t e = (t + 1u) * kStepBits;
    const uint32_t start = (e + kB - 32u) % kB;
    const uint32_t sw = start >> 5, sh = start & 31u;
    const uint32_t x32 = window32(w[sw], w[(sw + 1u) % kWords], sh);
    if constexpr (!K::kSplit) {
        return word_syav(x32, t);
    } else {
        uint32_t x = x32;
        if constexpr (K::kL < 32) x &= ((1u << K::kL) - 1u);
        const uint32_t c = K::kQ2 ? coarse_q2(x, t) : coarse_q3(x, t);
        const uint32_t* wf = w + K::kWc;
        uint32_t fv;
        if constexpr (K::kF == 3) {
            fv = fine_f3(wf, t);
        } else if constexpr (K::kF == 2) {
            fv = (wf[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
        } else {
            fv = (wf[t >> 1] >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
        }
        return K::kSc * c + K::kDelta * fv;
    }
}

// Split wave-cooperative trellis tile load (global -> VGPRs) and decode (shuffle -> u8x4 pair)
// so double-buffered GEMM loops can prefetch raw words before WMMA and decode after WMMA.
template <int C> struct TileRaw {
    uint32_t r0;
    uint32_t r1;
};

template <int C>
__device__ __forceinline__ TileRaw<C> dev_tile_load_raw(const uint32_t* __restrict__ tile,
                                                        uint32_t lane) {
    using K = CodeT<C>;
    constexpr uint32_t kW = uint32_t(K::kW);
    constexpr uint32_t kWords = uint32_t(K::kSplit ? K::kWc : K::kW);
    TileRaw<C> raw{0u, 0u};
    if constexpr (kW <= 32u) {
        if (lane < kW) raw.r0 = tile[lane];
    } else {
        // t5 (Wc=16, Wf=24) and t6 (Wc=16, Wf=32)
        constexpr uint32_t kWf = kW - kWords;
        if (lane < kWords) raw.r0 = tile[lane];
        if (lane < kWf) raw.r1 = tile[kWords + lane];
    }
    return raw;
}

template <int C>
__device__ __forceinline__ void dev_tile_decode_raw(const TileRaw<C>& raw, uint32_t lane,
                                                    uint32_t& q0, uint32_t& q1) {
    using K = CodeT<C>;
    constexpr uint32_t kWords = uint32_t(K::kSplit ? K::kWc : K::kW);
    constexpr uint32_t kStepBits = uint32_t(K::kKsC);
    constexpr uint32_t kB = 32u * kWords;
    const uint32_t t0 = lane << 1;
    const uint32_t t1 = t0 + 1u;
    const uint32_t r0 = raw.r0;
    const uint32_t r1 = raw.r1;

    uint32_t x0, x1;
    if constexpr (kStepBits == 8u && kWords == 16u) {
        // t2, t4, t5, t6: both t0 and t1 read from the same 2 coarse words w[sw0], w[(sw0+1)&15].
        const uint32_t sw0 = ((t0 + 61u) >> 2) & 15u;
        const uint32_t w0 = uint32_t(__shfl(int(r0), int(sw0), 32));
        const uint32_t w1 = uint32_t(__shfl(int(r0), int((sw0 + 1u) & 15u), 32));
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
        x0 = __builtin_amdgcn_alignbit(w0, w1, (lane & 1u) ? 8u : 24u);
        x1 = (lane & 1u) ? w1 : __builtin_amdgcn_alignbit(w0, w1, 16u);
#else
        const uint32_t sh0 = (lane & 1u) ? 24u : 8u;
        x0 = window32(w0, w1, sh0);
        x1 = (lane & 1u) ? w1 : window32(w0, w1, 16u);
#endif
    } else {
        // t2p5, t3, t3p5 (all have kW <= 28; e in [6, kB], so modulo reduces to a single compare).
        const uint32_t e0 = (t0 + 1u) * kStepBits;
        const uint32_t s0 = (e0 >= 32u) ? (e0 - 32u) : (e0 + kB - 32u);
        const uint32_t sw0 = s0 >> 5, sh0 = s0 & 31u;
        const uint32_t sw0_next = (sw0 + 1u == kWords) ? 0u : (sw0 + 1u);
        const uint32_t a0 = uint32_t(__shfl(int(r0), int(sw0), 32));
        const uint32_t a1 = uint32_t(__shfl(int(r0), int(sw0_next), 32));
        x0 = window32(a0, a1, sh0);

        const uint32_t e1 = (t1 + 1u) * kStepBits;
        const uint32_t s1 = (e1 >= 32u) ? (e1 - 32u) : (e1 + kB - 32u);
        const uint32_t sw1 = s1 >> 5, sh1 = s1 & 31u;
        const uint32_t sw1_next = (sw1 + 1u == kWords) ? 0u : (sw1 + 1u);
        const uint32_t b0 = uint32_t(__shfl(int(r0), int(sw1), 32));
        const uint32_t b1 = uint32_t(__shfl(int(r0), int(sw1_next), 32));
        x1 = window32(b0, b1, sh1);
    }

    const uint32_t odd_lane = lane & 1u;
    if constexpr (!K::kSplit) {
        q0 = word_syav_k(x0, syav_k_even(odd_lane));
        q1 = word_syav_k(x1, syav_k_odd(odd_lane));
    } else {
        if constexpr (K::kL < 32) {
            constexpr uint32_t kMask = (1u << K::kL) - 1u;
            x0 &= kMask;
            x1 &= kMask;
        }
        const uint32_t k0e = split_k0_even(odd_lane);
        const uint32_t k0o = split_k0_odd(odd_lane);
        uint32_t c0, c1;
        if constexpr (K::kQ2) {
            c0 = coarse_q2_k(x0, k0e);
            c1 = coarse_q2_k(x1, k0o);
        } else {
            c0 = coarse_q3_k(x0, k0e, split_k1_even(odd_lane));
            c1 = coarse_q3_k(x1, k0o, split_k1_odd(odd_lane));
        }
        uint32_t fv0, fv1;
        if constexpr (K::kF == 4) {
            // t6: wf[t0>>1] == wf[t1>>1] == wf[lane] == r1 (zero shuffles!)
            fv0 = r1 & 0x0F0F0F0Fu;
            fv1 = (r1 >> 4) & 0x0F0F0F0Fu;
        } else if constexpr (K::kF == 2) {
            // t3p5, t4: t0>>2 == t1>>2 == lane>>1, kW <= 32 so fine lives in r0[kWords..]
            const uint32_t fw = uint32_t(__shfl(int(r0), int(kWords + (lane >> 1)), 32));
            const uint32_t shf = odd_lane ? 4u : 0u;
            fv0 = (fw >> shf) & 0x03030303u;
            fv1 = (fw >> (shf + 2u)) & 0x03030303u;
        } else {
            // t5 (kF == 3): t0>>3 == t1>>3 == lane>>2, fine lives in r1[0..23]
            const uint32_t grp = lane >> 2;
            const uint32_t base = grp + (grp << 1);
            const uint32_t u0 = uint32_t(__shfl(int(r1), int(base + 0u), 32));
            const uint32_t u1 = uint32_t(__shfl(int(r1), int(base + 1u), 32));
            const uint32_t u2 = uint32_t(__shfl(int(r1), int(base + 2u), 32));
            const uint32_t p = lane & 3u;
            const uint32_t pick = (p == 0u) ? u0 : ((p == 1u) ? u1 : u2);
            const uint32_t s6 = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            const uint32_t s7 = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            fv0 = (p < 3u) ? (pick & 0x07070707u) : s6;
            fv1 = (p < 3u) ? ((pick >> 3) & 0x07070707u) : s7;
        }
        if constexpr (K::kSc == 1u && K::kDelta == 4u) {
            q0 = c0 + (fv0 << 2);
            q1 = c1 + (fv1 << 2);
        } else if constexpr (K::kSc == 4u && K::kDelta == 7u) {
            q0 = (c0 << 2) + ((fv0 << 3) - fv0);
            q1 = (c1 << 2) + ((fv1 << 3) - fv1);
        } else if constexpr (K::kSc == 4u && K::kDelta == 3u) {
            q0 = (c0 << 2) + fv0 + (fv0 << 1);
            q1 = (c1 << 2) + fv1 + (fv1 << 1);
        } else {
            q0 = K::kSc * c0 + K::kDelta * fv0;
            q1 = K::kSc * c1 + K::kDelta * fv1;
        }
    }
}

// Wave-cooperative decode of one 16x16 trellis tile: all 32 lanes of a wave32 load the
// W <= 48 stream words once (1-2 coalesced global_load_b32), exchange via __shfl (zero LDS,
// zero barriers), and return (q0, q1) for steps t0 = 2*lane and t1 = 2*lane + 1.
// Bit-identical to calling dev_tile_step<C>(tile, 2*lane) and dev_tile_step<C>(tile, 2*lane+1).
template <int C>
__device__ __forceinline__ void dev_tile_decode_pair(const uint32_t* __restrict__ tile, uint32_t lane,
                                                     uint32_t& q0, uint32_t& q1) {
    const TileRaw<C> raw = dev_tile_load_raw<C>(tile, lane);
    dev_tile_decode_raw<C>(raw, lane, q0, q1);
}

// ---------------------------------------------------------------------------
// Workgroup reductions (deterministic: fixed shuffle pattern + fixed LDS order)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float wg_max(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
    const uint32_t tid = threadIdx.x;
    __syncthreads();
    if ((tid & 31u) == 0) red[tid >> 5] = v;
    __syncthreads();
    float r = red[0];
    for (uint32_t k = 1; k < kWaves; ++k) r = fmaxf(r, red[k]);
    return r;
}

__device__ __forceinline__ int32_t wg_sum_i32(int32_t v, int32_t* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    const uint32_t tid = threadIdx.x;
    __syncthreads();
    if ((tid & 31u) == 0) red[tid >> 5] = v;
    __syncthreads();
    int32_t r = 0;
    for (uint32_t k = 0; k < kWaves; ++k) r += red[k];
    return r;
}

// Wave32 in-register unscaled Walsh-Hadamard on one block of 128 floats (or sub-blocks of
// b <= 128). Lane L holds (v0, v1, v2, v3) = row[L + 0, L + 32, L + 64, L + 96].
// Ascending strides s = 1, 2, 4, 8, 16 (__shfl_xor), 32, 64 (in-register): bit-identical
// to fitq::had_blocks with ZERO LDS traffic and ZERO __syncthreads().
__device__ __forceinline__ void wave_had_128(float& v0, float& v1, float& v2, float& v3,
                                             uint32_t lane, uint32_t b) {
    auto shfl_bf = [&](float& v, uint32_t s) {
        const float peer = __shfl_xor(v, int(s), 32);
        v = (lane & s) ? (peer - v) : (v + peer);
    };
    if (b >= 2u) { shfl_bf(v0, 1u); shfl_bf(v1, 1u); shfl_bf(v2, 1u); shfl_bf(v3, 1u); }
    if (b >= 4u) { shfl_bf(v0, 2u); shfl_bf(v1, 2u); shfl_bf(v2, 2u); shfl_bf(v3, 2u); }
    if (b >= 8u) { shfl_bf(v0, 4u); shfl_bf(v1, 4u); shfl_bf(v2, 4u); shfl_bf(v3, 4u); }
    if (b >= 16u) { shfl_bf(v0, 8u); shfl_bf(v1, 8u); shfl_bf(v2, 8u); shfl_bf(v3, 8u); }
    if (b >= 32u) { shfl_bf(v0, 16u); shfl_bf(v1, 16u); shfl_bf(v2, 16u); shfl_bf(v3, 16u); }
    if (b >= 64u) {
        float a = v0, c = v1; v0 = a + c; v1 = a - c;
        a = v2; c = v3; v2 = a + c; v3 = a - c;
    }
    if (b >= 128u) {
        float a = v0, c = v2; v0 = a + c; v2 = a - c;
        a = v1; c = v3; v1 = a + c; v3 = a - c;
    }
}

// In-place unscaled Walsh-Hadamard on every block of b of lds[0..n) for `nvec` vectors laid
// out back to back (vector stride n). Ascending strides, add-only: bit-identical to
// fitq::had_blocks before its final scale. Ends with a barrier.
__device__ __forceinline__ void lds_butterflies(float* lds, uint32_t n, uint32_t nvec, uint32_t b) {
    uint32_t s_start = 1u;
    if ((n & 127u) == 0u && b >= 2u) {
        const uint32_t wave = threadIdx.x >> 5;
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t n_blocks128 = (nvec * n) >> 7;
        const uint32_t b_wave = (b < 128u) ? b : 128u;
        for (uint32_t blk = wave; blk < n_blocks128; blk += kWaves) {
            float* p = lds + (blk << 7);
            float v0 = p[lane + 0u];
            float v1 = p[lane + 32u];
            float v2 = p[lane + 64u];
            float v3 = p[lane + 96u];
            wave_had_128(v0, v1, v2, v3, lane, b_wave);
            p[lane + 0u] = v0;
            p[lane + 32u] = v1;
            p[lane + 64u] = v2;
            p[lane + 96u] = v3;
        }
        __syncthreads();
        s_start = 128u;
    }
    const uint32_t half = n >> 1;
    const bool half_pow2 = (half & (half - 1u)) == 0u;
    const uint32_t half_shift = half_pow2 ? uint32_t(__ffs(int(half)) - 1) : 0u;
    const uint32_t half_mask = half - 1u;
    for (uint32_t s = s_start; s < b; s <<= 1) {
        const uint32_t sm1 = s - 1u;
        const uint32_t nsm1 = ~sm1;
        if (nvec == 1u) {
            for (uint32_t idx = threadIdx.x; idx < half; idx += kThreads) {
                const uint32_t lo = ((idx & nsm1) << 1) | (idx & sm1);
                const float a = lds[lo], c = lds[lo + s];
                lds[lo] = a + c;
                lds[lo + s] = a - c;
            }
        } else if (half_pow2) {
            for (uint32_t idx = threadIdx.x; idx < nvec * half; idx += kThreads) {
                const uint32_t v = idx >> half_shift, p = idx & half_mask;
                const uint32_t lo = v * n + (((p & nsm1) << 1) | (p & sm1));
                const float a = lds[lo], c = lds[lo + s];
                lds[lo] = a + c;
                lds[lo + s] = a - c;
            }
        } else {
            for (uint32_t idx = threadIdx.x; idx < nvec * half; idx += kThreads) {
                const uint32_t v = idx / half, p = idx - v * half;
                const uint32_t lo = v * n + (((p & nsm1) << 1) | (p & sm1));
                const float a = lds[lo], c = lds[lo + s];
                lds[lo] = a + c;
                lds[lo + s] = a - c;
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ bool sign_of(const uint32_t* signs, uint32_t i) {
    return (signs[i >> 5] >> (i & 31u)) & 1u;
}

// R_in + A8 of one vector of K (one workgroup). x and xt may alias. lds: >= min(K, 4096) floats.
__device__ void rotate_quant_row(const float* x, uint32_t K, const uint32_t* signs, uint32_t rot, float* xt,
                                 int8_t* q, float* amax127_out, int32_t* sum_out, float* lds, float* fred,
                                 int32_t* ired) {
    const uint32_t tid = threadIdx.x;
    if (K <= kMaxRotIn) {
        // Stage entire rotated vector in LDS: 1x global write to xt, 0 global reads of xt.
        float m = 0.0f;
        if (rot <= 1u) {
            for (uint32_t i = tid; i < K; i += kThreads) {
                const float v = x[i];
                lds[i] = v;
                if (xt != x) xt[i] = v;
                m = fmaxf(m, fabsf(v));
            }
        } else {
            for (uint32_t i = tid; i < K; i += kThreads) {
                const float v = x[i];
                lds[i] = sign_of(signs, i) ? -v : v;
            }
            __syncthreads();
            lds_butterflies(lds, K, 1u, rot);
            const float inv = inv_sqrt_pow2(rot);
            for (uint32_t i = tid; i < K; i += kThreads) {
                const float v = lds[i] * inv;
                lds[i] = v;
                xt[i] = v;
                m = fmaxf(m, fabsf(v));
            }
        }
        float amax = wg_max(m, fred);
        amax = fmaxf(amax, 1e-8f);
        const float s = 127.0f / amax;
        int32_t sum = 0;
        for (uint32_t i = tid; i < K; i += kThreads) {
            float r = rintf(lds[i] * s);
            r = fminf(fmaxf(r, -127.0f), 127.0f);
            const int8_t qi = int8_t(r);
            q[i] = qi;
            sum += int32_t(qi);
        }
        const int32_t total = wg_sum_i32(sum, ired);
        if (tid == 0u) {
            *amax127_out = amax / 127.0f;
            *sum_out = total;
        }
        return;
    }

    float m = 0.0f;
    if (rot <= 1u) {
        for (uint32_t i = tid; i < K; i += kThreads) {
            const float v = x[i];
            if (xt != x) xt[i] = v;
            m = fmaxf(m, fabsf(v));
        }
        __syncthreads();
    } else {
        const float inv = inv_sqrt_pow2(rot);
        for (uint32_t base = 0; base < K; base += rot) {
            for (uint32_t i = tid; i < rot; i += kThreads) {
                const float v = x[base + i];
                lds[i] = sign_of(signs, base + i) ? -v : v;
            }
            __syncthreads();
            lds_butterflies(lds, rot, 1u, rot);
            for (uint32_t i = tid; i < rot; i += kThreads) {
                const float v = lds[i] * inv;
                xt[base + i] = v;
                m = fmaxf(m, fabsf(v));
            }
            __syncthreads();
        }
    }
    float amax = wg_max(m, fred);
    amax = fmaxf(amax, 1e-8f);
    const float s = 127.0f / amax;
    int32_t sum = 0;
    for (uint32_t i = tid; i < K; i += kThreads) {
        float r = rintf(xt[i] * s);
        r = fminf(fmaxf(r, -127.0f), 127.0f);
        const int8_t qi = int8_t(r);
        q[i] = qi;
        sum += int32_t(qi);
    }
    const int32_t total = wg_sum_i32(sum, ired);
    if (tid == 0u) {
        *amax127_out = amax / 127.0f;
        *sum_out = total;
    }
}

// ---------------------------------------------------------------------------
// rows_block: RB rows [row0, row0 + RB) of y~ = W~ . a for M <= MAXM tokens, then R_out^-1.
// On return (after a barrier) ly[m * RB + i] holds the final y of row row0 + i, token m.
// Shared memory: lpart >= 128 * MAXM int32, ly >= 128 * MAXM floats.
// ---------------------------------------------------------------------------
template <int C, int MAXM>
__device__ __forceinline__ void rows_block(const void* __restrict__ data, const uint16_t* __restrict__ s_row,
                                           const uint32_t* __restrict__ out_signs, float unit, uint32_t rot_out,
                                           const int8_t* __restrict__ aq, uint32_t lda,
                                           const float* __restrict__ amax127, const int32_t* __restrict__ asum,
                                           uint32_t M, uint32_t K, uint32_t row0, uint32_t RB, int32_t* lpart,
                                           float* ly) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5, lane = tid & 31u;
    const uint32_t TR = RB >> 4;            // tile rows per workgroup: 1, 2, 4, 8
    const uint32_t KS = kWaves / TR;        // K splits: 8, 4, 2, 1
    const uint32_t tr = wave % TR, ks = wave / TR;
    const uint32_t r = lane >> 1, h = lane & 1u;
    const uint32_t nt = K >> 4;

    if constexpr (C == kPlain8) {
        // Coalesced plain8: 2 rows per wave, 16 lanes per row x 8 bytes = 128 B/cache line.
        // Loop over 8 row pairs to cover the 16 rows of tile-row tr.
        const uint32_t r_sub = lane >> 4;   // 0..1
        const uint32_t c_lane = lane & 15u; // 0..15 (8-byte chunks = 128 B per iteration)
        const uint32_t k128 = K >> 7;       // number of 128-byte chunks
        const uint32_t k_rem = K & 127u;    // trailing bytes (multiple of 16)
        const uint32_t row_base = row0 + tr * 16u;
        for (uint32_t rp = 0; rp < 16u; rp += 2u) {
            const uint32_t rr_cur = rp + r_sub;
            const uint8_t* rowp = static_cast<const uint8_t*>(data) + uint64_t(row_base + rr_cur) * K;
            int32_t pacc[MAXM];
#pragma unroll
            for (int m = 0; m < MAXM; ++m) pacc[m] = 0;
            for (uint32_t jc = ks; jc < k128; jc += KS) {
                const uint32_t c0 = jc * 128u + c_lane * 8u;
                const uint2 qv = *reinterpret_cast<const uint2*>(rowp + c0);
#pragma unroll
                for (int m = 0; m < MAXM; ++m) {
                    if (uint32_t(m) < M) {
                        const int* ap = reinterpret_cast<const int*>(aq + uint64_t(m) * lda + c0);
                        pacc[m] = sudot4_u8i8(qv.x, ap[0], pacc[m]);
                        pacc[m] = sudot4_u8i8(qv.y, ap[1], pacc[m]);
                    }
                }
            }
            if (ks == 0u && c_lane * 8u < k_rem) {
                const uint32_t c0 = k128 * 128u + c_lane * 8u;
                const uint2 qv = *reinterpret_cast<const uint2*>(rowp + c0);
#pragma unroll
                for (int m = 0; m < MAXM; ++m) {
                    if (uint32_t(m) < M) {
                        const int* ap = reinterpret_cast<const int*>(aq + uint64_t(m) * lda + c0);
                        pacc[m] = sudot4_u8i8(qv.x, ap[0], pacc[m]);
                        pacc[m] = sudot4_u8i8(qv.y, ap[1], pacc[m]);
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MAXM; ++m) {
                pacc[m] += __shfl_xor(pacc[m], 8, 32);
                pacc[m] += __shfl_xor(pacc[m], 4, 32);
                pacc[m] += __shfl_xor(pacc[m], 2, 32);
                pacc[m] += __shfl_xor(pacc[m], 1, 32);
            }
            if (c_lane == 0u) {
#pragma unroll
                for (int m = 0; m < MAXM; ++m) {
                    if (uint32_t(m) < M) {
                        lpart[(ks * RB + tr * 16u + rr_cur) * uint32_t(MAXM) + uint32_t(m)] = pacc[m];
                    }
                }
            }
        }
    } else {
        int32_t acc[MAXM];
#pragma unroll
        for (int m = 0; m < MAXM; ++m) acc[m] = 0;
        constexpr uint32_t W = uint32_t(CodeT<C>::kW);
        const uint32_t ti = (row0 >> 4) + tr;
        const uint32_t* base = static_cast<const uint32_t*>(data) + uint64_t(ti) * nt * W;
        if (ks < nt) {
            uint32_t tj = ks;
            TileRaw<C> cur_raw = dev_tile_load_raw<C>(base + uint64_t(tj) * W, lane);
            int cur_a0 = 0, cur_a1 = 0;
            if constexpr (MAXM == 1) {
                const int* ap = reinterpret_cast<const int*>(aq + 16u * tj + 8u * h);
                cur_a0 = ap[0];
                cur_a1 = ap[1];
            }
            for (; tj + KS < nt; tj += KS) {
                const uint32_t nxt_tj = tj + KS;
                const TileRaw<C> nxt_raw = dev_tile_load_raw<C>(base + uint64_t(nxt_tj) * W, lane);
                int nxt_a0 = 0, nxt_a1 = 0;
                if constexpr (MAXM == 1) {
                    const int* ap = reinterpret_cast<const int*>(aq + 16u * nxt_tj + 8u * h);
                    nxt_a0 = ap[0];
                    nxt_a1 = ap[1];
                }
#ifdef __HIP_DEVICE_COMPILE__
                __builtin_amdgcn_sched_barrier(0);
#endif
                uint32_t q0, q1;
                dev_tile_decode_raw<C>(cur_raw, lane, q0, q1);
                if constexpr (MAXM == 1) {
                    acc[0] = sudot4_u8i8(q0, cur_a0, acc[0]);
                    acc[0] = sudot4_u8i8(q1, cur_a1, acc[0]);
                    cur_a0 = nxt_a0;
                    cur_a1 = nxt_a1;
                } else {
                    const uint32_t c0 = 16u * tj + 8u * h;
#pragma unroll
                    for (int m = 0; m < MAXM; ++m) {
                        if (uint32_t(m) < M) {
                            const int* ap = reinterpret_cast<const int*>(aq + uint64_t(m) * lda + c0);
                            acc[m] = sudot4_u8i8(q0, ap[0], acc[m]);
                            acc[m] = sudot4_u8i8(q1, ap[1], acc[m]);
                        }
                    }
                }
                cur_raw = nxt_raw;
            }
            {
                uint32_t q0, q1;
                dev_tile_decode_raw<C>(cur_raw, lane, q0, q1);
                if constexpr (MAXM == 1) {
                    acc[0] = sudot4_u8i8(q0, cur_a0, acc[0]);
                    acc[0] = sudot4_u8i8(q1, cur_a1, acc[0]);
                } else {
                    const uint32_t c0 = 16u * tj + 8u * h;
#pragma unroll
                    for (int m = 0; m < MAXM; ++m) {
                        if (uint32_t(m) < M) {
                            const int* ap = reinterpret_cast<const int*>(aq + uint64_t(m) * lda + c0);
                            acc[m] = sudot4_u8i8(q0, ap[0], acc[m]);
                            acc[m] = sudot4_u8i8(q1, ap[1], acc[m]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MAXM; ++m) acc[m] += __shfl_xor(acc[m], 1, 32);
        if (h == 0u) {
#pragma unroll
            for (int m = 0; m < MAXM; ++m) {
                if (uint32_t(m) < M) lpart[(ks * RB + tr * 16u + r) * uint32_t(MAXM) + uint32_t(m)] = acc[m];
            }
        }
    }
    __syncthreads();

    const int32_t c256 = CodeT<C>::kC256;
    const float u = C == kPlain8 ? 1.0f : unit;
    const uint32_t rb_mask = RB - 1u;
    const uint32_t rb_shift = uint32_t(__ffs(int(RB)) - 1);
    for (uint32_t idx = tid; idx < RB * M; idx += kThreads) {
        const uint32_t m = idx >> rb_shift, rr = idx & rb_mask;
        int32_t s = 0;
        for (uint32_t k = 0; k < KS; ++k) s += lpart[(k * RB + rr) * uint32_t(MAXM) + m];
        ly[m * RB + rr] = epilogue(s, asum[m], c256, amax127[m], u, f16_to_f32(s_row[row0 + rr]));
    }
    __syncthreads();
    if (rot_out > 1u) {
        lds_butterflies(ly, RB, M, rot_out);
        const float inv = inv_sqrt_pow2(rot_out);
        for (uint32_t idx = tid; idx < RB * M; idx += kThreads) {
            const uint32_t rr = idx & rb_mask;
            const float v = ly[idx] * inv;
            ly[idx] = sign_of(out_signs, row0 + rr) ? -v : v;
        }
        __syncthreads();
    }
}

inline void check_rot(uint32_t b, uint32_t n, uint32_t maxb, const char* what) {
    if (b == 0 || (b & (b - 1)) || n % b || b > maxb) {
        throw std::runtime_error(std::string(what) + ": block " + std::to_string(b) +
                                 " is not a power of two dividing " + std::to_string(n) + " and <= " +
                                 std::to_string(maxb));
    }
}

inline hipStream_t hs(rt::StreamHandle s) { return static_cast<hipStream_t>(s); }

} // namespace ember::fitqdev
