// ember — 2-bit Walsh-Hadamard screened LM head HIP kernels.
#include "ember/kernels_head_screen.h"

#include "ember/fitq.h"
#include "gemv_core.h"
#include "hip_common.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace ember::kern {

namespace {

constexpr uint32_t kHsMaxT = 8u;
constexpr uint32_t kHsBins = 512u;
constexpr uint32_t kHsSpan = 8192u;
constexpr float    kHsBinLo = -16.0f;
constexpr float    kHsBinW = 0.125f;
constexpr uint32_t kHsCap = 32768u;
constexpr float    kHsKeep = 8.0f;
constexpr float    kHsTrust = 6.0f;
constexpr float    kHsSentinel = -1.0e30f;
constexpr uint32_t kHsMaxH = 4096u;
constexpr uint32_t kHsExactBlocks = 512u;

struct HsColMeta {
    float scale;
    float sum_q;
    float norm;
    float pad;
};

struct alignas(64) HsWork {
    int8_t    x[kHsMaxT][kHsMaxH];
    HsColMeta col[kHsMaxT];
    uint32_t  hist[kHsMaxT][kHsBins];
    float     cut[kHsMaxT];
    float     need[kHsMaxT];
    uint32_t  good[kHsMaxT];
    uint32_t  count;
    uint32_t  done_blocks;
    uint32_t  pad[6];
    uint32_t  item[kHsCap];
};

__device__ __forceinline__ float hs_flip(uint32_t i) {
    uint32_t h = i * 0x9E3779B1u;
    h ^= h >> 15;
    h *= 0x85EBCA77u;
    h ^= h >> 13;
    return (h & 1u) ? -1.0f : 1.0f;
}

// Orthonormal Walsh-Hadamard transform of `a[0..H-1]` in blocks of `wht_block`
// (power of 2 dividing H >= 256; e.g. wht_block == H == 2048 for Qwen4-35B, or 256 for H=2560).
// Stages h = 1..16 run in Wave32 registers via __shfl_xor (zero LDS/barriers).
// Caller must populate a[t + nt*c] from thread t (true in k_hs_build_f32 and k_hs_x).
__device__ __forceinline__ void hs_wht(float* a, uint32_t H, uint32_t wht_block) {
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t nt = blockDim.x;
    const uint32_t n_blocks = H / wht_block;
    const uint32_t half_blk = wht_block >> 1;
    const uint32_t half_mask = half_blk - 1u;
    const uint32_t total_pairs = n_blocks * half_blk;

    for (uint32_t i = t; i < H; i += nt) {
        float val = a[i];
#pragma unroll
        for (uint32_t h = 1u; h < 32u; h <<= 1) {
            const float partner = __shfl_xor(val, int(h), 32);
            val = ((lane & h) == 0u) ? (val + partner) : (partner - val);
        }
        a[i] = val;
    }

    const float s = rsqrtf(float(wht_block));
    for (uint32_t h = 32u; h < wht_block; h <<= 1) {
        __syncthreads();
        const bool last_stage = ((h << 1) >= wht_block);
        for (uint32_t k = t; k < total_pairs; k += nt) {
            const uint32_t blk_off = (k & ~half_mask) << 1;
            const uint32_t local = k & half_mask;
            const uint32_t i = blk_off + (((local & ~(h - 1u)) << 1) | (local & (h - 1u)));
            const float u = a[i];
            const float v = a[i + h];
            if (last_stage) {
                a[i] = (u + v) * s;
                a[i + h] = (u - v) * s;
            } else {
                a[i] = u + v;
                a[i + h] = u - v;
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void hs_group_sum(float* v, uint32_t n) {
    __shared__ float part[2][256];
    const uint32_t t = threadIdx.x;
    for (uint32_t i = 0; i < n; ++i) part[i][t] = v[i];
    for (uint32_t h = 128u; h > 0u; h >>= 1) {
        __syncthreads();
        if (t < h) {
            for (uint32_t i = 0; i < n; ++i) part[i][t] += part[i][t + h];
        }
    }
    __syncthreads();
    for (uint32_t i = 0; i < n; ++i) v[i] = part[i][0];
    __syncthreads();
}

// ---------------------------------------------------------------------------
// 0. Build helpers: optional side-scale apply, FITQ plain8 decode, 2-bit pack
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
k_hs_apply_side_f32(float* __restrict__ w_f32, const float* __restrict__ side,
                    uint32_t side_bn, uint32_t first_row, uint32_t n_rows, uint32_t H) {
    const uint32_t lr = blockIdx.x;
    if (lr >= n_rows) return;
    const float sv = side[(first_row + lr) / side_bn];
    float* row = w_f32 + size_t(lr) * H;
    for (uint32_t i = threadIdx.x; i < H; i += 256u) {
        row[i] *= sv;
    }
}

__global__ void __launch_bounds__(256)
k_hs_dequant_fitq_plain8(const uint8_t* __restrict__ u8, const uint16_t* __restrict__ s_row,
                         float* __restrict__ out_f32, uint32_t first_row, uint32_t n_rows,
                         uint32_t H) {
    const uint32_t lr = blockIdx.x;
    if (lr >= n_rows) return;
    const uint32_t r = first_row + lr;
    const float s = ::ember::dev::f16b_to_f32(s_row[r]);
    const uint8_t* src = u8 + size_t(r) * H;
    float* dst = out_f32 + size_t(lr) * H;
    for (uint32_t i = threadIdx.x; i < H; i += 256u) {
        dst[i] = s * float(int32_t(src[i]) - 128);
    }
}

// Build 2-bit Lloyd-Max rotated codes from an FP32 row chunk [n_rows, H].
__global__ void __launch_bounds__(256)
k_hs_build_f32(const float* __restrict__ w_f32, uint32_t first_row, uint32_t n_rows,
               uint32_t H, uint32_t wht_block, uint32_t* __restrict__ code,
               float* __restrict__ alpha, float* __restrict__ rest) {
    extern __shared__ uint8_t smem_raw[];
    float* a = reinterpret_cast<float*>(smem_raw);
    uint8_t* c = reinterpret_cast<uint8_t*>(a + H);

    const uint32_t t = threadIdx.x;
    const uint32_t lr = blockIdx.x;
    if (lr >= n_rows) return;
    const uint32_t row = first_row + lr;

    const float* src = w_f32 + size_t(lr) * H;
    for (uint32_t i = t; i < H; i += 256u) {
        a[i] = src[i] * hs_flip(i);
    }
    hs_wht(a, H, wht_block);

    float ww = 0.0f;
    for (uint32_t i = t; i < H; i += 256u) ww += a[i] * a[i];
    hs_group_sum(&ww, 1u);

    // Optimal 2-bit uniform quantizer step for Gaussian distribution (Lloyd-Max odd levels -3,-1,+1,+3).
    const float step = sqrtf(ww / float(H)) * 0.9957f;
    float s[2] = {0.0f, 0.0f};
    for (uint32_t i = t; i < H; i += 256u) {
        int q = (step > 0.0f) ? (int(floorf(a[i] / step)) + 2) : 2;
        q = (q < 0) ? 0 : ((q > 3) ? 3 : q);
        c[i] = uint8_t(q);
        const float v = float(2 * q - 3);
        s[0] += a[i] * v;
        s[1] += v * v;
    }
    hs_group_sum(s, 2u);

    const float al = (s[1] > 0.0f) ? (s[0] / s[1]) : 0.0f;
    const float left = ww - s[0] * al;
    if (t == 0u) {
        alpha[row] = al;
        rest[row] = sqrtf(left > 0.0f ? left : 0.0f);
    }
    __syncthreads();

    // Pack 16 2-bit codes per uint32 in dot4 byte-interleaved order:
    //   (word >> 2*k) & 0x03030303u holds elements 4*k + {0,1,2,3} in bytes {0,1,2,3}.
    const uint32_t words = H >> 4;
    uint32_t* out = code + size_t(row) * words;
    for (uint32_t d = t; d < words; d += 256u) {
        uint32_t v = 0u;
#pragma unroll
        for (uint32_t e = 0u; e < 16u; ++e) {
            v |= uint32_t(c[d * 16u + e] & 3u) << (8u * (e & 3u) + 2u * (e >> 2));
        }
        out[d] = v;
    }
}

// ---------------------------------------------------------------------------
// 1. Rotate & int8-quantize input activations x[0..T-1][H]
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
k_hs_x(const float* __restrict__ x, uint32_t H, uint32_t wht_block,
       HsWork* __restrict__ g, uint32_t* __restrict__ d_status, uint32_t reset_status) {
    extern __shared__ float a[];
    __shared__ float top[256];

    const uint32_t t = threadIdx.x;
    const uint32_t j = blockIdx.x;

    const float* xrow = x + size_t(j) * H;
    for (uint32_t i = t; i < H; i += 256u) {
        a[i] = xrow[i] * hs_flip(i);
    }
    hs_wht(a, H, wht_block);

    float m = 0.0f;
    for (uint32_t i = t; i < H; i += 256u) {
        const float v = fabsf(a[i]);
        if (v > m) m = v;
    }
    top[t] = m;
    for (uint32_t h = 128u; h > 0u; h >>= 1) {
        __syncthreads();
        if (t < h && top[t + h] > top[t]) top[t] = top[t + h];
    }
    __syncthreads();

    const float scale = top[0] / 127.0f;
    const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    float s[2] = {0.0f, 0.0f};
    for (uint32_t i = t; i < H; i += 256u) {
        int q = int(rintf(a[i] * inv));
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        g->x[j][i] = int8_t(q);
        s[0] += float(q);
        s[1] += a[i] * a[i];
    }
    hs_group_sum(s, 2u);

    if (t == 0u) {
        g->col[j] = HsColMeta{scale, s[0], sqrtf(s[1]), 0.0f};
        g->good[j] = 0u;
        if (j == 0u) {
            g->count = 0u;
            g->done_blocks = 0u;
            if (reset_status && d_status) {
                __hip_atomic_store(&d_status[0], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                __hip_atomic_store(&d_status[1], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
    }
    for (uint32_t i = t; i < kHsBins; i += 256u) {
        g->hist[j][i] = 0u;
    }
}

// ---------------------------------------------------------------------------
// 2. 2-bit coarse score kernel (Wave32 transpose-butterfly reduction + sdot4)
// ---------------------------------------------------------------------------
constexpr uint32_t hs_pow2_ceil(uint32_t n) {
    return (n <= 1u) ? 1u : (n <= 2u) ? 2u : (n <= 4u) ? 4u : (n <= 8u) ? 8u : (n <= 16u) ? 16u : 32u;
}

// Reduces P values s[0..P-1] across all 32 lanes so that lane k (0 <= k < P)
// receives the exact 32-lane sum of s[k]. Zero LDS, minimal shuffles.
template <uint32_t P>
__device__ __forceinline__ float wave32_tsum(float (&s)[P], uint32_t lane) {
    if constexpr (P == 1u) {
        float v = s[0];
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) v += __shfl_xor(v, off, 32);
        return v;
    } else if constexpr (P == 2u) {
        const bool hi = (lane & 1u) != 0u;
        float v = (hi ? s[1] : s[0]) + __shfl_xor(hi ? s[0] : s[1], 1, 32);
#pragma unroll
        for (int off = 2; off < 32; off <<= 1) v += __shfl_xor(v, off, 32);
        return v;
    } else if constexpr (P == 4u) {
        float t[2];
        const bool h0 = (lane & 1u) != 0u;
        t[0] = (h0 ? s[1] : s[0]) + __shfl_xor(h0 ? s[0] : s[1], 1, 32);
        t[1] = (h0 ? s[3] : s[2]) + __shfl_xor(h0 ? s[2] : s[3], 1, 32);
        const bool h1 = (lane & 2u) != 0u;
        float v = (h1 ? t[1] : t[0]) + __shfl_xor(h1 ? t[0] : t[1], 2, 32);
#pragma unroll
        for (int off = 4; off < 32; off <<= 1) v += __shfl_xor(v, off, 32);
        return v;
    } else if constexpr (P == 8u) {
        float t1[4];
        const bool h0 = (lane & 1u) != 0u;
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            t1[i] = (h0 ? s[2u * i + 1u] : s[2u * i]) +
                    __shfl_xor(h0 ? s[2u * i] : s[2u * i + 1u], 1, 32);
        }
        float t2[2];
        const bool h1 = (lane & 2u) != 0u;
        t2[0] = (h1 ? t1[1] : t1[0]) + __shfl_xor(h1 ? t1[0] : t1[1], 2, 32);
        t2[1] = (h1 ? t1[3] : t1[2]) + __shfl_xor(h1 ? t1[2] : t1[3], 2, 32);
        const bool h2 = (lane & 4u) != 0u;
        float v = (h2 ? t2[1] : t2[0]) + __shfl_xor(h2 ? t2[0] : t2[1], 4, 32);
        v += __shfl_xor(v, 8, 32);
        v += __shfl_xor(v, 16, 32);
        return v;
    } else if constexpr (P == 16u) {
        float t1[8];
        const bool h0 = (lane & 1u) != 0u;
#pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            t1[i] = (h0 ? s[2u * i + 1u] : s[2u * i]) +
                    __shfl_xor(h0 ? s[2u * i] : s[2u * i + 1u], 1, 32);
        }
        float t2[4];
        const bool h1 = (lane & 2u) != 0u;
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            t2[i] = (h1 ? t1[2u * i + 1u] : t1[2u * i]) +
                    __shfl_xor(h1 ? t1[2u * i] : t1[2u * i + 1u], 2, 32);
        }
        float t3[2];
        const bool h2 = (lane & 4u) != 0u;
        t3[0] = (h2 ? t2[1] : t2[0]) + __shfl_xor(h2 ? t2[0] : t2[1], 4, 32);
        t3[1] = (h2 ? t2[3] : t2[2]) + __shfl_xor(h2 ? t2[2] : t2[3], 4, 32);
        const bool h3 = (lane & 8u) != 0u;
        float v = (h3 ? t3[1] : t3[0]) + __shfl_xor(h3 ? t3[0] : t3[1], 8, 32);
        v += __shfl_xor(v, 16, 32);
        return v;
    } else {
        float t1[16];
        const bool h0 = (lane & 1u) != 0u;
#pragma unroll
        for (uint32_t i = 0; i < 16u; ++i) {
            t1[i] = (h0 ? s[2u * i + 1u] : s[2u * i]) +
                    __shfl_xor(h0 ? s[2u * i] : s[2u * i + 1u], 1, 32);
        }
        float t2[8];
        const bool h1 = (lane & 2u) != 0u;
#pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            t2[i] = (h1 ? t1[2u * i + 1u] : t1[2u * i]) +
                    __shfl_xor(h1 ? t1[2u * i] : t1[2u * i + 1u], 2, 32);
        }
        float t3[4];
        const bool h2 = (lane & 4u) != 0u;
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            t3[i] = (h2 ? t2[2u * i + 1u] : t2[2u * i]) +
                    __shfl_xor(h2 ? t2[2u * i] : t2[2u * i + 1u], 4, 32);
        }
        float t4[2];
        const bool h3 = (lane & 8u) != 0u;
        t4[0] = (h3 ? t3[1] : t3[0]) + __shfl_xor(h3 ? t3[0] : t3[1], 8, 32);
        t4[1] = (h3 ? t3[3] : t3[2]) + __shfl_xor(h3 ? t3[2] : t3[3], 8, 32);
        const bool h4 = (lane & 16u) != 0u;
        return (h4 ? t4[1] : t4[0]) + __shfl_xor(h4 ? t4[0] : t4[1], 16, 32);
    }
}

__device__ __forceinline__ uint32_t hs_u4_word(const uint4& v, uint32_t w) {
    switch (w) {
    case 0u: return v.x;
    case 1u: return v.y;
    case 2u: return v.z;
    default: return v.w;
    }
}

__device__ __forceinline__ void hs_record_hist(uint32_t* s_hist_flat, uint32_t kj, float score) {
    const float b = (score - kHsBinLo) * (1.0f / kHsBinW);
    if (b >= 0.0f) {
        const uint32_t bi = (b < float(kHsBins - 1u)) ? uint32_t(b) : (kHsBins - 1u);
        atomicAdd(&s_hist_flat[(kj >> 1) * kHsBins + bi], (kj & 1u) ? 0x00010000u : 1u);
    }
}

// Flush packed uint16 histograms from LDS to global g->hist.
template <uint32_t NC>
__device__ __forceinline__ void hs_flush_packed_hist(
    const uint32_t* s_hist_flat, HsWork* __restrict__ g, uint32_t tid) {
    constexpr uint32_t kHistWords = ((NC + 1u) >> 1) * kHsBins;
    for (uint32_t idx = tid; idx < kHistWords; idx += 256u) {
        const uint32_t packed = s_hist_flat[idx];
        if (packed != 0u) {
            const uint32_t pair = idx / kHsBins;
            const uint32_t bi = idx % kHsBins;
            const uint32_t j0 = pair * 2u;
            const uint32_t c0 = packed & 0xFFFFu;
            if (c0) atomicAdd(&g->hist[j0][bi], c0);
            if (j0 + 1u < NC) {
                const uint32_t c1 = packed >> 16;
                if (c1) atomicAdd(&g->hist[j0 + 1u][bi], c1);
            }
        }
    }
}

// Fast specialized scorer + fused histogram for H == 2048.
// 256-thread WG (8 waves); for NC >= 3, stages x[NC][2048] in LDS to cut NC=8 VGPRs ~221 -> ~72.
template <uint32_t NC, uint32_t R, uint32_t G_wave>
__global__ void __launch_bounds__(256)
k_hs_score_2048(const uint8_t* __restrict__ code, const float* __restrict__ alpha,
                HsWork* __restrict__ g, float* __restrict__ out, uint32_t V) {
    static_assert(NC * R <= 32u);
    constexpr uint32_t NV = NC * R;
    constexpr uint32_t P = hs_pow2_ceil(NV);
    constexpr uint32_t RB = 512u; // 2048 / 4 bytes per row
    constexpr uint32_t kRowsPerWg = 8u * R * G_wave;
    constexpr bool kUseLdsX = (NC >= 3u);
    constexpr uint32_t kHistPairs = (NC + 1u) >> 1;
    constexpr uint32_t kHistWords = kHistPairs * kHsBins;

    if (blockIdx.x * kRowsPerWg >= V) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ uint32_t s_hist_flat[kHistWords];
    for (uint32_t idx = tid; idx < kHistWords; idx += 256u) {
        s_hist_flat[idx] = 0u;
    }

    const bool mine = (lane < NV);
    const uint32_t kj = mine ? (lane / R) : 0u;
    const uint32_t kr = mine ? (lane % R) : 0u;
    const float mul = mine ? (2.0f * g->col[kj].scale) : 0.0f;
    const float sub = mine ? (1.5f * g->col[kj].sum_q) : 0.0f;

    if constexpr (kUseLdsX) {
        __shared__ int8_t s_x[NC][2048u];
        for (uint32_t idx = tid; idx < NC * 128u; idx += 256u) {
            const uint32_t j = idx >> 7;
            const uint32_t u4 = idx & 127u;
            *reinterpret_cast<uint4*>(&s_x[j][u4 * 16u]) =
                *reinterpret_cast<const uint4*>(&g->x[j][u4 * 16u]);
        }
        __syncthreads();

        for (uint32_t q = 0; q < G_wave; ++q) {
            const uint32_t row0 = blockIdx.x * kRowsPerWg + (warp * G_wave + q) * R;
            if (row0 >= V) break;

            uint4 c[R];
#pragma unroll
            for (uint32_t r = 0; r < R; ++r) {
                const uint32_t row = (row0 + r < V) ? (row0 + r) : (V - 1u);
                c[r] = ::ember::dev::load_u128_a16<true>(code + size_t(row) * RB + 16u * lane);
            }

            int acc[P];
#pragma unroll
            for (uint32_t i = 0; i < NV; ++i) acc[i] = 0;

#pragma unroll
            for (uint32_t w = 0; w < 4u; ++w) {
#pragma unroll
                for (uint32_t j = 0; j < NC; ++j) {
                    const uint4 xw =
                        *reinterpret_cast<const uint4*>(&s_x[j][64u * lane + 16u * w]);
#pragma unroll
                    for (uint32_t r = 0; r < R; ++r) {
                        const uint32_t word = hs_u4_word(c[r], w);
                        const uint32_t v0 = (word >> 0u) & 0x03030303u;
                        const uint32_t v1 = (word >> 2u) & 0x03030303u;
                        const uint32_t v2 = (word >> 4u) & 0x03030303u;
                        const uint32_t v3 = (word >> 6u) & 0x03030303u;
                        acc[j * R + r] = ::ember::dev::sudot4_ss(int(v0), int(xw.x), acc[j * R + r]);
                        acc[j * R + r] = ::ember::dev::sudot4_ss(int(v1), int(xw.y), acc[j * R + r]);
                        acc[j * R + r] = ::ember::dev::sudot4_ss(int(v2), int(xw.z), acc[j * R + r]);
                        acc[j * R + r] = ::ember::dev::sudot4_ss(int(v3), int(xw.w), acc[j * R + r]);
                    }
                }
            }

            float s[P];
#pragma unroll
            for (uint32_t i = 0; i < NV; ++i) s[i] = float(acc[i]);
#pragma unroll
            for (uint32_t i = NV; i < P; ++i) s[i] = 0.0f;

            const float t = wave32_tsum<P>(s, lane);
            const uint32_t row = row0 + kr;
            if (mine && row < V) {
                const float score = alpha[row] * (mul * (t - sub));
                out[size_t(kj) * V + row] = score;
                hs_record_hist(s_hist_flat, kj, score);
            }
        }
    } else {
        __syncthreads();
        uint4 x_reg[NC][4u];
#pragma unroll
        for (uint32_t j = 0; j < NC; ++j) {
            const auto* xp = reinterpret_cast<const uint4*>(g->x[j] + 64u * lane);
#pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) x_reg[j][i] = xp[i];
        }

        for (uint32_t q = 0; q < G_wave; ++q) {
            const uint32_t row0 = blockIdx.x * kRowsPerWg + (warp * G_wave + q) * R;
            if (row0 >= V) break;

            uint4 c[R];
#pragma unroll
            for (uint32_t r = 0; r < R; ++r) {
                const uint32_t row = (row0 + r < V) ? (row0 + r) : (V - 1u);
                c[r] = ::ember::dev::load_u128_a16<true>(code + size_t(row) * RB + 16u * lane);
            }

            int acc[P];
#pragma unroll
            for (uint32_t i = 0; i < NV; ++i) acc[i] = 0;

#pragma unroll
            for (uint32_t r = 0; r < R; ++r) {
                const uint32_t cw[4] = {c[r].x, c[r].y, c[r].z, c[r].w};
#pragma unroll
                for (uint32_t w = 0; w < 4u; ++w) {
                    const uint32_t word = cw[w];
                    const uint32_t v0 = (word >> 0u) & 0x03030303u;
                    const uint32_t v1 = (word >> 2u) & 0x03030303u;
                    const uint32_t v2 = (word >> 4u) & 0x03030303u;
                    const uint32_t v3 = (word >> 6u) & 0x03030303u;
#pragma unroll
                    for (uint32_t j = 0; j < NC; ++j) {
                        acc[j * R + r] =
                            ::ember::dev::sudot4_ss(int(v0), int(x_reg[j][w].x), acc[j * R + r]);
                        acc[j * R + r] =
                            ::ember::dev::sudot4_ss(int(v1), int(x_reg[j][w].y), acc[j * R + r]);
                        acc[j * R + r] =
                            ::ember::dev::sudot4_ss(int(v2), int(x_reg[j][w].z), acc[j * R + r]);
                        acc[j * R + r] =
                            ::ember::dev::sudot4_ss(int(v3), int(x_reg[j][w].w), acc[j * R + r]);
                    }
                }
            }

            float s[P];
#pragma unroll
            for (uint32_t i = 0; i < NV; ++i) s[i] = float(acc[i]);
#pragma unroll
            for (uint32_t i = NV; i < P; ++i) s[i] = 0.0f;

            const float t = wave32_tsum<P>(s, lane);
            const uint32_t row = row0 + kr;
            if (mine && row < V) {
                const float score = alpha[row] * (mul * (t - sub));
                out[size_t(kj) * V + row] = score;
                hs_record_hist(s_hist_flat, kj, score);
            }
        }
    }

    __syncthreads();
    hs_flush_packed_hist<NC>(s_hist_flat, g, tid);
}

// Generic scorer + fused histogram for any H multiple of 256 (e.g. H=2560, H=4096).
template <uint32_t NC>
__global__ void __launch_bounds__(256)
k_hs_score_gen(const uint8_t* __restrict__ code, const float* __restrict__ alpha,
               HsWork* __restrict__ g, float* __restrict__ out, uint32_t V, uint32_t H) {
    constexpr uint32_t R = (NC <= 4u) ? 4u : 2u;
    constexpr uint32_t G_wave = 8u;
    constexpr uint32_t NV = NC * R;
    constexpr uint32_t P = hs_pow2_ceil(NV);
    constexpr uint32_t kRowsPerWg = 8u * R * G_wave;
    constexpr uint32_t kHistPairs = (NC + 1u) >> 1;

    if (blockIdx.x * kRowsPerWg >= V) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t words_per_row = H >> 4; // H / 16 uint32 words

    constexpr uint32_t kHistWords = kHistPairs * kHsBins;
    __shared__ uint32_t s_hist_flat[kHistWords];
    for (uint32_t idx = tid; idx < kHistWords; idx += 256u) {
        s_hist_flat[idx] = 0u;
    }
    __syncthreads();

    const bool mine = (lane < NV);
    const uint32_t kj = mine ? (lane / R) : 0u;
    const uint32_t kr = mine ? (lane % R) : 0u;
    const float mul = mine ? (2.0f * g->col[kj].scale) : 0.0f;
    const float sub = mine ? (1.5f * g->col[kj].sum_q) : 0.0f;

    for (uint32_t q = 0; q < G_wave; ++q) {
        const uint32_t row0 = blockIdx.x * kRowsPerWg + (warp * G_wave + q) * R;
        if (row0 >= V) break;

        int acc[P];
#pragma unroll
        for (uint32_t i = 0; i < NV; ++i) acc[i] = 0;

        for (uint32_t d = lane; d < words_per_row; d += 32u) {
            uint4 xv[NC];
#pragma unroll
            for (uint32_t j = 0; j < NC; ++j) {
                xv[j] = *reinterpret_cast<const uint4*>(g->x[j] + 16u * d);
            }
#pragma unroll
            for (uint32_t r = 0; r < R; ++r) {
                const uint32_t row = (row0 + r < V) ? (row0 + r) : (V - 1u);
                const uint32_t word = ::ember::dev::load_u32_a4<true>(
                    code + (size_t(row) * words_per_row + d) * 4u);
                const uint32_t v0 = (word >> 0u) & 0x03030303u;
                const uint32_t v1 = (word >> 2u) & 0x03030303u;
                const uint32_t v2 = (word >> 4u) & 0x03030303u;
                const uint32_t v3 = (word >> 6u) & 0x03030303u;
#pragma unroll
                for (uint32_t j = 0; j < NC; ++j) {
                    acc[j * R + r] =
                        ::ember::dev::sudot4_ss(int(v0), int(xv[j].x), acc[j * R + r]);
                    acc[j * R + r] =
                        ::ember::dev::sudot4_ss(int(v1), int(xv[j].y), acc[j * R + r]);
                    acc[j * R + r] =
                        ::ember::dev::sudot4_ss(int(v2), int(xv[j].z), acc[j * R + r]);
                    acc[j * R + r] =
                        ::ember::dev::sudot4_ss(int(v3), int(xv[j].w), acc[j * R + r]);
                }
            }
        }

        float s[P];
#pragma unroll
        for (uint32_t i = 0; i < NV; ++i) s[i] = float(acc[i]);
#pragma unroll
        for (uint32_t i = NV; i < P; ++i) s[i] = 0.0f;

        const float t = wave32_tsum<P>(s, lane);
        const uint32_t row = row0 + kr;
        if (mine && row < V) {
            const float score = alpha[row] * (mul * (t - sub));
            out[size_t(kj) * V + row] = score;
            hs_record_hist(s_hist_flat, kj, score);
        }
    }

    __syncthreads();
    hs_flush_packed_hist<NC>(s_hist_flat, g, tid);
}

// ---------------------------------------------------------------------------
// 3. Candidate selection (Wave32 ballot compaction)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float hs_kth_edge(const uint32_t* __restrict__ h, uint32_t K) {
    const uint32_t lane = threadIdx.x & 31u;
    uint32_t acc = 0u;
    for (int c = int(kHsBins / 32u) - 1; c >= 0; --c) {
        uint32_t v = h[uint32_t(c) * 32u + lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t u = __shfl_down(v, o, 32);
            if (lane + uint32_t(o) < 32u) v += u;
        }
        const uint32_t mask = uint32_t(__ballot(acc + v >= K));
        if (mask != 0u) {
            return kHsBinLo + kHsBinW * float(uint32_t(c) * 32u + 31u - uint32_t(__clz(mask)));
        }
        acc += __shfl(v, 0, 32);
    }
    return __int_as_float(0xff800000);
}

__global__ void __launch_bounds__(256)
k_hs_pick(float* __restrict__ s, const float* __restrict__ rest, float rest_mean,
          uint32_t V, uint32_t H, uint32_t K, HsWork* __restrict__ g) {
    __shared__ uint16_t list[kHsSpan];
    __shared__ uint32_t n;
    __shared__ uint32_t at;

    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t j = blockIdx.y;
    const uint32_t lo = blockIdx.x * kHsSpan;
    if (lo >= V) return;
    if (t == 0u) n = 0u;
    const float cut = hs_kth_edge(g->hist[j], K);
    const float unit = g->col[j].norm * rsqrtf(float(H));
    const float low = 0.5f * rest_mean;
    __syncthreads();

    float* l = s + size_t(j) * V;
    const uint32_t hi = (lo + kHsSpan < V) ? (lo + kHsSpan) : V;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;
    for (uint32_t base = lo; base < hi; base += 256u) {
        const uint32_t v = base + t;
        bool keep = false;
        if (v < hi) {
            const float rv = rest[v];
            const float sigma = unit * ((rv > low) ? rv : low);
            keep = (l[v] + kHsKeep * sigma >= cut);
            l[v] = kHsSentinel;
        }
        const uint32_t mask = uint32_t(__ballot(keep));
        if (mask != 0u) {
            const uint32_t cnt = uint32_t(__popc(mask));
            uint32_t wave_base = 0u;
            if (lane == 0u) wave_base = atomicAdd(&n, cnt);
            wave_base = __shfl(wave_base, 0, 32);
            if (keep) {
                const uint32_t off = uint32_t(__popc(mask & lane_mask_lt));
                list[wave_base + off] = uint16_t(v - lo);
            }
        }
    }
    __syncthreads();

    if (t == 0u) {
        at = n ? atomicAdd(&g->count, n) : 0u;
        if (lo == 0u) {
            g->cut[j] = cut;
            g->need[j] = cut - (kHsKeep - kHsTrust) * unit * low;
        }
    }
    __syncthreads();

    for (uint32_t i = t; i < n; i += 256u) {
        if (at + i < kHsCap) {
            g->item[at + i] = (j << 24) | (lo + uint32_t(list[i]));
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Exact row evaluation + fused verification report (GGUF + FITQ Int8Row)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void hs_finish_and_report(
    HsWork* __restrict__ g, uint32_t T, uint32_t K, uint32_t* __restrict__ d_status) {
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t prev = __hip_atomic_fetch_add(
            &g->done_blocks, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev + 1u == kHsExactBlocks) {
            g->done_blocks = 0u;
            if (d_status != nullptr) {
                const uint32_t cnt =
                    __hip_atomic_load(&g->count, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                bool ok = (cnt <= kHsCap);
                for (uint32_t j = 0; j < T; ++j) {
                    const uint32_t exp_bits = __float_as_uint(g->col[j].norm) & 0x7F800000u;
                    const uint32_t good_j = __hip_atomic_load(
                        &g->good[j], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    if (exp_bits == 0x7F800000u || good_j < K) {
                        ok = false;
                        break;
                    }
                }
                const uint32_t prev_cnt = __hip_atomic_load(
                    &d_status[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                __hip_atomic_store(&d_status[1], prev_cnt + cnt, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_SYSTEM);
                if (!ok) {
                    __hip_atomic_store(&d_status[0], 0u, __ATOMIC_RELEASE,
                                       __HIP_MEMORY_SCOPE_SYSTEM);
                } else {
                    const uint32_t cur = __hip_atomic_load(
                        &d_status[0], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    __hip_atomic_store(&d_status[0], cur, __ATOMIC_RELEASE,
                                       __HIP_MEMORY_SCOPE_SYSTEM);
                }
            }
        }
    }
}

template <GgmlType T>
__global__ void __launch_bounds__(256)
k_hs_exact_gguf(const uint8_t* __restrict__ w, const float* __restrict__ side, uint32_t side_bn,
                const float* __restrict__ x, float* __restrict__ logits, uint32_t V, uint32_t H,
                uint32_t T_slice, uint32_t K, HsWork* __restrict__ g,
                uint32_t* __restrict__ d_status) {
    if (blockIdx.x >= kHsExactBlocks) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave_id = blockIdx.x * 8u + warp;
    constexpr uint32_t wave_stride = kHsExactBlocks * 8u;

    uint32_t have = g->count;
    if (have > kHsCap) have = kHsCap;

    constexpr uint32_t kBlkVals = ::ember::dev::QGeom<T>::vals;
    constexpr uint32_t kBlkBytes = ::ember::dev::QGeom<T>::tbytes;
    constexpr uint32_t kChunksPerBlk = kBlkVals / 32u;
    const uint32_t n_chunks = H >> 5;
    const uint64_t row_bytes = uint64_t(H / kBlkVals) * kBlkBytes;

    for (uint32_t idx = wave_id; idx < have; idx += wave_stride) {
        const uint32_t it = g->item[idx];
        const uint32_t j = it >> 24;
        const uint32_t row = it & 0x00FFFFFFu;

        const uint8_t* wrow = w + uint64_t(row) * row_bytes;
        const float* xrow = x + uint64_t(j) * H;

        float acc = 0.0f;
        for (uint32_t cidx = lane; cidx < n_chunks; cidx += 32u) {
            const uint32_t b = cidx / kChunksPerBlk;
            const uint32_t c = cidx % kChunksPerBlk;
            float v[32];
            ::ember::dev::decode_chunk<T, true>(wrow + uint64_t(b) * kBlkBytes, c, v);
            acc += ::ember::dev::dot32<XKind::F32>(v, xrow + uint64_t(cidx) * 32u);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor(acc, off, 32);
        }
        if (lane == 0u) {
            if (side != nullptr) acc *= side[row / side_bn];
            logits[size_t(j) * V + row] = acc;
            if (acc >= g->need[j]) atomicAdd(&g->good[j], 1u);
        }
    }

    hs_finish_and_report(g, T_slice, K, d_status);
}

__global__ void __launch_bounds__(256)
k_hs_exact_fitq_plain8(const uint8_t* __restrict__ u8, const uint16_t* __restrict__ s_row,
                       const float* __restrict__ x, float* __restrict__ logits,
                       uint32_t V, uint32_t H, uint32_t T_slice, uint32_t K,
                       HsWork* __restrict__ g, uint32_t* __restrict__ d_status) {
    if (blockIdx.x >= kHsExactBlocks) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave_id = blockIdx.x * 8u + warp;
    constexpr uint32_t wave_stride = kHsExactBlocks * 8u;

    uint32_t have = g->count;
    if (have > kHsCap) have = kHsCap;

    for (uint32_t idx = wave_id; idx < have; idx += wave_stride) {
        const uint32_t it = g->item[idx];
        const uint32_t j = it >> 24;
        const uint32_t row = it & 0x00FFFFFFu;

        const uint8_t* wrow = u8 + uint64_t(row) * H;
        const float* xrow = x + uint64_t(j) * H;

        float acc = 0.0f;
        for (uint32_t k = lane * 4u; k < H; k += 128u) {
            const uint32_t q4 = ::ember::dev::load_u32_a4<true>(wrow + k);
            const float4 xv = *reinterpret_cast<const float4*>(xrow + k);
            acc += float(int32_t(q4 & 0xFFu) - 128) * xv.x;
            acc += float(int32_t((q4 >> 8u) & 0xFFu) - 128) * xv.y;
            acc += float(int32_t((q4 >> 16u) & 0xFFu) - 128) * xv.z;
            acc += float(int32_t((q4 >> 24u) & 0xFFu) - 128) * xv.w;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor(acc, off, 32);
        }
        if (lane == 0u) {
            const float val = acc * ::ember::dev::f16b_to_f32(s_row[row]);
            logits[size_t(j) * V + row] = val;
            if (val >= g->need[j]) atomicAdd(&g->good[j], 1u);
        }
    }

    hs_finish_and_report(g, T_slice, K, d_status);
}

template <uint32_t NC>
void launch_score_nc(const HeadScreenState& st, float* logits, hipStream_t hs) {
    const auto* code = static_cast<const uint8_t*>(st.code_buf.dev);
    const auto* alpha = static_cast<const float*>(st.alpha_buf.dev);
    auto* work = static_cast<HsWork*>(st.work_buf.dev);
    const uint32_t V = st.cfg.V;
    const uint32_t H = st.cfg.H;
    if (H == 2048u) {
        constexpr uint32_t R = (NC <= 2u) ? 8u : 4u;
        constexpr uint32_t G_wave = (NC <= 2u) ? 4u : 8u;
        constexpr uint32_t kRowsPerWg = 8u * R * G_wave;
        const uint32_t blocks = (V + kRowsPerWg - 1u) / kRowsPerWg;
        const uint32_t gx = ::ember::dev::rdna4_wave_pad_x(blocks, 1u, 256u);
        k_hs_score_2048<NC, R, G_wave><<<dim3(gx), dim3(256u), 0, hs>>>(
            code, alpha, work, logits, V);
    } else {
        constexpr uint32_t R = (NC <= 4u) ? 4u : 2u;
        constexpr uint32_t G_wave = 8u;
        constexpr uint32_t kRowsPerWg = 8u * R * G_wave;
        const uint32_t blocks = (V + kRowsPerWg - 1u) / kRowsPerWg;
        const uint32_t gx = ::ember::dev::rdna4_wave_pad_x(blocks, 1u, 256u);
        k_hs_score_gen<NC><<<dim3(gx), dim3(256u), 0, hs>>>(code, alpha, work, logits, V, H);
    }
}

void launch_score(const HeadScreenState& st, uint32_t T, float* logits, hipStream_t hs) {
    switch (T) {
    case 1u: launch_score_nc<1u>(st, logits, hs); break;
    case 2u: launch_score_nc<2u>(st, logits, hs); break;
    case 3u: launch_score_nc<3u>(st, logits, hs); break;
    case 4u: launch_score_nc<4u>(st, logits, hs); break;
    case 5u: launch_score_nc<5u>(st, logits, hs); break;
    case 6u: launch_score_nc<6u>(st, logits, hs); break;
    case 7u: launch_score_nc<7u>(st, logits, hs); break;
    case 8u: launch_score_nc<8u>(st, logits, hs); break;
    default: throw std::runtime_error("head_screen: invalid slice T");
    }
}

void launch_exact(const HeadScreenState& st, const float* x, float* logits, uint32_t T,
                  uint32_t K, hipStream_t hs) {
    auto* work = static_cast<HsWork*>(st.work_buf.dev);
    const uint32_t V = st.cfg.V;
    const uint32_t H = st.cfg.H;
    const uint32_t gx = ::ember::dev::rdna4_wave_pad_x(kHsExactBlocks, 1u, 256u);

    if (st.cfg.is_fitq) {
        k_hs_exact_fitq_plain8<<<dim3(gx), dim3(256u), 0, hs>>>(
            static_cast<const uint8_t*>(st.cfg.fitq.data), st.cfg.fitq.s_row,
            x, logits, V, H, T, K, work, st.d_status);
        return;
    }

    const auto* w = static_cast<const uint8_t*>(st.cfg.weight_ptr);
    const auto* side = static_cast<const float*>(st.cfg.side.data);
    const uint32_t side_bn = st.cfg.side.block_n ? st.cfg.side.block_n : 1u;

    switch (st.cfg.gguf_type) {
#define HS_EXACT_CASE(TYPE)                                                                      \
    case GgmlType::TYPE:                                                                         \
        k_hs_exact_gguf<GgmlType::TYPE><<<dim3(gx), dim3(256u), 0, hs>>>(                        \
            w, side, side_bn, x, logits, V, H, T, K, work, st.d_status);                          \
        break;
        HS_EXACT_CASE(F32)
        HS_EXACT_CASE(F16)
        HS_EXACT_CASE(BF16)
        HS_EXACT_CASE(F8_E4M3)
        HS_EXACT_CASE(Q8_0)
        HS_EXACT_CASE(Q6_K)
        HS_EXACT_CASE(Q5_K)
        HS_EXACT_CASE(Q4_K)
        HS_EXACT_CASE(IQ4_NL)
        HS_EXACT_CASE(IQ4_XS)
        HS_EXACT_CASE(NVFP4)
#undef HS_EXACT_CASE
    default:
        throw std::runtime_error(std::string("head_screen: unsupported exact type ") +
                                 ggml_type_name(st.cfg.gguf_type));
    }
}

uint32_t choose_wht_block(uint32_t H) {
    if ((H & (H - 1u)) == 0u && H >= 256u && H <= kHsMaxH) return H;
    if ((H % 256u) == 0u && H >= 256u && H <= kHsMaxH) return 256u;
    return 0u;
}

} // namespace

bool head_screen_supported_gguf(GgmlType type, uint32_t V, uint32_t H, const SideScale& side) {
    if (V < 65536u || V >= (1u << 24)) return false;
    if (choose_wht_block(H) == 0u) return false;
    if (side.block_k != 0u) return false;
    switch (type) {
    case GgmlType::F32:
    case GgmlType::F16:
    case GgmlType::BF16:
    case GgmlType::F8_E4M3:
    case GgmlType::Q8_0:
    case GgmlType::Q6_K:
    case GgmlType::Q5_K:
    case GgmlType::Q4_K:
    case GgmlType::IQ4_NL:
    case GgmlType::IQ4_XS:
    case GgmlType::NVFP4:
        break;
    default:
        return false;
    }
    const auto& ti = ggml_type_info(type);
    if ((H % ti.block_size) != 0u) return false;
    const uint64_t orig_row_b = (uint64_t(H) / ti.block_size) * ti.type_size;
    const uint64_t screen_row_b = uint64_t(H) / 4ull;
    // Profitable when original LM head is >2x larger than the 2-bit screen copy.
    return orig_row_b > screen_row_b * 2ull;
}

bool head_screen_supported_fitq(const FitqMat& mat, uint32_t V, uint32_t H,
                                uint32_t rot_in, const uint32_t* dev_in_signs) {
    if (V < 65536u || V >= (1u << 24)) return false;
    if (choose_wht_block(H) == 0u) return false;
    if (mat.code != fitq::kPlain8 || mat.rot_out != 1u) return false;
    if (mat.data == nullptr || mat.s_row == nullptr) return false;
    if (rot_in > 1u) {
        if (dev_in_signs == nullptr || rot_in > kHsMaxH) return false;
        if ((rot_in & (rot_in - 1u)) != 0u || (H % rot_in) != 0u) return false;
    }
    return true; // plain8 is 8 bpw -> 4x larger than 2-bit screen!
}

uint64_t head_screen_vram_bytes(uint32_t V, uint32_t H) {
    return uint64_t(V) * (uint64_t(H) / 4ull + 2ull * sizeof(float)) + sizeof(HsWork);
}

void head_screen_build(rt::Device& dev, rt::StreamHandle s, const HeadScreenConfig& cfg_in,
                       HeadScreenState& out) {
    out.release(&dev);

    HeadScreenConfig cfg = cfg_in;
    cfg.wht_block = choose_wht_block(cfg.H);
    if (cfg.wht_block == 0u || cfg.V == 0u || cfg.V >= (1u << 24)) {
        throw std::runtime_error("head_screen_build: unsupported V/H dimensions");
    }
    if (cfg.top_k < 1u) cfg.top_k = 24u;
    if (cfg.is_fitq) {
        if (!head_screen_supported_fitq(cfg.fitq, cfg.V, cfg.H)) {
            throw std::runtime_error("head_screen_build: unsupported FITQ lm_head");
        }
    } else {
        if (!head_screen_supported_gguf(cfg.gguf_type, cfg.V, cfg.H, cfg.side)) {
            throw std::runtime_error("head_screen_build: unsupported GGUF lm_head");
        }
    }

    const uint64_t code_bytes = uint64_t(cfg.V) * (uint64_t(cfg.H) / 4ull);
    const uint64_t vec_bytes = uint64_t(cfg.V) * sizeof(float);

    out.cfg = cfg;
    out.code_buf = dev.alloc(code_bytes, "head_screen.code", rt::MemClass::Weights);
    out.alpha_buf = dev.alloc(vec_bytes, "head_screen.alpha", rt::MemClass::Weights);
    out.rest_buf = dev.alloc(vec_bytes, "head_screen.rest", rt::MemClass::Weights);
    out.work_buf = dev.alloc(sizeof(HsWork), "head_screen.work", rt::MemClass::Workspace);
    out.status_buf = dev.alloc_host_mapped_coherent(2ull * sizeof(uint32_t), "head_screen.status");
    if (!out.status_buf.mapped || out.status_buf.dev == nullptr) {
        out.release(&dev);
        throw std::runtime_error("head_screen_build: coherent mapped host status unavailable");
    }
    out.h_status = static_cast<uint32_t*>(out.status_buf.host);
    out.d_status = static_cast<uint32_t*>(out.status_buf.dev);
    out.h_status[0] = 1u;
    out.h_status[1] = 0u;
    out.vram_bytes = code_bytes + 2ull * vec_bytes + sizeof(HsWork);

    // Build 2-bit codes in 4096-row FP32 chunks (~32 MiB transient VRAM).
    constexpr uint32_t kChunkRows = 4096u;
    rt::DeviceBuffer tmp_f32 =
        dev.alloc(uint64_t(kChunkRows) * cfg.H * sizeof(float), "head_screen.build_tmp",
                  rt::MemClass::Workspace);
    const size_t build_smem = size_t(cfg.H) * (sizeof(float) + sizeof(uint8_t));
    hipStream_t hs = static_cast<hipStream_t>(s);

    uint64_t gguf_row_bytes = 0ull;
    if (!cfg.is_fitq) {
        const auto& ti = ggml_type_info(cfg.gguf_type);
        gguf_row_bytes = (uint64_t(cfg.H) / ti.block_size) * ti.type_size;
    }

    try {
        for (uint32_t r0 = 0; r0 < cfg.V; r0 += kChunkRows) {
            const uint32_t nr = std::min<uint32_t>(kChunkRows, cfg.V - r0);
            if (cfg.is_fitq) {
                k_hs_dequant_fitq_plain8<<<dim3(nr), dim3(256u), 0, hs>>>(
                    static_cast<const uint8_t*>(cfg.fitq.data), cfg.fitq.s_row,
                    static_cast<float*>(tmp_f32.dev), r0, nr, cfg.H);
            } else {
                const uint8_t* w_sub =
                    static_cast<const uint8_t*>(cfg.weight_ptr) + uint64_t(r0) * gguf_row_bytes;
                dequant_rows(dev, s, cfg.gguf_type, w_sub, tmp_f32.dev, nr, cfg.H);
                if (cfg.side.data != nullptr && cfg.side.block_k == 0u) {
                    const uint32_t bn = cfg.side.block_n ? cfg.side.block_n : 1u;
                    k_hs_apply_side_f32<<<dim3(nr), dim3(256u), 0, hs>>>(
                        static_cast<float*>(tmp_f32.dev),
                        static_cast<const float*>(cfg.side.data), bn, r0, nr, cfg.H);
                }
            }
            k_hs_build_f32<<<dim3(nr), dim3(256u), build_smem, hs>>>(
                static_cast<const float*>(tmp_f32.dev), r0, nr, cfg.H, cfg.wht_block,
                static_cast<uint32_t*>(out.code_buf.dev),
                static_cast<float*>(out.alpha_buf.dev),
                static_cast<float*>(out.rest_buf.dev));
            const hipError_t e = hipGetLastError();
            if (e != hipSuccess) {
                throw std::runtime_error(std::string("head_screen_build: ") + hipGetErrorString(e));
            }
        }
        dev.sync_stream(s);
    } catch (...) {
        dev.free(tmp_f32);
        out.release(&dev);
        throw;
    }
    dev.free(tmp_f32);

    std::vector<float> h_rest(cfg.V);
    dev.memcpy_d2h(h_rest.data(), out.rest_buf.dev, vec_bytes, s);
    dev.sync_stream(s);
    double sum = 0.0;
    for (uint32_t i = 0; i < cfg.V; ++i) sum += double(h_rest[i]);
    const float mean = float(sum / double(cfg.V));
    if (!std::isfinite(mean) || mean <= 0.0f) {
        out.release(&dev);
        throw std::runtime_error("head_screen_build: invalid rest_mean");
    }
    out.rest_mean = mean;
    out.enabled = true;
}

void head_screen_run(rt::Device&, rt::StreamHandle s, const HeadScreenState& st,
                     const float* x, float* logits, uint32_t M, uint32_t top_k_req) {
    if (!st.enabled || M == 0u || x == nullptr || logits == nullptr) {
        throw std::runtime_error("head_screen_run: invalid state or arguments");
    }
    hipStream_t hs = static_cast<hipStream_t>(s);
    const uint32_t V = st.cfg.V;
    const uint32_t H = st.cfg.H;
    const uint32_t K = (top_k_req > 0u) ? top_k_req : st.cfg.top_k;
    auto* work = static_cast<HsWork*>(st.work_buf.dev);
    const auto* rest = static_cast<const float*>(st.rest_buf.dev);
    const size_t x_smem = size_t(H) * sizeof(float);

    for (uint32_t m0 = 0; m0 < M; m0 += kHsMaxT) {
        const uint32_t T = std::min<uint32_t>(kHsMaxT, M - m0);
        const float* x_sub = x + size_t(m0) * H;
        float* l_sub = logits + size_t(m0) * V;
        const uint32_t span_x =
            ::ember::dev::rdna4_wave_pad_x((V + kHsSpan - 1u) / kHsSpan, T, 256u);
        const dim3 spans(span_x, T);

        k_hs_x<<<dim3(T), dim3(256u), x_smem, hs>>>(
            x_sub, H, st.cfg.wht_block, work, st.d_status, (m0 == 0u) ? 1u : 0u);
        launch_score(st, T, l_sub, hs);
        k_hs_pick<<<spans, dim3(256u), 0, hs>>>(l_sub, rest, st.rest_mean, V, H, K, work);
        launch_exact(st, x_sub, l_sub, T, K, hs);

        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) {
            throw std::runtime_error(std::string("head_screen_run: ") + hipGetErrorString(e));
        }
    }
}

} // namespace ember::kern
