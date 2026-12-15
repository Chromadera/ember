// ember — high-bandwidth coalesced hyper-connection kernels (P3b-2a; DESIGN 2.1 HC(S)).
//
// HC pre:
//   n    = rmsnorm_grouped(S)                    [kernels_norm]
//   t    = silu(W_down . n / streams)            k_hc_down_*
//   m    = sigmoid(W_up . t)                     \
//   mix  = mean_s(m_s . n_s)                      k_hc_mix_inject_*
//   inj  = 2 * sigmoid(W_inj . n / streams)      /
// HC post: S[m][s][j] += inj[m][s] * y[m][j]     k_hc_post_*
//
// Weights BF16, activations fp32, accumulation fp32, wave32.
// Coalesced 128-bit (__builtin_nontemporal_load) streaming on weights, zero
// atomics, deterministic fixed-order wave-32 shuffle + LDS tree reductions,
// zero m_lds[streams*H] cap (Flash H=4096 works natively).
#include "ember/kernels.h"

#include "hip_common.h"
#include "wmma_traits.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ember::kern {

#define EMBER_LAUNCH(kern, grid, block, smem, stream, ...)                           \
    do {                                                                            \
        kern<<<(grid), (block), (smem), (stream)>>>(__VA_ARGS__);                    \
        const hipError_t e_ = hipGetLastError();                                     \
        if (e_ != hipSuccess) {                                                      \
            throw std::runtime_error(std::string("HIP launch error at ") + __FILE__ + \
                                     ":" + std::to_string(__LINE__) + ": " #kern    \
                                     ": " + hipGetErrorString(e_));                 \
        }                                                                           \
    } while (0)

namespace {

namespace embdev = ::ember::dev;

constexpr uint32_t kHcBlock = 128; // 4 waves of 32 lanes
constexpr uint32_t kPostScalarBlock = 256;
constexpr uint32_t kMaxLdsR = 4096;

using v4u32_a16 = uint32_t __attribute__((ext_vector_type(4), aligned(16)));
using u16_u2 = uint16_t __attribute__((aligned(2)));

__device__ __forceinline__ bool is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

__device__ __forceinline__ float u32_as_f32(uint32_t bits) {
#ifdef __HIP_DEVICE_COMPILE__
    return __uint_as_float(bits);
#else
    float f;
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
#endif
}

__device__ __forceinline__ uint4 load_u128_nt(const void* p) {
#ifdef __HIP_DEVICE_COMPILE__
    const v4u32_a16 v = __builtin_nontemporal_load(reinterpret_cast<const v4u32_a16*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
#else
    uint4 v;
    __builtin_memcpy(&v, p, 16);
    return v;
#endif
}

__device__ __forceinline__ uint4 load_u128_ca(const void* p) {
    const v4u32_a16 v = *reinterpret_cast<const v4u32_a16*>(p);
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ uint16_t load_u16_nt(const uint16_t* p) {
#ifdef __HIP_DEVICE_COMPILE__
    return __builtin_nontemporal_load(reinterpret_cast<const u16_u2*>(p));
#else
    return *p;
#endif
}

__device__ __forceinline__ float wave_sum32(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ void unpack_bf16x8(const uint4 w, float (&wv)[8]) {
    wv[0] = u32_as_f32(w.x << 16);
    wv[1] = u32_as_f32(w.x & 0xFFFF0000u);
    wv[2] = u32_as_f32(w.y << 16);
    wv[3] = u32_as_f32(w.y & 0xFFFF0000u);
    wv[4] = u32_as_f32(w.z << 16);
    wv[5] = u32_as_f32(w.z & 0xFFFF0000u);
    wv[6] = u32_as_f32(w.w << 16);
    wv[7] = u32_as_f32(w.w & 0xFFFF0000u);
}

__device__ __forceinline__ float dot_f32x8_arr(const float (&wv)[8], const float (&xf)[8]) {
    float a = 0.0f;
    a = fmaf(wv[0], xf[0], a);
    a = fmaf(wv[1], xf[1], a);
    a = fmaf(wv[2], xf[2], a);
    a = fmaf(wv[3], xf[3], a);
    a = fmaf(wv[4], xf[4], a);
    a = fmaf(wv[5], xf[5], a);
    a = fmaf(wv[6], xf[6], a);
    a = fmaf(wv[7], xf[7], a);
    return a;
}

__device__ __forceinline__ float dot_f32x8_ca(const float* p, const float (&wv)[8]) {
    const uint4 x0 = load_u128_ca(p);
    const uint4 x1 = load_u128_ca(p + 4);
    const float xf[8] = {u32_as_f32(x0.x), u32_as_f32(x0.y), u32_as_f32(x0.z), u32_as_f32(x0.w),
                         u32_as_f32(x1.x), u32_as_f32(x1.y), u32_as_f32(x1.z), u32_as_f32(x1.w)};
    return dot_f32x8_arr(wv, xf);
}

// ---------------------------------------------------------------------------
// hc_down: t[m][row] = silu(dot(w_down[row][:], n[m][:]) / streams)
// ---------------------------------------------------------------------------

// Multi-wave per row (BLOCK threads = BLOCK/32 waves per row), BM tokens batched per WG.
// grid = (r, ceil(M / BM))
template <uint32_t BM, uint32_t BLOCK = kHcBlock>
__global__ void __launch_bounds__(BLOCK)
k_hc_down_wg(const uint16_t* __restrict__ w_down, const float* __restrict__ n,
             float* __restrict__ t, uint32_t M, uint32_t streams, uint32_t H, uint32_t r) {
    constexpr uint32_t kWarps = BLOCK >> 5;
    __shared__ float red[kWarps * BM];
    const uint32_t row = blockIdx.x;
    const uint32_t m0 = blockIdx.y * BM;
    if (row >= r || m0 >= M) return;
    const uint32_t bm = (M - m0 < BM) ? (M - m0) : BM;

    const uint32_t H4 = streams * H;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint16_t* wr = w_down + size_t(row) * H4;
    const float* nm0 = n + size_t(m0) * H4;

    float acc[BM];
#pragma unroll
    for (uint32_t bi = 0; bi < BM; ++bi) acc[bi] = 0.0f;

    const bool n_vec_ok = is_aligned16(nm0) && (bm == 1u || ((H4 & 3u) == 0u));
    if (is_aligned16(wr) && n_vec_ok) {
        const uint32_t nvec = H4 >> 3;
        uint32_t v = tid;
        for (; v + BLOCK < nvec; v += 2u * BLOCK) {
            const uint32_t k0 = v << 3;
            const uint32_t k1 = (v + BLOCK) << 3;
            const uint4 w0 = load_u128_nt(wr + k0);
            const uint4 w1 = load_u128_nt(wr + k1);
            float wv0[8];
            float wv1[8];
            unpack_bf16x8(w0, wv0);
            unpack_bf16x8(w1, wv1);
#pragma unroll
            for (uint32_t bi = 0; bi < BM; ++bi) {
                if (bi < bm) {
                    const float* np = nm0 + size_t(bi) * H4;
                    acc[bi] += dot_f32x8_ca(np + k0, wv0);
                    acc[bi] += dot_f32x8_ca(np + k1, wv1);
                }
            }
        }
        for (; v < nvec; v += BLOCK) {
            const uint32_t k0 = v << 3;
            float wv[8];
            unpack_bf16x8(load_u128_nt(wr + k0), wv);
#pragma unroll
            for (uint32_t bi = 0; bi < BM; ++bi) {
                if (bi < bm) {
                    acc[bi] += dot_f32x8_ca(nm0 + size_t(bi) * H4 + k0, wv);
                }
            }
        }
        for (uint32_t i = (nvec << 3) + tid; i < H4; i += BLOCK) {
            const float wval = embdev::bf16_to_f32(load_u16_nt(wr + i));
#pragma unroll
            for (uint32_t bi = 0; bi < BM; ++bi) {
                if (bi < bm) acc[bi] = fmaf(wval, nm0[size_t(bi) * H4 + i], acc[bi]);
            }
        }
    } else {
        for (uint32_t i = tid; i < H4; i += BLOCK) {
            const float wval = embdev::bf16_to_f32(load_u16_nt(wr + i));
#pragma unroll
            for (uint32_t bi = 0; bi < BM; ++bi) {
                if (bi < bm) acc[bi] = fmaf(wval, nm0[size_t(bi) * H4 + i], acc[bi]);
            }
        }
    }

#pragma unroll
    for (uint32_t bi = 0; bi < BM; ++bi) {
        acc[bi] = wave_sum32(acc[bi]);
    }
    if (lane == 0u) {
#pragma unroll
        for (uint32_t bi = 0; bi < BM; ++bi) {
            red[warp * BM + bi] = acc[bi];
        }
    }
    __syncthreads();

    if (tid < bm) {
        float sum = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < kWarps; ++w) {
            sum += red[w * BM + tid];
        }
        t[size_t(m0 + tid) * r + row] = embdev::silu_f32(sum / float(streams));
    }
}

// Multi-row M=1 fast path: processes 2 output rows per 256-thread WG (8 waves),
// loading n[k0..k0+7] ONCE into registers and dotting against both rows of w_down.
// Cuts FP32 activation L1/L2 bandwidth in half and doubles nontemporal weight MLP.
// grid = (r / 2, 1), deterministic fixed-order wave32 + 8-wave LDS reduction.
template <uint32_t BLOCK = 256u>
__global__ void __launch_bounds__(BLOCK)
k_hc_down_m1_r2(const uint16_t* __restrict__ w_down, const float* __restrict__ n,
                float* __restrict__ t, uint32_t streams, uint32_t H, uint32_t r) {
    constexpr uint32_t kWarps = BLOCK >> 5;
    __shared__ float red[kWarps * 2u];
    const uint32_t row0 = blockIdx.x * 2u;
    const uint32_t row1 = row0 + 1u;
    if (row0 >= r) return;
    const bool has1 = (row1 < r);

    const uint32_t H4 = streams * H;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint16_t* wr0 = w_down + size_t(row0) * H4;
    const uint16_t* wr1 = has1 ? (w_down + size_t(row1) * H4) : wr0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (is_aligned16(wr0) && (!has1 || is_aligned16(wr1)) && is_aligned16(n)) {
        const uint32_t nvec = H4 >> 3;
        for (uint32_t v = tid; v < nvec; v += BLOCK) {
            const uint32_t k0 = v << 3;
            const uint4 w0 = load_u128_nt(wr0 + k0);
            const uint4 w1 = has1 ? load_u128_nt(wr1 + k0) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 x0 = load_u128_ca(n + k0);
            const uint4 x1 = load_u128_ca(n + k0 + 4);
            const float xf[8] = {u32_as_f32(x0.x), u32_as_f32(x0.y), u32_as_f32(x0.z),
                                 u32_as_f32(x0.w), u32_as_f32(x1.x), u32_as_f32(x1.y),
                                 u32_as_f32(x1.z), u32_as_f32(x1.w)};
            float wv0[8];
            unpack_bf16x8(w0, wv0);
            acc0 += dot_f32x8_arr(wv0, xf);
            if (has1) {
                float wv1[8];
                unpack_bf16x8(w1, wv1);
                acc1 += dot_f32x8_arr(wv1, xf);
            }
        }
        for (uint32_t i = (nvec << 3) + tid; i < H4; i += BLOCK) {
            const float nv = n[i];
            acc0 = fmaf(embdev::bf16_to_f32(load_u16_nt(wr0 + i)), nv, acc0);
            if (has1) acc1 = fmaf(embdev::bf16_to_f32(load_u16_nt(wr1 + i)), nv, acc1);
        }
    } else {
        for (uint32_t i = tid; i < H4; i += BLOCK) {
            const float nv = n[i];
            acc0 = fmaf(embdev::bf16_to_f32(load_u16_nt(wr0 + i)), nv, acc0);
            if (has1) acc1 = fmaf(embdev::bf16_to_f32(load_u16_nt(wr1 + i)), nv, acc1);
        }
    }

    acc0 = wave_sum32(acc0);
    if (has1) acc1 = wave_sum32(acc1);
    if (lane == 0u) {
        red[warp * 2u + 0u] = acc0;
        red[warp * 2u + 1u] = acc1;
    }
    __syncthreads();

    if (tid < 2u) {
        if (tid == 0u || has1) {
            float sum = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < kWarps; ++w) {
                sum += red[w * 2u + tid];
            }
            t[row0 + tid] = embdev::silu_f32(sum / float(streams));
        }
    }
}

// 1 wave (32 lanes) per row, 4 rows per 128-thread WG, BM tokens per WG.
// Used for large M (prefill) or small H4 (< 256).
// grid = (ceil(r / 4), ceil(M / BM))
template <uint32_t BM>
__global__ void __launch_bounds__(kHcBlock)
k_hc_down_wave(const uint16_t* __restrict__ w_down, const float* __restrict__ n,
               float* __restrict__ t, uint32_t M, uint32_t streams, uint32_t H, uint32_t r) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    const uint32_t m0 = blockIdx.y * BM;
    if (row >= r || m0 >= M) return;
    const uint32_t bm = (M - m0 < BM) ? (M - m0) : BM;

    const uint32_t H4 = streams * H;
    const uint16_t* wr = w_down + size_t(row) * H4;
    const float* nm0 = n + size_t(m0) * H4;

    float acc[BM];
#pragma unroll
    for (uint32_t bi = 0; bi < BM; ++bi) acc[bi] = 0.0f;

    const bool n_vec_ok = is_aligned16(nm0) && (bm == 1u || ((H4 & 3u) == 0u));
    if (is_aligned16(wr) && n_vec_ok) {
        const uint32_t nvec = H4 >> 3;
        for (uint32_t v = lane; v < nvec; v += 32u) {
            const uint32_t k0 = v << 3;
            float wv[8];
            unpack_bf16x8(load_u128_nt(wr + k0), wv);
#pragma unroll
            for (uint32_t bi = 0; bi < BM; ++bi) {
                if (bi < bm) {
                    acc[bi] += dot_f32x8_ca(nm0 + size_t(bi) * H4 + k0, wv);
                }
            }
        }
        for (uint32_t i = (nvec << 3) + lane; i < H4; i += 32u) {
            const float wval = embdev::bf16_to_f32(load_u16_nt(wr + i));
#pragma unroll
            for (uint32_t bi = 0; bi < BM; ++bi) {
                if (bi < bm) acc[bi] = fmaf(wval, nm0[size_t(bi) * H4 + i], acc[bi]);
            }
        }
    } else {
        for (uint32_t i = lane; i < H4; i += 32u) {
            const float wval = embdev::bf16_to_f32(load_u16_nt(wr + i));
#pragma unroll
            for (uint32_t bi = 0; bi < BM; ++bi) {
                if (bi < bm) acc[bi] = fmaf(wval, nm0[size_t(bi) * H4 + i], acc[bi]);
            }
        }
    }

#pragma unroll
    for (uint32_t bi = 0; bi < BM; ++bi) {
        acc[bi] = wave_sum32(acc[bi]);
    }
    if (lane == 0u) {
        const float inv_s = 1.0f / float(streams);
#pragma unroll
        for (uint32_t bi = 0; bi < BM; ++bi) {
            if (bi < bm) {
                t[size_t(m0 + bi) * r + row] = embdev::silu_f32(acc[bi] * inv_s);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// hc_mix_inject:
//   mix[m][j] = mean_s(sigmoid(dot(w_up[s*H+j], t[m])) * n[m][s*H+j])
//   inj[m][s] = 2 * sigmoid(dot(w_inj[s], n[m]) / streams)
//
// Single launch, zero m_lds[streams*H] buffer:
//   grid = (n_mix_blocks + streams, ceil(M / BM))
//   bx < n_mix_blocks: 4 waves per WG, 1 column j per wave, t[m] in LDS (if r <= 4096)
//   bx >= n_mix_blocks: s = bx - n_mix_blocks, 128 threads over H4
// ---------------------------------------------------------------------------

template <uint32_t BM, bool USE_LDS>
__global__ void __launch_bounds__(kHcBlock)
k_hc_mix_inject(const uint16_t* __restrict__ w_up, const uint16_t* __restrict__ w_inj,
                const float* __restrict__ t, const float* __restrict__ n,
                float* __restrict__ mix, float* __restrict__ inj, uint32_t M, uint32_t streams,
                uint32_t H, uint32_t r, uint32_t r_pad, uint32_t n_mix_blocks) {
    extern __shared__ float smem[];
    const uint32_t m0 = blockIdx.y * BM;
    if (m0 >= M) return;
    const uint32_t bm = (M - m0 < BM) ? (M - m0) : BM;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t H4 = streams * H;

    if (blockIdx.x < n_mix_blocks) {
        if constexpr (USE_LDS) {
            for (uint32_t bi = 0; bi < bm; ++bi) {
                const float* ts = t + size_t(m0 + bi) * r;
                float* td = smem + size_t(bi) * r_pad;
                for (uint32_t i = tid; i < r; i += kHcBlock) {
                    td[i] = ts[i];
                }
            }
            __syncthreads();
        }

        const uint32_t j = blockIdx.x * 4u + warp;
        if (j >= H) return;

        float mix_sum[BM];
#pragma unroll
        for (uint32_t bi = 0; bi < BM; ++bi) mix_sum[bi] = 0.0f;

        const uint32_t nvec = r >> 3;
        const bool t_glob_aligned =
            USE_LDS ? true : (is_aligned16(t + size_t(m0) * r) && (bm == 1u || ((r & 3u) == 0u)));

        for (uint32_t s = 0; s < streams; ++s) {
            const uint32_t row_up = s * H + j;
            const uint16_t* wr = w_up + size_t(row_up) * r;

            float acc[BM];
#pragma unroll
            for (uint32_t bi = 0; bi < BM; ++bi) acc[bi] = 0.0f;

            if (is_aligned16(wr) && t_glob_aligned) {
                for (uint32_t v = lane; v < nvec; v += 32u) {
                    const uint32_t k0 = v << 3;
                    float wv[8];
                    unpack_bf16x8(load_u128_nt(wr + k0), wv);
#pragma unroll
                    for (uint32_t bi = 0; bi < BM; ++bi) {
                        if (bi < bm) {
                            const float* tp = USE_LDS ? (smem + size_t(bi) * r_pad + k0)
                                                      : (t + size_t(m0 + bi) * r + k0);
                            acc[bi] += dot_f32x8_ca(tp, wv);
                        }
                    }
                }
                for (uint32_t i = (nvec << 3) + lane; i < r; i += 32u) {
                    const float wval = embdev::bf16_to_f32(load_u16_nt(wr + i));
#pragma unroll
                    for (uint32_t bi = 0; bi < BM; ++bi) {
                        if (bi < bm) {
                            const float tv =
                                USE_LDS ? smem[size_t(bi) * r_pad + i] : t[size_t(m0 + bi) * r + i];
                            acc[bi] = fmaf(wval, tv, acc[bi]);
                        }
                    }
                }
            } else {
                for (uint32_t i = lane; i < r; i += 32u) {
                    const float wval = embdev::bf16_to_f32(load_u16_nt(wr + i));
#pragma unroll
                    for (uint32_t bi = 0; bi < BM; ++bi) {
                        if (bi < bm) {
                            const float tv =
                                USE_LDS ? smem[size_t(bi) * r_pad + i] : t[size_t(m0 + bi) * r + i];
                            acc[bi] = fmaf(wval, tv, acc[bi]);
                        }
                    }
                }
            }

#pragma unroll
            for (uint32_t bi = 0; bi < BM; ++bi) {
                acc[bi] = wave_sum32(acc[bi]);
            }
            if (lane == 0u) {
#pragma unroll
                for (uint32_t bi = 0; bi < BM; ++bi) {
                    if (bi < bm) {
                        const float m_val = embdev::sigmoid_f32(acc[bi]);
                        mix_sum[bi] += m_val * n[size_t(m0 + bi) * H4 + row_up];
                    }
                }
            }
        }

        if (lane == 0u) {
#pragma unroll
            for (uint32_t bi = 0; bi < BM; ++bi) {
                if (bi < bm) {
                    mix[size_t(m0 + bi) * H + j] = mix_sum[bi] / float(streams);
                }
            }
        }
    } else {
        const uint32_t s = blockIdx.x - n_mix_blocks;
        if (s >= streams) return;

        const uint16_t* wr = w_inj + size_t(s) * H4;
        const float* nm0 = n + size_t(m0) * H4;

        float part[BM];
#pragma unroll
        for (uint32_t bi = 0; bi < BM; ++bi) part[bi] = 0.0f;

        const bool n_vec_ok = is_aligned16(nm0) && (bm == 1u || ((H4 & 3u) == 0u));
        if (is_aligned16(wr) && n_vec_ok) {
            const uint32_t nvec = H4 >> 3;
            for (uint32_t v = tid; v < nvec; v += kHcBlock) {
                const uint32_t k0 = v << 3;
                float wv[8];
                unpack_bf16x8(load_u128_nt(wr + k0), wv);
#pragma unroll
                for (uint32_t bi = 0; bi < BM; ++bi) {
                    if (bi < bm) {
                        part[bi] += dot_f32x8_ca(nm0 + size_t(bi) * H4 + k0, wv);
                    }
                }
            }
            for (uint32_t i = (nvec << 3) + tid; i < H4; i += kHcBlock) {
                const float wval = embdev::bf16_to_f32(load_u16_nt(wr + i));
#pragma unroll
                for (uint32_t bi = 0; bi < BM; ++bi) {
                    if (bi < bm) part[bi] = fmaf(wval, nm0[size_t(bi) * H4 + i], part[bi]);
                }
            }
        } else {
            for (uint32_t i = tid; i < H4; i += kHcBlock) {
                const float wval = embdev::bf16_to_f32(load_u16_nt(wr + i));
#pragma unroll
                for (uint32_t bi = 0; bi < BM; ++bi) {
                    if (bi < bm) part[bi] = fmaf(wval, nm0[size_t(bi) * H4 + i], part[bi]);
                }
            }
        }

#pragma unroll
        for (uint32_t bi = 0; bi < BM; ++bi) {
            part[bi] = wave_sum32(part[bi]);
        }
        if (lane == 0u) {
#pragma unroll
            for (uint32_t bi = 0; bi < BM; ++bi) {
                smem[warp * BM + bi] = part[bi];
            }
        }
        __syncthreads();

        if (tid < bm) {
            const float sum =
                smem[0 * BM + tid] + smem[1 * BM + tid] + smem[2 * BM + tid] + smem[3 * BM + tid];
            inj[size_t(m0 + tid) * streams + s] = 2.0f * embdev::sigmoid_f32(sum / float(streams));
        }
    }
}

// ---------------------------------------------------------------------------
// hc_post: S[m][s][j] += inj[m][s] * y[m][j]
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(kHcBlock)
k_hc_post_vec4(float4* __restrict__ S, const float* __restrict__ inj,
               const float4* __restrict__ y, uint32_t M, uint32_t streams, uint32_t H4_vec) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t s = blockIdx.y;
    const uint32_t j = blockIdx.z * kHcBlock + threadIdx.x;
    if (j >= H4_vec) return;

    const float sc = inj[size_t(m) * streams + s];
    const size_t s_idx = (size_t(m) * streams + s) * H4_vec + j;
    const size_t y_idx = size_t(m) * H4_vec + j;
    float4 sv = S[s_idx];
    const float4 yv = y[y_idx];
    sv.x += sc * yv.x;
    sv.y += sc * yv.y;
    sv.z += sc * yv.z;
    sv.w += sc * yv.w;
    S[s_idx] = sv;
}

__global__ void __launch_bounds__(kPostScalarBlock)
k_hc_post_scalar(float* __restrict__ S, const float* __restrict__ inj,
                 const float* __restrict__ y, uint32_t M, uint32_t streams, uint32_t H) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t s = blockIdx.y;
    const uint32_t j = blockIdx.z * kPostScalarBlock + threadIdx.x;
    if (j >= H) return;
    S[(size_t(m) * streams + s) * H + j] += inj[size_t(m) * streams + s] * y[size_t(m) * H + j];
}

// Zero-LDS, zero-barrier register-cached fast path for BM in {1,2,4,8},
// r <= 256 * PASSES, (r & 7) == 0, 16B-aligned w_up and t.
// Inject blocks are scheduled FIRST (blockIdx.x < streams) so the long-K
// w_inj reductions overlap completely with the mix blocks instead of trailing.
// Each mix lane holds 8*PASSES floats of t[m0..m0+bm) in registers and sweeps
// streams in 2-stream pairs to hide DRAM latency and preserve DRAM locality.
// Inject branch preserves exact 128-thread 4-wave reduction order for bit-exact
// M=1 == M=2..8 multislot parity regardless of BLOCK (64, 128, or 256).
template <uint32_t BLOCK, uint32_t PASSES = 1u, uint32_t BM = 1u>
__global__ void __launch_bounds__(BLOCK)
k_hc_mix_inject_reg(const uint16_t* __restrict__ w_up, const uint16_t* __restrict__ w_inj,
                    const float* __restrict__ t, const float* __restrict__ n,
                    float* __restrict__ mix, float* __restrict__ inj, uint32_t M,
                    uint32_t streams, uint32_t H, uint32_t r) {
    __shared__ float red[4u * BM];
    const uint32_t m0 = blockIdx.y * BM;
    if (m0 >= M) return;
    const uint32_t bm = (M - m0 < BM) ? (M - m0) : BM;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t H4 = streams * H;

    if (blockIdx.x < streams) {
        const uint32_t s = blockIdx.x;
        const uint16_t* wr = w_inj + size_t(s) * H4;
        const float* nm0 = n + size_t(m0) * H4;
        const bool vec_ok =
            is_aligned16(wr) && is_aligned16(nm0) && (bm == 1u || ((H4 & 3u) == 0u));
        const uint32_t nvec = H4 >> 3;

        if constexpr (BLOCK == 64u && BM == 1u) {
            // Simulate exact 128-thread (4-wave) reduction using 2 virtual passes per thread.
            float part0 = 0.0f;
            float part1 = 0.0f;
            if (vec_ok) {
                uint32_t v = tid;
                for (; v + 64u < nvec; v += kHcBlock) {
                    const uint32_t k0 = v << 3;
                    const uint32_t k1 = (v + 64u) << 3;
                    const uint4 w0 = load_u128_nt(wr + k0);
                    const uint4 w1 = load_u128_nt(wr + k1);
                    float wv0[8];
                    float wv1[8];
                    unpack_bf16x8(w0, wv0);
                    unpack_bf16x8(w1, wv1);
                    part0 += dot_f32x8_ca(nm0 + k0, wv0);
                    part1 += dot_f32x8_ca(nm0 + k1, wv1);
                }
                if (v < nvec) {
                    const uint32_t k0 = v << 3;
                    float wv[8];
                    unpack_bf16x8(load_u128_nt(wr + k0), wv);
                    part0 += dot_f32x8_ca(nm0 + k0, wv);
                }
                for (uint32_t i = (nvec << 3) + tid; i < H4; i += kHcBlock) {
                    part0 = fmaf(embdev::bf16_to_f32(load_u16_nt(wr + i)), nm0[i], part0);
                }
                for (uint32_t i = (nvec << 3) + tid + 64u; i < H4; i += kHcBlock) {
                    part1 = fmaf(embdev::bf16_to_f32(load_u16_nt(wr + i)), nm0[i], part1);
                }
            } else {
                for (uint32_t i = tid; i < H4; i += kHcBlock) {
                    part0 = fmaf(embdev::bf16_to_f32(load_u16_nt(wr + i)), nm0[i], part0);
                }
                for (uint32_t i = tid + 64u; i < H4; i += kHcBlock) {
                    part1 = fmaf(embdev::bf16_to_f32(load_u16_nt(wr + i)), nm0[i], part1);
                }
            }
            part0 = wave_sum32(part0);
            part1 = wave_sum32(part1);
            if (lane == 0u) {
                red[warp] = part0;
                red[warp + 2u] = part1;
            }
        } else {
            if (tid < kHcBlock) {
                float part[BM];
#pragma unroll
                for (uint32_t bi = 0u; bi < BM; ++bi) part[bi] = 0.0f;
                if (vec_ok) {
                    uint32_t v = tid;
                    for (; v + kHcBlock < nvec; v += 2u * kHcBlock) {
                        const uint32_t k0 = v << 3;
                        const uint32_t k1 = (v + kHcBlock) << 3;
                        const uint4 w0 = load_u128_nt(wr + k0);
                        const uint4 w1 = load_u128_nt(wr + k1);
                        float wv0[8];
                        float wv1[8];
                        unpack_bf16x8(w0, wv0);
                        unpack_bf16x8(w1, wv1);
#pragma unroll
                        for (uint32_t bi = 0u; bi < BM; ++bi) {
                            if (bi < bm) {
                                const float* np = nm0 + size_t(bi) * H4;
                                part[bi] += dot_f32x8_ca(np + k0, wv0);
                                part[bi] += dot_f32x8_ca(np + k1, wv1);
                            }
                        }
                    }
                    for (; v < nvec; v += kHcBlock) {
                        const uint32_t k0 = v << 3;
                        float wv[8];
                        unpack_bf16x8(load_u128_nt(wr + k0), wv);
#pragma unroll
                        for (uint32_t bi = 0u; bi < BM; ++bi) {
                            if (bi < bm) {
                                part[bi] += dot_f32x8_ca(nm0 + size_t(bi) * H4 + k0, wv);
                            }
                        }
                    }
                    for (uint32_t i = (nvec << 3) + tid; i < H4; i += kHcBlock) {
                        const float wval = embdev::bf16_to_f32(load_u16_nt(wr + i));
#pragma unroll
                        for (uint32_t bi = 0u; bi < BM; ++bi) {
                            if (bi < bm) part[bi] = fmaf(wval, nm0[size_t(bi) * H4 + i], part[bi]);
                        }
                    }
                } else {
                    for (uint32_t i = tid; i < H4; i += kHcBlock) {
                        const float wval = embdev::bf16_to_f32(load_u16_nt(wr + i));
#pragma unroll
                        for (uint32_t bi = 0u; bi < BM; ++bi) {
                            if (bi < bm) part[bi] = fmaf(wval, nm0[size_t(bi) * H4 + i], part[bi]);
                        }
                    }
                }
#pragma unroll
                for (uint32_t bi = 0u; bi < BM; ++bi) {
                    part[bi] = wave_sum32(part[bi]);
                }
                if (lane == 0u) {
#pragma unroll
                    for (uint32_t bi = 0u; bi < BM; ++bi) {
                        red[warp * BM + bi] = part[bi];
                    }
                }
            }
        }
        __syncthreads();

        if (tid < bm) {
            const float sum =
                red[0 * BM + tid] + red[1 * BM + tid] + red[2 * BM + tid] + red[3 * BM + tid];
            inj[size_t(m0 + tid) * streams + s] = 2.0f * embdev::sigmoid_f32(sum / float(streams));
        }
        return;
    }

    constexpr uint32_t kWarpsPerWg = BLOCK >> 5;
    const uint32_t mix_blk = blockIdx.x - streams;
    const uint32_t j = mix_blk * kWarpsPerWg + warp;
    if (j >= H) return;

    const uint32_t nvec = r >> 3; // <= 32 * PASSES
    float tv[BM][PASSES][8];
#pragma unroll
    for (uint32_t bi = 0u; bi < BM; ++bi) {
        if (bi < bm) {
            const float* tb = t + size_t(m0 + bi) * r;
#pragma unroll
            for (uint32_t p = 0u; p < PASSES; ++p) {
                const uint32_t v = lane + p * 32u;
                if (v < nvec) {
                    const uint32_t k0 = v << 3;
                    const uint4 x0 = load_u128_ca(tb + k0);
                    const uint4 x1 = load_u128_ca(tb + k0 + 4);
                    tv[bi][p][0] = u32_as_f32(x0.x);
                    tv[bi][p][1] = u32_as_f32(x0.y);
                    tv[bi][p][2] = u32_as_f32(x0.z);
                    tv[bi][p][3] = u32_as_f32(x0.w);
                    tv[bi][p][4] = u32_as_f32(x1.x);
                    tv[bi][p][5] = u32_as_f32(x1.y);
                    tv[bi][p][6] = u32_as_f32(x1.z);
                    tv[bi][p][7] = u32_as_f32(x1.w);
                }
            }
        }
    }

    float mix_sum[BM];
#pragma unroll
    for (uint32_t bi = 0u; bi < BM; ++bi) mix_sum[bi] = 0.0f;

    uint32_t s = 0u;
    if constexpr (PASSES == 1u || BM <= 4u) {
        for (; s + 1u < streams; s += 2u) {
            const uint32_t row_up0 = s * H + j;
            const uint32_t row_up1 = (s + 1u) * H + j;
            const uint16_t* wr0 = w_up + size_t(row_up0) * r;
            const uint16_t* wr1 = w_up + size_t(row_up1) * r;
            float acc0[BM], acc1[BM];
#pragma unroll
            for (uint32_t bi = 0u; bi < BM; ++bi) {
                acc0[bi] = 0.0f;
                acc1[bi] = 0.0f;
            }
#pragma unroll
            for (uint32_t p = 0u; p < PASSES; ++p) {
                const uint32_t v = lane + p * 32u;
                if (v < nvec) {
                    const uint4 rw0 = load_u128_nt(wr0 + (v << 3));
                    const uint4 rw1 = load_u128_nt(wr1 + (v << 3));
                    float wv0[8], wv1[8];
                    unpack_bf16x8(rw0, wv0);
                    unpack_bf16x8(rw1, wv1);
#pragma unroll
                    for (uint32_t bi = 0u; bi < BM; ++bi) {
                        if (bi < bm) {
                            acc0[bi] += dot_f32x8_arr(wv0, tv[bi][p]);
                            acc1[bi] += dot_f32x8_arr(wv1, tv[bi][p]);
                        }
                    }
                }
            }
#pragma unroll
            for (uint32_t bi = 0u; bi < BM; ++bi) {
                acc0[bi] = wave_sum32(acc0[bi]);
                acc1[bi] = wave_sum32(acc1[bi]);
            }
            if (lane == 0u) {
#pragma unroll
                for (uint32_t bi = 0u; bi < BM; ++bi) {
                    if (bi < bm) {
                        const float m0v = embdev::sigmoid_f32(acc0[bi]);
                        const float m1v = embdev::sigmoid_f32(acc1[bi]);
                        const size_t nbase = size_t(m0 + bi) * H4;
                        mix_sum[bi] += m0v * n[nbase + row_up0];
                        mix_sum[bi] += m1v * n[nbase + row_up1];
                    }
                }
            }
        }
    }
    for (; s < streams; ++s) {
        const uint32_t row_up = s * H + j;
        const uint16_t* wr = w_up + size_t(row_up) * r;
        float acc[BM];
#pragma unroll
        for (uint32_t bi = 0u; bi < BM; ++bi) acc[bi] = 0.0f;
#pragma unroll
        for (uint32_t p = 0u; p < PASSES; ++p) {
            const uint32_t v = lane + p * 32u;
            if (v < nvec) {
                float wv[8];
                unpack_bf16x8(load_u128_nt(wr + (v << 3)), wv);
#pragma unroll
                for (uint32_t bi = 0u; bi < BM; ++bi) {
                    if (bi < bm) {
                        acc[bi] += dot_f32x8_arr(wv, tv[bi][p]);
                    }
                }
            }
        }
#pragma unroll
        for (uint32_t bi = 0u; bi < BM; ++bi) {
            acc[bi] = wave_sum32(acc[bi]);
        }
        if (lane == 0u) {
#pragma unroll
            for (uint32_t bi = 0u; bi < BM; ++bi) {
                if (bi < bm) {
                    const float m_val = embdev::sigmoid_f32(acc[bi]);
                    mix_sum[bi] += m_val * n[size_t(m0 + bi) * H4 + row_up];
                }
            }
        }
    }
    if (lane == 0u) {
        const float inv_s = 1.0f / float(streams);
#pragma unroll
        for (uint32_t bi = 0u; bi < BM; ++bi) {
            if (bi < bm) {
                mix[size_t(m0 + bi) * H + j] = mix_sum[bi] * inv_s;
            }
        }
    }
}

template <uint32_t BM>
void launch_mix_inject(hipStream_t hs, const uint16_t* w_up, const uint16_t* w_inj, const float* t,
                       const float* n, float* mix, float* inj, uint32_t M, uint32_t streams,
                       uint32_t H, uint32_t r) {
    if constexpr (BM == 1u || BM == 2u || BM == 4u || BM == 8u) {
        if (r <= 512u && (r & 7u) == 0u &&
            (reinterpret_cast<uintptr_t>(w_up) & 15u) == 0u &&
            (reinterpret_cast<uintptr_t>(t) & 15u) == 0u) {
            constexpr uint32_t kRegBlock = 256u;
            constexpr uint32_t kRegWarps = kRegBlock >> 5;
            const uint32_t n_mix_blocks = (H + kRegWarps - 1u) / kRegWarps;
            const uint32_t grid_y = (M + BM - 1u) / BM;
            const uint32_t grid_x =
                embdev::rdna4_wave_pad_x(n_mix_blocks + streams, grid_y, kRegBlock);
            if (r <= 256u) {
                EMBER_LAUNCH((k_hc_mix_inject_reg<kRegBlock, 1u, BM>), dim3(grid_x, grid_y),
                             dim3(kRegBlock), 0, hs, w_up, w_inj, t, n, mix, inj, M, streams, H,
                             r);
            } else {
                EMBER_LAUNCH((k_hc_mix_inject_reg<kRegBlock, 2u, BM>), dim3(grid_x, grid_y),
                             dim3(kRegBlock), 0, hs, w_up, w_inj, t, n, mix, inj, M, streams, H,
                             r);
            }
            return;
        }
    }
    const uint32_t n_mix_blocks = (H + 3u) / 4u;
    const uint32_t grid_y = (M + BM - 1u) / BM;
    const uint32_t grid_x = embdev::rdna4_wave_pad_x(n_mix_blocks + streams, grid_y, kHcBlock);
    const uint32_t r_pad = (r + 3u) & ~3u;
    const bool use_lds = (r <= kMaxLdsR);
    const size_t smem_mix = use_lds ? (size_t(BM) * r_pad * sizeof(float)) : 0u;
    const size_t smem_inj = size_t(4) * BM * sizeof(float);
    const size_t smem = std::max(smem_mix, smem_inj);
    if constexpr (BM == 1u) {
        if (!use_lds) {
            EMBER_LAUNCH((k_hc_mix_inject<1u, false>), dim3(grid_x, grid_y), dim3(kHcBlock), smem,
                         hs, w_up, w_inj, t, n, mix, inj, M, streams, H, r, r_pad, n_mix_blocks);
            return;
        }
    }
    EMBER_LAUNCH((k_hc_mix_inject<BM, true>), dim3(grid_x, grid_y), dim3(kHcBlock), smem, hs, w_up,
                 w_inj, t, n, mix, inj, M, streams, H, r, r_pad, n_mix_blocks);
}

// ---------------------------------------------------------------------------
// Prefill 2-term lossless BF16-WMMA kernels (M >= 16, P3c-1)
//
// Weights w_down / w_up are exact BF16; FP32 activations x are split into
// x_hi = (__bf16)x and x_lo = (__bf16)(x - float(x_hi)) (~16-bit mantissa,
// ~1e-5 max rel error vs FP32 ref) while loading W into LDS and WMMA B
// fragments ONLY ONCE per K-tile. 64x64x32 double-buffered XOR-swizzled LDS
// (24 KiB), 128 threads (2x2 wave32), zero atomics, deterministic K order.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void store_u128_lds(void* dst, uint4 v) {
    *reinterpret_cast<v4u32_a16*>(dst) = v4u32_a16{v.x, v.y, v.z, v.w};
}

__device__ __forceinline__ void sched_barrier_hc() {
#ifdef __HIP_DEVICE_COMPILE__
    __builtin_amdgcn_sched_barrier(0);
#endif
}

__device__ __forceinline__ void split_f32_2bf16(float x, uint16_t& hi, uint16_t& lo) {
    const __bf16 bh = (__bf16)x;
    const __bf16 bl = (__bf16)(x - float(bh));
    __builtin_memcpy(&hi, &bh, 2);
    __builtin_memcpy(&lo, &bl, 2);
}

__device__ __forceinline__ void split_f32x8_2bf16(uint4 a0, uint4 a1, uint4& hi, uint4& lo) {
    auto pack2 = [](uint32_t u0, uint32_t u1, uint32_t& h, uint32_t& l) {
        uint16_t h0, l0, h1, l1;
        split_f32_2bf16(u32_as_f32(u0), h0, l0);
        split_f32_2bf16(u32_as_f32(u1), h1, l1);
        h = uint32_t(h0) | (uint32_t(h1) << 16);
        l = uint32_t(l0) | (uint32_t(l1) << 16);
    };
    pack2(a0.x, a0.y, hi.x, lo.x);
    pack2(a0.z, a0.w, hi.y, lo.y);
    pack2(a1.x, a1.y, hi.z, lo.z);
    pack2(a1.z, a1.w, hi.w, lo.w);
}

__device__ __forceinline__ void hc_mma_64x64_2term(const __bf16* __restrict__ sA_hi,
                                                   const __bf16* __restrict__ sA_lo,
                                                   const __bf16* __restrict__ sW,
                                                   ::ember::dev::wmma::floatx8 (&acc)[2][2],
                                                   uint32_t warp_m, uint32_t warp_n,
                                                   uint32_t lane) {
    using namespace ::ember::dev::wmma;
    const uint32_t arow = warp_m * 32u + (lane & 15u);
    const uint32_t brow = warp_n * 32u + (lane & 15u);
#pragma unroll
    for (uint32_t ks = 0; ks < 2u; ++ks) {
        bf16_frag bf0, bf1, af0, af1;
        load_frag_swiz32<__bf16>(bf0, sW, brow + 0u, lane, ks);
        load_frag_swiz32<__bf16>(bf1, sW, brow + 16u, lane, ks);
        load_frag_swiz32<__bf16>(af0, sA_lo, arow + 0u, lane, ks);
        load_frag_swiz32<__bf16>(af1, sA_lo, arow + 16u, lane, ks);
        acc[0][0] = mma_bf16(af0, bf0, acc[0][0]);
        acc[1][0] = mma_bf16(af1, bf0, acc[1][0]);
        acc[0][1] = mma_bf16(af0, bf1, acc[0][1]);
        acc[1][1] = mma_bf16(af1, bf1, acc[1][1]);
        load_frag_swiz32<__bf16>(af0, sA_hi, arow + 0u, lane, ks);
        load_frag_swiz32<__bf16>(af1, sA_hi, arow + 16u, lane, ks);
        acc[0][0] = mma_bf16(af0, bf0, acc[0][0]);
        acc[1][0] = mma_bf16(af1, bf0, acc[1][0]);
        acc[0][1] = mma_bf16(af0, bf1, acc[0][1]);
        acc[1][1] = mma_bf16(af1, bf1, acc[1][1]);
        sched_barrier_hc();
    }
}

__global__ void __launch_bounds__(kHcBlock, 2)
k_hc_down_wmma(const uint16_t* __restrict__ w_down, const float* __restrict__ n,
               float* __restrict__ t, uint32_t M, uint32_t streams, uint32_t H4, uint32_t r) {
    using namespace ::ember::dev::wmma;
    alignas(16) __shared__ __bf16 sW[2][64u * 32u];
    alignas(16) __shared__ __bf16 sA_hi[2][64u * 32u];
    alignas(16) __shared__ __bf16 sA_lo[2][64u * 32u];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t warp_m = warp >> 1; // 0..1
    const uint32_t warp_n = warp & 1u; // 0..1
    const uint32_t m0 = blockIdx.y * 64u;
    const uint32_t n0 = blockIdx.x * 64u;

    const uint32_t ld_row = tid >> 1;  // 0..63
    const uint32_t ld_half = tid & 1u; // 0..1
    const uint32_t c0 = swiz_col32(ld_row, ld_half * 2u + 0u);
    const uint32_t c1 = swiz_col32(ld_row, ld_half * 2u + 1u);
    const uint32_t n_ld = n0 + ld_row;
    const uint32_t m_ld = m0 + ld_row;
    const uint32_t k_off = ld_half * 16u;

    auto load_tile = [&](uint32_t kt, uint4& w0, uint4& w1, uint4& a0, uint4& a1, uint4& a2,
                         uint4& a3) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        if (n_ld < r) {
            const uint16_t* wp = w_down + size_t(n_ld) * H4 + kt + k_off;
            w0 = load_u128_ca(wp + 0);
            w1 = load_u128_ca(wp + 8);
        } else {
            w0 = z;
            w1 = z;
        }
        if (m_ld < M) {
            const float* xp = n + size_t(m_ld) * H4 + kt + k_off;
            a0 = load_u128_ca(xp + 0);
            a1 = load_u128_ca(xp + 4);
            a2 = load_u128_ca(xp + 8);
            a3 = load_u128_ca(xp + 12);
        } else {
            a0 = z;
            a1 = z;
            a2 = z;
            a3 = z;
        }
    };

    auto store_tile = [&](uint32_t b, uint4 w0, uint4 w1, uint4 a0, uint4 a1, uint4 a2, uint4 a3) {
        uint4 hi0, lo0, hi1, lo1;
        split_f32x8_2bf16(a0, a1, hi0, lo0);
        split_f32x8_2bf16(a2, a3, hi1, lo1);
        store_u128_lds(sW[b] + ld_row * 32u + c0, w0);
        store_u128_lds(sW[b] + ld_row * 32u + c1, w1);
        store_u128_lds(sA_hi[b] + ld_row * 32u + c0, hi0);
        store_u128_lds(sA_hi[b] + ld_row * 32u + c1, hi1);
        store_u128_lds(sA_lo[b] + ld_row * 32u + c0, lo0);
        store_u128_lds(sA_lo[b] + ld_row * 32u + c1, lo1);
    };

    {
        uint4 w0, w1, a0, a1, a2, a3;
        load_tile(0u, w0, w1, a0, a1, a2, a3);
        store_tile(0u, w0, w1, a0, a1, a2, a3);
    }
    __syncthreads();

    floatx8 acc[2][2] = {};
    uint32_t buf = 0u;
    for (uint32_t kt = 32u; kt < H4; kt += 32u) {
        uint4 w0, w1, a0, a1, a2, a3;
        load_tile(kt, w0, w1, a0, a1, a2, a3);
        sched_barrier_hc();
        hc_mma_64x64_2term(sA_hi[buf], sA_lo[buf], sW[buf], acc, warp_m, warp_n, lane);
        const uint32_t nxt = buf ^ 1u;
        store_tile(nxt, w0, w1, a0, a1, a2, a3);
        __syncthreads();
        buf = nxt;
    }
    hc_mma_64x64_2term(sA_hi[buf], sA_lo[buf], sW[buf], acc, warp_m, warp_n, lane);

    const float inv_s = 1.0f / float(streams);
    const uint32_t col = warp_n * 32u + acc_col(lane);
#pragma unroll
    for (uint32_t fn = 0; fn < 2u; ++fn) {
        const uint32_t row_out = n0 + col + fn * 16u;
        if (row_out >= r) continue;
#pragma unroll
        for (uint32_t fm = 0; fm < 2u; ++fm) {
#pragma unroll
            for (uint32_t l = 0; l < 8u; ++l) {
                const uint32_t m = m0 + warp_m * 32u + fm * 16u + acc_row(lane, l);
                if (m >= M) continue;
                t[size_t(m) * r + row_out] = embdev::silu_f32(acc[fm][fn][l] * inv_s);
            }
        }
    }
}

union alignas(16) HcMixLds {
    struct {
        alignas(16) __bf16 sW[2][4][32u * 32u];
        alignas(16) __bf16 sA_hi[2][32u * 32u];
        alignas(16) __bf16 sA_lo[2][32u * 32u];
    } k;
    float sig[4][32u * 32u];
};

__global__ void __launch_bounds__(kHcBlock, 2)
k_hc_mix_wmma(const uint16_t* __restrict__ w_up, const float* __restrict__ t,
              const float* __restrict__ n, float* __restrict__ mix, uint32_t M, uint32_t streams,
              uint32_t H, uint32_t r) {
    using namespace ::ember::dev::wmma;
    __shared__ HcMixLds lds;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5; // 0..3 (one stream per wave)
    const uint32_t m0 = blockIdx.y * 32u;
    const uint32_t j0 = blockIdx.x * 32u;
    const uint32_t H4 = streams * H;

    // Activation tile: 32 M rows x 32 K columns, split into hi/lo BF16 once per K tile
    // and shared by all four stream waves (no per-stream reload/split).
    const uint32_t t_row = tid >> 2;   // 0..31
    const uint32_t t_chunk = tid & 3u; // 0..3 (8 K floats each)
    const uint32_t t_col = swiz_col32(t_row, t_chunk);
    const uint32_t m_t = m0 + t_row;

    // Weight tile: each wave loads its own stream's 32 N rows.
    const uint32_t w_row = lane;
    const uint32_t j_w = j0 + w_row;
    const uint32_t w_col0 = swiz_col32(w_row, 0u);
    const uint32_t w_col1 = swiz_col32(w_row, 1u);
    const uint32_t w_col2 = swiz_col32(w_row, 2u);
    const uint32_t w_col3 = swiz_col32(w_row, 3u);

    float mix_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t s0 = 0u; s0 < streams; s0 += 4u) {
        const uint32_t s = s0 + wave;
        const bool s_act = s < streams;
        const uint16_t* ws_base = w_up + size_t(s_act ? s : 0u) * H * r;

        auto load_tile_t = [&](uint32_t kt, uint4& hi, uint4& lo) {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            if (m_t < M) {
                const float* xp = t + size_t(m_t) * r + kt + t_chunk * 8u;
                const uint4 a0 = load_u128_ca(xp + 0);
                const uint4 a1 = load_u128_ca(xp + 4);
                split_f32x8_2bf16(a0, a1, hi, lo);
            } else {
                hi = z;
                lo = z;
            }
        };

        auto load_tile_w = [&](uint32_t kt, uint4& w0, uint4& w1, uint4& w2, uint4& w3) {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            if (s_act && j_w < H) {
                const uint16_t* wp = ws_base + size_t(j_w) * r + kt;
                w0 = load_u128_ca(wp + 0);
                w1 = load_u128_ca(wp + 8);
                w2 = load_u128_ca(wp + 16);
                w3 = load_u128_ca(wp + 24);
            } else {
                w0 = z;
                w1 = z;
                w2 = z;
                w3 = z;
            }
        };

        auto store_tile = [&](uint32_t b, uint4 hi, uint4 lo, uint4 w0, uint4 w1, uint4 w2,
                              uint4 w3) {
            const uint32_t aoff = t_row * 32u + t_col;
            store_u128_lds(lds.k.sA_hi[b] + aoff, hi);
            store_u128_lds(lds.k.sA_lo[b] + aoff, lo);
            __bf16* wrow = lds.k.sW[b][wave] + w_row * 32u;
            store_u128_lds(wrow + w_col0, w0);
            store_u128_lds(wrow + w_col1, w1);
            store_u128_lds(wrow + w_col2, w2);
            store_u128_lds(wrow + w_col3, w3);
        };

        {
            uint4 hi, lo, w0, w1, w2, w3;
            load_tile_t(0u, hi, lo);
            load_tile_w(0u, w0, w1, w2, w3);
            store_tile(0u, hi, lo, w0, w1, w2, w3);
        }
        __syncthreads();

        floatx8 acc[2][2] = {};
        uint32_t buf = 0u;
        for (uint32_t kt = 32u; kt < r; kt += 32u) {
            uint4 hi, lo, w0, w1, w2, w3;
            load_tile_t(kt, hi, lo);
            load_tile_w(kt, w0, w1, w2, w3);
            sched_barrier_hc();
            hc_mma_64x64_2term(lds.k.sA_hi[buf], lds.k.sA_lo[buf], lds.k.sW[buf][wave], acc, 0u,
                               0u, lane);
            const uint32_t nxt = buf ^ 1u;
            store_tile(nxt, hi, lo, w0, w1, w2, w3);
            __syncthreads();
            buf = nxt;
        }
        hc_mma_64x64_2term(lds.k.sA_hi[buf], lds.k.sA_lo[buf], lds.k.sW[buf][wave], acc, 0u, 0u,
                           lane);

        // All waves must finish reading the K buffers before aliasing LDS as sig[4][32*32].
        __syncthreads();

        if (s_act) {
            const uint32_t col = acc_col(lane);
            float* sigw = lds.sig[wave];
#pragma unroll
            for (uint32_t fm = 0u; fm < 2u; ++fm) {
#pragma unroll
                for (uint32_t fn = 0u; fn < 2u; ++fn) {
                    const uint32_t jl = fn * 16u + col;
#pragma unroll
                    for (uint32_t l = 0u; l < 8u; ++l) {
                        const uint32_t ml = fm * 16u + acc_row(lane, l);
                        sigw[ml * 32u + jl] = embdev::sigmoid_f32(acc[fm][fn][l]);
                    }
                }
            }
        }
        __syncthreads();

        const uint32_t batch_n = (streams - s0 < 4u) ? (streams - s0) : 4u;
#pragma unroll
        for (uint32_t rp = 0u; rp < 8u; ++rp) {
            const uint32_t ml = wave + rp * 4u;
            const uint32_t m = m0 + ml;
            const uint32_t j = j0 + lane;
            float a = mix_acc[rp];
            if (m < M && j < H) {
                for (uint32_t sl = 0u; sl < batch_n; ++sl) {
                    const float mv = lds.sig[sl][ml * 32u + lane];
                    const float nv = n[size_t(m) * H4 + size_t(s0 + sl) * H + j];
                    a = fmaf(mv, nv, a);
                }
            }
            mix_acc[rp] = a;
        }
        if (s0 + 4u < streams) __syncthreads();
    }

    const float inv_s = 1.0f / float(streams);
#pragma unroll
    for (uint32_t rp = 0u; rp < 8u; ++rp) {
        const uint32_t ml = wave + rp * 4u;
        const uint32_t m = m0 + ml;
        const uint32_t j = j0 + lane;
        if (m < M && j < H) {
            mix[size_t(m) * H + j] = mix_acc[rp] * inv_s;
        }
    }
}

// Vectorized inject kernel for prefill: 1 block (256 threads) per token m,
// loads n[m] once per 4-stream chunk and computes exact FP32 dots against w_inj.
__global__ void __launch_bounds__(256)
k_hc_inj_only(const uint16_t* __restrict__ w_inj, const float* __restrict__ n,
              float* __restrict__ inj, uint32_t M, uint32_t streams, uint32_t H4) {
    constexpr uint32_t kSChunk = 4u;
    __shared__ float red[8u * kSChunk];

    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float* nm = n + size_t(m) * H4;
    const bool vec_ok = is_aligned16(nm) && is_aligned16(w_inj) && ((H4 & 7u) == 0u);
    const uint32_t nvec = H4 >> 3;
    const float inv_s = 1.0f / float(streams);

    for (uint32_t s0 = 0u; s0 < streams; s0 += kSChunk) {
        const uint32_t sc = (streams - s0 < kSChunk) ? (streams - s0) : kSChunk;
        float acc[kSChunk] = {};

        if (vec_ok) {
            for (uint32_t v = tid; v < nvec; v += 256u) {
                const uint32_t k0 = v << 3;
                const uint4 x0 = load_u128_ca(nm + k0);
                const uint4 x1 = load_u128_ca(nm + k0 + 4);
                const float xf[8] = {u32_as_f32(x0.x), u32_as_f32(x0.y), u32_as_f32(x0.z),
                                     u32_as_f32(x0.w), u32_as_f32(x1.x), u32_as_f32(x1.y),
                                     u32_as_f32(x1.z), u32_as_f32(x1.w)};
#pragma unroll
                for (uint32_t si = 0; si < kSChunk; ++si) {
                    if (si < sc) {
                        float wv[8];
                        unpack_bf16x8(load_u128_ca(w_inj + size_t(s0 + si) * H4 + k0), wv);
                        float a = acc[si];
                        a = fmaf(wv[0], xf[0], a);
                        a = fmaf(wv[1], xf[1], a);
                        a = fmaf(wv[2], xf[2], a);
                        a = fmaf(wv[3], xf[3], a);
                        a = fmaf(wv[4], xf[4], a);
                        a = fmaf(wv[5], xf[5], a);
                        a = fmaf(wv[6], xf[6], a);
                        a = fmaf(wv[7], xf[7], a);
                        acc[si] = a;
                    }
                }
            }
        } else {
            for (uint32_t i = tid; i < H4; i += 256u) {
                const float xv = nm[i];
#pragma unroll
                for (uint32_t si = 0; si < kSChunk; ++si) {
                    if (si < sc) {
                        const float wv = embdev::bf16_to_f32(w_inj[size_t(s0 + si) * H4 + i]);
                        acc[si] = fmaf(wv, xv, acc[si]);
                    }
                }
            }
        }

#pragma unroll
        for (uint32_t si = 0; si < kSChunk; ++si) {
            acc[si] = wave_sum32(acc[si]);
        }
        if (lane == 0u) {
#pragma unroll
            for (uint32_t si = 0; si < kSChunk; ++si) {
                red[warp * kSChunk + si] = acc[si];
            }
        }
        __syncthreads();

        if (tid < sc) {
            float sum = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < 8u; ++w) sum += red[w * kSChunk + tid];
            inj[size_t(m) * streams + (s0 + tid)] = 2.0f * embdev::sigmoid_f32(sum * inv_s);
        }
        if (s0 + kSChunk < streams) __syncthreads();
    }
}

} // namespace

void hc_down(rt::Device&, rt::StreamHandle s, const void* w_down_bf16, const void* n, void* t,
             uint32_t M, uint32_t streams, uint32_t H, uint32_t r) {
    if (M == 0 || streams == 0 || H == 0 || r == 0) throw std::runtime_error("hc_down: zero dims");
    const uint32_t H4 = streams * H;
    hipStream_t hs = static_cast<hipStream_t>(s);
    const auto* wd = static_cast<const uint16_t*>(w_down_bf16);
    const auto* nf = static_cast<const float*>(n);
    auto* tf = static_cast<float*>(t);

    if (M >= 64u && (H4 & 31u) == 0u &&
        ((reinterpret_cast<uintptr_t>(wd) | reinterpret_cast<uintptr_t>(nf)) & 15u) == 0u) {
        const dim3 grid((r + 63u) / 64u, (M + 63u) / 64u);
        EMBER_LAUNCH(k_hc_down_wmma, grid, dim3(kHcBlock), 0, hs, wd, nf, tf, M, streams, H4, r);
        return;
    }

    if (M == 1u && H4 >= 2048u && r >= 64u) {
        const uint32_t gx = embdev::rdna4_wave_pad_x((r + 1u) / 2u, 1u, 256u);
        EMBER_LAUNCH(k_hc_down_m1_r2<256u>, dim3(gx, 1u), dim3(256u), 0, hs, wd, nf, tf,
                     streams, H, r);
    } else if (M <= 16u && H4 >= 2048u && r >= 64u) {
        const uint32_t gx = embdev::rdna4_wave_pad_x(r, 1u, 256u);
        // Match k_hc_down_m1_r2<256u>'s exact 8-wave reduction order for bit-exact M=1 == M=2..16 parity.
        if (M <= 4u) {
            EMBER_LAUNCH((k_hc_down_wg<4u, 256u>), dim3(gx, 1u), dim3(256u), 0, hs, wd, nf, tf, M,
                         streams, H, r);
        } else if (M <= 8u) {
            EMBER_LAUNCH((k_hc_down_wg<8u, 256u>), dim3(gx, 1u), dim3(256u), 0, hs, wd, nf, tf, M,
                         streams, H, r);
        } else {
            EMBER_LAUNCH((k_hc_down_wg<16u, 256u>), dim3(gx, 1u), dim3(256u), 0, hs, wd, nf, tf, M,
                         streams, H, r);
        }
    } else if (M == 1u && H4 >= 256u) {
        const uint32_t gx = embdev::rdna4_wave_pad_x(r, 1u, kHcBlock);
        EMBER_LAUNCH(k_hc_down_wg<1u>, dim3(gx, 1u), dim3(kHcBlock), 0, hs, wd, nf, tf, M, streams,
                     H, r);
    } else if (M <= 4u && H4 >= 256u) {
        const uint32_t gx = embdev::rdna4_wave_pad_x(r, 1u, kHcBlock);
        EMBER_LAUNCH(k_hc_down_wg<4u>, dim3(gx, 1u), dim3(kHcBlock), 0, hs, wd, nf, tf, M, streams,
                     H, r);
    } else if (M <= 8u && H4 >= 256u) {
        const uint32_t gx = embdev::rdna4_wave_pad_x(r, 1u, kHcBlock);
        EMBER_LAUNCH(k_hc_down_wg<8u>, dim3(gx, 1u), dim3(kHcBlock), 0, hs, wd, nf, tf, M, streams,
                     H, r);
    } else if (M <= 16u && H4 >= 256u) {
        const uint32_t gx = embdev::rdna4_wave_pad_x(r, 1u, kHcBlock);
        EMBER_LAUNCH(k_hc_down_wg<16u>, dim3(gx, 1u), dim3(kHcBlock), 0, hs, wd, nf, tf, M, streams,
                     H, r);
    } else {
        const uint32_t gx = (r + 3u) / 4u;
        const uint32_t gy = (M + 3u) / 4u;
        EMBER_LAUNCH(k_hc_down_wave<4u>, dim3(gx, gy), dim3(kHcBlock), 0, hs, wd, nf, tf, M,
                     streams, H, r);
    }
}

void hc_mix_inject(rt::Device&, rt::StreamHandle s, const void* w_up_bf16, const void* w_inj_bf16,
                   const void* t, const void* n, void* mix, void* inj, uint32_t M, uint32_t streams,
                   uint32_t H, uint32_t r) {
    if (M == 0 || streams == 0 || H == 0 || r == 0) {
        throw std::runtime_error("hc_mix_inject: zero dims");
    }
    hipStream_t hs = static_cast<hipStream_t>(s);
    const auto* wu = static_cast<const uint16_t*>(w_up_bf16);
    const auto* wi = static_cast<const uint16_t*>(w_inj_bf16);
    const auto* tf = static_cast<const float*>(t);
    const auto* nf = static_cast<const float*>(n);
    auto* mf = static_cast<float*>(mix);
    auto* ijf = static_cast<float*>(inj);

    if (M >= 64u && (r & 31u) == 0u &&
        ((reinterpret_cast<uintptr_t>(wu) | reinterpret_cast<uintptr_t>(tf)) & 15u) == 0u) {
        const dim3 grid((H + 31u) / 32u, (M + 31u) / 32u);
        EMBER_LAUNCH(k_hc_mix_wmma, grid, dim3(kHcBlock), 0, hs, wu, tf, nf, mf, M, streams, H, r);
        EMBER_LAUNCH(k_hc_inj_only, dim3(M), dim3(256u), 0, hs, wi, nf, ijf, M, streams,
                     streams * H);
        return;
    }

    if (M == 1u) {
        launch_mix_inject<1u>(hs, wu, wi, tf, nf, mf, ijf, M, streams, H, r);
    } else if (M == 2u) {
        if (r <= 2048u) {
            launch_mix_inject<2u>(hs, wu, wi, tf, nf, mf, ijf, M, streams, H, r);
        } else {
            launch_mix_inject<1u>(hs, wu, wi, tf, nf, mf, ijf, M, streams, H, r);
        }
    } else if (M <= 4u) {
        if (r <= 2048u) {
            launch_mix_inject<4u>(hs, wu, wi, tf, nf, mf, ijf, M, streams, H, r);
        } else {
            launch_mix_inject<1u>(hs, wu, wi, tf, nf, mf, ijf, M, streams, H, r);
        }
    } else {
        if (r <= 1024u) {
            launch_mix_inject<8u>(hs, wu, wi, tf, nf, mf, ijf, M, streams, H, r);
        } else if (r <= 2048u) {
            launch_mix_inject<4u>(hs, wu, wi, tf, nf, mf, ijf, M, streams, H, r);
        } else {
            launch_mix_inject<1u>(hs, wu, wi, tf, nf, mf, ijf, M, streams, H, r);
        }
    }
}

void hc_post(rt::Device&, rt::StreamHandle s, void* S, const void* inj, const void* y, uint32_t M,
             uint32_t streams, uint32_t H) {
    if (M == 0 || streams == 0 || H == 0) throw std::runtime_error("hc_post: zero dims");
    hipStream_t hs = static_cast<hipStream_t>(s);
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(S) | reinterpret_cast<uintptr_t>(y);
    if ((H & 3u) == 0u && (align_mask & 15u) == 0u) {
        const uint32_t H4_vec = H >> 2;
        const uint32_t grid_z = (H4_vec + kHcBlock - 1u) / kHcBlock;
        EMBER_LAUNCH(k_hc_post_vec4, dim3(M, streams, grid_z), dim3(kHcBlock), 0, hs,
                     static_cast<float4*>(S), static_cast<const float*>(inj),
                     static_cast<const float4*>(y), M, streams, H4_vec);
    } else {
        const uint32_t grid_z = (H + kPostScalarBlock - 1u) / kPostScalarBlock;
        EMBER_LAUNCH(k_hc_post_scalar, dim3(M, streams, grid_z), dim3(kPostScalarBlock), 0, hs,
                     static_cast<float*>(S), static_cast<const float*>(inj),
                     static_cast<const float*>(y), M, streams, H);
    }
}

namespace {

constexpr uint32_t kPostNormBlock = 256;
constexpr uint32_t kPostNormWaves = kPostNormBlock / 32u;

__device__ __forceinline__ float block_sum_post_w32(float* red, float v, uint32_t tid) {
    v = wave_sum32(v);
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    if (lane == 0u) red[warp] = v;
    __syncthreads();
    const float s0 = (red[0] + red[1]) + (red[2] + red[3]);
    const float s1 = (red[4] + red[5]) + (red[6] + red[7]);
    return s0 + s1;
}

template <uint32_t MAX_F4>
__global__ void __launch_bounds__(kPostNormBlock)
k_hc_post_rmsnorm_reg(float4* __restrict__ S, const float* __restrict__ inj,
                      const float4* __restrict__ y, const float4* __restrict__ w,
                      float4* __restrict__ norm_out, uint32_t M, uint32_t streams, uint32_t H,
                      float eps) {
    __shared__ float red[kPostNormWaves];
    const uint32_t m = blockIdx.x;
    const uint32_t g = blockIdx.y;
    if (m >= M || g >= streams) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t H4_vec = H >> 2;
    const float sc = inj[size_t(m) * streams + g];
    const size_t sg_off = (size_t(m) * streams + g) * H4_vec;
    float4* S4 = S + sg_off;
    const float4* y4 = y + size_t(m) * H4_vec;
    const float4* w4 = w + size_t(g) * H4_vec;
    float4* n4 = norm_out + sg_off;

    float4 s_reg[MAX_F4];
    float ss = 0.0f;
#pragma unroll
    for (uint32_t u = 0; u < MAX_F4; ++u) {
        const uint32_t j = tid + u * kPostNormBlock;
        if (j < H4_vec) {
            float4 sv = S4[j];
            const float4 yv = y4[j];
            sv.x = fmaf(sc, yv.x, sv.x);
            sv.y = fmaf(sc, yv.y, sv.y);
            sv.z = fmaf(sc, yv.z, sv.z);
            sv.w = fmaf(sc, yv.w, sv.w);
            S4[j] = sv;
            s_reg[u] = sv;
            ss += sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w;
        }
    }

    const float mean_sq = block_sum_post_w32(red, ss, tid) / float(H);
    const float inv = rsqrtf(mean_sq + eps);

#pragma unroll
    for (uint32_t u = 0; u < MAX_F4; ++u) {
        const uint32_t j = tid + u * kPostNormBlock;
        if (j < H4_vec) {
            const float4 wv = w4[j];
            float4 nv;
            nv.x = s_reg[u].x * inv * wv.x;
            nv.y = s_reg[u].y * inv * wv.y;
            nv.z = s_reg[u].z * inv * wv.z;
            nv.w = s_reg[u].w * inv * wv.w;
            n4[j] = nv;
        }
    }
}

__global__ void __launch_bounds__(kPostNormBlock)
k_hc_post_rmsnorm_fallback(float* __restrict__ S, const float* __restrict__ inj,
                           const float* __restrict__ y, const float* __restrict__ w,
                           float* __restrict__ norm_out, uint32_t M, uint32_t streams, uint32_t H,
                           float eps) {
    __shared__ float red[kPostNormWaves];
    const uint32_t m = blockIdx.x;
    const uint32_t g = blockIdx.y;
    if (m >= M || g >= streams) return;

    const uint32_t tid = threadIdx.x;
    const float sc = inj[size_t(m) * streams + g];
    const size_t sg_off = (size_t(m) * streams + g) * H;
    float* Sm = S + sg_off;
    const float* ym = y + size_t(m) * H;
    const float* wg = w + size_t(g) * H;
    float* Nm = norm_out + sg_off;

    float ss = 0.0f;
    for (uint32_t j = tid; j < H; j += kPostNormBlock) {
        const float sv = fmaf(sc, ym[j], Sm[j]);
        Sm[j] = sv;
        ss += sv * sv;
    }
    const float mean_sq = block_sum_post_w32(red, ss, tid) / float(H);
    const float inv = rsqrtf(mean_sq + eps);
    for (uint32_t j = tid; j < H; j += kPostNormBlock) {
        Nm[j] = Sm[j] * inv * wg[j];
    }
}

} // namespace

void hc_post_rmsnorm_grouped(rt::Device&, rt::StreamHandle s, void* S, const void* inj,
                             const void* y, const void* w, void* norm_out, uint32_t M,
                             uint32_t streams, uint32_t H, float eps) {
    if (M == 0 || streams == 0 || H == 0) {
        throw std::runtime_error("hc_post_rmsnorm_grouped: zero dims");
    }
    if (S == nullptr || inj == nullptr || y == nullptr || w == nullptr || norm_out == nullptr) {
        throw std::runtime_error("hc_post_rmsnorm_grouped: null pointer argument");
    }
    hipStream_t hs = static_cast<hipStream_t>(s);
    const uint32_t gx = embdev::rdna4_wave_pad_x(M, streams, kPostNormBlock);
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(S) | reinterpret_cast<uintptr_t>(y) |
                                 reinterpret_cast<uintptr_t>(w) |
                                 reinterpret_cast<uintptr_t>(norm_out);
    if (H <= 4096u && (H & 3u) == 0u && (align_mask & 15u) == 0u) {
        if (H <= 2048u) {
            EMBER_LAUNCH(k_hc_post_rmsnorm_reg<2u>, dim3(gx, streams), dim3(kPostNormBlock), 0, hs,
                         static_cast<float4*>(S), static_cast<const float*>(inj),
                         static_cast<const float4*>(y), static_cast<const float4*>(w),
                         static_cast<float4*>(norm_out), M, streams, H, eps);
        } else {
            EMBER_LAUNCH(k_hc_post_rmsnorm_reg<4u>, dim3(gx, streams), dim3(kPostNormBlock), 0, hs,
                         static_cast<float4*>(S), static_cast<const float*>(inj),
                         static_cast<const float4*>(y), static_cast<const float4*>(w),
                         static_cast<float4*>(norm_out), M, streams, H, eps);
        }
    } else {
        EMBER_LAUNCH(k_hc_post_rmsnorm_fallback, dim3(gx, streams), dim3(kPostNormBlock), 0, hs,
                     static_cast<float*>(S), static_cast<const float*>(inj),
                     static_cast<const float*>(y), static_cast<const float*>(w),
                     static_cast<float*>(norm_out), M, streams, H, eps);
    }
}

} // namespace ember::kern
