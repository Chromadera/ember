// ember — MoE router: fp32 logits -> softmax -> top-k -> renormalise
// (P3b-2a; DESIGN 2.1 "router" row).
//
// Two-stage high-bandwidth path (`router_topk_ws`):
//   1. k_router_logits_{wg,wave}: coalesced 128-bit (__builtin_nontemporal_load)
//      BF16 GEMV across full GPU occupancy -> logits_ws [M][E] fp32.
//   2. k_router_select: 256-thread block per token, wave-32 shuffle + LDS
//      softmax + deterministic lowest-index tie-break top-k + renormalise.
//
// Zero atomics, zero scratch spill, deterministic bit-identical results.
// Legacy `router_topk(...)` is preserved for backward compatibility.
#include "ember/kernels.h"

#include "hip_common.h"
#include "wmma_traits.h"

#include <hip/hip_runtime.h>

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

constexpr uint32_t kBlock = 256;
constexpr uint32_t kLogitsBlock = 128; // 4 waves of 32 lanes
constexpr uint32_t kMaxExperts = 4096; // LDS: 4096 floats = 16 KiB
constexpr uint32_t kMaxTopK = 64;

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

__device__ __forceinline__ uint32_t f32_as_u32(float f) {
#ifdef __HIP_DEVICE_COMPILE__
    return __float_as_uint(f);
#else
    uint32_t bits;
    __builtin_memcpy(&bits, &f, sizeof(bits));
    return bits;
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

__device__ __forceinline__ float wave_max32(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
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

__device__ __forceinline__ float dot_f32x8_ca(const float* p, const float (&wv)[8]) {
    const uint4 x0 = load_u128_ca(p);
    const uint4 x1 = load_u128_ca(p + 4);
    float a = 0.0f;
    a = fmaf(wv[0], u32_as_f32(x0.x), a);
    a = fmaf(wv[1], u32_as_f32(x0.y), a);
    a = fmaf(wv[2], u32_as_f32(x0.z), a);
    a = fmaf(wv[3], u32_as_f32(x0.w), a);
    a = fmaf(wv[4], u32_as_f32(x1.x), a);
    a = fmaf(wv[5], u32_as_f32(x1.y), a);
    a = fmaf(wv[6], u32_as_f32(x1.z), a);
    a = fmaf(wv[7], u32_as_f32(x1.w), a);
    return a;
}

// ---------------------------------------------------------------------------
// Stage 1: k_router_logits — coalesced BF16 GEMV w[E][H] . x[M][H] -> logits[M][E]
// ---------------------------------------------------------------------------

template <uint32_t BM>
__global__ void __launch_bounds__(kLogitsBlock)
k_router_logits_wg(const uint16_t* __restrict__ w, const float* __restrict__ x,
                   float* __restrict__ logits, uint32_t M, uint32_t E, uint32_t H) {
    __shared__ float red[4 * BM];
    const uint32_t e = blockIdx.x;
    const uint32_t m0 = blockIdx.y * BM;
    if (e >= E || m0 >= M) return;
    const uint32_t bm = (M - m0 < BM) ? (M - m0) : BM;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint16_t* wr = w + size_t(e) * H;
    const float* xm0 = x + size_t(m0) * H;

    float acc[BM];
#pragma unroll
    for (uint32_t bi = 0; bi < BM; ++bi) acc[bi] = 0.0f;

    const bool x_vec_ok = is_aligned16(xm0) && (bm == 1u || ((H & 3u) == 0u));
    if (is_aligned16(wr) && x_vec_ok) {
        const uint32_t nvec = H >> 3;
        for (uint32_t v = tid; v < nvec; v += kLogitsBlock) {
            const uint32_t k0 = v << 3;
            float wv[8];
            unpack_bf16x8(load_u128_nt(wr + k0), wv);
#pragma unroll
            for (uint32_t bi = 0; bi < BM; ++bi) {
                if (bi < bm) {
                    acc[bi] += dot_f32x8_ca(xm0 + size_t(bi) * H + k0, wv);
                }
            }
        }
        for (uint32_t i = (nvec << 3) + tid; i < H; i += kLogitsBlock) {
            const float wval = embdev::bf16_to_f32(load_u16_nt(wr + i));
#pragma unroll
            for (uint32_t bi = 0; bi < BM; ++bi) {
                if (bi < bm) acc[bi] = fmaf(wval, xm0[size_t(bi) * H + i], acc[bi]);
            }
        }
    } else {
        for (uint32_t i = tid; i < H; i += kLogitsBlock) {
            const float wval = embdev::bf16_to_f32(load_u16_nt(wr + i));
#pragma unroll
            for (uint32_t bi = 0; bi < BM; ++bi) {
                if (bi < bm) acc[bi] = fmaf(wval, xm0[size_t(bi) * H + i], acc[bi]);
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
        logits[size_t(m0 + tid) * E + e] =
            red[0 * BM + tid] + red[1 * BM + tid] + red[2 * BM + tid] + red[3 * BM + tid];
    }
}

template <uint32_t BM>
__global__ void __launch_bounds__(kLogitsBlock)
k_router_logits_wave(const uint16_t* __restrict__ w, const float* __restrict__ x,
                     float* __restrict__ logits, uint32_t M, uint32_t E, uint32_t H) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t e = blockIdx.x * 4u + warp;
    const uint32_t m0 = blockIdx.y * BM;
    if (e >= E || m0 >= M) return;
    const uint32_t bm = (M - m0 < BM) ? (M - m0) : BM;

    const uint16_t* wr = w + size_t(e) * H;
    const float* xm0 = x + size_t(m0) * H;

    float acc[BM];
#pragma unroll
    for (uint32_t bi = 0; bi < BM; ++bi) acc[bi] = 0.0f;

    const bool x_vec_ok = is_aligned16(xm0) && (bm == 1u || ((H & 3u) == 0u));
    if (is_aligned16(wr) && x_vec_ok) {
        const uint32_t nvec = H >> 3;
        for (uint32_t v = lane; v < nvec; v += 32u) {
            const uint32_t k0 = v << 3;
            float wv[8];
            unpack_bf16x8(load_u128_nt(wr + k0), wv);
#pragma unroll
            for (uint32_t bi = 0; bi < BM; ++bi) {
                if (bi < bm) {
                    acc[bi] += dot_f32x8_ca(xm0 + size_t(bi) * H + k0, wv);
                }
            }
        }
        for (uint32_t i = (nvec << 3) + lane; i < H; i += 32u) {
            const float wval = embdev::bf16_to_f32(load_u16_nt(wr + i));
#pragma unroll
            for (uint32_t bi = 0; bi < BM; ++bi) {
                if (bi < bm) acc[bi] = fmaf(wval, xm0[size_t(bi) * H + i], acc[bi]);
            }
        }
    } else {
        for (uint32_t i = lane; i < H; i += 32u) {
            const float wval = embdev::bf16_to_f32(load_u16_nt(wr + i));
#pragma unroll
            for (uint32_t bi = 0; bi < BM; ++bi) {
                if (bi < bm) acc[bi] = fmaf(wval, xm0[size_t(bi) * H + i], acc[bi]);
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
            if (bi < bm) logits[size_t(m0 + bi) * E + e] = acc[bi];
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 2: k_router_select — softmax + deterministic lowest-index tie top-k
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(kBlock)
k_router_select(const float* __restrict__ logits, int32_t* __restrict__ ids,
                float* __restrict__ weights, uint32_t M, uint32_t E, uint32_t k) {
    extern __shared__ float smem[]; // [E] probs + [32] double-buf wave red + [kMaxTopK] kv + [kMaxTopK] kid
    float* p = smem;
    float* red = smem + E;
    float* kv_lds = red + 32;
    int32_t* kid_lds = reinterpret_cast<int32_t*>(kv_lds + kMaxTopK);

    const uint32_t m = blockIdx.x;
    if (m >= M) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float* lm = logits + size_t(m) * E;

    float lmax = u32_as_f32(0xFF800000u); // -inf
    for (uint32_t e = tid; e < E; e += kBlock) {
        const float v = lm[e];
        p[e] = v;
        lmax = fmaxf(lmax, v);
    }
    lmax = wave_max32(lmax);
    if (lane == 0u) red[warp] = lmax;
    __syncthreads();

    lmax = red[0];
#pragma unroll
    for (uint32_t w = 1u; w < 8u; ++w) lmax = fmaxf(lmax, red[w]);

    // Each thread owns strictly disjoint indices (e % kBlock == tid) in p[e].
    // Cache per-thread best and only rescan the single winning thread per round.
    float t_best = -1.0f;
    int32_t t_best_idx = 0x7FFFFFFF;
    for (uint32_t e = tid; e < E; e += kBlock) {
        const float pv = expf(p[e] - lmax);
        p[e] = pv;
        if (pv >= 0.0f && pv > t_best) {
            t_best = pv;
            t_best_idx = int32_t(e);
        }
    }

    for (uint32_t round = 0; round < k; ++round) {
        float best = t_best;
        int32_t best_idx = t_best_idx;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float nv = __shfl_xor(best, off, 32);
            const int32_t ni = __shfl_xor(best_idx, off, 32);
            if (nv > best || (nv == best && ni < best_idx)) {
                best = nv;
                best_idx = ni;
            }
        }
        float* red_buf = red + ((round & 1u) * 16u);
        if (lane == 0u) {
            red_buf[2u * warp] = best;
            red_buf[2u * warp + 1u] = u32_as_f32(uint32_t(best_idx));
        }
        __syncthreads();

        float out_v = red_buf[0];
        int32_t out_i = int32_t(f32_as_u32(red_buf[1]));
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            const float nv = red_buf[2u * w];
            const int32_t ni = int32_t(f32_as_u32(red_buf[2u * w + 1u]));
            if (nv > out_v || (nv == out_v && ni < out_i)) {
                out_v = nv;
                out_i = ni;
            }
        }
        if (out_v < 0.0f) out_i = -1;
        if (tid == 0u) {
            kv_lds[round] = out_v;
            kid_lds[round] = out_i;
        }
        if (round + 1u < k && out_i >= 0 && (uint32_t(out_i) & (kBlock - 1u)) == tid) {
            p[out_i] = -1.0f;
            t_best = -1.0f;
            t_best_idx = 0x7FFFFFFF;
            for (uint32_t e = tid; e < E; e += kBlock) {
                const float v = p[e];
                if (v >= 0.0f && v > t_best) {
                    t_best = v;
                    t_best_idx = int32_t(e);
                }
            }
        }
    }
    __syncthreads();

    if (tid < k) {
        float ksum = 0.0f;
        for (uint32_t i = 0; i < k; ++i) ksum += kv_lds[i];
        const float inv_ksum = 1.0f / ksum;
        ids[size_t(m) * k + tid] = kid_lds[tid];
        weights[size_t(m) * k + tid] = kv_lds[tid] * inv_ksum;
    }
}

// Single-wave (32-thread), zero-LDS, zero-barrier top-k selector for E <= 512, k <= 32.
// Caches per-lane (lane_best, lane_best_idx) + alive_mask across rounds so vals[u] stays
// immutable in static registers and only the single winning lane rescans per round.
// Bit-identical with k_router_select: same expf(v - lmax), same lowest-index tie-break,
// same sequential ksum accumulation order.
template <uint32_t MAX_U>
__global__ void __launch_bounds__(32)
k_router_select_wave(const float* __restrict__ logits, int32_t* __restrict__ ids,
                     float* __restrict__ weights, uint32_t M, uint32_t E, uint32_t k) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;

    const uint32_t lane = threadIdx.x;
    const float* lm = logits + size_t(m) * E;

    float vals[MAX_U];
    float lmax = u32_as_f32(0xFF800000u); // -inf
#pragma unroll
    for (uint32_t u = 0; u < MAX_U; ++u) {
        const uint32_t e = u * 32u + lane;
        const float v = (e < E) ? lm[e] : u32_as_f32(0xFF800000u);
        vals[u] = v;
        lmax = fmaxf(lmax, v);
    }
    lmax = wave_max32(lmax);

    uint32_t alive_mask = 0u;
    float lane_best = -1.0f;
    int32_t lane_best_idx = 0x7FFFFFFF;
#pragma unroll
    for (uint32_t u = 0; u < MAX_U; ++u) {
        const uint32_t e = u * 32u + lane;
        if (e < E) {
            const float pv = expf(vals[u] - lmax);
            vals[u] = pv;
            alive_mask |= (1u << u);
            if (pv >= 0.0f && pv > lane_best) {
                lane_best = pv;
                lane_best_idx = int32_t(e);
            }
        } else {
            vals[u] = -1.0f;
        }
    }

    float my_kv = 0.0f;
    int32_t my_kid = -1;
    float ksum = 0.0f;
    for (uint32_t round = 0; round < k; ++round) {
        float best = lane_best;
        int32_t best_idx = lane_best_idx;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float nv = __shfl_xor(best, off, 32);
            const int32_t ni = __shfl_xor(best_idx, off, 32);
            if (nv > best || (nv == best && ni < best_idx)) {
                best = nv;
                best_idx = ni;
            }
        }
        if (best < 0.0f) best_idx = -1;
        if (lane == round) {
            my_kv = best;
            my_kid = best_idx;
        }
        ksum += best;
        if (round + 1u < k && best_idx >= 0 && (uint32_t(best_idx) & 31u) == lane) {
            alive_mask &= ~(1u << (uint32_t(best_idx) >> 5));
            lane_best = -1.0f;
            lane_best_idx = 0x7FFFFFFF;
#pragma unroll
            for (uint32_t u = 0; u < MAX_U; ++u) {
                if (alive_mask & (1u << u)) {
                    const float v = vals[u];
                    if (v >= 0.0f && v > lane_best) {
                        lane_best = v;
                        lane_best_idx = int32_t(u * 32u + lane);
                    }
                }
            }
        }
    }

    if (lane < k) {
        const float inv_ksum = 1.0f / ksum;
        ids[size_t(m) * k + lane] = my_kid;
        weights[size_t(m) * k + lane] = my_kv * inv_ksum;
    }
}

// ---------------------------------------------------------------------------
// Legacy single-launch fallback (zero workspace)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(kBlock)
k_router_topk(const uint16_t* __restrict__ w, const float* __restrict__ x,
              int32_t* __restrict__ ids, float* __restrict__ weights, uint32_t M, uint32_t E,
              uint32_t H, uint32_t k) {
    extern __shared__ float smem[];   // logits/probs [E] + argmax scratch [2*kBlock]
    float* p = smem;                  // E floats
    float* red = smem + kMaxExperts;  // 2*kBlock floats
    float* kv_lds = red + 2 * kBlock;
    int32_t* kid_lds = reinterpret_cast<int32_t*>(kv_lds + kMaxTopK);
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const float* xm = x + size_t(m) * H;

    for (uint32_t e = threadIdx.x; e < E; e += kBlock) {
        const uint16_t* wr = w + size_t(e) * H;
        float acc = 0.0f;
        for (uint32_t i = 0; i < H; ++i) {
            acc += embdev::bf16_to_f32(wr[i]) * xm[i];
        }
        p[e] = acc;
    }
    __syncthreads();

    float lmax = u32_as_f32(0xFF800000u);
    for (uint32_t e = threadIdx.x; e < E; e += kBlock) lmax = fmaxf(lmax, p[e]);
    lmax = embdev::block_max(red, lmax, threadIdx.x, kBlock);
    float esum = 0.0f;
    for (uint32_t e = threadIdx.x; e < E; e += kBlock) {
        const float ex = expf(p[e] - lmax);
        p[e] = ex;
        esum += ex;
    }
    const float total = embdev::block_sum(red, esum, threadIdx.x, kBlock);
    (void)total;

    for (uint32_t round = 0; round < k; ++round) {
        float best = -1.0f;
        int32_t best_idx = -1;
        for (uint32_t e = threadIdx.x; e < E; e += kBlock) {
            const float v = p[e];
            if (v >= 0.0f && v > best) {
                best = v;
                best_idx = int32_t(e);
            }
        }
        float out_v = 0.0f;
        int32_t out_i = -1;
        embdev::block_argmax(red, best, best_idx, threadIdx.x, kBlock, &out_v, &out_i);
        __syncthreads();
        if (threadIdx.x == 0) {
            kv_lds[round] = out_v;
            kid_lds[round] = out_i;
            if (out_i >= 0) p[out_i] = -1.0f;
        }
        __syncthreads();
    }

    if (threadIdx.x < k) {
        float ksum = 0.0f;
        for (uint32_t i = 0; i < k; ++i) ksum += kv_lds[i];
        const float inv_ksum = 1.0f / ksum;
        ids[size_t(m) * k + threadIdx.x] = kid_lds[threadIdx.x];
        weights[size_t(m) * k + threadIdx.x] = kv_lds[threadIdx.x] * inv_ksum;
    }
}

// ---------------------------------------------------------------------------
// Prefill 3-term exact-FP32 BF16-WMMA router logits (M >= 16, P3c-1)
//
// Splits FP32 activations into x = x0 + x1 + x2 (exact 24-bit mantissa) while
// loading exact-BF16 router weights ONCE into LDS and WMMA B fragments.
// 64x64x32 double-buffered XOR-swizzled LDS (32 KiB), 128 threads (2x2 waves).
// ---------------------------------------------------------------------------

__device__ __forceinline__ void store_u128_lds(void* dst, uint4 v) {
    *reinterpret_cast<v4u32_a16*>(dst) = v4u32_a16{v.x, v.y, v.z, v.w};
}

__device__ __forceinline__ void sched_barrier_rt() {
#ifdef __HIP_DEVICE_COMPILE__
    __builtin_amdgcn_sched_barrier(0);
#endif
}

__device__ __forceinline__ uint32_t f32_round_bf16_u32(float x) {
    const uint32_t u = f32_as_u32(x);
    return (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
}

__device__ __forceinline__ void split_f32_3bf16(float x, uint16_t& t0, uint16_t& t1, uint16_t& t2) {
    const uint32_t u0 = f32_round_bf16_u32(x);
    const float r1 = x - u32_as_f32(u0);
    const uint32_t u1 = f32_round_bf16_u32(r1);
    const float r2 = r1 - u32_as_f32(u1);
    const uint32_t u2 = f32_round_bf16_u32(r2);
    t0 = uint16_t(u0 >> 16);
    t1 = uint16_t(u1 >> 16);
    t2 = uint16_t(u2 >> 16);
}

__device__ __forceinline__ void split_f32x8_3bf16(uint4 a0, uint4 a1, uint4& o0, uint4& o1,
                                                  uint4& o2) {
    auto pack2 = [](uint32_t u0, uint32_t u1, uint32_t& p0, uint32_t& p1, uint32_t& p2) {
        uint16_t x0, x1, x2, y0, y1, y2;
        split_f32_3bf16(u32_as_f32(u0), x0, x1, x2);
        split_f32_3bf16(u32_as_f32(u1), y0, y1, y2);
        p0 = uint32_t(x0) | (uint32_t(y0) << 16);
        p1 = uint32_t(x1) | (uint32_t(y1) << 16);
        p2 = uint32_t(x2) | (uint32_t(y2) << 16);
    };
    pack2(a0.x, a0.y, o0.x, o1.x, o2.x);
    pack2(a0.z, a0.w, o0.y, o1.y, o2.y);
    pack2(a1.x, a1.y, o0.z, o1.z, o2.z);
    pack2(a1.z, a1.w, o0.w, o1.w, o2.w);
}

__device__ __forceinline__ void router_mma_64x64_3term(
    const __bf16* __restrict__ sA0, const __bf16* __restrict__ sA1, const __bf16* __restrict__ sA2,
    const __bf16* __restrict__ sW, ::ember::dev::wmma::floatx8 (&sum)[2][2], uint32_t warp_m,
    uint32_t warp_n, uint32_t lane) {
    using namespace ::ember::dev::wmma;
    const uint32_t arow = warp_m * 32u + (lane & 15u);
    const uint32_t brow = warp_n * 32u + (lane & 15u);
    const floatx8 z = {};
#pragma unroll
    for (uint32_t ks = 0; ks < 2u; ++ks) {
        bf16_frag bf0, bf1, af0, af1;
        load_frag_swiz32<__bf16>(bf0, sW, brow + 0u, lane, ks);
        load_frag_swiz32<__bf16>(bf1, sW, brow + 16u, lane, ks);

        // Reset local WMMA accumulator each K=16 step and fold into IEEE-754 RNE FP32
        // `sum` so RDNA3 WMMA round-toward-zero cannot drift linearly over large H.
        floatx8 tile[2][2];
        load_frag_swiz32<__bf16>(af0, sA2, arow + 0u, lane, ks);
        load_frag_swiz32<__bf16>(af1, sA2, arow + 16u, lane, ks);
        tile[0][0] = mma_bf16(af0, bf0, z);
        tile[1][0] = mma_bf16(af1, bf0, z);
        tile[0][1] = mma_bf16(af0, bf1, z);
        tile[1][1] = mma_bf16(af1, bf1, z);

        load_frag_swiz32<__bf16>(af0, sA1, arow + 0u, lane, ks);
        load_frag_swiz32<__bf16>(af1, sA1, arow + 16u, lane, ks);
        tile[0][0] = mma_bf16(af0, bf0, tile[0][0]);
        tile[1][0] = mma_bf16(af1, bf0, tile[1][0]);
        tile[0][1] = mma_bf16(af0, bf1, tile[0][1]);
        tile[1][1] = mma_bf16(af1, bf1, tile[1][1]);

        load_frag_swiz32<__bf16>(af0, sA0, arow + 0u, lane, ks);
        load_frag_swiz32<__bf16>(af1, sA0, arow + 16u, lane, ks);
        tile[0][0] = mma_bf16(af0, bf0, tile[0][0]);
        tile[1][0] = mma_bf16(af1, bf0, tile[1][0]);
        tile[0][1] = mma_bf16(af0, bf1, tile[0][1]);
        tile[1][1] = mma_bf16(af1, bf1, tile[1][1]);

        sum[0][0] += tile[0][0];
        sum[1][0] += tile[1][0];
        sum[0][1] += tile[0][1];
        sum[1][1] += tile[1][1];
        sched_barrier_rt();
    }
}

__global__ void __launch_bounds__(kLogitsBlock, 2)
k_router_logits_wmma(const uint16_t* __restrict__ w, const float* __restrict__ x,
                     float* __restrict__ logits, uint32_t M, uint32_t E, uint32_t H) {
    using namespace ::ember::dev::wmma;
    alignas(16) __shared__ __bf16 sW[2][64u * 32u];
    alignas(16) __shared__ __bf16 sA0[2][64u * 32u];
    alignas(16) __shared__ __bf16 sA1[2][64u * 32u];
    alignas(16) __shared__ __bf16 sA2[2][64u * 32u];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t warp_m = warp >> 1; // 0..1
    const uint32_t warp_n = warp & 1u; // 0..1
    const uint32_t m0 = blockIdx.y * 64u;
    const uint32_t e0 = blockIdx.x * 64u;
    if (e0 >= E || m0 >= M) return;

    const uint32_t ld_row = tid >> 1;
    const uint32_t ld_half = tid & 1u;
    const uint32_t c0 = swiz_col32(ld_row, ld_half * 2u + 0u);
    const uint32_t c1 = swiz_col32(ld_row, ld_half * 2u + 1u);
    const uint32_t e_ld = e0 + ld_row;
    const uint32_t m_ld = m0 + ld_row;
    const uint32_t k_off = ld_half * 16u;

    auto load_tile = [&](uint32_t kt, uint4& w0, uint4& w1, uint4& a0, uint4& a1, uint4& a2,
                         uint4& a3) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        if (e_ld < E) {
            const uint16_t* wp = w + size_t(e_ld) * H + kt + k_off;
            w0 = load_u128_ca(wp + 0);
            w1 = load_u128_ca(wp + 8);
        } else {
            w0 = z;
            w1 = z;
        }
        if (m_ld < M) {
            const float* xp = x + size_t(m_ld) * H + kt + k_off;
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
        uint4 x0a, x1a, x2a, x0b, x1b, x2b;
        split_f32x8_3bf16(a0, a1, x0a, x1a, x2a);
        split_f32x8_3bf16(a2, a3, x0b, x1b, x2b);
        store_u128_lds(sW[b] + ld_row * 32u + c0, w0);
        store_u128_lds(sW[b] + ld_row * 32u + c1, w1);
        store_u128_lds(sA0[b] + ld_row * 32u + c0, x0a);
        store_u128_lds(sA0[b] + ld_row * 32u + c1, x0b);
        store_u128_lds(sA1[b] + ld_row * 32u + c0, x1a);
        store_u128_lds(sA1[b] + ld_row * 32u + c1, x1b);
        store_u128_lds(sA2[b] + ld_row * 32u + c0, x2a);
        store_u128_lds(sA2[b] + ld_row * 32u + c1, x2b);
    };

    {
        uint4 w0, w1, a0, a1, a2, a3;
        load_tile(0u, w0, w1, a0, a1, a2, a3);
        store_tile(0u, w0, w1, a0, a1, a2, a3);
    }
    __syncthreads();

    floatx8 sum[2][2] = {};
    uint32_t buf = 0u;
    for (uint32_t kt = 32u; kt < H; kt += 32u) {
        uint4 w0, w1, a0, a1, a2, a3;
        load_tile(kt, w0, w1, a0, a1, a2, a3);
        sched_barrier_rt();
        router_mma_64x64_3term(sA0[buf], sA1[buf], sA2[buf], sW[buf], sum, warp_m, warp_n, lane);
        const uint32_t nxt = buf ^ 1u;
        store_tile(nxt, w0, w1, a0, a1, a2, a3);
        __syncthreads();
        buf = nxt;
    }
    router_mma_64x64_3term(sA0[buf], sA1[buf], sA2[buf], sW[buf], sum, warp_m, warp_n, lane);

    const uint32_t col = warp_n * 32u + acc_col(lane);
#pragma unroll
    for (uint32_t fn = 0; fn < 2u; ++fn) {
        const uint32_t e = e0 + col + fn * 16u;
        if (e >= E) continue;
#pragma unroll
        for (uint32_t fm = 0; fm < 2u; ++fm) {
#pragma unroll
            for (uint32_t l = 0; l < 8u; ++l) {
                const uint32_t m = m0 + warp_m * 32u + fm * 16u + acc_row(lane, l);
                if (m >= M) continue;
                logits[size_t(m) * E + e] = sum[fm][fn][l];
            }
        }
    }
}

} // namespace

void router_topk(rt::Device&, rt::StreamHandle s, const void* w_router_bf16, const void* x,
                 void* ids, void* weights, uint32_t M, uint32_t E, uint32_t H, uint32_t k) {
    if (M == 0 || E == 0 || H == 0 || k == 0) throw std::runtime_error("router_topk: zero dims");
    if (E > kMaxExperts) {
        throw std::runtime_error("router_topk: E exceeds the LDS expert budget (4096)");
    }
    if (k > kMaxTopK) throw std::runtime_error("router_topk: k > 64 not supported");
    if (k > E) throw std::runtime_error("router_topk: k > E");
    const size_t smem = (kMaxExperts + 2 * kBlock + 2 * kMaxTopK) * 4;
    EMBER_LAUNCH(k_router_topk, dim3(M), dim3(kBlock), smem,
                 static_cast<hipStream_t>(s), static_cast<const uint16_t*>(w_router_bf16),
                 static_cast<const float*>(x), static_cast<int32_t*>(ids),
                 static_cast<float*>(weights), M, E, H, k);
}

void router_logits(rt::Device&, rt::StreamHandle s, const void* w_router_bf16, const void* x,
                   void* logits_ws, uint32_t M, uint32_t E, uint32_t H) {
    if (M == 0 || E == 0 || H == 0) {
        throw std::runtime_error("router_logits: zero dims");
    }
    if (E > kMaxExperts) {
        throw std::runtime_error("router_logits: E exceeds the LDS expert budget (4096)");
    }

    hipStream_t hs = static_cast<hipStream_t>(s);
    const auto* w = static_cast<const uint16_t*>(w_router_bf16);
    const auto* xf = static_cast<const float*>(x);
    auto* lws = static_cast<float*>(logits_ws);

    if (M >= 64u && (H & 31u) == 0u &&
        ((reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(xf)) & 15u) == 0u) {
        const uint32_t gy = (M + 63u) / 64u;
        const dim3 grid(embdev::rdna4_wave_pad_x((E + 63u) / 64u, gy, kLogitsBlock), gy);
        EMBER_LAUNCH(k_router_logits_wmma, grid, dim3(kLogitsBlock), 0, hs, w, xf, lws, M, E, H);
        return;
    }

    if (M == 1u && H >= 256u) {
        const uint32_t gx = embdev::rdna4_wave_pad_x(E, 1u, kLogitsBlock);
        EMBER_LAUNCH(k_router_logits_wg<1u>, dim3(gx, 1u), dim3(kLogitsBlock), 0, hs, w, xf, lws, M,
                     E, H);
    } else if (M <= 4u && H >= 256u) {
        const uint32_t gx = embdev::rdna4_wave_pad_x(E, 1u, kLogitsBlock);
        EMBER_LAUNCH(k_router_logits_wg<4u>, dim3(gx, 1u), dim3(kLogitsBlock), 0, hs, w, xf, lws, M,
                     E, H);
    } else if (M <= 8u && H >= 256u) {
        const uint32_t gx = embdev::rdna4_wave_pad_x(E, 1u, kLogitsBlock);
        EMBER_LAUNCH(k_router_logits_wg<8u>, dim3(gx, 1u), dim3(kLogitsBlock), 0, hs, w, xf, lws, M,
                     E, H);
    } else if (M <= 16u && H >= 256u) {
        const uint32_t gx = embdev::rdna4_wave_pad_x(E, 1u, kLogitsBlock);
        EMBER_LAUNCH(k_router_logits_wg<16u>, dim3(gx, 1u), dim3(kLogitsBlock), 0, hs, w, xf, lws, M,
                     E, H);
    } else {
        const uint32_t gy = (M + 3u) / 4u;
        const uint32_t gx = embdev::rdna4_wave_pad_x((E + 3u) / 4u, gy, kLogitsBlock);
        EMBER_LAUNCH(k_router_logits_wave<4u>, dim3(gx, gy), dim3(kLogitsBlock), 0, hs, w, xf, lws,
                     M, E, H);
    }
}

void router_select(rt::Device&, rt::StreamHandle s, const void* logits_ws, void* ids, void* weights,
                   uint32_t M, uint32_t E, uint32_t k) {
    if (M == 0 || E == 0 || k == 0) {
        throw std::runtime_error("router_select: zero dims");
    }
    if (E > kMaxExperts) {
        throw std::runtime_error("router_select: E exceeds the LDS expert budget (4096)");
    }
    if (k > kMaxTopK) throw std::runtime_error("router_select: k > 64 not supported");
    if (k > E) throw std::runtime_error("router_select: k > E");

    hipStream_t hs = static_cast<hipStream_t>(s);
    const auto* lws = static_cast<const float*>(logits_ws);

    if (E <= 256u && k <= 32u) {
        const uint32_t gx = embdev::rdna4_wave_pad_x(M, 1u, 32u);
        EMBER_LAUNCH(k_router_select_wave<8u>, dim3(gx), dim3(32u), 0, hs, lws,
                     static_cast<int32_t*>(ids), static_cast<float*>(weights), M, E, k);
    } else if (E <= 512u && k <= 32u) {
        const uint32_t gx = embdev::rdna4_wave_pad_x(M, 1u, 32u);
        EMBER_LAUNCH(k_router_select_wave<16u>, dim3(gx), dim3(32u), 0, hs, lws,
                     static_cast<int32_t*>(ids), static_cast<float*>(weights), M, E, k);
    } else {
        const uint32_t gx = embdev::rdna4_wave_pad_x(M, 1u, kBlock);
        const size_t smem = (size_t(E) + 32u + 2u * kMaxTopK) * sizeof(float);
        EMBER_LAUNCH(k_router_select, dim3(gx), dim3(kBlock), smem, hs, lws,
                     static_cast<int32_t*>(ids), static_cast<float*>(weights), M, E, k);
    }
}

void router_topk_ws(rt::Device& d, rt::StreamHandle s, const void* w_router_bf16, const void* x,
                    void* logits_ws, void* ids, void* weights, uint32_t M, uint32_t E, uint32_t H,
                    uint32_t k) {
    if (M == 0 || E == 0 || H == 0 || k == 0) {
        throw std::runtime_error("router_topk_ws: zero dims");
    }
    if (E > kMaxExperts) {
        throw std::runtime_error("router_topk_ws: E exceeds the LDS expert budget (4096)");
    }
    if (k > kMaxTopK) throw std::runtime_error("router_topk_ws: k > 64 not supported");
    if (k > E) throw std::runtime_error("router_topk_ws: k > E");

    router_logits(d, s, w_router_bf16, x, logits_ws, M, E, H);
    router_select(d, s, logits_ws, ids, weights, M, E, k);
}

} // namespace ember::kern
