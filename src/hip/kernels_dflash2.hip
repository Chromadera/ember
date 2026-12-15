// ember — DFlash2 HIP kernels (Phase D2; docs/DFLASH2_PLAN.md §8).
//
// Wave32 everywhere (no -mwavefrontsize64), 0 VGPR/SGPR spills across all 7 RDNA 3/3.5/4
// arches (gfx1100/1101/1102/1150/1151/1200/1201), capture-safe, deterministic.
#include "ember/kernels_dflash2.h"

#include "hip_common.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace ember::kern {

#define DFLASH2_LAUNCH(kern, grid, block, smem, stream, ...)                         \
    do {                                                                             \
        kern<<<(grid), (block), (smem), (stream)>>>(__VA_ARGS__);                    \
        const hipError_t e_ = hipGetLastError();                                     \
        if (e_ != hipSuccess) {                                                      \
            throw std::runtime_error(std::string("HIP launch error at ") + __FILE__ + \
                                     ":" + std::to_string(__LINE__) + ": " #kern    \
                                     ": " + hipGetErrorString(e_));                  \
        }                                                                            \
    } while (0)

namespace {

namespace embdev = ::ember::dev;

__device__ inline uint16_t f32_to_bf16_rne_dev(float x) {
    uint32_t bits = __float_as_uint(x);
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return uint16_t(bits >> 16);
}

__device__ inline float wave32_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down(v, off, 32);
    }
    return v;
}

__device__ inline uint64_t wave32_max_u64(uint64_t v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t other = __shfl_down(v, off, 32);
        if (other > v) v = other;
    }
    return v;
}

// ===========================================================================
// 1. dflash2_grouped_conv_f32
// ===========================================================================
__global__ void k_dflash2_grouped_conv_plain(
    const float* __restrict__ x,
    const float* __restrict__ base_kernel,
    const float* __restrict__ deltas,
    float* __restrict__ residual,
    float* __restrict__ out,
    uint32_t block_size,
    uint32_t H,
    uint32_t k_conv,
    uint32_t group_size,
    uint32_t n_groups,
    uint32_t side) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y;
    if (c >= H) return;

    const uint32_t t = row % block_size;
    const uint32_t g = c / group_size;
    const uint32_t max_tau = (t + 1u < k_conv) ? (t + 1u) : k_conv;

    float acc = 0.0f;
    for (uint32_t tau = 0; tau < max_tau; ++tau) {
        const float kb = base_kernel[(uint64_t(side) * k_conv + tau) * H + c];
        const float kd = deltas[((uint64_t(row) * 2u + side) * k_conv + tau) * n_groups + g];
        acc += (kb + kd) * x[uint64_t(row - tau) * H + c];
    }

    if (residual != nullptr) {
        const float r_new = residual[uint64_t(row) * H + c] + acc;
        residual[uint64_t(row) * H + c] = r_new;
        if (out != nullptr && out != residual) {
            out[uint64_t(row) * H + c] = r_new;
        }
    } else {
        out[uint64_t(row) * H + c] = acc;
    }
}

__global__ void k_dflash2_grouped_conv_finish_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ base_kernel,
    const float* __restrict__ deltas,
    float* __restrict__ residual,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    uint32_t block_size,
    uint32_t H,
    uint32_t k_conv,
    uint32_t group_size,
    uint32_t n_groups,
    float    eps,
    uint32_t M) {
    const uint32_t row = blockIdx.x;
    if (row >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t t = row % block_size;
    const uint32_t max_tau = (t + 1u < k_conv) ? (t + 1u) : k_conv;

    float sq_sum = 0.0f;
    for (uint32_t c = tid; c < H; c += 256u) {
        const uint32_t g = c / group_size;
        float acc = 0.0f;
        for (uint32_t tau = 0; tau < max_tau; ++tau) {
            const float kb = base_kernel[(uint64_t(1u) * k_conv + tau) * H + c];
            const float kd = deltas[((uint64_t(row) * 2u + 1u) * k_conv + tau) * n_groups + g];
            acc += (kb + kd) * x[uint64_t(row - tau) * H + c];
        }
        const float r_new = residual[uint64_t(row) * H + c] + acc;
        residual[uint64_t(row) * H + c] = r_new;
        sq_sum += r_new * r_new;
    }

    __shared__ float s_wave[8];
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    float wsum = wave32_sum(sq_sum);
    if (lane == 0) s_wave[wave] = wsum;
    __syncthreads();

    float total = 0.0f;
    if (tid == 0) {
#pragma unroll
        for (uint32_t w = 0; w < 8; ++w) total += s_wave[w];
        s_wave[0] = rsqrtf(total / float(H) + eps);
    }
    __syncthreads();
    const float inv_rms = s_wave[0];

    for (uint32_t c = tid; c < H; c += 256u) {
        out[uint64_t(row) * H + c] = residual[uint64_t(row) * H + c] * inv_rms * norm_w[c];
    }
}

// ===========================================================================
// 2. dflash2_qk_norm_rope_f32 & dflash2_ctx_kv_write_ring_bf16
// ===========================================================================
__global__ void k_dflash2_qk_norm_rope_f32(
    const float* __restrict__ x,
    const float* __restrict__ w_norm,
    float* __restrict__ y,
    const int32_t* __restrict__ positions_dev,
    const DFlash2SlotMeta* __restrict__ meta_dev,
    int32_t  base_pos,
    uint32_t n_heads,
    uint32_t hd,
    uint32_t rope_dims,
    float    rope_theta,
    float    eps) {
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (h >= n_heads) return;
    const uint32_t tid = threadIdx.x; // 128 threads = 4 waves

    extern __shared__ float smem[]; // [hd] normed vector + [4] wave sums
    float* s_vec = smem;
    float* s_wave = smem + hd;

    const uint64_t head_off = (uint64_t(m) * n_heads + h) * hd;

    float sq_sum = 0.0f;
    for (uint32_t d = tid; d < hd; d += blockDim.x) {
        const float v = x[head_off + d];
        s_vec[d] = v;
        sq_sum += v * v;
    }

    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    float wsum = wave32_sum(sq_sum);
    if (lane == 0) s_wave[wave] = wsum;
    __syncthreads();

    if (tid == 0) {
        float total = 0.0f;
        const uint32_t n_waves = blockDim.x >> 5;
        for (uint32_t w = 0; w < n_waves; ++w) total += s_wave[w];
        s_wave[0] = rsqrtf(total / float(hd) + eps);
    }
    __syncthreads();
    const float inv_rms = s_wave[0];

    for (uint32_t d = tid; d < hd; d += blockDim.x) {
        s_vec[d] = s_vec[d] * inv_rms * w_norm[d];
    }
    __syncthreads();

    int64_t pos = 0;
    if (positions_dev != nullptr) {
        pos = int64_t(positions_dev[m]);
    } else if (meta_dev != nullptr) {
        pos = int64_t(meta_dev->kv_pos) + int64_t(meta_dev->rope_delta) + int64_t(m);
    } else {
        pos = int64_t(base_pos) + int64_t(m);
    }

    const uint32_t half = rope_dims >> 1;
    const double log_theta = log(double(rope_theta));
    const double inv_rdim = -2.0 / double(rope_dims);

    for (uint32_t j = tid; j < half; j += blockDim.x) {
        const double inv_freq = exp(double(j) * inv_rdim * log_theta);
        const float angle = float(double(pos) * inv_freq);
        float s_val, c_val;
        __sincosf(angle, &s_val, &c_val);
        const float x0 = s_vec[j];
        const float x1 = s_vec[j + half];
        y[head_off + j] = x0 * c_val - x1 * s_val;
        y[head_off + j + half] = x1 * c_val + x0 * s_val;
    }
    for (uint32_t d = rope_dims + tid; d < hd; d += blockDim.x) {
        y[head_off + d] = s_vec[d];
    }
}

__global__ void k_dflash2_ctx_kv_write_ring_bf16(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ w_k_norm,
    uint16_t* __restrict__ k_ring,
    uint16_t* __restrict__ v_ring,
    const DFlash2SlotMeta* __restrict__ meta_dev,
    uint32_t start_pos_host,
    int32_t  rope_delta_host,
    uint32_t n_kv,
    uint32_t hd,
    uint32_t rope_dims,
    uint32_t sliding_window,
    float    rope_theta,
    float    eps) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (h >= n_kv) return;
    const uint32_t tid = threadIdx.x;

    extern __shared__ float smem[];
    float* s_vec = smem;
    float* s_wave = smem + hd;

    const uint32_t start_pos = meta_dev ? meta_dev->kv_pos : start_pos_host;
    const int32_t rope_delta = meta_dev ? meta_dev->rope_delta : rope_delta_host;
    const uint32_t abs_pos = start_pos + t;
    const uint32_t ring_slot = abs_pos % sliding_window;

    const uint64_t in_off = (uint64_t(t) * n_kv + h) * hd;
    const uint64_t ring_off = (uint64_t(ring_slot) * n_kv + h) * hd;

    // Copy V -> BF16 ring directly while loading K
    float sq_sum = 0.0f;
    for (uint32_t d = tid; d < hd; d += blockDim.x) {
        const float kv = k_in[in_off + d];
        s_vec[d] = kv;
        sq_sum += kv * kv;
        v_ring[ring_off + d] = f32_to_bf16_rne_dev(v_in[in_off + d]);
    }

    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    float wsum = wave32_sum(sq_sum);
    if (lane == 0) s_wave[wave] = wsum;
    __syncthreads();

    if (tid == 0) {
        float total = 0.0f;
        const uint32_t n_waves = blockDim.x >> 5;
        for (uint32_t w = 0; w < n_waves; ++w) total += s_wave[w];
        s_wave[0] = rsqrtf(total / float(hd) + eps);
    }
    __syncthreads();
    const float inv_rms = s_wave[0];

    for (uint32_t d = tid; d < hd; d += blockDim.x) {
        s_vec[d] = s_vec[d] * inv_rms * w_k_norm[d];
    }
    __syncthreads();

    const int64_t rope_pos = int64_t(abs_pos) + int64_t(rope_delta);
    const uint32_t half = rope_dims >> 1;
    const double log_theta = log(double(rope_theta));
    const double inv_rdim = -2.0 / double(rope_dims);

    for (uint32_t j = tid; j < half; j += blockDim.x) {
        const double inv_freq = exp(double(j) * inv_rdim * log_theta);
        const float angle = float(double(rope_pos) * inv_freq);
        float s_val, c_val;
        __sincosf(angle, &s_val, &c_val);
        const float x0 = s_vec[j];
        const float x1 = s_vec[j + half];
        k_ring[ring_off + j] = f32_to_bf16_rne_dev(x0 * c_val - x1 * s_val);
        k_ring[ring_off + j + half] = f32_to_bf16_rne_dev(x1 * c_val + x0 * s_val);
    }
    for (uint32_t d = rope_dims + tid; d < hd; d += blockDim.x) {
        k_ring[ring_off + d] = f32_to_bf16_rne_dev(s_vec[d]);
    }
}

// ===========================================================================
// 3. dflash2_attn_sw_f32 (QT=4 query-tiled LDS KV cache, vectorized uint4/float4)
// ===========================================================================
__device__ __forceinline__ float wave32_sum_xor(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

template <uint32_t kElemsPerLane>
__global__ void __launch_bounds__(128)
k_dflash2_attn_sw_f32(
    const float* __restrict__ q_noise,
    const float* __restrict__ k_noise,
    const float* __restrict__ v_noise,
    const uint16_t* __restrict__ k_ctx_ring,
    const uint16_t* __restrict__ v_ctx_ring,
    float* __restrict__ out,
    const DFlash2SlotMeta* __restrict__ meta_dev,
    uint32_t kv_len_host,
    uint32_t kv_pos_host,
    uint32_t B,
    uint32_t n_q,
    uint32_t n_kv,
    uint32_t hd,
    uint32_t sliding_window,
    uint32_t is_causal) {
    // 128 threads = 4 waves of 32 lanes.
    // Each WG tiles QT=4 consecutive queries sharing the same KV head `hkv`,
    // caching kTileK=16 BF16 K/V ring entries in LDS with 128-bit uint4 loads.
    constexpr uint32_t kTileK = 16u;
    constexpr uint32_t kLdsStride = 32u * kElemsPerLane; // 64, 128, or 256 (16B-aligned rows)

    const uint32_t gqa_ratio = n_q / n_kv;
    const uint32_t n_q_per_kv = B * gqa_ratio;
    const uint32_t wgs_per_kv = (n_q_per_kv + 3u) >> 2;
    const uint32_t n_wgs = n_kv * wgs_per_kv;
    if (blockIdx.x >= n_wgs) return; // uniform RDNA 4 WAVE_PAD guard

    const uint32_t hkv = blockIdx.x / wgs_per_kv;
    const uint32_t kv_wg = blockIdx.x % wgs_per_kv;
    const uint32_t q_base = kv_wg * 4u;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5; // 0..3

    const uint32_t q_idx = q_base + wave;
    const bool valid_q = (q_idx < n_q_per_kv);
    const uint32_t t = valid_q ? (q_idx / gqa_ratio) : 0u;
    const uint32_t hq = valid_q ? (hkv * gqa_ratio + (q_idx % gqa_ratio)) : 0u;

    const float scale = rsqrtf(float(hd));
    const uint32_t kv_len = meta_dev ? meta_dev->kv_len : kv_len_host;
    const uint32_t kv_pos = meta_dev ? meta_dev->kv_pos : kv_pos_host;

    const uint32_t ctx_start = (kv_pos >= kv_len) ? (kv_pos - kv_len) : 0u;
    const uint32_t t_min = q_base / gqa_ratio;
    const uint32_t sw_start_min =
        (kv_pos + t_min + 1u > sliding_window) ? (kv_pos + t_min + 1u - sliding_window) : 0u;
    const uint32_t wg_vis_start = (ctx_start > sw_start_min) ? ctx_start : sw_start_min;
    const uint32_t wg_n_ctx = (kv_pos > wg_vis_start) ? (kv_pos - wg_vis_start) : 0u;

    const uint32_t my_sw_start =
        (kv_pos + t + 1u > sliding_window) ? (kv_pos + t + 1u - sliding_window) : 0u;
    const uint32_t my_n_noise = valid_q ? (is_causal ? (t + 1u) : B) : 0u;

    const uint32_t d0 = lane * kElemsPerLane;
    const uint64_t q_off = (uint64_t(t) * n_q + hq) * hd;

    float q_reg[kElemsPerLane];
    float o_reg[kElemsPerLane];
#pragma unroll
    for (uint32_t i = 0; i < kElemsPerLane; ++i) {
        q_reg[i] = 0.0f;
        o_reg[i] = 0.0f;
    }
    if (valid_q) {
        if ((hd & 3u) == 0u && d0 + kElemsPerLane <= hd) {
            if constexpr (kElemsPerLane == 4u) {
                const float4 qv = *reinterpret_cast<const float4*>(q_noise + q_off + d0);
                q_reg[0] = qv.x * scale;
                q_reg[1] = qv.y * scale;
                q_reg[2] = qv.z * scale;
                q_reg[3] = qv.w * scale;
            } else if constexpr (kElemsPerLane == 8u) {
                const float4 qv0 = *reinterpret_cast<const float4*>(q_noise + q_off + d0);
                const float4 qv1 = *reinterpret_cast<const float4*>(q_noise + q_off + d0 + 4u);
                q_reg[0] = qv0.x * scale;
                q_reg[1] = qv0.y * scale;
                q_reg[2] = qv0.z * scale;
                q_reg[3] = qv0.w * scale;
                q_reg[4] = qv1.x * scale;
                q_reg[5] = qv1.y * scale;
                q_reg[6] = qv1.z * scale;
                q_reg[7] = qv1.w * scale;
            } else {
                q_reg[0] = q_noise[q_off + d0] * scale;
                q_reg[1] = q_noise[q_off + d0 + 1u] * scale;
            }
        } else {
#pragma unroll
            for (uint32_t i = 0; i < kElemsPerLane; ++i) {
                if (d0 + i < hd) q_reg[i] = q_noise[q_off + d0 + i] * scale;
            }
        }
    }

    float m_w = -3.402823466e38f;
    float l_w = 0.0f;

    __shared__ uint16_t s_k[kTileK][kLdsStride];
    __shared__ uint16_t s_v[kTileK][kLdsStride];

    // 1. Context ring keys (tiled into LDS across the 4 queries; 128-bit uint4 loads)
    const bool vec_bf16 = ((hd & 7u) == 0u);
    const uint32_t u4_per_row = hd >> 3;
    const bool hd128 = (hd == 128u);

    for (uint32_t tile_base = 0; tile_base < wg_n_ctx; tile_base += kTileK) {
        const uint32_t rem = wg_n_ctx - tile_base;
        const uint32_t tile_len = (rem < kTileK) ? rem : kTileK;

        if (vec_bf16) {
            const uint32_t total_u4 = tile_len * u4_per_row;
            for (uint32_t idx = tid; idx < total_u4; idx += 128u) {
                const uint32_t kk = hd128 ? (idx >> 4) : (idx / u4_per_row);
                const uint32_t c_u4 = hd128 ? (idx & 15u) : (idx % u4_per_row);
                const uint32_t ring_slot = (wg_vis_start + tile_base + kk) % sliding_window;
                const uint64_t kv_off = (uint64_t(ring_slot) * n_kv + hkv) * hd + (c_u4 << 3);
                *reinterpret_cast<uint4*>(&s_k[kk][c_u4 << 3]) =
                    *reinterpret_cast<const uint4*>(k_ctx_ring + kv_off);
                *reinterpret_cast<uint4*>(&s_v[kk][c_u4 << 3]) =
                    *reinterpret_cast<const uint4*>(v_ctx_ring + kv_off);
            }
        } else {
            const uint32_t total_elems = tile_len * hd;
            for (uint32_t idx = tid; idx < total_elems; idx += 128u) {
                const uint32_t kk = idx / hd;
                const uint32_t d = idx % hd;
                const uint32_t ring_slot = (wg_vis_start + tile_base + kk) % sliding_window;
                const uint64_t kv_off = (uint64_t(ring_slot) * n_kv + hkv) * hd + d;
                s_k[kk][d] = k_ctx_ring[kv_off];
                s_v[kk][d] = v_ctx_ring[kv_off];
            }
        }
        __syncthreads();

        if (valid_q) {
            for (uint32_t kk = 0; kk < tile_len; ++kk) {
                const uint32_t k_pos = wg_vis_start + tile_base + kk;
                if (k_pos < my_sw_start) continue;

                float dot = 0.0f;
                if (d0 + kElemsPerLane <= hd) {
                    if constexpr (kElemsPerLane == 4u) {
                        const uint2 kv = *reinterpret_cast<const uint2*>(&s_k[kk][d0]);
                        dot += q_reg[0] * __uint_as_float(kv.x << 16);
                        dot += q_reg[1] * __uint_as_float(kv.x & 0xFFFF0000u);
                        dot += q_reg[2] * __uint_as_float(kv.y << 16);
                        dot += q_reg[3] * __uint_as_float(kv.y & 0xFFFF0000u);
                    } else if constexpr (kElemsPerLane == 8u) {
                        const uint4 kv = *reinterpret_cast<const uint4*>(&s_k[kk][d0]);
                        dot += q_reg[0] * __uint_as_float(kv.x << 16);
                        dot += q_reg[1] * __uint_as_float(kv.x & 0xFFFF0000u);
                        dot += q_reg[2] * __uint_as_float(kv.y << 16);
                        dot += q_reg[3] * __uint_as_float(kv.y & 0xFFFF0000u);
                        dot += q_reg[4] * __uint_as_float(kv.z << 16);
                        dot += q_reg[5] * __uint_as_float(kv.z & 0xFFFF0000u);
                        dot += q_reg[6] * __uint_as_float(kv.w << 16);
                        dot += q_reg[7] * __uint_as_float(kv.w & 0xFFFF0000u);
                    } else {
                        const uint32_t kv = *reinterpret_cast<const uint32_t*>(&s_k[kk][d0]);
                        dot += q_reg[0] * __uint_as_float(kv << 16);
                        dot += q_reg[1] * __uint_as_float(kv & 0xFFFF0000u);
                    }
                } else {
#pragma unroll
                    for (uint32_t i = 0; i < kElemsPerLane; ++i) {
                        if (d0 + i < hd) dot += q_reg[i] * embdev::bf16_to_f32(s_k[kk][d0 + i]);
                    }
                }

                const float score = wave32_sum_xor(dot);
                const float m_new = (score > m_w) ? score : m_w;
                const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
                const float p = expf(score - m_new);
                l_w = l_w * alpha + p;
                m_w = m_new;

                if (d0 + kElemsPerLane <= hd) {
                    if constexpr (kElemsPerLane == 4u) {
                        const uint2 vv = *reinterpret_cast<const uint2*>(&s_v[kk][d0]);
                        o_reg[0] = o_reg[0] * alpha + p * __uint_as_float(vv.x << 16);
                        o_reg[1] = o_reg[1] * alpha + p * __uint_as_float(vv.x & 0xFFFF0000u);
                        o_reg[2] = o_reg[2] * alpha + p * __uint_as_float(vv.y << 16);
                        o_reg[3] = o_reg[3] * alpha + p * __uint_as_float(vv.y & 0xFFFF0000u);
                    } else if constexpr (kElemsPerLane == 8u) {
                        const uint4 vv = *reinterpret_cast<const uint4*>(&s_v[kk][d0]);
                        o_reg[0] = o_reg[0] * alpha + p * __uint_as_float(vv.x << 16);
                        o_reg[1] = o_reg[1] * alpha + p * __uint_as_float(vv.x & 0xFFFF0000u);
                        o_reg[2] = o_reg[2] * alpha + p * __uint_as_float(vv.y << 16);
                        o_reg[3] = o_reg[3] * alpha + p * __uint_as_float(vv.y & 0xFFFF0000u);
                        o_reg[4] = o_reg[4] * alpha + p * __uint_as_float(vv.z << 16);
                        o_reg[5] = o_reg[5] * alpha + p * __uint_as_float(vv.z & 0xFFFF0000u);
                        o_reg[6] = o_reg[6] * alpha + p * __uint_as_float(vv.w << 16);
                        o_reg[7] = o_reg[7] * alpha + p * __uint_as_float(vv.w & 0xFFFF0000u);
                    } else {
                        const uint32_t vv = *reinterpret_cast<const uint32_t*>(&s_v[kk][d0]);
                        o_reg[0] = o_reg[0] * alpha + p * __uint_as_float(vv << 16);
                        o_reg[1] = o_reg[1] * alpha + p * __uint_as_float(vv & 0xFFFF0000u);
                    }
                } else {
#pragma unroll
                    for (uint32_t i = 0; i < kElemsPerLane; ++i) {
                        if (d0 + i < hd) {
                            o_reg[i] =
                                o_reg[i] * alpha + p * embdev::bf16_to_f32(s_v[kk][d0 + i]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!valid_q) return;

    // 2. Self-block noise keys (directly over 0..my_n_noise-1 — zero wasted tail iterations)
    const bool vec_f32 = ((hd & 3u) == 0u);
    for (uint32_t j = 0; j < my_n_noise; ++j) {
        const uint64_t kv_off = (uint64_t(j) * n_kv + hkv) * hd;

        float dot = 0.0f;
        if (vec_f32 && d0 + kElemsPerLane <= hd) {
            if constexpr (kElemsPerLane == 4u) {
                const float4 kv = *reinterpret_cast<const float4*>(k_noise + kv_off + d0);
                dot += q_reg[0] * kv.x + q_reg[1] * kv.y + q_reg[2] * kv.z + q_reg[3] * kv.w;
            } else if constexpr (kElemsPerLane == 8u) {
                const float4 kv0 = *reinterpret_cast<const float4*>(k_noise + kv_off + d0);
                const float4 kv1 = *reinterpret_cast<const float4*>(k_noise + kv_off + d0 + 4u);
                dot += q_reg[0] * kv0.x + q_reg[1] * kv0.y + q_reg[2] * kv0.z + q_reg[3] * kv0.w;
                dot += q_reg[4] * kv1.x + q_reg[5] * kv1.y + q_reg[6] * kv1.z + q_reg[7] * kv1.w;
            } else {
                dot += q_reg[0] * k_noise[kv_off + d0] + q_reg[1] * k_noise[kv_off + d0 + 1u];
            }
        } else {
#pragma unroll
            for (uint32_t i = 0; i < kElemsPerLane; ++i) {
                if (d0 + i < hd) dot += q_reg[i] * k_noise[kv_off + d0 + i];
            }
        }

        const float score = wave32_sum_xor(dot);
        const float m_new = (score > m_w) ? score : m_w;
        const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        const float p = expf(score - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;

        if (vec_f32 && d0 + kElemsPerLane <= hd) {
            if constexpr (kElemsPerLane == 4u) {
                const float4 vv = *reinterpret_cast<const float4*>(v_noise + kv_off + d0);
                o_reg[0] = o_reg[0] * alpha + p * vv.x;
                o_reg[1] = o_reg[1] * alpha + p * vv.y;
                o_reg[2] = o_reg[2] * alpha + p * vv.z;
                o_reg[3] = o_reg[3] * alpha + p * vv.w;
            } else if constexpr (kElemsPerLane == 8u) {
                const float4 vv0 = *reinterpret_cast<const float4*>(v_noise + kv_off + d0);
                const float4 vv1 = *reinterpret_cast<const float4*>(v_noise + kv_off + d0 + 4u);
                o_reg[0] = o_reg[0] * alpha + p * vv0.x;
                o_reg[1] = o_reg[1] * alpha + p * vv0.y;
                o_reg[2] = o_reg[2] * alpha + p * vv0.z;
                o_reg[3] = o_reg[3] * alpha + p * vv0.w;
                o_reg[4] = o_reg[4] * alpha + p * vv1.x;
                o_reg[5] = o_reg[5] * alpha + p * vv1.y;
                o_reg[6] = o_reg[6] * alpha + p * vv1.z;
                o_reg[7] = o_reg[7] * alpha + p * vv1.w;
            } else {
                o_reg[0] = o_reg[0] * alpha + p * v_noise[kv_off + d0];
                o_reg[1] = o_reg[1] * alpha + p * v_noise[kv_off + d0 + 1u];
            }
        } else {
#pragma unroll
            for (uint32_t i = 0; i < kElemsPerLane; ++i) {
                if (d0 + i < hd) o_reg[i] = o_reg[i] * alpha + p * v_noise[kv_off + d0 + i];
            }
        }
    }

    const float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
    if (vec_f32 && d0 + kElemsPerLane <= hd) {
        if constexpr (kElemsPerLane == 4u) {
            *reinterpret_cast<float4*>(out + q_off + d0) =
                make_float4(o_reg[0] * inv_l, o_reg[1] * inv_l, o_reg[2] * inv_l, o_reg[3] * inv_l);
        } else if constexpr (kElemsPerLane == 8u) {
            *reinterpret_cast<float4*>(out + q_off + d0) =
                make_float4(o_reg[0] * inv_l, o_reg[1] * inv_l, o_reg[2] * inv_l, o_reg[3] * inv_l);
            *reinterpret_cast<float4*>(out + q_off + d0 + 4u) =
                make_float4(o_reg[4] * inv_l, o_reg[5] * inv_l, o_reg[6] * inv_l, o_reg[7] * inv_l);
        } else {
            out[q_off + d0] = o_reg[0] * inv_l;
            out[q_off + d0 + 1u] = o_reg[1] * inv_l;
        }
    } else {
#pragma unroll
        for (uint32_t i = 0; i < kElemsPerLane; ++i) {
            if (d0 + i < hd) out[q_off + d0 + i] = o_reg[i] * inv_l;
        }
    }
}

// ===========================================================================
// 4. dflash2_topk_candidates (2-stage deterministic lowest-index tie-break)
// ===========================================================================
__device__ inline uint64_t pack_cand(float val, uint32_t idx) {
    const uint32_t key = embdev::f32_order_key(__float_as_uint(val));
    return (uint64_t(key) << 32) | uint64_t(~idx);
}

__device__ inline float unpack_cand_val(uint64_t c) {
    return __uint_as_float(embdev::f32_from_order_key(uint32_t(c >> 32)));
}

__device__ inline int32_t unpack_cand_idx(uint64_t c) {
    return int32_t(~uint32_t(c & 0xFFFFFFFFull));
}

__global__ void k_dflash2_topk_stage1(
    const float* __restrict__ logits,
    uint64_t* __restrict__ partials, // [M, G, K]
    uint32_t V,
    uint32_t G,
    uint32_t K,
    float    output_multiplier,
    float    softcap) {
    const uint32_t g = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (g >= G) return;
    const uint32_t tid = threadIdx.x; // 256 threads = 8 waves
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;

    const uint32_t start = g * kDFlash2TopkChunk;
    const uint32_t len = (start < V) ? ((V - start < kDFlash2TopkChunk) ? (V - start) : kDFlash2TopkChunk) : 0u;

    __shared__ float s_vals[kDFlash2TopkChunk];
    __shared__ uint64_t s_wave[8];

    const float* row = logits + uint64_t(m) * V + start;
    for (uint32_t i = tid; i < len; i += 256u) {
        float v = row[i];
        if (output_multiplier != 1.0f) v *= output_multiplier;
        if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
        s_vals[i] = v;
    }
    __syncthreads();

    uint64_t* out_chunk = partials + (uint64_t(m) * G + g) * K;
    const uint32_t take = (len < K) ? len : K;

    for (uint32_t r = 0; r < take; ++r) {
        uint64_t best = 0ull;
        for (uint32_t i = tid; i < len; i += 256u) {
            const float v = s_vals[i];
            if (v > -3.402823466e38f) {
                const uint64_t c = pack_cand(v, start + i);
                if (c > best) best = c;
            }
        }
        best = wave32_max_u64(best);
        if (lane == 0) s_wave[wave] = best;
        __syncthreads();

        if (tid == 0) {
            uint64_t gbest = s_wave[0];
#pragma unroll
            for (uint32_t w = 1; w < 8; ++w) {
                if (s_wave[w] > gbest) gbest = s_wave[w];
            }
            out_chunk[r] = gbest;
            const uint32_t best_idx = uint32_t(unpack_cand_idx(gbest));
            if (best_idx >= start && best_idx - start < len) {
                s_vals[best_idx - start] = -3.402823466e38f;
            }
        }
        __syncthreads();
    }
    for (uint32_t r = take + tid; r < K; r += 256u) {
        out_chunk[r] = 0ull;
    }
}

__global__ void k_dflash2_topk_stage2(
    uint64_t* __restrict__ partials, // [M, G, K] (consumed in place)
    int32_t* __restrict__ out_ids,   // [M, K]
    float* __restrict__ out_vals,    // [M, K]
    uint32_t G,
    uint32_t K) {
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x; // 256 threads = 8 waves
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;

    const uint32_t total = G * K;
    uint64_t* row = partials + uint64_t(m) * total;

    __shared__ uint64_t s_wave[8];
    __shared__ uint32_t s_wave_pos[8];

    for (uint32_t r = 0; r < K; ++r) {
        uint64_t best = 0ull;
        uint32_t best_pos = 0u;
        for (uint32_t i = tid; i < total; i += 256u) {
            const uint64_t c = row[i];
            if (c > best) {
                best = c;
                best_pos = i;
            }
        }
        // Wave32 max carrying position
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint64_t oc = __shfl_down(best, off, 32);
            const uint32_t op = __shfl_down(best_pos, off, 32);
            if (oc > best) {
                best = oc;
                best_pos = op;
            }
        }
        if (lane == 0) {
            s_wave[wave] = best;
            s_wave_pos[wave] = best_pos;
        }
        __syncthreads();

        if (tid == 0) {
            uint64_t gbest = s_wave[0];
            uint32_t gpos = s_wave_pos[0];
#pragma unroll
            for (uint32_t w = 1; w < 8; ++w) {
                if (s_wave[w] > gbest) {
                    gbest = s_wave[w];
                    gpos = s_wave_pos[w];
                }
            }
            out_ids[uint64_t(m) * K + r] = unpack_cand_idx(gbest);
            out_vals[uint64_t(m) * K + r] = unpack_cand_val(gbest);
            row[gpos] = 0ull;
        }
        __syncthreads();
    }
}

// ===========================================================================
// 5. dflash2_selector_lattice_f32 & dflash2_selector_walk
// ===========================================================================
__device__ __forceinline__ void selector_fill_pz_lds(
    const uint16_t* __restrict__ pred_row, const float* __restrict__ z_row,
    float* s_pz, uint32_t R, uint32_t tid) {
    if ((R & 7u) == 0u) {
        for (uint32_t r = tid * 8u; r < R; r += 256u * 8u) {
            const uint4 pv = *reinterpret_cast<const uint4*>(pred_row + r);
            const float4 zv0 = *reinterpret_cast<const float4*>(z_row + r);
            const float4 zv1 = *reinterpret_cast<const float4*>(z_row + r + 4u);
            *reinterpret_cast<float4*>(s_pz + r) = make_float4(
                __uint_as_float(pv.x << 16) * zv0.x,
                __uint_as_float(pv.x & 0xFFFF0000u) * zv0.y,
                __uint_as_float(pv.y << 16) * zv0.z,
                __uint_as_float(pv.y & 0xFFFF0000u) * zv0.w);
            *reinterpret_cast<float4*>(s_pz + r + 4u) = make_float4(
                __uint_as_float(pv.z << 16) * zv1.x,
                __uint_as_float(pv.z & 0xFFFF0000u) * zv1.y,
                __uint_as_float(pv.w << 16) * zv1.z,
                __uint_as_float(pv.w & 0xFFFF0000u) * zv1.w);
        }
    } else {
        for (uint32_t r = tid; r < R; r += 256u) {
            s_pz[r] = embdev::bf16_to_f32(pred_row[r]) * z_row[r];
        }
    }
}

__device__ __forceinline__ float selector_dot_pz_succ(
    const float* s_pz, const uint16_t* __restrict__ succ_row, uint32_t R, uint32_t lane) {
    float dot = 0.0f;
    if ((R & 7u) == 0u) {
        for (uint32_t r = lane * 8u; r < R; r += 32u * 8u) {
            const uint4 sv = *reinterpret_cast<const uint4*>(succ_row + r);
            const float4 p0 = *reinterpret_cast<const float4*>(s_pz + r);
            const float4 p1 = *reinterpret_cast<const float4*>(s_pz + r + 4u);
            dot += p0.x * __uint_as_float(sv.x << 16);
            dot += p0.y * __uint_as_float(sv.x & 0xFFFF0000u);
            dot += p0.z * __uint_as_float(sv.y << 16);
            dot += p0.w * __uint_as_float(sv.y & 0xFFFF0000u);
            dot += p1.x * __uint_as_float(sv.z << 16);
            dot += p1.y * __uint_as_float(sv.z & 0xFFFF0000u);
            dot += p1.z * __uint_as_float(sv.w << 16);
            dot += p1.w * __uint_as_float(sv.w & 0xFFFF0000u);
        }
    } else {
        for (uint32_t r = lane; r < R; r += 32u) {
            dot += s_pz[r] * embdev::bf16_to_f32(succ_row[r]);
        }
    }
    return wave32_sum(dot);
}

__global__ void k_dflash2_selector_lattice_f32(
    const uint16_t* __restrict__ pred_cb_bf16,
    const uint16_t* __restrict__ succ_cb_bf16,
    const float* __restrict__ z,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ unary_logits,
    const int32_t* __restrict__ anchor_token_dev,
    int32_t  anchor_token_host,
    float* __restrict__ out_lattice,
    uint32_t K,
    uint32_t R) {
    const uint32_t p = blockIdx.x; // 0..K-1
    const uint32_t e = blockIdx.y; // 0..E-1
    if (p >= K) return;
    const uint32_t tid = threadIdx.x; // 256 threads = 8 waves
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;

    float* row_out = out_lattice + (uint64_t(e) * K + p) * K;
    if (e == 0 && p > 0) {
        for (uint32_t c = tid; c < K; c += 256u) row_out[c] = 0.0f;
        return;
    }

    extern __shared__ float s_pz[]; // [R]
    const int32_t pred_tok = (e == 0)
                                 ? (anchor_token_dev ? *anchor_token_dev : anchor_token_host)
                                 : cand_ids[uint64_t(e - 1u) * K + p];
    const uint16_t* pred_row = pred_cb_bf16 + uint64_t(pred_tok) * R;
    const float* z_row = z + uint64_t(e) * R;

    selector_fill_pz_lds(pred_row, z_row, s_pz, R, tid);
    __syncthreads();

    const int32_t* cand_e = cand_ids + uint64_t(e) * K;
    const float* unary_e = unary_logits + uint64_t(e) * K;

    for (uint32_t c = wave; c < K; c += 8u) {
        const uint16_t* succ_row = succ_cb_bf16 + uint64_t(cand_e[c]) * R;
        const float dot = selector_dot_pz_succ(s_pz, succ_row, R, lane);
        if (lane == 0) {
            row_out[c] = unary_e[c] + dot;
        }
    }
}

// Matches ember::spec::Rng bit-for-bit!
__device__ inline double spec_rng_next_f64(uint64_t& state) {
    uint64_t x = state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state = x;
    const uint64_t v = x * 0x2545F4914F6CDD1Dull;
    return double(v >> 11) * (1.0 / 9007199254740992.0);
}

__device__ __forceinline__ uint32_t selector_walk_step(
    const float* __restrict__ scores, const int32_t* __restrict__ cand_e,
    double* __restrict__ probs_e, uint32_t K, float temperature, uint64_t& rng_state) {
    if (temperature <= 0.0f) {
        uint32_t best_c = 0u;
        float best_s = scores[0];
        for (uint32_t c = 1; c < K; ++c) {
            if (scores[c] > best_s) {
                best_s = scores[c];
                best_c = c;
            }
        }
        for (uint32_t c = 0; c < K; ++c) {
            probs_e[c] = (c == best_c) ? 1.0 : 0.0;
        }
        return best_c;
    }
    const double inv_t = 1.0 / double(temperature);
    double smax = double(scores[0]) * inv_t;
    for (uint32_t c = 1; c < K; ++c) {
        const double v = double(scores[c]) * inv_t;
        if (v > smax) smax = v;
    }
    double sum = 0.0;
    for (uint32_t c = 0; c < K; ++c) {
        const double w = exp(double(scores[c]) * inv_t - smax);
        probs_e[c] = w;
        sum += w;
    }
    const double inv_sum = (sum > 0.0) ? (1.0 / sum) : 0.0;
    for (uint32_t c = 0; c < K; ++c) probs_e[c] *= inv_sum;

    const double u = spec_rng_next_f64(rng_state);
    double acc = 0.0;
    uint32_t chosen = K - 1u;
    for (uint32_t c = 0; c < K; ++c) {
        acc += probs_e[c];
        if (u < acc) {
            chosen = c;
            break;
        }
    }
    (void)cand_e;
    return chosen;
}

__global__ void k_dflash2_selector_walk(
    const float* __restrict__ lattice,
    const int32_t* __restrict__ cand_ids,
    int32_t* __restrict__ out_draft_tokens,
    double* __restrict__ out_probs,
    uint64_t* __restrict__ rng_state_dev,
    uint64_t rng_seed_host,
    uint32_t E,
    uint32_t K,
    float    temperature) {
    if (threadIdx.x != 0) return;

    uint64_t rng_state = rng_state_dev ? *rng_state_dev
                                       : (rng_seed_host != 0 ? rng_seed_host : 0x9E3779B97F4A7C15ull);
    uint32_t prev_idx = 0u;

    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t row_idx = (e == 0) ? 0u : prev_idx;
        const float* scores = lattice + (uint64_t(e) * K + row_idx) * K;
        const int32_t* cand_e = cand_ids + uint64_t(e) * K;
        double* probs_e = out_probs + uint64_t(e) * K;

        const uint32_t chosen =
            selector_walk_step(scores, cand_e, probs_e, K, temperature, rng_state);
        prev_idx = chosen;
        out_draft_tokens[e] = cand_e[chosen];
    }

    if (rng_state_dev) *rng_state_dev = rng_state;
}

// Fused pruned selector: computes ONLY the 1 active predecessor row per step e (pruning ~92.8%
// of the [E, K, K] lattice work when full lattice_ws output is not requested).
__global__ void __launch_bounds__(256)
k_dflash2_selector_fused_walk(
    const uint16_t* __restrict__ pred_cb_bf16,
    const uint16_t* __restrict__ succ_cb_bf16,
    const float* __restrict__ z,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ unary_logits,
    const int32_t* __restrict__ anchor_token_dev,
    int32_t  anchor_token_host,
    int32_t* __restrict__ out_draft_tokens,
    double* __restrict__ out_probs,
    uint64_t* __restrict__ rng_state_dev,
    uint64_t rng_seed_host,
    uint32_t E,
    uint32_t K,
    uint32_t R,
    float    temperature) {
    extern __shared__ float smem_sel[]; // [R] s_pz followed by [K] s_scores
    float* s_pz = smem_sel;
    float* s_scores = smem_sel + R;
    __shared__ int32_t s_pred_tok;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;

    uint64_t rng_state = 0ull;
    if (tid == 0u) {
        s_pred_tok = anchor_token_dev ? *anchor_token_dev : anchor_token_host;
        rng_state = rng_state_dev ? *rng_state_dev
                                  : (rng_seed_host != 0 ? rng_seed_host : 0x9E3779B97F4A7C15ull);
    }
    __syncthreads();

    for (uint32_t e = 0; e < E; ++e) {
        const uint16_t* pred_row = pred_cb_bf16 + uint64_t(s_pred_tok) * R;
        const float* z_row = z + uint64_t(e) * R;
        selector_fill_pz_lds(pred_row, z_row, s_pz, R, tid);
        __syncthreads();

        const int32_t* cand_e = cand_ids + uint64_t(e) * K;
        const float* unary_e = unary_logits + uint64_t(e) * K;
        for (uint32_t c = wave; c < K; c += 8u) {
            const uint16_t* succ_row = succ_cb_bf16 + uint64_t(cand_e[c]) * R;
            const float dot = selector_dot_pz_succ(s_pz, succ_row, R, lane);
            if (lane == 0u) s_scores[c] = unary_e[c] + dot;
        }
        __syncthreads();

        if (tid == 0u) {
            double* probs_e = out_probs + uint64_t(e) * K;
            const uint32_t chosen =
                selector_walk_step(s_scores, cand_e, probs_e, K, temperature, rng_state);
            const int32_t tok = cand_e[chosen];
            out_draft_tokens[e] = tok;
            s_pred_tok = tok;
        }
        __syncthreads();
    }

    if (tid == 0u && rng_state_dev) *rng_state_dev = rng_state;
}

__global__ void k_dflash2_swiglu_mul_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    uint32_t n) {
    if (uint64_t(blockIdx.x) * blockDim.x >= n) return;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = embdev::silu_f32(gate[i]) * up[i];
    }
}

} // namespace

// ===========================================================================
// Host Launchers
// ===========================================================================
void dflash2_grouped_conv_f32(
    rt::Device& /*d*/, rt::StreamHandle s,
    const float* x,
    const float* base_kernel,
    const float* deltas,
    float*       residual,
    const float* norm_w,
    float*       out,
    uint32_t     n_blocks,
    uint32_t     block_size,
    uint32_t     H,
    uint32_t     k_conv,
    uint32_t     group_size,
    uint32_t     side,
    float        eps) {
    if (!x || !base_kernel || !deltas) {
        throw std::invalid_argument("dflash2_grouped_conv_f32: null input pointer");
    }
    if (n_blocks == 0 || block_size == 0 || H == 0 || k_conv == 0 || group_size == 0 ||
        (H % group_size) != 0 || side > 1u) {
        throw std::invalid_argument("dflash2_grouped_conv_f32: invalid dimensions or side");
    }
    const uint32_t M = n_blocks * block_size;
    const uint32_t n_groups = H / group_size;
    auto stream = static_cast<hipStream_t>(s);

    if (side == 1u && residual != nullptr && norm_w != nullptr) {
        if (!out) {
            throw std::invalid_argument("dflash2_grouped_conv_f32: fused finish+RMSNorm requires out");
        }
        const uint32_t gx = embdev::rdna4_wave_pad_x(M, 1u, 256u);
        DFLASH2_LAUNCH(k_dflash2_grouped_conv_finish_rmsnorm, dim3(gx), dim3(256), 0, stream,
                       x, base_kernel, deltas, residual, norm_w, out,
                       block_size, H, k_conv, group_size, n_groups, eps, M);
    } else {
        if (side == 0u && !out) {
            throw std::invalid_argument("dflash2_grouped_conv_f32: prepare requires out");
        }
        if (side == 1u && !residual && !out) {
            throw std::invalid_argument("dflash2_grouped_conv_f32: finish requires residual or out");
        }
        const dim3 grid(embdev::rdna4_wave_pad_x((H + 255u) / 256u, M, 256u), M);
        DFLASH2_LAUNCH(k_dflash2_grouped_conv_plain, grid, dim3(256), 0, stream,
                       x, base_kernel, deltas, residual, out,
                       block_size, H, k_conv, group_size, n_groups, side);
    }
}

void dflash2_qk_norm_rope_f32(
    rt::Device& /*d*/, rt::StreamHandle s,
    const float*           x,
    const float*           w_norm,
    float*                 y,
    const int32_t*         positions_dev,
    const DFlash2SlotMeta* meta_dev,
    int32_t                base_pos,
    uint32_t               M,
    uint32_t               n_heads,
    uint32_t               hd,
    uint32_t               rope_dims,
    float                  rope_theta,
    float                  eps) {
    if (!x || !w_norm || !y) {
        throw std::invalid_argument("dflash2_qk_norm_rope_f32: null pointer");
    }
    if (M == 0 || n_heads == 0 || hd == 0 || rope_dims == 0 || rope_dims > hd || (rope_dims & 1u)) {
        throw std::invalid_argument("dflash2_qk_norm_rope_f32: invalid dims");
    }
    const uint32_t block = (hd <= 128u) ? 128u : 256u;
    const size_t smem = (size_t(hd) + size_t(block >> 5)) * sizeof(float);
    auto stream = static_cast<hipStream_t>(s);
    const uint32_t gx = embdev::rdna4_wave_pad_x(n_heads, M, block);
    DFLASH2_LAUNCH(k_dflash2_qk_norm_rope_f32, dim3(gx, M), dim3(block), smem, stream,
                   x, w_norm, y, positions_dev, meta_dev, base_pos,
                   n_heads, hd, rope_dims, rope_theta, eps);
}

void dflash2_ctx_kv_write_ring_bf16(
    rt::Device& /*d*/, rt::StreamHandle s,
    const float*           k_in,
    const float*           v_in,
    const float*           w_k_norm,
    uint16_t*              k_ring,
    uint16_t*              v_ring,
    const DFlash2SlotMeta* meta_dev,
    uint32_t               start_pos,
    int32_t                rope_delta,
    uint32_t               c,
    uint32_t               n_kv,
    uint32_t               hd,
    uint32_t               rope_dims,
    uint32_t               sliding_window,
    float                  rope_theta,
    float                  eps) {
    if (c == 0) return;
    if (!k_in || !v_in || !w_k_norm || !k_ring || !v_ring) {
        throw std::invalid_argument("dflash2_ctx_kv_write_ring_bf16: null pointer");
    }
    if (n_kv == 0 || hd == 0 || rope_dims == 0 || rope_dims > hd || (rope_dims & 1u) ||
        sliding_window == 0) {
        throw std::invalid_argument("dflash2_ctx_kv_write_ring_bf16: invalid dims");
    }
    const uint32_t block = (hd <= 128u) ? 128u : 256u;
    const size_t smem = (size_t(hd) + size_t(block >> 5)) * sizeof(float);
    auto stream = static_cast<hipStream_t>(s);
    const uint32_t gx = embdev::rdna4_wave_pad_x(n_kv, c, block);
    DFLASH2_LAUNCH(k_dflash2_ctx_kv_write_ring_bf16, dim3(gx, c), dim3(block), smem, stream,
                   k_in, v_in, w_k_norm, k_ring, v_ring, meta_dev, start_pos, rope_delta,
                   n_kv, hd, rope_dims, sliding_window, rope_theta, eps);
}

void dflash2_attn_sw_f32(
    rt::Device& /*d*/, rt::StreamHandle s,
    const float*           q_noise,
    const float*           k_noise,
    const float*           v_noise,
    const uint16_t*        k_ctx_ring,
    const uint16_t*        v_ctx_ring,
    float*                 out,
    const DFlash2SlotMeta* meta_dev,
    uint32_t               kv_len_host,
    uint32_t               kv_pos_host,
    uint32_t               B,
    uint32_t               n_q,
    uint32_t               n_kv,
    uint32_t               hd,
    uint32_t               sliding_window,
    bool                   is_causal) {
    if (!q_noise || !k_noise || !v_noise || !k_ctx_ring || !v_ctx_ring || !out) {
        throw std::invalid_argument("dflash2_attn_sw_f32: null pointer");
    }
    if (B == 0 || n_q == 0 || n_kv == 0 || (n_q % n_kv) != 0 || hd == 0 || hd > 256u ||
        sliding_window == 0) {
        throw std::invalid_argument("dflash2_attn_sw_f32: invalid dims");
    }
    auto stream = static_cast<hipStream_t>(s);
    const uint32_t gqa_ratio = n_q / n_kv;
    const uint32_t n_q_per_kv = B * gqa_ratio;
    const uint32_t wgs_per_kv = (n_q_per_kv + 3u) >> 2;
    const uint32_t n_wgs = n_kv * wgs_per_kv;
    const dim3 grid(embdev::rdna4_wave_pad_x(n_wgs, 1u, 128u));
    const dim3 block(128);
    const uint32_t causal_u32 = is_causal ? 1u : 0u;
    if (hd <= 64u) {
        DFLASH2_LAUNCH((k_dflash2_attn_sw_f32<2u>), grid, block, 0, stream,
                       q_noise, k_noise, v_noise, k_ctx_ring, v_ctx_ring, out,
                       meta_dev, kv_len_host, kv_pos_host, B, n_q, n_kv, hd,
                       sliding_window, causal_u32);
    } else if (hd <= 128u) {
        DFLASH2_LAUNCH((k_dflash2_attn_sw_f32<4u>), grid, block, 0, stream,
                       q_noise, k_noise, v_noise, k_ctx_ring, v_ctx_ring, out,
                       meta_dev, kv_len_host, kv_pos_host, B, n_q, n_kv, hd,
                       sliding_window, causal_u32);
    } else {
        DFLASH2_LAUNCH((k_dflash2_attn_sw_f32<8u>), grid, block, 0, stream,
                       q_noise, k_noise, v_noise, k_ctx_ring, v_ctx_ring, out,
                       meta_dev, kv_len_host, kv_pos_host, B, n_q, n_kv, hd,
                       sliding_window, causal_u32);
    }
}

void dflash2_topk_candidates(
    rt::Device& /*d*/, rt::StreamHandle s,
    const float* logits,
    void*        ws,
    int32_t*     out_ids,
    float*       out_vals,
    uint32_t     M,
    uint32_t     V,
    uint32_t     K,
    float        output_multiplier,
    float        softcap) {
    if (!logits || !ws || !out_ids || !out_vals) {
        throw std::invalid_argument("dflash2_topk_candidates: null pointer");
    }
    if (M == 0 || V == 0 || K == 0 || K > V || K > 64u) {
        throw std::invalid_argument("dflash2_topk_candidates: invalid M/V/K");
    }
    const uint32_t G = (V + kDFlash2TopkChunk - 1u) / kDFlash2TopkChunk;
    auto* partials = static_cast<uint64_t*>(ws);
    auto stream = static_cast<hipStream_t>(s);

    const uint32_t gx = embdev::rdna4_wave_pad_x(G, M, 256u);
    DFLASH2_LAUNCH(k_dflash2_topk_stage1, dim3(gx, M), dim3(256), 0, stream,
                   logits, partials, V, G, K, output_multiplier, softcap);
    DFLASH2_LAUNCH(k_dflash2_topk_stage2, dim3(M), dim3(256), 0, stream,
                   partials, out_ids, out_vals, G, K);
}

void dflash2_selector_lattice_f32(
    rt::Device& /*d*/, rt::StreamHandle s,
    const uint16_t* pred_cb_bf16,
    const uint16_t* succ_cb_bf16,
    const float*    z,
    const int32_t*  cand_ids,
    const float*    unary_logits,
    const int32_t*  anchor_token_dev,
    int32_t         anchor_token_host,
    float*          out_lattice,
    uint32_t        E,
    uint32_t        K,
    uint32_t        R,
    uint32_t        V) {
    if (!pred_cb_bf16 || !succ_cb_bf16 || !z || !cand_ids || !unary_logits || !out_lattice) {
        throw std::invalid_argument("dflash2_selector_lattice_f32: null pointer");
    }
    if (E == 0 || K == 0 || R == 0 || R > 2048u || V == 0) {
        throw std::invalid_argument("dflash2_selector_lattice_f32: invalid dims");
    }
    auto stream = static_cast<hipStream_t>(s);
    const size_t smem = size_t(R) * sizeof(float);
    const uint32_t gx = embdev::rdna4_wave_pad_x(K, E, 256u);
    DFLASH2_LAUNCH(k_dflash2_selector_lattice_f32, dim3(gx, E), dim3(256), smem, stream,
                   pred_cb_bf16, succ_cb_bf16, z, cand_ids, unary_logits,
                   anchor_token_dev, anchor_token_host, out_lattice, K, R);
}

void dflash2_selector_walk(
    rt::Device& /*d*/, rt::StreamHandle s,
    const float*   lattice,
    const int32_t* cand_ids,
    int32_t*       out_draft_tokens,
    double*        out_probs,
    uint64_t*      rng_state_dev,
    uint64_t       rng_seed_host,
    uint32_t       E,
    uint32_t       K,
    float          temperature) {
    if (!lattice || !cand_ids || !out_draft_tokens || !out_probs) {
        throw std::invalid_argument("dflash2_selector_walk: null pointer");
    }
    if (E == 0 || K == 0) {
        throw std::invalid_argument("dflash2_selector_walk: invalid dims");
    }
    auto stream = static_cast<hipStream_t>(s);
    DFLASH2_LAUNCH(k_dflash2_selector_walk, dim3(1), dim3(32), 0, stream,
                   lattice, cand_ids, out_draft_tokens, out_probs,
                   rng_state_dev, rng_seed_host, E, K, temperature);
}

void dflash2_selector_score_and_walk(
    rt::Device& d, rt::StreamHandle s,
    const uint16_t* pred_cb_bf16,
    const uint16_t* succ_cb_bf16,
    const float*    z,
    const int32_t*  cand_ids,
    const float*    unary_logits,
    const int32_t*  anchor_token_dev,
    int32_t         anchor_token_host,
    float*          lattice_ws,
    int32_t*        out_draft_tokens,
    double*         out_probs,
    uint64_t*       rng_state_dev,
    uint64_t        rng_seed_host,
    uint32_t        E,
    uint32_t        K,
    uint32_t        R,
    uint32_t        V,
    float           temperature) {
    if (lattice_ws == nullptr) {
        if (!pred_cb_bf16 || !succ_cb_bf16 || !z || !cand_ids || !unary_logits ||
            !out_draft_tokens || !out_probs) {
            throw std::invalid_argument("dflash2_selector_score_and_walk: null pointer");
        }
        if (E == 0 || K == 0 || R == 0 || R > 2048u || V == 0) {
            throw std::invalid_argument("dflash2_selector_score_and_walk: invalid dims");
        }
        auto stream = static_cast<hipStream_t>(s);
        const size_t smem = (size_t(R) + size_t(K)) * sizeof(float);
        DFLASH2_LAUNCH(k_dflash2_selector_fused_walk, dim3(1), dim3(256), smem, stream,
                       pred_cb_bf16, succ_cb_bf16, z, cand_ids, unary_logits,
                       anchor_token_dev, anchor_token_host, out_draft_tokens, out_probs,
                       rng_state_dev, rng_seed_host, E, K, R, temperature);
        return;
    }
    dflash2_selector_lattice_f32(d, s, pred_cb_bf16, succ_cb_bf16, z, cand_ids, unary_logits,
                                 anchor_token_dev, anchor_token_host, lattice_ws, E, K, R, V);
    dflash2_selector_walk(d, s, lattice_ws, cand_ids, out_draft_tokens, out_probs,
                          rng_state_dev, rng_seed_host, E, K, temperature);
}

void dflash2_swiglu_mul_f32(
    rt::Device& /*d*/, rt::StreamHandle s,
    const float* gate,
    const float* up,
    float*       out,
    uint32_t     n) {
    if (n == 0) return;
    if (!gate || !up || !out) {
        throw std::invalid_argument("dflash2_swiglu_mul_f32: null pointer");
    }
    auto stream = static_cast<hipStream_t>(s);
    const uint32_t gx = embdev::rdna4_wave_pad_x((n + 255u) / 256u, 1u, 256u);
    DFLASH2_LAUNCH(k_dflash2_swiglu_mul_f32, dim3(gx), dim3(256), 0, stream,
                   gate, up, out, n);
}

} // namespace ember::kern
