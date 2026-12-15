// ember — RMSNorm variants + GDN gated norm (P1a, item 5; DESIGN 2.1).
//
// All fp32 in/out, weights multiplied AS STORED (the GGUF +1 fold), wave32,
// 256-thread blocks, batched over M tokens. No atomics of any kind:
// reductions are fixed-order LDS trees, so identical inputs give identical
// bits.
#include "ember/kernels.h"

#include "hip_common.h"

#include <hip/hip_runtime.h>

#include <stdexcept>

namespace ember::kern {
namespace embdev = ::ember::dev;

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

constexpr uint32_t kBlock = 256;
constexpr uint32_t kWaves = kBlock / 32u;

__device__ __forceinline__ bool is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

__device__ __forceinline__ float wave_sum32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float block_sum_w32(float* red, float v, uint32_t tid) {
    v = wave_sum32(v);
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    if (lane == 0u) red[warp] = v;
    __syncthreads();
    const float s0 = (red[0] + red[1]) + (red[2] + red[3]);
    const float s1 = (red[4] + red[5]) + (red[6] + red[7]);
    return s0 + s1;
}

__global__ void __launch_bounds__(kBlock)
k_rmsnorm_plain(const float* __restrict__ x, const float* __restrict__ w,
                float* __restrict__ y, uint32_t M, uint32_t H, float eps) {
    __shared__ float red[kWaves];
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const float* xm = x + size_t(m) * H;
    float* ym = y + size_t(m) * H;

    float ss = 0.0f;
    const bool vec4 = ((H & 3u) == 0u) && is_aligned16(xm) && is_aligned16(w) && is_aligned16(ym);
    if (vec4) {
        const uint32_t H4 = H >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xm);
        for (uint32_t i = threadIdx.x; i < H4; i += kBlock) {
            const float4 v = x4[i];
            ss += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
        }
        const float mean_sq = block_sum_w32(red, ss, threadIdx.x) / float(H);
        const float inv = rsqrtf(mean_sq + eps);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(ym);
        for (uint32_t i = threadIdx.x; i < H4; i += kBlock) {
            const float4 xv = x4[i];
            const float4 wv = w4[i];
            float4 out;
            out.x = xv.x * inv * wv.x;
            out.y = xv.y * inv * wv.y;
            out.z = xv.z * inv * wv.z;
            out.w = xv.w * inv * wv.w;
            y4[i] = out;
        }
        return;
    }

    for (uint32_t i = threadIdx.x; i < H; i += kBlock) {
        const float v = xm[i];
        ss += v * v;
    }
    const float mean_sq = block_sum_w32(red, ss, threadIdx.x) / float(H);
    const float inv = rsqrtf(mean_sq + eps);
    for (uint32_t i = threadIdx.x; i < H; i += kBlock) {
        ym[i] = xm[i] * inv * w[i];
    }
}

__global__ void __launch_bounds__(kBlock)
k_rmsnorm_grouped(const float* __restrict__ x, const float* __restrict__ w,
                  float* __restrict__ y, uint32_t M, uint32_t groups, uint32_t H,
                  float eps) {
    __shared__ float red[kWaves];
    const uint32_t m = blockIdx.x;
    const uint32_t g = blockIdx.y;
    if (m >= M) return;
    const size_t row = size_t(m) * groups * H + size_t(g) * H;
    const float* xm = x + row;
    float* ym = y + row;
    const float* wg = w + size_t(g) * H;

    float ss = 0.0f;
    const bool vec4 = ((H & 3u) == 0u) && is_aligned16(xm) && is_aligned16(wg) && is_aligned16(ym);
    if (vec4) {
        const uint32_t H4 = H >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xm);
        for (uint32_t i = threadIdx.x; i < H4; i += kBlock) {
            const float4 v = x4[i];
            ss += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
        }
        const float mean_sq = block_sum_w32(red, ss, threadIdx.x) / float(H);
        const float inv = rsqrtf(mean_sq + eps);
        const float4* w4 = reinterpret_cast<const float4*>(wg);
        float4* y4 = reinterpret_cast<float4*>(ym);
        for (uint32_t i = threadIdx.x; i < H4; i += kBlock) {
            const float4 xv = x4[i];
            const float4 wv = w4[i];
            float4 out;
            out.x = xv.x * inv * wv.x;
            out.y = xv.y * inv * wv.y;
            out.z = xv.z * inv * wv.z;
            out.w = xv.w * inv * wv.w;
            y4[i] = out;
        }
        return;
    }

    for (uint32_t i = threadIdx.x; i < H; i += kBlock) {
        const float v = xm[i];
        ss += v * v;
    }
    const float mean_sq = block_sum_w32(red, ss, threadIdx.x) / float(H);
    const float inv = rsqrtf(mean_sq + eps);
    for (uint32_t i = threadIdx.x; i < H; i += kBlock) {
        ym[i] = xm[i] * inv * wg[i];
    }
}

__global__ void __launch_bounds__(128)
k_rmsnorm_perhead_128(const float* __restrict__ x, const float* __restrict__ w,
                      float* __restrict__ y, uint32_t M, uint32_t heads, float eps) {
    __shared__ float red[4];
    const uint32_t m = blockIdx.x;
    const uint32_t h = blockIdx.y;
    if (m >= M) return;
    const uint32_t tid = threadIdx.x;
    const size_t row = (size_t(m) * heads + h) * 128u;
    const float* xm = x + row;
    float* ym = y + row;

    const float v = xm[tid];
    const float ss = wave_sum32(v * v);
    if ((tid & 31u) == 0u) red[tid >> 5] = ss;
    __syncthreads();
    const float mean_sq = ((red[0] + red[1]) + (red[2] + red[3])) / 128.0f;
    const float inv = rsqrtf(mean_sq + eps);
    ym[tid] = v * inv * w[tid];
}

__global__ void __launch_bounds__(kBlock)
k_rmsnorm_perhead(const float* __restrict__ x, const float* __restrict__ w,
                  float* __restrict__ y, uint32_t M, uint32_t heads, uint32_t hd,
                  float eps) {
    __shared__ float red[kWaves];
    const uint32_t m = blockIdx.x;
    const uint32_t h = blockIdx.y;
    if (m >= M) return;
    const size_t row = (size_t(m) * heads + h) * hd;
    const float* xm = x + row;
    float* ym = y + row;

    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < hd; i += kBlock) {
        const float v = xm[i];
        ss += v * v;
    }
    const float mean_sq = block_sum_w32(red, ss, threadIdx.x) / float(hd);
    const float inv = rsqrtf(mean_sq + eps);
    for (uint32_t i = threadIdx.x; i < hd; i += kBlock) {
        ym[i] = xm[i] * inv * w[i];
    }
}

__global__ void __launch_bounds__(128)
k_gdn_gated_norm_128(const float* __restrict__ o, const float* __restrict__ z,
                     const float* __restrict__ w, float* __restrict__ y, uint32_t M,
                     uint32_t heads, float eps) {
    __shared__ float red[4];
    const uint32_t m = blockIdx.x;
    const uint32_t h = blockIdx.y;
    if (m >= M) return;
    const uint32_t tid = threadIdx.x;
    const size_t row = (size_t(m) * heads + h) * 128u;
    const float* om = o + row;
    const float* zm = z + row;
    float* ym = y + row;

    const float v = om[tid];
    const float ss = wave_sum32(v * v);
    if ((tid & 31u) == 0u) red[tid >> 5] = ss;
    __syncthreads();
    const float mean_sq = ((red[0] + red[1]) + (red[2] + red[3])) / 128.0f;
    const float inv = rsqrtf(mean_sq + eps);
    // plain w (no +1: the GDN out norm is Qwen4ExpTextRMSNormGated with
    // weight initialised to ones and stored un-folded), gate = sigmoid
    ym[tid] = v * inv * w[tid] * embdev::sigmoid_f32(zm[tid]);
}

__global__ void __launch_bounds__(kBlock)
k_gdn_gated_norm(const float* __restrict__ o, const float* __restrict__ z,
                 const float* __restrict__ w, float* __restrict__ y, uint32_t M,
                 uint32_t heads, uint32_t hd, float eps) {
    __shared__ float red[kWaves];
    const uint32_t m = blockIdx.x;
    const uint32_t h = blockIdx.y;
    if (m >= M) return;
    const size_t row = (size_t(m) * heads + h) * hd;
    const float* om = o + row;
    const float* zm = z + row;
    float* ym = y + row;

    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < hd; i += kBlock) {
        const float v = om[i];
        ss += v * v;
    }
    const float mean_sq = block_sum_w32(red, ss, threadIdx.x) / float(hd);
    const float inv = rsqrtf(mean_sq + eps);
    for (uint32_t i = threadIdx.x; i < hd; i += kBlock) {
        // plain w (no +1: the GDN out norm is Qwen4ExpTextRMSNormGated with
        // weight initialised to ones and stored un-folded), gate = sigmoid
        ym[i] = om[i] * inv * w[i] * embdev::sigmoid_f32(zm[i]);
    }
}

} // namespace

void rmsnorm_plain(rt::Device& d, rt::StreamHandle s, const void* x, const void* w, void* y,
                   uint32_t M, uint32_t H, float eps) {
    (void)d;
    if (M == 0 || H == 0) throw std::runtime_error("rmsnorm_plain: zero dims");
    const uint32_t gx = embdev::rdna4_wave_pad_x(M, 1u, kBlock);
    EMBER_LAUNCH(k_rmsnorm_plain, dim3(gx), dim3(kBlock), 0,
                                 static_cast<hipStream_t>(s), (const float*)x,
                                 (const float*)w, (float*)y, M, H, eps);
}

void rmsnorm_grouped(rt::Device& d, rt::StreamHandle s, const void* x, const void* w, void* y,
                     uint32_t M, uint32_t groups, uint32_t H, float eps) {
    (void)d;
    if (M == 0 || groups == 0 || H == 0) throw std::runtime_error("rmsnorm_grouped: zero dims");
    const uint32_t gx = embdev::rdna4_wave_pad_x(M, groups, kBlock);
    EMBER_LAUNCH(k_rmsnorm_grouped, dim3(gx, groups), dim3(kBlock), 0,
                                 static_cast<hipStream_t>(s), (const float*)x, (const float*)w,
                                 (float*)y, M, groups, H, eps);
}

void rmsnorm_perhead(rt::Device& d, rt::StreamHandle s, const void* x, const void* w, void* y,
                     uint32_t M, uint32_t heads, uint32_t hd, float eps) {
    (void)d;
    if (M == 0 || heads == 0 || hd == 0) throw std::runtime_error("rmsnorm_perhead: zero dims");
    if (hd == 128u) {
        const uint32_t gx = embdev::rdna4_wave_pad_x(M, heads, 128u);
        EMBER_LAUNCH(k_rmsnorm_perhead_128, dim3(gx, heads), dim3(128u), 0,
                     static_cast<hipStream_t>(s), (const float*)x, (const float*)w, (float*)y, M,
                     heads, eps);
        return;
    }
    const uint32_t gx = embdev::rdna4_wave_pad_x(M, heads, kBlock);
    EMBER_LAUNCH(k_rmsnorm_perhead, dim3(gx, heads), dim3(kBlock), 0,
                                 static_cast<hipStream_t>(s), (const float*)x, (const float*)w,
                                 (float*)y, M, heads, hd, eps);
}

void gdn_gated_norm(rt::Device& d, rt::StreamHandle s, const void* o, const void* z, const void* w,
                    void* y, uint32_t M, uint32_t heads, uint32_t hd, float eps) {
    (void)d;
    if (M == 0 || heads == 0 || hd == 0) throw std::runtime_error("gdn_gated_norm: zero dims");
    if (hd == 128u) {
        const uint32_t gx = embdev::rdna4_wave_pad_x(M, heads, 128u);
        EMBER_LAUNCH(k_gdn_gated_norm_128, dim3(gx, heads), dim3(128u), 0,
                     static_cast<hipStream_t>(s), (const float*)o, (const float*)z,
                     (const float*)w, (float*)y, M, heads, eps);
        return;
    }
    const uint32_t gx = embdev::rdna4_wave_pad_x(M, heads, kBlock);
    EMBER_LAUNCH(k_gdn_gated_norm, dim3(gx, heads), dim3(kBlock), 0,
                                 static_cast<hipStream_t>(s), (const float*)o, (const float*)z,
                                 (const float*)w, (float*)y, M, heads, hd, eps);
}

} // namespace ember::kern
