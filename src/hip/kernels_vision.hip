// ember — HIP kernels for Qwen4-Exp / Qwen3-VL Vision Transformer (ViT).
//
// Wave32 everywhere, FP32 activations and online softmax, 0 register spills across
// gfx1100, gfx1151, and gfx1201.
#include "ember/kernels_vision.h"

#include "hip_common.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ember::kern {

#define EMBER_VIS_LAUNCH(kern, grid, block, smem, stream, ...)                        \
    do {                                                                              \
        kern<<<(grid), (block), (smem), (stream)>>>(__VA_ARGS__);                     \
        const hipError_t e_ = hipGetLastError();                                      \
        if (e_ != hipSuccess) {                                                       \
            throw std::runtime_error(std::string("HIP launch error at ") + __FILE__ + \
                                     ":" + std::to_string(__LINE__) + ": " #kern     \
                                     ": " + hipGetErrorString(e_));                   \
        }                                                                             \
    } while (0)

namespace {

namespace embdev = ::ember::dev;

constexpr uint32_t kVisBlock = 256u;

__device__ __forceinline__ float vis_wave_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ float vis_gelu_elem(float v, bool approx_tanh) {
    if (approx_tanh) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        constexpr float kCoeff = 0.044715f;
        const float inner = kSqrt2OverPi * (v + kCoeff * v * v * v);
        return 0.5f * v * (1.0f + tanhf(inner));
    }
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    return 0.5f * v * (1.0f + erff(v * kInvSqrt2));
}

__device__ __forceinline__ float vis_block_sum_256(float* s_w, float val, uint32_t tid) {
    const float ws = vis_wave_sum(val);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (lane == 0u) s_w[wave] = ws;
    __syncthreads();
    return ((s_w[0] + s_w[1]) + (s_w[2] + s_w[3])) + ((s_w[4] + s_w[5]) + (s_w[6] + s_w[7]));
}

// ---------------------------------------------------------------------------
// 1. LayerNorm: Grid (N), Block (256)
// ---------------------------------------------------------------------------
__global__ void k_vision_layernorm(const float* __restrict__ x, const float* __restrict__ w,
                                   const float* __restrict__ b, float* __restrict__ y,
                                   uint32_t N, uint32_t D, float eps) {
    __shared__ float s_w[8];
    const uint32_t row = blockIdx.x;
    if (row >= N) return;
    const uint32_t tid = threadIdx.x;
    const float* xr = x + size_t(row) * D;
    float* yr = y + size_t(row) * D;

    float sum = 0.0f;
    for (uint32_t d = tid; d < D; d += kVisBlock) {
        sum += xr[d];
    }
    const float mean = vis_block_sum_256(s_w, sum, tid) / float(D);

    float var_sum = 0.0f;
    for (uint32_t d = tid; d < D; d += kVisBlock) {
        const float diff = xr[d] - mean;
        var_sum += diff * diff;
    }
    const float inv_std = rsqrtf(vis_block_sum_256(s_w, var_sum, tid) / float(D) + eps);

    for (uint32_t d = tid; d < D; d += kVisBlock) {
        float v = (xr[d] - mean) * inv_std * w[d];
        if (b) v += b[d];
        yr[d] = v;
    }
}

// ---------------------------------------------------------------------------
// 2. Add bias (+ optional zero padding for cols in [D, stride)): Grid (N, ceil(stride/256))
// ---------------------------------------------------------------------------
__global__ void k_vision_add_bias(float* __restrict__ x, const float* __restrict__ bias,
                                  uint32_t N, uint32_t D, uint32_t stride) {
    const uint32_t row = blockIdx.x;
    if (row >= N) return; // uniform early-exit (RDNA 4 WAVE_PAD guard)
    const uint32_t col = blockIdx.y * kVisBlock + threadIdx.x;
    if (col >= stride) return;
    float* xr = x + size_t(row) * stride;
    if (col < D) {
        if (bias) xr[col] += bias[col];
    } else {
        xr[col] = 0.0f;
    }
}

// ---------------------------------------------------------------------------
// 3. Add bilinearly interpolated 2-D position embeddings: Grid (N, ceil(D/256))
// ---------------------------------------------------------------------------
__global__ void k_vision_add_pos_embed(float* __restrict__ x, const float* __restrict__ pos_table,
                                       const int32_t* __restrict__ idx4,
                                       const float* __restrict__ w4, uint32_t N, uint32_t D) {
    const uint32_t row = blockIdx.x;
    if (row >= N) return; // uniform early-exit (RDNA 4 WAVE_PAD guard)
    const uint32_t col = blockIdx.y * kVisBlock + threadIdx.x;
    if (col >= D) return;

    const int32_t* id = idx4 + size_t(row) * 4u;
    const float* wt = w4 + size_t(row) * 4u;
    float pe = 0.0f;
    pe += wt[0] * pos_table[size_t(id[0]) * D + col];
    pe += wt[1] * pos_table[size_t(id[1]) * D + col];
    pe += wt[2] * pos_table[size_t(id[2]) * D + col];
    pe += wt[3] * pos_table[size_t(id[3]) * D + col];
    x[size_t(row) * D + col] += pe;
}

// ---------------------------------------------------------------------------
// 4. Split QKV + bias + 2-D axial vision RoPE: Grid (N), Block (128)
//    1 WG per token computes cos/sin once across all nh heads.
// ---------------------------------------------------------------------------
__global__ void k_vision_qkv_axial_rope(const float* __restrict__ qkv,
                                        const float* __restrict__ bias,
                                        const int32_t* __restrict__ pos_hw,
                                        float* __restrict__ q_out, float* __restrict__ k_out,
                                        float* __restrict__ v_out, uint32_t N, uint32_t nh,
                                        uint32_t hd, double rope_theta) {
    __shared__ float s_cos[64]; // >= hd / 2 (36 for hd=72)
    __shared__ float s_sin[64];

    const uint32_t n = blockIdx.x;
    if (n >= N) return; // uniform early-exit (RDNA 4 WAVE_PAD guard)
    const uint32_t tid = threadIdx.x; // 0..127
    const uint32_t half_d = hd >> 1;
    const uint32_t quarter_d = half_d >> 1;
    const uint32_t D = nh * hd;

    if (tid < half_d) {
        const int32_t ph = pos_hw[size_t(n) * 2u + 0u];
        const int32_t pw = pos_hw[size_t(n) * 2u + 1u];
        const bool is_h = (tid < quarter_d);
        const uint32_t k_idx = is_h ? tid : (tid - quarter_d);
        const double inv_freq = pow(rope_theta, -double(2u * k_idx) / double(half_d));
        const double angle = double(is_h ? ph : pw) * inv_freq;
        double s_d, c_d;
        sincos(angle, &s_d, &c_d);
        s_cos[tid] = float(c_d);
        s_sin[tid] = float(s_d);
    }
    __syncthreads();

    const float c_f = (tid < half_d) ? s_cos[tid] : 0.0f;
    const float s_f = (tid < half_d) ? s_sin[tid] : 0.0f;

    const float* row = qkv + size_t(n) * (3u * D);
    for (uint32_t h = 0; h < nh; ++h) {
        const size_t h_off = size_t(h) * hd;
        const size_t out_off = (size_t(n) * nh + h) * hd;

        if (tid < half_d) {
            // Q
            const float q1 = row[h_off + tid] + (bias ? bias[h_off + tid] : 0.0f);
            const float q2 =
                row[h_off + tid + half_d] + (bias ? bias[h_off + tid + half_d] : 0.0f);
            q_out[out_off + tid] = q1 * c_f - q2 * s_f;
            q_out[out_off + tid + half_d] = q2 * c_f + q1 * s_f;

            // K
            const size_t k_off = size_t(D) + h_off;
            const float k1 = row[k_off + tid] + (bias ? bias[k_off + tid] : 0.0f);
            const float k2 =
                row[k_off + tid + half_d] + (bias ? bias[k_off + tid + half_d] : 0.0f);
            k_out[out_off + tid] = k1 * c_f - k2 * s_f;
            k_out[out_off + tid + half_d] = k2 * c_f + k1 * s_f;
        }
        if (tid < hd) {
            const size_t v_off = size_t(2u * D) + h_off;
            v_out[out_off + tid] = row[v_off + tid] + (bias ? bias[v_off + tid] : 0.0f);
        }
    }
}

// ---------------------------------------------------------------------------
// 4b. Precompute 2-D axial vision RoPE (cos, sin) tables once per image encode:
//     Grid (N), Block (64). Writes cos_out/sin_out [N, hd/2]; first hd/4 entries
//     are height frequencies, remaining hd/4 are width frequencies.
// ---------------------------------------------------------------------------
__global__ void k_vision_rope_precompute(const int32_t* __restrict__ pos_hw,
                                         float* __restrict__ cos_out, float* __restrict__ sin_out,
                                         uint32_t N, uint32_t hd, double rope_theta) {
    const uint32_t n = blockIdx.x;
    if (n >= N) return; // uniform early-exit (RDNA 4 WAVE_PAD guard)
    const uint32_t tid = threadIdx.x; // 0..63
    const uint32_t half_d = hd >> 1;
    const uint32_t quarter_d = half_d >> 1;
    if (tid < half_d) {
        const int32_t ph = pos_hw[size_t(n) * 2u + 0u];
        const int32_t pw = pos_hw[size_t(n) * 2u + 1u];
        const bool is_h = (tid < quarter_d);
        const uint32_t k_idx = is_h ? tid : (tid - quarter_d);
        const double inv_freq = pow(rope_theta, -double(2u * k_idx) / double(half_d));
        const double angle = double(is_h ? ph : pw) * inv_freq;
        double s_d, c_d;
        sincos(angle, &s_d, &c_d);
        cos_out[size_t(n) * half_d + tid] = float(c_d);
        sin_out[size_t(n) * half_d + tid] = float(s_d);
    }
}

// ---------------------------------------------------------------------------
// 4c. Split QKV + bias + 2-D axial vision RoPE using precomputed (cos, sin) tables:
//     Grid (N), Block (128). Each lane loads its (cos, sin) pair once into registers
//     and reuses it across all nh heads / all ViT layers (hoisted out of the 27x loop).
// ---------------------------------------------------------------------------
__global__ void k_vision_qkv_axial_rope_precomputed(const float* __restrict__ qkv,
                                                    const float* __restrict__ bias,
                                                    const float* __restrict__ cos_tab,
                                                    const float* __restrict__ sin_tab,
                                                    float* __restrict__ q_out,
                                                    float* __restrict__ k_out,
                                                    float* __restrict__ v_out, uint32_t N,
                                                    uint32_t nh, uint32_t hd) {
    const uint32_t n = blockIdx.x;
    if (n >= N) return; // uniform early-exit (RDNA 4 WAVE_PAD guard)
    const uint32_t tid = threadIdx.x; // 0..127
    const uint32_t half_d = hd >> 1;
    const uint32_t D = nh * hd;

    const float c_f = (tid < half_d) ? cos_tab[size_t(n) * half_d + tid] : 0.0f;
    const float s_f = (tid < half_d) ? sin_tab[size_t(n) * half_d + tid] : 0.0f;

    const float* row = qkv + size_t(n) * (3u * D);
    for (uint32_t h = 0; h < nh; ++h) {
        const size_t h_off = size_t(h) * hd;
        const size_t out_off = (size_t(n) * nh + h) * hd;

        if (tid < half_d) {
            // Q
            const float q1 = row[h_off + tid] + (bias ? bias[h_off + tid] : 0.0f);
            const float q2 =
                row[h_off + tid + half_d] + (bias ? bias[h_off + tid + half_d] : 0.0f);
            q_out[out_off + tid] = q1 * c_f - q2 * s_f;
            q_out[out_off + tid + half_d] = q2 * c_f + q1 * s_f;

            // K
            const size_t k_off = size_t(D) + h_off;
            const float k1 = row[k_off + tid] + (bias ? bias[k_off + tid] : 0.0f);
            const float k2 =
                row[k_off + tid + half_d] + (bias ? bias[k_off + tid + half_d] : 0.0f);
            k_out[out_off + tid] = k1 * c_f - k2 * s_f;
            k_out[out_off + tid + half_d] = k2 * c_f + k1 * s_f;
        }
        if (tid < hd) {
            const size_t v_off = size_t(2u * D) + h_off;
            v_out[out_off + tid] = row[v_off + tid] + (bias ? bias[v_off + tid] : 0.0f);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Bidirectional Multi-Head Flash-Attention per image segment (cu_seqlens)
//    Multi-query tiled Wave32 flash attention:
//      Grid: (ceil(N / 4), nh), Block: 128 (4 waves of Wave32, 1 query per wave)
//      Each wave keeps Q and O in registers (<= 4 dims/lane for hd <= 128).
//      K/V rows are staged through a small per-wave LDS tile with vectorized
//      float4 loads (single K-then-V buffer, chunked), preserving the legacy
//      32-token softmax tile and the exact FP32 reduction/accumulation order.
// ---------------------------------------------------------------------------
constexpr uint32_t kAttnQPerBlock = 4u;
constexpr uint32_t kAttnBlock = kAttnQPerBlock * 32u;
constexpr uint32_t kAttnScoreTile = 32u;

__global__ void k_vision_flash_attn(const float* __restrict__ q, const float* __restrict__ k,
                                    const float* __restrict__ v,
                                    const int32_t* __restrict__ cu_seqlens,
                                    const int32_t* __restrict__ seq_id_of_tok,
                                    float* __restrict__ out, uint32_t N, uint32_t nh, uint32_t hd,
                                    float scale, uint32_t kv_tile) {
    extern __shared__ float smem[];

    const uint32_t q_block = blockIdx.x;
    const uint32_t h = blockIdx.y;
    // Uniform block early-exit (RDNA 4 WAVE_PAD guard): no memory ops in padded blocks.
    if (q_block * kAttnQPerBlock >= N || h >= nh) return;

    const uint32_t tid = threadIdx.x; // 0..127
    const uint32_t wave = tid >> 5;   // 0..3
    const uint32_t lane = tid & 31u;  // 0..31
    const uint32_t q_row = q_block * kAttnQPerBlock + wave;
    if (q_row >= N) return; // uniform within the wave

    // Per-wave LDS slot: s_tile[kv_tile * hd] | s_scores[kAttnScoreTile]
    const uint32_t slot_n = kv_tile * hd + kAttnScoreTile;
    float* s_tile = smem + size_t(wave) * slot_n;
    float* s_scores = s_tile + size_t(kv_tile) * hd;

    const int32_t seg = seq_id_of_tok[q_row];
    const uint32_t seq_start = uint32_t(cu_seqlens[seg]);
    const uint32_t seq_end = uint32_t(cu_seqlens[seg + 1]);

    const size_t q_off = (size_t(q_row) * nh + h) * hd;

    float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (uint32_t kk = 0; kk < 4u; ++kk) {
        const uint32_t d = lane + 32u * kk;
        if (d < hd) qv[kk] = q[q_off + d] * scale;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    const bool vec4 = ((hd & 3u) == 0u);
    const uint32_t hd4 = hd >> 2;

    for (uint32_t kv0 = seq_start; kv0 < seq_end; kv0 += kAttnScoreTile) {
        const uint32_t tile_n = min(kAttnScoreTile, seq_end - kv0);

        // Pass 1: dot products q . k_j for the 32-token tile; stage K in chunks.
        float tile_max = -1e30f;
        for (uint32_t j0 = 0; j0 < tile_n; j0 += kv_tile) {
            const uint32_t sub_n = min(kv_tile, tile_n - j0);
            if (vec4) {
                if (lane < hd4) {
                    for (uint32_t jj = 0; jj < sub_n; ++jj) {
                        const size_t kv_off = (size_t(kv0 + j0 + jj) * nh + h) * hd;
                        const float4 k4 = reinterpret_cast<const float4*>(k + kv_off)[lane];
                        reinterpret_cast<float4*>(s_tile + size_t(jj) * hd)[lane] = k4;
                    }
                }
            } else {
                for (uint32_t jj = 0; jj < sub_n; ++jj) {
                    const size_t kv_off = (size_t(kv0 + j0 + jj) * nh + h) * hd;
                    for (uint32_t d = lane; d < hd; d += 32u) {
                        s_tile[size_t(jj) * hd + d] = k[kv_off + d];
                    }
                }
            }
            __syncwarp();

            for (uint32_t jj = 0; jj < sub_n; ++jj) {
                const uint32_t j = j0 + jj;
                float dot = 0.0f;
#pragma unroll
                for (uint32_t kk = 0; kk < 4u; ++kk) {
                    const uint32_t d = lane + 32u * kk;
                    if (d < hd) dot += qv[kk] * s_tile[size_t(jj) * hd + d];
                }
                dot = vis_wave_sum(dot);
                if (lane == 0u) s_scores[j] = dot;
                tile_max = fmaxf(tile_max, dot);
            }
            __syncwarp();
        }

        // Online softmax update (all lanes hold identical scalar m_i / l_i).
        const float m_new = fmaxf(m_i, tile_max);
        const float alpha = expf(m_i - m_new);
        l_i *= alpha;
#pragma unroll
        for (uint32_t kk = 0; kk < 4u; ++kk) {
            const uint32_t d = lane + 32u * kk;
            if (d < hd) o_acc[kk] *= alpha;
        }

        // Pass 2: stage V in chunks (reusing the same LDS buffer) and accumulate.
        float p_sum = 0.0f;
        for (uint32_t j0 = 0; j0 < tile_n; j0 += kv_tile) {
            const uint32_t sub_n = min(kv_tile, tile_n - j0);
            if (vec4) {
                if (lane < hd4) {
                    for (uint32_t jj = 0; jj < sub_n; ++jj) {
                        const size_t kv_off = (size_t(kv0 + j0 + jj) * nh + h) * hd;
                        const float4 v4 = reinterpret_cast<const float4*>(v + kv_off)[lane];
                        reinterpret_cast<float4*>(s_tile + size_t(jj) * hd)[lane] = v4;
                    }
                }
            } else {
                for (uint32_t jj = 0; jj < sub_n; ++jj) {
                    const size_t kv_off = (size_t(kv0 + j0 + jj) * nh + h) * hd;
                    for (uint32_t d = lane; d < hd; d += 32u) {
                        s_tile[size_t(jj) * hd + d] = v[kv_off + d];
                    }
                }
            }
            __syncwarp();

            for (uint32_t jj = 0; jj < sub_n; ++jj) {
                const uint32_t j = j0 + jj;
                const float p = expf(s_scores[j] - m_new);
                p_sum += p;
#pragma unroll
                for (uint32_t kk = 0; kk < 4u; ++kk) {
                    const uint32_t d = lane + 32u * kk;
                    if (d < hd) o_acc[kk] += p * s_tile[size_t(jj) * hd + d];
                }
            }
            __syncwarp();
        }
        l_i += p_sum;
        m_i = m_new;
    }

    const bool has_out = (l_i > 0.0f);
#pragma unroll
    for (uint32_t kk = 0; kk < 4u; ++kk) {
        const uint32_t d = lane + 32u * kk;
        if (d < hd) out[q_off + d] = has_out ? (o_acc[kk] / l_i) : 0.0f;
    }
}

// ---------------------------------------------------------------------------
// 6. Elementwise GELU (gelu_pytorch_tanh or exact erf GELU) + optional padding zero
// ---------------------------------------------------------------------------
__global__ void k_vision_gelu(float* __restrict__ x, uint32_t N, uint32_t D, uint32_t stride,
                              bool approx_tanh) {
    const uint32_t row = blockIdx.x;
    if (row >= N) return; // uniform early-exit (RDNA 4 WAVE_PAD guard)
    const uint32_t col = blockIdx.y * kVisBlock + threadIdx.x;
    if (col >= stride) return;

    float* xr = x + size_t(row) * stride;
    if (col >= D) {
        xr[col] = 0.0f;
        return;
    }
    xr[col] = vis_gelu_elem(xr[col], approx_tanh);
}

// ---------------------------------------------------------------------------
// 6b. Fused bias-add + GELU + optional padding zero (replaces add_bias + gelu)
// ---------------------------------------------------------------------------
__global__ void k_vision_bias_gelu(float* __restrict__ x, const float* __restrict__ bias,
                                   uint32_t N, uint32_t D, uint32_t stride, bool approx_tanh) {
    const uint32_t row = blockIdx.x;
    if (row >= N) return; // uniform early-exit (RDNA 4 WAVE_PAD guard)
    const uint32_t col = blockIdx.y * kVisBlock + threadIdx.x;
    if (col >= stride) return;

    float* xr = x + size_t(row) * stride;
    if (col >= D) {
        xr[col] = 0.0f;
        return;
    }
    float v = xr[col];
    if (bias) v += bias[col];
    xr[col] = vis_gelu_elem(v, approx_tanh);
}

// ---------------------------------------------------------------------------
// 7. Residual add: dst[i] += src[i]
// ---------------------------------------------------------------------------
__global__ void k_vision_add_residual(float* __restrict__ dst, const float* __restrict__ src,
                                      uint64_t count) {
    if (uint64_t(blockIdx.x) * kVisBlock >= count) return; // uniform early-exit guard
    const uint64_t idx = uint64_t(blockIdx.x) * kVisBlock + threadIdx.x;
    if (idx < count) dst[idx] += src[idx];
}

} // namespace

void vision_layernorm(rt::Device&, rt::StreamHandle s, const float* x, const float* w,
                      const float* b, float* y, uint32_t N, uint32_t D, float eps) {
    if (N == 0 || D == 0) return;
    const uint32_t gx = embdev::rdna4_wave_pad_x(N, 1u, kVisBlock);
    EMBER_VIS_LAUNCH(k_vision_layernorm, dim3(gx), dim3(kVisBlock), 0,
                     static_cast<hipStream_t>(s), x, w, b, y, N, D, eps);
}

void vision_add_bias(rt::Device&, rt::StreamHandle s, float* x, const float* bias, uint32_t N,
                     uint32_t D, uint32_t stride) {
    if (N == 0 || D == 0) return;
    const uint32_t st = (stride > D) ? stride : D;
    const uint32_t bx = (st + kVisBlock - 1u) / kVisBlock;
    const uint32_t gx = embdev::rdna4_wave_pad_x(N, bx, kVisBlock);
    EMBER_VIS_LAUNCH(k_vision_add_bias, dim3(gx, bx), dim3(kVisBlock), 0,
                     static_cast<hipStream_t>(s), x, bias, N, D, st);
}

void vision_add_pos_embed(rt::Device&, rt::StreamHandle s, float* x, const float* pos_table,
                          const int32_t* idx4, const float* w4, uint32_t N, uint32_t D) {
    if (N == 0 || D == 0) return;
    const uint32_t bx = (D + kVisBlock - 1u) / kVisBlock;
    const uint32_t gx = embdev::rdna4_wave_pad_x(N, bx, kVisBlock);
    EMBER_VIS_LAUNCH(k_vision_add_pos_embed, dim3(gx, bx), dim3(kVisBlock), 0,
                     static_cast<hipStream_t>(s), x, pos_table, idx4, w4, N, D);
}

void vision_rope_precompute(rt::Device&, rt::StreamHandle s, const int32_t* pos_hw,
                            float* cos_out, float* sin_out, uint32_t N, uint32_t hd,
                            float rope_theta) {
    if (N == 0) return;
    if (hd == 0 || (hd % 4u) != 0u || hd > 128u) {
        throw std::runtime_error("vision_rope_precompute: unsupported head_dim " +
                                 std::to_string(hd));
    }
    const uint32_t gx = embdev::rdna4_wave_pad_x(N, 1u, 64u);
    EMBER_VIS_LAUNCH(k_vision_rope_precompute, dim3(gx), dim3(64u), 0,
                     static_cast<hipStream_t>(s), pos_hw, cos_out, sin_out, N, hd,
                     double(rope_theta));
}

void vision_qkv_axial_rope(rt::Device&, rt::StreamHandle s, const float* qkv, const float* bias,
                           const int32_t* pos_hw, float* q_out, float* k_out, float* v_out,
                           uint32_t N, uint32_t nh, uint32_t hd, float rope_theta) {
    if (N == 0) return;
    if (hd == 0 || (hd % 4u) != 0u || hd > 128u) {
        throw std::runtime_error("vision_qkv_axial_rope: unsupported head_dim " +
                                 std::to_string(hd));
    }
    const uint32_t gx = embdev::rdna4_wave_pad_x(N, 1u, 128u);
    EMBER_VIS_LAUNCH(k_vision_qkv_axial_rope, dim3(gx), dim3(128u), 0,
                     static_cast<hipStream_t>(s), qkv, bias, pos_hw, q_out, k_out, v_out, N, nh,
                     hd, double(rope_theta));
}

void vision_qkv_axial_rope_precomputed(rt::Device&, rt::StreamHandle s, const float* qkv,
                                       const float* bias, const float* cos_tab,
                                       const float* sin_tab, float* q_out, float* k_out,
                                       float* v_out, uint32_t N, uint32_t nh, uint32_t hd) {
    if (N == 0) return;
    if (hd == 0 || (hd % 4u) != 0u || hd > 128u) {
        throw std::runtime_error("vision_qkv_axial_rope_precomputed: unsupported head_dim " +
                                 std::to_string(hd));
    }
    const uint32_t gx = embdev::rdna4_wave_pad_x(N, 1u, 128u);
    EMBER_VIS_LAUNCH(k_vision_qkv_axial_rope_precomputed, dim3(gx), dim3(128u), 0,
                     static_cast<hipStream_t>(s), qkv, bias, cos_tab, sin_tab, q_out, k_out,
                     v_out, N, nh, hd);
}

void vision_flash_attn(rt::Device&, rt::StreamHandle s, const float* q, const float* k,
                       const float* v, const int32_t* cu_seqlens, const int32_t* seq_id_of_tok,
                       float* out, uint32_t N, uint32_t nh, uint32_t hd) {
    if (N == 0) return;
    if (hd == 0 || hd > 128u) {
        throw std::runtime_error("vision_flash_attn: unsupported head_dim " + std::to_string(hd));
    }
    const float scale = 1.0f / std::sqrt(float(hd));
    const uint32_t kv_tile = (hd <= 96u) ? 8u : 4u;
    const uint32_t q_blocks = (N + kAttnQPerBlock - 1u) / kAttnQPerBlock;
    const size_t slot_n = size_t(kv_tile) * hd + kAttnScoreTile;
    const size_t smem_bytes = size_t(kAttnQPerBlock) * slot_n * sizeof(float);
    const uint32_t gx = embdev::rdna4_wave_pad_x(q_blocks, nh, kAttnBlock);
    EMBER_VIS_LAUNCH(k_vision_flash_attn, dim3(gx, nh), dim3(kAttnBlock), smem_bytes,
                     static_cast<hipStream_t>(s), q, k, v, cu_seqlens, seq_id_of_tok, out, N, nh,
                     hd, scale, kv_tile);
}

void vision_gelu(rt::Device&, rt::StreamHandle s, float* x, uint32_t N, uint32_t D,
                 bool approx_tanh, uint32_t stride) {
    if (N == 0 || D == 0) return;
    const uint32_t st = (stride > D) ? stride : D;
    const uint32_t bx = (st + kVisBlock - 1u) / kVisBlock;
    const uint32_t gx = embdev::rdna4_wave_pad_x(N, bx, kVisBlock);
    EMBER_VIS_LAUNCH(k_vision_gelu, dim3(gx, bx), dim3(kVisBlock), 0, static_cast<hipStream_t>(s),
                     x, N, D, st, approx_tanh);
}

void vision_bias_gelu(rt::Device&, rt::StreamHandle s, float* x, const float* bias, uint32_t N,
                      uint32_t D, bool approx_tanh, uint32_t stride) {
    if (N == 0 || D == 0) return;
    const uint32_t st = (stride > D) ? stride : D;
    const uint32_t bx = (st + kVisBlock - 1u) / kVisBlock;
    const uint32_t gx = embdev::rdna4_wave_pad_x(N, bx, kVisBlock);
    EMBER_VIS_LAUNCH(k_vision_bias_gelu, dim3(gx, bx), dim3(kVisBlock), 0,
                     static_cast<hipStream_t>(s), x, bias, N, D, st, approx_tanh);
}

void vision_add_residual(rt::Device&, rt::StreamHandle s, float* dst, const float* src,
                         uint64_t count) {
    if (count == 0) return;
    const uint32_t grid = uint32_t((count + kVisBlock - 1ull) / kVisBlock);
    const uint32_t gx = embdev::rdna4_wave_pad_x(grid, 1u, kVisBlock);
    EMBER_VIS_LAUNCH(k_vision_add_residual, dim3(gx), dim3(kVisBlock), 0,
                     static_cast<hipStream_t>(s), dst, src, count);
}

} // namespace ember::kern
