// ember — HIP kernels for Qwen4-Exp / Qwen3-VL Vision Transformer (ViT).
//
// Wave32 everywhere, FP32 activations/softmax, reusing kern::gemm for all linear projections.
#pragma once

#include "ember/runtime.h"

#include <cstdint>

namespace ember::kern {

// Row-wise LayerNorm: y[n, d] = ((x[n, d] - mean) * rsqrt(var + eps)) * w[d] + b[d].
//   x, y: [N, D] fp32 (may alias if needed; distinct buffers preferred)
//   w, b: [D] fp32 (b may be nullptr)
void vision_layernorm(rt::Device& d, rt::StreamHandle s, const float* x, const float* w,
                      const float* b, float* y, uint32_t N, uint32_t D, float eps);

// Add bias[col] to x[row, col] in-place (with optional zero-padding for cols in [D, stride)).
void vision_add_bias(rt::Device& d, rt::StreamHandle s, float* x, const float* bias, uint32_t N,
                     uint32_t D, uint32_t stride = 0);

// Add bilinearly interpolated 2-D position embeddings (4-tap weighted sum per patch) to x[N, D].
//   pos_table: [num_pos, D] fp32
//   idx4:      [N, 4] int32 gather indices into pos_table
//   w4:        [N, 4] fp32 bilinear weights
void vision_add_pos_embed(rt::Device& d, rt::StreamHandle s, float* x, const float* pos_table,
                          const int32_t* idx4, const float* w4, uint32_t N, uint32_t D);

// Split fused QKV [N, 3 * D] (+ bias [3 * D]) into Q, K, V [N, nh, hd] and apply
// 2-D axial vision RoPE (spatial_dim = hd / 2, theta = 10000.0) to Q and K in FP32.
//   pos_hw: [N, 2] int32 — (row_h, col_w) per patch
void vision_qkv_axial_rope(rt::Device& d, rt::StreamHandle s, const float* qkv, const float* bias,
                           const int32_t* pos_hw, float* q_out, float* k_out, float* v_out,
                           uint32_t N, uint32_t nh, uint32_t hd, float rope_theta = 10000.0f);

// Precompute 2-D axial vision RoPE (cos, sin) tables once per image encode:
//   pos_hw:           [N, 2] int32 — (row_h, col_w) per patch
//   cos_out, sin_out: [N, hd / 2] fp32 (first half = height freq, second = width freq)
// Values match the legacy vision_qkv_axial_rope internal FP64 pow/sincos computation.
void vision_rope_precompute(rt::Device& d, rt::StreamHandle s, const int32_t* pos_hw,
                            float* cos_out, float* sin_out, uint32_t N, uint32_t hd,
                            float rope_theta = 10000.0f);

// Split fused QKV [N, 3 * D] (+ bias [3 * D]) into Q, K, V [N, nh, hd] and apply
// 2-D axial vision RoPE to Q and K in FP32 using precomputed (cos, sin) tables from
// vision_rope_precompute (avoids recomputing FP64 pow/sincos in every ViT layer).
void vision_qkv_axial_rope_precomputed(rt::Device& d, rt::StreamHandle s, const float* qkv,
                                       const float* bias, const float* cos_tab,
                                       const float* sin_tab, float* q_out, float* k_out,
                                       float* v_out, uint32_t N, uint32_t nh, uint32_t hd);

// Bidirectional multi-head Flash-Attention per image segment (cu_seqlens[0..n_images]).
//   q, k, v, out: [N, nh, hd] fp32
//   cu_seqlens:   [n_images + 1] int32 on device
//   seq_id_of_tok:[N] int32 on device (image index 0..n_images-1 for each patch)
void vision_flash_attn(rt::Device& d, rt::StreamHandle s, const float* q, const float* k,
                       const float* v, const int32_t* cu_seqlens, const int32_t* seq_id_of_tok,
                       float* out, uint32_t N, uint32_t nh, uint32_t hd);

// Elementwise GELU in-place:
//   approx_tanh = true  -> gelu_pytorch_tanh (ViT MLP)
//   approx_tanh = false -> exact erf GELU (ViT patch merger)
// If stride > D, elements in [D, stride) are explicitly zeroed (for padded GEMM K).
void vision_gelu(rt::Device& d, rt::StreamHandle s, float* x, uint32_t N, uint32_t D,
                 bool approx_tanh, uint32_t stride = 0);

// Fused bias-add + GELU in-place (replaces vision_add_bias followed by vision_gelu):
//   approx_tanh = true  -> gelu_pytorch_tanh (ViT MLP)
//   approx_tanh = false -> exact erf GELU (ViT patch merger)
// bias may be nullptr. If stride > D, elements in [D, stride) are explicitly zeroed.
void vision_bias_gelu(rt::Device& d, rt::StreamHandle s, float* x, const float* bias, uint32_t N,
                      uint32_t D, bool approx_tanh, uint32_t stride = 0);

// Residual add in-place: dst[i] += src[i] for i in 0..count-1.
void vision_add_residual(rt::Device& d, rt::StreamHandle s, float* dst, const float* src,
                         uint64_t count);

} // namespace ember::kern
