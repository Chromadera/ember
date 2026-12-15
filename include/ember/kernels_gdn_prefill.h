// ember — host launch API for chunked GDN prefill kernels (P2a-2A; DESIGN 2.1, 5.2).
//
// Chunked Gated Delta Rule (C = 64) for a single slot's contiguous sequence of
// T >= 1 tokens. Reads initial `state` [n_v][128][128] and `conv_hist`
// [3][conv_dim] (oldest first) and updates both in-place so chunked prefill
// and prefill->decode handoff into `gdn_step` are seamless.
//
// Layout contract (all fp32, matching kernels_gdn.h):
//   qkv_pre   [T][conv_dim]   pre-conv [q: kd | k: kd | v: vd]
//   z         [T][vd]         attn_gate rows
//   a         [T][n_v]        ssm_alpha rows (tiled V-head order)
//   b         [T][n_v]        ssm_beta rows  (tiled V-head order)
//   w_conv    [conv_dim][4]   depthwise conv taps in GGUF stored order (4*c + k)
//   ssm_a     [n_v]           -exp(A_log), tiled V-head order
//   dt_bias   [n_v]           ssm_dt.bias, tiled V-head order
//   norm_w    [128]           plain ssm_norm weight (no +1 fold)
//   state     [n_v][128][128] slot recurrent state (in/out)
//   conv_hist [3][conv_dim]   slot raw conv history, oldest first (in/out)
//   o         [T][vd]         gated-RMSNormed GDN output
#pragma once

#include "ember/kernels_gdn.h"
#include "ember/runtime.h"

#include <cstddef>
#include <cstdint>

namespace ember::kern {

// Required device workspace size in bytes for gdn_prefill.
size_t gdn_prefill_workspace_bytes(const GdnDims& dm, uint32_t T);

// Chunked (C = 64) GDN prefill for one slot of T >= 1 tokens.
// Updates `state` and `conv_hist` in place and writes gated-RMSNormed `o`.
void gdn_prefill(rt::Device& d, rt::StreamHandle s, const void* qkv_pre, const void* z,
                 const void* a, const void* b, const void* w_conv, const void* ssm_a,
                 const void* dt_bias, const void* norm_w, void* state, void* conv_hist, void* o,
                 void* workspace, size_t workspace_bytes, uint32_t T, const GdnDims& dm,
                 float l2_eps, float norm_eps);

} // namespace ember::kern
