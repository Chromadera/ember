// ember — host launch API for QSA prefill HIP kernels (P2a-2B; DESIGN 2.1, 5.2).
//
// Single-slot QSA prefill over T >= 1 contiguous tokens starting at `pos_start`
// (pages for [pos_start .. pos_start + T - 1] must already be allocated in
// `TokenPool`). Matches `qsa_forward` state transitions (KV append for
// BF16/Q8/NVFP4, indexer block finalisation, and SlotStates::open_keys) so
// chunked prefill and prefill->decode handoff are seamless.
//
// Execution split per query position `pos = pos_start + t`:
//   - Dense prefix (`(pos + 1) / block_size <= block_budget`):
//     BF16-WMMA causal Flash-Attention (gfx11 + gfx12 via wmma_traits.h) over
//     paged TokenPool KV (BF16 / Q8 / NVFP4), fp32 online softmax, * sigmoid(gate).
//   - Sparse suffix (`(pos + 1) / block_size > block_budget`):
//     Query-tiled (Q_TILE = 64) BF16-WMMA indexer score GEMM + per-head ReLU sum,
//     top-512 radix select (reusing qsa_indexer_radix_select, lowest-index
//     tie-break), and sparse Flash-Attention over selected blocks + open tail.
#pragma once

#include "ember/kernels_qsa.h"
#include "ember/runtime.h"

#include <cstddef>
#include <cstdint>

namespace ember::kern {

// Required device scratch size in bytes for qsa_prefill.
// Query-tiled indexer scoring keeps workspace bounded even at 128K-512K context.
size_t qsa_prefill_workspace_bytes(const QsaConfig& cfg, uint32_t max_T, uint64_t max_ctx_tokens);

// Optional 3-D M-RoPE parameters for multimodal prefill (pass nullptr for text-only).
struct QsaPrefillRope {
    // Device pointer to [T][3] int32 (t, h, w) per token in this chunk.
    // When null, 1-D RoPE is used with position = int64_t(pos_start + t) + rope_delta.
    const int32_t* pos_thw_dev = nullptr;
    int64_t        rope_delta = 0;
    // When pos_start % block_size != 0, the open block's first token (at 4*(pos_start/4))
    // was written in a previous chunk/turn; supply its 3-D (t, h, w) here.
    bool           has_open_blk_pos = false;
    int32_t        open_blk_pos[3] = {0, 0, 0};
};

// Single-slot QSA prefill for T >= 1 contiguous tokens starting at `pos_start`.
//   qg:  [T][nh * 2 * head_dim]           fp32, interleaved [q | gate] per head
//   k:   [T][nkv * head_dim]              fp32
//   v:   [T][nkv * head_dim_v]            fp32
//   idx: [T][(idx_heads + 1) * idx_dim]   fp32 (idx_heads q_idx + 1 raw key)
//   out: [T][nh * head_dim_v]             fp32
void qsa_prefill(rt::Device& d, rt::StreamHandle s, const QsaConfig& cfg, const QsaPoolView& pool,
                 uint32_t slot, uint64_t pos_start, uint32_t T, const QsaNormWeights& weights,
                 const float* qg, const float* k, const float* v, const float* idx, float* out,
                 void* workspace, size_t workspace_bytes, const QsaDebugOut* dbg = nullptr,
                 const QsaPrefillRope* mrope = nullptr);

} // namespace ember::kern
