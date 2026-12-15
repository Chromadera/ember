// ember — DFlash2 HIP kernels host API (Phase D2; docs/DFLASH2_PLAN.md §8).
//
// Five wave32, zero-spill, capture-safe, deterministic HIP kernels:
//   1. dflash2_grouped_conv_f32       causal K_conv-tap grouped dynamic depthwise conv
//                                     (prepare / finish / fused finish+residual+RMSNorm)
//   2. dflash2_qk_norm_rope_f32       per-head RMSNorm (plain w, NO +1) + NeoX RoPE
//      + dflash2_ctx_kv_write_ring_bf16  fused context K norm+RoPE + BF16 ring write for K & V
//   3. dflash2_attn_sw_f32            sliding-window GQA attention over [K_ctx_ring, K_noise]
//                                     supporting both is_causal=true and is_causal=false,
//                                     ring wrap-around at pos > W_sw, hipGraph-capture-safe
//   4. dflash2_topk_candidates        multi-WG warp-reduced top-K over [M, V] fp32 logits
//                                     with deterministic lowest-index tie-break
//   5. dflash2_selector_score_and_walk bilinear [E, K, K] transition lattice + greedy/stochastic
//                                     path walk (VRAM codebook path)
#pragma once

#include "ember/runtime.h"

#include <cstdint>

namespace ember::kern {

// Capture-safe per-slot metadata passed in device memory so a single captured
// hipGraph serves all context lengths and ring wrap-arounds.
struct alignas(16) DFlash2SlotMeta {
    uint32_t kv_len = 0;     // valid context entries in ring: min(kv_pos, sliding_window)
    uint32_t kv_pos = 0;     // absolute position of next context token (= block_pos[0] before rope_delta)
    int32_t  rope_delta = 0; // M-RoPE offset for multimodal prompts (0 for text-only)
    uint32_t reserved = 0;
};
static_assert(sizeof(DFlash2SlotMeta) == 16, "DFlash2SlotMeta layout");

// ---------------------------------------------------------------------------
// 1. Grouped dynamic causal depthwise conv (DFlashGroupedConv)
// ---------------------------------------------------------------------------
// x:           [n_blocks * block_size, H] fp32
// base_kernel: [2, k_conv, H] fp32 (side 0 = prepare, side 1 = finish)
// deltas:      [n_blocks * block_size, 2, k_conv, H / group_size] fp32
//
// Modes:
//   - side == 0 (prepare): residual == nullptr, norm_w == nullptr -> writes out[M, H].
//   - side == 1 (finish):  residual != nullptr, norm_w == nullptr -> residual += conv(x)
//                          (and if out != nullptr && out != residual, copies residual -> out).
//   - side == 1 (fused finish + RMSNorm): residual != nullptr, norm_w != nullptr, out != nullptr
//                          -> residual += conv(x); out = RMSNorm(residual, norm_w, eps) (plain w).
void dflash2_grouped_conv_f32(
    rt::Device& d, rt::StreamHandle s,
    const float* x,
    const float* base_kernel,
    const float* deltas,
    float*       residual,    // io for finish, nullptr for prepare
    const float* norm_w,      // [H] plain w for fused finish+RMSNorm, else nullptr
    float*       out,         // [M, H] output (prepare or fused RMSNorm)
    uint32_t     n_blocks,
    uint32_t     block_size,
    uint32_t     H,
    uint32_t     k_conv,
    uint32_t     group_size,
    uint32_t     side,        // 0 = prepare, 1 = finish
    float        eps = 1e-6f);

// ---------------------------------------------------------------------------
// 2. Per-head RMSNorm (plain w) + NeoX RoPE, and context KV ring write
// ---------------------------------------------------------------------------
// Applies per-head RMSNorm (plain w, NO +1) and NeoX split-half RoPE to x[M, n_heads, hd].
// Position for token m in [0..M-1]:
//   - if positions_dev != nullptr: positions_dev[m]
//   - else if meta_dev != nullptr: int64_t(meta_dev->kv_pos) + int64_t(meta_dev->rope_delta) + m
//   - else:                        base_pos + m
// `y` may alias `x` for in-place operation.
void dflash2_qk_norm_rope_f32(
    rt::Device& d, rt::StreamHandle s,
    const float*           x,             // [M, n_heads, hd] fp32
    const float*           w_norm,        // [hd] fp32 plain w
    float*                 y,             // [M, n_heads, hd] fp32 (may alias x)
    const int32_t*         positions_dev, // optional [M] explicit positions
    const DFlash2SlotMeta* meta_dev,      // optional capture-safe slot meta
    int32_t                base_pos,      // used when positions_dev == nullptr && meta_dev == nullptr
    uint32_t               M,
    uint32_t               n_heads,
    uint32_t               hd,
    uint32_t               rope_dims,
    float                  rope_theta,
    float                  eps);

// Fused context KV materialization into the BF16 sliding-window ring buffer:
//   K_out = BF16(RoPE_{pos + rope_delta}(RMSNorm(k_in, w_k_norm, eps))) -> k_ring[(pos + t) % W_sw]
//   V_out = BF16(v_in)                                                   -> v_ring[(pos + t) % W_sw]
// If meta_dev != nullptr, start_pos = meta_dev->kv_pos and rope_delta = meta_dev->rope_delta.
// Otherwise uses explicit `start_pos` and `rope_delta`.
void dflash2_ctx_kv_write_ring_bf16(
    rt::Device& d, rt::StreamHandle s,
    const float*           k_in,       // [c, n_kv, hd] fp32
    const float*           v_in,       // [c, n_kv, hd] fp32
    const float*           w_k_norm,   // [hd] fp32 plain w
    uint16_t*              k_ring,     // [sliding_window, n_kv, hd] bf16
    uint16_t*              v_ring,     // [sliding_window, n_kv, hd] bf16
    const DFlash2SlotMeta* meta_dev,   // optional capture-safe slot meta
    uint32_t               start_pos,  // used when meta_dev == nullptr
    int32_t                rope_delta, // used when meta_dev == nullptr
    uint32_t               c,          // number of context tokens to write
    uint32_t               n_kv,
    uint32_t               hd,
    uint32_t               rope_dims,
    uint32_t               sliding_window,
    float                  rope_theta,
    float                  eps);

// ---------------------------------------------------------------------------
// 3. Sliding-Window GQA Attention over [K_ctx_ring, K_noise]
// ---------------------------------------------------------------------------
// q_noise:    [B, n_q, hd] fp32
// k_noise:    [B, n_kv, hd] fp32
// v_noise:    [B, n_kv, hd] fp32
// k_ctx_ring: [sliding_window, n_kv, hd] bf16
// v_ctx_ring: [sliding_window, n_kv, hd] bf16
// out:        [B, n_q, hd] fp32
// meta_dev:   capture-safe device pointer to DFlash2SlotMeta (kv_len, kv_pos).
//             If meta_dev == nullptr, falls back to explicit (kv_len_host, kv_pos_host).
void dflash2_attn_sw_f32(
    rt::Device& d, rt::StreamHandle s,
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
    bool                   is_causal);

// ---------------------------------------------------------------------------
// 4. Warp-reduced Top-K Candidates over [M, V] fp32 logits
// ---------------------------------------------------------------------------
constexpr uint32_t kDFlash2TopkChunk = 4096;

// Required scratch workspace bytes for dflash2_topk_candidates.
constexpr uint64_t dflash2_topk_ws_bytes(uint32_t M, uint32_t V, uint32_t K) {
    const uint64_t G = (uint64_t(V) + kDFlash2TopkChunk - 1u) / kDFlash2TopkChunk;
    return uint64_t(M) * G * uint64_t(K) * sizeof(uint64_t);
}

// Extracts per-row top-K (id, logit) pairs sorted descending by logit (lowest-index tie-break).
// Optional logit transforms: if output_multiplier != 1.0f, l *= output_multiplier;
// if softcap > 0.0f, l = softcap * tanhf(l / softcap).
void dflash2_topk_candidates(
    rt::Device& d, rt::StreamHandle s,
    const float* logits,     // [M, V] fp32
    void*        ws,         // dflash2_topk_ws_bytes(M, V, K) bytes
    int32_t*     out_ids,    // [M, K] int32
    float*       out_vals,   // [M, K] fp32
    uint32_t     M,
    uint32_t     V,
    uint32_t     K,
    float        output_multiplier = 1.0f,
    float        softcap = 0.0f);

// ---------------------------------------------------------------------------
// 5. CandidateSelector: Bilinear Lattice + Greedy/Stochastic Path Walk (VRAM)
// ---------------------------------------------------------------------------
// Computes [E, K, K] bilinear lattice from VRAM BF16 codebooks.
// If anchor_token_dev != nullptr, reads *anchor_token_dev on device (capture-safe);
// otherwise uses anchor_token_host.
void dflash2_selector_lattice_f32(
    rt::Device& d, rt::StreamHandle s,
    const uint16_t* pred_cb_bf16,     // [V, R] bf16 in VRAM
    const uint16_t* succ_cb_bf16,     // [V, R] bf16 in VRAM
    const float*    z,                // [E, R] fp32
    const int32_t*  cand_ids,         // [E, K] int32
    const float*    unary_logits,     // [E, K] fp32
    const int32_t*  anchor_token_dev, // optional device pointer
    int32_t         anchor_token_host,
    float*          out_lattice,      // [E, K, K] fp32
    uint32_t        E,
    uint32_t        K,
    uint32_t        R,
    uint32_t        V);

// Walks [E, K, K] lattice on GPU (1 wave32):
//   - temperature <= 0.0f: greedy argmax (lowest index tie-break), point-mass out_probs
//   - temperature >  0.0f: fp64 softmax(S / T), samples in candidate order 0..K-1 using
//     XorShift64* matching ember::spec::Rng bit-for-bit.
// If rng_state_dev != nullptr, reads and updates *rng_state_dev in place (capture-safe);
// otherwise uses `rng_seed_host`.
void dflash2_selector_walk(
    rt::Device& d, rt::StreamHandle s,
    const float*   lattice,          // [E, K, K] fp32
    const int32_t* cand_ids,         // [E, K] int32
    int32_t*       out_draft_tokens, // [E] int32
    double*        out_probs,        // [E, K] fp64 proposal distribution over cand_ids[e, :]
    uint64_t*      rng_state_dev,    // optional [1] uint64 in/out state (when temperature > 0)
    uint64_t       rng_seed_host,    // used when rng_state_dev == nullptr
    uint32_t       E,
    uint32_t       K,
    float          temperature);

// Convenience one-shot: dflash2_selector_lattice_f32 + dflash2_selector_walk.
void dflash2_selector_score_and_walk(
    rt::Device& d, rt::StreamHandle s,
    const uint16_t* pred_cb_bf16,
    const uint16_t* succ_cb_bf16,
    const float*    z,
    const int32_t*  cand_ids,
    const float*    unary_logits,
    const int32_t*  anchor_token_dev,
    int32_t         anchor_token_host,
    float*          lattice_ws,       // [E, K, K] fp32
    int32_t*        out_draft_tokens, // [E] int32
    double*         out_probs,        // [E, K] fp64
    uint64_t*       rng_state_dev,
    uint64_t        rng_seed_host,
    uint32_t        E,
    uint32_t        K,
    uint32_t        R,
    uint32_t        V,
    float           temperature);

// Elementwise SwiGLU activation for DFlash2 dense MLP: out[i] = silu(gate[i]) * up[i].
// `out` may alias `gate` or `up`.
void dflash2_swiglu_mul_f32(
    rt::Device& d, rt::StreamHandle s,
    const float* gate,
    const float* up,
    float*       out,
    uint32_t     n);

} // namespace ember::kern
