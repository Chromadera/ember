// ember — host launch API for the GDN core kernels (P1b-A1; DESIGN 2.1 GDN,
// 5.4 "MTP under concurrency").
//
// Scope: the GDN core AFTER the fused [qkv|z|a|b] projections and BEFORE
// out_proj (kernels_gdn.hip). One call advances ONE layer of B slots by M
// tokens per slot; the M tokens of a slot are processed sequentially (the
// recurrent state is a hard serial dependency), slots and heads run in
// parallel. Grid = (slot, V head, column block of the 128x128 state) so
// 48 V heads fill the GPU even at B = M = 1. All state is fp32 (DESIGN 7).
//
// Layout contract (everything fp32 unless noted):
//   qkv_pre [B*M][conv_dim]  conv input rows (the W_qkv projection output),
//                            token order slot-major: row = slot*M + t.
//   z       [B*M][vd]        gate rows (attn_gate projection).
//   a       [B*M][n_v]       decay-log rows  (ssm_alpha projection).
//   b       [B*M][n_v]       beta rows      (ssm_beta projection).
//   w_conv  [conv_dim][4]    depthwise taps in the GGUF *stored* order
//                            (ne = [4, conv_dim] => element (k, c) at
//                            4*c + k; per-channel taps contiguous). The
//                            loader dequantises this tensor to fp32 once.
//                            Channels: [q: n_qk*128][k: n_qk*128][v: n_v*128].
//   ssm_a   [n_v]            -exp(A_log) AS STORED in GGUF, tiled V order.
//   dt_bias [n_v]            ssm_dt.bias, tiled V order.
//   norm_w  [128]            ssm_norm weight, PLAIN w (the gated norm never
//                            gets the +1 fold; DESIGN 2.1).
//   state   per slot [n_v][128][128] fp32, rows = k dim, cols = v dim;
//                            `state_stride` = floats between slot records
//                            (SlotStates::slot_bytes/4 when wired up).
//   conv_hist per slot [3][conv_dim] (k-1 = 3 columns, oldest first —
//                            HF caches 4 but only 3 feed the next output).
//
// V-head tiling (DESIGN 2.1 "GGUF transforms"): V head j is served by QK
// head (j mod n_qk), the ggml *tiled* order, NOT HF's grouped j/ratio.
// All per-V-head inputs (a, b, ssm_a, dt_bias, v channels) are indexed
// directly by j; only the q/k pairing uses the modulo.
//
// MTP double-buffer (DESIGN 5.4): gdn_step_verify is the same math as
// gdn_step but writes the all-accepted state to a second buffer (S1) and
// stashes per-token (k, v, g, beta) + the raw conv inputs + the pre-step
// conv history in a scratch; S0 and the live conv history are untouched.
// gdn_commit(c) then sets S0/conv history to "advanced by the first c
// tokens": c < M recomputes from S0 through the identical arithmetic path
// (bit-exact vs running gdn_step with M = c), c = M copies S1.
#pragma once

#include "ember/runtime.h"

#include <cstdint>

namespace ember::kern {

// ModelSpec-like dims for one GDN layer. head_dim is fixed at 128 and the
// conv kernel at 4 (both asserted by the launchers; both models use these).
struct GdnDims {
    uint32_t kd = 0;   // QK dim  = n_qk * 128 (conv q + k channels)
    uint32_t vd = 0;   // V dim   = n_v * 128
    uint32_t n_qk = 0; // QK heads (16 for both models)
    uint32_t n_v = 0;  // V heads (48 Flash, 32 35B)
    bool     v_grouped = false; // false: tiled qh = h % n_qk; true: HF grouped qh = h / (n_v / n_qk)

    uint32_t conv_dim() const { return 2 * kd + vd; }
    uint32_t head_dim() const { return 128; }
    uint32_t conv_k() const { return 4; }
    bool valid() const {
        return kd != 0 && vd != 0 && n_qk != 0 && n_v != 0 && kd == n_qk * 128u &&
               vd == n_v * 128u && n_v % n_qk == 0;
    }
};

// MTP scratch, per slot, fp32 element offsets (DESIGN 5.4: "keeps the
// per-token (k, v, g, beta)"). The per-token raw conv inputs are also
// stashed (the brief's conv-history rebuild on partial accept needs the
// token's conv input column); `total` is the per-slot float count.
struct GdnScratchLayout {
    uint64_t hist_pre = 0; // [3][conv_dim]   conv history before the step
    uint64_t conv_in = 0;  // [M][conv_dim]   raw qkv_pre rows of this step
    uint64_t k = 0;        // [M][kd]         L2-normed k per QK head
    uint64_t v = 0;        // [M][vd]         post-conv value channels
    uint64_t g = 0;        // [M][n_v]        log-decay g (negative)
    uint64_t beta = 0;    // [M][n_v]
    uint64_t total = 0;
};
GdnScratchLayout gdn_scratch_layout(const GdnDims& dm, uint32_t M);

// One decode/verify step of M tokens per slot. Launches (in stream order):
// the recurrent core, the per-head gated RMSNorm (reusing the P1a kernel),
// and a tiny conv-history advance — the history is written only after the
// core drained because its q/k channels are read by every workgroup sharing
// a QK head, so a same-launch write-back would race those reads. Writes
// the gated-normed output o [B*M][vd]; o_raw [B*M][vd] is the pre-norm
// workspace (the norm kernel reads it, o receives the result).
void gdn_step(rt::Device& d, rt::StreamHandle s, const void* qkv_pre, const void* z,
              const void* a, const void* b, const void* w_conv, const void* ssm_a,
              const void* dt_bias, const void* norm_w, void* state, void* conv_hist,
              void* o_raw, void* o, uint32_t B, uint32_t M, const GdnDims& dm,
              uint64_t state_stride, uint64_t conv_stride, float l2_eps, float norm_eps);

// Capture-safe batched device-indexed decode step across B active slots (M = 1 token
// per slot). Slot state and conv-history addresses are resolved on device from
// `states_base + batch_slots_dev[b] * slot_stride_bytes + *_off_bytes`.
void gdn_step_indexed(rt::Device& d, rt::StreamHandle s, const void* qkv_pre, const void* z,
                      const void* a, const void* b, const void* w_conv, const void* ssm_a,
                      const void* dt_bias, const void* norm_w, void* states_base,
                      const uint32_t* batch_slots_dev, uint64_t slot_stride_bytes,
                      uint64_t gdn_state_off_bytes, uint64_t gdn_conv_off_bytes,
                      uint32_t layer_sub_idx, void* o_raw, void* o, uint32_t B,
                      const GdnDims& dm, float l2_eps, float norm_eps);

// MTP verify: identical math and outputs (o_raw/o) as gdn_step, but S0
// (state0) and conv_hist are READ-ONLY; the all-accepted final state goes
// to state1 and the scratch is filled. Run once per verify forward.
void gdn_step_verify(rt::Device& d, rt::StreamHandle s, const void* qkv_pre, const void* z,
                     const void* a, const void* b, const void* w_conv, const void* ssm_a,
                     const void* dt_bias, const void* norm_w, const void* state0,
                     const void* conv_hist, void* state1, void* scratch,
                     uint64_t scratch_stride, void* o_raw, void* o, uint32_t B, uint32_t M,
                     const GdnDims& dm, uint64_t state_stride, uint64_t conv_stride,
                     float l2_eps, float norm_eps);

// MTP commit after c of M proposed tokens were accepted (c <= M): sets
// state0 + conv_hist to "S0 advanced by exactly the first c tokens".
// c < M recomputes from S0 through the same arithmetic as gdn_step (so
// commit(c) is BIT-EXACT vs running gdn_step with M = c); c == M copies
// the verify kernel's all-accepted state1. scratch_stride in floats.
void gdn_commit(rt::Device& d, rt::StreamHandle s, const void* scratch, uint64_t scratch_stride,
                void* state0, const void* state1, void* conv_hist, uint32_t B, uint32_t M,
                uint32_t c, const GdnDims& dm, uint64_t state_stride, uint64_t conv_stride);

// Per-slot span for heterogeneous multi-slot MTP verify & commit in one launch.
struct GdnVerifySpan {
    uint32_t slot = 0;     // slot index in SlotStates
    uint32_t tok_off = 0;  // starting token row in qkv_pre / z / a / b / o_raw / o
    uint32_t M = 0;        // proposed window length (1 .. max_M)
    uint32_t accept_c = 0; // committed tokens (0 .. M), populated before gdn_commit_spans
};

// Heterogeneous multi-slot MTP verify over SlotStates in one launch.
// `spans_dev` holds B GdnVerifySpan records on device; `M_total = sum(M_i)`;
// `max_M >= max(M_i)` determines the per-slot scratch layout (`scratch_stride >= total`).
// Leaves S0 (gdn_state_off_bytes) and conv_hist (gdn_conv_off_bytes) untouched;
// writes all-accepted S1 to `mtp_gdn_state_off_bytes` and stashes per-slot scratch.
void gdn_step_verify_spans(rt::Device& d, rt::StreamHandle s, const void* qkv_pre, const void* z,
                           const void* a, const void* b, const void* w_conv, const void* ssm_a,
                           const void* dt_bias, const void* norm_w, void* states_base,
                           const GdnVerifySpan* spans_dev, uint64_t slot_stride_bytes,
                           uint64_t gdn_state_off_bytes, uint64_t mtp_gdn_state_off_bytes,
                           uint64_t gdn_conv_off_bytes, uint32_t layer_sub_idx, void* scratch,
                           uint64_t scratch_stride, void* o_raw, void* o, uint32_t B,
                           uint32_t M_total, uint32_t max_M, const GdnDims& dm, float l2_eps,
                           float norm_eps);

// Heterogeneous multi-slot MTP commit over SlotStates in one launch.
// Reads `spans_dev[b].accept_c` (0..M) and commits each slot's S0 + conv_hist
// bit-identically to running gdn_step_indexed `accept_c` times.
void gdn_commit_spans(rt::Device& d, rt::StreamHandle s, const void* scratch,
                      uint64_t scratch_stride, void* states_base, const GdnVerifySpan* spans_dev,
                      uint64_t slot_stride_bytes, uint64_t gdn_state_off_bytes,
                      uint64_t mtp_gdn_state_off_bytes, uint64_t gdn_conv_off_bytes,
                      uint32_t layer_sub_idx, uint32_t B, uint32_t max_M, const GdnDims& dm);

} // namespace ember::kern
