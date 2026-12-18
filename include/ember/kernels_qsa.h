// ember — QSA (Qwen Sparse Attention: indexer + sparse attention) HIP kernels (P1b-A2).
//
// Covers the QSA core AFTER input projections and BEFORE o_proj:
//   1. Per-head RMSNorm (GGUF +1 folded weights) + partial RoPE (first 64 dims,
//      theta = 1e7, 1-D text == mRoPE with t = h = w).
//   2. KV append into TokenPool pages for KvType::{BF16, Q8, NVFP4}.
//   3. Indexer: q_idx RMSNorm + RoPE; raw key open-block buffer; block key
//      finalisation (fp32 mean -> bf16 cast -> k_norm -> RoPE at block start ->
//      bf16 OR int8+fp32-scale record in the pool, KvLayout::bkey_int8);
//      bf16-input/fp32-acc ReLU-sum block scoring (int8 keys: on-the-fly int8
//      query quantisation + sdot4, 8 lanes per block);
//      top-512 radix select (<=11-bit digits, <=8 KiB LDS, exact boundary pass,
//      lowest-index tie-break); dense fast path when visible <= 2051.
//   4. Split-K sparse flash-decode (GQA 12:1 Flash / 8:1 35B, scale 1/16,
//      fp32 softmax) * sigmoid(gate) -> out[M][nh * head_dim_v].
//   5. MTP rollback: TokenPool::rollback + invalidate dead finalised blocks in
//      retained partial page + rebuild open-block buffer.
//
// Wave32 everywhere. Deterministic reductions and tie-breaking.
#pragma once

#include "ember/arena.h"
#include "ember/kv_pool.h"
#include "ember/model_spec.h"
#include "ember/runtime.h"

#include <cstddef>
#include <cstdint>

namespace ember::kern {

struct QsaConfig {
    uint32_t nh = 0;             // Q heads (24 Flash, 16 35B)
    uint32_t nkv = 0;            // KV heads (2)
    uint32_t head_dim = 256;     // Q/K head dim
    uint32_t head_dim_v = 256;   // V head dim
    uint32_t rope_dims = 64;     // partial RoPE dims
    double   rope_theta = 1e7;   // RoPE frequency base
    float    rms_eps = 1e-6f;    // RMSNorm epsilon
    uint32_t idx_heads = 4;      // indexer Q heads
    uint32_t idx_dim = 128;      // indexer head dim
    uint32_t block_size = 4;     // indexer compression block size
    uint32_t block_budget = 512; // top-k complete blocks (512 -> 2048 tokens)
    uint32_t qsa_layer_idx = 0;  // 0-based QSA layer index (0 .. n_qsa_layers-1)
    uint32_t n_qsa_layers = 1;   // total QSA layers in pool / slot states
    KvType   kv_type = KvType::BF16;
    uint32_t mrope_sec[3] = {11, 11, 10}; // interleaved M-RoPE sections [T, H, W] (sum == rope_dims/2)

    static QsaConfig from_spec(const ModelSpec& spec, uint32_t qsa_layer_idx, KvType kv) {
        QsaConfig c;
        c.nh = spec.qsa_heads;
        c.nkv = spec.qsa_kv_heads;
        c.head_dim = spec.qsa_head_dim;
        c.head_dim_v = spec.qsa_head_dim_v;
        c.rope_dims = spec.rope_dims;
        c.rope_theta = spec.rope_theta;
        c.rms_eps = spec.rms_eps;
        c.idx_heads = spec.indexer_heads;
        c.idx_dim = spec.indexer_dim;
        c.block_size = kQsaBlockSize;
        c.block_budget = (spec.indexer_top_k + kQsaBlockSize - 1) / kQsaBlockSize;
        c.qsa_layer_idx = qsa_layer_idx;
        c.n_qsa_layers = spec.n_qsa_layers();
        c.kv_type = kv;
        const uint32_t half_r = spec.rope_dims >> 1;
        const uint32_t s0 = spec.rope_sections[0] > 0 ? uint32_t(spec.rope_sections[0]) : 0u;
        const uint32_t s1 = spec.rope_sections[1] > 0 ? uint32_t(spec.rope_sections[1]) : 0u;
        const uint32_t s2 = spec.rope_sections[2] > 0 ? uint32_t(spec.rope_sections[2]) : 0u;
        if (s0 + s1 + s2 == half_r) {
            c.mrope_sec[0] = s0;
            c.mrope_sec[1] = s1;
            c.mrope_sec[2] = s2;
        } else {
            c.mrope_sec[0] = half_r;
            c.mrope_sec[1] = 0u;
            c.mrope_sec[2] = 0u;
        }
        return c;
    }
};

struct QsaNormWeights {
    const float* q_norm = nullptr;     // [head_dim] fp32 (GGUF +1 folded)
    const float* k_norm = nullptr;     // [head_dim] fp32
    const float* idx_q_norm = nullptr; // [idx_dim] fp32
    const float* idx_k_norm = nullptr; // [idx_dim] fp32
};

struct QsaPoolView {
    uint8_t*       arena_base = nullptr;
    uint64_t       granule_bytes = 0;
    const int32_t* page_table = nullptr; // [n_slots][max_pages_per_slot] device ptr
    uint32_t       max_pages_per_slot = 0;
    uint32_t       n_slots = 0;
    KvLayout       kv_layout{};
    uint8_t*       slot_states_base = nullptr;
    uint64_t       slot_stride_bytes = 0;
    uint64_t       open_keys_off = 0;
    uint64_t       mtp_open_keys_off = 0;
    uint64_t       position_off = 0;

    // -- HostTiered (KvStorageMode::HostTiered); all null/0 for VramOnly ------
    // Every VramOnly caller is byte-for-byte unchanged: `host_tiered == false`
    // makes the kernels take exactly the old page-table path.
    bool           host_tiered = false;
    // Shared one-pool host layout (Phase 2): when true, bkey/cold are
    // pool-wide [layer][max_blocks] and a slot's local block `blk` maps to
    // pool block `span_start[slot] + blk`. When false (legacy HostTiered and
    // all VramOnly), addressing is the old per-slot [slot][layer] layout and
    // `span_start` is unused/null. Hot-cache dirs stay per-slot/local either way.
    bool           host_shared_pool = false;
    const uint32_t* span_start = nullptr; // device [n_slots] uint32 (global block start), valid iff host_shared_pool
    uint8_t*       bkey_base = nullptr;   // legacy [slot][layer][max_blocks] records (VRAM); shared [layer][max_blocks]; record = kv_layout.bkey_rec_bytes
    uint8_t*       cold_kv = nullptr;     // legacy [slot][layer][max_blocks] blocks (mapped host RAM); shared [layer][max_blocks] blocks
    uint8_t*       hot_cache = nullptr;   // [slot][layer][hot_blocks] blocks (VRAM)
    int32_t*       hot_dir = nullptr;     // [slot][layer][max_blocks] (-1 cold, >=0 hot slot)
    int32_t*       hot_owner = nullptr;   // [slot][layer][hot_blocks] (block id, -1 free)
    uint32_t*      hot_clock = nullptr;   // [slot][layer] clock hand
    int32_t*       promote_count = nullptr; // [n_slots] misses planned this step
    int32_t*       promote_miss = nullptr;  // [n_slots][cap] int2 (block, hot_slot)
    uint64_t       kv_block_bytes = 0;    // 4 * (k_tok + v_tok)
    uint32_t       bkey_max_blocks = 0;   // per (slot, layer) block count
    uint32_t       bkey_stride = 0;       // bytes per block-key record (== kv_layout.bkey_rec_bytes)
    uint32_t       hot_blocks = 0;        // hot slots per (slot, layer)
    uint32_t       promote_capacity = 0;  // miss entries per slot per step
    uint32_t       sink_blocks = 0;
    uint32_t       recent_blocks = 0;
};

inline QsaPoolView make_qsa_pool_view(const TokenPool& pool, const VramArena& arena,
                                      SlotStates& states) {
    QsaPoolView v;
    v.arena_base = arena.device_base();
    v.granule_bytes = arena.config().granule_bytes;
    v.page_table = static_cast<const int32_t*>(pool.page_table().dev);
    v.max_pages_per_slot = pool.max_pages_per_slot();
    v.n_slots = pool.n_slots();
    v.kv_layout = pool.layout();
    v.slot_states_base = static_cast<uint8_t*>(states.buffer().dev);
    v.slot_stride_bytes = states.slot_bytes();
    v.open_keys_off = states.layout().open_keys_off;
    v.mtp_open_keys_off = states.layout().mtp_open_keys_off;
    v.position_off = states.layout().position_off;
    v.host_tiered = pool.host_tiered();
    if (v.host_tiered) {
        v.host_shared_pool = pool.shared_host_pool();
        v.span_start = pool.span_start_dev(); // null unless shared host (TokenPool contract)
        v.bkey_base = pool.bkey_dev();
        v.cold_kv = pool.cold_kv_dev();
        v.hot_cache = pool.hot_cache_dev();
        v.hot_dir = pool.hot_dir_dev();
        v.hot_owner = pool.hot_owner_dev();
        v.hot_clock = pool.hot_clock_dev();
        v.promote_count = pool.promote_count_dev();
        v.promote_miss = pool.promote_miss_dev();
        v.kv_block_bytes = pool.kv_block_bytes();
        v.bkey_max_blocks = pool.max_blocks();
        v.bkey_stride = pool.layout().bkey_rec_bytes;
        v.hot_blocks = pool.hot_blocks_per_layer();
        v.promote_capacity = pool.promote_capacity();
        v.sink_blocks = pool.sink_blocks();
        v.recent_blocks = pool.recent_blocks();
    }
    return v;
}

// A contiguous run of M tokens belonging to one slot, starting at pos_start.
// Tokens within a slot have causal visibility among themselves (as in MTP verify).
struct QsaSlotSpan {
    uint32_t slot = 0;
    uint64_t pos_start = 0; // position BEFORE these M tokens
    uint32_t M = 0;
    int64_t  rope_delta = 0; // M-RoPE offset for post-image text tokens (rope_pos = pos + rope_delta)
    bool     has_open_blk_pos = false; // true when pos_start % block_size != 0 and block started at 3-D pos
    int32_t  open_blk_pos[3] = {0, 0, 0}; // (t, h, w) of token 4 * (pos_start / 4)
};

// Per-token metadata read by capture-safe QSA device kernels.
struct QsaTokMeta {
    uint32_t slot = 0;
    uint32_t slot_idx = 0;
    uint64_t pos = 0;
    uint32_t n_complete = 0;
    uint32_t tail_len = 0;
    int64_t  rope_delta = 0;          // rope_pos = int64_t(pos) + rope_delta
    int32_t  blk_pos_t = 0;           // 3-D (t,h,w) of block-start token when (pos+1)%block_size == 0
    int32_t  blk_pos_h = 0;
    int32_t  blk_pos_w = 0;
    uint32_t blk_pos_valid = 0;       // 1 if blk_pos_{t,h,w} is populated, 0 -> use blk_start_pos + rope_delta
};

// Optional device buffers to capture indexer intermediates for parity tests.
// Any null field is skipped.
struct QsaDebugOut {
    float*    scores = nullptr;          // [M_total][score_stride] fp32
    uint32_t  score_stride = 0;          // >= max_n_complete across tokens
    int32_t*  selected_blocks = nullptr; // [M_total][block_budget] int32 (-1 padded if <= budget)
    bool      force_score_always = false; // compute scores even when n_complete <= block_budget
};

// Required device scratch size in bytes for qsa_forward.
size_t qsa_workspace_bytes(const QsaConfig& cfg, uint32_t max_M, uint64_t max_ctx_tokens);

// Coarse block bucket for hipGraph cache keys (avoids recapturing every 4 tokens).
// Returns a bucket >= max(max_n_complete, 1), clamped to max_blocks_cap when > 0.
uint32_t qsa_block_bucket(uint32_t max_n_complete, uint32_t max_blocks_cap = 0);

// Batched multi-slot QSA forward (slots in parallel).
// Token arrays are concatenated across `slots[0..n_slots-1]` along the leading
// M_total = sum(slots[i].M) dimension:
//   qg:  [M_total][nh * 2 * head_dim] fp32, per-head interleaved [q | gate]
//   k:   [M_total][nkv * head_dim]    fp32
//   v:   [M_total][nkv * head_dim_v]  fp32
//   idx: [M_total][(idx_heads + 1) * idx_dim] fp32 (4 q_idx heads + 1 raw key)
//   out: [M_total][nh * head_dim_v]   fp32
// Pages for [pos_start .. pos_start + M - 1] must already be allocated in `pool`
// (e.g. via TokenPool::append).
// When `mtp_verify` is true, open_keys[qsa_layer_idx] is snapshotted into
// SlotStateLayout::mtp_open_keys_off before being overwritten.
void qsa_forward(rt::Device& d, rt::StreamHandle s, const QsaConfig& cfg,
                 const QsaPoolView& pool, const QsaSlotSpan* slots, uint32_t n_slots,
                 const QsaNormWeights& weights, const float* qg, const float* k, const float* v,
                 const float* idx, float* out, void* workspace, size_t workspace_bytes,
                 const QsaDebugOut* dbg = nullptr, bool mtp_verify = false);

// Capture-safe batched decode QSA forward (1 token per slot, no H2D/D2H, no host
// inspection of `tok_dev`). `tok_dev` points to [M] QsaTokMeta on device.
void qsa_forward_graph(rt::Device& d, rt::StreamHandle s, const QsaConfig& cfg,
                       const QsaPoolView& pool, const QsaTokMeta* tok_dev, uint32_t M,
                       bool is_sparse, uint32_t block_bucket, const QsaNormWeights& weights,
                       const float* qg, const float* k, const float* v, const float* idx,
                       float* out, void* workspace, size_t workspace_bytes);

// Per-slot span on device for capture-safe multi-token MTP verify QSA forward.
struct QsaVerifySpan {
    uint32_t slot = 0;
    uint32_t tok_off = 0;
    uint32_t M = 0;
    uint32_t open_blk_pos_valid = 0;
    uint64_t pos_start = 0;
    int64_t  rope_delta = 0;
    int32_t  open_blk_pos_t = 0;
    int32_t  open_blk_pos_h = 0;
    int32_t  open_blk_pos_w = 0;
    int32_t  pad = 0;
};

// Capture-safe batched multi-slot MTP verify QSA forward (no H2D/D2H, no host
// inspection of `tok_dev`/`spans_dev`). Snapshots open_keys -> mtp_open_keys_off,
// finalises any completed indexer blocks, updates open_keys, and runs causal
// dense/sparse attention across all M_total tokens.
void qsa_forward_verify_graph(rt::Device& d, rt::StreamHandle s, const QsaConfig& cfg,
                              const QsaPoolView& pool, const QsaTokMeta* tok_dev,
                              const QsaVerifySpan* spans_dev, uint32_t B, uint32_t M_total,
                              bool is_sparse, uint32_t block_bucket, const QsaNormWeights& weights,
                              const float* qg, const float* k, const float* v, const float* idx,
                              float* out, void* workspace, size_t workspace_bytes);

// Single-slot convenience wrapper.
inline void qsa_forward(rt::Device& d, rt::StreamHandle s, const QsaConfig& cfg,
                        const QsaPoolView& pool, uint32_t slot, uint64_t pos_start, uint32_t M,
                        const QsaNormWeights& weights, const float* qg, const float* k,
                        const float* v, const float* idx, float* out, void* workspace,
                        size_t workspace_bytes, const QsaDebugOut* dbg = nullptr,
                        bool mtp_verify = false) {
    QsaSlotSpan span{slot, pos_start, M};
    qsa_forward(d, s, cfg, pool, &span, 1, weights, qg, k, v, idx, out, workspace, workspace_bytes,
                dbg, mtp_verify);
}

// MTP verify convenience wrappers (enable snapshot-on-verify for open_keys).
inline void qsa_forward_verify(rt::Device& d, rt::StreamHandle s, const QsaConfig& cfg,
                               const QsaPoolView& pool, const QsaSlotSpan* slots,
                               uint32_t n_slots, const QsaNormWeights& weights, const float* qg,
                               const float* k, const float* v, const float* idx, float* out,
                               void* workspace, size_t workspace_bytes,
                               const QsaDebugOut* dbg = nullptr) {
    qsa_forward(d, s, cfg, pool, slots, n_slots, weights, qg, k, v, idx, out, workspace,
                workspace_bytes, dbg, /*mtp_verify=*/true);
}

inline void qsa_forward_verify(rt::Device& d, rt::StreamHandle s, const QsaConfig& cfg,
                               const QsaPoolView& pool, uint32_t slot, uint64_t pos_start,
                               uint32_t M, const QsaNormWeights& weights, const float* qg,
                               const float* k, const float* v, const float* idx, float* out,
                               void* workspace, size_t workspace_bytes,
                               const QsaDebugOut* dbg = nullptr) {
    qsa_forward(d, s, cfg, pool, slot, pos_start, M, weights, qg, k, v, idx, out, workspace,
                workspace_bytes, dbg, /*mtp_verify=*/true);
}

// Standalone top-k radix select on non-negative fp32 scores (used internally and
// exposed for unit-testing tie-breaking / boundary passes).
//   scores:               [M][score_stride] fp32 (>= 0.0f)
//   n_complete_per_tok:   [M] uint32_t (device pointer)
//   out_selected_blocks:  [M][block_budget] int32_t (sorted asc; -1 padded if n <= budget)
void qsa_indexer_radix_select(rt::Device& d, rt::StreamHandle s, const float* scores, uint32_t M,
                              uint32_t score_stride, const uint32_t* n_complete_per_tok,
                              uint32_t block_budget, int32_t* out_selected_blocks);

// HostTiered hot-cache promotion for one QSA layer (no-op unless
// pool.host_tiered). Runs two static-grid launches back to back on `s`:
//
//   1. k_qsa_cache_plan   <<<pool.n_slots, 256>>>  — one WG per slot, thread 0
//      walks this step's blocks in ascending block-id order, assigns hot slots
//      with the deterministic clock hand (`hot_clock`), protects the sink
//      blocks, the recent window and every block selected in this step, and
//      writes the (block, hot_slot) miss list + count into the pool's
//      promote scratch. Orphaned hot slots (owner whose hot_dir no longer maps
//      back) are reclaimed. A step whose working set does not fit
//      hot_blocks_per_layer promotes nothing: the decode kernels then read the
//      cold store directly (same bytes, slower).
//   2. k_qsa_cache_promote <<<16, 256>>> — 16 workgroups cooperatively copy the
//      missed cold blocks into their hot slots with 16 B vector loads. Capped
//      at 16 WGs on purpose: P0.8/Neon-Medium measured that 512 WGs (one per
//      block) drop concurrent VRAM streaming by 39.6% via CU contention,
//      while 16 WGs reach 27.06 GB/s (-10.2%, the same as hardware SDMA).
//
// Both launches have static grids, read only device memory and never sync the
// host, so the whole step stays hipGraph-capturable with zero CPU round-trips.
// Call it right after the top-k select and before the sparse attention.
// `tok_dev` must point at [M] QsaTokMeta in device memory (the capture-safe
// sessions always have one; the host-driven path uploads its inline batch).
void qsa_cache_promote(rt::Device& d, rt::StreamHandle s, const QsaConfig& cfg,
                       const QsaPoolView& pool, const QsaTokMeta* tok_dev, uint32_t M,
                       const int32_t* selected_blocks);

// Snapshot one slot's open-block raw keys ([n_qsa_layers][block_size-1][idx_dim] bf16)
// into SlotStates::mtp_open_keys_off before speculative MTP execution.
void qsa_snapshot_open_keys(rt::Device& d, rt::StreamHandle s, const QsaPoolView& pool,
                            uint32_t slot);

// Compatibility overload: snapshot open-block raw keys to a caller-supplied buffer.
void qsa_snapshot_open_keys(rt::Device& d, rt::StreamHandle s, const QsaPoolView& pool,
                            uint32_t slot, void* dst_snapshot_dev);

// Roll back one QSA layer's device state for `slot` from a speculative state
// down to `new_pos`, reading pre-verify committed tail keys from SlotStates'
// internal `mtp_open_keys_off` shadow:
//   - zeroes dead finalised block keys in the retained partial last page
//     (if new_pos % 256 != 0),
//   - rebuilds `open_keys[qsa_layer_idx]` for [new_pos - (new_pos % 4) .. new_pos - 1]
//     using the MTP shadow (for tokens < pos_commit) and `spec_idx`
//     (for tokens in [pos_commit, new_pos)). `spec_idx` has layout
//     [spec_M][(idx_heads + 1) * idx_dim] fp32 (same as qsa_forward's `idx`).
// Call TokenPool::rollback(slot, new_pos) before or after this (if called after,
// pool still holds pages; calling pool.rollback first frees dead whole pages).
void qsa_rollback_layer_state(rt::Device& d, rt::StreamHandle s, const QsaConfig& cfg,
                              const QsaPoolView& pool, uint32_t slot, uint64_t pos_commit,
                              uint64_t new_pos, const float* spec_idx_dev, uint32_t spec_M);

// Compatibility overload accepting an explicit external snapshot buffer
// (pass nullptr to use the internal `mtp_open_keys_off` shadow).
void qsa_rollback_layer_state(rt::Device& d, rt::StreamHandle s, const QsaConfig& cfg,
                              const QsaPoolView& pool, uint32_t slot, uint64_t pos_commit,
                              uint64_t new_pos, const void* open_keys_snapshot_dev,
                              const float* spec_idx_dev, uint32_t spec_M);

// Convenience: calls pool.rollback(slot, new_pos) and updates the single layer's
// device state + SlotStates position field using the internal `mtp_open_keys_off` shadow.
void qsa_rollback(rt::Device& d, rt::StreamHandle s, const QsaConfig& cfg, TokenPool& pool,
                  const VramArena& arena, SlotStates& states, uint32_t slot, uint64_t pos_commit,
                  uint64_t new_pos, const float* spec_idx_dev, uint32_t spec_M);

// Compatibility overload accepting an explicit external snapshot buffer.
void qsa_rollback(rt::Device& d, rt::StreamHandle s, const QsaConfig& cfg, TokenPool& pool,
                  const VramArena& arena, SlotStates& states, uint32_t slot, uint64_t pos_commit,
                  uint64_t new_pos, const void* open_keys_snapshot_dev, const float* spec_idx_dev,
                  uint32_t spec_M);

} // namespace ember::kern
