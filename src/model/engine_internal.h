// Internal engine types shared across engine_weights.cpp, engine_hip.hip, and engine.cpp.
#pragma once

#include "ember/cpu_moe.h"
#include "ember/dflash2.h"
#include "ember/engine.h"
#include "ember/expert_cache.h"
#include "ember/kernels_dflash2.h"
#include "ember/kernels_fitq.h"
#include "ember/kernels_gdn.h"
#include "ember/kernels_gdn_prefill.h"
#include "ember/kernels_gemm.h"
#include "ember/kernels_gemv.h"
#include "ember/kernels_head_screen.h"
#include "ember/kernels_moe.h"
#include "ember/kernels_moe_prefill.h"
#include "ember/kernels_qsa.h"
#include "ember/kernels_qsa_prefill.h"
#include "ember/loader.h"
#include "ember/ngram_table.h"
#include "ember/ple_hash.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace ember::detail {

struct DevWeight {
    GgmlType        type = GgmlType::F32;
    const void*     ptr = nullptr;
    kern::SideScale side{};
    bool            is_fitq = false;
    kern::FitqMat   fitq{};
    const uint32_t* dev_in_signs = nullptr;
    uint32_t        rot_in = 1;
    std::string     sign_in_name;
};

struct LayerWeights {
    LayerKind kind = LayerKind::Gdn;
    uint32_t  sub_idx = 0; // gdn_idx or qsa_idx

    // Hyper-connections (norms are FP32, projections are BF16)
    const void* hc_attn_norm_f32 = nullptr;
    const void* hc_attn_down_bf16 = nullptr;
    const void* hc_attn_up_bf16 = nullptr;
    const void* hc_attn_inj_bf16 = nullptr;

    const void* hc_ffn_norm_f32 = nullptr;
    const void* hc_ffn_down_bf16 = nullptr;
    const void* hc_ffn_up_bf16 = nullptr;
    const void* hc_ffn_inj_bf16 = nullptr;

    // GDN weights (when kind == Gdn)
    DevWeight   attn_qkv;
    DevWeight   attn_gate;
    DevWeight   ssm_alpha;
    DevWeight   ssm_beta;
    DevWeight   ssm_out;
    const void* ssm_conv_f32 = nullptr;
    const void* ssm_a_f32 = nullptr;
    const void* ssm_dt_bias_f32 = nullptr;
    const void* ssm_norm_f32 = nullptr;

    // QSA weights (when kind == Qsa)
    DevWeight   attn_q;
    DevWeight   attn_k;
    DevWeight   attn_v;
    DevWeight   attn_output;
    DevWeight   idx_q_proj;
    DevWeight   idx_k_proj;
    DevWeight   idx_qk_proj;
    bool        has_fused_idx_qk = false;
    const float* attn_q_norm_f32 = nullptr;
    const float* attn_k_norm_f32 = nullptr;
    const float* idx_q_norm_f32 = nullptr;
    const float* idx_k_norm_f32 = nullptr;

    // PLE weights (when spec.ple.present && layer == spec.ple.layer)
    bool        has_ple = false;
    const void* ple_key_bf16 = nullptr;
    const void* ple_val_bf16 = nullptr;
    const void* ple_norm_key_f32 = nullptr;
    const void* ple_norm_query_f32 = nullptr;
    const void* ple_norm_conv_f32 = nullptr;
    const void* ple_conv_bf16 = nullptr;

    // MoE weights
    const void* router_bf16 = nullptr;
    const void* shared_gate_bf16 = nullptr;
    GgmlType    expert_type = GgmlType::F32;       // gate / up routed expert quant
    GgmlType    expert_down_type = GgmlType::F32;  // down routed expert quant (may differ, e.g. Q4_K / Q8_0)
    GgmlType    shared_type = GgmlType::F32;       // gate / up shared expert quant
    GgmlType    shared_down_type = GgmlType::F32;  // down shared expert quant
    const void* moe_slots_dev = nullptr; // MoESlot[E + 1] on device
    bool        has_fitq_experts = false;
    const uint32_t* fitq_moe_in_signs = nullptr;
    uint32_t    fitq_moe_rot_in = 1;
    std::string fitq_moe_sign_in_name;
    bool        has_fitq_shexp = false;
    DevWeight   shexp_gate;
    DevWeight   shexp_up;
    DevWeight   shexp_down;
};

struct MtpWeights {
    bool        present = false;
    uint32_t    block_idx = 0;         // GGUF blk.<block_idx>.*
    bool        legacy_head_norm = false; // true when loaded from 2026-09 nextn.shared_head_norm (+1 folded)
    uint64_t    vram_bytes = 0;

    // Input fusion: e = rmsnorm(embed, enorm), h = rmsnorm(flatten(S), hnorm),
    // eh_proj: [H, 2*H] = [fc_embedding | fc_hidden].
    const void* enorm_f32 = nullptr;   // [H]
    const void* hnorm_f32 = nullptr;   // [hc * H]
    DevWeight   eh_proj;               // N = H, K = 2 * H

    // Single QSA + MoE decoder layer (no PLE, no GDN; sub_idx == 0 in MTP pool)
    LayerWeights layer;
    uint32_t    expert_side_bk = 0;    // 128 for 2-D 128x128 FP8 block scales, 0 otherwise

    // MTP final HC mixer (no inject; uses trunk out_hc_dummy_inj_bf16 + shared lm_head)
    const void* hc_head_norm_f32 = nullptr;  // [hc * H] (already +1 folded)
    const void* hc_head_down_bf16 = nullptr; // [r][hc * H]
    const void* hc_head_up_bf16 = nullptr;   // [hc * H][r]
};

struct LoadedWeights {
    LoadedModel tier_g;
    std::vector<rt::DeviceBuffer> owned_bufs; // converted weights, side scales, experts, slot tables
    std::vector<std::vector<uint8_t>> owned_host_bufs;
    std::vector<LayerWeights> layers;

    // Final HC & LM head
    const void* out_hc_norm_f32 = nullptr;
    const void* out_hc_down_bf16 = nullptr;
    const void* out_hc_up_bf16 = nullptr;
    const void* out_hc_dummy_inj_bf16 = nullptr;
    DevWeight   lm_head;

    // Host token embedding (pinned) + optional side scale
    const uint8_t* token_embd_host = nullptr;
    GgmlType       token_embd_type = GgmlType::F32;
    float          token_embd_scale = 1.0f;
    WeightCodec    token_embd_codec = WeightCodec::F32;
    const uint16_t* token_embd_scales = nullptr;
    WeightCodec    token_embd_row_codec = WeightCodec::Unknown;
    float          token_embd_unit = 1.0f;
    uint32_t       token_embd_stride_words = 0;

    // Optional Phase 3d-2 MTP weights (from main GGUF or standalone --mtp-model)
    MtpWeights     mtp;

    // Optional Phase D3/D4 DFlash2 draft weights + cached embed[mask_token_id] on device
    bool           has_dflash2 = false;
    DFlash2Weights dflash2;
    const float*   dflash2_mask_embed_dev = nullptr; // [H] fp32 cached once at load time

    // Phase 4: Per-layer expert metadata + zero-copy host pointers (populated before
    // ExpertCache::init() measures VRAM and places resident vs cold experts).
    std::vector<LayerExpertMeta>              expert_metas;
    std::vector<std::vector<cpu::HostExpert>> host_experts;
    std::vector<LayerFitqExpertMeta>          fitq_expert_metas;
    std::vector<std::vector<cpu::FitqCpuExpert>> host_fitq_experts;
};

LoadedWeights load_engine_weights(rt::Device& dev, const GgufFile& gguf,
                                  const ModelSpec& spec, const Catalog& cat);
LoadedWeights load_engine_weights_source(rt::Device& dev, const WeightSource& ws,
                                         const ModelSpec& spec, const Catalog& cat);

// Load MTP weights from `mtp_gguf` (either the main GGUF when combined, or a
// standalone MTP GGUF when `is_standalone_file == true`). Allocates device
// buffers into `lw.owned_bufs` and populates `lw.mtp`. Throws if MTP tensors
// are missing or incompatible with `spec`.
void load_mtp_weights(rt::Device& dev, const GgufFile& mtp_gguf,
                      bool is_standalone_file, const ModelSpec& spec,
                      LoadedWeights& lw);

// Decode one token embedding row from lw.token_embd_host (GGUF or FITQ) into dst[H] fp32.
void dequant_loaded_embd_row(const LoadedWeights& lw, uint32_t H, int32_t tok, float* dst);

// Load DFlash2 weights (HF safetensors dir/file or FITQ .fitq file/dir), validate
// against `target_spec`, and cache embed[mask_token_id] on device.
void load_dflash2_weights(rt::Device& dev, const std::string& path,
                          const ModelSpec& target_spec, bool codebooks_in_ram,
                          LoadedWeights& lw);

// HIP helper kernels in engine_hip.hip (stream-ordered, throw on error)
void hip_zero_async(rt::StreamHandle s, void* dst, uint64_t bytes);
void hip_add_f32(rt::StreamHandle s, float* dst, const float* src, uint64_t count);
void hip_f32_to_bf16(rt::StreamHandle s, uint16_t* dst, const float* src, uint64_t count);
void hip_bf16_to_f32(rt::StreamHandle s, float* dst, const uint16_t* src, uint64_t count);
void hip_pack_qsa_idx(rt::StreamHandle s, const float* q_idx, const float* k_idx,
                      float* out_idx, uint32_t M, uint32_t q_dim, uint32_t k_dim);
void hip_gather_seen_i32(rt::StreamHandle s, const int32_t* per_slot_seen,
                         const uint32_t* batch_slots_dev, int32_t* out_seen,
                         uint32_t M, uint32_t V);
void hip_update_seen_i32(rt::StreamHandle s, int32_t* per_slot_seen,
                         const uint32_t* batch_slots_dev, const int32_t* out_tokens_dev,
                         const uint8_t* update_flags_dev, uint32_t M, uint32_t V);

// Phase 3d-2 MTP HIP helpers in engine_hip.hip:
// Form eh_in[m * hc + s][0..2H-1] = [e_norm[m][0..H-1] | h_norm[m][s*H..(s+1)*H-1]].
void hip_mtp_concat_eh(rt::StreamHandle s, const float* e_norm, const float* h_norm,
                       float* eh_in, uint32_t M, uint32_t hc, uint32_t H);
// Gather rows: dst[i][0..D-1] = src[row_idx[i]][0..D-1] for i in 0..count-1.
void hip_gather_rows_f32(rt::StreamHandle s, const float* src, const uint32_t* row_idx_dev,
                         float* dst, uint32_t count, uint32_t D);
// Scatter rows: dst[row_idx[i]][0..D-1] = src[i][0..D-1] for i in 0..count-1.
void hip_scatter_rows_f32(rt::StreamHandle s, const float* src, const uint32_t* row_idx_dev,
                          float* dst, uint32_t count, uint32_t D);
// Token embedding gather from an fp32 row table (chained MTP draft):
// dst[i][0..H-1] = table[clamp(tokens[i], 0, n_rows - 1)][0..H-1] for i in 0..count-1.
void hip_embed_tokens_f32(rt::StreamHandle s, const float* table, const int32_t* tokens_dev,
                          float* dst, uint32_t count, uint32_t H, uint32_t n_rows);
// Verify-window embedding build (uniform windows of `win` tokens for B slots): window row
// m = b * win + i gets tok0_emb[b] when i == 0, else table[chain_tokens[(i - 1) * B + b]],
// repeated over the hc streams: dst[m][s][0..H-1].
void hip_build_verify_embd(rt::StreamHandle s, const float* tok0_emb, const float* table,
                           const int32_t* chain_tokens_dev, float* dst, uint32_t B, uint32_t win,
                           uint32_t H, uint32_t hc, uint32_t n_rows);
// Increment per_slot_seen[slots[i] * V + tokens[i]] += 1 for i in 0..count-1.
void hip_increment_seen_list_i32(rt::StreamHandle s, int32_t* per_slot_seen,
                                 const uint32_t* slots_dev, const int32_t* tokens_dev,
                                 uint32_t count, uint32_t V);
void hip_silu_mul_f32(rt::StreamHandle s, float* dst, const float* gate, const float* up,
                      uint64_t count);
void hip_shexp_gate_add_f32(rt::StreamHandle s, float* y, const float* shexp_out,
                            const uint16_t* shared_gate_bf16, const float* x_mix,
                            uint32_t M, uint32_t H);

// Phase D3: Capture-safe target hidden-state tap copy:
//   dst[m * (T_tap * H) + tap_idx * H + h] = d_mix[m * H + h]
void hip_copy_tap_f32(rt::StreamHandle s, const float* d_mix, float* dst,
                      uint32_t M, uint32_t H, uint32_t T_tap, uint32_t tap_idx);

// Phase D3: Broadcast cached mask embedding [H] into rows 1..B-1 of dst[B, H].
void hip_dflash2_fill_mask_rows_f32(rt::StreamHandle s, float* dst, const float* mask_embed,
                                    uint32_t B, uint32_t H);

// Mapped-host GPU<->CPU hybrid MoE doorbell: eliminates per-layer host event sync
// round-trips and enables full 40-layer hipGraph capture in hybrid mode.
static constexpr uint32_t kDoorbellMaxM = 16u;
static constexpr uint32_t kDoorbellMaxK = 16u;
static constexpr uint32_t kDoorbellMaxH = 4096u;

struct alignas(64) HybridDoorbell {
    // Cache line 0: GPU -> CPU handshake
    uint32_t seq_gpu;
    uint32_t layer;
    uint32_t M;
    uint32_t k;
    uint32_t H;
    uint32_t tok_cold_mask;
    uint32_t pad0[10];

    // Cache line 1: CPU -> GPU ack + teardown control
    uint32_t seq_cpu;
    uint32_t stop;
    uint32_t pad1[14];

    // Payload (written by GPU on cold miss, read by CPU; y_cold written by CPU, read by GPU)
    int32_t  ids[kDoorbellMaxM * kDoorbellMaxK];
    float    weights[kDoorbellMaxM * kDoorbellMaxK];
    float    mix[kDoorbellMaxM * kDoorbellMaxH];
    float    y_cold[kDoorbellMaxM * kDoorbellMaxH];
};
static_assert(offsetof(HybridDoorbell, mix) % 16 == 0, "HybridDoorbell::mix must be 16B aligned");
static_assert(offsetof(HybridDoorbell, y_cold) % 16 == 0, "HybridDoorbell::y_cold must be 16B aligned");

// Check device-side moe_slots_dev for any cold routed expert; if none, skip CPU completely
// (d_state[1] = 0). Otherwise copy ids/weights and cold tokens' mix to mapped host doorbell and ring CPU.
void hip_hybrid_doorbell_ring(rt::StreamHandle s, HybridDoorbell* d_db, uint32_t* d_state,
                              const void* slots_dev, bool is_fitq,
                              const int32_t* d_ids, const float* d_weights, const float* d_mix,
                              uint32_t il, uint32_t M, uint32_t k, uint32_t H, uint32_t E);

// If d_state[1] != 0, wait for CPU worker ack (seq_cpu >= d_state[1]) and accumulate
// cold tokens' db->y_cold[m] into d_y[m].
void hip_hybrid_doorbell_wait_add(rt::StreamHandle s, HybridDoorbell* d_db,
                                  const uint32_t* d_state, float* d_y, uint32_t M, uint32_t H);

} // namespace ember::detail
