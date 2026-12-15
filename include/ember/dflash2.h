// ember — DFlash2 block-diffusion speculative draft model spec, unified weight loader
// (HF Safetensors + FITQ .fitq), and CPU SIMD candidate selector (Phases D1 & D2).
//
// See docs/DFLASH2_PLAN.md §§2, 4.
//
// Config-driven invariants (NEVER hardcode 35B dimensions):
//   - q_dim = num_attention_heads * head_dim may differ from hidden_size (e.g. Flash-Next 4096 != 2560).
//   - is_causal differs across checkpoints (true on Qwen4-35B-A3B, false on Qwen3.8-Flash-Next).
//   - rope_theta differs (1e7 on 35B, 1e4 on Flash-Next) with partial_rotary_factor = 1.0.
//   - All DFlash2 RMSNorm weights are plain `w` (use_gemma_norm == false, NO +1).
#pragma once

#include "ember/kernels_fitq.h"
#include "ember/mini_json.h"
#include "ember/quant.h"
#include "ember/runtime.h"
#include "ember/spec_sample.h"

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ember {

// ---------------------------------------------------------------------------
// DFlash2Spec — fully config-driven draft model specification
// ---------------------------------------------------------------------------
struct DFlash2Spec {
    uint32_t num_hidden_layers = 0;        // L_d (e.g. 5)
    uint32_t hidden_size = 0;              // H (2048 or 2560)
    uint32_t intermediate_size = 0;        // I (6144 or 7680)
    uint32_t num_attention_heads = 0;      // n_q (16 or 32)
    uint32_t num_key_value_heads = 0;      // n_kv (2 or 8)
    uint32_t head_dim = 128;               // hd (128)
    uint32_t vocab_size = 248320;          // V
    float    rms_norm_eps = 1e-6f;
    uint32_t sliding_window = 2048;        // W_sw
    bool     is_causal = true;             // true: 35B, false: Flash-Next
    float    rope_theta = 10000000.0f;     // 1e7: 35B, 1e4: Flash-Next
    float    partial_rotary_factor = 1.0f; // full-dim RoPE (128)
    uint32_t block_size = 8;               // B (1 anchor + B-1 proposals)
    int32_t  mask_token_id = 248077;       // "<|MASK|>"
    std::vector<uint32_t> target_layer_ids; // T_tap 0-based target layer indices
    uint32_t conv_kernel_size = 2;         // K_conv
    uint32_t conv_group_size = 16;         // G_conv
    uint32_t selector_rank = 256;          // R_sel
    uint32_t selector_top_k = 16;          // K_sel
    float    output_multiplier = 1.0f;
    float    final_logit_softcapping = 0.0f; // 0 = disabled
    bool     has_embed_tokens = false;
    bool     use_gemma_norm = false;       // MUST be false (plain w)
    std::string target_model_type;         // optional (from FITQ meta.drafter.target.model_type)

    uint32_t q_dim() const { return num_attention_heads * head_dim; }
    uint32_t kv_dim() const { return num_key_value_heads * head_dim; }
    uint32_t num_conv_groups() const {
        return conv_group_size ? (hidden_size / conv_group_size) : 0u;
    }
    uint32_t conv_proj_out_dim() const {
        return 2u * conv_kernel_size * num_conv_groups();
    }
    uint32_t n_target_taps() const { return uint32_t(target_layer_ids.size()); }
    uint32_t fc_in_dim() const { return n_target_taps() * hidden_size; }
    uint32_t n_proposals() const { return block_size > 1u ? (block_size - 1u) : 0u; }
    uint32_t rope_dims() const {
        return uint32_t(std::lround(double(head_dim) * double(partial_rotary_factor)));
    }
    uint64_t draft_kv_bytes_per_slot() const {
        return 2ull * uint64_t(num_hidden_layers) * uint64_t(sliding_window) *
               uint64_t(kv_dim()) * sizeof(uint16_t);
    }

    // Throws std::runtime_error naming any invalid/inconsistent parameter.
    void validate() const;

    // Parse from a Hugging Face config.json object (or FITQ meta.drafter.source.config).
    static DFlash2Spec from_json(const mjson::Value& cfg);
    static DFlash2Spec from_config_file(const std::string& config_json_path);
};

// ---------------------------------------------------------------------------
// DFlash2Weights — unified device/host representation (Safetensors BF16 or FITQ)
// ---------------------------------------------------------------------------
enum class DFlash2ContainerKind : uint8_t {
    Safetensors = 0,
    Fitq = 1,
};

struct DFlash2LinearWeight {
    bool            is_fitq = false;
    GgmlType        type = GgmlType::BF16; // valid when !is_fitq
    const void*     ptr = nullptr;         // device pointer when !is_fitq
    kern::FitqMat   fitq{};                // valid when is_fitq
    const uint32_t* dev_in_signs = nullptr;// device pointer to input sign bits (rot_in > 1)
    uint32_t        rot_in = 1;
    std::string     sign_in_name;
    uint32_t        N = 0;                 // output features
    uint32_t        K = 0;                 // input features
};

struct DFlash2ConvWeights {
    const float*        base_kernel_f32 = nullptr; // [2, K_conv, H] fp32 on device
    DFlash2LinearWeight kernel_projection;         // [2*K_conv*N_g, H]
};

struct DFlash2LayerWeights {
    const float*        input_layernorm_f32 = nullptr;          // [H] plain w
    const float*        post_attention_layernorm_f32 = nullptr; // [H] plain w

    DFlash2ConvWeights  attention_conv;
    DFlash2ConvWeights  mlp_conv;

    DFlash2LinearWeight q_proj;          // [n_q * hd, H]
    DFlash2LinearWeight k_proj;          // [n_kv * hd, H]
    DFlash2LinearWeight v_proj;          // [n_kv * hd, H]
    DFlash2LinearWeight o_proj;          // [H, n_q * hd]
    const float*        q_norm_f32 = nullptr; // [hd] plain w
    const float*        k_norm_f32 = nullptr; // [hd] plain w

    DFlash2LinearWeight gate_proj;       // [I, H]
    DFlash2LinearWeight up_proj;         // [I, H]
    DFlash2LinearWeight down_proj;       // [H, I]
};

struct DFlash2LoadOptions {
    bool        codebooks_in_ram = false;
    bool        verify_fitq_payload_sha256 = false;
    bool        verify_fitq_source_files = false;
    std::string expected_target_model_type; // if non-empty, checked against FITQ target metadata
};

struct DFlash2Weights {
    DFlash2Spec          spec;
    DFlash2ContainerKind container = DFlash2ContainerKind::Safetensors;
    std::string          source_path;
    bool                 codebooks_in_ram = false;
    uint64_t             vram_bytes = 0;
    uint64_t             pinned_host_bytes = 0;

    // Context fusion + final norm
    DFlash2LinearWeight  fc;                      // [H, T_tap * H]
    const float*         hidden_norm_f32 = nullptr; // [H] plain w
    const float*         norm_f32 = nullptr;        // [H] plain w

    // Per-layer weights [L_d]
    std::vector<DFlash2LayerWeights> layers;

    // Candidate selector
    DFlash2LinearWeight  selector_hidden_proj;    // [R_sel, H]
    // Exactly one of (dev, host) pair is non-null depending on `codebooks_in_ram`.
    const uint16_t*      pred_codebook_dev = nullptr;  // [V, R_sel] BF16 in VRAM
    const uint16_t*      succ_codebook_dev = nullptr;  // [V, R_sel] BF16 in VRAM
    const uint16_t*      pred_codebook_host = nullptr; // [V, R_sel] BF16 in plain host RAM
    const uint16_t*      succ_codebook_host = nullptr; // [V, R_sel] BF16 in plain host RAM

    // Owned backing allocations (freed automatically via free_all() or destructor).
    rt::Device*                        owner_dev = nullptr;
    std::vector<rt::DeviceBuffer>      owned_dev_bufs;
    std::vector<rt::HostBuffer>        owned_host_bufs;
    std::vector<std::vector<uint16_t>> owned_host_plain;

    DFlash2Weights() = default;
    ~DFlash2Weights();
    DFlash2Weights(DFlash2Weights&& other) noexcept;
    DFlash2Weights& operator=(DFlash2Weights&& other) noexcept;
    DFlash2Weights(const DFlash2Weights&) = delete;
    DFlash2Weights& operator=(const DFlash2Weights&) = delete;

    void release();

    // Unified loader: accepts an HF Safetensors directory/file OR a FITQ `.fitq` file/directory.
    static DFlash2Weights load(rt::Device& dev, const std::string& path,
                               const DFlash2LoadOptions& opt = {});
};

// ---------------------------------------------------------------------------
// CPU SIMD Candidate Selector (pinned-RAM codebook path + parity reference)
// ---------------------------------------------------------------------------
enum class DFlash2CpuIsa : uint8_t {
    Scalar = 0,
    Avx2 = 1,
    Avx512 = 2,
};

const char* dflash2_cpu_isa_name(DFlash2CpuIsa isa);
// Runtime CPUID + XGETBV detection (never executes unsupported instructions).
DFlash2CpuIsa dflash2_cpu_isa();

struct DFlash2SelectorResult {
    std::vector<int32_t>          draft_tokens; // [E] where E = B - 1
    std::vector<spec::SparseDist> proposals;    // [E], each sorted ascending by token id
    std::vector<float>            lattice;      // [E * K * K] when keep_lattice == true
};

// Computes the [E, K, K] bilinear transition lattice in fp32 on CPU from BF16 codebooks.
//   - For e == 0: row p == 0 scores predecessor `anchor_token` against cand_ids[0, c];
//     rows p >= 1 are set to 0.0f.
//   - For e >= 1: row p scores predecessor `cand_ids[(e-1)*K + p]` against cand_ids[e*K + c].
//   - Score: S[e, p, c] = unary_logits[e*K + c] + sum_r (pred[pred_tok, r] * z[e, r] * succ[cand_tok, r]).
// `max_isa` clamps the runtime ISA tier (useful for unit tests verifying Scalar == Avx2 == Avx512).
void dflash2_selector_lattice_cpu(
    const uint16_t* pred_cb_bf16,
    const uint16_t* succ_cb_bf16,
    const float*    z,
    const int32_t*  cand_ids,
    const float*    unary_logits,
    int32_t         anchor_token,
    uint32_t        E,
    uint32_t        K,
    uint32_t        R,
    uint32_t        V,
    float*          out_lattice,
    DFlash2CpuIsa   max_isa = DFlash2CpuIsa::Avx512);

// Walks the [E, K, K] lattice to produce draft_tokens[E] and sparse proposal distributions.
//   - temperature <= 0.0f: greedy argmax (strict `>`, lowest candidate index wins ties), point-mass q_e.
//   - temperature >  0.0f: fp64 max-shifted softmax over K candidates, sampled in candidate order
//     0..K-1 using `rng` (must be non-null when temperature > 0).
DFlash2SelectorResult dflash2_selector_walk_cpu(
    const float*   lattice,
    const int32_t* cand_ids,
    uint32_t       E,
    uint32_t       K,
    float          temperature,
    spec::Rng*     rng,
    bool           keep_lattice = false);

// Convenience one-shot: computes lattice then walks it.
DFlash2SelectorResult dflash2_selector_cpu(
    const uint16_t* pred_cb_bf16,
    const uint16_t* succ_cb_bf16,
    const float*    z,
    const int32_t*  cand_ids,
    const float*    unary_logits,
    int32_t         anchor_token,
    uint32_t        E,
    uint32_t        K,
    uint32_t        R,
    uint32_t        V,
    float           temperature,
    spec::Rng*      rng,
    bool            keep_lattice = false,
    DFlash2CpuIsa   max_isa = DFlash2CpuIsa::Avx512);

} // namespace ember
