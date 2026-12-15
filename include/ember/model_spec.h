// ember — ModelSpec for the qwen4exp architecture (P0.2).
//
// One spec drives both Qwen3.8-Flash-Next and Qwen4-35B-A3B: everything is
// derived from GGUF `qwen4exp.*` metadata, mirroring llama.cpp's
// src/models/qwen4exp.cpp (hparams + tensor shapes). Validation gives clear
// errors naming the offending key.
#pragma once

#include "ember/gguf.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace ember {

enum class LayerKind : uint8_t {
    Gdn, // linear attention (gated delta net)
    Qsa, // full attention (query-selected attention + indexer)
};

struct PleSpec {
    bool present = false;
    uint32_t layer = 0;            // qwen4exp.ple.layers[0] (injected before this layer)
    uint32_t ngram_size = 0;       // qwen4exp.ple.ngram_size
    uint32_t heads_per_ngram = 0;  // qwen4exp.ple.heads_per_ngram
    uint32_t n_heads = 0;          // (ngram_size - 1) * heads_per_ngram
    uint32_t head_dim = 0;         // qwen4exp.embedding_length_per_layer_input
    uint32_t conv_kernel = 0;      // qwen4exp.ple.conv_kernel
    int64_t  eos_token_id = 0;     // qwen4exp.ple.eos_token_id (segment reset token)
    int64_t  image_token_id = -1;  // optional qwen4exp.ple.image_token_id
    std::vector<uint64_t> layer_multipliers; // m0..m(ngram_size-1)
    std::vector<uint64_t> head_offsets;      // per-hash-head row offsets
    std::vector<uint64_t> head_vocab_sizes;  // per-hash-head row counts (the "P_h")
    uint64_t total_rows = 0;       // max(offset + vocab_size): rows in the table
};

struct ModelSpec {
    // --- identity / global ----------------------------------------------------
    std::string arch;              // general.architecture ("qwen4exp")
    uint32_t n_layers = 0;        // qwen4exp.block_count - nextn_predict_layers (main forward blocks)
    uint32_t n_layers_nextn = 0;  // qwen4exp.nextn_predict_layers (trailing MTP draft blocks)
    uint32_t hidden = 0;           // qwen4exp.embedding_length
    uint32_t vocab = 0;            // tokenizer.ggml.tokens count (validated vs token_embd)
    uint32_t ctx_train = 0;        // qwen4exp.context_length
    float    rms_eps = 0;          // qwen4exp.attention.layer_norm_rms_epsilon
    int64_t  eos_token_id = 0;     // tokenizer.ggml.eos_token_id
    int64_t  bos_token_id = 0;     // tokenizer.ggml.bos_token_id
    bool     has_output = false;   // untied lm_head (output.weight present)
    bool     tied_output = false;  // output.weight absent -> share token_embd

    // --- QSA (full attention layers) -----------------------------------------
    uint32_t qsa_heads = 0;        // qwen4exp.attention.head_count
    uint32_t qsa_kv_heads = 0;     // qwen4exp.attention.head_count_kv
    uint32_t qsa_head_dim = 0;     // qwen4exp.attention.key_length (== value_length)
    uint32_t qsa_head_dim_v = 0;   // qwen4exp.attention.value_length
    uint32_t indexer_heads = 0;    // qwen4exp.attention.indexer.head_count
    uint32_t indexer_dim = 0;      // qwen4exp.attention.indexer.key_length
    uint32_t indexer_top_k = 0;    // qwen4exp.attention.indexer.top_k (in tokens)
    uint32_t rope_dims = 0;        // qwen4exp.rope.dimension_count
    double   rope_theta = 0;       // qwen4exp.rope.freq_base
    std::array<int32_t, 4> rope_sections = {0, 0, 0, 0}; // qwen4exp.rope.dimension_sections

    // --- GDN (linear attention layers) ---------------------------------------
    uint32_t gdn_head_dim = 0;     // qwen4exp.ssm.state_size
    uint32_t gdn_qk_heads = 0;     // qwen4exp.ssm.group_count
    uint32_t gdn_v_heads = 0;      // qwen4exp.ssm.time_step_rank
    uint32_t gdn_conv_kernel = 0; // qwen4exp.ssm.conv_kernel
    // derived (llama.cpp qwen4exp.cpp:199-204)
    uint64_t gdn_key_dim = 0;      // head_dim * qk_heads
    uint64_t gdn_value_dim = 0;    // head_dim * v_heads
    uint64_t gdn_conv_dim = 0;     // key_dim * 2 + value_dim

    // --- MoE ------------------------------------------------------------------
    uint32_t n_experts = 0;        // qwen4exp.expert_count
    uint32_t n_experts_used = 0;  // qwen4exp.expert_used_count (top-k)
    uint32_t f_expert = 0;         // qwen4exp.expert_feed_forward_length
    uint32_t f_shared = 0;         // qwen4exp.expert_shared_feed_forward_length

    // --- hyper-connections -----------------------------------------------------
    uint32_t hc_streams = 0;       // qwen4exp.hyper_connection.count
    uint32_t hc_low_rank = 0;      // qwen4exp.hyper_connection.low_rank
    uint64_t hc_dim = 0;           // streams * hidden

    // --- PLE / n-gram table ----------------------------------------------------
    PleSpec ple;

    // --- per-layer layout --------------------------------------------------------
    std::vector<LayerKind> layers;          // size n_layers
    std::vector<uint32_t> compress_ratios;  // size n_layers, QSA block size
    uint32_t n_qsa_layers() const { uint32_t n = 0; for (auto k : layers) if (k == LayerKind::Qsa) ++n; return n; }
    uint32_t n_gdn_layers() const { uint32_t n = 0; for (auto k : layers) if (k == LayerKind::Gdn) ++n; return n; }

    // --- derived QSA dims (llama.cpp qwen4exp.cpp:218-228) ----------------------
    uint64_t qsa_q_dim = 0;   // qsa_heads * head_dim * 2 (q | gate interleaved)
    uint64_t qsa_kv_dim = 0;  // qsa_kv_heads * head_dim
    uint64_t qsa_v_dim = 0;   // qsa_kv_heads * head_dim_v
    // PLE concat dim == hidden (n_heads * head_dim), asserted at build time
};

// Builds the spec from GGUF metadata. `tensors` (may be null, e.g. for a
// synthetic KV set) is used to cross-check vocab and the lm_head tie.
// Throws std::runtime_error with a clear message on any inconsistency.
ModelSpec build_model_spec(const std::vector<GgufKV>& kv,
                           const std::vector<GgufTensorInfo>* tensors);

inline ModelSpec build_model_spec(const GgufFile& f) {
    return build_model_spec(f.kv(), &f.tensors());
}

// Human-readable one-line summary (for logs / ember-inspect).
std::string model_spec_summary(const ModelSpec& s);

} // namespace ember
