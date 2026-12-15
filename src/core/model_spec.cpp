// ModelSpec construction from GGUF `qwen4exp.*` metadata. Mirrors
// llama.cpp src/models/qwen4exp.cpp::load_arch_hparams (pinned tree
// llama.cpp commit 3cf03257), including its validations.
#include "ember/model_spec.h"

#include <algorithm>
#include <cstdio>
#include <sstream>

namespace ember {
namespace {

constexpr uint32_t kMaxPleNgram = 8;   // LLAMA_MAX_PLE_NGRAM
constexpr uint32_t kMaxPleHeads = 16;  // LLAMA_MAX_PLE_HEADS

// Minimal KV lookup over the vector form (the GgufFile's merged KV list).
const GgufValue* lookup(const std::vector<GgufKV>& kv, const std::string& key) {
    for (const auto& e : kv) {
        if (e.key == key) return &e.value;
    }
    return nullptr;
}

[[noreturn]] void missing(const std::string& key) {
    throw std::runtime_error("qwen4exp: missing required GGUF key '" + key + "'");
}

[[noreturn]] void bad(const std::string& key, const std::string& why) {
    throw std::runtime_error("qwen4exp: key '" + key + "' " + why);
}

uint64_t req_u64(const std::vector<GgufKV>& kv, const std::string& key) {
    const GgufValue* v = lookup(kv, key);
    if (!v) missing(key);
    return v->as_u64(key.c_str());
}

double req_f64(const std::vector<GgufKV>& kv, const std::string& key) {
    const GgufValue* v = lookup(kv, key);
    if (!v) missing(key);
    return v->as_f64(key.c_str());
}

const std::vector<GgufValue>& req_array(const std::vector<GgufKV>& kv, const std::string& key) {
    const GgufValue* v = lookup(kv, key);
    if (!v) missing(key);
    return v->as_array(key.c_str());
}

void require_nonzero(const std::string& key, uint64_t value) {
    if (value == 0) bad(key, "must be greater than zero, got 0");
}

std::vector<uint64_t> u64_array(const std::vector<GgufValue>& a) {
    std::vector<uint64_t> out;
    out.reserve(a.size());
    for (const auto& e : a) out.push_back(e.as_u64("array element"));
    return out;
}

} // namespace

ModelSpec build_model_spec(const std::vector<GgufKV>& kv,
                           const std::vector<GgufTensorInfo>* tensors) {
    const std::string A = "qwen4exp";
    ModelSpec s;

    // --- architecture ---------------------------------------------------------
    {
        const GgufValue* v = lookup(kv, "general.architecture");
        if (!v) missing("general.architecture");
        s.arch = v->as_string("general.architecture");
        if (s.arch != "qwen4exp") {
            throw std::runtime_error("ember only implements the 'qwen4exp' architecture, this file is '" +
                                     s.arch + "'");
        }
    }

    const uint32_t n_layer_all = uint32_t(req_u64(kv, A + ".block_count"));
    require_nonzero(A + ".block_count", n_layer_all);
    if (const GgufValue* nx = lookup(kv, A + ".nextn_predict_layers")) {
        s.n_layers_nextn = uint32_t(nx->as_u64((A + ".nextn_predict_layers").c_str()));
    }
    if (s.n_layers_nextn >= n_layer_all) {
        bad(A + ".nextn_predict_layers",
            "value " + std::to_string(s.n_layers_nextn) + " must be < block_count (" +
            std::to_string(n_layer_all) + ")");
    }
    s.n_layers  = n_layer_all - s.n_layers_nextn;
    s.hidden    = uint32_t(req_u64(kv, A + ".embedding_length"));
    require_nonzero(A + ".embedding_length", s.hidden);
    s.ctx_train = uint32_t(req_u64(kv, A + ".context_length"));
    s.rms_eps   = float(req_f64(kv, A + ".attention.layer_norm_rms_epsilon"));

    // --- QSA ------------------------------------------------------------------
    s.qsa_heads     = uint32_t(req_u64(kv, A + ".attention.head_count"));
    s.qsa_kv_heads  = uint32_t(req_u64(kv, A + ".attention.head_count_kv"));
    s.qsa_head_dim  = uint32_t(req_u64(kv, A + ".attention.key_length"));
    s.qsa_head_dim_v = uint32_t(req_u64(kv, A + ".attention.value_length"));
    require_nonzero(A + ".attention.head_count", s.qsa_heads);
    require_nonzero(A + ".attention.head_count_kv", s.qsa_kv_heads);
    require_nonzero(A + ".attention.key_length", s.qsa_head_dim);
    require_nonzero(A + ".attention.value_length", s.qsa_head_dim_v);
    if (s.qsa_kv_heads > s.qsa_heads) {
        bad(A + ".attention.head_count_kv", "is larger than head_count");
    }

    s.indexer_heads = uint32_t(req_u64(kv, A + ".attention.indexer.head_count"));
    s.indexer_dim   = uint32_t(req_u64(kv, A + ".attention.indexer.key_length"));
    s.indexer_top_k = uint32_t(req_u64(kv, A + ".attention.indexer.top_k"));
    require_nonzero(A + ".attention.indexer.head_count", s.indexer_heads);
    require_nonzero(A + ".attention.indexer.key_length", s.indexer_dim);
    require_nonzero(A + ".attention.indexer.top_k", s.indexer_top_k);

    s.rope_dims  = uint32_t(req_u64(kv, A + ".rope.dimension_count"));
    s.rope_theta = req_f64(kv, A + ".rope.freq_base");
    {
        // llama.cpp imposes no sum rule here: in the real flash file the
        // sections [11,11,10,0] sum to 32 while dimension_count is 64 (the
        // mrope text sections collapse to plain 1-D RoPE for text-only use).
        const auto* secs = &req_array(kv, A + ".rope.dimension_sections");
        if (secs->size() > 4) bad(A + ".rope.dimension_sections", "must have at most 4 entries");
        for (size_t i = 0; i < 4; ++i) {
            s.rope_sections[i] = i < secs->size() ? int32_t((*secs)[i].as_u64("rope.dimension_sections")) : 0;
            if (s.rope_sections[i] < 0) {
                bad(A + ".rope.dimension_sections", "entry " + std::to_string(i) + " is negative");
            }
        }
    }

    // --- GDN (llama.cpp reads these as head_dim / n_k_heads / n_v_heads) ------
    s.gdn_head_dim    = uint32_t(req_u64(kv, A + ".ssm.state_size"));
    s.gdn_qk_heads    = uint32_t(req_u64(kv, A + ".ssm.group_count"));
    s.gdn_v_heads     = uint32_t(req_u64(kv, A + ".ssm.time_step_rank"));
    s.gdn_conv_kernel = uint32_t(req_u64(kv, A + ".ssm.conv_kernel"));
    require_nonzero(A + ".ssm.state_size", s.gdn_head_dim);
    require_nonzero(A + ".ssm.group_count", s.gdn_qk_heads);
    require_nonzero(A + ".ssm.time_step_rank", s.gdn_v_heads);
    require_nonzero(A + ".ssm.conv_kernel", s.gdn_conv_kernel);
    s.gdn_key_dim   = uint64_t(s.gdn_head_dim) * s.gdn_qk_heads;
    s.gdn_value_dim = uint64_t(s.gdn_head_dim) * s.gdn_v_heads;
    s.gdn_conv_dim  = s.gdn_key_dim * 2 + s.gdn_value_dim;
    // ssm.inner_size is present in the files but not used for tensor shapes

    // --- MoE -------------------------------------------------------------------
    s.n_experts      = uint32_t(req_u64(kv, A + ".expert_count"));
    s.n_experts_used = uint32_t(req_u64(kv, A + ".expert_used_count"));
    s.f_expert       = uint32_t(req_u64(kv, A + ".expert_feed_forward_length"));
    s.f_shared       = uint32_t(req_u64(kv, A + ".expert_shared_feed_forward_length"));
    require_nonzero(A + ".expert_count", s.n_experts);
    require_nonzero(A + ".expert_used_count", s.n_experts_used);
    require_nonzero(A + ".expert_feed_forward_length", s.f_expert);
    require_nonzero(A + ".expert_shared_feed_forward_length", s.f_shared);
    if (s.n_experts_used > s.n_experts) {
        bad(A + ".expert_used_count", "is larger than expert_count");
    }

    // --- hyper-connections ------------------------------------------------------
    s.hc_streams  = uint32_t(req_u64(kv, A + ".hyper_connection.count"));
    s.hc_low_rank = uint32_t(req_u64(kv, A + ".hyper_connection.low_rank"));
    if (s.hc_streams <= 1) {
        bad(A + ".hyper_connection.count", "must be greater than one, got " + std::to_string(s.hc_streams));
    }
    require_nonzero(A + ".hyper_connection.low_rank", s.hc_low_rank);
    s.hc_dim = uint64_t(s.hc_streams) * s.hidden;

    // --- layer kinds -------------------------------------------------------------
    // qwen4exp.cpp:128-135: attention.recurrent_layers array wins when present;
    // otherwise every full_attention_interval-th layer (1-based) is full attention.
    {
        const GgufValue* recr = lookup(kv, A + ".attention.recurrent_layers");
        std::vector<int8_t> is_recr(s.n_layers, 0);
        uint32_t interval = 0;
        const GgufValue* iv = lookup(kv, A + ".full_attention_interval");
        if (iv) interval = uint32_t(iv->as_u64((A + ".full_attention_interval").c_str()));

        if (recr) {
            const auto& arr = recr->as_array((A + ".attention.recurrent_layers").c_str());
            if (arr.size() != s.n_layers && arr.size() != n_layer_all) {
                bad(A + ".attention.recurrent_layers",
                    "has " + std::to_string(arr.size()) + " entries but block_count is " +
                    std::to_string(n_layer_all) + " (main layers " + std::to_string(s.n_layers) + ")");
            }
            for (uint32_t i = 0; i < s.n_layers; ++i) {
                is_recr[i] = arr[i].as_u64("recurrent_layers element") != 0;
            }
        } else {
            if (iv == 0) {
                missing(A + ".full_attention_interval");
            }
            require_nonzero(A + ".full_attention_interval", interval);
            for (uint32_t i = 0; i < s.n_layers; ++i) {
                is_recr[i] = (i + 1) % interval != 0 ? 1 : 0;
            }
        }

        // compress ratios: qwen4exp.cpp:62; nonzero marks the QSA layers
        const GgufValue* cr = lookup(kv, A + ".attention.compress_ratios");
        if (cr) {
            const auto& arr = cr->as_array((A + ".attention.compress_ratios").c_str());
            if (arr.size() != s.n_layers && arr.size() != n_layer_all) {
                bad(A + ".attention.compress_ratios",
                    "has " + std::to_string(arr.size()) + " entries but block_count is " +
                    std::to_string(n_layer_all) + " (main layers " + std::to_string(s.n_layers) + ")");
            }
            s.compress_ratios.resize(s.n_layers);
            for (uint32_t i = 0; i < s.n_layers; ++i) {
                s.compress_ratios[i] = uint32_t(arr[i].as_u64("compress_ratios element"));
            }
            for (uint32_t i = 0; i < s.n_layers; ++i) {
                const bool qsa_by_ratio = s.compress_ratios[i] > 0;
                const bool qsa_by_layout = is_recr[i] == 0;
                if (qsa_by_ratio != qsa_by_layout) {
                    bad(A + ".attention.compress_ratios",
                        "disagrees with the layer layout at layer " + std::to_string(i) +
                        " (compress_ratios marks " + (qsa_by_ratio ? "full attention" : "linear") +
                        ", the interval/recurrent_layers array marks " +
                        (qsa_by_layout ? "full attention" : "linear") + ")");
                }
            }
        } else {
            // without compress ratios, derive them from the layout so QSA code
            // downstream has one uniform view (ratio 4 is the family default)
            s.compress_ratios.assign(s.n_layers, 0);
            for (uint32_t i = 0; i < s.n_layers; ++i) {
                if (is_recr[i] == 0) s.compress_ratios[i] = 4;
            }
        }

        s.layers.resize(s.n_layers);
        for (uint32_t i = 0; i < s.n_layers; ++i) {
            s.layers[i] = is_recr[i] ? LayerKind::Gdn : LayerKind::Qsa;
        }
        if (s.n_qsa_layers() == 0) {
            throw std::runtime_error("qwen4exp: no full-attention layers in the layout; "
                                     "this engine requires the hybrid QSA/GDN layout");
        }
    }

    // --- derived QSA dims ---------------------------------------------------------
    s.qsa_q_dim  = uint64_t(s.qsa_heads) * s.qsa_head_dim * 2;   // [q | gate] interleaved per head
    s.qsa_kv_dim = uint64_t(s.qsa_kv_heads) * s.qsa_head_dim;
    s.qsa_v_dim  = uint64_t(s.qsa_kv_heads) * s.qsa_head_dim_v;

    // --- PLE / n-gram table ---------------------------------------------------------
    {
        const GgufValue* lv = lookup(kv, A + ".ple.layers");
        if (lv) {
            const auto& layers = lv->as_array((A + ".ple.layers").c_str());
            if (layers.size() != 1) {
                bad(A + ".ple.layers",
                    "lists " + std::to_string(layers.size()) + " layers, but only one PLE layer is supported");
            }
            s.ple.present = true;
            s.ple.layer = uint32_t(layers[0].as_u64("ple.layers element"));
            if (s.ple.layer >= s.n_layers) {
                bad(A + ".ple.layers", "layer " + std::to_string(s.ple.layer) + " is out of range");
            }

            s.ple.ngram_size      = uint32_t(req_u64(kv, A + ".ple.ngram_size"));
            s.ple.heads_per_ngram = uint32_t(req_u64(kv, A + ".ple.heads_per_ngram"));
            s.ple.conv_kernel     = uint32_t(req_u64(kv, A + ".ple.conv_kernel"));
            s.ple.eos_token_id    = int64_t(req_u64(kv, A + ".ple.eos_token_id"));
            if (const GgufValue* im = lookup(kv, A + ".ple.image_token_id")) {
                s.ple.image_token_id = int64_t(im->as_u64((A + ".ple.image_token_id").c_str()));
            }
            s.ple.head_dim = uint32_t(req_u64(kv, A + ".embedding_length_per_layer_input"));
            require_nonzero(A + ".ple.conv_kernel", s.ple.conv_kernel);
            require_nonzero(A + ".embedding_length_per_layer_input", s.ple.head_dim);

            s.ple.n_heads = (s.ple.ngram_size - 1) * s.ple.heads_per_ngram;
            if (s.ple.ngram_size < 2 || s.ple.ngram_size > kMaxPleNgram) {
                bad(A + ".ple.ngram_size", "value " + std::to_string(s.ple.ngram_size) + " is out of range");
            }
            if (s.ple.n_heads == 0 || s.ple.n_heads > kMaxPleHeads) {
                bad(A + ".ple.ngram_size/heads_per_ngram",
                    "head count " + std::to_string(s.ple.n_heads) + " is out of range");
            }
            if (uint64_t(s.ple.n_heads) * s.ple.head_dim != s.hidden) {
                bad(A + ".embedding_length_per_layer_input",
                    "times " + std::to_string(s.ple.n_heads) + " heads is " +
                    std::to_string(uint64_t(s.ple.n_heads) * s.ple.head_dim) +
                    ", but the PLE output must match hidden " + std::to_string(s.hidden));
            }

            const auto* mult = &req_array(kv, A + ".ple.layer_multipliers");
            if (mult->size() < s.ple.ngram_size) {
                bad(A + ".ple.layer_multipliers",
                    "has " + std::to_string(mult->size()) + " entries, but at least " +
                    std::to_string(s.ple.ngram_size) + " are required");
            }
            s.ple.layer_multipliers = u64_array(*mult);

            const auto* offs = &req_array(kv, A + ".ple.head_offsets");
            if (offs->size() < s.ple.n_heads) {
                bad(A + ".ple.head_offsets",
                    "has " + std::to_string(offs->size()) + " entries, but at least " +
                    std::to_string(s.ple.n_heads) + " are required");
            }
            const auto* vocab_sizes = &req_array(kv, A + ".ple.head_vocab_sizes");
            if (vocab_sizes->size() < s.ple.n_heads) {
                bad(A + ".ple.head_vocab_sizes",
                    "has " + std::to_string(vocab_sizes->size()) + " entries, but at least " +
                    std::to_string(s.ple.n_heads) + " are required");
            }
            s.ple.head_offsets    = u64_array(*offs);
            s.ple.head_vocab_sizes = u64_array(*vocab_sizes);
            for (uint32_t h = 0; h < s.ple.n_heads; ++h) {
                if (s.ple.head_vocab_sizes[h] == 0 ||
                    s.ple.head_offsets[h] > INT32_MAX ||
                    s.ple.head_vocab_sizes[h] > INT32_MAX ||
                    s.ple.head_offsets[h] + s.ple.head_vocab_sizes[h] > INT32_MAX) {
                    bad(A + ".ple.head_offsets/head_vocab_sizes",
                        "head " + std::to_string(h) + " range does not fit the int32 row index");
                }
                s.ple.total_rows = std::max<uint64_t>(
                    s.ple.total_rows, s.ple.head_offsets[h] + s.ple.head_vocab_sizes[h]);
            }

            // qwen4exp.cpp:139-142: the PLE conv history rides the recurrent
            // cache, so the PLE layer must be a linear attention layer
            if (s.layers[s.ple.layer] != LayerKind::Gdn) {
                bad(A + ".ple.layers",
                    "layer " + std::to_string(s.ple.layer) + " is not a linear attention (GDN) layer");
            }
        }
    }

    // --- vocab / tokenizer ----------------------------------------------------------
    {
        const GgufValue* toks = lookup(kv, "tokenizer.ggml.tokens");
        if (!toks || toks->type != GgufValueType::ARRAY) {
            missing("tokenizer.ggml.tokens");
        }
        s.vocab = uint32_t(toks->as_array("tokenizer.ggml.tokens").size());
        if (const GgufValue* e = lookup(kv, "tokenizer.ggml.eos_token_id")) {
            s.eos_token_id = int64_t(e->as_u64("tokenizer.ggml.eos_token_id"));
        }
        if (const GgufValue* b = lookup(kv, "tokenizer.ggml.bos_token_id")) {
            s.bos_token_id = int64_t(b->as_u64("tokenizer.ggml.bos_token_id"));
        }
    }

    // --- cross-check against tensors when available ----------------------------------
    if (tensors) {
        const GgufTensorInfo* tok = nullptr;
        const GgufTensorInfo* out = nullptr;
        for (const auto& t : *tensors) {
            if (t.name == "token_embd.weight") tok = &t;
            if (t.name == "output.weight") out = &t;
        }
        if (tok) {
            const uint64_t file_vocab = tok->ne[1];
            if (file_vocab != s.vocab) {
                bad("token_embd.weight",
                    "has " + std::to_string(file_vocab) + " rows but tokenizer.ggml.tokens has " +
                    std::to_string(s.vocab) + " entries");
            }
            if (tok->ne[0] != s.hidden) {
                bad("token_embd.weight", "first dim " + std::to_string(tok->ne[0]) +
                     " does not match " + A + ".embedding_length " + std::to_string(s.hidden));
            }
        }
        s.has_output = out != nullptr;
        s.tied_output = !s.has_output;
        if (out) {
            if (out->ne[0] != s.hidden || out->ne[1] != s.vocab) {
                bad("output.weight", "shape [" + std::to_string(out->ne[0]) + "," +
                     std::to_string(out->ne[1]) + "] does not match [hidden, vocab] = [" +
                     std::to_string(s.hidden) + "," + std::to_string(s.vocab) + "]");
            }
        }
        if (s.ple.present) {
            const GgufTensorInfo* ple = nullptr;
            for (const auto& t : *tensors) {
                if (t.name == "per_layer_token_embd.weight") ple = &t;
            }
            if (ple && ple->ne[1] < s.ple.total_rows) {
                bad("per_layer_token_embd.weight",
                    "has " + std::to_string(ple->ne[1]) + " rows, too few for the PLE head ranges (" +
                    std::to_string(s.ple.total_rows) + ")");
            }
        }
    } else {
        s.has_output = false;
        s.tied_output = true;
    }

    return s;
}

std::string model_spec_summary(const ModelSpec& s) {
    std::ostringstream o;
    char buf[64];
    o << s.arch << " H=" << s.hidden << " L=" << s.n_layers
      << " (" << s.n_gdn_layers() << " GDN + " << s.n_qsa_layers() << " QSA";
    if (s.n_layers_nextn > 0) o << ", +" << s.n_layers_nextn << " MTP";
    o << ")"
      << " vocab=" << s.vocab
      << " ctx=" << s.ctx_train
      << "\n  QSA: " << s.qsa_heads << " q / " << s.qsa_kv_heads << " kv heads, head dim "
      << s.qsa_head_dim << ", q|gate dim " << s.qsa_q_dim
      << ", indexer " << s.indexer_heads << "x" << s.indexer_dim
      << " top_k " << s.indexer_top_k;
    std::snprintf(buf, sizeof(buf), ", rope %u theta %.6g", s.rope_dims, s.rope_theta);
    o << buf;
    o << "\n  GDN: " << s.gdn_qk_heads << " qk / " << s.gdn_v_heads << " v heads, head dim "
      << s.gdn_head_dim << ", conv " << s.gdn_conv_kernel
      << ", key " << s.gdn_key_dim << ", value " << s.gdn_value_dim
      << ", conv_dim " << s.gdn_conv_dim
      << "\n  MoE: " << s.n_experts << " experts top-" << s.n_experts_used
      << ", F=" << s.f_expert << ", shared F=" << s.f_shared
      << "\n  HC: " << s.hc_streams << " streams, low rank " << s.hc_low_rank
      << ", dim " << s.hc_dim
      << "\n  PLE: ";
    if (s.ple.present) {
        o << "layer " << s.ple.layer << ", ngram " << s.ple.ngram_size
          << ", " << s.ple.n_heads << " heads x dim " << s.ple.head_dim
          << ", table rows " << s.ple.total_rows
          << ", conv " << s.ple.conv_kernel;
    } else {
        o << "absent";
    }
    o << "\n  eps " << s.rms_eps << ", eos " << s.eos_token_id
      << ", lm_head " << (s.has_output ? "untied" : "tied");
    return o.str();
}

} // namespace ember
