// Tensor catalog tests: expected-set logic, NVFP4 side tensors, and the
// classification of a synthetic file matching the 35B layout.
#include "ember/model_spec.h"
#include "ember/tensor_catalog.h"

#include "gguf_writer.h"
#include "harness.h"

#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

// Reuse the 35B KV builder from test_model_spec.cpp by including it is not
// possible (it has main()); duplicate the small builder here.
using ember::GgufKV;
using ember::GgufValue;

GgufValue v_u64(uint64_t x) {
    GgufValue v;
    v.type = ember::GgufValueType::UINT64;
    v.u = x;
    v.f = double(x);
    return v;
}
GgufValue v_f64(double x) {
    GgufValue v;
    v.type = ember::GgufValueType::FLOAT64;
    v.f = x;
    return v;
}
GgufValue v_str(const std::string& s) {
    GgufValue v;
    v.type = ember::GgufValueType::STRING;
    v.s = s;
    return v;
}
GgufValue v_arr_u64(const std::vector<uint64_t>& xs) {
    GgufValue v;
    v.type = ember::GgufValueType::ARRAY;
    v.array_type = ember::GgufValueType::UINT64;
    for (uint64_t x : xs) v.arr.push_back(v_u64(x));
    return v;
}
GgufValue v_arr_str(const std::vector<std::string>& xs) {
    GgufValue v;
    v.type = ember::GgufValueType::ARRAY;
    v.array_type = ember::GgufValueType::STRING;
    for (const auto& x : xs) v.arr.push_back(v_str(x));
    return v;
}
void kv(std::vector<GgufKV>& out, const std::string& k, GgufValue v) {
    out.push_back(GgufKV{k, std::move(v)});
}

// A tiny spec: 4 layers (3 GDN + 1 QSA), 8 experts top-2, PLE on layer 1.
// Everything is small so a full synthetic GGUF is cheap to build.
ember::ModelSpec make_tiny_spec() {
    const std::string A = "qwen4exp";
    std::vector<GgufKV> k;
    kv(k, "general.architecture", v_str("qwen4exp"));
    kv(k, A + ".block_count", v_u64(4));
    kv(k, A + ".embedding_length", v_u64(64));
    kv(k, A + ".context_length", v_u64(512));
    kv(k, A + ".attention.layer_norm_rms_epsilon", v_f64(1e-6));
    kv(k, A + ".attention.head_count", v_u64(2));
    kv(k, A + ".attention.head_count_kv", v_u64(1));
    kv(k, A + ".attention.key_length", v_u64(32));
    kv(k, A + ".attention.value_length", v_u64(32));
    kv(k, A + ".attention.indexer.head_count", v_u64(2));
    kv(k, A + ".attention.indexer.key_length", v_u64(16));
    kv(k, A + ".attention.indexer.top_k", v_u64(64));
    kv(k, A + ".rope.dimension_count", v_u64(8));
    kv(k, A + ".rope.freq_base", v_f64(10000.0));
    kv(k, A + ".rope.dimension_sections", v_arr_u64({4, 4, 0, 0}));
    kv(k, A + ".ssm.state_size", v_u64(16));
    kv(k, A + ".ssm.group_count", v_u64(2));
    kv(k, A + ".ssm.time_step_rank", v_u64(3));
    kv(k, A + ".ssm.conv_kernel", v_u64(4));
    kv(k, A + ".ssm.inner_size", v_u64(48));
    kv(k, A + ".expert_count", v_u64(8));
    kv(k, A + ".expert_used_count", v_u64(2));
    kv(k, A + ".expert_feed_forward_length", v_u64(16));
    kv(k, A + ".expert_shared_feed_forward_length", v_u64(16));
    kv(k, A + ".hyper_connection.count", v_u64(4));
    kv(k, A + ".hyper_connection.low_rank", v_u64(8));
    {
        std::vector<uint64_t> ratios(4, 0);
        ratios[3] = 4;
        kv(k, A + ".attention.compress_ratios", v_arr_u64(ratios));
    }
    kv(k, A + ".full_attention_interval", v_u64(4));
    kv(k, A + ".ple.layers", v_arr_u64({1}));
    kv(k, A + ".ple.ngram_size", v_u64(3));
    kv(k, A + ".ple.heads_per_ngram", v_u64(8));
    kv(k, A + ".ple.conv_kernel", v_u64(4));
    kv(k, A + ".ple.eos_token_id", v_u64(7));
    kv(k, A + ".embedding_length_per_layer_input", v_u64(2)); // 16 heads * 2 = 32... see below
    // 16 heads x head_dim must equal hidden 64 -> head_dim = 4
    for (auto& e : k) {
        if (e.key == A + ".embedding_length_per_layer_input") e.value = v_u64(4);
    }
    kv(k, A + ".ple.layer_multipliers", v_arr_u64({12345, 67890, 111213}));
    {
        std::vector<uint64_t> offs, voc;
        for (uint64_t h = 0; h < 16; ++h) {
            offs.push_back(h * 1000);
            voc.push_back(1000);
        }
        kv(k, A + ".ple.head_offsets", v_arr_u64(offs));
        kv(k, A + ".ple.head_vocab_sizes", v_arr_u64(voc));
    }
    kv(k, "tokenizer.ggml.tokens", v_arr_str({"a", "b", "c", "d", "e", "f", "g", "h"}));
    kv(k, "tokenizer.ggml.eos_token_id", v_u64(7));
    kv(k, "tokenizer.ggml.bos_token_id", v_u64(0));
    return ember::build_model_spec(k, nullptr);
}

// Writes a full synthetic GGUF for the tiny spec, with optional per-class
// tweaks controlled by the caller.
struct TinyGgufResult {
    std::string path;
    std::vector<ember::GgufTensorInfo>* out_infos = nullptr;
};

EMBER_TEST(catalog_tiny_full_match) {
    const ember::ModelSpec spec = make_tiny_spec();
    const auto want = ember::expected_tensors(spec);

    // sanity of the expected set itself:
    // global 6 (token_embd, output, output_hc_{norm,down,up}, per_layer_token_embd)
    // per GDN layer 8 HC + 9 gdn + 8 moe; per QSA layer 8 HC + 10 qsa + 8 moe;
    // PLE adds 6 on layer 1.
    ember_test::expect_eq(want.size(), size_t(6 + 3 * 25 + 26 + 6), "expected set size");
    // count by class
    size_t n_expert = 0, n_control = 0, n_dense = 0, n_norm = 0, n_head = 0,
           n_embd = 0, n_ngram = 0;
    for (const auto& e : want) {
        switch (e.cls) {
        case ember::TensorClass::Expert: ++n_expert; break;
        case ember::TensorClass::Control: ++n_control; break;
        case ember::TensorClass::DenseGpu: ++n_dense; break;
        case ember::TensorClass::NormSmall: ++n_norm; break;
        case ember::TensorClass::Head: ++n_head; break;
        case ember::TensorClass::TokenEmbd: ++n_embd; break;
        case ember::TensorClass::NgramTable: ++n_ngram; break;
        default: break;
        }
    }
    // 4 layers: 8 HC + (GDN 9 | QSA 10) + 8 MoE + PLE(6) on layer 1
    ember_test::expect_eq(n_expert, size_t(4 * 3), "3 expert tensors per layer");
    // control: 4x(8 HC + 2 routers) + gdn alpha/beta x3 + PLE 6
    ember_test::expect_eq(n_control, size_t(4 * 10 + 6 + 6), "HC + routers + ssm ctrl + PLE");
    // head: output + output_hc_{norm,down,up}
    ember_test::expect_eq(n_head, size_t(4), "lm_head + final HC trio");
    ember_test::expect_eq(n_ngram, size_t(1), "one n-gram table");
    ember_test::expect_eq(n_embd, size_t(1), "token_embd");
    // dense: gdn 4x3 (qkv, gate, conv, out) + qsa 6 + shexp 3x4
    ember_test::expect_eq(n_dense, size_t(3 * 4 + 6 + 4 * 3), "dense projections");
    // norm_small: gdn (dt bias, a, norm) x3 + qsa (q/k norm, idx q/k norm)
    ember_test::expect_eq(n_norm, size_t(3 * 3 + 4), "small norms");

    // fabricate matching tensor infos directly (no file needed for the matcher)
    std::vector<ember::GgufTensorInfo> infos;
    for (const auto& e : want) {
        ember::GgufTensorInfo t;
        t.name = e.name;
        t.n_dims = e.n_dims;
        for (uint32_t d = 0; d < 4; ++d) t.ne[d] = e.ne[d];
        t.ggml_type_id = uint32_t(ember::GgmlType::F32);
        t.nbytes = ember::ggml_nbytes(ember::GgmlType::F32, t.ne);
        infos.push_back(std::move(t));
    }
    // output.weight is optional in want but included above (untied)
    const ember::Catalog cat = ember::build_catalog(spec, infos);
    ember_test::expect_true(cat.ok(), "full match ok");
    ember_test::expect_eq(cat.missing.size(), size_t(0), "no missing");
    ember_test::expect_eq(cat.shape_mismatch.size(), size_t(0), "no shape errors");
    ember_test::expect_eq(cat.unexpected.size(), size_t(0), "no unexpected");
    ember_test::expect_eq(cat.matched, want.size(), "all matched");
}

EMBER_TEST(catalog_reports_missing_and_shape) {
    const ember::ModelSpec spec = make_tiny_spec();
    const auto want = ember::expected_tensors(spec);
    std::vector<ember::GgufTensorInfo> infos;
    for (const auto& e : want) {
        if (e.name == "blk.2.attn_qkv.weight") continue; // drop one: missing
        ember::GgufTensorInfo t;
        t.name = e.name;
        t.n_dims = e.n_dims;
        for (uint32_t d = 0; d < 4; ++d) t.ne[d] = e.ne[d];
        if (e.name == "blk.0.attn_qkv.weight") t.ne[1] = t.ne[1] + 1; // shape error
        t.ggml_type_id = uint32_t(ember::GgmlType::F32);
        t.nbytes = ember::ggml_nbytes(ember::GgmlType::F32, t.ne);
        infos.push_back(std::move(t));
    }
    const ember::Catalog cat = ember::build_catalog(spec, infos);
    ember_test::expect_true(!cat.ok(), "not ok");
    ember_test::expect_eq(cat.missing.size(), size_t(1), "one missing");
    ember_test::expect_eq_str(cat.missing[0].name, "blk.2.attn_qkv.weight", "missing name");
    ember_test::expect_eq(cat.shape_mismatch.size(), size_t(1), "one shape error");
    ember_test::expect_eq_str(cat.shape_mismatch[0].name, "blk.0.attn_qkv.weight", "shape name");
    ember_test::expect_eq(cat.unexpected.size(), size_t(0), "nothing unexpected");
}

EMBER_TEST(catalog_tied_head_optional) {
    const ember::ModelSpec spec = make_tiny_spec();
    const auto want = ember::expected_tensors(spec);
    std::vector<ember::GgufTensorInfo> infos;
    for (const auto& e : want) {
        if (e.name == "output.weight") continue; // tied embeddings: absent, fine
        ember::GgufTensorInfo t;
        t.name = e.name;
        t.n_dims = e.n_dims;
        for (uint32_t d = 0; d < 4; ++d) t.ne[d] = e.ne[d];
        t.ggml_type_id = uint32_t(ember::GgmlType::F32);
        t.nbytes = ember::ggml_nbytes(ember::GgmlType::F32, t.ne);
        infos.push_back(std::move(t));
    }
    const ember::Catalog cat = ember::build_catalog(spec, infos);
    ember_test::expect_true(cat.ok(), "tied model ok without output.weight");
}

EMBER_TEST(catalog_flat_norms_accepted) {
    // norms may be stored flat [hc*H] (the real flash GGUF does this)
    const ember::ModelSpec spec = make_tiny_spec();
    const auto want = ember::expected_tensors(spec);
    std::vector<ember::GgufTensorInfo> infos;
    for (const auto& e : want) {
        ember::GgufTensorInfo t;
        t.name = e.name;
        if (e.allow_flat) {
            t.n_dims = 1;
            t.ne[0] = e.ne[0] * e.ne[1];
            t.ne[1] = 1;
        } else {
            t.n_dims = e.n_dims;
            for (uint32_t d = 0; d < 4; ++d) t.ne[d] = e.ne[d];
        }
        t.ggml_type_id = uint32_t(ember::GgmlType::F32);
        t.nbytes = ember::ggml_nbytes(ember::GgmlType::F32, t.ne);
        infos.push_back(std::move(t));
    }
    const ember::Catalog cat = ember::build_catalog(spec, infos);
    ember_test::expect_true(cat.ok(), "flat norms accepted");
}

EMBER_TEST(catalog_nvfp4_side_tensors) {
    const ember::ModelSpec spec = make_tiny_spec();
    const auto want = ember::expected_tensors(spec);
    std::vector<ember::GgufTensorInfo> infos;
    for (const auto& e : want) {
        ember::GgufTensorInfo t;
        t.name = e.name;
        t.n_dims = e.n_dims;
        for (uint32_t d = 0; d < 4; ++d) t.ne[d] = e.ne[d];
        t.ggml_type_id = uint32_t(ember::GgmlType::F32);
        t.nbytes = ember::ggml_nbytes(ember::GgmlType::F32, t.ne);
        infos.push_back(std::move(t));
    }
    // converter side tensors (conversion/base.py _flush_nvfp4_experts, read back via
    // llama.cpp tn(X, "scale") => blk.N.ffn_gate_exps.scale — the suffix REPLACES
    // ".weight"): per-expert f32 vectors
    {
        ember::GgufTensorInfo t;
        t.name = "blk.0.ffn_gate_exps.scale";
        t.n_dims = 1;
        t.ne[0] = spec.n_experts;
        t.ggml_type_id = uint32_t(ember::GgmlType::F32);
        t.nbytes = spec.n_experts * 4;
        infos.push_back(t);
        t.name = "blk.0.ffn_gate_exps.input_scale";
        infos.push_back(t);
    }
    const ember::Catalog cat = ember::build_catalog(spec, infos);
    ember_test::expect_true(cat.ok(), "side tensors do not spoil the catalog");
    const auto& side = cat.by_class[size_t(ember::TensorClass::Nvfp4ScaleSide)];
    ember_test::expect_eq(side.count, uint32_t(2), "two side tensors");
    ember_test::expect_eq(side.bytes, uint64_t(2) * spec.n_experts * 4, "side bytes");
    ember_test::expect_eq(cat.unexpected.size(), size_t(0), "side tensors are not 'unexpected'");

    // a side tensor with the wrong length is a shape error
    {
        ember::GgufTensorInfo t;
        t.name = "blk.1.ffn_up_exps.scale";
        t.n_dims = 1;
        t.ne[0] = spec.n_experts + 1; // wrong
        t.ggml_type_id = uint32_t(ember::GgmlType::F32);
        t.nbytes = (spec.n_experts + 1) * 4;
        infos.push_back(t);
    }
    const ember::Catalog cat2 = ember::build_catalog(spec, infos);
    ember_test::expect_eq(cat2.shape_mismatch.size(), size_t(1), "bad side length flagged");
    ember_test::expect_eq_str(cat2.shape_mismatch[0].name, "blk.1.ffn_up_exps.scale",
                              "flagged name");
}

EMBER_TEST(catalog_unknown_tensor_reported) {
    const ember::ModelSpec spec = make_tiny_spec();
    const auto want = ember::expected_tensors(spec);
    std::vector<ember::GgufTensorInfo> infos;
    for (const auto& e : want) {
        ember::GgufTensorInfo t;
        t.name = e.name;
        t.n_dims = e.n_dims;
        for (uint32_t d = 0; d < 4; ++d) t.ne[d] = e.ne[d];
        t.ggml_type_id = uint32_t(ember::GgmlType::F32);
        t.nbytes = ember::ggml_nbytes(ember::GgmlType::F32, t.ne);
        infos.push_back(std::move(t));
    }
    ember::GgufTensorInfo mtp;
    mtp.name = "mtp.fc_embedding.weight";
    mtp.n_dims = 2;
    mtp.ne[0] = 64;
    mtp.ne[1] = 64;
    mtp.ggml_type_id = uint32_t(ember::GgmlType::F32);
    mtp.nbytes = 64 * 64 * 4;
    infos.push_back(mtp);

    const ember::Catalog cat = ember::build_catalog(spec, infos);
    // unknown tensors are tolerated (reported), and do not fail the catalog
    ember_test::expect_eq(cat.unexpected.size(), size_t(1), "mtp reported");
    ember_test::expect_eq_str(cat.unexpected[0].name, "mtp.fc_embedding.weight", "mtp name");
    ember_test::expect_true(cat.ok(), "unknown tensors are not fatal");
}

EMBER_TEST(catalog_quant_histogram) {
    const ember::ModelSpec spec = make_tiny_spec();
    const auto want = ember::expected_tensors(spec);
    std::vector<ember::GgufTensorInfo> infos;
    size_t f32_count = 0, q8_count = 0;
    for (const auto& e : want) {
        ember::GgufTensorInfo t;
        t.name = e.name;
        t.n_dims = e.n_dims;
        for (uint32_t d = 0; d < 4; ++d) t.ne[d] = e.ne[d];
        const bool is_expert = e.cls == ember::TensorClass::Expert;
        t.ggml_type_id = uint32_t(is_expert ? ember::GgmlType::Q8_0 : ember::GgmlType::F32);
        t.nbytes = ember::ggml_nbytes(static_cast<ember::GgmlType>(t.ggml_type_id), t.ne);
        is_expert ? ++q8_count : ++f32_count;
        infos.push_back(std::move(t));
    }
    const ember::Catalog cat = ember::build_catalog(spec, infos);
    ember_test::expect_eq(cat.quant_hist.size(), size_t(2), "two quant types");
    // histogram sorted by bytes, descending; with these tiny dims the F32
    // dense tensors outweigh the Q8_0 experts, so only check the invariants
    uint64_t prev_bytes = UINT64_MAX;
    bool found_q8 = false;
    uint32_t hist_q8_count = 0;
    for (const auto& q : cat.quant_hist) {
        ember_test::expect_true(q.bytes <= prev_bytes, "histogram sorted by bytes");
        prev_bytes = q.bytes;
        if (q.type == ember::GgmlType::Q8_0) {
            found_q8 = true;
            hist_q8_count = q.count;
        }
    }
    ember_test::expect_true(found_q8, "Q8_0 in histogram");
    ember_test::expect_eq(hist_q8_count, q8_count, "histogram Q8_0 count matches generation");
    ember_test::expect_eq(hist_q8_count, uint32_t(12), "12 expert tensors at Q8_0");
    uint32_t total_count = 0;
    for (const auto& q : cat.quant_hist) total_count += q.count;
    ember_test::expect_eq(total_count, uint32_t(infos.size()), "histogram counts all tensors");
}

EMBER_TEST(catalog_fitq_tensor_descs) {
    const ember::ModelSpec spec = make_tiny_spec();
    const auto want = ember::expected_tensors(spec);
    std::vector<ember::TensorDesc> descs;
    for (const auto& e : want) {
        if (e.name == "per_layer_token_embd.weight") {
            for (uint32_t sh = 0; sh < 2; ++sh) {
                ember::TensorDesc td;
                td.name = "per_layer_token_embd.shard_" + std::to_string(sh) + ".weight";
                td.n_dims = 2;
                td.ne[0] = spec.hc_dim;
                td.ne[1] = 1000;
                td.codec = ember::WeightCodec::FitqInt8Row;
                td.nbytes = 1000 * spec.hc_dim;
                td.aux_bytes = 2000;
                descs.push_back(std::move(td));
            }
            continue;
        }
        if (e.name.find(".ffn_gate_exps.weight") != std::string::npos) {
            const uint32_t l = uint32_t(std::strtoul(e.name.substr(4).c_str(), nullptr, 10));
            for (uint32_t ex = 0; ex < spec.n_experts; ++ex) {
                ember::TensorDesc gu, dn;
                gu.name = "blk." + std::to_string(l) + ".exp." + std::to_string(ex) + ".gate_up.weight";
                gu.n_dims = 2;
                gu.ne[0] = spec.hidden;
                gu.ne[1] = 2 * spec.f_expert;
                gu.codec = ember::WeightCodec::FitqT4;
                gu.nbytes = 512;
                gu.aux_bytes = 64;
                dn.name = "blk." + std::to_string(l) + ".exp." + std::to_string(ex) + ".down.weight";
                dn.n_dims = 2;
                dn.ne[0] = spec.f_expert;
                dn.ne[1] = spec.hidden;
                dn.codec = ember::WeightCodec::FitqT3;
                dn.nbytes = 256;
                dn.aux_bytes = 32;
                descs.push_back(std::move(gu));
                descs.push_back(std::move(dn));
            }
            continue;
        }
        if (e.name.find(".ffn_up_exps.weight") != std::string::npos ||
            e.name.find(".ffn_down_exps.weight") != std::string::npos ||
            e.name.find(".indexer.k_proj.weight") != std::string::npos) {
            continue;
        }
        if (e.name.find(".indexer.q_proj.weight") != std::string::npos) {
            const uint32_t l = uint32_t(std::strtoul(e.name.substr(4).c_str(), nullptr, 10));
            ember::TensorDesc qk;
            qk.name = "blk." + std::to_string(l) + ".indexer.qk_proj.weight";
            qk.n_dims = 2;
            qk.ne[0] = spec.hidden;
            qk.ne[1] = uint64_t(spec.indexer_heads + 1) * spec.indexer_dim;
            qk.codec = ember::WeightCodec::FitqPlain8;
            qk.nbytes = 1024;
            descs.push_back(std::move(qk));
            continue;
        }
        ember::TensorDesc td;
        td.name = e.name;
        td.codec = ember::WeightCodec::BF16;
        if (e.name.find("conv1d.weight") != std::string::npos) {
            td.n_dims = 3;
            td.ne[0] = e.ne[0];
            td.ne[1] = 1;
            td.ne[2] = e.ne[1];
        } else {
            td.n_dims = e.n_dims;
            for (uint32_t d = 0; d < 4; ++d) td.ne[d] = e.ne[d];
        }
        td.nbytes = 64;
        descs.push_back(std::move(td));
    }
    // Ignored vision & ple_hash metadata tensors
    ember::TensorDesc vis;
    vis.name = "model.visual.blocks.0.attn.qkv.weight";
    vis.role = "vision";
    vis.n_dims = 2;
    vis.ne[0] = 64;
    vis.ne[1] = 64;
    vis.codec = ember::WeightCodec::FitqInt8Row;
    vis.nbytes = 4096;
    descs.push_back(vis);

    ember::TensorDesc ph;
    ph.name = "blk.1.ple_hash.layer_multipliers";
    ph.role = "text";
    ph.n_dims = 1;
    ph.ne[0] = 3;
    ph.codec = ember::WeightCodec::I64;
    ph.nbytes = 24;
    descs.push_back(ph);

    const ember::Catalog cat = ember::build_catalog(spec, descs);
    ember_test::expect_true(cat.ok(), "FITQ TensorDesc catalog ok");
    ember_test::expect_eq(cat.unexpected.size(), size_t(0), "vision & ple_hash not reported unexpected");
    ember_test::expect_eq(cat.matched, want.size(), "all expected matched via FITQ equivalents");
}

EMBER_TEST(preflight_role_type_checks) {
    const ember::ModelSpec spec = make_tiny_spec();
    const auto want = ember::expected_tensors(spec);

    // Synthetic TensorDesc set from the expected list (F32 by default),
    // with per-tensor type overrides and optional drops.
    const auto make_descs = [&](const std::map<std::string, ember::GgmlType>& types,
                                bool drop_output) {
        std::vector<ember::TensorDesc> descs;
        for (const auto& e : want) {
            if (drop_output && e.name == "output.weight") continue;
            ember::TensorDesc td;
            td.name = e.name;
            td.n_dims = e.n_dims;
            for (uint32_t d = 0; d < 4; ++d) td.ne[d] = e.ne[d];
            const auto it = types.find(e.name);
            td.codec = ember::codec_from_ggml(it == types.end() ? ember::GgmlType::F32 : it->second);
            descs.push_back(std::move(td));
        }
        return descs;
    };
    const auto throws_with = [&](const std::vector<ember::TensorDesc>& descs,
                                 const std::string& needle) {
        try {
            ember::preflight_tensor_formats(spec, descs);
        } catch (const std::runtime_error& e) {
            return std::string(e.what()).find(needle) != std::string::npos;
        }
        return false;
    };

    // supported GPU types pass for dense + expert + head roles
    {
        const auto descs = make_descs({{"blk.0.attn_gate.weight", ember::GgmlType::Q8_0},
                                       {"blk.0.ffn_gate_exps.weight", ember::GgmlType::Q8_0},
                                       {"token_embd.weight", ember::GgmlType::Q8_0},
                                       {"output.weight", ember::GgmlType::Q8_0}},
                                      /*drop_output=*/false);
        bool threw = false;
        try {
            ember::preflight_tensor_formats(spec, descs);
        } catch (...) {
            threw = true;
        }
        ember_test::expect_true(!threw, "Q8_0 dense/expert/head pass");
    }

    // Q4_0 dense/expert are rejected, with ALL offenders in one message
    {
        const auto descs = make_descs({{"blk.1.attn_qkv.weight", ember::GgmlType::Q4_0},
                                       {"blk.2.ffn_down_exps.weight", ember::GgmlType::Q4_0}},
                                      false);
        ember_test::expect_true(throws_with(descs, "blk.1.attn_qkv.weight"), "dense offender named");
        ember_test::expect_true(throws_with(descs, "blk.2.ffn_down_exps.weight"), "expert offender named");
        ember_test::expect_true(throws_with(descs, "Q4_0"), "offending type named");
        ember_test::expect_true(throws_with(descs, "dense_gpu"), "dense role named");
        ember_test::expect_true(throws_with(descs, "expert"), "expert role named");
    }

    // Q4_0 control/norm/router/PLE-conv tensors pass (CPU-dequantized)
    {
        const auto descs = make_descs({{"blk.0.hc_attn_norm.weight", ember::GgmlType::Q4_0},
                                       {"blk.0.ffn_gate_inp.weight", ember::GgmlType::Q4_0},
                                       {"blk.1.ple_conv1d.weight", ember::GgmlType::Q4_0},
                                       {"blk.3.attn_q_norm.weight", ember::GgmlType::Q4_0}},
                                      false);
        bool threw = false;
        try {
            ember::preflight_tensor_formats(spec, descs);
        } catch (...) {
            threw = true;
        }
        ember_test::expect_true(!threw, "Q4_0 control/norm/router/ple_conv pass");
    }

    // tied token_embd doubles as lm_head: Q4_0 rejected only when tied
    {
        const auto untied = make_descs({{"token_embd.weight", ember::GgmlType::Q4_0},
                                        {"output.weight", ember::GgmlType::Q8_0}},
                                       false);
        bool threw = false;
        try {
            ember::preflight_tensor_formats(spec, untied);
        } catch (...) {
            threw = true;
        }
        ember_test::expect_true(!threw, "untied Q4_0 token_embd passes (dequant)");

        const auto tied = make_descs({{"token_embd.weight", ember::GgmlType::Q4_0}}, true);
        ember_test::expect_true(throws_with(tied, "token_embd.weight"), "tied Q4_0 token_embd rejected");
    }
}

} // namespace

int main() { return ember_test::run_all(); }
