// ModelSpec tests: the synthetic Qwen4-35B-A3B KV set (there is no local 35B
// GGUF) and the validation error paths.
#include "ember/gguf.h"
#include "ember/model_spec.h"

#include "harness.h"

#include <cstdio>
#include <string>
#include <vector>

namespace {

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
    v.arr.reserve(xs.size());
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

// The 35B values from docs/BUILD_PLAN.md / the task brief:
//   H=2048, 40 layers, 256 experts top-8, F=512, shared 512, HC low rank 256,
//   GDN V heads 32 / QK heads 16, QSA 16 q / 2 kv heads, head dim 256,
//   PLE row dim 128, ngram base 10M, ctx 1048576.
std::vector<GgufKV> kv_35b() {
    const std::string A = "qwen4exp";
    std::vector<GgufKV> k;

    kv(k, "general.architecture", v_str("qwen4exp"));
    kv(k, A + ".block_count", v_u64(40));
    kv(k, A + ".embedding_length", v_u64(2048));
    kv(k, A + ".context_length", v_u64(1048576));
    kv(k, A + ".attention.layer_norm_rms_epsilon", v_f64(1e-6));

    // QSA
    kv(k, A + ".attention.head_count", v_u64(16));
    kv(k, A + ".attention.head_count_kv", v_u64(2));
    kv(k, A + ".attention.key_length", v_u64(256));
    kv(k, A + ".attention.value_length", v_u64(256));
    kv(k, A + ".attention.indexer.head_count", v_u64(4));
    kv(k, A + ".attention.indexer.key_length", v_u64(128));
    kv(k, A + ".attention.indexer.top_k", v_u64(2048));
    kv(k, A + ".rope.dimension_count", v_u64(64));
    kv(k, A + ".rope.freq_base", v_f64(10000000.0));
    kv(k, A + ".rope.dimension_sections", v_arr_u64({11, 11, 10, 0}));

    // GDN
    kv(k, A + ".ssm.state_size", v_u64(128));
    kv(k, A + ".ssm.group_count", v_u64(16));
    kv(k, A + ".ssm.time_step_rank", v_u64(32)); // V heads = 32 on the 35B
    kv(k, A + ".ssm.conv_kernel", v_u64(4));
    kv(k, A + ".ssm.inner_size", v_u64(4096));

    // MoE
    kv(k, A + ".expert_count", v_u64(256));
    kv(k, A + ".expert_used_count", v_u64(8));
    kv(k, A + ".expert_feed_forward_length", v_u64(512));
    kv(k, A + ".expert_shared_feed_forward_length", v_u64(512));

    // HC
    kv(k, A + ".hyper_connection.count", v_u64(4));
    kv(k, A + ".hyper_connection.low_rank", v_u64(256));

    // layout: 10 x (3 GDN + 1 QSA); compress ratios mark the QSA layers
    {
        std::vector<uint64_t> ratios(40, 0);
        for (uint32_t i = 3; i < 40; i += 4) ratios[i] = 4;
        kv(k, A + ".attention.compress_ratios", v_arr_u64(ratios));
    }
    kv(k, A + ".full_attention_interval", v_u64(4));

    // PLE: 16 heads x 128 dim = 2048; ngram base 10M
    kv(k, A + ".ple.layers", v_arr_u64({1}));
    kv(k, A + ".ple.ngram_size", v_u64(3));
    kv(k, A + ".ple.heads_per_ngram", v_u64(8));
    kv(k, A + ".ple.conv_kernel", v_u64(4));
    kv(k, A + ".ple.eos_token_id", v_u64(248044));
    kv(k, A + ".ple.image_token_id", v_u64(248056));
    kv(k, A + ".embedding_length_per_layer_input", v_u64(128));
    kv(k, A + ".ple.layer_multipliers", v_arr_u64({23703573157769, 20109073645365, 8052911324071}));
    {
        std::vector<uint64_t> offs, voc;
        for (uint64_t h = 0; h < 16; ++h) {
            offs.push_back(h * 10000003);
            voc.push_back(10000003);
        }
        kv(k, A + ".ple.head_offsets", v_arr_u64(offs));
        kv(k, A + ".ple.head_vocab_sizes", v_arr_u64(voc));
    }

    // tokenizer (dummy vocab of the right size is not needed for a KV-only
    // spec build: the spec reads the token count)
    kv(k, "tokenizer.ggml.tokens", v_arr_str(std::vector<std::string>(8, "<x>")));
    kv(k, "tokenizer.ggml.eos_token_id", v_u64(248046));
    kv(k, "tokenizer.ggml.bos_token_id", v_u64(248044));

    return k;
}

EMBER_TEST(spec_35b_derived_values) {
    const auto k = kv_35b();
    const ember::ModelSpec s = ember::build_model_spec(k, nullptr);

    // --- raw fields ---------------------------------------------------------
    ember_test::expect_eq(s.n_layers, 40u, "35B layers");
    ember_test::expect_eq(s.hidden, 2048u, "35B hidden");
    ember_test::expect_eq(s.ctx_train, 1048576u, "35B ctx");
    ember_test::expect_eq(s.n_experts, 256u, "35B experts");
    ember_test::expect_eq(s.n_experts_used, 8u, "35B top-k");
    ember_test::expect_eq(s.f_expert, 512u, "35B F");
    ember_test::expect_eq(s.f_shared, 512u, "35B shared F");
    ember_test::expect_eq(s.hc_streams, 4u, "35B hc streams");
    ember_test::expect_eq(s.hc_low_rank, 256u, "35B hc low rank");
    ember_test::expect_eq(s.qsa_heads, 16u, "35B qsa q heads");
    ember_test::expect_eq(s.qsa_kv_heads, 2u, "35B qsa kv heads");
    ember_test::expect_eq(s.qsa_head_dim, 256u, "35B head dim");
    ember_test::expect_eq(s.gdn_qk_heads, 16u, "35B gdn qk heads");
    ember_test::expect_eq(s.gdn_v_heads, 32u, "35B gdn v heads");
    ember_test::expect_eq(s.gdn_head_dim, 128u, "35B gdn head dim");

    // --- derived ------------------------------------------------------------
    ember_test::expect_eq(s.hc_dim, uint64_t(4) * 2048, "hc dim 8192");
    ember_test::expect_eq(s.gdn_key_dim, uint64_t(128) * 16, "gdn key dim 2048");
    ember_test::expect_eq(s.gdn_value_dim, uint64_t(128) * 32, "gdn value dim 4096");
    ember_test::expect_eq(s.gdn_conv_dim, uint64_t(2048) * 2 + 4096, "gdn conv dim 8192");
    ember_test::expect_eq(s.qsa_q_dim, uint64_t(16) * 256 * 2, "qsa q|gate dim 8192");
    ember_test::expect_eq(s.qsa_kv_dim, uint64_t(2) * 256, "qsa kv dim 512");
    ember_test::expect_eq(s.n_gdn_layers(), 30u, "30 GDN layers");
    ember_test::expect_eq(s.n_qsa_layers(), 10u, "10 QSA layers");
    ember_test::expect_eq(uint64_t(s.layers[3]), uint64_t(ember::LayerKind::Qsa), "layer 3 is QSA");
    ember_test::expect_eq(uint64_t(s.layers[4]), uint64_t(ember::LayerKind::Gdn), "layer 4 is GDN");
    ember_test::expect_eq(uint64_t(s.layers[39]), uint64_t(ember::LayerKind::Qsa), "layer 39 is QSA");

    // --- PLE ----------------------------------------------------------------
    ember_test::expect_true(s.ple.present, "35B has PLE");
    ember_test::expect_eq(s.ple.layer, 1u, "PLE at layer 1");
    ember_test::expect_eq(s.ple.n_heads, 16u, "16 hash heads");
    ember_test::expect_eq(s.ple.head_dim, 128u, "PLE row dim 128");
    ember_test::expect_eq(s.ple.ngram_size, 3u, "trigram");
    ember_test::expect_eq(s.ple.conv_kernel, 4u, "PLE conv 4");
    ember_test::expect_eq(uint64_t(s.ple.n_heads) * s.ple.head_dim, uint64_t(2048),
                          "PLE concat dim == hidden");
    ember_test::expect_eq(s.ple.total_rows, uint64_t(15) * 10000003 + 10000003,
                          "table rows = 16 x ~10M");
    ember_test::expect_eq_i(s.ple.eos_token_id, 248044, "PLE eos");
    ember_test::expect_eq_i(s.ple.image_token_id, 248056, "PLE image token");
    ember_test::expect_eq(s.ple.layer_multipliers.size(), size_t(3), "3 multipliers");

    // --- tokenizer ------------------------------------------------------------
    ember_test::expect_eq_i(s.eos_token_id, 248046, "tokenizer eos");
    ember_test::expect_eq_i(s.bos_token_id, 248044, "tokenizer bos");

    // --- rope ----------------------------------------------------------------
    ember_test::expect_eq(s.rope_dims, 64u, "rope dims");
    ember_test::expect_near(s.rope_theta, 10000000.0, 1e-9, "rope theta");
    ember_test::expect_eq_i(s.rope_sections[0], 11, "rope section 0");
    ember_test::expect_eq_i(s.rope_sections[2], 10, "rope section 2");
}

EMBER_TEST(spec_validation_errors) {
    // wrong arch
    {
        auto k = kv_35b();
        for (auto& e : k) {
            if (e.key == "general.architecture") e.value = v_str("llama");
        }
        EXPECT_THROW_MSG([&] { (void)ember::build_model_spec(k, nullptr); },
                         "only implements the 'qwen4exp'", "wrong arch");
    }
    // missing block_count
    {
        auto k = kv_35b();
        for (size_t i = 0; i < k.size(); ++i) {
            if (k[i].key == "qwen4exp.block_count") { k.erase(k.begin() + i); break; }
        }
        EXPECT_THROW_MSG([&] { (void)ember::build_model_spec(k, nullptr); },
                         "missing required GGUF key 'qwen4exp.block_count'", "no block_count");
    }
    // hc count 1
    {
        auto k = kv_35b();
        for (auto& e : k) {
            if (e.key == "qwen4exp.hyper_connection.count") e.value = v_u64(1);
        }
        EXPECT_THROW_MSG([&] { (void)ember::build_model_spec(k, nullptr); },
                         "must be greater than one", "hc count 1");
    }
    // zero ssm group count
    {
        auto k = kv_35b();
        for (auto& e : k) {
            if (e.key == "qwen4exp.ssm.group_count") e.value = v_u64(0);
        }
        EXPECT_THROW_MSG([&] { (void)ember::build_model_spec(k, nullptr); },
                         "qwen4exp.ssm.group_count", "zero groups");
    }
    // compress ratios disagree with the interval layout
    {
        auto k = kv_35b();
        for (auto& e : k) {
            if (e.key == "qwen4exp.attention.compress_ratios") {
                std::vector<uint64_t> r(40, 0);
                r[0] = 4; // marks layer 0 as QSA, but the interval says GDN
                e.value = v_arr_u64(r);
            }
        }
        EXPECT_THROW_MSG([&] { (void)ember::build_model_spec(k, nullptr); },
                         "disagrees with the layer layout", "ratio/layout mismatch");
    }
    // ple head dim inconsistent with hidden
    {
        auto k = kv_35b();
        for (auto& e : k) {
            if (e.key == "qwen4exp.embedding_length_per_layer_input") e.value = v_u64(127);
        }
        EXPECT_THROW_MSG([&] { (void)ember::build_model_spec(k, nullptr); },
                         "must match hidden", "ple dim mismatch");
    }
    // ple layer is not GDN
    {
        auto k = kv_35b();
        for (auto& e : k) {
            if (e.key == "qwen4exp.ple.layers") e.value = v_arr_u64({3}); // layer 3 is QSA
        }
        EXPECT_THROW_MSG([&] { (void)ember::build_model_spec(k, nullptr); },
                         "not a linear attention", "PLE on QSA layer");
    }
    // rope sections array longer than 4 is rejected
    {
        auto k = kv_35b();
        for (auto& e : k) {
            if (e.key == "qwen4exp.rope.dimension_sections") {
                e.value = v_arr_u64({1, 1, 1, 1, 1});
            }
        }
        EXPECT_THROW_MSG([&] { (void)ember::build_model_spec(k, nullptr); },
                         "at most 4 entries", "bad rope sections");
    }
    // head_offsets too few
    {
        auto k = kv_35b();
        for (auto& e : k) {
            if (e.key == "qwen4exp.ple.head_offsets") e.value = v_arr_u64({0, 1, 2});
        }
        EXPECT_THROW_MSG([&] { (void)ember::build_model_spec(k, nullptr); },
                         "at least 16", "short head offsets");
    }
    // vocab cross-check against tensors
    {
        auto k = kv_35b();
        std::vector<ember::GgufTensorInfo> t;
        ember::GgufTensorInfo tok;
        tok.name = "token_embd.weight";
        tok.n_dims = 2;
        tok.ne[0] = 2048;
        tok.ne[1] = 9; // tokenizer has 8 tokens -> mismatch
        tok.ggml_type_id = 0;
        tok.file_index = 0;
        tok.nbytes = tok.ne[0] * tok.ne[1] * 4;
        t.push_back(tok);
        EXPECT_THROW_MSG([&] { (void)ember::build_model_spec(k, &t); },
                         "rows but tokenizer.ggml.tokens", "vocab mismatch");
    }
}

EMBER_TEST(spec_35b_summary_renders) {
    const auto k = kv_35b();
    const ember::ModelSpec s = ember::build_model_spec(k, nullptr);
    const std::string sum = ember::model_spec_summary(s);
    ember_test::expect_true(sum.find("qwen4exp") != std::string::npos, "summary names the arch");
    ember_test::expect_true(sum.find("GDN + 10 QSA") != std::string::npos, "summary layer split");
    ember_test::expect_true(sum.find("256 experts top-8") != std::string::npos, "summary MoE");
    (void)sum;
}

} // namespace

int main() { return ember_test::run_all(); }
