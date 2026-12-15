// GGUF reader + spec + catalog tests against the REAL local flash header
// (read-only; headers and small tensor prefixes only — the 50+ GB of data is
// never paged in). Built only when -DEMBER_TEST_GGUF=<first shard> is set.
#include "ember/gguf.h"
#include "ember/model_spec.h"
#include "ember/tensor_catalog.h"
#include "ember/quant.h"

#include "harness.h"

#include <cstdio>
#include <cstdlib>
#include <string>

#ifndef EMBER_TEST_GGUF
#error "compile with -DEMBER_TEST_GGUF=<path to first shard>"
#endif

namespace {

const char* kPath = EMBER_TEST_GGUF;

EMBER_TEST(real_file_header) {
    const ember::GgufFile f = ember::GgufFile::open(kPath);

    ember_test::expect_eq(f.version(), 3u, "gguf v3");
    ember_test::expect_eq_str(f.get_string("general.architecture"), "qwen4exp", "arch");
    // 1223 tensors in shard 1 + the PLE table in shard 2 = 1224 merged
    ember_test::expect_eq(f.tensors().size(), 1224u, "1223 + 1 tensors across shards");
    ember_test::expect_eq(f.split_count(), 2u, "2 shards");
    ember_test::expect_eq(f.total_tensor_count(), 1224u, "split.tensors.count 1224");
    ember_test::expect_eq(f.alignment(), 32u, "default alignment 32");
    ember_test::expect_true(f.find("general.alignment") == nullptr,
                            "no general.alignment key (default applies)");

    // the PLE table lives in shard 2
    const auto* ple = f.find_tensor("per_layer_token_embd.weight");
    ember_test::expect_true(ple != nullptr, "per_layer_token_embd merged from shard 2");
    if (ple) {
        ember_test::expect_eq(ple->ne[0], 160u, "PLE row dim 160");
        ember_test::expect_eq(ple->ne[1], 320001536u, "PLE rows 320,001,536");
        ember_test::expect_eq(ple->ggml_type_id, uint32_t(ember::GgmlType::IQ4_NL),
                              "PLE table at IQ4_NL");
        ember_test::expect_eq(ple->file_index, 1u, "PLE table in shard 2");
        // zero-copy view, only the first block is touched
        const auto v = f.tensor_view(*ple);
        ember_test::expect_eq(v.nbytes, (uint64_t(160) / 32) * 18 * 320001536, "PLE nbytes 28.8 GB");
        const uint8_t first = v.data[0];
        (void)first; // reading one byte pages in exactly one 4K page
    }

    // spot-check a small tensor fully
    {
        const auto* dt = f.find_tensor("blk.0.ssm_dt.bias");
        ember_test::expect_true(dt != nullptr, "blk.0.ssm_dt.bias exists");
        if (dt) {
            ember_test::expect_eq(dt->ne[0], 48u, "ssm_dt.bias [48]");
            const auto pre = f.read_tensor_prefix("blk.0.ssm_dt.bias", 48 * 2);
            ember_test::expect_eq(pre.size(), 96u, "48 f16 values = 96 bytes");
        }
    }
    // spot-check a QSA tensor name/shape
    {
        const auto* q = f.find_tensor("blk.3.attn_q.weight");
        ember_test::expect_true(q != nullptr, "blk.3.attn_q exists (layer 3 is QSA)");
        if (q) {
            ember_test::expect_eq(q->ne[0], 2560u, "attn_q ne0");
            ember_test::expect_eq(q->ne[1], 12288u, "attn_q ne1 (24 heads x 256 x 2)");
        }
        const auto* qkv = f.find_tensor("blk.0.attn_qkv.weight");
        ember_test::expect_true(qkv != nullptr, "blk.0.attn_qkv exists (layer 0 is GDN)");
        if (qkv) {
            ember_test::expect_eq(qkv->ne[1], 10240u, "attn_qkv ne1 (2*2048 + 6144)");
        }
    }
}

EMBER_TEST(real_file_spec_field_by_field) {
    const ember::GgufFile f = ember::GgufFile::open(kPath);
    const ember::ModelSpec s = ember::build_model_spec(f);

    // DESIGN.md §2 (flash column)
    ember_test::expect_eq(s.hidden, 2560u, "H 2560");
    ember_test::expect_eq(s.n_layers, 48u, "48 blocks");
    ember_test::expect_eq(s.n_gdn_layers(), 36u, "36 GDN");
    ember_test::expect_eq(s.n_qsa_layers(), 12u, "12 QSA");
    ember_test::expect_eq(s.qsa_heads, 24u, "24 q heads");
    ember_test::expect_eq(s.qsa_kv_heads, 2u, "2 kv heads");
    ember_test::expect_eq(s.qsa_head_dim, 256u, "head dim 256");
    ember_test::expect_eq(s.qsa_q_dim, uint64_t(24) * 256 * 2, "q|gate 12288");
    ember_test::expect_eq(s.gdn_qk_heads, 16u, "gdn 16 qk heads");
    ember_test::expect_eq(s.gdn_v_heads, 48u, "gdn 48 v heads");
    ember_test::expect_eq(s.gdn_head_dim, 128u, "gdn head dim 128");
    ember_test::expect_eq(s.gdn_value_dim, uint64_t(128) * 48, "value dim 6144");
    ember_test::expect_eq(s.gdn_conv_dim, uint64_t(2048) * 2 + 6144, "conv dim 10240");
    ember_test::expect_eq(s.n_experts, 512u, "512 experts");
    ember_test::expect_eq(s.n_experts_used, 10u, "top-10");
    ember_test::expect_eq(s.f_expert, 640u, "F 640");
    ember_test::expect_eq(s.f_shared, 640u, "shared F 640");
    ember_test::expect_eq(s.hc_streams, 4u, "4 HC streams");
    ember_test::expect_eq(s.hc_low_rank, 320u, "HC low rank 320");
    ember_test::expect_eq(s.hc_dim, uint64_t(4) * 2560, "HC dim 10240");
    ember_test::expect_eq(s.indexer_heads, 4u, "indexer 4 heads");
    ember_test::expect_eq(s.indexer_dim, 128u, "indexer dim 128");
    ember_test::expect_eq(s.indexer_top_k, 2048u, "indexer budget 2048");
    ember_test::expect_eq(s.rope_dims, 64u, "rope dims 64");
    ember_test::expect_near(s.rope_theta, 10000000.0, 1e-6, "rope theta 1e7");
    ember_test::expect_eq_i(s.rope_sections[0], 11, "mrope section 11");
    ember_test::expect_eq_i(s.rope_sections[1], 11, "mrope section 11");
    ember_test::expect_eq_i(s.rope_sections[2], 10, "mrope section 10");
    ember_test::expect_eq(s.ctx_train, 262144u, "ctx 262144");
    ember_test::expect_eq(s.vocab, 248320u, "vocab 248320");
    ember_test::expect_eq_i(s.eos_token_id, 248046, "tokenizer eos 248046");
    ember_test::expect_eq_i(s.bos_token_id, 248044, "tokenizer bos 248044");
    ember_test::expect_true(s.has_output, "untied lm_head (output.weight present)");

    // PLE (n-gram table)
    ember_test::expect_true(s.ple.present, "PLE present");
    ember_test::expect_eq(s.ple.layer, 1u, "PLE at layer 1");
    ember_test::expect_eq(s.ple.ngram_size, 3u, "trigram");
    ember_test::expect_eq(s.ple.heads_per_ngram, 8u, "8 heads per ngram");
    ember_test::expect_eq(s.ple.n_heads, 16u, "16 hash heads");
    ember_test::expect_eq(s.ple.head_dim, 160u, "PLE row dim 160");
    ember_test::expect_eq(uint64_t(s.ple.n_heads) * s.ple.head_dim, uint64_t(2560),
                          "PLE concat == hidden");
    ember_test::expect_eq(s.ple.conv_kernel, 4u, "PLE conv 4");
    ember_test::expect_eq_i(s.ple.eos_token_id, 248044, "PLE segment eos");
    ember_test::expect_eq_i(s.ple.image_token_id, 248056, "PLE image token");
    // the head ranges need 320,001,446 rows; the converter pads the
    // actual tensor to 320,001,536 (a multiple of 64)
    ember_test::expect_eq(s.ple.total_rows, 320001446u, "PLE head ranges span 320,001,446 rows");
    ember_test::expect_eq(s.ple.layer_multipliers.size(), size_t(3), "3 multipliers");
    ember_test::expect_eq(s.ple.head_offsets.size(), size_t(16), "16 offsets");
    ember_test::expect_eq(s.ple.head_vocab_sizes.size(), size_t(16), "16 vocab sizes");
    ember_test::expect_eq(s.ple.head_offsets[1], 20000003u, "offset[1] 20000003");
    ember_test::expect_eq(s.ple.head_vocab_sizes[0], 20000003u, "vocab[0] 20000003");

    // per-token decode byte classes come from the catalog; here just check the
    // byte accounting is consistent (sum over infos == GgufFile total)
    const ember::Catalog cat = ember::build_catalog(s, f.tensors());
    ember_test::expect_eq(cat.total_bytes, f.tensor_bytes_total(), "catalog bytes == file bytes");
    ember_test::expect_true(cat.total_bytes > 83ull * 1000 * 1000 * 1000,
                            "total tensor bytes > 83 GB (83.6 GB of shards)");
}

EMBER_TEST(real_file_catalog_complete) {
    const ember::GgufFile f = ember::GgufFile::open(kPath);
    const ember::ModelSpec s = ember::build_model_spec(f);
    const ember::Catalog cat = ember::build_catalog(s, f.tensors());

    ember_test::expect_eq(cat.missing.size(), size_t(0), "no missing tensors");
    ember_test::expect_eq(cat.shape_mismatch.size(), size_t(0), "no shape mismatches");
    ember_test::expect_eq(cat.unexpected.size(), size_t(0), "no unexpected tensors");
    ember_test::expect_true(cat.ok(), "catalog OK for the real flash file");

    // class totals
    const auto& experts = cat.by_class[size_t(ember::TensorClass::Expert)];
    ember_test::expect_eq(experts.count, uint32_t(48 * 3), "144 expert tensors");
    const auto& table = cat.by_class[size_t(ember::TensorClass::NgramTable)];
    ember_test::expect_eq(table.count, uint32_t(1), "one n-gram table");
    ember_test::expect_eq(table.bytes, (uint64_t(160) / 32) * 18 * 320001536, "table bytes 28.8 GB");
    const auto& head = cat.by_class[size_t(ember::TensorClass::Head)];
    ember_test::expect_eq(head.count, uint32_t(4), "head class = output + output_hc trio");

    // quant histogram contains the exotic GSQ mix
    bool has_iq2s = false, has_q2_0 = false;
    for (const auto& q : cat.quant_hist) {
        if (q.type == ember::GgmlType::IQ2_S) has_iq2s = true;
        if (q.type == ember::GgmlType::Q2_0) has_q2_0 = true;
    }
    ember_test::expect_true(has_iq2s, "IQ2_S present in the histogram");
    ember_test::expect_true(has_q2_0, "Q2_0 present in the histogram");
}

} // namespace

int main() { return ember_test::run_all(); }
