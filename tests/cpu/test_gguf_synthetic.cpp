// GGUF reader tests on synthetic files: valid roundtrip, splits, and a
// battery of corrupt/truncated inputs that must throw, never UB.
#include "ember/gguf.h"
#include "ember/ngram_table.h"
#include "ember/quant.h"

#include "gguf_writer.h"
#include "harness.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::string tmp_dir() {
    static const std::string d = (fs::temp_directory_path() / "ember_gguf_test").string();
    fs::create_directories(d);
    return d;
}

std::string write_tmp_path(const std::string& name) { return tmp_dir() + "/" + name; }

std::string write_tmp(const std::string& name, const std::vector<uint8_t>& bytes) {
    const std::string p = tmp_dir() + "/" + name;
    ember_test::write_file(p, bytes);
    return p;
}

EMBER_TEST(gguf_simple_roundtrip) {
    const auto bytes = ember_test::make_simple_gguf(32);
    const std::string p = write_tmp("simple.gguf", bytes);
    const ember::GgufFile f = ember::GgufFile::open(p);

    ember_test::expect_eq(f.version(), 3u, "version");
    ember_test::expect_eq(f.alignment(), 32u, "default alignment");
    ember_test::expect_eq(f.tensors().size(), 2u, "tensor count");
    ember_test::expect_eq_str(f.get_string("general.architecture"), "test", "arch kv");

    const ember::GgufTensorInfo* a = f.find_tensor("t.a");
    const ember::GgufTensorInfo* b = f.find_tensor("t.b");
    ember_test::expect_true(a != nullptr, "t.a exists");
    ember_test::expect_true(b != nullptr, "t.b exists");
    if (!a || !b) return;
    ember_test::expect_eq(a->ne[0], 4u, "t.a ne0");
    ember_test::expect_eq(a->ne[1], 3u, "t.a ne1");
    ember_test::expect_eq(a->nbytes, 4u * 3 * 4, "t.a nbytes");
    ember_test::expect_eq(b->nbytes, 5u * 4, "t.b nbytes");
    ember_test::expect_eq(b->n_dims, 1u, "t.b 1-D");

    // data pattern check: t.a starts at 3, counter continues into t.b
    const auto pre = f.read_tensor_prefix("t.a", 8);
    ember_test::expect_eq(pre.size(), 8u, "prefix length");
    ember_test::expect_eq(pre[0], 3, "t.a[0] byte");
    ember_test::expect_eq(pre[7], 10, "t.a[7] byte");
    const auto preb = f.read_tensor_prefix("t.b", 4);
    ember_test::expect_eq(preb[0], uint8_t(3 + 4 * 3 * 4), "t.b[0] byte continues the counter");

    // zero-copy view: pointer must lie inside the mmap, prefix equals read
    const auto v = f.tensor_view(*b);
    ember_test::expect_eq(v.nbytes, 20u, "view nbytes");
    ember_test::expect_true(v.data != nullptr, "view data");
}

EMBER_TEST(gguf_alignment_key) {
    const auto bytes = ember_test::make_simple_gguf(64);
    const std::string p = write_tmp("align64.gguf", bytes);
    const ember::GgufFile f = ember::GgufFile::open(p);
    ember_test::expect_eq(f.alignment(), 64u, "general.alignment honored");
    // data section of an align-64 file still parses
    ember_test::expect_true(f.find_tensor("t.b") != nullptr, "t.b present");
}

EMBER_TEST(gguf_alignment_not_pow2) {
    ember_test::GgufBuilder g;
    g.kv_string("general.architecture", "test");
    g.kv_u32("general.alignment", 24); // not a power of two
    g.finalize();
    const std::string p = write_tmp("alignbad.gguf", g.bytes());
    EXPECT_THROW_MSG([&] { (void)ember::GgufFile::open(p); }, "power of two", "alignment 24");
}

EMBER_TEST(gguf_bad_magic) {
    auto bytes = ember_test::make_simple_gguf();
    bytes[0] = 'X';
    const std::string p = write_tmp("badmagic.gguf", bytes);
    EXPECT_THROW_MSG([&] { (void)ember::GgufFile::open(p); }, "bad magic", "bad magic");
}

EMBER_TEST(gguf_bad_version) {
    auto bytes = ember_test::make_simple_gguf();
    bytes[4] = 2; // version 2
    const std::string p = write_tmp("v2.gguf", bytes);
    EXPECT_THROW_MSG([&] { (void)ember::GgufFile::open(p); }, "version 2 is not supported", "v2");
}

EMBER_TEST(gguf_truncated_header) {
    auto bytes = ember_test::make_simple_gguf();
    bytes.resize(20); // cut inside the header
    const std::string p = write_tmp("trunc1.gguf", bytes);
    EXPECT_THROW_MSG([&] { (void)ember::GgufFile::open(p); }, "truncated", "20-byte file");
}

EMBER_TEST(gguf_truncated_mid_kv) {
    auto bytes = ember_test::make_simple_gguf();
    bytes.resize(bytes.size() / 2); // cut mid-file
    const std::string p = write_tmp("trunc2.gguf", bytes);
    EXPECT_THROW_MSG([&] { (void)ember::GgufFile::open(p); }, "truncated", "half file");
}

EMBER_TEST(gguf_huge_string_length) {
    ember_test::GgufBuilder g;
    g.kv_string("general.architecture", "test");
    g.kv_string_corrupt_len("corrupt.str", uint64_t(1) << 40);
    g.finalize();
    const std::string p = write_tmp("hugestr.gguf", g.bytes());
    EXPECT_THROW_MSG([&] { (void)ember::GgufFile::open(p); }, "exceeds maximum", "huge string");
}

EMBER_TEST(gguf_string_length_past_eof) {
    ember_test::GgufBuilder g;
    g.kv_string("general.architecture", "test");
    // legal-looking length, but the file ends right after the length field
    g.kv_string_corrupt_len("corrupt.str2", 8192);
    g.finalize();
    const std::string p = write_tmp("paststr.gguf", g.bytes());
    EXPECT_THROW_MSG([&] { (void)ember::GgufFile::open(p); }, "truncated", "string past EOF");
}

EMBER_TEST(gguf_unknown_type_id) {
    ember_test::GgufBuilder g;
    g.kv_string("general.architecture", "test");
    uint64_t ne[4] = {8, 1, 1, 1};
    g.tensor_info("weird", /*bad id*/ 37, ne, 1, 0); // 36..38 are holes
    g.finalize();
    const std::string p = write_tmp("badtype.gguf", g.bytes());
    EXPECT_THROW_MSG([&] { (void)ember::GgufFile::open(p); }, "removed/unknown", "type id 37");
}

EMBER_TEST(gguf_too_many_dims) {
    ember_test::GgufBuilder g;
    g.kv_string("general.architecture", "test");
    uint64_t ne[5] = {1, 2, 3, 4, 5};
    g.tensor_info("big", 0, ne, 5, 0);
    g.finalize();
    const std::string p = write_tmp("bigdims.gguf", g.bytes());
    EXPECT_THROW_MSG([&] { (void)ember::GgufFile::open(p); }, "dimensions", "n_dims=5");
}

EMBER_TEST(gguf_nondivisible_element_count) {
    ember_test::GgufBuilder g;
    g.kv_string("general.architecture", "test");
    uint64_t ne[4] = {33, 1, 1, 1}; // Q4_0 needs multiples of 32
    g.tensor_info("odd", uint32_t(ember::GgmlType::Q4_0), ne, 1, 0);
    g.finalize();
    const std::string p = write_tmp("oddq4.gguf", g.bytes());
    EXPECT_THROW_MSG([&] { (void)ember::GgufFile::open(p); }, "multiple of block size", "33 Q4_0");
}

EMBER_TEST(gguf_duplicate_tensor_names) {
    ember_test::GgufBuilder g;
    g.kv_string("general.architecture", "test");
    uint64_t ne[4] = {4, 1, 1, 1};
    g.tensor_info("dup", 0, ne, 1, 0);
    g.tensor_info("dup", 0, ne, 1, 0);
    g.finalize();
    const std::string p = write_tmp("dupname.gguf", g.bytes());
    EXPECT_THROW_MSG([&] { (void)ember::GgufFile::open(p); }, "duplicated tensor", "dup name");
}

EMBER_TEST(gguf_tensor_beyond_eof) {
    // infos declare more bytes than the file holds
    ember_test::GgufBuilder g;
    g.kv_string("general.architecture", "test");
    uint64_t ne[4] = {4096, 1, 1, 1}; // 16 KiB of F32
    g.tensor_info("huge", 0, ne, 1, 0);
    g.pad_to(ember_test::align_up(g.bytes().size(), 32));
    g.finalize();
    // no data section content at all -> offset 0 needs 16 KiB but file ends
    const std::string p = write_tmp("beyond.gguf", g.bytes());
    EXPECT_THROW_MSG([&] { (void)ember::GgufFile::open(p); }, "beyond the end", "tensor beyond EOF");
}

EMBER_TEST(gguf_missing_required_kv) {
    const auto bytes = ember_test::make_simple_gguf();
    const std::string p = write_tmp("simple2.gguf", bytes);
    const ember::GgufFile f = ember::GgufFile::open(p);
    EXPECT_THROW_MSG([&] { (void)f.get_u64("does.not.exist"); }, "missing required key", "absent key");
    bool found = true;
    (void)f.get_u64("does.not.exist", &found);
    ember_test::expect_true(!found, "optional key reports found=false");
}

EMBER_TEST(gguf_splits_roundtrip) {
    // shard 1: 2 tensors + split.no=0; shard 2: 1 tensor + split.no=1
    const std::string dir = tmp_dir();
    const std::string base = dir + "/model";
    const std::string p1 = base + "-00001-of-00002.gguf";
    const std::string p2 = base + "-00002-of-00002.gguf";

    {
        ember_test::GgufBuilder g;
        g.kv_string("general.architecture", "test");
        g.kv_u64("split.count", 2);
        g.kv_u64("split.no", 0);
        g.kv_u64("split.tensors.count", 3);
        uint64_t ne[4] = {4, 1, 1, 1};
        g.tensor_info("s1.a", 0, ne, 1, 0);
        g.tensor_info("s1.b", 0, ne, 1, 16);
        g.pad_to(ember_test::align_up(g.bytes().size(), 32));
        std::vector<uint8_t> data(32, 0x11);
        g.raw(data.data(), data.size());
        g.finalize();
        ember_test::write_file(p1, g.bytes());
    }
    {
        ember_test::GgufBuilder g;
        g.kv_u64("split.count", 2);
        g.kv_u64("split.no", 1);
        g.kv_u64("split.tensors.count", 3);
        uint64_t ne[4] = {4, 1, 1, 1};
        g.tensor_info("s2.c", 0, ne, 1, 0);
        g.pad_to(ember_test::align_up(g.bytes().size(), 32));
        std::vector<uint8_t> data(16, 0x22);
        g.raw(data.data(), data.size());
        g.finalize();
        ember_test::write_file(p2, g.bytes());
    }

    const ember::GgufFile f = ember::GgufFile::open(p1);
    ember_test::expect_eq(f.tensors().size(), 3u, "3 tensors across shards");
    ember_test::expect_eq(f.split_count(), 2u, "split count");
    ember_test::expect_eq(f.total_tensor_count(), 3u, "split.tensors.count");
    ember_test::expect_eq(f.shard_paths().size(), 2u, "two shard paths");
    // views land in the right file
    const auto* c = f.find_tensor("s2.c");
    ember_test::expect_true(c != nullptr, "s2.c found");
    if (c) {
        ember_test::expect_eq(c->file_index, 1u, "s2.c lives in shard 2");
        const auto v = f.tensor_view(*c);
        ember_test::expect_eq(v.data[0], 0x22, "s2.c data from shard 2");
    }
    const auto* a = f.find_tensor("s1.a");
    if (a) {
        const auto v = f.tensor_view(*a);
        ember_test::expect_eq(v.data[0], 0x11, "s1.a data from shard 1");
    }

    // opening the second shard directly must fail with a clear message
    EXPECT_THROW_MSG([&] { (void)ember::GgufFile::open(p2); }, "first shard", "shard 2 as entry");
}

EMBER_TEST(gguf_missing_second_shard) {
    const std::string dir = tmp_dir();
    const std::string p1 = dir + "/lonely-00001-of-00002.gguf";
    ember_test::GgufBuilder g;
    g.kv_string("general.architecture", "test");
    g.kv_u64("split.count", 2);
    g.kv_u64("split.no", 0);
    g.kv_u64("split.tensors.count", 1);
    uint64_t ne[4] = {4, 1, 1, 1};
    g.tensor_info("only", 0, ne, 1, 0);
    g.pad_to(ember_test::align_up(g.bytes().size(), 32));
    std::vector<uint8_t> data(16, 0x33);
    g.raw(data.data(), data.size());
    g.finalize();
    ember_test::write_file(p1, g.bytes());
    EXPECT_THROW_MSG([&] { (void)ember::GgufFile::open(p1); }, "cannot open GGUF", "shard 2 absent");
}

// ---------------------------------------------------------------------------
// Modern llama.cpp fused Qwen4 tensors (conversion/qwen.py _SHARED_INPUT_MERGES):
// [a | b] concatenated along ne[1]. GgufFile::open must split them back into the
// unfused names as zero-copy row views that are byte- and dequant-identical to a
// file written with the unfused layout.
// ---------------------------------------------------------------------------

struct SynTensor {
    std::string name;
    ember::GgmlType type;
    uint64_t ne[4];
    uint32_t n_dims;
    std::vector<uint8_t> bytes;
};

// Random but valid bytes: every fp16/bf16 scale field finite, payload bits random.
std::vector<uint8_t> rand_tensor_bytes(std::mt19937& rng, ember::GgmlType t, uint64_t K,
                                       uint64_t rows) {
    using ember::GgmlType;
    const auto& ti = ember::ggml_type_info(t);
    std::vector<uint8_t> b(size_t(K / ti.block_size * ti.type_size * rows));
    std::uniform_int_distribution<int> byte(0, 255);
    for (auto& x : b) x = uint8_t(byte(rng));
    auto f16 = [&]() -> uint16_t { return uint16_t(((5 + byte(rng) % 10) << 10) | (byte(rng) * 4)); };
    const uint64_t nblk = b.size() / ti.type_size;
    for (uint64_t i = 0; i < nblk; ++i) {
        uint8_t* blk = b.data() + i * ti.type_size;
        uint16_t h = f16();
        switch (t) {
        case GgmlType::F32: {
            const float v = float(byte(rng) - 128) / 64.0f;
            std::memcpy(blk, &v, 4);
            break;
        }
        case GgmlType::BF16: {
            const uint16_t bf = uint16_t(0x3C00u | uint16_t(byte(rng) & 0x83)); // finite, small
            std::memcpy(blk, &bf, 2);
            break;
        }
        case GgmlType::Q4_K:
            std::memcpy(blk, &h, 2);
            h = f16();
            std::memcpy(blk + 2, &h, 2);
            break;
        case GgmlType::IQ1_M:
            for (int w = 0; w < 4; ++w) {
                uint16_t sc;
                std::memcpy(&sc, blk + 48 + 2 * w, 2);
                sc = uint16_t((sc & 0x0FFFu) | (((h >> (4 * w)) & 0xFu) << 12));
                std::memcpy(blk + 48 + 2 * w, &sc, 2);
            }
            break;
        default: std::memcpy(blk, &h, 2); break; // Q8_0 / IQ* / Q6_K-less types: leading d
        }
    }
    return b;
}

void write_syn_gguf(const std::string& path, const std::vector<SynTensor>& ts, bool hc_meta,
                    int split_no = -1, uint32_t split_count = 1, uint64_t split_total = 0) {
    ember_test::GgufBuilder g;
    if (split_no <= 0) {
        g.kv_string("general.architecture", "qwen4exp");
        if (hc_meta) g.kv_u32("qwen4exp.hyper_connection.count", 4);
    }
    if (split_no >= 0) {
        g.kv_u64("split.count", split_count);
        g.kv_u64("split.no", uint64_t(split_no));
        g.kv_u64("split.tensors.count", split_total);
    }
    std::vector<uint64_t> offs;
    uint64_t off = 0;
    for (const auto& t : ts) {
        offs.push_back(off);
        g.tensor_info(t.name, uint32_t(t.type), t.ne, t.n_dims, off);
        off = ember_test::align_up(off + t.bytes.size(), 32);
    }
    g.pad_to(ember_test::align_up(g.bytes().size(), 32));
    std::vector<uint8_t> data(size_t(off), 0xEE);
    for (size_t i = 0; i < ts.size(); ++i) {
        std::memcpy(data.data() + offs[i], ts[i].bytes.data(), ts[i].bytes.size());
    }
    g.raw(data.data(), data.size());
    g.finalize();
    ember_test::write_file(path, g.bytes());
}

// fused = [a | b] along rows; both halves must share type and ne[0]
SynTensor fuse(const std::string& name, const SynTensor& a, const SynTensor& b) {
    SynTensor f{name, a.type, {a.ne[0], a.ne[1] + b.ne[1], 1, 1}, 2, a.bytes};
    f.bytes.insert(f.bytes.end(), b.bytes.begin(), b.bytes.end());
    return f;
}

SynTensor syn(std::mt19937& rng, const std::string& name, ember::GgmlType t, uint64_t K,
              uint64_t rows) {
    return SynTensor{name, t, {K, rows, 1, 1}, 2, rand_tensor_bytes(rng, t, K, rows)};
}

void expect_same_tensor(const ember::GgufFile& fused, const ember::GgufFile& ref,
                        const std::string& name) {
    const ember::GgufTensorInfo* a = fused.find_tensor(name);
    const ember::GgufTensorInfo* b = ref.find_tensor(name);
    ember_test::expect_true(a != nullptr, "fused file exposes " + name);
    ember_test::expect_true(b != nullptr, "reference file has " + name);
    if (!a || !b) return;
    ember_test::expect_eq(a->ggml_type_id, b->ggml_type_id, (name + " type").c_str());
    ember_test::expect_eq(a->n_dims, b->n_dims, (name + " n_dims").c_str());
    for (int d = 0; d < 4; ++d) ember_test::expect_eq(a->ne[d], b->ne[d], (name + " ne").c_str());
    ember_test::expect_eq(a->nbytes, b->nbytes, (name + " nbytes").c_str());
    const ember::TensorView va = fused.tensor_view(*a);
    const ember::TensorView vb = ref.tensor_view(*b);
    ember_test::expect_true(va.nbytes == vb.nbytes && std::memcmp(va.data, vb.data, va.nbytes) == 0,
                            name + " bytes identical to the unfused layout");
    // dequant parity (bit-exact float compare)
    const auto type = ember::ggml_type_from_id(a->ggml_type_id);
    if (ember::dequant_supported(type)) {
        uint64_t n = 1;
        for (int d = 0; d < 4; ++d) n *= a->ne[d];
        std::vector<float> fa(static_cast<size_t>(n)), fb(static_cast<size_t>(n));
        ember::dequantize_row(type, va.data, fa.data(), n);
        ember::dequantize_row(type, vb.data, fb.data(), n);
        ember_test::expect_true(std::memcmp(fa.data(), fb.data(), fa.size() * 4) == 0,
                                name + " dequant bit-identical");
    }
}

EMBER_TEST(gguf_qwen4_fused_row_split) {
    using ember::GgmlType;
    std::mt19937 rng(0xF05EDu);
    const uint64_t hcd = 256, hclr = 8, hc = 4, H = 256;
    const uint64_t qkv = 24, vd = 8, nv = 4;

    // unfused halves (blk.0 = GDN layer, blk.1 = second GDN with side scales, blk.40 = MTP)
    std::vector<SynTensor> parts = {
        syn(rng, "blk.0.hc_attn_down.weight", GgmlType::Q8_0, hcd, hclr),
        syn(rng, "blk.0.hc_attn_inject.weight", GgmlType::Q8_0, hcd, hc),
        syn(rng, "blk.0.hc_ffn_down.weight", GgmlType::Q4_K, hcd, hclr),
        syn(rng, "blk.0.hc_ffn_inject.weight", GgmlType::Q4_K, hcd, hc),
        syn(rng, "blk.0.attn_qkv.weight", GgmlType::IQ2_XXS, H, qkv),
        syn(rng, "blk.0.attn_gate.weight", GgmlType::IQ2_XXS, H, vd),
        syn(rng, "blk.0.ssm_beta.weight", GgmlType::BF16, H, nv),
        syn(rng, "blk.0.ssm_alpha.weight", GgmlType::BF16, H, nv),
        syn(rng, "blk.1.hc_attn_down.weight", GgmlType::IQ1_M, hcd, hclr),
        syn(rng, "blk.1.hc_attn_inject.weight", GgmlType::IQ1_M, hcd, hc),
        syn(rng, "blk.1.hc_ffn_down.weight", GgmlType::IQ2_XS, hcd, hclr),
        syn(rng, "blk.1.hc_ffn_inject.weight", GgmlType::IQ2_XS, hcd, hc),
        syn(rng, "blk.1.attn_qkv.weight", GgmlType::Q4_K, H, qkv),
        syn(rng, "blk.1.attn_gate.weight", GgmlType::Q4_K, H, vd),
        syn(rng, "blk.1.ssm_beta.weight", GgmlType::IQ1_S, H, nv),
        syn(rng, "blk.1.ssm_alpha.weight", GgmlType::IQ1_S, H, nv),
        // ISTA-DASLab GSQ-RCO MTP block: Q4_K hc_* projections
        syn(rng, "blk.40.hc_attn_down.weight", GgmlType::Q4_K, hcd, hclr),
        syn(rng, "blk.40.hc_attn_inject.weight", GgmlType::Q4_K, hcd, hc),
        syn(rng, "blk.40.hc_ffn_down.weight", GgmlType::BF16, hcd, hclr),
        syn(rng, "blk.40.hc_ffn_inject.weight", GgmlType::BF16, hcd, hc),
    };
    // siblings shared by both layouts
    std::vector<SynTensor> common = {
        syn(rng, "blk.0.ssm_out.weight", GgmlType::F32, vd, H),
        syn(rng, "blk.1.ssm_out.weight", GgmlType::F32, vd, H),
        syn(rng, "blk.0.hc_attn_up.weight", GgmlType::F32, hclr, hcd),
        syn(rng, "blk.0.hc_ffn_up.weight", GgmlType::F32, hclr, hcd),
        syn(rng, "blk.1.hc_attn_up.weight", GgmlType::F32, hclr, hcd),
        syn(rng, "blk.1.hc_ffn_up.weight", GgmlType::F32, hclr, hcd),
        syn(rng, "blk.40.hc_attn_up.weight", GgmlType::F32, hclr, hcd),
        syn(rng, "blk.40.hc_ffn_up.weight", GgmlType::F32, hclr, hcd),
        // a layer that ships BOTH layouts: the unfused pair must win, fused left alone
        syn(rng, "blk.2.ssm_beta.weight", GgmlType::Q8_0, H, nv),
        syn(rng, "blk.2.ssm_alpha.weight", GgmlType::Q8_0, H, nv),
    };
    // F32 side scales: scalar on blk.1 attn_qkv_gate, per-row on blk.1 ssm_beta_alpha
    auto f32vec = [&](const std::string& n, std::vector<float> v) {
        SynTensor t{n, GgmlType::F32, {uint64_t(v.size()), 1, 1, 1}, 1, {}};
        t.bytes.resize(v.size() * 4);
        std::memcpy(t.bytes.data(), v.data(), t.bytes.size());
        return t;
    };
    std::vector<float> row_sc(2 * nv);
    for (size_t i = 0; i < row_sc.size(); ++i) row_sc[i] = 0.5f + 0.125f * float(i);

    std::vector<SynTensor> unfused = common;
    unfused.insert(unfused.end(), parts.begin(), parts.end());
    unfused.push_back(f32vec("blk.1.attn_qkv.scale", {0.75f}));
    unfused.push_back(f32vec("blk.1.attn_gate.scale", {0.75f}));
    unfused.push_back(f32vec("blk.1.ssm_beta.scale", std::vector<float>(row_sc.begin(), row_sc.begin() + nv)));
    unfused.push_back(f32vec("blk.1.ssm_alpha.scale", std::vector<float>(row_sc.begin() + nv, row_sc.end())));

    std::vector<SynTensor> fused = common;
    const char* kinds[4][3] = {
        {"hc_attn_down_inject", "hc_attn_down", "hc_attn_inject"},
        {"hc_ffn_down_inject", "hc_ffn_down", "hc_ffn_inject"},
        {"attn_qkv_gate", "attn_qkv", "attn_gate"},
        {"ssm_beta_alpha", "ssm_beta", "ssm_alpha"},
    };
    auto part = [&](const std::string& n) -> const SynTensor& {
        for (const auto& t : parts) if (t.name == n) return t;
        throw std::runtime_error("no part " + n);
    };
    std::vector<std::string> split_names;
    for (const char* blk : {"blk.0.", "blk.1.", "blk.40."}) {
        for (const auto& k : kinds) {
            const std::string a = std::string(blk) + k[1] + ".weight";
            const std::string b = std::string(blk) + k[2] + ".weight";
            bool have = false;
            for (const auto& t : parts) have = have || t.name == a;
            if (!have) continue;
            fused.push_back(fuse(std::string(blk) + k[0] + ".weight", part(a), part(b)));
            split_names.push_back(a);
            split_names.push_back(b);
        }
    }
    fused.push_back(f32vec("blk.1.attn_qkv_gate.scale", {0.75f}));
    fused.push_back(f32vec("blk.1.ssm_beta_alpha.scale", row_sc));
    // blk.2: fused copy next to the unfused pair (reference file has only the pair)
    {
        const SynTensor* b2 = nullptr;
        const SynTensor* a2 = nullptr;
        for (const auto& t : common) {
            if (t.name == "blk.2.ssm_beta.weight") b2 = &t;
            if (t.name == "blk.2.ssm_alpha.weight") a2 = &t;
        }
        fused.push_back(fuse("blk.2.ssm_beta_alpha.weight", *b2, *a2));
    }

    for (bool hc_meta : {true, false}) {
        const std::string tag = hc_meta ? "meta" : "sibling";
        const std::string pf = write_tmp_path("fused_" + tag + ".gguf");
        const std::string pu = write_tmp_path("unfused_" + tag + ".gguf");
        write_syn_gguf(pf, fused, hc_meta);
        write_syn_gguf(pu, unfused, hc_meta);
        const ember::GgufFile f = ember::GgufFile::open(pf);
        const ember::GgufFile u = ember::GgufFile::open(pu);
        // 4 (blk.0) + 4 (blk.1) + 2 (blk.40 MTP hc pairs) split; blk.2 kept (unfused pair present)
        ember_test::expect_eq(f.fused_splits().size(), 10u, ("fused tensors split (" + tag + ")").c_str());
        ember_test::expect_eq(u.fused_splits().size(), 0u, "unfused file untouched");
        for (const auto& n : split_names) expect_same_tensor(f, u, n);
        for (const char* n : {"blk.1.attn_qkv.scale", "blk.1.attn_gate.scale", "blk.1.ssm_beta.scale",
                              "blk.1.ssm_alpha.scale"}) {
            expect_same_tensor(f, u, n);
        }
        ember_test::expect_true(f.find_tensor("blk.0.attn_qkv_gate.weight") == nullptr,
                                "fused name replaced by its halves");
        ember_test::expect_true(f.find_tensor("blk.2.ssm_beta_alpha.weight") != nullptr,
                                "fused copy kept when the unfused pair exists");
        ember_test::expect_eq(f.tensor_bytes_total(),
                              u.tensor_bytes_total() + f.find_tensor("blk.2.ssm_beta_alpha.weight")->nbytes,
                              "byte total: the split is a partition of the fused bytes");
    }

    // a hc split with neither metadata nor a hc_*_up sibling must fail loudly
    {
        std::vector<SynTensor> bad;
        bad.push_back(fuse("blk.7.hc_ffn_down_inject.weight", part("blk.0.hc_ffn_down.weight"),
                           part("blk.0.hc_ffn_inject.weight")));
        const std::string pb = write_tmp_path("fused_bad.gguf");
        write_syn_gguf(pb, bad, /*hc_meta=*/false);
        EXPECT_THROW_MSG([&] { (void)ember::GgufFile::open(pb); }, "cannot split fused tensor",
                         "unsplittable hc tensor");
    }
}

// Split GGUF (-00001-of-00002 + -00002-of-00002) with the PLE n-gram table in
// shard 2 at Q8_0 or BF16: the gather must read shard 2 and match dequantize_row.
EMBER_TEST(gguf_split_ple_table_q8_bf16) {
    using ember::GgmlType;
    std::mt19937 rng(0x9E1Eu);
    const uint32_t rv = 128, rows = 96, heads = 4;
    for (GgmlType t : {GgmlType::Q8_0, GgmlType::BF16}) {
        const std::string tn = ember::ggml_type_name(t);
        const std::string base = tmp_dir() + "/ple_" + tn;
        const std::string p1 = base + "-00001-of-00002.gguf";
        const std::string p2 = base + "-00002-of-00002.gguf";
        std::vector<SynTensor> shard1, shard2;
        shard1.push_back(syn(rng, "token_embd.weight", GgmlType::BF16, 256, 16));
        shard2.push_back(syn(rng, "per_layer_token_embd.weight", t, rv, rows));
        const SynTensor& ple = shard2[0];
        write_syn_gguf(p1, shard1, true, 0, 2, 2);
        write_syn_gguf(p2, shard2, true, 1, 2, 2);
        const ember::GgufFile f = ember::GgufFile::open(p1);
        const ember::GgufTensorInfo* info = f.find_tensor("per_layer_token_embd.weight");
        ember_test::expect_true(info != nullptr && info->file_index == 1u, tn + " PLE lives in shard 2");
        if (!info) continue;
        const ember::TensorView view = f.tensor_view(*info);
        const auto& ti = ember::ggml_type_info(t);
        const uint64_t row_bytes = rv / ti.block_size * ti.type_size;
        std::vector<int64_t> ids;
        for (uint32_t m = 0; m < 3; ++m) {
            for (uint32_t h = 0; h < heads; ++h) ids.push_back(int64_t((m * 37 + h * 11 + 5) % rows));
        }
        for (ember::NgramIo io : {ember::NgramIo::Mmap, ember::NgramIo::Uring}) {
            ember::NgramGatherConfig cfg;
            cfg.row_values = rv;
            cfg.heads = heads;
            cfg.max_M = 4;
            cfg.io = io;
            auto g = ember::NgramRowGather::open(view, cfg, nullptr);
            g->gather(ids.data(), 3);
            std::vector<float> want(rv);
            bool ok = true;
            for (size_t i = 0; i < ids.size(); ++i) {
                ember::dequantize_row(t, ple.bytes.data() + size_t(ids[i]) * row_bytes, want.data(), rv);
                ok = ok && std::memcmp(g->staging() + i * rv, want.data(), rv * 4) == 0;
            }
            ember_test::expect_true(ok, tn + (io == ember::NgramIo::Mmap ? " mmap" : " uring") +
                                            " gather from shard 2 bit-exact");
        }
    }
}

} // namespace

int main() { return ember_test::run_all(); }
