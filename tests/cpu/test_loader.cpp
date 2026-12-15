// Tier-G loader tests (P1a, item 4): a full synthetic qwen4exp GGUF is
// written from the tiny spec (identity repack default), loaded onto the
// (null) device, and every buffer's bytes are compared with the source.
// Also: Q8_0 passthrough, a size-changing repack hook (the tracker must
// flag it), tied models, and the missing-tensor error path.
#include "ember/gguf.h"
#include "ember/loader.h"
#include "ember/model_spec.h"
#include "ember/runtime.h"
#include "ember/tensor_catalog.h"

#include "gguf_writer.h"
#include "harness.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

using ember::ExpectedTensor;
using ember::GgufKV;
using ember::GgufTensorInfo;
using ember::GgmlType;
using ember::GgufValue;
using ember::ModelSpec;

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

// The tiny spec from test_tensor_catalog.cpp (kept identical on purpose).
ModelSpec make_tiny_spec() {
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
    kv(k, A + ".embedding_length_per_layer_input", v_u64(4));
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

std::string tmp_dir() {
    static const std::string d = (fs::temp_directory_path() / "ember_loader_test").string();
    fs::create_directories(d);
    return d;
}

float content_value(uint64_t i, uint32_t tensor_seed) {
    return float(double(i) * 0.25 + double(tensor_seed));
}

struct WrittenGguf {
    std::string path;
    std::map<std::string, std::vector<uint8_t>> source; // name -> exact file bytes
    std::map<std::string, GgmlType> types;
    std::vector<std::string> order;
};

// Writes the full GGUF for the tiny spec. `tied` drops output.weight;
// `drop` omits one tensor name; `q8_gate` stores blk.0.attn_gate.weight
// (row length 64, a multiple of 32) as Q8_0.
WrittenGguf write_tiny_gguf(const std::string& name, bool tied, const std::string& drop,
                            bool q8_gate) {
    const ModelSpec spec = make_tiny_spec();
    const std::vector<ExpectedTensor> want = ember::expected_tensors(spec);
    ember_test::GgufBuilder g;

    struct T {
        const ExpectedTensor* e;
        GgmlType type;
        uint64_t nbytes;
        uint64_t offset;
    };
    std::vector<T> ts;
    uint64_t data_off = 0;
    for (const auto& e : want) {
        if (tied && e.name == "output.weight") continue;
        if (!drop.empty() && e.name == drop) continue;
        GgmlType type = GgmlType::F32;
        if (q8_gate && e.name == "blk.0.attn_gate.weight") type = GgmlType::Q8_0;
        const uint64_t nbytes = ember::ggml_nbytes(type, e.ne);
        g.tensor_info(e.name, uint32_t(type), e.ne, e.n_dims, data_off);
        ts.push_back({&e, type, nbytes, data_off});
        data_off = ember_test::align_up(data_off + nbytes, 32);
    }
    g.pad_to(ember_test::align_up(g.bytes().size(), 32), 0xAA);

    WrittenGguf out;
    out.path = tmp_dir() + "/" + name;
    std::vector<uint8_t> data(size_t(data_off), 0);
    for (size_t i = 0; i < ts.size(); ++i) {
        std::vector<uint8_t> bytes(size_t(ts[i].nbytes));
        uint64_t n_elem = 1;
        for (uint32_t d = 0; d < ts[i].e->n_dims; ++d) n_elem *= ts[i].e->ne[d];
        if (ts[i].type == GgmlType::F32) {
            for (uint64_t j = 0; j < n_elem; ++j) {
                const float v = content_value(j, uint32_t(i));
                std::memcpy(bytes.data() + j * 4, &v, 4);
            }
        } else {
            uint32_t st = 0x1234567u + uint32_t(i);
            for (size_t j = 0; j < bytes.size(); ++j) {
                st = st * 1664525u + 1013904223u;
                bytes[j] = uint8_t(st >> 24);
            }
        }
        std::memcpy(data.data() + ts[i].offset, bytes.data(), bytes.size());
        out.source[ts[i].e->name] = bytes;
        out.types[ts[i].e->name] = ts[i].type;
        out.order.push_back(ts[i].e->name);
    }
    g.raw(data.data(), data.size());
    g.finalize();
    ember_test::write_file(out.path, g.bytes());
    return out;
}

bool bytes_equal(const void* a, const void* b, uint64_t n) {
    return std::memcmp(a, b, size_t(n)) == 0;
}

} // namespace

int main() {
    const ModelSpec spec = make_tiny_spec();

    // ---- identity load: every Tier-G buffer equals its file bytes --------
    {
        const char* ctx = "loader.identity";
        const int before = ember_test::failures();
        const WrittenGguf w = write_tiny_gguf("tiny.gguf", /*tied=*/false, "", /*q8_gate=*/true);
        auto file = ember::GgufFile::open(w.path);
        const ember::Catalog cat = ember::build_catalog(spec, file.tensors());
        ember_test::expect_true(cat.ok(), "catalog ok");

        auto dev = ember::rt::Device::open_null();
        ember::LoadedModel lm;
        const ember::LoadReport rep = ember::load_tier_g(*dev, file, spec, cat, lm);
        ember_test::expect_eq(rep.loaded, uint32_t(lm.tensors.size()), "loaded count");
        ember_test::expect_true(rep.repacked == 0, "identity: nothing repacked");
        // experts and the n-gram table were counted and skipped
        ember_test::expect_eq(rep.skipped_expert, uint32_t(4 * 3), "3 expert tensors x 4 layers");
        ember_test::expect_eq(rep.skipped_ngram, uint32_t(1), "one n-gram table");

        for (const auto& t : lm.tensors) {
            const auto src = w.source.find(t.name);
            ember_test::expect_true(src != w.source.end(), ("present " + t.name).c_str());
            if (src == w.source.end()) continue;
            ember_test::expect_eq(t.dev_bytes, src->second.size(),
                                 ("size " + t.name).c_str());
            if (t.dev_bytes != src->second.size()) continue;
            if (!bytes_equal(t.data(), src->second.data(), t.dev_bytes)) {
                std::fprintf(stderr, "FAIL [%s] %s: device bytes differ from the file\n",
                             ctx, t.name.c_str());
                ++ember_test::failures();
            }
        }

        // the Q8_0 tensor passed through raw (identity repack keeps ggml
        // block layout; the Phase-1b GEMV will consume it in place)
        {
            const ember::LoadedTensor* gate = lm.find("blk.0.attn_gate.weight");
            ember_test::expect_true(gate != nullptr, "gate tensor");
            ember_test::expect_eq(uint32_t(gate->type), uint32_t(GgmlType::Q8_0), "gate Q8_0");
            const uint64_t n_elem = 64 * 48;
            ember_test::expect_eq(gate->dev_bytes, n_elem / 32 * 34, "Q8_0 packed bytes");
        }
        // the embedding stays zero-copy on the GGUF mmap (not pinned host / not device)
        uint64_t emb_bytes = 0;
        {
            const ember::LoadedTensor* emb = lm.find("token_embd.weight");
            ember_test::expect_true(emb != nullptr, "token embedding");
            if (emb != nullptr) {
                emb_bytes = emb->dev_bytes;
                ember_test::expect_true(!emb->host_pinned, "not pinned host");
                ember_test::expect_true(emb->mmap_ptr != nullptr, "zero-copy mmap ptr");
                ember_test::expect_true(emb->buf.dev == nullptr && emb->host_buf.host == nullptr,
                                        "no device or pinned-host alloc for token_embd");
            }
        }

        // tracker: planned == actual (device-resident tensors only; token_embd is mmap)
        auto& tr = dev->tracker();
        const uint64_t tracked_bytes = lm.total_bytes() - emb_bytes;
        ember_test::expect_eq(tr.planned_bytes(), tracked_bytes, "planned == tracked device bytes");
        ember_test::expect_eq(tr.live_bytes(), tracked_bytes, "live == tracked device bytes");
        ember_test::expect_eq(tr.live_bytes(ember::rt::MemClass::PinnedHost), uint64_t(0),
                              "zero pinned host RAM for token_embd");
        const std::string rep_str = tr.report();
        ember_test::expect_true(rep_str.find("MISMATCH") == std::string::npos,
                                "no mismatches");
        ember_test::expect_true(rep_str.find("UNPLANNED") == std::string::npos,
                                "nothing unplanned");
        if (ember_test::failures() == before) std::printf("ok   %s\n", ctx);
    }

    // ---- plan-vs-actual guardrail: a size-changing repack hook ------------
    {
        const char* ctx = "loader.repack_hook";
        const int before = ember_test::failures();
        const WrittenGguf w = write_tiny_gguf("tiny2.gguf", false, "", false);
        auto file = ember::GgufFile::open(w.path);
        const ember::Catalog cat = ember::build_catalog(spec, file.tensors());

        auto dev = ember::rt::Device::open_null();
        ember::RepackHooks hooks;
        hooks.by_type[GgmlType::F32] = [](const uint8_t* data, uint64_t nbytes) {
            // a stand-in for the real P1b repack: 2 bytes shorter
            return std::vector<uint8_t>(data, data + nbytes - 2);
        };
        ember::LoadedModel lm;
        const ember::LoadReport rep = ember::load_tier_g(*dev, file, spec, cat, lm, hooks);
        ember_test::expect_eq(rep.repacked, uint32_t(lm.tensors.size()), "every F32 repacked");
        const std::string rep_str = dev->tracker().report();
        ember_test::expect_true(rep_str.find("MISMATCH") != std::string::npos,
                                "size-changing hook flagged");
        ember_test::expect_true(rep_str.find("WARNING: plan and actual differ") != std::string::npos,
                                "guardrail warning present");
        if (ember_test::failures() == before) std::printf("ok   %s\n", ctx);
    }

    // ---- tied model: output.weight optional -------------------------------
    {
        const char* ctx = "loader.tied";
        const int before = ember_test::failures();
        const WrittenGguf w = write_tiny_gguf("tied.gguf", /*tied=*/true, "", false);
        auto file = ember::GgufFile::open(w.path);
        const ember::Catalog cat = ember::build_catalog(spec, file.tensors());
        auto dev = ember::rt::Device::open_null();
        ember::LoadedModel lm;
        ember::load_tier_g(*dev, file, spec, cat, lm);
        ember_test::expect_true(lm.find("output.weight") == nullptr, "no lm_head on tied");
        ember_test::expect_true(lm.find("token_embd.weight") != nullptr, "embedding loaded");
        if (ember_test::failures() == before) std::printf("ok   %s\n", ctx);
    }

    // ---- missing required tensor: clear error naming it ---------------------
    {
        const char* ctx = "loader.missing";
        const int before = ember_test::failures();
        const WrittenGguf w = write_tiny_gguf("holed.gguf", false, "blk.2.attn_qkv.weight",
                                              false);
        auto file = ember::GgufFile::open(w.path);
        const ember::Catalog cat = ember::build_catalog(spec, file.tensors());
        ember_test::expect_true(!cat.ok(), "catalog sees the hole");
        auto dev = ember::rt::Device::open_null();
        ember::LoadedModel lm;
        EXPECT_THROW_MSG([&] { (void)ember::load_tier_g(*dev, file, spec, cat, lm); },
                          "blk.2.attn_qkv.weight", "missing tensor named");
        if (ember_test::failures() == before) std::printf("ok   %s\n", ctx);
    }

    std::printf("%s: loader, %d failure%s\n",
                ember_test::failures() == 0 ? "PASS" : "FAIL", ember_test::failures(),
                ember_test::failures() == 1 ? "" : "s");
    return ember_test::failures() == 0 ? 0 : 1;
}
