// ember — DFlash2 Phase D1+D2 CPU unit tests:
//   - Safetensors single & sharded reader + negative error checks
//   - DFlash2Spec parsing (35B is_causal=true/q_dim==H & Flash-Next is_causal=false/q_dim!=H)
//   - Unified DFlash2Weights::load from synthetic BF16 Safetensors AND synthetic FITQ (.fitq t6 & plain8)
//   - VRAM vs pinned-RAM codebook placement
//   - CPU SIMD CandidateSelector (Scalar / AVX2 / AVX-512) parity vs fp64 reference
#include "ember/dflash2.h"
#include "ember/fitq.h"
#include "ember/mini_json.h"
#include "ember/safetensors.h"

#include "../../src/core/sha256.h"
#include "harness.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <string>
#include <unistd.h>
#include <vector>

using namespace ember;
using namespace ember_test;
namespace fs = std::filesystem;
namespace mj = ember::mjson;

namespace {

fs::path make_temp_dir(const std::string& tag) {
    fs::path p = fs::temp_directory_path() /
                 ("ember_dflash2_test_" + tag + "_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(p, ec);
    fs::create_directories(p);
    return p;
}

uint16_t f32_to_bf16(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, 4);
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    return uint16_t(bits >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t bits = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// Minimal synthetic safetensors writer
struct StWriteEntry {
    std::string           name;
    std::string           dtype;
    std::vector<uint64_t> shape;
    std::vector<uint8_t>  bytes;
};

void write_safetensors_file(const fs::path& path, const std::vector<StWriteEntry>& entries,
                            bool include_metadata = true) {
    mj::Value hdr = mj::make_object();
    if (include_metadata) {
        mj::Value meta = mj::make_object();
        mj::set(meta, "format", mj::make_string("pt"));
        mj::set(hdr, "__metadata__", std::move(meta));
    }
    uint64_t offset = 0;
    for (const auto& e : entries) {
        mj::Value obj = mj::make_object();
        mj::set(obj, "dtype", mj::make_string(e.dtype));
        mj::Value shp = mj::make_array();
        for (uint64_t d : e.shape) shp.arr.push_back(mj::make_int(int64_t(d)));
        mj::set(obj, "shape", std::move(shp));
        mj::Value offs = mj::make_array();
        offs.arr.push_back(mj::make_int(int64_t(offset)));
        offset += e.bytes.size();
        offs.arr.push_back(mj::make_int(int64_t(offset)));
        mj::set(obj, "data_offsets", std::move(offs));
        mj::set(hdr, e.name, std::move(obj));
    }
    const std::string hdr_str = mj::canonical(hdr);
    const uint64_t hdr_len = hdr_str.size();
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&hdr_len), 8);
    out.write(hdr_str.data(), std::streamsize(hdr_str.size()));
    for (const auto& e : entries) {
        if (!e.bytes.empty()) {
            out.write(reinterpret_cast<const char*>(e.bytes.data()), std::streamsize(e.bytes.size()));
        }
    }
}

void write_text(const fs::path& p, const std::string& text) {
    std::ofstream out(p, std::ios::binary);
    out.write(text.data(), std::streamsize(text.size()));
}

mj::Value make_draft_config_json(const DFlash2Spec& s) {
    mj::Value cfg = mj::make_object();
    mj::Value arch = mj::make_array();
    arch.arr.push_back(mj::make_string("DFlash2DraftModel"));
    mj::set(cfg, "architectures", std::move(arch));
    mj::set(cfg, "num_hidden_layers", mj::make_int(s.num_hidden_layers));
    mj::set(cfg, "hidden_size", mj::make_int(s.hidden_size));
    mj::set(cfg, "intermediate_size", mj::make_int(s.intermediate_size));
    mj::set(cfg, "num_attention_heads", mj::make_int(s.num_attention_heads));
    mj::set(cfg, "num_key_value_heads", mj::make_int(s.num_key_value_heads));
    mj::set(cfg, "head_dim", mj::make_int(s.head_dim));
    mj::set(cfg, "vocab_size", mj::make_int(s.vocab_size));
    mj::set(cfg, "rms_norm_eps", mj::make_real(double(s.rms_norm_eps)));
    mj::set(cfg, "sliding_window", mj::make_int(s.sliding_window));
    mj::set(cfg, "is_causal", mj::make_bool(s.is_causal));
    mj::set(cfg, "rope_theta", mj::make_real(double(s.rope_theta)));
    mj::set(cfg, "partial_rotary_factor", mj::make_real(double(s.partial_rotary_factor)));
    mj::set(cfg, "block_size", mj::make_int(s.block_size));
    mj::set(cfg, "mask_token_id", mj::make_int(s.mask_token_id));
    mj::set(cfg, "conv_kernel_size", mj::make_int(s.conv_kernel_size));
    mj::set(cfg, "conv_group_size", mj::make_int(s.conv_group_size));
    mj::set(cfg, "selector_rank", mj::make_int(s.selector_rank));
    mj::set(cfg, "selector_top_k", mj::make_int(s.selector_top_k));
    mj::set(cfg, "output_multiplier", mj::make_real(double(s.output_multiplier)));
    mj::set(cfg, "final_logit_softcapping", mj::make_null());
    mj::set(cfg, "has_embed_tokens", mj::make_bool(false));
    mj::Value taps = mj::make_array();
    for (uint32_t l : s.target_layer_ids) taps.arr.push_back(mj::make_int(l));
    mj::set(cfg, "target_layer_ids", std::move(taps));
    return cfg;
}

std::vector<uint8_t> make_bf16_pattern(uint64_t n, float val) {
    std::vector<uint8_t> out(size_t(n) * 2);
    const uint16_t b = f32_to_bf16(val);
    for (uint64_t i = 0; i < n; ++i) {
        std::memcpy(out.data() + i * 2, &b, 2);
    }
    return out;
}

void write_synthetic_dflash2_safetensors(const fs::path& dir, const DFlash2Spec& s) {
    write_text(dir / "config.json", mj::canonical(make_draft_config_json(s)));

    std::vector<StWriteEntry> entries;
    auto add_bf16 = [&](const std::string& name, std::vector<uint64_t> shape, float val) {
        uint64_t n = 1;
        for (uint64_t d : shape) n *= d;
        entries.push_back({name, "BF16", std::move(shape), make_bf16_pattern(n, val)});
    };

    const uint32_t H = s.hidden_size;
    const uint32_t I = s.intermediate_size;
    const uint32_t q_dim = s.q_dim();
    const uint32_t kv_dim = s.kv_dim();
    const uint32_t hd = s.head_dim;
    const uint32_t kp_out = s.conv_proj_out_dim();

    add_bf16("fc.weight", {H, s.fc_in_dim()}, 0.125f);
    add_bf16("hidden_norm.weight", {H}, 0.75f); // plain w (NOT +1)
    add_bf16("norm.weight", {H}, 1.25f);

    for (uint32_t i = 0; i < s.num_hidden_layers; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        add_bf16(p + "input_layernorm.weight", {H}, 0.5f);
        add_bf16(p + "post_attention_layernorm.weight", {H}, 0.5f);
        add_bf16(p + "attention_conv.base_kernel", {2, s.conv_kernel_size, H}, 0.25f);
        add_bf16(p + "attention_conv.kernel_projection.weight", {kp_out, H}, 0.0625f);
        add_bf16(p + "mlp_conv.base_kernel", {2, s.conv_kernel_size, H}, 0.25f);
        add_bf16(p + "mlp_conv.kernel_projection.weight", {kp_out, H}, 0.0625f);
        add_bf16(p + "self_attn.q_proj.weight", {q_dim, H}, 0.0625f);
        add_bf16(p + "self_attn.k_proj.weight", {kv_dim, H}, 0.0625f);
        add_bf16(p + "self_attn.v_proj.weight", {kv_dim, H}, 0.0625f);
        add_bf16(p + "self_attn.o_proj.weight", {H, q_dim}, 0.0625f);
        add_bf16(p + "self_attn.q_norm.weight", {hd}, 0.875f);
        add_bf16(p + "self_attn.k_norm.weight", {hd}, 0.875f);
        add_bf16(p + "mlp.gate_proj.weight", {I, H}, 0.0625f);
        add_bf16(p + "mlp.up_proj.weight", {I, H}, 0.0625f);
        add_bf16(p + "mlp.down_proj.weight", {H, I}, 0.0625f);
    }

    add_bf16("candidate_selector.hidden_projection.weight", {s.selector_rank, H}, 0.125f);
    add_bf16("candidate_selector.predecessor_codebook", {s.vocab_size, s.selector_rank}, 0.5f);
    add_bf16("candidate_selector.successor_codebook", {s.vocab_size, s.selector_rank}, -0.25f);

    write_safetensors_file(dir / "model.safetensors", entries);
}

// Synthetic FITQ v1.0 writer for DFlash2 drafter tests (supports packed t6 & plain8).
struct FitqBuilder {
    struct Rec {
        std::string name;
        mj::Value   meta;
        std::map<std::string, std::vector<uint8_t>> parts;
    };
    std::vector<Rec> recs;

    void add_exact_bf16(const std::string& name, int layer, const std::string& role,
                        std::vector<uint64_t> shape, float val) {
        uint64_t n = 1;
        for (uint64_t d : shape) n *= d;
        mj::Value m = mj::make_object();
        mj::set(m, "kind", mj::make_string("exact"));
        mj::set(m, "layer", mj::make_int(layer));
        mj::set(m, "role", mj::make_string(role));
        mj::set(m, "dtype", mj::make_string("BF16"));
        mj::Value shp = mj::make_array();
        for (uint64_t d : shape) shp.arr.push_back(mj::make_int(int64_t(d)));
        mj::set(m, "shape", std::move(shp));
        Rec r;
        r.name = name;
        r.meta = std::move(m);
        r.parts["data"] = make_bf16_pattern(n, val);
        recs.push_back(std::move(r));
    }

    void add_signs(const std::string& name, int layer, uint32_t n, uint32_t block) {
        mj::Value m = mj::make_object();
        mj::set(m, "kind", mj::make_string("signs"));
        mj::set(m, "layer", mj::make_int(layer));
        mj::set(m, "role", mj::make_string("signs"));
        mj::set(m, "n", mj::make_int(n));
        mj::set(m, "block", mj::make_int(block));
        mj::Value shp = mj::make_array();
        shp.arr.push_back(mj::make_int(n));
        mj::set(m, "shape", std::move(shp));
        const uint32_t nw = (n + 31u) / 32u;
        std::vector<uint8_t> bits(size_t(nw) * 4, 0);
        // deterministic alternating sign pattern within n bits
        for (uint32_t i = 0; i < n; ++i) {
            if ((i & 3u) == 1u) bits[i >> 3] |= uint8_t(1u << (i & 7u));
        }
        Rec r;
        r.name = name;
        r.meta = std::move(m);
        r.parts["bits"] = std::move(bits);
        recs.push_back(std::move(r));
    }

    void add_linear_t6(const std::string& name, int layer, const std::string& role,
                       uint32_t N, uint32_t K, uint32_t rot_in, const std::string& sign_in) {
        const fitq::CodeInfo& ci = fitq::kCodes[fitq::kT6];
        mj::Value m = mj::make_object();
        mj::set(m, "kind", mj::make_string("packed"));
        mj::set(m, "layer", mj::make_int(layer));
        mj::set(m, "role", mj::make_string(role));
        mj::set(m, "code", mj::make_string("t6"));
        mj::set(m, "effort", mj::make_string("high"));
        mj::set(m, "unit", mj::make_real(double(0.0625f)));
        mj::set(m, "centre", mj::make_real(double(ci.c256) / 256.0));
        mj::set(m, "L", mj::make_int(ci.L));
        mj::set(m, "kS", mj::make_int(ci.kS));
        mj::set(m, "V", mj::make_int(4));
        mj::set(m, "rot_in", mj::make_int(rot_in));
        mj::set(m, "rot_out", mj::make_int(1));
        if (sign_in.empty()) mj::set(m, "sign_in", mj::make_null());
        else mj::set(m, "sign_in", mj::make_string(sign_in));
        mj::Value shp = mj::make_array();
        shp.arr.push_back(mj::make_int(N));
        shp.arr.push_back(mj::make_int(K));
        mj::set(m, "shape", std::move(shp));

        const uint64_t n_tiles = uint64_t(N / 16u) * uint64_t(K / 16u);
        std::vector<uint8_t> streams(size_t(n_tiles * ci.W * 4u), 0);
        std::vector<uint8_t> s_row(size_t(N) * 2u);
        const uint16_t s_one = fitq::f32_to_f16(1.0f);
        for (uint32_t r = 0; r < N; ++r) std::memcpy(s_row.data() + r * 2, &s_one, 2);

        Rec r;
        r.name = name;
        r.meta = std::move(m);
        r.parts["s_row"] = std::move(s_row);
        r.parts["streams"] = std::move(streams);
        recs.push_back(std::move(r));
    }

    void add_linear_plain8(const std::string& name, int layer, const std::string& role,
                           uint32_t N, uint32_t K) {
        mj::Value m = mj::make_object();
        mj::set(m, "kind", mj::make_string("plain8"));
        mj::set(m, "layer", mj::make_int(layer));
        mj::set(m, "role", mj::make_string(role));
        mj::set(m, "rot_in", mj::make_int(1));
        mj::set(m, "rot_out", mj::make_int(1));
        mj::set(m, "sign_in", mj::make_null());
        mj::Value shp = mj::make_array();
        shp.arr.push_back(mj::make_int(N));
        shp.arr.push_back(mj::make_int(K));
        mj::set(m, "shape", std::move(shp));

        std::vector<uint8_t> u8(size_t(N) * K, 129u);
        std::vector<uint8_t> s_row(size_t(N) * 2u);
        const uint16_t s_one = fitq::f32_to_f16(0.5f);
        for (uint32_t r = 0; r < N; ++r) std::memcpy(s_row.data() + r * 2, &s_one, 2);

        Rec r;
        r.name = name;
        r.meta = std::move(m);
        r.parts["s_row"] = std::move(s_row);
        r.parts["u8"] = std::move(u8);
        recs.push_back(std::move(r));
    }

    void write(const fs::path& out_path, const DFlash2Spec& s, const std::string& target_mt) {
        auto align64 = [](uint64_t v) { return (v + 63u) & ~uint64_t(63); };
        std::sort(recs.begin(), recs.end(), [](const Rec& a, const Rec& b) { return a.name < b.name; });

        std::vector<uint8_t> payload;
        mj::Value tensors_obj = mj::make_object();
        mj::Value tsha_obj = mj::make_object();

        for (auto& r : recs) {
            mj::Value parts_obj = mj::make_object();
            Sha256 th;
            for (const auto& [pname, bytes] : r.parts) {
                const uint64_t off = align64(payload.size());
                payload.resize(size_t(off), 0);
                payload.insert(payload.end(), bytes.begin(), bytes.end());
                mj::Value arr = mj::make_array();
                arr.arr.push_back(mj::make_int(int64_t(off)));
                arr.arr.push_back(mj::make_int(int64_t(bytes.size())));
                mj::set(parts_obj, pname, std::move(arr));
                th.update(bytes.data(), bytes.size());
            }
            mj::set(r.meta, "parts", std::move(parts_obj));
            mj::set(tensors_obj, r.name, std::move(r.meta));
            mj::set(tsha_obj, r.name, mj::make_string(th.final_hex()));
        }

        const std::string tsha_canon = mj::canonical(tsha_obj);
        const std::string tensors_canon = mj::canonical(tensors_obj);
        Sha256 wh;
        wh.update(std::string("{\"tensor_sha256\":"));
        wh.update(tsha_canon);
        wh.update(std::string(",\"tensors\":"));
        wh.update(tensors_canon);
        wh.update(std::string("}"));
        const std::string wsha = wh.final_hex();

        mj::Value names = mj::make_object();
        mj::set(names, "embedding", mj::make_string("embed_tokens"));
        mj::set(names, "experts", mj::make_string("experts"));
        mj::set(names, "head", mj::make_string("lm_head"));
        mj::set(names, "layers", mj::make_string("layers"));

        mj::Value drafter = mj::make_object();
        mj::Value dsrc = mj::make_object();
        mj::set(dsrc, "config", make_draft_config_json(s));
        mj::set(drafter, "source", std::move(dsrc));
        mj::Value dtarget = mj::make_object();
        mj::set(dtarget, "model_type", mj::make_string(target_mt));
        mj::set(drafter, "target", std::move(dtarget));

        mj::Value meta = mj::make_object();
        mj::set(meta, "drafter", std::move(drafter));
        mj::set(meta, "names", std::move(names));
        mj::set(meta, "signature", mj::make_string(std::string(64, '0')));
        mj::set(meta, "snapshot", mj::make_string("1.0"));
        mj::set(meta, "tensor_sha256", std::move(tsha_obj));
        mj::set(meta, "weights_sha256", mj::make_string(wsha));

        mj::Value root = mj::make_object();
        mj::set(root, "format", mj::make_string("FITQ"));
        mj::set(root, "meta", std::move(meta));
        mj::set(root, "tensors", std::move(tensors_obj));
        mj::set(root, "version", mj::make_int(1));

        std::string hdr = mj::canonical(root);
        const std::string sig = Sha256::hex(hdr);
        const std::string tag = "\"signature\":\"";
        const size_t pos = hdr.find(tag);
        hdr.replace(pos + tag.size(), 64, sig);

        const uint64_t H = align64(16 + hdr.size()) - 16;
        hdr.append(size_t(H - hdr.size()), ' ');

        std::ofstream out(out_path, std::ios::binary);
        out.write("FITQ", 4);
        const uint32_t ver = 1;
        out.write(reinterpret_cast<const char*>(&ver), 4);
        out.write(reinterpret_cast<const char*>(&H), 8);
        out.write(hdr.data(), std::streamsize(hdr.size()));
        if (!payload.empty()) {
            out.write(reinterpret_cast<const char*>(payload.data()), std::streamsize(payload.size()));
        }
    }
};

void write_synthetic_dflash2_fitq(const fs::path& path, const DFlash2Spec& s, bool use_t6,
                                  const std::string& target_mt) {
    FitqBuilder fb;
    const uint32_t H = s.hidden_size;
    const uint32_t I = s.intermediate_size;
    const uint32_t q_dim = s.q_dim();
    const uint32_t kv_dim = s.kv_dim();
    const uint32_t hd = s.head_dim;
    const uint32_t kp_out = s.conv_proj_out_dim();

    auto add_lin = [&](const std::string& name, int layer, const std::string& role,
                       uint32_t N, uint32_t K, uint32_t rot_in) {
        if (use_t6) {
            const std::string sname = "DRAFT.in." + name;
            fb.add_signs(sname, layer, K, rot_in);
            fb.add_linear_t6(name, layer, role, N, K, rot_in, sname);
        } else {
            fb.add_linear_plain8(name, layer, role, N, K);
        }
    };

    add_lin("fc.weight", -1, "draft", H, s.fc_in_dim(), 64u);
    fb.add_exact_bf16("hidden_norm.weight", -1, "norm", {H}, 0.75f);
    fb.add_exact_bf16("norm.weight", -1, "norm", {H}, 1.25f);

    for (uint32_t i = 0; i < s.num_hidden_layers; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        fb.add_exact_bf16(p + "input_layernorm.weight", int(i), "norm", {H}, 0.5f);
        fb.add_exact_bf16(p + "post_attention_layernorm.weight", int(i), "norm", {H}, 0.5f);
        fb.add_exact_bf16(p + "attention_conv.base_kernel", int(i), "conv", {2, s.conv_kernel_size, H}, 0.25f);
        add_lin(p + "attention_conv.kernel_projection.weight", int(i), "draft", kp_out, H, 64u);
        fb.add_exact_bf16(p + "mlp_conv.base_kernel", int(i), "conv", {2, s.conv_kernel_size, H}, 0.25f);
        add_lin(p + "mlp_conv.kernel_projection.weight", int(i), "draft", kp_out, H, 64u);
        add_lin(p + "self_attn.q_proj.weight", int(i), "attn", q_dim, H, 64u);
        add_lin(p + "self_attn.k_proj.weight", int(i), "attn", kv_dim, H, 64u);
        add_lin(p + "self_attn.v_proj.weight", int(i), "attn", kv_dim, H, 64u);
        add_lin(p + "self_attn.o_proj.weight", int(i), "attn", H, q_dim, 64u);
        fb.add_exact_bf16(p + "self_attn.q_norm.weight", int(i), "norm", {hd}, 0.875f);
        fb.add_exact_bf16(p + "self_attn.k_norm.weight", int(i), "norm", {hd}, 0.875f);
        add_lin(p + "mlp.gate_proj.weight", int(i), "mlp", I, H, 64u);
        add_lin(p + "mlp.up_proj.weight", int(i), "mlp", I, H, 64u);
        add_lin(p + "mlp.down_proj.weight", int(i), "mlp", H, I, 64u);
    }

    add_lin("candidate_selector.hidden_projection.weight", -1, "draft", s.selector_rank, H, 64u);
    fb.add_exact_bf16("candidate_selector.predecessor_codebook", -1, "codebook", {s.vocab_size, s.selector_rank}, 0.5f);
    fb.add_exact_bf16("candidate_selector.successor_codebook", -1, "codebook", {s.vocab_size, s.selector_rank}, -0.25f);

    fb.write(path, s, target_mt);
}

DFlash2Spec make_tiny_35b_spec() {
    DFlash2Spec s;
    s.num_hidden_layers = 2;
    s.hidden_size = 64;
    s.intermediate_size = 128;
    s.num_attention_heads = 2;
    s.num_key_value_heads = 1;
    s.head_dim = 32; // q_dim == 64 == H
    s.vocab_size = 64;
    s.rms_norm_eps = 1e-6f;
    s.sliding_window = 32;
    s.is_causal = true;
    s.rope_theta = 10000000.0f;
    s.block_size = 8;
    s.mask_token_id = 63;
    s.target_layer_ids = {1, 3, 5};
    s.conv_kernel_size = 2;
    s.conv_group_size = 16;
    s.selector_rank = 32;
    s.selector_top_k = 8;
    return s;
}

DFlash2Spec make_tiny_flash_spec() {
    DFlash2Spec s = make_tiny_35b_spec();
    s.hidden_size = 64;
    s.num_attention_heads = 4;
    s.num_key_value_heads = 2;
    s.head_dim = 32; // q_dim == 128 != H == 64!
    s.is_causal = false;
    s.rope_theta = 10000.0f;
    s.target_layer_ids = {0, 2, 4, 6, 8};
    return s;
}

} // namespace

EMBER_TEST(safetensors_single_and_sharded) {
    const fs::path dir = make_temp_dir("st");

    // 1. Single file with multiple dtypes
    std::vector<StWriteEntry> single;
    {
        std::vector<uint8_t> bf = make_bf16_pattern(6, 1.5f);
        single.push_back({"w_bf16", "BF16", {2, 3}, bf});
        std::vector<uint8_t> f32(4 * 4);
        float vals[4] = {1.0f, -2.0f, 3.5f, 4.25f};
        std::memcpy(f32.data(), vals, sizeof(vals));
        single.push_back({"w_f32", "F32", {4}, f32});
        std::vector<uint8_t> i64(2 * 8);
        int64_t iv[2] = {42, -7};
        std::memcpy(i64.data(), iv, sizeof(iv));
        single.push_back({"w_i64", "I64", {2}, i64});
        std::vector<uint8_t> u8 = {1, 2, 3};
        single.push_back({"w_u8", "U8", {3}, u8});
    }
    write_safetensors_file(dir / "single.safetensors", single);
    auto st = SafetensorsSet::open((dir / "single.safetensors").string());
    expect_eq(st->tensors().size(), 4, "tensor count");
    const auto& t_f32 = st->require("w_f32");
    expect_true(t_f32.dtype == SafetensorsDtype::F32, "f32 dtype");
    expect_eq(t_f32.nbytes, 16, "f32 nbytes");
    float got_f32[4] = {};
    std::memcpy(got_f32, t_f32.data, sizeof(got_f32));
    expect_near(got_f32[2], 3.5, 1e-6, "f32 val");

    // 2. Sharded checkpoint
    const fs::path sdir = dir / "sharded";
    fs::create_directories(sdir);
    write_safetensors_file(sdir / "model-00001-of-00002.safetensors", {single[0], single[1]});
    write_safetensors_file(sdir / "model-00002-of-00002.safetensors", {single[2], single[3]});
    mj::Value idx = mj::make_object();
    mj::Value wm = mj::make_object();
    mj::set(wm, "w_bf16", mj::make_string("model-00001-of-00002.safetensors"));
    mj::set(wm, "w_f32", mj::make_string("model-00001-of-00002.safetensors"));
    mj::set(wm, "w_i64", mj::make_string("model-00002-of-00002.safetensors"));
    mj::set(wm, "w_u8", mj::make_string("model-00002-of-00002.safetensors"));
    mj::set(idx, "weight_map", std::move(wm));
    write_text(sdir / "model.safetensors.index.json", mj::canonical(idx));

    auto sh = SafetensorsSet::open(sdir.string());
    expect_eq(sh->shard_paths().size(), 2, "shard count");
    expect_eq(sh->tensors().size(), 4, "sharded tensor count");
    expect_eq(sh->require("w_i64").shard_index, 1, "shard index");

    // 3. Negative checks
    write_text(dir / "short.safetensors", "abc");
    EXPECT_THROW_MSG([&] { SafetensorsSet::open((dir / "short.safetensors").string()); },
                     "shorter than 8", "short file");

    // Bad data_offsets past EOF
    {
        const std::string bad_hdr = "{\"a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,999]}}";
        const uint64_t hl = bad_hdr.size();
        std::ofstream out(dir / "oob.safetensors", std::ios::binary);
        out.write(reinterpret_cast<const char*>(&hl), 8);
        out.write(bad_hdr.data(), std::streamsize(bad_hdr.size()));
        const char zeros[16] = {};
        out.write(zeros, 16);
    }
    EXPECT_THROW_MSG([&] { SafetensorsSet::open((dir / "oob.safetensors").string()); },
                     "out of payload bounds", "oob offset");

    std::error_code ec;
    fs::remove_all(dir, ec);
}

EMBER_TEST(dflash2_spec_validation) {
    DFlash2Spec s35 = make_tiny_35b_spec();
    DFlash2Spec parsed35 = DFlash2Spec::from_json(make_draft_config_json(s35));
    expect_true(parsed35.is_causal, "35b is_causal");
    expect_near(parsed35.rope_theta, 1e7, 1.0, "35b rope_theta");
    expect_eq(parsed35.q_dim(), parsed35.hidden_size, "35b q_dim == H");

    DFlash2Spec sfl = make_tiny_flash_spec();
    DFlash2Spec parsedfl = DFlash2Spec::from_json(make_draft_config_json(sfl));
    expect_true(!parsedfl.is_causal, "flash is_causal false");
    expect_near(parsedfl.rope_theta, 1e4, 1.0, "flash rope_theta");
    expect_eq(parsedfl.q_dim(), 128, "flash q_dim != H");

    // Reject use_gemma_norm = true
    mj::Value bad = make_draft_config_json(s35);
    mj::set(bad, "use_gemma_norm", mj::make_bool(true));
    EXPECT_THROW_MSG([&] { DFlash2Spec::from_json(bad); }, "use_gemma_norm", "reject gemma norm");
}

EMBER_TEST(dflash2_load_safetensors_35b_and_flash) {
    auto dev = rt::Device::open_null();
    const fs::path dir = make_temp_dir("load_st");

    // 35B-like, VRAM codebooks
    const fs::path d35 = dir / "35b";
    fs::create_directories(d35);
    const DFlash2Spec s35 = make_tiny_35b_spec();
    write_synthetic_dflash2_safetensors(d35, s35);

    DFlash2LoadOptions opt_vram;
    opt_vram.codebooks_in_ram = false;
    DFlash2Weights w35 = DFlash2Weights::load(*dev, d35.string(), opt_vram);
    expect_true(w35.container == DFlash2ContainerKind::Safetensors, "safetensors kind");
    expect_true(!w35.codebooks_in_ram, "vram codebooks");
    expect_true(w35.pred_codebook_dev != nullptr && w35.pred_codebook_host == nullptr, "pred dev");
    expect_true(w35.succ_codebook_dev != nullptr && w35.succ_codebook_host == nullptr, "succ dev");
    expect_eq(w35.layers.size(), s35.num_hidden_layers, "layer count");
    // Verify plain w (0.75f, NOT 1.75f!)
    expect_near(w35.hidden_norm_f32[0], 0.75, 1e-6, "plain w hidden_norm");
    expect_near(w35.layers[0].q_norm_f32[0], 0.875, 1e-6, "plain w q_norm");

    // Flash-Next-like (q_dim != H, is_causal = false), pinned RAM codebooks
    const fs::path dfl = dir / "flash";
    fs::create_directories(dfl);
    const DFlash2Spec sfl = make_tiny_flash_spec();
    write_synthetic_dflash2_safetensors(dfl, sfl);

    DFlash2LoadOptions opt_ram;
    opt_ram.codebooks_in_ram = true;
    DFlash2Weights wfl = DFlash2Weights::load(*dev, dfl.string(), opt_ram);
    expect_true(wfl.codebooks_in_ram, "ram codebooks");
    expect_true(wfl.pred_codebook_host != nullptr && wfl.pred_codebook_dev == nullptr, "pred host");
    expect_true(wfl.succ_codebook_host != nullptr && wfl.succ_codebook_dev == nullptr, "succ host");
    expect_eq(wfl.layers[0].q_proj.N, 128, "flash q_proj N");
    expect_eq(wfl.layers[0].o_proj.K, 128, "flash o_proj K");
    expect_true(wfl.pinned_host_bytes == 2ull * sfl.vocab_size * sfl.selector_rank * 2ull,
                "pinned codebook bytes");

    std::error_code ec;
    fs::remove_all(dir, ec);
}

EMBER_TEST(dflash2_load_fitq_t6_and_plain8) {
    auto dev = rt::Device::open_null();
    const fs::path dir = make_temp_dir("load_fitq");

    // 1. FITQ t6 (Flash-Next spec)
    const fs::path f_t6 = dir / "flash_t6.fitq";
    const DFlash2Spec sfl = make_tiny_flash_spec();
    write_synthetic_dflash2_fitq(f_t6, sfl, /*use_t6=*/true, "qwen4_exp");

    DFlash2LoadOptions opt;
    opt.codebooks_in_ram = true;
    opt.verify_fitq_payload_sha256 = true;
    opt.expected_target_model_type = "qwen4_exp";
    DFlash2Weights wt6 = DFlash2Weights::load(*dev, f_t6.string(), opt);
    expect_true(wt6.container == DFlash2ContainerKind::Fitq, "fitq container");
    expect_true(wt6.fc.is_fitq, "fc is_fitq");
    expect_eq(wt6.fc.fitq.code, uint8_t(fitq::kT6), "fc code t6");
    expect_eq(wt6.fc.rot_in, 64, "fc rot_in");
    expect_true(wt6.fc.dev_in_signs != nullptr, "fc dev_in_signs");
    expect_eq(wt6.layers[0].q_proj.N, 128, "fitq flash q_proj N");

    // Target model_type mismatch must refuse
    opt.expected_target_model_type = "wrong_arch";
    EXPECT_THROW_MSG([&] { DFlash2Weights::load(*dev, f_t6.string(), opt); },
                     "does not match expected", "target model_type mismatch");

    // 2. FITQ plain8 (35B spec)
    const fs::path f_p8 = dir / "35b_plain8.fitq";
    const DFlash2Spec s35 = make_tiny_35b_spec();
    write_synthetic_dflash2_fitq(f_p8, s35, /*use_t6=*/false, "qwen4_moe");
    opt.expected_target_model_type = "qwen4_moe";
    opt.codebooks_in_ram = false;
    DFlash2Weights wp8 = DFlash2Weights::load(*dev, f_p8.string(), opt);
    expect_true(wp8.fc.is_fitq, "plain8 is_fitq");
    expect_eq(wp8.fc.fitq.code, uint8_t(fitq::kPlain8), "plain8 code");
    expect_eq(wp8.fc.rot_in, 1, "plain8 rot_in");
    expect_true(wp8.fc.dev_in_signs == nullptr, "plain8 no signs");

    std::error_code ec;
    fs::remove_all(dir, ec);
}

EMBER_TEST(dflash2_selector_cpu_isa_parity) {
    const uint32_t V = 128, E = 7, K = 16;
    for (uint32_t R : {256u, 135u}) { // both aligned and non-multiple-of-16 R
        spec::Rng rng(12345u + R);
        std::vector<uint16_t> pred_cb(size_t(V) * R), succ_cb(size_t(V) * R);
        for (size_t i = 0; i < pred_cb.size(); ++i) {
            pred_cb[i] = f32_to_bf16(float(rng.next_f64() * 2.0 - 1.0));
            succ_cb[i] = f32_to_bf16(float(rng.next_f64() * 2.0 - 1.0));
        }
        std::vector<float> z(size_t(E) * R);
        for (float& v : z) v = float(rng.next_f64() * 2.0 - 1.0);
        std::vector<int32_t> cands(size_t(E) * K);
        std::vector<float> unary(size_t(E) * K);
        for (uint32_t e = 0; e < E; ++e) {
            for (uint32_t c = 0; c < K; ++c) {
                cands[size_t(e) * K + c] = int32_t((e * 17u + c * 5u + 3u) % V);
                unary[size_t(e) * K + c] = float(rng.next_f64() * 4.0 - 2.0);
            }
        }
        const int32_t anchor = 7;

        // Independent fp64 oracle
        std::vector<double> ref_lat(size_t(E) * K * K, 0.0);
        for (uint32_t e = 0; e < E; ++e) {
            const uint32_t n_p = (e == 0) ? 1u : K;
            for (uint32_t p = 0; p < n_p; ++p) {
                const int32_t ptok = (e == 0) ? anchor : cands[size_t(e - 1) * K + p];
                for (uint32_t c = 0; c < K; ++c) {
                    const int32_t ctok = cands[size_t(e) * K + c];
                    double dot = 0.0;
                    for (uint32_t r = 0; r < R; ++r) {
                        dot += double(bf16_to_f32(pred_cb[size_t(ptok) * R + r])) *
                               double(z[size_t(e) * R + r]) *
                               double(bf16_to_f32(succ_cb[size_t(ctok) * R + r]));
                    }
                    ref_lat[(size_t(e) * K + p) * K + c] = double(unary[size_t(e) * K + c]) + dot;
                }
            }
        }

        for (DFlash2CpuIsa tier : {DFlash2CpuIsa::Scalar, DFlash2CpuIsa::Avx2, DFlash2CpuIsa::Avx512}) {
            std::vector<float> got(size_t(E) * K * K, -999.0f);
            dflash2_selector_lattice_cpu(pred_cb.data(), succ_cb.data(), z.data(), cands.data(),
                                         unary.data(), anchor, E, K, R, V, got.data(), tier);
            double max_err = 0.0;
            for (size_t i = 0; i < got.size(); ++i) {
                max_err = std::max(max_err, std::fabs(double(got[i]) - ref_lat[i]));
            }
            expect_true(max_err < 1e-4, "lattice tier parity");
        }

        // Greedy + stochastic walk checks
        auto greedy = dflash2_selector_cpu(pred_cb.data(), succ_cb.data(), z.data(), cands.data(),
                                           unary.data(), anchor, E, K, R, V, 0.0f, nullptr);
        expect_eq(greedy.draft_tokens.size(), E, "greedy len");
        for (uint32_t e = 0; e < E; ++e) {
            expect_near(greedy.proposals[e].prob_of(greedy.draft_tokens[e]), 1.0, 1e-12, "greedy point mass");
        }

        spec::Rng wrng(999u);
        auto stoch = dflash2_selector_cpu(pred_cb.data(), succ_cb.data(), z.data(), cands.data(),
                                          unary.data(), anchor, E, K, R, V, 0.8f, &wrng);
        expect_eq(stoch.draft_tokens.size(), E, "stoch len");
        for (uint32_t e = 0; e < E; ++e) {
            double s = 0.0;
            for (double p : stoch.proposals[e].probs) s += p;
            expect_near(s, 1.0, 1e-9, "stoch prob sum");
            expect_true(stoch.proposals[e].prob_of(stoch.draft_tokens[e]) > 0.0, "stoch token in support");
        }
    }
}

int main() { return ember_test::run_all(); }
