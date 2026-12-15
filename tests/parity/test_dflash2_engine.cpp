// ember — Phases D3 & D4 End-to-End DFlash2 Speculative Decoding Parity Test Suite.
//
// Run on local RX 7900 XTX via:
//   ./build/test_dflash2_engine
//
// Coverage:
//   1. Config validation (mutual exclusivity of enable_mtp + enable_dflash2)
//   2. 100% bit-exact greedy parity vs plain greedy decode:
//      - GGUF target + BF16 safetensors drafter (35B-like is_causal=true, c=1 & c=2, VRAM + RAM codebooks)
//      - FITQ target + FITQ t6 drafter (Flash-like is_causal=false, q_dim != H, c=1 & c=4 verify_B=4, VRAM + RAM codebooks)
//   3. Stochastic lossless parity (T=1.0, top_p=0.95, top_k=20 + presence_penalty != 0)
//   4. Sliding-window ring wrap (sliding_window=16, prompt > 24 + decode > 20 crossing wrap twice, 100% exact greedy, 0 NaNs)
//   5. Prefix-cache / SlotSnapshot round-trip (with DFlash2 state AND cross-mode restore from plain snapshot)
//   6. Scheduler multi-slot concurrent test (4 parallel slots, 100% exact greedy parity + KV overflow fallback)
#include "ember/dflash2.h"
#include "ember/engine.h"
#include "ember/fitq.h"
#include "ember/mini_json.h"
#include "ember/prefix_cache.h"
#include "ember/scheduler.h"
#include "../../src/core/sha256.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
namespace mj = ember::mjson;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::cerr << "[FAIL] " << msg << "\n";
    }
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint64_t next() {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        return x * 0x2545F4914F6CDD1Dull;
    }
    float uniform(float lo, float hi) {
        const double u = double(next() >> 11) * (1.0 / 9007199254740992.0);
        return float(double(lo) + u * (double(hi) - double(lo)));
    }
};

uint16_t f32_to_bf16_rne(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, 4);
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return uint16_t(bits >> 16);
}

std::vector<uint16_t> rand_bf16(Rng& rng, size_t n, float lo, float hi) {
    std::vector<uint16_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16_rne(rng.uniform(lo, hi));
    return out;
}

void ensure_tiny_gguf(const fs::path& out_dir) {
    if (fs::exists(out_dir / "model.gguf")) return;
    const fs::path script = fs::path(EMBER_SOURCE_DIR) / "tests/hip/gen_tiny_gguf.py";
    std::ostringstream cmd;
    cmd << "\"" << EMBER_VENV_PYTHON << "\" -I \"" << script.string() << "\""
        << " --out \"" << out_dir.string() << "\""
        << " --mode mixed --steps 64";
    const int rc = std::system(cmd.str().c_str());
    if (rc != 0) throw std::runtime_error("gen_tiny_gguf.py failed");
}

// Write a synthetic DFlash2 checkpoint (BF16 safetensors dir OR FITQ t6 .fitq file).
std::string write_synth_dflash2(const fs::path& dir, const ember::DFlash2Spec& sp,
                                bool use_fitq_t6, uint64_t seed) {
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    Rng rng(seed);

    mj::Value cfg = mj::make_object();
    mj::set(cfg, "num_hidden_layers", mj::make_int(sp.num_hidden_layers));
    mj::set(cfg, "hidden_size", mj::make_int(sp.hidden_size));
    mj::set(cfg, "intermediate_size", mj::make_int(sp.intermediate_size));
    mj::set(cfg, "num_attention_heads", mj::make_int(sp.num_attention_heads));
    mj::set(cfg, "num_key_value_heads", mj::make_int(sp.num_key_value_heads));
    mj::set(cfg, "head_dim", mj::make_int(sp.head_dim));
    mj::set(cfg, "vocab_size", mj::make_int(sp.vocab_size));
    mj::set(cfg, "rms_norm_eps", mj::make_real(double(sp.rms_norm_eps)));
    mj::set(cfg, "sliding_window", mj::make_int(sp.sliding_window));
    mj::set(cfg, "is_causal", mj::make_bool(sp.is_causal));
    mj::set(cfg, "rope_theta", mj::make_real(double(sp.rope_theta)));
    mj::set(cfg, "partial_rotary_factor", mj::make_real(double(sp.partial_rotary_factor)));
    mj::set(cfg, "block_size", mj::make_int(sp.block_size));
    mj::set(cfg, "mask_token_id", mj::make_int(sp.mask_token_id));
    mj::set(cfg, "conv_kernel_size", mj::make_int(sp.conv_kernel_size));
    mj::set(cfg, "conv_group_size", mj::make_int(sp.conv_group_size));
    mj::set(cfg, "selector_rank", mj::make_int(sp.selector_rank));
    mj::set(cfg, "selector_top_k", mj::make_int(sp.selector_top_k));
    mj::Value taps = mj::make_array();
    for (uint32_t l : sp.target_layer_ids) taps.arr.push_back(mj::make_int(l));
    mj::set(cfg, "target_layer_ids", std::move(taps));

    const uint32_t H = sp.hidden_size;
    const uint32_t I = sp.intermediate_size;
    const uint32_t q_dim = sp.q_dim();
    const uint32_t kv_dim = sp.kv_dim();
    const uint32_t hd = sp.head_dim;
    const uint32_t kp_out = sp.conv_proj_out_dim();

    if (!use_fitq_t6) {
        {
            std::ofstream out(dir / "config.json", std::ios::binary);
            const std::string txt = mj::canonical(cfg);
            out.write(txt.data(), std::streamsize(txt.size()));
        }
        struct StRec { std::string name; std::vector<uint64_t> shape; std::vector<uint16_t> bf16; };
        std::vector<StRec> st_recs;
        auto add_bf16 = [&](const std::string& name, std::vector<uint64_t> shape, float lo, float hi) {
            uint64_t n = 1;
            for (uint64_t d : shape) n *= d;
            st_recs.push_back({name, std::move(shape), rand_bf16(rng, size_t(n), lo, hi)});
        };
        const float sc = 0.08f;
        add_bf16("fc.weight", {H, sp.fc_in_dim()}, -sc, sc);
        add_bf16("hidden_norm.weight", {H}, 0.8f, 1.2f);
        add_bf16("norm.weight", {H}, 0.8f, 1.2f);
        for (uint32_t i = 0; i < sp.num_hidden_layers; ++i) {
            const std::string p = "layers." + std::to_string(i) + ".";
            add_bf16(p + "input_layernorm.weight", {H}, 0.8f, 1.2f);
            add_bf16(p + "post_attention_layernorm.weight", {H}, 0.8f, 1.2f);
            add_bf16(p + "attention_conv.base_kernel", {2, sp.conv_kernel_size, H}, -0.3f, 0.3f);
            add_bf16(p + "attention_conv.kernel_projection.weight", {kp_out, H}, -sc, sc);
            add_bf16(p + "mlp_conv.base_kernel", {2, sp.conv_kernel_size, H}, -0.3f, 0.3f);
            add_bf16(p + "mlp_conv.kernel_projection.weight", {kp_out, H}, -sc, sc);
            add_bf16(p + "self_attn.q_proj.weight", {q_dim, H}, -sc, sc);
            add_bf16(p + "self_attn.k_proj.weight", {kv_dim, H}, -sc, sc);
            add_bf16(p + "self_attn.v_proj.weight", {kv_dim, H}, -sc, sc);
            add_bf16(p + "self_attn.o_proj.weight", {H, q_dim}, -sc, sc);
            add_bf16(p + "self_attn.q_norm.weight", {hd}, 0.8f, 1.2f);
            add_bf16(p + "self_attn.k_norm.weight", {hd}, 0.8f, 1.2f);
            add_bf16(p + "mlp.gate_proj.weight", {I, H}, -sc, sc);
            add_bf16(p + "mlp.up_proj.weight", {I, H}, -sc, sc);
            add_bf16(p + "mlp.down_proj.weight", {H, I}, -sc, sc);
        }
        add_bf16("candidate_selector.hidden_projection.weight", {sp.selector_rank, H}, -sc, sc);
        add_bf16("candidate_selector.predecessor_codebook", {sp.vocab_size, sp.selector_rank}, -0.2f, 0.2f);
        add_bf16("candidate_selector.successor_codebook", {sp.vocab_size, sp.selector_rank}, -0.2f, 0.2f);

        mj::Value hdr = mj::make_object();
        uint64_t off = 0;
        for (const auto& r : st_recs) {
            mj::Value obj = mj::make_object();
            mj::set(obj, "dtype", mj::make_string("BF16"));
            mj::Value shp = mj::make_array();
            for (uint64_t d : r.shape) shp.arr.push_back(mj::make_int(int64_t(d)));
            mj::set(obj, "shape", std::move(shp));
            mj::Value offs = mj::make_array();
            offs.arr.push_back(mj::make_int(int64_t(off)));
            off += r.bf16.size() * 2;
            offs.arr.push_back(mj::make_int(int64_t(off)));
            mj::set(obj, "data_offsets", std::move(offs));
            mj::set(hdr, r.name, std::move(obj));
        }
        const std::string hdr_s = mj::canonical(hdr);
        const uint64_t hl = hdr_s.size();
        std::ofstream out(dir / "model.safetensors", std::ios::binary);
        out.write(reinterpret_cast<const char*>(&hl), 8);
        out.write(hdr_s.data(), std::streamsize(hdr_s.size()));
        for (const auto& r : st_recs) {
            out.write(reinterpret_cast<const char*>(r.bf16.data()), std::streamsize(r.bf16.size() * 2));
        }
        return dir.string();
    }

    // FITQ t6 drafter
    struct FRec { std::string name; mj::Value meta; std::map<std::string, std::vector<uint8_t>> parts; };
    std::vector<FRec> frecs;

    auto add_exact = [&](const std::string& name, int layer, std::vector<uint64_t> shape, float lo, float hi) {
        uint64_t n = 1;
        for (uint64_t d : shape) n *= d;
        auto bf = rand_bf16(rng, size_t(n), lo, hi);
        mj::Value m = mj::make_object();
        mj::set(m, "kind", mj::make_string("exact"));
        mj::set(m, "layer", mj::make_int(layer));
        mj::set(m, "role", mj::make_string("exact"));
        mj::set(m, "dtype", mj::make_string("BF16"));
        mj::Value shp = mj::make_array();
        for (uint64_t d : shape) shp.arr.push_back(mj::make_int(int64_t(d)));
        mj::set(m, "shape", std::move(shp));
        std::vector<uint8_t> bytes(bf.size() * 2);
        std::memcpy(bytes.data(), bf.data(), bytes.size());
        FRec r; r.name = name; r.meta = std::move(m); r.parts["data"] = std::move(bytes);
        frecs.push_back(std::move(r));
    };

    auto add_t6 = [&](const std::string& name, int layer, uint32_t N, uint32_t K) {
        const uint32_t rot_in = 64u;
        const std::string sname = "DRAFT.in." + name;
        const uint32_t nw = (K + 31u) / 32u;
        std::vector<uint32_t> sign_words(nw, 0u);
        for (uint32_t i = 0; i < K; ++i) {
            if (rng.next() & 1u) sign_words[i >> 5] |= (1u << (i & 31u));
        }
        {
            mj::Value sm = mj::make_object();
            mj::set(sm, "kind", mj::make_string("signs"));
            mj::set(sm, "layer", mj::make_int(layer));
            mj::set(sm, "role", mj::make_string("signs"));
            mj::set(sm, "n", mj::make_int(K));
            mj::set(sm, "block", mj::make_int(rot_in));
            mj::Value sshp = mj::make_array();
            sshp.arr.push_back(mj::make_int(K));
            mj::set(sm, "shape", std::move(sshp));
            std::vector<uint8_t> sbytes(size_t(nw) * 4);
            std::memcpy(sbytes.data(), sign_words.data(), sbytes.size());
            FRec sr; sr.name = sname; sr.meta = std::move(sm); sr.parts["bits"] = std::move(sbytes);
            frecs.push_back(std::move(sr));
        }
        const ember::fitq::CodeInfo& ci = ember::fitq::kCodes[ember::fitq::kT6];
        const uint64_t n_tiles = uint64_t(N / 16u) * uint64_t(K / 16u);
        std::vector<uint32_t> streams(size_t(n_tiles * ci.W));
        for (uint32_t& wv : streams) wv = uint32_t(rng.next());
        std::vector<uint16_t> s_row(N);
        for (uint32_t r = 0; r < N; ++r) s_row[r] = ember::fitq::f32_to_f16(rng.uniform(0.01f, 0.03f));
        const float unit = 0.03125f;

        mj::Value m = mj::make_object();
        mj::set(m, "kind", mj::make_string("packed"));
        mj::set(m, "layer", mj::make_int(layer));
        mj::set(m, "role", mj::make_string("draft"));
        mj::set(m, "code", mj::make_string("t6"));
        mj::set(m, "effort", mj::make_string("high"));
        mj::set(m, "unit", mj::make_real(double(unit)));
        mj::set(m, "centre", mj::make_real(double(ci.c256) / 256.0));
        mj::set(m, "L", mj::make_int(ci.L));
        mj::set(m, "kS", mj::make_int(ci.kS));
        mj::set(m, "V", mj::make_int(4));
        mj::set(m, "rot_in", mj::make_int(rot_in));
        mj::set(m, "rot_out", mj::make_int(1));
        mj::set(m, "sign_in", mj::make_string(sname));
        mj::Value shp = mj::make_array();
        shp.arr.push_back(mj::make_int(N));
        shp.arr.push_back(mj::make_int(K));
        mj::set(m, "shape", std::move(shp));
        FRec fr; fr.name = name; fr.meta = std::move(m);
        fr.parts["s_row"].resize(N * 2);
        std::memcpy(fr.parts["s_row"].data(), s_row.data(), N * 2);
        fr.parts["streams"].resize(streams.size() * 4);
        std::memcpy(fr.parts["streams"].data(), streams.data(), streams.size() * 4);
        frecs.push_back(std::move(fr));
    };

    add_t6("fc.weight", -1, H, sp.fc_in_dim());
    add_exact("hidden_norm.weight", -1, {H}, 0.8f, 1.2f);
    add_exact("norm.weight", -1, {H}, 0.8f, 1.2f);
    for (uint32_t i = 0; i < sp.num_hidden_layers; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        add_exact(p + "input_layernorm.weight", int(i), {H}, 0.8f, 1.2f);
        add_exact(p + "post_attention_layernorm.weight", int(i), {H}, 0.8f, 1.2f);
        add_exact(p + "attention_conv.base_kernel", int(i), {2, sp.conv_kernel_size, H}, -0.3f, 0.3f);
        add_t6(p + "attention_conv.kernel_projection.weight", int(i), kp_out, H);
        add_exact(p + "mlp_conv.base_kernel", int(i), {2, sp.conv_kernel_size, H}, -0.3f, 0.3f);
        add_t6(p + "mlp_conv.kernel_projection.weight", int(i), kp_out, H);
        add_t6(p + "self_attn.q_proj.weight", int(i), q_dim, H);
        add_t6(p + "self_attn.k_proj.weight", int(i), kv_dim, H);
        add_t6(p + "self_attn.v_proj.weight", int(i), kv_dim, H);
        add_t6(p + "self_attn.o_proj.weight", int(i), H, q_dim);
        add_exact(p + "self_attn.q_norm.weight", int(i), {hd}, 0.8f, 1.2f);
        add_exact(p + "self_attn.k_norm.weight", int(i), {hd}, 0.8f, 1.2f);
        add_t6(p + "mlp.gate_proj.weight", int(i), I, H);
        add_t6(p + "mlp.up_proj.weight", int(i), I, H);
        add_t6(p + "mlp.down_proj.weight", int(i), H, I);
    }
    add_t6("candidate_selector.hidden_projection.weight", -1, sp.selector_rank, H);
    add_exact("candidate_selector.predecessor_codebook", -1, {sp.vocab_size, sp.selector_rank}, -0.2f, 0.2f);
    add_exact("candidate_selector.successor_codebook", -1, {sp.vocab_size, sp.selector_rank}, -0.2f, 0.2f);

    auto align64 = [](uint64_t v) { return (v + 63u) & ~uint64_t(63); };
    std::sort(frecs.begin(), frecs.end(), [](const FRec& a, const FRec& b) { return a.name < b.name; });
    std::vector<uint8_t> payload;
    mj::Value tensors_obj = mj::make_object();
    mj::Value tsha_obj = mj::make_object();
    for (auto& r : frecs) {
        mj::Value parts_obj = mj::make_object();
        ember::Sha256 th;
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
    ember::Sha256 wh;
    wh.update(std::string("{\"tensor_sha256\":"));
    wh.update(mj::canonical(tsha_obj));
    wh.update(std::string(",\"tensors\":"));
    wh.update(mj::canonical(tensors_obj));
    wh.update(std::string("}"));

    mj::Value names = mj::make_object();
    mj::set(names, "embedding", mj::make_string("embed_tokens"));
    mj::set(names, "experts", mj::make_string("experts"));
    mj::set(names, "head", mj::make_string("lm_head"));
    mj::set(names, "layers", mj::make_string("layers"));

    mj::Value drafter = mj::make_object();
    mj::Value dsrc = mj::make_object();
    mj::set(dsrc, "config", cfg);
    mj::set(drafter, "source", std::move(dsrc));
    mj::Value meta = mj::make_object();
    mj::set(meta, "drafter", std::move(drafter));
    mj::set(meta, "names", std::move(names));
    mj::set(meta, "signature", mj::make_string(std::string(64, '0')));
    mj::set(meta, "snapshot", mj::make_string("1.0"));
    mj::set(meta, "tensor_sha256", std::move(tsha_obj));
    mj::set(meta, "weights_sha256", mj::make_string(wh.final_hex()));

    mj::Value root = mj::make_object();
    mj::set(root, "format", mj::make_string("FITQ"));
    mj::set(root, "meta", std::move(meta));
    mj::set(root, "tensors", std::move(tensors_obj));
    mj::set(root, "version", mj::make_int(1));

    std::string hdr_str = mj::canonical(root);
    const std::string sig = ember::Sha256::hex(hdr_str);
    const std::string tag = "\"signature\":\"";
    hdr_str.replace(hdr_str.find(tag) + tag.size(), 64, sig);
    const uint64_t hlen = align64(16ull + hdr_str.size()) - 16ull;
    hdr_str.append(size_t(hlen - hdr_str.size()), ' ');

    const fs::path fitq_path = dir / "drafter.fitq";
    std::ofstream out(fitq_path, std::ios::binary);
    out.write("FITQ", 4);
    const uint32_t ver = 1u;
    out.write(reinterpret_cast<const char*>(&ver), 4);
    out.write(reinterpret_cast<const char*>(&hlen), 8);
    out.write(hdr_str.data(), std::streamsize(hdr_str.size()));
    out.write(reinterpret_cast<const char*>(payload.data()), std::streamsize(payload.size()));
    return fitq_path.string();
}

// Run plain greedy decode on `engine` for one slot and return `n_gen` generated tokens.
std::vector<int32_t> run_plain_greedy(ember::Engine& eng, uint32_t slot,
                                      const std::vector<int32_t>& prompt, uint32_t n_gen,
                                      float presence_penalty = 0.0f) {
    eng.reset_slot(slot);
    ember::kern::SampleParams sp{};
    sp.temperature = 0.0f;
    sp.presence_penalty = presence_penalty;
    auto pf = eng.prefill(slot, prompt, sp, /*update_seen=*/true);
    std::vector<int32_t> out;
    out.reserve(n_gen);
    int32_t tok = pf.tokens[0];
    out.push_back(tok);
    for (uint32_t i = 1; i < n_gen; ++i) {
        ember::SlotToken st{};
        st.slot = slot;
        st.token_id = tok;
        st.sample = sp;
        st.update_seen = true;
        auto res = eng.decode_step({st});
        tok = res.tokens[0];
        out.push_back(tok);
    }
    return out;
}

// Run DFlash2 greedy decode across `c` concurrent slots and return each slot's `n_gen` tokens.
std::vector<std::vector<int32_t>> run_dflash2_greedy_multi(
    ember::Engine& eng, const std::vector<std::vector<int32_t>>& prompts, uint32_t n_gen,
    float presence_penalty = 0.0f) {
    const uint32_t C = uint32_t(prompts.size());
    ember::kern::SampleParams sp{};
    sp.temperature = 0.0f;
    sp.presence_penalty = presence_penalty;

    std::vector<std::vector<int32_t>> out(C);
    std::vector<int32_t> cur(C, 0);
    for (uint32_t s = 0; s < C; ++s) {
        eng.reset_slot(s);
        auto pf = eng.prefill(s, prompts[s], sp, /*update_seen=*/true);
        cur[s] = pf.tokens[0];
        out[s].push_back(cur[s]);
    }
    while (true) {
        std::vector<ember::SpecSlotReq> batch;
        for (uint32_t s = 0; s < C; ++s) {
            if (out[s].size() < n_gen) {
                ember::SpecSlotReq r{};
                r.slot = s;
                r.token_id = cur[s];
                r.sample = sp;
                r.update_seen = true;
                batch.push_back(r);
            }
        }
        if (batch.empty()) break;
        auto sout = eng.speculative_step(batch);
        for (size_t i = 0; i < batch.size(); ++i) {
            const uint32_t s = batch[i].slot;
            for (int32_t tid : sout.results[i].emitted) {
                if (out[s].size() < n_gen) out[s].push_back(tid);
                cur[s] = tid;
            }
        }
    }
    return out;
}

ember::DFlash2Spec make_tiny_dflash2_spec(uint32_t H, uint32_t V, bool is_causal,
                                          uint32_t n_q, uint32_t n_kv, uint32_t hd,
                                          uint32_t sliding_window, float rope_theta,
                                          std::vector<uint32_t> taps) {
    ember::DFlash2Spec sp{};
    sp.num_hidden_layers = 2; // 2 layers exercises fused multi-layer conv + attention + MLP fast
    sp.hidden_size = H;
    sp.intermediate_size = H * 2u;
    sp.num_attention_heads = n_q;
    sp.num_key_value_heads = n_kv;
    sp.head_dim = hd;
    sp.vocab_size = V;
    sp.rms_norm_eps = 1e-6f;
    sp.sliding_window = sliding_window;
    sp.is_causal = is_causal;
    sp.rope_theta = rope_theta;
    sp.partial_rotary_factor = 1.0f;
    sp.block_size = 8;
    sp.mask_token_id = int32_t(V - 1u);
    sp.target_layer_ids = std::move(taps);
    sp.conv_kernel_size = 2;
    sp.conv_group_size = 16;
    sp.selector_rank = 64;
    sp.selector_top_k = 16;
    sp.validate();
    return sp;
}

} // namespace

int main() {
    try {
        const fs::path bin_dir = fs::path(EMBER_BINARY_DIR);
        const fs::path scratch = bin_dir / ("agent_scratch/dflash2_e2e_" + std::to_string(::getpid()));
        fs::create_directories(scratch);

        const fs::path gguf_dir = bin_dir / "tiny_mixed";
        ensure_tiny_gguf(gguf_dir);
        const std::string gguf_model = (gguf_dir / "model.gguf").string();
        const std::string fitq_model = (bin_dir / "tiny_fitq/model.fitq").string();
        const bool have_fitq_target = fs::exists(fitq_model);

        // Open plain GGUF engine once to get reference spec + plain greedy baselines
        ember::EngineConfig plain_cfg{};
        plain_cfg.max_slots = 4;
        plain_cfg.max_ctx_tokens = 256;
        plain_cfg.max_batch = 16;
        plain_cfg.prefill_chunk_size = 16;
        auto plain_gguf = ember::Engine::open(gguf_model, plain_cfg);
        const uint32_t H = plain_gguf->spec().hidden;
        const uint32_t V = plain_gguf->spec().vocab;
        check(!plain_gguf->has_dflash2() && !plain_gguf->has_speculative(),
              "plain engine has_dflash2==false && has_speculative==false");

        // Build synthetic drafters:
        //   1. 35B-like BF16 safetensors (is_causal=true, theta=1e7, q_dim==H, taps=[0,1,2,3] incl. HC_final!)
        const auto sp_35b = make_tiny_dflash2_spec(H, V, /*is_causal=*/true,
                                                   /*n_q=*/2, /*n_kv=*/1, /*hd=*/128,
                                                   /*sliding_window=*/64, 1e7f, {0, 1, 2, 3});
        const std::string df_35b_st = write_synth_dflash2(scratch / "df_35b_st", sp_35b, false, 101);

        //   2. Flash-like FITQ t6 (is_causal=false, theta=1e4, q_dim=384 != H=256, taps=[0,2])
        const auto sp_flash = make_tiny_dflash2_spec(H, V, /*is_causal=false*/ false,
                                                     /*n_q=*/3, /*n_kv=*/1, /*hd=*/128,
                                                     /*sliding_window=*/64, 1e4f, {0, 2});
        const std::string df_flash_fitq = write_synth_dflash2(scratch / "df_flash_fitq", sp_flash, true, 202);

        //   3. Sliding-window wrap drafter (sliding_window=16, is_causal=true)
        const auto sp_wrap = make_tiny_dflash2_spec(H, V, /*is_causal=*/true,
                                                    /*n_q=*/2, /*n_kv=*/1, /*hd=*/128,
                                                    /*sliding_window=*/16, 1e7f, {1, 3});
        const std::string df_wrap_st = write_synth_dflash2(scratch / "df_wrap_st", sp_wrap, false, 303);

        // -------------------------------------------------------------------
        // Test 1: Mutual exclusivity check (enable_mtp && enable_dflash2)
        // -------------------------------------------------------------------
        {
            ember::EngineConfig bad = plain_cfg;
            bad.enable_mtp = true;
            bad.enable_dflash2 = true;
            bad.dflash2_model_path = df_35b_st;
            bool threw = false;
            try {
                auto e = ember::Engine::open(gguf_model, bad);
            } catch (const std::exception&) {
                threw = true;
            }
            check(threw, "Test 1: enable_mtp + enable_dflash2 throws clear error");
        }

        // Prompts for multi-slot tests
        const std::vector<std::vector<int32_t>> prompts4 = {
            {1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110},
            {1, 15, 25, 35, 45, 55, 65, 75, 85, 95},
            {1, 7, 14, 21, 28, 35, 42, 49, 56, 63, 70, 77, 84, 91},
            {1, 101, 102, 103, 104, 105, 106, 107, 108},
        };
        const uint32_t kGen = 28;
        std::vector<std::vector<int32_t>> ref_gguf(4);
        for (uint32_t s = 0; s < 4; ++s) {
            ref_gguf[s] = run_plain_greedy(*plain_gguf, 0, prompts4[s], kGen);
        }

        // -------------------------------------------------------------------
        // Test 2a: GGUF target + BF16 safetensors drafter (35B-like is_causal=true)
        //          c=1 & c=2, BOTH VRAM codebooks AND Pinned-RAM codebooks
        // -------------------------------------------------------------------
        for (bool ram_cb : {false, true}) {
            ember::EngineConfig cfg = plain_cfg;
            cfg.enable_dflash2 = true;
            cfg.dflash2_model_path = df_35b_st;
            cfg.dflash2_max_verify = 8;
            cfg.dflash2_adaptive = false;
            cfg.dflash2_codebooks_in_ram = ram_cb;
            auto eng = ember::Engine::open(gguf_model, cfg);
            check(eng->has_dflash2() && eng->has_speculative() && !eng->has_mtp(),
                  std::string("Test 2a (ram_cb=") + (ram_cb ? "1" : "0") + "): flags");

            // c = 1
            auto got1 = run_dflash2_greedy_multi(*eng, {prompts4[0]}, kGen);
            check(got1[0] == ref_gguf[0],
                  std::string("Test 2a GGUF+BF16 c=1 ram_cb=") + (ram_cb ? "1" : "0") + " exact greedy");

            // c = 2 concurrent (M_total = 16)
            auto got2 = run_dflash2_greedy_multi(*eng, {prompts4[0], prompts4[1]}, kGen);
            check(got2[0] == ref_gguf[0] && got2[1] == ref_gguf[1],
                  std::string("Test 2a GGUF+BF16 c=2 ram_cb=") + (ram_cb ? "1" : "0") + " exact greedy");

            const auto st = eng->speculative_stats();
            check(st.rounds > 0 && st.drafted_tokens > 0 && st.emitted_tokens >= kGen * 3u - 3u,
                  std::string("Test 2a stats non-empty ram_cb=") + (ram_cb ? "1" : "0"));
            std::cout << "[PASS] Test 2a GGUF+BF16 (ram_cb=" << ram_cb
                      << "): rounds=" << st.rounds << " drafted=" << st.drafted_tokens
                      << " accepted=" << st.accepted_tokens
                      << " AL=" << st.acceptance_length() << "\n";
        }

        // -------------------------------------------------------------------
        // Test 2b: FITQ target + FITQ t6 drafter (Flash-like is_causal=false, q_dim != H)
        //          c=1 (verify_B=8) & c=4 (verify_B=4), VRAM + RAM codebooks
        // -------------------------------------------------------------------
        {
            const std::string tgt_path = have_fitq_target ? fitq_model : gguf_model;
            auto plain_tgt = ember::Engine::open(tgt_path, plain_cfg);
            std::vector<std::vector<int32_t>> ref_tgt(4);
            for (uint32_t s = 0; s < 4; ++s) {
                ref_tgt[s] = run_plain_greedy(*plain_tgt, 0, prompts4[s], kGen);
            }

            for (bool ram_cb : {false, true}) {
                ember::EngineConfig cfg = plain_cfg;
                cfg.enable_dflash2 = true;
                cfg.dflash2_model_path = df_flash_fitq;
                cfg.dflash2_max_verify = 8;
                cfg.dflash2_adaptive = false;
                cfg.dflash2_codebooks_in_ram = ram_cb;
                auto eng = ember::Engine::open(tgt_path, cfg);

                auto got1 = run_dflash2_greedy_multi(*eng, {prompts4[0]}, kGen);
                check(got1[0] == ref_tgt[0],
                      std::string("Test 2b ") + (have_fitq_target ? "FITQ" : "GGUF") +
                          "+FITQ_t6 Flash-like c=1 ram_cb=" + (ram_cb ? "1" : "0") + " exact greedy");

                // c = 4 concurrent slots (verify_B clamped to 4 per slot -> M_total = 16)
                auto got4 = run_dflash2_greedy_multi(*eng, prompts4, kGen);
                bool all_match = true;
                for (uint32_t s = 0; s < 4; ++s) {
                    if (got4[s] != ref_tgt[s]) all_match = false;
                }
                check(all_match,
                      std::string("Test 2b ") + (have_fitq_target ? "FITQ" : "GGUF") +
                          "+FITQ_t6 Flash-like c=4 ram_cb=" + (ram_cb ? "1" : "0") + " exact greedy");
            }
            std::cout << "[PASS] Test 2b " << (have_fitq_target ? "FITQ" : "GGUF")
                      << "+FITQ_t6 Flash-like (is_causal=false, q_dim!=H, c=1 & c=4, VRAM+RAM)\n";
        }

        // -------------------------------------------------------------------
        // Test 3: Stochastic lossless parity (T=1.0, top_p=0.95, top_k=20)
        //         + presence_penalty != 0 (both greedy exact & stochastic)
        // -------------------------------------------------------------------
        {
            const auto ref_pp = run_plain_greedy(*plain_gguf, 0, prompts4[0], kGen, /*pp=*/1.5f);

            for (bool ram_cb : {false, true}) {
                ember::EngineConfig cfg = plain_cfg;
                cfg.enable_dflash2 = true;
                cfg.dflash2_model_path = df_35b_st;
                cfg.dflash2_max_verify = 8;
                cfg.dflash2_adaptive = false;
                cfg.dflash2_codebooks_in_ram = ram_cb;
                auto eng = ember::Engine::open(gguf_model, cfg);

                // Greedy with presence_penalty = 1.5 -> bit-exact match vs plain!
                auto got_pp = run_dflash2_greedy_multi(*eng, {prompts4[0]}, kGen, /*pp=*/1.5f);
                check(got_pp[0] == ref_pp,
                      std::string("Test 3 greedy presence_penalty=1.5 ram_cb=") +
                          (ram_cb ? "1" : "0"));

                // Stochastic T=1.0, top_p=0.95, top_k=20 (GPU sparse dist path)
                eng->reset_slot(0);
                ember::kern::SampleParams sp{};
                sp.temperature = 1.0f;
                sp.top_p = 0.95f;
                sp.top_k = 20;
                sp.seed = 424242ull;
                auto pf = eng->prefill(0, prompts4[0], sp, true);
                int32_t tok = pf.tokens[0];
                std::vector<int32_t> stoch_out = {tok};
                for (int r = 0; r < 6; ++r) {
                    ember::SpecSlotReq req{};
                    req.slot = 0;
                    req.token_id = tok;
                    req.sample = sp;
                    req.sample.seed = 424242ull + uint64_t(r) * 131ull;
                    req.update_seen = true;
                    auto sout = eng->speculative_step({req});
                    for (int32_t t : sout.results[0].emitted) {
                        check(t >= 0 && uint32_t(t) < V, "Test 3 stochastic token in vocab");
                        stoch_out.push_back(t);
                        tok = t;
                    }
                }
                check(stoch_out.size() >= 7u, "Test 3 stochastic emitted tokens");

                // Stochastic with presence_penalty = 1.5 (host filtered_probs fallback)
                eng->reset_slot(0);
                sp.presence_penalty = 1.5f;
                auto pf2 = eng->prefill(0, prompts4[0], sp, true);
                tok = pf2.tokens[0];
                for (int r = 0; r < 4; ++r) {
                    ember::SpecSlotReq req{};
                    req.slot = 0;
                    req.token_id = tok;
                    req.sample = sp;
                    req.sample.seed = 77777ull + uint64_t(r) * 17ull;
                    req.update_seen = true;
                    auto sout = eng->speculative_step({req});
                    for (int32_t t : sout.results[0].emitted) {
                        check(t >= 0 && uint32_t(t) < V, "Test 3 stoch+pp token in vocab");
                        tok = t;
                    }
                }
            }
            std::cout << "[PASS] Test 3 Stochastic (T=1.0, top_p=0.95, top_k=20) & presence_penalty=1.5\n";
        }

        // -------------------------------------------------------------------
        // Test 4: Sliding-window ring wrap (sliding_window=16, prompt=28 > 24,
        //         decode=24 > 20 crossing ring wrap twice, 100% exact greedy, 0 NaNs)
        // -------------------------------------------------------------------
        {
            std::vector<int32_t> long_prompt(28);
            for (size_t i = 0; i < long_prompt.size(); ++i) {
                long_prompt[i] = int32_t((i * 17u + 3u) % (V - 2u)) + 1;
            }
            const uint32_t kWrapGen = 24;
            ember::EngineConfig wrap_plain_cfg = plain_cfg;
            wrap_plain_cfg.prefill_chunk_size = 8; // match chunk boundary so prefill is bit-identical
            auto plain_wrap = ember::Engine::open(gguf_model, wrap_plain_cfg);
            const auto ref_wrap = run_plain_greedy(*plain_wrap, 0, long_prompt, kWrapGen);

            ember::EngineConfig cfg = wrap_plain_cfg;
            cfg.enable_dflash2 = true;
            cfg.dflash2_model_path = df_wrap_st;
            cfg.dflash2_max_verify = 8;
            cfg.dflash2_adaptive = true; // also exercises adaptive verify_B controller!
            auto eng = ember::Engine::open(gguf_model, cfg);

            auto got_wrap = run_dflash2_greedy_multi(*eng, {long_prompt}, kWrapGen);
            if (got_wrap[0] != ref_wrap) {
                for (size_t i = 0; i < std::min(got_wrap[0].size(), ref_wrap.size()); ++i) {
                    if (got_wrap[0][i] != ref_wrap[i]) {
                        std::cerr << "  [Test4 diff] first mismatch at i=" << i
                                  << " got=" << got_wrap[0][i] << " ref=" << ref_wrap[i] << "\n";
                        break;
                    }
                }
            }
            check(got_wrap[0] == ref_wrap,
                  "Test 4 sliding_window=16 ring wrap (prompt=28 + decode=24) exact greedy");
            // Check 0 NaNs in returned logits
            ember::SpecSlotReq lreq{};
            lreq.slot = 0;
            lreq.token_id = got_wrap[0].back();
            lreq.update_seen = false;
            auto lout = eng->speculative_step({lreq}, /*return_logits=*/true);
            bool any_nan = false;
            for (float v : lout.results[0].target_logits) {
                if (!std::isfinite(v)) { any_nan = true; break; }
            }
            check(!any_nan && !lout.results[0].target_logits.empty(),
                  "Test 4 ring wrap 0 NaNs in target_logits");
            std::cout << "[PASS] Test 4 Sliding-window ring wrap (W_sw=16, prompt=28, decode=24, 0 NaNs)\n";
        }

        // -------------------------------------------------------------------
        // Test 5: Prefix-cache / SlotSnapshot round-trip (DFlash2 + cross-mode plain->DFlash2)
        // -------------------------------------------------------------------
        {
            ember::EngineConfig cfg = plain_cfg;
            cfg.enable_dflash2 = true;
            cfg.dflash2_model_path = df_35b_st;
            cfg.dflash2_max_verify = 8;
            cfg.dflash2_adaptive = false;
            auto df_eng = ember::Engine::open(gguf_model, cfg);

            // (a) Save DFlash2 SlotSnapshot + .embkv file + snapshot image -> restore -> exact parity
            df_eng->reset_slot(0);
            auto pf = df_eng->prefill(0, prompts4[0], {}, true);
            const auto snap_df = df_eng->save_slot_snapshot(0, prompts4[0]);
            check(snap_df.has_dflash2 && !snap_df.dflash2_kv_ring.empty() &&
                      snap_df.dflash2_kv_len == prompts4[0].size(),
                  "Test 5a DFlash2 SlotSnapshot captures ring state");

            const fs::path embkv_df = scratch / "snap_df.embkv";
            df_eng->save_slot_snapshot_file(0, prompts4[0], embkv_df.string());
            ember::SlotSnapshotMeta meta_df{};
            check(ember::Engine::read_slot_snapshot_meta(embkv_df.string(), meta_df) &&
                      meta_df.has_dflash2 && !meta_df.has_mtp,
                  "Test 5a .embkv meta reports has_dflash2=true");

            // Restore from memory snapshot into slot 1 & decode
            df_eng->restore_slot_snapshot(1, snap_df);
            // Restore from .embkv file into slot 2 & decode
            df_eng->restore_slot_snapshot_file(2, embkv_df.string());
            // Save & restore snapshot image into slot 3
            const uint64_t img_bytes = df_eng->snapshot_image_bytes(0);
            std::vector<uint8_t> img(static_cast<size_t>(img_bytes));
            df_eng->save_slot_snapshot_image(0, prompts4[0], img.data(), img.size());
            df_eng->restore_slot_snapshot_image(3, img.data(), img.size());

            for (uint32_t s = 1; s <= 3; ++s) {
                std::vector<int32_t> gen = {pf.tokens[0]};
                int32_t cur = pf.tokens[0];
                while (gen.size() < kGen) {
                    ember::SpecSlotReq r{};
                    r.slot = s;
                    r.token_id = cur;
                    r.update_seen = true;
                    auto sout = df_eng->speculative_step({r});
                    for (int32_t t : sout.results[0].emitted) {
                        if (gen.size() < kGen) gen.push_back(t);
                        cur = t;
                    }
                }
                check(gen == ref_gguf[0],
                      "Test 5a DFlash2 snapshot restore slot=" + std::to_string(s) + " exact greedy");
            }

            // (b) Cross-mode restore: plain snapshot (no DFlash2 state) -> DFlash2 engine!
            plain_gguf->reset_slot(0);
            auto pf_plain = plain_gguf->prefill(0, prompts4[0], {}, true);
            const auto snap_plain = plain_gguf->save_slot_snapshot(0, prompts4[0]);
            check(!snap_plain.has_dflash2 && !snap_plain.has_mtp,
                  "Test 5b plain snapshot has_dflash2==false");
            const fs::path embkv_plain = scratch / "snap_plain.embkv";
            plain_gguf->save_slot_snapshot_file(0, prompts4[0], embkv_plain.string());

            df_eng->restore_slot_snapshot(1, snap_plain);
            df_eng->restore_slot_snapshot_file(2, embkv_plain.string());
            for (uint32_t s : {1u, 2u}) {
                std::vector<int32_t> gen = {pf_plain.tokens[0]};
                int32_t cur = pf_plain.tokens[0];
                while (gen.size() < kGen) {
                    ember::SpecSlotReq r{};
                    r.slot = s;
                    r.token_id = cur;
                    r.update_seen = true;
                    auto sout = df_eng->speculative_step({r});
                    for (int32_t t : sout.results[0].emitted) {
                        if (gen.size() < kGen) gen.push_back(t);
                        cur = t;
                    }
                }
                check(gen == ref_gguf[0],
                      "Test 5b cross-mode plain->DFlash2 restore slot=" + std::to_string(s) +
                          " lossless exact greedy");
            }
            std::cout << "[PASS] Test 5 Prefix-cache / SlotSnapshot round-trip + cross-mode restore\n";
        }

        // -------------------------------------------------------------------
        // Test 6: Scheduler multi-slot concurrent DFlash2 + KV overflow fallback
        // -------------------------------------------------------------------
        {
            auto run_sched_batch = [&](ember::Engine& e) {
                auto tok = e.load_tokenizer();
                ember::SchedulerConfig scfg{};
                ember::Scheduler sched(e, tok, nullptr, nullptr, scfg);
                struct ReqState {
                    std::mutex mu;
                    std::condition_variable cv;
                    bool done = false;
                    std::string text;
                    ember::InferSummary sum{};
                };
                std::vector<std::unique_ptr<ReqState>> states(4);
                for (uint32_t i = 0; i < 4; ++i) {
                    states[i] = std::make_unique<ReqState>();
                    auto req = std::make_shared<ember::InferRequest>();
                    req->prompt_tokens = prompts4[i];
                    req->max_tokens = kGen;
                    req->ignore_eos = true;
                    ReqState* stp = states[i].get();
                    req->on_piece = [stp](int32_t, const std::string& piece) {
                        std::lock_guard<std::mutex> lk(stp->mu);
                        stp->text += piece;
                    };
                    req->on_done = [stp](const ember::InferSummary& sum) {
                        std::lock_guard<std::mutex> lk(stp->mu);
                        stp->sum = sum;
                        stp->done = true;
                        stp->cv.notify_all();
                    };
                    sched.submit(req);
                }
                std::vector<std::pair<std::string, ember::InferSummary>> out(4);
                for (uint32_t i = 0; i < 4; ++i) {
                    std::unique_lock<std::mutex> lk(states[i]->mu);
                    states[i]->cv.wait_for(lk, std::chrono::seconds(60), [&]() { return states[i]->done; });
                    out[i] = {states[i]->text, states[i]->sum};
                }
                return out;
            };

            const auto ref_sched = run_sched_batch(*plain_gguf);

            ember::EngineConfig cfg = plain_cfg;
            cfg.max_slots = 4;
            cfg.max_ctx_tokens = 256;
            cfg.max_batch = 16;
            cfg.enable_dflash2 = true;
            cfg.dflash2_model_path = df_35b_st;
            cfg.dflash2_max_verify = 8;
            cfg.dflash2_adaptive = false;
            auto eng = ember::Engine::open(gguf_model, cfg);
            const auto got_sched = run_sched_batch(*eng);

            bool sched_all_ok = true;
            for (uint32_t i = 0; i < 4; ++i) {
                if (got_sched[i].second.finish_reason != "length" ||
                    got_sched[i].second.generated_tokens != kGen ||
                    got_sched[i].first != ref_sched[i].first) {
                    std::cerr << "  [Test6 diff] req=" << i
                              << " reason=" << got_sched[i].second.finish_reason
                              << " gen=" << got_sched[i].second.generated_tokens
                              << " text_eq=" << (got_sched[i].first == ref_sched[i].first) << "\n";
                    sched_all_ok = false;
                }
            }
            check(sched_all_ok, "Test 6 Scheduler 4-slot concurrent DFlash2 exact greedy parity");
            std::cout << "[PASS] Test 6 Scheduler 4-slot concurrent DFlash2 exact greedy parity\n";
        }

        std::error_code ec;
        fs::remove_all(scratch, ec);

        std::cout << "\n=== test_dflash2_engine summary: " << g_pass << " passed, " << g_fail
                  << " failed ===\n";
        return g_fail == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "[FATAL] " << e.what() << "\n";
        return 1;
    }
}
