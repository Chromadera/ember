// ember — Phase-1 end-to-end engine parity, determinism & multi-slot test suite.
#include "ember/engine.h"
#include "ember/fitq.h"
#include "ember/gguf.h"
#include "ember/mini_json.h"
#include "ember/tokenizer.h"
#include "../../src/core/sha256.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct GoldenData {
    uint32_t steps = 0;
    uint32_t n_layers = 0;
    uint32_t hc_dim = 0;
    uint32_t vocab = 0;
    std::vector<int32_t> tokens;
    std::vector<float> layer_S; // [steps][n_layers][hc_dim]
    std::vector<float> logits;  // [steps][vocab]
};

GoldenData load_golden(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open golden: " + path.string());

    uint32_t hdr[5] = {};
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!f || hdr[0] != 0x454D4247u) {
        throw std::runtime_error("invalid golden magic in " + path.string());
    }
    GoldenData g;
    g.steps = hdr[1];
    g.n_layers = hdr[2];
    g.hc_dim = hdr[3];
    g.vocab = hdr[4];

    g.tokens.resize(g.steps);
    g.layer_S.resize(size_t(g.steps) * g.n_layers * g.hc_dim);
    g.logits.resize(size_t(g.steps) * g.vocab);

    f.read(reinterpret_cast<char*>(g.tokens.data()),
           std::streamsize(g.tokens.size() * sizeof(int32_t)));
    f.read(reinterpret_cast<char*>(g.layer_S.data()),
           std::streamsize(g.layer_S.size() * sizeof(float)));
    f.read(reinterpret_cast<char*>(g.logits.data()),
           std::streamsize(g.logits.size() * sizeof(float)));
    if (!f) throw std::runtime_error("truncated golden file: " + path.string());
    return g;
}

void ensure_generated(const fs::path& out_dir, const std::string& mode, bool force_regen) {
    const fs::path gguf_path = out_dir / "model.gguf";
    const fs::path golden_path = out_dir / "golden.bin";
    if (!force_regen && fs::exists(gguf_path) && fs::exists(golden_path)) {
        return;
    }
    const fs::path script = fs::path(EMBER_SOURCE_DIR) / "tests/hip/gen_tiny_gguf.py";
    std::ostringstream cmd;
    cmd << "\"" << EMBER_VENV_PYTHON << "\" -I \"" << script.string() << "\""
        << " --out \"" << out_dir.string() << "\""
        << " --mode " << mode
        << " --steps 64";
    std::cout << "[setup] running: " << cmd.str() << "\n";
    const int rc = std::system(cmd.str().c_str());
    if (rc != 0) {
        throw std::runtime_error("gen_tiny_gguf.py failed with rc=" + std::to_string(rc));
    }
}

struct VecStats {
    double cosine = 0.0;
    double max_abs = 0.0;
    double rmse = 0.0;
};

VecStats compare_vec(const float* a, const float* b, size_t n) {
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    double max_abs = 0.0;
    double sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double va = double(a[i]);
        const double vb = double(b[i]);
        if (!std::isfinite(va) || !std::isfinite(vb)) {
            throw std::runtime_error("non-finite value detected during vector comparison");
        }
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        const double d = std::abs(va - vb);
        if (d > max_abs) max_abs = d;
        sq += d * d;
    }
    const double denom = std::sqrt(na) * std::sqrt(nb);
    const double cos = denom > 0.0 ? dot / denom : (na == nb ? 1.0 : 0.0);
    return {cos, max_abs, std::sqrt(sq / double(n))};
}

double symmetric_kl(const float* logits_p, const float* logits_q, size_t n) {
    float max_p = -std::numeric_limits<float>::infinity();
    float max_q = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n; ++i) {
        if (logits_p[i] > max_p) max_p = logits_p[i];
        if (logits_q[i] > max_q) max_q = logits_q[i];
    }
    double sum_p = 0.0;
    double sum_q = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sum_p += std::exp(double(logits_p[i] - max_p));
        sum_q += std::exp(double(logits_q[i] - max_q));
    }
    const double log_zp = double(max_p) + std::log(sum_p);
    const double log_zq = double(max_q) + std::log(sum_q);
    double kl_pq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double log_p = double(logits_p[i]) - log_zp;
        const double log_q = double(logits_q[i]) - log_zq;
        const double p = std::exp(log_p);
        if (p > 1e-30) {
            kl_pq += p * (log_p - log_q);
        }
    }
    return std::max(0.0, kl_pq);
}

int32_t argmax_f32(const float* x, size_t n) {
    size_t best = 0;
    float best_v = x[0];
    for (size_t i = 1; i < n; ++i) {
        if (x[i] > best_v) {
            best_v = x[i];
            best = i;
        }
    }
    return int32_t(best);
}

struct ParitySummary {
    double min_layer_cos = 1.0;
    double mean_layer_cos = 1.0;
    double max_layer_abs = 0.0;
    double min_logit_cos = 1.0;
    double mean_logit_cos = 1.0;
    double max_logit_abs = 0.0;
    uint32_t top1_matches = 0;
    uint32_t steps = 0;
};

ParitySummary run_parity_check(const std::string& label,
                               const fs::path& dir,
                               double min_cos_req,
                               uint32_t min_top1_req,
                               double min_mean_cos_req = 0.9999) {
    const GoldenData g = load_golden(dir / "golden.bin");
    ember::EngineConfig ecfg;
    ecfg.kv_type = ember::KvType::BF16;
    ecfg.max_slots = 1;
    ecfg.max_ctx_tokens = 256;
    auto engine = ember::Engine::open((dir / "model.gguf").string(), ecfg);

    ParitySummary sum;
    sum.steps = g.steps;
    double sum_layer_cos = 0.0;
    double sum_logit_cos = 0.0;

    std::vector<float> captured(size_t(g.n_layers) * g.hc_dim, 0.0f);
    for (uint32_t step = 0; step < g.steps; ++step) {
        ember::SlotToken st;
        st.slot = 0;
        st.token_id = g.tokens[step];
        st.update_seen = false;

        auto cap_fn = [&](uint32_t layer_idx, const float* s_host, uint32_t M, uint32_t hc_dim) {
            if (M != 1 || hc_dim != g.hc_dim || layer_idx >= g.n_layers) {
                throw std::runtime_error("unexpected layer capture dimensions");
            }
            std::memcpy(captured.data() + size_t(layer_idx) * hc_dim,
                        s_host,
                        size_t(hc_dim) * sizeof(float));
        };

        const auto out = engine->decode_step({st}, /*return_logits=*/true, cap_fn);
        for (uint32_t l = 0; l < g.n_layers; ++l) {
            const float* ref_s = g.layer_S.data() +
                                 (size_t(step) * g.n_layers + l) * g.hc_dim;
            const float* got_s = captured.data() + size_t(l) * g.hc_dim;
            const VecStats vs = compare_vec(got_s, ref_s, g.hc_dim);
            if (vs.cosine < sum.min_layer_cos) sum.min_layer_cos = vs.cosine;
            sum_layer_cos += vs.cosine;
            if (vs.max_abs > sum.max_layer_abs) sum.max_layer_abs = vs.max_abs;
        }

        const float* ref_l = g.logits.data() + size_t(step) * g.vocab;
        const VecStats ls = compare_vec(out.logits.data(), ref_l, g.vocab);
        if (ls.cosine < sum.min_logit_cos) sum.min_logit_cos = ls.cosine;
        sum_logit_cos += ls.cosine;
        if (ls.max_abs > sum.max_logit_abs) sum.max_logit_abs = ls.max_abs;

        const int32_t ref_top = argmax_f32(ref_l, g.vocab);
        if (out.tokens[0] == ref_top) {
            sum.top1_matches++;
        }
    }
    sum.mean_layer_cos = sum_layer_cos / double(size_t(sum.steps) * g.n_layers);
    sum.mean_logit_cos = sum_logit_cos / double(sum.steps);

    std::cout << "[parity:" << label << "] steps=" << sum.steps
              << " min_layer_cos=" << std::setprecision(8) << sum.min_layer_cos
              << " mean_layer_cos=" << sum.mean_layer_cos
              << " max_layer_abs=" << std::setprecision(5) << sum.max_layer_abs
              << " min_logit_cos=" << std::setprecision(8) << sum.min_logit_cos
              << " mean_logit_cos=" << sum.mean_logit_cos
              << " max_logit_abs=" << std::setprecision(5) << sum.max_logit_abs
              << " top1=" << sum.top1_matches << "/" << sum.steps << "\n";

    if (sum.min_layer_cos < min_cos_req || sum.min_logit_cos < min_cos_req) {
        throw std::runtime_error(label + " cosine below threshold " + std::to_string(min_cos_req));
    }
    if (sum.mean_layer_cos < min_mean_cos_req || sum.mean_logit_cos < min_mean_cos_req) {
        throw std::runtime_error(label + " mean cosine below threshold " + std::to_string(min_mean_cos_req));
    }
    if (sum.top1_matches < min_top1_req) {
        throw std::runtime_error(label + " top-1 matches below " + std::to_string(min_top1_req));
    }
    return sum;
}

void run_determinism_check(const fs::path& dir) {
    ember::EngineConfig ecfg;
    ecfg.kv_type = ember::KvType::BF16;
    ecfg.max_slots = 1;
    ecfg.max_ctx_tokens = 256;
    auto engine = ember::Engine::open((dir / "model.gguf").string(), ecfg);

    constexpr uint32_t N_STEPS = 64;
    std::vector<std::vector<int32_t>> run_tokens(3);
    std::vector<std::vector<float>> run_logits(3);

    for (size_t r = 0; r < 3; ++r) {
        engine->reset_all_slots();
        int32_t cur = 1;
        for (uint32_t s = 0; s < N_STEPS; ++s) {
            ember::SlotToken st;
            st.slot = 0;
            st.token_id = cur;
            st.update_seen = true;
            const auto out = engine->decode_step({st}, /*return_logits=*/true);
            run_tokens[r].push_back(out.tokens[0]);
            run_logits[r].insert(run_logits[r].end(), out.logits.begin(), out.logits.end());
            cur = (s == 20) ? 2 : out.tokens[0];
        }
    }

    for (size_t r = 1; r < 3; ++r) {
        if (run_tokens[r] != run_tokens[0]) {
            throw std::runtime_error("determinism failure: token IDs differ on run " + std::to_string(r));
        }
        const size_t bytes = run_logits[0].size() * sizeof(float);
        if (std::memcmp(run_logits[r].data(), run_logits[0].data(), bytes) != 0) {
            throw std::runtime_error("determinism failure: logits not bitwise-identical on run " + std::to_string(r));
        }
    }
    std::cout << "[determinism] 3 x " << N_STEPS << " tokens: bitwise-identical logits & token IDs\n";
}

struct MultiSlotSummary {
    double max_kl = 0.0;
    double min_cos = 1.0;
    double max_abs = 0.0;
    uint32_t token_matches = 0;
    uint32_t total_steps = 0;
};

MultiSlotSummary run_multislot_check(const fs::path& dir, ember::KvType kv_type) {
    const char* kv_name = (kv_type == ember::KvType::BF16)  ? "bf16"
                        : (kv_type == ember::KvType::Q8)    ? "q8"
                                                            : "nvfp4";
    // Non-contiguous slots {1, 3, 0, 2} inside max_slots=4, with staggered prefix lengths
    // (0, 5, 11, 19) so some sequences start pre-filled beyond indexer_budget=16 and cross
    // QSA block boundaries (pos % 4 == 0) asynchronously inside the concurrent batch.
    const std::vector<uint32_t> slot_ids = {1, 3, 0, 2};
    const std::vector<std::vector<int32_t>> prefixes = {
        {},
        {1, 17, 42, 99, 120},
        {1, 5, 19, 33, 77, 105, 211, 8, 9, 44, 66},
        {1, 12, 23, 34, 45, 56, 67, 78, 89, 90, 101, 112, 123, 134, 145, 156, 167, 178, 189},
    };
    const std::vector<int32_t> first_batch_toks = {1, 222, 333, 444};
    constexpr uint32_t BATCH_STEPS = 20;

    const uint32_t vocab = 512;
    std::vector<std::vector<int32_t>> solo_tokens(4, std::vector<int32_t>(BATCH_STEPS));
    std::vector<std::vector<float>> solo_logits(4, std::vector<float>(BATCH_STEPS * vocab));

    // Solo single-slot reference runs
    {
        ember::EngineConfig ecfg;
        ecfg.kv_type = kv_type;
        ecfg.max_slots = 1;
        ecfg.max_ctx_tokens = 256;
        auto engine = ember::Engine::open((dir / "model.gguf").string(), ecfg);

        for (size_t i = 0; i < 4; ++i) {
            engine->reset_slot(0);
            for (int32_t pt : prefixes[i]) {
                ember::SlotToken st;
                st.slot = 0;
                st.token_id = pt;
                st.update_seen = true;
                engine->decode_step({st});
            }
            int32_t cur = first_batch_toks[i];
            for (uint32_t s = 0; s < BATCH_STEPS; ++s) {
                ember::SlotToken st;
                st.slot = 0;
                st.token_id = cur;
                st.update_seen = true;
                const auto out = engine->decode_step({st}, /*return_logits=*/true);
                solo_tokens[i][s] = out.tokens[0];
                std::memcpy(solo_logits[i].data() + size_t(s) * vocab,
                            out.logits.data(),
                            vocab * sizeof(float));
                cur = (s == 7 && i == 2) ? 2 : out.tokens[0];
            }
        }
    }

    // Concurrent M=4 batched run on non-contiguous slots
    MultiSlotSummary sum;
    sum.total_steps = 4u * BATCH_STEPS;
    {
        ember::EngineConfig ecfg;
        ecfg.kv_type = kv_type;
        ecfg.max_slots = 4;
        ecfg.max_ctx_tokens = 512;
        ecfg.max_batch = 8;
        auto engine = ember::Engine::open((dir / "model.gguf").string(), ecfg);

        // Staggered pre-advance on slots {1, 4, 2, 5}
        for (size_t i = 0; i < 4; ++i) {
            for (int32_t pt : prefixes[i]) {
                ember::SlotToken st;
                st.slot = slot_ids[i];
                st.token_id = pt;
                st.update_seen = true;
                engine->decode_step({st});
            }
        }

        std::vector<int32_t> cur = first_batch_toks;
        for (uint32_t s = 0; s < BATCH_STEPS; ++s) {
            std::vector<ember::SlotToken> batch(4);
            for (size_t i = 0; i < 4; ++i) {
                batch[i].slot = slot_ids[i];
                batch[i].token_id = cur[i];
                batch[i].update_seen = true;
            }
            const auto out = engine->decode_step(batch, /*return_logits=*/true);
            for (size_t i = 0; i < 4; ++i) {
                const float* ref_l = solo_logits[i].data() + size_t(s) * vocab;
                const float* got_l = out.logits.data() + i * vocab;
                const VecStats vs = compare_vec(got_l, ref_l, vocab);
                const double kl = symmetric_kl(ref_l, got_l, vocab);
                if (kl > sum.max_kl) sum.max_kl = kl;
                if (vs.cosine < sum.min_cos) sum.min_cos = vs.cosine;
                if (vs.max_abs > sum.max_abs) sum.max_abs = vs.max_abs;
                if (out.tokens[i] == solo_tokens[i][s]) {
                    sum.token_matches++;
                }
                cur[i] = (s == 7 && i == 2) ? 2 : out.tokens[i];
            }
        }
    }

    std::cout << "[multislot:" << kv_name << "] M=4 slots={1,3,0,2}"
              << " max_kl=" << std::scientific << std::setprecision(3) << sum.max_kl
              << " min_cos=" << std::fixed << std::setprecision(8) << sum.min_cos
              << " max_abs=" << std::scientific << std::setprecision(3) << sum.max_abs
              << " top1=" << sum.token_matches << "/" << sum.total_steps << "\n";

    if (sum.max_kl > 1e-6 || sum.token_matches != sum.total_steps) {
        throw std::runtime_error(std::string("multislot mismatch for ") + kv_name);
    }
    return sum;
}

void run_tokenizer_and_reset_check(const fs::path& dir) {
    ember::EngineConfig ecfg;
    ecfg.max_slots = 2;
    ecfg.max_ctx_tokens = 128;
    auto engine = ember::Engine::open((dir / "model.gguf").string(), ecfg);

    auto tok = ember::Tokenizer::from_gguf(engine->gguf());
    const std::string sample = "Hello, Ember!";
    const auto ids = tok.encode(sample, /*parse_special=*/false);
    const std::string rt = tok.decode(ids);
    if (rt != sample) {
        throw std::runtime_error("tokenizer round-trip mismatch: got '" + rt + "'");
    }

    // Verify reset_slot reproduces fresh slot output identically
    ember::SlotToken s0;
    s0.slot = 0;
    s0.token_id = 1;
    const auto out_a = engine->decode_step({s0}, true);

    ember::SlotToken s1;
    s1.slot = 0;
    s1.token_id = out_a.tokens[0];
    engine->decode_step({s1}, false);
    if (engine->slot_pos(0) != 2) {
        throw std::runtime_error("expected slot_pos(0) == 2");
    }

    engine->reset_slot(0);
    if (engine->slot_pos(0) != 0) {
        throw std::runtime_error("expected slot_pos(0) == 0 after reset");
    }
    const auto out_b = engine->decode_step({s0}, true);
    if (out_a.tokens[0] != out_b.tokens[0] ||
        std::memcmp(out_a.logits.data(), out_b.logits.data(),
                    out_a.logits.size() * sizeof(float)) != 0) {
        throw std::runtime_error("reset_slot did not restore identical state");
    }
    std::cout << "[tokenizer+reset] roundtrip OK ('" << rt << "'), reset_slot bitwise-identical\n";
}

struct PrefillParitySummary {
    double max_kl_pf = 0.0;
    double mean_kl_pf = 0.0;
    double max_kl_dec = 0.0;
    double mean_kl_dec = 0.0;
    double mean_cos_pf = 1.0;
    double min_cos_dec = 1.0;
    uint32_t top1_pf = 0;
    uint32_t top1_dec = 0;
    uint32_t T = 0;
    uint32_t D = 0;
};

PrefillParitySummary run_prefill_parity_check(const std::string& label,
                                              const fs::path& dir,
                                              ember::KvType kv_type,
                                              uint32_t chunk_size) {
    constexpr uint32_t T = 80; // crosses PLE state (9), GDN C=64, QSA sparse boundary (pos=19)
    constexpr uint32_t D = 16; // post-prefill decode handoff steps (all sparse)

    ember::EngineConfig ecfg;
    ecfg.kv_type = kv_type;
    ecfg.max_slots = 1;
    ecfg.max_ctx_tokens = 256;
    ecfg.max_batch = 16;
    ecfg.prefill_chunk_size = chunk_size;
    auto engine = ember::Engine::open((dir / "model.gguf").string(), ecfg);
    const uint32_t V = engine->spec().vocab;

    // Deterministic prompt token sequence in [1, V - 1]
    std::vector<int32_t> prompt(T);
    uint64_t rng = 0x517CC1B727220A95ull;
    for (uint32_t t = 0; t < T; ++t) {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        const uint64_t r = rng * 0x2545F4914F6CDD1Dull;
        prompt[t] = int32_t(1u + uint32_t(r % (V - 1u)));
    }

    // 1. Reference: pure token-by-token decode_step for T + D tokens
    std::vector<float> ref_pf_logits(size_t(T) * V);
    std::vector<int32_t> ref_pf_toks(T);
    std::vector<float> ref_dec_logits(size_t(D) * V);
    std::vector<int32_t> ref_dec_toks(D);
    std::vector<int32_t> dec_inputs(D);

    engine->reset_slot(0);
    for (uint32_t t = 0; t < T; ++t) {
        ember::SlotToken st;
        st.slot = 0;
        st.token_id = prompt[t];
        st.update_seen = (t + 1u == T);
        const auto out = engine->decode_step({st}, /*return_logits=*/true);
        ref_pf_toks[t] = out.tokens[0];
        std::memcpy(ref_pf_logits.data() + size_t(t) * V, out.logits.data(),
                    size_t(V) * sizeof(float));
    }
    int32_t cur = ref_pf_toks.back();
    for (uint32_t d = 0; d < D; ++d) {
        dec_inputs[d] = cur;
        ember::SlotToken st;
        st.slot = 0;
        st.token_id = cur;
        st.update_seen = true;
        const auto out = engine->decode_step({st}, /*return_logits=*/true);
        ref_dec_toks[d] = out.tokens[0];
        std::memcpy(ref_dec_logits.data() + size_t(d) * V, out.logits.data(),
                    size_t(V) * sizeof(float));
        cur = out.tokens[0];
    }

    // 2. Candidate: Engine::prefill (return_all_logits=true) + D decode_step handoff
    auto run_once = [&](std::vector<float>& out_pf_logits, int32_t& out_pf_tok,
                        std::vector<float>& out_dec_logits, std::vector<int32_t>& out_dec_toks) {
        engine->reset_slot(0);
        const auto pf = engine->prefill(0, prompt, /*sample=*/{}, /*update_seen=*/true,
                                        /*return_logits=*/false, /*return_all_logits=*/true);
        if (engine->slot_pos(0) != T) {
            throw std::runtime_error("prefill(" + label + "): unexpected slot_pos");
        }
        out_pf_tok = pf.tokens[0];
        out_pf_logits = pf.logits;

        out_dec_logits.resize(size_t(D) * V);
        out_dec_toks.resize(D);
        for (uint32_t d = 0; d < D; ++d) {
            ember::SlotToken st;
            st.slot = 0;
            st.token_id = dec_inputs[d];
            st.update_seen = true;
            const auto out = engine->decode_step({st}, /*return_logits=*/true);
            out_dec_toks[d] = out.tokens[0];
            std::memcpy(out_dec_logits.data() + size_t(d) * V, out.logits.data(),
                        size_t(V) * sizeof(float));
        }
    };

    std::vector<float> pf_logits_a, dec_logits_a;
    std::vector<int32_t> dec_toks_a;
    int32_t pf_tok_a = -1;
    run_once(pf_logits_a, pf_tok_a, dec_logits_a, dec_toks_a);

    // 3. Bit-exact determinism repeat
    std::vector<float> pf_logits_b, dec_logits_b;
    std::vector<int32_t> dec_toks_b;
    int32_t pf_tok_b = -1;
    run_once(pf_logits_b, pf_tok_b, dec_logits_b, dec_toks_b);
    if (pf_tok_a != pf_tok_b || dec_toks_a != dec_toks_b ||
        std::memcmp(pf_logits_a.data(), pf_logits_b.data(), pf_logits_a.size() * sizeof(float)) != 0 ||
        std::memcmp(dec_logits_a.data(), dec_logits_b.data(), dec_logits_a.size() * sizeof(float)) != 0) {
        throw std::runtime_error("prefill(" + label + "): non-deterministic outputs across repeat");
    }

    // 4. Last-token-only fast path (return_logits=true, return_all_logits=false)
    {
        engine->reset_slot(0);
        const auto pf_last = engine->prefill(0, prompt, /*sample=*/{}, /*update_seen=*/true,
                                             /*return_logits=*/true, /*return_all_logits=*/false);
        const float* ref_last = ref_pf_logits.data() + size_t(T - 1u) * V;
        const double kl_last = symmetric_kl(ref_last, pf_last.logits.data(), V);
        if (kl_last > 0.002 || pf_last.tokens[0] != ref_pf_toks.back()) {
            throw std::runtime_error("prefill(" + label + "): last-token fast path mismatch (kl=" +
                                     std::to_string(kl_last) + ")");
        }
    }

    PrefillParitySummary sum;
    sum.T = T;
    sum.D = D;
    double kl_pf_sum = 0.0;
    double cos_pf_sum = 0.0;
    for (uint32_t t = 0; t < T; ++t) {
        const float* r = ref_pf_logits.data() + size_t(t) * V;
        const float* g = pf_logits_a.data() + size_t(t) * V;
        const VecStats vs = compare_vec(g, r, V);
        const double kl = symmetric_kl(r, g, V);
        if (kl > sum.max_kl_pf) sum.max_kl_pf = kl;
        kl_pf_sum += kl;
        cos_pf_sum += vs.cosine;
        if (argmax_f32(g, V) == ref_pf_toks[t]) sum.top1_pf++;
    }
    sum.mean_kl_pf = kl_pf_sum / double(T);
    sum.mean_cos_pf = cos_pf_sum / double(T);

    double kl_dec_sum = 0.0;
    for (uint32_t d = 0; d < D; ++d) {
        const float* r = ref_dec_logits.data() + size_t(d) * V;
        const float* g = dec_logits_a.data() + size_t(d) * V;
        const VecStats vs = compare_vec(g, r, V);
        const double kl = symmetric_kl(r, g, V);
        if (kl > sum.max_kl_dec) sum.max_kl_dec = kl;
        kl_dec_sum += kl;
        if (vs.cosine < sum.min_cos_dec) sum.min_cos_dec = vs.cosine;
        if (dec_toks_a[d] == ref_dec_toks[d]) sum.top1_dec++;
    }
    sum.mean_kl_dec = kl_dec_sum / double(D);

    std::cout << "[prefill:" << label << "] T=" << T << " chunk=" << chunk_size << " dec=" << D
              << " pf_mean_kl=" << std::scientific << std::setprecision(3) << sum.mean_kl_pf
              << " pf_max_kl=" << sum.max_kl_pf
              << " dec_max_kl=" << sum.max_kl_dec
              << " pf_mean_cos=" << std::fixed << std::setprecision(6) << sum.mean_cos_pf
              << " dec_min_cos=" << std::setprecision(8) << sum.min_cos_dec
              << " top1_pf=" << sum.top1_pf << "/" << T
              << " top1_dec=" << sum.top1_dec << "/" << D
              << " det=bit-exact\n";

    // Gate G2 checks: mean KL <= 0.001 over prompt, plus strict per-step decode
    // handoff parity (max KL <= 0.002, min cos >= 0.999, exact greedy token match).
    // For mixed quantized models, F16 WMMA prefill vs Q8_1 decode can flip a few
    // synthetic router/indexer ties, lowering pf_mean_cos/top1_pf slightly.
    const bool is_mixed = (label.rfind("mixed", 0) == 0);
    const double min_pf_cos = is_mixed ? 0.97 : 0.998;
    const uint32_t max_pf_flips = is_mixed ? 8u : 1u;
    if (sum.mean_kl_pf > 0.001 || sum.max_kl_dec > 0.002) {
        throw std::runtime_error("prefill(" + label + ") exceeded Gate G2 KL limit");
    }
    if (sum.mean_cos_pf < min_pf_cos || sum.min_cos_dec < 0.999) {
        throw std::runtime_error("prefill(" + label + ") cosine below threshold");
    }
    if ((!is_mixed && pf_tok_a != ref_pf_toks.back()) || sum.top1_pf + max_pf_flips < T ||
        sum.top1_dec != D) {
        throw std::runtime_error("prefill(" + label + ") greedy handoff token mismatch");
    }
    return sum;
}

struct GraphParitySummary {
    uint32_t m1_steps = 0;
    uint32_t m1_token_matches = 0;
    bool m1_bitwise_identical = false;
    uint32_t m4_steps = 0;
    uint32_t m4_token_matches = 0;
    bool m4_bitwise_identical = false;
};

GraphParitySummary run_graph_parity_check(const fs::path& dir, ember::KvType kv_type) {
    const char* kv_name = (kv_type == ember::KvType::BF16)  ? "bf16"
                        : (kv_type == ember::KvType::Q8)    ? "q8"
                                                            : "nvfp4";
    GraphParitySummary sum;

    // 1. Solo M=1 64-step decode (crosses PLE conv, GDN, and QSA sparse boundary pos=16)
    constexpr uint32_t N_SOLO = 64;
    sum.m1_steps = N_SOLO;
    auto run_solo = [&](bool use_graph, std::vector<int32_t>& toks, std::vector<float>& logits) {
        ember::EngineConfig ecfg;
        ecfg.kv_type = kv_type;
        ecfg.max_slots = 1;
        ecfg.max_ctx_tokens = 256;
        ecfg.use_hip_graph = use_graph;
        auto engine = ember::Engine::open((dir / "model.gguf").string(), ecfg);
        if (engine->config().use_hip_graph != use_graph) {
            throw std::runtime_error("unexpected use_hip_graph config state");
        }
        const uint32_t V = engine->spec().vocab;
        toks.resize(N_SOLO);
        logits.resize(size_t(N_SOLO) * V);
        int32_t cur = 1;
        for (uint32_t s = 0; s < N_SOLO; ++s) {
            ember::SlotToken st;
            st.slot = 0;
            st.token_id = cur;
            st.update_seen = true;
            const auto out = engine->decode_step({st}, /*return_logits=*/true);
            toks[s] = out.tokens[0];
            std::memcpy(logits.data() + size_t(s) * V, out.logits.data(), size_t(V) * sizeof(float));
            cur = (s == 20u) ? 2 : out.tokens[0];
        }
    };
    std::vector<int32_t> m1_toks_g, m1_toks_ng;
    std::vector<float> m1_logits_g, m1_logits_ng;
    run_solo(true, m1_toks_g, m1_logits_g);
    run_solo(false, m1_toks_ng, m1_logits_ng);
    for (uint32_t s = 0; s < N_SOLO; ++s) {
        if (m1_toks_g[s] == m1_toks_ng[s]) sum.m1_token_matches++;
    }
    sum.m1_bitwise_identical =
        (m1_logits_g.size() == m1_logits_ng.size()) &&
        (std::memcmp(m1_logits_g.data(), m1_logits_ng.data(),
                     m1_logits_g.size() * sizeof(float)) == 0);

    // 2. Multi-slot M=4 on non-contiguous slots {1, 3, 0, 2} + mid-run reset_slot(3)
    const std::vector<uint32_t> slot_ids = {1, 3, 0, 2};
    const std::vector<std::vector<int32_t>> prefixes = {
        {},
        {1, 17, 42, 99, 120},
        {1, 5, 19, 33, 77, 105, 211, 8, 9, 44, 66},
        {1, 12, 23, 34, 45, 56, 67, 78, 89, 90, 101, 112, 123, 134, 145, 156, 167, 178, 189},
    };
    const std::vector<int32_t> first_batch_toks = {1, 222, 333, 444};
    constexpr uint32_t PHASE1_STEPS = 20;
    constexpr uint32_t PHASE2_STEPS = 8;
    sum.m4_steps = 4u * (PHASE1_STEPS + PHASE2_STEPS);

    auto run_m4 = [&](bool use_graph, std::vector<int32_t>& toks, std::vector<float>& logits) {
        ember::EngineConfig ecfg;
        ecfg.kv_type = kv_type;
        ecfg.max_slots = 4;
        ecfg.max_ctx_tokens = 512;
        ecfg.max_batch = 8;
        ecfg.use_hip_graph = use_graph;
        auto engine = ember::Engine::open((dir / "model.gguf").string(), ecfg);
        const uint32_t V = engine->spec().vocab;

        for (size_t i = 0; i < 4; ++i) {
            for (int32_t pt : prefixes[i]) {
                ember::SlotToken st;
                st.slot = slot_ids[i];
                st.token_id = pt;
                st.update_seen = true;
                engine->decode_step({st});
            }
        }
        toks.reserve(sum.m4_steps);
        logits.reserve(size_t(sum.m4_steps) * V);
        std::vector<int32_t> cur = first_batch_toks;
        for (uint32_t s = 0; s < PHASE1_STEPS; ++s) {
            std::vector<ember::SlotToken> batch(4);
            for (size_t i = 0; i < 4; ++i) {
                batch[i].slot = slot_ids[i];
                batch[i].token_id = cur[i];
                batch[i].update_seen = true;
            }
            const auto out = engine->decode_step(batch, /*return_logits=*/true);
            toks.insert(toks.end(), out.tokens.begin(), out.tokens.end());
            logits.insert(logits.end(), out.logits.begin(), out.logits.end());
            for (size_t i = 0; i < 4; ++i) {
                cur[i] = (s == 7u && i == 2u) ? 2 : out.tokens[i];
            }
        }

        // Reset slot 3 mid-run and continue M=4 decode
        engine->reset_slot(3);
        cur[1] = 77;
        for (uint32_t s = 0; s < PHASE2_STEPS; ++s) {
            std::vector<ember::SlotToken> batch(4);
            for (size_t i = 0; i < 4; ++i) {
                batch[i].slot = slot_ids[i];
                batch[i].token_id = cur[i];
                batch[i].update_seen = true;
            }
            const auto out = engine->decode_step(batch, /*return_logits=*/true);
            toks.insert(toks.end(), out.tokens.begin(), out.tokens.end());
            logits.insert(logits.end(), out.logits.begin(), out.logits.end());
            for (size_t i = 0; i < 4; ++i) {
                cur[i] = out.tokens[i];
            }
        }
    };
    std::vector<int32_t> m4_toks_g, m4_toks_ng;
    std::vector<float> m4_logits_g, m4_logits_ng;
    run_m4(true, m4_toks_g, m4_logits_g);
    run_m4(false, m4_toks_ng, m4_logits_ng);
    for (size_t i = 0; i < sum.m4_steps; ++i) {
        if (m4_toks_g[i] == m4_toks_ng[i]) sum.m4_token_matches++;
    }
    sum.m4_bitwise_identical =
        (m4_logits_g.size() == m4_logits_ng.size()) &&
        (std::memcmp(m4_logits_g.data(), m4_logits_ng.data(),
                     m4_logits_g.size() * sizeof(float)) == 0);

    std::cout << "[graph_parity:" << kv_name << "]"
              << " m1=" << sum.m1_token_matches << "/" << sum.m1_steps
              << " (bitwise=" << (sum.m1_bitwise_identical ? "true" : "false") << ")"
              << " m4+reset=" << sum.m4_token_matches << "/" << sum.m4_steps
              << " (bitwise=" << (sum.m4_bitwise_identical ? "true" : "false") << ")\n";

    if (sum.m1_token_matches != sum.m1_steps || !sum.m1_bitwise_identical ||
        sum.m4_token_matches != sum.m4_steps || !sum.m4_bitwise_identical) {
        throw std::runtime_error(std::string("graph vs no-graph parity mismatch for ") + kv_name);
    }
    return sum;
}

void run_env_no_graph_check(const fs::path& dir) {
    struct EnvGuard {
        bool had_prev = false;
        std::string prev;
        EnvGuard() {
            const char* p = std::getenv("EMBER_NO_GRAPH");
            if (p != nullptr) {
                had_prev = true;
                prev = p;
            }
        }
        ~EnvGuard() {
            if (had_prev) {
                setenv("EMBER_NO_GRAPH", prev.c_str(), 1);
            } else {
                unsetenv("EMBER_NO_GRAPH");
            }
        }
    } guard;

    setenv("EMBER_NO_GRAPH", "1", 1);
    ember::EngineConfig ecfg;
    ecfg.kv_type = ember::KvType::BF16;
    ecfg.max_slots = 1;
    ecfg.max_ctx_tokens = 128;
    ecfg.use_hip_graph = true;
    auto engine = ember::Engine::open((dir / "model.gguf").string(), ecfg);
    if (engine->config().use_hip_graph) {
        throw std::runtime_error("EMBER_NO_GRAPH=1 did not disable use_hip_graph");
    }
    int32_t cur = 1;
    for (int s = 0; s < 4; ++s) {
        ember::SlotToken st;
        st.slot = 0;
        st.token_id = cur;
        const auto out = engine->decode_step({st});
        cur = out.tokens[0];
    }
    std::cout << "[env_override] EMBER_NO_GRAPH=1 disables graph capture cleanly\n";
}

void run_hybrid_layer_major_parity_check(const fs::path& dir) {
    struct EnvRestore {
        const char* key;
        bool had = false;
        std::string prev;
        explicit EnvRestore(const char* k) : key(k) {
            if (const char* v = std::getenv(k)) {
                had = true;
                prev = v;
            }
        }
        ~EnvRestore() {
            if (had) setenv(key, prev.c_str(), 1);
            else unsetenv(key);
        }
    };
    EnvRestore guard_lm("EMBER_LAYER_MAJOR");
    EnvRestore guard_mac("EMBER_LAYER_MAJOR_MACRO");

    // 80-token prompt crossing QSA sparse boundary, PLE conv, GDN, and non-4-aligned chunks (W=29).
    constexpr uint32_t T = 80;
    constexpr uint32_t D = 16;
    std::vector<int32_t> prompt(T);
    for (uint32_t i = 0; i < T; ++i) {
        prompt[i] = int32_t((i * 37u + 11u) % 250u) + 1;
    }
    prompt[31] = 2; // mid-prompt EOS for PLE segment reset

    auto run_mode = [&](const char* lm_val, const char* macro_val,
                        std::vector<int32_t>& out_toks, std::vector<float>& out_logits) {
        setenv("EMBER_LAYER_MAJOR", lm_val, 1);
        if (macro_val) setenv("EMBER_LAYER_MAJOR_MACRO", macro_val, 1);
        else unsetenv("EMBER_LAYER_MAJOR_MACRO");

        ember::EngineConfig ecfg;
        ecfg.kv_type = ember::KvType::BF16;
        ecfg.max_slots = 1;
        ecfg.max_ctx_tokens = 256;
        ecfg.prefill_chunk_size = 29;
        ecfg.vram_cap_gib = 0.001; // force hybrid mode (cold experts) on tiny_mixed
        ecfg.online_lfu = false;
        auto engine = ember::Engine::open((dir / "model.gguf").string(), ecfg);
        if (!engine->is_hybrid()) {
            throw std::runtime_error("hybrid_layer_major: expected engine->is_hybrid() == true");
        }
        const uint32_t V = engine->spec().vocab;
        out_toks.clear();
        out_logits.clear();
        out_toks.reserve(1 + D);
        out_logits.reserve(size_t(1 + D) * V);

        const auto pf = engine->prefill(0, prompt, /*sample=*/{}, /*update_seen=*/true,
                                        /*return_logits=*/true, /*return_all_logits=*/false);
        out_toks.push_back(pf.tokens[0]);
        out_logits.insert(out_logits.end(), pf.logits.begin(), pf.logits.end());

        int32_t cur = pf.tokens[0];
        for (uint32_t d = 0; d < D; ++d) {
            ember::SlotToken st;
            st.slot = 0;
            st.token_id = cur;
            st.update_seen = true;
            const auto step = engine->decode_step({st}, /*return_logits=*/true);
            out_toks.push_back(step.tokens[0]);
            out_logits.insert(out_logits.end(), step.logits.begin(), step.logits.end());
            cur = step.tokens[0];
        }
        return V;
    };

    std::vector<int32_t> cm_toks, lm1_toks, lm2_toks;
    std::vector<float> cm_logits, lm1_logits, lm2_logits;
    const uint32_t V = run_mode("0", nullptr, cm_toks, cm_logits);
    run_mode("1", "16384", lm1_toks, lm1_logits);
    run_mode("1", "58", lm2_toks, lm2_logits);

    auto check_vs = [&](const char* label, const std::vector<int32_t>& toks,
                        const std::vector<float>& logits) {
        double max_kl = 0.0;
        double min_cos = 1.0;
        uint32_t matches = 0;
        for (size_t i = 0; i < cm_toks.size(); ++i) {
            const float* r = cm_logits.data() + i * V;
            const float* g = logits.data() + i * V;
            const double kl = symmetric_kl(r, g, V);
            const VecStats vs = compare_vec(g, r, V);
            if (kl > max_kl) max_kl = kl;
            if (vs.cosine < min_cos) min_cos = vs.cosine;
            if (toks[i] == cm_toks[i]) matches++;
        }
        std::cout << "[hybrid_layer_major:" << label << "] T=" << T << " W=29 dec=" << D
                  << " matches=" << matches << "/" << cm_toks.size()
                  << " max_kl=" << std::scientific << std::setprecision(3) << max_kl
                  << " min_cos=" << std::fixed << std::setprecision(8) << min_cos << "\n";
        if (matches != cm_toks.size() || max_kl > 1e-4 || min_cos < 0.99999) {
            throw std::runtime_error(std::string("hybrid_layer_major(") + label +
                                     "): mismatch vs chunk-major");
        }
    };

    check_vs("1macro", lm1_toks, lm1_logits);
    check_vs("2macro", lm2_toks, lm2_logits);
    unsetenv("EMBER_LAYER_MAJOR");
    unsetenv("EMBER_LAYER_MAJOR_MACRO");
}

// ---------------------------------------------------------------------------
// Modern llama.cpp fused Qwen4 layout (conversion/qwen.py _SHARED_INPUT_MERGES):
// rewrite the tiny GGUF so every same-type [a | b] pair is concatenated along its
// rows under the fused name, then require the engine to be BITWISE identical to
// the unfused file (decode logits + prefill logits). GgufFile::open splits the
// fused tensors back into zero-copy row views.
// ---------------------------------------------------------------------------

void gguf_put(std::vector<uint8_t>& b, const void* p, size_t n) {
    const auto* c = static_cast<const uint8_t*>(p);
    b.insert(b.end(), c, c + n);
}
void gguf_put_u32(std::vector<uint8_t>& b, uint32_t v) { gguf_put(b, &v, 4); }
void gguf_put_u64(std::vector<uint8_t>& b, uint64_t v) { gguf_put(b, &v, 8); }
void gguf_put_str(std::vector<uint8_t>& b, const std::string& s) {
    gguf_put_u64(b, s.size());
    gguf_put(b, s.data(), s.size());
}

void gguf_put_value(std::vector<uint8_t>& b, const ember::GgufValue& v, ember::GgufValueType t) {
    using VT = ember::GgufValueType;
    switch (t) {
    case VT::UINT8: case VT::INT8: case VT::BOOL: gguf_put(b, &v.u, 1); break; // low bytes (LE)
    case VT::UINT16: case VT::INT16: gguf_put(b, &v.u, 2); break;
    case VT::UINT32: case VT::INT32: gguf_put(b, &v.u, 4); break;
    case VT::UINT64: case VT::INT64: gguf_put(b, &v.u, 8); break;
    case VT::FLOAT32: { const float f = float(v.f); gguf_put(b, &f, 4); break; }
    case VT::FLOAT64: gguf_put(b, &v.f, 8); break;
    case VT::STRING: gguf_put_str(b, v.s); break;
    case VT::ARRAY:
        gguf_put_u32(b, uint32_t(v.array_type));
        gguf_put_u64(b, v.arr.size());
        for (const auto& e : v.arr) gguf_put_value(b, e, v.array_type);
        break;
    }
}

// Writes `src` re-laid-out with fused [a | b] tensors; returns the number fused.
uint32_t write_fused_copy(const fs::path& src, const fs::path& dst) {
    const ember::GgufFile f = ember::GgufFile::open(src.string());
    if (!f.fused_splits().empty()) throw std::runtime_error("fused copy: source is already fused");
    const char* const kinds[4][3] = {
        {"hc_attn_down", "hc_attn_inject", "hc_attn_down_inject"},
        {"hc_ffn_down", "hc_ffn_inject", "hc_ffn_down_inject"},
        {"attn_qkv", "attn_gate", "attn_qkv_gate"},
        {"ssm_beta", "ssm_alpha", "ssm_beta_alpha"},
    };
    struct OutT {
        std::string name;
        const ember::GgufTensorInfo* a = nullptr;
        const ember::GgufTensorInfo* b = nullptr; // set when fused
    };
    // pass 1: pick every fusable pair (the file may store b before a, e.g. ssm_alpha
    // before ssm_beta), pass 2: emit a fused tensor at a's position and drop b.
    std::vector<OutT> outs;
    std::vector<OutT> pairs;
    for (const auto& t : f.tensors()) {
        const size_t dot = t.name.find('.', 4);
        if (t.name.rfind("blk.", 0) != 0 || dot == std::string::npos) continue;
        const std::string blk = t.name.substr(0, dot + 1);
        for (const auto& k : kinds) {
            if (t.name != blk + k[0] + ".weight") continue;
            const ember::GgufTensorInfo* pb = f.find_tensor(blk + k[1] + ".weight");
            const bool scaled = f.find_tensor(blk + k[0] + ".scale") != nullptr ||
                                f.find_tensor(blk + k[1] + ".scale") != nullptr;
            if (pb && !scaled && pb->ggml_type_id == t.ggml_type_id && pb->n_dims == 2 &&
                t.n_dims == 2 && pb->ne[0] == t.ne[0]) {
                pairs.push_back(OutT{blk + k[2] + ".weight", &t, pb});
            }
        }
    }
    for (const auto& t : f.tensors()) {
        bool is_b = false;
        const OutT* fused_here = nullptr;
        for (const auto& pr : pairs) {
            if (pr.b == &t) is_b = true;
            if (pr.a == &t) fused_here = &pr;
        }
        if (is_b) continue;
        outs.push_back(fused_here ? *fused_here : OutT{t.name, &t, nullptr});
    }
    const uint32_t n_fused = uint32_t(pairs.size());

    const uint64_t align = f.alignment();
    std::vector<uint8_t> out;
    gguf_put_u32(out, 0x46554747u);
    gguf_put_u32(out, 3u);
    gguf_put_u64(out, outs.size());
    gguf_put_u64(out, f.kv().size());
    for (const auto& kv : f.kv()) {
        gguf_put_str(out, kv.key);
        gguf_put_u32(out, uint32_t(kv.value.type));
        gguf_put_value(out, kv.value, kv.value.type);
    }
    uint64_t off = 0;
    std::vector<uint64_t> offs;
    for (const auto& o : outs) {
        gguf_put_str(out, o.name);
        gguf_put_u32(out, o.a->n_dims);
        for (uint32_t d = 0; d < o.a->n_dims; ++d) {
            gguf_put_u64(out, (d == 1 && o.b) ? o.a->ne[1] + o.b->ne[1] : o.a->ne[d]);
        }
        gguf_put_u32(out, o.a->ggml_type_id);
        gguf_put_u64(out, off);
        offs.push_back(off);
        const uint64_t nb = o.a->nbytes + (o.b ? o.b->nbytes : 0u);
        off = (off + nb + align - 1) / align * align;
    }
    out.resize(size_t((out.size() + align - 1) / align * align), 0);
    const size_t data0 = out.size();
    out.resize(data0 + size_t(off), 0);
    for (size_t i = 0; i < outs.size(); ++i) {
        const ember::TensorView va = f.tensor_view(*outs[i].a);
        std::memcpy(out.data() + data0 + offs[i], va.data, size_t(va.nbytes));
        if (outs[i].b) {
            const ember::TensorView vb = f.tensor_view(*outs[i].b);
            std::memcpy(out.data() + data0 + offs[i] + va.nbytes, vb.data, size_t(vb.nbytes));
        }
    }
    std::ofstream of(dst, std::ios::binary | std::ios::trunc);
    of.write(reinterpret_cast<const char*>(out.data()), std::streamsize(out.size()));
    if (!of) throw std::runtime_error("fused copy: cannot write " + dst.string());
    return n_fused;
}

void run_fused_layout_parity_check(const std::string& tag, const fs::path& dir,
                                   uint32_t min_fused) {
    const fs::path fused_path = dir / "model_fused.gguf";
    const uint32_t n_fused = write_fused_copy(dir / "model.gguf", fused_path);
    if (n_fused < min_fused) {
        throw std::runtime_error("fused(" + tag + "): only " + std::to_string(n_fused) +
                                 " pairs fused, expected >= " + std::to_string(min_fused));
    }
    {
        const ember::GgufFile g = ember::GgufFile::open(fused_path.string());
        if (g.fused_splits().size() != n_fused) {
            throw std::runtime_error("fused(" + tag + "): reader split " +
                                     std::to_string(g.fused_splits().size()) + " of " +
                                     std::to_string(n_fused) + " fused tensors");
        }
    }

    constexpr uint32_t N_STEPS = 24;
    const std::vector<int32_t> prompt = {1, 17, 42, 99, 120, 7, 300, 5, 66, 201, 3, 88, 150, 9,
                                         31, 260, 2, 77, 140, 12};
    struct Run {
        std::vector<int32_t> toks;
        std::vector<float> logits;
        std::vector<float> pf_logits;
        int32_t pf_tok = -1;
    };
    auto run = [&](const fs::path& model) {
        ember::EngineConfig ecfg;
        ecfg.kv_type = ember::KvType::BF16;
        ecfg.max_slots = 1;
        ecfg.max_ctx_tokens = 256;
        auto engine = ember::Engine::open(model.string(), ecfg);
        Run r;
        int32_t cur = 1;
        for (uint32_t s = 0; s < N_STEPS; ++s) {
            ember::SlotToken st;
            st.slot = 0;
            st.token_id = cur;
            st.update_seen = true;
            const auto out = engine->decode_step({st}, /*return_logits=*/true);
            r.toks.push_back(out.tokens[0]);
            r.logits.insert(r.logits.end(), out.logits.begin(), out.logits.end());
            cur = out.tokens[0];
        }
        engine->reset_slot(0);
        const auto pf = engine->prefill(0, prompt, /*sample=*/{}, /*update_seen=*/true,
                                        /*return_logits=*/false, /*return_all_logits=*/true);
        r.pf_logits = pf.logits;
        r.pf_tok = pf.tokens[0];
        return r;
    };
    const Run ref = run(dir / "model.gguf");
    const Run got = run(fused_path);
    if (got.toks != ref.toks || got.pf_tok != ref.pf_tok) {
        throw std::runtime_error("fused(" + tag + "): token IDs differ from the unfused layout");
    }
    if (got.logits.size() != ref.logits.size() ||
        std::memcmp(got.logits.data(), ref.logits.data(), ref.logits.size() * sizeof(float)) != 0) {
        throw std::runtime_error("fused(" + tag + "): decode logits not bitwise-identical");
    }
    if (got.pf_logits.size() != ref.pf_logits.size() ||
        std::memcmp(got.pf_logits.data(), ref.pf_logits.data(),
                    ref.pf_logits.size() * sizeof(float)) != 0) {
        throw std::runtime_error("fused(" + tag + "): prefill logits not bitwise-identical");
    }
    std::error_code ec;
    fs::remove(fused_path, ec);
    std::cout << "[fused_layout] " << tag << ": " << n_fused
              << " fused tensors split on load; decode " << N_STEPS << " steps + prefill T="
              << prompt.size() << ": bitwise-identical logits & tokens vs unfused\n";
}

namespace fitq_e2e {

struct WPart {
    std::string name;
    std::vector<uint8_t> bytes;
};
struct WRec {
    std::string name;
    ember::mjson::Value keys = ember::mjson::make_object();
    std::vector<WPart> parts;
};

template <class T>
std::vector<uint8_t> bytes_of(const std::vector<T>& v) {
    const auto* p = reinterpret_cast<const uint8_t*>(v.data());
    return std::vector<uint8_t>(p, p + v.size() * sizeof(T));
}

inline uint64_t al64(uint64_t v) { return (v + 63ull) & ~63ull; }

ember::mjson::Value common_keys(const char* kind, const char* role, int64_t layer,
                                const std::vector<uint64_t>& shape) {
    namespace mj = ember::mjson;
    mj::Value k = mj::make_object();
    mj::set(k, "kind", mj::make_string(kind));
    mj::set(k, "role", mj::make_string(role));
    mj::set(k, "layer", mj::make_int(layer));
    mj::Value s = mj::make_array();
    for (uint64_t d : shape) s.arr.push_back(mj::make_int(int64_t(d)));
    mj::set(k, "shape", s);
    return k;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1ull) {}
    uint32_t u32() {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        return uint32_t((x * 0x2545F4914F6CDD1Dull) >> 32);
    }
};

std::vector<uint32_t> make_signs(Rng& g, uint32_t n) {
    std::vector<uint32_t> s((n + 31u) / 32u, 0u);
    for (auto& w : s) w = g.u32();
    if (n % 32u) s.back() &= (1u << (n % 32u)) - 1u;
    return s;
}

WRec rec_signs(const std::string& name, const std::vector<uint32_t>& bits, uint32_t n, uint32_t block) {
    namespace mj = ember::mjson;
    WRec r;
    r.name = name;
    r.keys = common_keys("signs", "signs", -1, {n});
    mj::set(r.keys, "n", mj::make_int(int64_t(n)));
    mj::set(r.keys, "block", mj::make_int(int64_t(block)));
    r.parts.push_back({"bits", bytes_of(bits)});
    return r;
}

WRec rec_exact(const std::string& name, const char* dtype, const std::vector<uint64_t>& shape,
               std::vector<uint8_t> data, const char* role = "norms", int64_t layer = -1) {
    namespace mj = ember::mjson;
    WRec r;
    r.name = name;
    r.keys = common_keys("exact", role, layer, shape);
    mj::set(r.keys, "dtype", mj::make_string(dtype));
    r.parts.push_back({"data", std::move(data)});
    return r;
}

WRec rec_exact_f32(const std::string& name, const std::vector<uint64_t>& shape,
                   const std::vector<float>& vals, const char* role = "norms", int64_t layer = -1) {
    return rec_exact(name, "F32", shape, bytes_of(vals), role, layer);
}

WRec rec_exact_bf16(const std::string& name, const std::vector<uint64_t>& shape,
                    const std::vector<float>& vals, const char* role, int64_t layer = -1) {
    std::vector<uint16_t> bf16(vals.size());
    for (size_t i = 0; i < vals.size(); ++i) {
        uint32_t u = 0;
        std::memcpy(&u, &vals[i], 4);
        bf16[i] = ((u & 0x7FFFFFFFu) > 0x7F800000u)
                      ? uint16_t((u >> 16) | 0x0040u)
                      : uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }
    return rec_exact(name, "BF16", shape, bytes_of(bf16), role, layer);
}

void quantize_int8row(const float* src, uint32_t rows, uint32_t cols,
                      std::vector<uint8_t>& u8, std::vector<uint16_t>& scales) {
    u8.resize(size_t(rows) * cols);
    scales.resize(rows);
    for (uint32_t r = 0; r < rows; ++r) {
        const float* row = src + size_t(r) * cols;
        float amax = 0.0f;
        for (uint32_t c = 0; c < cols; ++c) amax = std::fmax(amax, std::fabs(row[c]));
        const float s = std::fmax(amax / 127.0f, 1e-6f);
        scales[r] = ember::fitq::f32_to_f16(s);
        const float hs = ember::fitq::f16_to_f32(scales[r]);
        for (uint32_t c = 0; c < cols; ++c) {
            const int q = int(std::lround(double(row[c]) / double(hs))) + 128;
            u8[size_t(r) * cols + c] = uint8_t(std::clamp(q, 1, 255));
        }
    }
}

WRec rec_int8row_from_f32(const std::string& name, const float* src, uint32_t rows, uint32_t cols,
                          const char* role, int64_t layer = -1) {
    std::vector<uint8_t> u8;
    std::vector<uint16_t> sc;
    quantize_int8row(src, rows, cols, u8, sc);
    WRec r;
    r.name = name;
    r.keys = common_keys("int8row", role, layer, {rows, cols});
    r.parts.push_back({"scale", bytes_of(sc)});
    r.parts.push_back({"u8", std::move(u8)});
    return r;
}

WRec rec_plain8_from_f32(const std::string& name, const float* W, uint32_t N, uint32_t K,
                         uint32_t rot_in, uint32_t rot_out, const std::vector<uint32_t>* in_signs,
                         const std::string& sign_in_name, const std::vector<uint32_t>* out_signs,
                         const char* role, int64_t layer = -1) {
    namespace mj = ember::mjson;
    std::vector<double> wd(size_t(N) * K);
    for (size_t i = 0; i < wd.size(); ++i) wd[i] = double(W[i]);

    auto had64 = [](double* v, uint32_t n, uint32_t stride, uint32_t b) {
        for (uint32_t s = 1; s < b; s <<= 1) {
            for (uint32_t base = 0; base < n; base += 2u * s) {
                for (uint32_t i = base; i < base + s; ++i) {
                    const double a = v[uint64_t(i) * stride];
                    const double c = v[uint64_t(i + s) * stride];
                    v[uint64_t(i) * stride] = a + c;
                    v[uint64_t(i + s) * stride] = a - c;
                }
            }
        }
        const double inv = 1.0 / std::sqrt(double(b));
        for (uint32_t i = 0; i < n; ++i) v[uint64_t(i) * stride] *= inv;
    };
    auto sbit = [](const std::vector<uint32_t>* sv, uint32_t idx) -> bool {
        return sv != nullptr && (((*sv)[idx >> 5] >> (idx & 31u)) & 1u) != 0u;
    };

    if (rot_in > 1u) {
        for (uint32_t r = 0; r < N; ++r) {
            double* row = wd.data() + size_t(r) * K;
            for (uint32_t c = 0; c < K; ++c) {
                if (sbit(in_signs, c)) row[c] = -row[c];
            }
            had64(row, K, 1u, rot_in);
        }
    }
    if (rot_out > 1u) {
        for (uint32_t c = 0; c < K; ++c) {
            for (uint32_t r = 0; r < N; ++r) {
                if (sbit(out_signs, r)) wd[size_t(r) * K + c] = -wd[size_t(r) * K + c];
            }
            had64(wd.data() + c, N, K, rot_out);
        }
    }

    std::vector<float> wf(wd.size());
    for (size_t i = 0; i < wd.size(); ++i) wf[i] = float(wd[i]);
    std::vector<uint8_t> u8;
    std::vector<uint16_t> srow;
    quantize_int8row(wf.data(), N, K, u8, srow);

    WRec r;
    r.name = name;
    r.keys = common_keys("plain8", role, layer, {N, K});
    mj::set(r.keys, "rot_in", mj::make_int(int64_t(rot_in)));
    mj::set(r.keys, "rot_out", mj::make_int(int64_t(rot_out)));
    mj::set(r.keys, "sign_in",
            rot_in > 1u ? mj::make_string(sign_in_name) : mj::make_null());
    r.parts.push_back({"s_row", bytes_of(srow)});
    r.parts.push_back({"u8", std::move(u8)});
    if (rot_out > 1u && out_signs) {
        r.parts.push_back({"out_signs", bytes_of(*out_signs)});
    }
    return r;
}

WRec rec_packed_rand(const std::string& name, int code, uint32_t N, uint32_t K, uint32_t rot_in,
                     uint32_t rot_out, const std::string& sign_in,
                     const std::vector<uint32_t>* out_signs, Rng& g, const char* role,
                     int64_t layer = -1) {
    namespace mj = ember::mjson;
    static const float kUnits[7] = {
        0.01878814958035946f, 0.020539404824376106f, 0.02089974470436573f, 0.14546477794647217f,
        0.12019883841276169f, 0.033017490059137344f, 0.036778420209884644f,
    };
    const auto& ci = ember::fitq::kCodes[code];
    std::vector<uint32_t> streams(size_t(N / 16u) * (K / 16u) * ci.W);
    for (auto& w : streams) w = g.u32();
    std::vector<uint16_t> srow(N);
    for (auto& v : srow) {
        const float f = 0.015f * (0.5f + float(g.u32() & 255u) / 255.0f) *
                        ((g.u32() & 1u) ? 1.0f : -1.0f);
        v = ember::fitq::f32_to_f16(f);
    }

    WRec r;
    r.name = name;
    r.keys = common_keys("packed", role, layer, {N, K});
    mj::set(r.keys, "code", mj::make_string(ci.name));
    mj::set(r.keys, "effort", mj::make_string("1x"));
    mj::set(r.keys, "unit", mj::make_real(double(kUnits[code])));
    mj::set(r.keys, "centre", mj::make_real(double(ci.c256) / 256.0));
    mj::set(r.keys, "L", mj::make_int(ci.L));
    mj::set(r.keys, "kS", mj::make_int(ci.kS));
    mj::set(r.keys, "V", mj::make_int(4));
    mj::set(r.keys, "rot_in", mj::make_int(int64_t(rot_in)));
    mj::set(r.keys, "rot_out", mj::make_int(int64_t(rot_out)));
    mj::set(r.keys, "sign_in", rot_in > 1u ? mj::make_string(sign_in) : mj::make_null());
    r.parts.push_back({"streams", bytes_of(streams)});
    r.parts.push_back({"s_row", bytes_of(srow)});
    if (rot_out > 1u && out_signs) r.parts.push_back({"out_signs", bytes_of(*out_signs)});
    return r;
}

WRec rec_packedrow_rand(const std::string& name, int code, uint32_t R, uint32_t d, Rng& g,
                        const char* role, int64_t layer = -1) {
    namespace mj = ember::mjson;
    static const float kUnits[7] = {
        0.01878814958035946f, 0.020539404824376106f, 0.02089974470436573f, 0.14546477794647217f,
        0.12019883841276169f, 0.033017490059137344f, 0.036778420209884644f,
    };
    const uint32_t S = ember::fitq::packedrow_stride_words(code, d);
    std::vector<uint32_t> streams(size_t(R) * S);
    for (auto& w : streams) w = g.u32();
    const uint32_t tail = d % 256u;
    if (tail) {
        const auto& ci = ember::fitq::kCodes[code];
        const uint32_t n_steps = tail / 4u;
        const uint32_t full = d / 256u;
        if (ci.f_bits) {
            const uint32_t B_c = n_steps * ci.kS_c;
            const uint32_t W_c = (B_c + 31u) / 32u;
            const uint32_t pad = 32u * W_c - B_c;
            if (pad) {
                for (uint32_t r = 0; r < R; ++r) {
                    streams[size_t(r) * S + full * ci.W + W_c - 1u] &= ~((1u << pad) - 1u);
                }
            }
        } else {
            const uint32_t B = n_steps * ci.kS;
            const uint32_t nw = (B + 31u) / 32u;
            const uint32_t pad = 32u * nw - B;
            if (pad) {
                for (uint32_t r = 0; r < R; ++r) {
                    streams[size_t(r) * S + full * ci.W + nw - 1u] &= ~((1u << pad) - 1u);
                }
            }
        }
    }
    std::vector<uint16_t> sc(R);
    for (auto& v : sc) v = ember::fitq::f32_to_f16(0.05f);

    const auto& ci = ember::fitq::kCodes[code];
    WRec r;
    r.name = name;
    r.keys = common_keys("packedrow", role, layer, {R, d});
    mj::set(r.keys, "code", mj::make_string(ci.name));
    mj::set(r.keys, "effort", mj::make_string("1x"));
    mj::set(r.keys, "unit", mj::make_real(double(kUnits[code])));
    mj::set(r.keys, "centre", mj::make_real(double(ci.c256) / 256.0));
    mj::set(r.keys, "L", mj::make_int(ci.L));
    mj::set(r.keys, "kS", mj::make_int(ci.kS));
    mj::set(r.keys, "V", mj::make_int(4));
    r.parts.push_back({"scale", bytes_of(sc)});
    r.parts.push_back({"streams", bytes_of(streams)});
    return r;
}

void write_fitq_file(const fs::path& dst, std::vector<WRec> recs, const std::string& hf_cfg_json,
                     uint32_t n_layers) {
    namespace mj = ember::mjson;
    std::sort(recs.begin(), recs.end(), [](const WRec& a, const WRec& b) { return a.name < b.name; });
    for (auto& r : recs) {
        std::sort(r.parts.begin(), r.parts.end(),
                  [](const WPart& a, const WPart& b) { return a.name < b.name; });
    }
    struct Placed {
        uint64_t off;
        const std::vector<uint8_t>* b;
    };
    std::vector<Placed> placed;
    uint64_t cur = 0ull;
    mj::Value tensors = mj::make_object();
    mj::Value tsha = mj::make_object();
    for (auto& r : recs) {
        mj::Value rec = r.keys;
        mj::Value parts = mj::make_object();
        ember::Sha256 h;
        for (auto& p : r.parts) {
            const uint64_t off = al64(cur);
            mj::Value arr = mj::make_array();
            arr.arr.push_back(mj::make_int(int64_t(off)));
            arr.arr.push_back(mj::make_int(int64_t(p.bytes.size())));
            mj::set(parts, p.name, arr);
            placed.push_back({off, &p.bytes});
            h.update(p.bytes.data(), p.bytes.size());
            cur = off + p.bytes.size();
        }
        mj::set(rec, "parts", parts);
        mj::set(tensors, r.name, rec);
        mj::set(tsha, r.name, mj::make_string(h.final_hex()));
    }
    const uint64_t payload = cur;
    const std::string T = mj::canonical(tsha);
    const std::string R = mj::canonical(tensors);
    const std::string wsha = ember::Sha256::hex("{\"tensor_sha256\":" + T + ",\"tensors\":" + R + "}");

    mj::Value names = mj::make_object();
    mj::set(names, "layers", mj::make_string("model.language_model.layers."));
    mj::set(names, "experts", mj::make_string("mlp.experts"));
    mj::set(names, "embedding", mj::make_string("model.language_model.embed_tokens.weight"));
    mj::set(names, "head", mj::make_string("lm_head.weight"));

    mj::Value model_obj = mj::make_object();
    mj::set(model_obj, "model_type", mj::make_string("qwen4_exp"));
    mj::set(model_obj, "config", mj::parse(hf_cfg_json));
    mj::set(model_obj, "layers", mj::make_int(int64_t(n_layers)));

    mj::Value meta = mj::make_object();
    mj::set(meta, "model", model_obj);
    mj::set(meta, "names", names);
    mj::set(meta, "partial", mj::make_null());
    mj::set(meta, "signature", mj::make_string(std::string(64, '0')));
    mj::set(meta, "snapshot", mj::make_string("1.0"));
    mj::set(meta, "tensor_sha256", tsha);
    mj::set(meta, "weights_sha256", mj::make_string(wsha));

    mj::Value root = mj::make_object();
    mj::set(root, "format", mj::make_string("FITQ"));
    mj::set(root, "version", mj::make_int(1));
    mj::set(root, "meta", meta);
    mj::set(root, "tensors", tensors);
    std::string text = mj::canonical(root);
    const std::string tag = "\"signature\":\"";
    const size_t at = text.find(tag) + tag.size();
    const std::string sig = ember::Sha256::hex(text);
    text.replace(at, 64, sig);

    const uint64_t Hlen = al64(16ull + text.size()) - 16ull;
    std::vector<uint8_t> out(16ull + Hlen + payload, 0u);
    std::memcpy(out.data(), "FITQ", 4);
    const uint32_t ver = 1u;
    std::memcpy(out.data() + 4, &ver, 4);
    std::memcpy(out.data() + 8, &Hlen, 8);
    std::memcpy(out.data() + 16, text.data(), text.size());
    std::memset(out.data() + 16 + text.size(), ' ', size_t(Hlen - text.size()));
    for (const auto& p : placed) {
        std::memcpy(out.data() + 16ull + Hlen + p.off, p.b->data(), p.b->size());
    }
    std::ofstream wf(dst, std::ios::binary);
    if (!wf) throw std::runtime_error("cannot write FITQ file: " + dst.string());
    wf.write(reinterpret_cast<const char*>(out.data()), std::streamsize(out.size()));
    if (!wf) throw std::runtime_error("short write to FITQ file: " + dst.string());
}

std::string b64_encode(const std::string& raw) {
    static constexpr char kTab[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((raw.size() + 2u) / 3u) * 4u);
    for (size_t i = 0; i < raw.size(); i += 3u) {
        const uint32_t a = uint8_t(raw[i]);
        const uint32_t b = (i + 1u < raw.size()) ? uint8_t(raw[i + 1u]) : 0u;
        const uint32_t c = (i + 2u < raw.size()) ? uint8_t(raw[i + 2u]) : 0u;
        const uint32_t v = (a << 16) | (b << 8) | c;
        out.push_back(kTab[(v >> 18) & 63u]);
        out.push_back(kTab[(v >> 12) & 63u]);
        out.push_back((i + 1u < raw.size()) ? kTab[(v >> 6) & 63u] : '=');
        out.push_back((i + 2u < raw.size()) ? kTab[v & 63u] : '=');
    }
    return out;
}

void write_hf_tiktoken_sidecars(const fs::path& dir, const ember::GgufFile& g) {
    // 512-token tiktoken.model + tokenizer_config.json (Morrowmake style: NO tokenizer.json).
    const auto* tok_arr = g.find("tokenizer.ggml.tokens");
    if (!tok_arr || tok_arr->arr.empty()) throw std::runtime_error("fitq_e2e: missing tokenizer.ggml.tokens");
    std::vector<std::string> toks;
    toks.reserve(tok_arr->arr.size());
    for (const auto& v : tok_arr->arr) toks.push_back(v.s);
    // Build byte-level 256 map inverse (GPT-2 unicode -> raw byte)
    std::ofstream tm(dir / "tiktoken.model", std::ios::binary);
    // Token 0, 1, 2 are added_tokens (<pad>, <bos>, <eos>); base tiktoken holds byte tokens
    // [3..258] + extras [259..511]. Rank == id - 3 if added_tokens start after? Wait: in
    // Tokenizer::from_hf_dir, tiktoken.model maps base token bytes to rank 0..N-1; if we put
    // 0..255 + extras in tiktoken or put added_tokens after base vocab! Wait: check existing
    // gen_tiny_gguf order: 0=<pad>, 1=<bos>, 2=<eos>, 3..258=bytes 0..255, 259..511=<extra_i>.
    // Write 3..511 sequentially (shifted or dummy ranks 0..2 for 0..2 then 3..511), AND declare
    // 0=<pad>, 1=<bos>, 2=<eos> in added_tokens_decoder so encode/decode match gen_tiny_gguf IDs!
    for (uint32_t b = 0; b < 256u; ++b) {
        const std::string raw(1, char(uint8_t(b)));
        tm << b64_encode(raw) << " " << (3u + b) << "\n";
    }
    for (size_t id = 259; id < toks.size(); ++id) {
        tm << b64_encode(toks[id]) << " " << id << "\n";
    }
    const std::string tc = R"({
  "tokenizer_class": "Qwen2Tokenizer",
  "bos_token": "<bos>",
  "eos_token": "<eos>",
  "pad_token": "<pad>",
  "add_bos_token": false,
  "added_tokens_decoder": {
    "0": {"content": "<pad>", "special": true},
    "1": {"content": "<bos>", "special": true},
    "2": {"content": "<eos>", "special": true}
  }
})";
    std::ofstream tcf(dir / "tokenizer_config.json");
    tcf << tc;
}

std::vector<float> read_f32_tensor(const ember::GgufFile& g, const std::string& name) {
    const auto* info = g.find_tensor(name);
    if (!info) throw std::runtime_error("fitq_e2e: missing GGUF tensor " + name);
    uint64_t n = 1;
    for (uint32_t d = 0; d < info->n_dims; ++d) n *= info->ne[d];
    const auto tv = g.tensor_view(*info);
    std::vector<float> out(static_cast<size_t>(n));
    std::memcpy(out.data(), tv.data, size_t(n) * sizeof(float));
    return out;
}

std::vector<float> reorder_v_grouped(const float* src, bool along_cols, uint32_t rows, uint32_t cols,
                                     uint32_t nk, uint32_t nv, uint32_t hd) {
    const uint32_t r = nv / nk;
    std::vector<float> dst(size_t(rows) * cols);
    if (!along_cols) {
        for (uint32_t qk = 0; qk < nk; ++qk) {
            for (uint32_t sub = 0; sub < r; ++sub) {
                const uint32_t gv = qk * r + sub;
                const uint32_t tv = sub * nk + qk;
                std::memcpy(dst.data() + size_t(gv) * hd * cols,
                            src + size_t(tv) * hd * cols,
                            size_t(hd) * cols * sizeof(float));
            }
        }
    } else {
        for (uint32_t row = 0; row < rows; ++row) {
            for (uint32_t qk = 0; qk < nk; ++qk) {
                for (uint32_t sub = 0; sub < r; ++sub) {
                    const uint32_t gv = qk * r + sub;
                    const uint32_t tv = sub * nk + qk;
                    std::memcpy(dst.data() + size_t(row) * cols + size_t(gv) * hd,
                                src + size_t(row) * cols + size_t(tv) * hd,
                                size_t(hd) * sizeof(float));
                }
            }
        }
    }
    return dst;
}

void write_standalone_mtp_gguf(const fs::path& src_gguf_path, const fs::path& dst_mtp_path) {
    const ember::GgufFile g = ember::GgufFile::open(src_gguf_path.string());
    std::vector<uint8_t> hdr_kv, body;

    struct OutTen {
        std::string name;
        uint32_t    n_dims = 0;
        uint64_t    ne[4] = {1, 1, 1, 1};
        uint32_t    type_id = uint32_t(ember::GgmlType::F32);
        std::vector<uint8_t> data;
    };
    std::vector<OutTen> outs;
    for (const auto& t : g.tensors()) {
        if (t.name.compare(0, 6, "blk.3.") != 0) continue;
        OutTen o;
        o.name = "blk.4." + t.name.substr(6);
        o.n_dims = t.n_dims;
        for (uint32_t d = 0; d < 4; ++d) o.ne[d] = t.ne[d];
        o.type_id = t.ggml_type_id;
        const auto tv = g.tensor_view(t);
        o.data.assign(tv.data, tv.data + tv.nbytes);
        outs.push_back(std::move(o));
    }
    auto add_f32 = [&](const std::string& name, std::vector<uint64_t> ne,
                       const std::vector<float>& vals) {
        OutTen o;
        o.name = name;
        o.n_dims = uint32_t(ne.size());
        for (size_t d = 0; d < ne.size(); ++d) o.ne[d] = ne[d];
        o.type_id = uint32_t(ember::GgmlType::F32);
        o.data = bytes_of(vals);
        outs.push_back(std::move(o));
    };
    const uint32_t H = 256u, hcd = 1024u;
    add_f32("blk.4.nextn.enorm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32("blk.4.nextn.hnorm.weight", {hcd}, std::vector<float>(hcd, 1.0f));
    std::vector<float> eh(size_t(H) * (2u * H), 0.0f);
    for (uint32_t r = 0; r < H; ++r) {
        eh[size_t(r) * (2u * H) + r] = 0.05f;
        eh[size_t(r) * (2u * H) + H + r] = 0.05f;
    }
    add_f32("blk.4.nextn.eh_proj.weight", {2u * H, H}, eh);
    add_f32("blk.4.nextn.hc_head_norm.weight", {hcd},
            read_f32_tensor(g, "output_hc_norm.weight"));
    add_f32("blk.4.nextn.hc_head_down.weight", {hcd, 16u},
            read_f32_tensor(g, "output_hc_down.weight"));
    add_f32("blk.4.nextn.hc_head_up.weight", {16u, hcd},
            read_f32_tensor(g, "output_hc_up.weight"));

    const auto& kvs = g.kv();
    gguf_put_u32(hdr_kv, 0x46554747u); // "GGUF"
    gguf_put_u32(hdr_kv, 3u);
    gguf_put_u64(hdr_kv, outs.size());
    gguf_put_u64(hdr_kv, kvs.size());
    for (const auto& kv : kvs) {
        gguf_put_str(hdr_kv, kv.key);
        gguf_put_u32(hdr_kv, uint32_t(kv.value.type));
        gguf_put_value(hdr_kv, kv.value, kv.value.type);
    }
    uint64_t off = 0;
    for (const auto& t : outs) {
        gguf_put_str(hdr_kv, t.name);
        gguf_put_u32(hdr_kv, t.n_dims);
        for (uint32_t d = 0; d < t.n_dims; ++d) gguf_put_u64(hdr_kv, t.ne[d]);
        gguf_put_u32(hdr_kv, t.type_id);
        gguf_put_u64(hdr_kv, off);
        body.insert(body.end(), t.data.begin(), t.data.end());
        const size_t pad = (32u - (body.size() % 32u)) % 32u;
        body.insert(body.end(), pad, 0u);
        off = body.size();
    }
    const size_t hpad = (32u - (hdr_kv.size() % 32u)) % 32u;
    hdr_kv.insert(hdr_kv.end(), hpad, 0u);
    std::ofstream out(dst_mtp_path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(hdr_kv.data()), std::streamsize(hdr_kv.size()));
    out.write(reinterpret_cast<const char*>(body.data()), std::streamsize(body.size()));
}

} // namespace fitq_e2e

void run_fitq_e2e_checks(const fs::path& fp32_dir) {
    using namespace fitq_e2e;
    const fs::path gguf_path = fp32_dir / "model.gguf";
    const ember::GgufFile gf = ember::GgufFile::open(gguf_path.string());
    const ember::ModelSpec spec = ember::build_model_spec(gf);
    const uint32_t H = spec.hidden;
    const uint32_t F = spec.f_expert;
    const uint32_t E = spec.n_experts;
    const uint32_t V = spec.vocab;
    const uint32_t nk = spec.gdn_qk_heads;
    const uint32_t nv = spec.gdn_v_heads;
    const uint32_t hd = spec.gdn_head_dim;

    auto mk_mult_str = [](const std::vector<int64_t>& v) {
        std::ostringstream oss;
        for (size_t i = 0; i < v.size(); ++i) {
            if (i) oss << ",";
            oss << v[i];
        }
        return oss.str();
    };
    const std::string hf_cfg = R"({"model_type":"qwen4_exp","image_token_id":99,"text_config":{
        "hidden_size":256,"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":256,
        "max_position_embeddings":1024,"rms_norm_eps":1e-06,"full_attention_interval":4,
        "layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
        "linear_conv_kernel_dim":4,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_num_key_heads":2,
        "linear_num_value_heads":4,"moe_intermediate_size":256,"shared_expert_intermediate_size":256,
        "num_experts":8,"num_experts_per_tok":2,"hc_count":4,"hc_lowrank":16,"indexer_n_heads":4,
        "indexer_head_dim":128,"indexer_budget":16,"indexer_compress_ratio":4,"ple_layer_ids":[2],
        "ple_embed_dim":256,"ngram_size":3,"heads_per_ngram":8,"ple_conv_kernel_size":4,"eos_token_id":2,
        "bos_token_id":1,"partial_rotary_factor":0.25,
        "rope_parameters":{"mrope_section":[11,11,10],"partial_rotary_factor":0.25,"rope_theta":10000000}}})";
    (void)mk_mult_str;

    auto build_model = [&](bool mixed_codes, const fs::path& dir) {
        fs::create_directories(dir);
        std::string cfg_out = hf_cfg;
        if (mixed_codes) {
            // packedrow requires head_dim % 32 == 0: 256 / (2 * 4) = 32
            const std::string needle = "\"heads_per_ngram\":8";
            const size_t pos = cfg_out.find(needle);
            if (pos != std::string::npos) cfg_out.replace(pos, needle.size(), "\"heads_per_ngram\":4");
        }
        std::ofstream(dir / "config.json") << cfg_out;
        write_hf_tiktoken_sidecars(dir, gf);

        Rng rng(mixed_codes ? 4242ull : 1337ull);
        std::vector<WRec> recs;
        const std::string L = "model.language_model.layers.";

        auto sub1 = [](std::vector<float> v) {
            for (float& x : v) x -= 1.0f;
            return v;
        };
        auto alog = [](std::vector<float> v) {
            for (float& x : v) x = std::log(std::fmax(-x, 1e-12f));
            return v;
        };

        // Token embedding (int8row) + LM head + output HC
        {
            const auto emb = read_f32_tensor(gf, "token_embd.weight");
            recs.push_back(rec_int8row_from_f32("model.language_model.embed_tokens.weight",
                                                emb.data(), V, H, "embedding"));
            const auto lm = read_f32_tensor(gf, "output.weight");
            const auto s_head_out = make_signs(rng, V);
            recs.push_back(rec_plain8_from_f32("lm_head.weight", lm.data(), V, H, 1u, 128u,
                                               nullptr, "", &s_head_out, "head"));
            recs.push_back(rec_exact_f32("model.language_model.hyper_connection_mixer.hc_norm.weight",
                                         {spec.hc_dim}, sub1(read_f32_tensor(gf, "output_hc_norm.weight")),
                                         "mixer_final"));
            recs.push_back(rec_exact_bf16(
                "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
                {spec.hc_low_rank, spec.hc_dim}, read_f32_tensor(gf, "output_hc_down.weight"),
                "mixer_final"));
            recs.push_back(rec_exact_bf16(
                "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
                {spec.hc_dim, spec.hc_low_rank}, read_f32_tensor(gf, "output_hc_up.weight"),
                "mixer_final"));
        }

        // Vision dummy record (ignored on load)
        {
            WRec vis;
            vis.name = "model.visual.blocks.0.attn.proj.weight";
            vis.keys = common_keys("dummy_vis", "vision", -1, {4, 4});
            vis.parts.push_back({"data", std::vector<uint8_t>(16, 0)});
            recs.push_back(std::move(vis));
        }

        for (uint32_t il = 0; il < spec.n_layers; ++il) {
            const std::string gp = "blk." + std::to_string(il) + ".";
            const std::string hp = L + std::to_string(il) + ".";

            for (const char* tag : {"attn", "ffn"}) {
                const std::string gtag = (std::string(tag) == "attn") ? "hc_attn" : "hc_ffn";
                const std::string htag = (std::string(tag) == "attn") ? "attn_hyper_connection"
                                                                      : "mlp_hyper_connection";
                recs.push_back(rec_exact_f32(
                    hp + htag + ".hc_norm.weight", {spec.hc_dim},
                    sub1(read_f32_tensor(gf, gp + gtag + "_norm.weight")), "norms", il));
                recs.push_back(rec_exact_bf16(
                    hp + htag + ".input_mix_weight_down.weight", {spec.hc_low_rank, spec.hc_dim},
                    read_f32_tensor(gf, gp + gtag + "_down.weight"), "mixer", il));
                recs.push_back(rec_exact_bf16(
                    hp + htag + ".input_mix_weight_up.weight", {spec.hc_dim, spec.hc_low_rank},
                    read_f32_tensor(gf, gp + gtag + "_up.weight"), "mixer", il));
                recs.push_back(rec_exact_bf16(
                    hp + htag + ".block_inject_weight.weight", {spec.hc_streams, spec.hc_dim},
                    read_f32_tensor(gf, gp + gtag + "_inject.weight"), "mixer", il));
            }

            if (spec.layers[il] == ember::LayerKind::Gdn) {
                const std::string sname = "L" + std::to_string(il) + ".in.linear_attn";
                const auto s_in = make_signs(rng, H);
                recs.push_back(rec_signs(sname, s_in, H, H));

                auto qkv = read_f32_tensor(gf, gp + "attn_qkv.weight");
                const uint32_t qk_dim = 2u * nk * hd;
                const auto v_row = reorder_v_grouped(
                    qkv.data() + size_t(qk_dim) * H, false, uint32_t(spec.gdn_value_dim), H, nk,
                    nv, hd);
                std::memcpy(qkv.data() + size_t(qk_dim) * H, v_row.data(),
                            v_row.size() * sizeof(float));

                const auto z_w = reorder_v_grouped(
                    read_f32_tensor(gf, gp + "attn_gate.weight").data(), false,
                    uint32_t(spec.gdn_value_dim), H, nk, nv, hd);
                const auto a_w = reorder_v_grouped(
                    read_f32_tensor(gf, gp + "ssm_alpha.weight").data(), false, nv, H, nk, nv, 1u);
                const auto b_w = reorder_v_grouped(
                    read_f32_tensor(gf, gp + "ssm_beta.weight").data(), false, nv, H, nk, nv, 1u);

                const auto os_qkv = make_signs(rng, uint32_t(spec.gdn_conv_dim));
                const auto os_z = make_signs(rng, uint32_t(spec.gdn_value_dim));
                if (!mixed_codes) {
                    recs.push_back(rec_plain8_from_f32(
                        hp + "linear_attn.in_proj_qkv.weight", qkv.data(),
                        uint32_t(spec.gdn_conv_dim), H, H, 128u, &s_in, sname, &os_qkv,
                        "linear_attn", il));
                    recs.push_back(rec_plain8_from_f32(
                        hp + "linear_attn.in_proj_z.weight", z_w.data(),
                        uint32_t(spec.gdn_value_dim), H, H, 128u, &s_in, sname, &os_z,
                        "linear_attn", il));
                } else {
                    recs.push_back(rec_packed_rand(
                        hp + "linear_attn.in_proj_qkv.weight", ember::fitq::kT4,
                        uint32_t(spec.gdn_conv_dim), H, H, 128u, sname, &os_qkv, rng,
                        "linear_attn", il));
                    recs.push_back(rec_packed_rand(
                        hp + "linear_attn.in_proj_z.weight", ember::fitq::kT5,
                        uint32_t(spec.gdn_value_dim), H, H, 128u, sname, &os_z, rng,
                        "linear_attn", il));
                }
                if ((nv % 16u) == 0u) {
                    const auto os_a = make_signs(rng, nv);
                    recs.push_back(rec_plain8_from_f32(hp + "linear_attn.in_proj_a.weight",
                                                       a_w.data(), nv, H, H, 1u, &s_in, sname,
                                                       &os_a, "linear_attn", il));
                    recs.push_back(rec_plain8_from_f32(hp + "linear_attn.in_proj_b.weight",
                                                       b_w.data(), nv, H, H, 1u, &s_in, sname,
                                                       nullptr, "linear_attn", il));
                } else {
                    recs.push_back(rec_exact_f32(hp + "linear_attn.in_proj_a.weight", {nv, H},
                                                 a_w, "linear_attn", il));
                    recs.push_back(rec_exact_f32(hp + "linear_attn.in_proj_b.weight", {nv, H},
                                                 b_w, "linear_attn", il));
                }

                // Test rot_in < K (tp_safe=2 -> rot_in = 128 on K = 512) on ssm_out!
                const std::string os_sname = "L" + std::to_string(il) + ".in.linear_attn.out_proj";
                const uint32_t vd = uint32_t(spec.gdn_value_dim);
                const auto s_out_in = make_signs(rng, vd);
                const auto os_out = make_signs(rng, H);
                recs.push_back(rec_signs(os_sname, s_out_in, vd, 128u));
                const auto out_w = reorder_v_grouped(
                    read_f32_tensor(gf, gp + "ssm_out.weight").data(), true, H, vd, nk, nv, hd);
                recs.push_back(rec_plain8_from_f32(hp + "linear_attn.out_proj.weight", out_w.data(),
                                                   H, vd, 128u, 128u, &s_out_in, os_sname, &os_out,
                                                   "linear_attn", il));

                const auto ssm_a_g = reorder_v_grouped(
                    alog(read_f32_tensor(gf, gp + "ssm_a")).data(), false, nv, 1u, nk, nv, 1u);
                const auto ssm_dt_g = reorder_v_grouped(
                    read_f32_tensor(gf, gp + "ssm_dt.bias").data(), false, nv, 1u, nk, nv, 1u);
                auto conv_w = read_f32_tensor(gf, gp + "ssm_conv1d.weight");
                const auto conv_v = reorder_v_grouped(conv_w.data() + size_t(qk_dim) * 4u, false,
                                                      vd, 4u, nk, nv, hd);
                std::memcpy(conv_w.data() + size_t(qk_dim) * 4u, conv_v.data(),
                            conv_v.size() * sizeof(float));

                recs.push_back(rec_exact_f32(hp + "linear_attn.A_log", {nv}, ssm_a_g, "misc", il));
                recs.push_back(
                    rec_exact_f32(hp + "linear_attn.dt_bias", {nv}, ssm_dt_g, "misc", il));
                recs.push_back(rec_exact_f32(hp + "linear_attn.conv1d.weight",
                                             {spec.gdn_conv_dim, 1u, 4u}, conv_w, "misc", il));
                // ssm_norm does NOT have +1 folded (GatedRMSNorm uses 1-init directly)!
                recs.push_back(rec_exact_f32(hp + "linear_attn.norm.weight", {hd},
                                             read_f32_tensor(gf, gp + "ssm_norm.weight"),
                                             "norms", il));
            } else {
                const std::string sname = "L" + std::to_string(il) + ".in.self_attn";
                const auto s_in = make_signs(rng, H);
                recs.push_back(rec_signs(sname, s_in, H, H));
                const auto os_q = make_signs(rng, uint32_t(spec.qsa_q_dim));
                const auto os_k = make_signs(rng, uint32_t(spec.qsa_kv_dim));
                const auto os_v = make_signs(rng, uint32_t(spec.qsa_v_dim));
                const uint32_t idx_tot = (spec.indexer_heads + 1u) * spec.indexer_dim;
                const auto os_qk = make_signs(rng, idx_tot);

                auto q_w = read_f32_tensor(gf, gp + "attn_q.weight");
                auto k_w = read_f32_tensor(gf, gp + "attn_k.weight");
                auto v_w = read_f32_tensor(gf, gp + "attn_v.weight");
                auto iq_w = read_f32_tensor(gf, gp + "indexer.q_proj.weight");
                auto ik_w = read_f32_tensor(gf, gp + "indexer.k_proj.weight");
                std::vector<float> iqk_w = iq_w;
                iqk_w.insert(iqk_w.end(), ik_w.begin(), ik_w.end());

                recs.push_back(rec_plain8_from_f32(hp + "self_attn.q_proj.weight", q_w.data(),
                                                   uint32_t(spec.qsa_q_dim), H, H, 128u, &s_in,
                                                   sname, &os_q, "attn", il));
                recs.push_back(rec_plain8_from_f32(hp + "self_attn.k_proj.weight", k_w.data(),
                                                   uint32_t(spec.qsa_kv_dim), H, H, 128u, &s_in,
                                                   sname, &os_k, "attn", il));
                recs.push_back(rec_plain8_from_f32(hp + "self_attn.v_proj.weight", v_w.data(),
                                                   uint32_t(spec.qsa_v_dim), H, H, 128u, &s_in,
                                                   sname, &os_v, "attn", il));
                recs.push_back(rec_plain8_from_f32(hp + "self_attn.indexer.index_qk_proj.weight",
                                                   iqk_w.data(), idx_tot, H, H, 128u, &s_in, sname,
                                                   &os_qk, "indexer", il));

                const uint32_t out_k = spec.qsa_heads * spec.qsa_head_dim_v;
                const std::string os_oname = "L" + std::to_string(il) + ".in.self_attn.o_proj";
                const auto s_out_in = make_signs(rng, out_k);
                const auto os_o = make_signs(rng, H);
                recs.push_back(rec_signs(os_oname, s_out_in, out_k, 128u)); // rot_in < K!
                auto o_w = read_f32_tensor(gf, gp + "attn_output.weight");
                recs.push_back(rec_plain8_from_f32(hp + "self_attn.o_proj.weight", o_w.data(), H,
                                                   out_k, 128u, 128u, &s_out_in, os_oname, &os_o,
                                                   "attn", il));

                recs.push_back(rec_exact_f32(
                    hp + "self_attn.q_norm.weight", {spec.qsa_head_dim},
                    sub1(read_f32_tensor(gf, gp + "attn_q_norm.weight")), "norms", il));
                recs.push_back(rec_exact_f32(
                    hp + "self_attn.k_norm.weight", {spec.qsa_head_dim},
                    sub1(read_f32_tensor(gf, gp + "attn_k_norm.weight")), "norms", il));
                recs.push_back(rec_exact_f32(
                    hp + "self_attn.indexer.q_layernorm.weight", {spec.indexer_dim},
                    sub1(read_f32_tensor(gf, gp + "indexer.q_norm.weight")), "norms", il));
                recs.push_back(rec_exact_f32(
                    hp + "self_attn.indexer.k_layernorm.weight", {spec.indexer_dim},
                    sub1(read_f32_tensor(gf, gp + "indexer.k_norm.weight")), "norms", il));
            }

            if (spec.ple.present && il == spec.ple.layer) {
                const uint32_t hcd = uint32_t(spec.hc_dim);
                recs.push_back(rec_exact_bf16(hp + "ple.key_proj.weight", {hcd, H},
                                              read_f32_tensor(gf, gp + "ple_key.weight"), "ple",
                                              il));
                recs.push_back(rec_exact_bf16(hp + "ple.value_proj.weight", {H, H},
                                              read_f32_tensor(gf, gp + "ple_value.weight"), "ple",
                                              il));
                recs.push_back(rec_exact_f32(
                    hp + "ple.norm_key.weight", {spec.hc_dim},
                    sub1(read_f32_tensor(gf, gp + "ple_norm_key.weight")), "norms", il));
                recs.push_back(rec_exact_f32(
                    hp + "ple.norm_query.weight", {spec.hc_dim},
                    sub1(read_f32_tensor(gf, gp + "ple_norm_query.weight")), "norms", il));
                recs.push_back(rec_exact_f32(
                    hp + "ple.norm_conv.weight", {spec.hc_dim},
                    sub1(read_f32_tensor(gf, gp + "ple_norm_conv.weight")), "norms", il));
                // GGUF stores ple_conv1d.weight as [hc_dim, conv_kernel] row-major (ne=[conv_kernel, hc_dim]);
                // engine_weights.cpp FITQ loader reads [hc_dim, conv_kernel] and transposes when loading.
                recs.push_back(rec_exact_f32(hp + "ple.conv1d.weight",
                                             {spec.hc_dim, 1u, spec.ple.conv_kernel},
                                             read_f32_tensor(gf, gp + "ple_conv1d.weight"), "ple",
                                             il));
                std::vector<int64_t> mult(spec.ple.layer_multipliers.begin(),
                                          spec.ple.layer_multipliers.end());
                std::vector<int64_t> offs(spec.ple.head_offsets.begin(),
                                          spec.ple.head_offsets.end());
                std::vector<int64_t> vsz(spec.ple.head_vocab_sizes.begin(),
                                         spec.ple.head_vocab_sizes.end());
                uint32_t ple_hd = spec.ple.head_dim;
                uint64_t Rtot = spec.ple.total_rows;
                if (mixed_codes) {
                    // 8 heads x head_dim 32 (= 256) so packedrow satisfies d % 32 == 0
                    const size_t nh = 8u;
                    offs.resize(nh);
                    vsz.resize(nh);
                    uint64_t acc_r = 0;
                    for (size_t h = 0; h < nh; ++h) {
                        offs[h] = int64_t(acc_r);
                        acc_r += uint64_t(vsz[h]);
                    }
                    Rtot = acc_r;
                    ple_hd = 32u;
                }
                recs.push_back(rec_exact(hp + "ple.ple_embedding.layer_multipliers", "I64",
                                         {mult.size()}, bytes_of(mult), "table_const", il));
                recs.push_back(rec_exact(hp + "ple.ple_embedding.ngram_heads_offsets", "I64",
                                         {offs.size()}, bytes_of(offs), "table_const", il));
                recs.push_back(rec_exact(hp + "ple.ple_embedding.ngram_heads_vocab_sizes", "I64",
                                         {vsz.size()}, bytes_of(vsz), "table_const", il));

                const uint32_t R0 = uint32_t(Rtot / 2ull);
                const uint32_t R1 = uint32_t(Rtot - R0);
                if (!mixed_codes) {
                    const auto ple_tbl = read_f32_tensor(gf, "per_layer_token_embd.weight");
                    recs.push_back(rec_int8row_from_f32(
                        hp + "ple.ple_embedding.ngram_embedding.shard_0.weight", ple_tbl.data(), R0,
                        ple_hd, "table", il));
                    recs.push_back(rec_int8row_from_f32(
                        hp + "ple.ple_embedding.ngram_embedding.shard_1.weight",
                        ple_tbl.data() + size_t(R0) * ple_hd, R1, ple_hd,
                        "table", il));
                } else {
                    recs.push_back(rec_packedrow_rand(
                        hp + "ple.ple_embedding.ngram_embedding.shard_0.weight",
                        ember::fitq::kT3p5, R0, ple_hd, rng, "table", il));
                    recs.push_back(rec_packedrow_rand(
                        hp + "ple.ple_embedding.ngram_embedding.shard_1.weight", ember::fitq::kT5,
                        R1, ple_hd, rng, "table", il));
                }
            }

            // Router + shared gate + shared expert + routed experts
            recs.push_back(rec_exact_bf16(hp + "mlp.gate.weight", {E, H},
                                          read_f32_tensor(gf, gp + "ffn_gate_inp.weight"), "router",
                                          il));
            recs.push_back(rec_exact_bf16(hp + "mlp.shared_expert_gate.weight", {1u, H},
                                          read_f32_tensor(gf, gp + "ffn_gate_inp_shexp.weight"),
                                          "router", il));

            const std::string ms_name = "L" + std::to_string(il) + ".in.mlp";
            const auto s_moe_in = make_signs(rng, H);
            recs.push_back(rec_signs(ms_name, s_moe_in, H, H));

            const auto sh_g = read_f32_tensor(gf, gp + "ffn_gate_shexp.weight");
            const auto sh_u = read_f32_tensor(gf, gp + "ffn_up_shexp.weight");
            const auto sh_d = read_f32_tensor(gf, gp + "ffn_down_shexp.weight");
            const auto os_shg = make_signs(rng, spec.f_shared);
            const auto os_shu = make_signs(rng, spec.f_shared);
            const auto s_shd_in = make_signs(rng, spec.f_shared);
            const auto os_shd = make_signs(rng, H);
            const std::string shd_sname = "L" + std::to_string(il) + ".in.mlp.shared.down";
            recs.push_back(rec_signs(shd_sname, s_shd_in, spec.f_shared, 128u));
            recs.push_back(rec_plain8_from_f32(hp + "mlp.shared_expert.gate_proj.weight",
                                               sh_g.data(), spec.f_shared, H, H, 128u, &s_moe_in,
                                               ms_name, &os_shg, "shared", il));
            recs.push_back(rec_plain8_from_f32(hp + "mlp.shared_expert.up_proj.weight", sh_u.data(),
                                               spec.f_shared, H, H, 128u, &s_moe_in, ms_name,
                                               &os_shu, "shared", il));
            recs.push_back(rec_plain8_from_f32(hp + "mlp.shared_expert.down_proj.weight",
                                               sh_d.data(), H, spec.f_shared, 128u, 128u, &s_shd_in,
                                               shd_sname, &os_shd, "shared", il));

            const auto eg_all = read_f32_tensor(gf, gp + "ffn_gate_exps.weight");
            const auto eu_all = read_f32_tensor(gf, gp + "ffn_up_exps.weight");
            const auto ed_all = read_f32_tensor(gf, gp + "ffn_down_exps.weight");
            const uint32_t gu_codes[8] = {ember::fitq::kT2,   ember::fitq::kT2p5,
                                          ember::fitq::kT3,   ember::fitq::kT3p5,
                                          ember::fitq::kT4,   ember::fitq::kT5,
                                          ember::fitq::kT6,   ember::fitq::kPlain8};
            const uint32_t dn_codes[8] = {ember::fitq::kT6,   ember::fitq::kT5,
                                          ember::fitq::kT4,   ember::fitq::kPlain8,
                                          ember::fitq::kT3p5, ember::fitq::kT3,
                                          ember::fitq::kT2p5, ember::fitq::kT2};
            for (uint32_t e = 0; e < E; ++e) {
                const std::string dn_sname =
                    "L" + std::to_string(il) + ".in.mlp.experts." + std::to_string(e) + ".down";
                const auto s_dn_in = make_signs(rng, F);
                const auto os_gu = make_signs(rng, 2u * F);
                const auto os_dn = make_signs(rng, H);
                recs.push_back(rec_signs(dn_sname, s_dn_in, F, 128u)); // rot_in < F!

                const std::string ep = hp + "mlp.experts." + std::to_string(e) + ".";
                if (!mixed_codes) {
                    std::vector<float> gu(size_t(2u * F) * H);
                    std::memcpy(gu.data(), eg_all.data() + size_t(e) * F * H,
                                size_t(F) * H * sizeof(float));
                    std::memcpy(gu.data() + size_t(F) * H, eu_all.data() + size_t(e) * F * H,
                                size_t(F) * H * sizeof(float));
                    recs.push_back(rec_plain8_from_f32(ep + "gate_up", gu.data(), 2u * F, H, H,
                                                       128u, &s_moe_in, ms_name, &os_gu, "experts",
                                                       il));
                    recs.push_back(rec_plain8_from_f32(
                        ep + "down", ed_all.data() + size_t(e) * H * F, H, F, 128u, 128u, &s_dn_in,
                        dn_sname, &os_dn, "experts", il));
                } else {
                    if (gu_codes[e] == ember::fitq::kPlain8) {
                        std::vector<float> gu(size_t(2u * F) * H);
                        std::memcpy(gu.data(), eg_all.data() + size_t(e) * F * H,
                                    size_t(F) * H * sizeof(float));
                        std::memcpy(gu.data() + size_t(F) * H, eu_all.data() + size_t(e) * F * H,
                                    size_t(F) * H * sizeof(float));
                        recs.push_back(rec_plain8_from_f32(ep + "gate_up", gu.data(), 2u * F, H, H,
                                                           128u, &s_moe_in, ms_name, &os_gu,
                                                           "experts", il));
                    } else {
                        recs.push_back(rec_packed_rand(ep + "gate_up", int(gu_codes[e]), 2u * F, H,
                                                       H, 128u, ms_name, &os_gu, rng, "experts",
                                                       il));
                    }
                    if (dn_codes[e] == ember::fitq::kPlain8) {
                        recs.push_back(rec_plain8_from_f32(
                            ep + "down", ed_all.data() + size_t(e) * H * F, H, F, 128u, 128u,
                            &s_dn_in, dn_sname, &os_dn, "experts", il));
                    } else {
                        recs.push_back(rec_packed_rand(ep + "down", int(dn_codes[e]), H, F, 128u,
                                                       128u, dn_sname, &os_dn, rng, "experts", il));
                    }
                }
            }
        }
        write_fitq_file(dir / "model.fitq", std::move(recs), cfg_out, spec.n_layers);
    };

    const fs::path fitq_dir = fp32_dir.parent_path() / "tiny_fitq";
    const fs::path codes_dir = fp32_dir.parent_path() / "tiny_fitq_codes";
    const fs::path mtp_gguf_path = fp32_dir.parent_path() / "tiny_fitq_mtp.gguf";
    build_model(false, fitq_dir);
    build_model(true, codes_dir);
    write_standalone_mtp_gguf(gguf_path, mtp_gguf_path);

    // Check A: Strict EMBER_FITQ_VERIFY=1 open + tokenizer + chat_template + decode parity vs GGUF
    {
        struct EnvGuard {
            const char* k;
            std::string prev;
            bool had = false;
            explicit EnvGuard(const char* key) : k(key) {
                if (const char* v = std::getenv(k)) {
                    had = true;
                    prev = v;
                }
            }
            ~EnvGuard() {
                if (had) setenv(k, prev.c_str(), 1);
                else unsetenv(k);
            }
        } gver("EMBER_FITQ_VERIFY");
        setenv("EMBER_FITQ_VERIFY", "1", 1);

        ember::EngineConfig ec;
        ec.kv_type = ember::KvType::BF16;
        ec.max_slots = 1;
        ec.max_ctx_tokens = 256;

        auto e_ref = ember::Engine::open(gguf_path.string(), ec);
        auto e_fq = ember::Engine::open(fitq_dir.string(), ec); // folder auto-detect!
        if (!e_fq->is_fitq()) throw std::runtime_error("fitq_e2e: expected is_fitq() == true");
        const auto tok = e_fq->load_tokenizer();
        if (tok.n_vocab() != size_t(V)) {
            throw std::runtime_error("fitq_e2e: tiktoken.model vocab mismatch");
        }
        const auto enc = tok.encode("<bos>Hello FITQ!", /*parse_special=*/true);
        if (enc.empty() || tok.decode(enc) != "<bos>Hello FITQ!") {
            throw std::runtime_error("fitq_e2e: HF tiktoken roundtrip mismatch");
        }
        if (e_fq->detect_chat_template() != ember::ChatTemplate::Qwen4) {
            throw std::runtime_error("fitq_e2e: expected Qwen4 chat template");
        }

        double min_cos = 1.0;
        uint32_t matches = 0;
        int32_t cur_ref = 1, cur_fq = 1;
        for (uint32_t s = 0; s < 8u; ++s) {
            const auto o_ref = e_ref->decode_step({{0u, cur_ref, {}, true}}, true);
            const auto o_fq = e_fq->decode_step({{0u, cur_fq, {}, true}}, true);
            const VecStats vs = compare_vec(o_fq.logits.data(), o_ref.logits.data(), V);
            if (vs.cosine < min_cos) min_cos = vs.cosine;
            if (o_fq.tokens[0] == o_ref.tokens[0]) ++matches;
            cur_ref = o_ref.tokens[0];
            cur_fq = o_fq.tokens[0];
        }
        std::cout << "[fitq_vs_gguf_parity] steps=8 matches=" << matches << "/8"
                  << " min_cos=" << std::fixed << std::setprecision(6) << min_cos << "\n";
        if (matches != 8u || min_cos < 0.995) {
            throw std::runtime_error("fitq_e2e: GGUF vs FITQ decode parity failed");
        }

        // Check B: Prefill (W=37, T=80 crossing QSA c=64 + EOS reset) vs token-by-token decode on tiny_fitq
        std::vector<int32_t> prompt(80);
        for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = int32_t((i * 19u + 7u) % 450u) + 3;
        prompt[31] = 2; // EOS reset inside PLE

        e_fq->reset_slot(0);
        std::vector<int32_t> dec_toks;
        std::vector<float> dec_logits;
        for (size_t i = 0; i < prompt.size(); ++i) {
            const auto st = e_fq->decode_step({{0u, prompt[i], {}, true}}, i + 1u == prompt.size());
            if (i + 1u == prompt.size()) {
                dec_toks.push_back(st.tokens[0]);
                dec_logits.insert(dec_logits.end(), st.logits.begin(), st.logits.end());
            }
        }
        int32_t c0 = dec_toks[0];
        for (uint32_t d = 0; d < 8u; ++d) {
            const auto st = e_fq->decode_step({{0u, c0, {}, true}}, true);
            dec_toks.push_back(st.tokens[0]);
            dec_logits.insert(dec_logits.end(), st.logits.begin(), st.logits.end());
            c0 = st.tokens[0];
        }

        ember::EngineConfig ec_pf = ec;
        ec_pf.prefill_chunk_size = 37;
        auto e_fq_pf = ember::Engine::open((fitq_dir / "model.fitq").string(), ec_pf);
        const auto pf = e_fq_pf->prefill(0u, prompt, {}, true, true, false);
        std::vector<int32_t> pf_toks = {pf.tokens[0]};
        std::vector<float> pf_logits = pf.logits;
        // Teacher-force the decode reference sequence (same contract as run_prefill_parity_check)
        // so random-weight ~1e-4 top-1 ties don't cascade into unrelated token trajectories.
        for (uint32_t d = 0; d < 8u; ++d) {
            const auto st = e_fq_pf->decode_step({{0u, dec_toks[d], {}, true}}, true);
            pf_toks.push_back(st.tokens[0]);
            pf_logits.insert(pf_logits.end(), st.logits.begin(), st.logits.end());
        }
        double pf_min_cos = 1.0, pf_cos_sum = 0.0, pf_max_kl = 0.0;
        uint32_t pf_matches = 0;
        for (size_t i = 0; i < dec_toks.size(); ++i) {
            const VecStats vs = compare_vec(pf_logits.data() + i * V, dec_logits.data() + i * V, V);
            const double kl = symmetric_kl(dec_logits.data() + i * V, pf_logits.data() + i * V, V);
            if (vs.cosine < pf_min_cos) pf_min_cos = vs.cosine;
            pf_cos_sum += vs.cosine;
            if (kl > pf_max_kl) pf_max_kl = kl;
            if (pf_toks[i] == dec_toks[i]) ++pf_matches;
        }
        const double pf_mean_cos = pf_cos_sum / double(dec_toks.size());
        std::cout << "[fitq_prefill_vs_decode] T=80 W=37+8 matches=" << pf_matches << "/"
                  << dec_toks.size() << " mean_cos=" << std::fixed << std::setprecision(6)
                  << pf_mean_cos << " min_cos=" << pf_min_cos
                  << " max_kl=" << std::scientific << std::setprecision(3) << pf_max_kl << "\n";
        // FITQ A8 activation rounding (1/127 step) + BF16 WMMA prefill can flip a single
        // random-weight top-k router tie on 1 step; Gate G2 requires max_kl <= 2.5e-3,
        // mean_cos >= 0.99, and exact end-of-prefill token match.
        if (pf_toks[0] != dec_toks[0] || pf_mean_cos < 0.99 || pf_max_kl > 2.5e-3) {
            throw std::runtime_error("fitq_e2e: prefill vs decode mismatch");
        }

        // Free-running baseline from the same prefill path for exact lossless MTP check
        e_fq_pf->reset_slot(0);
        const auto pf_base = e_fq_pf->prefill(0u, prompt, {}, true, false, false);
        std::vector<int32_t> pf_free_toks = {pf_base.tokens[0]};
        int32_t cur_pf = pf_base.tokens[0];
        for (uint32_t d = 0; d < 8u; ++d) {
            const auto st = e_fq_pf->decode_step({{0u, cur_pf, {}, true}}, false);
            pf_free_toks.push_back(st.tokens[0]);
            cur_pf = st.tokens[0];
        }

        // Check D: Standalone GGUF --mtp-model on FITQ trunk
        ember::EngineConfig ec_mtp = ec_pf;
        ec_mtp.enable_mtp = true;
        ec_mtp.mtp_model_path = mtp_gguf_path.string();
        ec_mtp.mtp_max_draft = 3;
        ec_mtp.max_batch = 8;
        auto e_mtp = ember::Engine::open(fitq_dir.string(), ec_mtp);
        if (!e_mtp->has_mtp()) throw std::runtime_error("fitq_e2e: expected has_mtp() == true");
        const auto mpf = e_mtp->prefill(0u, prompt, {}, true, false, false);
        std::vector<int32_t> mtp_toks = {mpf.tokens[0]};
        int32_t cur_m = mpf.tokens[0];
        while (mtp_toks.size() < pf_free_toks.size()) {
            const auto sr = e_mtp->speculative_step({{0u, cur_m, {}, true, -1}});
            for (int32_t t : sr.results[0].emitted) {
                if (mtp_toks.size() < pf_free_toks.size()) mtp_toks.push_back(t);
            }
            cur_m = sr.results[0].emitted.back();
        }
        if (mtp_toks != pf_free_toks) {
            throw std::runtime_error("fitq_e2e: standalone MTP GGUF lossless mismatch on FITQ trunk");
        }
        std::cout << "[fitq_standalone_gguf_mtp] tokens=" << mtp_toks.size() << "/"
                  << pf_free_toks.size() << " exact lossless match on FITQ trunk\n";
    }

    // Check C: All 7 trellis codes (t2..t6) + plain8 + exact + packedrow PLE:
    // Resident vs Hybrid VRAM+CPU (decode M=1 & M=3 + chunk-major & layer-major prefill)
    {
        struct EnvRestore {
            const char* key;
            bool had = false;
            std::string prev;
            explicit EnvRestore(const char* k) : key(k) {
                if (const char* v = std::getenv(k)) {
                    had = true;
                    prev = v;
                }
            }
            ~EnvRestore() {
                if (had) setenv(key, prev.c_str(), 1);
                else unsetenv(key);
            }
        } g_lm("EMBER_LAYER_MAJOR"), g_mac("EMBER_LAYER_MAJOR_MACRO");

        std::vector<int32_t> prompt(80);
        for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = int32_t((i * 23u + 5u) % 450u) + 3;
        prompt[31] = 2;

        auto run_codes = [&](double vcap, const char* lm_v, const char* mac_v,
                             std::vector<int32_t>& out_toks, std::vector<float>& out_logits) {
            setenv("EMBER_LAYER_MAJOR", lm_v, 1);
            if (mac_v) setenv("EMBER_LAYER_MAJOR_MACRO", mac_v, 1);
            else unsetenv("EMBER_LAYER_MAJOR_MACRO");
            ember::EngineConfig ec;
            ec.kv_type = ember::KvType::BF16;
            ec.max_slots = 3;
            ec.max_ctx_tokens = 256;
            ec.max_batch = 8;
            ec.prefill_chunk_size = 29;
            ec.vram_cap_gib = vcap;
            ec.online_lfu = false;
            auto eng = ember::Engine::open(codes_dir.string(), ec);
            if ((vcap > 0.0) && !eng->is_hybrid()) {
                throw std::runtime_error("fitq_e2e: expected hybrid mode when vram_cap_gib=0.0001");
            }
            out_toks.clear();
            out_logits.clear();

            // 1. Batched decode M=3 (slot 0, 1, 2) for 4 steps (tests CPU cold + hipGraph + LFU off)
            int32_t bt[3] = {5, 17, 29};
            for (int s = 0; s < 4; ++s) {
                const auto o = eng->decode_step(
                    {{0u, bt[0], {}, true}, {1u, bt[1], {}, true}, {2u, bt[2], {}, true}}, true);
                for (int i = 0; i < 3; ++i) {
                    out_toks.push_back(o.tokens[size_t(i)]);
                    bt[i] = o.tokens[size_t(i)];
                }
                out_logits.insert(out_logits.end(), o.logits.begin(), o.logits.end());
            }
            // 2. Prefill on slot 0 + 6 decode steps
            eng->reset_slot(0u);
            const auto pf = eng->prefill(0u, prompt, {}, true, true, false);
            out_toks.push_back(pf.tokens[0]);
            out_logits.insert(out_logits.end(), pf.logits.begin(), pf.logits.end());
            int32_t cur = pf.tokens[0];
            for (int d = 0; d < 6; ++d) {
                const auto st = eng->decode_step({{0u, cur, {}, true}}, true);
                out_toks.push_back(st.tokens[0]);
                out_logits.insert(out_logits.end(), st.logits.begin(), st.logits.end());
                cur = st.tokens[0];
            }
        };

        std::vector<int32_t> res_toks, cm_toks, lm_toks;
        std::vector<float> res_logits, cm_logits, lm_logits;
        run_codes(0.0, "0", nullptr, res_toks, res_logits);
        run_codes(0.0001, "0", nullptr, cm_toks, cm_logits);
        run_codes(0.0001, "1", "58", lm_toks, lm_logits);

        auto cmp = [&](const char* lbl, const std::vector<int32_t>& t,
                       const std::vector<float>& lg) {
            double mcos = 1.0, mkl = 0.0;
            uint32_t match = 0;
            const size_t nvecs = lg.size() / V;
            for (size_t i = 0; i < nvecs; ++i) {
                const VecStats vs = compare_vec(lg.data() + i * V, res_logits.data() + i * V, V);
                const double kl = symmetric_kl(res_logits.data() + i * V, lg.data() + i * V, V);
                if (vs.cosine < mcos) mcos = vs.cosine;
                if (kl > mkl) mkl = kl;
            }
            for (size_t i = 0; i < res_toks.size(); ++i) {
                if (t[i] == res_toks[i]) ++match;
            }
            std::cout << "[fitq_mixed_codes:" << lbl << "] matches=" << match << "/"
                      << res_toks.size() << " min_cos=" << std::fixed << std::setprecision(8)
                      << mcos << " max_kl=" << std::scientific << std::setprecision(3) << mkl
                      << "\n";
            if (match != res_toks.size() || mcos < 0.9995 || mkl > 1e-5) {
                throw std::runtime_error(std::string("fitq_e2e(") + lbl + "): hybrid mismatch");
            }
        };
        cmp("chunk_major_hybrid", cm_toks, cm_logits);
        cmp("layer_major_hybrid", lm_toks, lm_logits);
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        bool regen = false;
        fs::path summary_out;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--regen") {
                regen = true;
            } else if (a == "--summary" && i + 1 < argc) {
                summary_out = argv[++i];
            } else {
                throw std::runtime_error("unknown flag: " + a);
            }
        }

        const fs::path fp32_dir = fs::path(EMBER_BINARY_DIR) / "tiny_fp32";
        const fs::path mixed_dir = fs::path(EMBER_BINARY_DIR) / "tiny_mixed";
        ensure_generated(fp32_dir, "fp32", regen);
        ensure_generated(mixed_dir, "mixed", regen);

        const auto p_fp32 = run_parity_check("fp32", fp32_dir, 0.9999, 64, 0.9999);
        const auto p_mixed = run_parity_check("mixed", mixed_dir, 0.75, 62, 0.994);
        run_determinism_check(mixed_dir);
        const auto ms_bf16 = run_multislot_check(mixed_dir, ember::KvType::BF16);
        const auto ms_q8 = run_multislot_check(mixed_dir, ember::KvType::Q8);
        const auto ms_nvfp4 = run_multislot_check(mixed_dir, ember::KvType::NVFP4);
        run_tokenizer_and_reset_check(mixed_dir);

        // Phase-2 Gate G2: prefill-then-decode == decode-only parity (dense+sparse, multi-chunk)
        const auto pf_fp32 = run_prefill_parity_check("fp32_bf16", fp32_dir, ember::KvType::BF16, 128);
        const auto pf_bf16 = run_prefill_parity_check("mixed_bf16", mixed_dir, ember::KvType::BF16, 128);
        const auto pf_q8 = run_prefill_parity_check("mixed_q8_c37", mixed_dir, ember::KvType::Q8, 37);
        const auto pf_nvfp4 = run_prefill_parity_check("mixed_nvfp4_c29", mixed_dir, ember::KvType::NVFP4, 29);

        // Phase-3a: hipGraph vs --no-graph bitwise parity + EMBER_NO_GRAPH=1 override
        const auto gp_bf16 = run_graph_parity_check(mixed_dir, ember::KvType::BF16);
        const auto gp_q8 = run_graph_parity_check(mixed_dir, ember::KvType::Q8);
        const auto gp_nvfp4 = run_graph_parity_check(mixed_dir, ember::KvType::NVFP4);
        run_env_no_graph_check(mixed_dir);
        run_hybrid_layer_major_parity_check(mixed_dir);

        // Modern llama.cpp fused Qwen4 layout == unfused layout, bitwise. fp32 fuses all 4
        // kinds (hc_attn/hc_ffn on every layer, attn_qkv_gate + ssm_beta_alpha on GDN
        // layers); mixed keeps Q4_K attn_qkv + Q8_0 attn_gate unfused (types differ).
        run_fused_layout_parity_check("fp32", fp32_dir, 8);
        run_fused_layout_parity_check("mixed", mixed_dir, 8);

        // FITQ v1.0 E2E: GGUF vs FITQ parity, rot_in < K, grouped GDN, +1 norms, A_log, fused idx_qk,
        // int8row + packedrow PLE shards, t2..t6 + plain8 + exact, resident vs hybrid, & standalone MTP.
        run_fitq_e2e_checks(fp32_dir);

        if (!summary_out.empty()) {
            fs::create_directories(summary_out.parent_path());
            std::ofstream jf(summary_out);
            jf << std::setprecision(9)
               << "{\n"
               << "  \"parity_fp32\": {\"steps\": " << p_fp32.steps
               << ", \"min_layer_cos\": " << p_fp32.min_layer_cos
               << ", \"max_layer_abs\": " << p_fp32.max_layer_abs
               << ", \"min_logit_cos\": " << p_fp32.min_logit_cos
               << ", \"max_logit_abs\": " << p_fp32.max_logit_abs
               << ", \"top1_matches\": " << p_fp32.top1_matches << "},\n"
               << "  \"parity_mixed\": {\"steps\": " << p_mixed.steps
               << ", \"min_layer_cos\": " << p_mixed.min_layer_cos
               << ", \"max_layer_abs\": " << p_mixed.max_layer_abs
               << ", \"min_logit_cos\": " << p_mixed.min_logit_cos
               << ", \"max_logit_abs\": " << p_mixed.max_logit_abs
               << ", \"top1_matches\": " << p_mixed.top1_matches << "},\n"
               << "  \"determinism\": {\"runs\": 3, \"tokens_per_run\": 64, \"bitwise_identical\": true},\n"
               << "  \"multislot_bf16\": {\"max_kl\": " << ms_bf16.max_kl
               << ", \"min_cos\": " << ms_bf16.min_cos
               << ", \"token_matches\": " << ms_bf16.token_matches
               << ", \"total_steps\": " << ms_bf16.total_steps << "},\n"
               << "  \"multislot_q8\": {\"max_kl\": " << ms_q8.max_kl
               << ", \"min_cos\": " << ms_q8.min_cos
               << ", \"token_matches\": " << ms_q8.token_matches
               << ", \"total_steps\": " << ms_q8.total_steps << "},\n"
               << "  \"multislot_nvfp4\": {\"max_kl\": " << ms_nvfp4.max_kl
               << ", \"min_cos\": " << ms_nvfp4.min_cos
               << ", \"token_matches\": " << ms_nvfp4.token_matches
               << ", \"total_steps\": " << ms_nvfp4.total_steps << "},\n"
               << "  \"prefill_fp32_bf16\": {\"pf_mean_kl\": " << pf_fp32.mean_kl_pf
               << ", \"pf_max_kl\": " << pf_fp32.max_kl_pf
               << ", \"dec_max_kl\": " << pf_fp32.max_kl_dec
               << ", \"pf_mean_cos\": " << pf_fp32.mean_cos_pf
               << ", \"dec_min_cos\": " << pf_fp32.min_cos_dec
               << ", \"top1_pf\": " << pf_fp32.top1_pf
               << ", \"top1_dec\": " << pf_fp32.top1_dec << "},\n"
               << "  \"prefill_mixed_bf16\": {\"pf_mean_kl\": " << pf_bf16.mean_kl_pf
               << ", \"pf_max_kl\": " << pf_bf16.max_kl_pf
               << ", \"dec_max_kl\": " << pf_bf16.max_kl_dec
               << ", \"pf_mean_cos\": " << pf_bf16.mean_cos_pf
               << ", \"dec_min_cos\": " << pf_bf16.min_cos_dec
               << ", \"top1_pf\": " << pf_bf16.top1_pf
               << ", \"top1_dec\": " << pf_bf16.top1_dec << "},\n"
               << "  \"prefill_mixed_q8_c37\": {\"pf_mean_kl\": " << pf_q8.mean_kl_pf
               << ", \"pf_max_kl\": " << pf_q8.max_kl_pf
               << ", \"dec_max_kl\": " << pf_q8.max_kl_dec
               << ", \"pf_mean_cos\": " << pf_q8.mean_cos_pf
               << ", \"dec_min_cos\": " << pf_q8.min_cos_dec
               << ", \"top1_pf\": " << pf_q8.top1_pf
               << ", \"top1_dec\": " << pf_q8.top1_dec << "},\n"
               << "  \"prefill_mixed_nvfp4_c29\": {\"pf_mean_kl\": " << pf_nvfp4.mean_kl_pf
               << ", \"pf_max_kl\": " << pf_nvfp4.max_kl_pf
               << ", \"dec_max_kl\": " << pf_nvfp4.max_kl_dec
               << ", \"pf_mean_cos\": " << pf_nvfp4.mean_cos_pf
               << ", \"dec_min_cos\": " << pf_nvfp4.min_cos_dec
               << ", \"top1_pf\": " << pf_nvfp4.top1_pf
               << ", \"top1_dec\": " << pf_nvfp4.top1_dec << "},\n"
               << "  \"graph_parity_bf16\": {\"m1_matches\": " << gp_bf16.m1_token_matches
               << ", \"m1_steps\": " << gp_bf16.m1_steps
               << ", \"m1_bitwise\": " << (gp_bf16.m1_bitwise_identical ? "true" : "false")
               << ", \"m4_matches\": " << gp_bf16.m4_token_matches
               << ", \"m4_steps\": " << gp_bf16.m4_steps
               << ", \"m4_bitwise\": " << (gp_bf16.m4_bitwise_identical ? "true" : "false") << "},\n"
               << "  \"graph_parity_q8\": {\"m1_matches\": " << gp_q8.m1_token_matches
               << ", \"m1_steps\": " << gp_q8.m1_steps
               << ", \"m1_bitwise\": " << (gp_q8.m1_bitwise_identical ? "true" : "false")
               << ", \"m4_matches\": " << gp_q8.m4_token_matches
               << ", \"m4_steps\": " << gp_q8.m4_steps
               << ", \"m4_bitwise\": " << (gp_q8.m4_bitwise_identical ? "true" : "false") << "},\n"
               << "  \"graph_parity_nvfp4\": {\"m1_matches\": " << gp_nvfp4.m1_token_matches
               << ", \"m1_steps\": " << gp_nvfp4.m1_steps
               << ", \"m1_bitwise\": " << (gp_nvfp4.m1_bitwise_identical ? "true" : "false")
               << ", \"m4_matches\": " << gp_nvfp4.m4_token_matches
               << ", \"m4_steps\": " << gp_nvfp4.m4_steps
               << ", \"m4_bitwise\": " << (gp_nvfp4.m4_bitwise_identical ? "true" : "false") << "},\n"
               << "  \"env_no_graph_override\": true\n"
               << "}\n";
        }

        std::cout << "[test_engine] ALL CHECKS PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[test_engine] FAIL: " << e.what() << "\n";
        return 1;
    }
}
