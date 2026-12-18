// ember — Phase 3d-2 MTP speculative decoding verification suite.
//
// Always runs (fast, <2s):
//   1. Lossless rejection sampling chi-square distribution test (k=1 and k=3,
//      200,000 trials each; asserts p > 0.01 against exact target marginal).
//   2. Filtered probability distribution unit test (presence_penalty, temp,
//      top_k, top_p, min_p, greedy degenerate).
//   3. Standalone Flash MTP GGUF loader smoke test (if a Flash-Next MTP GGUF is
//      passed or found at $EMBER_TEST_MTP_GGUF: verifies legacy shared_head_norm +1
//      fold, output_hc_{down,up}, Q5_0 -> BF16 dequant, and split Q4_K/Q8_0 MoE
//      slot table).
//
// When `--model <path.gguf>` is supplied (e.g. Qwen4-35B-A3B combined GGUF):
//   4. Solo c=1 greedy 100% token identity over `--tokens N` (default 1024):
//      non-MTP decode_step vs MTP speculative_step (fixed d=3).
//   5. Concurrent c=4 greedy 100% token identity over `--batch-tokens N` per slot
//      (default 256 -> 1024 tokens total, 4 distinct prompts): non-MTP batched
//      decode_step vs MTP batched speculative_step (heterogeneous partial accepts).
//   6. Sampled (temp=0.7, top_k=40, top_p=0.9, presence_penalty=0.5) c=2:
//      the GPU sparse-distribution path and the legacy full-logits host path
//      (EMBER_SPEC_SPARSE=0) emit IDENTICAL tokens, and repeat runs are identical.
//   7. Lossless chi-square on the real model: the first emitted token of
//      stochastic MTP (d=3, t=1.0, top_p=0.95, top_k=20) vs the exact filtered
//      target distribution, and vs plain decode_step samples (homogeneity).
//
// Always (CPU): sparse vs dense sampler equivalence + sparse chi-square.
//
// `--mtp-draft-vocab N` / `--ngram-table <path>` apply to every model-backed check. With a
// capped draft vocabulary and `EMBER_HEAD_SCREEN=0`, checks 4, 5 and 7 run through the chained
// MTP round (all draft steps in one graph); `EMBER_MTP_CHAIN=0` runs the same checks through
// the per-step draft loop.
//
// `--bench-json <path>`: interleaved A/B decode throughput (plain decode_step vs
// stochastic MTP d=2 / d=3 on the GPU sparse path, and d=3 on the legacy host
// path), Thinking-mode sampling, raw per-prompt JSON.
#include "ember/engine.h"
#include "ember/gguf.h"
#include "ember/spec_sample.h"
#include "ember/tokenizer.h"

#include "../../src/model/engine_internal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <map>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

// Optional engine settings shared by every model-backed check (set from argv).
uint32_t    g_mtp_draft_vocab = 0; // --mtp-draft-vocab N: MTP draft steps score LM-head rows [0, N)
std::string g_ngram_table;         // --ngram-table PATH: external PLE n-gram table

void apply_model_opts(ember::EngineConfig& ecfg) {
    ecfg.mtp_draft_vocab = g_mtp_draft_vocab;
    ecfg.ngram_table_path = g_ngram_table;
}

void test_spec_sampling_chi2() {
    // Target p and intentionally mismatched draft q over V = 16
    const std::vector<double> p = {
        0.22, 0.16, 0.12, 0.09, 0.08, 0.07, 0.06, 0.05,
        0.04, 0.03, 0.025, 0.02, 0.015, 0.01, 0.006, 0.004
    };
    const std::vector<double> q = {
        0.10, 0.25, 0.05, 0.15, 0.04, 0.10, 0.08, 0.02,
        0.06, 0.04, 0.03, 0.02, 0.02, 0.02, 0.01, 0.01
    };
    const size_t V = p.size();
    const uint64_t N = 200000;
    // Critical value for chi-square(df=15) at alpha = 0.01 is 30.578
    constexpr double kChi2Crit01 = 30.578;

    for (uint32_t k : {1u, 3u}) {
        std::vector<std::vector<double>> p_list(k + 1, p);
        std::vector<std::vector<double>> q_list(k, q);
        std::vector<uint64_t> counts(V, 0);
        ember::spec::Rng rng(0x123456789ABCDEF0ull ^ k);
        uint64_t total_acc = 0;
        for (uint64_t t = 0; t < N; ++t) {
            uint32_t acc = 0;
            auto emitted = ember::spec::speculative_sample_round(p_list, q_list, rng, &acc);
            if (emitted.empty() || emitted.size() > k + 1) {
                throw std::runtime_error("chi2: bad emitted length");
            }
            counts[size_t(emitted[0])]++;
            total_acc += acc;
        }
        double chi2 = 0.0;
        for (size_t i = 0; i < V; ++i) {
            const double exp_c = double(N) * p[i];
            const double diff = double(counts[i]) - exp_c;
            chi2 += (diff * diff) / exp_c;
        }
        std::cout << "[test_mtp] chi2(k=" << k << ", N=" << N << "): chi2=" << std::fixed
                  << std::setprecision(3) << chi2 << " (crit_0.01=" << kChi2Crit01
                  << ") mean_acc=" << (double(total_acc) / double(N * k)) << "\n";
        if (chi2 >= kChi2Crit01) {
            throw std::runtime_error("chi2 test failed for k=" + std::to_string(k));
        }
    }

    // Filtered probs sanity check (presence penalty, top_k, top_p, min_p)
    const std::vector<float> logits = {4.0f, 3.0f, 2.0f, 1.0f, 0.0f, -1.0f};
    const std::vector<int32_t> seen = {1, 0, 0, 0, 0, 0};
    ember::kern::SampleParams sp;
    sp.temperature = 0.0f;
    sp.presence_penalty = 1.5f; // 4.0 - 1.5 = 2.5 < 3.0 -> token 1 wins
    auto p_greedy = ember::spec::filtered_probs(logits.data(), seen.data(), uint32_t(logits.size()), sp);
    if (p_greedy[1] != 1.0 || p_greedy[0] != 0.0) {
        throw std::runtime_error("filtered_probs greedy+presence_penalty failed");
    }
    sp.temperature = 0.8f;
    sp.top_k = 3;
    sp.top_p = 0.95f;
    sp.min_p = 0.05f;
    auto p_filt = ember::spec::filtered_probs(logits.data(), seen.data(), uint32_t(logits.size()), sp);
    double sum = std::accumulate(p_filt.begin(), p_filt.end(), 0.0);
    if (std::abs(sum - 1.0) > 1e-12) {
        throw std::runtime_error("filtered_probs did not normalise to 1.0");
    }
    std::cout << "[test_mtp] filtered_probs + chi2 PASS\n";
}

void test_standalone_flash_mtp_loader(const std::string& flash_mtp_path) {
    if (!fs::exists(flash_mtp_path)) {
        std::cout << "[test_mtp] skipping standalone Flash MTP loader check (file not present: "
                  << flash_mtp_path << ")\n";
        return;
    }

    auto dev = ember::rt::Device::open(0);
    if (dev->is_null()) {
        throw std::runtime_error("test_standalone_flash_mtp_loader: HIP device unavailable");
    }

    ember::GgufFile mtp_gguf = ember::GgufFile::open(flash_mtp_path);

    // Construct Qwen3.8-Flash-Next trunk spec to validate compatibility
    ember::ModelSpec fspec;
    fspec.arch = "qwen4exp";
    fspec.n_layers = 48;
    fspec.hidden = 2560;
    fspec.vocab = 248320;
    fspec.rms_eps = 1e-6f;
    fspec.qsa_heads = 24;
    fspec.qsa_kv_heads = 2;
    fspec.qsa_head_dim = 256;
    fspec.qsa_head_dim_v = 256;
    fspec.qsa_q_dim = 24ull * 256ull * 2ull;
    fspec.qsa_kv_dim = 2ull * 256ull;
    fspec.qsa_v_dim = 2ull * 256ull;
    fspec.indexer_heads = 4;
    fspec.indexer_dim = 128;
    fspec.indexer_top_k = 2048;
    fspec.n_experts = 512;
    fspec.n_experts_used = 8;
    fspec.f_expert = 640;
    fspec.f_shared = 640;
    fspec.hc_streams = 4;
    fspec.hc_low_rank = 320;
    fspec.hc_dim = 4ull * 2560ull;

    ember::detail::LoadedWeights lw;
    ember::detail::load_mtp_weights(*dev, mtp_gguf, /*is_standalone_file=*/true, fspec, lw);

    if (!lw.mtp.present || lw.mtp.block_idx != 48u || !lw.mtp.legacy_head_norm) {
        throw std::runtime_error("Flash standalone MTP loader metadata mismatch");
    }
    if (lw.mtp.layer.expert_type != ember::GgmlType::Q4_K ||
        lw.mtp.layer.expert_down_type != ember::GgmlType::Q8_0 ||
        lw.mtp.layer.shared_type != ember::GgmlType::Q4_K ||
        lw.mtp.layer.shared_down_type != ember::GgmlType::Q8_0) {
        throw std::runtime_error("Flash standalone MTP split quant mismatch");
    }

    // Verify legacy shared_head_norm had +1.0f folded (mean should be ~1.0, not ~0.0)
    std::vector<float> hnorm(fspec.hc_dim);
    dev->memcpy_d2h(hnorm.data(), lw.mtp.hc_head_norm_f32, fspec.hc_dim * sizeof(float));
    double mean = 0.0;
    for (float v : hnorm) mean += double(v);
    mean /= double(hnorm.size());
    std::cout << "[test_mtp] Flash standalone MTP loaded OK: blk=" << lw.mtp.block_idx
              << " vram=" << std::fixed << std::setprecision(1)
              << (double(lw.mtp.vram_bytes) / (1024.0 * 1024.0)) << " MiB"
              << " legacy_head_norm=yes mean(hc_head_norm)=" << std::setprecision(4) << mean
              << " expert=" << ember::ggml_type_name(lw.mtp.layer.expert_type) << "/"
              << ember::ggml_type_name(lw.mtp.layer.expert_down_type) << "\n";
    if (mean < 0.5) {
        throw std::runtime_error("Flash legacy shared_head_norm +1 fold looks missing!");
    }

    for (auto& b : lw.owned_bufs) {
        if (b.dev) dev->free(b);
    }
}

// Regularized upper incomplete gamma Q(a, x) (Numerical Recipes gammq), for
// chi-square p-values: p = Q(df / 2, chi2 / 2).
double gamma_q(double a, double x) {
    if (x <= 0.0) return 1.0;
    const double gln = std::lgamma(a);
    if (x < a + 1.0) {
        double ap = a, sum = 1.0 / a, del = sum;
        for (int n = 0; n < 1000; ++n) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (std::fabs(del) < std::fabs(sum) * 1e-15) break;
        }
        return 1.0 - sum * std::exp(-x + a * std::log(x) - gln);
    }
    double b = x + 1.0 - a, c = 1.0 / 1e-300, d = 1.0 / b, h = d;
    for (int i = 1; i < 1000; ++i) {
        const double an = -i * (i - a);
        b += 2.0;
        d = an * d + b;
        if (std::fabs(d) < 1e-300) d = 1e-300;
        c = b + an / c;
        if (std::fabs(c) < 1e-300) c = 1e-300;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < 1e-15) break;
    }
    return std::exp(-x + a * std::log(x) - gln) * h;
}

struct Chi2 {
    double chi2 = 0.0;
    int    df = 0;
    double p = 0.0;
    bool   impossible = false; // a token outside the support was observed
};

// Goodness of fit of observed token counts against a sparse distribution;
// categories with expected count < 5 are pooled.
Chi2 chi2_gof(const std::map<int32_t, uint64_t>& counts, const ember::spec::SparseDist& p,
              uint64_t N) {
    Chi2 r;
    double pool_e = 0.0, pool_o = 0.0;
    int cats = 0;
    for (size_t i = 0; i < p.size(); ++i) {
        const double e = double(N) * p.probs[i];
        const auto it = counts.find(p.ids[i]);
        const double o = it == counts.end() ? 0.0 : double(it->second);
        if (e >= 5.0) {
            r.chi2 += (o - e) * (o - e) / e;
            ++cats;
        } else {
            pool_e += e;
            pool_o += o;
        }
    }
    for (const auto& kv : counts) {
        if (p.prob_of(kv.first) <= 0.0) r.impossible = true;
    }
    if (pool_e > 0.0) {
        r.chi2 += (pool_o - pool_e) * (pool_o - pool_e) / pool_e;
        ++cats;
    }
    r.df = std::max(1, cats - 1);
    r.p = gamma_q(0.5 * r.df, 0.5 * r.chi2);
    return r;
}

// Two-sample homogeneity over the union of observed tokens (cells with a
// combined count < 10 pooled).
Chi2 chi2_two_sample(const std::map<int32_t, uint64_t>& a, uint64_t Na,
                     const std::map<int32_t, uint64_t>& b, uint64_t Nb) {
    std::map<int32_t, std::pair<double, double>> u;
    for (const auto& kv : a) u[kv.first].first += double(kv.second);
    for (const auto& kv : b) u[kv.first].second += double(kv.second);
    std::vector<std::pair<double, double>> cells;
    std::pair<double, double> pool{0.0, 0.0};
    for (const auto& kv : u) {
        if (kv.second.first + kv.second.second >= 10.0) cells.push_back(kv.second);
        else {
            pool.first += kv.second.first;
            pool.second += kv.second.second;
        }
    }
    if (pool.first + pool.second > 0.0) cells.push_back(pool);
    Chi2 r;
    const double na = double(Na), nb = double(Nb), n = na + nb;
    for (const auto& c : cells) {
        const double tot = c.first + c.second;
        const double ea = tot * na / n, eb = tot * nb / n;
        if (ea > 0.0) r.chi2 += (c.first - ea) * (c.first - ea) / ea;
        if (eb > 0.0) r.chi2 += (c.second - eb) * (c.second - eb) / eb;
    }
    r.df = std::max(1, int(cells.size()) - 1);
    r.p = gamma_q(0.5 * r.df, 0.5 * r.chi2);
    return r;
}

// CPU: the sparse distribution built from (sorted candidates, lmax, total)
// equals filtered_probs bit for bit, and the sparse sampler / rejection step
// consume the Rng exactly like the dense ones; plus a sparse chi-square.
void test_sparse_sampler_cpu() {
    using ember::kern::SampleParams;
    ember::spec::Rng gen(0xC0FFEEull);
    const uint32_t V = 4096;
    struct Case {
        float t;
        int32_t k;
        float p;
        float mp;
        float pp;
    };
    const Case cases[] = {{1.0f, 20, 0.95f, 0.0f, 0.0f}, {0.7f, 20, 0.8f, 0.0f, 1.5f},
                          {0.8f, 40, 1.0f, 0.05f, 0.0f}, {1.0f, 0, 0.95f, 0.0f, 0.5f},
                          {1.3f, 0, 1.0f, 0.0f, 0.0f}};
    uint64_t checked = 0;
    for (const Case& c : cases) {
        for (int rep = 0; rep < 8; ++rep) {
            std::vector<float> logits(V);
            for (auto& v : logits) v = float((gen.next_f64() - 0.5) * 12.0);
            for (int t = 0; t < 30; ++t) logits[gen.next_u64() % V] = 3.25f; // exact ties
            std::vector<int32_t> seen(V, 0);
            for (int t = 0; t < 40; ++t) seen[gen.next_u64() % V] = 1;
            SampleParams pa;
            pa.temperature = c.t;
            pa.top_k = c.k;
            pa.top_p = c.p;
            pa.min_p = c.mp;
            pa.presence_penalty = c.pp;
            const std::vector<double> dense =
                ember::spec::filtered_probs(logits.data(), seen.data(), V, pa);

            // what kern::sample_sparse_dist emits for this row
            std::vector<float> sc(V);
            float lmax = -3.0e38f;
            for (uint32_t i = 0; i < V; ++i) {
                float v = logits[i];
                if (pa.presence_penalty != 0.0f && seen[i] > 0) v -= pa.presence_penalty;
                v /= pa.temperature;
                sc[i] = v;
                lmax = std::max(lmax, v);
            }
            double total = 0.0;
            for (uint32_t i = 0; i < V; ++i) total += std::exp(double(sc[i]) - double(lmax));
            const uint32_t k_eff = ember::kern::sparse_dist_k_eff(pa, V);
            std::vector<uint32_t> idx(V);
            std::iota(idx.begin(), idx.end(), 0u);
            std::sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) {
                return sc[a] != sc[b] ? sc[a] > sc[b] : a < b;
            });
            std::vector<ember::kern::SparseDistEntry> ent(k_eff);
            for (uint32_t j = 0; j < k_eff; ++j) ent[j] = {int32_t(idx[j]), sc[idx[j]]};
            ember::kern::SparseDistHeader h{};
            h.count = k_eff;
            h.lmax = lmax;
            h.total = total;
            const ember::spec::SparseDist sp = ember::spec::sparse_from_gpu(h, ent.data(), pa);
            const ember::spec::SparseDist rs = ember::spec::sparse_from_dense(dense);
            if (sp.ids != rs.ids || sp.probs != rs.probs) {
                throw std::runtime_error("sparse_from_gpu != filtered_probs (bitwise)");
            }
            // sampler / rejection equivalence against a different q
            std::vector<float> ql(V);
            for (auto& v : ql) v = float((gen.next_f64() - 0.5) * 12.0);
            const std::vector<double> qd = ember::spec::filtered_probs(ql.data(), nullptr, V, pa);
            const ember::spec::SparseDist qs = ember::spec::sparse_from_dense(qd);
            for (uint64_t t = 0; t < 32; ++t) {
                ember::spec::Rng ra(7777ull + t), rb(7777ull + t);
                const int32_t xa = ember::spec::sample_categorical(qd, ra);
                const int32_t xb = ember::spec::sample_categorical_sparse(qs, rb);
                const auto a = ember::spec::rejection_step(dense, qd, xa, ra);
                const auto b = ember::spec::rejection_step_sparse(sp, qs, xb, rb);
                if (xa != xb || a.accepted != b.accepted || a.correction != b.correction ||
                    ra.state != rb.state) {
                    throw std::runtime_error("sparse sampler/rejection != dense");
                }
            }
            ++checked;
        }
    }

    // a single surviving candidate is EXACTLY 1.0 in both representations (else a target /
    // draft ratio of 1 - eps consumes an extra uniform and the two paths drift apart)
    for (int t = 0; t < 2000; ++t) {
        std::vector<float> logits(64);
        for (auto& v : logits) v = float((gen.next_f64() - 0.5) * 4.0);
        logits[size_t(t % 64)] += 9.0f + float(gen.next_f64());
        SampleParams pa;
        pa.temperature = 0.3f + float(gen.next_f64());
        pa.top_k = 20;
        pa.top_p = 0.5f;
        const auto dense = ember::spec::filtered_probs(logits.data(), nullptr, 64, pa);
        const auto sp = ember::spec::sparse_from_dense(dense);
        if (sp.size() == 1u && sp.probs[0] != 1.0) {
            throw std::runtime_error("point-mass distribution is not exactly 1.0");
        }
    }

    // chi-square on the sparse code path: draft from q, verify with the sparse
    // rejection step, emitted[0] must follow p
    const std::vector<double> p = {0.22, 0.16, 0.12, 0.09, 0.08, 0.07, 0.06, 0.05,
                                   0.04, 0.03, 0.025, 0.02, 0.015, 0.01, 0.006, 0.004};
    const std::vector<double> q = {0.10, 0.25, 0.05, 0.15, 0.04, 0.10, 0.08, 0.02,
                                   0.06, 0.04, 0.03, 0.02, 0.02, 0.02, 0.01, 0.01};
    const ember::spec::SparseDist ps = ember::spec::sparse_from_dense(p);
    const ember::spec::SparseDist qs = ember::spec::sparse_from_dense(q);
    const uint64_t N = 200000;
    std::map<int32_t, uint64_t> counts;
    ember::spec::Rng rng(0x5EED5EEDull);
    for (uint64_t t = 0; t < N; ++t) {
        const int32_t x = ember::spec::sample_categorical_sparse(qs, rng);
        const auto rr = ember::spec::rejection_step_sparse(ps, qs, x, rng);
        counts[rr.accepted ? x : rr.correction]++;
    }
    const Chi2 c2 = chi2_gof(counts, ps, N);
    std::cout << "[test_mtp] sparse sampler: " << checked
              << " rows bit-identical to filtered_probs + dense rejection; sparse chi2="
              << std::fixed << std::setprecision(3) << c2.chi2 << " df=" << c2.df
              << " p=" << std::setprecision(4) << c2.p << "\n";
    if (c2.impossible || c2.p < 0.001) throw std::runtime_error("sparse chi2 failed");
}

uint64_t mix_step_seed(uint64_t base, uint64_t step) {
    uint64_t x = (base ? base : 1234ull) ^ ((step + 1ull) * 0x9E3779B97F4A7C15ull);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return x ? x : 1ull;
}

void set_sparse_env(bool on) {
    if (on) ::unsetenv("EMBER_SPEC_SPARSE");
    else ::setenv("EMBER_SPEC_SPARSE", "0", 1);
}

// Goodness of fit against a per-trial mixture: trial t's token follows its own p_t, so
// the expected count of x is sum_t p_t(x) (categories with expected < 5 pooled).
Chi2 chi2_mixture(const std::map<int32_t, uint64_t>& counts,
                  const std::map<int32_t, double>& expected) {
    Chi2 r;
    double pool_e = 0.0, pool_o = 0.0;
    int cats = 0;
    for (const auto& kv : expected) {
        const auto it = counts.find(kv.first);
        const double o = it == counts.end() ? 0.0 : double(it->second);
        if (kv.second >= 5.0) {
            r.chi2 += (o - kv.second) * (o - kv.second) / kv.second;
            ++cats;
        } else {
            pool_e += kv.second;
            pool_o += o;
        }
    }
    for (const auto& kv : counts) {
        if (expected.find(kv.first) == expected.end()) r.impossible = true;
    }
    if (pool_e > 0.0) {
        r.chi2 += (pool_o - pool_e) * (pool_o - pool_e) / pool_e;
        ++cats;
    }
    r.df = std::max(1, cats - 1);
    r.p = gamma_q(0.5 * r.df, 0.5 * r.chi2);
    return r;
}

// Real-model lossless test at fixed positions (stochastic MTP, d=3, t=1.0, top_p=0.95,
// top_k=20). Every trial restores the same post-prefill state and runs:
//   (a) the legacy host path with return_logits -> emitted[0] and the exact target p_t
//       of that trial (verify-window row 0);
//   (b) the GPU sparse path with the same seed -> must emit the SAME tokens as (a);
//   (c) plain decode_step with an independent seed.
// Asserted: (b) == (a) on every trial, and chi2(MTP counts vs sum_t p_t) p >= 0.001.
// MTP vs plain decode (homogeneity) is asserted only when the engine is batch-invariant
// (not hybrid): in hybrid mode decode_step at M=1 and the M=4 verify window differ
// numerically (pre-existing, see the M=1 vs M=2 diag), so the two targets differ.
void test_model_lossless_chi2(ember::Engine& eng, const std::vector<std::vector<int32_t>>& prompts,
                              uint32_t trials) {
    ember::kern::SampleParams sp;
    sp.temperature = 1.0f;
    sp.top_p = 0.95f;
    sp.top_k = 20;
    const uint32_t V = eng.spec().vocab;
    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        const auto& prompt = prompts[pi];
        eng.reset_all_slots();
        const auto pf = eng.prefill(0, prompt, ember::kern::SampleParams{}, true);
        const int32_t x0 = pf.tokens[0];
        const ember::SlotSnapshot snap = eng.save_slot_snapshot(0, prompt);

        std::map<int32_t, uint64_t> c_mtp, c_plain;
        std::map<int32_t, double> expect;
        uint64_t acc0 = 0, multi = 0, identical = 0;
        size_t support_max = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t t = 0; t < trials; ++t) {
            ember::SpecSlotReq req;
            req.slot = 0;
            req.token_id = x0;
            req.sample = sp;
            req.sample.seed = mix_step_seed(0xA11CE000ull + pi, t);
            req.update_seen = true;
            req.draft_override = 3;

            eng.restore_slot_snapshot(0, snap);
            const auto lo = eng.speculative_step({req}, /*return_logits=*/true); // legacy path
            const auto& lr = lo.results[0];
            const ember::spec::SparseDist pt = ember::spec::sparse_from_dense(
                ember::spec::filtered_probs(lr.target_logits.data(), nullptr, V, sp));
            for (size_t j = 0; j < pt.size(); ++j) expect[pt.ids[j]] += pt.probs[j];
            support_max = std::max(support_max, pt.size());

            eng.restore_slot_snapshot(0, snap);
            const auto so = eng.speculative_step({req}); // GPU sparse path
            const auto& r = so.results[0];
            if (r.emitted == lr.emitted) ++identical;
            c_mtp[r.emitted[0]]++;
            if (r.accepted >= 1) ++acc0;
            if (r.emitted.size() > 1) ++multi;
        }
        const auto t1 = std::chrono::steady_clock::now();
        // plain decode target (M = 1) for the homogeneity check
        eng.restore_slot_snapshot(0, snap);
        ember::SlotToken st{0, x0, sp, true};
        st.sample.seed = 1;
        const auto dout = eng.decode_step({st}, /*return_logits=*/true);
        const ember::spec::SparseDist p_plain = ember::spec::sparse_from_dense(
            ember::spec::filtered_probs(dout.logits.data(), nullptr, V, sp));
        for (uint32_t t = 0; t < trials; ++t) {
            eng.restore_slot_snapshot(0, snap);
            ember::SlotToken s2{0, x0, sp, true};
            s2.sample.seed = mix_step_seed(0xB0B00000ull + pi, t);
            c_plain[eng.decode_step({s2}).tokens[0]]++;
        }
        const auto t2 = std::chrono::steady_clock::now();
        const Chi2 g_mtp = chi2_mixture(c_mtp, expect);
        const Chi2 g_plain = chi2_gof(c_plain, p_plain, trials);
        const Chi2 hom = chi2_two_sample(c_mtp, trials, c_plain, trials);
        std::cout << "[test_mtp] lossless chi2 pos#" << pi << " N=" << trials
                  << " support<=" << support_max << " draft0_accept=" << std::fixed
                  << std::setprecision(3) << double(acc0) / double(trials)
                  << " multi_token_rounds=" << double(multi) / double(trials)
                  << " sparse==legacy " << identical << "/" << trials << "\n"
                  << "    MTP   vs sum_t p_t (verify target): chi2=" << g_mtp.chi2
                  << " df=" << g_mtp.df << " p=" << std::setprecision(4) << g_mtp.p << "\n"
                  << "    plain vs exact p (decode M=1):       chi2=" << std::setprecision(3)
                  << g_plain.chi2 << " df=" << g_plain.df << " p=" << std::setprecision(4)
                  << g_plain.p << "\n"
                  << "    MTP vs plain (homogeneity):          chi2=" << std::setprecision(3)
                  << hom.chi2 << " df=" << hom.df << " p=" << std::setprecision(4) << hom.p
                  << "  ["
                  << std::setprecision(1) << std::chrono::duration<double>(t1 - t0).count()
                  << " s mtp, " << std::chrono::duration<double>(t2 - t1).count()
                  << " s plain]\n";
        if (identical != trials) {
            throw std::runtime_error("lossless chi2: GPU sparse path != legacy path on some trial");
        }
        if (g_mtp.impossible || g_plain.impossible) {
            throw std::runtime_error("lossless chi2: token outside the filtered support");
        }
        if (g_mtp.p < 0.001 || g_plain.p < 0.001 || hom.p < 0.001) {
            throw std::runtime_error("lossless chi2 failed at position " + std::to_string(pi));
        }
    }
    eng.reset_all_slots();
}

std::string load_text_slice(const std::string& path, size_t offset, size_t max_chars) {
    std::ifstream f(path);
    if (!f) return "Explain how speculative decoding preserves the exact target token distribution.";
    std::ostringstream ss;
    ss << f.rdbuf();
    std::string s = ss.str();
    if (offset >= s.size()) offset = 0;
    return s.substr(offset, std::min(max_chars, s.size() - offset));
}

void test_model_mtp_identity(const std::string& model_path, const std::string& mtp_model_path,
                             ember::KvType kv_type, uint32_t solo_tokens, uint32_t batch_tokens,
                             double vram_cap_gib, uint32_t chi2_trials) {
    // 1. Load 4 distinct natural prompts from README.md
    const std::string prompt_src = std::string(EMBER_SOURCE_DIR) + "/README.md";
    std::vector<std::string> prompt_texts = {
        load_text_slice(prompt_src, 0, 800),
        load_text_slice(prompt_src, 800, 800),
        load_text_slice(prompt_src, 1600, 800),
        load_text_slice(prompt_src, 2400, 800),
    };

    // ONE engine (MTP loaded) serves both the plain decode_step reference and the MTP runs:
    // decode_step never touches MTP state, and in hybrid mode (e.g. --vram-cap-gib 20) a
    // second engine would have a different resident/cold expert set (CPU vs GPU expert
    // numerics), which is not the property under test. Online LFU is off so residency is
    // static across the reference and MTP runs.
    std::vector<std::vector<int32_t>> prompt_toks(4);
    std::vector<int32_t> solo_ref;
    std::vector<std::vector<int32_t>> batch_ref(4);

    ember::EngineConfig ecfg;
    ecfg.kv_type = kv_type;
    ecfg.max_slots = 4;
    ecfg.max_ctx_tokens = 16384;
    ecfg.max_batch = 16;
    ecfg.use_hip_graph = true;
    ecfg.enable_mtp = true;
    ecfg.mtp_model_path = mtp_model_path;
    ecfg.mtp_max_draft = 3;
    ecfg.mtp_adaptive = false; // fixed d=3 for exhaustive rollback coverage
    ecfg.online_lfu = false;
    ecfg.vram_cap_gib = vram_cap_gib;
    apply_model_opts(ecfg);
    auto eng = ember::Engine::open(model_path, ecfg);
    std::cout << "[test_mtp] engine: hybrid=" << (eng->is_hybrid() ? "yes" : "no")
              << " vram_cap_gib=" << vram_cap_gib << "\n";

    {
        auto tok = ember::Tokenizer::from_gguf(eng->gguf());

        for (size_t i = 0; i < 4; ++i) {
            auto enc = tok.encode(prompt_texts[i], /*parse_special=*/true);
            prompt_toks[i].reserve(enc.size() + 1);
            if (tok.add_bos() && tok.has_bos()) prompt_toks[i].push_back(int32_t(tok.bos_id()));
            for (uint32_t id : enc) prompt_toks[i].push_back(int32_t(id));
        }

        // Solo c=1 non-MTP reference
        {
            const auto t0 = std::chrono::steady_clock::now();
            auto pf = eng->prefill(0, prompt_toks[0], ember::kern::SampleParams{}, true);
            solo_ref.reserve(solo_tokens);
            solo_ref.push_back(pf.tokens[0]);
            int32_t cur = pf.tokens[0];
            const auto t1 = std::chrono::steady_clock::now();
            for (uint32_t g = 1; g < solo_tokens; ++g) {
                ember::SlotToken st{0, cur, {}, true};
                cur = eng->decode_step({st}).tokens[0];
                solo_ref.push_back(cur);
            }
            const auto t2 = std::chrono::steady_clock::now();
            const double dec_s = std::chrono::duration<double>(t2 - t1).count();
            std::cout << "[test_mtp] 35B baseline c=1: " << solo_tokens << " tok, decode="
                      << std::fixed << std::setprecision(2) << (double(solo_tokens - 1) / dec_s)
                      << " tok/s (" << std::setprecision(2)
                      << std::chrono::duration<double>(t1 - t0).count() << "s prefill)\n";
            eng->reset_slot(0);
        }

        // Concurrent c=4 non-MTP reference
        {
            std::vector<int32_t> cur(4, 0);
            for (uint32_t s = 0; s < 4; ++s) {
                auto pf = eng->prefill(s, prompt_toks[s], ember::kern::SampleParams{}, true);
                batch_ref[s].reserve(batch_tokens);
                batch_ref[s].push_back(pf.tokens[0]);
                cur[s] = pf.tokens[0];
            }
            const auto t1 = std::chrono::steady_clock::now();
            for (uint32_t g = 1; g < batch_tokens; ++g) {
                std::vector<ember::SlotToken> b(4);
                for (uint32_t s = 0; s < 4; ++s) b[s] = ember::SlotToken{s, cur[s], {}, true};
                auto out = eng->decode_step(b);
                for (uint32_t s = 0; s < 4; ++s) {
                    cur[s] = out.tokens[s];
                    batch_ref[s].push_back(cur[s]);
                }
            }
            const auto t2 = std::chrono::steady_clock::now();
            const double dec_s = std::chrono::duration<double>(t2 - t1).count();
            std::cout << "[test_mtp] 35B baseline c=4: " << (4 * batch_tokens) << " tok, decode="
                      << std::fixed << std::setprecision(2)
                      << (double(4 * (batch_tokens - 1)) / dec_s) << " tok/s\n";
        }
    }

    // 2. MTP runs on the same engine (fixed d=3 to exercise all rollback/commit paths!)
    {
        eng->reset_all_slots();
        // Solo c=1 MTP identity check
        {
            auto pf = eng->prefill(0, prompt_toks[0], ember::kern::SampleParams{}, true);
            std::vector<int32_t> solo_mtp;
            solo_mtp.reserve(solo_tokens + 4);
            solo_mtp.push_back(pf.tokens[0]);
            int32_t cur = pf.tokens[0];
            uint64_t rounds = 0, drafted = 0, accepted = 0;
            const auto t1 = std::chrono::steady_clock::now();
            while (solo_mtp.size() < solo_tokens) {
                ember::SpecSlotReq req;
                req.slot = 0;
                req.token_id = cur;
                req.update_seen = true;
                auto sout = eng->speculative_step({req});
                const auto& r = sout.results[0];
                ++rounds;
                drafted += r.drafted;
                accepted += r.accepted;
                for (int32_t tid : r.emitted) {
                    if (solo_mtp.size() < solo_tokens) solo_mtp.push_back(tid);
                }
                cur = r.emitted.back();
            }
            const auto t2 = std::chrono::steady_clock::now();
            const double dec_s = std::chrono::duration<double>(t2 - t1).count();
            const size_t emitted_dec = solo_mtp.size() - 1;
            uint32_t mismatches = 0;
            int32_t first_bad = -1;
            for (uint32_t i = 0; i < solo_tokens; ++i) {
                if (solo_mtp[i] != solo_ref[i]) {
                    if (first_bad < 0) first_bad = int32_t(i);
                    ++mismatches;
                }
            }
            std::cout << "[test_mtp] 35B MTP c=1 (d=3 fixed): " << solo_tokens << " tok"
                      << " matches=" << (solo_tokens - mismatches) << "/" << solo_tokens
                      << " rounds=" << rounds
                      << " acc=" << accepted << "/" << drafted
                      << " (" << std::fixed << std::setprecision(3)
                      << (drafted ? double(accepted) / double(drafted) : 0.0) << ")"
                      << " tok/rnd=" << std::setprecision(2)
                      << (rounds ? double(emitted_dec) / double(rounds) : 0.0)
                      << " decode=" << (double(emitted_dec) / dec_s) << " tok/s\n";
            if (mismatches > 0) {
                const std::string msg = "Solo c=1 MTP greedy mismatch! first_bad=" +
                                        std::to_string(first_bad) + " ref=" +
                                        std::to_string(solo_ref[size_t(first_bad)]) + " got=" +
                                        std::to_string(solo_mtp[size_t(first_bad)]);
                throw std::runtime_error(msg);
            }
            eng->reset_slot(0);
        }

        // Concurrent c=4 MTP identity check (slots {0, 1, 2, 3} with distinct prompts!)
        {
            // First check with d=0 (M_total=4) and d=1 (M_total=8) and d=3 (M_total=16)
            for (int32_t d_force : {0, 1, 3}) {
                eng->reset_all_slots();
                std::vector<std::vector<int32_t>> batch_mtp(4);
                std::vector<int32_t> cur(4, 0);
                for (uint32_t s = 0; s < 4; ++s) {
                    auto pf = eng->prefill(s, prompt_toks[s], ember::kern::SampleParams{}, true);
                    batch_mtp[s].reserve(batch_tokens + 4);
                    batch_mtp[s].push_back(pf.tokens[0]);
                    cur[s] = pf.tokens[0];
                }
                const uint32_t check_n = (d_force == 3) ? batch_tokens : std::min<uint32_t>(batch_tokens, 64u);
                uint64_t rounds = 0, drafted = 0, accepted = 0, total_dec = 0;
                const auto t1 = std::chrono::steady_clock::now();
                while (true) {
                    std::vector<ember::SpecSlotReq> sbatch;
                    for (uint32_t s = 0; s < 4; ++s) {
                        if (batch_mtp[s].size() < check_n) {
                            ember::SpecSlotReq req;
                            req.slot = s;
                            req.token_id = cur[s];
                            req.update_seen = true;
                            req.draft_override = d_force;
                            sbatch.push_back(req);
                        }
                    }
                    if (sbatch.empty()) break;
                    auto sout = eng->speculative_step(sbatch);
                    ++rounds;
                    for (const auto& r : sout.results) {
                        drafted += r.drafted;
                        accepted += r.accepted;
                        for (int32_t tid : r.emitted) {
                            if (batch_mtp[r.slot].size() < check_n) {
                                batch_mtp[r.slot].push_back(tid);
                                ++total_dec;
                            }
                        }
                        cur[r.slot] = r.emitted.back();
                    }
                }
                const auto t2 = std::chrono::steady_clock::now();
                const double dec_s = std::chrono::duration<double>(t2 - t1).count();
                uint32_t mismatches = 0;
                for (uint32_t s = 0; s < 4; ++s) {
                    for (uint32_t i = 0; i < check_n; ++i) {
                        if (batch_mtp[s][i] != batch_ref[s][i]) {
                            if (mismatches < 4) {
                                std::cerr << "  [d=" << d_force << "] mismatch slot=" << s
                                          << " pos=" << i << " ref=" << batch_ref[s][i]
                                          << " got=" << batch_mtp[s][i] << "\n";
                            }
                            ++mismatches;
                            break;
                        }
                    }
                }
                std::cout << "[test_mtp] 35B MTP c=4 (d=" << d_force << "): " << (4 * check_n)
                          << " tok mismatches_slots=" << mismatches
                          << " rounds=" << rounds
                          << " acc=" << accepted << "/" << drafted
                          << " (" << std::fixed << std::setprecision(3)
                          << (drafted ? double(accepted) / double(drafted) : 0.0) << ")"
                          << " decode=" << std::setprecision(2) << (double(total_dec) / dec_s)
                          << " tok/s\n";
                if (d_force == 3 && mismatches > 0) {
                    throw std::runtime_error("Concurrent c=4 MTP greedy mismatch");
                }
            }
            eng->reset_all_slots();
        }

        // Sampled (temp > 0 + presence_penalty > 0) determinism & sanity check on c=2
        {
            auto run_sampled = [&]() {
                eng->reset_all_slots();
                std::vector<std::vector<int32_t>> seq(2);
                std::vector<int32_t> cur(2, 0);
                ember::kern::SampleParams sp;
                sp.temperature = 0.7f;
                sp.top_k = 40;
                sp.top_p = 0.9f;
                sp.presence_penalty = 0.5f;
                for (uint32_t s = 0; s < 2; ++s) {
                    sp.seed = 9001ull + s;
                    auto pf = eng->prefill(s, prompt_toks[s], sp, true);
                    seq[s].push_back(pf.tokens[0]);
                    cur[s] = pf.tokens[0];
                }
                uint64_t r_idx = 0;
                while (seq[0].size() < 48 || seq[1].size() < 48) {
                    std::vector<ember::SpecSlotReq> sb;
                    for (uint32_t s = 0; s < 2; ++s) {
                        if (seq[s].size() < 48) {
                            ember::SpecSlotReq req;
                            req.slot = s;
                            req.token_id = cur[s];
                            req.sample = sp;
                            req.sample.seed = 100000ull + r_idx * 17ull + s;
                            req.update_seen = true;
                            sb.push_back(req);
                        }
                    }
                    auto sout = eng->speculative_step(sb);
                    for (const auto& r : sout.results) {
                        for (int32_t tid : r.emitted) {
                            if (seq[r.slot].size() < 48) seq[r.slot].push_back(tid);
                        }
                        cur[r.slot] = r.emitted.back();
                    }
                    ++r_idx;
                }
                return seq;
            };
            // legacy full-logits host path vs the GPU sparse-distribution path: same
            // Rng consumption, same filtered distributions -> identical tokens
            set_sparse_env(false);
            const auto t_l0 = std::chrono::steady_clock::now();
            auto run_legacy = run_sampled();
            const auto t_l1 = std::chrono::steady_clock::now();
            set_sparse_env(true);
            auto run_a = run_sampled();
            const auto t_s1 = std::chrono::steady_clock::now();
            auto run_b = run_sampled();
            if (run_a != run_b) {
                throw std::runtime_error("Sampled MTP non-deterministic across repeated runs");
            }
            if (run_a != run_legacy) {
                for (uint32_t s2 = 0; s2 < 2; ++s2) {
                    for (size_t i = 0; i < run_a[s2].size(); ++i) {
                        if (run_a[s2][i] != run_legacy[s2][i]) {
                            std::cerr << "  sparse/legacy mismatch slot=" << s2 << " pos=" << i
                                      << " legacy=" << run_legacy[s2][i]
                                      << " sparse=" << run_a[s2][i] << "\n";
                            break;
                        }
                    }
                }
                throw std::runtime_error("Sampled MTP: GPU sparse path != legacy host path");
            }
            std::cout << "[test_mtp] Sampled MTP (temp=0.7, top_k=40, top_p=0.9, pp=0.5) c=2 "
                         "48x2 tokens: sparse == legacy == repeat (legacy "
                      << std::fixed << std::setprecision(2)
                      << std::chrono::duration<double>(t_l1 - t_l0).count() << " s, sparse "
                      << std::chrono::duration<double>(t_s1 - t_l1).count() << " s)\n";
        }

        // Lossless chi-square on the real model (2 positions)
        if (chi2_trials > 0) {
            test_model_lossless_chi2(*eng, {prompt_toks[2], prompt_toks[3]}, chi2_trials);
        }
    }
}

// Diagnostic: plain greedy decode_step (full logits) vs greedy speculative_step with
// return_logits (verify-window logits), position by position on one engine.
void diag_greedy(const std::string& model_path, ember::KvType kv_type, double vram_cap_gib,
                 uint32_t n_tok) {
    ember::EngineConfig ecfg;
    ecfg.kv_type = kv_type;
    ecfg.max_slots = 2;
    ecfg.max_ctx_tokens = 4096;
    ecfg.max_batch = 16;
    ecfg.use_hip_graph = true;
    ecfg.enable_mtp = true;
    ecfg.mtp_max_draft = 3;
    ecfg.mtp_adaptive = false;
    ecfg.online_lfu = false;
    ecfg.enable_suffix_draft = false;
    ecfg.vram_cap_gib = vram_cap_gib;
    apply_model_opts(ecfg);
    auto eng = ember::Engine::open(model_path, ecfg);
    auto tok = ember::Tokenizer::from_gguf(eng->gguf());
    const std::string prompt_src = std::string(EMBER_SOURCE_DIR) + "/README.md";
    std::vector<int32_t> prompt;
    if (tok.add_bos() && tok.has_bos()) prompt.push_back(int32_t(tok.bos_id()));
    for (uint32_t id : tok.encode(load_text_slice(prompt_src, 0, 1200), true)) {
        prompt.push_back(int32_t(id));
    }
    const uint32_t V = eng->spec().vocab;
    std::cout << "[diag] hybrid=" << (eng->is_hybrid() ? "yes" : "no") << "\n";

    // Batch-invariance probes at one restored state (same input token everywhere).
    {
        const auto pf = eng->prefill(0, prompt, ember::kern::SampleParams{}, true);
        const int32_t x0 = pf.tokens[0];
        const ember::SlotSnapshot snap = eng->save_slot_snapshot(0, prompt);
        auto maxdiff = [&](const float* a, const float* b) {
            double m = 0.0;
            for (uint32_t i = 0; i < V; ++i) m = std::max(m, double(std::fabs(a[i] - b[i])));
            return m;
        };
        eng->restore_slot_snapshot(0, snap);
        const auto a = eng->decode_step({ember::SlotToken{0, x0, {}, true}}, true);
        eng->restore_slot_snapshot(0, snap);
        const auto a2 = eng->decode_step({ember::SlotToken{0, x0, {}, true}}, true);
        eng->restore_slot_snapshot(0, snap);
        eng->restore_slot_snapshot(1, snap);
        const auto b = eng->decode_step(
            {ember::SlotToken{0, x0, {}, true}, ember::SlotToken{1, x0, {}, true}}, true);
        std::cout << "[diag] decode M=1 repeat: max|dlogit|=" << maxdiff(a.logits.data(), a2.logits.data())
                  << "\n[diag] decode M=2 row0 vs M=1: max|dlogit|="
                  << maxdiff(a.logits.data(), b.logits.data())
                  << " row1 vs M=1: " << maxdiff(a.logits.data(), b.logits.data() + V) << "\n";
        for (int32_t d : {0, 1, 3}) {
            eng->reset_slot(1);
            eng->restore_slot_snapshot(0, snap);
            ember::SpecSlotReq req;
            req.slot = 0;
            req.token_id = x0;
            req.update_seen = true;
            req.draft_override = d;
            const auto so = eng->speculative_step({req}, /*return_logits=*/true);
            std::cout << "[diag] verify d=" << d << " (M=" << (d + 1) << ") row0 vs decode M=1: "
                      << "max|dlogit|=" << maxdiff(a.logits.data(), so.results[0].target_logits.data())
                      << "\n";
        }
        eng->reset_all_slots();
    }

    // A: plain greedy with logits
    std::vector<int32_t> ref;
    std::vector<std::vector<float>> ref_logits;
    {
        auto pf = eng->prefill(0, prompt, ember::kern::SampleParams{}, true);
        int32_t cur = pf.tokens[0];
        ref.push_back(cur);
        for (uint32_t g = 1; g < n_tok; ++g) {
            ember::SlotToken st{0, cur, {}, true};
            auto o = eng->decode_step({st}, true);
            ref_logits.push_back(o.logits);
            int32_t am = int32_t(std::max_element(o.logits.begin(), o.logits.end()) -
                                 o.logits.begin());
            if (am != o.tokens[0]) {
                std::cout << "[diag] step " << g << ": decode_step token " << o.tokens[0]
                          << " != host argmax " << am << "\n";
            }
            cur = o.tokens[0];
            ref.push_back(cur);
        }
        eng->reset_slot(0);
    }
    // B: MTP greedy with verify logits; logits row j of a round predicts position base+j
    {
        auto pf = eng->prefill(0, prompt, ember::kern::SampleParams{}, true);
        int32_t cur = pf.tokens[0];
        size_t pos = 1; // index into ref of the next token to be produced
        uint32_t rounds = 0;
        while (pos < n_tok) {
            ember::SpecSlotReq req;
            req.slot = 0;
            req.token_id = cur;
            req.update_seen = true;
            req.draft_override = 3;
            auto so = eng->speculative_step({req}, /*return_logits=*/true);
            const auto& r = so.results[0];
            ++rounds;
            for (size_t j = 0; j < r.emitted.size() && pos < n_tok; ++j, ++pos) {
                const float* tl = r.target_logits.data() + j * V;
                const std::vector<float>& dl = ref_logits[pos - 1];
                double mad = 0.0;
                for (uint32_t i = 0; i < V; ++i) mad = std::max(mad, double(std::fabs(tl[i] - dl[i])));
                std::vector<float> srt(dl);
                std::partial_sort(srt.begin(), srt.begin() + 2, srt.end(), std::greater<float>());
                if (r.emitted[j] != ref[pos] || mad > 0.0) {
                    std::cout << "[diag] pos " << pos << " round " << rounds << " row " << j
                              << ": mtp=" << r.emitted[j] << " ref=" << ref[pos]
                              << " max|dlogit|=" << mad << " ref top2 gap=" << (srt[0] - srt[1])
                              << (r.emitted[j] != ref[pos] ? "  <-- TOKEN MISMATCH" : "") << "\n";
                }
                if (r.emitted[j] != ref[pos]) {
                    std::cout << "[diag] stop at first token mismatch\n";
                    return;
                }
            }
            cur = r.emitted.back();
        }
        std::cout << "[diag] " << n_tok << " tokens identical in " << rounds << " rounds\n";
    }
}

// Diagnostic: decode_step batch invariance (M=1 vs M=2 identical slots), no MTP.
void diag_batch(const std::string& model_path, ember::KvType kv_type, double vram_cap_gib) {
    ember::EngineConfig ecfg;
    ecfg.kv_type = kv_type;
    ecfg.max_slots = 2;
    ecfg.max_ctx_tokens = 1024;
    ecfg.max_batch = 16;
    ecfg.use_hip_graph = true;
    ecfg.online_lfu = false;
    ecfg.vram_cap_gib = vram_cap_gib;
    apply_model_opts(ecfg);
    auto eng = ember::Engine::open(model_path, ecfg);
    const uint32_t V = eng->spec().vocab;
    std::vector<int32_t> prompt;
    for (uint32_t i = 0; i < 40; ++i) prompt.push_back(int32_t((i * 7919u + 13u) % V));
    const auto pf = eng->prefill(0, prompt, ember::kern::SampleParams{}, true);
    const int32_t x0 = pf.tokens[0];
    const ember::SlotSnapshot snap = eng->save_slot_snapshot(0, prompt);
    eng->restore_slot_snapshot(0, snap);
    const auto a = eng->decode_step({ember::SlotToken{0, x0, {}, true}}, true);
    eng->restore_slot_snapshot(0, snap);
    eng->restore_slot_snapshot(1, snap);
    const auto b = eng->decode_step(
        {ember::SlotToken{0, x0, {}, true}, ember::SlotToken{1, x0, {}, true}}, true);
    double m = 0.0, mx = 0.0;
    for (uint32_t i = 0; i < V; ++i) {
        m = std::max(m, double(std::fabs(a.logits[i] - b.logits[i])));
        mx = std::max(mx, double(std::fabs(a.logits[i])));
    }
    std::cout << "[diag-batch] hybrid=" << (eng->is_hybrid() ? "yes" : "no")
              << " decode M=2 row0 vs M=1: max|dlogit|=" << m << " (max|logit|=" << mx << ")\n";
}

// Diagnostic: legacy vs sparse speculative_step in lockstep (same state every round).
void diag_sparse_legacy(const std::string& model_path, ember::KvType kv_type, double vram_cap_gib,
                        uint32_t n_tok) {
    ember::EngineConfig ecfg;
    ecfg.kv_type = kv_type;
    ecfg.max_slots = 4;
    ecfg.max_ctx_tokens = 16384;
    ecfg.max_batch = 16;
    ecfg.use_hip_graph = true;
    ecfg.enable_mtp = true;
    ecfg.mtp_max_draft = 3;
    ecfg.mtp_adaptive = false;
    ecfg.online_lfu = false;
    ecfg.vram_cap_gib = vram_cap_gib;
    apply_model_opts(ecfg);
    auto eng = ember::Engine::open(model_path, ecfg);
    auto tok = ember::Tokenizer::from_gguf(eng->gguf());
    const uint32_t V = eng->spec().vocab;
    const std::string prompt_src = std::string(EMBER_SOURCE_DIR) + "/README.md";
    ember::kern::SampleParams sp;
    sp.temperature = 0.7f;
    sp.top_k = 40;
    sp.top_p = 0.9f;
    sp.presence_penalty = 0.5f;
    std::vector<std::vector<int32_t>> pt(2), seq(2);
    std::vector<int32_t> cur(2);
    for (uint32_t s2 = 0; s2 < 2; ++s2) {
        if (tok.add_bos() && tok.has_bos()) pt[s2].push_back(int32_t(tok.bos_id()));
        for (uint32_t id : tok.encode(load_text_slice(prompt_src, s2 == 0 ? 0 : 1200, 1200), true)) {
            pt[s2].push_back(int32_t(id));
        }
        ember::kern::SampleParams p0 = sp;
        p0.seed = 9001ull + s2;
        cur[s2] = eng->prefill(s2, pt[s2], p0, true).tokens[0];
        seq[s2] = pt[s2];
    }
    // whole-run reproducibility first: legacy x2, sparse x2 from a fresh prefill
    {
        auto whole = [&](bool sparse) {
            set_sparse_env(sparse);
            eng->reset_all_slots();
            std::vector<std::vector<int32_t>> out(2);
            std::vector<int32_t> c(2);
            for (uint32_t s2 = 0; s2 < 2; ++s2) {
                ember::kern::SampleParams p0 = sp;
                p0.seed = 9001ull + s2;
                c[s2] = eng->prefill(s2, pt[s2], p0, true).tokens[0];
                out[s2].push_back(c[s2]);
            }
            uint64_t r_idx = 0;
            while (out[0].size() < n_tok || out[1].size() < n_tok) {
                std::vector<ember::SpecSlotReq> sb;
                for (uint32_t s2 = 0; s2 < 2; ++s2) {
                    if (out[s2].size() >= n_tok) continue;
                    ember::SpecSlotReq req;
                    req.slot = s2;
                    req.token_id = c[s2];
                    req.sample = sp;
                    req.sample.seed = 100000ull + r_idx * 17ull + s2;
                    req.update_seen = true;
                    sb.push_back(req);
                }
                const auto so = eng->speculative_step(sb);
                for (const auto& r : so.results) {
                    for (int32_t t : r.emitted) {
                        if (out[r.slot].size() < n_tok) out[r.slot].push_back(t);
                    }
                    c[r.slot] = r.emitted.back();
                }
                ++r_idx;
            }
            return out;
        };
        const auto l1 = whole(false), l2 = whole(false), s1 = whole(true), s2v = whole(true);
        auto first_diff = [&](const std::vector<std::vector<int32_t>>& a,
                              const std::vector<std::vector<int32_t>>& b) {
            for (uint32_t q = 0; q < 2; ++q) {
                for (size_t i = 0; i < a[q].size(); ++i) {
                    if (a[q][i] != b[q][i]) return "slot " + std::to_string(q) + " pos " + std::to_string(i);
                }
            }
            return std::string("identical");
        };
        std::cout << "[diag-sl] whole-run: legacy1 vs legacy2: " << first_diff(l1, l2)
                  << "; sparse1 vs sparse2: " << first_diff(s1, s2v)
                  << "; legacy1 vs sparse1: " << first_diff(l1, s1) << "\n";
        eng->reset_all_slots();
        for (uint32_t s2 = 0; s2 < 2; ++s2) {
            ember::kern::SampleParams p0 = sp;
            p0.seed = 9001ull + s2;
            cur[s2] = eng->prefill(s2, pt[s2], p0, true).tokens[0];
        }
    }
    uint32_t rounds = 0, diverged = 0;
    while (seq[0].size() < pt[0].size() + n_tok) {
        std::vector<ember::SpecSlotReq> sb(2);
        for (uint32_t s2 = 0; s2 < 2; ++s2) {
            sb[s2].slot = s2;
            sb[s2].token_id = cur[s2];
            sb[s2].sample = sp;
            sb[s2].sample.seed = 100000ull + rounds * 17ull + s2;
            sb[s2].update_seen = true;
        }
        std::vector<ember::SlotSnapshot> snaps;
        for (uint32_t s2 = 0; s2 < 2; ++s2) snaps.push_back(eng->save_slot_snapshot(s2, seq[s2]));
        set_sparse_env(false);
        const auto L = eng->speculative_step(sb, /*return_logits=*/true);
        for (uint32_t s2 = 0; s2 < 2; ++s2) eng->restore_slot_snapshot(s2, snaps[s2]);
        set_sparse_env(true);
        const auto S = eng->speculative_step(sb);
        for (uint32_t s2 = 0; s2 < 2; ++s2) {
            const auto& l = L.results[s2];
            const auto& r = S.results[s2];
            if (l.emitted != r.emitted) {
                ++diverged;
                std::cout << "[diag-sl] round " << rounds << " slot " << s2 << ": legacy=[";
                for (auto t : l.emitted) std::cout << t << " ";
                std::cout << "] sparse=[";
                for (auto t : r.emitted) std::cout << t << " ";
                std::cout << "] drafted=" << l.drafted << "/" << r.drafted << "\n";
                // GPU kernel view of the same rows: run sample_sparse_dist on the legacy logits
                {
                    auto dev = ember::rt::Device::open(0);
                    auto stv = dev->make_stream();
                    const uint32_t R = 2u * l.drafted + 1u; // q rows then p rows
                    std::vector<float> rows(size_t(R) * V);
                    std::vector<ember::kern::SampleParams> pa(R, sp);
                    std::vector<ember::kern::SparseDistRowMeta> meta(R);
                    for (uint32_t i = 0; i < l.drafted; ++i) {
                        std::memcpy(rows.data() + size_t(i) * V, l.draft_logits.data() + size_t(i) * V, size_t(V) * 4);
                    }
                    for (uint32_t i = 0; i <= l.drafted; ++i) {
                        std::memcpy(rows.data() + size_t(l.drafted + i) * V,
                                    l.target_logits.data() + size_t(i) * V, size_t(V) * 4);
                    }
                    // drafts: emitted tokens while accepted (enough for the rows before the split)
                    for (uint32_t r2 = 0; r2 < R; ++r2) {
                        const uint32_t i = r2 < l.drafted ? r2 : r2 - l.drafted;
                        meta[r2].seen_slot = 0;
                        meta[r2].n_extra = std::min<uint32_t>(i, uint32_t(l.emitted.size()));
                        for (uint32_t j = 0; j < meta[r2].n_extra; ++j) meta[r2].extra[j] = l.emitted[j];
                    }
                    auto b_l = dev->alloc(rows.size() * 4, "dl", ember::rt::MemClass::Workspace);
                    auto b_s = dev->alloc(size_t(V) * 4, "ds", ember::rt::MemClass::Workspace);
                    auto b_p = dev->alloc(pa.size() * sizeof(ember::kern::SampleParams), "dp", ember::rt::MemClass::Workspace);
                    auto b_m = dev->alloc(meta.size() * sizeof(ember::kern::SparseDistRowMeta), "dm", ember::rt::MemClass::Workspace);
                    auto b_w = dev->alloc(ember::kern::sample_ws_bytes(R, V), "dw", ember::rt::MemClass::Workspace);
                    auto b_o = dev->alloc(ember::kern::sparse_dist_out_capacity(R), "do", ember::rt::MemClass::Workspace);
                    dev->memcpy_h2d(b_l.dev, rows.data(), rows.size() * 4);
                    dev->memcpy_h2d(b_s.dev, snaps[s2].seen_counts.data(), size_t(V) * 4);
                    dev->memcpy_h2d(b_p.dev, pa.data(), pa.size() * sizeof(ember::kern::SampleParams));
                    dev->memcpy_h2d(b_m.dev, meta.data(), meta.size() * sizeof(ember::kern::SparseDistRowMeta));
                    ember::kern::sample_sparse_dist(*dev, stv, b_l.dev, b_s.dev, b_p.dev, b_m.dev, b_w.dev, b_o.dev, R, V);
                    const uint64_t ob = ember::kern::sparse_dist_out_bytes(pa.data(), R, V);
                    std::vector<uint8_t> out(ob);
                    dev->memcpy_d2h(out.data(), b_o.dev, ob, stv);
                    dev->sync_stream(stv);
                    const auto* hdr = reinterpret_cast<const ember::kern::SparseDistHeader*>(out.data());
                    const auto* ent = reinterpret_cast<const ember::kern::SparseDistEntry*>(out.data() + R * sizeof(ember::kern::SparseDistHeader));
                    uint64_t off = 0;
                    std::vector<int32_t> seen_h = snaps[s2].seen_counts;
                    for (uint32_t r2 = 0; r2 < R; ++r2) {
                        const ember::spec::SparseDist g = ember::spec::sparse_from_gpu(hdr[r2], ent + off, sp);
                        off += ember::kern::sparse_dist_k_eff(sp, V);
                        std::vector<int32_t> sh = seen_h;
                        for (uint32_t j = 0; j < meta[r2].n_extra; ++j) sh[size_t(meta[r2].extra[j])] += 1;
                        const float* src = rows.data() + size_t(r2) * V;
                        const auto dref = ember::spec::sparse_from_dense(ember::spec::filtered_probs(src, sh.data(), V, sp));
                        double mdp = 0.0;
                        bool same_ids = g.ids == dref.ids;
                        if (same_ids) for (size_t j = 0; j < g.size(); ++j) mdp = std::max(mdp, std::fabs(g.probs[j] - dref.probs[j]));
                        std::cout << "    gpu " << (r2 < l.drafted ? "q" : "p") << (r2 < l.drafted ? r2 : r2 - l.drafted)
                                  << ": gpu support=" << g.size() << " ref support=" << dref.size()
                                  << " same_ids=" << same_ids << " max|dp|=" << mdp << " ids:";
                        for (size_t j = 0; j < g.size() && j < 8; ++j) std::cout << " " << g.ids[j] << ":" << g.probs[j];
                        std::cout << " | ref:";
                        for (size_t j = 0; j < dref.size() && j < 8; ++j) std::cout << " " << dref.ids[j] << ":" << dref.probs[j];
                        std::cout << "\n";
                    }
                    dev->free(b_l); dev->free(b_s); dev->free(b_p); dev->free(b_m); dev->free(b_w); dev->free(b_o);
                    dev->destroy_stream(stv);
                }
                // recompute the dists of each verify row from the legacy logits + seen counts
                std::vector<int32_t> seen = snaps[s2].seen_counts;
                for (uint32_t i = 0; i <= l.drafted && i < l.emitted.size() + 1; ++i) {
                    const float* row = l.target_logits.data() + size_t(i) * V;
                    const auto pd = ember::spec::filtered_probs(row, seen.data(), V, sp);
                    const auto ps = ember::spec::sparse_from_dense(pd);
                    // cumulative mass at the cut, in candidate (prob desc) order
                    std::vector<double> sorted(ps.probs);
                    std::sort(sorted.begin(), sorted.end(), std::greater<double>());
                    // top-p cut margin: min_j |cum_j - top_p| over the descending walk
                    double cum = 0.0, margin = 1.0;
                    {
                        std::vector<float> sc(V);
                        for (uint32_t v = 0; v < V; ++v) {
                            float x = row[v];
                            if (seen[v] > 0) x -= sp.presence_penalty;
                            sc[v] = x / sp.temperature;
                        }
                        const float mx = *std::max_element(sc.begin(), sc.end());
                        double tot = 0.0;
                        for (uint32_t v = 0; v < V; ++v) tot += std::exp(double(sc[v]) - double(mx));
                        std::vector<double> pr(V);
                        for (uint32_t v = 0; v < V; ++v) pr[v] = std::exp(double(sc[v]) - double(mx)) / tot;
                        std::sort(pr.begin(), pr.end(), std::greater<double>());
                        for (uint32_t j = 0; j < 40; ++j) {
                            cum += pr[j];
                            margin = std::min(margin, std::fabs(cum - double(sp.top_p)));
                        }
                    }
                    std::cout << "    row " << i << ": support=" << ps.size()
                              << " top-p margin=" << margin;
                    if (i < l.drafted) {
                        const float* qrow = l.draft_logits.data() + size_t(i) * V;
                        const auto qd = ember::spec::filtered_probs(qrow, seen.data(), V, sp);
                        const int32_t x = i < l.emitted.size() ? l.emitted[i] : -1;
                        std::cout << " draft-row q support="
                                  << ember::spec::sparse_from_dense(qd).size();
                        (void)x;
                    }
                    std::cout << "\n";
                    if (i < l.emitted.size()) seen[size_t(l.emitted[i])] += 1;
                }
            }
        }
        // continue from the sparse result (the engine state is the sparse one)
        for (uint32_t s2 = 0; s2 < 2; ++s2) {
            const auto& r = S.results[s2];
            seq[s2].push_back(cur[s2]);
            for (size_t j = 0; j + 1 < r.emitted.size(); ++j) seq[s2].push_back(r.emitted[j]);
            cur[s2] = r.emitted.back();
        }
        ++rounds;
    }
    std::cout << "[diag-sl] " << rounds << " rounds, " << diverged << " slot-rounds diverged\n";
}

// Interleaved A/B decode throughput: plain decode_step vs stochastic MTP.
void run_stochastic_bench(const std::string& model_path, const std::string& mtp_model_path,
                          ember::KvType kv_type, double vram_cap_gib, const std::string& json_out,
                          uint32_t gen_tokens) {
    // Thinking-mode prompts (Qwen chat format, open <think>); #0 is the discarded warm-up.
    const std::vector<std::string> questions = {
        "Explain how a hash map handles collisions.",
        "Write a Python function that merges overlapping intervals, then explain its time and "
        "space complexity.",
        "Why does the sky look blue at noon and red at sunset? Explain the physics step by step.",
        "Prove that the square root of 2 is irrational, then generalise the argument to the "
        "square root of any prime.",
        "Design a rate limiter for a public REST API. Compare token bucket, leaky bucket and "
        "sliding window, and pick one.",
        "A train leaves a station at 3 pm at 80 km/h; a second train leaves the same station at "
        "4 pm at 100 km/h on a parallel track. When and where does the second catch the first?",
        "Summarise the causes and the consequences of the 2008 financial crisis for a student.",
    };
    ember::EngineConfig ecfg;
    ecfg.kv_type = kv_type;
    ecfg.max_slots = 1;
    ecfg.max_ctx_tokens = 4096;
    ecfg.max_batch = 16;
    ecfg.use_hip_graph = true;
    ecfg.enable_mtp = true;
    ecfg.mtp_model_path = mtp_model_path;
    ecfg.mtp_max_draft = 3;
    ecfg.mtp_adaptive = false;
    ecfg.online_lfu = false; // static residency: no drift across interleaved cells
    ecfg.vram_cap_gib = vram_cap_gib;
    apply_model_opts(ecfg);
    auto eng = ember::Engine::open(model_path, ecfg);
    auto tok = ember::Tokenizer::from_gguf(eng->gguf());

    std::vector<std::vector<int32_t>> prompts;
    for (const auto& q : questions) {
        const std::string text =
            "<|im_start|>user\n" + q + "<|im_end|>\n<|im_start|>assistant\n<think>\n";
        std::vector<int32_t> ids;
        for (uint32_t id : tok.encode(text, /*parse_special=*/true)) ids.push_back(int32_t(id));
        prompts.push_back(std::move(ids));
    }

    ember::kern::SampleParams sp;
    sp.temperature = 1.0f;
    sp.top_p = 0.95f;
    sp.top_k = 20;

    struct Arm {
        const char* name;
        int32_t d;   // -1 = plain decode_step
        bool sparse; // GPU sparse path (else legacy host path)
    };
    const std::vector<Arm> arms = {{"plain", -1, true},
                                   {"mtp_d2_sparse", 2, true},
                                   {"mtp_d3_sparse", 3, true},
                                   {"mtp_d3_legacy", 3, false}};
    struct Cell {
        double prefill_s = 0.0, decode_s = 0.0;
        uint64_t tokens = 0, rounds = 0, drafted = 0, accepted = 0;
    };
    std::vector<std::vector<Cell>> cells(prompts.size(), std::vector<Cell>(arms.size()));

    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        for (size_t ai0 = 0; ai0 < arms.size(); ++ai0) {
            const size_t ai = (ai0 + pi) % arms.size(); // rotate the arm order per prompt
            const Arm& arm = arms[ai];
            set_sparse_env(arm.sparse);
            eng->reset_all_slots();
            Cell c;
            ember::kern::SampleParams psp = sp;
            psp.seed = mix_step_seed(0xBE4C4000ull + pi * 131ull + ai, 0);
            const auto tp0 = std::chrono::steady_clock::now();
            const auto pf = eng->prefill(0, prompts[pi], psp, true);
            const auto tp1 = std::chrono::steady_clock::now();
            int32_t cur = pf.tokens[0];
            uint64_t produced = 1;
            uint64_t step = 1;
            while (produced < gen_tokens) {
                if (arm.d < 0) {
                    ember::SlotToken st{0, cur, sp, true};
                    st.sample.seed = mix_step_seed(0x9000ull + pi * 977ull + ai, step++);
                    cur = eng->decode_step({st}).tokens[0];
                    ++produced;
                } else {
                    ember::SpecSlotReq req;
                    req.slot = 0;
                    req.token_id = cur;
                    req.sample = sp;
                    req.sample.seed = mix_step_seed(0x9000ull + pi * 977ull + ai, step++);
                    req.update_seen = true;
                    req.draft_override = arm.d;
                    const auto so = eng->speculative_step({req});
                    const auto& r = so.results[0];
                    ++c.rounds;
                    c.drafted += r.drafted;
                    c.accepted += r.accepted;
                    produced += r.emitted.size();
                    cur = r.emitted.back();
                }
            }
            const auto tp2 = std::chrono::steady_clock::now();
            c.prefill_s = std::chrono::duration<double>(tp1 - tp0).count();
            c.decode_s = std::chrono::duration<double>(tp2 - tp1).count();
            c.tokens = produced - 1; // tokens produced by the decode loop
            cells[pi][ai] = c;
            std::cout << "[bench] prompt#" << pi << (pi == 0 ? " (warm-up, discarded)" : "")
                      << " " << arm.name << ": " << c.tokens << " tok in " << std::fixed
                      << std::setprecision(3) << c.decode_s << " s = " << std::setprecision(2)
                      << double(c.tokens) / c.decode_s << " tok/s";
            if (arm.d >= 0) {
                std::cout << " acc=" << c.accepted << "/" << c.drafted << " tok/rnd="
                          << double(c.tokens) / double(std::max<uint64_t>(1, c.rounds));
            }
            std::cout << "\n";
        }
    }
    set_sparse_env(true);

    std::ofstream js(json_out);
    if (!js) throw std::runtime_error("cannot write " + json_out);
    js << std::setprecision(6);
    js << "{\n  \"benchmark\": \"stochastic_mtp_native_7900xtx\",\n"
       << "  \"env\": \"native\",\n  \"gpu\": \"AMD Radeon RX 7900 XTX (gfx1100)\",\n"
       << "  \"model\": \"" << model_path << "\",\n"
       << "  \"kv_type\": \"" << ember::kv_type_name(kv_type) << "\",\n"
       << "  \"vram_cap_gib\": " << vram_cap_gib << ",\n"
       << "  \"hybrid\": " << (eng->is_hybrid() ? "true" : "false") << ",\n"
       << "  \"online_lfu\": false,\n"
       << "  \"sampling\": {\"temperature\": 1.0, \"top_p\": 0.95, \"top_k\": 20, "
          "\"presence_penalty\": 0.0},\n"
       << "  \"gen_tokens_per_cell\": " << gen_tokens << ",\n"
       << "  \"method\": \"one engine (MTP loaded); per prompt every arm runs once, arm order "
          "rotated per prompt; prefill excluded from decode time; prompt #0 is a discarded "
          "warm-up; no prompt repeated inside a cell; mtp_d3_legacy = EMBER_SPEC_SPARSE=0 "
          "(full [M][V] logits D2H + CPU filtered_probs)\",\n"
       << "  \"cells\": [\n";
    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            const Cell& c = cells[pi][ai];
            js << "    {\"prompt\": " << pi << ", \"warmup\": " << (pi == 0 ? "true" : "false")
               << ", \"arm\": \"" << arms[ai].name << "\", \"prompt_tokens\": "
               << prompts[pi].size() << ", \"prefill_s\": " << c.prefill_s
               << ", \"decode_tokens\": " << c.tokens << ", \"decode_s\": " << c.decode_s
               << ", \"decode_tok_s\": " << double(c.tokens) / c.decode_s
               << ", \"rounds\": " << c.rounds << ", \"drafted\": " << c.drafted
               << ", \"accepted\": " << c.accepted << "}";
            js << ((pi + 1 == prompts.size() && ai + 1 == arms.size()) ? "\n" : ",\n");
        }
    }
    js << "  ],\n  \"summary\": {\n";
    double base_tps = 0.0;
    for (size_t ai = 0; ai < arms.size(); ++ai) {
        double ntok = 0.0, sec = 0.0, dr = 0.0, ac = 0.0, rn = 0.0;
        for (size_t pi = 1; pi < prompts.size(); ++pi) {
            ntok += double(cells[pi][ai].tokens);
            sec += cells[pi][ai].decode_s;
            dr += double(cells[pi][ai].drafted);
            ac += double(cells[pi][ai].accepted);
            rn += double(cells[pi][ai].rounds);
        }
        const double tps = ntok / sec;
        if (ai == 0) base_tps = tps;
        js << "    \"" << arms[ai].name << "\": {\"decode_tok_s\": " << tps
           << ", \"speedup_vs_plain\": " << tps / base_tps
           << ", \"accept_rate\": " << (dr > 0.0 ? ac / dr : 0.0)
           << ", \"tok_per_round\": " << (rn > 0.0 ? ntok / rn : 0.0) << "}"
           << (ai + 1 == arms.size() ? "\n" : ",\n");
        std::cout << "[bench] " << arms[ai].name << ": " << std::fixed << std::setprecision(2)
                  << tps << " tok/s (x" << std::setprecision(3) << tps / base_tps << ")"
                  << (dr > 0.0 ? " accept=" + std::to_string(ac / dr) : std::string()) << "\n";
    }
    js << "  }\n}\n";
    std::cout << "[bench] wrote " << json_out << "\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string model_path;
        std::string mtp_model_path;
        const char* f_env = std::getenv("EMBER_TEST_MTP_GGUF");
        std::string flash_mtp_path = (f_env && *f_env) ? std::string(f_env) : std::string();
        ember::KvType kv_type = ember::KvType::NVFP4;
        uint32_t solo_tokens = 1024;
        uint32_t batch_tokens = 256;
        double vram_cap_gib = 0.0;
        uint32_t chi2_trials = 2000;
        std::string bench_json;
        uint32_t bench_tokens = 256;
        uint32_t diag_tokens = 0;
        bool diag_batch_mode = false;
        uint32_t diag_sl_tokens = 0;

        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--model" && i + 1 < argc) {
                model_path = argv[++i];
            } else if (a == "--mtp-model" && i + 1 < argc) {
                mtp_model_path = argv[++i];
            } else if (a == "--flash-mtp" && i + 1 < argc) {
                flash_mtp_path = argv[++i];
            } else if (a == "--tokens" && i + 1 < argc) {
                solo_tokens = uint32_t(std::stoul(argv[++i]));
            } else if (a == "--batch-tokens" && i + 1 < argc) {
                batch_tokens = uint32_t(std::stoul(argv[++i]));
            } else if (a == "--vram-cap-gib" && i + 1 < argc) {
                vram_cap_gib = std::stod(argv[++i]);
            } else if (a == "--chi2-trials" && i + 1 < argc) {
                chi2_trials = uint32_t(std::stoul(argv[++i]));
            } else if (a == "--mtp-draft-vocab" && i + 1 < argc) {
                g_mtp_draft_vocab = uint32_t(std::stoul(argv[++i]));
            } else if (a == "--ngram-table" && i + 1 < argc) {
                g_ngram_table = argv[++i];
            } else if (a == "--bench-json" && i + 1 < argc) {
                bench_json = argv[++i];
            } else if (a == "--bench-tokens" && i + 1 < argc) {
                bench_tokens = uint32_t(std::stoul(argv[++i]));
            } else if (a == "--diag-sparse-legacy" && i + 1 < argc) {
                diag_sl_tokens = uint32_t(std::stoul(argv[++i]));
            } else if (a == "--diag-batch") {
                diag_batch_mode = true;
            } else if (a == "--diag-greedy" && i + 1 < argc) {
                diag_tokens = uint32_t(std::stoul(argv[++i]));
            } else if (a == "--kv-type" && i + 1 < argc) {
                const std::string k = argv[++i];
                if (k == "bf16") kv_type = ember::KvType::BF16;
                else if (k == "q8") kv_type = ember::KvType::Q8;
                else if (k == "nvfp4") kv_type = ember::KvType::NVFP4;
                else throw std::runtime_error("unknown kv_type: " + k);
            } else {
                throw std::runtime_error("unknown arg: " + a);
            }
        }

        test_spec_sampling_chi2();
        test_sparse_sampler_cpu();
        if (diag_sl_tokens > 0) {
            diag_sparse_legacy(model_path, kv_type, vram_cap_gib, diag_sl_tokens);
            return 0;
        }
        if (diag_batch_mode) {
            diag_batch(model_path, kv_type, vram_cap_gib);
            return 0;
        }
        if (diag_tokens > 0) {
            diag_greedy(model_path, kv_type, vram_cap_gib, diag_tokens);
            return 0;
        }
        if (!bench_json.empty()) {
            if (model_path.empty()) throw std::runtime_error("--bench-json needs --model");
            run_stochastic_bench(model_path, mtp_model_path, kv_type, vram_cap_gib, bench_json,
                                 bench_tokens);
            std::cout << "[test_mtp] BENCH DONE\n";
            return 0;
        }
        test_standalone_flash_mtp_loader(flash_mtp_path);
        if (!model_path.empty()) {
            test_model_mtp_identity(model_path, mtp_model_path, kv_type, solo_tokens, batch_tokens,
                                    vram_cap_gib, chi2_trials);
        }

        std::cout << "[test_mtp] ALL CHECKS PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[test_mtp] FAIL: " << e.what() << "\n";
        return 1;
    }
}
