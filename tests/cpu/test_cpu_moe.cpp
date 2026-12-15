// ember — Unit parity & throughput benchmark for Phase 4 CPU cold-expert MoE engine.
#include "ember/cpu_moe.h"
#include "ember/quant.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace ember;
using namespace ember::cpu;

uint16_t f32_to_f16(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int exp = int((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t man = bits & 0x7FFFFFu;
    if (exp <= 0) return uint16_t(sign);
    if (exp >= 31) return uint16_t(sign | 0x7BFFu);
    return uint16_t(sign | (uint32_t(exp) << 10) | (man >> 13));
}

uint16_t f32_to_bf16(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, 4);
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    return uint16_t(bits >> 16);
}

std::vector<uint8_t> make_random_weights(GgmlType type, uint32_t N, uint32_t K, std::mt19937& rng) {
    const auto& ti = ggml_type_info(type);
    const uint64_t row_bytes = (uint64_t(K) / ti.block_size) * ti.type_size;
    std::vector<uint8_t> buf(size_t(N) * row_bytes);

    if (type == GgmlType::NVFP4) {
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_int_distribution<int> scale_dist(16, 80); // safe finite UE4M3
        auto* blks = reinterpret_cast<block_nvfp4*>(buf.data());
        const size_t nblk = buf.size() / sizeof(block_nvfp4);
        for (size_t i = 0; i < nblk; ++i) {
            for (int s = 0; s < 4; ++s) blks[i].d[s] = uint8_t(scale_dist(rng));
            for (int j = 0; j < 32; ++j) blks[i].qs[j] = uint8_t(byte_dist(rng));
        }
    } else if (type == GgmlType::Q8_0) {
        std::uniform_int_distribution<int> q_dist(-128, 127);
        std::uniform_real_distribution<float> d_dist(0.002f, 0.03f);
        auto* blks = reinterpret_cast<block_q8_0*>(buf.data());
        const size_t nblk = buf.size() / sizeof(block_q8_0);
        for (size_t i = 0; i < nblk; ++i) {
            blks[i].d = f32_to_f16(d_dist(rng));
            for (int j = 0; j < 32; ++j) blks[i].qs[j] = int8_t(q_dist(rng));
        }
    } else if (type == GgmlType::Q4_K) {
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_real_distribution<float> d_dist(0.001f, 0.02f);
        auto* blks = reinterpret_cast<block_q4_K*>(buf.data());
        const size_t nblk = buf.size() / sizeof(block_q4_K);
        for (size_t i = 0; i < nblk; ++i) {
            blks[i].d = f32_to_f16(d_dist(rng));
            blks[i].dmin = f32_to_f16(d_dist(rng));
            for (int j = 0; j < 12; ++j) blks[i].scales[j] = uint8_t(byte_dist(rng));
            for (int j = 0; j < 128; ++j) blks[i].qs[j] = uint8_t(byte_dist(rng));
        }
    } else if (type == GgmlType::Q5_K) {
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_real_distribution<float> d_dist(0.001f, 0.02f);
        auto* blks = reinterpret_cast<block_q5_K*>(buf.data());
        const size_t nblk = buf.size() / sizeof(block_q5_K);
        for (size_t i = 0; i < nblk; ++i) {
            blks[i].d = f32_to_f16(d_dist(rng));
            blks[i].dmin = f32_to_f16(d_dist(rng));
            for (int j = 0; j < 12; ++j) blks[i].scales[j] = uint8_t(byte_dist(rng));
            for (int j = 0; j < 32; ++j) blks[i].qh[j] = uint8_t(byte_dist(rng));
            for (int j = 0; j < 128; ++j) blks[i].qs[j] = uint8_t(byte_dist(rng));
        }
    } else if (type == GgmlType::Q6_K) {
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_int_distribution<int> sc_dist(-127, 127);
        std::uniform_real_distribution<float> d_dist(0.001f, 0.02f);
        auto* blks = reinterpret_cast<block_q6_K*>(buf.data());
        const size_t nblk = buf.size() / sizeof(block_q6_K);
        for (size_t i = 0; i < nblk; ++i) {
            for (int j = 0; j < 128; ++j) blks[i].ql[j] = uint8_t(byte_dist(rng));
            for (int j = 0; j < 64; ++j) blks[i].qh[j] = uint8_t(byte_dist(rng));
            for (int j = 0; j < 16; ++j) blks[i].scales[j] = int8_t(sc_dist(rng));
            blks[i].d = f32_to_f16(d_dist(rng));
        }
    } else if (type == GgmlType::MXFP4) {
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_int_distribution<int> exp_dist(118, 127); // safe E8M0 exponents
        auto* blks = reinterpret_cast<block_mxfp4*>(buf.data());
        const size_t nblk = buf.size() / sizeof(block_mxfp4);
        for (size_t i = 0; i < nblk; ++i) {
            blks[i].e = uint8_t(exp_dist(rng));
            for (int j = 0; j < 16; ++j) blks[i].qs[j] = uint8_t(byte_dist(rng));
        }
    } else if (type == GgmlType::IQ4_NL || type == GgmlType::IQ4_XS ||
               type == GgmlType::Q2_0 || type == GgmlType::IQ2_S ||
               type == GgmlType::IQ3_XXS || type == GgmlType::IQ3_S ||
               type == GgmlType::IQ2_XXS || type == GgmlType::IQ2_XS ||
               type == GgmlType::IQ1_S) {
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_real_distribution<float> d_dist(0.001f, 0.02f);
        const size_t nblk = buf.size() / ti.type_size;
        for (size_t i = 0; i < nblk; ++i) {
            uint8_t* b = buf.data() + i * ti.type_size;
            const uint16_t d = f32_to_f16(d_dist(rng));
            std::memcpy(b, &d, 2);
            for (uint32_t j = 2; j < ti.type_size; ++j) b[j] = uint8_t(byte_dist(rng));
        }
    } else if (type == GgmlType::IQ1_M) {
        // no leading d: the fp16 super-scale is the top nibble of the 4 uint16 scale words
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_real_distribution<float> d_dist(0.001f, 0.02f);
        const size_t nblk = buf.size() / ti.type_size;
        for (size_t i = 0; i < nblk; ++i) {
            uint8_t* b = buf.data() + i * ti.type_size;
            for (uint32_t j = 0; j < ti.type_size; ++j) b[j] = uint8_t(byte_dist(rng));
            const uint16_t d = f32_to_f16(d_dist(rng));
            for (int w = 0; w < 4; ++w) {
                uint16_t sc = 0;
                std::memcpy(&sc, b + 48 + 2 * w, 2);
                sc = uint16_t((sc & 0x0FFFu) | (((d >> (4 * w)) & 0xFu) << 12));
                std::memcpy(b + 48 + 2 * w, &sc, 2);
            }
        }
    } else if (type == GgmlType::F8_E4M3) {
        // Avoid NaN encodings 0x7F and 0xFF
        std::uniform_int_distribution<int> byte_dist(0, 255);
        for (auto& b : buf) {
            uint8_t v = uint8_t(byte_dist(rng));
            if ((v & 0x7Fu) == 0x7Fu) v &= 0xFEu;
            b = v;
        }
    } else if (type == GgmlType::F16) {
        std::normal_distribution<float> nd(0.0f, 0.1f);
        auto* p = reinterpret_cast<uint16_t*>(buf.data());
        for (size_t i = 0; i < size_t(N) * K; ++i) p[i] = f32_to_f16(nd(rng));
    } else if (type == GgmlType::BF16) {
        std::normal_distribution<float> nd(0.0f, 0.1f);
        auto* p = reinterpret_cast<uint16_t*>(buf.data());
        for (size_t i = 0; i < size_t(N) * K; ++i) p[i] = f32_to_bf16(nd(rng));
    } else if (type == GgmlType::F32) {
        std::normal_distribution<float> nd(0.0f, 0.1f);
        auto* p = reinterpret_cast<float*>(buf.data());
        for (size_t i = 0; i < size_t(N) * K; ++i) p[i] = nd(rng);
    }
    return buf;
}

void reference_moe_f32(GgmlType gu_type, GgmlType dn_type, const HostExpert* experts,
                       const uint8_t* resident_mask, const int32_t* ids, const float* weights,
                       const float* x, float* y_ref, uint32_t M, uint32_t E, uint32_t k,
                       uint32_t H, uint32_t F) {
    const auto& gu_ti = ggml_type_info(gu_type);
    const auto& dn_ti = ggml_type_info(dn_type);
    const uint64_t gu_rb = (uint64_t(H) / gu_ti.block_size) * gu_ti.type_size;
    const uint64_t dn_rb = (uint64_t(F) / dn_ti.block_size) * dn_ti.type_size;
    std::vector<float> row_f(std::max(H, F));
    std::vector<float> gu(F);

    auto matvec_ref = [&](GgmlType t, const uint8_t* mat, uint64_t rb, const float* side,
                          uint32_t sbn, uint32_t sbk, const float* in, float* out,
                          uint32_t N, uint32_t K) {
        const bool is_2d = (side != nullptr && sbn > 0u && sbk > 0u);
        const uint32_t sk = is_2d ? ((K + sbk - 1u) / sbk) : 0u;
        const float sc = (!is_2d && side != nullptr) ? side[0] : 1.0f;
        for (uint32_t r = 0; r < N; ++r) {
            dequantize_row(t, mat + uint64_t(r) * rb, row_f.data(), K);
            double acc = 0.0;
            if (is_2d) {
                const float* srow = side + size_t(r / sbn) * sk;
                for (uint32_t c = 0; c < K; ++c) {
                    acc += double(row_f[c]) * double(srow[c / sbk]) * double(in[c]);
                }
            } else {
                for (uint32_t c = 0; c < K; ++c) acc += double(row_f[c]) * double(in[c]);
                acc *= double(sc);
            }
            out[r] = float(acc);
        }
    };

    std::memset(y_ref, 0, size_t(M) * H * sizeof(float));
    std::vector<float> g(F), u(F), d(H);
    for (uint32_t m = 0; m < M; ++m) {
        std::vector<std::pair<uint32_t, float>> items;
        for (uint32_t j = 0; j < k; ++j) {
            const int32_t eid = ids[m * k + j];
            if (eid < 0 || uint32_t(eid) >= E) continue;
            if (resident_mask && resident_mask[eid]) continue;
            items.emplace_back(uint32_t(eid), weights[m * k + j]);
        }
        std::sort(items.begin(), items.end());
        for (const auto& [eid, wt] : items) {
            const HostExpert& ex = experts[eid];
            matvec_ref(gu_type, ex.gate, gu_rb, ex.side_gate, ex.side_block_n, ex.side_block_k,
                       x + size_t(m) * H, g.data(), F, H);
            matvec_ref(gu_type, ex.up, gu_rb, ex.side_up, ex.side_block_n, ex.side_block_k,
                       x + size_t(m) * H, u.data(), F, H);
            for (uint32_t r = 0; r < F; ++r) {
                gu[r] = (g[r] / (1.0f + std::exp(-g[r]))) * u[r];
            }
            matvec_ref(dn_type, ex.down, dn_rb, ex.side_down, ex.side_block_n, ex.side_block_k,
                       gu.data(), d.data(), H, F);
            for (uint32_t r = 0; r < H; ++r) y_ref[size_t(m) * H + r] += wt * d[r];
        }
    }
}

double cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

int test_type(GgmlType type, const char* label, bool use_2d_side,
              uint32_t M, uint32_t E, uint32_t k, uint32_t H, uint32_t F,
              uint32_t side_bn = 128u, uint32_t side_bk = 128u,
              bool force_shared_cold = false,
              bool null_side = false,
              GgmlType down_type_override = GgmlType::COUNT) {
    const GgmlType dn_type = (down_type_override == GgmlType::COUNT) ? type : down_type_override;
    std::mt19937 rng(42 + int(type) * 17 + int(M) + int(side_bn) * 3 + int(F) + (null_side ? 99 : 0));
    std::normal_distribution<float> nd(0.0f, 0.3f);

    std::vector<std::vector<uint8_t>> g_bufs(E), u_bufs(E), d_bufs(E);
    std::vector<std::vector<float>> sg_bufs(E), su_bufs(E), sd_bufs(E);
    std::vector<HostExpert> experts(E);
    std::uniform_real_distribution<float> sdist(0.5f, 1.5f);

    for (uint32_t e = 0; e < E; ++e) {
        g_bufs[e] = make_random_weights(type, F, H, rng);
        u_bufs[e] = make_random_weights(type, F, H, rng);
        d_bufs[e] = make_random_weights(dn_type, H, F, rng);
        experts[e].gate = g_bufs[e].data();
        experts[e].up = u_bufs[e].data();
        experts[e].down = d_bufs[e].data();
        if (use_2d_side) {
            const uint32_t bn = side_bn, bk = side_bk;
            experts[e].side_block_n = bn;
            experts[e].side_block_k = bk;
            const uint32_t gu_sn = (F + bn - 1u) / bn;
            const uint32_t gu_sk = (H + bk - 1u) / bk;
            const uint32_t dn_sn = (H + bn - 1u) / bn;
            const uint32_t dn_sk = (F + bk - 1u) / bk;
            sg_bufs[e].resize(size_t(gu_sn) * gu_sk);
            su_bufs[e].resize(size_t(gu_sn) * gu_sk);
            sd_bufs[e].resize(size_t(dn_sn) * dn_sk);
            for (float& v : sg_bufs[e]) v = sdist(rng);
            for (float& v : su_bufs[e]) v = sdist(rng);
            for (float& v : sd_bufs[e]) v = sdist(rng);
            experts[e].side_gate = sg_bufs[e].data();
            experts[e].side_up = su_bufs[e].data();
            experts[e].side_down = sd_bufs[e].data();
        } else if (!null_side && (type == GgmlType::NVFP4 || type == GgmlType::F8_E4M3)) {
            sg_bufs[e] = {sdist(rng)};
            su_bufs[e] = {sdist(rng)};
            sd_bufs[e] = {sdist(rng)};
            experts[e].side_gate = sg_bufs[e].data();
            experts[e].side_up = su_bufs[e].data();
            experts[e].side_down = sd_bufs[e].data();
        }
    }

    std::vector<uint8_t> resident(E, 0u);
    for (uint32_t e = 0; e < E; e += 3) resident[e] = 1u;

    std::vector<int32_t> ids(M * k);
    std::vector<float> wts(M * k);
    for (uint32_t m = 0; m < M; ++m) {
        std::vector<int32_t> perm;
        perm.reserve(E);
        if (force_shared_cold && M > 1u && E > 1u) {
            // Expert 1 is guaranteed cold (1 % 3 != 0); force it onto all M tokens
            // so the grouped batch kernel with cnt == M is always exercised.
            for (uint32_t e = 0; e < E; ++e) {
                if (e != 1u) perm.push_back(int32_t(e));
            }
            std::shuffle(perm.begin(), perm.end(), rng);
            perm.insert(perm.begin(), 1);
        } else {
            for (uint32_t e = 0; e < E; ++e) perm.push_back(int32_t(e));
            std::shuffle(perm.begin(), perm.end(), rng);
        }
        float wsum = 0.0f;
        for (uint32_t j = 0; j < k; ++j) {
            ids[m * k + j] = perm[j];
            wts[m * k + j] = 0.1f + float(j) * 0.05f;
            wsum += wts[m * k + j];
        }
        for (uint32_t j = 0; j < k; ++j) wts[m * k + j] /= wsum;
    }

    std::vector<float> x(M * H);
    for (float& v : x) v = nd(rng);

    std::vector<float> y_ref(M * H, 0.0f);
    reference_moe_f32(type, dn_type, experts.data(), resident.data(), ids.data(), wts.data(),
                      x.data(), y_ref.data(), M, E, k, H, F);

    std::vector<float> y_scalar(M * H, 0.0f);
    const int max_isa_i = int(detect_simd_isa());
    int failures = 0;
    for (int isa_i = 0; isa_i <= max_isa_i; ++isa_i) {
        const SimdIsa isa = static_cast<SimdIsa>(isa_i);
        if (!cpu_supports_isa(isa)) continue;
        CpuMoeExecutor exec(4, isa_i);
        std::vector<float> y(M * H, -999.0f);
        CpuMoeTask task{};
        task.gu_type = type;
        task.down_type = dn_type;
        task.experts = experts.data();
        task.resident_mask = resident.data();
        task.ids = ids.data();
        task.weights = wts.data();
        task.x = x.data();
        task.y_cold = y.data();
        task.M = M;
        task.E = E;
        task.k = k;
        task.H = H;
        task.F = F;

        const CpuMoeStats st = exec.run(task);
        if (isa_i == 0) y_scalar = y;

        const double cos_ref = cosine_sim(y.data(), y_ref.data(), M * H);
        const double cos_sc = cosine_sim(y.data(), y_scalar.data(), M * H);
        float max_diff_sc = 0.0f;
        double diff_sq = 0.0;
        double sc_sq = 0.0;
        for (size_t i = 0; i < M * H; ++i) {
            const double d = double(y[i]) - double(y_scalar[i]);
            max_diff_sc = std::max(max_diff_sc, std::fabs(y[i] - y_scalar[i]));
            diff_sq += d * d;
            sc_sq += double(y_scalar[i]) * double(y_scalar[i]);
        }
        const double rel_sc = std::sqrt(diff_sq) / (std::sqrt(sc_sq) + 1e-12);

        // Quantized int8 activation dot products match fp32 ref to cos > 0.999;
        // SIMD paths match scalar W4A8/W8A8 to cos > 0.999999 and rel_err < 1e-4 (or bf16 > 0.9995).
        const bool is_q8_act = (type == GgmlType::NVFP4 || type == GgmlType::MXFP4 ||
                                type == GgmlType::Q4_K || type == GgmlType::Q5_K ||
                                type == GgmlType::Q6_K || type == GgmlType::Q8_0 ||
                                type == GgmlType::IQ4_NL || type == GgmlType::IQ4_XS ||
                                type == GgmlType::Q2_0 || type == GgmlType::IQ2_S ||
                                type == GgmlType::IQ3_XXS || type == GgmlType::IQ3_S ||
                                type == GgmlType::IQ2_XXS || type == GgmlType::IQ2_XS ||
                                type == GgmlType::IQ1_S || type == GgmlType::IQ1_M);
        const bool is_bf16_act = ((type == GgmlType::F8_E4M3 || type == GgmlType::BF16) &&
                                  isa == SimdIsa::Avx512Vnni && cpu_has_avx512_bf16());
        const double min_ref_cos = is_q8_act ? 0.9990 : (is_bf16_act ? 0.9995 : 0.9999);
        const double min_sc_cos = is_bf16_act ? 0.9995 : 0.999999;
        const double max_rel_sc = is_bf16_act ? 0.02 : 1e-4;
        const bool grouped_ok = (!force_shared_cold || M <= 1u ||
                                 st.cold_unique_experts < st.cold_expert_evals);
        const bool ok = (cos_ref >= min_ref_cos && cos_sc >= min_sc_cos &&
                         rel_sc <= max_rel_sc && grouped_ok);
        std::printf("  [%s] %-14s M=%u isa=%-11s cos_ref=%.7f cos_sc=%.7f max_sc=%.3e rel_sc=%.2e\n",
                    ok ? "PASS" : "FAIL", label, M, simd_isa_name(isa),
                    cos_ref, cos_sc, max_diff_sc, rel_sc);
        if (!ok) ++failures;

        // Bitwise determinism check
        std::vector<float> y2(M * H, 0.0f);
        task.y_cold = y2.data();
        exec.run(task);
        if (std::memcmp(y.data(), y2.data(), M * H * sizeof(float)) != 0) {
            std::printf("  [FAIL] %-14s M=%u isa=%-11s NON-DETERMINISTIC\n",
                        label, M, simd_isa_name(isa));
            ++failures;
        }
    }
    return failures;
}

void bench_nvfp4(const char* tag, uint32_t H, uint32_t F, uint32_t n_cold_per_call, uint32_t n_threads) {
    // Allocate a pool of 64 distinct experts (~120–185 MB) to keep L3 cold!
    const uint32_t E = 64u;
    std::mt19937 rng(12345);
    std::vector<std::vector<uint8_t>> g(E), u(E), d(E);
    std::vector<float> scales(E, 1.0f);
    std::vector<HostExpert> experts(E);
    for (uint32_t e = 0; e < E; ++e) {
        g[e] = make_random_weights(GgmlType::NVFP4, F, H, rng);
        u[e] = make_random_weights(GgmlType::NVFP4, F, H, rng);
        d[e] = make_random_weights(GgmlType::NVFP4, H, F, rng);
        experts[e] = {g[e].data(), u[e].data(), d[e].data(),
                      &scales[e], &scales[e], &scales[e], 0u, 0u};
    }
    std::vector<uint8_t> resident(E, 0u);
    std::vector<float> x(H, 0.25f), y(H, 0.0f);
    std::vector<int32_t> ids(n_cold_per_call);
    std::vector<float> wts(n_cold_per_call, 1.0f / float(n_cold_per_call));

    CpuMoeExecutor exec(n_threads);
    const uint64_t bytes_per_expert = g[0].size() + u[0].size() + d[0].size();

    // Warmup
    for (int it = 0; it < 20; ++it) {
        for (uint32_t j = 0; j < n_cold_per_call; ++j) ids[j] = int32_t((it * n_cold_per_call + j) % E);
        CpuMoeTask t{GgmlType::NVFP4, GgmlType::NVFP4, experts.data(), resident.data(),
                     ids.data(), wts.data(), x.data(), y.data(), 1u, E, n_cold_per_call, H, F};
        exec.run(t);
    }

    const int iters = 200;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        for (uint32_t j = 0; j < n_cold_per_call; ++j) ids[j] = int32_t((it * n_cold_per_call + j) % E);
        CpuMoeTask t{GgmlType::NVFP4, GgmlType::NVFP4, experts.data(), resident.data(),
                     ids.data(), wts.data(), x.data(), y.data(), 1u, E, n_cold_per_call, H, F};
        exec.run(t);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us_total = std::chrono::duration<double, std::micro>(t1 - t0).count();
    const double us_call = us_total / double(iters);
    const double us_exp = us_call / double(n_cold_per_call);
    const double gbps = (double(bytes_per_expert) * double(n_cold_per_call)) / (us_call * 1e3);
    std::printf("[BENCH] %-12s %ux%u C=%u thr=%2u isa=%-11s | %6.1f us/call | %5.1f us/exp | %5.1f GB/s\n",
                tag, H, F, n_cold_per_call, exec.n_threads(), simd_isa_name(exec.isa()),
                us_call, us_exp, gbps);
}

void bench_batch_type(const char* tag, GgmlType type, bool use_2d_side,
                      uint32_t H, uint32_t F, uint32_t n_cold_unique, uint32_t n_threads) {
    const uint32_t E = 64u;
    std::mt19937 rng(23456 + int(type));
    std::vector<std::vector<uint8_t>> g(E), u(E), d(E);
    std::vector<std::vector<float>> sg(E), su(E), sd(E);
    std::vector<HostExpert> experts(E);
    for (uint32_t e = 0; e < E; ++e) {
        g[e] = make_random_weights(type, F, H, rng);
        u[e] = make_random_weights(type, F, H, rng);
        d[e] = make_random_weights(type, H, F, rng);
        experts[e].gate = g[e].data();
        experts[e].up = u[e].data();
        experts[e].down = d[e].data();
        if (use_2d_side) {
            experts[e].side_block_n = 128u;
            experts[e].side_block_k = 128u;
            sg[e].assign(((F + 127u) / 128u) * ((H + 127u) / 128u), 1.0f);
            su[e].assign(((F + 127u) / 128u) * ((H + 127u) / 128u), 1.0f);
            sd[e].assign(((H + 127u) / 128u) * ((F + 127u) / 128u), 1.0f);
            experts[e].side_gate = sg[e].data();
            experts[e].side_up = su[e].data();
            experts[e].side_down = sd[e].data();
        } else if (type == GgmlType::NVFP4 || type == GgmlType::F8_E4M3) {
            sg[e] = {1.0f}; su[e] = {1.0f}; sd[e] = {1.0f};
            experts[e].side_gate = sg[e].data();
            experts[e].side_up = su[e].data();
            experts[e].side_down = sd[e].data();
        }
    }
    const uint64_t bytes_per_expert = g[0].size() + u[0].size() + d[0].size();
    std::vector<uint8_t> resident(E, 0u);
    CpuMoeExecutor exec(n_threads);

    for (uint32_t cnt = 1u; cnt <= 4u; ++cnt) {
        std::vector<float> x(size_t(cnt) * H, 0.25f), y(size_t(cnt) * H, 0.0f);
        std::vector<int32_t> ids(size_t(cnt) * n_cold_unique);
        std::vector<float> wts(size_t(cnt) * n_cold_unique, 1.0f / float(n_cold_unique));
        auto run_iter = [&](int it) {
            for (uint32_t j = 0; j < n_cold_unique; ++j) {
                const int32_t eid = int32_t((it * n_cold_unique + j) % E);
                for (uint32_t m = 0; m < cnt; ++m) ids[m * n_cold_unique + j] = eid;
            }
            CpuMoeTask t{type, type, experts.data(), resident.data(),
                         ids.data(), wts.data(), x.data(), y.data(),
                         cnt, E, n_cold_unique, H, F};
            exec.run(t);
        };
        for (int it = 0; it < 12; ++it) run_iter(it);
        const int iters = 60;
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) run_iter(it);
        const auto t1 = std::chrono::steady_clock::now();
        const double us_call = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(iters);
        const double us_te = us_call / double(n_cold_unique * cnt);
        const double eff_gbps = (double(bytes_per_expert) * double(n_cold_unique * cnt)) / (us_call * 1e3);
        std::printf("[BATCH] %-12s %ux%u C=%u cnt=%u thr=%2u isa=%-11s | %6.1f us/call | %5.1f us/(t*e) | eff %5.1f GB/s\n",
                    tag, H, F, n_cold_unique, cnt, exec.n_threads(), simd_isa_name(exec.isa()),
                    us_call, us_te, eff_gbps);
    }
}

} // namespace

int main() {
    const SimdIsa max_isa = detect_simd_isa();
    std::printf("ember Phase-4 CPU cold-expert MoE test | detected ISA: %s | avx512_bf16: %s\n",
                simd_isa_name(max_isa), cpu_has_avx512_bf16() ? "yes" : "no");

    int failures = 0;
    failures += test_type(GgmlType::NVFP4,   "NVFP4",        false, 1, 16, 4, 256, 128);
    failures += test_type(GgmlType::NVFP4,   "NVFP4_oddK",   false, 1, 16, 4, 320, 192);
    failures += test_type(GgmlType::NVFP4,   "NVFP4_M2",     false, 2, 12, 4, 320, 192, 128u, 128u, true);
    failures += test_type(GgmlType::NVFP4,   "NVFP4_M3",     false, 3, 12, 4, 256, 128, 128u, 128u, true);
    failures += test_type(GgmlType::NVFP4,   "NVFP4_M4",     false, 4, 12, 4, 256, 128, 128u, 128u, true);
    failures += test_type(GgmlType::NVFP4,   "NVFP4_oddN_M3",false, 3, 12, 4, 320, 131, 128u, 128u, true, false, GgmlType::F32);
    failures += test_type(GgmlType::Q8_0,    "Q8_0",         false, 1, 16, 4, 256, 128);
    failures += test_type(GgmlType::Q8_0,    "Q8_0_oddK",    false, 1, 16, 4, 288, 160);
    failures += test_type(GgmlType::Q8_0,    "Q8_0_M2",      false, 2, 12, 4, 288, 160, 128u, 128u, true);
    failures += test_type(GgmlType::Q8_0,    "Q8_0_M3",      false, 3, 12, 4, 256, 128, 128u, 128u, true);
    failures += test_type(GgmlType::Q8_0,    "Q8_0_M4",      false, 4, 12, 4, 256, 128, 128u, 128u, true);
    failures += test_type(GgmlType::Q8_0,    "Q8_0_oddN_M3", false, 3, 12, 4, 288, 131, 128u, 128u, true, false, GgmlType::F32);
    failures += test_type(GgmlType::Q4_K,    "Q4_K",         false, 1, 16, 4, 512, 256);
    failures += test_type(GgmlType::Q4_K,    "Q4_K_M2",      false, 2, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::Q4_K,    "Q4_K_M3",      false, 3, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::Q4_K,    "Q4_K_M4",      false, 4, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::Q4_K,    "Q4_K_oddN_M3", false, 3, 12, 4, 512, 131, 128u, 128u, true, false, GgmlType::F32);
    failures += test_type(GgmlType::Q5_K,    "Q5_K",         false, 1, 16, 4, 512, 256);
    failures += test_type(GgmlType::Q5_K,    "Q5_K_M2",      false, 2, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::Q5_K,    "Q5_K_M3",      false, 3, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::Q5_K,    "Q5_K_M4",      false, 4, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::Q6_K,    "Q6_K",         false, 1, 16, 4, 512, 256);
    failures += test_type(GgmlType::Q6_K,    "Q6_K_M2",      false, 2, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::Q6_K,    "Q6_K_M3",      false, 3, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::Q6_K,    "Q6_K_M4",      false, 4, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::MXFP4,   "MXFP4",        false, 1, 16, 4, 256, 128);
    failures += test_type(GgmlType::MXFP4,   "MXFP4_oddK",   false, 1, 16, 4, 288, 160);
    failures += test_type(GgmlType::MXFP4,   "MXFP4_M2",     false, 2, 12, 4, 288, 160, 128u, 128u, true);
    failures += test_type(GgmlType::MXFP4,   "MXFP4_M3",     false, 3, 12, 4, 256, 128, 128u, 128u, true);
    failures += test_type(GgmlType::MXFP4,   "MXFP4_M4",     false, 4, 12, 4, 256, 128, 128u, 128u, true);
    failures += test_type(GgmlType::IQ4_NL,  "IQ4_NL",       false, 1, 16, 4, 256, 128);
    failures += test_type(GgmlType::IQ4_NL,  "IQ4_NL_oddK",  false, 1, 16, 4, 288, 160);
    failures += test_type(GgmlType::IQ4_NL,  "IQ4_NL_M2",    false, 2, 12, 4, 288, 160, 128u, 128u, true);
    failures += test_type(GgmlType::IQ4_NL,  "IQ4_NL_M3",    false, 3, 12, 4, 256, 128, 128u, 128u, true);
    failures += test_type(GgmlType::IQ4_NL,  "IQ4_NL_M4",    false, 4, 12, 4, 256, 128, 128u, 128u, true);
    failures += test_type(GgmlType::IQ4_XS,  "IQ4_XS",       false, 1, 16, 4, 512, 256);
    failures += test_type(GgmlType::IQ4_XS,  "IQ4_XS_M2",    false, 2, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::IQ4_XS,  "IQ4_XS_M3",    false, 3, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::IQ4_XS,  "IQ4_XS_M4",    false, 4, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::Q2_0,    "Q2_0",         false, 1, 16, 4, 256, 128);
    failures += test_type(GgmlType::Q2_0,    "Q2_0_oddK",    false, 1, 16, 4, 320, 192);
    failures += test_type(GgmlType::Q2_0,    "Q2_0_M2",      false, 2, 12, 4, 320, 192, 128u, 128u, true);
    failures += test_type(GgmlType::Q2_0,    "Q2_0_M3",      false, 3, 12, 4, 256, 128, 128u, 128u, true);
    failures += test_type(GgmlType::Q2_0,    "Q2_0_M4",      false, 4, 12, 4, 256, 128, 128u, 128u, true);
    failures += test_type(GgmlType::IQ2_S,   "IQ2_S",        false, 1, 16, 4, 512, 256);
    failures += test_type(GgmlType::IQ2_S,   "IQ2_S_M2",     false, 2, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::IQ2_S,   "IQ2_S_M3",     false, 3, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::IQ2_S,   "IQ2_S_M4",     false, 4, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::IQ3_XXS, "IQ3_XXS",      false, 1, 16, 4, 512, 256);
    failures += test_type(GgmlType::IQ3_XXS, "IQ3_XXS_M2",   false, 2, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::IQ3_XXS, "IQ3_XXS_M3",   false, 3, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::IQ3_XXS, "IQ3_XXS_M4",   false, 4, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::IQ3_S,   "IQ3_S",        false, 1, 16, 4, 512, 256);
    failures += test_type(GgmlType::IQ3_S,   "IQ3_S_M2",     false, 2, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::IQ3_S,   "IQ3_S_M3",     false, 3, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::IQ3_S,   "IQ3_S_M4",     false, 4, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::IQ2_XXS, "IQ2_XXS",      false, 1, 16, 4, 512, 256);
    failures += test_type(GgmlType::IQ2_XXS, "IQ2_XXS_M2",   false, 2, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::IQ2_XXS, "IQ2_XXS_M3",   false, 3, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::IQ2_XXS, "IQ2_XXS_M4",   false, 4, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::IQ2_XS,  "IQ2_XS",       false, 1, 16, 4, 512, 256);
    failures += test_type(GgmlType::IQ2_XS,  "IQ2_XS_M2",    false, 2, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::IQ2_XS,  "IQ2_XS_M3",    false, 3, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::IQ2_XS,  "IQ2_XS_M4",    false, 4, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::IQ1_S,   "IQ1_S",        false, 1, 16, 4, 512, 256);
    failures += test_type(GgmlType::IQ1_S,   "IQ1_S_M2",     false, 2, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::IQ1_S,   "IQ1_S_M3",     false, 3, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::IQ1_S,   "IQ1_S_M4",     false, 4, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::IQ1_M,   "IQ1_M",        false, 1, 16, 4, 512, 256);
    failures += test_type(GgmlType::IQ1_M,   "IQ1_M_M2",     false, 2, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::IQ1_M,   "IQ1_M_M3",     false, 3, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::IQ1_M,   "IQ1_M_M4",     false, 4, 12, 4, 512, 256, 128u, 128u, true);
    failures += test_type(GgmlType::F8_E4M3, "F8_null_M1",   false, 1, 12, 4, 261, 131, 128u, 128u, false, true);
    failures += test_type(GgmlType::F8_E4M3, "F8_null_M2",   false, 2, 12, 4, 261, 131, 128u, 128u, true,  true);
    failures += test_type(GgmlType::F8_E4M3, "F8_null_M3",   false, 3, 12, 4, 261, 131, 128u, 128u, true,  true);
    failures += test_type(GgmlType::F8_E4M3, "F8_null_M4",   false, 4, 12, 4, 261, 131, 128u, 128u, true,  true);
    failures += test_type(GgmlType::F8_E4M3, "F8_scalar",    false, 1, 16, 4, 256, 128);
    failures += test_type(GgmlType::F8_E4M3, "F8_sc_odd_M1", false, 1, 12, 4, 261, 131);
    failures += test_type(GgmlType::F8_E4M3, "F8_sc_M2",     false, 2, 12, 4, 256, 131, 128u, 128u, true);
    failures += test_type(GgmlType::F8_E4M3, "F8_sc_M3",     false, 3, 12, 4, 261, 131, 128u, 128u, true);
    failures += test_type(GgmlType::F8_E4M3, "F8_sc_M4",     false, 4, 12, 4, 256, 128, 128u, 128u, true);
    failures += test_type(GgmlType::F8_E4M3, "F8_2D_128",    true,  1, 16, 4, 256, 256);
    failures += test_type(GgmlType::F8_E4M3, "F8_2D_128_M2", true,  2, 12, 4, 256, 256, 128u, 128u, true);
    failures += test_type(GgmlType::F8_E4M3, "F8_2D_128_M3", true,  3, 12, 4, 256, 259, 128u, 128u, true);
    failures += test_type(GgmlType::F8_E4M3, "F8_2D_128_M4", true,  4, 12, 4, 256, 256, 128u, 128u, true);
    failures += test_type(GgmlType::F8_E4M3, "F8_2D_odd_M1", true,  1, 12, 4, 261, 259, 127u, 128u, false);
    failures += test_type(GgmlType::F8_E4M3, "F8_2D_odd_M2", true,  2, 12, 4, 261, 259, 127u, 128u, true);
    failures += test_type(GgmlType::F8_E4M3, "F8_2D_odd_M3", true,  3, 12, 4, 261, 259, 127u, 128u, true);
    failures += test_type(GgmlType::F8_E4M3, "F8_2D_odd_M4", true,  4, 12, 4, 261, 259, 127u, 128u, true);
    failures += test_type(GgmlType::F16,     "F16",          false, 1, 16, 4, 256, 128);
    failures += test_type(GgmlType::F16,     "F16_odd",      false, 1, 16, 4, 277, 131);
    failures += test_type(GgmlType::F16,     "F16_M2",       false, 2, 12, 4, 277, 131, 128u, 128u, true);
    failures += test_type(GgmlType::F16,     "F16_M3",       false, 3, 12, 4, 256, 128, 128u, 128u, true);
    failures += test_type(GgmlType::F16,     "F16_M4",       false, 4, 12, 4, 256, 128, 128u, 128u, true);
    failures += test_type(GgmlType::BF16,    "BF16",         false, 1, 16, 4, 256, 128);
    failures += test_type(GgmlType::BF16,    "BF16_odd",     false, 1, 16, 4, 277, 131);
    failures += test_type(GgmlType::BF16,    "BF16_M2",      false, 2, 12, 4, 277, 131, 128u, 128u, true);
    failures += test_type(GgmlType::BF16,    "BF16_M3",      false, 3, 12, 4, 256, 128, 128u, 128u, true);
    failures += test_type(GgmlType::BF16,    "BF16_M4",      false, 4, 12, 4, 256, 128, 128u, 128u, true);
    failures += test_type(GgmlType::F32,     "F32",          false, 1, 16, 4, 256, 128);
    failures += test_type(GgmlType::F32,     "F32_odd",      false, 1, 16, 4, 277, 131);
    failures += test_type(GgmlType::F32,     "F32_M2",       false, 2, 12, 4, 277, 131, 128u, 128u, true);
    failures += test_type(GgmlType::F32,     "F32_M3",       false, 3, 12, 4, 256, 128, 128u, 128u, true);
    failures += test_type(GgmlType::F32,     "F32_M4",       false, 4, 12, 4, 256, 128, 128u, 128u, true);

    if (failures > 0) {
        std::printf("FAIL: test_cpu_moe (%d failures)\n", failures);
        return 1;
    }

    bench_nvfp4("35B_C2",   2048, 512, 2, 8);
    bench_nvfp4("35B_C4",   2048, 512, 4, 8);
    bench_nvfp4("Flash_C4", 2560, 640, 4, 8);
    bench_nvfp4("Flash_C5", 2560, 640, 5, 8);
    bench_batch_type("NVFP4",      GgmlType::NVFP4,   false, 2048, 512, 4, 8);
    bench_batch_type("F8_E4M3_2D", GgmlType::F8_E4M3, true,  2048, 512, 4, 8);
    bench_batch_type("Q8_0",       GgmlType::Q8_0,    false, 2048, 512, 4, 8);

    std::printf("PASS: Phase-4 CPU MoE suite, 0 failures\n");
    return 0;
}
