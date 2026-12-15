// ember — GPU verification suite for the P2a-1 prefill GEMM + grouped MoE.
//
// GPU prefill GEMM/MoE test suite (run directly or enable -DEMBER_ENABLE_HIP_TESTS=ON
// --gpu. CTest registration stays behind EMBER_ENABLE_HIP_TESTS.
//
// Sections:
//   1. gemm parity: all 11 Phase-1 types, both activation kinds
//      (XKind::F32 / BF16), M = 1, 17, 32, 64, 512, per-tensor and
//      per-row-block SideScale (and 128x128 block scales for F8_E4M3),
//      against the fp64 CPU oracle (dequantize_row + matmul). Checks cosine,
//      max relative error, no NaNs, and bitwise determinism across 2 runs.
//      M < 16 is delegated to gemv and checked bitwise against gemv.
//   2. gemm throughput at real 35B/Flash shapes (NVFP4, Q8_0, Q4_K, BF16).
//   3. grouped MoE prefill vs token-by-token kern::moe_block: NVFP4+scale /
//      Q4_K shared, Q8_0 / Q8_0, F8_E4M3 / BF16 shared, uniform and skewed
//      routing, T = 1..256; cosine + max error + bitwise determinism.
#include "ember/kernels_gemm.h"
#include "ember/kernels_moe.h"
#include "ember/kernels_moe_prefill.h"
#include "ember/runtime.h"

#include "hip_test.h"
#include "quant_gen.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using ember::rt::Device;
using ember::rt::DeviceBuffer;
using ember::rt::MemClass;
using ember::rt::StreamHandle;
using ember::kern::MoESlot;
using ember::kern::SideScale;
using ember::kern::XKind;
using hip_test::Rng;
using qgen::GgmlType;

int failures_at() { return ember_test::failures(); }

void section_ok(const char* name, int before) {
    if (ember_test::failures() == before) {
        std::printf("ok   %s\n", name);
    } else {
        std::printf("FAIL section %s\n", name);
    }
}

DeviceBuffer push(Device& d, const void* p, uint64_t bytes, const char* name) {
    DeviceBuffer b = d.alloc(bytes, name, MemClass::Weights);
    d.memcpy_h2d(b.dev, p, bytes);
    return b;
}

void check_or_fail(bool ok, const std::string& what, double a = 0, double b = 0) {
    if (!ok) {
        char buf[512];
        std::snprintf(buf, sizeof buf, "%s (got %.6g allowed %.6g)", what.c_str(), a, b);
        ember_test::fail(buf);
    }
}

template <typename A, typename B>
double cosine(const std::vector<A>& a, const std::vector<B>& b) {
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        ab += double(a[i]) * double(b[i]);
        aa += double(a[i]) * double(a[i]);
        bb += double(b[i]) * double(b[i]);
    }
    return (aa > 0 && bb > 0) ? ab / std::sqrt(aa * bb) : 1.0;
}

int count_nans(const std::vector<float>& v) {
    int n = 0;
    for (float x : v) {
        if (std::isnan(x)) ++n;
    }
    return n;
}

struct ErrStats {
    double max_abs = 0;
    double max_ref = 0;
    double rel = 0;
};

ErrStats err_stats(const std::vector<float>& got, const std::vector<double>& ref) {
    ErrStats e;
    for (size_t i = 0; i < got.size(); ++i) {
        const double err = std::fabs(double(got[i]) - ref[i]);
        const double a = std::fabs(ref[i]);
        if (err > e.max_abs) e.max_abs = err;
        if (a > e.max_ref) e.max_ref = a;
    }
    e.rel = e.max_ref > 0 ? e.max_abs / e.max_ref : 0.0;
    return e;
}

struct Act {
    std::vector<float> xf;   // fp32 copy (F32 case, or bf16 values widened)
    std::vector<uint16_t> xb;
};

Act make_act(Rng& rng, uint32_t M, uint32_t K, XKind xk) {
    Act a;
    if (xk == XKind::F32) {
        a.xf = hip_test::rand_vec(rng, size_t(M) * K, -1.f, 1.f);
    } else {
        a.xb = hip_test::rand_bf16(rng, size_t(M) * K, -1.f, 1.f);
        a.xf.resize(a.xb.size());
        for (size_t i = 0; i < a.xb.size(); ++i) a.xf[i] = hip_test::bf16_to_f32(a.xb[i]);
    }
    return a;
}

// qgen::rand_matrix uses the full legal scale range; a few K-quant scale
// fields can then reach ~1e5, which is outside f16 (the GEMM dequant tile is
// f16, like the P0.8-ratified gfx11 prefill form). Real calibrated weights sit
// far inside f16, so the test caps only the scale fields and keeps every
// nibble/payload bit random.
void cap_scales(Rng& rng, GgmlType t, std::vector<uint8_t>& packed) {
    const auto& ti = ember::ggml_type_info(t);
    const uint64_t nb = packed.size() / ti.type_size;
    auto put16 = [&](uint8_t* p, uint32_t lo, uint32_t hi) {
        const uint16_t h = qgen::rand_f16_bits(rng, lo, hi);
        std::memcpy(p, &h, 2);
    };
    for (uint64_t i = 0; i < nb; ++i) {
        uint8_t* b = packed.data() + i * ti.type_size;
        switch (t) {
        case GgmlType::Q8_0:
        case GgmlType::IQ4_NL: put16(b, 1, 10); break;
        // IQ4_XS: |w| reaches 32 * 127 * d, so as a MoE-prefill SHARED expert (H=512) the
        // fp16 gate*up activation overflowed to inf/NaN at exponent cap 8 (measured
        // 2026-12-09, any routed type incl. IQ2_S); exponent <= 4 keeps it in range.
        case GgmlType::IQ4_XS: put16(b, 1, 4); break;
        case GgmlType::Q2_0:
        case GgmlType::IQ2_S:
        case GgmlType::IQ3_XXS:
        case GgmlType::IQ3_S:
        case GgmlType::IQ2_XXS:
        case GgmlType::IQ2_XS:
        case GgmlType::IQ1_S: put16(b, 1, 8); break;
        case GgmlType::IQ1_M: qgen::set_iq1m_d(b, qgen::rand_f16_bits(rng, 1, 8)); break;
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
            put16(b, 1, 8);
            put16(b + 2, 1, 6);
            break;
        case GgmlType::Q6_K: put16(b + ti.type_size - 2, 1, 8); break;
        case GgmlType::NVFP4:
            // 4 UE4M3 sub-block scales per 64-value block: small exponent
            for (int j = 0; j < 4; ++j) b[j] = uint8_t((2 + (rng.next() % 4)) << 3) | uint8_t(rng.next() & 7);
            break;
        case GgmlType::F8_E4M3:
            // keep every byte finite and O(0.1): exponent 1..4, random sign/mantissa
            for (uint32_t j = 0; j < ti.type_size; ++j) {
                b[j] = uint8_t(rng.next() & 0x80) | uint8_t((1 + (rng.next() % 4)) << 3) |
                       uint8_t(rng.next() & 7);
            }
            break;
        default: break;
        }
    }
}

std::vector<uint8_t> rand_matrix_bounded(Rng& rng, GgmlType t, uint64_t rows, uint64_t K) {
    std::vector<uint8_t> v = qgen::rand_matrix(rng, t, rows, K);
    cap_scales(rng, t, v);
    return v;
}

// ---------------------------------------------------------------------------
// 1. GEMM parity vs the fp64 CPU oracle
// ---------------------------------------------------------------------------

void run_gemm_case(Device& d, StreamHandle st, GgmlType t, uint32_t M, uint32_t N, uint32_t K,
                   XKind xk, const SideScale& side, const char* tag) {
    Rng rng(0x9E3779B97F4A7C15ull ^ (uint64_t(t) << 32) ^ (uint64_t(M) << 16) ^ N ^ K ^
            (xk == XKind::BF16 ? 0xBFBFu : 0u) ^ uint64_t(tag[0]));
    const Act act = make_act(rng, M, K, xk);
    const std::vector<uint8_t> w = rand_matrix_bounded(rng, t, N, K);
    std::vector<double> ref;
    qgen::ref_gemv(t, w.data(), act.xf.data(), M, N, K,
                   static_cast<const float*>(side.data), side.block_n, side.block_k, ref);

    DeviceBuffer bw = push(d, w.data(), w.size(), "g.w");
    DeviceBuffer bx = xk == XKind::F32 ? push(d, act.xf.data(), act.xf.size() * 4, "g.x")
                                      : push(d, act.xb.data(), act.xb.size() * 2, "g.x");
    DeviceBuffer bside;
    SideScale dside = side;
    if (side.data != nullptr) {
        const uint32_t bn = side.block_n ? side.block_n : 1;
        const uint64_t nbn = (uint64_t(N) + bn - 1) / bn;
        const uint64_t nbk = side.block_k > 0 ? (uint64_t(K) / side.block_k) : 1;
        bside = push(d, side.data, nbn * nbk * sizeof(float), "g.side");
        dside.data = bside.dev;
    }
    DeviceBuffer by = d.alloc(size_t(M) * N * 4, "g.y", MemClass::Workspace);
    DeviceBuffer by2 = d.alloc(size_t(M) * N * 4, "g.y2", MemClass::Workspace);

    ember::kern::gemm(d, st, t, bw.dev, dside, bx.dev, xk, by.dev, M, N, K);
    ember::kern::gemm(d, st, t, bw.dev, dside, bx.dev, xk, by2.dev, M, N, K);
    std::vector<float> got(size_t(M) * N), got2(size_t(M) * N);
    d.memcpy_d2h(got.data(), by.dev, by.bytes);
    d.memcpy_d2h(got2.data(), by2.dev, by2.bytes);

    const ErrStats e = err_stats(got, ref);
    const double cos = cosine(got, ref);
    const int nans = count_nans(got);

    // The 16-bit-WMMA paths round each dequantised weight (and a bf16
    // activation tile) to 16 bits; F32 x BF16 is the widest rounding since
    // the activation mantissa drops to 8 bits. Thresholds are per path.
    double rel_tol = 3e-3;
    if (t == GgmlType::F32) rel_tol = 2e-4;
    if (t == GgmlType::BF16 && xk == XKind::F32) rel_tol = 2e-2;
    if ((t == GgmlType::Q8_0 || t == GgmlType::NVFP4) && M < 16) rel_tol = std::max(rel_tol, 1e-2);
    if (side.block_k > 0) rel_tol = std::max(rel_tol, 5e-3);
    const bool ok = (cos >= 0.9999) && (e.rel <= rel_tol) && nans == 0;
    char what[256];
    std::snprintf(what, sizeof what, "gemm %s %s M=%u N=%u K=%u xk=%s", tag, qgen::name(t), M, N,
                  K, xk == XKind::F32 ? "F32" : "BF16");
    std::printf("  [gemm] %-10s %-7s M=%4u N=%3u K=%4u %-4s side=%-4s cos=%.7f rel=%.2e\n", tag,
                qgen::name(t), M, N, K, xk == XKind::F32 ? "F32" : "BF16",
                side.data ? (side.block_k ? "2d" : "row") : "none", cos, e.rel);
    check_or_fail(ok, what, e.rel, rel_tol);
    check_or_fail(std::memcmp(got.data(), got2.data(), got.size() * 4) == 0,
                  std::string("gemm determinism ") + what);

    d.free(bw);
    d.free(bx);
    if (bside.dev != nullptr) d.free(bside);
    d.free(by);
    d.free(by2);
}

void test_gemm_parity(Device& d, StreamHandle st) {
    const int before = failures_at();
    Rng rng(0x1CEB00DAull);

    for (const auto& [t, tname] : qgen::gemv_types()) {
        (void)tname;
        for (uint32_t M : {1u, 17u, 32u, 64u, 512u}) {
            for (XKind xk : {XKind::F32, XKind::BF16}) {
                // per-tensor scalar side scale (one float)
                const float s = 0.75f;
                run_gemm_case(d, st, t, M, 96, 256, xk, SideScale{&s, 96, 0}, "scalar");
            }
        }
        // per-row-block side scale over a small block (13 rows)
        std::vector<float> rows(8);
        for (size_t i = 0; i < rows.size(); ++i) rows[i] = 0.5f + 0.125f * float(i);
        run_gemm_case(d, st, t, 17, 96, 256, XKind::F32, SideScale{rows.data(), 13, 0}, "rowblk");
    }

    // 2-D block scales (128 rows x 128 K) for F8_E4M3, plus F16 control.
    {
        std::vector<float> sc(2 * 2);
        sc[0] = 0.5f;
        sc[1] = 1.5f;
        sc[2] = 0.25f;
        sc[3] = 2.0f;
        run_gemm_case(d, st, GgmlType::F8_E4M3, 32, 256, 256, XKind::F32,
                      SideScale{sc.data(), 128, 128}, "blk128");
        run_gemm_case(d, st, GgmlType::F16, 32, 256, 256, XKind::F32,
                      SideScale{sc.data(), 128, 128}, "blk128");
    }

    // N not a multiple of the 64-wide tile and a K tail of 32.
    run_gemm_case(d, st, GgmlType::Q8_0, 33, 40, 288, XKind::F32, SideScale{}, "tails");
    run_gemm_case(d, st, GgmlType::BF16, 33, 40, 288, XKind::BF16, SideScale{}, "tails");

    // M < 16 must be bitwise identical to gemv (delegation contract).
    {
        const uint32_t M = 8, N = 96, K = 256;
        const GgmlType t = GgmlType::Q4_K;
        Rng r2(0xD00Dull);
        const Act act = make_act(r2, M, K, XKind::F32);
        const std::vector<uint8_t> w = rand_matrix_bounded(r2, t, N, K);
        DeviceBuffer bw = push(d, w.data(), w.size(), "dg.w");
        DeviceBuffer bx = push(d, act.xf.data(), act.xf.size() * 4, "dg.x");
        DeviceBuffer by = d.alloc(size_t(M) * N * 4, "dg.y", MemClass::Workspace);
        DeviceBuffer bz = d.alloc(size_t(M) * N * 4, "dg.z", MemClass::Workspace);
        ember::kern::gemm(d, st, t, bw.dev, SideScale{}, bx.dev, XKind::F32, by.dev, M, N, K);
        ember::kern::gemv(d, st, t, bw.dev, SideScale{}, bx.dev, XKind::F32, bz.dev, M, N, K);
        std::vector<float> a(size_t(M) * N), b(size_t(M) * N);
        d.memcpy_d2h(a.data(), by.dev, by.bytes);
        d.memcpy_d2h(b.data(), bz.dev, bz.bytes);
        check_or_fail(std::memcmp(a.data(), b.data(), a.size() * 4) == 0,
                      "gemm M<16 delegates bitwise to gemv");
        d.free(bw);
        d.free(bx);
        d.free(by);
        d.free(bz);
    }

    section_ok("gemm parity", before);
}

// ---------------------------------------------------------------------------
// 2. GEMM throughput at real prefill shapes
// ---------------------------------------------------------------------------

void bench_gemm(Device& d, StreamHandle st) {
    struct Shape {
        uint32_t N, K;
        const char* name;
    };
    const Shape shapes[2] = {{1280, 2560, "flash gu"}, {2048, 2048, "35b gu"}};
    const GgmlType types[4] = {GgmlType::NVFP4, GgmlType::Q8_0, GgmlType::Q4_K, GgmlType::BF16};
    const uint32_t Ms[3] = {512, 2048, 4096};
    const int reps = 5;
    hipEvent_t e0, e1;
    (void)hipEventCreate(&e0);
    (void)hipEventCreate(&e1);

    for (const GgmlType t : types) {
        for (const Shape& sh : shapes) {
            Rng rng(0xF00Dull ^ uint64_t(t) ^ sh.N ^ sh.K);
            const std::vector<uint8_t> w = rand_matrix_bounded(rng, t, sh.N, sh.K);
            DeviceBuffer bw = push(d, w.data(), w.size(), "bg.w");
            for (const uint32_t M : Ms) {
                const std::vector<float> x = hip_test::rand_vec(rng, size_t(M) * sh.K, -1.f, 1.f);
                DeviceBuffer bx = push(d, x.data(), x.size() * 4, "bg.x");
                DeviceBuffer by = d.alloc(size_t(M) * sh.N * 4, "bg.y", MemClass::Workspace);
                ember::kern::gemm(d, st, t, bw.dev, SideScale{}, bx.dev, XKind::F32, by.dev, M,
                                  sh.N, sh.K); // warm-up
                std::vector<double> times;
                for (int r = 0; r < reps; ++r) {
                    (void)hipEventRecord(e0, static_cast<hipStream_t>(st));
                    ember::kern::gemm(d, st, t, bw.dev, SideScale{}, bx.dev, XKind::F32, by.dev, M,
                                      sh.N, sh.K);
                    (void)hipEventRecord(e1, static_cast<hipStream_t>(st));
                    (void)hipEventSynchronize(e1);
                    float ms = 0;
                    (void)hipEventElapsedTime(&ms, e0, e1);
                    if (r > 0) times.push_back(double(ms));
                }
                std::sort(times.begin(), times.end());
                const double ms = times[times.size() / 2];
                const double tf = 2.0 * double(M) * sh.N * sh.K / (ms * 1e9);
                std::printf("  [bench] %-7s %-8s M=%4u N=%4u K=%4u  %8.3f ms  %6.2f TFLOPS\n",
                            qgen::name(t), sh.name, M, sh.N, sh.K, ms, tf);
                d.free(bx);
                d.free(by);
            }
            d.free(bw);
        }
    }
    (void)hipEventDestroy(e0);
    (void)hipEventDestroy(e1);
}

// ---------------------------------------------------------------------------
// 3. Grouped MoE prefill vs token-by-token moe_block
// ---------------------------------------------------------------------------

struct MoeCfg {
    GgmlType expert, shared;
    uint32_t E, k, H, F;
    bool expert_side;   // random per-expert fp32 side for gate/up/down
    uint32_t side_bk;   // 0 = scalar per expert; >0 = 2-D [N/side_bk, K/side_bk] per expert
    bool skew;          // hot first 4 experts
    const char* name;
};

std::vector<float> rand_expert_side(Rng& rng, uint32_t E) {
    std::vector<float> s(E);
    for (uint32_t e = 0; e < E; ++e) s[e] = rng.uniform(0.5f, 1.5f);
    return s;
}

// Distinct expert ids per token; weights positive and renormalised.
void rand_routing(Rng& rng, uint32_t T, uint32_t E, uint32_t k, bool skew,
                  std::vector<int32_t>& ids, std::vector<float>& rw) {
    ids.resize(size_t(T) * k);
    rw.resize(size_t(T) * k);
    std::vector<uint32_t> perm(E);
    for (uint32_t e = 0; e < E; ++e) perm[e] = e;
    for (uint32_t m = 0; m < T; ++m) {
        for (uint32_t i = 0; i < k; ++i) {
            uint32_t j;
            if (skew) {
                const uint32_t hot = uint32_t(rng.next() % 4u);
                j = i + (hot < E - i ? hot : 0u); // biased to the low expert ids
            } else {
                j = i + uint32_t(rng.next() % (E - i));
            }
            std::swap(perm[i], perm[j]);
            ids[size_t(m) * k + i] = int32_t(perm[i]);
        }
        float sum = 0;
        for (uint32_t i = 0; i < k; ++i) {
            rw[size_t(m) * k + i] = rng.uniform(0.1f, 1.0f);
            sum += rw[size_t(m) * k + i];
        }
        for (uint32_t i = 0; i < k; ++i) rw[size_t(m) * k + i] /= sum;
    }
}

void run_moe_case(Device& d, StreamHandle st, const MoeCfg& c, uint32_t T, bool skew,
                  std::vector<float>& out_prefill, std::vector<float>& out_ref) {
    Rng rng(0xBEEF0000ull ^ (uint64_t(c.expert) << 24) ^ (uint64_t(T) << 8) ^
            (skew ? 0x51ull : 0u) ^ c.H ^ c.F);
    const uint32_t E = c.E, k = c.k, H = c.H, F = c.F;

    const std::vector<uint8_t> gate = rand_matrix_bounded(rng, c.expert, uint64_t(E) * F, H);
    const std::vector<uint8_t> up = rand_matrix_bounded(rng, c.expert, uint64_t(E) * F, H);
    const std::vector<uint8_t> down = rand_matrix_bounded(rng, c.expert, uint64_t(E) * H, F);
    const std::vector<uint8_t> sg = rand_matrix_bounded(rng, c.shared, F, H);
    const std::vector<uint8_t> su = rand_matrix_bounded(rng, c.shared, F, H);
    const std::vector<uint8_t> sd = rand_matrix_bounded(rng, c.shared, H, F);
    std::vector<float> side_g, side_u, side_d;
    const uint32_t sbk = c.side_bk;
    const size_t sg_stride = (sbk > 0) ? (size_t(F / sbk) * size_t(H / sbk)) : 1u;
    const size_t sd_stride = (sbk > 0) ? (size_t(H / sbk) * size_t(F / sbk)) : 1u;
    if (c.expert_side) {
        side_g = rand_expert_side(rng, uint32_t(size_t(E) * sg_stride));
        side_u = rand_expert_side(rng, uint32_t(size_t(E) * sg_stride));
        side_d = rand_expert_side(rng, uint32_t(size_t(E) * sd_stride));
    }
    const std::vector<uint16_t> wsg = hip_test::rand_bf16(rng, H, -1.f, 1.f);

    std::vector<int32_t> ids;
    std::vector<float> rw;
    rand_routing(rng, T, E, k, skew, ids, rw);
    const std::vector<float> x = hip_test::rand_vec(rng, size_t(T) * H, -1.f, 1.f);

    DeviceBuffer bg = push(d, gate.data(), gate.size(), "mp.g");
    DeviceBuffer bu = push(d, up.data(), up.size(), "mp.u");
    DeviceBuffer bd = push(d, down.data(), down.size(), "mp.d");
    DeviceBuffer bsg = push(d, sg.data(), sg.size(), "mp.sg");
    DeviceBuffer bsu = push(d, su.data(), su.size(), "mp.su");
    DeviceBuffer bsd = push(d, sd.data(), sd.size(), "mp.sd");
    DeviceBuffer bside_g, bside_u, bside_d;
    if (c.expert_side) {
        bside_g = push(d, side_g.data(), side_g.size() * 4, "mp.sg2");
        bside_u = push(d, side_u.data(), side_u.size() * 4, "mp.su2");
        bside_d = push(d, side_d.data(), side_d.size() * 4, "mp.sd2");
    }
    std::vector<MoESlot> slots = ember::kern::moe_identity_slots(
        c.expert, E, F, H, bg.dev, bu.dev, bd.dev,
        c.expert_side ? static_cast<const float*>(bside_g.dev) : nullptr,
        c.expert_side ? static_cast<const float*>(bside_u.dev) : nullptr,
        c.expert_side ? static_cast<const float*>(bside_d.dev) : nullptr, c.shared, bsg.dev,
        bsu.dev, bsd.dev, nullptr, nullptr, nullptr);
    if (c.expert_side && sbk > 0) {
        const auto* sg_dev = static_cast<const float*>(bside_g.dev);
        const auto* su_dev = static_cast<const float*>(bside_u.dev);
        const auto* sd_dev = static_cast<const float*>(bside_d.dev);
        for (uint32_t e = 0; e < E; ++e) {
            slots[e].side_gate = sg_dev + size_t(e) * sg_stride;
            slots[e].side_up   = su_dev + size_t(e) * sg_stride;
            slots[e].side_down = sd_dev + size_t(e) * sd_stride;
        }
    }
    DeviceBuffer bslots = push(d, slots.data(), slots.size() * sizeof(MoESlot), "mp.slots");
    DeviceBuffer bIds = push(d, ids.data(), ids.size() * 4, "mp.ids");
    DeviceBuffer bRw = push(d, rw.data(), rw.size() * 4, "mp.rw");
    DeviceBuffer bX = push(d, x.data(), x.size() * 4, "mp.x");
    DeviceBuffer bWsg = push(d, wsg.data(), wsg.size() * 2, "mp.wsg");
    DeviceBuffer bY = d.alloc(size_t(T) * H * 4, "mp.y", MemClass::Workspace);
    DeviceBuffer bY2 = d.alloc(size_t(T) * H * 4, "mp.y2", MemClass::Workspace);

    const size_t ws_bytes = ember::kern::moe_prefill_workspace_bytes(T, E, k, H, F);
    DeviceBuffer bWs = d.alloc(ws_bytes, "mp.ws", MemClass::Workspace);
    ember::kern::moe_prefill_split(d, st, c.expert, c.expert, c.shared, c.shared, bslots.dev,
                                   bIds.dev, bRw.dev, bX.dev, bWsg.dev, bY.dev, bWs.dev, ws_bytes,
                                   T, E, k, H, F, sbk);
    ember::kern::moe_prefill_split(d, st, c.expert, c.expert, c.shared, c.shared, bslots.dev,
                                   bIds.dev, bRw.dev, bX.dev, bWsg.dev, bY2.dev, bWs.dev, ws_bytes,
                                   T, E, k, H, F, sbk);
    out_prefill.assign(size_t(T) * H, 0.f);
    std::vector<float> again(size_t(T) * H);
    d.memcpy_d2h(out_prefill.data(), bY.dev, bY.bytes);
    d.memcpy_d2h(again.data(), bY2.dev, bY2.bytes);
    check_or_fail(std::memcmp(out_prefill.data(), again.data(), out_prefill.size() * 4) == 0,
                  std::string("moe_prefill determinism ") + c.name);

    // Token-by-token reference through moe_block (the decode path).
    const ember::kern::MoEScratchLayout lay = ember::kern::moe_scratch_layout(1, k, H, F);
    DeviceBuffer bScr = d.alloc(lay.total_bytes, "mp.scr", MemClass::Workspace);
    DeviceBuffer bX1 = d.alloc(size_t(H) * 4, "mp.x1", MemClass::Workspace);
    DeviceBuffer bIds1 = d.alloc(size_t(k) * 4, "mp.ids1", MemClass::Workspace);
    DeviceBuffer bRw1 = d.alloc(size_t(k) * 4, "mp.rw1", MemClass::Workspace);
    DeviceBuffer bY1 = d.alloc(size_t(H) * 4, "mp.y1", MemClass::Workspace);
    out_ref.assign(size_t(T) * H, 0.f);
    for (uint32_t m = 0; m < T; ++m) {
        d.memcpy_h2d(bX1.dev, x.data() + size_t(m) * H, size_t(H) * 4);
        d.memcpy_h2d(bIds1.dev, ids.data() + size_t(m) * k, size_t(k) * 4);
        d.memcpy_h2d(bRw1.dev, rw.data() + size_t(m) * k, size_t(k) * 4);
        ember::kern::moe_block_split(d, st, c.expert, c.expert, c.shared, c.shared, bslots.dev,
                                     bIds1.dev, bRw1.dev, bX1.dev, bWsg.dev, bY1.dev, bScr.dev, 1,
                                     E, k, H, F, sbk);
        std::vector<float> row(H);
        d.memcpy_d2h(row.data(), bY1.dev, size_t(H) * 4);
        std::copy(row.begin(), row.end(), out_ref.begin() + size_t(m) * H);
    }

    double rel_tol = 5e-3;
    if (c.shared == GgmlType::BF16 || c.expert == GgmlType::BF16 ||
        c.shared == GgmlType::Q8_0 || c.expert == GgmlType::Q8_0 ||
        c.shared == GgmlType::NVFP4 || c.expert == GgmlType::NVFP4) {
        rel_tol = 2e-2;
    }
    std::vector<double> refd(out_ref.begin(), out_ref.end());
    const ErrStats e = err_stats(out_prefill, refd);
    const double cos = cosine(out_prefill, out_ref);
    std::printf("  [moe] %-14s T=%3u E=%u k=%u H=%u F=%u %-6s cos=%.7f rel=%.2e nans=%d/%d\n",
                c.name, T, E, k, H, F, skew ? "skew" : "unif", cos, e.rel,
                count_nans(out_prefill), count_nans(out_ref));
    std::fflush(stdout);
    char what[256];
    std::snprintf(what, sizeof what, "moe_prefill %s T=%u", c.name, T);
    check_or_fail(cos >= 0.9999 && e.rel <= rel_tol && count_nans(out_prefill) == 0, what, e.rel,
                  rel_tol);

    d.free(bg);
    d.free(bu);
    d.free(bd);
    d.free(bsg);
    d.free(bsu);
    d.free(bsd);
    if (c.expert_side) {
        d.free(bside_g);
        d.free(bside_u);
        d.free(bside_d);
    }
    d.free(bslots);
    d.free(bIds);
    d.free(bRw);
    d.free(bX);
    d.free(bWsg);
    d.free(bY);
    d.free(bY2);
    d.free(bWs);
    d.free(bScr);
    d.free(bX1);
    d.free(bIds1);
    d.free(bRw1);
    d.free(bY1);
}

void test_moe_prefill(Device& d, StreamHandle st) {
    const int before = failures_at();
    const MoeCfg cfgs[] = {
        {GgmlType::NVFP4, GgmlType::Q4_K, 32, 4, 512, 256, true, 0, false, "nvfp4/q4k"},
        {GgmlType::Q8_0, GgmlType::Q8_0, 32, 4, 512, 256, false, 0, true, "q8/q8"},
        {GgmlType::F8_E4M3, GgmlType::BF16, 32, 8, 512, 256, true, 0, false, "fp8/bf16"},
        {GgmlType::F8_E4M3, GgmlType::BF16, 32, 8, 512, 256, true, 128, true, "fp8_2d128/bf16"},
        {GgmlType::NVFP4, GgmlType::Q8_0, 8, 8, 512, 256, true, 0, true, "nvfp4/q8 big"},
        // ISTA-DASLab GSQ-RCO low-bit expert types (shared expert at a higher-bit IQ type)
        {GgmlType::IQ2_XXS, GgmlType::IQ4_XS, 32, 4, 512, 256, false, 0, false, "iq2xxs/iq4xs"},
        {GgmlType::IQ2_XS, GgmlType::IQ3_S, 32, 4, 512, 256, false, 0, true, "iq2xs/iq3s"},
        {GgmlType::IQ1_S, GgmlType::IQ2_XXS, 32, 4, 512, 256, false, 0, false, "iq1s/iq2xxs"},
        {GgmlType::IQ1_M, GgmlType::IQ2_XS, 32, 4, 512, 256, false, 0, true, "iq1m/iq2xs"},
    };
    for (const MoeCfg& c : cfgs) {
        std::vector<float> pre, ref;
        if (c.E == 8) {
            run_moe_case(d, st, c, 256, true, pre, ref);
            run_moe_case(d, st, c, 64, true, pre, ref);
        } else if (c.skew) {
            run_moe_case(d, st, c, 17, true, pre, ref);
            run_moe_case(d, st, c, 64, true, pre, ref);
            run_moe_case(d, st, c, 256, true, pre, ref);
        } else {
            for (uint32_t T : {1u, 17u, 64u, 256u}) {
                run_moe_case(d, st, c, T, false, pre, ref);
            }
        }
    }
    section_ok("moe prefill", before);
}

} // namespace

int main(int argc, char** argv) {
    bool bench = false, moe = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
        if (std::strcmp(argv[i], "--moe") == 0) moe = true;
    }
    std::printf("ember P2a-1 prefill GEMM + grouped MoE tests\n");
    auto d = Device::open();
    std::printf("%s", d->probe_report().c_str());
    if (d->is_null()) {
        std::fprintf(stderr, "FAIL: no GPU device\n");
        return 2;
    }
    StreamHandle st = d->make_stream();

    if (bench) {
        bench_gemm(*d, st);
    } else if (moe) {
        test_moe_prefill(*d, st);
    } else {
        test_gemm_parity(*d, st);
        bench_gemm(*d, st);
        test_moe_prefill(*d, st);
    }

    d->destroy_stream(st);
    std::printf("%s: P2a-1 suite, %d failure%s\n",
                ember_test::failures() == 0 ? "PASS" : "FAIL", ember_test::failures(),
                ember_test::failures() == 1 ? "" : "s");
    return ember_test::failures() == 0 ? 0 : 1;
}
