// ember — GPU test binary for the P1b-B GEMV library (kernels_gemv.hip).
//
// GPU test binary (run directly or enable -DEMBER_ENABLE_HIP_TESTS=ON)
// --gpu (WSL); CTest registration stays behind EMBER_ENABLE_HIP_TESTS.
//
// Sections:
//   1. dequant_rows vs the CPU oracle, every type, <= 1 ulp (element-level
//      decode bugs cannot hide behind dot tolerances), plus the NVFP4
//      0x7F->0 scale rule and the F8_E4M3 NaN rule.
//   2. gemv vs dequantize_row + fp64 matmul: every type x M in {1,4,16} on
//      small shapes; bf16 activations; M = 64; NVFP4 per-tensor and
//      per-expert side scales; F8_E4M3 scalar and 128x128 block scales.
//   3. real shapes: 6144x2560 for every type (M = 1; Q8_0/Q4_K also
//      M in {4,16}) and the lm_head shape 248320x{2560,2048} at
//      Q6_K / Q8_0 / BF16.
//   4. 3-run determinism (bit-identical).
//   --bench: hipEvent timing, first 2 reps discarded, 7 kept, JSON lines
//      (weight-stream GB/s at M = 1).
#include "ember/kernels_gemv.h"
#include "ember/runtime.h"

#include "hip_test.h"
#include "quant_gen.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using ember::rt::Device;
using ember::rt::DeviceBuffer;
using ember::rt::MemClass;
using ember::rt::StreamHandle;
using hip_test::Rng;
using ember::kern::SideScale;
using ember::kern::XKind;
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
    DeviceBuffer b = d.alloc(bytes, name, MemClass::Workspace);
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

// ---------------------------------------------------------------------------
// 1. dequant_rows: element-exact decode
// ---------------------------------------------------------------------------

void test_dequant_rows(Device& d, StreamHandle st) {
    const int before = failures_at();
    Rng rng(0x5EED);

    for (const auto& [t, tname] : qgen::gemv_types()) {
        const uint32_t N = 33, K = 1024; // odd N exercises the row stride
        std::vector<uint8_t> w = qgen::rand_matrix(rng, t, N, K);
        std::vector<float> ref(size_t(N) * K);
        for (uint32_t n = 0; n < N; ++n) {
            const uint64_t row_bytes = qgen::packed_bytes(t, 1, K);
            ember::dequantize_row(t, w.data() + n * row_bytes, ref.data() + size_t(n) * K, K);
        }
        DeviceBuffer bw = push(d, w.data(), w.size(), "dq.w");
        DeviceBuffer by = d.alloc(ref.size() * 4, "dq.y", MemClass::Workspace);
        ember::kern::dequant_rows(d, st, t, bw.dev, by.dev, N, K);
        std::vector<float> got(ref.size());
        d.memcpy_d2h(got.data(), by.dev, by.bytes);
        int max_ulp = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            const int u = qgen::ulp_diff(got[i], ref[i]);
            if (u > max_ulp) max_ulp = u;
        }
        check_or_fail(max_ulp <= 1, std::string("dequant_rows[") + tname + "] <= 1 ulp",
                      double(max_ulp), 1);
        d.free(bw);
        d.free(by);
    }
    std::printf("  dequant_rows all types <= 1 ulp\n");

    // NVFP4 rule: UE4M3 byte 0x7F decodes as 0 (whole row must vanish).
    {
        const uint32_t N = 5, K = 64;
        std::vector<uint8_t> w(qgen::packed_bytes(ember::GgmlType::NVFP4, N, K), 0);
        for (auto& b : w) b = 0x7F;
        DeviceBuffer bw = push(d, w.data(), w.size(), "nv.z");
        DeviceBuffer by = d.alloc(size_t(N) * K * 4, "nv.zy", MemClass::Workspace);
        ember::kern::dequant_rows(d, st, ember::GgmlType::NVFP4, bw.dev, by.dev, N, K);
        std::vector<float> got(size_t(N) * K, 1.f);
        d.memcpy_d2h(got.data(), by.dev, by.bytes);
        bool all_zero = true;
        for (float v : got) all_zero = all_zero && v == 0.0f;
        check_or_fail(all_zero, "nvfp4 0x7F scale -> 0 row");
        d.free(bw);
        d.free(by);
    }

    // F8_E4M3 rule: 0x7F/0xFF decode as NaN on both sides.
    {
        const uint32_t N = 1, K = 32;
        std::vector<uint8_t> w(32, 0x7F);
        DeviceBuffer bw = push(d, w.data(), w.size(), "f8.n");
        DeviceBuffer by = d.alloc(size_t(N) * K * 4, "f8.ny", MemClass::Workspace);
        ember::kern::dequant_rows(d, st, ember::GgmlType::F8_E4M3, bw.dev, by.dev, N, K);
        std::vector<float> got(K);
        d.memcpy_d2h(got.data(), by.dev, by.bytes);
        bool all_nan = true;
        for (float v : got) all_nan = all_nan && std::isnan(v);
        check_or_fail(all_nan, "f8_e4m3 0x7F -> NaN");
        d.free(bw);
        d.free(by);
    }
    section_ok("dequant_rows", before);
}

// ---------------------------------------------------------------------------
// 2/3. gemv vs the fp64 oracle
// ---------------------------------------------------------------------------

void run_gemv_case(Device& d, StreamHandle st, GgmlType t, uint32_t M, uint32_t N, uint32_t K,
                   Rng& rng, XKind xk, const SideScale& side, const char* tag) {
    std::vector<float> x;
    std::vector<uint16_t> xbf;
    if (xk == XKind::F32) {
        x = hip_test::rand_vec(rng, size_t(M) * K, -1.f, 1.f);
    } else {
        xbf = hip_test::rand_bf16(rng, size_t(M) * K, -1.f, 1.f);
        x.resize(size_t(M) * K);
        for (size_t i = 0; i < x.size(); ++i) x[i] = hip_test::bf16_to_f32(xbf[i]);
    }
    std::vector<uint8_t> w = qgen::rand_matrix(rng, t, N, K);
    std::vector<double> ref;
    qgen::ref_gemv(t, w.data(), x.data(), M, N, K, static_cast<const float*>(side.data),
                   side.block_n, side.block_k, ref);

    DeviceBuffer bw = push(d, w.data(), w.size(), "g.w");
    DeviceBuffer bx =
        xk == XKind::F32 ? push(d, x.data(), x.size() * 4, "g.x") : push(d, xbf.data(), xbf.size() * 2, "g.x");
    DeviceBuffer bside;
    SideScale dside = side;
    if (side.data != nullptr) {
        const uint32_t bn = side.block_n ? side.block_n : 1;
        const uint64_t n_blocks_n = (N + bn - 1) / bn;
        const uint64_t n_blocks_k = side.block_k > 0 ? (K / side.block_k) : 1;
        bside = push(d, side.data, n_blocks_n * n_blocks_k * sizeof(float), "g.side");
        dside.data = bside.dev;
    }
    DeviceBuffer by = d.alloc(size_t(M) * N * 4, "g.y", MemClass::Workspace);
    ember::kern::gemv(d, st, t, bw.dev, dside, bx.dev, xk == XKind::F32 ? XKind::F32 : XKind::BF16,
                      by.dev, M, N, K);
    std::vector<float> got(size_t(M) * N);
    d.memcpy_d2h(got.data(), by.dev, by.bytes);

    double max_err = 0, max_ref = 0;
    const double rel_tol = (t == GgmlType::Q8_0 || t == GgmlType::NVFP4) ? 1e-2 : 3e-3;
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        ab += double(got[i]) * ref[i];
        aa += double(got[i]) * double(got[i]);
        bb += ref[i] * ref[i];
    }
    const double cos = (aa > 0 && bb > 0) ? ab / std::sqrt(aa * bb) : 1.0;
    const bool ok = qgen::dots_close(got.data(), ref, got.size(), rel_tol, 1e-3, &max_err, &max_ref) &&
                    (cos >= 0.9999);
    char what[256];
    std::snprintf(what, sizeof what, "gemv %s %s M=%u N=%u K=%u", tag, qgen::name(t), M, N, K);
    if (std::string(tag) == "real" || std::string(tag) == "head" || std::string(tag) == "head35b") {
        std::printf("  [err] %-8s %-7s M=%2u N=%6u K=%4u max_abs=%.3e max_ref=%.3e rel=%.3e cos=%.7f\n",
                    tag, qgen::name(t), M, N, K, max_err, max_ref,
                    max_ref > 0 ? max_err / max_ref : 0.0, cos);
    }
    check_or_fail(ok, what, max_err, rel_tol * max_ref + 1e-3);
    d.free(bw);
    d.free(bx);
    if (bside.dev != nullptr) d.free(bside);
    d.free(by);
}

void test_gemv_small(Device& d, StreamHandle st) {
    const int before = failures_at();
    Rng rng(0xAB1E);

    for (const auto& [t, tname] : qgen::gemv_types()) {
        (void)tname;
        for (uint32_t M : {1u, 4u, 16u}) {
            run_gemv_case(d, st, t, M, 65, 1024, rng, XKind::F32, SideScale{}, "small");
        }
    }
    std::printf("  gemv small all types x M{1,4,16} ok\n");

    // bf16 activations
    for (GgmlType t : {GgmlType::Q8_0, GgmlType::NVFP4, GgmlType::BF16, GgmlType::Q6_K}) {
        run_gemv_case(d, st, t, 4, 65, 1024, rng, XKind::BF16, SideScale{}, "xbf16");
    }
    // M = 64 headroom
    run_gemv_case(d, st, GgmlType::Q8_0, 64, 33, 512, rng, XKind::F32, SideScale{}, "m64");

    // NVFP4 side scales: per-tensor and per-expert (block_n = rows/expert)
    {
        Rng r2(0x77AA);
        const uint32_t K = 512; // one "expert" = 64 rows
        std::vector<float> scale1 = {r2.uniform(0.5f, 2.f)};
        SideScale per_tensor{scale1.data(), 64, 0};
        run_gemv_case(d, st, GgmlType::NVFP4, 3, 64, K, r2, XKind::F32, per_tensor, "nv-side");
        std::vector<float> scale_e(4);
        for (auto& s : scale_e) s = r2.uniform(0.5f, 2.f);
        SideScale per_expert{scale_e.data(), 16, 0}; // 64 rows / 16 = 4 blocks
        run_gemv_case(d, st, GgmlType::NVFP4, 3, 64, K, r2, XKind::F32, per_expert, "nv-side-e");
    }

    // F8_E4M3: scalar side and 128x128 blocks
    {
        Rng r2(0x8E1);
        const uint32_t N = 256, K = 256;
        std::vector<float> scalar = {0.03125f};
        SideScale sc{scalar.data(), N, 0};
        run_gemv_case(d, st, GgmlType::F8_E4M3, 2, N, K, r2, XKind::F32, sc, "f8-scalar");
        std::vector<float> grid(2 * 2);
        for (auto& s : grid) s = r2.uniform(0.001f, 0.1f);
        SideScale blk{grid.data(), 128, 128};
        run_gemv_case(d, st, GgmlType::F8_E4M3, 2, N, K, r2, XKind::F32, blk, "f8-blocks");
    }
    section_ok("gemv_small", before);
}

void test_gemv_real(Device& d, StreamHandle st) {
    const int before = failures_at();
    Rng rng(0xC0DE5);

    // a real dense shape: GDN out-projection class, Flash H
    for (const auto& [t, tname] : qgen::gemv_types()) {
        (void)tname;
        run_gemv_case(d, st, t, 1, 6144, 2560, rng, XKind::F32, SideScale{}, "real");
        std::printf("  gemv real 6144x2560 %s ok\n", tname);
    }
    // batched decode on the two dominant dense types
    for (GgmlType t : {GgmlType::Q8_0, GgmlType::Q4_K}) {
        for (uint32_t M : {4u, 16u}) {
            run_gemv_case(d, st, t, M, 6144, 2560, rng, XKind::F32, SideScale{}, "real");
        }
    }
    // NVFP4 with per-tensor side at the real dense shape
    {
        std::vector<float> s = {0.75f};
        SideScale side{s.data(), 6144, 0};
        run_gemv_case(d, st, GgmlType::NVFP4, 16, 6144, 2560, rng, XKind::F32, side, "real");
    }

    // lm_head shapes (248,320 rows; DESIGN §5.1 "the single biggest GEMV")
    run_gemv_case(d, st, GgmlType::Q6_K, 1, 248320, 2560, rng, XKind::F32, SideScale{}, "head");
    run_gemv_case(d, st, GgmlType::Q8_0, 1, 248320, 2560, rng, XKind::F32, SideScale{}, "head");
    run_gemv_case(d, st, GgmlType::BF16, 1, 248320, 2560, rng, XKind::F32, SideScale{}, "head");
    run_gemv_case(d, st, GgmlType::Q6_K, 4, 248320, 2048, rng, XKind::F32, SideScale{}, "head35b");
    std::printf("  gemv head 248320x{2560,2048} Q6_K/Q8_0/BF16 ok\n");
    section_ok("gemv_real", before);
}

// ---------------------------------------------------------------------------
// 4. determinism
// ---------------------------------------------------------------------------

void test_determinism(Device& d, StreamHandle st) {
    const int before = failures_at();
    Rng rng(0xD37E29ull);

    for (const auto& [t, tname] : qgen::gemv_types()) {
        (void)tname;
        const uint32_t M = 16, N = 65, K = 1024;
        std::vector<float> x = hip_test::rand_vec(rng, size_t(M) * K, -1.f, 1.f);
        std::vector<uint8_t> w = qgen::rand_matrix(rng, t, N, K);
        DeviceBuffer bw = push(d, w.data(), w.size(), "det.w");
        DeviceBuffer bx = push(d, x.data(), x.size() * 4, "det.x");
        DeviceBuffer by = d.alloc(size_t(M) * N * 4, "det.y", MemClass::Workspace);
        std::vector<float> runs[3];
        for (int r = 0; r < 3; ++r) {
            ember::kern::gemv(d, st, t, bw.dev, SideScale{}, bx.dev, XKind::F32, by.dev, M, N, K);
            runs[r].resize(size_t(M) * N);
            d.memcpy_d2h(runs[r].data(), by.dev, by.bytes);
        }
        check_or_fail(hip_test::bits_equal(runs[0].data(), runs[1].data(), runs[0].size() * 4) &&
                          hip_test::bits_equal(runs[1].data(), runs[2].data(), runs[0].size() * 4),
                      std::string("gemv 3-run determinism ") + tname);
        d.free(bw);
        d.free(bx);
        d.free(by);
    }

    // one real shape too
    {
        const uint32_t M = 4, N = 6144, K = 2560;
        std::vector<float> x = hip_test::rand_vec(rng, size_t(M) * K, -1.f, 1.f);
        std::vector<uint8_t> w = qgen::rand_matrix(rng, GgmlType::Q6_K, N, K);
        DeviceBuffer bw = push(d, w.data(), w.size(), "detr.w");
        DeviceBuffer bx = push(d, x.data(), x.size() * 4, "detr.x");
        DeviceBuffer by = d.alloc(size_t(M) * N * 4, "detr.y", MemClass::Workspace);
        std::vector<float> runs[3];
        for (int r = 0; r < 3; ++r) {
            ember::kern::gemv(d, st, GgmlType::Q6_K, bw.dev, SideScale{}, bx.dev, XKind::F32,
                              by.dev, M, N, K);
            runs[r].resize(size_t(M) * N);
            d.memcpy_d2h(runs[r].data(), by.dev, by.bytes);
        }
        check_or_fail(hip_test::bits_equal(runs[0].data(), runs[1].data(), runs[0].size() * 4) &&
                          hip_test::bits_equal(runs[1].data(), runs[2].data(), runs[0].size() * 4),
                      "gemv 3-run determinism real shape");
        d.free(bw);
        d.free(bx);
        d.free(by);
    }
    section_ok("determinism", before);
}

// ---------------------------------------------------------------------------
// --bench: hipEvent timing, JSON lines
// ---------------------------------------------------------------------------

void bench_gemv(Device& d, StreamHandle st) {
    std::printf("[bench] native, M=1, first 2 reps discarded, 7 kept\n");
    struct Shape {
        uint32_t N, K;
        const char* tag;
    };
    const Shape shapes[] = {{6144, 2560, "dense6144"}, {248320, 2560, "head248320"}};
    Rng rng(0xB34C4ull);

    for (const auto& [t, tname] : qgen::gemv_types()) {
        for (const Shape& sh : shapes) {
            // the 4/6/8-bit codebook types all matter at both shapes; keep
            // the giant matrix only for the types the head ships in plus
            // the 4-bit class
            const bool head_type = t == GgmlType::Q6_K || t == GgmlType::Q8_0 ||
                                   t == GgmlType::BF16 || t == GgmlType::Q4_K;
            if (std::string(sh.tag) == "head248320" && !head_type) continue;

            const uint32_t M = 1;
            std::vector<float> x = hip_test::rand_vec(rng, size_t(M) * sh.K, -1.f, 1.f);
            std::vector<uint8_t> w = qgen::rand_matrix(rng, t, sh.N, sh.K);
            DeviceBuffer bw = push(d, w.data(), w.size(), "b.w");
            DeviceBuffer bx = push(d, x.data(), x.size() * 4, "b.x");
            DeviceBuffer by = d.alloc(size_t(M) * sh.N * 4, "b.y", MemClass::Workspace);

            auto chk = [](hipError_t e) {
                if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
            };
            hipEvent_t e0, e1;
            chk(hipEventCreate(&e0));
            chk(hipEventCreate(&e1));
            for (int rep = 0; rep < 9; ++rep) {
                chk(hipEventRecord(e0, static_cast<hipStream_t>(st)));
                ember::kern::gemv(d, st, t, bw.dev, SideScale{}, bx.dev, XKind::F32, by.dev, M,
                                  sh.N, sh.K);
                chk(hipEventRecord(e1, static_cast<hipStream_t>(st)));
                chk(hipEventSynchronize(e1));
                if (rep < 2) continue;
                float ms = 0.f;
                chk(hipEventElapsedTime(&ms, e0, e1));
                const double bytes = double(qgen::packed_bytes(t, sh.N, sh.K));
                const double gbps = bytes / (double(ms) * 1e6);
                std::printf(
                    "JSON {\"type\":\"%s\",\"shape\":\"%s\",\"N\":%u,\"K\":%u,\"M\":%u,"
                    "\"ms\":%.4f,\"w_bytes\":%.0f,\"w_gbps\":%.1f}\n",
                    tname, sh.tag, sh.N, sh.K, M, double(ms), bytes, gbps);
            }
            chk(hipEventDestroy(e0));
            chk(hipEventDestroy(e1));
            d.free(bw);
            d.free(bx);
            d.free(by);
        }
    }
}

void test_gemv_multi(Device& d, StreamHandle st) {
    const int before = failures_at();
    Rng rng(0x4A1710ull);

    auto run_multi = [&](GgmlType t, uint32_t M, uint32_t K, const std::vector<uint32_t>& Ns,
                         XKind xk, bool test_packed_tail, bool with_side, const char* tag) {
        const uint32_t nt = uint32_t(Ns.size());
        std::vector<float> x;
        std::vector<uint16_t> xbf;
        if (xk == XKind::F32) {
            x = hip_test::rand_vec(rng, size_t(M) * K, -1.f, 1.f);
        } else {
            xbf = hip_test::rand_bf16(rng, size_t(M) * K, -1.f, 1.f);
            x.resize(size_t(M) * K);
            for (size_t i = 0; i < x.size(); ++i) x[i] = hip_test::bf16_to_f32(xbf[i]);
        }
        DeviceBuffer bx = (xk == XKind::F32) ? push(d, x.data(), x.size() * 4, "gm.x")
                                             : push(d, xbf.data(), xbf.size() * 2, "gm.x");

        std::vector<std::vector<uint8_t>> ws(nt);
        std::vector<std::vector<double>> refs(nt);
        std::vector<std::vector<float>> sides_host(nt);
        std::vector<DeviceBuffer> bw(nt), bside(nt), by(nt);
        std::vector<ember::kern::GemvMultiTarget> tgts(nt);

        DeviceBuffer by_packed;
        uint32_t packed_stride = 0;
        if (test_packed_tail && nt >= 2) {
            packed_stride = Ns[nt - 2] + Ns[nt - 1];
            by_packed = d.alloc(size_t(M) * packed_stride * 4, "gm.ypack", MemClass::Workspace);
        }

        for (uint32_t i = 0; i < nt; ++i) {
            ws[i] = qgen::rand_matrix(rng, t, Ns[i], K);
            bw[i] = push(d, ws[i].data(), ws[i].size(), "gm.w");

            SideScale hside{};
            if (with_side && t == GgmlType::NVFP4) {
                sides_host[i] = {rng.uniform(0.5f, 1.5f)};
                hside = {sides_host[i].data(), Ns[i], 0};
                bside[i] = push(d, sides_host[i].data(), 4, "gm.s");
            } else if (with_side && t == GgmlType::F8_E4M3 && (Ns[i] % 128 == 0) &&
                       (K % 128 == 0)) {
                const uint32_t nb_n = Ns[i] / 128u;
                const uint32_t nb_k = K / 128u;
                sides_host[i].resize(size_t(nb_n) * nb_k);
                for (float& s : sides_host[i]) s = rng.uniform(0.01f, 0.1f);
                hside = {sides_host[i].data(), 128u, 128u};
                bside[i] = push(d, sides_host[i].data(), sides_host[i].size() * 4, "gm.s2d");
            }

            qgen::ref_gemv(t, ws[i].data(), x.data(), M, Ns[i], K,
                           sides_host[i].empty() ? nullptr : sides_host[i].data(),
                           hside.block_n ? hside.block_n : 1u, hside.block_k, refs[i]);

            tgts[i].w = bw[i].dev;
            tgts[i].side = hside;
            if (bside[i].dev != nullptr) tgts[i].side.data = bside[i].dev;
            tgts[i].N = Ns[i];

            if (test_packed_tail && nt >= 2 && i >= nt - 2) {
                tgts[i].y = by_packed.dev;
                tgts[i].y_row_stride = packed_stride;
                tgts[i].y_col_off = (i == nt - 2) ? 0u : Ns[nt - 2];
            } else {
                by[i] = d.alloc(size_t(M) * Ns[i] * 4, "gm.y", MemClass::Workspace);
                tgts[i].y = by[i].dev;
                tgts[i].y_row_stride = 0;
                tgts[i].y_col_off = 0;
            }
        }

        ember::kern::gemv_multi(d, st, t, tgts.data(), nt, bx.dev, xk, M, K);

        const double rel_tol = (t == GgmlType::Q8_0 || t == GgmlType::NVFP4) ? 1e-2 : 3e-3;
        std::vector<float> got_packed;
        if (test_packed_tail && nt >= 2) {
            got_packed.resize(size_t(M) * packed_stride);
            d.memcpy_d2h(got_packed.data(), by_packed.dev, by_packed.bytes);
        }

        for (uint32_t i = 0; i < nt; ++i) {
            std::vector<float> got(size_t(M) * Ns[i]);
            if (test_packed_tail && nt >= 2 && i >= nt - 2) {
                const uint32_t col0 = tgts[i].y_col_off;
                for (uint32_t m = 0; m < M; ++m) {
                    std::memcpy(got.data() + size_t(m) * Ns[i],
                                got_packed.data() + size_t(m) * packed_stride + col0,
                                size_t(Ns[i]) * sizeof(float));
                }
            } else {
                d.memcpy_d2h(got.data(), by[i].dev, by[i].bytes);
            }
            double max_err = 0, max_ref = 0;
            double ab = 0, aa = 0, bb = 0;
            for (size_t k = 0; k < got.size(); ++k) {
                ab += double(got[k]) * refs[i][k];
                aa += double(got[k]) * double(got[k]);
                bb += refs[i][k] * refs[i][k];
            }
            const double cos = (aa > 0 && bb > 0) ? ab / std::sqrt(aa * bb) : 1.0;
            const bool ok = qgen::dots_close(got.data(), refs[i], got.size(), rel_tol, 1e-3,
                                             &max_err, &max_ref) &&
                            (cos >= 0.9999);
            char what[256];
            std::snprintf(what, sizeof what, "gemv_multi %s %s tgt=%u/%u M=%u N=%u K=%u", tag,
                          qgen::name(t), i, nt, M, Ns[i], K);
            check_or_fail(ok, what, max_err, rel_tol * max_ref + 1e-3);
        }

        d.free(bx);
        if (by_packed.dev != nullptr) d.free(by_packed);
        for (uint32_t i = 0; i < nt; ++i) {
            d.free(bw[i]);
            if (bside[i].dev != nullptr) d.free(bside[i]);
            if (by[i].dev != nullptr) d.free(by[i]);
        }
    };

    // 1. All 11 types x M in {1, 4, 16, 23} with 5 varied targets + strided tail packing
    for (const auto& [t, tname] : qgen::gemv_types()) {
        (void)tname;
        for (uint32_t M : {1u, 4u, 16u, 23u}) {
            run_multi(t, M, 512, {33u, 17u, 65u, 48u, 16u}, XKind::F32, true, true, "all");
        }
    }
    std::printf("  gemv_multi all 11 types x M{1,4,16,23} + strided pack ok\n");

    // 2. Single-target strided output (case when idx_q_proj and idx_k_proj have different types)
    for (uint32_t M : {1u, 4u, 20u}) {
        const uint32_t K = 512, n0 = 64, n1 = 32, stride = n0 + n1;
        std::vector<float> x = hip_test::rand_vec(rng, size_t(M) * K, -1.f, 1.f);
        std::vector<uint8_t> w0 = qgen::rand_matrix(rng, GgmlType::Q8_0, n0, K);
        std::vector<uint8_t> w1 = qgen::rand_matrix(rng, GgmlType::BF16, n1, K);
        std::vector<double> r0, r1;
        qgen::ref_gemv(GgmlType::Q8_0, w0.data(), x.data(), M, n0, K, nullptr, 1, 0, r0);
        qgen::ref_gemv(GgmlType::BF16, w1.data(), x.data(), M, n1, K, nullptr, 1, 0, r1);
        DeviceBuffer bx = push(d, x.data(), x.size() * 4, "gm1.x");
        DeviceBuffer bw0 = push(d, w0.data(), w0.size(), "gm1.w0");
        DeviceBuffer bw1 = push(d, w1.data(), w1.size(), "gm1.w1");
        DeviceBuffer by = d.alloc(size_t(M) * stride * 4, "gm1.y", MemClass::Workspace);

        ember::kern::GemvMultiTarget t0{bw0.dev, SideScale{}, by.dev, n0, stride, 0u};
        ember::kern::GemvMultiTarget t1{bw1.dev, SideScale{}, by.dev, n1, stride, n0};
        ember::kern::gemv_multi(d, st, GgmlType::Q8_0, &t0, 1u, bx.dev, XKind::F32, M, K);
        ember::kern::gemv_multi(d, st, GgmlType::BF16, &t1, 1u, bx.dev, XKind::F32, M, K);

        std::vector<float> got(size_t(M) * stride);
        d.memcpy_d2h(got.data(), by.dev, by.bytes);
        for (uint32_t m = 0; m < M; ++m) {
            std::vector<double> ref_row(stride);
            for (uint32_t j = 0; j < n0; ++j) ref_row[j] = r0[size_t(m) * n0 + j];
            for (uint32_t j = 0; j < n1; ++j) ref_row[n0 + j] = r1[size_t(m) * n1 + j];
            double max_err = 0, max_ref = 0;
            const bool ok = qgen::dots_close(got.data() + size_t(m) * stride, ref_row, stride,
                                             1e-2, 1e-3, &max_err, &max_ref);
            check_or_fail(ok, "gemv_multi 1-tgt mixed-type stride pack", max_err,
                          1e-2 * max_ref + 1e-3);
        }
        d.free(bx); d.free(bw0); d.free(bw1); d.free(by);
    }

    // 3. Real 35B QSA & GDN multi-target shapes (exercises k_gemv_multi_q8_mr<2> & <4> + strided)
    for (GgmlType t : {GgmlType::NVFP4, GgmlType::Q8_0, GgmlType::Q4_K}) {
        // QSA shape: total_N = 5760 (MR<2>)
        run_multi(t, 1u, 2048u, {4096u, 512u, 512u, 512u, 128u}, XKind::F32, true, true, "qsa35b");
        // GDN shape: total_N = 12288 (MR<4>)
        run_multi(t, 1u, 2048u, {8192u, 4096u, 32u, 32u}, XKind::F32, false, true, "gdn35b");
        // Batched QSA shape M=4
        run_multi(t, 4u, 2048u, {4096u, 512u, 512u, 512u, 128u}, XKind::F32, true, true, "qsa35b-m4");
    }
    // 2D F8_E4M3 side scales on multi-target
    run_multi(GgmlType::F8_E4M3, 2u, 256u, {128u, 256u}, XKind::F32, false, true, "f8-2d");
    // BF16 activations
    run_multi(GgmlType::NVFP4, 4u, 512u, {128u, 64u, 32u}, XKind::BF16, true, true, "bf16-act");

    // 4. 3-run bit-identical determinism
    for (GgmlType t : {GgmlType::NVFP4, GgmlType::Q8_0, GgmlType::Q4_K}) {
        const uint32_t M = 1u, K = 2048u;
        const std::vector<uint32_t> Ns = {4096u, 512u, 512u, 512u, 128u};
        std::vector<float> x = hip_test::rand_vec(rng, size_t(M) * K, -1.f, 1.f);
        DeviceBuffer bx = push(d, x.data(), x.size() * 4, "gmd.x");
        std::vector<DeviceBuffer> bw(5);
        for (size_t i = 0; i < 5; ++i) {
            auto w = qgen::rand_matrix(rng, t, Ns[i], K);
            bw[i] = push(d, w.data(), w.size(), "gmd.w");
        }
        DeviceBuffer by0 = d.alloc(size_t(M) * Ns[0] * 4, "gmd.y0", MemClass::Workspace);
        DeviceBuffer by1 = d.alloc(size_t(M) * Ns[1] * 4, "gmd.y1", MemClass::Workspace);
        DeviceBuffer by2 = d.alloc(size_t(M) * Ns[2] * 4, "gmd.y2", MemClass::Workspace);
        const uint32_t idx_stride = Ns[3] + Ns[4];
        DeviceBuffer by_idx = d.alloc(size_t(M) * idx_stride * 4, "gmd.yi", MemClass::Workspace);
        ember::kern::GemvMultiTarget tgts[5] = {
            {bw[0].dev, SideScale{}, by0.dev, Ns[0], 0u, 0u},
            {bw[1].dev, SideScale{}, by1.dev, Ns[1], 0u, 0u},
            {bw[2].dev, SideScale{}, by2.dev, Ns[2], 0u, 0u},
            {bw[3].dev, SideScale{}, by_idx.dev, Ns[3], idx_stride, 0u},
            {bw[4].dev, SideScale{}, by_idx.dev, Ns[4], idx_stride, Ns[3]},
        };
        std::vector<uint8_t> runs[3];
        for (int r = 0; r < 3; ++r) {
            ember::kern::gemv_multi(d, st, t, tgts, 5u, bx.dev, XKind::F32, M, K);
            runs[r].resize(by0.bytes + by1.bytes + by2.bytes + by_idx.bytes);
            size_t off = 0;
            d.memcpy_d2h(runs[r].data() + off, by0.dev, by0.bytes); off += by0.bytes;
            d.memcpy_d2h(runs[r].data() + off, by1.dev, by1.bytes); off += by1.bytes;
            d.memcpy_d2h(runs[r].data() + off, by2.dev, by2.bytes); off += by2.bytes;
            d.memcpy_d2h(runs[r].data() + off, by_idx.dev, by_idx.bytes);
        }
        check_or_fail(hip_test::bits_equal(runs[0].data(), runs[1].data(), runs[0].size()) &&
                          hip_test::bits_equal(runs[1].data(), runs[2].data(), runs[0].size()),
                      std::string("gemv_multi 3-run determinism ") + qgen::name(t));
        d.free(bx);
        for (auto& b : bw) d.free(b);
        d.free(by0); d.free(by1); d.free(by2); d.free(by_idx);
    }

    std::printf("  gemv_multi real QSA/GDN shapes + 2D side + determinism ok\n");
    section_ok("gemv_multi", before);
}

void test_gemv_multi_dual(Device& d, StreamHandle st) {
    const int before = failures_at();
    Rng rng(0xD0A100ull);

    auto run_dual_bitexact = [&](GgmlType ta, const std::vector<uint32_t>& Na,
                                 GgmlType tb, const std::vector<uint32_t>& Nb,
                                 uint32_t M, uint32_t K, XKind xk, bool pack_b_tail,
                                 bool with_side, const char* tag) {
        std::vector<float> xf;
        std::vector<uint16_t> xbf;
        if (xk == XKind::F32) {
            xf = hip_test::rand_vec(rng, size_t(M) * K, -1.f, 1.f);
        } else {
            xbf = hip_test::rand_bf16(rng, size_t(M) * K, -1.f, 1.f);
        }
        DeviceBuffer bx = (xk == XKind::F32) ? push(d, xf.data(), xf.size() * 4, "gd.x")
                                             : push(d, xbf.data(), xbf.size() * 2, "gd.x");

        auto alloc_group = [&](GgmlType t, const std::vector<uint32_t>& Ns, bool pack_tail,
                               std::vector<DeviceBuffer>& bw, std::vector<DeviceBuffer>& bside,
                               std::vector<DeviceBuffer>& by_sep, std::vector<DeviceBuffer>& by_dual,
                               DeviceBuffer& by_pack_sep, DeviceBuffer& by_pack_dual,
                               std::vector<ember::kern::GemvMultiTarget>& tgts_sep,
                               std::vector<ember::kern::GemvMultiTarget>& tgts_dual) {
            const uint32_t nt = uint32_t(Ns.size());
            bw.resize(nt);
            bside.resize(nt);
            by_sep.resize(nt);
            by_dual.resize(nt);
            tgts_sep.resize(nt);
            tgts_dual.resize(nt);
            uint32_t pack_stride = 0;
            if (pack_tail && nt >= 2) {
                pack_stride = Ns[nt - 2] + Ns[nt - 1];
                by_pack_sep = d.alloc(size_t(M) * pack_stride * 4, "gd.yps", MemClass::Workspace);
                by_pack_dual = d.alloc(size_t(M) * pack_stride * 4, "gd.ypd", MemClass::Workspace);
            }
            for (uint32_t i = 0; i < nt; ++i) {
                auto w = qgen::rand_matrix(rng, t, Ns[i], K);
                bw[i] = push(d, w.data(), w.size(), "gd.w");
                SideScale sd{};
                if (with_side && t == GgmlType::NVFP4) {
                    std::vector<float> sv = {rng.uniform(0.5f, 1.5f)};
                    bside[i] = push(d, sv.data(), 4, "gd.s");
                    sd = {bside[i].dev, Ns[i], 0u};
                }
                tgts_sep[i].w = bw[i].dev;
                tgts_sep[i].side = sd;
                tgts_sep[i].N = Ns[i];
                tgts_dual[i] = tgts_sep[i];
                if (pack_tail && nt >= 2 && i >= nt - 2) {
                    const uint32_t off = (i == nt - 2) ? 0u : Ns[nt - 2];
                    tgts_sep[i].y = by_pack_sep.dev;
                    tgts_sep[i].y_row_stride = pack_stride;
                    tgts_sep[i].y_col_off = off;
                    tgts_dual[i].y = by_pack_dual.dev;
                    tgts_dual[i].y_row_stride = pack_stride;
                    tgts_dual[i].y_col_off = off;
                } else {
                    by_sep[i] = d.alloc(size_t(M) * Ns[i] * 4, "gd.ys", MemClass::Workspace);
                    by_dual[i] = d.alloc(size_t(M) * Ns[i] * 4, "gd.yd", MemClass::Workspace);
                    tgts_sep[i].y = by_sep[i].dev;
                    tgts_dual[i].y = by_dual[i].dev;
                }
            }
        };

        std::vector<DeviceBuffer> bwa, bsa, bya_s, bya_d, bwb, bsb, byb_s, byb_d;
        DeviceBuffer bpa_s, bpa_d, bpb_s, bpb_d;
        std::vector<ember::kern::GemvMultiTarget> ta_s, ta_d, tb_s, tb_d;
        alloc_group(ta, Na, false, bwa, bsa, bya_s, bya_d, bpa_s, bpa_d, ta_s, ta_d);
        alloc_group(tb, Nb, pack_b_tail, bwb, bsb, byb_s, byb_d, bpb_s, bpb_d, tb_s, tb_d);

        // Reference: two separate gemv_multi calls
        ember::kern::gemv_multi(d, st, ta, ta_s.data(), uint32_t(ta_s.size()), bx.dev, xk, M, K);
        ember::kern::gemv_multi(d, st, tb, tb_s.data(), uint32_t(tb_s.size()), bx.dev, xk, M, K);

        // Dual: single gemv_multi_dual call
        ember::kern::gemv_multi_dual(d, st, ta, ta_d.data(), uint32_t(ta_d.size()),
                                     tb, tb_d.data(), uint32_t(tb_d.size()), bx.dev, xk, M, K);

        auto verify_buf = [&](const DeviceBuffer& a, const DeviceBuffer& b, const char* which) {
            if (a.dev == nullptr) return;
            std::vector<uint8_t> ha(a.bytes), hb(b.bytes);
            d.memcpy_d2h(ha.data(), a.dev, a.bytes);
            d.memcpy_d2h(hb.data(), b.dev, b.bytes);
            if (!hip_test::bits_equal(ha.data(), hb.data(), a.bytes)) {
                char msg[256];
                std::snprintf(msg, sizeof msg, "gemv_multi_dual bit-exact mismatch %s (%s/%s M=%u K=%u %s)",
                              tag, qgen::name(ta), qgen::name(tb), M, K, which);
                ember_test::fail(msg);
            }
        };

        for (size_t i = 0; i < Na.size(); ++i) verify_buf(bya_s[i], bya_d[i], "grpA");
        for (size_t i = 0; i < Nb.size(); ++i) verify_buf(byb_s[i], byb_d[i], "grpB");
        verify_buf(bpb_s, bpb_d, "grpB_packed");

        d.free(bx);
        if (bpa_s.dev != nullptr) d.free(bpa_s);
        if (bpa_d.dev != nullptr) d.free(bpa_d);
        if (bpb_s.dev != nullptr) d.free(bpb_s);
        if (bpb_d.dev != nullptr) d.free(bpb_d);
        for (auto& b : bwa) d.free(b);
        for (auto& b : bsa) if (b.dev != nullptr) d.free(b);
        for (auto& b : bya_s) if (b.dev != nullptr) d.free(b);
        for (auto& b : bya_d) if (b.dev != nullptr) d.free(b);
        for (auto& b : bwb) d.free(b);
        for (auto& b : bsb) if (b.dev != nullptr) d.free(b);
        for (auto& b : byb_s) if (b.dev != nullptr) d.free(b);
        for (auto& b : byb_d) if (b.dev != nullptr) d.free(b);
    };

    // 1. Real 35B GDN (Q8_0 [8192,4096] + BF16 [32,32]) & QSA (Q8_0 [4096,512,512] + BF16 [512,128] strided)
    for (uint32_t M : {1u, 4u, 16u}) {
        run_dual_bitexact(GgmlType::Q8_0, {8192u, 4096u}, GgmlType::BF16, {32u, 32u}, M, 2048u,
                          XKind::F32, false, false, "gdn35b-q8");
        run_dual_bitexact(GgmlType::Q8_0, {4096u, 512u, 512u}, GgmlType::BF16, {512u, 128u}, M,
                          2048u, XKind::F32, true, false, "qsa35b-q8");
        run_dual_bitexact(GgmlType::NVFP4, {8192u, 4096u}, GgmlType::BF16, {32u, 32u}, M, 2048u,
                          XKind::F32, false, true, "gdn35b-nv4");
        run_dual_bitexact(GgmlType::NVFP4, {4096u, 512u, 512u}, GgmlType::BF16, {512u, 128u}, M,
                          2048u, XKind::F32, true, true, "qsa35b-nv4");
    }

    // 2. Swapped order (BF16 first, Q8_0/NVFP4 second), BF16 activations, M=23 slicing, fallback pair
    run_dual_bitexact(GgmlType::BF16, {32u, 32u}, GgmlType::Q8_0, {2048u, 1024u}, 1u, 1024u,
                      XKind::F32, false, false, "swap-bf16-q8");
    run_dual_bitexact(GgmlType::BF16, {64u, 32u}, GgmlType::NVFP4, {512u, 256u}, 4u, 512u,
                      XKind::BF16, false, true, "swap-bf16-nv4-xbf16");
    run_dual_bitexact(GgmlType::Q8_0, {128u, 64u}, GgmlType::BF16, {48u, 16u}, 23u, 512u,
                      XKind::F32, true, false, "slice-m23");
    run_dual_bitexact(GgmlType::Q4_K, {128u, 64u}, GgmlType::BF16, {32u, 32u}, 4u, 512u,
                      XKind::F32, true, false, "fallback-q4k-bf16");
    run_dual_bitexact(GgmlType::Q8_0, {64u, 32u}, GgmlType::Q8_0, {48u, 16u}, 4u, 512u,
                      XKind::F32, true, false, "same-type-q8");

    std::printf("  gemv_multi_dual bit-exact vs separate gemv_multi (GDN/QSA 35B, swapped, fallback, M=1..23) ok\n");
    section_ok("gemv_multi_dual", before);
}

} // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    std::printf("ember P1b-B GEMV tests\n");
    auto d = Device::open();
    std::printf("%s", d->probe_report().c_str());
    if (d->is_null()) {
        std::fprintf(stderr, "FAIL: no GPU device\n");
        return 2;
    }
    StreamHandle st = d->make_stream();

    if (bench) {
        bench_gemv(*d, st);
    } else {
        test_dequant_rows(*d, st);
        test_gemv_small(*d, st);
        test_gemv_real(*d, st);
        test_determinism(*d, st);
        test_gemv_multi(*d, st);
        test_gemv_multi_dual(*d, st);
    }

    d->destroy_stream(st);
    std::printf("%s: P1b-B GEMV suite, %d failure%s\n",
                ember_test::failures() == 0 ? "PASS" : "FAIL", ember_test::failures(),
                ember_test::failures() == 1 ? "" : "s");
    return ember_test::failures() == 0 ? 0 : 1;
}
