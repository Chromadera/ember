// ember — GPU tests for the GDN core kernels (P1b-A1).
//
// GPU test binary (requires generated GDN oracle vectors): never through plain ctest.
//
//   ./build/hip_test_gdn [VECTOR_DIR]
//
// VECTOR_DIR defaults to build-gdn/vectors; generate the vectors first:
//   python3 -I tests/hip/gen_gdn_vectors.py --out build-gdn/vectors
//
// Sections:
//   1. ref vectors (both shapes x M in {1,4,16}, 3 consecutive steps,
//      2 slots in one launch): o max-abs <= 1e-4 per step, final state
//      <= 1e-5 relative, vs the pure-torch reference.
//   2. tiled-vs-grouped: the GPU output must NOT match the HF-grouped
//      (j/ratio) reference variant — proves the tiled GGUF mapping matters.
//   3. MTP: gdn_step_verify + gdn_commit(c) == running only the first c
//      tokens, BIT-EXACT for every c in 0..M (c == M exercises the S1
//      copy); verify's o is bit-identical to the full step's o.
//   4. 3-run bit-identical determinism.
//   5. optional real-layer check (gdn_golden_l0.bin from gen_gdn_vectors.py
//      --golden): Flash layer 0 of the local GSQ-RCO GGUF, 16 real tokens.
//   6. timing: us per GDN layer at M = 1 (Flash), labelled native.
#include "ember/kernels.h"
#include "ember/kernels_gdn.h"
#include "ember/runtime.h"
#include "hip_test.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using Device = ember::rt::Device;
using DeviceBuffer = ember::rt::DeviceBuffer;
using MemClass = ember::rt::MemClass;
using StreamHandle = ember::rt::StreamHandle;
using hip_test::Rng;
using ember::kern::GdnDims;
using ember::kern::GdnScratchLayout;

constexpr uint32_t kHd = 128;
constexpr double kTolOAbs = 1e-4;      // spec: max-abs on o
constexpr double kTolStateRel = 1e-5;  // spec: relative on the state
constexpr double kStateAbsFloor = 1e-7;
constexpr double kGroupedMinDiff = 1e-3; // the WRONG mapping must miss by more

DeviceBuffer push(Device& d, const void* p, uint64_t bytes, const char* name) {
    DeviceBuffer b = d.alloc(bytes, name, MemClass::Workspace);
    d.memcpy_h2d(b.dev, p, bytes);
    return b;
}
void pull(Device& d, void* dst, const DeviceBuffer& b) { d.memcpy_d2h(dst, b.dev, b.bytes); }

int failures_at() { return ember_test::failures(); }
void section_ok(const char* name, int before) {
    if (ember_test::failures() == before) {
        std::printf("ok   %s\n", name);
    } else {
        std::printf("FAIL section %s\n", name);
    }
}

// ---------------------------------------------------------------------------
// vector files (see tests/hip/gen_gdn_vectors.py for the writer)
// ---------------------------------------------------------------------------
struct VecHeader {
    uint32_t B = 0, S = 0, M = 0, kd = 0, vd = 0, n_qk = 0, n_v = 0;
    float l2_eps = 1e-6f, norm_eps = 1e-6f;
};

struct VecFile {
    VecHeader h{};
    std::vector<float> buf;
    const float *w_conv = nullptr, *ssm_a = nullptr, *dt_bias = nullptr, *norm_w = nullptr;
    const float *S0 = nullptr, *hist0 = nullptr;
    const float *qkv_pre = nullptr, *z = nullptr, *a = nullptr, *b = nullptr;
    const float *o_ref = nullptr, *o_grp = nullptr, *state_ref = nullptr;

    uint32_t conv_dim() const { return 2 * h.kd + h.vd; }
    uint64_t state_f() const { return uint64_t(h.n_v) * kHd * kHd; } // floats per slot
    uint64_t hist_f() const { return uint64_t(3) * conv_dim(); }
    // row (s, step, t) of a [B][S][M][x] section
    const float* row(const float* base, uint32_t s, uint32_t step, uint32_t t,
                     uint32_t x) const {
        return base + ((uint64_t(s) * h.S + step) * h.M + t) * x;
    }
};

bool load_vec_file(const std::string& path, VecFile& v) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t magic = 0, ver = 0;
    f.read(reinterpret_cast<char*>(&magic), 4);
    f.read(reinterpret_cast<char*>(&ver), 4);
    if (magic != 0x4E444745u || ver != 1u) {
        std::fprintf(stderr, "bad magic/version in %s\n", path.c_str());
        return false;
    }
    f.read(reinterpret_cast<char*>(&v.h.B), 4);
    f.read(reinterpret_cast<char*>(&v.h.S), 4);
    f.read(reinterpret_cast<char*>(&v.h.M), 4);
    f.read(reinterpret_cast<char*>(&v.h.kd), 4);
    f.read(reinterpret_cast<char*>(&v.h.vd), 4);
    f.read(reinterpret_cast<char*>(&v.h.n_qk), 4);
    f.read(reinterpret_cast<char*>(&v.h.n_v), 4);
    f.read(reinterpret_cast<char*>(&v.h.l2_eps), 4);
    f.read(reinterpret_cast<char*>(&v.h.norm_eps), 4);
    f.seekg(0, std::ios::end);
    const uint64_t total = uint64_t(f.tellg());
    f.seekg(44);
    const uint64_t nb = total - 44;
    v.buf.resize(size_t(nb / 4));
    f.read(reinterpret_cast<char*>(v.buf.data()), std::streamsize(nb));

    const uint32_t B = v.h.B, S = v.h.S, M = v.h.M;
    const uint32_t cd = v.conv_dim(), n_v = v.h.n_v, vd = v.h.vd;
    uint64_t o = 0;
    auto take = [&](uint64_t n) {
        const float* p = v.buf.data() + o;
        o += n;
        return p;
    };
    v.w_conv = take(uint64_t(cd) * 4);
    v.ssm_a = take(n_v);
    v.dt_bias = take(n_v);
    v.norm_w = take(kHd);
    v.S0 = take(uint64_t(B) * v.state_f());
    v.hist0 = take(uint64_t(B) * v.hist_f());
    v.qkv_pre = take(uint64_t(B) * S * M * cd);
    v.z = take(uint64_t(B) * S * M * vd);
    v.a = take(uint64_t(B) * S * M * n_v);
    v.b = take(uint64_t(B) * S * M * n_v);
    v.o_ref = take(uint64_t(B) * S * M * vd);
    v.o_grp = take(uint64_t(B) * S * M * vd);
    v.state_ref = take(uint64_t(B) * v.state_f());
    return o == v.buf.size();
}

double max_abs_diff(const float* a, const float* b, size_t n) {
    double m = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs(double(a[i]) - double(b[i]));
        if (d > m) m = d;
    }
    return m;
}

int& checks_total() {
    static int c = 0;
    return c;
}
void check_true(bool cond, const std::string& what) {
    ++checks_total();
    ember_test::expect_true(cond, what);
}

bool state_close(const float* got, const float* ref, size_t n, double rel, double abs_floor,
                 double& rel_inf, double& rel_l2, double& max_abs) {
    bool ok = true;
    max_abs = 0;
    double ref_max = 0, err_sq = 0, ref_sq = 0;
    for (size_t i = 0; i < n; ++i) {
        const double rv = double(ref[i]);
        const double d = std::fabs(double(got[i]) - rv);
        if (d > max_abs) max_abs = d;
        ref_max = std::max(ref_max, std::fabs(rv));
        err_sq += d * d;
        ref_sq += rv * rv;
        if (d > rel * std::fabs(rv) + abs_floor) ok = false;
    }
    rel_inf = max_abs / std::max(ref_max, 1e-30);
    rel_l2 = std::sqrt(err_sq / std::max(ref_sq, 1e-30));
    return ok;
}

// ---------------------------------------------------------------------------
// 1+2. reference vectors + tiled-vs-grouped
// ---------------------------------------------------------------------------
void test_ref_vectors(Device& d, StreamHandle st, const std::string& vecdir) {
    const int before = failures_at();
    double grouped_min = 1e9; // worst (smallest) miss distance vs the WRONG map
    double worst_o = 0, worst_state = 0;

    for (const char* shape : {"flash", "b35"}) {
        for (uint32_t M : {1u, 4u, 16u}) {
            const std::string path = vecdir + "/gdn_" + shape + "_m" + std::to_string(M) +
                                     ".bin";
            VecFile v;
            if (!load_vec_file(path, v)) {
                ember_test::expect_true(false, "load " + path);
                continue;
            }
            const VecHeader& h = v.h;
            const uint32_t B = h.B, S = h.S, cd = v.conv_dim(), n_v = h.n_v, vd = h.vd;
            GdnDims dm{h.kd, h.vd, h.n_qk, h.n_v};

            DeviceBuffer bstate = push(d, v.S0, uint64_t(B) * v.state_f() * 4, "g.state");
            DeviceBuffer bhist = push(d, v.hist0, uint64_t(B) * v.hist_f() * 4, "g.hist");
            DeviceBuffer bwconv = push(d, v.w_conv, uint64_t(cd) * 4 * 4, "g.wconv");
            DeviceBuffer bssa = push(d, v.ssm_a, uint64_t(n_v) * 4, "g.ssm_a");
            DeviceBuffer bdtb = push(d, v.dt_bias, uint64_t(n_v) * 4, "g.dtb");
            DeviceBuffer bnw = push(d, v.norm_w, uint64_t(kHd) * 4, "g.normw");
            DeviceBuffer boraw = d.alloc(uint64_t(B) * M * vd * 4, "g.oraw", MemClass::Workspace);
            DeviceBuffer bo = d.alloc(uint64_t(B) * M * vd * 4, "g.o", MemClass::Workspace);
            DeviceBuffer bqkv = d.alloc(uint64_t(B) * M * cd * 4, "g.qkv", MemClass::Workspace);
            DeviceBuffer bz = d.alloc(uint64_t(B) * M * vd * 4, "g.z", MemClass::Workspace);
            DeviceBuffer ba = d.alloc(uint64_t(B) * M * n_v * 4, "g.a", MemClass::Workspace);
            DeviceBuffer bb = d.alloc(uint64_t(B) * M * n_v * 4, "g.b", MemClass::Workspace);

            std::vector<float> step_qkv(uint64_t(B) * M * cd);
            std::vector<float> step_z(uint64_t(B) * M * vd);
            std::vector<float> step_a(uint64_t(B) * M * n_v);
            std::vector<float> step_b(uint64_t(B) * M * n_v);
            std::vector<float> got_o(uint64_t(B) * M * vd);

            double case_o = 0;
            for (uint32_t step = 0; step < S; ++step) {
                for (uint32_t s = 0; s < B; ++s) {
                    for (uint32_t t = 0; t < M; ++t) {
                        std::memcpy(&step_qkv[(uint64_t(s) * M + t) * cd], v.row(v.qkv_pre, s, step, t, cd),
                                    cd * 4);
                        std::memcpy(&step_z[(uint64_t(s) * M + t) * vd], v.row(v.z, s, step, t, vd),
                                    vd * 4);
                        std::memcpy(&step_a[(uint64_t(s) * M + t) * n_v], v.row(v.a, s, step, t, n_v),
                                    n_v * 4);
                        std::memcpy(&step_b[(uint64_t(s) * M + t) * n_v], v.row(v.b, s, step, t, n_v),
                                    n_v * 4);
                    }
                }
                d.memcpy_h2d(bqkv.dev, step_qkv.data(), step_qkv.size() * 4);
                d.memcpy_h2d(bz.dev, step_z.data(), step_z.size() * 4);
                d.memcpy_h2d(ba.dev, step_a.data(), step_a.size() * 4);
                d.memcpy_h2d(bb.dev, step_b.data(), step_b.size() * 4);

                ember::kern::gdn_step(d, st, bqkv.dev, bz.dev, ba.dev, bb.dev, bwconv.dev,
                                      bssa.dev, bdtb.dev, bnw.dev, bstate.dev, bhist.dev,
                                      boraw.dev, bo.dev, B, M, dm, v.state_f(), v.hist_f(),
                                      h.l2_eps, h.norm_eps);
                pull(d, got_o.data(), bo);

                for (uint32_t s = 0; s < B; ++s) {
                    const float* oref_s = v.o_ref + ((uint64_t(s) * S + step) * M) * vd;
                    const float* ogrp_s = v.o_grp + ((uint64_t(s) * S + step) * M) * vd;
                    const float* got_s = got_o.data() + uint64_t(s) * M * vd;
                    const double mo = max_abs_diff(got_s, oref_s, uint64_t(M) * vd);
                    const double mg = max_abs_diff(got_s, ogrp_s, uint64_t(M) * vd);
                    case_o = std::max(case_o, mo);
                    worst_o = std::max(worst_o, mo);
                    if (mg < grouped_min) grouped_min = mg;
                    if (mo > kTolOAbs) {
                        std::fprintf(stderr,
                                     "  o mismatch %s M=%u slot=%u step=%u: max-abs %.3e\n",
                                     shape, M, s, step, mo);
                    }
                    check_true(mo <= kTolOAbs, "o vs ref within 1e-4");
                }
            }
            std::printf("  %s M=%-2u: 3 steps x 2 slots, o max-abs %.2e\n", shape, M, case_o);

            std::vector<float> got_state(uint64_t(B) * v.state_f());
            pull(d, got_state.data(), bstate);
            double rinf, rl2, mabs;
            const bool ok = state_close(got_state.data(), v.state_ref, got_state.size(),
                                        kTolStateRel, kStateAbsFloor, rinf, rl2, mabs);
            worst_state = std::max(worst_state, rl2);
            check_true(ok, std::string(shape) + " M=" + std::to_string(M) +
                               " final state rel <= 1e-5");
            std::printf("    state: rel-l2 %.2e rel-inf %.2e max-abs %.2e\n", rl2, rinf, mabs);

            d.free(bstate); d.free(bhist); d.free(bwconv); d.free(bssa); d.free(bdtb);
            d.free(bnw); d.free(boraw); d.free(bo); d.free(bqkv); d.free(bz); d.free(ba);
            d.free(bb);
        }
    }
    std::printf("  worst o max-abs %.3e, worst state rel-l2 %.3e\n", worst_o, worst_state);

    // the wrong (HF grouped) mapping must FAIL loudly
    check_true(grouped_min > kGroupedMinDiff,
               "tiled kernel output must NOT match the grouped-mapping ref");
    std::printf("  tiled-vs-grouped: smallest miss vs the WRONG mapping %.3e (> %.1e)\n",
                grouped_min, kGroupedMinDiff);
    section_ok("gdn_ref_vectors", before);
}

// ---------------------------------------------------------------------------
// 3. MTP verify + commit == first-c tokens, bit-exact
// ---------------------------------------------------------------------------
void test_commit(Device& d, StreamHandle st, const std::string& vecdir) {
    const int before = failures_at();
    for (const char* shape : {"flash", "b35"}) {
        for (uint32_t M : {1u, 4u, 16u}) {
            const std::string path = vecdir + "/gdn_" + shape + "_m" + std::to_string(M) +
                                     ".bin";
            VecFile v;
            if (!load_vec_file(path, v)) continue;
            const VecHeader& h = v.h;
            const uint32_t B = h.B, cd = v.conv_dim(), n_v = h.n_v, vd = h.vd;
            GdnDims dm{h.kd, h.vd, h.n_qk, h.n_v};
            const GdnScratchLayout L = ember::kern::gdn_scratch_layout(dm, M);

            // this test uses only step 0's token rows
            std::vector<float> in_qkv(uint64_t(B) * M * cd), in_z(uint64_t(B) * M * vd);
            std::vector<float> in_a(uint64_t(B) * M * n_v), in_b(uint64_t(B) * M * n_v);
            for (uint32_t s = 0; s < B; ++s)
                for (uint32_t t = 0; t < M; ++t) {
                    std::memcpy(&in_qkv[(uint64_t(s) * M + t) * cd], v.row(v.qkv_pre, s, 0, t, cd), cd * 4);
                    std::memcpy(&in_z[(uint64_t(s) * M + t) * vd], v.row(v.z, s, 0, t, vd), vd * 4);
                    std::memcpy(&in_a[(uint64_t(s) * M + t) * n_v], v.row(v.a, s, 0, t, n_v),
                                n_v * 4);
                    std::memcpy(&in_b[(uint64_t(s) * M + t) * n_v], v.row(v.b, s, 0, t, n_v),
                                n_v * 4);
                }

            DeviceBuffer bwconv = push(d, v.w_conv, uint64_t(cd) * 4 * 4, "c.wconv");
            DeviceBuffer bssa = push(d, v.ssm_a, uint64_t(n_v) * 4, "c.ssm_a");
            DeviceBuffer bdtb = push(d, v.dt_bias, uint64_t(n_v) * 4, "c.dtb");
            DeviceBuffer bnw = push(d, v.norm_w, uint64_t(kHd) * 4, "c.normw");
            DeviceBuffer bqkv = push(d, in_qkv.data(), in_qkv.size() * 4, "c.qkv");
            DeviceBuffer bz = push(d, in_z.data(), in_z.size() * 4, "c.z");
            DeviceBuffer ba = push(d, in_a.data(), in_a.size() * 4, "c.a");
            DeviceBuffer bb = push(d, in_b.data(), in_b.size() * 4, "c.b");

            const uint64_t st_bytes = uint64_t(B) * v.state_f() * 4;
            const uint64_t hi_bytes = uint64_t(B) * v.hist_f() * 4;
            DeviceBuffer bs0 = push(d, v.S0, st_bytes, "c.s0");
            DeviceBuffer bhist = push(d, v.hist0, hi_bytes, "c.hist");
            DeviceBuffer bs1 = d.alloc(st_bytes, "c.s1", MemClass::State);
            DeviceBuffer bscr = d.alloc(uint64_t(B) * L.total * 4, "c.scratch", MemClass::Workspace);
            DeviceBuffer boraw = d.alloc(uint64_t(B) * M * vd * 4, "c.oraw", MemClass::Workspace);
            DeviceBuffer bo = d.alloc(uint64_t(B) * M * vd * 4, "c.o", MemClass::Workspace);
            DeviceBuffer bref_s = d.alloc(st_bytes, "c.refs", MemClass::State);
            DeviceBuffer bref_h = d.alloc(hi_bytes, "c.refh", MemClass::State);
            DeviceBuffer broaw = d.alloc(uint64_t(B) * M * vd * 4, "c.roraw", MemClass::Workspace);
            DeviceBuffer bro = d.alloc(uint64_t(B) * M * vd * 4, "c.ro", MemClass::Workspace);

            // verify once (S1 + scratch), then the reference full step
            ember::kern::gdn_step_verify(d, st, bqkv.dev, bz.dev, ba.dev, bb.dev, bwconv.dev,
                                         bssa.dev, bdtb.dev, bnw.dev, bs0.dev, bhist.dev,
                                         bs1.dev, bscr.dev, L.total, boraw.dev, bo.dev, B, M,
                                         dm, v.state_f(), v.hist_f(), h.l2_eps, h.norm_eps);
            d.memcpy_h2d(bref_s.dev, v.S0, st_bytes);
            d.memcpy_h2d(bref_h.dev, v.hist0, hi_bytes);
            ember::kern::gdn_step(d, st, bqkv.dev, bz.dev, ba.dev, bb.dev, bwconv.dev,
                                  bssa.dev, bdtb.dev, bnw.dev, bref_s.dev, bref_h.dev,
                                  broaw.dev, bro.dev, B, M, dm, v.state_f(), v.hist_f(),
                                  h.l2_eps, h.norm_eps);

            // verify's o must be bit-identical to the full step's o
            {
                std::vector<float> ov(uint64_t(B) * M * vd), rv(uint64_t(B) * M * vd);
                pull(d, ov.data(), bo);
                pull(d, rv.data(), bro);
                check_true(hip_test::bits_equal(ov.data(), rv.data(), ov.size() * 4),
                           std::string(shape) + " verify o == step o (bits)");
            }

            std::vector<float> got_s(st_bytes / 4), got_h(hi_bytes / 4);
            std::vector<float> ref_s(st_bytes / 4), ref_h(hi_bytes / 4);
            for (uint32_t c = 0; c <= M; ++c) {
                // reference: run only the first c tokens from the same start
                if (c == 0) {
                    std::memcpy(ref_s.data(), v.S0, st_bytes);
                    std::memcpy(ref_h.data(), v.hist0, hi_bytes);
                } else {
                    std::vector<float> cq(uint64_t(B) * c * cd), cz(uint64_t(B) * c * vd);
                    std::vector<float> ca(uint64_t(B) * c * n_v), cb(uint64_t(B) * c * n_v);
                    for (uint32_t s = 0; s < B; ++s)
                        for (uint32_t t = 0; t < c; ++t) {
                            std::memcpy(&cq[(uint64_t(s) * c + t) * cd],
                                        &in_qkv[(uint64_t(s) * M + t) * cd], cd * 4);
                            std::memcpy(&cz[(uint64_t(s) * c + t) * vd],
                                        &in_z[(uint64_t(s) * M + t) * vd], vd * 4);
                            std::memcpy(&ca[(uint64_t(s) * c + t) * n_v],
                                        &in_a[(uint64_t(s) * M + t) * n_v], n_v * 4);
                            std::memcpy(&cb[(uint64_t(s) * c + t) * n_v],
                                        &in_b[(uint64_t(s) * M + t) * n_v], n_v * 4);
                        }
                    DeviceBuffer bcq = push(d, cq.data(), cq.size() * 4, "c.cq");
                    DeviceBuffer bcz = push(d, cz.data(), cz.size() * 4, "c.cz");
                    DeviceBuffer bca = push(d, ca.data(), ca.size() * 4, "c.ca");
                    DeviceBuffer bcb = push(d, cb.data(), cb.size() * 4, "c.cb");
                    d.memcpy_h2d(bref_s.dev, v.S0, st_bytes);
                    d.memcpy_h2d(bref_h.dev, v.hist0, hi_bytes);
                    ember::kern::gdn_step(d, st, bcq.dev, bcz.dev, bca.dev, bcb.dev, bwconv.dev,
                                          bssa.dev, bdtb.dev, bnw.dev, bref_s.dev, bref_h.dev,
                                          boraw.dev, bo.dev, B, c, dm, v.state_f(), v.hist_f(),
                                          h.l2_eps, h.norm_eps);
                    d.free(bcq); d.free(bcz); d.free(bca); d.free(bcb);
                    pull(d, ref_s.data(), bref_s);
                    pull(d, ref_h.data(), bref_h);
                }
                // test path: reset S0 + hist, then commit(c)
                d.memcpy_h2d(bs0.dev, v.S0, st_bytes);
                d.memcpy_h2d(bhist.dev, v.hist0, hi_bytes);
                ember::kern::gdn_commit(d, st, bscr.dev, L.total, bs0.dev, bs1.dev, bhist.dev,
                                       B, M, c, dm, v.state_f(), v.hist_f());
                pull(d, got_s.data(), bs0);
                pull(d, got_h.data(), bhist);
                const bool ok_s = hip_test::bits_equal(got_s.data(), ref_s.data(), st_bytes);
                const bool ok_h = hip_test::bits_equal(got_h.data(), ref_h.data(), hi_bytes);
                if (!ok_s || !ok_h) {
                    std::fprintf(stderr, "  commit mismatch %s M=%u c=%u: state %d hist %d\n",
                                 shape, M, c, int(ok_s), int(ok_h));
                }
                check_true(ok_s,
                           std::string(shape) + " commit(c=" + std::to_string(c) +
                               ") state == first-c step (bits)");
                check_true(ok_h,
                           std::string(shape) + " commit(c=" + std::to_string(c) +
                               ") hist == first-c step (bits)");
            }
            std::printf("  %s M=%-2u: commit(c) bit-exact for all c in 0..%u (incl. S1 copy)\n",
                        shape, M, M);

            d.free(bwconv); d.free(bssa); d.free(bdtb); d.free(bnw); d.free(bqkv);
            d.free(bz); d.free(ba); d.free(bb); d.free(bs0); d.free(bhist); d.free(bs1);
            d.free(bscr); d.free(boraw); d.free(bo); d.free(bref_s); d.free(bref_h);
            d.free(broaw); d.free(bro);
        }
    }
    section_ok("gdn_mtp_commit", before);
}

// ---------------------------------------------------------------------------
// 4. determinism
// ---------------------------------------------------------------------------
void test_determinism(Device& d, StreamHandle st, const std::string& vecdir) {
    const int before = failures_at();
    for (const char* shape : {"flash", "b35"}) {
        const std::string path = vecdir + "/gdn_" + shape + "_m4.bin";
        VecFile v;
        if (!load_vec_file(path, v)) continue;
        const VecHeader& h = v.h;
        const uint32_t B = h.B, S = h.S, M = h.M, cd = v.conv_dim(), n_v = h.n_v,
                       vd = h.vd;
        GdnDims dm{h.kd, h.vd, h.n_qk, h.n_v};

        std::vector<std::vector<float>> runs_o(S), runs_state(1);
        for (uint32_t run = 0; run < 3; ++run) {
            DeviceBuffer bstate = push(d, v.S0, uint64_t(B) * v.state_f() * 4, "d.s");
            DeviceBuffer bhist = push(d, v.hist0, uint64_t(B) * v.hist_f() * 4, "d.h");
            DeviceBuffer bwconv = push(d, v.w_conv, uint64_t(cd) * 4 * 4, "d.wc");
            DeviceBuffer bssa = push(d, v.ssm_a, uint64_t(n_v) * 4, "d.sa");
            DeviceBuffer bdtb = push(d, v.dt_bias, uint64_t(n_v) * 4, "d.db");
            DeviceBuffer bnw = push(d, v.norm_w, uint64_t(kHd) * 4, "d.nw");
            DeviceBuffer boraw = d.alloc(uint64_t(B) * M * vd * 4, "d.or", MemClass::Workspace);
            DeviceBuffer bo = d.alloc(uint64_t(B) * M * vd * 4, "d.o", MemClass::Workspace);
            DeviceBuffer bqkv = d.alloc(uint64_t(B) * M * cd * 4, "d.q", MemClass::Workspace);
            DeviceBuffer bz = d.alloc(uint64_t(B) * M * vd * 4, "d.z", MemClass::Workspace);
            DeviceBuffer ba = d.alloc(uint64_t(B) * M * n_v * 4, "d.a", MemClass::Workspace);
            DeviceBuffer bb = d.alloc(uint64_t(B) * M * n_v * 4, "d.b", MemClass::Workspace);

            std::vector<float> step_qkv(uint64_t(B) * M * cd), step_z(uint64_t(B) * M * vd);
            std::vector<float> step_a(uint64_t(B) * M * n_v), step_b(uint64_t(B) * M * n_v);
            for (uint32_t step = 0; step < S; ++step) {
                for (uint32_t s = 0; s < B; ++s)
                    for (uint32_t t = 0; t < M; ++t) {
                        std::memcpy(&step_qkv[(uint64_t(s) * M + t) * cd],
                                    v.row(v.qkv_pre, s, step, t, cd), cd * 4);
                        std::memcpy(&step_z[(uint64_t(s) * M + t) * vd],
                                    v.row(v.z, s, step, t, vd), vd * 4);
                        std::memcpy(&step_a[(uint64_t(s) * M + t) * n_v],
                                    v.row(v.a, s, step, t, n_v), n_v * 4);
                        std::memcpy(&step_b[(uint64_t(s) * M + t) * n_v],
                                    v.row(v.b, s, step, t, n_v), n_v * 4);
                    }
                d.memcpy_h2d(bqkv.dev, step_qkv.data(), step_qkv.size() * 4);
                d.memcpy_h2d(bz.dev, step_z.data(), step_z.size() * 4);
                d.memcpy_h2d(ba.dev, step_a.data(), step_a.size() * 4);
                d.memcpy_h2d(bb.dev, step_b.data(), step_b.size() * 4);
                ember::kern::gdn_step(d, st, bqkv.dev, bz.dev, ba.dev, bb.dev, bwconv.dev,
                                      bssa.dev, bdtb.dev, bnw.dev, bstate.dev, bhist.dev,
                                      boraw.dev, bo.dev, B, M, dm, v.state_f(), v.hist_f(),
                                      h.l2_eps, h.norm_eps);
                std::vector<float> o(uint64_t(B) * M * vd);
                pull(d, o.data(), bo);
                if (run == 0) runs_o[step] = o;
                else
                    check_true(hip_test::bits_equal(o.data(), runs_o[step].data(), o.size() * 4),
                               std::string(shape) + " o bit-identical across runs");
            }
            std::vector<float> svec(uint64_t(B) * v.state_f());
            pull(d, svec.data(), bstate);
            if (run == 0) runs_state[0] = svec;
            else
                check_true(hip_test::bits_equal(svec.data(), runs_state[0].data(), svec.size() * 4),
                           std::string(shape) + " state bit-identical across runs");
            d.free(bstate); d.free(bhist); d.free(bwconv); d.free(bssa); d.free(bdtb);
            d.free(bnw); d.free(boraw); d.free(bo); d.free(bqkv); d.free(bz); d.free(ba);
            d.free(bb);
        }
        std::printf("  %s: 3 runs bit-identical (o per step + final state)\n", shape);
    }
    section_ok("gdn_determinism", before);
}

// ---------------------------------------------------------------------------
// 5. optional real-layer check
// ---------------------------------------------------------------------------
void test_golden(Device& d, StreamHandle st, const std::string& vecdir) {
    const int before = failures_at();
    const std::string path = vecdir + "/gdn_golden_l0.bin";
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::printf("skip golden (no %s; run gen_gdn_vectors.py --golden)\n", path.c_str());
        return;
    }
    uint32_t magic = 0, ver = 0, T = 0, kd = 0, vd = 0, n_qk = 0, n_v = 0;
    float l2_eps = 1e-6f, norm_eps = 1e-6f;
    f.read(reinterpret_cast<char*>(&magic), 4);
    f.read(reinterpret_cast<char*>(&ver), 4);
    if (magic != 0x47444745u || ver != 1u) {
        ember_test::expect_true(false, "golden magic/version");
        return;
    }
    f.read(reinterpret_cast<char*>(&T), 4);
    f.read(reinterpret_cast<char*>(&kd), 4);
    f.read(reinterpret_cast<char*>(&vd), 4);
    f.read(reinterpret_cast<char*>(&n_qk), 4);
    f.read(reinterpret_cast<char*>(&n_v), 4);
    f.read(reinterpret_cast<char*>(&l2_eps), 4);
    f.read(reinterpret_cast<char*>(&norm_eps), 4);
    f.seekg(0, std::ios::end);
    const uint64_t total = uint64_t(f.tellg());
    f.seekg(36);
    std::vector<float> buf(size_t((total - 36) / 4));
    f.read(reinterpret_cast<char*>(buf.data()), std::streamsize(total - 36));

    const uint32_t cd = 2 * kd + vd;
    const uint64_t st_f = uint64_t(n_v) * kHd * kHd;
    uint64_t o = 0;
    auto take = [&](uint64_t n) {
        const float* p = buf.data() + o;
        o += n;
        return p;
    };
    const float* w_conv = take(uint64_t(cd) * 4);
    const float* ssm_a = take(n_v);
    const float* dt_bias = take(n_v);
    const float* norm_w = take(kHd);
    const float* qkv_pre = take(uint64_t(T) * cd);
    const float* z = take(uint64_t(T) * vd);
    const float* a = take(uint64_t(T) * n_v);
    const float* b = take(uint64_t(T) * n_v);
    const float* o_ref = take(uint64_t(T) * vd);
    const float* state_ref = take(st_f);

    GdnDims dm{kd, vd, n_qk, n_v};
    std::vector<float> zstate(st_f, 0.0f), zhist(uint64_t(3) * cd, 0.0f);
    DeviceBuffer bstate = push(d, zstate.data(), st_f * 4, "gd.s");
    DeviceBuffer bhist = push(d, zhist.data(), zhist.size() * 4, "gd.h");
    DeviceBuffer bwconv = push(d, w_conv, uint64_t(cd) * 4 * 4, "gd.wc");
    DeviceBuffer bssa = push(d, ssm_a, uint64_t(n_v) * 4, "gd.sa");
    DeviceBuffer bdtb = push(d, dt_bias, uint64_t(n_v) * 4, "gd.db");
    DeviceBuffer bnw = push(d, norm_w, uint64_t(kHd) * 4, "gd.nw");
    DeviceBuffer bqkv = push(d, qkv_pre, uint64_t(T) * cd * 4, "gd.q");
    DeviceBuffer bz = push(d, z, uint64_t(T) * vd * 4, "gd.z");
    DeviceBuffer ba = push(d, a, uint64_t(T) * n_v * 4, "gd.a");
    DeviceBuffer bb = push(d, b, uint64_t(T) * n_v * 4, "gd.b");
    DeviceBuffer boraw = d.alloc(uint64_t(T) * vd * 4, "gd.or", MemClass::Workspace);
    DeviceBuffer bo = d.alloc(uint64_t(T) * vd * 4, "gd.o", MemClass::Workspace);

    ember::kern::gdn_step(d, st, bqkv.dev, bz.dev, ba.dev, bb.dev, bwconv.dev, bssa.dev,
                          bdtb.dev, bnw.dev, bstate.dev, bhist.dev, boraw.dev, bo.dev, 1, T,
                          dm, st_f, uint64_t(3) * cd, l2_eps, norm_eps);
    std::vector<float> got_o(uint64_t(T) * vd);
    pull(d, got_o.data(), bo);
    const double mo = max_abs_diff(got_o.data(), o_ref, got_o.size());
    check_true(mo <= kTolOAbs, "golden o vs ref dump within 1e-4");
    std::vector<float> got_state(st_f);
    pull(d, got_state.data(), bstate);
    // Golden dump comes from RefModel::forward_prefill (chunk_gated_delta_rule,
    // max|state| ~ 5.0), which differs from recurrent fp32 accumulation by up
    // to ~9.5e-7 max-abs (~5.5e-7 on entries ~0.036); use a 1e-6 floor.
    double rinf, rl2, mabs;
    const bool ok = state_close(got_state.data(), state_ref, st_f, kTolStateRel,
                                1e-6, rinf, rl2, mabs);
    check_true(ok, "golden state vs ref dump rel <= 1e-5");
    std::printf("  golden l0 (real GSQ-RCO weights, %u tokens): o max-abs %.2e, "
                "state rel-l2 %.2e rel-inf %.2e max-abs %.2e\n",
                T, mo, rl2, rinf, mabs);

    d.free(bstate); d.free(bhist); d.free(bwconv); d.free(bssa); d.free(bdtb); d.free(bnw);
    d.free(bqkv); d.free(bz); d.free(ba); d.free(bb); d.free(boraw); d.free(bo);
    section_ok("gdn_golden_l0", before);
}

// ---------------------------------------------------------------------------
// 6. timing
// ---------------------------------------------------------------------------
struct StepTiming {
    std::string shape;
    uint32_t M;
    double step_us, norm_us, core_us;
};

StepTiming time_shape(Device& d, StreamHandle st, const char* shape, uint32_t kd, uint32_t vd,
                      uint32_t n_qk, uint32_t n_v, uint32_t M, uint32_t reps) {
    GdnDims dm{kd, vd, n_qk, n_v};
    const uint32_t cd = 2 * kd + vd;
    const uint64_t st_f = uint64_t(n_v) * kHd * kHd;
    Rng rng(0x7106D1CE);
    std::vector<float> qkv(uint64_t(M) * cd), z(uint64_t(M) * vd), a(uint64_t(M) * n_v),
        b(uint64_t(M) * n_v), wc(uint64_t(cd) * 4), sa(n_v), db(n_v), nw(kHd);
    for (auto& x : qkv) x = rng.uniform(-1.f, 1.f);
    for (auto& x : z) x = rng.uniform(-1.f, 1.f);
    for (auto& x : a) x = rng.uniform(-1.f, 1.f);
    for (auto& x : b) x = rng.uniform(-1.f, 1.f);
    for (auto& x : wc) x = rng.uniform(-0.2f, 0.2f);
    for (auto& x : sa) x = -rng.uniform(0.2f, 1.5f);
    for (auto& x : db) x = rng.uniform(-0.5f, 0.0f);
    for (auto& x : nw) x = rng.uniform(0.7f, 1.3f);
    std::vector<float> zstate(st_f, 0.0f), zhist(uint64_t(3) * cd, 0.0f);

    DeviceBuffer bs = push(d, zstate.data(), st_f * 4, "t.s");
    DeviceBuffer bh = push(d, zhist.data(), zhist.size() * 4, "t.h");
    DeviceBuffer bwc = push(d, wc.data(), wc.size() * 4, "t.wc");
    DeviceBuffer bsa = push(d, sa.data(), sa.size() * 4, "t.sa");
    DeviceBuffer bdb = push(d, db.data(), db.size() * 4, "t.db");
    DeviceBuffer bnw = push(d, nw.data(), nw.size() * 4, "t.nw");
    DeviceBuffer bq = push(d, qkv.data(), qkv.size() * 4, "t.q");
    DeviceBuffer bzz = push(d, z.data(), z.size() * 4, "t.z");
    DeviceBuffer ba_ = push(d, a.data(), a.size() * 4, "t.a");
    DeviceBuffer bb_ = push(d, b.data(), b.size() * 4, "t.b");
    DeviceBuffer bor = d.alloc(uint64_t(M) * vd * 4, "t.or", MemClass::Workspace);
    DeviceBuffer bo = d.alloc(uint64_t(M) * vd * 4, "t.o", MemClass::Workspace);

    auto step_fn = [&]() {
        ember::kern::gdn_step(d, st, bq.dev, bzz.dev, ba_.dev, bb_.dev, bwc.dev, bsa.dev,
                              bdb.dev, bnw.dev, bs.dev, bh.dev, bor.dev, bo.dev, 1, M, dm,
                              st_f, uint64_t(3) * cd, 1e-6f, 1e-6f);
    };
    for (uint32_t i = 0; i < 3; ++i) step_fn();
    d.sync_stream(st);
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < reps; ++i) step_fn();
    d.sync_stream(st);
    auto t1 = std::chrono::steady_clock::now();
    const double step_us =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / reps;

    auto norm_fn = [&]() {
        ember::kern::gdn_gated_norm(d, st, bor.dev, bzz.dev, bnw.dev, bo.dev, M, n_v, kHd,
                                    1e-6f);
    };
    for (uint32_t i = 0; i < 3; ++i) norm_fn();
    d.sync_stream(st);
    t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < reps; ++i) norm_fn();
    d.sync_stream(st);
    t1 = std::chrono::steady_clock::now();
    const double norm_us =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / reps;

    d.free(bs); d.free(bh); d.free(bwc); d.free(bsa); d.free(bdb); d.free(bnw); d.free(bq);
    d.free(bzz); d.free(ba_); d.free(bb_); d.free(bor); d.free(bo);
    return StepTiming{shape, M, step_us, norm_us, step_us - norm_us};
}

void write_json(const std::string& path, const std::vector<StepTiming>& ts,
                const std::string& gpu) {
    std::string j = "{\n  \"label\": \"native\",\n  \"gpu\": \"" + gpu +
                    "\",\n  \"kernels\": \"ember::kern::gdn_step (core + gated norm)\",\n"
                    "  \"timings_us\": [\n";
    for (size_t i = 0; i < ts.size(); ++i) {
        char line[256];
        std::snprintf(line, sizeof line,
                      "    {\"shape\": \"%s\", \"M\": %u, \"step_us\": %.2f, "
                      "\"norm_us\": %.2f, \"core_us\": %.2f}%s\n",
                      ts[i].shape.c_str(), ts[i].M, ts[i].step_us, ts[i].norm_us,
                      ts[i].core_us, i + 1 < ts.size() ? "," : "");
        j += line;
    }
    j += "  ]\n}\n";
    std::error_code ec;
    std::filesystem::path p(path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path(), ec);
    std::ofstream out(path, std::ios::binary);
    if (out) out.write(j.data(), std::streamsize(j.size()));
}

} // namespace

int main(int argc, char** argv) {
    std::string vecdir = argc > 1 ? argv[1] : "build-gdn/vectors";
    {
        const char* cands[] = {"build-gdn/vectors", "build-hip/vectors",
                               "build-p1a-hip/vectors"};
        std::error_code ec;
        if (!std::filesystem::exists(vecdir + "/gdn_flash_m1.bin", ec)) {
            for (const char* c : cands) {
                if (std::filesystem::exists(std::string(c) + "/gdn_flash_m1.bin", ec)) {
                    vecdir = c;
                    break;
                }
            }
        }
    }
    std::printf("ember P1b-A1 GDN GPU tests (vectors: %s)\n", vecdir.c_str());

    auto d = Device::open();
    if (d->is_null()) {
        std::fprintf(stderr, "FAIL: no ROCm/HIP GPU device available\n");
        return 2;
    }
    StreamHandle st = d->make_stream();

    test_ref_vectors(*d, st, vecdir);
    test_commit(*d, st, vecdir);
    test_determinism(*d, st, vecdir);
    test_golden(*d, st, vecdir);

    // timing (native label; the run wrapper pins the 7900 XTX)
    std::vector<StepTiming> ts;
    ts.push_back(time_shape(*d, st, "flash", 2048, 6144, 16, 48, 1, 50));
    ts.push_back(time_shape(*d, st, "flash", 2048, 6144, 16, 48, 4, 50));
    ts.push_back(time_shape(*d, st, "flash", 2048, 6144, 16, 48, 16, 50));
    ts.push_back(time_shape(*d, st, "b35", 2048, 4096, 16, 32, 1, 50));
    std::printf("\nGDN per-layer step timing (native, %s, 50 reps back-to-back):\n",
                d->info().name.c_str());
    std::printf("  %-6s M=%-2u step %7.2f us  (core %7.2f + norm %6.2f)\n", "flash", 1,
                ts[0].step_us, ts[0].core_us, ts[0].norm_us);
    for (size_t i = 1; i < ts.size(); ++i) {
        std::printf("  %-6s M=%-2u step %7.2f us  (core %7.2f + norm %6.2f)\n",
                    ts[i].shape.c_str(), ts[i].M, ts[i].step_us, ts[i].core_us,
                    ts[i].norm_us);
    }
    write_json(vecdir + "/gdn_timing.json", ts, d->info().name);
    if (const char* wr = std::getenv("EMBER_WRITE_GDN_RESULT"); wr && *wr) {
        write_json(wr, ts, d->info().name);
    }

    d->destroy_stream(st);
    const int passed = checks_total() - ember_test::failures();
    std::printf("%s: P1b-A1 GDN suite, %d/%d checks passed, %d failure%s\n",
                ember_test::failures() == 0 ? "PASS" : "FAIL", passed, checks_total(),
                ember_test::failures(), ember_test::failures() == 1 ? "" : "s");
    return ember_test::failures() == 0 ? 0 : 1;
}
