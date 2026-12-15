// ember — GPU tests for the FITQ decode kernels (kernels_fitq_{had,gemv,moe}.hip).
//
// GPU test binary (build with -DEMBER_ENABLE_HIP=ON; run directly or via -DEMBER_ENABLE_HIP_TESTS=ON).
// Oracle: the header-only FITQ reference in include/ember/fitq.h (§6.6 ring decoder, fp32
// ascending-stride Hadamard, §9.2 A8, §9.3 epilogue) — this binary links nothing but the kernel
// library and the runtime, so it also builds under the repo's tests/hip glob unchanged.
//
//   had_in + A8 and had_out : bit-identical to the CPU reference (xt, q, amax, sum, y)
//   fitq_gemv               : 7 trellis codes + plain8, M in {1, 2, 4, 7, 16}, rot_out in
//                             {1, 16, 64, 128}: bit-identical to the CPU A8 reference, cos >= 0.99999,
//                             3x bitwise determinism
//   fitq_moe_decode         : heterogeneous layer (gate_up and down codes t2..t6 + plain8 mixed, per-
//                             expert rot blocks), Flash (H 2560, F 640, top-10) and 35B (H 2048,
//                             F 512, top-8) shapes, M in {1, 4}: cos >= 0.99999 vs the CPU pipeline,
//                             3x bitwise determinism
#include "ember/fitq.h"
#include "ember/kernels_fitq.h"
#include "ember/runtime.h"

#include "../cpu/harness.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

using namespace ember;
using namespace ember_test;
using rt::Device;
using rt::DeviceBuffer;
using rt::MemClass;

namespace {

Device* g_dev = nullptr;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1) {}
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    uint32_t u32() { return uint32_t(next() >> 16); }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * float(double(next() >> 11) * (1.0 / 9007199254740992.0));
    }
};

struct Bufs {
    std::vector<DeviceBuffer> v;
    ~Bufs() {
        for (auto& b : v) g_dev->free(b);
    }
    template <class T>
    T* up(const std::vector<T>& h, const char* name = "fitq.test") {
        DeviceBuffer b = g_dev->alloc(std::max<uint64_t>(h.size() * sizeof(T), 4), name, MemClass::Workspace);
        if (!h.empty()) g_dev->memcpy_h2d(b.dev, h.data(), h.size() * sizeof(T));
        v.push_back(b);
        return static_cast<T*>(b.dev);
    }
    template <class T>
    T* alloc(size_t n, const char* name = "fitq.out") {
        DeviceBuffer b = g_dev->alloc(std::max<uint64_t>(n * sizeof(T), 4), name, MemClass::Workspace);
        v.push_back(b);
        return static_cast<T*>(b.dev);
    }
};

template <class T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    g_dev->memcpy_d2h(h.data(), d, n * sizeof(T));
    return h;
}

const float kUnits[7] = {0.01878814958035946f, 0.020539404824376106f, 0.02089974470436573f, 0.14546477794647217f,
                         0.12019883841276169f, 0.033017490059137344f, 0.036778420209884644f};

std::vector<uint32_t> rand_signs(Rng& g, uint32_t n) {
    std::vector<uint32_t> s((n + 31) / 32);
    for (auto& w : s) w = g.u32();
    if (n % 32) s.back() &= (1u << (n % 32)) - 1u;
    return s;
}

const char* code_name(int c) { return c == fitq::kPlain8 ? "plain8" : fitq::kCodes[c].name; }

// A matrix in host memory + its fully decoded q bytes (decoded once by the §6.6 ring decoder).
struct HMat {
    int code = 0;
    uint32_t N = 0, K = 0, rot_out = 1;
    std::vector<uint32_t> streams;
    std::vector<uint8_t> u8;
    std::vector<uint16_t> s_row;
    std::vector<uint32_t> out_signs;
    float unit = 1.0f;
    std::vector<uint8_t> q; // [N][K]

    fitq::MatrixView view() const {
        fitq::MatrixView m;
        m.code = code;
        m.data = code == fitq::kPlain8 ? static_cast<const void*>(u8.data()) : static_cast<const void*>(streams.data());
        m.s_row = s_row.data();
        m.out_signs = rot_out > 1 ? out_signs.data() : nullptr;
        m.unit = unit;
        m.N = N;
        m.K = K;
        m.rot_out = rot_out;
        return m;
    }
};

HMat make_mat(Rng& g, int code, uint32_t N, uint32_t K, uint32_t rot_out) {
    HMat m;
    m.code = code;
    m.N = N;
    m.K = K;
    m.rot_out = rot_out;
    m.q.resize(size_t(N) * K);
    if (code == fitq::kPlain8) {
        m.u8.resize(size_t(N) * K);
        for (auto& b : m.u8) b = uint8_t(g.u32());
        m.q = m.u8;
    } else {
        const uint32_t W = fitq::kCodes[code].W, nt = K / 16;
        m.streams.resize(size_t(N / 16) * nt * W);
        for (auto& w : m.streams) w = g.u32();
        m.unit = kUnits[code];
        uint8_t q[256];
        for (uint32_t ti = 0; ti < N / 16; ++ti) {
            for (uint32_t tj = 0; tj < nt; ++tj) {
                fitq::decode_ring(code, m.streams.data() + (size_t(ti) * nt + tj) * W, 256, q);
                for (uint32_t p = 0; p < 256; ++p) m.q[size_t(16 * ti + p / 16) * K + 16 * tj + p % 16] = q[p];
            }
        }
    }
    m.s_row.resize(N);
    for (auto& v : m.s_row) v = fitq::f32_to_f16(g.uniform(0.005f, 0.03f) * ((g.u32() & 1) ? 1.f : -1.f));
    m.out_signs = rand_signs(g, N);
    return m;
}

// CPU A8 reference: exact int32 dots on the decoded q, then the shared fp32 tail.
void ref_gemv(const HMat& m, const int8_t* a, const fitq::A8Stats& st, float* y) {
    std::vector<int32_t> acc(m.N);
    for (uint32_t r = 0; r < m.N; ++r) {
        const uint8_t* row = m.q.data() + size_t(r) * m.K;
        int32_t s = 0;
        for (uint32_t j = 0; j < m.K; ++j) s += int32_t(row[j]) * int32_t(a[j]);
        acc[r] = s;
    }
    fitq::finish_rows(m.view(), acc.data(), st, y);
}

struct DevMat {
    kern::FitqMat k;
};

DevMat upload(Bufs& b, const HMat& m) {
    DevMat d;
    d.k.code = uint8_t(m.code);
    d.k.data = m.code == fitq::kPlain8 ? static_cast<const void*>(b.up(m.u8)) : static_cast<const void*>(b.up(m.streams));
    d.k.s_row = b.up(m.s_row);
    d.k.out_signs = b.up(m.out_signs);
    d.k.unit = m.unit;
    d.k.rot_out = m.rot_out;
    return d;
}

double cosine(const float* a, const float* b, size_t n) {
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < n; ++i) {
        ab += double(a[i]) * b[i];
        aa += double(a[i]) * a[i];
        bb += double(b[i]) * b[i];
    }
    return (aa == 0 && bb == 0) ? 1.0 : ab / std::sqrt(aa * bb);
}

} // namespace

// ===========================================================================
EMBER_TEST(had_in_a8_bitexact) {
    Rng g(5);
    int cases = 0, exact = 0;
    struct C {
        uint32_t K, rot;
    };
    for (const C& c : std::vector<C>{{256, 1}, {256, 2}, {256, 32}, {256, 256}, {2560, 512}, {2560, 128},
                                     {10240, 2048}, {4096, 4096}, {640, 128}, {512, 64}}) {
        const uint32_t M = 3;
        std::vector<float> x(size_t(M) * c.K);
        for (auto& v : x) v = g.uniform(-4.f, 4.f);
        x[7] = 9.5f; // a clear amax
        std::vector<uint32_t> sg = rand_signs(g, c.K);
        Bufs b;
        float* dx = b.up(x);
        const uint32_t* ds = b.up(sg);
        float* dxt = b.alloc<float>(x.size());
        int8_t* dq = b.alloc<int8_t>(x.size());
        float* dam = b.alloc<float>(M);
        int32_t* dsum = b.alloc<int32_t>(M);
        kern::fitq_had_in_a8(*g_dev, nullptr, dx, c.K, M, c.K, c.rot > 1 ? ds : nullptr, c.rot, dxt, dq, dam, dsum);
        g_dev->sync_device();
        const auto xt = down(dxt, x.size());
        const auto q = down(dq, x.size());
        const auto am = down(dam, M);
        const auto sm = down(dsum, M);
        bool ok = true;
        for (uint32_t m = 0; m < M; ++m) {
            std::vector<float> rxt(c.K);
            std::vector<int8_t> rq(c.K);
            const fitq::A8Stats st =
                fitq::rotate_quantize(x.data() + size_t(m) * c.K, c.K, sg.data(), c.rot, rxt.data(), rq.data());
            ok &= std::memcmp(rxt.data(), xt.data() + size_t(m) * c.K, size_t(c.K) * 4) == 0;
            ok &= std::memcmp(rq.data(), q.data() + size_t(m) * c.K, c.K) == 0;
            ok &= fitq::f32_to_bits(st.amax127) == fitq::f32_to_bits(am[m]) && st.sum == sm[m];
        }
        ++cases;
        if (ok) ++exact;
        else fail("had_in_a8 K=" + std::to_string(c.K) + " rot=" + std::to_string(c.rot) + " differs from the CPU reference");
    }
    std::printf("       had_in + A8: %d/%d (K, rot_in) cases bit-identical to CPU (x~, q, amax/127, sum)\n", exact, cases);
}

EMBER_TEST(had_out_bitexact) {
    Rng g(6);
    int cases = 0, exact = 0;
    for (uint32_t rot : {1u, 2u, 16u, 64u, 128u, 512u}) {
        const uint32_t M = 4, N = 2560;
        std::vector<float> y(size_t(M) * N);
        for (auto& v : y) v = g.uniform(-2.f, 2.f);
        std::vector<uint32_t> sg = rand_signs(g, N);
        Bufs b;
        float* dy = b.up(y);
        kern::fitq_had_out(*g_dev, nullptr, dy, M, N, b.up(sg), rot);
        g_dev->sync_device();
        const auto gy = down(dy, y.size());
        std::vector<float> ry = y;
        for (uint32_t m = 0; m < M; ++m) fitq::unrotate(ry.data() + size_t(m) * N, N, sg.data(), rot);
        ++cases;
        if (std::memcmp(gy.data(), ry.data(), ry.size() * 4) == 0) ++exact;
        else fail("had_out rot=" + std::to_string(rot) + " differs");
    }
    std::printf("       had_out: %d/%d rot_out cases bit-identical to CPU\n", exact, cases);
}

EMBER_TEST(gemv_all_codes) {
    Rng g(77);
    int cases = 0, bitexact = 0;
    double worst_cos = 1.0;
    for (int code = 0; code <= fitq::kPlain8; ++code) {
        for (uint32_t rot_out : {1u, 16u, 64u, 128u}) {
            const uint32_t N = 256, K = rot_out == 16 ? 272 : 2560; // K = 272: odd tile count
            const HMat m = make_mat(g, code, N, K, rot_out);
            Bufs b;
            const DevMat dm = upload(b, m);
            for (uint32_t M : {1u, 2u, 4u, 7u, 16u}) {
                // activations through the CPU reference R_in + A8 (rot_in = largest pow2 dividing K, <= 4096)
                uint32_t rin = 1;
                while (K % (rin * 2) == 0 && rin * 2 <= 4096) rin *= 2;
                std::vector<uint32_t> si = rand_signs(g, K);
                std::vector<int8_t> a(size_t(M) * K);
                std::vector<fitq::A8Stats> st(M);
                std::vector<float> am(M);
                std::vector<int32_t> sm(M);
                for (uint32_t t = 0; t < M; ++t) {
                    std::vector<float> x(K), xt(K);
                    for (auto& v : x) v = g.uniform(-1.f, 1.f);
                    st[t] = fitq::rotate_quantize(x.data(), K, si.data(), rin, xt.data(), a.data() + size_t(t) * K);
                    am[t] = st[t].amax127;
                    sm[t] = st[t].sum;
                }
                kern::FitqAct act;
                act.q = b.up(a);
                act.amax127 = b.up(am);
                act.sum = b.up(sm);
                act.ld = K;
                std::vector<float> yref(size_t(M) * N);
                for (uint32_t t = 0; t < M; ++t) ref_gemv(m, a.data() + size_t(t) * K, st[t], yref.data() + size_t(t) * N);
                std::vector<std::vector<float>> runs;
                for (int rep = 0; rep < 3; ++rep) {
                    float* dy = b.alloc<float>(size_t(M) * N);
                    kern::fitq_gemv(*g_dev, nullptr, dm.k, act, dy, M, N, K);
                    g_dev->sync_device();
                    runs.push_back(down(dy, size_t(M) * N));
                }
                const bool det = runs[0] == runs[1] && runs[1] == runs[2];
                const double c = cosine(runs[0].data(), yref.data(), yref.size());
                worst_cos = std::min(worst_cos, c);
                const bool exact = std::memcmp(runs[0].data(), yref.data(), yref.size() * 4) == 0;
                ++cases;
                if (exact) ++bitexact;
                if (!det || c < 0.99999) {
                    fail(std::string("gemv ") + code_name(code) + " rot_out=" + std::to_string(rot_out) +
                         " M=" + std::to_string(M) + (det ? "" : " NOT deterministic") + " cos=" + std::to_string(c));
                }
            }
        }
    }
    std::printf("       fitq_gemv: %d cases (8 codes x 4 rot_out x M{1,2,4,7,16}), all 3x deterministic, worst cos %.9f,"
                " bit-identical to CPU: %d/%d\n",
                cases, worst_cos, bitexact, cases);
    expect_eq(uint64_t(bitexact), uint64_t(cases), "gemv bit-identical to the CPU A8 reference");
}

EMBER_TEST(gemm_prefill_parity) {
    Rng g(177);
    int cases = 0, bitexact = 0;
    double worst_cos = 1.0;
    for (int code = 0; code <= fitq::kPlain8; ++code) {
        for (uint32_t rot_out : {1u, 16u, 64u, 128u}) {
            const uint32_t N = 256, K = (rot_out == 16u) ? 272u : 512u;
            const HMat m = make_mat(g, code, N, K, rot_out);
            Bufs b;
            const DevMat dm = upload(b, m);
            for (uint32_t M : {17u, 33u, 64u}) {
                uint32_t rin = 1u;
                while (K % (rin * 2u) == 0u && rin * 2u <= 4096u) rin *= 2u;
                const std::vector<uint32_t> si = rand_signs(g, K);
                std::vector<int8_t> a(size_t(M) * K);
                std::vector<fitq::A8Stats> st(M);
                std::vector<float> am(M);
                std::vector<int32_t> sm(M);
                for (uint32_t t = 0; t < M; ++t) {
                    std::vector<float> x(K), xt(K);
                    for (auto& v : x) v = g.uniform(-1.f, 1.f);
                    st[t] = fitq::rotate_quantize(x.data(), K, si.data(), rin, xt.data(), a.data() + size_t(t) * K);
                    am[t] = st[t].amax127;
                    sm[t] = st[t].sum;
                }
                kern::FitqAct act;
                act.q = b.up(a);
                act.amax127 = b.up(am);
                act.sum = b.up(sm);
                act.ld = K;
                std::vector<float> yref(size_t(M) * N);
                for (uint32_t t = 0; t < M; ++t) ref_gemv(m, a.data() + size_t(t) * K, st[t], yref.data() + size_t(t) * N);
                std::vector<std::vector<float>> runs;
                for (int rep = 0; rep < 3; ++rep) {
                    float* dy = b.alloc<float>(size_t(M) * N);
                    kern::fitq_gemm(*g_dev, nullptr, dm.k, act, dy, M, N, K);
                    g_dev->sync_device();
                    runs.push_back(down(dy, size_t(M) * N));
                }
                const bool det = runs[0] == runs[1] && runs[1] == runs[2];
                const double c = cosine(runs[0].data(), yref.data(), yref.size());
                worst_cos = std::min(worst_cos, c);
                const bool exact = std::memcmp(runs[0].data(), yref.data(), yref.size() * 4) == 0;
                ++cases;
                if (exact) ++bitexact;
                if (!det || c < 0.99999) {
                    fail(std::string("fitq_gemm ") + code_name(code) + " rot_out=" + std::to_string(rot_out) +
                         " M=" + std::to_string(M) + (det ? "" : " NOT deterministic") + " cos=" + std::to_string(c));
                }
            }
        }
    }
    std::printf("       fitq_gemm: %d cases (8 codes x 4 rot_out x M{17,33,64}), all 3x deterministic, worst cos %.9f,"
                " bit-identical to CPU: %d/%d\n",
                cases, worst_cos, bitexact, cases);
    expect_eq(uint64_t(bitexact), uint64_t(cases), "fitq_gemm bit-identical to CPU A8 reference");
}

EMBER_TEST(gemv_refusals) {
    Rng g(3);
    const HMat m = make_mat(g, fitq::kT4, 256, 256, 128);
    Bufs b;
    DevMat dm = upload(b, m);
    kern::FitqAct act;
    act.q = b.alloc<int8_t>(256 * 17);
    act.amax127 = b.alloc<float>(17);
    act.sum = b.alloc<int32_t>(17);
    act.ld = 256;
    float* y = b.alloc<float>(256 * 17);
    EXPECT_THROW_MSG([&] { kern::fitq_gemv(*g_dev, nullptr, dm.k, act, y, 17, 256, 256); }, "M > 16", "M > 16");
    dm.k.rot_out = 256;
    EXPECT_THROW_MSG([&] { kern::fitq_gemv(*g_dev, nullptr, dm.k, act, y, 1, 256, 256); }, "rot_out", "rot_out > 128");
    EXPECT_THROW_MSG([&] { kern::fitq_had_in_a8(*g_dev, nullptr, y, 8192, 1, 8192, nullptr, 8192, y, nullptr, y, nullptr); },
                     "rot_in", "rot_in > 4096");
}

// ===========================================================================
// Heterogeneous MoE
// ===========================================================================
namespace {

struct HExpert {
    HMat gu, dn;
    std::vector<uint32_t> dn_in;
    uint32_t dn_rot_in = 1;
};

void moe_case(const char* label, uint32_t H, uint32_t F, uint32_t E, uint32_t M, uint32_t topk, uint64_t seed,
              int& n_ok, double& worst, int32_t cold_e = -1) {
    Rng g(seed);
    const int codes[8] = {fitq::kT2, fitq::kT2p5, fitq::kT3, fitq::kT3p5, fitq::kT4, fitq::kT5, fitq::kT6, fitq::kPlain8};
    const uint32_t rots[4] = {128, 64, 16, 1};
    uint32_t gu_rot_in = 1;
    while (H % (gu_rot_in * 2) == 0 && gu_rot_in * 2 <= 4096) gu_rot_in *= 2;
    uint32_t dn_rot_max = 1;
    while (F % (dn_rot_max * 2) == 0 && dn_rot_max * 2 <= 4096) dn_rot_max *= 2;
    const std::vector<uint32_t> group = rand_signs(g, H);
    std::vector<HExpert> ex(E);
    for (uint32_t e = 0; e < E; ++e) {
        ex[e].gu = make_mat(g, codes[e % 8], 2 * F, H, rots[e % 4]);
        ex[e].dn = make_mat(g, codes[(e * 3 + 1) % 8], H, F, rots[(e + 1) % 4]);
        ex[e].dn_rot_in = e % 3 == 0 ? dn_rot_max : (e % 3 == 1 ? 32 : 1);
        ex[e].dn_in = rand_signs(g, F);
    }
    // tokens: shared experts across tokens on purpose
    std::vector<int32_t> ids(size_t(M) * topk);
    std::vector<float> w(size_t(M) * topk);
    for (uint32_t t = 0; t < M; ++t) {
        std::vector<int32_t> pick;
        while (pick.size() < topk) {
            const int32_t id = int32_t(g.u32() % E);
            if (std::find(pick.begin(), pick.end(), id) == pick.end()) pick.push_back(id);
        }
        for (uint32_t k = 0; k < topk; ++k) {
            ids[size_t(t) * topk + k] = pick[k];
            w[size_t(t) * topk + k] = g.uniform(0.02f, 0.3f);
        }
    }
    std::vector<int8_t> a(size_t(M) * H);
    std::vector<float> am(M);
    std::vector<int32_t> sm(M);
    std::vector<fitq::A8Stats> st(M);
    for (uint32_t t = 0; t < M; ++t) {
        std::vector<float> x(H), xt(H);
        for (auto& v : x) v = g.uniform(-1.f, 1.f);
        st[t] = fitq::rotate_quantize(x.data(), H, group.data(), gu_rot_in, xt.data(), a.data() + size_t(t) * H);
        am[t] = st[t].amax127;
        sm[t] = st[t].sum;
    }
    // CPU reference: per token, experts in ascending id, R_out,e^-1 before the weighted sum
    std::vector<float> yref(size_t(M) * H, 0.0f);
    for (uint32_t t = 0; t < M; ++t) {
        std::vector<uint32_t> ord(topk);
        std::iota(ord.begin(), ord.end(), 0u);
        std::sort(ord.begin(), ord.end(), [&](uint32_t p, uint32_t q) { return ids[t * topk + p] < ids[t * topk + q]; });
        for (uint32_t k : ord) {
            const int32_t eid = ids[t * topk + k];
            if (eid == cold_e) continue;
            const HExpert& X = ex[size_t(eid)];
            std::vector<float> guo(2 * F), h(F), yd(H);
            ref_gemv(X.gu, a.data() + size_t(t) * H, st[t], guo.data());
            for (uint32_t j = 0; j < F; ++j) {
                const float gg = guo[j];
                h[j] = (gg / (1.0f + std::exp(-gg))) * guo[F + j];
            }
            std::vector<int8_t> ad(F);
            const fitq::A8Stats sd = fitq::rotate_quantize(h.data(), F, X.dn_in.data(), X.dn_rot_in, h.data(), ad.data());
            ref_gemv(X.dn, ad.data(), sd, yd.data());
            const float wk = w[t * topk + k];
            for (uint32_t j = 0; j < H; ++j) {
                const float p = wk * yd[j];
                yref[size_t(t) * H + j] = yref[size_t(t) * H + j] + p;
            }
        }
    }
    // device
    Bufs b;
    std::vector<kern::FitqMoESlot> slots(E);
    for (uint32_t e = 0; e < E; ++e) {
        if (int32_t(e) == cold_e) continue;
        const DevMat gd = upload(b, ex[e].gu), dd = upload(b, ex[e].dn);
        kern::FitqMoESlot& s = slots[e];
        s.gu_data = gd.k.data;
        s.dn_data = dd.k.data;
        s.gu_s_row = gd.k.s_row;
        s.dn_s_row = dd.k.s_row;
        s.gu_out_signs = gd.k.out_signs;
        s.dn_out_signs = dd.k.out_signs;
        s.dn_in_signs = b.up(ex[e].dn_in);
        s.gu_unit = gd.k.unit;
        s.dn_unit = dd.k.unit;
        s.gu_code = gd.k.code;
        s.dn_code = dd.k.code;
        s.gu_rot_out = uint16_t(ex[e].gu.rot_out);
        s.dn_rot_in = uint16_t(ex[e].dn_rot_in);
        s.dn_rot_out = uint16_t(ex[e].dn.rot_out);
    }
    const kern::FitqMoESlot* dslots = b.up(slots);
    kern::FitqAct act;
    act.q = b.up(a);
    act.amax127 = b.up(am);
    act.sum = b.up(sm);
    act.ld = H;
    const int32_t* dids = b.up(ids);
    const float* dw = b.up(w);
    const uint64_t sc_bytes = (M > 16u) ? kern::fitq_moe_prefill_scratch_bytes(M, topk, H, F, E)
                                        : kern::fitq_moe_scratch_bytes(M, topk, H, F);
    void* scr = b.alloc<uint8_t>(size_t(sc_bytes));
    std::vector<std::vector<float>> runs;
    for (int rep = 0; rep < 3; ++rep) {
        float* dy = b.alloc<float>(size_t(M) * H);
        if (M > 16u) {
            kern::fitq_moe_prefill(*g_dev, nullptr, dslots, act, dids, dw, M, topk, H, F, E, scr, dy);
        } else {
            kern::fitq_moe_decode(*g_dev, nullptr, dslots, act, dids, dw, M, topk, H, F, scr, dy);
        }
        g_dev->sync_device();
        runs.push_back(down(dy, size_t(M) * H));
    }
    const bool det = runs[0] == runs[1] && runs[1] == runs[2];
    double cmin = 1.0, maxrel = 0.0;
    for (uint32_t t = 0; t < M; ++t) {
        const float* gy = runs[0].data() + size_t(t) * H;
        const float* ry = yref.data() + size_t(t) * H;
        cmin = std::min(cmin, cosine(gy, ry, H));
        double mx = 0, err = 0;
        for (uint32_t j = 0; j < H; ++j) {
            mx = std::max(mx, std::fabs(double(ry[j])));
            err = std::max(err, std::fabs(double(gy[j]) - double(ry[j])));
        }
        maxrel = std::max(maxrel, err / mx);
    }
    worst = std::min(worst, cmin);
    const bool ok = det && cmin >= 0.99999;
    if (ok) ++n_ok;
    std::printf("       moe %-6s H=%u F=%u E=%u M=%u top-%u: 3x deterministic %s, min cos %.9f, max |err|/max|y| %.3g\n",
                label, H, F, E, M, topk, det ? "yes" : "NO", cmin, maxrel);
    if (!ok) fail(std::string("moe ") + label + " M=" + std::to_string(M) + " failed (det=" + (det ? "1" : "0") + ")");
}

} // namespace

EMBER_TEST(moe_heterogeneous) {
    int ok = 0;
    double worst = 1.0;
    moe_case("flash", 2560, 640, 24, 1, 10, 101, ok, worst);
    moe_case("flash", 2560, 640, 24, 4, 10, 102, ok, worst);
    moe_case("35b", 2048, 512, 16, 1, 8, 103, ok, worst);
    moe_case("35b", 2048, 512, 16, 4, 8, 104, ok, worst);
    moe_case("35b", 2048, 512, 16, 16, 8, 105, ok, worst);
    std::printf("       heterogeneous MoE: %d/5 cases pass (cos >= 0.99999 + 3x bitwise determinism), worst cos %.9f\n",
                ok, worst);
}

EMBER_TEST(moe_prefill_and_cold_parity) {
    int ok = 0;
    double worst = 1.0;
    moe_case("35b-pf", 2048, 512, 16, 40, 8, 201, ok, worst);
    moe_case("flash-pf", 2560, 640, 16, 37, 10, 202, ok, worst);
    moe_case("35b-dec-cold", 2048, 512, 16, 4, 8, 203, ok, worst, 3);
    moe_case("35b-pf-cold", 2048, 512, 16, 24, 8, 204, ok, worst, 3);
    std::printf("       MoE prefill + hybrid cold skip: %d/4 pass, worst cos %.9f\n", ok, worst);
}

int run_benchmarks() {
    auto time_fn = [](auto&& fn, int warmup, int iters) -> double {
        rt::EventHandle ev0 = g_dev->make_event();
        rt::EventHandle ev1 = g_dev->make_event();
        for (int i = 0; i < warmup; ++i) fn();
        g_dev->sync_device();
        g_dev->record_event(ev0, nullptr);
        for (int i = 0; i < iters; ++i) fn();
        g_dev->record_event(ev1, nullptr);
        g_dev->sync_event(ev1);
        const double ms = double(g_dev->elapsed_ms(ev0, ev1)) / double(iters);
        g_dev->destroy_event(ev0);
        g_dev->destroy_event(ev1);
        return ms;
    };

    auto make_dev_mat_fast = [](Bufs& b, Rng& g, int code, uint32_t N, uint32_t K, uint32_t rot_out) -> kern::FitqMat {
        kern::FitqMat dm{};
        dm.code = uint8_t(code);
        dm.rot_out = rot_out;
        if (code == fitq::kPlain8) {
            std::vector<uint8_t> u8(size_t(N) * K);
            for (size_t i = 0; i < u8.size(); ++i) u8[i] = uint8_t(g.u32());
            dm.data = b.up(u8);
            dm.unit = 1.0f;
        } else {
            const uint32_t W = fitq::kCodes[code].W;
            std::vector<uint32_t> st(size_t(N / 16) * (K / 16) * W);
            for (size_t i = 0; i < st.size(); ++i) st[i] = g.u32();
            dm.data = b.up(st);
            dm.unit = kUnits[code];
        }
        std::vector<uint16_t> srow(N, fitq::f32_to_f16(0.01f));
        dm.s_row = b.up(srow);
        dm.out_signs = b.up(rand_signs(g, N));
        return dm;
    };

    auto make_dev_act_fast = [](Bufs& b, Rng& g, uint32_t M, uint32_t K) -> kern::FitqAct {
        std::vector<int8_t> a(size_t(M) * K);
        for (size_t i = 0; i < a.size(); ++i) a[i] = int8_t((g.u32() % 255u) - 127);
        std::vector<float> am(M, 0.01f);
        std::vector<int32_t> sm(M, 17);
        kern::FitqAct act{};
        act.q = b.up(a);
        act.amax127 = b.up(am);
        act.sum = b.up(sm);
        act.ld = K;
        return act;
    };

    Rng g(42);
    std::printf("\n=== FITQ Kernel Benchmarks (%s) ===\n", g_dev->info().gcn_arch.c_str());

    // 1. fitq_gemm
    std::printf("\n-- fitq_gemm (K=2048) --\n");
    std::printf("%-7s %5s %5s %4s | %8s %8s\n", "code", "M", "N", "rot", "ms", "TFLOP/s");
    for (int code : {fitq::kT2, fitq::kT3p5, fitq::kT4, fitq::kT6, fitq::kPlain8}) {
        for (uint32_t rot : {1u, 128u}) {
            for (uint32_t N : {2048u, 6144u}) {
                Bufs b;
                const kern::FitqMat dm = make_dev_mat_fast(b, g, code, N, 2048u, rot);
                for (uint32_t M : {512u, 2048u}) {
                    Bufs b2;
                    const kern::FitqAct act = make_dev_act_fast(b2, g, M, 2048u);
                    float* dy = b2.alloc<float>(size_t(M) * N);
                    const double ms = time_fn([&] { kern::fitq_gemm(*g_dev, nullptr, dm, act, dy, M, N, 2048u); }, 3, 15);
                    const double tflops = (2.0 * double(M) * double(N) * 2048.0) / (ms * 1e9);
                    std::printf("%-7s %5u %5u %4u | %8.3f %8.2f\n", code_name(code), M, N, rot, ms, tflops);
                }
            }
        }
    }

    // 2. fitq_gemv
    std::printf("\n-- fitq_gemv (N=4096, K=2048) --\n");
    std::printf("%-7s %5s %4s | %8s %8s\n", "code", "M", "rot", "us", "GB/s");
    for (int code : {fitq::kT4, fitq::kT6, fitq::kPlain8}) {
        for (uint32_t rot : {1u, 128u}) {
            Bufs b;
            const uint32_t N = 4096u, K = 2048u;
            const kern::FitqMat dm = make_dev_mat_fast(b, g, code, N, K, rot);
            const double wbytes = (code == fitq::kPlain8) ? double(N) * K
                                                          : double(N / 16) * (K / 16) * fitq::kCodes[code].W * 4.0;
            for (uint32_t M : {1u, 8u}) {
                Bufs b2;
                const kern::FitqAct act = make_dev_act_fast(b2, g, M, K);
                float* dy = b2.alloc<float>(size_t(M) * N);
                const double ms = time_fn([&] { kern::fitq_gemv(*g_dev, nullptr, dm, act, dy, M, N, K); }, 5, 50);
                const double gbps = (wbytes / 1e9) / (ms / 1e3);
                std::printf("%-7s %5u %4u | %8.1f %8.1f\n", code_name(code), M, rot, ms * 1e3, gbps);
            }
        }
    }

    // 3. fitq_moe_decode & fitq_moe_prefill (E=256, k=8, H=2048, F=512, mixed t2..t6, rot_out=128)
    {
        const uint32_t E = 256u, topk = 8u, H = 2048u, F = 512u;
        const int codes[7] = {fitq::kT2, fitq::kT2p5, fitq::kT3, fitq::kT3p5, fitq::kT4, fitq::kT5, fitq::kT6};
        Bufs b;
        // Allocate 7 distinct code weights and alias across 256 slots (saves VRAM/setup time, realistic working set
        // when we allocate 64 distinct experts ~ 90 MB). Actually 256 experts at ~4 bpw is only ~256 * 3 * 2048 * 512 * 0.5 = 400 MB!
        // Let's allocate all 256 distinct experts so L2 cache behavior is 100% realistic!
        std::vector<kern::FitqMoESlot> slots(E);
        std::vector<uint16_t> srow_gu(2 * F, fitq::f32_to_f16(0.01f));
        std::vector<uint16_t> srow_dn(H, fitq::f32_to_f16(0.01f));
        const uint16_t* ds_gu = b.up(srow_gu);
        const uint16_t* ds_dn = b.up(srow_dn);
        const uint32_t* dsg_gu = b.up(rand_signs(g, 2 * F));
        const uint32_t* dsg_dn_out = b.up(rand_signs(g, H));
        const uint32_t* dsg_dn_in = b.up(rand_signs(g, F));
        // Pre-generate 7 host buffers of stream words (fast) and upload distinct copies per expert.
        std::vector<std::vector<uint32_t>> h_gu(7), h_dn(7);
        for (int ci = 0; ci < 7; ++ci) {
            const uint32_t W = fitq::kCodes[codes[ci]].W;
            h_gu[ci].resize(size_t(2 * F / 16) * (H / 16) * W);
            h_dn[ci].resize(size_t(H / 16) * (F / 16) * W);
            for (auto& x : h_gu[ci]) x = g.u32();
            for (auto& x : h_dn[ci]) x = g.u32();
        }
        for (uint32_t e = 0; e < E; ++e) {
            const int c_gu = codes[e % 7];
            const int c_dn = codes[(e * 3 + 1) % 7];
            kern::FitqMoESlot& sl = slots[e];
            sl.gu_data = b.up(h_gu[e % 7]);
            sl.dn_data = b.up(h_dn[(e * 3 + 1) % 7]);
            sl.gu_s_row = ds_gu;
            sl.dn_s_row = ds_dn;
            sl.gu_out_signs = dsg_gu;
            sl.dn_out_signs = dsg_dn_out;
            sl.dn_in_signs = dsg_dn_in;
            sl.gu_unit = kUnits[c_gu];
            sl.dn_unit = kUnits[c_dn];
            sl.gu_code = uint8_t(c_gu);
            sl.dn_code = uint8_t(c_dn);
            sl.gu_rot_out = 128u;
            sl.dn_rot_in = 512u;
            sl.dn_rot_out = 128u;
        }
        const kern::FitqMoESlot* dslots = b.up(slots);

        std::printf("\n-- fitq_moe_decode (E=256, k=8, H=2048, F=512, mixed t2..t6, rot_out=128) --\n");
        std::printf("%5s | %8s\n", "M", "us");
        for (uint32_t M : {1u, 8u}) {
            Bufs b2;
            const kern::FitqAct act = make_dev_act_fast(b2, g, M, H);
            std::vector<int32_t> ids(size_t(M) * topk);
            std::vector<float> w(size_t(M) * topk, 0.125f);
            for (uint32_t t = 0; t < M; ++t) {
                for (uint32_t k = 0; k < topk; ++k) ids[size_t(t) * topk + k] = int32_t((t * 17u + k * 29u) % E);
            }
            const int32_t* dids = b2.up(ids);
            const float* dw = b2.up(w);
            void* scr = b2.alloc<uint8_t>(size_t(kern::fitq_moe_scratch_bytes(M, topk, H, F)));
            float* dy = b2.alloc<float>(size_t(M) * H);
            const double ms =
                time_fn([&] { kern::fitq_moe_decode(*g_dev, nullptr, dslots, act, dids, dw, M, topk, H, F, scr, dy); }, 5, 40);
            std::printf("%5u | %8.1f\n", M, ms * 1e3);
        }

        std::printf("\n-- fitq_moe_prefill (E=256, k=8, H=2048, F=512, mixed t2..t6, rot_out=128) --\n");
        std::printf("%5s | %8s %8s\n", "M", "ms", "TFLOP/s");
        for (uint32_t M : {512u, 2048u}) {
            Bufs b2;
            const kern::FitqAct act = make_dev_act_fast(b2, g, M, H);
            std::vector<int32_t> ids(size_t(M) * topk);
            std::vector<float> w(size_t(M) * topk, 0.125f);
            for (uint32_t t = 0; t < M; ++t) {
                for (uint32_t k = 0; k < topk; ++k) ids[size_t(t) * topk + k] = int32_t((t * 13u + k * 31u) % E);
            }
            const int32_t* dids = b2.up(ids);
            const float* dw = b2.up(w);
            void* scr = b2.alloc<uint8_t>(size_t(kern::fitq_moe_prefill_scratch_bytes(M, topk, H, F, E)));
            float* dy = b2.alloc<float>(size_t(M) * H);
            const double ms = time_fn(
                [&] { kern::fitq_moe_prefill(*g_dev, nullptr, dslots, act, dids, dw, M, topk, H, F, E, scr, dy); }, 2, 10);
            const double flops = 2.0 * double(M) * double(topk) * 3.0 * double(H) * double(F);
            std::printf("%5u | %8.3f %8.2f\n", M, ms, flops / (ms * 1e9));
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    std::unique_ptr<Device> d = Device::open();
    if (d->is_null()) {
        std::fprintf(stderr, "no HIP device\n");
        return 2;
    }
    std::printf("device: %s (%s)\n", d->info().name.c_str(), d->info().gcn_arch.c_str());
    g_dev = d.get();
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
    }
    const int rc = bench ? run_benchmarks() : run_all();
    g_dev = nullptr;
    return rc;
}
