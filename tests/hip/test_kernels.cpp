// ember — GPU test binary for the P1a kernels + runtime (items 1-6).
//
// GPU kernel test suite (run directly or enable -DEMBER_ENABLE_HIP_TESTS=ON;
// registered in CTest only when EMBER_ENABLE_HIP_TESTS=ON).
// EMBER_ENABLE_HIP_TESTS=ON so plain ctest never touches the GPU.
//
// Sections: capability probe; every kernel vs its CPU reference
// (tolerances for reductions, bit-exact where both sides select on fp32
// bits); a determinism repeat-run (identical inputs -> identical bits,
// 3 runs each); and the runtime/arena/pool/loader on the real device,
// which prints the allocation-tracking report (the placement guardrail).
#include "ember/arena.h"
#include "ember/gguf.h"
#include "ember/kernels.h"
#include "ember/kv_pool.h"
#include "ember/loader.h"
#include "ember/model_spec.h"
#include "ember/runtime.h"
#include "ember/spec_sample.h"
#include "ember/tensor_catalog.h"

#include "../cpu/gguf_writer.h"
#include "hip_test.h"
#include "ref_ops.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

using ember::rt::Device;
using ember::rt::DeviceBuffer;
using ember::rt::MemClass;
using ember::rt::StreamHandle;
using hip_test::Rng;

constexpr float kEps = 1e-6f;

// ---------------------------------------------------------------------------
// tiny qwen4exp spec + synthetic GGUF (same values as tests/cpu)
// ---------------------------------------------------------------------------

using ember::GgufKV;
using ember::GgufValue;
using ember::GgufValueType;

GgufValue v_u64(uint64_t x) {
    GgufValue v;
    v.type = GgufValueType::UINT64;
    v.u = x;
    v.f = double(x);
    return v;
}
GgufValue v_f64(double x) {
    GgufValue v;
    v.type = GgufValueType::FLOAT64;
    v.f = x;
    return v;
}
GgufValue v_str(const std::string& s) {
    GgufValue v;
    v.type = GgufValueType::STRING;
    v.s = s;
    return v;
}
GgufValue v_arr_u64(const std::vector<uint64_t>& xs) {
    GgufValue v;
    v.type = GgufValueType::ARRAY;
    v.array_type = GgufValueType::UINT64;
    for (uint64_t x : xs) v.arr.push_back(v_u64(x));
    return v;
}
GgufValue v_arr_str(const std::vector<std::string>& xs) {
    GgufValue v;
    v.type = GgufValueType::ARRAY;
    v.array_type = GgufValueType::STRING;
    for (const auto& x : xs) v.arr.push_back(v_str(x));
    return v;
}
void kv(std::vector<GgufKV>& out, const std::string& k, GgufValue v) {
    out.push_back(GgufKV{k, std::move(v)});
}

ember::ModelSpec tiny_spec() {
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

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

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
// norms
// ---------------------------------------------------------------------------

void test_norms(Device& d, StreamHandle st) {
    const int before = failures_at();
    Rng rng(0xE11);

    // plain over H (final-norm / embedding-norm width, 35B H)
    for (uint32_t M : {1u, 16u}) {
        const uint32_t H = 2048;
        std::vector<float> x = hip_test::rand_vec(rng, size_t(M) * H, -2.f, 2.f);
        std::vector<float> w = hip_test::rand_vec(rng, H, -0.5f, 1.5f);
        std::vector<float> yref(size_t(M) * H);
        ref::rmsnorm_plain(x, w, yref, M, H, kEps);
        DeviceBuffer bx = push(d, x.data(), x.size() * 4, "n.x");
        DeviceBuffer bw = push(d, w.data(), w.size() * 4, "n.w");
        DeviceBuffer by = d.alloc(yref.size() * 4, "n.y", MemClass::Workspace);
        ember::kern::rmsnorm_plain(d, st, bx.dev, bw.dev, by.dev, M, H, kEps);
        std::vector<float> ygot(yref.size());
        pull(d, ygot.data(), by);
        size_t bad = 0;
        ember_test::expect_true(hip_test::vec_close(ygot.data(), yref.data(), yref.size(),
                                                   5e-5, 1e-5, &bad),
                                "rmsnorm_plain close");
        d.free(bx); d.free(bw); d.free(by);
        (void)bad;
    }
    std::printf("  norms.plain M=1,16 ok\n");

    // grouped over 4 streams (the HC norm)
    {
        const uint32_t M = 16, streams = 4, H = 2048;
        std::vector<float> x = hip_test::rand_vec(rng, size_t(M) * streams * H, -2.f, 2.f);
        std::vector<float> w = hip_test::rand_vec(rng, size_t(streams) * H, -0.5f, 1.5f);
        std::vector<float> yref(size_t(M) * streams * H);
        ref::rmsnorm_grouped(x, w, yref, M, streams, H, kEps);
        DeviceBuffer bx = push(d, x.data(), x.size() * 4, "ng.x");
        DeviceBuffer bw = push(d, w.data(), w.size() * 4, "ng.w");
        DeviceBuffer by = d.alloc(yref.size() * 4, "ng.y", MemClass::Workspace);
        ember::kern::rmsnorm_grouped(d, st, bx.dev, bw.dev, by.dev, M, streams, H, kEps);
        std::vector<float> ygot(yref.size());
        pull(d, ygot.data(), by);
        ember_test::expect_true(hip_test::vec_close(ygot.data(), yref.data(), yref.size(),
                                                   5e-5, 1e-5),
                                "rmsnorm_grouped close");
        d.free(bx); d.free(bw); d.free(by);
    }
    std::printf("  norms.grouped (HC norm) ok\n");

    // per-head: QSA q/k norms (256) and indexer norms (128)
    for (uint32_t hd : {256u, 128u}) {
        const uint32_t M = 16, heads = hd == 256 ? 16u : 4u;
        std::vector<float> x = hip_test::rand_vec(rng, size_t(M) * heads * hd, -2.f, 2.f);
        std::vector<float> w = hip_test::rand_vec(rng, hd, -0.5f, 1.5f);
        std::vector<float> yref(size_t(M) * heads * hd);
        ref::rmsnorm_perhead(x, w, yref, M, heads, hd, kEps);
        DeviceBuffer bx = push(d, x.data(), x.size() * 4, "np.x");
        DeviceBuffer bw = push(d, w.data(), w.size() * 4, "np.w");
        DeviceBuffer by = d.alloc(yref.size() * 4, "np.y", MemClass::Workspace);
        ember::kern::rmsnorm_perhead(d, st, bx.dev, bw.dev, by.dev, M, heads, hd, kEps);
        std::vector<float> ygot(yref.size());
        pull(d, ygot.data(), by);
        ember_test::expect_true(hip_test::vec_close(ygot.data(), yref.data(), yref.size(),
                                                   5e-5, 1e-5),
                                "rmsnorm_perhead close");
        d.free(bx); d.free(bw); d.free(by);
    }
    std::printf("  norms.perhead (q/k 256, indexer 128) ok\n");

    // GDN gated norm (35B v heads 32, head dim 128)
    {
        const uint32_t M = 16, heads = 32, hd = 128;
        std::vector<float> o = hip_test::rand_vec(rng, size_t(M) * heads * hd, -2.f, 2.f);
        std::vector<float> z = hip_test::rand_vec(rng, size_t(M) * heads * hd, -3.f, 3.f);
        std::vector<float> w = hip_test::rand_vec(rng, hd, 0.5f, 1.5f);
        std::vector<float> yref(size_t(M) * heads * hd);
        ref::gdn_gated_norm(o, z, w, yref, M, heads, hd, kEps);
        DeviceBuffer bo = push(d, o.data(), o.size() * 4, "g.o");
        DeviceBuffer bz = push(d, z.data(), z.size() * 4, "g.z");
        DeviceBuffer bw = push(d, w.data(), w.size() * 4, "g.w");
        DeviceBuffer by = d.alloc(yref.size() * 4, "g.y", MemClass::Workspace);
        ember::kern::gdn_gated_norm(d, st, bo.dev, bz.dev, bw.dev, by.dev, M, heads, hd, kEps);
        std::vector<float> ygot(yref.size());
        pull(d, ygot.data(), by);
        ember_test::expect_true(hip_test::vec_close(ygot.data(), yref.data(), yref.size(),
                                                   5e-5, 1e-5),
                                "gdn_gated_norm close");
        d.free(bo); d.free(bz); d.free(bw); d.free(by);
    }
    std::printf("  norms.gdn_gated ok\n");
    section_ok("norms", before);
}

// ---------------------------------------------------------------------------
// hyper-connections
// ---------------------------------------------------------------------------

void test_hc(Device& d, StreamHandle st) {
    const int before = failures_at();
    Rng rng(0xBEEF);

    struct HcCase {
        uint32_t M, streams, H, r;
        const char* tag;
    };
    const HcCase cases[] = {
        {1, 4, 2048, 256, "35B"},
        {4, 4, 2048, 256, "35B"},
        {8, 4, 2048, 256, "35B"},
        {16, 4, 2048, 256, "35B"},
        {32, 4, 2048, 256, "35B-prefill"},
        {1, 4, 4096, 256, "Flash"},
        {4, 4, 4096, 256, "Flash"},
        {16, 4, 4096, 256, "Flash"},
        {3, 4, 101, 13, "unaligned-H-r"},
        {5, 3, 37, 19, "unaligned-all"},
    };

    for (const HcCase& tc : cases) {
        const uint32_t M = tc.M, streams = tc.streams, H = tc.H, r = tc.r;
        const uint32_t H4 = streams * H;
        std::vector<float> S = hip_test::rand_vec(rng, size_t(M) * H4, -1.5f, 1.5f);
        std::vector<float> w_norm = hip_test::rand_vec(rng, H4, -0.4f, 0.4f); // +1 folded: some > 0
        std::vector<uint16_t> w_down = hip_test::rand_bf16(rng, size_t(r) * H4, -0.02f, 0.02f);
        std::vector<uint16_t> w_up = hip_test::rand_bf16(rng, size_t(H4) * r, -0.05f, 0.05f);
        std::vector<uint16_t> w_inj = hip_test::rand_bf16(rng, size_t(streams) * H4, -0.02f, 0.02f);

        const ref::HcRefs want =
            ref::hc_pre(S, w_down, w_up, w_inj, w_norm, M, streams, H, r, kEps);
        std::vector<float> y = hip_test::rand_vec(rng, size_t(M) * H, -1.f, 1.f);
        std::vector<float> Spost = S;
        ref::hc_post(Spost, want.inj, y, M, streams, H);

        DeviceBuffer bS = push(d, S.data(), S.size() * 4, "hc.S");
        DeviceBuffer bNorm = push(d, w_norm.data(), w_norm.size() * 4, "hc.nw");
        DeviceBuffer bDown = push(d, w_down.data(), w_down.size() * 2, "hc.down");
        DeviceBuffer bUp = push(d, w_up.data(), w_up.size() * 2, "hc.up");
        DeviceBuffer bInj = push(d, w_inj.data(), w_inj.size() * 2, "hc.injw");
        DeviceBuffer bN = d.alloc(size_t(M) * H4 * 4, "hc.n", MemClass::Workspace);
        DeviceBuffer bT = d.alloc(size_t(M) * r * 4, "hc.t", MemClass::Workspace);
        DeviceBuffer bMix = d.alloc(size_t(M) * H * 4, "hc.mix", MemClass::Workspace);
        DeviceBuffer bInjV = d.alloc(size_t(M) * streams * 4, "hc.injv", MemClass::Workspace);

        ember::kern::rmsnorm_grouped(d, st, bS.dev, bNorm.dev, bN.dev, M, streams, H, kEps);
        ember::kern::hc_down(d, st, bDown.dev, bN.dev, bT.dev, M, streams, H, r);
        ember::kern::hc_mix_inject(d, st, bUp.dev, bInj.dev, bT.dev, bN.dev, bMix.dev, bInjV.dev,
                                   M, streams, H, r);

        std::vector<float> got_n(size_t(M) * H4), got_t(size_t(M) * r), got_mix(size_t(M) * H),
            got_inj(size_t(M) * streams);
        pull(d, got_n.data(), bN);
        pull(d, got_t.data(), bT);
        pull(d, got_mix.data(), bMix);
        pull(d, got_inj.data(), bInjV);
        ember_test::expect_true(hip_test::vec_close(got_n.data(), want.n.data(), got_n.size(),
                                                   5e-5, 1e-5),
                                std::string("hc n close ") + tc.tag);
        ember_test::expect_true(hip_test::vec_close(got_t.data(), want.t.data(), got_t.size(),
                                                   2e-4, 1e-4),
                                std::string("hc t close ") + tc.tag);
        ember_test::expect_true(hip_test::vec_close(got_mix.data(), want.mix.data(), got_mix.size(),
                                                   2e-4, 1e-4),
                                std::string("hc mix close ") + tc.tag);
        ember_test::expect_true(hip_test::vec_close(got_inj.data(), want.inj.data(), got_inj.size(),
                                                   2e-4, 1e-4),
                                std::string("hc inj close ") + tc.tag);

        // HC post: S += inj * y (elementwise; tight tolerance)
        DeviceBuffer by = push(d, y.data(), y.size() * 4, "hc.y");
        DeviceBuffer bS_fused = push(d, S.data(), S.size() * 4, "hc.Sf");
        DeviceBuffer bNormOut = d.alloc(size_t(M) * H4 * 4, "hc.nf", MemClass::Workspace);

        ember::kern::hc_post(d, st, bS.dev, bInjV.dev, by.dev, M, streams, H);
        std::vector<float> got_post(S.size());
        pull(d, got_post.data(), bS);
        ember_test::expect_true(hip_test::vec_close(got_post.data(), Spost.data(), got_post.size(),
                                                   1e-5, 1e-6),
                                std::string("hc post close ") + tc.tag);

        // Fused HC post + next grouped RMSNorm
        std::vector<float> norm_ref(Spost.size());
        ref::rmsnorm_grouped(Spost, w_norm, norm_ref, M, streams, H, kEps);
        ember::kern::hc_post_rmsnorm_grouped(d, st, bS_fused.dev, bInjV.dev, by.dev, bNorm.dev,
                                             bNormOut.dev, M, streams, H, kEps);
        std::vector<float> got_post_f(S.size()), got_norm_f(S.size());
        pull(d, got_post_f.data(), bS_fused);
        pull(d, got_norm_f.data(), bNormOut);
        ember_test::expect_true(hip_test::vec_close(got_post_f.data(), Spost.data(),
                                                    got_post_f.size(), 1e-5, 1e-6),
                                std::string("hc_post_rmsnorm_grouped S close ") + tc.tag);
        ember_test::expect_true(hip_test::vec_close(got_norm_f.data(), norm_ref.data(),
                                                    got_norm_f.size(), 5e-5, 1e-5),
                                std::string("hc_post_rmsnorm_grouped norm close ") + tc.tag);

        d.free(bS); d.free(bNorm); d.free(bDown); d.free(bUp); d.free(bInj);
        d.free(bN); d.free(bT); d.free(bMix); d.free(bInjV); d.free(by);
        d.free(bS_fused); d.free(bNormOut);
    }
    std::printf("  hc chain + hc_post_rmsnorm_grouped 35B(H=2048), Flash(H=4096), prefill(M=32), unaligned ok\n");
    section_ok("hyper_connections", before);
}

// ---------------------------------------------------------------------------
// router
// ---------------------------------------------------------------------------

void test_router(Device& d, StreamHandle st) {
    const int before = failures_at();
    Rng rng(0x9001);

    for (auto [E, k, H] : std::vector<std::tuple<uint32_t, uint32_t, uint32_t>>{
             {512, 10, 4096}, // Flash
             {512, 10, 2048}, // Flash-2K
             {256, 8, 2048},  // 35B
             {137, 5, 133},   // unaligned synthetic
         }) {
        for (uint32_t M : {1u, 4u, 16u, 32u}) {
            std::vector<float> x = hip_test::rand_vec(rng, size_t(M) * H, -1.f, 1.f);
            std::vector<uint16_t> w = hip_test::rand_bf16(rng, size_t(E) * H, -0.08f, 0.08f);

            const ref::RouterRefs want = ref::router_topk(w, x, M, E, H, k);

            DeviceBuffer bw = push(d, w.data(), w.size() * 2, "r.w");
            DeviceBuffer bx = push(d, x.data(), x.size() * 4, "r.x");
            DeviceBuffer bws = d.alloc(size_t(M) * E * 4, "r.lws", MemClass::Workspace);
            DeviceBuffer bid = d.alloc(size_t(M) * k * 4, "r.ids", MemClass::Workspace);
            DeviceBuffer bwt = d.alloc(size_t(M) * k * 4, "r.w", MemClass::Workspace);

            // Legacy router_topk (M=1,16 on standard shapes)
            if ((M == 1u || M == 16u) && E >= 256u && H == 2048u) {
                ember::kern::router_topk(d, st, bw.dev, bx.dev, bid.dev, bwt.dev, M, E, H, k);
                std::vector<int32_t> gid(size_t(M) * k);
                std::vector<float> gwt(size_t(M) * k);
                pull(d, gid.data(), bid);
                pull(d, gwt.data(), bwt);
                ember_test::expect_true(std::memcmp(gid.data(), want.ids.data(), gid.size() * 4) == 0,
                                        "router_topk ids exact");
                ember_test::expect_true(hip_test::vec_close(gwt.data(), want.weights.data(),
                                                            gwt.size(), 1e-5, 1e-7),
                                        "router_topk weights close");
            }

            // High-BW router_topk_ws
            ember::kern::router_topk_ws(d, st, bw.dev, bx.dev, bws.dev, bid.dev, bwt.dev, M, E, H, k);
            std::vector<int32_t> gid(size_t(M) * k);
            std::vector<float> gwt(size_t(M) * k);
            pull(d, gid.data(), bid);
            pull(d, gwt.data(), bwt);

            bool ids_ok = std::memcmp(gid.data(), want.ids.data(), gid.size() * 4) == 0;
            ember_test::expect_true(ids_ok, "router_topk_ws ids exact");
            if (!ids_ok) {
                for (size_t i = 0; i < gid.size(); ++i) {
                    if (gid[i] != want.ids[i]) {
                        std::fprintf(stderr, "  first diff at %zu: gpu %d vs cpu %d\n", i,
                                     gid[i], want.ids[i]);
                        break;
                    }
                }
            }
            ember_test::expect_true(hip_test::vec_close(gwt.data(), want.weights.data(),
                                                        gwt.size(), 1e-5, 1e-7),
                                    "router_topk_ws weights close");
            d.free(bw); d.free(bx); d.free(bws); d.free(bid); d.free(bwt);
        }
        std::printf("  router E=%u k=%u H=%u M=1,4,16,32 ok\n", E, k, H);
    }

    // EXACT ties: duplicate expert rows must resolve to the LOWEST index
    // first, on both router_topk and router_topk_ws
    {
        const uint32_t E = 256, k = 8, H = 512, M = 1;
        std::vector<uint16_t> w = hip_test::rand_bf16(rng, size_t(E) * H, -0.08f, 0.08f);
        for (uint32_t e = 40; e < 50; ++e) {
            std::memcpy(&w[size_t(e) * H], &w[0], H * 2); // 11 identical rows
        }
        std::vector<float> x = hip_test::rand_vec(rng, H, -1.f, 1.f);
        const ref::RouterRefs want = ref::router_topk(w, x, M, E, H, k);
        DeviceBuffer bw = push(d, w.data(), w.size() * 2, "rt.w");
        DeviceBuffer bx = push(d, x.data(), x.size() * 4, "rt.x");
        DeviceBuffer bws = d.alloc(E * 4, "rt.lws", MemClass::Workspace);
        DeviceBuffer bid = d.alloc(k * 4, "rt.ids", MemClass::Workspace);
        DeviceBuffer bwt = d.alloc(k * 4, "rt.w", MemClass::Workspace);

        for (bool use_ws : {false, true}) {
            if (use_ws) {
                ember::kern::router_topk_ws(d, st, bw.dev, bx.dev, bws.dev, bid.dev, bwt.dev, M, E,
                                            H, k);
            } else {
                ember::kern::router_topk(d, st, bw.dev, bx.dev, bid.dev, bwt.dev, M, E, H, k);
            }
            std::vector<int32_t> gid(k);
            std::vector<float> gwt(k);
            pull(d, gid.data(), bid);
            pull(d, gwt.data(), bwt);
            ember_test::expect_true(std::memcmp(gid.data(), want.ids.data(), k * 4) == 0,
                                    use_ws ? "router_topk_ws tie ids exact" : "router tie ids exact");
            int32_t prev_tied = -1;
            bool ordered = true;
            for (uint32_t i = 0; i < k; ++i) {
                if (gid[i] >= 40 && gid[i] <= 49) {
                    if (prev_tied >= 0 && gid[i] <= prev_tied) ordered = false;
                    prev_tied = gid[i];
                }
            }
            ember_test::expect_true(ordered, "ties resolved lowest-index first");
        }
        d.free(bw); d.free(bx); d.free(bws); d.free(bid); d.free(bwt);
    }
    std::printf("  router tie-break (11 duplicated rows, legacy+ws) ok\n");
    section_ok("router", before);
}

// ---------------------------------------------------------------------------
// sampler
// ---------------------------------------------------------------------------

void test_sampler(Device& d, StreamHandle st) {
    const int before = failures_at();
    Rng rng(0x5EED);
    const uint32_t V = 1024;

    struct Case {
        const char* name;
        float temp;
        int32_t top_k;
        float top_p;
        float min_p;
        float presence;
        bool exact_ids;
    };
    const Case cases[] = {
        {"greedy", 0.0f, 0, 1.0f, 0.0f, 0.0f, false},
        {"temp_topk", 0.8f, 40, 1.0f, 0.0f, 0.0f, true},
        {"temp_topk_topp_minp", 0.7f, 50, 0.9f, 0.02f, 0.0f, true},
        {"presence", 1.0f, 32, 1.0f, 0.0f, 1.5f, true},
        {"no_topk_default_cap", 1.0f, 0, 0.95f, 0.0f, 0.0f, false},
    };

    for (const Case& tc : cases) {
        for (uint32_t M : {1u, 16u}) {
            // well-separated logits: x8 scaling keeps CDF boundaries far
            // from the drawn uniforms, so CPU-vs-GPU token equality is
            // safe against libm ulp noise
            std::vector<float> logits(size_t(M) * V);
            for (auto& v : logits) v = rng.normal() * 8.0f;
            std::vector<int32_t> seen(size_t(M) * V, 0);
            for (uint32_t m = 0; m < M; ++m) {
                for (int i = 0; i < 24; ++i) seen[size_t(m) * V + rng.next() % V] += 1;
            }
            std::vector<ember::kern::SampleParams> pa(M);
            for (uint32_t m = 0; m < M; ++m) {
                pa[m].temperature = tc.temp;
                pa[m].top_k = tc.top_k;
                pa[m].top_p = tc.top_p;
                pa[m].min_p = tc.min_p;
                pa[m].presence_penalty = tc.presence;
                pa[m].seed = 0xABCD1234u + m;
            }

            std::vector<int32_t> cpu_tok(M);
            for (uint32_t m = 0; m < M; ++m) {
                cpu_tok[m] = ref::sample_chain(logits, seen, pa[m], m, V);
            }

            DeviceBuffer bl = push(d, logits.data(), logits.size() * 4, "s.l");
            DeviceBuffer bs = push(d, seen.data(), seen.size() * 4, "s.seen");
            DeviceBuffer bp = push(d, pa.data(), pa.size() * sizeof(ember::kern::SampleParams),
                                   "s.pa");
            DeviceBuffer bws = d.alloc(ember::kern::sample_ws_bytes(M, V), "s.ws", MemClass::Workspace);
            DeviceBuffer bo = d.alloc(M * 4, "s.out", MemClass::Workspace);
            ember::kern::sample(d, st, bl.dev, bs.dev, bp.dev, bws.dev, bo.dev, M, V);
            std::vector<int32_t> gpu_tok(M);
            pull(d, gpu_tok.data(), bo);

            bool tok_ok = std::memcmp(gpu_tok.data(), cpu_tok.data(), M * 4) == 0;
            ember_test::expect_true(tok_ok, std::string("sampler tokens ") + tc.name);
            if (!tok_ok) {
                for (uint32_t m = 0; m < M; ++m) {
                    if (gpu_tok[m] != cpu_tok[m]) {
                        std::fprintf(stderr, "  %s M=%u: gpu %d vs cpu %d\n", tc.name, m,
                                     gpu_tok[m], cpu_tok[m]);
                    }
                }
            }
            // greedy + presence: also verify against a direct CPU argmax of
            // the penalised logits
            if (tc.temp == 0.0f) {
                for (uint32_t m = 0; m < M; ++m) {
                    float best = logits[m * V] - (seen[m * V] > 0 ? tc.presence : 0.0f);
                    int32_t bi = 0;
                    for (uint32_t i = 1; i < V; ++i) {
                        const float v = logits[size_t(m) * V + i] -
                                        (seen[size_t(m) * V + i] > 0 ? tc.presence : 0.0f);
                        if (v > best) { best = v; bi = int32_t(i); }
                    }
                    ember_test::expect_eq_i(gpu_tok[m], bi, "greedy argmax");
                }
            }
            // candidate sets bit-exact for the selection cases
            if (tc.exact_ids && tc.top_k > 0) {
                for (uint32_t m = 0; m < M; ++m) {
                    const std::vector<int32_t> cpu_ids =
                        ref::sample_candidate_ids(logits, seen, pa[m], m, V);
                    // gpu ids are not exported by the kernel; the sampled
                    // token must be one of the cpu candidates
                    bool inside = false;
                    for (int32_t id : cpu_ids) inside = inside || id == gpu_tok[m];
                    ember_test::expect_true(inside, "sampled token inside the exact top-k");
                }
            }
            d.free(bl); d.free(bs); d.free(bp); d.free(bws); d.free(bo);
        }
        std::printf("  sampler.%s M=1,16 ok\n", tc.name);
    }

    // duplicated logits: the top-1 tie must resolve to the LOWEST index on
    // the greedy path
    {
        const uint32_t M = 1;
        std::vector<float> logits(V, 0.5f);
        logits[7] = 9.0f;
        logits[100] = 9.0f; // exact tie with index 7
        logits[3] = 8.5f;
        std::vector<int32_t> seen(size_t(M) * V, 0);
        std::vector<ember::kern::SampleParams> pa(M);
        pa[0].temperature = 0.0f;
        DeviceBuffer bl = push(d, logits.data(), logits.size() * 4, "st.l");
        DeviceBuffer bs = push(d, seen.data(), seen.size() * 4, "st.seen");
        DeviceBuffer bp = push(d, pa.data(), pa.size() * sizeof(ember::kern::SampleParams),
                               "st.pa");
        DeviceBuffer bws = d.alloc(ember::kern::sample_ws_bytes(M, V), "st.ws", MemClass::Workspace);
        DeviceBuffer bo = d.alloc(M * 4, "st.out", MemClass::Workspace);
        ember::kern::sample(d, st, bl.dev, bs.dev, bp.dev, bws.dev, bo.dev, M, V);
        int32_t got = -1;
        pull(d, &got, bo);
        ember_test::expect_eq_i(got, 7, "greedy tie -> lowest index");
        d.free(bl); d.free(bs); d.free(bp); d.free(bws); d.free(bo);
    }
    std::printf("  sampler greedy tie-break ok\n");
    section_ok("sampler", before);
}


// ---------------------------------------------------------------------------
// sparse filtered distribution (stochastic MTP): GPU sample_sparse_dist +
// host spec::sparse_from_gpu vs the dense fp64 reference spec::filtered_probs
// ---------------------------------------------------------------------------

void test_sparse_dist(Device& d, StreamHandle st) {
    using ember::kern::SampleParams;
    using ember::kern::SparseDistEntry;
    using ember::kern::SparseDistHeader;
    using ember::kern::SparseDistRowMeta;
    const int before = failures_at();
    Rng rng(0x5BA75E);

    struct Case {
        const char* name;
        float temp;
        int32_t top_k;
        float top_p;
        float min_p;
        float presence;
        bool ties;   // plant exact ties around the top-k boundary
        bool extras; // in-window extra tokens
    };
    const Case cases[] = {
        {"thinking_t1_p095_k20", 1.0f, 20, 0.95f, 0.0f, 0.0f, false, false},
        {"nonthink_t07_p08_k20_pp15", 0.7f, 20, 0.8f, 0.0f, 1.5f, false, true},
        {"t08_k40_minp", 0.8f, 40, 1.0f, 0.05f, 0.0f, false, false},
        {"t1_k0_cap_p095", 1.0f, 0, 0.95f, 0.0f, 0.0f, false, false},
        {"t1_k0_cap_full", 1.3f, 0, 1.0f, 0.0f, 0.5f, false, true},
        {"t09_k64_ties", 0.9f, 64, 0.97f, 0.01f, 0.0f, true, false},
        {"t1_k20_ties_pp", 1.0f, 20, 0.95f, 0.0f, 1.0f, true, true},
        {"t1_k0_bigties", 1.0f, 0, 0.98f, 0.0f, 0.0f, true, false},
        {"greedy", 0.0f, 20, 0.95f, 0.0f, 0.0f, true, false},
        {"greedy_pp", 0.0f, 0, 1.0f, 0.0f, 2.0f, false, true},
    };

    double worst_dp = 0.0, worst_total_rel = 0.0;
    uint64_t rows_checked = 0;
    for (const uint32_t V : {1024u, 248320u}) {
        const uint32_t kSlots = 3;
        for (const Case& tc : cases) {
            for (const uint32_t M : {1u, 4u, 16u}) {
                // logits ~ N(0, 3) (V=1024) / N(0, 2) with a heavy head (V=248320)
                std::vector<float> logits(size_t(M) * V);
                for (auto& v : logits) v = rng.normal() * (V > 4096 ? 2.0f : 3.0f);
                for (uint32_t m = 0; m < M; ++m) {
                    for (int h = 0; h < 12; ++h) {
                        logits[size_t(m) * V + rng.next() % V] += 6.0f + float(h);
                    }
                }
                if (tc.ties && tc.top_k == 0 && V > 4096) {
                    // ~3000 exact ties at a value above the natural 2048th logit: the
                    // k_eff = 2048 boundary falls inside the tie group (stage-2 radix
                    // path with the index-word tie pass)
                    for (uint32_t m = 0; m < M; ++m) {
                        float* row = logits.data() + size_t(m) * V;
                        for (int t = 0; t < 3000; ++t) row[rng.next() % V] = 7.0f;
                    }
                } else if (tc.ties) {
                    for (uint32_t m = 0; m < M; ++m) {
                        // copy the value of one high logit onto several others so the
                        // radix boundary and the top-p walk both see exact ties
                        float* row = logits.data() + size_t(m) * V;
                        const uint32_t src = uint32_t(rng.next() % V);
                        row[src] = 9.25f;
                        for (int t = 0; t < 40; ++t) row[rng.next() % V] = 9.25f;
                        for (int t = 0; t < 60; ++t) row[rng.next() % V] = 4.0f;
                    }
                }
                std::vector<int32_t> seen(size_t(kSlots) * V, 0);
                for (uint32_t s = 0; s < kSlots; ++s) {
                    for (int i = 0; i < 48; ++i) seen[size_t(s) * V + rng.next() % V] += 1;
                }
                std::vector<SampleParams> pa(M);
                std::vector<SparseDistRowMeta> meta(M);
                for (uint32_t m = 0; m < M; ++m) {
                    pa[m].temperature = tc.temp;
                    pa[m].top_k = tc.top_k;
                    pa[m].top_p = tc.top_p;
                    pa[m].min_p = tc.min_p;
                    pa[m].presence_penalty = tc.presence;
                    pa[m].seed = 77u + m;
                    meta[m].seen_slot = (m % 4u == 3u) ? -1 : int32_t(m % kSlots);
                    if (tc.extras) {
                        meta[m].n_extra = m % (ember::kern::kSparseDistMaxExtra + 1u);
                        for (uint32_t j = 0; j < meta[m].n_extra; ++j) {
                            // mix: fresh tokens, a duplicate, a token already seen, and
                            // top logits (so the penalty actually moves the top-k)
                            uint32_t tok = uint32_t(rng.next() % V);
                            if (j == 1) tok = uint32_t(meta[m].extra[0]);
                            if (j == 2 && meta[m].seen_slot >= 0) {
                                for (uint32_t i = 0; i < V; ++i) {
                                    if (seen[size_t(meta[m].seen_slot) * V + i] > 0) {
                                        tok = i;
                                        break;
                                    }
                                }
                            }
                            if (j == 3) {
                                const float* row = logits.data() + size_t(m) * V;
                                tok = uint32_t(std::max_element(row, row + V) - row);
                            }
                            meta[m].extra[j] = int32_t(tok);
                        }
                    }
                }

                const uint64_t cap = ember::kern::sparse_dist_out_capacity(M);
                DeviceBuffer bl = push(d, logits.data(), logits.size() * 4, "sd.l");
                DeviceBuffer bs = push(d, seen.data(), seen.size() * 4, "sd.seen");
                DeviceBuffer bp = push(d, pa.data(), pa.size() * sizeof(SampleParams), "sd.pa");
                DeviceBuffer bm =
                    push(d, meta.data(), meta.size() * sizeof(SparseDistRowMeta), "sd.meta");
                DeviceBuffer bws = d.alloc(ember::kern::sample_ws_bytes(M, V), "sd.ws", MemClass::Workspace);
                DeviceBuffer bo = d.alloc(cap, "sd.out", MemClass::Workspace);
                const uint64_t used = ember::kern::sparse_dist_out_bytes(pa.data(), M, V);
                std::vector<uint8_t> out1(used), out2(used);
                ember::kern::sample_sparse_dist(d, st, bl.dev, bs.dev, bp.dev, bm.dev, bws.dev,
                                                bo.dev, M, V);
                d.memcpy_d2h(out1.data(), bo.dev, used);
                ember::kern::sample_sparse_dist(d, st, bl.dev, bs.dev, bp.dev, bm.dev, bws.dev,
                                                bo.dev, M, V);
                d.memcpy_d2h(out2.data(), bo.dev, used);
                ember_test::expect_true(out1 == out2, std::string("sparse_dist deterministic ") +
                                                          tc.name);

                const auto* hdr = reinterpret_cast<const SparseDistHeader*>(out1.data());
                const auto* ent = reinterpret_cast<const SparseDistEntry*>(
                    out1.data() + size_t(M) * sizeof(SparseDistHeader));
                uint64_t off = 0;
                for (uint32_t m = 0; m < M; ++m) {
                    const float* row = logits.data() + size_t(m) * V;
                    // dense seen row = stored counts + in-window extras (presence only)
                    std::vector<int32_t> dseen(V, 0);
                    if (meta[m].seen_slot >= 0) {
                        std::memcpy(dseen.data(), seen.data() + size_t(meta[m].seen_slot) * V,
                                    size_t(V) * 4);
                    }
                    for (uint32_t j = 0; j < meta[m].n_extra; ++j) dseen[size_t(meta[m].extra[j])] += 1;
                    const std::vector<double> ref =
                        ember::spec::filtered_probs(row, dseen.data(), V, pa[m]);

                    // reference scaled logits, lmax, argmax, candidates
                    std::vector<float> sc(V);
                    float lmax = -3.0e38f;
                    int32_t amax = 0;
                    double total = 0.0;
                    for (uint32_t i = 0; i < V; ++i) {
                        float v = row[i];
                        if (pa[m].presence_penalty != 0.0f && dseen[i] > 0) v -= pa[m].presence_penalty;
                        if (pa[m].temperature > 0.0f) v /= pa[m].temperature;
                        sc[i] = v;
                        if (v > lmax) { lmax = v; amax = int32_t(i); }
                    }
                    for (uint32_t i = 0; i < V; ++i) total += std::exp(double(sc[i]) - double(lmax));
                    const uint32_t k_eff = ember::kern::sparse_dist_k_eff(pa[m], V);
                    ember_test::expect_eq_i(int32_t(hdr[m].count), int32_t(k_eff), "sparse_dist count");
                    ember_test::expect_eq_i(hdr[m].argmax, amax, "sparse_dist argmax");
                    ember_test::expect_true(std::memcmp(&hdr[m].lmax, &lmax, 4) == 0,
                                            "sparse_dist lmax bit-exact");
                    if (pa[m].temperature > 0.0f) {
                        std::vector<uint32_t> idx(V);
                        for (uint32_t i = 0; i < V; ++i) idx[i] = i;
                        auto cmp = [&](uint32_t a, uint32_t b) {
                            if (sc[a] != sc[b]) return sc[a] > sc[b];
                            return a < b;
                        };
                        std::partial_sort(idx.begin(), idx.begin() + k_eff, idx.end(), cmp);
                        bool cand_ok = true;
                        for (uint32_t j = 0; j < k_eff; ++j) {
                            cand_ok = cand_ok && ent[off + j].id == int32_t(idx[j]) &&
                                      std::memcmp(&ent[off + j].logit, &sc[idx[j]], 4) == 0;
                        }
                        ember_test::expect_true(cand_ok, std::string("sparse_dist candidates "
                                                                     "bit-exact ") + tc.name);
                        const double trel = std::fabs(hdr[m].total - total) / total;
                        worst_total_rel = std::max(worst_total_rel, trel);
                        ember_test::expect_true(trel < 1e-6, "sparse_dist total rel < 1e-6");
                    } else {
                        ember_test::expect_eq_i(ent[off].id, amax, "sparse_dist greedy entry");
                    }

                    const ember::spec::SparseDist sp =
                        ember::spec::sparse_from_gpu(hdr[m], ent + off, pa[m]);
                    const ember::spec::SparseDist rs = ember::spec::sparse_from_dense(ref);
                    const bool support_ok = sp.ids == rs.ids;
                    ember_test::expect_true(support_ok, std::string("sparse_dist support == "
                                                                    "filtered_probs ") + tc.name);
                    if (support_ok) {
                        double sum = 0.0;
                        for (size_t j = 0; j < sp.size(); ++j) {
                            worst_dp = std::max(worst_dp, std::fabs(sp.probs[j] - rs.probs[j]));
                            sum += sp.probs[j];
                        }
                        ember_test::expect_true(std::fabs(sum - 1.0) < 1e-12, "sparse sums to 1");
                    }

                    // sparse vs dense sampler / rejection on the SAME p (the reference): identical
                    // draws and identical Rng consumption for identical seeds
                    if (pa[m].temperature > 0.0f) {
                        const uint32_t mq = (m + 1u) % M;
                        std::vector<int32_t> qseen(V, 0);
                        const std::vector<double> qd = ember::spec::filtered_probs(
                            logits.data() + size_t(mq) * V, qseen.data(), V, pa[mq]);
                        const ember::spec::SparseDist qs = ember::spec::sparse_from_dense(qd);
                        bool same = true;
                        for (uint64_t t = 0; t < (V > 4096u ? 8u : 64u) && same; ++t) {
                            ember::spec::Rng ra(0xABCDEFull + t * 7919ull + m);
                            ember::spec::Rng rb(0xABCDEFull + t * 7919ull + m);
                            const int32_t xa = ember::spec::sample_categorical(qd, ra);
                            const int32_t xb = ember::spec::sample_categorical_sparse(qs, rb);
                            same = same && xa == xb;
                            const auto rra = ember::spec::rejection_step(ref, qd, xa, ra);
                            const auto rrb = ember::spec::rejection_step_sparse(rs, qs, xb, rb);
                            same = same && rra.accepted == rrb.accepted &&
                                   rra.correction == rrb.correction && ra.state == rb.state;
                        }
                        ember_test::expect_true(same, "sparse sampler == dense sampler");
                    }
                    off += k_eff;
                    ++rows_checked;
                }
                d.free(bl); d.free(bs); d.free(bp); d.free(bm); d.free(bws); d.free(bo);
            }
        }
    }
    std::printf("  sparse_dist: %llu rows, max|p_gpu - p_ref| = %.3e, max total rel = %.3e\n",
                (unsigned long long)rows_checked, worst_dp, worst_total_rel);
    ember_test::expect_true(worst_dp < 1e-12, "sparse_dist max |dp| < 1e-12");

    // timing at the real vocab (native label is the caller's; events on `st`)
    {
        const uint32_t V = 248320;
        for (const uint32_t M : {1u, 4u, 16u}) {
            std::vector<float> logits(size_t(M) * V);
            for (auto& v : logits) v = rng.normal() * 2.0f;
            std::vector<SampleParams> pa(M);
            for (auto& p : pa) {
                p.temperature = 1.0f;
                p.top_k = 20;
                p.top_p = 0.95f;
            }
            DeviceBuffer bl = push(d, logits.data(), logits.size() * 4, "sdt.l");
            DeviceBuffer bp = push(d, pa.data(), pa.size() * sizeof(SampleParams), "sdt.pa");
            DeviceBuffer bws = d.alloc(ember::kern::sample_ws_bytes(M, V), "sdt.ws", MemClass::Workspace);
            DeviceBuffer bo = d.alloc(ember::kern::sparse_dist_out_capacity(M), "sdt.out",
                                      MemClass::Workspace);
            std::vector<int32_t> seen(size_t(M) * V, 0);
            DeviceBuffer bs = push(d, seen.data(), seen.size() * 4, "sdt.seen");
            hipEvent_t e0, e1;
            (void)hipEventCreate(&e0);
            (void)hipEventCreate(&e1);
            const hipStream_t hs = static_cast<hipStream_t>(st);
            auto run_sparse = [&]() {
                ember::kern::sample_sparse_dist(d, st, bl.dev, nullptr, bp.dev, nullptr, bws.dev,
                                                bo.dev, M, V);
            };
            auto run_sample = [&]() {
                ember::kern::sample(d, st, bl.dev, bs.dev, bp.dev, bws.dev, bo.dev, M, V);
            };
            auto time_block = [&](auto&& fn) {
                (void)hipEventRecord(e0, hs);
                const int reps = 20;
                for (int r = 0; r < reps; ++r) fn();
                (void)hipEventRecord(e1, hs);
                (void)hipEventSynchronize(e1);
                float ms = 0.0f;
                (void)hipEventElapsedTime(&ms, e0, e1);
                return double(ms) * 1000.0 / reps;
            };
            // warm the clocks, then interleave A/B blocks and keep the median block
            for (int w = 0; w < 200; ++w) {
                run_sparse();
                run_sample();
            }
            std::vector<double> ta, tb;
            for (int blk = 0; blk < 7; ++blk) {
                ta.push_back(time_block(run_sparse));
                tb.push_back(time_block(run_sample));
            }
            std::sort(ta.begin(), ta.end());
            std::sort(tb.begin(), tb.end());
            const double us_sparse = ta[ta.size() / 2];
            const double us_sample = tb[tb.size() / 2];
            std::printf("  sparse_dist timing V=%u M=%u: sample_sparse_dist %.1f us, sample %.1f us"
                        " (D2H %llu B vs %llu B logits)\n",
                        V, M, us_sparse, us_sample,
                        (unsigned long long)ember::kern::sparse_dist_out_bytes(pa.data(), M, V),
                        (unsigned long long)(uint64_t(M) * V * 4));
            (void)hipEventDestroy(e0);
            (void)hipEventDestroy(e1);
            d.free(bl); d.free(bp); d.free(bws); d.free(bo); d.free(bs);
        }
    }
    section_ok("sparse_dist", before);
}

// ---------------------------------------------------------------------------
// PLE
// ---------------------------------------------------------------------------

void test_ple(Device& d, StreamHandle st) {
    const int before = failures_at();
    Rng rng(0x0F1E);
    const uint32_t M = 4, streams = 4, H = 128, ple = 128;
    const uint32_t H4 = streams * H;

    std::vector<float> e = hip_test::rand_vec(rng, size_t(M) * ple, -1.f, 1.f);
    std::vector<float> S = hip_test::rand_vec(rng, size_t(M) * H4, -1.5f, 1.5f);
    std::vector<uint16_t> w_key = hip_test::rand_bf16(rng, size_t(H4) * ple, -0.1f, 0.1f);
    std::vector<uint16_t> w_val = hip_test::rand_bf16(rng, size_t(H) * ple, -0.1f, 0.1f);
    std::vector<float> w_nq = hip_test::rand_vec(rng, H4, -0.4f, 0.4f);
    std::vector<float> w_nk = hip_test::rand_vec(rng, H4, -0.4f, 0.4f);
    std::vector<float> w_nc = hip_test::rand_vec(rng, H4, -0.4f, 0.4f);
    std::vector<uint16_t> w_conv = hip_test::rand_bf16(rng, size_t(4) * H4, -0.2f, 0.2f);
    std::vector<float> state_ref(size_t(M) * 9 * H4);
    for (auto& v : state_ref) v = rng.uniform(-0.5f, 0.5f);

    const std::vector<float> key_ref = ref::ple_key_proj(w_key, e, M, streams, H, ple);
    const std::vector<float> val_ref = ref::ple_val_proj(w_val, e, M, H, ple);
    const std::vector<float> gv_ref = ref::ple_gate(S, key_ref, w_nq, w_nk, val_ref, M, streams,
                                                    H, kEps);
    std::vector<float> nconv_ref(size_t(M) * H4);
    ref::rmsnorm_grouped(gv_ref, w_nc, nconv_ref, M, streams, H, kEps);
    std::vector<float> state_after = state_ref;
    const std::vector<float> out_ref =
        ref::ple_conv(w_conv, gv_ref, nconv_ref, state_after, M, streams, H, 4, 3, 9);

    DeviceBuffer be = push(d, e.data(), e.size() * 4, "p.e");
    DeviceBuffer bS = push(d, S.data(), S.size() * 4, "p.S");
    DeviceBuffer bwk = push(d, w_key.data(), w_key.size() * 2, "p.wk");
    DeviceBuffer bwv = push(d, w_val.data(), w_val.size() * 2, "p.wv");
    DeviceBuffer bnq = push(d, w_nq.data(), w_nq.size() * 4, "p.nq");
    DeviceBuffer bnk = push(d, w_nk.data(), w_nk.size() * 4, "p.nk");
    DeviceBuffer bnc = push(d, w_nc.data(), w_nc.size() * 4, "p.nc");
    DeviceBuffer bwc = push(d, w_conv.data(), w_conv.size() * 2, "p.wc");
    DeviceBuffer bkey = d.alloc(key_ref.size() * 4, "p.key", MemClass::Workspace);
    DeviceBuffer bval = d.alloc(val_ref.size() * 4, "p.val", MemClass::Workspace);
    DeviceBuffer bgv = d.alloc(gv_ref.size() * 4, "p.gv", MemClass::Workspace);
    DeviceBuffer bncv = d.alloc(nconv_ref.size() * 4, "p.nconv", MemClass::Workspace);
    DeviceBuffer bstate = push(d, state_ref.data(), state_ref.size() * 4, "p.state");
    DeviceBuffer bout = d.alloc(out_ref.size() * 4, "p.out", MemClass::Workspace);

    ember::kern::ple_key_proj(d, st, bwk.dev, be.dev, bkey.dev, M, streams, H, ple);
    ember::kern::ple_val_proj(d, st, bwv.dev, be.dev, bval.dev, M, H, ple);
    ember::kern::ple_gate(d, st, bS.dev, bkey.dev, bnq.dev, bnk.dev, bval.dev, bgv.dev, M,
                          streams, H, kEps);
    ember::kern::rmsnorm_grouped(d, st, bgv.dev, bnc.dev, bncv.dev, M, streams, H, kEps);
    ember::kern::ple_conv(d, st, bwc.dev, bgv.dev, bncv.dev, bstate.dev, bout.dev, M, streams, H,
                          4, 3, 9);

    // each comparison gets its own exactly-sized vector: a reused vector
    // resized up would value-initialise (zero) the appended range and wipe
    // freshly pulled data
    std::vector<float> got_key(key_ref.size());
    pull(d, got_key.data(), bkey);
    ember_test::expect_true(
        hip_test::vec_close(got_key.data(), key_ref.data(), got_key.size(), 2e-4, 1e-4),
        "ple key close");
    std::vector<float> got_val(val_ref.size());
    pull(d, got_val.data(), bval);
    ember_test::expect_true(
        hip_test::vec_close(got_val.data(), val_ref.data(), got_val.size(), 2e-4, 1e-4),
        "ple val close");
    std::vector<float> got(gv_ref.size());
    pull(d, got.data(), bgv);
    {
        size_t bad = 0;
        const bool close = hip_test::vec_close(got.data(), gv_ref.data(), got.size(), 2e-4,
                                               1e-4, &bad);
        ember_test::expect_true(close, "ple gv close");
        if (!close) {
            // per-(token, stream) error map: which blocks are wrong?
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t sblock = 0; sblock < streams; ++sblock) {
                    double maxrel = 0;
                    double gsum = 0, csum = 0;
                    for (uint32_t i = 0; i < H; ++i) {
                        const float g = got[(size_t(m) * streams + sblock) * H + i];
                        const float c = gv_ref[(size_t(m) * streams + sblock) * H + i];
                        gsum += std::fabs(g);
                        csum += std::fabs(c);
                        const double denom = std::fabs(c) > 1e-9 ? std::fabs(c) : 1e-9;
                        maxrel = std::max(maxrel, std::fabs(double(g) - double(c)) / denom);
                    }
                    std::fprintf(stderr, "    gv m=%u s=%u: maxrel %.3g  |gpu| %.4g |cpu| %.4g\n",
                                 m, sblock, maxrel, gsum, csum);
                }
            }
        }
    }
    pull(d, got.data(), bncv);
    got.resize(nconv_ref.size());
    ember_test::expect_true(
        hip_test::vec_close(got.data(), nconv_ref.data(), got.size(), 2e-4, 1e-4),
        "ple nconv close");
    std::vector<float> got_state(state_ref.size());
    pull(d, got_state.data(), bstate);
    ember_test::expect_true(hip_test::vec_close(got_state.data(), state_after.data(),
                                               got_state.size(), 2e-4, 1e-4),
                            "ple state-after close");
    std::vector<float> got_out(out_ref.size());
    pull(d, got_out.data(), bout);
    ember_test::expect_true(hip_test::vec_close(got_out.data(), out_ref.data(), got_out.size(),
                                               2e-4, 1e-4),
                            "ple out close");
    std::printf("  ple chain (M=4, H=128, k=4 d=3, 9-token state) ok\n");

    d.free(be); d.free(bS); d.free(bwk); d.free(bwv); d.free(bnq); d.free(bnk);
    d.free(bnc); d.free(bwc); d.free(bkey); d.free(bval); d.free(bgv); d.free(bncv);
    d.free(bstate); d.free(bout);
    section_ok("ple", before);
}

// ---------------------------------------------------------------------------
// determinism: identical inputs -> identical bits (item 6)
// ---------------------------------------------------------------------------

template <typename F>
void repeat_bitexact(Device& d, F&& run_twice, const char* what) {
    (void)d;
    // run_twice(fill_fn) fills two fresh output buffers; both runs get the
    // same inputs. Compare raw bytes.
    std::vector<std::vector<uint8_t>> outs;
    for (int rep = 0; rep < 3; ++rep) {
        outs.push_back(run_twice());
    }
    const bool same = hip_test::bits_equal(outs[0].data(), outs[1].data(), outs[0].size()) &&
                      hip_test::bits_equal(outs[1].data(), outs[2].data(), outs[1].size());
    ember_test::expect_true(same, what);
}

void test_determinism(Device& d, StreamHandle st) {
    const int before = failures_at();
    Rng rng(0xD15E);

    // norms
    {
        const uint32_t M = 16, H = 2048;
        std::vector<float> x = hip_test::rand_vec(rng, size_t(M) * H, -2.f, 2.f);
        std::vector<float> w = hip_test::rand_vec(rng, H, -0.5f, 1.5f);
        DeviceBuffer bx = push(d, x.data(), x.size() * 4, "d.x");
        DeviceBuffer bw = push(d, w.data(), w.size() * 4, "d.w");
        repeat_bitexact(
            d,
            [&] {
                DeviceBuffer by = d.alloc(x.size() * 4, "d.y", MemClass::Workspace);
                ember::kern::rmsnorm_plain(d, st, bx.dev, bw.dev, by.dev, M, H, kEps);
                std::vector<uint8_t> raw(x.size() * 4);
                pull(d, raw.data(), by);
                d.free(by);
                return raw;
            },
            "rmsnorm_plain bit-identical across 3 runs");
        d.free(bx); d.free(bw);
    }

    // HC chain (including Flash H=4096 + hc_post)
    for (auto [M, streams, H, r] : std::vector<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>>{
             {8u, 4u, 512u, 64u},
             {4u, 4u, 4096u, 256u},
         }) {
        const uint32_t H4 = streams * H;
        std::vector<float> S = hip_test::rand_vec(rng, size_t(M) * H4, -1.5f, 1.5f);
        std::vector<float> w_norm = hip_test::rand_vec(rng, H4, -0.4f, 0.4f);
        std::vector<float> y = hip_test::rand_vec(rng, size_t(M) * H, -1.f, 1.f);
        std::vector<uint16_t> wd = hip_test::rand_bf16(rng, size_t(r) * H4, -0.05f, 0.05f);
        std::vector<uint16_t> wu = hip_test::rand_bf16(rng, size_t(H4) * r, -0.05f, 0.05f);
        std::vector<uint16_t> wi = hip_test::rand_bf16(rng, size_t(streams) * H4, -0.05f, 0.05f);
        DeviceBuffer bS0 = push(d, S.data(), S.size() * 4, "d.S0");
        DeviceBuffer by = push(d, y.data(), y.size() * 4, "d.y");
        DeviceBuffer bn = push(d, w_norm.data(), w_norm.size() * 4, "d.nw");
        DeviceBuffer bd = push(d, wd.data(), wd.size() * 2, "d.wd");
        DeviceBuffer bu = push(d, wu.data(), wu.size() * 2, "d.wu");
        DeviceBuffer bi = push(d, wi.data(), wi.size() * 2, "d.wi");
        repeat_bitexact(
            d,
            [&] {
                DeviceBuffer bS = d.alloc(size_t(M) * H4 * 4, "d.S", MemClass::Workspace);
                DeviceBuffer bN = d.alloc(size_t(M) * H4 * 4, "d.n", MemClass::Workspace);
                DeviceBuffer bT = d.alloc(size_t(M) * r * 4, "d.t", MemClass::Workspace);
                DeviceBuffer bM = d.alloc(size_t(M) * H * 4, "d.m", MemClass::Workspace);
                DeviceBuffer bI = d.alloc(size_t(M) * streams * 4, "d.i", MemClass::Workspace);
                d.memcpy_d2d(bS.dev, bS0.dev, size_t(M) * H4 * 4);
                ember::kern::rmsnorm_grouped(d, st, bS.dev, bn.dev, bN.dev, M, streams, H, kEps);
                ember::kern::hc_down(d, st, bd.dev, bN.dev, bT.dev, M, streams, H, r);
                ember::kern::hc_mix_inject(d, st, bu.dev, bi.dev, bT.dev, bN.dev, bM.dev, bI.dev,
                                           M, streams, H, r);
                ember::kern::hc_post(d, st, bS.dev, bI.dev, by.dev, M, streams, H);
                std::vector<uint8_t> raw(size_t(M) * (H4 + r + H + streams + H4) * 4);
                pull(d, raw.data(), bN);
                d.memcpy_d2h(raw.data() + size_t(M) * H4 * 4, bT.dev, size_t(M) * r * 4);
                d.memcpy_d2h(raw.data() + size_t(M) * (H4 + r) * 4, bM.dev, size_t(M) * H * 4);
                d.memcpy_d2h(raw.data() + size_t(M) * (H4 + r + H) * 4, bI.dev,
                             size_t(M) * streams * 4);
                d.memcpy_d2h(raw.data() + size_t(M) * (H4 + r + H + streams) * 4, bS.dev,
                             size_t(M) * H4 * 4);
                d.free(bS); d.free(bN); d.free(bT); d.free(bM); d.free(bI);
                return raw;
            },
            "hc chain bit-identical across 3 runs");
        d.free(bS0); d.free(by); d.free(bn); d.free(bd); d.free(bu); d.free(bi);
    }

    // hc_post_rmsnorm_grouped determinism (H=2048, H=4096, and unaligned fallback)
    for (auto [M, streams, H] : std::vector<std::tuple<uint32_t, uint32_t, uint32_t>>{
             {4u, 4u, 2048u},
             {4u, 4u, 4096u},
             {3u, 4u, 101u},
         }) {
        const uint32_t H4 = streams * H;
        std::vector<float> S = hip_test::rand_vec(rng, size_t(M) * H4, -1.5f, 1.5f);
        std::vector<float> w_norm = hip_test::rand_vec(rng, H4, -0.4f, 0.4f);
        std::vector<float> y = hip_test::rand_vec(rng, size_t(M) * H, -1.f, 1.f);
        std::vector<float> inj = hip_test::rand_vec(rng, size_t(M) * streams, -1.f, 1.f);
        DeviceBuffer bS0 = push(d, S.data(), S.size() * 4, "d.pnS0");
        DeviceBuffer by = push(d, y.data(), y.size() * 4, "d.pny");
        DeviceBuffer bn = push(d, w_norm.data(), w_norm.size() * 4, "d.pnnw");
        DeviceBuffer binj = push(d, inj.data(), inj.size() * 4, "d.pni");
        repeat_bitexact(
            d,
            [&] {
                DeviceBuffer bS = d.alloc(size_t(M) * H4 * 4, "d.pnS", MemClass::Workspace);
                DeviceBuffer bNO = d.alloc(size_t(M) * H4 * 4, "d.pnO", MemClass::Workspace);
                d.memcpy_d2d(bS.dev, bS0.dev, size_t(M) * H4 * 4);
                ember::kern::hc_post_rmsnorm_grouped(d, st, bS.dev, binj.dev, by.dev, bn.dev,
                                                     bNO.dev, M, streams, H, kEps);
                std::vector<uint8_t> raw(size_t(M) * H4 * 8);
                pull(d, raw.data(), bS);
                d.memcpy_d2h(raw.data() + size_t(M) * H4 * 4, bNO.dev, size_t(M) * H4 * 4);
                d.free(bS); d.free(bNO);
                return raw;
            },
            "hc_post_rmsnorm_grouped bit-identical across 3 runs");
        d.free(bS0); d.free(by); d.free(bn); d.free(binj);
    }

    // router (legacy + ws) + sampler + ple conv (state shift included)
    {
        const uint32_t E = 512, k = 10, H = 4096, M = 4;
        std::vector<float> x = hip_test::rand_vec(rng, size_t(M) * H, -1.f, 1.f);
        std::vector<uint16_t> w = hip_test::rand_bf16(rng, size_t(E) * H, -0.08f, 0.08f);
        DeviceBuffer bx = push(d, x.data(), x.size() * 4, "d.rx");
        DeviceBuffer bw = push(d, w.data(), w.size() * 2, "d.rw");
        repeat_bitexact(
            d,
            [&] {
                DeviceBuffer bws = d.alloc(size_t(M) * E * 4, "d.rlws", MemClass::Workspace);
                DeviceBuffer bid = d.alloc(size_t(M) * k * 4, "d.rid", MemClass::Workspace);
                DeviceBuffer bwt = d.alloc(size_t(M) * k * 4, "d.rwt", MemClass::Workspace);
                ember::kern::router_topk_ws(d, st, bw.dev, bx.dev, bws.dev, bid.dev, bwt.dev, M, E,
                                            H, k);
                std::vector<uint8_t> raw(size_t(M) * k * 8);
                pull(d, raw.data(), bid);
                d.memcpy_d2h(raw.data() + size_t(M) * k * 4, bwt.dev, size_t(M) * k * 4);
                d.free(bws); d.free(bid); d.free(bwt);
                return raw;
            },
            "router_topk_ws bit-identical across 3 runs");
        d.free(bx); d.free(bw);
    }
    {
        const uint32_t E = 256, k = 8, H = 512, M = 4;
        std::vector<float> x = hip_test::rand_vec(rng, size_t(M) * H, -1.f, 1.f);
        std::vector<uint16_t> w = hip_test::rand_bf16(rng, size_t(E) * H, -0.08f, 0.08f);
        DeviceBuffer bx = push(d, x.data(), x.size() * 4, "d.rx");
        DeviceBuffer bw = push(d, w.data(), w.size() * 2, "d.rw");
        repeat_bitexact(
            d,
            [&] {
                DeviceBuffer bid = d.alloc(size_t(M) * k * 4, "d.rid", MemClass::Workspace);
                DeviceBuffer bwt = d.alloc(size_t(M) * k * 4, "d.rwt", MemClass::Workspace);
                ember::kern::router_topk(d, st, bw.dev, bx.dev, bid.dev, bwt.dev, M, E, H, k);
                std::vector<uint8_t> raw(size_t(M) * k * 8);
                pull(d, raw.data(), bid);
                d.memcpy_d2h(raw.data() + size_t(M) * k * 4, bwt.dev, size_t(M) * k * 4);
                d.free(bid); d.free(bwt);
                return raw;
            },
            "router bit-identical across 3 runs");
        d.free(bx); d.free(bw);
    }
    {
        const uint32_t V = 512, M = 4;
        std::vector<float> logits(size_t(M) * V);
        for (auto& v : logits) v = rng.normal() * 8.0f;
        std::vector<int32_t> seen(size_t(M) * V, 0);
        std::vector<ember::kern::SampleParams> pa(M);
        for (uint32_t m = 0; m < M; ++m) {
            pa[m] = {0.9f, 40, 0.95f, 0.01f, 0.5f, 0x1234u + m};
        }
        DeviceBuffer bl = push(d, logits.data(), logits.size() * 4, "d.sl");
        DeviceBuffer bs = push(d, seen.data(), seen.size() * 4, "d.ss");
        DeviceBuffer bp = push(d, pa.data(), pa.size() * sizeof(ember::kern::SampleParams),
                               "d.sp");
        repeat_bitexact(
            d,
            [&] {
                DeviceBuffer bws = d.alloc(ember::kern::sample_ws_bytes(M, V), "d.sws", MemClass::Workspace);
                DeviceBuffer bo = d.alloc(M * 4, "d.so", MemClass::Workspace);
                ember::kern::sample(d, st, bl.dev, bs.dev, bp.dev, bws.dev, bo.dev, M, V);
                std::vector<uint8_t> raw(M * 4);
                pull(d, raw.data(), bo);
                d.free(bws); d.free(bo);
                return raw;
            },
            "sampler bit-identical across 3 runs");
        d.free(bl); d.free(bs); d.free(bp);
    }
    {
        const uint32_t M = 2, streams = 4, H = 64, H4 = streams * H;
        std::vector<float> gv = hip_test::rand_vec(rng, size_t(M) * H4, -1.f, 1.f);
        std::vector<float> nconv = hip_test::rand_vec(rng, size_t(M) * H4, -1.f, 1.f);
        std::vector<uint16_t> wc = hip_test::rand_bf16(rng, size_t(4) * H4, -0.2f, 0.2f);
        std::vector<float> state0(size_t(M) * 9 * H4);
        for (auto& v : state0) v = rng.uniform(-0.5f, 0.5f);
        DeviceBuffer bgv = push(d, gv.data(), gv.size() * 4, "d.pgv");
        DeviceBuffer bnc = push(d, nconv.data(), nconv.size() * 4, "d.pnc");
        DeviceBuffer bwc = push(d, wc.data(), wc.size() * 2, "d.pwc");
        DeviceBuffer bst0 = push(d, state0.data(), state0.size() * 4, "d.pst0");
        repeat_bitexact(
            d,
            [&] {
                DeviceBuffer bst = d.alloc(state0.size() * 4, "d.pst", MemClass::Workspace);
                DeviceBuffer bo = d.alloc(size_t(M) * H4 * 4, "d.pout", MemClass::Workspace);
                d.memcpy_d2d(bst.dev, bst0.dev, state0.size() * 4);
                ember::kern::ple_conv(d, st, bwc.dev, bgv.dev, bnc.dev, bst.dev, bo.dev, M,
                                      streams, H, 4, 3, 9);
                std::vector<uint8_t> raw(state0.size() * 4 + size_t(M) * H4 * 4);
                pull(d, raw.data(), bo); // out first
                d.memcpy_d2h(raw.data() + size_t(M) * H4 * 4, bst.dev, state0.size() * 4);
                d.free(bst); d.free(bo);
                return raw;
            },
            "ple conv (state shift) bit-identical across 3 runs");
        d.free(bgv); d.free(bnc); d.free(bwc); d.free(bst0);
    }
    section_ok("determinism", before);
}

// ---------------------------------------------------------------------------
// runtime / arena / pool / loader on the real device + the tracker report
// ---------------------------------------------------------------------------

void test_runtime_on_gpu(Device& d, StreamHandle st) {
    const int before = failures_at();
    (void)st;

    // ---- the sample run: tiny model loaded onto the device ---------------
    ember::ModelSpec spec = tiny_spec();
    {
        // write the synthetic GGUF
        ember_test::GgufBuilder g;
        const std::vector<ember::ExpectedTensor> want = ember::expected_tensors(spec);
        struct T {
            const ember::ExpectedTensor* e;
            uint64_t nbytes, offset;
        };
        std::vector<T> ts;
        uint64_t off = 0;
        for (const auto& e : want) {
            const uint64_t nbytes = ember::ggml_nbytes(ember::GgmlType::F32, e.ne);
            g.tensor_info(e.name, uint32_t(ember::GgmlType::F32), e.ne, e.n_dims, off);
            ts.push_back({&e, nbytes, off});
            off = ember_test::align_up(off + nbytes, 32);
        }
        g.pad_to(ember_test::align_up(g.bytes().size(), 32), 0xAA);
        std::vector<uint8_t> data(size_t(off), 0);
        for (size_t i = 0; i < ts.size(); ++i) {
            for (uint64_t j = 0; j < ts[i].nbytes / 4; ++j) {
                const float v = float(j) * 0.25f + float(i);
                std::memcpy(data.data() + ts[i].offset + j * 4, &v, 4);
            }
        }
        g.raw(data.data(), data.size());
        g.finalize();
        const std::string path = "/tmp/ember_p1a_tiny.gguf";
        ember_test::write_file(path, g.bytes());

        auto file = ember::GgufFile::open(path);
        const ember::Catalog cat = ember::build_catalog(spec, file.tensors());
        ember_test::expect_true(cat.ok(), "tiny catalog ok on GPU");

        ember::LoadedModel lm;
        const ember::LoadReport rep = ember::load_tier_g(d, file, spec, cat, lm);
        ember_test::expect_true(rep.loaded == lm.tensors.size() && rep.loaded > 50,
                                "tiny model loaded onto the device");
        // spot-check one tensor round trip
        const ember::LoadedTensor* qkv = lm.find("blk.0.attn_qkv.weight");
        ember_test::expect_true(qkv != nullptr, "qkv present");
        {
            const uint64_t n_elem = qkv->ne[0] * qkv->ne[1];
            std::vector<float> got(n_elem), wantv(n_elem);
            d.memcpy_d2h(got.data(), qkv->data(), n_elem * 4);
            const auto view = file.tensor_view(*file.find_tensor("blk.0.attn_qkv.weight"));
            std::memcpy(wantv.data(), view.data, n_elem * 4);
            ember_test::expect_true(hip_test::bits_equal(got.data(), wantv.data(), n_elem * 4),
                                    "device bytes == file bytes");
        }
        std::printf("%s", d.tracker().report().c_str());
    }

    // ---- arena + pool on the device ----------------------------------------
    {
        ember::ArenaConfig ac;
        ac.granule_bytes = 128ull << 10; // tiny spec page fits one granule
        ac.n_granules = 24;
        ember::VramArena arena(d, ac, "gpu_arena");
        ember::TokenPool::Config pc;
        pc.kv = ember::KvType::BF16;
        pc.n_slots = 2;
        pc.max_ctx_tokens = 24 * 256;
        ember::TokenPool pool(d, arena, spec, pc);
        ember_test::expect_true(pool.append(0, 600), "append 600 on GPU");
        // write a pattern through the pool's device pointers and read back
        for (uint32_t p = 0; p < 3; ++p) {
            const int32_t base = pool.page_base(0, p);
            uint8_t* dev_ptr = pool.page_ptr(base);
            std::vector<uint8_t> pat(256, uint8_t(0xA0 + p));
            d.memcpy_h2d(dev_ptr, pat.data(), 256);
            std::vector<uint8_t> got(256);
            d.memcpy_d2h(got.data(), dev_ptr, 256);
            ember_test::expect_true(hip_test::bits_equal(got.data(), pat.data(), 256),
                                    "page memory round trip");
        }
        // page table in device memory matches the host mirror
        {
            std::vector<int32_t> table(size_t(2) * pool.max_pages_per_slot());
            d.memcpy_d2h(table.data(), pool.page_table().dev, table.size() * 4);
            bool ok = table[0] == pool.page_base(0, 0) && table[1] == pool.page_base(0, 1) &&
                      table[2] == pool.page_base(0, 2);
            ember_test::expect_true(ok, "device page table == host mirror");
        }
        pool.rollback(0, 300);
        ember_test::expect_eq(pool.pos(0), uint64_t(300), "rollback on GPU");
        pool.free_slot(0);
        std::printf("%s", arena.report().c_str());
        std::printf("%s", pool.report().c_str());
    }

    // ---- per-slot state on the device --------------------------------------
    {
        ember::SlotStates states(d, spec, 2);
        const ember::SlotStateLayout& lay = states.layout();
        std::vector<float> pat(lay.gdn_state_bytes / 4);
        for (size_t i = 0; i < pat.size(); ++i) pat[i] = float(i % 977);
        uint8_t* gdn = states.section_ptr(1, lay.gdn_state_off);
        d.memcpy_h2d(gdn, pat.data(), pat.size() * 4);
        states.gdn_snapshot_to_mtp(1);
        std::vector<float> got(pat.size());
        d.memcpy_d2h(got.data(), states.section_ptr(1, lay.mtp_gdn_state_off), pat.size() * 4);
        ember_test::expect_true(hip_test::bits_equal(got.data(), pat.data(), pat.size() * 4),
                                "MTP double buffer on the device");
    }
    section_ok("runtime_gpu", before);
}

// ---------------------------------------------------------------------------
// --bench: cold-L3 (>= 160 MiB rotation) microbench for HC & router_topk_ws
// ---------------------------------------------------------------------------

void bench_hc_router(Device& d, StreamHandle st) {
    constexpr size_t kMinColdBytes = 160ull << 20; // > 96 MiB RX 7900 XTX Infinity Cache
    constexpr int kWarmup = 2;
    constexpr int kReps = 20;

    auto chk = [](hipError_t e) {
        if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
    };
    hipEvent_t e0 = nullptr, e1 = nullptr;
    chk(hipEventCreate(&e0));
    chk(hipEventCreate(&e1));

    auto measure_ring = [&](const char* kernel_name, const char* shape_tag, uint32_t M,
                            size_t eff_bytes, uint32_t n_slots, auto&& fn) {
        // 1) Isolated per-launch timing (includes stream event fence overhead)
        std::vector<double> us_samples;
        us_samples.reserve(kReps);
        for (int rep = 0; rep < kWarmup + kReps; ++rep) {
            const uint32_t slot = uint32_t(rep) % n_slots;
            chk(hipEventRecord(e0, static_cast<hipStream_t>(st)));
            fn(slot);
            chk(hipEventRecord(e1, static_cast<hipStream_t>(st)));
            chk(hipEventSynchronize(e1));
            if (rep >= kWarmup) {
                float ms = 0.0f;
                chk(hipEventElapsedTime(&ms, e0, e1));
                us_samples.push_back(double(ms) * 1000.0);
            }
        }
        std::sort(us_samples.begin(), us_samples.end());
        const double med_us = us_samples[us_samples.size() / 2];

        // 2) Pipelined cold-L3 ring timing (back-to-back across all n_slots >= 160 MiB)
        for (uint32_t w = 0; w < 2; ++w) fn(w % n_slots);
        chk(hipStreamSynchronize(static_cast<hipStream_t>(st)));
        chk(hipEventRecord(e0, static_cast<hipStream_t>(st)));
        for (uint32_t s = 0; s < n_slots; ++s) {
            fn(s);
        }
        chk(hipEventRecord(e1, static_cast<hipStream_t>(st)));
        chk(hipEventSynchronize(e1));
        float pipe_ms = 0.0f;
        chk(hipEventElapsedTime(&pipe_ms, e0, e1));
        const double pipe_us = (double(pipe_ms) * 1000.0) / double(n_slots);
        const double pipe_gbps = double(eff_bytes) / (pipe_us * 1000.0);
        std::printf(
            "BENCH %-14s %-6s M=%u  slots=%4u  eff=%.2f MiB  iso=%.2f us  pipe=%.2f us/call  "
            "bw=%.1f GB/s\n",
            kernel_name, shape_tag, M, n_slots, double(eff_bytes) / (1024.0 * 1024.0), med_us,
            pipe_us, pipe_gbps);
    };

    struct BenchShape {
        const char* tag;
        uint32_t streams, H, r, E, k;
    };
    const BenchShape shapes[] = {
        {"35B", 4, 2048, 256, 256, 8},
        {"Flash", 4, 4096, 256, 512, 10},
    };

    Rng rng(0xB34C4ull);
    std::printf("[bench] cold-L3 >= %.0f MiB buffer rotation, %d warmup + %d timed reps\n",
                double(kMinColdBytes) / (1024.0 * 1024.0), kWarmup, kReps);

    for (const BenchShape& sh : shapes) {
        const uint32_t H4 = sh.streams * sh.H;
        for (uint32_t M : {1u, 4u}) {
            // 1. hc_down
            {
                const size_t w_elem = size_t(sh.r) * H4;
                const size_t w_bytes = w_elem * sizeof(uint16_t);
                const uint32_t n_slots =
                    std::max<uint32_t>(uint32_t(kWarmup + kReps),
                                       uint32_t((kMinColdBytes + w_bytes - 1) / w_bytes));
                std::vector<uint16_t> w_one = hip_test::rand_bf16(rng, w_elem, -0.02f, 0.02f);
                std::vector<float> n_one = hip_test::rand_vec(rng, size_t(M) * H4, -1.f, 1.f);
                DeviceBuffer bw = d.alloc(size_t(n_slots) * w_bytes, "b.wd", MemClass::Workspace);
                for (uint32_t s = 0; s < n_slots; ++s) {
                    d.memcpy_h2d(static_cast<uint8_t*>(bw.dev) + size_t(s) * w_bytes, w_one.data(),
                                 w_bytes);
                }
                DeviceBuffer bn = push(d, n_one.data(), n_one.size() * 4, "b.n");
                DeviceBuffer bt = d.alloc(size_t(M) * sh.r * 4, "b.t", MemClass::Workspace);
                const size_t eff = w_bytes + size_t(M) * H4 * 4 + size_t(M) * sh.r * 4;
                measure_ring("hc_down", sh.tag, M, eff, n_slots, [&](uint32_t slot) {
                    ember::kern::hc_down(d, st,
                                         static_cast<const uint8_t*>(bw.dev) + size_t(slot) * w_bytes,
                                         bn.dev, bt.dev, M, sh.streams, sh.H, sh.r);
                });
                d.free(bw); d.free(bn); d.free(bt);
            }

            // 2. hc_mix_inject
            {
                const size_t wup_elem = size_t(H4) * sh.r;
                const size_t winj_elem = size_t(sh.streams) * H4;
                const size_t wup_bytes = wup_elem * sizeof(uint16_t);
                const size_t winj_bytes = winj_elem * sizeof(uint16_t);
                const size_t slot_bytes = wup_bytes + winj_bytes;
                const uint32_t n_slots =
                    std::max<uint32_t>(uint32_t(kWarmup + kReps),
                                       uint32_t((kMinColdBytes + slot_bytes - 1) / slot_bytes));
                std::vector<uint16_t> wup_one = hip_test::rand_bf16(rng, wup_elem, -0.05f, 0.05f);
                std::vector<uint16_t> winj_one = hip_test::rand_bf16(rng, winj_elem, -0.02f, 0.02f);
                std::vector<float> t_one = hip_test::rand_vec(rng, size_t(M) * sh.r, -1.f, 1.f);
                std::vector<float> n_one = hip_test::rand_vec(rng, size_t(M) * H4, -1.f, 1.f);
                DeviceBuffer bwup =
                    d.alloc(size_t(n_slots) * wup_bytes, "b.wup", MemClass::Workspace);
                DeviceBuffer bwinj =
                    d.alloc(size_t(n_slots) * winj_bytes, "b.winj", MemClass::Workspace);
                for (uint32_t s = 0; s < n_slots; ++s) {
                    d.memcpy_h2d(static_cast<uint8_t*>(bwup.dev) + size_t(s) * wup_bytes,
                                 wup_one.data(), wup_bytes);
                    d.memcpy_h2d(static_cast<uint8_t*>(bwinj.dev) + size_t(s) * winj_bytes,
                                 winj_one.data(), winj_bytes);
                }
                DeviceBuffer bt = push(d, t_one.data(), t_one.size() * 4, "b.mt");
                DeviceBuffer bn = push(d, n_one.data(), n_one.size() * 4, "b.mn");
                DeviceBuffer bmix = d.alloc(size_t(M) * sh.H * 4, "b.mix", MemClass::Workspace);
                DeviceBuffer binj = d.alloc(size_t(M) * sh.streams * 4, "b.inj", MemClass::Workspace);
                const size_t eff = slot_bytes + size_t(M) * (sh.r + H4 + sh.H + sh.streams) * 4;
                measure_ring("hc_mix_inject", sh.tag, M, eff, n_slots, [&](uint32_t slot) {
                    ember::kern::hc_mix_inject(
                        d, st,
                        static_cast<const uint8_t*>(bwup.dev) + size_t(slot) * wup_bytes,
                        static_cast<const uint8_t*>(bwinj.dev) + size_t(slot) * winj_bytes,
                        bt.dev, bn.dev, bmix.dev, binj.dev, M, sh.streams, sh.H, sh.r);
                });
                d.free(bwup); d.free(bwinj); d.free(bt); d.free(bn); d.free(bmix); d.free(binj);
            }

            // 3. hc_post
            {
                const size_t s_bytes = size_t(M) * H4 * sizeof(float);
                const size_t y_bytes = size_t(M) * sh.H * sizeof(float);
                const size_t slot_bytes = s_bytes + y_bytes;
                const uint32_t n_slots =
                    std::max<uint32_t>(uint32_t(kWarmup + kReps),
                                       uint32_t((kMinColdBytes + slot_bytes - 1) / slot_bytes));
                DeviceBuffer bS = d.alloc(size_t(n_slots) * s_bytes, "b.pS", MemClass::Workspace);
                DeviceBuffer by = d.alloc(size_t(n_slots) * y_bytes, "b.py", MemClass::Workspace);
                std::vector<float> inj_one =
                    hip_test::rand_vec(rng, size_t(M) * sh.streams, 0.1f, 1.0f);
                DeviceBuffer binj = push(d, inj_one.data(), inj_one.size() * 4, "b.pinj");
                // Touch device memory once so pages are committed
                chk(hipMemsetAsync(bS.dev, 0, bS.bytes, static_cast<hipStream_t>(st)));
                chk(hipMemsetAsync(by.dev, 0, by.bytes, static_cast<hipStream_t>(st)));
                chk(hipStreamSynchronize(static_cast<hipStream_t>(st)));
                const size_t eff = 2 * s_bytes + y_bytes + size_t(M) * sh.streams * 4;
                measure_ring("hc_post", sh.tag, M, eff, n_slots, [&](uint32_t slot) {
                    ember::kern::hc_post(
                        d, st,
                        static_cast<uint8_t*>(bS.dev) + size_t(slot) * s_bytes, binj.dev,
                        static_cast<const uint8_t*>(by.dev) + size_t(slot) * y_bytes,
                        M, sh.streams, sh.H);
                });
                d.free(bS); d.free(by); d.free(binj);
            }

            // 4. router_topk_ws
            {
                const size_t w_elem = size_t(sh.E) * sh.H;
                const size_t w_bytes = w_elem * sizeof(uint16_t);
                const uint32_t n_slots =
                    std::max<uint32_t>(uint32_t(kWarmup + kReps),
                                       uint32_t((kMinColdBytes + w_bytes - 1) / w_bytes));
                std::vector<uint16_t> w_one = hip_test::rand_bf16(rng, w_elem, -0.08f, 0.08f);
                std::vector<float> x_one = hip_test::rand_vec(rng, size_t(M) * sh.H, -1.f, 1.f);
                DeviceBuffer bw = d.alloc(size_t(n_slots) * w_bytes, "b.rw", MemClass::Workspace);
                for (uint32_t s = 0; s < n_slots; ++s) {
                    d.memcpy_h2d(static_cast<uint8_t*>(bw.dev) + size_t(s) * w_bytes, w_one.data(),
                                 w_bytes);
                }
                DeviceBuffer bx = push(d, x_one.data(), x_one.size() * 4, "b.rx");
                DeviceBuffer blws = d.alloc(size_t(M) * sh.E * 4, "b.rlws", MemClass::Workspace);
                DeviceBuffer bid = d.alloc(size_t(M) * sh.k * 4, "b.rid", MemClass::Workspace);
                DeviceBuffer bwt = d.alloc(size_t(M) * sh.k * 4, "b.rwt", MemClass::Workspace);
                const size_t eff = w_bytes + size_t(M) * sh.H * 4 + 2 * size_t(M) * sh.E * 4 +
                                   size_t(M) * sh.k * 8;
                measure_ring("router_topk_ws", sh.tag, M, eff, n_slots, [&](uint32_t slot) {
                    ember::kern::router_topk_ws(
                        d, st, static_cast<const uint8_t*>(bw.dev) + size_t(slot) * w_bytes, bx.dev,
                        blws.dev, bid.dev, bwt.dev, M, sh.E, sh.H, sh.k);
                });
                d.free(bw); d.free(bx); d.free(blws); d.free(bid); d.free(bwt);
            }
        }
    }

    chk(hipEventDestroy(e0));
    chk(hipEventDestroy(e1));
}

} // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    std::printf("ember P1a GPU tests\n");
    auto d = Device::open();
    std::printf("%s", d->probe_report().c_str());
    if (d->is_null()) {
        std::fprintf(stderr, "FAIL: built without HIP or no device — the GPU tests need a GPU\n");
        return 2;
    }
    StreamHandle st = d->make_stream();

    if (bench) {
        bench_hc_router(*d, st);
    } else {
        test_norms(*d, st);
        test_hc(*d, st);
        test_router(*d, st);
        test_sampler(*d, st);
        test_sparse_dist(*d, st);
        test_ple(*d, st);
        test_determinism(*d, st);
        test_runtime_on_gpu(*d, st);
    }

    d->destroy_stream(st);
    std::printf("%s: P1a GPU suite, %d failure%s\n",
                ember_test::failures() == 0 ? "PASS" : "FAIL", ember_test::failures(),
                ember_test::failures() == 1 ? "" : "s");
    return ember_test::failures() == 0 ? 0 : 1;
}
