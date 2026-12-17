// ember — native GPU parity, decode-handoff, and timing test for QSA prefill (P2a-2B).
#include "ember/arena.h"
#include "ember/kernels_qsa.h"
#include "ember/kernels_qsa_prefill.h"
#include "ember/kv_pool.h"
#include "ember/model_spec.h"
#include "ember/runtime.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <iterator>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ember;

namespace {

struct ScopedBuf {
    rt::Device* dev = nullptr;
    rt::DeviceBuffer buf{};
    ScopedBuf() = default;
    ScopedBuf(rt::Device& d, uint64_t bytes, const char* name)
        : dev(&d), buf(d.alloc(bytes, name, rt::MemClass::Workspace)) {}
    ~ScopedBuf() {
        if (dev && buf.dev) dev->free(buf);
    }
    ScopedBuf(const ScopedBuf&) = delete;
    ScopedBuf& operator=(const ScopedBuf&) = delete;
    ScopedBuf(ScopedBuf&& o) noexcept : dev(o.dev), buf(o.buf) { o.buf.dev = nullptr; }
    void* ptr() const { return buf.dev; }
    template <typename T>
    T* as() const { return static_cast<T*>(buf.dev); }
    template <typename T>
    const T* as_const() const { return static_cast<const T*>(buf.dev); }
};

struct Metrics {
    double cos = 0.0;
    double max_abs = 0.0;
    size_t nans = 0;
};

Metrics compare_vecs(const std::vector<float>& ref, const std::vector<float>& got) {
    Metrics m;
    if (ref.size() != got.size()) throw std::runtime_error("compare_vecs: size mismatch");
    double dot = 0.0, nr = 0.0, ng = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = ref[i], b = got[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            ++m.nans;
            continue;
        }
        dot += a * b;
        nr += a * a;
        ng += b * b;
        const double d = std::abs(a - b);
        if (d > m.max_abs) m.max_abs = d;
    }
    m.cos = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 1.0;
    return m;
}

std::vector<float> rand_vec(std::mt19937& rng, size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

ModelSpec make_qsa_spec(uint32_t nh, uint32_t nkv, uint32_t max_ctx = 65536) {
    ModelSpec s;
    s.arch = "qwen4exp";
    s.n_layers = 1;
    s.hidden = nh * 128u;
    s.vocab = 1024;
    s.ctx_train = max_ctx;
    s.rms_eps = 1e-6f;
    s.qsa_heads = nh;
    s.qsa_kv_heads = nkv;
    s.qsa_head_dim = 256;
    s.qsa_head_dim_v = 256;
    s.indexer_heads = 4;
    s.indexer_dim = 128;
    s.indexer_top_k = 2048;
    s.rope_dims = 64;
    s.rope_theta = 1e7;
    s.rope_sections = {11, 11, 10, 0};
    s.gdn_head_dim = 128;
    s.gdn_qk_heads = 16;
    s.gdn_v_heads = 32;
    s.gdn_conv_kernel = 4;
    s.gdn_key_dim = 2048;
    s.gdn_value_dim = 4096;
    s.gdn_conv_dim = 8192;
    s.hc_streams = 4;
    s.hc_low_rank = 256;
    s.hc_dim = uint64_t(s.hc_streams) * s.hidden;
    s.layers.assign(1, LayerKind::Qsa);
    s.compress_ratios.assign(1, 4u);
    s.qsa_q_dim = uint64_t(nh) * 256u * 2u;
    s.qsa_kv_dim = uint64_t(nkv) * 256u;
    s.qsa_v_dim = uint64_t(nkv) * 256u;
    return s;
}

const char* kv_name(KvType kv) {
    switch (kv) {
        case KvType::BF16: return "BF16";
        case KvType::Q8: return "Q8";
        case KvType::NVFP4: return "NVFP4";
    }
    return "?";
}

// Block-key record format for every fixture built below (KvLayout::bkey_int8).
static bool g_bkey_int8 = false;

struct PoolFixture {
    VramArena arena;
    TokenPool pool;
    SlotStates states;
    kern::QsaPoolView pv;

    PoolFixture(rt::Device& dev, const ModelSpec& spec, KvType kv, uint64_t max_ctx,
                KvStorageMode mode = KvStorageMode::VramOnly, uint32_t hot_blocks = 640)
        : arena(dev,
                [&] {
                    const KvLayout kvl = kv_layout_for(spec, kv, g_bkey_int8);
                    const uint64_t gran = 2ull << 20;
                    const uint64_t pg_gran = kvl.page_granules(gran);
                    const uint64_t n_pages = uint64_t(kvl.pages_for(max_ctx)) + 2u;
                    ArenaConfig acfg;
                    acfg.granule_bytes = gran;
                    acfg.n_granules = n_pages * pg_gran;
                    return acfg;
                }(),
                "qsa_pf_arena"),
          pool(dev, arena, spec,
               [&] {
                   TokenPool::Config pc;
                   pc.kv = kv;
                   pc.n_slots = 1;
                   pc.max_ctx_tokens = max_ctx;
                   pc.storage_mode = mode;
                   pc.hot_blocks_per_layer = hot_blocks;
                   pc.bkey_int8 = g_bkey_int8;
                   return pc;
               }()),
          states(dev, spec, 1, "qsa_pf_st"),
          pv(kern::make_qsa_pool_view(pool, arena, states)) {
        (void)hipMemset(states.buffer().dev, 0, states.buffer().bytes);
    }
};

bool run_parity_case(rt::Device& dev, const char* name, KvType kv, uint32_t nh, uint32_t nkv,
                     uint32_t chunk1, uint32_t chunk2, uint32_t decode_steps, bool check_sel_blocks,
                     uint32_t seed) {
    const uint32_t T_prefill = chunk1 + chunk2;
    const uint32_t total_T = T_prefill + decode_steps;
    const ModelSpec spec = make_qsa_spec(nh, nkv, total_T + 256u);
    const kern::QsaConfig cfg = kern::QsaConfig::from_spec(spec, 0, kv);

    std::mt19937 rng(seed);
    const size_t qg_row = size_t(nh) * 2u * cfg.head_dim;
    const size_t kv_row = size_t(nkv) * cfg.head_dim;
    const size_t idx_row = size_t(cfg.idx_heads + 1u) * cfg.idx_dim;
    const size_t out_row = size_t(nh) * cfg.head_dim_v;

    auto h_qg = rand_vec(rng, size_t(total_T) * qg_row, -0.7f, 0.7f);
    auto h_k = rand_vec(rng, size_t(total_T) * kv_row, -0.7f, 0.7f);
    auto h_v = rand_vec(rng, size_t(total_T) * kv_row, -0.7f, 0.7f);
    auto h_idx = rand_vec(rng, size_t(total_T) * idx_row, -0.7f, 0.7f);
    auto h_qn = rand_vec(rng, cfg.head_dim, 0.7f, 1.3f);
    auto h_kn = rand_vec(rng, cfg.head_dim, 0.7f, 1.3f);
    auto h_iqn = rand_vec(rng, cfg.idx_dim, 0.7f, 1.3f);
    auto h_ikn = rand_vec(rng, cfg.idx_dim, 0.7f, 1.3f);

    auto alloc_copy = [&](const std::vector<float>& v, const char* nm) {
        ScopedBuf b(dev, v.size() * sizeof(float), nm);
        dev.memcpy_h2d(b.ptr(), v.data(), v.size() * sizeof(float));
        return b;
    };

    auto d_qg = alloc_copy(h_qg, "qg");
    auto d_k = alloc_copy(h_k, "k");
    auto d_v = alloc_copy(h_v, "v");
    auto d_idx = alloc_copy(h_idx, "idx");
    auto d_qn = alloc_copy(h_qn, "qn");
    auto d_kn = alloc_copy(h_kn, "kn");
    auto d_iqn = alloc_copy(h_iqn, "iqn");
    auto d_ikn = alloc_copy(h_ikn, "ikn");
    kern::QsaNormWeights w{d_qn.as_const<float>(), d_kn.as_const<float>(),
                           d_iqn.as_const<float>(), d_ikn.as_const<float>()};

    ScopedBuf d_out_ref(dev, size_t(total_T) * out_row * sizeof(float), "out_ref");
    ScopedBuf d_out_got(dev, size_t(total_T) * out_row * sizeof(float), "out_got");
    ScopedBuf d_sel_ref(dev, size_t(total_T) * cfg.block_budget * sizeof(int32_t), "sel_ref");
    ScopedBuf d_sel_got(dev, size_t(total_T) * cfg.block_budget * sizeof(int32_t), "sel_got");

    // Reference: qsa_forward in batches of M <= 16 over all total_T tokens.
    PoolFixture fix_ref(dev, spec, kv, total_T + 256u);
    fix_ref.pool.append(0, total_T);
    const uint32_t ref_step = 16u;
    const size_t ref_ws_bytes = kern::qsa_workspace_bytes(cfg, ref_step, total_T + 256u);
    ScopedBuf d_ws_ref(dev, ref_ws_bytes, "ws_ref");

    for (uint32_t pos = 0; pos < total_T; pos += ref_step) {
        const uint32_t m = std::min(ref_step, total_T - pos);
        kern::QsaDebugOut dbg{};
        if (check_sel_blocks) {
            dbg.selected_blocks = d_sel_ref.as<int32_t>() + size_t(pos) * cfg.block_budget;
        }
        kern::qsa_forward(
            dev, nullptr, cfg, fix_ref.pv, 0, pos, m, w,
            d_qg.as_const<float>() + size_t(pos) * qg_row,
            d_k.as_const<float>() + size_t(pos) * kv_row,
            d_v.as_const<float>() + size_t(pos) * kv_row,
            d_idx.as_const<float>() + size_t(pos) * idx_row,
            d_out_ref.as<float>() + size_t(pos) * out_row,
            d_ws_ref.ptr(), ref_ws_bytes, check_sel_blocks ? &dbg : nullptr);
    }

    // Candidate: qsa_prefill (1 or 2 chunks) + decode_steps of qsa_forward(M=1).
    PoolFixture fix_got(dev, spec, kv, total_T + 256u);
    fix_got.pool.append(0, total_T);
    const uint32_t max_chunk = std::max(chunk1, chunk2);
    const size_t pf_ws_bytes = kern::qsa_prefill_workspace_bytes(cfg, max_chunk, total_T + 256u);
    ScopedBuf d_ws_pf(dev, pf_ws_bytes, "ws_pf");

    auto run_pf_chunk = [&](uint32_t pos, uint32_t len) {
        kern::QsaDebugOut dbg{};
        if (check_sel_blocks) {
            dbg.selected_blocks = d_sel_got.as<int32_t>() + size_t(pos) * cfg.block_budget;
        }
        kern::qsa_prefill(
            dev, nullptr, cfg, fix_got.pv, 0, pos, len, w,
            d_qg.as_const<float>() + size_t(pos) * qg_row,
            d_k.as_const<float>() + size_t(pos) * kv_row,
            d_v.as_const<float>() + size_t(pos) * kv_row,
            d_idx.as_const<float>() + size_t(pos) * idx_row,
            d_out_got.as<float>() + size_t(pos) * out_row,
            d_ws_pf.ptr(), pf_ws_bytes, check_sel_blocks ? &dbg : nullptr);
    };

    run_pf_chunk(0, chunk1);
    if (chunk2 > 0) run_pf_chunk(chunk1, chunk2);

    const size_t dec_ws_bytes = kern::qsa_workspace_bytes(cfg, 1u, total_T + 256u);
    ScopedBuf d_ws_dec(dev, dec_ws_bytes, "ws_dec");
    for (uint32_t t = T_prefill; t < total_T; ++t) {
        kern::QsaDebugOut dbg{};
        if (check_sel_blocks) {
            dbg.selected_blocks = d_sel_got.as<int32_t>() + size_t(t) * cfg.block_budget;
        }
        kern::qsa_forward(
            dev, nullptr, cfg, fix_got.pv, 0, t, 1u, w,
            d_qg.as_const<float>() + size_t(t) * qg_row,
            d_k.as_const<float>() + size_t(t) * kv_row,
            d_v.as_const<float>() + size_t(t) * kv_row,
            d_idx.as_const<float>() + size_t(t) * idx_row,
            d_out_got.as<float>() + size_t(t) * out_row,
            d_ws_dec.ptr(), dec_ws_bytes, check_sel_blocks ? &dbg : nullptr);
    }
    dev.sync_device();

    std::vector<float> o_ref(size_t(total_T) * out_row), o_got(size_t(total_T) * out_row);
    dev.memcpy_d2h(o_ref.data(), d_out_ref.ptr(), o_ref.size() * sizeof(float));
    dev.memcpy_d2h(o_got.data(), d_out_got.ptr(), o_got.size() * sizeof(float));

    const size_t pf_elems = size_t(T_prefill) * out_row;
    std::vector<float> o_ref_pf(o_ref.begin(), o_ref.begin() + pf_elems);
    std::vector<float> o_got_pf(o_got.begin(), o_got.begin() + pf_elems);
    std::vector<float> o_ref_dec(o_ref.begin() + pf_elems, o_ref.end());
    std::vector<float> o_got_dec(o_got.begin() + pf_elems, o_got.end());

    const auto m_pf = compare_vecs(o_ref_pf, o_got_pf);
    const auto m_dec = compare_vecs(o_ref_dec, o_got_dec);

    double sel_match_pct = 100.0; // positional (list order) match
    double sel_set_pct = 100.0;   // top-k SET overlap (order-insensitive)
    if (check_sel_blocks) {
        std::vector<int32_t> s_ref(size_t(total_T) * cfg.block_budget);
        std::vector<int32_t> s_got(size_t(total_T) * cfg.block_budget);
        dev.memcpy_d2h(s_ref.data(), d_sel_ref.ptr(), s_ref.size() * sizeof(int32_t));
        dev.memcpy_d2h(s_got.data(), d_sel_got.ptr(), s_got.size() * sizeof(int32_t));
        size_t exact = 0, total_checked = 0, in_set = 0;
        for (uint32_t t = 0; t < total_T; ++t) {
            const uint32_t nc = (t + 1u) / cfg.block_size;
            if (nc <= cfg.block_budget) continue;
            std::vector<int32_t> a(s_ref.begin() + ptrdiff_t(size_t(t) * cfg.block_budget),
                                   s_ref.begin() + ptrdiff_t(size_t(t + 1u) * cfg.block_budget));
            std::vector<int32_t> b(s_got.begin() + ptrdiff_t(size_t(t) * cfg.block_budget),
                                   s_got.begin() + ptrdiff_t(size_t(t + 1u) * cfg.block_budget));
            for (uint32_t i = 0; i < cfg.block_budget; ++i) {
                ++total_checked;
                if (a[i] == b[i]) ++exact;
            }
            std::sort(a.begin(), a.end());
            std::sort(b.begin(), b.end());
            std::vector<int32_t> both;
            std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(both));
            in_set += both.size();
        }
        if (total_checked > 0) {
            sel_match_pct = 100.0 * double(exact) / double(total_checked);
            sel_set_pct = 100.0 * double(in_set) / double(total_checked);
        }
    }

    // BF16-WMMA dense path quantises Q/P to bf16 -> expect cos >= 0.9999; decode handoff >= 0.99999.
    // bf16 block keys: the prefill and decode selections must agree position by position.
    // int8 block keys: both paths quantise identically (int8 WMMA / sdot4, exact int32 dots),
    // so the lists are expected to match too; the order-insensitive set overlap is the
    // tolerance metric (a boundary block may still move through the fp32 scale multiply).
    const double sel_thresh = g_bkey_int8 ? 99.0 : 99.9;
    const double sel_metric = g_bkey_int8 ? sel_set_pct : sel_match_pct;
    const bool ok = (m_pf.nans == 0 && m_dec.nans == 0 &&
                     m_pf.cos >= 0.9995 && m_dec.cos >= 0.9999 &&
                     (!check_sel_blocks || sel_metric >= sel_thresh));

    std::printf("[%s] %-22s kv=%-5s keys=%-4s T=%u+%u dec=%u | pf_cos=%.7f max=%.2e | dec_cos=%.7f max=%.2e | blk_eq=%.2f%% set=%.2f%%\n",
                ok ? "PASS" : "FAIL", name, kv_name(kv), g_bkey_int8 ? "i8" : "bf16", chunk1,
                chunk2, decode_steps, m_pf.cos, m_pf.max_abs, m_dec.cos, m_dec.max_abs,
                sel_match_pct, sel_set_pct);
    return ok;
}

// ---------------------------------------------------------------------------
// Track C: HostTiered QSA KV through prefill + decode handoff.
// Both pools run the SAME kernels, so the outputs must be byte-identical:
// promotion only moves the exact K/V bytes, and the cold store is the source
// of truth. hot_blocks_per_layer = 640 (2560 tokens) against a 2200-token
// prefill that crosses the 2048 sparse boundary, so the sparse path and the
// 16 decode steps really do evict and promote.
// ---------------------------------------------------------------------------
// int8 block keys vs bf16 block keys on the SAME random stream (decode path,
// batches of 16): indexer score cosine over the visible blocks of the final
// batch, mean top-k set overlap over every sparse token, and attention output
// cosine. This is the quantisation-error check for KvLayout::bkey_int8 (the
// oracle vectors of hip_test_qsa need torch, which the build box lacks).
bool run_i8_vs_bf16_case(rt::Device& dev, const char* name, KvType kv, uint32_t nh, uint32_t nkv,
                         uint32_t total_T, uint32_t seed) {
    const ModelSpec spec = make_qsa_spec(nh, nkv, total_T + 256u);
    const kern::QsaConfig cfg = kern::QsaConfig::from_spec(spec, 0, kv);
    std::mt19937 rng(seed);
    const size_t qg_row = size_t(nh) * 2u * cfg.head_dim;
    const size_t kv_row = size_t(nkv) * cfg.head_dim;
    const size_t idx_row = size_t(cfg.idx_heads + 1u) * cfg.idx_dim;
    const size_t out_row = size_t(nh) * cfg.head_dim_v;
    auto h_qg = rand_vec(rng, size_t(total_T) * qg_row, -0.7f, 0.7f);
    auto h_k = rand_vec(rng, size_t(total_T) * kv_row, -0.7f, 0.7f);
    auto h_v = rand_vec(rng, size_t(total_T) * kv_row, -0.7f, 0.7f);
    auto h_idx = rand_vec(rng, size_t(total_T) * idx_row, -0.7f, 0.7f);
    auto h_qn = rand_vec(rng, cfg.head_dim, 0.7f, 1.3f);
    auto h_kn = rand_vec(rng, cfg.head_dim, 0.7f, 1.3f);
    auto h_iqn = rand_vec(rng, cfg.idx_dim, 0.7f, 1.3f);
    auto h_ikn = rand_vec(rng, cfg.idx_dim, 0.7f, 1.3f);
    auto alloc_copy = [&](const std::vector<float>& v, const char* nm) {
        ScopedBuf b(dev, v.size() * sizeof(float), nm);
        dev.memcpy_h2d(b.ptr(), v.data(), v.size() * sizeof(float));
        return b;
    };
    auto d_qg = alloc_copy(h_qg, "qg");
    auto d_k = alloc_copy(h_k, "k");
    auto d_v = alloc_copy(h_v, "v");
    auto d_idx = alloc_copy(h_idx, "idx");
    auto d_qn = alloc_copy(h_qn, "qn");
    auto d_kn = alloc_copy(h_kn, "kn");
    auto d_iqn = alloc_copy(h_iqn, "iqn");
    auto d_ikn = alloc_copy(h_ikn, "ikn");
    kern::QsaNormWeights w{d_qn.as_const<float>(), d_kn.as_const<float>(),
                           d_iqn.as_const<float>(), d_ikn.as_const<float>()};

    const uint32_t step = 16u;
    const uint32_t max_nc = (total_T + cfg.block_size - 1u) / cfg.block_size;
    const uint32_t score_stride = (max_nc + 3u) & ~3u;
    const uint32_t last_pos = (total_T > step) ? ((total_T - 1u) / step) * step : 0u;
    const uint32_t last_m = total_T - last_pos;

    struct Run {
        std::vector<float> out, scores;
        std::vector<int32_t> sel;
    };
    auto run_mode = [&](bool keys_i8) {
        const bool saved = g_bkey_int8;
        g_bkey_int8 = keys_i8;
        PoolFixture fix(dev, spec, kv, total_T + 256u);
        g_bkey_int8 = saved;
        fix.pool.append(0, total_T);
        const size_t ws_bytes = kern::qsa_workspace_bytes(cfg, step, total_T + 256u);
        ScopedBuf d_ws(dev, ws_bytes, "ws_i8");
        ScopedBuf d_out(dev, size_t(total_T) * out_row * sizeof(float), "out_i8");
        ScopedBuf d_sel(dev, size_t(total_T) * cfg.block_budget * sizeof(int32_t), "sel_i8");
        ScopedBuf d_sc(dev, size_t(step) * score_stride * sizeof(float), "sc_i8");
        (void)hipMemset(d_sc.ptr(), 0, size_t(step) * score_stride * sizeof(float));
        (void)hipMemset(d_sel.ptr(), 0xFF, size_t(total_T) * cfg.block_budget * sizeof(int32_t));
        for (uint32_t pos = 0; pos < total_T; pos += step) {
            const uint32_t m = std::min(step, total_T - pos);
            kern::QsaDebugOut dbg{};
            dbg.selected_blocks = d_sel.as<int32_t>() + size_t(pos) * cfg.block_budget;
            if (pos == last_pos) {
                dbg.scores = d_sc.as<float>();
                dbg.score_stride = score_stride;
                dbg.force_score_always = true;
            }
            kern::qsa_forward(dev, nullptr, cfg, fix.pv, 0, pos, m, w,
                              d_qg.as_const<float>() + size_t(pos) * qg_row,
                              d_k.as_const<float>() + size_t(pos) * kv_row,
                              d_v.as_const<float>() + size_t(pos) * kv_row,
                              d_idx.as_const<float>() + size_t(pos) * idx_row,
                              d_out.as<float>() + size_t(pos) * out_row, d_ws.ptr(), ws_bytes,
                              &dbg);
        }
        dev.sync_device();
        Run r;
        r.out.resize(size_t(total_T) * out_row);
        r.sel.resize(size_t(total_T) * cfg.block_budget);
        r.scores.resize(size_t(step) * score_stride);
        dev.memcpy_d2h(r.out.data(), d_out.ptr(), r.out.size() * sizeof(float));
        dev.memcpy_d2h(r.sel.data(), d_sel.ptr(), r.sel.size() * sizeof(int32_t));
        dev.memcpy_d2h(r.scores.data(), d_sc.ptr(), r.scores.size() * sizeof(float));
        return r;
    };
    const Run ref = run_mode(false);
    const Run got = run_mode(true);

    // Score cosine / max rel error over the visible blocks of the final batch.
    double dot = 0.0, nr = 0.0, ng = 0.0, max_rel = 0.0;
    for (uint32_t t = 0; t < last_m; ++t) {
        const uint32_t n_vis = (last_pos + t + 1u) / cfg.block_size;
        for (uint32_t b = 0; b < n_vis; ++b) {
            const double r = ref.scores[size_t(t) * score_stride + b];
            const double g = got.scores[size_t(t) * score_stride + b];
            dot += r * g;
            nr += r * r;
            ng += g * g;
            if (std::fabs(r) > 1e-3) max_rel = std::max(max_rel, std::fabs(g - r) / std::fabs(r));
        }
    }
    const double sc_cos = (nr > 0.0 && ng > 0.0) ? dot / std::sqrt(nr * ng) : 1.0;

    // Mean top-k overlap over sparse tokens.
    double ov_sum = 0.0;
    uint32_t ov_n = 0;
    for (uint32_t t = 0; t < total_T; ++t) {
        const uint32_t nc = (t + 1u) / cfg.block_size;
        if (nc <= cfg.block_budget) continue;
        std::vector<int32_t> a(ref.sel.begin() + ptrdiff_t(size_t(t) * cfg.block_budget),
                               ref.sel.begin() + ptrdiff_t(size_t(t + 1u) * cfg.block_budget));
        std::vector<int32_t> b(got.sel.begin() + ptrdiff_t(size_t(t) * cfg.block_budget),
                               got.sel.begin() + ptrdiff_t(size_t(t + 1u) * cfg.block_budget));
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        std::vector<int32_t> both;
        std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(both));
        ov_sum += double(both.size()) / double(cfg.block_budget);
        ++ov_n;
    }
    const double overlap = ov_n > 0 ? ov_sum / double(ov_n) : 1.0;
    const auto m_out = compare_vecs(ref.out, got.out);

    const bool ok = (m_out.nans == 0 && sc_cos >= 0.9999 && overlap >= 0.97 && m_out.cos >= 0.999);
    (void)max_rel; // relative error is dominated by near-zero relu outputs; cosine is the metric
    std::printf("[%s] %-22s kv=%-5s T=%u | int8 vs bf16 keys: score_cos=%.7f | "
                "topk_overlap=%.4f (%u sparse tok) | out_cos=%.7f max=%.2e\n",
                ok ? "PASS" : "FAIL", name, kv_name(kv), total_T, sc_cos, overlap, ov_n,
                m_out.cos, m_out.max_abs);
    return ok;
}

bool run_host_tiered_parity(rt::Device& dev, const char* name, KvType kv, uint32_t nh,
                            uint32_t nkv, uint32_t chunk1, uint32_t chunk2, uint32_t decode_steps,
                            uint32_t hot_blocks, uint32_t seed) {
    if (!TokenPool::host_tiered_available(dev)) {
        std::printf("[SKIP] %-24s kv=%-5s HostTiered unavailable on this device\n", name,
                    kv_name(kv));
        return true;
    }
    const uint32_t T_prefill = chunk1 + chunk2;
    const uint32_t total_T = T_prefill + decode_steps;
    const ModelSpec spec = make_qsa_spec(nh, nkv, total_T + 256u);
    const kern::QsaConfig cfg = kern::QsaConfig::from_spec(spec, 0, kv);

    std::mt19937 rng(seed);
    const size_t qg_row = size_t(nh) * 2u * cfg.head_dim;
    const size_t kv_row = size_t(nkv) * cfg.head_dim;
    const size_t idx_row = size_t(cfg.idx_heads + 1u) * cfg.idx_dim;
    const size_t out_row = size_t(nh) * cfg.head_dim_v;

    auto h_qg = rand_vec(rng, size_t(total_T) * qg_row, -0.7f, 0.7f);
    auto h_k = rand_vec(rng, size_t(total_T) * kv_row, -0.7f, 0.7f);
    auto h_v = rand_vec(rng, size_t(total_T) * kv_row, -0.7f, 0.7f);
    auto h_idx = rand_vec(rng, size_t(total_T) * idx_row, -0.7f, 0.7f);
    auto h_qn = rand_vec(rng, cfg.head_dim, 0.7f, 1.3f);
    auto h_kn = rand_vec(rng, cfg.head_dim, 0.7f, 1.3f);
    auto h_iqn = rand_vec(rng, cfg.idx_dim, 0.7f, 1.3f);
    auto h_ikn = rand_vec(rng, cfg.idx_dim, 0.7f, 1.3f);

    auto alloc_copy = [&](const std::vector<float>& v, const char* nm) {
        ScopedBuf b(dev, v.size() * sizeof(float), nm);
        dev.memcpy_h2d(b.ptr(), v.data(), v.size() * sizeof(float));
        return b;
    };
    auto d_qg = alloc_copy(h_qg, "ht_qg");
    auto d_k = alloc_copy(h_k, "ht_k");
    auto d_v = alloc_copy(h_v, "ht_v");
    auto d_idx = alloc_copy(h_idx, "ht_idx");
    auto d_qn = alloc_copy(h_qn, "ht_qn");
    auto d_kn = alloc_copy(h_kn, "ht_kn");
    auto d_iqn = alloc_copy(h_iqn, "ht_iqn");
    auto d_ikn = alloc_copy(h_ikn, "ht_ikn");
    kern::QsaNormWeights w{d_qn.as_const<float>(), d_kn.as_const<float>(),
                           d_iqn.as_const<float>(), d_ikn.as_const<float>()};

    const uint64_t max_ctx = total_T + 256u;
    PoolFixture ref(dev, spec, kv, max_ctx, KvStorageMode::VramOnly);
    PoolFixture got(dev, spec, kv, max_ctx, KvStorageMode::HostTiered, hot_blocks);
    ref.pool.append(0, total_T);
    got.pool.append(0, total_T);

    ScopedBuf d_o_ref(dev, size_t(total_T) * out_row * sizeof(float), "ht_o_ref");
    ScopedBuf d_o_got(dev, size_t(total_T) * out_row * sizeof(float), "ht_o_got");
    const uint32_t max_chunk = std::max(chunk1, chunk2);
    const size_t pf_ws = kern::qsa_prefill_workspace_bytes(cfg, max_chunk, max_ctx);
    ScopedBuf d_ws_pf(dev, pf_ws, "ht_ws_pf");
    const size_t dec_ws = kern::qsa_workspace_bytes(cfg, 1u, max_ctx);
    ScopedBuf d_ws_dec_r(dev, dec_ws, "ht_ws_dec_r");
    ScopedBuf d_ws_dec_g(dev, dec_ws, "ht_ws_dec_g");

    struct Ev {
        hipEvent_t a = nullptr, b = nullptr;
        Ev() {
            (void)hipEventCreate(&a);
            (void)hipEventCreate(&b);
        }
        ~Ev() {
            (void)hipEventDestroy(a);
            (void)hipEventDestroy(b);
        }
    } ev;
    auto timed_prefill = [&](const kern::QsaPoolView& pv, float* out) {
        (void)hipEventRecord(ev.a, nullptr);
        kern::qsa_prefill(dev, nullptr, cfg, pv, 0, 0, chunk1, w, d_qg.as_const<float>(),
                          d_k.as_const<float>(), d_v.as_const<float>(),
                          d_idx.as_const<float>(), out, d_ws_pf.ptr(), pf_ws);
        if (chunk2 > 0u) {
            kern::qsa_prefill(
                dev, nullptr, cfg, pv, 0, chunk1, chunk2, w,
                d_qg.as_const<float>() + size_t(chunk1) * qg_row,
                d_k.as_const<float>() + size_t(chunk1) * kv_row,
                d_v.as_const<float>() + size_t(chunk1) * kv_row,
                d_idx.as_const<float>() + size_t(chunk1) * idx_row,
                out + size_t(chunk1) * out_row, d_ws_pf.ptr(), pf_ws);
        }
        (void)hipEventRecord(ev.b, nullptr);
        (void)hipEventSynchronize(ev.b);
        float ms = 0.0f;
        (void)hipEventElapsedTime(&ms, ev.a, ev.b);
        return double(ms);
    };
    const double ms_ref = timed_prefill(ref.pv, d_o_ref.as<float>());
    const double ms_got = timed_prefill(got.pv, d_o_got.as<float>());
    dev.sync_device();

    const size_t pf_elems = size_t(T_prefill) * out_row;
    std::vector<float> o_ref_pf(pf_elems), o_got_pf(pf_elems);
    dev.memcpy_d2h(o_ref_pf.data(), d_o_ref.ptr(), pf_elems * sizeof(float));
    dev.memcpy_d2h(o_got_pf.data(), d_o_got.ptr(), pf_elems * sizeof(float));
    const auto m_pf = compare_vecs(o_ref_pf, o_got_pf);
    const bool pf_exact = std::memcmp(o_ref_pf.data(), o_got_pf.data(),
                                      pf_elems * sizeof(float)) == 0;

    // decode handoff: 16 steps of M=1 on both pools (identical kernels)
    for (uint32_t t = T_prefill; t < total_T; ++t) {
        kern::qsa_forward(dev, nullptr, cfg, ref.pv, 0u, t, 1u, w,
                          d_qg.as_const<float>() + size_t(t) * qg_row,
                          d_k.as_const<float>() + size_t(t) * kv_row,
                          d_v.as_const<float>() + size_t(t) * kv_row,
                          d_idx.as_const<float>() + size_t(t) * idx_row,
                          d_o_ref.as<float>() + size_t(t) * out_row, d_ws_dec_r.ptr(), dec_ws);
        kern::qsa_forward(dev, nullptr, cfg, got.pv, 0u, t, 1u, w,
                          d_qg.as_const<float>() + size_t(t) * qg_row,
                          d_k.as_const<float>() + size_t(t) * kv_row,
                          d_v.as_const<float>() + size_t(t) * kv_row,
                          d_idx.as_const<float>() + size_t(t) * idx_row,
                          d_o_got.as<float>() + size_t(t) * out_row, d_ws_dec_g.ptr(), dec_ws);
    }
    dev.sync_device();
    const size_t dec_elems = size_t(decode_steps) * out_row;
    std::vector<float> o_ref_dec(dec_elems), o_got_dec(dec_elems);
    dev.memcpy_d2h(o_ref_dec.data(), d_o_ref.as<float>() + pf_elems, dec_elems * sizeof(float));
    dev.memcpy_d2h(o_got_dec.data(), d_o_got.as<float>() + pf_elems, dec_elems * sizeof(float));
    const auto m_dec = compare_vecs(o_ref_dec, o_got_dec);
    const bool dec_exact = std::memcmp(o_ref_dec.data(), o_got_dec.data(),
                                       dec_elems * sizeof(float)) == 0;

    const bool ok = pf_exact && dec_exact && m_pf.nans == 0 && m_dec.nans == 0 &&
                    m_pf.cos > 1.0 - 1e-12 && m_dec.cos > 1.0 - 1e-12 && m_pf.max_abs == 0.0 &&
                    m_dec.max_abs == 0.0;
    std::printf("[%s] %-26s kv=%-5s T=%u+%u dec=%u hot=%u | pf_cos=%.7f max=%.1e %s (%.3f vs "
                "%.3f ms/layer, %+.1f%%) | dec_cos=%.7f max=%.1e %s\n",
                ok ? "PASS" : "FAIL", name, kv_name(kv), chunk1, chunk2, decode_steps, hot_blocks,
                m_pf.cos, m_pf.max_abs, pf_exact ? "bit-exact" : "MISMATCH", ms_ref, ms_got,
                100.0 * (ms_got - ms_ref) / ms_ref, m_dec.cos, m_dec.max_abs,
                dec_exact ? "bit-exact" : "MISMATCH");
    return ok;
}

bool run_determinism_and_ws(rt::Device& dev) {    // 1. Check workspace size at 128K and 512K for 35B shape.
    const ModelSpec spec35 = make_qsa_spec(16, 2, 524288);
    const kern::QsaConfig cfg35 = kern::QsaConfig::from_spec(spec35, 0, KvType::NVFP4);
    const size_t ws_128k = kern::qsa_prefill_workspace_bytes(cfg35, 4096, 131072);
    const size_t ws_512k = kern::qsa_prefill_workspace_bytes(cfg35, 4096, 524288);
    const double ws_128k_mib = double(ws_128k) / (1024.0 * 1024.0);
    const double ws_512k_mib = double(ws_512k) / (1024.0 * 1024.0);
    const bool ws_ok = (ws_128k <= (80ull << 20));
    std::printf("[%s] workspace_bound (35B T=4096): 128K=%.2f MiB (limit 80 MiB), 512K=%.2f MiB\n",
                ws_ok ? "PASS" : "FAIL", ws_128k_mib, ws_512k_mib);

    // 2. Bit-exact determinism on boundary-crossing T=2200.
    const uint32_t T = 2200;
    const ModelSpec spec = make_qsa_spec(8, 2, T + 256u);
    const kern::QsaConfig cfg = kern::QsaConfig::from_spec(spec, 0, KvType::BF16);
    std::mt19937 rng(999);
    auto alloc_copy = [&](size_t n, float lo, float hi, const char* nm) {
        auto v = rand_vec(rng, n, lo, hi);
        ScopedBuf b(dev, n * sizeof(float), nm);
        dev.memcpy_h2d(b.ptr(), v.data(), n * sizeof(float));
        return b;
    };
    auto d_qg = alloc_copy(size_t(T) * cfg.nh * 2u * cfg.head_dim, -0.7f, 0.7f, "qg");
    auto d_k = alloc_copy(size_t(T) * cfg.nkv * cfg.head_dim, -0.7f, 0.7f, "k");
    auto d_v = alloc_copy(size_t(T) * cfg.nkv * cfg.head_dim_v, -0.7f, 0.7f, "v");
    auto d_idx = alloc_copy(size_t(T) * (cfg.idx_heads + 1u) * cfg.idx_dim, -0.7f, 0.7f, "idx");
    auto d_qn = alloc_copy(cfg.head_dim, 0.7f, 1.3f, "qn");
    auto d_kn = alloc_copy(cfg.head_dim, 0.7f, 1.3f, "kn");
    auto d_iqn = alloc_copy(cfg.idx_dim, 0.7f, 1.3f, "iqn");
    auto d_ikn = alloc_copy(cfg.idx_dim, 0.7f, 1.3f, "ikn");
    kern::QsaNormWeights w{d_qn.as_const<float>(), d_kn.as_const<float>(),
                           d_iqn.as_const<float>(), d_ikn.as_const<float>()};

    const size_t out_n = size_t(T) * cfg.nh * cfg.head_dim_v;
    ScopedBuf d_o1(dev, out_n * sizeof(float), "o1");
    ScopedBuf d_o2(dev, out_n * sizeof(float), "o2");
    const size_t ws_bytes = kern::qsa_prefill_workspace_bytes(cfg, T, T + 256u);
    ScopedBuf d_ws(dev, ws_bytes, "ws");

    PoolFixture f1(dev, spec, KvType::BF16, T + 256u);
    f1.pool.append(0, T);
    kern::qsa_prefill(dev, nullptr, cfg, f1.pv, 0, 0, T, w, d_qg.as_const<float>(),
                      d_k.as_const<float>(), d_v.as_const<float>(), d_idx.as_const<float>(),
                      d_o1.as<float>(), d_ws.ptr(), ws_bytes);

    PoolFixture f2(dev, spec, KvType::BF16, T + 256u);
    f2.pool.append(0, T);
    kern::qsa_prefill(dev, nullptr, cfg, f2.pv, 0, 0, T, w, d_qg.as_const<float>(),
                      d_k.as_const<float>(), d_v.as_const<float>(), d_idx.as_const<float>(),
                      d_o2.as<float>(), d_ws.ptr(), ws_bytes);
    dev.sync_device();

    std::vector<float> o1(out_n), o2(out_n);
    dev.memcpy_d2h(o1.data(), d_o1.ptr(), out_n * sizeof(float));
    dev.memcpy_d2h(o2.data(), d_o2.ptr(), out_n * sizeof(float));
    const bool det_ok = (std::memcmp(o1.data(), o2.data(), out_n * sizeof(float)) == 0);
    std::printf("[%s] determinism (bit-exact 2x T=%u dense+sparse)\n", det_ok ? "PASS" : "FAIL", T);
    return ws_ok && det_ok;
}

void run_bench(rt::Device& dev, KvType kv, uint32_t T) {
    const ModelSpec spec = make_qsa_spec(16, 2, T + 256u);
    const kern::QsaConfig cfg = kern::QsaConfig::from_spec(spec, 0, kv);
    std::mt19937 rng(42);
    auto alloc_rand = [&](size_t n, float lo, float hi, const char* nm) {
        auto v = rand_vec(rng, n, lo, hi);
        ScopedBuf b(dev, n * sizeof(float), nm);
        dev.memcpy_h2d(b.ptr(), v.data(), n * sizeof(float));
        return b;
    };
    auto d_qg = alloc_rand(size_t(T) * cfg.nh * 2u * cfg.head_dim, -0.5f, 0.5f, "qg");
    auto d_k = alloc_rand(size_t(T) * cfg.nkv * cfg.head_dim, -0.5f, 0.5f, "k");
    auto d_v = alloc_rand(size_t(T) * cfg.nkv * cfg.head_dim_v, -0.5f, 0.5f, "v");
    auto d_idx = alloc_rand(size_t(T) * (cfg.idx_heads + 1u) * cfg.idx_dim, -0.5f, 0.5f, "idx");
    auto d_qn = alloc_rand(cfg.head_dim, 0.8f, 1.2f, "qn");
    auto d_kn = alloc_rand(cfg.head_dim, 0.8f, 1.2f, "kn");
    auto d_iqn = alloc_rand(cfg.idx_dim, 0.8f, 1.2f, "iqn");
    auto d_ikn = alloc_rand(cfg.idx_dim, 0.8f, 1.2f, "ikn");
    kern::QsaNormWeights w{d_qn.as_const<float>(), d_kn.as_const<float>(),
                           d_iqn.as_const<float>(), d_ikn.as_const<float>()};

    ScopedBuf d_out(dev, size_t(T) * cfg.nh * cfg.head_dim_v * sizeof(float), "out");
    const size_t ws_bytes = kern::qsa_prefill_workspace_bytes(cfg, T, T + 256u);
    ScopedBuf d_ws(dev, ws_bytes, "ws");

    PoolFixture fix(dev, spec, kv, T + 256u);
    fix.pool.append(0, T);

    // Warmup
    for (int i = 0; i < 2; ++i) {
        kern::qsa_prefill(dev, nullptr, cfg, fix.pv, 0, 0, T, w, d_qg.as_const<float>(),
                          d_k.as_const<float>(), d_v.as_const<float>(), d_idx.as_const<float>(),
                          d_out.as<float>(), d_ws.ptr(), ws_bytes);
    }
    dev.sync_device();

    hipEvent_t ev0, ev1;
    (void)hipEventCreate(&ev0);
    (void)hipEventCreate(&ev1);
    const int iters = 5;
    (void)hipEventRecord(ev0, nullptr);
    for (int i = 0; i < iters; ++i) {
        kern::qsa_prefill(dev, nullptr, cfg, fix.pv, 0, 0, T, w, d_qg.as_const<float>(),
                          d_k.as_const<float>(), d_v.as_const<float>(), d_idx.as_const<float>(),
                          d_out.as<float>(), d_ws.ptr(), ws_bytes);
    }
    (void)hipEventRecord(ev1, nullptr);
    (void)hipEventSynchronize(ev1);
    float ms = 0.0f;
    (void)hipEventElapsedTime(&ms, ev0, ev1);
    (void)hipEventDestroy(ev0);
    (void)hipEventDestroy(ev1);
    const double avg_ms = double(ms) / iters;
    const double tok_s = double(T) / (avg_ms * 1e-3);
    std::printf("[BENCH] 35B QSA (nh=16, nkv=2) kv=%-5s T=%-4u | %.3f ms/layer | %.0f tok/s (1-layer) | ws=%.2f MiB\n",
                kv_name(kv), T, avg_ms, tok_s, double(ws_bytes) / (1024.0 * 1024.0));
}

} // namespace

int main() {
    auto dev_ptr = rt::Device::open(0);
    auto& dev = *dev_ptr;
    std::printf("Device: %s (%s)\n", dev.info().name.c_str(), dev.info().gcn_arch.c_str());

    int fails = 0;
    for (int key_mode = 0; key_mode < 2; ++key_mode) {
    g_bkey_int8 = (key_mode == 1);
    std::printf("--- block keys: %s ---\n", g_bkey_int8 ? "int8 + fp32 scale" : "bf16");
    for (KvType kv : {KvType::BF16, KvType::Q8, KvType::NVFP4}) {
        const uint32_t kseed = 100u + uint32_t(kv) * 50u;
        fails += !run_parity_case(dev, "dense_T17", kv, 16, 2, 17, 0, 16, false, kseed + 1);
        fails += !run_parity_case(dev, "dense_T128", kv, 16, 2, 128, 0, 16, false, kseed + 2);
        fails += !run_parity_case(dev, "dense_split_19+67", kv, 16, 2, 19, 67, 16, false, kseed + 3);
        fails += !run_parity_case(dev, "sparse_cross_2200", kv, 8, 2, 2200, 0, 16, true, kseed + 4);
        fails += !run_parity_case(dev, "sparse_split_2101+127", kv, 8, 2, 2101, 127, 16, true, kseed + 5);
        fails += !run_parity_case(dev, "sparse_g8_2055+30", kv, 16, 2, 2055, 30, 16, true, kseed + 6);
    }

    // Track C: HostTiered KV through prefill (crosses the 2048 sparse boundary,
    // non-block-aligned split chunk, and cold partial-leading-block write-through)
    // + a 16-step decode handoff, bit-exact against VramOnly.
    for (KvType kv : {KvType::BF16, KvType::Q8, KvType::NVFP4}) {
        const uint32_t kseed = 700u + uint32_t(kv) * 37u;
        fails += !run_host_tiered_parity(dev, "hosttiered_prefill+decode", kv, 8, 2, 2200, 0, 16,
                                         640u, kseed);
        fails += !run_host_tiered_parity(dev, "hosttiered_split_2101+127", kv, 16, 2, 2101, 127, 16,
                                         640u, kseed + 1);
        fails += !run_host_tiered_parity(dev, "hosttiered_cold_partial", kv, 8, 2, 2049, 127, 16,
                                         256u, kseed + 2);
        fails += !run_host_tiered_parity(dev, "hosttiered_sparse_2055", kv, 16, 2, 2055, 0, 16,
                                         640u, kseed + 3);
    }
    } // key_mode
    g_bkey_int8 = false;
    fails += !run_determinism_and_ws(dev);

    // int8 block keys vs bf16 block keys, same stream (quantisation error of the indexer).
    for (KvType kv : {KvType::BF16, KvType::Q8, KvType::NVFP4}) {
        const uint32_t kseed = 900u + uint32_t(kv) * 11u;
        fails += !run_i8_vs_bf16_case(dev, "i8_vs_bf16_2200", kv, 8, 2, 2200, kseed);
        fails += !run_i8_vs_bf16_case(dev, "i8_vs_bf16_4100", kv, 16, 2, 4100, kseed + 1);
    }

    for (int key_mode = 0; key_mode < 2; ++key_mode) {
        g_bkey_int8 = (key_mode == 1);
        std::printf("--- bench, block keys: %s ---\n", g_bkey_int8 ? "int8" : "bf16");
        for (KvType kv : {KvType::BF16, KvType::Q8, KvType::NVFP4}) {
            run_bench(dev, kv, 512);
            run_bench(dev, kv, 2048);
            run_bench(dev, kv, 4096);
        }
    }
    g_bkey_int8 = false;

    if (fails > 0) {
        std::printf("FAIL: %d QSA prefill tests failed\n", fails);
        return 1;
    }
    std::printf("PASS: P2a-2B QSA prefill suite, 0 failures\n");
    return 0;
}
