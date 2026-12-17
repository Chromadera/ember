// ember — GPU test & microbench for QSA core kernels (P1b-A2).
//
// GPU QSA test suite (requires generated QSA oracle vectors):
//   ./build/hip_test_qsa --vectors build/vectors
#include "ember/arena.h"
#include "ember/kernels_qsa.h"
#include "ember/kv_pool.h"
#include "ember/model_spec.h"
#include "ember/runtime.h"

#include "hip_test.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <iterator>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ember::ArenaConfig;
using ember::KvStorageMode;
using ember::KvType;
using ember::LayerKind;
using ember::ModelSpec;
using ember::SlotStates;
using ember::TokenPool;
using ember::VramArena;
using ember::kern::QsaConfig;
using ember::kern::QsaDebugOut;
using ember::kern::QsaNormWeights;
using ember::kern::QsaPoolView;
using ember::kern::QsaSlotSpan;
using ember::kern::QsaTokMeta;
using ember::rt::Device;
using ember::rt::DeviceBuffer;
using ember::rt::MemClass;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

void dev_memset(void* ptr, int val, size_t bytes) {
    if (bytes == 0) return;
    const hipError_t e = hipMemset(ptr, val, bytes);
    if (e != hipSuccess) {
        throw std::runtime_error(std::string("hipMemset failed: ") + hipGetErrorString(e));
    }
}

struct ScopedBuf {
    Device& dev;
    DeviceBuffer buf;
    ScopedBuf(Device& d, uint64_t bytes, const char* name, MemClass cls = MemClass::Workspace)
        : dev(d), buf(d.alloc(bytes, name, cls)) {}
    ~ScopedBuf() { dev.free(buf); }
    ScopedBuf(const ScopedBuf&) = delete;
    ScopedBuf& operator=(const ScopedBuf&) = delete;
    void* ptr() const { return buf.dev; }
    template <typename T>
    const T* as_const() const { return static_cast<const T*>(buf.dev); }
    template <typename T>
    T* as() const { return static_cast<T*>(buf.dev); }
};

ModelSpec make_qsa_spec(uint32_t nh, uint32_t nkv, uint32_t n_qsa_layers = 1,
                        uint32_t max_ctx = 65536) {
    ModelSpec s;
    s.arch = "qwen4exp";
    s.n_layers = n_qsa_layers;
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
    s.layers.assign(n_qsa_layers, LayerKind::Qsa);
    s.compress_ratios.assign(n_qsa_layers, 4u);
    s.qsa_q_dim = uint64_t(nh) * 256u * 2u;
    s.qsa_kv_dim = uint64_t(nkv) * 256u;
    s.qsa_v_dim = uint64_t(nkv) * 256u;
    return s;
}

struct VectorCase {
    uint32_t ctx = 0;
    uint32_t M = 0;
    uint32_t n_blk_max = 0;
    std::vector<float> qg;
    std::vector<float> scores;
    std::vector<int32_t> sel_blocks;
    std::vector<float> out;
};

struct VectorFile {
    uint32_t nh = 0;
    uint32_t nkv = 0;
    uint32_t hd = 0;
    uint32_t rope_dims = 0;
    uint32_t idx_h = 0;
    uint32_t idx_d = 0;
    uint32_t block_budget = 0;
    uint32_t max_total = 0;
    double rope_theta = 0.0;
    float rms_eps = 0.0f;
    std::vector<float> q_norm_w;
    std::vector<float> k_norm_w;
    std::vector<float> idx_q_norm_w;
    std::vector<float> idx_k_norm_w;
    std::vector<float> k_seq;
    std::vector<float> v_seq;
    std::vector<float> idx_seq;
    std::vector<VectorCase> cases;
};

template <typename T>
void read_exact(std::ifstream& in, T* dst, size_t count) {
    in.read(reinterpret_cast<char*>(dst), std::streamsize(count * sizeof(T)));
    if (!in) throw std::runtime_error("unexpected EOF reading vector file");
}

VectorFile load_vectors(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open vector file: " + p.string());
    char magic[4]{};
    in.read(magic, 4);
    if (std::memcmp(magic, "EQSA", 4) != 0) {
        throw std::runtime_error("bad magic in " + p.string());
    }
    uint32_t hdr[10]{};
    read_exact(in, hdr, 10);
    if (hdr[0] != 1u) throw std::runtime_error("bad version");

    VectorFile vf;
    vf.nh = hdr[1];
    vf.nkv = hdr[2];
    vf.hd = hdr[3];
    vf.rope_dims = hdr[4];
    vf.idx_h = hdr[5];
    vf.idx_d = hdr[6];
    vf.block_budget = hdr[7];
    vf.max_total = hdr[8];
    const uint32_t n_cases = hdr[9];
    read_exact(in, &vf.rope_theta, 1);
    read_exact(in, &vf.rms_eps, 1);

    vf.q_norm_w.resize(vf.hd);
    vf.k_norm_w.resize(vf.hd);
    vf.idx_q_norm_w.resize(vf.idx_d);
    vf.idx_k_norm_w.resize(vf.idx_d);
    vf.k_seq.resize(size_t(vf.max_total) * vf.nkv * vf.hd);
    vf.v_seq.resize(size_t(vf.max_total) * vf.nkv * vf.hd);
    vf.idx_seq.resize(size_t(vf.max_total) * (vf.idx_h + 1u) * vf.idx_d);

    read_exact(in, vf.q_norm_w.data(), vf.q_norm_w.size());
    read_exact(in, vf.k_norm_w.data(), vf.k_norm_w.size());
    read_exact(in, vf.idx_q_norm_w.data(), vf.idx_q_norm_w.size());
    read_exact(in, vf.idx_k_norm_w.data(), vf.idx_k_norm_w.size());
    read_exact(in, vf.k_seq.data(), vf.k_seq.size());
    read_exact(in, vf.v_seq.data(), vf.v_seq.size());
    read_exact(in, vf.idx_seq.data(), vf.idx_seq.size());

    vf.cases.resize(n_cases);
    for (uint32_t c = 0; c < n_cases; ++c) {
        uint32_t ch[3]{};
        read_exact(in, ch, 3);
        VectorCase& vc = vf.cases[c];
        vc.ctx = ch[0];
        vc.M = ch[1];
        vc.n_blk_max = ch[2];
        vc.qg.resize(size_t(vc.M) * vf.nh * 2u * vf.hd);
        vc.scores.resize(size_t(vc.M) * vc.n_blk_max);
        vc.sel_blocks.resize(size_t(vc.M) * vf.block_budget);
        vc.out.resize(size_t(vc.M) * vf.nh * vf.hd);
        read_exact(in, vc.qg.data(), vc.qg.size());
        read_exact(in, vc.scores.data(), vc.scores.size());
        read_exact(in, vc.sel_blocks.data(), vc.sel_blocks.size());
        read_exact(in, vc.out.data(), vc.out.size());
    }
    return vf;
}

struct ErrorMetrics {
    double max_abs = 0.0;
    double max_rel = 0.0;
    double rmse = 0.0;
    double cos_sim = 1.0;
};

ErrorMetrics compute_error(const std::vector<float>& got, const std::vector<float>& ref) {
    ErrorMetrics e;
    double ss_err = 0.0;
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double g = double(got[i]);
        const double r = double(ref[i]);
        const double d = std::fabs(g - r);
        e.max_abs = std::max(e.max_abs, d);
        if (std::fabs(r) > 1e-4) {
            e.max_rel = std::max(e.max_rel, d / std::fabs(r));
        }
        ss_err += d * d;
        dot += g * r;
        ng += g * g;
        nr += r * r;
    }
    e.rmse = std::sqrt(ss_err / double(ref.size()));
    e.cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / std::sqrt(ng * nr)) : 1.0;
    return e;
}

bool selection_sets_match(const std::vector<float>& scores, uint32_t stride,
                          const std::vector<int32_t>& gpu_sel,
                          const std::vector<int32_t>& ref_sel, uint32_t M, uint32_t ctx,
                          uint32_t block_size, uint32_t block_budget) {
    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t n_comp = (ctx + m + 1u) / block_size;
        std::vector<int32_t> g_set, r_set;
        for (uint32_t i = 0; i < block_budget; ++i) {
            const int32_t gb = gpu_sel[size_t(m) * block_budget + i];
            const int32_t rb = ref_sel[size_t(m) * block_budget + i];
            if (gb >= 0) g_set.push_back(gb);
            if (rb >= 0) r_set.push_back(rb);
        }
        std::sort(g_set.begin(), g_set.end());
        std::sort(r_set.begin(), r_set.end());
        if (n_comp <= block_budget) {
            if (g_set.size() != n_comp || g_set != r_set) return false;
            continue;
        }
        if (g_set.size() != block_budget || r_set.size() != block_budget) return false;
        if (g_set == r_set) continue;

        std::vector<float> sorted_sc(scores.begin() + ptrdiff_t(size_t(m) * stride),
                                     scores.begin() + ptrdiff_t(size_t(m) * stride + n_comp));
        std::sort(sorted_sc.begin(), sorted_sc.end(), std::greater<float>());
        const float boundary_val = sorted_sc[block_budget - 1u];

        for (int32_t b : g_set) {
            if (!std::binary_search(r_set.begin(), r_set.end(), b)) {
                if (std::fabs(scores[size_t(m) * stride + size_t(b)] - boundary_val) > 1e-5f) {
                    return false;
                }
            }
        }
    }
    return true;
}

void feed_prefix(Device& dev, const QsaConfig& cfg, TokenPool& pool, const VramArena& arena,
                 SlotStates& states, uint32_t slot, const QsaNormWeights& w, const VectorFile& vf,
                 uint32_t ctx, void* ws_dev, size_t ws_bytes) {
    const uint32_t chunk = 64;
    const size_t qg_stride = size_t(vf.nh) * 2u * vf.hd;
    const size_t k_stride = size_t(vf.nkv) * vf.hd;
    const size_t v_stride = size_t(vf.nkv) * vf.hd;
    const size_t idx_stride = size_t(vf.idx_h + 1u) * vf.idx_d;
    const size_t out_stride = size_t(vf.nh) * vf.hd;

    std::vector<float> zero_qg(size_t(chunk) * qg_stride, 0.0f);
    ScopedBuf d_qg(dev, zero_qg.size() * 4, "pfx_qg");
    ScopedBuf d_k(dev, size_t(chunk) * k_stride * 4, "pfx_k");
    ScopedBuf d_v(dev, size_t(chunk) * v_stride * 4, "pfx_v");
    ScopedBuf d_idx(dev, size_t(chunk) * idx_stride * 4, "pfx_idx");
    ScopedBuf d_out(dev, size_t(chunk) * out_stride * 4, "pfx_out");
    dev.memcpy_h2d(d_qg.ptr(), zero_qg.data(), zero_qg.size() * 4);

    const QsaPoolView pv = ember::kern::make_qsa_pool_view(pool, arena, states);

    for (uint32_t pos = 0; pos < ctx; pos += chunk) {
        const uint32_t m = std::min(chunk, ctx - pos);
        if (!pool.append(slot, m)) throw std::runtime_error("prefix pool.append failed");
        dev.memcpy_h2d(d_k.ptr(), vf.k_seq.data() + size_t(pos) * k_stride, size_t(m) * k_stride * 4);
        dev.memcpy_h2d(d_v.ptr(), vf.v_seq.data() + size_t(pos) * v_stride, size_t(m) * v_stride * 4);
        dev.memcpy_h2d(d_idx.ptr(), vf.idx_seq.data() + size_t(pos) * idx_stride,
                       size_t(m) * idx_stride * 4);
        ember::kern::qsa_forward(dev, nullptr, cfg, pv, slot, pos, m, w, d_qg.as_const<float>(),
                                 d_k.as_const<float>(), d_v.as_const<float>(),
                                 d_idx.as_const<float>(), d_out.as<float>(), ws_dev, ws_bytes);
    }
    dev.sync_device();
}

// Mean fraction of the reference top-k set recovered by `got` over the tokens that
// actually select (n_vis > budget). Used for the int8 block-key pass, where scores
// carry ~0.5% quantisation noise and the boundary of the set may legitimately move.
double selection_overlap(const std::vector<int32_t>& got, const std::vector<int32_t>& ref,
                         uint32_t M, uint32_t ctx, uint32_t block_size, uint32_t budget) {
    double sum = 0.0;
    uint32_t n_tok = 0;
    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t n_vis = (ctx + m + 1u) / block_size;
        if (n_vis <= budget) continue;
        std::vector<int32_t> a(got.begin() + ptrdiff_t(size_t(m) * budget),
                               got.begin() + ptrdiff_t(size_t(m + 1u) * budget));
        std::vector<int32_t> r(ref.begin() + ptrdiff_t(size_t(m) * budget),
                               ref.begin() + ptrdiff_t(size_t(m + 1u) * budget));
        std::sort(a.begin(), a.end());
        std::sort(r.begin(), r.end());
        std::vector<int32_t> both;
        std::set_intersection(a.begin(), a.end(), r.begin(), r.end(), std::back_inserter(both));
        sum += double(both.size()) / double(budget);
        ++n_tok;
    }
    return n_tok > 0 ? sum / double(n_tok) : 1.0;
}

void run_shape_parity(Device& dev, const std::filesystem::path& vec_path, const char* shape_name) {
    const VectorFile vf = load_vectors(vec_path);
    std::printf("\n=== Parity: %s (nh=%u, nkv=%u) ===\n", shape_name, vf.nh, vf.nkv);

    ScopedBuf d_qn(dev, vf.q_norm_w.size() * 4, "qn", MemClass::Weights);
    ScopedBuf d_kn(dev, vf.k_norm_w.size() * 4, "kn", MemClass::Weights);
    ScopedBuf d_iqn(dev, vf.idx_q_norm_w.size() * 4, "iqn", MemClass::Weights);
    ScopedBuf d_ikn(dev, vf.idx_k_norm_w.size() * 4, "ikn", MemClass::Weights);
    dev.memcpy_h2d(d_qn.ptr(), vf.q_norm_w.data(), vf.q_norm_w.size() * 4);
    dev.memcpy_h2d(d_kn.ptr(), vf.k_norm_w.data(), vf.k_norm_w.size() * 4);
    dev.memcpy_h2d(d_iqn.ptr(), vf.idx_q_norm_w.data(), vf.idx_q_norm_w.size() * 4);
    dev.memcpy_h2d(d_ikn.ptr(), vf.idx_k_norm_w.data(), vf.idx_k_norm_w.size() * 4);
    QsaNormWeights weights{
        d_qn.as_const<float>(),
        d_kn.as_const<float>(),
        d_iqn.as_const<float>(),
        d_ikn.as_const<float>(),
    };

    const ModelSpec spec = make_qsa_spec(vf.nh, vf.nkv, 1u, 16384u);
    const KvType kv_types[] = {KvType::BF16, KvType::Q8, KvType::NVFP4};
    std::vector<std::vector<float>> bf16_outs(vf.cases.size());

    // Pass 0: bf16 block keys (bit-exact oracle parity). Pass 1: int8 + fp32-scale
    // block keys (KvLayout::bkey_int8): quantisation-tolerant parity + determinism.
    for (int key_mode = 0; key_mode < 2; ++key_mode) {
    const bool keys_i8 = (key_mode == 1);
    std::printf("--- block keys: %s ---\n", keys_i8 ? "int8 + scale" : "bf16");
    for (KvType kvt : kv_types) {
        const QsaConfig cfg = QsaConfig::from_spec(spec, 0u, kvt);
        ArenaConfig ac;
        ac.granule_bytes = 2ull << 20;
        ac.n_granules = 128; // 256 MiB
        VramArena arena(dev, ac, "parity_arena");

        TokenPool::Config pc;
        pc.kv = kvt;
        pc.n_slots = 1;
        pc.max_ctx_tokens = 8192;
        pc.bkey_int8 = keys_i8;
        TokenPool pool(dev, arena, spec, pc);
        SlotStates states(dev, spec, 1, "parity_states");

        const size_t ws_bytes = ember::kern::qsa_workspace_bytes(cfg, 64u, 8192u);
        ScopedBuf d_ws(dev, ws_bytes, "qsa_ws");

        for (size_t ci = 0; ci < vf.cases.size(); ++ci) {
            const VectorCase& vc = vf.cases[ci];
            pool.free_slot(0);
            dev_memset(states.buffer().dev, 0, states.buffer().bytes);

            feed_prefix(dev, cfg, pool, arena, states, 0, weights, vf, vc.ctx, d_ws.ptr(),
                        ws_bytes);

            const size_t k_stride = size_t(vf.nkv) * vf.hd;
            const size_t v_stride = size_t(vf.nkv) * vf.hd;
            const size_t idx_stride = size_t(vf.idx_h + 1u) * vf.idx_d;

            if (!pool.append(0, vc.M)) throw std::runtime_error("query pool.append failed");
            ScopedBuf d_qg(dev, vc.qg.size() * 4, "q_qg");
            ScopedBuf d_k(dev, size_t(vc.M) * k_stride * 4, "q_k");
            ScopedBuf d_v(dev, size_t(vc.M) * v_stride * 4, "q_v");
            ScopedBuf d_idx(dev, size_t(vc.M) * idx_stride * 4, "q_idx");
            ScopedBuf d_out(dev, vc.out.size() * 4, "q_out");
            ScopedBuf d_sc(dev, vc.scores.size() * 4, "q_sc");
            ScopedBuf d_sel(dev, vc.sel_blocks.size() * 4, "q_sel");

            dev.memcpy_h2d(d_qg.ptr(), vc.qg.data(), vc.qg.size() * 4);
            dev.memcpy_h2d(d_k.ptr(), vf.k_seq.data() + size_t(vc.ctx) * k_stride,
                           size_t(vc.M) * k_stride * 4);
            dev.memcpy_h2d(d_v.ptr(), vf.v_seq.data() + size_t(vc.ctx) * v_stride,
                           size_t(vc.M) * v_stride * 4);
            dev.memcpy_h2d(d_idx.ptr(), vf.idx_seq.data() + size_t(vc.ctx) * idx_stride,
                           size_t(vc.M) * idx_stride * 4);

            QsaDebugOut dbg;
            dbg.scores = d_sc.as<float>();
            dbg.score_stride = vc.n_blk_max;
            dbg.selected_blocks = d_sel.as<int32_t>();
            dbg.force_score_always = true;

            dev_memset(d_sc.ptr(), 0, vc.scores.size() * 4);

            const QsaPoolView pv = ember::kern::make_qsa_pool_view(pool, arena, states);
            const size_t open_bytes = states.layout().open_keys_bytes;
            ScopedBuf d_ok_snap(dev, open_bytes, "det_snap");
            ember::kern::qsa_snapshot_open_keys(dev, nullptr, pv, 0, d_ok_snap.ptr());

            ember::kern::qsa_forward(dev, nullptr, cfg, pv, 0, vc.ctx, vc.M, weights,
                                     d_qg.as_const<float>(), d_k.as_const<float>(),
                                     d_v.as_const<float>(), d_idx.as_const<float>(),
                                     d_out.as<float>(), d_ws.ptr(), ws_bytes, &dbg);
            dev.sync_device();

            std::vector<float> got_out(vc.out.size());
            std::vector<float> got_sc(vc.scores.size());
            std::vector<int32_t> got_sel(vc.sel_blocks.size());
            dev.memcpy_d2h(got_out.data(), d_out.ptr(), got_out.size() * 4);
            dev.memcpy_d2h(got_sc.data(), d_sc.ptr(), got_sc.size() * 4);
            dev.memcpy_d2h(got_sel.data(), d_sel.ptr(), got_sel.size() * 4);

            auto restore_open = [&]() {
                if (hipMemcpy(states.section_ptr(0, states.layout().open_keys_off),
                              d_ok_snap.ptr(), open_bytes, hipMemcpyDeviceToDevice) != hipSuccess) {
                    throw std::runtime_error("hipMemcpy restore_open failed");
                }
            };

            if (kvt == KvType::BF16) {
                bf16_outs[ci] = got_out;
                ErrorMetrics e_sc;
                double sc_ss = 0.0, sc_dot = 0.0, sc_ng = 0.0, sc_nr = 0.0;
                size_t sc_cnt = 0;
                for (uint32_t m = 0; m < vc.M; ++m) {
                    const uint32_t n_vis = (vc.ctx + m + 1u) / 4u;
                    for (uint32_t b = 0; b < n_vis; ++b) {
                        const double g = double(got_sc[size_t(m) * vc.n_blk_max + b]);
                        const double r = double(vc.scores[size_t(m) * vc.n_blk_max + b]);
                        const double d = std::fabs(g - r);
                        e_sc.max_abs = std::max(e_sc.max_abs, d);
                        if (std::fabs(r) > 1e-4) e_sc.max_rel = std::max(e_sc.max_rel, d / std::fabs(r));
                        sc_ss += d * d;
                        sc_dot += g * r;
                        sc_ng += g * g;
                        sc_nr += r * r;
                        ++sc_cnt;
                    }
                }
                e_sc.rmse = sc_cnt > 0 ? std::sqrt(sc_ss / double(sc_cnt)) : 0.0;
                e_sc.cos_sim = (sc_ng > 0.0 && sc_nr > 0.0) ? (sc_dot / std::sqrt(sc_ng * sc_nr)) : 1.0;
                const ErrorMetrics e_out = compute_error(got_out, vc.out);
                if (!keys_i8) {
                    const bool sel_ok = selection_sets_match(got_sc, vc.n_blk_max, got_sel,
                                                             vc.sel_blocks, vc.M, vc.ctx, 4u,
                                                             vf.block_budget);
                    std::printf("  %-11s ctx=%4u M=%2u | idx_max=%.2e rmse=%.2e cos=%.7f | out_max=%.2e rmse=%.2e cos=%.7f | sel=%s\n",
                                ember::kv_type_name(kvt), vc.ctx, vc.M, e_sc.max_abs, e_sc.rmse,
                                e_sc.cos_sim, e_out.max_abs, e_out.rmse, e_out.cos_sim,
                                sel_ok ? "OK" : "MISMATCH");
                    check(e_sc.max_abs < 1e-2 && e_sc.rmse < 5e-4 && e_sc.cos_sim > 0.99999,
                          "indexer score parity vs ref");
                    check(sel_ok, "indexer selection set == ref (mod ties)");
                    check(e_out.max_abs < 2e-3 && e_out.cos_sim > 0.99999, "bf16 qsa_out vs ref");
                } else {
                    // int8 keys: scores carry per-block absmax quantisation noise (|e| ~ 0.4%
                    // of the key magnitude), so compare by cosine + top-k set overlap and
                    // require the attention output to stay close to the bf16-key reference.
                    const double overlap = selection_overlap(got_sel, vc.sel_blocks, vc.M, vc.ctx,
                                                             4u, vf.block_budget);
                    std::printf("  %-11s ctx=%4u M=%2u | idx_max=%.2e rmse=%.2e cos=%.7f | out_max=%.2e rmse=%.2e cos=%.7f | sel_overlap=%.4f\n",
                                ember::kv_type_name(kvt), vc.ctx, vc.M, e_sc.max_abs, e_sc.rmse,
                                e_sc.cos_sim, e_out.max_abs, e_out.rmse, e_out.cos_sim, overlap);
                    check(e_sc.cos_sim > 0.9999, "int8 indexer score cosine vs ref");
                    check(overlap >= 0.97, "int8 indexer selection overlap >= 97%");
                    check(e_out.cos_sim > 0.999, "int8-key qsa_out cosine vs ref");
                }

                // 3-run determinism check (restoring pre-step open_keys snapshot before repeats)
                std::vector<float> out_r2(got_out.size()), out_r3(got_out.size());
                std::vector<int32_t> sel_r2(got_sel.size()), sel_r3(got_sel.size());
                restore_open();
                ember::kern::qsa_forward(dev, nullptr, cfg, pv, 0, vc.ctx, vc.M, weights,
                                         d_qg.as_const<float>(), d_k.as_const<float>(),
                                         d_v.as_const<float>(), d_idx.as_const<float>(),
                                         d_out.as<float>(), d_ws.ptr(), ws_bytes, &dbg);
                dev.sync_device();
                dev.memcpy_d2h(out_r2.data(), d_out.ptr(), out_r2.size() * 4);
                dev.memcpy_d2h(sel_r2.data(), d_sel.ptr(), sel_r2.size() * 4);

                restore_open();
                ember::kern::qsa_forward(dev, nullptr, cfg, pv, 0, vc.ctx, vc.M, weights,
                                         d_qg.as_const<float>(), d_k.as_const<float>(),
                                         d_v.as_const<float>(), d_idx.as_const<float>(),
                                         d_out.as<float>(), d_ws.ptr(), ws_bytes, &dbg);
                dev.sync_device();
                dev.memcpy_d2h(out_r3.data(), d_out.ptr(), out_r3.size() * 4);
                dev.memcpy_d2h(sel_r3.data(), d_sel.ptr(), sel_r3.size() * 4);
                check(hip_test::bits_equal(got_out.data(), out_r2.data(), got_out.size() * 4) &&
                          hip_test::bits_equal(got_out.data(), out_r3.data(), got_out.size() * 4) &&
                          hip_test::bits_equal(got_sel.data(), sel_r2.data(), got_sel.size() * 4) &&
                          hip_test::bits_equal(got_sel.data(), sel_r3.data(), got_sel.size() * 4),
                      "3-run determinism (bf16)");
            } else {
                const ErrorMetrics e_bf16 = compute_error(got_out, bf16_outs[ci]);
                const ErrorMetrics e_ref = compute_error(got_out, vc.out);
                std::printf("  %-11s ctx=%4u M=%2u | vs_bf16 max=%.2e rmse=%.2e cos=%.6f | vs_ref cos=%.6f\n",
                            ember::kv_type_name(kvt), vc.ctx, vc.M, e_bf16.max_abs, e_bf16.rmse,
                            e_bf16.cos_sim, e_ref.cos_sim);
                if (kvt == KvType::Q8) {
                    check(e_bf16.rmse < 5e-3 && e_bf16.cos_sim > 0.9995, "q8 vs bf16 tolerance");
                } else {
                    check(e_bf16.rmse < 6e-2 && e_bf16.cos_sim > 0.95, "nvfp4 vs bf16 tolerance");
                }

                std::vector<float> out_r2(got_out.size()), out_r3(got_out.size());
                restore_open();
                ember::kern::qsa_forward(dev, nullptr, cfg, pv, 0, vc.ctx, vc.M, weights,
                                         d_qg.as_const<float>(), d_k.as_const<float>(),
                                         d_v.as_const<float>(), d_idx.as_const<float>(),
                                         d_out.as<float>(), d_ws.ptr(), ws_bytes, &dbg);
                dev.sync_device();
                dev.memcpy_d2h(out_r2.data(), d_out.ptr(), out_r2.size() * 4);
                restore_open();
                ember::kern::qsa_forward(dev, nullptr, cfg, pv, 0, vc.ctx, vc.M, weights,
                                         d_qg.as_const<float>(), d_k.as_const<float>(),
                                         d_v.as_const<float>(), d_idx.as_const<float>(),
                                         d_out.as<float>(), d_ws.ptr(), ws_bytes, &dbg);
                dev.sync_device();
                dev.memcpy_d2h(out_r3.data(), d_out.ptr(), out_r3.size() * 4);
                check(hip_test::bits_equal(got_out.data(), out_r2.data(), got_out.size() * 4) &&
                          hip_test::bits_equal(got_out.data(), out_r3.data(), got_out.size() * 4),
                      "3-run determinism (quant KV)");
            }
        }
    }
    } // key_mode
}

void test_radix_tie_breaking(Device& dev) {
    std::printf("\n=== Radix Select Tie-Breaking (lowest index) ===\n");
    constexpr uint32_t M = 3;
    constexpr uint32_t N = 6000;
    constexpr uint32_t K = 512;

    std::vector<float> scores(size_t(M) * N, 0.0f);

    // Row 0: all 0.0f -> {0..511}
    // Row 1: 400 elements > 1.5f, 300 elements == 1.5f -> lowest 112 of == 1.5f
    std::vector<int32_t> expected_r1;
    std::fill(scores.begin() + N, scores.begin() + 2 * N, 0.25f);
    for (uint32_t i = 0; i < 400; ++i) {
        const uint32_t idx = i * 14u + 5u;
        scores[N + idx] = 2.0f + float(i) * 0.001f;
        expected_r1.push_back(int32_t(idx));
    }
    uint32_t tie_cnt = 0;
    for (uint32_t i = 0; i < N && tie_cnt < 300; ++i) {
        if (scores[N + i] < 1.0f) {
            scores[N + i] = 1.5f;
            if (tie_cnt < (K - 400u)) expected_r1.push_back(int32_t(i));
            ++tie_cnt;
        }
    }
    std::sort(expected_r1.begin(), expected_r1.end());

    // Row 2: near-ties differing only in lowest 10 bits (exact 3rd pass test)
    std::vector<int32_t> expected_r2;
    for (uint32_t i = 0; i < N; ++i) {
        const uint32_t bits = 0x3F800000u + (i % 50u);
        float v;
        std::memcpy(&v, &bits, 4);
        scores[2 * N + i] = v;
    }
    for (uint32_t rem = 49; rem >= 46; --rem) {
        for (uint32_t i = rem; i < N; i += 50u) expected_r2.push_back(int32_t(i));
    }
    for (uint32_t i = 45, c = 0; i < N && c < 32u; i += 50u, ++c) {
        expected_r2.push_back(int32_t(i));
    }
    std::sort(expected_r2.begin(), expected_r2.end());

    std::vector<uint32_t> n_comp(M, N);
    ScopedBuf d_sc(dev, scores.size() * 4, "tie_sc");
    ScopedBuf d_nc(dev, M * 4, "tie_nc");
    ScopedBuf d_out(dev, size_t(M) * K * 4, "tie_out");
    dev.memcpy_h2d(d_sc.ptr(), scores.data(), scores.size() * 4);
    dev.memcpy_h2d(d_nc.ptr(), n_comp.data(), M * 4);

    ember::kern::qsa_indexer_radix_select(dev, nullptr, d_sc.as_const<float>(), M, N,
                                          d_nc.as_const<uint32_t>(), K, d_out.as<int32_t>());
    dev.sync_device();

    std::vector<int32_t> got(size_t(M) * K);
    dev.memcpy_d2h(got.data(), d_out.ptr(), got.size() * 4);

    std::vector<int32_t> exp_r0(K);
    std::iota(exp_r0.begin(), exp_r0.end(), 0);
    std::vector<int32_t> got_r0(got.begin(), got.begin() + K);
    std::vector<int32_t> got_r1(got.begin() + K, got.begin() + 2 * K);
    std::vector<int32_t> got_r2(got.begin() + 2 * K, got.begin() + 3 * K);

    check(got_r0 == exp_r0, "radix tie-break all-zero -> [0..511]");
    check(got_r1 == expected_r1, "radix tie-break positive boundary -> lowest indices");
    check(got_r2 == expected_r2, "radix 3rd-pass low-10-bit exact boundary + lowest indices");
    std::printf("  tie-break checks complete (all-zero, positive boundary, 10-bit boundary)\n");
}

void test_multislot_and_rollback(Device& dev, const std::filesystem::path& vec_path) {
    std::printf("\n=== Multi-Slot Parallel & MTP Rollback (bit-exact) ===\n");
    const VectorFile vf = load_vectors(vec_path);
    const ModelSpec spec = make_qsa_spec(vf.nh, vf.nkv, 1u, 16384u);
    const QsaConfig cfg = QsaConfig::from_spec(spec, 0u, KvType::BF16);

    ScopedBuf d_qn(dev, vf.q_norm_w.size() * 4, "ms_qn", MemClass::Weights);
    ScopedBuf d_kn(dev, vf.k_norm_w.size() * 4, "ms_kn", MemClass::Weights);
    ScopedBuf d_iqn(dev, vf.idx_q_norm_w.size() * 4, "ms_iqn", MemClass::Weights);
    ScopedBuf d_ikn(dev, vf.idx_k_norm_w.size() * 4, "ms_ikn", MemClass::Weights);
    dev.memcpy_h2d(d_qn.ptr(), vf.q_norm_w.data(), vf.q_norm_w.size() * 4);
    dev.memcpy_h2d(d_kn.ptr(), vf.k_norm_w.data(), vf.k_norm_w.size() * 4);
    dev.memcpy_h2d(d_iqn.ptr(), vf.idx_q_norm_w.data(), vf.idx_q_norm_w.size() * 4);
    dev.memcpy_h2d(d_ikn.ptr(), vf.idx_k_norm_w.data(), vf.idx_k_norm_w.size() * 4);
    QsaNormWeights weights{
        d_qn.as_const<float>(),
        d_kn.as_const<float>(),
        d_iqn.as_const<float>(),
        d_ikn.as_const<float>(),
    };

    ArenaConfig ac;
    ac.granule_bytes = 2ull << 20;
    ac.n_granules = 256;
    VramArena arena(dev, ac, "ms_arena");
    TokenPool::Config pc{KvType::BF16, 4, 16384, "ms_pool"};
    TokenPool pool(dev, arena, spec, pc);
    SlotStates states(dev, spec, 4, "ms_states");
    dev_memset(states.buffer().dev, 0, states.buffer().bytes);

    const size_t ws_bytes = ember::kern::qsa_workspace_bytes(cfg, 64u, 8192u);
    ScopedBuf d_ws(dev, ws_bytes, "ms_ws");
    const QsaPoolView pv = ember::kern::make_qsa_pool_view(pool, arena, states);

    feed_prefix(dev, cfg, pool, arena, states, 0, weights, vf, 1022, d_ws.ptr(), ws_bytes);
    feed_prefix(dev, cfg, pool, arena, states, 1, weights, vf, 2500, d_ws.ptr(), ws_bytes);
    feed_prefix(dev, cfg, pool, arena, states, 2, weights, vf, 500, d_ws.ptr(), ws_bytes);

    const size_t qg_stride = size_t(vf.nh) * 2u * vf.hd;
    const size_t k_stride = size_t(vf.nkv) * vf.hd;
    const size_t v_stride = size_t(vf.nkv) * vf.hd;
    const size_t idx_stride = size_t(vf.idx_h + 1u) * vf.idx_d;
    const size_t out_stride = size_t(vf.nh) * vf.hd;

    hip_test::Rng rng(0xABCD1234ull);
    std::vector<float> ms_qg = hip_test::rand_vec(rng, 9u * qg_stride, -0.5f, 0.5f);
    std::vector<float> ms_k(9u * k_stride), ms_v(9u * v_stride), ms_idx(9u * idx_stride);
    auto copy_slice = [&](uint32_t dst_off, uint32_t src_pos, uint32_t len) {
        std::memcpy(ms_k.data() + size_t(dst_off) * k_stride,
                    vf.k_seq.data() + size_t(src_pos) * k_stride, size_t(len) * k_stride * 4);
        std::memcpy(ms_v.data() + size_t(dst_off) * v_stride,
                    vf.v_seq.data() + size_t(src_pos) * v_stride, size_t(len) * v_stride * 4);
        std::memcpy(ms_idx.data() + size_t(dst_off) * idx_stride,
                    vf.idx_seq.data() + size_t(src_pos) * idx_stride,
                    size_t(len) * idx_stride * 4);
    };
    copy_slice(0, 1022, 3);
    copy_slice(3, 2500, 2);
    copy_slice(5, 500, 4);

    std::vector<float> ref_ms_out(9u * out_stride);
    {
        ScopedBuf dq(dev, 4 * qg_stride * 4, "r_qg");
        ScopedBuf dk(dev, 4 * k_stride * 4, "r_k");
        ScopedBuf dv(dev, 4 * v_stride * 4, "r_v");
        ScopedBuf di(dev, 4 * idx_stride * 4, "r_i");
        ScopedBuf do_(dev, 4 * out_stride * 4, "r_o");
        auto run_solo = [&](uint32_t ctx, uint32_t off, uint32_t len) {
            pool.free_slot(3);
            dev_memset(states.slot_ptr(3), 0, states.slot_bytes());
            feed_prefix(dev, cfg, pool, arena, states, 3, weights, vf, ctx, d_ws.ptr(), ws_bytes);
            pool.append(3, len);
            dev.memcpy_h2d(dq.ptr(), ms_qg.data() + off * qg_stride, len * qg_stride * 4);
            dev.memcpy_h2d(dk.ptr(), ms_k.data() + off * k_stride, len * k_stride * 4);
            dev.memcpy_h2d(dv.ptr(), ms_v.data() + off * v_stride, len * v_stride * 4);
            dev.memcpy_h2d(di.ptr(), ms_idx.data() + off * idx_stride, len * idx_stride * 4);
            ember::kern::qsa_forward(dev, nullptr, cfg, pv, 3, ctx, len, weights,
                                     dq.as_const<float>(), dk.as_const<float>(),
                                     dv.as_const<float>(), di.as_const<float>(),
                                     do_.as<float>(), d_ws.ptr(), ws_bytes);
            dev.sync_device();
            dev.memcpy_d2h(ref_ms_out.data() + off * out_stride, do_.ptr(), len * out_stride * 4);
        };
        run_solo(1022, 0, 3);
        run_solo(2500, 3, 2);
        run_solo(500, 5, 4);
    }

    pool.append(0, 3);
    pool.append(1, 2);
    pool.append(2, 4);
    ScopedBuf d_mqg(dev, ms_qg.size() * 4, "m_qg");
    ScopedBuf d_mk(dev, ms_k.size() * 4, "m_k");
    ScopedBuf d_mv(dev, ms_v.size() * 4, "m_v");
    ScopedBuf d_mi(dev, ms_idx.size() * 4, "m_i");
    ScopedBuf d_mo(dev, ref_ms_out.size() * 4, "m_o");
    dev.memcpy_h2d(d_mqg.ptr(), ms_qg.data(), ms_qg.size() * 4);
    dev.memcpy_h2d(d_mk.ptr(), ms_k.data(), ms_k.size() * 4);
    dev.memcpy_h2d(d_mv.ptr(), ms_v.data(), ms_v.size() * 4);
    dev.memcpy_h2d(d_mi.ptr(), ms_idx.data(), ms_idx.size() * 4);

    QsaSlotSpan spans[3] = {{0, 1022, 3}, {1, 2500, 2}, {2, 500, 4}};
    ember::kern::qsa_forward(dev, nullptr, cfg, pv, spans, 3, weights, d_mqg.as_const<float>(),
                             d_mk.as_const<float>(), d_mv.as_const<float>(),
                             d_mi.as_const<float>(), d_mo.as<float>(), d_ws.ptr(), ws_bytes);
    dev.sync_device();
    std::vector<float> got_ms_out(ref_ms_out.size());
    dev.memcpy_d2h(got_ms_out.data(), d_mo.ptr(), got_ms_out.size() * 4);
    check(hip_test::bits_equal(got_ms_out.data(), ref_ms_out.data(), got_ms_out.size() * 4),
          "multi-slot parallel == single-slot runs bit-for-bit");

    // ---- MTP Rollback bit-exact test (snapshot-on-verify via mtp_open_keys_off) ----
    // spec_M = 5 crosses a 4-token block boundary AND overwrites all 3 open_keys
    // slots (rem = 3 after pos_end), verifying snapshot-on-verify + rollback
    // for every accept count in {0, 1, 2, 3}.
    const uint32_t spec_M = 5;
    const uint64_t commit_positions[] = {1022ull, 1018ull}; // crosses 1024 (page+blk) & 1020 (mid-page blk)
    const uint64_t accept_cases[] = {0, 1, 2, 3};

    const size_t open_bytes = states.layout().open_keys_bytes;
    ScopedBuf d_sqg(dev, spec_M * qg_stride * 4, "sp_qg");
    ScopedBuf d_sk(dev, spec_M * k_stride * 4, "sp_k");
    ScopedBuf d_sv(dev, spec_M * v_stride * 4, "sp_v");
    ScopedBuf d_si(dev, spec_M * idx_stride * 4, "sp_i");
    ScopedBuf d_so(dev, spec_M * out_stride * 4, "sp_o");

    std::vector<float> sp_qg = hip_test::rand_vec(rng, spec_M * qg_stride, -0.5f, 0.5f);
    std::vector<float> next_qg = hip_test::rand_vec(rng, 2 * qg_stride, -0.5f, 0.5f);

    for (uint64_t pos_commit : commit_positions) {
        for (uint64_t acc : accept_cases) {
            const uint64_t new_pos = pos_commit + acc;
            pool.free_slot(3);
            dev_memset(states.slot_ptr(3), 0, states.slot_bytes());
            feed_prefix(dev, cfg, pool, arena, states, 3, weights, vf, uint32_t(new_pos),
                        d_ws.ptr(), ws_bytes);

            pool.free_slot(0);
            dev_memset(states.slot_ptr(0), 0, states.slot_bytes());
            feed_prefix(dev, cfg, pool, arena, states, 0, weights, vf, uint32_t(pos_commit),
                        d_ws.ptr(), ws_bytes);

            dev.memcpy_h2d(d_sqg.ptr(), sp_qg.data(), sp_qg.size() * 4);
            dev.memcpy_h2d(d_sk.ptr(), vf.k_seq.data() + pos_commit * k_stride,
                           spec_M * k_stride * 4);
            dev.memcpy_h2d(d_sv.ptr(), vf.v_seq.data() + pos_commit * v_stride,
                           spec_M * v_stride * 4);
            dev.memcpy_h2d(d_si.ptr(), vf.idx_seq.data() + pos_commit * idx_stride,
                           spec_M * idx_stride * 4);

            if (!pool.append(0, spec_M)) throw std::runtime_error("spec pool.append failed");
            ember::kern::qsa_forward_verify(dev, nullptr, cfg, pv, 0, pos_commit, spec_M, weights,
                                            d_sqg.as_const<float>(), d_sk.as_const<float>(),
                                            d_sv.as_const<float>(), d_si.as_const<float>(),
                                            d_so.as<float>(), d_ws.ptr(), ws_bytes);
            ember::kern::qsa_rollback(dev, nullptr, cfg, pool, arena, states, 0, pos_commit,
                                      new_pos, d_si.as_const<float>(), spec_M);
            dev.sync_device();

            std::vector<uint8_t> ok0(open_bytes), ok3(open_bytes);
            dev.memcpy_d2h(ok0.data(), states.section_ptr(0, states.layout().open_keys_off),
                           open_bytes);
            dev.memcpy_d2h(ok3.data(), states.section_ptr(3, states.layout().open_keys_off),
                           open_bytes);
            check(pool.pos(0) == new_pos && pool.pos(3) == new_pos &&
                      hip_test::bits_equal(ok0.data(), ok3.data(), open_bytes),
                  "rollback open_keys bit-exact");

            const uint32_t last_pg = uint32_t((new_pos - 1ull) / 256u);
            const uint64_t valid_blks_in_pg =
                ((new_pos % 256u) == 0u) ? 64ull : ((new_pos / 4u) % 64u);
            const size_t bkey_bytes = pool.layout().bkey_layer_bytes;
            std::vector<uint8_t> bk0(bkey_bytes), bk3(bkey_bytes);
            const uint64_t bkey_start = pool.bkey_off(0, 0);
            dev.memcpy_d2h(bk0.data(), pool.page_ptr(pool.page_base(0, last_pg)) + bkey_start,
                           bkey_bytes);
            dev.memcpy_d2h(bk3.data(), pool.page_ptr(pool.page_base(3, last_pg)) + bkey_start,
                           bkey_bytes);
            const size_t valid_bytes = size_t(valid_blks_in_pg) * 128u * 2u;
            bool bkey_ok = hip_test::bits_equal(bk0.data(), bk3.data(), valid_bytes);
            for (size_t z = valid_bytes; z < bkey_bytes; ++z) {
                if (bk0[z] != 0) bkey_ok = false;
            }
            check(bkey_ok && pool.page_base(0, last_pg + 1u) == -1,
                  "rollback dead block keys invalidated & extra pages freed");

            if (!pool.append(0, 2) || !pool.append(3, 2)) {
                throw std::runtime_error("post-rollback pool.append failed");
            }
            dev.memcpy_h2d(d_sqg.ptr(), next_qg.data(), 2 * qg_stride * 4);
            dev.memcpy_h2d(d_sk.ptr(), vf.k_seq.data() + new_pos * k_stride, 2 * k_stride * 4);
            dev.memcpy_h2d(d_sv.ptr(), vf.v_seq.data() + new_pos * v_stride, 2 * v_stride * 4);
            dev.memcpy_h2d(d_si.ptr(), vf.idx_seq.data() + new_pos * idx_stride,
                           2 * idx_stride * 4);

            ScopedBuf d_o0(dev, 2 * out_stride * 4, "rb_o0");
            ScopedBuf d_o3(dev, 2 * out_stride * 4, "rb_o3");
            ember::kern::qsa_forward(dev, nullptr, cfg, pv, 0, new_pos, 2, weights,
                                     d_sqg.as_const<float>(), d_sk.as_const<float>(),
                                     d_sv.as_const<float>(), d_si.as_const<float>(),
                                     d_o0.as<float>(), d_ws.ptr(), ws_bytes);
            ember::kern::qsa_forward(dev, nullptr, cfg, pv, 3, new_pos, 2, weights,
                                     d_sqg.as_const<float>(), d_sk.as_const<float>(),
                                     d_sv.as_const<float>(), d_si.as_const<float>(),
                                     d_o3.as<float>(), d_ws.ptr(), ws_bytes);
            dev.sync_device();
            std::vector<float> o0(2 * out_stride), o3(2 * out_stride);
            dev.memcpy_d2h(o0.data(), d_o0.ptr(), o0.size() * 4);
            dev.memcpy_d2h(o3.data(), d_o3.ptr(), o3.size() * 4);
            check(hip_test::bits_equal(o0.data(), o3.data(), o0.size() * 4),
                  "post-rollback forward output bit-exact");
        }
    }
    std::printf("  multi-slot + rollback (pos_commit={1022,1018}, accept={0,1,2,3}) checks complete\n");
}

void bench_flash_m1(Device& dev) {
    std::printf("\n=== Benchmark: Flash (24/2) M=1 at 2K & 32K context (native) ===\n");
    const ModelSpec spec = make_qsa_spec(24u, 2u, 12u, 65536u);

    hip_test::Rng rng(0xFEEDFACE1234ull);
    std::vector<float> qnw(256, 1.0f), knw(256, 1.0f), iqnw(128, 1.0f), iknw(128, 1.0f);
    ScopedBuf d_qn(dev, 256 * 4, "b_qn", MemClass::Weights);
    ScopedBuf d_kn(dev, 256 * 4, "b_kn", MemClass::Weights);
    ScopedBuf d_iqn(dev, 128 * 4, "b_iqn", MemClass::Weights);
    ScopedBuf d_ikn(dev, 128 * 4, "b_ikn", MemClass::Weights);
    dev.memcpy_h2d(d_qn.ptr(), qnw.data(), 256 * 4);
    dev.memcpy_h2d(d_kn.ptr(), knw.data(), 256 * 4);
    dev.memcpy_h2d(d_iqn.ptr(), iqnw.data(), 128 * 4);
    dev.memcpy_h2d(d_ikn.ptr(), iknw.data(), 128 * 4);
    QsaNormWeights weights{
        d_qn.as_const<float>(),
        d_kn.as_const<float>(),
        d_iqn.as_const<float>(),
        d_ikn.as_const<float>(),
    };

    const std::vector<float> qg = hip_test::rand_vec(rng, 24u * 512u, -0.5f, 0.5f);
    const std::vector<float> k = hip_test::rand_vec(rng, 2u * 256u, -0.5f, 0.5f);
    const std::vector<float> v = hip_test::rand_vec(rng, 2u * 256u, -0.5f, 0.5f);
    const std::vector<float> idx = hip_test::rand_vec(rng, 5u * 128u, -0.5f, 0.5f);

    ScopedBuf d_qg(dev, qg.size() * 4, "b_qg");
    ScopedBuf d_k(dev, k.size() * 4, "b_k");
    ScopedBuf d_v(dev, v.size() * 4, "b_v");
    ScopedBuf d_idx(dev, idx.size() * 4, "b_idx");
    ScopedBuf d_out(dev, 24u * 256u * 4, "b_out");
    dev.memcpy_h2d(d_qg.ptr(), qg.data(), qg.size() * 4);
    dev.memcpy_h2d(d_k.ptr(), k.data(), k.size() * 4);
    dev.memcpy_h2d(d_v.ptr(), v.data(), v.size() * 4);
    dev.memcpy_h2d(d_idx.ptr(), idx.data(), idx.size() * 4);

    const uint32_t ctxs[] = {2048u, 2056u, 32768u};
    const KvType kvts[] = {KvType::BF16, KvType::Q8, KvType::NVFP4};

    for (KvType kvt : kvts) {
        const QsaConfig cfg = QsaConfig::from_spec(spec, 0u, kvt);
        ArenaConfig ac;
        ac.granule_bytes = 2ull << 20;
        ac.n_granules = 640; // 1.25 GiB (129 BF16 pages * 4 granules = 516 granules)
        VramArena arena(dev, ac, "bench_arena");
        TokenPool::Config pc{kvt, 1, 36000, "bench_pool"};
        TokenPool pool(dev, arena, spec, pc);
        SlotStates states(dev, spec, 1, "bench_states");
        dev_memset(states.buffer().dev, 0, states.buffer().bytes);

        const size_t ws_bytes = ember::kern::qsa_workspace_bytes(cfg, 1u, 36000u);
        ScopedBuf d_ws(dev, ws_bytes, "b_ws");
        const QsaPoolView pv = ember::kern::make_qsa_pool_view(pool, arena, states);

        if (!pool.append(0, 32769)) {
            throw std::runtime_error("bench pool.append(32769) failed");
        }
        for (uint32_t p = 0; p < pool.layout().pages_for(32769); ++p) {
            dev_memset(pool.page_ptr(pool.page_base(0, int32_t(p))), 0x3C,
                       pool.layout().page_bytes);
        }

        hipEvent_t ev0, ev1;
        if (hipEventCreate(&ev0) != hipSuccess || hipEventCreate(&ev1) != hipSuccess) {
            throw std::runtime_error("hipEventCreate failed");
        }
        for (uint32_t ctx : ctxs) {
            // Cold warmup (discarded)
            ember::kern::qsa_forward(dev, nullptr, cfg, pv, 0, ctx, 1, weights,
                                     d_qg.as_const<float>(), d_k.as_const<float>(),
                                     d_v.as_const<float>(), d_idx.as_const<float>(),
                                     d_out.as<float>(), d_ws.ptr(), ws_bytes);
            dev.sync_device();

            constexpr int kReps = 50;
            (void)hipEventRecord(ev0, nullptr);
            for (int r = 0; r < kReps; ++r) {
                ember::kern::qsa_forward(dev, nullptr, cfg, pv, 0, ctx, 1, weights,
                                         d_qg.as_const<float>(), d_k.as_const<float>(),
                                         d_v.as_const<float>(), d_idx.as_const<float>(),
                                         d_out.as<float>(), d_ws.ptr(), ws_bytes);
            }
            (void)hipEventRecord(ev1, nullptr);
            (void)hipEventSynchronize(ev1);
            float ms = 0.0f;
            (void)hipEventElapsedTime(&ms, ev0, ev1);
            const double us_per_layer = (double(ms) * 1000.0) / double(kReps);
            std::printf("  %-11s ctx=%5u M=1 | %.2f us / QSA layer (native)\n",
                        ember::kv_type_name(kvt), ctx, us_per_layer);
        }
        (void)hipEventDestroy(ev0);
        (void)hipEventDestroy(ev1);
    }

    // 35B (16/2, 1 QSA layer allocated in pool) M=1 at 128K and 256K via qsa_forward_graph
    std::printf("\n=== Benchmark: 35B (16/2) M=1 at 128K & 256K via qsa_forward_graph ===\n");
    const ModelSpec spec35 = make_qsa_spec(16u, 2u, 1u, 262656u);
    const uint32_t ctxs_long[] = {131072u, 262144u};
    const KvType kvts_long[] = {KvType::Q8, KvType::NVFP4};
    for (KvType kvt : kvts_long) {
        const QsaConfig cfg = QsaConfig::from_spec(spec35, 0u, kvt);
        ArenaConfig ac;
        ac.granule_bytes = 2ull << 20;
        ac.n_granules = 1200; // 2.4 GiB (1025 pages * 1 granule/page for 1 QSA layer @ 256K)
        VramArena arena(dev, ac, "bench35_arena");
        TokenPool::Config pc{kvt, 1, 262656, "bench35_pool"};
        TokenPool pool(dev, arena, spec35, pc);
        SlotStates states(dev, spec35, 1, "bench35_states");
        dev_memset(states.buffer().dev, 0, states.buffer().bytes);

        const size_t ws_bytes = ember::kern::qsa_workspace_bytes(cfg, 1u, 262656u);
        ScopedBuf d_ws(dev, ws_bytes, "b35_ws");
        ScopedBuf d_tm(dev, sizeof(ember::kern::QsaTokMeta), "b35_tm");
        const QsaPoolView pv = ember::kern::make_qsa_pool_view(pool, arena, states);

        if (!pool.append(0, 262145)) {
            throw std::runtime_error("bench35 pool.append(262145) failed");
        }
        // Populate non-uniform block keys so radix select exercises realistic score distributions
        std::vector<uint8_t> page_init(pool.layout().page_bytes, 0x3C);
        for (size_t i = 0; i < page_init.size(); i += 17) page_init[i] = uint8_t((i * 37u) & 0x7Fu);
        for (uint32_t p = 0; p < pool.layout().pages_for(262145); ++p) {
            dev.memcpy_h2d(pool.page_ptr(pool.page_base(0, int32_t(p))), page_init.data(),
                           page_init.size());
        }

        hipEvent_t ev0, ev1;
        (void)hipEventCreate(&ev0);
        (void)hipEventCreate(&ev1);
        for (uint32_t ctx : ctxs_long) {
            const uint32_t nc = (ctx + 1u) / 4u;
            const uint32_t tl = (ctx + 1u) % 4u;
            const ember::kern::QsaTokMeta tm{0u, 0u, uint64_t(ctx), nc, tl};
            dev.memcpy_h2d(d_tm.ptr(), &tm, sizeof(tm));
            const uint32_t bucket = ember::kern::qsa_block_bucket(nc, 262656u / 4u);

            // Warmup (also prints stage breakdown if EMBER_PROFILE_QSA=1)
            ember::kern::qsa_forward_graph(dev, nullptr, cfg, pv,
                                           d_tm.as_const<ember::kern::QsaTokMeta>(), 1u, true,
                                           bucket, weights, d_qg.as_const<float>(),
                                           d_k.as_const<float>(), d_v.as_const<float>(),
                                           d_idx.as_const<float>(), d_out.as<float>(), d_ws.ptr(),
                                           ws_bytes);
            dev.sync_device();

            constexpr int kReps = 20;
            (void)hipEventRecord(ev0, nullptr);
            for (int r = 0; r < kReps; ++r) {
                ember::kern::qsa_forward_graph(dev, nullptr, cfg, pv,
                                               d_tm.as_const<ember::kern::QsaTokMeta>(), 1u, true,
                                               bucket, weights, d_qg.as_const<float>(),
                                               d_k.as_const<float>(), d_v.as_const<float>(),
                                               d_idx.as_const<float>(), d_out.as<float>(),
                                               d_ws.ptr(), ws_bytes);
            }
            (void)hipEventRecord(ev1, nullptr);
            (void)hipEventSynchronize(ev1);
            float ms = 0.0f;
            (void)hipEventElapsedTime(&ms, ev0, ev1);
            std::printf("  %-11s ctx=%6u bucket=%5u M=1 | %.2f us / QSA layer\n",
                        ember::kv_type_name(kvt), ctx, bucket,
                        (double(ms) * 1000.0) / double(kReps));
        }
        (void)hipEventDestroy(ev0);
        (void)hipEventDestroy(ev1);
    }
}

void test_qsa_graph_capture_parity(Device& dev, const std::filesystem::path& vec_path) {
    std::printf("\n=== P3a: QSA Graph Capture Parity & Block Bucketing ===\n");
    const VectorFile vf = load_vectors(vec_path);
    const ModelSpec spec = make_qsa_spec(vf.nh, vf.nkv, 1u, 8192u);

    ScopedBuf d_qn(dev, vf.q_norm_w.size() * 4, "gr_qn", MemClass::Weights);
    ScopedBuf d_kn(dev, vf.k_norm_w.size() * 4, "gr_kn", MemClass::Weights);
    ScopedBuf d_iqn(dev, vf.idx_q_norm_w.size() * 4, "gr_iqn", MemClass::Weights);
    ScopedBuf d_ikn(dev, vf.idx_k_norm_w.size() * 4, "gr_ikn", MemClass::Weights);
    dev.memcpy_h2d(d_qn.ptr(), vf.q_norm_w.data(), vf.q_norm_w.size() * 4);
    dev.memcpy_h2d(d_kn.ptr(), vf.k_norm_w.data(), vf.k_norm_w.size() * 4);
    dev.memcpy_h2d(d_iqn.ptr(), vf.idx_q_norm_w.data(), vf.idx_q_norm_w.size() * 4);
    dev.memcpy_h2d(d_ikn.ptr(), vf.idx_k_norm_w.data(), vf.idx_k_norm_w.size() * 4);
    QsaNormWeights weights{
        d_qn.as_const<float>(),
        d_kn.as_const<float>(),
        d_iqn.as_const<float>(),
        d_ikn.as_const<float>(),
    };

    struct StreamGuard {
        Device& d;
        ember::rt::StreamHandle s;
        explicit StreamGuard(Device& dev_in) : d(dev_in), s(dev_in.make_stream()) {}
        ~StreamGuard() {
            if (s) d.destroy_stream(s);
        }
    } sg(dev);

    struct GraphCacheEntry {
        uint32_t M = 0;
        bool is_sparse = false;
        uint32_t bucket = 0;
        ember::rt::GraphExecHandle exec = nullptr;
    };
    struct GraphCacheGuard {
        Device& d;
        std::vector<GraphCacheEntry> entries;
        explicit GraphCacheGuard(Device& dev_in) : d(dev_in) {}
        ~GraphCacheGuard() {
            for (auto& e : entries) {
                if (e.exec) d.destroy_graph_exec(e.exec);
            }
        }
    };

    const size_t qg_stride = size_t(vf.nh) * 2u * vf.hd;
    const size_t k_stride = size_t(vf.nkv) * vf.hd;
    const size_t v_stride = size_t(vf.nkv) * vf.hd;
    const size_t idx_stride = size_t(vf.idx_h + 1u) * vf.idx_d;
    const size_t out_stride = size_t(vf.nh) * vf.hd;
    hip_test::Rng rng(0x5A3A1234ull);

    const KvType kvts[] = {KvType::BF16, KvType::Q8, KvType::NVFP4};
    for (KvType kvt : kvts) {
        const QsaConfig cfg = QsaConfig::from_spec(spec, 0u, kvt);
        constexpr uint32_t kMaxCtx = 8192u;
        const uint32_t max_blocks_cap = (kMaxCtx + cfg.block_size - 1u) / cfg.block_size;

        ArenaConfig ac;
        ac.granule_bytes = 2ull << 20;
        ac.n_granules = 128;
        VramArena arena_g(dev, ac, "gr_arena_g");
        VramArena arena_r(dev, ac, "gr_arena_r");

        TokenPool::Config pc{kvt, 4, kMaxCtx, "gr_pool"};
        TokenPool pool_g(dev, arena_g, spec, pc);
        TokenPool pool_r(dev, arena_r, spec, pc);
        SlotStates states_g(dev, spec, 4, "gr_states_g");
        SlotStates states_r(dev, spec, 4, "gr_states_r");
        dev_memset(states_g.buffer().dev, 0, states_g.buffer().bytes);
        dev_memset(states_r.buffer().dev, 0, states_r.buffer().bytes);

        const size_t ws_bytes = ember::kern::qsa_workspace_bytes(cfg, 64u, kMaxCtx);
        ScopedBuf d_ws_g(dev, ws_bytes, "gr_ws_g");
        ScopedBuf d_ws_r(dev, ws_bytes, "gr_ws_r");
        const QsaPoolView pv_g = ember::kern::make_qsa_pool_view(pool_g, arena_g, states_g);
        const QsaPoolView pv_r = ember::kern::make_qsa_pool_view(pool_r, arena_r, states_r);

        // 1. M=1 stepping across dense->sparse (pos=2044..2060) and 4-token block boundaries.
        constexpr uint32_t kStartPos = 2044u;
        constexpr uint32_t kEndPos = 2060u;
        feed_prefix(dev, cfg, pool_g, arena_g, states_g, 0, weights, vf, kStartPos, d_ws_g.ptr(),
                    ws_bytes);
        feed_prefix(dev, cfg, pool_r, arena_r, states_r, 0, weights, vf, kStartPos, d_ws_r.ptr(),
                    ws_bytes);

        ScopedBuf d_tok_meta(dev, 4u * sizeof(ember::kern::QsaTokMeta), "gr_tok_meta");
        ScopedBuf d_qg(dev, 4u * qg_stride * 4, "gr_qg");
        ScopedBuf d_k(dev, 4u * k_stride * 4, "gr_k");
        ScopedBuf d_v(dev, 4u * v_stride * 4, "gr_v");
        ScopedBuf d_idx(dev, 4u * idx_stride * 4, "gr_idx");
        ScopedBuf d_out_g(dev, 4u * out_stride * 4, "gr_out_g");
        ScopedBuf d_out_r(dev, 4u * out_stride * 4, "gr_out_r");

        GraphCacheGuard gc(dev);
        uint32_t m1_captures = 0;
        bool m1_bit_exact = true;
        bool bucket_stable = true;

        for (uint32_t pos = kStartPos; pos <= kEndPos; ++pos) {
            if (!pool_g.append(0, 1) || !pool_r.append(0, 1)) {
                throw std::runtime_error("graph test pool.append failed");
            }
            const std::vector<float> step_qg = hip_test::rand_vec(rng, qg_stride, -0.5f, 0.5f);
            dev.memcpy_h2d(d_qg.ptr(), step_qg.data(), qg_stride * 4, sg.s);
            dev.memcpy_h2d(d_k.ptr(), vf.k_seq.data() + size_t(pos) * k_stride, k_stride * 4, sg.s);
            dev.memcpy_h2d(d_v.ptr(), vf.v_seq.data() + size_t(pos) * v_stride, v_stride * 4, sg.s);
            dev.memcpy_h2d(d_idx.ptr(), vf.idx_seq.data() + size_t(pos) * idx_stride,
                           idx_stride * 4, sg.s);

            const uint32_t nc = (pos + 1u) / cfg.block_size;
            const uint32_t tl = (pos + 1u) % cfg.block_size;
            const bool is_sparse = (nc > cfg.block_budget);
            const uint32_t bucket =
                is_sparse ? ember::kern::qsa_block_bucket(nc, max_blocks_cap) : 0u;
            if (is_sparse && bucket != 2048u) bucket_stable = false;

            ember::kern::QsaTokMeta tm{0u, 0u, pos, nc, tl};
            dev.memcpy_h2d(d_tok_meta.ptr(), &tm, sizeof(tm), sg.s);

            ember::rt::GraphExecHandle exec = nullptr;
            for (const auto& e : gc.entries) {
                if (e.M == 1u && e.is_sparse == is_sparse && e.bucket == bucket) {
                    exec = e.exec;
                    break;
                }
            }
            if (!exec) {
                dev.begin_capture(sg.s);
                ember::kern::qsa_forward_graph(
                    dev, sg.s, cfg, pv_g, d_tok_meta.as_const<ember::kern::QsaTokMeta>(), 1u,
                    is_sparse, bucket, weights, d_qg.as_const<float>(), d_k.as_const<float>(),
                    d_v.as_const<float>(), d_idx.as_const<float>(), d_out_g.as<float>(),
                    d_ws_g.ptr(), ws_bytes);
                ember::rt::GraphHandle g = dev.end_capture(sg.s);
                exec = dev.instantiate_graph(g);
                dev.destroy_graph(g);
                gc.entries.push_back({1u, is_sparse, bucket, exec});
                ++m1_captures;
            }
            dev.launch_graph(exec, sg.s);
            ember::kern::qsa_forward(dev, sg.s, cfg, pv_r, 0u, pos, 1u, weights,
                                     d_qg.as_const<float>(), d_k.as_const<float>(),
                                     d_v.as_const<float>(), d_idx.as_const<float>(),
                                     d_out_r.as<float>(), d_ws_r.ptr(), ws_bytes);
            dev.sync_stream(sg.s);

            std::vector<float> out_g(out_stride), out_r(out_stride);
            dev.memcpy_d2h(out_g.data(), d_out_g.ptr(), out_stride * 4);
            dev.memcpy_d2h(out_r.data(), d_out_r.ptr(), out_stride * 4);
            if (!hip_test::bits_equal(out_g.data(), out_r.data(), out_stride * 4)) {
                m1_bit_exact = false;
            }
        }
        check(bucket_stable && m1_captures == 2u,
              "QSA M=1 graph captures only twice across ctx 2044..2060 (no recapture per 4-tok block)");
        check(m1_bit_exact, "QSA M=1 qsa_forward_graph == qsa_forward bit-exact across 2044..2060");

        // 2. M=4 mixed dense+sparse on non-contiguous slot ordering {2, 0, 3, 1}, replayed twice.
        const uint32_t m4_slots[4] = {2u, 0u, 3u, 1u};
        uint32_t m4_pos[4] = {500u, 2047u, 2500u, 1023u};
        for (uint32_t s = 0; s < 4u; ++s) {
            pool_g.free_slot(s);
            pool_r.free_slot(s);
        }
        dev_memset(states_g.buffer().dev, 0, states_g.buffer().bytes);
        dev_memset(states_r.buffer().dev, 0, states_r.buffer().bytes);
        for (uint32_t i = 0; i < 4u; ++i) {
            feed_prefix(dev, cfg, pool_g, arena_g, states_g, m4_slots[i], weights, vf, m4_pos[i],
                        d_ws_g.ptr(), ws_bytes);
            feed_prefix(dev, cfg, pool_r, arena_r, states_r, m4_slots[i], weights, vf, m4_pos[i],
                        d_ws_r.ptr(), ws_bytes);
        }

        uint32_t m4_captures = 0;
        bool m4_bit_exact = true;
        for (int step = 0; step < 2; ++step) {
            std::vector<float> m4_qg = hip_test::rand_vec(rng, 4u * qg_stride, -0.5f, 0.5f);
            std::vector<float> m4_k(4u * k_stride), m4_v(4u * v_stride), m4_idx(4u * idx_stride);
            std::vector<ember::kern::QsaTokMeta> tms(4);
            QsaSlotSpan spans[4];
            uint32_t max_nc = 0;
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t sl = m4_slots[i];
                const uint32_t p = m4_pos[i];
                if (!pool_g.append(sl, 1) || !pool_r.append(sl, 1)) {
                    throw std::runtime_error("M=4 graph test pool.append failed");
                }
                std::memcpy(m4_k.data() + i * k_stride, vf.k_seq.data() + size_t(p) * k_stride,
                            k_stride * 4);
                std::memcpy(m4_v.data() + i * v_stride, vf.v_seq.data() + size_t(p) * v_stride,
                            v_stride * 4);
                std::memcpy(m4_idx.data() + i * idx_stride,
                            vf.idx_seq.data() + size_t(p) * idx_stride, idx_stride * 4);
                const uint32_t nc = (p + 1u) / cfg.block_size;
                const uint32_t tl = (p + 1u) % cfg.block_size;
                tms[i] = ember::kern::QsaTokMeta{sl, i, p, nc, tl};
                spans[i] = QsaSlotSpan{sl, p, 1u};
                max_nc = std::max(max_nc, nc);
                m4_pos[i] += 1u;
            }
            const bool is_sparse = (max_nc > cfg.block_budget);
            const uint32_t bucket = ember::kern::qsa_block_bucket(max_nc, max_blocks_cap);
            dev.memcpy_h2d(d_tok_meta.ptr(), tms.data(), 4u * sizeof(ember::kern::QsaTokMeta), sg.s);
            dev.memcpy_h2d(d_qg.ptr(), m4_qg.data(), m4_qg.size() * 4, sg.s);
            dev.memcpy_h2d(d_k.ptr(), m4_k.data(), m4_k.size() * 4, sg.s);
            dev.memcpy_h2d(d_v.ptr(), m4_v.data(), m4_v.size() * 4, sg.s);
            dev.memcpy_h2d(d_idx.ptr(), m4_idx.data(), m4_idx.size() * 4, sg.s);

            ember::rt::GraphExecHandle exec = nullptr;
            for (const auto& e : gc.entries) {
                if (e.M == 4u && e.is_sparse == is_sparse && e.bucket == bucket) {
                    exec = e.exec;
                    break;
                }
            }
            if (!exec) {
                dev.begin_capture(sg.s);
                ember::kern::qsa_forward_graph(
                    dev, sg.s, cfg, pv_g, d_tok_meta.as_const<ember::kern::QsaTokMeta>(), 4u,
                    is_sparse, bucket, weights, d_qg.as_const<float>(), d_k.as_const<float>(),
                    d_v.as_const<float>(), d_idx.as_const<float>(), d_out_g.as<float>(),
                    d_ws_g.ptr(), ws_bytes);
                ember::rt::GraphHandle g = dev.end_capture(sg.s);
                exec = dev.instantiate_graph(g);
                dev.destroy_graph(g);
                gc.entries.push_back({4u, is_sparse, bucket, exec});
                ++m4_captures;
            }
            dev.launch_graph(exec, sg.s);
            ember::kern::qsa_forward(dev, sg.s, cfg, pv_r, spans, 4u, weights,
                                     d_qg.as_const<float>(), d_k.as_const<float>(),
                                     d_v.as_const<float>(), d_idx.as_const<float>(),
                                     d_out_r.as<float>(), d_ws_r.ptr(), ws_bytes);
            dev.sync_stream(sg.s);

            std::vector<float> out_g(4u * out_stride), out_r(4u * out_stride);
            dev.memcpy_d2h(out_g.data(), d_out_g.ptr(), out_g.size() * 4);
            dev.memcpy_d2h(out_r.data(), d_out_r.ptr(), out_r.size() * 4);
            if (!hip_test::bits_equal(out_g.data(), out_r.data(), out_g.size() * 4)) {
                m4_bit_exact = false;
            }
        }
        check(m4_captures == 1u && m4_bit_exact,
              "QSA M=4 mixed dense+sparse qsa_forward_graph == qsa_forward bit-exact");
        std::printf("  %-11s M=1 (17 steps, 2 captures) + M=4 (2 steps, 1 capture): bit-exact\n",
                    ember::kv_type_name(kvt));
    }
}

// ---------------------------------------------------------------------------
// Track C: HostTiered QSA KV parity / rollback / determinism / hipGraph.
//
// A deliberately small hot cache (640 blocks = 2560 tokens) against a 4096+
// token context (1025+ blocks) forces real clock evictions and cold
// promotions on every step, so the parity check is not measuring a cache that
// always hits. Every assertion is bit-exact: the decoder must produce the same
// bytes as VramOnly (the cold store holds the exact same K/V, promotion only
// moves it).
// ---------------------------------------------------------------------------
void test_host_tiered(Device& dev, const std::filesystem::path& vec_path) {
    std::printf("\n=== Track C: HostTiered QSA KV (hot=640 blk vs 4096-tok ctx) ===\n");
    const VectorFile vf = load_vectors(vec_path);
    const ModelSpec spec = make_qsa_spec(vf.nh, vf.nkv, 1u, 8192u);
    constexpr uint32_t kCtx = 4096;      // 1025 complete blocks >> 640 hot blocks
    constexpr uint32_t kSteps = 4;       // decode steps after the prefix
    constexpr uint32_t kHotBlocks = 640; // 2560 tokens of hot cache
    constexpr uint32_t kMaxCtx = 8192;
    if (vf.max_total < kCtx + kSteps) throw std::runtime_error("vector file too short");

    if (!TokenPool::host_tiered_available(dev)) {
        std::printf("  SKIP: device cannot map pinned host memory (HostTiered unavailable)\n");
        return;
    }

    ScopedBuf d_qn(dev, vf.q_norm_w.size() * 4, "ht_qn", MemClass::Weights);
    ScopedBuf d_kn(dev, vf.k_norm_w.size() * 4, "ht_kn", MemClass::Weights);
    ScopedBuf d_iqn(dev, vf.idx_q_norm_w.size() * 4, "ht_iqn", MemClass::Weights);
    ScopedBuf d_ikn(dev, vf.idx_k_norm_w.size() * 4, "ht_ikn", MemClass::Weights);
    dev.memcpy_h2d(d_qn.ptr(), vf.q_norm_w.data(), vf.q_norm_w.size() * 4);
    dev.memcpy_h2d(d_kn.ptr(), vf.k_norm_w.data(), vf.k_norm_w.size() * 4);
    dev.memcpy_h2d(d_iqn.ptr(), vf.idx_q_norm_w.data(), vf.idx_q_norm_w.size() * 4);
    dev.memcpy_h2d(d_ikn.ptr(), vf.idx_k_norm_w.data(), vf.idx_k_norm_w.size() * 4);
    const QsaNormWeights weights{d_qn.as_const<float>(), d_kn.as_const<float>(),
                                 d_iqn.as_const<float>(), d_ikn.as_const<float>()};

    const size_t qg_stride = size_t(vf.nh) * 2u * vf.hd;
    const size_t k_stride = size_t(vf.nkv) * vf.hd;
    const size_t v_stride = size_t(vf.nkv) * vf.hd;
    const size_t idx_stride = size_t(vf.idx_h + 1u) * vf.idx_d;
    const size_t out_stride = size_t(vf.nh) * vf.hd;
    const uint32_t total = kCtx + kSteps;

    ScopedBuf d_qg(dev, size_t(total) * qg_stride * 4, "ht_qg");
    ScopedBuf d_k(dev, size_t(total) * k_stride * 4, "ht_k");
    ScopedBuf d_v(dev, size_t(total) * v_stride * 4, "ht_v");
    ScopedBuf d_idx(dev, size_t(total) * idx_stride * 4, "ht_idx");
    ScopedBuf d_out_v(dev, size_t(total) * out_stride * 4, "ht_out_v");
    ScopedBuf d_out_h(dev, size_t(total) * out_stride * 4, "ht_out_h");
    {
        const std::vector<float> zero_qg(size_t(total) * qg_stride, 0.0f);
        dev.memcpy_h2d(d_qg.ptr(), zero_qg.data(), zero_qg.size() * 4);
        dev.memcpy_h2d(d_k.ptr(), vf.k_seq.data(), size_t(total) * k_stride * 4);
        dev.memcpy_h2d(d_v.ptr(), vf.v_seq.data(), size_t(total) * v_stride * 4);
        dev.memcpy_h2d(d_idx.ptr(), vf.idx_seq.data(), size_t(total) * idx_stride * 4);
    }

    const KvType kv_types[] = {KvType::BF16, KvType::Q8, KvType::NVFP4};
    for (KvType kvt : kv_types) {
        const QsaConfig cfg = QsaConfig::from_spec(spec, 0u, kvt);
        const uint32_t max_blocks_cap = kMaxCtx / cfg.block_size;

        ArenaConfig ac;
        ac.granule_bytes = 2ull << 20;
        ac.n_granules = 128;
        VramArena arena_v(dev, ac, "ht_arena_v");
        VramArena arena_h(dev, ac, "ht_arena_h");

        TokenPool::Config pc_v;
        pc_v.kv = kvt;
        pc_v.n_slots = 1;
        pc_v.max_ctx_tokens = kMaxCtx;
        pc_v.name = "ht_pool_v";
        TokenPool::Config pc_h;
        pc_h.kv = kvt;
        pc_h.n_slots = 1;
        pc_h.max_ctx_tokens = kMaxCtx;
        pc_h.name = "ht_pool_h";
        pc_h.storage_mode = KvStorageMode::HostTiered;
        pc_h.hot_blocks_per_layer = kHotBlocks;
        pc_h.sink_blocks = 16;
        pc_h.recent_blocks = 256;

        TokenPool pool_v(dev, arena_v, spec, pc_v);
        TokenPool pool_h(dev, arena_h, spec, pc_h);
        SlotStates states_v(dev, spec, 1, "ht_states_v");
        SlotStates states_h(dev, spec, 1, "ht_states_h");
        dev_memset(states_v.buffer().dev, 0, states_v.buffer().bytes);
        dev_memset(states_h.buffer().dev, 0, states_h.buffer().bytes);

        const size_t ws_bytes = ember::kern::qsa_workspace_bytes(cfg, 1u, kMaxCtx);
        ScopedBuf d_ws_v(dev, ws_bytes, "ht_ws_v");
        ScopedBuf d_ws_h(dev, ws_bytes, "ht_ws_h");
        const QsaPoolView pv_v = ember::kern::make_qsa_pool_view(pool_v, arena_v, states_v);
        const QsaPoolView pv_h = ember::kern::make_qsa_pool_view(pool_h, arena_h, states_h);

        auto run_step = [&](uint32_t pos) {
            if (!pool_v.append(0, 1) || !pool_h.append(0, 1)) {
                throw std::runtime_error("host_tiered pool.append failed");
            }
            ember::kern::qsa_forward(dev, nullptr, cfg, pv_v, 0u, pos, 1u, weights,
                                     d_qg.as_const<float>() + size_t(pos) * qg_stride,
                                     d_k.as_const<float>() + size_t(pos) * k_stride,
                                     d_v.as_const<float>() + size_t(pos) * v_stride,
                                     d_idx.as_const<float>() + size_t(pos) * idx_stride,
                                     d_out_v.as<float>() + size_t(pos) * out_stride,
                                     d_ws_v.ptr(), ws_bytes);
            ember::kern::qsa_forward(dev, nullptr, cfg, pv_h, 0u, pos, 1u, weights,
                                     d_qg.as_const<float>() + size_t(pos) * qg_stride,
                                     d_k.as_const<float>() + size_t(pos) * k_stride,
                                     d_v.as_const<float>() + size_t(pos) * v_stride,
                                     d_idx.as_const<float>() + size_t(pos) * idx_stride,
                                     d_out_h.as<float>() + size_t(pos) * out_stride,
                                     d_ws_h.ptr(), ws_bytes);
        };
        auto rollback_to = [&](uint32_t pos) {
            const float* spec_idx = d_idx.as_const<float>() + size_t(pos) * idx_stride;
            ember::kern::qsa_rollback(dev, nullptr, cfg, pool_v, arena_v, states_v, 0u, pos, pos,
                                      spec_idx, 1u);
            ember::kern::qsa_rollback(dev, nullptr, cfg, pool_h, arena_h, states_h, 0u, pos, pos,
                                      spec_idx, 1u);
        };
        auto compare_step = [&](uint32_t pos, const char* what) {
            std::vector<float> ov(out_stride), oh(out_stride);
            dev.memcpy_d2h(ov.data(), d_out_v.as<float>() + size_t(pos) * out_stride,
                           out_stride * 4);
            dev.memcpy_d2h(oh.data(), d_out_h.as<float>() + size_t(pos) * out_stride,
                           out_stride * 4);
            const ErrorMetrics e = compute_error(oh, ov);
            const bool exact = hip_test::bits_equal(ov.data(), oh.data(), out_stride * 4);
            std::printf("  %-11s pos=%4u %-18s | cos=%.7f max_abs=%.1e max_rel=%.1e | %s\n",
                        ember::kv_type_name(kvt), pos, what, e.cos_sim, e.max_abs, e.max_rel,
                        exact ? "bit-exact" : "MISMATCH");
            check(exact && e.cos_sim == 1.0 && e.max_abs == 0.0, what);
        };

        // Debug hatch: profile the promote path alone (see the report's
        // per-kernel timings) without running the whole parity suite.
        const bool promote_only = std::getenv("EMBER_HT_PROMOTE_ONLY") != nullptr;

        // 5. Isolate the promote path (plan + 16-WG copy) for one layer:
        //    steady state (everything resident: pure bookkeeping) and cold
        //    (hot cache dropped each rep: pure zero-copy PCIe burst).
        {
            // Two disjoint 512-block selections: alternating them makes every
            // rep a genuine full-miss burst with no host sync inside the loop.
            std::vector<int32_t> sel_a(cfg.block_budget), sel_b(cfg.block_budget);
            for (uint32_t r = 0; r < cfg.block_budget; ++r) {
                sel_a[r] = int32_t(100u + r);
                sel_b[r] = int32_t(100u + cfg.block_budget + r);
            }
            ScopedBuf d_sel_a(dev, sel_a.size() * 4, "ht_sel_a");
            ScopedBuf d_sel_b(dev, sel_b.size() * 4, "ht_sel_b");
            dev.memcpy_h2d(d_sel_a.ptr(), sel_a.data(), sel_a.size() * 4);
            dev.memcpy_h2d(d_sel_b.ptr(), sel_b.data(), sel_b.size() * 4);
            const QsaTokMeta ptm{0u, 0u, uint64_t(kCtx), (kCtx + 1u) / cfg.block_size,
                                 (kCtx + 1u) % cfg.block_size};
            ScopedBuf d_ptm(dev, sizeof(ptm), "ht_ptm");
            dev.memcpy_h2d(d_ptm.ptr(), &ptm, sizeof(ptm));
            struct Ev2 {
                hipEvent_t a = nullptr, b = nullptr;
                Ev2() {
                    (void)hipEventCreate(&a);
                    (void)hipEventCreate(&b);
                }
                ~Ev2() {
                    (void)hipEventDestroy(a);
                    (void)hipEventDestroy(b);
                }
            } ev2;
            constexpr int kReps = 100;
            auto promote = [&](const int32_t* sel) {
                ember::kern::qsa_cache_promote(dev, nullptr, cfg, pv_h,
                                               d_ptm.as_const<QsaTokMeta>(), 1u, sel);
            };
            const int32_t* sa = d_sel_a.as_const<int32_t>();
            const int32_t* sb = d_sel_b.as_const<int32_t>();
            for (int i = 0; i < 6; ++i) promote((i & 1) ? sb : sa);
            dev.sync_device();
            auto time_alternating = [&](bool alternates) {
                (void)hipEventRecord(ev2.a, nullptr);
                for (int i = 0; i < kReps; ++i) promote(alternates && (i & 1) ? sb : sa);
                (void)hipEventRecord(ev2.b, nullptr);
                (void)hipEventSynchronize(ev2.b);
                float ms = 0.0f;
                (void)hipEventElapsedTime(&ms, ev2.a, ev2.b);
                return double(ms) * 1000.0 / double(kReps);
            };
            const double us_hot = time_alternating(false); // same set: plan only
            const double us_cold = time_alternating(true); // alternate: full burst
            // Same two launches, but the plan must bail (dense working set larger
            // than the hot cache): isolates launch/queue cost from kernel work.
            const QsaTokMeta bail_tm{0u, 0u, uint64_t(kCtx), uint32_t(kHotBlocks),
                                     (kCtx + 1u) % cfg.block_size};
            ScopedBuf d_bail(dev, sizeof(bail_tm), "ht_bail");
            dev.memcpy_h2d(d_bail.ptr(), &bail_tm, sizeof(bail_tm));
            for (int i = 0; i < 5; ++i) {
                ember::kern::qsa_cache_promote(dev, nullptr, cfg, pv_h,
                                               d_bail.as_const<QsaTokMeta>(), 1u, sa);
            }
            dev.sync_device();
            (void)hipEventRecord(ev2.a, nullptr);
            for (int i = 0; i < kReps; ++i) {
                ember::kern::qsa_cache_promote(dev, nullptr, cfg, pv_h,
                                               d_bail.as_const<QsaTokMeta>(), 1u, sa);
            }
            (void)hipEventRecord(ev2.b, nullptr);
            (void)hipEventSynchronize(ev2.b);
            float bail_ms = 0.0f;
            (void)hipEventElapsedTime(&bail_ms, ev2.a, ev2.b);
            const double us_bail = double(bail_ms) * 1000.0 / double(kReps);
            // Calibrate this machine's async-launch overhead so the two numbers
            // above can be read as kernel cost rather than queue latency.
            ScopedBuf d_ping(dev, 256, "ht_ping");
            dev.sync_device();
            (void)hipEventRecord(ev2.a, nullptr);
            for (int i = 0; i < 2 * kReps; ++i) {
                dev.memcpy_d2d(d_ping.ptr(), d_ping.ptr(), 256, nullptr);
            }
            (void)hipEventRecord(ev2.b, nullptr);
            (void)hipEventSynchronize(ev2.b);
            float ping_ms = 0.0f;
            (void)hipEventElapsedTime(&ping_ms, ev2.a, ev2.b);
            const double us_launch = double(ping_ms) * 1000.0 / double(2 * kReps);
            std::printf("  %-11s promote %u blk/layer | %.2f us all-hit | %.2f us full-miss "
                        "(%u B burst) | %.2f us plan-bail | %.2f us / synced copy (native)\n",
                        ember::kv_type_name(kvt), cfg.block_budget, us_hot, us_cold,
                        cfg.block_budget * uint32_t(pool_h.kv_block_bytes()), us_bail,
                        us_launch);
        }

        if (promote_only) continue;

        // 1. Prefix at M=1: every step stays inside the hot working set, so the
        //    planner runs, evicts and promotes on every single step. Timing the
        //    whole feed gives the realistic (not 100%-warm) per-step overhead.
        struct FeedEv {
            hipEvent_t a = nullptr, b = nullptr;
            FeedEv() {
                (void)hipEventCreate(&a);
                (void)hipEventCreate(&b);
            }
            ~FeedEv() {
                (void)hipEventDestroy(a);
                (void)hipEventDestroy(b);
            }
        } fev;
        auto feed_prefix = [&](TokenPool& pool, const QsaPoolView& pv, void* ws, float* out) {
            (void)hipEventRecord(fev.a, nullptr);
            for (uint32_t t = 0; t < kCtx; ++t) {
                if (!pool.append(0, 1)) throw std::runtime_error("host_tiered append failed");
                ember::kern::qsa_forward(dev, nullptr, cfg, pv, 0u, t, 1u, weights,
                                         d_qg.as_const<float>() + size_t(t) * qg_stride,
                                         d_k.as_const<float>() + size_t(t) * k_stride,
                                         d_v.as_const<float>() + size_t(t) * v_stride,
                                         d_idx.as_const<float>() + size_t(t) * idx_stride,
                                         out + size_t(t) * out_stride, ws, ws_bytes);
            }
            (void)hipEventRecord(fev.b, nullptr);
            (void)hipEventSynchronize(fev.b);
            float ms = 0.0f;
            (void)hipEventElapsedTime(&ms, fev.a, fev.b);
            return double(ms) * 1000.0 / double(kCtx);
        };
        const double us_v = feed_prefix(pool_v, pv_v, d_ws_v.ptr(), d_out_v.as<float>());
        const double us_h = feed_prefix(pool_h, pv_h, d_ws_h.ptr(), d_out_h.as<float>());
        std::printf("  %-11s prefix %u steps M=1 | vram %.2f us/layer/step | tiered %.2f "
                    "us/layer/step | +%.2f us (+%.1f%%) (native)\n",
                    ember::kv_type_name(kvt), kCtx, us_v, us_h, us_h - us_v,
                    100.0 * (us_h - us_v) / us_v);
        compare_step(kCtx - 1u, "prefix last step");

        // 2. Decode steps across a 4-token block boundary. The MTP protocol
        //    snapshots the open-block keys before every speculative step.
        for (uint32_t s = 0; s < kSteps; ++s) {
            ember::kern::qsa_snapshot_open_keys(dev, nullptr, pv_v, 0u);
            ember::kern::qsa_snapshot_open_keys(dev, nullptr, pv_h, 0u);
            run_step(kCtx + s);
        }
        dev.sync_device();
        for (uint32_t s = 0; s < kSteps; ++s) compare_step(kCtx + s, "decode step");

        // 3. MTP rollback invalidation + 2x determinism: reject the last token,
        //    check the hot directory was invalidated from new_pos/4 on and the
        //    clock hand was reset, then replay the identical step bit-exactly.
        const uint32_t pos_last = kCtx + kSteps - 1u;
        std::vector<float> first(out_stride);
        dev.memcpy_d2h(first.data(), d_out_h.as<float>() + size_t(pos_last) * out_stride,
                       out_stride * 4);
        rollback_to(pos_last);
        dev.sync_device();
        {
            const uint32_t first_dead = pos_last / cfg.block_size;
            std::vector<int32_t> dir(pool_h.max_blocks());
            dev.memcpy_d2h(dir.data(), pool_h.hot_dir_dev(), dir.size() * 4);
            bool inval_ok = true;
            for (uint32_t b = first_dead; b < pool_h.max_blocks(); ++b) {
                if (dir[b] != -1) inval_ok = false;
            }
            uint32_t clk = 1u;
            dev.memcpy_d2h(&clk, pool_h.hot_clock_dev(), 4);
            check(inval_ok, "rollback invalidated hot_dir for blocks >= new_pos/4");
            check(clk == 0u, "rollback reset the hot-cache clock hand");
        }
        run_step(pos_last);
        dev.sync_device();
        {
            std::vector<float> again(out_stride);
            dev.memcpy_d2h(again.data(), d_out_h.as<float>() + size_t(pos_last) * out_stride,
                           out_stride * 4);
            check(hip_test::bits_equal(first.data(), again.data(), out_stride * 4),
                  "post-rollback HostTiered step bit-exact (2x determinism)");
        }
        compare_step(pos_last, "post-rollback step");

        // 4. hipGraph capture & replay of a sparse decode step (the promote
        //    kernels are inside the capture: static grids, no host sync).
        rollback_to(kCtx);
        dev.sync_device();
        const QsaTokMeta tm{0u, 0u, uint64_t(kCtx), (kCtx + 1u) / cfg.block_size,
                            (kCtx + 1u) % cfg.block_size};
        ScopedBuf d_tm(dev, sizeof(QsaTokMeta), "ht_tm");
        dev.memcpy_h2d(d_tm.ptr(), &tm, sizeof(tm));
        const uint32_t bucket = ember::kern::qsa_block_bucket(tm.n_complete, max_blocks_cap);
        ember::rt::StreamHandle gs = dev.make_stream();
        ember::rt::GraphHandle g = nullptr;
        ember::rt::GraphExecHandle exec = nullptr;
        dev.begin_capture(gs);
        ember::kern::qsa_forward_graph(dev, gs, cfg, pv_h, d_tm.as_const<QsaTokMeta>(), 1u, true,
                                       bucket, weights, d_qg.as_const<float>() +
                                       size_t(kCtx) * qg_stride,
                                       d_k.as_const<float>() + size_t(kCtx) * k_stride,
                                       d_v.as_const<float>() + size_t(kCtx) * v_stride,
                                       d_idx.as_const<float>() + size_t(kCtx) * idx_stride,
                                       d_out_h.as<float>() + size_t(kCtx) * out_stride,
                                       d_ws_h.ptr(), ws_bytes);
        g = dev.end_capture(gs);
        exec = dev.instantiate_graph(g);
        dev.destroy_graph(g);
        std::vector<float> g1(out_stride), g2(out_stride);
        dev.launch_graph(exec, gs);
        dev.sync_stream(gs);
        dev.memcpy_d2h(g1.data(), d_out_h.as<float>() + size_t(kCtx) * out_stride, out_stride * 4);
        rollback_to(kCtx);
        dev.sync_device();
        dev.launch_graph(exec, gs);
        dev.sync_stream(gs);
        dev.memcpy_d2h(g2.data(), d_out_h.as<float>() + size_t(kCtx) * out_stride, out_stride * 4);
        dev.destroy_graph_exec(exec);
        if (gs) dev.destroy_stream(gs);
        {
            std::vector<float> ref(out_stride);
            dev.memcpy_d2h(ref.data(), d_out_v.as<float>() + size_t(kCtx) * out_stride,
                           out_stride * 4);
            const bool same_vram = hip_test::bits_equal(ref.data(), g1.data(), out_stride * 4);
            const bool replay = hip_test::bits_equal(g1.data(), g2.data(), out_stride * 4);
            std::printf("  %-11s hipGraph bucket=%u | replay=%s vs_vramonly=%s\n",
                        ember::kv_type_name(kvt), bucket, replay ? "bit-exact" : "MISMATCH",
                        same_vram ? "bit-exact" : "MISMATCH");
            check(same_vram, "captured HostTiered decode == VramOnly decode bit-exact");
            check(replay, "captured HostTiered decode replay bit-exact");
        }

        // 7. Decode timing at a fixed position: HostTiered (hot path) vs VramOnly.
        {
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
            const uint32_t pos = kCtx - 1u;
            constexpr int kReps = 50;
            auto time_pool = [&](const QsaPoolView& pv, void* ws, float* out) {
                ember::kern::qsa_forward(dev, nullptr, cfg, pv, 0u, pos, 1u, weights,
                                         d_qg.as_const<float>() + size_t(pos) * qg_stride,
                                         d_k.as_const<float>() + size_t(pos) * k_stride,
                                         d_v.as_const<float>() + size_t(pos) * v_stride,
                                         d_idx.as_const<float>() + size_t(pos) * idx_stride,
                                         out + size_t(pos) * out_stride, ws, ws_bytes);
                dev.sync_device();
                (void)hipEventRecord(ev.a, nullptr);
                for (int r = 0; r < kReps; ++r) {
                    ember::kern::qsa_forward(dev, nullptr, cfg, pv, 0u, pos, 1u, weights,
                                             d_qg.as_const<float>() + size_t(pos) * qg_stride,
                                             d_k.as_const<float>() + size_t(pos) * k_stride,
                                             d_v.as_const<float>() + size_t(pos) * v_stride,
                                             d_idx.as_const<float>() + size_t(pos) * idx_stride,
                                             out + size_t(pos) * out_stride, ws, ws_bytes);
                }
                (void)hipEventRecord(ev.b, nullptr);
                (void)hipEventSynchronize(ev.b);
                float ms = 0.0f;
                (void)hipEventElapsedTime(&ms, ev.a, ev.b);
                return double(ms) * 1000.0 / double(kReps);
            };
            const double us_fix_v = time_pool(pv_v, d_ws_v.ptr(), d_out_v.as<float>());
            const double us_fix_h = time_pool(pv_h, d_ws_h.ptr(), d_out_h.as<float>());
            std::printf("  %-11s decode M=1 @T=%u | vram %.2f us/layer | tiered %.2f us/layer "
                        "| +%.2f us (+%.1f%%) (native)\n",
                        ember::kv_type_name(kvt), kCtx, us_fix_v, us_fix_h,
                        us_fix_h - us_fix_v, 100.0 * (us_fix_h - us_fix_v) / us_fix_v);
            check(us_fix_h > 0.0, "HostTiered decode timing measured");
        }
    }
}

std::filesystem::path resolve_vec_dir(int argc, char** argv) {    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--vectors") return argv[i + 1];
    }
    for (const char* cand : {"build-qsa/vectors", "vectors", "../vectors"}) {
        if (std::filesystem::exists(std::filesystem::path(cand) / "qsa_flash.bin")) {
            return cand;
        }
    }
    throw std::runtime_error("cannot locate qsa_flash.bin; pass --vectors <dir>");
}

} // namespace

int main(int argc, char** argv) {
    try {
        bool bench_only = false;
        for (int i = 1; i < argc; ++i) {
            if (std::string(argv[i]) == "--bench-only") bench_only = true;
        }
        auto dev = Device::open(0);
        std::printf("Device: %s (arch=%s)\n", dev->info().name.c_str(),
                    dev->info().gcn_arch.c_str());

        if (!bench_only) {
            const auto vec_dir = resolve_vec_dir(argc, argv);
            run_shape_parity(*dev, vec_dir / "qsa_flash.bin", "Flash");
            run_shape_parity(*dev, vec_dir / "qsa_35b.bin", "35B");
            test_radix_tie_breaking(*dev);
            test_multislot_and_rollback(*dev, vec_dir / "qsa_flash.bin");
            test_qsa_graph_capture_parity(*dev, vec_dir / "qsa_flash.bin");
            test_host_tiered(*dev, vec_dir / "qsa_flash.bin");
        }
        bench_flash_m1(*dev);

        std::printf("\nSUMMARY: %d passed, %d failed\n", g_pass, g_fail);
        return g_fail == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        return 2;
    }
}
