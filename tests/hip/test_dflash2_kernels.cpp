// ember — DFlash2 Phase D2 GPU kernel & 5-layer forward parity tests.
//
// Run on local RX 7900 XTX via:
//   ./build/hip_test_dflash2_kernels
//
// Coverage:
//   1. dflash2_grouped_conv_f32 (prepare, finish, fused finish+RMSNorm) + 3x determinism
//   2. dflash2_qk_norm_rope_f32 (theta=1e7 & 1e4, meta_dev) + ctx_kv_write_ring_bf16 wrap
//   3. dflash2_attn_sw_f32 (is_causal=true 35B, is_causal=false Flash-Next, pos>2048 wrap, meta_dev)
//   4. dflash2_topk_candidates (M=7, V=248320, K=16, exact lowest-index tie-break) + 3x determinism
//   5. dflash2_selector_score_and_walk (VRAM GPU) vs dflash2_selector_cpu (Pinned-RAM CPU)
//      in both greedy (T=0) and stochastic (T=0.8, bit-exact token/prob match) modes
//   6. Full 5-layer synthetic DFlash2 forward pass vs ref/ember_ref/dflash2.py:
//      - 35B spec (is_causal=true, theta=1e7, q_dim==H, BF16 safetensors)
//      - Flash-Next spec (is_causal=false, theta=1e4, q_dim!=H, BF16 safetensors)
//      - FITQ t6 + plain8 draft weights loaded through DFlash2Weights::load
#include "ember/dflash2.h"
#include "ember/fitq.h"
#include "ember/kernels.h"
#include "ember/kernels_dflash2.h"
#include "ember/kernels_fitq.h"
#include "ember/kernels_gemv.h"
#include "ember/mini_json.h"
#include "ember/runtime.h"

#include "../../src/core/sha256.h"
#include "hip_test.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace ember;
using namespace ember_test;
using namespace hip_test;
namespace fs = std::filesystem;
namespace mj = ember::mjson;

namespace {

rt::Device& gpu_device() {
    static std::unique_ptr<rt::Device> dev = rt::Device::open(rt::Device::pick_best_ordinal());
    return *dev;
}

double cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double x = double(a[i]);
        const double y = double(b[i]);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

// Helper: run a DFlash2LinearWeight on GPU for M tokens (M <= 16).
void run_dflash2_linear(rt::Device& dev, rt::StreamHandle s, const DFlash2LinearWeight& w,
                        const float* d_x, float* d_y, uint32_t M,
                        float* d_fitq_xt, int8_t* d_fitq_q, float* d_fitq_amax, int32_t* d_fitq_sum) {
    if (!w.is_fitq) {
        kern::SideScale empty{};
        kern::gemv(dev, s, w.type, w.ptr, empty, d_x, kern::XKind::F32, d_y, M, w.N, w.K);
    } else {
        kern::fitq_had_in_a8(dev, s, d_x, w.K, M, w.K, w.dev_in_signs, w.rot_in,
                             d_fitq_xt, d_fitq_q, d_fitq_amax, d_fitq_sum);
        kern::FitqAct act;
        act.q = d_fitq_q;
        act.amax127 = d_fitq_amax;
        act.sum = d_fitq_sum;
        act.ld = w.K;
        kern::fitq_gemv(dev, s, w.fitq, act, d_y, M, w.N, w.K);
    }
}

// Full 5-layer DFlash2 GPU forward (context KV materialize + block forward -> H_draft[B, H])
std::vector<float> run_dflash2_gpu_forward(rt::Device& dev, const DFlash2Weights& w,
                                           const std::vector<float>& ctx_tapped, uint32_t c_ctx,
                                           const std::vector<float>& block_embeds) {
    const DFlash2Spec& sp = w.spec;
    const uint32_t H = sp.hidden_size;
    const uint32_t I = sp.intermediate_size;
    const uint32_t B = sp.block_size;
    const uint32_t q_dim = sp.q_dim();
    const uint32_t kv_dim = sp.kv_dim();
    const uint32_t hd = sp.head_dim;
    const uint32_t W_sw = sp.sliding_window;
    const uint32_t kp_out = sp.conv_proj_out_dim();
    const uint32_t max_M = std::max(B, c_ctx);
    const uint32_t max_K = std::max({sp.fc_in_dim(), H, I, q_dim});

    rt::StreamHandle s = dev.make_stream();

    // Scratch buffers
    auto d_ctx_tap = dev.alloc(uint64_t(c_ctx) * sp.fc_in_dim() * 4, "ctx_tap");
    auto d_ctx_fc = dev.alloc(uint64_t(c_ctx) * H * 4, "ctx_fc");
    auto d_ctx_h = dev.alloc(uint64_t(c_ctx) * H * 4, "ctx_h");
    auto d_ctx_k = dev.alloc(uint64_t(c_ctx) * kv_dim * 4, "ctx_k");
    auto d_ctx_v = dev.alloc(uint64_t(c_ctx) * kv_dim * 4, "ctx_v");

    std::vector<rt::DeviceBuffer> d_k_rings, d_v_rings;
    const uint64_t ring_bytes = uint64_t(W_sw) * kv_dim * sizeof(uint16_t);
    for (uint32_t i = 0; i < sp.num_hidden_layers; ++i) {
        d_k_rings.push_back(dev.alloc(ring_bytes, "k_ring"));
        d_v_rings.push_back(dev.alloc(ring_bytes, "v_ring"));
    }

    auto d_R = dev.alloc(uint64_t(B) * H * 4, "R");
    auto d_u = dev.alloc(uint64_t(B) * H * 4, "u");
    auto d_u_conv = dev.alloc(uint64_t(B) * H * 4, "u_conv");
    auto d_deltas = dev.alloc(uint64_t(B) * kp_out * 4, "deltas");
    auto d_q = dev.alloc(uint64_t(B) * q_dim * 4, "q");
    auto d_k = dev.alloc(uint64_t(B) * kv_dim * 4, "k");
    auto d_v = dev.alloc(uint64_t(B) * kv_dim * 4, "v");
    auto d_attn_out = dev.alloc(uint64_t(B) * q_dim * 4, "attn_out");
    auto d_y_sub = dev.alloc(uint64_t(B) * H * 4, "y_sub");
    auto d_gate = dev.alloc(uint64_t(B) * I * 4, "gate");
    auto d_up = dev.alloc(uint64_t(B) * I * 4, "up");
    auto d_h_out = dev.alloc(uint64_t(B) * H * 4, "h_out");

    auto d_fitq_xt = dev.alloc(uint64_t(max_M) * max_K * 4, "fitq_xt");
    auto d_fitq_q = dev.alloc(uint64_t(max_M) * max_K, "fitq_q");
    auto d_fitq_amax = dev.alloc(uint64_t(max_M) * 4, "fitq_amax");
    auto d_fitq_sum = dev.alloc(uint64_t(max_M) * 4, "fitq_sum");
    auto d_meta = dev.alloc(sizeof(kern::DFlash2SlotMeta), "slot_meta");

    dev.memcpy_h2d(d_ctx_tap.dev, ctx_tapped.data(), uint64_t(c_ctx) * sp.fc_in_dim() * 4, s);
    dev.memcpy_h2d(d_R.dev, block_embeds.data(), uint64_t(B) * H * 4, s);

    // 1. Materialize context KV ring
    if (c_ctx > 0) {
        run_dflash2_linear(dev, s, w.fc, static_cast<const float*>(d_ctx_tap.dev),
                           static_cast<float*>(d_ctx_fc.dev), c_ctx,
                           static_cast<float*>(d_fitq_xt.dev), static_cast<int8_t*>(d_fitq_q.dev),
                           static_cast<float*>(d_fitq_amax.dev), static_cast<int32_t*>(d_fitq_sum.dev));
        kern::rmsnorm_plain(dev, s, d_ctx_fc.dev, w.hidden_norm_f32, d_ctx_h.dev, c_ctx, H,
                            sp.rms_norm_eps);
        for (uint32_t i = 0; i < sp.num_hidden_layers; ++i) {
            const auto& lw = w.layers[i];
            run_dflash2_linear(dev, s, lw.k_proj, static_cast<const float*>(d_ctx_h.dev),
                               static_cast<float*>(d_ctx_k.dev), c_ctx,
                               static_cast<float*>(d_fitq_xt.dev), static_cast<int8_t*>(d_fitq_q.dev),
                               static_cast<float*>(d_fitq_amax.dev), static_cast<int32_t*>(d_fitq_sum.dev));
            run_dflash2_linear(dev, s, lw.v_proj, static_cast<const float*>(d_ctx_h.dev),
                               static_cast<float*>(d_ctx_v.dev), c_ctx,
                               static_cast<float*>(d_fitq_xt.dev), static_cast<int8_t*>(d_fitq_q.dev),
                               static_cast<float*>(d_fitq_amax.dev), static_cast<int32_t*>(d_fitq_sum.dev));
            kern::dflash2_ctx_kv_write_ring_bf16(
                dev, s, static_cast<const float*>(d_ctx_k.dev), static_cast<const float*>(d_ctx_v.dev),
                lw.k_norm_f32, static_cast<uint16_t*>(d_k_rings[i].dev),
                static_cast<uint16_t*>(d_v_rings[i].dev),
                /*meta_dev=*/nullptr, /*start_pos=*/0u, /*rope_delta=*/0, c_ctx,
                sp.num_key_value_heads, hd, sp.rope_dims(), W_sw, sp.rope_theta, sp.rms_norm_eps);
        }
    }

    kern::DFlash2SlotMeta meta;
    meta.kv_len = std::min(c_ctx, W_sw);
    meta.kv_pos = c_ctx;
    meta.rope_delta = 0;
    dev.memcpy_h2d(d_meta.dev, &meta, sizeof(meta), s);

    // 2. Run all L_d draft layers
    for (uint32_t i = 0; i < sp.num_hidden_layers; ++i) {
        const auto& lw = w.layers[i];

        // Pre-attn norm + attention_conv.prepare
        kern::rmsnorm_plain(dev, s, d_R.dev, lw.input_layernorm_f32, d_u.dev, B, H, sp.rms_norm_eps);
        run_dflash2_linear(dev, s, lw.attention_conv.kernel_projection,
                           static_cast<const float*>(d_u.dev), static_cast<float*>(d_deltas.dev), B,
                           static_cast<float*>(d_fitq_xt.dev), static_cast<int8_t*>(d_fitq_q.dev),
                           static_cast<float*>(d_fitq_amax.dev), static_cast<int32_t*>(d_fitq_sum.dev));
        kern::dflash2_grouped_conv_f32(
            dev, s, static_cast<const float*>(d_u.dev), lw.attention_conv.base_kernel_f32,
            static_cast<const float*>(d_deltas.dev), nullptr, nullptr,
            static_cast<float*>(d_u_conv.dev), 1u, B, H, sp.conv_kernel_size, sp.conv_group_size,
            /*side=*/0u, sp.rms_norm_eps);

        // Q/K/V + QK-norm + RoPE
        run_dflash2_linear(dev, s, lw.q_proj, static_cast<const float*>(d_u_conv.dev),
                           static_cast<float*>(d_q.dev), B,
                           static_cast<float*>(d_fitq_xt.dev), static_cast<int8_t*>(d_fitq_q.dev),
                           static_cast<float*>(d_fitq_amax.dev), static_cast<int32_t*>(d_fitq_sum.dev));
        run_dflash2_linear(dev, s, lw.k_proj, static_cast<const float*>(d_u_conv.dev),
                           static_cast<float*>(d_k.dev), B,
                           static_cast<float*>(d_fitq_xt.dev), static_cast<int8_t*>(d_fitq_q.dev),
                           static_cast<float*>(d_fitq_amax.dev), static_cast<int32_t*>(d_fitq_sum.dev));
        run_dflash2_linear(dev, s, lw.v_proj, static_cast<const float*>(d_u_conv.dev),
                           static_cast<float*>(d_v.dev), B,
                           static_cast<float*>(d_fitq_xt.dev), static_cast<int8_t*>(d_fitq_q.dev),
                           static_cast<float*>(d_fitq_amax.dev), static_cast<int32_t*>(d_fitq_sum.dev));

        kern::dflash2_qk_norm_rope_f32(
            dev, s, static_cast<const float*>(d_q.dev), lw.q_norm_f32, static_cast<float*>(d_q.dev),
            nullptr, static_cast<const kern::DFlash2SlotMeta*>(d_meta.dev), 0, B,
            sp.num_attention_heads, hd, sp.rope_dims(), sp.rope_theta, sp.rms_norm_eps);
        kern::dflash2_qk_norm_rope_f32(
            dev, s, static_cast<const float*>(d_k.dev), lw.k_norm_f32, static_cast<float*>(d_k.dev),
            nullptr, static_cast<const kern::DFlash2SlotMeta*>(d_meta.dev), 0, B,
            sp.num_key_value_heads, hd, sp.rope_dims(), sp.rope_theta, sp.rms_norm_eps);

        // Sliding-window attention + o_proj
        kern::dflash2_attn_sw_f32(
            dev, s, static_cast<const float*>(d_q.dev), static_cast<const float*>(d_k.dev),
            static_cast<const float*>(d_v.dev), static_cast<const uint16_t*>(d_k_rings[i].dev),
            static_cast<const uint16_t*>(d_v_rings[i].dev), static_cast<float*>(d_attn_out.dev),
            static_cast<const kern::DFlash2SlotMeta*>(d_meta.dev), 0, 0, B,
            sp.num_attention_heads, sp.num_key_value_heads, hd, W_sw, sp.is_causal);
        run_dflash2_linear(dev, s, lw.o_proj, static_cast<const float*>(d_attn_out.dev),
                           static_cast<float*>(d_y_sub.dev), B,
                           static_cast<float*>(d_fitq_xt.dev), static_cast<int8_t*>(d_fitq_q.dev),
                           static_cast<float*>(d_fitq_amax.dev), static_cast<int32_t*>(d_fitq_sum.dev));

        // Fused attention_conv.finish + residual + post_attention_layernorm!
        kern::dflash2_grouped_conv_f32(
            dev, s, static_cast<const float*>(d_y_sub.dev), lw.attention_conv.base_kernel_f32,
            static_cast<const float*>(d_deltas.dev), static_cast<float*>(d_R.dev),
            lw.post_attention_layernorm_f32, static_cast<float*>(d_u.dev), 1u, B, H,
            sp.conv_kernel_size, sp.conv_group_size, /*side=*/1u, sp.rms_norm_eps);

        // mlp_conv.prepare
        run_dflash2_linear(dev, s, lw.mlp_conv.kernel_projection,
                           static_cast<const float*>(d_u.dev), static_cast<float*>(d_deltas.dev), B,
                           static_cast<float*>(d_fitq_xt.dev), static_cast<int8_t*>(d_fitq_q.dev),
                           static_cast<float*>(d_fitq_amax.dev), static_cast<int32_t*>(d_fitq_sum.dev));
        kern::dflash2_grouped_conv_f32(
            dev, s, static_cast<const float*>(d_u.dev), lw.mlp_conv.base_kernel_f32,
            static_cast<const float*>(d_deltas.dev), nullptr, nullptr,
            static_cast<float*>(d_u_conv.dev), 1u, B, H, sp.conv_kernel_size, sp.conv_group_size,
            /*side=*/0u, sp.rms_norm_eps);

        // SwiGLU MLP
        run_dflash2_linear(dev, s, lw.gate_proj, static_cast<const float*>(d_u_conv.dev),
                           static_cast<float*>(d_gate.dev), B,
                           static_cast<float*>(d_fitq_xt.dev), static_cast<int8_t*>(d_fitq_q.dev),
                           static_cast<float*>(d_fitq_amax.dev), static_cast<int32_t*>(d_fitq_sum.dev));
        run_dflash2_linear(dev, s, lw.up_proj, static_cast<const float*>(d_u_conv.dev),
                           static_cast<float*>(d_up.dev), B,
                           static_cast<float*>(d_fitq_xt.dev), static_cast<int8_t*>(d_fitq_q.dev),
                           static_cast<float*>(d_fitq_amax.dev), static_cast<int32_t*>(d_fitq_sum.dev));
        kern::dflash2_swiglu_mul_f32(dev, s, static_cast<const float*>(d_gate.dev),
                                     static_cast<const float*>(d_up.dev),
                                     static_cast<float*>(d_gate.dev), B * I);
        run_dflash2_linear(dev, s, lw.down_proj, static_cast<const float*>(d_gate.dev),
                           static_cast<float*>(d_y_sub.dev), B,
                           static_cast<float*>(d_fitq_xt.dev), static_cast<int8_t*>(d_fitq_q.dev),
                           static_cast<float*>(d_fitq_amax.dev), static_cast<int32_t*>(d_fitq_sum.dev));

        // mlp_conv.finish + residual (fused with final norm on last layer!)
        if (i + 1u == sp.num_hidden_layers) {
            kern::dflash2_grouped_conv_f32(
                dev, s, static_cast<const float*>(d_y_sub.dev), lw.mlp_conv.base_kernel_f32,
                static_cast<const float*>(d_deltas.dev), static_cast<float*>(d_R.dev),
                w.norm_f32, static_cast<float*>(d_h_out.dev), 1u, B, H,
                sp.conv_kernel_size, sp.conv_group_size, /*side=*/1u, sp.rms_norm_eps);
        } else {
            kern::dflash2_grouped_conv_f32(
                dev, s, static_cast<const float*>(d_y_sub.dev), lw.mlp_conv.base_kernel_f32,
                static_cast<const float*>(d_deltas.dev), static_cast<float*>(d_R.dev),
                nullptr, nullptr, 1u, B, H, sp.conv_kernel_size, sp.conv_group_size,
                /*side=*/1u, sp.rms_norm_eps);
        }
    }

    std::vector<float> h_out(size_t(B) * H);
    dev.memcpy_d2h(h_out.data(), d_h_out.dev, uint64_t(B) * H * 4, s);
    dev.sync_stream(s);

    // Cleanup
    dev.free(d_ctx_tap); dev.free(d_ctx_fc); dev.free(d_ctx_h); dev.free(d_ctx_k); dev.free(d_ctx_v);
    for (auto& b : d_k_rings) dev.free(b);
    for (auto& b : d_v_rings) dev.free(b);
    dev.free(d_R); dev.free(d_u); dev.free(d_u_conv); dev.free(d_deltas);
    dev.free(d_q); dev.free(d_k); dev.free(d_v); dev.free(d_attn_out); dev.free(d_y_sub);
    dev.free(d_gate); dev.free(d_up); dev.free(d_h_out);
    dev.free(d_fitq_xt); dev.free(d_fitq_q); dev.free(d_fitq_amax); dev.free(d_fitq_sum);
    dev.free(d_meta);
    dev.destroy_stream(s);
    return h_out;
}

} // namespace

// ===========================================================================
// Test 1: dflash2_grouped_conv_f32 (prepare, finish, fused finish+RMSNorm)
// ===========================================================================
EMBER_TEST(hip_dflash2_grouped_conv) {
    rt::Device& dev = gpu_device();
    rt::StreamHandle s = dev.make_stream();

    const uint32_t n_blocks = 2, B = 8, M = n_blocks * B, H = 2048, K_conv = 2, G = 16;
    const uint32_t N_g = H / G;
    const float eps = 1e-6f;

    Rng rng(1001);
    auto h_x = rand_vec(rng, size_t(M) * H, -1.0f, 1.0f);
    auto h_base = rand_vec(rng, size_t(2) * K_conv * H, -0.5f, 0.5f);
    auto h_deltas = rand_vec(rng, size_t(M) * 2 * K_conv * N_g, -0.5f, 0.5f);
    auto h_res0 = rand_vec(rng, size_t(M) * H, -1.0f, 1.0f);
    auto h_nw = rand_vec(rng, H, 0.5f, 1.5f);

    // CPU fp64 reference
    auto ref_conv = [&](uint32_t side) {
        std::vector<float> out(size_t(M) * H, 0.0f);
        for (uint32_t row = 0; row < M; ++row) {
            const uint32_t t = row % B;
            const uint32_t max_tau = std::min(t + 1u, K_conv);
            for (uint32_t c = 0; c < H; ++c) {
                const uint32_t g = c / G;
                double acc = 0.0;
                for (uint32_t tau = 0; tau < max_tau; ++tau) {
                    const double kb = h_base[(size_t(side) * K_conv + tau) * H + c];
                    const double kd = h_deltas[((size_t(row) * 2 + side) * K_conv + tau) * N_g + g];
                    acc += (kb + kd) * double(h_x[size_t(row - tau) * H + c]);
                }
                out[size_t(row) * H + c] = float(acc);
            }
        }
        return out;
    };

    const auto ref_prep = ref_conv(0);
    const auto ref_fin_conv = ref_conv(1);
    std::vector<float> ref_res(size_t(M) * H), ref_norm(size_t(M) * H);
    for (uint32_t row = 0; row < M; ++row) {
        double sq = 0.0;
        for (uint32_t c = 0; c < H; ++c) {
            const double r = double(h_res0[size_t(row) * H + c]) + double(ref_fin_conv[size_t(row) * H + c]);
            ref_res[size_t(row) * H + c] = float(r);
            sq += r * r;
        }
        const double inv = 1.0 / std::sqrt(sq / double(H) + double(eps));
        for (uint32_t c = 0; c < H; ++c) {
            ref_norm[size_t(row) * H + c] = float(double(ref_res[size_t(row) * H + c]) * inv * double(h_nw[c]));
        }
    }

    auto d_x = dev.alloc(h_x.size() * 4, "x");
    auto d_base = dev.alloc(h_base.size() * 4, "base");
    auto d_deltas = dev.alloc(h_deltas.size() * 4, "deltas");
    auto d_res = dev.alloc(h_res0.size() * 4, "res");
    auto d_nw = dev.alloc(h_nw.size() * 4, "nw");
    auto d_out = dev.alloc(h_x.size() * 4, "out");
    dev.memcpy_h2d(d_x.dev, h_x.data(), h_x.size() * 4, s);
    dev.memcpy_h2d(d_base.dev, h_base.data(), h_base.size() * 4, s);
    dev.memcpy_h2d(d_deltas.dev, h_deltas.data(), h_deltas.size() * 4, s);
    dev.memcpy_h2d(d_nw.dev, h_nw.data(), h_nw.size() * 4, s);

    // Prepare + 3x determinism
    std::vector<float> prev_prep, got_prep(h_x.size());
    for (int rep = 0; rep < 3; ++rep) {
        kern::dflash2_grouped_conv_f32(dev, s, static_cast<const float*>(d_x.dev),
                                       static_cast<const float*>(d_base.dev),
                                       static_cast<const float*>(d_deltas.dev),
                                       nullptr, nullptr, static_cast<float*>(d_out.dev),
                                       n_blocks, B, H, K_conv, G, 0u, eps);
        dev.memcpy_d2h(got_prep.data(), d_out.dev, got_prep.size() * 4, s);
        dev.sync_stream(s);
        if (rep == 0) prev_prep = got_prep;
        else expect_true(bits_equal(prev_prep.data(), got_prep.data(), got_prep.size() * 4), "conv prep 3x det");
    }
    expect_true(cosine_sim(got_prep.data(), ref_prep.data(), got_prep.size()) >= 0.999999, "conv prep cos");

    // Fused finish + RMSNorm + 3x determinism
    std::vector<float> prev_norm, got_norm(h_x.size()), got_res(h_x.size());
    for (int rep = 0; rep < 3; ++rep) {
        dev.memcpy_h2d(d_res.dev, h_res0.data(), h_res0.size() * 4, s);
        kern::dflash2_grouped_conv_f32(dev, s, static_cast<const float*>(d_x.dev),
                                       static_cast<const float*>(d_base.dev),
                                       static_cast<const float*>(d_deltas.dev),
                                       static_cast<float*>(d_res.dev),
                                       static_cast<const float*>(d_nw.dev),
                                       static_cast<float*>(d_out.dev),
                                       n_blocks, B, H, K_conv, G, 1u, eps);
        dev.memcpy_d2h(got_norm.data(), d_out.dev, got_norm.size() * 4, s);
        dev.memcpy_d2h(got_res.data(), d_res.dev, got_res.size() * 4, s);
        dev.sync_stream(s);
        if (rep == 0) prev_norm = got_norm;
        else expect_true(bits_equal(prev_norm.data(), got_norm.data(), got_norm.size() * 4), "conv finish 3x det");
    }
    expect_true(cosine_sim(got_res.data(), ref_res.data(), got_res.size()) >= 0.999999, "conv res cos");
    expect_true(cosine_sim(got_norm.data(), ref_norm.data(), got_norm.size()) >= 0.999999, "conv norm cos");

    dev.free(d_x); dev.free(d_base); dev.free(d_deltas); dev.free(d_res); dev.free(d_nw); dev.free(d_out);
    dev.destroy_stream(s);
}

// ===========================================================================
// Test 2 & 3: QK-Norm+RoPE, Context KV Ring Wrap, Sliding-Window Attention
//             (both is_causal=true 35B and is_causal=false Flash-Next, pos > 2048)
// ===========================================================================
EMBER_TEST(hip_dflash2_attn_sw_causal_and_noncausal_wrap) {
    rt::Device& dev = gpu_device();
    rt::StreamHandle s = dev.make_stream();

    struct AttnCase {
        const char* name;
        uint32_t    n_q;
        uint32_t    n_kv;
        uint32_t    hd;
        uint32_t    W_sw;
        uint32_t    kv_pos; // > W_sw to test ring wrap-around!
        uint32_t    kv_len;
        bool        is_causal;
        float       rope_theta;
    };
    const AttnCase cases[] = {
        {"35b_causal_wrap",    16, 2, 128, 2048, 2150, 2048, true,  10000000.0f},
        {"flash_bidir_wrap",   32, 8, 128, 2048, 2300, 2048, false, 10000.0f},
        {"short_prefix_causal",16, 2, 128, 2048,   37,   37, true,  10000000.0f},
    };

    for (const auto& tc : cases) {
        const uint32_t B = 8;
        Rng rng(2000 + tc.kv_pos + (tc.is_causal ? 1 : 2));
        auto h_q = rand_vec(rng, size_t(B) * tc.n_q * tc.hd, -1.0f, 1.0f);
        auto h_k = rand_vec(rng, size_t(B) * tc.n_kv * tc.hd, -1.0f, 1.0f);
        auto h_v = rand_vec(rng, size_t(B) * tc.n_kv * tc.hd, -1.0f, 1.0f);
        auto h_qn = rand_vec(rng, tc.hd, 0.5f, 1.5f);
        auto h_kn = rand_vec(rng, tc.hd, 0.5f, 1.5f);
        auto h_kring = rand_bf16(rng, size_t(tc.W_sw) * tc.n_kv * tc.hd, -0.8f, 0.8f);
        auto h_vring = rand_bf16(rng, size_t(tc.W_sw) * tc.n_kv * tc.hd, -0.8f, 0.8f);

        auto d_q = dev.alloc(h_q.size() * 4, "q");
        auto d_k = dev.alloc(h_k.size() * 4, "k");
        auto d_v = dev.alloc(h_v.size() * 4, "v");
        auto d_qn = dev.alloc(h_qn.size() * 4, "qn");
        auto d_kn = dev.alloc(h_kn.size() * 4, "kn");
        auto d_kring = dev.alloc(h_kring.size() * 2, "kring");
        auto d_vring = dev.alloc(h_vring.size() * 2, "vring");
        auto d_out = dev.alloc(h_q.size() * 4, "out");
        auto d_meta = dev.alloc(sizeof(kern::DFlash2SlotMeta), "meta");

        kern::DFlash2SlotMeta meta{tc.kv_len, tc.kv_pos, 0, 0};
        dev.memcpy_h2d(d_meta.dev, &meta, sizeof(meta), s);
        dev.memcpy_h2d(d_q.dev, h_q.data(), h_q.size() * 4, s);
        dev.memcpy_h2d(d_k.dev, h_k.data(), h_k.size() * 4, s);
        dev.memcpy_h2d(d_v.dev, h_v.data(), h_v.size() * 4, s);
        dev.memcpy_h2d(d_qn.dev, h_qn.data(), h_qn.size() * 4, s);
        dev.memcpy_h2d(d_kn.dev, h_kn.data(), h_kn.size() * 4, s);
        dev.memcpy_h2d(d_kring.dev, h_kring.data(), h_kring.size() * 2, s);
        dev.memcpy_h2d(d_vring.dev, h_vring.data(), h_vring.size() * 2, s);

        // Apply QK-norm + RoPE on GPU using meta_dev
        kern::dflash2_qk_norm_rope_f32(dev, s, static_cast<const float*>(d_q.dev),
                                       static_cast<const float*>(d_qn.dev),
                                       static_cast<float*>(d_q.dev), nullptr,
                                       static_cast<const kern::DFlash2SlotMeta*>(d_meta.dev), 0,
                                       B, tc.n_q, tc.hd, tc.hd, tc.rope_theta, 1e-6f);
        kern::dflash2_qk_norm_rope_f32(dev, s, static_cast<const float*>(d_k.dev),
                                       static_cast<const float*>(d_kn.dev),
                                       static_cast<float*>(d_k.dev), nullptr,
                                       static_cast<const kern::DFlash2SlotMeta*>(d_meta.dev), 0,
                                       B, tc.n_kv, tc.hd, tc.hd, tc.rope_theta, 1e-6f);

        // Pull normed+roped Q/K to verify QK-norm+RoPE AND feed CPU attn reference
        std::vector<float> gpu_q(h_q.size()), gpu_k(h_k.size());
        dev.memcpy_d2h(gpu_q.data(), d_q.dev, gpu_q.size() * 4, s);
        dev.memcpy_d2h(gpu_k.data(), d_k.dev, gpu_k.size() * 4, s);

        // Run SW attention 3x for determinism
        std::vector<float> prev_out, gpu_out(h_q.size());
        for (int rep = 0; rep < 3; ++rep) {
            kern::dflash2_attn_sw_f32(
                dev, s, static_cast<const float*>(d_q.dev), static_cast<const float*>(d_k.dev),
                static_cast<const float*>(d_v.dev), static_cast<const uint16_t*>(d_kring.dev),
                static_cast<const uint16_t*>(d_vring.dev), static_cast<float*>(d_out.dev),
                static_cast<const kern::DFlash2SlotMeta*>(d_meta.dev), 0, 0,
                B, tc.n_q, tc.n_kv, tc.hd, tc.W_sw, tc.is_causal);
            dev.memcpy_d2h(gpu_out.data(), d_out.dev, gpu_out.size() * 4, s);
            dev.sync_stream(s);
            if (rep == 0) prev_out = gpu_out;
            else expect_true(bits_equal(prev_out.data(), gpu_out.data(), gpu_out.size() * 4), tc.name);
        }

        // CPU fp64 reference for QK-norm + RoPE
        auto cpu_qk_rope = [&](const std::vector<float>& in, const std::vector<float>& nw, uint32_t nh) {
            std::vector<float> out(in.size());
            const uint32_t half = tc.hd / 2;
            for (uint32_t m = 0; m < B; ++m) {
                const double pos = double(tc.kv_pos + m);
                for (uint32_t h = 0; h < nh; ++h) {
                    const size_t off = (size_t(m) * nh + h) * tc.hd;
                    double sq = 0.0;
                    for (uint32_t d = 0; d < tc.hd; ++d) sq += double(in[off + d]) * double(in[off + d]);
                    const double inv = 1.0 / std::sqrt(sq / double(tc.hd) + 1e-6);
                    std::vector<double> nv(tc.hd);
                    for (uint32_t d = 0; d < tc.hd; ++d) nv[d] = double(in[off + d]) * inv * double(nw[d]);
                    for (uint32_t j = 0; j < half; ++j) {
                        const double inv_f = std::pow(double(tc.rope_theta), -2.0 * double(j) / double(tc.hd));
                        const double ang = pos * inv_f;
                        const double c = std::cos(ang), sn = std::sin(ang);
                        out[off + j] = float(nv[j] * c - nv[j + half] * sn);
                        out[off + j + half] = float(nv[j + half] * c + nv[j] * sn);
                    }
                }
            }
            return out;
        };
        auto ref_q = cpu_qk_rope(h_q, h_qn, tc.n_q);
        auto ref_k = cpu_qk_rope(h_k, h_kn, tc.n_kv);
        expect_true(cosine_sim(gpu_q.data(), ref_q.data(), ref_q.size()) >= 0.999999, "q_norm_rope cos");
        expect_true(cosine_sim(gpu_k.data(), ref_k.data(), ref_k.size()) >= 0.999999, "k_norm_rope cos");

        // CPU fp64 reference for sliding-window GQA attention
        std::vector<float> ref_out(h_q.size(), 0.0f);
        const uint32_t gqa = tc.n_q / tc.n_kv;
        const double scale = 1.0 / std::sqrt(double(tc.hd));
        const uint32_t ctx_start = tc.kv_pos - tc.kv_len;
        for (uint32_t t = 0; t < B; ++t) {
            const uint32_t pos_q = tc.kv_pos + t;
            const uint32_t sw_start = (pos_q + 1u > tc.W_sw) ? (pos_q + 1u - tc.W_sw) : 0u;
            const uint32_t vis_start = std::max(ctx_start, sw_start);
            const uint32_t n_ctx = tc.kv_pos - vis_start;
            const uint32_t n_noise = tc.is_causal ? (t + 1u) : B;
            for (uint32_t hq = 0; hq < tc.n_q; ++hq) {
                const uint32_t hkv = hq / gqa;
                const size_t qoff = (size_t(t) * tc.n_q + hq) * tc.hd;
                std::vector<double> scores(n_ctx + n_noise);
                double smax = -1e300;
                for (uint32_t idx = 0; idx < n_ctx; ++idx) {
                    const uint32_t slot = (vis_start + idx) % tc.W_sw;
                    const size_t koff = (size_t(slot) * tc.n_kv + hkv) * tc.hd;
                    double dot = 0.0;
                    for (uint32_t d = 0; d < tc.hd; ++d) {
                        dot += double(ref_q[qoff + d]) * double(bf16_to_f32(h_kring[koff + d]));
                    }
                    scores[idx] = dot * scale;
                    smax = std::max(smax, scores[idx]);
                }
                for (uint32_t j = 0; j < n_noise; ++j) {
                    const size_t koff = (size_t(j) * tc.n_kv + hkv) * tc.hd;
                    double dot = 0.0;
                    for (uint32_t d = 0; d < tc.hd; ++d) {
                        dot += double(ref_q[qoff + d]) * double(ref_k[koff + d]);
                    }
                    scores[n_ctx + j] = dot * scale;
                    smax = std::max(smax, scores[n_ctx + j]);
                }
                double sum_e = 0.0;
                for (double& sc : scores) { sc = std::exp(sc - smax); sum_e += sc; }
                for (uint32_t d = 0; d < tc.hd; ++d) {
                    double acc = 0.0;
                    for (uint32_t idx = 0; idx < n_ctx; ++idx) {
                        const uint32_t slot = (vis_start + idx) % tc.W_sw;
                        const size_t voff = (size_t(slot) * tc.n_kv + hkv) * tc.hd;
                        acc += scores[idx] * double(bf16_to_f32(h_vring[voff + d]));
                    }
                    for (uint32_t j = 0; j < n_noise; ++j) {
                        const size_t voff = (size_t(j) * tc.n_kv + hkv) * tc.hd;
                        acc += scores[n_ctx + j] * double(h_v[voff + d]);
                    }
                    ref_out[qoff + d] = float(acc / sum_e);
                }
            }
        }
        const double cos = cosine_sim(gpu_out.data(), ref_out.data(), ref_out.size());
        expect_true(cos >= 0.99999, std::string(tc.name) + " cos=" + std::to_string(cos));

        dev.free(d_q); dev.free(d_k); dev.free(d_v); dev.free(d_qn); dev.free(d_kn);
        dev.free(d_kring); dev.free(d_vring); dev.free(d_out); dev.free(d_meta);
    }

    dev.destroy_stream(s);
}

// ===========================================================================
// Test 4: dflash2_topk_candidates (M=7, V=248320, K=16, exact ties)
// ===========================================================================
EMBER_TEST(hip_dflash2_topk_candidates) {
    rt::Device& dev = gpu_device();
    rt::StreamHandle s = dev.make_stream();

    const uint32_t M = 7, V = 248320, K = 16;
    Rng rng(4004);
    std::vector<float> h_logits(size_t(M) * V);
    for (float& v : h_logits) v = rng.uniform(-10.0f, 10.0f);
    // Inject exact ties across chunks in row 0 to test lowest-index tie-break!
    h_logits[123] = 25.0f;
    h_logits[5000] = 25.0f;
    h_logits[240000] = 25.0f;
    h_logits[7] = 25.0f;

    auto d_logits = dev.alloc(h_logits.size() * 4, "logits");
    auto d_ws = dev.alloc(kern::dflash2_topk_ws_bytes(M, V, K), "topk_ws");
    auto d_ids = dev.alloc(size_t(M) * K * 4, "ids");
    auto d_vals = dev.alloc(size_t(M) * K * 4, "vals");
    dev.memcpy_h2d(d_logits.dev, h_logits.data(), h_logits.size() * 4, s);

    std::vector<int32_t> prev_ids, got_ids(size_t(M) * K);
    std::vector<float> prev_vals, got_vals(size_t(M) * K);
    for (int rep = 0; rep < 3; ++rep) {
        kern::dflash2_topk_candidates(dev, s, static_cast<const float*>(d_logits.dev), d_ws.dev,
                                      static_cast<int32_t*>(d_ids.dev),
                                      static_cast<float*>(d_vals.dev), M, V, K);
        dev.memcpy_d2h(got_ids.data(), d_ids.dev, got_ids.size() * 4, s);
        dev.memcpy_d2h(got_vals.data(), d_vals.dev, got_vals.size() * 4, s);
        dev.sync_stream(s);
        if (rep == 0) { prev_ids = got_ids; prev_vals = got_vals; }
        else {
            expect_true(bits_equal(prev_ids.data(), got_ids.data(), got_ids.size() * 4), "topk ids 3x");
            expect_true(bits_equal(prev_vals.data(), got_vals.data(), got_vals.size() * 4), "topk vals 3x");
        }
    }

    // Verify exact match vs CPU reference
    for (uint32_t m = 0; m < M; ++m) {
        std::vector<uint32_t> idx(V);
        std::iota(idx.begin(), idx.end(), 0u);
        const float* row = h_logits.data() + size_t(m) * V;
        auto cmp = [&](uint32_t a, uint32_t b) {
            if (row[a] != row[b]) return row[a] > row[b];
            return a < b;
        };
        std::nth_element(idx.begin(), idx.begin() + K, idx.end(), cmp);
        idx.resize(K);
        std::sort(idx.begin(), idx.end(), cmp);
        for (uint32_t k = 0; k < K; ++k) {
            expect_eq_i(got_ids[size_t(m) * K + k], int64_t(idx[k]), "topk id exact");
            expect_near(got_vals[size_t(m) * K + k], row[idx[k]], 0.0, "topk val exact");
        }
    }

    dev.free(d_logits); dev.free(d_ws); dev.free(d_ids); dev.free(d_vals);
    dev.destroy_stream(s);
}

// ===========================================================================
// Test 5: Selector VRAM GPU vs Pinned-RAM CPU parity (greedy + stochastic)
// ===========================================================================
EMBER_TEST(hip_dflash2_selector_vram_vs_cpu_parity) {
    rt::Device& dev = gpu_device();
    rt::StreamHandle s = dev.make_stream();

    const uint32_t V = 4096, E = 7, K = 16, R = 256;
    Rng rng(5005);
    auto h_pred = rand_bf16(rng, size_t(V) * R, -0.5f, 0.5f);
    auto h_succ = rand_bf16(rng, size_t(V) * R, -0.5f, 0.5f);
    auto h_z = rand_vec(rng, size_t(E) * R, -1.0f, 1.0f);
    auto h_unary = rand_vec(rng, size_t(E) * K, -3.0f, 3.0f);
    std::vector<int32_t> h_cands(size_t(E) * K);
    for (uint32_t e = 0; e < E; ++e) {
        for (uint32_t c = 0; c < K; ++c) {
            h_cands[size_t(e) * K + c] = int32_t((e * 211u + c * 97u + 13u) % V);
        }
    }
    const int32_t anchor = 42;

    auto d_pred = dev.alloc(h_pred.size() * 2, "pred");
    auto d_succ = dev.alloc(h_succ.size() * 2, "succ");
    auto d_z = dev.alloc(h_z.size() * 4, "z");
    auto d_cands = dev.alloc(h_cands.size() * 4, "cands");
    auto d_unary = dev.alloc(h_unary.size() * 4, "unary");
    auto d_lat = dev.alloc(size_t(E) * K * K * 4, "lat");
    auto d_toks = dev.alloc(size_t(E) * 4, "toks");
    auto d_probs = dev.alloc(size_t(E) * K * sizeof(double), "probs");

    dev.memcpy_h2d(d_pred.dev, h_pred.data(), h_pred.size() * 2, s);
    dev.memcpy_h2d(d_succ.dev, h_succ.data(), h_succ.size() * 2, s);
    dev.memcpy_h2d(d_z.dev, h_z.data(), h_z.size() * 4, s);
    dev.memcpy_h2d(d_cands.dev, h_cands.data(), h_cands.size() * 4, s);
    dev.memcpy_h2d(d_unary.dev, h_unary.data(), h_unary.size() * 4, s);

    // 1. Greedy (T = 0.0)
    std::vector<float> gpu_lat(size_t(E) * K * K);
    std::vector<int32_t> gpu_toks(E);
    std::vector<double> gpu_probs(size_t(E) * K);

    kern::dflash2_selector_score_and_walk(
        dev, s, static_cast<const uint16_t*>(d_pred.dev), static_cast<const uint16_t*>(d_succ.dev),
        static_cast<const float*>(d_z.dev), static_cast<const int32_t*>(d_cands.dev),
        static_cast<const float*>(d_unary.dev), nullptr, anchor,
        static_cast<float*>(d_lat.dev), static_cast<int32_t*>(d_toks.dev),
        static_cast<double*>(d_probs.dev), nullptr, 0, E, K, R, V, 0.0f);
    dev.memcpy_d2h(gpu_lat.data(), d_lat.dev, gpu_lat.size() * 4, s);
    dev.memcpy_d2h(gpu_toks.data(), d_toks.dev, gpu_toks.size() * 4, s);
    dev.sync_stream(s);

    auto cpu_greedy = dflash2_selector_cpu(h_pred.data(), h_succ.data(), h_z.data(), h_cands.data(),
                                           h_unary.data(), anchor, E, K, R, V, 0.0f, nullptr,
                                           /*keep_lattice=*/true);
    expect_true(cosine_sim(gpu_lat.data(), cpu_greedy.lattice.data(), gpu_lat.size()) >= 0.999999,
                "selector lattice GPU vs CPU");
    for (uint32_t e = 0; e < E; ++e) {
        expect_eq_i(gpu_toks[e], cpu_greedy.draft_tokens[e], "selector greedy token match");
    }

    // 2. Stochastic (T = 0.8, same seed -> bit-identical tokens & close probs)
    const uint64_t seed = 0xDEADBEEF12345678ull;
    std::vector<int32_t> prev_stoks;
    for (int rep = 0; rep < 3; ++rep) {
        kern::dflash2_selector_score_and_walk(
            dev, s, static_cast<const uint16_t*>(d_pred.dev), static_cast<const uint16_t*>(d_succ.dev),
            static_cast<const float*>(d_z.dev), static_cast<const int32_t*>(d_cands.dev),
            static_cast<const float*>(d_unary.dev), nullptr, anchor,
            static_cast<float*>(d_lat.dev), static_cast<int32_t*>(d_toks.dev),
            static_cast<double*>(d_probs.dev), nullptr, seed, E, K, R, V, 0.8f);
        dev.memcpy_d2h(gpu_toks.data(), d_toks.dev, gpu_toks.size() * 4, s);
        dev.memcpy_d2h(gpu_probs.data(), d_probs.dev, gpu_probs.size() * sizeof(double), s);
        dev.sync_stream(s);
        if (rep == 0) prev_stoks = gpu_toks;
        else expect_true(bits_equal(prev_stoks.data(), gpu_toks.data(), gpu_toks.size() * 4), "selector stoch 3x");
    }

    spec::Rng crng(seed);
    auto cpu_stoch = dflash2_selector_cpu(h_pred.data(), h_succ.data(), h_z.data(), h_cands.data(),
                                          h_unary.data(), anchor, E, K, R, V, 0.8f, &crng);
    for (uint32_t e = 0; e < E; ++e) {
        expect_eq_i(gpu_toks[e], cpu_stoch.draft_tokens[e], "selector stoch token GPU==CPU");
        for (uint32_t c = 0; c < K; ++c) {
            expect_near(gpu_probs[size_t(e) * K + c],
                        cpu_stoch.proposals[e].prob_of(h_cands[size_t(e) * K + c]),
                        1e-5, "selector stoch prob GPU vs CPU");
        }
    }

    dev.free(d_pred); dev.free(d_succ); dev.free(d_z); dev.free(d_cands); dev.free(d_unary);
    dev.free(d_lat); dev.free(d_toks); dev.free(d_probs);
    dev.destroy_stream(s);
}

// ===========================================================================
// Test 6: Full 5-layer Synthetic DFlash2 Forward vs Python ref/ember_ref/dflash2.py
//         (35B BF16, Flash-Next BF16, and FITQ t6 + plain8)
// ===========================================================================
namespace {

struct SynthCaseSpec {
    std::string name;
    DFlash2Spec spec;
    bool        use_fitq = false;
    bool        fitq_t6 = true;
};

void run_full_5layer_oracle_test(const SynthCaseSpec& cs) {
    rt::Device& dev = gpu_device();
    const DFlash2Spec& sp = cs.spec;
    const fs::path dir = fs::path(EMBER_BINARY_DIR) /
                         ("dflash2_oracle_" + cs.name + "_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);

    Rng rng(9000 + sp.hidden_size + (sp.is_causal ? 1 : 2) + (cs.use_fitq ? 100 : 0));

    // Collect all fp32 tensors (dequantized exact values matching what GPU sees!) for Python oracle
    std::vector<float> oracle_bin;
    mj::Value oracle_tensors = mj::make_object();
    auto record_oracle = [&](const std::string& name, const std::vector<float>& vals,
                             std::vector<uint64_t> shape) {
        mj::Value info = mj::make_object();
        mj::set(info, "offset_f32", mj::make_int(int64_t(oracle_bin.size())));
        mj::Value shp = mj::make_array();
        for (uint64_t d : shape) shp.arr.push_back(mj::make_int(int64_t(d)));
        mj::set(info, "shape", std::move(shp));
        mj::set(oracle_tensors, name, std::move(info));
        oracle_bin.insert(oracle_bin.end(), vals.begin(), vals.end());
    };

    // Build config JSON
    mj::Value cfg = mj::make_object();
    mj::set(cfg, "num_hidden_layers", mj::make_int(sp.num_hidden_layers));
    mj::set(cfg, "hidden_size", mj::make_int(sp.hidden_size));
    mj::set(cfg, "intermediate_size", mj::make_int(sp.intermediate_size));
    mj::set(cfg, "num_attention_heads", mj::make_int(sp.num_attention_heads));
    mj::set(cfg, "num_key_value_heads", mj::make_int(sp.num_key_value_heads));
    mj::set(cfg, "head_dim", mj::make_int(sp.head_dim));
    mj::set(cfg, "vocab_size", mj::make_int(sp.vocab_size));
    mj::set(cfg, "rms_norm_eps", mj::make_real(double(sp.rms_norm_eps)));
    mj::set(cfg, "sliding_window", mj::make_int(sp.sliding_window));
    mj::set(cfg, "is_causal", mj::make_bool(sp.is_causal));
    mj::set(cfg, "rope_theta", mj::make_real(double(sp.rope_theta)));
    mj::set(cfg, "partial_rotary_factor", mj::make_real(double(sp.partial_rotary_factor)));
    mj::set(cfg, "block_size", mj::make_int(sp.block_size));
    mj::set(cfg, "mask_token_id", mj::make_int(sp.mask_token_id));
    mj::set(cfg, "conv_kernel_size", mj::make_int(sp.conv_kernel_size));
    mj::set(cfg, "conv_group_size", mj::make_int(sp.conv_group_size));
    mj::set(cfg, "selector_rank", mj::make_int(sp.selector_rank));
    mj::set(cfg, "selector_top_k", mj::make_int(sp.selector_top_k));
    mj::Value taps = mj::make_array();
    for (uint32_t l : sp.target_layer_ids) taps.arr.push_back(mj::make_int(l));
    mj::set(cfg, "target_layer_ids", std::move(taps));

    const uint32_t H = sp.hidden_size;
    const uint32_t I = sp.intermediate_size;
    const uint32_t q_dim = sp.q_dim();
    const uint32_t kv_dim = sp.kv_dim();
    const uint32_t hd = sp.head_dim;
    const uint32_t kp_out = sp.conv_proj_out_dim();

    std::string load_path;

    if (!cs.use_fitq) {
        // Write BF16 Safetensors checkpoint
        {
            std::ofstream out(dir / "config.json", std::ios::binary);
            const std::string txt = mj::canonical(cfg);
            out.write(txt.data(), std::streamsize(txt.size()));
        }
        struct StRec { std::string name; std::vector<uint64_t> shape; std::vector<uint16_t> bf16; };
        std::vector<StRec> st_recs;
        auto add_bf16 = [&](const std::string& name, std::vector<uint64_t> shape, float lo, float hi) {
            uint64_t n = 1;
            for (uint64_t d : shape) n *= d;
            auto bf = rand_bf16(rng, size_t(n), lo, hi);
            std::vector<float> f(static_cast<size_t>(n));
            for (size_t i = 0; i < size_t(n); ++i) f[i] = bf16_to_f32(bf[i]);
            record_oracle(name, f, shape);
            st_recs.push_back({name, std::move(shape), std::move(bf)});
        };

        const float sc = 0.08f;
        add_bf16("fc.weight", {H, sp.fc_in_dim()}, -sc, sc);
        add_bf16("hidden_norm.weight", {H}, 0.7f, 1.3f);
        add_bf16("norm.weight", {H}, 0.7f, 1.3f);
        for (uint32_t i = 0; i < sp.num_hidden_layers; ++i) {
            const std::string p = "layers." + std::to_string(i) + ".";
            add_bf16(p + "input_layernorm.weight", {H}, 0.7f, 1.3f);
            add_bf16(p + "post_attention_layernorm.weight", {H}, 0.7f, 1.3f);
            add_bf16(p + "attention_conv.base_kernel", {2, sp.conv_kernel_size, H}, -0.3f, 0.3f);
            add_bf16(p + "attention_conv.kernel_projection.weight", {kp_out, H}, -sc, sc);
            add_bf16(p + "mlp_conv.base_kernel", {2, sp.conv_kernel_size, H}, -0.3f, 0.3f);
            add_bf16(p + "mlp_conv.kernel_projection.weight", {kp_out, H}, -sc, sc);
            add_bf16(p + "self_attn.q_proj.weight", {q_dim, H}, -sc, sc);
            add_bf16(p + "self_attn.k_proj.weight", {kv_dim, H}, -sc, sc);
            add_bf16(p + "self_attn.v_proj.weight", {kv_dim, H}, -sc, sc);
            add_bf16(p + "self_attn.o_proj.weight", {H, q_dim}, -sc, sc);
            add_bf16(p + "self_attn.q_norm.weight", {hd}, 0.7f, 1.3f);
            add_bf16(p + "self_attn.k_norm.weight", {hd}, 0.7f, 1.3f);
            add_bf16(p + "mlp.gate_proj.weight", {I, H}, -sc, sc);
            add_bf16(p + "mlp.up_proj.weight", {I, H}, -sc, sc);
            add_bf16(p + "mlp.down_proj.weight", {H, I}, -sc, sc);
        }
        add_bf16("candidate_selector.hidden_projection.weight", {sp.selector_rank, H}, -sc, sc);
        add_bf16("candidate_selector.predecessor_codebook", {sp.vocab_size, sp.selector_rank}, -0.2f, 0.2f);
        add_bf16("candidate_selector.successor_codebook", {sp.vocab_size, sp.selector_rank}, -0.2f, 0.2f);

        mj::Value hdr = mj::make_object();
        uint64_t off = 0;
        for (const auto& r : st_recs) {
            mj::Value obj = mj::make_object();
            mj::set(obj, "dtype", mj::make_string("BF16"));
            mj::Value shp = mj::make_array();
            for (uint64_t d : r.shape) shp.arr.push_back(mj::make_int(int64_t(d)));
            mj::set(obj, "shape", std::move(shp));
            mj::Value offs = mj::make_array();
            offs.arr.push_back(mj::make_int(int64_t(off)));
            off += r.bf16.size() * 2;
            offs.arr.push_back(mj::make_int(int64_t(off)));
            mj::set(obj, "data_offsets", std::move(offs));
            mj::set(hdr, r.name, std::move(obj));
        }
        const std::string hdr_s = mj::canonical(hdr);
        const uint64_t hl = hdr_s.size();
        std::ofstream out(dir / "model.safetensors", std::ios::binary);
        out.write(reinterpret_cast<const char*>(&hl), 8);
        out.write(hdr_s.data(), std::streamsize(hdr_s.size()));
        for (const auto& r : st_recs) {
            out.write(reinterpret_cast<const char*>(r.bf16.data()), std::streamsize(r.bf16.size() * 2));
        }
        load_path = dir.string();
    } else {
        // Write FITQ .fitq checkpoint (t6 or plain8) and record exact original_basis() for Python oracle!
        struct FRec { std::string name; mj::Value meta; std::map<std::string, std::vector<uint8_t>> parts; };
        std::vector<FRec> frecs;

        auto add_exact = [&](const std::string& name, int layer, std::vector<uint64_t> shape, float lo, float hi) {
            uint64_t n = 1;
            for (uint64_t d : shape) n *= d;
            auto bf = rand_bf16(rng, size_t(n), lo, hi);
            std::vector<float> f(static_cast<size_t>(n));
            for (size_t i = 0; i < size_t(n); ++i) f[i] = bf16_to_f32(bf[i]);
            record_oracle(name, f, shape);

            mj::Value m = mj::make_object();
            mj::set(m, "kind", mj::make_string("exact"));
            mj::set(m, "layer", mj::make_int(layer));
            mj::set(m, "role", mj::make_string("exact"));
            mj::set(m, "dtype", mj::make_string("BF16"));
            mj::Value shp = mj::make_array();
            for (uint64_t d : shape) shp.arr.push_back(mj::make_int(int64_t(d)));
            mj::set(m, "shape", std::move(shp));
            std::vector<uint8_t> bytes(bf.size() * 2);
            std::memcpy(bytes.data(), bf.data(), bytes.size());
            FRec r; r.name = name; r.meta = std::move(m); r.parts["data"] = std::move(bytes);
            frecs.push_back(std::move(r));
        };

        auto add_lin = [&](const std::string& name, int layer, uint32_t N, uint32_t K) {
            if (cs.fitq_t6) {
                const uint32_t rot_in = 64u;
                const std::string sname = "DRAFT.in." + name;
                const uint32_t nw = (K + 31u) / 32u;
                std::vector<uint32_t> sign_words(nw, 0u);
                for (uint32_t i = 0; i < K; ++i) {
                    if (rng.next() & 1u) sign_words[i >> 5] |= (1u << (i & 31u));
                }
                {
                    mj::Value sm = mj::make_object();
                    mj::set(sm, "kind", mj::make_string("signs"));
                    mj::set(sm, "layer", mj::make_int(layer));
                    mj::set(sm, "role", mj::make_string("signs"));
                    mj::set(sm, "n", mj::make_int(K));
                    mj::set(sm, "block", mj::make_int(rot_in));
                    mj::Value sshp = mj::make_array();
                    sshp.arr.push_back(mj::make_int(K));
                    mj::set(sm, "shape", std::move(sshp));
                    std::vector<uint8_t> sbytes(size_t(nw) * 4);
                    std::memcpy(sbytes.data(), sign_words.data(), sbytes.size());
                    FRec sr; sr.name = sname; sr.meta = std::move(sm); sr.parts["bits"] = std::move(sbytes);
                    frecs.push_back(std::move(sr));
                }

                const fitq::CodeInfo& ci = fitq::kCodes[fitq::kT6];
                const uint64_t n_tiles = uint64_t(N / 16u) * uint64_t(K / 16u);
                std::vector<uint32_t> streams(size_t(n_tiles * ci.W));
                for (uint32_t& wv : streams) wv = uint32_t(rng.next());
                std::vector<uint16_t> s_row(N);
                for (uint32_t r = 0; r < N; ++r) s_row[r] = fitq::f32_to_f16(rng.uniform(0.01f, 0.03f));
                const float unit = 0.03125f;

                fitq::MatrixView mv;
                mv.code = fitq::kT6;
                mv.data = streams.data();
                mv.s_row = s_row.data();
                mv.in_signs = sign_words.data();
                mv.unit = unit;
                mv.N = N; mv.K = K;
                mv.rot_in = rot_in; mv.rot_out = 1;
                record_oracle(name, fitq::original_basis(mv), {N, K});

                mj::Value m = mj::make_object();
                mj::set(m, "kind", mj::make_string("packed"));
                mj::set(m, "layer", mj::make_int(layer));
                mj::set(m, "role", mj::make_string("draft"));
                mj::set(m, "code", mj::make_string("t6"));
                mj::set(m, "effort", mj::make_string("high"));
                mj::set(m, "unit", mj::make_real(double(unit)));
                mj::set(m, "centre", mj::make_real(double(ci.c256) / 256.0));
                mj::set(m, "L", mj::make_int(ci.L));
                mj::set(m, "kS", mj::make_int(ci.kS));
                mj::set(m, "V", mj::make_int(4));
                mj::set(m, "rot_in", mj::make_int(rot_in));
                mj::set(m, "rot_out", mj::make_int(1));
                mj::set(m, "sign_in", mj::make_string(sname));
                mj::Value shp = mj::make_array();
                shp.arr.push_back(mj::make_int(N));
                shp.arr.push_back(mj::make_int(K));
                mj::set(m, "shape", std::move(shp));
                FRec fr; fr.name = name; fr.meta = std::move(m);
                fr.parts["s_row"].resize(N * 2);
                std::memcpy(fr.parts["s_row"].data(), s_row.data(), N * 2);
                fr.parts["streams"].resize(streams.size() * 4);
                std::memcpy(fr.parts["streams"].data(), streams.data(), streams.size() * 4);
                frecs.push_back(std::move(fr));
            } else {
                std::vector<uint8_t> u8(size_t(N) * K);
                for (uint8_t& b : u8) b = uint8_t(rng.next() & 0xFFu);
                std::vector<uint16_t> s_row(N);
                for (uint32_t r = 0; r < N; ++r) s_row[r] = fitq::f32_to_f16(rng.uniform(0.0004f, 0.0008f));

                fitq::MatrixView mv;
                mv.code = fitq::kPlain8;
                mv.data = u8.data();
                mv.s_row = s_row.data();
                mv.N = N; mv.K = K;
                mv.rot_in = 1; mv.rot_out = 1;
                record_oracle(name, fitq::original_basis(mv), {N, K});

                mj::Value m = mj::make_object();
                mj::set(m, "kind", mj::make_string("plain8"));
                mj::set(m, "layer", mj::make_int(layer));
                mj::set(m, "role", mj::make_string("draft"));
                mj::set(m, "rot_in", mj::make_int(1));
                mj::set(m, "rot_out", mj::make_int(1));
                mj::set(m, "sign_in", mj::make_null());
                mj::Value shp = mj::make_array();
                shp.arr.push_back(mj::make_int(N));
                shp.arr.push_back(mj::make_int(K));
                mj::set(m, "shape", std::move(shp));
                FRec fr; fr.name = name; fr.meta = std::move(m);
                fr.parts["s_row"].resize(N * 2);
                std::memcpy(fr.parts["s_row"].data(), s_row.data(), N * 2);
                fr.parts["u8"] = std::move(u8);
                frecs.push_back(std::move(fr));
            }
        };

        add_lin("fc.weight", -1, H, sp.fc_in_dim());
        add_exact("hidden_norm.weight", -1, {H}, 0.7f, 1.3f);
        add_exact("norm.weight", -1, {H}, 0.7f, 1.3f);
        for (uint32_t i = 0; i < sp.num_hidden_layers; ++i) {
            const std::string p = "layers." + std::to_string(i) + ".";
            add_exact(p + "input_layernorm.weight", int(i), {H}, 0.7f, 1.3f);
            add_exact(p + "post_attention_layernorm.weight", int(i), {H}, 0.7f, 1.3f);
            add_exact(p + "attention_conv.base_kernel", int(i), {2, sp.conv_kernel_size, H}, -0.3f, 0.3f);
            add_lin(p + "attention_conv.kernel_projection.weight", int(i), kp_out, H);
            add_exact(p + "mlp_conv.base_kernel", int(i), {2, sp.conv_kernel_size, H}, -0.3f, 0.3f);
            add_lin(p + "mlp_conv.kernel_projection.weight", int(i), kp_out, H);
            add_lin(p + "self_attn.q_proj.weight", int(i), q_dim, H);
            add_lin(p + "self_attn.k_proj.weight", int(i), kv_dim, H);
            add_lin(p + "self_attn.v_proj.weight", int(i), kv_dim, H);
            add_lin(p + "self_attn.o_proj.weight", int(i), H, q_dim);
            add_exact(p + "self_attn.q_norm.weight", int(i), {hd}, 0.7f, 1.3f);
            add_exact(p + "self_attn.k_norm.weight", int(i), {hd}, 0.7f, 1.3f);
            add_lin(p + "mlp.gate_proj.weight", int(i), I, H);
            add_lin(p + "mlp.up_proj.weight", int(i), I, H);
            add_lin(p + "mlp.down_proj.weight", int(i), H, I);
        }
        add_lin("candidate_selector.hidden_projection.weight", -1, sp.selector_rank, H);
        add_exact("candidate_selector.predecessor_codebook", -1, {sp.vocab_size, sp.selector_rank}, -0.2f, 0.2f);
        add_exact("candidate_selector.successor_codebook", -1, {sp.vocab_size, sp.selector_rank}, -0.2f, 0.2f);

        auto align64 = [](uint64_t v) { return (v + 63u) & ~uint64_t(63); };
        std::sort(frecs.begin(), frecs.end(), [](const FRec& a, const FRec& b) { return a.name < b.name; });
        std::vector<uint8_t> payload;
        mj::Value tensors_obj = mj::make_object();
        mj::Value tsha_obj = mj::make_object();
        for (auto& r : frecs) {
            mj::Value parts_obj = mj::make_object();
            Sha256 th;
            for (const auto& [pname, bytes] : r.parts) {
                const uint64_t off = align64(payload.size());
                payload.resize(size_t(off), 0);
                payload.insert(payload.end(), bytes.begin(), bytes.end());
                mj::Value arr = mj::make_array();
                arr.arr.push_back(mj::make_int(int64_t(off)));
                arr.arr.push_back(mj::make_int(int64_t(bytes.size())));
                mj::set(parts_obj, pname, std::move(arr));
                th.update(bytes.data(), bytes.size());
            }
            mj::set(r.meta, "parts", std::move(parts_obj));
            mj::set(tensors_obj, r.name, std::move(r.meta));
            mj::set(tsha_obj, r.name, mj::make_string(th.final_hex()));
        }
        Sha256 wh;
        wh.update(std::string("{\"tensor_sha256\":"));
        wh.update(mj::canonical(tsha_obj));
        wh.update(std::string(",\"tensors\":"));
        wh.update(mj::canonical(tensors_obj));
        wh.update(std::string("}"));

        mj::Value names = mj::make_object();
        mj::set(names, "embedding", mj::make_string("embed_tokens"));
        mj::set(names, "experts", mj::make_string("experts"));
        mj::set(names, "head", mj::make_string("lm_head"));
        mj::set(names, "layers", mj::make_string("layers"));

        mj::Value drafter = mj::make_object();
        mj::Value dsrc = mj::make_object();
        mj::set(dsrc, "config", cfg);
        mj::set(drafter, "source", std::move(dsrc));
        mj::Value meta = mj::make_object();
        mj::set(meta, "drafter", std::move(drafter));
        mj::set(meta, "names", std::move(names));
        mj::set(meta, "signature", mj::make_string(std::string(64, '0')));
        mj::set(meta, "snapshot", mj::make_string("1.0"));
        mj::set(meta, "tensor_sha256", std::move(tsha_obj));
        mj::set(meta, "weights_sha256", mj::make_string(wh.final_hex()));

        mj::Value root = mj::make_object();
        mj::set(root, "format", mj::make_string("FITQ"));
        mj::set(root, "meta", std::move(meta));
        mj::set(root, "tensors", std::move(tensors_obj));
        mj::set(root, "version", mj::make_int(1));

        std::string hdr = mj::canonical(root);
        const std::string sig = Sha256::hex(hdr);
        const std::string tag = "\"signature\":\"";
        hdr.replace(hdr.find(tag) + tag.size(), 64, sig);
        const uint64_t Hlen = align64(16 + hdr.size()) - 16;
        hdr.append(size_t(Hlen - hdr.size()), ' ');

        const fs::path fpath = dir / "drafter.fitq";
        std::ofstream out(fpath, std::ios::binary);
        out.write("FITQ", 4);
        const uint32_t ver = 1;
        out.write(reinterpret_cast<const char*>(&ver), 4);
        out.write(reinterpret_cast<const char*>(&Hlen), 8);
        out.write(hdr.data(), std::streamsize(hdr.size()));
        out.write(reinterpret_cast<const char*>(payload.data()), std::streamsize(payload.size()));
        load_path = fpath.string();
    }

    // Inputs: c_ctx = 12 context tokens, block_size = 8
    const uint32_t c_ctx = 12;
    auto ctx_tapped = rand_vec(rng, size_t(c_ctx) * sp.fc_in_dim(), -0.5f, 0.5f);
    auto block_embeds = rand_vec(rng, size_t(sp.block_size) * H, -0.5f, 0.5f);

    // Record inputs into oracle binary + case JSON
    mj::Value case_json = cfg;
    mj::set(case_json, "weights_bin", mj::make_string((dir / "oracle_in.bin").string()));
    mj::set(case_json, "tensors", std::move(oracle_tensors));
    {
        mj::Value ci = mj::make_object();
        mj::set(ci, "offset_f32", mj::make_int(int64_t(oracle_bin.size())));
        mj::Value shp = mj::make_array();
        shp.arr.push_back(mj::make_int(c_ctx));
        shp.arr.push_back(mj::make_int(sp.fc_in_dim()));
        mj::set(ci, "shape", std::move(shp));
        mj::set(case_json, "ctx_tapped", std::move(ci));
        oracle_bin.insert(oracle_bin.end(), ctx_tapped.begin(), ctx_tapped.end());
    }
    {
        mj::Value ei = mj::make_object();
        mj::set(ei, "offset_f32", mj::make_int(int64_t(oracle_bin.size())));
        mj::Value shp = mj::make_array();
        shp.arr.push_back(mj::make_int(sp.block_size));
        shp.arr.push_back(mj::make_int(H));
        mj::set(ei, "shape", std::move(shp));
        mj::set(case_json, "block_embeds", std::move(ei));
        oracle_bin.insert(oracle_bin.end(), block_embeds.begin(), block_embeds.end());
    }
    {
        std::ofstream ob(dir / "oracle_in.bin", std::ios::binary);
        ob.write(reinterpret_cast<const char*>(oracle_bin.data()),
                 std::streamsize(oracle_bin.size() * sizeof(float)));
        std::ofstream cj(dir / "case.json", std::ios::binary);
        const std::string cjs = mj::canonical(case_json);
        cj.write(cjs.data(), std::streamsize(cjs.size()));
    }

    // Run Python oracle ref/ember_ref/dflash2.py with -I
    const fs::path oracle_out_path = dir / "oracle_out.bin";
    const std::string cmd = std::string(EMBER_VENV_PYTHON) + " -I " +
                            std::string(EMBER_SOURCE_DIR) + "/ref/ember_ref/dflash2.py "
                            "--forward-case " + (dir / "case.json").string() + " " +
                            oracle_out_path.string();
    const int rc = std::system(cmd.c_str());
    expect_eq_i(rc, 0, ("python oracle rc for " + cs.name).c_str());

    std::vector<float> ref_h(size_t(sp.block_size) * H);
    {
        std::ifstream in(oracle_out_path, std::ios::binary);
        in.read(reinterpret_cast<char*>(ref_h.data()), std::streamsize(ref_h.size() * 4));
    }

    // Load via DFlash2Weights::load and run GPU forward 3x for bitwise determinism
    DFlash2Weights w = DFlash2Weights::load(dev, load_path);
    std::vector<float> prev_h, gpu_h;
    for (int rep = 0; rep < 3; ++rep) {
        gpu_h = run_dflash2_gpu_forward(dev, w, ctx_tapped, c_ctx, block_embeds);
        if (rep == 0) prev_h = gpu_h;
        else expect_true(bits_equal(prev_h.data(), gpu_h.data(), gpu_h.size() * 4),
                         cs.name + " 3x determinism");
    }

    const double cos = cosine_sim(gpu_h.data(), ref_h.data(), ref_h.size());
    const double min_cos = cs.use_fitq ? 0.999 : 0.99999;
    std::printf("    [%s] 5-layer GPU vs Python fp32 oracle cos = %.7f (min %.5f)\n",
                cs.name.c_str(), cos, min_cos);
    expect_true(cos >= min_cos, cs.name + " cos=" + std::to_string(cos));

    fs::remove_all(dir, ec);
}

} // namespace

EMBER_TEST(hip_dflash2_full_5layer_vs_python_oracle) {
    // Case A: 35B-style (L=5, is_causal=true, theta=1e7, q_dim==H=128, BF16 safetensors)
    {
        SynthCaseSpec c;
        c.name = "35b_bf16";
        c.spec.num_hidden_layers = 5;
        c.spec.hidden_size = 128;
        c.spec.intermediate_size = 256;
        c.spec.num_attention_heads = 2;
        c.spec.num_key_value_heads = 1;
        c.spec.head_dim = 64; // q_dim = 128 == H
        c.spec.vocab_size = 64;
        c.spec.sliding_window = 64;
        c.spec.is_causal = true;
        c.spec.rope_theta = 10000000.0f;
        c.spec.block_size = 8;
        c.spec.target_layer_ids = {19, 23, 27, 31, 35};
        c.spec.conv_kernel_size = 2;
        c.spec.conv_group_size = 16;
        c.spec.selector_rank = 64;
        c.spec.selector_top_k = 16;
        run_full_5layer_oracle_test(c);
    }

    // Case B: Flash-Next-style (L=5, is_causal=false, theta=1e4, q_dim=256 != H=128, BF16 safetensors)
    {
        SynthCaseSpec c;
        c.name = "flash_bf16";
        c.spec.num_hidden_layers = 5;
        c.spec.hidden_size = 128;
        c.spec.intermediate_size = 256;
        c.spec.num_attention_heads = 4;
        c.spec.num_key_value_heads = 2;
        c.spec.head_dim = 64; // q_dim = 256 != H = 128!
        c.spec.vocab_size = 64;
        c.spec.sliding_window = 64;
        c.spec.is_causal = false;
        c.spec.rope_theta = 10000.0f;
        c.spec.block_size = 8;
        c.spec.target_layer_ids = {5, 15, 25, 35, 45};
        c.spec.conv_kernel_size = 2;
        c.spec.conv_group_size = 16;
        c.spec.selector_rank = 64;
        c.spec.selector_top_k = 16;
        run_full_5layer_oracle_test(c);
    }

    // Case C: FITQ t6 (rot_in=64, rot_out=1) 5-layer Flash-Next style
    {
        SynthCaseSpec c;
        c.name = "flash_fitq_t6";
        c.use_fitq = true;
        c.fitq_t6 = true;
        c.spec.num_hidden_layers = 5;
        c.spec.hidden_size = 128;
        c.spec.intermediate_size = 256;
        c.spec.num_attention_heads = 4;
        c.spec.num_key_value_heads = 2;
        c.spec.head_dim = 64;
        c.spec.vocab_size = 64;
        c.spec.sliding_window = 64;
        c.spec.is_causal = false;
        c.spec.rope_theta = 10000.0f;
        c.spec.block_size = 8;
        c.spec.target_layer_ids = {5, 15, 25, 35, 45};
        c.spec.conv_kernel_size = 2;
        c.spec.conv_group_size = 16;
        c.spec.selector_rank = 64;
        c.spec.selector_top_k = 16;
        run_full_5layer_oracle_test(c);
    }

    // Case D: FITQ plain8 (rot_in=1, rot_out=1) 5-layer 35B style
    {
        SynthCaseSpec c;
        c.name = "35b_fitq_plain8";
        c.use_fitq = true;
        c.fitq_t6 = false;
        c.spec.num_hidden_layers = 5;
        c.spec.hidden_size = 128;
        c.spec.intermediate_size = 256;
        c.spec.num_attention_heads = 2;
        c.spec.num_key_value_heads = 1;
        c.spec.head_dim = 64;
        c.spec.vocab_size = 64;
        c.spec.sliding_window = 64;
        c.spec.is_causal = true;
        c.spec.rope_theta = 10000000.0f;
        c.spec.block_size = 8;
        c.spec.target_layer_ids = {19, 23, 27, 31, 35};
        c.spec.conv_kernel_size = 2;
        c.spec.conv_group_size = 16;
        c.spec.selector_rank = 64;
        c.spec.selector_top_k = 16;
        run_full_5layer_oracle_test(c);
    }
}

int main() { return ember_test::run_all(); }
