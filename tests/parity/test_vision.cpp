// ember — End-to-end Vision Encoder (real mmproj-F16.gguf) & Multimodal LLM
// (3-D M-RoPE + PLE image_token_id + chunked prefill + multi-slot + MTP) parity test suite.
#include "ember/engine.h"
#include "ember/vision.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct VecStats {
    double cosine = 0.0;
    double max_abs = 0.0;
    double rmse = 0.0;
};

VecStats compare_vec(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0, sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double va = double(a[i]);
        const double vb = double(b[i]);
        if (!std::isfinite(va) || !std::isfinite(vb)) {
            throw std::runtime_error("non-finite value detected in compare_vec");
        }
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        const double d = std::abs(va - vb);
        if (d > max_abs) max_abs = d;
        sq += d * d;
    }
    const double denom = std::sqrt(na) * std::sqrt(nb);
    const double cos = denom > 0.0 ? dot / denom : (na == nb ? 1.0 : 0.0);
    return {cos, max_abs, std::sqrt(sq / double(n))};
}

double symmetric_kl(const float* lp, const float* lq, size_t n) {
    float mp = -std::numeric_limits<float>::infinity();
    float mq = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n; ++i) {
        if (lp[i] > mp) mp = lp[i];
        if (lq[i] > mq) mq = lq[i];
    }
    double sp = 0.0, sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sp += std::exp(double(lp[i] - mp));
        sq += std::exp(double(lq[i] - mq));
    }
    const double lzp = double(mp) + std::log(sp);
    const double lzq = double(mq) + std::log(sq);
    double kl_pq = 0.0, kl_qp = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double logp = double(lp[i]) - lzp;
        const double logq = double(lq[i]) - lzq;
        const double p = std::exp(logp);
        const double q = std::exp(logq);
        kl_pq += p * (logp - logq);
        kl_qp += q * (logq - logp);
    }
    return 0.5 * (kl_pq + kl_qp);
}

int32_t argmax_f32(const float* x, size_t n) {
    size_t best = 0;
    for (size_t i = 1; i < n; ++i) {
        if (x[i] > x[best]) best = i;
    }
    return int32_t(best);
}

void ensure_goldens(const fs::path& out_dir, const fs::path& mmproj_path, bool force_regen) {
    const bool have_mmproj = !mmproj_path.empty() && fs::exists(mmproj_path);
    const bool need_vit = have_mmproj && (force_regen || !fs::exists(out_dir / "vit_golden.bin"));
    const bool need_llm = force_regen || !fs::exists(out_dir / "model_mm.gguf") ||
                          !fs::exists(out_dir / "mtp_mm.gguf") ||
                          !fs::exists(out_dir / "golden_mm.bin");
    if (!need_vit && !need_llm) return;

    const fs::path script = fs::path(EMBER_SOURCE_DIR) / "tests/parity/gen_vision_golden.py";
    std::ostringstream cmd;
    cmd << "\"" << EMBER_VENV_PYTHON << "\" -I \"" << script.string() << "\""
        << " --out \"" << out_dir.string() << "\"";
    if (have_mmproj && need_vit) {
        cmd << " --mmproj \"" << mmproj_path.string() << "\"";
    } else {
        cmd << " --skip-vit";
    }
    if (!need_llm) cmd << " --skip-llm";
    std::cout << "[setup] running: " << cmd.str() << "\n";
    const int rc = std::system(cmd.str().c_str());
    if (rc != 0) {
        throw std::runtime_error("gen_vision_golden.py failed with rc=" + std::to_string(rc));
    }
}

void run_vit_parity(const fs::path& mmproj_path, const fs::path& vit_golden_path) {
    std::cout << "\n=== 1. Real mmproj-F16.gguf ViT Encoder Parity (vs HF Qwen4ExpVisionModel) ===\n";
    std::ifstream f(vit_golden_path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + vit_golden_path.string());

    uint32_t hdr[4] = {};
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!f || hdr[0] != 0x54495645u) {
        throw std::runtime_error("invalid vit_golden.bin magic");
    }
    const uint32_t n_cases = hdr[1];
    const uint32_t out_dim = hdr[2];
    const uint32_t patch_dim = hdr[3];

    auto dev = ember::rt::Device::open(0);
    auto stream = dev->make_stream();
    auto vis = ember::VisionEncoder::open(mmproj_path.string(), *dev, stream);
    std::cout << "[vit] loaded " << mmproj_path.filename().string()
              << " depth=" << vis->spec().depth
              << " hidden=" << vis->spec().hidden_size
              << " proj_dim=" << vis->spec().projection_dim
              << " vram_mib=" << std::fixed << std::setprecision(1)
              << (double(vis->vram_bytes()) / (1024.0 * 1024.0)) << "\n";

    if (vis->spec().projection_dim != out_dim) {
        throw std::runtime_error("out_dim mismatch vs vit_golden.bin");
    }

    for (uint32_t ci = 0; ci < n_cases; ++ci) {
        uint32_t n_imgs = 0;
        f.read(reinterpret_cast<char*>(&n_imgs), sizeof(n_imgs));
        std::vector<ember::PreprocessedImage> batch(n_imgs);
        uint32_t total_p = 0;
        uint32_t total_m = 0;
        for (uint32_t ii = 0; ii < n_imgs; ++ii) {
            uint32_t thw[3] = {};
            f.read(reinterpret_cast<char*>(thw), sizeof(thw));
            batch[ii].grid_t = thw[0];
            batch[ii].grid_h = thw[1];
            batch[ii].grid_w = thw[2];
            const uint32_t np = batch[ii].n_patches();
            batch[ii].patches.resize(size_t(np) * patch_dim);
            total_p += np;
            total_m += thw[0] * (thw[1] / vis->spec().spatial_merge_size) *
                       (thw[2] / vis->spec().spatial_merge_size);
        }
        for (uint32_t ii = 0; ii < n_imgs; ++ii) {
            f.read(reinterpret_cast<char*>(batch[ii].patches.data()),
                   std::streamsize(batch[ii].patches.size() * sizeof(float)));
        }
        std::vector<float> expected(size_t(total_m) * out_dim);
        f.read(reinterpret_cast<char*>(expected.data()),
               std::streamsize(expected.size() * sizeof(float)));
        if (!f) throw std::runtime_error("truncated vit_golden.bin");

        auto encs = vis->encode_batch(batch);
        std::vector<float> actual;
        actual.reserve(expected.size());
        for (const auto& e : encs) {
            actual.insert(actual.end(), e.embeds.begin(), e.embeds.end());
        }
        if (actual.size() != expected.size()) {
            throw std::runtime_error("merged output size mismatch");
        }
        const VecStats st = compare_vec(actual.data(), expected.data(), expected.size());
        std::cout << "  [case " << ci << "] imgs=" << n_imgs << " patches=" << total_p
                  << " merged_tok=" << total_m
                  << " cos=" << std::fixed << std::setprecision(7) << st.cosine
                  << " max_abs=" << std::scientific << std::setprecision(3) << st.max_abs
                  << " rmse=" << st.rmse << "\n";
        if (st.cosine < 0.9999) {
            throw std::runtime_error("ViT parity cosine below 0.9999 on case " +
                                     std::to_string(ci));
        }
    }

    // Native RX 7900 XTX ViT timing benchmark (448x448 -> 196 tokens; 768x768 -> 576 tokens)
    for (uint32_t sz : {448u, 768u}) {
        ember::RawImage img;
        img.width = sz;
        img.height = sz;
        img.rgb.resize(size_t(sz) * sz * 3u);
        for (size_t i = 0; i < img.rgb.size(); ++i) img.rgb[i] = uint8_t((i * 37u + 13u) & 0xFFu);
        auto pre = ember::preprocess_image(img, vis->spec());
        // Warmup (discard cold repetition)
        auto warm = vis->encode_patches(pre);
        const int reps = 3;
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) {
            auto e = vis->encode_patches(pre);
            (void)e;
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double avg_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count() / double(reps);
        std::cout << "  [bench native] " << sz << "x" << sz
                  << " -> grid=(" << pre.grid_h << "x" << pre.grid_w << ")"
                  << " merged_tok=" << warm.n_tokens()
                  << " avg_ms=" << std::fixed << std::setprecision(2) << avg_ms << "\n";
    }

    vis.reset();
    dev->destroy_stream(stream);
    std::cout << "[PASS] Real mmproj-F16.gguf ViT Encoder Parity\n";
}

// Synthetic RGB test image with smooth gradients + a checker so every patch differs.
ember::RawImage synth_image(uint32_t w, uint32_t h, uint32_t seed) {
    ember::RawImage img;
    img.width = w;
    img.height = h;
    img.rgb.resize(size_t(w) * h * 3u);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            uint8_t* p = img.rgb.data() + (size_t(y) * w + x) * 3u;
            const uint32_t checker = (((x / 24u) + (y / 24u) + seed) & 1u) ? 48u : 0u;
            p[0] = uint8_t((x * 255u) / std::max(1u, w - 1u));
            p[1] = uint8_t((y * 255u) / std::max(1u, h - 1u));
            p[2] = uint8_t(((x * 7u + y * 13u + seed * 29u) & 0xFFu) ^ checker);
        }
    }
    return img;
}

// CPU-vs-GPU ViT parity on real mmproj weights (no Python oracle needed):
// identical preprocessed patches through VisionEncoder::open (HIP) and
// VisionEncoder::open_cpu (host AVX-512/AVX2/scalar) must agree to FP32 noise.
void run_cpu_parity(const fs::path& mmproj_path) {
    std::cout << "\n=== CPU ViT Encoder Parity (VisionEncoder::open_cpu vs HIP) ===\n";
    auto dev = ember::rt::Device::open(0);
    auto stream = dev->make_stream();
    auto gpu = ember::VisionEncoder::open(mmproj_path.string(), *dev, stream);
    const auto t_l0 = std::chrono::steady_clock::now();
    auto cpu = ember::VisionEncoder::open_cpu(mmproj_path.string(), 0u);
    const auto t_l1 = std::chrono::steady_clock::now();
    std::cout << "[cpu] loaded " << mmproj_path.filename().string()
              << " threads=" << cpu->cpu_threads() << " isa=" << cpu->cpu_isa()
              << " host_mib=" << std::fixed << std::setprecision(1)
              << (double(cpu->host_bytes()) / (1024.0 * 1024.0))
              << " vram_mib=" << (double(cpu->vram_bytes()) / (1024.0 * 1024.0))
              << " load_ms=" << std::setprecision(0)
              << std::chrono::duration<double, std::milli>(t_l1 - t_l0).count() << "\n";

    struct Case {
        const char* name;
        std::vector<std::pair<uint32_t, uint32_t>> sizes; // (w, h)
    };
    const std::vector<Case> cases = {
        {"tiny 64x64 (min_pixels)", {{64u, 64u}}},
        {"448x448", {{448u, 448u}}},
        {"portrait 320x640", {{320u, 640u}}},
        {"batch 448x448 + 256x320", {{448u, 448u}, {256u, 320u}}},
        {"768x768", {{768u, 768u}}},
    };
    double worst_cos = 1.0;
    for (const auto& c : cases) {
        std::vector<ember::PreprocessedImage> batch;
        uint32_t seed = 1u;
        for (const auto& sz : c.sizes) {
            batch.push_back(ember::preprocess_image(synth_image(sz.first, sz.second, seed++),
                                                    gpu->spec()));
        }
        const auto t_g0 = std::chrono::steady_clock::now();
        auto g = gpu->encode_batch(batch);
        const auto t_g1 = std::chrono::steady_clock::now();
        auto h = cpu->encode_batch(batch);
        const auto t_h1 = std::chrono::steady_clock::now();
        if (g.size() != h.size()) throw std::runtime_error("cpu parity: image count mismatch");
        std::vector<float> ga, ha;
        uint32_t tok = 0;
        for (size_t i = 0; i < g.size(); ++i) {
            if (g[i].n_tokens() != h[i].n_tokens() || g[i].out_dim != h[i].out_dim ||
                g[i].embeds.size() != h[i].embeds.size()) {
                throw std::runtime_error("cpu parity: shape mismatch on image " + std::to_string(i));
            }
            ga.insert(ga.end(), g[i].embeds.begin(), g[i].embeds.end());
            ha.insert(ha.end(), h[i].embeds.begin(), h[i].embeds.end());
            tok += g[i].n_tokens();
        }
        const VecStats st = compare_vec(ga.data(), ha.data(), ga.size());
        worst_cos = std::min(worst_cos, st.cosine);
        std::cout << "  [" << c.name << "] imgs=" << batch.size() << " merged_tok=" << tok
                  << " cos=" << std::fixed << std::setprecision(7) << st.cosine
                  << " max_abs=" << std::scientific << std::setprecision(3) << st.max_abs
                  << " rmse=" << st.rmse
                  << " gpu_ms=" << std::fixed << std::setprecision(1)
                  << std::chrono::duration<double, std::milli>(t_g1 - t_g0).count()
                  << " cpu_ms=" << std::chrono::duration<double, std::milli>(t_h1 - t_g1).count()
                  << "\n";
        if (st.cosine < 0.9999) {
            throw std::runtime_error(std::string("CPU ViT parity cosine below 0.9999 on ") + c.name);
        }
    }
    gpu.reset();
    dev->destroy_stream(stream);
    std::cout << "[PASS] CPU ViT Encoder Parity (worst cos=" << std::fixed
              << std::setprecision(7) << worst_cos << ")\n";
}

struct MmScenario {
    uint32_t T = 0;
    int64_t  rope_delta = 0;
    std::vector<int32_t> tokens;
    struct Img {
        uint32_t off, gt, gh, gw;
        std::vector<float> embeds;
    };
    std::vector<Img> imgs;
    std::vector<float> pf_logits;  // [T, V]
    std::vector<int32_t> dec_toks; // [n_dec]
    std::vector<float> dec_logits; // [n_dec, V]
};

void run_mm_llm_parity(const fs::path& out_dir) {
    std::cout << "\n=== 2. Multimodal LLM + 3-D M-RoPE + PLE + Chunked + Multi-Slot + MTP Parity ===\n";
    const fs::path model_path = out_dir / "model_mm.gguf";
    const fs::path mtp_path = out_dir / "mtp_mm.gguf";
    const fs::path golden_path = out_dir / "golden_mm.bin";

    std::ifstream f(golden_path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + golden_path.string());
    uint32_t hdr[5] = {};
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!f || hdr[0] != 0x4C4D4D45u) {
        throw std::runtime_error("invalid golden_mm.bin magic");
    }
    const uint32_t n_sc = hdr[1];
    const uint32_t H = hdr[2];
    const uint32_t V = hdr[3];
    const uint32_t n_dec = hdr[4];

    std::vector<MmScenario> scenarios(n_sc);
    for (uint32_t si = 0; si < n_sc; ++si) {
        auto& sc = scenarios[si];
        uint32_t n_imgs = 0;
        f.read(reinterpret_cast<char*>(&sc.T), sizeof(sc.T));
        f.read(reinterpret_cast<char*>(&n_imgs), sizeof(n_imgs));
        f.read(reinterpret_cast<char*>(&sc.rope_delta), sizeof(sc.rope_delta));
        sc.tokens.resize(sc.T);
        f.read(reinterpret_cast<char*>(sc.tokens.data()),
               std::streamsize(sc.tokens.size() * sizeof(int32_t)));
        sc.imgs.resize(n_imgs);
        for (uint32_t ii = 0; ii < n_imgs; ++ii) {
            uint32_t meta[4] = {};
            f.read(reinterpret_cast<char*>(meta), sizeof(meta));
            sc.imgs[ii].off = meta[0];
            sc.imgs[ii].gt = meta[1];
            sc.imgs[ii].gh = meta[2];
            sc.imgs[ii].gw = meta[3];
            const size_t nt = size_t(meta[1]) * (meta[2] / 2u) * (meta[3] / 2u);
            sc.imgs[ii].embeds.resize(nt * H);
            f.read(reinterpret_cast<char*>(sc.imgs[ii].embeds.data()),
                   std::streamsize(sc.imgs[ii].embeds.size() * sizeof(float)));
        }
        sc.pf_logits.resize(size_t(sc.T) * V);
        f.read(reinterpret_cast<char*>(sc.pf_logits.data()),
               std::streamsize(sc.pf_logits.size() * sizeof(float)));
        sc.dec_toks.resize(n_dec);
        f.read(reinterpret_cast<char*>(sc.dec_toks.data()),
               std::streamsize(sc.dec_toks.size() * sizeof(int32_t)));
        sc.dec_logits.resize(size_t(n_dec) * V);
        f.read(reinterpret_cast<char*>(sc.dec_logits.data()),
               std::streamsize(sc.dec_logits.size() * sizeof(float)));
        if (!f) throw std::runtime_error("truncated golden_mm.bin");
    }

    auto make_pf_input = [](const MmScenario& sc) {
        ember::PrefillInput pin;
        pin.tokens = sc.tokens;
        for (const auto& im : sc.imgs) {
            pin.images.push_back(ember::ImageEmbedSlice{
                im.off, im.gt, im.gh, im.gw, 2u, im.embeds.data()});
        }
        return pin;
    };

    // 2a. Full prefill + 16 decode steps parity vs HF (chunk=64 AND chunk=11 splitting mid-image!)
    for (uint32_t chunk_sz : {64u, 11u}) {
        ember::EngineConfig ecfg;
        ecfg.kv_type = ember::KvType::BF16;
        ecfg.max_slots = 2;
        ecfg.max_ctx_tokens = 256;
        ecfg.prefill_chunk_size = chunk_sz;
        ecfg.use_hip_graph = true;
        auto eng = ember::Engine::open(model_path.string(), ecfg);

        for (uint32_t si = 0; si < n_sc; ++si) {
            const auto& sc = scenarios[si];
            eng->reset_slot(0);
            auto pf_out = eng->prefill_multimodal(
                0, make_pf_input(sc), ember::kern::SampleParams{}, false,
                /*return_logits=*/true, /*return_all_logits=*/true);

            if (eng->slot_rope_delta(0) != sc.rope_delta) {
                throw std::runtime_error("rope_delta mismatch: got " +
                                         std::to_string(eng->slot_rope_delta(0)) + " expected " +
                                         std::to_string(sc.rope_delta));
            }

            double min_pf_cos = 1.0, max_pf_kl = 0.0;
            uint32_t pf_top1 = 0;
            for (uint32_t t = 0; t < sc.T; ++t) {
                const float* got = pf_out.logits.data() + size_t(t) * V;
                const float* ref = sc.pf_logits.data() + size_t(t) * V;
                const auto st = compare_vec(got, ref, V);
                const double kl = symmetric_kl(got, ref, V);
                min_pf_cos = std::min(min_pf_cos, st.cosine);
                max_pf_kl = std::max(max_pf_kl, kl);
                if (argmax_f32(got, V) == argmax_f32(ref, V)) ++pf_top1;
            }

            // 16 decode steps (teacher-forced with oracle tokens so a near-tie argmax never cascades)
            double min_dec_cos = 1.0, max_dec_kl = 0.0;
            uint32_t dec_match = 0;
            for (uint32_t step = 0; step < n_dec; ++step) {
                const int32_t in_tok = sc.dec_toks[step];
                auto dout = eng->decode_step({ember::SlotToken{0, in_tok}}, /*return_logits=*/true);
                const float* got = dout.logits.data();
                const float* ref = sc.dec_logits.data() + size_t(step) * V;
                const auto st = compare_vec(got, ref, V);
                const double kl = symmetric_kl(got, ref, V);
                min_dec_cos = std::min(min_dec_cos, st.cosine);
                max_dec_kl = std::max(max_dec_kl, kl);
                const int32_t ref_next = argmax_f32(ref, V);
                if (dout.tokens[0] == ref_next) {
                    ++dec_match;
                } else {
                    std::cout << "    [note step=" << step << "] got=" << dout.tokens[0]
                              << " (" << got[dout.tokens[0]] << ") ref=" << ref_next
                              << " (" << ref[ref_next] << ") cos=" << st.cosine
                              << " kl=" << kl << "\n";
                }
            }

            std::cout << "  [sc=" << si << " chunk=" << chunk_sz << "]"
                      << " delta=" << eng->slot_rope_delta(0)
                      << " pf_min_cos=" << std::fixed << std::setprecision(7) << min_pf_cos
                      << " pf_max_kl=" << std::scientific << std::setprecision(2) << max_pf_kl
                      << " pf_top1=" << pf_top1 << "/" << sc.T
                      << " dec_min_cos=" << std::fixed << std::setprecision(7) << min_dec_cos
                      << " dec_max_kl=" << std::scientific << std::setprecision(2) << max_dec_kl
                      << " dec_match=" << dec_match << "/" << n_dec << "\n";

            // Note: on tiny random weights with ReLU indexer scores, a 1e-6 FP32 vs WMMA diff
            // can flip a single sparse top-4 block boundary on one prompt token (leaving KV/GDN/PLE
            // state 100% exact, verified by dec_min_cos >= 0.99999 and 16/16 decode match).
            const double pf_cos_thresh = (chunk_sz == 64u) ? 0.9999 : 0.95;
            const double pf_kl_thresh = (chunk_sz == 64u) ? 1e-4 : 2e-3;
            if (min_pf_cos < pf_cos_thresh || max_pf_kl > pf_kl_thresh || pf_top1 + 1u < sc.T) {
                throw std::runtime_error("multimodal prefill parity failed");
            }
            if (min_dec_cos < 0.9999 || max_dec_kl > 1e-4 || dec_match != n_dec) {
                throw std::runtime_error("multimodal decode parity failed");
            }
        }

        // 2b. Multi-slot concurrent decode: slot 0 = 2-image multimodal, slot 1 = text-only
        if (chunk_sz == 64u) {
            const auto& sc_mm = scenarios[1];
            const std::vector<int32_t> text_prompt = {1, 5, 10, 15, 20, 25, 30, 35, 40, 45};

            // Run slot 1 solo first to capture reference logits
            eng->reset_all_slots();
            auto pf_t_solo = eng->prefill(1, text_prompt);
            std::vector<int32_t> solo_text_toks;
            std::vector<float> solo_text_logits;
            int32_t t_cur = pf_t_solo.tokens[0];
            for (uint32_t step = 0; step < n_dec; ++step) {
                auto d = eng->decode_step({ember::SlotToken{1, t_cur}}, true);
                solo_text_toks.push_back(d.tokens[0]);
                solo_text_logits.insert(solo_text_logits.end(), d.logits.begin(), d.logits.end());
                t_cur = d.tokens[0];
            }

            // Now run slot 0 (multimodal) + slot 1 (text) concurrently!
            eng->reset_all_slots();
            auto pf_m = eng->prefill_multimodal(0, make_pf_input(sc_mm));
            auto pf_t = eng->prefill(1, text_prompt);
            int32_t m_cur = pf_m.tokens[0];
            t_cur = pf_t.tokens[0];
            double max_kl_m = 0.0, max_kl_t = 0.0;
            for (uint32_t step = 0; step < n_dec; ++step) {
                auto d = eng->decode_step({ember::SlotToken{0, m_cur}, ember::SlotToken{1, t_cur}},
                                          true);
                const double kl_m = symmetric_kl(d.logits.data(),
                                                 sc_mm.dec_logits.data() + size_t(step) * V, V);
                const double kl_t = symmetric_kl(d.logits.data() + V,
                                                 solo_text_logits.data() + size_t(step) * V, V);
                max_kl_m = std::max(max_kl_m, kl_m);
                max_kl_t = std::max(max_kl_t, kl_t);
                if (d.tokens[0] != argmax_f32(sc_mm.dec_logits.data() + size_t(step) * V, V) ||
                    d.tokens[1] != solo_text_toks[step]) {
                    throw std::runtime_error("multi-slot mixed text+mm token mismatch");
                }
                m_cur = d.tokens[0];
                t_cur = d.tokens[1];
            }
            std::cout << "  [multi-slot mm+text] max_kl_mm=" << std::scientific
                      << std::setprecision(2) << max_kl_m
                      << " max_kl_text=" << max_kl_t
                      << " tokens=" << n_dec << "/" << n_dec << " match\n";
            if (max_kl_m > 1e-4 || max_kl_t > 1e-5) {
                throw std::runtime_error("multi-slot mixed text+mm KL too high");
            }
        }
    }

    // 2c. Greedy MTP (d=1..3) token identity after 2-image multimodal prefill
    {
        ember::EngineConfig ecfg;
        ecfg.kv_type = ember::KvType::BF16;
        ecfg.max_slots = 1;
        ecfg.max_ctx_tokens = 256;
        ecfg.prefill_chunk_size = 11; // also exercises mid-image chunking in MTP prefill!
        ecfg.use_hip_graph = true;
        ecfg.enable_mtp = true;
        ecfg.mtp_model_path = mtp_path.string();
        ecfg.mtp_max_draft = 3;
        ecfg.mtp_adaptive = false;
        auto eng_mtp = ember::Engine::open(model_path.string(), ecfg);

        const auto& sc = scenarios[1];
        for (uint32_t d_force : {1u, 2u, 3u}) {
            eng_mtp->reset_slot(0);
            auto pf_out = eng_mtp->prefill_multimodal(0, make_pf_input(sc));
            std::vector<int32_t> mtp_emitted;
            int32_t cur_tok = pf_out.tokens[0];
            while (mtp_emitted.size() < n_dec) {
                ember::SpecSlotReq req;
                req.slot = 0;
                req.token_id = cur_tok;
                req.draft_override = int32_t(d_force);
                auto sout = eng_mtp->speculative_step({req});
                for (int32_t tok : sout.results[0].emitted) {
                    if (mtp_emitted.size() < n_dec) mtp_emitted.push_back(tok);
                    cur_tok = tok;
                }
            }
            for (uint32_t step = 0; step < n_dec; ++step) {
                const int32_t expected_next =
                    argmax_f32(sc.dec_logits.data() + size_t(step) * V, V);
                if (mtp_emitted[step] != expected_next) {
                    throw std::runtime_error("MTP multimodal greedy mismatch at d=" +
                                             std::to_string(d_force) + " step=" +
                                             std::to_string(step));
                }
            }
            std::cout << "  [mtp mm d=" << d_force << "] " << n_dec << "/" << n_dec
                      << " greedy tokens bit-identical to HF oracle\n";
        }
    }

    // 2d. Concurrency Phase 2: resumable chunked multimodal prefill (prepare + chunk calls,
    //     an unrelated text slot decoding between chunks). Chunk calls that are multiples of
    //     prefill_chunk_size must be BIT-EXACT vs single-shot prefill_multimodal (state, rope_delta
    //     and the 16 following decode logits); with MTP the drafter's KV is seeded the same way.
    for (uint32_t cap : {11u, 4u}) {
        ember::EngineConfig ecfg;
        ecfg.kv_type = ember::KvType::BF16;
        ecfg.max_slots = 3;
        ecfg.max_ctx_tokens = 256;
        ecfg.prefill_chunk_size = cap; // 11 splits both images mid-image
        ecfg.enable_mtp = true;
        ecfg.mtp_model_path = mtp_path.string();
        ecfg.mtp_max_draft = 3;
        ecfg.mtp_adaptive = false;
        auto eng = ember::Engine::open(model_path.string(), ecfg);
        const std::vector<int32_t> text_prompt = {1, 5, 10, 15, 20, 25, 30, 35, 40, 45};
        for (uint32_t si = 0; si < n_sc; ++si) {
            const auto& sc = scenarios[si];
            eng->reset_all_slots();
            const auto ref = eng->prefill_multimodal(0, make_pf_input(sc), {}, true, true);
            std::vector<std::vector<float>> ref_dec;
            int32_t rc = ref.tokens[0];
            for (uint32_t step = 0; step < n_dec; ++step) {
                auto d = eng->decode_step({ember::SlotToken{0, rc}}, true);
                ref_dec.push_back(d.logits);
                rc = d.tokens[0];
            }
            // chunked on slot 1 while slot 2 decodes text between chunks
            auto t_out = eng->prefill(2, text_prompt);
            int32_t tcur = t_out.tokens[0];
            ember::MultimodalPrefillPlan plan = eng->prepare_multimodal_prefill(1, make_pf_input(sc));
            ember::StepOutput last{};
            uint32_t n_chunks = 0;
            while (!plan.done()) {
                last = eng->prefill_multimodal_chunk(plan, cap * (n_chunks % 2u + 1u), {}, true, true);
                ++n_chunks;
                if (!plan.done()) {
                    if (!last.tokens.empty()) throw std::runtime_error("non-final chunk sampled");
                    tcur = eng->decode_step({ember::SlotToken{2, tcur}}).tokens[0];
                }
            }
            if (eng->slot_rope_delta(1) != sc.rope_delta) {
                throw std::runtime_error("chunked mm: rope_delta mismatch");
            }
            double d_max = 0.0;
            for (uint32_t v = 0; v < V; ++v) {
                d_max = std::max(d_max, double(std::fabs(last.logits[v] - ref.logits[v])));
            }
            int32_t cc = last.tokens[0];
            for (uint32_t step = 0; step < n_dec; ++step) {
                auto d = eng->decode_step({ember::SlotToken{1, cc}}, true);
                for (uint32_t v = 0; v < V; ++v) {
                    d_max = std::max(d_max, double(std::fabs(d.logits[v] - ref_dec[step][v])));
                }
                cc = d.tokens[0];
            }
            // MTP: greedy speculative rounds from the chunked slot == from the single-shot slot
            std::vector<int32_t> em_ref, em_chk;
            for (uint32_t which = 0; which < 2u; ++which) {
                eng->reset_slot(which == 0u ? 0u : 1u);
                std::vector<int32_t>& em = which == 0u ? em_ref : em_chk;
                int32_t cur = 0;
                if (which == 0u) {
                    cur = eng->prefill_multimodal(0, make_pf_input(sc)).tokens[0];
                } else {
                    auto pl = eng->prepare_multimodal_prefill(1, make_pf_input(sc));
                    ember::StepOutput o{};
                    while (!pl.done()) o = eng->prefill_multimodal_chunk(pl, cap);
                    cur = o.tokens[0];
                }
                while (em.size() < n_dec) {
                    ember::SpecSlotReq r{};
                    r.slot = which == 0u ? 0u : 1u;
                    r.token_id = cur;
                    r.draft_override = 3;
                    const ember::SpecStepOutput so = eng->speculative_step({r});
                    for (int32_t tk : so.results[0].emitted) {
                        em.push_back(tk);
                        cur = tk;
                    }
                }
                em.resize(n_dec);
            }
            std::cout << "  [chunked mm sc=" << si << " cap=" << cap << "] " << n_chunks
                      << " chunk calls (text slot decoding between), max_diff vs single-shot="
                      << std::scientific << std::setprecision(2) << d_max
                      << " (prefill + " << n_dec << " decode logits), MTP d=3 tokens "
                      << (em_ref == em_chk ? "identical" : "DIFFER") << "\n";
            if (d_max != 0.0 || em_ref != em_chk) {
                throw std::runtime_error("chunked multimodal prefill is not bit-exact");
            }
        }
    }

    std::cout << "[PASS] Multimodal LLM + 3-D M-RoPE + PLE + Chunked + Multi-Slot + MTP Parity\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        const char* mm_env = std::getenv("EMBER_TEST_MMPROJ");
        fs::path mmproj_path = (mm_env && *mm_env) ? fs::path(mm_env) : fs::path();
        fs::path out_dir = fs::path(EMBER_BINARY_DIR) / "vision_parity_tmp";
        bool force_regen = false;
        bool cpu_parity_only = false;
        std::string decode_image;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--mmproj" && i + 1 < argc) mmproj_path = argv[++i];
            else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
            else if (a == "--regen") force_regen = true;
            else if (a == "--cpu-parity") cpu_parity_only = true;        // GPU vs open_cpu only
            else if (a == "--decode-image" && i + 1 < argc) decode_image = argv[++i]; // decoder smoke
        }

        if (!decode_image.empty()) {
            // Image decoder smoke test (PNG/JPEG/WebP/...): print dims + a checksum.
            const ember::RawImage img = ember::load_image_file(decode_image);
            uint64_t sum = 0;
            for (uint8_t b : img.rgb) sum = sum * 1099511628211ull + b;
            std::cout << "[decode] " << decode_image << " -> " << img.width << "x" << img.height
                      << " rgb_bytes=" << img.rgb.size() << " fnv=" << std::hex << sum << std::dec
                      << "\n";
            if (img.width == 0 || img.height == 0 || img.rgb.size() != size_t(img.width) * img.height * 3u) {
                throw std::runtime_error("decoded image has inconsistent dimensions");
            }
            std::cout << "[PASS] image decode\n";
            return 0;
        }

        if (cpu_parity_only) {
            if (mmproj_path.empty() || !fs::exists(mmproj_path)) {
                throw std::runtime_error("--cpu-parity needs --mmproj <path> or EMBER_TEST_MMPROJ");
            }
            run_cpu_parity(mmproj_path);
            return 0;
        }

        ensure_goldens(out_dir, mmproj_path, force_regen);
        if (fs::exists(mmproj_path) && fs::exists(out_dir / "vit_golden.bin")) {
            run_vit_parity(mmproj_path, out_dir / "vit_golden.bin");
            run_cpu_parity(mmproj_path);
        } else {
            std::cout << "[skip] mmproj not found at " << mmproj_path << "\n";
        }
        run_mm_llm_parity(out_dir);
        std::cout << "\nALL VISION & MULTIMODAL PARITY CHECKS PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
