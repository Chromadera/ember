// ember — Qwen4-Exp / Qwen3-VL Vision Encoder (mmproj GGUF loader + HIP ViT forward).
#include "ember/vision.h"

#include "ember/fitq.h"
#include "ember/kernels_fitq.h"
#include "ember/kernels_gemm.h"
#include "ember/kernels_vision.h"
#include "ember/mini_json.h"
#include "ember/quant.h"
#include "vision_cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/mman.h>
#include <unistd.h>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wconversion"
#endif
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_PSD
#define STBI_NO_HDR
#define STBI_NO_PIC
#include "../../third_party/stb_image.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
#if defined(EMBER_HAVE_WEBP) && EMBER_HAVE_WEBP
#include <webp/decode.h>
#endif

namespace ember {

namespace {

const GgufValue* kv_lookup(const std::vector<GgufKV>& kv, const std::string& key) {
    for (const auto& entry : kv) {
        if (entry.key == key) return &entry.value;
    }
    return nullptr;
}

uint32_t kv_u32(const std::vector<GgufKV>& kv, const std::string& key, bool required = true,
                uint32_t def = 0) {
    const GgufValue* v = kv_lookup(kv, key);
    if (!v) {
        if (required) throw std::runtime_error("mmproj GGUF missing required key: " + key);
        return def;
    }
    return uint32_t(v->as_u64(key.c_str()));
}

float kv_f32(const std::vector<GgufKV>& kv, const std::string& key, bool required = true,
             float def = 0.0f) {
    const GgufValue* v = kv_lookup(kv, key);
    if (!v) {
        if (required) throw std::runtime_error("mmproj GGUF missing required key: " + key);
        return def;
    }
    return float(v->as_f64(key.c_str()));
}

std::string kv_str(const std::vector<GgufKV>& kv, const std::string& key, bool required = true,
                   const std::string& def = "") {
    const GgufValue* v = kv_lookup(kv, key);
    if (!v) {
        if (required) throw std::runtime_error("mmproj GGUF missing required key: " + key);
        return def;
    }
    return v->as_string(key.c_str());
}

void kv_f32_arr3(const std::vector<GgufKV>& kv, const std::string& key,
                 std::array<float, 3>& out) {
    const GgufValue* v = kv_lookup(kv, key);
    if (!v || v->type != GgufValueType::ARRAY) return;
    if (v->arr.size() >= 3) {
        for (size_t i = 0; i < 3; ++i) {
            out[i] = float(v->arr[i].as_f64(key.c_str()));
        }
    }
}

uint64_t tensor_nelements(const GgufTensorInfo& t) {
    uint64_t n = 1;
    for (uint32_t i = 0; i < t.n_dims; ++i) n *= t.ne[i];
    return n;
}

// Keys bicubic interpolation kernel (a = -0.5, matching PIL Image.BICUBIC).
inline float bicubic_weight(float x) {
    constexpr float a = -0.5f;
    const float ax = std::fabs(x);
    if (ax <= 1.0f) {
        return ((a + 2.0f) * ax - (a + 3.0f)) * ax * ax + 1.0f;
    } else if (ax < 2.0f) {
        return (((a * ax - 5.0f * a) * ax + 8.0f * a) * ax - 4.0f * a);
    }
    return 0.0f;
}

// Separable bicubic resize of RGB24 [src_h, src_w, 3] -> normalized float [dst_h, dst_w, 3].
void bicubic_resize_rgb(const uint8_t* src, uint32_t src_w, uint32_t src_h, uint32_t dst_w,
                        uint32_t dst_h, const std::array<float, 3>& mean,
                        const std::array<float, 3>& std_dev, std::vector<float>& out_hwc) {
    out_hwc.resize(size_t(dst_h) * dst_w * 3u);
    if (src_w == dst_w && src_h == dst_h) {
        for (size_t i = 0; i < size_t(src_h) * src_w; ++i) {
            for (int c = 0; c < 3; ++c) {
                const float v = float(src[i * 3u + c]) * (1.0f / 255.0f);
                out_hwc[i * 3u + c] = (v - mean[c]) / std_dev[c];
            }
        }
        return;
    }

    // Horizontal pass: [src_h, dst_w, 3]
    std::vector<float> tmp(size_t(src_h) * dst_w * 3u, 0.0f);
    const float scale_x = float(src_w) / float(dst_w);
    const float support_x = (scale_x > 1.0f) ? (2.0f * scale_x) : 2.0f;
    const float inv_scale_x = (scale_x > 1.0f) ? (1.0f / scale_x) : 1.0f;

    for (uint32_t dx = 0; dx < dst_w; ++dx) {
        const float cx = (float(dx) + 0.5f) * scale_x - 0.5f;
        const int x0 = int(std::ceil(cx - support_x));
        const int x1 = int(std::floor(cx + support_x));
        std::vector<float> wts(size_t(std::max(0, x1 - x0 + 1)));
        float wsum = 0.0f;
        for (int sx = x0; sx <= x1; ++sx) {
            const float w = bicubic_weight((float(sx) - cx) * inv_scale_x);
            wts[size_t(sx - x0)] = w;
            wsum += w;
        }
        const float inv_wsum = (wsum != 0.0f) ? (1.0f / wsum) : 1.0f;
        for (uint32_t y = 0; y < src_h; ++y) {
            float acc[3] = {0.0f, 0.0f, 0.0f};
            for (int sx = x0; sx <= x1; ++sx) {
                const int csx = std::clamp(sx, 0, int(src_w) - 1);
                const float w = wts[size_t(sx - x0)] * inv_wsum;
                const uint8_t* sp = src + (size_t(y) * src_w + size_t(csx)) * 3u;
                acc[0] += w * float(sp[0]);
                acc[1] += w * float(sp[1]);
                acc[2] += w * float(sp[2]);
            }
            float* dp = tmp.data() + (size_t(y) * dst_w + dx) * 3u;
            dp[0] = acc[0];
            dp[1] = acc[1];
            dp[2] = acc[2];
        }
    }

    // Vertical pass: [dst_h, dst_w, 3]
    const float scale_y = float(src_h) / float(dst_h);
    const float support_y = (scale_y > 1.0f) ? (2.0f * scale_y) : 2.0f;
    const float inv_scale_y = (scale_y > 1.0f) ? (1.0f / scale_y) : 1.0f;

    for (uint32_t dy = 0; dy < dst_h; ++dy) {
        const float cy = (float(dy) + 0.5f) * scale_y - 0.5f;
        const int y0 = int(std::ceil(cy - support_y));
        const int y1 = int(std::floor(cy + support_y));
        std::vector<float> wts(size_t(std::max(0, y1 - y0 + 1)));
        float wsum = 0.0f;
        for (int sy = y0; sy <= y1; ++sy) {
            const float w = bicubic_weight((float(sy) - cy) * inv_scale_y);
            wts[size_t(sy - y0)] = w;
            wsum += w;
        }
        const float inv_wsum = (wsum != 0.0f) ? (1.0f / wsum) : 1.0f;
        for (uint32_t dx = 0; dx < dst_w; ++dx) {
            float acc[3] = {0.0f, 0.0f, 0.0f};
            for (int sy = y0; sy <= y1; ++sy) {
                const int csy = std::clamp(sy, 0, int(src_h) - 1);
                const float w = wts[size_t(sy - y0)] * inv_wsum;
                const float* sp = tmp.data() + (size_t(csy) * dst_w + dx) * 3u;
                acc[0] += w * sp[0];
                acc[1] += w * sp[1];
                acc[2] += w * sp[2];
            }
            float* dp = out_hwc.data() + (size_t(dy) * dst_w + dx) * 3u;
            for (int c = 0; c < 3; ++c) {
                const float v = std::clamp(acc[c] * (1.0f / 255.0f), 0.0f, 1.0f);
                dp[c] = (v - mean[c]) / std_dev[c];
            }
        }
    }
}

uint32_t align_up_u32(uint32_t x, uint32_t a) {
    return ((x + a - 1u) / a) * a;
}

struct DevWeight {
    bool            is_fitq = false;
    GgmlType        type = GgmlType::F32;
    const void*     ptr = nullptr;
    kern::SideScale side{};
    kern::FitqMat   fitq{};
};

struct SideEntry {
    const void*  dev_ptr = nullptr;
    const float* host_ptr = nullptr;
    uint64_t     ne[GGML_MAX_DIMS] = {1, 1, 1, 1};
    uint32_t     n_dims = 0;
};

std::string scale_name_for(const std::string& weight_name) {
    const std::string suf = ".weight";
    if (weight_name.size() > suf.size() &&
        weight_name.compare(weight_name.size() - suf.size(), suf.size(), suf) == 0) {
        return weight_name.substr(0, weight_name.size() - suf.size()) + ".scale";
    }
    return weight_name + ".scale";
}

kern::SideScale make_side_scale(const SideEntry* se, uint64_t N, uint64_t K) {
    if (se == nullptr || se->dev_ptr == nullptr) return {};
    if (se->n_dims == 2 && se->ne[0] > 0 && se->ne[1] > 0) {
        const uint32_t bk = uint32_t(K / se->ne[0]);
        const uint32_t bn = uint32_t(N / se->ne[1]);
        return kern::SideScale{se->dev_ptr, bn ? bn : 1u, bk};
    }
    const uint64_t count = (se->n_dims >= 1 && se->ne[0] > 0) ? se->ne[0] : 1ull;
    const uint64_t bn = (count == 1ull) ? (N > 0 ? N : 1ull) : (N / count);
    return kern::SideScale{se->dev_ptr, uint32_t(bn ? bn : 1ull), 0u};
}

bool is_fitq_container(const std::string& path) {
    std::error_code ec;
    const std::filesystem::path p(path);
    if (std::filesystem::is_directory(p, ec)) {
        for (auto it = std::filesystem::directory_iterator(p, ec);
             !ec && it != std::filesystem::directory_iterator(); ++it) {
            if (it->is_regular_file(ec) && it->path().extension() == ".fitq") return true;
        }
        return false;
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    char magic[4] = {};
    ifs.read(magic, 4);
    return ifs.gcount() == 4 && std::memcmp(magic, "FITQ", 4) == 0;
}

std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

uint32_t j_u32(const mjson::Value* obj, const char* key, uint32_t def) {
    if (!obj || !obj->is_object()) return def;
    const mjson::Value* v = obj->find(key);
    if (!v) return def;
    if (v->is_int()) return uint32_t(v->i);
    if (v->is_real()) return uint32_t(v->d);
    return def;
}

float j_f32(const mjson::Value* obj, const char* key, float def) {
    if (!obj || !obj->is_object()) return def;
    const mjson::Value* v = obj->find(key);
    if (!v) return def;
    if (v->is_real()) return float(v->d);
    if (v->is_int()) return float(v->i);
    return def;
}

void j_f32_arr3(const mjson::Value* obj, const char* key, std::array<float, 3>& out) {
    if (!obj || !obj->is_object()) return;
    const mjson::Value* v = obj->find(key);
    if (!v || !v->is_array() || v->arr.size() < 3) return;
    for (size_t i = 0; i < 3; ++i) {
        if (v->arr[i].is_real()) out[i] = float(v->arr[i].d);
        else if (v->arr[i].is_int()) out[i] = float(v->arr[i].i);
    }
}

void decode_exact_to_f32(const std::string& dtype, const uint8_t* raw, size_t n, float* dst) {
    if (dtype == "F32" || dtype == "float32") {
        std::memcpy(dst, raw, n * sizeof(float));
    } else if (dtype == "BF16" || dtype == "bfloat16") {
        const auto* u16 = reinterpret_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_fp32(u16[i]);
    } else if (dtype == "F16" || dtype == "float16") {
        const auto* u16 = reinterpret_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < n; ++i) dst[i] = fp16_to_fp32(u16[i]);
    } else {
        throw std::runtime_error("FITQ vision: unsupported exact dtype '" + dtype + "'");
    }
}

GgmlType exact_dtype_to_ggml(const std::string& dtype) {
    if (dtype == "F32" || dtype == "float32") return GgmlType::F32;
    if (dtype == "BF16" || dtype == "bfloat16") return GgmlType::BF16;
    if (dtype == "F16" || dtype == "float16") return GgmlType::F16;
    throw std::runtime_error("FITQ vision: unsupported exact matrix dtype '" + dtype + "'");
}

VisionSpec build_vision_spec_fitq(const fitq::FitqFile& fitq) {
    VisionSpec s;
    s.projector_type = "qwen3vl_merger";

    // Read vision_config from embedded meta.model.config (falling back to model_dir/config.json).
    mjson::Value parsed_cfg;
    const mjson::Value* cfg_root = nullptr;
    if (const mjson::Value* model = fitq.meta().find("model")) {
        if (const mjson::Value* cfgv = model->find("config")) {
            if (cfgv->is_string()) {
                parsed_cfg = mjson::parse(cfgv->s);
                cfg_root = &parsed_cfg;
            } else if (cfgv->is_object()) {
                cfg_root = cfgv;
            }
        }
    }
    if (!cfg_root || !cfg_root->find("vision_config")) {
        const std::string cfg_txt = read_text_file(
            (std::filesystem::path(fitq.model_dir()) / "config.json").string());
        if (!cfg_txt.empty()) {
            parsed_cfg = mjson::parse(cfg_txt);
            cfg_root = &parsed_cfg;
        }
    }
    const mjson::Value* vc = (cfg_root && cfg_root->is_object())
        ? cfg_root->find("vision_config") : nullptr;

    const auto& pe_rec = fitq.require("model.visual.patch_embed.proj.weight");
    const auto& pos_rec = fitq.require("model.visual.pos_embed.weight");
    const auto& mm2_rec = fitq.require("model.visual.merger.linear_fc2.weight");

    uint32_t inferred_depth = 0;
    while (fitq.find("model.visual.blocks." + std::to_string(inferred_depth) + ".attn.qkv.weight")) {
        ++inferred_depth;
    }
    const auto& fc1_rec = fitq.require("model.visual.blocks.0.mlp.linear_fc1.weight");

    s.depth = j_u32(vc, "depth", inferred_depth);
    if (s.depth == 0) s.depth = inferred_depth;
    s.hidden_size = j_u32(vc, "hidden_size", pe_rec.shape.empty() ? 0u : uint32_t(pe_rec.shape[0]));
    s.intermediate_size = j_u32(vc, "intermediate_size",
                                fc1_rec.shape.empty() ? 0u : uint32_t(fc1_rec.shape[0]));
    s.num_heads = j_u32(vc, "num_heads", 16u);
    if (s.num_heads == 0 || (s.hidden_size % s.num_heads) != 0) {
        throw std::runtime_error("FITQ vision: hidden_size not divisible by num_heads");
    }
    s.head_dim = s.hidden_size / s.num_heads;
    s.patch_size = j_u32(vc, "patch_size",
                         pe_rec.shape.size() >= 5 ? uint32_t(pe_rec.shape[3]) : 16u);
    s.temporal_patch_size = j_u32(vc, "temporal_patch_size",
                                  pe_rec.shape.size() >= 5 ? uint32_t(pe_rec.shape[2]) : 2u);
    s.spatial_merge_size = j_u32(vc, "spatial_merge_size", 2u);
    s.projection_dim = j_u32(vc, "out_hidden_size",
                             mm2_rec.shape.empty() ? 0u : uint32_t(mm2_rec.shape[0]));
    s.ln_eps = j_f32(vc, "layer_norm_eps", 1e-6f);
    s.mlp_gelu_tanh = true;
    if (vc && vc->is_object()) {
        if (const mjson::Value* ha = vc->find("hidden_act"); ha && ha->is_string()) {
            s.mlp_gelu_tanh = (ha->s == "gelu_pytorch_tanh");
        }
    }

    if (pos_rec.shape.size() != 2 || uint32_t(pos_rec.shape[1]) != s.hidden_size) {
        throw std::runtime_error("FITQ vision: invalid model.visual.pos_embed.weight shape");
    }
    s.num_pos_embed = uint32_t(pos_rec.shape[0]);
    s.num_grid_per_side = uint32_t(std::lround(std::sqrt(double(s.num_pos_embed))));
    if (s.num_grid_per_side * s.num_grid_per_side != s.num_pos_embed) {
        throw std::runtime_error("FITQ vision: pos_embed rows (" +
                                 std::to_string(s.num_pos_embed) + ") is not a perfect square");
    }

    // Optional preprocessor_config.json for image_mean/image_std/pixel bounds.
    const std::string pp_txt = read_text_file(
        (std::filesystem::path(fitq.model_dir()) / "preprocessor_config.json").string());
    if (!pp_txt.empty()) {
        try {
            const mjson::Value pp = mjson::parse(pp_txt);
            j_f32_arr3(&pp, "image_mean", s.image_mean);
            j_f32_arr3(&pp, "image_std", s.image_std);
            if (const mjson::Value* sz = pp.find("size"); sz && sz->is_object()) {
                const uint64_t sh = j_u32(sz, "shortest_edge", 0u);
                const uint64_t lo = j_u32(sz, "longest_edge", 0u);
                if (sh > 0) s.default_min_pixels = sh;
                if (lo > 0) s.default_max_pixels = lo;
            }
        } catch (...) {
            // Fall back to standard Qwen4 VisionSpec defaults on malformed optional sidecar.
        }
    }
    return s;
}

struct VitBlockWeights {
    const float* ln1_w = nullptr;
    const float* ln1_b = nullptr;
    const float* ln2_w = nullptr;
    const float* ln2_b = nullptr;
    DevWeight    attn_qkv_w;
    const float* attn_qkv_b = nullptr;
    DevWeight    attn_out_w;
    const float* attn_out_b = nullptr;
    DevWeight    ffn_up_w;
    const float* ffn_up_b = nullptr;
    DevWeight    ffn_down_w; // padded K = inter_pad if intermediate_size % 32 != 0
    const float* ffn_down_b = nullptr;
};

} // namespace

namespace {

// Decode-bomb caps from the image header, before stbi_load allocates RGB.
constexpr uint64_t kDefaultMaxImagePixels = 33554432ull;  // 32 MP
constexpr size_t   kMaxEncodedImageBytes  = 32u << 20;    // 32 MiB

void check_image_header(int w, int h, uint64_t max_pixels) {
    if (w <= 0 || h <= 0) throw std::runtime_error("image has invalid dimensions");
    const uint64_t cap = max_pixels != 0u ? max_pixels : kDefaultMaxImagePixels;
    if (uint64_t(w) * uint64_t(h) > cap) {
        throw std::runtime_error("image dimensions exceed the maximum pixel count");
    }
}

// RIFF....WEBP container signature (stb_image has no WebP decoder).
bool is_webp_signature(const uint8_t* p, size_t n) {
    return n >= 12u && std::memcmp(p, "RIFF", 4) == 0 && std::memcmp(p + 8, "WEBP", 4) == 0;
}

RawImage decode_webp_memory(const uint8_t* bytes, size_t len, uint64_t max_pixels) {
#if defined(EMBER_HAVE_WEBP) && EMBER_HAVE_WEBP
    int w = 0, h = 0;
    if (!WebPGetInfo(bytes, len, &w, &h)) {
        throw std::runtime_error("failed to parse WebP header");
    }
    check_image_header(w, h, max_pixels);
    uint8_t* rgb = WebPDecodeRGB(bytes, len, &w, &h);
    if (!rgb) {
        throw std::runtime_error("failed to decode WebP image (corrupt data, or an animated "
                                 "WebP which is not supported)");
    }
    RawImage out;
    out.width = uint32_t(w);
    out.height = uint32_t(h);
    out.rgb.assign(rgb, rgb + size_t(w) * size_t(h) * 3u);
    WebPFree(rgb);
    return out;
#else
    (void)bytes;
    (void)len;
    (void)max_pixels;
    throw std::runtime_error("WebP images are not supported by this build of ember "
                             "(rebuild with libwebp available / -DEMBER_WEBP=ON)");
#endif
}

}  // namespace

RawImage load_image_file(const std::string& path, uint64_t max_pixels) {
    {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) throw std::runtime_error("load_image_file: cannot open image file");
        uint8_t sig[12] = {};
        ifs.read(reinterpret_cast<char*>(sig), std::streamsize(sizeof(sig)));
        if (ifs.gcount() == std::streamsize(sizeof(sig)) && is_webp_signature(sig, sizeof(sig))) {
            ifs.seekg(0, std::ios::end);
            const std::streamoff sz = ifs.tellg();
            if (sz <= 0 || uint64_t(sz) > kMaxEncodedImageBytes) {
                throw std::runtime_error("load_image_file: WebP file is empty or oversized");
            }
            std::vector<uint8_t> buf(static_cast<size_t>(sz));
            ifs.seekg(0, std::ios::beg);
            ifs.read(reinterpret_cast<char*>(buf.data()), sz);
            if (!ifs) throw std::runtime_error("load_image_file: short read on WebP file");
            return decode_webp_memory(buf.data(), buf.size(), max_pixels);
        }
    }
    int w = 0, h = 0, comp = 0;
    if (!stbi_info(path.c_str(), &w, &h, &comp))
        throw std::runtime_error(std::string("load_image_file: failed to identify image: ") + (stbi_failure_reason() ? stbi_failure_reason() : "unknown"));
    check_image_header(w, h, max_pixels);
    unsigned char* data = stbi_load(path.c_str(), &w, &h, &comp, 3);
    if (!data)
        throw std::runtime_error(std::string("load_image_file: failed to load image: ") + (stbi_failure_reason() ? stbi_failure_reason() : "unknown"));
    RawImage out;
    out.width = uint32_t(w);
    out.height = uint32_t(h);
    out.rgb.assign(data, data + size_t(w) * size_t(h) * 3u);
    stbi_image_free(data);
    return out;
}

RawImage load_image_memory(const uint8_t* bytes, size_t len, uint64_t max_pixels) {
    if (!bytes || len == 0u || len > kMaxEncodedImageBytes || len > size_t(INT32_MAX)) {
        throw std::runtime_error("load_image_memory: empty or oversized image buffer");
    }
    if (is_webp_signature(bytes, len)) return decode_webp_memory(bytes, len, max_pixels);
    int w = 0, h = 0, comp = 0;
    if (!stbi_info_from_memory(bytes, int(len), &w, &h, &comp))
        throw std::runtime_error(std::string("load_image_memory: failed to identify image: ") + (stbi_failure_reason() ? stbi_failure_reason() : "unknown"));
    check_image_header(w, h, max_pixels);
    unsigned char* data = stbi_load_from_memory(bytes, int(len), &w, &h, &comp, 3);
    if (!data)
        throw std::runtime_error(std::string("load_image_memory: failed to decode image: ") + (stbi_failure_reason() ? stbi_failure_reason() : "unknown"));
    RawImage out;
    out.width = uint32_t(w);
    out.height = uint32_t(h);
    out.rgb.assign(data, data + size_t(w) * size_t(h) * 3u);
    stbi_image_free(data);
    return out;
}

VisionSpec build_vision_spec(const GgufFile& gguf) {
    const auto& kv = gguf.kv();
    VisionSpec s;
    const std::string arch = kv_str(kv, "general.architecture", false, "");
    if (arch != "clip") {
        throw std::runtime_error("mmproj GGUF: expected general.architecture == 'clip', got '" +
                                 arch + "'");
    }
    s.projector_type = kv_str(kv, "clip.projector_type");
    if (s.projector_type != "qwen3vl_merger") {
        throw std::runtime_error("mmproj GGUF: unsupported clip.projector_type '" +
                                 s.projector_type + "' (expected 'qwen3vl_merger')");
    }
    s.depth = kv_u32(kv, "clip.vision.block_count");
    s.hidden_size = kv_u32(kv, "clip.vision.embedding_length");
    s.intermediate_size = kv_u32(kv, "clip.vision.feed_forward_length");
    s.num_heads = kv_u32(kv, "clip.vision.attention.head_count");
    if (s.num_heads == 0 || (s.hidden_size % s.num_heads) != 0) {
        throw std::runtime_error("mmproj GGUF: hidden_size not divisible by num_heads");
    }
    s.head_dim = s.hidden_size / s.num_heads;
    s.patch_size = kv_u32(kv, "clip.vision.patch_size", false, 16u);
    s.spatial_merge_size = kv_u32(kv, "clip.vision.spatial_merge_size", false, 2u);
    s.projection_dim = kv_u32(kv, "clip.vision.projection_dim");
    s.ln_eps = kv_f32(kv, "clip.vision.attention.layer_norm_epsilon", false, 1e-6f);
    kv_f32_arr3(kv, "clip.vision.image_mean", s.image_mean);
    kv_f32_arr3(kv, "clip.vision.image_std", s.image_std);

    // Infer num_pos_embed from v.position_embd.weight [hidden_size, num_pos_embed]
    const GgufTensorInfo* pe = gguf.find_tensor("v.position_embd.weight");
    if (!pe || pe->n_dims != 2) {
        throw std::runtime_error("mmproj GGUF: missing 2D tensor v.position_embd.weight");
    }
    s.num_pos_embed = uint32_t(pe->ne[1]);
    s.num_grid_per_side = uint32_t(std::lround(std::sqrt(double(s.num_pos_embed))));
    if (s.num_grid_per_side * s.num_grid_per_side != s.num_pos_embed) {
        throw std::runtime_error("mmproj GGUF: v.position_embd.weight rows (" +
                                 std::to_string(s.num_pos_embed) + ") is not a perfect square");
    }
    // Qwen4-Exp / Qwen3-VL ViT MLP uses gelu_pytorch_tanh; merger uses exact GELU.
    s.mlp_gelu_tanh = true;
    return s;
}

PreprocessedImage preprocess_image(const RawImage& img, const VisionSpec& spec,
                                   uint64_t min_pixels, uint64_t max_pixels) {
    if (img.width == 0 || img.height == 0 || img.rgb.size() < size_t(img.width) * img.height * 3u) {
        throw std::runtime_error("preprocess_image: invalid input image");
    }
    const uint32_t factor = spec.patch_size * spec.spatial_merge_size;
    if (min_pixels == 0) min_pixels = 64ull * factor * factor;   // 64 merged tokens
    if (max_pixels == 0) max_pixels = 1024ull * factor * factor; // 1024 merged tokens

    const double H = double(img.height);
    const double W = double(img.width);
    uint32_t h_bar = std::max(factor, uint32_t(std::llround(H / factor)) * factor);
    uint32_t w_bar = std::max(factor, uint32_t(std::llround(W / factor)) * factor);

    if (uint64_t(h_bar) * w_bar > max_pixels) {
        const double beta = std::sqrt((H * W) / double(max_pixels));
        h_bar = std::max(factor, uint32_t(std::floor(H / beta / factor)) * factor);
        w_bar = std::max(factor, uint32_t(std::floor(W / beta / factor)) * factor);
    } else if (uint64_t(h_bar) * w_bar < min_pixels) {
        const double beta = std::sqrt(double(min_pixels) / (H * W));
        h_bar = std::max(factor, uint32_t(std::ceil(H * beta / factor)) * factor);
        w_bar = std::max(factor, uint32_t(std::ceil(W * beta / factor)) * factor);
    }

    std::vector<float> norm_hwc;
    bicubic_resize_rgb(img.rgb.data(), img.width, img.height, w_bar, h_bar, spec.image_mean,
                       spec.image_std, norm_hwc);

    const uint32_t P = spec.patch_size;
    const uint32_t sm = spec.spatial_merge_size;
    const uint32_t grid_h = h_bar / P;
    const uint32_t grid_w = w_bar / P;
    const uint32_t blocks_h = grid_h / sm;
    const uint32_t blocks_w = grid_w / sm;
    const size_t patch_dim = size_t(3u) * P * P;

    PreprocessedImage pre;
    pre.grid_t = 1u;
    pre.grid_h = grid_h;
    pre.grid_w = grid_w;
    pre.patches.resize(size_t(grid_h) * grid_w * patch_dim);

    size_t p_idx = 0;
    for (uint32_t bh = 0; bh < blocks_h; ++bh) {
        for (uint32_t bw = 0; bw < blocks_w; ++bw) {
            for (uint32_t ih = 0; ih < sm; ++ih) {
                for (uint32_t iw = 0; iw < sm; ++iw) {
                    const uint32_t pr = bh * sm + ih;
                    const uint32_t pc = bw * sm + iw;
                    const uint32_t y0 = pr * P;
                    const uint32_t x0 = pc * P;
                    float* dst = pre.patches.data() + p_idx * patch_dim;
                    for (uint32_t c = 0; c < 3u; ++c) {
                        for (uint32_t dy = 0; dy < P; ++dy) {
                            for (uint32_t dx = 0; dx < P; ++dx) {
                                dst[(size_t(c) * P + dy) * P + dx] =
                                    norm_hwc[(size_t(y0 + dy) * w_bar + (x0 + dx)) * 3u + c];
                            }
                        }
                    }
                    ++p_idx;
                }
            }
        }
    }
    return pre;
}

struct VisionEncoder::Impl {
    rt::Device*      dev = nullptr;
    rt::StreamHandle stream = nullptr;
    std::string      source_path;
    bool             elastic = false;
    bool             weights_loaded = false;
    uint64_t         est_vram = 0;
    VisionVramLender lender{};
    std::mutex       encode_mu;

    // CPU-only backend (open_cpu): dev/stream stay null and encode_batch() never
    // touches the GPU; weights live in host RAM inside the CpuVit.
    std::unique_ptr<vision_cpu::CpuVit> cpu;

    VisionSpec       spec;
    uint32_t         inter_pad = 0; // align_up(intermediate_size, 32 or 16)
    uint64_t         total_vram = 0;
    bool             has_fitq_weights = false;

    std::vector<rt::DeviceBuffer> owned;

    // Persistent transient activation/scratch arena, reused across image encodes
    // (one growth allocation instead of ~350 hipMalloc/hipFree per image).
    // Released in unload_weights() (elastic guard + destructor) -> 0 MiB idle VRAM.
    rt::DeviceBuffer arena_buf{};
    uint64_t         arena_cap = 0;
    uint64_t         arena_used = 0;
    static constexpr uint64_t kArenaAlign = 256ull;

    static uint64_t arena_align_up(uint64_t bytes) {
        return (bytes + kArenaAlign - 1ull) & ~(kArenaAlign - 1ull);
    }

    void ensure_arena(uint64_t needed_bytes) {
        if (needed_bytes <= arena_cap) {
            arena_used = 0;
            return;
        }
        if (arena_buf.dev) dev->free(arena_buf);
        arena_buf = rt::DeviceBuffer{};
        arena_cap = 0;
        // Round up to the next MiB to avoid re-allocating on slight size changes.
        const uint64_t rounded =
            ((needed_bytes + (1ull << 20) - 1ull) / (1ull << 20)) * (1ull << 20);
        arena_buf = dev->alloc(rounded, "vis.arena", rt::MemClass::Workspace);
        arena_cap = rounded;
        arena_used = 0;
    }

    void* arena_alloc(uint64_t bytes) {
        const uint64_t aligned = arena_align_up(bytes);
        if (aligned == 0ull) return nullptr;
        if (arena_used + aligned > arena_cap) {
            throw std::runtime_error("VisionEncoder: persistent arena overflow");
        }
        void* p = static_cast<uint8_t*>(arena_buf.dev) + arena_used;
        arena_used += aligned;
        return p;
    }

    void release_arena() {
        if (dev && arena_buf.dev) dev->free(arena_buf);
        arena_buf = rt::DeviceBuffer{};
        arena_cap = 0;
        arena_used = 0;
    }

    // Patch embed (W0 + W1 pre-summed in F32 [hidden, 3*P*P])
    const float* patch_w_f32 = nullptr;
    const float* patch_b_f32 = nullptr;
    const float* pos_emb_f32 = nullptr; // [num_pos_embed, hidden]

    std::vector<VitBlockWeights> blocks;

    // Post-LN + Patch Merger
    const float* post_ln_w = nullptr;
    const float* post_ln_b = nullptr;
    DevWeight    mm0_w;
    const float* mm0_b = nullptr;
    DevWeight    mm2_w;
    const float* mm2_b = nullptr;

    void unload_weights() {
        if (dev) {
            for (auto& b : owned) {
                if (b.dev) dev->free(b);
            }
        }
        owned.clear();
        release_arena();
        total_vram = 0;
        has_fitq_weights = false;
        patch_w_f32 = nullptr;
        patch_b_f32 = nullptr;
        pos_emb_f32 = nullptr;
        blocks.clear();
        post_ln_w = nullptr;
        post_ln_b = nullptr;
        mm0_w = DevWeight{};
        mm0_b = nullptr;
        mm2_w = DevWeight{};
        mm2_b = nullptr;
        weights_loaded = false;
    }

    ~Impl() {
        unload_weights();
    }

    void* alloc_dev(uint64_t bytes, const char* tag) {
        auto buf = dev->alloc(bytes, tag);
        total_vram += bytes;
        void* p = buf.dev;
        owned.push_back(std::move(buf));
        return p;
    }

    const float* upload_f32_tensor(const GgufFile& gguf, const std::string& name) {
        const GgufTensorInfo* t = gguf.find_tensor(name);
        if (!t) throw std::runtime_error("mmproj GGUF missing tensor: " + name);
        const uint64_t ne = tensor_nelements(*t);
        const GgmlType gtype = static_cast<GgmlType>(t->ggml_type_id);
        std::vector<float> tmp(static_cast<size_t>(ne));
        const uint8_t* raw = gguf.tensor_view(*t).data;
        if (gtype == GgmlType::F32) {
            std::memcpy(tmp.data(), raw, size_t(ne) * sizeof(float));
        } else {
            const uint64_t row_elems = t->ne[0];
            const uint64_t n_rows = ne / row_elems;
            const auto& ti = ggml_type_info(gtype);
            const uint64_t row_bytes = (row_elems / ti.block_size) * ti.type_size;
            for (uint64_t r = 0; r < n_rows; ++r) {
                dequantize_row(gtype, raw + r * row_bytes, tmp.data() + r * row_elems,
                               size_t(row_elems));
            }
        }
        auto* d = static_cast<float*>(alloc_dev(ne * sizeof(float), name.c_str()));
        dev->memcpy_h2d(d, tmp.data(), ne * sizeof(float), stream);
        return d;
    }

    DevWeight upload_matrix_raw(const GgufFile& gguf,
                                const std::map<std::string, SideEntry>& side_map,
                                const std::string& name, uint32_t expected_K,
                                uint32_t expected_N, uint32_t pad_K = 0) {
        const GgufTensorInfo* t = gguf.find_tensor(name);
        if (!t) throw std::runtime_error("mmproj GGUF missing tensor: " + name);
        if (t->n_dims != 2 || uint32_t(t->ne[0]) != expected_K ||
            uint32_t(t->ne[1]) != expected_N) {
            throw std::runtime_error("mmproj GGUF shape mismatch on " + name);
        }
        const GgmlType gtype = static_cast<GgmlType>(t->ggml_type_id);
        if (!kern::gemm_supported(gtype)) {
            throw std::runtime_error("mmproj GGUF unsupported quant type on " + name);
        }
        const SideEntry* se = nullptr;
        if (auto it = side_map.find(scale_name_for(name)); it != side_map.end()) {
            se = &it->second;
        }
        const uint32_t actual_K = (pad_K > expected_K) ? pad_K : expected_K;
        const uint8_t* raw = gguf.tensor_view(*t).data;
        if (actual_K == expected_K) {
            void* d = alloc_dev(t->nbytes, name.c_str());
            dev->memcpy_h2d(d, raw, t->nbytes, stream);
            return DevWeight{false, gtype, d, make_side_scale(se, expected_N, expected_K), {}};
        }

        // Pad each row from expected_K to actual_K (multiple of 32) with zeros.
        const auto& ti = ggml_type_info(gtype);
        const bool can_pad_raw =
            (expected_K % ti.block_size) == 0 && (actual_K % ti.block_size) == 0 &&
            (!se || se->n_dims != 2);
        if (!can_pad_raw) {
            // Fallback: dequantize to F32 (applying any side scale) and pad with zeros.
            std::vector<float> padded(size_t(expected_N) * actual_K, 0.0f);
            const uint64_t row_bytes = (uint64_t(expected_K) / ti.block_size) * ti.type_size;
            for (uint32_t r = 0; r < expected_N; ++r) {
                float* dst_row = padded.data() + size_t(r) * actual_K;
                dequantize_row(gtype, raw + r * row_bytes, dst_row, expected_K);
                if (se && se->host_ptr) {
                    if (se->n_dims == 2 && se->ne[0] > 0 && se->ne[1] > 0) {
                        const uint32_t bk = uint32_t(expected_K / se->ne[0]);
                        const uint32_t bn = uint32_t(expected_N / se->ne[1]);
                        const uint32_t rn = bn ? (r / bn) : 0u;
                        for (uint32_t c = 0; c < expected_K; ++c) {
                            const uint32_t ck = bk ? (c / bk) : 0u;
                            dst_row[c] *= se->host_ptr[size_t(rn) * se->ne[0] + ck];
                        }
                    } else {
                        const uint64_t count = (se->n_dims >= 1 && se->ne[0] > 0) ? se->ne[0] : 1ull;
                        const uint64_t bn = (count == 1ull) ? expected_N : (expected_N / count);
                        const float sc = se->host_ptr[bn ? (r / bn) : 0ull];
                        for (uint32_t c = 0; c < expected_K; ++c) dst_row[c] *= sc;
                    }
                }
            }
            const uint64_t bytes = uint64_t(expected_N) * actual_K * sizeof(float);
            void* d = alloc_dev(bytes, name.c_str());
            dev->memcpy_h2d(d, padded.data(), bytes, stream);
            return DevWeight{false, GgmlType::F32, d, {}, {}};
        }
        const uint64_t src_row_bytes = (uint64_t(expected_K) / ti.block_size) * ti.type_size;
        const uint64_t dst_row_bytes = (uint64_t(actual_K) / ti.block_size) * ti.type_size;
        std::vector<uint8_t> padded(size_t(expected_N) * size_t(dst_row_bytes), 0u);
        for (uint32_t r = 0; r < expected_N; ++r) {
            std::memcpy(padded.data() + size_t(r) * dst_row_bytes, raw + size_t(r) * src_row_bytes,
                        size_t(src_row_bytes));
        }
        void* d = alloc_dev(padded.size(), name.c_str());
        dev->memcpy_h2d(d, padded.data(), padded.size(), stream);
        return DevWeight{false, gtype, d, make_side_scale(se, expected_N, actual_K), {}};
    }

    const float* upload_fitq_f32(const fitq::FitqFile& fitq, const std::string& name,
                                 uint64_t expected_ne = 0) {
        const auto& r = fitq.require(name);
        uint64_t ne = 1;
        for (uint64_t dim : r.shape) ne *= dim;
        if (expected_ne > 0 && ne != expected_ne) {
            throw std::runtime_error("FITQ vision: element count mismatch on " + name);
        }
        std::vector<float> tmp(static_cast<size_t>(ne));
        if (r.kind == fitq::Kind::Exact) {
            uint64_t nb = 0;
            const uint8_t* raw = fitq.part_data(r, "data", &nb);
            decode_exact_to_f32(r.dtype, raw, size_t(ne), tmp.data());
        } else if (r.kind == fitq::Kind::Int8Row) {
            if (r.shape.size() != 2) {
                throw std::runtime_error("FITQ vision: expected 2D int8row tensor for " + name);
            }
            const uint64_t rows = r.shape[0];
            const uint32_t cols = uint32_t(r.shape[1]);
            const uint8_t* u8 = fitq.part_data(r, "u8");
            const auto* sc = reinterpret_cast<const uint16_t*>(fitq.part_data(r, "scale"));
            for (uint64_t row = 0; row < rows; ++row) {
                fitq::decode_int8row_row(u8, sc, cols, row, tmp.data() + row * cols);
            }
        } else {
            throw std::runtime_error("FITQ vision: unsupported kind for F32 upload on " + name);
        }
        auto* d = static_cast<float*>(alloc_dev(ne * sizeof(float), name.c_str()));
        dev->memcpy_h2d(d, tmp.data(), ne * sizeof(float), stream);
        return d;
    }

    DevWeight upload_fitq_matrix(const fitq::FitqFile& fitq, const std::string& name,
                                 uint32_t expected_K, uint32_t expected_N,
                                 uint32_t pad_K = 0, uint32_t pad_N = 0) {
        const auto& r = fitq.require(name);
        if (r.shape.size() != 2 || uint32_t(r.shape[0]) != expected_N ||
            uint32_t(r.shape[1]) != expected_K) {
            throw std::runtime_error("FITQ vision: shape mismatch on " + name);
        }
        const uint32_t actual_K = (pad_K > expected_K) ? pad_K : expected_K;
        const uint32_t actual_N = (pad_N > expected_N) ? pad_N : expected_N;

        if (r.kind == fitq::Kind::Int8Row) {
            has_fitq_weights = true;
            uint64_t u8_nb = 0, sc_nb = 0;
            const uint8_t* u8 = fitq.part_data(r, "u8", &u8_nb);
            const uint8_t* sc = fitq.part_data(r, "scale", &sc_nb);
            if (u8_nb != uint64_t(expected_N) * expected_K ||
                sc_nb != uint64_t(expected_N) * sizeof(uint16_t)) {
                throw std::runtime_error("FITQ vision: byte size mismatch on int8row " + name);
            }
            void* d_u8 = nullptr;
            void* d_sc = nullptr;
            if (actual_K == expected_K && actual_N == expected_N) {
                d_u8 = alloc_dev(u8_nb, (name + ".u8").c_str());
                dev->memcpy_h2d(d_u8, u8, u8_nb, stream);
                d_sc = alloc_dev(sc_nb, (name + ".scale").c_str());
                dev->memcpy_h2d(d_sc, sc, sc_nb, stream);
            } else {
                // Zero in FITQ int8row/kPlain8 is u8 == 128 (since q = int32(u8) - 128).
                std::vector<uint8_t> u8_pad(size_t(actual_N) * actual_K, uint8_t(128));
                for (uint32_t row = 0; row < expected_N; ++row) {
                    std::memcpy(u8_pad.data() + size_t(row) * actual_K,
                                u8 + size_t(row) * expected_K, expected_K);
                }
                d_u8 = alloc_dev(u8_pad.size(), (name + ".u8").c_str());
                dev->memcpy_h2d(d_u8, u8_pad.data(), u8_pad.size(), stream);

                std::vector<uint16_t> sc_pad(actual_N, uint16_t(0));
                std::memcpy(sc_pad.data(), sc, size_t(sc_nb));
                d_sc = alloc_dev(sc_pad.size() * sizeof(uint16_t), (name + ".scale").c_str());
                dev->memcpy_h2d(d_sc, sc_pad.data(), sc_pad.size() * sizeof(uint16_t), stream);
            }
            kern::FitqMat fm{};
            fm.code = fitq::kPlain8;
            fm.data = d_u8;
            fm.s_row = static_cast<const uint16_t*>(d_sc);
            fm.out_signs = nullptr;
            fm.unit = 1.0f;
            fm.rot_out = 1u;
            return DevWeight{true, GgmlType::F32, nullptr, {}, fm};
        }

        if (r.kind == fitq::Kind::Exact) {
            const GgmlType gtype = exact_dtype_to_ggml(r.dtype);
            if (!kern::gemm_supported(gtype)) {
                throw std::runtime_error("FITQ vision: unsupported exact gemm dtype on " + name);
            }
            uint64_t nb = 0;
            const uint8_t* raw = fitq.part_data(r, "data", &nb);
            const auto& ti = ggml_type_info(gtype);
            if (actual_K == expected_K && actual_N == expected_N) {
                void* d = alloc_dev(nb, name.c_str());
                dev->memcpy_h2d(d, raw, nb, stream);
                return DevWeight{false, gtype, d, {}, {}};
            }
            const uint64_t src_row_b = (uint64_t(expected_K) / ti.block_size) * ti.type_size;
            const uint64_t dst_row_b = (uint64_t(actual_K) / ti.block_size) * ti.type_size;
            std::vector<uint8_t> pad(size_t(actual_N) * size_t(dst_row_b), 0u);
            for (uint32_t row = 0; row < expected_N; ++row) {
                std::memcpy(pad.data() + size_t(row) * dst_row_b,
                            raw + size_t(row) * src_row_b, size_t(src_row_b));
            }
            void* d = alloc_dev(pad.size(), name.c_str());
            dev->memcpy_h2d(d, pad.data(), pad.size(), stream);
            return DevWeight{false, gtype, d, {}, {}};
        }

        throw std::runtime_error("FITQ vision: unsupported matrix kind on " + name);
    }

    struct FitqScratchCtx {
        int8_t*  d_q = nullptr;
        float*   d_amax = nullptr;
        int32_t* d_sum = nullptr;
    };

    // Chunked GEMM wrapper (handles N_rows > 8192 cleanly for both GGUF+SideScale and FITQ kPlain8).
    void run_gemm(const DevWeight& w, const float* x, float* y, uint32_t M, uint32_t N,
                  uint32_t K, const FitqScratchCtx* fsc = nullptr) {
        constexpr uint32_t kMaxChunk = 8192u;
        for (uint32_t off = 0; off < M; off += kMaxChunk) {
            const uint32_t sub = std::min(kMaxChunk, M - off);
            const float* x_sub = x + size_t(off) * K;
            float* y_sub = y + size_t(off) * N;
            if (w.is_fitq) {
                if (!fsc || !fsc->d_q || !fsc->d_amax || !fsc->d_sum) {
                    throw std::runtime_error("VisionEncoder: missing FITQ activation scratch");
                }
                // rot_in == 1 with xt == x does not mutate x (fitq_core.h rotate_quant_row).
                kern::fitq_had_in_a8(*dev, stream, x_sub, K, sub, K, nullptr, 1u,
                                     const_cast<float*>(x_sub), fsc->d_q, fsc->d_amax, fsc->d_sum);
                kern::FitqAct act{fsc->d_q, fsc->d_amax, fsc->d_sum, K};
                kern::fitq_gemm(*dev, stream, w.fitq, act, y_sub, sub, N, K);
            } else {
                kern::gemm(*dev, stream, w.type, w.ptr, w.side, x_sub,
                           kern::XKind::F32, y_sub, sub, N, K);
            }
        }
    }

    // Helper: compute bilinear align_corners=True 4-tap indices & weights + 2D (h, w) pos_ids
    // for a batch of preprocessed images (matching HF get_vision_interpolation_indices_and_weights).
    void build_batch_meta(const std::vector<PreprocessedImage>& batch,
                          std::vector<int32_t>& idx4_out, std::vector<float>& w4_out,
                          std::vector<int32_t>& pos_hw_out, std::vector<int32_t>& cu_seqlens_out,
                          std::vector<int32_t>& seq_id_out) const {
        const uint32_t side = spec.num_grid_per_side;
        const uint32_t sm = spec.spatial_merge_size;

        uint32_t total_patches = 0;
        for (const auto& pre : batch) total_patches += pre.n_patches();

        idx4_out.resize(size_t(total_patches) * 4u);
        w4_out.resize(size_t(total_patches) * 4u);
        pos_hw_out.resize(size_t(total_patches) * 2u);
        cu_seqlens_out.clear();
        cu_seqlens_out.reserve(batch.size() + 1u);
        cu_seqlens_out.push_back(0);
        seq_id_out.resize(total_patches);

        size_t p_idx = 0;
        for (size_t im_i = 0; im_i < batch.size(); ++im_i) {
            const auto& pre = batch[im_i];
            const uint32_t gh = pre.grid_h;
            const uint32_t gw = pre.grid_w;
            if (gh == 0 || gw == 0 || (gh % sm) != 0 || (gw % sm) != 0) {
                throw std::runtime_error("VisionEncoder: grid_h/grid_w must be divisible by "
                                         "spatial_merge_size");
            }
            const uint32_t bh_n = gh / sm;
            const uint32_t bw_n = gw / sm;

            for (uint32_t tt = 0; tt < pre.grid_t; ++tt) {
                for (uint32_t bh = 0; bh < bh_n; ++bh) {
                    for (uint32_t bw = 0; bw < bw_n; ++bw) {
                        for (uint32_t ih = 0; ih < sm; ++ih) {
                            for (uint32_t iw = 0; iw < sm; ++iw) {
                                const uint32_t r = bh * sm + ih;
                                const uint32_t c = bw * sm + iw;

                                pos_hw_out[p_idx * 2u + 0u] = int32_t(r);
                                pos_hw_out[p_idx * 2u + 1u] = int32_t(c);
                                seq_id_out[p_idx] = int32_t(im_i);

                                const float fy =
                                    (gh > 1u) ? (float(r) * float(side - 1u) / float(gh - 1u))
                                              : 0.0f;
                                const float fx =
                                    (gw > 1u) ? (float(c) * float(side - 1u) / float(gw - 1u))
                                              : 0.0f;
                                const uint32_t y0 = uint32_t(std::floor(fy));
                                const uint32_t x0 = uint32_t(std::floor(fx));
                                const uint32_t y1 = std::min(y0 + 1u, side - 1u);
                                const uint32_t x1 = std::min(x0 + 1u, side - 1u);
                                const float dy = fy - float(y0);
                                const float dx = fx - float(x0);

                                idx4_out[p_idx * 4u + 0u] = int32_t(y0 * side + x0);
                                idx4_out[p_idx * 4u + 1u] = int32_t(y0 * side + x1);
                                idx4_out[p_idx * 4u + 2u] = int32_t(y1 * side + x0);
                                idx4_out[p_idx * 4u + 3u] = int32_t(y1 * side + x1);

                                w4_out[p_idx * 4u + 0u] = (1.0f - dy) * (1.0f - dx);
                                w4_out[p_idx * 4u + 1u] = (1.0f - dy) * dx;
                                w4_out[p_idx * 4u + 2u] = dy * (1.0f - dx);
                                w4_out[p_idx * 4u + 3u] = dy * dx;
                                ++p_idx;
                            }
                        }
                    }
                }
            }
            cu_seqlens_out.push_back(int32_t(p_idx));
        }
    }

    std::vector<EncodedImage> encode_batch(const std::vector<PreprocessedImage>& batch) {
        if (batch.empty()) return {};
        std::lock_guard<std::mutex> lk(encode_mu);
        if (cpu) return cpu->encode_batch(batch);
        if (!elastic) {
            return encode_batch_loaded(batch);
        }

        // Estimate VRAM needed for weights + transient ViT activations for this batch.
        uint32_t total_patches = 0u;
        for (const auto& pre : batch) total_patches += pre.n_patches();
        const uint64_t act_est =
            uint64_t(total_patches) *
            (uint64_t(spec.hidden_size) * 9ull + uint64_t(spec.intermediate_size) + 1024ull) *
            sizeof(float);
        const uint64_t need_bytes =
            est_vram + std::max<uint64_t>(act_est, 192ull << 20) + (128ull << 20);

        bool borrowed = false;
        if (lender.borrow && dev) {
            uint64_t free_b = 0ull, total_b = 0ull;
            dev->vram_usage(free_b, total_b);
            if (free_b < need_bytes) {
                const uint64_t deficit = need_bytes - free_b;
                borrowed = (lender.borrow(deficit) > 0ull);
            }
        }

        struct ElasticGuard {
            Impl* self;
            bool  borrowed;
            ~ElasticGuard() {
                if (self->dev && self->stream) {
                    try { self->dev->sync_stream(self->stream); } catch (...) {}
                }
                self->unload_weights();
                if (borrowed && self->lender.restore) {
                    try { self->lender.restore(); } catch (...) {}
                }
            }
        } guard{this, borrowed};

        load_weights_from_source();
        return encode_batch_loaded(batch);
    }

    void load_weights_from_source();
    void load_cpu_weights_from_source(uint32_t n_threads);

    std::vector<EncodedImage> encode_batch_loaded(const std::vector<PreprocessedImage>& batch) {
        if (batch.empty()) return {};

        const uint32_t D = spec.hidden_size;
        const uint32_t nh = spec.num_heads;
        const uint32_t hd = spec.head_dim;
        const uint32_t P = spec.patch_size;
        const uint32_t patch_dim = 3u * P * P;
        const uint32_t sm = spec.spatial_merge_size;
        const uint32_t sm_unit = sm * sm;
        const uint32_t merge_dim = D * sm_unit;
        const uint32_t out_dim = spec.projection_dim;

        uint32_t N = 0;
        for (const auto& pre : batch) {
            const uint32_t np = pre.n_patches();
            if (pre.patches.size() != size_t(np) * patch_dim) {
                throw std::runtime_error("VisionEncoder::encode_batch: patch buffer size mismatch");
            }
            N += np;
        }
        const uint32_t N_merged = N / sm_unit;

        std::vector<int32_t> idx4, pos_hw, cu_seqlens, seq_id;
        std::vector<float> w4;
        build_batch_meta(batch, idx4, w4, pos_hw, cu_seqlens, seq_id);

        // Concatenate host patches
        std::vector<float> h_patches(size_t(N) * patch_dim);
        size_t off_p = 0;
        for (const auto& pre : batch) {
            std::memcpy(h_patches.data() + off_p * patch_dim, pre.patches.data(),
                        pre.patches.size() * sizeof(float));
            off_p += pre.n_patches();
        }

        // Persistent ViT workspace arena: all per-image transient buffers below are
        // bump-allocated from one reusable device buffer (one allocation on growth
        // instead of ~350 hipMalloc/hipFree per image). The arena is released in
        // unload_weights() so elastic vision keeps 0 MiB idle VRAM.
        const uint64_t half_d = uint64_t(hd >> 1);
        const uint32_t fitq_chunk_M = has_fitq_weights ? std::min<uint32_t>(N, 8192u) : 0u;
        const uint32_t fitq_max_K =
            has_fitq_weights ? std::max<uint32_t>({D, inter_pad, merge_dim}) : 0u;

        auto f32_bytes = [](uint64_t n) { return n * sizeof(float); };
        const uint64_t bytes_patches = f32_bytes(uint64_t(N) * patch_dim);
        const uint64_t bytes_x = f32_bytes(uint64_t(N) * D);
        const uint64_t bytes_norm = bytes_x;
        const uint64_t bytes_qkv = f32_bytes(uint64_t(N) * 3ull * D);
        const uint64_t bytes_q = bytes_x;
        const uint64_t bytes_k = bytes_x;
        const uint64_t bytes_v = bytes_x;
        const uint64_t bytes_attn = bytes_x;
        const uint64_t bytes_mlp = f32_bytes(uint64_t(N) * inter_pad);
        const uint64_t bytes_idx4 = uint64_t(N) * 4ull * sizeof(int32_t);
        const uint64_t bytes_w4 = f32_bytes(uint64_t(N) * 4ull);
        const uint64_t bytes_pos_hw = uint64_t(N) * 2ull * sizeof(int32_t);
        const uint64_t bytes_cu = uint64_t(cu_seqlens.size()) * sizeof(int32_t);
        const uint64_t bytes_seq = uint64_t(N) * sizeof(int32_t);
        const uint64_t bytes_rope_cos = f32_bytes(uint64_t(N) * half_d);
        const uint64_t bytes_rope_sin = f32_bytes(uint64_t(N) * half_d);
        const uint64_t bytes_fitq_q =
            has_fitq_weights ? uint64_t(fitq_chunk_M) * fitq_max_K : 0ull;
        const uint64_t bytes_fitq_amax =
            has_fitq_weights ? uint64_t(fitq_chunk_M) * sizeof(float) : 0ull;
        const uint64_t bytes_fitq_sum =
            has_fitq_weights ? uint64_t(fitq_chunk_M) * sizeof(int32_t) : 0ull;
        const uint64_t bytes_mm0 = f32_bytes(uint64_t(N_merged) * merge_dim);
        const uint64_t bytes_out = f32_bytes(uint64_t(N_merged) * out_dim);

        const uint64_t arena_need =
            arena_align_up(bytes_patches) + arena_align_up(bytes_x) + arena_align_up(bytes_norm) +
            arena_align_up(bytes_qkv) + arena_align_up(bytes_q) + arena_align_up(bytes_k) +
            arena_align_up(bytes_v) + arena_align_up(bytes_attn) + arena_align_up(bytes_mlp) +
            arena_align_up(bytes_idx4) + arena_align_up(bytes_w4) +
            arena_align_up(bytes_pos_hw) + arena_align_up(bytes_cu) + arena_align_up(bytes_seq) +
            arena_align_up(bytes_rope_cos) + arena_align_up(bytes_rope_sin) +
            arena_align_up(bytes_fitq_q) + arena_align_up(bytes_fitq_amax) +
            arena_align_up(bytes_fitq_sum) + arena_align_up(bytes_mm0) +
            arena_align_up(bytes_out);
        ensure_arena(arena_need);

        auto* d_patches = static_cast<float*>(arena_alloc(bytes_patches));
        auto* d_x = static_cast<float*>(arena_alloc(bytes_x));
        auto* d_norm = static_cast<float*>(arena_alloc(bytes_norm));
        auto* d_qkv = static_cast<float*>(arena_alloc(bytes_qkv));
        auto* d_q = static_cast<float*>(arena_alloc(bytes_q));
        auto* d_k = static_cast<float*>(arena_alloc(bytes_k));
        auto* d_v = static_cast<float*>(arena_alloc(bytes_v));
        auto* d_attn = static_cast<float*>(arena_alloc(bytes_attn));
        auto* d_mlp = static_cast<float*>(arena_alloc(bytes_mlp));
        auto* d_idx4 = static_cast<int32_t*>(arena_alloc(bytes_idx4));
        auto* d_w4 = static_cast<float*>(arena_alloc(bytes_w4));
        auto* d_pos_hw = static_cast<int32_t*>(arena_alloc(bytes_pos_hw));
        auto* d_cu = static_cast<int32_t*>(arena_alloc(bytes_cu));
        auto* d_seq = static_cast<int32_t*>(arena_alloc(bytes_seq));
        auto* d_rope_cos = static_cast<float*>(arena_alloc(bytes_rope_cos));
        auto* d_rope_sin = static_cast<float*>(arena_alloc(bytes_rope_sin));

        // Optional A8 activation scratch for FITQ int8row/kPlain8 ViT weights.
        FitqScratchCtx fsc{};
        if (has_fitq_weights) {
            fsc.d_q = static_cast<int8_t*>(arena_alloc(bytes_fitq_q));
            fsc.d_amax = static_cast<float*>(arena_alloc(bytes_fitq_amax));
            fsc.d_sum = static_cast<int32_t*>(arena_alloc(bytes_fitq_sum));
        }
        auto* d_mm0 = static_cast<float*>(arena_alloc(bytes_mm0));
        auto* d_out = static_cast<float*>(arena_alloc(bytes_out));

        dev->memcpy_h2d(d_patches, h_patches.data(), h_patches.size() * sizeof(float), stream);
        dev->memcpy_h2d(d_idx4, idx4.data(), idx4.size() * sizeof(int32_t), stream);
        dev->memcpy_h2d(d_w4, w4.data(), w4.size() * sizeof(float), stream);
        dev->memcpy_h2d(d_pos_hw, pos_hw.data(), pos_hw.size() * sizeof(int32_t), stream);
        dev->memcpy_h2d(d_cu, cu_seqlens.data(), cu_seqlens.size() * sizeof(int32_t), stream);
        dev->memcpy_h2d(d_seq, seq_id.data(), seq_id.size() * sizeof(int32_t), stream);

        // Precompute 2-D axial RoPE (cos, sin) tables once per image encode and reuse
        // them across all ViT layers (removes 27x FP64 pow/sincos recomputation).
        kern::vision_rope_precompute(*dev, stream, d_pos_hw, d_rope_cos, d_rope_sin, N, hd,
                                     spec.rope_theta);

        // 1. Conv3d patch embedding: (W0 + W1) @ patches + bias
        run_gemm(DevWeight{false, GgmlType::F32, patch_w_f32, {}, {}},
                 d_patches, d_x, N, D, patch_dim, &fsc);
        kern::vision_add_bias(*dev, stream, d_x, patch_b_f32, N, D);

        // 2. Add bilinearly interpolated 2-D position embeddings
        kern::vision_add_pos_embed(*dev, stream, d_x, pos_emb_f32, d_idx4, d_w4, N, D);

        // 3. 27 ViT Transformer blocks
        for (uint32_t il = 0; il < spec.depth; ++il) {
            const auto& blk = blocks[il];

            // LayerNorm1 -> QKV GEMM -> split + bias + 2D axial RoPE (precomputed tables)
            kern::vision_layernorm(*dev, stream, d_x, blk.ln1_w, blk.ln1_b, d_norm, N, D,
                                   spec.ln_eps);
            run_gemm(blk.attn_qkv_w, d_norm, d_qkv, N, 3u * D, D, &fsc);
            kern::vision_qkv_axial_rope_precomputed(*dev, stream, d_qkv, blk.attn_qkv_b, d_rope_cos,
                                                    d_rope_sin, d_q, d_k, d_v, N, nh, hd);

            // Bidirectional Flash-Attention per image -> output proj + bias + residual
            kern::vision_flash_attn(*dev, stream, d_q, d_k, d_v, d_cu, d_seq, d_attn, N, nh, hd);
            run_gemm(blk.attn_out_w, d_attn, d_norm, N, D, D, &fsc);
            kern::vision_add_bias(*dev, stream, d_norm, blk.attn_out_b, N, D);
            kern::vision_add_residual(*dev, stream, d_x, d_norm, uint64_t(N) * D);

            // LayerNorm2 -> MLP (fc1 -> fused bias+gelu_pytorch_tanh -> fc2) + residual
            kern::vision_layernorm(*dev, stream, d_x, blk.ln2_w, blk.ln2_b, d_norm, N, D,
                                   spec.ln_eps);
            if (inter_pad == spec.intermediate_size) {
                run_gemm(blk.ffn_up_w, d_norm, d_mlp, N, spec.intermediate_size, D, &fsc);
                kern::vision_bias_gelu(*dev, stream, d_mlp, blk.ffn_up_b, N,
                                       spec.intermediate_size, spec.mlp_gelu_tanh);
            } else {
                // ffn_up_w was padded on load to inter_pad rows so d_mlp is directly
                // [N, inter_pad] with cols [4304..4319] zeroed by fused bias+GELU.
                run_gemm(blk.ffn_up_w, d_norm, d_mlp, N, inter_pad, D, &fsc);
                kern::vision_bias_gelu(*dev, stream, d_mlp, blk.ffn_up_b, N,
                                       spec.intermediate_size, spec.mlp_gelu_tanh, inter_pad);
            }
            run_gemm(blk.ffn_down_w, d_mlp, d_norm, N, D, inter_pad, &fsc);
            kern::vision_add_bias(*dev, stream, d_norm, blk.ffn_down_b, N, D);
            kern::vision_add_residual(*dev, stream, d_x, d_norm, uint64_t(N) * D);
        }

        // 4. Patch Merger: post_ln(1152) -> view [N_merged, 4608] -> mm.0 -> exact GELU -> mm.2
        kern::vision_layernorm(*dev, stream, d_x, post_ln_w, post_ln_b, d_norm, N, D, spec.ln_eps);

        run_gemm(mm0_w, d_norm, d_mm0, N_merged, merge_dim, merge_dim, &fsc);
        kern::vision_bias_gelu(*dev, stream, d_mm0, mm0_b, N_merged, merge_dim,
                               /*approx_tanh=*/false);
        run_gemm(mm2_w, d_mm0, d_out, N_merged, out_dim, merge_dim, &fsc);
        kern::vision_add_bias(*dev, stream, d_out, mm2_b, N_merged, out_dim);

        std::vector<float> h_out(size_t(N_merged) * out_dim);
        dev->memcpy_d2h(h_out.data(), d_out, h_out.size() * sizeof(float), stream);
        dev->sync_stream(stream);

        std::vector<EncodedImage> results;
        results.reserve(batch.size());
        size_t tok_off = 0;
        for (const auto& pre : batch) {
            EncodedImage enc;
            enc.grid_t = pre.grid_t;
            enc.grid_h = pre.grid_h;
            enc.grid_w = pre.grid_w;
            enc.spatial_merge = sm;
            enc.out_dim = out_dim;
            const size_t nt = enc.n_tokens();
            enc.embeds.assign(h_out.data() + tok_off * out_dim,
                              h_out.data() + (tok_off + nt) * out_dim);
            tok_off += nt;
            results.push_back(std::move(enc));
        }
        return results;
    }
};

bool VisionEncoder::has_embedded_vision(const std::string& path, uint64_t* est_vram_bytes) {
    if (!is_fitq_container(path)) return false;
    try {
        fitq::OpenOptions opt{};
        opt.verify_source_files = false;
        auto fitq = fitq::FitqFile::open(path, opt);
        if (!fitq || !fitq->find("model.visual.patch_embed.proj.weight") ||
            !fitq->find("model.visual.pos_embed.weight") ||
            !fitq->find("model.visual.merger.linear_fc2.weight")) {
            return false;
        }
        if (est_vram_bytes) {
            uint64_t total = 0;
            for (const auto& r : fitq->records()) {
                if (r.name.rfind("model.visual.", 0) != 0) continue;
                if (r.kind == fitq::Kind::Int8Row && r.name != "model.visual.pos_embed.weight") {
                    for (const auto& p : r.parts) total += p.nbytes;
                } else {
                    // Exact biases/norms/pos_embed/patch_embed are uploaded as F32.
                    uint64_t ne = 1;
                    for (uint64_t dim : r.shape) ne *= dim;
                    if (r.name == "model.visual.patch_embed.proj.weight" && r.shape.size() >= 3 &&
                        r.shape[2] > 0) {
                        ne /= r.shape[2]; // temporal dim pre-summed
                    }
                    total += ne * sizeof(float);
                }
            }
            *est_vram_bytes = total;
        }
        return true;
    } catch (...) {
        return false;
    }
}

namespace {

void madvise_pageout_range(const void* ptr, uint64_t nbytes, uint64_t ps) {
    if (!ptr || nbytes < ps * 2ull) return;
    const uint64_t psm = ps - 1ull;
    const uintptr_t lo = (reinterpret_cast<uintptr_t>(ptr) + psm) & ~psm;
    const uintptr_t hi = (reinterpret_cast<uintptr_t>(ptr) + nbytes) & ~psm;
    if (hi > lo) {
#ifdef MADV_PAGEOUT
        ::madvise(reinterpret_cast<void*>(lo), size_t(hi - lo), MADV_PAGEOUT);
#else
        ::madvise(reinterpret_cast<void*>(lo), size_t(hi - lo), MADV_DONTNEED);
#endif
    }
}

} // namespace

void VisionEncoder::Impl::load_weights_from_source() {
    if (weights_loaded) return;
    auto* impl = this;
    rt::Device& d_ref = *this->dev;
    const rt::StreamHandle st_ref = this->stream;
    const std::string& mmproj_or_fitq_path = this->source_path;

    if (is_fitq_container(mmproj_or_fitq_path)) {
        auto fitq = fitq::FitqFile::open(mmproj_or_fitq_path);
        impl->spec = build_vision_spec_fitq(*fitq);
        const auto& s = impl->spec;

        const uint32_t D = s.hidden_size;
        const uint32_t P = s.patch_size;
        const uint32_t patch_dim = 3u * P * P;
        const uint32_t merge_dim = D * s.spatial_merge_size * s.spatial_merge_size;

        // FITQ int8row/kPlain8 only needs K % 16 == 0 (4304 % 16 == 0 -> zero padding!);
        // fall back to 32-alignment only if block 0 MLP uses exact (non-int8row) GEMM.
        bool any_exact_mlp = false;
        for (uint32_t il = 0; il < s.depth; ++il) {
            const std::string pfx = "model.visual.blocks." + std::to_string(il) + ".";
            if (fitq->require(pfx + "mlp.linear_fc2.weight").kind != fitq::Kind::Int8Row) {
                any_exact_mlp = true;
                break;
            }
        }
        impl->inter_pad = align_up_u32(s.intermediate_size, any_exact_mlp ? 32u : 16u);

        // 1. Patch embed: pre-sum temporal dim [D, 3, T, P, P] -> F32 [D, 3*P*P]
        {
            const auto& pe = fitq->require("model.visual.patch_embed.proj.weight");
            if (pe.kind != fitq::Kind::Exact || pe.shape.size() != 5 ||
                uint32_t(pe.shape[0]) != D || uint32_t(pe.shape[1]) != 3u ||
                uint32_t(pe.shape[3]) != P || uint32_t(pe.shape[4]) != P) {
                throw std::runtime_error(
                    "FITQ vision: invalid model.visual.patch_embed.proj.weight shape/kind");
            }
            const uint32_t T_p = uint32_t(pe.shape[2]);
            const uint64_t total_elems = uint64_t(D) * 3ull * T_p * P * P;
            uint64_t nb = 0;
            const uint8_t* raw = fitq->part_data(pe, "data", &nb);
            std::vector<float> full(static_cast<size_t>(total_elems));
            decode_exact_to_f32(pe.dtype, raw, size_t(total_elems), full.data());

            std::vector<float> pw(size_t(D) * patch_dim, 0.0f);
            const size_t hw = size_t(P) * P;
            for (uint32_t oc = 0; oc < D; ++oc) {
                for (uint32_t c = 0; c < 3u; ++c) {
                    for (uint32_t tt = 0; tt < T_p; ++tt) {
                        const size_t src_off = ((size_t(oc) * 3u + c) * T_p + tt) * hw;
                        const size_t dst_off = (size_t(oc) * 3u + c) * hw;
                        for (size_t i = 0; i < hw; ++i) {
                            pw[dst_off + i] += full[src_off + i];
                        }
                    }
                }
            }
            auto* d_pw = static_cast<float*>(
                impl->alloc_dev(pw.size() * sizeof(float), "model.visual.patch_embed.sum"));
            d_ref.memcpy_h2d(d_pw, pw.data(), pw.size() * sizeof(float), st_ref);
            impl->patch_w_f32 = d_pw;
            impl->patch_b_f32 = impl->upload_fitq_f32(*fitq, "model.visual.patch_embed.proj.bias", D);
            impl->pos_emb_f32 = impl->upload_fitq_f32(
                *fitq, "model.visual.pos_embed.weight", uint64_t(s.num_pos_embed) * D);
        }

        // 2. ViT blocks
        impl->blocks.resize(s.depth);
        for (uint32_t il = 0; il < s.depth; ++il) {
            const std::string pfx = "model.visual.blocks." + std::to_string(il) + ".";
            auto& blk = impl->blocks[il];
            blk.ln1_w = impl->upload_fitq_f32(*fitq, pfx + "norm1.weight", D);
            blk.ln1_b = impl->upload_fitq_f32(*fitq, pfx + "norm1.bias", D);
            blk.ln2_w = impl->upload_fitq_f32(*fitq, pfx + "norm2.weight", D);
            blk.ln2_b = impl->upload_fitq_f32(*fitq, pfx + "norm2.bias", D);
            blk.attn_qkv_w = impl->upload_fitq_matrix(*fitq, pfx + "attn.qkv.weight", D, 3u * D);
            blk.attn_qkv_b = impl->upload_fitq_f32(*fitq, pfx + "attn.qkv.bias", 3u * D);
            blk.attn_out_w = impl->upload_fitq_matrix(*fitq, pfx + "attn.proj.weight", D, D);
            blk.attn_out_b = impl->upload_fitq_f32(*fitq, pfx + "attn.proj.bias", D);
            blk.ffn_up_w = impl->upload_fitq_matrix(*fitq, pfx + "mlp.linear_fc1.weight",
                                                    D, s.intermediate_size, 0u, impl->inter_pad);
            blk.ffn_up_b = impl->upload_fitq_f32(*fitq, pfx + "mlp.linear_fc1.bias",
                                                 s.intermediate_size);
            blk.ffn_down_w = impl->upload_fitq_matrix(*fitq, pfx + "mlp.linear_fc2.weight",
                                                      s.intermediate_size, D, impl->inter_pad, 0u);
            blk.ffn_down_b = impl->upload_fitq_f32(*fitq, pfx + "mlp.linear_fc2.bias", D);
        }

        // 3. Post-LN + Merger
        impl->post_ln_w = impl->upload_fitq_f32(*fitq, "model.visual.merger.norm.weight", D);
        impl->post_ln_b = impl->upload_fitq_f32(*fitq, "model.visual.merger.norm.bias", D);
        impl->mm0_w = impl->upload_fitq_matrix(*fitq, "model.visual.merger.linear_fc1.weight",
                                               merge_dim, merge_dim);
        impl->mm0_b = impl->upload_fitq_f32(*fitq, "model.visual.merger.linear_fc1.bias", merge_dim);
        impl->mm2_w = impl->upload_fitq_matrix(*fitq, "model.visual.merger.linear_fc2.weight",
                                               merge_dim, s.projection_dim);
        impl->mm2_b = impl->upload_fitq_f32(*fitq, "model.visual.merger.linear_fc2.bias",
                                            s.projection_dim);

        d_ref.sync_stream(st_ref);

        // Drop FITQ vision mmap pages from OS page cache after VRAM upload.
        const long ps_raw = ::sysconf(_SC_PAGESIZE);
        const uint64_t ps = ps_raw > 0 ? uint64_t(ps_raw) : 4096ull;
        for (const auto& r : fitq->records()) {
            if (r.name.rfind("model.visual.", 0) != 0) continue;
            for (const auto& p : r.parts) {
                uint64_t nb = 0;
                const uint8_t* ptr = fitq->part_data(r, p.name, &nb);
                madvise_pageout_range(ptr, nb, ps);
            }
        }
        impl->est_vram = impl->total_vram;
        impl->weights_loaded = true;
        return;
    }

    GgufFile gguf = GgufFile::open(mmproj_or_fitq_path);
    impl->spec = build_vision_spec(gguf);
    const auto& s = impl->spec;
    impl->inter_pad = align_up_u32(s.intermediate_size, 32u);

    // 0. Upload any F32 .scale side tensors (e.g. for FP8 F8_E4M3 mmproj weights).
    std::map<std::string, SideEntry> side_map;
    for (const auto& t : gguf.tensors()) {
        if (t.name.size() <= 6 || t.name.compare(t.name.size() - 6, 6, ".scale") != 0) continue;
        if (t.ggml_type_id != uint32_t(GgmlType::F32)) {
            throw std::runtime_error("mmproj GGUF: side tensor " + t.name + " is not F32");
        }
        const TensorView tv = gguf.tensor_view(t);
        SideEntry se{};
        se.host_ptr = reinterpret_cast<const float*>(tv.data);
        se.n_dims = t.n_dims;
        for (uint32_t d = 0; d < GGML_MAX_DIMS; ++d) se.ne[d] = t.ne[d];
        void* d_sc = impl->alloc_dev(t.nbytes, t.name.c_str());
        d_ref.memcpy_h2d(d_sc, tv.data, t.nbytes, st_ref);
        se.dev_ptr = d_sc;
        side_map[t.name] = se;
    }

    const uint32_t D = s.hidden_size;
    const uint32_t P = s.patch_size;
    const uint32_t patch_dim = 3u * P * P;
    const uint32_t merge_dim = D * s.spatial_merge_size * s.spatial_merge_size;

    // 1. Patch embed: pre-sum v.patch_embd.weight + v.patch_embd.weight.1 -> F32 [D, 3*P*P]
    {
        const GgufTensorInfo* w0 = gguf.find_tensor("v.patch_embd.weight");
        if (!w0 || tensor_nelements(*w0) != uint64_t(D) * patch_dim) {
            throw std::runtime_error("mmproj GGUF: missing or invalid v.patch_embd.weight");
        }
        std::vector<float> pw(size_t(D) * patch_dim, 0.0f);
        auto accum_patch = [&](const GgufTensorInfo* t) {
            const uint8_t* raw = gguf.tensor_view(*t).data;
            const GgmlType gtype = static_cast<GgmlType>(t->ggml_type_id);
            const auto& ti = ggml_type_info(gtype);
            const uint64_t row_bytes = (uint64_t(patch_dim) / ti.block_size) * ti.type_size;
            std::vector<float> row(patch_dim);
            for (uint32_t r = 0; r < D; ++r) {
                dequantize_row(gtype, raw + r * row_bytes, row.data(), patch_dim);
                for (uint32_t k = 0; k < patch_dim; ++k) {
                    pw[size_t(r) * patch_dim + k] += row[k];
                }
            }
        };
        accum_patch(w0);
        if (const GgufTensorInfo* w1 = gguf.find_tensor("v.patch_embd.weight.1")) {
            if (tensor_nelements(*w1) != uint64_t(D) * patch_dim) {
                throw std::runtime_error("mmproj GGUF: invalid v.patch_embd.weight.1");
            }
            accum_patch(w1);
        }
        auto* d_pw = static_cast<float*>(
            impl->alloc_dev(pw.size() * sizeof(float), "v.patch_embd.sum"));
        d_ref.memcpy_h2d(d_pw, pw.data(), pw.size() * sizeof(float), st_ref);
        impl->patch_w_f32 = d_pw;
        impl->patch_b_f32 = impl->upload_f32_tensor(gguf, "v.patch_embd.bias");
        impl->pos_emb_f32 = impl->upload_f32_tensor(gguf, "v.position_embd.weight");
    }

    // 2. ViT blocks
    impl->blocks.resize(s.depth);
    for (uint32_t il = 0; il < s.depth; ++il) {
        const std::string pfx = "v.blk." + std::to_string(il) + ".";
        auto& blk = impl->blocks[il];
        blk.ln1_w = impl->upload_f32_tensor(gguf, pfx + "ln1.weight");
        blk.ln1_b = impl->upload_f32_tensor(gguf, pfx + "ln1.bias");
        blk.ln2_w = impl->upload_f32_tensor(gguf, pfx + "ln2.weight");
        blk.ln2_b = impl->upload_f32_tensor(gguf, pfx + "ln2.bias");
        blk.attn_qkv_w = impl->upload_matrix_raw(gguf, side_map, pfx + "attn_qkv.weight", D, 3u * D);
        blk.attn_qkv_b = impl->upload_f32_tensor(gguf, pfx + "attn_qkv.bias");
        blk.attn_out_w = impl->upload_matrix_raw(gguf, side_map, pfx + "attn_out.weight", D, D);
        blk.attn_out_b = impl->upload_f32_tensor(gguf, pfx + "attn_out.bias");

        // Pad ffn_up rows from intermediate_size -> inter_pad (zeros) if needed,
        // and pad ffn_down cols from intermediate_size -> inter_pad (zeros).
        if (impl->inter_pad == s.intermediate_size) {
            blk.ffn_up_w =
                impl->upload_matrix_raw(gguf, side_map, pfx + "ffn_up.weight", D, s.intermediate_size);
        } else {
            const std::string uname = pfx + "ffn_up.weight";
            const GgufTensorInfo* t = gguf.find_tensor(uname);
            if (!t || t->n_dims != 2 || uint32_t(t->ne[0]) != D ||
                uint32_t(t->ne[1]) != s.intermediate_size) {
                throw std::runtime_error("mmproj GGUF shape mismatch on " + uname);
            }
            const GgmlType gtype = static_cast<GgmlType>(t->ggml_type_id);
            if (!kern::gemm_supported(gtype)) {
                throw std::runtime_error("mmproj GGUF unsupported quant type on " + uname);
            }
            const auto& ti = ggml_type_info(gtype);
            const uint64_t row_bytes = (uint64_t(D) / ti.block_size) * ti.type_size;
            const uint64_t dst_bytes = uint64_t(impl->inter_pad) * row_bytes;
            std::vector<uint8_t> padded(size_t(dst_bytes), 0u);
            std::memcpy(padded.data(), gguf.tensor_view(*t).data, size_t(t->nbytes));
            void* d = impl->alloc_dev(dst_bytes, uname.c_str());
            d_ref.memcpy_h2d(d, padded.data(), dst_bytes, st_ref);

            kern::SideScale ffn_up_side{};
            if (auto it = side_map.find(scale_name_for(uname)); it != side_map.end()) {
                const SideEntry& se = it->second;
                if (se.n_dims == 2) {
                    throw std::runtime_error("mmproj GGUF: 2-D side scale unsupported on row-padded " + uname);
                }
                const uint64_t count = (se.n_dims >= 1 && se.ne[0] > 0) ? se.ne[0] : 1ull;
                if (count == 1ull) {
                    ffn_up_side = kern::SideScale{se.dev_ptr, impl->inter_pad, 0u};
                } else if (count == s.intermediate_size) {
                    std::vector<float> sc_pad(impl->inter_pad, 0.0f);
                    std::memcpy(sc_pad.data(), se.host_ptr,
                                size_t(s.intermediate_size) * sizeof(float));
                    void* d_sc_pad = impl->alloc_dev(sc_pad.size() * sizeof(float),
                                                     (uname + ".scale.pad").c_str());
                    d_ref.memcpy_h2d(d_sc_pad, sc_pad.data(), sc_pad.size() * sizeof(float), st_ref);
                    ffn_up_side = kern::SideScale{d_sc_pad, 1u, 0u};
                } else {
                    throw std::runtime_error("mmproj GGUF: unexpected side scale length on " + uname);
                }
            }
            blk.ffn_up_w = DevWeight{false, gtype, d, ffn_up_side, {}};
        }
        blk.ffn_up_b = impl->upload_f32_tensor(gguf, pfx + "ffn_up.bias");
        blk.ffn_down_w = impl->upload_matrix_raw(gguf, side_map, pfx + "ffn_down.weight",
                                                 s.intermediate_size, D, impl->inter_pad);
        blk.ffn_down_b = impl->upload_f32_tensor(gguf, pfx + "ffn_down.bias");
    }

    // 3. Post-LN + Merger
    impl->post_ln_w = impl->upload_f32_tensor(gguf, "v.post_ln.weight");
    impl->post_ln_b = impl->upload_f32_tensor(gguf, "v.post_ln.bias");
    impl->mm0_w = impl->upload_matrix_raw(gguf, side_map, "mm.0.weight", merge_dim, merge_dim);
    impl->mm0_b = impl->upload_f32_tensor(gguf, "mm.0.bias");
    impl->mm2_w = impl->upload_matrix_raw(gguf, side_map, "mm.2.weight", merge_dim, s.projection_dim);
    impl->mm2_b = impl->upload_f32_tensor(gguf, "mm.2.bias");

    d_ref.sync_stream(st_ref);

    // Drop mmproj mmap pages from OS page cache after VRAM upload so the
    // file does not linger in host RAM once ~GgufFile() unmaps it.
    {
        const long ps_raw = ::sysconf(_SC_PAGESIZE);
        const uint64_t ps = ps_raw > 0 ? uint64_t(ps_raw) : 4096ull;
        for (const auto& t : gguf.tensors()) {
            const TensorView tv = gguf.tensor_view(t);
            madvise_pageout_range(tv.data, t.nbytes, ps);
        }
    }
    impl->est_vram = impl->total_vram;
    impl->weights_loaded = true;
}

// CPU-only weight loader: same tensor plumbing as load_weights_from_source(), but
// every matrix lands in host RAM (F16/BF16 bits kept verbatim, everything else
// dequantised to fp32) and is handed to a vision_cpu::CpuVit.
void VisionEncoder::Impl::load_cpu_weights_from_source(uint32_t n_threads) {
    using vision_cpu::HostMat;
    vision_cpu::Weights w;
    const std::string& path = source_path;

    auto bits_kind = [](GgmlType t, HostMat::Kind& kind_out) -> bool {
        switch (t) {
            case GgmlType::F32: kind_out = HostMat::Kind::F32; return true;
            case GgmlType::F16: kind_out = HostMat::Kind::F16; return true;
            case GgmlType::BF16: kind_out = HostMat::Kind::BF16; return true;
            default: return false;
        }
    };

    if (is_fitq_container(path)) {
        auto fitq = fitq::FitqFile::open(path);
        w.spec = build_vision_spec_fitq(*fitq);
        const auto& s = w.spec;
        const uint32_t D = s.hidden_size;
        const uint32_t P = s.patch_size;
        const uint32_t patch_dim = 3u * P * P;
        const uint32_t merge_dim = D * s.spatial_merge_size * s.spatial_merge_size;

        auto take_f32 = [&](const std::string& name, uint64_t expected_ne) {
            const auto& r = fitq->require(name);
            uint64_t ne = 1;
            for (uint64_t dim : r.shape) ne *= dim;
            if (expected_ne > 0 && ne != expected_ne) {
                throw std::runtime_error("FITQ vision: element count mismatch on " + name);
            }
            std::vector<float> tmp(static_cast<size_t>(ne));
            if (r.kind == fitq::Kind::Exact) {
                uint64_t nb = 0;
                const uint8_t* raw = fitq->part_data(r, "data", &nb);
                decode_exact_to_f32(r.dtype, raw, size_t(ne), tmp.data());
            } else if (r.kind == fitq::Kind::Int8Row) {
                if (r.shape.size() != 2) {
                    throw std::runtime_error("FITQ vision: expected 2D int8row tensor for " + name);
                }
                const uint64_t rows = r.shape[0];
                const uint32_t cols = uint32_t(r.shape[1]);
                const uint8_t* u8 = fitq->part_data(r, "u8");
                const auto* sc = reinterpret_cast<const uint16_t*>(fitq->part_data(r, "scale"));
                for (uint64_t row = 0; row < rows; ++row) {
                    fitq::decode_int8row_row(u8, sc, cols, row, tmp.data() + row * cols);
                }
            } else {
                throw std::runtime_error("FITQ vision: unsupported kind for " + name);
            }
            return tmp;
        };
        auto take_mat = [&](const std::string& name, uint32_t K, uint32_t N) {
            const auto& r = fitq->require(name);
            if (r.shape.size() != 2 || uint32_t(r.shape[0]) != N || uint32_t(r.shape[1]) != K) {
                throw std::runtime_error("FITQ vision: shape mismatch on " + name);
            }
            HostMat m{};
            m.N = N;
            m.K = K;
            if (r.kind == fitq::Kind::Exact) {
                uint64_t nb = 0;
                const uint8_t* raw = fitq->part_data(r, "data", &nb);
                if (!bits_kind(exact_dtype_to_ggml(r.dtype), m.kind)) {
                    throw std::runtime_error("FITQ vision: unsupported exact dtype on " + name);
                }
                const uint64_t elem = (m.kind == HostMat::Kind::F32) ? 4ull : 2ull;
                if (nb != uint64_t(N) * K * elem) {
                    throw std::runtime_error("FITQ vision: byte size mismatch on " + name);
                }
                m.data.assign(raw, raw + nb);
            } else if (r.kind == fitq::Kind::Int8Row) {
                m.kind = HostMat::Kind::F32;
                m.data.resize(size_t(N) * K * sizeof(float));
                auto* dst = reinterpret_cast<float*>(m.data.data());
                const uint8_t* u8 = fitq->part_data(r, "u8");
                const auto* sc = reinterpret_cast<const uint16_t*>(fitq->part_data(r, "scale"));
                for (uint32_t row = 0; row < N; ++row) {
                    fitq::decode_int8row_row(u8, sc, K, row, dst + size_t(row) * K);
                }
            } else {
                throw std::runtime_error("FITQ vision: unsupported matrix kind on " + name);
            }
            return m;
        };

        {
            const auto& pe = fitq->require("model.visual.patch_embed.proj.weight");
            if (pe.kind != fitq::Kind::Exact || pe.shape.size() != 5 ||
                uint32_t(pe.shape[0]) != D || uint32_t(pe.shape[1]) != 3u ||
                uint32_t(pe.shape[3]) != P || uint32_t(pe.shape[4]) != P) {
                throw std::runtime_error(
                    "FITQ vision: invalid model.visual.patch_embed.proj.weight shape/kind");
            }
            const uint32_t T_p = uint32_t(pe.shape[2]);
            const uint64_t total_elems = uint64_t(D) * 3ull * T_p * P * P;
            uint64_t nb = 0;
            const uint8_t* raw = fitq->part_data(pe, "data", &nb);
            std::vector<float> full(static_cast<size_t>(total_elems));
            decode_exact_to_f32(pe.dtype, raw, size_t(total_elems), full.data());
            w.patch_w.assign(size_t(D) * patch_dim, 0.0f);
            const size_t hw = size_t(P) * P;
            for (uint32_t oc = 0; oc < D; ++oc) {
                for (uint32_t c = 0; c < 3u; ++c) {
                    for (uint32_t tt = 0; tt < T_p; ++tt) {
                        const size_t src_off = ((size_t(oc) * 3u + c) * T_p + tt) * hw;
                        const size_t dst_off = (size_t(oc) * 3u + c) * hw;
                        for (size_t i = 0; i < hw; ++i) w.patch_w[dst_off + i] += full[src_off + i];
                    }
                }
            }
        }
        w.patch_b = take_f32("model.visual.patch_embed.proj.bias", D);
        w.pos_emb = take_f32("model.visual.pos_embed.weight", uint64_t(s.num_pos_embed) * D);

        w.blocks.resize(s.depth);
        for (uint32_t il = 0; il < s.depth; ++il) {
            const std::string pfx = "model.visual.blocks." + std::to_string(il) + ".";
            auto& b = w.blocks[il];
            b.ln1_w = take_f32(pfx + "norm1.weight", D);
            b.ln1_b = take_f32(pfx + "norm1.bias", D);
            b.ln2_w = take_f32(pfx + "norm2.weight", D);
            b.ln2_b = take_f32(pfx + "norm2.bias", D);
            b.qkv_w = take_mat(pfx + "attn.qkv.weight", D, 3u * D);
            b.qkv_b = take_f32(pfx + "attn.qkv.bias", 3u * D);
            b.out_w = take_mat(pfx + "attn.proj.weight", D, D);
            b.out_b = take_f32(pfx + "attn.proj.bias", D);
            b.up_w = take_mat(pfx + "mlp.linear_fc1.weight", D, s.intermediate_size);
            b.up_b = take_f32(pfx + "mlp.linear_fc1.bias", s.intermediate_size);
            b.down_w = take_mat(pfx + "mlp.linear_fc2.weight", s.intermediate_size, D);
            b.down_b = take_f32(pfx + "mlp.linear_fc2.bias", D);
        }
        w.post_ln_w = take_f32("model.visual.merger.norm.weight", D);
        w.post_ln_b = take_f32("model.visual.merger.norm.bias", D);
        w.mm0_w = take_mat("model.visual.merger.linear_fc1.weight", merge_dim, merge_dim);
        w.mm0_b = take_f32("model.visual.merger.linear_fc1.bias", merge_dim);
        w.mm2_w = take_mat("model.visual.merger.linear_fc2.weight", merge_dim, s.projection_dim);
        w.mm2_b = take_f32("model.visual.merger.linear_fc2.bias", s.projection_dim);

        const long ps_raw = ::sysconf(_SC_PAGESIZE);
        const uint64_t ps = ps_raw > 0 ? uint64_t(ps_raw) : 4096ull;
        for (const auto& r : fitq->records()) {
            if (r.name.rfind("model.visual.", 0) != 0) continue;
            for (const auto& prt : r.parts) {
                uint64_t nb = 0;
                const uint8_t* ptr = fitq->part_data(r, prt.name, &nb);
                madvise_pageout_range(ptr, nb, ps);
            }
        }
    } else {
        GgufFile gguf = GgufFile::open(path);
        w.spec = build_vision_spec(gguf);
        const auto& s = w.spec;
        const uint32_t D = s.hidden_size;
        const uint32_t P = s.patch_size;
        const uint32_t patch_dim = 3u * P * P;
        const uint32_t merge_dim = D * s.spatial_merge_size * s.spatial_merge_size;

        // F32 .scale side tensors (FP8 F8_E4M3 mmproj), host pointers only.
        std::map<std::string, SideEntry> side_map;
        for (const auto& t : gguf.tensors()) {
            if (t.name.size() <= 6 || t.name.compare(t.name.size() - 6, 6, ".scale") != 0) continue;
            if (t.ggml_type_id != uint32_t(GgmlType::F32)) {
                throw std::runtime_error("mmproj GGUF: side tensor " + t.name + " is not F32");
            }
            SideEntry se{};
            se.host_ptr = reinterpret_cast<const float*>(gguf.tensor_view(t).data);
            se.n_dims = t.n_dims;
            for (uint32_t d = 0; d < GGML_MAX_DIMS; ++d) se.ne[d] = t.ne[d];
            side_map[t.name] = se;
        }

        auto dequant_rows = [&](const GgufTensorInfo& t, float* dst, uint32_t K, uint32_t N,
                                const SideEntry* se) {
            const GgmlType gtype = static_cast<GgmlType>(t.ggml_type_id);
            if (!dequant_supported(gtype)) {
                throw std::runtime_error("mmproj GGUF unsupported quant type on " + t.name);
            }
            const auto& ti = ggml_type_info(gtype);
            const uint64_t row_bytes = (uint64_t(K) / ti.block_size) * ti.type_size;
            const uint8_t* raw = gguf.tensor_view(t).data;
            for (uint32_t r = 0; r < N; ++r) {
                float* dst_row = dst + size_t(r) * K;
                dequantize_row(gtype, raw + r * row_bytes, dst_row, K);
                if (se && se->host_ptr) {
                    if (se->n_dims == 2 && se->ne[0] > 0 && se->ne[1] > 0) {
                        const uint32_t bk = uint32_t(K / se->ne[0]);
                        const uint32_t bn = uint32_t(N / se->ne[1]);
                        const uint32_t rn = bn ? (r / bn) : 0u;
                        for (uint32_t c = 0; c < K; ++c) {
                            const uint32_t ck = bk ? (c / bk) : 0u;
                            dst_row[c] *= se->host_ptr[size_t(rn) * se->ne[0] + ck];
                        }
                    } else {
                        const uint64_t count = (se->n_dims >= 1 && se->ne[0] > 0) ? se->ne[0] : 1ull;
                        const uint64_t bn = (count == 1ull) ? N : (N / count);
                        const float sc = se->host_ptr[bn ? (r / bn) : 0ull];
                        for (uint32_t c = 0; c < K; ++c) dst_row[c] *= sc;
                    }
                }
            }
        };
        auto take_f32 = [&](const std::string& name, uint64_t expected_ne) {
            const GgufTensorInfo* t = gguf.find_tensor(name);
            if (!t) throw std::runtime_error("mmproj GGUF missing tensor: " + name);
            const uint64_t ne = tensor_nelements(*t);
            if (expected_ne > 0 && ne != expected_ne) {
                throw std::runtime_error("mmproj GGUF: element count mismatch on " + name);
            }
            std::vector<float> tmp(static_cast<size_t>(ne));
            const uint32_t row_elems = uint32_t(t->ne[0]);
            dequant_rows(*t, tmp.data(), row_elems, uint32_t(ne / row_elems), nullptr);
            return tmp;
        };
        auto take_mat = [&](const std::string& name, uint32_t K, uint32_t N) {
            const GgufTensorInfo* t = gguf.find_tensor(name);
            if (!t) throw std::runtime_error("mmproj GGUF missing tensor: " + name);
            if (t->n_dims != 2 || uint32_t(t->ne[0]) != K || uint32_t(t->ne[1]) != N) {
                throw std::runtime_error("mmproj GGUF shape mismatch on " + name);
            }
            const SideEntry* se = nullptr;
            if (auto it = side_map.find(scale_name_for(name)); it != side_map.end()) se = &it->second;
            HostMat m{};
            m.N = N;
            m.K = K;
            HostMat::Kind kind{};
            if (!se && bits_kind(static_cast<GgmlType>(t->ggml_type_id), kind)) {
                m.kind = kind;
                const uint8_t* raw = gguf.tensor_view(*t).data;
                m.data.assign(raw, raw + t->nbytes);
                return m;
            }
            m.kind = HostMat::Kind::F32;
            m.data.resize(size_t(N) * K * sizeof(float));
            dequant_rows(*t, reinterpret_cast<float*>(m.data.data()), K, N, se);
            return m;
        };

        {
            const GgufTensorInfo* w0 = gguf.find_tensor("v.patch_embd.weight");
            if (!w0 || tensor_nelements(*w0) != uint64_t(D) * patch_dim) {
                throw std::runtime_error("mmproj GGUF: missing or invalid v.patch_embd.weight");
            }
            w.patch_w.assign(size_t(D) * patch_dim, 0.0f);
            std::vector<float> tmp(size_t(D) * patch_dim);
            auto accum_patch = [&](const GgufTensorInfo* t) {
                dequant_rows(*t, tmp.data(), patch_dim, D, nullptr);
                for (size_t i = 0; i < tmp.size(); ++i) w.patch_w[i] += tmp[i];
            };
            accum_patch(w0);
            if (const GgufTensorInfo* w1 = gguf.find_tensor("v.patch_embd.weight.1")) {
                if (tensor_nelements(*w1) != uint64_t(D) * patch_dim) {
                    throw std::runtime_error("mmproj GGUF: invalid v.patch_embd.weight.1");
                }
                accum_patch(w1);
            }
        }
        w.patch_b = take_f32("v.patch_embd.bias", D);
        w.pos_emb = take_f32("v.position_embd.weight", uint64_t(s.num_pos_embed) * D);

        w.blocks.resize(s.depth);
        for (uint32_t il = 0; il < s.depth; ++il) {
            const std::string pfx = "v.blk." + std::to_string(il) + ".";
            auto& b = w.blocks[il];
            b.ln1_w = take_f32(pfx + "ln1.weight", D);
            b.ln1_b = take_f32(pfx + "ln1.bias", D);
            b.ln2_w = take_f32(pfx + "ln2.weight", D);
            b.ln2_b = take_f32(pfx + "ln2.bias", D);
            b.qkv_w = take_mat(pfx + "attn_qkv.weight", D, 3u * D);
            b.qkv_b = take_f32(pfx + "attn_qkv.bias", 3u * D);
            b.out_w = take_mat(pfx + "attn_out.weight", D, D);
            b.out_b = take_f32(pfx + "attn_out.bias", D);
            b.up_w = take_mat(pfx + "ffn_up.weight", D, s.intermediate_size);
            b.up_b = take_f32(pfx + "ffn_up.bias", s.intermediate_size);
            b.down_w = take_mat(pfx + "ffn_down.weight", s.intermediate_size, D);
            b.down_b = take_f32(pfx + "ffn_down.bias", D);
        }
        w.post_ln_w = take_f32("v.post_ln.weight", D);
        w.post_ln_b = take_f32("v.post_ln.bias", D);
        w.mm0_w = take_mat("mm.0.weight", merge_dim, merge_dim);
        w.mm0_b = take_f32("mm.0.bias", merge_dim);
        w.mm2_w = take_mat("mm.2.weight", merge_dim, s.projection_dim);
        w.mm2_b = take_f32("mm.2.bias", s.projection_dim);

        const long ps_raw = ::sysconf(_SC_PAGESIZE);
        const uint64_t ps = ps_raw > 0 ? uint64_t(ps_raw) : 4096ull;
        for (const auto& t : gguf.tensors()) {
            const TensorView tv = gguf.tensor_view(t);
            madvise_pageout_range(tv.data, t.nbytes, ps);
        }
    }

    spec = w.spec;
    cpu = std::make_unique<vision_cpu::CpuVit>(std::move(w), n_threads);
    est_vram = 0;
    total_vram = 0;
    weights_loaded = true;
}

std::unique_ptr<VisionEncoder> VisionEncoder::open_cpu(const std::string& mmproj_or_fitq_path,
                                                       uint32_t n_threads) {
    auto impl = std::make_unique<Impl>();
    impl->dev = nullptr;
    impl->stream = nullptr;
    impl->source_path = mmproj_or_fitq_path;
    impl->elastic = false;
    impl->load_cpu_weights_from_source(n_threads);
    return std::unique_ptr<VisionEncoder>(new VisionEncoder(std::move(impl)));
}

std::unique_ptr<VisionEncoder> VisionEncoder::open(const std::string& mmproj_or_fitq_path,
                                                   rt::Device& dev, rt::StreamHandle stream) {
    auto impl = std::make_unique<Impl>();
    impl->dev = &dev;
    impl->stream = stream;
    impl->source_path = mmproj_or_fitq_path;
    impl->elastic = false;
    impl->load_weights_from_source();
    return std::unique_ptr<VisionEncoder>(new VisionEncoder(std::move(impl)));
}

std::unique_ptr<VisionEncoder> VisionEncoder::open_elastic(const std::string& mmproj_or_fitq_path,
                                                           rt::Device& dev, rt::StreamHandle stream,
                                                           VisionVramLender lender) {
    auto impl = std::make_unique<Impl>();
    impl->dev = &dev;
    impl->stream = stream;
    impl->source_path = mmproj_or_fitq_path;
    impl->elastic = true;
    impl->lender = std::move(lender);

    if (is_fitq_container(mmproj_or_fitq_path)) {
        uint64_t est = 0ull;
        if (!has_embedded_vision(mmproj_or_fitq_path, &est)) {
            throw std::runtime_error("FITQ vision: missing embedded model.visual.* tensors in " +
                                     mmproj_or_fitq_path);
        }
        fitq::OpenOptions opt{};
        opt.verify_source_files = false;
        auto fitq = fitq::FitqFile::open(mmproj_or_fitq_path, opt);
        impl->spec = build_vision_spec_fitq(*fitq);
        impl->est_vram = est;
    } else {
        GgufFile gguf = GgufFile::open(mmproj_or_fitq_path);
        impl->spec = build_vision_spec(gguf);
        uint64_t est = 0ull;
        for (const auto& t : gguf.tensors()) est += t.nbytes;
        impl->est_vram = est;
    }
    return std::unique_ptr<VisionEncoder>(new VisionEncoder(std::move(impl)));
}

VisionEncoder::VisionEncoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
VisionEncoder::~VisionEncoder() = default;

const VisionSpec& VisionEncoder::spec() const { return impl_->spec; }
uint64_t          VisionEncoder::vram_bytes() const { return impl_->total_vram; }
uint64_t          VisionEncoder::estimated_vram_bytes() const { return impl_->est_vram; }
bool              VisionEncoder::is_elastic() const { return impl_->elastic; }
bool              VisionEncoder::is_cpu() const { return impl_->cpu != nullptr; }
uint64_t          VisionEncoder::host_bytes() const {
    return impl_->cpu ? impl_->cpu->weight_bytes() : 0ull;
}
uint32_t VisionEncoder::cpu_threads() const { return impl_->cpu ? impl_->cpu->n_threads() : 0u; }
const char* VisionEncoder::cpu_isa() const { return impl_->cpu ? impl_->cpu->isa_name() : "none"; }

void VisionEncoder::validate_for_model(const ModelSpec& model_spec) const {
    if (impl_->spec.projection_dim != model_spec.hidden) {
        throw std::runtime_error("VisionEncoder: mmproj projection_dim (" +
                                 std::to_string(impl_->spec.projection_dim) +
                                 ") does not match LLM hidden size (" +
                                 std::to_string(model_spec.hidden) + ")");
    }
}

EncodedImage VisionEncoder::encode(const RawImage& img, uint64_t min_pixels, uint64_t max_pixels) {
    PreprocessedImage pre = preprocess_image(img, impl_->spec, min_pixels, max_pixels);
    return encode_patches(pre);
}

EncodedImage VisionEncoder::encode_patches(const PreprocessedImage& pre) {
    std::vector<PreprocessedImage> one = {pre};
    auto res = impl_->encode_batch(one);
    return std::move(res[0]);
}

std::vector<EncodedImage> VisionEncoder::encode_batch(
    const std::vector<PreprocessedImage>& batch) {
    return impl_->encode_batch(batch);
}

} // namespace ember
