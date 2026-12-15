// ember — DFlash2 spec parser and unified weight loader (HF Safetensors + FITQ .fitq).
// See include/ember/dflash2.h and docs/DFLASH2_PLAN.md §2.
#include "ember/dflash2.h"

#include "ember/fitq.h"
#include "ember/safetensors.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace ember {

namespace {

namespace fs = std::filesystem;

std::string read_text_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) {
        throw std::runtime_error("dflash2: cannot open config file '" + p.string() + "'");
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

const mjson::Value* find_nested(const mjson::Value& root, const char* key,
                                const char* sub1 = nullptr, const char* sub2 = nullptr) {
    if (const mjson::Value* v = root.find(key)) return v;
    if (sub1) {
        if (const mjson::Value* s1 = root.find(sub1); s1 && s1->is_object()) {
            if (const mjson::Value* v = s1->find(key)) return v;
        }
    }
    if (sub2) {
        if (const mjson::Value* s2 = root.find(sub2); s2 && s2->is_object()) {
            if (const mjson::Value* v = s2->find(key)) return v;
        }
    }
    return nullptr;
}

uint32_t req_u32(const mjson::Value& cfg, const char* key, const char* sub1 = nullptr) {
    const mjson::Value* v = find_nested(cfg, key, sub1);
    if (!v || !v->is_int() || !v->int_fits || v->i <= 0 || v->i > int64_t(UINT32_MAX)) {
        throw std::runtime_error(std::string("dflash2: config missing/invalid positive integer '") +
                                 key + "'");
    }
    return uint32_t(v->i);
}

uint32_t opt_u32(const mjson::Value& cfg, const char* key, uint32_t def,
                 const char* sub1 = nullptr) {
    const mjson::Value* v = find_nested(cfg, key, sub1);
    if (!v || v->is_null()) return def;
    if (!v->is_int() || !v->int_fits || v->i < 0 || v->i > int64_t(UINT32_MAX)) {
        throw std::runtime_error(std::string("dflash2: config invalid integer '") + key + "'");
    }
    return uint32_t(v->i);
}

int32_t opt_i32(const mjson::Value& cfg, const char* key, int32_t def,
                const char* sub1 = nullptr) {
    const mjson::Value* v = find_nested(cfg, key, sub1);
    if (!v || v->is_null()) return def;
    if (!v->is_int() || !v->int_fits || v->i < INT32_MIN || v->i > INT32_MAX) {
        throw std::runtime_error(std::string("dflash2: config invalid int32 '") + key + "'");
    }
    return int32_t(v->i);
}

float opt_f32(const mjson::Value& cfg, const char* key, float def,
              const char* sub1 = nullptr, const char* sub2 = nullptr) {
    const mjson::Value* v = find_nested(cfg, key, sub1, sub2);
    if (!v || v->is_null()) return def;
    if (v->is_real()) return float(v->d);
    if (v->is_int() && v->int_fits) return float(v->i);
    throw std::runtime_error(std::string("dflash2: config invalid number '") + key + "'");
}

bool opt_bool(const mjson::Value& cfg, const char* key, bool def,
              const char* sub1 = nullptr) {
    const mjson::Value* v = find_nested(cfg, key, sub1);
    if (!v || v->is_null()) return def;
    if (!v->is_bool()) {
        throw std::runtime_error(std::string("dflash2: config invalid bool '") + key + "'");
    }
    return v->b;
}

float bf16_to_f32(uint16_t b) {
    uint32_t bits = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

uint16_t f32_to_bf16_rne(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return uint16_t(bits >> 16);
}

std::vector<float> safetensor_to_f32(const SafetensorsTensor& t) {
    const uint64_t n = t.numel();
    std::vector<float> out(static_cast<size_t>(n));
    if (t.dtype == SafetensorsDtype::F32) {
        std::memcpy(out.data(), t.data, size_t(n) * sizeof(float));
    } else if (t.dtype == SafetensorsDtype::BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(t.data);
        for (uint64_t i = 0; i < n; ++i) out[size_t(i)] = bf16_to_f32(src[i]);
    } else if (t.dtype == SafetensorsDtype::F16) {
        const auto* src = reinterpret_cast<const uint16_t*>(t.data);
        for (uint64_t i = 0; i < n; ++i) out[size_t(i)] = fitq::f16_to_f32(src[i]);
    } else {
        throw std::runtime_error("dflash2: tensor '" + t.name + "' has unsupported float dtype '" +
                                 safetensors_dtype_name(t.dtype) + "'");
    }
    return out;
}

std::vector<uint16_t> safetensor_to_bf16(const SafetensorsTensor& t) {
    const uint64_t n = t.numel();
    std::vector<uint16_t> out(static_cast<size_t>(n));
    if (t.dtype == SafetensorsDtype::BF16) {
        std::memcpy(out.data(), t.data, size_t(n) * sizeof(uint16_t));
    } else if (t.dtype == SafetensorsDtype::F32) {
        const auto* src = reinterpret_cast<const float*>(t.data);
        for (uint64_t i = 0; i < n; ++i) out[size_t(i)] = f32_to_bf16_rne(src[i]);
    } else if (t.dtype == SafetensorsDtype::F16) {
        const auto* src = reinterpret_cast<const uint16_t*>(t.data);
        for (uint64_t i = 0; i < n; ++i) out[size_t(i)] = f32_to_bf16_rne(fitq::f16_to_f32(src[i]));
    } else {
        throw std::runtime_error("dflash2: tensor '" + t.name + "' cannot convert dtype '" +
                                 safetensors_dtype_name(t.dtype) + "' to BF16");
    }
    return out;
}

void check_shape_eq(const std::string& name, const std::vector<uint64_t>& got,
                    std::initializer_list<uint64_t> want) {
    if (got.size() != want.size() || !std::equal(got.begin(), got.end(), want.begin())) {
        std::ostringstream o;
        o << "dflash2: tensor '" << name << "' shape mismatch: got [";
        for (size_t i = 0; i < got.size(); ++i) o << (i ? "," : "") << got[i];
        o << "], expected [";
        size_t j = 0;
        for (uint64_t w : want) o << (j++ ? "," : "") << w;
        o << "]";
        throw std::runtime_error(o.str());
    }
}

bool is_fitq_path(const std::string& path_in) {
    std::error_code ec;
    const fs::path p(path_in);
    if (fs::is_directory(p, ec)) {
        for (const auto& de : fs::directory_iterator(p, ec)) {
            if (de.is_regular_file(ec) && de.path().extension() == ".fitq") return true;
        }
        return false;
    }
    if (p.extension() == ".fitq") return true;
    std::ifstream in(p, std::ios::binary);
    char magic[4] = {};
    if (in.read(magic, 4) && std::memcmp(magic, "FITQ", 4) == 0) return true;
    return false;
}

const void* upload_dev_bytes(rt::Device& dev, DFlash2Weights& out, const void* src, uint64_t nbytes,
                             const std::string& label) {
    rt::DeviceBuffer buf = dev.alloc(nbytes, label, rt::MemClass::Weights);
    dev.memcpy_h2d(buf.dev, src, nbytes);
    const void* ptr = buf.dev;
    out.vram_bytes += nbytes;
    out.owned_dev_bufs.push_back(buf);
    return ptr;
}

const uint16_t* upload_host_bf16(rt::Device& /*dev*/, DFlash2Weights& out, const void* src,
                                 uint64_t nbytes, const std::string& /*label*/) {
    // CPU-only candidate selector codebooks: store in plain pageable host RAM
    // instead of hipHostMalloc pinned GTT memory (~254 MiB freed).
    std::vector<uint16_t> buf(size_t(nbytes / sizeof(uint16_t)));
    if (nbytes > 0) std::memcpy(buf.data(), src, size_t(nbytes));
    const uint16_t* ptr = buf.data();
    out.pinned_host_bytes += nbytes;
    out.owned_host_plain.push_back(std::move(buf));
    return ptr;
}

} // namespace

// ---------------------------------------------------------------------------
// DFlash2Spec
// ---------------------------------------------------------------------------
void DFlash2Spec::validate() const {
    if (num_hidden_layers == 0) throw std::runtime_error("dflash2: num_hidden_layers must be > 0");
    if (hidden_size == 0) throw std::runtime_error("dflash2: hidden_size must be > 0");
    if (intermediate_size == 0) throw std::runtime_error("dflash2: intermediate_size must be > 0");
    if (num_attention_heads == 0) throw std::runtime_error("dflash2: num_attention_heads must be > 0");
    if (num_key_value_heads == 0) throw std::runtime_error("dflash2: num_key_value_heads must be > 0");
    if (num_attention_heads % num_key_value_heads != 0) {
        throw std::runtime_error("dflash2: num_attention_heads must be divisible by num_key_value_heads");
    }
    if (head_dim == 0 || (head_dim & 1u) != 0) {
        throw std::runtime_error("dflash2: head_dim must be a positive even integer");
    }
    if (vocab_size == 0) throw std::runtime_error("dflash2: vocab_size must be > 0");
    if (sliding_window == 0) throw std::runtime_error("dflash2: sliding_window must be > 0");
    if (block_size < 2) throw std::runtime_error("dflash2: block_size must be >= 2");
    if (target_layer_ids.empty()) {
        throw std::runtime_error("dflash2: target_layer_ids must be non-empty");
    }
    if (conv_kernel_size == 0) throw std::runtime_error("dflash2: conv_kernel_size must be > 0");
    if (conv_group_size == 0 || hidden_size % conv_group_size != 0) {
        throw std::runtime_error("dflash2: hidden_size must be divisible by conv_group_size");
    }
    if (selector_rank == 0) throw std::runtime_error("dflash2: selector_rank must be > 0");
    if (selector_top_k == 0) throw std::runtime_error("dflash2: selector_top_k must be > 0");
    if (rope_theta <= 0.0f || !std::isfinite(rope_theta)) {
        throw std::runtime_error("dflash2: rope_theta must be positive and finite");
    }
    if (partial_rotary_factor <= 0.0f || partial_rotary_factor > 1.0f) {
        throw std::runtime_error("dflash2: partial_rotary_factor must be in (0, 1]");
    }
    const uint32_t rdim = rope_dims();
    if (rdim == 0 || rdim > head_dim || (rdim & 1u) != 0) {
        throw std::runtime_error("dflash2: rope_dims must be even and in [2, head_dim]");
    }
    if (use_gemma_norm) {
        throw std::runtime_error("dflash2: use_gemma_norm must be false (DFlash2 uses plain RMSNorm w)");
    }
}

DFlash2Spec DFlash2Spec::from_json(const mjson::Value& cfg) {
    if (!cfg.is_object()) {
        throw std::runtime_error("dflash2: config JSON must be an object");
    }

    DFlash2Spec s;
    s.num_hidden_layers = req_u32(cfg, "num_hidden_layers");
    s.hidden_size = req_u32(cfg, "hidden_size");
    s.intermediate_size = req_u32(cfg, "intermediate_size");
    s.num_attention_heads = req_u32(cfg, "num_attention_heads");
    s.num_key_value_heads = req_u32(cfg, "num_key_value_heads");
    s.head_dim = opt_u32(cfg, "head_dim", s.hidden_size / s.num_attention_heads);
    s.vocab_size = opt_u32(cfg, "vocab_size", 248320u);
    s.rms_norm_eps = opt_f32(cfg, "rms_norm_eps", 1e-6f);
    s.sliding_window = opt_u32(cfg, "sliding_window", 2048u, "dflash_config");
    s.is_causal = opt_bool(cfg, "is_causal", true, "dflash_config");
    s.rope_theta = opt_f32(cfg, "rope_theta", 10000000.0f, "rope_parameters", "rope_scaling");
    s.partial_rotary_factor = opt_f32(cfg, "partial_rotary_factor", 1.0f, "rope_parameters");
    s.block_size = opt_u32(cfg, "block_size", 8u, "dflash_config");
    s.mask_token_id = opt_i32(cfg, "mask_token_id", 248077, "dflash_config");
    s.conv_kernel_size = opt_u32(cfg, "conv_kernel_size", 2u, "dflash_config");
    s.conv_group_size = opt_u32(cfg, "conv_group_size", 16u, "dflash_config");
    s.selector_rank = opt_u32(cfg, "selector_rank", 256u, "dflash_config");
    s.selector_top_k = opt_u32(cfg, "selector_top_k", 16u, "dflash_config");
    s.output_multiplier = opt_f32(cfg, "output_multiplier", 1.0f, "dflash_config");
    s.final_logit_softcapping = opt_f32(cfg, "final_logit_softcapping", 0.0f, "dflash_config");
    s.has_embed_tokens = opt_bool(cfg, "has_embed_tokens", false, "dflash_config");
    s.use_gemma_norm = opt_bool(cfg, "use_gemma_norm", false, "dflash_config");

    const mjson::Value* taps = find_nested(cfg, "target_layer_ids", "dflash_config");
    if (!taps || !taps->is_array() || taps->arr.empty()) {
        throw std::runtime_error("dflash2: config missing non-empty array 'target_layer_ids'");
    }
    s.target_layer_ids.reserve(taps->arr.size());
    for (const auto& elem : taps->arr) {
        if (!elem.is_int() || !elem.int_fits || elem.i < 0 || elem.i > int64_t(UINT32_MAX)) {
            throw std::runtime_error("dflash2: target_layer_ids entries must be non-negative integers");
        }
        s.target_layer_ids.push_back(uint32_t(elem.i));
    }

    s.validate();
    return s;
}

DFlash2Spec DFlash2Spec::from_config_file(const std::string& config_json_path) {
    const std::string text = read_text_file(fs::path(config_json_path));
    mjson::Value root;
    try {
        root = mjson::parse(text);
    } catch (const std::exception& e) {
        throw std::runtime_error("dflash2: bad config JSON '" + config_json_path + "': " + e.what());
    }
    return from_json(root);
}

// ---------------------------------------------------------------------------
// DFlash2Weights lifecycle
// ---------------------------------------------------------------------------
DFlash2Weights::~DFlash2Weights() { release(); }

DFlash2Weights::DFlash2Weights(DFlash2Weights&& other) noexcept
    : spec(std::move(other.spec)),
      container(other.container),
      source_path(std::move(other.source_path)),
      codebooks_in_ram(other.codebooks_in_ram),
      vram_bytes(other.vram_bytes),
      pinned_host_bytes(other.pinned_host_bytes),
      fc(std::move(other.fc)),
      hidden_norm_f32(other.hidden_norm_f32),
      norm_f32(other.norm_f32),
      layers(std::move(other.layers)),
      selector_hidden_proj(std::move(other.selector_hidden_proj)),
      pred_codebook_dev(other.pred_codebook_dev),
      succ_codebook_dev(other.succ_codebook_dev),
      pred_codebook_host(other.pred_codebook_host),
      succ_codebook_host(other.succ_codebook_host),
      owner_dev(other.owner_dev),
      owned_dev_bufs(std::move(other.owned_dev_bufs)),
      owned_host_bufs(std::move(other.owned_host_bufs)),
      owned_host_plain(std::move(other.owned_host_plain)) {
    other.owner_dev = nullptr;
    other.owned_dev_bufs.clear();
    other.owned_host_bufs.clear();
    other.owned_host_plain.clear();
    other.pred_codebook_dev = nullptr;
    other.succ_codebook_dev = nullptr;
    other.pred_codebook_host = nullptr;
    other.succ_codebook_host = nullptr;
    other.vram_bytes = 0;
    other.pinned_host_bytes = 0;
}

DFlash2Weights& DFlash2Weights::operator=(DFlash2Weights&& other) noexcept {
    if (this == &other) return *this;
    release();
    spec = std::move(other.spec);
    container = other.container;
    source_path = std::move(other.source_path);
    codebooks_in_ram = other.codebooks_in_ram;
    vram_bytes = other.vram_bytes;
    pinned_host_bytes = other.pinned_host_bytes;
    fc = std::move(other.fc);
    hidden_norm_f32 = other.hidden_norm_f32;
    norm_f32 = other.norm_f32;
    layers = std::move(other.layers);
    selector_hidden_proj = std::move(other.selector_hidden_proj);
    pred_codebook_dev = other.pred_codebook_dev;
    succ_codebook_dev = other.succ_codebook_dev;
    pred_codebook_host = other.pred_codebook_host;
    succ_codebook_host = other.succ_codebook_host;
    owner_dev = other.owner_dev;
    owned_dev_bufs = std::move(other.owned_dev_bufs);
    owned_host_bufs = std::move(other.owned_host_bufs);
    owned_host_plain = std::move(other.owned_host_plain);
    other.owner_dev = nullptr;
    other.owned_dev_bufs.clear();
    other.owned_host_bufs.clear();
    other.owned_host_plain.clear();
    other.pred_codebook_dev = nullptr;
    other.succ_codebook_dev = nullptr;
    other.pred_codebook_host = nullptr;
    other.succ_codebook_host = nullptr;
    other.vram_bytes = 0;
    other.pinned_host_bytes = 0;
    return *this;
}

void DFlash2Weights::release() {
    if (owner_dev) {
        for (auto& b : owned_dev_bufs) owner_dev->free(b);
        for (auto& b : owned_host_bufs) owner_dev->free_host(b);
    }
    owned_dev_bufs.clear();
    owned_host_bufs.clear();
    owned_host_plain.clear();
    pred_codebook_dev = nullptr;
    succ_codebook_dev = nullptr;
    pred_codebook_host = nullptr;
    succ_codebook_host = nullptr;
    owner_dev = nullptr;
    vram_bytes = 0;
    pinned_host_bytes = 0;
}

// ---------------------------------------------------------------------------
// Safetensors loader
// ---------------------------------------------------------------------------
namespace {

DFlash2Weights load_from_safetensors(rt::Device& dev, const std::string& path,
                                     const DFlash2LoadOptions& opt) {
    auto st = SafetensorsSet::open(path);
    const fs::path cfg_path = fs::path(st->root_dir()) / "config.json";
    if (!fs::is_regular_file(cfg_path)) {
        throw std::runtime_error("dflash2: missing config.json in '" + st->root_dir() + "'");
    }

    DFlash2Weights out;
    out.owner_dev = &dev;
    out.container = DFlash2ContainerKind::Safetensors;
    out.source_path = path;
    out.codebooks_in_ram = opt.codebooks_in_ram;
    out.spec = DFlash2Spec::from_config_file(cfg_path.string());

    const DFlash2Spec& s = out.spec;
    const uint32_t H = s.hidden_size;
    const uint32_t I = s.intermediate_size;
    const uint32_t q_dim = s.q_dim();
    const uint32_t kv_dim = s.kv_dim();
    const uint32_t hd = s.head_dim;
    const uint32_t fc_in = s.fc_in_dim();
    const uint32_t kp_out = s.conv_proj_out_dim();
    const uint32_t R = s.selector_rank;
    const uint32_t V = s.vocab_size;

    auto upload_f32_1d = [&](const std::string& name, uint64_t len) -> const float* {
        const SafetensorsTensor& t = st->require(name);
        check_shape_eq(name, t.shape, {len});
        std::vector<float> f = safetensor_to_f32(t);
        return static_cast<const float*>(
            upload_dev_bytes(dev, out, f.data(), uint64_t(f.size()) * sizeof(float),
                             "dflash2." + name));
    };

    auto upload_f32_3d = [&](const std::string& name, uint64_t d0, uint64_t d1,
                             uint64_t d2) -> const float* {
        const SafetensorsTensor& t = st->require(name);
        check_shape_eq(name, t.shape, {d0, d1, d2});
        std::vector<float> f = safetensor_to_f32(t);
        return static_cast<const float*>(
            upload_dev_bytes(dev, out, f.data(), uint64_t(f.size()) * sizeof(float),
                             "dflash2." + name));
    };

    auto upload_linear_bf16 = [&](const std::string& name, uint32_t N,
                                  uint32_t K) -> DFlash2LinearWeight {
        const SafetensorsTensor& t = st->require(name);
        check_shape_eq(name, t.shape, {uint64_t(N), uint64_t(K)});
        DFlash2LinearWeight w;
        w.is_fitq = false;
        w.type = GgmlType::BF16;
        w.N = N;
        w.K = K;
        if (t.dtype == SafetensorsDtype::BF16) {
            w.ptr = upload_dev_bytes(dev, out, t.data, t.nbytes, "dflash2." + name);
        } else {
            std::vector<uint16_t> bf = safetensor_to_bf16(t);
            w.ptr = upload_dev_bytes(dev, out, bf.data(), uint64_t(bf.size()) * sizeof(uint16_t),
                                     "dflash2." + name);
        }
        return w;
    };

    auto upload_codebook = [&](const std::string& name, const uint16_t*& dst_dev,
                               const uint16_t*& dst_host) {
        const SafetensorsTensor& t = st->require(name);
        check_shape_eq(name, t.shape, {uint64_t(V), uint64_t(R)});
        const uint64_t nbytes = uint64_t(V) * uint64_t(R) * sizeof(uint16_t);
        if (t.dtype == SafetensorsDtype::BF16) {
            if (opt.codebooks_in_ram) {
                dst_host = upload_host_bf16(dev, out, t.data, nbytes, "dflash2." + name);
            } else {
                dst_dev = static_cast<const uint16_t*>(
                    upload_dev_bytes(dev, out, t.data, nbytes, "dflash2." + name));
            }
        } else {
            std::vector<uint16_t> bf = safetensor_to_bf16(t);
            if (opt.codebooks_in_ram) {
                dst_host = upload_host_bf16(dev, out, bf.data(), nbytes, "dflash2." + name);
            } else {
                dst_dev = static_cast<const uint16_t*>(
                    upload_dev_bytes(dev, out, bf.data(), nbytes, "dflash2." + name));
            }
        }
    };

    out.fc = upload_linear_bf16("fc.weight", H, fc_in);
    out.hidden_norm_f32 = upload_f32_1d("hidden_norm.weight", H);
    out.norm_f32 = upload_f32_1d("norm.weight", H);

    out.layers.resize(s.num_hidden_layers);
    for (uint32_t i = 0; i < s.num_hidden_layers; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        DFlash2LayerWeights& lw = out.layers[i];

        lw.input_layernorm_f32 = upload_f32_1d(p + "input_layernorm.weight", H);
        lw.post_attention_layernorm_f32 = upload_f32_1d(p + "post_attention_layernorm.weight", H);

        lw.attention_conv.base_kernel_f32 =
            upload_f32_3d(p + "attention_conv.base_kernel", 2u, s.conv_kernel_size, H);
        lw.attention_conv.kernel_projection =
            upload_linear_bf16(p + "attention_conv.kernel_projection.weight", kp_out, H);

        lw.mlp_conv.base_kernel_f32 =
            upload_f32_3d(p + "mlp_conv.base_kernel", 2u, s.conv_kernel_size, H);
        lw.mlp_conv.kernel_projection =
            upload_linear_bf16(p + "mlp_conv.kernel_projection.weight", kp_out, H);

        lw.q_proj = upload_linear_bf16(p + "self_attn.q_proj.weight", q_dim, H);
        lw.k_proj = upload_linear_bf16(p + "self_attn.k_proj.weight", kv_dim, H);
        lw.v_proj = upload_linear_bf16(p + "self_attn.v_proj.weight", kv_dim, H);
        lw.o_proj = upload_linear_bf16(p + "self_attn.o_proj.weight", H, q_dim);
        lw.q_norm_f32 = upload_f32_1d(p + "self_attn.q_norm.weight", hd);
        lw.k_norm_f32 = upload_f32_1d(p + "self_attn.k_norm.weight", hd);

        lw.gate_proj = upload_linear_bf16(p + "mlp.gate_proj.weight", I, H);
        lw.up_proj = upload_linear_bf16(p + "mlp.up_proj.weight", I, H);
        lw.down_proj = upload_linear_bf16(p + "mlp.down_proj.weight", H, I);
    }

    out.selector_hidden_proj =
        upload_linear_bf16("candidate_selector.hidden_projection.weight", R, H);
    upload_codebook("candidate_selector.predecessor_codebook", out.pred_codebook_dev,
                    out.pred_codebook_host);
    upload_codebook("candidate_selector.successor_codebook", out.succ_codebook_dev,
                    out.succ_codebook_host);

    return out;
}

// ---------------------------------------------------------------------------
// FITQ .fitq loader
// ---------------------------------------------------------------------------
const mjson::Value& extract_fitq_draft_config(const fitq::FitqFile& ff,
                                              std::string& out_target_model_type) {
    const mjson::Value& meta = ff.meta();
    if (const mjson::Value* drafter = meta.find("drafter"); drafter && drafter->is_object()) {
        if (const mjson::Value* target = drafter->find("target"); target && target->is_object()) {
            if (const mjson::Value* mt = target->find("model_type"); mt && mt->is_string()) {
                out_target_model_type = mt->s;
            }
        }
        if (const mjson::Value* src = drafter->find("source"); src && src->is_object()) {
            if (const mjson::Value* cfg = src->find("config"); cfg && cfg->is_object()) {
                return *cfg;
            }
        }
        if (const mjson::Value* cfg = drafter->find("config"); cfg && cfg->is_object()) {
            return *cfg;
        }
    }
    if (const mjson::Value* model = meta.find("model"); model && model->is_object()) {
        if (const mjson::Value* cfg = model->find("config"); cfg && cfg->is_object()) {
            return *cfg;
        }
    }
    throw std::runtime_error("dflash2: FITQ file '" + ff.path() +
                             "' missing meta.drafter.source.config (and meta.model.config)");
}

DFlash2Weights load_from_fitq(rt::Device& dev, const std::string& path,
                              const DFlash2LoadOptions& opt) {
    fitq::OpenOptions fopt;
    fopt.verify_payload_sha256 = opt.verify_fitq_payload_sha256;
    fopt.verify_source_files = opt.verify_fitq_source_files;
    auto ff = fitq::FitqFile::open(path, fopt);

    DFlash2Weights out;
    out.owner_dev = &dev;
    out.container = DFlash2ContainerKind::Fitq;
    out.source_path = ff->path();
    out.codebooks_in_ram = opt.codebooks_in_ram;

    std::string target_mt;
    const mjson::Value& cfg = extract_fitq_draft_config(*ff, target_mt);
    out.spec = DFlash2Spec::from_json(cfg);
    out.spec.target_model_type = target_mt;

    if (!opt.expected_target_model_type.empty() && !target_mt.empty() &&
        target_mt != opt.expected_target_model_type) {
        throw std::runtime_error("dflash2: FITQ drafter target model_type '" + target_mt +
                                 "' does not match expected '" + opt.expected_target_model_type +
                                 "'");
    }

    const DFlash2Spec& s = out.spec;
    const uint32_t H = s.hidden_size;
    const uint32_t I = s.intermediate_size;
    const uint32_t q_dim = s.q_dim();
    const uint32_t kv_dim = s.kv_dim();
    const uint32_t hd = s.head_dim;
    const uint32_t fc_in = s.fc_in_dim();
    const uint32_t kp_out = s.conv_proj_out_dim();
    const uint32_t R = s.selector_rank;
    const uint32_t V = s.vocab_size;

    // Cache uploaded FITQ sign vectors by record name so shared input groups aren't duplicated.
    std::unordered_map<std::string, const uint32_t*> uploaded_signs;
    auto get_dev_signs = [&](const std::string& sign_name) -> const uint32_t* {
        if (sign_name.empty()) return nullptr;
        const auto it = uploaded_signs.find(sign_name);
        if (it != uploaded_signs.end()) return it->second;
        const fitq::Record& sr = ff->require(sign_name);
        if (sr.kind != fitq::Kind::Signs) {
            throw std::runtime_error("dflash2: FITQ record '" + sign_name + "' is not a signs record");
        }
        uint64_t nb = 0;
        const uint8_t* bits = ff->part_data(sr, "bits", &nb);
        if (!bits || nb == 0) {
            throw std::runtime_error("dflash2: FITQ signs record '" + sign_name + "' missing bits");
        }
        const auto* dptr = static_cast<const uint32_t*>(
            upload_dev_bytes(dev, out, bits, nb, "dflash2.signs." + sign_name));
        uploaded_signs.emplace(sign_name, dptr);
        return dptr;
    };

    auto upload_exact_f32 = [&](const std::string& name,
                                std::initializer_list<uint64_t> want_shape) -> const float* {
        const fitq::Record& r = ff->require(name);
        if (r.kind != fitq::Kind::Exact) {
            throw std::runtime_error("dflash2: FITQ tensor '" + name + "' expected exact, got " +
                                     fitq::kind_name(r.kind));
        }
        check_shape_eq(name, r.shape, want_shape);
        uint64_t nb = 0;
        const uint8_t* data = ff->part_data(r, "data", &nb);
        uint64_t numel = 1;
        for (uint64_t d : want_shape) numel *= d;
        std::vector<float> f(static_cast<size_t>(numel));
        for (uint64_t i = 0; i < numel; ++i) {
            f[size_t(i)] = fitq::exact_to_f32(r.dtype, data, i);
        }
        return static_cast<const float*>(
            upload_dev_bytes(dev, out, f.data(), numel * sizeof(float), "dflash2." + name));
    };

    auto upload_linear = [&](const std::string& name, uint32_t N,
                             uint32_t K) -> DFlash2LinearWeight {
        const fitq::Record& r = ff->require(name);
        check_shape_eq(name, r.shape, {uint64_t(N), uint64_t(K)});
        DFlash2LinearWeight w;
        w.N = N;
        w.K = K;
        if (r.kind == fitq::Kind::Packed || r.kind == fitq::Kind::Plain8) {
            w.is_fitq = true;
            w.rot_in = r.rot_in;
            w.sign_in_name = r.sign_in;
            if (r.rot_in > 1) {
                w.dev_in_signs = get_dev_signs(r.sign_in);
            }
            w.fitq.code = uint8_t(r.kind == fitq::Kind::Plain8 ? int(fitq::kPlain8) : r.code);
            w.fitq.unit = r.kind == fitq::Kind::Plain8 ? 1.0f : r.unit;
            w.fitq.rot_out = r.rot_out;

            const std::string data_part = r.kind == fitq::Kind::Plain8 ? "u8" : "streams";
            uint64_t data_nb = 0;
            const uint8_t* data_ptr = ff->part_data(r, data_part, &data_nb);
            w.fitq.data = upload_dev_bytes(dev, out, data_ptr, data_nb, "dflash2." + name + "." + data_part);

            uint64_t srow_nb = 0;
            const uint8_t* srow_ptr = ff->part_data(r, "s_row", &srow_nb);
            w.fitq.s_row = static_cast<const uint16_t*>(
                upload_dev_bytes(dev, out, srow_ptr, srow_nb, "dflash2." + name + ".s_row"));

            if (r.rot_out > 1) {
                uint64_t os_nb = 0;
                const uint8_t* os_ptr = ff->part_data(r, "out_signs", &os_nb);
                if (os_ptr && os_nb > 0) {
                    w.fitq.out_signs = static_cast<const uint32_t*>(
                        upload_dev_bytes(dev, out, os_ptr, os_nb, "dflash2." + name + ".out_signs"));
                }
            }
            return w;
        }
        if (r.kind == fitq::Kind::Exact) {
            w.is_fitq = false;
            w.type = GgmlType::BF16;
            uint64_t nb = 0;
            const uint8_t* data = ff->part_data(r, "data", &nb);
            if (r.dtype == "BF16") {
                w.ptr = upload_dev_bytes(dev, out, data, nb, "dflash2." + name);
            } else {
                const uint64_t numel = uint64_t(N) * uint64_t(K);
                std::vector<uint16_t> bf(static_cast<size_t>(numel));
                for (uint64_t i = 0; i < numel; ++i) {
                    bf[size_t(i)] = f32_to_bf16_rne(fitq::exact_to_f32(r.dtype, data, i));
                }
                w.ptr = upload_dev_bytes(dev, out, bf.data(), numel * sizeof(uint16_t),
                                         "dflash2." + name);
            }
            return w;
        }
        throw std::runtime_error("dflash2: FITQ linear tensor '" + name + "' has unsupported kind " +
                                 fitq::kind_name(r.kind));
    };

    auto upload_codebook = [&](const std::string& name, const uint16_t*& dst_dev,
                               const uint16_t*& dst_host) {
        const fitq::Record& r = ff->require(name);
        if (r.kind != fitq::Kind::Exact) {
            throw std::runtime_error("dflash2: FITQ codebook '" + name + "' expected exact, got " +
                                     fitq::kind_name(r.kind));
        }
        check_shape_eq(name, r.shape, {uint64_t(V), uint64_t(R)});
        uint64_t nb = 0;
        const uint8_t* data = ff->part_data(r, "data", &nb);
        const uint64_t numel = uint64_t(V) * uint64_t(R);
        const uint64_t nbytes = numel * sizeof(uint16_t);
        if (r.dtype == "BF16") {
            if (opt.codebooks_in_ram) {
                dst_host = upload_host_bf16(dev, out, data, nbytes, "dflash2." + name);
            } else {
                dst_dev = static_cast<const uint16_t*>(
                    upload_dev_bytes(dev, out, data, nbytes, "dflash2." + name));
            }
        } else {
            std::vector<uint16_t> bf(static_cast<size_t>(numel));
            for (uint64_t i = 0; i < numel; ++i) {
                bf[size_t(i)] = f32_to_bf16_rne(fitq::exact_to_f32(r.dtype, data, i));
            }
            if (opt.codebooks_in_ram) {
                dst_host = upload_host_bf16(dev, out, bf.data(), nbytes, "dflash2." + name);
            } else {
                dst_dev = static_cast<const uint16_t*>(
                    upload_dev_bytes(dev, out, bf.data(), nbytes, "dflash2." + name));
            }
        }
    };

    out.fc = upload_linear("fc.weight", H, fc_in);
    out.hidden_norm_f32 = upload_exact_f32("hidden_norm.weight", {H});
    out.norm_f32 = upload_exact_f32("norm.weight", {H});

    out.layers.resize(s.num_hidden_layers);
    for (uint32_t i = 0; i < s.num_hidden_layers; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        DFlash2LayerWeights& lw = out.layers[i];

        lw.input_layernorm_f32 = upload_exact_f32(p + "input_layernorm.weight", {H});
        lw.post_attention_layernorm_f32 = upload_exact_f32(p + "post_attention_layernorm.weight", {H});

        lw.attention_conv.base_kernel_f32 =
            upload_exact_f32(p + "attention_conv.base_kernel", {2u, s.conv_kernel_size, H});
        lw.attention_conv.kernel_projection =
            upload_linear(p + "attention_conv.kernel_projection.weight", kp_out, H);

        lw.mlp_conv.base_kernel_f32 =
            upload_exact_f32(p + "mlp_conv.base_kernel", {2u, s.conv_kernel_size, H});
        lw.mlp_conv.kernel_projection =
            upload_linear(p + "mlp_conv.kernel_projection.weight", kp_out, H);

        lw.q_proj = upload_linear(p + "self_attn.q_proj.weight", q_dim, H);
        lw.k_proj = upload_linear(p + "self_attn.k_proj.weight", kv_dim, H);
        lw.v_proj = upload_linear(p + "self_attn.v_proj.weight", kv_dim, H);
        lw.o_proj = upload_linear(p + "self_attn.o_proj.weight", H, q_dim);
        lw.q_norm_f32 = upload_exact_f32(p + "self_attn.q_norm.weight", {hd});
        lw.k_norm_f32 = upload_exact_f32(p + "self_attn.k_norm.weight", {hd});

        lw.gate_proj = upload_linear(p + "mlp.gate_proj.weight", I, H);
        lw.up_proj = upload_linear(p + "mlp.up_proj.weight", I, H);
        lw.down_proj = upload_linear(p + "mlp.down_proj.weight", H, I);
    }

    out.selector_hidden_proj =
        upload_linear("candidate_selector.hidden_projection.weight", R, H);
    upload_codebook("candidate_selector.predecessor_codebook", out.pred_codebook_dev,
                    out.pred_codebook_host);
    upload_codebook("candidate_selector.successor_codebook", out.succ_codebook_dev,
                    out.succ_codebook_host);

    return out;
}

} // namespace

DFlash2Weights DFlash2Weights::load(rt::Device& dev, const std::string& path,
                                    const DFlash2LoadOptions& opt) {
    if (is_fitq_path(path)) {
        return load_from_fitq(dev, path, opt);
    }
    return load_from_safetensors(dev, path, opt);
}

} // namespace ember
