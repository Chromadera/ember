// ember — Resident weight loading, dtype/layout normalization, and MoE slot tables.
#include "engine_internal.h"
#include "ember/fitq.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <sys/mman.h>
#include <unistd.h>

namespace ember::detail {
namespace {

uint16_t f32_to_bf16_rne(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, 4);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t((bits >> 16) | 0x0040u);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return uint16_t(bits >> 16);
}

struct SideEntry {
    const void* dev_ptr = nullptr;
    const float* host_ptr = nullptr;
    uint64_t ne[GGML_MAX_DIMS] = {1, 1, 1, 1};
    uint32_t n_dims = 0;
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

std::vector<float> dequant_tensor_f32(const GgufFile& gguf, const GgufTensorInfo& info,
                                      const SideEntry* se) {
    const TensorView view = gguf.tensor_view(info);
    const GgmlType type = ggml_type_from_id(info.ggml_type_id);
    const auto& ti = ggml_type_info(type);

    uint64_t total_elems = 1;
    for (uint32_t d = 0; d < info.n_dims; ++d) total_elems *= info.ne[d];

    const uint64_t K = info.ne[0];
    if (K == 0 || K % ti.block_size != 0) {
        throw std::runtime_error("engine: cannot dequantize tensor " + info.name +
                                 " (ne[0]=" + std::to_string(K) + " not divisible by block size)");
    }
    const uint64_t rows = total_elems / K;
    const uint64_t row_bytes = (K / ti.block_size) * ti.type_size;
    std::vector<float> out(size_t(total_elems), 0.0f);

    for (uint64_t r = 0; r < rows; ++r) {
        float* dst = out.data() + size_t(r) * K;
        dequantize_row(type, view.data + size_t(r) * row_bytes, dst, K);
        if (se != nullptr && se->host_ptr != nullptr) {
            if (se->n_dims == 2 && se->ne[0] > 0 && se->ne[1] > 0) {
                const uint64_t bk = K / se->ne[0];
                const uint64_t bn = rows / se->ne[1];
                const uint64_t nr = bn ? (r / bn) : 0;
                for (uint64_t k = 0; k < K; ++k) {
                    const uint64_t kc = bk ? (k / bk) : 0;
                    dst[k] *= se->host_ptr[nr * se->ne[0] + kc];
                }
            } else {
                const float s = (se->ne[0] == rows && rows > 1) ? se->host_ptr[r] : se->host_ptr[0];
                for (uint64_t k = 0; k < K; ++k) dst[k] *= s;
            }
        }
    }
    return out;
}

const LoadedTensor* require_tier_g(const LoadedModel& m, const std::string& name) {
    const LoadedTensor* t = m.find(name);
    if (!t) {
        throw std::runtime_error("engine: missing required Tier-G tensor: " + name);
    }
    return t;
}

DevWeight make_gguf_weight(GgmlType type, const void* ptr, kern::SideScale side) {
    DevWeight w;
    w.type = type;
    w.ptr = ptr;
    w.side = side;
    return w;
}

} // namespace

LoadedWeights load_engine_weights(rt::Device& dev, const GgufFile& gguf,
                                  const ModelSpec& spec, const Catalog& cat) {
    // Format preflight: reject role/type mismatches (e.g. Q4_0 dense/expert
    // weights) with every offender listed, before any Tier-G upload. The
    // per-tensor gemv_supported checks below remain as a backstop.
    {
        std::vector<TensorDesc> descs;
        descs.reserve(gguf.tensors().size());
        for (const auto& t : gguf.tensors()) {
            TensorDesc d;
            d.name = t.name;
            d.codec = codec_from_ggml(ggml_type_from_id(t.ggml_type_id));
            descs.push_back(std::move(d));
        }
        preflight_tensor_formats(spec, descs);
    }
    LoadedWeights lw;
    load_tier_g(dev, gguf, spec, cat, lw.tier_g);
    // Drop duplicate host mmap pages of VRAM-resident Tier-G weights (~4 GiB) so they
    // don't consume host RAM or compete with cold experts in hybrid mode.
    {
        const uint64_t ps = uint64_t(::sysconf(_SC_PAGESIZE));
        const uint64_t psm = (ps ? ps : 4096ull) - 1ull;
        for (const auto& lt : lw.tier_g.tensors) {
            if (lt.name == "token_embd.weight") continue;
            if (const GgufTensorInfo* info = gguf.find_tensor(lt.name)) {
                if (info->nbytes < ps * 2ull) continue;
                const TensorView tv = gguf.tensor_view(*info);
                const uintptr_t lo = (reinterpret_cast<uintptr_t>(tv.data) + psm) & ~psm;
                const uintptr_t hi = (reinterpret_cast<uintptr_t>(tv.data) + info->nbytes) & ~psm;
                if (hi > lo) {
#ifdef MADV_PAGEOUT
                    ::madvise(reinterpret_cast<void*>(lo), size_t(hi - lo), MADV_PAGEOUT);
#else
                    ::madvise(reinterpret_cast<void*>(lo), size_t(hi - lo), MADV_DONTNEED);
#endif
                }
            }
        }
    }
    lw.layers.resize(spec.n_layers);

    // 1. Upload all .scale side tensors (except per_layer_token_embd.scale which stays on host).
    std::map<std::string, SideEntry> side_map;
    for (const auto& t : gguf.tensors()) {
        if (t.name.size() <= 6 || t.name.compare(t.name.size() - 6, 6, ".scale") != 0) continue;
        if (t.ggml_type_id != uint32_t(GgmlType::F32)) {
            throw std::runtime_error("engine: side tensor " + t.name + " is not F32");
        }
        const std::string base_weight = t.name.substr(0, t.name.size() - 6) + ".weight";
        if (base_weight == "per_layer_token_embd.weight") continue;

        const TensorView tv = gguf.tensor_view(t);
        SideEntry se;
        se.host_ptr = reinterpret_cast<const float*>(tv.data);
        se.n_dims = t.n_dims;
        for (uint32_t d = 0; d < GGML_MAX_DIMS; ++d) se.ne[d] = t.ne[d];

        if (base_weight == "token_embd.weight" && t.n_dims == 1 && t.ne[0] == 1) {
            std::memcpy(&lw.token_embd_scale, tv.data, sizeof(float));
        }

        rt::DeviceBuffer buf = dev.alloc(t.nbytes, "side." + t.name, rt::MemClass::Weights);
        dev.memcpy_h2d(buf.dev, tv.data, t.nbytes);
        se.dev_ptr = buf.dev;
        lw.owned_bufs.push_back(std::move(buf));
        side_map[base_weight] = se;
    }

    auto find_side = [&](const std::string& weight_name) -> const SideEntry* {
        const auto it = side_map.find(weight_name);
        return it == side_map.end() ? nullptr : &it->second;
    };

    // Helper: obtain a device FP32 tensor (reusing Tier-G buffer when already raw F32 with no side scale).
    auto get_f32_dev = [&](const std::string& name) -> const void* {
        const LoadedTensor* lt = require_tier_g(lw.tier_g, name);
        const SideEntry* se = find_side(name);
        if (lt->type == GgmlType::F32 && se == nullptr) {
            return lt->buf.dev;
        }
        const GgufTensorInfo* info = gguf.find_tensor(name);
        if (!info) throw std::runtime_error("engine: missing tensor in GGUF: " + name);
        const std::vector<float> f32 = dequant_tensor_f32(gguf, *info, se);
        const uint64_t bytes = uint64_t(f32.size()) * sizeof(float);
        rt::DeviceBuffer buf = dev.alloc(bytes, "norm_f32." + name, rt::MemClass::Weights);
        dev.memcpy_h2d(buf.dev, f32.data(), bytes);
        const void* ptr = buf.dev;
        lw.owned_bufs.push_back(std::move(buf));
        // Free original Tier-G buffer if we no longer need it
        LoadedTensor* mut = const_cast<LoadedTensor*>(lt);
        if (mut->buf.dev != nullptr) dev.free(mut->buf);
        return ptr;
    };

    // Helper: obtain a device BF16 tensor (reusing Tier-G buffer when already BF16 and untransposed).
    auto get_bf16_dev = [&](const std::string& name, bool transpose_ple_conv = false) -> const void* {
        const LoadedTensor* lt = require_tier_g(lw.tier_g, name);
        const SideEntry* se = find_side(name);
        if (lt->type == GgmlType::BF16 && !transpose_ple_conv && se == nullptr) {
            return lt->buf.dev;
        }
        const GgufTensorInfo* info = gguf.find_tensor(name);
        if (!info) throw std::runtime_error("engine: missing tensor in GGUF: " + name);
        const std::vector<float> f32 = dequant_tensor_f32(gguf, *info, se);
        std::vector<uint16_t> bf16(f32.size());

        if (transpose_ple_conv) {
            // GGUF ne = [conv_kernel, hc_dim] -> row-major [hc_dim][conv_kernel] (c*K + k).
            // kernels_ple.hip::k_ple_conv reads w_conv[k * hc_dim + c].
            const uint64_t K = info->ne[0];
            const uint64_t H4 = info->ne[1];
            for (uint64_t c = 0; c < H4; ++c) {
                for (uint64_t k = 0; k < K; ++k) {
                    bf16[size_t(k * H4 + c)] = f32_to_bf16_rne(f32[size_t(c * K + k)]);
                }
            }
        } else {
            for (size_t i = 0; i < f32.size(); ++i) {
                bf16[i] = f32_to_bf16_rne(f32[i]);
            }
        }

        const uint64_t bytes = uint64_t(bf16.size()) * sizeof(uint16_t);
        if (bytes == lt->buf.bytes) {
            dev.memcpy_h2d(lt->buf.dev, bf16.data(), bytes);
            return lt->buf.dev;
        }
        rt::DeviceBuffer buf = dev.alloc(bytes, "norm_bf16." + name, rt::MemClass::Weights);
        dev.memcpy_h2d(buf.dev, bf16.data(), bytes);
        const void* ptr = buf.dev;
        lw.owned_bufs.push_back(std::move(buf));
        LoadedTensor* mut = const_cast<LoadedTensor*>(lt);
        if (mut->buf.dev != nullptr) dev.free(mut->buf);
        return ptr;
    };

    auto get_gemv_weight = [&](const std::string& name, uint64_t N, uint64_t K) -> DevWeight {
        const LoadedTensor* lt = require_tier_g(lw.tier_g, name);
        if (!kern::gemv_supported(lt->type)) {
            throw std::runtime_error(std::string("engine: unsupported GEMV weight type ") +
                                     ggml_type_name(lt->type) + " on " + name);
        }
        const SideEntry* se = find_side(name);
        return make_gguf_weight(lt->type, lt->buf.dev, make_side_scale(se, N, K));
    };

    // 2. Global tensors: token embedding, final HC, LM head.
    {
        const LoadedTensor* emb = require_tier_g(lw.tier_g, "token_embd.weight");
        lw.token_embd_host =
            emb->mmap_ptr ? emb->mmap_ptr : static_cast<const uint8_t*>(emb->host_buf.host);
        lw.token_embd_type = emb->type;

        lw.out_hc_norm_f32 = get_f32_dev("output_hc_norm.weight");
        lw.out_hc_down_bf16 = get_bf16_dev("output_hc_down.weight");
        lw.out_hc_up_bf16 = get_bf16_dev("output_hc_up.weight");

        const uint64_t dummy_inj_bytes = spec.hc_streams * spec.hc_dim * sizeof(uint16_t);
        std::vector<uint8_t> zeros(size_t(dummy_inj_bytes), 0);
        rt::DeviceBuffer dummy = dev.alloc(dummy_inj_bytes, "out_hc_dummy_inj", rt::MemClass::Weights);
        dev.memcpy_h2d(dummy.dev, zeros.data(), dummy_inj_bytes);
        lw.out_hc_dummy_inj_bf16 = dummy.dev;
        lw.owned_bufs.push_back(std::move(dummy));

        if (spec.has_output) {
            lw.lm_head = get_gemv_weight("output.weight", spec.vocab, spec.hidden);
        } else {
            // Tied embeddings: upload raw token_embd.weight to device for lm_head gemv
            if (!kern::gemv_supported(emb->type)) {
                throw std::runtime_error(std::string("engine: tied token_embd type ") +
                                         ggml_type_name(emb->type) + " not supported by gemv");
            }
            rt::DeviceBuffer lm = dev.alloc(emb->src_bytes, "lm_head.tied_token_embd", rt::MemClass::Weights);
            dev.memcpy_h2d(lm.dev, lw.token_embd_host, emb->src_bytes);
            const SideEntry* se = find_side("token_embd.weight");
            lw.lm_head = make_gguf_weight(emb->type, lm.dev, make_side_scale(se, spec.vocab, spec.hidden));
            lw.owned_bufs.push_back(std::move(lm));
        }
    }

    // 3. Per-layer weights.
    uint32_t gdn_idx = 0;
    uint32_t qsa_idx = 0;
    for (uint32_t il = 0; il < spec.n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        LayerWeights& l = lw.layers[il];
        l.kind = spec.layers[il];
        l.sub_idx = (l.kind == LayerKind::Gdn) ? gdn_idx++ : qsa_idx++;

        l.hc_attn_norm_f32 = get_f32_dev(p + "hc_attn_norm.weight");
        l.hc_attn_down_bf16 = get_bf16_dev(p + "hc_attn_down.weight");
        l.hc_attn_up_bf16 = get_bf16_dev(p + "hc_attn_up.weight");
        l.hc_attn_inj_bf16 = get_bf16_dev(p + "hc_attn_inject.weight");

        l.hc_ffn_norm_f32 = get_f32_dev(p + "hc_ffn_norm.weight");
        l.hc_ffn_down_bf16 = get_bf16_dev(p + "hc_ffn_down.weight");
        l.hc_ffn_up_bf16 = get_bf16_dev(p + "hc_ffn_up.weight");
        l.hc_ffn_inj_bf16 = get_bf16_dev(p + "hc_ffn_inject.weight");

        if (l.kind == LayerKind::Gdn) {
            l.attn_qkv = get_gemv_weight(p + "attn_qkv.weight", spec.gdn_conv_dim, spec.hidden);
            l.attn_gate = get_gemv_weight(p + "attn_gate.weight", spec.gdn_value_dim, spec.hidden);
            l.ssm_alpha = get_gemv_weight(p + "ssm_alpha.weight", spec.gdn_v_heads, spec.hidden);
            l.ssm_beta = get_gemv_weight(p + "ssm_beta.weight", spec.gdn_v_heads, spec.hidden);
            l.ssm_out = get_gemv_weight(p + "ssm_out.weight", spec.hidden, spec.gdn_value_dim);
            l.ssm_conv_f32 = get_f32_dev(p + "ssm_conv1d.weight");
            l.ssm_a_f32 = get_f32_dev(p + "ssm_a");
            l.ssm_dt_bias_f32 = get_f32_dev(p + "ssm_dt.bias");
            l.ssm_norm_f32 = get_f32_dev(p + "ssm_norm.weight");
        } else {
            l.attn_q = get_gemv_weight(p + "attn_q.weight", spec.qsa_q_dim, spec.hidden);
            l.attn_k = get_gemv_weight(p + "attn_k.weight", spec.qsa_kv_dim, spec.hidden);
            l.attn_v = get_gemv_weight(p + "attn_v.weight", spec.qsa_v_dim, spec.hidden);
            l.attn_output = get_gemv_weight(p + "attn_output.weight", spec.hidden,
                                            uint64_t(spec.qsa_heads) * spec.qsa_head_dim_v);
            l.idx_q_proj = get_gemv_weight(p + "indexer.q_proj.weight",
                                           uint64_t(spec.indexer_heads) * spec.indexer_dim, spec.hidden);
            l.idx_k_proj = get_gemv_weight(p + "indexer.k_proj.weight",
                                           spec.indexer_dim, spec.hidden);
            l.attn_q_norm_f32 = static_cast<const float*>(get_f32_dev(p + "attn_q_norm.weight"));
            l.attn_k_norm_f32 = static_cast<const float*>(get_f32_dev(p + "attn_k_norm.weight"));
            l.idx_q_norm_f32 = static_cast<const float*>(get_f32_dev(p + "indexer.q_norm.weight"));
            l.idx_k_norm_f32 = static_cast<const float*>(get_f32_dev(p + "indexer.k_norm.weight"));
        }

        if (spec.ple.present && il == spec.ple.layer) {
            l.has_ple = true;
            l.ple_key_bf16 = get_bf16_dev(p + "ple_key.weight");
            l.ple_val_bf16 = get_bf16_dev(p + "ple_value.weight");
            l.ple_norm_key_f32 = get_f32_dev(p + "ple_norm_key.weight");
            l.ple_norm_query_f32 = get_f32_dev(p + "ple_norm_query.weight");
            l.ple_norm_conv_f32 = get_f32_dev(p + "ple_norm_conv.weight");
            l.ple_conv_bf16 = get_bf16_dev(p + "ple_conv1d.weight", /*transpose_ple_conv=*/true);
        }

        // MoE router, shared expert, and routed experts
        l.router_bf16 = get_bf16_dev(p + "ffn_gate_inp.weight");
        l.shared_gate_bf16 = get_bf16_dev(p + "ffn_gate_inp_shexp.weight");

        const LoadedTensor& sh_gate = *require_tier_g(lw.tier_g, p + "ffn_gate_shexp.weight");
        const LoadedTensor& sh_up = *require_tier_g(lw.tier_g, p + "ffn_up_shexp.weight");
        const LoadedTensor& sh_down = *require_tier_g(lw.tier_g, p + "ffn_down_shexp.weight");
        const void* sh_gate_dev = sh_gate.buf.dev;
        const void* sh_up_dev = sh_up.buf.dev;
        const float* sh_side_gate = nullptr;
        const float* sh_side_up = nullptr;
        if (sh_gate.type != sh_up.type) {
            // Mixed community quants (e.g. GSQ-RCO) may give ffn_gate_shexp and
            // ffn_up_shexp different quant types; promote both tiny shared matrices
            // to BF16 (freeing original Tier-G buffers) so fused MoE kernels stay uniform.
            sh_gate_dev = get_bf16_dev(p + "ffn_gate_shexp.weight");
            sh_up_dev = get_bf16_dev(p + "ffn_up_shexp.weight");
            l.shared_type = GgmlType::BF16;
        } else {
            l.shared_type = sh_gate.type;
        }
        l.shared_down_type = sh_down.type;

        // Inspect routed expert tensors WITHOUT uploading to VRAM yet (Phase 4:
        // ExpertCache::init() measures live VRAM after Tier-G + KV + workspaces).
        auto inspect_exps = [&](const std::string& suffix, GgmlType& out_type,
                                TensorView& out_tv) {
            const std::string ename = p + suffix;
            const GgufTensorInfo* info = gguf.find_tensor(ename);
            if (!info) throw std::runtime_error("engine: missing expert tensor " + ename);
            out_type = ggml_type_from_id(info->ggml_type_id);
            if (!kern::gemv_supported(out_type)) {
                throw std::runtime_error(std::string("engine: unsupported expert quant ") +
                                         ggml_type_name(out_type) + " on " + ename);
            }
            out_tv = gguf.tensor_view(*info);
        };

        GgmlType gt = GgmlType::F32, ut = GgmlType::F32, dt = GgmlType::F32;
        TensorView tv_gate{}, tv_up{}, tv_down{};
        inspect_exps("ffn_gate_exps.weight", gt, tv_gate);
        inspect_exps("ffn_up_exps.weight", ut, tv_up);
        inspect_exps("ffn_down_exps.weight", dt, tv_down);
        if (gt != ut) {
            throw std::runtime_error("engine: routed expert gate/up quant types differ in " + p);
        }
        l.expert_type = gt;
        l.expert_down_type = dt;

        auto side_ptr = [&](const std::string& wname) -> const float* {
            const SideEntry* se = find_side(wname);
            return se ? static_cast<const float*>(se->dev_ptr) : nullptr;
        };

        auto align256 = [](uint64_t n) -> uint64_t { return (n + 255ull) & ~255ull; };
        const uint64_t ne_gu[GGML_MAX_DIMS] = {spec.hidden, spec.f_expert, 1, 1};
        const uint64_t ne_dn[GGML_MAX_DIMS] = {spec.f_expert, spec.hidden, 1, 1};

        LayerExpertMeta em{};
        em.gu_type = l.expert_type;
        em.down_type = l.expert_down_type;
        em.gate_bytes = ggml_nbytes(em.gu_type, ne_gu);
        em.up_bytes = ggml_nbytes(em.gu_type, ne_gu);
        em.down_bytes = ggml_nbytes(em.down_type, ne_dn);
        em.up_off = align256(em.gate_bytes);
        em.down_off = em.up_off + align256(em.up_bytes);
        em.slot_bytes = em.down_off + align256(em.down_bytes);

        const SideEntry* se_g = find_side(p + "ffn_gate_exps.weight");
        const SideEntry* se_u = find_side(p + "ffn_up_exps.weight");
        const SideEntry* se_d = find_side(p + "ffn_down_exps.weight");
        em.dev_side_gate = se_g ? static_cast<const float*>(se_g->dev_ptr) : nullptr;
        em.dev_side_up = se_u ? static_cast<const float*>(se_u->dev_ptr) : nullptr;
        em.dev_side_down = se_d ? static_cast<const float*>(se_d->dev_ptr) : nullptr;

        auto side_stride_for = [&](const SideEntry* se, uint64_t N, uint64_t K) -> uint32_t {
            if (!se) return 0u;
            if (se->n_dims == 3 && se->ne[2] == spec.n_experts && se->ne[0] > 0 && se->ne[1] > 0) {
                // [1, 1, E] is a per-expert scalar scale (e.g. NVFP4), NOT a 2-D block scale!
                if (se->ne[0] == 1 && se->ne[1] == 1) return 1u;
                if (em.side_block_k == 0) em.side_block_k = uint32_t(K / se->ne[0]);
                if (em.side_block_n == 0) em.side_block_n = uint32_t(N / se->ne[1]);
                return uint32_t(se->ne[0] * se->ne[1]);
            }
            if (se->n_dims == 2 && se->ne[1] == spec.n_experts && se->ne[0] == 1) return 1u;
            if (se->n_dims >= 1 && se->ne[0] == spec.n_experts) return 1u;
            return 0u;
        };
        em.side_stride_gate = side_stride_for(se_g, spec.f_expert, spec.hidden);
        em.side_stride_up = side_stride_for(se_u, spec.f_expert, spec.hidden);
        em.side_stride_down = side_stride_for(se_d, spec.hidden, spec.f_expert);

        if (sh_gate.type == sh_up.type) {
            sh_side_gate = side_ptr(p + "ffn_gate_shexp.weight");
            sh_side_up = side_ptr(p + "ffn_up_shexp.weight");
        }
        em.shared_slot.gate = static_cast<const uint8_t*>(sh_gate_dev);
        em.shared_slot.up = static_cast<const uint8_t*>(sh_up_dev);
        em.shared_slot.down = static_cast<const uint8_t*>(sh_down.buf.dev);
        em.shared_slot.side_gate = sh_side_gate;
        em.shared_slot.side_up = sh_side_up;
        em.shared_slot.side_down = side_ptr(p + "ffn_down_shexp.weight");

        std::vector<cpu::HostExpert> hexps(spec.n_experts);
        for (uint32_t e = 0; e < spec.n_experts; ++e) {
            cpu::HostExpert& he = hexps[e];
            he.gate = tv_gate.data + uint64_t(e) * em.gate_bytes;
            he.up = tv_up.data + uint64_t(e) * em.up_bytes;
            he.down = tv_down.data + uint64_t(e) * em.down_bytes;
            he.side_gate = (se_g && se_g->host_ptr)
                ? (se_g->host_ptr + size_t(e) * em.side_stride_gate) : nullptr;
            he.side_up = (se_u && se_u->host_ptr)
                ? (se_u->host_ptr + size_t(e) * em.side_stride_up) : nullptr;
            he.side_down = (se_d && se_d->host_ptr)
                ? (se_d->host_ptr + size_t(e) * em.side_stride_down) : nullptr;
            he.side_block_n = em.side_block_n;
            he.side_block_k = em.side_block_k;
        }

        if (lw.expert_metas.size() < spec.n_layers) {
            lw.expert_metas.resize(spec.n_layers);
            lw.host_experts.resize(spec.n_layers);
        }
        lw.expert_metas[il] = em;
        lw.host_experts[il] = std::move(hexps);
        l.moe_slots_dev = nullptr; // populated by ExpertCache::init()
    }

    (void)scale_name_for; // silence unused warning if helper isn't called directly
    return lw;
}

void load_mtp_weights(rt::Device& dev, const GgufFile& mtp_gguf,
                      bool is_standalone_file, const ModelSpec& spec,
                      LoadedWeights& lw) {
    // 1. Locate the MTP block index (normally blk.<spec.n_layers>.*).
    uint32_t mtp_blk = spec.n_layers;
    std::string p = "blk." + std::to_string(mtp_blk) + ".";
    if (!mtp_gguf.find_tensor(p + "nextn.eh_proj.weight")) {
        bool found = false;
        const std::string suffix = ".nextn.eh_proj.weight";
        for (const auto& t : mtp_gguf.tensors()) {
            if (t.name.size() > 4 + suffix.size() &&
                t.name.compare(0, 4, "blk.") == 0 &&
                t.name.compare(t.name.size() - suffix.size(), suffix.size(), suffix) == 0) {
                const std::string idx_str = t.name.substr(4, t.name.size() - 4 - suffix.size());
                try {
                    size_t parsed = 0;
                    const unsigned long v = std::stoul(idx_str, &parsed);
                    if (parsed == idx_str.size()) {
                        mtp_blk = uint32_t(v);
                        p = "blk." + std::to_string(mtp_blk) + ".";
                        found = true;
                        break;
                    }
                } catch (...) {}
            }
        }
        if (!found) {
            throw std::runtime_error(
                "engine(mtp): no blk.<N>.nextn.eh_proj.weight tensor found in MTP GGUF");
        }
    }

    MtpWeights mtp{};
    mtp.block_idx = mtp_blk;
    uint64_t vram_bytes = 0;

    const uint64_t ps = uint64_t(::sysconf(_SC_PAGESIZE));
    const uint64_t psm = (ps ? ps : 4096ull) - 1ull;
    auto drop_mmap = [&](const void* ptr, uint64_t bytes) {
        if (!ptr || bytes < (ps ? ps * 2ull : 8192ull)) return;
        const uintptr_t lo = (reinterpret_cast<uintptr_t>(ptr) + psm) & ~psm;
        const uintptr_t hi = (reinterpret_cast<uintptr_t>(ptr) + bytes) & ~psm;
        if (hi > lo) {
#ifdef MADV_PAGEOUT
            ::madvise(reinterpret_cast<void*>(lo), size_t(hi - lo), MADV_PAGEOUT);
#else
            ::madvise(reinterpret_cast<void*>(lo), size_t(hi - lo), MADV_DONTNEED);
#endif
        }
    };

    auto alloc_and_copy = [&](const void* src, uint64_t bytes, const std::string& tag,
                              rt::MemClass mc = rt::MemClass::Weights) -> const void* {
        rt::DeviceBuffer buf = dev.alloc(bytes, tag, mc);
        dev.memcpy_h2d(buf.dev, src, bytes);
        const void* ptr = buf.dev;
        vram_bytes += bytes;
        lw.owned_bufs.push_back(std::move(buf));
        return ptr;
    };

    // 2. Upload any .scale side tensors belonging to this MTP block (or standalone output_hc_*).
    std::map<std::string, SideEntry> side_map;
    for (const auto& t : mtp_gguf.tensors()) {
        if (t.name.size() <= 6 || t.name.compare(t.name.size() - 6, 6, ".scale") != 0) continue;
        const bool in_blk = (t.name.compare(0, p.size(), p) == 0);
        const bool is_out_hc = is_standalone_file &&
                               (t.name.compare(0, 10, "output_hc_") == 0);
        if (!in_blk && !is_out_hc) continue;
        if (t.ggml_type_id != uint32_t(GgmlType::F32)) {
            throw std::runtime_error("engine(mtp): side tensor " + t.name + " is not F32");
        }
        const std::string base_weight = t.name.substr(0, t.name.size() - 6) + ".weight";
        const TensorView tv = mtp_gguf.tensor_view(t);
        SideEntry se;
        se.host_ptr = reinterpret_cast<const float*>(tv.data);
        se.n_dims = t.n_dims;
        for (uint32_t d = 0; d < GGML_MAX_DIMS; ++d) se.ne[d] = t.ne[d];
        se.dev_ptr = alloc_and_copy(tv.data, t.nbytes, "mtp.side." + t.name);
        side_map[base_weight] = se;
    }

    auto find_side = [&](const std::string& wname) -> const SideEntry* {
        const auto it = side_map.find(wname);
        return it == side_map.end() ? nullptr : &it->second;
    };

    auto side_ptr = [&](const std::string& wname) -> const float* {
        const SideEntry* se = find_side(wname);
        return se ? static_cast<const float*>(se->dev_ptr) : nullptr;
    };

    auto require_info = [&](const std::string& name) -> const GgufTensorInfo& {
        const GgufTensorInfo* info = mtp_gguf.find_tensor(name);
        if (!info) {
            throw std::runtime_error("engine(mtp): missing required MTP tensor: " + name);
        }
        return *info;
    };

    auto get_f32_dev = [&](const std::string& name, uint64_t expected_elems,
                           bool add_one = false) -> const void* {
        const GgufTensorInfo& info = require_info(name);
        uint64_t elems = 1;
        for (uint32_t d = 0; d < info.n_dims; ++d) elems *= info.ne[d];
        if (expected_elems != 0 && elems != expected_elems) {
            throw std::runtime_error("engine(mtp): tensor " + name + " has " +
                                     std::to_string(elems) + " elems, expected " +
                                     std::to_string(expected_elems));
        }
        const SideEntry* se = find_side(name);
        const GgmlType type = ggml_type_from_id(info.ggml_type_id);
        if (type == GgmlType::F32 && se == nullptr && !add_one) {
            const TensorView tv = mtp_gguf.tensor_view(info);
            return alloc_and_copy(tv.data, tv.nbytes, "mtp.f32." + name);
        }
        std::vector<float> f32 = dequant_tensor_f32(mtp_gguf, info, se);
        if (add_one) {
            for (float& v : f32) v += 1.0f;
        }
        return alloc_and_copy(f32.data(), uint64_t(f32.size()) * sizeof(float), "mtp.f32." + name);
    };

    auto get_bf16_dev = [&](const std::string& name, uint64_t expected_elems = 0) -> const void* {
        const GgufTensorInfo& info = require_info(name);
        uint64_t elems = 1;
        for (uint32_t d = 0; d < info.n_dims; ++d) elems *= info.ne[d];
        if (expected_elems != 0 && elems != expected_elems) {
            throw std::runtime_error("engine(mtp): tensor " + name + " has " +
                                     std::to_string(elems) + " elems, expected " +
                                     std::to_string(expected_elems));
        }
        const SideEntry* se = find_side(name);
        const GgmlType type = ggml_type_from_id(info.ggml_type_id);
        if (type == GgmlType::BF16 && se == nullptr) {
            const TensorView tv = mtp_gguf.tensor_view(info);
            return alloc_and_copy(tv.data, tv.nbytes, "mtp.bf16." + name);
        }
        const std::vector<float> f32 = dequant_tensor_f32(mtp_gguf, info, se);
        std::vector<uint16_t> bf16(f32.size());
        for (size_t i = 0; i < f32.size(); ++i) {
            bf16[i] = f32_to_bf16_rne(f32[i]);
        }
        return alloc_and_copy(bf16.data(), uint64_t(bf16.size()) * sizeof(uint16_t),
                              "mtp.bf16." + name);
    };

    auto get_gemv_weight = [&](const std::string& name, uint64_t N, uint64_t K,
                               rt::MemClass mc = rt::MemClass::Weights) -> DevWeight {
        const GgufTensorInfo& info = require_info(name);
        if (info.n_dims != 2 || info.ne[0] != K || info.ne[1] != N) {
            throw std::runtime_error("engine(mtp): shape mismatch on " + name +
                                     " (got [" + std::to_string(info.ne[0]) + "," +
                                     std::to_string(info.ne[1]) + "], expected [" +
                                     std::to_string(K) + "," + std::to_string(N) + "])");
        }
        const GgmlType type = ggml_type_from_id(info.ggml_type_id);
        if (!kern::gemv_supported(type)) {
            throw std::runtime_error(std::string("engine(mtp): unsupported GEMV weight type ") +
                                     ggml_type_name(type) + " on " + name);
        }
        const TensorView tv = mtp_gguf.tensor_view(info);
        const void* ptr = alloc_and_copy(tv.data, tv.nbytes, "mtp.w." + name, mc);
        drop_mmap(tv.data, tv.nbytes);
        const SideEntry* se = find_side(name);
        return make_gguf_weight(type, ptr, make_side_scale(se, N, K));
    };

    // 3. Input fusion tensors (enorm, hnorm, eh_proj).
    mtp.enorm_f32 = get_f32_dev(p + "nextn.enorm.weight", spec.hidden);
    mtp.hnorm_f32 = get_f32_dev(p + "nextn.hnorm.weight", spec.hc_dim);
    mtp.eh_proj = get_gemv_weight(p + "nextn.eh_proj.weight", spec.hidden, 2ull * spec.hidden);

    // 4. MTP final HC mixer (supports current blk.N.nextn.hc_head_* AND 2026-09 legacy naming).
    if (mtp_gguf.find_tensor(p + "nextn.hc_head_norm.weight")) {
        mtp.hc_head_norm_f32 = get_f32_dev(p + "nextn.hc_head_norm.weight", spec.hc_dim, false);
        mtp.legacy_head_norm = false;
    } else if (mtp_gguf.find_tensor(p + "nextn.shared_head_norm.weight")) {
        // 2026-09 legacy export stores raw w without +1 fold (ref/MTP.md).
        mtp.hc_head_norm_f32 = get_f32_dev(p + "nextn.shared_head_norm.weight", spec.hc_dim, true);
        mtp.legacy_head_norm = true;
    } else {
        throw std::runtime_error("engine(mtp): missing " + p + "nextn.hc_head_norm.weight "
                                 "(or legacy nextn.shared_head_norm.weight)");
    }

    const uint64_t hc_proj_elems = uint64_t(spec.hc_dim) * spec.hc_low_rank;
    if (mtp_gguf.find_tensor(p + "nextn.hc_head_down.weight") &&
        mtp_gguf.find_tensor(p + "nextn.hc_head_up.weight")) {
        mtp.hc_head_down_bf16 = get_bf16_dev(p + "nextn.hc_head_down.weight", hc_proj_elems);
        mtp.hc_head_up_bf16 = get_bf16_dev(p + "nextn.hc_head_up.weight", hc_proj_elems);
    } else if (is_standalone_file &&
               mtp_gguf.find_tensor("output_hc_down.weight") &&
               mtp_gguf.find_tensor("output_hc_up.weight")) {
        // 2026-09 standalone MTP export stores the MTP mixer's down/up at top-level output_hc_*.
        mtp.hc_head_down_bf16 = get_bf16_dev("output_hc_down.weight", hc_proj_elems);
        mtp.hc_head_up_bf16 = get_bf16_dev("output_hc_up.weight", hc_proj_elems);
    } else {
        throw std::runtime_error("engine(mtp): missing " + p + "nextn.hc_head_{down,up}.weight");
    }

    // 5. Single QSA + MoE decoder layer (no PLE, no GDN).
    LayerWeights& l = mtp.layer;
    l.kind = LayerKind::Qsa;
    l.sub_idx = 0;
    l.has_ple = false;

    const uint64_t hc_inj_elems = uint64_t(spec.hc_streams) * spec.hc_dim;
    l.hc_attn_norm_f32 = get_f32_dev(p + "hc_attn_norm.weight", spec.hc_dim);
    l.hc_attn_down_bf16 = get_bf16_dev(p + "hc_attn_down.weight", hc_proj_elems);
    l.hc_attn_up_bf16 = get_bf16_dev(p + "hc_attn_up.weight", hc_proj_elems);
    l.hc_attn_inj_bf16 = get_bf16_dev(p + "hc_attn_inject.weight", hc_inj_elems);

    l.hc_ffn_norm_f32 = get_f32_dev(p + "hc_ffn_norm.weight", spec.hc_dim);
    l.hc_ffn_down_bf16 = get_bf16_dev(p + "hc_ffn_down.weight", hc_proj_elems);
    l.hc_ffn_up_bf16 = get_bf16_dev(p + "hc_ffn_up.weight", hc_proj_elems);
    l.hc_ffn_inj_bf16 = get_bf16_dev(p + "hc_ffn_inject.weight", hc_inj_elems);

    l.attn_q = get_gemv_weight(p + "attn_q.weight", spec.qsa_q_dim, spec.hidden);
    l.attn_k = get_gemv_weight(p + "attn_k.weight", spec.qsa_kv_dim, spec.hidden);
    l.attn_v = get_gemv_weight(p + "attn_v.weight", spec.qsa_v_dim, spec.hidden);
    l.attn_output = get_gemv_weight(p + "attn_output.weight", spec.hidden,
                                    uint64_t(spec.qsa_heads) * spec.qsa_head_dim_v);
    l.idx_q_proj = get_gemv_weight(p + "indexer.q_proj.weight",
                                   uint64_t(spec.indexer_heads) * spec.indexer_dim, spec.hidden);
    l.idx_k_proj = get_gemv_weight(p + "indexer.k_proj.weight", spec.indexer_dim, spec.hidden);
    l.attn_q_norm_f32 = static_cast<const float*>(
        get_f32_dev(p + "attn_q_norm.weight", spec.qsa_head_dim));
    l.attn_k_norm_f32 = static_cast<const float*>(
        get_f32_dev(p + "attn_k_norm.weight", spec.qsa_head_dim));
    l.idx_q_norm_f32 = static_cast<const float*>(
        get_f32_dev(p + "indexer.q_norm.weight", spec.indexer_dim));
    l.idx_k_norm_f32 = static_cast<const float*>(
        get_f32_dev(p + "indexer.k_norm.weight", spec.indexer_dim));

    // MoE router, shared expert, and routed experts (supports split gate/up vs down quant).
    l.router_bf16 = get_bf16_dev(p + "ffn_gate_inp.weight", uint64_t(spec.n_experts) * spec.hidden);
    l.shared_gate_bf16 = get_bf16_dev(p + "ffn_gate_inp_shexp.weight", spec.hidden);

    const GgufTensorInfo& sh_gate_info = require_info(p + "ffn_gate_shexp.weight");
    const GgufTensorInfo& sh_up_info = require_info(p + "ffn_up_shexp.weight");
    DevWeight sh_gate{}, sh_up{};
    const float* sh_side_gate = nullptr;
    const float* sh_side_up = nullptr;
    if (sh_gate_info.ggml_type_id != sh_up_info.ggml_type_id) {
        sh_gate.ptr = get_bf16_dev(p + "ffn_gate_shexp.weight", uint64_t(spec.f_shared) * spec.hidden);
        sh_gate.type = GgmlType::BF16;
        sh_up.ptr = get_bf16_dev(p + "ffn_up_shexp.weight", uint64_t(spec.f_shared) * spec.hidden);
        sh_up.type = GgmlType::BF16;
    } else {
        sh_gate = get_gemv_weight(p + "ffn_gate_shexp.weight", spec.f_shared, spec.hidden);
        sh_up = get_gemv_weight(p + "ffn_up_shexp.weight", spec.f_shared, spec.hidden);
        sh_side_gate = side_ptr(p + "ffn_gate_shexp.weight");
        sh_side_up = side_ptr(p + "ffn_up_shexp.weight");
    }
    const DevWeight sh_down = get_gemv_weight(p + "ffn_down_shexp.weight", spec.hidden, spec.f_shared);
    l.shared_type = sh_gate.type;
    l.shared_down_type = sh_down.type;

    auto load_exps = [&](const std::string& suffix, uint64_t exp_k, uint64_t exp_n,
                         GgmlType& out_type) -> const void* {
        const std::string ename = p + suffix;
        const GgufTensorInfo& info = require_info(ename);
        if (info.n_dims != 3 || info.ne[0] != exp_k || info.ne[1] != exp_n ||
            info.ne[2] != spec.n_experts) {
            throw std::runtime_error("engine(mtp): expert shape mismatch on " + ename +
                                     " (got [" + std::to_string(info.ne[0]) + "," +
                                     std::to_string(info.ne[1]) + "," +
                                     std::to_string(info.ne[2]) + "], expected [" +
                                     std::to_string(exp_k) + "," + std::to_string(exp_n) + "," +
                                     std::to_string(spec.n_experts) + "])");
        }
        out_type = ggml_type_from_id(info.ggml_type_id);
        if (!kern::gemv_supported(out_type)) {
            throw std::runtime_error(std::string("engine(mtp): unsupported expert quant ") +
                                     ggml_type_name(out_type) + " on " + ename);
        }
        const TensorView tv = mtp_gguf.tensor_view(info);
        const void* ptr = alloc_and_copy(tv.data, tv.nbytes, "mtp.expert." + ename, rt::MemClass::Expert);
        drop_mmap(tv.data, tv.nbytes);
        return ptr;
    };

    GgmlType gt = GgmlType::F32, ut = GgmlType::F32, dt = GgmlType::F32;
    const void* ex_gate = load_exps("ffn_gate_exps.weight", spec.hidden, spec.f_expert, gt);
    const void* ex_up = load_exps("ffn_up_exps.weight", spec.hidden, spec.f_expert, ut);
    const void* ex_down = load_exps("ffn_down_exps.weight", spec.f_expert, spec.hidden, dt);
    if (gt != ut) {
        throw std::runtime_error("engine(mtp): routed expert gate/up quant types differ in " + p);
    }
    l.expert_type = gt;
    l.expert_down_type = dt;

    const SideEntry* se_g = find_side(p + "ffn_gate_exps.weight");
    const SideEntry* se_u = find_side(p + "ffn_up_exps.weight");
    const SideEntry* se_d = find_side(p + "ffn_down_exps.weight");
    auto mtp_side_stride = [&](const SideEntry* se, uint64_t K) -> uint32_t {
        if (!se) return 0u;
        if (se->n_dims == 3 && se->ne[2] == spec.n_experts && se->ne[0] > 0 && se->ne[1] > 0) {
            if (se->ne[0] == 1 && se->ne[1] == 1) return 1u;
            if (mtp.expert_side_bk == 0u) mtp.expert_side_bk = uint32_t(K / se->ne[0]);
            return uint32_t(se->ne[0] * se->ne[1]);
        }
        if (se->n_dims == 2 && se->ne[1] == spec.n_experts && se->ne[0] == 1) return 1u;
        if (se->n_dims >= 1 && se->ne[0] == spec.n_experts) return 1u;
        return 0u;
    };
    const uint32_t sg_stride = mtp_side_stride(se_g, spec.hidden);
    const uint32_t su_stride = mtp_side_stride(se_u, spec.hidden);
    const uint32_t sd_stride = mtp_side_stride(se_d, spec.f_expert);

    std::vector<kern::MoESlot> host_slots = kern::moe_identity_slots_split(
        l.expert_type, l.expert_down_type, spec.n_experts, spec.f_expert, spec.hidden,
        ex_gate, ex_up, ex_down,
        se_g ? static_cast<const float*>(se_g->dev_ptr) : nullptr,
        se_u ? static_cast<const float*>(se_u->dev_ptr) : nullptr,
        se_d ? static_cast<const float*>(se_d->dev_ptr) : nullptr,
        l.shared_type, l.shared_down_type, sh_gate.ptr, sh_up.ptr, sh_down.ptr,
        sh_side_gate,
        sh_side_up,
        side_ptr(p + "ffn_down_shexp.weight"));

    if (mtp.expert_side_bk > 0u) {
        const float* base_g = se_g ? static_cast<const float*>(se_g->dev_ptr) : nullptr;
        const float* base_u = se_u ? static_cast<const float*>(se_u->dev_ptr) : nullptr;
        const float* base_d = se_d ? static_cast<const float*>(se_d->dev_ptr) : nullptr;
        for (uint32_t e = 0; e < spec.n_experts; ++e) {
            host_slots[e].side_gate = (base_g && sg_stride > 0u) ? (base_g + size_t(e) * sg_stride) : nullptr;
            host_slots[e].side_up   = (base_u && su_stride > 0u) ? (base_u + size_t(e) * su_stride) : nullptr;
            host_slots[e].side_down = (base_d && sd_stride > 0u) ? (base_d + size_t(e) * sd_stride) : nullptr;
        }
    }

    const uint64_t slots_bytes = uint64_t(host_slots.size()) * sizeof(kern::MoESlot);
    l.moe_slots_dev = alloc_and_copy(host_slots.data(), slots_bytes, "mtp.moe_slots." + p,
                                     rt::MemClass::Expert);

    mtp.vram_bytes = vram_bytes;
    mtp.present = true;
    lw.mtp = mtp;
}

namespace {

int weight_codec_to_fitq_code(WeightCodec c) {
    switch (c) {
        case WeightCodec::FitqT2: return fitq::kT2;
        case WeightCodec::FitqT2p5: return fitq::kT2p5;
        case WeightCodec::FitqT3: return fitq::kT3;
        case WeightCodec::FitqT3p5: return fitq::kT3p5;
        case WeightCodec::FitqT4: return fitq::kT4;
        case WeightCodec::FitqT5: return fitq::kT5;
        case WeightCodec::FitqT6: return fitq::kT6;
        case WeightCodec::FitqPlain8:
        case WeightCodec::FitqInt8Row:
            return fitq::kPlain8;
        default: return fitq::kInvalid;
    }
}

std::vector<float> fitq_view_to_f32(const WeightView& v, const std::string& name) {
    uint64_t total = 1;
    for (uint32_t d = 0; d < GGML_MAX_DIMS; ++d) total *= (v.ne[d] ? v.ne[d] : 1ull);

    if (!v.exact_dtype.empty()) {
        std::vector<float> out(size_t(total), 0.0f);
        for (uint64_t i = 0; i < total; ++i) {
            out[size_t(i)] = fitq::exact_to_f32(v.exact_dtype, v.data, i);
        }
        return out;
    }
    if (v.codec == WeightCodec::FitqInt8Row) {
        const uint64_t K = v.ne[0];
        if (K == 0 || total % K != 0) {
            throw std::runtime_error("engine(fitq): invalid int8row shape on " + name);
        }
        const uint64_t rows = total / K;
        std::vector<float> out(size_t(total), 0.0f);
        for (uint64_t r = 0; r < rows; ++r) {
            fitq::decode_int8row_row(v.data, v.s_row, uint32_t(K), r, out.data() + size_t(r * K));
        }
        return out;
    }
    if (v.codec == WeightCodec::FitqPackedRow) {
        const int code = weight_codec_to_fitq_code(v.row_code);
        const uint64_t K = v.ne[0];
        if (code < 0 || code >= fitq::kPlain8 || K == 0 || total % K != 0) {
            throw std::runtime_error("engine(fitq): invalid packedrow view on " + name);
        }
        const uint64_t rows = total / K;
        std::vector<float> out(size_t(total), 0.0f);
        for (uint64_t r = 0; r < rows; ++r) {
            if (!fitq::decode_packedrow_row(code, reinterpret_cast<const uint32_t*>(v.data),
                                            v.s_row, v.unit, uint32_t(K), r,
                                            out.data() + size_t(r * K))) {
                throw std::runtime_error("engine(fitq): corrupt packedrow pad bits on " + name);
            }
        }
        return out;
    }
    if (is_fitq_packed(v.codec) || v.codec == WeightCodec::FitqPlain8) {
        const int code = weight_codec_to_fitq_code(v.codec);
        const uint64_t K = v.ne[0];
        const uint64_t N = total / (K ? K : 1ull);
        fitq::MatrixView mv;
        mv.code = code;
        mv.data = v.data;
        mv.s_row = v.s_row;
        mv.out_signs = v.out_signs;
        mv.in_signs = v.in_signs;
        mv.unit = v.unit;
        mv.N = uint32_t(N);
        mv.K = uint32_t(K);
        mv.rot_in = v.rot_in;
        mv.rot_out = v.rot_out;
        return fitq::original_basis(mv);
    }
    throw std::runtime_error("engine(fitq): unsupported tensor codec on " + name);
}

void drop_host_mmap_pages(const void* ptr, uint64_t nbytes, uint64_t ps) {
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

LoadedWeights load_engine_weights_source(rt::Device& dev, const WeightSource& ws,
                                         const ModelSpec& spec, const Catalog& cat) {
    if (ws.kind() == ContainerKind::Gguf) {
        const GgufFile* gguf = ws.as_gguf();
        if (!gguf) throw std::runtime_error("engine: GgufWeightSource returned null GgufFile");
        return load_engine_weights(dev, *gguf, spec, cat);
    }

    // No format preflight on the FITQ branch: tensors are converted
    // (exact -> F32/BF16, packed -> FITQ kernels) rather than dispatched
    // raw by GGML type, so role x GGML-type rules do not apply. The GGUF
    // branch above delegates to load_engine_weights, which preflights.

    LoadedWeights lw;
    lw.layers.resize(spec.n_layers);
    lw.fitq_expert_metas.resize(spec.n_layers);
    lw.host_fitq_experts.resize(spec.n_layers);

    const uint64_t ps_raw = uint64_t(::sysconf(_SC_PAGESIZE));
    const uint64_t ps = ps_raw ? ps_raw : 4096ull;
    const bool plus_one_norms = ws.norm_needs_plus_one();
    const bool neg_exp_a = ws.ssm_a_is_alog();

    std::unordered_map<std::string, const uint32_t*> dev_sign_cache;
    auto upload_signs = [&](const std::string& sign_name, const uint32_t* host_signs,
                            uint32_t elems, uint32_t rot) -> const uint32_t* {
        if (rot <= 1u || !host_signs || elems == 0u) return nullptr;
        if (!sign_name.empty()) {
            const auto it = dev_sign_cache.find(sign_name);
            if (it != dev_sign_cache.end()) return it->second;
        }
        const uint64_t bytes = ((uint64_t(elems) + 31ull) / 32ull) * sizeof(uint32_t);
        rt::DeviceBuffer buf = dev.alloc(
            bytes, "fitq.signs." + (sign_name.empty() ? std::string("anon") : sign_name),
            rt::MemClass::Weights);
        dev.memcpy_h2d(buf.dev, host_signs, bytes);
        const uint32_t* ptr = static_cast<const uint32_t*>(buf.dev);
        lw.owned_bufs.push_back(std::move(buf));
        if (!sign_name.empty()) dev_sign_cache[sign_name] = ptr;
        return ptr;
    };

    auto upload_vec_f32 = [&](const std::vector<float>& f32, const std::string& tag) -> const void* {
        const uint64_t bytes = uint64_t(f32.size()) * sizeof(float);
        rt::DeviceBuffer buf = dev.alloc(bytes, tag, rt::MemClass::Weights);
        dev.memcpy_h2d(buf.dev, f32.data(), bytes);
        const void* ptr = buf.dev;
        lw.owned_bufs.push_back(std::move(buf));
        return ptr;
    };

    auto upload_vec_bf16 = [&](const std::vector<float>& f32, const std::string& tag) -> const void* {
        std::vector<uint16_t> bf16(f32.size());
        for (size_t i = 0; i < f32.size(); ++i) bf16[i] = f32_to_bf16_rne(f32[i]);
        const uint64_t bytes = uint64_t(bf16.size()) * sizeof(uint16_t);
        rt::DeviceBuffer buf = dev.alloc(bytes, tag, rt::MemClass::Weights);
        dev.memcpy_h2d(buf.dev, bf16.data(), bytes);
        const void* ptr = buf.dev;
        lw.owned_bufs.push_back(std::move(buf));
        return ptr;
    };

    auto get_f32_dev = [&](const std::string& name, bool is_norm = false,
                           bool is_ssm_a = false) -> const void* {
        const WeightView v = ws.tensor_view(name);
        std::vector<float> f32 = fitq_view_to_f32(v, name);
        if (is_norm && plus_one_norms) {
            for (float& x : f32) x += 1.0f;
        }
        if (is_ssm_a && neg_exp_a) {
            for (float& x : f32) x = -std::exp(x);
        }
        const void* ptr = upload_vec_f32(f32, "fitq.f32." + name);
        drop_host_mmap_pages(v.data, v.nbytes, ps);
        return ptr;
    };

    auto get_bf16_dev = [&](const std::string& name, bool transpose_ple_conv = false) -> const void* {
        const WeightView v = ws.tensor_view(name);
        std::vector<float> f32 = fitq_view_to_f32(v, name);
        if (transpose_ple_conv) {
            const uint64_t K = spec.ple.conv_kernel;
            const uint64_t H4 = spec.hc_dim;
            if (K * H4 != f32.size()) {
                throw std::runtime_error("engine(fitq): ple_conv1d shape mismatch on " + name);
            }
            std::vector<float> trans(f32.size());
            for (uint64_t c = 0; c < H4; ++c) {
                for (uint64_t k = 0; k < K; ++k) {
                    trans[size_t(k * H4 + c)] = f32[size_t(c * K + k)];
                }
            }
            f32 = std::move(trans);
        }
        const void* ptr = upload_vec_bf16(f32, "fitq.bf16." + name);
        drop_host_mmap_pages(v.data, v.nbytes, ps);
        return ptr;
    };

    auto load_dev_weight = [&](const std::string& name, uint64_t N, uint64_t K) -> DevWeight {
        const WeightView v = ws.tensor_view(name);
        const uint64_t v_total = v.ne[0] * v.ne[1] * v.ne[2] * v.ne[3];
        if (v.ne[0] != K || v_total != N * K) {
            throw std::runtime_error("engine(fitq): shape mismatch on " + name + " (got [" +
                                     std::to_string(v.ne[0]) + "," + std::to_string(v_total / (v.ne[0] ? v.ne[0] : 1)) +
                                     "], expected [" + std::to_string(K) + "," + std::to_string(N) + "])");
        }
        const bool fitq_matrix =
            (is_fitq_packed(v.codec) || v.codec == WeightCodec::FitqPlain8 ||
             v.codec == WeightCodec::FitqInt8Row) &&
            (N % 16ull == 0ull) && (K % 16ull == 0ull);
        if (!fitq_matrix) {
            const void* bf16_ptr = get_bf16_dev(name);
            return make_gguf_weight(GgmlType::BF16, bf16_ptr, {});
        }

        const bool int8row = (v.codec == WeightCodec::FitqInt8Row);
        const int code = weight_codec_to_fitq_code(v.codec);
        const uint16_t rot_in = int8row ? 1u : v.rot_in;
        const uint16_t rot_out = int8row ? 1u : v.rot_out;
        if (rot_out > 128u) {
            throw std::runtime_error("engine(fitq): rot_out > 128 on " + name);
        }

        rt::DeviceBuffer dbuf = dev.alloc(v.nbytes, "fitq.w." + name, rt::MemClass::Weights);
        dev.memcpy_h2d(dbuf.dev, v.data, v.nbytes);
        const void* dptr = dbuf.dev;
        lw.owned_bufs.push_back(std::move(dbuf));
        drop_host_mmap_pages(v.data, v.nbytes, ps);

        const uint64_t srow_bytes = N * sizeof(uint16_t);
        rt::DeviceBuffer sbuf = dev.alloc(srow_bytes, "fitq.srow." + name, rt::MemClass::Weights);
        dev.memcpy_h2d(sbuf.dev, v.s_row, srow_bytes);
        const uint16_t* sptr = static_cast<const uint16_t*>(sbuf.dev);
        lw.owned_bufs.push_back(std::move(sbuf));

        const uint32_t* out_s_ptr = nullptr;
        if (rot_out > 1u) {
            if (!v.out_signs) {
                throw std::runtime_error("engine(fitq): missing out_signs on " + name);
            }
            const uint64_t os_bytes = ((N + 31ull) / 32ull) * sizeof(uint32_t);
            rt::DeviceBuffer obuf = dev.alloc(os_bytes, "fitq.os." + name, rt::MemClass::Weights);
            dev.memcpy_h2d(obuf.dev, v.out_signs, os_bytes);
            out_s_ptr = static_cast<const uint32_t*>(obuf.dev);
            lw.owned_bufs.push_back(std::move(obuf));
        }

        const std::string sin_key = (rot_in > 1u) ? v.sign_in_name : std::string{};
        const uint32_t* in_s_ptr = upload_signs(sin_key, v.in_signs, uint32_t(K), rot_in);

        DevWeight dw;
        dw.type = GgmlType::F32;
        dw.ptr = dptr;
        dw.is_fitq = true;
        dw.fitq.code = uint8_t(code);
        dw.fitq.data = dptr;
        dw.fitq.s_row = sptr;
        dw.fitq.out_signs = out_s_ptr;
        dw.fitq.unit = int8row ? 1.0f : v.unit;
        dw.fitq.rot_out = rot_out;
        dw.dev_in_signs = in_s_ptr;
        dw.rot_in = rot_in;
        dw.sign_in_name = sin_key;
        return dw;
    };

    // 1. Global tensors: token embedding, final HC, LM head.
    {
        const WeightView emb = ws.tensor_view("token_embd.weight");
        lw.token_embd_codec = emb.codec;
        if (emb.codec == WeightCodec::FitqInt8Row) {
            lw.token_embd_host = emb.data;
            lw.token_embd_scales = emb.s_row;
        } else if (emb.codec == WeightCodec::FitqPackedRow) {
            lw.token_embd_host = emb.data;
            lw.token_embd_scales = emb.s_row;
            lw.token_embd_row_codec = emb.row_code;
            lw.token_embd_unit = emb.unit;
            lw.token_embd_stride_words = emb.row_stride_words;
        } else if (emb.exact_dtype == "BF16") {
            lw.token_embd_host = emb.data;
            lw.token_embd_codec = WeightCodec::BF16;
            lw.token_embd_type = GgmlType::BF16;
        } else if (emb.exact_dtype == "F32") {
            lw.token_embd_host = emb.data;
            lw.token_embd_codec = WeightCodec::F32;
            lw.token_embd_type = GgmlType::F32;
        } else {
            const std::vector<float> f32 = fitq_view_to_f32(emb, "token_embd.weight");
            std::vector<uint8_t> raw(f32.size() * sizeof(float));
            std::memcpy(raw.data(), f32.data(), raw.size());
            lw.token_embd_host = raw.data();
            lw.token_embd_codec = WeightCodec::F32;
            lw.token_embd_type = GgmlType::F32;
            lw.owned_host_bufs.push_back(std::move(raw));
        }

        lw.out_hc_norm_f32 = get_f32_dev("output_hc_norm.weight", /*is_norm=*/true);
        lw.out_hc_down_bf16 = get_bf16_dev("output_hc_down.weight");
        lw.out_hc_up_bf16 = get_bf16_dev("output_hc_up.weight");

        const uint64_t dummy_inj_bytes = spec.hc_streams * spec.hc_dim * sizeof(uint16_t);
        std::vector<uint8_t> zeros(size_t(dummy_inj_bytes), 0);
        rt::DeviceBuffer dummy = dev.alloc(dummy_inj_bytes, "fitq.out_hc_dummy_inj", rt::MemClass::Weights);
        dev.memcpy_h2d(dummy.dev, zeros.data(), dummy_inj_bytes);
        lw.out_hc_dummy_inj_bf16 = dummy.dev;
        lw.owned_bufs.push_back(std::move(dummy));

        if (spec.has_output) {
            lw.lm_head = load_dev_weight("output.weight", spec.vocab, spec.hidden);
        } else {
            lw.lm_head = load_dev_weight("token_embd.weight", spec.vocab, spec.hidden);
        }
    }

    // 2. Per-layer weights.
    uint32_t gdn_idx = 0;
    uint32_t qsa_idx = 0;
    for (uint32_t il = 0; il < spec.n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        LayerWeights& l = lw.layers[il];
        l.kind = spec.layers[il];
        l.sub_idx = (l.kind == LayerKind::Gdn) ? gdn_idx++ : qsa_idx++;

        l.hc_attn_norm_f32 = get_f32_dev(p + "hc_attn_norm.weight", /*is_norm=*/true);
        l.hc_attn_down_bf16 = get_bf16_dev(p + "hc_attn_down.weight");
        l.hc_attn_up_bf16 = get_bf16_dev(p + "hc_attn_up.weight");
        l.hc_attn_inj_bf16 = get_bf16_dev(p + "hc_attn_inject.weight");

        l.hc_ffn_norm_f32 = get_f32_dev(p + "hc_ffn_norm.weight", /*is_norm=*/true);
        l.hc_ffn_down_bf16 = get_bf16_dev(p + "hc_ffn_down.weight");
        l.hc_ffn_up_bf16 = get_bf16_dev(p + "hc_ffn_up.weight");
        l.hc_ffn_inj_bf16 = get_bf16_dev(p + "hc_ffn_inject.weight");

        if (l.kind == LayerKind::Gdn) {
            l.attn_qkv = load_dev_weight(p + "attn_qkv.weight", spec.gdn_conv_dim, spec.hidden);
            l.attn_gate = load_dev_weight(p + "attn_gate.weight", spec.gdn_value_dim, spec.hidden);
            l.ssm_alpha = load_dev_weight(p + "ssm_alpha.weight", spec.gdn_v_heads, spec.hidden);
            l.ssm_beta = load_dev_weight(p + "ssm_beta.weight", spec.gdn_v_heads, spec.hidden);
            l.ssm_out = load_dev_weight(p + "ssm_out.weight", spec.hidden, spec.gdn_value_dim);
            l.ssm_conv_f32 = get_f32_dev(p + "ssm_conv1d.weight");
            l.ssm_a_f32 = get_f32_dev(p + "ssm_a", /*is_norm=*/false, /*is_ssm_a=*/true);
            l.ssm_dt_bias_f32 = get_f32_dev(p + "ssm_dt.bias");
            l.ssm_norm_f32 = get_f32_dev(p + "ssm_norm.weight", /*is_norm=*/false); // GatedRMSNorm uses 1-init
        } else {
            l.attn_q = load_dev_weight(p + "attn_q.weight", spec.qsa_q_dim, spec.hidden);
            l.attn_k = load_dev_weight(p + "attn_k.weight", spec.qsa_kv_dim, spec.hidden);
            l.attn_v = load_dev_weight(p + "attn_v.weight", spec.qsa_v_dim, spec.hidden);
            l.attn_output = load_dev_weight(p + "attn_output.weight", spec.hidden,
                                            uint64_t(spec.qsa_heads) * spec.qsa_head_dim_v);
            if (ws.find_tensor(p + "indexer.qk_proj.weight") != nullptr) {
                l.has_fused_idx_qk = true;
                l.idx_qk_proj = load_dev_weight(p + "indexer.qk_proj.weight",
                                                uint64_t(spec.indexer_heads + 1u) * spec.indexer_dim,
                                                spec.hidden);
                const uint64_t q_dim = uint64_t(spec.indexer_heads) * spec.indexer_dim;
                if (l.idx_qk_proj.is_fitq && (q_dim % l.idx_qk_proj.fitq.rot_out != 0)) {
                    throw std::runtime_error("engine(fitq): fused indexer.qk_proj rot_out crosses Q/K split");
                }
            } else {
                l.has_fused_idx_qk = false;
                l.idx_q_proj = load_dev_weight(p + "indexer.q_proj.weight",
                                               uint64_t(spec.indexer_heads) * spec.indexer_dim,
                                               spec.hidden);
                l.idx_k_proj = load_dev_weight(p + "indexer.k_proj.weight",
                                               spec.indexer_dim, spec.hidden);
            }
            l.attn_q_norm_f32 = static_cast<const float*>(get_f32_dev(p + "attn_q_norm.weight", true));
            l.attn_k_norm_f32 = static_cast<const float*>(get_f32_dev(p + "attn_k_norm.weight", true));
            l.idx_q_norm_f32 = static_cast<const float*>(get_f32_dev(p + "indexer.q_norm.weight", true));
            l.idx_k_norm_f32 = static_cast<const float*>(get_f32_dev(p + "indexer.k_norm.weight", true));
        }

        if (spec.ple.present && il == spec.ple.layer) {
            l.has_ple = true;
            l.ple_key_bf16 = get_bf16_dev(p + "ple_key.weight");
            l.ple_val_bf16 = get_bf16_dev(p + "ple_value.weight");
            l.ple_norm_key_f32 = get_f32_dev(p + "ple_norm_key.weight", true);
            l.ple_norm_query_f32 = get_f32_dev(p + "ple_norm_query.weight", true);
            l.ple_norm_conv_f32 = get_f32_dev(p + "ple_norm_conv.weight", true);
            l.ple_conv_bf16 = get_bf16_dev(p + "ple_conv1d.weight", /*transpose_ple_conv=*/true);
        }

        l.router_bf16 = get_bf16_dev(p + "ffn_gate_inp.weight");
        l.shared_gate_bf16 = get_bf16_dev(p + "ffn_gate_inp_shexp.weight");

        l.has_fitq_shexp = true;
        l.shexp_gate = load_dev_weight(p + "ffn_gate_shexp.weight", spec.f_shared, spec.hidden);
        l.shexp_up = load_dev_weight(p + "ffn_up_shexp.weight", spec.f_shared, spec.hidden);
        l.shexp_down = load_dev_weight(p + "ffn_down_shexp.weight", spec.hidden, spec.f_shared);

        // Routed experts (zero-copy host pointers for ExpertCache::init_fitq)
        if (spec.hidden % 16u != 0u || spec.f_expert % 16u != 0u) {
            throw std::runtime_error("engine(fitq): hidden and f_expert must be multiples of 16");
        }
        l.has_fitq_experts = true;
        LayerFitqExpertMeta& meta = lw.fitq_expert_metas[il];
        meta.experts.resize(spec.n_experts);
        auto& hexps = lw.host_fitq_experts[il];
        hexps.resize(spec.n_experts);

        auto align256 = [](uint64_t n) -> uint64_t { return (n + 255ull) & ~255ull; };
        auto align16 = [](uint64_t n) -> uint64_t { return (n + 15ull) & ~15ull; };
        constexpr uint64_t kGran = 256ull << 10;

        for (uint32_t e = 0; e < spec.n_experts; ++e) {
            const std::string ep_gu = p + "exp." + std::to_string(e) + ".gate_up";
            const std::string ep_dn = p + "exp." + std::to_string(e) + ".down";
            const WeightView vg = ws.tensor_view(ep_gu);
            const WeightView vd = ws.tensor_view(ep_dn);

            const int code_gu = weight_codec_to_fitq_code(vg.codec);
            const int code_dn = weight_codec_to_fitq_code(vd.codec);
            if ((!is_fitq_packed(vg.codec) && vg.codec != WeightCodec::FitqPlain8) ||
                (!is_fitq_packed(vd.codec) && vd.codec != WeightCodec::FitqPlain8) ||
                code_gu < 0 || code_dn < 0) {
                throw std::runtime_error("engine(fitq): unsupported routed expert codec in " + p);
            }
            if (vg.ne[0] != spec.hidden || vg.ne[1] != 2ull * spec.f_expert ||
                vd.ne[0] != spec.f_expert || vd.ne[1] != spec.hidden) {
                throw std::runtime_error("engine(fitq): routed expert shape mismatch in " + ep_gu);
            }

            if (e == 0u) {
                meta.gu_in_signs = (vg.rot_in > 1u) ? vg.in_signs : nullptr;
                meta.gu_rot_in = vg.rot_in;
                l.fitq_moe_in_signs = upload_signs(vg.sign_in_name, vg.in_signs, spec.hidden, vg.rot_in);
                l.fitq_moe_rot_in = vg.rot_in;
                l.fitq_moe_sign_in_name = (vg.rot_in > 1u) ? vg.sign_in_name : std::string{};
            } else if (vg.rot_in != meta.gu_rot_in || vg.in_signs != meta.gu_in_signs) {
                throw std::runtime_error("engine(fitq): layer routed experts disagree on input rotation in " + p);
            }

            LayerFitqExpertMeta::Entry& en = meta.experts[e];
            en.gu_data = vg.data;
            en.gu_data_bytes = vg.nbytes;
            en.gu_s_row = vg.s_row;
            en.gu_s_row_bytes = uint64_t(2u * spec.f_expert) * sizeof(uint16_t);
            en.gu_out_signs = (vg.rot_out > 1u) ? vg.out_signs : nullptr;
            en.gu_out_signs_bytes =
                (vg.rot_out > 1u) ? (((uint64_t(2u * spec.f_expert) + 31ull) / 32ull) * sizeof(uint32_t)) : 0ull;
            en.gu_unit = vg.unit;
            en.gu_code = uint8_t(code_gu);
            en.gu_rot_out = vg.rot_out;

            en.dn_data = vd.data;
            en.dn_data_bytes = vd.nbytes;
            en.dn_s_row = vd.s_row;
            en.dn_s_row_bytes = uint64_t(spec.hidden) * sizeof(uint16_t);
            en.dn_out_signs = (vd.rot_out > 1u) ? vd.out_signs : nullptr;
            en.dn_out_signs_bytes =
                (vd.rot_out > 1u) ? (((uint64_t(spec.hidden) + 31ull) / 32ull) * sizeof(uint32_t)) : 0ull;
            en.dn_in_signs = (vd.rot_in > 1u) ? vd.in_signs : nullptr;
            en.dn_in_signs_bytes =
                (vd.rot_in > 1u) ? (((uint64_t(spec.f_expert) + 31ull) / 32ull) * sizeof(uint32_t)) : 0ull;
            en.dn_unit = vd.unit;
            en.dn_code = uint8_t(code_dn);
            en.dn_rot_in = vd.rot_in;
            en.dn_rot_out = vd.rot_out;

            uint64_t off = align256(en.gu_data_bytes);
            en.dn_data_off = off; off += align256(en.dn_data_bytes);
            en.gu_srow_off = off; off += align16(en.gu_s_row_bytes);
            en.dn_srow_off = off; off += align16(en.dn_s_row_bytes);
            en.gu_os_off = off; off += align16(en.gu_out_signs_bytes);
            en.dn_os_off = off; off += align16(en.dn_out_signs_bytes);
            en.dn_is_off = off; off += align16(en.dn_in_signs_bytes);
            en.packed_bytes = align256(off);
            en.need_granules = uint32_t(std::max<uint64_t>(1ull, (en.packed_bytes + kGran - 1ull) / kGran));
            meta.total_expert_bytes += en.packed_bytes;
            meta.max_expert_bytes = std::max(meta.max_expert_bytes, en.packed_bytes);

            cpu::FitqCpuExpert& ce = hexps[e];
            ce.gate_up = fitq::MatrixView{code_gu, vg.data, vg.s_row, vg.out_signs, vg.in_signs, vg.unit,
                                          2u * spec.f_expert, spec.hidden, vg.rot_in, vg.rot_out};
            ce.down = fitq::MatrixView{code_dn, vd.data, vd.s_row, vd.out_signs, vd.in_signs, vd.unit,
                                       spec.hidden, spec.f_expert, vd.rot_in, vd.rot_out};
        }
    }

    return lw;
}

void dequant_loaded_embd_row(const LoadedWeights& lw, uint32_t H, int32_t tok, float* dst) {
    if (lw.token_embd_codec == WeightCodec::FitqInt8Row) {
        fitq::decode_int8row_row(lw.token_embd_host, lw.token_embd_scales, H, uint64_t(tok), dst);
    } else if (lw.token_embd_codec == WeightCodec::FitqPackedRow) {
        int code = -1;
        switch (lw.token_embd_row_codec) {
            case WeightCodec::FitqT2: code = fitq::kT2; break;
            case WeightCodec::FitqT2p5: code = fitq::kT2p5; break;
            case WeightCodec::FitqT3: code = fitq::kT3; break;
            case WeightCodec::FitqT3p5: code = fitq::kT3p5; break;
            case WeightCodec::FitqT4: code = fitq::kT4; break;
            case WeightCodec::FitqT5: code = fitq::kT5; break;
            case WeightCodec::FitqT6: code = fitq::kT6; break;
            default: break;
        }
        if (code < 0 ||
            !fitq::decode_packedrow_row(code,
                                        reinterpret_cast<const uint32_t*>(lw.token_embd_host),
                                        lw.token_embd_scales, lw.token_embd_unit, H,
                                        uint64_t(tok), dst)) {
            throw std::runtime_error("engine: failed decoding FITQ packedrow token embedding");
        }
    } else {
        const auto& eti = ggml_type_info(lw.token_embd_type);
        const uint64_t row_bytes = (uint64_t(H) / eti.block_size) * eti.type_size;
        const uint8_t* src = lw.token_embd_host + uint64_t(tok) * row_bytes;
        dequantize_row(lw.token_embd_type, src, dst, H);
    }
    if (lw.token_embd_scale != 1.0f) {
        const float sc = lw.token_embd_scale;
        for (uint32_t j = 0; j < H; ++j) dst[j] *= sc;
    }
}

void load_dflash2_weights(rt::Device& dev, const std::string& path,
                          const ModelSpec& target_spec, bool codebooks_in_ram,
                          LoadedWeights& lw) {
    DFlash2LoadOptions opt{};
    opt.codebooks_in_ram = codebooks_in_ram;
    DFlash2Weights dw = DFlash2Weights::load(dev, path, opt);
    const DFlash2Spec& ds = dw.spec;

    if (ds.hidden_size != target_spec.hidden) {
        throw std::runtime_error(
            "engine(dflash2): draft hidden_size (" + std::to_string(ds.hidden_size) +
            ") != target hidden_size (" + std::to_string(target_spec.hidden) + ")");
    }
    if (ds.vocab_size != target_spec.vocab) {
        throw std::runtime_error(
            "engine(dflash2): draft vocab_size (" + std::to_string(ds.vocab_size) +
            ") != target vocab_size (" + std::to_string(target_spec.vocab) + ")");
    }
    if (ds.mask_token_id < 0 || uint32_t(ds.mask_token_id) >= target_spec.vocab) {
        throw std::runtime_error(
            "engine(dflash2): mask_token_id (" + std::to_string(ds.mask_token_id) +
            ") out of target vocab range [0, " + std::to_string(target_spec.vocab) + ")");
    }
    if (target_spec.n_layers > 64u) {
        throw std::runtime_error(
            "engine(dflash2): target n_layers (" + std::to_string(target_spec.n_layers) +
            ") exceeds 64-bit tap mask");
    }
    for (uint32_t l : ds.target_layer_ids) {
        if (l >= target_spec.n_layers) {
            throw std::runtime_error(
                "engine(dflash2): target_layer_id " + std::to_string(l) +
                " >= target n_layers (" + std::to_string(target_spec.n_layers) + ")");
        }
    }

    // Cache target embed[mask_token_id] on device once at load time.
    std::vector<float> mask_emb(target_spec.hidden, 0.0f);
    dequant_loaded_embd_row(lw, target_spec.hidden, ds.mask_token_id, mask_emb.data());
    auto mbuf = dev.alloc(uint64_t(target_spec.hidden) * sizeof(float),
                          "dflash2.mask_embed", rt::MemClass::Weights);
    dev.memcpy_h2d(mbuf.dev, mask_emb.data(), mbuf.bytes, nullptr);
    lw.dflash2_mask_embed_dev = static_cast<const float*>(mbuf.dev);
    lw.owned_bufs.push_back(mbuf);

    lw.dflash2 = std::move(dw);
    lw.has_dflash2 = true;
}

} // namespace ember::detail
