// Tensor catalog implementation. Names follow llama.cpp's llama-arch.cpp
// LLM_TENSOR_INFOS for LLM_ARCH_QWEN4EXP; shapes follow
// src/models/qwen4exp.cpp::load_arch_tensors.
#include "ember/tensor_catalog.h"

#include <algorithm>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <cstdlib>
#include <unordered_map>
#include <unordered_set>

namespace ember {
namespace {

std::string dims_str(const uint64_t* ne, uint32_t n) {
    std::ostringstream o;
    o << "[";
    for (uint32_t i = 0; i < n; ++i) o << (i ? "," : "") << ne[i];
    o << "]";
    return o.str();
}

} // namespace

const char* tensor_class_name(TensorClass c) {
    switch (c) {
    case TensorClass::DenseGpu:       return "dense_gpu";
    case TensorClass::Expert:         return "expert";
    case TensorClass::NgramTable:     return "ngram_table";
    case TensorClass::TokenEmbd:      return "token_embd";
    case TensorClass::Head:           return "head";
    case TensorClass::NormSmall:      return "norm_small";
    case TensorClass::Control:        return "control";
    case TensorClass::Nvfp4ScaleSide: return "nvfp4_scale_side";
    case TensorClass::Unknown:        return "unknown";
    }
    return "?";
}

namespace {

// Host mirror of kern::gemv_supported (src/hip/kernels_gemv.hip): the 19
// types the GPU gemv/gemm/MoE dispatch tables execute natively. ember_core
// cannot link the HIP library, so the preflight uses this copy;
// scripts/check_dispatch_tables.sh extracts both lists and fails on drift.
bool gpu_gemv_type_supported(GgmlType t) {
    switch (t) {
    case GgmlType::F32:
    case GgmlType::F16:
    case GgmlType::BF16:
    case GgmlType::Q8_0:
    case GgmlType::IQ4_NL:
    case GgmlType::NVFP4:
    case GgmlType::Q4_K:
    case GgmlType::Q5_K:
    case GgmlType::Q6_K:
    case GgmlType::IQ4_XS:
    case GgmlType::F8_E4M3:
    case GgmlType::Q2_0:
    case GgmlType::IQ2_S:
    case GgmlType::IQ3_XXS:
    case GgmlType::IQ3_S:
    case GgmlType::IQ2_XXS:
    case GgmlType::IQ2_XS:
    case GgmlType::IQ1_S:
    case GgmlType::IQ1_M:
        return true;
    default:
        return false;
    }
}

bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

} // namespace

void preflight_tensor_formats(const ModelSpec& spec, const std::vector<TensorDesc>& tensors) {
    std::unordered_map<std::string, const TensorDesc*> by_name;
    by_name.reserve(tensors.size());
    for (const auto& t : tensors) by_name.emplace(t.name, &t);
    const bool tied = by_name.find("output.weight") == by_name.end();

    const auto ggml_type_of = [&](const TensorDesc* d) -> GgmlType {
        return static_cast<GgmlType>(uint8_t(d->codec));
    };
    // Shared-expert gate/up are promoted to BF16 at load when their types
    // differ (engine_weights.cpp), so a mixed pair only needs dequantizable
    // types; a uniform pair is dispatched raw and needs a GPU type.
    const auto shexp_promoted = [&](const std::string& name) {
        std::string sibling;
        const std::string gate_suf = "ffn_gate_shexp.weight";
        const std::string up_suf = "ffn_up_shexp.weight";
        if (ends_with(name, gate_suf)) {
            sibling = name.substr(0, name.size() - gate_suf.size()) + up_suf;
        } else if (ends_with(name, up_suf)) {
            sibling = name.substr(0, name.size() - up_suf.size()) + gate_suf;
        } else {
            return false;
        }
        const auto a = by_name.find(name);
        const auto b = by_name.find(sibling);
        if (a == by_name.end() || b == by_name.end()) return false;
        if (!is_ggml_codec(a->second->codec) || !is_ggml_codec(b->second->codec)) return false;
        return ggml_type_of(a->second) != ggml_type_of(b->second);
    };

    std::vector<std::string> offenders;
    for (const auto& e : expected_tensors(spec)) {
        const auto it = by_name.find(e.name);
        if (it == by_name.end()) continue; // missing/optional: catalog reports it
        const TensorDesc* d = it->second;
        if (!is_ggml_codec(d->codec)) continue; // FITQ codecs: native path, not GGML types
        const GgmlType type = ggml_type_of(d);

        enum class Req { Gpu, CpuDequant, GpuAndCpu, Skip };
        Req req = Req::Skip;
        switch (e.cls) {
        case TensorClass::DenseGpu:
            // ssm_conv1d is dequantized to F32 at load despite its class.
            req = ends_with(e.name, "ssm_conv1d.weight")
                      ? Req::CpuDequant
                      : (shexp_promoted(e.name) ? Req::CpuDequant : Req::Gpu);
            break;
        case TensorClass::Expert:
            req = Req::Gpu;
            break;
        case TensorClass::Head:
            req = (e.name == "output.weight") ? Req::Gpu : Req::CpuDequant;
            break;
        case TensorClass::TokenEmbd:
            req = tied ? Req::GpuAndCpu : Req::CpuDequant;
            break;
        case TensorClass::Control:
            // ssm_alpha/beta are dispatched raw through GEMV; the rest of
            // Control (HC, routers, PLE incl. ple_conv1d) is dequantized.
            req = (ends_with(e.name, "ssm_alpha.weight") || ends_with(e.name, "ssm_beta.weight"))
                      ? Req::Gpu
                      : Req::CpuDequant;
            break;
        case TensorClass::NormSmall:
            req = Req::CpuDequant;
            break;
        default:
            req = Req::Skip; // NgramTable packed path, scale side tensors, unknown
            break;
        }
        if (req == Req::Skip) continue;

        const bool gpu_ok = gpu_gemv_type_supported(type);
        const bool cpu_ok = dequant_supported(type);
        const bool ok = (req == Req::Gpu) ? gpu_ok
                        : (req == Req::CpuDequant) ? cpu_ok
                                                   : (gpu_ok && cpu_ok);
        if (ok) continue;
        std::ostringstream o;
        o << "  " << e.name << " [role " << tensor_class_name(e.cls) << ", type "
          << ggml_type_name(type) << "]";
        if (req == Req::Gpu) {
            o << ": GPU-exec weights require a gemv/gemm-supported type "
                 "(Q4_0/Q4_1/Q5_0/Q5_1/MXFP4 are conversion-only)";
        } else if (req == Req::GpuAndCpu) {
            o << ": tied lm_head requires a GPU-supported type and token_embd "
                 "row-gather requires a dequantizable type";
        } else {
            o << ": this role is CPU-dequantized at load and requires a "
                 "dequantizable type";
        }
        offenders.push_back(o.str());
    }

    if (!offenders.empty()) {
        std::ostringstream o;
        o << "engine: weight format preflight rejected " << offenders.size()
          << " tensor(s) before upload:\n";
        for (const auto& s : offenders) o << s << "\n";
        throw std::runtime_error(o.str());
    }
}

std::vector<ExpectedTensor> expected_tensors(const ModelSpec& spec) {
    std::vector<ExpectedTensor> out;
    out.reserve(64 + size_t(spec.n_layers) * 12);

    const auto add = [&](const std::string& name, std::initializer_list<uint64_t> ne,
                         TensorClass cls, bool required = true, bool allow_flat = false) {
        ExpectedTensor e;
        e.name = name;
        e.n_dims = uint32_t(ne.size());
        uint32_t i = 0;
        for (uint64_t d : ne) e.ne[i++] = d;
        e.cls = cls;
        e.required = required;
        e.allow_flat = allow_flat;
        out.push_back(std::move(e));
    };

    const uint64_t H     = spec.hidden;
    const uint64_t hc   = spec.hc_streams;
    const uint64_t hcd  = spec.hc_dim;   // hc * H
    const uint64_t hclr = spec.hc_low_rank;
    const uint64_t E    = spec.n_experts;
    const uint64_t F    = spec.f_expert;
    const uint64_t Fs   = spec.f_shared;

    // --- global ----------------------------------------------------------------
    add("token_embd.weight", {H, spec.vocab}, TensorClass::TokenEmbd);
    // untied lm_head; absent when the model ties embeddings
    add("output.weight", {H, spec.vocab}, TensorClass::Head, /*required=*/false);
    // the final hyper-connection carries the output norm
    add("output_hc_norm.weight", {H, hc}, TensorClass::Head, true, /*allow_flat=*/true);
    add("output_hc_down.weight", {hcd, hclr}, TensorClass::Head);
    add("output_hc_up.weight", {hclr, hcd}, TensorClass::Head);

    if (spec.ple.present) {
        // flat [ple_head_dim, n_rows] gather target; row count comes from the
        // file (the converter pads), so only the innermost dim is fixed
        ExpectedTensor e;
        e.name = "per_layer_token_embd.weight";
        e.n_dims = 2;
        e.ne[0] = spec.ple.head_dim;
        e.ne[1] = spec.ple.total_rows;
        e.cls = TensorClass::NgramTable;
        e.required = true;
        e.allow_flat = false; // ne[1] may exceed total_rows (padding) — checked in match
        out.push_back(std::move(e));
    }

    for (uint32_t il = 0; il < spec.n_layers; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";

        // hyper-connections, two per layer
        add(b + "hc_attn_norm.weight", {H, hc}, TensorClass::Control, true, true);
        add(b + "hc_attn_down.weight", {hcd, hclr}, TensorClass::Control);
        add(b + "hc_attn_up.weight", {hclr, hcd}, TensorClass::Control);
        add(b + "hc_attn_inject.weight", {hcd, hc}, TensorClass::Control);
        add(b + "hc_ffn_norm.weight", {H, hc}, TensorClass::Control, true, true);
        add(b + "hc_ffn_down.weight", {hcd, hclr}, TensorClass::Control);
        add(b + "hc_ffn_up.weight", {hclr, hcd}, TensorClass::Control);
        add(b + "hc_ffn_inject.weight", {hcd, hc}, TensorClass::Control);

        if (spec.layers[il] == LayerKind::Gdn) {
            // GDN: fused qkv + gate, conv, ssm control, out
            add(b + "attn_qkv.weight", {H, spec.gdn_conv_dim}, TensorClass::DenseGpu);
            add(b + "attn_gate.weight", {H, spec.gdn_value_dim}, TensorClass::DenseGpu);
            add(b + "ssm_conv1d.weight", {spec.gdn_conv_kernel, spec.gdn_conv_dim}, TensorClass::DenseGpu);
            add(b + "ssm_dt.bias", {spec.gdn_v_heads}, TensorClass::NormSmall);
            add(b + "ssm_a", {spec.gdn_v_heads}, TensorClass::NormSmall); // no ".weight" suffix
            add(b + "ssm_beta.weight", {H, spec.gdn_v_heads}, TensorClass::Control);
            add(b + "ssm_alpha.weight", {H, spec.gdn_v_heads}, TensorClass::Control);
            add(b + "ssm_norm.weight", {spec.gdn_head_dim}, TensorClass::NormSmall);
            add(b + "ssm_out.weight", {spec.gdn_value_dim, H}, TensorClass::DenseGpu);
        } else {
            // QSA: W_q emits interleaved [q | gate]; GQA kv; separate q/k/v
            add(b + "attn_q.weight", {H, spec.qsa_q_dim}, TensorClass::DenseGpu);
            add(b + "attn_k.weight", {H, spec.qsa_kv_dim}, TensorClass::DenseGpu);
            add(b + "attn_v.weight", {H, spec.qsa_v_dim}, TensorClass::DenseGpu);
            add(b + "attn_output.weight", {uint64_t(spec.qsa_heads) * spec.qsa_head_dim, H},
                TensorClass::DenseGpu);
            add(b + "attn_q_norm.weight", {spec.qsa_head_dim}, TensorClass::NormSmall);
            add(b + "attn_k_norm.weight", {spec.qsa_head_dim}, TensorClass::NormSmall);
            // indexer
            add(b + "indexer.q_proj.weight",
                {H, uint64_t(spec.indexer_heads) * spec.indexer_dim}, TensorClass::DenseGpu);
            add(b + "indexer.k_proj.weight", {H, spec.indexer_dim}, TensorClass::DenseGpu);
            add(b + "indexer.q_norm.weight", {spec.indexer_dim}, TensorClass::NormSmall);
            add(b + "indexer.k_norm.weight", {spec.indexer_dim}, TensorClass::NormSmall);
        }

        if (spec.ple.present && il == spec.ple.layer) {
            add(b + "ple_key.weight", {H, hcd}, TensorClass::Control);
            add(b + "ple_value.weight", {H, H}, TensorClass::Control);
            add(b + "ple_norm_key.weight", {H, hc}, TensorClass::Control, true, true);
            add(b + "ple_norm_query.weight", {H, hc}, TensorClass::Control, true, true);
            add(b + "ple_norm_conv.weight", {H, hc}, TensorClass::Control, true, true);
            add(b + "ple_conv1d.weight", {spec.ple.conv_kernel, hcd}, TensorClass::Control);
        }

        // MoE: router, routed experts (outermost dim = expert), shared expert
        add(b + "ffn_gate_inp.weight", {H, E}, TensorClass::Control);
        add(b + "ffn_gate_exps.weight", {H, F, E}, TensorClass::Expert);
        add(b + "ffn_up_exps.weight", {H, F, E}, TensorClass::Expert);
        add(b + "ffn_down_exps.weight", {F, H, E}, TensorClass::Expert);
        add(b + "ffn_gate_inp_shexp.weight", {H}, TensorClass::Control, true, true);
        add(b + "ffn_gate_shexp.weight", {H, Fs}, TensorClass::DenseGpu);
        add(b + "ffn_up_shexp.weight", {H, Fs}, TensorClass::DenseGpu);
        add(b + "ffn_down_shexp.weight", {Fs, H}, TensorClass::DenseGpu);
    }

    return out;
}

Catalog build_catalog(const ModelSpec& spec, const std::vector<GgufTensorInfo>& tensors) {
    Catalog cat;
    cat.by_class.resize(size_t(TensorClass::Unknown) + 1);

    const std::vector<ExpectedTensor> want = expected_tensors(spec);

    // index the file's tensors by name
    std::map<std::string, const GgufTensorInfo*> have;
    for (const auto& t : tensors) {
        if (have.count(t.name)) {
            // the GGUF reader already rejects duplicates; keep the first
            continue;
        }
        have.emplace(t.name, &t);
    }

    auto class_bytes = [&](TensorClass c) -> ClassStats& {
        return cat.by_class[size_t(c)];
    };

    // --- match expected against the file ----------------------------------------
    std::map<std::string, const GgufTensorInfo*> side_bases; // NVFP4 side-tensor bases seen
    for (const auto& e : want) {
        const auto it = have.find(e.name);
        if (it == have.end()) {
            if (e.required) {
                cat.missing.push_back({e.name, dims_str(e.ne, e.n_dims), "", "missing"});
            }
            continue;
        }
        const GgufTensorInfo* t = it->second;

        // Norm tensors (hc_*_norm, ple_norm_*, output_hc_norm) may be stored
        // flat [hc*H] instead of [H, hc] — llama.cpp loads them with
        // TENSOR_ALLOW_RESHAPE. The PLE table may carry padded rows.
        const bool is_ple_table = e.cls == TensorClass::NgramTable;

        uint64_t want_elems = 1;
        for (uint32_t d = 0; d < e.n_dims; ++d) want_elems *= e.ne[d];

        bool shape_ok = false;
        if (e.allow_flat && t->n_dims == 1 && t->ne[0] == want_elems) {
            shape_ok = true; // stored flat as [hc*H]
        } else if (e.allow_flat && t->n_dims == 2 && t->ne[0] == want_elems &&
                   t->ne[1] == 1) {
            shape_ok = true; // stored as [elems, 1] (e.g. convert_hf_to_gguf ffn_gate_inp_shexp)
        } else if (t->n_dims == e.n_dims) {
            shape_ok = true;
            for (uint32_t d = 0; d < e.n_dims; ++d) {
                if (t->ne[d] == e.ne[d]) continue;
                if (e.allow_flat && d == 0 && e.n_dims == 2 && t->ne[0] == e.ne[0] * e.ne[1] &&
                    t->ne[1] == 1) {
                    continue; // stored flat as [hc*H, 1]
                }
                if (is_ple_table && d == 1 && t->ne[1] >= e.ne[1]) {
                    continue; // padded rows beyond the PLE head ranges
                }
                shape_ok = false;
                break;
            }
        }
        if (!shape_ok) {
            cat.shape_mismatch.push_back({e.name, dims_str(e.ne, e.n_dims),
                                          dims_str(t->ne, t->n_dims), "shape"});
            have.erase(it); // matched-attempted: do not double-report below
            continue;
        }
        ++cat.matched;
        auto& st = class_bytes(e.cls);
        ++st.count;
        st.bytes += t->nbytes;
        have.erase(it);
    }

    // --- classify whatever the expected set did not consume ----------------------
    for (const auto& [name, t] : have) {
        // NVFP4 side tensors written by llama.cpp's converter
        // (conversion/base.py _repack_nvfp4 / _flush_nvfp4_experts)
        const bool is_scale = name.size() > 6 && name.compare(name.size() - 6, 6, ".scale") == 0;
        const bool is_input_scale =
            name.size() > 12 && name.compare(name.size() - 12, 12, ".input_scale") == 0;
        const bool is_k_scale = name.size() > 7 && name.compare(name.size() - 7, 7, ".k_scale") == 0;
        const bool is_v_scale = name.size() > 7 && name.compare(name.size() - 7, 7, ".v_scale") == 0;
        if (is_scale || is_input_scale || is_k_scale || is_v_scale) {
            const size_t suffix = is_scale ? 6 : 12;
            const std::string base = name.substr(0, name.size() - suffix) + ".weight";
            const auto bit = have.find(base);
            const bool base_is_expert = bit != have.end()
                ? (bit->second->n_dims >= 3)
                : [&] {
                    // the base may already have been consumed by the expected set
                    for (const auto& e : want) {
                        if (e.name == base && e.n_dims >= 3) return true;
                    }
                    return false;
                }();
            if (t->ggml_type_id != uint32_t(GgmlType::F32)) {
                cat.shape_mismatch.push_back({name, "[f32 side tensor]", dims_str(t->ne, t->n_dims),
                                              "shape"});
            } else if (base_is_expert) {
                const bool valid_scale_shape =
                    (t->n_dims == 1 && t->ne[0] == spec.n_experts) ||
                    (t->n_dims == 2 && t->ne[1] == spec.n_experts) ||
                    (t->n_dims == 3 && t->ne[2] == spec.n_experts && t->ne[0] > 0 && t->ne[1] > 0);
                if (!valid_scale_shape) {
                    cat.shape_mismatch.push_back({name,
                                                  "[" + std::to_string(spec.n_experts) + "] or [bk, bn, " +
                                                      std::to_string(spec.n_experts) + "]",
                                                  dims_str(t->ne, t->n_dims), "shape"});
                }
            }
            // side tensors are not part of `want`; they appear in by_class
            auto& st = class_bytes(TensorClass::Nvfp4ScaleSide);
            ++st.count;
            st.bytes += t->nbytes;
            continue;
        }

        // anything else is tolerated but reported (e.g. an MTP/draft layer)
        cat.unexpected.push_back({name, "", dims_str(t->ne, t->n_dims), "unexpected"});
        auto& st = class_bytes(TensorClass::Unknown);
        ++st.count;
        st.bytes += t->nbytes;
    }

    // --- quant histogram ----------------------------------------------------------
    {
        std::map<uint32_t, QuantHistEntry> hist;
        for (const auto& t : tensors) {
            (void)ggml_type_info(static_cast<GgmlType>(t.ggml_type_id)); // validates the id
            auto& e = hist[t.ggml_type_id];
            e.type = static_cast<GgmlType>(t.ggml_type_id);
            e.type_name = ggml_type_name(e.type);
            ++e.count;
            e.bytes += t.nbytes;
        }
        cat.quant_hist.reserve(hist.size());
        for (const auto& [id, e] : hist) cat.quant_hist.push_back(e);
        std::sort(cat.quant_hist.begin(), cat.quant_hist.end(),
                  [](const QuantHistEntry& a, const QuantHistEntry& b) {
                      if (a.bytes != b.bytes) return a.bytes > b.bytes;
                      return a.count > b.count;
                  });
    }

    cat.total_bytes = 0;
    for (const auto& t : tensors) cat.total_bytes += t.nbytes;

    return cat;
}

namespace {

const char* codec_label(WeightCodec c) {
    switch (c) {
        case WeightCodec::FitqT2: return "fitq.t2";
        case WeightCodec::FitqT2p5: return "fitq.t2p5";
        case WeightCodec::FitqT3: return "fitq.t3";
        case WeightCodec::FitqT3p5: return "fitq.t3p5";
        case WeightCodec::FitqT4: return "fitq.t4";
        case WeightCodec::FitqT5: return "fitq.t5";
        case WeightCodec::FitqT6: return "fitq.t6";
        case WeightCodec::FitqPlain8: return "fitq.plain8";
        case WeightCodec::FitqInt8Row: return "fitq.int8row";
        case WeightCodec::FitqPackedRow: return "fitq.packedrow";
        case WeightCodec::FitqSigns: return "fitq.signs";
        case WeightCodec::Unknown: return "unknown";
        default: {
            const uint32_t raw = uint32_t(c);
            if (raw < 64u) return ggml_type_name(static_cast<GgmlType>(raw));
            return "unknown";
        }
    }
}

bool dims_match_desc(const ExpectedTensor& e, const TensorDesc& t) {
    auto eq = [](const uint64_t* a, uint32_t na, const uint64_t* b, uint32_t nb) {
        if (na != nb) return false;
        for (uint32_t i = 0; i < na; ++i) {
            if (a[i] != b[i]) return false;
        }
        return true;
    };
    if (eq(e.ne, e.n_dims, t.ne, t.n_dims)) return true;
    // FITQ/HF stores conv1d as [dim, 1, kernel] -> ne = [kernel, 1, dim].
    if (e.n_dims == 2 && t.n_dims == 3 && t.ne[1] == 1 &&
        t.ne[0] == e.ne[0] && t.ne[2] == e.ne[1]) {
        return true;
    }
    if (e.allow_flat && t.n_dims == 1 && e.n_dims == 2 &&
        t.ne[0] == e.ne[0] * e.ne[1]) {
        return true;
    }
    if (e.allow_flat && t.n_dims == 2 && e.n_dims == 2 &&
        t.ne[0] == e.ne[0] * e.ne[1] && t.ne[1] == 1) {
        return true;
    }
    if (e.allow_flat && t.n_dims == 2 && e.n_dims == 1 &&
        t.ne[0] == e.ne[0] && t.ne[1] == 1) {
        return true;
    }
    return false;
}

std::string desc_dims_str(const TensorDesc& t) {
    std::string s = "[";
    for (uint32_t i = 0; i < t.n_dims; ++i) {
        if (i) s += ", ";
        s += std::to_string(t.ne[i]);
    }
    s += "]";
    return s;
}

} // namespace

Catalog build_catalog(const ModelSpec& spec, const std::vector<TensorDesc>& tensors) {
    Catalog cat;
    cat.by_class.resize(size_t(TensorClass::Unknown) + 1);

    const std::vector<ExpectedTensor> want = expected_tensors(spec);
    std::unordered_map<std::string, const TensorDesc*> by_name;
    by_name.reserve(tensors.size() * 2 + 16);
    for (const auto& t : tensors) {
        by_name.emplace(t.name, &t);
    }

    std::unordered_set<std::string> accounted;
    accounted.reserve(tensors.size() * 2 + 16);
    auto class_bytes = [&](TensorClass c) -> ClassStats& {
        return cat.by_class[size_t(c)];
    };

    // Detect per-layer FITQ alternatives before checking the canonical expected list:
    // 1) per-expert split blk.<l>.exp.<e>.{gate_up,down}.weight replacing ffn_{gate,up,down}_exps
    // 2) fused blk.<l>.indexer.qk_proj.weight replacing indexer.{q_proj,k_proj}
    // 3) sharded per_layer_token_embd.shard_<i>.weight replacing per_layer_token_embd.weight
    std::vector<const TensorDesc*> ngram_shards;
    for (const auto& t : tensors) {
        if (t.name.rfind("per_layer_token_embd.shard_", 0) == 0) {
            ngram_shards.push_back(&t);
        }
    }

    auto find_exp_pair = [&](uint32_t l, uint32_t e, const TensorDesc** gu_out, const TensorDesc** dn_out) -> bool {
        const std::string ep = "blk." + std::to_string(l) + ".exp." + std::to_string(e) + ".";
        auto it_gu = by_name.find(ep + "gate_up");
        if (it_gu == by_name.end()) it_gu = by_name.find(ep + "gate_up.weight");
        auto it_dn = by_name.find(ep + "down");
        if (it_dn == by_name.end()) it_dn = by_name.find(ep + "down.weight");
        if (it_gu == by_name.end() || it_dn == by_name.end()) return false;
        if (gu_out) *gu_out = it_gu->second;
        if (dn_out) *dn_out = it_dn->second;
        return true;
    };

    auto check_split_experts = [&](uint32_t l) -> bool {
        if (spec.n_experts == 0) return false;
        for (uint32_t e = 0; e < spec.n_experts; ++e) {
            if (!find_exp_pair(l, e, nullptr, nullptr)) return false;
        }
        return true;
    };

    auto exp_dims_str = [](const ExpectedTensor& e) {
        std::string s = "[";
        for (uint32_t i = 0; i < e.n_dims; ++i) {
            if (i) s += ", ";
            s += std::to_string(e.ne[i]);
        }
        s += "]";
        return s;
    };

    std::unordered_set<uint32_t> split_exp_layers;
    std::unordered_set<uint32_t> fused_idx_layers;
    for (uint32_t l = 0; l < spec.n_layers; ++l) {
        if (!by_name.count("blk." + std::to_string(l) + ".ffn_gate_exps.weight") &&
            check_split_experts(l)) {
            split_exp_layers.insert(l);
        }
        const std::string qk_name = "blk." + std::to_string(l) + ".indexer.qk_proj.weight";
        if (!by_name.count("blk." + std::to_string(l) + ".indexer.q_proj.weight") &&
            by_name.count(qk_name)) {
            fused_idx_layers.insert(l);
        }
    }

    for (const auto& e : want) {
        auto it = by_name.find(e.name);
        if (it == by_name.end()) {
            // Check valid FITQ representations for sharded ngram, split experts, and fused indexer QK.
            if (e.cls == TensorClass::NgramTable && !ngram_shards.empty()) {
                for (const TensorDesc* sh : ngram_shards) {
                    accounted.insert(sh->name);
                    auto& st = class_bytes(TensorClass::NgramTable);
                    ++st.count;
                    st.bytes += sh->nbytes + sh->aux_bytes;
                }
                ++cat.matched;
                continue;
            }
            if (e.name.rfind("blk.", 0) == 0) {
                const size_t dot = e.name.find('.', 4);
                if (dot != std::string::npos) {
                    const uint32_t l = uint32_t(std::strtoul(e.name.substr(4, dot - 4).c_str(), nullptr, 10));
                    const std::string rest = e.name.substr(dot + 1);
                    if (split_exp_layers.count(l) &&
                        (rest == "ffn_gate_exps.weight" || rest == "ffn_up_exps.weight" ||
                         rest == "ffn_down_exps.weight")) {
                        if (rest == "ffn_gate_exps.weight") {
                            for (uint32_t ex = 0; ex < spec.n_experts; ++ex) {
                                const TensorDesc* gu = nullptr;
                                const TensorDesc* dn = nullptr;
                                (void)find_exp_pair(l, ex, &gu, &dn);
                                bool ok_shape = (gu->n_dims == 2 && gu->ne[0] == spec.hidden && gu->ne[1] == 2 * spec.f_expert) &&
                                                (dn->n_dims == 2 && dn->ne[0] == spec.f_expert && dn->ne[1] == spec.hidden);
                                if (!ok_shape) {
                                    cat.shape_mismatch.push_back({gu->name, "[H, 2*F] / [F, H]", desc_dims_str(*gu), "shape"});
                                }
                                accounted.insert(gu->name);
                                accounted.insert(dn->name);
                                auto& st = class_bytes(TensorClass::Expert);
                                st.count += 2;
                                st.bytes += gu->nbytes + gu->aux_bytes + dn->nbytes + dn->aux_bytes;
                            }
                        }
                        ++cat.matched;
                        continue;
                    }
                    if (fused_idx_layers.count(l) &&
                        (rest == "indexer.q_proj.weight" || rest == "indexer.k_proj.weight")) {
                        if (rest == "indexer.q_proj.weight") {
                            const TensorDesc* qk = by_name["blk." + std::to_string(l) + ".indexer.qk_proj.weight"];
                            const uint64_t want_n = uint64_t(spec.indexer_heads + 1) * spec.indexer_dim;
                            if (!(qk->n_dims == 2 && qk->ne[0] == spec.hidden && qk->ne[1] == want_n)) {
                                cat.shape_mismatch.push_back({qk->name,
                                    "[" + std::to_string(spec.hidden) + ", " + std::to_string(want_n) + "]",
                                    desc_dims_str(*qk), "shape"});
                            }
                            accounted.insert(qk->name);
                            auto& st = class_bytes(TensorClass::DenseGpu);
                            ++st.count;
                            st.bytes += qk->nbytes + qk->aux_bytes;
                        }
                        ++cat.matched;
                        continue;
                    }
                }
            }
            if (e.required) {
                cat.missing.push_back({e.name, exp_dims_str(e), "", "missing"});
            }
            continue;
        }
        const TensorDesc* t = it->second;
        accounted.insert(e.name);
        ++cat.matched;

        const bool is_ple_table = e.cls == TensorClass::NgramTable;
        const bool dims_ok = is_ple_table
                                 ? (t->n_dims == 2 && t->ne[0] == e.ne[0] && t->ne[1] >= e.ne[1])
                                 : dims_match_desc(e, *t);
        if (!dims_ok) {
            cat.shape_mismatch.push_back({e.name, exp_dims_str(e), desc_dims_str(*t), "shape"});
        }
        auto& st = class_bytes(e.cls);
        ++st.count;
        st.bytes += t->nbytes + t->aux_bytes;
    }

    auto ends_with = [](const std::string& s, const char* suf) {
        const size_t n = std::strlen(suf);
        return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
    };

    for (const auto& t : tensors) {
        if (accounted.count(t.name)) continue;
        if (ends_with(t.name, ".scale") || ends_with(t.name, ".input_scale")) {
            auto& st = class_bytes(TensorClass::Nvfp4ScaleSide);
            ++st.count;
            st.bytes += t.nbytes + t.aux_bytes;
            continue;
        }
        if (t.name == "output_norm.weight" || t.name.find(".ple_hash.") != std::string::npos) {
            auto& st = class_bytes(TensorClass::NormSmall);
            ++st.count;
            st.bytes += t.nbytes + t.aux_bytes;
            continue;
        }
        if (t.role == "vision" || t.role == "drafter" || t.role == "mtp") {
            auto& st = class_bytes(TensorClass::Unknown);
            ++st.count;
            st.bytes += t.nbytes + t.aux_bytes;
            continue;
        }
        cat.unexpected.push_back({t.name, "", desc_dims_str(t), "unexpected"});
        auto& st = class_bytes(TensorClass::Unknown);
        ++st.count;
        st.bytes += t.nbytes + t.aux_bytes;
    }

    {
        std::map<uint32_t, QuantHistEntry> hist;
        for (const auto& t : tensors) {
            const uint32_t key = uint32_t(t.codec);
            auto& e = hist[key];
            if (key < 64u) e.type = static_cast<GgmlType>(key);
            e.type_name = codec_label(t.codec);
            ++e.count;
            e.bytes += t.nbytes + t.aux_bytes;
        }
        cat.quant_hist.reserve(hist.size());
        for (const auto& [id, e] : hist) {
            (void)id;
            cat.quant_hist.push_back(e);
        }
        std::sort(cat.quant_hist.begin(), cat.quant_hist.end(),
                  [](const QuantHistEntry& a, const QuantHistEntry& b) {
                      if (a.bytes != b.bytes) return a.bytes > b.bytes;
                      return a.count > b.count;
                  });
    }

    cat.total_bytes = 0;
    for (const auto& t : tensors) cat.total_bytes += t.nbytes + t.aux_bytes;

    return cat;
}

} // namespace ember
