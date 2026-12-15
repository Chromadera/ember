// v0 placement estimate + report rendering for ember-inspect.
#include "placement.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <iomanip>

namespace ember {
namespace {

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

std::string gib(uint64_t bytes) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.3f GiB (%llu B)", double(bytes) / kGiB,
                  static_cast<unsigned long long>(bytes));
    return buf;
}

std::string mib(uint64_t bytes) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.2f MiB", double(bytes) / (1024.0 * 1024.0));
    return buf;
}

std::string num(uint64_t v) { return std::to_string(v); }

// minimal JSON string escaping
std::string jesc(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
        case '"':  o += "\\\""; break;
        case '\\': o += "\\\\"; break;
        case '\n': o += "\\n"; break;
        case '\r': o += "\\r"; break;
        case '\t': o += "\\t"; break;
        default:
            if (static_cast<unsigned char>(c) < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                o += buf;
            } else {
                o += c;
            }
        }
    }
    return o;
}

const ClassStats& cls(const Catalog& cat, TensorClass c) {
    return cat.by_class[size_t(c)];
}

} // namespace

PlacementEstimate estimate_placement(const ModelSpec& spec, const Catalog& cat,
                                      const PlacementInput& in) {
    PlacementEstimate e;

    // ---- per-token decode bytes (B = 1), DESIGN.md §9 ------------------------
    // dense + HC + router: every Tier-G weight is walked once per token
    e.dense_bytes = cls(cat, TensorClass::DenseGpu).bytes +
                    cls(cat, TensorClass::Control).bytes +
                    cls(cat, TensorClass::NormSmall).bytes;

    // routed: top-k experts per layer. One expert = gate + up + down.
    // With uniform F the per-layer expert bytes are identical; compute exact
    // per layer from the catalog bytes.
    {
        const uint64_t layers_with_moe = spec.n_layers;
        const uint64_t expert_all = cls(cat, TensorClass::Expert).bytes;
        if (layers_with_moe > 0 && expert_all > 0) {
            const uint64_t per_layer = expert_all / layers_with_moe;
            e.expert_per_slot = per_layer / spec.n_experts; // uniform experts
            // one expert x top-k x layers (fixed in integration: was per_layer * top_k,
            // i.e. a whole layer's experts times top-k, ~E/L = 10.7x too high for Flash)
            e.expert_bytes = e.expert_per_slot * spec.n_experts_used * layers_with_moe;
            e.experts_total = uint64_t(spec.n_experts) * spec.n_layers;
        }
    }

    e.head_bytes = cls(cat, TensorClass::Head).bytes;

    // GDN recurrent state: fp32 [head_dim x head_dim] per V head, read+write
    {
        const uint64_t state = uint64_t(spec.gdn_head_dim) * spec.gdn_head_dim * 4;
        e.gdn_state_bytes = 2 * uint64_t(spec.n_gdn_layers()) * spec.gdn_v_heads * state;
    }

    e.total_decode_bytes = e.dense_bytes + e.expert_bytes + e.head_bytes + e.gdn_state_bytes;

    // ---- KV cache at ctx (bf16) -----------------------------------------------
    const uint64_t ctx = in.ctx != 0 ? in.ctx : spec.ctx_train;
    const uint64_t qsa = spec.n_qsa_layers();
    // the QSA block size (compress ratio of the first QSA layer; layer 0 is GDN)
    uint32_t qsa_ratio = 0;
    for (uint32_t i = 0; i < spec.n_layers; ++i) {
        if (spec.layers[i] == LayerKind::Qsa) {
            qsa_ratio = spec.compress_ratios[i] ? spec.compress_ratios[i] : 4;
            break;
        }
    }
    // K/V at the chosen KV type (bytes/element incl. block scales: bf16 2.0, q8 34/32, q4 36/64)
    e.kv_bytes = uint64_t(double(ctx) * double(qsa * spec.qsa_kv_heads *
                                              (spec.qsa_head_dim + spec.qsa_head_dim_v)) *
                          in.kv_bytes_per_elem);
    // raw indexer keys are kept only for the open (incomplete) block: <= ratio-1 tokens per slot
    // (DESIGN §2.1); finished blocks keep only their pooled bf16 block key below
    e.idx_raw_bytes = uint64_t(qsa_ratio ? qsa_ratio - 1 : 3) * qsa * spec.indexer_dim * 2;
    e.idx_block_bytes = (ctx / qsa_ratio + 1) * qsa * 256; // 128 dims * bf16 per block key
    e.kv_total_bytes = e.kv_bytes + e.idx_raw_bytes + e.idx_block_bytes;

    // ---- v0 tier plan ------------------------------------------------------------
    e.tier_g_bytes = e.dense_bytes + e.head_bytes;

    const uint64_t vram_bytes = uint64_t(in.vram_gib * kGiB);
    const uint64_t reserve = uint64_t(in.reserve_gib * kGiB);
    uint64_t free = 0;
    if (vram_bytes > e.tier_g_bytes + e.kv_total_bytes + reserve) {
        free = vram_bytes - e.tier_g_bytes - e.kv_total_bytes - reserve;
    }
    e.expert_total_bytes = cls(cat, TensorClass::Expert).bytes;
    e.expert_in_vram = std::min(free, e.expert_total_bytes);
    if (e.expert_per_slot > 0) {
        e.experts_fit = std::min(e.expert_in_vram / e.expert_per_slot, e.experts_total);
    }
    e.expert_resident_frac =
        e.expert_total_bytes ? double(e.expert_in_vram) / double(e.expert_total_bytes) : 0.0;

    const uint64_t emb_bytes = cls(cat, TensorClass::TokenEmbd).bytes;
    const uint64_t experts_left = e.expert_total_bytes - e.expert_in_vram;
    e.ram_needed_bytes = emb_bytes + experts_left;

    // n-gram table never goes to VRAM/RAM wholesale: 16 rows/token from NVMe
    // (DESIGN.md §2.1/§4.1). If the model has no PLE there is no table.
    e.ngram_on_nvme = spec.ple.present;
    {
        const uint64_t ram_bytes = uint64_t(in.ram_gib * kGiB);
        const uint64_t ram_after_emb =
            ram_bytes > emb_bytes ? ram_bytes - emb_bytes : 0;
        e.experts_spill_to_nvme = experts_left > ram_after_emb;
    }

    return e;
}

std::string render_report(const ModelSpec& spec, const Catalog& cat, const GgufFile& f,
                          const PlacementEstimate& est, const PlacementInput& in) {
    std::ostringstream o;
    const uint64_t ctx = in.ctx != 0 ? in.ctx : spec.ctx_train;

    o << "== model spec ==\n" << model_spec_summary(spec) << "\n";
    o << "\n== file ==\n";
    o << "shards: " << f.shard_paths().size() << " (split.count " << f.split_count() << ")\n";
    for (const auto& p : f.shard_paths()) o << "  " << p << "\n";
    o << "tensors: " << f.tensors().size()
      << " (declared " << (f.total_tensor_count() ? num(f.total_tensor_count()) : std::string("n/a"))
      << "), alignment " << f.alignment() << ", gguf v" << f.version() << "\n";
    o << "total tensor bytes: " << gib(f.tensor_bytes_total()) << "\n";

    o << "\n== tensor classes ==\n";
    static const TensorClass kOrder[] = {
        TensorClass::DenseGpu, TensorClass::Expert, TensorClass::Control,
        TensorClass::NormSmall, TensorClass::Head, TensorClass::TokenEmbd,
        TensorClass::NgramTable, TensorClass::Nvfp4ScaleSide, TensorClass::Unknown,
    };
    uint32_t sum_count = 0;
    uint64_t sum_bytes = 0;
    for (TensorClass c : kOrder) {
        const auto& st = cat.by_class[size_t(c)];
        if (st.count == 0) continue;
        o << "  " << tensor_class_name(c) << ": " << st.count << " tensors, " << gib(st.bytes) << "\n";
        sum_count += st.count;
        sum_bytes += st.bytes;
    }
    o << "  (sum " << sum_count << " tensors, " << gib(sum_bytes) << ")\n";

    o << "\n== quant type histogram (by bytes) ==\n";
    for (const auto& q : cat.quant_hist) {
        const char* tname = q.type_name.empty() ? ggml_type_name(q.type) : q.type_name.c_str();
        o << "  " << tname << ": " << q.count << " tensors, " << gib(q.bytes) << "\n";
    }

    o << "\n== catalog validation ==\n";
    o << "  matched: " << cat.matched << "\n";
    o << "  missing: " << cat.missing.size() << "\n";
    for (const auto& m : cat.missing) {
        o << "    MISSING " << m.name << " expected " << m.expected << "\n";
    }
    o << "  shape mismatches: " << cat.shape_mismatch.size() << "\n";
    for (const auto& m : cat.shape_mismatch) {
        o << "    BAD SHAPE " << m.name << " expected " << m.expected << ", got " << m.actual << "\n";
    }
    o << "  unexpected: " << cat.unexpected.size() << "\n";
    for (const auto& m : cat.unexpected) {
        o << "    UNEXPECTED " << m.name << " " << m.actual << "\n";
    }
    o << "  " << (cat.ok() ? "catalog OK (no missing, no shape errors)"
                          : "catalog HAS PROBLEMS (see above)") << "\n";

    o << "\n== per-token decode bytes (B=1, computed) ==\n";
    o << "  dense+HC+router : " << gib(est.dense_bytes) << "\n";
    o << "  routed (top-" << spec.n_experts_used << "): " << gib(est.expert_bytes)
      << "  (per expert " << mib(est.expert_per_slot) << ")\n";
    o << "  head             : " << gib(est.head_bytes) << "\n";
    o << "  GDN state r/w     : " << gib(est.gdn_state_bytes) << "\n";
    o << "  total             : " << gib(est.total_decode_bytes) << "\n";
    {
        // modelled roofline at the locally measured 7900 XTX HBM bandwidth
        const double bw = 941.0e9;
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.0f", est.total_decode_bytes ? bw / double(est.total_decode_bytes) : 0.0);
        o << "  modelled decode ceiling @941 GB/s (measured local BW, DESIGN §9): "
          << buf << " tok/s if everything were resident\n";
    }

    o << "\n== kv cache at ctx " << ctx << " (" << in.kv_type << ", computed) ==\n";
    o << "  qsa k+v      : " << gib(est.kv_bytes) << "\n";
    o << "  indexer raw k (open block only): " << gib(est.idx_raw_bytes) << "\n";
    o << "  indexer block keys: " << gib(est.idx_block_bytes) << "\n";
    o << "  total        : " << gib(est.kv_total_bytes) << "\n";

    o << "\n== v0 placement estimate ("
      << "vram " << in.vram_gib << " GiB, ram " << in.ram_gib << " GiB, reserve "
      << in.reserve_gib << " GiB) ==\n";
    o << "  Tier G (dense+control+norm+head weights): " << gib(est.tier_g_bytes) << "\n";
    o << "  KV at ctx                                : " << gib(est.kv_total_bytes) << "\n";
    o << "  routed experts total                     : " << gib(est.expert_total_bytes) << "\n";
    o << "  experts fit in VRAM after G+KV+reserve   : " << gib(est.expert_in_vram)
      << " (" << est.experts_fit << " of " << est.experts_total << " whole experts, "
      << int(est.expert_resident_frac * 100.0 + 0.5) << "% resident, slot "
      << mib(est.expert_per_slot) << ")\n";
    o << "  RAM needed (token_embd + cold experts)    : " << gib(est.ram_needed_bytes) << "\n";
    o << "  n-gram table: "
      << (spec.ple.present
              ? (std::string(gib(cls(cat, TensorClass::NgramTable).bytes)) + " -> NVMe/page cache (16 rows/token)")
              : std::string("absent"))
      << "\n";
    if (est.experts_spill_to_nvme) {
        o << "  WARNING: experts do not fit in RAM either; the tail would spill to NVMe (loud warning at load)\n";
    }
    return o.str();
}

std::string render_report_json(const ModelSpec& spec, const Catalog& cat, const GgufFile& f,
                               const PlacementEstimate& est, const PlacementInput& in) {
    std::ostringstream o;
    o << "{\n";

    // spec
    o << "  \"arch\": \"" << jesc(spec.arch) << "\",\n";
    o << "  \"hidden\": " << spec.hidden << ", \"layers\": " << spec.n_layers
      << ", \"gdn_layers\": " << spec.n_gdn_layers() << ", \"qsa_layers\": " << spec.n_qsa_layers()
      << ", \"vocab\": " << spec.vocab << ", \"ctx_train\": " << spec.ctx_train << ",\n";
    o << "  \"rms_eps\": " << spec.rms_eps << ", \"eos_token_id\": " << spec.eos_token_id
      << ", \"bos_token_id\": " << spec.bos_token_id
      << ", \"tied_output\": " << (spec.tied_output ? "true" : "false") << ",\n";
    o << "  \"qsa\": {\"heads\": " << spec.qsa_heads << ", \"kv_heads\": " << spec.qsa_kv_heads
      << ", \"head_dim\": " << spec.qsa_head_dim << ", \"q_gate_dim\": " << spec.qsa_q_dim
      << ", \"indexer_heads\": " << spec.indexer_heads << ", \"indexer_dim\": " << spec.indexer_dim
      << ", \"indexer_top_k\": " << spec.indexer_top_k
      << ", \"rope_dims\": " << spec.rope_dims << ", \"rope_theta\": " << spec.rope_theta
      << ", \"rope_sections\": [" << spec.rope_sections[0] << "," << spec.rope_sections[1] << ","
      << spec.rope_sections[2] << "," << spec.rope_sections[3] << "]},\n";
    o << "  \"gdn\": {\"head_dim\": " << spec.gdn_head_dim << ", \"qk_heads\": " << spec.gdn_qk_heads
      << ", \"v_heads\": " << spec.gdn_v_heads << ", \"conv_kernel\": " << spec.gdn_conv_kernel
      << ", \"key_dim\": " << spec.gdn_key_dim << ", \"value_dim\": " << spec.gdn_value_dim
      << ", \"conv_dim\": " << spec.gdn_conv_dim << "},\n";
    o << "  \"moe\": {\"n_experts\": " << spec.n_experts << ", \"top_k\": " << spec.n_experts_used
      << ", \"f_expert\": " << spec.f_expert << ", \"f_shared\": " << spec.f_shared << "},\n";
    o << "  \"hc\": {\"streams\": " << spec.hc_streams << ", \"low_rank\": " << spec.hc_low_rank
      << ", \"dim\": " << spec.hc_dim << "},\n";
    o << "  \"ple\": {\"present\": " << (spec.ple.present ? "true" : "false");
    if (spec.ple.present) {
        o << ", \"layer\": " << spec.ple.layer << ", \"ngram_size\": " << spec.ple.ngram_size
          << ", \"heads_per_ngram\": " << spec.ple.heads_per_ngram << ", \"n_heads\": " << spec.ple.n_heads
          << ", \"head_dim\": " << spec.ple.head_dim << ", \"conv_kernel\": " << spec.ple.conv_kernel
          << ", \"eos_token_id\": " << spec.ple.eos_token_id
          << ", \"image_token_id\": " << spec.ple.image_token_id
          << ", \"total_rows\": " << spec.ple.total_rows
          << ", \"layer_multipliers\": [";
        for (size_t i = 0; i < spec.ple.layer_multipliers.size(); ++i) {
            o << (i ? "," : "") << spec.ple.layer_multipliers[i];
        }
        o << "], \"head_offsets\": [";
        for (size_t i = 0; i < spec.ple.head_offsets.size(); ++i) {
            o << (i ? "," : "") << spec.ple.head_offsets[i];
        }
        o << "], \"head_vocab_sizes\": [";
        for (size_t i = 0; i < spec.ple.head_vocab_sizes.size(); ++i) {
            o << (i ? "," : "") << spec.ple.head_vocab_sizes[i];
        }
        o << "]";
    }
    o << "},\n";

    // file
    o << "  \"file\": {\"gguf_version\": " << f.version() << ", \"alignment\": " << f.alignment()
      << ", \"split_count\": " << f.split_count() << ", \"tensor_count\": " << f.tensors().size()
      << ", \"total_tensor_bytes\": " << f.tensor_bytes_total()
      << ", \"shards\": [";
    for (size_t i = 0; i < f.shard_paths().size(); ++i) {
        o << (i ? "," : "") << "\"" << jesc(f.shard_paths()[i]) << "\"";
    }
    o << "]},\n";

    // classes
    o << "  \"classes\": {";
    bool first = true;
    for (int c = 0; c <= int(TensorClass::Unknown); ++c) {
        const auto& st = cat.by_class[size_t(c)];
        if (st.count == 0) continue;
        o << (first ? "" : ",") << "\n    \"" << tensor_class_name(TensorClass(c)) << "\": {\"count\": "
          << st.count << ", \"bytes\": " << st.bytes << "}";
        first = false;
    }
    o << (first ? "},\n" : "\n  },\n");

    // quant histogram
    o << "  \"quant_hist\": [";
    for (size_t i = 0; i < cat.quant_hist.size(); ++i) {
        const auto& q = cat.quant_hist[i];
        const char* tname = q.type_name.empty() ? ggml_type_name(q.type) : q.type_name.c_str();
        o << (i ? "," : "") << "\n    {\"type\": \"" << jesc(tname) << "\", \"count\": "
          << q.count << ", \"bytes\": " << q.bytes << "}";
    }
    o << (cat.quant_hist.empty() ? "],\n" : "\n  ],\n");

    // validation
    o << "  \"catalog\": {\"matched\": " << cat.matched << ", \"ok\": "
      << (cat.ok() ? "true" : "false") << ",\n    \"missing\": [";
    for (size_t i = 0; i < cat.missing.size(); ++i) {
        o << (i ? "," : "") << "\"" << jesc(cat.missing[i].name) << "\"";
    }
    o << "], \"shape_mismatch\": [";
    for (size_t i = 0; i < cat.shape_mismatch.size(); ++i) {
        o << (i ? "," : "") << "{\"name\": \"" << jesc(cat.shape_mismatch[i].name)
          << "\", \"expected\": \"" << jesc(cat.shape_mismatch[i].expected) << "\", \"actual\": \""
          << jesc(cat.shape_mismatch[i].actual) << "\"}";
    }
    o << "], \"unexpected\": [";
    for (size_t i = 0; i < cat.unexpected.size(); ++i) {
        o << (i ? "," : "") << "\"" << jesc(cat.unexpected[i].name) << "\"";
    }
    o << "]},\n";

    // decode bytes + placement
    o << "  \"decode_bytes\": {\"dense\": " << est.dense_bytes
      << ", \"routed\": " << est.expert_bytes << ", \"head\": " << est.head_bytes
      << ", \"gdn_state_rw\": " << est.gdn_state_bytes << ", \"total\": " << est.total_decode_bytes
      << "},\n";
    const uint64_t ctx = in.ctx != 0 ? in.ctx : spec.ctx_train;
    o << "  \"kv_at_ctx\": {\"ctx\": " << ctx << ", \"kv\": " << est.kv_bytes
      << ", \"idx_raw\": " << est.idx_raw_bytes << ", \"idx_blocks\": " << est.idx_block_bytes
      << ", \"total\": " << est.kv_total_bytes << "},\n";
    o << "  \"placement\": {\"tier_g\": " << est.tier_g_bytes
      << ", \"experts_total\": " << est.expert_total_bytes
      << ", \"experts_in_vram\": " << est.expert_in_vram
      << ", \"experts_fit\": " << est.experts_fit
      << ", \"experts_total_count\": " << est.experts_total
      << ", \"expert_resident_frac\": " << est.expert_resident_frac
      << ", \"ram_needed\": " << est.ram_needed_bytes
      << ", \"ngram_on_nvme\": " << (est.ngram_on_nvme ? "true" : "false")
      << ", \"experts_spill_to_nvme\": " << (est.experts_spill_to_nvme ? "true" : "false")
      << "},\n";
    o << "  \"inputs\": {\"vram_gib\": " << in.vram_gib << ", \"ram_gib\": " << in.ram_gib
      << ", \"ctx\": " << ctx << ", \"reserve_gib\": " << in.reserve_gib << "}\n";
    o << "}\n";
    return o.str();
}

namespace {

std::string render_tail_text(const ModelSpec& spec, const Catalog& cat,
                             const PlacementEstimate& est, const PlacementInput& in) {
    const uint64_t ctx = in.ctx != 0 ? in.ctx : spec.ctx_train;
    std::ostringstream o;
    o << "\n== tensor classes ==\n";
    static const TensorClass kOrder[] = {
        TensorClass::DenseGpu, TensorClass::Expert, TensorClass::Control,
        TensorClass::NormSmall, TensorClass::Head, TensorClass::TokenEmbd,
        TensorClass::NgramTable, TensorClass::Nvfp4ScaleSide, TensorClass::Unknown,
    };
    uint64_t sum_count = 0, sum_bytes = 0;
    for (TensorClass c : kOrder) {
        const ClassStats& st = cls(cat, c);
        if (st.count == 0) continue;
        o << "  " << tensor_class_name(c) << ": " << st.count << " tensors, " << gib(st.bytes) << "\n";
        sum_count += st.count;
        sum_bytes += st.bytes;
    }
    o << "  (sum " << sum_count << " tensors, " << gib(sum_bytes) << ")\n";

    o << "\n== quant type histogram (by bytes) ==\n";
    for (const auto& q : cat.quant_hist) {
        const char* tname = q.type_name.empty() ? ggml_type_name(q.type) : q.type_name.c_str();
        o << "  " << tname << ": " << q.count << " tensors, " << gib(q.bytes) << "\n";
    }

    o << "\n== catalog validation ==\n";
    o << "  matched: " << cat.matched << "\n";
    o << "  missing: " << cat.missing.size() << "\n";
    for (const auto& m : cat.missing) o << "    MISSING " << m.name << " expected " << m.expected << "\n";
    o << "  shape_mismatch: " << cat.shape_mismatch.size() << "\n";
    for (const auto& m : cat.shape_mismatch) {
        o << "    BAD SHAPE " << m.name << " expected " << m.expected << ", got " << m.actual << "\n";
    }
    o << "  unexpected: " << cat.unexpected.size() << "\n";
    for (const auto& m : cat.unexpected) o << "    UNEXPECTED " << m.name << " " << m.actual << "\n";

    o << "\n== per-token decode traffic (B=1) ==\n";
    o << "  dense+control+norm: " << gib(est.dense_bytes) << "\n";
    o << "  routed experts (top-" << spec.n_experts_used << " x " << spec.n_layers << "): " << gib(est.expert_bytes) << "\n";
    o << "  head: " << gib(est.head_bytes) << "\n";
    o << "  GDN state (read+write): " << gib(est.gdn_state_bytes) << "\n";
    o << "  TOTAL per decode token: " << gib(est.total_decode_bytes) << "\n";

    o << "\n== KV cache at ctx=" << num(ctx) << " (" << in.kv_type << ") ==\n";
    o << "  QSA K+V (" << spec.n_qsa_layers() << " layers): " << gib(est.kv_bytes) << "\n";
    o << "  indexer raw k (open block only): " << gib(est.idx_raw_bytes) << "\n";
    o << "  indexer block keys: " << gib(est.idx_block_bytes) << "\n";
    o << "  TOTAL KV + indexer: " << gib(est.kv_total_bytes) << "\n";

    o << "\n== v0 placement estimate (" << in.vram_gib << " GiB VRAM, "
      << in.ram_gib << " GiB RAM, " << in.reserve_gib << " GiB reserve) ==\n";
    o << "  tier G (dense+control+norm+head): " << gib(est.tier_g_bytes) << " -> GPU\n";
    o << "  routed experts total: " << gib(est.expert_total_bytes)
      << " (" << est.experts_total << " experts)\n";
    o << "  experts in VRAM: " << est.experts_fit << " / " << est.experts_total
      << " (" << std::fixed << std::setprecision(1) << (est.expert_resident_frac * 100.0)
      << "%, " << gib(est.expert_in_vram) << ")\n";
    o << "  RAM needed (token_embd + cold experts): " << gib(est.ram_needed_bytes) << "\n";
    o << "  n-gram table: "
      << (est.ngram_on_nvme ? (std::string(gib(cls(cat, TensorClass::NgramTable).bytes)) + " -> NVMe/page cache")
                            : std::string("absent"))
      << "\n";
    if (est.experts_spill_to_nvme) {
        o << "  WARNING: experts do not fit in RAM either; the tail would spill to NVMe\n";
    }
    return o.str();
}

void write_json_spec_and_file(std::ostringstream& o, const ModelSpec& spec,
                              const GgufFile* f, const WeightSource* ws,
                              const Catalog& cat) {
    o << "  \"spec\": {\n";
    o << "    \"hidden\": " << spec.hidden << ", \"layers\": " << spec.n_layers
      << ", \"gdn_layers\": " << spec.n_gdn_layers() << ", \"qsa_layers\": " << spec.n_qsa_layers()
      << ", \"vocab\": " << spec.vocab << ", \"ctx_train\": " << spec.ctx_train << ",\n";
    o << "    \"qsa\": {\"heads\": " << spec.qsa_heads << ", \"kv_heads\": " << spec.qsa_kv_heads
      << ", \"head_dim\": " << spec.qsa_head_dim << ", \"q_gate_dim\": " << spec.qsa_q_dim
      << ", \"indexer_heads\": " << spec.indexer_heads << ", \"indexer_dim\": " << spec.indexer_dim
      << ", \"indexer_top_k\": " << spec.indexer_top_k << "},\n";
    o << "    \"moe\": {\"n_experts\": " << spec.n_experts << ", \"top_k\": " << spec.n_experts_used
      << ", \"f_expert\": " << spec.f_expert << ", \"f_shared\": " << spec.f_shared << "},\n";
    o << "    \"hc\": {\"streams\": " << spec.hc_streams << ", \"low_rank\": " << spec.hc_low_rank
      << ", \"dim\": " << spec.hc_dim << "}\n";
    o << "  },\n";
    if (f) {
        o << "  \"file\": {\"gguf_version\": " << f->version() << ", \"alignment\": " << f->alignment()
          << ", \"split_count\": " << f->split_count() << ", \"tensor_count\": " << f->tensors().size()
          << ", \"total_tensor_bytes\": " << f->tensor_bytes_total() << ", \"shards\": [";
        for (size_t i = 0; i < f->shard_paths().size(); ++i) {
            o << (i ? "," : "") << "\"" << jesc(f->shard_paths()[i]) << "\"";
        }
        o << "]},\n";
    } else if (ws) {
        o << "  \"file\": {\"container\": \"fitq\", \"path\": \"" << jesc(ws->path())
          << "\", \"tensor_count\": " << ws->tensors().size()
          << ", \"total_tensor_bytes\": " << cat.total_bytes << "},\n";
    }
}

} // namespace

std::string render_report(const ModelSpec& spec, const Catalog& cat, const WeightSource& ws,
                          const PlacementEstimate& est, const PlacementInput& in) {
    if (const GgufFile* g = ws.as_gguf()) {
        return render_report(spec, cat, *g, est, in);
    }
    std::ostringstream o;
    o << "== model spec ==\n" << model_spec_summary(spec) << "\n";
    o << "\n== file ==\n";
    o << "container: fitq v1 (" << ws.path() << ")\n";
    o << "tensors: " << ws.tensors().size() << "\n";
    o << "total tensor bytes: " << gib(cat.total_bytes) << "\n";
    o << render_tail_text(spec, cat, est, in);
    return o.str();
}

std::string render_report_json(const ModelSpec& spec, const Catalog& cat, const WeightSource& ws,
                               const PlacementEstimate& est, const PlacementInput& in) {
    if (const GgufFile* g = ws.as_gguf()) {
        return render_report_json(spec, cat, *g, est, in);
    }
    const uint64_t ctx = in.ctx != 0 ? in.ctx : spec.ctx_train;
    std::ostringstream o;
    o << "{\n";
    write_json_spec_and_file(o, spec, nullptr, &ws, cat);

    o << "  \"classes\": {";
    bool first = true;
    for (int c = 0; c <= int(TensorClass::Unknown); ++c) {
        const auto& st = cls(cat, TensorClass(c));
        if (st.count == 0) continue;
        o << (first ? "" : ",") << "\n    \"" << tensor_class_name(TensorClass(c)) << "\": {\"count\": "
          << st.count << ", \"bytes\": " << st.bytes << "}";
        first = false;
    }
    o << (first ? "},\n" : "\n  },\n");

    o << "  \"quant_hist\": [";
    for (size_t i = 0; i < cat.quant_hist.size(); ++i) {
        const auto& q = cat.quant_hist[i];
        const char* tname = q.type_name.empty() ? ggml_type_name(q.type) : q.type_name.c_str();
        o << (i ? "," : "") << "\n    {\"type\": \"" << jesc(tname) << "\", \"count\": "
          << q.count << ", \"bytes\": " << q.bytes << "}";
    }
    o << (cat.quant_hist.empty() ? "],\n" : "\n  ],\n");

    o << "  \"catalog\": {\"matched\": " << cat.matched << ", \"ok\": "
      << (cat.ok() ? "true" : "false") << "},\n";
    o << "  \"placement\": {\"tier_g\": " << est.tier_g_bytes
      << ", \"expert_total\": " << est.expert_total_bytes
      << ", \"expert_in_vram\": " << est.expert_in_vram
      << ", \"experts_fit\": " << est.experts_fit
      << ", \"experts_total\": " << est.experts_total
      << ", \"ram_needed\": " << est.ram_needed_bytes
      << ", \"total_decode_bytes\": " << est.total_decode_bytes
      << ", \"kv_total_bytes\": " << est.kv_total_bytes
      << ", \"experts_spill_to_nvme\": " << (est.experts_spill_to_nvme ? "true" : "false") << "},\n";
    o << "  \"inputs\": {\"vram_gib\": " << in.vram_gib << ", \"ram_gib\": " << in.ram_gib
      << ", \"ctx\": " << ctx << ", \"reserve_gib\": " << in.reserve_gib << "}\n";
    o << "}\n";
    return o.str();
}

} // namespace ember
