// ember-inspect — GGUF inspection, classification and v0 placement estimate
// for qwen4exp models (P0.2).
//
//   ember-inspect <first-shard.gguf> [--vram-gib X] [--ram-gib Y] [--ctx N] [--json]
//
// CPU-only: it mmaps the shards and never touches the GPU. It reads headers
// and (for nothing but the PLE row count) small prefixes; the 50+ GB of
// tensor data is never paged in.
#pragma once

#include "ember/tensor_catalog.h"

#include <cstdint>

namespace ember {

struct PlacementInput {
    double vram_gib = 24;  // --vram-gib
    double ram_gib = 64;   // --ram-gib
    uint64_t ctx = 0;      // --ctx (0 = spec context)
    double reserve_gib = 1.5; // WSL/WDDM reserve (DESIGN.md §4.2)
    // --kv-type bf16|q8|q4: bytes per K/V element incl. block scales (DESIGN.md §4.3)
    const char* kv_type = "nvfp4";             // engine default (KvType::NVFP4)
    double kv_bytes_per_elem = 36.0 / 64.0;    // 0.5625 B/elem, NVFP4 super-block
};

struct PlacementEstimate {
    // per-token decode byte traffic (B=1), computed from the catalog
    uint64_t dense_bytes = 0;     // dense_gpu + control + norm_small, all layers
    uint64_t expert_bytes = 0;    // top-k experts actually read per token
    uint64_t head_bytes = 0;      // head class (lm_head + final HC)
    uint64_t gdn_state_bytes = 0;  // fp32 recurrent state read+write per token
    uint64_t total_decode_bytes = 0;

    // KV cache at ctx (bf16), DESIGN.md §4.3 conventions
    uint64_t kv_bytes = 0;        // QSA k+v cache
    uint64_t idx_raw_bytes = 0;   // indexer raw keys
    uint64_t idx_block_bytes = 0; // indexer block keys (256 B per 4-token block per layer)
    uint64_t kv_total_bytes = 0;

    // v0 tier plan
    uint64_t tier_g_bytes = 0;       // dense+control+norm+head weights resident in VRAM
    uint64_t expert_total_bytes = 0; // all routed experts
    uint64_t expert_in_vram = 0;     // bytes that fit after tier G + KV + reserve
    uint64_t expert_per_slot = 0;    // largest single (gate+up+down) expert
    uint64_t experts_fit = 0;        // whole experts that fit in the VRAM budget
    uint64_t experts_total = 0;      // n_experts * n_layers
    double expert_resident_frac = 0;  // in-vram / total
    uint64_t ram_needed_bytes = 0;   // token_embd + experts that do not fit VRAM
    bool ngram_on_nvme = true;
    bool experts_spill_to_nvme = false; // when even RAM cannot hold them
};

// Computes per-token decode bytes and the v0 placement from the spec and the
// catalog. No I/O; pure arithmetic on the class byte totals.
PlacementEstimate estimate_placement(const ModelSpec& spec, const Catalog& cat,
                                     const PlacementInput& in);

// Pretty-prints the whole report (non-JSON). Returns the printed text.
std::string render_report(const ModelSpec& spec, const Catalog& cat, const GgufFile& f,
                          const PlacementEstimate& est, const PlacementInput& in);
std::string render_report(const ModelSpec& spec, const Catalog& cat, const WeightSource& ws,
                          const PlacementEstimate& est, const PlacementInput& in);

// Same content as one JSON object.
std::string render_report_json(const ModelSpec& spec, const Catalog& cat, const GgufFile& f,
                               const PlacementEstimate& est, const PlacementInput& in);
std::string render_report_json(const ModelSpec& spec, const Catalog& cat, const WeightSource& ws,
                               const PlacementEstimate& est, const PlacementInput& in);

} // namespace ember
