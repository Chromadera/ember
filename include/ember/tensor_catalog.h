// ember — tensor catalog for qwen4exp (P0.2).
//
// Builds the expected tensor set from a ModelSpec (names and shapes exactly
// as llama.cpp's qwen4exp.cpp creates them; name templates from
// src/llama-arch.cpp LLM_TENSOR_INFOS), matches it against the GGUF, and
// classifies every tensor for the memory planner.
#pragma once

#include "ember/gguf.h"
#include "ember/model_spec.h"
#include "ember/weight_source.h"
#include "ember/quant.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace ember {

enum class TensorClass : uint8_t {
    DenseGpu,        // Tier G: read every token (projections, shared expert, conv, out proj)
    Expert,          // routed experts (Tier E cache / Tier R / Tier D)
    NgramTable,      // per_layer_token_embd — lives on NVMe / page cache
    TokenEmbd,       // token embedding table — Tier R (one row per token)
    Head,            // lm_head + final HC (output_hc_*): read every token at the head
    NormSmall,       // tiny norm/bias vectors (attn q/k norms, ssm_norm, ssm_a, ssm_dt.bias, indexer norms)
    Control,         // hc_*, ssm_alpha/beta, ple_* projections, routers (ffn_gate_inp*)
    Nvfp4ScaleSide,  // converter side tensors <name>.scale / <name>.input_scale (fp32)
    Unknown,         // present in the file but not part of the expected set (e.g. MTP)
};

const char* tensor_class_name(TensorClass c);

struct ClassStats {
    uint32_t count = 0;
    uint64_t bytes = 0;
};

struct MismatchEntry {
    std::string name;
    std::string expected; // "ne" rendering of the expectation
    std::string actual;
    std::string why;      // "missing" | "shape" | "unexpected"
};

struct QuantHistEntry {
    GgmlType type = GgmlType::F32;
    std::string type_name;
    uint32_t count = 0;
    uint64_t bytes = 0;
};

struct Catalog {
    // one entry per expected tensor that matched; one entry per file tensor
    std::vector<ClassStats> by_class;       // indexed by TensorClass
    uint32_t matched = 0;
    std::vector<MismatchEntry> missing;     // expected, not in the file
    std::vector<MismatchEntry> unexpected;  // in the file, not expected
    std::vector<MismatchEntry> shape_mismatch;
    std::vector<QuantHistEntry> quant_hist; // sorted by bytes desc
    uint64_t total_bytes = 0;               // sum over all file tensors

    bool ok() const { return missing.empty() && shape_mismatch.empty(); }
};

// The expected (name, ne, class) set for a spec. Exposed for tests.
struct ExpectedTensor {
    std::string name;
    uint64_t    ne[GGML_MAX_DIMS] = {1, 1, 1, 1};
    uint32_t    n_dims = 0;
    TensorClass cls = TensorClass::DenseGpu;
    bool required = true;      // output.weight is optional (tied embeddings)
    bool allow_flat = false;   // norm tensors may be stored flat [hc*H] instead of [H, hc]
};
std::vector<ExpectedTensor> expected_tensors(const ModelSpec& spec);

// Matches expected against the file and classifies everything found.
Catalog build_catalog(const ModelSpec& spec, const std::vector<GgufTensorInfo>& tensors);
Catalog build_catalog(const ModelSpec& spec, const std::vector<TensorDesc>& tensors);

// Role x type preflight, run before any Tier-G upload (and before expert
// placement) in the GGUF load path: DenseGpu/Expert tensors and the lm_head
// must use a GPU gemv/gemm-supported type (the 19-type set in
// kern::gemv_supported); Control/NormSmall/HC/router/PLE-conv tensors only
// need a CPU-dequantizable type (they are dequantized to F32/BF16 at load);
// TokenEmbd needs dequantizable, plus GPU-supported when tied as lm_head.
// NgramTable keeps its existing packed path and is not checked here, nor are
// non-GGML (FITQ) codecs. Throws one std::runtime_error listing ALL
// offenders (name, role, type). Absent tensors are skipped: the catalog /
// loader already report those.
void preflight_tensor_formats(const ModelSpec& spec, const std::vector<TensorDesc>& tensors);

} // namespace ember
