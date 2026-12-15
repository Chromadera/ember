// ember — format-agnostic read-only weight container (docs/FITQ_PLAN.md §1.1).
//
// ModelSpec, TensorCatalog, the loaders, ExpertCache, NgramRowGather, the tokenizer and
// chat detection consume a WeightSource, so GGUF and FITQ v1.0 files are both served
// with zero repacking. Two implementations:
//   * GgufWeightSource (src/core/gguf_weight_source.cpp): owns a GgufFile, 1:1 mapping.
//   * FitqWeightSource (include/ember/fitq.h, src/core/fitq.cpp): FITQ container with
//     FITQ record names translated to Ember's canonical (GGUF-style) names.
//
// Canonical names that exist only for FITQ:
//   blk.<l>.exp.<e>.gate_up / blk.<l>.exp.<e>.down   per-expert routed records (§8.2)
//   blk.<l>.indexer.qk_proj.weight                   fused indexer [q | k] projection
//   per_layer_token_embd.shard_<i>.weight            n-gram table shards (Annex A.1)
//   blk.<l>.ple_hash.{layer_multipliers,head_offsets,head_vocab_sizes}   table_const I64
// Every other FITQ record keeps its own name.
#pragma once

#include "ember/chat.h"
#include "ember/gguf.h"
#include "ember/model_spec.h"
#include "ember/quant.h"
#include "ember/tokenizer.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ember {

enum class ContainerKind : uint8_t { Gguf, Fitq };

// Unified codec id. 0..43 are exactly GgmlType (static_cast both ways); 64.. are FITQ.
// Kept here (not in quant.h) so the GGUF switch tables stay untouched.
enum class WeightCodec : uint8_t {
    F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9,
    Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_K = 15,
    IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ4_NL = 20, IQ3_S = 21, IQ2_S = 22,
    IQ4_XS = 23, I8 = 24, I16 = 25, I32 = 26, I64 = 27, F64 = 28, IQ1_M = 29, BF16 = 30,
    TQ1_0 = 34, TQ2_0 = 35, MXFP4 = 39, NVFP4 = 40, Q1_0 = 41, Q2_0 = 42, F8_E4M3 = 43,

    // FITQ v1.0 packed codes (§6): value = 64 + FitqCode
    FitqT2 = 64,    // SyAv,      L=32, kS=8,  W=16, c256=32347
    FitqT2p5 = 65,  // SyAv,      L=32, kS=10, W=20, c256=32347
    FitqT3 = 66,    // SyAv,      L=32, kS=12, W=24, c256=32347
    FitqT3p5 = 67,  // split Q2,  L=24, kS=14 (6+8),  W=28 (12+16), c256=5376
    FitqT4 = 68,    // split Q3,  L=32, kS=16 (8+8),  W=32 (16+16), c256=7296
    FitqT5 = 69,    // split Q3,  L=32, kS=20 (8+12), W=40 (16+24), c256=29312
    FitqT6 = 70,    // split Q3,  L=32, kS=24 (8+16), W=48 (16+32), c256=28800
    FitqPlain8 = 71,    // u8 [N,K] rotated, q = u - 128, s_row fp16
    FitqInt8Row = 72,   // lookup table u8 [R,d], q = u - 128, scale fp16, unrotated
    FitqPackedRow = 73, // lookup table rows in a FITQ code (sub-codec in WeightView::row_code)
    FitqSigns = 74,     // a sign vector record (bits)
    Unknown = 255,
};

constexpr bool is_ggml_codec(WeightCodec c) { return uint8_t(c) < 64u; }
constexpr bool is_fitq_codec(WeightCodec c) { return uint8_t(c) >= 64u && uint8_t(c) < 255u; }
constexpr bool is_fitq_packed(WeightCodec c) { return uint8_t(c) >= 64u && uint8_t(c) <= 70u; }
constexpr WeightCodec codec_from_ggml(GgmlType t) { return static_cast<WeightCodec>(uint8_t(t)); }
const char* weight_codec_name(WeightCodec c);

// Format-agnostic tensor descriptor (canonical Ember tensor names).
struct TensorDesc {
    std::string name;                         // canonical name (e.g. "blk.0.attn_q.weight")
    std::string source_name;                  // name inside the container (FITQ record name)
    uint32_t    n_dims = 0;
    uint64_t    ne[GGML_MAX_DIMS] = {1, 1, 1, 1}; // GGML order: ne[0] = K (innermost), ne[1] = N
    WeightCodec codec = WeightCodec::F32;
    uint64_t    nbytes = 0;                   // primary payload bytes (streams / u8 / data / bits)
    uint64_t    aux_bytes = 0;                // FITQ s_row/scale + out_signs bytes (0 for GGUF)
    uint32_t    file_index = 0;
    std::string role;                         // FITQ role ("" for GGUF)
    int32_t     layer = -1;                   // FITQ record layer (-1 when none / GGUF)
};

// Zero-copy mmap view (all FITQ-specific fields at defaults for GGUF).
struct WeightView {
    WeightCodec    codec = WeightCodec::F32;
    uint64_t       ne[GGML_MAX_DIMS] = {1, 1, 1, 1};
    const uint8_t* data = nullptr;           // GGUF blocks | FITQ streams / u8 / exact data / bits
    uint64_t       nbytes = 0;
    const char*    file_path = nullptr;      // absolute file path (O_DIRECT readers)
    uint64_t       file_offset = 0;          // absolute byte offset of `data` in file_path

    // FITQ parts
    const uint16_t* s_row = nullptr;         // fp16 [N] row scales (packed/plain8) or table scale [R]
    uint64_t        s_row_file_offset = 0;
    const uint32_t* out_signs = nullptr;     // [ceil(N/32)] iff rot_out > 1
    const uint32_t* in_signs = nullptr;      // resolved sign_in record iff rot_in > 1
    std::string     sign_in_name;            // shared input-group key
    float           unit = 1.0f;             // packed / packedrow unit (exact fp32)
    uint16_t        rot_in = 1;              // power of 2 in [1..4096]
    uint16_t        rot_out = 1;             // power of 2 in [1..128]
    WeightCodec     row_code = WeightCodec::Unknown; // packedrow sub-codec (FitqT2..FitqT6)
    uint32_t        row_stride_words = 0;    // packedrow S
    std::string     exact_dtype;             // FITQ exact dtype ("F32", "BF16", "I64", ...)
};

class WeightSource {
public:
    virtual ~WeightSource() = default;
    virtual ContainerKind kind() const = 0;
    virtual const std::string& path() const = 0;     // file (or folder) path as opened
    virtual std::string model_dir() const = 0;       // directory holding the weights + sidecars

    // Container-level semantic flags:
    //   GGUF: false / false / false      FITQ: true / true / true
    virtual bool norm_needs_plus_one() const = 0;    // HF zero-centred gammas (+1 at load)
    virtual bool gdn_v_grouped() const = 0;          // GDN V heads in HF grouped order
    virtual bool ssm_a_is_alog() const = 0;          // ssm_a stored as A_log (-exp at load)

    virtual ModelSpec build_model_spec() const = 0;
    virtual const std::vector<TensorDesc>& tensors() const = 0;
    virtual const TensorDesc* find_tensor(const std::string& canonical_name) const = 0;
    // Throws (naming the tensor) when absent.
    virtual WeightView tensor_view(const std::string& canonical_name) const = 0;

    // FITQ input-group sign lookup by record name (nullptr for GGUF / unknown name).
    virtual const uint32_t* find_signs(const std::string& sign_name, uint32_t* out_n = nullptr,
                                       uint16_t* out_block = nullptr) const = 0;

    // n-gram table views: 1 entry for GGUF (per_layer_token_embd.weight), the shards in
    // index order for FITQ; empty when the model has no table.
    virtual std::vector<WeightView> ngram_table_shards() const = 0;

    virtual Tokenizer load_tokenizer() const = 0;
    virtual ChatTemplate detect_chat_template() const = 0;

    // Stable 64-bit identity (GGUF: weight_cache_identity() over tensor descriptors plus
    // sampled payload bytes; FITQ: first 8 bytes of meta.weights_sha256, big-endian).
    virtual uint64_t weights_fingerprint() const = 0;

    virtual const GgufFile* as_gguf() const { return nullptr; }
};

// One sampled payload range for one tensor (aligned with the descriptor vector by index;
// an empty sample folds no payload bytes).
struct TensorSample {
    const uint8_t* data = nullptr;
    uint64_t       bytes = 0;
};

// Cache-identity hash over tensor descriptors (name, codec, dims, sizes, shard) plus the
// aligned sampled payload bytes: two same-architecture weight sets whose sampled content
// differs (e.g. a fine-tune swapped in place) produce different identities, while identical
// descriptors + samples always match. Cheap by design — sampling is the caller's choice
// (GGUF: head/middle/tail of every tensor), never a full-file hash.
uint64_t weight_cache_identity(const std::vector<TensorDesc>& tensors,
                               const std::vector<TensorSample>& samples);

// Factory: a directory (exactly one *.fitq inside), a file with magic "FITQ", or a GGUF
// file (magic "GGUF"). Throws std::runtime_error naming the problem.
std::unique_ptr<WeightSource> open_weight_source(const std::string& path,
                                                 bool verify_payload_sha256 = false);

// GGUF adapter (src/core/gguf_weight_source.cpp).
std::unique_ptr<WeightSource> open_gguf_weight_source(const std::string& path);

} // namespace ember
