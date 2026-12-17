// ember — Qwen4-Exp / Qwen3-VL Vision Encoder (mmproj GGUF loader + HIP ViT forward).
#pragma once

#include "ember/gguf.h"
#include "ember/model_spec.h"
#include "ember/runtime.h"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ember {

struct VisionSpec {
    std::string projector_type;           // expected "qwen3vl_merger"
    uint32_t    depth = 0;                // ViT blocks (27)
    uint32_t    hidden_size = 0;          // ViT hidden dim (1152)
    uint32_t    intermediate_size = 0;    // ViT MLP dim (4304)
    uint32_t    num_heads = 0;            // ViT attention heads (16)
    uint32_t    head_dim = 0;             // hidden_size / num_heads (72)
    uint32_t    patch_size = 16;          // spatial patch size (16)
    uint32_t    temporal_patch_size = 2;  // temporal patch size (2)
    uint32_t    spatial_merge_size = 2;   // spatial merge factor (2)
    uint32_t    projection_dim = 0;       // LLM hidden size (2560 Flash, 2048 35B)
    uint32_t    num_pos_embed = 0;        // learned pos table rows (2304 = 48*48)
    uint32_t    num_grid_per_side = 0;    // sqrt(num_pos_embed) (48)
    float       ln_eps = 1e-6f;           // LayerNorm epsilon
    float       rope_theta = 10000.0f;    // 2D axial vision RoPE base
    bool        mlp_gelu_tanh = true;     // gelu_pytorch_tanh in ViT MLP (exact GELU in merger)
    std::array<float, 3> image_mean = {0.5f, 0.5f, 0.5f};
    std::array<float, 3> image_std = {0.5f, 0.5f, 0.5f};
    uint64_t    default_min_pixels = 65536ull;        // 64 * 32 * 32
    uint64_t    default_max_pixels = 16777216ull;     // 4096 * 64 * 64 -> capped to sensible default
};

// Raw RGB24 image in row-major [height][width][3] order.
struct RawImage {
    uint32_t             width = 0;
    uint32_t             height = 0;
    std::vector<uint8_t> rgb; // size == width * height * 3
};

// Load/decode PNG/JPEG/BMP/TGA/PNM/GIF (stb_image) or WebP (libwebp, when the
// build has it — see EMBER_WEBP) into RGB24. Headers over `max_pixels`
// (0 = built-in default) are rejected before the decode allocation.
RawImage load_image_file(const std::string& path, uint64_t max_pixels = 0);
RawImage load_image_memory(const uint8_t* data, size_t len, uint64_t max_pixels = 0);

// Preprocessed image patches ready for ViT Conv3d patch embedding.
struct PreprocessedImage {
    uint32_t grid_t = 1;
    uint32_t grid_h = 0; // patch rows (multiple of spatial_merge_size)
    uint32_t grid_w = 0; // patch cols (multiple of spatial_merge_size)
    // Layout: [grid_t * grid_h * grid_w][3 * patch_size * patch_size] fp32
    // Ordered in spatial-merge-block order (block_row, block_col, in_row, in_col),
    // and within each patch in (C, H, W) order matching GGUF v.patch_embd.weight.
    std::vector<float> patches;

    uint32_t n_patches() const { return grid_t * grid_h * grid_w; }
};

// Qwen smart-resize (multiple of patch_size * spatial_merge_size) + bicubic resize
// + mean/std normalize + spatial-merge-block patch packing.
// Passing min_pixels == 0 / max_pixels == 0 uses defaults (64*32*32 .. 1024*32*32).
PreprocessedImage preprocess_image(const RawImage& img, const VisionSpec& spec,
                                   uint64_t min_pixels = 0, uint64_t max_pixels = 0);

// Output of VisionEncoder for a single image.
struct EncodedImage {
    uint32_t           grid_t = 1;
    uint32_t           grid_h = 0;
    uint32_t           grid_w = 0;
    uint32_t           spatial_merge = 2;
    uint32_t           out_dim = 0;
    std::vector<float> embeds; // [n_tokens()][out_dim] fp32 on host

    uint32_t n_tokens() const {
        return grid_t * (grid_h / spatial_merge) * (grid_w / spatial_merge);
    }
};

// Parse VisionSpec from an mmproj GGUF file (throws on missing/unsupported keys).
VisionSpec build_vision_spec(const GgufFile& gguf);

// Optional VRAM lender hooks for elastic (on-demand) VisionEncoder residency:
// when VRAM is tight, VisionEncoder borrows temporary headroom from ExpertCache
// only for the duration of encode_batch() and returns it immediately afterwards.
struct VisionVramLender {
    std::function<uint64_t(uint64_t need_bytes)> borrow;
    std::function<void()>                        restore;
};

class VisionEncoder {
public:
    // Open a vision encoder from either a standalone mmproj GGUF (BF16/F16/Q8_0/F8_E4M3/etc.)
    // or a FITQ (.fitq / dir) model container carrying embedded model.visual.* tensors.
    static std::unique_ptr<VisionEncoder> open(const std::string& mmproj_or_fitq_path,
                                               rt::Device& dev,
                                               rt::StreamHandle stream);

    // Open in elastic (on-demand) mode: validates VisionSpec at startup with 0 bytes
    // parked in VRAM; uploads ViT weights only during encode_batch() (borrowing VRAM
    // via `lender` if needed) and frees them before returning.
    static std::unique_ptr<VisionEncoder> open_elastic(const std::string& mmproj_or_fitq_path,
                                                       rt::Device& dev,
                                                       rt::StreamHandle stream,
                                                       VisionVramLender lender = {});

    // Open a CPU-only encoder: weights stay in host RAM and the whole ViT runs on a
    // persistent thread pool (AVX-512 / AVX2+FMA / scalar), so no VRAM is used at all.
    // n_threads == 0 picks the physical-core count (capped to 16). Slower than the
    // GPU path but leaves every byte of VRAM to the LLM.
    static std::unique_ptr<VisionEncoder> open_cpu(const std::string& mmproj_or_fitq_path,
                                                   uint32_t n_threads = 0);

    // Returns true if `path` is a FITQ file/directory containing embedded model.visual.*
    // tensors. When non-null, `est_vram_bytes` receives the estimated persistent VRAM footprint.
    static bool has_embedded_vision(const std::string& path, uint64_t* est_vram_bytes = nullptr);

    ~VisionEncoder();

    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    const VisionSpec& spec() const;
    uint64_t          vram_bytes() const;
    uint64_t          estimated_vram_bytes() const;
    bool              is_elastic() const;

    // CPU-only mode (open_cpu): host weight bytes, pool size, and the GEMM ISA tier
    // ("avx512" | "avx2" | "scalar"). host_bytes()/cpu_threads() are 0 for GPU encoders.
    bool              is_cpu() const;
    uint64_t          host_bytes() const;
    uint32_t          cpu_threads() const;
    const char*       cpu_isa() const;

    // Validate compatibility with an LLM ModelSpec (throws if projection_dim != hidden).
    void validate_for_model(const ModelSpec& model_spec) const;

    // Preprocess and encode a single RGB image on GPU.
    EncodedImage encode(const RawImage& img, uint64_t min_pixels = 0, uint64_t max_pixels = 0);

    // Encode a single already-preprocessed image on GPU.
    EncodedImage encode_patches(const PreprocessedImage& pre);

    // Encode multiple already-preprocessed images in one packed cu_seqlens GPU pass.
    std::vector<EncodedImage> encode_batch(const std::vector<PreprocessedImage>& batch);

private:
    struct Impl;
    explicit VisionEncoder(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace ember
