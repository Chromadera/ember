// ember — CPU-only Qwen4-Exp / Qwen3-VL Vision Transformer forward.
//
// Used by VisionEncoder::open_cpu(): the mmproj weights live in host RAM and the
// whole ViT (patch embed -> 27 blocks -> patch merger) runs on a small persistent
// thread pool with runtime-dispatched AVX-512 / AVX2+FMA / scalar GEMM kernels.
// No VRAM is touched, so the LLM keeps every byte of the GPU budget.
#pragma once

#include "ember/vision.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ember::vision_cpu {

// Row-major [N][K] host matrix (N output features, K input features — the GGUF
// ne[1] x ne[0] layout). F16/BF16 keep the source bits (half the RAM) and are
// expanded to fp32 tile-by-tile inside the GEMM; every other source type is
// dequantised to fp32 once at load.
struct HostMat {
    enum class Kind : uint8_t { F32 = 0, F16 = 1, BF16 = 2 };
    Kind                 kind = Kind::F32;
    uint32_t             N = 0;
    uint32_t             K = 0;
    std::vector<uint8_t> data; // N * K * (kind == F32 ? 4 : 2) bytes

    uint64_t bytes() const { return data.size(); }
    bool     empty() const { return data.empty(); }
};

struct Block {
    std::vector<float> ln1_w, ln1_b, ln2_w, ln2_b;
    HostMat            qkv_w;  // [3D][D]
    std::vector<float> qkv_b;  // [3D]
    HostMat            out_w;  // [D][D]
    std::vector<float> out_b;  // [D]
    HostMat            up_w;   // [F][D]
    std::vector<float> up_b;   // [F]
    HostMat            down_w; // [D][F]
    std::vector<float> down_b; // [D]
};

struct Weights {
    VisionSpec         spec;
    std::vector<float> patch_w; // [D][3*P*P] (temporal taps pre-summed)
    std::vector<float> patch_b; // [D]
    std::vector<float> pos_emb; // [num_pos_embed][D]
    std::vector<Block> blocks;  // [depth]
    std::vector<float> post_ln_w, post_ln_b;
    HostMat            mm0_w;   // [4D][4D]
    std::vector<float> mm0_b;
    HostMat            mm2_w;   // [proj][4D]
    std::vector<float> mm2_b;

    uint64_t bytes() const;
};

// Physical-core count (SMT siblings collapsed), capped to 16; falls back to
// hardware_concurrency when /proc/cpuinfo is unavailable.
uint32_t default_threads();

class CpuVit {
public:
    // n_threads == 0 -> default_threads().
    CpuVit(Weights weights, uint32_t n_threads);
    ~CpuVit();

    CpuVit(const CpuVit&) = delete;
    CpuVit& operator=(const CpuVit&) = delete;

    const VisionSpec& spec() const;
    uint32_t          n_threads() const;
    uint64_t          weight_bytes() const;
    const char*       isa_name() const;

    // Same contract as VisionEncoder::encode_batch (packed cu_seqlens semantics,
    // bidirectional attention per image, outputs in spatial-merge-block order).
    std::vector<EncodedImage> encode_batch(const std::vector<PreprocessedImage>& batch);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ember::vision_cpu
