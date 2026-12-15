// ember — 2-bit Walsh-Hadamard screened LM head for exact top-K logits at ~4x lower bandwidth.
//
// Builds a compact 2-bit Lloyd-Max rotated copy of lm_head (~123 MiB for V=248320, H=2048)
// plus per-row least-squares scale `alpha` and residual L2 norm `rest`.
// At decode/verify time (100% hipGraph-capturable, zero host sync):
//   1. Rotate & int8-quantize the M FP32 input rows x[M][H].
//   2. Score all V rows using sdot4 on the 2-bit codes -> coarse logits[M][V].
//   3. Build a 512-bin histogram per token to locate the top-K threshold `cut`.
//   4. Select every row with coarse[v] + 8*sigma[v] >= cut into a compact worklist
//      and clear non-selected entries to -1e30f.
//   5. Evaluate ONLY the ~150-300 candidate rows per token using the exact original
//      LM head weights (GGUF or FITQ Int8Row) and verify >= top_k rows exceed the
//      provable pruned-row upper bound `need`.
//   6. Write an ok flag (1=verified exact, 0=fallback needed) to mapped host memory
//      checked at the normal step boundary with zero extra GPU syncs.
#pragma once

#include "ember/gguf.h"
#include "ember/kernels_fitq.h"
#include "ember/kernels_gemv.h"
#include "ember/runtime.h"

#include <cstdint>

namespace ember::kern {

struct HeadScreenConfig {
    uint32_t V = 0;           // vocab rows
    uint32_t H = 0;           // hidden dim (multiple of 256, <= 4096)
    uint32_t wht_block = 0;   // WHT size: H if power-of-2, else 256
    uint32_t top_k = 24;      // guaranteed exact top-K rows
    bool     is_fitq = false;
    GgmlType gguf_type = GgmlType::F32;
    const void* weight_ptr = nullptr;
    SideScale   side{};
    FitqMat     fitq{};
};

// Device & mapped-host state owned by Engine::Impl.
struct HeadScreenState {
    HeadScreenConfig cfg{};
    bool             enabled = false;
    uint64_t         vram_bytes = 0;
    float            rest_mean = 0.0f;

    rt::DeviceBuffer code_buf;   // [V, H/4] uint8 (packed 2-bit codes in dot4 layout)
    rt::DeviceBuffer alpha_buf;  // [V] float
    rt::DeviceBuffer rest_buf;   // [V] float
    rt::DeviceBuffer work_buf;   // device scratch (rotated x, histograms, candidate list)
    rt::HostBuffer   status_buf; // mapped host+device status [2] uint32: [0]=ok (1/0), [1]=count
    uint32_t*        d_status = nullptr;
    uint32_t*        h_status = nullptr;

    void release(rt::Device* dev) {
        if (dev) {
            if (code_buf.dev) dev->free(code_buf);
            if (alpha_buf.dev) dev->free(alpha_buf);
            if (rest_buf.dev) dev->free(rest_buf);
            if (work_buf.dev) dev->free(work_buf);
            if (status_buf.host) dev->free_host(status_buf);
        }
        d_status = nullptr;
        h_status = nullptr;
        vram_bytes = 0;
        rest_mean = 0.0f;
        enabled = false;
    }

    // Call ONLY after dev->sync_stream(stream) has completed!
    bool last_step_ok() const {
        if (!h_status) return false;
        return __atomic_load_n(&h_status[0], __ATOMIC_ACQUIRE) != 0u;
    }
    uint32_t last_step_candidates() const {
        if (!h_status) return 0u;
        return __atomic_load_n(&h_status[1], __ATOMIC_RELAXED);
    }
};

// Returns true if 2-bit head screening is supported and bandwidth-profitable for this LM head.
// For FITQ plain8 weights with rot_in > 1, the caller must pass the FITQ input-rotated FP32
// activations (H_{rot_in}(x * dev_in_signs)) to head_screen_run().
bool head_screen_supported_gguf(GgmlType type, uint32_t V, uint32_t H, const SideScale& side);
bool head_screen_supported_fitq(const FitqMat& mat, uint32_t V, uint32_t H,
                                uint32_t rot_in = 1u, const uint32_t* dev_in_signs = nullptr);

// Estimated persistent VRAM footprint (bytes) of the 2-bit screen buffers.
uint64_t head_screen_vram_bytes(uint32_t V, uint32_t H);

// Build the 2-bit screen tables on GPU once at model load. Throws on error.
void head_screen_build(rt::Device& dev, rt::StreamHandle s, const HeadScreenConfig& cfg,
                       HeadScreenState& out);

// Execute screened LM head for M FP32 input rows x[M][H] -> logits[M][V] (hipGraph-capturable).
// Top `top_k` logits per row are exact; pruned entries are set to -1e30f.
// Sets h_status[0] = 1 if every row is provably verified exact, else 0 (caller runs fallback).
void head_screen_run(rt::Device& dev, rt::StreamHandle s, const HeadScreenState& st,
                     const float* x, float* logits, uint32_t M, uint32_t top_k_req = 0u);

} // namespace ember::kern
