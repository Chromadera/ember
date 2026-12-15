// ember — quantised GEMV / small-M GEMM host API (P1b-B, item 1).
//
//   y[M][N] = W[N][K] . x[M][K]
//
// W is the RAW packed ggml block layout straight from the GGUF mmap / the
// device copy (the loader's identity repack): row-major [N][K] with ne[0]=K
// innermost, exactly the bytes a .gguf file holds. No host-side repacking.
//
// Types (DESIGN §3 Phase-1 set): F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K,
// IQ4_NL, IQ4_XS, NVFP4, F8_E4M3. NVFP4 applies the fp32 `.scale` side
// tensor (per-tensor or per-expert) through `side`; F8_E4M3 takes either a
// scalar side or 128x128-style block scales through the same struct.
//
// x is fp32 (XKind::F32) or bf16 (XKind::BF16); y is fp32 [M][N].
// Accumulation is fp32 with a fixed per-shape lane/block order and a
// butterfly wave reduction — deterministic: the same input bits give the
// same output bits (no atomics anywhere).
//
// Implementation note: this is the CORRECTNESS-FIRST generic form (decode
// whole blocks to registers, fp32 FMA, wave reduction). The fast forms
// (int8 v_dot4 / f16 v_dot2 / WMMA prefill) are P0.8's decision; the API is
// the stable seam they plug into: one host entry point, dispatch by type.
#pragma once

#include "ember/quant.h"
#include "ember/runtime.h"

#include <cstdint>

namespace ember::kern {

// Activation layout of x.
enum class XKind : uint8_t { F32, BF16 };

// Side-scale tensor (fp32, device memory):
//   NVFP4: the converter's `.scale` (per-tensor, or one scalar per expert —
//          pass &scale[e] with block_n = 1, or the whole [E] tensor with
//          block_n = rows_per_expert when calling on a merged [E*F][K]
//          view). Applied once per output element (it is a row-constant).
//   F8_E4M3: either a scalar (block_k = 0) or 2-D weight scales
//          (block_n x block_k elements, e.g. 128x128 as in Qwen's official
//          FP8 checkpoint; block_k must be a multiple of 32).
//   data == nullptr means scale 1.0 (still legal for NVFP4: the block
//   scales alone are meaningful).
struct SideScale {
    const void* data = nullptr;
    uint32_t    block_n = 1;   // rows per scalar (block_k == 0)
    uint32_t    block_k = 0;   // 0: per-row-block scalar; >0: 2-D blocks
};

// True when gemv() implements the type.
bool gemv_supported(GgmlType t);

// Throws std::runtime_error (naming the offence) on: unsupported type, zero
// dims, M > 64, K not a multiple of the type's block size (or of 32), a
// block_k that is not a multiple of 32, or a HIP launch failure.
void gemv(rt::Device& d, rt::StreamHandle s, GgmlType type,
          const void* w, const SideScale& side,
          const void* x, XKind xk, void* y,
          uint32_t M, uint32_t N, uint32_t K);

constexpr uint32_t kMaxGemvMulti = 5;

struct GemvMultiTarget {
    const void* w = nullptr;
    SideScale   side{};
    void*       y = nullptr;
    uint32_t    N = 0;
    uint32_t    y_row_stride = 0; // 0 => N
    uint32_t    y_col_off = 0;
};

// Grouped multi-output GEMV sharing one input x[M][K] and GgmlType across up to
// kMaxGemvMulti targets:
//   y_t[m][y_col_off_t + loc_n] = W_t[loc_n][K] . x[m][K]
// Capture-safe (by-value kernel arguments, zero device allocations), deterministic.
void gemv_multi(rt::Device& d, rt::StreamHandle s, GgmlType type,
                const GemvMultiTarget* targets, uint32_t n_targets,
                const void* x, XKind xk, uint32_t M, uint32_t K);

// Dual-dtype grouped multi-output GEMV sharing one input x[M][K]:
// runs group A (type_a, up to kMaxGemvMulti targets) and group B (type_b, up to
// kMaxGemvMulti targets) in ONE single kernel launch when one type is in
// {Q8_0, NVFP4} and the other is BF16; falls back to gemv_multi calls otherwise.
// Capture-safe (by-value kernel arguments, zero device allocations), bit-exact
// with separate gemv_multi calls.
void gemv_multi_dual(rt::Device& d, rt::StreamHandle s,
                     GgmlType type_a, const GemvMultiTarget* targets_a, uint32_t n_a,
                     GgmlType type_b, const GemvMultiTarget* targets_b, uint32_t n_b,
                     const void* x, XKind xk, uint32_t M, uint32_t K);

// Debug / parity helper: y[n][K] = dequant(W row n), fp32. Byte-comparable
// against ember::dequantize_row (the CPU oracle) — element order and value
// arithmetic are identical, so any difference is at most 1 ulp of fp32
// contraction. NOT a production path; it exists so decode bugs are caught
// bit-exactly instead of being smeared over by dot-product tolerances.
void dequant_rows(rt::Device& d, rt::StreamHandle s, GgmlType type,
                  const void* w, void* y, uint32_t N, uint32_t K);

} // namespace ember::kern
