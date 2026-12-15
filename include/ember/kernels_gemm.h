// ember — prefill GEMM host API (P2a-1, DESIGN §5.2 / §6 Gate G0(c)).
//
//   y[M][N] = W[N][K] . x[M][K]
//
// Same operand conventions as ember/kernels_gemv.h: W is the RAW packed ggml
// block layout straight from the GGUF mmap / device copy (row-major [N][K],
// ne[0]=K innermost), x is fp32 (XKind::F32) or bf16 (XKind::BF16), y is fp32
// [M][N]. GgmlType support and SideScale semantics are shared with gemv().
//
// Path selection:
//   * M >= 16: LDS-tiled fused dequant -> f16 WMMA (or bf16 WMMA for BF16
//     weights), fp32 accumulators, fixed K order, zero workspace.
//     gfx11 uses the replicated 16x16x16 layout; gfx12 uses the
//     non-replicated layout (src/hip/wmma_traits.h). This is P0.8's Gate
//     G0(c) decision: f16-dequant WMMA beat iu8 MMQ by 1.30x/1.52x on the
//     native RX 7900 XTX.
//   * M < 16: delegated to kern::gemv (the exact fp32 small-M path).
//   * GgmlType::F32 uses a tiled scalar-fp32 kernel so F32 weights are not
//     rounded through f16.
//
// K must be a multiple of the type's block size and of 32. N may be any
// value >= 1. Determinism: every output element is accumulated over K in a
// fixed order with fp32 WMMA accumulators; no atomics, so the same input
// bits give the same output bits.
#pragma once

#include "ember/kernels_gemv.h"
#include "ember/quant.h"
#include "ember/runtime.h"

#include <cstddef>
#include <cstdint>

namespace ember::kern {

// True when gemm() implements the type (same Phase-1 set as gemv()).
bool gemm_supported(GgmlType t);

// Workspace requirement in bytes. The fused dequant->WMMA path keeps both
// operand tiles in LDS and needs no global scratch, so this is always 0
// (kept in the API so a later split-K or streamed-expert form can grow it
// without an ABI break).
size_t gemm_workspace_bytes(GgmlType type, uint32_t M, uint32_t N, uint32_t K, XKind xk);

// Throws std::runtime_error (naming the offence) on: unsupported type, zero
// dims, M > 8192, K not a multiple of the type's block size or of 32, a
// block_k side scale that is not a multiple of 32 / does not divide K, a 2-D
// side scale for a type other than F32/F16/BF16/F8_E4M3, or a HIP launch
// failure. workspace/workspace_bytes may be null/0 (they are ignored unless a
// future path advertises a requirement).
void gemm(rt::Device& d, rt::StreamHandle s, GgmlType type, const void* w, const SideScale& side,
          const void* x, XKind xk, void* y, uint32_t M, uint32_t N, uint32_t K,
          void* workspace = nullptr, size_t workspace_bytes = 0);

} // namespace ember::kern
