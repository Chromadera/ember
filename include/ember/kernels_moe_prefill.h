// ember — grouped MoE prefill host API (P2a-1, DESIGN §5.2 / §6).
//
// One call runs one decoder layer's routed + shared MoE for a prefill window
// of T tokens (1 <= T <= 8192). The slot table is the SAME MoESlot[E + 1]
// indirection table as moe_block() (entry e = routed expert e, entry E =
// shared expert), so the Phase-4 placement planner feeds both paths
// unchanged.
//
// Routed experts:
//   * a GPU counting sort groups the T*k (token, k) slots into contiguous
//     per-expert lists (ascending expert id);
//   * experts with >= 16 routed tokens run the grouped WMMA GEMM: tiles are
//     (expert m-tile, N-tile) and never mix experts; gate|up are two GEMMs,
//     then SiLU(gate)*up, then the down GEMM, scaled by the routing weight;
//   * experts with 1..15 tokens run the register-resident small-M kernels
//     shared with moe_block (kern::detail::moe_gate_up_type / moe_down_type);
//   * the reduce adds each token's k contributions in ASCENDING expert index
//     order (fixed order, no float atomics) and then the shared expert
//     sigmoid(w_sg . x) * SwiGLU_shared(x).
//
// The shared expert runs through gemm() (bf16 x for M < 16 via gemv).
//
// Determinism: the counting sort uses integer atomics only for slot counts
// (values, not float sums); every per-slot output is computed over K in a
// fixed order and the final reduce order is fixed, so identical inputs give
// identical bits.
//
// Workspace: one device buffer sized by moe_prefill_workspace_bytes().
// Throws std::runtime_error on shape/pointer/type offences.
#pragma once

#include "ember/kernels_gemm.h"
#include "ember/kernels_moe.h"
#include "ember/quant.h"
#include "ember/runtime.h"

#include <cstddef>
#include <cstdint>

namespace ember::kern {

// Device scratch for one prefill MoE call (see the .hip for the layout).
// Covers the sort arrays, the per-(token,k) gu/yslot buffers, the shared
// expert activations and the big-expert work descriptors.
size_t moe_prefill_workspace_bytes(uint32_t T, uint32_t E, uint32_t k, uint32_t H, uint32_t F);

// `slots` is a DEVICE pointer to MoESlot[E + 1]; ids/weights are DEVICE
// int32/float32 buffers [T][k]; x [T][H] fp32; y [T][H] fp32; w_sg_bf16 [H]
// bf16; workspace is raw device memory of at least
// moe_prefill_workspace_bytes(T, E, k, H, F) bytes.
void moe_prefill(rt::Device& d, rt::StreamHandle s, GgmlType expert_type, GgmlType shared_type,
                 const void* slots, const void* ids, const void* weights, const void* x,
                 const void* w_sg_bf16, void* y, void* workspace, size_t workspace_bytes,
                 uint32_t T, uint32_t E, uint32_t k, uint32_t H, uint32_t F);

void moe_prefill_split(rt::Device& d, rt::StreamHandle s, GgmlType expert_gu_type,
                       GgmlType expert_down_type, GgmlType shared_gu_type,
                       GgmlType shared_down_type, const void* slots, const void* ids,
                       const void* weights, const void* x, const void* w_sg_bf16, void* y,
                       void* workspace, size_t workspace_bytes, uint32_t T, uint32_t E, uint32_t k,
                       uint32_t H, uint32_t F, uint32_t expert_side_bk = 0);

// Phase 4 hybrid prefill overload: skips routed experts whose MoESlot::gate == nullptr,
// optionally omits the shared expert (`run_shared = false`), and optionally accumulates
// into `y` (`accum_y = true`) for double-buffered cold-expert streaming waves.
void moe_prefill_split_ex(rt::Device& d, rt::StreamHandle s, GgmlType expert_gu_type,
                          GgmlType expert_down_type, GgmlType shared_gu_type,
                          GgmlType shared_down_type, const void* slots, const void* ids,
                          const void* weights, const void* x, const void* w_sg_bf16, void* y,
                          void* workspace, size_t workspace_bytes, uint32_t T, uint32_t E,
                          uint32_t k, uint32_t H, uint32_t F, bool run_shared, bool accum_y,
                          uint32_t expert_side_bk = 0);

} // namespace ember::kern
