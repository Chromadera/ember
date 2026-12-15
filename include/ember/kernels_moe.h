// ember — grouped-expert MoE block host API (P1b-B, item 2; DESIGN §2.1,
// §5.4 "batched decode").
//
// One call = one decoder layer's MoE for one decode step of M tokens
// (M <= 16; §5.4). Inputs are the ROUTING produced by P1a's router
// (ids [M][k] in selection order, weights [M][k] renormalised — order
// within a token does not matter here, the reduce re-sorts), the step's
// activations x [M][H] fp32, and the layer's SLOT TABLE:
//
//   MoESlot slots[E + 1]   (device memory)
//     entries 0..E-1: routed expert e's three packed weight matrices,
//                     exactly where the placement planner put them
//                     (identity = the merged [E][...] GGUF tensors);
//     entry E:        the shared expert (Tier-G, always resident).
//
// The union of the step's experts is computed on the device (plan kernel);
// per expert: gate|up GEMV over just that expert's (token, k) slots ->
// SiLU(gate)*up -> down GEMV, scaled by the routing weight into a
// per-(token, k) buffer; the reduce adds each token's k contributions in
// ASCENDING EXPERT INDEX order (HF's index_add_ order, ref/NOTES.md) and
// then the shared expert sigma(w_sg . x) * SwiGLU_shared(x). fp32
// everywhere, fixed orders, no atomics: deterministic bit-for-bit.
//
// The routed and shared tensors may have different quant types (ember-nv4:
// NVFP4 experts + Q8_0 shared). w_sg is bf16 (Control tier).
#pragma once

#include "ember/kernels_gemv.h"
#include "ember/quant.h"
#include "ember/runtime.h"

#include <cstdint>
#include <vector>

namespace ember::kern {

// One slot-table entry (device and host layout identical: plain pointers).
// gate/up: [F][H] rows (K = H); down: [H][F] rows (K = F). side_* point at
// the fp32 NVFP4 `.scale` / F8 scale data for THIS expert (may be null).
struct MoESlot {
    const uint8_t* gate;
    const uint8_t* up;
    const uint8_t* down;
    const float* side_gate;
    const float* side_up;
    const float* side_down;
};

// Host-side identity slot table for the all-resident case: entry e gets
// gate_base + e*F*H elements' packed bytes etc. Any pointer may be null
// (e.g. no side scales); the shared entry is built from the *_shexp args.
// The result is uploaded once per layer and stays on the device.
std::vector<MoESlot> moe_identity_slots_split(
    GgmlType expert_gu_type, GgmlType expert_down_type, uint32_t E, uint32_t F, uint32_t H,
    const void* gate_base, const void* up_base, const void* down_base, const float* side_gate,
    const float* side_up, const float* side_down, GgmlType shared_gu_type,
    GgmlType shared_down_type, const void* shared_gate, const void* shared_up,
    const void* shared_down, const float* shared_side_gate, const float* shared_side_up,
    const float* shared_side_down);

std::vector<MoESlot> moe_identity_slots(GgmlType expert_type, uint32_t E, uint32_t F, uint32_t H,
                                        const void* gate_base, const void* up_base,
                                        const void* down_base, const float* side_gate,
                                        const float* side_up, const float* side_down,
                                        GgmlType shared_type, const void* shared_gate,
                                        const void* shared_up, const void* shared_down,
                                        const float* shared_side_gate, const float* shared_side_up,
                                        const float* shared_side_down);

// Scratch layout for one step (one device buffer, engine-owned).
//   plan   : int32 u_ids[M*k+1] | u_off[M*k+2] | u_slots[M*k+M] | m_order[M*k]
//   mult   : fp32 [M*(k+1)]  (routing weights for slots 0..M*k-1, shared
//                             sigma gate for slots M*k..M*k+M-1)
//   gu     : fp32 [M*(k+1)][F]   SiLU(gate)*up per (token,k) slot
//   yslot  : fp32 [M*(k+1)][H]   down output * mult per slot
//   xq8    : Q8_1_Lds [M][H/32]       pre-quantised x for Q8_0/NVFP4 MoE
//   guq8   : Q8_1_Lds [M*(k+1)][F/32] pre-quantised gu for Q8_0/NVFP4 MoE
struct MoEScratchLayout {
    uint64_t plan_off, plan_bytes;
    uint64_t mult_off, mult_bytes;
    uint64_t gu_off, gu_bytes;
    uint64_t yslot_off, yslot_bytes;
    uint64_t xq8_off, xq8_bytes;
    uint64_t guq8_off, guq8_bytes;
    uint64_t total_bytes;
};
MoEScratchLayout moe_scratch_layout(uint32_t M, uint32_t k, uint32_t H, uint32_t F);

// The step's MoE. `slots` is a DEVICE pointer to MoESlot[E + 1]; ids/weights
// are DEVICE buffers from router_topk; x [M][H] and y [M][H] are fp32 DEVICE
// buffers; scratch is raw device memory of moe_scratch_layout(M,k,H,F).total_bytes
// bytes. w_sg_bf16: [H] device. Throws on shape/pointer offences (M > 16,
// k > 16, E > 4096, K not a multiple of the block size, unsupported type).
void moe_block(rt::Device& d, rt::StreamHandle s, GgmlType expert_type, GgmlType shared_type,
              const void* slots, const void* ids, const void* weights, const void* x,
              const void* w_sg_bf16, void* y, void* scratch,
              uint32_t M, uint32_t E, uint32_t k, uint32_t H, uint32_t F);

// Split-quant overload consuming pre-computed ids/weights (used by Phase 4 hybrid decode
// so router_select can trigger async mailbox D2H while GPU runs hot + shared experts).
void moe_block_split(rt::Device& d, rt::StreamHandle s, GgmlType expert_gu_type,
                     GgmlType expert_down_type, GgmlType shared_gu_type,
                     GgmlType shared_down_type, const void* slots, const void* ids,
                     const void* weights, const void* x, const void* w_sg_bf16, void* y,
                     void* scratch, uint32_t M, uint32_t E, uint32_t k, uint32_t H, uint32_t F,
                     uint32_t expert_side_bk = 0);

// Fused router-select + MoE decode: consumes [M][E] fp32 logits produced by
// router_logits(...), performs exact softmax + deterministic lowest-index
// tie-break top-k + renormalise + MoE plan + shared sigmoid gate + x->Q8_1
// in a single launch (saves 1 launch per layer vs router_topk_ws + moe_block).
// `ids_out` ([M][k] int32) is required; `weights_out` ([M][k] fp32) may be
// nullptr. 100% bit-exact with router_topk_ws + moe_block.
void moe_block_from_logits(rt::Device& d, rt::StreamHandle s, GgmlType expert_type,
                           GgmlType shared_type, const void* slots, const void* logits,
                           void* ids_out, void* weights_out, const void* x, const void* w_sg_bf16,
                           void* y, void* scratch, uint32_t M, uint32_t E, uint32_t k, uint32_t H,
                           uint32_t F);

// Split-quant overload for checkpoints where gate/up and down have different quant types
// (e.g. Flash Q4_K_M MTP: Q4_K gate/up + Q8_0 down).
void moe_block_from_logits_split(rt::Device& d, rt::StreamHandle s, GgmlType expert_gu_type,
                                 GgmlType expert_down_type, GgmlType shared_gu_type,
                                 GgmlType shared_down_type, const void* slots, const void* logits,
                                 void* ids_out, void* weights_out, const void* x,
                                 const void* w_sg_bf16, void* y, void* scratch, uint32_t M,
                                 uint32_t E, uint32_t k, uint32_t H, uint32_t F,
                                 uint32_t expert_side_bk = 0);

} // namespace ember::kern
