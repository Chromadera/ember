// ember — FITQ v1.0 decode kernels, host API (docs/FITQ_PLAN.md §3.1, §3.2, §3.4).
//
//   fitq_had_in_a8   x~ = R_in(x) = had_rot_in(sigma_in (.) x) per token, then the §9.2 A8
//                    quantisation of the whole vector: amax, a = clamp(rint(x~ * 127/amax)), sum a.
//                    Run ONCE per input group ({q,k,v,idx_qk}, {qkv,z}, routed gate_up + shared).
//   fitq_had_out     y = R_out^-1(y) = sigma_out (.) had_rot_out(y), in place (standalone form;
//                    fitq_gemv / fitq_moe_decode fuse it into their epilogue).
//   fitq_gemv        y[M][N] = R_out^-1(epilogue(W~ . a)) for M = 1..16 tokens, all seven
//                    trellis codes + plain8: SWAR tile decode -> v_dot4_i32_iu8 (u8 x i8, no
//                    bias XOR) in pure int32 across K -> §9.3 epilogue (int64 for 256*acc) ->
//                    fused R_out^-1 (rot_out <= 128 rows staged in LDS).
//   fitq_moe_decode  heterogeneous routed experts (every expert, and gate_up vs down of one
//                    expert, may use a different code): one workgroup = one (token, expert)
//                    pair, so the codec switch is uniform per workgroup (SGPR branch). gate_up +
//                    R_out^-1 + silu(gate)*up -> per-expert R_in(dn_in_signs) + A8 -> down +
//                    R_out^-1 -> deterministic weighted sum in ascending expert id.
//
// Determinism: integer K accumulation (order-free), fixed-order fp32 epilogue/butterflies,
// no atomics. fitq_had_in_a8 and fitq_gemv are bit-identical to the CPU reference
// (fitq::rotate_quantize / fitq::ref_gemv_a8) — products-only epilogue, add-only butterflies.
//
// All pointers are device pointers. Every launcher throws std::runtime_error naming the
// offence (bad dims, rot blocks above 4096 / 128, M > 16, launch failure).
#pragma once

#include "ember/runtime.h"

#include <cstdint>

namespace ember::kern {

// A8 activations of M tokens: q[m * ld + k] (int8), amax127[m] = fl32(amax/127), sum[m] = sum_k q.
struct FitqAct {
    const int8_t*  q = nullptr;
    const float*   amax127 = nullptr;
    const int32_t* sum = nullptr;
    uint32_t       ld = 0;       // row stride of q in bytes (multiple of 4)
};

// One packed (fitq::kT2..kT6) or plain8 (fitq::kPlain8) matrix W~ [N][K].
struct FitqMat {
    uint8_t         code = 255;
    const void*     data = nullptr;      // tile streams (row-major tile order) | u8 [N][K]
    const uint16_t* s_row = nullptr;     // fp16 [N]
    const uint32_t* out_signs = nullptr; // [ceil(N/32)] when rot_out > 1
    float           unit = 1.0f;         // ignored for plain8
    uint32_t        rot_out = 1;         // power of two dividing N, <= 128
};

void fitq_had_in_a8(rt::Device& d, rt::StreamHandle s, const float* x, uint32_t ldx, uint32_t M, uint32_t K,
                    const uint32_t* signs, uint32_t rot_in, float* xt /*[M][K] scratch, may alias x*/,
                    int8_t* q /*[M][K]*/, float* amax127 /*[M]*/, int32_t* sum /*[M]*/);

void fitq_had_out(rt::Device& d, rt::StreamHandle s, float* y, uint32_t M, uint32_t N, const uint32_t* signs,
                  uint32_t rot_out);

void fitq_gemv(rt::Device& d, rt::StreamHandle s, const FitqMat& w, const FitqAct& a, float* y /*[M][N]*/,
               uint32_t M, uint32_t N, uint32_t K);

// Prefill GEMM for M >= 1 (dispatches M <= 16 to fitq_gemv, M > 16 uses 32xRB weight-reusing tiles).
void fitq_gemm(rt::Device& d, rt::StreamHandle s, const FitqMat& w, const FitqAct& a, float* y /*[M][N]*/,
               uint32_t M, uint32_t N, uint32_t K);

// Per-expert slot (device-resident table indexed by expert id). gate_up [2F][H] and down
// [H][F] may differ in code. The gate_up input group (signs, rot_in) is the layer's and is
// applied once by fitq_had_in_a8 before the call. A slot with gu_data == nullptr is refused
// (cold experts run on the CPU pool).
struct alignas(16) FitqMoESlot {
    const void*     gu_data = nullptr;
    const void*     dn_data = nullptr;
    const uint16_t* gu_s_row = nullptr;     // [2F]
    const uint16_t* dn_s_row = nullptr;     // [H]
    const uint32_t* gu_out_signs = nullptr; // [ceil(2F/32)]
    const uint32_t* dn_out_signs = nullptr; // [ceil(H/32)]
    const uint32_t* dn_in_signs = nullptr;  // [ceil(F/32)] (per expert)
    float           gu_unit = 1.0f;
    float           dn_unit = 1.0f;
    uint8_t         gu_code = 255;          // fitq::Code (0..6) or fitq::kPlain8
    uint8_t         dn_code = 255;
    uint16_t        gu_rot_out = 1;         // <= 128, divides F
    uint16_t        dn_rot_in = 1;          // <= 4096, divides F
    uint16_t        dn_rot_out = 1;         // <= 128, divides H
};

// Scratch bytes fitq_moe_decode needs for M tokens x topk slots.
uint64_t fitq_moe_scratch_bytes(uint32_t M, uint32_t topk, uint32_t H, uint32_t F);

// y[m][H] = sum over the token's topk experts in ascending id of w * expert_e(x_m).
// ids / weights: [M][topk] (device). a_gu: the layer group's A8 input (ld >= H).
// Cold experts (gu_data == nullptr || dn_data == nullptr) are skipped cleanly.
void fitq_moe_decode(rt::Device& d, rt::StreamHandle s, const FitqMoESlot* slots, const FitqAct& a_gu,
                     const int32_t* ids, const float* weights, uint32_t M, uint32_t topk, uint32_t H, uint32_t F,
                     void* scratch, float* y);

uint64_t fitq_moe_prefill_scratch_bytes(uint32_t M, uint32_t topk, uint32_t H, uint32_t F, uint32_t E);

void fitq_moe_prefill(rt::Device& d, rt::StreamHandle s, const FitqMoESlot* slots, const FitqAct& a_gu,
                      const int32_t* ids, const float* weights, uint32_t M, uint32_t topk, uint32_t H, uint32_t F,
                      uint32_t E, void* scratch, float* y);

} // namespace ember::kern
