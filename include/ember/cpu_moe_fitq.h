// ember — FITQ cold-expert CPU kernels, 4 runtime-dispatched x86-64 tiers
// (docs/FITQ_PLAN.md §4.2).
//
//   Scalar      fast tile decode (fitq::tile_step) + scalar int32 dot
//   Avx2        AVX2 gather decode, 8 steps / YMM; u8 x i8 dot WITHOUT vpmaddubsw saturation:
//               t3p5/t4 (q <= 57) use vpmaddubsw + vpmaddwd, every other code and plain8
//               widen to i16 (vpmovzxbw / vpmovsxbw) + vpmaddwd
//   Avx2Vnni    AVX2 decode + VEX vpdpbusd (AVX-VNNI: Alder Lake / Raptor Lake / Zen 5)
//   Avx512Vnni  AVX-512 gather decode, 16 steps / ZMM + EVEX vpdpbusd (Zen 4, Ice Lake+)
//
// Every tier produces the SAME int32 row dots (exact integer arithmetic) and shares the
// scalar fp32 tail (fitq::finish_rows: epilogue + R_out^-1), so all tiers are bit-identical.
//
// MoE (per token): y = sum over the token's cold experts, in ASCENDING expert id, of
//   w_e * R_out,e^-1( down_e( A8( R_in,e( silu(gate_e) * up_e ) ) ) )
// where gate_e / up_e = R_out^-1 of the expert's gate_up rows on the layer's shared A8 input.
// R_out,e^-1 runs per expert BEFORE the weighted sum (sigma_out is per expert, FITQ §7.3,
// §8.2). The sum is (0 + w0*y0) + w1*y1 ... with separate fp32 multiply and add.
#pragma once

#include "ember/fitq.h"

#include <cstdint>

namespace ember::cpu {

enum class FitqIsa : uint8_t { Scalar = 0, Avx2 = 1, Avx2Vnni = 2, Avx512Vnni = 3 };

const char* fitq_isa_name(FitqIsa isa);
// CPUID + XGETBV (OS state) check for the tier.
bool fitq_isa_supported(FitqIsa isa);
// Best supported tier; EMBER_FITQ_ISA=scalar|avx2|avx2vnni|avx512vnni forces one (refused
// when unsupported).
FitqIsa fitq_best_isa();

// acc[m * N + r] = sum_j a[m * lda + j] * q[r][j]   (M tokens, exact int32).
// Throws on an unsupported tier or malformed view (N, K not multiples of 16).
void fitq_accumulate(FitqIsa isa, const fitq::MatrixView& w, const int8_t* a, uint32_t lda, uint32_t M,
                     int32_t* acc);

// y[m * N + r] = R_out^-1(epilogue(acc)) for M tokens. st[m] = token m's A8 stats.
void fitq_gemv_a8(FitqIsa isa, const fitq::MatrixView& w, const int8_t* a, uint32_t lda,
                  const fitq::A8Stats* st, uint32_t M, float* y);

// Multi-token batched FITQ matvec for cnt in [1..4] sharing the same weight slice `w`.
// Reads/unpacks `w` once per row block and writes outputs into y[0..cnt-1][0..w.N-1].
// `acc_scratch` must have capacity >= cnt * w.N (used internally if needed).
void fitq_matvec_batch(FitqIsa isa, const fitq::MatrixView& w,
                       const int8_t* const a[4], const fitq::A8Stats* const st[4],
                       float* const y[4], uint32_t cnt, int32_t* acc_scratch);

struct FitqCpuExpert {
    fitq::MatrixView gate_up; // [2F, H]; in_signs = the layer's shared gate_up group signs
    fitq::MatrixView down;    // [H, F]; in_signs = this expert's own down signs
};

// One token. `experts[ids[i]]` describes expert ids[i] (any order in ids; processed in
// ascending id). a_gu / st_gu: the layer's shared R_in + A8 of the token (fitq::rotate_quantize
// with gate_up.in_signs / rot_in). y_out[H] is overwritten with the weighted sum.
void fitq_moe_token(FitqIsa isa, const FitqCpuExpert* experts, const int32_t* ids, const float* weights,
                    uint32_t n, const int8_t* a_gu, const fitq::A8Stats& st_gu, uint32_t H, uint32_t F,
                    float* y_out);

} // namespace ember::cpu
