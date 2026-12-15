// ember — Chunked (C = 64) GDN prefill device kernels (P2a-2A / P3c-2 / P3c-3).
//
// Two interchangeable implementations of the same math for one slot's contiguous
// sequence of T >= 1 tokens, selected at runtime by `EMBER_GDN_PF_FP32`:
//
//   * default (fast)  — P3c-3 "RDNA 3/4 WMMA chunked GDN": every chunk GEMM runs
//     on the 16x16x16 fp16 -> fp32 WMMA path (wmma_traits.h; operands staged as
//     padded row-major LDS tiles, so the same code is correct on the gfx11
//     replicated and gfx12 split-K fragment layouts), the recurrent state stays
//     in fp32 VGPR accumulators, and the gated RMSNorm is fused into the prefill
//     output epilogue. Every tile column past the chunk's valid length is
//     explicitly zeroed, never left stale: the MMA contracts over that axis and
//     0 * NaN would poison the result.
//   * EMBER_GDN_PF_FP32=1 — the P3c-2 all-fp32 scalar reference (exact fp32 FMA,
//     4x4 register blocking). Bit-for-bit the historical implementation; kept as
//     the debugging / accuracy fallback.
//
// Both paths share one stream-ordered stage sequence (DESIGN 2.1, 5.2):
//
//   1. conv1d(k=4)+SiLU (+L2 norm q/k, +g/beta) and the conv-history advance.
//      Fast: k_gdn_pf_prep16 — one 32-token strip per WG, the L+3 conv input
//      rows staged once in LDS (each qkv_pre element is read ~1.05x instead of
//      once per tap), with blockIdx.x = head block so the 512 B per-head slices
//      of a row are contiguous across the concurrently running workgroups, and
//      the fp16 *transposed* K / V chunk tiles written for the GEMMs below.
//
//   2. k_gdn_pf_intra / k_gdn_prefill_intra_chunk  [grid = (n_v, n_chunks)]
//      K @ K^T (WMMA, fast) -> A = I + tril(beta e^dG K K^T) -> T = A^-1 (exact
//      fp32, 2-level blocked) -> W = T @ (beta e^G K), U = T @ (beta V) (WMMA).
//
//   3. k_gdn_pf_scan / k_gdn_prefill_state_scan     [grid = (n_v, 8) fast / (n_v, 4) fp32]
//      Sequential inter-chunk scan per (V head, 16-column state block on fast
//      path; 32-column on fp32 ref). The fp32 state tile S[128][16] stays in
//      VGPR accumulators for all chunks (zero inter-chunk VRAM traffic); each
//      chunk does U_eff = U - W @ S, O_inter = e^G (Q @ S) and
//      S = e^{g_last} S + (e^{g_last-G} K)^T @ U_eff with WMMA (f16 operands,
//      f32 accumulate).
//
//   4. k_gdn_pf_out / k_gdn_prefill_intra_out + gdn_gated_norm
//      P = tril((Q @ K^T) e^{dG}) (WMMA) -> o = o_inter + P @ U_eff (WMMA) ->
//      per-head gated RMSNorm fused in the epilogue (fast path), so `o` is
//      written once and `o_raw` is never round-tripped.
#include "ember/kernels.h"
#include "ember/kernels_gdn_prefill.h"

#include "hip_common.h"
#include "wmma_traits.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ember::kern {
namespace embdev = ::ember::dev;
namespace embw = ::ember::dev::wmma;

#define EMBER_GDNP_LAUNCH(kern, grid, block, smem, stream, ...)                       \
    do {                                                                              \
        kern<<<(grid), (block), (smem), (stream)>>>(__VA_ARGS__);                     \
        const hipError_t e_ = hipGetLastError();                                      \
        if (e_ != hipSuccess) {                                                       \
            throw std::runtime_error(std::string("HIP launch error at ") + __FILE__ + \
                                     ":" + std::to_string(__LINE__) + ": " #kern     \
                                     + ": " + hipGetErrorString(e_));                \
        }                                                                             \
    } while (0)

namespace {

constexpr uint32_t kHd = 128;
constexpr uint32_t kConvK = 4;
constexpr uint32_t kChunk = 64;
constexpr uint32_t kThreads256 = 256;
constexpr uint32_t kThreads128 = 128;
constexpr uint32_t kHistBlock = 256;
constexpr float kQScale = 0.08838834764831845f; // 1/sqrt(128)

// WMMA operand element type. FP16 is the default: its 11-bit significand keeps
// `hip_test_prefill_gdn` inside the historical fp32 tolerances (cos >= 0.99999,
// max_abs < 5e-4), where BF16 (8-bit) does not. A power-of-two-decay g keeps
// every staged operand inside the fp16 normal range; the subnormal tail of W's
// rows (e^G_i for strongly-decayed chunks) contributes <= 1e-6 to U_eff.
using Elm = _Float16;

// LDS operand tile geometry: A and B fragments are staged as 16-byte-aligned
// XOR-swizzled [row][K] tiles (K = 64 or 128 halves) using `swiz_col64` /
// `load_frag_swiz64` (1x ds_load_b128 on gfx12, 2x ds_load_b128 on gfx11, zero
// bank conflicts on both). kPrepOutStride is only used by k_gdn_pf_prep16's
// 32x128 column-read transpose (non-WMMA).
constexpr uint32_t kPrepOutStride = 130;

// Fast prep strip geometry: one 64-token chunk per WG, one wave per token pass,
// L + 3 conv input rows staged once per strip (float4 rows, pad 132).
constexpr uint32_t kPrepStride = 132;
constexpr uint32_t kPrepTok = 32;
constexpr uint32_t kPrepRows = kPrepTok + 3;
constexpr uint32_t kPrepThreads = 256;

__device__ __forceinline__ float softplus_f32(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

__device__ __forceinline__ float wave_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ float read_conv_elem(const float* __restrict__ conv_hist,
                                                const float* __restrict__ qkv_pre,
                                                int64_t pos, uint32_t ch, uint32_t cd) {
    if (pos < 0) {
        return conv_hist[uint64_t(pos + 3) * cd + ch];
    }
    return qkv_pre[uint64_t(pos) * cd + ch];
}

// ---------------------------------------------------------------------------
// WMMA helpers shared by the fast-path kernels
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t pk2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    uint32_t r;
    __builtin_memcpy(&r, &h, 4);
    return r;
}

__device__ __forceinline__ uint2 pk4(float a, float b, float c, float d) {
    const __half2 h0 = __floats2half2_rn(a, b);
    const __half2 h1 = __floats2half2_rn(c, d);
    uint2 r;
    __builtin_memcpy(&r.x, &h0, 4);
    __builtin_memcpy(&r.y, &h1, 4);
    return r;
}

__device__ __forceinline__ void sched_barrier_op() {
#ifdef __HIP_DEVICE_COMPILE__
    __builtin_amdgcn_sched_barrier(0);
#endif
}

// Side-effecting empty asm copy: forces the compiler to recompute the
// (otherwise loop-invariant) swizzled LDS offsets in each chunk instead of
// hoisting ~24 address VGPRs live across the whole scan loop.
__device__ __forceinline__ uint32_t opaque_u32(uint32_t z) {
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("" : "+v"(z));
#endif
    return z;
}

// 128-bit aligned LDS store (emits ds_store_b128).
__device__ __forceinline__ void store_lds128(void* dst, uint4 v) {
    using v4u32_a16 = uint32_t __attribute__((ext_vector_type(4), aligned(16)));
    *reinterpret_cast<v4u32_a16*>(dst) = v4u32_a16{v.x, v.y, v.z, v.w};
}

// A/B fragment from a 16-byte-aligned XOR-swizzled row-major tile of width Stride (64 or 128):
// rows are `row_base + (lane % 16)`, `ks` is the 16-wide K-tile index.
template <uint32_t Stride>
__device__ __forceinline__ void frag_swiz(embw::f16_frag& f, const Elm* tile,
                                          uint32_t row_base, uint32_t ks, uint32_t lane) {
    embw::load_frag_swiz64<Elm, Stride>(f, tile, row_base + (lane & 15u), lane, ks);
}

// A/B fragment from a 16-byte-aligned XOR-swizzled row-major tile of width 32.
__device__ __forceinline__ void frag_swiz32(embw::f16_frag& f, const Elm* tile,
                                            uint32_t row_base, uint32_t ks, uint32_t lane) {
    embw::load_frag_swiz32<Elm>(f, tile, row_base + (lane & 15u), lane, ks);
}

// Native fp16 global row-major `[rows][kHd]` -> XOR-swizzled fp16 LDS tile
// `[rows][128]` via 128-bit ds_store_b128, with rows >= L zero-filled.
__device__ __forceinline__ void stage_h_to_h_swiz128(Elm* __restrict__ dst,
                                                     const Elm* __restrict__ src, uint32_t rows,
                                                     uint32_t L, uint32_t tid,
                                                     uint32_t nthreads) {
    for (uint32_t i = tid; i < rows * 16u; i += nthreads) {
        const uint32_t r = i >> 4;
        const uint32_t ch = i & 15u;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (r < L) {
            v = *reinterpret_cast<const uint4*>(src + uint64_t(r) * kHd + ch * 8u);
        }
        store_lds128(dst + r * 128u + embw::swiz_col64(r, ch), v);
    }
}

// Native fp16 global row-major `[rows][kHd]` column slice `[col_off, col_off + 64)`
// -> XOR-swizzled fp16 LDS tile `[rows][64]` via 128-bit ds_store_b128, rows >= L zeroed.
__device__ __forceinline__ void stage_h_to_h_swiz64(Elm* __restrict__ dst,
                                                    const Elm* __restrict__ src,
                                                    uint32_t col_off, uint32_t rows, uint32_t L,
                                                    uint32_t tid, uint32_t nthreads) {
    for (uint32_t i = tid; i < rows * 8u; i += nthreads) {
        const uint32_t r = i >> 3;
        const uint32_t ch = i & 7u;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (r < L) {
            v = *reinterpret_cast<const uint4*>(src + uint64_t(r) * kHd + col_off + ch * 8u);
        }
        store_lds128(dst + r * 64u + embw::swiz_col64(r, ch), v);
    }
}

// Native fp16 global row-major `[rows][kHd]` column slice `[col_off, col_off + 32)`
// -> XOR-swizzled fp16 LDS tile `[rows][32]` via 128-bit ds_store_b128, rows >= L zeroed.
__device__ __forceinline__ void stage_h_to_h_swiz32(Elm* __restrict__ dst,
                                                    const Elm* __restrict__ src,
                                                    uint32_t col_off, uint32_t rows, uint32_t L,
                                                    uint32_t tid, uint32_t nthreads) {
    for (uint32_t i = tid; i < rows * 4u; i += nthreads) {
        const uint32_t r = i >> 2;
        const uint32_t ch = i & 3u;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (r < L) {
            v = *reinterpret_cast<const uint4*>(src + uint64_t(r) * kHd + col_off + ch * 8u);
        }
        store_lds128(dst + r * 32u + embw::swiz_col32(r, ch), v);
    }
}

// fp16 global transposed K tile `[128][64]` rows scaled by per-token
// exp(g_last - G) weights -> XOR-swizzled `[64][64]` half tile.
__device__ __forceinline__ void stage_k_scale_swiz64(Elm* __restrict__ dst,
                                                     const Elm* __restrict__ src,
                                                     const float* __restrict__ s_gc, uint32_t L,
                                                     uint32_t tid, uint32_t nthreads) {
    for (uint32_t i = tid; i < 64u * 8u; i += nthreads) {
        const uint32_t r = i >> 3;
        const uint32_t ch = i & 7u;
        const uint32_t c8 = ch * 8u;
        uint4 pk = make_uint4(0u, 0u, 0u, 0u);
        // Columns >= L are zeroed (see k_gdn_pf_intra: 0 * NaN would poison
        // the tile, and this tile is the A operand of the state update).
        if (c8 < L) {
            const uint4 v = *reinterpret_cast<const uint4*>(src + uint64_t(r) * kChunk + c8);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
            pk = make_uint4(
                pk2((c8 + 0u < L) ? f0.x * s_gc[c8 + 0u] : 0.0f,
                    (c8 + 1u < L) ? f0.y * s_gc[c8 + 1u] : 0.0f),
                pk2((c8 + 2u < L) ? f1.x * s_gc[c8 + 2u] : 0.0f,
                    (c8 + 3u < L) ? f1.y * s_gc[c8 + 3u] : 0.0f),
                pk2((c8 + 4u < L) ? f2.x * s_gc[c8 + 4u] : 0.0f,
                    (c8 + 5u < L) ? f2.y * s_gc[c8 + 5u] : 0.0f),
                pk2((c8 + 6u < L) ? f3.x * s_gc[c8 + 6u] : 0.0f,
                    (c8 + 7u < L) ? f3.y * s_gc[c8 + 7u] : 0.0f));
        }
        store_lds128(dst + r * 64u + embw::swiz_col64(r, ch), pk);
    }
}

// ---------------------------------------------------------------------------
// Stage 1 (fast): conv1d + SiLU + (L2 norm | g/beta) for one 32-token strip.
// Grid: (n_head_blocks, n_strips), Block: 256 (8 waves, 4 tokens per wave).
// blockIdx.x < n_qk -> Q and K of QK head blockIdx.x (writes fp16 q/k_norm + K^T),
// else V of V head blockIdx.x - n_qk (writes fp16 VT + g, beta).
// The conv strip (L+3 rows x 128 ch) is staged once per channel block, so each
// qkv_pre element is read ~1.05x instead of once per tap, and blockIdx.x = head
// keeps the per-head 512 B slices of a row contiguous across concurrent WGs.
// LDS: 35 * 132 * 4 B (one conv strip) + 32 * 130 * 2 B = 26.8 KiB -> 2 WGs/CU
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(kPrepThreads, 2) k_gdn_pf_prep16(
    const float* __restrict__ qkv_pre, const float* __restrict__ conv_hist,
    const float* __restrict__ w_conv, const float* __restrict__ a, const float* __restrict__ b,
    const float* __restrict__ ssm_a, const float* __restrict__ dt_bias, Elm* __restrict__ q_norm,
    Elm* __restrict__ k_norm, float* __restrict__ g_buf, float* __restrict__ beta_buf,
    Elm* __restrict__ kt, Elm* __restrict__ vt, uint32_t T, uint32_t kd, uint32_t n_v,
    uint32_t cd, uint32_t n_qk, float l2_eps, uint32_t n_chunks) {
    // blockIdx.x = head block, blockIdx.y = token strip: consecutive workgroups
    // cover the whole conv_dim row, so the strided per-head reads of qkv_pre hit
    // DRAM as one contiguous burst (measured ~2x faster than the transposed order).
    const uint32_t hb = blockIdx.x;
    const uint32_t t0 = blockIdx.y * kPrepTok;
    if (hb >= n_qk + n_v || t0 >= T) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5; // 0..7
    const bool is_v = hb >= n_qk;
    const uint32_t h = is_v ? (hb - n_qk) : hb;
    const uint32_t L = (T - t0 < kPrepTok) ? (T - t0) : kPrepTok;

    __shared__ float s_c[kPrepRows][kPrepStride]; // 35 x 132 conv input strip
    __shared__ Elm s_o[kPrepTok][kPrepOutStride]; // transposed-write tile

    const uint32_t ch_st[2] = {is_v ? (2u * kd + h * kHd) : (h * kHd), kd + h * kHd};
    const uint32_t d0 = lane * 4u;
    const uint32_t nstrip = is_v ? 1u : 2u;

    // One strip (128 channels) at a time: stage L+3 rows once, then run 8 tokens
    // per wave with the 16 tap weights held in registers for the whole strip.
    for (uint32_t st = 0; st < nstrip; ++st) {
        __syncthreads();
        const uint32_t ch0 = ch_st[st];
        for (uint32_t i = tid; i < (L + 3u) * 32u; i += kPrepThreads) {
            const uint32_t r = i >> 5;
            const uint32_t c4 = (i & 31u) * 4u;
            const int64_t pos = int64_t(t0) + int64_t(r) - 3;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (pos >= 0 && pos < int64_t(T)) {
                v = *reinterpret_cast<const float4*>(qkv_pre + uint64_t(pos) * cd + ch0 + c4);
            } else if (pos < 0) {
                v = *reinterpret_cast<const float4*>(conv_hist + uint64_t(pos + 3) * cd + ch0 + c4);
            }
            s_c[r][c4 + 0u] = v.x;
            s_c[r][c4 + 1u] = v.y;
            s_c[r][c4 + 2u] = v.z;
            s_c[r][c4 + 3u] = v.w;
        }
        __syncthreads();

        float w4[16];
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            const float4 wj = *reinterpret_cast<const float4*>(w_conv + 4u * (ch0 + d0 + j));
            w4[j * 4u + 0u] = wj.x;
            w4[j * 4u + 1u] = wj.y;
            w4[j * 4u + 2u] = wj.z;
            w4[j * 4u + 3u] = wj.w;
        }

        for (uint32_t lw = wave; lw < L; lw += 8u) {
            float y[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (uint32_t tap = 0; tap < kConvK; ++tap) {
                const float4 v = *reinterpret_cast<const float4*>(&s_c[lw + tap][d0]);
                y[0] = fmaf(w4[0u * 4u + tap], v.x, y[0]);
                y[1] = fmaf(w4[1u * 4u + tap], v.y, y[1]);
                y[2] = fmaf(w4[2u * 4u + tap], v.z, y[2]);
                y[3] = fmaf(w4[3u * 4u + tap], v.w, y[3]);
            }
            const uint64_t out = (uint64_t(h) * T + t0 + lw) * kHd + d0;
            if (is_v) {
                const float yv0 = embdev::silu_f32(y[0]);
                const float yv1 = embdev::silu_f32(y[1]);
                const float yv2 = embdev::silu_f32(y[2]);
                const float yv3 = embdev::silu_f32(y[3]);
                s_o[lw][d0 + 0u] = Elm(yv0);
                s_o[lw][d0 + 1u] = Elm(yv1);
                s_o[lw][d0 + 2u] = Elm(yv2);
                s_o[lw][d0 + 3u] = Elm(yv3);
                if (lane == 0u) {
                    const uint64_t idx = uint64_t(h) * T + t0 + lw;
                    const uint32_t tt = t0 + lw;
                    g_buf[idx] = ssm_a[h] * softplus_f32(a[uint64_t(tt) * n_v + h] + dt_bias[h]);
                    beta_buf[idx] = embdev::sigmoid_f32(b[uint64_t(tt) * n_v + h]);
                }
            } else if (st == 0u) {
                float qs[4];
#pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) qs[j] = embdev::silu_f32(y[j]);
                const float sq =
                    wave_sum(qs[0] * qs[0] + qs[1] * qs[1] + qs[2] * qs[2] + qs[3] * qs[3]);
                const float rq = rsqrtf(sq + l2_eps) * kQScale;
                *reinterpret_cast<uint2*>(q_norm + out) =
                    pk4(qs[0] * rq, qs[1] * rq, qs[2] * rq, qs[3] * rq);
            } else {
                float ks[4];
#pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) ks[j] = embdev::silu_f32(y[j]);
                const float sk =
                    wave_sum(ks[0] * ks[0] + ks[1] * ks[1] + ks[2] * ks[2] + ks[3] * ks[3]);
                const float rk = rsqrtf(sk + l2_eps);
                const float kv0 = ks[0] * rk;
                const float kv1 = ks[1] * rk;
                const float kv2 = ks[2] * rk;
                const float kv3 = ks[3] * rk;
                *reinterpret_cast<uint2*>(k_norm + out) = pk4(kv0, kv1, kv2, kv3);
                s_o[lw][d0 + 0u] = Elm(kv0);
                s_o[lw][d0 + 1u] = Elm(kv1);
                s_o[lw][d0 + 2u] = Elm(kv2);
                s_o[lw][d0 + 3u] = Elm(kv3);
            }
        }
    }
    __syncthreads();

    // Transposed fp16 chunk tile: dst[d][t] = s_o[t][d] (32 B per (d, 16-t group)).
    Elm* dst = (is_v ? vt : kt) + (uint64_t(h) * n_chunks + (t0 >> 6)) * (kHd * kChunk) +
               (t0 & 63u);
    for (uint32_t i = tid; i < kHd * (kPrepTok / 16u); i += kPrepThreads) {
        const uint32_t d = i & (kHd - 1u);
        const uint32_t tofs = (i >> 7) * 16u;
        uint32_t w[8];
#pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            const __half2 hj =
                __halves2half2(s_o[tofs + 2u * j][d], s_o[tofs + 2u * j + 1u][d]);
            __builtin_memcpy(&w[j], &hj, 4);
        }
        uint4* out = reinterpret_cast<uint4*>(dst + uint64_t(d) * kChunk + tofs);
        out[0] = make_uint4(w[0], w[1], w[2], w[3]);
        out[1] = make_uint4(w[4], w[5], w[6], w[7]);
    }
}

// ---------------------------------------------------------------------------
// Stage 2 (fast): intra-chunk WY transform with WMMA chunk GEMMs.
//   g_cum (prefix sum, in-place), A = I + tril(beta e^dG K K^T) [WMMA],
//   T = A^-1 [exact fp32], W = T @ (beta e^G K) / U = T @ (beta V) [WMMA].
// Grid: (n_chunks, n_v), Block: 256 (8 waves)
// LDS: 16.9 KiB shared operand region + 4.2 KiB inversion scratch + 0.75 KiB
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2) k_gdn_pf_intra(
    const Elm* __restrict__ k_norm, float* __restrict__ g_buf, const float* __restrict__ beta_buf,
    Elm* __restrict__ w_buf, float* __restrict__ u_buf, const Elm* __restrict__ kt,
    const Elm* __restrict__ vt, uint32_t T, uint32_t qk_div, bool v_grouped, uint32_t n_chunks) {
    const uint32_t h = blockIdx.x; // head-fastest: V heads sharing a QK head run together
    const uint32_t c = blockIdx.y;
    if (c >= n_chunks) return;
    const uint32_t qh = v_grouped ? (h / qk_div) : (h % qk_div);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5; // 0..7

    const uint32_t t0 = c * kChunk;
    const uint32_t L = (T - t0 < kChunk) ? (T - t0) : kChunk;

    struct WyTiles {
        alignas(16) Elm t16[kChunk * 64u]; // phase D: fp16 T [64][64] swizzled (8 KiB)
        alignas(16) Elm bt[64u * 64u];     // phase D: B pass [64][64] swizzled (8 KiB)
    };
    alignas(16) __shared__ union IntraOp {
        alignas(16) Elm k[kChunk * 128u]; // phase A  : K [64][128] swizzled (16 KiB)
        float a[kChunk * 65];             // phase B/C: A -> T [64][65]       (16.6 KiB)
        WyTiles d;                        // phase D  : fp16 T + B pass       (16 KiB)
    } u;
    __shared__ float s_scr[32 * 33]; // inversion scratch (steps 2/3)
    __shared__ float s_gc[kChunk];
    __shared__ float s_beta[kChunk];
    __shared__ float s_row[kChunk];

    // 2a. g / beta + deterministic chunk-local prefix sum.
    const uint64_t g_off = uint64_t(h) * T + t0;
    if (tid < kChunk) {
        s_gc[tid] = (tid < L) ? g_buf[g_off + tid] : 0.0f;
        s_beta[tid] = (tid < L) ? beta_buf[g_off + tid] : 0.0f;
    }
    __syncthreads();
    if (tid == 0u) {
        float run = 0.0f;
        for (uint32_t i = 0; i < L; ++i) {
            run += s_gc[i];
            s_gc[i] = run;
        }
    }
    __syncthreads();
    if (tid < L) {
        g_buf[g_off + tid] = s_gc[tid];
    }

    // 2b. K @ K^T with WMMA: C[i][j] = sum_d K[i][d] K[j][d]  (64x64 over K = 128)
    embw::floatx8 acc[2] = {};
    {
        const Elm* K_base = k_norm + (uint64_t(qh) * T + t0) * kHd;
        stage_h_to_h_swiz128(u.k, K_base, kChunk, L, tid, 256u);
        __syncthreads();
        const uint32_t mi = (wave >> 1) * 16u;
        const uint32_t nj = (wave & 1u) * 32u;
        for (uint32_t ks = 0; ks < 8u; ++ks) {
            embw::f16_frag af;
            frag_swiz<128u>(af, u.k, mi, ks, lane);
#pragma unroll
            for (uint32_t b = 0; b < 2u; ++b) {
                embw::f16_frag bf;
                frag_swiz<128u>(bf, u.k, nj + b * 16u, ks, lane);
                acc[b] = embw::mma(af, bf, acc[b]);
            }
        }
        __syncthreads();
    }

    // 2c. A = I + strictly-lower(beta e^{G_i - G_j} K K^T) -> u.a (fp32).
    {
        const uint32_t mi = (wave >> 1) * 16u;
        const uint32_t nj = (wave & 1u) * 32u;
#pragma unroll
        for (uint32_t b = 0; b < 2u; ++b) {
#pragma unroll
            for (uint32_t l = 0; l < 8u; ++l) {
                const uint32_t row = mi + embw::acc_row(lane, l);
                const uint32_t col = nj + b * 16u + embw::acc_col(lane);
                const float b_i = (row < L) ? s_beta[row] : 0.0f;
                const float g_i = (row < L) ? s_gc[row] : 0.0f;
                float val = 0.0f;
                if (row == col) {
                    val = 1.0f;
                } else if (row < L && col < row) {
                    val = b_i * expf(g_i - s_gc[col]) * acc[b][l];
                }
                u.a[row * 65 + col] = val;
            }
        }
    }
    __syncthreads();

    // 2d. Exact fp32 2-level blocked inversion of the unit lower-triangular A.
    // Step 1: four 16x16 diagonal blocks in parallel, one 16-lane group per
    // block inside the first two waves. The row A[i][*] is broadcast through
    // __shfl(width=16) and the per-column T[*][j] reads/writes stay lane-local,
    // so the 15-step loop needs no barriers inside it (exact fp32 FMA order).
    if (tid < 64u) {
        const uint32_t blk = tid >> 4; // 0..3
        const uint32_t j = tid & 15u;
        const uint32_t base = blk * 16u;
        for (uint32_t i = 1u; i < 16u; ++i) {
            const float aij = (j < i) ? u.a[(base + i) * 65u + base + j] : 0.0f;
            float sum = -aij;
            for (uint32_t m = 1u; m < i; ++m) {
                const float am = __shfl(aij, int(m), 16);
                if (j < m) {
                    sum = fmaf(-am, u.a[(base + m) * 65u + base + j], sum);
                }
            }
            if (j < i) {
                u.a[(base + i) * 65u + base + j] = sum;
            }
        }
    }
    __syncthreads();
    // Step 2: the two off-diagonal 16x16 blocks.
    {
        const uint32_t r = tid >> 4;
        const uint32_t c16 = tid & 15u;
        float m10 = u.a[(16u + r) * 65 + c16];
        float m32 = u.a[(48u + r) * 65 + 32u + c16];
        for (uint32_t k = c16 + 1u; k < 16u; ++k) {
            m10 = fmaf(u.a[(16u + r) * 65 + k], u.a[k * 65 + c16], m10);
            m32 = fmaf(u.a[(48u + r) * 65 + 32u + k], u.a[(32u + k) * 65 + 32u + c16], m32);
        }
        s_scr[r * 33 + c16] = m10;
        s_scr[(16u + r) * 33 + c16] = m32;
        __syncthreads();
        float t10 = s_scr[r * 33 + c16];
        float t32 = s_scr[(16u + r) * 33 + c16];
        for (uint32_t k = 0; k < r; ++k) {
            t10 = fmaf(u.a[(16u + r) * 65 + 16u + k], s_scr[k * 33 + c16], t10);
            t32 = fmaf(u.a[(48u + r) * 65 + 48u + k], s_scr[(16u + k) * 33 + c16], t32);
        }
        u.a[(16u + r) * 65 + c16] = -t10;
        u.a[(48u + r) * 65 + 32u + c16] = -t32;
        __syncthreads();
    }
    // Step 3: the bottom-left 32x32 block.
    if (L > 32u) {
        const uint32_t r0 = (tid >> 4) * 2u;
        const uint32_t c0 = (tid & 15u) * 2u;
        float m00 = u.a[(32u + r0 + 0u) * 65 + c0 + 0u];
        float m01 = u.a[(32u + r0 + 0u) * 65 + c0 + 1u];
        float m10 = u.a[(32u + r0 + 1u) * 65 + c0 + 0u];
        float m11 = u.a[(32u + r0 + 1u) * 65 + c0 + 1u];
        m00 = fmaf(u.a[(32u + r0 + 0u) * 65 + c0 + 1u], u.a[(c0 + 1u) * 65 + c0 + 0u], m00);
        m10 = fmaf(u.a[(32u + r0 + 1u) * 65 + c0 + 1u], u.a[(c0 + 1u) * 65 + c0 + 0u], m10);
        for (uint32_t k = c0 + 2u; k < 32u; ++k) {
            const float a0 = u.a[(32u + r0 + 0u) * 65 + k];
            const float a1 = u.a[(32u + r0 + 1u) * 65 + k];
            const float t0v = u.a[k * 65 + c0 + 0u];
            const float t1v = u.a[k * 65 + c0 + 1u];
            m00 = fmaf(a0, t0v, m00);
            m01 = fmaf(a0, t1v, m01);
            m10 = fmaf(a1, t0v, m10);
            m11 = fmaf(a1, t1v, m11);
        }
        s_scr[(r0 + 0u) * 33 + c0 + 0u] = m00;
        s_scr[(r0 + 0u) * 33 + c0 + 1u] = m01;
        s_scr[(r0 + 1u) * 33 + c0 + 0u] = m10;
        s_scr[(r0 + 1u) * 33 + c0 + 1u] = m11;
        __syncthreads();
        float b00 = s_scr[(r0 + 0u) * 33 + c0 + 0u];
        float b01 = s_scr[(r0 + 0u) * 33 + c0 + 1u];
        float b10 = s_scr[(r0 + 1u) * 33 + c0 + 0u];
        float b11 = s_scr[(r0 + 1u) * 33 + c0 + 1u];
        for (uint32_t k = 0; k < r0; ++k) {
            const float tr0 = u.a[(32u + r0 + 0u) * 65 + 32u + k];
            const float tr1 = u.a[(32u + r0 + 1u) * 65 + 32u + k];
            const float mk0 = s_scr[k * 33 + c0 + 0u];
            const float mk1 = s_scr[k * 33 + c0 + 1u];
            b00 = fmaf(tr0, mk0, b00);
            b01 = fmaf(tr0, mk1, b01);
            b10 = fmaf(tr1, mk0, b10);
            b11 = fmaf(tr1, mk1, b11);
        }
        {
            const float tr10 = u.a[(32u + r0 + 1u) * 65 + 32u + r0];
            b10 = fmaf(tr10, s_scr[r0 * 33 + c0 + 0u], b10);
            b11 = fmaf(tr10, s_scr[r0 * 33 + c0 + 1u], b11);
        }
        u.a[(32u + r0 + 0u) * 65 + c0 + 0u] = -b00;
        u.a[(32u + r0 + 0u) * 65 + c0 + 1u] = -b01;
        u.a[(32u + r0 + 1u) * 65 + c0 + 0u] = -b10;
        u.a[(32u + r0 + 1u) * 65 + c0 + 1u] = -b11;
        __syncthreads();
    }

    // 2e. fp16 copy of T into XOR-swizzled [64][64] (single pass: read everything,
    // barrier, then 128-bit swizzled store so in-place fp32 -> fp16 aliasing is safe).
    {
        const uint32_t i = tid >> 2;  // 0..63
        const uint32_t q = tid & 3u;  // 0..3
        const uint32_t j0 = q * 16u;  // 0,16,32,48
        float tmp[16];
#pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) tmp[j] = u.a[i * 65 + j0 + j];
        __syncthreads();
        store_lds128(u.d.t16 + i * 64u + embw::swiz_col64(i, q * 2u + 0u),
                     make_uint4(pk2(tmp[0], tmp[1]), pk2(tmp[2], tmp[3]), pk2(tmp[4], tmp[5]),
                                pk2(tmp[6], tmp[7])));
        store_lds128(u.d.t16 + i * 64u + embw::swiz_col64(i, q * 2u + 1u),
                     make_uint4(pk2(tmp[8], tmp[9]), pk2(tmp[10], tmp[11]), pk2(tmp[12], tmp[13]),
                                pk2(tmp[14], tmp[15])));
    }
    __syncthreads();

    // 2f. WY transforms, one 64-column d pass at a time (B tile [64][64] swizzled).
    Elm* W_base = w_buf + (uint64_t(h) * T + t0) * kHd;
    float* U_base = u_buf + (uint64_t(h) * T + t0) * kHd;
    if (tid < kChunk) {
        s_row[tid] = (tid < L) ? (s_beta[tid] * expf(s_gc[tid])) : 0.0f;
    }
    __syncthreads();

    const Elm* kt_src = kt + (uint64_t(qh) * n_chunks + c) * (kHd * kChunk);
    const Elm* vt_src = vt + (uint64_t(h) * n_chunks + c) * (kHd * kChunk);
    for (uint32_t half = 0; half < 2u; ++half) {
        // W = T @ (beta e^G K)
        __syncthreads();
        {
            const uint32_t dbase = half * 64u;
            for (uint32_t i = tid; i < 64u * 8u; i += 256u) {
                const uint32_t r = i >> 3;
                const uint32_t ch = i & 7u;
                const uint32_t c8 = ch * 8u;
                // Columns >= L must be *zero*, never NaN/inf: the MMA contracts
                // over j and T[i][j] = 0 there, and 0 * NaN would poison the tile.
                const uint4 v = *reinterpret_cast<const uint4*>(
                    kt_src + uint64_t(dbase + r) * kChunk + c8);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
                const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
                const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
                const uint4 pk = make_uint4(
                    pk2((c8 + 0u < L) ? f0.x * s_row[c8 + 0u] : 0.0f,
                        (c8 + 1u < L) ? f0.y * s_row[c8 + 1u] : 0.0f),
                    pk2((c8 + 2u < L) ? f1.x * s_row[c8 + 2u] : 0.0f,
                        (c8 + 3u < L) ? f1.y * s_row[c8 + 3u] : 0.0f),
                    pk2((c8 + 4u < L) ? f2.x * s_row[c8 + 4u] : 0.0f,
                        (c8 + 5u < L) ? f2.y * s_row[c8 + 5u] : 0.0f),
                    pk2((c8 + 6u < L) ? f3.x * s_row[c8 + 6u] : 0.0f,
                        (c8 + 7u < L) ? f3.y * s_row[c8 + 7u] : 0.0f));
                store_lds128(u.d.bt + r * 64u + embw::swiz_col64(r, ch), pk);
            }
        }
        __syncthreads();
        {
            embw::floatx8 c2[2] = {};
            const uint32_t mi = (wave >> 1) * 16u;
            const uint32_t nj = (wave & 1u) * 32u;
            for (uint32_t ks = 0; ks < 4u; ++ks) {
                embw::f16_frag af;
                frag_swiz<64u>(af, u.d.t16, mi, ks, lane);
#pragma unroll
                for (uint32_t b = 0; b < 2u; ++b) {
                    embw::f16_frag bf;
                    frag_swiz<64u>(bf, u.d.bt, nj + b * 16u, ks, lane);
                    c2[b] = embw::mma(af, bf, c2[b]);
                }
            }
#pragma unroll
            for (uint32_t b = 0; b < 2u; ++b) {
#pragma unroll
                for (uint32_t l = 0; l < 8u; ++l) {
                    const uint32_t row = mi + embw::acc_row(lane, l);
                    const uint32_t col = half * 64u + nj + b * 16u + embw::acc_col(lane);
                    if (row < L) W_base[uint64_t(row) * kHd + col] = Elm(c2[b][l]);
                }
            }
        }
        // U = T @ (beta V)
        __syncthreads();
        {
            const uint32_t dbase = half * 64u;
            for (uint32_t i = tid; i < 64u * 8u; i += 256u) {
                const uint32_t r = i >> 3;
                const uint32_t ch = i & 7u;
                const uint32_t c8 = ch * 8u;
                const uint4 v = *reinterpret_cast<const uint4*>(
                    vt_src + uint64_t(dbase + r) * kChunk + c8);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
                const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
                const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
                const uint4 pk = make_uint4(
                    pk2((c8 + 0u < L) ? f0.x * s_beta[c8 + 0u] : 0.0f,
                        (c8 + 1u < L) ? f0.y * s_beta[c8 + 1u] : 0.0f),
                    pk2((c8 + 2u < L) ? f1.x * s_beta[c8 + 2u] : 0.0f,
                        (c8 + 3u < L) ? f1.y * s_beta[c8 + 3u] : 0.0f),
                    pk2((c8 + 4u < L) ? f2.x * s_beta[c8 + 4u] : 0.0f,
                        (c8 + 5u < L) ? f2.y * s_beta[c8 + 5u] : 0.0f),
                    pk2((c8 + 6u < L) ? f3.x * s_beta[c8 + 6u] : 0.0f,
                        (c8 + 7u < L) ? f3.y * s_beta[c8 + 7u] : 0.0f));
                store_lds128(u.d.bt + r * 64u + embw::swiz_col64(r, ch), pk);
            }
        }
        __syncthreads();
        {
            embw::floatx8 c2[2] = {};
            const uint32_t mi = (wave >> 1) * 16u;
            const uint32_t nj = (wave & 1u) * 32u;
            for (uint32_t ks = 0; ks < 4u; ++ks) {
                embw::f16_frag af;
                frag_swiz<64u>(af, u.d.t16, mi, ks, lane);
#pragma unroll
                for (uint32_t b = 0; b < 2u; ++b) {
                    embw::f16_frag bf;
                    frag_swiz<64u>(bf, u.d.bt, nj + b * 16u, ks, lane);
                    c2[b] = embw::mma(af, bf, c2[b]);
                }
            }
#pragma unroll
            for (uint32_t b = 0; b < 2u; ++b) {
#pragma unroll
                for (uint32_t l = 0; l < 8u; ++l) {
                    const uint32_t row = mi + embw::acc_row(lane, l);
                    const uint32_t col = half * 64u + nj + b * 16u + embw::acc_col(lane);
                    if (row < L) U_base[uint64_t(row) * kHd + col] = c2[b][l];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 3 (fast): sequential inter-chunk state scan, WMMA.
// Grid: (n_v, 8), Block: 128 (4 waves). S[128][16] (fp32) lives in VGPR
// accumulators for all chunks (2 accumulators/wave); per chunk:
//   U_eff  = U - W @ S                      [MMA 64x16x128, 2x 64-K halves]
//   o_inter= e^{G} (Q @ S)                  [MMA 64x16x128, 2x 64-K halves]
//   S      = e^{g_last} S + Ks^T @ U_eff     [MMA 128x16x64, 2x 64-K halves]
// LDS: 4.0 (union S^T / U_eff^T) + 16.0 (double-buffered 64x64 W/Q/KsT)
//      + 0.5 (s_gc + s_eg) -> 20.5 KiB
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4) k_gdn_pf_scan(
    const Elm* __restrict__ q_norm, const float* __restrict__ g_buf,
    const Elm* __restrict__ w_buf, float* __restrict__ u_buf, Elm* __restrict__ uet,
    const Elm* __restrict__ kt, float* __restrict__ state, float* __restrict__ o_raw,
    uint32_t T, uint32_t qk_div, bool v_grouped, uint32_t vd, uint32_t n_chunks) {
    static_assert(kHd % 16u == 0u, "k_gdn_pf_scan requires kHd divisible by 16");
    const uint32_t h = blockIdx.x;
    const uint32_t cb = blockIdx.y; // 0..7 -> 16-col V block
    if (h >= vd / kHd || cb >= kHd / 16u) return;
    const uint32_t qh = v_grouped ? (h / qk_div) : (h % qk_div);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5; // 0..3
    const uint32_t v0 = cb * 16u;

    // s_st (steps a-c) and s_ue (steps d-f) have disjoint lifetimes; s_wq is
    // double-buffered so the next K-half stages while the current one MMAs.
    alignas(16) __shared__ union ScanSu {
        alignas(16) Elm st[16][128]; // S^T[v][k] swizzled (4 KiB)
        alignas(16) Elm ue[16][64];  // U_eff^T[v][t] swizzled (2 KiB)
    } s_su;
    alignas(16) __shared__ Elm s_wq[2][64u * 64u]; // 2x W/Q/Ks^T [64][64] (16 KiB)
    __shared__ float s_gc[kChunk];
    __shared__ float s_eg[kChunk];

    // S[k][v] accumulators: a in {0,1} selects K-half [0..63] vs [64..127],
    // wave selects 16-row K-tile within each half (all 4 waves active per half).
    embw::floatx8 S[2] = {};
#pragma unroll
    for (uint32_t a = 0; a < 2u; ++a) {
#pragma unroll
        for (uint32_t l = 0; l < 8u; ++l) {
            const uint32_t k = a * 64u + wave * 16u + embw::acc_row(lane, l);
            const uint32_t v = embw::acc_col(lane);
            S[a][l] = state[(uint64_t(h) * kHd + k) * kHd + v0 + v];
        }
    }

    const Elm* Q_head = q_norm + uint64_t(qh) * T * kHd;
    const Elm* W_head = w_buf + uint64_t(h) * T * kHd;
    float* U_head = u_buf + uint64_t(h) * T * kHd;
    const Elm* KT_head = kt + uint64_t(qh) * n_chunks * (kHd * kChunk);
    Elm* UET_head = uet + uint64_t(h) * n_chunks * (kHd * kChunk);

    for (uint32_t c = 0; c < n_chunks; ++c) {
        const uint32_t t0 = c * kChunk;
        const uint32_t L = (T - t0 < kChunk) ? (T - t0) : kChunk;

        if (tid < kChunk) {
            const float gv = (tid < L) ? g_buf[uint64_t(h) * T + t0 + tid] : 0.0f;
            s_gc[tid] = gv;
            s_eg[tid] = (tid < L) ? expf(gv) : 0.0f;
        }
        // a) fp32 state -> fp16 LDS as swizzled S^T[v][k] (transposed accumulator store).
        const uint32_t vst = opaque_u32(embw::acc_col(lane));
#pragma unroll
        for (uint32_t a = 0; a < 2u; ++a) {
#pragma unroll
            for (uint32_t l = 0; l < 8u; ++l) {
                const uint32_t k = a * 64u + wave * 16u + embw::acc_row(lane, l);
                s_su.st[vst][embw::swiz_elem64(vst, k)] = Elm(S[a][l]);
            }
        }
        const uint32_t tt = 16u * wave;
        // Prefetch step 0 (W, K-half 0) into buffer 0; one barrier publishes
        // s_gc/s_eg/s_su.st and the staged tile for the pipeline below.
        stage_h_to_h_swiz64(s_wq[0], W_head + uint64_t(t0) * kHd, 0u, kChunk, L, tid, 128u);
        __syncthreads();

        // b) U_eff = U - W @ S   and   c) o_inter = e^{G} (Q @ S)
        // Step s computes from s_wq[s&1] while step s+1 stages into the other
        // buffer: one barrier per step instead of two.
        embw::floatx8 c1 = {};
        embw::floatx8 c2 = {};
        // Wave -> t-tile wave (16 tokens), v-tile 0 (16 cols): C[t][v].
#pragma nounroll
        for (uint32_t s = 0; s < 4u; ++s) {
            const uint32_t kh = s & 1u;
            const Elm* cur = s_wq[s & 1u];
#pragma nounroll
            for (uint32_t ks = 0; ks < 4u; ++ks) {
                embw::f16_frag af, bf;
                frag_swiz<64u>(af, cur, tt, ks, lane);
                frag_swiz<128u>(bf, &s_su.st[0][0], 0u, kh * 4u + ks, lane);
                if (s < 2u) {
                    c1 = embw::mma(af, bf, c1);
                } else {
                    c2 = embw::mma(af, bf, c2);
                }
            }
            if (s < 3u) {
                const uint32_t ns = s + 1u;
                const uint32_t npass = ns >> 1; // 0 W, 1 Q
                const uint32_t nkh = ns & 1u;
                const Elm* nsrc = (npass == 0u ? W_head : Q_head) + uint64_t(t0) * kHd;
                stage_h_to_h_swiz64(s_wq[ns & 1u], nsrc, nkh * 64u, kChunk, L, tid, 128u);
            }
            __syncthreads();
        }

        // d) Epilogue A: U_eff -> swizzled fp16 s_su.ue[v][t] tile (+ U_eff^T to global).
        // The pipeline barrier above makes overwriting s_su.st with s_su.ue safe.
        const uint32_t vue = opaque_u32(embw::acc_col(lane));
#pragma unroll
        for (uint32_t l = 0; l < 8u; ++l) {
            const uint32_t t = tt + embw::acc_row(lane, l);
            const uint32_t v = embw::acc_col(lane);
            float ue = 0.0f;
            if (t < L) {
                ue = U_head[uint64_t(t0 + t) * kHd + v0 + v] - c1[l];
            }
            s_su.ue[vue][embw::swiz_elem64(vue, t)] = Elm(ue);
        }
        __syncthreads();
        {
            using v4u32_a16 = uint32_t __attribute__((ext_vector_type(4), aligned(16)));
            const uint32_t v = tid >> 3;  // 0..15
            const uint32_t ch = tid & 7u; // 0..7 (8 halves = 16 bytes)
            const v4u32_a16 u0 =
                *reinterpret_cast<const v4u32_a16*>(&s_su.ue[v][embw::swiz_col64(v, ch)]);
            uint4* out = reinterpret_cast<uint4*>(UET_head + uint64_t(c) * (kHd * kChunk) +
                                                  uint64_t(v0 + v) * kChunk + ch * 8u);
            *out = make_uint4(u0[0], u0[1], u0[2], u0[3]);
        }

        // e) Epilogue B: o_raw[t][v] = e^{G_t} C[t][v] (inter-chunk part only).
        // e^{G_t} was precomputed once per token into s_eg.
#pragma unroll
        for (uint32_t l = 0; l < 8u; ++l) {
            const uint32_t t = tt + embw::acc_row(lane, l);
            const uint32_t v = embw::acc_col(lane);
            if (t < L) {
                o_raw[uint64_t(t0 + t) * vd + uint64_t(h) * kHd + v0 + v] = s_eg[t] * c2[l];
            }
        }

        // f) S *= e^{g_last}, then S += Ks^T @ U_eff in two 64-row K-halves.
        // Precompute expf(g_last - s_gc[t]) once per token (64 expfs instead of 8192).
        const float g_last = s_gc[L - 1u];
        const float egl = expf(g_last);
#pragma unroll
        for (uint32_t a = 0; a < 2u; ++a) {
#pragma unroll
            for (uint32_t l = 0; l < 8u; ++l) S[a][l] *= egl;
        }
        __syncthreads();
        if (tid < kChunk) {
            s_gc[tid] = (tid < L) ? expf(g_last - s_gc[tid]) : 0.0f;
        }
        __syncthreads();
        const Elm* kt_src = KT_head + uint64_t(c) * (kHd * kChunk);
        stage_k_scale_swiz64(s_wq[0], kt_src, s_gc, L, tid, 128u);
        __syncthreads();
#pragma unroll
        for (uint32_t kh = 0; kh < 2u; ++kh) {
#pragma nounroll
            for (uint32_t ks = 0; ks < 4u; ++ks) {
                embw::f16_frag af, bf;
                frag_swiz<64u>(af, s_wq[kh & 1u], wave * 16u, ks, lane);
                frag_swiz<64u>(bf, &s_su.ue[0][0], 0u, ks, lane);
                S[kh] = embw::mma(af, bf, S[kh]);
            }
            if (kh == 0u) {
                stage_k_scale_swiz64(s_wq[1], kt_src + uint64_t(64u) * kChunk, s_gc, L, tid, 128u);
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (uint32_t a = 0; a < 2u; ++a) {
#pragma unroll
        for (uint32_t l = 0; l < 8u; ++l) {
            const uint32_t k = a * 64u + wave * 16u + embw::acc_row(lane, l);
            const uint32_t v = embw::acc_col(lane);
            state[(uint64_t(h) * kHd + k) * kHd + v0 + v] = S[a][l];
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 4 (fast): intra-chunk output + fused gated RMSNorm.
//   P = tril((Q @ K^T) e^{G_i - G_j}) [WMMA], o = o_inter + P @ U_eff [WMMA],
//   then o = norm_w * rms(o) * sigmoid(z) in the epilogue (one wave owns all
//   128 output columns of a token, so the per-head norm is a 16-lane reduction).
// Grid: (n_chunks, n_v), Block: 128 (4 waves)
// LDS: one 16 KiB union: 64x32 Q/K pass (8 KiB) overlapped with 64x64 P +
// 64x64 U_eff^T N-half (16 KiB) -> peak 16 KiB (2x+ WGs/CU on 64 KiB LDS).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4) k_gdn_pf_out(
    const Elm* __restrict__ q_norm, const Elm* __restrict__ k_norm,
    const float* __restrict__ g_buf, const Elm* __restrict__ uet, const float* __restrict__ o_raw,
    const float* __restrict__ z, const float* __restrict__ norm_w, float* __restrict__ o,
    uint32_t T, uint32_t qk_div, bool v_grouped, uint32_t vd, uint32_t n_chunks, float norm_eps) {
    const uint32_t h = blockIdx.x; // head-fastest (see k_gdn_pf_intra)
    const uint32_t c = blockIdx.y;
    if (h >= vd / kHd || c >= n_chunks) return;
    const uint32_t qh = v_grouped ? (h / qk_div) : (h % qk_div);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5; // 0..3

    const uint32_t t0 = c * kChunk;
    const uint32_t L = (T - t0 < kChunk) ? (T - t0) : kChunk;

    struct QkPass {
        alignas(16) Elm q[kChunk * 32u];
        alignas(16) Elm k[kChunk * 32u];
    };
    struct PuTiles {
        alignas(16) Elm p[kChunk * 64u]; // P [64][64] swizzled (8 KiB)
        alignas(16) Elm u[64u * 64u];    // U_eff^T N-half [64][64] swizzled (8 KiB)
    };
    alignas(16) __shared__ union OutSmem {
        QkPass qk;    // 8 KiB (phase 4a)
        PuTiles pu;   // 16 KiB (phases 4b/4c)
    } s_out;

    const Elm* Q_chunk = q_norm + (uint64_t(qh) * T + t0) * kHd;
    const Elm* K_chunk = k_norm + (uint64_t(qh) * T + t0) * kHd;

    // 4a. P = tril((Q @ K^T) e^{dG}) via WMMA, K blocked in four 32-wide passes.
    embw::floatx8 acc[4] = {};
    {
        const uint32_t mi = wave * 16u;
#pragma nounroll
        for (uint32_t pass = 0; pass < 4u; ++pass) {
            stage_h_to_h_swiz32(s_out.qk.q, Q_chunk, pass * 32u, kChunk, L, tid, 128u);
            stage_h_to_h_swiz32(s_out.qk.k, K_chunk, pass * 32u, kChunk, L, tid, 128u);
            __syncthreads();
#pragma nounroll
            for (uint32_t ks = 0; ks < 2u; ++ks) {
                embw::f16_frag af;
                frag_swiz32(af, s_out.qk.q, mi, ks, lane);
#pragma unroll
                for (uint32_t b = 0; b < 4u; ++b) {
                    embw::f16_frag bf;
                    frag_swiz32(bf, s_out.qk.k, b * 16u, ks, lane);
                    acc[b] = embw::mma(af, bf, acc[b]);
                    sched_barrier_op();
                }
            }
            __syncthreads();
        }
    }

    // 4b. s_out.pu.p[i][j] = (j <= i) ? e^{G_i - G_j} C[i][j] : 0
    {
        const uint32_t mi = wave * 16u;
        const uint64_t g_off = uint64_t(h) * T + t0;
        float gr[8];
#pragma unroll
        for (uint32_t l = 0; l < 8u; ++l) {
            const uint32_t row = mi + embw::acc_row(lane, l);
            gr[l] = (row < L) ? g_buf[g_off + row] : 0.0f;
        }
        float gc[4];
#pragma unroll
        for (uint32_t b = 0; b < 4u; ++b) {
            const uint32_t col = b * 16u + embw::acc_col(lane);
            gc[b] = (col < L) ? g_buf[g_off + col] : 0.0f;
        }
#pragma unroll
        for (uint32_t b = 0; b < 4u; ++b) {
#pragma unroll
            for (uint32_t l = 0; l < 8u; ++l) {
                const uint32_t row = mi + embw::acc_row(lane, l);
                const uint32_t col = b * 16u + embw::acc_col(lane);
                float val = 0.0f;
                if (row < L && col <= row) {
                    val = expf(gr[l] - gc[b]) * acc[b][l];
                }
                s_out.pu.p[row * 64u + embw::swiz_elem64(row, col)] = Elm(val);
            }
        }
    }

    // 4c. O = o_inter + P @ U_eff, N blocked in two 64-column halves.
    const Elm* ue_src = uet + (uint64_t(h) * n_chunks + c) * (kHd * kChunk);
    embw::floatx8 oacc[8] = {};
    const uint32_t mi = wave * 16u;
#pragma unroll
    for (uint32_t half = 0; half < 2u; ++half) {
        // Stage the half's 64 U_eff^T rows [v = half*64 ..][t = 0..63].
        for (uint32_t i = tid; i < 64u * 8u; i += 128u) {
            const uint32_t r = i >> 3;
            const uint32_t ch = i & 7u;
            const uint4 v = *reinterpret_cast<const uint4*>(
                ue_src + uint64_t(half * 64u + r) * kChunk + ch * 8u);
            store_lds128(s_out.pu.u + r * 64u + embw::swiz_col64(r, ch), v);
        }
        // The barrier publishes both the 4b P writes and this U tile.
        __syncthreads();
#pragma nounroll
        for (uint32_t ks = 0; ks < 4u; ++ks) {
            embw::f16_frag af;
            frag_swiz<64u>(af, s_out.pu.p, mi, ks, lane);
#pragma unroll
            for (uint32_t a = 0; a < 4u; ++a) {
                embw::f16_frag bf;
                frag_swiz<64u>(bf, s_out.pu.u, a * 16u, ks, lane);
                oacc[half * 4u + a] = embw::mma(af, bf, oacc[half * 4u + a]);
                sched_barrier_op();
            }
        }
        if (half == 0u) __syncthreads();
    }

    // Epilogue: o = w * rms(o_inter + P U) * sigmoid(z), norm over all 128 cols.
    const uint32_t col = embw::acc_col(lane);
    float nw[8];
#pragma unroll
    for (uint32_t a = 0; a < 8u; ++a) {
        nw[a] = norm_w[a * 16u + col];
    }
#pragma unroll
    for (uint32_t l = 0; l < 8u; ++l) {
        const uint32_t t = t0 + mi + embw::acc_row(lane, l);
        float s = 0.0f;
        if (t < T) {
#pragma unroll
            for (uint32_t a = 0; a < 8u; ++a) {
                const uint32_t d = a * 16u + col;
                const uint64_t idx = uint64_t(t) * vd + uint64_t(h) * kHd + d;
                const float v = o_raw[idx] + oacc[a][l];
                oacc[a][l] = v;
                s += v * v;
                if ((a & 1u) == 1u) sched_barrier_op();
            }
        }
        s += __shfl_xor(s, 8, 16);
        s += __shfl_xor(s, 4, 16);
        s += __shfl_xor(s, 2, 16);
        s += __shfl_xor(s, 1, 16);
        if (t < T) {
            const float inv = rsqrtf(s * (1.0f / 128.0f) + norm_eps);
#pragma unroll
            for (uint32_t a = 0; a < 8u; ++a) {
                const uint32_t d = a * 16u + col;
                const uint64_t idx = uint64_t(t) * vd + uint64_t(h) * kHd + d;
                o[idx] = oacc[a][l] * inv * nw[a] * embdev::sigmoid_f32(z[idx]);
                if ((a & 1u) == 1u) sched_barrier_op();
            }
        }
        sched_barrier_op();
    }
}

// ---------------------------------------------------------------------------
// Stage 1a (fp32 reference path): Conv1d + SiLU + L2-norm for Q and K
// -> head-major [n_qk][T][128]
// Grid: (T, n_qk), Block: 128
// ---------------------------------------------------------------------------
__global__ void k_gdn_prefill_prep_qk(const float* __restrict__ qkv_pre,
                                      const float* __restrict__ conv_hist,
                                      const float* __restrict__ w_conv,
                                      float* __restrict__ q_norm,
                                      float* __restrict__ k_norm,
                                      uint32_t T, uint32_t kd, uint32_t cd, float l2_eps) {
    const uint32_t t = blockIdx.x;
    const uint32_t qh = blockIdx.y;
    if (t >= T || qh >= kd / kHd) return;
    const uint32_t d = threadIdx.x; // 0..127

    const uint32_t ch_q = qh * kHd + d;
    const uint32_t ch_k = kd + qh * kHd + d;

    const float4 wq = reinterpret_cast<const float4*>(w_conv)[ch_q];
    const float4 wk = reinterpret_cast<const float4*>(w_conv)[ch_k];

    float sq = 0.0f;
    float sk = 0.0f;
    if (t >= 3u) {
        const float* p0 = qkv_pre + uint64_t(t - 3u) * cd;
        const float* p1 = p0 + cd;
        const float* p2 = p1 + cd;
        const float* p3 = p2 + cd;
        sq = fmaf(wq.x, p0[ch_q], fmaf(wq.y, p1[ch_q], fmaf(wq.z, p2[ch_q], wq.w * p3[ch_q])));
        sk = fmaf(wk.x, p0[ch_k], fmaf(wk.y, p1[ch_k], fmaf(wk.z, p2[ch_k], wk.w * p3[ch_k])));
    } else {
        const float wqa[4] = {wq.x, wq.y, wq.z, wq.w};
        const float wka[4] = {wk.x, wk.y, wk.z, wk.w};
#pragma unroll
        for (uint32_t tap = 0; tap < kConvK; ++tap) {
            const int64_t p = int64_t(t) + int64_t(tap) - 3;
            sq = fmaf(wqa[tap], read_conv_elem(conv_hist, qkv_pre, p, ch_q, cd), sq);
            sk = fmaf(wka[tap], read_conv_elem(conv_hist, qkv_pre, p, ch_k, cd), sk);
        }
    }
    const float yq = embdev::silu_f32(sq);
    const float yk = embdev::silu_f32(sk);

    __shared__ float s_wq[4];
    __shared__ float s_wk[4];
    const float wq_s = wave_sum(yq * yq);
    const float wk_s = wave_sum(yk * yk);
    if ((d & 31u) == 0u) {
        s_wq[d >> 5] = wq_s;
        s_wk[d >> 5] = wk_s;
    }
    __syncthreads();
    const float sum_q = (s_wq[0] + s_wq[1]) + (s_wq[2] + s_wq[3]);
    const float sum_k = (s_wk[0] + s_wk[1]) + (s_wk[2] + s_wk[3]);

    const uint64_t out_idx = (uint64_t(qh) * T + t) * kHd + d;
    q_norm[out_idx] = (yq * rsqrtf(sum_q + l2_eps)) * kQScale;
    k_norm[out_idx] = yk * rsqrtf(sum_k + l2_eps);
}

// ---------------------------------------------------------------------------
// Stage 1b (fp32 reference path): Conv1d + SiLU for V -> [n_v][T][128],
// plus g & beta -> [n_v][T]
// Grid: (T, n_v), Block: 128
// ---------------------------------------------------------------------------
__global__ void k_gdn_prefill_prep_vg(const float* __restrict__ qkv_pre,
                                      const float* __restrict__ conv_hist,
                                      const float* __restrict__ w_conv,
                                      const float* __restrict__ a,
                                      const float* __restrict__ b,
                                      const float* __restrict__ ssm_a,
                                      const float* __restrict__ dt_bias,
                                      float* __restrict__ v_post,
                                      float* __restrict__ g_buf,
                                      float* __restrict__ beta_buf,
                                      uint32_t T, uint32_t kd, uint32_t n_v, uint32_t cd) {
    const uint32_t t = blockIdx.x;
    const uint32_t h = blockIdx.y;
    if (t >= T || h >= n_v) return;
    const uint32_t d = threadIdx.x; // 0..127

    const uint32_t ch_v = 2u * kd + h * kHd + d;
    const float4 wv = reinterpret_cast<const float4*>(w_conv)[ch_v];
    float sv = 0.0f;
    if (t >= 3u) {
        const float* p0 = qkv_pre + uint64_t(t - 3u) * cd + ch_v;
        sv = fmaf(wv.x, p0[0], fmaf(wv.y, p0[cd], fmaf(wv.z, p0[2u * cd], wv.w * p0[3u * cd])));
    } else {
        const float wva[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (uint32_t tap = 0; tap < kConvK; ++tap) {
            const int64_t p = int64_t(t) + int64_t(tap) - 3;
            sv = fmaf(wva[tap], read_conv_elem(conv_hist, qkv_pre, p, ch_v, cd), sv);
        }
    }
    v_post[(uint64_t(h) * T + t) * kHd + d] = embdev::silu_f32(sv);

    if (d == 0u) {
        const uint64_t idx = uint64_t(h) * T + t;
        g_buf[idx] = ssm_a[h] * softplus_f32(a[uint64_t(t) * n_v + h] + dt_bias[h]);
        beta_buf[idx] = embdev::sigmoid_f32(b[uint64_t(t) * n_v + h]);
    }
}

// ---------------------------------------------------------------------------
// Stage 1c: Advance conv_hist[3][conv_dim] in-place after prep kernels drain
// ---------------------------------------------------------------------------
__global__ void k_gdn_prefill_hist_advance(float* __restrict__ conv_hist,
                                           const float* __restrict__ qkv_pre,
                                           uint32_t T, uint32_t cd) {
    if (uint64_t(blockIdx.x) * blockDim.x >= cd) return;
    const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= cd) return;
    const float w0 = read_conv_elem(conv_hist, qkv_pre, int64_t(T) - 3, ch, cd);
    const float w1 = read_conv_elem(conv_hist, qkv_pre, int64_t(T) - 2, ch, cd);
    const float w2 = read_conv_elem(conv_hist, qkv_pre, int64_t(T) - 1, ch, cd);
    conv_hist[0 * cd + ch] = w0;
    conv_hist[1 * cd + ch] = w1;
    conv_hist[2 * cd + ch] = w2;
}

// ---------------------------------------------------------------------------
// Stage 2 (fp32 reference path): Parallel intra-chunk UT/WY transform
//   Computes chunk-local g_cum (in-place in g_buf), A = I + tril(beta * exp(dG) * K K^T),
//   T_mat = A^{-1} via 2-level blocked inversion, W = T_mat @ (diag(beta * exp(G)) K),
//   and U = T_mat @ (diag(beta) V) (U overwrites v_post in-place).
// Grid: (n_chunks, n_v), Block: 256
// LDS: ~25.9 KiB (2 WGs/CU)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2) void k_gdn_prefill_intra_chunk(
    const float* __restrict__ k_norm,   // [n_qk][T][128]
    float* __restrict__ g_buf,          // [n_v][T] (in: g_t, out: chunk-local g_cum)
    const float* __restrict__ beta_buf, // [n_v][T]
    float* __restrict__ w_buf,          // [n_v][T][128] (out: W)
    float* __restrict__ u_buf,          // [n_v][T][128] (in: V, out: U)
    uint32_t T, uint32_t qk_div, bool v_grouped) {
    const uint32_t c = blockIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t t0 = c * kChunk;
    if (t0 >= T) return;
    const uint32_t qh = v_grouped ? (h / qk_div) : (h % qk_div);
    const uint32_t tid = threadIdx.x;

    const uint32_t L = (T - t0 < kChunk) ? (T - t0) : kChunk;

    __shared__ float s_gc[kChunk];
    __shared__ float s_beta[kChunk];
    __shared__ float s_row[kChunk];
    __shared__ float s_A[kChunk][kChunk + 1];
    __shared__ float s_tile[kChunk][33];

    // 2a. Load g & beta, compute deterministic prefix sum g_cum inside chunk.
    const uint64_t g_off = uint64_t(h) * T + t0;
    if (tid < kChunk) {
        s_gc[tid] = (tid < L) ? g_buf[g_off + tid] : 0.0f;
        s_beta[tid] = (tid < L) ? beta_buf[g_off + tid] : 0.0f;
    }
    __syncthreads();
    if (tid == 0u) {
        float run = 0.0f;
        for (uint32_t i = 0; i < L; ++i) {
            run += s_gc[i];
            s_gc[i] = run;
        }
    }
    __syncthreads();
    if (tid < L) {
        g_buf[g_off + tid] = s_gc[tid];
    }

    // 2b. 4x4 register-blocked strictly lower-triangular K @ K^T into s_A[64][65].
    const uint32_t ri = (tid >> 4) * 4u;
    const uint32_t ci = (tid & 15u) * 4u;
    const bool tile_active = (ri < L) && (ci < ri + 3u);
    float acc[4][4];
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i)
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) acc[i][j] = 0.0f;

    const float* K_base = k_norm + (uint64_t(qh) * T + t0) * kHd;
    const uint32_t ld_r0 = (tid >> 3) * 2u; // 0..62 (2 rows per thread)
    const uint32_t ld_c4 = (tid & 7u) * 4u; // 0..28 (1 float4 = 4 floats per thread)

    for (uint32_t d0 = 0; d0 < kHd; d0 += 32u) {
#pragma unroll
        for (uint32_t dr = 0; dr < 2u; ++dr) {
            const uint32_t r = ld_r0 + dr;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r < L) {
                v = *reinterpret_cast<const float4*>(K_base + uint64_t(r) * kHd + d0 + ld_c4);
            }
            s_tile[r][ld_c4 + 0u] = v.x;
            s_tile[r][ld_c4 + 1u] = v.y;
            s_tile[r][ld_c4 + 2u] = v.z;
            s_tile[r][ld_c4 + 3u] = v.w;
        }
        __syncthreads();

        if (tile_active) {
            for (uint32_t d = 0; d < 32u; ++d) {
                const float ki0 = s_tile[ri + 0u][d];
                const float ki1 = s_tile[ri + 1u][d];
                const float ki2 = s_tile[ri + 2u][d];
                const float ki3 = s_tile[ri + 3u][d];
                const float kj0 = s_tile[ci + 0u][d];
                const float kj1 = s_tile[ci + 1u][d];
                const float kj2 = s_tile[ci + 2u][d];
                const float kj3 = s_tile[ci + 3u][d];
                acc[0][0] = fmaf(ki0, kj0, acc[0][0]);
                acc[0][1] = fmaf(ki0, kj1, acc[0][1]);
                acc[0][2] = fmaf(ki0, kj2, acc[0][2]);
                acc[0][3] = fmaf(ki0, kj3, acc[0][3]);
                acc[1][0] = fmaf(ki1, kj0, acc[1][0]);
                acc[1][1] = fmaf(ki1, kj1, acc[1][1]);
                acc[1][2] = fmaf(ki1, kj2, acc[1][2]);
                acc[1][3] = fmaf(ki1, kj3, acc[1][3]);
                acc[2][0] = fmaf(ki2, kj0, acc[2][0]);
                acc[2][1] = fmaf(ki2, kj1, acc[2][1]);
                acc[2][2] = fmaf(ki2, kj2, acc[2][2]);
                acc[2][3] = fmaf(ki2, kj3, acc[2][3]);
                acc[3][0] = fmaf(ki3, kj0, acc[3][0]);
                acc[3][1] = fmaf(ki3, kj1, acc[3][1]);
                acc[3][2] = fmaf(ki3, kj2, acc[3][2]);
                acc[3][3] = fmaf(ki3, kj3, acc[3][3]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t row = ri + i;
        const float b_i = (row < L) ? s_beta[row] : 0.0f;
        const float g_i = (row < L) ? s_gc[row] : 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            const uint32_t col = ci + j;
            float val = 0.0f;
            if (row == col) {
                val = 1.0f;
            } else if (row < L && col < row) {
                val = b_i * expf(g_i - s_gc[col]) * acc[i][j];
            }
            s_A[row][col] = val;
        }
    }
    __syncthreads();

    // 2c. 2-level blocked unit lower-triangular inversion: s_A <- A^{-1}.
    {
        const uint32_t blk = tid >> 4;  // 0..3 for tid < 64
        const uint32_t j = tid & 15u;   // 0..15
        const uint32_t base = blk * 16u;
        for (uint32_t i = 1u; i < 16u; ++i) {
            if (tid < 64u && j < i) {
                s_row[tid] = s_A[base + i][base + j];
            }
            __syncthreads();
            if (tid < 64u && j < i) {
                float sum = -s_row[tid];
                for (uint32_t m = j + 1u; m < i; ++m) {
                    sum = fmaf(-s_row[base + m], s_A[base + m][base + j], sum);
                }
                s_A[base + i][base + j] = sum;
            }
            __syncthreads();
        }
    }

    // Step 2: Two off-diagonal 16x16 blocks T10 = -T11 @ (A10 @ T00) and T32 = -T33 @ (A32 @ T22).
    {
        const uint32_t r = tid >> 4; // 0..15
        const uint32_t c16 = tid & 15u;
        float m10 = s_A[16u + r][c16];
        float m32 = s_A[48u + r][32u + c16];
        for (uint32_t k = c16 + 1u; k < 16u; ++k) {
            m10 = fmaf(s_A[16u + r][k], s_A[k][c16], m10);
            m32 = fmaf(s_A[48u + r][32u + k], s_A[32u + k][32u + c16], m32);
        }
        s_tile[r][c16] = m10;
        s_tile[16u + r][c16] = m32;
        __syncthreads();

        float t10 = s_tile[r][c16];
        float t32 = s_tile[16u + r][c16];
        for (uint32_t k = 0; k < r; ++k) {
            t10 = fmaf(s_A[16u + r][16u + k], s_tile[k][c16], t10);
            t32 = fmaf(s_A[48u + r][48u + k], s_tile[16u + k][c16], t32);
        }
        s_A[16u + r][c16] = -t10;
        s_A[48u + r][32u + c16] = -t32;
        __syncthreads();
    }

    // Step 3: Bottom-left 32x32 block T_bl = -T_br @ (A_bl @ T_tl) (2x2 per thread).
    if (L > 32u) {
        const uint32_t r0 = (tid >> 4) * 2u;  // 0..30
        const uint32_t c0 = (tid & 15u) * 2u; // 0..30
        float m00 = s_A[32u + r0 + 0u][c0 + 0u];
        float m01 = s_A[32u + r0 + 0u][c0 + 1u];
        float m10 = s_A[32u + r0 + 1u][c0 + 0u];
        float m11 = s_A[32u + r0 + 1u][c0 + 1u];
        m00 = fmaf(s_A[32u + r0 + 0u][c0 + 1u], s_A[c0 + 1u][c0 + 0u], m00);
        m10 = fmaf(s_A[32u + r0 + 1u][c0 + 1u], s_A[c0 + 1u][c0 + 0u], m10);
        for (uint32_t k = c0 + 2u; k < 32u; ++k) {
            const float a0 = s_A[32u + r0 + 0u][k];
            const float a1 = s_A[32u + r0 + 1u][k];
            const float t0 = s_A[k][c0 + 0u];
            const float t1 = s_A[k][c0 + 1u];
            m00 = fmaf(a0, t0, m00);
            m01 = fmaf(a0, t1, m01);
            m10 = fmaf(a1, t0, m10);
            m11 = fmaf(a1, t1, m11);
        }
        s_tile[r0 + 0u][c0 + 0u] = m00;
        s_tile[r0 + 0u][c0 + 1u] = m01;
        s_tile[r0 + 1u][c0 + 0u] = m10;
        s_tile[r0 + 1u][c0 + 1u] = m11;
        __syncthreads();

        float b00 = s_tile[r0 + 0u][c0 + 0u];
        float b01 = s_tile[r0 + 0u][c0 + 1u];
        float b10 = s_tile[r0 + 1u][c0 + 0u];
        float b11 = s_tile[r0 + 1u][c0 + 1u];
        for (uint32_t k = 0; k < r0; ++k) {
            const float tr0 = s_A[32u + r0 + 0u][32u + k];
            const float tr1 = s_A[32u + r0 + 1u][32u + k];
            const float mk0 = s_tile[k][c0 + 0u];
            const float mk1 = s_tile[k][c0 + 1u];
            b00 = fmaf(tr0, mk0, b00);
            b01 = fmaf(tr0, mk1, b01);
            b10 = fmaf(tr1, mk0, b10);
            b11 = fmaf(tr1, mk1, b11);
        }
        {
            const float tr10 = s_A[32u + r0 + 1u][32u + r0];
            b10 = fmaf(tr10, s_tile[r0][c0 + 0u], b10);
            b11 = fmaf(tr10, s_tile[r0][c0 + 1u], b11);
        }
        s_A[32u + r0 + 0u][c0 + 0u] = -b00;
        s_A[32u + r0 + 0u][c0 + 1u] = -b01;
        s_A[32u + r0 + 1u][c0 + 0u] = -b10;
        s_A[32u + r0 + 1u][c0 + 1u] = -b11;
        __syncthreads();
    }

    // 2d. 2x4 register-blocked W = T @ (diag(beta*exp(G)) K) and U = T @ (diag(beta) V).
    float* W_base = w_buf + (uint64_t(h) * T + t0) * kHd;
    float* U_base = u_buf + (uint64_t(h) * T + t0) * kHd;
    const uint32_t out_r0 = (tid >> 3) * 2u; // 0..62
    const uint32_t out_c0 = (tid & 7u) * 4u; // 0..28

    if (tid < kChunk) {
        s_row[tid] = (tid < L) ? (s_beta[tid] * expf(s_gc[tid])) : 0.0f;
    }
    __syncthreads();

    for (uint32_t d0 = 0; d0 < kHd; d0 += 32u) {
#pragma unroll
        for (uint32_t dr = 0; dr < 2u; ++dr) {
            const uint32_t r = ld_r0 + dr;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r < L) {
                const float sc = s_row[r];
                v = *reinterpret_cast<const float4*>(K_base + uint64_t(r) * kHd + d0 + ld_c4);
                v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc;
            }
            s_tile[r][ld_c4 + 0u] = v.x;
            s_tile[r][ld_c4 + 1u] = v.y;
            s_tile[r][ld_c4 + 2u] = v.z;
            s_tile[r][ld_c4 + 3u] = v.w;
        }
        __syncthreads();

        if (out_r0 < L) {
            const uint32_t r0 = out_r0;
            const uint32_t r1 = out_r0 + 1u;
            float s00 = s_tile[r0][out_c0 + 0u], s01 = s_tile[r0][out_c0 + 1u],
                  s02 = s_tile[r0][out_c0 + 2u], s03 = s_tile[r0][out_c0 + 3u];
            float s10 = s_tile[r1][out_c0 + 0u], s11 = s_tile[r1][out_c0 + 1u],
                  s12 = s_tile[r1][out_c0 + 2u], s13 = s_tile[r1][out_c0 + 3u];
            for (uint32_t j = 0; j < r0; ++j) {
                const float t0 = s_A[r0][j];
                const float t1 = s_A[r1][j];
                const float x0 = s_tile[j][out_c0 + 0u];
                const float x1 = s_tile[j][out_c0 + 1u];
                const float x2 = s_tile[j][out_c0 + 2u];
                const float x3 = s_tile[j][out_c0 + 3u];
                s00 = fmaf(t0, x0, s00); s01 = fmaf(t0, x1, s01);
                s02 = fmaf(t0, x2, s02); s03 = fmaf(t0, x3, s03);
                s10 = fmaf(t1, x0, s10); s11 = fmaf(t1, x1, s11);
                s12 = fmaf(t1, x2, s12); s13 = fmaf(t1, x3, s13);
            }
            *reinterpret_cast<float4*>(W_base + uint64_t(r0) * kHd + d0 + out_c0) =
                make_float4(s00, s01, s02, s03);
            if (r1 < L) {
                const float t10 = s_A[r1][r0];
                s10 = fmaf(t10, s_tile[r0][out_c0 + 0u], s10);
                s11 = fmaf(t10, s_tile[r0][out_c0 + 1u], s11);
                s12 = fmaf(t10, s_tile[r0][out_c0 + 2u], s12);
                s13 = fmaf(t10, s_tile[r0][out_c0 + 3u], s13);
                *reinterpret_cast<float4*>(W_base + uint64_t(r1) * kHd + d0 + out_c0) =
                    make_float4(s10, s11, s12, s13);
            }
        }
        __syncthreads();

        for (uint32_t dr = 0; dr < 2u; ++dr) {
            const uint32_t r = ld_r0 + dr;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r < L) {
                const float sc = s_beta[r];
                v = *reinterpret_cast<const float4*>(U_base + uint64_t(r) * kHd + d0 + ld_c4);
                v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc;
            }
            s_tile[r][ld_c4 + 0u] = v.x;
            s_tile[r][ld_c4 + 1u] = v.y;
            s_tile[r][ld_c4 + 2u] = v.z;
            s_tile[r][ld_c4 + 3u] = v.w;
        }
        __syncthreads();

        if (out_r0 < L) {
            const uint32_t r0 = out_r0;
            const uint32_t r1 = out_r0 + 1u;
            float s00 = s_tile[r0][out_c0 + 0u], s01 = s_tile[r0][out_c0 + 1u],
                  s02 = s_tile[r0][out_c0 + 2u], s03 = s_tile[r0][out_c0 + 3u];
            float s10 = s_tile[r1][out_c0 + 0u], s11 = s_tile[r1][out_c0 + 1u],
                  s12 = s_tile[r1][out_c0 + 2u], s13 = s_tile[r1][out_c0 + 3u];
            for (uint32_t j = 0; j < r0; ++j) {
                const float t0 = s_A[r0][j];
                const float t1 = s_A[r1][j];
                const float x0 = s_tile[j][out_c0 + 0u];
                const float x1 = s_tile[j][out_c0 + 1u];
                const float x2 = s_tile[j][out_c0 + 2u];
                const float x3 = s_tile[j][out_c0 + 3u];
                s00 = fmaf(t0, x0, s00); s01 = fmaf(t0, x1, s01);
                s02 = fmaf(t0, x2, s02); s03 = fmaf(t0, x3, s03);
                s10 = fmaf(t1, x0, s10); s11 = fmaf(t1, x1, s11);
                s12 = fmaf(t1, x2, s12); s13 = fmaf(t1, x3, s13);
            }
            *reinterpret_cast<float4*>(U_base + uint64_t(r0) * kHd + d0 + out_c0) =
                make_float4(s00, s01, s02, s03);
            if (r1 < L) {
                const float t10 = s_A[r1][r0];
                s10 = fmaf(t10, s_tile[r0][out_c0 + 0u], s10);
                s11 = fmaf(t10, s_tile[r0][out_c0 + 1u], s11);
                s12 = fmaf(t10, s_tile[r0][out_c0 + 2u], s12);
                s13 = fmaf(t10, s_tile[r0][out_c0 + 3u], s13);
                *reinterpret_cast<float4*>(U_base + uint64_t(r1) * kHd + d0 + out_c0) =
                    make_float4(s10, s11, s12, s13);
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Stage 3 (fp32 reference path): Sequential inter-chunk state scan per
// (V head, 32-col state block). S[128][32] in registers, 16-token
// micro-batches, float4 loads, 4-way token ILP, half-wave shuffle reduce.
// Grid: (n_v, 4), Block: 128
// LDS: ~25.5 KiB (2 WGs/CU)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128, 2) void k_gdn_prefill_state_scan(
    const float* __restrict__ q_norm, // [n_qk][T][128]
    const float* __restrict__ k_norm, // [n_qk][T][128]
    const float* __restrict__ g_buf,  // [n_v][T] (chunk-local g_cum)
    const float* __restrict__ w_buf,  // [n_v][T][128]
    float* __restrict__ u_buf,        // [n_v][T][128] (in: U, out: U_eff)
    float* __restrict__ state,        // [n_v][128][128] (in/out)
    float* __restrict__ o_raw,        // [T][vd] (out: inter-chunk part)
    uint32_t T, uint32_t qk_div, bool v_grouped, uint32_t vd) {
    const uint32_t h = blockIdx.x;
    const uint32_t cb = blockIdx.y; // 0..3
    if (h >= vd / kHd || cb >= 4u) return;
    const uint32_t qh = v_grouped ? (h / qk_div) : (h % qk_div);
    const uint32_t tid = threadIdx.x; // 0..127
    const uint32_t tx = tid & 15u;    // col-pair index (owns col0 = tx, col1 = tx + 16)
    const uint32_t ty = tid >> 4;     // 0..7 -> rows ty*16 .. ty*16+15
    const uint32_t wave = tid >> 5;   // 0..3 (pairs ty=2*wave and 2*wave+1)
    const uint32_t col0 = cb * 32u + tx;
    const uint32_t col1 = col0 + 16u;
    const uint32_t rs = ty * 16u;

    __shared__ float s_gc[kChunk];
    __shared__ float s_u[kChunk][33];   // 8.5 KiB: U_eff for this chunk's 32 cols
    __shared__ float s_x[16][kHd + 1];  // 8.2 KiB: 16-token strip of W, Q, or scaled K
    __shared__ float s_red[4][16][33];  // 8.5 KiB: [wave][di][col32]

    float* st_ptr0 = state + (uint64_t(h) * kHd + rs) * kHd + col0;
    float* st_ptr1 = st_ptr0 + 16u;
    float S0[16];
    float S1[16];
#pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) {
        S0[j] = st_ptr0[uint64_t(j) * kHd];
        S1[j] = st_ptr1[uint64_t(j) * kHd];
    }

    const uint32_t n_chunks = (T + kChunk - 1u) / kChunk;
    const float* Q_head = q_norm + uint64_t(qh) * T * kHd;
    const float* K_head = k_norm + uint64_t(qh) * T * kHd;
    const float* W_head = w_buf + uint64_t(h) * T * kHd;
    float* U_head = u_buf + uint64_t(h) * T * kHd;
    const float* G_head = g_buf + uint64_t(h) * T;

    // 128 threads load 16 x 128 floats = 512 float4s -> 4 float4s per thread.
    const uint32_t ld_r0 = (tid >> 5) * 4u;  // 0, 4, 8, 12
    const uint32_t ld_c4 = (tid & 31u) * 4u; // 0..124

    for (uint32_t c = 0; c < n_chunks; ++c) {
        const uint32_t t0 = c * kChunk;
        const uint32_t L = (T - t0 < kChunk) ? (T - t0) : kChunk;

        if (tid < L) {
            s_gc[tid] = G_head[t0 + tid];
        }
        __syncthreads();
        const float g_last = s_gc[L - 1u];

        // Process tokens in 16-token micro-batches for W @ S and Q @ S.
        for (uint32_t i0 = 0; i0 < L; i0 += 16u) {
            const uint32_t ni = (L - i0 < 16u) ? (L - i0) : 16u;

            // --- Part A: U_eff = U - W @ S ---
#pragma unroll
            for (uint32_t dr = 0; dr < 4u; ++dr) {
                const uint32_t r = ld_r0 + dr;
                if (r < ni) {
                    const float4 v = *reinterpret_cast<const float4*>(
                        W_head + uint64_t(t0 + i0 + r) * kHd + ld_c4);
                    s_x[r][ld_c4 + 0u] = v.x;
                    s_x[r][ld_c4 + 1u] = v.y;
                    s_x[r][ld_c4 + 2u] = v.z;
                    s_x[r][ld_c4 + 3u] = v.w;
                }
            }
            __syncthreads();

            for (uint32_t di = 0; di < ni; di += 4u) {
                const uint32_t rem = ni - di;
                if (rem >= 4u) {
                    float p00 = 0.0f, p10 = 0.0f, p20 = 0.0f, p30 = 0.0f;
                    float p01 = 0.0f, p11 = 0.0f, p21 = 0.0f, p31 = 0.0f;
#pragma unroll
                    for (uint32_t j = 0; j < 16u; ++j) {
                        const float x0 = s_x[di + 0u][rs + j];
                        const float x1 = s_x[di + 1u][rs + j];
                        const float x2 = s_x[di + 2u][rs + j];
                        const float x3 = s_x[di + 3u][rs + j];
                        const float s0 = S0[j];
                        const float s1 = S1[j];
                        p00 = fmaf(x0, s0, p00); p01 = fmaf(x0, s1, p01);
                        p10 = fmaf(x1, s0, p10); p11 = fmaf(x1, s1, p11);
                        p20 = fmaf(x2, s0, p20); p21 = fmaf(x2, s1, p21);
                        p30 = fmaf(x3, s0, p30); p31 = fmaf(x3, s1, p31);
                    }
                    p00 += __shfl_xor(p00, 16, 32); p01 += __shfl_xor(p01, 16, 32);
                    p10 += __shfl_xor(p10, 16, 32); p11 += __shfl_xor(p11, 16, 32);
                    p20 += __shfl_xor(p20, 16, 32); p21 += __shfl_xor(p21, 16, 32);
                    p30 += __shfl_xor(p30, 16, 32); p31 += __shfl_xor(p31, 16, 32);
                    if ((tid & 16u) == 0u) {
                        s_red[wave][di + 0u][tx] = p00; s_red[wave][di + 0u][tx + 16u] = p01;
                        s_red[wave][di + 1u][tx] = p10; s_red[wave][di + 1u][tx + 16u] = p11;
                        s_red[wave][di + 2u][tx] = p20; s_red[wave][di + 2u][tx + 16u] = p21;
                        s_red[wave][di + 3u][tx] = p30; s_red[wave][di + 3u][tx + 16u] = p31;
                    }
                } else {
                    for (uint32_t k = 0; k < rem; ++k) {
                        float p0 = 0.0f, p1 = 0.0f;
#pragma unroll
                        for (uint32_t j = 0; j < 16u; ++j) {
                            const float x = s_x[di + k][rs + j];
                            p0 = fmaf(x, S0[j], p0);
                            p1 = fmaf(x, S1[j], p1);
                        }
                        p0 += __shfl_xor(p0, 16, 32);
                        p1 += __shfl_xor(p1, 16, 32);
                        if ((tid & 16u) == 0u) {
                            s_red[wave][di + k][tx] = p0;
                            s_red[wave][di + k][tx + 16u] = p1;
                        }
                    }
                }
            }
            __syncthreads();

            // Reduce over 4 waves for all 32 cols x ni tokens (each thread owns 2 tokens x 2 cols).
#pragma unroll
            for (uint32_t it = 0; it < 2u; ++it) {
                const uint32_t di = it * 8u + ty;
                if (di < ni) {
                    const uint32_t i = i0 + di;
                    const float ws0 = (s_red[0][di][tx] + s_red[1][di][tx]) +
                                      (s_red[2][di][tx] + s_red[3][di][tx]);
                    const float ws1 = (s_red[0][di][tx + 16u] + s_red[1][di][tx + 16u]) +
                                      (s_red[2][di][tx + 16u] + s_red[3][di][tx + 16u]);
                    const uint64_t u_row = uint64_t(t0 + i) * kHd;
                    const float u0 = U_head[u_row + col0] - ws0;
                    const float u1 = U_head[u_row + col1] - ws1;
                    s_u[i][tx] = u0;
                    s_u[i][tx + 16u] = u1;
                    U_head[u_row + col0] = u0;
                    U_head[u_row + col1] = u1;
                }
            }
            __syncthreads();

            // --- Part B: O_inter = (exp(G) * Q) @ S ---
#pragma unroll
            for (uint32_t dr = 0; dr < 4u; ++dr) {
                const uint32_t r = ld_r0 + dr;
                if (r < ni) {
                    const float4 v = *reinterpret_cast<const float4*>(
                        Q_head + uint64_t(t0 + i0 + r) * kHd + ld_c4);
                    s_x[r][ld_c4 + 0u] = v.x;
                    s_x[r][ld_c4 + 1u] = v.y;
                    s_x[r][ld_c4 + 2u] = v.z;
                    s_x[r][ld_c4 + 3u] = v.w;
                }
            }
            __syncthreads();

            for (uint32_t di = 0; di < ni; di += 4u) {
                const uint32_t rem = ni - di;
                if (rem >= 4u) {
                    float p00 = 0.0f, p10 = 0.0f, p20 = 0.0f, p30 = 0.0f;
                    float p01 = 0.0f, p11 = 0.0f, p21 = 0.0f, p31 = 0.0f;
#pragma unroll
                    for (uint32_t j = 0; j < 16u; ++j) {
                        const float x0 = s_x[di + 0u][rs + j];
                        const float x1 = s_x[di + 1u][rs + j];
                        const float x2 = s_x[di + 2u][rs + j];
                        const float x3 = s_x[di + 3u][rs + j];
                        const float s0 = S0[j];
                        const float s1 = S1[j];
                        p00 = fmaf(x0, s0, p00); p01 = fmaf(x0, s1, p01);
                        p10 = fmaf(x1, s0, p10); p11 = fmaf(x1, s1, p11);
                        p20 = fmaf(x2, s0, p20); p21 = fmaf(x2, s1, p21);
                        p30 = fmaf(x3, s0, p30); p31 = fmaf(x3, s1, p31);
                    }
                    p00 += __shfl_xor(p00, 16, 32); p01 += __shfl_xor(p01, 16, 32);
                    p10 += __shfl_xor(p10, 16, 32); p11 += __shfl_xor(p11, 16, 32);
                    p20 += __shfl_xor(p20, 16, 32); p21 += __shfl_xor(p21, 16, 32);
                    p30 += __shfl_xor(p30, 16, 32); p31 += __shfl_xor(p31, 16, 32);
                    if ((tid & 16u) == 0u) {
                        s_red[wave][di + 0u][tx] = p00; s_red[wave][di + 0u][tx + 16u] = p01;
                        s_red[wave][di + 1u][tx] = p10; s_red[wave][di + 1u][tx + 16u] = p11;
                        s_red[wave][di + 2u][tx] = p20; s_red[wave][di + 2u][tx + 16u] = p21;
                        s_red[wave][di + 3u][tx] = p30; s_red[wave][di + 3u][tx + 16u] = p31;
                    }
                } else {
                    for (uint32_t k = 0; k < rem; ++k) {
                        float p0 = 0.0f, p1 = 0.0f;
#pragma unroll
                        for (uint32_t j = 0; j < 16u; ++j) {
                            const float x = s_x[di + k][rs + j];
                            p0 = fmaf(x, S0[j], p0);
                            p1 = fmaf(x, S1[j], p1);
                        }
                        p0 += __shfl_xor(p0, 16, 32);
                        p1 += __shfl_xor(p1, 16, 32);
                        if ((tid & 16u) == 0u) {
                            s_red[wave][di + k][tx] = p0;
                            s_red[wave][di + k][tx + 16u] = p1;
                        }
                    }
                }
            }
            __syncthreads();

#pragma unroll
            for (uint32_t it = 0; it < 2u; ++it) {
                const uint32_t di = it * 8u + ty;
                if (di < ni) {
                    const uint32_t i = i0 + di;
                    const float eg = expf(s_gc[i]);
                    const float qs0 = (s_red[0][di][tx] + s_red[1][di][tx]) +
                                      (s_red[2][di][tx] + s_red[3][di][tx]);
                    const float qs1 = (s_red[0][di][tx + 16u] + s_red[1][di][tx + 16u]) +
                                      (s_red[2][di][tx + 16u] + s_red[3][di][tx + 16u]);
                    const uint64_t o_row = uint64_t(t0 + i) * vd + uint64_t(h) * kHd;
                    o_raw[o_row + col0] = eg * qs0;
                    o_raw[o_row + col1] = eg * qs1;
                }
            }
            __syncthreads();
        }

        // --- Part C: Update S = exp(g_last) * S + (exp(g_last - G) * K)^T @ U_eff ---
        const float eg_last = expf(g_last);
#pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
            S0[j] *= eg_last;
            S1[j] *= eg_last;
        }

        for (uint32_t i0 = 0; i0 < L; i0 += 16u) {
            const uint32_t ni = (L - i0 < 16u) ? (L - i0) : 16u;
#pragma unroll
            for (uint32_t dr = 0; dr < 4u; ++dr) {
                const uint32_t r = ld_r0 + dr;
                if (r < ni) {
                    const float sc = expf(g_last - s_gc[i0 + r]);
                    const float4 v = *reinterpret_cast<const float4*>(
                        K_head + uint64_t(t0 + i0 + r) * kHd + ld_c4);
                    s_x[r][ld_c4 + 0u] = sc * v.x;
                    s_x[r][ld_c4 + 1u] = sc * v.y;
                    s_x[r][ld_c4 + 2u] = sc * v.z;
                    s_x[r][ld_c4 + 3u] = sc * v.w;
                }
            }
            __syncthreads();

            for (uint32_t di = 0; di < ni; di += 4u) {
                const uint32_t rem = ni - di;
                if (rem >= 4u) {
                    const float u00 = s_u[i0 + di + 0u][tx], u01 = s_u[i0 + di + 0u][tx + 16u];
                    const float u10 = s_u[i0 + di + 1u][tx], u11 = s_u[i0 + di + 1u][tx + 16u];
                    const float u20 = s_u[i0 + di + 2u][tx], u21 = s_u[i0 + di + 2u][tx + 16u];
                    const float u30 = s_u[i0 + di + 3u][tx], u31 = s_u[i0 + di + 3u][tx + 16u];
#pragma unroll
                    for (uint32_t j = 0; j < 16u; ++j) {
                        const float k0 = s_x[di + 0u][rs + j];
                        const float k1 = s_x[di + 1u][rs + j];
                        const float k2 = s_x[di + 2u][rs + j];
                        const float k3 = s_x[di + 3u][rs + j];
                        S0[j] = fmaf(k3, u30, fmaf(k2, u20, fmaf(k1, u10, fmaf(k0, u00, S0[j]))));
                        S1[j] = fmaf(k3, u31, fmaf(k2, u21, fmaf(k1, u11, fmaf(k0, u01, S1[j]))));
                    }
                } else {
                    for (uint32_t k = 0; k < rem; ++k) {
                        const float u0 = s_u[i0 + di + k][tx];
                        const float u1 = s_u[i0 + di + k][tx + 16u];
#pragma unroll
                        for (uint32_t j = 0; j < 16u; ++j) {
                            const float kv = s_x[di + k][rs + j];
                            S0[j] = fmaf(kv, u0, S0[j]);
                            S1[j] = fmaf(kv, u1, S1[j]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) {
        st_ptr0[uint64_t(j) * kHd] = S0[j];
        st_ptr1[uint64_t(j) * kHd] = S1[j];
    }
}

// ---------------------------------------------------------------------------
// Stage 4 (fp32 reference path): Parallel intra-chunk output combine
//   Adds tril((Q @ K^T) * exp(G_i - G_j)) @ U_eff into o_raw[t][h*128 + d].
// Grid: (n_chunks, n_v), Block: 256
// LDS: ~25.6 KiB (2 WGs/CU)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2) void k_gdn_prefill_intra_out(
    const float* __restrict__ q_norm, // [n_qk][T][128]
    const float* __restrict__ k_norm, // [n_qk][T][128]
    const float* __restrict__ g_buf,  // [n_v][T] (chunk-local g_cum)
    const float* __restrict__ u_buf,  // [n_v][T][128] (U_eff)
    float* __restrict__ o_raw,        // [T][vd] (in/out: += intra-chunk)
    uint32_t T, uint32_t qk_div, bool v_grouped, uint32_t vd) {
    const uint32_t c = blockIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t t0 = c * kChunk;
    if (t0 >= T || h >= vd / kHd) return;
    const uint32_t qh = v_grouped ? (h / qk_div) : (h % qk_div);
    const uint32_t tid = threadIdx.x;

    const uint32_t L = (T - t0 < kChunk) ? (T - t0) : kChunk;

    __shared__ float s_gc[kChunk];
    __shared__ float s_P[kChunk][kChunk + 1];
    __shared__ union {
        struct {
            float q[kChunk][17];
            float k[kChunk][17];
        } qk;
        float u[kChunk][33];
    } s_buf;

    if (tid < kChunk) {
        s_gc[tid] = (tid < L) ? g_buf[uint64_t(h) * T + t0 + tid] : 0.0f;
    }
    __syncthreads();

    // 4a. 4x4 register-blocked causal P = (Q @ K^T) * exp(dG) (including diagonal j == i).
    const uint32_t ri = (tid >> 4) * 4u;
    const uint32_t ci = (tid & 15u) * 4u;
    const bool tile_active = (ri < L) && (ci <= ri + 3u);
    float acc[4][4];
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i)
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) acc[i][j] = 0.0f;

    const float* Q_base = q_norm + (uint64_t(qh) * T + t0) * kHd;
    const float* K_base = k_norm + (uint64_t(qh) * T + t0) * kHd;
    const uint32_t lc4 = (tid & 3u) * 4u; // 0, 4, 8, 12
    const uint32_t lr = tid >> 2;         // 0..63 (1 float4 of Q + 1 float4 of K per thread!)

    for (uint32_t d0 = 0; d0 < kHd; d0 += 16u) {
        if (lr < L) {
            const float4 qv = *reinterpret_cast<const float4*>(Q_base + uint64_t(lr) * kHd + d0 + lc4);
            const float4 kv = *reinterpret_cast<const float4*>(K_base + uint64_t(lr) * kHd + d0 + lc4);
            s_buf.qk.q[lr][lc4 + 0u] = qv.x; s_buf.qk.q[lr][lc4 + 1u] = qv.y;
            s_buf.qk.q[lr][lc4 + 2u] = qv.z; s_buf.qk.q[lr][lc4 + 3u] = qv.w;
            s_buf.qk.k[lr][lc4 + 0u] = kv.x; s_buf.qk.k[lr][lc4 + 1u] = kv.y;
            s_buf.qk.k[lr][lc4 + 2u] = kv.z; s_buf.qk.k[lr][lc4 + 3u] = kv.w;
        } else {
            s_buf.qk.q[lr][lc4 + 0u] = 0.0f; s_buf.qk.q[lr][lc4 + 1u] = 0.0f;
            s_buf.qk.q[lr][lc4 + 2u] = 0.0f; s_buf.qk.q[lr][lc4 + 3u] = 0.0f;
            s_buf.qk.k[lr][lc4 + 0u] = 0.0f; s_buf.qk.k[lr][lc4 + 1u] = 0.0f;
            s_buf.qk.k[lr][lc4 + 2u] = 0.0f; s_buf.qk.k[lr][lc4 + 3u] = 0.0f;
        }
        __syncthreads();

        if (tile_active) {
            for (uint32_t d = 0; d < 16u; ++d) {
                const float qi0 = s_buf.qk.q[ri + 0u][d];
                const float qi1 = s_buf.qk.q[ri + 1u][d];
                const float qi2 = s_buf.qk.q[ri + 2u][d];
                const float qi3 = s_buf.qk.q[ri + 3u][d];
                const float kj0 = s_buf.qk.k[ci + 0u][d];
                const float kj1 = s_buf.qk.k[ci + 1u][d];
                const float kj2 = s_buf.qk.k[ci + 2u][d];
                const float kj3 = s_buf.qk.k[ci + 3u][d];
                acc[0][0] = fmaf(qi0, kj0, acc[0][0]);
                acc[0][1] = fmaf(qi0, kj1, acc[0][1]);
                acc[0][2] = fmaf(qi0, kj2, acc[0][2]);
                acc[0][3] = fmaf(qi0, kj3, acc[0][3]);
                acc[1][0] = fmaf(qi1, kj0, acc[1][0]);
                acc[1][1] = fmaf(qi1, kj1, acc[1][1]);
                acc[1][2] = fmaf(qi1, kj2, acc[1][2]);
                acc[1][3] = fmaf(qi1, kj3, acc[1][3]);
                acc[2][0] = fmaf(qi2, kj0, acc[2][0]);
                acc[2][1] = fmaf(qi2, kj1, acc[2][1]);
                acc[2][2] = fmaf(qi2, kj2, acc[2][2]);
                acc[2][3] = fmaf(qi2, kj3, acc[2][3]);
                acc[3][0] = fmaf(qi3, kj0, acc[3][0]);
                acc[3][1] = fmaf(qi3, kj1, acc[3][1]);
                acc[3][2] = fmaf(qi3, kj2, acc[3][2]);
                acc[3][3] = fmaf(qi3, kj3, acc[3][3]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t row = ri + i;
        const float g_i = (row < L) ? s_gc[row] : 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            const uint32_t col = ci + j;
            float val = 0.0f;
            if (row < L && col <= row) {
                val = expf(g_i - s_gc[col]) * acc[i][j];
            }
            s_P[row][col] = val;
        }
    }
    __syncthreads();

    // 4b. 2x4 register-blocked P @ U_eff in 32-col strips -> float4 add into o_raw.
    const float* U_base = u_buf + (uint64_t(h) * T + t0) * kHd;
    const uint32_t out_r0 = (tid >> 3) * 2u; // 0..62
    const uint32_t out_c0 = (tid & 7u) * 4u; // 0..28

    for (uint32_t d0 = 0; d0 < kHd; d0 += 32u) {
#pragma unroll
        for (uint32_t dr = 0; dr < 2u; ++dr) {
            const uint32_t r = out_r0 + dr;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r < L) {
                v = *reinterpret_cast<const float4*>(U_base + uint64_t(r) * kHd + d0 + out_c0);
            }
            s_buf.u[r][out_c0 + 0u] = v.x;
            s_buf.u[r][out_c0 + 1u] = v.y;
            s_buf.u[r][out_c0 + 2u] = v.z;
            s_buf.u[r][out_c0 + 3u] = v.w;
        }
        __syncthreads();

        if (out_r0 < L) {
            const uint32_t r0 = out_r0;
            const uint32_t r1 = out_r0 + 1u;
            float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
            float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
            for (uint32_t j = 0; j <= r0; ++j) {
                const float p0 = s_P[r0][j];
                const float p1 = s_P[r1][j];
                const float u0 = s_buf.u[j][out_c0 + 0u];
                const float u1 = s_buf.u[j][out_c0 + 1u];
                const float u2 = s_buf.u[j][out_c0 + 2u];
                const float u3 = s_buf.u[j][out_c0 + 3u];
                s00 = fmaf(p0, u0, s00); s01 = fmaf(p0, u1, s01);
                s02 = fmaf(p0, u2, s02); s03 = fmaf(p0, u3, s03);
                s10 = fmaf(p1, u0, s10); s11 = fmaf(p1, u1, s11);
                s12 = fmaf(p1, u2, s12); s13 = fmaf(p1, u3, s13);
            }
            float* o0 = o_raw + uint64_t(t0 + r0) * vd + uint64_t(h) * kHd + d0 + out_c0;
            float4 cur0 = *reinterpret_cast<const float4*>(o0);
            cur0.x += s00; cur0.y += s01; cur0.z += s02; cur0.w += s03;
            *reinterpret_cast<float4*>(o0) = cur0;

            if (r1 < L) {
                const float p11 = s_P[r1][r1];
                s10 = fmaf(p11, s_buf.u[r1][out_c0 + 0u], s10);
                s11 = fmaf(p11, s_buf.u[r1][out_c0 + 1u], s11);
                s12 = fmaf(p11, s_buf.u[r1][out_c0 + 2u], s12);
                s13 = fmaf(p11, s_buf.u[r1][out_c0 + 3u], s13);
                float* o1 = o_raw + uint64_t(t0 + r1) * vd + uint64_t(h) * kHd + d0 + out_c0;
                float4 cur1 = *reinterpret_cast<const float4*>(o1);
                cur1.x += s10; cur1.y += s11; cur1.z += s12; cur1.w += s13;
                *reinterpret_cast<float4*>(o1) = cur1;
            }
        }
        __syncthreads();
    }
}

struct GdnPrefillLayout {
    size_t q_off = 0;
    size_t k_off = 0;
    size_t u_off = 0;
    size_t w_off = 0;
    size_t g_off = 0;
    size_t beta_off = 0;
    size_t o_raw_off = 0;
    size_t kt_off = 0; // fp16 [n_qk][n_chunks][128][64]  transposed (normalised) K
    size_t vu_off = 0; // fp16 [n_v][n_chunks][128][64]   V^T, later reused as U_eff^T
    size_t total = 0;
};

constexpr size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

GdnPrefillLayout make_layout(const GdnDims& dm, uint32_t T) {
    GdnPrefillLayout L;
    const size_t qk_bytes = size_t(dm.n_qk) * T * kHd * sizeof(float);
    const size_t v_bytes = size_t(dm.n_v) * T * kHd * sizeof(float);
    const size_t s_bytes = size_t(dm.n_v) * T * sizeof(float);
    const uint32_t n_chunks = (T + kChunk - 1u) / kChunk;
    const size_t kt_bytes = size_t(dm.n_qk) * n_chunks * kHd * kChunk * sizeof(Elm);
    const size_t vu_bytes = size_t(dm.n_v) * n_chunks * kHd * kChunk * sizeof(Elm);
    size_t off = 0;
    L.q_off = off;      off = align256(off + qk_bytes);
    L.k_off = off;      off = align256(off + qk_bytes);
    L.u_off = off;      off = align256(off + v_bytes); // V -> U
    L.w_off = off;      off = align256(off + v_bytes);
    L.g_off = off;      off = align256(off + s_bytes);
    L.beta_off = off;   off = align256(off + s_bytes);
    L.o_raw_off = off;  off = align256(off + v_bytes);
    L.kt_off = off;     off = align256(off + kt_bytes);
    L.vu_off = off;     off = align256(off + vu_bytes);
    L.total = off;
    return L;
}

bool gdn_pf_fp32_ref() {
    static const bool ref = []() {
        const char* e = std::getenv("EMBER_GDN_PF_FP32");
        return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
    }();
    return ref;
}

// Debug-only NaN census of the fast path's intermediate buffers (EMBER_GDN_PF_NANSCAN=1).
__global__ void k_gdn_pf_scan_nan_f32(const float* __restrict__ p, uint32_t n,
                                      uint32_t* __restrict__ out) {
    uint32_t c = 0;
    uint32_t first = 0xFFFFFFFFu;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float v = p[i];
        if (v != v) {
            ++c;
            if (i < first) first = i;
        }
    }
    c = uint32_t(wave_sum(float(c)));
    if (first != 0xFFFFFFFFu) (void)atomicMin(&out[1], first);
    if ((threadIdx.x & 31u) == 0u && c != 0u) (void)atomicAdd(out, c);
}

__global__ void k_gdn_pf_scan_nan_f16(const Elm* __restrict__ p, uint32_t n,
                                      uint32_t* __restrict__ out) {
    uint32_t c = 0;
    uint32_t first = 0xFFFFFFFFu;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        if (__hisnan(p[i])) {
            ++c;
            if (i < first) first = i;
        }
    }
    c = uint32_t(wave_sum(float(c)));
    if (first != 0xFFFFFFFFu) (void)atomicMin(&out[1], first);
    if ((threadIdx.x & 31u) == 0u && c != 0u) (void)atomicAdd(out, c);
}

bool gdn_pf_nanscan_on() {
    static const bool on = []() {
        const char* e = std::getenv("EMBER_GDN_PF_NANSCAN");
        return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
    }();
    return on;
}

void gdn_pf_nanscan(hipStream_t st, const char* what, const void* p, uint32_t n, bool half) {
    static uint32_t* flag = nullptr;
    if (!gdn_pf_nanscan_on()) return;
    if (flag == nullptr) (void)hipMalloc(&flag, 2 * sizeof(uint32_t));
    const uint32_t init[2] = {0u, 0xFFFFFFFFu};
    (void)hipMemcpyAsync(flag, init, sizeof(init), hipMemcpyHostToDevice, st);
    const uint32_t blocks = (n + 1023u) / 1024u < 512u ? (n + 1023u) / 1024u : 512u;
    if (half) {
        k_gdn_pf_scan_nan_f16<<<blocks, 128, 0, st>>>(static_cast<const Elm*>(p), n, flag);
    } else {
        k_gdn_pf_scan_nan_f32<<<blocks, 128, 0, st>>>(static_cast<const float*>(p), n, flag);
    }
    uint32_t h[2] = {0u, 0u};
    (void)hipMemcpyAsync(h, flag, sizeof(h), hipMemcpyDeviceToHost, st);
    (void)hipStreamSynchronize(st);
    if (h[0] != 0u) std::fprintf(stderr, "[ember-gdn-pf] NaN in %s: %u first@%u\n", what, h[0], h[1]);
}

struct GdnPfSubProf {
    bool enabled = false;
    uint64_t calls = 0;
    double ms_prep = 0, ms_intra = 0, ms_scan = 0, ms_out = 0, ms_gnorm = 0;
    hipEvent_t e0 = nullptr, e1 = nullptr;
    GdnPfSubProf() {
        const char* e = std::getenv("EMBER_PROFILE_PREFILL_SUB");
        enabled = (e && e[0] != '\0' && std::strcmp(e, "0") != 0);
    }
    ~GdnPfSubProf() {
        if (enabled && calls > 0) {
            const double tot = ms_prep + ms_intra + ms_scan + ms_out + ms_gnorm;
            std::fprintf(stderr,
                         "\n[ember-gdn-pf-sub] calls=%llu sum=%.2f s\n"
                         "  prep=%.3f s | intra_chunk=%.3f s | state_scan=%.3f s | "
                         "intra_out=%.3f s | gated_norm=%.3f s\n",
                         static_cast<unsigned long long>(calls), tot / 1000.0,
                         ms_prep / 1000.0, ms_intra / 1000.0, ms_scan / 1000.0,
                         ms_out / 1000.0, ms_gnorm / 1000.0);
        }
        if (e0) (void)hipEventDestroy(e0);
        if (e1) (void)hipEventDestroy(e1);
    }
    template <typename Fn>
    void time(hipStream_t st, double& acc, Fn&& fn) {
        if (!enabled) { fn(); return; }
        if (!e0) { (void)hipEventCreate(&e0); (void)hipEventCreate(&e1); }
        (void)hipEventRecord(e0, st);
        fn();
        (void)hipEventRecord(e1, st);
        (void)hipEventSynchronize(e1);
        float ms = 0.0f;
        (void)hipEventElapsedTime(&ms, e0, e1);
        acc += double(ms);
    }
};

} // namespace

size_t gdn_prefill_workspace_bytes(const GdnDims& dm, uint32_t T) {
    if (!dm.valid())
        throw std::runtime_error("gdn_prefill_workspace_bytes: invalid GdnDims");
    if (T == 0) return 0;
    return make_layout(dm, T).total;
}

void gdn_prefill(rt::Device& d, rt::StreamHandle s, const void* qkv_pre, const void* z,
                 const void* a, const void* b, const void* w_conv, const void* ssm_a,
                 const void* dt_bias, const void* norm_w, void* state, void* conv_hist, void* o,
                 void* workspace, size_t workspace_bytes, uint32_t T, const GdnDims& dm,
                 float l2_eps, float norm_eps) {
    if (T == 0) return;
    if (!dm.valid())
        throw std::runtime_error("gdn_prefill: invalid GdnDims");
    if (dm.head_dim() != kHd || dm.conv_k() != kConvK)
        throw std::runtime_error("gdn_prefill: requires head_dim=128 and conv_k=4");

    const GdnPrefillLayout L = make_layout(dm, T);
    if (workspace == nullptr || workspace_bytes < L.total) {
        throw std::runtime_error("gdn_prefill: workspace too small (need " +
                                 std::to_string(L.total) + " bytes)");
    }

    auto* ws = static_cast<uint8_t*>(workspace);
    auto* q_norm = reinterpret_cast<float*>(ws + L.q_off);
    auto* k_norm = reinterpret_cast<float*>(ws + L.k_off);
    auto* u_buf = reinterpret_cast<float*>(ws + L.u_off);
    auto* w_buf = reinterpret_cast<float*>(ws + L.w_off);
    auto* g_buf = reinterpret_cast<float*>(ws + L.g_off);
    auto* beta_buf = reinterpret_cast<float*>(ws + L.beta_off);
    auto* o_raw = reinterpret_cast<float*>(ws + L.o_raw_off);
    auto* kt_buf = reinterpret_cast<Elm*>(ws + L.kt_off);
    auto* vu_buf = reinterpret_cast<Elm*>(ws + L.vu_off);
    // Fast-path fp16 workspaces inside the existing fp32-sized scratch regions
    // (half the bytes; the fp32 reference path keeps using q_norm/k_norm/w_buf).
    auto* q_norm16 = reinterpret_cast<Elm*>(q_norm);
    auto* k_norm16 = reinterpret_cast<Elm*>(k_norm);
    auto* w_buf16 = reinterpret_cast<Elm*>(w_buf);

    auto stream = static_cast<hipStream_t>(s);
    const uint32_t cd = dm.conv_dim();
    const uint32_t n_chunks = (T + kChunk - 1) / kChunk;
    const uint32_t qk_div = dm.v_grouped ? (dm.n_v / dm.n_qk) : dm.n_qk;
    const bool vg = dm.v_grouped;
    static GdnPfSubProf sub;
    if (sub.enabled) sub.calls++;

    if (gdn_pf_fp32_ref()) {
        // ---------------- fp32 reference path (EMBER_GDN_PF_FP32=1) ----------------
        sub.time(stream, sub.ms_prep, [&]() {
            const uint32_t qk_gx = embdev::rdna4_wave_pad_x(T, dm.n_qk, kHd);
            EMBER_GDNP_LAUNCH(k_gdn_prefill_prep_qk, dim3(qk_gx, dm.n_qk), dim3(kHd), 0, stream,
                              static_cast<const float*>(qkv_pre), static_cast<const float*>(conv_hist),
                              static_cast<const float*>(w_conv), q_norm, k_norm, T, dm.kd, cd, l2_eps);
            const uint32_t vg_gx = embdev::rdna4_wave_pad_x(T, dm.n_v, kHd);
            EMBER_GDNP_LAUNCH(k_gdn_prefill_prep_vg, dim3(vg_gx, dm.n_v), dim3(kHd), 0, stream,
                              static_cast<const float*>(qkv_pre), static_cast<const float*>(conv_hist),
                              static_cast<const float*>(w_conv), static_cast<const float*>(a),
                              static_cast<const float*>(b), static_cast<const float*>(ssm_a),
                              static_cast<const float*>(dt_bias), u_buf, g_buf, beta_buf, T, dm.kd,
                              dm.n_v, cd);
            const uint32_t blocks =
                embdev::rdna4_wave_pad_x((cd + kHistBlock - 1) / kHistBlock, 1u, kHistBlock);
            EMBER_GDNP_LAUNCH(k_gdn_prefill_hist_advance, dim3(blocks), dim3(kHistBlock), 0, stream,
                              static_cast<float*>(conv_hist), static_cast<const float*>(qkv_pre), T,
                              cd);
        });
        sub.time(stream, sub.ms_intra, [&]() {
            const uint32_t intra_gx = embdev::rdna4_wave_pad_x(n_chunks, dm.n_v, kThreads256);
            EMBER_GDNP_LAUNCH(k_gdn_prefill_intra_chunk, dim3(intra_gx, dm.n_v), dim3(kThreads256),
                              0, stream, k_norm, g_buf, beta_buf, w_buf, u_buf, T, qk_div, vg);
        });
        sub.time(stream, sub.ms_scan, [&]() {
            const uint32_t scan_gx = embdev::rdna4_wave_pad_x(dm.n_v, 4u, kThreads128);
            EMBER_GDNP_LAUNCH(k_gdn_prefill_state_scan, dim3(scan_gx, 4), dim3(kThreads128), 0,
                              stream, q_norm, k_norm, g_buf, w_buf, u_buf,
                              static_cast<float*>(state), o_raw, T, qk_div, vg, dm.vd);
        });
        sub.time(stream, sub.ms_out, [&]() {
            const uint32_t out_gx = embdev::rdna4_wave_pad_x(n_chunks, dm.n_v, kThreads256);
            EMBER_GDNP_LAUNCH(k_gdn_prefill_intra_out, dim3(out_gx, dm.n_v), dim3(kThreads256), 0,
                              stream, q_norm, k_norm, g_buf, u_buf, o_raw, T, qk_div, vg, dm.vd);
        });
        sub.time(stream, sub.ms_gnorm, [&]() {
            gdn_gated_norm(d, s, o_raw, z, norm_w, o, T, dm.n_v, kHd, norm_eps);
        });
        return;
    }

    // ---------------------------- WMMA fast path ----------------------------
    // Stage 1: conv1d + SiLU + norms + g/beta + transposed fp16 K/V tiles.
    sub.time(stream, sub.ms_prep, [&]() {
        const uint32_t n_strips = (T + kPrepTok - 1u) / kPrepTok;
        const uint32_t prep_gx =
            embdev::rdna4_wave_pad_x(dm.n_qk + dm.n_v, n_strips, kPrepThreads);
        EMBER_GDNP_LAUNCH(k_gdn_pf_prep16, dim3(prep_gx, n_strips),
                          dim3(kPrepThreads), 0, stream, static_cast<const float*>(qkv_pre),
                          static_cast<const float*>(conv_hist), static_cast<const float*>(w_conv),
                          static_cast<const float*>(a), static_cast<const float*>(b),
                          static_cast<const float*>(ssm_a), static_cast<const float*>(dt_bias),
                          q_norm16, k_norm16, g_buf, beta_buf, kt_buf, vu_buf, T, dm.kd, dm.n_v,
                          cd, dm.n_qk, l2_eps, n_chunks);
        const uint32_t blocks =
            embdev::rdna4_wave_pad_x((cd + kHistBlock - 1) / kHistBlock, 1u, kHistBlock);
        EMBER_GDNP_LAUNCH(k_gdn_prefill_hist_advance, dim3(blocks), dim3(kHistBlock), 0, stream,
                          static_cast<float*>(conv_hist), static_cast<const float*>(qkv_pre), T, cd);
    });

    if (gdn_pf_nanscan_on()) {
        gdn_pf_nanscan(stream, "prep:q_norm", q_norm16, dm.n_qk * T * kHd, true);
        gdn_pf_nanscan(stream, "prep:g_buf", g_buf, dm.n_v * T, false);
        gdn_pf_nanscan(stream, "prep:kt", kt_buf, dm.n_qk * n_chunks * kHd * kChunk, true);
        gdn_pf_nanscan(stream, "prep:vu", vu_buf, dm.n_v * n_chunks * kHd * kChunk, true);
    }

    // Stage 2: intra-chunk WY transform (WMMA GEMMs, exact fp32 inversion).
    sub.time(stream, sub.ms_intra, [&]() {
        const uint32_t intra_gy = embdev::rdna4_wave_pad_dim(n_chunks, dm.n_v, kThreads256);
        EMBER_GDNP_LAUNCH(k_gdn_pf_intra, dim3(dm.n_v, intra_gy), dim3(kThreads256), 0, stream,
                          k_norm16, g_buf, beta_buf, w_buf16, u_buf, kt_buf, vu_buf, T, qk_div, vg,
                          n_chunks);
    });

    if (gdn_pf_nanscan_on()) {
        gdn_pf_nanscan(stream, "intra:w_buf", w_buf16, dm.n_v * T * kHd, true);
        gdn_pf_nanscan(stream, "intra:u_buf", u_buf, dm.n_v * T * kHd, false);
    }

    // Stage 3: sequential state scan (WMMA, fp32 state in VGPRs).
    // `vu_buf` held V^T for stage 2; it is dead from here on and takes U_eff^T.
    sub.time(stream, sub.ms_scan, [&]() {
        const uint32_t scan_gx = embdev::rdna4_wave_pad_x(dm.n_v, kHd / 16u, kThreads128);
        EMBER_GDNP_LAUNCH(k_gdn_pf_scan, dim3(scan_gx, kHd / 16u), dim3(kThreads128), 0, stream,
                          q_norm16, g_buf, w_buf16, u_buf, vu_buf, kt_buf,
                          static_cast<float*>(state), o_raw, T, qk_div, vg, dm.vd, n_chunks);
    });

    if (gdn_pf_nanscan_on()) {
        gdn_pf_nanscan(stream, "scan:o_raw", o_raw, dm.vd * T, false);
        gdn_pf_nanscan(stream, "scan:uet", vu_buf, dm.n_v * n_chunks * kHd * kChunk, true);
        gdn_pf_nanscan(stream, "scan:state", state, dm.n_v * kHd * kHd, false);
    }

    // Stage 4: intra-chunk output + gated RMSNorm, fused.
    sub.time(stream, sub.ms_out, [&]() {
        const uint32_t out_gx = embdev::rdna4_wave_pad_x(dm.n_v, n_chunks, kThreads128);
        EMBER_GDNP_LAUNCH(k_gdn_pf_out, dim3(out_gx, n_chunks), dim3(kThreads128), 0, stream,
                          q_norm16, k_norm16, g_buf, vu_buf, o_raw, static_cast<const float*>(z),
                          static_cast<const float*>(norm_w), static_cast<float*>(o), T, qk_div, vg,
                          dm.vd, n_chunks, norm_eps);
    });
    gdn_pf_nanscan(stream, "out:o", o, dm.vd * T, false);
}

} // namespace ember::kern
