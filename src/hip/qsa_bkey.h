// ember — QSA indexer block-key record helpers shared by kernels_qsa.hip and
// kernels_qsa_prefill.hip (KvLayout::bkey_int8; see kv_pool.h kv_bkey_*).
//
// Record formats (one finalised 4-token block, one QSA layer):
//   bf16 : [idx_dim] bf16                                   (legacy, idx_dim * 2 B)
//   int8 : [pad] int8 codes | fp32 scale | pad to 16 B      (kv_bkey_rec_bytes)
//          codes = rn(x * 127 / absmax), scale = absmax / 127 (0 / zeros when absmax == 0)
//
// Scoring with int8 records (decode path): the 4 x 128 bf16 query row is
// quantised on the fly to per-head absmax int8 (qscale_h = absmax_h / 127) and
// score = scale_b * sum_h (qscale_h / sqrt(d)) * relu(sumi_h), sumi_h the exact
// int32 dot of the codes (sdot4). Scales are non-negative so relu commutes with
// them and the algebra matches the bf16 path (relu per head, sum over heads).
#pragma once

#include "ember/kv_pool.h"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace ember::kern::bkey {

typedef uint32_t v4u32_a16 __attribute__((ext_vector_type(4), aligned(16)));

// Signed int8 x signed int8 4-way dot (RDNA3 v_dot4_i32_iu8 via sudot4, both signed).
__device__ __forceinline__ int sdot4_i8(uint32_t a, uint32_t b, int c) {
    return __builtin_amdgcn_sudot4(true, int(a), true, int(b), c, false);
}

// Reductions over one aligned 8-lane group (lanes 8g .. 8g+7 of a wave32).
__device__ __forceinline__ int group8_sum_i32(int v) {
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}
__device__ __forceinline__ float group8_max_f32(float v) {
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ float bf16_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }

__device__ __forceinline__ uint32_t pack4_i8(int a, int b, int c, int d) {
    return (uint32_t(a) & 0xFFu) | ((uint32_t(b) & 0xFFu) << 8) | ((uint32_t(c) & 0xFFu) << 16) |
           ((uint32_t(d) & 0xFFu) << 24);
}

// Block-wide max over `width` threads (power of two <= blockDim) through LDS
// scratch `red[width]`. Mirrors ember::dev::block_max without the tie rule.
__device__ __forceinline__ float block_absmax(float* red, float v, uint32_t tid, uint32_t width) {
    red[tid] = v;
    __syncthreads();
    for (uint32_t s = width >> 1; s > 0; s >>= 1) {
        if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]);
        __syncthreads();
    }
    const float r = red[0];
    __syncthreads(); // `red` may be reused by the caller right after
    return r;
}

// Store one finalised block key `rec` from per-thread values: thread tid < idx_dim
// supplies the final (post-RoPE) value of dim tid. ALL 128 threads of the block
// must call (block-wide reduce for the int8 scale). `red` = float[128] LDS
// scratch; `to_bf16` is the caller's fp32 -> bf16-bits rounding (so the legacy
// record stays bit-identical to what that kernel wrote before).
template <class ToBf16>
__device__ __forceinline__ void store_record(uint8_t* rec, float val, uint32_t tid,
                                             uint32_t idx_dim, bool int8, float* red,
                                             ToBf16 to_bf16) {
    if (!int8) {
        if (tid < idx_dim) reinterpret_cast<uint16_t*>(rec)[tid] = to_bf16(val);
        return;
    }
    const float amax = block_absmax(red, (tid < idx_dim) ? fabsf(val) : 0.0f, tid, 128u);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const uint32_t pad = kv_bkey_pad_dim(idx_dim);
    if (tid < idx_dim) {
        const int q = __float2int_rn(val * inv); // |q| <= 127 by construction
        rec[tid] = uint8_t(int8_t(q));
    } else if (tid < pad) {
        rec[tid] = 0u;
    }
    if (tid == 0u) {
        *reinterpret_cast<float*>(rec + kv_bkey_scale_off(idx_dim)) = amax / 127.0f;
    }
}

// ---------------------------------------------------------------------------
// Decode-time int8 scoring: a tile of <= kTile tokens' quantised queries in LDS.
// ---------------------------------------------------------------------------
constexpr uint32_t kTile = 16u;

struct TileI8 {
    uint32_t q[kTile][4][32]; // int8 codes, [tok][head][128 dims / 4 per word]
    float    qs[kTile][4];    // (absmax_h / 127) / sqrt(d)
    uint32_t tok_idx[kTile];  // global token row (scores row / q_idx row)
    uint32_t nc[kTile];       // n_complete blocks visible to that token
};

// Quantise ONE head (128 bf16) of a query row to int8. Called by all 8 lanes
// (j = lane & 7) of one group; lane j owns dims [16j, 16j + 16) and receives its
// 4 packed code words in `words`; every lane gets the head scale
// qs = (absmax / 127) / sqrt(d). All fp32 ops use the *_rn intrinsics so the
// decode (sdot4) and prefill (int8 WMMA) paths cannot be contracted differently
// and produce bit-identical scores from identical inputs.
__device__ __forceinline__ void quant_head_i8(const uint16_t* __restrict__ q_head, uint32_t j,
                                              float inv_sqrt_d, uint32_t words[4], float& qs) {
    const uint16_t* src = q_head + j * 16u;
    const uint4 a = *reinterpret_cast<const uint4*>(src);
    const uint4 b = *reinterpret_cast<const uint4*>(src + 8u);
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float v[16];
    float am = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[2 * i] = bf16_lo(w[i]);
        v[2 * i + 1] = bf16_hi(w[i]);
        am = fmaxf(am, fmaxf(fabsf(v[2 * i]), fabsf(v[2 * i + 1])));
    }
    am = group8_max_f32(am);
    const float inv = (am > 0.0f) ? __fdiv_rn(127.0f, am) : 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        words[k] = pack4_i8(__float2int_rn(__fmul_rn(v[4 * k], inv)),
                            __float2int_rn(__fmul_rn(v[4 * k + 1], inv)),
                            __float2int_rn(__fmul_rn(v[4 * k + 2], inv)),
                            __float2int_rn(__fmul_rn(v[4 * k + 3], inv)));
    }
    qs = __fmul_rn(__fdiv_rn(am, 127.0f), inv_sqrt_d);
}

// Combine the 4 per-head exact int32 dots of one (query, block) into the score.
// Fixed op order (((v0 + v1) + v2) + v3) * sk with v_h = qs_h * relu(s_h); the
// decode and prefill kernels both go through this so their scores are bit-identical.
__device__ __forceinline__ float head_term(float qs, int s) {
    return __fmul_rn(qs, float(max(s, 0)));
}
__device__ __forceinline__ float combine_score(float v0, float v1, float v2, float v3, float sk) {
    return __fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(v0, v1), v2), v3), sk);
}

// Quantise token `u`'s 4 x 128 bf16 q_idx row into tile slot u. Called by all 8
// lanes (j = lane & 7) of one group; each lane owns dims [16j, 16j + 16) of every
// head. Requires idx_heads == 4 && idx_dim == 128 (the only int8-enabled shape).
__device__ __forceinline__ void quant_tok(const uint16_t* __restrict__ q_tok, uint32_t j,
                                          uint32_t u, TileI8& L, float inv_sqrt_d) {
#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        uint32_t words[4];
        float qs;
        quant_head_i8(q_tok + h * 128u, j, inv_sqrt_d, words, qs);
        uint32_t* dst = &L.q[u][h][j * 4u];
#pragma unroll
        for (int k = 0; k < 4; ++k) dst[k] = words[k];
        if (j == 0u) L.qs[u][h] = qs;
    }
}

// This lane's 16 codes of record `rec` (dims [16j, 16j+16)) + the block scale.
__device__ __forceinline__ void load_record(const uint8_t* rec, uint32_t j, uint32_t scale_off,
                                            v4u32_a16& kw, float& sk) {
    kw = __builtin_nontemporal_load(reinterpret_cast<const v4u32_a16*>(rec + j * 16u));
    sk = *reinterpret_cast<const float*>(rec + scale_off);
}

// Score of one block (codes kw / scale sk, 8-lane group) for tile token u.
// All 8 lanes call (group shuffles); every lane returns the full score.
__device__ __forceinline__ float score_record(const v4u32_a16& kw, float sk, const TileI8& L,
                                              uint32_t u, uint32_t j) {
    float v[4];
#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        const uint32_t* qw = &L.q[u][h][j * 4u];
        int s = 0;
        s = sdot4_i8(kw[0], qw[0], s);
        s = sdot4_i8(kw[1], qw[1], s);
        s = sdot4_i8(kw[2], qw[2], s);
        s = sdot4_i8(kw[3], qw[3], s);
        s = group8_sum_i32(s);
        v[h] = head_term(L.qs[u][h], s);
    }
    return combine_score(v[0], v[1], v[2], v[3], sk);
}

} // namespace ember::kern::bkey
