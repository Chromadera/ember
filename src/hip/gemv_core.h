// ember — device-side quant block decoders + high-bandwidth coalesced decode GEMV/MoE (P3b-1).
//
// Header-only, device+host (compiled into every kernels_*.hip TU; no cross-TU
// device calls).
//
// Decode optimization architecture:
//   - NVFP4 / Q8_0: on-the-fly collaborative K-tiled Q8_1 LDS quantization
//     (36 B bank-conflict-free stride) + LUT->int8 __builtin_amdgcn_sudot4
//     (`v_dot4_i32_iu8` / `sdot4`) + __builtin_nontemporal_load + coalesced
//     interleaved lane strides (`b = l; b < nb; b += lanes`).
//   - F32 / F16 / BF16: coalesced 128-bit __builtin_nontemporal_load streaming
//     FMA (zero float[32] register arrays).
//   - Q4_K / Q5_K / Q6_K / IQ4_XS / IQ4_NL / F8_E4M3: 32-value chunk coalesced
//     interleaving + vectorized 128-bit/32-bit non-temporal payload loads +
//     hardware _Float16 scale conversion.
//   - Multi-warp row support (`lanes` in 1..256) with deterministic LDS
//     cross-warp reduction when `lanes > 32`.
//   - `MAXM` / `MAX_CNT` specialization ({1, 4, 16}) for zero VGPR spilling.
#pragma once

#include "ember/iq_tables.h"
#include "ember/kernels_gemv.h"
#include "ember/kernels_moe.h"
#include "ember/quant.h"
#include "hip_common.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ember::dev {

// ---------------------------------------------------------------------------
// Scalar conversions & vector load helpers
// ---------------------------------------------------------------------------

__device__ __host__ inline float u32_as_f32(uint32_t bits) {
    float f;
#ifdef __HIP_DEVICE_COMPILE__
    f = __uint_as_float(bits);
#else
    __builtin_memcpy(&f, &bits, sizeof(f));
#endif
    return f;
}

__device__ __host__ inline float f16b_to_f32(uint16_t h) {
#ifdef __HIP_DEVICE_COMPILE__
    _Float16 hf;
    __builtin_memcpy(&hf, &h, sizeof(hf));
    return float(hf);
#else
    const uint32_t sign = uint32_t(h & 0x8000) << 16;
    const uint32_t exp = (h >> 10) & 0x1F;
    const uint32_t man = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            uint32_t e = 0;
            uint32_t m = man;
            while ((m & 0x0400) == 0) {
                m <<= 1;
                ++e;
            }
            m &= 0x3FF;
            bits = sign | ((127 - 14 - 1 + 1 - e) << 23) | (m << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    return u32_as_f32(bits);
#endif
}

// UE4M3 × 0.5 (ggml nvfp4 rule: 0x00 and 0x7F -> 0.0f).
// Branchless on device; bit-identical to host reference across all 256 byte values.
__device__ __host__ inline float ue4m3_half_f32(uint8_t x) {
#ifdef __HIP_DEVICE_COMPILE__
    const uint32_t xu = uint32_t(x);
    const uint32_t exp = (xu >> 3) & 0xFu;
    const uint32_t man = xu & 0x7u;
    const float norm_f = u32_as_f32(((exp + 119u) << 23) | (man << 20));
    const float sub_f = float(man) * 0.0009765625f; // man * 2^-10
    const float f = (exp == 0u) ? sub_f : norm_f;
    return (xu == 0x7Fu) ? 0.0f : f;
#else
    if (x == 0 || x == 0x7F) return 0.0f;
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    float raw;
    if (exp == 0) {
        raw = float(man) * 0.001953125f;
    } else {
        raw = (1.0f + float(man) / 8.0f) *
              (exp >= 7 ? float(1u << (exp - 7)) : 1.0f / float(1u << (7 - exp)));
    }
    return raw * 0.5f;
#endif
}

// OCP E4M3 (FN). 0x7F/0xFF -> quiet NaN matching CPU oracle.
__device__ __host__ inline float f8_e4m3_f32(uint8_t x) {
#ifdef __HIP_DEVICE_COMPILE__
    const uint32_t xu = uint32_t(x);
    const uint32_t sign_bit = (xu & 0x80u) << 24;
    const uint32_t exp = (xu >> 3) & 0xFu;
    const uint32_t man = xu & 0x7u;
    const float norm_f = u32_as_f32(sign_bit | ((exp + 120u) << 23) | (man << 20));
    const float sub_f = u32_as_f32(sign_bit | __float_as_uint(float(man) * 0.001953125f));
    const float f = (exp == 0u) ? sub_f : norm_f;
    return ((xu & 0x7Fu) == 0x7Fu) ? u32_as_f32(0x7FC00000u) : f;
#else
    if ((x & 0x7F) == 0x7F) return u32_as_f32(0x7FC00000u);
    const float sign = (x & 0x80) ? -1.0f : 1.0f;
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    if (exp == 0) return sign * (float(man) * 0.001953125f);
    return sign * ((1.0f + float(man) / 8.0f) *
                   (exp >= 7 ? float(1u << (exp - 7)) : 1.0f / float(1u << (7 - exp))));
#endif
}

__device__ __forceinline__ float iq4nl_lut(uint32_t nib) {
    switch (nib & 0xF) {
    case 0: return -127.f;
    case 1: return -104.f;
    case 2: return -83.f;
    case 3: return -65.f;
    case 4: return -49.f;
    case 5: return -35.f;
    case 6: return -22.f;
    case 7: return -10.f;
    case 8: return 1.f;
    case 9: return 13.f;
    case 10: return 25.f;
    case 11: return 38.f;
    case 12: return 53.f;
    case 13: return 69.f;
    case 14: return 89.f;
    default: return 113.f;
    }
}

__device__ __forceinline__ float fp4_lut(uint32_t nib) {
    switch (nib & 0xF) {
    case 0: return 0.f;
    case 1: return 1.f;
    case 2: return 2.f;
    case 3: return 3.f;
    case 4: return 4.f;
    case 5: return 6.f;
    case 6: return 8.f;
    case 7: return 12.f;
    case 8: return 0.f;
    case 9: return -1.f;
    case 10: return -2.f;
    case 11: return -3.f;
    case 12: return -4.f;
    case 13: return -6.f;
    case 14: return -8.f;
    default: return -12.f;
    }
}

__device__ __host__ inline float e8m0_half_f32(uint8_t x) {
    uint32_t bits;
    if (x < 2) {
        bits = 0x00200000u << x;
    } else {
        bits = uint32_t(x - 1) << 23;
    }
    return u32_as_f32(bits);
}

using v4u32_a16 = uint32_t __attribute__((ext_vector_type(4), aligned(16)));
using v4u32_a4  = uint32_t __attribute__((ext_vector_type(4), aligned(4)));
using v4u32_a2  = uint32_t __attribute__((ext_vector_type(4), aligned(2)));
using v2u32_a8  = uint32_t __attribute__((ext_vector_type(2), aligned(8)));
using u32_u4    = uint32_t __attribute__((aligned(4)));
using u32_u2    = uint32_t __attribute__((aligned(2)));
using u16_u2    = uint16_t __attribute__((aligned(2)));

__device__ __forceinline__ uint16_t ld_u16(const uint8_t* p) {
    uint16_t v;
    __builtin_memcpy(&v, p, 2);
    return v;
}
__device__ __forceinline__ uint32_t ld_u32(const uint8_t* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    return v;
}
__device__ __forceinline__ uint4 ld_u128(const uint8_t* p) {
    uint4 v;
    __builtin_memcpy(&v, p, 16);
    return v;
}

__device__ __forceinline__ float load_f32_nt_or_global(const float* p) {
#ifdef __HIP_DEVICE_COMPILE__
    return *(const float __attribute__((address_space(1)))*)(p);
#else
    return *p;
#endif
}

template <bool NT>
__device__ __forceinline__ uint16_t load_u16_a2(const uint8_t* p) {
#ifdef __HIP_DEVICE_COMPILE__
    if constexpr (NT) {
        return __builtin_nontemporal_load((const u16_u2 __attribute__((address_space(1)))*)(p));
    }
#endif
    return ld_u16(p);
}

template <bool NT>
__device__ __forceinline__ uint32_t load_u32_a4(const uint8_t* p) {
#ifdef __HIP_DEVICE_COMPILE__
    if constexpr (NT) {
        return __builtin_nontemporal_load((const u32_u4 __attribute__((address_space(1)))*)(p));
    }
#endif
    return ld_u32(p);
}

template <bool NT>
__device__ __forceinline__ uint32_t load_u32_a2(const uint8_t* p) {
#ifdef __HIP_DEVICE_COMPILE__
    if constexpr (NT) {
        return __builtin_nontemporal_load((const u32_u2 __attribute__((address_space(1)))*)(p));
    }
#endif
    return ld_u32(p);
}

template <bool NT>
__device__ __forceinline__ uint2 load_u64_a8(const uint8_t* p) {
#ifdef __HIP_DEVICE_COMPILE__
    if constexpr (NT) {
        const v2u32_a8 v = __builtin_nontemporal_load(
            (const v2u32_a8 __attribute__((address_space(1)))*)(p));
        return make_uint2(v[0], v[1]);
    }
#endif
    uint2 v;
    __builtin_memcpy(&v, p, 8);
    return v;
}

template <bool NT>
__device__ __forceinline__ uint4 load_u128_a16(const uint8_t* p) {
#ifdef __HIP_DEVICE_COMPILE__
    if constexpr (NT) {
        const v4u32_a16 v = __builtin_nontemporal_load(
            (const v4u32_a16 __attribute__((address_space(1)))*)(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    }
#endif
    return ld_u128(p);
}

template <bool NT>
__device__ __forceinline__ uint4 load_u128_a4(const uint8_t* p) {
#ifdef __HIP_DEVICE_COMPILE__
    if constexpr (NT) {
        const v4u32_a4 v = __builtin_nontemporal_load(
            (const v4u32_a4 __attribute__((address_space(1)))*)(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    }
#endif
    return ld_u128(p);
}

template <bool NT>
__device__ __forceinline__ uint4 load_u128_a2(const uint8_t* p) {
#ifdef __HIP_DEVICE_COMPILE__
    if constexpr (NT) {
        const v4u32_a2 v = __builtin_nontemporal_load(
            (const v4u32_a2 __attribute__((address_space(1)))*)(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    }
#endif
    return ld_u128(p);
}

// 4-bit LUT via hardware v_perm_b32 (matches bench/micro/gemv_kernels.h P0.8).
__device__ __forceinline__ int2 nib_lut16(uint32_t q4, uint32_t v0, uint32_t v1,
                                          uint32_t v2, uint32_t v3) {
    const uint32_t q_even = q4 & 0x0F0F0F0Fu;
    const uint32_t q_odd = (q4 >> 4) & 0x0F0F0F0Fu;
    const uint32_t v_even_low = __builtin_amdgcn_perm(v1, v0, q_even & 0x07070707u);
    const uint32_t v_odd_low = __builtin_amdgcn_perm(v1, v0, q_odd & 0x07070707u);
    const uint32_t v_even_high = __builtin_amdgcn_perm(v3, v2, q_even & 0x07070707u);
    const uint32_t v_odd_high = __builtin_amdgcn_perm(v3, v2, q_odd & 0x07070707u);
    const uint32_t mask_even = 0x03020100u | ((q_even & 0x08080808u) >> 1);
    const uint32_t res_x = __builtin_amdgcn_perm(v_even_high, v_even_low, mask_even);
    const uint32_t mask_odd = 0x03020100u | ((q_odd & 0x08080808u) >> 1);
    const uint32_t res_y = __builtin_amdgcn_perm(v_odd_high, v_odd_low, mask_odd);
    return make_int2(int(res_x), int(res_y));
}

__device__ __forceinline__ int sudot4_ss(int a, int b, int c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}

// ---------------------------------------------------------------------------
// Block geometry
// ---------------------------------------------------------------------------

template <ember::GgmlType T> struct QGeom;

template <> struct QGeom<ember::GgmlType::F32> {
    static constexpr uint32_t vals = 32, cpb = 1, tbytes = 128;
};
template <> struct QGeom<ember::GgmlType::F16> {
    static constexpr uint32_t vals = 32, cpb = 1, tbytes = 64;
};
template <> struct QGeom<ember::GgmlType::BF16> {
    static constexpr uint32_t vals = 32, cpb = 1, tbytes = 64;
};
template <> struct QGeom<ember::GgmlType::F8_E4M3> {
    static constexpr uint32_t vals = 32, cpb = 1, tbytes = 32;
};
template <> struct QGeom<ember::GgmlType::Q8_0> {
    static constexpr uint32_t vals = 32, cpb = 1, tbytes = 34;
};
template <> struct QGeom<ember::GgmlType::IQ4_NL> {
    static constexpr uint32_t vals = 32, cpb = 1, tbytes = 18;
};
template <> struct QGeom<ember::GgmlType::NVFP4> {
    static constexpr uint32_t vals = 64, cpb = 2, tbytes = 36;
};
template <> struct QGeom<ember::GgmlType::Q4_K> {
    static constexpr uint32_t vals = 256, cpb = 8, tbytes = 144;
};
template <> struct QGeom<ember::GgmlType::Q5_K> {
    static constexpr uint32_t vals = 256, cpb = 8, tbytes = 176;
};
template <> struct QGeom<ember::GgmlType::Q6_K> {
    static constexpr uint32_t vals = 256, cpb = 8, tbytes = 210;
};
template <> struct QGeom<ember::GgmlType::IQ4_XS> {
    static constexpr uint32_t vals = 256, cpb = 8, tbytes = 136;
};
template <> struct QGeom<ember::GgmlType::Q2_0> {
    static constexpr uint32_t vals = 64, cpb = 2, tbytes = 18;
};
template <> struct QGeom<ember::GgmlType::IQ2_S> {
    static constexpr uint32_t vals = 256, cpb = 8, tbytes = 82;
};
template <> struct QGeom<ember::GgmlType::IQ3_XXS> {
    static constexpr uint32_t vals = 256, cpb = 8, tbytes = 98;
};
template <> struct QGeom<ember::GgmlType::IQ3_S> {
    static constexpr uint32_t vals = 256, cpb = 8, tbytes = 110;
};
template <> struct QGeom<ember::GgmlType::IQ2_XXS> {
    static constexpr uint32_t vals = 256, cpb = 8, tbytes = 66;
};
template <> struct QGeom<ember::GgmlType::IQ2_XS> {
    static constexpr uint32_t vals = 256, cpb = 8, tbytes = 74;
};
template <> struct QGeom<ember::GgmlType::IQ1_S> {
    static constexpr uint32_t vals = 256, cpb = 8, tbytes = 50;
};
template <> struct QGeom<ember::GgmlType::IQ1_M> {
    static constexpr uint32_t vals = 256, cpb = 8, tbytes = 56;
};

// ---------------------------------------------------------------------------
// decode_chunk: v[j] = dequantised value at k = block*vals + chunk*32 + j.
// Default NT=false preserves gemm_core.h and k_dequant_rows behaviour;
// NT=true issues __builtin_nontemporal_load for streaming GEMV/MoE weights.
// ---------------------------------------------------------------------------

template <ember::GgmlType T, bool NT = false>
__device__ inline void decode_chunk(const uint8_t* blk, uint32_t chunk, float* v);

template <>
__device__ inline void decode_chunk<ember::GgmlType::F32, false>(const uint8_t* blk, uint32_t,
                                                                 float* v) {
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const uint4 w = load_u128_a16<false>(blk + 16 * q);
        v[4 * q + 0] = u32_as_f32(w.x);
        v[4 * q + 1] = u32_as_f32(w.y);
        v[4 * q + 2] = u32_as_f32(w.z);
        v[4 * q + 3] = u32_as_f32(w.w);
    }
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::F32, true>(const uint8_t* blk, uint32_t,
                                                                float* v) {
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const uint4 w = load_u128_a16<true>(blk + 16 * q);
        v[4 * q + 0] = u32_as_f32(w.x);
        v[4 * q + 1] = u32_as_f32(w.y);
        v[4 * q + 2] = u32_as_f32(w.z);
        v[4 * q + 3] = u32_as_f32(w.w);
    }
}

template <bool NT>
__device__ __forceinline__ void decode_f16_impl(const uint8_t* blk, float* v) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint4 w = load_u128_a16<NT>(blk + 16 * q);
        v[8 * q + 0] = f16b_to_f32(uint16_t(w.x & 0xFFFF));
        v[8 * q + 1] = f16b_to_f32(uint16_t(w.x >> 16));
        v[8 * q + 2] = f16b_to_f32(uint16_t(w.y & 0xFFFF));
        v[8 * q + 3] = f16b_to_f32(uint16_t(w.y >> 16));
        v[8 * q + 4] = f16b_to_f32(uint16_t(w.z & 0xFFFF));
        v[8 * q + 5] = f16b_to_f32(uint16_t(w.z >> 16));
        v[8 * q + 6] = f16b_to_f32(uint16_t(w.w & 0xFFFF));
        v[8 * q + 7] = f16b_to_f32(uint16_t(w.w >> 16));
    }
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::F16, false>(const uint8_t* blk, uint32_t,
                                                                 float* v) {
    decode_f16_impl<false>(blk, v);
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::F16, true>(const uint8_t* blk, uint32_t,
                                                                float* v) {
    decode_f16_impl<true>(blk, v);
}

template <bool NT>
__device__ __forceinline__ void decode_bf16_impl(const uint8_t* blk, float* v) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint4 w = load_u128_a16<NT>(blk + 16 * q);
        v[8 * q + 0] = u32_as_f32(w.x << 16);
        v[8 * q + 1] = u32_as_f32(w.x & 0xFFFF0000u);
        v[8 * q + 2] = u32_as_f32(w.y << 16);
        v[8 * q + 3] = u32_as_f32(w.y & 0xFFFF0000u);
        v[8 * q + 4] = u32_as_f32(w.z << 16);
        v[8 * q + 5] = u32_as_f32(w.z & 0xFFFF0000u);
        v[8 * q + 6] = u32_as_f32(w.w << 16);
        v[8 * q + 7] = u32_as_f32(w.w & 0xFFFF0000u);
    }
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::BF16, false>(const uint8_t* blk, uint32_t,
                                                                  float* v) {
    decode_bf16_impl<false>(blk, v);
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::BF16, true>(const uint8_t* blk, uint32_t,
                                                                 float* v) {
    decode_bf16_impl<true>(blk, v);
}

template <bool NT>
__device__ __forceinline__ void decode_f8_impl(const uint8_t* blk, float* v) {
    const uint4 w0 = load_u128_a16<NT>(blk);
    const uint4 w1 = load_u128_a16<NT>(blk + 16);
    const uint32_t words[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#if defined(__GFX12__)
    using f32x2 = float __attribute__((ext_vector_type(2)));
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t w = words[j];
        const f32x2 p0 = __builtin_amdgcn_cvt_pk_f32_fp8(w, false);
        const f32x2 p1 = __builtin_amdgcn_cvt_pk_f32_fp8(w, true);
        v[4 * j + 0] = p0[0];
        v[4 * j + 1] = p0[1];
        v[4 * j + 2] = p1[0];
        v[4 * j + 3] = p1[1];
    }
#else
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t w = words[j];
        v[4 * j + 0] = f8_e4m3_f32(uint8_t(w & 0xFFu));
        v[4 * j + 1] = f8_e4m3_f32(uint8_t((w >> 8) & 0xFFu));
        v[4 * j + 2] = f8_e4m3_f32(uint8_t((w >> 16) & 0xFFu));
        v[4 * j + 3] = f8_e4m3_f32(uint8_t(w >> 24));
    }
#endif
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::F8_E4M3, false>(const uint8_t* blk, uint32_t,
                                                                     float* v) {
    decode_f8_impl<false>(blk, v);
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::F8_E4M3, true>(const uint8_t* blk, uint32_t,
                                                                    float* v) {
    decode_f8_impl<true>(blk, v);
}

template <bool NT>
__device__ __forceinline__ void decode_q8_0_impl(const uint8_t* blk, float* v) {
    const float d = f16b_to_f32(load_u16_a2<NT>(blk));
    const uint4 q0 = load_u128_a2<NT>(blk + 2);
    const uint4 q1 = load_u128_a2<NT>(blk + 18);
    const uint32_t words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t w = words[j];
        v[4 * j + 0] = float(int8_t(uint8_t(w & 0xFFu))) * d;
        v[4 * j + 1] = float(int8_t(uint8_t((w >> 8) & 0xFFu))) * d;
        v[4 * j + 2] = float(int8_t(uint8_t((w >> 16) & 0xFFu))) * d;
        v[4 * j + 3] = float(int8_t(uint8_t(w >> 24))) * d;
    }
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::Q8_0, false>(const uint8_t* blk, uint32_t,
                                                                  float* v) {
    decode_q8_0_impl<false>(blk, v);
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::Q8_0, true>(const uint8_t* blk, uint32_t,
                                                                 float* v) {
    decode_q8_0_impl<true>(blk, v);
}

template <bool NT>
__device__ __forceinline__ void decode_iq4nl_impl(const uint8_t* blk, float* v) {
    const float d = f16b_to_f32(load_u16_a2<NT>(blk));
    const uint4 qw = load_u128_a2<NT>(blk + 2);
    const uint32_t words[4] = {qw.x, qw.y, qw.z, qw.w};
    constexpr uint32_t lut0 = 0xBFAD9881u, lut1 = 0xF6EADDCFu,
                       lut2 = 0x26190D01u, lut3 = 0x71594535u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int2 q = nib_lut16(words[j], lut0, lut1, lut2, lut3);
        const uint32_t qx = uint32_t(q.x);
        const uint32_t qy = uint32_t(q.y);
        v[4 * j + 0] = d * float(int8_t(uint8_t(qx & 0xFFu)));
        v[4 * j + 1] = d * float(int8_t(uint8_t((qx >> 8) & 0xFFu)));
        v[4 * j + 2] = d * float(int8_t(uint8_t((qx >> 16) & 0xFFu)));
        v[4 * j + 3] = d * float(int8_t(uint8_t(qx >> 24)));
        v[16 + 4 * j + 0] = d * float(int8_t(uint8_t(qy & 0xFFu)));
        v[16 + 4 * j + 1] = d * float(int8_t(uint8_t((qy >> 8) & 0xFFu)));
        v[16 + 4 * j + 2] = d * float(int8_t(uint8_t((qy >> 16) & 0xFFu)));
        v[16 + 4 * j + 3] = d * float(int8_t(uint8_t(qy >> 24)));
    }
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::IQ4_NL, false>(const uint8_t* blk, uint32_t,
                                                                    float* v) {
    decode_iq4nl_impl<false>(blk, v);
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::IQ4_NL, true>(const uint8_t* blk, uint32_t,
                                                                   float* v) {
    decode_iq4nl_impl<true>(blk, v);
}

template <bool NT>
__device__ __forceinline__ void decode_nvfp4_impl(const uint8_t* blk, uint32_t chunk, float* v) {
    const uint32_t d4 = load_u32_a4<NT>(blk);
    const float d0 = ue4m3_half_f32(uint8_t((d4 >> (16 * chunk)) & 0xFFu));
    const float d1 = ue4m3_half_f32(uint8_t((d4 >> (16 * chunk + 8)) & 0xFFu));
    const uint4 qw = load_u128_a4<NT>(blk + 4 + 16 * chunk);
    const uint32_t a0 = qw.x, b0w = qw.y, a1 = qw.z, b1w = qw.w;
    v[0] = d0 * fp4_lut(a0 & 0xF);
    v[1] = d0 * fp4_lut((a0 >> 8) & 0xF);
    v[2] = d0 * fp4_lut((a0 >> 16) & 0xF);
    v[3] = d0 * fp4_lut((a0 >> 24) & 0xF);
    v[4] = d0 * fp4_lut(b0w & 0xF);
    v[5] = d0 * fp4_lut((b0w >> 8) & 0xF);
    v[6] = d0 * fp4_lut((b0w >> 16) & 0xF);
    v[7] = d0 * fp4_lut((b0w >> 24) & 0xF);
    v[8] = d0 * fp4_lut((a0 >> 4) & 0xF);
    v[9] = d0 * fp4_lut((a0 >> 12) & 0xF);
    v[10] = d0 * fp4_lut((a0 >> 20) & 0xF);
    v[11] = d0 * fp4_lut((a0 >> 28) & 0xF);
    v[12] = d0 * fp4_lut((b0w >> 4) & 0xF);
    v[13] = d0 * fp4_lut((b0w >> 12) & 0xF);
    v[14] = d0 * fp4_lut((b0w >> 20) & 0xF);
    v[15] = d0 * fp4_lut((b0w >> 28) & 0xF);
    v[16] = d1 * fp4_lut(a1 & 0xF);
    v[17] = d1 * fp4_lut((a1 >> 8) & 0xF);
    v[18] = d1 * fp4_lut((a1 >> 16) & 0xF);
    v[19] = d1 * fp4_lut((a1 >> 24) & 0xF);
    v[20] = d1 * fp4_lut(b1w & 0xF);
    v[21] = d1 * fp4_lut((b1w >> 8) & 0xF);
    v[22] = d1 * fp4_lut((b1w >> 16) & 0xF);
    v[23] = d1 * fp4_lut((b1w >> 24) & 0xF);
    v[24] = d1 * fp4_lut((a1 >> 4) & 0xF);
    v[25] = d1 * fp4_lut((a1 >> 12) & 0xF);
    v[26] = d1 * fp4_lut((a1 >> 20) & 0xF);
    v[27] = d1 * fp4_lut((a1 >> 28) & 0xF);
    v[28] = d1 * fp4_lut((b1w >> 4) & 0xF);
    v[29] = d1 * fp4_lut((b1w >> 12) & 0xF);
    v[30] = d1 * fp4_lut((b1w >> 20) & 0xF);
    v[31] = d1 * fp4_lut((b1w >> 28) & 0xF);
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::NVFP4, false>(const uint8_t* blk,
                                                                   uint32_t chunk, float* v) {
    decode_nvfp4_impl<false>(blk, chunk, v);
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::NVFP4, true>(const uint8_t* blk,
                                                                  uint32_t chunk, float* v) {
    decode_nvfp4_impl<true>(blk, chunk, v);
}

template <bool NT>
__device__ __forceinline__ void decode_q4k_impl(const uint8_t* blk, uint32_t chunk, float* v) {
    const uint4 hdr = load_u128_a16<NT>(blk);
    const float d = f16b_to_f32(uint16_t(hdr.x & 0xFFFFu));
    const float dmin = f16b_to_f32(uint16_t(hdr.x >> 16));
    uint32_t sc, m;
    if (chunk < 4u) {
        sc = (hdr.y >> (8u * chunk)) & 63u;
        m = (hdr.z >> (8u * chunk)) & 63u;
    } else {
        const uint32_t sh = 8u * (chunk - 4u);
        const uint32_t sw = (hdr.w >> sh) & 0xFFu;
        const uint32_t sy = (hdr.y >> sh) & 0xFFu;
        const uint32_t sz = (hdr.z >> sh) & 0xFFu;
        sc = (sw & 0xFu) | ((sy >> 6) << 4);
        m = (sw >> 4) | ((sz >> 6) << 4);
    }
    const float dv = d * float(sc);
    const float mv = dmin * float(m);
    const uint8_t* q = blk + 16 + 32 * (chunk >> 1);
    const uint4 q0 = load_u128_a16<NT>(q);
    const uint4 q1 = load_u128_a16<NT>(q + 16);
    const uint32_t words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    const uint32_t shift = (chunk & 1u) ? 4u : 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t w = words[j] >> shift;
        v[4 * j + 0] = dv * float(w & 0xFu) - mv;
        v[4 * j + 1] = dv * float((w >> 8) & 0xFu) - mv;
        v[4 * j + 2] = dv * float((w >> 16) & 0xFu) - mv;
        v[4 * j + 3] = dv * float((w >> 24) & 0xFu) - mv;
    }
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::Q4_K, false>(const uint8_t* blk,
                                                                  uint32_t chunk, float* v) {
    decode_q4k_impl<false>(blk, chunk, v);
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::Q4_K, true>(const uint8_t* blk, uint32_t chunk,
                                                                 float* v) {
    decode_q4k_impl<true>(blk, chunk, v);
}

template <bool NT>
__device__ __forceinline__ void decode_q5k_impl(const uint8_t* blk, uint32_t chunk, float* v) {
    const uint4 hdr = load_u128_a16<NT>(blk);
    const float d = f16b_to_f32(uint16_t(hdr.x & 0xFFFFu));
    const float dmin = f16b_to_f32(uint16_t(hdr.x >> 16));
    uint32_t sc, m;
    if (chunk < 4u) {
        sc = (hdr.y >> (8u * chunk)) & 63u;
        m = (hdr.z >> (8u * chunk)) & 63u;
    } else {
        const uint32_t sh = 8u * (chunk - 4u);
        const uint32_t sw = (hdr.w >> sh) & 0xFFu;
        const uint32_t sy = (hdr.y >> sh) & 0xFFu;
        const uint32_t sz = (hdr.z >> sh) & 0xFFu;
        sc = (sw & 0xFu) | ((sy >> 6) << 4);
        m = (sw >> 4) | ((sz >> 6) << 4);
    }
    const float dv = d * float(sc);
    const float mv = dmin * float(m);
    const uint32_t u = (chunk & 1u) ? (2u << (2u * (chunk >> 1))) : (1u << (2u * (chunk >> 1)));
    const uint4 qh0 = load_u128_a16<NT>(blk + 16);
    const uint4 qh1 = load_u128_a16<NT>(blk + 32);
    const uint8_t* ql = blk + 48 + 32 * (chunk >> 1);
    const uint4 ql0 = load_u128_a16<NT>(ql);
    const uint4 ql1 = load_u128_a16<NT>(ql + 16);
    const uint32_t qh_w[8] = {qh0.x, qh0.y, qh0.z, qh0.w, qh1.x, qh1.y, qh1.z, qh1.w};
    const uint32_t ql_w[8] = {ql0.x, ql0.y, ql0.z, ql0.w, ql1.x, ql1.y, ql1.z, ql1.w};
    const uint32_t shift = (chunk & 1u) ? 4u : 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t wl = ql_w[j] >> shift;
        const uint32_t wh = qh_w[j];
        v[4 * j + 0] = dv * float((wl & 0xFu) + ((wh & u) ? 16u : 0u)) - mv;
        v[4 * j + 1] = dv * float(((wl >> 8) & 0xFu) + (((wh >> 8) & u) ? 16u : 0u)) - mv;
        v[4 * j + 2] = dv * float(((wl >> 16) & 0xFu) + (((wh >> 16) & u) ? 16u : 0u)) - mv;
        v[4 * j + 3] = dv * float(((wl >> 24) & 0xFu) + (((wh >> 24) & u) ? 16u : 0u)) - mv;
    }
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::Q5_K, false>(const uint8_t* blk,
                                                                  uint32_t chunk, float* v) {
    decode_q5k_impl<false>(blk, chunk, v);
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::Q5_K, true>(const uint8_t* blk, uint32_t chunk,
                                                                 float* v) {
    decode_q5k_impl<true>(blk, chunk, v);
}

template <bool NT>
__device__ __forceinline__ void decode_q6k_impl(const uint8_t* blk, uint32_t chunk, float* v) {
    const uint32_t nn = chunk >> 2, qq = chunk & 3u;
    const float d = f16b_to_f32(load_u16_a2<NT>(blk + 208));
    const uint16_t sc16 = load_u16_a2<NT>(blk + 192 + 8 * nn + 2 * qq);
    const float ds0 = d * float(int8_t(uint8_t(sc16 & 0xFFu)));
    const float ds1 = d * float(int8_t(uint8_t(sc16 >> 8)));
    const uint8_t* ql = blk + 64 * nn + ((qq & 1u) ? 32u : 0u);
    const uint8_t* qh = blk + 128 + 32 * nn;
    const uint4 ql0 = load_u128_a2<NT>(ql);
    const uint4 ql1 = load_u128_a2<NT>(ql + 16);
    const uint4 qh0 = load_u128_a2<NT>(qh);
    const uint4 qh1 = load_u128_a2<NT>(qh + 16);
    const uint32_t ql_w[8] = {ql0.x, ql0.y, ql0.z, ql0.w, ql1.x, ql1.y, ql1.z, ql1.w};
    const uint32_t qh_w[8] = {qh0.x, qh0.y, qh0.z, qh0.w, qh1.x, qh1.y, qh1.z, qh1.w};
    const uint32_t ql_sh = (qq >= 2u) ? 4u : 0u;
    const uint32_t qh_sh = 2u * qq;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t wl = ql_w[j] >> ql_sh;
        const uint32_t wh = qh_w[j] >> qh_sh;
        v[4 * j + 0] = ds0 * float(int32_t((wl & 0xFu) | ((wh & 3u) << 4)) - 32);
        v[4 * j + 1] = ds0 * float(int32_t(((wl >> 8) & 0xFu) | (((wh >> 8) & 3u) << 4)) - 32);
        v[4 * j + 2] = ds0 * float(int32_t(((wl >> 16) & 0xFu) | (((wh >> 16) & 3u) << 4)) - 32);
        v[4 * j + 3] = ds0 * float(int32_t(((wl >> 24) & 0xFu) | (((wh >> 24) & 3u) << 4)) - 32);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t wl = ql_w[4 + j] >> ql_sh;
        const uint32_t wh = qh_w[4 + j] >> qh_sh;
        v[16 + 4 * j + 0] = ds1 * float(int32_t((wl & 0xFu) | ((wh & 3u) << 4)) - 32);
        v[16 + 4 * j + 1] = ds1 * float(int32_t(((wl >> 8) & 0xFu) | (((wh >> 8) & 3u) << 4)) - 32);
        v[16 + 4 * j + 2] = ds1 * float(int32_t(((wl >> 16) & 0xFu) | (((wh >> 16) & 3u) << 4)) - 32);
        v[16 + 4 * j + 3] = ds1 * float(int32_t(((wl >> 24) & 0xFu) | (((wh >> 24) & 3u) << 4)) - 32);
    }
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::Q6_K, false>(const uint8_t* blk,
                                                                  uint32_t chunk, float* v) {
    decode_q6k_impl<false>(blk, chunk, v);
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::Q6_K, true>(const uint8_t* blk, uint32_t chunk,
                                                                 float* v) {
    decode_q6k_impl<true>(blk, chunk, v);
}

template <bool NT>
__device__ __forceinline__ void decode_iq4xs_impl(const uint8_t* blk, uint32_t chunk, float* v) {
    const uint32_t hd = load_u32_a4<NT>(blk);
    const float d = f16b_to_f32(uint16_t(hd & 0xFFFFu));
    const uint16_t scales_h = uint16_t(hd >> 16);
    const uint32_t scales_l = load_u32_a4<NT>(blk + 4);
    const uint8_t sc_byte = uint8_t((scales_l >> (8u * (chunk >> 1))) & 0xFFu);
    const int ls = ((sc_byte >> (4u * (chunk & 1u))) & 0xF) |
                   (((scales_h >> (2u * chunk)) & 3u) << 4);
    const float dl = d * float(ls - 32);
    const uint4 qw = load_u128_a4<NT>(blk + 8 + 16 * chunk);
    const uint32_t words[4] = {qw.x, qw.y, qw.z, qw.w};
    constexpr uint32_t lut0 = 0xBFAD9881u, lut1 = 0xF6EADDCFu,
                       lut2 = 0x26190D01u, lut3 = 0x71594535u;
#pragma unroll
    for (int wq = 0; wq < 4; ++wq) {
        const int2 q = nib_lut16(words[wq], lut0, lut1, lut2, lut3);
        const uint32_t qx = uint32_t(q.x);
        const uint32_t qy = uint32_t(q.y);
        v[wq * 4 + 0] = dl * float(int8_t(uint8_t(qx & 0xFFu)));
        v[wq * 4 + 1] = dl * float(int8_t(uint8_t((qx >> 8) & 0xFFu)));
        v[wq * 4 + 2] = dl * float(int8_t(uint8_t((qx >> 16) & 0xFFu)));
        v[wq * 4 + 3] = dl * float(int8_t(uint8_t(qx >> 24)));
        v[16 + wq * 4 + 0] = dl * float(int8_t(uint8_t(qy & 0xFFu)));
        v[16 + wq * 4 + 1] = dl * float(int8_t(uint8_t((qy >> 8) & 0xFFu)));
        v[16 + wq * 4 + 2] = dl * float(int8_t(uint8_t((qy >> 16) & 0xFFu)));
        v[16 + wq * 4 + 3] = dl * float(int8_t(uint8_t(qy >> 24)));
    }
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::IQ4_XS, false>(const uint8_t* blk,
                                                                    uint32_t chunk, float* v) {
    decode_iq4xs_impl<false>(blk, chunk, v);
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::IQ4_XS, true>(const uint8_t* blk,
                                                                   uint32_t chunk, float* v) {
    decode_iq4xs_impl<true>(blk, chunk, v);
}

template <bool NT>
__device__ __forceinline__ void decode_q2_0_impl(const uint8_t* blk, uint32_t chunk, float* v) {
    const float d = f16b_to_f32(load_u16_a2<NT>(blk));
    const uint32_t w0 = load_u32_a2<NT>(blk + 2u + chunk * 8u);
    const uint32_t w1 = load_u32_a2<NT>(blk + 6u + chunk * 8u);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        v[j]      = float(int32_t((w0 >> (2 * j)) & 3u) - 1) * d;
        v[16 + j] = float(int32_t((w1 >> (2 * j)) & 3u) - 1) * d;
    }
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::Q2_0, false>(const uint8_t* blk,
                                                                  uint32_t chunk, float* v) {
    decode_q2_0_impl<false>(blk, chunk, v);
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::Q2_0, true>(const uint8_t* blk,
                                                                 uint32_t chunk, float* v) {
    decode_q2_0_impl<true>(blk, chunk, v);
}

template <bool NT>
__device__ __forceinline__ void decode_iq2s_impl(const uint8_t* blk, uint32_t chunk, float* v) {
    const float d = f16b_to_f32(load_u16_a2<NT>(blk));
    const uint32_t qw = load_u32_a2<NT>(blk + 2u + 4u * chunk);
    const uint32_t sw = load_u32_a2<NT>(blk + 34u + 4u * chunk);
    const uint32_t qhb = blk[66u + chunk];
    const uint32_t sc = blk[74u + chunk];
    const float db0 = d * (0.5f + float(sc & 0x0Fu)) * 0.25f;
    const float db1 = d * (0.5f + float(sc >> 4)) * 0.25f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const float dl = (l < 2) ? db0 : db1;
        const uint32_t qsl = (qw >> (8 * l)) & 0xFFu;
        const uint32_t sgn = (sw >> (8 * l)) & 0xFFu;
        const uint32_t idx = qsl | ((qhb << (8 - 2 * l)) & 0x300u);
        const uint64_t g = ::ember::iq::k_iq2s_grid[idx];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float gv = float(uint8_t((g >> (8 * j)) & 0xFFu));
            v[8 * l + j] = (dl * gv) * ((sgn & (1u << j)) ? -1.0f : 1.0f);
        }
    }
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::IQ2_S, false>(const uint8_t* blk,
                                                                   uint32_t chunk, float* v) {
    decode_iq2s_impl<false>(blk, chunk, v);
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::IQ2_S, true>(const uint8_t* blk,
                                                                  uint32_t chunk, float* v) {
    decode_iq2s_impl<true>(blk, chunk, v);
}

__device__ __forceinline__ uint32_t iq_sign_byte(uint32_t idx7) {
#ifdef __HIP_DEVICE_COMPILE__
    return idx7 | ((uint32_t(__popc(idx7)) & 1u) << 7);
#else
    return ::ember::iq::k_signs_iq2xs[idx7];
#endif
}

template <bool NT>
__device__ __forceinline__ void decode_iq3xxs_impl(const uint8_t* blk, uint32_t chunk, float* v,
                                                   const uint32_t* grid) {
    const float d = f16b_to_f32(load_u16_a2<NT>(blk));
    const uint32_t qw0 = load_u32_a2<NT>(blk + 2u + 8u * chunk);
    const uint32_t qw1 = load_u32_a2<NT>(blk + 6u + 8u * chunk);
    const uint32_t aux32 = load_u32_a2<NT>(blk + 66u + 4u * chunk);
    const float db = d * (0.5f + float(aux32 >> 28)) * 0.5f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t qw = (l < 2) ? qw0 : qw1;
        const uint32_t sh = (l & 1) ? 16u : 0u;
        const uint32_t q0 = (qw >> sh) & 0xFFu;
        const uint32_t q1 = (qw >> (sh + 8u)) & 0xFFu;
        const uint32_t sgn = iq_sign_byte((aux32 >> (7 * l)) & 127u);
        const uint32_t g1 = grid[q0];
        const uint32_t g2 = grid[q1];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float gv1 = float(uint8_t((g1 >> (8 * j)) & 0xFFu));
            const float gv2 = float(uint8_t((g2 >> (8 * j)) & 0xFFu));
            v[8 * l + j + 0] = (db * gv1) * ((sgn & (1u << j)) ? -1.0f : 1.0f);
            v[8 * l + j + 4] = (db * gv2) * ((sgn & (1u << (j + 4))) ? -1.0f : 1.0f);
        }
    }
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::IQ3_XXS, false>(const uint8_t* blk,
                                                                     uint32_t chunk, float* v) {
    decode_iq3xxs_impl<false>(blk, chunk, v, ::ember::iq::k_iq3xxs_grid);
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::IQ3_XXS, true>(const uint8_t* blk,
                                                                    uint32_t chunk, float* v) {
    decode_iq3xxs_impl<true>(blk, chunk, v, ::ember::iq::k_iq3xxs_grid);
}

template <bool NT>
__device__ __forceinline__ void decode_iq3s_impl(const uint8_t* blk, uint32_t chunk, float* v,
                                                 const uint32_t* grid) {
    const float d = f16b_to_f32(load_u16_a2<NT>(blk));
    const uint32_t qw0 = load_u32_a2<NT>(blk + 2u + 8u * chunk);
    const uint32_t qw1 = load_u32_a2<NT>(blk + 6u + 8u * chunk);
    const uint32_t qhb = blk[66u + chunk];
    const uint32_t sw = load_u32_a2<NT>(blk + 74u + 4u * chunk);
    const uint8_t sc_byte = blk[106u + (chunk >> 1)];
    const uint32_t sc = (chunk & 1u) ? uint32_t(sc_byte >> 4) : uint32_t(sc_byte & 0x0Fu);
    const float db = d * float(1u + 2u * sc);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t qw = (l < 2) ? qw0 : qw1;
        const uint32_t sh = (l & 1) ? 16u : 0u;
        const uint32_t q0 = (qw >> sh) & 0xFFu;
        const uint32_t q1 = (qw >> (sh + 8u)) & 0xFFu;
        const uint32_t idx1 = q0 | ((qhb << (8 - 2 * l)) & 256u);
        const uint32_t idx2 = q1 | ((qhb << (7 - 2 * l)) & 256u);
        const uint32_t g1 = grid[idx1];
        const uint32_t g2 = grid[idx2];
        const uint32_t sgn = (sw >> (8 * l)) & 0xFFu;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float gv1 = float(uint8_t((g1 >> (8 * j)) & 0xFFu));
            const float gv2 = float(uint8_t((g2 >> (8 * j)) & 0xFFu));
            v[8 * l + j + 0] = (db * gv1) * ((sgn & (1u << j)) ? -1.0f : 1.0f);
            v[8 * l + j + 4] = (db * gv2) * ((sgn & (1u << (j + 4))) ? -1.0f : 1.0f);
        }
    }
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::IQ3_S, false>(const uint8_t* blk,
                                                                   uint32_t chunk, float* v) {
    decode_iq3s_impl<false>(blk, chunk, v, ::ember::iq::k_iq3s_grid);
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::IQ3_S, true>(const uint8_t* blk,
                                                                  uint32_t chunk, float* v) {
    decode_iq3s_impl<true>(blk, chunk, v, ::ember::iq::k_iq3s_grid);
}

// IQ2_XXS (66 B): d(2), qs u16[32]. Chunk ib32 = 8 bytes at 2+8*ib32: 4 grid-index bytes,
// then a u32 with 4x7-bit sign indices and the 4-bit scale in bits 28..31.
template <bool NT>
__device__ __forceinline__ void decode_iq2xxs_impl(const uint8_t* blk, uint32_t chunk, float* v,
                                                   const uint64_t* grid) {
    const float d = f16b_to_f32(load_u16_a2<NT>(blk));
    const uint32_t qw = load_u32_a2<NT>(blk + 2u + 8u * chunk);
    const uint32_t aux = load_u32_a2<NT>(blk + 6u + 8u * chunk);
    const float db = d * (0.5f + float(aux >> 28)) * 0.25f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint64_t g = grid[(qw >> (8 * l)) & 0xFFu];
        const uint32_t sgn = iq_sign_byte((aux >> (7 * l)) & 127u);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float gv = float(uint8_t((g >> (8 * j)) & 0xFFu));
            v[8 * l + j] = (db * gv) * ((sgn & (1u << j)) ? -1.0f : 1.0f);
        }
    }
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::IQ2_XXS, false>(const uint8_t* blk,
                                                                     uint32_t chunk, float* v) {
    decode_iq2xxs_impl<false>(blk, chunk, v, ::ember::iq::k_iq2xxs_grid);
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::IQ2_XXS, true>(const uint8_t* blk,
                                                                    uint32_t chunk, float* v) {
    decode_iq2xxs_impl<true>(blk, chunk, v, ::ember::iq::k_iq2xxs_grid);
}

// IQ2_XS (74 B): d(2), qs u16[32] (9-bit grid | 7-bit sign index << 9), scales[8] at 66.
template <bool NT>
__device__ __forceinline__ void decode_iq2xs_impl(const uint8_t* blk, uint32_t chunk, float* v,
                                                  const uint64_t* grid) {
    const float d = f16b_to_f32(load_u16_a2<NT>(blk));
    const uint32_t q01 = load_u32_a2<NT>(blk + 2u + 8u * chunk);
    const uint32_t q23 = load_u32_a2<NT>(blk + 6u + 8u * chunk);
    const uint32_t sc = blk[66u + chunk];
    const float db0 = d * (0.5f + float(sc & 0x0Fu)) * 0.25f;
    const float db1 = d * (0.5f + float(sc >> 4)) * 0.25f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t q = (((l < 2) ? q01 : q23) >> ((l & 1) ? 16u : 0u)) & 0xFFFFu;
        const float dl = (l < 2) ? db0 : db1;
        const uint64_t g = grid[q & 511u];
        const uint32_t sgn = iq_sign_byte(q >> 9);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float gv = float(uint8_t((g >> (8 * j)) & 0xFFu));
            v[8 * l + j] = (dl * gv) * ((sgn & (1u << j)) ? -1.0f : 1.0f);
        }
    }
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::IQ2_XS, false>(const uint8_t* blk,
                                                                    uint32_t chunk, float* v) {
    decode_iq2xs_impl<false>(blk, chunk, v, ::ember::iq::k_iq2xs_grid);
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::IQ2_XS, true>(const uint8_t* blk,
                                                                   uint32_t chunk, float* v) {
    decode_iq2xs_impl<true>(blk, chunk, v, ::ember::iq::k_iq2xs_grid);
}

// IQ1_S (50 B): d(2), qs[32] at 2, qh u16[8] at 34. y = dl * (grid + delta), the exact
// ggml operation order (no FMA contraction is possible in this form).
template <bool NT>
__device__ __forceinline__ void decode_iq1s_impl(const uint8_t* blk, uint32_t chunk, float* v) {
    const float d = f16b_to_f32(load_u16_a2<NT>(blk));
    const uint32_t qw = load_u32_a2<NT>(blk + 2u + 4u * chunk);
    const uint32_t qh = load_u16_a2<NT>(blk + 34u + 2u * chunk);
    const float dl = d * float(2u * ((qh >> 12) & 7u) + 1u);
    const float delta = (qh & 0x8000u) ? -EMBER_IQ1S_DELTA : EMBER_IQ1S_DELTA;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t idx = ((qw >> (8 * l)) & 0xFFu) | (((qh >> (3 * l)) & 7u) << 8);
        const uint64_t g = ::ember::iq::k_iq1s_grid[idx];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float gv = float(int8_t(uint8_t((g >> (8 * j)) & 0xFFu)));
            v[8 * l + j] = dl * (gv + delta);
        }
    }
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::IQ1_S, false>(const uint8_t* blk,
                                                                   uint32_t chunk, float* v) {
    decode_iq1s_impl<false>(blk, chunk, v);
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::IQ1_S, true>(const uint8_t* blk,
                                                                  uint32_t chunk, float* v) {
    decode_iq1s_impl<true>(blk, chunk, v);
}

// IQ1_M (56 B): qs[32], qh[16] at 32, scales u16[4] at 48. The fp16 super-scale is the
// top nibble of each scale word (iq1m_scale_t); 3-bit sub-scales per 16 values.
__device__ __forceinline__ uint32_t iq1m_d_bits(uint32_t s01, uint32_t s23) {
    return ((s01 >> 12) & 0x000Fu) | ((s01 >> 24) & 0x00F0u) |
           ((s23 >> 4) & 0x0F00u) | ((s23 >> 16) & 0xF000u);
}
template <bool NT>
__device__ __forceinline__ void decode_iq1m_impl(const uint8_t* blk, uint32_t chunk, float* v) {
    const uint32_t s01 = load_u32_a2<NT>(blk + 48u);
    const uint32_t s23 = load_u32_a2<NT>(blk + 52u);
    const float d = f16b_to_f32(uint16_t(iq1m_d_bits(s01, s23)));
    // scale word sc[chunk / 2]: words 0,1 live in s01, words 2,3 in s23.
    const uint32_t sw = ((chunk >> 2) ? s23 : s01) >> (((chunk >> 1) & 1u) ? 16u : 0u);
    const uint32_t sh = 6u * (chunk & 1u);
    const float dl1 = d * float(2u * ((sw >> (sh + 0u)) & 7u) + 1u);
    const float dl2 = d * float(2u * ((sw >> (sh + 3u)) & 7u) + 1u);
    const uint32_t qw = load_u32_a2<NT>(blk + 4u * chunk);
    const uint32_t qh = load_u16_a2<NT>(blk + 32u + 2u * chunk);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t hb = (qh >> (8 * (l >> 1) + 4 * (l & 1))) & 0xFu;
        const uint32_t idx = ((qw >> (8 * l)) & 0xFFu) | ((hb & 7u) << 8);
        const float delta = (hb & 8u) ? -EMBER_IQ1S_DELTA : EMBER_IQ1S_DELTA;
        const float dl = (l < 2) ? dl1 : dl2;
        const uint64_t g = ::ember::iq::k_iq1s_grid[idx];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float gv = float(int8_t(uint8_t((g >> (8 * j)) & 0xFFu)));
            v[8 * l + j] = dl * (gv + delta);
        }
    }
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::IQ1_M, false>(const uint8_t* blk,
                                                                   uint32_t chunk, float* v) {
    decode_iq1m_impl<false>(blk, chunk, v);
}
template <>
__device__ inline void decode_chunk<ember::GgmlType::IQ1_M, true>(const uint8_t* blk,
                                                                  uint32_t chunk, float* v) {
    decode_iq1m_impl<true>(blk, chunk, v);
}

// ---------------------------------------------------------------------------
// Dot cores, LDS Q8_1 quantization, and reductions
// ---------------------------------------------------------------------------

template <ember::GgmlType T> struct IqLdsGrid {
    static constexpr bool kUseLds =
        (T == ember::GgmlType::IQ3_XXS || T == ember::GgmlType::IQ3_S ||
         T == ember::GgmlType::IQ2_XXS || T == ember::GgmlType::IQ2_XS);
    static constexpr uint32_t kU64Words =
        (T == ember::GgmlType::IQ3_XXS) ? 128u :
        (T == ember::GgmlType::IQ3_S)   ? 256u :
        (T == ember::GgmlType::IQ2_XXS) ? 256u :
        (T == ember::GgmlType::IQ2_XS)  ? 512u : 1u;
};

template <ember::GgmlType T, uint32_t WG>
__device__ __forceinline__ void load_iq_lds_grid(uint64_t* s_grid, uint32_t tid) {
    if constexpr (T == ember::GgmlType::IQ3_XXS) {
        const uint64_t* src = reinterpret_cast<const uint64_t*>(::ember::iq::k_iq3xxs_grid);
        for (uint32_t i = tid; i < 128u; i += WG) s_grid[i] = src[i];
    } else if constexpr (T == ember::GgmlType::IQ3_S) {
        const uint64_t* src = reinterpret_cast<const uint64_t*>(::ember::iq::k_iq3s_grid);
        for (uint32_t i = tid; i < 256u; i += WG) s_grid[i] = src[i];
    } else if constexpr (T == ember::GgmlType::IQ2_XXS) {
        for (uint32_t i = tid; i < 256u; i += WG) s_grid[i] = ::ember::iq::k_iq2xxs_grid[i];
    } else if constexpr (T == ember::GgmlType::IQ2_XS) {
        for (uint32_t i = tid; i < 512u; i += WG) s_grid[i] = ::ember::iq::k_iq2xs_grid[i];
    } else {
        (void)s_grid;
        (void)tid;
    }
}

template <ember::GgmlType T, bool NT>
__device__ __forceinline__ void decode_chunk_iq_lds(const uint8_t* blk, uint32_t chunk, float* v,
                                                    const uint64_t* s_grid) {
    if constexpr (T == ember::GgmlType::IQ3_XXS) {
        decode_iq3xxs_impl<NT>(blk, chunk, v, reinterpret_cast<const uint32_t*>(s_grid));
    } else if constexpr (T == ember::GgmlType::IQ3_S) {
        decode_iq3s_impl<NT>(blk, chunk, v, reinterpret_cast<const uint32_t*>(s_grid));
    } else if constexpr (T == ember::GgmlType::IQ2_XXS) {
        decode_iq2xxs_impl<NT>(blk, chunk, v, s_grid);
    } else if constexpr (T == ember::GgmlType::IQ2_XS) {
        decode_iq2xs_impl<NT>(blk, chunk, v, s_grid);
    } else {
        (void)s_grid;
        decode_chunk<T, NT>(blk, chunk, v);
    }
}

__device__ __forceinline__ float bf16_dot2(uint32_t a_pk, uint32_t b_pk, float c) {
#if defined(__GFX11__) || defined(__GFX12__)
    using v2s = short __attribute__((ext_vector_type(2)));
    v2s va, vb;
    __builtin_memcpy(&va, &a_pk, 4);
    __builtin_memcpy(&vb, &b_pk, 4);
    return __builtin_amdgcn_fdot2_f32_bf16(va, vb, c, false);
#else
    const float a0 = u32_as_f32(a_pk << 16);
    const float a1 = u32_as_f32(a_pk & 0xFFFF0000u);
    const float b0 = u32_as_f32(b_pk << 16);
    const float b1 = u32_as_f32(b_pk & 0xFFFF0000u);
    return fmaf(a1, b1, fmaf(a0, b0, c));
#endif
}

template <kern::XKind XK> __device__ __forceinline__ float dot32(const float (&v)[32], const void* xrow) {
    float acc = 0.0f;
    if constexpr (XK == kern::XKind::F32) {
        const uint8_t* x = static_cast<const uint8_t*>(xrow);
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const uint4 w = ld_u128(x + 16 * q);
            acc = fmaf(v[4 * q + 0], u32_as_f32(w.x), acc);
            acc = fmaf(v[4 * q + 1], u32_as_f32(w.y), acc);
            acc = fmaf(v[4 * q + 2], u32_as_f32(w.z), acc);
            acc = fmaf(v[4 * q + 3], u32_as_f32(w.w), acc);
        }
    } else {
        const uint8_t* x = static_cast<const uint8_t*>(xrow);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint4 w = ld_u128(x + 16 * q);
            acc = fmaf(v[8 * q + 0], u32_as_f32(w.x << 16), acc);
            acc = fmaf(v[8 * q + 1], u32_as_f32(w.x & 0xFFFF0000u), acc);
            acc = fmaf(v[8 * q + 2], u32_as_f32(w.y << 16), acc);
            acc = fmaf(v[8 * q + 3], u32_as_f32(w.y & 0xFFFF0000u), acc);
            acc = fmaf(v[8 * q + 4], u32_as_f32(w.z << 16), acc);
            acc = fmaf(v[8 * q + 5], u32_as_f32(w.z & 0xFFFF0000u), acc);
            acc = fmaf(v[8 * q + 6], u32_as_f32(w.w << 16), acc);
            acc = fmaf(v[8 * q + 7], u32_as_f32(w.w & 0xFFFF0000u), acc);
        }
    }
    return acc;
}

__device__ __forceinline__ uint32_t div_pow2_or_u32(uint32_t num, uint32_t den) {
    return ((den & (den - 1u)) == 0u) ? (num >> uint32_t(__ffs(int(den)) - 1)) : (num / den);
}

__device__ __forceinline__ float side_scale_chunk(const float* side, uint32_t n_for_side,
                                                  uint32_t side_bn, uint32_t side_bk, uint32_t K,
                                                  uint64_t k0) {
    if (side_bk == 0) return 1.0f;
    const uint32_t kb = div_pow2_or_u32(K, side_bk);
    const uint32_t bk = ((side_bk & (side_bk - 1u)) == 0u)
                            ? uint32_t(k0 >> uint32_t(__ffs(int(side_bk)) - 1))
                            : (uint32_t(k0 >> 5) / (side_bk >> 5));
    return side[div_pow2_or_u32(n_for_side, side_bn) * kb + bk];
}

// 36 bytes = 9 dwords -> gcd(9, 32) == 1 (zero LDS bank conflicts).
struct Q8_1_Lds {
    int32_t q[8];
    float d;
};

template <kern::XKind XK>
__device__ __forceinline__ void quantize_x32_warp(const void* __restrict__ xrow, uint64_t k0,
                                                  uint32_t lane, Q8_1_Lds& dst) {
    float xv;
    if constexpr (XK == kern::XKind::F32) {
        xv = static_cast<const float*>(xrow)[k0 + lane];
    } else {
        xv = bf16_to_f32(static_cast<const uint16_t*>(xrow)[k0 + lane]);
    }
    float amax = fabsf(xv);
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) amax = fmaxf(amax, __shfl_xor(amax, s, 32));
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = int(rintf(xv * inv_d));
    q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
    uint32_t b = uint32_t(uint8_t(int8_t(q)));
    b |= (__shfl_xor(b, 1, 32) << 8);
    b |= (__shfl_xor(b, 2, 32) << 16);
    if ((lane & 3u) == 0u) dst.q[lane >> 2] = int32_t(b);
    if (lane == 0u) dst.d = d;
}

static __device__ __forceinline__ uint32_t q8_quant_byte(float v, float inv_d) {
    int q = int(rintf(v * inv_d));
    q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
    return uint32_t(uint8_t(int8_t(q)));
}

// Quarter-warp (8 lanes) Q8_1 quantization: 4 blocks quantized per wave32.
// Bit-exact with quantize_x32_warp (fmaxf is associative/commutative for finite inputs).
template <kern::XKind XK>
__device__ __forceinline__ void quantize_x32_q8lane(const void* __restrict__ xrow, uint64_t k0,
                                                    uint32_t sub_lane, Q8_1_Lds& dst) {
    float f0, f1, f2, f3;
    if constexpr (XK == kern::XKind::F32) {
        const uint4 raw =
            ld_u128(static_cast<const uint8_t*>(xrow) + (k0 + uint64_t(sub_lane) * 4u) * 4u);
        f0 = u32_as_f32(raw.x);
        f1 = u32_as_f32(raw.y);
        f2 = u32_as_f32(raw.z);
        f3 = u32_as_f32(raw.w);
    } else {
        const uint8_t* xp = static_cast<const uint8_t*>(xrow) + (k0 + uint64_t(sub_lane) * 4u) * 2u;
        const uint32_t w01 = ld_u32(xp);
        const uint32_t w23 = ld_u32(xp + 4);
        f0 = u32_as_f32(w01 << 16);
        f1 = u32_as_f32(w01 & 0xFFFF0000u);
        f2 = u32_as_f32(w23 << 16);
        f3 = u32_as_f32(w23 & 0xFFFF0000u);
    }
    float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 8));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 8));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 8));
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const uint32_t packed = q8_quant_byte(f0, inv_d) | (q8_quant_byte(f1, inv_d) << 8) |
                            (q8_quant_byte(f2, inv_d) << 16) | (q8_quant_byte(f3, inv_d) << 24);
    dst.q[sub_lane] = int32_t(packed);
    if (sub_lane == 0u) dst.d = d;
}

template <int MAXM>
__device__ __forceinline__ void wave_reduce_groups(float (&acc)[MAXM], uint32_t lanes) {
    for (uint32_t s = lanes >> 1; s > 0; s >>= 1) {
#pragma unroll
        for (uint32_t m = 0; m < MAXM; ++m) acc[m] += __shfl_xor(acc[m], s, 32);
    }
}

template <int MAXM>
__device__ __forceinline__ void row_reduce_all(float (&acc)[MAXM], uint32_t lanes, uint32_t r,
                                               uint32_t l, float* __restrict__ s_red) {
    const uint32_t wlanes = (lanes < 32u) ? lanes : 32u;
    wave_reduce_groups(acc, wlanes);
    if (lanes > 32u) {
        __syncthreads();
        const uint32_t warps_per_row = lanes >> 5;
        if ((l & 31u) == 0u) {
            const uint32_t w = l >> 5;
#pragma unroll
            for (uint32_t m = 0; m < MAXM; ++m) {
                s_red[(r * warps_per_row + w) * MAXM + m] = acc[m];
            }
        }
        __syncthreads();
        if (l == 0u) {
#pragma unroll
            for (uint32_t m = 0; m < MAXM; ++m) acc[m] = 0.0f;
            for (uint32_t w = 0; w < warps_per_row; ++w) {
#pragma unroll
                for (uint32_t m = 0; m < MAXM; ++m) {
                    acc[m] += s_red[(r * warps_per_row + w) * MAXM + m];
                }
            }
        }
    }
}

} // namespace ember::dev

namespace ember::kern::detail {

constexpr uint32_t kWG = 256;
constexpr uint32_t kMaxMoeM = 16;
constexpr uint32_t kSideBlockN = 128;

inline uint32_t pow2_floor(uint32_t x) {
    uint32_t p = 1;
    while (p * 2 <= x && p < 32) p *= 2;
    return p;
}

template <GgmlType T> __device__ __host__ inline uint32_t blocks_per_row(uint64_t K) {
    return uint32_t(K / ::ember::dev::QGeom<T>::vals);
}

inline void check_hip_launch(const char* file, int line, const char* name) {
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        throw std::runtime_error(std::string("HIP launch error at ") + file + ":" +
                                 std::to_string(line) + ": " + name + ": " +
                                 hipGetErrorString(e));
    }
}

template <int MAXM> struct GemvTileCfg {
    static constexpr uint32_t kTile32 = (MAXM == 1) ? 128u : ((MAXM <= 8) ? 64u : 32u);
};

template <GgmlType T, int MAXM> struct GemvTileCfgT {
    static constexpr uint32_t kTile32 = (MAXM == 1) ? 128u : ((MAXM <= 8) ? 64u : 32u);
};

// Streaming 128-bit coalesced FMA without float[32] register arrays for F32/F16/BF16.
// Iterates consecutive 128-bit vectors across lanes so each wave32 issues 512B coalesced loads.
template <GgmlType T, XKind XK, int MAXM>
__device__ __forceinline__ void stream_fp_gemv(const uint8_t* __restrict__ wrow,
                                               const float* __restrict__ side, uint32_t side_bn,
                                               uint32_t side_bk, uint32_t n_for_side,
                                               const void* __restrict__ x, uint32_t M, uint64_t K,
                                               uint32_t l, uint32_t lanes, float (&acc)[MAXM]) {
    const bool has_2d = (side_bk > 0 && side != nullptr);
    const uint32_t kb = has_2d ? ::ember::dev::div_pow2_or_u32(uint32_t(K), side_bk) : 1u;
    const uint32_t row_s =
        has_2d ? (::ember::dev::div_pow2_or_u32(n_for_side, side_bn) * kb) : 0u;
    constexpr uint32_t elem_bytes = (XK == XKind::F32) ? 4u : 2u;
    const uint8_t* x_ptrs[MAXM];
#pragma unroll
    for (uint32_t m = 0; m < MAXM; ++m) {
        x_ptrs[m] = (m < M) ? (static_cast<const uint8_t*>(x) + uint64_t(m) * K * elem_bytes)
                            : nullptr;
    }

#if defined(__GFX12__)
    constexpr uint32_t kStep =
        (T == GgmlType::F32) ? 4u : ((T == GgmlType::F8_E4M3) ? 16u : 8u);
#else
    constexpr uint32_t kStep = (T == GgmlType::F32) ? 4u : 8u;
#endif
    const uint32_t v_per_bk = has_2d ? (side_bk / kStep) : 1u;
    const bool pow2_bk = has_2d && ((v_per_bk & (v_per_bk - 1u)) == 0u);
    const uint32_t bk_shift = pow2_bk ? uint32_t(__ffs(int(v_per_bk)) - 1) : 0u;
    const uint32_t step_q = (has_2d && !pow2_bk) ? (lanes / v_per_bk) : 0u;
    const uint32_t step_r = (has_2d && !pow2_bk) ? (lanes - step_q * v_per_bk) : 0u;
    uint32_t bk_idx = (has_2d && !pow2_bk) ? (l / v_per_bk) : 0u;
    uint32_t bk_rem = (has_2d && !pow2_bk) ? (l - bk_idx * v_per_bk) : 0u;

    if constexpr (T == GgmlType::F32) {
        const uint32_t nvec = uint32_t(K / 4);
        for (uint32_t v = l; v < nvec; v += lanes) {
            const uint4 w = ::ember::dev::load_u128_a16<true>(wrow + uint64_t(v) * 16);
            const float w0 = ::ember::dev::u32_as_f32(w.x);
            const float w1 = ::ember::dev::u32_as_f32(w.y);
            const float w2 = ::ember::dev::u32_as_f32(w.z);
            const float w3 = ::ember::dev::u32_as_f32(w.w);
            const uint64_t kq = uint64_t(v) * 4;
            const float sc = has_2d ? side[row_s + (pow2_bk ? (v >> bk_shift) : bk_idx)] : 1.0f;
#pragma unroll
            for (uint32_t m = 0; m < MAXM; ++m) {
                if (m < M) {
                    float a = 0.0f;
                    if constexpr (XK == XKind::F32) {
                        const uint4 xv = ::ember::dev::ld_u128(x_ptrs[m] + kq * 4);
                        a = fmaf(w0, ::ember::dev::u32_as_f32(xv.x), a);
                        a = fmaf(w1, ::ember::dev::u32_as_f32(xv.y), a);
                        a = fmaf(w2, ::ember::dev::u32_as_f32(xv.z), a);
                        a = fmaf(w3, ::ember::dev::u32_as_f32(xv.w), a);
                    } else {
                        const uint8_t* xp = x_ptrs[m] + kq * 2;
                        const uint32_t x01 = ::ember::dev::ld_u32(xp);
                        const uint32_t x23 = ::ember::dev::ld_u32(xp + 4);
                        a = fmaf(w0, ::ember::dev::u32_as_f32(x01 << 16), a);
                        a = fmaf(w1, ::ember::dev::u32_as_f32(x01 & 0xFFFF0000u), a);
                        a = fmaf(w2, ::ember::dev::u32_as_f32(x23 << 16), a);
                        a = fmaf(w3, ::ember::dev::u32_as_f32(x23 & 0xFFFF0000u), a);
                    }
                    acc[m] += has_2d ? (sc * a) : a;
                }
            }
            if (has_2d && !pow2_bk) {
                bk_idx += step_q;
                bk_rem += step_r;
                if (bk_rem >= v_per_bk) {
                    bk_rem -= v_per_bk;
                    ++bk_idx;
                }
            }
        }
#if defined(__GFX12__)
    } else if constexpr (T == GgmlType::F8_E4M3) {
        const uint32_t nvec = uint32_t(K / 16);
        using f32x2 = float __attribute__((ext_vector_type(2)));
        for (uint32_t v = l; v < nvec; v += lanes) {
            const uint4 w = ::ember::dev::load_u128_a16<true>(wrow + uint64_t(v) * 16);
            const uint32_t words[4] = {w.x, w.y, w.z, w.w};
            float wv[16];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const f32x2 p0 = __builtin_amdgcn_cvt_pk_f32_fp8(words[j], false);
                const f32x2 p1 = __builtin_amdgcn_cvt_pk_f32_fp8(words[j], true);
                wv[4 * j + 0] = p0[0];
                wv[4 * j + 1] = p0[1];
                wv[4 * j + 2] = p1[0];
                wv[4 * j + 3] = p1[1];
            }
            const uint64_t kq = uint64_t(v) * 16;
            const float sc = has_2d ? side[row_s + (pow2_bk ? (v >> bk_shift) : bk_idx)] : 1.0f;
#pragma unroll
            for (uint32_t m = 0; m < MAXM; ++m) {
                if (m < M) {
                    float a = 0.0f;
                    if constexpr (XK == XKind::F32) {
                        const uint8_t* xp = x_ptrs[m] + kq * 4;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint4 xv = ::ember::dev::ld_u128(xp + 16 * j);
                            a = fmaf(wv[4 * j + 0], ::ember::dev::u32_as_f32(xv.x), a);
                            a = fmaf(wv[4 * j + 1], ::ember::dev::u32_as_f32(xv.y), a);
                            a = fmaf(wv[4 * j + 2], ::ember::dev::u32_as_f32(xv.z), a);
                            a = fmaf(wv[4 * j + 3], ::ember::dev::u32_as_f32(xv.w), a);
                        }
                    } else {
                        const uint8_t* xp = x_ptrs[m] + kq * 2;
#pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            const uint4 xv = ::ember::dev::ld_u128(xp + 16 * j);
                            a = fmaf(wv[8 * j + 0], ::ember::dev::u32_as_f32(xv.x << 16), a);
                            a = fmaf(wv[8 * j + 1], ::ember::dev::u32_as_f32(xv.x & 0xFFFF0000u), a);
                            a = fmaf(wv[8 * j + 2], ::ember::dev::u32_as_f32(xv.y << 16), a);
                            a = fmaf(wv[8 * j + 3], ::ember::dev::u32_as_f32(xv.y & 0xFFFF0000u), a);
                            a = fmaf(wv[8 * j + 4], ::ember::dev::u32_as_f32(xv.z << 16), a);
                            a = fmaf(wv[8 * j + 5], ::ember::dev::u32_as_f32(xv.z & 0xFFFF0000u), a);
                            a = fmaf(wv[8 * j + 6], ::ember::dev::u32_as_f32(xv.w << 16), a);
                            a = fmaf(wv[8 * j + 7], ::ember::dev::u32_as_f32(xv.w & 0xFFFF0000u), a);
                        }
                    }
                    acc[m] += has_2d ? (sc * a) : a;
                }
            }
            if (has_2d && !pow2_bk) {
                bk_idx += step_q;
                bk_rem += step_r;
                if (bk_rem >= v_per_bk) {
                    bk_rem -= v_per_bk;
                    ++bk_idx;
                }
            }
        }
#endif
    } else if constexpr (T == GgmlType::BF16 && XK == XKind::BF16) {
        const uint32_t nvec = uint32_t(K / 8);
        for (uint32_t v = l; v < nvec; v += lanes) {
            const uint4 w = ::ember::dev::load_u128_a16<true>(wrow + uint64_t(v) * 16);
            const uint64_t kq = uint64_t(v) * 8;
            const float sc = has_2d ? side[row_s + (pow2_bk ? (v >> bk_shift) : bk_idx)] : 1.0f;
#pragma unroll
            for (uint32_t m = 0; m < MAXM; ++m) {
                if (m < M) {
                    const uint4 xv = ::ember::dev::ld_u128(x_ptrs[m] + kq * 2);
                    if (has_2d) {
                        float a = 0.0f;
                        a = ::ember::dev::bf16_dot2(w.x, xv.x, a);
                        a = ::ember::dev::bf16_dot2(w.y, xv.y, a);
                        a = ::ember::dev::bf16_dot2(w.z, xv.z, a);
                        a = ::ember::dev::bf16_dot2(w.w, xv.w, a);
                        acc[m] += sc * a;
                    } else {
                        acc[m] = ::ember::dev::bf16_dot2(w.x, xv.x, acc[m]);
                        acc[m] = ::ember::dev::bf16_dot2(w.y, xv.y, acc[m]);
                        acc[m] = ::ember::dev::bf16_dot2(w.z, xv.z, acc[m]);
                        acc[m] = ::ember::dev::bf16_dot2(w.w, xv.w, acc[m]);
                    }
                }
            }
            if (has_2d && !pow2_bk) {
                bk_idx += step_q;
                bk_rem += step_r;
                if (bk_rem >= v_per_bk) {
                    bk_rem -= v_per_bk;
                    ++bk_idx;
                }
            }
        }
    } else {
        // F16, BF16 (F32 x), or RDNA3 F8_E4M3: 8 values per vector step
        const uint32_t nvec = uint32_t(K / 8);
        for (uint32_t v = l; v < nvec; v += lanes) {
            float wv[8];
            if constexpr (T == GgmlType::F8_E4M3) {
                const uint2 w = ::ember::dev::load_u64_a8<true>(wrow + uint64_t(v) * 8);
                wv[0] = ::ember::dev::f8_e4m3_f32(uint8_t(w.x & 0xFFu));
                wv[1] = ::ember::dev::f8_e4m3_f32(uint8_t((w.x >> 8) & 0xFFu));
                wv[2] = ::ember::dev::f8_e4m3_f32(uint8_t((w.x >> 16) & 0xFFu));
                wv[3] = ::ember::dev::f8_e4m3_f32(uint8_t(w.x >> 24));
                wv[4] = ::ember::dev::f8_e4m3_f32(uint8_t(w.y & 0xFFu));
                wv[5] = ::ember::dev::f8_e4m3_f32(uint8_t((w.y >> 8) & 0xFFu));
                wv[6] = ::ember::dev::f8_e4m3_f32(uint8_t((w.y >> 16) & 0xFFu));
                wv[7] = ::ember::dev::f8_e4m3_f32(uint8_t(w.y >> 24));
            } else if constexpr (T == GgmlType::BF16) {
                const uint4 w = ::ember::dev::load_u128_a16<true>(wrow + uint64_t(v) * 16);
                wv[0] = ::ember::dev::u32_as_f32(w.x << 16);
                wv[1] = ::ember::dev::u32_as_f32(w.x & 0xFFFF0000u);
                wv[2] = ::ember::dev::u32_as_f32(w.y << 16);
                wv[3] = ::ember::dev::u32_as_f32(w.y & 0xFFFF0000u);
                wv[4] = ::ember::dev::u32_as_f32(w.z << 16);
                wv[5] = ::ember::dev::u32_as_f32(w.z & 0xFFFF0000u);
                wv[6] = ::ember::dev::u32_as_f32(w.w << 16);
                wv[7] = ::ember::dev::u32_as_f32(w.w & 0xFFFF0000u);
            } else {
                const uint4 w = ::ember::dev::load_u128_a16<true>(wrow + uint64_t(v) * 16);
                wv[0] = ::ember::dev::f16b_to_f32(uint16_t(w.x & 0xFFFFu));
                wv[1] = ::ember::dev::f16b_to_f32(uint16_t(w.x >> 16));
                wv[2] = ::ember::dev::f16b_to_f32(uint16_t(w.y & 0xFFFFu));
                wv[3] = ::ember::dev::f16b_to_f32(uint16_t(w.y >> 16));
                wv[4] = ::ember::dev::f16b_to_f32(uint16_t(w.z & 0xFFFFu));
                wv[5] = ::ember::dev::f16b_to_f32(uint16_t(w.z >> 16));
                wv[6] = ::ember::dev::f16b_to_f32(uint16_t(w.w & 0xFFFFu));
                wv[7] = ::ember::dev::f16b_to_f32(uint16_t(w.w >> 16));
            }
            const uint64_t kq = uint64_t(v) * 8;
            const float sc = has_2d ? side[row_s + (pow2_bk ? (v >> bk_shift) : bk_idx)] : 1.0f;
#pragma unroll
            for (uint32_t m = 0; m < MAXM; ++m) {
                if (m < M) {
                    float a = 0.0f;
                    if constexpr (XK == XKind::F32) {
                        const uint8_t* xp = x_ptrs[m] + kq * 4;
                        const uint4 x0 = ::ember::dev::ld_u128(xp);
                        const uint4 x1 = ::ember::dev::ld_u128(xp + 16);
                        a = fmaf(wv[0], ::ember::dev::u32_as_f32(x0.x), a);
                        a = fmaf(wv[1], ::ember::dev::u32_as_f32(x0.y), a);
                        a = fmaf(wv[2], ::ember::dev::u32_as_f32(x0.z), a);
                        a = fmaf(wv[3], ::ember::dev::u32_as_f32(x0.w), a);
                        a = fmaf(wv[4], ::ember::dev::u32_as_f32(x1.x), a);
                        a = fmaf(wv[5], ::ember::dev::u32_as_f32(x1.y), a);
                        a = fmaf(wv[6], ::ember::dev::u32_as_f32(x1.z), a);
                        a = fmaf(wv[7], ::ember::dev::u32_as_f32(x1.w), a);
                    } else {
                        const uint8_t* xp = x_ptrs[m] + kq * 2;
                        const uint4 xv = ::ember::dev::ld_u128(xp);
                        a = fmaf(wv[0], ::ember::dev::u32_as_f32(xv.x << 16), a);
                        a = fmaf(wv[1], ::ember::dev::u32_as_f32(xv.x & 0xFFFF0000u), a);
                        a = fmaf(wv[2], ::ember::dev::u32_as_f32(xv.y << 16), a);
                        a = fmaf(wv[3], ::ember::dev::u32_as_f32(xv.y & 0xFFFF0000u), a);
                        a = fmaf(wv[4], ::ember::dev::u32_as_f32(xv.z << 16), a);
                        a = fmaf(wv[5], ::ember::dev::u32_as_f32(xv.z & 0xFFFF0000u), a);
                        a = fmaf(wv[6], ::ember::dev::u32_as_f32(xv.w << 16), a);
                        a = fmaf(wv[7], ::ember::dev::u32_as_f32(xv.w & 0xFFFF0000u), a);
                    }
                    acc[m] += has_2d ? (sc * a) : a;
                }
            }
            if (has_2d && !pow2_bk) {
                bk_idx += step_q;
                bk_rem += step_r;
                if (bk_rem >= v_per_bk) {
                    bk_rem -= v_per_bk;
                    ++bk_idx;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// GEMV / dequant_rows kernel templates
// ---------------------------------------------------------------------------

template <GgmlType T, XKind XK, int MAXM>
__global__ void __launch_bounds__(kWG) k_gemv(const uint8_t* __restrict__ W,
                                              const float* __restrict__ side,
                                              uint32_t side_bn, uint32_t side_bk,
                                              const void* __restrict__ x, float* __restrict__ y,
                                              uint32_t M, uint32_t N, uint64_t K,
                                              uint32_t lanes, uint32_t rows_per_wg) {
    const uint32_t l = threadIdx.x % lanes;
    const uint32_t r = threadIdx.x / lanes;
    if (uint64_t(blockIdx.x) * rows_per_wg >= N) return;
    const uint64_t n = uint64_t(blockIdx.x) * rows_per_wg + r;
    const bool active = n < N;

    float acc[MAXM];
#pragma unroll
    for (uint32_t m = 0; m < MAXM; ++m) acc[m] = 0.0f;

    float* red_ptr = nullptr;

    if constexpr (T == GgmlType::Q8_0 || T == GgmlType::NVFP4) {
        constexpr uint32_t K_TILE_32 = GemvTileCfgT<T, MAXM>::kTile32;
        union Smem {
            ::ember::dev::Q8_1_Lds q8[MAXM][K_TILE_32];
            float red[8 * MAXM];
        };
        __shared__ Smem smem;
        red_ptr = smem.red;

        const uint32_t nb = blocks_per_row<T>(K);
        const uint8_t* wrow = active ? (W + n * (uint64_t(nb) * ::ember::dev::QGeom<T>::tbytes))
                                     : nullptr;
        const uint32_t b32_total = uint32_t(K / 32);
        const uint32_t qgrp = threadIdx.x >> 3;
        const uint32_t slane = threadIdx.x & 7u;
        constexpr uint32_t nqgrps = kWG >> 3;

        for (uint32_t k32_base = 0; k32_base < b32_total; k32_base += K_TILE_32) {
            const uint32_t rem = b32_total - k32_base;
            const uint32_t tile_b32 = (rem < K_TILE_32) ? rem : K_TILE_32;

            // Collaboratively quantize x[0..M)[k32_base..k32_base+tile_b32) into LDS (4 blks/warp).
            const uint32_t tasks = M * tile_b32;
            for (uint32_t t = qgrp; t < tasks; t += nqgrps) {
                const uint32_t m = (MAXM == 1) ? 0u : (t / tile_b32);
                const uint32_t bt = (MAXM == 1) ? t : (t % tile_b32);
                const uint64_t k0 = uint64_t(k32_base + bt) * 32;
                const void* xrow =
                    (XK == XKind::F32)
                        ? static_cast<const void*>(static_cast<const float*>(x) + uint64_t(m) * K)
                        : static_cast<const void*>(static_cast<const uint16_t*>(x) +
                                                   uint64_t(m) * K);
                ::ember::dev::quantize_x32_q8lane<XK>(xrow, k0, slane, smem.q8[m][bt]);
            }
            __syncthreads();

            if (active) {
                if constexpr (T == GgmlType::Q8_0) {
                    if constexpr (MAXM == 1) {
                        uint32_t bt = l;
                        for (; bt + lanes < tile_b32; bt += 2u * lanes) {
                            const uint32_t b0 = k32_base + bt;
                            const uint32_t b1 = b0 + lanes;
                            const uint8_t* blk0 = wrow + uint64_t(b0) * 34;
                            const uint8_t* blk1 = wrow + uint64_t(b1) * 34;
                            const uint16_t d0h = ::ember::dev::load_u16_a2<true>(blk0);
                            const uint4 q00 = ::ember::dev::load_u128_a2<true>(blk0 + 2);
                            const uint4 q01 = ::ember::dev::load_u128_a2<true>(blk0 + 18);
                            const uint16_t d1h = ::ember::dev::load_u16_a2<true>(blk1);
                            const uint4 q10 = ::ember::dev::load_u128_a2<true>(blk1 + 2);
                            const uint4 q11 = ::ember::dev::load_u128_a2<true>(blk1 + 18);
                            {
                                const ::ember::dev::Q8_1_Lds xv = smem.q8[0][bt];
                                int sumi = 0;
                                sumi = ::ember::dev::sudot4_ss(int(q00.x), xv.q[0], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q00.y), xv.q[1], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q00.z), xv.q[2], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q00.w), xv.q[3], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q01.x), xv.q[4], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q01.y), xv.q[5], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q01.z), xv.q[6], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q01.w), xv.q[7], sumi);
                                acc[0] += ::ember::dev::f16b_to_f32(d0h) * xv.d * float(sumi);
                            }
                            {
                                const ::ember::dev::Q8_1_Lds xv = smem.q8[0][bt + lanes];
                                int sumi = 0;
                                sumi = ::ember::dev::sudot4_ss(int(q10.x), xv.q[0], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q10.y), xv.q[1], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q10.z), xv.q[2], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q10.w), xv.q[3], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q11.x), xv.q[4], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q11.y), xv.q[5], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q11.z), xv.q[6], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q11.w), xv.q[7], sumi);
                                acc[0] += ::ember::dev::f16b_to_f32(d1h) * xv.d * float(sumi);
                            }
                        }
                        for (; bt < tile_b32; bt += lanes) {
                            const uint32_t b = k32_base + bt;
                            const uint8_t* blk = wrow + uint64_t(b) * 34;
                            const float dw =
                                ::ember::dev::f16b_to_f32(::ember::dev::load_u16_a2<true>(blk));
                            const uint4 q0 = ::ember::dev::load_u128_a2<true>(blk + 2);
                            const uint4 q1 = ::ember::dev::load_u128_a2<true>(blk + 18);
                            const ::ember::dev::Q8_1_Lds xv = smem.q8[0][bt];
                            int sumi = 0;
                            sumi = ::ember::dev::sudot4_ss(int(q0.x), xv.q[0], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q0.y), xv.q[1], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q0.z), xv.q[2], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q0.w), xv.q[3], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q1.x), xv.q[4], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q1.y), xv.q[5], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q1.z), xv.q[6], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q1.w), xv.q[7], sumi);
                            acc[0] += dw * xv.d * float(sumi);
                        }
                    } else {
                        for (uint32_t bt = l; bt < tile_b32; bt += lanes) {
                            const uint32_t b = k32_base + bt;
                            const uint8_t* blk = wrow + uint64_t(b) * 34;
                            const float dw =
                                ::ember::dev::f16b_to_f32(::ember::dev::load_u16_a2<true>(blk));
                            const uint4 q0 = ::ember::dev::load_u128_a2<true>(blk + 2);
                            const uint4 q1 = ::ember::dev::load_u128_a2<true>(blk + 18);
#pragma unroll
                            for (uint32_t m = 0; m < MAXM; ++m) {
                                if (m < M) {
                                    const int32_t* xp = smem.q8[m][bt].q;
                                    int sumi = 0;
                                    sumi = ::ember::dev::sudot4_ss(int(q0.x), xp[0], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q0.y), xp[1], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q0.z), xp[2], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q0.w), xp[3], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q1.x), xp[4], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q1.y), xp[5], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q1.z), xp[6], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q1.w), xp[7], sumi);
                                    acc[m] += dw * smem.q8[m][bt].d * float(sumi);
                                }
                            }
                        }
                    }
                } else {
                    // NVFP4: 64 vals/blk = 2 Q8_1 blocks
                    constexpr uint32_t lut0 = 0x03020100u, lut1 = 0x0C080604u,
                                       lut2 = 0xFDFEFF00u, lut3 = 0xF4F8FAFCu;
                    const uint32_t b64_base = k32_base >> 1;
                    const uint32_t tile_b64 = tile_b32 >> 1;
                    for (uint32_t b_loc = l; b_loc < tile_b64; b_loc += lanes) {
                        const uint32_t b = b64_base + b_loc;
                        const uint8_t* blk = wrow + uint64_t(b) * 36;
                        const uint32_t d4 = ::ember::dev::load_u32_a4<true>(blk);
                        const uint4 qs0 = ::ember::dev::load_u128_a4<true>(blk + 4);
                        const uint4 qs1 = ::ember::dev::load_u128_a4<true>(blk + 20);
                        const uint32_t qwords[8] = {qs0.x, qs0.y, qs0.z, qs0.w,
                                                    qs1.x, qs1.y, qs1.z, qs1.w};
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            const float dw =
                                ::ember::dev::ue4m3_half_f32(uint8_t((d4 >> (8 * s)) & 0xFFu));
                            const int2 qA = ::ember::dev::nib_lut16(qwords[2 * s + 0], lut0, lut1,
                                                                    lut2, lut3);
                            const int2 qB = ::ember::dev::nib_lut16(qwords[2 * s + 1], lut0, lut1,
                                                                    lut2, lut3);
                            const uint32_t bt32 = 2u * b_loc + uint32_t(s >> 1);
                            const int xoff = (s & 1) * 4;
#pragma unroll
                            for (uint32_t m = 0; m < MAXM; ++m) {
                                if (m < M) {
                                    const int32_t* xp = smem.q8[m][bt32].q + xoff;
                                    int sumi = 0;
                                    sumi = ::ember::dev::sudot4_ss(qA.x, xp[0], sumi);
                                    sumi = ::ember::dev::sudot4_ss(qB.x, xp[1], sumi);
                                    sumi = ::ember::dev::sudot4_ss(qA.y, xp[2], sumi);
                                    sumi = ::ember::dev::sudot4_ss(qB.y, xp[3], sumi);
                                    acc[m] += dw * smem.q8[m][bt32].d * float(sumi);
                                }
                            }
                        }
                    }
                }
            }
            if (k32_base + K_TILE_32 < b32_total) __syncthreads();
        }
    } else if constexpr (T == GgmlType::F32 || T == GgmlType::F16 || T == GgmlType::BF16 ||
                         T == GgmlType::F8_E4M3) {
        __shared__ float s_red[8 * MAXM];
        red_ptr = s_red;
        if (active) {
            const uint32_t nb = blocks_per_row<T>(K);
            const uint8_t* wrow = W + n * (uint64_t(nb) * ::ember::dev::QGeom<T>::tbytes);
            stream_fp_gemv<T, XK, MAXM>(wrow, side, side_bn, side_bk, uint32_t(n), x, M, K, l,
                                        lanes, acc);
        }
    } else {
        // Coalesced 32-value chunk iteration for Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, IQ2/3.
        __shared__ float s_red[8 * MAXM];
        __shared__ uint64_t s_iq_grid[::ember::dev::IqLdsGrid<T>::kU64Words];
        red_ptr = s_red;
        if constexpr (::ember::dev::IqLdsGrid<T>::kUseLds) {
            ::ember::dev::load_iq_lds_grid<T, kWG>(s_iq_grid, threadIdx.x);
            __syncthreads();
        }
        if (active) {
            constexpr uint32_t cpb = ::ember::dev::QGeom<T>::cpb;
            constexpr uint32_t elem_bytes = (XK == XKind::F32) ? 4u : 2u;
            const uint32_t nb = blocks_per_row<T>(K);
            const uint32_t nchunks = uint32_t(K / 32);
            const uint8_t* wrow = W + n * (uint64_t(nb) * ::ember::dev::QGeom<T>::tbytes);
            const uint8_t* x_ptrs[MAXM];
#pragma unroll
            for (uint32_t m = 0; m < MAXM; ++m) {
                x_ptrs[m] =
                    (m < M) ? (static_cast<const uint8_t*>(x) + uint64_t(m) * K * elem_bytes)
                            : nullptr;
            }

            for (uint32_t cidx = l; cidx < nchunks; cidx += lanes) {
                const uint32_t b = (cpb == 1) ? cidx : (cidx / cpb);
                const uint32_t c = (cpb == 1) ? 0u : (cidx % cpb);
                const uint8_t* blk = wrow + uint64_t(b) * ::ember::dev::QGeom<T>::tbytes;
                float v[32];
                if constexpr (::ember::dev::IqLdsGrid<T>::kUseLds) {
                    ::ember::dev::decode_chunk_iq_lds<T, true>(blk, c, v, s_iq_grid);
                } else {
                    ::ember::dev::decode_chunk<T, true>(blk, c, v);
                }
                const uint64_t k0_bytes = uint64_t(cidx) * 32u * elem_bytes;
#pragma unroll
                for (uint32_t m = 0; m < MAXM; ++m) {
                    if (m < M) {
                        acc[m] += ::ember::dev::dot32<XK>(v, x_ptrs[m] + k0_bytes);
                    }
                }
            }
        }
    }

    ::ember::dev::row_reduce_all(acc, lanes, r, l, red_ptr);

    if (active && l == 0) {
        if (side != nullptr && side_bk == 0) {
            const float sv = side[n / side_bn];
#pragma unroll
            for (uint32_t m = 0; m < MAXM; ++m) {
                if (m < M) y[uint64_t(m) * N + n] = acc[m] * sv;
            }
        } else {
#pragma unroll
            for (uint32_t m = 0; m < MAXM; ++m) {
                if (m < M) y[uint64_t(m) * N + n] = acc[m];
            }
        }
    }
}

// Multi-row-per-warp M=1 decode kernel for Q8_0 / NVFP4 (lanes=32, R rows/warp, WG threads).
// Uses quarter-warp Q8_1 quantization (4 blocks/warp) and 2-wide Q8_0 load hoisting when R==1.
template <GgmlType T, XKind XK, int R, uint32_t WG = kWG>
__global__ void __launch_bounds__(WG) k_gemv_q8_mr(const uint8_t* __restrict__ W,
                                                   const float* __restrict__ side,
                                                   uint32_t side_bn, uint32_t side_bk,
                                                   const void* __restrict__ x,
                                                   float* __restrict__ y, uint32_t N,
                                                   uint64_t K) {
    static_assert(T == GgmlType::Q8_0 || T == GgmlType::NVFP4, "Q8_0/NVFP4 only");
    constexpr uint32_t K_TILE_32 = 128u;
    constexpr uint32_t nwarps = WG >> 5;
    constexpr uint32_t nqgrps = WG >> 3;
    if (uint64_t(blockIdx.x) * nwarps * uint64_t(R) >= N) return;
    __shared__ ::ember::dev::Q8_1_Lds smem_q8[K_TILE_32];

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t qgrp = threadIdx.x >> 3;
    const uint32_t slane = threadIdx.x & 7u;
    const uint64_t row0 = (uint64_t(blockIdx.x) * nwarps + warp) * uint64_t(R);

    const uint32_t nb = blocks_per_row<T>(K);
    const uint64_t row_bytes = uint64_t(nb) * ::ember::dev::QGeom<T>::tbytes;
    const uint8_t* wrows[R];
#pragma unroll
    for (int ri = 0; ri < R; ++ri) {
        const uint64_t rn = row0 + uint64_t(ri);
        wrows[ri] = (rn < N) ? (W + rn * row_bytes) : nullptr;
    }

    float acc[R];
#pragma unroll
    for (int ri = 0; ri < R; ++ri) acc[ri] = 0.0f;

    const uint32_t b32_total = uint32_t(K / 32);
    for (uint32_t k32_base = 0; k32_base < b32_total; k32_base += K_TILE_32) {
        const uint32_t rem = b32_total - k32_base;
        const uint32_t tile_b32 = (rem < K_TILE_32) ? rem : K_TILE_32;

        for (uint32_t bt = qgrp; bt < tile_b32; bt += nqgrps) {
            const uint64_t k0 = uint64_t(k32_base + bt) * 32;
            ::ember::dev::quantize_x32_q8lane<XK>(x, k0, slane, smem_q8[bt]);
        }
        __syncthreads();

        if (row0 < N) {
            if constexpr (T == GgmlType::Q8_0) {
                if constexpr (R == 1) {
                    uint32_t bt = lane;
                    for (; bt + 32u < tile_b32; bt += 64u) {
                        const uint32_t b0 = k32_base + bt;
                        const uint32_t b1 = b0 + 32u;
                        const uint8_t* blk0 = wrows[0] + uint64_t(b0) * 34;
                        const uint8_t* blk1 = wrows[0] + uint64_t(b1) * 34;
                        const uint16_t d0h = ::ember::dev::load_u16_a2<true>(blk0);
                        const uint4 q00 = ::ember::dev::load_u128_a2<true>(blk0 + 2);
                        const uint4 q01 = ::ember::dev::load_u128_a2<true>(blk0 + 18);
                        const uint16_t d1h = ::ember::dev::load_u16_a2<true>(blk1);
                        const uint4 q10 = ::ember::dev::load_u128_a2<true>(blk1 + 2);
                        const uint4 q11 = ::ember::dev::load_u128_a2<true>(blk1 + 18);
                        {
                            const ::ember::dev::Q8_1_Lds xv = smem_q8[bt];
                            int sumi = 0;
                            sumi = ::ember::dev::sudot4_ss(int(q00.x), xv.q[0], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q00.y), xv.q[1], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q00.z), xv.q[2], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q00.w), xv.q[3], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q01.x), xv.q[4], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q01.y), xv.q[5], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q01.z), xv.q[6], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q01.w), xv.q[7], sumi);
                            acc[0] += ::ember::dev::f16b_to_f32(d0h) * xv.d * float(sumi);
                        }
                        {
                            const ::ember::dev::Q8_1_Lds xv = smem_q8[bt + 32u];
                            int sumi = 0;
                            sumi = ::ember::dev::sudot4_ss(int(q10.x), xv.q[0], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q10.y), xv.q[1], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q10.z), xv.q[2], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q10.w), xv.q[3], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q11.x), xv.q[4], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q11.y), xv.q[5], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q11.z), xv.q[6], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q11.w), xv.q[7], sumi);
                            acc[0] += ::ember::dev::f16b_to_f32(d1h) * xv.d * float(sumi);
                        }
                    }
                    for (; bt < tile_b32; bt += 32u) {
                        const uint32_t b = k32_base + bt;
                        const ::ember::dev::Q8_1_Lds xv = smem_q8[bt];
                        const uint8_t* blk = wrows[0] + uint64_t(b) * 34;
                        const float dw =
                            ::ember::dev::f16b_to_f32(::ember::dev::load_u16_a2<true>(blk));
                        const uint4 q0 = ::ember::dev::load_u128_a2<true>(blk + 2);
                        const uint4 q1 = ::ember::dev::load_u128_a2<true>(blk + 18);
                        int sumi = 0;
                        sumi = ::ember::dev::sudot4_ss(int(q0.x), xv.q[0], sumi);
                        sumi = ::ember::dev::sudot4_ss(int(q0.y), xv.q[1], sumi);
                        sumi = ::ember::dev::sudot4_ss(int(q0.z), xv.q[2], sumi);
                        sumi = ::ember::dev::sudot4_ss(int(q0.w), xv.q[3], sumi);
                        sumi = ::ember::dev::sudot4_ss(int(q1.x), xv.q[4], sumi);
                        sumi = ::ember::dev::sudot4_ss(int(q1.y), xv.q[5], sumi);
                        sumi = ::ember::dev::sudot4_ss(int(q1.z), xv.q[6], sumi);
                        sumi = ::ember::dev::sudot4_ss(int(q1.w), xv.q[7], sumi);
                        acc[0] += dw * xv.d * float(sumi);
                    }
                } else {
                    for (uint32_t bt = lane; bt < tile_b32; bt += 32u) {
                        const uint32_t b = k32_base + bt;
                        const ::ember::dev::Q8_1_Lds xv = smem_q8[bt];
#pragma unroll
                        for (int ri = 0; ri < R; ++ri) {
                            if (wrows[ri] != nullptr) {
                                const uint8_t* blk = wrows[ri] + uint64_t(b) * 34;
                                const float dw = ::ember::dev::f16b_to_f32(
                                    ::ember::dev::load_u16_a2<true>(blk));
                                const uint4 q0 = ::ember::dev::load_u128_a2<true>(blk + 2);
                                const uint4 q1 = ::ember::dev::load_u128_a2<true>(blk + 18);
                                int sumi = 0;
                                sumi = ::ember::dev::sudot4_ss(int(q0.x), xv.q[0], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q0.y), xv.q[1], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q0.z), xv.q[2], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q0.w), xv.q[3], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q1.x), xv.q[4], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q1.y), xv.q[5], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q1.z), xv.q[6], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q1.w), xv.q[7], sumi);
                                acc[ri] += dw * xv.d * float(sumi);
                            }
                        }
                    }
                }
            } else {
                constexpr uint32_t lut0 = 0x03020100u, lut1 = 0x0C080604u,
                                   lut2 = 0xFDFEFF00u, lut3 = 0xF4F8FAFCu;
                const uint32_t b64_base = k32_base >> 1;
                const uint32_t tile_b64 = tile_b32 >> 1;
                for (uint32_t b_loc = lane; b_loc < tile_b64; b_loc += 32u) {
                    const uint32_t b = b64_base + b_loc;
                    const ::ember::dev::Q8_1_Lds xv0 = smem_q8[2u * b_loc + 0u];
                    const ::ember::dev::Q8_1_Lds xv1 = smem_q8[2u * b_loc + 1u];
                    uint32_t d4[R];
                    uint4 qs0[R], qs1[R];
#pragma unroll
                    for (int ri = 0; ri < R; ++ri) {
                        if (wrows[ri] != nullptr) {
                            const uint8_t* blk = wrows[ri] + uint64_t(b) * 36;
                            d4[ri] = ::ember::dev::load_u32_a4<true>(blk);
                            qs0[ri] = ::ember::dev::load_u128_a4<true>(blk + 4);
                            qs1[ri] = ::ember::dev::load_u128_a4<true>(blk + 20);
                        } else {
                            d4[ri] = 0u;
                            qs0[ri] = make_uint4(0u, 0u, 0u, 0u);
                            qs1[ri] = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
#pragma unroll
                    for (int ri = 0; ri < R; ++ri) {
                        if (wrows[ri] != nullptr) {
                            const uint32_t qwords[8] = {qs0[ri].x, qs0[ri].y, qs0[ri].z, qs0[ri].w,
                                                        qs1[ri].x, qs1[ri].y, qs1[ri].z, qs1[ri].w};
#pragma unroll
                            for (int s = 0; s < 4; ++s) {
                                const ::ember::dev::Q8_1_Lds& xv = (s < 2) ? xv0 : xv1;
                                const int xoff = (s & 1) * 4;
                                const float dw = ::ember::dev::ue4m3_half_f32(
                                    uint8_t((d4[ri] >> (8 * s)) & 0xFFu));
                                const int2 qA = ::ember::dev::nib_lut16(qwords[2 * s + 0], lut0,
                                                                        lut1, lut2, lut3);
                                const int2 qB = ::ember::dev::nib_lut16(qwords[2 * s + 1], lut0,
                                                                        lut1, lut2, lut3);
                                int sumi = 0;
                                sumi = ::ember::dev::sudot4_ss(qA.x, xv.q[xoff + 0], sumi);
                                sumi = ::ember::dev::sudot4_ss(qB.x, xv.q[xoff + 1], sumi);
                                sumi = ::ember::dev::sudot4_ss(qA.y, xv.q[xoff + 2], sumi);
                                sumi = ::ember::dev::sudot4_ss(qB.y, xv.q[xoff + 3], sumi);
                                acc[ri] += dw * xv.d * float(sumi);
                            }
                        }
                    }
                }
            }
        }
        if (k32_base + K_TILE_32 < b32_total) __syncthreads();
    }

#pragma unroll
    for (int ri = 0; ri < R; ++ri) {
        acc[ri] += __shfl_xor(acc[ri], 16, 32);
        acc[ri] += __shfl_xor(acc[ri], 8, 32);
        acc[ri] += __shfl_xor(acc[ri], 4, 32);
        acc[ri] += __shfl_xor(acc[ri], 2, 32);
        acc[ri] += __shfl_xor(acc[ri], 1, 32);
    }

    if (lane == 0u) {
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            const uint64_t rn = row0 + uint64_t(ri);
            if (rn < N) {
                float out = acc[ri];
                if (side != nullptr && side_bk == 0u) out *= side[rn / side_bn];
                y[rn] = out;
            }
        }
    }
}

// Multi-row-per-warp batched decode kernel for Q8_0 / NVFP4 (2 <= M <= 16, lanes=32, R rows/warp).
// Reuses each LDS Q8_1 activation block across R weight rows and cuts WG x-quantization by R×.
// Preserves exact lanes=32 ascending block accumulation + wave32 shuffle reduction -> bit-exact with M=1.
template <GgmlType T, XKind XK, int MAXM, int R>
__global__ void __launch_bounds__(kWG)
k_gemv_q8_mr_batched(const uint8_t* __restrict__ W, const float* __restrict__ side,
                     uint32_t side_bn, uint32_t side_bk, const void* __restrict__ x,
                     float* __restrict__ y, uint32_t M, uint32_t N, uint64_t K) {
    static_assert(T == GgmlType::Q8_0 || T == GgmlType::NVFP4, "Q8_0/NVFP4 only");
    constexpr uint32_t K_TILE_32 = GemvTileCfgT<T, MAXM>::kTile32;
    constexpr uint32_t nwarps = kWG >> 5;
    constexpr uint32_t nqgrps = kWG >> 3;
    if (uint64_t(blockIdx.x) * nwarps * uint64_t(R) >= N) return;
    __shared__ ::ember::dev::Q8_1_Lds smem_q8[MAXM][K_TILE_32];

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t qgrp = threadIdx.x >> 3;
    const uint32_t slane = threadIdx.x & 7u;
    const uint64_t row0 = (uint64_t(blockIdx.x) * nwarps + warp) * uint64_t(R);

    const uint32_t nb = blocks_per_row<T>(K);
    const uint64_t row_bytes = uint64_t(nb) * ::ember::dev::QGeom<T>::tbytes;
    const uint8_t* wrows[R];
#pragma unroll
    for (int ri = 0; ri < R; ++ri) {
        const uint64_t rn = row0 + uint64_t(ri);
        wrows[ri] = (rn < N) ? (W + rn * row_bytes) : nullptr;
    }

    float acc[R][MAXM];
#pragma unroll
    for (int ri = 0; ri < R; ++ri) {
#pragma unroll
        for (uint32_t m = 0; m < MAXM; ++m) acc[ri][m] = 0.0f;
    }

    const uint32_t b32_total = uint32_t(K / 32);
    for (uint32_t k32_base = 0; k32_base < b32_total; k32_base += K_TILE_32) {
        const uint32_t rem = b32_total - k32_base;
        const uint32_t tile_b32 = (rem < K_TILE_32) ? rem : K_TILE_32;

        const uint32_t tasks = M * tile_b32;
        for (uint32_t t = qgrp; t < tasks; t += nqgrps) {
            const uint32_t m = t / tile_b32;
            const uint32_t bt = t % tile_b32;
            const uint64_t k0 = uint64_t(k32_base + bt) * 32;
            const void* xrow =
                (XK == XKind::F32)
                    ? static_cast<const void*>(static_cast<const float*>(x) + uint64_t(m) * K)
                    : static_cast<const void*>(static_cast<const uint16_t*>(x) + uint64_t(m) * K);
            ::ember::dev::quantize_x32_q8lane<XK>(xrow, k0, slane, smem_q8[m][bt]);
        }
        __syncthreads();

        if (row0 < N) {
            if constexpr (T == GgmlType::Q8_0) {
                for (uint32_t bt = lane; bt < tile_b32; bt += 32u) {
                    const uint32_t b = k32_base + bt;
                    float dw[R];
                    uint4 wq0[R], wq1[R];
#pragma unroll
                    for (int ri = 0; ri < R; ++ri) {
                        if (wrows[ri] != nullptr) {
                            const uint8_t* blk = wrows[ri] + uint64_t(b) * 34;
                            dw[ri] = ::ember::dev::f16b_to_f32(
                                ::ember::dev::load_u16_a2<true>(blk));
                            wq0[ri] = ::ember::dev::load_u128_a2<true>(blk + 2);
                            wq1[ri] = ::ember::dev::load_u128_a2<true>(blk + 18);
                        } else {
                            dw[ri] = 0.0f;
                            wq0[ri] = make_uint4(0u, 0u, 0u, 0u);
                            wq1[ri] = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
#pragma unroll
                    for (uint32_t m = 0; m < MAXM; ++m) {
                        if (m >= M) break;
                        const ::ember::dev::Q8_1_Lds xv = smem_q8[m][bt];
#pragma unroll
                        for (int ri = 0; ri < R; ++ri) {
                            if (wrows[ri] != nullptr) {
                                int sumi = 0;
                                sumi = ::ember::dev::sudot4_ss(int(wq0[ri].x), xv.q[0], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(wq0[ri].y), xv.q[1], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(wq0[ri].z), xv.q[2], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(wq0[ri].w), xv.q[3], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(wq1[ri].x), xv.q[4], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(wq1[ri].y), xv.q[5], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(wq1[ri].z), xv.q[6], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(wq1[ri].w), xv.q[7], sumi);
                                acc[ri][m] += dw[ri] * xv.d * float(sumi);
                            }
                        }
                    }
                }
            } else {
                constexpr uint32_t lut0 = 0x03020100u, lut1 = 0x0C080604u,
                                   lut2 = 0xFDFEFF00u, lut3 = 0xF4F8FAFCu;
                const uint32_t b64_base = k32_base >> 1;
                const uint32_t tile_b64 = tile_b32 >> 1;
                for (uint32_t b_loc = lane; b_loc < tile_b64; b_loc += 32u) {
                    const uint32_t b = b64_base + b_loc;
                    uint32_t d4[R];
#pragma unroll
                    for (int ri = 0; ri < R; ++ri) {
                        d4[ri] = (wrows[ri] != nullptr)
                                     ? ::ember::dev::load_u32_a4<true>(wrows[ri] + uint64_t(b) * 36)
                                     : 0u;
                    }
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        uint4 qsh[R];
#pragma unroll
                        for (int ri = 0; ri < R; ++ri) {
                            if (wrows[ri] != nullptr) {
                                const uint8_t* blk = wrows[ri] + uint64_t(b) * 36;
                                qsh[ri] = ::ember::dev::load_u128_a4<true>(blk + 4u + 16u * half);
                            } else {
                                qsh[ri] = make_uint4(0u, 0u, 0u, 0u);
                            }
                        }
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            const int s = half * 2 + sub;
                            float dw[R];
                            int2 qA[R], qB[R];
#pragma unroll
                            for (int ri = 0; ri < R; ++ri) {
                                dw[ri] = ::ember::dev::ue4m3_half_f32(
                                    uint8_t((d4[ri] >> (8 * s)) & 0xFFu));
                                const uint32_t w0 = (sub == 0) ? qsh[ri].x : qsh[ri].z;
                                const uint32_t w1 = (sub == 0) ? qsh[ri].y : qsh[ri].w;
                                qA[ri] = ::ember::dev::nib_lut16(w0, lut0, lut1, lut2, lut3);
                                qB[ri] = ::ember::dev::nib_lut16(w1, lut0, lut1, lut2, lut3);
                            }
                            const uint32_t bt32 = 2u * b_loc + uint32_t(half);
                            const int xoff = sub * 4;
#pragma unroll
                            for (uint32_t m = 0; m < MAXM; ++m) {
                                if (m >= M) break;
                                const int32_t* xp = smem_q8[m][bt32].q + xoff;
                                const int32_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                                const float xd = smem_q8[m][bt32].d;
#pragma unroll
                                for (int ri = 0; ri < R; ++ri) {
                                    if (wrows[ri] != nullptr) {
                                        int sumi = 0;
                                        sumi = ::ember::dev::sudot4_ss(qA[ri].x, x0, sumi);
                                        sumi = ::ember::dev::sudot4_ss(qB[ri].x, x1, sumi);
                                        sumi = ::ember::dev::sudot4_ss(qA[ri].y, x2, sumi);
                                        sumi = ::ember::dev::sudot4_ss(qB[ri].y, x3, sumi);
                                        acc[ri][m] += dw[ri] * xd * float(sumi);
                                    }
                                }
                            }
#ifdef __HIP_DEVICE_COMPILE__
                            __builtin_amdgcn_sched_barrier(0);
#endif
                        }
                    }
                }
            }
        }
        if (k32_base + K_TILE_32 < b32_total) __syncthreads();
    }

#pragma unroll
    for (int ri = 0; ri < R; ++ri) {
#pragma unroll
        for (uint32_t m = 0; m < MAXM; ++m) {
            if (m >= M) break;
            acc[ri][m] += __shfl_xor(acc[ri][m], 16, 32);
            acc[ri][m] += __shfl_xor(acc[ri][m], 8, 32);
            acc[ri][m] += __shfl_xor(acc[ri][m], 4, 32);
            acc[ri][m] += __shfl_xor(acc[ri][m], 2, 32);
            acc[ri][m] += __shfl_xor(acc[ri][m], 1, 32);
        }
    }

    if (lane == 0u) {
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            const uint64_t rn = row0 + uint64_t(ri);
            if (rn < N) {
                const float sv = (side != nullptr && side_bk == 0u) ? side[rn / side_bn] : 1.0f;
                const bool has_sv = (side != nullptr && side_bk == 0u);
#pragma unroll
                for (uint32_t m = 0; m < MAXM; ++m) {
                    if (m >= M) break;
                    y[uint64_t(m) * N + rn] = has_sv ? (acc[ri][m] * sv) : acc[ri][m];
                }
            }
        }
    }
}

template <GgmlType T>
__global__ void k_dequant_rows(const uint8_t* __restrict__ W, float* __restrict__ y,
                               uint64_t K, uint32_t lanes) {
    const uint64_t n = blockIdx.x;
    const uint32_t l = threadIdx.x % lanes;
    const uint32_t nb = blocks_per_row<T>(K);
    const uint32_t bpl = (nb + lanes - 1) / lanes;
    const uint32_t b0 = l * bpl;
    const uint32_t b1 = b0 + bpl < nb ? b0 + bpl : nb;
    const uint8_t* wrow = W + n * (uint64_t(nb) * ::ember::dev::QGeom<T>::tbytes);
    float* yrow = y + n * K;
    for (uint32_t b = b0; b < b1; ++b) {
        const uint8_t* blk = wrow + uint64_t(b) * ::ember::dev::QGeom<T>::tbytes;
        for (uint32_t c = 0; c < ::ember::dev::QGeom<T>::cpb; ++c) {
            float v[32];
            ::ember::dev::decode_chunk<T>(blk, c, v);
            const uint64_t k0 = uint64_t(b) * ::ember::dev::QGeom<T>::vals + uint64_t(c) * 32;
#pragma unroll
            for (uint32_t j = 0; j < 32; ++j) yrow[k0 + j] = v[j];
        }
    }
}

template <GgmlType T> void launch_dequant_t(rt::StreamHandle s, const void* w, void* y,
                                            uint32_t N, uint64_t K) {
    const uint32_t nb = blocks_per_row<T>(K);
    const uint32_t lanes = pow2_floor(nb);
    k_dequant_rows<T><<<dim3(N), dim3(lanes), 0, static_cast<hipStream_t>(s)>>>(
        static_cast<const uint8_t*>(w), static_cast<float*>(y), K, lanes);
    check_hip_launch(__FILE__, __LINE__, "k_dequant_rows");
}

template <GgmlType T, XKind XK> void launch_gemv_bucket_t(rt::StreamHandle s, const void* w,
                                                          const SideScale& side, const void* x,
                                                          void* y, uint32_t M, uint32_t N,
                                                          uint64_t K) {
    const uint32_t work_per_row =
        (T == GgmlType::F32)
            ? uint32_t(K / 4)
            : ((T == GgmlType::F16 || T == GgmlType::BF16 || T == GgmlType::F8_E4M3)
                   ? uint32_t(K / 8)
                   : ((T == GgmlType::NVFP4) ? uint32_t(K / 64) : uint32_t(K / 32)));
    const uint32_t side_bn = side.block_n ? side.block_n : 1;
    const float* side_ptr = static_cast<const float*>(side.data);
    hipStream_t st = static_cast<hipStream_t>(s);

    if constexpr (T == GgmlType::Q8_0) {
        if (M == 1u && work_per_row >= 32u && N >= 2048u && N <= 16384u) {
            if (N <= 4096u && K >= 4096u) {
                const uint32_t grid = ::ember::dev::rdna4_wave_pad_x((N + 15u) / 16u, 1u, 512u);
                k_gemv_q8_mr<T, XK, 1, 512u><<<dim3(grid), dim3(512u), 0, st>>>(
                    static_cast<const uint8_t*>(w), side_ptr, side_bn, side.block_k, x,
                    static_cast<float*>(y), N, K);
                check_hip_launch(__FILE__, __LINE__, "k_gemv_q8_mr<1,512>");
            } else {
                const uint32_t grid = ::ember::dev::rdna4_wave_pad_x((N + 7u) / 8u, 1u, kWG);
                k_gemv_q8_mr<T, XK, 1, kWG><<<dim3(grid), dim3(kWG), 0, st>>>(
                    static_cast<const uint8_t*>(w), side_ptr, side_bn, side.block_k, x,
                    static_cast<float*>(y), N, K);
                check_hip_launch(__FILE__, __LINE__, "k_gemv_q8_mr<1,256>");
            }
            return;
        }
    } else if constexpr (T == GgmlType::NVFP4) {
        if (M == 1u && work_per_row >= 32u && N >= 2048u) {
            if (N >= 6144u) {
                const uint32_t grid = ::ember::dev::rdna4_wave_pad_x((N + 31u) / 32u, 1u, kWG);
                k_gemv_q8_mr<T, XK, 4><<<dim3(grid), dim3(kWG), 0, st>>>(
                    static_cast<const uint8_t*>(w), side_ptr, side_bn, side.block_k, x,
                    static_cast<float*>(y), N, K);
                check_hip_launch(__FILE__, __LINE__, "k_gemv_q8_mr<4>");
            } else {
                const uint32_t grid = ::ember::dev::rdna4_wave_pad_x((N + 15u) / 16u, 1u, kWG);
                k_gemv_q8_mr<T, XK, 2><<<dim3(grid), dim3(kWG), 0, st>>>(
                    static_cast<const uint8_t*>(w), side_ptr, side_bn, side.block_k, x,
                    static_cast<float*>(y), N, K);
                check_hip_launch(__FILE__, __LINE__, "k_gemv_q8_mr<2>");
            }
            return;
        }
    }

    if constexpr (T == GgmlType::Q8_0 || T == GgmlType::NVFP4) {
        if (M >= 2u && M <= 16u && work_per_row >= 32u && N >= 2048u) {
            if (M <= 4u) {
                if (N >= 6144u) {
                    const uint32_t grid = ::ember::dev::rdna4_wave_pad_x((N + 31u) / 32u, 1u, kWG);
                    k_gemv_q8_mr_batched<T, XK, 4, 4><<<dim3(grid), dim3(kWG), 0, st>>>(
                        static_cast<const uint8_t*>(w), side_ptr, side_bn, side.block_k, x,
                        static_cast<float*>(y), M, N, K);
                    check_hip_launch(__FILE__, __LINE__, "k_gemv_q8_mr_batched<4,4>");
                } else {
                    const uint32_t grid = ::ember::dev::rdna4_wave_pad_x((N + 15u) / 16u, 1u, kWG);
                    k_gemv_q8_mr_batched<T, XK, 4, 2><<<dim3(grid), dim3(kWG), 0, st>>>(
                        static_cast<const uint8_t*>(w), side_ptr, side_bn, side.block_k, x,
                        static_cast<float*>(y), M, N, K);
                    check_hip_launch(__FILE__, __LINE__, "k_gemv_q8_mr_batched<4,2>");
                }
            } else if (M <= 8u) {
                if (N >= 6144u) {
                    const uint32_t grid = ::ember::dev::rdna4_wave_pad_x((N + 31u) / 32u, 1u, kWG);
                    k_gemv_q8_mr_batched<T, XK, 8, 4><<<dim3(grid), dim3(kWG), 0, st>>>(
                        static_cast<const uint8_t*>(w), side_ptr, side_bn, side.block_k, x,
                        static_cast<float*>(y), M, N, K);
                    check_hip_launch(__FILE__, __LINE__, "k_gemv_q8_mr_batched<8,4>");
                } else {
                    const uint32_t grid = ::ember::dev::rdna4_wave_pad_x((N + 15u) / 16u, 1u, kWG);
                    k_gemv_q8_mr_batched<T, XK, 8, 2><<<dim3(grid), dim3(kWG), 0, st>>>(
                        static_cast<const uint8_t*>(w), side_ptr, side_bn, side.block_k, x,
                        static_cast<float*>(y), M, N, K);
                    check_hip_launch(__FILE__, __LINE__, "k_gemv_q8_mr_batched<8,2>");
                }
            } else {
                const uint32_t grid = ::ember::dev::rdna4_wave_pad_x((N + 15u) / 16u, 1u, kWG);
                k_gemv_q8_mr_batched<T, XK, 16, 2><<<dim3(grid), dim3(kWG), 0, st>>>(
                    static_cast<const uint8_t*>(w), side_ptr, side_bn, side.block_k, x,
                    static_cast<float*>(y), M, N, K);
                check_hip_launch(__FILE__, __LINE__, "k_gemv_q8_mr_batched<16,2>");
            }
            return;
        }
    }

    uint32_t lanes = pow2_floor(work_per_row);
    const bool keep_lanes32 =
        ((T == GgmlType::Q8_0 && N >= 2048u && N <= 16384u) ||
         (T == GgmlType::NVFP4 && N >= 2048u)) &&
        work_per_row >= 32u;
    if (M <= 16 && lanes == 32u && !keep_lanes32) {
        while (lanes < 128u && (lanes * 2u) <= work_per_row &&
               ((N + (kWG / lanes) - 1u) / (kWG / lanes)) < 384u) {
            lanes *= 2u;
        }
    }
    const uint32_t rows_per_wg = kWG / lanes;
    const uint32_t grid = ::ember::dev::rdna4_wave_pad_x((N + rows_per_wg - 1) / rows_per_wg, 1u, kWG);

    if (M <= 1) {
        k_gemv<T, XK, 1><<<dim3(grid), dim3(kWG), 0, st>>>(
            static_cast<const uint8_t*>(w), side_ptr, side_bn, side.block_k, x,
            static_cast<float*>(y), M, N, K, lanes, rows_per_wg);
        check_hip_launch(__FILE__, __LINE__, "k_gemv<1>");
    } else if (M <= 4) {
        k_gemv<T, XK, 4><<<dim3(grid), dim3(kWG), 0, st>>>(
            static_cast<const uint8_t*>(w), side_ptr, side_bn, side.block_k, x,
            static_cast<float*>(y), M, N, K, lanes, rows_per_wg);
        check_hip_launch(__FILE__, __LINE__, "k_gemv<4>");
    } else if (M <= 8) {
        k_gemv<T, XK, 8><<<dim3(grid), dim3(kWG), 0, st>>>(
            static_cast<const uint8_t*>(w), side_ptr, side_bn, side.block_k, x,
            static_cast<float*>(y), M, N, K, lanes, rows_per_wg);
        check_hip_launch(__FILE__, __LINE__, "k_gemv<8>");
    } else if (M <= 16) {
        k_gemv<T, XK, 16><<<dim3(grid), dim3(kWG), 0, st>>>(
            static_cast<const uint8_t*>(w), side_ptr, side_bn, side.block_k, x,
            static_cast<float*>(y), M, N, K, lanes, rows_per_wg);
        check_hip_launch(__FILE__, __LINE__, "k_gemv<16>");
    } else {
        const uint64_t elem_bytes = (XK == XKind::F32) ? 4 : 2;
        for (uint32_t m0 = 0; m0 < M; m0 += 16) {
            const uint32_t slice = (M - m0 < 16) ? (M - m0) : 16;
            const void* xm = static_cast<const uint8_t*>(x) + uint64_t(m0) * K * elem_bytes;
            float* ym = static_cast<float*>(y) + uint64_t(m0) * N;
            k_gemv<T, XK, 16><<<dim3(grid), dim3(kWG), 0, st>>>(
                static_cast<const uint8_t*>(w), side_ptr, side_bn, side.block_k, xm, ym,
                slice, N, K, lanes, rows_per_wg);
            check_hip_launch(__FILE__, __LINE__, "k_gemv<16-slice>");
        }
    }
}

template <GgmlType T> void launch_gemv_t(rt::StreamHandle s, const void* w, const SideScale& side,
                                         const void* x, XKind xk, void* y, uint32_t M, uint32_t N,
                                         uint64_t K) {
    if (xk == XKind::F32) {
        launch_gemv_bucket_t<T, XKind::F32>(s, w, side, x, y, M, N, K);
    } else {
        launch_gemv_bucket_t<T, XKind::BF16>(s, w, side, x, y, M, N, K);
    }
}

// ---------------------------------------------------------------------------
// Grouped multi-output GEMV (gemv_multi) kernel templates
// ---------------------------------------------------------------------------

struct GemvMultiPlan {
    const uint8_t* w[kMaxGemvMulti]{};
    const float*   side[kMaxGemvMulti]{};
    float*         y[kMaxGemvMulti]{};
    uint32_t       side_bn[kMaxGemvMulti]{};
    uint32_t       side_bk[kMaxGemvMulti]{};
    uint32_t       n_end[kMaxGemvMulti]{};
    uint32_t       y_stride[kMaxGemvMulti]{};
    uint32_t       y_col_off[kMaxGemvMulti]{};
    uint32_t       n_targets = 0;
    uint32_t       total_N = 0;
};

__device__ __forceinline__ void resolve_multi_row(const GemvMultiPlan& plan, uint32_t n,
                                                  uint32_t& t_out, uint32_t& loc_n_out) {
    uint32_t t = 0u;
    uint32_t prev = 0u;
#pragma unroll
    for (uint32_t i = 0; i < kMaxGemvMulti; ++i) {
        if (i + 1u < plan.n_targets && n >= plan.n_end[i]) {
            t = i + 1u;
            prev = plan.n_end[i];
        }
    }
    t_out = t;
    loc_n_out = n - prev;
}

template <GgmlType T, XKind XK, int MAXM>
__global__ void __launch_bounds__(kWG) k_gemv_multi(GemvMultiPlan plan, const void* __restrict__ x,
                                                    uint32_t M, uint64_t K, uint32_t lanes,
                                                    uint32_t rows_per_wg) {
    const uint32_t l = threadIdx.x % lanes;
    const uint32_t r = threadIdx.x / lanes;
    if (uint64_t(blockIdx.x) * rows_per_wg >= plan.total_N) return;
    const uint64_t n = uint64_t(blockIdx.x) * rows_per_wg + r;
    const bool active = n < plan.total_N;

    uint32_t t = 0u;
    uint32_t loc_n = 0u;
    if (active) resolve_multi_row(plan, uint32_t(n), t, loc_n);

    float acc[MAXM];
#pragma unroll
    for (uint32_t m = 0; m < MAXM; ++m) acc[m] = 0.0f;

    float* red_ptr = nullptr;

    if constexpr (T == GgmlType::Q8_0 || T == GgmlType::NVFP4) {
        constexpr uint32_t K_TILE_32 = GemvTileCfgT<T, MAXM>::kTile32;
        union Smem {
            ::ember::dev::Q8_1_Lds q8[MAXM][K_TILE_32];
            float red[8 * MAXM];
        };
        __shared__ Smem smem;
        red_ptr = smem.red;

        const uint32_t nb = blocks_per_row<T>(K);
        const uint8_t* wrow =
            active ? (plan.w[t] + uint64_t(loc_n) * (uint64_t(nb) * ::ember::dev::QGeom<T>::tbytes))
                   : nullptr;
        const uint32_t b32_total = uint32_t(K / 32);
        const uint32_t qgrp = threadIdx.x >> 3;
        const uint32_t slane = threadIdx.x & 7u;
        constexpr uint32_t nqgrps = kWG >> 3;

        for (uint32_t k32_base = 0; k32_base < b32_total; k32_base += K_TILE_32) {
            const uint32_t rem = b32_total - k32_base;
            const uint32_t tile_b32 = (rem < K_TILE_32) ? rem : K_TILE_32;

            const uint32_t tasks = M * tile_b32;
            for (uint32_t tk = qgrp; tk < tasks; tk += nqgrps) {
                const uint32_t m = (MAXM == 1) ? 0u : (tk / tile_b32);
                const uint32_t bt = (MAXM == 1) ? tk : (tk % tile_b32);
                const uint64_t k0 = uint64_t(k32_base + bt) * 32;
                const void* xrow =
                    (XK == XKind::F32)
                        ? static_cast<const void*>(static_cast<const float*>(x) + uint64_t(m) * K)
                        : static_cast<const void*>(static_cast<const uint16_t*>(x) +
                                                   uint64_t(m) * K);
                ::ember::dev::quantize_x32_q8lane<XK>(xrow, k0, slane, smem.q8[m][bt]);
            }
            __syncthreads();

            if (active) {
                if constexpr (T == GgmlType::Q8_0) {
                    for (uint32_t bt = l; bt < tile_b32; bt += lanes) {
                        const uint32_t b = k32_base + bt;
                        const uint8_t* blk = wrow + uint64_t(b) * 34;
                        const float dw =
                            ::ember::dev::f16b_to_f32(::ember::dev::load_u16_a2<true>(blk));
                        const uint4 q0 = ::ember::dev::load_u128_a2<true>(blk + 2);
                        const uint4 q1 = ::ember::dev::load_u128_a2<true>(blk + 18);
#pragma unroll
                        for (uint32_t m = 0; m < MAXM; ++m) {
                            if (m < M) {
                                const int32_t* xp = smem.q8[m][bt].q;
                                int sumi = 0;
                                sumi = ::ember::dev::sudot4_ss(int(q0.x), xp[0], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q0.y), xp[1], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q0.z), xp[2], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q0.w), xp[3], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q1.x), xp[4], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q1.y), xp[5], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q1.z), xp[6], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q1.w), xp[7], sumi);
                                acc[m] += dw * smem.q8[m][bt].d * float(sumi);
                            }
                        }
                    }
                } else {
                    constexpr uint32_t lut0 = 0x03020100u, lut1 = 0x0C080604u,
                                       lut2 = 0xFDFEFF00u, lut3 = 0xF4F8FAFCu;
                    const uint32_t b64_base = k32_base >> 1;
                    const uint32_t tile_b64 = tile_b32 >> 1;
                    for (uint32_t b_loc = l; b_loc < tile_b64; b_loc += lanes) {
                        const uint32_t b = b64_base + b_loc;
                        const uint8_t* blk = wrow + uint64_t(b) * 36;
                        const uint32_t d4 = ::ember::dev::load_u32_a4<true>(blk);
                        const uint4 qs0 = ::ember::dev::load_u128_a4<true>(blk + 4);
                        const uint4 qs1 = ::ember::dev::load_u128_a4<true>(blk + 20);
                        const uint32_t qwords[8] = {qs0.x, qs0.y, qs0.z, qs0.w,
                                                    qs1.x, qs1.y, qs1.z, qs1.w};
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            const float dw =
                                ::ember::dev::ue4m3_half_f32(uint8_t((d4 >> (8 * s)) & 0xFFu));
                            const int2 qA = ::ember::dev::nib_lut16(qwords[2 * s + 0], lut0, lut1,
                                                                    lut2, lut3);
                            const int2 qB = ::ember::dev::nib_lut16(qwords[2 * s + 1], lut0, lut1,
                                                                    lut2, lut3);
                            const uint32_t bt32 = 2u * b_loc + uint32_t(s >> 1);
                            const int xoff = (s & 1) * 4;
#pragma unroll
                            for (uint32_t m = 0; m < MAXM; ++m) {
                                if (m < M) {
                                    const int32_t* xp = smem.q8[m][bt32].q + xoff;
                                    int sumi = 0;
                                    sumi = ::ember::dev::sudot4_ss(qA.x, xp[0], sumi);
                                    sumi = ::ember::dev::sudot4_ss(qB.x, xp[1], sumi);
                                    sumi = ::ember::dev::sudot4_ss(qA.y, xp[2], sumi);
                                    sumi = ::ember::dev::sudot4_ss(qB.y, xp[3], sumi);
                                    acc[m] += dw * smem.q8[m][bt32].d * float(sumi);
                                }
                            }
                        }
                    }
                }
            }
            if (k32_base + K_TILE_32 < b32_total) __syncthreads();
        }
    } else if constexpr (T == GgmlType::F32 || T == GgmlType::F16 || T == GgmlType::BF16 ||
                         T == GgmlType::F8_E4M3) {
        __shared__ float s_red[8 * MAXM];
        red_ptr = s_red;
        if (active) {
            const uint32_t nb = blocks_per_row<T>(K);
            const uint8_t* wrow =
                plan.w[t] + uint64_t(loc_n) * (uint64_t(nb) * ::ember::dev::QGeom<T>::tbytes);
            stream_fp_gemv<T, XK, MAXM>(wrow, plan.side[t], plan.side_bn[t], plan.side_bk[t], loc_n,
                                        x, M, K, l, lanes, acc);
        }
    } else {
        __shared__ float s_red[8 * MAXM];
        __shared__ uint64_t s_iq_grid[::ember::dev::IqLdsGrid<T>::kU64Words];
        red_ptr = s_red;
        if constexpr (::ember::dev::IqLdsGrid<T>::kUseLds) {
            ::ember::dev::load_iq_lds_grid<T, kWG>(s_iq_grid, threadIdx.x);
            __syncthreads();
        }
        if (active) {
            constexpr uint32_t cpb = ::ember::dev::QGeom<T>::cpb;
            constexpr uint32_t elem_bytes = (XK == XKind::F32) ? 4u : 2u;
            const uint32_t nb = blocks_per_row<T>(K);
            const uint32_t nchunks = uint32_t(K / 32);
            const uint8_t* wrow =
                plan.w[t] + uint64_t(loc_n) * (uint64_t(nb) * ::ember::dev::QGeom<T>::tbytes);
            const uint8_t* x_ptrs[MAXM];
#pragma unroll
            for (uint32_t m = 0; m < MAXM; ++m) {
                x_ptrs[m] =
                    (m < M) ? (static_cast<const uint8_t*>(x) + uint64_t(m) * K * elem_bytes)
                            : nullptr;
            }

            for (uint32_t cidx = l; cidx < nchunks; cidx += lanes) {
                const uint32_t b = (cpb == 1) ? cidx : (cidx / cpb);
                const uint32_t c = (cpb == 1) ? 0u : (cidx % cpb);
                const uint8_t* blk = wrow + uint64_t(b) * ::ember::dev::QGeom<T>::tbytes;
                float v[32];
                if constexpr (::ember::dev::IqLdsGrid<T>::kUseLds) {
                    ::ember::dev::decode_chunk_iq_lds<T, true>(blk, c, v, s_iq_grid);
                } else {
                    ::ember::dev::decode_chunk<T, true>(blk, c, v);
                }
                const uint64_t k0_bytes = uint64_t(cidx) * 32u * elem_bytes;
#pragma unroll
                for (uint32_t m = 0; m < MAXM; ++m) {
                    if (m < M) {
                        acc[m] += ::ember::dev::dot32<XK>(v, x_ptrs[m] + k0_bytes);
                    }
                }
            }
        }
    }

    ::ember::dev::row_reduce_all(acc, lanes, r, l, red_ptr);

    if (active && l == 0u) {
        const float* side_ptr = plan.side[t];
        const uint32_t side_bn = plan.side_bn[t];
        const uint32_t side_bk = plan.side_bk[t];
        float* y_ptr = plan.y[t];
        const uint32_t y_stride = plan.y_stride[t];
        const uint32_t y_col = plan.y_col_off[t] + loc_n;
        if (side_ptr != nullptr && side_bk == 0u) {
            const float sv = side_ptr[loc_n / side_bn];
#pragma unroll
            for (uint32_t m = 0; m < MAXM; ++m) {
                if (m < M) y_ptr[uint64_t(m) * y_stride + y_col] = acc[m] * sv;
            }
        } else {
#pragma unroll
            for (uint32_t m = 0; m < MAXM; ++m) {
                if (m < M) y_ptr[uint64_t(m) * y_stride + y_col] = acc[m];
            }
        }
    }
}

template <GgmlType T, XKind XK, int R>
__global__ void __launch_bounds__(kWG) k_gemv_multi_q8_mr(GemvMultiPlan plan,
                                                          const void* __restrict__ x, uint64_t K) {
    static_assert(T == GgmlType::Q8_0 || T == GgmlType::NVFP4, "Q8_0/NVFP4 only");
    constexpr uint32_t K_TILE_32 = 128u;
    constexpr uint32_t nwarps = kWG >> 5;
    constexpr uint32_t nqgrps = kWG >> 3;
    if (uint64_t(blockIdx.x) * nwarps * uint64_t(R) >= plan.total_N) return;
    __shared__ ::ember::dev::Q8_1_Lds smem_q8[K_TILE_32];

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t qgrp = threadIdx.x >> 3;
    const uint32_t slane = threadIdx.x & 7u;
    const uint64_t row0 = (uint64_t(blockIdx.x) * nwarps + warp) * uint64_t(R);

    const uint32_t nb = blocks_per_row<T>(K);
    const uint64_t row_bytes = uint64_t(nb) * ::ember::dev::QGeom<T>::tbytes;
    const uint8_t* wrows[R];
#pragma unroll
    for (int ri = 0; ri < R; ++ri) {
        const uint64_t rn = row0 + uint64_t(ri);
        if (rn < plan.total_N) {
            uint32_t t = 0u, loc_n = 0u;
            resolve_multi_row(plan, uint32_t(rn), t, loc_n);
            wrows[ri] = plan.w[t] + uint64_t(loc_n) * row_bytes;
        } else {
            wrows[ri] = nullptr;
        }
    }

    float acc[R];
#pragma unroll
    for (int ri = 0; ri < R; ++ri) acc[ri] = 0.0f;

    const uint32_t b32_total = uint32_t(K / 32);
    for (uint32_t k32_base = 0; k32_base < b32_total; k32_base += K_TILE_32) {
        const uint32_t rem = b32_total - k32_base;
        const uint32_t tile_b32 = (rem < K_TILE_32) ? rem : K_TILE_32;

        for (uint32_t bt = qgrp; bt < tile_b32; bt += nqgrps) {
            const uint64_t k0 = uint64_t(k32_base + bt) * 32;
            ::ember::dev::quantize_x32_q8lane<XK>(x, k0, slane, smem_q8[bt]);
        }
        __syncthreads();

        if (row0 < plan.total_N) {
            if constexpr (T == GgmlType::Q8_0) {
                if constexpr (R == 1) {
                    uint32_t bt = lane;
                    for (; bt + 32u < tile_b32; bt += 64u) {
                        const uint32_t b0 = k32_base + bt;
                        const uint32_t b1 = b0 + 32u;
                        const uint8_t* blk0 = wrows[0] + uint64_t(b0) * 34;
                        const uint8_t* blk1 = wrows[0] + uint64_t(b1) * 34;
                        const uint16_t d0h = ::ember::dev::load_u16_a2<true>(blk0);
                        const uint4 q00 = ::ember::dev::load_u128_a2<true>(blk0 + 2);
                        const uint4 q01 = ::ember::dev::load_u128_a2<true>(blk0 + 18);
                        const uint16_t d1h = ::ember::dev::load_u16_a2<true>(blk1);
                        const uint4 q10 = ::ember::dev::load_u128_a2<true>(blk1 + 2);
                        const uint4 q11 = ::ember::dev::load_u128_a2<true>(blk1 + 18);
                        {
                            const ::ember::dev::Q8_1_Lds xv = smem_q8[bt];
                            int sumi = 0;
                            sumi = ::ember::dev::sudot4_ss(int(q00.x), xv.q[0], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q00.y), xv.q[1], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q00.z), xv.q[2], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q00.w), xv.q[3], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q01.x), xv.q[4], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q01.y), xv.q[5], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q01.z), xv.q[6], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q01.w), xv.q[7], sumi);
                            acc[0] += ::ember::dev::f16b_to_f32(d0h) * xv.d * float(sumi);
                        }
                        {
                            const ::ember::dev::Q8_1_Lds xv = smem_q8[bt + 32u];
                            int sumi = 0;
                            sumi = ::ember::dev::sudot4_ss(int(q10.x), xv.q[0], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q10.y), xv.q[1], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q10.z), xv.q[2], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q10.w), xv.q[3], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q11.x), xv.q[4], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q11.y), xv.q[5], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q11.z), xv.q[6], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q11.w), xv.q[7], sumi);
                            acc[0] += ::ember::dev::f16b_to_f32(d1h) * xv.d * float(sumi);
                        }
                    }
                    for (; bt < tile_b32; bt += 32u) {
                        const uint32_t b = k32_base + bt;
                        const ::ember::dev::Q8_1_Lds xv = smem_q8[bt];
                        const uint8_t* blk = wrows[0] + uint64_t(b) * 34;
                        const float dw =
                            ::ember::dev::f16b_to_f32(::ember::dev::load_u16_a2<true>(blk));
                        const uint4 q0 = ::ember::dev::load_u128_a2<true>(blk + 2);
                        const uint4 q1 = ::ember::dev::load_u128_a2<true>(blk + 18);
                        int sumi = 0;
                        sumi = ::ember::dev::sudot4_ss(int(q0.x), xv.q[0], sumi);
                        sumi = ::ember::dev::sudot4_ss(int(q0.y), xv.q[1], sumi);
                        sumi = ::ember::dev::sudot4_ss(int(q0.z), xv.q[2], sumi);
                        sumi = ::ember::dev::sudot4_ss(int(q0.w), xv.q[3], sumi);
                        sumi = ::ember::dev::sudot4_ss(int(q1.x), xv.q[4], sumi);
                        sumi = ::ember::dev::sudot4_ss(int(q1.y), xv.q[5], sumi);
                        sumi = ::ember::dev::sudot4_ss(int(q1.z), xv.q[6], sumi);
                        sumi = ::ember::dev::sudot4_ss(int(q1.w), xv.q[7], sumi);
                        acc[0] += dw * xv.d * float(sumi);
                    }
                } else {
                    for (uint32_t bt = lane; bt < tile_b32; bt += 32u) {
                        const uint32_t b = k32_base + bt;
                        const ::ember::dev::Q8_1_Lds xv = smem_q8[bt];
#pragma unroll
                        for (int ri = 0; ri < R; ++ri) {
                            if (wrows[ri] != nullptr) {
                                const uint8_t* blk = wrows[ri] + uint64_t(b) * 34;
                                const float dw = ::ember::dev::f16b_to_f32(
                                    ::ember::dev::load_u16_a2<true>(blk));
                                const uint4 q0 = ::ember::dev::load_u128_a2<true>(blk + 2);
                                const uint4 q1 = ::ember::dev::load_u128_a2<true>(blk + 18);
                                int sumi = 0;
                                sumi = ::ember::dev::sudot4_ss(int(q0.x), xv.q[0], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q0.y), xv.q[1], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q0.z), xv.q[2], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q0.w), xv.q[3], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q1.x), xv.q[4], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q1.y), xv.q[5], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q1.z), xv.q[6], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q1.w), xv.q[7], sumi);
                                acc[ri] += dw * xv.d * float(sumi);
                            }
                        }
                    }
                }
            } else {
                constexpr uint32_t lut0 = 0x03020100u, lut1 = 0x0C080604u,
                                   lut2 = 0xFDFEFF00u, lut3 = 0xF4F8FAFCu;
                const uint32_t b64_base = k32_base >> 1;
                const uint32_t tile_b64 = tile_b32 >> 1;
                for (uint32_t b_loc = lane; b_loc < tile_b64; b_loc += 32u) {
                    const uint32_t b = b64_base + b_loc;
                    const ::ember::dev::Q8_1_Lds xv0 = smem_q8[2u * b_loc + 0u];
                    const ::ember::dev::Q8_1_Lds xv1 = smem_q8[2u * b_loc + 1u];
                    uint32_t d4[R];
                    uint4 qs0[R], qs1[R];
#pragma unroll
                    for (int ri = 0; ri < R; ++ri) {
                        if (wrows[ri] != nullptr) {
                            const uint8_t* blk = wrows[ri] + uint64_t(b) * 36;
                            d4[ri] = ::ember::dev::load_u32_a4<true>(blk);
                            qs0[ri] = ::ember::dev::load_u128_a4<true>(blk + 4);
                            qs1[ri] = ::ember::dev::load_u128_a4<true>(blk + 20);
                        } else {
                            d4[ri] = 0u;
                            qs0[ri] = make_uint4(0u, 0u, 0u, 0u);
                            qs1[ri] = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
#pragma unroll
                    for (int ri = 0; ri < R; ++ri) {
                        if (wrows[ri] != nullptr) {
                            const uint32_t qwords[8] = {qs0[ri].x, qs0[ri].y, qs0[ri].z, qs0[ri].w,
                                                        qs1[ri].x, qs1[ri].y, qs1[ri].z, qs1[ri].w};
#pragma unroll
                            for (int s = 0; s < 4; ++s) {
                                const ::ember::dev::Q8_1_Lds& xv = (s < 2) ? xv0 : xv1;
                                const int xoff = (s & 1) * 4;
                                const float dw = ::ember::dev::ue4m3_half_f32(
                                    uint8_t((d4[ri] >> (8 * s)) & 0xFFu));
                                const int2 qA = ::ember::dev::nib_lut16(qwords[2 * s + 0], lut0,
                                                                        lut1, lut2, lut3);
                                const int2 qB = ::ember::dev::nib_lut16(qwords[2 * s + 1], lut0,
                                                                        lut1, lut2, lut3);
                                int sumi = 0;
                                sumi = ::ember::dev::sudot4_ss(qA.x, xv.q[xoff + 0], sumi);
                                sumi = ::ember::dev::sudot4_ss(qB.x, xv.q[xoff + 1], sumi);
                                sumi = ::ember::dev::sudot4_ss(qA.y, xv.q[xoff + 2], sumi);
                                sumi = ::ember::dev::sudot4_ss(qB.y, xv.q[xoff + 3], sumi);
                                acc[ri] += dw * xv.d * float(sumi);
                            }
                        }
                    }
                }
            }
        }
        if (k32_base + K_TILE_32 < b32_total) __syncthreads();
    }

#pragma unroll
    for (int ri = 0; ri < R; ++ri) {
        acc[ri] += __shfl_xor(acc[ri], 16, 32);
        acc[ri] += __shfl_xor(acc[ri], 8, 32);
        acc[ri] += __shfl_xor(acc[ri], 4, 32);
        acc[ri] += __shfl_xor(acc[ri], 2, 32);
        acc[ri] += __shfl_xor(acc[ri], 1, 32);
    }

    if (lane == 0u) {
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            const uint64_t rn = row0 + uint64_t(ri);
            if (rn < plan.total_N) {
                uint32_t t = 0u, loc_n = 0u;
                resolve_multi_row(plan, uint32_t(rn), t, loc_n);
                float out = acc[ri];
                if (plan.side[t] != nullptr && plan.side_bk[t] == 0u) {
                    out *= plan.side[t][loc_n / plan.side_bn[t]];
                }
                plan.y[t][plan.y_col_off[t] + loc_n] = out;
            }
        }
    }
}

template <GgmlType T, XKind XK, int MAXM, int R>
__global__ void __launch_bounds__(kWG)
k_gemv_multi_q8_mr_batched(GemvMultiPlan plan, const void* __restrict__ x, uint32_t M,
                           uint64_t K) {
    static_assert(T == GgmlType::Q8_0 || T == GgmlType::NVFP4, "Q8_0/NVFP4 only");
    constexpr uint32_t K_TILE_32 = GemvTileCfgT<T, MAXM>::kTile32;
    constexpr uint32_t nwarps = kWG >> 5;
    constexpr uint32_t nqgrps = kWG >> 3;
    if (uint64_t(blockIdx.x) * nwarps * uint64_t(R) >= plan.total_N) return;
    __shared__ ::ember::dev::Q8_1_Lds smem_q8[MAXM][K_TILE_32];

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t qgrp = threadIdx.x >> 3;
    const uint32_t slane = threadIdx.x & 7u;
    const uint64_t row0 = (uint64_t(blockIdx.x) * nwarps + warp) * uint64_t(R);

    const uint32_t nb = blocks_per_row<T>(K);
    const uint64_t row_bytes = uint64_t(nb) * ::ember::dev::QGeom<T>::tbytes;
    const uint8_t* wrows[R];
#pragma unroll
    for (int ri = 0; ri < R; ++ri) {
        const uint64_t rn = row0 + uint64_t(ri);
        if (rn < plan.total_N) {
            uint32_t t = 0u, loc_n = 0u;
            resolve_multi_row(plan, uint32_t(rn), t, loc_n);
            wrows[ri] = plan.w[t] + uint64_t(loc_n) * row_bytes;
        } else {
            wrows[ri] = nullptr;
        }
    }

    float acc[R][MAXM];
#pragma unroll
    for (int ri = 0; ri < R; ++ri) {
#pragma unroll
        for (uint32_t m = 0; m < MAXM; ++m) acc[ri][m] = 0.0f;
    }

    const uint32_t b32_total = uint32_t(K / 32);
    for (uint32_t k32_base = 0; k32_base < b32_total; k32_base += K_TILE_32) {
        const uint32_t rem = b32_total - k32_base;
        const uint32_t tile_b32 = (rem < K_TILE_32) ? rem : K_TILE_32;

        const uint32_t tasks = M * tile_b32;
        for (uint32_t tk = qgrp; tk < tasks; tk += nqgrps) {
            const uint32_t m = tk / tile_b32;
            const uint32_t bt = tk % tile_b32;
            const uint64_t k0 = uint64_t(k32_base + bt) * 32;
            const void* xrow =
                (XK == XKind::F32)
                    ? static_cast<const void*>(static_cast<const float*>(x) + uint64_t(m) * K)
                    : static_cast<const void*>(static_cast<const uint16_t*>(x) + uint64_t(m) * K);
            ::ember::dev::quantize_x32_q8lane<XK>(xrow, k0, slane, smem_q8[m][bt]);
        }
        __syncthreads();

        if (row0 < plan.total_N) {
            if constexpr (T == GgmlType::Q8_0) {
                for (uint32_t bt = lane; bt < tile_b32; bt += 32u) {
                    const uint32_t b = k32_base + bt;
                    float dw[R];
                    uint4 wq0[R], wq1[R];
#pragma unroll
                    for (int ri = 0; ri < R; ++ri) {
                        if (wrows[ri] != nullptr) {
                            const uint8_t* blk = wrows[ri] + uint64_t(b) * 34;
                            dw[ri] = ::ember::dev::f16b_to_f32(
                                ::ember::dev::load_u16_a2<true>(blk));
                            wq0[ri] = ::ember::dev::load_u128_a2<true>(blk + 2);
                            wq1[ri] = ::ember::dev::load_u128_a2<true>(blk + 18);
                        } else {
                            dw[ri] = 0.0f;
                            wq0[ri] = make_uint4(0u, 0u, 0u, 0u);
                            wq1[ri] = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
#pragma unroll
                    for (uint32_t m = 0; m < MAXM; ++m) {
                        if (m >= M) break;
                        const ::ember::dev::Q8_1_Lds xv = smem_q8[m][bt];
#pragma unroll
                        for (int ri = 0; ri < R; ++ri) {
                            if (wrows[ri] != nullptr) {
                                int sumi = 0;
                                sumi = ::ember::dev::sudot4_ss(int(wq0[ri].x), xv.q[0], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(wq0[ri].y), xv.q[1], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(wq0[ri].z), xv.q[2], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(wq0[ri].w), xv.q[3], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(wq1[ri].x), xv.q[4], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(wq1[ri].y), xv.q[5], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(wq1[ri].z), xv.q[6], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(wq1[ri].w), xv.q[7], sumi);
                                acc[ri][m] += dw[ri] * xv.d * float(sumi);
                            }
                        }
                    }
                }
            } else {
                constexpr uint32_t lut0 = 0x03020100u, lut1 = 0x0C080604u,
                                   lut2 = 0xFDFEFF00u, lut3 = 0xF4F8FAFCu;
                const uint32_t b64_base = k32_base >> 1;
                const uint32_t tile_b64 = tile_b32 >> 1;
                for (uint32_t b_loc = lane; b_loc < tile_b64; b_loc += 32u) {
                    const uint32_t b = b64_base + b_loc;
                    uint32_t d4[R];
#pragma unroll
                    for (int ri = 0; ri < R; ++ri) {
                        d4[ri] = (wrows[ri] != nullptr)
                                     ? ::ember::dev::load_u32_a4<true>(wrows[ri] + uint64_t(b) * 36)
                                     : 0u;
                    }
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        uint4 qsh[R];
#pragma unroll
                        for (int ri = 0; ri < R; ++ri) {
                            if (wrows[ri] != nullptr) {
                                const uint8_t* blk = wrows[ri] + uint64_t(b) * 36;
                                qsh[ri] = ::ember::dev::load_u128_a4<true>(blk + 4u + 16u * half);
                            } else {
                                qsh[ri] = make_uint4(0u, 0u, 0u, 0u);
                            }
                        }
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            const int s = half * 2 + sub;
                            float dw[R];
                            int2 qA[R], qB[R];
#pragma unroll
                            for (int ri = 0; ri < R; ++ri) {
                                dw[ri] = ::ember::dev::ue4m3_half_f32(
                                    uint8_t((d4[ri] >> (8 * s)) & 0xFFu));
                                const uint32_t w0 = (sub == 0) ? qsh[ri].x : qsh[ri].z;
                                const uint32_t w1 = (sub == 0) ? qsh[ri].y : qsh[ri].w;
                                qA[ri] = ::ember::dev::nib_lut16(w0, lut0, lut1, lut2, lut3);
                                qB[ri] = ::ember::dev::nib_lut16(w1, lut0, lut1, lut2, lut3);
                            }
                            const uint32_t bt32 = 2u * b_loc + uint32_t(half);
                            const int xoff = sub * 4;
#pragma unroll
                            for (uint32_t m = 0; m < MAXM; ++m) {
                                if (m >= M) break;
                                const int32_t* xp = smem_q8[m][bt32].q + xoff;
                                const int32_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                                const float xd = smem_q8[m][bt32].d;
#pragma unroll
                                for (int ri = 0; ri < R; ++ri) {
                                    if (wrows[ri] != nullptr) {
                                        int sumi = 0;
                                        sumi = ::ember::dev::sudot4_ss(qA[ri].x, x0, sumi);
                                        sumi = ::ember::dev::sudot4_ss(qB[ri].x, x1, sumi);
                                        sumi = ::ember::dev::sudot4_ss(qA[ri].y, x2, sumi);
                                        sumi = ::ember::dev::sudot4_ss(qB[ri].y, x3, sumi);
                                        acc[ri][m] += dw[ri] * xd * float(sumi);
                                    }
                                }
                            }
#ifdef __HIP_DEVICE_COMPILE__
                            __builtin_amdgcn_sched_barrier(0);
#endif
                        }
                    }
                }
            }
        }
        if (k32_base + K_TILE_32 < b32_total) __syncthreads();
    }

#pragma unroll
    for (int ri = 0; ri < R; ++ri) {
#pragma unroll
        for (uint32_t m = 0; m < MAXM; ++m) {
            if (m >= M) break;
            acc[ri][m] += __shfl_xor(acc[ri][m], 16, 32);
            acc[ri][m] += __shfl_xor(acc[ri][m], 8, 32);
            acc[ri][m] += __shfl_xor(acc[ri][m], 4, 32);
            acc[ri][m] += __shfl_xor(acc[ri][m], 2, 32);
            acc[ri][m] += __shfl_xor(acc[ri][m], 1, 32);
        }
    }

    if (lane == 0u) {
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            const uint64_t rn = row0 + uint64_t(ri);
            if (rn < plan.total_N) {
                uint32_t t = 0u, loc_n = 0u;
                resolve_multi_row(plan, uint32_t(rn), t, loc_n);
                const float* side_ptr = plan.side[t];
                const uint32_t side_bn = plan.side_bn[t];
                const uint32_t side_bk = plan.side_bk[t];
                const bool has_sv = (side_ptr != nullptr && side_bk == 0u);
                const float sv = has_sv ? side_ptr[loc_n / side_bn] : 1.0f;
                float* y_ptr = plan.y[t];
                const uint32_t y_stride = plan.y_stride[t];
                const uint32_t y_col = plan.y_col_off[t] + loc_n;
#pragma unroll
                for (uint32_t m = 0; m < MAXM; ++m) {
                    if (m >= M) break;
                    y_ptr[uint64_t(m) * y_stride + y_col] =
                        has_sv ? (acc[ri][m] * sv) : acc[ri][m];
                }
            }
        }
    }
}

template <GgmlType T, XKind XK>
void launch_gemv_multi_bucket_t(rt::StreamHandle s, const GemvMultiPlan& plan, const void* x,
                                uint32_t M, uint64_t K) {
    const uint32_t work_per_row =
        (T == GgmlType::F32)
            ? uint32_t(K / 4)
            : ((T == GgmlType::F16 || T == GgmlType::BF16 || T == GgmlType::F8_E4M3)
                   ? uint32_t(K / 8)
                   : ((T == GgmlType::NVFP4) ? uint32_t(K / 64) : uint32_t(K / 32)));
    const uint32_t total_N = plan.total_N;
    hipStream_t st = static_cast<hipStream_t>(s);

    if constexpr (T == GgmlType::Q8_0) {
        if (M == 1u && work_per_row >= 32u && total_N >= 2048u && total_N <= 16384u) {
            const uint32_t grid = ::ember::dev::rdna4_wave_pad_x((total_N + 7u) / 8u, 1u, kWG);
            k_gemv_multi_q8_mr<T, XK, 1><<<dim3(grid), dim3(kWG), 0, st>>>(plan, x, K);
            check_hip_launch(__FILE__, __LINE__, "k_gemv_multi_q8_mr<1>");
            return;
        }
    } else if constexpr (T == GgmlType::NVFP4) {
        if (M == 1u && work_per_row >= 32u && total_N >= 2048u) {
            if (total_N >= 6144u) {
                const uint32_t grid = ::ember::dev::rdna4_wave_pad_x((total_N + 31u) / 32u, 1u, kWG);
                k_gemv_multi_q8_mr<T, XK, 4><<<dim3(grid), dim3(kWG), 0, st>>>(plan, x, K);
                check_hip_launch(__FILE__, __LINE__, "k_gemv_multi_q8_mr<4>");
            } else {
                const uint32_t grid = ::ember::dev::rdna4_wave_pad_x((total_N + 15u) / 16u, 1u, kWG);
                k_gemv_multi_q8_mr<T, XK, 2><<<dim3(grid), dim3(kWG), 0, st>>>(plan, x, K);
                check_hip_launch(__FILE__, __LINE__, "k_gemv_multi_q8_mr<2>");
            }
            return;
        }
    }

    if constexpr (T == GgmlType::Q8_0 || T == GgmlType::NVFP4) {
        if (M >= 2u && M <= 16u && work_per_row >= 32u && total_N >= 2048u) {
            if (M <= 4u) {
                if (total_N >= 6144u) {
                    const uint32_t grid = ::ember::dev::rdna4_wave_pad_x((total_N + 31u) / 32u, 1u, kWG);
                    k_gemv_multi_q8_mr_batched<T, XK, 4, 4><<<dim3(grid), dim3(kWG), 0, st>>>(
                        plan, x, M, K);
                    check_hip_launch(__FILE__, __LINE__, "k_gemv_multi_q8_mr_batched<4,4>");
                } else {
                    const uint32_t grid = ::ember::dev::rdna4_wave_pad_x((total_N + 15u) / 16u, 1u, kWG);
                    k_gemv_multi_q8_mr_batched<T, XK, 4, 2><<<dim3(grid), dim3(kWG), 0, st>>>(
                        plan, x, M, K);
                    check_hip_launch(__FILE__, __LINE__, "k_gemv_multi_q8_mr_batched<4,2>");
                }
            } else if (M <= 8u) {
                if (total_N >= 6144u) {
                    const uint32_t grid = ::ember::dev::rdna4_wave_pad_x((total_N + 31u) / 32u, 1u, kWG);
                    k_gemv_multi_q8_mr_batched<T, XK, 8, 4><<<dim3(grid), dim3(kWG), 0, st>>>(
                        plan, x, M, K);
                    check_hip_launch(__FILE__, __LINE__, "k_gemv_multi_q8_mr_batched<8,4>");
                } else {
                    const uint32_t grid = ::ember::dev::rdna4_wave_pad_x((total_N + 15u) / 16u, 1u, kWG);
                    k_gemv_multi_q8_mr_batched<T, XK, 8, 2><<<dim3(grid), dim3(kWG), 0, st>>>(
                        plan, x, M, K);
                    check_hip_launch(__FILE__, __LINE__, "k_gemv_multi_q8_mr_batched<8,2>");
                }
            } else {
                const uint32_t grid = ::ember::dev::rdna4_wave_pad_x((total_N + 15u) / 16u, 1u, kWG);
                k_gemv_multi_q8_mr_batched<T, XK, 16, 2><<<dim3(grid), dim3(kWG), 0, st>>>(
                    plan, x, M, K);
                check_hip_launch(__FILE__, __LINE__, "k_gemv_multi_q8_mr_batched<16,2>");
            }
            return;
        }
    }

    uint32_t lanes = pow2_floor(work_per_row);
    const bool keep_lanes32 =
        ((T == GgmlType::Q8_0 && total_N >= 2048u && total_N <= 16384u) ||
         (T == GgmlType::NVFP4 && total_N >= 2048u)) &&
        work_per_row >= 32u;
    if (M <= 16 && lanes == 32u && !keep_lanes32) {
        while (lanes < 128u && (lanes * 2u) <= work_per_row &&
               ((total_N + (kWG / lanes) - 1u) / (kWG / lanes)) < 384u) {
            lanes *= 2u;
        }
    }
    const uint32_t rows_per_wg = kWG / lanes;
    const uint32_t grid = ::ember::dev::rdna4_wave_pad_x((total_N + rows_per_wg - 1) / rows_per_wg, 1u, kWG);

    if (M <= 1) {
        k_gemv_multi<T, XK, 1><<<dim3(grid), dim3(kWG), 0, st>>>(plan, x, M, K, lanes, rows_per_wg);
        check_hip_launch(__FILE__, __LINE__, "k_gemv_multi<1>");
    } else if (M <= 4) {
        k_gemv_multi<T, XK, 4><<<dim3(grid), dim3(kWG), 0, st>>>(plan, x, M, K, lanes, rows_per_wg);
        check_hip_launch(__FILE__, __LINE__, "k_gemv_multi<4>");
    } else if (M <= 8) {
        k_gemv_multi<T, XK, 8><<<dim3(grid), dim3(kWG), 0, st>>>(plan, x, M, K, lanes, rows_per_wg);
        check_hip_launch(__FILE__, __LINE__, "k_gemv_multi<8>");
    } else if (M <= 16) {
        k_gemv_multi<T, XK, 16><<<dim3(grid), dim3(kWG), 0, st>>>(
            plan, x, M, K, lanes, rows_per_wg);
        check_hip_launch(__FILE__, __LINE__, "k_gemv_multi<16>");
    } else {
        const uint64_t elem_bytes = (XK == XKind::F32) ? 4 : 2;
        for (uint32_t m0 = 0; m0 < M; m0 += 16) {
            const uint32_t slice = (M - m0 < 16) ? (M - m0) : 16;
            const void* xm = static_cast<const uint8_t*>(x) + uint64_t(m0) * K * elem_bytes;
            GemvMultiPlan sub = plan;
            for (uint32_t t = 0; t < sub.n_targets; ++t) {
                sub.y[t] += uint64_t(m0) * sub.y_stride[t];
            }
            k_gemv_multi<T, XK, 16><<<dim3(grid), dim3(kWG), 0, st>>>(
                sub, xm, slice, K, lanes, rows_per_wg);
            check_hip_launch(__FILE__, __LINE__, "k_gemv_multi<16-slice>");
        }
    }
}

template <GgmlType T>
void launch_gemv_multi_t(rt::StreamHandle s, const GemvMultiPlan& plan, const void* x, XKind xk,
                         uint32_t M, uint64_t K) {
    if (xk == XKind::F32) {
        launch_gemv_multi_bucket_t<T, XKind::F32>(s, plan, x, M, K);
    } else {
        launch_gemv_multi_bucket_t<T, XKind::BF16>(s, plan, x, M, K);
    }
}

// ---------------------------------------------------------------------------
// Dual-dtype grouped multi-output GEMV (Q8_0/NVFP4 + BF16 in 1 launch)
// Bit-exact with running gemv_multi(T_A) and gemv_multi(BF16) separately.
// ---------------------------------------------------------------------------

template <GgmlType T_A, XKind XK, int R>
__global__ void __launch_bounds__(kWG)
k_gemv_multi_dual_mr(GemvMultiPlan plan_a, GemvMultiPlan plan_b, const void* __restrict__ x,
                     uint64_t K, uint32_t grid_b, uint32_t lanes_b, uint32_t rows_per_wg_b) {
    static_assert(T_A == GgmlType::Q8_0 || T_A == GgmlType::NVFP4, "Q8_0/NVFP4 only");
    constexpr uint32_t K_TILE_32 = 128u;
    constexpr uint32_t nwarps = kWG >> 5;
    constexpr uint32_t nqgrps = kWG >> 3;
    union Smem {
        ::ember::dev::Q8_1_Lds q8[K_TILE_32];
        float red[8];
    };
    __shared__ Smem smem;

    if (blockIdx.x < grid_b) {
        // Group B: BF16, M = 1 (dispatched first to overlap with Group A; bit-exact with k_gemv_multi<BF16, XK, 1>).
        const uint32_t bx_b = blockIdx.x;
        const uint32_t l = threadIdx.x % lanes_b;
        const uint32_t r = threadIdx.x / lanes_b;
        const uint64_t n = uint64_t(bx_b) * rows_per_wg_b + r;
        const bool active = n < plan_b.total_N;

        uint32_t t = 0u, loc_n = 0u;
        if (active) resolve_multi_row(plan_b, uint32_t(n), t, loc_n);

        float acc[1] = {0.0f};
        if (active) {
            const uint32_t nb = blocks_per_row<GgmlType::BF16>(K);
            const uint8_t* wrow =
                plan_b.w[t] +
                uint64_t(loc_n) * (uint64_t(nb) * ::ember::dev::QGeom<GgmlType::BF16>::tbytes);
            stream_fp_gemv<GgmlType::BF16, XK, 1>(wrow, plan_b.side[t], plan_b.side_bn[t],
                                                  plan_b.side_bk[t], loc_n, x, 1u, K, l, lanes_b,
                                                  acc);
        }

        ::ember::dev::row_reduce_all(acc, lanes_b, r, l, smem.red);

        if (active && l == 0u) {
            const float* side_ptr = plan_b.side[t];
            const uint32_t side_bn = plan_b.side_bn[t];
            const uint32_t side_bk = plan_b.side_bk[t];
            float out = acc[0];
            if (side_ptr != nullptr && side_bk == 0u) out *= side_ptr[loc_n / side_bn];
            plan_b.y[t][plan_b.y_col_off[t] + loc_n] = out;
        }
        return;
    }

    const uint32_t bx_a = blockIdx.x - grid_b;
    if (uint64_t(bx_a) * nwarps * uint64_t(R) >= plan_a.total_N) return;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t qgrp = threadIdx.x >> 3;
    const uint32_t slane = threadIdx.x & 7u;
    const uint64_t row0 = (uint64_t(bx_a) * nwarps + warp) * uint64_t(R);

    const uint32_t nb = blocks_per_row<T_A>(K);
    const uint64_t row_bytes = uint64_t(nb) * ::ember::dev::QGeom<T_A>::tbytes;
    const uint8_t* wrows[R];
#pragma unroll
    for (int ri = 0; ri < R; ++ri) {
        const uint64_t rn = row0 + uint64_t(ri);
        if (rn < plan_a.total_N) {
            uint32_t t = 0u, loc_n = 0u;
            resolve_multi_row(plan_a, uint32_t(rn), t, loc_n);
            wrows[ri] = plan_a.w[t] + uint64_t(loc_n) * row_bytes;
        } else {
            wrows[ri] = nullptr;
        }
    }

    float acc[R];
#pragma unroll
    for (int ri = 0; ri < R; ++ri) acc[ri] = 0.0f;

    const uint32_t b32_total = uint32_t(K / 32);
    for (uint32_t k32_base = 0; k32_base < b32_total; k32_base += K_TILE_32) {
        const uint32_t rem = b32_total - k32_base;
        const uint32_t tile_b32 = (rem < K_TILE_32) ? rem : K_TILE_32;

        for (uint32_t bt = qgrp; bt < tile_b32; bt += nqgrps) {
            const uint64_t k0 = uint64_t(k32_base + bt) * 32;
            ::ember::dev::quantize_x32_q8lane<XK>(x, k0, slane, smem.q8[bt]);
        }
        __syncthreads();

        if (row0 < plan_a.total_N) {
            if constexpr (T_A == GgmlType::Q8_0) {
                if constexpr (R == 1) {
                    uint32_t bt = lane;
                    for (; bt + 32u < tile_b32; bt += 64u) {
                        const uint32_t b0 = k32_base + bt;
                        const uint32_t b1 = b0 + 32u;
                        const uint8_t* blk0 = wrows[0] + uint64_t(b0) * 34;
                        const uint8_t* blk1 = wrows[0] + uint64_t(b1) * 34;
                        const uint16_t d0h = ::ember::dev::load_u16_a2<true>(blk0);
                        const uint4 q00 = ::ember::dev::load_u128_a2<true>(blk0 + 2);
                        const uint4 q01 = ::ember::dev::load_u128_a2<true>(blk0 + 18);
                        const uint16_t d1h = ::ember::dev::load_u16_a2<true>(blk1);
                        const uint4 q10 = ::ember::dev::load_u128_a2<true>(blk1 + 2);
                        const uint4 q11 = ::ember::dev::load_u128_a2<true>(blk1 + 18);
                        {
                            const ::ember::dev::Q8_1_Lds xv = smem.q8[bt];
                            int sumi = 0;
                            sumi = ::ember::dev::sudot4_ss(int(q00.x), xv.q[0], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q00.y), xv.q[1], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q00.z), xv.q[2], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q00.w), xv.q[3], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q01.x), xv.q[4], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q01.y), xv.q[5], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q01.z), xv.q[6], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q01.w), xv.q[7], sumi);
                            acc[0] += ::ember::dev::f16b_to_f32(d0h) * xv.d * float(sumi);
                        }
                        {
                            const ::ember::dev::Q8_1_Lds xv = smem.q8[bt + 32u];
                            int sumi = 0;
                            sumi = ::ember::dev::sudot4_ss(int(q10.x), xv.q[0], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q10.y), xv.q[1], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q10.z), xv.q[2], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q10.w), xv.q[3], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q11.x), xv.q[4], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q11.y), xv.q[5], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q11.z), xv.q[6], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q11.w), xv.q[7], sumi);
                            acc[0] += ::ember::dev::f16b_to_f32(d1h) * xv.d * float(sumi);
                        }
                    }
                    for (; bt < tile_b32; bt += 32u) {
                        const uint32_t b = k32_base + bt;
                        const ::ember::dev::Q8_1_Lds xv = smem.q8[bt];
                        const uint8_t* blk = wrows[0] + uint64_t(b) * 34;
                        const float dw =
                            ::ember::dev::f16b_to_f32(::ember::dev::load_u16_a2<true>(blk));
                        const uint4 q0 = ::ember::dev::load_u128_a2<true>(blk + 2);
                        const uint4 q1 = ::ember::dev::load_u128_a2<true>(blk + 18);
                        int sumi = 0;
                        sumi = ::ember::dev::sudot4_ss(int(q0.x), xv.q[0], sumi);
                        sumi = ::ember::dev::sudot4_ss(int(q0.y), xv.q[1], sumi);
                        sumi = ::ember::dev::sudot4_ss(int(q0.z), xv.q[2], sumi);
                        sumi = ::ember::dev::sudot4_ss(int(q0.w), xv.q[3], sumi);
                        sumi = ::ember::dev::sudot4_ss(int(q1.x), xv.q[4], sumi);
                        sumi = ::ember::dev::sudot4_ss(int(q1.y), xv.q[5], sumi);
                        sumi = ::ember::dev::sudot4_ss(int(q1.z), xv.q[6], sumi);
                        sumi = ::ember::dev::sudot4_ss(int(q1.w), xv.q[7], sumi);
                        acc[0] += dw * xv.d * float(sumi);
                    }
                } else {
                    for (uint32_t bt = lane; bt < tile_b32; bt += 32u) {
                        const uint32_t b = k32_base + bt;
                        const ::ember::dev::Q8_1_Lds xv = smem.q8[bt];
#pragma unroll
                        for (int ri = 0; ri < R; ++ri) {
                            if (wrows[ri] != nullptr) {
                                const uint8_t* blk = wrows[ri] + uint64_t(b) * 34;
                                const float dw = ::ember::dev::f16b_to_f32(
                                    ::ember::dev::load_u16_a2<true>(blk));
                                const uint4 q0 = ::ember::dev::load_u128_a2<true>(blk + 2);
                                const uint4 q1 = ::ember::dev::load_u128_a2<true>(blk + 18);
                                int sumi = 0;
                                sumi = ::ember::dev::sudot4_ss(int(q0.x), xv.q[0], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q0.y), xv.q[1], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q0.z), xv.q[2], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q0.w), xv.q[3], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q1.x), xv.q[4], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q1.y), xv.q[5], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q1.z), xv.q[6], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q1.w), xv.q[7], sumi);
                                acc[ri] += dw * xv.d * float(sumi);
                            }
                        }
                    }
                }
            } else {
                constexpr uint32_t lut0 = 0x03020100u, lut1 = 0x0C080604u,
                                   lut2 = 0xFDFEFF00u, lut3 = 0xF4F8FAFCu;
                const uint32_t b64_base = k32_base >> 1;
                const uint32_t tile_b64 = tile_b32 >> 1;
                for (uint32_t b_loc = lane; b_loc < tile_b64; b_loc += 32u) {
                    const uint32_t b = b64_base + b_loc;
                    const ::ember::dev::Q8_1_Lds xv0 = smem.q8[2u * b_loc + 0u];
                    const ::ember::dev::Q8_1_Lds xv1 = smem.q8[2u * b_loc + 1u];
#pragma unroll
                    for (int ri = 0; ri < R; ++ri) {
                        if (wrows[ri] != nullptr) {
                            const uint8_t* blk = wrows[ri] + uint64_t(b) * 36;
                            const uint32_t d4 = ::ember::dev::load_u32_a4<true>(blk);
                            const uint4 qs0 = ::ember::dev::load_u128_a4<true>(blk + 4);
                            const uint4 qs1 = ::ember::dev::load_u128_a4<true>(blk + 20);
                            const uint32_t qwords[8] = {qs0.x, qs0.y, qs0.z, qs0.w,
                                                        qs1.x, qs1.y, qs1.z, qs1.w};
#pragma unroll
                            for (int s = 0; s < 4; ++s) {
                                const ::ember::dev::Q8_1_Lds& xv = (s < 2) ? xv0 : xv1;
                                const int xoff = (s & 1) * 4;
                                const float dw = ::ember::dev::ue4m3_half_f32(
                                    uint8_t((d4 >> (8 * s)) & 0xFFu));
                                const int2 qA = ::ember::dev::nib_lut16(
                                    qwords[2 * s + 0], lut0, lut1, lut2, lut3);
                                const int2 qB = ::ember::dev::nib_lut16(
                                    qwords[2 * s + 1], lut0, lut1, lut2, lut3);
                                int sumi = 0;
                                sumi = ::ember::dev::sudot4_ss(qA.x, xv.q[xoff + 0], sumi);
                                sumi = ::ember::dev::sudot4_ss(qB.x, xv.q[xoff + 1], sumi);
                                sumi = ::ember::dev::sudot4_ss(qA.y, xv.q[xoff + 2], sumi);
                                sumi = ::ember::dev::sudot4_ss(qB.y, xv.q[xoff + 3], sumi);
                                acc[ri] += dw * xv.d * float(sumi);
                            }
                        }
                    }
                }
            }
        }
        if (k32_base + K_TILE_32 < b32_total) __syncthreads();
    }

#pragma unroll
    for (int ri = 0; ri < R; ++ri) {
        acc[ri] += __shfl_xor(acc[ri], 16, 32);
        acc[ri] += __shfl_xor(acc[ri], 8, 32);
        acc[ri] += __shfl_xor(acc[ri], 4, 32);
        acc[ri] += __shfl_xor(acc[ri], 2, 32);
        acc[ri] += __shfl_xor(acc[ri], 1, 32);
    }

    if (lane == 0u) {
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            const uint64_t rn = row0 + uint64_t(ri);
            if (rn < plan_a.total_N) {
                uint32_t t = 0u, loc_n = 0u;
                resolve_multi_row(plan_a, uint32_t(rn), t, loc_n);
                float out = acc[ri];
                if (plan_a.side[t] != nullptr && plan_a.side_bk[t] == 0u) {
                    out *= plan_a.side[t][loc_n / plan_a.side_bn[t]];
                }
                plan_a.y[t][plan_a.y_col_off[t] + loc_n] = out;
            }
        }
    }
}

template <GgmlType T_A, XKind XK, int MAXM, int R>
__global__ void __launch_bounds__(kWG)
k_gemv_multi_dual_mr_batched(GemvMultiPlan plan_a, GemvMultiPlan plan_b,
                             const void* __restrict__ x, uint32_t M, uint64_t K, uint32_t grid_b,
                             uint32_t lanes_b, uint32_t rows_per_wg_b) {
    static_assert(T_A == GgmlType::Q8_0 || T_A == GgmlType::NVFP4, "Q8_0/NVFP4 only");
    constexpr uint32_t K_TILE_32 = GemvTileCfgT<T_A, MAXM>::kTile32;
    constexpr uint32_t nwarps = kWG >> 5;
    constexpr uint32_t nqgrps = kWG >> 3;
    union Smem {
        ::ember::dev::Q8_1_Lds q8[MAXM][K_TILE_32];
        float red[8 * MAXM];
    };
    __shared__ Smem smem;

    if (blockIdx.x < grid_b) {
        const uint32_t bx_b = blockIdx.x;
        const uint32_t l = threadIdx.x % lanes_b;
        const uint32_t r = threadIdx.x / lanes_b;
        const uint64_t n = uint64_t(bx_b) * rows_per_wg_b + r;
        const bool active = n < plan_b.total_N;

        uint32_t t = 0u, loc_n = 0u;
        if (active) resolve_multi_row(plan_b, uint32_t(n), t, loc_n);

        float acc[MAXM];
#pragma unroll
        for (uint32_t m = 0; m < MAXM; ++m) acc[m] = 0.0f;

        if (active) {
            const uint32_t nb = blocks_per_row<GgmlType::BF16>(K);
            const uint8_t* wrow =
                plan_b.w[t] +
                uint64_t(loc_n) * (uint64_t(nb) * ::ember::dev::QGeom<GgmlType::BF16>::tbytes);
            stream_fp_gemv<GgmlType::BF16, XK, MAXM>(wrow, plan_b.side[t], plan_b.side_bn[t],
                                                     plan_b.side_bk[t], loc_n, x, M, K, l, lanes_b,
                                                     acc);
        }

        ::ember::dev::row_reduce_all(acc, lanes_b, r, l, smem.red);

        if (active && l == 0u) {
            const float* side_ptr = plan_b.side[t];
            const uint32_t side_bn = plan_b.side_bn[t];
            const uint32_t side_bk = plan_b.side_bk[t];
            const bool has_sv = (side_ptr != nullptr && side_bk == 0u);
            const float sv = has_sv ? side_ptr[loc_n / side_bn] : 1.0f;
            float* y_ptr = plan_b.y[t];
            const uint32_t y_stride = plan_b.y_stride[t];
            const uint32_t y_col = plan_b.y_col_off[t] + loc_n;
#pragma unroll
            for (uint32_t m = 0; m < MAXM; ++m) {
                if (m >= M) break;
                y_ptr[uint64_t(m) * y_stride + y_col] = has_sv ? (acc[m] * sv) : acc[m];
            }
        }
        return;
    }

    const uint32_t bx_a = blockIdx.x - grid_b;
    if (uint64_t(bx_a) * nwarps * uint64_t(R) >= plan_a.total_N) return;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t qgrp = threadIdx.x >> 3;
    const uint32_t slane = threadIdx.x & 7u;
    const uint64_t row0 = (uint64_t(bx_a) * nwarps + warp) * uint64_t(R);

    const uint32_t nb = blocks_per_row<T_A>(K);
    const uint64_t row_bytes = uint64_t(nb) * ::ember::dev::QGeom<T_A>::tbytes;
    const uint8_t* wrows[R];
#pragma unroll
    for (int ri = 0; ri < R; ++ri) {
        const uint64_t rn = row0 + uint64_t(ri);
        if (rn < plan_a.total_N) {
            uint32_t t = 0u, loc_n = 0u;
            resolve_multi_row(plan_a, uint32_t(rn), t, loc_n);
            wrows[ri] = plan_a.w[t] + uint64_t(loc_n) * row_bytes;
        } else {
            wrows[ri] = nullptr;
        }
    }

    float acc[R][MAXM];
#pragma unroll
    for (int ri = 0; ri < R; ++ri) {
#pragma unroll
        for (uint32_t m = 0; m < MAXM; ++m) acc[ri][m] = 0.0f;
    }

    const uint32_t b32_total = uint32_t(K / 32);
    for (uint32_t k32_base = 0; k32_base < b32_total; k32_base += K_TILE_32) {
        const uint32_t rem = b32_total - k32_base;
        const uint32_t tile_b32 = (rem < K_TILE_32) ? rem : K_TILE_32;

        const uint32_t tasks = M * tile_b32;
        for (uint32_t tk = qgrp; tk < tasks; tk += nqgrps) {
            const uint32_t m = tk / tile_b32;
            const uint32_t bt = tk % tile_b32;
            const uint64_t k0 = uint64_t(k32_base + bt) * 32;
            const void* xrow =
                (XK == XKind::F32)
                    ? static_cast<const void*>(static_cast<const float*>(x) + uint64_t(m) * K)
                    : static_cast<const void*>(static_cast<const uint16_t*>(x) + uint64_t(m) * K);
            ::ember::dev::quantize_x32_q8lane<XK>(xrow, k0, slane, smem.q8[m][bt]);
        }
        __syncthreads();

        if (row0 < plan_a.total_N) {
            if constexpr (T_A == GgmlType::Q8_0) {
                for (uint32_t bt = lane; bt < tile_b32; bt += 32u) {
                    const uint32_t b = k32_base + bt;
                    float dw[R];
                    uint4 wq0[R], wq1[R];
#pragma unroll
                    for (int ri = 0; ri < R; ++ri) {
                        if (wrows[ri] != nullptr) {
                            const uint8_t* blk = wrows[ri] + uint64_t(b) * 34;
                            dw[ri] = ::ember::dev::f16b_to_f32(
                                ::ember::dev::load_u16_a2<true>(blk));
                            wq0[ri] = ::ember::dev::load_u128_a2<true>(blk + 2);
                            wq1[ri] = ::ember::dev::load_u128_a2<true>(blk + 18);
                        } else {
                            dw[ri] = 0.0f;
                            wq0[ri] = make_uint4(0u, 0u, 0u, 0u);
                            wq1[ri] = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
#pragma unroll
                    for (uint32_t m = 0; m < MAXM; ++m) {
                        if (m >= M) break;
                        const ::ember::dev::Q8_1_Lds xv = smem.q8[m][bt];
#pragma unroll
                        for (int ri = 0; ri < R; ++ri) {
                            if (wrows[ri] != nullptr) {
                                int sumi = 0;
                                sumi = ::ember::dev::sudot4_ss(int(wq0[ri].x), xv.q[0], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(wq0[ri].y), xv.q[1], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(wq0[ri].z), xv.q[2], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(wq0[ri].w), xv.q[3], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(wq1[ri].x), xv.q[4], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(wq1[ri].y), xv.q[5], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(wq1[ri].z), xv.q[6], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(wq1[ri].w), xv.q[7], sumi);
                                acc[ri][m] += dw[ri] * xv.d * float(sumi);
                            }
                        }
                    }
                }
            } else {
                constexpr uint32_t lut0 = 0x03020100u, lut1 = 0x0C080604u,
                                   lut2 = 0xFDFEFF00u, lut3 = 0xF4F8FAFCu;
                const uint32_t b64_base = k32_base >> 1;
                const uint32_t tile_b64 = tile_b32 >> 1;
                for (uint32_t b_loc = lane; b_loc < tile_b64; b_loc += 32u) {
                    const uint32_t b = b64_base + b_loc;
                    uint32_t d4[R];
                    uint4 qs0[R], qs1[R];
#pragma unroll
                    for (int ri = 0; ri < R; ++ri) {
                        if (wrows[ri] != nullptr) {
                            const uint8_t* blk = wrows[ri] + uint64_t(b) * 36;
                            d4[ri] = ::ember::dev::load_u32_a4<true>(blk);
                            qs0[ri] = ::ember::dev::load_u128_a4<true>(blk + 4);
                            qs1[ri] = ::ember::dev::load_u128_a4<true>(blk + 20);
                        } else {
                            d4[ri] = 0u;
                            qs0[ri] = make_uint4(0u, 0u, 0u, 0u);
                            qs1[ri] = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        float dw[R];
                        int2 qA[R], qB[R];
#pragma unroll
                        for (int ri = 0; ri < R; ++ri) {
                            dw[ri] = ::ember::dev::ue4m3_half_f32(
                                uint8_t((d4[ri] >> (8 * s)) & 0xFFu));
                            const uint32_t w0 = (s == 0) ? qs0[ri].x
                                                : (s == 1) ? qs0[ri].z
                                                           : ((s == 2) ? qs1[ri].x : qs1[ri].z);
                            const uint32_t w1 = (s == 0) ? qs0[ri].y
                                                : (s == 1) ? qs0[ri].w
                                                           : ((s == 2) ? qs1[ri].y : qs1[ri].w);
                            qA[ri] = ::ember::dev::nib_lut16(w0, lut0, lut1, lut2, lut3);
                            qB[ri] = ::ember::dev::nib_lut16(w1, lut0, lut1, lut2, lut3);
                        }
                        const uint32_t bt32 = 2u * b_loc + uint32_t(s >> 1);
                        const int xoff = (s & 1) * 4;
#pragma unroll
                        for (uint32_t m = 0; m < MAXM; ++m) {
                            if (m >= M) break;
                            const int32_t* xp = smem.q8[m][bt32].q + xoff;
                            const int32_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                            const float xd = smem.q8[m][bt32].d;
#pragma unroll
                            for (int ri = 0; ri < R; ++ri) {
                                if (wrows[ri] != nullptr) {
                                    int sumi = 0;
                                    sumi = ::ember::dev::sudot4_ss(qA[ri].x, x0, sumi);
                                    sumi = ::ember::dev::sudot4_ss(qB[ri].x, x1, sumi);
                                    sumi = ::ember::dev::sudot4_ss(qA[ri].y, x2, sumi);
                                    sumi = ::ember::dev::sudot4_ss(qB[ri].y, x3, sumi);
                                    acc[ri][m] += dw[ri] * xd * float(sumi);
                                }
                            }
                        }
                    }
                }
            }
        }
        if (k32_base + K_TILE_32 < b32_total) __syncthreads();
    }

#pragma unroll
    for (int ri = 0; ri < R; ++ri) {
#pragma unroll
        for (uint32_t m = 0; m < MAXM; ++m) {
            if (m >= M) break;
            acc[ri][m] += __shfl_xor(acc[ri][m], 16, 32);
            acc[ri][m] += __shfl_xor(acc[ri][m], 8, 32);
            acc[ri][m] += __shfl_xor(acc[ri][m], 4, 32);
            acc[ri][m] += __shfl_xor(acc[ri][m], 2, 32);
            acc[ri][m] += __shfl_xor(acc[ri][m], 1, 32);
        }
    }

    if (lane == 0u) {
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            const uint64_t rn = row0 + uint64_t(ri);
            if (rn < plan_a.total_N) {
                uint32_t t = 0u, loc_n = 0u;
                resolve_multi_row(plan_a, uint32_t(rn), t, loc_n);
                const float* side_ptr = plan_a.side[t];
                const uint32_t side_bn = plan_a.side_bn[t];
                const uint32_t side_bk = plan_a.side_bk[t];
                const bool has_sv = (side_ptr != nullptr && side_bk == 0u);
                const float sv = has_sv ? side_ptr[loc_n / side_bn] : 1.0f;
                float* y_ptr = plan_a.y[t];
                const uint32_t y_stride = plan_a.y_stride[t];
                const uint32_t y_col = plan_a.y_col_off[t] + loc_n;
#pragma unroll
                for (uint32_t m = 0; m < MAXM; ++m) {
                    if (m >= M) break;
                    y_ptr[uint64_t(m) * y_stride + y_col] =
                        has_sv ? (acc[ri][m] * sv) : acc[ri][m];
                }
            }
        }
    }
}

template <GgmlType T_A, XKind XK, int MAXM>
__global__ void __launch_bounds__(kWG)
k_gemv_multi_dual(GemvMultiPlan plan_a, GemvMultiPlan plan_b, const void* __restrict__ x,
                  uint32_t M, uint64_t K, uint32_t grid_a, uint32_t lanes_a,
                  uint32_t rows_per_wg_a, uint32_t lanes_b, uint32_t rows_per_wg_b) {
    static_assert(T_A == GgmlType::Q8_0 || T_A == GgmlType::NVFP4, "Q8_0/NVFP4 only");
    constexpr uint32_t K_TILE_32 = GemvTileCfgT<T_A, MAXM>::kTile32;
    union Smem {
        ::ember::dev::Q8_1_Lds q8[MAXM][K_TILE_32];
        float red[8 * MAXM];
    };
    __shared__ Smem smem;

    if (blockIdx.x < grid_a) {
        const uint32_t l = threadIdx.x % lanes_a;
        const uint32_t r = threadIdx.x / lanes_a;
        const uint64_t n = uint64_t(blockIdx.x) * rows_per_wg_a + r;
        const bool active = n < plan_a.total_N;

        uint32_t t = 0u, loc_n = 0u;
        if (active) resolve_multi_row(plan_a, uint32_t(n), t, loc_n);

        float acc[MAXM];
#pragma unroll
        for (uint32_t m = 0; m < MAXM; ++m) acc[m] = 0.0f;

        const uint32_t nb = blocks_per_row<T_A>(K);
        const uint8_t* wrow =
            active
                ? (plan_a.w[t] +
                   uint64_t(loc_n) * (uint64_t(nb) * ::ember::dev::QGeom<T_A>::tbytes))
                : nullptr;
        const uint32_t b32_total = uint32_t(K / 32);
        const uint32_t qgrp = threadIdx.x >> 3;
        const uint32_t slane = threadIdx.x & 7u;
        constexpr uint32_t nqgrps = kWG >> 3;

        for (uint32_t k32_base = 0; k32_base < b32_total; k32_base += K_TILE_32) {
            const uint32_t rem = b32_total - k32_base;
            const uint32_t tile_b32 = (rem < K_TILE_32) ? rem : K_TILE_32;

            const uint32_t tasks = M * tile_b32;
            for (uint32_t tk = qgrp; tk < tasks; tk += nqgrps) {
                const uint32_t m = (MAXM == 1) ? 0u : (tk / tile_b32);
                const uint32_t bt = (MAXM == 1) ? tk : (tk % tile_b32);
                const uint64_t k0 = uint64_t(k32_base + bt) * 32;
                const void* xrow =
                    (XK == XKind::F32)
                        ? static_cast<const void*>(static_cast<const float*>(x) + uint64_t(m) * K)
                        : static_cast<const void*>(static_cast<const uint16_t*>(x) +
                                                   uint64_t(m) * K);
                ::ember::dev::quantize_x32_q8lane<XK>(xrow, k0, slane, smem.q8[m][bt]);
            }
            __syncthreads();

            if (active) {
                if constexpr (T_A == GgmlType::Q8_0) {
                    for (uint32_t bt = l; bt < tile_b32; bt += lanes_a) {
                        const uint32_t b = k32_base + bt;
                        const uint8_t* blk = wrow + uint64_t(b) * 34;
                        const float dw =
                            ::ember::dev::f16b_to_f32(::ember::dev::load_u16_a2<true>(blk));
                        const uint4 q0 = ::ember::dev::load_u128_a2<true>(blk + 2);
                        const uint4 q1 = ::ember::dev::load_u128_a2<true>(blk + 18);
#pragma unroll
                        for (uint32_t m = 0; m < MAXM; ++m) {
                            if (m < M) {
                                const int32_t* xp = smem.q8[m][bt].q;
                                int sumi = 0;
                                sumi = ::ember::dev::sudot4_ss(int(q0.x), xp[0], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q0.y), xp[1], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q0.z), xp[2], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q0.w), xp[3], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q1.x), xp[4], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q1.y), xp[5], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q1.z), xp[6], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q1.w), xp[7], sumi);
                                acc[m] += dw * smem.q8[m][bt].d * float(sumi);
                            }
                        }
                    }
                } else {
                    constexpr uint32_t lut0 = 0x03020100u, lut1 = 0x0C080604u,
                                       lut2 = 0xFDFEFF00u, lut3 = 0xF4F8FAFCu;
                    const uint32_t b64_base = k32_base >> 1;
                    const uint32_t tile_b64 = tile_b32 >> 1;
                    for (uint32_t b_loc = l; b_loc < tile_b64; b_loc += lanes_a) {
                        const uint32_t b = b64_base + b_loc;
                        const uint8_t* blk = wrow + uint64_t(b) * 36;
                        const uint32_t d4 = ::ember::dev::load_u32_a4<true>(blk);
                        const uint4 qs0 = ::ember::dev::load_u128_a4<true>(blk + 4);
                        const uint4 qs1 = ::ember::dev::load_u128_a4<true>(blk + 20);
                        const uint32_t qwords[8] = {qs0.x, qs0.y, qs0.z, qs0.w,
                                                    qs1.x, qs1.y, qs1.z, qs1.w};
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            const float dw =
                                ::ember::dev::ue4m3_half_f32(uint8_t((d4 >> (8 * s)) & 0xFFu));
                            const int2 qA = ::ember::dev::nib_lut16(qwords[2 * s + 0], lut0, lut1,
                                                                    lut2, lut3);
                            const int2 qB = ::ember::dev::nib_lut16(qwords[2 * s + 1], lut0, lut1,
                                                                    lut2, lut3);
                            const uint32_t bt32 = 2u * b_loc + uint32_t(s >> 1);
                            const int xoff = (s & 1) * 4;
#pragma unroll
                            for (uint32_t m = 0; m < MAXM; ++m) {
                                if (m < M) {
                                    const int32_t* xp = smem.q8[m][bt32].q + xoff;
                                    int sumi = 0;
                                    sumi = ::ember::dev::sudot4_ss(qA.x, xp[0], sumi);
                                    sumi = ::ember::dev::sudot4_ss(qB.x, xp[1], sumi);
                                    sumi = ::ember::dev::sudot4_ss(qA.y, xp[2], sumi);
                                    sumi = ::ember::dev::sudot4_ss(qB.y, xp[3], sumi);
                                    acc[m] += dw * smem.q8[m][bt32].d * float(sumi);
                                }
                            }
                        }
                    }
                }
            }
            if (k32_base + K_TILE_32 < b32_total) __syncthreads();
        }

        ::ember::dev::row_reduce_all(acc, lanes_a, r, l, smem.red);

        if (active && l == 0u) {
            const float* side_ptr = plan_a.side[t];
            const uint32_t side_bn = plan_a.side_bn[t];
            const uint32_t side_bk = plan_a.side_bk[t];
            float* y_ptr = plan_a.y[t];
            const uint32_t y_stride = plan_a.y_stride[t];
            const uint32_t y_col = plan_a.y_col_off[t] + loc_n;
            if (side_ptr != nullptr && side_bk == 0u) {
                const float sv = side_ptr[loc_n / side_bn];
#pragma unroll
                for (uint32_t m = 0; m < MAXM; ++m) {
                    if (m < M) y_ptr[uint64_t(m) * y_stride + y_col] = acc[m] * sv;
                }
            } else {
#pragma unroll
                for (uint32_t m = 0; m < MAXM; ++m) {
                    if (m < M) y_ptr[uint64_t(m) * y_stride + y_col] = acc[m];
                }
            }
        }
        return;
    }

    // Group B: BF16
    const uint32_t bx_b = blockIdx.x - grid_a;
    if (uint64_t(bx_b) * rows_per_wg_b >= plan_b.total_N) return;
    const uint32_t l = threadIdx.x % lanes_b;
    const uint32_t r = threadIdx.x / lanes_b;
    const uint64_t n = uint64_t(bx_b) * rows_per_wg_b + r;
    const bool active = n < plan_b.total_N;

    uint32_t t = 0u, loc_n = 0u;
    if (active) resolve_multi_row(plan_b, uint32_t(n), t, loc_n);

    float acc[MAXM];
#pragma unroll
    for (uint32_t m = 0; m < MAXM; ++m) acc[m] = 0.0f;

    if (active) {
        const uint32_t nb = blocks_per_row<GgmlType::BF16>(K);
        const uint8_t* wrow =
            plan_b.w[t] +
            uint64_t(loc_n) * (uint64_t(nb) * ::ember::dev::QGeom<GgmlType::BF16>::tbytes);
        stream_fp_gemv<GgmlType::BF16, XK, MAXM>(wrow, plan_b.side[t], plan_b.side_bn[t],
                                                 plan_b.side_bk[t], loc_n, x, M, K, l, lanes_b,
                                                 acc);
    }

    ::ember::dev::row_reduce_all(acc, lanes_b, r, l, smem.red);

    if (active && l == 0u) {
        const float* side_ptr = plan_b.side[t];
        const uint32_t side_bn = plan_b.side_bn[t];
        const uint32_t side_bk = plan_b.side_bk[t];
        float* y_ptr = plan_b.y[t];
        const uint32_t y_stride = plan_b.y_stride[t];
        const uint32_t y_col = plan_b.y_col_off[t] + loc_n;
        if (side_ptr != nullptr && side_bk == 0u) {
            const float sv = side_ptr[loc_n / side_bn];
#pragma unroll
            for (uint32_t m = 0; m < MAXM; ++m) {
                if (m < M) y_ptr[uint64_t(m) * y_stride + y_col] = acc[m] * sv;
            }
        } else {
#pragma unroll
            for (uint32_t m = 0; m < MAXM; ++m) {
                if (m < M) y_ptr[uint64_t(m) * y_stride + y_col] = acc[m];
            }
        }
    }
}

template <GgmlType T_A, XKind XK>
void launch_gemv_multi_dual_bucket_t(rt::StreamHandle s, const GemvMultiPlan& plan_a,
                                     const GemvMultiPlan& plan_b, const void* x, uint32_t M,
                                     uint64_t K) {
    static_assert(T_A == GgmlType::Q8_0 || T_A == GgmlType::NVFP4, "Q8_0/NVFP4 only");
    const uint32_t work_a = (T_A == GgmlType::NVFP4) ? uint32_t(K / 64) : uint32_t(K / 32);
    const uint32_t work_b = uint32_t(K / 8);
    const uint32_t total_Na = plan_a.total_N;
    const uint32_t total_Nb = plan_b.total_N;
    hipStream_t st = static_cast<hipStream_t>(s);

    uint32_t lanes_b = pow2_floor(work_b);
    if (M <= 16 && lanes_b == 32u) {
        while (lanes_b < 128u && (lanes_b * 2u) <= work_b &&
               ((total_Nb + (kWG / lanes_b) - 1u) / (kWG / lanes_b)) < 384u) {
            lanes_b *= 2u;
        }
    }
    const uint32_t rows_b = kWG / lanes_b;
    const uint32_t grid_b = (total_Nb + rows_b - 1u) / rows_b;

    const bool use_mr =
        (M == 1u && work_a >= 32u && total_Na >= 2048u &&
         (T_A == GgmlType::NVFP4 || total_Na <= 16384u));
    if (use_mr) {
        if constexpr (T_A == GgmlType::Q8_0) {
            const uint32_t grid_a = (total_Na + 7u) / 8u;
            const uint32_t gx = ::ember::dev::rdna4_wave_pad_x(grid_a + grid_b, 1u, kWG);
            k_gemv_multi_dual_mr<T_A, XK, 1><<<dim3(gx), dim3(kWG), 0, st>>>(
                plan_a, plan_b, x, K, grid_b, lanes_b, rows_b);
            check_hip_launch(__FILE__, __LINE__, "k_gemv_multi_dual_mr<1>");
        } else {
            if (total_Na >= 6144u) {
                const uint32_t grid_a = (total_Na + 31u) / 32u;
                const uint32_t gx = ::ember::dev::rdna4_wave_pad_x(grid_a + grid_b, 1u, kWG);
                k_gemv_multi_dual_mr<T_A, XK, 4><<<dim3(gx), dim3(kWG), 0, st>>>(
                    plan_a, plan_b, x, K, grid_b, lanes_b, rows_b);
                check_hip_launch(__FILE__, __LINE__, "k_gemv_multi_dual_mr<4>");
            } else {
                const uint32_t grid_a = (total_Na + 15u) / 16u;
                const uint32_t gx = ::ember::dev::rdna4_wave_pad_x(grid_a + grid_b, 1u, kWG);
                k_gemv_multi_dual_mr<T_A, XK, 2><<<dim3(gx), dim3(kWG), 0, st>>>(
                    plan_a, plan_b, x, K, grid_b, lanes_b, rows_b);
                check_hip_launch(__FILE__, __LINE__, "k_gemv_multi_dual_mr<2>");
            }
        }
        return;
    }

    if (M >= 2u && M <= 16u && work_a >= 32u && total_Na >= 2048u) {
        if (M <= 4u) {
            if (total_Na >= 6144u) {
                const uint32_t grid_a = (total_Na + 31u) / 32u;
                const uint32_t gx = ::ember::dev::rdna4_wave_pad_x(grid_a + grid_b, 1u, kWG);
                k_gemv_multi_dual_mr_batched<T_A, XK, 4, 4><<<dim3(gx), dim3(kWG), 0, st>>>(
                    plan_a, plan_b, x, M, K, grid_b, lanes_b, rows_b);
                check_hip_launch(__FILE__, __LINE__, "k_gemv_multi_dual_mr_batched<4,4>");
            } else {
                const uint32_t grid_a = (total_Na + 15u) / 16u;
                const uint32_t gx = ::ember::dev::rdna4_wave_pad_x(grid_a + grid_b, 1u, kWG);
                k_gemv_multi_dual_mr_batched<T_A, XK, 4, 2><<<dim3(gx), dim3(kWG), 0, st>>>(
                    plan_a, plan_b, x, M, K, grid_b, lanes_b, rows_b);
                check_hip_launch(__FILE__, __LINE__, "k_gemv_multi_dual_mr_batched<4,2>");
            }
        } else if (M <= 8u) {
            if (total_Na >= 6144u) {
                const uint32_t grid_a = (total_Na + 31u) / 32u;
                const uint32_t gx = ::ember::dev::rdna4_wave_pad_x(grid_a + grid_b, 1u, kWG);
                k_gemv_multi_dual_mr_batched<T_A, XK, 8, 4><<<dim3(gx), dim3(kWG), 0, st>>>(
                    plan_a, plan_b, x, M, K, grid_b, lanes_b, rows_b);
                check_hip_launch(__FILE__, __LINE__, "k_gemv_multi_dual_mr_batched<8,4>");
            } else {
                const uint32_t grid_a = (total_Na + 15u) / 16u;
                const uint32_t gx = ::ember::dev::rdna4_wave_pad_x(grid_a + grid_b, 1u, kWG);
                k_gemv_multi_dual_mr_batched<T_A, XK, 8, 2><<<dim3(gx), dim3(kWG), 0, st>>>(
                    plan_a, plan_b, x, M, K, grid_b, lanes_b, rows_b);
                check_hip_launch(__FILE__, __LINE__, "k_gemv_multi_dual_mr_batched<8,2>");
            }
        } else {
            const uint32_t grid_a = (total_Na + 15u) / 16u;
            const uint32_t gx = ::ember::dev::rdna4_wave_pad_x(grid_a + grid_b, 1u, kWG);
            k_gemv_multi_dual_mr_batched<T_A, XK, 16, 2><<<dim3(gx), dim3(kWG), 0, st>>>(
                plan_a, plan_b, x, M, K, grid_b, lanes_b, rows_b);
            check_hip_launch(__FILE__, __LINE__, "k_gemv_multi_dual_mr_batched<16,2>");
        }
        return;
    }

    uint32_t lanes_a = pow2_floor(work_a);
    const bool keep_lanes32 =
        ((T_A == GgmlType::Q8_0 && total_Na >= 2048u && total_Na <= 16384u) ||
         (T_A == GgmlType::NVFP4 && total_Na >= 2048u)) &&
        work_a >= 32u;
    if (M <= 16 && lanes_a == 32u && !keep_lanes32) {
        while (lanes_a < 128u && (lanes_a * 2u) <= work_a &&
               ((total_Na + (kWG / lanes_a) - 1u) / (kWG / lanes_a)) < 384u) {
            lanes_a *= 2u;
        }
    }
    const uint32_t rows_a = kWG / lanes_a;
    const uint32_t grid_a = (total_Na + rows_a - 1u) / rows_a;
    const uint32_t grid_ab = ::ember::dev::rdna4_wave_pad_x(grid_a + grid_b, 1u, kWG);

    if (M <= 1) {
        k_gemv_multi_dual<T_A, XK, 1><<<dim3(grid_ab), dim3(kWG), 0, st>>>(
            plan_a, plan_b, x, M, K, grid_a, lanes_a, rows_a, lanes_b, rows_b);
        check_hip_launch(__FILE__, __LINE__, "k_gemv_multi_dual<1>");
    } else if (M <= 4) {
        k_gemv_multi_dual<T_A, XK, 4><<<dim3(grid_ab), dim3(kWG), 0, st>>>(
            plan_a, plan_b, x, M, K, grid_a, lanes_a, rows_a, lanes_b, rows_b);
        check_hip_launch(__FILE__, __LINE__, "k_gemv_multi_dual<4>");
    } else if (M <= 8) {
        k_gemv_multi_dual<T_A, XK, 8><<<dim3(grid_ab), dim3(kWG), 0, st>>>(
            plan_a, plan_b, x, M, K, grid_a, lanes_a, rows_a, lanes_b, rows_b);
        check_hip_launch(__FILE__, __LINE__, "k_gemv_multi_dual<8>");
    } else if (M <= 16) {
        k_gemv_multi_dual<T_A, XK, 16><<<dim3(grid_ab), dim3(kWG), 0, st>>>(
            plan_a, plan_b, x, M, K, grid_a, lanes_a, rows_a, lanes_b, rows_b);
        check_hip_launch(__FILE__, __LINE__, "k_gemv_multi_dual<16>");
    } else {
        const uint64_t elem_bytes = (XK == XKind::F32) ? 4 : 2;
        for (uint32_t m0 = 0; m0 < M; m0 += 16) {
            const uint32_t slice = (M - m0 < 16) ? (M - m0) : 16;
            const void* xm = static_cast<const uint8_t*>(x) + uint64_t(m0) * K * elem_bytes;
            GemvMultiPlan sub_a = plan_a;
            GemvMultiPlan sub_b = plan_b;
            for (uint32_t t = 0; t < sub_a.n_targets; ++t) {
                sub_a.y[t] += uint64_t(m0) * sub_a.y_stride[t];
            }
            for (uint32_t t = 0; t < sub_b.n_targets; ++t) {
                sub_b.y[t] += uint64_t(m0) * sub_b.y_stride[t];
            }
            k_gemv_multi_dual<T_A, XK, 16><<<dim3(grid_ab), dim3(kWG), 0, st>>>(
                sub_a, sub_b, xm, slice, K, grid_a, lanes_a, rows_a, lanes_b, rows_b);
            check_hip_launch(__FILE__, __LINE__, "k_gemv_multi_dual<16-slice>");
        }
    }
}

template <GgmlType T_A>
void launch_gemv_multi_dual_t(rt::StreamHandle s, const GemvMultiPlan& plan_a,
                              const GemvMultiPlan& plan_b, const void* x, XKind xk, uint32_t M,
                              uint64_t K) {
    if (xk == XKind::F32) {
        launch_gemv_multi_dual_bucket_t<T_A, XKind::F32>(s, plan_a, plan_b, x, M, K);
    } else {
        launch_gemv_multi_dual_bucket_t<T_A, XKind::BF16>(s, plan_a, plan_b, x, M, K);
    }
}

// ---------------------------------------------------------------------------
// MoE gate_up / down kernel templates (specialized on MAX_CNT in {1, 4, 16})
// ---------------------------------------------------------------------------

template <GgmlType T>
__device__ __forceinline__ float dot32_side(const float (&v)[32], const float* xrow,
                                            const float* side, uint32_t side_bk,
                                            uint32_t n_for_side, uint32_t K, uint64_t k0) {
    const float d = ::ember::dev::dot32<kern::XKind::F32>(v, xrow);
    constexpr bool kCan2DSide = (T == GgmlType::F8_E4M3 || T == GgmlType::F32 ||
                                 T == GgmlType::F16 || T == GgmlType::BF16);
    if constexpr (kCan2DSide) {
        if (side != nullptr && side_bk > 0) {
            const uint32_t kb = ::ember::dev::div_pow2_or_u32(K, side_bk);
            const uint32_t bk = ((side_bk & (side_bk - 1u)) == 0u)
                                    ? uint32_t(k0 >> uint32_t(__ffs(int(side_bk)) - 1))
                                    : (uint32_t(k0 >> 5) / (side_bk >> 5));
            return d * side[::ember::dev::div_pow2_or_u32(n_for_side, kSideBlockN) * kb + bk];
        }
    }
    return d;
}

template <GgmlType T, int MAX_CNT>
__device__ __forceinline__ void stream_fp_moe_row(const uint8_t* __restrict__ wrow,
                                                  const float* __restrict__ side,
                                                  uint32_t side_bk, uint32_t n_for_side,
                                                  const float* __restrict__ xbase,
                                                  const int32_t* __restrict__ list, uint32_t cnt,
                                                  uint32_t k, uint32_t nslot, bool map_token,
                                                  uint64_t K, uint32_t l, uint32_t lanes,
                                                  float (&acc)[MAX_CNT]) {
    const bool has_2d = (side_bk > 0 && side != nullptr);
    const uint32_t kb = has_2d ? ::ember::dev::div_pow2_or_u32(uint32_t(K), side_bk) : 1u;
    const uint32_t row_s =
        has_2d ? (::ember::dev::div_pow2_or_u32(n_for_side, kSideBlockN) * kb) : 0u;

    uint32_t row_idx[MAX_CNT];
#pragma unroll
    for (uint32_t t = 0; t < MAX_CNT; ++t) {
        if (t < cnt) {
            const int32_t slot = list[t];
            row_idx[t] = map_token
                             ? ((slot < int32_t(nslot)) ? (uint32_t(slot) / k)
                                                        : (uint32_t(slot) - nslot))
                             : uint32_t(slot);
        } else {
            row_idx[t] = 0u;
        }
    }

#if defined(__GFX12__)
    constexpr uint32_t kStep =
        (T == GgmlType::F32) ? 4u : ((T == GgmlType::F8_E4M3) ? 16u : 8u);
#else
    constexpr uint32_t kStep = (T == GgmlType::F32 || T == GgmlType::F8_E4M3) ? 4u : 8u;
#endif
    const uint32_t v_per_bk = has_2d ? (side_bk / kStep) : 1u;
    const bool pow2_bk = has_2d && ((v_per_bk & (v_per_bk - 1u)) == 0u);
    const uint32_t bk_shift = pow2_bk ? uint32_t(__ffs(int(v_per_bk)) - 1) : 0u;
    const uint32_t step_q = (has_2d && !pow2_bk) ? (lanes / v_per_bk) : 0u;
    const uint32_t step_r = (has_2d && !pow2_bk) ? (lanes - step_q * v_per_bk) : 0u;
    uint32_t bk_idx = (has_2d && !pow2_bk) ? (l / v_per_bk) : 0u;
    uint32_t bk_rem = (has_2d && !pow2_bk) ? (l - bk_idx * v_per_bk) : 0u;

#if defined(__GFX12__)
    if constexpr (T == GgmlType::F8_E4M3) {
        const uint32_t nvec = uint32_t(K / 16);
        using f32x2 = float __attribute__((ext_vector_type(2)));
        for (uint32_t v = l; v < nvec; v += lanes) {
            const uint4 w = ::ember::dev::load_u128_a16<true>(wrow + uint64_t(v) * 16);
            const uint32_t words[4] = {w.x, w.y, w.z, w.w};
            float wv[16];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const f32x2 p0 = __builtin_amdgcn_cvt_pk_f32_fp8(words[j], false);
                const f32x2 p1 = __builtin_amdgcn_cvt_pk_f32_fp8(words[j], true);
                wv[4 * j + 0] = p0[0];
                wv[4 * j + 1] = p0[1];
                wv[4 * j + 2] = p1[0];
                wv[4 * j + 3] = p1[1];
            }
            const uint64_t kq = uint64_t(v) * 16;
            const float sc = has_2d ? side[row_s + (pow2_bk ? (v >> bk_shift) : bk_idx)] : 1.0f;
#pragma unroll
            for (uint32_t t = 0; t < MAX_CNT; ++t) {
                if (t < cnt) {
                    const uint8_t* xp =
                        reinterpret_cast<const uint8_t*>(xbase + uint64_t(row_idx[t]) * K + kq);
                    float a = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint4 xv = ::ember::dev::ld_u128(xp + 16 * j);
                        a = fmaf(wv[4 * j + 0], ::ember::dev::u32_as_f32(xv.x), a);
                        a = fmaf(wv[4 * j + 1], ::ember::dev::u32_as_f32(xv.y), a);
                        a = fmaf(wv[4 * j + 2], ::ember::dev::u32_as_f32(xv.z), a);
                        a = fmaf(wv[4 * j + 3], ::ember::dev::u32_as_f32(xv.w), a);
                    }
                    acc[t] += has_2d ? (sc * a) : a;
                }
            }
            if (has_2d && !pow2_bk) {
                bk_idx += step_q;
                bk_rem += step_r;
                if (bk_rem >= v_per_bk) {
                    bk_rem -= v_per_bk;
                    ++bk_idx;
                }
            }
        }
        return;
    }
#endif

    if constexpr (T == GgmlType::F32 || T == GgmlType::F8_E4M3) {
        const uint32_t nvec = uint32_t(K / 4);
        for (uint32_t v = l; v < nvec; v += lanes) {
            float w0, w1, w2, w3;
            if constexpr (T == GgmlType::F32) {
                const uint4 w = ::ember::dev::load_u128_a16<true>(wrow + uint64_t(v) * 16);
                w0 = ::ember::dev::u32_as_f32(w.x);
                w1 = ::ember::dev::u32_as_f32(w.y);
                w2 = ::ember::dev::u32_as_f32(w.z);
                w3 = ::ember::dev::u32_as_f32(w.w);
            } else {
                const uint32_t w = ::ember::dev::load_u32_a4<true>(wrow + uint64_t(v) * 4);
                w0 = ::ember::dev::f8_e4m3_f32(uint8_t(w & 0xFFu));
                w1 = ::ember::dev::f8_e4m3_f32(uint8_t((w >> 8) & 0xFFu));
                w2 = ::ember::dev::f8_e4m3_f32(uint8_t((w >> 16) & 0xFFu));
                w3 = ::ember::dev::f8_e4m3_f32(uint8_t(w >> 24));
            }
            const uint64_t kq = uint64_t(v) * 4;
            const float sc = has_2d ? side[row_s + (pow2_bk ? (v >> bk_shift) : bk_idx)] : 1.0f;
#pragma unroll
            for (uint32_t t = 0; t < MAX_CNT; ++t) {
                if (t < cnt) {
                    const uint4 xv = ::ember::dev::ld_u128(
                        reinterpret_cast<const uint8_t*>(xbase + uint64_t(row_idx[t]) * K + kq));
                    float a = 0.0f;
                    a = fmaf(w0, ::ember::dev::u32_as_f32(xv.x), a);
                    a = fmaf(w1, ::ember::dev::u32_as_f32(xv.y), a);
                    a = fmaf(w2, ::ember::dev::u32_as_f32(xv.z), a);
                    a = fmaf(w3, ::ember::dev::u32_as_f32(xv.w), a);
                    acc[t] += has_2d ? (sc * a) : a;
                }
            }
            if (has_2d && !pow2_bk) {
                bk_idx += step_q;
                bk_rem += step_r;
                if (bk_rem >= v_per_bk) {
                    bk_rem -= v_per_bk;
                    ++bk_idx;
                }
            }
        }
    } else {
        const uint32_t nvec = uint32_t(K / 8);
        for (uint32_t v = l; v < nvec; v += lanes) {
            const uint4 w = ::ember::dev::load_u128_a16<true>(wrow + uint64_t(v) * 16);
            float wv[8];
            if constexpr (T == GgmlType::BF16) {
                wv[0] = ::ember::dev::u32_as_f32(w.x << 16);
                wv[1] = ::ember::dev::u32_as_f32(w.x & 0xFFFF0000u);
                wv[2] = ::ember::dev::u32_as_f32(w.y << 16);
                wv[3] = ::ember::dev::u32_as_f32(w.y & 0xFFFF0000u);
                wv[4] = ::ember::dev::u32_as_f32(w.z << 16);
                wv[5] = ::ember::dev::u32_as_f32(w.z & 0xFFFF0000u);
                wv[6] = ::ember::dev::u32_as_f32(w.w << 16);
                wv[7] = ::ember::dev::u32_as_f32(w.w & 0xFFFF0000u);
            } else {
                wv[0] = ::ember::dev::f16b_to_f32(uint16_t(w.x & 0xFFFFu));
                wv[1] = ::ember::dev::f16b_to_f32(uint16_t(w.x >> 16));
                wv[2] = ::ember::dev::f16b_to_f32(uint16_t(w.y & 0xFFFFu));
                wv[3] = ::ember::dev::f16b_to_f32(uint16_t(w.y >> 16));
                wv[4] = ::ember::dev::f16b_to_f32(uint16_t(w.z & 0xFFFFu));
                wv[5] = ::ember::dev::f16b_to_f32(uint16_t(w.z >> 16));
                wv[6] = ::ember::dev::f16b_to_f32(uint16_t(w.w & 0xFFFFu));
                wv[7] = ::ember::dev::f16b_to_f32(uint16_t(w.w >> 16));
            }
            const uint64_t kq = uint64_t(v) * 8;
            const float sc = has_2d ? side[row_s + (pow2_bk ? (v >> bk_shift) : bk_idx)] : 1.0f;
#pragma unroll
            for (uint32_t t = 0; t < MAX_CNT; ++t) {
                if (t < cnt) {
                    const uint8_t* xp =
                        reinterpret_cast<const uint8_t*>(xbase + uint64_t(row_idx[t]) * K + kq);
                    const uint4 x0 = ::ember::dev::ld_u128(xp);
                    const uint4 x1 = ::ember::dev::ld_u128(xp + 16);
                    float a = 0.0f;
                    a = fmaf(wv[0], ::ember::dev::u32_as_f32(x0.x), a);
                    a = fmaf(wv[1], ::ember::dev::u32_as_f32(x0.y), a);
                    a = fmaf(wv[2], ::ember::dev::u32_as_f32(x0.z), a);
                    a = fmaf(wv[3], ::ember::dev::u32_as_f32(x0.w), a);
                    a = fmaf(wv[4], ::ember::dev::u32_as_f32(x1.x), a);
                    a = fmaf(wv[5], ::ember::dev::u32_as_f32(x1.y), a);
                    a = fmaf(wv[6], ::ember::dev::u32_as_f32(x1.z), a);
                    a = fmaf(wv[7], ::ember::dev::u32_as_f32(x1.w), a);
                    acc[t] += has_2d ? (sc * a) : a;
                }
            }
            if (has_2d && !pow2_bk) {
                bk_idx += step_q;
                bk_rem += step_r;
                if (bk_rem >= v_per_bk) {
                    bk_rem -= v_per_bk;
                    ++bk_idx;
                }
            }
        }
    }
}

template <GgmlType T, int MAX_CNT, bool USE_PREQ>
__global__ void __launch_bounds__(kWG) k_moe_gate_up(const MoESlot* __restrict__ slots,
                                                     const int32_t* __restrict__ u_ids,
                                                     const int32_t* __restrict__ u_off,
                                                     const int32_t* __restrict__ u_slots,
                                                     const float* __restrict__ x,
                                                     const ::ember::dev::Q8_1_Lds* __restrict__ x_q8,
                                                     float* __restrict__ gu,
                                                     uint32_t k, uint32_t nslot, uint32_t F,
                                                     uint64_t H, uint32_t side_bk,
                                                     uint32_t u_base, uint32_t lanes,
                                                     uint32_t rows_per_wg) {
    if (uint64_t(blockIdx.y) * rows_per_wg >= F) return;
    const uint32_t u = (u_base == 0u && gridDim.x == nslot + 1u)
                           ? ((blockIdx.x == 0u) ? nslot : (blockIdx.x - 1u))
                           : (u_base + blockIdx.x);
    const uint32_t eff_side_bk = (u < nslot) ? side_bk : 0u;
    const uint32_t o0 = uint32_t(u_off[u]), o1 = uint32_t(u_off[u + 1]);
    if (o0 >= o1) return; // uniform across the WG
    const MoESlot sl = slots[u_ids[u]];
    if (sl.gate == nullptr) return; // Phase 4: cold expert computed on CPU
    const uint32_t cnt = o1 - o0;
    const int32_t* list = u_slots + o0;

    const uint32_t l = threadIdx.x % lanes;
    const uint32_t r = threadIdx.x / lanes;
    const uint64_t f = uint64_t(blockIdx.y) * rows_per_wg + r;
    const bool active = f < F;

    float accg[MAX_CNT], accu[MAX_CNT];
#pragma unroll
    for (uint32_t t = 0; t < MAX_CNT; ++t) {
        accg[t] = 0.0f;
        accu[t] = 0.0f;
    }

    float* red_ptr = nullptr;

    if constexpr ((T == GgmlType::Q8_0 || T == GgmlType::NVFP4) && USE_PREQ) {
        __shared__ float s_red[8 * MAX_CNT];
        red_ptr = s_red;
        if (active) {
            const uint32_t nb = uint32_t(H) / ::ember::dev::QGeom<T>::vals;
            const uint32_t b32_total = uint32_t(H / 32);
            const uint8_t* grow = sl.gate + f * (uint64_t(nb) * ::ember::dev::QGeom<T>::tbytes);
            const uint8_t* urow = sl.up + f * (uint64_t(nb) * ::ember::dev::QGeom<T>::tbytes);

            const ::ember::dev::Q8_1_Lds* xq_ptrs[MAX_CNT];
#pragma unroll
            for (uint32_t t = 0; t < MAX_CNT; ++t) {
                if (t < cnt) {
                    const int32_t slot = list[t];
                    const uint32_t m =
                        (slot < int32_t(nslot)) ? uint32_t(slot) / k : uint32_t(slot) - nslot;
                    xq_ptrs[t] = x_q8 + uint64_t(m) * b32_total;
                } else {
                    xq_ptrs[t] = nullptr;
                }
            }

            if constexpr (T == GgmlType::Q8_0) {
                for (uint32_t b = l; b < nb; b += lanes) {
                    if constexpr (MAX_CNT == 1) {
                        const ::ember::dev::Q8_1_Lds xv = xq_ptrs[0][b];
                        {
                            const uint8_t* gblk = grow + uint64_t(b) * 34;
                            const float dw =
                                ::ember::dev::f16b_to_f32(::ember::dev::load_u16_a2<true>(gblk));
                            const uint4 q0 = ::ember::dev::load_u128_a2<true>(gblk + 2);
                            const uint4 q1 = ::ember::dev::load_u128_a2<true>(gblk + 18);
                            int sumi = 0;
                            sumi = ::ember::dev::sudot4_ss(int(q0.x), xv.q[0], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q0.y), xv.q[1], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q0.z), xv.q[2], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q0.w), xv.q[3], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q1.x), xv.q[4], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q1.y), xv.q[5], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q1.z), xv.q[6], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q1.w), xv.q[7], sumi);
                            accg[0] += dw * xv.d * float(sumi);
                        }
                        {
                            const uint8_t* ublk = urow + uint64_t(b) * 34;
                            const float dw =
                                ::ember::dev::f16b_to_f32(::ember::dev::load_u16_a2<true>(ublk));
                            const uint4 q0 = ::ember::dev::load_u128_a2<true>(ublk + 2);
                            const uint4 q1 = ::ember::dev::load_u128_a2<true>(ublk + 18);
                            int sumi = 0;
                            sumi = ::ember::dev::sudot4_ss(int(q0.x), xv.q[0], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q0.y), xv.q[1], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q0.z), xv.q[2], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q0.w), xv.q[3], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q1.x), xv.q[4], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q1.y), xv.q[5], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q1.z), xv.q[6], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q1.w), xv.q[7], sumi);
                            accu[0] += dw * xv.d * float(sumi);
                        }
                    } else {
                        {
                            const uint8_t* gblk = grow + uint64_t(b) * 34;
                            const float dw =
                                ::ember::dev::f16b_to_f32(::ember::dev::load_u16_a2<true>(gblk));
                            const uint4 q0 = ::ember::dev::load_u128_a2<true>(gblk + 2);
                            const uint4 q1 = ::ember::dev::load_u128_a2<true>(gblk + 18);
#pragma unroll
                            for (uint32_t t = 0; t < MAX_CNT; ++t) {
                                if (t < cnt) {
                                    const ::ember::dev::Q8_1_Lds& xv = xq_ptrs[t][b];
                                    int sumi = 0;
                                    sumi = ::ember::dev::sudot4_ss(int(q0.x), xv.q[0], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q0.y), xv.q[1], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q0.z), xv.q[2], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q0.w), xv.q[3], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q1.x), xv.q[4], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q1.y), xv.q[5], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q1.z), xv.q[6], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q1.w), xv.q[7], sumi);
                                    accg[t] += dw * xv.d * float(sumi);
                                }
                            }
                        }
                        {
                            const uint8_t* ublk = urow + uint64_t(b) * 34;
                            const float dw =
                                ::ember::dev::f16b_to_f32(::ember::dev::load_u16_a2<true>(ublk));
                            const uint4 q0 = ::ember::dev::load_u128_a2<true>(ublk + 2);
                            const uint4 q1 = ::ember::dev::load_u128_a2<true>(ublk + 18);
#pragma unroll
                            for (uint32_t t = 0; t < MAX_CNT; ++t) {
                                if (t < cnt) {
                                    const ::ember::dev::Q8_1_Lds& xv = xq_ptrs[t][b];
                                    int sumi = 0;
                                    sumi = ::ember::dev::sudot4_ss(int(q0.x), xv.q[0], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q0.y), xv.q[1], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q0.z), xv.q[2], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q0.w), xv.q[3], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q1.x), xv.q[4], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q1.y), xv.q[5], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q1.z), xv.q[6], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q1.w), xv.q[7], sumi);
                                    accu[t] += dw * xv.d * float(sumi);
                                }
                            }
                        }
                    }
                }
            } else {
                constexpr uint32_t lut0 = 0x03020100u, lut1 = 0x0C080604u,
                                   lut2 = 0xFDFEFF00u, lut3 = 0xF4F8FAFCu;
                for (uint32_t b = l; b < nb; b += lanes) {
                    if constexpr (MAX_CNT == 1) {
                        const ::ember::dev::Q8_1_Lds xv0 = xq_ptrs[0][2u * b + 0u];
                        const ::ember::dev::Q8_1_Lds xv1 = xq_ptrs[0][2u * b + 1u];
                        {
                            const uint8_t* gblk = grow + uint64_t(b) * 36;
                            const uint32_t d4 = ::ember::dev::load_u32_a4<true>(gblk);
                            const uint4 qs0 = ::ember::dev::load_u128_a4<true>(gblk + 4);
                            const uint4 qs1 = ::ember::dev::load_u128_a4<true>(gblk + 20);
                            const uint32_t qwords[8] = {qs0.x, qs0.y, qs0.z, qs0.w,
                                                        qs1.x, qs1.y, qs1.z, qs1.w};
#pragma unroll
                            for (int s = 0; s < 4; ++s) {
                                const ::ember::dev::Q8_1_Lds& xv = (s < 2) ? xv0 : xv1;
                                const int xoff = (s & 1) * 4;
                                const float dw = ::ember::dev::ue4m3_half_f32(
                                    uint8_t((d4 >> (8 * s)) & 0xFFu));
                                const int2 qA = ::ember::dev::nib_lut16(qwords[2 * s + 0], lut0,
                                                                        lut1, lut2, lut3);
                                const int2 qB = ::ember::dev::nib_lut16(qwords[2 * s + 1], lut0,
                                                                        lut1, lut2, lut3);
                                int sumi = 0;
                                sumi = ::ember::dev::sudot4_ss(qA.x, xv.q[xoff + 0], sumi);
                                sumi = ::ember::dev::sudot4_ss(qB.x, xv.q[xoff + 1], sumi);
                                sumi = ::ember::dev::sudot4_ss(qA.y, xv.q[xoff + 2], sumi);
                                sumi = ::ember::dev::sudot4_ss(qB.y, xv.q[xoff + 3], sumi);
                                accg[0] += dw * xv.d * float(sumi);
                            }
                        }
                        {
                            const uint8_t* ublk = urow + uint64_t(b) * 36;
                            const uint32_t d4 = ::ember::dev::load_u32_a4<true>(ublk);
                            const uint4 qs0 = ::ember::dev::load_u128_a4<true>(ublk + 4);
                            const uint4 qs1 = ::ember::dev::load_u128_a4<true>(ublk + 20);
                            const uint32_t qwords[8] = {qs0.x, qs0.y, qs0.z, qs0.w,
                                                        qs1.x, qs1.y, qs1.z, qs1.w};
#pragma unroll
                            for (int s = 0; s < 4; ++s) {
                                const ::ember::dev::Q8_1_Lds& xv = (s < 2) ? xv0 : xv1;
                                const int xoff = (s & 1) * 4;
                                const float dw = ::ember::dev::ue4m3_half_f32(
                                    uint8_t((d4 >> (8 * s)) & 0xFFu));
                                const int2 qA = ::ember::dev::nib_lut16(qwords[2 * s + 0], lut0,
                                                                        lut1, lut2, lut3);
                                const int2 qB = ::ember::dev::nib_lut16(qwords[2 * s + 1], lut0,
                                                                        lut1, lut2, lut3);
                                int sumi = 0;
                                sumi = ::ember::dev::sudot4_ss(qA.x, xv.q[xoff + 0], sumi);
                                sumi = ::ember::dev::sudot4_ss(qB.x, xv.q[xoff + 1], sumi);
                                sumi = ::ember::dev::sudot4_ss(qA.y, xv.q[xoff + 2], sumi);
                                sumi = ::ember::dev::sudot4_ss(qB.y, xv.q[xoff + 3], sumi);
                                accu[0] += dw * xv.d * float(sumi);
                            }
                        }
                    } else {
                        {
                            const uint8_t* gblk = grow + uint64_t(b) * 36;
                            const uint32_t d4 = ::ember::dev::load_u32_a4<true>(gblk);
                            const uint4 qs0 = ::ember::dev::load_u128_a4<true>(gblk + 4);
                            const uint4 qs1 = ::ember::dev::load_u128_a4<true>(gblk + 20);
                            const uint32_t qwords[8] = {qs0.x, qs0.y, qs0.z, qs0.w,
                                                        qs1.x, qs1.y, qs1.z, qs1.w};
#pragma unroll
                            for (int s = 0; s < 4; ++s) {
                                const float dw = ::ember::dev::ue4m3_half_f32(
                                    uint8_t((d4 >> (8 * s)) & 0xFFu));
                                const int2 qA = ::ember::dev::nib_lut16(qwords[2 * s + 0], lut0,
                                                                        lut1, lut2, lut3);
                                const int2 qB = ::ember::dev::nib_lut16(qwords[2 * s + 1], lut0,
                                                                        lut1, lut2, lut3);
                                const uint32_t b32 = 2u * b + uint32_t(s >> 1);
                                const int xoff = (s & 1) * 4;
#pragma unroll
                                for (uint32_t t = 0; t < MAX_CNT; ++t) {
                                    if (t < cnt) {
                                        const ::ember::dev::Q8_1_Lds& xv = xq_ptrs[t][b32];
                                        int sumi = 0;
                                        sumi = ::ember::dev::sudot4_ss(qA.x, xv.q[xoff + 0], sumi);
                                        sumi = ::ember::dev::sudot4_ss(qB.x, xv.q[xoff + 1], sumi);
                                        sumi = ::ember::dev::sudot4_ss(qA.y, xv.q[xoff + 2], sumi);
                                        sumi = ::ember::dev::sudot4_ss(qB.y, xv.q[xoff + 3], sumi);
                                        accg[t] += dw * xv.d * float(sumi);
                                    }
                                }
                            }
                        }
                        {
                            const uint8_t* ublk = urow + uint64_t(b) * 36;
                            const uint32_t d4 = ::ember::dev::load_u32_a4<true>(ublk);
                            const uint4 qs0 = ::ember::dev::load_u128_a4<true>(ublk + 4);
                            const uint4 qs1 = ::ember::dev::load_u128_a4<true>(ublk + 20);
                            const uint32_t qwords[8] = {qs0.x, qs0.y, qs0.z, qs0.w,
                                                        qs1.x, qs1.y, qs1.z, qs1.w};
#pragma unroll
                            for (int s = 0; s < 4; ++s) {
                                const float dw = ::ember::dev::ue4m3_half_f32(
                                    uint8_t((d4 >> (8 * s)) & 0xFFu));
                                const int2 qA = ::ember::dev::nib_lut16(qwords[2 * s + 0], lut0,
                                                                        lut1, lut2, lut3);
                                const int2 qB = ::ember::dev::nib_lut16(qwords[2 * s + 1], lut0,
                                                                        lut1, lut2, lut3);
                                const uint32_t b32 = 2u * b + uint32_t(s >> 1);
                                const int xoff = (s & 1) * 4;
#pragma unroll
                                for (uint32_t t = 0; t < MAX_CNT; ++t) {
                                    if (t < cnt) {
                                        const ::ember::dev::Q8_1_Lds& xv = xq_ptrs[t][b32];
                                        int sumi = 0;
                                        sumi = ::ember::dev::sudot4_ss(qA.x, xv.q[xoff + 0], sumi);
                                        sumi = ::ember::dev::sudot4_ss(qB.x, xv.q[xoff + 1], sumi);
                                        sumi = ::ember::dev::sudot4_ss(qA.y, xv.q[xoff + 2], sumi);
                                        sumi = ::ember::dev::sudot4_ss(qB.y, xv.q[xoff + 3], sumi);
                                        accu[t] += dw * xv.d * float(sumi);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    } else if constexpr (T == GgmlType::Q8_0 || T == GgmlType::NVFP4) {
        constexpr uint32_t K_TILE_32 = GemvTileCfg<MAX_CNT>::kTile32;
        union Smem {
            ::ember::dev::Q8_1_Lds q8[MAX_CNT][K_TILE_32];
            float red[8 * MAX_CNT];
        };
        __shared__ Smem smem;
        red_ptr = smem.red;

        const uint32_t nb = uint32_t(H) / ::ember::dev::QGeom<T>::vals;
        const uint8_t* grow =
            active ? (sl.gate + f * (uint64_t(nb) * ::ember::dev::QGeom<T>::tbytes)) : nullptr;
        const uint8_t* urow =
            active ? (sl.up + f * (uint64_t(nb) * ::ember::dev::QGeom<T>::tbytes)) : nullptr;
        const uint32_t b32_total = uint32_t(H / 32);
        const uint32_t warp = threadIdx.x >> 5;
        const uint32_t lane = threadIdx.x & 31u;
        constexpr uint32_t nwarps = kWG >> 5;

        for (uint32_t k32_base = 0; k32_base < b32_total; k32_base += K_TILE_32) {
            const uint32_t rem = b32_total - k32_base;
            const uint32_t tile_b32 = (rem < K_TILE_32) ? rem : K_TILE_32;

            const uint32_t tasks = cnt * tile_b32;
            for (uint32_t tk = warp; tk < tasks; tk += nwarps) {
                const uint32_t t = (MAX_CNT == 1) ? 0u : (tk / tile_b32);
                const uint32_t bt = (MAX_CNT == 1) ? tk : (tk % tile_b32);
                const int32_t slot = list[t];
                const uint32_t m =
                    (slot < int32_t(nslot)) ? uint32_t(slot) / k : uint32_t(slot) - nslot;
                const uint64_t k0 = uint64_t(k32_base + bt) * 32;
                ::ember::dev::quantize_x32_warp<XKind::F32>(x + uint64_t(m) * H, k0, lane,
                                                            smem.q8[t][bt]);
            }
            __syncthreads();

            if (active) {
                if constexpr (T == GgmlType::Q8_0) {
                    for (uint32_t bt = l; bt < tile_b32; bt += lanes) {
                        const uint32_t b = k32_base + bt;
                        {
                            const uint8_t* gblk = grow + uint64_t(b) * 34;
                            const float dw =
                                ::ember::dev::f16b_to_f32(::ember::dev::load_u16_a2<true>(gblk));
                            const uint4 q0 = ::ember::dev::load_u128_a2<true>(gblk + 2);
                            const uint4 q1 = ::ember::dev::load_u128_a2<true>(gblk + 18);
#pragma nounroll
                            for (uint32_t t = 0; t < MAX_CNT; ++t) {
                                if (t < cnt) {
                                    const int32_t* xp = smem.q8[t][bt].q;
                                    int sumi = 0;
                                    sumi = ::ember::dev::sudot4_ss(int(q0.x), xp[0], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q0.y), xp[1], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q0.z), xp[2], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q0.w), xp[3], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q1.x), xp[4], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q1.y), xp[5], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q1.z), xp[6], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q1.w), xp[7], sumi);
                                    accg[t] += dw * smem.q8[t][bt].d * float(sumi);
                                }
                            }
                        }
                        {
                            const uint8_t* ublk = urow + uint64_t(b) * 34;
                            const float dw =
                                ::ember::dev::f16b_to_f32(::ember::dev::load_u16_a2<true>(ublk));
                            const uint4 q0 = ::ember::dev::load_u128_a2<true>(ublk + 2);
                            const uint4 q1 = ::ember::dev::load_u128_a2<true>(ublk + 18);
#pragma nounroll
                            for (uint32_t t = 0; t < MAX_CNT; ++t) {
                                if (t < cnt) {
                                    const int32_t* xp = smem.q8[t][bt].q;
                                    int sumi = 0;
                                    sumi = ::ember::dev::sudot4_ss(int(q0.x), xp[0], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q0.y), xp[1], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q0.z), xp[2], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q0.w), xp[3], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q1.x), xp[4], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q1.y), xp[5], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q1.z), xp[6], sumi);
                                    sumi = ::ember::dev::sudot4_ss(int(q1.w), xp[7], sumi);
                                    accu[t] += dw * smem.q8[t][bt].d * float(sumi);
                                }
                            }
                        }
                    }
                } else {
                    constexpr uint32_t lut0 = 0x03020100u, lut1 = 0x0C080604u,
                                       lut2 = 0xFDFEFF00u, lut3 = 0xF4F8FAFCu;
                    const uint32_t b64_base = k32_base >> 1;
                    const uint32_t tile_b64 = tile_b32 >> 1;
                    for (uint32_t b_loc = l; b_loc < tile_b64; b_loc += lanes) {
                        const uint32_t b = b64_base + b_loc;
                        {
                            const uint8_t* gblk = grow + uint64_t(b) * 36;
                            const uint32_t d4 = ::ember::dev::load_u32_a4<true>(gblk);
                            const uint4 qs0 = ::ember::dev::load_u128_a4<true>(gblk + 4);
                            const uint4 qs1 = ::ember::dev::load_u128_a4<true>(gblk + 20);
                            const uint32_t qwords[8] = {qs0.x, qs0.y, qs0.z, qs0.w,
                                                        qs1.x, qs1.y, qs1.z, qs1.w};
#pragma unroll
                            for (int s = 0; s < 4; ++s) {
                                const float dw = ::ember::dev::ue4m3_half_f32(
                                    uint8_t((d4 >> (8 * s)) & 0xFFu));
                                const int2 qA = ::ember::dev::nib_lut16(qwords[2 * s + 0], lut0,
                                                                        lut1, lut2, lut3);
                                const int2 qB = ::ember::dev::nib_lut16(qwords[2 * s + 1], lut0,
                                                                        lut1, lut2, lut3);
                                const uint32_t bt32 = 2u * b_loc + uint32_t(s >> 1);
                                const int xoff = (s & 1) * 4;
#pragma nounroll
                                for (uint32_t t = 0; t < MAX_CNT; ++t) {
                                    if (t < cnt) {
                                        const int32_t* xp = smem.q8[t][bt32].q + xoff;
                                        int sumi = 0;
                                        sumi = ::ember::dev::sudot4_ss(qA.x, xp[0], sumi);
                                        sumi = ::ember::dev::sudot4_ss(qB.x, xp[1], sumi);
                                        sumi = ::ember::dev::sudot4_ss(qA.y, xp[2], sumi);
                                        sumi = ::ember::dev::sudot4_ss(qB.y, xp[3], sumi);
                                        accg[t] += dw * smem.q8[t][bt32].d * float(sumi);
                                    }
                                }
                            }
                        }
                        {
                            const uint8_t* ublk = urow + uint64_t(b) * 36;
                            const uint32_t d4 = ::ember::dev::load_u32_a4<true>(ublk);
                            const uint4 qs0 = ::ember::dev::load_u128_a4<true>(ublk + 4);
                            const uint4 qs1 = ::ember::dev::load_u128_a4<true>(ublk + 20);
                            const uint32_t qwords[8] = {qs0.x, qs0.y, qs0.z, qs0.w,
                                                        qs1.x, qs1.y, qs1.z, qs1.w};
#pragma unroll
                            for (int s = 0; s < 4; ++s) {
                                const float dw = ::ember::dev::ue4m3_half_f32(
                                    uint8_t((d4 >> (8 * s)) & 0xFFu));
                                const int2 qA = ::ember::dev::nib_lut16(qwords[2 * s + 0], lut0,
                                                                        lut1, lut2, lut3);
                                const int2 qB = ::ember::dev::nib_lut16(qwords[2 * s + 1], lut0,
                                                                        lut1, lut2, lut3);
                                const uint32_t bt32 = 2u * b_loc + uint32_t(s >> 1);
                                const int xoff = (s & 1) * 4;
#pragma nounroll
                                for (uint32_t t = 0; t < MAX_CNT; ++t) {
                                    if (t < cnt) {
                                        const int32_t* xp = smem.q8[t][bt32].q + xoff;
                                        int sumi = 0;
                                        sumi = ::ember::dev::sudot4_ss(qA.x, xp[0], sumi);
                                        sumi = ::ember::dev::sudot4_ss(qB.x, xp[1], sumi);
                                        sumi = ::ember::dev::sudot4_ss(qA.y, xp[2], sumi);
                                        sumi = ::ember::dev::sudot4_ss(qB.y, xp[3], sumi);
                                        accu[t] += dw * smem.q8[t][bt32].d * float(sumi);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (k32_base + K_TILE_32 < b32_total) __syncthreads();
        }
    } else if constexpr (T == GgmlType::F32 || T == GgmlType::F16 || T == GgmlType::BF16 ||
                         T == GgmlType::F8_E4M3) {
        __shared__ float s_red[8 * MAX_CNT];
        red_ptr = s_red;
        if (active) {
            const uint32_t nb = uint32_t(H) / ::ember::dev::QGeom<T>::vals;
            const uint8_t* grow = sl.gate + f * (uint64_t(nb) * ::ember::dev::QGeom<T>::tbytes);
            const uint8_t* urow = sl.up + f * (uint64_t(nb) * ::ember::dev::QGeom<T>::tbytes);
            stream_fp_moe_row<T, MAX_CNT>(grow, sl.side_gate, eff_side_bk, uint32_t(f), x, list,
                                          cnt, k, nslot, true, H, l, lanes, accg);
            stream_fp_moe_row<T, MAX_CNT>(urow, sl.side_up, eff_side_bk, uint32_t(f), x, list,
                                          cnt, k, nslot, true, H, l, lanes, accu);
        }
    } else {
        __shared__ float s_red[8 * MAX_CNT];
        __shared__ uint64_t s_iq_grid[::ember::dev::IqLdsGrid<T>::kU64Words];
        __shared__ uint32_t s_m[MAX_CNT];
        red_ptr = s_red;
        if constexpr (::ember::dev::IqLdsGrid<T>::kUseLds) {
            ::ember::dev::load_iq_lds_grid<T, kWG>(s_iq_grid, threadIdx.x);
        }
        if constexpr (MAX_CNT > 1) {
            if (threadIdx.x < cnt) {
                const int32_t slot = list[threadIdx.x];
                s_m[threadIdx.x] =
                    (slot < int32_t(nslot)) ? (uint32_t(slot) / k) : (uint32_t(slot) - nslot);
            }
        }
        if constexpr (::ember::dev::IqLdsGrid<T>::kUseLds || MAX_CNT > 1) {
            __syncthreads();
        }
        if (active) {
            constexpr uint32_t cpb = ::ember::dev::QGeom<T>::cpb;
            const uint32_t nb = uint32_t(H) / ::ember::dev::QGeom<T>::vals;
            const uint32_t nchunks = uint32_t(H / 32);
            const uint8_t* grow = sl.gate + f * (uint64_t(nb) * ::ember::dev::QGeom<T>::tbytes);
            const uint8_t* urow = sl.up + f * (uint64_t(nb) * ::ember::dev::QGeom<T>::tbytes);
            const float* x0_ptr = nullptr;
            if constexpr (MAX_CNT == 1) {
                const int32_t slot0 = list[0];
                const uint32_t m0 =
                    (slot0 < int32_t(nslot)) ? (uint32_t(slot0) / k) : (uint32_t(slot0) - nslot);
                x0_ptr = x + uint64_t(m0) * H;
            }
            for (uint32_t cidx = l; cidx < nchunks; cidx += lanes) {
                const uint32_t b = (cpb == 1) ? cidx : (cidx / cpb);
                const uint32_t c = (cpb == 1) ? 0u : (cidx % cpb);
                const uint64_t k0 = uint64_t(cidx) * 32;
                float v[32];
                if constexpr (::ember::dev::IqLdsGrid<T>::kUseLds) {
                    ::ember::dev::decode_chunk_iq_lds<T, true>(
                        grow + uint64_t(b) * ::ember::dev::QGeom<T>::tbytes, c, v, s_iq_grid);
                } else {
                    ::ember::dev::decode_chunk<T, true>(
                        grow + uint64_t(b) * ::ember::dev::QGeom<T>::tbytes, c, v);
                }
                if constexpr (MAX_CNT == 1) {
                    accg[0] += ::ember::dev::dot32<kern::XKind::F32>(v, x0_ptr + k0);
                } else {
#pragma nounroll
                    for (uint32_t t = 0; t < cnt; ++t) {
                        accg[t] += ::ember::dev::dot32<kern::XKind::F32>(
                            v, x + uint64_t(s_m[t]) * H + k0);
                    }
                }
                if constexpr (::ember::dev::IqLdsGrid<T>::kUseLds) {
                    ::ember::dev::decode_chunk_iq_lds<T, true>(
                        urow + uint64_t(b) * ::ember::dev::QGeom<T>::tbytes, c, v, s_iq_grid);
                } else {
                    ::ember::dev::decode_chunk<T, true>(
                        urow + uint64_t(b) * ::ember::dev::QGeom<T>::tbytes, c, v);
                }
                if constexpr (MAX_CNT == 1) {
                    accu[0] += ::ember::dev::dot32<kern::XKind::F32>(v, x0_ptr + k0);
                } else {
#pragma nounroll
                    for (uint32_t t = 0; t < cnt; ++t) {
                        accu[t] += ::ember::dev::dot32<kern::XKind::F32>(
                            v, x + uint64_t(s_m[t]) * H + k0);
                    }
                }
            }
        }
    }

    ::ember::dev::row_reduce_all(accg, lanes, r, l, red_ptr);
    ::ember::dev::row_reduce_all(accu, lanes, r, l, red_ptr);

    if (active && l == 0) {
        const float sg =
            (eff_side_bk == 0 && sl.side_gate != nullptr) ? sl.side_gate[0] : 1.0f;
        const float su = (eff_side_bk == 0 && sl.side_up != nullptr) ? sl.side_up[0] : 1.0f;
#pragma unroll
        for (uint32_t t = 0; t < MAX_CNT; ++t) {
            if (t < cnt) {
                const int32_t slot = list[t];
                gu[uint64_t(slot) * F + f] =
                    ::ember::dev::silu_f32(accg[t] * sg) * (accu[t] * su);
            }
        }
    }
}

template <GgmlType T, int MAX_CNT, bool USE_PREQ>
__global__ void __launch_bounds__(kWG) k_moe_down(const MoESlot* __restrict__ slots,
                                                  const int32_t* __restrict__ u_ids,
                                                  const int32_t* __restrict__ u_off,
                                                  const int32_t* __restrict__ u_slots,
                                                  const float* __restrict__ gu,
                                                  const ::ember::dev::Q8_1_Lds* __restrict__ gu_q8,
                                                  const float* __restrict__ mult,
                                                  float* __restrict__ yslot,
                                                  uint64_t F, uint32_t H, uint32_t side_bk,
                                                  uint32_t u_base, uint32_t lanes,
                                                  uint32_t rows_per_wg, uint32_t nslot = 0u) {
    if (uint64_t(blockIdx.y) * rows_per_wg >= H) return;
    const uint32_t u = (u_base == 0u && nslot > 0u && gridDim.x == nslot + 1u)
                           ? ((blockIdx.x == 0u) ? nslot : (blockIdx.x - 1u))
                           : (u_base + blockIdx.x);
    const uint32_t eff_side_bk = (nslot > 0u && u >= nslot) ? 0u : side_bk;
    const uint32_t o0 = uint32_t(u_off[u]), o1 = uint32_t(u_off[u + 1]);
    if (o0 >= o1) return; // uniform across the WG
    const MoESlot sl = slots[u_ids[u]];
    if (sl.down == nullptr) return; // Phase 4: cold expert computed on CPU
    const uint32_t cnt = o1 - o0;
    const int32_t* list = u_slots + o0;

    const uint32_t l = threadIdx.x % lanes;
    const uint32_t r = threadIdx.x / lanes;
    const uint64_t h = uint64_t(blockIdx.y) * rows_per_wg + r;
    const bool active = h < H;

    float acc[MAX_CNT];
#pragma unroll
    for (uint32_t t = 0; t < MAX_CNT; ++t) acc[t] = 0.0f;

    float* red_ptr = nullptr;

    if constexpr ((T == GgmlType::Q8_0 || T == GgmlType::NVFP4) && USE_PREQ) {
        __shared__ float s_red[8 * MAX_CNT];
        red_ptr = s_red;
        if (active) {
            const uint32_t nb = uint32_t(F) / ::ember::dev::QGeom<T>::vals;
            const uint32_t b32_total = uint32_t(F / 32);
            const uint8_t* drow = sl.down + h * (uint64_t(nb) * ::ember::dev::QGeom<T>::tbytes);
            const ::ember::dev::Q8_1_Lds* gq_ptrs[MAX_CNT];
#pragma unroll
            for (uint32_t t = 0; t < MAX_CNT; ++t) {
                gq_ptrs[t] = (t < cnt) ? (gu_q8 + uint64_t(list[t]) * b32_total) : nullptr;
            }

            if constexpr (T == GgmlType::Q8_0) {
                for (uint32_t b = l; b < nb; b += lanes) {
                    const uint8_t* dblk = drow + uint64_t(b) * 34;
                    const float dw =
                        ::ember::dev::f16b_to_f32(::ember::dev::load_u16_a2<true>(dblk));
                    const uint4 q0 = ::ember::dev::load_u128_a2<true>(dblk + 2);
                    const uint4 q1 = ::ember::dev::load_u128_a2<true>(dblk + 18);
#pragma unroll
                    for (uint32_t t = 0; t < MAX_CNT; ++t) {
                        if (t < cnt) {
                            const ::ember::dev::Q8_1_Lds& xv = gq_ptrs[t][b];
                            int sumi = 0;
                            sumi = ::ember::dev::sudot4_ss(int(q0.x), xv.q[0], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q0.y), xv.q[1], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q0.z), xv.q[2], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q0.w), xv.q[3], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q1.x), xv.q[4], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q1.y), xv.q[5], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q1.z), xv.q[6], sumi);
                            sumi = ::ember::dev::sudot4_ss(int(q1.w), xv.q[7], sumi);
                            acc[t] += dw * xv.d * float(sumi);
                        }
                    }
                }
            } else {
                constexpr uint32_t lut0 = 0x03020100u, lut1 = 0x0C080604u,
                                   lut2 = 0xFDFEFF00u, lut3 = 0xF4F8FAFCu;
                for (uint32_t b = l; b < nb; b += lanes) {
                    const uint8_t* dblk = drow + uint64_t(b) * 36;
                    const uint32_t d4 = ::ember::dev::load_u32_a4<true>(dblk);
                    const uint4 qs0 = ::ember::dev::load_u128_a4<true>(dblk + 4);
                    const uint4 qs1 = ::ember::dev::load_u128_a4<true>(dblk + 20);
                    const uint32_t qwords[8] = {qs0.x, qs0.y, qs0.z, qs0.w,
                                                qs1.x, qs1.y, qs1.z, qs1.w};
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const float dw =
                            ::ember::dev::ue4m3_half_f32(uint8_t((d4 >> (8 * s)) & 0xFFu));
                        const int2 qA =
                            ::ember::dev::nib_lut16(qwords[2 * s + 0], lut0, lut1, lut2, lut3);
                        const int2 qB =
                            ::ember::dev::nib_lut16(qwords[2 * s + 1], lut0, lut1, lut2, lut3);
                        const uint32_t b32 = 2u * b + uint32_t(s >> 1);
                        const int xoff = (s & 1) * 4;
#pragma unroll
                        for (uint32_t t = 0; t < MAX_CNT; ++t) {
                            if (t < cnt) {
                                const ::ember::dev::Q8_1_Lds& xv = gq_ptrs[t][b32];
                                int sumi = 0;
                                sumi = ::ember::dev::sudot4_ss(qA.x, xv.q[xoff + 0], sumi);
                                sumi = ::ember::dev::sudot4_ss(qB.x, xv.q[xoff + 1], sumi);
                                sumi = ::ember::dev::sudot4_ss(qA.y, xv.q[xoff + 2], sumi);
                                sumi = ::ember::dev::sudot4_ss(qB.y, xv.q[xoff + 3], sumi);
                                acc[t] += dw * xv.d * float(sumi);
                            }
                        }
                    }
                }
            }
        }
    } else if constexpr (T == GgmlType::Q8_0 || T == GgmlType::NVFP4) {
        constexpr uint32_t K_TILE_32 = GemvTileCfg<MAX_CNT>::kTile32;
        union Smem {
            ::ember::dev::Q8_1_Lds q8[MAX_CNT][K_TILE_32];
            float red[8 * MAX_CNT];
        };
        __shared__ Smem smem;
        red_ptr = smem.red;

        const uint32_t nb = uint32_t(F) / ::ember::dev::QGeom<T>::vals;
        const uint8_t* drow =
            active ? (sl.down + h * (uint64_t(nb) * ::ember::dev::QGeom<T>::tbytes)) : nullptr;
        const uint32_t b32_total = uint32_t(F / 32);
        const uint32_t warp = threadIdx.x >> 5;
        const uint32_t lane = threadIdx.x & 31u;
        constexpr uint32_t nwarps = kWG >> 5;

        for (uint32_t k32_base = 0; k32_base < b32_total; k32_base += K_TILE_32) {
            const uint32_t rem = b32_total - k32_base;
            const uint32_t tile_b32 = (rem < K_TILE_32) ? rem : K_TILE_32;

            const uint32_t tasks = cnt * tile_b32;
            for (uint32_t tk = warp; tk < tasks; tk += nwarps) {
                const uint32_t t = (MAX_CNT == 1) ? 0u : (tk / tile_b32);
                const uint32_t bt = (MAX_CNT == 1) ? tk : (tk % tile_b32);
                const int32_t slot = list[t];
                const uint64_t k0 = uint64_t(k32_base + bt) * 32;
                ::ember::dev::quantize_x32_warp<XKind::F32>(gu + uint64_t(slot) * F, k0, lane,
                                                            smem.q8[t][bt]);
            }
            __syncthreads();

            if (active) {
                if constexpr (T == GgmlType::Q8_0) {
                    for (uint32_t bt = l; bt < tile_b32; bt += lanes) {
                        const uint32_t b = k32_base + bt;
                        const uint8_t* dblk = drow + uint64_t(b) * 34;
                        const float dw =
                            ::ember::dev::f16b_to_f32(::ember::dev::load_u16_a2<true>(dblk));
                        const uint4 q0 = ::ember::dev::load_u128_a2<true>(dblk + 2);
                        const uint4 q1 = ::ember::dev::load_u128_a2<true>(dblk + 18);
#pragma nounroll
                        for (uint32_t t = 0; t < MAX_CNT; ++t) {
                            if (t < cnt) {
                                const int32_t* xp = smem.q8[t][bt].q;
                                int sumi = 0;
                                sumi = ::ember::dev::sudot4_ss(int(q0.x), xp[0], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q0.y), xp[1], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q0.z), xp[2], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q0.w), xp[3], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q1.x), xp[4], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q1.y), xp[5], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q1.z), xp[6], sumi);
                                sumi = ::ember::dev::sudot4_ss(int(q1.w), xp[7], sumi);
                                acc[t] += dw * smem.q8[t][bt].d * float(sumi);
                            }
                        }
                    }
                } else {
                    constexpr uint32_t lut0 = 0x03020100u, lut1 = 0x0C080604u,
                                       lut2 = 0xFDFEFF00u, lut3 = 0xF4F8FAFCu;
                    const uint32_t b64_base = k32_base >> 1;
                    const uint32_t tile_b64 = tile_b32 >> 1;
                    for (uint32_t b_loc = l; b_loc < tile_b64; b_loc += lanes) {
                        const uint32_t b = b64_base + b_loc;
                        const uint8_t* dblk = drow + uint64_t(b) * 36;
                        const uint32_t d4 = ::ember::dev::load_u32_a4<true>(dblk);
                        const uint4 qs0 = ::ember::dev::load_u128_a4<true>(dblk + 4);
                        const uint4 qs1 = ::ember::dev::load_u128_a4<true>(dblk + 20);
                        const uint32_t qwords[8] = {qs0.x, qs0.y, qs0.z, qs0.w,
                                                    qs1.x, qs1.y, qs1.z, qs1.w};
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            const float dw =
                                ::ember::dev::ue4m3_half_f32(uint8_t((d4 >> (8 * s)) & 0xFFu));
                            const int2 qA = ::ember::dev::nib_lut16(qwords[2 * s + 0], lut0, lut1,
                                                                    lut2, lut3);
                            const int2 qB = ::ember::dev::nib_lut16(qwords[2 * s + 1], lut0, lut1,
                                                                    lut2, lut3);
                            const uint32_t bt32 = 2u * b_loc + uint32_t(s >> 1);
                            const int xoff = (s & 1) * 4;
#pragma nounroll
                            for (uint32_t t = 0; t < MAX_CNT; ++t) {
                                if (t < cnt) {
                                    const int32_t* xp = smem.q8[t][bt32].q + xoff;
                                    int sumi = 0;
                                    sumi = ::ember::dev::sudot4_ss(qA.x, xp[0], sumi);
                                    sumi = ::ember::dev::sudot4_ss(qB.x, xp[1], sumi);
                                    sumi = ::ember::dev::sudot4_ss(qA.y, xp[2], sumi);
                                    sumi = ::ember::dev::sudot4_ss(qB.y, xp[3], sumi);
                                    acc[t] += dw * smem.q8[t][bt32].d * float(sumi);
                                }
                            }
                        }
                    }
                }
            }
            if (k32_base + K_TILE_32 < b32_total) __syncthreads();
        }
    } else if constexpr (T == GgmlType::F32 || T == GgmlType::F16 || T == GgmlType::BF16 ||
                         T == GgmlType::F8_E4M3) {
        __shared__ float s_red[8 * MAX_CNT];
        red_ptr = s_red;
        if (active) {
            const uint32_t nb = uint32_t(F) / ::ember::dev::QGeom<T>::vals;
            const uint8_t* drow = sl.down + h * (uint64_t(nb) * ::ember::dev::QGeom<T>::tbytes);
            stream_fp_moe_row<T, MAX_CNT>(drow, sl.side_down, eff_side_bk, uint32_t(h), gu, list,
                                          cnt, 0u, 0u, false, F, l, lanes, acc);
        }
    } else {
        __shared__ float s_red[8 * MAX_CNT];
        __shared__ uint64_t s_iq_grid[::ember::dev::IqLdsGrid<T>::kU64Words];
        __shared__ int32_t s_slot[MAX_CNT];
        red_ptr = s_red;
        if constexpr (::ember::dev::IqLdsGrid<T>::kUseLds) {
            ::ember::dev::load_iq_lds_grid<T, kWG>(s_iq_grid, threadIdx.x);
        }
        if constexpr (MAX_CNT > 1) {
            if (threadIdx.x < cnt) s_slot[threadIdx.x] = list[threadIdx.x];
        }
        if constexpr (::ember::dev::IqLdsGrid<T>::kUseLds || MAX_CNT > 1) {
            __syncthreads();
        }
        if (active) {
            constexpr uint32_t cpb = ::ember::dev::QGeom<T>::cpb;
            const uint32_t nb = uint32_t(F) / ::ember::dev::QGeom<T>::vals;
            const uint32_t nchunks = uint32_t(F / 32);
            const uint8_t* drow = sl.down + h * (uint64_t(nb) * ::ember::dev::QGeom<T>::tbytes);
            const float* gu0_ptr = nullptr;
            if constexpr (MAX_CNT == 1) {
                gu0_ptr = gu + uint64_t(list[0]) * F;
            }
            for (uint32_t cidx = l; cidx < nchunks; cidx += lanes) {
                const uint32_t b = (cpb == 1) ? cidx : (cidx / cpb);
                const uint32_t c = (cpb == 1) ? 0u : (cidx % cpb);
                const uint64_t k0 = uint64_t(cidx) * 32;
                float v[32];
                if constexpr (::ember::dev::IqLdsGrid<T>::kUseLds) {
                    ::ember::dev::decode_chunk_iq_lds<T, true>(
                        drow + uint64_t(b) * ::ember::dev::QGeom<T>::tbytes, c, v, s_iq_grid);
                } else {
                    ::ember::dev::decode_chunk<T, true>(
                        drow + uint64_t(b) * ::ember::dev::QGeom<T>::tbytes, c, v);
                }
                if constexpr (MAX_CNT == 1) {
                    acc[0] += ::ember::dev::dot32<kern::XKind::F32>(v, gu0_ptr + k0);
                } else {
#pragma nounroll
                    for (uint32_t t = 0; t < cnt; ++t) {
                        acc[t] += ::ember::dev::dot32<kern::XKind::F32>(
                            v, gu + uint64_t(s_slot[t]) * F + k0);
                    }
                }
            }
        }
    }

    ::ember::dev::row_reduce_all(acc, lanes, r, l, red_ptr);

    if (active && l == 0) {
        const float sd = (eff_side_bk == 0 && sl.side_down != nullptr) ? sl.side_down[0] : 1.0f;
#pragma unroll
        for (uint32_t t = 0; t < MAX_CNT; ++t) {
            if (t < cnt) {
                const int32_t slot = list[t];
                yslot[uint64_t(slot) * H + h] = acc[t] * sd * mult[slot];
            }
        }
    }
}

template <GgmlType T> void moe_gate_up_t(rt::StreamHandle s, const MoESlot* slots,
                                         const int32_t* u_ids, const int32_t* u_off,
                                         const int32_t* u_slots, const float* x, float* gu,
                                         uint32_t k, uint32_t nslot, uint32_t F, uint64_t H,
                                         uint32_t side_bk, uint32_t u_base, uint32_t grid_x,
                                         uint32_t lanes, uint32_t rows_per_wg,
                                         uint32_t max_cnt = 16,
                                         const ::ember::dev::Q8_1_Lds* x_q8 = nullptr) {
    const uint32_t tiles =
        ::ember::dev::rdna4_wave_pad_x((F + rows_per_wg - 1) / rows_per_wg, grid_x, kWG);
    hipStream_t st = static_cast<hipStream_t>(s);
    if constexpr (T == GgmlType::Q8_0 || T == GgmlType::NVFP4) {
        if (x_q8 != nullptr) {
            if (max_cnt <= 1) {
                k_moe_gate_up<T, 1, true><<<dim3(grid_x, tiles), dim3(kWG), 0, st>>>(
                    slots, u_ids, u_off, u_slots, x, x_q8, gu, k, nslot, F, H, side_bk, u_base,
                    lanes, rows_per_wg);
            } else if (max_cnt <= 4) {
                k_moe_gate_up<T, 4, true><<<dim3(grid_x, tiles), dim3(kWG), 0, st>>>(
                    slots, u_ids, u_off, u_slots, x, x_q8, gu, k, nslot, F, H, side_bk, u_base,
                    lanes, rows_per_wg);
            } else {
                k_moe_gate_up<T, 16, true><<<dim3(grid_x, tiles), dim3(kWG), 0, st>>>(
                    slots, u_ids, u_off, u_slots, x, x_q8, gu, k, nslot, F, H, side_bk, u_base,
                    lanes, rows_per_wg);
            }
            check_hip_launch(__FILE__, __LINE__, "k_moe_gate_up_preq");
            return;
        }
    }
    if (max_cnt <= 1) {
        k_moe_gate_up<T, 1, false><<<dim3(grid_x, tiles), dim3(kWG), 0, st>>>(
            slots, u_ids, u_off, u_slots, x, nullptr, gu, k, nslot, F, H, side_bk, u_base, lanes,
            rows_per_wg);
    } else if (max_cnt <= 4) {
        k_moe_gate_up<T, 4, false><<<dim3(grid_x, tiles), dim3(kWG), 0, st>>>(
            slots, u_ids, u_off, u_slots, x, nullptr, gu, k, nslot, F, H, side_bk, u_base, lanes,
            rows_per_wg);
    } else {
        k_moe_gate_up<T, 16, false><<<dim3(grid_x, tiles), dim3(kWG), 0, st>>>(
            slots, u_ids, u_off, u_slots, x, nullptr, gu, k, nslot, F, H, side_bk, u_base, lanes,
            rows_per_wg);
    }
    check_hip_launch(__FILE__, __LINE__, "k_moe_gate_up");
}

template <GgmlType T> void moe_down_t(rt::StreamHandle s, const MoESlot* slots, const int32_t* u_ids,
                                      const int32_t* u_off, const int32_t* u_slots, const float* gu,
                                      const float* mult, float* yslot, uint64_t F,
                                      uint32_t H, uint32_t side_bk, uint32_t u_base,
                                      uint32_t grid_x, uint32_t lanes, uint32_t rows_per_wg,
                                      uint32_t max_cnt = 16,
                                      const ::ember::dev::Q8_1_Lds* gu_q8 = nullptr) {
    const uint32_t tiles =
        ::ember::dev::rdna4_wave_pad_x((H + rows_per_wg - 1) / rows_per_wg, grid_x, kWG);
    hipStream_t st = static_cast<hipStream_t>(s);
    if constexpr (T == GgmlType::Q8_0 || T == GgmlType::NVFP4) {
        if (gu_q8 != nullptr) {
            if (max_cnt <= 1) {
                k_moe_down<T, 1, true><<<dim3(grid_x, tiles), dim3(kWG), 0, st>>>(
                    slots, u_ids, u_off, u_slots, gu, gu_q8, mult, yslot, F, H, side_bk, u_base,
                    lanes, rows_per_wg);
            } else if (max_cnt <= 4) {
                k_moe_down<T, 4, true><<<dim3(grid_x, tiles), dim3(kWG), 0, st>>>(
                    slots, u_ids, u_off, u_slots, gu, gu_q8, mult, yslot, F, H, side_bk, u_base,
                    lanes, rows_per_wg);
            } else {
                k_moe_down<T, 16, true><<<dim3(grid_x, tiles), dim3(kWG), 0, st>>>(
                    slots, u_ids, u_off, u_slots, gu, gu_q8, mult, yslot, F, H, side_bk, u_base,
                    lanes, rows_per_wg);
            }
            check_hip_launch(__FILE__, __LINE__, "k_moe_down_preq");
            return;
        }
    }
    if (max_cnt <= 1) {
        k_moe_down<T, 1, false><<<dim3(grid_x, tiles), dim3(kWG), 0, st>>>(
            slots, u_ids, u_off, u_slots, gu, nullptr, mult, yslot, F, H, side_bk, u_base, lanes,
            rows_per_wg);
    } else if (max_cnt <= 4) {
        k_moe_down<T, 4, false><<<dim3(grid_x, tiles), dim3(kWG), 0, st>>>(
            slots, u_ids, u_off, u_slots, gu, nullptr, mult, yslot, F, H, side_bk, u_base, lanes,
            rows_per_wg);
    } else {
        k_moe_down<T, 16, false><<<dim3(grid_x, tiles), dim3(kWG), 0, st>>>(
            slots, u_ids, u_off, u_slots, gu, nullptr, mult, yslot, F, H, side_bk, u_base, lanes,
            rows_per_wg);
    }
    check_hip_launch(__FILE__, __LINE__, "k_moe_down");
}

// ---------------------------------------------------------------------------
// Fused MoE decode kernels (Phase 3b-2c):
//   Launch 2: k_moe_gate_up_q8_fused<T_EXP, T_SHR, MAX_CNT>
//             (routed + shared gate_up + SiLU*up + inline Q8_1 quantization)
//   Launch 3: k_moe_down_reduce_fused<T_EXP, T_SHR>
//             (routed + shared down + ascending-expert-ID weighted reduce)
// Fixed lane geometry independent of M => bit-exact M=1 == M=4 multislot parity.
// ---------------------------------------------------------------------------

template <GgmlType T, uint32_t MAX_CNT>
__device__ __forceinline__ void moe_gu_dot_8lanes(const MoESlot& sl,
                                                  const ::ember::dev::Q8_1_Lds* __restrict__ x_q8,
                                                  const uint32_t* __restrict__ s_m, uint32_t tc,
                                                  uint32_t b32_total, uint64_t f, uint64_t H,
                                                  uint32_t l, float (&accg)[MAX_CNT],
                                                  float (&accu)[MAX_CNT]) {
    static_assert(T == GgmlType::Q8_0 || T == GgmlType::NVFP4, "Q8_0/NVFP4 only");
    const uint32_t nb = uint32_t(H) / ::ember::dev::QGeom<T>::vals;
    const uint8_t* grow = sl.gate + f * (uint64_t(nb) * ::ember::dev::QGeom<T>::tbytes);
    const uint8_t* urow = sl.up + f * (uint64_t(nb) * ::ember::dev::QGeom<T>::tbytes);

    if constexpr (T == GgmlType::Q8_0) {
#pragma unroll 1
        for (uint32_t b = l; b < nb; b += 8u) {
            if constexpr (MAX_CNT == 1u) {
                const ::ember::dev::Q8_1_Lds xv = x_q8[b];
                const uint8_t* gblk = grow + uint64_t(b) * 34;
                const uint8_t* ublk = urow + uint64_t(b) * 34;
                const uint16_t gd = ::ember::dev::load_u16_a2<true>(gblk);
                const uint4 gq0 = ::ember::dev::load_u128_a2<true>(gblk + 2);
                const uint4 gq1 = ::ember::dev::load_u128_a2<true>(gblk + 18);
                const uint16_t ud = ::ember::dev::load_u16_a2<true>(ublk);
                const uint4 uq0 = ::ember::dev::load_u128_a2<true>(ublk + 2);
                const uint4 uq1 = ::ember::dev::load_u128_a2<true>(ublk + 18);
                {
                    int sumi = 0;
                    sumi = ::ember::dev::sudot4_ss(int(gq0.x), xv.q[0], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(gq0.y), xv.q[1], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(gq0.z), xv.q[2], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(gq0.w), xv.q[3], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(gq1.x), xv.q[4], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(gq1.y), xv.q[5], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(gq1.z), xv.q[6], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(gq1.w), xv.q[7], sumi);
                    accg[0] = fmaf(__fmul_rn(::ember::dev::f16b_to_f32(gd), xv.d), float(sumi),
                                   accg[0]);
                }
                {
                    int sumi = 0;
                    sumi = ::ember::dev::sudot4_ss(int(uq0.x), xv.q[0], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(uq0.y), xv.q[1], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(uq0.z), xv.q[2], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(uq0.w), xv.q[3], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(uq1.x), xv.q[4], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(uq1.y), xv.q[5], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(uq1.z), xv.q[6], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(uq1.w), xv.q[7], sumi);
                    accu[0] = fmaf(__fmul_rn(::ember::dev::f16b_to_f32(ud), xv.d), float(sumi),
                                   accu[0]);
                }
            } else {
                const uint8_t* gblk = grow + uint64_t(b) * 34;
                const uint8_t* ublk = urow + uint64_t(b) * 34;
                const float gdw = ::ember::dev::f16b_to_f32(::ember::dev::load_u16_a2<true>(gblk));
                const uint4 gq0 = ::ember::dev::load_u128_a2<true>(gblk + 2);
                const uint4 gq1 = ::ember::dev::load_u128_a2<true>(gblk + 18);
                const float udw = ::ember::dev::f16b_to_f32(::ember::dev::load_u16_a2<true>(ublk));
                const uint4 uq0 = ::ember::dev::load_u128_a2<true>(ublk + 2);
                const uint4 uq1 = ::ember::dev::load_u128_a2<true>(ublk + 18);
#pragma unroll
                for (uint32_t ti = 0; ti < MAX_CNT; ++ti) {
                    if (ti >= tc) break;
                    const ::ember::dev::Q8_1_Lds xv = x_q8[uint64_t(s_m[ti]) * b32_total + b];
                    int sumg = 0;
                    sumg = ::ember::dev::sudot4_ss(int(gq0.x), xv.q[0], sumg);
                    sumg = ::ember::dev::sudot4_ss(int(gq0.y), xv.q[1], sumg);
                    sumg = ::ember::dev::sudot4_ss(int(gq0.z), xv.q[2], sumg);
                    sumg = ::ember::dev::sudot4_ss(int(gq0.w), xv.q[3], sumg);
                    sumg = ::ember::dev::sudot4_ss(int(gq1.x), xv.q[4], sumg);
                    sumg = ::ember::dev::sudot4_ss(int(gq1.y), xv.q[5], sumg);
                    sumg = ::ember::dev::sudot4_ss(int(gq1.z), xv.q[6], sumg);
                    sumg = ::ember::dev::sudot4_ss(int(gq1.w), xv.q[7], sumg);
                    accg[ti] = fmaf(__fmul_rn(gdw, xv.d), float(sumg), accg[ti]);
                    int sumu = 0;
                    sumu = ::ember::dev::sudot4_ss(int(uq0.x), xv.q[0], sumu);
                    sumu = ::ember::dev::sudot4_ss(int(uq0.y), xv.q[1], sumu);
                    sumu = ::ember::dev::sudot4_ss(int(uq0.z), xv.q[2], sumu);
                    sumu = ::ember::dev::sudot4_ss(int(uq0.w), xv.q[3], sumu);
                    sumu = ::ember::dev::sudot4_ss(int(uq1.x), xv.q[4], sumu);
                    sumu = ::ember::dev::sudot4_ss(int(uq1.y), xv.q[5], sumu);
                    sumu = ::ember::dev::sudot4_ss(int(uq1.z), xv.q[6], sumu);
                    sumu = ::ember::dev::sudot4_ss(int(uq1.w), xv.q[7], sumu);
                    accu[ti] = fmaf(__fmul_rn(udw, xv.d), float(sumu), accu[ti]);
                }
            }
        }
    } else {
        constexpr uint32_t lut0 = 0x03020100u, lut1 = 0x0C080604u,
                           lut2 = 0xFDFEFF00u, lut3 = 0xF4F8FAFCu;
#pragma unroll 1
        for (uint32_t b = l; b < nb; b += 8u) {
            if constexpr (MAX_CNT == 1u) {
                const uint8_t* gblk = grow + uint64_t(b) * 36;
                const uint8_t* ublk = urow + uint64_t(b) * 36;
                const uint32_t gd4 = ::ember::dev::load_u32_a4<true>(gblk);
                const uint32_t ud4 = ::ember::dev::load_u32_a4<true>(ublk);
                {
                    const ::ember::dev::Q8_1_Lds xv = x_q8[2u * b];
                    {
                        const uint4 gqs = ::ember::dev::load_u128_a4<true>(gblk + 4);
                        {
                            const float dw = ::ember::dev::ue4m3_half_f32(uint8_t(gd4 & 0xFFu));
                            const int2 qA = ::ember::dev::nib_lut16(gqs.x, lut0, lut1, lut2, lut3);
                            const int2 qB = ::ember::dev::nib_lut16(gqs.y, lut0, lut1, lut2, lut3);
                            int sumi = 0;
                            sumi = ::ember::dev::sudot4_ss(qA.x, xv.q[0], sumi);
                            sumi = ::ember::dev::sudot4_ss(qB.x, xv.q[1], sumi);
                            sumi = ::ember::dev::sudot4_ss(qA.y, xv.q[2], sumi);
                            sumi = ::ember::dev::sudot4_ss(qB.y, xv.q[3], sumi);
                            accg[0] = fmaf(__fmul_rn(dw, xv.d), float(sumi), accg[0]);
                        }
                        {
                            const float dw = ::ember::dev::ue4m3_half_f32(uint8_t((gd4 >> 8) & 0xFFu));
                            const int2 qA = ::ember::dev::nib_lut16(gqs.z, lut0, lut1, lut2, lut3);
                            const int2 qB = ::ember::dev::nib_lut16(gqs.w, lut0, lut1, lut2, lut3);
                            int sumi = 0;
                            sumi = ::ember::dev::sudot4_ss(qA.x, xv.q[4], sumi);
                            sumi = ::ember::dev::sudot4_ss(qB.x, xv.q[5], sumi);
                            sumi = ::ember::dev::sudot4_ss(qA.y, xv.q[6], sumi);
                            sumi = ::ember::dev::sudot4_ss(qB.y, xv.q[7], sumi);
                            accg[0] = fmaf(__fmul_rn(dw, xv.d), float(sumi), accg[0]);
                        }
                    }
#ifdef __HIP_DEVICE_COMPILE__
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    {
                        const uint4 uqs = ::ember::dev::load_u128_a4<true>(ublk + 4);
                        {
                            const float dw = ::ember::dev::ue4m3_half_f32(uint8_t(ud4 & 0xFFu));
                            const int2 qA = ::ember::dev::nib_lut16(uqs.x, lut0, lut1, lut2, lut3);
                            const int2 qB = ::ember::dev::nib_lut16(uqs.y, lut0, lut1, lut2, lut3);
                            int sumi = 0;
                            sumi = ::ember::dev::sudot4_ss(qA.x, xv.q[0], sumi);
                            sumi = ::ember::dev::sudot4_ss(qB.x, xv.q[1], sumi);
                            sumi = ::ember::dev::sudot4_ss(qA.y, xv.q[2], sumi);
                            sumi = ::ember::dev::sudot4_ss(qB.y, xv.q[3], sumi);
                            accu[0] = fmaf(__fmul_rn(dw, xv.d), float(sumi), accu[0]);
                        }
                        {
                            const float dw = ::ember::dev::ue4m3_half_f32(uint8_t((ud4 >> 8) & 0xFFu));
                            const int2 qA = ::ember::dev::nib_lut16(uqs.z, lut0, lut1, lut2, lut3);
                            const int2 qB = ::ember::dev::nib_lut16(uqs.w, lut0, lut1, lut2, lut3);
                            int sumi = 0;
                            sumi = ::ember::dev::sudot4_ss(qA.x, xv.q[4], sumi);
                            sumi = ::ember::dev::sudot4_ss(qB.x, xv.q[5], sumi);
                            sumi = ::ember::dev::sudot4_ss(qA.y, xv.q[6], sumi);
                            sumi = ::ember::dev::sudot4_ss(qB.y, xv.q[7], sumi);
                            accu[0] = fmaf(__fmul_rn(dw, xv.d), float(sumi), accu[0]);
                        }
                    }
                }
#ifdef __HIP_DEVICE_COMPILE__
                __builtin_amdgcn_sched_barrier(0);
#endif
                {
                    const ::ember::dev::Q8_1_Lds xv = x_q8[2u * b + 1u];
                    {
                        const uint4 gqs = ::ember::dev::load_u128_a4<true>(gblk + 20);
                        {
                            const float dw = ::ember::dev::ue4m3_half_f32(uint8_t((gd4 >> 16) & 0xFFu));
                            const int2 qA = ::ember::dev::nib_lut16(gqs.x, lut0, lut1, lut2, lut3);
                            const int2 qB = ::ember::dev::nib_lut16(gqs.y, lut0, lut1, lut2, lut3);
                            int sumi = 0;
                            sumi = ::ember::dev::sudot4_ss(qA.x, xv.q[0], sumi);
                            sumi = ::ember::dev::sudot4_ss(qB.x, xv.q[1], sumi);
                            sumi = ::ember::dev::sudot4_ss(qA.y, xv.q[2], sumi);
                            sumi = ::ember::dev::sudot4_ss(qB.y, xv.q[3], sumi);
                            accg[0] = fmaf(__fmul_rn(dw, xv.d), float(sumi), accg[0]);
                        }
                        {
                            const float dw = ::ember::dev::ue4m3_half_f32(uint8_t(gd4 >> 24));
                            const int2 qA = ::ember::dev::nib_lut16(gqs.z, lut0, lut1, lut2, lut3);
                            const int2 qB = ::ember::dev::nib_lut16(gqs.w, lut0, lut1, lut2, lut3);
                            int sumi = 0;
                            sumi = ::ember::dev::sudot4_ss(qA.x, xv.q[4], sumi);
                            sumi = ::ember::dev::sudot4_ss(qB.x, xv.q[5], sumi);
                            sumi = ::ember::dev::sudot4_ss(qA.y, xv.q[6], sumi);
                            sumi = ::ember::dev::sudot4_ss(qB.y, xv.q[7], sumi);
                            accg[0] = fmaf(__fmul_rn(dw, xv.d), float(sumi), accg[0]);
                        }
                    }
#ifdef __HIP_DEVICE_COMPILE__
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    {
                        const uint4 uqs = ::ember::dev::load_u128_a4<true>(ublk + 20);
                        {
                            const float dw = ::ember::dev::ue4m3_half_f32(uint8_t((ud4 >> 16) & 0xFFu));
                            const int2 qA = ::ember::dev::nib_lut16(uqs.x, lut0, lut1, lut2, lut3);
                            const int2 qB = ::ember::dev::nib_lut16(uqs.y, lut0, lut1, lut2, lut3);
                            int sumi = 0;
                            sumi = ::ember::dev::sudot4_ss(qA.x, xv.q[0], sumi);
                            sumi = ::ember::dev::sudot4_ss(qB.x, xv.q[1], sumi);
                            sumi = ::ember::dev::sudot4_ss(qA.y, xv.q[2], sumi);
                            sumi = ::ember::dev::sudot4_ss(qB.y, xv.q[3], sumi);
                            accu[0] = fmaf(__fmul_rn(dw, xv.d), float(sumi), accu[0]);
                        }
                        {
                            const float dw = ::ember::dev::ue4m3_half_f32(uint8_t(ud4 >> 24));
                            const int2 qA = ::ember::dev::nib_lut16(uqs.z, lut0, lut1, lut2, lut3);
                            const int2 qB = ::ember::dev::nib_lut16(uqs.w, lut0, lut1, lut2, lut3);
                            int sumi = 0;
                            sumi = ::ember::dev::sudot4_ss(qA.x, xv.q[4], sumi);
                            sumi = ::ember::dev::sudot4_ss(qB.x, xv.q[5], sumi);
                            sumi = ::ember::dev::sudot4_ss(qA.y, xv.q[6], sumi);
                            sumi = ::ember::dev::sudot4_ss(qB.y, xv.q[7], sumi);
                            accu[0] = fmaf(__fmul_rn(dw, xv.d), float(sumi), accu[0]);
                        }
                    }
                }
#ifdef __HIP_DEVICE_COMPILE__
                __builtin_amdgcn_sched_barrier(0);
#endif
            } else {
                const uint8_t* gblk = grow + uint64_t(b) * 36;
                const uint8_t* ublk = urow + uint64_t(b) * 36;
                const uint32_t gd4 = ::ember::dev::load_u32_a4<true>(gblk);
                const uint32_t ud4 = ::ember::dev::load_u32_a4<true>(ublk);
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint4 gqs = ::ember::dev::load_u128_a4<true>(gblk + 4u + 16u * half);
                    const uint4 uqs = ::ember::dev::load_u128_a4<true>(ublk + 4u + 16u * half);
                    const uint32_t gw[4] = {gqs.x, gqs.y, gqs.z, gqs.w};
                    const uint32_t uw[4] = {uqs.x, uqs.y, uqs.z, uqs.w};
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int s = half * 2 + sub;
                        const float gdw =
                            ::ember::dev::ue4m3_half_f32(uint8_t((gd4 >> (8 * s)) & 0xFFu));
                        const float udw =
                            ::ember::dev::ue4m3_half_f32(uint8_t((ud4 >> (8 * s)) & 0xFFu));
                        const int2 gA =
                            ::ember::dev::nib_lut16(gw[2 * sub + 0], lut0, lut1, lut2, lut3);
                        const int2 gB =
                            ::ember::dev::nib_lut16(gw[2 * sub + 1], lut0, lut1, lut2, lut3);
                        const int2 uA =
                            ::ember::dev::nib_lut16(uw[2 * sub + 0], lut0, lut1, lut2, lut3);
                        const int2 uB =
                            ::ember::dev::nib_lut16(uw[2 * sub + 1], lut0, lut1, lut2, lut3);
                        const uint32_t b32 = 2u * b + uint32_t(half);
                        const int xoff = sub * 4;
#pragma unroll
                        for (uint32_t ti = 0; ti < MAX_CNT; ++ti) {
                            if (ti >= tc) break;
                            const ::ember::dev::Q8_1_Lds& xv =
                                x_q8[uint64_t(s_m[ti]) * b32_total + b32];
                            const int32_t x0 = xv.q[xoff + 0];
                            const int32_t x1 = xv.q[xoff + 1];
                            const int32_t x2 = xv.q[xoff + 2];
                            const int32_t x3 = xv.q[xoff + 3];
                            const float xd = xv.d;
                            int sumg = 0;
                            sumg = ::ember::dev::sudot4_ss(gA.x, x0, sumg);
                            sumg = ::ember::dev::sudot4_ss(gB.x, x1, sumg);
                            sumg = ::ember::dev::sudot4_ss(gA.y, x2, sumg);
                            sumg = ::ember::dev::sudot4_ss(gB.y, x3, sumg);
                            accg[ti] = fmaf(__fmul_rn(gdw, xd), float(sumg), accg[ti]);
                            int sumu = 0;
                            sumu = ::ember::dev::sudot4_ss(uA.x, x0, sumu);
                            sumu = ::ember::dev::sudot4_ss(uB.x, x1, sumu);
                            sumu = ::ember::dev::sudot4_ss(uA.y, x2, sumu);
                            sumu = ::ember::dev::sudot4_ss(uB.y, x3, sumu);
                            accu[ti] = fmaf(__fmul_rn(udw, xd), float(sumu), accu[ti]);
                        }
#ifdef __HIP_DEVICE_COMPILE__
                        __builtin_amdgcn_sched_barrier(0);
#endif
                    }
                }
            }
        }
    }
}

template <GgmlType T_EXP, GgmlType T_SHR, uint32_t MAX_CNT>
__global__ void __launch_bounds__(kWG, MAX_CNT == 1u ? 4 : 2)
k_moe_gate_up_q8_fused(const MoESlot* __restrict__ slots,
                       const int32_t* __restrict__ u_ids,
                       const int32_t* __restrict__ u_off,
                       const int32_t* __restrict__ u_slots,
                       const ::ember::dev::Q8_1_Lds* __restrict__ x_q8,
                       ::ember::dev::Q8_1_Lds* __restrict__ gu_q8,
                       uint32_t k, uint32_t nslot, uint32_t F, uint64_t H) {
    static_assert((T_EXP == GgmlType::Q8_0 || T_EXP == GgmlType::NVFP4) &&
                      (T_SHR == GgmlType::Q8_0 || T_SHR == GgmlType::NVFP4),
                  "fused MoE gate_up supports Q8_0 / NVFP4");
    if (blockIdx.x >= (F >> 5)) return;
    // Dispatch shared expert FIRST (blockIdx.y == 0 -> u = nslot) across all f_tiles
    // so heavier Q8_0 shared WGs overlap with routed NVFP4 WGs instead of tailing at end.
    const uint32_t u = (blockIdx.y == 0u) ? nslot : (blockIdx.y - 1u);
    const uint32_t o0 = uint32_t(u_off[u]);
    const uint32_t o1 = uint32_t(u_off[u + 1]);
    if (o0 >= o1) return; // uniform across WG

    const MoESlot sl = slots[u_ids[u]];
    if (sl.gate == nullptr) return; // Phase 4: cold expert computed on CPU
    const bool is_routed = (u < nslot);

    const uint32_t tid = threadIdx.x;
    const uint32_t l = tid & 7u;
    const uint32_t r = tid >> 3; // 0..31
    const uint32_t f_tile = blockIdx.x;
    const uint32_t n_ftiles = F >> 5;
    const uint64_t f = uint64_t(f_tile) * 32u + r;
    const uint32_t b32_total = uint32_t(H >> 5);
    const float sg = (sl.side_gate != nullptr) ? ::ember::dev::load_f32_nt_or_global(sl.side_gate) : 1.0f;
    const float su = (sl.side_up != nullptr) ? ::ember::dev::load_f32_nt_or_global(sl.side_up) : 1.0f;

    if constexpr (MAX_CNT == 1u) {
        // Dedicated single-token fast path (M == 1 -> cnt == 1, m == 0):
        // no outer loop, no m_local array -> <= 120 VGPRs -> 2 WGs/CU on gfx1100.
        __shared__ float gu_lds[32];
        const int32_t slot_local = u_slots[o0];
        float accg[1] = {0.0f};
        float accu[1] = {0.0f};
        if constexpr (T_EXP == T_SHR) {
            moe_gu_dot_8lanes<T_EXP, 1u>(sl, x_q8, nullptr, 1u, b32_total, f, H, l, accg, accu);
        } else {
            if (is_routed) {
                moe_gu_dot_8lanes<T_EXP, 1u>(sl, x_q8, nullptr, 1u, b32_total, f, H, l, accg, accu);
            } else {
                moe_gu_dot_8lanes<T_SHR, 1u>(sl, x_q8, nullptr, 1u, b32_total, f, H, l, accg, accu);
            }
        }
        accg[0] += __shfl_xor(accg[0], 4, 32);
        accg[0] += __shfl_xor(accg[0], 2, 32);
        accg[0] += __shfl_xor(accg[0], 1, 32);
        accu[0] += __shfl_xor(accu[0], 4, 32);
        accu[0] += __shfl_xor(accu[0], 2, 32);
        accu[0] += __shfl_xor(accu[0], 1, 32);
        if (l == 0u) {
            gu_lds[r] = ::ember::dev::silu_f32(accg[0] * sg) * (accu[0] * su);
        }
        __syncthreads();
        if (tid < 8u) {
            ::ember::dev::quantize_x32_q8lane<XKind::F32>(
                gu_lds, 0, tid, gu_q8[uint64_t(slot_local) * n_ftiles + f_tile]);
        }
        return;
    }

    const uint32_t cnt = o1 - o0;
    const int32_t* list = u_slots + o0;
    __shared__ float gu_lds[MAX_CNT][32];
    __shared__ int32_t s_slot[MAX_CNT];
    __shared__ uint32_t s_m[MAX_CNT];

    // Fast path for the 70-90% of routed experts selected by only 1 token in the batch:
    // avoids s_m[] LDS indirection and multi-token loop overhead (100% uniform across WG).
    if (cnt == 1u) {
        const int32_t sl_idx = list[0];
        const uint32_t m0 =
            (sl_idx < int32_t(nslot)) ? (uint32_t(sl_idx) / k) : (uint32_t(sl_idx) - nslot);
        const ::ember::dev::Q8_1_Lds* xm = x_q8 + uint64_t(m0) * b32_total;
        float accg[1] = {0.0f};
        float accu[1] = {0.0f};
        if constexpr (T_EXP == T_SHR) {
            moe_gu_dot_8lanes<T_EXP, 1u>(sl, xm, nullptr, 1u, b32_total, f, H, l, accg, accu);
        } else {
            if (is_routed) {
                moe_gu_dot_8lanes<T_EXP, 1u>(sl, xm, nullptr, 1u, b32_total, f, H, l, accg, accu);
            } else {
                moe_gu_dot_8lanes<T_SHR, 1u>(sl, xm, nullptr, 1u, b32_total, f, H, l, accg, accu);
            }
        }
        accg[0] += __shfl_xor(accg[0], 4, 32);
        accg[0] += __shfl_xor(accg[0], 2, 32);
        accg[0] += __shfl_xor(accg[0], 1, 32);
        accu[0] += __shfl_xor(accu[0], 4, 32);
        accu[0] += __shfl_xor(accu[0], 2, 32);
        accu[0] += __shfl_xor(accu[0], 1, 32);
        if (l == 0u) {
            gu_lds[0][r] = ::ember::dev::silu_f32(accg[0] * sg) * (accu[0] * su);
        }
        __syncthreads();
        if (tid < 8u) {
            ::ember::dev::quantize_x32_q8lane<XKind::F32>(
                gu_lds[0], 0, tid, gu_q8[uint64_t(sl_idx) * n_ftiles + f_tile]);
        }
        return;
    }

    for (uint32_t t0 = 0; t0 < cnt; t0 += MAX_CNT) {
        const uint32_t tc = (cnt - t0 < MAX_CNT) ? (cnt - t0) : MAX_CNT;
        if (tid < tc) {
            const int32_t sl_idx = list[t0 + tid];
            s_slot[tid] = sl_idx;
            s_m[tid] = (sl_idx < int32_t(nslot)) ? (uint32_t(sl_idx) / k)
                                                 : (uint32_t(sl_idx) - nslot);
        }
        __syncthreads();

        float accg[MAX_CNT];
        float accu[MAX_CNT];
#pragma unroll
        for (uint32_t ti = 0; ti < MAX_CNT; ++ti) {
            accg[ti] = 0.0f;
            accu[ti] = 0.0f;
        }

        if constexpr (T_EXP == T_SHR) {
            moe_gu_dot_8lanes<T_EXP, MAX_CNT>(sl, x_q8, s_m, tc, b32_total, f, H, l, accg, accu);
        } else {
            if (is_routed) {
                moe_gu_dot_8lanes<T_EXP, MAX_CNT>(sl, x_q8, s_m, tc, b32_total, f, H, l, accg,
                                                  accu);
            } else {
                moe_gu_dot_8lanes<T_SHR, MAX_CNT>(sl, x_q8, s_m, tc, b32_total, f, H, l, accg,
                                                  accu);
            }
        }

#pragma unroll
        for (uint32_t ti = 0; ti < MAX_CNT; ++ti) {
            accg[ti] += __shfl_xor(accg[ti], 4, 32);
            accg[ti] += __shfl_xor(accg[ti], 2, 32);
            accg[ti] += __shfl_xor(accg[ti], 1, 32);
            accu[ti] += __shfl_xor(accu[ti], 4, 32);
            accu[ti] += __shfl_xor(accu[ti], 2, 32);
            accu[ti] += __shfl_xor(accu[ti], 1, 32);
        }

        if (l == 0u) {
#pragma unroll
            for (uint32_t ti = 0; ti < MAX_CNT; ++ti) {
                if (ti < tc) {
                    gu_lds[ti][r] = ::ember::dev::silu_f32(accg[ti] * sg) * (accu[ti] * su);
                }
            }
        }
        __syncthreads();

        const uint32_t qblk = tid >> 3;
        const uint32_t sub_lane = tid & 7u;
        if (qblk < tc) {
            const int32_t sl_idx = s_slot[qblk];
            ::ember::dev::quantize_x32_q8lane<XKind::F32>(
                gu_lds[qblk], 0, sub_lane, gu_q8[uint64_t(sl_idx) * n_ftiles + f_tile]);
        }
        if (t0 + MAX_CNT < cnt) __syncthreads();
    }
}

template <GgmlType T>
__device__ __forceinline__ float moe_down_dot_16lanes(const uint8_t* __restrict__ drow,
                                                      const ::ember::dev::Q8_1_Lds* __restrict__ gq,
                                                      uint32_t n_ftiles, uint32_t l) {
    static_assert(T == GgmlType::Q8_0 || T == GgmlType::NVFP4, "Q8_0/NVFP4 only");
    float acc = 0.0f;
    if constexpr (T == GgmlType::Q8_0) {
        for (uint32_t b = l; b < n_ftiles; b += 16u) {
            const uint8_t* dblk = drow + uint64_t(b) * 34;
            const float dw = ::ember::dev::f16b_to_f32(::ember::dev::load_u16_a2<true>(dblk));
            const uint4 q0 = ::ember::dev::load_u128_a2<true>(dblk + 2);
            const uint4 q1 = ::ember::dev::load_u128_a2<true>(dblk + 18);
            const ::ember::dev::Q8_1_Lds& xv = gq[b];
            int sumi = 0;
            sumi = ::ember::dev::sudot4_ss(int(q0.x), xv.q[0], sumi);
            sumi = ::ember::dev::sudot4_ss(int(q0.y), xv.q[1], sumi);
            sumi = ::ember::dev::sudot4_ss(int(q0.z), xv.q[2], sumi);
            sumi = ::ember::dev::sudot4_ss(int(q0.w), xv.q[3], sumi);
            sumi = ::ember::dev::sudot4_ss(int(q1.x), xv.q[4], sumi);
            sumi = ::ember::dev::sudot4_ss(int(q1.y), xv.q[5], sumi);
            sumi = ::ember::dev::sudot4_ss(int(q1.z), xv.q[6], sumi);
            sumi = ::ember::dev::sudot4_ss(int(q1.w), xv.q[7], sumi);
            acc = fmaf(__fmul_rn(dw, xv.d), float(sumi), acc);
        }
    } else {
        constexpr uint32_t lut0 = 0x03020100u, lut1 = 0x0C080604u,
                           lut2 = 0xFDFEFF00u, lut3 = 0xF4F8FAFCu;
        for (uint32_t b32 = l; b32 < n_ftiles; b32 += 16u) {
            const uint32_t b64 = b32 >> 1;
            const uint32_t half = b32 & 1u;
            const uint8_t* dblk = drow + uint64_t(b64) * 36;
            const uint16_t d2 = ::ember::dev::load_u16_a2<true>(dblk + 2u * half);
            const uint4 qs = ::ember::dev::load_u128_a4<true>(dblk + 4u + 16u * half);
            const ::ember::dev::Q8_1_Lds& xv = gq[b32];
            {
                const float dw0 = ::ember::dev::ue4m3_half_f32(uint8_t(d2 & 0xFFu));
                const int2 qA = ::ember::dev::nib_lut16(qs.x, lut0, lut1, lut2, lut3);
                const int2 qB = ::ember::dev::nib_lut16(qs.y, lut0, lut1, lut2, lut3);
                int sumi = 0;
                sumi = ::ember::dev::sudot4_ss(qA.x, xv.q[0], sumi);
                sumi = ::ember::dev::sudot4_ss(qB.x, xv.q[1], sumi);
                sumi = ::ember::dev::sudot4_ss(qA.y, xv.q[2], sumi);
                sumi = ::ember::dev::sudot4_ss(qB.y, xv.q[3], sumi);
                acc = fmaf(__fmul_rn(dw0, xv.d), float(sumi), acc);
            }
            {
                const float dw1 = ::ember::dev::ue4m3_half_f32(uint8_t(d2 >> 8));
                const int2 qA = ::ember::dev::nib_lut16(qs.z, lut0, lut1, lut2, lut3);
                const int2 qB = ::ember::dev::nib_lut16(qs.w, lut0, lut1, lut2, lut3);
                int sumi = 0;
                sumi = ::ember::dev::sudot4_ss(qA.x, xv.q[4], sumi);
                sumi = ::ember::dev::sudot4_ss(qB.x, xv.q[5], sumi);
                sumi = ::ember::dev::sudot4_ss(qA.y, xv.q[6], sumi);
                sumi = ::ember::dev::sudot4_ss(qB.y, xv.q[7], sumi);
                acc = fmaf(__fmul_rn(dw1, xv.d), float(sumi), acc);
            }
        }
    }
    return acc;
}

template <GgmlType T_EXP, GgmlType T_SHR>
__global__ void __launch_bounds__(kWG)
k_moe_down_reduce_fused(const MoESlot* __restrict__ slots,
                        const int32_t* __restrict__ ids,
                        const int32_t* __restrict__ m_order,
                        const ::ember::dev::Q8_1_Lds* __restrict__ gu_q8,
                        const float* __restrict__ mult,
                        float* __restrict__ y,
                        uint32_t M, uint32_t E, uint32_t k, uint64_t F, uint32_t H) {
    static_assert((T_EXP == GgmlType::Q8_0 || T_EXP == GgmlType::NVFP4) &&
                      (T_SHR == GgmlType::Q8_0 || T_SHR == GgmlType::NVFP4),
                  "fused MoE down_reduce supports Q8_0 / NVFP4");
    const uint32_t m = blockIdx.y;
    if (m >= M || uint64_t(blockIdx.x) * 16u >= H) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t nslot = M * k;
    const uint32_t n_ftiles = uint32_t(F >> 5);

    __shared__ int32_t s_eid[17];
    __shared__ float s_sd[17];
    __shared__ float s_mult[17];
    __shared__ int32_t s_slot[17];

    if (tid <= k) {
        const int32_t s_idx = (tid < k) ? m_order[m * k + tid] : int32_t(nslot + m);
        const int32_t eid = (tid < k) ? ids[s_idx] : int32_t(E);
        const MoESlot sl = slots[eid];
        s_slot[tid] = s_idx;
        s_eid[tid] = (sl.down != nullptr) ? eid : -1;
        s_sd[tid] = (sl.side_down != nullptr) ? ::ember::dev::load_f32_nt_or_global(sl.side_down) : 1.0f;
        s_mult[tid] = mult[s_idx];
    }
    __syncthreads();

    const uint32_t l = tid & 15u;
    const uint32_t r = tid >> 4; // 0..15
    const uint64_t h = uint64_t(blockIdx.x) * 16u + r;
    const bool active = h < H;

    const uint64_t row_bytes_exp =
        uint64_t(uint32_t(F) / ::ember::dev::QGeom<T_EXP>::vals) *
        ::ember::dev::QGeom<T_EXP>::tbytes;
    const uint64_t row_bytes_shr =
        uint64_t(uint32_t(F) / ::ember::dev::QGeom<T_SHR>::vals) *
        ::ember::dev::QGeom<T_SHR>::tbytes;

    float y_acc = 0.0f;

    // Deterministic ascending expert ID order (matches m_order from k_moe_prep_fused)
    for (uint32_t j = 0; j < k; ++j) {
        const int32_t eid = s_eid[j];
        if (eid < 0) continue; // Phase 4: cold expert computed on CPU
        const uint8_t* down_ptr = slots[eid].down;
        const ::ember::dev::Q8_1_Lds* gq = gu_q8 + uint64_t(s_slot[j]) * n_ftiles;
        float dot = active
                        ? moe_down_dot_16lanes<T_EXP>(down_ptr + h * row_bytes_exp, gq, n_ftiles, l)
                        : 0.0f;
        dot += __shfl_xor(dot, 8, 32);
        dot += __shfl_xor(dot, 4, 32);
        dot += __shfl_xor(dot, 2, 32);
        dot += __shfl_xor(dot, 1, 32);
        if (l == 0u) {
#pragma clang fp contract(off)
            const float contrib = (dot * s_sd[j]) * s_mult[j];
            y_acc = y_acc + contrib;
        }
    }

    // Shared expert (entry E), added after all routed experts
    {
        const uint8_t* down_ptr = slots[E].down;
        const ::ember::dev::Q8_1_Lds* gq = gu_q8 + uint64_t(nslot + m) * n_ftiles;
        float dot = active
                        ? moe_down_dot_16lanes<T_SHR>(down_ptr + h * row_bytes_shr, gq, n_ftiles, l)
                        : 0.0f;
        dot += __shfl_xor(dot, 8, 32);
        dot += __shfl_xor(dot, 4, 32);
        dot += __shfl_xor(dot, 2, 32);
        dot += __shfl_xor(dot, 1, 32);
        if (active && l == 0u) {
#pragma clang fp contract(off)
            const float contrib = (dot * s_sd[k]) * s_mult[k];
            y_acc = y_acc + contrib;
            y[uint64_t(m) * H + h] = y_acc;
        }
    }
}

// Expert-union batched MoE down projection (M >= 2, Q8_0 / NVFP4).
// Streams each unique routed expert and the shared expert down row ONCE across all tokens
// sharing it, preserving the exact 16-lane accumulation & shuffle order of moe_down_dot_16lanes.
template <GgmlType T, uint32_t MAX_CNT>
__device__ __forceinline__ void
moe_down_dot_16lanes_multi(const uint8_t* __restrict__ drow,
                           const ::ember::dev::Q8_1_Lds* __restrict__ gu_q8,
                           const int32_t* __restrict__ s_slot, uint32_t tc, uint32_t n_ftiles,
                           uint32_t l, float (&acc)[MAX_CNT]) {
    static_assert(T == GgmlType::Q8_0 || T == GgmlType::NVFP4, "Q8_0/NVFP4 only");
#pragma unroll
    for (uint32_t ti = 0; ti < MAX_CNT; ++ti) acc[ti] = 0.0f;

    if constexpr (T == GgmlType::Q8_0) {
        for (uint32_t b = l; b < n_ftiles; b += 16u) {
            const uint8_t* dblk = drow + uint64_t(b) * 34;
            const float dw = ::ember::dev::f16b_to_f32(::ember::dev::load_u16_a2<true>(dblk));
            const uint4 q0 = ::ember::dev::load_u128_a2<true>(dblk + 2);
            const uint4 q1 = ::ember::dev::load_u128_a2<true>(dblk + 18);
#pragma unroll
            for (uint32_t ti = 0; ti < MAX_CNT; ++ti) {
                if (ti >= tc) break;
                const ::ember::dev::Q8_1_Lds& xv = gu_q8[uint64_t(s_slot[ti]) * n_ftiles + b];
                int sumi = 0;
                sumi = ::ember::dev::sudot4_ss(int(q0.x), xv.q[0], sumi);
                sumi = ::ember::dev::sudot4_ss(int(q0.y), xv.q[1], sumi);
                sumi = ::ember::dev::sudot4_ss(int(q0.z), xv.q[2], sumi);
                sumi = ::ember::dev::sudot4_ss(int(q0.w), xv.q[3], sumi);
                sumi = ::ember::dev::sudot4_ss(int(q1.x), xv.q[4], sumi);
                sumi = ::ember::dev::sudot4_ss(int(q1.y), xv.q[5], sumi);
                sumi = ::ember::dev::sudot4_ss(int(q1.z), xv.q[6], sumi);
                sumi = ::ember::dev::sudot4_ss(int(q1.w), xv.q[7], sumi);
                acc[ti] = fmaf(__fmul_rn(dw, xv.d), float(sumi), acc[ti]);
            }
        }
    } else {
        constexpr uint32_t lut0 = 0x03020100u, lut1 = 0x0C080604u,
                           lut2 = 0xFDFEFF00u, lut3 = 0xF4F8FAFCu;
        for (uint32_t b32 = l; b32 < n_ftiles; b32 += 16u) {
            const uint32_t b64 = b32 >> 1;
            const uint32_t half = b32 & 1u;
            const uint8_t* dblk = drow + uint64_t(b64) * 36;
            const uint16_t d2 = ::ember::dev::load_u16_a2<true>(dblk + 2u * half);
            const uint4 qs = ::ember::dev::load_u128_a4<true>(dblk + 4u + 16u * half);
            const float dw0 = ::ember::dev::ue4m3_half_f32(uint8_t(d2 & 0xFFu));
            const int2 qA0 = ::ember::dev::nib_lut16(qs.x, lut0, lut1, lut2, lut3);
            const int2 qB0 = ::ember::dev::nib_lut16(qs.y, lut0, lut1, lut2, lut3);
            const float dw1 = ::ember::dev::ue4m3_half_f32(uint8_t(d2 >> 8));
            const int2 qA1 = ::ember::dev::nib_lut16(qs.z, lut0, lut1, lut2, lut3);
            const int2 qB1 = ::ember::dev::nib_lut16(qs.w, lut0, lut1, lut2, lut3);
#pragma unroll
            for (uint32_t ti = 0; ti < MAX_CNT; ++ti) {
                if (ti >= tc) break;
                const ::ember::dev::Q8_1_Lds& xv = gu_q8[uint64_t(s_slot[ti]) * n_ftiles + b32];
                const float xd = xv.d;
                {
                    int sumi = 0;
                    sumi = ::ember::dev::sudot4_ss(qA0.x, xv.q[0], sumi);
                    sumi = ::ember::dev::sudot4_ss(qB0.x, xv.q[1], sumi);
                    sumi = ::ember::dev::sudot4_ss(qA0.y, xv.q[2], sumi);
                    sumi = ::ember::dev::sudot4_ss(qB0.y, xv.q[3], sumi);
                    acc[ti] = fmaf(__fmul_rn(dw0, xd), float(sumi), acc[ti]);
                }
                {
                    int sumi = 0;
                    sumi = ::ember::dev::sudot4_ss(qA1.x, xv.q[4], sumi);
                    sumi = ::ember::dev::sudot4_ss(qB1.x, xv.q[5], sumi);
                    sumi = ::ember::dev::sudot4_ss(qA1.y, xv.q[6], sumi);
                    sumi = ::ember::dev::sudot4_ss(qB1.y, xv.q[7], sumi);
                    acc[ti] = fmaf(__fmul_rn(dw1, xd), float(sumi), acc[ti]);
                }
            }
        }
    }
}

// 4-row-MLP single-token MoE down dot (16 lanes/row, 4 rows hoisted per thread).
// Reuses gu_q8 in registers across 4 rows and issues 4 weight loads upfront to hide HBM latency.
template <GgmlType T>
__device__ __forceinline__ void
moe_down_dot_16lanes_4row(const uint8_t* __restrict__ down_base, uint64_t row_bytes, uint64_t h0,
                          uint32_t H, const ::ember::dev::Q8_1_Lds* __restrict__ gq,
                          uint32_t n_ftiles, uint32_t l, float (&acc)[4]) {
    static_assert(T == GgmlType::Q8_0 || T == GgmlType::NVFP4, "Q8_0/NVFP4 only");
    const uint8_t* rows[4];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const uint64_t hi = h0 + uint64_t(ri) * 16u;
        rows[ri] = (hi < H) ? (down_base + hi * row_bytes) : nullptr;
        acc[ri] = 0.0f;
    }
    if constexpr (T == GgmlType::Q8_0) {
        for (uint32_t b = l; b < n_ftiles; b += 16u) {
            const ::ember::dev::Q8_1_Lds xv = gq[b];
            float dw[4];
            uint4 q0[4], q1[4];
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                if (rows[ri] != nullptr) {
                    const uint8_t* dblk = rows[ri] + uint64_t(b) * 34;
                    dw[ri] = ::ember::dev::f16b_to_f32(::ember::dev::load_u16_a2<true>(dblk));
                    q0[ri] = ::ember::dev::load_u128_a2<true>(dblk + 2);
                    q1[ri] = ::ember::dev::load_u128_a2<true>(dblk + 18);
                } else {
                    dw[ri] = 0.0f;
                    q0[ri] = make_uint4(0u, 0u, 0u, 0u);
                    q1[ri] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                if (rows[ri] != nullptr) {
                    int sumi = 0;
                    sumi = ::ember::dev::sudot4_ss(int(q0[ri].x), xv.q[0], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(q0[ri].y), xv.q[1], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(q0[ri].z), xv.q[2], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(q0[ri].w), xv.q[3], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(q1[ri].x), xv.q[4], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(q1[ri].y), xv.q[5], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(q1[ri].z), xv.q[6], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(q1[ri].w), xv.q[7], sumi);
                    acc[ri] = fmaf(__fmul_rn(dw[ri], xv.d), float(sumi), acc[ri]);
                }
            }
        }
    } else {
        constexpr uint32_t lut0 = 0x03020100u, lut1 = 0x0C080604u,
                           lut2 = 0xFDFEFF00u, lut3 = 0xF4F8FAFCu;
        for (uint32_t b32 = l; b32 < n_ftiles; b32 += 16u) {
            const uint32_t b64 = b32 >> 1;
            const uint32_t half = b32 & 1u;
            const ::ember::dev::Q8_1_Lds xv = gq[b32];
            uint16_t d2[4];
            uint4 qs[4];
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                if (rows[ri] != nullptr) {
                    const uint8_t* dblk = rows[ri] + uint64_t(b64) * 36;
                    d2[ri] = ::ember::dev::load_u16_a2<true>(dblk + 2u * half);
                    qs[ri] = ::ember::dev::load_u128_a4<true>(dblk + 4u + 16u * half);
                } else {
                    d2[ri] = 0u;
                    qs[ri] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                if (rows[ri] != nullptr) {
                    {
                        const float dw0 = ::ember::dev::ue4m3_half_f32(uint8_t(d2[ri] & 0xFFu));
                        const int2 qA = ::ember::dev::nib_lut16(qs[ri].x, lut0, lut1, lut2, lut3);
                        const int2 qB = ::ember::dev::nib_lut16(qs[ri].y, lut0, lut1, lut2, lut3);
                        int sumi = 0;
                        sumi = ::ember::dev::sudot4_ss(qA.x, xv.q[0], sumi);
                        sumi = ::ember::dev::sudot4_ss(qB.x, xv.q[1], sumi);
                        sumi = ::ember::dev::sudot4_ss(qA.y, xv.q[2], sumi);
                        sumi = ::ember::dev::sudot4_ss(qB.y, xv.q[3], sumi);
                        acc[ri] = fmaf(__fmul_rn(dw0, xv.d), float(sumi), acc[ri]);
                    }
                    {
                        const float dw1 = ::ember::dev::ue4m3_half_f32(uint8_t(d2[ri] >> 8));
                        const int2 qA = ::ember::dev::nib_lut16(qs[ri].z, lut0, lut1, lut2, lut3);
                        const int2 qB = ::ember::dev::nib_lut16(qs[ri].w, lut0, lut1, lut2, lut3);
                        int sumi = 0;
                        sumi = ::ember::dev::sudot4_ss(qA.x, xv.q[4], sumi);
                        sumi = ::ember::dev::sudot4_ss(qB.x, xv.q[5], sumi);
                        sumi = ::ember::dev::sudot4_ss(qA.y, xv.q[6], sumi);
                        sumi = ::ember::dev::sudot4_ss(qB.y, xv.q[7], sumi);
                        acc[ri] = fmaf(__fmul_rn(dw1, xv.d), float(sumi), acc[ri]);
                    }
                }
            }
        }
    }
}

template <GgmlType T, uint32_t MAX_CNT, uint32_t TILE_B>
__device__ __forceinline__ void
moe_down_dot_16lanes_2row_lds(const uint8_t* __restrict__ drow0,
                              const uint8_t* __restrict__ drow1, bool has1,
                              const ::ember::dev::Q8_1_Lds (&s_gu)[MAX_CNT][TILE_B],
                              uint32_t tile_b, uint32_t b_base, uint32_t tc, uint32_t l,
                              float (&acc0)[MAX_CNT], float (&acc1)[MAX_CNT]) {
    static_assert(T == GgmlType::Q8_0 || T == GgmlType::NVFP4, "Q8_0/NVFP4 only");
    if constexpr (T == GgmlType::Q8_0) {
        for (uint32_t bt = l; bt < tile_b; bt += 16u) {
            const uint32_t b = b_base + bt;
            const uint8_t* dblk0 = drow0 + uint64_t(b) * 34;
            const float dw0 = ::ember::dev::f16b_to_f32(::ember::dev::load_u16_a2<true>(dblk0));
            const uint4 q0_0 = ::ember::dev::load_u128_a2<true>(dblk0 + 2);
            const uint4 q1_0 = ::ember::dev::load_u128_a2<true>(dblk0 + 18);
            float dw1 = 0.0f;
            uint4 q0_1 = make_uint4(0u, 0u, 0u, 0u);
            uint4 q1_1 = make_uint4(0u, 0u, 0u, 0u);
            if (has1) {
                const uint8_t* dblk1 = drow1 + uint64_t(b) * 34;
                dw1 = ::ember::dev::f16b_to_f32(::ember::dev::load_u16_a2<true>(dblk1));
                q0_1 = ::ember::dev::load_u128_a2<true>(dblk1 + 2);
                q1_1 = ::ember::dev::load_u128_a2<true>(dblk1 + 18);
            }
#pragma unroll
            for (uint32_t ti = 0; ti < MAX_CNT; ++ti) {
                if (ti >= tc) break;
                const ::ember::dev::Q8_1_Lds& xv = s_gu[ti][bt];
                {
                    int sumi = 0;
                    sumi = ::ember::dev::sudot4_ss(int(q0_0.x), xv.q[0], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(q0_0.y), xv.q[1], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(q0_0.z), xv.q[2], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(q0_0.w), xv.q[3], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(q1_0.x), xv.q[4], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(q1_0.y), xv.q[5], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(q1_0.z), xv.q[6], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(q1_0.w), xv.q[7], sumi);
                    acc0[ti] = fmaf(__fmul_rn(dw0, xv.d), float(sumi), acc0[ti]);
                }
                if (has1) {
                    int sumi = 0;
                    sumi = ::ember::dev::sudot4_ss(int(q0_1.x), xv.q[0], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(q0_1.y), xv.q[1], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(q0_1.z), xv.q[2], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(q0_1.w), xv.q[3], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(q1_1.x), xv.q[4], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(q1_1.y), xv.q[5], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(q1_1.z), xv.q[6], sumi);
                    sumi = ::ember::dev::sudot4_ss(int(q1_1.w), xv.q[7], sumi);
                    acc1[ti] = fmaf(__fmul_rn(dw1, xv.d), float(sumi), acc1[ti]);
                }
            }
        }
    } else {
        constexpr uint32_t lut0 = 0x03020100u, lut1 = 0x0C080604u,
                           lut2 = 0xFDFEFF00u, lut3 = 0xF4F8FAFCu;
        for (uint32_t bt = l; bt < tile_b; bt += 16u) {
            const uint32_t b32 = b_base + bt;
            const uint32_t b64 = b32 >> 1;
            const uint32_t half = b32 & 1u;
            const uint8_t* dblk0 = drow0 + uint64_t(b64) * 36;
            const uint16_t d2_0 = ::ember::dev::load_u16_a2<true>(dblk0 + 2u * half);
            const uint4 qs_0 = ::ember::dev::load_u128_a4<true>(dblk0 + 4u + 16u * half);
            uint16_t d2_1 = 0u;
            uint4 qs_1 = make_uint4(0u, 0u, 0u, 0u);
            if (has1) {
                const uint8_t* dblk1 = drow1 + uint64_t(b64) * 36;
                d2_1 = ::ember::dev::load_u16_a2<true>(dblk1 + 2u * half);
                qs_1 = ::ember::dev::load_u128_a4<true>(dblk1 + 4u + 16u * half);
            }
            const float dw0_0 = ::ember::dev::ue4m3_half_f32(uint8_t(d2_0 & 0xFFu));
            const int2 qA0_0 = ::ember::dev::nib_lut16(qs_0.x, lut0, lut1, lut2, lut3);
            const int2 qB0_0 = ::ember::dev::nib_lut16(qs_0.y, lut0, lut1, lut2, lut3);
            const float dw0_1 = ::ember::dev::ue4m3_half_f32(uint8_t(d2_0 >> 8));
            const int2 qA0_1 = ::ember::dev::nib_lut16(qs_0.z, lut0, lut1, lut2, lut3);
            const int2 qB0_1 = ::ember::dev::nib_lut16(qs_0.w, lut0, lut1, lut2, lut3);
            const float dw1_0 = ::ember::dev::ue4m3_half_f32(uint8_t(d2_1 & 0xFFu));
            const int2 qA1_0 = ::ember::dev::nib_lut16(qs_1.x, lut0, lut1, lut2, lut3);
            const int2 qB1_0 = ::ember::dev::nib_lut16(qs_1.y, lut0, lut1, lut2, lut3);
            const float dw1_1 = ::ember::dev::ue4m3_half_f32(uint8_t(d2_1 >> 8));
            const int2 qA1_1 = ::ember::dev::nib_lut16(qs_1.z, lut0, lut1, lut2, lut3);
            const int2 qB1_1 = ::ember::dev::nib_lut16(qs_1.w, lut0, lut1, lut2, lut3);
#pragma unroll
            for (uint32_t ti = 0; ti < MAX_CNT; ++ti) {
                if (ti >= tc) break;
                const ::ember::dev::Q8_1_Lds& xv = s_gu[ti][bt];
                const float xd = xv.d;
                {
                    int sumi = 0;
                    sumi = ::ember::dev::sudot4_ss(qA0_0.x, xv.q[0], sumi);
                    sumi = ::ember::dev::sudot4_ss(qB0_0.x, xv.q[1], sumi);
                    sumi = ::ember::dev::sudot4_ss(qA0_0.y, xv.q[2], sumi);
                    sumi = ::ember::dev::sudot4_ss(qB0_0.y, xv.q[3], sumi);
                    acc0[ti] = fmaf(__fmul_rn(dw0_0, xd), float(sumi), acc0[ti]);
                }
                {
                    int sumi = 0;
                    sumi = ::ember::dev::sudot4_ss(qA0_1.x, xv.q[4], sumi);
                    sumi = ::ember::dev::sudot4_ss(qB0_1.x, xv.q[5], sumi);
                    sumi = ::ember::dev::sudot4_ss(qA0_1.y, xv.q[6], sumi);
                    sumi = ::ember::dev::sudot4_ss(qB0_1.y, xv.q[7], sumi);
                    acc0[ti] = fmaf(__fmul_rn(dw0_1, xd), float(sumi), acc0[ti]);
                }
                if (has1) {
                    {
                        int sumi = 0;
                        sumi = ::ember::dev::sudot4_ss(qA1_0.x, xv.q[0], sumi);
                        sumi = ::ember::dev::sudot4_ss(qB1_0.x, xv.q[1], sumi);
                        sumi = ::ember::dev::sudot4_ss(qA1_0.y, xv.q[2], sumi);
                        sumi = ::ember::dev::sudot4_ss(qB1_0.y, xv.q[3], sumi);
                        acc1[ti] = fmaf(__fmul_rn(dw1_0, xd), float(sumi), acc1[ti]);
                    }
                    {
                        int sumi = 0;
                        sumi = ::ember::dev::sudot4_ss(qA1_1.x, xv.q[4], sumi);
                        sumi = ::ember::dev::sudot4_ss(qB1_1.x, xv.q[5], sumi);
                        sumi = ::ember::dev::sudot4_ss(qA1_1.y, xv.q[6], sumi);
                        sumi = ::ember::dev::sudot4_ss(qB1_1.y, xv.q[7], sumi);
                        acc1[ti] = fmaf(__fmul_rn(dw1_1, xd), float(sumi), acc1[ti]);
                    }
                }
            }
        }
    }
}

template <GgmlType T_EXP, GgmlType T_SHR, uint32_t MAX_CNT>
__global__ void __launch_bounds__(kWG, 2)
k_moe_down_q8_fused(const MoESlot* __restrict__ slots, const int32_t* __restrict__ u_ids,
                    const int32_t* __restrict__ u_off, const int32_t* __restrict__ u_slots,
                    const ::ember::dev::Q8_1_Lds* __restrict__ gu_q8,
                    const float* __restrict__ mult, float* __restrict__ yslot, uint32_t nslot,
                    uint64_t F, uint32_t H) {
    static_assert((T_EXP == GgmlType::Q8_0 || T_EXP == GgmlType::NVFP4) &&
                      (T_SHR == GgmlType::Q8_0 || T_SHR == GgmlType::NVFP4),
                  "fused MoE down supports Q8_0 / NVFP4");
    if (uint64_t(blockIdx.x) * 64u >= H) return;
    // Dispatch shared expert FIRST (blockIdx.y == 0 -> u = nslot) so heavier Q8_0 WGs overlap
    // with routed NVFP4 WGs instead of tailing at the end.
    const uint32_t u = (blockIdx.y == 0u) ? nslot : (blockIdx.y - 1u);
    const uint32_t o0 = uint32_t(u_off[u]);
    const uint32_t o1 = uint32_t(u_off[u + 1]);
    if (o0 >= o1) return;

    const MoESlot sl = slots[u_ids[u]];
    if (sl.down == nullptr) return; // Phase 4: cold expert computed on CPU
    const bool is_routed = (u < nslot);
    const float sd = (sl.side_down != nullptr) ? ::ember::dev::load_f32_nt_or_global(sl.side_down) : 1.0f;
    const uint32_t cnt = o1 - o0;
    const int32_t* list = u_slots + o0;

    const uint32_t tid = threadIdx.x;
    const uint32_t l = tid & 15u;
    const uint32_t r = tid >> 4; // 0..15
    const uint32_t n_ftiles = uint32_t(F >> 5);
    const uint64_t row_bytes_exp =
        uint64_t(uint32_t(F) / ::ember::dev::QGeom<T_EXP>::vals) *
        ::ember::dev::QGeom<T_EXP>::tbytes;
    const uint64_t row_bytes_shr =
        uint64_t(uint32_t(F) / ::ember::dev::QGeom<T_SHR>::vals) *
        ::ember::dev::QGeom<T_SHR>::tbytes;

    // Zero-LDS, zero-barrier, 4-row-MLP fast path for the 70-90% of routed experts with cnt == 1.
    if (cnt == 1u) {
        const int32_t slot0 = list[0];
        const float mult0 = mult[slot0];
        const ::ember::dev::Q8_1_Lds* gq0 = gu_q8 + uint64_t(slot0) * n_ftiles;
        const uint64_t h0 = uint64_t(blockIdx.x) * 64u + r;
        float acc4[4];
        if constexpr (T_EXP == T_SHR) {
            moe_down_dot_16lanes_4row<T_EXP>(sl.down, row_bytes_exp, h0, H, gq0, n_ftiles, l, acc4);
        } else {
            if (is_routed) {
                moe_down_dot_16lanes_4row<T_EXP>(sl.down, row_bytes_exp, h0, H, gq0, n_ftiles, l,
                                                 acc4);
            } else {
                moe_down_dot_16lanes_4row<T_SHR>(sl.down, row_bytes_shr, h0, H, gq0, n_ftiles, l,
                                                 acc4);
            }
        }
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            acc4[ri] += __shfl_xor(acc4[ri], 8, 32);
            acc4[ri] += __shfl_xor(acc4[ri], 4, 32);
            acc4[ri] += __shfl_xor(acc4[ri], 2, 32);
            acc4[ri] += __shfl_xor(acc4[ri], 1, 32);
        }
        if (l == 0u) {
#pragma clang fp contract(off)
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint64_t hi = h0 + uint64_t(ri) * 16u;
                if (hi < H) {
                    yslot[uint64_t(slot0) * H + hi] = (acc4[ri] * sd) * mult0;
                }
            }
        }
        return;
    }

    constexpr uint32_t GU_TILE_32 = 32u;
    __shared__ int32_t s_slot[MAX_CNT];
    __shared__ float s_mult[MAX_CNT];
    __shared__ ::ember::dev::Q8_1_Lds s_gu[MAX_CNT][GU_TILE_32];

    const uint64_t h_base = uint64_t(blockIdx.x) * 64u;
    const uint64_t row_bytes = (T_EXP == T_SHR || is_routed) ? row_bytes_exp : row_bytes_shr;

    for (uint32_t t0 = 0; t0 < cnt; t0 += MAX_CNT) {
        const uint32_t tc = (cnt - t0 < MAX_CNT) ? (cnt - t0) : MAX_CNT;
        if (tid < tc) {
            const int32_t s_idx = list[t0 + tid];
            s_slot[tid] = s_idx;
            s_mult[tid] = mult[s_idx];
        }
        __syncthreads();

        float acc[4][MAX_CNT];
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
#pragma unroll
            for (uint32_t ti = 0; ti < MAX_CNT; ++ti) acc[ri][ti] = 0.0f;
        }

        // Stage gu_q8 K-tiles once in LDS and reuse across two 2-row pairs (64 output rows/WG).
        for (uint32_t b_base = 0u; b_base < n_ftiles; b_base += GU_TILE_32) {
            const uint32_t rem = n_ftiles - b_base;
            const uint32_t tile_b = (rem < GU_TILE_32) ? rem : GU_TILE_32;
            const uint32_t n_tile_words = tile_b * 9u;
            for (uint32_t ti = 0u; ti < tc; ++ti) {
                const uint32_t* src_w = reinterpret_cast<const uint32_t*>(
                    gu_q8 + uint64_t(s_slot[ti]) * n_ftiles + b_base);
                uint32_t* dst_w = reinterpret_cast<uint32_t*>(&s_gu[ti][0]);
                for (uint32_t w = tid; w < n_tile_words; w += kWG) {
                    dst_w[w] = src_w[w];
                }
            }
            __syncthreads();

#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const uint64_t h0 = h_base + uint64_t(pair) * 32u + r;
                const uint64_t h1 = h0 + 16u;
                if (h0 < H) {
                    const uint8_t* drow0 = sl.down + h0 * row_bytes;
                    const bool has1 = (h1 < H);
                    const uint8_t* drow1 = has1 ? (sl.down + h1 * row_bytes) : nullptr;
                    if constexpr (T_EXP == T_SHR) {
                        moe_down_dot_16lanes_2row_lds<T_EXP, MAX_CNT, GU_TILE_32>(
                            drow0, drow1, has1, s_gu, tile_b, b_base, tc, l,
                            acc[2 * pair + 0], acc[2 * pair + 1]);
                    } else {
                        if (is_routed) {
                            moe_down_dot_16lanes_2row_lds<T_EXP, MAX_CNT, GU_TILE_32>(
                                drow0, drow1, has1, s_gu, tile_b, b_base, tc, l,
                                acc[2 * pair + 0], acc[2 * pair + 1]);
                        } else {
                            moe_down_dot_16lanes_2row_lds<T_SHR, MAX_CNT, GU_TILE_32>(
                                drow0, drow1, has1, s_gu, tile_b, b_base, tc, l,
                                acc[2 * pair + 0], acc[2 * pair + 1]);
                        }
                    }
                }
            }
            if (b_base + GU_TILE_32 < n_ftiles) __syncthreads();
        }

#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
#pragma unroll
            for (uint32_t ti = 0; ti < MAX_CNT; ++ti) {
                if (ti >= tc) break;
                acc[ri][ti] += __shfl_xor(acc[ri][ti], 8, 32);
                acc[ri][ti] += __shfl_xor(acc[ri][ti], 4, 32);
                acc[ri][ti] += __shfl_xor(acc[ri][ti], 2, 32);
                acc[ri][ti] += __shfl_xor(acc[ri][ti], 1, 32);
            }
        }
        if (l == 0u) {
#pragma clang fp contract(off)
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint64_t hi = h_base + uint64_t(ri) * 16u + r;
                if (hi < H) {
#pragma unroll
                    for (uint32_t ti = 0; ti < MAX_CNT; ++ti) {
                        if (ti >= tc) break;
                        yslot[uint64_t(s_slot[ti]) * H + hi] = (acc[ri][ti] * sd) * s_mult[ti];
                    }
                }
            }
        }
        if (t0 + MAX_CNT < cnt) __syncthreads();
    }
}

template <uint32_t WG = kWG>
__global__ void __launch_bounds__(WG)
k_moe_reduce_fused(const MoESlot* __restrict__ slots, const int32_t* __restrict__ ids,
                   const float* __restrict__ yslot, const int32_t* __restrict__ m_order,
                   uint32_t M, uint32_t k, uint32_t H, float* __restrict__ y) {
#pragma clang fp contract(off)
    const uint32_t m = blockIdx.y;
    if (m >= M || uint64_t(blockIdx.x) * WG >= H) return;
    __shared__ int32_t s_ord[16];
    __shared__ uint8_t s_live[16];
    if (threadIdx.x < k) {
        const int32_t s_idx = m_order[m * k + threadIdx.x];
        s_ord[threadIdx.x] = s_idx;
        s_live[threadIdx.x] = (slots[ids[s_idx]].down != nullptr) ? 1u : 0u;
    }
    __syncthreads();
    const uint32_t h = blockIdx.x * WG + threadIdx.x;
    if (h >= H) return;
    float s = 0.0f;
    for (uint32_t r = 0; r < k; ++r) {
        if (s_live[r]) s = s + yslot[uint64_t(s_ord[r]) * H + h];
    }
    s = s + yslot[(uint64_t(M) * k + m) * H + h];
    y[uint64_t(m) * H + h] = s;
}

template <GgmlType T_EXP, GgmlType T_SHR>
void moe_fused_decode_t(rt::StreamHandle s, const MoESlot* slots, const int32_t* ids,
                        const int32_t* u_ids, const int32_t* u_off, const int32_t* u_slots,
                        const int32_t* m_order, const ::ember::dev::Q8_1_Lds* x_q8,
                        ::ember::dev::Q8_1_Lds* gu_q8, const float* mult, float* yslot, float* y,
                        uint32_t M, uint32_t E, uint32_t k, uint32_t H, uint32_t F) {
    hipStream_t st = static_cast<hipStream_t>(s);
    const uint32_t nslot = M * k;
    const uint32_t f_tiles = ::ember::dev::rdna4_wave_pad_x(F >> 5, nslot + 1u, kWG);
    if (M <= 1u) {
        k_moe_gate_up_q8_fused<T_EXP, T_SHR, 1u><<<dim3(f_tiles, nslot + 1u), dim3(kWG), 0, st>>>(
            slots, u_ids, u_off, u_slots, x_q8, gu_q8, k, nslot, F, H);
        check_hip_launch(__FILE__, __LINE__, "k_moe_gate_up_q8_fused<1>");
        const uint32_t h_tiles = ::ember::dev::rdna4_wave_pad_x((H + 15u) / 16u, M, kWG);
        k_moe_down_reduce_fused<T_EXP, T_SHR><<<dim3(h_tiles, M), dim3(kWG), 0, st>>>(
            slots, ids, m_order, gu_q8, mult, y, M, E, k, F, H);
        check_hip_launch(__FILE__, __LINE__, "k_moe_down_reduce_fused");
        return;
    }

    const uint32_t h_tiles64 = ::ember::dev::rdna4_wave_pad_x((H + 63u) / 64u, nslot + 1u, kWG);
    if (M <= 4u) {
        k_moe_gate_up_q8_fused<T_EXP, T_SHR, 4u><<<dim3(f_tiles, nslot + 1u), dim3(kWG), 0, st>>>(
            slots, u_ids, u_off, u_slots, x_q8, gu_q8, k, nslot, F, H);
        check_hip_launch(__FILE__, __LINE__, "k_moe_gate_up_q8_fused<4>");
        k_moe_down_q8_fused<T_EXP, T_SHR, 4u><<<dim3(h_tiles64, nslot + 1u), dim3(kWG), 0, st>>>(
            slots, u_ids, u_off, u_slots, gu_q8, mult, yslot, nslot, F, H);
        check_hip_launch(__FILE__, __LINE__, "k_moe_down_q8_fused<4>");
    } else {
        k_moe_gate_up_q8_fused<T_EXP, T_SHR, 8u><<<dim3(f_tiles, nslot + 1u), dim3(kWG), 0, st>>>(
            slots, u_ids, u_off, u_slots, x_q8, gu_q8, k, nslot, F, H);
        check_hip_launch(__FILE__, __LINE__, "k_moe_gate_up_q8_fused<8>");
        k_moe_down_q8_fused<T_EXP, T_SHR, 8u><<<dim3(h_tiles64, nslot + 1u), dim3(kWG), 0, st>>>(
            slots, u_ids, u_off, u_slots, gu_q8, mult, yslot, nslot, F, H);
        check_hip_launch(__FILE__, __LINE__, "k_moe_down_q8_fused<8>");
    }
    const uint32_t r_tiles = ::ember::dev::rdna4_wave_pad_x((H + kWG - 1u) / kWG, M, kWG);
    k_moe_reduce_fused<kWG><<<dim3(r_tiles, M), dim3(kWG), 0, st>>>(
        slots, ids, yslot, m_order, M, k, H, y);
    check_hip_launch(__FILE__, __LINE__, "k_moe_reduce_fused");
}

// Per-type out-of-line entry points (defined in split kernels_*.hip TUs).
template <GgmlType T>
void gemv_launch_type(rt::StreamHandle, const void*, const SideScale&, const void*, XKind,
                      void*, uint32_t, uint32_t, uint64_t);
template <GgmlType T>
void gemv_multi_launch_type(rt::StreamHandle, const GemvMultiPlan&, const void*, XKind, uint32_t,
                            uint64_t);
template <GgmlType T>
void gemv_multi_dual_launch_type(rt::StreamHandle, const GemvMultiPlan&, const GemvMultiPlan&,
                                 const void*, XKind, uint32_t, uint64_t);
template <GgmlType T>
void dequant_launch_type(rt::StreamHandle, const void*, void*, uint32_t, uint64_t);
template <GgmlType T>
void moe_gate_up_type(rt::StreamHandle, const MoESlot*, const int32_t*, const int32_t*,
                      const int32_t*, const float*, float*, uint32_t, uint32_t, uint32_t, uint64_t,
                      uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
template <GgmlType T>
void moe_down_type(rt::StreamHandle, const MoESlot*, const int32_t*, const int32_t*, const int32_t*,
                   const float*, const float*, float*, uint64_t, uint32_t, uint32_t, uint32_t,
                   uint32_t, uint32_t, uint32_t);
template <GgmlType T>
void moe_gate_up_decode_type(rt::StreamHandle, const MoESlot*, const int32_t*, const int32_t*,
                             const int32_t*, const float*, float*, uint32_t, uint32_t, uint32_t,
                             uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                             const ::ember::dev::Q8_1_Lds*);
template <GgmlType T>
void moe_down_decode_type(rt::StreamHandle, const MoESlot*, const int32_t*, const int32_t*,
                          const int32_t*, const float*, const float*, float*, uint64_t, uint32_t,
                          uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                          const ::ember::dev::Q8_1_Lds*);
template <GgmlType T_EXP, GgmlType T_SHR>
void moe_fused_decode_pair(rt::StreamHandle, const MoESlot*, const int32_t*, const int32_t*,
                           const int32_t*, const int32_t*, const int32_t*,
                           const ::ember::dev::Q8_1_Lds*, ::ember::dev::Q8_1_Lds*, const float*,
                           float*, float*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);

#define EMBER_DECLARE_GEMV_TYPE(TYPE)                                                            \
    template <>                                                                                  \
    void gemv_launch_type<GgmlType::TYPE>(rt::StreamHandle, const void*, const SideScale&,       \
                                          const void*, XKind, void*, uint32_t, uint32_t,         \
                                          uint64_t);                                             \
    template <>                                                                                  \
    void gemv_multi_launch_type<GgmlType::TYPE>(rt::StreamHandle, const GemvMultiPlan&,          \
                                                const void*, XKind, uint32_t, uint64_t);         \
    template <>                                                                                  \
    void dequant_launch_type<GgmlType::TYPE>(rt::StreamHandle, const void*, void*, uint32_t,     \
                                             uint64_t);

#define EMBER_DECLARE_GEMV_DUAL_TYPE(TYPE)                                                       \
    template <>                                                                                  \
    void gemv_multi_dual_launch_type<GgmlType::TYPE>(rt::StreamHandle, const GemvMultiPlan&,     \
                                                     const GemvMultiPlan&, const void*, XKind,   \
                                                     uint32_t, uint64_t);

#define EMBER_DECLARE_MOE_TYPE(TYPE)                                                             \
    template <>                                                                                  \
    void moe_gate_up_type<GgmlType::TYPE>(rt::StreamHandle, const MoESlot*, const int32_t*,      \
                                          const int32_t*, const int32_t*, const float*, float*,  \
                                          uint32_t, uint32_t, uint32_t, uint64_t, uint32_t,      \
                                          uint32_t, uint32_t, uint32_t, uint32_t);               \
    template <>                                                                                  \
    void moe_down_type<GgmlType::TYPE>(rt::StreamHandle, const MoESlot*, const int32_t*,         \
                                       const int32_t*, const int32_t*, const float*,             \
                                       const float*, float*, uint64_t, uint32_t, uint32_t,       \
                                       uint32_t, uint32_t, uint32_t, uint32_t);                  \
    template <>                                                                                  \
    void moe_gate_up_decode_type<GgmlType::TYPE>(                                                \
        rt::StreamHandle, const MoESlot*, const int32_t*, const int32_t*, const int32_t*,        \
        const float*, float*, uint32_t, uint32_t, uint32_t, uint64_t, uint32_t, uint32_t,        \
        uint32_t, uint32_t, uint32_t, uint32_t, const ::ember::dev::Q8_1_Lds*);                  \
    template <>                                                                                  \
    void moe_down_decode_type<GgmlType::TYPE>(                                                   \
        rt::StreamHandle, const MoESlot*, const int32_t*, const int32_t*, const int32_t*,        \
        const float*, const float*, float*, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t,    \
        uint32_t, uint32_t, uint32_t, const ::ember::dev::Q8_1_Lds*);

#define EMBER_DECLARE_MOE_FUSED_PAIR(T_EXP, T_SHR)                                               \
    template <>                                                                                  \
    void moe_fused_decode_pair<GgmlType::T_EXP, GgmlType::T_SHR>(                                \
        rt::StreamHandle, const MoESlot*, const int32_t*, const int32_t*, const int32_t*,        \
        const int32_t*, const int32_t*, const ::ember::dev::Q8_1_Lds*, ::ember::dev::Q8_1_Lds*,  \
        const float*, float*, float*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);

EMBER_DECLARE_GEMV_TYPE(F32)
EMBER_DECLARE_GEMV_TYPE(F16)
EMBER_DECLARE_GEMV_TYPE(BF16)
EMBER_DECLARE_GEMV_TYPE(Q8_0)
EMBER_DECLARE_GEMV_TYPE(IQ4_NL)
EMBER_DECLARE_GEMV_TYPE(NVFP4)
EMBER_DECLARE_GEMV_TYPE(Q4_K)
EMBER_DECLARE_GEMV_TYPE(Q5_K)
EMBER_DECLARE_GEMV_TYPE(Q6_K)
EMBER_DECLARE_GEMV_TYPE(IQ4_XS)
EMBER_DECLARE_GEMV_TYPE(F8_E4M3)
EMBER_DECLARE_GEMV_TYPE(Q2_0)
EMBER_DECLARE_GEMV_TYPE(IQ2_S)
EMBER_DECLARE_GEMV_TYPE(IQ3_XXS)
EMBER_DECLARE_GEMV_TYPE(IQ3_S)
EMBER_DECLARE_GEMV_TYPE(IQ2_XXS)
EMBER_DECLARE_GEMV_TYPE(IQ2_XS)
EMBER_DECLARE_GEMV_TYPE(IQ1_S)
EMBER_DECLARE_GEMV_TYPE(IQ1_M)

EMBER_DECLARE_GEMV_DUAL_TYPE(Q8_0)
EMBER_DECLARE_GEMV_DUAL_TYPE(NVFP4)

EMBER_DECLARE_MOE_TYPE(F32)
EMBER_DECLARE_MOE_TYPE(F16)
EMBER_DECLARE_MOE_TYPE(BF16)
EMBER_DECLARE_MOE_TYPE(Q8_0)
EMBER_DECLARE_MOE_TYPE(IQ4_NL)
EMBER_DECLARE_MOE_TYPE(NVFP4)
EMBER_DECLARE_MOE_TYPE(Q4_K)
EMBER_DECLARE_MOE_TYPE(Q5_K)
EMBER_DECLARE_MOE_TYPE(Q6_K)
EMBER_DECLARE_MOE_TYPE(IQ4_XS)
EMBER_DECLARE_MOE_TYPE(F8_E4M3)
EMBER_DECLARE_MOE_TYPE(Q2_0)
EMBER_DECLARE_MOE_TYPE(IQ2_S)
EMBER_DECLARE_MOE_TYPE(IQ3_XXS)
EMBER_DECLARE_MOE_TYPE(IQ3_S)
EMBER_DECLARE_MOE_TYPE(IQ2_XXS)
EMBER_DECLARE_MOE_TYPE(IQ2_XS)
EMBER_DECLARE_MOE_TYPE(IQ1_S)
EMBER_DECLARE_MOE_TYPE(IQ1_M)

EMBER_DECLARE_MOE_FUSED_PAIR(NVFP4, Q8_0)
EMBER_DECLARE_MOE_FUSED_PAIR(Q8_0, Q8_0)
EMBER_DECLARE_MOE_FUSED_PAIR(NVFP4, NVFP4)
EMBER_DECLARE_MOE_FUSED_PAIR(Q8_0, NVFP4)

#define EMBER_DEFINE_GEMV_TYPE(TYPE)                                                             \
    template <>                                                                                  \
    void gemv_launch_type<GgmlType::TYPE>(rt::StreamHandle s, const void* w,                     \
                                          const SideScale& side, const void* x, XKind xk,        \
                                          void* y, uint32_t M, uint32_t N, uint64_t K) {         \
        launch_gemv_t<GgmlType::TYPE>(s, w, side, x, xk, y, M, N, K);                            \
    }                                                                                            \
    template <>                                                                                  \
    void gemv_multi_launch_type<GgmlType::TYPE>(rt::StreamHandle s, const GemvMultiPlan& plan,   \
                                                const void* x, XKind xk, uint32_t M,             \
                                                uint64_t K) {                                    \
        launch_gemv_multi_t<GgmlType::TYPE>(s, plan, x, xk, M, K);                               \
    }                                                                                            \
    template <>                                                                                  \
    void dequant_launch_type<GgmlType::TYPE>(rt::StreamHandle s, const void* w, void* y,         \
                                             uint32_t N, uint64_t K) {                           \
        launch_dequant_t<GgmlType::TYPE>(s, w, y, N, K);                                         \
    }

#define EMBER_DEFINE_GEMV_DUAL_TYPE(TYPE)                                                        \
    template <>                                                                                  \
    void gemv_multi_dual_launch_type<GgmlType::TYPE>(                                            \
        rt::StreamHandle s, const GemvMultiPlan& plan_a, const GemvMultiPlan& plan_b,            \
        const void* x, XKind xk, uint32_t M, uint64_t K) {                                       \
        launch_gemv_multi_dual_t<GgmlType::TYPE>(s, plan_a, plan_b, x, xk, M, K);                \
    }

#define EMBER_DEFINE_MOE_TYPE(TYPE)                                                              \
    template <>                                                                                  \
    void moe_gate_up_type<GgmlType::TYPE>(rt::StreamHandle s, const MoESlot* slots,              \
                                          const int32_t* u_ids, const int32_t* u_off,            \
                                          const int32_t* u_slots, const float* x, float* gu,     \
                                          uint32_t k, uint32_t nslot, uint32_t F, uint64_t H,    \
                                          uint32_t side_bk, uint32_t u_base, uint32_t grid_x,    \
                                          uint32_t lanes, uint32_t rows_per_wg) {                \
        moe_gate_up_t<GgmlType::TYPE>(s, slots, u_ids, u_off, u_slots, x, gu, k, nslot, F, H,    \
                                      side_bk, u_base, grid_x, lanes, rows_per_wg, 16u,          \
                                      nullptr);                                                  \
    }                                                                                            \
    template <>                                                                                  \
    void moe_down_type<GgmlType::TYPE>(rt::StreamHandle s, const MoESlot* slots,                 \
                                       const int32_t* u_ids, const int32_t* u_off,               \
                                       const int32_t* u_slots, const float* gu,                  \
                                       const float* mult, float* yslot, uint64_t F, uint32_t H,  \
                                       uint32_t side_bk, uint32_t u_base, uint32_t grid_x,       \
                                       uint32_t lanes, uint32_t rows_per_wg) {                   \
        moe_down_t<GgmlType::TYPE>(s, slots, u_ids, u_off, u_slots, gu, mult, yslot, F, H,       \
                                   side_bk, u_base, grid_x, lanes, rows_per_wg, 16u, nullptr);   \
    }                                                                                            \
    template <>                                                                                  \
    void moe_gate_up_decode_type<GgmlType::TYPE>(                                                \
        rt::StreamHandle s, const MoESlot* slots, const int32_t* u_ids, const int32_t* u_off,    \
        const int32_t* u_slots, const float* x, float* gu, uint32_t k, uint32_t nslot,           \
        uint32_t F, uint64_t H, uint32_t side_bk, uint32_t u_base, uint32_t grid_x,              \
        uint32_t lanes, uint32_t rows_per_wg, uint32_t max_cnt,                                  \
        const ::ember::dev::Q8_1_Lds* x_q8) {                                                    \
        moe_gate_up_t<GgmlType::TYPE>(s, slots, u_ids, u_off, u_slots, x, gu, k, nslot, F, H,    \
                                      side_bk, u_base, grid_x, lanes, rows_per_wg, max_cnt,      \
                                      x_q8);                                                     \
    }                                                                                            \
    template <>                                                                                  \
    void moe_down_decode_type<GgmlType::TYPE>(                                                   \
        rt::StreamHandle s, const MoESlot* slots, const int32_t* u_ids, const int32_t* u_off,    \
        const int32_t* u_slots, const float* gu, const float* mult, float* yslot, uint64_t F,    \
        uint32_t H, uint32_t side_bk, uint32_t u_base, uint32_t grid_x, uint32_t lanes,          \
        uint32_t rows_per_wg, uint32_t max_cnt, const ::ember::dev::Q8_1_Lds* gu_q8) {          \
        moe_down_t<GgmlType::TYPE>(s, slots, u_ids, u_off, u_slots, gu, mult, yslot, F, H,       \
                                   side_bk, u_base, grid_x, lanes, rows_per_wg, max_cnt, gu_q8); \
    }

#define EMBER_DEFINE_MOE_FUSED_PAIR(T_EXP, T_SHR)                                                \
    template <>                                                                                  \
    void moe_fused_decode_pair<GgmlType::T_EXP, GgmlType::T_SHR>(                                \
        rt::StreamHandle s, const MoESlot* slots, const int32_t* ids, const int32_t* u_ids,      \
        const int32_t* u_off, const int32_t* u_slots, const int32_t* m_order,                    \
        const ::ember::dev::Q8_1_Lds* x_q8, ::ember::dev::Q8_1_Lds* gu_q8, const float* mult,    \
        float* yslot, float* y, uint32_t M, uint32_t E, uint32_t k, uint32_t H, uint32_t F) {    \
        moe_fused_decode_t<GgmlType::T_EXP, GgmlType::T_SHR>(                                    \
            s, slots, ids, u_ids, u_off, u_slots, m_order, x_q8, gu_q8, mult, yslot, y, M, E, k, \
            H, F);                                                                               \
    }

} // namespace ember::kern::detail
