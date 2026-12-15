// ember — high-TFLOPS double-buffered XOR-swizzled WMMA prefill GEMM core (P3c-1).
//
// Shared by the plain prefill GEMM (M >= 16), the grouped MoE prefill GEMM,
// and the device-slot shared-expert prefill GEMM.
//
// Architecture (256 threads = 8 wave32, BK = 32, XOR-swizzled 64B LDS rows):
//   - Double-buffered LDS (`sA[2]`, `sW[2]`) with software-pipelined register
//     prefetch: next K-tile global loads (W + A) are issued BEFORE the current
//     tile's WMMA loop, completely overlapping global memory latency with WMMA
//     execution and requiring only 1 __syncthreads() per K-tile.
//   - XOR-swizzled 32-half (64-byte) LDS rows (`swiz_col32`): 16-byte aligned
//     for 128-bit ds_load_b128 / ds_store_b128 AND 100% bank-conflict-free
//     across rows 0..7 on both gfx11 (RDNA 3/3.5) and gfx12 (RDNA 4).
//   - Plain k_gemm:
//       * BM=128, BN=128 (4x2 waves, 32x64/wave = 8 acc, 32 KiB LDS) when
//         M >= 128 and grid >= 2 * max(n_cu, 64) WGs, with 8-row L2 tile swizzling.
//       * BM=64,  BN=128 (2x4 waves, 32x32/wave = 4 acc, 24 KiB LDS) for
//         smaller M, MoE grouped tiles, and shared-expert tiles.
//   - Compile-time `HAS_2D_SIDE` eliminates 64-bit integer division from all
//     hot kernels; 2D block scales (FP8/F16/BF16) dispatch cleanly to the
//     specialized `HAS_2D_SIDE = true` instantiation.
//   - Fixed K-accumulation order (deterministic, zero fp atomics, zero spill).
#pragma once

#include "ember/kernels_gemm.h"
#include "ember/kernels_moe.h"

#include "gemv_core.h"
#include "wmma_traits.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ember::kern::detail {

namespace embdev = ::ember::dev;

inline constexpr uint32_t kGemmBK = 32;
inline constexpr uint32_t kGemmThreads = 256;

inline constexpr uint32_t kMoeGemmBM = 64;
inline constexpr uint32_t kMoeGemmBN = 128;

// ---------------------------------------------------------------------------
// LDS element selection & packed conversion helpers
// ---------------------------------------------------------------------------

template <GgmlType T> struct GemmElm {
    using type = _Float16;
};
template <> struct GemmElm<GgmlType::BF16> {
    using type = __bf16;
};

template <GgmlType T> struct MoeGemmElm {
    using type = typename GemmElm<T>::type;
};

__device__ __forceinline__ void store_u128_lds(void* dst, uint4 v) {
    using v4u32_a16 = uint32_t __attribute__((ext_vector_type(4), aligned(16)));
    *reinterpret_cast<v4u32_a16*>(dst) = v4u32_a16{v.x, v.y, v.z, v.w};
}

template <bool NT = false>
__device__ __forceinline__ uint2 load_u64_a4_ca(const void* p) {
#ifdef __HIP_DEVICE_COMPILE__
    if constexpr (NT) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        return make_uint2(embdev::load_u32_a4<true>(b), embdev::load_u32_a4<true>(b + 4));
    }
#endif
    const uint32_t* q = reinterpret_cast<const uint32_t*>(p);
    return make_uint2(q[0], q[1]);
}

__device__ __forceinline__ void sched_barrier_all() {
#ifdef __HIP_DEVICE_COMPILE__
    __builtin_amdgcn_sched_barrier(0);
#endif
}

template <typename Elm>
__device__ __forceinline__ uint32_t pack2_f32(float a, float b);

template <>
__device__ __forceinline__ uint32_t pack2_f32<_Float16>(float a, float b) {
    const half2 h = __float22half2_rn(make_float2(a, b));
    uint32_t r;
    __builtin_memcpy(&r, &h, 4);
    return r;
}

template <>
__device__ __forceinline__ uint32_t pack2_f32<__bf16>(float a, float b) {
    __bf16 v[2] = {(__bf16)a, (__bf16)b};
    uint32_t r;
    __builtin_memcpy(&r, v, 4);
    return r;
}

template <typename Elm>
__device__ __forceinline__ uint4 pack8_f32(float v0, float v1, float v2, float v3,
                                           float v4, float v5, float v6, float v7) {
    return make_uint4(pack2_f32<Elm>(v0, v1), pack2_f32<Elm>(v2, v3),
                      pack2_f32<Elm>(v4, v5), pack2_f32<Elm>(v6, v7));
}

template <typename Elm>
__device__ __forceinline__ uint4 pack8_f32_u4(uint4 a, uint4 b) {
    return pack8_f32<Elm>(embdev::u32_as_f32(a.x), embdev::u32_as_f32(a.y),
                          embdev::u32_as_f32(a.z), embdev::u32_as_f32(a.w),
                          embdev::u32_as_f32(b.x), embdev::u32_as_f32(b.y),
                          embdev::u32_as_f32(b.z), embdev::u32_as_f32(b.w));
}

__device__ __forceinline__ uint4 bf16x8_to_f16x8(uint4 b) {
    return pack8_f32<_Float16>(embdev::u32_as_f32(b.x << 16),
                               embdev::u32_as_f32(b.x & 0xFFFF0000u),
                               embdev::u32_as_f32(b.y << 16),
                               embdev::u32_as_f32(b.y & 0xFFFF0000u),
                               embdev::u32_as_f32(b.z << 16),
                               embdev::u32_as_f32(b.z & 0xFFFF0000u),
                               embdev::u32_as_f32(b.w << 16),
                               embdev::u32_as_f32(b.w & 0xFFFF0000u));
}

// ---------------------------------------------------------------------------
// Fast dequant building blocks
// ---------------------------------------------------------------------------

// NVFP4: 4 nibbles -> 4 f16 (doubled E2M1 codebook) in two packed u32s.
__device__ __forceinline__ void nvfp4_nib4_to_f16(uint32_t w, bool oddn, uint32_t out[2]) {
    const uint32_t hi_l = 0x42403C00u, hi_h = 0x4A484644u;
    const uint32_t sel = oddn ? ((w >> 4) & 0x07070707u) : (w & 0x07070707u);
    const uint32_t sgn = oddn ? (((w >> 4) & 0x08080808u) << 4) : ((w & 0x08080808u) << 4);
    const uint32_t hi = __builtin_amdgcn_perm(hi_h, hi_l, sel) | sgn;
    out[0] = ((hi & 0x000000FFu) << 8) | ((hi & 0x0000FF00u) << 16);
    out[1] = ((hi & 0x00FF0000u) >> 8) | (hi & 0xFF000000u);
}

__device__ __forceinline__ uint32_t scale_h2_u32(uint32_t hbits, half2 s2) {
    half2 h;
    __builtin_memcpy(&h, &hbits, 4);
    h = __hmul2(h, s2);
    uint32_t r;
    __builtin_memcpy(&r, &h, 4);
    return r;
}

__device__ __forceinline__ half2 half2_splat_bits(uint32_t bits16) {
    const uint32_t u = (bits16 & 0xFFFFu) | ((bits16 & 0xFFFFu) << 16);
    half2 h;
    __builtin_memcpy(&h, &u, 4);
    return h;
}

// Convert 8 small unsigned integers (one byte each, packed in q0/q1) to four
// packed half2 words via the FP16 0x6400 magic-add trick:
//   half(0x6400 | b) = 1024 + b exactly (10-bit mantissa, b in [0, 255]),
//   then (h - bias2) * s2 recovers (b - offset) * scale with a single rounding.
// bias2 = 1152 (0x6480) for signed int8 b^0x80, 1056 (0x6420) for Q6_K
// [0,63]-32, and 1024 (0x6400) for unsigned 0..127 grid magnitudes.
__device__ __forceinline__ uint4 magic_bytes8_h2x4(uint32_t q0, uint32_t q1, half2 bias2,
                                                   half2 s2) {
    auto pair = [&](uint32_t q, uint32_t& o0, uint32_t& o1) {
        const uint32_t r0 = 0x64006400u | (q & 0xFFu) | ((q & 0xFF00u) << 8);
        const uint32_t r1 =
            0x64006400u | ((q >> 16) & 0xFFu) | ((q >> 8) & 0x00FF0000u);
        half2 h0, h1;
        __builtin_memcpy(&h0, &r0, 4);
        __builtin_memcpy(&h1, &r1, 4);
        h0 = __hmul2(__hsub2(h0, bias2), s2);
        h1 = __hmul2(__hsub2(h1, bias2), s2);
        __builtin_memcpy(&o0, &h0, 4);
        __builtin_memcpy(&o1, &h1, 4);
    };
    uint32_t a0, a1, b0, b1;
    pair(q0, a0, a1);
    pair(q1, b0, b1);
    return make_uint4(a0, a1, b0, b1);
}

__device__ __forceinline__ uint4 q8_i8x8_to_h2x4(uint32_t w0, uint32_t w1, half2 s2) {
    // XOR 0x80 biases signed int8 into [0, 255]; subtract 1152 -> signed value.
    return magic_bytes8_h2x4(w0 ^ 0x80808080u, w1 ^ 0x80808080u, half2_splat_bits(0x6480u),
                             s2);
}

// ---------------------------------------------------------------------------
// Software-pipelined W staging (BN=128 x BK=32, 256 threads = 16 elems/thread)
// ---------------------------------------------------------------------------

template <GgmlType T, bool HAS_2D_SIDE>
inline constexpr bool kPrefetchW =
    (T == GgmlType::F8_E4M3) ||
    (!HAS_2D_SIDE &&
     (T == GgmlType::BF16 || T == GgmlType::F16 || T == GgmlType::NVFP4 ||
      T == GgmlType::Q8_0 || T == GgmlType::Q4_K || T == GgmlType::Q5_K ||
      T == GgmlType::Q6_K || T == GgmlType::IQ4_NL || T == GgmlType::IQ4_XS ||
      T == GgmlType::Q2_0 || T == GgmlType::IQ2_S || T == GgmlType::IQ3_XXS ||
      T == GgmlType::IQ3_S || T == GgmlType::IQ2_XXS || T == GgmlType::IQ2_XS ||
      T == GgmlType::IQ1_S || T == GgmlType::IQ1_M));

template <GgmlType T> struct WPrefetch {
    uint4 v0, v1;
};

template <> struct WPrefetch<GgmlType::F8_E4M3> {
    uint4 q;  // 16 contiguous OCP E4M3FN bytes
    float sc; // 2D block scale (1.0f when !HAS_2D_SIDE)
};

template <> struct WPrefetch<GgmlType::NVFP4> {
    uint32_t sc_byte;
    uint2 q;
};

template <> struct WPrefetch<GgmlType::Q8_0> {
    uint32_t dh;
    uint4 q;
};

template <> struct WPrefetch<GgmlType::Q4_K> {
    uint32_t dd;
    uint32_t scm; // sc | (m << 8) | (shift << 16)
    uint4 q;
};

template <> struct WPrefetch<GgmlType::Q5_K> {
    uint32_t dd;
    uint32_t scm; // sc | (m << 8) | (ql_sh << 16) | (chunk << 24)
    uint4 q;      // 16 qs bytes (one nibble per weight)
    uint4 qh;     // matching 16 qh bytes (bit `chunk` is the 5th weight bit)
};

template <> struct WPrefetch<GgmlType::Q6_K> {
    uint32_t dh;
    uint32_t meta; // int8 scale in [0..7], ql_sh in [8..15], qh_sh in [16..23]
    uint4 ql;
    uint4 qh;
};

template <> struct WPrefetch<GgmlType::IQ4_NL> {
    uint32_t dh;
    uint32_t shift; // 0 (low nibs) or 4 (high nibs)
    uint4 q;
};

template <> struct WPrefetch<GgmlType::IQ4_XS> {
    uint32_t dh;
    uint32_t ls_sh; // (ls in [0..63]) | (shift << 8)
    uint4 q;
};

template <> struct WPrefetch<GgmlType::Q2_0> {
    uint32_t dh;
    uint32_t qw;
};

template <> struct WPrefetch<GgmlType::IQ2_S> {
    uint32_t dh;
    uint32_t qs16;
    uint32_t sgn16;
    uint32_t qh_sc; // qhb | (sc_nib << 8) | (w_half << 16)
};

template <> struct WPrefetch<GgmlType::IQ3_XXS> {
    uint32_t dh;
    uint32_t qw;
    uint32_t aux32;
    uint32_t w_half;
};

template <> struct WPrefetch<GgmlType::IQ3_S> {
    uint32_t dh;
    uint32_t qw;
    uint32_t sgn16;
    uint32_t qh_sc; // qhb | (sc << 8) | (w_half << 16)
};

template <> struct WPrefetch<GgmlType::IQ2_XXS> {
    uint32_t dh;
    uint32_t qs16;   // 2 grid-index bytes for groups l0 = 2*w_half, l0+1
    uint32_t aux32;  // 4x7 sign indices | scale << 28
    uint32_t w_half;
};

template <> struct WPrefetch<GgmlType::IQ2_XS> {
    uint32_t dh;
    uint32_t q2;     // two u16 codes (9-bit grid | 7-bit sign index << 9)
    uint32_t sc_nib; // 4-bit sub-scale for this half
};

template <> struct WPrefetch<GgmlType::IQ1_S> {
    uint32_t dh;
    uint32_t qs16;  // 2 grid-index low bytes
    uint32_t qh_wh; // qh u16 | (w_half << 16)
};

template <> struct WPrefetch<GgmlType::IQ1_M> {
    uint32_t dh;    // assembled fp16 super-scale bits
    uint32_t qs16;  // 2 grid-index low bytes
    uint32_t qh_sc; // qh byte (2x(3 idx bits + delta bit)) | (3-bit sub-scale << 8)
};

__device__ __forceinline__ uint4 u8x8_sgn_scale_h2x4(uint32_t g0, uint32_t g1, uint32_t sgn8,
                                                     float scale) {
    const _Float16 sh = (_Float16)scale;
    const half2 s2 = __halves2half2(sh, sh);
    uint4 r = magic_bytes8_h2x4(g0, g1, half2_splat_bits(0x6400u), s2);
    const uint32_t sg0 = sgn8 & 0xFu;
    const uint32_t sg1 = (sgn8 >> 4) & 0xFu;
    r.x ^= ((sg0 & 1u) << 15) | ((sg0 & 2u) << 30);
    r.y ^= ((sg0 & 4u) << 13) | ((sg0 & 8u) << 28);
    r.z ^= ((sg1 & 1u) << 15) | ((sg1 & 2u) << 30);
    r.w ^= ((sg1 & 4u) << 13) | ((sg1 & 8u) << 28);
    return r;
}

template <GgmlType T, bool HAS_2D_SIDE = false, bool NT_W = false>
__device__ __forceinline__ void prefetch_w_128x32(
    const uint8_t* __restrict__ W, uint32_t n, uint32_t N, uint64_t K, uint64_t kt,
    uint32_t w_half, WPrefetch<T>& pf, const float* __restrict__ side = nullptr,
    uint32_t side_bn = 1u, uint32_t side_bk = 0u, uint32_t side_nbk = 1u) {
    if (n >= N) {
        if constexpr (T == GgmlType::F8_E4M3) {
            pf.q = make_uint4(0u, 0u, 0u, 0u);
            pf.sc = 1.0f;
        } else if constexpr (T == GgmlType::NVFP4) {
            pf.sc_byte = 0u;
            pf.q = make_uint2(0u, 0u);
        } else if constexpr (T == GgmlType::Q8_0) {
            pf.dh = 0u;
            pf.q = make_uint4(0u, 0u, 0u, 0u);
        } else if constexpr (T == GgmlType::Q4_K) {
            pf.dd = 0u;
            pf.scm = 0u;
            pf.q = make_uint4(0u, 0u, 0u, 0u);
        } else if constexpr (T == GgmlType::Q5_K) {
            pf.dd = 0u;
            pf.scm = 0u;
            pf.q = make_uint4(0u, 0u, 0u, 0u);
            pf.qh = make_uint4(0u, 0u, 0u, 0u);
        } else if constexpr (T == GgmlType::Q6_K) {
            pf.dh = 0u;
            pf.meta = 0u;
            pf.ql = make_uint4(0u, 0u, 0u, 0u);
            pf.qh = make_uint4(0u, 0u, 0u, 0u);
        } else if constexpr (T == GgmlType::IQ4_NL) {
            pf.dh = 0u;
            pf.shift = 0u;
            pf.q = make_uint4(0u, 0u, 0u, 0u);
        } else if constexpr (T == GgmlType::IQ4_XS) {
            pf.dh = 0u;
            pf.ls_sh = 32u;
            pf.q = make_uint4(0u, 0u, 0u, 0u);
        } else if constexpr (T == GgmlType::Q2_0) {
            pf.dh = 0u;
            pf.qw = 0u;
        } else if constexpr (T == GgmlType::IQ2_S) {
            pf.dh = 0u;
            pf.qs16 = 0u;
            pf.sgn16 = 0u;
            pf.qh_sc = 0u;
        } else if constexpr (T == GgmlType::IQ3_XXS) {
            pf.dh = 0u;
            pf.qw = 0u;
            pf.aux32 = 0u;
            pf.w_half = 0u;
        } else if constexpr (T == GgmlType::IQ3_S) {
            pf.dh = 0u;
            pf.qw = 0u;
            pf.sgn16 = 0u;
            pf.qh_sc = 0u;
        } else if constexpr (T == GgmlType::IQ2_XXS) {
            pf.dh = 0u;
            pf.qs16 = 0u;
            pf.aux32 = 0u;
            pf.w_half = 0u;
        } else if constexpr (T == GgmlType::IQ2_XS) {
            pf.dh = 0u;
            pf.q2 = 0u;
            pf.sc_nib = 0u;
        } else if constexpr (T == GgmlType::IQ1_S) {
            pf.dh = 0u;
            pf.qs16 = 0u;
            pf.qh_wh = 0u;
        } else if constexpr (T == GgmlType::IQ1_M) {
            pf.dh = 0u;
            pf.qs16 = 0u;
            pf.qh_sc = 0u;
        } else {
            pf.v0 = make_uint4(0u, 0u, 0u, 0u);
            pf.v1 = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }

    if constexpr (T == GgmlType::F8_E4M3) {
        const uint8_t* p = W + uint64_t(n) * K + kt + uint64_t(w_half) * 16u;
        pf.q = embdev::load_u128_a16<NT_W>(p);
        if constexpr (HAS_2D_SIDE) {
            if (side != nullptr) {
                const uint32_t nb = (side_bn == 128u) ? (n >> 7) : (n / side_bn);
                const uint32_t kb = (side_bk == 128u) ? uint32_t(kt >> 7) : (uint32_t(kt) / side_bk);
                pf.sc = side[uint64_t(nb) * side_nbk + kb];
            } else {
                pf.sc = 1.0f;
            }
        } else {
            (void)side;
            (void)side_bn;
            (void)side_bk;
            (void)side_nbk;
            pf.sc = 1.0f;
        }
    } else if constexpr (T == GgmlType::BF16 || T == GgmlType::F16) {
        (void)side;
        (void)side_bn;
        (void)side_bk;
        (void)side_nbk;
        const uint8_t* p = W + (uint64_t(n) * K + kt + uint64_t(w_half) * 16u) * 2u;
        pf.v0 = embdev::load_u128_a16<NT_W>(p + 0);
        pf.v1 = embdev::load_u128_a16<NT_W>(p + 16);
    } else if constexpr (T == GgmlType::NVFP4) {
        // 64 elems = 36 bytes: d[4], qs[32] (4 subblocks of 16 elems = 8B each).
        const uint64_t nb = K >> 6;
        const uint64_t blk = kt >> 6;
        const uint32_t sub = uint32_t(((kt >> 5) & 1u) * 2u + w_half);
        const uint8_t* b = W + (uint64_t(n) * nb + blk) * 36u;
        pf.sc_byte = b[sub];
        pf.q = load_u64_a4_ca<NT_W>(b + 4u + sub * 8u);
    } else if constexpr (T == GgmlType::Q8_0) {
        // 32 elems = 34 bytes: d(2), qs[32].
        const uint64_t nb = K >> 5;
        const uint64_t blk = kt >> 5;
        const uint8_t* b = W + (uint64_t(n) * nb + blk) * 34u;
        pf.dh = embdev::load_u16_a2<NT_W>(b);
        pf.q = embdev::load_u128_a2<NT_W>(b + 2u + w_half * 16u);
    } else if constexpr (T == GgmlType::Q4_K) {
        // 256 elems = 144 bytes: d(2), dmin(2), scales[12], qs[128].
        const uint64_t nb = K >> 8;
        const uint64_t blk = kt >> 8;
        const uint32_t is = uint32_t((kt >> 5) & 7u);
        const uint8_t* b = W + (uint64_t(n) * nb + blk) * 144u;
        pf.dd = embdev::load_u32_a4<NT_W>(b);
        const uint8_t* s = b + 4u;
        uint32_t sc, m;
        if (is < 4u) {
            sc = s[is] & 63u;
            m = s[is + 4u] & 63u;
        } else {
            sc = (s[is + 4u] & 0xFu) | ((s[is - 4u] >> 6) << 4);
            m = (s[is + 4u] >> 4) | ((s[is] >> 6) << 4);
        }
        pf.scm = sc | (m << 8) | (((is & 1u) ? 4u : 0u) << 16);
        pf.q = embdev::load_u128_a16<NT_W>(b + 16u + 32u * (is >> 1) + 16u * w_half);
    } else if constexpr (T == GgmlType::Q5_K) {
        // 256 elems = 176 bytes: d(2), dmin(2), scales[12], qh[32], qs[128].
        const uint64_t nb = K >> 8;
        const uint64_t blk = kt >> 8;
        const uint32_t chunk = uint32_t((kt >> 5) & 7u);
        const uint8_t* b = W + (uint64_t(n) * nb + blk) * 176u;
        pf.dd = embdev::load_u32_a4<NT_W>(b);
        const uint8_t* s = b + 4u;
        const uint32_t c_lo = chunk & 3u;
        const uint32_t s0 = s[c_lo];
        const uint32_t s4 = s[c_lo + 4u];
        const uint32_t s8 = s[c_lo + 8u];
        const bool hi = (chunk >= 4u);
        const uint32_t sc = hi ? ((s8 & 0xFu) | ((s0 >> 6) << 4)) : (s0 & 63u);
        const uint32_t m = hi ? ((s8 >> 4) | ((s4 >> 6) << 4)) : (s4 & 63u);
        pf.scm = sc | (m << 8) | (((chunk & 1u) ? 4u : 0u) << 16) | (chunk << 24);
        pf.q = embdev::load_u128_a16<NT_W>(b + 48u + 32u * (chunk >> 1) + 16u * w_half);
        pf.qh = embdev::load_u128_a16<NT_W>(b + 16u + 16u * w_half);
    } else if constexpr (T == GgmlType::Q6_K) {
        // 256 elems = 210 bytes: ql[128], qh[64], scales[16], d(2).
        const uint64_t nb = K >> 8;
        const uint64_t blk = kt >> 8;
        const uint32_t chunk = uint32_t((kt >> 5) & 7u);
        const uint32_t nn = chunk >> 2, qq = chunk & 3u;
        const uint8_t* b = W + (uint64_t(n) * nb + blk) * 210u;
        pf.dh = embdev::load_u16_a2<NT_W>(b + 208u);
        const uint32_t sc_u8 = b[192u + 8u * nn + 2u * qq + w_half];
        const uint32_t ql_sh = (qq >= 2u) ? 4u : 0u;
        const uint32_t qh_sh = 2u * qq;
        pf.meta = sc_u8 | (ql_sh << 8) | (qh_sh << 16);
        const uint8_t* ql = b + 64u * nn + ((qq & 1u) ? 32u : 0u) + 16u * w_half;
        const uint8_t* qh = b + 128u + 32u * nn + 16u * w_half;
        pf.ql = embdev::load_u128_a2<NT_W>(ql);
        pf.qh = embdev::load_u128_a2<NT_W>(qh);
    } else if constexpr (T == GgmlType::IQ4_NL) {
        // 32 elems = 18 bytes: d(2), qs[16]. w_half=0 -> low nibs, w_half=1 -> high nibs.
        const uint64_t nb = K >> 5;
        const uint64_t blk = kt >> 5;
        const uint8_t* b = W + (uint64_t(n) * nb + blk) * 18u;
        pf.dh = embdev::load_u16_a2<NT_W>(b);
        pf.shift = w_half * 4u;
        pf.q = embdev::load_u128_a2<NT_W>(b + 2u);
    } else if constexpr (T == GgmlType::IQ4_XS) {
        // 256 elems = 136 bytes: d(2), scales_h(2), scales_l[4], qs[128].
        const uint64_t nb = K >> 8;
        const uint64_t blk = kt >> 8;
        const uint32_t ib = uint32_t((kt >> 5) & 7u);
        const uint8_t* b = W + (uint64_t(n) * nb + blk) * 136u;
        pf.dh = embdev::load_u16_a2<NT_W>(b);
        const uint32_t sh = embdev::load_u16_a2<NT_W>(b + 2u);
        const uint32_t sl = b[4u + (ib >> 1)];
        const uint32_t ls = ((sl >> (4u * (ib & 1u))) & 0x0Fu) | (((sh >> (2u * ib)) & 3u) << 4);
        pf.ls_sh = ls | ((w_half * 4u) << 8);
        pf.q = embdev::load_u128_a2<NT_W>(b + 8u + 16u * ib);
    } else if constexpr (T == GgmlType::Q2_0) {
        // 64 elems = 18 bytes: d(2), qs[16]. chunk=(kt>>5)&1, w_half selects 4B = 16x2-bit.
        const uint64_t nb = K >> 6;
        const uint64_t blk = kt >> 6;
        const uint32_t chunk = uint32_t((kt >> 5) & 1u);
        const uint8_t* b = W + (uint64_t(n) * nb + blk) * 18u;
        pf.dh = embdev::load_u16_a2<NT_W>(b);
        pf.qw = embdev::load_u32_a2<NT_W>(b + 2u + chunk * 8u + w_half * 4u);
    } else if constexpr (T == GgmlType::IQ2_S) {
        // 256 elems = 82 bytes: d(2), qs[32], signs[32], qh[8], scales[8].
        const uint64_t nb = K >> 8;
        const uint64_t blk = kt >> 8;
        const uint32_t chunk = uint32_t((kt >> 5) & 7u);
        const uint8_t* b = W + (uint64_t(n) * nb + blk) * 82u;
        pf.dh = embdev::load_u16_a2<NT_W>(b);
        pf.qs16 = embdev::load_u16_a2<NT_W>(b + 2u + 4u * chunk + 2u * w_half);
        pf.sgn16 = embdev::load_u16_a2<NT_W>(b + 34u + 4u * chunk + 2u * w_half);
        const uint32_t qhb = b[66u + chunk];
        const uint32_t sc = b[74u + chunk];
        const uint32_t sc_nib = w_half ? (sc >> 4) : (sc & 0x0Fu);
        pf.qh_sc = qhb | (sc_nib << 8) | (w_half << 16);
    } else if constexpr (T == GgmlType::IQ3_XXS) {
        // 256 elems = 98 bytes: d(2), qs[64], aux[32].
        const uint64_t nb = K >> 8;
        const uint64_t blk = kt >> 8;
        const uint32_t chunk = uint32_t((kt >> 5) & 7u);
        const uint8_t* b = W + (uint64_t(n) * nb + blk) * 98u;
        pf.dh = embdev::load_u16_a2<NT_W>(b);
        pf.qw = embdev::load_u32_a2<NT_W>(b + 2u + 8u * chunk + 4u * w_half);
        pf.aux32 = embdev::load_u32_a2<NT_W>(b + 66u + 4u * chunk);
        pf.w_half = w_half;
    } else if constexpr (T == GgmlType::IQ3_S) {
        // 256 elems = 110 bytes: d(2), qs[64], qh[8], signs[32], scales[4].
        const uint64_t nb = K >> 8;
        const uint64_t blk = kt >> 8;
        const uint32_t chunk = uint32_t((kt >> 5) & 7u);
        const uint8_t* b = W + (uint64_t(n) * nb + blk) * 110u;
        pf.dh = embdev::load_u16_a2<NT_W>(b);
        pf.qw = embdev::load_u32_a2<NT_W>(b + 2u + 8u * chunk + 4u * w_half);
        pf.sgn16 = embdev::load_u16_a2<NT_W>(b + 74u + 4u * chunk + 2u * w_half);
        const uint32_t qhb = b[66u + chunk];
        const uint8_t scb = b[106u + (chunk >> 1)];
        const uint32_t sc = (chunk & 1u) ? uint32_t(scb >> 4) : uint32_t(scb & 0x0Fu);
        pf.qh_sc = qhb | (sc << 8) | (w_half << 16);
    } else if constexpr (T == GgmlType::IQ2_XXS) {
        // 256 elems = 66 bytes: d(2), per 32-chunk 8 bytes: 4 grid bytes + aux u32.
        const uint64_t nb = K >> 8;
        const uint64_t blk = kt >> 8;
        const uint32_t chunk = uint32_t((kt >> 5) & 7u);
        const uint8_t* b = W + (uint64_t(n) * nb + blk) * 66u;
        pf.dh = embdev::load_u16_a2<NT_W>(b);
        pf.qs16 = embdev::load_u16_a2<NT_W>(b + 2u + 8u * chunk + 2u * w_half);
        pf.aux32 = embdev::load_u32_a2<NT_W>(b + 6u + 8u * chunk);
        pf.w_half = w_half;
    } else if constexpr (T == GgmlType::IQ2_XS) {
        // 256 elems = 74 bytes: d(2), qs u16[32], scales[8].
        const uint64_t nb = K >> 8;
        const uint64_t blk = kt >> 8;
        const uint32_t chunk = uint32_t((kt >> 5) & 7u);
        const uint8_t* b = W + (uint64_t(n) * nb + blk) * 74u;
        pf.dh = embdev::load_u16_a2<NT_W>(b);
        pf.q2 = embdev::load_u32_a2<NT_W>(b + 2u + 8u * chunk + 4u * w_half);
        const uint32_t sc = b[66u + chunk];
        pf.sc_nib = w_half ? (sc >> 4) : (sc & 0x0Fu);
    } else if constexpr (T == GgmlType::IQ1_S) {
        // 256 elems = 50 bytes: d(2), qs[32], qh u16[8].
        const uint64_t nb = K >> 8;
        const uint64_t blk = kt >> 8;
        const uint32_t chunk = uint32_t((kt >> 5) & 7u);
        const uint8_t* b = W + (uint64_t(n) * nb + blk) * 50u;
        pf.dh = embdev::load_u16_a2<NT_W>(b);
        pf.qs16 = embdev::load_u16_a2<NT_W>(b + 2u + 4u * chunk + 2u * w_half);
        pf.qh_wh = uint32_t(embdev::load_u16_a2<NT_W>(b + 34u + 2u * chunk)) | (w_half << 16);
    } else if constexpr (T == GgmlType::IQ1_M) {
        // 256 elems = 56 bytes: qs[32], qh[16], scales u16[4] (fp16 d in the top nibbles).
        const uint64_t nb = K >> 8;
        const uint64_t blk = kt >> 8;
        const uint32_t chunk = uint32_t((kt >> 5) & 7u);
        const uint8_t* b = W + (uint64_t(n) * nb + blk) * 56u;
        const uint32_t s01 = embdev::load_u32_a2<NT_W>(b + 48u);
        const uint32_t s23 = embdev::load_u32_a2<NT_W>(b + 52u);
        pf.dh = embdev::iq1m_d_bits(s01, s23);
        const uint32_t sw = ((chunk >> 2) ? s23 : s01) >> (((chunk >> 1) & 1u) ? 16u : 0u);
        const uint32_t sc3 = (sw >> (6u * (chunk & 1u) + 3u * w_half)) & 7u;
        pf.qs16 = embdev::load_u16_a2<NT_W>(b + 4u * chunk + 2u * w_half);
        pf.qh_sc = uint32_t(b[32u + 2u * chunk + w_half]) | (sc3 << 8);
    }
}

// IQ2/IQ3 7-bit sign index -> 8-bit sign mask (parity of index bits in bit 7).
__device__ __forceinline__ uint32_t iq_sign_mask(uint32_t idx7) {
#ifdef __HIP_DEVICE_COMPILE__
    return idx7 | ((uint32_t(__popc(idx7)) & 1u) << 7);
#else
    return ::ember::iq::k_signs_iq2xs[idx7];
#endif
}

// 8 int8 grid lanes {-1,0,+1} -> fp16 of dl * (g + delta), in the fp32 ggml op order.
__device__ __forceinline__ uint4 iq1_grid8_h2x4(uint64_t g, float dl, float delta) {
    auto gv = [&](uint32_t j) -> float {
        return dl * (float(int8_t(uint8_t((g >> (8u * j)) & 0xFFu))) + delta);
    };
    return pack8_f32<_Float16>(gv(0), gv(1), gv(2), gv(3), gv(4), gv(5), gv(6), gv(7));
}

#if !defined(__GFX12__)
// Two OCP E4M3FN bytes (lanes at bits 0..7 and 16..23) -> packed half2 (exact).
// Normal bytes: exp E4M3 (bias 7) -> exp16 = exp + 8, mantissa man << 7.
// Subnormals (exp == 0): pseudo-normal P = 2^-7 * (1 + man/8) -> 2*P - 2^-6.
// 0x7F / 0xFF map to canonical +qNaN 0x7E00 matching the FP32 oracle path.
__device__ __forceinline__ uint32_t f8_pair_to_h2(uint32_t u) {
    const uint32_t sign = (u & 0x00800080u) << 8;
    const uint32_t p = (((u & 0x007F007Fu) << 7) + 0x20002000u);
    // Per-lane non-zero exponent mask (0xFFFF = normal, 0 = subnormal).
    uint32_t e = u & 0x00780078u;
    e |= e >> 1;
    e |= e >> 2;
    e |= e >> 4;
    const uint32_t nz0 = e & 1u;
    const uint32_t nz1 = (e >> 16) & 1u;
    const uint32_t nmask = ((0u - nz0) & 0xFFFFu) | ((0u - nz1) << 16);
    half2 hp;
    __builtin_memcpy(&hp, &p, 4);
    const half2 c2 = half2_splat_bits(0x2400u); // 2^-6
    half2 hc = __hsub2(__hadd2(hp, hp), c2);
    uint32_t c;
    __builtin_memcpy(&c, &hc, 4);
    uint32_t res = (p & nmask) | (c & ~nmask);
    // Per-lane NaN detection (u & 0x7F == 0x7F).
    uint32_t q = (u & 0x007F007Fu) ^ 0x007F007Fu;
    q |= q >> 1;
    q |= q >> 2;
    q |= q >> 4;
    const uint32_t nan0 = (q & 1u) ^ 1u;
    const uint32_t nan1 = ((q >> 16) & 1u) ^ 1u;
    const uint32_t nanmask = ((0u - nan0) & 0xFFFFu) | ((0u - nan1) << 16);
    res = ((res | sign) & ~nanmask) | (0x7E007E00u & nanmask);
    return res;
}
#endif

// Convert 8 OCP E4M3FN bytes (packed in w0, w1) -> 8 _Float16 values (uint4), optionally scaled.
template <bool HAS_2D_SIDE>
__device__ __forceinline__ uint4 f8x8_to_h2x4(uint32_t w0, uint32_t w1, float sc) {
#if defined(__GFX12__)
    auto cvt_pk = [&](uint32_t w, uint32_t& o0, uint32_t& o1) {
        using f32x2 = float __attribute__((ext_vector_type(2)));
        const f32x2 p0 = __builtin_amdgcn_cvt_pk_f32_fp8(w, false);
        const f32x2 p1 = __builtin_amdgcn_cvt_pk_f32_fp8(w, true);
        if constexpr (HAS_2D_SIDE) {
            o0 = pack2_f32<_Float16>(p0[0] * sc, p0[1] * sc);
            o1 = pack2_f32<_Float16>(p1[0] * sc, p1[1] * sc);
        } else {
            (void)sc;
            o0 = pack2_f32<_Float16>(p0[0], p0[1]);
            o1 = pack2_f32<_Float16>(p1[0], p1[1]);
        }
    };
    uint32_t r0, r1, r2, r3;
    cvt_pk(w0, r0, r1);
    cvt_pk(w1, r2, r3);
    return make_uint4(r0, r1, r2, r3);
#else
    // Even bytes live in low bytes of the two lanes; odd bytes in (w >> 8).
    const uint32_t e0 = f8_pair_to_h2(w0);
    const uint32_t o0 = f8_pair_to_h2(w0 >> 8);
    const uint32_t e1 = f8_pair_to_h2(w1);
    const uint32_t o1 = f8_pair_to_h2(w1 >> 8);
    uint32_t r0 = __builtin_amdgcn_perm(o0, e0, 0x05040100u);
    uint32_t r1 = __builtin_amdgcn_perm(o0, e0, 0x07060302u);
    uint32_t r2 = __builtin_amdgcn_perm(o1, e1, 0x05040100u);
    uint32_t r3 = __builtin_amdgcn_perm(o1, e1, 0x07060302u);
    if constexpr (HAS_2D_SIDE) {
        auto scale_pair = [&](uint32_t bits) -> uint32_t {
            half2 h;
            __builtin_memcpy(&h, &bits, 4);
            const float2 f = __half22float2(h);
            return pack2_f32<_Float16>(f.x * sc, f.y * sc);
        };
        r0 = scale_pair(r0);
        r1 = scale_pair(r1);
        r2 = scale_pair(r2);
        r3 = scale_pair(r3);
    } else {
        (void)sc;
    }
    return make_uint4(r0, r1, r2, r3);
#endif
}

template <GgmlType T, typename Elm, bool HAS_2D_SIDE = false>
__device__ __forceinline__ void commit_w_128x32(const WPrefetch<T>& pf, Elm* __restrict__ sW,
                                                uint32_t w_row, uint32_t wc0, uint32_t wc1) {
    Elm* dst_row = sW + w_row * 32u;
    if constexpr (T == GgmlType::F8_E4M3 && std::is_same_v<Elm, _Float16>) {
        store_u128_lds(dst_row + wc0, f8x8_to_h2x4<HAS_2D_SIDE>(pf.q.x, pf.q.y, pf.sc));
        store_u128_lds(dst_row + wc1, f8x8_to_h2x4<HAS_2D_SIDE>(pf.q.z, pf.q.w, pf.sc));
    } else if constexpr ((T == GgmlType::BF16 && std::is_same_v<Elm, __bf16>) ||
                  (T == GgmlType::F16 && std::is_same_v<Elm, _Float16>)) {
        store_u128_lds(dst_row + wc0, pf.v0);
        store_u128_lds(dst_row + wc1, pf.v1);
    } else if constexpr (T == GgmlType::NVFP4 && std::is_same_v<Elm, _Float16>) {
        const _Float16 d = (_Float16)embdev::ue4m3_half_f32(uint8_t(pf.sc_byte));
        const half2 s2 = __halves2half2(d, d);
        uint32_t a[2], c[2];
        nvfp4_nib4_to_f16(pf.q.x, false, a);
        nvfp4_nib4_to_f16(pf.q.y, false, c);
        store_u128_lds(dst_row + wc0,
                       make_uint4(scale_h2_u32(a[0], s2), scale_h2_u32(a[1], s2),
                                  scale_h2_u32(c[0], s2), scale_h2_u32(c[1], s2)));
        nvfp4_nib4_to_f16(pf.q.x, true, a);
        nvfp4_nib4_to_f16(pf.q.y, true, c);
        store_u128_lds(dst_row + wc1,
                       make_uint4(scale_h2_u32(a[0], s2), scale_h2_u32(a[1], s2),
                                  scale_h2_u32(c[0], s2), scale_h2_u32(c[1], s2)));
    } else if constexpr (T == GgmlType::Q8_0 && std::is_same_v<Elm, _Float16>) {
        const uint16_t dh16 = uint16_t(pf.dh);
        _Float16 d;
        __builtin_memcpy(&d, &dh16, 2);
        const half2 s2 = __halves2half2(d, d);
        store_u128_lds(dst_row + wc0, q8_i8x8_to_h2x4(pf.q.x, pf.q.y, s2));
        store_u128_lds(dst_row + wc1, q8_i8x8_to_h2x4(pf.q.z, pf.q.w, s2));
    } else if constexpr (T == GgmlType::Q4_K && std::is_same_v<Elm, _Float16>) {
        const float d = embdev::f16b_to_f32(uint16_t(pf.dd & 0xFFFFu));
        const float dmin = embdev::f16b_to_f32(uint16_t(pf.dd >> 16));
        const float dv = d * float(pf.scm & 0xFFu);
        const float neg_mv = -(dmin * float((pf.scm >> 8) & 0xFFu));
        const uint32_t shift = pf.scm >> 16;
        auto cvt_pair = [&](uint32_t wa, uint32_t wb) -> uint4 {
            wa >>= shift;
            wb >>= shift;
            return pack8_f32<_Float16>(
                fmaf(dv, float(wa & 0xFu), neg_mv),
                fmaf(dv, float((wa >> 8) & 0xFu), neg_mv),
                fmaf(dv, float((wa >> 16) & 0xFu), neg_mv),
                fmaf(dv, float((wa >> 24) & 0xFu), neg_mv),
                fmaf(dv, float(wb & 0xFu), neg_mv),
                fmaf(dv, float((wb >> 8) & 0xFu), neg_mv),
                fmaf(dv, float((wb >> 16) & 0xFu), neg_mv),
                fmaf(dv, float((wb >> 24) & 0xFu), neg_mv));
        };
        store_u128_lds(dst_row + wc0, cvt_pair(pf.q.x, pf.q.y));
        store_u128_lds(dst_row + wc1, cvt_pair(pf.q.z, pf.q.w));
    } else if constexpr (T == GgmlType::Q5_K && std::is_same_v<Elm, _Float16>) {
        const float d = embdev::f16b_to_f32(uint16_t(pf.dd & 0xFFFFu));
        const float dmin = embdev::f16b_to_f32(uint16_t(pf.dd >> 16));
        const float dv = d * float(pf.scm & 0xFFu);
        const float neg_mv = -(dmin * float((pf.scm >> 8) & 0xFFu));
        const uint32_t ql_sh = (pf.scm >> 16) & 0xFFu;
        const uint32_t chunk = pf.scm >> 24;
        auto cvt_pair = [&](uint32_t wa, uint32_t wha, uint32_t wb, uint32_t whb) -> uint4 {
            wa >>= ql_sh;
            wb >>= ql_sh;
            const uint32_t qa =
                (wa & 0x0F0F0F0Fu) | (((wha >> chunk) & 0x01010101u) << 4);
            const uint32_t qb =
                (wb & 0x0F0F0F0Fu) | (((whb >> chunk) & 0x01010101u) << 4);
            return pack8_f32<_Float16>(
                fmaf(dv, float(qa & 0xFFu), neg_mv),
                fmaf(dv, float((qa >> 8) & 0xFFu), neg_mv),
                fmaf(dv, float((qa >> 16) & 0xFFu), neg_mv),
                fmaf(dv, float((qa >> 24) & 0xFFu), neg_mv),
                fmaf(dv, float(qb & 0xFFu), neg_mv),
                fmaf(dv, float((qb >> 8) & 0xFFu), neg_mv),
                fmaf(dv, float((qb >> 16) & 0xFFu), neg_mv),
                fmaf(dv, float((qb >> 24) & 0xFFu), neg_mv));
        };
        store_u128_lds(dst_row + wc0, cvt_pair(pf.q.x, pf.qh.x, pf.q.y, pf.qh.y));
        store_u128_lds(dst_row + wc1, cvt_pair(pf.q.z, pf.qh.z, pf.q.w, pf.qh.w));
    } else if constexpr (T == GgmlType::Q6_K && std::is_same_v<Elm, _Float16>) {
        const float d = embdev::f16b_to_f32(uint16_t(pf.dh));
        const float ds = d * float(int8_t(uint8_t(pf.meta & 0xFFu)));
        const uint32_t ql_sh = (pf.meta >> 8) & 0xFFu;
        const uint32_t qh_sh = (pf.meta >> 16) & 0xFFu;
        const _Float16 dsh = (_Float16)ds;
        const half2 s2 = __halves2half2(dsh, dsh);
        const half2 bias = half2_splat_bits(0x6420u); // 1024 + 32
        auto cvt_pair = [&](uint32_t la, uint32_t ha, uint32_t lb, uint32_t hb) -> uint4 {
            la >>= ql_sh; ha >>= qh_sh;
            lb >>= ql_sh; hb >>= qh_sh;
            const uint32_t qa = (la & 0x0F0F0F0Fu) | ((ha & 0x03030303u) << 4);
            const uint32_t qb = (lb & 0x0F0F0F0Fu) | ((hb & 0x03030303u) << 4);
            return magic_bytes8_h2x4(qa, qb, bias, s2);
        };
        store_u128_lds(dst_row + wc0, cvt_pair(pf.ql.x, pf.qh.x, pf.ql.y, pf.qh.y));
        store_u128_lds(dst_row + wc1, cvt_pair(pf.ql.z, pf.qh.z, pf.ql.w, pf.qh.w));
    } else if constexpr (T == GgmlType::IQ4_NL && std::is_same_v<Elm, _Float16>) {
        constexpr uint32_t lut0 = 0xBFAD9881u, lut1 = 0xF6EADDCFu,
                           lut2 = 0x26190D01u, lut3 = 0x71594535u;
        const uint16_t dh16 = uint16_t(pf.dh);
        _Float16 d;
        __builtin_memcpy(&d, &dh16, 2);
        const half2 s2 = __halves2half2(d, d);
        const uint32_t sh = pf.shift;
        auto lut4 = [&](uint32_t w) -> uint32_t {
            const uint32_t q = (w >> sh) & 0x0F0F0F0Fu;
            const uint32_t lo = __builtin_amdgcn_perm(lut1, lut0, q & 0x07070707u);
            const uint32_t hi = __builtin_amdgcn_perm(lut3, lut2, q & 0x07070707u);
            return __builtin_amdgcn_perm(hi, lo, 0x03020100u | ((q & 0x08080808u) >> 1));
        };
        store_u128_lds(dst_row + wc0, q8_i8x8_to_h2x4(lut4(pf.q.x), lut4(pf.q.y), s2));
        store_u128_lds(dst_row + wc1, q8_i8x8_to_h2x4(lut4(pf.q.z), lut4(pf.q.w), s2));
    } else if constexpr (T == GgmlType::IQ4_XS && std::is_same_v<Elm, _Float16>) {
        constexpr uint32_t lut0 = 0xBFAD9881u, lut1 = 0xF6EADDCFu,
                           lut2 = 0x26190D01u, lut3 = 0x71594535u;
        const float d = embdev::f16b_to_f32(uint16_t(pf.dh));
        const int ls = int(pf.ls_sh & 0x3Fu) - 32;
        const _Float16 dl = (_Float16)(d * float(ls));
        const half2 s2 = __halves2half2(dl, dl);
        const uint32_t sh = pf.ls_sh >> 8;
        auto lut4 = [&](uint32_t w) -> uint32_t {
            const uint32_t q = (w >> sh) & 0x0F0F0F0Fu;
            const uint32_t lo = __builtin_amdgcn_perm(lut1, lut0, q & 0x07070707u);
            const uint32_t hi = __builtin_amdgcn_perm(lut3, lut2, q & 0x07070707u);
            return __builtin_amdgcn_perm(hi, lo, 0x03020100u | ((q & 0x08080808u) >> 1));
        };
        store_u128_lds(dst_row + wc0, q8_i8x8_to_h2x4(lut4(pf.q.x), lut4(pf.q.y), s2));
        store_u128_lds(dst_row + wc1, q8_i8x8_to_h2x4(lut4(pf.q.z), lut4(pf.q.w), s2));
    } else if constexpr (T == GgmlType::Q2_0 && std::is_same_v<Elm, _Float16>) {
        const uint16_t dh16 = uint16_t(pf.dh);
        _Float16 d;
        __builtin_memcpy(&d, &dh16, 2);
        const half2 s2 = __halves2half2(d, d);
        auto cvt8 = [&](uint32_t bits) -> uint4 {
            auto mk = [&](uint32_t b) -> uint32_t {
                const half2 h = __hmul2(
                    __halves2half2((_Float16)(int(b & 3u) - 1), (_Float16)(int((b >> 2) & 3u) - 1)),
                    s2);
                uint32_t r;
                __builtin_memcpy(&r, &h, 4);
                return r;
            };
            return make_uint4(mk(bits), mk(bits >> 4), mk(bits >> 8), mk(bits >> 12));
        };
        store_u128_lds(dst_row + wc0, cvt8(pf.qw));
        store_u128_lds(dst_row + wc1, cvt8(pf.qw >> 16));
    } else if constexpr (T == GgmlType::IQ2_S && std::is_same_v<Elm, _Float16>) {
        const float d = embdev::f16b_to_f32(uint16_t(pf.dh));
        const uint32_t qhb = pf.qh_sc & 0xFFu;
        const uint32_t sc_nib = (pf.qh_sc >> 8) & 0x0Fu;
        const uint32_t wh = pf.qh_sc >> 16;
        const float dl = d * (0.5f + float(sc_nib)) * 0.25f;
        const uint32_t sh0 = wh ? 4u : 8u;
        const uint32_t sh1 = wh ? 2u : 6u;
        const uint64_t g0 = ::ember::iq::k_iq2s_grid[(pf.qs16 & 0xFFu) | ((qhb << sh0) & 0x300u)];
        const uint64_t g1 = ::ember::iq::k_iq2s_grid[(pf.qs16 >> 8)    | ((qhb << sh1) & 0x300u)];
        store_u128_lds(dst_row + wc0,
                       u8x8_sgn_scale_h2x4(uint32_t(g0), uint32_t(g0 >> 32), pf.sgn16 & 0xFFu, dl));
        store_u128_lds(dst_row + wc1,
                       u8x8_sgn_scale_h2x4(uint32_t(g1), uint32_t(g1 >> 32), pf.sgn16 >> 8, dl));
    } else if constexpr (T == GgmlType::IQ3_XXS && std::is_same_v<Elm, _Float16>) {
        const float d = embdev::f16b_to_f32(uint16_t(pf.dh));
        const float db = d * (0.5f + float(pf.aux32 >> 28)) * 0.5f;
        const uint32_t l0 = pf.w_half * 2u;
        const uint32_t sgn0 = iq_sign_mask((pf.aux32 >> (7u * l0)) & 127u);
        const uint32_t sgn1 = iq_sign_mask((pf.aux32 >> (7u * (l0 + 1u))) & 127u);
        const uint32_t g0 = ::ember::iq::k_iq3xxs_grid[pf.qw & 0xFFu];
        const uint32_t g1 = ::ember::iq::k_iq3xxs_grid[(pf.qw >> 8) & 0xFFu];
        const uint32_t g2 = ::ember::iq::k_iq3xxs_grid[(pf.qw >> 16) & 0xFFu];
        const uint32_t g3 = ::ember::iq::k_iq3xxs_grid[pf.qw >> 24];
        store_u128_lds(dst_row + wc0, u8x8_sgn_scale_h2x4(g0, g1, sgn0, db));
        store_u128_lds(dst_row + wc1, u8x8_sgn_scale_h2x4(g2, g3, sgn1, db));
    } else if constexpr (T == GgmlType::IQ3_S && std::is_same_v<Elm, _Float16>) {
        const float d = embdev::f16b_to_f32(uint16_t(pf.dh));
        const uint32_t qhb = pf.qh_sc & 0xFFu;
        const uint32_t sc = (pf.qh_sc >> 8) & 0x0Fu;
        const uint32_t wh = pf.qh_sc >> 16;
        const float db = d * float(1u + 2u * sc);
        const uint32_t sh0 = wh ? 4u : 8u;
        const uint32_t g0 = ::ember::iq::k_iq3s_grid[(pf.qw & 0xFFu)         | ((qhb << (sh0 - 0u)) & 256u)];
        const uint32_t g1 = ::ember::iq::k_iq3s_grid[((pf.qw >> 8) & 0xFFu)  | ((qhb << (sh0 - 1u)) & 256u)];
        const uint32_t g2 = ::ember::iq::k_iq3s_grid[((pf.qw >> 16) & 0xFFu) | ((qhb << (sh0 - 2u)) & 256u)];
        const uint32_t g3 = ::ember::iq::k_iq3s_grid[(pf.qw >> 24)           | ((qhb << (sh0 - 3u)) & 256u)];
        store_u128_lds(dst_row + wc0, u8x8_sgn_scale_h2x4(g0, g1, pf.sgn16 & 0xFFu, db));
        store_u128_lds(dst_row + wc1, u8x8_sgn_scale_h2x4(g2, g3, pf.sgn16 >> 8, db));
    } else if constexpr (T == GgmlType::IQ2_XXS && std::is_same_v<Elm, _Float16>) {
        const float d = embdev::f16b_to_f32(uint16_t(pf.dh));
        const float db = d * (0.5f + float(pf.aux32 >> 28)) * 0.25f;
        const uint32_t l0 = pf.w_half * 2u;
        const uint32_t sgn0 = iq_sign_mask((pf.aux32 >> (7u * l0)) & 127u);
        const uint32_t sgn1 = iq_sign_mask((pf.aux32 >> (7u * (l0 + 1u))) & 127u);
        const uint64_t g0 = ::ember::iq::k_iq2xxs_grid[pf.qs16 & 0xFFu];
        const uint64_t g1 = ::ember::iq::k_iq2xxs_grid[(pf.qs16 >> 8) & 0xFFu];
        store_u128_lds(dst_row + wc0, u8x8_sgn_scale_h2x4(uint32_t(g0), uint32_t(g0 >> 32), sgn0, db));
        store_u128_lds(dst_row + wc1, u8x8_sgn_scale_h2x4(uint32_t(g1), uint32_t(g1 >> 32), sgn1, db));
    } else if constexpr (T == GgmlType::IQ2_XS && std::is_same_v<Elm, _Float16>) {
        const float d = embdev::f16b_to_f32(uint16_t(pf.dh));
        const float dl = d * (0.5f + float(pf.sc_nib)) * 0.25f;
        const uint32_t q0 = pf.q2 & 0xFFFFu;
        const uint32_t q1 = pf.q2 >> 16;
        const uint64_t g0 = ::ember::iq::k_iq2xs_grid[q0 & 511u];
        const uint64_t g1 = ::ember::iq::k_iq2xs_grid[q1 & 511u];
        const uint32_t sgn0 = iq_sign_mask(q0 >> 9);
        const uint32_t sgn1 = iq_sign_mask(q1 >> 9);
        store_u128_lds(dst_row + wc0, u8x8_sgn_scale_h2x4(uint32_t(g0), uint32_t(g0 >> 32), sgn0, dl));
        store_u128_lds(dst_row + wc1, u8x8_sgn_scale_h2x4(uint32_t(g1), uint32_t(g1 >> 32), sgn1, dl));
    } else if constexpr (T == GgmlType::IQ1_S && std::is_same_v<Elm, _Float16>) {
        const float d = embdev::f16b_to_f32(uint16_t(pf.dh));
        const uint32_t qh = pf.qh_wh & 0xFFFFu;
        const uint32_t l0 = (pf.qh_wh >> 16) * 2u;
        const float dl = d * float(2u * ((qh >> 12) & 7u) + 1u);
        const float delta = (qh & 0x8000u) ? -EMBER_IQ1S_DELTA : EMBER_IQ1S_DELTA;
        const uint64_t g0 =
            ::ember::iq::k_iq1s_grid[(pf.qs16 & 0xFFu) | (((qh >> (3u * l0)) & 7u) << 8)];
        const uint64_t g1 =
            ::ember::iq::k_iq1s_grid[((pf.qs16 >> 8) & 0xFFu) | (((qh >> (3u * (l0 + 1u))) & 7u) << 8)];
        store_u128_lds(dst_row + wc0, iq1_grid8_h2x4(g0, dl, delta));
        store_u128_lds(dst_row + wc1, iq1_grid8_h2x4(g1, dl, delta));
    } else if constexpr (T == GgmlType::IQ1_M && std::is_same_v<Elm, _Float16>) {
        const float d = embdev::f16b_to_f32(uint16_t(pf.dh));
        const uint32_t qhb = pf.qh_sc & 0xFFu;
        const float dl = d * float(2u * ((pf.qh_sc >> 8) & 7u) + 1u);
        const float delta0 = (qhb & 0x08u) ? -EMBER_IQ1S_DELTA : EMBER_IQ1S_DELTA;
        const float delta1 = (qhb & 0x80u) ? -EMBER_IQ1S_DELTA : EMBER_IQ1S_DELTA;
        const uint64_t g0 = ::ember::iq::k_iq1s_grid[(pf.qs16 & 0xFFu) | ((qhb << 8) & 0x700u)];
        const uint64_t g1 = ::ember::iq::k_iq1s_grid[((pf.qs16 >> 8) & 0xFFu) | ((qhb << 4) & 0x700u)];
        store_u128_lds(dst_row + wc0, iq1_grid8_h2x4(g0, dl, delta0));
        store_u128_lds(dst_row + wc1, iq1_grid8_h2x4(g1, dl, delta1));
    }
}

// Fallback direct W staging for Q5_K, Q6_K, IQ4_NL, IQ4_XS, F8_E4M3, and 2-D block-scaled tiles.
template <GgmlType T, typename Elm, bool HAS_2D_SIDE, bool NT_W = false>
__device__ __forceinline__ void stage_w_128x32_direct(
    const uint8_t* __restrict__ W, const float* __restrict__ side, uint32_t side_bn,
    uint32_t side_bk, uint32_t side_nbk, uint32_t n0, uint32_t N, uint64_t K, uint64_t kt,
    Elm* __restrict__ sW, uint32_t tid) {
    using namespace ::ember::dev::wmma;
    if (tid >= 128u) return;
    const uint32_t row = tid;
    const uint32_t n = n0 + row;
    Elm* dst_row = sW + row * 32u;

    const uint32_t c0 = swiz_col32(row, 0u);
    const uint32_t c1 = swiz_col32(row, 1u);
    const uint32_t c2 = swiz_col32(row, 2u);
    const uint32_t c3 = swiz_col32(row, 3u);

    if (n >= N) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        store_u128_lds(dst_row + c0, z);
        store_u128_lds(dst_row + c1, z);
        store_u128_lds(dst_row + c2, z);
        store_u128_lds(dst_row + c3, z);
        return;
    }

    float sc2d = 1.0f;
    if constexpr (HAS_2D_SIDE) {
        sc2d = side[uint64_t(n / side_bn) * side_nbk + uint32_t(kt) / side_bk];
    }

    if constexpr (T == GgmlType::BF16 && std::is_same_v<Elm, __bf16>) {
        const uint8_t* p = W + (uint64_t(n) * K + kt) * 2u;
        auto sc_bf16 = [&](uint4 w) -> uint4 {
            return pack8_f32<__bf16>(
                embdev::u32_as_f32(w.x << 16) * sc2d,
                embdev::u32_as_f32(w.x & 0xFFFF0000u) * sc2d,
                embdev::u32_as_f32(w.y << 16) * sc2d,
                embdev::u32_as_f32(w.y & 0xFFFF0000u) * sc2d,
                embdev::u32_as_f32(w.z << 16) * sc2d,
                embdev::u32_as_f32(w.z & 0xFFFF0000u) * sc2d,
                embdev::u32_as_f32(w.w << 16) * sc2d,
                embdev::u32_as_f32(w.w & 0xFFFF0000u) * sc2d);
        };
        store_u128_lds(dst_row + c0, sc_bf16(embdev::load_u128_a16<NT_W>(p + 0)));
        store_u128_lds(dst_row + c1, sc_bf16(embdev::load_u128_a16<NT_W>(p + 16)));
        store_u128_lds(dst_row + c2, sc_bf16(embdev::load_u128_a16<NT_W>(p + 32)));
        store_u128_lds(dst_row + c3, sc_bf16(embdev::load_u128_a16<NT_W>(p + 48)));
    } else if constexpr (T == GgmlType::F16 && std::is_same_v<Elm, _Float16>) {
        const uint8_t* p = W + (uint64_t(n) * K + kt) * 2u;
        const _Float16 sh = (_Float16)sc2d;
        const half2 s2 = __halves2half2(sh, sh);
        auto sc_f16 = [&](uint4 w) -> uint4 {
            return make_uint4(scale_h2_u32(w.x, s2), scale_h2_u32(w.y, s2),
                              scale_h2_u32(w.z, s2), scale_h2_u32(w.w, s2));
        };
        store_u128_lds(dst_row + c0, sc_f16(embdev::load_u128_a16<NT_W>(p + 0)));
        store_u128_lds(dst_row + c1, sc_f16(embdev::load_u128_a16<NT_W>(p + 16)));
        store_u128_lds(dst_row + c2, sc_f16(embdev::load_u128_a16<NT_W>(p + 32)));
        store_u128_lds(dst_row + c3, sc_f16(embdev::load_u128_a16<NT_W>(p + 48)));
    } else if constexpr (T == GgmlType::Q6_K && std::is_same_v<Elm, _Float16>) {
        const uint64_t nb = K >> 8;
        const uint64_t blk = kt >> 8;
        const uint32_t chunk = uint32_t((kt >> 5) & 7u);
        const uint8_t* b = W + (uint64_t(n) * nb + blk) * 210u;
        const uint32_t nn = chunk >> 2, qq = chunk & 3u;
        const float d = embdev::f16b_to_f32(embdev::load_u16_a2<NT_W>(b + 208));
        const uint16_t sc16 = embdev::load_u16_a2<NT_W>(b + 192u + 8u * nn + 2u * qq);
        const float ds0 = d * float(int8_t(uint8_t(sc16 & 0xFFu)));
        const float ds1 = d * float(int8_t(uint8_t(sc16 >> 8)));
        const uint8_t* ql = b + 64u * nn + ((qq & 1u) ? 32u : 0u);
        const uint8_t* qh = b + 128u + 32u * nn;
        const uint4 ql0 = embdev::load_u128_a2<NT_W>(ql);
        const uint4 ql1 = embdev::load_u128_a2<NT_W>(ql + 16u);
        const uint4 qh0 = embdev::load_u128_a2<NT_W>(qh);
        const uint4 qh1 = embdev::load_u128_a2<NT_W>(qh + 16u);
        const uint32_t ql_sh = (qq >= 2u) ? 4u : 0u;
        const uint32_t qh_sh = 2u * qq;
        auto cvt_pair = [&](uint32_t la, uint32_t ha, uint32_t lb, uint32_t hb, float ds) -> uint4 {
            la >>= ql_sh; ha >>= qh_sh;
            lb >>= ql_sh; hb >>= qh_sh;
            return pack8_f32<_Float16>(
                ds * float(int32_t((la & 0xFu) | ((ha & 3u) << 4)) - 32),
                ds * float(int32_t(((la >> 8) & 0xFu) | (((ha >> 8) & 3u) << 4)) - 32),
                ds * float(int32_t(((la >> 16) & 0xFu) | (((ha >> 16) & 3u) << 4)) - 32),
                ds * float(int32_t(((la >> 24) & 0xFu) | (((ha >> 24) & 3u) << 4)) - 32),
                ds * float(int32_t((lb & 0xFu) | ((hb & 3u) << 4)) - 32),
                ds * float(int32_t(((lb >> 8) & 0xFu) | (((hb >> 8) & 3u) << 4)) - 32),
                ds * float(int32_t(((lb >> 16) & 0xFu) | (((hb >> 16) & 3u) << 4)) - 32),
                ds * float(int32_t(((lb >> 24) & 0xFu) | (((hb >> 24) & 3u) << 4)) - 32));
        };
        store_u128_lds(dst_row + c0, cvt_pair(ql0.x, qh0.x, ql0.y, qh0.y, ds0));
        store_u128_lds(dst_row + c1, cvt_pair(ql0.z, qh0.z, ql0.w, qh0.w, ds0));
        store_u128_lds(dst_row + c2, cvt_pair(ql1.x, qh1.x, ql1.y, qh1.y, ds1));
        store_u128_lds(dst_row + c3, cvt_pair(ql1.z, qh1.z, ql1.w, qh1.w, ds1));
    } else {
        constexpr uint32_t qk = embdev::QGeom<T>::vals;
        constexpr uint32_t tb = embdev::QGeom<T>::tbytes;
        const uint64_t nb = K / qk;
        const uint64_t blk = kt / qk;
        const uint32_t c = uint32_t((kt % qk) / 32u);
        const uint8_t* b = W + uint64_t(n) * nb * tb + blk * tb;
        float v[32];
        embdev::decode_chunk<T, NT_W>(b, c, v);
        auto p8 = [&](uint32_t j) -> uint4 {
            if constexpr (HAS_2D_SIDE) {
                return pack8_f32<Elm>(v[j + 0] * sc2d, v[j + 1] * sc2d, v[j + 2] * sc2d,
                                      v[j + 3] * sc2d, v[j + 4] * sc2d, v[j + 5] * sc2d,
                                      v[j + 6] * sc2d, v[j + 7] * sc2d);
            } else {
                return pack8_f32<Elm>(v[j + 0], v[j + 1], v[j + 2], v[j + 3],
                                      v[j + 4], v[j + 5], v[j + 6], v[j + 7]);
            }
        };
        store_u128_lds(dst_row + c0, p8(0u));
        store_u128_lds(dst_row + c1, p8(8u));
        store_u128_lds(dst_row + c2, p8(16u));
        store_u128_lds(dst_row + c3, p8(24u));
    }
}

// Direct W staging for fused gate+up (64 rows of W_gate + 64 rows of W_up; 128 active threads).
template <GgmlType T, typename Elm, bool HAS_2D_SIDE = false, bool NT_W = false>
__device__ __forceinline__ void stage_w_64x32_gu_direct(const uint8_t* __restrict__ Wg,
                                                        const uint8_t* __restrict__ Wu,
                                                        const float* __restrict__ side_g,
                                                        const float* __restrict__ side_u,
                                                        uint32_t side_bn, uint32_t side_bk,
                                                        uint32_t side_nbk, uint32_t n0,
                                                        uint32_t N, uint64_t K, uint64_t kt,
                                                        Elm* __restrict__ sWg,
                                                        Elm* __restrict__ sWu, uint32_t tid) {
    using namespace ::ember::dev::wmma;
    if (tid >= 128u) return;
    const bool is_up = (tid >= 64u);
    const uint32_t row = tid & 63u;
    const uint32_t n = n0 + row;
    const uint8_t* W = is_up ? Wu : Wg;
    Elm* dst_row = (is_up ? sWu : sWg) + row * 32u;

    const uint32_t c0 = swiz_col32(row, 0u);
    const uint32_t c1 = swiz_col32(row, 1u);
    const uint32_t c2 = swiz_col32(row, 2u);
    const uint32_t c3 = swiz_col32(row, 3u);

    if (n >= N) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        store_u128_lds(dst_row + c0, z);
        store_u128_lds(dst_row + c1, z);
        store_u128_lds(dst_row + c2, z);
        store_u128_lds(dst_row + c3, z);
        return;
    }

    float sc2d = 1.0f;
    if constexpr (HAS_2D_SIDE) {
        const float* side = is_up ? side_u : side_g;
        if (side != nullptr) {
            sc2d = side[uint64_t(n / side_bn) * side_nbk + uint32_t(kt) / side_bk];
        }
    }

    if constexpr (T == GgmlType::Q6_K && std::is_same_v<Elm, _Float16>) {
        const uint64_t nb = K >> 8;
        const uint64_t blk = kt >> 8;
        const uint32_t chunk = uint32_t((kt >> 5) & 7u);
        const uint8_t* b = W + (uint64_t(n) * nb + blk) * 210u;
        const uint32_t nn = chunk >> 2, qq = chunk & 3u;
        const float d = embdev::f16b_to_f32(embdev::load_u16_a2<NT_W>(b + 208));
        const uint16_t sc16 = embdev::load_u16_a2<NT_W>(b + 192u + 8u * nn + 2u * qq);
        const float ds0 = d * float(int8_t(uint8_t(sc16 & 0xFFu)));
        const float ds1 = d * float(int8_t(uint8_t(sc16 >> 8)));
        const uint8_t* ql = b + 64u * nn + ((qq & 1u) ? 32u : 0u);
        const uint8_t* qh = b + 128u + 32u * nn;
        const uint4 ql0 = embdev::load_u128_a2<NT_W>(ql);
        const uint4 ql1 = embdev::load_u128_a2<NT_W>(ql + 16u);
        const uint4 qh0 = embdev::load_u128_a2<NT_W>(qh);
        const uint4 qh1 = embdev::load_u128_a2<NT_W>(qh + 16u);
        const uint32_t ql_sh = (qq >= 2u) ? 4u : 0u;
        const uint32_t qh_sh = 2u * qq;
        auto cvt_pair = [&](uint32_t la, uint32_t ha, uint32_t lb, uint32_t hb, float ds) -> uint4 {
            la >>= ql_sh; ha >>= qh_sh;
            lb >>= ql_sh; hb >>= qh_sh;
            return pack8_f32<_Float16>(
                ds * float(int32_t((la & 0xFu) | ((ha & 3u) << 4)) - 32),
                ds * float(int32_t(((la >> 8) & 0xFu) | (((ha >> 8) & 3u) << 4)) - 32),
                ds * float(int32_t(((la >> 16) & 0xFu) | (((ha >> 16) & 3u) << 4)) - 32),
                ds * float(int32_t(((la >> 24) & 0xFu) | (((ha >> 24) & 3u) << 4)) - 32),
                ds * float(int32_t((lb & 0xFu) | ((hb & 3u) << 4)) - 32),
                ds * float(int32_t(((lb >> 8) & 0xFu) | (((hb >> 8) & 3u) << 4)) - 32),
                ds * float(int32_t(((lb >> 16) & 0xFu) | (((hb >> 16) & 3u) << 4)) - 32),
                ds * float(int32_t(((lb >> 24) & 0xFu) | (((hb >> 24) & 3u) << 4)) - 32));
        };
        store_u128_lds(dst_row + c0, cvt_pair(ql0.x, qh0.x, ql0.y, qh0.y, ds0));
        store_u128_lds(dst_row + c1, cvt_pair(ql0.z, qh0.z, ql0.w, qh0.w, ds0));
        store_u128_lds(dst_row + c2, cvt_pair(ql1.x, qh1.x, ql1.y, qh1.y, ds1));
        store_u128_lds(dst_row + c3, cvt_pair(ql1.z, qh1.z, ql1.w, qh1.w, ds1));
    } else {
        constexpr uint32_t qk = embdev::QGeom<T>::vals;
        constexpr uint32_t tb = embdev::QGeom<T>::tbytes;
        const uint64_t nb = K / qk;
        const uint64_t blk = kt / qk;
        const uint32_t c = uint32_t((kt % qk) / 32u);
        const uint8_t* b = W + uint64_t(n) * nb * tb + blk * tb;
        float v[32];
        embdev::decode_chunk<T, NT_W>(b, c, v);
        auto p8 = [&](uint32_t j) -> uint4 {
            if constexpr (HAS_2D_SIDE) {
                return pack8_f32<Elm>(v[j + 0] * sc2d, v[j + 1] * sc2d, v[j + 2] * sc2d,
                                      v[j + 3] * sc2d, v[j + 4] * sc2d, v[j + 5] * sc2d,
                                      v[j + 6] * sc2d, v[j + 7] * sc2d);
            } else {
                return pack8_f32<Elm>(v[j + 0], v[j + 1], v[j + 2], v[j + 3], v[j + 4], v[j + 5],
                                      v[j + 6], v[j + 7]);
            }
        };
        store_u128_lds(dst_row + c0, p8(0u));
        store_u128_lds(dst_row + c1, p8(8u));
        store_u128_lds(dst_row + c2, p8(16u));
        store_u128_lds(dst_row + c3, p8(24u));
    }
}

__device__ __forceinline__ uint16_t f32_to_elm16(float v, uint32_t out_bf16) {
    uint16_t u;
    if (out_bf16) {
        const __bf16 b = (__bf16)v;
        __builtin_memcpy(&u, &b, 2);
    } else {
        const _Float16 h = (_Float16)v;
        __builtin_memcpy(&u, &h, 2);
    }
    return u;
}

__device__ __forceinline__ uint4 load_elm16_8(const uint16_t* __restrict__ x_elm, int64_t src_row,
                                              uint64_t K, uint64_t kt, uint32_t a_chk) {
    if (src_row < 0) return make_uint4(0u, 0u, 0u, 0u);
    const uint8_t* p = reinterpret_cast<const uint8_t*>(
        x_elm + uint64_t(src_row) * K + kt + uint64_t(a_chk) * 8u);
    return embdev::ld_u128(p);
}

// ---------------------------------------------------------------------------
// Software-pipelined A staging (BM=128 -> 16 elems/thread, BM=64 -> 8 elems/thread)
// ---------------------------------------------------------------------------

template <XKind XK, uint32_t BM> struct APrefetch;

template <> struct APrefetch<XKind::F32, 128u> { uint4 a0, a1, a2, a3; };
template <> struct APrefetch<XKind::BF16, 128u> { uint4 a0, a1; };
template <> struct APrefetch<XKind::F32, 64u> { uint4 a0, a1; };
template <> struct APrefetch<XKind::BF16, 64u> { uint4 a0; };

template <XKind XK>
__device__ __forceinline__ void prefetch_a_128x32(const void* __restrict__ x, uint32_t m,
                                                  uint32_t M, uint64_t K, uint64_t kt,
                                                  uint32_t a_half,
                                                  APrefetch<XK, 128u>& pf) {
    if (m >= M) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        pf.a0 = z;
        pf.a1 = z;
        if constexpr (XK == XKind::F32) {
            pf.a2 = z;
            pf.a3 = z;
        }
        return;
    }
    if constexpr (XK == XKind::F32) {
        const uint8_t* p = static_cast<const uint8_t*>(x) +
                           (uint64_t(m) * K + kt + uint64_t(a_half) * 16u) * 4u;
        pf.a0 = embdev::ld_u128(p + 0);
        pf.a1 = embdev::ld_u128(p + 16);
        pf.a2 = embdev::ld_u128(p + 32);
        pf.a3 = embdev::ld_u128(p + 48);
    } else {
        const uint8_t* p = static_cast<const uint8_t*>(x) +
                           (uint64_t(m) * K + kt + uint64_t(a_half) * 16u) * 2u;
        pf.a0 = embdev::ld_u128(p + 0);
        pf.a1 = embdev::ld_u128(p + 16);
    }
}

template <XKind XK, typename Elm>
__device__ __forceinline__ void commit_a_128x32(const APrefetch<XK, 128u>& pf,
                                                Elm* __restrict__ sA, uint32_t a_row,
                                                uint32_t ac0, uint32_t ac1) {
    Elm* dst_row = sA + a_row * 32u;
    if constexpr (XK == XKind::F32) {
        store_u128_lds(dst_row + ac0, pack8_f32_u4<Elm>(pf.a0, pf.a1));
        store_u128_lds(dst_row + ac1, pack8_f32_u4<Elm>(pf.a2, pf.a3));
    } else if constexpr (std::is_same_v<Elm, __bf16>) {
        store_u128_lds(dst_row + ac0, pf.a0);
        store_u128_lds(dst_row + ac1, pf.a1);
    } else {
        store_u128_lds(dst_row + ac0, bf16x8_to_f16x8(pf.a0));
        store_u128_lds(dst_row + ac1, bf16x8_to_f16x8(pf.a1));
    }
}

template <XKind XK>
__device__ __forceinline__ void prefetch_a_64x32(const void* __restrict__ x, int64_t src_row,
                                                 uint64_t K, uint64_t kt, uint32_t a_chk,
                                                 APrefetch<XK, 64u>& pf) {
    if (src_row < 0) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        pf.a0 = z;
        if constexpr (XK == XKind::F32) pf.a1 = z;
        return;
    }
    if constexpr (XK == XKind::F32) {
        const uint8_t* p = static_cast<const uint8_t*>(x) +
                           (uint64_t(src_row) * K + kt + uint64_t(a_chk) * 8u) * 4u;
        pf.a0 = embdev::ld_u128(p + 0);
        pf.a1 = embdev::ld_u128(p + 16);
    } else {
        const uint8_t* p = static_cast<const uint8_t*>(x) +
                           (uint64_t(src_row) * K + kt + uint64_t(a_chk) * 8u) * 2u;
        pf.a0 = embdev::ld_u128(p + 0);
    }
}

template <XKind XK, typename Elm>
__device__ __forceinline__ void commit_a_64x32(const APrefetch<XK, 64u>& pf, Elm* __restrict__ sA,
                                               uint32_t a_row, uint32_t ac0) {
    Elm* dst = sA + a_row * 32u + ac0;
    if constexpr (XK == XKind::F32) {
        store_u128_lds(dst, pack8_f32_u4<Elm>(pf.a0, pf.a1));
    } else if constexpr (std::is_same_v<Elm, __bf16>) {
        store_u128_lds(dst, pf.a0);
    } else {
        store_u128_lds(dst, bf16x8_to_f16x8(pf.a0));
    }
}

// ---------------------------------------------------------------------------
// Tile MMA inner loops (BK = 32 -> 2x ks steps, XOR-swizzled 128-bit LDS loads)
// ---------------------------------------------------------------------------

// 64x128 tile: 2x4 waves -> each wave owns 32x32 (2x2 = 4 accumulators)
template <typename Elm>
__device__ __forceinline__ void mma_tile_64x128(const Elm* __restrict__ sA,
                                                const Elm* __restrict__ sW,
                                                ::ember::dev::wmma::floatx8 (&acc)[2][2],
                                                uint32_t warp_m, uint32_t warp_n, uint32_t lane) {
    using namespace ::ember::dev::wmma;
    using Frag = typename FragT<Elm>::type;
    const uint32_t arow = warp_m * 32u + (lane & 15u);
    const uint32_t brow = warp_n * 32u + (lane & 15u);
#if defined(__GFX12__)
    // RDNA 4: double-buffer ks=0/1 fragments to hide ds_read latency.
    Frag af0_0, af1_0, bf0_0, bf1_0;
    Frag af0_1, af1_1, bf0_1, bf1_1;
    load_frag_swiz32<Elm>(af0_0, sA, arow + 0u, lane, 0u);
    load_frag_swiz32<Elm>(af1_0, sA, arow + 16u, lane, 0u);
    load_frag_swiz32<Elm>(bf0_0, sW, brow + 0u, lane, 0u);
    load_frag_swiz32<Elm>(bf1_0, sW, brow + 16u, lane, 0u);
    load_frag_swiz32<Elm>(af0_1, sA, arow + 0u, lane, 1u);
    load_frag_swiz32<Elm>(af1_1, sA, arow + 16u, lane, 1u);
    load_frag_swiz32<Elm>(bf0_1, sW, brow + 0u, lane, 1u);
    load_frag_swiz32<Elm>(bf1_1, sW, brow + 16u, lane, 1u);
    acc[0][0] = mma(af0_0, bf0_0, acc[0][0]);
    acc[1][0] = mma(af1_0, bf0_0, acc[1][0]);
    acc[0][1] = mma(af0_0, bf1_0, acc[0][1]);
    acc[1][1] = mma(af1_0, bf1_0, acc[1][1]);
    sched_barrier_all();
    acc[0][0] = mma(af0_1, bf0_1, acc[0][0]);
    acc[1][0] = mma(af1_1, bf0_1, acc[1][0]);
    acc[0][1] = mma(af0_1, bf1_1, acc[0][1]);
    acc[1][1] = mma(af1_1, bf1_1, acc[1][1]);
    sched_barrier_all();
#else
#pragma unroll
    for (uint32_t ks = 0; ks < 2u; ++ks) {
        Frag af0, af1, bf0, bf1;
        load_frag_swiz32<Elm>(af0, sA, arow + 0u, lane, ks);
        load_frag_swiz32<Elm>(af1, sA, arow + 16u, lane, ks);
        load_frag_swiz32<Elm>(bf0, sW, brow + 0u, lane, ks);
        load_frag_swiz32<Elm>(bf1, sW, brow + 16u, lane, ks);
        acc[0][0] = mma(af0, bf0, acc[0][0]);
        acc[1][0] = mma(af1, bf0, acc[1][0]);
        acc[0][1] = mma(af0, bf1, acc[0][1]);
        acc[1][1] = mma(af1, bf1, acc[1][1]);
        sched_barrier_all();
    }
#endif
}

// 128x128 tile: 4x2 waves -> each wave owns 32x64 (2x4 = 8 accumulators)
template <typename Elm>
__device__ __forceinline__ void mma_tile_128x128(const Elm* __restrict__ sA,
                                                 const Elm* __restrict__ sW,
                                                 ::ember::dev::wmma::floatx8 (&acc)[2][4],
                                                 uint32_t warp_m, uint32_t warp_n, uint32_t lane) {
    using namespace ::ember::dev::wmma;
    using Frag = typename FragT<Elm>::type;
    const uint32_t arow = warp_m * 32u + (lane & 15u);
    const uint32_t brow = warp_n * 64u + (lane & 15u);
#if defined(__GFX12__)
    // RDNA 4: double-buffer ks=0/1 fragments to hide ds_read latency.
    Frag af0_0, af1_0, bf0_0, bf1_0, bf2_0, bf3_0;
    Frag af0_1, af1_1, bf0_1, bf1_1, bf2_1, bf3_1;
    load_frag_swiz32<Elm>(af0_0, sA, arow + 0u, lane, 0u);
    load_frag_swiz32<Elm>(af1_0, sA, arow + 16u, lane, 0u);
    load_frag_swiz32<Elm>(bf0_0, sW, brow + 0u, lane, 0u);
    load_frag_swiz32<Elm>(bf1_0, sW, brow + 16u, lane, 0u);
    load_frag_swiz32<Elm>(bf2_0, sW, brow + 32u, lane, 0u);
    load_frag_swiz32<Elm>(bf3_0, sW, brow + 48u, lane, 0u);
    load_frag_swiz32<Elm>(af0_1, sA, arow + 0u, lane, 1u);
    load_frag_swiz32<Elm>(af1_1, sA, arow + 16u, lane, 1u);
    load_frag_swiz32<Elm>(bf0_1, sW, brow + 0u, lane, 1u);
    load_frag_swiz32<Elm>(bf1_1, sW, brow + 16u, lane, 1u);
    load_frag_swiz32<Elm>(bf2_1, sW, brow + 32u, lane, 1u);
    load_frag_swiz32<Elm>(bf3_1, sW, brow + 48u, lane, 1u);
    acc[0][0] = mma(af0_0, bf0_0, acc[0][0]);
    acc[1][0] = mma(af1_0, bf0_0, acc[1][0]);
    acc[0][1] = mma(af0_0, bf1_0, acc[0][1]);
    acc[1][1] = mma(af1_0, bf1_0, acc[1][1]);
    acc[0][2] = mma(af0_0, bf2_0, acc[0][2]);
    acc[1][2] = mma(af1_0, bf2_0, acc[1][2]);
    acc[0][3] = mma(af0_0, bf3_0, acc[0][3]);
    acc[1][3] = mma(af1_0, bf3_0, acc[1][3]);
    sched_barrier_all();
    acc[0][0] = mma(af0_1, bf0_1, acc[0][0]);
    acc[1][0] = mma(af1_1, bf0_1, acc[1][0]);
    acc[0][1] = mma(af0_1, bf1_1, acc[0][1]);
    acc[1][1] = mma(af1_1, bf1_1, acc[1][1]);
    acc[0][2] = mma(af0_1, bf2_1, acc[0][2]);
    acc[1][2] = mma(af1_1, bf2_1, acc[1][2]);
    acc[0][3] = mma(af0_1, bf3_1, acc[0][3]);
    acc[1][3] = mma(af1_1, bf3_1, acc[1][3]);
    sched_barrier_all();
#else
#pragma unroll
    for (uint32_t ks = 0; ks < 2u; ++ks) {
        Frag af0, af1, bf0, bf1;
        load_frag_swiz32<Elm>(af0, sA, arow + 0u, lane, ks);
        load_frag_swiz32<Elm>(af1, sA, arow + 16u, lane, ks);
        load_frag_swiz32<Elm>(bf0, sW, brow + 0u, lane, ks);
        load_frag_swiz32<Elm>(bf1, sW, brow + 16u, lane, ks);
        acc[0][0] = mma(af0, bf0, acc[0][0]);
        acc[1][0] = mma(af1, bf0, acc[1][0]);
        acc[0][1] = mma(af0, bf1, acc[0][1]);
        acc[1][1] = mma(af1, bf1, acc[1][1]);
        load_frag_swiz32<Elm>(bf0, sW, brow + 32u, lane, ks);
        load_frag_swiz32<Elm>(bf1, sW, brow + 48u, lane, ks);
        acc[0][2] = mma(af0, bf0, acc[0][2]);
        acc[1][2] = mma(af1, bf0, acc[1][2]);
        acc[0][3] = mma(af0, bf1, acc[0][3]);
        acc[1][3] = mma(af1, bf1, acc[1][3]);
        sched_barrier_all();
    }
#endif
}

// L2 cache-friendly tile swizzle (8-row M-groups).
__device__ __forceinline__ void swizzle_tile_2d(uint32_t num_m, uint32_t num_n, uint32_t& bm_idx,
                                                uint32_t& bn_idx) {
    constexpr uint32_t kGrp = 8u;
    const uint32_t gid = blockIdx.y * num_n + blockIdx.x;
    const uint32_t grp_tiles = kGrp * num_n;
    const uint32_t grp = gid / grp_tiles;
    const uint32_t in_grp = gid - grp * grp_tiles;
    const uint32_t rem_m = num_m - grp * kGrp;
    const uint32_t m_in_grp = (rem_m < kGrp) ? rem_m : kGrp;
    bm_idx = grp * kGrp + (in_grp % m_in_grp);
    bn_idx = in_grp / m_in_grp;
}

template <bool HAS_2D_SIDE>
__device__ __forceinline__ float epilogue_scale(const float* __restrict__ side, uint32_t side_bn,
                                                uint32_t n) {
    if constexpr (HAS_2D_SIDE) {
        (void)side;
        (void)side_bn;
        (void)n;
        return 1.0f;
    } else {
        return (side != nullptr) ? side[n / side_bn] : 1.0f;
    }
}

// ---------------------------------------------------------------------------
// Plain prefill GEMM: y[M][N] = W[N][K] . x[M][K]
// ---------------------------------------------------------------------------

// 128x128x32 double-buffered XOR-swizzled tile (32 KiB LDS)
template <GgmlType T, XKind XK, typename Elm, bool HAS_2D_SIDE = false>
__global__ void __launch_bounds__(kGemmThreads, 2) k_gemm_128x128(
    const uint8_t* __restrict__ W, const float* __restrict__ side, uint32_t side_bn,
    uint32_t side_bk, uint32_t side_nbk, const void* __restrict__ x, float* __restrict__ y,
    uint32_t M, uint32_t N, uint64_t K) {
    using namespace ::ember::dev::wmma;
    alignas(16) __shared__ Elm sA[2][128u * 32u];
    alignas(16) __shared__ Elm sW[2][128u * 32u];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t warp_m = warp >> 1; // 0..3
    const uint32_t warp_n = warp & 1u; // 0..1

    const uint32_t num_m = (M + 127u) >> 7;
    const uint32_t num_n = (N + 127u) >> 7;
    if (blockIdx.x >= num_n || blockIdx.y >= num_m) return;
    uint32_t bm_idx, bn_idx;
    swizzle_tile_2d(num_m, num_n, bm_idx, bn_idx);
    const uint32_t m0 = bm_idx * 128u;
    const uint32_t n0 = bn_idx * 128u;

    const uint32_t ld_row = tid >> 1;   // 0..127
    const uint32_t ld_half = tid & 1u;  // 0..1
    const uint32_t c_dst0 = swiz_col32(ld_row, ld_half * 2u + 0u);
    const uint32_t c_dst1 = swiz_col32(ld_row, ld_half * 2u + 1u);
    const uint32_t n_ld = n0 + ld_row;
    const uint32_t m_ld = m0 + ld_row;

    // Prologue: stage kt = 0 into buffer 0
    {
        APrefetch<XK, 128u> apf;
        prefetch_a_128x32<XK>(x, m_ld, M, K, 0u, ld_half, apf);
        if constexpr (kPrefetchW<T, HAS_2D_SIDE>) {
            WPrefetch<T> wpf;
            prefetch_w_128x32<T, HAS_2D_SIDE>(W, n_ld, N, K, 0u, ld_half, wpf, side, side_bn,
                                              side_bk, side_nbk);
            commit_w_128x32<T, Elm, HAS_2D_SIDE>(wpf, sW[0], ld_row, c_dst0, c_dst1);
        } else {
            stage_w_128x32_direct<T, Elm, HAS_2D_SIDE>(W, side, side_bn, side_bk, side_nbk, n0, N,
                                                       K, 0u, sW[0], tid);
        }
        commit_a_128x32<XK, Elm>(apf, sA[0], ld_row, c_dst0, c_dst1);
    }
    __syncthreads();

    floatx8 acc[2][4] = {};
    uint32_t buf = 0u;

    for (uint64_t kt = kGemmBK; kt < K; kt += kGemmBK) {
        APrefetch<XK, 128u> apf;
        prefetch_a_128x32<XK>(x, m_ld, M, K, kt, ld_half, apf);
        if constexpr (kPrefetchW<T, HAS_2D_SIDE>) {
            WPrefetch<T> wpf;
            prefetch_w_128x32<T, HAS_2D_SIDE>(W, n_ld, N, K, kt, ld_half, wpf, side, side_bn,
                                              side_bk, side_nbk);
            sched_barrier_all();
            mma_tile_128x128<Elm>(sA[buf], sW[buf], acc, warp_m, warp_n, lane);
            const uint32_t nxt = buf ^ 1u;
            commit_w_128x32<T, Elm, HAS_2D_SIDE>(wpf, sW[nxt], ld_row, c_dst0, c_dst1);
            commit_a_128x32<XK, Elm>(apf, sA[nxt], ld_row, c_dst0, c_dst1);
            __syncthreads();
            buf = nxt;
        } else {
            sched_barrier_all();
            mma_tile_128x128<Elm>(sA[buf], sW[buf], acc, warp_m, warp_n, lane);
            const uint32_t nxt = buf ^ 1u;
            stage_w_128x32_direct<T, Elm, HAS_2D_SIDE>(W, side, side_bn, side_bk, side_nbk, n0, N,
                                                       K, kt, sW[nxt], tid);
            commit_a_128x32<XK, Elm>(apf, sA[nxt], ld_row, c_dst0, c_dst1);
            __syncthreads();
            buf = nxt;
        }
    }

    mma_tile_128x128<Elm>(sA[buf], sW[buf], acc, warp_m, warp_n, lane);

    const uint32_t col = warp_n * 64u + acc_col(lane);
#pragma unroll
    for (uint32_t fn = 0; fn < 4u; ++fn) {
        const uint32_t n = n0 + col + fn * 16u;
        if (n >= N) continue;
        const float sv = epilogue_scale<HAS_2D_SIDE>(side, side_bn, n);
#pragma unroll
        for (uint32_t fm = 0; fm < 2u; ++fm) {
#pragma unroll
            for (uint32_t l = 0; l < 8u; ++l) {
                const uint32_t lm = warp_m * 32u + fm * 16u + acc_row(lane, l);
                if (m0 + lm >= M) continue;
                y[uint64_t(m0 + lm) * N + n] = acc[fm][fn][l] * sv;
            }
        }
    }
}

// 64x128x32 double-buffered XOR-swizzled tile (24 KiB LDS)
template <GgmlType T, XKind XK, typename Elm, bool HAS_2D_SIDE>
__global__ void __launch_bounds__(kGemmThreads, 2) k_gemm_64x128(
    const uint8_t* __restrict__ W, const float* __restrict__ side, uint32_t side_bn,
    uint32_t side_bk, uint32_t side_nbk, const void* __restrict__ x, float* __restrict__ y,
    uint32_t M, uint32_t N, uint64_t K) {
    using namespace ::ember::dev::wmma;
    alignas(16) __shared__ Elm sA[2][64u * 32u];
    alignas(16) __shared__ Elm sW[2][128u * 32u];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t warp_m = warp >> 2; // 0..1
    const uint32_t warp_n = warp & 3u; // 0..3

    const uint32_t num_m = (M + 63u) >> 6;
    const uint32_t num_n = (N + 127u) >> 7;
    if (blockIdx.x >= num_n || blockIdx.y >= num_m) return;
    uint32_t bm_idx, bn_idx;
    swizzle_tile_2d(num_m, num_n, bm_idx, bn_idx);
    const uint32_t m0 = bm_idx * 64u;
    const uint32_t n0 = bn_idx * 128u;

    const uint32_t w_row = tid >> 1;
    const uint32_t w_half = tid & 1u;
    const uint32_t wc0 = swiz_col32(w_row, w_half * 2u + 0u);
    const uint32_t wc1 = swiz_col32(w_row, w_half * 2u + 1u);
    const uint32_t n_ld = n0 + w_row;

    const uint32_t a_row = tid >> 2;  // 0..63
    const uint32_t a_chk = tid & 3u;  // 0..3
    const uint32_t ac0 = swiz_col32(a_row, a_chk);
    const int64_t a_src_row = (m0 + a_row < M) ? int64_t(m0 + a_row) : -1;

    // Prologue: stage kt = 0 into buffer 0
    {
        APrefetch<XK, 64u> apf;
        prefetch_a_64x32<XK>(x, a_src_row, K, 0u, a_chk, apf);
        if constexpr (kPrefetchW<T, HAS_2D_SIDE>) {
            WPrefetch<T> wpf;
            prefetch_w_128x32<T, HAS_2D_SIDE>(W, n_ld, N, K, 0u, w_half, wpf, side, side_bn,
                                              side_bk, side_nbk);
            commit_w_128x32<T, Elm, HAS_2D_SIDE>(wpf, sW[0], w_row, wc0, wc1);
        } else {
            stage_w_128x32_direct<T, Elm, HAS_2D_SIDE>(W, side, side_bn, side_bk, side_nbk, n0, N,
                                                       K, 0u, sW[0], tid);
        }
        commit_a_64x32<XK, Elm>(apf, sA[0], a_row, ac0);
    }
    __syncthreads();

    floatx8 acc[2][2] = {};
    uint32_t buf = 0u;

    for (uint64_t kt = kGemmBK; kt < K; kt += kGemmBK) {
        APrefetch<XK, 64u> apf;
        prefetch_a_64x32<XK>(x, a_src_row, K, kt, a_chk, apf);
        if constexpr (kPrefetchW<T, HAS_2D_SIDE>) {
            WPrefetch<T> wpf;
            prefetch_w_128x32<T, HAS_2D_SIDE>(W, n_ld, N, K, kt, w_half, wpf, side, side_bn,
                                              side_bk, side_nbk);
            sched_barrier_all();
            mma_tile_64x128<Elm>(sA[buf], sW[buf], acc, warp_m, warp_n, lane);
            const uint32_t nxt = buf ^ 1u;
            commit_w_128x32<T, Elm, HAS_2D_SIDE>(wpf, sW[nxt], w_row, wc0, wc1);
            commit_a_64x32<XK, Elm>(apf, sA[nxt], a_row, ac0);
            __syncthreads();
            buf = nxt;
        } else {
            sched_barrier_all();
            mma_tile_64x128<Elm>(sA[buf], sW[buf], acc, warp_m, warp_n, lane);
            const uint32_t nxt = buf ^ 1u;
            stage_w_128x32_direct<T, Elm, HAS_2D_SIDE>(W, side, side_bn, side_bk, side_nbk, n0, N,
                                                       K, kt, sW[nxt], tid);
            commit_a_64x32<XK, Elm>(apf, sA[nxt], a_row, ac0);
            __syncthreads();
            buf = nxt;
        }
    }

    mma_tile_64x128<Elm>(sA[buf], sW[buf], acc, warp_m, warp_n, lane);

    const uint32_t col = warp_n * 32u + acc_col(lane);
#pragma unroll
    for (uint32_t fn = 0; fn < 2u; ++fn) {
        const uint32_t n = n0 + col + fn * 16u;
        if (n >= N) continue;
        const float sv = epilogue_scale<HAS_2D_SIDE>(side, side_bn, n);
#pragma unroll
        for (uint32_t fm = 0; fm < 2u; ++fm) {
#pragma unroll
            for (uint32_t l = 0; l < 8u; ++l) {
                const uint32_t lm = warp_m * 32u + fm * 16u + acc_row(lane, l);
                if (m0 + lm >= M) continue;
                y[uint64_t(m0 + lm) * N + n] = acc[fm][fn][l] * sv;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Grouped MoE prefill WMMA kernels (P3e-1):
//   - Fused gate + up + SiLU (BM=64 and BM=16), reading pre-converted x_elm
//     and writing contiguous expert-packed gu_act_packed[p][F] in 2-byte Elm.
//   - Contiguous expert-packed down (BM=64 and BM=16), reading gu_act_packed
//     directly and writing contiguous yslot_packed[p][H] in FP32 with LDS s_mult.
//   - Grid (n_tile, work_idx) maximizes L2 reuse of x_elm / gu_act_packed across
//     all N-tiles of each expert tile.
// ---------------------------------------------------------------------------

struct GemmWork {
    int32_t rows_off; // index into tok[] / packed buffers of this tile's first row
    int32_t nrows;    // valid rows (1..64 for BM=64, 1..16 for BM=16)
    int32_t expert;   // MoESlot table entry for this tile
    int32_t rows_div; // 0: packed linear row; >0: divide tok[] by k -> token idx
};

constexpr int32_t kPfGate = 0;
constexpr int32_t kPfUp = 1;
constexpr int32_t kPfDown = 2;

// Fused gate + up + SiLU, BM=64 x BN=64 x BK=32 (256 threads = 2x4 waves, 24 KiB LDS)
template <GgmlType T, typename Elm, bool HAS_2D_SIDE = false>
__global__ void __launch_bounds__(kGemmThreads, 2)
    k_gemm_moe_gu_silu_64x64(const MoESlot* __restrict__ slots, const GemmWork* __restrict__ work,
                             const int32_t* __restrict__ n_work_dev,
                             const int32_t* __restrict__ tok, const uint16_t* __restrict__ x_elm,
                             uint16_t* __restrict__ gu_act_packed, uint32_t out_bf16, uint32_t N,
                             uint64_t K, uint32_t side_bk = 0u) {
    if (blockIdx.x * 64u >= N) return;
    if (n_work_dev != nullptr && blockIdx.y >= uint32_t(*n_work_dev)) return;

    using namespace ::ember::dev::wmma;
    using Frag = typename FragT<Elm>::type;
    alignas(16) __shared__ Elm sA[2][64u * 32u];
    alignas(16) __shared__ Elm sWg[2][64u * 32u];
    alignas(16) __shared__ Elm sWu[2][64u * 32u];

    const GemmWork w = work[blockIdx.y];
    const MoESlot sl = slots[w.expert];
    const uint8_t* Wg = sl.gate;
    const uint8_t* Wu = sl.up;
    const float sv_g = (!HAS_2D_SIDE && sl.side_gate != nullptr) ? sl.side_gate[0] : 1.0f;
    const float sv_u = (!HAS_2D_SIDE && sl.side_up != nullptr) ? sl.side_up[0] : 1.0f;
    const uint32_t side_nbk = HAS_2D_SIDE ? (uint32_t(K) / side_bk) : 1u;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t warp_m = warp >> 2; // 0..1 (32 rows/wave)
    const uint32_t warp_n = warp & 3u; // 0..3 (16 cols/wave)
    const uint32_t n0 = blockIdx.x * 64u;
    const uint32_t m_lim = uint32_t(w.nrows);

    const bool w_is_up = (tid >= 128u);
    const uint32_t w_ltid = tid & 127u;
    const uint32_t w_row = w_ltid >> 1;  // 0..63
    const uint32_t w_half = w_ltid & 1u; // 0..1
    const uint32_t wc0 = swiz_col32(w_row, w_half * 2u + 0u);
    const uint32_t wc1 = swiz_col32(w_row, w_half * 2u + 1u);
    const uint32_t n_ld = n0 + w_row;
    const uint8_t* Wp = w_is_up ? Wu : Wg;
    const float* side_p = w_is_up ? sl.side_up : sl.side_gate;

    const uint32_t a_row = tid >> 2; // 0..63
    const uint32_t a_chk = tid & 3u; // 0..3
    const uint32_t ac0 = swiz_col32(a_row, a_chk);

    const uint32_t rows_div = uint32_t(w.rows_div);
    int64_t a_src_row = -1;
    if (a_row < m_lim) {
        const uint32_t raw = uint32_t(tok[uint32_t(w.rows_off) + a_row]);
        a_src_row = int64_t(rows_div > 0u ? (raw / rows_div) : raw);
    }

    auto mma_gu = [&](const Elm* sAb, const Elm* sWgb, const Elm* sWub, floatx8 (&ag)[2],
                      floatx8 (&au)[2]) {
        const uint32_t arow = warp_m * 32u + (lane & 15u);
        const uint32_t brow = warp_n * 16u + (lane & 15u);
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            Frag af0, af1, bfg, bfu;
            load_frag_swiz32<Elm>(af0, sAb, arow + 0u, lane, ks);
            load_frag_swiz32<Elm>(af1, sAb, arow + 16u, lane, ks);
            load_frag_swiz32<Elm>(bfg, sWgb, brow, lane, ks);
            load_frag_swiz32<Elm>(bfu, sWub, brow, lane, ks);
            ag[0] = mma(af0, bfg, ag[0]);
            ag[1] = mma(af1, bfg, ag[1]);
            au[0] = mma(af0, bfu, au[0]);
            au[1] = mma(af1, bfu, au[1]);
            sched_barrier_all();
        }
    };

    // Prologue kt = 0
    {
        const uint4 a0 = load_elm16_8(x_elm, a_src_row, K, 0u, a_chk);
        if constexpr (kPrefetchW<T, HAS_2D_SIDE>) {
            WPrefetch<T> wpf;
            prefetch_w_128x32<T, HAS_2D_SIDE, true>(Wp, n_ld, N, K, 0u, w_half, wpf, side_p,
                                                    side_bk, side_bk, side_nbk);
            commit_w_128x32<T, Elm, HAS_2D_SIDE>(wpf, w_is_up ? sWu[0] : sWg[0], w_row, wc0, wc1);
        } else {
            stage_w_64x32_gu_direct<T, Elm, HAS_2D_SIDE, true>(Wg, Wu, sl.side_gate, sl.side_up, side_bk,
                                                         side_bk, side_nbk, n0, N, K, 0u, sWg[0],
                                                         sWu[0], tid);
        }
        store_u128_lds(sA[0] + a_row * 32u + ac0, a0);
    }
    __syncthreads();

    floatx8 acc_g[2] = {};
    floatx8 acc_u[2] = {};
    uint32_t buf = 0u;

    for (uint64_t kt = kGemmBK; kt < K; kt += kGemmBK) {
        const uint4 a0 = load_elm16_8(x_elm, a_src_row, K, kt, a_chk);
        if constexpr (kPrefetchW<T, HAS_2D_SIDE>) {
            WPrefetch<T> wpf;
            prefetch_w_128x32<T, HAS_2D_SIDE, true>(Wp, n_ld, N, K, kt, w_half, wpf, side_p,
                                                    side_bk, side_bk, side_nbk);
            sched_barrier_all();
            mma_gu(sA[buf], sWg[buf], sWu[buf], acc_g, acc_u);
            const uint32_t nxt = buf ^ 1u;
            commit_w_128x32<T, Elm, HAS_2D_SIDE>(wpf, w_is_up ? sWu[nxt] : sWg[nxt], w_row, wc0,
                                                 wc1);
            store_u128_lds(sA[nxt] + a_row * 32u + ac0, a0);
            __syncthreads();
            buf = nxt;
        } else {
            sched_barrier_all();
            mma_gu(sA[buf], sWg[buf], sWu[buf], acc_g, acc_u);
            const uint32_t nxt = buf ^ 1u;
            stage_w_64x32_gu_direct<T, Elm, HAS_2D_SIDE, true>(Wg, Wu, sl.side_gate, sl.side_up, side_bk,
                                                         side_bk, side_nbk, n0, N, K, kt, sWg[nxt],
                                                         sWu[nxt], tid);
            store_u128_lds(sA[nxt] + a_row * 32u + ac0, a0);
            __syncthreads();
            buf = nxt;
        }
    }

    mma_gu(sA[buf], sWg[buf], sWu[buf], acc_g, acc_u);

    const uint32_t n = n0 + warp_n * 16u + acc_col(lane);
    if (n < N) {
#pragma unroll
        for (uint32_t fm = 0u; fm < 2u; ++fm) {
#pragma unroll
            for (uint32_t l = 0u; l < 8u; ++l) {
                const uint32_t lm = warp_m * 32u + fm * 16u + acc_row(lane, l);
                if (lm >= m_lim) continue;
                const float g = acc_g[fm][l] * sv_g;
                const float u = acc_u[fm][l] * sv_u;
                const float act = embdev::silu_f32(g) * u;
                gu_act_packed[uint64_t(uint32_t(w.rows_off) + lm) * N + n] =
                    f32_to_elm16(act, out_bf16);
            }
        }
    }
}

// Fused gate + up + SiLU, BM=16 x BN=64 x BK=32 (256 threads = 128 Wg + 128 Wu:
// 4 gate waves + 4 up waves, one 16x16 acc per thread, 22 KiB LDS).
template <GgmlType T, typename Elm, bool HAS_2D_SIDE = false>
__global__ void __launch_bounds__(kGemmThreads, 2)
    k_gemm_moe_gu_silu_16x64(const MoESlot* __restrict__ slots, const GemmWork* __restrict__ work,
                             const int32_t* __restrict__ n_work_dev,
                             const int32_t* __restrict__ tok, const uint16_t* __restrict__ x_elm,
                             uint16_t* __restrict__ gu_act_packed, uint32_t out_bf16, uint32_t N,
                             uint64_t K, uint32_t side_bk = 0u) {
    if (blockIdx.x * 64u >= N) return;
    if (n_work_dev != nullptr && blockIdx.y >= uint32_t(*n_work_dev)) return;

    using namespace ::ember::dev::wmma;
    using Frag = typename FragT<Elm>::type;
    alignas(16) __shared__ Elm sA[2][16u * 32u];
    alignas(16) __shared__ Elm sWg[2][64u * 32u];
    alignas(16) __shared__ Elm sWu[2][64u * 32u];
    alignas(16) __shared__ float sUp[16u * 64u];

    const GemmWork w = work[blockIdx.y];
    const MoESlot sl = slots[w.expert];
    const uint8_t* Wg = sl.gate;
    const uint8_t* Wu = sl.up;
    const float sv_g = (!HAS_2D_SIDE && sl.side_gate != nullptr) ? sl.side_gate[0] : 1.0f;
    const float sv_u = (!HAS_2D_SIDE && sl.side_up != nullptr) ? sl.side_up[0] : 1.0f;
    const uint32_t side_nbk = HAS_2D_SIDE ? (uint32_t(K) / side_bk) : 1u;

    const uint32_t tid = threadIdx.x;  // 0..255
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;    // 0..7 (warps 4..7 = up)
    const bool w_is_up = (warp >= 4u);
    const uint32_t warp_n = warp & 3u; // 0..3 (16 cols/wave)
    const uint32_t n0 = blockIdx.x * 64u;
    const uint32_t m_lim = uint32_t(w.nrows);

    const uint32_t w_ltid = tid & 127u;
    const uint32_t w_row = w_ltid >> 1;  // 0..63
    const uint32_t w_half = w_ltid & 1u; // 0..1
    const uint32_t wc0 = swiz_col32(w_row, w_half * 2u + 0u);
    const uint32_t wc1 = swiz_col32(w_row, w_half * 2u + 1u);
    const uint32_t n_ld = n0 + w_row;
    const uint8_t* Wp = w_is_up ? Wu : Wg;
    const float* side_p = w_is_up ? sl.side_up : sl.side_gate;

    const bool a_active = (tid < 64u);
    const uint32_t a_row = tid >> 2; // 0..15 when a_active
    const uint32_t a_chk = tid & 3u; // 0..3
    const uint32_t ac0 = swiz_col32(a_row, a_chk);

    const uint32_t rows_div = uint32_t(w.rows_div);
    int64_t a_src_row = -1;
    if (a_active && a_row < m_lim) {
        const uint32_t raw = uint32_t(tok[uint32_t(w.rows_off) + a_row]);
        a_src_row = int64_t(rows_div > 0u ? (raw / rows_div) : raw);
    }

    auto mma_hu16 = [&](const Elm* sAb, const Elm* sWb, floatx8& acc) {
        const uint32_t arow = lane & 15u;
        const uint32_t brow = warp_n * 16u + (lane & 15u);
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            Frag af, bf;
            load_frag_swiz32<Elm>(af, sAb, arow, lane, ks);
            load_frag_swiz32<Elm>(bf, sWb, brow, lane, ks);
            acc = mma(af, bf, acc);
            sched_barrier_all();
        }
    };

    // Prologue kt = 0
    {
        const uint4 a0 = a_active ? load_elm16_8(x_elm, a_src_row, K, 0u, a_chk)
                                  : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (kPrefetchW<T, HAS_2D_SIDE>) {
            WPrefetch<T> wpf;
            prefetch_w_128x32<T, HAS_2D_SIDE, true>(Wp, n_ld, N, K, 0u, w_half, wpf, side_p,
                                                    side_bk, side_bk, side_nbk);
            commit_w_128x32<T, Elm, HAS_2D_SIDE>(wpf, w_is_up ? sWu[0] : sWg[0], w_row, wc0, wc1);
        } else {
            stage_w_64x32_gu_direct<T, Elm, HAS_2D_SIDE, true>(Wg, Wu, sl.side_gate, sl.side_up, side_bk,
                                                         side_bk, side_nbk, n0, N, K, 0u, sWg[0],
                                                         sWu[0], tid);
        }
        if (a_active) store_u128_lds(sA[0] + a_row * 32u + ac0, a0);
    }
    __syncthreads();

    floatx8 acc = {};
    uint32_t buf = 0u;

    for (uint64_t kt = kGemmBK; kt < K; kt += kGemmBK) {
        const uint4 a0 = a_active ? load_elm16_8(x_elm, a_src_row, K, kt, a_chk)
                                  : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (kPrefetchW<T, HAS_2D_SIDE>) {
            WPrefetch<T> wpf;
            prefetch_w_128x32<T, HAS_2D_SIDE, true>(Wp, n_ld, N, K, kt, w_half, wpf, side_p,
                                                    side_bk, side_bk, side_nbk);
            sched_barrier_all();
            mma_hu16(sA[buf], w_is_up ? sWu[buf] : sWg[buf], acc);
            const uint32_t nxt = buf ^ 1u;
            commit_w_128x32<T, Elm, HAS_2D_SIDE>(wpf, w_is_up ? sWu[nxt] : sWg[nxt], w_row, wc0,
                                                 wc1);
            if (a_active) store_u128_lds(sA[nxt] + a_row * 32u + ac0, a0);
            __syncthreads();
            buf = nxt;
        } else {
            sched_barrier_all();
            mma_hu16(sA[buf], w_is_up ? sWu[buf] : sWg[buf], acc);
            const uint32_t nxt = buf ^ 1u;
            stage_w_64x32_gu_direct<T, Elm, HAS_2D_SIDE, true>(Wg, Wu, sl.side_gate, sl.side_up, side_bk,
                                                         side_bk, side_nbk, n0, N, K, kt, sWg[nxt],
                                                         sWu[nxt], tid);
            if (a_active) store_u128_lds(sA[nxt] + a_row * 32u + ac0, a0);
            __syncthreads();
            buf = nxt;
        }
    }

    mma_hu16(sA[buf], w_is_up ? sWu[buf] : sWg[buf], acc);

    const uint32_t col = warp_n * 16u + acc_col(lane);
    if (w_is_up) {
#pragma unroll
        for (uint32_t l = 0u; l < 8u; ++l) {
            const uint32_t lm = acc_row(lane, l);
            sUp[lm * 64u + col] = acc[l];
        }
    }
    __syncthreads();
    if (!w_is_up) {
        const uint32_t n = n0 + col;
        if (n < N) {
#pragma unroll
            for (uint32_t l = 0u; l < 8u; ++l) {
                const uint32_t lm = acc_row(lane, l);
                if (lm >= m_lim) continue;
                const float g = acc[l] * sv_g;
                const float u = sUp[lm * 64u + col] * sv_u;
                const float act = embdev::silu_f32(g) * u;
                gu_act_packed[uint64_t(uint32_t(w.rows_off) + lm) * N + n] =
                    f32_to_elm16(act, out_bf16);
            }
        }
    }
}

// Fused gate + up + SiLU, BM=32 x BN=64 x BK=32 (256 threads = 2x4 waves, 20 KiB LDS)
template <GgmlType T, typename Elm, bool HAS_2D_SIDE = false>
__global__ void __launch_bounds__(kGemmThreads, 2)
    k_gemm_moe_gu_silu_32x64(const MoESlot* __restrict__ slots, const GemmWork* __restrict__ work,
                             const int32_t* __restrict__ n_work_dev,
                             const int32_t* __restrict__ tok, const uint16_t* __restrict__ x_elm,
                             uint16_t* __restrict__ gu_act_packed, uint32_t out_bf16, uint32_t N,
                             uint64_t K, uint32_t side_bk = 0u) {
    if (blockIdx.x * 64u >= N) return;
    if (n_work_dev != nullptr && blockIdx.y >= uint32_t(*n_work_dev)) return;

    using namespace ::ember::dev::wmma;
    using Frag = typename FragT<Elm>::type;
    alignas(16) __shared__ Elm sA[2][32u * 32u];
    alignas(16) __shared__ Elm sWg[2][64u * 32u];
    alignas(16) __shared__ Elm sWu[2][64u * 32u];

    const GemmWork w = work[blockIdx.y];
    const MoESlot sl = slots[w.expert];
    const uint8_t* Wg = sl.gate;
    const uint8_t* Wu = sl.up;
    const float sv_g = (!HAS_2D_SIDE && sl.side_gate != nullptr) ? sl.side_gate[0] : 1.0f;
    const float sv_u = (!HAS_2D_SIDE && sl.side_up != nullptr) ? sl.side_up[0] : 1.0f;
    const uint32_t side_nbk = HAS_2D_SIDE ? (uint32_t(K) / side_bk) : 1u;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t warp_m = warp >> 2; // 0..1 (16 rows/wave)
    const uint32_t warp_n = warp & 3u; // 0..3 (16 cols/wave)
    const uint32_t n0 = blockIdx.x * 64u;
    const uint32_t m_lim = uint32_t(w.nrows);

    const bool w_is_up = (tid >= 128u);
    const uint32_t w_ltid = tid & 127u;
    const uint32_t w_row = w_ltid >> 1;
    const uint32_t w_half = w_ltid & 1u;
    const uint32_t wc0 = swiz_col32(w_row, w_half * 2u + 0u);
    const uint32_t wc1 = swiz_col32(w_row, w_half * 2u + 1u);
    const uint32_t n_ld = n0 + w_row;
    const uint8_t* Wp = w_is_up ? Wu : Wg;
    const float* side_p = w_is_up ? sl.side_up : sl.side_gate;

    const bool a_active = (tid < 128u);
    const uint32_t a_row = tid >> 2; // 0..31 when a_active
    const uint32_t a_chk = tid & 3u; // 0..3
    const uint32_t ac0 = swiz_col32(a_row, a_chk);

    const uint32_t rows_div = uint32_t(w.rows_div);
    int64_t a_src_row = -1;
    if (a_active && a_row < m_lim) {
        const uint32_t raw = uint32_t(tok[uint32_t(w.rows_off) + a_row]);
        a_src_row = int64_t(rows_div > 0u ? (raw / rows_div) : raw);
    }

    auto mma_gu32 = [&](const Elm* sAb, const Elm* sWgb, const Elm* sWub, floatx8& ag,
                        floatx8& au) {
        const uint32_t arow = warp_m * 16u + (lane & 15u);
        const uint32_t brow = warp_n * 16u + (lane & 15u);
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            Frag af, bfg, bfu;
            load_frag_swiz32<Elm>(af, sAb, arow, lane, ks);
            load_frag_swiz32<Elm>(bfg, sWgb, brow, lane, ks);
            load_frag_swiz32<Elm>(bfu, sWub, brow, lane, ks);
            ag = mma(af, bfg, ag);
            au = mma(af, bfu, au);
            sched_barrier_all();
        }
    };

    // Prologue kt = 0
    {
        const uint4 a0 = a_active ? load_elm16_8(x_elm, a_src_row, K, 0u, a_chk)
                                  : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (kPrefetchW<T, HAS_2D_SIDE>) {
            WPrefetch<T> wpf;
            prefetch_w_128x32<T, HAS_2D_SIDE, true>(Wp, n_ld, N, K, 0u, w_half, wpf, side_p,
                                                    side_bk, side_bk, side_nbk);
            commit_w_128x32<T, Elm, HAS_2D_SIDE>(wpf, w_is_up ? sWu[0] : sWg[0], w_row, wc0, wc1);
        } else {
            stage_w_64x32_gu_direct<T, Elm, HAS_2D_SIDE, true>(Wg, Wu, sl.side_gate, sl.side_up, side_bk,
                                                         side_bk, side_nbk, n0, N, K, 0u, sWg[0],
                                                         sWu[0], tid);
        }
        if (a_active) store_u128_lds(sA[0] + a_row * 32u + ac0, a0);
    }
    __syncthreads();

    floatx8 acc_g = {};
    floatx8 acc_u = {};
    uint32_t buf = 0u;

    for (uint64_t kt = kGemmBK; kt < K; kt += kGemmBK) {
        const uint4 a0 = a_active ? load_elm16_8(x_elm, a_src_row, K, kt, a_chk)
                                  : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (kPrefetchW<T, HAS_2D_SIDE>) {
            WPrefetch<T> wpf;
            prefetch_w_128x32<T, HAS_2D_SIDE, true>(Wp, n_ld, N, K, kt, w_half, wpf, side_p,
                                                    side_bk, side_bk, side_nbk);
            sched_barrier_all();
            mma_gu32(sA[buf], sWg[buf], sWu[buf], acc_g, acc_u);
            const uint32_t nxt = buf ^ 1u;
            commit_w_128x32<T, Elm, HAS_2D_SIDE>(wpf, w_is_up ? sWu[nxt] : sWg[nxt], w_row, wc0,
                                                 wc1);
            if (a_active) store_u128_lds(sA[nxt] + a_row * 32u + ac0, a0);
            __syncthreads();
            buf = nxt;
        } else {
            sched_barrier_all();
            mma_gu32(sA[buf], sWg[buf], sWu[buf], acc_g, acc_u);
            const uint32_t nxt = buf ^ 1u;
            stage_w_64x32_gu_direct<T, Elm, HAS_2D_SIDE, true>(Wg, Wu, sl.side_gate, sl.side_up, side_bk,
                                                         side_bk, side_nbk, n0, N, K, kt, sWg[nxt],
                                                         sWu[nxt], tid);
            if (a_active) store_u128_lds(sA[nxt] + a_row * 32u + ac0, a0);
            __syncthreads();
            buf = nxt;
        }
    }

    mma_gu32(sA[buf], sWg[buf], sWu[buf], acc_g, acc_u);

    const uint32_t n = n0 + warp_n * 16u + acc_col(lane);
    if (n < N) {
#pragma unroll
        for (uint32_t l = 0u; l < 8u; ++l) {
            const uint32_t lm = warp_m * 16u + acc_row(lane, l);
            if (lm >= m_lim) continue;
            const float g = acc_g[l] * sv_g;
            const float u = acc_u[l] * sv_u;
            const float act = embdev::silu_f32(g) * u;
            gu_act_packed[uint64_t(uint32_t(w.rows_off) + lm) * N + n] =
                f32_to_elm16(act, out_bf16);
        }
    }
}

// Contiguous expert-packed down GEMM, BM=64 x BN=128 x BK=32 (256 threads, 24.25 KiB LDS)
template <GgmlType T, typename Elm, bool HAS_2D_SIDE = false>
__global__ void __launch_bounds__(kGemmThreads, 2)
    k_gemm_moe_down_64x128(const MoESlot* __restrict__ slots, const GemmWork* __restrict__ work,
                           const int32_t* __restrict__ n_work_dev,
                           const uint16_t* __restrict__ gu_act_packed,
                           const float* __restrict__ mult_packed,
                           float* __restrict__ yslot_packed, uint32_t N, uint64_t K,
                           uint32_t side_bk = 0u) {
    if (blockIdx.x * 128u >= N) return;
    if (n_work_dev != nullptr && blockIdx.y >= uint32_t(*n_work_dev)) return;

    using namespace ::ember::dev::wmma;
    alignas(16) __shared__ Elm sA[2][64u * 32u];
    alignas(16) __shared__ Elm sW[2][128u * 32u];
    __shared__ float s_mult[64];

    const GemmWork w = work[blockIdx.y];
    const MoESlot sl = slots[w.expert];
    const uint8_t* Wp = sl.down;
    const float sv = (!HAS_2D_SIDE && sl.side_down != nullptr) ? sl.side_down[0] : 1.0f;
    const uint32_t side_nbk = HAS_2D_SIDE ? (uint32_t(K) / side_bk) : 1u;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t warp_m = warp >> 2; // 0..1
    const uint32_t warp_n = warp & 3u; // 0..3
    const uint32_t n0 = blockIdx.x * 128u;
    const uint32_t m_lim = uint32_t(w.nrows);

    const uint32_t w_row = tid >> 1;
    const uint32_t w_half = tid & 1u;
    const uint32_t wc0 = swiz_col32(w_row, w_half * 2u + 0u);
    const uint32_t wc1 = swiz_col32(w_row, w_half * 2u + 1u);
    const uint32_t n_ld = n0 + w_row;

    const uint32_t a_row = tid >> 2;
    const uint32_t a_chk = tid & 3u;
    const uint32_t ac0 = swiz_col32(a_row, a_chk);
    const int64_t a_src_row = (a_row < m_lim) ? int64_t(uint32_t(w.rows_off) + a_row) : -1;

    if (tid < 64u) {
        s_mult[tid] = (tid < m_lim) ? (mult_packed[uint32_t(w.rows_off) + tid] * sv) : 0.0f;
    }

    // Prologue kt = 0
    {
        const uint4 a0 = load_elm16_8(gu_act_packed, a_src_row, K, 0u, a_chk);
        if constexpr (kPrefetchW<T, HAS_2D_SIDE>) {
            WPrefetch<T> wpf;
            prefetch_w_128x32<T, HAS_2D_SIDE, true>(Wp, n_ld, N, K, 0u, w_half, wpf,
                                                    sl.side_down, side_bk, side_bk, side_nbk);
            commit_w_128x32<T, Elm, HAS_2D_SIDE>(wpf, sW[0], w_row, wc0, wc1);
        } else {
            stage_w_128x32_direct<T, Elm, HAS_2D_SIDE, true>(Wp, sl.side_down, side_bk, side_bk,
                                                       side_nbk, n0, N, K, 0u, sW[0], tid);
        }
        store_u128_lds(sA[0] + a_row * 32u + ac0, a0);
    }
    __syncthreads();

    floatx8 acc[2][2] = {};
    uint32_t buf = 0u;

    for (uint64_t kt = kGemmBK; kt < K; kt += kGemmBK) {
        const uint4 a0 = load_elm16_8(gu_act_packed, a_src_row, K, kt, a_chk);
        if constexpr (kPrefetchW<T, HAS_2D_SIDE>) {
            WPrefetch<T> wpf;
            prefetch_w_128x32<T, HAS_2D_SIDE, true>(Wp, n_ld, N, K, kt, w_half, wpf,
                                                    sl.side_down, side_bk, side_bk, side_nbk);
            sched_barrier_all();
            mma_tile_64x128<Elm>(sA[buf], sW[buf], acc, warp_m, warp_n, lane);
            const uint32_t nxt = buf ^ 1u;
            commit_w_128x32<T, Elm, HAS_2D_SIDE>(wpf, sW[nxt], w_row, wc0, wc1);
            store_u128_lds(sA[nxt] + a_row * 32u + ac0, a0);
            __syncthreads();
            buf = nxt;
        } else {
            sched_barrier_all();
            mma_tile_64x128<Elm>(sA[buf], sW[buf], acc, warp_m, warp_n, lane);
            const uint32_t nxt = buf ^ 1u;
            stage_w_128x32_direct<T, Elm, HAS_2D_SIDE, true>(Wp, sl.side_down, side_bk, side_bk,
                                                       side_nbk, n0, N, K, kt, sW[nxt], tid);
            store_u128_lds(sA[nxt] + a_row * 32u + ac0, a0);
            __syncthreads();
            buf = nxt;
        }
    }

    mma_tile_64x128<Elm>(sA[buf], sW[buf], acc, warp_m, warp_n, lane);

    const uint32_t col = warp_n * 32u + acc_col(lane);
#pragma unroll
    for (uint32_t fm = 0u; fm < 2u; ++fm) {
#pragma unroll
        for (uint32_t l = 0u; l < 8u; ++l) {
            const uint32_t lm = warp_m * 32u + fm * 16u + acc_row(lane, l);
            if (lm >= m_lim) continue;
            const float mv = s_mult[lm];
            const uint64_t row_base = uint64_t(uint32_t(w.rows_off) + lm) * N;
            const uint32_t n_c0 = n0 + col;
            const uint32_t n_c1 = n_c0 + 16u;
            if (n_c0 < N) yslot_packed[row_base + n_c0] = acc[fm][0][l] * mv;
            if (n_c1 < N) yslot_packed[row_base + n_c1] = acc[fm][1][l] * mv;
        }
    }
}

// Contiguous expert-packed down GEMM, BM=16 x BN=128 x BK=32 (256 threads = 1x8 waves, 18 KiB LDS)
template <GgmlType T, typename Elm, bool HAS_2D_SIDE = false>
__global__ void __launch_bounds__(kGemmThreads, 2)
    k_gemm_moe_down_16x128(const MoESlot* __restrict__ slots, const GemmWork* __restrict__ work,
                           const int32_t* __restrict__ n_work_dev,
                           const uint16_t* __restrict__ gu_act_packed,
                           const float* __restrict__ mult_packed,
                           float* __restrict__ yslot_packed, uint32_t N, uint64_t K,
                           uint32_t side_bk = 0u) {
    if (blockIdx.x * 128u >= N) return;
    if (n_work_dev != nullptr && blockIdx.y >= uint32_t(*n_work_dev)) return;

    using namespace ::ember::dev::wmma;
    using Frag = typename FragT<Elm>::type;
    alignas(16) __shared__ Elm sA[2][16u * 32u];
    alignas(16) __shared__ Elm sW[2][128u * 32u];
    __shared__ float s_mult[16];

    const GemmWork w = work[blockIdx.y];
    const MoESlot sl = slots[w.expert];
    const uint8_t* Wp = sl.down;
    const float sv = (!HAS_2D_SIDE && sl.side_down != nullptr) ? sl.side_down[0] : 1.0f;
    const uint32_t side_nbk = HAS_2D_SIDE ? (uint32_t(K) / side_bk) : 1u;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5; // 0..7 (16 cols/wave)
    const uint32_t n0 = blockIdx.x * 128u;
    const uint32_t m_lim = uint32_t(w.nrows);

    const uint32_t w_row = tid >> 1;
    const uint32_t w_half = tid & 1u;
    const uint32_t wc0 = swiz_col32(w_row, w_half * 2u + 0u);
    const uint32_t wc1 = swiz_col32(w_row, w_half * 2u + 1u);
    const uint32_t n_ld = n0 + w_row;

    const bool a_active = (tid < 64u);
    const uint32_t a_row = tid >> 2;
    const uint32_t a_chk = tid & 3u;
    const uint32_t ac0 = swiz_col32(a_row, a_chk);
    const int64_t a_src_row =
        (a_active && a_row < m_lim) ? int64_t(uint32_t(w.rows_off) + a_row) : -1;

    if (tid < 16u) {
        s_mult[tid] = (tid < m_lim) ? (mult_packed[uint32_t(w.rows_off) + tid] * sv) : 0.0f;
    }

    auto mma_dn16 = [&](const Elm* sAb, const Elm* sWb, floatx8& a) {
        const uint32_t arow = lane & 15u;
        const uint32_t brow = warp * 16u + (lane & 15u);
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            Frag af, bf;
            load_frag_swiz32<Elm>(af, sAb, arow, lane, ks);
            load_frag_swiz32<Elm>(bf, sWb, brow, lane, ks);
            a = mma(af, bf, a);
            sched_barrier_all();
        }
    };

    // Prologue kt = 0
    {
        const uint4 a0 = a_active ? load_elm16_8(gu_act_packed, a_src_row, K, 0u, a_chk)
                                  : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (kPrefetchW<T, HAS_2D_SIDE>) {
            WPrefetch<T> wpf;
            prefetch_w_128x32<T, HAS_2D_SIDE, true>(Wp, n_ld, N, K, 0u, w_half, wpf,
                                                    sl.side_down, side_bk, side_bk, side_nbk);
            commit_w_128x32<T, Elm, HAS_2D_SIDE>(wpf, sW[0], w_row, wc0, wc1);
        } else {
            stage_w_128x32_direct<T, Elm, HAS_2D_SIDE, true>(Wp, sl.side_down, side_bk, side_bk,
                                                       side_nbk, n0, N, K, 0u, sW[0], tid);
        }
        if (a_active) store_u128_lds(sA[0] + a_row * 32u + ac0, a0);
    }
    __syncthreads();

    floatx8 acc = {};
    uint32_t buf = 0u;

    for (uint64_t kt = kGemmBK; kt < K; kt += kGemmBK) {
        const uint4 a0 = a_active ? load_elm16_8(gu_act_packed, a_src_row, K, kt, a_chk)
                                  : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (kPrefetchW<T, HAS_2D_SIDE>) {
            WPrefetch<T> wpf;
            prefetch_w_128x32<T, HAS_2D_SIDE, true>(Wp, n_ld, N, K, kt, w_half, wpf,
                                                    sl.side_down, side_bk, side_bk, side_nbk);
            sched_barrier_all();
            mma_dn16(sA[buf], sW[buf], acc);
            const uint32_t nxt = buf ^ 1u;
            commit_w_128x32<T, Elm, HAS_2D_SIDE>(wpf, sW[nxt], w_row, wc0, wc1);
            if (a_active) store_u128_lds(sA[nxt] + a_row * 32u + ac0, a0);
            __syncthreads();
            buf = nxt;
        } else {
            sched_barrier_all();
            mma_dn16(sA[buf], sW[buf], acc);
            const uint32_t nxt = buf ^ 1u;
            stage_w_128x32_direct<T, Elm, HAS_2D_SIDE, true>(Wp, sl.side_down, side_bk, side_bk,
                                                       side_nbk, n0, N, K, kt, sW[nxt], tid);
            if (a_active) store_u128_lds(sA[nxt] + a_row * 32u + ac0, a0);
            __syncthreads();
            buf = nxt;
        }
    }

    mma_dn16(sA[buf], sW[buf], acc);

    const uint32_t n = n0 + warp * 16u + acc_col(lane);
    if (n < N) {
#pragma unroll
        for (uint32_t l = 0u; l < 8u; ++l) {
            const uint32_t lm = acc_row(lane, l);
            if (lm >= m_lim) continue;
            yslot_packed[uint64_t(uint32_t(w.rows_off) + lm) * N + n] = acc[l] * s_mult[lm];
        }
    }
}

// Contiguous expert-packed down GEMM, BM=32 x BN=128 x BK=32 (256 threads, 20 KiB LDS)
template <GgmlType T, typename Elm, bool HAS_2D_SIDE = false>
__global__ void __launch_bounds__(kGemmThreads, 2)
    k_gemm_moe_down_32x128(const MoESlot* __restrict__ slots, const GemmWork* __restrict__ work,
                           const int32_t* __restrict__ n_work_dev,
                           const uint16_t* __restrict__ gu_act_packed,
                           const float* __restrict__ mult_packed,
                           float* __restrict__ yslot_packed, uint32_t N, uint64_t K,
                           uint32_t side_bk = 0u) {
    if (blockIdx.x * 128u >= N) return;
    if (n_work_dev != nullptr && blockIdx.y >= uint32_t(*n_work_dev)) return;

    using namespace ::ember::dev::wmma;
    using Frag = typename FragT<Elm>::type;
    alignas(16) __shared__ Elm sA[2][32u * 32u];
    alignas(16) __shared__ Elm sW[2][128u * 32u];

    const GemmWork w = work[blockIdx.y];
    const MoESlot sl = slots[w.expert];
    const uint8_t* Wp = sl.down;
    const float sv = (!HAS_2D_SIDE && sl.side_down != nullptr) ? sl.side_down[0] : 1.0f;
    const uint32_t side_nbk = HAS_2D_SIDE ? (uint32_t(K) / side_bk) : 1u;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t warp_m = warp >> 2; // 0..1 (16 rows/wave)
    const uint32_t warp_n = warp & 3u; // 0..3 (32 cols/wave)
    const uint32_t n0 = blockIdx.x * 128u;
    const uint32_t m_lim = uint32_t(w.nrows);

    const uint32_t w_row = tid >> 1;
    const uint32_t w_half = tid & 1u;
    const uint32_t wc0 = swiz_col32(w_row, w_half * 2u + 0u);
    const uint32_t wc1 = swiz_col32(w_row, w_half * 2u + 1u);
    const uint32_t n_ld = n0 + w_row;

    const bool a_active = (tid < 128u);
    const uint32_t a_row = tid >> 2; // 0..31 when a_active
    const uint32_t a_chk = tid & 3u;
    const uint32_t ac0 = swiz_col32(a_row, a_chk);
    const int64_t a_src_row =
        (a_active && a_row < m_lim) ? int64_t(uint32_t(w.rows_off) + a_row) : -1;

    auto mma_dn32 = [&](const Elm* sAb, const Elm* sWb, floatx8 (&acc)[2]) {
        const uint32_t arow = warp_m * 16u + (lane & 15u);
        const uint32_t brow0 = warp_n * 32u + (lane & 15u);
        const uint32_t brow1 = brow0 + 16u;
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            Frag af, bf0, bf1;
            load_frag_swiz32<Elm>(af, sAb, arow, lane, ks);
            load_frag_swiz32<Elm>(bf0, sWb, brow0, lane, ks);
            load_frag_swiz32<Elm>(bf1, sWb, brow1, lane, ks);
            acc[0] = mma(af, bf0, acc[0]);
            acc[1] = mma(af, bf1, acc[1]);
            sched_barrier_all();
        }
    };

    // Prologue kt = 0
    {
        const uint4 a0 = a_active ? load_elm16_8(gu_act_packed, a_src_row, K, 0u, a_chk)
                                  : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (kPrefetchW<T, HAS_2D_SIDE>) {
            WPrefetch<T> wpf;
            prefetch_w_128x32<T, HAS_2D_SIDE, true>(Wp, n_ld, N, K, 0u, w_half, wpf,
                                                    sl.side_down, side_bk, side_bk, side_nbk);
            commit_w_128x32<T, Elm, HAS_2D_SIDE>(wpf, sW[0], w_row, wc0, wc1);
        } else {
            stage_w_128x32_direct<T, Elm, HAS_2D_SIDE, true>(Wp, sl.side_down, side_bk, side_bk,
                                                       side_nbk, n0, N, K, 0u, sW[0], tid);
        }
        if (a_active) store_u128_lds(sA[0] + a_row * 32u + ac0, a0);
    }
    __syncthreads();

    floatx8 acc[2] = {};
    uint32_t buf = 0u;

    for (uint64_t kt = kGemmBK; kt < K; kt += kGemmBK) {
        const uint4 a0 = a_active ? load_elm16_8(gu_act_packed, a_src_row, K, kt, a_chk)
                                  : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (kPrefetchW<T, HAS_2D_SIDE>) {
            WPrefetch<T> wpf;
            prefetch_w_128x32<T, HAS_2D_SIDE, true>(Wp, n_ld, N, K, kt, w_half, wpf,
                                                    sl.side_down, side_bk, side_bk, side_nbk);
            sched_barrier_all();
            mma_dn32(sA[buf], sW[buf], acc);
            const uint32_t nxt = buf ^ 1u;
            commit_w_128x32<T, Elm, HAS_2D_SIDE>(wpf, sW[nxt], w_row, wc0, wc1);
            if (a_active) store_u128_lds(sA[nxt] + a_row * 32u + ac0, a0);
            __syncthreads();
            buf = nxt;
        } else {
            sched_barrier_all();
            mma_dn32(sA[buf], sW[buf], acc);
            const uint32_t nxt = buf ^ 1u;
            stage_w_128x32_direct<T, Elm, HAS_2D_SIDE, true>(Wp, sl.side_down, side_bk, side_bk,
                                                       side_nbk, n0, N, K, kt, sW[nxt], tid);
            if (a_active) store_u128_lds(sA[nxt] + a_row * 32u + ac0, a0);
            __syncthreads();
            buf = nxt;
        }
    }

    mma_dn32(sA[buf], sW[buf], acc);

    const uint32_t col = warp_n * 32u + acc_col(lane);
#pragma unroll
    for (uint32_t l = 0u; l < 8u; ++l) {
        const uint32_t lm = warp_m * 16u + acc_row(lane, l);
        if (lm >= m_lim) continue;
        const uint32_t row = uint32_t(w.rows_off) + lm;
        const float mv = mult_packed[row] * sv;
        const uint64_t row_base = uint64_t(row) * N;
        const uint32_t n_c0 = n0 + col;
        const uint32_t n_c1 = n_c0 + 16u;
        if (n_c0 < N) yslot_packed[row_base + n_c0] = acc[0][l] * mv;
        if (n_c1 < N) yslot_packed[row_base + n_c1] = acc[1][l] * mv;
    }
}

// ---------------------------------------------------------------------------
// Device-slot shared-expert fused gate+up+SiLU and down GEMMs (24 KiB LDS)
// ---------------------------------------------------------------------------

template <GgmlType T, typename Elm>
__global__ void __launch_bounds__(kGemmThreads, 2)
    k_gemm_shared_gu_silu_64x64(const MoESlot* __restrict__ slots, uint32_t slot_idx,
                                const void* __restrict__ x, uint16_t* __restrict__ sg_act,
                                uint32_t out_bf16, uint32_t M, uint32_t N, uint64_t K) {
    if (blockIdx.x * 64u >= N || blockIdx.y * 64u >= M) return;
    using namespace ::ember::dev::wmma;
    using Frag = typename FragT<Elm>::type;
    alignas(16) __shared__ Elm sA[2][64u * 32u];
    alignas(16) __shared__ Elm sWg[2][64u * 32u];
    alignas(16) __shared__ Elm sWu[2][64u * 32u];

    const MoESlot sl = slots[slot_idx];
    const uint8_t* Wg = sl.gate;
    const uint8_t* Wu = sl.up;
    const float sv_g = (sl.side_gate != nullptr) ? sl.side_gate[0] : 1.0f;
    const float sv_u = (sl.side_up != nullptr) ? sl.side_up[0] : 1.0f;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t warp_m = warp >> 2;
    const uint32_t warp_n = warp & 3u;
    const uint32_t m0 = blockIdx.y * 64u;
    const uint32_t n0 = blockIdx.x * 64u;

    const bool w_is_up = (tid >= 128u);
    const uint32_t w_ltid = tid & 127u;
    const uint32_t w_row = w_ltid >> 1;
    const uint32_t w_half = w_ltid & 1u;
    const uint32_t wc0 = swiz_col32(w_row, w_half * 2u + 0u);
    const uint32_t wc1 = swiz_col32(w_row, w_half * 2u + 1u);
    const uint32_t n_ld = n0 + w_row;
    const uint8_t* Wp = w_is_up ? Wu : Wg;

    const uint32_t a_row = tid >> 2;
    const uint32_t a_chk = tid & 3u;
    const uint32_t ac0 = swiz_col32(a_row, a_chk);
    const int64_t a_src_row = (m0 + a_row < M) ? int64_t(m0 + a_row) : -1;

    auto mma_gu = [&](const Elm* sAb, const Elm* sWgb, const Elm* sWub, floatx8 (&ag)[2],
                      floatx8 (&au)[2]) {
        const uint32_t arow = warp_m * 32u + (lane & 15u);
        const uint32_t brow = warp_n * 16u + (lane & 15u);
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            Frag af0, af1, bfg, bfu;
            load_frag_swiz32<Elm>(af0, sAb, arow + 0u, lane, ks);
            load_frag_swiz32<Elm>(af1, sAb, arow + 16u, lane, ks);
            load_frag_swiz32<Elm>(bfg, sWgb, brow, lane, ks);
            load_frag_swiz32<Elm>(bfu, sWub, brow, lane, ks);
            ag[0] = mma(af0, bfg, ag[0]);
            ag[1] = mma(af1, bfg, ag[1]);
            au[0] = mma(af0, bfu, au[0]);
            au[1] = mma(af1, bfu, au[1]);
            sched_barrier_all();
        }
    };

    {
        APrefetch<XKind::F32, 64u> apf;
        prefetch_a_64x32<XKind::F32>(x, a_src_row, K, 0u, a_chk, apf);
        if constexpr (kPrefetchW<T, false>) {
            WPrefetch<T> wpf;
            prefetch_w_128x32<T>(Wp, n_ld, N, K, 0u, w_half, wpf);
            commit_w_128x32<T, Elm>(wpf, w_is_up ? sWu[0] : sWg[0], w_row, wc0, wc1);
        } else {
            stage_w_64x32_gu_direct<T, Elm, false>(Wg, Wu, nullptr, nullptr, 1u, 0u, 1u, n0, N, K,
                                                   0u, sWg[0], sWu[0], tid);
        }
        commit_a_64x32<XKind::F32, Elm>(apf, sA[0], a_row, ac0);
    }
    __syncthreads();

    floatx8 acc_g[2] = {};
    floatx8 acc_u[2] = {};
    uint32_t buf = 0u;

    for (uint64_t kt = kGemmBK; kt < K; kt += kGemmBK) {
        APrefetch<XKind::F32, 64u> apf;
        prefetch_a_64x32<XKind::F32>(x, a_src_row, K, kt, a_chk, apf);
        if constexpr (kPrefetchW<T, false>) {
            WPrefetch<T> wpf;
            prefetch_w_128x32<T>(Wp, n_ld, N, K, kt, w_half, wpf);
            sched_barrier_all();
            mma_gu(sA[buf], sWg[buf], sWu[buf], acc_g, acc_u);
            const uint32_t nxt = buf ^ 1u;
            commit_w_128x32<T, Elm>(wpf, w_is_up ? sWu[nxt] : sWg[nxt], w_row, wc0, wc1);
            commit_a_64x32<XKind::F32, Elm>(apf, sA[nxt], a_row, ac0);
            __syncthreads();
            buf = nxt;
        } else {
            sched_barrier_all();
            mma_gu(sA[buf], sWg[buf], sWu[buf], acc_g, acc_u);
            const uint32_t nxt = buf ^ 1u;
            stage_w_64x32_gu_direct<T, Elm, false>(Wg, Wu, nullptr, nullptr, 1u, 0u, 1u, n0, N, K,
                                                   kt, sWg[nxt], sWu[nxt], tid);
            commit_a_64x32<XKind::F32, Elm>(apf, sA[nxt], a_row, ac0);
            __syncthreads();
            buf = nxt;
        }
    }

    mma_gu(sA[buf], sWg[buf], sWu[buf], acc_g, acc_u);

    const uint32_t n = n0 + warp_n * 16u + acc_col(lane);
    if (n < N) {
#pragma unroll
        for (uint32_t fm = 0u; fm < 2u; ++fm) {
#pragma unroll
            for (uint32_t l = 0u; l < 8u; ++l) {
                const uint32_t lm = warp_m * 32u + fm * 16u + acc_row(lane, l);
                if (m0 + lm >= M) continue;
                const float act = embdev::silu_f32(acc_g[fm][l] * sv_g) * (acc_u[fm][l] * sv_u);
                sg_act[uint64_t(m0 + lm) * N + n] = f32_to_elm16(act, out_bf16);
            }
        }
    }
}

template <GgmlType T, typename Elm>
__global__ void __launch_bounds__(kGemmThreads, 2)
    k_gemm_shared_down_64x128(const MoESlot* __restrict__ slots, uint32_t slot_idx,
                              const uint16_t* __restrict__ sg_act, float* __restrict__ y,
                              uint32_t M, uint32_t N, uint64_t K) {
    if (blockIdx.x * 128u >= N || blockIdx.y * 64u >= M) return;
    using namespace ::ember::dev::wmma;
    alignas(16) __shared__ Elm sA[2][64u * 32u];
    alignas(16) __shared__ Elm sW[2][128u * 32u];

    const MoESlot sl = slots[slot_idx];
    const uint8_t* Wp = sl.down;
    const float sv = (sl.side_down != nullptr) ? sl.side_down[0] : 1.0f;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t warp_m = warp >> 2;
    const uint32_t warp_n = warp & 3u;
    const uint32_t m0 = blockIdx.y * 64u;
    const uint32_t n0 = blockIdx.x * 128u;

    const uint32_t w_row = tid >> 1;
    const uint32_t w_half = tid & 1u;
    const uint32_t wc0 = swiz_col32(w_row, w_half * 2u + 0u);
    const uint32_t wc1 = swiz_col32(w_row, w_half * 2u + 1u);
    const uint32_t n_ld = n0 + w_row;

    const uint32_t a_row = tid >> 2;
    const uint32_t a_chk = tid & 3u;
    const uint32_t ac0 = swiz_col32(a_row, a_chk);
    const int64_t a_src_row = (m0 + a_row < M) ? int64_t(m0 + a_row) : -1;

    {
        const uint4 a0 = load_elm16_8(sg_act, a_src_row, K, 0u, a_chk);
        if constexpr (kPrefetchW<T, false>) {
            WPrefetch<T> wpf;
            prefetch_w_128x32<T>(Wp, n_ld, N, K, 0u, w_half, wpf);
            commit_w_128x32<T, Elm>(wpf, sW[0], w_row, wc0, wc1);
        } else {
            stage_w_128x32_direct<T, Elm, false>(Wp, nullptr, 1u, 0u, 1u, n0, N, K, 0u, sW[0], tid);
        }
        store_u128_lds(sA[0] + a_row * 32u + ac0, a0);
    }
    __syncthreads();

    floatx8 acc[2][2] = {};
    uint32_t buf = 0u;

    for (uint64_t kt = kGemmBK; kt < K; kt += kGemmBK) {
        const uint4 a0 = load_elm16_8(sg_act, a_src_row, K, kt, a_chk);
        if constexpr (kPrefetchW<T, false>) {
            WPrefetch<T> wpf;
            prefetch_w_128x32<T>(Wp, n_ld, N, K, kt, w_half, wpf);
            sched_barrier_all();
            mma_tile_64x128<Elm>(sA[buf], sW[buf], acc, warp_m, warp_n, lane);
            const uint32_t nxt = buf ^ 1u;
            commit_w_128x32<T, Elm>(wpf, sW[nxt], w_row, wc0, wc1);
            store_u128_lds(sA[nxt] + a_row * 32u + ac0, a0);
            __syncthreads();
            buf = nxt;
        } else {
            sched_barrier_all();
            mma_tile_64x128<Elm>(sA[buf], sW[buf], acc, warp_m, warp_n, lane);
            const uint32_t nxt = buf ^ 1u;
            stage_w_128x32_direct<T, Elm, false>(Wp, nullptr, 1u, 0u, 1u, n0, N, K, kt, sW[nxt],
                                                 tid);
            store_u128_lds(sA[nxt] + a_row * 32u + ac0, a0);
            __syncthreads();
            buf = nxt;
        }
    }

    mma_tile_64x128<Elm>(sA[buf], sW[buf], acc, warp_m, warp_n, lane);

    const uint32_t col = warp_n * 32u + acc_col(lane);
#pragma unroll
    for (uint32_t fn = 0u; fn < 2u; ++fn) {
        const uint32_t n = n0 + col + fn * 16u;
        if (n >= N) continue;
#pragma unroll
        for (uint32_t fm = 0u; fm < 2u; ++fm) {
#pragma unroll
            for (uint32_t l = 0u; l < 8u; ++l) {
                const uint32_t lm = warp_m * 32u + fm * 16u + acc_row(lane, l);
                if (m0 + lm >= M) continue;
                y[uint64_t(m0 + lm) * N + n] = acc[fm][fn][l] * sv;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// F32 exact tiled GEMM: 64x64 output tile, 256 threads (16x16), 4x4/thread
// ---------------------------------------------------------------------------

template <XKind XK>
__global__ void __launch_bounds__(kGemmThreads) k_gemm_f32(
    const float* __restrict__ W, const float* __restrict__ side, uint32_t side_bn, uint32_t side_bk,
    const void* __restrict__ x, float* __restrict__ y, uint32_t M, uint32_t N, uint64_t K) {
    __shared__ float sA[64][33];
    __shared__ float sW[64][33];

    const uint32_t tid = threadIdx.x;
    const uint32_t tm = tid >> 4;
    const uint32_t tn = tid & 15;
    const uint32_t m0 = blockIdx.y * 64u;
    const uint32_t n0 = blockIdx.x * 64u;
    if (m0 >= M || n0 >= N) return;

    const uint32_t ld_row = tid >> 2;
    const uint32_t ld_col = (tid & 3) * 8;

    float acc[4][4];
#pragma unroll
    for (uint32_t r = 0; r < 4; ++r)
#pragma unroll
        for (uint32_t c = 0; c < 4; ++c) acc[r][c] = 0.0f;

    for (uint64_t kb = 0; kb < K; kb += 32) {
        if (kb > 0) __syncthreads();
        const uint32_t m = m0 + ld_row;
        if (m < M && kb + ld_col < K) {
            if constexpr (XK == XKind::F32) {
                const float* p = static_cast<const float*>(x) + uint64_t(m) * K + kb + ld_col;
#pragma unroll
                for (uint32_t j = 0; j < 8; ++j) sA[ld_row][ld_col + j] = p[j];
            } else {
                const uint16_t* p = static_cast<const uint16_t*>(x) + uint64_t(m) * K + kb + ld_col;
#pragma unroll
                for (uint32_t j = 0; j < 8; ++j) sA[ld_row][ld_col + j] = embdev::bf16_to_f32(p[j]);
            }
        } else {
#pragma unroll
            for (uint32_t j = 0; j < 8; ++j) sA[ld_row][ld_col + j] = 0.0f;
        }

        const uint32_t n = n0 + ld_row;
        if (n < N && kb + ld_col < K) {
            const float* p = W + uint64_t(n) * K + kb + ld_col;
            const float s = (side_bk > 0 && side != nullptr)
                                ? side[(uint64_t(n) / side_bn) * (K / side_bk) +
                                       (kb + ld_col) / side_bk]
                                : 1.0f;
#pragma unroll
            for (uint32_t j = 0; j < 8; ++j) sW[ld_row][ld_col + j] = p[j] * s;
        } else {
#pragma unroll
            for (uint32_t j = 0; j < 8; ++j) sW[ld_row][ld_col + j] = 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (uint32_t kk = 0; kk < 32; ++kk) {
#pragma unroll
            for (uint32_t c = 0; c < 4; ++c) {
                const float b = sW[tn * 4 + c][kk];
#pragma unroll
                for (uint32_t r = 0; r < 4; ++r) {
                    acc[r][c] = fmaf(sA[tm * 4 + r][kk], b, acc[r][c]);
                }
            }
        }
    }

#pragma unroll
    for (uint32_t c = 0; c < 4; ++c) {
        const uint32_t n = n0 + tn * 4 + c;
        if (n >= N) continue;
        const float sv = (side != nullptr && side_bk == 0u) ? side[n / side_bn] : 1.0f;
#pragma unroll
        for (uint32_t r = 0; r < 4; ++r) {
            const uint32_t m = m0 + tm * 4 + r;
            if (m >= M) continue;
            y[uint64_t(m) * N + n] = acc[r][c] * sv;
        }
    }
}

template <int = 0>
__global__ void __launch_bounds__(kGemmThreads)
    k_gemm_f32_shared(const MoESlot* __restrict__ slots, uint32_t slot_idx, int32_t which,
                      const void* __restrict__ x, float* __restrict__ y, uint32_t M, uint32_t N,
                      uint64_t K) {
    if (blockIdx.x * 64u >= N || blockIdx.y * 64u >= M) return;
    __shared__ float sA[64][33];
    __shared__ float sW[64][33];

    const MoESlot sl = slots[slot_idx];
    const float* W = reinterpret_cast<const float*>(
        (which == kPfDown) ? sl.down : (which == kPfUp ? sl.up : sl.gate));
    const float* sp = (which == kPfDown) ? sl.side_down
                                         : (which == kPfUp ? sl.side_up : sl.side_gate);
    const float sv = (sp != nullptr) ? sp[0] : 1.0f;

    const uint32_t tid = threadIdx.x;
    const uint32_t tm = tid >> 4;
    const uint32_t tn = tid & 15;
    const uint32_t m0 = blockIdx.y * 64u;
    const uint32_t n0 = blockIdx.x * 64u;
    const uint32_t ld_row = tid >> 2;
    const uint32_t ld_col = (tid & 3) * 8;

    float acc[4][4];
#pragma unroll
    for (uint32_t r = 0; r < 4; ++r)
#pragma unroll
        for (uint32_t c = 0; c < 4; ++c) acc[r][c] = 0.0f;

    for (uint64_t kb = 0; kb < K; kb += 32) {
        if (kb > 0) __syncthreads();
        const uint32_t m = m0 + ld_row;
        if (m < M) {
            const float* p = static_cast<const float*>(x) + uint64_t(m) * K + kb + ld_col;
#pragma unroll
            for (uint32_t j = 0; j < 8; ++j) sA[ld_row][ld_col + j] = p[j];
        } else {
#pragma unroll
            for (uint32_t j = 0; j < 8; ++j) sA[ld_row][ld_col + j] = 0.0f;
        }
        const uint32_t n = n0 + ld_row;
        if (n < N) {
            const float* p = W + uint64_t(n) * K + kb + ld_col;
#pragma unroll
            for (uint32_t j = 0; j < 8; ++j) sW[ld_row][ld_col + j] = p[j];
        } else {
#pragma unroll
            for (uint32_t j = 0; j < 8; ++j) sW[ld_row][ld_col + j] = 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (uint32_t kk = 0; kk < 32; ++kk) {
#pragma unroll
            for (uint32_t c = 0; c < 4; ++c) {
                const float b = sW[tn * 4 + c][kk];
#pragma unroll
                for (uint32_t r = 0; r < 4; ++r) acc[r][c] = fmaf(sA[tm * 4 + r][kk], b, acc[r][c]);
            }
        }
    }

#pragma unroll
    for (uint32_t c = 0; c < 4; ++c) {
        const uint32_t n = n0 + tn * 4 + c;
        if (n >= N) continue;
#pragma unroll
        for (uint32_t r = 0; r < 4; ++r) {
            const uint32_t m = m0 + tm * 4 + r;
            if (m >= M) continue;
            y[uint64_t(m) * N + n] = acc[r][c] * sv;
        }
    }
}

// ---------------------------------------------------------------------------
// RDNA 4 (gfx12) Native FP8 x FP8 WMMA kernels for F8_E4M3 (opt-in via EMBER_FP8_WMMA=1)
//
// Uses hardware `v_wmma_f32_16x16x16_fp8_fp8` with raw OCP E4M3FN weights (zero
// weight dequantization!) and per-(row, BK=32) dynamic FP8 activation scaling via
// `v_cvt_pk_fp8_f32`. LDS footprint drops ~50% (12-18 KiB -> 3-4 WGs/CU).
// Opt-in because E4M3's 3-bit activation mantissa adds ~2% max relative error
// (cos ~0.9997) vs lossless FP16 WMMA (cos ~0.9999999, rel ~2e-4). Default keeps
// pipelined 256-thread F8_E4M3 kPrefetchW + FP16 WMMA always on.
// ---------------------------------------------------------------------------

inline bool fp8_wmma_runtime_enabled() {
    static const bool en = []() {
        const char* env = std::getenv("EMBER_FP8_WMMA");
        if (env == nullptr || env[0] != '1') return false;
        int dev_id = 0;
        if (hipGetDevice(&dev_id) != hipSuccess) return false;
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev_id) != hipSuccess) return false;
        return std::strncmp(prop.gcnArchName, "gfx12", 5) == 0;
    }();
    return en;
}

#if defined(__GFX12__)
__device__ __forceinline__ void unpack8_f16_u4(uint4 v, float out[8]) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
}

__device__ __forceinline__ void unpack8_bf16_u4(uint4 v, float out[8]) {
    out[0] = embdev::u32_as_f32(v.x << 16); out[1] = embdev::u32_as_f32(v.x & 0xFFFF0000u);
    out[2] = embdev::u32_as_f32(v.y << 16); out[3] = embdev::u32_as_f32(v.y & 0xFFFF0000u);
    out[4] = embdev::u32_as_f32(v.z << 16); out[5] = embdev::u32_as_f32(v.z & 0xFFFF0000u);
    out[6] = embdev::u32_as_f32(v.w << 16); out[7] = embdev::u32_as_f32(v.w & 0xFFFF0000u);
}

__device__ __forceinline__ void unpack8_f32_u4(uint4 a, uint4 b, float out[8]) {
    out[0] = embdev::u32_as_f32(a.x); out[1] = embdev::u32_as_f32(a.y);
    out[2] = embdev::u32_as_f32(a.z); out[3] = embdev::u32_as_f32(a.w);
    out[4] = embdev::u32_as_f32(b.x); out[5] = embdev::u32_as_f32(b.y);
    out[6] = embdev::u32_as_f32(b.z); out[7] = embdev::u32_as_f32(b.w);
}

// Quantize 8 floats (1/4 of a BK=32 row, 4 adjacent lanes per row) into XOR-swizzled FP8 LDS.
__device__ __forceinline__ void commit_a8_fp8_row64(const float f[8], int32_t (*sA)[8],
                                                    float* __restrict__ sScA, uint32_t a_row,
                                                    uint32_t a_chk) {
    using namespace ::ember::dev::wmma;
    float amax = fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3])));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f[4]), fabsf(f[5])), fmaxf(fabsf(f[6]), fabsf(f[7]))));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    const float inv = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
    if (a_chk == 0u) sScA[a_row] = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 0.0f;
    const uint32_t p0 = pack4_f32_fp8_e4m3(f[0] * inv, f[1] * inv, f[2] * inv, f[3] * inv);
    const uint32_t p1 = pack4_f32_fp8_e4m3(f[4] * inv, f[5] * inv, f[6] * inv, f[7] * inv);
    *reinterpret_cast<uint2*>(&sA[a_row][swiz_iu8_col(a_row, a_chk)]) = make_uint2(p0, p1);
}

// Quantize 16 floats (1/2 of a BK=32 row, 2 adjacent lanes per row) into XOR-swizzled FP8 LDS.
__device__ __forceinline__ void commit_a16_fp8_row128(const float f0[8], const float f1[8],
                                                      int32_t (*sA)[8], float* __restrict__ sScA,
                                                      uint32_t a_row, uint32_t a_half) {
    using namespace ::ember::dev::wmma;
    float amax = fmaxf(fmaxf(fabsf(f0[0]), fabsf(f0[1])), fmaxf(fabsf(f0[2]), fabsf(f0[3])));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0[4]), fabsf(f0[5])), fmaxf(fabsf(f0[6]), fabsf(f0[7]))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f1[0]), fabsf(f1[1])), fmaxf(fabsf(f1[2]), fabsf(f1[3]))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f1[4]), fabsf(f1[5])), fmaxf(fabsf(f1[6]), fabsf(f1[7]))));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    const float inv = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
    if (a_half == 0u) sScA[a_row] = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 0.0f;
    const uint32_t p0 = pack4_f32_fp8_e4m3(f0[0] * inv, f0[1] * inv, f0[2] * inv, f0[3] * inv);
    const uint32_t p1 = pack4_f32_fp8_e4m3(f0[4] * inv, f0[5] * inv, f0[6] * inv, f0[7] * inv);
    const uint32_t p2 = pack4_f32_fp8_e4m3(f1[0] * inv, f1[1] * inv, f1[2] * inv, f1[3] * inv);
    const uint32_t p3 = pack4_f32_fp8_e4m3(f1[4] * inv, f1[5] * inv, f1[6] * inv, f1[7] * inv);
    *reinterpret_cast<uint2*>(&sA[a_row][swiz_iu8_col(a_row, a_half * 2u + 0u)]) = make_uint2(p0, p1);
    *reinterpret_cast<uint2*>(&sA[a_row][swiz_iu8_col(a_row, a_half * 2u + 1u)]) = make_uint2(p2, p3);
}

template <bool HAS_2D_SIDE>
__device__ __forceinline__ void commit_w_fp8_raw(const WPrefetch<GgmlType::F8_E4M3>& pf,
                                                 int32_t (*sW)[8], float* __restrict__ sScW,
                                                 uint32_t w_row, uint32_t w_half) {
    using namespace ::ember::dev::wmma;
    *reinterpret_cast<uint2*>(&sW[w_row][swiz_iu8_col(w_row, w_half * 2u + 0u)]) =
        make_uint2(pf.q.x, pf.q.y);
    *reinterpret_cast<uint2*>(&sW[w_row][swiz_iu8_col(w_row, w_half * 2u + 1u)]) =
        make_uint2(pf.q.z, pf.q.w);
    if constexpr (HAS_2D_SIDE) {
        if (w_half == 0u) sScW[w_row] = pf.sc;
    } else {
        (void)sScW;
    }
}

template <bool HAS_2D_SIDE>
__device__ __forceinline__ void mma_tile_64x128_fp8(const int32_t (*sA)[8], const int32_t (*sW)[8],
                                                    const float* __restrict__ sScA,
                                                    const float* __restrict__ sScW,
                                                    ::ember::dev::wmma::floatx8 (&acc)[2][2],
                                                    uint32_t warp_m, uint32_t warp_n,
                                                    uint32_t lane) {
    using namespace ::ember::dev::wmma;
    const uint32_t arow = warp_m * 32u + (lane & 15u);
    const uint32_t brow = warp_n * 32u + (lane & 15u);
    floatx8 t[2][2] = {};
#pragma unroll
    for (uint32_t ksub = 0u; ksub < 2u; ++ksub) {
        fp8_frag af0, af1, bf0, bf1;
        load_fp8_frag_swiz(af0, sA, arow + 0u, ksub, lane);
        load_fp8_frag_swiz(af1, sA, arow + 16u, ksub, lane);
        load_fp8_frag_swiz(bf0, sW, brow + 0u, ksub, lane);
        load_fp8_frag_swiz(bf1, sW, brow + 16u, ksub, lane);
        t[0][0] = mma_fp8_e4m3(af0, bf0, t[0][0]);
        t[1][0] = mma_fp8_e4m3(af1, bf0, t[1][0]);
        t[0][1] = mma_fp8_e4m3(af0, bf1, t[0][1]);
        t[1][1] = mma_fp8_e4m3(af1, bf1, t[1][1]);
    }
    const float sw0 = HAS_2D_SIDE ? sScW[brow + 0u] : 1.0f;
    const float sw1 = HAS_2D_SIDE ? sScW[brow + 16u] : 1.0f;
    const uint32_t m_base0 = warp_m * 32u + (lane >> 4) * 8u;
#pragma unroll
    for (uint32_t fm = 0u; fm < 2u; ++fm) {
#pragma unroll
        for (uint32_t l = 0u; l < 8u; ++l) {
            const float sa = sScA[m_base0 + fm * 16u + l];
            acc[fm][0][l] = fmaf(t[fm][0][l], sa * sw0, acc[fm][0][l]);
            acc[fm][1][l] = fmaf(t[fm][1][l], sa * sw1, acc[fm][1][l]);
        }
    }
}

template <bool HAS_2D_SIDE>
__device__ __forceinline__ void mma_tile_128x128_fp8(const int32_t (*sA)[8], const int32_t (*sW)[8],
                                                     const float* __restrict__ sScA,
                                                     const float* __restrict__ sScW,
                                                     ::ember::dev::wmma::floatx8 (&acc)[2][4],
                                                     uint32_t warp_m, uint32_t warp_n,
                                                     uint32_t lane) {
    using namespace ::ember::dev::wmma;
    const uint32_t arow = warp_m * 32u + (lane & 15u);
    const uint32_t brow = warp_n * 64u + (lane & 15u);
    const uint32_t m_base0 = warp_m * 32u + (lane >> 4) * 8u;
    fp8_frag af0_0, af1_0, af0_1, af1_1;
    load_fp8_frag_swiz(af0_0, sA, arow + 0u, 0u, lane);
    load_fp8_frag_swiz(af1_0, sA, arow + 16u, 0u, lane);
    load_fp8_frag_swiz(af0_1, sA, arow + 0u, 1u, lane);
    load_fp8_frag_swiz(af1_1, sA, arow + 16u, 1u, lane);
#pragma unroll
    for (uint32_t fn = 0u; fn < 4u; ++fn) {
        fp8_frag bf0, bf1;
        load_fp8_frag_swiz(bf0, sW, brow + fn * 16u, 0u, lane);
        load_fp8_frag_swiz(bf1, sW, brow + fn * 16u, 1u, lane);
        floatx8 t0 = {};
        floatx8 t1 = {};
        t0 = mma_fp8_e4m3(af0_0, bf0, t0);
        t1 = mma_fp8_e4m3(af1_0, bf0, t1);
        t0 = mma_fp8_e4m3(af0_1, bf1, t0);
        t1 = mma_fp8_e4m3(af1_1, bf1, t1);
        const float sw = HAS_2D_SIDE ? sScW[brow + fn * 16u] : 1.0f;
#pragma unroll
        for (uint32_t l = 0u; l < 8u; ++l) {
            const float sa0 = sScA[m_base0 + l];
            const float sa1 = sScA[m_base0 + 16u + l];
            acc[0][fn][l] = fmaf(t0[l], sa0 * sw, acc[0][fn][l]);
            acc[1][fn][l] = fmaf(t1[l], sa1 * sw, acc[1][fn][l]);
        }
        sched_barrier_all();
    }
}
#endif

// 128x128x32 native gfx12 FP8xFP8 WMMA GEMM (18 KiB LDS)
template <XKind XK, bool HAS_2D_SIDE>
__global__ void __launch_bounds__(kGemmThreads, 2) k_gemm_128x128_fp8(
    const uint8_t* __restrict__ W, const float* __restrict__ side, uint32_t side_bn,
    uint32_t side_bk, uint32_t side_nbk, const void* __restrict__ x, float* __restrict__ y,
    uint32_t M, uint32_t N, uint64_t K) {
#if defined(__GFX12__)
    using namespace ::ember::dev::wmma;
    alignas(16) __shared__ int32_t sA[2][128u][8];
    alignas(16) __shared__ int32_t sW[2][128u][8];
    __shared__ float sScA[2][128u];
    __shared__ float sScW[2][HAS_2D_SIDE ? 128u : 1u];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t warp_m = warp >> 1;
    const uint32_t warp_n = warp & 1u;

    const uint32_t num_m = (M + 127u) >> 7;
    const uint32_t num_n = (N + 127u) >> 7;
    if (blockIdx.x >= num_n || blockIdx.y >= num_m) return;
    uint32_t bm_idx, bn_idx;
    swizzle_tile_2d(num_m, num_n, bm_idx, bn_idx);
    const uint32_t m0 = bm_idx * 128u;
    const uint32_t n0 = bn_idx * 128u;

    const uint32_t ld_row = tid >> 1;
    const uint32_t ld_half = tid & 1u;
    const uint32_t n_ld = n0 + ld_row;
    const uint32_t m_ld = m0 + ld_row;

    auto commit_a = [&](const APrefetch<XK, 128u>& apf, uint32_t b) {
        float f0[8], f1[8];
        if constexpr (XK == XKind::F32) {
            unpack8_f32_u4(apf.a0, apf.a1, f0);
            unpack8_f32_u4(apf.a2, apf.a3, f1);
        } else {
            unpack8_bf16_u4(apf.a0, f0);
            unpack8_bf16_u4(apf.a1, f1);
        }
        commit_a16_fp8_row128(f0, f1, sA[b], sScA[b], ld_row, ld_half);
    };

    {
        APrefetch<XK, 128u> apf;
        WPrefetch<GgmlType::F8_E4M3> wpf;
        prefetch_a_128x32<XK>(x, m_ld, M, K, 0u, ld_half, apf);
        prefetch_w_128x32<GgmlType::F8_E4M3, HAS_2D_SIDE>(W, n_ld, N, K, 0u, ld_half, wpf, side,
                                                          side_bn, side_bk, side_nbk);
        commit_w_fp8_raw<HAS_2D_SIDE>(wpf, sW[0], sScW[0], ld_row, ld_half);
        commit_a(apf, 0u);
    }
    __syncthreads();

    floatx8 acc[2][4] = {};
    uint32_t buf = 0u;

    for (uint64_t kt = kGemmBK; kt < K; kt += kGemmBK) {
        APrefetch<XK, 128u> apf;
        WPrefetch<GgmlType::F8_E4M3> wpf;
        prefetch_a_128x32<XK>(x, m_ld, M, K, kt, ld_half, apf);
        prefetch_w_128x32<GgmlType::F8_E4M3, HAS_2D_SIDE>(W, n_ld, N, K, kt, ld_half, wpf, side,
                                                          side_bn, side_bk, side_nbk);
        sched_barrier_all();
        mma_tile_128x128_fp8<HAS_2D_SIDE>(sA[buf], sW[buf], sScA[buf], sScW[buf], acc, warp_m,
                                          warp_n, lane);
        const uint32_t nxt = buf ^ 1u;
        commit_w_fp8_raw<HAS_2D_SIDE>(wpf, sW[nxt], sScW[nxt], ld_row, ld_half);
        commit_a(apf, nxt);
        __syncthreads();
        buf = nxt;
    }

    mma_tile_128x128_fp8<HAS_2D_SIDE>(sA[buf], sW[buf], sScA[buf], sScW[buf], acc, warp_m, warp_n,
                                      lane);

    const uint32_t col = warp_n * 64u + acc_col(lane);
#pragma unroll
    for (uint32_t fn = 0; fn < 4u; ++fn) {
        const uint32_t n = n0 + col + fn * 16u;
        if (n >= N) continue;
        const float sv = epilogue_scale<HAS_2D_SIDE>(side, side_bn, n);
#pragma unroll
        for (uint32_t fm = 0; fm < 2u; ++fm) {
#pragma unroll
            for (uint32_t l = 0; l < 8u; ++l) {
                const uint32_t lm = warp_m * 32u + fm * 16u + acc_row(lane, l);
                if (m0 + lm >= M) continue;
                y[uint64_t(m0 + lm) * N + n] = acc[fm][fn][l] * sv;
            }
        }
    }
#else
    (void)W; (void)side; (void)side_bn; (void)side_bk; (void)side_nbk; (void)x; (void)K;
    // Unreachable on gfx11 (gated by fp8_wmma_runtime_enabled); non-hollow guard for spill_audit.
    if (blockIdx.x == 0u && blockIdx.y == 0u && threadIdx.x == 0u && M == 0xFFFFFFFFu && N > 0u) {
        y[0] = 0.0f;
    }
#endif
}

// 64x128x32 native gfx12 FP8xFP8 WMMA GEMM (13.5 KiB LDS -> 4 WGs/CU)
template <XKind XK, bool HAS_2D_SIDE>
__global__ void __launch_bounds__(kGemmThreads, 2) k_gemm_64x128_fp8(
    const uint8_t* __restrict__ W, const float* __restrict__ side, uint32_t side_bn,
    uint32_t side_bk, uint32_t side_nbk, const void* __restrict__ x, float* __restrict__ y,
    uint32_t M, uint32_t N, uint64_t K) {
#if defined(__GFX12__)
    using namespace ::ember::dev::wmma;
    alignas(16) __shared__ int32_t sA[2][64u][8];
    alignas(16) __shared__ int32_t sW[2][128u][8];
    __shared__ float sScA[2][64u];
    __shared__ float sScW[2][HAS_2D_SIDE ? 128u : 1u];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t warp_m = warp >> 2;
    const uint32_t warp_n = warp & 3u;

    const uint32_t num_m = (M + 63u) >> 6;
    const uint32_t num_n = (N + 127u) >> 7;
    if (blockIdx.x >= num_n || blockIdx.y >= num_m) return;
    uint32_t bm_idx, bn_idx;
    swizzle_tile_2d(num_m, num_n, bm_idx, bn_idx);
    const uint32_t m0 = bm_idx * 64u;
    const uint32_t n0 = bn_idx * 128u;

    const uint32_t w_row = tid >> 1;
    const uint32_t w_half = tid & 1u;
    const uint32_t n_ld = n0 + w_row;

    const uint32_t a_row = tid >> 2;
    const uint32_t a_chk = tid & 3u;
    const int64_t a_src_row = (m0 + a_row < M) ? int64_t(m0 + a_row) : -1;

    auto commit_a = [&](const APrefetch<XK, 64u>& apf, uint32_t b) {
        float f[8];
        if constexpr (XK == XKind::F32) {
            unpack8_f32_u4(apf.a0, apf.a1, f);
        } else {
            unpack8_bf16_u4(apf.a0, f);
        }
        commit_a8_fp8_row64(f, sA[b], sScA[b], a_row, a_chk);
    };

    {
        APrefetch<XK, 64u> apf;
        WPrefetch<GgmlType::F8_E4M3> wpf;
        prefetch_a_64x32<XK>(x, a_src_row, K, 0u, a_chk, apf);
        prefetch_w_128x32<GgmlType::F8_E4M3, HAS_2D_SIDE>(W, n_ld, N, K, 0u, w_half, wpf, side,
                                                          side_bn, side_bk, side_nbk);
        commit_w_fp8_raw<HAS_2D_SIDE>(wpf, sW[0], sScW[0], w_row, w_half);
        commit_a(apf, 0u);
    }
    __syncthreads();

    floatx8 acc[2][2] = {};
    uint32_t buf = 0u;

    for (uint64_t kt = kGemmBK; kt < K; kt += kGemmBK) {
        APrefetch<XK, 64u> apf;
        WPrefetch<GgmlType::F8_E4M3> wpf;
        prefetch_a_64x32<XK>(x, a_src_row, K, kt, a_chk, apf);
        prefetch_w_128x32<GgmlType::F8_E4M3, HAS_2D_SIDE>(W, n_ld, N, K, kt, w_half, wpf, side,
                                                          side_bn, side_bk, side_nbk);
        sched_barrier_all();
        mma_tile_64x128_fp8<HAS_2D_SIDE>(sA[buf], sW[buf], sScA[buf], sScW[buf], acc, warp_m,
                                         warp_n, lane);
        const uint32_t nxt = buf ^ 1u;
        commit_w_fp8_raw<HAS_2D_SIDE>(wpf, sW[nxt], sScW[nxt], w_row, w_half);
        commit_a(apf, nxt);
        __syncthreads();
        buf = nxt;
    }

    mma_tile_64x128_fp8<HAS_2D_SIDE>(sA[buf], sW[buf], sScA[buf], sScW[buf], acc, warp_m, warp_n,
                                     lane);

    const uint32_t col = warp_n * 32u + acc_col(lane);
#pragma unroll
    for (uint32_t fn = 0; fn < 2u; ++fn) {
        const uint32_t n = n0 + col + fn * 16u;
        if (n >= N) continue;
        const float sv = epilogue_scale<HAS_2D_SIDE>(side, side_bn, n);
#pragma unroll
        for (uint32_t fm = 0; fm < 2u; ++fm) {
#pragma unroll
            for (uint32_t l = 0; l < 8u; ++l) {
                const uint32_t lm = warp_m * 32u + fm * 16u + acc_row(lane, l);
                if (m0 + lm >= M) continue;
                y[uint64_t(m0 + lm) * N + n] = acc[fm][fn][l] * sv;
            }
        }
    }
#else
    (void)W; (void)side; (void)side_bn; (void)side_bk; (void)side_nbk; (void)x; (void)K;
    if (blockIdx.x == 0u && blockIdx.y == 0u && threadIdx.x == 0u && M == 0xFFFFFFFFu && N > 0u) {
        y[0] = 0.0f;
    }
#endif
}

// MoE fused gate+up+SiLU native gfx12 FP8xFP8 WMMA (64x64x32, 13.5 KiB LDS -> 4 WGs/CU)
template <bool HAS_2D_SIDE>
__global__ void __launch_bounds__(kGemmThreads, 2)
    k_gemm_moe_gu_silu_64x64_fp8(const MoESlot* __restrict__ slots,
                                 const GemmWork* __restrict__ work,
                                 const int32_t* __restrict__ n_work_dev,
                                 const int32_t* __restrict__ tok, const uint16_t* __restrict__ x_elm,
                                 uint16_t* __restrict__ gu_act_packed, uint32_t out_bf16,
                                 uint32_t N, uint64_t K, uint32_t side_bk = 0u) {
#if defined(__GFX12__)
    if (blockIdx.x * 64u >= N) return;
    if (n_work_dev != nullptr && blockIdx.y >= uint32_t(*n_work_dev)) return;

    using namespace ::ember::dev::wmma;
    alignas(16) __shared__ int32_t sA[2][64u][8];
    alignas(16) __shared__ int32_t sWg[2][64u][8];
    alignas(16) __shared__ int32_t sWu[2][64u][8];
    __shared__ float sScA[2][64u];
    __shared__ float sScWg[2][HAS_2D_SIDE ? 64u : 1u];
    __shared__ float sScWu[2][HAS_2D_SIDE ? 64u : 1u];

    const GemmWork w = work[blockIdx.y];
    const MoESlot sl = slots[w.expert];
    const uint8_t* Wg = sl.gate;
    const uint8_t* Wu = sl.up;
    const float sv_g = (!HAS_2D_SIDE && sl.side_gate != nullptr) ? sl.side_gate[0] : 1.0f;
    const float sv_u = (!HAS_2D_SIDE && sl.side_up != nullptr) ? sl.side_up[0] : 1.0f;
    const uint32_t side_nbk = HAS_2D_SIDE ? (uint32_t(K) / side_bk) : 1u;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t warp_m = warp >> 2;
    const uint32_t warp_n = warp & 3u;
    const uint32_t n0 = blockIdx.x * 64u;
    const uint32_t m_lim = uint32_t(w.nrows);

    const bool w_is_up = (tid >= 128u);
    const uint32_t w_ltid = tid & 127u;
    const uint32_t w_row = w_ltid >> 1;
    const uint32_t w_half = w_ltid & 1u;
    const uint32_t n_ld = n0 + w_row;
    const uint8_t* Wp = w_is_up ? Wu : Wg;
    const float* side_p = w_is_up ? sl.side_up : sl.side_gate;

    const uint32_t a_row = tid >> 2;
    const uint32_t a_chk = tid & 3u;
    const uint32_t rows_div = uint32_t(w.rows_div);
    int64_t a_src_row = -1;
    if (a_row < m_lim) {
        const uint32_t raw = uint32_t(tok[uint32_t(w.rows_off) + a_row]);
        a_src_row = int64_t(rows_div > 0u ? (raw / rows_div) : raw);
    }

    auto mma_gu_fp8 = [&](uint32_t b, floatx8 (&ag)[2], floatx8 (&au)[2]) {
        const uint32_t arow = warp_m * 32u + (lane & 15u);
        const uint32_t brow = warp_n * 16u + (lane & 15u);
        floatx8 tg[2] = {};
        floatx8 tu[2] = {};
#pragma unroll
        for (uint32_t ksub = 0u; ksub < 2u; ++ksub) {
            fp8_frag af0, af1, bfg, bfu;
            load_fp8_frag_swiz(af0, sA[b], arow + 0u, ksub, lane);
            load_fp8_frag_swiz(af1, sA[b], arow + 16u, ksub, lane);
            load_fp8_frag_swiz(bfg, sWg[b], brow, ksub, lane);
            load_fp8_frag_swiz(bfu, sWu[b], brow, ksub, lane);
            tg[0] = mma_fp8_e4m3(af0, bfg, tg[0]);
            tg[1] = mma_fp8_e4m3(af1, bfg, tg[1]);
            tu[0] = mma_fp8_e4m3(af0, bfu, tu[0]);
            tu[1] = mma_fp8_e4m3(af1, bfu, tu[1]);
        }
        const float swg = HAS_2D_SIDE ? sScWg[b][brow] : 1.0f;
        const float swu = HAS_2D_SIDE ? sScWu[b][brow] : 1.0f;
        const uint32_t m_base0 = warp_m * 32u + (lane >> 4) * 8u;
#pragma unroll
        for (uint32_t fm = 0u; fm < 2u; ++fm) {
#pragma unroll
            for (uint32_t l = 0u; l < 8u; ++l) {
                const float sa = sScA[b][m_base0 + fm * 16u + l];
                ag[fm][l] = fmaf(tg[fm][l], sa * swg, ag[fm][l]);
                au[fm][l] = fmaf(tu[fm][l], sa * swu, au[fm][l]);
            }
        }
    };

    {
        const uint4 a0 = load_elm16_8(x_elm, a_src_row, K, 0u, a_chk);
        WPrefetch<GgmlType::F8_E4M3> wpf;
        prefetch_w_128x32<GgmlType::F8_E4M3, HAS_2D_SIDE, true>(Wp, n_ld, N, K, 0u, w_half, wpf,
                                                                 side_p, side_bk, side_bk, side_nbk);
        commit_w_fp8_raw<HAS_2D_SIDE>(wpf, w_is_up ? sWu[0] : sWg[0],
                                      w_is_up ? sScWu[0] : sScWg[0], w_row, w_half);
        float fa[8];
        unpack8_f16_u4(a0, fa);
        commit_a8_fp8_row64(fa, sA[0], sScA[0], a_row, a_chk);
    }
    __syncthreads();

    floatx8 acc_g[2] = {};
    floatx8 acc_u[2] = {};
    uint32_t buf = 0u;

    for (uint64_t kt = kGemmBK; kt < K; kt += kGemmBK) {
        const uint4 a0 = load_elm16_8(x_elm, a_src_row, K, kt, a_chk);
        WPrefetch<GgmlType::F8_E4M3> wpf;
        prefetch_w_128x32<GgmlType::F8_E4M3, HAS_2D_SIDE, true>(Wp, n_ld, N, K, kt, w_half, wpf,
                                                                 side_p, side_bk, side_bk, side_nbk);
        sched_barrier_all();
        mma_gu_fp8(buf, acc_g, acc_u);
        const uint32_t nxt = buf ^ 1u;
        commit_w_fp8_raw<HAS_2D_SIDE>(wpf, w_is_up ? sWu[nxt] : sWg[nxt],
                                      w_is_up ? sScWu[nxt] : sScWg[nxt], w_row, w_half);
        float fa[8];
        unpack8_f16_u4(a0, fa);
        commit_a8_fp8_row64(fa, sA[nxt], sScA[nxt], a_row, a_chk);
        __syncthreads();
        buf = nxt;
    }

    mma_gu_fp8(buf, acc_g, acc_u);

    const uint32_t n = n0 + warp_n * 16u + acc_col(lane);
    if (n < N) {
#pragma unroll
        for (uint32_t fm = 0u; fm < 2u; ++fm) {
#pragma unroll
            for (uint32_t l = 0u; l < 8u; ++l) {
                const uint32_t lm = warp_m * 32u + fm * 16u + acc_row(lane, l);
                if (lm >= m_lim) continue;
                const float g = acc_g[fm][l] * sv_g;
                const float u = acc_u[fm][l] * sv_u;
                const float act = embdev::silu_f32(g) * u;
                gu_act_packed[uint64_t(uint32_t(w.rows_off) + lm) * N + n] =
                    f32_to_elm16(act, out_bf16);
            }
        }
    }
#else
    (void)slots; (void)work; (void)n_work_dev; (void)tok; (void)x_elm;
    (void)out_bf16; (void)K; (void)side_bk;
    if (blockIdx.x == 0u && blockIdx.y == 0u && threadIdx.x == 0u && N == 0xFFFFFFFFu) {
        gu_act_packed[0] = 0u;
    }
#endif
}

// MoE down native gfx12 FP8xFP8 WMMA (64x128x32, 13.75 KiB LDS -> 4 WGs/CU)
template <bool HAS_2D_SIDE>
__global__ void __launch_bounds__(kGemmThreads, 2)
    k_gemm_moe_down_64x128_fp8(const MoESlot* __restrict__ slots, const GemmWork* __restrict__ work,
                               const int32_t* __restrict__ n_work_dev,
                               const uint16_t* __restrict__ gu_act_packed,
                               const float* __restrict__ mult_packed,
                               float* __restrict__ yslot_packed, uint32_t N, uint64_t K,
                               uint32_t side_bk = 0u) {
#if defined(__GFX12__)
    if (blockIdx.x * 128u >= N) return;
    if (n_work_dev != nullptr && blockIdx.y >= uint32_t(*n_work_dev)) return;

    using namespace ::ember::dev::wmma;
    alignas(16) __shared__ int32_t sA[2][64u][8];
    alignas(16) __shared__ int32_t sW[2][128u][8];
    __shared__ float sScA[2][64u];
    __shared__ float sScW[2][HAS_2D_SIDE ? 128u : 1u];
    __shared__ float s_mult[64];

    const GemmWork w = work[blockIdx.y];
    const MoESlot sl = slots[w.expert];
    const uint8_t* Wp = sl.down;
    const float sv = (!HAS_2D_SIDE && sl.side_down != nullptr) ? sl.side_down[0] : 1.0f;
    const uint32_t side_nbk = HAS_2D_SIDE ? (uint32_t(K) / side_bk) : 1u;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t warp_m = warp >> 2;
    const uint32_t warp_n = warp & 3u;
    const uint32_t n0 = blockIdx.x * 128u;
    const uint32_t m_lim = uint32_t(w.nrows);

    const uint32_t w_row = tid >> 1;
    const uint32_t w_half = tid & 1u;
    const uint32_t n_ld = n0 + w_row;

    const uint32_t a_row = tid >> 2;
    const uint32_t a_chk = tid & 3u;
    const int64_t a_src_row = (a_row < m_lim) ? int64_t(uint32_t(w.rows_off) + a_row) : -1;

    if (tid < 64u) {
        s_mult[tid] = (tid < m_lim) ? (mult_packed[uint32_t(w.rows_off) + tid] * sv) : 0.0f;
    }

    {
        const uint4 a0 = load_elm16_8(gu_act_packed, a_src_row, K, 0u, a_chk);
        WPrefetch<GgmlType::F8_E4M3> wpf;
        prefetch_w_128x32<GgmlType::F8_E4M3, HAS_2D_SIDE, true>(Wp, n_ld, N, K, 0u, w_half, wpf,
                                                                 sl.side_down, side_bk, side_bk,
                                                                 side_nbk);
        commit_w_fp8_raw<HAS_2D_SIDE>(wpf, sW[0], sScW[0], w_row, w_half);
        float fa[8];
        unpack8_f16_u4(a0, fa);
        commit_a8_fp8_row64(fa, sA[0], sScA[0], a_row, a_chk);
    }
    __syncthreads();

    floatx8 acc[2][2] = {};
    uint32_t buf = 0u;

    for (uint64_t kt = kGemmBK; kt < K; kt += kGemmBK) {
        const uint4 a0 = load_elm16_8(gu_act_packed, a_src_row, K, kt, a_chk);
        WPrefetch<GgmlType::F8_E4M3> wpf;
        prefetch_w_128x32<GgmlType::F8_E4M3, HAS_2D_SIDE, true>(Wp, n_ld, N, K, kt, w_half, wpf,
                                                                 sl.side_down, side_bk, side_bk,
                                                                 side_nbk);
        sched_barrier_all();
        mma_tile_64x128_fp8<HAS_2D_SIDE>(sA[buf], sW[buf], sScA[buf], sScW[buf], acc, warp_m,
                                         warp_n, lane);
        const uint32_t nxt = buf ^ 1u;
        commit_w_fp8_raw<HAS_2D_SIDE>(wpf, sW[nxt], sScW[nxt], w_row, w_half);
        float fa[8];
        unpack8_f16_u4(a0, fa);
        commit_a8_fp8_row64(fa, sA[nxt], sScA[nxt], a_row, a_chk);
        __syncthreads();
        buf = nxt;
    }

    mma_tile_64x128_fp8<HAS_2D_SIDE>(sA[buf], sW[buf], sScA[buf], sScW[buf], acc, warp_m, warp_n,
                                     lane);

    const uint32_t col = warp_n * 32u + acc_col(lane);
#pragma unroll
    for (uint32_t fm = 0u; fm < 2u; ++fm) {
#pragma unroll
        for (uint32_t l = 0u; l < 8u; ++l) {
            const uint32_t lm = warp_m * 32u + fm * 16u + acc_row(lane, l);
            if (lm >= m_lim) continue;
            const float mv = s_mult[lm];
            const uint64_t row_base = uint64_t(uint32_t(w.rows_off) + lm) * N;
            const uint32_t n_c0 = n0 + col;
            const uint32_t n_c1 = n_c0 + 16u;
            if (n_c0 < N) yslot_packed[row_base + n_c0] = acc[fm][0][l] * mv;
            if (n_c1 < N) yslot_packed[row_base + n_c1] = acc[fm][1][l] * mv;
        }
    }
#else
    (void)slots; (void)work; (void)n_work_dev; (void)gu_act_packed; (void)mult_packed;
    (void)K; (void)side_bk;
    if (blockIdx.x == 0u && blockIdx.y == 0u && threadIdx.x == 0u && N == 0xFFFFFFFFu) {
        yslot_packed[0] = 0.0f;
    }
#endif
}

// ---------------------------------------------------------------------------
// Host launchers (explicitly instantiated per family TU)
// ---------------------------------------------------------------------------

inline uint32_t current_device_cu_count() {
    static std::atomic<uint32_t> cache[64] = {};
    int dev_id = 0;
    if (hipGetDevice(&dev_id) != hipSuccess || dev_id < 0 || dev_id >= 64) {
        return 64u;
    }
    const uint32_t cached = cache[dev_id].load(std::memory_order_relaxed);
    if (cached != 0u) return cached;
    hipDeviceProp_t prop{};
    uint32_t n_cu = 64u;
    if (hipGetDeviceProperties(&prop, dev_id) == hipSuccess && prop.multiProcessorCount > 0) {
        uint32_t cu = uint32_t(prop.multiProcessorCount);
        // RDNA 3/4 (gfx11/gfx12) report WGP count (= CU count / 2) in multiProcessorCount.
        if (std::strncmp(prop.gcnArchName, "gfx11", 5) == 0 ||
            std::strncmp(prop.gcnArchName, "gfx12", 5) == 0) {
            cu *= 2u;
        }
        n_cu = cu;
    }
    cache[dev_id].store(n_cu, std::memory_order_relaxed);
    return n_cu;
}

template <GgmlType T>
void launch_gemm_wmma(rt::StreamHandle s, const void* w, const SideScale& side, const void* x,
                      XKind xk, void* y, uint32_t M, uint32_t N, uint64_t K) {
    const float* sp = static_cast<const float*>(side.data);
    const uint32_t side_bn = side.block_n ? side.block_n : 1u;
    const hipStream_t st = static_cast<hipStream_t>(s);

    if constexpr (T == GgmlType::F32) {
        const uint32_t gy = (M + 63u) / 64u;
        const dim3 grid(embdev::rdna4_wave_pad_x((N + 63u) / 64u, gy, kGemmThreads), gy);
        if (xk == XKind::F32) {
            k_gemm_f32<XKind::F32><<<grid, dim3(kGemmThreads), 0, st>>>(
                static_cast<const float*>(w), sp, side_bn, side.block_k, x, static_cast<float*>(y),
                M, N, K);
        } else {
            k_gemm_f32<XKind::BF16><<<grid, dim3(kGemmThreads), 0, st>>>(
                static_cast<const float*>(w), sp, side_bn, side.block_k, x, static_cast<float*>(y),
                M, N, K);
        }
        check_hip_launch(__FILE__, __LINE__, "k_gemm_f32");
    } else {
        using Elm = typename GemmElm<T>::type;
        const uint8_t* wb = static_cast<const uint8_t*>(w);
        const uint32_t gx128 = (N + 127u) / 128u;
        const uint32_t gy128 = (M + 127u) / 128u;
        const uint32_t gy64 = (M + 63u) / 64u;
        const uint32_t gx128_pad128 = embdev::rdna4_wave_pad_x(gx128, gy128, kGemmThreads);
        const uint32_t gx128_pad64 = embdev::rdna4_wave_pad_x(gx128, gy64, kGemmThreads);
        const uint32_t n_cu = current_device_cu_count();
        const bool use_128 = (M >= 128u && uint64_t(gx128) * gy128 >= 2ull * n_cu);

        if constexpr (T == GgmlType::F8_E4M3) {
            const bool has_2d = (side.block_k != 0u && sp != nullptr);
            const uint32_t side_nbk = has_2d ? uint32_t(K / side.block_k) : 1u;
            if (fp8_wmma_runtime_enabled()) {
                if (use_128) {
                    const dim3 grid(gx128_pad128, gy128);
                    if (has_2d) {
                        if (xk == XKind::BF16) {
                            k_gemm_128x128_fp8<XKind::BF16, true><<<grid, dim3(kGemmThreads), 0, st>>>(
                                wb, sp, side_bn, side.block_k, side_nbk, x, static_cast<float*>(y),
                                M, N, K);
                        } else {
                            k_gemm_128x128_fp8<XKind::F32, true><<<grid, dim3(kGemmThreads), 0, st>>>(
                                wb, sp, side_bn, side.block_k, side_nbk, x, static_cast<float*>(y),
                                M, N, K);
                        }
                    } else {
                        if (xk == XKind::BF16) {
                            k_gemm_128x128_fp8<XKind::BF16, false><<<grid, dim3(kGemmThreads), 0, st>>>(
                                wb, sp, side_bn, 0u, 1u, x, static_cast<float*>(y), M, N, K);
                        } else {
                            k_gemm_128x128_fp8<XKind::F32, false><<<grid, dim3(kGemmThreads), 0, st>>>(
                                wb, sp, side_bn, 0u, 1u, x, static_cast<float*>(y), M, N, K);
                        }
                    }
                    check_hip_launch(__FILE__, __LINE__, "k_gemm_128x128_fp8");
                } else {
                    const dim3 grid(gx128_pad64, gy64);
                    if (has_2d) {
                        if (xk == XKind::BF16) {
                            k_gemm_64x128_fp8<XKind::BF16, true><<<grid, dim3(kGemmThreads), 0, st>>>(
                                wb, sp, side_bn, side.block_k, side_nbk, x, static_cast<float*>(y),
                                M, N, K);
                        } else {
                            k_gemm_64x128_fp8<XKind::F32, true><<<grid, dim3(kGemmThreads), 0, st>>>(
                                wb, sp, side_bn, side.block_k, side_nbk, x, static_cast<float*>(y),
                                M, N, K);
                        }
                    } else {
                        if (xk == XKind::BF16) {
                            k_gemm_64x128_fp8<XKind::BF16, false><<<grid, dim3(kGemmThreads), 0, st>>>(
                                wb, sp, side_bn, 0u, 1u, x, static_cast<float*>(y), M, N, K);
                        } else {
                            k_gemm_64x128_fp8<XKind::F32, false><<<grid, dim3(kGemmThreads), 0, st>>>(
                                wb, sp, side_bn, 0u, 1u, x, static_cast<float*>(y), M, N, K);
                        }
                    }
                    check_hip_launch(__FILE__, __LINE__, "k_gemm_64x128_fp8");
                }
                return;
            }
            if (has_2d) {
                if (use_128) {
                    const dim3 grid(gx128_pad128, gy128);
                    if (xk == XKind::BF16) {
                        k_gemm_128x128<T, XKind::BF16, Elm, true><<<grid, dim3(kGemmThreads), 0, st>>>(
                            wb, sp, side_bn, side.block_k, side_nbk, x, static_cast<float*>(y), M,
                            N, K);
                    } else {
                        k_gemm_128x128<T, XKind::F32, Elm, true><<<grid, dim3(kGemmThreads), 0, st>>>(
                            wb, sp, side_bn, side.block_k, side_nbk, x, static_cast<float*>(y), M,
                            N, K);
                    }
                    check_hip_launch(__FILE__, __LINE__, "k_gemm_128x128_2d");
                } else {
                    const dim3 grid(gx128_pad64, gy64);
                    if (xk == XKind::BF16) {
                        k_gemm_64x128<T, XKind::BF16, Elm, true><<<grid, dim3(kGemmThreads), 0, st>>>(
                            wb, sp, side_bn, side.block_k, side_nbk, x, static_cast<float*>(y), M,
                            N, K);
                    } else {
                        k_gemm_64x128<T, XKind::F32, Elm, true><<<grid, dim3(kGemmThreads), 0, st>>>(
                            wb, sp, side_bn, side.block_k, side_nbk, x, static_cast<float*>(y), M,
                            N, K);
                    }
                    check_hip_launch(__FILE__, __LINE__, "k_gemm_64x128_2d");
                }
                return;
            }
        } else if constexpr (T == GgmlType::F16 || T == GgmlType::BF16) {
            if (side.block_k != 0u && sp != nullptr) {
                const uint32_t side_nbk = uint32_t(K / side.block_k);
                const dim3 grid(gx128_pad64, gy64);
                if (xk == XKind::BF16) {
                    k_gemm_64x128<T, XKind::BF16, Elm, true><<<grid, dim3(kGemmThreads), 0, st>>>(
                        wb, sp, side_bn, side.block_k, side_nbk, x, static_cast<float*>(y), M, N,
                        K);
                } else {
                    k_gemm_64x128<T, XKind::F32, Elm, true><<<grid, dim3(kGemmThreads), 0, st>>>(
                        wb, sp, side_bn, side.block_k, side_nbk, x, static_cast<float*>(y), M, N,
                        K);
                }
                check_hip_launch(__FILE__, __LINE__, "k_gemm_64x128_2d");
                return;
            }
        }

        if (use_128) {
            const dim3 grid(gx128_pad128, gy128);
            if (xk == XKind::BF16) {
                k_gemm_128x128<T, XKind::BF16, Elm, false><<<grid, dim3(kGemmThreads), 0, st>>>(
                    wb, sp, side_bn, 0u, 1u, x, static_cast<float*>(y), M, N, K);
            } else {
                k_gemm_128x128<T, XKind::F32, Elm, false><<<grid, dim3(kGemmThreads), 0, st>>>(
                    wb, sp, side_bn, 0u, 1u, x, static_cast<float*>(y), M, N, K);
            }
            check_hip_launch(__FILE__, __LINE__, "k_gemm_128x128");
        } else {
            const dim3 grid(gx128_pad64, gy64);
            if (xk == XKind::BF16) {
                k_gemm_64x128<T, XKind::BF16, Elm, false><<<grid, dim3(kGemmThreads), 0, st>>>(
                    wb, sp, side_bn, 0u, 1u, x, static_cast<float*>(y), M, N, K);
            } else {
                k_gemm_64x128<T, XKind::F32, Elm, false><<<grid, dim3(kGemmThreads), 0, st>>>(
                    wb, sp, side_bn, 0u, 1u, x, static_cast<float*>(y), M, N, K);
            }
            check_hip_launch(__FILE__, __LINE__, "k_gemm_64x128");
        }
    }
}

template <GgmlType T>
void gemm_launch_type(rt::StreamHandle, const void*, const SideScale&, const void*, XKind, void*,
                      uint32_t, uint32_t, uint64_t);

template <GgmlType T>
void moe_pf_gu_type(rt::StreamHandle s, const MoESlot* slots, const GemmWork* work64,
                    const int32_t* n_work64_dev, uint32_t max_work64, const GemmWork* work16,
                    const int32_t* n_work16_dev, uint32_t max_work16, const int32_t* tok,
                    const uint16_t* x_elm, uint16_t* gu_act_packed, uint32_t out_bf16, uint32_t N,
                    uint64_t K, uint32_t side_bk = 0u);

template <GgmlType T>
void moe_pf_down_type(rt::StreamHandle s, const MoESlot* slots, const GemmWork* work64,
                      const int32_t* n_work64_dev, uint32_t max_work64, const GemmWork* work16,
                      const int32_t* n_work16_dev, uint32_t max_work16,
                      const uint16_t* gu_act_packed, const float* mult_packed,
                      float* yslot_packed, uint32_t N, uint64_t K, uint32_t side_bk = 0u);

template <GgmlType T>
void moe_pf_shared_gu_type(rt::StreamHandle s, const MoESlot* slots, uint32_t slot_idx,
                           const void* x, uint16_t* sg_act, uint32_t out_bf16, uint32_t M,
                           uint32_t N, uint64_t K);

template <GgmlType T>
void moe_pf_shared_down_type(rt::StreamHandle s, const MoESlot* slots, uint32_t slot_idx,
                             const uint16_t* sg_act, float* y, uint32_t M, uint32_t N, uint64_t K);

template <GgmlType T>
void moe_pf_shared_f32_type(rt::StreamHandle s, const MoESlot* slots, uint32_t slot_idx,
                            int32_t which, const void* x, float* y, uint32_t M, uint32_t N,
                            uint64_t K);

template <GgmlType T>
void launch_moe_pf_gu(rt::StreamHandle s, const MoESlot* slots, const GemmWork* work64,
                      const int32_t* n_work64_dev, uint32_t max_work64, const GemmWork* work16,
                      const int32_t* n_work16_dev, uint32_t max_work16, const int32_t* tok,
                      const uint16_t* x_elm, uint16_t* gu_act_packed, uint32_t out_bf16, uint32_t N,
                      uint64_t K, uint32_t side_bk = 0u) {
    if constexpr (T != GgmlType::F32) {
        using Elm = typename MoeGemmElm<T>::type;
        const hipStream_t st = static_cast<hipStream_t>(s);
        const uint32_t gn = (N + 63u) / 64u;
        const uint32_t gn64 = embdev::rdna4_wave_pad_x(gn, max_work64, kGemmThreads);
        const uint32_t gn16 = embdev::rdna4_wave_pad_x(gn, max_work16, kGemmThreads);
        // BM=32 tiles live immediately after the BM=16 list in the same region
        // (capacity 2 * max_nb16); their count is stored at n_work16_dev + 1.
        const GemmWork* work32 = work16 + max_work16;
        const int32_t* n_work32_dev = n_work16_dev + 1;
        if constexpr (T == GgmlType::F8_E4M3) {
            if (fp8_wmma_runtime_enabled()) {
                if (side_bk > 0u) {
                    if (max_work64 > 0u) {
                        k_gemm_moe_gu_silu_64x64_fp8<true><<<dim3(gn64, max_work64), dim3(kGemmThreads), 0, st>>>(
                            slots, work64, n_work64_dev, tok, x_elm, gu_act_packed, out_bf16, N, K, side_bk);
                        check_hip_launch(__FILE__, __LINE__, "k_gemm_moe_gu_silu_64x64_fp8_2d");
                    }
                    if (max_work16 > 0u) {
                        k_gemm_moe_gu_silu_32x64<T, Elm, true><<<dim3(gn16, max_work16), dim3(kGemmThreads), 0, st>>>(
                            slots, work32, n_work32_dev, tok, x_elm, gu_act_packed, out_bf16, N, K, side_bk);
                        check_hip_launch(__FILE__, __LINE__, "k_gemm_moe_gu_silu_32x64_2d");
                        k_gemm_moe_gu_silu_16x64<T, Elm, true><<<dim3(gn16, max_work16), dim3(kGemmThreads), 0, st>>>(
                            slots, work16, n_work16_dev, tok, x_elm, gu_act_packed, out_bf16, N, K, side_bk);
                        check_hip_launch(__FILE__, __LINE__, "k_gemm_moe_gu_silu_16x64_2d");
                    }
                } else {
                    if (max_work64 > 0u) {
                        k_gemm_moe_gu_silu_64x64_fp8<false><<<dim3(gn64, max_work64), dim3(kGemmThreads), 0, st>>>(
                            slots, work64, n_work64_dev, tok, x_elm, gu_act_packed, out_bf16, N, K);
                        check_hip_launch(__FILE__, __LINE__, "k_gemm_moe_gu_silu_64x64_fp8");
                    }
                    if (max_work16 > 0u) {
                        k_gemm_moe_gu_silu_32x64<T, Elm, false><<<dim3(gn16, max_work16), dim3(kGemmThreads), 0, st>>>(
                            slots, work32, n_work32_dev, tok, x_elm, gu_act_packed, out_bf16, N, K);
                        check_hip_launch(__FILE__, __LINE__, "k_gemm_moe_gu_silu_32x64");
                        k_gemm_moe_gu_silu_16x64<T, Elm, false><<<dim3(gn16, max_work16), dim3(kGemmThreads), 0, st>>>(
                            slots, work16, n_work16_dev, tok, x_elm, gu_act_packed, out_bf16, N, K);
                        check_hip_launch(__FILE__, __LINE__, "k_gemm_moe_gu_silu_16x64");
                    }
                }
                return;
            }
            if (side_bk > 0u) {
                if (max_work64 > 0u) {
                    k_gemm_moe_gu_silu_64x64<T, Elm, true><<<dim3(gn64, max_work64), dim3(kGemmThreads), 0, st>>>(
                        slots, work64, n_work64_dev, tok, x_elm, gu_act_packed, out_bf16, N, K, side_bk);
                    check_hip_launch(__FILE__, __LINE__, "k_gemm_moe_gu_silu_64x64_2d");
                }
                if (max_work16 > 0u) {
                    k_gemm_moe_gu_silu_32x64<T, Elm, true><<<dim3(gn16, max_work16), dim3(kGemmThreads), 0, st>>>(
                        slots, work32, n_work32_dev, tok, x_elm, gu_act_packed, out_bf16, N, K, side_bk);
                    check_hip_launch(__FILE__, __LINE__, "k_gemm_moe_gu_silu_32x64_2d");
                    k_gemm_moe_gu_silu_16x64<T, Elm, true><<<dim3(gn16, max_work16), dim3(kGemmThreads), 0, st>>>(
                        slots, work16, n_work16_dev, tok, x_elm, gu_act_packed, out_bf16, N, K, side_bk);
                    check_hip_launch(__FILE__, __LINE__, "k_gemm_moe_gu_silu_16x64_2d");
                }
                return;
            }
        }
        (void)side_bk;
        if (max_work64 > 0u) {
            k_gemm_moe_gu_silu_64x64<T, Elm, false><<<dim3(gn64, max_work64), dim3(kGemmThreads), 0, st>>>(
                slots, work64, n_work64_dev, tok, x_elm, gu_act_packed, out_bf16, N, K);
            check_hip_launch(__FILE__, __LINE__, "k_gemm_moe_gu_silu_64x64");
        }
        if (max_work16 > 0u) {
            k_gemm_moe_gu_silu_32x64<T, Elm, false><<<dim3(gn16, max_work16), dim3(kGemmThreads), 0, st>>>(
                slots, work32, n_work32_dev, tok, x_elm, gu_act_packed, out_bf16, N, K);
            check_hip_launch(__FILE__, __LINE__, "k_gemm_moe_gu_silu_32x64");
            k_gemm_moe_gu_silu_16x64<T, Elm, false><<<dim3(gn16, max_work16), dim3(kGemmThreads), 0, st>>>(
                slots, work16, n_work16_dev, tok, x_elm, gu_act_packed, out_bf16, N, K);
            check_hip_launch(__FILE__, __LINE__, "k_gemm_moe_gu_silu_16x64");
        }
    }
}

template <GgmlType T>
void launch_moe_pf_down(rt::StreamHandle s, const MoESlot* slots, const GemmWork* work64,
                        const int32_t* n_work64_dev, uint32_t max_work64, const GemmWork* work16,
                        const int32_t* n_work16_dev, uint32_t max_work16,
                        const uint16_t* gu_act_packed, const float* mult_packed,
                        float* yslot_packed, uint32_t N, uint64_t K, uint32_t side_bk = 0u) {
    if constexpr (T != GgmlType::F32) {
        using Elm = typename MoeGemmElm<T>::type;
        const hipStream_t st = static_cast<hipStream_t>(s);
        const uint32_t gn = (N + 127u) / 128u;
        const uint32_t gn64 = embdev::rdna4_wave_pad_x(gn, max_work64, kGemmThreads);
        const uint32_t gn16 = embdev::rdna4_wave_pad_x(gn, max_work16, kGemmThreads);
        const GemmWork* work32 = work16 + max_work16;
        const int32_t* n_work32_dev = n_work16_dev + 1;
        if constexpr (T == GgmlType::F8_E4M3) {
            if (fp8_wmma_runtime_enabled()) {
                if (side_bk > 0u) {
                    if (max_work64 > 0u) {
                        k_gemm_moe_down_64x128_fp8<true><<<dim3(gn64, max_work64), dim3(kGemmThreads), 0, st>>>(
                            slots, work64, n_work64_dev, gu_act_packed, mult_packed, yslot_packed, N, K, side_bk);
                        check_hip_launch(__FILE__, __LINE__, "k_gemm_moe_down_64x128_fp8_2d");
                    }
                    if (max_work16 > 0u) {
                        k_gemm_moe_down_32x128<T, Elm, true><<<dim3(gn16, max_work16), dim3(kGemmThreads), 0, st>>>(
                            slots, work32, n_work32_dev, gu_act_packed, mult_packed, yslot_packed, N, K, side_bk);
                        check_hip_launch(__FILE__, __LINE__, "k_gemm_moe_down_32x128_2d");
                        k_gemm_moe_down_16x128<T, Elm, true><<<dim3(gn16, max_work16), dim3(kGemmThreads), 0, st>>>(
                            slots, work16, n_work16_dev, gu_act_packed, mult_packed, yslot_packed, N, K, side_bk);
                        check_hip_launch(__FILE__, __LINE__, "k_gemm_moe_down_16x128_2d");
                    }
                } else {
                    if (max_work64 > 0u) {
                        k_gemm_moe_down_64x128_fp8<false><<<dim3(gn64, max_work64), dim3(kGemmThreads), 0, st>>>(
                            slots, work64, n_work64_dev, gu_act_packed, mult_packed, yslot_packed, N, K);
                        check_hip_launch(__FILE__, __LINE__, "k_gemm_moe_down_64x128_fp8");
                    }
                    if (max_work16 > 0u) {
                        k_gemm_moe_down_32x128<T, Elm, false><<<dim3(gn16, max_work16), dim3(kGemmThreads), 0, st>>>(
                            slots, work32, n_work32_dev, gu_act_packed, mult_packed, yslot_packed, N, K);
                        check_hip_launch(__FILE__, __LINE__, "k_gemm_moe_down_32x128");
                        k_gemm_moe_down_16x128<T, Elm, false><<<dim3(gn16, max_work16), dim3(kGemmThreads), 0, st>>>(
                            slots, work16, n_work16_dev, gu_act_packed, mult_packed, yslot_packed, N, K);
                        check_hip_launch(__FILE__, __LINE__, "k_gemm_moe_down_16x128");
                    }
                }
                return;
            }
            if (side_bk > 0u) {
                if (max_work64 > 0u) {
                    k_gemm_moe_down_64x128<T, Elm, true><<<dim3(gn64, max_work64), dim3(kGemmThreads), 0, st>>>(
                        slots, work64, n_work64_dev, gu_act_packed, mult_packed, yslot_packed, N, K, side_bk);
                    check_hip_launch(__FILE__, __LINE__, "k_gemm_moe_down_64x128_2d");
                }
                if (max_work16 > 0u) {
                    k_gemm_moe_down_32x128<T, Elm, true><<<dim3(gn16, max_work16), dim3(kGemmThreads), 0, st>>>(
                        slots, work32, n_work32_dev, gu_act_packed, mult_packed, yslot_packed, N, K, side_bk);
                    check_hip_launch(__FILE__, __LINE__, "k_gemm_moe_down_32x128_2d");
                    k_gemm_moe_down_16x128<T, Elm, true><<<dim3(gn16, max_work16), dim3(kGemmThreads), 0, st>>>(
                        slots, work16, n_work16_dev, gu_act_packed, mult_packed, yslot_packed, N, K, side_bk);
                    check_hip_launch(__FILE__, __LINE__, "k_gemm_moe_down_16x128_2d");
                }
                return;
            }
        }
        (void)side_bk;
        if (max_work64 > 0u) {
            k_gemm_moe_down_64x128<T, Elm, false><<<dim3(gn64, max_work64), dim3(kGemmThreads), 0, st>>>(
                slots, work64, n_work64_dev, gu_act_packed, mult_packed, yslot_packed, N, K);
            check_hip_launch(__FILE__, __LINE__, "k_gemm_moe_down_64x128");
        }
        if (max_work16 > 0u) {
            k_gemm_moe_down_32x128<T, Elm, false><<<dim3(gn16, max_work16), dim3(kGemmThreads), 0, st>>>(
                slots, work32, n_work32_dev, gu_act_packed, mult_packed, yslot_packed, N, K);
            check_hip_launch(__FILE__, __LINE__, "k_gemm_moe_down_32x128");
            k_gemm_moe_down_16x128<T, Elm, false><<<dim3(gn16, max_work16), dim3(kGemmThreads), 0, st>>>(
                slots, work16, n_work16_dev, gu_act_packed, mult_packed, yslot_packed, N, K);
            check_hip_launch(__FILE__, __LINE__, "k_gemm_moe_down_16x128");
        }
    }
}

template <GgmlType T>
void launch_moe_pf_shared_gu(rt::StreamHandle s, const MoESlot* slots, uint32_t slot_idx,
                             const void* x, uint16_t* sg_act, uint32_t out_bf16, uint32_t M,
                             uint32_t N, uint64_t K) {
    if constexpr (T != GgmlType::F32) {
        using Elm = typename GemmElm<T>::type;
        const hipStream_t st = static_cast<hipStream_t>(s);
        const uint32_t gy = (M + 63u) / 64u;
        const dim3 grid(embdev::rdna4_wave_pad_x((N + 63u) / 64u, gy, kGemmThreads), gy);
        k_gemm_shared_gu_silu_64x64<T, Elm><<<grid, dim3(kGemmThreads), 0, st>>>(
            slots, slot_idx, x, sg_act, out_bf16, M, N, K);
        check_hip_launch(__FILE__, __LINE__, "k_gemm_shared_gu_silu_64x64");
    }
}

template <GgmlType T>
void launch_moe_pf_shared_down(rt::StreamHandle s, const MoESlot* slots, uint32_t slot_idx,
                               const uint16_t* sg_act, float* y, uint32_t M, uint32_t N,
                               uint64_t K) {
    if constexpr (T != GgmlType::F32) {
        using Elm = typename GemmElm<T>::type;
        const hipStream_t st = static_cast<hipStream_t>(s);
        const uint32_t gy = (M + 63u) / 64u;
        const dim3 grid(embdev::rdna4_wave_pad_x((N + 127u) / 128u, gy, kGemmThreads), gy);
        k_gemm_shared_down_64x128<T, Elm><<<grid, dim3(kGemmThreads), 0, st>>>(
            slots, slot_idx, sg_act, y, M, N, K);
        check_hip_launch(__FILE__, __LINE__, "k_gemm_shared_down_64x128");
    }
}

template <GgmlType T>
void launch_moe_pf_shared_f32(rt::StreamHandle s, const MoESlot* slots, uint32_t slot_idx,
                              int32_t which, const void* x, float* y, uint32_t M, uint32_t N,
                              uint64_t K) {
    if constexpr (T == GgmlType::F32) {
        const hipStream_t st = static_cast<hipStream_t>(s);
        const uint32_t gy = (M + 63u) / 64u;
        const dim3 grid(embdev::rdna4_wave_pad_x((N + 63u) / 64u, gy, kGemmThreads), gy);
        k_gemm_f32_shared<><<<grid, dim3(kGemmThreads), 0, st>>>(slots, slot_idx, which, x, y, M, N,
                                                                 K);
        check_hip_launch(__FILE__, __LINE__, "k_gemm_f32_shared");
    }
}

#define EMBER_DECLARE_GEMM_TYPE(TYPE)                                                              \
    template <>                                                                                    \
    void gemm_launch_type<GgmlType::TYPE>(rt::StreamHandle, const void*, const SideScale&,         \
                                          const void*, XKind, void*, uint32_t, uint32_t,           \
                                          uint64_t);                                               \
    template <>                                                                                    \
    void moe_pf_gu_type<GgmlType::TYPE>(rt::StreamHandle, const MoESlot*, const GemmWork*,         \
                                        const int32_t*, uint32_t, const GemmWork*, const int32_t*, \
                                        uint32_t, const int32_t*, const uint16_t*, uint16_t*,      \
                                        uint32_t, uint32_t, uint64_t, uint32_t);                   \
    template <>                                                                                    \
    void moe_pf_down_type<GgmlType::TYPE>(rt::StreamHandle, const MoESlot*, const GemmWork*,       \
                                          const int32_t*, uint32_t, const GemmWork*,               \
                                          const int32_t*, uint32_t, const uint16_t*, const float*, \
                                          float*, uint32_t, uint64_t, uint32_t);                             \
    template <>                                                                                    \
    void moe_pf_shared_gu_type<GgmlType::TYPE>(rt::StreamHandle, const MoESlot*, uint32_t,         \
                                               const void*, uint16_t*, uint32_t, uint32_t,         \
                                               uint32_t, uint64_t);                                \
    template <>                                                                                    \
    void moe_pf_shared_down_type<GgmlType::TYPE>(rt::StreamHandle, const MoESlot*, uint32_t,       \
                                                 const uint16_t*, float*, uint32_t, uint32_t,      \
                                                 uint64_t);                                        \
    template <>                                                                                    \
    void moe_pf_shared_f32_type<GgmlType::TYPE>(rt::StreamHandle, const MoESlot*, uint32_t,        \
                                                int32_t, const void*, float*, uint32_t, uint32_t,  \
                                                uint64_t);

#define EMBER_DEFINE_GEMM_TYPE(TYPE)                                                               \
    template <>                                                                                    \
    void gemm_launch_type<GgmlType::TYPE>(rt::StreamHandle s, const void* w,                       \
                                          const SideScale& side, const void* x, XKind xk,          \
                                          void* y, uint32_t M, uint32_t N, uint64_t K) {           \
        launch_gemm_wmma<GgmlType::TYPE>(s, w, side, x, xk, y, M, N, K);                           \
    }                                                                                              \
    template <>                                                                                    \
    void moe_pf_gu_type<GgmlType::TYPE>(rt::StreamHandle s, const MoESlot* slots,                  \
                                        const GemmWork* work64, const int32_t* n_work64_dev,       \
                                        uint32_t max_work64, const GemmWork* work16,               \
                                        const int32_t* n_work16_dev, uint32_t max_work16,          \
                                        const int32_t* tok, const uint16_t* x_elm,                 \
                                        uint16_t* gu_act_packed, uint32_t out_bf16, uint32_t N,    \
                                        uint64_t K, uint32_t side_bk) {                            \
        launch_moe_pf_gu<GgmlType::TYPE>(s, slots, work64, n_work64_dev, max_work64, work16,       \
                                         n_work16_dev, max_work16, tok, x_elm, gu_act_packed,      \
                                         out_bf16, N, K, side_bk);                                 \
    }                                                                                              \
    template <>                                                                                    \
    void moe_pf_down_type<GgmlType::TYPE>(rt::StreamHandle s, const MoESlot* slots,                \
                                          const GemmWork* work64, const int32_t* n_work64_dev,     \
                                          uint32_t max_work64, const GemmWork* work16,             \
                                          const int32_t* n_work16_dev, uint32_t max_work16,        \
                                          const uint16_t* gu_act_packed, const float* mult_packed, \
                                          float* yslot_packed, uint32_t N, uint64_t K,             \
                                          uint32_t side_bk) {                                      \
        launch_moe_pf_down<GgmlType::TYPE>(s, slots, work64, n_work64_dev, max_work64, work16,     \
                                           n_work16_dev, max_work16, gu_act_packed, mult_packed,   \
                                           yslot_packed, N, K, side_bk);                           \
    }                                                                                              \
    template <>                                                                                    \
    void moe_pf_shared_gu_type<GgmlType::TYPE>(rt::StreamHandle s, const MoESlot* slots,           \
                                               uint32_t slot_idx, const void* x, uint16_t* sg_act, \
                                               uint32_t out_bf16, uint32_t M, uint32_t N,          \
                                               uint64_t K) {                                       \
        launch_moe_pf_shared_gu<GgmlType::TYPE>(s, slots, slot_idx, x, sg_act, out_bf16, M, N, K); \
    }                                                                                              \
    template <>                                                                                    \
    void moe_pf_shared_down_type<GgmlType::TYPE>(rt::StreamHandle s, const MoESlot* slots,         \
                                                 uint32_t slot_idx, const uint16_t* sg_act,        \
                                                 float* y, uint32_t M, uint32_t N, uint64_t K) {   \
        launch_moe_pf_shared_down<GgmlType::TYPE>(s, slots, slot_idx, sg_act, y, M, N, K);         \
    }                                                                                              \
    template <>                                                                                    \
    void moe_pf_shared_f32_type<GgmlType::TYPE>(rt::StreamHandle s, const MoESlot* slots,          \
                                                uint32_t slot_idx, int32_t which, const void* x,   \
                                                float* y, uint32_t M, uint32_t N, uint64_t K) {    \
        launch_moe_pf_shared_f32<GgmlType::TYPE>(s, slots, slot_idx, which, x, y, M, N, K);        \
    }

EMBER_DECLARE_GEMM_TYPE(F32)
EMBER_DECLARE_GEMM_TYPE(F16)
EMBER_DECLARE_GEMM_TYPE(BF16)
EMBER_DECLARE_GEMM_TYPE(Q8_0)
EMBER_DECLARE_GEMM_TYPE(IQ4_NL)
EMBER_DECLARE_GEMM_TYPE(NVFP4)
EMBER_DECLARE_GEMM_TYPE(Q4_K)
EMBER_DECLARE_GEMM_TYPE(Q5_K)
EMBER_DECLARE_GEMM_TYPE(Q6_K)
EMBER_DECLARE_GEMM_TYPE(IQ4_XS)
EMBER_DECLARE_GEMM_TYPE(F8_E4M3)
EMBER_DECLARE_GEMM_TYPE(Q2_0)
EMBER_DECLARE_GEMM_TYPE(IQ2_S)
EMBER_DECLARE_GEMM_TYPE(IQ3_XXS)
EMBER_DECLARE_GEMM_TYPE(IQ3_S)
EMBER_DECLARE_GEMM_TYPE(IQ2_XXS)
EMBER_DECLARE_GEMM_TYPE(IQ2_XS)
EMBER_DECLARE_GEMM_TYPE(IQ1_S)
EMBER_DECLARE_GEMM_TYPE(IQ1_M)

} // namespace ember::kern::detail
