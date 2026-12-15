// ember — wave32 WMMA 16x16x16 tile/fragment traits for gfx11 and gfx12 (P2a-1).
//
// One header covers both ISA families in the single fat binary
// (gfx1100;gfx1101;gfx1102;gfx1150;gfx1151;gfx1200;gfx1201). Device code
// picks the family with the compiler's __GFX11__ / __GFX12__ macros; the
// host pass never emits a target builtin because every use sits inside a
// __device__ function.
//
// Operand + accumulator layout (verified on native gfx1100 with a one-hot
// fragment probe against a CPU reference, and cross-checked for gfx12 with
// llama.cpp (commit 3cf03257) mma.cuh RDNA4 branch):
//
//   gfx11 (RDNA3 / RDNA3.5), replicated layout
//     A/B fragment: 16 halves; lane L holds row (L%16), K = 0..15.
//       Lanes 0..15 and 16..31 carry the same copy (replication).
//     accumulator: 8 floats; lane L, element l = C[row 2*l + L/16][col L%16].
//     builtins: __builtin_amdgcn_wmma_f32_16x16x16_{f16,bf16}_w32.
//
//   gfx12 (RDNA4), non-replicated layout
//     A/B fragment: 8 halves; lane L holds row (L%16),
//       K = (L/16)*8 + 0..7 (the two half-waves split the K range).
//     accumulator: 8 floats; lane L, element l = C[row 8*(L/16) + l][col L%16].
//     builtins: ..._{f16,bf16}_w32_gfx12.
//
// Both families implement the same 16x16x16 f16->f32 / bf16->f32 operation,
// so gemm_core.h stages 16x16 row-major tiles in LDS and calls
// load_frag()/mma(). Register discipline: 8 VGPRs per gfx11 fragment, 4 on
// gfx12; the tile code keeps two accumulators per warp (16 floats) plus live
// operands, inside the gfx1102 1,024-VGPR/SIMD budget.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace ember::dev::wmma {

using floatx8 = float __attribute__((ext_vector_type(8)));
using int32x8 = int32_t __attribute__((ext_vector_type(8)));

#if defined(__GFX12__)
using f16_frag = _Float16 __attribute__((ext_vector_type(8)));
using bf16_frag = __bf16 __attribute__((ext_vector_type(8)));
using iu8_frag = int32_t __attribute__((ext_vector_type(2)));
inline constexpr uint32_t kFragElems = 8;
inline constexpr uint32_t kIu8FragWords = 2;
#else
using f16_frag = _Float16 __attribute__((ext_vector_type(16)));
using bf16_frag = __bf16 __attribute__((ext_vector_type(16)));
using iu8_frag = int32_t __attribute__((ext_vector_type(4)));
inline constexpr uint32_t kFragElems = 16;
inline constexpr uint32_t kIu8FragWords = 4;
#endif

inline constexpr uint32_t kTile = 16;

// Fragment type for the LDS element type.
template <typename Elm> struct FragT;
template <> struct FragT<_Float16> { using type = f16_frag; };
template <> struct FragT<__bf16> { using type = bf16_frag; };

// Copy kFragElems elements of a row-major 16-wide LDS tile into a fragment.
// `base` points at the lane's row start (already offset by (lane%16)*stride);
// `koff` is the K offset of the 16x16 tile in that row (multiple of 16).
// 32-bit loads: tile bases and koff are even in halves, so every access is
// 4-byte aligned and the LDS coalescer merges them into wide reads.
template <typename Elm>
__device__ __forceinline__ void load_frag(typename FragT<Elm>::type& f, const Elm* base,
                                          uint32_t lane, uint32_t koff) {
    using Frag = typename FragT<Elm>::type;
    constexpr uint32_t nw = sizeof(Frag) / 4;
    uint32_t* d = reinterpret_cast<uint32_t*>(&f);
#if defined(__GFX12__)
    const uint32_t* s = reinterpret_cast<const uint32_t*>(base + (lane >> 4) * 8 + koff);
#else
    const uint32_t* s = reinterpret_cast<const uint32_t*>(base + koff);
    (void)lane; // gfx11 keeps the whole K range in every lane
#endif
#pragma unroll
    for (uint32_t i = 0; i < nw; ++i) d[i] = s[i];
}

// 128-bit LDS fragment load (2x ds_load_b128 on gfx11, 1x ds_load_b128 on gfx12).
// Caller guarantees (base + koff) is 16-byte aligned (stride multiple of 8 halves,
// koff multiple of 16 halves).
template <typename Elm>
__device__ __forceinline__ void load_frag128(typename FragT<Elm>::type& f, const Elm* base,
                                             uint32_t lane, uint32_t koff) {
    using v4u32_a16 = uint32_t __attribute__((ext_vector_type(4), aligned(16)));
    v4u32_a16* d = reinterpret_cast<v4u32_a16*>(&f);
#if defined(__GFX12__)
    const v4u32_a16* s = reinterpret_cast<const v4u32_a16*>(base + (lane >> 4) * 8 + koff);
    d[0] = s[0];
#else
    const v4u32_a16* s = reinterpret_cast<const v4u32_a16*>(base + koff);
    (void)lane;
    d[0] = s[0];
    d[1] = s[1];
#endif
}

// XOR-swizzled 8-half (16-byte) chunk offset within a 32-half (64-byte) LDS row.
// Maps rows 0..7 across all 32 LDS banks without conflicts on both gfx11 and gfx12.
__device__ __forceinline__ uint32_t swiz_col32(uint32_t row, uint32_t chunk) {
    return (chunk ^ ((row >> 1) & 3u)) * 8u;
}

// 128-bit LDS fragment load from an XOR-swizzled 32-half-wide LDS tile (`ks` in {0, 1}).
template <typename Elm>
__device__ __forceinline__ void load_frag_swiz32(typename FragT<Elm>::type& f, const Elm* tile,
                                                 uint32_t row, uint32_t lane, uint32_t ks) {
    using v4u32_a16 = uint32_t __attribute__((ext_vector_type(4), aligned(16)));
    v4u32_a16* d = reinterpret_cast<v4u32_a16*>(&f);
    const Elm* row_ptr = tile + row * 32u;
#if defined(__GFX12__)
    const uint32_t c = swiz_col32(row, ks * 2u + (lane >> 4));
    d[0] = *reinterpret_cast<const v4u32_a16*>(row_ptr + c);
#else
    (void)lane;
    const uint32_t c0 = swiz_col32(row, ks * 2u + 0u);
    const uint32_t c1 = swiz_col32(row, ks * 2u + 1u);
    d[0] = *reinterpret_cast<const v4u32_a16*>(row_ptr + c0);
    d[1] = *reinterpret_cast<const v4u32_a16*>(row_ptr + c1);
#endif
}

// XOR-swizzled 8-half (16-byte) chunk offset within a 64-half (128B) or 128-half (256B) LDS row.
// Maps rows 0..7 across all 32 LDS banks with zero conflicts on both gfx11 and gfx12.
__device__ __forceinline__ uint32_t swiz_col64(uint32_t row, uint32_t chunk) {
    return (chunk ^ (row & 7u)) * 8u;
}

// Element-wise XOR-swizzled column offset matching swiz_col64 for 64- or 128-half rows.
__device__ __forceinline__ uint32_t swiz_elem64(uint32_t row, uint32_t col) {
    return col ^ ((row & 7u) << 3);
}

// 128-bit LDS fragment load from an XOR-swizzled 64- or 128-half-wide LDS tile.
// `row` is the exact row index (caller includes `lane & 15u`); `ks` is the 16-half K-tile index.
template <typename Elm, uint32_t Stride>
__device__ __forceinline__ void load_frag_swiz64(typename FragT<Elm>::type& f, const Elm* tile,
                                                 uint32_t row, uint32_t lane, uint32_t ks) {
    static_assert(Stride == 64u || Stride == 128u);
    using v4u32_a16 = uint32_t __attribute__((ext_vector_type(4), aligned(16)));
    v4u32_a16* d = reinterpret_cast<v4u32_a16*>(&f);
    const Elm* row_ptr = tile + row * Stride;
#if defined(__GFX12__)
    const uint32_t c = swiz_col64(row, ks * 2u + (lane >> 4));
    d[0] = *reinterpret_cast<const v4u32_a16*>(row_ptr + c);
#else
    (void)lane;
    const uint32_t c0 = swiz_col64(row, ks * 2u + 0u);
    const uint32_t c1 = swiz_col64(row, ks * 2u + 1u);
    d[0] = *reinterpret_cast<const v4u32_a16*>(row_ptr + c0);
    d[1] = *reinterpret_cast<const v4u32_a16*>(row_ptr + c1);
#endif
}

// Row of accumulator element l owned by lane L.
__device__ __host__ __forceinline__ uint32_t acc_row(uint32_t lane, uint32_t l) {
#if defined(__GFX12__)
    return (lane >> 4) * 8 + l;
#else
    return 2 * l + (lane >> 4);
#endif
}

// Column (N index) of every accumulator element owned by lane L.
__device__ __host__ __forceinline__ uint32_t acc_col(uint32_t lane) { return lane & 15; }

// f16 operands, fp32 accumulate.
__device__ __forceinline__ floatx8 mma_f16(f16_frag a, f16_frag b, floatx8 c) {
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#elif defined(__GFX11__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#elif defined(__HIP_DEVICE_COMPILE__)
    __builtin_trap();
    return c;
#else
    (void)a;
    (void)b;
    return c; // host pass: the device builtin is never codegen'd here
#endif
}

// bf16 operands, fp32 accumulate.
__device__ __forceinline__ floatx8 mma_bf16(bf16_frag a, bf16_frag b, floatx8 c) {
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#elif defined(__GFX11__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#elif defined(__HIP_DEVICE_COMPILE__)
    __builtin_trap();
    return c;
#else
    (void)a;
    (void)b;
    return c;
#endif
}

// Type-dispatched entry used by the tile code.
__device__ __forceinline__ floatx8 mma(f16_frag a, f16_frag b, floatx8 c) {
    return mma_f16(a, b, c);
}
__device__ __forceinline__ floatx8 mma(bf16_frag a, bf16_frag b, floatx8 c) {
    return mma_bf16(a, b, c);
}

// Load a 16-byte (16 x i8/u8) row slice into an iu8_frag from a 16-byte-aligned row pointer.
// `row_ptr` points to the start of the 4-word (16-byte) K-slice for row (lane & 15).
// gfx11: 1x ds_load_b128 (4 int32 words, replicated across both half-waves).
// gfx12: 1x ds_load_b64  (2 int32 words, half-wave 0 loads words 0..1, half-wave 1 loads words 2..3).
__device__ __forceinline__ void load_iu8_frag(iu8_frag& f, const int32_t* row_ptr, uint32_t lane) {
#if defined(__GFX12__)
    using v2i32_a8 = int32_t __attribute__((ext_vector_type(2), aligned(8)));
    f = *reinterpret_cast<const v2i32_a8*>(row_ptr + (lane >> 4) * 2u);
#else
    using v4i32_a16 = int32_t __attribute__((ext_vector_type(4), aligned(16)));
    (void)lane;
    f = *reinterpret_cast<const v4i32_a16*>(row_ptr);
#endif
}

// Bank-conflict-free XOR-swizzled word offset within a 32-byte (8-word, BK=32) iu8 LDS row.
// `ch8` is the logical 8-byte (2-word) chunk index in 0..3 (`ksub * 2 + h`).
// gfx12: bit-reversed 2-bit row-quad XOR eliminates conflicts for both 16-lane ds_load_b64
//        and 16-lane wave-cooperative trellis ds_store_b64.
// gfx11: 1-bit 16-byte-chunk XOR keeps each 16-byte K-slice contiguous for 8-lane ds_load_b128
//        with zero bank conflicts on both reads and writes.
__device__ __forceinline__ uint32_t swiz_iu8_col(uint32_t row, uint32_t ch8) {
#if defined(__GFX12__)
    const uint32_t p = ((row >> 1) & 2u) | ((row >> 3) & 1u);
    return (ch8 ^ p) * 2u;
#else
    const uint32_t p = (row >> 1) & 2u;
    return (ch8 ^ p) * 2u;
#endif
}

// Load a 16-byte iu8 WMMA fragment for `ksub` in {0, 1} from an XOR-swizzled [ROWS][8] LDS tile.
__device__ __forceinline__ void load_iu8_frag_swiz(iu8_frag& f, const int32_t (*tile)[8],
                                                   uint32_t row, uint32_t ksub, uint32_t lane) {
#if defined(__GFX12__)
    using v2i32_a8 = int32_t __attribute__((ext_vector_type(2), aligned(8)));
    const uint32_t off = swiz_iu8_col(row, ksub * 2u + (lane >> 4));
    f = *reinterpret_cast<const v2i32_a8*>(&tile[row][off]);
#else
    using v4i32_a16 = int32_t __attribute__((ext_vector_type(4), aligned(16)));
    (void)lane;
    const uint32_t off = swiz_iu8_col(row, ksub * 2u);
    f = *reinterpret_cast<const v4i32_a16*>(&tile[row][off]);
#endif
}

// 16x16x16 INT8/UINT8 -> INT32 WMMA.
// SignA/SignB: true = int8 (-128..127), false = uint8 (0..255). Clamp: false = wrap (exact int32).
template <bool SignA, bool SignB, bool Clamp = false>
__device__ __forceinline__ int32x8 mma_iu8(iu8_frag a, iu8_frag b, int32x8 c) {
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(SignA, a, SignB, b, c, Clamp);
#elif defined(__GFX11__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(SignA, a, SignB, b, c, Clamp);
#elif defined(__HIP_DEVICE_COMPILE__)
    __builtin_trap();
    return c;
#else
    (void)a;
    (void)b;
    return c;
#endif
}

#if defined(__GFX12__)
// RDNA 4 (gfx12) native OCP FP8 (E4M3FN) x FP8 (E4M3FN) -> FP32 16x16x16 WMMA.
// Fragment layout matches gfx12 iu8_frag: 2 int32 words = 8 FP8 bytes per lane
// (half-wave 0 holds K=0..7, half-wave 1 holds K=8..15 for row lane&15).
using fp8_frag = int32_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ void load_fp8_frag_swiz(fp8_frag& f, const int32_t (*tile)[8],
                                                   uint32_t row, uint32_t ksub, uint32_t lane) {
    using v2i32_a8 = int32_t __attribute__((ext_vector_type(2), aligned(8)));
    const uint32_t off = swiz_iu8_col(row, ksub * 2u + (lane >> 4));
    f = *reinterpret_cast<const v2i32_a8*>(&tile[row][off]);
}

__device__ __forceinline__ floatx8 mma_fp8_e4m3(fp8_frag a, fp8_frag b, floatx8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}

// Clamp 4 FP32 values to [-448, 448] (finite OCP E4M3FN range) and pack into 4 FP8 bytes.
__device__ __forceinline__ uint32_t pack4_f32_fp8_e4m3(float f0, float f1, float f2, float f3) {
    f0 = __builtin_amdgcn_fmed3f(f0, 448.0f, -448.0f);
    f1 = __builtin_amdgcn_fmed3f(f1, 448.0f, -448.0f);
    f2 = __builtin_amdgcn_fmed3f(f2, 448.0f, -448.0f);
    f3 = __builtin_amdgcn_fmed3f(f3, 448.0f, -448.0f);
    uint32_t r = __builtin_amdgcn_cvt_pk_fp8_f32(f0, f1, 0u, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(f2, f3, r, true);
}
#endif

} // namespace ember::dev::wmma
