// ember — GGML quantisation types and CPU reference dequantisation (P0.2).
//
// Type ids and block layouts are byte-identical to the pinned llama.cpp tree
// llama.cpp commit 3cf03257 (ggml/include/ggml.h, ggml/src/ggml-common.h).
// The scalar dequantisation follows ggml/src/ggml-quants.c exactly; it is the
// authoritative reference for bit-exactness (see docs/BUILD.md).
#pragma once

#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ember {

// Exact numeric ids from ggml.h GGML_TYPE_* (pinned tree, 2026-09-20).
// Includes NVFP4=40, MXFP4=39, IQ4_NL=20, IQ4_XS=23, BF16=30.
enum class GgmlType : int32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    // 4, 5 removed    (Q4_2, Q4_3)
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    I8      = 24,
    I16     = 25,
    I32     = 26,
    I64     = 27,
    F64     = 28,
    IQ1_M   = 29,
    BF16    = 30,
    // 31..33 removed (Q4_0_4_4 etc.)
    TQ1_0   = 34,
    TQ2_0   = 35,
    // 36..38 removed (IQ4_NL_4_4 etc.)
    MXFP4   = 39,
    NVFP4   = 40,
    Q1_0    = 41,   // known-but-unsupported: no CPU reference dequant
    Q2_0    = 42,   // 64-elem 2-bit quant (mainline ggml)
    // Mainline ggml.h continues past the pinned tree (P0.5a): the official
    // FP8 checkpoints (Qwen/Qwen4-*-A3B-FP8 and the NVFP4 n-gram tables)
    // need GGML_TYPE_F8_E4M3. Ember follows mainline here (DESIGN §3.2).
    F8_E4M3 = 43,
    COUNT   = 44,
};

constexpr int GGML_MAX_DIMS = 4;
constexpr int QK4_0     = 32;
constexpr int QK4_1     = 32;
constexpr int QK5_0     = 32;
constexpr int QK5_1     = 32;
constexpr int QK8_0     = 32;
constexpr int QK8_1     = 32;
constexpr int QK_K      = 256;
constexpr int QK4_NL    = 32;
constexpr int QK_MXFP4  = 32;
constexpr int QK_NVFP4  = 64;
constexpr int QK_NVFP4_SUB = 16;
constexpr int K_SCALE_SIZE = 12;

using ggml_half = uint16_t;   // raw fp16 bits, as in ggml-common.h C decl

// ---------------------------------------------------------------------------
// Block structs — layouts byte-identical to ggml-common.h. All blocks are
// naturally packed (no padding) in both C and C++; static_asserts mirror the
// "wrong ... block size/padding" asserts of ggml-common.h.
// ---------------------------------------------------------------------------

struct block_q4_0 {
    ggml_half d;           // delta
    uint8_t   qs[QK4_0 / 2]; // nibbles / quants
};
static_assert(sizeof(block_q4_0) == sizeof(ggml_half) + QK4_0 / 2, "wrong q4_0 block size/padding");

struct block_q4_1 {
    ggml_half d; // delta
    ggml_half m; // min
    uint8_t   qs[QK4_1 / 2]; // nibbles / quants
};
static_assert(sizeof(block_q4_1) == 2 * sizeof(ggml_half) + QK4_1 / 2, "wrong q4_1 block size/padding");

struct block_mxfp4 {
    uint8_t e;             // E8M0
    uint8_t qs[QK_MXFP4/2];
};
static_assert(sizeof(block_mxfp4) == sizeof(uint8_t) + QK_MXFP4/2, "wrong mxfp4 block size/padding");

struct block_nvfp4 {
    uint8_t d[QK_NVFP4/QK_NVFP4_SUB]; // UE4M3 scales (4 bytes, one per 16-element sub-block)
    uint8_t qs[QK_NVFP4/2];           // packed 4-bit E2M1 values (32 bytes)
};
static_assert(sizeof(block_nvfp4) == sizeof(uint8_t)*(QK_NVFP4/QK_NVFP4_SUB) + QK_NVFP4/2, "wrong nvfp4 block size/padding");

struct block_q5_0 {
    ggml_half d;           // delta
    uint8_t   qh[4];       // 5-th bit of quants
    uint8_t   qs[QK5_0 / 2]; // nibbles / quants
};
static_assert(sizeof(block_q5_0) == sizeof(ggml_half) + sizeof(uint32_t) + QK5_0 / 2, "wrong q5_0 block size/padding");

struct block_q5_1 {
    ggml_half d; // delta
    ggml_half m; // min
    uint8_t   qh[4];         // 5-th bit of quants
    uint8_t   qs[QK5_1 / 2]; // nibbles / quants
};
static_assert(sizeof(block_q5_1) == 2 * sizeof(ggml_half) + sizeof(uint32_t) + QK5_1 / 2, "wrong q5_1 block size/padding");

struct block_q8_0 {
    ggml_half d;       // delta
    int8_t    qs[QK8_0]; // quants
};
static_assert(sizeof(block_q8_0) == sizeof(ggml_half) + QK8_0, "wrong q8_0 block size/padding");

struct block_q4_K {
    ggml_half d;    // super-block scale for quantized scales
    ggml_half dmin; // super-block scale for quantized mins
    uint8_t scales[K_SCALE_SIZE]; // scales and mins, quantized with 6 bits
    uint8_t qs[QK_K/2];           // 4-bit quants
};
static_assert(sizeof(block_q4_K) == 2*sizeof(ggml_half) + K_SCALE_SIZE + QK_K/2, "wrong q4_K block size/padding");

struct block_q5_K {
    ggml_half d;    // super-block scale for quantized scales
    ggml_half dmin; // super-block scale for quantized mins
    uint8_t scales[K_SCALE_SIZE]; // scales and mins, quantized with 6 bits
    uint8_t qh[QK_K/8];           // quants, high bit
    uint8_t qs[QK_K/2];           // quants, low 4 bits
};
static_assert(sizeof(block_q5_K) == 2*sizeof(ggml_half) + K_SCALE_SIZE + QK_K/2 + QK_K/8, "wrong q5_K block size/padding");

struct block_q6_K {
    uint8_t ql[QK_K/2];      // quants, lower 4 bits
    uint8_t qh[QK_K/4];      // quants, upper 2 bits
    int8_t  scales[QK_K/16]; // scales, quantized with 8 bits
    ggml_half d;             // super-block scale
};
static_assert(sizeof(block_q6_K) == sizeof(ggml_half) + QK_K / 16 + 3*QK_K/4, "wrong q6_K block size/padding");

struct block_iq4_nl {
    ggml_half d;
    uint8_t qs[QK4_NL/2];
};
static_assert(sizeof(block_iq4_nl) == sizeof(ggml_half) + QK4_NL/2, "wrong iq4_nl block size/padding");

struct block_iq4_xs {
    ggml_half d;
    uint16_t scales_h;
    uint8_t  scales_l[QK_K/64];
    uint8_t  qs[QK_K/2];
};
static_assert(sizeof(block_iq4_xs) == sizeof(ggml_half) + sizeof(uint16_t) + QK_K/64 + QK_K/2, "wrong iq4_xs block size/padding");

constexpr uint32_t QK2_0 = 64;
struct block_q2_0 {
    ggml_half d;
    uint8_t  qs[QK2_0/4];
};
static_assert(sizeof(block_q2_0) == sizeof(ggml_half) + QK2_0/4, "wrong q2_0 block size/padding");

struct block_iq2_s {
    ggml_half d;
    uint8_t  qs[QK_K/4];
    uint8_t  qh[QK_K/32];
    uint8_t  scales[QK_K/32];
};
static_assert(sizeof(block_iq2_s) == sizeof(ggml_half) + QK_K/4 + QK_K/16, "wrong iq2_s block size/padding");

struct block_iq3_xxs {
    ggml_half d;
    uint8_t  qs[3*QK_K/8];
};
static_assert(sizeof(block_iq3_xxs) == sizeof(ggml_half) + 3*(QK_K/8), "wrong iq3_xxs block size/padding");

struct block_iq3_s {
    ggml_half d;
    uint8_t  qs[QK_K/4];
    uint8_t  qh[QK_K/32];
    uint8_t  signs[QK_K/8];
    uint8_t  scales[QK_K/64];
};
static_assert(sizeof(block_iq3_s) == sizeof(ggml_half) + 13*(QK_K/32) + QK_K/64, "wrong iq3_s block size/padding");

// 2.0625 bpw: qs[2*ib32+0] = 4 grid-index bytes, qs[2*ib32+1] = 4x7 sign bits + 4-bit scale.
struct block_iq2_xxs {
    ggml_half d;
    uint16_t qs[QK_K/8];
};
static_assert(sizeof(block_iq2_xxs) == sizeof(ggml_half) + QK_K/8*sizeof(uint16_t), "wrong iq2_xxs block size/padding");

// 2.3125 bpw: qs[i] = 9-bit grid index | 7-bit sign index << 9.
struct block_iq2_xs {
    ggml_half d;
    uint16_t qs[QK_K/8];
    uint8_t  scales[QK_K/32];
};
static_assert(sizeof(block_iq2_xs) == sizeof(ggml_half) + QK_K/8*sizeof(uint16_t) + QK_K/32, "wrong iq2_xs block size/padding");

// 1.5625 bpw: qh[ib32] = 4x3 grid-index high bits | 3-bit scale << 12 | delta sign << 15.
struct block_iq1_s {
    ggml_half d;
    uint8_t  qs[QK_K/8];
    uint16_t qh[QK_K/32];
};
static_assert(sizeof(block_iq1_s) == sizeof(ggml_half) + QK_K/8 + QK_K/16, "wrong iq1_s block size/padding");

// 1.75 bpw: no leading d — the fp16 super-scale is spread over the top nibble of the
// four uint16 words of scales[] (iq1m_scale_t in ggml-common.h).
struct block_iq1_m {
    uint8_t qs[QK_K/8];      // grid index, low 8 bits
    uint8_t qh[QK_K/16];     // grid index, high 3 bits + grid shift bit (for two groups of 8)
    uint8_t scales[QK_K/32]; // 3-bit block scales
};
static_assert(sizeof(block_iq1_m) == QK_K/8 + QK_K/16 + QK_K/32, "wrong iq1_m block size/padding");

// IQ1_M super-block scale bits (fp16) from the 4 little-endian uint16 words of scales[].
inline uint16_t iq1m_scale_bits(const uint8_t* scales) {
    uint16_t sc[4];
    std::memcpy(sc, scales, sizeof(sc));
    return uint16_t((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
}

// ---------------------------------------------------------------------------
// Type traits table
// ---------------------------------------------------------------------------

struct GgmlTypeInfo {
    const char* name;
    uint32_t    block_size; // elements per block
    uint32_t    type_size;  // bytes per block
};

// Full table for every id in the pinned tree (matches gguf-py GGML_QUANT_SIZES,
// which matches ggml.c type_traits). Ids 4,5,31..33,36..38 are holes.
const GgmlTypeInfo& ggml_type_info(GgmlType t);

inline const char* ggml_type_name(GgmlType t) { return ggml_type_info(t).name; }

// Parses a numeric type id from a GGUF file; throws std::runtime_error for a
// removed/unknown id with a message naming the id.
GgmlType ggml_type_from_id(uint32_t id);

// Total packed bytes for a tensor with ggml ne[] dims.
uint64_t ggml_nbytes(GgmlType t, const uint64_t ne[GGML_MAX_DIMS]);

// ---------------------------------------------------------------------------
// Scalar dequantisation (CPU reference)
// ---------------------------------------------------------------------------

// True when dequantize_row() implements the type.
bool dequant_supported(GgmlType t);

// Dequantise n elements of type t from src into dst_f32.
// Follows ggml-quants.c element-for-element; bit-exact against gguf-py on the
// pinned tree. n must be a multiple of the block size. Throws on unsupported
// type or bad n.
void dequantize_row(GgmlType t, const void* src, float* dst, uint64_t n);

// -- scalar helpers, all bit-exact with ggml-impl.h / ggml-quants.c ----------

inline float fp16_to_fp32(ggml_half h) {
    // exact IEEE expansion, matches ggml_compute_fp16_to_fp32 for finite input
    const uint32_t sign = uint32_t(h & 0x8000) << 16;
    const uint32_t exp  = (h >> 10) & 0x1F;
    const uint32_t man  = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;                              // +-0
        } else {
            // subnormal: value = man * 2^-24
            uint32_t e = 0;
            uint32_t m = man;
            while ((m & 0x0400) == 0) { m <<= 1; ++e; }
            m &= 0x3FF;                               // drop the implicit bit
            bits = sign | ((127 - 14 - 1 + 1 - e) << 23) | (m << 13);
            // exponent: value = m_rest/1024 * 2^-14; normalized => 2^(e_eff)
        }
    } else if (exp == 0x1F) {
        // inf / NaN: preserve payload bits like numpy does for NaN-free tests
        // this path is never hit by the vector generator (NaN-free by design)
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float bf16_to_fp32(uint16_t b) {
    // it just left shifts (ggml GGML_BF16_TO_FP32)
    uint32_t bits = uint32_t(b) << 16;
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// UE4M3 (unsigned, 4 exp bits bias 7, 3 mantissa bits) * 0.5 — the
// kvalues_mxfp4 convention (kvalues = 2 * E2M1 values). See
// ggml-impl.h ggml_ue4m3_to_fp32.
inline float ue4m3_to_fp32_half(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    float raw;
    if (exp == 0) {
        raw = float(man) * 0.001953125f;               // ldexpf(man, -9)
    } else {
        raw = (1.0f + float(man) / 8.0f) *             // ldexpf(1+m/8, exp-7)
              (exp >= 7 ? float(1u << (exp - 7)) : 1.0f / float(1u << (7 - exp)));
    }
    return raw * 0.5f;
}

// E8M0 * 0.5 (ggml_e8m0_to_fp32_half), the MXFP4 block scale.
inline float e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits;
    if (x < 2) {
        // 0x00200000 = 2^-126, shifted by x
        bits = 0x00200000u << x;
    } else {
        bits = uint32_t(x - 1) << 23;
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// F8_E4M3 (OCP E4M3 "FN": 1-4-3 bits, exponent bias 7, no infinities,
// 0x7F / 0xFF are NaN). One byte per element, exactly as mainline ggml
// stores it (block_size 1, type_size 1). Used by the FP8 n-gram tables
// and the ember-fp8 expert tier (DESIGN §3.2). Exhaustively verified over
// all 256 byte values in tests/cpu/test_quant.cpp against an independent
// ldexp-based formula.
inline float f8_e4m3_to_fp32(uint8_t x) {
    const bool nan = (x & 0x7F) == 0x7F; // S.1111.111 -> NaN, no inf encoding
    if (nan) return std::numeric_limits<float>::quiet_NaN();
    const float sign = (x & 0x80) ? -1.0f : 1.0f;
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    if (exp == 0) {
        // subnormal: man * 2^-9 (bias 7, hidden bit 0 at exponent 0)
        return sign * (float(man) * 0.001953125f); // ldexpf(man, -9)
    }
    // normal: (1 + man/8) * 2^(exp-7); exp 15 + man 6 is the finite max 448
    return sign * ((1.0f + float(man) / 8.0f) *
                   (exp >= 7 ? float(1u << (exp - 7)) : 1.0f / float(1u << (7 - exp))));
}

} // namespace ember
