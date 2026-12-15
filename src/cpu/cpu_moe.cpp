// ember — Phase 4 runtime-dispatched SIMD CPU cold-expert MoE engine (DESIGN §5.3).
#include "ember/cpu_moe.h"
#include "ember/iq_tables.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ember::cpu {

namespace {

// ---------------------------------------------------------------------------
// Precomputed LUTs (initialized once, read-only during inference)
// ---------------------------------------------------------------------------

struct LutTables {
    float    ue4m3_half[256];
    float    e8m0_half[256];
    float    fp8_e4m3[256];
    uint16_t fp8_e4m3_bf16[256];
    float    fp16_f32[65536];

    LutTables() {
        for (int i = 0; i < 256; ++i) {
            ue4m3_half[i] = ue4m3_to_fp32_half(uint8_t(i));
            e8m0_half[i] = e8m0_to_fp32_half(uint8_t(i));
            const float v = f8_e4m3_to_fp32(uint8_t(i));
            fp8_e4m3[i] = std::isnan(v) ? 0.0f : v;
            uint32_t bits = 0;
            std::memcpy(&bits, &fp8_e4m3[i], 4);
            const uint32_t lsb = (bits >> 16) & 1u;
            bits += 0x7FFFu + lsb;
            fp8_e4m3_bf16[i] = uint16_t(bits >> 16);
        }
        for (int i = 0; i < 65536; ++i) {
            fp16_f32[i] = fp16_to_fp32(uint16_t(i));
        }
    }
};

const LutTables& luts() {
    static const LutTables t;
    return t;
}

// ---------------------------------------------------------------------------
// F8_E4M3 -> BF16 / FP32 in registers (bit-identical to luts().fp8_e4m3_bf16 /
// luts().fp8_e4m3). For a byte b = s|e(4)|m(3):
//   normal (e != 0):        bf16 = s<<15 | ((e<<3|m) << 4) + (120 << 7)   (bias 127 - 7)
//   subnormal/zero (e == 0): an 8-entry table (taken from the LUT)
//   NaN (0x7F / 0xFF):      0 (the LUT's rule)
// The per-element scalar gather it replaces was ~1 cycle/weight (measured ~9.6 GB/s per
// 8 threads on the 35B FP8 cold experts). Each SIMD form is checked against the LUT for
// all 256 bytes on first use; on any mismatch the LUT path stays in use.
// EMBER_CPU_F8_LUT=1 forces the LUT path (A/B only).
// ---------------------------------------------------------------------------
__attribute__((target("avx512f,avx512bw,avx512vl")))
inline __m512i fp8x32_to_bf16_avx512(const uint8_t* src, __m512i sub_tab) {
    const __m512i v = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src)));
    const __m512i m7 = _mm512_and_si512(v, _mm512_set1_epi16(0x7F));
    const __m512i sgn = _mm512_slli_epi16(_mm512_and_si512(v, _mm512_set1_epi16(0x80)), 8);
    __m512i mag = _mm512_add_epi16(_mm512_slli_epi16(m7, 4), _mm512_set1_epi16(0x3C00));
    const __mmask32 is_sub = _mm512_cmplt_epu16_mask(m7, _mm512_set1_epi16(8));
    mag = _mm512_mask_permutexvar_epi16(mag, is_sub, m7, sub_tab);
    const __mmask32 is_nan = _mm512_cmpeq_epi16_mask(m7, _mm512_set1_epi16(0x7F));
    return _mm512_maskz_mov_epi16(static_cast<__mmask32>(~is_nan), _mm512_or_si512(mag, sgn));
}

__attribute__((target("avx2,fma")))
inline __m256 fp8x8_to_f32_avx2(const uint8_t* src, __m256 sub_tab) {
    const __m256i v = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(src)));
    const __m256i m7 = _mm256_and_si256(v, _mm256_set1_epi32(0x7F));
    const __m256i sgn = _mm256_slli_epi32(_mm256_xor_si256(v, m7), 24);
    const __m256i mag = _mm256_add_epi32(_mm256_slli_epi32(m7, 20), _mm256_set1_epi32(120 << 23));
    const __m256 sub = _mm256_permutevar8x32_ps(sub_tab, m7); // low 3 bits of m7
    const __m256i is_sub = _mm256_cmpgt_epi32(_mm256_set1_epi32(8), m7);
    const __m256 val = _mm256_blendv_ps(_mm256_castsi256_ps(mag), sub, _mm256_castsi256_ps(is_sub));
    const __m256 sval = _mm256_or_ps(val, _mm256_castsi256_ps(sgn));
    const __m256i is_nan = _mm256_cmpeq_epi32(m7, _mm256_set1_epi32(0x7F));
    return _mm256_andnot_ps(_mm256_castsi256_ps(is_nan), sval);
}

__attribute__((target("avx2,fma,f16c")))
inline __m256 fp8x8_to_f32_scaled_avx2_f16c(const uint8_t* src, __m128i mask7f) {
    // Converts 8 FP8 E4M3 bytes to 8 FP32 values scaled by 2^-8 (= 1/256) using hardware
    // F16C (vcvtph2ps handles FP16 subnormals at full speed, matching FP8 subnormals exactly;
    // NaN 0x7F/0xFF masked to 0). Multiply final sum/block scale by 256.0f (exact power of 2).
    const __m128i v = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(src)));
    const __m128i m7 = _mm_and_si128(v, mask7f);
    const __m128i sgn = _mm_slli_epi16(_mm_xor_si128(v, m7), 8);
    const __m128i h = _mm_or_si128(_mm_slli_epi16(m7, 7), sgn);
    const __m128i is_nan = _mm_cmpeq_epi16(m7, mask7f);
    return _mm256_cvtph_ps(_mm_andnot_si128(is_nan, h));
}

struct F8Simd {
    alignas(64) int16_t sub_bf16[32]{}; // entries 0..7 = LUT bf16 of bytes 0..7
    alignas(32) float   sub_f32[8]{};   // LUT fp32 of bytes 0..7
    bool avx512_ok = false;
    bool avx2_ok = false;
    bool avx2_f16c_ok = false;
};

__attribute__((target("avx512f,avx512bw,avx512vl")))
bool check_f8_avx512(const F8Simd& f) {
    const __m512i tab = _mm512_load_si512(f.sub_bf16);
    alignas(64) uint8_t bytes[256];
    for (int i = 0; i < 256; ++i) bytes[i] = uint8_t(i);
    alignas(64) uint16_t out[32];
    for (int b = 0; b < 256; b += 32) {
        _mm512_store_si512(out, fp8x32_to_bf16_avx512(bytes + b, tab));
        for (int j = 0; j < 32; ++j) {
            if (out[j] != luts().fp8_e4m3_bf16[b + j]) return false;
        }
    }
    return true;
}

__attribute__((target("avx2,fma")))
bool check_f8_avx2(const F8Simd& f) {
    const __m256 tab = _mm256_load_ps(f.sub_f32);
    alignas(32) uint8_t bytes[256];
    for (int i = 0; i < 256; ++i) bytes[i] = uint8_t(i);
    alignas(32) float out[8];
    for (int b = 0; b < 256; b += 8) {
        _mm256_store_ps(out, fp8x8_to_f32_avx2(bytes + b, tab));
        for (int j = 0; j < 8; ++j) {
            if (std::memcmp(&out[j], &luts().fp8_e4m3[b + j], 4) != 0) return false;
        }
    }
    return true;
}

__attribute__((target("avx2,fma,f16c")))
bool check_f8_avx2_f16c() {
    const __m128i mask7f = _mm_set1_epi16(0x7F);
    const __m256 scale256 = _mm256_set1_ps(256.0f);
    alignas(32) uint8_t bytes[256];
    for (int i = 0; i < 256; ++i) bytes[i] = uint8_t(i);
    alignas(32) float out[8];
    for (int b = 0; b < 256; b += 8) {
        _mm256_store_ps(out, _mm256_mul_ps(fp8x8_to_f32_scaled_avx2_f16c(bytes + b, mask7f), scale256));
        for (int j = 0; j < 8; ++j) {
            if (std::memcmp(&out[j], &luts().fp8_e4m3[b + j], 4) != 0) return false;
        }
    }
    return true;
}

const F8Simd& f8simd() {
    static const F8Simd s = []() {
        F8Simd f;
        for (int i = 0; i < 8; ++i) {
            f.sub_bf16[i] = int16_t(luts().fp8_e4m3_bf16[i]);
            f.sub_f32[i] = luts().fp8_e4m3[i];
        }
        const char* env = std::getenv("EMBER_CPU_F8_LUT");
        const bool force_lut = env && env[0] != '\0' && std::strcmp(env, "0") != 0;
        if (!force_lut) {
            __builtin_cpu_init();
            if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                __builtin_cpu_supports("avx512vl")) {
                f.avx512_ok = check_f8_avx512(f);
            }
            if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
                f.avx2_ok = check_f8_avx2(f);
                if (__builtin_cpu_supports("f16c")) {
                    f.avx2_f16c_ok = check_f8_avx2_f16c();
                }
            }
        }
        return f;
    }();
    return s;
}

// Signed E2M1 doubled values (exact match to ggml kvalues_mxfp4).
alignas(16) constexpr int8_t kNvfp4Signed[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

alignas(16) constexpr int8_t kIq4NlSigned[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

// Unsigned (kNvfp4Signed + 12) for single-instruction AVX-512 VNNI vpdpbusd (MXFP4):
// dot(w, x) = dot(w + 12, x) - 12 * sum(x).
alignas(64) constexpr uint8_t kMxfp4Plus12[64] = {
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
};

// Unsigned (kIq4NlSigned + 127) for single-instruction AVX-512 VNNI vpdpbusd:
// dot(w, x) = dot(w + 127, x) - 127 * sum(x).
alignas(64) constexpr uint8_t kIq4NlPlus127[64] = {
    0, 23, 44, 62, 78, 92, 105, 117, 128, 140, 152, 165, 180, 196, 216, 240,
    0, 23, 44, 62, 78, 92, 105, 117, 128, 140, 152, 165, 180, 196, 216, 240,
    0, 23, 44, 62, 78, 92, 105, 117, 128, 140, 152, 165, 180, 196, 216, 240,
    0, 23, 44, 62, 78, 92, 105, 117, 128, 140, 152, 165, 180, 196, 216, 240,
};

inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, 4);
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return uint16_t(bits >> 16);
}

// ---------------------------------------------------------------------------
// Quantized activation representation (built once per token/vector)
// ---------------------------------------------------------------------------

struct QuantAct {
    const float*        f32 = nullptr;
    uint32_t            K = 0;
    bool                has_q8 = false;
    bool                has_nv = false;
    bool                has_bf16 = false;

    std::vector<int8_t>   q8;       // [K] symmetric int8 per-32
    std::vector<float>    d32;      // [K/32]
    std::vector<int32_t>  sum32;    // [K/32]
    std::vector<int32_t>  sum16;    // [K/16] per-16 sums (for Q6_K / IQ1_M)

    // Pre-interleaved per-16 int16 activations for NVFP4 (W4A16-level 15-bit precision!)
    // Each 64-element block -> 32 lo int16 + 32 hi int16; zero bias term via signed madd_epi16.
    std::vector<int16_t>  nv_xlo16;     // [K/2]
    std::vector<int16_t>  nv_xhi16;     // [K/2]
    std::vector<float>    nv_d16;       // [K/16]
    std::vector<float>    nv_d16_perm;  // [K/16] per-block order [s0, s2, s1, s3]

    // BF16 activations (for AVX-512 BF16 F8_E4M3 / BF16)
    std::vector<uint16_t> bf16;     // [K]

    void prepare(const float* x, uint32_t k_dim, bool need_q8, bool need_nv, bool need_bf16) {
        f32 = x;
        K = k_dim;
        has_q8 = need_q8;
        has_nv = need_nv;
        has_bf16 = need_bf16;

        if (has_q8) {
            const uint32_t nb32 = K / 32u;
            q8.resize(K);
            d32.resize(nb32);
            sum32.resize(nb32);
            sum16.resize(nb32 * 2u);
            for (uint32_t b = 0; b < nb32; ++b) {
                const float* xb = x + size_t(b) * 32u;
                float amax = 0.0f;
                for (uint32_t i = 0; i < 32u; ++i) {
                    const float a = std::fabs(xb[i]);
                    if (a > amax) amax = a;
                }
                const float d = amax / 127.0f;
                const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
                d32[b] = d;
                int32_t s_lo = 0, s_hi = 0;
                int8_t* qb = q8.data() + size_t(b) * 32u;
                for (uint32_t i = 0; i < 32u; ++i) {
                    int32_t v = int32_t(std::lrintf(xb[i] * inv_d));
                    if (v > 127) v = 127;
                    if (v < -127) v = -127;
                    qb[i] = int8_t(v);
                    if (i < 16u) s_lo += v;
                    else s_hi += v;
                }
                sum16[b * 2u + 0u] = s_lo;
                sum16[b * 2u + 1u] = s_hi;
                sum32[b] = s_lo + s_hi;
            }
        }

        if (has_nv) {
            const uint32_t nb64 = K / 64u;
            const uint32_t nsub = nb64 * 4u;
            nv_xlo16.resize(size_t(nb64) * 32u);
            nv_xhi16.resize(size_t(nb64) * 32u);
            nv_d16.resize(nsub);
            nv_d16_perm.resize(nsub);
            for (uint32_t b = 0; b < nb64; ++b) {
                for (uint32_t s = 0; s < 4u; ++s) {
                    const float* xs = x + size_t(b) * 64u + size_t(s) * 16u;
                    float amax = 0.0f;
                    for (uint32_t i = 0; i < 16u; ++i) {
                        const float a = std::fabs(xs[i]);
                        if (a > amax) amax = a;
                    }
                    const float d = amax / 32767.0f;
                    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
                    nv_d16[b * 4u + s] = d;
                    int16_t* dlo = nv_xlo16.data() + size_t(b) * 32u + size_t(s) * 8u;
                    int16_t* dhi = nv_xhi16.data() + size_t(b) * 32u + size_t(s) * 8u;
                    for (uint32_t j = 0; j < 8u; ++j) {
                        int32_t vlo = int32_t(std::lrintf(xs[j] * inv_d));
                        int32_t vhi = int32_t(std::lrintf(xs[8u + j] * inv_d));
                        if (vlo > 32767) vlo = 32767;
                        else if (vlo < -32767) vlo = -32767;
                        if (vhi > 32767) vhi = 32767;
                        else if (vhi < -32767) vhi = -32767;
                        dlo[j] = int16_t(vlo);
                        dhi[j] = int16_t(vhi);
                    }
                }
                const uint32_t base = b * 4u;
                nv_d16_perm[base + 0u] = nv_d16[base + 0u];
                nv_d16_perm[base + 1u] = nv_d16[base + 2u];
                nv_d16_perm[base + 2u] = nv_d16[base + 1u];
                nv_d16_perm[base + 3u] = nv_d16[base + 3u];
            }
        }

        if (has_bf16) {
            bf16.resize(K);
            for (uint32_t i = 0; i < K; ++i) {
                bf16[i] = f32_to_bf16_rne(x[i]);
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Scalar reference row dot products (exact for all types)
// ---------------------------------------------------------------------------

float nvfp4_row_scalar(const uint8_t* row_ptr, uint32_t K, const QuantAct& xa) {
    const auto* row = reinterpret_cast<const block_nvfp4*>(row_ptr);
    const uint32_t nb = K / 64u;
    const float* u_lut = luts().ue4m3_half;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        for (uint32_t s = 0; s < 4u; ++s) {
            const float wsc = u_lut[row[b].d[s]];
            const float dx = xa.nv_d16[b * 4u + s];
            const int16_t* xlo = xa.nv_xlo16.data() + size_t(b) * 32u + size_t(s) * 8u;
            const int16_t* xhi = xa.nv_xhi16.data() + size_t(b) * 32u + size_t(s) * 8u;
            int32_t isum = 0;
            for (uint32_t j = 0; j < 8u; ++j) {
                const uint8_t byte = row[b].qs[s * 8u + j];
                isum += int32_t(kNvfp4Signed[byte & 0x0Fu]) * int32_t(xlo[j]);
                isum += int32_t(kNvfp4Signed[byte >> 4]) * int32_t(xhi[j]);
            }
            acc += wsc * dx * float(isum);
        }
    }
    return acc;
}

float q8_0_row_scalar(const uint8_t* row_ptr, uint32_t K, const QuantAct& xa) {
    const auto* row = reinterpret_cast<const block_q8_0*>(row_ptr);
    const uint32_t nb = K / 32u;
    const float* h_lut = luts().fp16_f32;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const float wsc = h_lut[row[b].d];
        const int8_t* xq = xa.q8.data() + size_t(b) * 32u;
        int32_t isum = 0;
        for (uint32_t i = 0; i < 32u; ++i) {
            isum += int32_t(row[b].qs[i]) * int32_t(xq[i]);
        }
        acc += wsc * xa.d32[b] * float(isum);
    }
    return acc;
}

float q4_k_row_scalar(const uint8_t* row_ptr, uint32_t K, const QuantAct& xa) {
    const auto* row = reinterpret_cast<const block_q4_K*>(row_ptr);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const block_q4_K& bk = row[b];
        const float d = h_lut[bk.d];
        const float dmin = h_lut[bk.dmin];
        uint8_t sc[8], mn[8];
        for (int j = 0; j < 4; ++j) {
            sc[j] = bk.scales[j] & 63u;
            mn[j] = bk.scales[j + 4] & 63u;
        }
        for (int j = 4; j < 8; ++j) {
            sc[j] = uint8_t((bk.scales[j + 4] & 0x0Fu) | ((bk.scales[j - 4] >> 6) << 4));
            mn[j] = uint8_t((bk.scales[j + 4] >> 4) | ((bk.scales[j] >> 6) << 4));
        }
        for (uint32_t g = 0; g < 4u; ++g) {
            const uint32_t xb0 = b * 8u + g * 2u;
            const int8_t* x0 = xa.q8.data() + size_t(xb0) * 32u;
            const int8_t* x1 = x0 + 32u;
            int32_t s0 = 0, s1 = 0;
            for (uint32_t v = 0; v < 32u; ++v) {
                const uint8_t byte = bk.qs[g * 32u + v];
                s0 += int32_t(byte & 0x0Fu) * int32_t(x0[v]);
                s1 += int32_t(byte >> 4) * int32_t(x1[v]);
            }
            acc += xa.d32[xb0] * (d * float(sc[2 * g]) * float(s0) -
                                  dmin * float(mn[2 * g]) * float(xa.sum32[xb0]));
            acc += xa.d32[xb0 + 1u] * (d * float(sc[2 * g + 1]) * float(s1) -
                                       dmin * float(mn[2 * g + 1]) * float(xa.sum32[xb0 + 1u]));
        }
    }
    return acc;
}

float f8_e4m3_row_scalar(const uint8_t* row_ptr, uint32_t K, const QuantAct& xa,
                         const float* side_row, uint32_t side_bk) {
    const float* lut = luts().fp8_e4m3;
    const float* x = xa.f32;
    float acc = 0.0f;
    if (side_row && side_bk > 0u) {
        const uint32_t n_bk = (K + side_bk - 1u) / side_bk;
        for (uint32_t kb = 0; kb < n_bk; ++kb) {
            const uint32_t k0 = kb * side_bk;
            const uint32_t k1 = std::min(K, k0 + side_bk);
            float sub = 0.0f;
            for (uint32_t k = k0; k < k1; ++k) {
                sub += lut[row_ptr[k]] * x[k];
            }
            acc += sub * side_row[kb];
        }
    } else {
        for (uint32_t k = 0; k < K; ++k) {
            acc += lut[row_ptr[k]] * x[k];
        }
        if (side_row) acc *= side_row[0];
    }
    return acc;
}

float generic_row_scalar(GgmlType type, const uint8_t* row_ptr, uint32_t K,
                         const QuantAct& xa, std::vector<float>& scratch) {
    if (type == GgmlType::F32) {
        const auto* w = reinterpret_cast<const float*>(row_ptr);
        float acc = 0.0f;
        for (uint32_t k = 0; k < K; ++k) acc += w[k] * xa.f32[k];
        return acc;
    }
    if (type == GgmlType::BF16) {
        const auto* w = reinterpret_cast<const uint16_t*>(row_ptr);
        float acc = 0.0f;
        for (uint32_t k = 0; k < K; ++k) acc += bf16_to_fp32(w[k]) * xa.f32[k];
        return acc;
    }
    if (type == GgmlType::F16) {
        const auto* w = reinterpret_cast<const uint16_t*>(row_ptr);
        const float* h_lut = luts().fp16_f32;
        float acc = 0.0f;
        for (uint32_t k = 0; k < K; ++k) acc += h_lut[w[k]] * xa.f32[k];
        return acc;
    }
    if (scratch.size() < K) scratch.resize(K);
    dequantize_row(type, row_ptr, scratch.data(), K);
    if (xa.has_q8) {
        float acc = 0.0f;
        const uint32_t nb32 = K / 32u;
        for (uint32_t b = 0; b < nb32; ++b) {
            float sub = 0.0f;
            const float* wp = scratch.data() + size_t(b) * 32u;
            const int8_t* xq = xa.q8.data() + size_t(b) * 32u;
            for (uint32_t j = 0; j < 32u; ++j) sub += wp[j] * float(xq[j]);
            acc += sub * xa.d32[b];
        }
        return acc;
    }
    float acc = 0.0f;
    for (uint32_t k = 0; k < K; ++k) acc += scratch[k] * xa.f32[k];
    return acc;
}

// ---------------------------------------------------------------------------
// SIMD helpers
// ---------------------------------------------------------------------------

inline void q4_k_unpack_scales(const uint8_t scales[12], uint8_t sc[8], uint8_t mn[8]) {
    for (int j = 0; j < 4; ++j) {
        sc[j] = static_cast<uint8_t>(scales[j] & 63u);
        mn[j] = static_cast<uint8_t>(scales[j + 4] & 63u);
    }
    for (int j = 4; j < 8; ++j) {
        sc[j] = static_cast<uint8_t>((scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4));
        mn[j] = static_cast<uint8_t>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
    }
}

#if defined(__x86_64__) || defined(_M_X64)

bool cpu_has_f16c() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("f16c");
}

__attribute__((target("avx2,fma")))
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx512f")))
static inline float hsum512_ps(__m512 v) {
    return _mm512_reduce_add_ps(v);
}

// ---------------------------------------------------------------------------
// NVFP4 — AVX-512 (W4A16-level per-16 int16 via vpmaddwd): 64 weights/iter,
// 4 rows at once, signed LUT directly (zero bias term, 15-bit activation precision!).
// ---------------------------------------------------------------------------

__attribute__((target("avx512f,avx512bw,avx512vl,fma")))
void nvfp4_dot4_avx512_vnni(const uint8_t* w0, const uint8_t* w1,
                            const uint8_t* w2, const uint8_t* w3,
                            uint32_t K, const QuantAct& xa, float out[4]) {
    const auto* r0 = reinterpret_cast<const block_nvfp4*>(w0);
    const auto* r1 = reinterpret_cast<const block_nvfp4*>(w1);
    const auto* r2 = reinterpret_cast<const block_nvfp4*>(w2);
    const auto* r3 = reinterpret_cast<const block_nvfp4*>(w3);
    const uint32_t nb = K / 64u;
    const float* u_lut = luts().ue4m3_half;

    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_load_si128(
        reinterpret_cast<const __m128i*>(kNvfp4Signed)));
    const __m256i lom256 = _mm256_set1_epi8(0x0F);

    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();
    __m128 acc2 = _mm_setzero_ps();
    __m128 acc3 = _mm_setzero_ps();

#define EMBER_NVFP4_512_STEP(BK, ACC_VEC)                                                          \
    do {                                                                                           \
        const block_nvfp4& bk = (BK);                                                              \
        __m256i qs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.qs));                  \
        __m256i wlo8 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(qs, lom256));                  \
        __m256i whi8 = _mm256_shuffle_epi8(                                                        \
            lut256, _mm256_and_si256(_mm256_srli_epi16(qs, 4), lom256));                           \
        __m512i wlo16 = _mm512_cvtepi8_epi16(wlo8);                                                \
        __m512i whi16 = _mm512_cvtepi8_epi16(whi8);                                                \
        __m512i sum16 = _mm512_add_epi32(_mm512_madd_epi16(wlo16, xlo),                            \
                                         _mm512_madd_epi16(whi16, xhi));                           \
        __m256i h1 = _mm256_hadd_epi32(_mm512_castsi512_si256(sum16),                              \
                                       _mm512_extracti64x4_epi64(sum16, 1));                       \
        __m128i s4 = _mm_hadd_epi32(_mm256_castsi256_si128(h1),                                    \
                                    _mm256_extracti128_si256(h1, 1));                              \
        __m128 wsc4 = _mm_setr_ps(u_lut[bk.d[0]], u_lut[bk.d[2]], u_lut[bk.d[1]], u_lut[bk.d[3]]); \
        (ACC_VEC) = _mm_fmadd_ps(_mm_mul_ps(wsc4, xd4), _mm_cvtepi32_ps(s4), (ACC_VEC));           \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const __m512i xlo = _mm512_loadu_si512(xa.nv_xlo16.data() + size_t(b) * 32u);
        const __m512i xhi = _mm512_loadu_si512(xa.nv_xhi16.data() + size_t(b) * 32u);
        const __m128 xd4 = _mm_loadu_ps(xa.nv_d16_perm.data() + size_t(b) * 4u);

        EMBER_NVFP4_512_STEP(r0[b], acc0);
        EMBER_NVFP4_512_STEP(r1[b], acc1);
        EMBER_NVFP4_512_STEP(r2[b], acc2);
        EMBER_NVFP4_512_STEP(r3[b], acc3);
    }
#undef EMBER_NVFP4_512_STEP

    __m128 vs[4] = {acc0, acc1, acc2, acc3};
    for (int ri = 0; ri < 4; ++ri) {
        __m128 v = _mm_add_ps(vs[ri], _mm_movehl_ps(vs[ri], vs[ri]));
        v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
        out[ri] = _mm_cvtss_f32(v);
    }
}

// ---------------------------------------------------------------------------
// NVFP4 — AVX2 + FMA (per-16 int16 via vpmaddwd; also used for AVX2+VNNI)
// ---------------------------------------------------------------------------

__attribute__((target("avx2,fma")))
void nvfp4_dot4_avx2(const uint8_t* w0, const uint8_t* w1,
                     const uint8_t* w2, const uint8_t* w3,
                     uint32_t K, const QuantAct& xa, float out[4]) {
    const auto* r0 = reinterpret_cast<const block_nvfp4*>(w0);
    const auto* r1 = reinterpret_cast<const block_nvfp4*>(w1);
    const auto* r2 = reinterpret_cast<const block_nvfp4*>(w2);
    const auto* r3 = reinterpret_cast<const block_nvfp4*>(w3);
    const uint32_t nb = K / 64u;
    const float* u_lut = luts().ue4m3_half;

    const __m128i lut128 = _mm_load_si128(reinterpret_cast<const __m128i*>(kNvfp4Signed));
    const __m128i lom128 = _mm_set1_epi8(0x0F);

    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();
    __m128 acc2 = _mm_setzero_ps();
    __m128 acc3 = _mm_setzero_ps();

#define EMBER_NVFP4_256_STEP(BK, ACC_VEC)                                                          \
    do {                                                                                           \
        const block_nvfp4& bk = (BK);                                                              \
        __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bk.qs));                     \
        __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bk.qs + 16));                \
        __m256i wlo0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut128, _mm_and_si128(q0, lom128)));  \
        __m256i whi0 = _mm256_cvtepi8_epi16(                                                       \
            _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q0, 4), lom128)));               \
        __m256i wlo1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut128, _mm_and_si128(q1, lom128)));  \
        __m256i whi1 = _mm256_cvtepi8_epi16(                                                       \
            _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q1, 4), lom128)));               \
        __m256i s01 = _mm256_add_epi32(_mm256_madd_epi16(wlo0, xlo0),                              \
                                       _mm256_madd_epi16(whi0, xhi0));                             \
        __m256i s23 = _mm256_add_epi32(_mm256_madd_epi16(wlo1, xlo1),                              \
                                       _mm256_madd_epi16(whi1, xhi1));                             \
        __m256i h1 = _mm256_hadd_epi32(s01, s23);                                                  \
        __m128i s4 = _mm_hadd_epi32(_mm256_castsi256_si128(h1),                                    \
                                    _mm256_extracti128_si256(h1, 1));                              \
        __m128 wsc4 = _mm_setr_ps(u_lut[bk.d[0]], u_lut[bk.d[2]], u_lut[bk.d[1]], u_lut[bk.d[3]]); \
        (ACC_VEC) = _mm_fmadd_ps(_mm_mul_ps(wsc4, xd4), _mm_cvtepi32_ps(s4), (ACC_VEC));           \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const __m256i xlo0 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(xa.nv_xlo16.data() + size_t(b) * 32u));
        const __m256i xlo1 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(xa.nv_xlo16.data() + size_t(b) * 32u + 16u));
        const __m256i xhi0 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(xa.nv_xhi16.data() + size_t(b) * 32u));
        const __m256i xhi1 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(xa.nv_xhi16.data() + size_t(b) * 32u + 16u));
        const __m128 xd4 = _mm_loadu_ps(xa.nv_d16_perm.data() + size_t(b) * 4u);

        EMBER_NVFP4_256_STEP(r0[b], acc0);
        EMBER_NVFP4_256_STEP(r1[b], acc1);
        EMBER_NVFP4_256_STEP(r2[b], acc2);
        EMBER_NVFP4_256_STEP(r3[b], acc3);
    }
#undef EMBER_NVFP4_256_STEP

    __m128 vs[4] = {acc0, acc1, acc2, acc3};
    for (int ri = 0; ri < 4; ++ri) {
        __m128 v = _mm_add_ps(vs[ri], _mm_movehl_ps(vs[ri], vs[ri]));
        v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
        out[ri] = _mm_cvtss_f32(v);
    }
}

__attribute__((target("avx2,fma")))
void nvfp4_dot4_avx2_vnni(const uint8_t* w0, const uint8_t* w1,
                          const uint8_t* w2, const uint8_t* w3,
                          uint32_t K, const QuantAct& xa, float out[4]) {
    nvfp4_dot4_avx2(w0, w1, w2, w3, K, xa, out);
}

// ---------------------------------------------------------------------------
// Q8_0 — AVX2 + FMA (sign-trick maddubs_epi16: works identically on AVX2/AVX512)
// ---------------------------------------------------------------------------

__attribute__((target("avx2,fma")))
void q8_0_dot4_avx2(const uint8_t* w0, const uint8_t* w1,
                    const uint8_t* w2, const uint8_t* w3,
                    uint32_t K, const QuantAct& xa, float out[4]) {
    const auto* r0 = reinterpret_cast<const block_q8_0*>(w0);
    const auto* r1 = reinterpret_cast<const block_q8_0*>(w1);
    const auto* r2 = reinterpret_cast<const block_q8_0*>(w2);
    const auto* r3 = reinterpret_cast<const block_q8_0*>(w3);
    const uint32_t nb = K / 32u;
    const float* h_lut = luts().fp16_f32;
    const __m256i ones16 = _mm256_set1_epi16(1);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

#define EMBER_Q8_DOT_BLK(BK, ACC_F)                                                                \
    do {                                                                                           \
        const block_q8_0& bk = (BK);                                                               \
        __m256i wq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.qs));                  \
        __m256i aw = _mm256_sign_epi8(wq, wq);                                                     \
        __m256i sx = _mm256_sign_epi8(xq, wq);                                                     \
        __m256i p16 = _mm256_maddubs_epi16(aw, sx);                                                \
        __m256i p32 = _mm256_madd_epi16(p16, ones16);                                              \
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(p32), _mm256_extracti128_si256(p32, 1));  \
        s = _mm_add_epi32(s, _mm_srli_si128(s, 8));                                                \
        s = _mm_add_epi32(s, _mm_srli_si128(s, 4));                                                \
        (ACC_F) += h_lut[bk.d] * xd * float(_mm_cvtsi128_si32(s));                                 \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const __m256i xq = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(xa.q8.data() + size_t(b) * 32u));
        const float xd = xa.d32[b];
        EMBER_Q8_DOT_BLK(r0[b], a0);
        EMBER_Q8_DOT_BLK(r1[b], a1);
        EMBER_Q8_DOT_BLK(r2[b], a2);
        EMBER_Q8_DOT_BLK(r3[b], a3);
    }
#undef EMBER_Q8_DOT_BLK
    out[0] = a0; out[1] = a1; out[2] = a2; out[3] = a3;
}

// ---------------------------------------------------------------------------
// Q4_K — AVX2+VNNI and AVX2+FMA (4 rows simultaneously)
// ---------------------------------------------------------------------------

__attribute__((target("avx2,fma")))
void q4_k_dot4_avx2(const uint8_t* w0, const uint8_t* w1,
                    const uint8_t* w2, const uint8_t* w3,
                    uint32_t K, const QuantAct& xa, float out[4]) {
    const block_q4_K* rs[4] = {
        reinterpret_cast<const block_q4_K*>(w0),
        reinterpret_cast<const block_q4_K*>(w1),
        reinterpret_cast<const block_q4_K*>(w2),
        reinterpret_cast<const block_q4_K*>(w3)
    };
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m256i lom = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t b = 0; b < nb; ++b) {
        for (int ri = 0; ri < 4; ++ri) {
            const block_q4_K& bk = rs[ri][b];
            const float d = h_lut[bk.d];
            const float dmin = h_lut[bk.dmin];
            uint8_t sc[8], mn[8];
            for (int j = 0; j < 4; ++j) {
                sc[j] = bk.scales[j] & 63u;
                mn[j] = bk.scales[j + 4] & 63u;
            }
            for (int j = 4; j < 8; ++j) {
                sc[j] = uint8_t((bk.scales[j + 4] & 0x0Fu) | ((bk.scales[j - 4] >> 6) << 4));
                mn[j] = uint8_t((bk.scales[j + 4] >> 4) | ((bk.scales[j] >> 6) << 4));
            }
            for (uint32_t g = 0; g < 4u; ++g) {
                const uint32_t xb0 = b * 8u + g * 2u;
                __m256i nbv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.qs + g * 32u));
                __m256i lo = _mm256_and_si256(nbv, lom);
                __m256i hi = _mm256_and_si256(_mm256_srli_epi16(nbv, 4), lom);
                __m256i x0 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(xa.q8.data() + size_t(xb0) * 32u));
                __m256i x1 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(xa.q8.data() + size_t(xb0 + 1u) * 32u));
                __m256i v0 = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, x0), ones16);
                __m128i s0 = _mm_add_epi32(_mm256_castsi256_si128(v0), _mm256_extracti128_si256(v0, 1));
                s0 = _mm_add_epi32(s0, _mm_srli_si128(s0, 8));
                s0 = _mm_add_epi32(s0, _mm_srli_si128(s0, 4));
                const int32_t d0 = _mm_cvtsi128_si32(s0);

                __m256i v1 = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, x1), ones16);
                __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(v1), _mm256_extracti128_si256(v1, 1));
                s1 = _mm_add_epi32(s1, _mm_srli_si128(s1, 8));
                s1 = _mm_add_epi32(s1, _mm_srli_si128(s1, 4));
                const int32_t d1 = _mm_cvtsi128_si32(s1);

                acc[ri] += xa.d32[xb0] * (d * float(sc[2 * g]) * float(d0) -
                                          dmin * float(mn[2 * g]) * float(xa.sum32[xb0]));
                acc[ri] += xa.d32[xb0 + 1u] * (d * float(sc[2 * g + 1]) * float(d1) -
                                               dmin * float(mn[2 * g + 1]) * float(xa.sum32[xb0 + 1u]));
            }
        }
    }
    for (int ri = 0; ri < 4; ++ri) out[ri] = acc[ri];
}

// ---------------------------------------------------------------------------
// IQ4_NL / IQ4_XS / Q2_0 / IQ2_S / IQ3_XXS / IQ3_S — AVX2 + FMA (4 rows)
// ---------------------------------------------------------------------------

__attribute__((target("avx2,fma")))
inline int32_t hsum128_i32(__m128i s) {
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx2,fma")))
inline int32_t hsum256_i32(__m256i v) {
    return hsum128_i32(_mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)));
}

__attribute__((target("avx2,fma")))
inline __m256i expand_32_signs_pm1(uint32_t s32) {
    const __m256i sb = _mm256_broadcastd_epi32(_mm_cvtsi32_si128(int(s32)));
    const __m256i shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bitmask = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
    const __m256i bytes = _mm256_shuffle_epi8(sb, shuf);
    const __m256i is_neg = _mm256_cmpeq_epi8(_mm256_and_si256(bytes, bitmask), bitmask);
    return _mm256_or_si256(is_neg, _mm256_set1_epi8(1));
}

__attribute__((target("avx2,fma")))
void iq4_nl_dot4_avx2(const uint8_t* w0, const uint8_t* w1,
                      const uint8_t* w2, const uint8_t* w3,
                      uint32_t K, const QuantAct& xa, float out[4]) {
    const block_iq4_nl* rs[4] = {
        reinterpret_cast<const block_iq4_nl*>(w0),
        reinterpret_cast<const block_iq4_nl*>(w1),
        reinterpret_cast<const block_iq4_nl*>(w2),
        reinterpret_cast<const block_iq4_nl*>(w3)
    };
    const uint32_t nb = K / 32u;
    const float* h_lut = luts().fp16_f32;
    const __m128i lut16 = _mm_load_si128(reinterpret_cast<const __m128i*>(kIq4NlSigned));
    const __m128i lom16 = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t b = 0; b < nb; ++b) {
        const __m256i xq = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(xa.q8.data() + size_t(b) * 32u));
        const float xd = xa.d32[b];
        for (int ri = 0; ri < 4; ++ri) {
            const block_iq4_nl& bk = rs[ri][b];
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bk.qs));
            const __m128i wlo = _mm_shuffle_epi8(lut16, _mm_and_si128(raw, lom16));
            const __m128i whi = _mm_shuffle_epi8(lut16, _mm_and_si128(_mm_srli_epi16(raw, 4), lom16));
            const __m256i wq = _mm256_set_m128i(whi, wlo);
            const __m256i aw = _mm256_sign_epi8(wq, wq);
            const __m256i sx = _mm256_sign_epi8(xq, wq);
            const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16);
            acc[ri] += h_lut[bk.d] * xd * float(hsum256_i32(p32));
        }
    }
    for (int ri = 0; ri < 4; ++ri) out[ri] = acc[ri];
}

__attribute__((target("avx2,fma")))
void iq4_xs_dot4_avx2(const uint8_t* w0, const uint8_t* w1,
                      const uint8_t* w2, const uint8_t* w3,
                      uint32_t K, const QuantAct& xa, float out[4]) {
    const block_iq4_xs* rs[4] = {
        reinterpret_cast<const block_iq4_xs*>(w0),
        reinterpret_cast<const block_iq4_xs*>(w1),
        reinterpret_cast<const block_iq4_xs*>(w2),
        reinterpret_cast<const block_iq4_xs*>(w3)
    };
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m128i lut16 = _mm_load_si128(reinterpret_cast<const __m128i*>(kIq4NlSigned));
    const __m128i lom16 = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t b = 0; b < nb; ++b) {
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            const uint32_t xb = b * 8u + ib;
            const __m256i xq = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(xa.q8.data() + size_t(xb) * 32u));
            const float xd = xa.d32[xb];
            for (int ri = 0; ri < 4; ++ri) {
                const block_iq4_xs& bk = rs[ri][b];
                const int ls = ((bk.scales_l[ib >> 1] >> (4u * (ib & 1u))) & 0x0Fu) |
                               (((bk.scales_h >> (2u * ib)) & 3u) << 4);
                const float dl = h_lut[bk.d] * float(ls - 32);
                const __m128i raw = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(bk.qs + size_t(ib) * 16u));
                const __m128i wlo = _mm_shuffle_epi8(lut16, _mm_and_si128(raw, lom16));
                const __m128i whi = _mm_shuffle_epi8(lut16, _mm_and_si128(_mm_srli_epi16(raw, 4), lom16));
                const __m256i wq = _mm256_set_m128i(whi, wlo);
                const __m256i aw = _mm256_sign_epi8(wq, wq);
                const __m256i sx = _mm256_sign_epi8(xq, wq);
                const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16);
                acc[ri] += dl * xd * float(hsum256_i32(p32));
            }
        }
    }
    for (int ri = 0; ri < 4; ++ri) out[ri] = acc[ri];
}

__attribute__((target("avx2,fma")))
void q2_0_dot4_avx2(const uint8_t* w0, const uint8_t* w1,
                    const uint8_t* w2, const uint8_t* w3,
                    uint32_t K, const QuantAct& xa, float out[4]) {
    const block_q2_0* rs[4] = {
        reinterpret_cast<const block_q2_0*>(w0),
        reinterpret_cast<const block_q2_0*>(w1),
        reinterpret_cast<const block_q2_0*>(w2),
        reinterpret_cast<const block_q2_0*>(w3)
    };
    const uint32_t nb = K / 64u;
    const float* h_lut = luts().fp16_f32;
    const __m256i m0 = _mm256_set1_epi32(0x00000003);
    const __m256i m1 = _mm256_set1_epi32(0x00000300);
    const __m256i m2 = _mm256_set1_epi32(0x00030000);
    const __m256i m3 = _mm256_set1_epi32(0x03000000);
    const __m256i ones16 = _mm256_set1_epi16(1);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t b = 0; b < nb; ++b) {
        for (uint32_t c = 0; c < 2u; ++c) {
            const uint32_t xb = b * 2u + c;
            const __m256i xq = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(xa.q8.data() + size_t(xb) * 32u));
            const float xd = xa.d32[xb];
            const int32_t xs = xa.sum32[xb];
            for (int ri = 0; ri < 4; ++ri) {
                const block_q2_0& bk = rs[ri][b];
                const __m256i raw = _mm256_cvtepu8_epi32(
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bk.qs + c * 8u)));
                const __m256i q32 = _mm256_or_si256(
                    _mm256_or_si256(_mm256_and_si256(raw, m0),
                                    _mm256_and_si256(_mm256_slli_epi32(raw, 6), m1)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi32(raw, 12), m2),
                                    _mm256_and_si256(_mm256_slli_epi32(raw, 18), m3)));
                const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(q32, xq), ones16);
                acc[ri] += h_lut[bk.d] * xd * float(hsum256_i32(p32) - xs);
            }
        }
    }
    for (int ri = 0; ri < 4; ++ri) out[ri] = acc[ri];
}

__attribute__((target("avx2,fma")))
void iq2_s_dot4_avx2(const uint8_t* w0, const uint8_t* w1,
                     const uint8_t* w2, const uint8_t* w3,
                     uint32_t K, const QuantAct& xa, float out[4]) {
    const block_iq2_s* rs[4] = {
        reinterpret_cast<const block_iq2_s*>(w0),
        reinterpret_cast<const block_iq2_s*>(w1),
        reinterpret_cast<const block_iq2_s*>(w2),
        reinterpret_cast<const block_iq2_s*>(w3)
    };
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m256i ones16 = _mm256_set1_epi16(1);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t b = 0; b < nb; ++b) {
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            const uint32_t xb = b * 8u + ib;
            const __m256i xq = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(xa.q8.data() + size_t(xb) * 32u));
            const float xd = xa.d32[xb];
            for (int ri = 0; ri < 4; ++ri) {
                const block_iq2_s& bk = rs[ri][b];
                const float d = h_lut[bk.d] * 0.25f;
                const uint8_t sc = bk.scales[ib];
                const float db0 = d * (0.5f + float(sc & 0x0Fu));
                const float db1 = d * (0.5f + float(sc >> 4));
                const uint8_t* qs = bk.qs + 4u * ib;
                const uint32_t qhb = bk.qh[ib];
                uint32_t s32 = 0;
                std::memcpy(&s32, bk.qs + 32u + 4u * ib, 4);
                const __m256i g = _mm256_set_epi64x(
                    int64_t(iq::k_iq2s_grid[qs[3] | ((qhb << 2) & 0x300u)]),
                    int64_t(iq::k_iq2s_grid[qs[2] | ((qhb << 4) & 0x300u)]),
                    int64_t(iq::k_iq2s_grid[qs[1] | ((qhb << 6) & 0x300u)]),
                    int64_t(iq::k_iq2s_grid[qs[0] | ((qhb << 8) & 0x300u)]));
                const __m256i sx = _mm256_sign_epi8(xq, expand_32_signs_pm1(s32));
                const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(g, sx), ones16);
                const int32_t d0 = hsum128_i32(_mm256_castsi256_si128(p32));
                const int32_t d1 = hsum128_i32(_mm256_extracti128_si256(p32, 1));
                acc[ri] += xd * (db0 * float(d0) + db1 * float(d1));
            }
        }
    }
    for (int ri = 0; ri < 4; ++ri) out[ri] = acc[ri];
}

__attribute__((target("avx2,fma")))
void iq3_xxs_dot4_avx2(const uint8_t* w0, const uint8_t* w1,
                       const uint8_t* w2, const uint8_t* w3,
                       uint32_t K, const QuantAct& xa, float out[4]) {
    const block_iq3_xxs* rs[4] = {
        reinterpret_cast<const block_iq3_xxs*>(w0),
        reinterpret_cast<const block_iq3_xxs*>(w1),
        reinterpret_cast<const block_iq3_xxs*>(w2),
        reinterpret_cast<const block_iq3_xxs*>(w3)
    };
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m256i ones16 = _mm256_set1_epi16(1);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t b = 0; b < nb; ++b) {
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            const uint32_t xb = b * 8u + ib;
            const __m256i xq = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(xa.q8.data() + size_t(xb) * 32u));
            const float xd = xa.d32[xb];
            for (int ri = 0; ri < 4; ++ri) {
                const block_iq3_xxs& bk = rs[ri][b];
                uint32_t aux32 = 0;
                std::memcpy(&aux32, bk.qs + 64u + 4u * ib, 4);
                const float db = h_lut[bk.d] * (0.5f + float(aux32 >> 28)) * 0.5f;
                const uint32_t s32 =
                    uint32_t(iq::k_signs_iq2xs[(aux32 >>  0) & 127u]) |
                    (uint32_t(iq::k_signs_iq2xs[(aux32 >>  7) & 127u]) << 8) |
                    (uint32_t(iq::k_signs_iq2xs[(aux32 >> 14) & 127u]) << 16) |
                    (uint32_t(iq::k_signs_iq2xs[(aux32 >> 21) & 127u]) << 24);
                const uint8_t* qs = bk.qs + 8u * ib;
                const __m256i g = _mm256_set_epi32(
                    int(iq::k_iq3xxs_grid[qs[7]]), int(iq::k_iq3xxs_grid[qs[6]]),
                    int(iq::k_iq3xxs_grid[qs[5]]), int(iq::k_iq3xxs_grid[qs[4]]),
                    int(iq::k_iq3xxs_grid[qs[3]]), int(iq::k_iq3xxs_grid[qs[2]]),
                    int(iq::k_iq3xxs_grid[qs[1]]), int(iq::k_iq3xxs_grid[qs[0]]));
                const __m256i sx = _mm256_sign_epi8(xq, expand_32_signs_pm1(s32));
                const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(g, sx), ones16);
                acc[ri] += db * xd * float(hsum256_i32(p32));
            }
        }
    }
    for (int ri = 0; ri < 4; ++ri) out[ri] = acc[ri];
}

__attribute__((target("avx2,fma")))
void iq3_s_dot4_avx2(const uint8_t* w0, const uint8_t* w1,
                     const uint8_t* w2, const uint8_t* w3,
                     uint32_t K, const QuantAct& xa, float out[4]) {
    const block_iq3_s* rs[4] = {
        reinterpret_cast<const block_iq3_s*>(w0),
        reinterpret_cast<const block_iq3_s*>(w1),
        reinterpret_cast<const block_iq3_s*>(w2),
        reinterpret_cast<const block_iq3_s*>(w3)
    };
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m256i ones16 = _mm256_set1_epi16(1);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t b = 0; b < nb; ++b) {
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            const uint32_t xb = b * 8u + ib;
            const __m256i xq = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(xa.q8.data() + size_t(xb) * 32u));
            const float xd = xa.d32[xb];
            for (int ri = 0; ri < 4; ++ri) {
                const block_iq3_s& bk = rs[ri][b];
                const uint8_t scb = bk.scales[ib >> 1];
                const uint32_t sc = (ib & 1u) ? uint32_t(scb >> 4) : uint32_t(scb & 0x0Fu);
                const float db = h_lut[bk.d] * float(1u + 2u * sc);
                const uint32_t qhb = bk.qh[ib];
                uint32_t s32 = 0;
                std::memcpy(&s32, bk.signs + 4u * ib, 4);
                const uint8_t* qs = bk.qs + 8u * ib;
                const __m256i g = _mm256_set_epi32(
                    int(iq::k_iq3s_grid[qs[7] | ((qhb << 1) & 256u)]),
                    int(iq::k_iq3s_grid[qs[6] | ((qhb << 2) & 256u)]),
                    int(iq::k_iq3s_grid[qs[5] | ((qhb << 3) & 256u)]),
                    int(iq::k_iq3s_grid[qs[4] | ((qhb << 4) & 256u)]),
                    int(iq::k_iq3s_grid[qs[3] | ((qhb << 5) & 256u)]),
                    int(iq::k_iq3s_grid[qs[2] | ((qhb << 6) & 256u)]),
                    int(iq::k_iq3s_grid[qs[1] | ((qhb << 7) & 256u)]),
                    int(iq::k_iq3s_grid[qs[0] | ((qhb << 8) & 256u)]));
                const __m256i sx = _mm256_sign_epi8(xq, expand_32_signs_pm1(s32));
                const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(g, sx), ones16);
                acc[ri] += db * xd * float(hsum256_i32(p32));
            }
        }
    }
    for (int ri = 0; ri < 4; ++ri) out[ri] = acc[ri];
}

// ---------------------------------------------------------------------------
// IQ2_XXS / IQ2_XS / IQ1_S / IQ1_M — AVX2 + FMA (4 rows)
// IQ2_*: unsigned grid bytes (8/25/43) x sign-applied q8 activations, like IQ2_S.
// IQ1_*: dl * (g + delta) with g in {-1,0,1}, delta = +-1/8 is computed exactly as
// (dl / 8) * (8g +- 1) in int8, so the integer dot product carries no rounding.
// ---------------------------------------------------------------------------

inline uint32_t iq2_signs32(uint32_t aux) {
    return uint32_t(iq::k_signs_iq2xs[(aux >>  0) & 127u]) |
           (uint32_t(iq::k_signs_iq2xs[(aux >>  7) & 127u]) << 8) |
           (uint32_t(iq::k_signs_iq2xs[(aux >> 14) & 127u]) << 16) |
           (uint32_t(iq::k_signs_iq2xs[(aux >> 21) & 127u]) << 24);
}

__attribute__((target("avx2,fma")))
void iq2_xxs_dot4_avx2(const uint8_t* w0, const uint8_t* w1,
                       const uint8_t* w2, const uint8_t* w3,
                       uint32_t K, const QuantAct& xa, float out[4]) {
    const block_iq2_xxs* rs[4] = {
        reinterpret_cast<const block_iq2_xxs*>(w0),
        reinterpret_cast<const block_iq2_xxs*>(w1),
        reinterpret_cast<const block_iq2_xxs*>(w2),
        reinterpret_cast<const block_iq2_xxs*>(w3)
    };
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m256i ones16 = _mm256_set1_epi16(1);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t b = 0; b < nb; ++b) {
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            const uint32_t xb = b * 8u + ib;
            const __m256i xq = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(xa.q8.data() + size_t(xb) * 32u));
            const float xd = xa.d32[xb];
            for (int ri = 0; ri < 4; ++ri) {
                const block_iq2_xxs& bk = rs[ri][b];
                uint32_t aux[2];
                std::memcpy(aux, bk.qs + 4u * ib, 8);
                const float db = h_lut[bk.d] * (0.5f + float(aux[1] >> 28)) * 0.25f;
                const __m256i g = _mm256_set_epi64x(
                    int64_t(iq::k_iq2xxs_grid[(aux[0] >> 24) & 0xFFu]),
                    int64_t(iq::k_iq2xxs_grid[(aux[0] >> 16) & 0xFFu]),
                    int64_t(iq::k_iq2xxs_grid[(aux[0] >>  8) & 0xFFu]),
                    int64_t(iq::k_iq2xxs_grid[(aux[0] >>  0) & 0xFFu]));
                const __m256i sx = _mm256_sign_epi8(xq, expand_32_signs_pm1(iq2_signs32(aux[1])));
                const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(g, sx), ones16);
                acc[ri] += db * xd * float(hsum256_i32(p32));
            }
        }
    }
    for (int ri = 0; ri < 4; ++ri) out[ri] = acc[ri];
}

__attribute__((target("avx2,fma")))
void iq2_xs_dot4_avx2(const uint8_t* w0, const uint8_t* w1,
                      const uint8_t* w2, const uint8_t* w3,
                      uint32_t K, const QuantAct& xa, float out[4]) {
    const block_iq2_xs* rs[4] = {
        reinterpret_cast<const block_iq2_xs*>(w0),
        reinterpret_cast<const block_iq2_xs*>(w1),
        reinterpret_cast<const block_iq2_xs*>(w2),
        reinterpret_cast<const block_iq2_xs*>(w3)
    };
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m256i ones16 = _mm256_set1_epi16(1);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t b = 0; b < nb; ++b) {
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            const uint32_t xb = b * 8u + ib;
            const __m256i xq = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(xa.q8.data() + size_t(xb) * 32u));
            const float xd = xa.d32[xb];
            for (int ri = 0; ri < 4; ++ri) {
                const block_iq2_xs& bk = rs[ri][b];
                const float d = h_lut[bk.d] * 0.25f;
                const uint8_t sc = bk.scales[ib];
                const float db0 = d * (0.5f + float(sc & 0x0Fu));
                const float db1 = d * (0.5f + float(sc >> 4));
                const uint16_t* q = bk.qs + 4u * ib;
                const uint32_t s32 = uint32_t(iq::k_signs_iq2xs[q[0] >> 9]) |
                                     (uint32_t(iq::k_signs_iq2xs[q[1] >> 9]) << 8) |
                                     (uint32_t(iq::k_signs_iq2xs[q[2] >> 9]) << 16) |
                                     (uint32_t(iq::k_signs_iq2xs[q[3] >> 9]) << 24);
                const __m256i g = _mm256_set_epi64x(
                    int64_t(iq::k_iq2xs_grid[q[3] & 511u]), int64_t(iq::k_iq2xs_grid[q[2] & 511u]),
                    int64_t(iq::k_iq2xs_grid[q[1] & 511u]), int64_t(iq::k_iq2xs_grid[q[0] & 511u]));
                const __m256i sx = _mm256_sign_epi8(xq, expand_32_signs_pm1(s32));
                const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(g, sx), ones16);
                const int32_t d0 = hsum128_i32(_mm256_castsi256_si128(p32));
                const int32_t d1 = hsum128_i32(_mm256_extracti128_si256(p32, 1));
                acc[ri] += xd * (db0 * float(d0) + db1 * float(d1));
            }
        }
    }
    for (int ri = 0; ri < 4; ++ri) out[ri] = acc[ri];
}

// int8 lanes of 8*g + s (g in {-1,0,1} from iq1s_grid, s = +-1 per 8-lane group).
__attribute__((target("avx2,fma")))
inline __m256i iq1_w8(uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3,
                      uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3) {
    const __m256i g = _mm256_set_epi64x(int64_t(g3), int64_t(g2), int64_t(g1), int64_t(g0));
    const __m256i sv = _mm256_set_epi64x(int64_t(s3), int64_t(s2), int64_t(s1), int64_t(s0));
    const __m256i g2x = _mm256_add_epi8(g, g);
    const __m256i g4x = _mm256_add_epi8(g2x, g2x);
    return _mm256_add_epi8(_mm256_add_epi8(g4x, g4x), sv);
}

constexpr uint64_t kIq1Plus  = 0x0101010101010101ull; // delta = +1/8
constexpr uint64_t kIq1Minus = 0xFFFFFFFFFFFFFFFFull; // delta = -1/8

__attribute__((target("avx2,fma")))
void iq1_s_dot4_avx2(const uint8_t* w0, const uint8_t* w1,
                     const uint8_t* w2, const uint8_t* w3,
                     uint32_t K, const QuantAct& xa, float out[4]) {
    const block_iq1_s* rs[4] = {
        reinterpret_cast<const block_iq1_s*>(w0),
        reinterpret_cast<const block_iq1_s*>(w1),
        reinterpret_cast<const block_iq1_s*>(w2),
        reinterpret_cast<const block_iq1_s*>(w3)
    };
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m256i ones16 = _mm256_set1_epi16(1);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t b = 0; b < nb; ++b) {
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            const uint32_t xb = b * 8u + ib;
            const __m256i xq = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(xa.q8.data() + size_t(xb) * 32u));
            const float xd = xa.d32[xb];
            for (int ri = 0; ri < 4; ++ri) {
                const block_iq1_s& bk = rs[ri][b];
                const uint32_t qh = bk.qh[ib];
                const uint8_t* qs = bk.qs + 4u * ib;
                const float dl8 = h_lut[bk.d] * float(2u * ((qh >> 12) & 7u) + 1u) * 0.125f;
                const uint64_t sv = (qh & 0x8000u) ? kIq1Minus : kIq1Plus;
                const __m256i w = iq1_w8(iq::k_iq1s_grid[qs[0] | ((qh << 8) & 0x700u)],
                                         iq::k_iq1s_grid[qs[1] | ((qh << 5) & 0x700u)],
                                         iq::k_iq1s_grid[qs[2] | ((qh << 2) & 0x700u)],
                                         iq::k_iq1s_grid[qs[3] | ((qh >> 1) & 0x700u)],
                                         sv, sv, sv, sv);
                const __m256i p32 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(xq, w)), ones16);
                acc[ri] += dl8 * xd * float(hsum256_i32(p32));
            }
        }
    }
    for (int ri = 0; ri < 4; ++ri) out[ri] = acc[ri];
}

__attribute__((target("avx2,fma")))
void iq1_m_dot4_avx2(const uint8_t* w0, const uint8_t* w1,
                     const uint8_t* w2, const uint8_t* w3,
                     uint32_t K, const QuantAct& xa, float out[4]) {
    const block_iq1_m* rs[4] = {
        reinterpret_cast<const block_iq1_m*>(w0),
        reinterpret_cast<const block_iq1_m*>(w1),
        reinterpret_cast<const block_iq1_m*>(w2),
        reinterpret_cast<const block_iq1_m*>(w3)
    };
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m256i ones16 = _mm256_set1_epi16(1);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dsup[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t b = 0; b < nb; ++b) {
        for (int ri = 0; ri < 4; ++ri) dsup[ri] = h_lut[iq1m_scale_bits(rs[ri][b].scales)] * 0.125f;
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            const uint32_t xb = b * 8u + ib;
            const __m256i xq = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(xa.q8.data() + size_t(xb) * 32u));
            const float xd = xa.d32[xb];
            for (int ri = 0; ri < 4; ++ri) {
                const block_iq1_m& bk = rs[ri][b];
                uint16_t sc;
                std::memcpy(&sc, bk.scales + 2u * (ib >> 1), 2);
                const uint32_t sh = 6u * (ib & 1u);
                const float dl1 = dsup[ri] * float(2u * ((sc >> sh) & 7u) + 1u);
                const float dl2 = dsup[ri] * float(2u * ((sc >> (sh + 3u)) & 7u) + 1u);
                const uint8_t* qs = bk.qs + 4u * ib;
                const uint32_t h0 = bk.qh[2u * ib + 0u];
                const uint32_t h1 = bk.qh[2u * ib + 1u];
                const __m256i w = iq1_w8(iq::k_iq1s_grid[qs[0] | ((h0 << 8) & 0x700u)],
                                         iq::k_iq1s_grid[qs[1] | ((h0 << 4) & 0x700u)],
                                         iq::k_iq1s_grid[qs[2] | ((h1 << 8) & 0x700u)],
                                         iq::k_iq1s_grid[qs[3] | ((h1 << 4) & 0x700u)],
                                         (h0 & 0x08u) ? kIq1Minus : kIq1Plus,
                                         (h0 & 0x80u) ? kIq1Minus : kIq1Plus,
                                         (h1 & 0x08u) ? kIq1Minus : kIq1Plus,
                                         (h1 & 0x80u) ? kIq1Minus : kIq1Plus);
                const __m256i p32 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(xq, w)), ones16);
                const int32_t d0 = hsum128_i32(_mm256_castsi256_si128(p32));
                const int32_t d1 = hsum128_i32(_mm256_extracti128_si256(p32, 1));
                acc[ri] += xd * (dl1 * float(d0) + dl2 * float(d1));
            }
        }
    }
    for (int ri = 0; ri < 4; ++ri) out[ri] = acc[ri];
}

// ---------------------------------------------------------------------------
// Q5_K / Q6_K / MXFP4 / F32 / F16 / BF16 — AVX2 + FMA (4 rows)
// ---------------------------------------------------------------------------

__attribute__((target("avx2,fma")))
void q5_k_dot4_avx2(const uint8_t* w0, const uint8_t* w1,
                    const uint8_t* w2, const uint8_t* w3,
                    uint32_t K, const QuantAct& xa, float out[4]) {
    const block_q5_K* rs[4] = {
        reinterpret_cast<const block_q5_K*>(w0),
        reinterpret_cast<const block_q5_K*>(w1),
        reinterpret_cast<const block_q5_K*>(w2),
        reinterpret_cast<const block_q5_K*>(w3)
    };
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m256i lom = _mm256_set1_epi8(0x0F);
    const __m256i bit0 = _mm256_set1_epi8(1);
    const __m256i bit1 = _mm256_set1_epi8(2);
    const __m256i ones16 = _mm256_set1_epi16(1);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t b = 0; b < nb; ++b) {
        for (int ri = 0; ri < 4; ++ri) {
            const block_q5_K& bk = rs[ri][b];
            const float d = h_lut[bk.d];
            const float dmin = h_lut[bk.dmin];
            uint8_t sc[8], mn[8];
            q4_k_unpack_scales(bk.scales, sc, mn);
            __m256i qh_cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.qh));
            for (uint32_t g = 0; g < 4u; ++g) {
                const uint32_t xb0 = b * 8u + g * 2u;
                const __m256i nbv = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(bk.qs + g * 32u));
                const __m256i h_lo = _mm256_slli_epi16(_mm256_and_si256(qh_cur, bit0), 4);
                const __m256i h_hi = _mm256_slli_epi16(_mm256_and_si256(qh_cur, bit1), 3);
                const __m256i lo = _mm256_or_si256(_mm256_and_si256(nbv, lom), h_lo);
                const __m256i hi = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(nbv, 4), lom), h_hi);
                qh_cur = _mm256_srli_epi16(qh_cur, 2);

                const __m256i x0 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(xa.q8.data() + size_t(xb0) * 32u));
                const __m256i x1 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(xa.q8.data() + size_t(xb0 + 1u) * 32u));
                const int32_t d0 = hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(lo, x0), ones16));
                const int32_t d1 = hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(hi, x1), ones16));

                acc[ri] += xa.d32[xb0] * (d * float(sc[2u * g]) * float(d0) -
                                          dmin * float(mn[2u * g]) * float(xa.sum32[xb0]));
                acc[ri] += xa.d32[xb0 + 1u] * (d * float(sc[2u * g + 1u]) * float(d1) -
                                               dmin * float(mn[2u * g + 1u]) * float(xa.sum32[xb0 + 1u]));
            }
        }
    }
    for (int ri = 0; ri < 4; ++ri) out[ri] = acc[ri];
}

__attribute__((target("avx2,fma")))
void q6_k_dot4_avx2(const uint8_t* w0, const uint8_t* w1,
                    const uint8_t* w2, const uint8_t* w3,
                    uint32_t K, const QuantAct& xa, float out[4]) {
    const block_q6_K* rs[4] = {
        reinterpret_cast<const block_q6_K*>(w0),
        reinterpret_cast<const block_q6_K*>(w1),
        reinterpret_cast<const block_q6_K*>(w2),
        reinterpret_cast<const block_q6_K*>(w3)
    };
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m256i lom = _mm256_set1_epi8(0x0F);
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i m0C = _mm256_set1_epi8(0x0C);
    const __m256i m30 = _mm256_set1_epi8(0x30);
    const __m256i mC0 = _mm256_set1_epi8(static_cast<char>(0xC0u));
    const __m256i ones16 = _mm256_set1_epi16(1);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t b = 0; b < nb; ++b) {
        for (uint32_t h = 0; h < 2u; ++h) {
            const uint32_t xb = b * 8u + h * 4u;
            const uint32_t j16 = b * 16u + h * 8u;
            const __m256i x0 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(xa.q8.data() + size_t(xb + 0u) * 32u));
            const __m256i x1 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(xa.q8.data() + size_t(xb + 1u) * 32u));
            const __m256i x2 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(xa.q8.data() + size_t(xb + 2u) * 32u));
            const __m256i x3 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(xa.q8.data() + size_t(xb + 3u) * 32u));
            const float xd0 = xa.d32[xb + 0u], xd1 = xa.d32[xb + 1u];
            const float xd2 = xa.d32[xb + 2u], xd3 = xa.d32[xb + 3u];
            const int32_t* s16 = xa.sum16.data() + j16;

            for (int ri = 0; ri < 4; ++ri) {
                const block_q6_K& bk = rs[ri][b];
                const float d = h_lut[bk.d];
                const uint8_t* ql = bk.ql + h * 64u;
                const uint8_t* qh = bk.qh + h * 32u;
                const int8_t* sc = bk.scales + h * 8u;
                const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql));
                const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32u));
                const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));

                const __m256i q0 = _mm256_or_si256(
                    _mm256_and_si256(ql0, lom), _mm256_slli_epi16(_mm256_and_si256(qhv, m03), 4));
                const __m256i q1 = _mm256_or_si256(
                    _mm256_and_si256(ql1, lom), _mm256_slli_epi16(_mm256_and_si256(qhv, m0C), 2));
                const __m256i q2 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql0, 4), lom), _mm256_and_si256(qhv, m30));
                const __m256i q3 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql1, 4), lom),
                    _mm256_srli_epi16(_mm256_and_si256(qhv, mC0), 2));

                float sub_sum = 0.0f;
#define EMBER_Q6K_AVX2_SUB(QV, XV, XD, IDX)                                                        \
    do {                                                                                           \
        const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16((QV), (XV)), ones16);           \
        const int32_t d_lo = hsum128_i32(_mm256_castsi256_si128(p32)) - 32 * s16[(IDX)];           \
        const int32_t d_hi = hsum128_i32(_mm256_extracti128_si256(p32, 1)) - 32 * s16[(IDX) + 1];  \
        sub_sum += (XD) * (float(sc[(IDX)]) * float(d_lo) + float(sc[(IDX) + 1]) * float(d_hi));   \
    } while (0)
                EMBER_Q6K_AVX2_SUB(q0, x0, xd0, 0);
                EMBER_Q6K_AVX2_SUB(q1, x1, xd1, 2);
                EMBER_Q6K_AVX2_SUB(q2, x2, xd2, 4);
                EMBER_Q6K_AVX2_SUB(q3, x3, xd3, 6);
#undef EMBER_Q6K_AVX2_SUB
                acc[ri] += d * sub_sum;
            }
        }
    }
    for (int ri = 0; ri < 4; ++ri) out[ri] = acc[ri];
}

__attribute__((target("avx2,fma")))
void mxfp4_dot4_avx2(const uint8_t* w0, const uint8_t* w1,
                     const uint8_t* w2, const uint8_t* w3,
                     uint32_t K, const QuantAct& xa, float out[4]) {
    const block_mxfp4* rs[4] = {
        reinterpret_cast<const block_mxfp4*>(w0),
        reinterpret_cast<const block_mxfp4*>(w1),
        reinterpret_cast<const block_mxfp4*>(w2),
        reinterpret_cast<const block_mxfp4*>(w3)
    };
    const uint32_t nb = K / 32u;
    const float* e_lut = luts().e8m0_half;
    const __m128i lut16 = _mm_load_si128(reinterpret_cast<const __m128i*>(kNvfp4Signed));
    const __m128i lom16 = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t b = 0; b < nb; ++b) {
        const __m256i xq = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(xa.q8.data() + size_t(b) * 32u));
        const float xd = xa.d32[b];
        for (int ri = 0; ri < 4; ++ri) {
            const block_mxfp4& bk = rs[ri][b];
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bk.qs));
            const __m128i wlo = _mm_shuffle_epi8(lut16, _mm_and_si128(raw, lom16));
            const __m128i whi = _mm_shuffle_epi8(lut16, _mm_and_si128(_mm_srli_epi16(raw, 4), lom16));
            const __m256i wq = _mm256_set_m128i(whi, wlo);
            const __m256i aw = _mm256_sign_epi8(wq, wq);
            const __m256i sx = _mm256_sign_epi8(xq, wq);
            const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16);
            acc[ri] += e_lut[bk.e] * xd * float(hsum256_i32(p32));
        }
    }
    for (int ri = 0; ri < 4; ++ri) out[ri] = acc[ri];
}

__attribute__((target("avx2,fma")))
void f32_dot4_avx2(const uint8_t* w0, const uint8_t* w1,
                   const uint8_t* w2, const uint8_t* w3,
                   uint32_t K, const QuantAct& xa, float out[4]) {
    const auto* r0 = reinterpret_cast<const float*>(w0);
    const auto* r1 = reinterpret_cast<const float*>(w1);
    const auto* r2 = reinterpret_cast<const float*>(w2);
    const auto* r3 = reinterpret_cast<const float*>(w3);
    const float* x = xa.f32;
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    uint32_t k = 0;
    for (; k + 8u <= K; k += 8u) {
        const __m256 xv = _mm256_loadu_ps(x + k);
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + k), xv, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + k), xv, acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + k), xv, acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + k), xv, acc3);
    }
    float t0 = hsum256_ps(acc0), t1 = hsum256_ps(acc1);
    float t2 = hsum256_ps(acc2), t3 = hsum256_ps(acc3);
    for (; k < K; ++k) {
        const float xk = x[k];
        t0 += r0[k] * xk;
        t1 += r1[k] * xk;
        t2 += r2[k] * xk;
        t3 += r3[k] * xk;
    }
    out[0] = t0; out[1] = t1; out[2] = t2; out[3] = t3;
}

__attribute__((target("avx2,fma,f16c")))
void f16_dot4_avx2_f16c(const uint8_t* w0, const uint8_t* w1,
                        const uint8_t* w2, const uint8_t* w3,
                        uint32_t K, const QuantAct& xa, float out[4]) {
    const auto* r0 = reinterpret_cast<const uint16_t*>(w0);
    const auto* r1 = reinterpret_cast<const uint16_t*>(w1);
    const auto* r2 = reinterpret_cast<const uint16_t*>(w2);
    const auto* r3 = reinterpret_cast<const uint16_t*>(w3);
    const float* x = xa.f32;
    const float* h_lut = luts().fp16_f32;
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    uint32_t k = 0;
    for (; k + 8u <= K; k += 8u) {
        const __m256 xv = _mm256_loadu_ps(x + k);
        acc0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r0 + k))), xv, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r1 + k))), xv, acc1);
        acc2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r2 + k))), xv, acc2);
        acc3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r3 + k))), xv, acc3);
    }
    float t0 = hsum256_ps(acc0), t1 = hsum256_ps(acc1);
    float t2 = hsum256_ps(acc2), t3 = hsum256_ps(acc3);
    for (; k < K; ++k) {
        const float xk = x[k];
        t0 += h_lut[r0[k]] * xk;
        t1 += h_lut[r1[k]] * xk;
        t2 += h_lut[r2[k]] * xk;
        t3 += h_lut[r3[k]] * xk;
    }
    out[0] = t0; out[1] = t1; out[2] = t2; out[3] = t3;
}

__attribute__((target("avx2,fma")))
void f16_dot4_avx2_lut(const uint8_t* w0, const uint8_t* w1,
                       const uint8_t* w2, const uint8_t* w3,
                       uint32_t K, const QuantAct& xa, float out[4]) {
    const auto* r0 = reinterpret_cast<const uint16_t*>(w0);
    const auto* r1 = reinterpret_cast<const uint16_t*>(w1);
    const auto* r2 = reinterpret_cast<const uint16_t*>(w2);
    const auto* r3 = reinterpret_cast<const uint16_t*>(w3);
    const float* x = xa.f32;
    const float* h_lut = luts().fp16_f32;
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
#define EMBER_F16_LUT8(P)                                                                          \
    _mm256_setr_ps(h_lut[(P)[0]], h_lut[(P)[1]], h_lut[(P)[2]], h_lut[(P)[3]],                     \
                   h_lut[(P)[4]], h_lut[(P)[5]], h_lut[(P)[6]], h_lut[(P)[7]])
    uint32_t k = 0;
    for (; k + 8u <= K; k += 8u) {
        const __m256 xv = _mm256_loadu_ps(x + k);
        acc0 = _mm256_fmadd_ps(EMBER_F16_LUT8(r0 + k), xv, acc0);
        acc1 = _mm256_fmadd_ps(EMBER_F16_LUT8(r1 + k), xv, acc1);
        acc2 = _mm256_fmadd_ps(EMBER_F16_LUT8(r2 + k), xv, acc2);
        acc3 = _mm256_fmadd_ps(EMBER_F16_LUT8(r3 + k), xv, acc3);
    }
#undef EMBER_F16_LUT8
    float t0 = hsum256_ps(acc0), t1 = hsum256_ps(acc1);
    float t2 = hsum256_ps(acc2), t3 = hsum256_ps(acc3);
    for (; k < K; ++k) {
        const float xk = x[k];
        t0 += h_lut[r0[k]] * xk;
        t1 += h_lut[r1[k]] * xk;
        t2 += h_lut[r2[k]] * xk;
        t3 += h_lut[r3[k]] * xk;
    }
    out[0] = t0; out[1] = t1; out[2] = t2; out[3] = t3;
}

__attribute__((target("avx2,fma")))
void f16_dot4_avx2(const uint8_t* w0, const uint8_t* w1,
                   const uint8_t* w2, const uint8_t* w3,
                   uint32_t K, const QuantAct& xa, float out[4]) {
    static const bool s_f16c = cpu_has_f16c();
    if (s_f16c) {
        f16_dot4_avx2_f16c(w0, w1, w2, w3, K, xa, out);
    } else {
        f16_dot4_avx2_lut(w0, w1, w2, w3, K, xa, out);
    }
}

__attribute__((target("avx2,fma")))
inline __m256 bf16x8_to_f32_avx2(const uint16_t* p) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))), 16));
}

__attribute__((target("avx2,fma")))
void bf16_dot4_avx2(const uint8_t* w0, const uint8_t* w1,
                    const uint8_t* w2, const uint8_t* w3,
                    uint32_t K, const QuantAct& xa, float out[4]) {
    const auto* r0 = reinterpret_cast<const uint16_t*>(w0);
    const auto* r1 = reinterpret_cast<const uint16_t*>(w1);
    const auto* r2 = reinterpret_cast<const uint16_t*>(w2);
    const auto* r3 = reinterpret_cast<const uint16_t*>(w3);
    const float* x = xa.f32;
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    uint32_t k = 0;
    for (; k + 8u <= K; k += 8u) {
        const __m256 xv = _mm256_loadu_ps(x + k);
        acc0 = _mm256_fmadd_ps(bf16x8_to_f32_avx2(r0 + k), xv, acc0);
        acc1 = _mm256_fmadd_ps(bf16x8_to_f32_avx2(r1 + k), xv, acc1);
        acc2 = _mm256_fmadd_ps(bf16x8_to_f32_avx2(r2 + k), xv, acc2);
        acc3 = _mm256_fmadd_ps(bf16x8_to_f32_avx2(r3 + k), xv, acc3);
    }
    float t0 = hsum256_ps(acc0), t1 = hsum256_ps(acc1);
    float t2 = hsum256_ps(acc2), t3 = hsum256_ps(acc3);
    for (; k < K; ++k) {
        const float xk = x[k];
        t0 += bf16_to_fp32(r0[k]) * xk;
        t1 += bf16_to_fp32(r1[k]) * xk;
        t2 += bf16_to_fp32(r2[k]) * xk;
        t3 += bf16_to_fp32(r3[k]) * xk;
    }
    out[0] = t0; out[1] = t1; out[2] = t2; out[3] = t3;
}

__attribute__((target("avx2,fma")))
inline __m256 scale_pair16_f32_avx2(float s0, float s1) {
    return _mm256_set_m128(_mm_set1_ps(s1), _mm_set1_ps(s0));
}

__attribute__((target("avx2,fma")))
inline float hsum128_ps(__m128 v) {
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
    return _mm_cvtss_f32(v);
}

// ---------------------------------------------------------------------------
// Batched multi-token (NT = 2..4) AVX2 + FMA kernels for MTP / batch decode:
// Decode each weight block ONCE and dot against NT token activations.
// Uses 2-row x NT for low-register-pressure types (F32/F16/BF16/Q8_0/F8_E4M3 NT=2)
// and 1-row x NT for 4-bit/K-quant/IQ-quant types to stay within 16 YMM registers
// with zero spills and deferred __m256 FP32 accumulation (1 hsum per row).
// ---------------------------------------------------------------------------

template <int NT>
__attribute__((target("avx2,fma")))
void nvfp4_dot1_batch_avx2(const uint8_t* w0, uint32_t K,
                           const QuantAct* const xas[4], float out[4]) {
    const auto* r0 = reinterpret_cast<const block_nvfp4*>(w0);
    const uint32_t nb = K / 64u;
    const float* u_lut = luts().ue4m3_half;
    const __m128i lut128 = _mm_load_si128(reinterpret_cast<const __m128i*>(kNvfp4Signed));
    const __m128i lom128 = _mm_set1_epi8(0x0F);

    __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps();
    __m128 a2 = _mm_setzero_ps(), a3 = _mm_setzero_ps();

#define EMBER_NVFP4_256_BSTEP(T, ACC)                                                              \
    do {                                                                                           \
        const __m256i s01 = _mm256_add_epi32(                                                      \
            _mm256_madd_epi16(wlo0, _mm256_loadu_si256(                                            \
                reinterpret_cast<const __m256i*>(xas[(T)]->nv_xlo16.data() + xoff))),              \
            _mm256_madd_epi16(whi0, _mm256_loadu_si256(                                            \
                reinterpret_cast<const __m256i*>(xas[(T)]->nv_xhi16.data() + xoff))));             \
        const __m256i s23 = _mm256_add_epi32(                                                      \
            _mm256_madd_epi16(wlo1, _mm256_loadu_si256(                                            \
                reinterpret_cast<const __m256i*>(xas[(T)]->nv_xlo16.data() + xoff + 16u))),        \
            _mm256_madd_epi16(whi1, _mm256_loadu_si256(                                            \
                reinterpret_cast<const __m256i*>(xas[(T)]->nv_xhi16.data() + xoff + 16u))));       \
        const __m256i h1 = _mm256_hadd_epi32(s01, s23);                                            \
        const __m128i s4 = _mm_hadd_epi32(_mm256_castsi256_si128(h1),                              \
                                          _mm256_extracti128_si256(h1, 1));                        \
        const __m128 xd4 = _mm_loadu_ps(xas[(T)]->nv_d16_perm.data() + doff);                      \
        (ACC) = _mm_fmadd_ps(_mm_mul_ps(wsc4, xd4), _mm_cvtepi32_ps(s4), (ACC));                   \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const block_nvfp4& bk = r0[b];
        const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bk.qs));
        const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bk.qs + 16));
        const __m256i wlo0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut128, _mm_and_si128(q0, lom128)));
        const __m256i whi0 = _mm256_cvtepi8_epi16(
            _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q0, 4), lom128)));
        const __m256i wlo1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut128, _mm_and_si128(q1, lom128)));
        const __m256i whi1 = _mm256_cvtepi8_epi16(
            _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q1, 4), lom128)));
        const __m128 wsc4 = _mm_setr_ps(
            u_lut[bk.d[0]], u_lut[bk.d[2]], u_lut[bk.d[1]], u_lut[bk.d[3]]);
        const size_t xoff = size_t(b) * 32u;
        const size_t doff = size_t(b) * 4u;

        EMBER_NVFP4_256_BSTEP(0, a0);
        EMBER_NVFP4_256_BSTEP(1, a1);
        if constexpr (NT >= 3) { EMBER_NVFP4_256_BSTEP(2, a2); }
        if constexpr (NT >= 4) { EMBER_NVFP4_256_BSTEP(3, a3); }
    }
#undef EMBER_NVFP4_256_BSTEP

    out[0] = hsum128_ps(a0);
    out[1] = hsum128_ps(a1);
    if constexpr (NT >= 3) out[2] = hsum128_ps(a2);
    if constexpr (NT >= 4) out[3] = hsum128_ps(a3);
}

template <int NT>
__attribute__((target("avx2,fma")))
void q8_0_dot1_batch_avx2(const uint8_t* w0, uint32_t K,
                          const QuantAct* const xas[4], float out[4]) {
    const auto* r0 = reinterpret_cast<const block_q8_0*>(w0);
    const uint32_t nb = K / 32u;
    const float* h_lut = luts().fp16_f32;
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();

#define EMBER_Q8_AVX2_B1STEP(T, ACC)                                                               \
    do {                                                                                           \
        const __m256i xq = _mm256_loadu_si256(                                                     \
            reinterpret_cast<const __m256i*>(xas[(T)]->q8.data() + xoff));                         \
        const __m256i sx = _mm256_sign_epi8(xq, wq);                                               \
        const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16);               \
        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(d * xas[(T)]->d32[b]), (ACC)); \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const block_q8_0& bk = r0[b];
        const __m256i wq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.qs));
        const __m256i aw = _mm256_sign_epi8(wq, wq);
        const float d = h_lut[bk.d];
        const size_t xoff = size_t(b) * 32u;
        EMBER_Q8_AVX2_B1STEP(0, a0);
        EMBER_Q8_AVX2_B1STEP(1, a1);
        if constexpr (NT >= 3) { EMBER_Q8_AVX2_B1STEP(2, a2); }
        if constexpr (NT >= 4) { EMBER_Q8_AVX2_B1STEP(3, a3); }
    }
#undef EMBER_Q8_AVX2_B1STEP

    out[0] = hsum256_ps(a0);
    out[1] = hsum256_ps(a1);
    if constexpr (NT >= 3) out[2] = hsum256_ps(a2);
    if constexpr (NT >= 4) out[3] = hsum256_ps(a3);
}

template <int NT>
__attribute__((target("avx2,fma")))
void q8_0_dot2_batch_avx2(const uint8_t* w0, const uint8_t* w1,
                          uint32_t K, const QuantAct* const xas[4], float out[4][2]) {
    if constexpr (NT >= 4) {
        // At NT=4, 1-row x 4 uses only 11 YMM registers (zero spills vs 3 YMM spills in 2-row x 4).
        float v0[4], v1[4];
        q8_0_dot1_batch_avx2<NT>(w0, K, xas, v0);
        q8_0_dot1_batch_avx2<NT>(w1, K, xas, v1);
        for (int t = 0; t < NT; ++t) {
            out[t][0] = v0[t];
            out[t][1] = v1[t];
        }
        return;
    }

    const auto* r0 = reinterpret_cast<const block_q8_0*>(w0);
    const auto* r1 = reinterpret_cast<const block_q8_0*>(w1);
    const uint32_t nb = K / 32u;
    const float* h_lut = luts().fp16_f32;
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i z256 = _mm256_setzero_si256();

    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps();

#define EMBER_Q8_AVX2_BSTEP(WQ, AW, DF, XQ, XD, ACC)                                               \
    do {                                                                                           \
        const __m256i sx = _mm256_sign_epi8((XQ), (WQ));                                           \
        const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16((AW), sx), ones16);             \
        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps((DF) * (XD)), (ACC));      \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const size_t xoff = size_t(b) * 32u;
        const __m256i xq0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xas[0]->q8.data() + xoff));
        const float xd0 = xas[0]->d32[b];
        const __m256i xq1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xas[1]->q8.data() + xoff));
        const float xd1 = xas[1]->d32[b];
        __m256i xq2 = z256;
        float xd2 = 0.0f;
        if constexpr (NT >= 3) {
            xq2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xas[2]->q8.data() + xoff));
            xd2 = xas[2]->d32[b];
        }

        {
            const block_q8_0& bk = r0[b];
            const __m256i wq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.qs));
            const __m256i aw = _mm256_sign_epi8(wq, wq);
            const float d = h_lut[bk.d];
            EMBER_Q8_AVX2_BSTEP(wq, aw, d, xq0, xd0, a00);
            EMBER_Q8_AVX2_BSTEP(wq, aw, d, xq1, xd1, a01);
            if constexpr (NT >= 3) { EMBER_Q8_AVX2_BSTEP(wq, aw, d, xq2, xd2, a02); }
        }
        {
            const block_q8_0& bk = r1[b];
            const __m256i wq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.qs));
            const __m256i aw = _mm256_sign_epi8(wq, wq);
            const float d = h_lut[bk.d];
            EMBER_Q8_AVX2_BSTEP(wq, aw, d, xq0, xd0, a10);
            EMBER_Q8_AVX2_BSTEP(wq, aw, d, xq1, xd1, a11);
            if constexpr (NT >= 3) { EMBER_Q8_AVX2_BSTEP(wq, aw, d, xq2, xd2, a12); }
        }
    }
#undef EMBER_Q8_AVX2_BSTEP

    out[0][0] = hsum256_ps(a00); out[0][1] = hsum256_ps(a10);
    out[1][0] = hsum256_ps(a01); out[1][1] = hsum256_ps(a11);
    if constexpr (NT >= 3) { out[2][0] = hsum256_ps(a02); out[2][1] = hsum256_ps(a12); }
}

template <int NT>
__attribute__((target("avx2,fma")))
void mxfp4_dot1_batch_avx2(const uint8_t* w0, uint32_t K,
                           const QuantAct* const xas[4], float out[4]) {
    const auto* r0 = reinterpret_cast<const block_mxfp4*>(w0);
    const uint32_t nb = K / 32u;
    const float* e_lut = luts().e8m0_half;
    const __m256i lut256 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kMxfp4Plus12));
    const __m256i lom256 = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

#define EMBER_MXFP4_AVX2_BSTEP(T, ACC, BIAS)                                                       \
    do {                                                                                           \
        const __m256i xq = _mm256_loadu_si256(                                                     \
            reinterpret_cast<const __m256i*>(xas[(T)]->q8.data() + xoff));                         \
        const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(w_u8, xq), ones16);             \
        const float dxd = d * xas[(T)]->d32[b];                                                    \
        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(dxd), (ACC));              \
        (BIAS) += -12.0f * dxd * float(xas[(T)]->sum32[b]);                                        \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const block_mxfp4& bk = r0[b];
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bk.qs));
        const __m256i nibs = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), lom256);
        const __m256i w_u8 = _mm256_shuffle_epi8(lut256, nibs);
        const float d = e_lut[bk.e];
        const size_t xoff = size_t(b) * 32u;

        EMBER_MXFP4_AVX2_BSTEP(0, a0, s0);
        EMBER_MXFP4_AVX2_BSTEP(1, a1, s1);
        if constexpr (NT >= 3) { EMBER_MXFP4_AVX2_BSTEP(2, a2, s2); }
        if constexpr (NT >= 4) { EMBER_MXFP4_AVX2_BSTEP(3, a3, s3); }
    }
#undef EMBER_MXFP4_AVX2_BSTEP

    out[0] = hsum256_ps(a0) + s0;
    out[1] = hsum256_ps(a1) + s1;
    if constexpr (NT >= 3) out[2] = hsum256_ps(a2) + s2;
    if constexpr (NT >= 4) out[3] = hsum256_ps(a3) + s3;
}

template <int NT>
__attribute__((target("avx2,fma")))
void q4_k_dot1_batch_avx2(const uint8_t* w0, uint32_t K,
                          const QuantAct* const xas[4], float out[4]) {
    const auto* r0 = reinterpret_cast<const block_q4_K*>(w0);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m256i lom = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;

#define EMBER_Q4K_AVX2_BSTEP(T, ACC, MACC)                                                         \
    do {                                                                                           \
        const __m256i x0 = _mm256_loadu_si256(                                                     \
            reinterpret_cast<const __m256i*>(xas[(T)]->q8.data() + size_t(xb0) * 32u));            \
        const __m256i x1 = _mm256_loadu_si256(                                                     \
            reinterpret_cast<const __m256i*>(xas[(T)]->q8.data() + size_t(xb0 + 1u) * 32u));       \
        const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, x0), ones16);                \
        const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, x1), ones16);                \
        const float xd0 = xas[(T)]->d32[xb0], xd1 = xas[(T)]->d32[xb0 + 1u];                       \
        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(ds0 * xd0), (ACC));         \
        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(ds1 * xd1), (ACC));         \
        (MACC) += dm0 * xd0 * float(xas[(T)]->sum32[xb0]) +                                        \
                  dm1 * xd1 * float(xas[(T)]->sum32[xb0 + 1u]);                                    \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const block_q4_K& bk = r0[b];
        const float d = h_lut[bk.d];
        const float dmin = h_lut[bk.dmin];
        uint8_t sc[8], mn[8];
        q4_k_unpack_scales(bk.scales, sc, mn);
        for (uint32_t g = 0; g < 4u; ++g) {
            const uint32_t xb0 = b * 8u + g * 2u;
            const __m256i nbv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.qs + g * 32u));
            const __m256i lo = _mm256_and_si256(nbv, lom);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(nbv, 4), lom);
            const float ds0 = d * float(sc[2u * g]), ds1 = d * float(sc[2u * g + 1u]);
            const float dm0 = dmin * float(mn[2u * g]), dm1 = dmin * float(mn[2u * g + 1u]);

            EMBER_Q4K_AVX2_BSTEP(0, a0, m0);
            EMBER_Q4K_AVX2_BSTEP(1, a1, m1);
            if constexpr (NT >= 3) { EMBER_Q4K_AVX2_BSTEP(2, a2, m2); }
            if constexpr (NT >= 4) { EMBER_Q4K_AVX2_BSTEP(3, a3, m3); }
        }
    }
#undef EMBER_Q4K_AVX2_BSTEP

    out[0] = hsum256_ps(a0) - m0;
    out[1] = hsum256_ps(a1) - m1;
    if constexpr (NT >= 3) out[2] = hsum256_ps(a2) - m2;
    if constexpr (NT >= 4) out[3] = hsum256_ps(a3) - m3;
}

template <int NT>
__attribute__((target("avx2,fma")))
void q5_k_dot1_batch_avx2(const uint8_t* w0, uint32_t K,
                          const QuantAct* const xas[4], float out[4]) {
    const auto* r0 = reinterpret_cast<const block_q5_K*>(w0);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m256i lom = _mm256_set1_epi8(0x0F);
    const __m256i bit0 = _mm256_set1_epi8(1);
    const __m256i bit1 = _mm256_set1_epi8(2);
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;

#define EMBER_Q5K_AVX2_BSTEP(T, ACC, MACC)                                                         \
    do {                                                                                           \
        const __m256i x0 = _mm256_loadu_si256(                                                     \
            reinterpret_cast<const __m256i*>(xas[(T)]->q8.data() + size_t(xb0) * 32u));            \
        const __m256i x1 = _mm256_loadu_si256(                                                     \
            reinterpret_cast<const __m256i*>(xas[(T)]->q8.data() + size_t(xb0 + 1u) * 32u));       \
        const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, x0), ones16);                \
        const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, x1), ones16);                \
        const float xd0 = xas[(T)]->d32[xb0], xd1 = xas[(T)]->d32[xb0 + 1u];                       \
        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(ds0 * xd0), (ACC));         \
        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(ds1 * xd1), (ACC));         \
        (MACC) += dm0 * xd0 * float(xas[(T)]->sum32[xb0]) +                                        \
                  dm1 * xd1 * float(xas[(T)]->sum32[xb0 + 1u]);                                    \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const block_q5_K& bk = r0[b];
        const float d = h_lut[bk.d];
        const float dmin = h_lut[bk.dmin];
        uint8_t sc[8], mn[8];
        q4_k_unpack_scales(bk.scales, sc, mn);
        __m256i qh_cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.qh));
        for (uint32_t g = 0; g < 4u; ++g) {
            const uint32_t xb0 = b * 8u + g * 2u;
            const __m256i nbv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.qs + g * 32u));
            const __m256i h_lo = _mm256_slli_epi16(_mm256_and_si256(qh_cur, bit0), 4);
            const __m256i h_hi = _mm256_slli_epi16(_mm256_and_si256(qh_cur, bit1), 3);
            const __m256i lo = _mm256_or_si256(_mm256_and_si256(nbv, lom), h_lo);
            const __m256i hi = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(nbv, 4), lom), h_hi);
            qh_cur = _mm256_srli_epi16(qh_cur, 2);
            const float ds0 = d * float(sc[2u * g]), ds1 = d * float(sc[2u * g + 1u]);
            const float dm0 = dmin * float(mn[2u * g]), dm1 = dmin * float(mn[2u * g + 1u]);

            EMBER_Q5K_AVX2_BSTEP(0, a0, m0);
            EMBER_Q5K_AVX2_BSTEP(1, a1, m1);
            if constexpr (NT >= 3) { EMBER_Q5K_AVX2_BSTEP(2, a2, m2); }
            if constexpr (NT >= 4) { EMBER_Q5K_AVX2_BSTEP(3, a3, m3); }
        }
    }
#undef EMBER_Q5K_AVX2_BSTEP

    out[0] = hsum256_ps(a0) - m0;
    out[1] = hsum256_ps(a1) - m1;
    if constexpr (NT >= 3) out[2] = hsum256_ps(a2) - m2;
    if constexpr (NT >= 4) out[3] = hsum256_ps(a3) - m3;
}

template <int NT>
__attribute__((target("avx2,fma")))
void q6_k_dot1_batch_avx2(const uint8_t* w0, uint32_t K,
                          const QuantAct* const xas[4], float out[4]) {
    const auto* r0 = reinterpret_cast<const block_q6_K*>(w0);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m256i lom = _mm256_set1_epi8(0x0F);
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i m0C = _mm256_set1_epi8(0x0C);
    const __m256i m30 = _mm256_set1_epi8(0x30);
    const __m256i mC0 = _mm256_set1_epi8(static_cast<char>(0xC0u));
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();

#define EMBER_Q6K_AVX2_BTOK(QV, XBI, S_IDX, T, ACC)                                                \
    do {                                                                                           \
        const __m256i xv = _mm256_loadu_si256(                                                     \
            reinterpret_cast<const __m256i*>(xas[(T)]->q8.data() + size_t((XBI)) * 32u));          \
        const int32_t* s16 = xas[(T)]->sum16.data() + j16 + (S_IDX);                               \
        const __m256i bias = _mm256_set_m128i(                                                     \
            _mm_set1_epi32(-8 * s16[1]), _mm_set1_epi32(-8 * s16[0]));                             \
        const __m256i p32 = _mm256_add_epi32(                                                      \
            _mm256_madd_epi16(_mm256_maddubs_epi16((QV), xv), ones16), bias);                      \
        const float xd = xas[(T)]->d32[(XBI)];                                                     \
        const __m256 scv = scale_pair16_f32_avx2(                                                  \
            d * float(sc[(S_IDX)]) * xd, d * float(sc[(S_IDX) + 1]) * xd);                         \
        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), scv, (ACC));                              \
    } while (0)

#define EMBER_Q6K_AVX2_BSUB(QV, XBI, S_IDX)                                                        \
    do {                                                                                           \
        const __m256i qv_ = (QV);                                                                  \
        EMBER_Q6K_AVX2_BTOK(qv_, (XBI), (S_IDX), 0, a0);                                           \
        EMBER_Q6K_AVX2_BTOK(qv_, (XBI), (S_IDX), 1, a1);                                           \
        if constexpr (NT >= 3) { EMBER_Q6K_AVX2_BTOK(qv_, (XBI), (S_IDX), 2, a2); }                \
        if constexpr (NT >= 4) { EMBER_Q6K_AVX2_BTOK(qv_, (XBI), (S_IDX), 3, a3); }                \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const block_q6_K& bk = r0[b];
        const float d = h_lut[bk.d];
        for (uint32_t h = 0; h < 2u; ++h) {
            const uint32_t xb = b * 8u + h * 4u;
            const uint32_t j16 = b * 16u + h * 8u;
            const uint8_t* ql = bk.ql + h * 64u;
            const uint8_t* qh = bk.qh + h * 32u;
            const int8_t* sc = bk.scales + h * 8u;
            const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql));
            const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32u));
            const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));

            EMBER_Q6K_AVX2_BSUB(
                _mm256_or_si256(_mm256_and_si256(ql0, lom),
                                _mm256_slli_epi16(_mm256_and_si256(qhv, m03), 4)),
                xb + 0u, 0);
            EMBER_Q6K_AVX2_BSUB(
                _mm256_or_si256(_mm256_and_si256(ql1, lom),
                                _mm256_slli_epi16(_mm256_and_si256(qhv, m0C), 2)),
                xb + 1u, 2);
            EMBER_Q6K_AVX2_BSUB(
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), lom),
                                _mm256_and_si256(qhv, m30)),
                xb + 2u, 4);
            EMBER_Q6K_AVX2_BSUB(
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), lom),
                                _mm256_srli_epi16(_mm256_and_si256(qhv, mC0), 2)),
                xb + 3u, 6);
        }
    }
#undef EMBER_Q6K_AVX2_BSUB
#undef EMBER_Q6K_AVX2_BTOK

    out[0] = hsum256_ps(a0);
    out[1] = hsum256_ps(a1);
    if constexpr (NT >= 3) out[2] = hsum256_ps(a2);
    if constexpr (NT >= 4) out[3] = hsum256_ps(a3);
}

template <int NT>
__attribute__((target("avx2,fma")))
void iq4_nl_dot1_batch_avx2(const uint8_t* w0, uint32_t K,
                            const QuantAct* const xas[4], float out[4]) {
    const auto* r0 = reinterpret_cast<const block_iq4_nl*>(w0);
    const uint32_t nb = K / 32u;
    const float* h_lut = luts().fp16_f32;
    const __m256i lut256 = _mm256_broadcastsi128_si256(
        _mm_load_si128(reinterpret_cast<const __m128i*>(kIq4NlSigned)));
    const __m256i lom256 = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();

#define EMBER_IQ4NL_AVX2_BSTEP(T, ACC)                                                             \
    do {                                                                                           \
        const __m256i xq = _mm256_loadu_si256(                                                     \
            reinterpret_cast<const __m256i*>(xas[(T)]->q8.data() + xoff));                         \
        const __m256i sx = _mm256_sign_epi8(xq, wq);                                               \
        const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16);               \
        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(d * xas[(T)]->d32[b]), (ACC)); \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const block_iq4_nl& bk = r0[b];
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bk.qs));
        const __m256i nibs = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), lom256);
        const __m256i wq = _mm256_shuffle_epi8(lut256, nibs);
        const __m256i aw = _mm256_sign_epi8(wq, wq);
        const float d = h_lut[bk.d];
        const size_t xoff = size_t(b) * 32u;

        EMBER_IQ4NL_AVX2_BSTEP(0, a0);
        EMBER_IQ4NL_AVX2_BSTEP(1, a1);
        if constexpr (NT >= 3) { EMBER_IQ4NL_AVX2_BSTEP(2, a2); }
        if constexpr (NT >= 4) { EMBER_IQ4NL_AVX2_BSTEP(3, a3); }
    }
#undef EMBER_IQ4NL_AVX2_BSTEP

    out[0] = hsum256_ps(a0);
    out[1] = hsum256_ps(a1);
    if constexpr (NT >= 3) out[2] = hsum256_ps(a2);
    if constexpr (NT >= 4) out[3] = hsum256_ps(a3);
}

template <int NT>
__attribute__((target("avx2,fma")))
void iq4_xs_dot1_batch_avx2(const uint8_t* w0, uint32_t K,
                            const QuantAct* const xas[4], float out[4]) {
    const auto* r0 = reinterpret_cast<const block_iq4_xs*>(w0);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m256i lut256 = _mm256_broadcastsi128_si256(
        _mm_load_si128(reinterpret_cast<const __m128i*>(kIq4NlSigned)));
    const __m256i lom256 = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();

#define EMBER_IQ4XS_AVX2_BSTEP(T, ACC)                                                             \
    do {                                                                                           \
        const __m256i xq = _mm256_loadu_si256(                                                     \
            reinterpret_cast<const __m256i*>(xas[(T)]->q8.data() + xoff));                         \
        const __m256i sx = _mm256_sign_epi8(xq, wq);                                               \
        const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16);               \
        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(dl * xas[(T)]->d32[xb]), (ACC)); \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const block_iq4_xs& bk = r0[b];
        const float d = h_lut[bk.d];
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            const uint32_t xb = b * 8u + ib;
            const size_t xoff = size_t(xb) * 32u;
            const int ls = ((bk.scales_l[ib >> 1] >> (4u * (ib & 1u))) & 0x0Fu) |
                           (((bk.scales_h >> (2u * ib)) & 3u) << 4);
            const float dl = d * float(ls - 32);
            const __m128i raw = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(bk.qs + size_t(ib) * 16u));
            const __m256i nibs = _mm256_and_si256(
                _mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), lom256);
            const __m256i wq = _mm256_shuffle_epi8(lut256, nibs);
            const __m256i aw = _mm256_sign_epi8(wq, wq);

            EMBER_IQ4XS_AVX2_BSTEP(0, a0);
            EMBER_IQ4XS_AVX2_BSTEP(1, a1);
            if constexpr (NT >= 3) { EMBER_IQ4XS_AVX2_BSTEP(2, a2); }
            if constexpr (NT >= 4) { EMBER_IQ4XS_AVX2_BSTEP(3, a3); }
        }
    }
#undef EMBER_IQ4XS_AVX2_BSTEP

    out[0] = hsum256_ps(a0);
    out[1] = hsum256_ps(a1);
    if constexpr (NT >= 3) out[2] = hsum256_ps(a2);
    if constexpr (NT >= 4) out[3] = hsum256_ps(a3);
}

template <int NT>
__attribute__((target("avx2,fma")))
void q2_0_dot1_batch_avx2(const uint8_t* w0, uint32_t K,
                          const QuantAct* const xas[4], float out[4]) {
    const auto* r0 = reinterpret_cast<const block_q2_0*>(w0);
    const uint32_t nb = K / 64u;
    const float* h_lut = luts().fp16_f32;
    const __m256i m0 = _mm256_set1_epi32(0x00000003);
    const __m256i m1 = _mm256_set1_epi32(0x00000300);
    const __m256i m2 = _mm256_set1_epi32(0x00030000);
    const __m256i m3 = _mm256_set1_epi32(0x03000000);
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

#define EMBER_Q2_0_AVX2_BSTEP(T, ACC, BIAS)                                                        \
    do {                                                                                           \
        const __m256i xq = _mm256_loadu_si256(                                                     \
            reinterpret_cast<const __m256i*>(xas[(T)]->q8.data() + xoff));                         \
        const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(q32, xq), ones16);              \
        const float dxd = d * xas[(T)]->d32[xb];                                                   \
        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(dxd), (ACC));              \
        (BIAS) -= dxd * float(xas[(T)]->sum32[xb]);                                                \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const block_q2_0& bk = r0[b];
        const float d = h_lut[bk.d];
        for (uint32_t c = 0; c < 2u; ++c) {
            const uint32_t xb = b * 2u + c;
            const size_t xoff = size_t(xb) * 32u;
            const __m256i raw = _mm256_cvtepu8_epi32(
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bk.qs + c * 8u)));
            const __m256i q32 = _mm256_or_si256(
                _mm256_or_si256(_mm256_and_si256(raw, m0),
                                _mm256_and_si256(_mm256_slli_epi32(raw, 6), m1)),
                _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi32(raw, 12), m2),
                                _mm256_and_si256(_mm256_slli_epi32(raw, 18), m3)));

            EMBER_Q2_0_AVX2_BSTEP(0, a0, s0);
            EMBER_Q2_0_AVX2_BSTEP(1, a1, s1);
            if constexpr (NT >= 3) { EMBER_Q2_0_AVX2_BSTEP(2, a2, s2); }
            if constexpr (NT >= 4) { EMBER_Q2_0_AVX2_BSTEP(3, a3, s3); }
        }
    }
#undef EMBER_Q2_0_AVX2_BSTEP

    out[0] = hsum256_ps(a0) + s0;
    out[1] = hsum256_ps(a1) + s1;
    if constexpr (NT >= 3) out[2] = hsum256_ps(a2) + s2;
    if constexpr (NT >= 4) out[3] = hsum256_ps(a3) + s3;
}

template <int NT>
__attribute__((target("avx2,fma")))
void iq2_s_dot1_batch_avx2(const uint8_t* w0, uint32_t K,
                           const QuantAct* const xas[4], float out[4]) {
    const auto* r0 = reinterpret_cast<const block_iq2_s*>(w0);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();

#define EMBER_IQ2S_AVX2_BSTEP(T, ACC)                                                              \
    do {                                                                                           \
        const __m256i xq = _mm256_loadu_si256(                                                     \
            reinterpret_cast<const __m256i*>(xas[(T)]->q8.data() + xoff));                         \
        const __m256i sx = _mm256_sign_epi8(xq, sgn);                                              \
        const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(g, sx), ones16);                \
        const float xd = xas[(T)]->d32[xb];                                                        \
        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32),                                           \
                                scale_pair16_f32_avx2(db0 * xd, db1 * xd), (ACC));                 \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const block_iq2_s& bk = r0[b];
        const float d = h_lut[bk.d] * 0.25f;
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            const uint32_t xb = b * 8u + ib;
            const size_t xoff = size_t(xb) * 32u;
            const uint8_t sc = bk.scales[ib];
            const float db0 = d * (0.5f + float(sc & 0x0Fu));
            const float db1 = d * (0.5f + float(sc >> 4));
            const uint8_t* qs = bk.qs + 4u * ib;
            const uint32_t qhb = bk.qh[ib];
            uint32_t s32 = 0;
            std::memcpy(&s32, bk.qs + 32u + 4u * ib, 4);
            const __m256i g = _mm256_set_epi64x(
                int64_t(iq::k_iq2s_grid[qs[3] | ((qhb << 2) & 0x300u)]),
                int64_t(iq::k_iq2s_grid[qs[2] | ((qhb << 4) & 0x300u)]),
                int64_t(iq::k_iq2s_grid[qs[1] | ((qhb << 6) & 0x300u)]),
                int64_t(iq::k_iq2s_grid[qs[0] | ((qhb << 8) & 0x300u)]));
            const __m256i sgn = expand_32_signs_pm1(s32);

            EMBER_IQ2S_AVX2_BSTEP(0, a0);
            EMBER_IQ2S_AVX2_BSTEP(1, a1);
            if constexpr (NT >= 3) { EMBER_IQ2S_AVX2_BSTEP(2, a2); }
            if constexpr (NT >= 4) { EMBER_IQ2S_AVX2_BSTEP(3, a3); }
        }
    }
#undef EMBER_IQ2S_AVX2_BSTEP

    out[0] = hsum256_ps(a0);
    out[1] = hsum256_ps(a1);
    if constexpr (NT >= 3) out[2] = hsum256_ps(a2);
    if constexpr (NT >= 4) out[3] = hsum256_ps(a3);
}

template <int NT>
__attribute__((target("avx2,fma")))
void iq3_xxs_dot1_batch_avx2(const uint8_t* w0, uint32_t K,
                             const QuantAct* const xas[4], float out[4]) {
    const auto* r0 = reinterpret_cast<const block_iq3_xxs*>(w0);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();

#define EMBER_IQ3XXS_AVX2_BSTEP(T, ACC)                                                            \
    do {                                                                                           \
        const __m256i xq = _mm256_loadu_si256(                                                     \
            reinterpret_cast<const __m256i*>(xas[(T)]->q8.data() + xoff));                         \
        const __m256i sx = _mm256_sign_epi8(xq, sgn);                                              \
        const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(g, sx), ones16);                \
        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(db * xas[(T)]->d32[xb]), (ACC)); \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const block_iq3_xxs& bk = r0[b];
        const float d = h_lut[bk.d] * 0.5f;
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            const uint32_t xb = b * 8u + ib;
            const size_t xoff = size_t(xb) * 32u;
            uint32_t aux32 = 0;
            std::memcpy(&aux32, bk.qs + 64u + 4u * ib, 4);
            const float db = d * (0.5f + float(aux32 >> 28));
            const uint8_t* qs = bk.qs + 8u * ib;
            const __m256i g = _mm256_set_epi32(
                int(iq::k_iq3xxs_grid[qs[7]]), int(iq::k_iq3xxs_grid[qs[6]]),
                int(iq::k_iq3xxs_grid[qs[5]]), int(iq::k_iq3xxs_grid[qs[4]]),
                int(iq::k_iq3xxs_grid[qs[3]]), int(iq::k_iq3xxs_grid[qs[2]]),
                int(iq::k_iq3xxs_grid[qs[1]]), int(iq::k_iq3xxs_grid[qs[0]]));
            const __m256i sgn = expand_32_signs_pm1(iq2_signs32(aux32));

            EMBER_IQ3XXS_AVX2_BSTEP(0, a0);
            EMBER_IQ3XXS_AVX2_BSTEP(1, a1);
            if constexpr (NT >= 3) { EMBER_IQ3XXS_AVX2_BSTEP(2, a2); }
            if constexpr (NT >= 4) { EMBER_IQ3XXS_AVX2_BSTEP(3, a3); }
        }
    }
#undef EMBER_IQ3XXS_AVX2_BSTEP

    out[0] = hsum256_ps(a0);
    out[1] = hsum256_ps(a1);
    if constexpr (NT >= 3) out[2] = hsum256_ps(a2);
    if constexpr (NT >= 4) out[3] = hsum256_ps(a3);
}

template <int NT>
__attribute__((target("avx2,fma")))
void iq3_s_dot1_batch_avx2(const uint8_t* w0, uint32_t K,
                           const QuantAct* const xas[4], float out[4]) {
    const auto* r0 = reinterpret_cast<const block_iq3_s*>(w0);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();

#define EMBER_IQ3S_AVX2_BSTEP(T, ACC)                                                              \
    do {                                                                                           \
        const __m256i xq = _mm256_loadu_si256(                                                     \
            reinterpret_cast<const __m256i*>(xas[(T)]->q8.data() + xoff));                         \
        const __m256i sx = _mm256_sign_epi8(xq, sgn);                                              \
        const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(g, sx), ones16);                \
        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(db * xas[(T)]->d32[xb]), (ACC)); \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const block_iq3_s& bk = r0[b];
        const float d = h_lut[bk.d];
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            const uint32_t xb = b * 8u + ib;
            const size_t xoff = size_t(xb) * 32u;
            const uint8_t scb = bk.scales[ib >> 1];
            const uint32_t sc = (ib & 1u) ? uint32_t(scb >> 4) : uint32_t(scb & 0x0Fu);
            const float db = d * float(1u + 2u * sc);
            const uint32_t qhb = bk.qh[ib];
            uint32_t s32 = 0;
            std::memcpy(&s32, bk.signs + 4u * ib, 4);
            const uint8_t* qs = bk.qs + 8u * ib;
            const __m256i g = _mm256_set_epi32(
                int(iq::k_iq3s_grid[qs[7] | ((qhb << 1) & 256u)]),
                int(iq::k_iq3s_grid[qs[6] | ((qhb << 2) & 256u)]),
                int(iq::k_iq3s_grid[qs[5] | ((qhb << 3) & 256u)]),
                int(iq::k_iq3s_grid[qs[4] | ((qhb << 4) & 256u)]),
                int(iq::k_iq3s_grid[qs[3] | ((qhb << 5) & 256u)]),
                int(iq::k_iq3s_grid[qs[2] | ((qhb << 6) & 256u)]),
                int(iq::k_iq3s_grid[qs[1] | ((qhb << 7) & 256u)]),
                int(iq::k_iq3s_grid[qs[0] | ((qhb << 8) & 256u)]));
            const __m256i sgn = expand_32_signs_pm1(s32);

            EMBER_IQ3S_AVX2_BSTEP(0, a0);
            EMBER_IQ3S_AVX2_BSTEP(1, a1);
            if constexpr (NT >= 3) { EMBER_IQ3S_AVX2_BSTEP(2, a2); }
            if constexpr (NT >= 4) { EMBER_IQ3S_AVX2_BSTEP(3, a3); }
        }
    }
#undef EMBER_IQ3S_AVX2_BSTEP

    out[0] = hsum256_ps(a0);
    out[1] = hsum256_ps(a1);
    if constexpr (NT >= 3) out[2] = hsum256_ps(a2);
    if constexpr (NT >= 4) out[3] = hsum256_ps(a3);
}

template <int NT>
__attribute__((target("avx2,fma")))
void iq2_xxs_dot1_batch_avx2(const uint8_t* w0, uint32_t K,
                             const QuantAct* const xas[4], float out[4]) {
    const auto* r0 = reinterpret_cast<const block_iq2_xxs*>(w0);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();

#define EMBER_IQ2XXS_AVX2_BSTEP(T, ACC)                                                            \
    do {                                                                                           \
        const __m256i xq = _mm256_loadu_si256(                                                     \
            reinterpret_cast<const __m256i*>(xas[(T)]->q8.data() + xoff));                         \
        const __m256i sx = _mm256_sign_epi8(xq, sgn);                                              \
        const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(g, sx), ones16);                \
        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(db * xas[(T)]->d32[xb]), (ACC)); \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const block_iq2_xxs& bk = r0[b];
        const float d = h_lut[bk.d] * 0.25f;
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            const uint32_t xb = b * 8u + ib;
            const size_t xoff = size_t(xb) * 32u;
            uint32_t aux[2];
            std::memcpy(aux, bk.qs + 4u * ib, 8);
            const float db = d * (0.5f + float(aux[1] >> 28));
            const __m256i g = _mm256_set_epi64x(
                int64_t(iq::k_iq2xxs_grid[(aux[0] >> 24) & 0xFFu]),
                int64_t(iq::k_iq2xxs_grid[(aux[0] >> 16) & 0xFFu]),
                int64_t(iq::k_iq2xxs_grid[(aux[0] >>  8) & 0xFFu]),
                int64_t(iq::k_iq2xxs_grid[(aux[0] >>  0) & 0xFFu]));
            const __m256i sgn = expand_32_signs_pm1(iq2_signs32(aux[1]));

            EMBER_IQ2XXS_AVX2_BSTEP(0, a0);
            EMBER_IQ2XXS_AVX2_BSTEP(1, a1);
            if constexpr (NT >= 3) { EMBER_IQ2XXS_AVX2_BSTEP(2, a2); }
            if constexpr (NT >= 4) { EMBER_IQ2XXS_AVX2_BSTEP(3, a3); }
        }
    }
#undef EMBER_IQ2XXS_AVX2_BSTEP

    out[0] = hsum256_ps(a0);
    out[1] = hsum256_ps(a1);
    if constexpr (NT >= 3) out[2] = hsum256_ps(a2);
    if constexpr (NT >= 4) out[3] = hsum256_ps(a3);
}

template <int NT>
__attribute__((target("avx2,fma")))
void iq2_xs_dot1_batch_avx2(const uint8_t* w0, uint32_t K,
                            const QuantAct* const xas[4], float out[4]) {
    const auto* r0 = reinterpret_cast<const block_iq2_xs*>(w0);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();

#define EMBER_IQ2XS_AVX2_BSTEP(T, ACC)                                                             \
    do {                                                                                           \
        const __m256i xq = _mm256_loadu_si256(                                                     \
            reinterpret_cast<const __m256i*>(xas[(T)]->q8.data() + xoff));                         \
        const __m256i sx = _mm256_sign_epi8(xq, sgn);                                              \
        const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(g, sx), ones16);                \
        const float xd = xas[(T)]->d32[xb];                                                        \
        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32),                                           \
                                scale_pair16_f32_avx2(db0 * xd, db1 * xd), (ACC));                 \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const block_iq2_xs& bk = r0[b];
        const float d = h_lut[bk.d] * 0.25f;
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            const uint32_t xb = b * 8u + ib;
            const size_t xoff = size_t(xb) * 32u;
            const uint8_t sc = bk.scales[ib];
            const float db0 = d * (0.5f + float(sc & 0x0Fu));
            const float db1 = d * (0.5f + float(sc >> 4));
            const uint16_t* q = bk.qs + 4u * ib;
            const uint32_t s32 = uint32_t(iq::k_signs_iq2xs[q[0] >> 9]) |
                                 (uint32_t(iq::k_signs_iq2xs[q[1] >> 9]) << 8) |
                                 (uint32_t(iq::k_signs_iq2xs[q[2] >> 9]) << 16) |
                                 (uint32_t(iq::k_signs_iq2xs[q[3] >> 9]) << 24);
            const __m256i g = _mm256_set_epi64x(
                int64_t(iq::k_iq2xs_grid[q[3] & 511u]), int64_t(iq::k_iq2xs_grid[q[2] & 511u]),
                int64_t(iq::k_iq2xs_grid[q[1] & 511u]), int64_t(iq::k_iq2xs_grid[q[0] & 511u]));
            const __m256i sgn = expand_32_signs_pm1(s32);

            EMBER_IQ2XS_AVX2_BSTEP(0, a0);
            EMBER_IQ2XS_AVX2_BSTEP(1, a1);
            if constexpr (NT >= 3) { EMBER_IQ2XS_AVX2_BSTEP(2, a2); }
            if constexpr (NT >= 4) { EMBER_IQ2XS_AVX2_BSTEP(3, a3); }
        }
    }
#undef EMBER_IQ2XS_AVX2_BSTEP

    out[0] = hsum256_ps(a0);
    out[1] = hsum256_ps(a1);
    if constexpr (NT >= 3) out[2] = hsum256_ps(a2);
    if constexpr (NT >= 4) out[3] = hsum256_ps(a3);
}

template <int NT>
__attribute__((target("avx2,fma")))
void iq1_s_dot1_batch_avx2(const uint8_t* w0, uint32_t K,
                           const QuantAct* const xas[4], float out[4]) {
    const auto* r0 = reinterpret_cast<const block_iq1_s*>(w0);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

#define EMBER_IQ1S_AVX2_BSTEP(T, ACC, BIAS)                                                        \
    do {                                                                                           \
        const __m256i xq = _mm256_loadu_si256(                                                     \
            reinterpret_cast<const __m256i*>(xas[(T)]->q8.data() + xoff));                         \
        const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(g_u8, xq), ones16);             \
        const float xd = xas[(T)]->d32[xb];                                                        \
        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(dl * xd), (ACC));          \
        (BIAS) += dlm * xd * float(xas[(T)]->sum32[xb]);                                           \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const block_iq1_s& bk = r0[b];
        const float d = h_lut[bk.d];
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            const uint32_t xb = b * 8u + ib;
            const size_t xoff = size_t(xb) * 32u;
            const uint32_t qh = bk.qh[ib];
            const uint8_t* qs = bk.qs + 4u * ib;
            const float dl = d * float(2u * ((qh >> 12) & 7u) + 1u);
            const float dlm = dl * ((qh & 0x8000u) ? -1.125f : -0.875f);
            const __m256i g = _mm256_set_epi64x(
                int64_t(iq::k_iq1s_grid[qs[3] | ((qh >> 1) & 0x700u)]),
                int64_t(iq::k_iq1s_grid[qs[2] | ((qh << 2) & 0x700u)]),
                int64_t(iq::k_iq1s_grid[qs[1] | ((qh << 5) & 0x700u)]),
                int64_t(iq::k_iq1s_grid[qs[0] | ((qh << 8) & 0x700u)]));
            const __m256i g_u8 = _mm256_add_epi8(g, ones8);

            EMBER_IQ1S_AVX2_BSTEP(0, a0, s0);
            EMBER_IQ1S_AVX2_BSTEP(1, a1, s1);
            if constexpr (NT >= 3) { EMBER_IQ1S_AVX2_BSTEP(2, a2, s2); }
            if constexpr (NT >= 4) { EMBER_IQ1S_AVX2_BSTEP(3, a3, s3); }
        }
    }
#undef EMBER_IQ1S_AVX2_BSTEP

    out[0] = hsum256_ps(a0) + s0;
    out[1] = hsum256_ps(a1) + s1;
    if constexpr (NT >= 3) out[2] = hsum256_ps(a2) + s2;
    if constexpr (NT >= 4) out[3] = hsum256_ps(a3) + s3;
}

constexpr uint64_t kIq1Plus9  = 0x0A0A0A0A0A0A0A0Aull; // 9 + 1 = 10
constexpr uint64_t kIq1Minus9 = 0x0808080808080808ull; // 9 - 1 = 8

template <int NT>
__attribute__((target("avx2,fma")))
void iq1_m_dot1_batch_avx2(const uint8_t* w0, uint32_t K,
                           const QuantAct* const xas[4], float out[4]) {
    const auto* r0 = reinterpret_cast<const block_iq1_m*>(w0);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

#define EMBER_IQ1M_AVX2_BSTEP(T, ACC, BIAS)                                                        \
    do {                                                                                           \
        const __m256i xq = _mm256_loadu_si256(                                                     \
            reinterpret_cast<const __m256i*>(xas[(T)]->q8.data() + xoff));                         \
        const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(w_u8, xq), ones16);             \
        const float xd = xas[(T)]->d32[xb];                                                        \
        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32),                                           \
                                scale_pair16_f32_avx2(dl1 * xd, dl2 * xd), (ACC));                 \
        (BIAS) += -9.0f * xd * (dl1 * float(xas[(T)]->sum16[j16]) +                                \
                                dl2 * float(xas[(T)]->sum16[j16 + 1u]));                           \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const block_iq1_m& bk = r0[b];
        const float dsup = h_lut[iq1m_scale_bits(bk.scales)] * 0.125f;
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            const uint32_t xb = b * 8u + ib;
            const uint32_t j16 = xb * 2u;
            const size_t xoff = size_t(xb) * 32u;
            uint16_t sc = 0;
            std::memcpy(&sc, bk.scales + 2u * (ib >> 1), 2);
            const uint32_t sh = 6u * (ib & 1u);
            const float dl1 = dsup * float(2u * ((sc >> sh) & 7u) + 1u);
            const float dl2 = dsup * float(2u * ((sc >> (sh + 3u)) & 7u) + 1u);
            const uint8_t* qs = bk.qs + 4u * ib;
            const uint32_t h0 = bk.qh[2u * ib + 0u];
            const uint32_t h1 = bk.qh[2u * ib + 1u];
            const __m256i w_u8 = iq1_w8(
                iq::k_iq1s_grid[qs[0] | ((h0 << 8) & 0x700u)],
                iq::k_iq1s_grid[qs[1] | ((h0 << 4) & 0x700u)],
                iq::k_iq1s_grid[qs[2] | ((h1 << 8) & 0x700u)],
                iq::k_iq1s_grid[qs[3] | ((h1 << 4) & 0x700u)],
                (h0 & 0x08u) ? kIq1Minus9 : kIq1Plus9,
                (h0 & 0x80u) ? kIq1Minus9 : kIq1Plus9,
                (h1 & 0x08u) ? kIq1Minus9 : kIq1Plus9,
                (h1 & 0x80u) ? kIq1Minus9 : kIq1Plus9);

            EMBER_IQ1M_AVX2_BSTEP(0, a0, s0);
            EMBER_IQ1M_AVX2_BSTEP(1, a1, s1);
            if constexpr (NT >= 3) { EMBER_IQ1M_AVX2_BSTEP(2, a2, s2); }
            if constexpr (NT >= 4) { EMBER_IQ1M_AVX2_BSTEP(3, a3, s3); }
        }
    }
#undef EMBER_IQ1M_AVX2_BSTEP

    out[0] = hsum256_ps(a0) + s0;
    out[1] = hsum256_ps(a1) + s1;
    if constexpr (NT >= 3) out[2] = hsum256_ps(a2) + s2;
    if constexpr (NT >= 4) out[3] = hsum256_ps(a3) + s3;
}

template <int NT>
__attribute__((target("avx2,fma")))
void f32_dot2_batch_avx2(const uint8_t* w0, const uint8_t* w1,
                         uint32_t K, const QuantAct* const xas[4], float out[4][2]) {
    const auto* r0 = reinterpret_cast<const float*>(w0);
    const auto* r1 = reinterpret_cast<const float*>(w1);
    const float* x0 = xas[0]->f32;
    const float* x1 = xas[1]->f32;
    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();

    uint32_t k = 0;
    for (; k + 8u <= K; k += 8u) {
        const __m256 wv0 = _mm256_loadu_ps(r0 + k);
        const __m256 wv1 = _mm256_loadu_ps(r1 + k);
        const __m256 xv0 = _mm256_loadu_ps(x0 + k);
        a00 = _mm256_fmadd_ps(wv0, xv0, a00);
        a10 = _mm256_fmadd_ps(wv1, xv0, a10);
        const __m256 xv1 = _mm256_loadu_ps(x1 + k);
        a01 = _mm256_fmadd_ps(wv0, xv1, a01);
        a11 = _mm256_fmadd_ps(wv1, xv1, a11);
        if constexpr (NT >= 3) {
            const __m256 xv2 = _mm256_loadu_ps(xas[2]->f32 + k);
            a02 = _mm256_fmadd_ps(wv0, xv2, a02);
            a12 = _mm256_fmadd_ps(wv1, xv2, a12);
        }
        if constexpr (NT >= 4) {
            const __m256 xv3 = _mm256_loadu_ps(xas[3]->f32 + k);
            a03 = _mm256_fmadd_ps(wv0, xv3, a03);
            a13 = _mm256_fmadd_ps(wv1, xv3, a13);
        }
    }
    out[0][0] = hsum256_ps(a00); out[0][1] = hsum256_ps(a10);
    out[1][0] = hsum256_ps(a01); out[1][1] = hsum256_ps(a11);
    if constexpr (NT >= 3) { out[2][0] = hsum256_ps(a02); out[2][1] = hsum256_ps(a12); }
    if constexpr (NT >= 4) { out[3][0] = hsum256_ps(a03); out[3][1] = hsum256_ps(a13); }
    for (; k < K; ++k) {
        const float fw0 = r0[k], fw1 = r1[k];
        for (int t = 0; t < NT; ++t) {
            const float xk = xas[t]->f32[k];
            out[t][0] += fw0 * xk;
            out[t][1] += fw1 * xk;
        }
    }
}

template <int NT>
__attribute__((target("avx2,fma,f16c")))
void f16_dot2_batch_avx2_f16c(const uint8_t* w0, const uint8_t* w1,
                              uint32_t K, const QuantAct* const xas[4], float out[4][2]) {
    const auto* r0 = reinterpret_cast<const uint16_t*>(w0);
    const auto* r1 = reinterpret_cast<const uint16_t*>(w1);
    const float* x0 = xas[0]->f32;
    const float* x1 = xas[1]->f32;
    const float* h_lut = luts().fp16_f32;
    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();

    uint32_t k = 0;
    for (; k + 8u <= K; k += 8u) {
        const __m256 wv0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r0 + k)));
        const __m256 wv1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r1 + k)));
        const __m256 xv0 = _mm256_loadu_ps(x0 + k);
        a00 = _mm256_fmadd_ps(wv0, xv0, a00);
        a10 = _mm256_fmadd_ps(wv1, xv0, a10);
        const __m256 xv1 = _mm256_loadu_ps(x1 + k);
        a01 = _mm256_fmadd_ps(wv0, xv1, a01);
        a11 = _mm256_fmadd_ps(wv1, xv1, a11);
        if constexpr (NT >= 3) {
            const __m256 xv2 = _mm256_loadu_ps(xas[2]->f32 + k);
            a02 = _mm256_fmadd_ps(wv0, xv2, a02);
            a12 = _mm256_fmadd_ps(wv1, xv2, a12);
        }
        if constexpr (NT >= 4) {
            const __m256 xv3 = _mm256_loadu_ps(xas[3]->f32 + k);
            a03 = _mm256_fmadd_ps(wv0, xv3, a03);
            a13 = _mm256_fmadd_ps(wv1, xv3, a13);
        }
    }
    out[0][0] = hsum256_ps(a00); out[0][1] = hsum256_ps(a10);
    out[1][0] = hsum256_ps(a01); out[1][1] = hsum256_ps(a11);
    if constexpr (NT >= 3) { out[2][0] = hsum256_ps(a02); out[2][1] = hsum256_ps(a12); }
    if constexpr (NT >= 4) { out[3][0] = hsum256_ps(a03); out[3][1] = hsum256_ps(a13); }
    for (; k < K; ++k) {
        const float fw0 = h_lut[r0[k]], fw1 = h_lut[r1[k]];
        for (int t = 0; t < NT; ++t) {
            const float xk = xas[t]->f32[k];
            out[t][0] += fw0 * xk;
            out[t][1] += fw1 * xk;
        }
    }
}

template <int NT>
__attribute__((target("avx2,fma")))
void f16_dot2_batch_avx2_lut(const uint8_t* w0, const uint8_t* w1,
                             uint32_t K, const QuantAct* const xas[4], float out[4][2]) {
    const auto* r0 = reinterpret_cast<const uint16_t*>(w0);
    const auto* r1 = reinterpret_cast<const uint16_t*>(w1);
    const float* x0 = xas[0]->f32;
    const float* x1 = xas[1]->f32;
    const float* h_lut = luts().fp16_f32;
    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
#define EMBER_F16_BLUT8(P)                                                                         \
    _mm256_setr_ps(h_lut[(P)[0]], h_lut[(P)[1]], h_lut[(P)[2]], h_lut[(P)[3]],                     \
                   h_lut[(P)[4]], h_lut[(P)[5]], h_lut[(P)[6]], h_lut[(P)[7]])
    uint32_t k = 0;
    for (; k + 8u <= K; k += 8u) {
        const __m256 wv0 = EMBER_F16_BLUT8(r0 + k);
        const __m256 wv1 = EMBER_F16_BLUT8(r1 + k);
        const __m256 xv0 = _mm256_loadu_ps(x0 + k);
        a00 = _mm256_fmadd_ps(wv0, xv0, a00);
        a10 = _mm256_fmadd_ps(wv1, xv0, a10);
        const __m256 xv1 = _mm256_loadu_ps(x1 + k);
        a01 = _mm256_fmadd_ps(wv0, xv1, a01);
        a11 = _mm256_fmadd_ps(wv1, xv1, a11);
        if constexpr (NT >= 3) {
            const __m256 xv2 = _mm256_loadu_ps(xas[2]->f32 + k);
            a02 = _mm256_fmadd_ps(wv0, xv2, a02);
            a12 = _mm256_fmadd_ps(wv1, xv2, a12);
        }
        if constexpr (NT >= 4) {
            const __m256 xv3 = _mm256_loadu_ps(xas[3]->f32 + k);
            a03 = _mm256_fmadd_ps(wv0, xv3, a03);
            a13 = _mm256_fmadd_ps(wv1, xv3, a13);
        }
    }
#undef EMBER_F16_BLUT8
    out[0][0] = hsum256_ps(a00); out[0][1] = hsum256_ps(a10);
    out[1][0] = hsum256_ps(a01); out[1][1] = hsum256_ps(a11);
    if constexpr (NT >= 3) { out[2][0] = hsum256_ps(a02); out[2][1] = hsum256_ps(a12); }
    if constexpr (NT >= 4) { out[3][0] = hsum256_ps(a03); out[3][1] = hsum256_ps(a13); }
    for (; k < K; ++k) {
        const float fw0 = h_lut[r0[k]], fw1 = h_lut[r1[k]];
        for (int t = 0; t < NT; ++t) {
            const float xk = xas[t]->f32[k];
            out[t][0] += fw0 * xk;
            out[t][1] += fw1 * xk;
        }
    }
}

template <int NT>
__attribute__((target("avx2,fma")))
void f16_dot2_batch_avx2(const uint8_t* w0, const uint8_t* w1,
                         uint32_t K, const QuantAct* const xas[4], float out[4][2]) {
    static const bool s_f16c = cpu_has_f16c();
    if (s_f16c) {
        f16_dot2_batch_avx2_f16c<NT>(w0, w1, K, xas, out);
    } else {
        f16_dot2_batch_avx2_lut<NT>(w0, w1, K, xas, out);
    }
}

template <int NT>
__attribute__((target("avx2,fma")))
void bf16_dot2_batch_avx2(const uint8_t* w0, const uint8_t* w1,
                          uint32_t K, const QuantAct* const xas[4], float out[4][2]) {
    const auto* r0 = reinterpret_cast<const uint16_t*>(w0);
    const auto* r1 = reinterpret_cast<const uint16_t*>(w1);
    const float* x0 = xas[0]->f32;
    const float* x1 = xas[1]->f32;
    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();

    uint32_t k = 0;
    for (; k + 8u <= K; k += 8u) {
        const __m256 wv0 = bf16x8_to_f32_avx2(r0 + k);
        const __m256 wv1 = bf16x8_to_f32_avx2(r1 + k);
        const __m256 xv0 = _mm256_loadu_ps(x0 + k);
        a00 = _mm256_fmadd_ps(wv0, xv0, a00);
        a10 = _mm256_fmadd_ps(wv1, xv0, a10);
        const __m256 xv1 = _mm256_loadu_ps(x1 + k);
        a01 = _mm256_fmadd_ps(wv0, xv1, a01);
        a11 = _mm256_fmadd_ps(wv1, xv1, a11);
        if constexpr (NT >= 3) {
            const __m256 xv2 = _mm256_loadu_ps(xas[2]->f32 + k);
            a02 = _mm256_fmadd_ps(wv0, xv2, a02);
            a12 = _mm256_fmadd_ps(wv1, xv2, a12);
        }
        if constexpr (NT >= 4) {
            const __m256 xv3 = _mm256_loadu_ps(xas[3]->f32 + k);
            a03 = _mm256_fmadd_ps(wv0, xv3, a03);
            a13 = _mm256_fmadd_ps(wv1, xv3, a13);
        }
    }
    out[0][0] = hsum256_ps(a00); out[0][1] = hsum256_ps(a10);
    out[1][0] = hsum256_ps(a01); out[1][1] = hsum256_ps(a11);
    if constexpr (NT >= 3) { out[2][0] = hsum256_ps(a02); out[2][1] = hsum256_ps(a12); }
    if constexpr (NT >= 4) { out[3][0] = hsum256_ps(a03); out[3][1] = hsum256_ps(a13); }
    for (; k < K; ++k) {
        const float fw0 = bf16_to_fp32(r0[k]), fw1 = bf16_to_fp32(r1[k]);
        for (int t = 0; t < NT; ++t) {
            const float xk = xas[t]->f32[k];
            out[t][0] += fw0 * xk;
            out[t][1] += fw1 * xk;
        }
    }
}

// ---------------------------------------------------------------------------
// AVX-512 BW + VNNI / F32 / BF16 kernels (single-token dot4 & batched dot2)
// Uses native __mmask64 sign masks, _mm512_dpbusd_epi32 (64 MACs/insn), and
// deferred __m512 FP32 accumulation (only 1 horizontal reduction per row).
// ---------------------------------------------------------------------------

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
inline __m512 scale_pair32_f32(float s0, float s1) {
    return _mm512_mask_blend_ps(0xFF00u, _mm512_set1_ps(s0), _mm512_set1_ps(s1));
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
inline __m512 scale_quad16_f32(float s0, float s1, float s2, float s3, __m512i perm_idx) {
    const __m512 v = _mm512_castps128_ps512(_mm_setr_ps(s0, s1, s2, s3));
    return _mm512_permutexvar_ps(perm_idx, v);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
inline __m512i scale_quad16_i32(int32_t s0, int32_t s1, int32_t s2, int32_t s3, __m512i perm_idx) {
    const __m512i v = _mm512_castsi128_si512(_mm_setr_epi32(s0, s1, s2, s3));
    return _mm512_permutexvar_epi32(perm_idx, v);
}

// ---------------------------------------------------------------------------
// Q8_0 — AVX-512 BW + VNNI (64 weights/iter across 4 rows):
// Unsigned (q + 128) = (q ^ 0x80) x signed xq via vpdpbusd, with exact per-lane
// bias -16 * sum32[b] (8 lanes * -16 = -128 * sum32[b], zero cancellation/overflow).
// ---------------------------------------------------------------------------

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
void q8_0_dot4_avx512_vnni(const uint8_t* w0, const uint8_t* w1,
                           const uint8_t* w2, const uint8_t* w3,
                           uint32_t K, const QuantAct& xa, float out[4]) {
    const auto* r0 = reinterpret_cast<const block_q8_0*>(w0);
    const auto* r1 = reinterpret_cast<const block_q8_0*>(w1);
    const auto* r2 = reinterpret_cast<const block_q8_0*>(w2);
    const auto* r3 = reinterpret_cast<const block_q8_0*>(w3);
    const uint32_t nb = K / 32u;
    const float* h_lut = luts().fp16_f32;
    const __m512i sign_flip = _mm512_set1_epi8(static_cast<char>(-128));
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();

#define EMBER_Q8_512_STEP(ROW, ACC)                                                                \
    do {                                                                                           \
        const block_q8_0& b0 = (ROW)[b + 0u];                                                      \
        const block_q8_0& b1 = (ROW)[b + 1u];                                                      \
        const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0.qs));            \
        const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1.qs));            \
        const __m512i w_u8 = _mm512_xor_si512(                                                     \
            _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1), sign_flip);                     \
        const __m512i p32 = _mm512_dpbusd_epi32(bias, w_u8, xq);                                   \
        const __m512 scv = scale_pair32_f32(h_lut[b0.d] * xd0, h_lut[b1.d] * xd1);                 \
        (ACC) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p32), scv, (ACC));                              \
    } while (0)

    uint32_t b = 0;
    for (; b + 2u <= nb; b += 2u) {
        const __m512i xq = _mm512_loadu_si512(xa.q8.data() + size_t(b) * 32u);
        const float xd0 = xa.d32[b + 0u], xd1 = xa.d32[b + 1u];
        const __m512i bias = _mm512_mask_blend_epi32(
            0xFF00u,
            _mm512_set1_epi32(-16 * xa.sum32[b + 0u]),
            _mm512_set1_epi32(-16 * xa.sum32[b + 1u]));

        EMBER_Q8_512_STEP(r0, acc0);
        EMBER_Q8_512_STEP(r1, acc1);
        EMBER_Q8_512_STEP(r2, acc2);
        EMBER_Q8_512_STEP(r3, acc3);
    }
#undef EMBER_Q8_512_STEP

    out[0] = _mm512_reduce_add_ps(acc0);
    out[1] = _mm512_reduce_add_ps(acc1);
    out[2] = _mm512_reduce_add_ps(acc2);
    out[3] = _mm512_reduce_add_ps(acc3);

    if (b < nb) {
        const block_q8_0* rs[4] = {r0, r1, r2, r3};
        const __m256i xq = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(xa.q8.data() + size_t(b) * 32u));
        const __m256i sf256 = _mm256_set1_epi8(static_cast<char>(-128));
        const __m256i bias256 = _mm256_set1_epi32(-16 * xa.sum32[b]);
        const float xd = xa.d32[b];
        for (int ri = 0; ri < 4; ++ri) {
            const block_q8_0& bk = rs[ri][b];
            const __m256i w_u8 = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.qs)), sf256);
            const __m256i p32 = _mm256_dpbusd_epi32(bias256, w_u8, xq);
            out[ri] += h_lut[bk.d] * xd * float(hsum256_i32(p32));
        }
    }
}

// ---------------------------------------------------------------------------
// Q4_K — AVX-512 BW + VNNI (64 weights/iter across 4 rows sharing xq loads)
// ---------------------------------------------------------------------------

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
void q4_k_dot4_avx512(const uint8_t* w0, const uint8_t* w1,
                      const uint8_t* w2, const uint8_t* w3,
                      uint32_t K, const QuantAct& xa, float out[4]) {
    const block_q4_K* rs[4] = {
        reinterpret_cast<const block_q4_K*>(w0),
        reinterpret_cast<const block_q4_K*>(w1),
        reinterpret_cast<const block_q4_K*>(w2),
        reinterpret_cast<const block_q4_K*>(w3)
    };
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m512i lom = _mm512_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    float mc0 = 0.0f, mc1 = 0.0f, mc2 = 0.0f, mc3 = 0.0f;

    for (uint32_t b = 0; b < nb; ++b) {
        float d[4], dmin[4];
        uint8_t sc[4][8], mn[4][8];
        for (int ri = 0; ri < 4; ++ri) {
            const block_q4_K& bk = rs[ri][b];
            d[ri] = h_lut[bk.d];
            dmin[ri] = h_lut[bk.dmin];
            q4_k_unpack_scales(bk.scales, sc[ri], mn[ri]);
        }
        for (uint32_t g = 0; g < 4u; ++g) {
            const uint32_t xb0 = b * 8u + g * 2u;
            const __m512i xq = _mm512_loadu_si512(xa.q8.data() + size_t(xb0) * 32u);
            const float xd0 = xa.d32[xb0 + 0u], xd1 = xa.d32[xb0 + 1u];
            const float xms0 = xd0 * float(xa.sum32[xb0 + 0u]);
            const float xms1 = xd1 * float(xa.sum32[xb0 + 1u]);
            const uint32_t g0 = 2u * g;
            const uint32_t g1 = g0 + 1u;

#define EMBER_Q4K_512_STEP(RI, ACC, MC)                                                            \
    do {                                                                                           \
        const __m256i q = _mm256_loadu_si256(                                                      \
            reinterpret_cast<const __m256i*>(rs[RI][b].qs + g * 32u));                             \
        const __m512i nibs = _mm512_and_si512(                                                     \
            _mm512_inserti64x4(_mm512_castsi256_si512(q), _mm256_srli_epi16(q, 4), 1), lom);       \
        const __m512i p32 = _mm512_dpbusd_epi32(zero, nibs, xq);                                   \
        const __m512 scv = scale_pair32_f32(                                                       \
            d[RI] * float(sc[RI][g0]) * xd0,                                                       \
            d[RI] * float(sc[RI][g1]) * xd1);                                                      \
        (ACC) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p32), scv, (ACC));                              \
        (MC) += dmin[RI] * (float(mn[RI][g0]) * xms0 + float(mn[RI][g1]) * xms1);                  \
    } while (0)

            EMBER_Q4K_512_STEP(0, acc0, mc0);
            EMBER_Q4K_512_STEP(1, acc1, mc1);
            EMBER_Q4K_512_STEP(2, acc2, mc2);
            EMBER_Q4K_512_STEP(3, acc3, mc3);
#undef EMBER_Q4K_512_STEP
        }
    }
    out[0] = _mm512_reduce_add_ps(acc0) - mc0;
    out[1] = _mm512_reduce_add_ps(acc1) - mc1;
    out[2] = _mm512_reduce_add_ps(acc2) - mc2;
    out[3] = _mm512_reduce_add_ps(acc3) - mc3;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
void iq4_nl_dot4_avx512(const uint8_t* w0, const uint8_t* w1,
                        const uint8_t* w2, const uint8_t* w3,
                        uint32_t K, const QuantAct& xa, float out[4]) {
    const block_iq4_nl* rs[4] = {
        reinterpret_cast<const block_iq4_nl*>(w0),
        reinterpret_cast<const block_iq4_nl*>(w1),
        reinterpret_cast<const block_iq4_nl*>(w2),
        reinterpret_cast<const block_iq4_nl*>(w3)
    };
    const uint32_t nb = K / 32u;
    const float* h_lut = luts().fp16_f32;
    const __m512i lut = _mm512_load_si512(kIq4NlPlus127);
    const __m512i lom = _mm512_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    float sub_corr[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    uint32_t b = 0;
    for (; b + 2u <= nb; b += 2u) {
        const __m512i xq = _mm512_loadu_si512(xa.q8.data() + size_t(b) * 32u);
        const float xd0 = xa.d32[b + 0u], xd1 = xa.d32[b + 1u];
        const float xs0 = -127.0f * float(xa.sum32[b + 0u]) * xd0;
        const float xs1 = -127.0f * float(xa.sum32[b + 1u]) * xd1;

#define EMBER_IQ4NL_512(RI, ACC)                                                                   \
    do {                                                                                           \
        const block_iq4_nl& b0 = rs[RI][b + 0u];                                                   \
        const block_iq4_nl& b1 = rs[RI][b + 1u];                                                   \
        const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b0.qs));               \
        const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b1.qs));               \
        const __m256i lo = _mm256_set_m128i(_mm_srli_epi16(r0, 4), r0);                            \
        const __m256i hi = _mm256_set_m128i(_mm_srli_epi16(r1, 4), r1);                            \
        const __m512i nibs = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1), lom); \
        const __m512i w_u8 = _mm512_shuffle_epi8(lut, nibs);                                       \
        const __m512i p32 = _mm512_dpbusd_epi32(zero, w_u8, xq);                                   \
        const float d0 = h_lut[b0.d], d1 = h_lut[b1.d];                                            \
        (ACC) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p32), scale_pair32_f32(d0 * xd0, d1 * xd1), (ACC)); \
        sub_corr[RI] += d0 * xs0 + d1 * xs1;                                                       \
    } while (0)

        EMBER_IQ4NL_512(0, acc0);
        EMBER_IQ4NL_512(1, acc1);
        EMBER_IQ4NL_512(2, acc2);
        EMBER_IQ4NL_512(3, acc3);
#undef EMBER_IQ4NL_512
    }
    out[0] = _mm512_reduce_add_ps(acc0) + sub_corr[0];
    out[1] = _mm512_reduce_add_ps(acc1) + sub_corr[1];
    out[2] = _mm512_reduce_add_ps(acc2) + sub_corr[2];
    out[3] = _mm512_reduce_add_ps(acc3) + sub_corr[3];
    if (b < nb) {
        // Odd block tail (rare: K is always a multiple of 64 on real models)
        const __m256i xq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xa.q8.data() + size_t(b) * 32u));
        const __m256i lut256 = _mm512_castsi512_si256(lut);
        const __m256i lom256 = _mm256_set1_epi8(0x0F);
        const __m256i z256 = _mm256_setzero_si256();
        for (int ri = 0; ri < 4; ++ri) {
            const block_iq4_nl& bk = rs[ri][b];
            const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bk.qs));
            const __m256i nibs = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r0, 4), r0), lom256);
            const __m256i w_u8 = _mm256_shuffle_epi8(lut256, nibs);
            const __m256i p32 = _mm256_dpbusd_epi32(z256, w_u8, xq);
            out[ri] += h_lut[bk.d] * xa.d32[b] * float(hsum256_i32(p32) - 127 * xa.sum32[b]);
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
void iq4_xs_dot4_avx512(const uint8_t* w0, const uint8_t* w1,
                        const uint8_t* w2, const uint8_t* w3,
                        uint32_t K, const QuantAct& xa, float out[4]) {
    const auto* r0 = reinterpret_cast<const block_iq4_xs*>(w0);
    const auto* r1 = reinterpret_cast<const block_iq4_xs*>(w1);
    const auto* r2 = reinterpret_cast<const block_iq4_xs*>(w2);
    const auto* r3 = reinterpret_cast<const block_iq4_xs*>(w3);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m512i lut = _mm512_load_si512(kIq4NlPlus127);
    const __m512i lom = _mm512_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;

#define EMBER_IQ4XS_512(BK, DF, ACC, SUBC)                                                         \
    do {                                                                                           \
        const block_iq4_xs& bk = (BK);                                                             \
        const uint8_t sl = bk.scales_l[ib >> 1];                                                   \
        const int ls0 = int(sl & 0x0Fu) | int(((bk.scales_h >> (2u * ib)) & 3u) << 4);             \
        const int ls1 = int(sl >> 4)    | int(((bk.scales_h >> (2u * (ib + 1u))) & 3u) << 4);      \
        const float dl0 = (DF) * float(ls0 - 32);                                                  \
        const float dl1 = (DF) * float(ls1 - 32);                                                  \
        const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bk.qs + size_t(ib) * 16u)); \
        const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bk.qs + size_t(ib + 1u) * 16u)); \
        const __m256i lo = _mm256_set_m128i(_mm_srli_epi16(q0, 4), q0);                            \
        const __m256i hi = _mm256_set_m128i(_mm_srli_epi16(q1, 4), q1);                            \
        const __m512i nibs = _mm512_and_si512(                                                     \
            _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1), lom);                           \
        const __m512i w_u8 = _mm512_shuffle_epi8(lut, nibs);                                       \
        const __m512i p32 = _mm512_dpbusd_epi32(zero, w_u8, xq);                                   \
        (ACC) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p32),                                           \
                                scale_pair32_f32(dl0 * xd0, dl1 * xd1), (ACC));                    \
        (SUBC) += dl0 * xs0 + dl1 * xs1;                                                           \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const float d0 = h_lut[r0[b].d], d1 = h_lut[r1[b].d];
        const float d2 = h_lut[r2[b].d], d3 = h_lut[r3[b].d];
        for (uint32_t ib = 0; ib < 8u; ib += 2u) {
            const uint32_t xb = b * 8u + ib;
            const __m512i xq = _mm512_loadu_si512(xa.q8.data() + size_t(xb) * 32u);
            const float xd0 = xa.d32[xb + 0u], xd1 = xa.d32[xb + 1u];
            const float xs0 = -127.0f * float(xa.sum32[xb + 0u]) * xd0;
            const float xs1 = -127.0f * float(xa.sum32[xb + 1u]) * xd1;
            EMBER_IQ4XS_512(r0[b], d0, acc0, sc0);
            EMBER_IQ4XS_512(r1[b], d1, acc1, sc1);
            EMBER_IQ4XS_512(r2[b], d2, acc2, sc2);
            EMBER_IQ4XS_512(r3[b], d3, acc3, sc3);
        }
    }
#undef EMBER_IQ4XS_512
    out[0] = _mm512_reduce_add_ps(acc0) + sc0;
    out[1] = _mm512_reduce_add_ps(acc1) + sc1;
    out[2] = _mm512_reduce_add_ps(acc2) + sc2;
    out[3] = _mm512_reduce_add_ps(acc3) + sc3;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
void q2_0_dot4_avx512(const uint8_t* w0, const uint8_t* w1,
                      const uint8_t* w2, const uint8_t* w3,
                      uint32_t K, const QuantAct& xa, float out[4]) {
    const auto* r0 = reinterpret_cast<const block_q2_0*>(w0);
    const auto* r1 = reinterpret_cast<const block_q2_0*>(w1);
    const auto* r2 = reinterpret_cast<const block_q2_0*>(w2);
    const auto* r3 = reinterpret_cast<const block_q2_0*>(w3);
    const uint32_t nb = K / 64u;
    const float* h_lut = luts().fp16_f32;
    const __m512i m0 = _mm512_set1_epi32(0x00000003);
    const __m512i m1 = _mm512_set1_epi32(0x00000300);
    const __m512i m2 = _mm512_set1_epi32(0x00030000);
    const __m512i m3 = _mm512_set1_epi32(0x03000000);
    const __m512i zero = _mm512_setzero_si512();
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;

#define EMBER_Q2_0_512(BK, ACC, SUBC)                                                              \
    do {                                                                                           \
        const block_q2_0& bk = (BK);                                                               \
        const __m512i raw = _mm512_cvtepu8_epi32(                                                  \
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(bk.qs)));                             \
        const __m512i q64 = _mm512_or_si512(                                                       \
            _mm512_or_si512(_mm512_and_si512(raw, m0),                                             \
                            _mm512_and_si512(_mm512_slli_epi32(raw, 6), m1)),                      \
            _mm512_or_si512(_mm512_and_si512(_mm512_slli_epi32(raw, 12), m2),                      \
                            _mm512_and_si512(_mm512_slli_epi32(raw, 18), m3)));                    \
        const __m512i p32 = _mm512_dpbusd_epi32(zero, q64, xq);                                    \
        const float d = h_lut[bk.d];                                                               \
        (ACC) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p32),                                           \
                                scale_pair32_f32(d * xd0, d * xd1), (ACC));                        \
        (SUBC) += d * xs;                                                                          \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t xb = b * 2u;
        const __m512i xq = _mm512_loadu_si512(xa.q8.data() + size_t(xb) * 32u);
        const float xd0 = xa.d32[xb + 0u], xd1 = xa.d32[xb + 1u];
        const float xs = -(float(xa.sum32[xb + 0u]) * xd0 + float(xa.sum32[xb + 1u]) * xd1);
        EMBER_Q2_0_512(r0[b], acc0, sc0);
        EMBER_Q2_0_512(r1[b], acc1, sc1);
        EMBER_Q2_0_512(r2[b], acc2, sc2);
        EMBER_Q2_0_512(r3[b], acc3, sc3);
    }
#undef EMBER_Q2_0_512
    out[0] = _mm512_reduce_add_ps(acc0) + sc0;
    out[1] = _mm512_reduce_add_ps(acc1) + sc1;
    out[2] = _mm512_reduce_add_ps(acc2) + sc2;
    out[3] = _mm512_reduce_add_ps(acc3) + sc3;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
void iq2_s_dot4_avx512(const uint8_t* w0, const uint8_t* w1,
                       const uint8_t* w2, const uint8_t* w3,
                       uint32_t K, const QuantAct& xa, float out[4]) {
    const auto* r0 = reinterpret_cast<const block_iq2_s*>(w0);
    const auto* r1 = reinterpret_cast<const block_iq2_s*>(w1);
    const auto* r2 = reinterpret_cast<const block_iq2_s*>(w2);
    const auto* r3 = reinterpret_cast<const block_iq2_s*>(w3);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i qperm = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    const __m256i qh_sh = _mm256_setr_epi32(8, 6, 4, 2, 8, 6, 4, 2);
    const __m256i m300 = _mm256_set1_epi32(0x300);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();

#define EMBER_IQ2S_512(BK, DF, ACC)                                                                \
    do {                                                                                           \
        const block_iq2_s& bk = (BK);                                                              \
        const uint8_t sc0 = bk.scales[ib + 0u];                                                    \
        const uint8_t sc1 = bk.scales[ib + 1u];                                                    \
        const __m256i qs8 = _mm256_cvtepu8_epi32(                                                  \
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bk.qs + 4u * ib)));                   \
        const __m256i qhv = _mm256_set_m128i(                                                      \
            _mm_set1_epi32(int(bk.qh[ib + 1u])), _mm_set1_epi32(int(bk.qh[ib + 0u])));             \
        const __m256i idx8 = _mm256_or_si256(                                                      \
            qs8, _mm256_and_si256(_mm256_sllv_epi32(qhv, qh_sh), m300));                           \
        const __m512i g = _mm512_i32gather_epi64(idx8, iq::k_iq2s_grid, 8);                        \
        uint64_t s64 = 0;                                                                          \
        std::memcpy(&s64, bk.qs + 32u + 4u * ib, 8);                                               \
        const __m512i sx = _mm512_mask_sub_epi8(xq, __mmask64(s64), zero, xq);                     \
        const __m512i p32 = _mm512_dpbusd_epi32(zero, g, sx);                                      \
        const float d0x = (DF) * xd0;                                                              \
        const float d1x = (DF) * xd1;                                                              \
        const __m512 scv = scale_quad16_f32(                                                       \
            d0x * (0.5f + float(sc0 & 0x0Fu)),                                                     \
            d0x * (0.5f + float(sc0 >> 4)),                                                        \
            d1x * (0.5f + float(sc1 & 0x0Fu)),                                                     \
            d1x * (0.5f + float(sc1 >> 4)), qperm);                                                \
        (ACC) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p32), scv, (ACC));                              \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const float d0 = h_lut[r0[b].d] * 0.25f, d1 = h_lut[r1[b].d] * 0.25f;
        const float d2 = h_lut[r2[b].d] * 0.25f, d3 = h_lut[r3[b].d] * 0.25f;
        for (uint32_t ib = 0; ib < 8u; ib += 2u) {
            const uint32_t xb = b * 8u + ib;
            const __m512i xq = _mm512_loadu_si512(xa.q8.data() + size_t(xb) * 32u);
            const float xd0 = xa.d32[xb + 0u], xd1 = xa.d32[xb + 1u];
            EMBER_IQ2S_512(r0[b], d0, acc0);
            EMBER_IQ2S_512(r1[b], d1, acc1);
            EMBER_IQ2S_512(r2[b], d2, acc2);
            EMBER_IQ2S_512(r3[b], d3, acc3);
        }
    }
#undef EMBER_IQ2S_512
    out[0] = _mm512_reduce_add_ps(acc0);
    out[1] = _mm512_reduce_add_ps(acc1);
    out[2] = _mm512_reduce_add_ps(acc2);
    out[3] = _mm512_reduce_add_ps(acc3);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
void iq3_xxs_dot4_avx512(const uint8_t* w0, const uint8_t* w1,
                         const uint8_t* w2, const uint8_t* w3,
                         uint32_t K, const QuantAct& xa, float out[4]) {
    const auto* r0 = reinterpret_cast<const block_iq3_xxs*>(w0);
    const auto* r1 = reinterpret_cast<const block_iq3_xxs*>(w1);
    const auto* r2 = reinterpret_cast<const block_iq3_xxs*>(w2);
    const auto* r3 = reinterpret_cast<const block_iq3_xxs*>(w3);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m512i zero = _mm512_setzero_si512();
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();

#define EMBER_IQ3XXS_512(BK, DF, ACC)                                                              \
    do {                                                                                           \
        const block_iq3_xxs& bk = (BK);                                                            \
        uint32_t aux0 = 0, aux1 = 0;                                                               \
        std::memcpy(&aux0, bk.qs + 64u + 4u * ib, 4);                                              \
        std::memcpy(&aux1, bk.qs + 68u + 4u * ib, 4);                                              \
        const uint64_t s64 =                                                                       \
            (uint64_t(iq::k_signs_iq2xs[(aux0 >>  0) & 127u]) <<  0) |                             \
            (uint64_t(iq::k_signs_iq2xs[(aux0 >>  7) & 127u]) <<  8) |                             \
            (uint64_t(iq::k_signs_iq2xs[(aux0 >> 14) & 127u]) << 16) |                             \
            (uint64_t(iq::k_signs_iq2xs[(aux0 >> 21) & 127u]) << 24) |                             \
            (uint64_t(iq::k_signs_iq2xs[(aux1 >>  0) & 127u]) << 32) |                             \
            (uint64_t(iq::k_signs_iq2xs[(aux1 >>  7) & 127u]) << 40) |                             \
            (uint64_t(iq::k_signs_iq2xs[(aux1 >> 14) & 127u]) << 48) |                             \
            (uint64_t(iq::k_signs_iq2xs[(aux1 >> 21) & 127u]) << 56);                              \
        const __m512i idx = _mm512_cvtepu8_epi32(                                                  \
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(bk.qs + 8u * ib)));                   \
        const __m512i g = _mm512_i32gather_epi32(idx, iq::k_iq3xxs_grid, 4);                       \
        const __m512i sx = _mm512_mask_sub_epi8(xq, __mmask64(s64), zero, xq);                     \
        const __m512i p32 = _mm512_dpbusd_epi32(zero, g, sx);                                      \
        (ACC) = _mm512_fmadd_ps(                                                                   \
            _mm512_cvtepi32_ps(p32),                                                               \
            scale_pair32_f32((DF) * xd0 * (0.5f + float(aux0 >> 28)),                              \
                             (DF) * xd1 * (0.5f + float(aux1 >> 28))),                             \
            (ACC));                                                                                \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const float d0 = h_lut[r0[b].d] * 0.5f, d1 = h_lut[r1[b].d] * 0.5f;
        const float d2 = h_lut[r2[b].d] * 0.5f, d3 = h_lut[r3[b].d] * 0.5f;
        for (uint32_t ib = 0; ib < 8u; ib += 2u) {
            const uint32_t xb = b * 8u + ib;
            const __m512i xq = _mm512_loadu_si512(xa.q8.data() + size_t(xb) * 32u);
            const float xd0 = xa.d32[xb + 0u], xd1 = xa.d32[xb + 1u];
            EMBER_IQ3XXS_512(r0[b], d0, acc0);
            EMBER_IQ3XXS_512(r1[b], d1, acc1);
            EMBER_IQ3XXS_512(r2[b], d2, acc2);
            EMBER_IQ3XXS_512(r3[b], d3, acc3);
        }
    }
#undef EMBER_IQ3XXS_512
    out[0] = _mm512_reduce_add_ps(acc0);
    out[1] = _mm512_reduce_add_ps(acc1);
    out[2] = _mm512_reduce_add_ps(acc2);
    out[3] = _mm512_reduce_add_ps(acc3);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
void iq3_s_dot4_avx512(const uint8_t* w0, const uint8_t* w1,
                       const uint8_t* w2, const uint8_t* w3,
                       uint32_t K, const QuantAct& xa, float out[4]) {
    const auto* r0 = reinterpret_cast<const block_iq3_s*>(w0);
    const auto* r1 = reinterpret_cast<const block_iq3_s*>(w1);
    const auto* r2 = reinterpret_cast<const block_iq3_s*>(w2);
    const auto* r3 = reinterpret_cast<const block_iq3_s*>(w3);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i c256 = _mm512_set1_epi32(256);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();

#define EMBER_IQ3S_512(BK, DF, ACC)                                                                \
    do {                                                                                           \
        const block_iq3_s& bk = (BK);                                                              \
        const uint8_t scb = bk.scales[ib >> 1];                                                    \
        const float db0 = (DF) * float(1u + 2u * uint32_t(scb & 0x0Fu)) * xd0;                     \
        const float db1 = (DF) * float(1u + 2u * uint32_t(scb >> 4)) * xd1;                        \
        uint16_t qh16 = 0;                                                                         \
        std::memcpy(&qh16, bk.qh + ib, 2);                                                         \
        uint64_t s64 = 0;                                                                          \
        std::memcpy(&s64, bk.signs + 4u * ib, 8);                                                  \
        __m512i idx = _mm512_cvtepu8_epi32(                                                        \
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(bk.qs + 8u * ib)));                   \
        idx = _mm512_mask_or_epi32(idx, __mmask16(qh16), idx, c256);                               \
        const __m512i g = _mm512_i32gather_epi32(idx, iq::k_iq3s_grid, 4);                         \
        const __m512i sx = _mm512_mask_sub_epi8(xq, __mmask64(s64), zero, xq);                     \
        const __m512i p32 = _mm512_dpbusd_epi32(zero, g, sx);                                      \
        (ACC) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p32), scale_pair32_f32(db0, db1), (ACC));       \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const float d0 = h_lut[r0[b].d], d1 = h_lut[r1[b].d];
        const float d2 = h_lut[r2[b].d], d3 = h_lut[r3[b].d];
        for (uint32_t ib = 0; ib < 8u; ib += 2u) {
            const uint32_t xb = b * 8u + ib;
            const __m512i xq = _mm512_loadu_si512(xa.q8.data() + size_t(xb) * 32u);
            const float xd0 = xa.d32[xb + 0u], xd1 = xa.d32[xb + 1u];
            EMBER_IQ3S_512(r0[b], d0, acc0);
            EMBER_IQ3S_512(r1[b], d1, acc1);
            EMBER_IQ3S_512(r2[b], d2, acc2);
            EMBER_IQ3S_512(r3[b], d3, acc3);
        }
    }
#undef EMBER_IQ3S_512
    out[0] = _mm512_reduce_add_ps(acc0);
    out[1] = _mm512_reduce_add_ps(acc1);
    out[2] = _mm512_reduce_add_ps(acc2);
    out[3] = _mm512_reduce_add_ps(acc3);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
void q5_k_dot4_avx512(const uint8_t* w0, const uint8_t* w1,
                      const uint8_t* w2, const uint8_t* w3,
                      uint32_t K, const QuantAct& xa, float out[4]) {
    const block_q5_K* rs[4] = {
        reinterpret_cast<const block_q5_K*>(w0),
        reinterpret_cast<const block_q5_K*>(w1),
        reinterpret_cast<const block_q5_K*>(w2),
        reinterpret_cast<const block_q5_K*>(w3)
    };
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m512i lom = _mm512_set1_epi8(0x0F);
    const __m512i c16 = _mm512_set1_epi8(16);
    const __m512i zero = _mm512_setzero_si512();
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    float mc0 = 0.0f, mc1 = 0.0f, mc2 = 0.0f, mc3 = 0.0f;

    for (uint32_t b = 0; b < nb; ++b) {
        float d[4], dmin[4];
        uint8_t sc[4][8], mn[4][8];
        __m512i qh64[4];
        for (int ri = 0; ri < 4; ++ri) {
            const block_q5_K& bk = rs[ri][b];
            d[ri] = h_lut[bk.d];
            dmin[ri] = h_lut[bk.dmin];
            q4_k_unpack_scales(bk.scales, sc[ri], mn[ri]);
            const __m256i qh32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.qh));
            qh64[ri] = _mm512_inserti64x4(_mm512_castsi256_si512(qh32), qh32, 1);
        }
        for (uint32_t g = 0; g < 4u; ++g) {
            const uint32_t xb0 = b * 8u + g * 2u;
            const __m512i xq = _mm512_loadu_si512(xa.q8.data() + size_t(xb0) * 32u);
            const float xd0 = xa.d32[xb0 + 0u], xd1 = xa.d32[xb0 + 1u];
            const float xms0 = xd0 * float(xa.sum32[xb0 + 0u]);
            const float xms1 = xd1 * float(xa.sum32[xb0 + 1u]);
            const uint32_t g0 = 2u * g;
            const uint32_t g1 = g0 + 1u;
            const __m512i qh_mask = _mm512_mask_blend_epi32(
                0xFF00u,
                _mm512_set1_epi8(static_cast<char>(1u << (2u * g))),
                _mm512_set1_epi8(static_cast<char>(2u << (2u * g))));

#define EMBER_Q5K_512_STEP(RI, ACC, MC)                                                            \
    do {                                                                                           \
        const __m256i q = _mm256_loadu_si256(                                                      \
            reinterpret_cast<const __m256i*>(rs[RI][b].qs + g * 32u));                             \
        const __m512i nibs = _mm512_and_si512(                                                     \
            _mm512_inserti64x4(_mm512_castsi256_si512(q), _mm256_srli_epi16(q, 4), 1), lom);       \
        const __mmask64 hbit = _mm512_test_epi8_mask(qh64[RI], qh_mask);                           \
        const __m512i q5 = _mm512_mask_add_epi8(nibs, hbit, nibs, c16);                            \
        const __m512i p32 = _mm512_dpbusd_epi32(zero, q5, xq);                                     \
        const __m512 scv = scale_pair32_f32(                                                       \
            d[RI] * float(sc[RI][g0]) * xd0,                                                       \
            d[RI] * float(sc[RI][g1]) * xd1);                                                      \
        (ACC) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p32), scv, (ACC));                              \
        (MC) += dmin[RI] * (float(mn[RI][g0]) * xms0 + float(mn[RI][g1]) * xms1);                  \
    } while (0)

            EMBER_Q5K_512_STEP(0, acc0, mc0);
            EMBER_Q5K_512_STEP(1, acc1, mc1);
            EMBER_Q5K_512_STEP(2, acc2, mc2);
            EMBER_Q5K_512_STEP(3, acc3, mc3);
#undef EMBER_Q5K_512_STEP
        }
    }
    out[0] = _mm512_reduce_add_ps(acc0) - mc0;
    out[1] = _mm512_reduce_add_ps(acc1) - mc1;
    out[2] = _mm512_reduce_add_ps(acc2) - mc2;
    out[3] = _mm512_reduce_add_ps(acc3) - mc3;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
void q6_k_dot4_avx512(const uint8_t* w0, const uint8_t* w1,
                      const uint8_t* w2, const uint8_t* w3,
                      uint32_t K, const QuantAct& xa, float out[4]) {
    const auto* r0 = reinterpret_cast<const block_q6_K*>(w0);
    const auto* r1 = reinterpret_cast<const block_q6_K*>(w1);
    const auto* r2 = reinterpret_cast<const block_q6_K*>(w2);
    const auto* r3 = reinterpret_cast<const block_q6_K*>(w3);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m512i lom = _mm512_set1_epi8(0x0F);
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i m0C = _mm256_set1_epi8(0x0C);
    const __m256i m30 = _mm256_set1_epi8(0x30);
    const __m256i mC0 = _mm256_set1_epi8(static_cast<char>(0xC0u));
    const __m512i qperm = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();

#define EMBER_Q6K_512_STEP(BK, DF, ACC)                                                            \
    do {                                                                                           \
        const block_q6_K& bk = (BK);                                                               \
        const __m512i ql64 = _mm512_loadu_si512(bk.ql + h * 64u);                                  \
        const __m256i qh256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.qh + h * 32u)); \
        const int8_t* sc = bk.scales + h * 8u;                                                     \
        const __m512i lo_nibs = _mm512_and_si512(ql64, lom);                                       \
        const __m512i hi_nibs = _mm512_and_si512(_mm512_srli_epi16(ql64, 4), lom);                 \
        const __m512i qh_a = _mm512_inserti64x4(                                                   \
            _mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(qh256, m03), 4)),            \
            _mm256_slli_epi16(_mm256_and_si256(qh256, m0C), 2), 1);                                \
        const __m512i qh_b = _mm512_inserti64x4(                                                   \
            _mm512_castsi256_si512(_mm256_and_si256(qh256, m30)),                                  \
            _mm256_srli_epi16(_mm256_and_si256(qh256, mC0), 2), 1);                                \
        const __m512i p32_a = _mm512_dpbusd_epi32(bias_a, _mm512_or_si512(lo_nibs, qh_a), xq_a);   \
        const __m512i p32_b = _mm512_dpbusd_epi32(bias_b, _mm512_or_si512(hi_nibs, qh_b), xq_b);   \
        const __m512 scv_a = scale_quad16_f32(                                                     \
            (DF) * float(sc[0]) * xd0, (DF) * float(sc[1]) * xd0,                                  \
            (DF) * float(sc[2]) * xd1, (DF) * float(sc[3]) * xd1, qperm);                          \
        const __m512 scv_b = scale_quad16_f32(                                                     \
            (DF) * float(sc[4]) * xd2, (DF) * float(sc[5]) * xd2,                                  \
            (DF) * float(sc[6]) * xd3, (DF) * float(sc[7]) * xd3, qperm);                          \
        (ACC) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p32_a), scv_a, (ACC));                          \
        (ACC) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p32_b), scv_b, (ACC));                          \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const float d0 = h_lut[r0[b].d], d1 = h_lut[r1[b].d];
        const float d2 = h_lut[r2[b].d], d3 = h_lut[r3[b].d];
        for (uint32_t h = 0; h < 2u; ++h) {
            const uint32_t xb = b * 8u + h * 4u;
            const uint32_t j16 = b * 16u + h * 8u;
            const __m512i xq_a = _mm512_loadu_si512(xa.q8.data() + size_t(xb + 0u) * 32u);
            const __m512i xq_b = _mm512_loadu_si512(xa.q8.data() + size_t(xb + 2u) * 32u);
            const float xd0 = xa.d32[xb + 0u], xd1 = xa.d32[xb + 1u];
            const float xd2 = xa.d32[xb + 2u], xd3 = xa.d32[xb + 3u];
            const int32_t* s16 = xa.sum16.data() + j16;
            const __m512i bias_a = scale_quad16_i32(
                -8 * s16[0], -8 * s16[1], -8 * s16[2], -8 * s16[3], qperm);
            const __m512i bias_b = scale_quad16_i32(
                -8 * s16[4], -8 * s16[5], -8 * s16[6], -8 * s16[7], qperm);
            EMBER_Q6K_512_STEP(r0[b], d0, acc0);
            EMBER_Q6K_512_STEP(r1[b], d1, acc1);
            EMBER_Q6K_512_STEP(r2[b], d2, acc2);
            EMBER_Q6K_512_STEP(r3[b], d3, acc3);
        }
    }
#undef EMBER_Q6K_512_STEP
    out[0] = _mm512_reduce_add_ps(acc0);
    out[1] = _mm512_reduce_add_ps(acc1);
    out[2] = _mm512_reduce_add_ps(acc2);
    out[3] = _mm512_reduce_add_ps(acc3);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
void mxfp4_dot4_avx512_vnni(const uint8_t* w0, const uint8_t* w1,
                            const uint8_t* w2, const uint8_t* w3,
                            uint32_t K, const QuantAct& xa, float out[4]) {
    const block_mxfp4* rs[4] = {
        reinterpret_cast<const block_mxfp4*>(w0),
        reinterpret_cast<const block_mxfp4*>(w1),
        reinterpret_cast<const block_mxfp4*>(w2),
        reinterpret_cast<const block_mxfp4*>(w3)
    };
    const uint32_t nb = K / 32u;
    const float* e_lut = luts().e8m0_half;
    const __m512i lut = _mm512_load_si512(kMxfp4Plus12);
    const __m512i lom = _mm512_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    float sub_corr[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    uint32_t b = 0;
    for (; b + 2u <= nb; b += 2u) {
        const __m512i xq = _mm512_loadu_si512(xa.q8.data() + size_t(b) * 32u);
        const float xd0 = xa.d32[b + 0u], xd1 = xa.d32[b + 1u];
        const float xs0 = -12.0f * float(xa.sum32[b + 0u]) * xd0;
        const float xs1 = -12.0f * float(xa.sum32[b + 1u]) * xd1;

#define EMBER_MXFP4_512(RI, ACC)                                                                   \
    do {                                                                                           \
        const block_mxfp4& b0 = rs[RI][b + 0u];                                                    \
        const block_mxfp4& b1 = rs[RI][b + 1u];                                                    \
        const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b0.qs));               \
        const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b1.qs));               \
        const __m256i lo = _mm256_set_m128i(_mm_srli_epi16(q0, 4), q0);                            \
        const __m256i hi = _mm256_set_m128i(_mm_srli_epi16(q1, 4), q1);                            \
        const __m512i nibs = _mm512_and_si512(                                                     \
            _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1), lom);                           \
        const __m512i w_u8 = _mm512_shuffle_epi8(lut, nibs);                                       \
        const __m512i p32 = _mm512_dpbusd_epi32(zero, w_u8, xq);                                   \
        const float d0 = e_lut[b0.e], d1 = e_lut[b1.e];                                            \
        (ACC) = _mm512_fmadd_ps(                                                                   \
            _mm512_cvtepi32_ps(p32), scale_pair32_f32(d0 * xd0, d1 * xd1), (ACC));                 \
        sub_corr[RI] += d0 * xs0 + d1 * xs1;                                                       \
    } while (0)

        EMBER_MXFP4_512(0, acc0);
        EMBER_MXFP4_512(1, acc1);
        EMBER_MXFP4_512(2, acc2);
        EMBER_MXFP4_512(3, acc3);
#undef EMBER_MXFP4_512
    }
    out[0] = _mm512_reduce_add_ps(acc0) + sub_corr[0];
    out[1] = _mm512_reduce_add_ps(acc1) + sub_corr[1];
    out[2] = _mm512_reduce_add_ps(acc2) + sub_corr[2];
    out[3] = _mm512_reduce_add_ps(acc3) + sub_corr[3];

    if (b < nb) {
        const __m256i xq = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(xa.q8.data() + size_t(b) * 32u));
        const __m256i lut256 = _mm512_castsi512_si256(lut);
        const __m256i lom256 = _mm256_set1_epi8(0x0F);
        const __m256i z256 = _mm256_setzero_si256();
        for (int ri = 0; ri < 4; ++ri) {
            const block_mxfp4& bk = rs[ri][b];
            const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bk.qs));
            const __m256i nibs = _mm256_and_si256(
                _mm256_set_m128i(_mm_srli_epi16(q0, 4), q0), lom256);
            const __m256i w_u8 = _mm256_shuffle_epi8(lut256, nibs);
            const __m256i p32 = _mm256_dpbusd_epi32(z256, w_u8, xq);
            out[ri] += e_lut[bk.e] * xa.d32[b] * float(hsum256_i32(p32) - 12 * xa.sum32[b]);
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
void iq2_xxs_dot4_avx512(const uint8_t* w0, const uint8_t* w1,
                         const uint8_t* w2, const uint8_t* w3,
                         uint32_t K, const QuantAct& xa, float out[4]) {
    const auto* r0 = reinterpret_cast<const block_iq2_xxs*>(w0);
    const auto* r1 = reinterpret_cast<const block_iq2_xxs*>(w1);
    const auto* r2 = reinterpret_cast<const block_iq2_xxs*>(w2);
    const auto* r3 = reinterpret_cast<const block_iq2_xxs*>(w3);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m512i zero = _mm512_setzero_si512();
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();

#define EMBER_IQ2XXS_512(BK, DF, ACC)                                                              \
    do {                                                                                           \
        const block_iq2_xxs& bk = (BK);                                                            \
        uint32_t aux0[2], aux1[2];                                                                 \
        std::memcpy(aux0, bk.qs + 4u * ib, 8);                                                     \
        std::memcpy(aux1, bk.qs + 4u * (ib + 1u), 8);                                              \
        const uint64_t gidx = uint64_t(aux0[0]) | (uint64_t(aux1[0]) << 32);                       \
        const __m256i idx8 = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<int64_t>(gidx)));  \
        const __m512i g = _mm512_i32gather_epi64(idx8, iq::k_iq2xxs_grid, 8);                      \
        const uint64_t s64 = uint64_t(iq2_signs32(aux0[1])) |                                      \
                             (uint64_t(iq2_signs32(aux1[1])) << 32);                               \
        const __m512i sx = _mm512_mask_sub_epi8(xq, __mmask64(s64), zero, xq);                     \
        const __m512i p32 = _mm512_dpbusd_epi32(zero, g, sx);                                      \
        (ACC) = _mm512_fmadd_ps(                                                                   \
            _mm512_cvtepi32_ps(p32),                                                               \
            scale_pair32_f32((DF) * (0.5f + float(aux0[1] >> 28)) * xd0,                           \
                             (DF) * (0.5f + float(aux1[1] >> 28)) * xd1),                          \
            (ACC));                                                                                \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const float d0 = h_lut[r0[b].d] * 0.25f, d1 = h_lut[r1[b].d] * 0.25f;
        const float d2 = h_lut[r2[b].d] * 0.25f, d3 = h_lut[r3[b].d] * 0.25f;
        for (uint32_t ib = 0; ib < 8u; ib += 2u) {
            const uint32_t xb = b * 8u + ib;
            const __m512i xq = _mm512_loadu_si512(xa.q8.data() + size_t(xb) * 32u);
            const float xd0 = xa.d32[xb + 0u], xd1 = xa.d32[xb + 1u];
            EMBER_IQ2XXS_512(r0[b], d0, acc0);
            EMBER_IQ2XXS_512(r1[b], d1, acc1);
            EMBER_IQ2XXS_512(r2[b], d2, acc2);
            EMBER_IQ2XXS_512(r3[b], d3, acc3);
        }
    }
#undef EMBER_IQ2XXS_512
    out[0] = _mm512_reduce_add_ps(acc0);
    out[1] = _mm512_reduce_add_ps(acc1);
    out[2] = _mm512_reduce_add_ps(acc2);
    out[3] = _mm512_reduce_add_ps(acc3);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
void iq2_xs_dot4_avx512(const uint8_t* w0, const uint8_t* w1,
                        const uint8_t* w2, const uint8_t* w3,
                        uint32_t K, const QuantAct& xa, float out[4]) {
    const auto* r0 = reinterpret_cast<const block_iq2_xs*>(w0);
    const auto* r1 = reinterpret_cast<const block_iq2_xs*>(w1);
    const auto* r2 = reinterpret_cast<const block_iq2_xs*>(w2);
    const auto* r3 = reinterpret_cast<const block_iq2_xs*>(w3);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i qperm = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    const __m256i m511 = _mm256_set1_epi32(511);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();

#define EMBER_IQ2XS_512(BK, DF, ACC)                                                               \
    do {                                                                                           \
        const block_iq2_xs& bk = (BK);                                                             \
        const uint8_t sc0 = bk.scales[ib + 0u];                                                    \
        const uint8_t sc1 = bk.scales[ib + 1u];                                                    \
        const uint16_t* q = bk.qs + 4u * ib;                                                       \
        const __m256i idx8 = _mm256_and_si256(                                                     \
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q))), m511);    \
        const __m512i g = _mm512_i32gather_epi64(idx8, iq::k_iq2xs_grid, 8);                       \
        const uint64_t s64 =                                                                       \
            (uint64_t(iq::k_signs_iq2xs[q[0] >> 9]) <<  0) |                                       \
            (uint64_t(iq::k_signs_iq2xs[q[1] >> 9]) <<  8) |                                       \
            (uint64_t(iq::k_signs_iq2xs[q[2] >> 9]) << 16) |                                       \
            (uint64_t(iq::k_signs_iq2xs[q[3] >> 9]) << 24) |                                       \
            (uint64_t(iq::k_signs_iq2xs[q[4] >> 9]) << 32) |                                       \
            (uint64_t(iq::k_signs_iq2xs[q[5] >> 9]) << 40) |                                       \
            (uint64_t(iq::k_signs_iq2xs[q[6] >> 9]) << 48) |                                       \
            (uint64_t(iq::k_signs_iq2xs[q[7] >> 9]) << 56);                                        \
        const __m512i sx = _mm512_mask_sub_epi8(xq, __mmask64(s64), zero, xq);                     \
        const __m512i p32 = _mm512_dpbusd_epi32(zero, g, sx);                                      \
        const float d0x = (DF) * xd0;                                                              \
        const float d1x = (DF) * xd1;                                                              \
        const __m512 scv = scale_quad16_f32(                                                       \
            d0x * (0.5f + float(sc0 & 0x0Fu)), d0x * (0.5f + float(sc0 >> 4)),                     \
            d1x * (0.5f + float(sc1 & 0x0Fu)), d1x * (0.5f + float(sc1 >> 4)), qperm);             \
        (ACC) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p32), scv, (ACC));                              \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const float d0 = h_lut[r0[b].d] * 0.25f, d1 = h_lut[r1[b].d] * 0.25f;
        const float d2 = h_lut[r2[b].d] * 0.25f, d3 = h_lut[r3[b].d] * 0.25f;
        for (uint32_t ib = 0; ib < 8u; ib += 2u) {
            const uint32_t xb = b * 8u + ib;
            const __m512i xq = _mm512_loadu_si512(xa.q8.data() + size_t(xb) * 32u);
            const float xd0 = xa.d32[xb + 0u], xd1 = xa.d32[xb + 1u];
            EMBER_IQ2XS_512(r0[b], d0, acc0);
            EMBER_IQ2XS_512(r1[b], d1, acc1);
            EMBER_IQ2XS_512(r2[b], d2, acc2);
            EMBER_IQ2XS_512(r3[b], d3, acc3);
        }
    }
#undef EMBER_IQ2XS_512
    out[0] = _mm512_reduce_add_ps(acc0);
    out[1] = _mm512_reduce_add_ps(acc1);
    out[2] = _mm512_reduce_add_ps(acc2);
    out[3] = _mm512_reduce_add_ps(acc3);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
void iq1_s_dot4_avx512(const uint8_t* w0, const uint8_t* w1,
                       const uint8_t* w2, const uint8_t* w3,
                       uint32_t K, const QuantAct& xa, float out[4]) {
    const auto* r0 = reinterpret_cast<const block_iq1_s*>(w0);
    const auto* r1 = reinterpret_cast<const block_iq1_s*>(w1);
    const auto* r2 = reinterpret_cast<const block_iq1_s*>(w2);
    const auto* r3 = reinterpret_cast<const block_iq1_s*>(w3);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ones8 = _mm512_set1_epi8(1);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;

#define EMBER_IQ1S_512(BK, DF, ACC, SUBC)                                                          \
    do {                                                                                           \
        const block_iq1_s& bk = (BK);                                                              \
        const uint32_t qh0 = bk.qh[ib + 0u];                                                       \
        const uint32_t qh1 = bk.qh[ib + 1u];                                                       \
        const uint8_t* qs = bk.qs + 4u * ib;                                                       \
        const __m256i idx8 = _mm256_setr_epi32(                                                    \
            int(qs[0] | ((qh0 << 8) & 0x700u)), int(qs[1] | ((qh0 << 5) & 0x700u)),                \
            int(qs[2] | ((qh0 << 2) & 0x700u)), int(qs[3] | ((qh0 >> 1) & 0x700u)),                \
            int(qs[4] | ((qh1 << 8) & 0x700u)), int(qs[5] | ((qh1 << 5) & 0x700u)),                \
            int(qs[6] | ((qh1 << 2) & 0x700u)), int(qs[7] | ((qh1 >> 1) & 0x700u)));               \
        const __m512i g_u8 = _mm512_add_epi8(                                                      \
            _mm512_i32gather_epi64(idx8, iq::k_iq1s_grid, 8), ones8);                              \
        const __m512i p32 = _mm512_dpbusd_epi32(zero, g_u8, xq);                                   \
        const float dl0 = (DF) * float(2u * ((qh0 >> 12) & 7u) + 1u);                              \
        const float dl1 = (DF) * float(2u * ((qh1 >> 12) & 7u) + 1u);                              \
        const float dm0 = (qh0 & 0x8000u) ? -1.125f : -0.875f;                                     \
        const float dm1 = (qh1 & 0x8000u) ? -1.125f : -0.875f;                                     \
        (ACC) = _mm512_fmadd_ps(                                                                   \
            _mm512_cvtepi32_ps(p32), scale_pair32_f32(dl0 * xd0, dl1 * xd1), (ACC));               \
        (SUBC) += dl0 * dm0 * xms0 + dl1 * dm1 * xms1;                                             \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const float d0 = h_lut[r0[b].d], d1 = h_lut[r1[b].d];
        const float d2 = h_lut[r2[b].d], d3 = h_lut[r3[b].d];
        for (uint32_t ib = 0; ib < 8u; ib += 2u) {
            const uint32_t xb = b * 8u + ib;
            const __m512i xq = _mm512_loadu_si512(xa.q8.data() + size_t(xb) * 32u);
            const float xd0 = xa.d32[xb + 0u], xd1 = xa.d32[xb + 1u];
            const float xms0 = xd0 * float(xa.sum32[xb + 0u]);
            const float xms1 = xd1 * float(xa.sum32[xb + 1u]);
            EMBER_IQ1S_512(r0[b], d0, acc0, sc0);
            EMBER_IQ1S_512(r1[b], d1, acc1, sc1);
            EMBER_IQ1S_512(r2[b], d2, acc2, sc2);
            EMBER_IQ1S_512(r3[b], d3, acc3, sc3);
        }
    }
#undef EMBER_IQ1S_512
    out[0] = _mm512_reduce_add_ps(acc0) + sc0;
    out[1] = _mm512_reduce_add_ps(acc1) + sc1;
    out[2] = _mm512_reduce_add_ps(acc2) + sc2;
    out[3] = _mm512_reduce_add_ps(acc3) + sc3;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
void iq1_m_dot4_avx512(const uint8_t* w0, const uint8_t* w1,
                       const uint8_t* w2, const uint8_t* w3,
                       uint32_t K, const QuantAct& xa, float out[4]) {
    const auto* r0 = reinterpret_cast<const block_iq1_m*>(w0);
    const auto* r1 = reinterpret_cast<const block_iq1_m*>(w1);
    const auto* r2 = reinterpret_cast<const block_iq1_m*>(w2);
    const auto* r3 = reinterpret_cast<const block_iq1_m*>(w3);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i c08_8 = _mm512_set1_epi8(8);
    const __m512i c10_8 = _mm512_set1_epi8(10);
    const __m512i qperm = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;

#define EMBER_IQ1M_512(BK, DF, ACC, SUBC)                                                          \
    do {                                                                                           \
        const block_iq1_m& bk = (BK);                                                              \
        uint16_t scw = 0;                                                                          \
        std::memcpy(&scw, bk.scales + 2u * (ib >> 1), 2);                                          \
        const float dl0 = (DF) * float(2u * ((scw >> 0) & 7u) + 1u);                               \
        const float dl1 = (DF) * float(2u * ((scw >> 3) & 7u) + 1u);                               \
        const float dl2 = (DF) * float(2u * ((scw >> 6) & 7u) + 1u);                               \
        const float dl3 = (DF) * float(2u * ((scw >> 9) & 7u) + 1u);                               \
        const uint8_t* qs = bk.qs + 4u * ib;                                                       \
        const uint32_t h0 = bk.qh[2u * ib + 0u];                                                   \
        const uint32_t h1 = bk.qh[2u * ib + 1u];                                                   \
        const uint32_t h2 = bk.qh[2u * ib + 2u];                                                   \
        const uint32_t h3 = bk.qh[2u * ib + 3u];                                                   \
        const __m256i idx8 = _mm256_setr_epi32(                                                    \
            int(qs[0] | ((h0 << 8) & 0x700u)), int(qs[1] | ((h0 << 4) & 0x700u)),                  \
            int(qs[2] | ((h1 << 8) & 0x700u)), int(qs[3] | ((h1 << 4) & 0x700u)),                  \
            int(qs[4] | ((h2 << 8) & 0x700u)), int(qs[5] | ((h2 << 4) & 0x700u)),                  \
            int(qs[6] | ((h3 << 8) & 0x700u)), int(qs[7] | ((h3 << 4) & 0x700u)));                 \
        const __m512i g = _mm512_i32gather_epi64(idx8, iq::k_iq1s_grid, 8);                        \
        const __m512i g2 = _mm512_add_epi8(g, g);                                                  \
        const __m512i g4 = _mm512_add_epi8(g2, g2);                                                \
        const __m512i g8 = _mm512_add_epi8(g4, g4);                                                \
        const uint32_t m8 =                                                                        \
            ((h0 >> 3) & 1u)        | (((h0 >> 7) & 1u) << 1) |                                    \
            (((h1 >> 3) & 1u) << 2) | (((h1 >> 7) & 1u) << 3) |                                    \
            (((h2 >> 3) & 1u) << 4) | (((h2 >> 7) & 1u) << 5) |                                    \
            (((h3 >> 3) & 1u) << 6) | (((h3 >> 7) & 1u) << 7);                                     \
        const __m512i w_u8 = _mm512_add_epi8(                                                      \
            g8, _mm512_mask_blend_epi64(static_cast<__mmask8>(m8), c10_8, c08_8));                 \
        const __m512i p32 = _mm512_dpbusd_epi32(zero, w_u8, xq);                                   \
        const __m512 scv = scale_quad16_f32(                                                       \
            dl0 * xd0, dl1 * xd0, dl2 * xd1, dl3 * xd1, qperm);                                    \
        (ACC) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p32), scv, (ACC));                              \
        (SUBC) += -9.0f * (dl0 * xms0 + dl1 * xms1 + dl2 * xms2 + dl3 * xms3);                     \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const float d0 = h_lut[iq1m_scale_bits(r0[b].scales)] * 0.125f;
        const float d1 = h_lut[iq1m_scale_bits(r1[b].scales)] * 0.125f;
        const float d2 = h_lut[iq1m_scale_bits(r2[b].scales)] * 0.125f;
        const float d3 = h_lut[iq1m_scale_bits(r3[b].scales)] * 0.125f;
        for (uint32_t ib = 0; ib < 8u; ib += 2u) {
            const uint32_t xb = b * 8u + ib;
            const uint32_t j16 = xb * 2u;
            const __m512i xq = _mm512_loadu_si512(xa.q8.data() + size_t(xb) * 32u);
            const float xd0 = xa.d32[xb + 0u], xd1 = xa.d32[xb + 1u];
            const float xms0 = xd0 * float(xa.sum16[j16 + 0u]);
            const float xms1 = xd0 * float(xa.sum16[j16 + 1u]);
            const float xms2 = xd1 * float(xa.sum16[j16 + 2u]);
            const float xms3 = xd1 * float(xa.sum16[j16 + 3u]);
            EMBER_IQ1M_512(r0[b], d0, acc0, sc0);
            EMBER_IQ1M_512(r1[b], d1, acc1, sc1);
            EMBER_IQ1M_512(r2[b], d2, acc2, sc2);
            EMBER_IQ1M_512(r3[b], d3, acc3, sc3);
        }
    }
#undef EMBER_IQ1M_512
    out[0] = _mm512_reduce_add_ps(acc0) + sc0;
    out[1] = _mm512_reduce_add_ps(acc1) + sc1;
    out[2] = _mm512_reduce_add_ps(acc2) + sc2;
    out[3] = _mm512_reduce_add_ps(acc3) + sc3;
}

__attribute__((target("avx512f,fma")))
void f32_dot4_avx512(const uint8_t* w0, const uint8_t* w1,
                     const uint8_t* w2, const uint8_t* w3,
                     uint32_t K, const QuantAct& xa, float out[4]) {
    const auto* r0 = reinterpret_cast<const float*>(w0);
    const auto* r1 = reinterpret_cast<const float*>(w1);
    const auto* r2 = reinterpret_cast<const float*>(w2);
    const auto* r3 = reinterpret_cast<const float*>(w3);
    const float* x = xa.f32;
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    uint32_t k = 0;
    for (; k + 16u <= K; k += 16u) {
        const __m512 xv = _mm512_loadu_ps(x + k);
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + k), xv, acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + k), xv, acc1);
        acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + k), xv, acc2);
        acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(r3 + k), xv, acc3);
    }
    float t0 = hsum512_ps(acc0), t1 = hsum512_ps(acc1);
    float t2 = hsum512_ps(acc2), t3 = hsum512_ps(acc3);
    for (; k < K; ++k) {
        const float xk = x[k];
        t0 += r0[k] * xk;
        t1 += r1[k] * xk;
        t2 += r2[k] * xk;
        t3 += r3[k] * xk;
    }
    out[0] = t0; out[1] = t1; out[2] = t2; out[3] = t3;
}

__attribute__((target("avx512f,fma")))
void f16_dot4_avx512(const uint8_t* w0, const uint8_t* w1,
                     const uint8_t* w2, const uint8_t* w3,
                     uint32_t K, const QuantAct& xa, float out[4]) {
    const auto* r0 = reinterpret_cast<const uint16_t*>(w0);
    const auto* r1 = reinterpret_cast<const uint16_t*>(w1);
    const auto* r2 = reinterpret_cast<const uint16_t*>(w2);
    const auto* r3 = reinterpret_cast<const uint16_t*>(w3);
    const float* x = xa.f32;
    const float* h_lut = luts().fp16_f32;
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    uint32_t k = 0;
    for (; k + 16u <= K; k += 16u) {
        const __m512 xv = _mm512_loadu_ps(x + k);
        acc0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + k))), xv, acc0);
        acc1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + k))), xv, acc1);
        acc2 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(r2 + k))), xv, acc2);
        acc3 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(r3 + k))), xv, acc3);
    }
    float t0 = hsum512_ps(acc0), t1 = hsum512_ps(acc1);
    float t2 = hsum512_ps(acc2), t3 = hsum512_ps(acc3);
    for (; k < K; ++k) {
        const float xk = x[k];
        t0 += h_lut[r0[k]] * xk;
        t1 += h_lut[r1[k]] * xk;
        t2 += h_lut[r2[k]] * xk;
        t3 += h_lut[r3[k]] * xk;
    }
    out[0] = t0; out[1] = t1; out[2] = t2; out[3] = t3;
}

__attribute__((target("avx512f,fma")))
inline __m512 bf16x16_to_f32_avx512(const uint16_t* p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(
        _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))), 16));
}

__attribute__((target("avx512f,fma")))
void bf16_dot4_avx512(const uint8_t* w0, const uint8_t* w1,
                      const uint8_t* w2, const uint8_t* w3,
                      uint32_t K, const QuantAct& xa, float out[4]) {
    const auto* r0 = reinterpret_cast<const uint16_t*>(w0);
    const auto* r1 = reinterpret_cast<const uint16_t*>(w1);
    const auto* r2 = reinterpret_cast<const uint16_t*>(w2);
    const auto* r3 = reinterpret_cast<const uint16_t*>(w3);
    const float* x = xa.f32;
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    uint32_t k = 0;
    for (; k + 16u <= K; k += 16u) {
        const __m512 xv = _mm512_loadu_ps(x + k);
        acc0 = _mm512_fmadd_ps(bf16x16_to_f32_avx512(r0 + k), xv, acc0);
        acc1 = _mm512_fmadd_ps(bf16x16_to_f32_avx512(r1 + k), xv, acc1);
        acc2 = _mm512_fmadd_ps(bf16x16_to_f32_avx512(r2 + k), xv, acc2);
        acc3 = _mm512_fmadd_ps(bf16x16_to_f32_avx512(r3 + k), xv, acc3);
    }
    float t0 = hsum512_ps(acc0), t1 = hsum512_ps(acc1);
    float t2 = hsum512_ps(acc2), t3 = hsum512_ps(acc3);
    for (; k < K; ++k) {
        const float xk = x[k];
        t0 += bf16_to_fp32(r0[k]) * xk;
        t1 += bf16_to_fp32(r1[k]) * xk;
        t2 += bf16_to_fp32(r2[k]) * xk;
        t3 += bf16_to_fp32(r3[k]) * xk;
    }
    out[0] = t0; out[1] = t1; out[2] = t2; out[3] = t3;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
void bf16_dot4_avx512_bf16(const uint8_t* w0, const uint8_t* w1,
                           const uint8_t* w2, const uint8_t* w3,
                           uint32_t K, const QuantAct& xa, float out[4]) {
    const auto* r0 = reinterpret_cast<const uint16_t*>(w0);
    const auto* r1 = reinterpret_cast<const uint16_t*>(w1);
    const auto* r2 = reinterpret_cast<const uint16_t*>(w2);
    const auto* r3 = reinterpret_cast<const uint16_t*>(w3);
    const uint16_t* xb = xa.bf16.data();
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    uint32_t k = 0;
    for (; k + 32u <= K; k += 32u) {
        const __m512bh xv = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb + k));
        acc0 = _mm512_dpbf16_ps(acc0, reinterpret_cast<__m512bh>(_mm512_loadu_si512(r0 + k)), xv);
        acc1 = _mm512_dpbf16_ps(acc1, reinterpret_cast<__m512bh>(_mm512_loadu_si512(r1 + k)), xv);
        acc2 = _mm512_dpbf16_ps(acc2, reinterpret_cast<__m512bh>(_mm512_loadu_si512(r2 + k)), xv);
        acc3 = _mm512_dpbf16_ps(acc3, reinterpret_cast<__m512bh>(_mm512_loadu_si512(r3 + k)), xv);
    }
    float t0 = hsum512_ps(acc0), t1 = hsum512_ps(acc1);
    float t2 = hsum512_ps(acc2), t3 = hsum512_ps(acc3);
    for (; k < K; ++k) {
        const float xk = xa.f32[k];
        t0 += bf16_to_fp32(r0[k]) * xk;
        t1 += bf16_to_fp32(r1[k]) * xk;
        t2 += bf16_to_fp32(r2[k]) * xk;
        t3 += bf16_to_fp32(r3[k]) * xk;
    }
    out[0] = t0; out[1] = t1; out[2] = t2; out[3] = t3;
}

// ---------------------------------------------------------------------------
// Batched multi-token (NT = 2..4) AVX-512 2-row kernels for MTP / batch decode:
// Dequantize & gather each weight block ONCE and dot against NT token activations
// in ZMM registers (cuts DRAM traffic & IQ gather cost by up to NTx on shared experts).
// ---------------------------------------------------------------------------

template <int NT>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
void nvfp4_dot2_batch_avx512(const uint8_t* w0, const uint8_t* w1,
                             uint32_t K, const QuantAct* const xas[4], float out[4][2]) {
    const auto* r0 = reinterpret_cast<const block_nvfp4*>(w0);
    const auto* r1 = reinterpret_cast<const block_nvfp4*>(w1);
    const uint32_t nb = K / 64u;
    const float* u_lut = luts().ue4m3_half;
    const __m256i lut256 = _mm256_broadcastsi128_si256(
        _mm_load_si128(reinterpret_cast<const __m128i*>(kNvfp4Signed)));
    const __m256i lom256 = _mm256_set1_epi8(0x0F);

    __m128 a00 = _mm_setzero_ps(), a01 = _mm_setzero_ps(), a02 = _mm_setzero_ps(), a03 = _mm_setzero_ps();
    __m128 a10 = _mm_setzero_ps(), a11 = _mm_setzero_ps(), a12 = _mm_setzero_ps(), a13 = _mm_setzero_ps();

#define EMBER_NVFP4_BSTEP(WLO, WHI, WSC, XLO, XHI, XD, ACC)                                        \
    do {                                                                                           \
        __m512i sum16 = _mm512_add_epi32(_mm512_madd_epi16((WLO), (XLO)),                          \
                                         _mm512_madd_epi16((WHI), (XHI)));                         \
        __m256i h1 = _mm256_hadd_epi32(_mm512_castsi512_si256(sum16),                              \
                                       _mm512_extracti64x4_epi64(sum16, 1));                       \
        __m128i s4 = _mm_hadd_epi32(_mm256_castsi256_si128(h1),                                    \
                                    _mm256_extracti128_si256(h1, 1));                              \
        (ACC) = _mm_fmadd_ps(_mm_mul_ps((WSC), (XD)), _mm_cvtepi32_ps(s4), (ACC));                 \
    } while (0)

#define EMBER_NVFP4_BROW(BK, A0, A1, A2, A3)                                                       \
    do {                                                                                           \
        const block_nvfp4& bk = (BK);                                                              \
        __m256i qs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.qs));                  \
        __m512i wlo16 = _mm512_cvtepi8_epi16(                                                      \
            _mm256_shuffle_epi8(lut256, _mm256_and_si256(qs, lom256)));                            \
        __m512i whi16 = _mm512_cvtepi8_epi16(                                                      \
            _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(qs, 4), lom256)));      \
        __m128 wsc4 = _mm_setr_ps(u_lut[bk.d[0]], u_lut[bk.d[2]], u_lut[bk.d[1]], u_lut[bk.d[3]]); \
        EMBER_NVFP4_BSTEP(wlo16, whi16, wsc4, xlo0, xhi0, xd0, (A0));                              \
        EMBER_NVFP4_BSTEP(wlo16, whi16, wsc4, xlo1, xhi1, xd1, (A1));                              \
        if constexpr (NT >= 3) { EMBER_NVFP4_BSTEP(wlo16, whi16, wsc4, xlo2, xhi2, xd2, (A2)); }   \
        if constexpr (NT >= 4) { EMBER_NVFP4_BSTEP(wlo16, whi16, wsc4, xlo3, xhi3, xd3, (A3)); }   \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const size_t xoff = size_t(b) * 32u;
        const size_t doff = size_t(b) * 4u;
        const __m512i xlo0 = _mm512_loadu_si512(xas[0]->nv_xlo16.data() + xoff);
        const __m512i xhi0 = _mm512_loadu_si512(xas[0]->nv_xhi16.data() + xoff);
        const __m128  xd0  = _mm_loadu_ps(xas[0]->nv_d16_perm.data() + doff);
        const __m512i xlo1 = _mm512_loadu_si512(xas[1]->nv_xlo16.data() + xoff);
        const __m512i xhi1 = _mm512_loadu_si512(xas[1]->nv_xhi16.data() + xoff);
        const __m128  xd1  = _mm_loadu_ps(xas[1]->nv_d16_perm.data() + doff);
        __m512i xlo2 = _mm512_setzero_si512(), xhi2 = _mm512_setzero_si512();
        __m128  xd2  = _mm_setzero_ps();
        __m512i xlo3 = _mm512_setzero_si512(), xhi3 = _mm512_setzero_si512();
        __m128  xd3  = _mm_setzero_ps();
        if constexpr (NT >= 3) {
            xlo2 = _mm512_loadu_si512(xas[2]->nv_xlo16.data() + xoff);
            xhi2 = _mm512_loadu_si512(xas[2]->nv_xhi16.data() + xoff);
            xd2  = _mm_loadu_ps(xas[2]->nv_d16_perm.data() + doff);
        }
        if constexpr (NT >= 4) {
            xlo3 = _mm512_loadu_si512(xas[3]->nv_xlo16.data() + xoff);
            xhi3 = _mm512_loadu_si512(xas[3]->nv_xhi16.data() + xoff);
            xd3  = _mm_loadu_ps(xas[3]->nv_d16_perm.data() + doff);
        }
        EMBER_NVFP4_BROW(r0[b], a00, a01, a02, a03);
        EMBER_NVFP4_BROW(r1[b], a10, a11, a12, a13);
    }
#undef EMBER_NVFP4_BROW
#undef EMBER_NVFP4_BSTEP

    auto hsum128 = [](__m128 v) -> float {
        v = _mm_add_ps(v, _mm_movehl_ps(v, v));
        v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
        return _mm_cvtss_f32(v);
    };
    out[0][0] = hsum128(a00); out[0][1] = hsum128(a10);
    out[1][0] = hsum128(a01); out[1][1] = hsum128(a11);
    if constexpr (NT >= 3) { out[2][0] = hsum128(a02); out[2][1] = hsum128(a12); }
    if constexpr (NT >= 4) { out[3][0] = hsum128(a03); out[3][1] = hsum128(a13); }
}

template <int NT>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
void q8_0_dot2_batch_avx512(const uint8_t* w0, const uint8_t* w1,
                            uint32_t K, const QuantAct* const xas[4], float out[4][2]) {
    const auto* r0 = reinterpret_cast<const block_q8_0*>(w0);
    const auto* r1 = reinterpret_cast<const block_q8_0*>(w1);
    const uint32_t nb = K / 32u;
    const float* h_lut = luts().fp16_f32;
    const __m512i sign_flip = _mm512_set1_epi8(static_cast<char>(-128));
    const __m512i zero = _mm512_setzero_si512();
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();

#define EMBER_Q8_BROW(B0, B1, A0, A1, A2, A3)                                                      \
    do {                                                                                           \
        const block_q8_0& b0 = (B0);                                                               \
        const block_q8_0& b1 = (B1);                                                               \
        const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0.qs));            \
        const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1.qs));            \
        const __m512i w_u8 = _mm512_xor_si512(                                                     \
            _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1), sign_flip);                     \
        const float d0 = h_lut[b0.d], d1 = h_lut[b1.d];                                            \
        (A0) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bias0, w_u8, xq0)),          \
                               scale_pair32_f32(d0 * xd00, d1 * xd01), (A0));                      \
        (A1) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bias1, w_u8, xq1)),          \
                               scale_pair32_f32(d0 * xd10, d1 * xd11), (A1));                      \
        if constexpr (NT >= 3) {                                                                   \
            (A2) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bias2, w_u8, xq2)),      \
                                   scale_pair32_f32(d0 * xd20, d1 * xd21), (A2));                  \
        }                                                                                          \
        if constexpr (NT >= 4) {                                                                   \
            (A3) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bias3, w_u8, xq3)),      \
                                   scale_pair32_f32(d0 * xd30, d1 * xd31), (A3));                  \
        }                                                                                          \
    } while (0)

    uint32_t b = 0;
    for (; b + 2u <= nb; b += 2u) {
        const __m512i xq0 = _mm512_loadu_si512(xas[0]->q8.data() + size_t(b) * 32u);
        const float xd00 = xas[0]->d32[b], xd01 = xas[0]->d32[b + 1u];
        const __m512i bias0 = _mm512_mask_blend_epi32(
            0xFF00u,
            _mm512_set1_epi32(-16 * xas[0]->sum32[b]),
            _mm512_set1_epi32(-16 * xas[0]->sum32[b + 1u]));

        const __m512i xq1 = _mm512_loadu_si512(xas[1]->q8.data() + size_t(b) * 32u);
        const float xd10 = xas[1]->d32[b], xd11 = xas[1]->d32[b + 1u];
        const __m512i bias1 = _mm512_mask_blend_epi32(
            0xFF00u,
            _mm512_set1_epi32(-16 * xas[1]->sum32[b]),
            _mm512_set1_epi32(-16 * xas[1]->sum32[b + 1u]));

        __m512i xq2 = zero, xq3 = zero;
        __m512i bias2 = zero, bias3 = zero;
        float xd20 = 0.0f, xd21 = 0.0f, xd30 = 0.0f, xd31 = 0.0f;
        if constexpr (NT >= 3) {
            xq2 = _mm512_loadu_si512(xas[2]->q8.data() + size_t(b) * 32u);
            xd20 = xas[2]->d32[b]; xd21 = xas[2]->d32[b + 1u];
            bias2 = _mm512_mask_blend_epi32(
                0xFF00u,
                _mm512_set1_epi32(-16 * xas[2]->sum32[b]),
                _mm512_set1_epi32(-16 * xas[2]->sum32[b + 1u]));
        }
        if constexpr (NT >= 4) {
            xq3 = _mm512_loadu_si512(xas[3]->q8.data() + size_t(b) * 32u);
            xd30 = xas[3]->d32[b]; xd31 = xas[3]->d32[b + 1u];
            bias3 = _mm512_mask_blend_epi32(
                0xFF00u,
                _mm512_set1_epi32(-16 * xas[3]->sum32[b]),
                _mm512_set1_epi32(-16 * xas[3]->sum32[b + 1u]));
        }
        EMBER_Q8_BROW(r0[b], r0[b + 1u], a00, a01, a02, a03);
        EMBER_Q8_BROW(r1[b], r1[b + 1u], a10, a11, a12, a13);
    }
#undef EMBER_Q8_BROW

    out[0][0] = _mm512_reduce_add_ps(a00); out[0][1] = _mm512_reduce_add_ps(a10);
    out[1][0] = _mm512_reduce_add_ps(a01); out[1][1] = _mm512_reduce_add_ps(a11);
    if constexpr (NT >= 3) { out[2][0] = _mm512_reduce_add_ps(a02); out[2][1] = _mm512_reduce_add_ps(a12); }
    if constexpr (NT >= 4) { out[3][0] = _mm512_reduce_add_ps(a03); out[3][1] = _mm512_reduce_add_ps(a13); }

    if (b < nb) {
        const __m256i sf256 = _mm256_set1_epi8(static_cast<char>(-128));
        const block_q8_0* rs[2] = {r0, r1};
        for (int ri = 0; ri < 2; ++ri) {
            const block_q8_0& bk = rs[ri][b];
            const __m256i w_u8 = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.qs)), sf256);
            const float d = h_lut[bk.d];
            for (int t = 0; t < NT; ++t) {
                const __m256i xq = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(xas[t]->q8.data() + size_t(b) * 32u));
                const __m256i bias256 = _mm256_set1_epi32(-16 * xas[t]->sum32[b]);
                const __m256i p32 = _mm256_dpbusd_epi32(bias256, w_u8, xq);
                out[t][ri] += d * xas[t]->d32[b] * float(hsum256_i32(p32));
            }
        }
    }
}

template <int NT>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
void q4_k_dot2_batch_avx512(const uint8_t* w0, const uint8_t* w1,
                            uint32_t K, const QuantAct* const xas[4], float out[4][2]) {
    const auto* r0 = reinterpret_cast<const block_q4_K*>(w0);
    const auto* r1 = reinterpret_cast<const block_q4_K*>(w1);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m512i lom = _mm512_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
    float m00 = 0.0f, m01 = 0.0f, m02 = 0.0f, m03 = 0.0f;
    float m10 = 0.0f, m11 = 0.0f, m12 = 0.0f, m13 = 0.0f;

#define EMBER_Q4K_BROW(BK, DF, DMINF, SC, MN, A0, A1, A2, A3, M0, M1, M2, M3)                      \
    do {                                                                                           \
        const __m256i q = _mm256_loadu_si256(                                                      \
            reinterpret_cast<const __m256i*>((BK).qs + g * 32u));                                  \
        const __m512i nibs = _mm512_and_si512(                                                     \
            _mm512_inserti64x4(_mm512_castsi256_si512(q), _mm256_srli_epi16(q, 4), 1), lom);       \
        const float ds0 = (DF) * float((SC)[g0]);                                                  \
        const float ds1 = (DF) * float((SC)[g1]);                                                  \
        const float dm0 = (DMINF) * float((MN)[g0]);                                               \
        const float dm1 = (DMINF) * float((MN)[g1]);                                               \
        (A0) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, nibs, xq0)),           \
                               scale_pair32_f32(ds0 * xd00, ds1 * xd01), (A0));                    \
        (M0) += dm0 * xms00 + dm1 * xms01;                                                         \
        (A1) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, nibs, xq1)),           \
                               scale_pair32_f32(ds0 * xd10, ds1 * xd11), (A1));                    \
        (M1) += dm0 * xms10 + dm1 * xms11;                                                         \
        if constexpr (NT >= 3) {                                                                   \
            (A2) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, nibs, xq2)),       \
                                   scale_pair32_f32(ds0 * xd20, ds1 * xd21), (A2));                \
            (M2) += dm0 * xms20 + dm1 * xms21;                                                     \
        }                                                                                          \
        if constexpr (NT >= 4) {                                                                   \
            (A3) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, nibs, xq3)),       \
                                   scale_pair32_f32(ds0 * xd30, ds1 * xd31), (A3));                \
            (M3) += dm0 * xms30 + dm1 * xms31;                                                     \
        }                                                                                          \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const float d0 = h_lut[r0[b].d], dmin0 = h_lut[r0[b].dmin];
        const float d1 = h_lut[r1[b].d], dmin1 = h_lut[r1[b].dmin];
        uint8_t sc0[8], mn0[8], sc1[8], mn1[8];
        q4_k_unpack_scales(r0[b].scales, sc0, mn0);
        q4_k_unpack_scales(r1[b].scales, sc1, mn1);

        for (uint32_t g = 0; g < 4u; ++g) {
            const uint32_t xb0 = b * 8u + g * 2u;
            const uint32_t g0 = 2u * g;
            const uint32_t g1 = g0 + 1u;

            const __m512i xq0 = _mm512_loadu_si512(xas[0]->q8.data() + size_t(xb0) * 32u);
            const float xd00 = xas[0]->d32[xb0], xd01 = xas[0]->d32[xb0 + 1u];
            const float xms00 = xd00 * float(xas[0]->sum32[xb0]);
            const float xms01 = xd01 * float(xas[0]->sum32[xb0 + 1u]);

            const __m512i xq1 = _mm512_loadu_si512(xas[1]->q8.data() + size_t(xb0) * 32u);
            const float xd10 = xas[1]->d32[xb0], xd11 = xas[1]->d32[xb0 + 1u];
            const float xms10 = xd10 * float(xas[1]->sum32[xb0]);
            const float xms11 = xd11 * float(xas[1]->sum32[xb0 + 1u]);

            __m512i xq2 = zero, xq3 = zero;
            float xd20 = 0.0f, xd21 = 0.0f, xms20 = 0.0f, xms21 = 0.0f;
            float xd30 = 0.0f, xd31 = 0.0f, xms30 = 0.0f, xms31 = 0.0f;
            if constexpr (NT >= 3) {
                xq2 = _mm512_loadu_si512(xas[2]->q8.data() + size_t(xb0) * 32u);
                xd20 = xas[2]->d32[xb0]; xd21 = xas[2]->d32[xb0 + 1u];
                xms20 = xd20 * float(xas[2]->sum32[xb0]);
                xms21 = xd21 * float(xas[2]->sum32[xb0 + 1u]);
            }
            if constexpr (NT >= 4) {
                xq3 = _mm512_loadu_si512(xas[3]->q8.data() + size_t(xb0) * 32u);
                xd30 = xas[3]->d32[xb0]; xd31 = xas[3]->d32[xb0 + 1u];
                xms30 = xd30 * float(xas[3]->sum32[xb0]);
                xms31 = xd31 * float(xas[3]->sum32[xb0 + 1u]);
            }
            EMBER_Q4K_BROW(r0[b], d0, dmin0, sc0, mn0, a00, a01, a02, a03, m00, m01, m02, m03);
            EMBER_Q4K_BROW(r1[b], d1, dmin1, sc1, mn1, a10, a11, a12, a13, m10, m11, m12, m13);
        }
    }
#undef EMBER_Q4K_BROW

    out[0][0] = _mm512_reduce_add_ps(a00) - m00; out[0][1] = _mm512_reduce_add_ps(a10) - m10;
    out[1][0] = _mm512_reduce_add_ps(a01) - m01; out[1][1] = _mm512_reduce_add_ps(a11) - m11;
    if constexpr (NT >= 3) { out[2][0] = _mm512_reduce_add_ps(a02) - m02; out[2][1] = _mm512_reduce_add_ps(a12) - m12; }
    if constexpr (NT >= 4) { out[3][0] = _mm512_reduce_add_ps(a03) - m03; out[3][1] = _mm512_reduce_add_ps(a13) - m13; }
}

template <int NT>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
void iq4_nl_dot2_batch_avx512(const uint8_t* w0, const uint8_t* w1,
                              uint32_t K, const QuantAct* const xas[4], float out[4][2]) {
    const auto* r0 = reinterpret_cast<const block_iq4_nl*>(w0);
    const auto* r1 = reinterpret_cast<const block_iq4_nl*>(w1);
    const uint32_t nb = K / 32u;
    const float* h_lut = luts().fp16_f32;
    const __m512i lut = _mm512_load_si512(kIq4NlPlus127);
    const __m512i lom = _mm512_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
    float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
    float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;

#define EMBER_IQ4NL_BROW(B0, B1, A0, A1, A2, A3, S0, S1, S2, S3)                                   \
    do {                                                                                           \
        const block_iq4_nl& b0 = (B0);                                                             \
        const block_iq4_nl& b1 = (B1);                                                             \
        const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b0.qs));               \
        const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b1.qs));               \
        const __m256i lo = _mm256_set_m128i(_mm_srli_epi16(q0, 4), q0);                            \
        const __m256i hi = _mm256_set_m128i(_mm_srli_epi16(q1, 4), q1);                            \
        const __m512i nibs = _mm512_and_si512(                                                     \
            _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1), lom);                           \
        const __m512i w_u8 = _mm512_shuffle_epi8(lut, nibs);                                       \
        const float d0 = h_lut[b0.d], d1 = h_lut[b1.d];                                            \
        (A0) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w_u8, xq0)),           \
                               scale_pair32_f32(d0 * xd00, d1 * xd01), (A0));                      \
        (S0) += d0 * xs00 + d1 * xs01;                                                             \
        (A1) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w_u8, xq1)),           \
                               scale_pair32_f32(d0 * xd10, d1 * xd11), (A1));                      \
        (S1) += d0 * xs10 + d1 * xs11;                                                             \
        if constexpr (NT >= 3) {                                                                   \
            (A2) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w_u8, xq2)),       \
                                   scale_pair32_f32(d0 * xd20, d1 * xd21), (A2));                  \
            (S2) += d0 * xs20 + d1 * xs21;                                                         \
        }                                                                                          \
        if constexpr (NT >= 4) {                                                                   \
            (A3) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w_u8, xq3)),       \
                                   scale_pair32_f32(d0 * xd30, d1 * xd31), (A3));                  \
            (S3) += d0 * xs30 + d1 * xs31;                                                         \
        }                                                                                          \
    } while (0)

    uint32_t b = 0;
    for (; b + 2u <= nb; b += 2u) {
        const __m512i xq0 = _mm512_loadu_si512(xas[0]->q8.data() + size_t(b) * 32u);
        const float xd00 = xas[0]->d32[b], xd01 = xas[0]->d32[b + 1u];
        const float xs00 = -127.0f * float(xas[0]->sum32[b]) * xd00;
        const float xs01 = -127.0f * float(xas[0]->sum32[b + 1u]) * xd01;

        const __m512i xq1 = _mm512_loadu_si512(xas[1]->q8.data() + size_t(b) * 32u);
        const float xd10 = xas[1]->d32[b], xd11 = xas[1]->d32[b + 1u];
        const float xs10 = -127.0f * float(xas[1]->sum32[b]) * xd10;
        const float xs11 = -127.0f * float(xas[1]->sum32[b + 1u]) * xd11;

        __m512i xq2 = zero, xq3 = zero;
        float xd20 = 0.0f, xd21 = 0.0f, xs20 = 0.0f, xs21 = 0.0f;
        float xd30 = 0.0f, xd31 = 0.0f, xs30 = 0.0f, xs31 = 0.0f;
        if constexpr (NT >= 3) {
            xq2  = _mm512_loadu_si512(xas[2]->q8.data() + size_t(b) * 32u);
            xd20 = xas[2]->d32[b]; xd21 = xas[2]->d32[b + 1u];
            xs20 = -127.0f * float(xas[2]->sum32[b]) * xd20;
            xs21 = -127.0f * float(xas[2]->sum32[b + 1u]) * xd21;
        }
        if constexpr (NT >= 4) {
            xq3  = _mm512_loadu_si512(xas[3]->q8.data() + size_t(b) * 32u);
            xd30 = xas[3]->d32[b]; xd31 = xas[3]->d32[b + 1u];
            xs30 = -127.0f * float(xas[3]->sum32[b]) * xd30;
            xs31 = -127.0f * float(xas[3]->sum32[b + 1u]) * xd31;
        }
        EMBER_IQ4NL_BROW(r0[b], r0[b + 1u], a00, a01, a02, a03, s00, s01, s02, s03);
        EMBER_IQ4NL_BROW(r1[b], r1[b + 1u], a10, a11, a12, a13, s10, s11, s12, s13);
    }
#undef EMBER_IQ4NL_BROW

    out[0][0] = _mm512_reduce_add_ps(a00) + s00; out[0][1] = _mm512_reduce_add_ps(a10) + s10;
    out[1][0] = _mm512_reduce_add_ps(a01) + s01; out[1][1] = _mm512_reduce_add_ps(a11) + s11;
    if constexpr (NT >= 3) { out[2][0] = _mm512_reduce_add_ps(a02) + s02; out[2][1] = _mm512_reduce_add_ps(a12) + s12; }
    if constexpr (NT >= 4) { out[3][0] = _mm512_reduce_add_ps(a03) + s03; out[3][1] = _mm512_reduce_add_ps(a13) + s13; }
    if (b < nb) {
        const __m256i lut256 = _mm512_castsi512_si256(lut);
        const __m256i lom256 = _mm256_set1_epi8(0x0F);
        const __m256i z256 = _mm256_setzero_si256();
        const block_iq4_nl* rs[2] = {r0, r1};
        for (int ri = 0; ri < 2; ++ri) {
            const block_iq4_nl& bk = rs[ri][b];
            const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bk.qs));
            const __m256i nibs = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q0, 4), q0), lom256);
            const __m256i w_u8 = _mm256_shuffle_epi8(lut256, nibs);
            const float d = h_lut[bk.d];
            for (int t = 0; t < NT; ++t) {
                const __m256i xq = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(xas[t]->q8.data() + size_t(b) * 32u));
                const __m256i p32 = _mm256_dpbusd_epi32(z256, w_u8, xq);
                out[t][ri] += d * xas[t]->d32[b] * float(hsum256_i32(p32) - 127 * xas[t]->sum32[b]);
            }
        }
    }
}

template <int NT>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
void iq4_xs_dot2_batch_avx512(const uint8_t* w0, const uint8_t* w1,
                              uint32_t K, const QuantAct* const xas[4], float out[4][2]) {
    const auto* r0 = reinterpret_cast<const block_iq4_xs*>(w0);
    const auto* r1 = reinterpret_cast<const block_iq4_xs*>(w1);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m512i lut = _mm512_load_si512(kIq4NlPlus127);
    const __m512i lom = _mm512_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
    float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
    float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;

#define EMBER_IQ4XS_BROW(BK, DF, A0, A1, A2, A3, S0, S1, S2, S3)                                   \
    do {                                                                                           \
        const block_iq4_xs& bk = (BK);                                                             \
        const uint8_t sl = bk.scales_l[ib >> 1];                                                   \
        const int ls0 = int(sl & 0x0Fu) | int(((bk.scales_h >> (2u * ib)) & 3u) << 4);             \
        const int ls1 = int(sl >> 4)    | int(((bk.scales_h >> (2u * (ib + 1u))) & 3u) << 4);      \
        const float dl0 = (DF) * float(ls0 - 32);                                                  \
        const float dl1 = (DF) * float(ls1 - 32);                                                  \
        const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bk.qs + size_t(ib) * 16u)); \
        const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bk.qs + size_t(ib + 1u) * 16u)); \
        const __m256i lo = _mm256_set_m128i(_mm_srli_epi16(q0, 4), q0);                            \
        const __m256i hi = _mm256_set_m128i(_mm_srli_epi16(q1, 4), q1);                            \
        const __m512i nibs = _mm512_and_si512(                                                     \
            _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1), lom);                           \
        const __m512i w_u8 = _mm512_shuffle_epi8(lut, nibs);                                       \
        (A0) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w_u8, xq0)),           \
                               scale_pair32_f32(dl0 * xd00, dl1 * xd01), (A0));                    \
        (S0) += dl0 * xs00 + dl1 * xs01;                                                           \
        (A1) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w_u8, xq1)),           \
                               scale_pair32_f32(dl0 * xd10, dl1 * xd11), (A1));                    \
        (S1) += dl0 * xs10 + dl1 * xs11;                                                           \
        if constexpr (NT >= 3) {                                                                   \
            (A2) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w_u8, xq2)),       \
                                   scale_pair32_f32(dl0 * xd20, dl1 * xd21), (A2));                \
            (S2) += dl0 * xs20 + dl1 * xs21;                                                       \
        }                                                                                          \
        if constexpr (NT >= 4) {                                                                   \
            (A3) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w_u8, xq3)),       \
                                   scale_pair32_f32(dl0 * xd30, dl1 * xd31), (A3));                \
            (S3) += dl0 * xs30 + dl1 * xs31;                                                       \
        }                                                                                          \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const float d0 = h_lut[r0[b].d], d1 = h_lut[r1[b].d];
        for (uint32_t ib = 0; ib < 8u; ib += 2u) {
            const uint32_t xb = b * 8u + ib;
            const __m512i xq0 = _mm512_loadu_si512(xas[0]->q8.data() + size_t(xb) * 32u);
            const float xd00 = xas[0]->d32[xb], xd01 = xas[0]->d32[xb + 1u];
            const float xs00 = -127.0f * float(xas[0]->sum32[xb]) * xd00;
            const float xs01 = -127.0f * float(xas[0]->sum32[xb + 1u]) * xd01;

            const __m512i xq1 = _mm512_loadu_si512(xas[1]->q8.data() + size_t(xb) * 32u);
            const float xd10 = xas[1]->d32[xb], xd11 = xas[1]->d32[xb + 1u];
            const float xs10 = -127.0f * float(xas[1]->sum32[xb]) * xd10;
            const float xs11 = -127.0f * float(xas[1]->sum32[xb + 1u]) * xd11;

            __m512i xq2 = zero, xq3 = zero;
            float xd20 = 0.0f, xd21 = 0.0f, xs20 = 0.0f, xs21 = 0.0f;
            float xd30 = 0.0f, xd31 = 0.0f, xs30 = 0.0f, xs31 = 0.0f;
            if constexpr (NT >= 3) {
                xq2  = _mm512_loadu_si512(xas[2]->q8.data() + size_t(xb) * 32u);
                xd20 = xas[2]->d32[xb]; xd21 = xas[2]->d32[xb + 1u];
                xs20 = -127.0f * float(xas[2]->sum32[xb]) * xd20;
                xs21 = -127.0f * float(xas[2]->sum32[xb + 1u]) * xd21;
            }
            if constexpr (NT >= 4) {
                xq3  = _mm512_loadu_si512(xas[3]->q8.data() + size_t(xb) * 32u);
                xd30 = xas[3]->d32[xb]; xd31 = xas[3]->d32[xb + 1u];
                xs30 = -127.0f * float(xas[3]->sum32[xb]) * xd30;
                xs31 = -127.0f * float(xas[3]->sum32[xb + 1u]) * xd31;
            }
            EMBER_IQ4XS_BROW(r0[b], d0, a00, a01, a02, a03, s00, s01, s02, s03);
            EMBER_IQ4XS_BROW(r1[b], d1, a10, a11, a12, a13, s10, s11, s12, s13);
        }
    }
#undef EMBER_IQ4XS_BROW

    out[0][0] = _mm512_reduce_add_ps(a00) + s00; out[0][1] = _mm512_reduce_add_ps(a10) + s10;
    out[1][0] = _mm512_reduce_add_ps(a01) + s01; out[1][1] = _mm512_reduce_add_ps(a11) + s11;
    if constexpr (NT >= 3) { out[2][0] = _mm512_reduce_add_ps(a02) + s02; out[2][1] = _mm512_reduce_add_ps(a12) + s12; }
    if constexpr (NT >= 4) { out[3][0] = _mm512_reduce_add_ps(a03) + s03; out[3][1] = _mm512_reduce_add_ps(a13) + s13; }
}

template <int NT>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
void q2_0_dot2_batch_avx512(const uint8_t* w0, const uint8_t* w1,
                            uint32_t K, const QuantAct* const xas[4], float out[4][2]) {
    const auto* r0 = reinterpret_cast<const block_q2_0*>(w0);
    const auto* r1 = reinterpret_cast<const block_q2_0*>(w1);
    const uint32_t nb = K / 64u;
    const float* h_lut = luts().fp16_f32;
    const __m512i m0 = _mm512_set1_epi32(0x00000003);
    const __m512i m1 = _mm512_set1_epi32(0x00000300);
    const __m512i m2 = _mm512_set1_epi32(0x00030000);
    const __m512i m3 = _mm512_set1_epi32(0x03000000);
    const __m512i zero = _mm512_setzero_si512();
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
    float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
    float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;

#define EMBER_Q2_0_BROW(BK, A0, A1, A2, A3, S0, S1, S2, S3)                                        \
    do {                                                                                           \
        const block_q2_0& bk = (BK);                                                               \
        const __m512i raw = _mm512_cvtepu8_epi32(                                                  \
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(bk.qs)));                             \
        const __m512i q64 = _mm512_or_si512(                                                       \
            _mm512_or_si512(_mm512_and_si512(raw, m0),                                             \
                            _mm512_and_si512(_mm512_slli_epi32(raw, 6), m1)),                      \
            _mm512_or_si512(_mm512_and_si512(_mm512_slli_epi32(raw, 12), m2),                      \
                            _mm512_and_si512(_mm512_slli_epi32(raw, 18), m3)));                    \
        const float d = h_lut[bk.d];                                                               \
        (A0) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, q64, xq0)),            \
                               scale_pair32_f32(d * xd00, d * xd01), (A0));                        \
        (S0) += d * xs0;                                                                           \
        (A1) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, q64, xq1)),            \
                               scale_pair32_f32(d * xd10, d * xd11), (A1));                        \
        (S1) += d * xs1;                                                                           \
        if constexpr (NT >= 3) {                                                                   \
            (A2) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, q64, xq2)),        \
                                   scale_pair32_f32(d * xd20, d * xd21), (A2));                    \
            (S2) += d * xs2;                                                                       \
        }                                                                                          \
        if constexpr (NT >= 4) {                                                                   \
            (A3) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, q64, xq3)),        \
                                   scale_pair32_f32(d * xd30, d * xd31), (A3));                    \
            (S3) += d * xs3;                                                                       \
        }                                                                                          \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t xb = b * 2u;
        const __m512i xq0 = _mm512_loadu_si512(xas[0]->q8.data() + size_t(xb) * 32u);
        const float xd00 = xas[0]->d32[xb], xd01 = xas[0]->d32[xb + 1u];
        const float xs0 = -(float(xas[0]->sum32[xb]) * xd00 + float(xas[0]->sum32[xb + 1u]) * xd01);

        const __m512i xq1 = _mm512_loadu_si512(xas[1]->q8.data() + size_t(xb) * 32u);
        const float xd10 = xas[1]->d32[xb], xd11 = xas[1]->d32[xb + 1u];
        const float xs1 = -(float(xas[1]->sum32[xb]) * xd10 + float(xas[1]->sum32[xb + 1u]) * xd11);

        __m512i xq2 = zero, xq3 = zero;
        float xd20 = 0.0f, xd21 = 0.0f, xs2 = 0.0f;
        float xd30 = 0.0f, xd31 = 0.0f, xs3 = 0.0f;
        if constexpr (NT >= 3) {
            xq2  = _mm512_loadu_si512(xas[2]->q8.data() + size_t(xb) * 32u);
            xd20 = xas[2]->d32[xb]; xd21 = xas[2]->d32[xb + 1u];
            xs2  = -(float(xas[2]->sum32[xb]) * xd20 + float(xas[2]->sum32[xb + 1u]) * xd21);
        }
        if constexpr (NT >= 4) {
            xq3  = _mm512_loadu_si512(xas[3]->q8.data() + size_t(xb) * 32u);
            xd30 = xas[3]->d32[xb]; xd31 = xas[3]->d32[xb + 1u];
            xs3  = -(float(xas[3]->sum32[xb]) * xd30 + float(xas[3]->sum32[xb + 1u]) * xd31);
        }
        EMBER_Q2_0_BROW(r0[b], a00, a01, a02, a03, s00, s01, s02, s03);
        EMBER_Q2_0_BROW(r1[b], a10, a11, a12, a13, s10, s11, s12, s13);
    }
#undef EMBER_Q2_0_BROW

    out[0][0] = _mm512_reduce_add_ps(a00) + s00; out[0][1] = _mm512_reduce_add_ps(a10) + s10;
    out[1][0] = _mm512_reduce_add_ps(a01) + s01; out[1][1] = _mm512_reduce_add_ps(a11) + s11;
    if constexpr (NT >= 3) { out[2][0] = _mm512_reduce_add_ps(a02) + s02; out[2][1] = _mm512_reduce_add_ps(a12) + s12; }
    if constexpr (NT >= 4) { out[3][0] = _mm512_reduce_add_ps(a03) + s03; out[3][1] = _mm512_reduce_add_ps(a13) + s13; }
}

template <int NT>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
void iq2_s_dot2_batch_avx512(const uint8_t* w0, const uint8_t* w1,
                             uint32_t K, const QuantAct* const xas[4], float out[4][2]) {
    const auto* r0 = reinterpret_cast<const block_iq2_s*>(w0);
    const auto* r1 = reinterpret_cast<const block_iq2_s*>(w1);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i qperm = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    const __m256i qh_sh = _mm256_setr_epi32(8, 6, 4, 2, 8, 6, 4, 2);
    const __m256i m300 = _mm256_set1_epi32(0x300);
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();

#define EMBER_IQ2S_BTOK(G, SMASK, S0L, S0H, S1L, S1H, XQ, XD0, XD1, ACC)                           \
    do {                                                                                           \
        const __m512i sx = _mm512_mask_sub_epi8((XQ), (SMASK), zero, (XQ));                        \
        const __m512i p32 = _mm512_dpbusd_epi32(zero, (G), sx);                                    \
        const __m512 scv = scale_quad16_f32(                                                       \
            (S0L) * (XD0), (S0H) * (XD0), (S1L) * (XD1), (S1H) * (XD1), qperm);                    \
        (ACC) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p32), scv, (ACC));                              \
    } while (0)

#define EMBER_IQ2S_BROW(BK, DF, A0, A1, A2, A3)                                                    \
    do {                                                                                           \
        const block_iq2_s& bk = (BK);                                                              \
        const uint8_t sc0 = bk.scales[ib + 0u];                                                    \
        const uint8_t sc1 = bk.scales[ib + 1u];                                                    \
        const __m256i qs8 = _mm256_cvtepu8_epi32(                                                  \
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bk.qs + 4u * ib)));                   \
        const __m256i qhv = _mm256_set_m128i(                                                      \
            _mm_set1_epi32(int(bk.qh[ib + 1u])), _mm_set1_epi32(int(bk.qh[ib + 0u])));             \
        const __m256i idx8 = _mm256_or_si256(                                                      \
            qs8, _mm256_and_si256(_mm256_sllv_epi32(qhv, qh_sh), m300));                           \
        const __m512i g = _mm512_i32gather_epi64(idx8, iq::k_iq2s_grid, 8);                        \
        uint64_t s64 = 0;                                                                          \
        std::memcpy(&s64, bk.qs + 32u + 4u * ib, 8);                                               \
        const __mmask64 sm = __mmask64(s64);                                                       \
        const float s0l = (DF) * (0.5f + float(sc0 & 0x0Fu));                                      \
        const float s0h = (DF) * (0.5f + float(sc0 >> 4));                                         \
        const float s1l = (DF) * (0.5f + float(sc1 & 0x0Fu));                                      \
        const float s1h = (DF) * (0.5f + float(sc1 >> 4));                                         \
        EMBER_IQ2S_BTOK(g, sm, s0l, s0h, s1l, s1h, xq0, xd00, xd01, (A0));                         \
        EMBER_IQ2S_BTOK(g, sm, s0l, s0h, s1l, s1h, xq1, xd10, xd11, (A1));                         \
        if constexpr (NT >= 3) { EMBER_IQ2S_BTOK(g, sm, s0l, s0h, s1l, s1h, xq2, xd20, xd21, (A2)); } \
        if constexpr (NT >= 4) { EMBER_IQ2S_BTOK(g, sm, s0l, s0h, s1l, s1h, xq3, xd30, xd31, (A3)); } \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const float d0 = h_lut[r0[b].d] * 0.25f, d1 = h_lut[r1[b].d] * 0.25f;
        for (uint32_t ib = 0; ib < 8u; ib += 2u) {
            const uint32_t xb = b * 8u + ib;
            const __m512i xq0 = _mm512_loadu_si512(xas[0]->q8.data() + size_t(xb) * 32u);
            const float xd00 = xas[0]->d32[xb], xd01 = xas[0]->d32[xb + 1u];
            const __m512i xq1 = _mm512_loadu_si512(xas[1]->q8.data() + size_t(xb) * 32u);
            const float xd10 = xas[1]->d32[xb], xd11 = xas[1]->d32[xb + 1u];
            __m512i xq2 = zero, xq3 = zero;
            float xd20 = 0.0f, xd21 = 0.0f, xd30 = 0.0f, xd31 = 0.0f;
            if constexpr (NT >= 3) {
                xq2 = _mm512_loadu_si512(xas[2]->q8.data() + size_t(xb) * 32u);
                xd20 = xas[2]->d32[xb]; xd21 = xas[2]->d32[xb + 1u];
            }
            if constexpr (NT >= 4) {
                xq3 = _mm512_loadu_si512(xas[3]->q8.data() + size_t(xb) * 32u);
                xd30 = xas[3]->d32[xb]; xd31 = xas[3]->d32[xb + 1u];
            }
            EMBER_IQ2S_BROW(r0[b], d0, a00, a01, a02, a03);
            EMBER_IQ2S_BROW(r1[b], d1, a10, a11, a12, a13);
        }
    }
#undef EMBER_IQ2S_BROW
#undef EMBER_IQ2S_BTOK

    out[0][0] = _mm512_reduce_add_ps(a00); out[0][1] = _mm512_reduce_add_ps(a10);
    out[1][0] = _mm512_reduce_add_ps(a01); out[1][1] = _mm512_reduce_add_ps(a11);
    if constexpr (NT >= 3) { out[2][0] = _mm512_reduce_add_ps(a02); out[2][1] = _mm512_reduce_add_ps(a12); }
    if constexpr (NT >= 4) { out[3][0] = _mm512_reduce_add_ps(a03); out[3][1] = _mm512_reduce_add_ps(a13); }
}

template <int NT>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
void iq3_xxs_dot2_batch_avx512(const uint8_t* w0, const uint8_t* w1,
                               uint32_t K, const QuantAct* const xas[4], float out[4][2]) {
    const auto* r0 = reinterpret_cast<const block_iq3_xxs*>(w0);
    const auto* r1 = reinterpret_cast<const block_iq3_xxs*>(w1);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m512i zero = _mm512_setzero_si512();
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();

#define EMBER_IQ3XXS_BTOK(G, SMASK, DS0, DS1, XQ, XD0, XD1, ACC)                                   \
    do {                                                                                           \
        const __m512i sx = _mm512_mask_sub_epi8((XQ), (SMASK), zero, (XQ));                        \
        const __m512i p32 = _mm512_dpbusd_epi32(zero, (G), sx);                                    \
        (ACC) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p32),                                           \
                                scale_pair32_f32((DS0) * (XD0), (DS1) * (XD1)), (ACC));            \
    } while (0)

#define EMBER_IQ3XXS_BROW(BK, DF, A0, A1, A2, A3)                                                  \
    do {                                                                                           \
        const block_iq3_xxs& bk = (BK);                                                            \
        uint32_t aux0 = 0, aux1 = 0;                                                               \
        std::memcpy(&aux0, bk.qs + 64u + 4u * ib, 4);                                              \
        std::memcpy(&aux1, bk.qs + 68u + 4u * ib, 4);                                              \
        const uint64_t s64 =                                                                       \
            (uint64_t(iq::k_signs_iq2xs[(aux0 >>  0) & 127u]) <<  0) |                             \
            (uint64_t(iq::k_signs_iq2xs[(aux0 >>  7) & 127u]) <<  8) |                             \
            (uint64_t(iq::k_signs_iq2xs[(aux0 >> 14) & 127u]) << 16) |                             \
            (uint64_t(iq::k_signs_iq2xs[(aux0 >> 21) & 127u]) << 24) |                             \
            (uint64_t(iq::k_signs_iq2xs[(aux1 >>  0) & 127u]) << 32) |                             \
            (uint64_t(iq::k_signs_iq2xs[(aux1 >>  7) & 127u]) << 40) |                             \
            (uint64_t(iq::k_signs_iq2xs[(aux1 >> 14) & 127u]) << 48) |                             \
            (uint64_t(iq::k_signs_iq2xs[(aux1 >> 21) & 127u]) << 56);                              \
        const __mmask64 sm = __mmask64(s64);                                                       \
        const __m512i idx = _mm512_cvtepu8_epi32(                                                  \
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(bk.qs + 8u * ib)));                   \
        const __m512i g = _mm512_i32gather_epi32(idx, iq::k_iq3xxs_grid, 4);                       \
        const float ds0 = (DF) * (0.5f + float(aux0 >> 28));                                       \
        const float ds1 = (DF) * (0.5f + float(aux1 >> 28));                                       \
        EMBER_IQ3XXS_BTOK(g, sm, ds0, ds1, xq0, xd00, xd01, (A0));                                 \
        EMBER_IQ3XXS_BTOK(g, sm, ds0, ds1, xq1, xd10, xd11, (A1));                                 \
        if constexpr (NT >= 3) { EMBER_IQ3XXS_BTOK(g, sm, ds0, ds1, xq2, xd20, xd21, (A2)); }      \
        if constexpr (NT >= 4) { EMBER_IQ3XXS_BTOK(g, sm, ds0, ds1, xq3, xd30, xd31, (A3)); }      \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const float d0 = h_lut[r0[b].d] * 0.5f, d1 = h_lut[r1[b].d] * 0.5f;
        for (uint32_t ib = 0; ib < 8u; ib += 2u) {
            const uint32_t xb = b * 8u + ib;
            const __m512i xq0 = _mm512_loadu_si512(xas[0]->q8.data() + size_t(xb) * 32u);
            const float xd00 = xas[0]->d32[xb], xd01 = xas[0]->d32[xb + 1u];
            const __m512i xq1 = _mm512_loadu_si512(xas[1]->q8.data() + size_t(xb) * 32u);
            const float xd10 = xas[1]->d32[xb], xd11 = xas[1]->d32[xb + 1u];
            __m512i xq2 = zero, xq3 = zero;
            float xd20 = 0.0f, xd21 = 0.0f, xd30 = 0.0f, xd31 = 0.0f;
            if constexpr (NT >= 3) {
                xq2 = _mm512_loadu_si512(xas[2]->q8.data() + size_t(xb) * 32u);
                xd20 = xas[2]->d32[xb]; xd21 = xas[2]->d32[xb + 1u];
            }
            if constexpr (NT >= 4) {
                xq3 = _mm512_loadu_si512(xas[3]->q8.data() + size_t(xb) * 32u);
                xd30 = xas[3]->d32[xb]; xd31 = xas[3]->d32[xb + 1u];
            }
            EMBER_IQ3XXS_BROW(r0[b], d0, a00, a01, a02, a03);
            EMBER_IQ3XXS_BROW(r1[b], d1, a10, a11, a12, a13);
        }
    }
#undef EMBER_IQ3XXS_BROW
#undef EMBER_IQ3XXS_BTOK

    out[0][0] = _mm512_reduce_add_ps(a00); out[0][1] = _mm512_reduce_add_ps(a10);
    out[1][0] = _mm512_reduce_add_ps(a01); out[1][1] = _mm512_reduce_add_ps(a11);
    if constexpr (NT >= 3) { out[2][0] = _mm512_reduce_add_ps(a02); out[2][1] = _mm512_reduce_add_ps(a12); }
    if constexpr (NT >= 4) { out[3][0] = _mm512_reduce_add_ps(a03); out[3][1] = _mm512_reduce_add_ps(a13); }
}

template <int NT>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
void iq3_s_dot2_batch_avx512(const uint8_t* w0, const uint8_t* w1,
                             uint32_t K, const QuantAct* const xas[4], float out[4][2]) {
    const auto* r0 = reinterpret_cast<const block_iq3_s*>(w0);
    const auto* r1 = reinterpret_cast<const block_iq3_s*>(w1);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i c256 = _mm512_set1_epi32(256);
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();

#define EMBER_IQ3S_BTOK(G, SMASK, DS0, DS1, XQ, XD0, XD1, ACC)                                     \
    do {                                                                                           \
        const __m512i sx = _mm512_mask_sub_epi8((XQ), (SMASK), zero, (XQ));                        \
        const __m512i p32 = _mm512_dpbusd_epi32(zero, (G), sx);                                    \
        (ACC) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p32),                                           \
                                scale_pair32_f32((DS0) * (XD0), (DS1) * (XD1)), (ACC));            \
    } while (0)

#define EMBER_IQ3S_BROW(BK, DF, A0, A1, A2, A3)                                                    \
    do {                                                                                           \
        const block_iq3_s& bk = (BK);                                                              \
        const uint8_t scb = bk.scales[ib >> 1];                                                    \
        const float ds0 = (DF) * float(1u + 2u * uint32_t(scb & 0x0Fu));                           \
        const float ds1 = (DF) * float(1u + 2u * uint32_t(scb >> 4));                              \
        uint16_t qh16 = 0;                                                                         \
        std::memcpy(&qh16, bk.qh + ib, 2);                                                         \
        uint64_t s64 = 0;                                                                          \
        std::memcpy(&s64, bk.signs + 4u * ib, 8);                                                  \
        const __mmask64 sm = __mmask64(s64);                                                       \
        __m512i idx = _mm512_cvtepu8_epi32(                                                        \
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(bk.qs + 8u * ib)));                   \
        idx = _mm512_mask_or_epi32(idx, __mmask16(qh16), idx, c256);                               \
        const __m512i g = _mm512_i32gather_epi32(idx, iq::k_iq3s_grid, 4);                         \
        EMBER_IQ3S_BTOK(g, sm, ds0, ds1, xq0, xd00, xd01, (A0));                                   \
        EMBER_IQ3S_BTOK(g, sm, ds0, ds1, xq1, xd10, xd11, (A1));                                   \
        if constexpr (NT >= 3) { EMBER_IQ3S_BTOK(g, sm, ds0, ds1, xq2, xd20, xd21, (A2)); }        \
        if constexpr (NT >= 4) { EMBER_IQ3S_BTOK(g, sm, ds0, ds1, xq3, xd30, xd31, (A3)); }        \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const float d0 = h_lut[r0[b].d], d1 = h_lut[r1[b].d];
        for (uint32_t ib = 0; ib < 8u; ib += 2u) {
            const uint32_t xb = b * 8u + ib;
            const __m512i xq0 = _mm512_loadu_si512(xas[0]->q8.data() + size_t(xb) * 32u);
            const float xd00 = xas[0]->d32[xb], xd01 = xas[0]->d32[xb + 1u];
            const __m512i xq1 = _mm512_loadu_si512(xas[1]->q8.data() + size_t(xb) * 32u);
            const float xd10 = xas[1]->d32[xb], xd11 = xas[1]->d32[xb + 1u];
            __m512i xq2 = zero, xq3 = zero;
            float xd20 = 0.0f, xd21 = 0.0f, xd30 = 0.0f, xd31 = 0.0f;
            if constexpr (NT >= 3) {
                xq2 = _mm512_loadu_si512(xas[2]->q8.data() + size_t(xb) * 32u);
                xd20 = xas[2]->d32[xb]; xd21 = xas[2]->d32[xb + 1u];
            }
            if constexpr (NT >= 4) {
                xq3 = _mm512_loadu_si512(xas[3]->q8.data() + size_t(xb) * 32u);
                xd30 = xas[3]->d32[xb]; xd31 = xas[3]->d32[xb + 1u];
            }
            EMBER_IQ3S_BROW(r0[b], d0, a00, a01, a02, a03);
            EMBER_IQ3S_BROW(r1[b], d1, a10, a11, a12, a13);
        }
    }
#undef EMBER_IQ3S_BROW
#undef EMBER_IQ3S_BTOK

    out[0][0] = _mm512_reduce_add_ps(a00); out[0][1] = _mm512_reduce_add_ps(a10);
    out[1][0] = _mm512_reduce_add_ps(a01); out[1][1] = _mm512_reduce_add_ps(a11);
    if constexpr (NT >= 3) { out[2][0] = _mm512_reduce_add_ps(a02); out[2][1] = _mm512_reduce_add_ps(a12); }
    if constexpr (NT >= 4) { out[3][0] = _mm512_reduce_add_ps(a03); out[3][1] = _mm512_reduce_add_ps(a13); }
}

template <int NT>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
void q5_k_dot2_batch_avx512(const uint8_t* w0, const uint8_t* w1,
                            uint32_t K, const QuantAct* const xas[4], float out[4][2]) {
    const auto* r0 = reinterpret_cast<const block_q5_K*>(w0);
    const auto* r1 = reinterpret_cast<const block_q5_K*>(w1);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m512i lom = _mm512_set1_epi8(0x0F);
    const __m512i c16 = _mm512_set1_epi8(16);
    const __m512i zero = _mm512_setzero_si512();
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
    float m00 = 0.0f, m01 = 0.0f, m02 = 0.0f, m03 = 0.0f;
    float m10 = 0.0f, m11 = 0.0f, m12 = 0.0f, m13 = 0.0f;

#define EMBER_Q5K_BROW(BK, QH64, DF, DMINF, SC, MN, A0, A1, A2, A3, M0, M1, M2, M3)               \
    do {                                                                                           \
        const __m256i q = _mm256_loadu_si256(                                                      \
            reinterpret_cast<const __m256i*>((BK).qs + g * 32u));                                  \
        const __m512i nibs = _mm512_and_si512(                                                     \
            _mm512_inserti64x4(_mm512_castsi256_si512(q), _mm256_srli_epi16(q, 4), 1), lom);       \
        const __mmask64 hbit = _mm512_test_epi8_mask((QH64), qh_mask);                             \
        const __m512i q5 = _mm512_mask_add_epi8(nibs, hbit, nibs, c16);                            \
        const float ds0 = (DF) * float((SC)[g0]);                                                  \
        const float ds1 = (DF) * float((SC)[g1]);                                                  \
        const float dm0 = (DMINF) * float((MN)[g0]);                                               \
        const float dm1 = (DMINF) * float((MN)[g1]);                                               \
        (A0) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, q5, xq0)),             \
                               scale_pair32_f32(ds0 * xd00, ds1 * xd01), (A0));                    \
        (M0) += dm0 * xms00 + dm1 * xms01;                                                         \
        (A1) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, q5, xq1)),             \
                               scale_pair32_f32(ds0 * xd10, ds1 * xd11), (A1));                    \
        (M1) += dm0 * xms10 + dm1 * xms11;                                                         \
        if constexpr (NT >= 3) {                                                                   \
            (A2) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, q5, xq2)),         \
                                   scale_pair32_f32(ds0 * xd20, ds1 * xd21), (A2));                \
            (M2) += dm0 * xms20 + dm1 * xms21;                                                     \
        }                                                                                          \
        if constexpr (NT >= 4) {                                                                   \
            (A3) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, q5, xq3)),         \
                                   scale_pair32_f32(ds0 * xd30, ds1 * xd31), (A3));                \
            (M3) += dm0 * xms30 + dm1 * xms31;                                                     \
        }                                                                                          \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const float d0 = h_lut[r0[b].d], dmin0 = h_lut[r0[b].dmin];
        const float d1 = h_lut[r1[b].d], dmin1 = h_lut[r1[b].dmin];
        uint8_t sc0[8], mn0[8], sc1[8], mn1[8];
        q4_k_unpack_scales(r0[b].scales, sc0, mn0);
        q4_k_unpack_scales(r1[b].scales, sc1, mn1);
        const __m256i qh32_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0[b].qh));
        const __m256i qh32_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1[b].qh));
        const __m512i qh64_0 = _mm512_inserti64x4(_mm512_castsi256_si512(qh32_0), qh32_0, 1);
        const __m512i qh64_1 = _mm512_inserti64x4(_mm512_castsi256_si512(qh32_1), qh32_1, 1);

        for (uint32_t g = 0; g < 4u; ++g) {
            const uint32_t xb0 = b * 8u + g * 2u;
            const uint32_t g0 = 2u * g;
            const uint32_t g1 = g0 + 1u;
            const __m512i qh_mask = _mm512_mask_blend_epi32(
                0xFF00u,
                _mm512_set1_epi8(static_cast<char>(1u << (2u * g))),
                _mm512_set1_epi8(static_cast<char>(2u << (2u * g))));

            const __m512i xq0 = _mm512_loadu_si512(xas[0]->q8.data() + size_t(xb0) * 32u);
            const float xd00 = xas[0]->d32[xb0], xd01 = xas[0]->d32[xb0 + 1u];
            const float xms00 = xd00 * float(xas[0]->sum32[xb0]);
            const float xms01 = xd01 * float(xas[0]->sum32[xb0 + 1u]);

            const __m512i xq1 = _mm512_loadu_si512(xas[1]->q8.data() + size_t(xb0) * 32u);
            const float xd10 = xas[1]->d32[xb0], xd11 = xas[1]->d32[xb0 + 1u];
            const float xms10 = xd10 * float(xas[1]->sum32[xb0]);
            const float xms11 = xd11 * float(xas[1]->sum32[xb0 + 1u]);

            __m512i xq2 = zero, xq3 = zero;
            float xd20 = 0.0f, xd21 = 0.0f, xms20 = 0.0f, xms21 = 0.0f;
            float xd30 = 0.0f, xd31 = 0.0f, xms30 = 0.0f, xms31 = 0.0f;
            if constexpr (NT >= 3) {
                xq2 = _mm512_loadu_si512(xas[2]->q8.data() + size_t(xb0) * 32u);
                xd20 = xas[2]->d32[xb0]; xd21 = xas[2]->d32[xb0 + 1u];
                xms20 = xd20 * float(xas[2]->sum32[xb0]);
                xms21 = xd21 * float(xas[2]->sum32[xb0 + 1u]);
            }
            if constexpr (NT >= 4) {
                xq3 = _mm512_loadu_si512(xas[3]->q8.data() + size_t(xb0) * 32u);
                xd30 = xas[3]->d32[xb0]; xd31 = xas[3]->d32[xb0 + 1u];
                xms30 = xd30 * float(xas[3]->sum32[xb0]);
                xms31 = xd31 * float(xas[3]->sum32[xb0 + 1u]);
            }
            EMBER_Q5K_BROW(r0[b], qh64_0, d0, dmin0, sc0, mn0, a00, a01, a02, a03, m00, m01, m02, m03);
            EMBER_Q5K_BROW(r1[b], qh64_1, d1, dmin1, sc1, mn1, a10, a11, a12, a13, m10, m11, m12, m13);
        }
    }
#undef EMBER_Q5K_BROW

    out[0][0] = _mm512_reduce_add_ps(a00) - m00; out[0][1] = _mm512_reduce_add_ps(a10) - m10;
    out[1][0] = _mm512_reduce_add_ps(a01) - m01; out[1][1] = _mm512_reduce_add_ps(a11) - m11;
    if constexpr (NT >= 3) { out[2][0] = _mm512_reduce_add_ps(a02) - m02; out[2][1] = _mm512_reduce_add_ps(a12) - m12; }
    if constexpr (NT >= 4) { out[3][0] = _mm512_reduce_add_ps(a03) - m03; out[3][1] = _mm512_reduce_add_ps(a13) - m13; }
}

template <int NT>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
void q6_k_dot2_batch_avx512(const uint8_t* w0, const uint8_t* w1,
                            uint32_t K, const QuantAct* const xas[4], float out[4][2]) {
    const auto* r0 = reinterpret_cast<const block_q6_K*>(w0);
    const auto* r1 = reinterpret_cast<const block_q6_K*>(w1);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m512i lom = _mm512_set1_epi8(0x0F);
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i m0C = _mm256_set1_epi8(0x0C);
    const __m256i m30 = _mm256_set1_epi8(0x30);
    const __m256i mC0 = _mm256_set1_epi8(static_cast<char>(0xC0u));
    const __m512i qperm = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    const __m512i zero = _mm512_setzero_si512();
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();

#define EMBER_Q6K_BTOK(QA, QB, S0, S1, S2, S3, S4, S5, S6, S7, BA, BB, XA, XB, XD0, XD1, XD2, XD3, ACC) \
    do {                                                                                                \
        const __m512i p32_a = _mm512_dpbusd_epi32((BA), (QA), (XA));                                    \
        const __m512i p32_b = _mm512_dpbusd_epi32((BB), (QB), (XB));                                    \
        const __m512 scv_a = scale_quad16_f32(                                                          \
            (S0) * (XD0), (S1) * (XD0), (S2) * (XD1), (S3) * (XD1), qperm);                             \
        const __m512 scv_b = scale_quad16_f32(                                                          \
            (S4) * (XD2), (S5) * (XD2), (S6) * (XD3), (S7) * (XD3), qperm);                             \
        (ACC) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p32_a), scv_a, (ACC));                               \
        (ACC) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p32_b), scv_b, (ACC));                               \
    } while (0)

#define EMBER_Q6K_BROW(BK, DF, A0, A1, A2, A3)                                                     \
    do {                                                                                           \
        const block_q6_K& bk = (BK);                                                               \
        const __m512i ql64 = _mm512_loadu_si512(bk.ql + h * 64u);                                  \
        const __m256i qh256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.qh + h * 32u)); \
        const int8_t* sc = bk.scales + h * 8u;                                                     \
        const __m512i qh_a = _mm512_inserti64x4(                                                   \
            _mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(qh256, m03), 4)),            \
            _mm256_slli_epi16(_mm256_and_si256(qh256, m0C), 2), 1);                                \
        const __m512i qh_b = _mm512_inserti64x4(                                                   \
            _mm512_castsi256_si512(_mm256_and_si256(qh256, m30)),                                  \
            _mm256_srli_epi16(_mm256_and_si256(qh256, mC0), 2), 1);                                \
        const __m512i qa = _mm512_or_si512(_mm512_and_si512(ql64, lom), qh_a);                     \
        const __m512i qb = _mm512_or_si512(                                                        \
            _mm512_and_si512(_mm512_srli_epi16(ql64, 4), lom), qh_b);                              \
        const float ds0 = (DF) * float(sc[0]), ds1 = (DF) * float(sc[1]);                          \
        const float ds2 = (DF) * float(sc[2]), ds3 = (DF) * float(sc[3]);                          \
        const float ds4 = (DF) * float(sc[4]), ds5 = (DF) * float(sc[5]);                          \
        const float ds6 = (DF) * float(sc[6]), ds7 = (DF) * float(sc[7]);                          \
        EMBER_Q6K_BTOK(qa, qb, ds0, ds1, ds2, ds3, ds4, ds5, ds6, ds7,                             \
                       ba0, bb0, xqa0, xqb0, xd00, xd01, xd02, xd03, (A0));                        \
        EMBER_Q6K_BTOK(qa, qb, ds0, ds1, ds2, ds3, ds4, ds5, ds6, ds7,                             \
                       ba1, bb1, xqa1, xqb1, xd10, xd11, xd12, xd13, (A1));                        \
        if constexpr (NT >= 3) {                                                                   \
            EMBER_Q6K_BTOK(qa, qb, ds0, ds1, ds2, ds3, ds4, ds5, ds6, ds7,                         \
                           ba2, bb2, xqa2, xqb2, xd20, xd21, xd22, xd23, (A2));                    \
        }                                                                                          \
        if constexpr (NT >= 4) {                                                                   \
            EMBER_Q6K_BTOK(qa, qb, ds0, ds1, ds2, ds3, ds4, ds5, ds6, ds7,                         \
                           ba3, bb3, xqa3, xqb3, xd30, xd31, xd32, xd33, (A3));                    \
        }                                                                                          \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const float d0 = h_lut[r0[b].d], d1 = h_lut[r1[b].d];
        for (uint32_t h = 0; h < 2u; ++h) {
            const uint32_t xb = b * 8u + h * 4u;
            const uint32_t j16 = b * 16u + h * 8u;

            const __m512i xqa0 = _mm512_loadu_si512(xas[0]->q8.data() + size_t(xb + 0u) * 32u);
            const __m512i xqb0 = _mm512_loadu_si512(xas[0]->q8.data() + size_t(xb + 2u) * 32u);
            const float xd00 = xas[0]->d32[xb + 0u], xd01 = xas[0]->d32[xb + 1u];
            const float xd02 = xas[0]->d32[xb + 2u], xd03 = xas[0]->d32[xb + 3u];
            const int32_t* s0 = xas[0]->sum16.data() + j16;
            const __m512i ba0 = scale_quad16_i32(-8 * s0[0], -8 * s0[1], -8 * s0[2], -8 * s0[3], qperm);
            const __m512i bb0 = scale_quad16_i32(-8 * s0[4], -8 * s0[5], -8 * s0[6], -8 * s0[7], qperm);

            const __m512i xqa1 = _mm512_loadu_si512(xas[1]->q8.data() + size_t(xb + 0u) * 32u);
            const __m512i xqb1 = _mm512_loadu_si512(xas[1]->q8.data() + size_t(xb + 2u) * 32u);
            const float xd10 = xas[1]->d32[xb + 0u], xd11 = xas[1]->d32[xb + 1u];
            const float xd12 = xas[1]->d32[xb + 2u], xd13 = xas[1]->d32[xb + 3u];
            const int32_t* s1 = xas[1]->sum16.data() + j16;
            const __m512i ba1 = scale_quad16_i32(-8 * s1[0], -8 * s1[1], -8 * s1[2], -8 * s1[3], qperm);
            const __m512i bb1 = scale_quad16_i32(-8 * s1[4], -8 * s1[5], -8 * s1[6], -8 * s1[7], qperm);

            __m512i xqa2 = zero, xqb2 = zero, ba2 = zero, bb2 = zero;
            __m512i xqa3 = zero, xqb3 = zero, ba3 = zero, bb3 = zero;
            float xd20 = 0.0f, xd21 = 0.0f, xd22 = 0.0f, xd23 = 0.0f;
            float xd30 = 0.0f, xd31 = 0.0f, xd32 = 0.0f, xd33 = 0.0f;
            if constexpr (NT >= 3) {
                xqa2 = _mm512_loadu_si512(xas[2]->q8.data() + size_t(xb + 0u) * 32u);
                xqb2 = _mm512_loadu_si512(xas[2]->q8.data() + size_t(xb + 2u) * 32u);
                xd20 = xas[2]->d32[xb + 0u]; xd21 = xas[2]->d32[xb + 1u];
                xd22 = xas[2]->d32[xb + 2u]; xd23 = xas[2]->d32[xb + 3u];
                const int32_t* s2 = xas[2]->sum16.data() + j16;
                ba2 = scale_quad16_i32(-8 * s2[0], -8 * s2[1], -8 * s2[2], -8 * s2[3], qperm);
                bb2 = scale_quad16_i32(-8 * s2[4], -8 * s2[5], -8 * s2[6], -8 * s2[7], qperm);
            }
            if constexpr (NT >= 4) {
                xqa3 = _mm512_loadu_si512(xas[3]->q8.data() + size_t(xb + 0u) * 32u);
                xqb3 = _mm512_loadu_si512(xas[3]->q8.data() + size_t(xb + 2u) * 32u);
                xd30 = xas[3]->d32[xb + 0u]; xd31 = xas[3]->d32[xb + 1u];
                xd32 = xas[3]->d32[xb + 2u]; xd33 = xas[3]->d32[xb + 3u];
                const int32_t* s3 = xas[3]->sum16.data() + j16;
                ba3 = scale_quad16_i32(-8 * s3[0], -8 * s3[1], -8 * s3[2], -8 * s3[3], qperm);
                bb3 = scale_quad16_i32(-8 * s3[4], -8 * s3[5], -8 * s3[6], -8 * s3[7], qperm);
            }
            EMBER_Q6K_BROW(r0[b], d0, a00, a01, a02, a03);
            EMBER_Q6K_BROW(r1[b], d1, a10, a11, a12, a13);
        }
    }
#undef EMBER_Q6K_BROW
#undef EMBER_Q6K_BTOK

    out[0][0] = _mm512_reduce_add_ps(a00); out[0][1] = _mm512_reduce_add_ps(a10);
    out[1][0] = _mm512_reduce_add_ps(a01); out[1][1] = _mm512_reduce_add_ps(a11);
    if constexpr (NT >= 3) { out[2][0] = _mm512_reduce_add_ps(a02); out[2][1] = _mm512_reduce_add_ps(a12); }
    if constexpr (NT >= 4) { out[3][0] = _mm512_reduce_add_ps(a03); out[3][1] = _mm512_reduce_add_ps(a13); }
}

template <int NT>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
void mxfp4_dot2_batch_avx512(const uint8_t* w0, const uint8_t* w1,
                             uint32_t K, const QuantAct* const xas[4], float out[4][2]) {
    const auto* r0 = reinterpret_cast<const block_mxfp4*>(w0);
    const auto* r1 = reinterpret_cast<const block_mxfp4*>(w1);
    const uint32_t nb = K / 32u;
    const float* e_lut = luts().e8m0_half;
    const __m512i lut = _mm512_load_si512(kMxfp4Plus12);
    const __m512i lom = _mm512_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
    float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
    float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;

#define EMBER_MXFP4_BROW(B0, B1, A0, A1, A2, A3, S0, S1, S2, S3)                                   \
    do {                                                                                           \
        const block_mxfp4& b0 = (B0);                                                              \
        const block_mxfp4& b1 = (B1);                                                              \
        const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b0.qs));               \
        const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b1.qs));               \
        const __m256i lo = _mm256_set_m128i(_mm_srli_epi16(q0, 4), q0);                            \
        const __m256i hi = _mm256_set_m128i(_mm_srli_epi16(q1, 4), q1);                            \
        const __m512i nibs = _mm512_and_si512(                                                     \
            _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1), lom);                           \
        const __m512i w_u8 = _mm512_shuffle_epi8(lut, nibs);                                       \
        const float d0 = e_lut[b0.e], d1 = e_lut[b1.e];                                            \
        (A0) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w_u8, xq0)),           \
                               scale_pair32_f32(d0 * xd00, d1 * xd01), (A0));                      \
        (S0) += d0 * xs00 + d1 * xs01;                                                             \
        (A1) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w_u8, xq1)),           \
                               scale_pair32_f32(d0 * xd10, d1 * xd11), (A1));                      \
        (S1) += d0 * xs10 + d1 * xs11;                                                             \
        if constexpr (NT >= 3) {                                                                   \
            (A2) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w_u8, xq2)),       \
                                   scale_pair32_f32(d0 * xd20, d1 * xd21), (A2));                  \
            (S2) += d0 * xs20 + d1 * xs21;                                                         \
        }                                                                                          \
        if constexpr (NT >= 4) {                                                                   \
            (A3) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w_u8, xq3)),       \
                                   scale_pair32_f32(d0 * xd30, d1 * xd31), (A3));                  \
            (S3) += d0 * xs30 + d1 * xs31;                                                         \
        }                                                                                          \
    } while (0)

    uint32_t b = 0;
    for (; b + 2u <= nb; b += 2u) {
        const __m512i xq0 = _mm512_loadu_si512(xas[0]->q8.data() + size_t(b) * 32u);
        const float xd00 = xas[0]->d32[b], xd01 = xas[0]->d32[b + 1u];
        const float xs00 = -12.0f * float(xas[0]->sum32[b]) * xd00;
        const float xs01 = -12.0f * float(xas[0]->sum32[b + 1u]) * xd01;

        const __m512i xq1 = _mm512_loadu_si512(xas[1]->q8.data() + size_t(b) * 32u);
        const float xd10 = xas[1]->d32[b], xd11 = xas[1]->d32[b + 1u];
        const float xs10 = -12.0f * float(xas[1]->sum32[b]) * xd10;
        const float xs11 = -12.0f * float(xas[1]->sum32[b + 1u]) * xd11;

        __m512i xq2 = zero, xq3 = zero;
        float xd20 = 0.0f, xd21 = 0.0f, xs20 = 0.0f, xs21 = 0.0f;
        float xd30 = 0.0f, xd31 = 0.0f, xs30 = 0.0f, xs31 = 0.0f;
        if constexpr (NT >= 3) {
            xq2  = _mm512_loadu_si512(xas[2]->q8.data() + size_t(b) * 32u);
            xd20 = xas[2]->d32[b]; xd21 = xas[2]->d32[b + 1u];
            xs20 = -12.0f * float(xas[2]->sum32[b]) * xd20;
            xs21 = -12.0f * float(xas[2]->sum32[b + 1u]) * xd21;
        }
        if constexpr (NT >= 4) {
            xq3  = _mm512_loadu_si512(xas[3]->q8.data() + size_t(b) * 32u);
            xd30 = xas[3]->d32[b]; xd31 = xas[3]->d32[b + 1u];
            xs30 = -12.0f * float(xas[3]->sum32[b]) * xd30;
            xs31 = -12.0f * float(xas[3]->sum32[b + 1u]) * xd31;
        }
        EMBER_MXFP4_BROW(r0[b], r0[b + 1u], a00, a01, a02, a03, s00, s01, s02, s03);
        EMBER_MXFP4_BROW(r1[b], r1[b + 1u], a10, a11, a12, a13, s10, s11, s12, s13);
    }
#undef EMBER_MXFP4_BROW

    out[0][0] = _mm512_reduce_add_ps(a00) + s00; out[0][1] = _mm512_reduce_add_ps(a10) + s10;
    out[1][0] = _mm512_reduce_add_ps(a01) + s01; out[1][1] = _mm512_reduce_add_ps(a11) + s11;
    if constexpr (NT >= 3) { out[2][0] = _mm512_reduce_add_ps(a02) + s02; out[2][1] = _mm512_reduce_add_ps(a12) + s12; }
    if constexpr (NT >= 4) { out[3][0] = _mm512_reduce_add_ps(a03) + s03; out[3][1] = _mm512_reduce_add_ps(a13) + s13; }
    if (b < nb) {
        const __m256i lut256 = _mm512_castsi512_si256(lut);
        const __m256i lom256 = _mm256_set1_epi8(0x0F);
        const __m256i z256 = _mm256_setzero_si256();
        const block_mxfp4* rs[2] = {r0, r1};
        for (int ri = 0; ri < 2; ++ri) {
            const block_mxfp4& bk = rs[ri][b];
            const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bk.qs));
            const __m256i nibs = _mm256_and_si256(
                _mm256_set_m128i(_mm_srli_epi16(q0, 4), q0), lom256);
            const __m256i w_u8 = _mm256_shuffle_epi8(lut256, nibs);
            const float d = e_lut[bk.e];
            for (int t = 0; t < NT; ++t) {
                const __m256i xq = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(xas[t]->q8.data() + size_t(b) * 32u));
                const __m256i p32 = _mm256_dpbusd_epi32(z256, w_u8, xq);
                out[t][ri] += d * xas[t]->d32[b] * float(hsum256_i32(p32) - 12 * xas[t]->sum32[b]);
            }
        }
    }
}

template <int NT>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
void iq2_xxs_dot2_batch_avx512(const uint8_t* w0, const uint8_t* w1,
                               uint32_t K, const QuantAct* const xas[4], float out[4][2]) {
    const auto* r0 = reinterpret_cast<const block_iq2_xxs*>(w0);
    const auto* r1 = reinterpret_cast<const block_iq2_xxs*>(w1);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m512i zero = _mm512_setzero_si512();
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();

#define EMBER_IQ2XXS_BTOK(G, SMASK, DS0, DS1, XQ, XD0, XD1, ACC)                                   \
    do {                                                                                           \
        const __m512i sx = _mm512_mask_sub_epi8((XQ), (SMASK), zero, (XQ));                        \
        const __m512i p32 = _mm512_dpbusd_epi32(zero, (G), sx);                                    \
        (ACC) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p32),                                           \
                                scale_pair32_f32((DS0) * (XD0), (DS1) * (XD1)), (ACC));            \
    } while (0)

#define EMBER_IQ2XXS_BROW(BK, DF, A0, A1, A2, A3)                                                  \
    do {                                                                                           \
        const block_iq2_xxs& bk = (BK);                                                            \
        uint32_t aux0[2], aux1[2];                                                                 \
        std::memcpy(aux0, bk.qs + 4u * ib, 8);                                                     \
        std::memcpy(aux1, bk.qs + 4u * (ib + 1u), 8);                                              \
        const uint64_t gidx = uint64_t(aux0[0]) | (uint64_t(aux1[0]) << 32);                       \
        const __m256i idx8 = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<int64_t>(gidx)));  \
        const __m512i g = _mm512_i32gather_epi64(idx8, iq::k_iq2xxs_grid, 8);                      \
        const uint64_t s64 = uint64_t(iq2_signs32(aux0[1])) |                                      \
                             (uint64_t(iq2_signs32(aux1[1])) << 32);                               \
        const __mmask64 sm = __mmask64(s64);                                                       \
        const float ds0 = (DF) * (0.5f + float(aux0[1] >> 28));                                    \
        const float ds1 = (DF) * (0.5f + float(aux1[1] >> 28));                                    \
        EMBER_IQ2XXS_BTOK(g, sm, ds0, ds1, xq0, xd00, xd01, (A0));                                 \
        EMBER_IQ2XXS_BTOK(g, sm, ds0, ds1, xq1, xd10, xd11, (A1));                                 \
        if constexpr (NT >= 3) { EMBER_IQ2XXS_BTOK(g, sm, ds0, ds1, xq2, xd20, xd21, (A2)); }      \
        if constexpr (NT >= 4) { EMBER_IQ2XXS_BTOK(g, sm, ds0, ds1, xq3, xd30, xd31, (A3)); }      \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const float d0 = h_lut[r0[b].d] * 0.25f, d1 = h_lut[r1[b].d] * 0.25f;
        for (uint32_t ib = 0; ib < 8u; ib += 2u) {
            const uint32_t xb = b * 8u + ib;
            const __m512i xq0 = _mm512_loadu_si512(xas[0]->q8.data() + size_t(xb) * 32u);
            const float xd00 = xas[0]->d32[xb], xd01 = xas[0]->d32[xb + 1u];
            const __m512i xq1 = _mm512_loadu_si512(xas[1]->q8.data() + size_t(xb) * 32u);
            const float xd10 = xas[1]->d32[xb], xd11 = xas[1]->d32[xb + 1u];
            __m512i xq2 = zero, xq3 = zero;
            float xd20 = 0.0f, xd21 = 0.0f, xd30 = 0.0f, xd31 = 0.0f;
            if constexpr (NT >= 3) {
                xq2 = _mm512_loadu_si512(xas[2]->q8.data() + size_t(xb) * 32u);
                xd20 = xas[2]->d32[xb]; xd21 = xas[2]->d32[xb + 1u];
            }
            if constexpr (NT >= 4) {
                xq3 = _mm512_loadu_si512(xas[3]->q8.data() + size_t(xb) * 32u);
                xd30 = xas[3]->d32[xb]; xd31 = xas[3]->d32[xb + 1u];
            }
            EMBER_IQ2XXS_BROW(r0[b], d0, a00, a01, a02, a03);
            EMBER_IQ2XXS_BROW(r1[b], d1, a10, a11, a12, a13);
        }
    }
#undef EMBER_IQ2XXS_BROW
#undef EMBER_IQ2XXS_BTOK

    out[0][0] = _mm512_reduce_add_ps(a00); out[0][1] = _mm512_reduce_add_ps(a10);
    out[1][0] = _mm512_reduce_add_ps(a01); out[1][1] = _mm512_reduce_add_ps(a11);
    if constexpr (NT >= 3) { out[2][0] = _mm512_reduce_add_ps(a02); out[2][1] = _mm512_reduce_add_ps(a12); }
    if constexpr (NT >= 4) { out[3][0] = _mm512_reduce_add_ps(a03); out[3][1] = _mm512_reduce_add_ps(a13); }
}

template <int NT>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
void iq2_xs_dot2_batch_avx512(const uint8_t* w0, const uint8_t* w1,
                              uint32_t K, const QuantAct* const xas[4], float out[4][2]) {
    const auto* r0 = reinterpret_cast<const block_iq2_xs*>(w0);
    const auto* r1 = reinterpret_cast<const block_iq2_xs*>(w1);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i qperm = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    const __m256i m511 = _mm256_set1_epi32(511);
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();

#define EMBER_IQ2XS_BTOK(G, SMASK, S0L, S0H, S1L, S1H, XQ, XD0, XD1, ACC)                          \
    do {                                                                                           \
        const __m512i sx = _mm512_mask_sub_epi8((XQ), (SMASK), zero, (XQ));                        \
        const __m512i p32 = _mm512_dpbusd_epi32(zero, (G), sx);                                    \
        const __m512 scv = scale_quad16_f32(                                                       \
            (S0L) * (XD0), (S0H) * (XD0), (S1L) * (XD1), (S1H) * (XD1), qperm);                    \
        (ACC) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p32), scv, (ACC));                              \
    } while (0)

#define EMBER_IQ2XS_BROW(BK, DF, A0, A1, A2, A3)                                                   \
    do {                                                                                           \
        const block_iq2_xs& bk = (BK);                                                             \
        const uint8_t sc0 = bk.scales[ib + 0u];                                                    \
        const uint8_t sc1 = bk.scales[ib + 1u];                                                    \
        const uint16_t* q = bk.qs + 4u * ib;                                                       \
        const __m256i idx8 = _mm256_and_si256(                                                     \
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q))), m511);    \
        const __m512i g = _mm512_i32gather_epi64(idx8, iq::k_iq2xs_grid, 8);                       \
        const uint64_t s64 =                                                                       \
            (uint64_t(iq::k_signs_iq2xs[q[0] >> 9]) <<  0) |                                       \
            (uint64_t(iq::k_signs_iq2xs[q[1] >> 9]) <<  8) |                                       \
            (uint64_t(iq::k_signs_iq2xs[q[2] >> 9]) << 16) |                                       \
            (uint64_t(iq::k_signs_iq2xs[q[3] >> 9]) << 24) |                                       \
            (uint64_t(iq::k_signs_iq2xs[q[4] >> 9]) << 32) |                                       \
            (uint64_t(iq::k_signs_iq2xs[q[5] >> 9]) << 40) |                                       \
            (uint64_t(iq::k_signs_iq2xs[q[6] >> 9]) << 48) |                                       \
            (uint64_t(iq::k_signs_iq2xs[q[7] >> 9]) << 56);                                        \
        const __mmask64 sm = __mmask64(s64);                                                       \
        const float s0l = (DF) * (0.5f + float(sc0 & 0x0Fu));                                      \
        const float s0h = (DF) * (0.5f + float(sc0 >> 4));                                         \
        const float s1l = (DF) * (0.5f + float(sc1 & 0x0Fu));                                      \
        const float s1h = (DF) * (0.5f + float(sc1 >> 4));                                         \
        EMBER_IQ2XS_BTOK(g, sm, s0l, s0h, s1l, s1h, xq0, xd00, xd01, (A0));                        \
        EMBER_IQ2XS_BTOK(g, sm, s0l, s0h, s1l, s1h, xq1, xd10, xd11, (A1));                        \
        if constexpr (NT >= 3) { EMBER_IQ2XS_BTOK(g, sm, s0l, s0h, s1l, s1h, xq2, xd20, xd21, (A2)); } \
        if constexpr (NT >= 4) { EMBER_IQ2XS_BTOK(g, sm, s0l, s0h, s1l, s1h, xq3, xd30, xd31, (A3)); } \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const float d0 = h_lut[r0[b].d] * 0.25f, d1 = h_lut[r1[b].d] * 0.25f;
        for (uint32_t ib = 0; ib < 8u; ib += 2u) {
            const uint32_t xb = b * 8u + ib;
            const __m512i xq0 = _mm512_loadu_si512(xas[0]->q8.data() + size_t(xb) * 32u);
            const float xd00 = xas[0]->d32[xb], xd01 = xas[0]->d32[xb + 1u];
            const __m512i xq1 = _mm512_loadu_si512(xas[1]->q8.data() + size_t(xb) * 32u);
            const float xd10 = xas[1]->d32[xb], xd11 = xas[1]->d32[xb + 1u];
            __m512i xq2 = zero, xq3 = zero;
            float xd20 = 0.0f, xd21 = 0.0f, xd30 = 0.0f, xd31 = 0.0f;
            if constexpr (NT >= 3) {
                xq2 = _mm512_loadu_si512(xas[2]->q8.data() + size_t(xb) * 32u);
                xd20 = xas[2]->d32[xb]; xd21 = xas[2]->d32[xb + 1u];
            }
            if constexpr (NT >= 4) {
                xq3 = _mm512_loadu_si512(xas[3]->q8.data() + size_t(xb) * 32u);
                xd30 = xas[3]->d32[xb]; xd31 = xas[3]->d32[xb + 1u];
            }
            EMBER_IQ2XS_BROW(r0[b], d0, a00, a01, a02, a03);
            EMBER_IQ2XS_BROW(r1[b], d1, a10, a11, a12, a13);
        }
    }
#undef EMBER_IQ2XS_BROW
#undef EMBER_IQ2XS_BTOK

    out[0][0] = _mm512_reduce_add_ps(a00); out[0][1] = _mm512_reduce_add_ps(a10);
    out[1][0] = _mm512_reduce_add_ps(a01); out[1][1] = _mm512_reduce_add_ps(a11);
    if constexpr (NT >= 3) { out[2][0] = _mm512_reduce_add_ps(a02); out[2][1] = _mm512_reduce_add_ps(a12); }
    if constexpr (NT >= 4) { out[3][0] = _mm512_reduce_add_ps(a03); out[3][1] = _mm512_reduce_add_ps(a13); }
}

template <int NT>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
void iq1_s_dot2_batch_avx512(const uint8_t* w0, const uint8_t* w1,
                             uint32_t K, const QuantAct* const xas[4], float out[4][2]) {
    const auto* r0 = reinterpret_cast<const block_iq1_s*>(w0);
    const auto* r1 = reinterpret_cast<const block_iq1_s*>(w1);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ones8 = _mm512_set1_epi8(1);
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
    float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
    float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;

#define EMBER_IQ1S_BROW(BK, DF, A0, A1, A2, A3, S0, S1, S2, S3)                                    \
    do {                                                                                           \
        const block_iq1_s& bk = (BK);                                                              \
        const uint32_t qh0 = bk.qh[ib + 0u];                                                       \
        const uint32_t qh1 = bk.qh[ib + 1u];                                                       \
        const uint8_t* qs = bk.qs + 4u * ib;                                                       \
        const __m256i idx8 = _mm256_setr_epi32(                                                    \
            int(qs[0] | ((qh0 << 8) & 0x700u)), int(qs[1] | ((qh0 << 5) & 0x700u)),                \
            int(qs[2] | ((qh0 << 2) & 0x700u)), int(qs[3] | ((qh0 >> 1) & 0x700u)),                \
            int(qs[4] | ((qh1 << 8) & 0x700u)), int(qs[5] | ((qh1 << 5) & 0x700u)),                \
            int(qs[6] | ((qh1 << 2) & 0x700u)), int(qs[7] | ((qh1 >> 1) & 0x700u)));               \
        const __m512i g_u8 = _mm512_add_epi8(                                                      \
            _mm512_i32gather_epi64(idx8, iq::k_iq1s_grid, 8), ones8);                              \
        const float dl0 = (DF) * float(2u * ((qh0 >> 12) & 7u) + 1u);                              \
        const float dl1 = (DF) * float(2u * ((qh1 >> 12) & 7u) + 1u);                              \
        const float dlm0 = dl0 * ((qh0 & 0x8000u) ? -1.125f : -0.875f);                            \
        const float dlm1 = dl1 * ((qh1 & 0x8000u) ? -1.125f : -0.875f);                            \
        (A0) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, g_u8, xq0)),           \
                               scale_pair32_f32(dl0 * xd00, dl1 * xd01), (A0));                    \
        (S0) += dlm0 * xms00 + dlm1 * xms01;                                                       \
        (A1) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, g_u8, xq1)),           \
                               scale_pair32_f32(dl0 * xd10, dl1 * xd11), (A1));                    \
        (S1) += dlm0 * xms10 + dlm1 * xms11;                                                       \
        if constexpr (NT >= 3) {                                                                   \
            (A2) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, g_u8, xq2)),       \
                                   scale_pair32_f32(dl0 * xd20, dl1 * xd21), (A2));                \
            (S2) += dlm0 * xms20 + dlm1 * xms21;                                                   \
        }                                                                                          \
        if constexpr (NT >= 4) {                                                                   \
            (A3) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, g_u8, xq3)),       \
                                   scale_pair32_f32(dl0 * xd30, dl1 * xd31), (A3));                \
            (S3) += dlm0 * xms30 + dlm1 * xms31;                                                   \
        }                                                                                          \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const float d0 = h_lut[r0[b].d], d1 = h_lut[r1[b].d];
        for (uint32_t ib = 0; ib < 8u; ib += 2u) {
            const uint32_t xb = b * 8u + ib;
            const __m512i xq0 = _mm512_loadu_si512(xas[0]->q8.data() + size_t(xb) * 32u);
            const float xd00 = xas[0]->d32[xb], xd01 = xas[0]->d32[xb + 1u];
            const float xms00 = xd00 * float(xas[0]->sum32[xb]);
            const float xms01 = xd01 * float(xas[0]->sum32[xb + 1u]);

            const __m512i xq1 = _mm512_loadu_si512(xas[1]->q8.data() + size_t(xb) * 32u);
            const float xd10 = xas[1]->d32[xb], xd11 = xas[1]->d32[xb + 1u];
            const float xms10 = xd10 * float(xas[1]->sum32[xb]);
            const float xms11 = xd11 * float(xas[1]->sum32[xb + 1u]);

            __m512i xq2 = zero, xq3 = zero;
            float xd20 = 0.0f, xd21 = 0.0f, xms20 = 0.0f, xms21 = 0.0f;
            float xd30 = 0.0f, xd31 = 0.0f, xms30 = 0.0f, xms31 = 0.0f;
            if constexpr (NT >= 3) {
                xq2 = _mm512_loadu_si512(xas[2]->q8.data() + size_t(xb) * 32u);
                xd20 = xas[2]->d32[xb]; xd21 = xas[2]->d32[xb + 1u];
                xms20 = xd20 * float(xas[2]->sum32[xb]);
                xms21 = xd21 * float(xas[2]->sum32[xb + 1u]);
            }
            if constexpr (NT >= 4) {
                xq3 = _mm512_loadu_si512(xas[3]->q8.data() + size_t(xb) * 32u);
                xd30 = xas[3]->d32[xb]; xd31 = xas[3]->d32[xb + 1u];
                xms30 = xd30 * float(xas[3]->sum32[xb]);
                xms31 = xd31 * float(xas[3]->sum32[xb + 1u]);
            }
            EMBER_IQ1S_BROW(r0[b], d0, a00, a01, a02, a03, s00, s01, s02, s03);
            EMBER_IQ1S_BROW(r1[b], d1, a10, a11, a12, a13, s10, s11, s12, s13);
        }
    }
#undef EMBER_IQ1S_BROW

    out[0][0] = _mm512_reduce_add_ps(a00) + s00; out[0][1] = _mm512_reduce_add_ps(a10) + s10;
    out[1][0] = _mm512_reduce_add_ps(a01) + s01; out[1][1] = _mm512_reduce_add_ps(a11) + s11;
    if constexpr (NT >= 3) { out[2][0] = _mm512_reduce_add_ps(a02) + s02; out[2][1] = _mm512_reduce_add_ps(a12) + s12; }
    if constexpr (NT >= 4) { out[3][0] = _mm512_reduce_add_ps(a03) + s03; out[3][1] = _mm512_reduce_add_ps(a13) + s13; }
}

template <int NT>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
void iq1_m_dot2_batch_avx512(const uint8_t* w0, const uint8_t* w1,
                             uint32_t K, const QuantAct* const xas[4], float out[4][2]) {
    const auto* r0 = reinterpret_cast<const block_iq1_m*>(w0);
    const auto* r1 = reinterpret_cast<const block_iq1_m*>(w1);
    const uint32_t nb = K / 256u;
    const float* h_lut = luts().fp16_f32;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i c08_8 = _mm512_set1_epi8(8);
    const __m512i c10_8 = _mm512_set1_epi8(10);
    const __m512i qperm = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
    float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
    float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;

#define EMBER_IQ1M_BROW(BK, DF, A0, A1, A2, A3, S0, S1, S2, S3)                                    \
    do {                                                                                           \
        const block_iq1_m& bk = (BK);                                                              \
        uint16_t scw = 0;                                                                          \
        std::memcpy(&scw, bk.scales + 2u * (ib >> 1), 2);                                          \
        const float dl0 = (DF) * float(2u * ((scw >> 0) & 7u) + 1u);                               \
        const float dl1 = (DF) * float(2u * ((scw >> 3) & 7u) + 1u);                               \
        const float dl2 = (DF) * float(2u * ((scw >> 6) & 7u) + 1u);                               \
        const float dl3 = (DF) * float(2u * ((scw >> 9) & 7u) + 1u);                               \
        const uint8_t* qs = bk.qs + 4u * ib;                                                       \
        const uint32_t h0 = bk.qh[2u * ib + 0u];                                                   \
        const uint32_t h1 = bk.qh[2u * ib + 1u];                                                   \
        const uint32_t h2 = bk.qh[2u * ib + 2u];                                                   \
        const uint32_t h3 = bk.qh[2u * ib + 3u];                                                   \
        const __m256i idx8 = _mm256_setr_epi32(                                                    \
            int(qs[0] | ((h0 << 8) & 0x700u)), int(qs[1] | ((h0 << 4) & 0x700u)),                  \
            int(qs[2] | ((h1 << 8) & 0x700u)), int(qs[3] | ((h1 << 4) & 0x700u)),                  \
            int(qs[4] | ((h2 << 8) & 0x700u)), int(qs[5] | ((h2 << 4) & 0x700u)),                  \
            int(qs[6] | ((h3 << 8) & 0x700u)), int(qs[7] | ((h3 << 4) & 0x700u)));                 \
        const __m512i g = _mm512_i32gather_epi64(idx8, iq::k_iq1s_grid, 8);                        \
        const __m512i g2 = _mm512_add_epi8(g, g);                                                  \
        const __m512i g4 = _mm512_add_epi8(g2, g2);                                                \
        const __m512i g8 = _mm512_add_epi8(g4, g4);                                                \
        const uint32_t m8 =                                                                        \
            ((h0 >> 3) & 1u)        | (((h0 >> 7) & 1u) << 1) |                                    \
            (((h1 >> 3) & 1u) << 2) | (((h1 >> 7) & 1u) << 3) |                                    \
            (((h2 >> 3) & 1u) << 4) | (((h2 >> 7) & 1u) << 5) |                                    \
            (((h3 >> 3) & 1u) << 6) | (((h3 >> 7) & 1u) << 7);                                     \
        const __m512i w_u8 = _mm512_add_epi8(                                                      \
            g8, _mm512_mask_blend_epi64(static_cast<__mmask8>(m8), c10_8, c08_8));                 \
        (A0) = _mm512_fmadd_ps(                                                                    \
            _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w_u8, xq0)),                              \
            scale_quad16_f32(dl0 * xd00, dl1 * xd00, dl2 * xd01, dl3 * xd01, qperm), (A0));        \
        (S0) += -9.0f * (dl0 * xms00 + dl1 * xms01 + dl2 * xms02 + dl3 * xms03);                   \
        (A1) = _mm512_fmadd_ps(                                                                    \
            _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w_u8, xq1)),                              \
            scale_quad16_f32(dl0 * xd10, dl1 * xd10, dl2 * xd11, dl3 * xd11, qperm), (A1));        \
        (S1) += -9.0f * (dl0 * xms10 + dl1 * xms11 + dl2 * xms12 + dl3 * xms13);                   \
        if constexpr (NT >= 3) {                                                                   \
            (A2) = _mm512_fmadd_ps(                                                                \
                _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w_u8, xq2)),                          \
                scale_quad16_f32(dl0 * xd20, dl1 * xd20, dl2 * xd21, dl3 * xd21, qperm), (A2));    \
            (S2) += -9.0f * (dl0 * xms20 + dl1 * xms21 + dl2 * xms22 + dl3 * xms23);               \
        }                                                                                          \
        if constexpr (NT >= 4) {                                                                   \
            (A3) = _mm512_fmadd_ps(                                                                \
                _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w_u8, xq3)),                          \
                scale_quad16_f32(dl0 * xd30, dl1 * xd30, dl2 * xd31, dl3 * xd31, qperm), (A3));    \
            (S3) += -9.0f * (dl0 * xms30 + dl1 * xms31 + dl2 * xms32 + dl3 * xms33);               \
        }                                                                                          \
    } while (0)

    for (uint32_t b = 0; b < nb; ++b) {
        const float d0 = h_lut[iq1m_scale_bits(r0[b].scales)] * 0.125f;
        const float d1 = h_lut[iq1m_scale_bits(r1[b].scales)] * 0.125f;
        for (uint32_t ib = 0; ib < 8u; ib += 2u) {
            const uint32_t xb = b * 8u + ib;
            const uint32_t j16 = xb * 2u;

            const __m512i xq0 = _mm512_loadu_si512(xas[0]->q8.data() + size_t(xb) * 32u);
            const float xd00 = xas[0]->d32[xb], xd01 = xas[0]->d32[xb + 1u];
            const float xms00 = xd00 * float(xas[0]->sum16[j16 + 0u]);
            const float xms01 = xd00 * float(xas[0]->sum16[j16 + 1u]);
            const float xms02 = xd01 * float(xas[0]->sum16[j16 + 2u]);
            const float xms03 = xd01 * float(xas[0]->sum16[j16 + 3u]);

            const __m512i xq1 = _mm512_loadu_si512(xas[1]->q8.data() + size_t(xb) * 32u);
            const float xd10 = xas[1]->d32[xb], xd11 = xas[1]->d32[xb + 1u];
            const float xms10 = xd10 * float(xas[1]->sum16[j16 + 0u]);
            const float xms11 = xd10 * float(xas[1]->sum16[j16 + 1u]);
            const float xms12 = xd11 * float(xas[1]->sum16[j16 + 2u]);
            const float xms13 = xd11 * float(xas[1]->sum16[j16 + 3u]);

            __m512i xq2 = zero, xq3 = zero;
            float xd20 = 0.0f, xd21 = 0.0f, xms20 = 0.0f, xms21 = 0.0f, xms22 = 0.0f, xms23 = 0.0f;
            float xd30 = 0.0f, xd31 = 0.0f, xms30 = 0.0f, xms31 = 0.0f, xms32 = 0.0f, xms33 = 0.0f;
            if constexpr (NT >= 3) {
                xq2 = _mm512_loadu_si512(xas[2]->q8.data() + size_t(xb) * 32u);
                xd20 = xas[2]->d32[xb]; xd21 = xas[2]->d32[xb + 1u];
                xms20 = xd20 * float(xas[2]->sum16[j16 + 0u]);
                xms21 = xd20 * float(xas[2]->sum16[j16 + 1u]);
                xms22 = xd21 * float(xas[2]->sum16[j16 + 2u]);
                xms23 = xd21 * float(xas[2]->sum16[j16 + 3u]);
            }
            if constexpr (NT >= 4) {
                xq3 = _mm512_loadu_si512(xas[3]->q8.data() + size_t(xb) * 32u);
                xd30 = xas[3]->d32[xb]; xd31 = xas[3]->d32[xb + 1u];
                xms30 = xd30 * float(xas[3]->sum16[j16 + 0u]);
                xms31 = xd30 * float(xas[3]->sum16[j16 + 1u]);
                xms32 = xd31 * float(xas[3]->sum16[j16 + 2u]);
                xms33 = xd31 * float(xas[3]->sum16[j16 + 3u]);
            }
            EMBER_IQ1M_BROW(r0[b], d0, a00, a01, a02, a03, s00, s01, s02, s03);
            EMBER_IQ1M_BROW(r1[b], d1, a10, a11, a12, a13, s10, s11, s12, s13);
        }
    }
#undef EMBER_IQ1M_BROW

    out[0][0] = _mm512_reduce_add_ps(a00) + s00; out[0][1] = _mm512_reduce_add_ps(a10) + s10;
    out[1][0] = _mm512_reduce_add_ps(a01) + s01; out[1][1] = _mm512_reduce_add_ps(a11) + s11;
    if constexpr (NT >= 3) { out[2][0] = _mm512_reduce_add_ps(a02) + s02; out[2][1] = _mm512_reduce_add_ps(a12) + s12; }
    if constexpr (NT >= 4) { out[3][0] = _mm512_reduce_add_ps(a03) + s03; out[3][1] = _mm512_reduce_add_ps(a13) + s13; }
}

template <int NT>
__attribute__((target("avx512f,fma")))
void f32_dot2_batch_avx512(const uint8_t* w0, const uint8_t* w1,
                           uint32_t K, const QuantAct* const xas[4], float out[4][2]) {
    const auto* r0 = reinterpret_cast<const float*>(w0);
    const auto* r1 = reinterpret_cast<const float*>(w1);
    const float* x0 = xas[0]->f32;
    const float* x1 = xas[1]->f32;
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();

    uint32_t k = 0;
    for (; k + 16u <= K; k += 16u) {
        const __m512 wv0 = _mm512_loadu_ps(r0 + k);
        const __m512 wv1 = _mm512_loadu_ps(r1 + k);
        const __m512 xv0 = _mm512_loadu_ps(x0 + k);
        const __m512 xv1 = _mm512_loadu_ps(x1 + k);
        a00 = _mm512_fmadd_ps(wv0, xv0, a00);
        a10 = _mm512_fmadd_ps(wv1, xv0, a10);
        a01 = _mm512_fmadd_ps(wv0, xv1, a01);
        a11 = _mm512_fmadd_ps(wv1, xv1, a11);
        if constexpr (NT >= 3) {
            const __m512 xv2 = _mm512_loadu_ps(xas[2]->f32 + k);
            a02 = _mm512_fmadd_ps(wv0, xv2, a02);
            a12 = _mm512_fmadd_ps(wv1, xv2, a12);
        }
        if constexpr (NT >= 4) {
            const __m512 xv3 = _mm512_loadu_ps(xas[3]->f32 + k);
            a03 = _mm512_fmadd_ps(wv0, xv3, a03);
            a13 = _mm512_fmadd_ps(wv1, xv3, a13);
        }
    }
    out[0][0] = hsum512_ps(a00); out[0][1] = hsum512_ps(a10);
    out[1][0] = hsum512_ps(a01); out[1][1] = hsum512_ps(a11);
    if constexpr (NT >= 3) { out[2][0] = hsum512_ps(a02); out[2][1] = hsum512_ps(a12); }
    if constexpr (NT >= 4) { out[3][0] = hsum512_ps(a03); out[3][1] = hsum512_ps(a13); }
    for (; k < K; ++k) {
        const float fw0 = r0[k], fw1 = r1[k];
        for (int t = 0; t < NT; ++t) {
            const float xk = xas[t]->f32[k];
            out[t][0] += fw0 * xk;
            out[t][1] += fw1 * xk;
        }
    }
}

template <int NT>
__attribute__((target("avx512f,fma")))
void f16_dot2_batch_avx512(const uint8_t* w0, const uint8_t* w1,
                           uint32_t K, const QuantAct* const xas[4], float out[4][2]) {
    const auto* r0 = reinterpret_cast<const uint16_t*>(w0);
    const auto* r1 = reinterpret_cast<const uint16_t*>(w1);
    const float* x0 = xas[0]->f32;
    const float* x1 = xas[1]->f32;
    const float* h_lut = luts().fp16_f32;
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();

    uint32_t k = 0;
    for (; k + 16u <= K; k += 16u) {
        const __m512 wv0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + k)));
        const __m512 wv1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + k)));
        const __m512 xv0 = _mm512_loadu_ps(x0 + k);
        const __m512 xv1 = _mm512_loadu_ps(x1 + k);
        a00 = _mm512_fmadd_ps(wv0, xv0, a00);
        a10 = _mm512_fmadd_ps(wv1, xv0, a10);
        a01 = _mm512_fmadd_ps(wv0, xv1, a01);
        a11 = _mm512_fmadd_ps(wv1, xv1, a11);
        if constexpr (NT >= 3) {
            const __m512 xv2 = _mm512_loadu_ps(xas[2]->f32 + k);
            a02 = _mm512_fmadd_ps(wv0, xv2, a02);
            a12 = _mm512_fmadd_ps(wv1, xv2, a12);
        }
        if constexpr (NT >= 4) {
            const __m512 xv3 = _mm512_loadu_ps(xas[3]->f32 + k);
            a03 = _mm512_fmadd_ps(wv0, xv3, a03);
            a13 = _mm512_fmadd_ps(wv1, xv3, a13);
        }
    }
    out[0][0] = hsum512_ps(a00); out[0][1] = hsum512_ps(a10);
    out[1][0] = hsum512_ps(a01); out[1][1] = hsum512_ps(a11);
    if constexpr (NT >= 3) { out[2][0] = hsum512_ps(a02); out[2][1] = hsum512_ps(a12); }
    if constexpr (NT >= 4) { out[3][0] = hsum512_ps(a03); out[3][1] = hsum512_ps(a13); }
    for (; k < K; ++k) {
        const float fw0 = h_lut[r0[k]], fw1 = h_lut[r1[k]];
        for (int t = 0; t < NT; ++t) {
            const float xk = xas[t]->f32[k];
            out[t][0] += fw0 * xk;
            out[t][1] += fw1 * xk;
        }
    }
}

template <int NT>
__attribute__((target("avx512f,fma")))
void bf16_dot2_batch_avx512(const uint8_t* w0, const uint8_t* w1,
                            uint32_t K, const QuantAct* const xas[4], float out[4][2]) {
    const auto* r0 = reinterpret_cast<const uint16_t*>(w0);
    const auto* r1 = reinterpret_cast<const uint16_t*>(w1);
    const float* x0 = xas[0]->f32;
    const float* x1 = xas[1]->f32;
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();

    uint32_t k = 0;
    for (; k + 16u <= K; k += 16u) {
        const __m512 wv0 = bf16x16_to_f32_avx512(r0 + k);
        const __m512 wv1 = bf16x16_to_f32_avx512(r1 + k);
        const __m512 xv0 = _mm512_loadu_ps(x0 + k);
        const __m512 xv1 = _mm512_loadu_ps(x1 + k);
        a00 = _mm512_fmadd_ps(wv0, xv0, a00);
        a10 = _mm512_fmadd_ps(wv1, xv0, a10);
        a01 = _mm512_fmadd_ps(wv0, xv1, a01);
        a11 = _mm512_fmadd_ps(wv1, xv1, a11);
        if constexpr (NT >= 3) {
            const __m512 xv2 = _mm512_loadu_ps(xas[2]->f32 + k);
            a02 = _mm512_fmadd_ps(wv0, xv2, a02);
            a12 = _mm512_fmadd_ps(wv1, xv2, a12);
        }
        if constexpr (NT >= 4) {
            const __m512 xv3 = _mm512_loadu_ps(xas[3]->f32 + k);
            a03 = _mm512_fmadd_ps(wv0, xv3, a03);
            a13 = _mm512_fmadd_ps(wv1, xv3, a13);
        }
    }
    out[0][0] = hsum512_ps(a00); out[0][1] = hsum512_ps(a10);
    out[1][0] = hsum512_ps(a01); out[1][1] = hsum512_ps(a11);
    if constexpr (NT >= 3) { out[2][0] = hsum512_ps(a02); out[2][1] = hsum512_ps(a12); }
    if constexpr (NT >= 4) { out[3][0] = hsum512_ps(a03); out[3][1] = hsum512_ps(a13); }
    for (; k < K; ++k) {
        const float fw0 = bf16_to_fp32(r0[k]), fw1 = bf16_to_fp32(r1[k]);
        for (int t = 0; t < NT; ++t) {
            const float xk = xas[t]->f32[k];
            out[t][0] += fw0 * xk;
            out[t][1] += fw1 * xk;
        }
    }
}

template <int NT>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
void bf16_dot2_batch_avx512_bf16(const uint8_t* w0, const uint8_t* w1,
                                 uint32_t K, const QuantAct* const xas[4], float out[4][2]) {
    const auto* r0 = reinterpret_cast<const uint16_t*>(w0);
    const auto* r1 = reinterpret_cast<const uint16_t*>(w1);
    const uint16_t* xb0 = xas[0]->bf16.data();
    const uint16_t* xb1 = xas[1]->bf16.data();
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();

    uint32_t k = 0;
    for (; k + 32u <= K; k += 32u) {
        const __m512bh wv0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(r0 + k));
        const __m512bh wv1 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(r1 + k));
        const __m512bh xv0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb0 + k));
        const __m512bh xv1 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb1 + k));
        a00 = _mm512_dpbf16_ps(a00, wv0, xv0);
        a10 = _mm512_dpbf16_ps(a10, wv1, xv0);
        a01 = _mm512_dpbf16_ps(a01, wv0, xv1);
        a11 = _mm512_dpbf16_ps(a11, wv1, xv1);
        if constexpr (NT >= 3) {
            const __m512bh xv2 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xas[2]->bf16.data() + k));
            a02 = _mm512_dpbf16_ps(a02, wv0, xv2);
            a12 = _mm512_dpbf16_ps(a12, wv1, xv2);
        }
        if constexpr (NT >= 4) {
            const __m512bh xv3 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xas[3]->bf16.data() + k));
            a03 = _mm512_dpbf16_ps(a03, wv0, xv3);
            a13 = _mm512_dpbf16_ps(a13, wv1, xv3);
        }
    }
    out[0][0] = hsum512_ps(a00); out[0][1] = hsum512_ps(a10);
    out[1][0] = hsum512_ps(a01); out[1][1] = hsum512_ps(a11);
    if constexpr (NT >= 3) { out[2][0] = hsum512_ps(a02); out[2][1] = hsum512_ps(a12); }
    if constexpr (NT >= 4) { out[3][0] = hsum512_ps(a03); out[3][1] = hsum512_ps(a13); }
    for (; k < K; ++k) {
        const float fw0 = bf16_to_fp32(r0[k]), fw1 = bf16_to_fp32(r1[k]);
        for (int t = 0; t < NT; ++t) {
            const float xk = xas[t]->f32[k];
            out[t][0] += fw0 * xk;
            out[t][1] += fw1 * xk;
        }
    }
}
// ---------------------------------------------------------------------------

__attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
float f8_e4m3_row_avx512_bf16(const uint8_t* w, uint32_t K, const QuantAct& xa,
                              const float* side_row, uint32_t side_bk) {
    const uint16_t* blut = luts().fp8_e4m3_bf16;
    const float* flut = luts().fp8_e4m3;
    const uint16_t* xb = xa.bf16.data();
    const uint32_t n_bk = (side_row && side_bk > 0u) ? ((K + side_bk - 1u) / side_bk) : 1u;
    const uint32_t span = (side_row && side_bk > 0u) ? side_bk : K;
    float total = 0.0f;
    alignas(64) uint16_t wtmp[32];
    const F8Simd& fs = f8simd();
    const bool simd = fs.avx512_ok;
    const __m512i sub_tab = _mm512_load_si512(fs.sub_bf16);
    for (uint32_t kb = 0; kb < n_bk; ++kb) {
        const uint32_t k0 = kb * span;
        const uint32_t k1 = std::min(K, k0 + span);
        __m512 acc = _mm512_setzero_ps();
        uint32_t k = k0;
        if (simd) {
            for (; k + 32u <= k1; k += 32u) {
                const __m512bh wv = reinterpret_cast<__m512bh>(fp8x32_to_bf16_avx512(w + k, sub_tab));
                const __m512bh xv = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb + k));
                acc = _mm512_dpbf16_ps(acc, wv, xv);
            }
        }
        for (; k + 32u <= k1; k += 32u) {
            for (uint32_t j = 0; j < 32u; ++j) wtmp[j] = blut[w[k + j]];
            __m512bh wv = reinterpret_cast<__m512bh>(_mm512_load_si512(wtmp));
            __m512bh xv = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb + k));
            acc = _mm512_dpbf16_ps(acc, wv, xv);
        }
        float sum = hsum512_ps(acc);
        for (; k < k1; ++k) sum += flut[w[k]] * xa.f32[k];
        if (side_row && side_bk > 0u) sum *= side_row[kb];
        total += sum;
    }
    if (side_row && side_bk == 0u) total *= side_row[0];
    return total;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
void f8_e4m3_dot4_avx512_bf16(const uint8_t* w0, const uint8_t* w1,
                              const uint8_t* w2, const uint8_t* w3,
                              uint32_t K, const QuantAct& xa,
                              const float* const srows[4], uint32_t side_bk,
                              float out[4]) {
    const uint16_t* blut = luts().fp8_e4m3_bf16;
    const float* flut = luts().fp8_e4m3;
    const uint16_t* xb = xa.bf16.data();
    const bool use_2d = (srows[0] != nullptr && side_bk > 0u);
    const uint32_t n_bk = use_2d ? ((K + side_bk - 1u) / side_bk) : 1u;
    const uint32_t span = use_2d ? side_bk : K;
    const F8Simd& fs = f8simd();
    const bool simd = fs.avx512_ok;
    const __m512i sub_tab = _mm512_load_si512(fs.sub_bf16);
    alignas(64) uint16_t wtmp[32];

    __m512 tot0 = _mm512_setzero_ps(), tot1 = _mm512_setzero_ps();
    __m512 tot2 = _mm512_setzero_ps(), tot3 = _mm512_setzero_ps();
    float tail0 = 0.0f, tail1 = 0.0f, tail2 = 0.0f, tail3 = 0.0f;

    for (uint32_t kb = 0; kb < n_bk; ++kb) {
        const uint32_t k0 = kb * span;
        const uint32_t k1 = std::min(K, k0 + span);
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
        uint32_t k = k0;
        if (simd) {
            for (; k + 32u <= k1; k += 32u) {
                const __m512bh xv = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb + k));
                acc0 = _mm512_dpbf16_ps(acc0, reinterpret_cast<__m512bh>(fp8x32_to_bf16_avx512(w0 + k, sub_tab)), xv);
                acc1 = _mm512_dpbf16_ps(acc1, reinterpret_cast<__m512bh>(fp8x32_to_bf16_avx512(w1 + k, sub_tab)), xv);
                acc2 = _mm512_dpbf16_ps(acc2, reinterpret_cast<__m512bh>(fp8x32_to_bf16_avx512(w2 + k, sub_tab)), xv);
                acc3 = _mm512_dpbf16_ps(acc3, reinterpret_cast<__m512bh>(fp8x32_to_bf16_avx512(w3 + k, sub_tab)), xv);
            }
        }
        for (; k + 32u <= k1; k += 32u) {
            const __m512bh xv = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb + k));
            for (uint32_t j = 0; j < 32u; ++j) wtmp[j] = blut[w0[k + j]];
            acc0 = _mm512_dpbf16_ps(acc0, reinterpret_cast<__m512bh>(_mm512_load_si512(wtmp)), xv);
            for (uint32_t j = 0; j < 32u; ++j) wtmp[j] = blut[w1[k + j]];
            acc1 = _mm512_dpbf16_ps(acc1, reinterpret_cast<__m512bh>(_mm512_load_si512(wtmp)), xv);
            for (uint32_t j = 0; j < 32u; ++j) wtmp[j] = blut[w2[k + j]];
            acc2 = _mm512_dpbf16_ps(acc2, reinterpret_cast<__m512bh>(_mm512_load_si512(wtmp)), xv);
            for (uint32_t j = 0; j < 32u; ++j) wtmp[j] = blut[w3[k + j]];
            acc3 = _mm512_dpbf16_ps(acc3, reinterpret_cast<__m512bh>(_mm512_load_si512(wtmp)), xv);
        }
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        for (; k < k1; ++k) {
            const float xk = xa.f32[k];
            t0 += flut[w0[k]] * xk;
            t1 += flut[w1[k]] * xk;
            t2 += flut[w2[k]] * xk;
            t3 += flut[w3[k]] * xk;
        }
        if (use_2d) {
            const float s0 = srows[0][kb];
            const float s1 = srows[1][kb];
            const float s2 = srows[2][kb];
            const float s3 = srows[3][kb];
            tot0 = _mm512_fmadd_ps(acc0, _mm512_set1_ps(s0), tot0);
            tot1 = _mm512_fmadd_ps(acc1, _mm512_set1_ps(s1), tot1);
            tot2 = _mm512_fmadd_ps(acc2, _mm512_set1_ps(s2), tot2);
            tot3 = _mm512_fmadd_ps(acc3, _mm512_set1_ps(s3), tot3);
            tail0 += t0 * s0;
            tail1 += t1 * s1;
            tail2 += t2 * s2;
            tail3 += t3 * s3;
        } else {
            tot0 = acc0;
            tot1 = acc1;
            tot2 = acc2;
            tot3 = acc3;
            tail0 = t0;
            tail1 = t1;
            tail2 = t2;
            tail3 = t3;
        }
    }
    const float sc = (!use_2d && srows[0] != nullptr) ? srows[0][0] : 1.0f;
    out[0] = (hsum512_ps(tot0) + tail0) * sc;
    out[1] = (hsum512_ps(tot1) + tail1) * sc;
    out[2] = (hsum512_ps(tot2) + tail2) * sc;
    out[3] = (hsum512_ps(tot3) + tail3) * sc;
}

template <int NT>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
void f8_e4m3_dot2_batch_avx512_bf16(const uint8_t* w0, const uint8_t* w1,
                                    uint32_t K, const QuantAct* const xas[4],
                                    const float* srow0, const float* srow1,
                                    uint32_t side_bk, float out[4][2]) {
    const uint16_t* blut = luts().fp8_e4m3_bf16;
    const float* flut = luts().fp8_e4m3;
    const uint16_t* xb0 = xas[0]->bf16.data();
    const uint16_t* xb1 = xas[1]->bf16.data();
    const uint16_t* xb2 = (NT >= 3) ? xas[2]->bf16.data() : nullptr;
    const uint16_t* xb3 = (NT >= 4) ? xas[3]->bf16.data() : nullptr;
    const bool use_2d = (srow0 != nullptr && side_bk > 0u);
    const uint32_t n_bk = use_2d ? ((K + side_bk - 1u) / side_bk) : 1u;
    const uint32_t span = use_2d ? side_bk : K;
    const F8Simd& fs = f8simd();
    const bool simd = fs.avx512_ok;
    const __m512i sub_tab = _mm512_load_si512(fs.sub_bf16);
    const __m512bh zbh = reinterpret_cast<__m512bh>(_mm512_setzero_si512());
    alignas(64) uint16_t wtmp[32];

    __m512 t00 = _mm512_setzero_ps(), t01 = _mm512_setzero_ps(), t02 = _mm512_setzero_ps(), t03 = _mm512_setzero_ps();
    __m512 t10 = _mm512_setzero_ps(), t11 = _mm512_setzero_ps(), t12 = _mm512_setzero_ps(), t13 = _mm512_setzero_ps();
    float tail_tot[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};

    for (uint32_t kb = 0; kb < n_bk; ++kb) {
        const uint32_t k0 = kb * span;
        const uint32_t k1 = std::min(K, k0 + span);
        __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
        __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
        uint32_t k = k0;
        if (simd) {
            for (; k + 32u <= k1; k += 32u) {
                const __m512bh xv0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb0 + k));
                const __m512bh xv1 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb1 + k));
                __m512bh xv2 = zbh, xv3 = zbh;
                if constexpr (NT >= 3) xv2 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb2 + k));
                if constexpr (NT >= 4) xv3 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb3 + k));

                const __m512bh wv0 = reinterpret_cast<__m512bh>(fp8x32_to_bf16_avx512(w0 + k, sub_tab));
                a00 = _mm512_dpbf16_ps(a00, wv0, xv0);
                a01 = _mm512_dpbf16_ps(a01, wv0, xv1);
                if constexpr (NT >= 3) a02 = _mm512_dpbf16_ps(a02, wv0, xv2);
                if constexpr (NT >= 4) a03 = _mm512_dpbf16_ps(a03, wv0, xv3);

                const __m512bh wv1 = reinterpret_cast<__m512bh>(fp8x32_to_bf16_avx512(w1 + k, sub_tab));
                a10 = _mm512_dpbf16_ps(a10, wv1, xv0);
                a11 = _mm512_dpbf16_ps(a11, wv1, xv1);
                if constexpr (NT >= 3) a12 = _mm512_dpbf16_ps(a12, wv1, xv2);
                if constexpr (NT >= 4) a13 = _mm512_dpbf16_ps(a13, wv1, xv3);
            }
        }
        for (; k + 32u <= k1; k += 32u) {
            const __m512bh xv0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb0 + k));
            const __m512bh xv1 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb1 + k));
            __m512bh xv2 = zbh, xv3 = zbh;
            if constexpr (NT >= 3) xv2 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb2 + k));
            if constexpr (NT >= 4) xv3 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb3 + k));

            for (uint32_t j = 0; j < 32u; ++j) wtmp[j] = blut[w0[k + j]];
            const __m512bh wv0 = reinterpret_cast<__m512bh>(_mm512_load_si512(wtmp));
            a00 = _mm512_dpbf16_ps(a00, wv0, xv0);
            a01 = _mm512_dpbf16_ps(a01, wv0, xv1);
            if constexpr (NT >= 3) a02 = _mm512_dpbf16_ps(a02, wv0, xv2);
            if constexpr (NT >= 4) a03 = _mm512_dpbf16_ps(a03, wv0, xv3);

            for (uint32_t j = 0; j < 32u; ++j) wtmp[j] = blut[w1[k + j]];
            const __m512bh wv1 = reinterpret_cast<__m512bh>(_mm512_load_si512(wtmp));
            a10 = _mm512_dpbf16_ps(a10, wv1, xv0);
            a11 = _mm512_dpbf16_ps(a11, wv1, xv1);
            if constexpr (NT >= 3) a12 = _mm512_dpbf16_ps(a12, wv1, xv2);
            if constexpr (NT >= 4) a13 = _mm512_dpbf16_ps(a13, wv1, xv3);
        }
        if (k < k1) {
            float tl0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float tl1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (; k < k1; ++k) {
                const float fw0 = flut[w0[k]];
                const float fw1 = flut[w1[k]];
                for (int t = 0; t < NT; ++t) {
                    const float xk = xas[t]->f32[k];
                    tl0[t] += fw0 * xk;
                    tl1[t] += fw1 * xk;
                }
            }
            const float ms0 = use_2d ? srow0[kb] : 1.0f;
            const float ms1 = use_2d ? srow1[kb] : 1.0f;
            for (int t = 0; t < NT; ++t) {
                tail_tot[t][0] += tl0[t] * ms0;
                tail_tot[t][1] += tl1[t] * ms1;
            }
        }
        if (use_2d) {
            const __m512 sc0 = _mm512_set1_ps(srow0[kb]);
            const __m512 sc1 = _mm512_set1_ps(srow1[kb]);
            t00 = _mm512_fmadd_ps(a00, sc0, t00);
            t01 = _mm512_fmadd_ps(a01, sc0, t01);
            if constexpr (NT >= 3) t02 = _mm512_fmadd_ps(a02, sc0, t02);
            if constexpr (NT >= 4) t03 = _mm512_fmadd_ps(a03, sc0, t03);
            t10 = _mm512_fmadd_ps(a10, sc1, t10);
            t11 = _mm512_fmadd_ps(a11, sc1, t11);
            if constexpr (NT >= 3) t12 = _mm512_fmadd_ps(a12, sc1, t12);
            if constexpr (NT >= 4) t13 = _mm512_fmadd_ps(a13, sc1, t13);
        } else {
            t00 = a00; t01 = a01;
            if constexpr (NT >= 3) t02 = a02;
            if constexpr (NT >= 4) t03 = a03;
            t10 = a10; t11 = a11;
            if constexpr (NT >= 3) t12 = a12;
            if constexpr (NT >= 4) t13 = a13;
        }
    }

    const float scl0 = (!use_2d && srow0 != nullptr) ? srow0[0] : 1.0f;
    const float scl1 = (!use_2d && srow1 != nullptr) ? srow1[0] : 1.0f;
    out[0][0] = (hsum512_ps(t00) + tail_tot[0][0]) * scl0;
    out[0][1] = (hsum512_ps(t10) + tail_tot[0][1]) * scl1;
    out[1][0] = (hsum512_ps(t01) + tail_tot[1][0]) * scl0;
    out[1][1] = (hsum512_ps(t11) + tail_tot[1][1]) * scl1;
    if constexpr (NT >= 3) {
        out[2][0] = (hsum512_ps(t02) + tail_tot[2][0]) * scl0;
        out[2][1] = (hsum512_ps(t12) + tail_tot[2][1]) * scl1;
    }
    if constexpr (NT >= 4) {
        out[3][0] = (hsum512_ps(t03) + tail_tot[3][0]) * scl0;
        out[3][1] = (hsum512_ps(t13) + tail_tot[3][1]) * scl1;
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,fma")))
inline void fp8x32_to_f32x2_avx512(const uint8_t* src, __m512i sub_tab,
                                   __m512& out_lo, __m512& out_hi) {
    const __m512i bf = fp8x32_to_bf16_avx512(src, sub_tab);
    out_lo = _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(bf)), 16));
    out_hi = _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(bf, 1)), 16));
}

__attribute__((target("avx512f,avx512bw,avx512vl,fma")))
float f8_e4m3_row_avx512_f32(const uint8_t* w, uint32_t K, const QuantAct& xa,
                             const float* side_row, uint32_t side_bk) {
    const float* flut = luts().fp8_e4m3;
    const float* x = xa.f32;
    const uint32_t n_bk = (side_row && side_bk > 0u) ? ((K + side_bk - 1u) / side_bk) : 1u;
    const uint32_t span = (side_row && side_bk > 0u) ? side_bk : K;
    float total = 0.0f;
    alignas(64) float wtmp[16];
    const F8Simd& fs = f8simd();
    const bool simd = fs.avx512_ok;
    const __m512i sub_tab = _mm512_load_si512(fs.sub_bf16);
    for (uint32_t kb = 0; kb < n_bk; ++kb) {
        const uint32_t k0 = kb * span;
        const uint32_t k1 = std::min(K, k0 + span);
        __m512 acc = _mm512_setzero_ps();
        uint32_t k = k0;
        if (simd) {
            for (; k + 32u <= k1; k += 32u) {
                __m512 w_lo, w_hi;
                fp8x32_to_f32x2_avx512(w + k, sub_tab, w_lo, w_hi);
                acc = _mm512_fmadd_ps(w_lo, _mm512_loadu_ps(x + k), acc);
                acc = _mm512_fmadd_ps(w_hi, _mm512_loadu_ps(x + k + 16u), acc);
            }
        }
        for (; k + 16u <= k1; k += 16u) {
            for (uint32_t j = 0; j < 16u; ++j) wtmp[j] = flut[w[k + j]];
            acc = _mm512_fmadd_ps(_mm512_load_ps(wtmp), _mm512_loadu_ps(x + k), acc);
        }
        float sum = hsum512_ps(acc);
        for (; k < k1; ++k) sum += flut[w[k]] * x[k];
        if (side_row && side_bk > 0u) sum *= side_row[kb];
        total += sum;
    }
    if (side_row && side_bk == 0u) total *= side_row[0];
    return total;
}

__attribute__((target("avx512f,avx512bw,avx512vl,fma")))
void f8_e4m3_dot4_avx512_f32(const uint8_t* w0, const uint8_t* w1,
                             const uint8_t* w2, const uint8_t* w3,
                             uint32_t K, const QuantAct& xa,
                             const float* const srows[4], uint32_t side_bk,
                             float out[4]) {
    const float* flut = luts().fp8_e4m3;
    const float* x = xa.f32;
    const bool use_2d = (srows[0] != nullptr && side_bk > 0u);
    const uint32_t n_bk = use_2d ? ((K + side_bk - 1u) / side_bk) : 1u;
    const uint32_t span = use_2d ? side_bk : K;
    const F8Simd& fs = f8simd();
    const bool simd = fs.avx512_ok;
    const __m512i sub_tab = _mm512_load_si512(fs.sub_bf16);
    alignas(64) float wtmp[16];

    __m512 tot0 = _mm512_setzero_ps(), tot1 = _mm512_setzero_ps();
    __m512 tot2 = _mm512_setzero_ps(), tot3 = _mm512_setzero_ps();
    float tail0 = 0.0f, tail1 = 0.0f, tail2 = 0.0f, tail3 = 0.0f;

    for (uint32_t kb = 0; kb < n_bk; ++kb) {
        const uint32_t k0 = kb * span;
        const uint32_t k1 = std::min(K, k0 + span);
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
        uint32_t k = k0;
        if (simd) {
            for (; k + 32u <= k1; k += 32u) {
                const __m512 xv_lo = _mm512_loadu_ps(x + k);
                const __m512 xv_hi = _mm512_loadu_ps(x + k + 16u);
                __m512 wl, wh;
                fp8x32_to_f32x2_avx512(w0 + k, sub_tab, wl, wh);
                acc0 = _mm512_fmadd_ps(wl, xv_lo, acc0);
                acc0 = _mm512_fmadd_ps(wh, xv_hi, acc0);
                fp8x32_to_f32x2_avx512(w1 + k, sub_tab, wl, wh);
                acc1 = _mm512_fmadd_ps(wl, xv_lo, acc1);
                acc1 = _mm512_fmadd_ps(wh, xv_hi, acc1);
                fp8x32_to_f32x2_avx512(w2 + k, sub_tab, wl, wh);
                acc2 = _mm512_fmadd_ps(wl, xv_lo, acc2);
                acc2 = _mm512_fmadd_ps(wh, xv_hi, acc2);
                fp8x32_to_f32x2_avx512(w3 + k, sub_tab, wl, wh);
                acc3 = _mm512_fmadd_ps(wl, xv_lo, acc3);
                acc3 = _mm512_fmadd_ps(wh, xv_hi, acc3);
            }
        }
        for (; k + 16u <= k1; k += 16u) {
            const __m512 xv = _mm512_loadu_ps(x + k);
            for (uint32_t j = 0; j < 16u; ++j) wtmp[j] = flut[w0[k + j]];
            acc0 = _mm512_fmadd_ps(_mm512_load_ps(wtmp), xv, acc0);
            for (uint32_t j = 0; j < 16u; ++j) wtmp[j] = flut[w1[k + j]];
            acc1 = _mm512_fmadd_ps(_mm512_load_ps(wtmp), xv, acc1);
            for (uint32_t j = 0; j < 16u; ++j) wtmp[j] = flut[w2[k + j]];
            acc2 = _mm512_fmadd_ps(_mm512_load_ps(wtmp), xv, acc2);
            for (uint32_t j = 0; j < 16u; ++j) wtmp[j] = flut[w3[k + j]];
            acc3 = _mm512_fmadd_ps(_mm512_load_ps(wtmp), xv, acc3);
        }
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        for (; k < k1; ++k) {
            const float xk = x[k];
            t0 += flut[w0[k]] * xk;
            t1 += flut[w1[k]] * xk;
            t2 += flut[w2[k]] * xk;
            t3 += flut[w3[k]] * xk;
        }
        if (use_2d) {
            const float s0 = srows[0][kb], s1 = srows[1][kb];
            const float s2 = srows[2][kb], s3 = srows[3][kb];
            tot0 = _mm512_fmadd_ps(acc0, _mm512_set1_ps(s0), tot0);
            tot1 = _mm512_fmadd_ps(acc1, _mm512_set1_ps(s1), tot1);
            tot2 = _mm512_fmadd_ps(acc2, _mm512_set1_ps(s2), tot2);
            tot3 = _mm512_fmadd_ps(acc3, _mm512_set1_ps(s3), tot3);
            tail0 += t0 * s0; tail1 += t1 * s1; tail2 += t2 * s2; tail3 += t3 * s3;
        } else {
            tot0 = acc0; tot1 = acc1; tot2 = acc2; tot3 = acc3;
            tail0 = t0; tail1 = t1; tail2 = t2; tail3 = t3;
        }
    }
    const float sc = (!use_2d && srows[0] != nullptr) ? srows[0][0] : 1.0f;
    out[0] = (hsum512_ps(tot0) + tail0) * sc;
    out[1] = (hsum512_ps(tot1) + tail1) * sc;
    out[2] = (hsum512_ps(tot2) + tail2) * sc;
    out[3] = (hsum512_ps(tot3) + tail3) * sc;
}

template <int NT>
__attribute__((target("avx512f,avx512bw,avx512vl,fma")))
void f8_e4m3_dot2_batch_avx512_f32(const uint8_t* w0, const uint8_t* w1,
                                   uint32_t K, const QuantAct* const xas[4],
                                   const float* srow0, const float* srow1,
                                   uint32_t side_bk, float out[4][2]) {
    const float* flut = luts().fp8_e4m3;
    const float* x0 = xas[0]->f32;
    const float* x1 = xas[1]->f32;
    const bool use_2d = (srow0 != nullptr && side_bk > 0u);
    const uint32_t n_bk = use_2d ? ((K + side_bk - 1u) / side_bk) : 1u;
    const uint32_t span = use_2d ? side_bk : K;
    const F8Simd& fs = f8simd();
    const bool simd = fs.avx512_ok;
    const __m512i sub_tab = _mm512_load_si512(fs.sub_bf16);
    alignas(64) float wtmp[16];

    __m512 t00 = _mm512_setzero_ps(), t01 = _mm512_setzero_ps(), t02 = _mm512_setzero_ps(), t03 = _mm512_setzero_ps();
    __m512 t10 = _mm512_setzero_ps(), t11 = _mm512_setzero_ps(), t12 = _mm512_setzero_ps(), t13 = _mm512_setzero_ps();
    float tail_tot[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};

    for (uint32_t kb = 0; kb < n_bk; ++kb) {
        const uint32_t k0 = kb * span;
        const uint32_t k1 = std::min(K, k0 + span);
        __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
        __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
        uint32_t k = k0;
        if (simd) {
            for (; k + 32u <= k1; k += 32u) {
                const __m512 x0l = _mm512_loadu_ps(x0 + k), x0h = _mm512_loadu_ps(x0 + k + 16u);
                const __m512 x1l = _mm512_loadu_ps(x1 + k), x1h = _mm512_loadu_ps(x1 + k + 16u);
                __m512 x2l = _mm512_setzero_ps(), x2h = _mm512_setzero_ps();
                __m512 x3l = _mm512_setzero_ps(), x3h = _mm512_setzero_ps();
                if constexpr (NT >= 3) {
                    x2l = _mm512_loadu_ps(xas[2]->f32 + k);
                    x2h = _mm512_loadu_ps(xas[2]->f32 + k + 16u);
                }
                if constexpr (NT >= 4) {
                    x3l = _mm512_loadu_ps(xas[3]->f32 + k);
                    x3h = _mm512_loadu_ps(xas[3]->f32 + k + 16u);
                }

                __m512 w0l, w0h;
                fp8x32_to_f32x2_avx512(w0 + k, sub_tab, w0l, w0h);
                a00 = _mm512_fmadd_ps(w0l, x0l, _mm512_fmadd_ps(w0h, x0h, a00));
                a01 = _mm512_fmadd_ps(w0l, x1l, _mm512_fmadd_ps(w0h, x1h, a01));
                if constexpr (NT >= 3) a02 = _mm512_fmadd_ps(w0l, x2l, _mm512_fmadd_ps(w0h, x2h, a02));
                if constexpr (NT >= 4) a03 = _mm512_fmadd_ps(w0l, x3l, _mm512_fmadd_ps(w0h, x3h, a03));

                __m512 w1l, w1h;
                fp8x32_to_f32x2_avx512(w1 + k, sub_tab, w1l, w1h);
                a10 = _mm512_fmadd_ps(w1l, x0l, _mm512_fmadd_ps(w1h, x0h, a10));
                a11 = _mm512_fmadd_ps(w1l, x1l, _mm512_fmadd_ps(w1h, x1h, a11));
                if constexpr (NT >= 3) a12 = _mm512_fmadd_ps(w1l, x2l, _mm512_fmadd_ps(w1h, x2h, a12));
                if constexpr (NT >= 4) a13 = _mm512_fmadd_ps(w1l, x3l, _mm512_fmadd_ps(w1h, x3h, a13));
            }
        }
        for (; k + 16u <= k1; k += 16u) {
            const __m512 xv0 = _mm512_loadu_ps(x0 + k);
            const __m512 xv1 = _mm512_loadu_ps(x1 + k);
            __m512 xv2 = _mm512_setzero_ps(), xv3 = _mm512_setzero_ps();
            if constexpr (NT >= 3) xv2 = _mm512_loadu_ps(xas[2]->f32 + k);
            if constexpr (NT >= 4) xv3 = _mm512_loadu_ps(xas[3]->f32 + k);

            for (uint32_t j = 0; j < 16u; ++j) wtmp[j] = flut[w0[k + j]];
            const __m512 wv0 = _mm512_load_ps(wtmp);
            a00 = _mm512_fmadd_ps(wv0, xv0, a00);
            a01 = _mm512_fmadd_ps(wv0, xv1, a01);
            if constexpr (NT >= 3) a02 = _mm512_fmadd_ps(wv0, xv2, a02);
            if constexpr (NT >= 4) a03 = _mm512_fmadd_ps(wv0, xv3, a03);

            for (uint32_t j = 0; j < 16u; ++j) wtmp[j] = flut[w1[k + j]];
            const __m512 wv1 = _mm512_load_ps(wtmp);
            a10 = _mm512_fmadd_ps(wv1, xv0, a10);
            a11 = _mm512_fmadd_ps(wv1, xv1, a11);
            if constexpr (NT >= 3) a12 = _mm512_fmadd_ps(wv1, xv2, a12);
            if constexpr (NT >= 4) a13 = _mm512_fmadd_ps(wv1, xv3, a13);
        }
        if (k < k1) {
            float tl0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float tl1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (; k < k1; ++k) {
                const float fw0 = flut[w0[k]], fw1 = flut[w1[k]];
                for (int t = 0; t < NT; ++t) {
                    const float xk = xas[t]->f32[k];
                    tl0[t] += fw0 * xk;
                    tl1[t] += fw1 * xk;
                }
            }
            const float ms0 = use_2d ? srow0[kb] : 1.0f;
            const float ms1 = use_2d ? srow1[kb] : 1.0f;
            for (int t = 0; t < NT; ++t) {
                tail_tot[t][0] += tl0[t] * ms0;
                tail_tot[t][1] += tl1[t] * ms1;
            }
        }
        if (use_2d) {
            const __m512 sc0 = _mm512_set1_ps(srow0[kb]);
            const __m512 sc1 = _mm512_set1_ps(srow1[kb]);
            t00 = _mm512_fmadd_ps(a00, sc0, t00);
            t01 = _mm512_fmadd_ps(a01, sc0, t01);
            if constexpr (NT >= 3) t02 = _mm512_fmadd_ps(a02, sc0, t02);
            if constexpr (NT >= 4) t03 = _mm512_fmadd_ps(a03, sc0, t03);
            t10 = _mm512_fmadd_ps(a10, sc1, t10);
            t11 = _mm512_fmadd_ps(a11, sc1, t11);
            if constexpr (NT >= 3) t12 = _mm512_fmadd_ps(a12, sc1, t12);
            if constexpr (NT >= 4) t13 = _mm512_fmadd_ps(a13, sc1, t13);
        } else {
            t00 = a00; t01 = a01;
            if constexpr (NT >= 3) t02 = a02;
            if constexpr (NT >= 4) t03 = a03;
            t10 = a10; t11 = a11;
            if constexpr (NT >= 3) t12 = a12;
            if constexpr (NT >= 4) t13 = a13;
        }
    }

    const float scl0 = (!use_2d && srow0 != nullptr) ? srow0[0] : 1.0f;
    const float scl1 = (!use_2d && srow1 != nullptr) ? srow1[0] : 1.0f;
    out[0][0] = (hsum512_ps(t00) + tail_tot[0][0]) * scl0;
    out[0][1] = (hsum512_ps(t10) + tail_tot[0][1]) * scl1;
    out[1][0] = (hsum512_ps(t01) + tail_tot[1][0]) * scl0;
    out[1][1] = (hsum512_ps(t11) + tail_tot[1][1]) * scl1;
    if constexpr (NT >= 3) {
        out[2][0] = (hsum512_ps(t02) + tail_tot[2][0]) * scl0;
        out[2][1] = (hsum512_ps(t12) + tail_tot[2][1]) * scl1;
    }
    if constexpr (NT >= 4) {
        out[3][0] = (hsum512_ps(t03) + tail_tot[3][0]) * scl0;
        out[3][1] = (hsum512_ps(t13) + tail_tot[3][1]) * scl1;
    }
}

__attribute__((target("avx2,fma,f16c")))
float f8_e4m3_row_avx2_f16c(const uint8_t* w, uint32_t K, const QuantAct& xa,
                            const float* side_row, uint32_t side_bk) {
    const float* flut = luts().fp8_e4m3;
    const float* x = xa.f32;
    const bool use_2d = (side_row != nullptr && side_bk > 0u);
    const uint32_t n_bk = use_2d ? ((K + side_bk - 1u) / side_bk) : 1u;
    const uint32_t span = use_2d ? side_bk : K;
    const __m128i mask7f = _mm_set1_epi16(0x7F);
    __m256 tot = _mm256_setzero_ps();
    float tail_tot = 0.0f;
    for (uint32_t kb = 0; kb < n_bk; ++kb) {
        const uint32_t k0 = kb * span;
        const uint32_t k1 = std::min(K, k0 + span);
        __m256 acc = _mm256_setzero_ps();
        uint32_t k = k0;
        for (; k + 8u <= k1; k += 8u) {
            acc = _mm256_fmadd_ps(fp8x8_to_f32_scaled_avx2_f16c(w + k, mask7f),
                                  _mm256_loadu_ps(x + k), acc);
        }
        float tail = 0.0f;
        for (; k < k1; ++k) tail += flut[w[k]] * x[k];
        if (use_2d) {
            const float s = side_row[kb];
            tot = _mm256_fmadd_ps(acc, _mm256_set1_ps(s * 256.0f), tot);
            tail_tot += tail * s;
        } else {
            tot = acc;
            tail_tot = tail;
        }
    }
    if (use_2d) return hsum256_ps(tot) + tail_tot;
    const float sc = (side_row != nullptr) ? side_row[0] : 1.0f;
    return (hsum256_ps(tot) * 256.0f + tail_tot) * sc;
}

__attribute__((target("avx2,fma")))
float f8_e4m3_row_avx2(const uint8_t* w, uint32_t K, const QuantAct& xa,
                       const float* side_row, uint32_t side_bk) {
    const F8Simd& fs = f8simd();
    if (fs.avx2_f16c_ok) {
        return f8_e4m3_row_avx2_f16c(w, K, xa, side_row, side_bk);
    }
    const float* flut = luts().fp8_e4m3;
    const float* x = xa.f32;
    const uint32_t n_bk = (side_row && side_bk > 0u) ? ((K + side_bk - 1u) / side_bk) : 1u;
    const uint32_t span = (side_row && side_bk > 0u) ? side_bk : K;
    float total = 0.0f;
    const bool simd = fs.avx2_ok;
    const __m256 sub_tab = _mm256_load_ps(fs.sub_f32);
    for (uint32_t kb = 0; kb < n_bk; ++kb) {
        const uint32_t k0 = kb * span;
        const uint32_t k1 = std::min(K, k0 + span);
        __m256 acc = _mm256_setzero_ps();
        uint32_t k = k0;
        if (simd) {
            for (; k + 8u <= k1; k += 8u) {
                acc = _mm256_fmadd_ps(fp8x8_to_f32_avx2(w + k, sub_tab), _mm256_loadu_ps(x + k), acc);
            }
        }
        for (; k + 8u <= k1; k += 8u) {
            __m256 wv = _mm256_setr_ps(
                flut[w[k + 0]], flut[w[k + 1]], flut[w[k + 2]], flut[w[k + 3]],
                flut[w[k + 4]], flut[w[k + 5]], flut[w[k + 6]], flut[w[k + 7]]);
            __m256 xv = _mm256_loadu_ps(x + k);
            acc = _mm256_fmadd_ps(wv, xv, acc);
        }
        float sum = hsum256_ps(acc);
        for (; k < k1; ++k) sum += flut[w[k]] * x[k];
        if (side_row && side_bk > 0u) sum *= side_row[kb];
        total += sum;
    }
    if (side_row && side_bk == 0u) total *= side_row[0];
    return total;
}

__attribute__((target("avx2,fma,f16c")))
void f8_e4m3_dot4_avx2_f16c(const uint8_t* w0, const uint8_t* w1,
                            const uint8_t* w2, const uint8_t* w3,
                            uint32_t K, const QuantAct& xa,
                            const float* const srows[4], uint32_t side_bk,
                            float out[4]) {
    const float* flut = luts().fp8_e4m3;
    const float* x = xa.f32;
    const bool use_2d = (srows[0] != nullptr && side_bk > 0u);
    const uint32_t n_bk = use_2d ? ((K + side_bk - 1u) / side_bk) : 1u;
    const uint32_t span = use_2d ? side_bk : K;
    const __m128i mask7f = _mm_set1_epi16(0x7F);

    __m256 tot0 = _mm256_setzero_ps(), tot1 = _mm256_setzero_ps();
    __m256 tot2 = _mm256_setzero_ps(), tot3 = _mm256_setzero_ps();
    float tail0 = 0.0f, tail1 = 0.0f, tail2 = 0.0f, tail3 = 0.0f;

    for (uint32_t kb = 0; kb < n_bk; ++kb) {
        const uint32_t k0 = kb * span;
        const uint32_t k1 = std::min(K, k0 + span);
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        uint32_t k = k0;
        for (; k + 8u <= k1; k += 8u) {
            const __m256 xv = _mm256_loadu_ps(x + k);
            acc0 = _mm256_fmadd_ps(fp8x8_to_f32_scaled_avx2_f16c(w0 + k, mask7f), xv, acc0);
            acc1 = _mm256_fmadd_ps(fp8x8_to_f32_scaled_avx2_f16c(w1 + k, mask7f), xv, acc1);
            acc2 = _mm256_fmadd_ps(fp8x8_to_f32_scaled_avx2_f16c(w2 + k, mask7f), xv, acc2);
            acc3 = _mm256_fmadd_ps(fp8x8_to_f32_scaled_avx2_f16c(w3 + k, mask7f), xv, acc3);
        }
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        for (; k < k1; ++k) {
            const float xk = x[k];
            t0 += flut[w0[k]] * xk;
            t1 += flut[w1[k]] * xk;
            t2 += flut[w2[k]] * xk;
            t3 += flut[w3[k]] * xk;
        }
        if (use_2d) {
            const float s0 = srows[0][kb], s1 = srows[1][kb];
            const float s2 = srows[2][kb], s3 = srows[3][kb];
            tot0 = _mm256_fmadd_ps(acc0, _mm256_set1_ps(s0 * 256.0f), tot0);
            tot1 = _mm256_fmadd_ps(acc1, _mm256_set1_ps(s1 * 256.0f), tot1);
            tot2 = _mm256_fmadd_ps(acc2, _mm256_set1_ps(s2 * 256.0f), tot2);
            tot3 = _mm256_fmadd_ps(acc3, _mm256_set1_ps(s3 * 256.0f), tot3);
            tail0 += t0 * s0; tail1 += t1 * s1; tail2 += t2 * s2; tail3 += t3 * s3;
        } else {
            tot0 = acc0; tot1 = acc1; tot2 = acc2; tot3 = acc3;
            tail0 = t0; tail1 = t1; tail2 = t2; tail3 = t3;
        }
    }
    if (use_2d) {
        out[0] = hsum256_ps(tot0) + tail0;
        out[1] = hsum256_ps(tot1) + tail1;
        out[2] = hsum256_ps(tot2) + tail2;
        out[3] = hsum256_ps(tot3) + tail3;
    } else {
        const float sc = (srows[0] != nullptr) ? srows[0][0] : 1.0f;
        out[0] = (hsum256_ps(tot0) * 256.0f + tail0) * sc;
        out[1] = (hsum256_ps(tot1) * 256.0f + tail1) * sc;
        out[2] = (hsum256_ps(tot2) * 256.0f + tail2) * sc;
        out[3] = (hsum256_ps(tot3) * 256.0f + tail3) * sc;
    }
}

__attribute__((target("avx2,fma")))
void f8_e4m3_dot4_avx2(const uint8_t* w0, const uint8_t* w1,
                       const uint8_t* w2, const uint8_t* w3,
                       uint32_t K, const QuantAct& xa,
                       const float* const srows[4], uint32_t side_bk,
                       float out[4]) {
    const F8Simd& fs = f8simd();
    if (fs.avx2_f16c_ok) {
        f8_e4m3_dot4_avx2_f16c(w0, w1, w2, w3, K, xa, srows, side_bk, out);
        return;
    }
    const float* flut = luts().fp8_e4m3;
    const float* x = xa.f32;
    const bool use_2d = (srows[0] != nullptr && side_bk > 0u);
    const uint32_t n_bk = use_2d ? ((K + side_bk - 1u) / side_bk) : 1u;
    const uint32_t span = use_2d ? side_bk : K;
    const bool simd = fs.avx2_ok;
    const __m256 sub_tab = _mm256_load_ps(fs.sub_f32);

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;

    for (uint32_t kb = 0; kb < n_bk; ++kb) {
        const uint32_t k0 = kb * span;
        const uint32_t k1 = std::min(K, k0 + span);
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        uint32_t k = k0;
        if (simd) {
            for (; k + 8u <= k1; k += 8u) {
                const __m256 xv = _mm256_loadu_ps(x + k);
                acc0 = _mm256_fmadd_ps(fp8x8_to_f32_avx2(w0 + k, sub_tab), xv, acc0);
                acc1 = _mm256_fmadd_ps(fp8x8_to_f32_avx2(w1 + k, sub_tab), xv, acc1);
                acc2 = _mm256_fmadd_ps(fp8x8_to_f32_avx2(w2 + k, sub_tab), xv, acc2);
                acc3 = _mm256_fmadd_ps(fp8x8_to_f32_avx2(w3 + k, sub_tab), xv, acc3);
            }
        }
        for (; k + 8u <= k1; k += 8u) {
            const __m256 xv = _mm256_loadu_ps(x + k);
#define EMBER_F8_LUT8(P)                                                                           \
    _mm256_setr_ps(flut[(P)[0]], flut[(P)[1]], flut[(P)[2]], flut[(P)[3]],                         \
                   flut[(P)[4]], flut[(P)[5]], flut[(P)[6]], flut[(P)[7]])
            acc0 = _mm256_fmadd_ps(EMBER_F8_LUT8(w0 + k), xv, acc0);
            acc1 = _mm256_fmadd_ps(EMBER_F8_LUT8(w1 + k), xv, acc1);
            acc2 = _mm256_fmadd_ps(EMBER_F8_LUT8(w2 + k), xv, acc2);
            acc3 = _mm256_fmadd_ps(EMBER_F8_LUT8(w3 + k), xv, acc3);
#undef EMBER_F8_LUT8
        }
        float s0 = hsum256_ps(acc0), s1 = hsum256_ps(acc1);
        float s2 = hsum256_ps(acc2), s3 = hsum256_ps(acc3);
        for (; k < k1; ++k) {
            const float xk = x[k];
            s0 += flut[w0[k]] * xk;
            s1 += flut[w1[k]] * xk;
            s2 += flut[w2[k]] * xk;
            s3 += flut[w3[k]] * xk;
        }
        if (use_2d) {
            tot0 += s0 * srows[0][kb];
            tot1 += s1 * srows[1][kb];
            tot2 += s2 * srows[2][kb];
            tot3 += s3 * srows[3][kb];
        } else {
            tot0 = s0; tot1 = s1; tot2 = s2; tot3 = s3;
        }
    }
    const float sc = (!use_2d && srows[0] != nullptr) ? srows[0][0] : 1.0f;
    out[0] = tot0 * sc;
    out[1] = tot1 * sc;
    out[2] = tot2 * sc;
    out[3] = tot3 * sc;
}

template <int NT>
__attribute__((target("avx2,fma,f16c")))
void f8_e4m3_dot1_batch_avx2_f16c(const uint8_t* w0, uint32_t K,
                                  const QuantAct* const xas[4],
                                  const float* srow0, uint32_t side_bk,
                                  float out[4]) {
    const float* flut = luts().fp8_e4m3;
    const float* x0 = xas[0]->f32;
    const float* x1 = xas[1]->f32;
    const float* x2 = (NT >= 3) ? xas[2]->f32 : nullptr;
    const float* x3 = (NT >= 4) ? xas[3]->f32 : nullptr;
    const bool use_2d = (srow0 != nullptr && side_bk > 0u);
    const uint32_t n_bk = use_2d ? ((K + side_bk - 1u) / side_bk) : 1u;
    const uint32_t span = use_2d ? side_bk : K;
    const __m128i mask7f = _mm_set1_epi16(0x7F);

    __m256 t0 = _mm256_setzero_ps(), t1 = _mm256_setzero_ps();
    __m256 t2 = _mm256_setzero_ps(), t3 = _mm256_setzero_ps();
    float tail_tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t kb = 0; kb < n_bk; ++kb) {
        const uint32_t k0 = kb * span;
        const uint32_t k1 = std::min(K, k0 + span);
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        uint32_t k = k0;
        for (; k + 8u <= k1; k += 8u) {
            const __m256 wv = fp8x8_to_f32_scaled_avx2_f16c(w0 + k, mask7f);
            a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0 + k), a0);
            a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1 + k), a1);
            if constexpr (NT >= 3) a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x2 + k), a2);
            if constexpr (NT >= 4) a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x3 + k), a3);
        }
        if (k < k1) {
            float tl[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (; k < k1; ++k) {
                const float fw = flut[w0[k]];
                for (int t = 0; t < NT; ++t) tl[t] += fw * xas[t]->f32[k];
            }
            const float ms = use_2d ? srow0[kb] : 1.0f;
            for (int t = 0; t < NT; ++t) tail_tot[t] += tl[t] * ms;
        }
        if (use_2d) {
            const __m256 sc = _mm256_set1_ps(srow0[kb] * 256.0f);
            t0 = _mm256_fmadd_ps(a0, sc, t0);
            t1 = _mm256_fmadd_ps(a1, sc, t1);
            if constexpr (NT >= 3) t2 = _mm256_fmadd_ps(a2, sc, t2);
            if constexpr (NT >= 4) t3 = _mm256_fmadd_ps(a3, sc, t3);
        } else {
            t0 = a0; t1 = a1;
            if constexpr (NT >= 3) t2 = a2;
            if constexpr (NT >= 4) t3 = a3;
        }
    }

    if (use_2d) {
        out[0] = hsum256_ps(t0) + tail_tot[0];
        out[1] = hsum256_ps(t1) + tail_tot[1];
        if constexpr (NT >= 3) out[2] = hsum256_ps(t2) + tail_tot[2];
        if constexpr (NT >= 4) out[3] = hsum256_ps(t3) + tail_tot[3];
    } else {
        const float scl = (srow0 != nullptr) ? srow0[0] : 1.0f;
        out[0] = (hsum256_ps(t0) * 256.0f + tail_tot[0]) * scl;
        out[1] = (hsum256_ps(t1) * 256.0f + tail_tot[1]) * scl;
        if constexpr (NT >= 3) out[2] = (hsum256_ps(t2) * 256.0f + tail_tot[2]) * scl;
        if constexpr (NT >= 4) out[3] = (hsum256_ps(t3) * 256.0f + tail_tot[3]) * scl;
    }
}

template <int NT>
__attribute__((target("avx2,fma,f16c")))
void f8_e4m3_dot2_batch_avx2_f16c(const uint8_t* w0, const uint8_t* w1,
                                  uint32_t K, const QuantAct* const xas[4],
                                  const float* srow0, const float* srow1,
                                  uint32_t side_bk, float out[4][2]) {
    const float* flut = luts().fp8_e4m3;
    const float* x0 = xas[0]->f32;
    const float* x1 = xas[1]->f32;
    const float* x2 = (NT >= 3) ? xas[2]->f32 : nullptr;
    const float* x3 = (NT >= 4) ? xas[3]->f32 : nullptr;
    const bool use_2d = (srow0 != nullptr && side_bk > 0u);
    const uint32_t n_bk = use_2d ? ((K + side_bk - 1u) / side_bk) : 1u;
    const uint32_t span = use_2d ? side_bk : K;
    const __m128i mask7f = _mm_set1_epi16(0x7F);

    __m256 t00 = _mm256_setzero_ps(), t01 = _mm256_setzero_ps(), t02 = _mm256_setzero_ps(), t03 = _mm256_setzero_ps();
    __m256 t10 = _mm256_setzero_ps(), t11 = _mm256_setzero_ps(), t12 = _mm256_setzero_ps(), t13 = _mm256_setzero_ps();
    float tail_tot[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};

    for (uint32_t kb = 0; kb < n_bk; ++kb) {
        const uint32_t k0 = kb * span;
        const uint32_t k1 = std::min(K, k0 + span);
        __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
        __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
        uint32_t k = k0;
        for (; k + 8u <= k1; k += 8u) {
            const __m256 wv0 = fp8x8_to_f32_scaled_avx2_f16c(w0 + k, mask7f);
            const __m256 wv1 = fp8x8_to_f32_scaled_avx2_f16c(w1 + k, mask7f);
            const __m256 xv0 = _mm256_loadu_ps(x0 + k);
            a00 = _mm256_fmadd_ps(wv0, xv0, a00);
            a10 = _mm256_fmadd_ps(wv1, xv0, a10);
            const __m256 xv1 = _mm256_loadu_ps(x1 + k);
            a01 = _mm256_fmadd_ps(wv0, xv1, a01);
            a11 = _mm256_fmadd_ps(wv1, xv1, a11);
            if constexpr (NT >= 3) {
                const __m256 xv2 = _mm256_loadu_ps(x2 + k);
                a02 = _mm256_fmadd_ps(wv0, xv2, a02);
                a12 = _mm256_fmadd_ps(wv1, xv2, a12);
            }
            if constexpr (NT >= 4) {
                const __m256 xv3 = _mm256_loadu_ps(x3 + k);
                a03 = _mm256_fmadd_ps(wv0, xv3, a03);
                a13 = _mm256_fmadd_ps(wv1, xv3, a13);
            }
        }
        if (k < k1) {
            float tl0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float tl1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (; k < k1; ++k) {
                const float fw0 = flut[w0[k]], fw1 = flut[w1[k]];
                for (int t = 0; t < NT; ++t) {
                    const float xk = xas[t]->f32[k];
                    tl0[t] += fw0 * xk;
                    tl1[t] += fw1 * xk;
                }
            }
            const float ms0 = use_2d ? srow0[kb] : 1.0f;
            const float ms1 = use_2d ? srow1[kb] : 1.0f;
            for (int t = 0; t < NT; ++t) {
                tail_tot[t][0] += tl0[t] * ms0;
                tail_tot[t][1] += tl1[t] * ms1;
            }
        }
        if (use_2d) {
            const __m256 sc0 = _mm256_set1_ps(srow0[kb] * 256.0f);
            const __m256 sc1 = _mm256_set1_ps(srow1[kb] * 256.0f);
            t00 = _mm256_fmadd_ps(a00, sc0, t00);
            t01 = _mm256_fmadd_ps(a01, sc0, t01);
            if constexpr (NT >= 3) t02 = _mm256_fmadd_ps(a02, sc0, t02);
            if constexpr (NT >= 4) t03 = _mm256_fmadd_ps(a03, sc0, t03);
            t10 = _mm256_fmadd_ps(a10, sc1, t10);
            t11 = _mm256_fmadd_ps(a11, sc1, t11);
            if constexpr (NT >= 3) t12 = _mm256_fmadd_ps(a12, sc1, t12);
            if constexpr (NT >= 4) t13 = _mm256_fmadd_ps(a13, sc1, t13);
        } else {
            t00 = a00; t01 = a01;
            if constexpr (NT >= 3) t02 = a02;
            if constexpr (NT >= 4) t03 = a03;
            t10 = a10; t11 = a11;
            if constexpr (NT >= 3) t12 = a12;
            if constexpr (NT >= 4) t13 = a13;
        }
    }

    if (use_2d) {
        out[0][0] = hsum256_ps(t00) + tail_tot[0][0]; out[0][1] = hsum256_ps(t10) + tail_tot[0][1];
        out[1][0] = hsum256_ps(t01) + tail_tot[1][0]; out[1][1] = hsum256_ps(t11) + tail_tot[1][1];
        if constexpr (NT >= 3) { out[2][0] = hsum256_ps(t02) + tail_tot[2][0]; out[2][1] = hsum256_ps(t12) + tail_tot[2][1]; }
        if constexpr (NT >= 4) { out[3][0] = hsum256_ps(t03) + tail_tot[3][0]; out[3][1] = hsum256_ps(t13) + tail_tot[3][1]; }
    } else {
        const float scl0 = (srow0 != nullptr) ? srow0[0] : 1.0f;
        const float scl1 = (srow1 != nullptr) ? srow1[0] : 1.0f;
        out[0][0] = (hsum256_ps(t00) * 256.0f + tail_tot[0][0]) * scl0;
        out[0][1] = (hsum256_ps(t10) * 256.0f + tail_tot[0][1]) * scl1;
        out[1][0] = (hsum256_ps(t01) * 256.0f + tail_tot[1][0]) * scl0;
        out[1][1] = (hsum256_ps(t11) * 256.0f + tail_tot[1][1]) * scl1;
        if constexpr (NT >= 3) {
            out[2][0] = (hsum256_ps(t02) * 256.0f + tail_tot[2][0]) * scl0;
            out[2][1] = (hsum256_ps(t12) * 256.0f + tail_tot[2][1]) * scl1;
        }
        if constexpr (NT >= 4) {
            out[3][0] = (hsum256_ps(t03) * 256.0f + tail_tot[3][0]) * scl0;
            out[3][1] = (hsum256_ps(t13) * 256.0f + tail_tot[3][1]) * scl1;
        }
    }
}

template <int NT>
__attribute__((target("avx2,fma")))
void f8_e4m3_dot1_batch_avx2(const uint8_t* w0, uint32_t K,
                             const QuantAct* const xas[4],
                             const float* srow0, uint32_t side_bk,
                             float out[4]) {
    const F8Simd& fs = f8simd();
    if (fs.avx2_f16c_ok) {
        f8_e4m3_dot1_batch_avx2_f16c<NT>(w0, K, xas, srow0, side_bk, out);
        return;
    }
    const float* flut = luts().fp8_e4m3;
    const float* x0 = xas[0]->f32;
    const float* x1 = xas[1]->f32;
    const float* x2 = (NT >= 3) ? xas[2]->f32 : nullptr;
    const float* x3 = (NT >= 4) ? xas[3]->f32 : nullptr;
    const bool use_2d = (srow0 != nullptr && side_bk > 0u);
    const uint32_t n_bk = use_2d ? ((K + side_bk - 1u) / side_bk) : 1u;
    const uint32_t span = use_2d ? side_bk : K;
    const bool simd = fs.avx2_ok;
    const __m256 sub_tab = _mm256_load_ps(fs.sub_f32);

    float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t kb = 0; kb < n_bk; ++kb) {
        const uint32_t k0 = kb * span;
        const uint32_t k1 = std::min(K, k0 + span);
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        uint32_t k = k0;
        if (simd) {
            for (; k + 8u <= k1; k += 8u) {
                const __m256 wv = fp8x8_to_f32_avx2(w0 + k, sub_tab);
                a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0 + k), a0);
                a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1 + k), a1);
                if constexpr (NT >= 3) a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x2 + k), a2);
                if constexpr (NT >= 4) a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x3 + k), a3);
            }
        }
        for (; k + 8u <= k1; k += 8u) {
            const __m256 wv = _mm256_setr_ps(
                flut[w0[k + 0]], flut[w0[k + 1]], flut[w0[k + 2]], flut[w0[k + 3]],
                flut[w0[k + 4]], flut[w0[k + 5]], flut[w0[k + 6]], flut[w0[k + 7]]);
            a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0 + k), a0);
            a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1 + k), a1);
            if constexpr (NT >= 3) a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x2 + k), a2);
            if constexpr (NT >= 4) a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x3 + k), a3);
        }
        float s[4] = {hsum256_ps(a0), hsum256_ps(a1), 0.0f, 0.0f};
        if constexpr (NT >= 3) s[2] = hsum256_ps(a2);
        if constexpr (NT >= 4) s[3] = hsum256_ps(a3);
        for (; k < k1; ++k) {
            const float fw = flut[w0[k]];
            for (int t = 0; t < NT; ++t) s[t] += fw * xas[t]->f32[k];
        }
        if (use_2d) {
            const float sc = srow0[kb];
            for (int t = 0; t < NT; ++t) tot[t] += s[t] * sc;
        } else {
            for (int t = 0; t < NT; ++t) tot[t] = s[t];
        }
    }

    const float scl = (!use_2d && srow0 != nullptr) ? srow0[0] : 1.0f;
    for (int t = 0; t < NT; ++t) out[t] = tot[t] * scl;
}

template <int NT>
__attribute__((target("avx2,fma")))
void f8_e4m3_dot2_batch_avx2(const uint8_t* w0, const uint8_t* w1,
                             uint32_t K, const QuantAct* const xas[4],
                             const float* srow0, const float* srow1,
                             uint32_t side_bk, float out[4][2]) {
    const F8Simd& fs = f8simd();
    if (fs.avx2_f16c_ok) {
        f8_e4m3_dot2_batch_avx2_f16c<NT>(w0, w1, K, xas, srow0, srow1, side_bk, out);
        return;
    }
    if constexpr (NT >= 3) {
        // Non-F16C AVX2 at NT=3..4: 1-row x NT keeps all fp8x8 constants + 4 accumulators in 12 YMM.
        float v0[4], v1[4];
        f8_e4m3_dot1_batch_avx2<NT>(w0, K, xas, srow0, side_bk, v0);
        f8_e4m3_dot1_batch_avx2<NT>(w1, K, xas, srow1, side_bk, v1);
        for (int t = 0; t < NT; ++t) {
            out[t][0] = v0[t];
            out[t][1] = v1[t];
        }
        return;
    }

    const float* flut = luts().fp8_e4m3;
    const float* x0 = xas[0]->f32;
    const float* x1 = xas[1]->f32;
    const bool use_2d = (srow0 != nullptr && side_bk > 0u);
    const uint32_t n_bk = use_2d ? ((K + side_bk - 1u) / side_bk) : 1u;
    const uint32_t span = use_2d ? side_bk : K;
    const bool simd = fs.avx2_ok;
    const __m256 sub_tab = _mm256_load_ps(fs.sub_f32);

    float tot00 = 0.0f, tot01 = 0.0f, tot10 = 0.0f, tot11 = 0.0f;

    for (uint32_t kb = 0; kb < n_bk; ++kb) {
        const uint32_t k0 = kb * span;
        const uint32_t k1 = std::min(K, k0 + span);
        __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
        __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
        uint32_t k = k0;
        if (simd) {
            for (; k + 8u <= k1; k += 8u) {
                const __m256 xv0 = _mm256_loadu_ps(x0 + k);
                const __m256 xv1 = _mm256_loadu_ps(x1 + k);
                const __m256 wv0 = fp8x8_to_f32_avx2(w0 + k, sub_tab);
                a00 = _mm256_fmadd_ps(wv0, xv0, a00);
                a01 = _mm256_fmadd_ps(wv0, xv1, a01);
                const __m256 wv1 = fp8x8_to_f32_avx2(w1 + k, sub_tab);
                a10 = _mm256_fmadd_ps(wv1, xv0, a10);
                a11 = _mm256_fmadd_ps(wv1, xv1, a11);
            }
        }
        for (; k + 8u <= k1; k += 8u) {
            const __m256 xv0 = _mm256_loadu_ps(x0 + k);
            const __m256 xv1 = _mm256_loadu_ps(x1 + k);
            const __m256 wv0 = _mm256_setr_ps(
                flut[w0[k + 0]], flut[w0[k + 1]], flut[w0[k + 2]], flut[w0[k + 3]],
                flut[w0[k + 4]], flut[w0[k + 5]], flut[w0[k + 6]], flut[w0[k + 7]]);
            a00 = _mm256_fmadd_ps(wv0, xv0, a00);
            a01 = _mm256_fmadd_ps(wv0, xv1, a01);
            const __m256 wv1 = _mm256_setr_ps(
                flut[w1[k + 0]], flut[w1[k + 1]], flut[w1[k + 2]], flut[w1[k + 3]],
                flut[w1[k + 4]], flut[w1[k + 5]], flut[w1[k + 6]], flut[w1[k + 7]]);
            a10 = _mm256_fmadd_ps(wv1, xv0, a10);
            a11 = _mm256_fmadd_ps(wv1, xv1, a11);
        }
        float s00 = hsum256_ps(a00), s01 = hsum256_ps(a01);
        float s10 = hsum256_ps(a10), s11 = hsum256_ps(a11);
        for (; k < k1; ++k) {
            const float fw0 = flut[w0[k]], fw1 = flut[w1[k]];
            const float xk0 = x0[k], xk1 = x1[k];
            s00 += fw0 * xk0; s01 += fw0 * xk1;
            s10 += fw1 * xk0; s11 += fw1 * xk1;
        }
        if (use_2d) {
            const float sc0 = srow0[kb], sc1 = srow1[kb];
            tot00 += s00 * sc0; tot01 += s01 * sc0;
            tot10 += s10 * sc1; tot11 += s11 * sc1;
        } else {
            tot00 = s00; tot01 = s01;
            tot10 = s10; tot11 = s11;
        }
    }

    const float scl0 = (!use_2d && srow0 != nullptr) ? srow0[0] : 1.0f;
    const float scl1 = (!use_2d && srow1 != nullptr) ? srow1[0] : 1.0f;
    out[0][0] = tot00 * scl0; out[0][1] = tot10 * scl1;
    out[1][0] = tot01 * scl0; out[1][1] = tot11 * scl1;
}

#endif // __x86_64__

// ---------------------------------------------------------------------------
// Dispatch helpers for 4 rows (or 1..3 tail rows) of any Phase-1 quant type
// ---------------------------------------------------------------------------

void matvec_rows_dispatch(SimdIsa isa, bool has_bf16, GgmlType type,
                          const uint8_t* mat, uint64_t row_bytes,
                          const float* side, uint32_t side_bn, uint32_t side_bk,
                          uint32_t r_begin, uint32_t r_end, uint32_t K,
                          const QuantAct& xa, float* dst, std::vector<float>& scratch) {
    const bool is_2d_side = (side != nullptr && side_bn > 0u && side_bk > 0u);
    const uint32_t side_stride_k = is_2d_side ? ((K + side_bk - 1u) / side_bk) : 0u;
    const float scalar_side = (!is_2d_side && side != nullptr) ? side[0] : 1.0f;

    uint32_t r = r_begin;

#if defined(__x86_64__) || defined(_M_X64)
    if (type == GgmlType::F8_E4M3 && isa != SimdIsa::Scalar) {
        const uint32_t sbk = is_2d_side ? side_bk : 0u;
        for (; r + 4u <= r_end; r += 4u) {
            const uint8_t* w0 = mat + uint64_t(r + 0u) * row_bytes;
            const uint8_t* w1 = mat + uint64_t(r + 1u) * row_bytes;
            const uint8_t* w2 = mat + uint64_t(r + 2u) * row_bytes;
            const uint8_t* w3 = mat + uint64_t(r + 3u) * row_bytes;
            const float* srows[4];
            if (is_2d_side) {
                if (r / side_bn == (r + 3u) / side_bn) {
                    const float* srow = side + size_t(r / side_bn) * side_stride_k;
                    srows[0] = srows[1] = srows[2] = srows[3] = srow;
                } else {
                    srows[0] = side + size_t((r + 0u) / side_bn) * side_stride_k;
                    srows[1] = side + size_t((r + 1u) / side_bn) * side_stride_k;
                    srows[2] = side + size_t((r + 2u) / side_bn) * side_stride_k;
                    srows[3] = side + size_t((r + 3u) / side_bn) * side_stride_k;
                }
            } else {
                srows[0] = srows[1] = srows[2] = srows[3] = side;
            }
            float v[4];
            if (isa == SimdIsa::Avx512Vnni) {
                if (has_bf16) {
                    f8_e4m3_dot4_avx512_bf16(w0, w1, w2, w3, K, xa, srows, sbk, v);
                } else {
                    f8_e4m3_dot4_avx512_f32(w0, w1, w2, w3, K, xa, srows, sbk, v);
                }
            } else {
                f8_e4m3_dot4_avx2(w0, w1, w2, w3, K, xa, srows, sbk, v);
            }
            dst[r + 0u] = v[0];
            dst[r + 1u] = v[1];
            dst[r + 2u] = v[2];
            dst[r + 3u] = v[3];
        }
        for (; r < r_end; ++r) {
            const uint8_t* wr = mat + uint64_t(r) * row_bytes;
            const float* srow = is_2d_side ? (side + size_t(r / side_bn) * side_stride_k) : side;
            if (isa == SimdIsa::Avx512Vnni) {
                dst[r] = has_bf16 ? f8_e4m3_row_avx512_bf16(wr, K, xa, srow, sbk)
                                  : f8_e4m3_row_avx512_f32(wr, K, xa, srow, sbk);
            } else {
                dst[r] = f8_e4m3_row_avx2(wr, K, xa, srow, sbk);
            }
        }
        return;
    }

    if (!is_2d_side && isa != SimdIsa::Scalar) {
        using Dot4Fn = void (*)(const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*,
                                uint32_t, const QuantAct&, float[4]);
        Dot4Fn fn = nullptr;
        if (isa == SimdIsa::Avx512Vnni) {
            switch (type) {
            case GgmlType::F32:     fn = &f32_dot4_avx512; break;
            case GgmlType::F16:     fn = &f16_dot4_avx512; break;
            case GgmlType::BF16:    fn = has_bf16 ? &bf16_dot4_avx512_bf16 : &bf16_dot4_avx512; break;
            case GgmlType::NVFP4:   fn = &nvfp4_dot4_avx512_vnni; break;
            case GgmlType::MXFP4:   fn = &mxfp4_dot4_avx512_vnni; break;
            case GgmlType::Q8_0:    fn = &q8_0_dot4_avx512_vnni; break;
            case GgmlType::Q4_K:    fn = &q4_k_dot4_avx512; break;
            case GgmlType::Q5_K:    fn = &q5_k_dot4_avx512; break;
            case GgmlType::Q6_K:    fn = &q6_k_dot4_avx512; break;
            case GgmlType::IQ4_NL:  fn = &iq4_nl_dot4_avx512; break;
            case GgmlType::IQ4_XS:  fn = &iq4_xs_dot4_avx512; break;
            case GgmlType::Q2_0:    fn = &q2_0_dot4_avx512; break;
            case GgmlType::IQ2_S:   fn = &iq2_s_dot4_avx512; break;
            case GgmlType::IQ3_XXS: fn = &iq3_xxs_dot4_avx512; break;
            case GgmlType::IQ3_S:   fn = &iq3_s_dot4_avx512; break;
            case GgmlType::IQ2_XXS: fn = &iq2_xxs_dot4_avx512; break;
            case GgmlType::IQ2_XS:  fn = &iq2_xs_dot4_avx512; break;
            case GgmlType::IQ1_S:   fn = &iq1_s_dot4_avx512; break;
            case GgmlType::IQ1_M:   fn = &iq1_m_dot4_avx512; break;
            default: break;
            }
        } else {
            switch (type) {
            case GgmlType::F32:     fn = &f32_dot4_avx2; break;
            case GgmlType::F16:     fn = &f16_dot4_avx2; break;
            case GgmlType::BF16:    fn = &bf16_dot4_avx2; break;
            case GgmlType::NVFP4:
                fn = (isa == SimdIsa::Avx2Vnni) ? &nvfp4_dot4_avx2_vnni : &nvfp4_dot4_avx2;
                break;
            case GgmlType::MXFP4:   fn = &mxfp4_dot4_avx2; break;
            case GgmlType::Q8_0:    fn = &q8_0_dot4_avx2; break;
            case GgmlType::Q4_K:    fn = &q4_k_dot4_avx2; break;
            case GgmlType::Q5_K:    fn = &q5_k_dot4_avx2; break;
            case GgmlType::Q6_K:    fn = &q6_k_dot4_avx2; break;
            case GgmlType::IQ4_NL:  fn = &iq4_nl_dot4_avx2; break;
            case GgmlType::IQ4_XS:  fn = &iq4_xs_dot4_avx2; break;
            case GgmlType::Q2_0:    fn = &q2_0_dot4_avx2; break;
            case GgmlType::IQ2_S:   fn = &iq2_s_dot4_avx2; break;
            case GgmlType::IQ3_XXS: fn = &iq3_xxs_dot4_avx2; break;
            case GgmlType::IQ3_S:   fn = &iq3_s_dot4_avx2; break;
            case GgmlType::IQ2_XXS: fn = &iq2_xxs_dot4_avx2; break;
            case GgmlType::IQ2_XS:  fn = &iq2_xs_dot4_avx2; break;
            case GgmlType::IQ1_S:   fn = &iq1_s_dot4_avx2; break;
            case GgmlType::IQ1_M:   fn = &iq1_m_dot4_avx2; break;
            default: break;
            }
        }
        if (fn != nullptr) {
            for (; r + 4u <= r_end; r += 4u) {
                float v[4];
                fn(mat + uint64_t(r + 0u) * row_bytes,
                   mat + uint64_t(r + 1u) * row_bytes,
                   mat + uint64_t(r + 2u) * row_bytes,
                   mat + uint64_t(r + 3u) * row_bytes,
                   K, xa, v);
                dst[r + 0u] = v[0] * scalar_side;
                dst[r + 1u] = v[1] * scalar_side;
                dst[r + 2u] = v[2] * scalar_side;
                dst[r + 3u] = v[3] * scalar_side;
            }
            if (r < r_end) {
                const uint32_t rem = r_end - r;
                const uint8_t* p0 = mat + uint64_t(r + 0u) * row_bytes;
                const uint8_t* p1 = (rem > 1u) ? (mat + uint64_t(r + 1u) * row_bytes) : p0;
                const uint8_t* p2 = (rem > 2u) ? (mat + uint64_t(r + 2u) * row_bytes) : p0;
                float v[4];
                fn(p0, p1, p2, p0, K, xa, v);
                for (uint32_t j = 0; j < rem; ++j) dst[r + j] = v[j] * scalar_side;
            }
            return;
        }
    }
#endif

    // Scalar ISA or rare/generic quant types
    for (; r < r_end; ++r) {
        const uint8_t* wr = mat + uint64_t(r) * row_bytes;
        if (type == GgmlType::NVFP4) {
            dst[r] = nvfp4_row_scalar(wr, K, xa) * scalar_side;
        } else if (type == GgmlType::Q8_0) {
            dst[r] = q8_0_row_scalar(wr, K, xa) * scalar_side;
        } else if (type == GgmlType::Q4_K) {
            dst[r] = q4_k_row_scalar(wr, K, xa) * scalar_side;
        } else if (type == GgmlType::F8_E4M3) {
            const float* srow = is_2d_side ? (side + size_t(r / side_bn) * side_stride_k) : side;
            const uint32_t sbk = is_2d_side ? side_bk : 0u;
            dst[r] = f8_e4m3_row_scalar(wr, K, xa, srow, sbk);
        } else {
            float val = generic_row_scalar(type, wr, K, xa, scratch);
            if (is_2d_side) {
                // Rare: 2D side on non-F8 type
                if (scratch.size() < K) scratch.resize(K);
                dequantize_row(type, wr, scratch.data(), K);
                const float* srow = side + size_t(r / side_bn) * side_stride_k;
                val = 0.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    val += scratch[k] * srow[k / side_bk] * xa.f32[k];
                }
            } else {
                val *= scalar_side;
            }
            dst[r] = val;
        }
    }
}

void matvec_rows_batch_dispatch(SimdIsa isa, bool has_bf16, GgmlType type,
                                const uint8_t* mat, uint64_t row_bytes,
                                const float* side, uint32_t side_bn, uint32_t side_bk,
                                uint32_t r_begin, uint32_t r_end, uint32_t K,
                                uint32_t cnt, const QuantAct* const xas[4],
                                float* const dsts[4], std::vector<float>& scratch) {
    if (cnt == 1u) {
        matvec_rows_dispatch(isa, has_bf16, type, mat, row_bytes,
                             side, side_bn, side_bk, r_begin, r_end, K,
                             *xas[0], dsts[0], scratch);
        return;
    }

#if defined(__x86_64__) || defined(_M_X64)
    const bool is_2d_side = (side != nullptr && side_bn > 0u && side_bk > 0u);
    if (type == GgmlType::F8_E4M3 && isa != SimdIsa::Scalar &&
        cnt >= 2u && cnt <= 4u) {
        using F8Dot2BatchFn = void (*)(const uint8_t*, const uint8_t*, uint32_t,
                                       const QuantAct* const[4],
                                       const float*, const float*, uint32_t, float[4][2]);
        F8Dot2BatchFn fn = nullptr;
        if (isa == SimdIsa::Avx512Vnni) {
            if (has_bf16) {
                fn = (cnt == 2u) ? &f8_e4m3_dot2_batch_avx512_bf16<2>
                   : (cnt == 3u) ? &f8_e4m3_dot2_batch_avx512_bf16<3>
                                 : &f8_e4m3_dot2_batch_avx512_bf16<4>;
            } else {
                fn = (cnt == 2u) ? &f8_e4m3_dot2_batch_avx512_f32<2>
                   : (cnt == 3u) ? &f8_e4m3_dot2_batch_avx512_f32<3>
                                 : &f8_e4m3_dot2_batch_avx512_f32<4>;
            }
        } else {
            fn = (cnt == 2u) ? &f8_e4m3_dot2_batch_avx2<2>
               : (cnt == 3u) ? &f8_e4m3_dot2_batch_avx2<3>
                             : &f8_e4m3_dot2_batch_avx2<4>;
        }
        const uint32_t side_stride_k = is_2d_side ? ((K + side_bk - 1u) / side_bk) : 0u;
        const uint32_t sbk = is_2d_side ? side_bk : 0u;
        uint32_t r = r_begin;
        for (; r + 2u <= r_end; r += 2u) {
            const float* srow0 = is_2d_side ? (side + size_t((r + 0u) / side_bn) * side_stride_k) : side;
            const float* srow1 = is_2d_side ? (side + size_t((r + 1u) / side_bn) * side_stride_k) : side;
            float v[4][2];
            fn(mat + uint64_t(r + 0u) * row_bytes,
               mat + uint64_t(r + 1u) * row_bytes,
               K, xas, srow0, srow1, sbk, v);
            for (uint32_t t = 0; t < cnt; ++t) {
                dsts[t][r + 0u] = v[t][0];
                dsts[t][r + 1u] = v[t][1];
            }
        }
        if (r < r_end) {
            if (isa != SimdIsa::Avx512Vnni) {
                using F8Dot1BatchFn = void (*)(const uint8_t*, uint32_t,
                                               const QuantAct* const[4],
                                               const float*, uint32_t, float[4]);
                const F8Dot1BatchFn fn1 = (cnt == 2u) ? &f8_e4m3_dot1_batch_avx2<2>
                                        : (cnt == 3u) ? &f8_e4m3_dot1_batch_avx2<3>
                                                      : &f8_e4m3_dot1_batch_avx2<4>;
                const float* srow0 = is_2d_side ? (side + size_t(r / side_bn) * side_stride_k) : side;
                float v[4];
                fn1(mat + uint64_t(r) * row_bytes, K, xas, srow0, sbk, v);
                for (uint32_t t = 0; t < cnt; ++t) dsts[t][r] = v[t];
            } else {
                for (uint32_t t = 0; t < cnt; ++t) {
                    matvec_rows_dispatch(isa, has_bf16, type, mat, row_bytes,
                                         side, side_bn, side_bk, r, r_end, K,
                                         *xas[t], dsts[t], scratch);
                }
            }
        }
        return;
    }
    if (!is_2d_side && isa != SimdIsa::Scalar && cnt >= 2u && cnt <= 4u) {
        using Dot2BatchFn = void (*)(const uint8_t*, const uint8_t*, uint32_t,
                                     const QuantAct* const[4], float[4][2]);
        using Dot1BatchFn = void (*)(const uint8_t*, uint32_t,
                                     const QuantAct* const[4], float[4]);
        Dot2BatchFn fn2 = nullptr;
        Dot1BatchFn fn1 = nullptr;
#define EMBER_PICK_BATCH(FN) ((cnt == 2u) ? &FN<2> : (cnt == 3u) ? &FN<3> : &FN<4>)
        if (isa == SimdIsa::Avx512Vnni) {
            switch (type) {
            case GgmlType::F32:     fn2 = EMBER_PICK_BATCH(f32_dot2_batch_avx512); break;
            case GgmlType::F16:     fn2 = EMBER_PICK_BATCH(f16_dot2_batch_avx512); break;
            case GgmlType::BF16:
                fn2 = has_bf16 ? EMBER_PICK_BATCH(bf16_dot2_batch_avx512_bf16)
                               : EMBER_PICK_BATCH(bf16_dot2_batch_avx512);
                break;
            case GgmlType::NVFP4:   fn2 = EMBER_PICK_BATCH(nvfp4_dot2_batch_avx512); break;
            case GgmlType::MXFP4:   fn2 = EMBER_PICK_BATCH(mxfp4_dot2_batch_avx512); break;
            case GgmlType::Q8_0:    fn2 = EMBER_PICK_BATCH(q8_0_dot2_batch_avx512); break;
            case GgmlType::Q4_K:    fn2 = EMBER_PICK_BATCH(q4_k_dot2_batch_avx512); break;
            case GgmlType::Q5_K:    fn2 = EMBER_PICK_BATCH(q5_k_dot2_batch_avx512); break;
            case GgmlType::Q6_K:    fn2 = EMBER_PICK_BATCH(q6_k_dot2_batch_avx512); break;
            case GgmlType::IQ4_NL:  fn2 = EMBER_PICK_BATCH(iq4_nl_dot2_batch_avx512); break;
            case GgmlType::IQ4_XS:  fn2 = EMBER_PICK_BATCH(iq4_xs_dot2_batch_avx512); break;
            case GgmlType::Q2_0:    fn2 = EMBER_PICK_BATCH(q2_0_dot2_batch_avx512); break;
            case GgmlType::IQ2_S:   fn2 = EMBER_PICK_BATCH(iq2_s_dot2_batch_avx512); break;
            case GgmlType::IQ3_XXS: fn2 = EMBER_PICK_BATCH(iq3_xxs_dot2_batch_avx512); break;
            case GgmlType::IQ3_S:   fn2 = EMBER_PICK_BATCH(iq3_s_dot2_batch_avx512); break;
            case GgmlType::IQ2_XXS: fn2 = EMBER_PICK_BATCH(iq2_xxs_dot2_batch_avx512); break;
            case GgmlType::IQ2_XS:  fn2 = EMBER_PICK_BATCH(iq2_xs_dot2_batch_avx512); break;
            case GgmlType::IQ1_S:   fn2 = EMBER_PICK_BATCH(iq1_s_dot2_batch_avx512); break;
            case GgmlType::IQ1_M:   fn2 = EMBER_PICK_BATCH(iq1_m_dot2_batch_avx512); break;
            default: break;
            }
        } else {
            switch (type) {
            case GgmlType::F32:     fn2 = EMBER_PICK_BATCH(f32_dot2_batch_avx2); break;
            case GgmlType::F16:     fn2 = EMBER_PICK_BATCH(f16_dot2_batch_avx2); break;
            case GgmlType::BF16:    fn2 = EMBER_PICK_BATCH(bf16_dot2_batch_avx2); break;
            case GgmlType::Q8_0:    fn2 = EMBER_PICK_BATCH(q8_0_dot2_batch_avx2); break;
            case GgmlType::NVFP4:   fn1 = EMBER_PICK_BATCH(nvfp4_dot1_batch_avx2); break;
            case GgmlType::MXFP4:   fn1 = EMBER_PICK_BATCH(mxfp4_dot1_batch_avx2); break;
            case GgmlType::Q4_K:    fn1 = EMBER_PICK_BATCH(q4_k_dot1_batch_avx2); break;
            case GgmlType::Q5_K:    fn1 = EMBER_PICK_BATCH(q5_k_dot1_batch_avx2); break;
            case GgmlType::Q6_K:    fn1 = EMBER_PICK_BATCH(q6_k_dot1_batch_avx2); break;
            case GgmlType::IQ4_NL:  fn1 = EMBER_PICK_BATCH(iq4_nl_dot1_batch_avx2); break;
            case GgmlType::IQ4_XS:  fn1 = EMBER_PICK_BATCH(iq4_xs_dot1_batch_avx2); break;
            case GgmlType::Q2_0:    fn1 = EMBER_PICK_BATCH(q2_0_dot1_batch_avx2); break;
            case GgmlType::IQ2_S:   fn1 = EMBER_PICK_BATCH(iq2_s_dot1_batch_avx2); break;
            case GgmlType::IQ3_XXS: fn1 = EMBER_PICK_BATCH(iq3_xxs_dot1_batch_avx2); break;
            case GgmlType::IQ3_S:   fn1 = EMBER_PICK_BATCH(iq3_s_dot1_batch_avx2); break;
            case GgmlType::IQ2_XXS: fn1 = EMBER_PICK_BATCH(iq2_xxs_dot1_batch_avx2); break;
            case GgmlType::IQ2_XS:  fn1 = EMBER_PICK_BATCH(iq2_xs_dot1_batch_avx2); break;
            case GgmlType::IQ1_S:   fn1 = EMBER_PICK_BATCH(iq1_s_dot1_batch_avx2); break;
            case GgmlType::IQ1_M:   fn1 = EMBER_PICK_BATCH(iq1_m_dot1_batch_avx2); break;
            default: break;
            }
        }
#undef EMBER_PICK_BATCH
        if (fn2 != nullptr) {
            const float scalar_side = (side != nullptr) ? side[0] : 1.0f;
            uint32_t r = r_begin;
            for (; r + 2u <= r_end; r += 2u) {
                float v[4][2];
                fn2(mat + uint64_t(r + 0u) * row_bytes,
                    mat + uint64_t(r + 1u) * row_bytes,
                    K, xas, v);
                for (uint32_t t = 0; t < cnt; ++t) {
                    dsts[t][r + 0u] = v[t][0] * scalar_side;
                    dsts[t][r + 1u] = v[t][1] * scalar_side;
                }
            }
            if (r < r_end) {
                for (uint32_t t = 0; t < cnt; ++t) {
                    matvec_rows_dispatch(isa, has_bf16, type, mat, row_bytes,
                                         side, side_bn, side_bk, r, r_end, K,
                                         *xas[t], dsts[t], scratch);
                }
            }
            return;
        }
        if (fn1 != nullptr) {
            const float scalar_side = (side != nullptr) ? side[0] : 1.0f;
            for (uint32_t r = r_begin; r < r_end; ++r) {
                float v[4];
                fn1(mat + uint64_t(r) * row_bytes, K, xas, v);
                for (uint32_t t = 0; t < cnt; ++t) {
                    dsts[t][r] = v[t] * scalar_side;
                }
            }
            return;
        }
    }
#endif

    // Fallback (Scalar / other types): still keeps [r_begin, r_end) hot in L1/L2 across cnt tokens
    for (uint32_t t = 0; t < cnt; ++t) {
        matvec_rows_dispatch(isa, has_bf16, type, mat, row_bytes,
                             side, side_bn, side_bk, r_begin, r_end, K,
                             *xas[t], dsts[t], scratch);
    }
}

// ---------------------------------------------------------------------------
// Persistent spin-with-backoff thread pool (zero mutex contention when hot)
// ---------------------------------------------------------------------------

class SpinPool {
public:
    explicit SpinPool(uint32_t n_threads)
        : n_threads_(std::max(1u, n_threads)),
          slots_(std::make_unique<WorkerSlot[]>(n_threads_)) {
        workers_.reserve(n_threads_ - 1u);
        for (uint32_t t = 1u; t < n_threads_; ++t) {
            workers_.emplace_back([this, t]() { worker_loop(t); });
        }
    }

    ~SpinPool() {
        stop_.store(true, std::memory_order_seq_cst);
        for (uint32_t t = 1u; t < n_threads_; ++t) {
            auto& sl = slots_[t];
            {
                std::lock_guard<std::mutex> lk(sl.mu);
                sl.gen.fetch_add(1u, std::memory_order_seq_cst);
            }
            sl.cv.notify_one();
        }
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    uint32_t n_threads() const { return n_threads_; }

    void set_active_step(bool active) {
        active_step_.store(active, std::memory_order_release);
    }

    template <typename Fn>
    void parallel_for(uint32_t n_work, Fn&& fn) {
        if (n_work == 0u) return;
        if (n_threads_ <= 1u || n_work <= 1u) {
            fn(0u, 1u);
            return;
        }
        const uint32_t active = std::min(n_threads_, n_work);
        fn_ptr_ = &fn;
        trampoline_ = [](void* p, uint32_t tid, uint32_t nt) {
            (*static_cast<Fn*>(p))(tid, nt);
        };
        active_threads_.store(active, std::memory_order_relaxed);

        const uint64_t my_gen = ++dispatch_gen_;
        // Publish per-worker generation ONLY for workers 1..active-1 so idle workers
        // (tid >= active) are never woken and never contend on the barrier.
        // Full seq_cst Dekker barrier pairs with worker_loop's sleeping.store(1, seq_cst)
        // + gen.load(seq_cst) so x86 cannot reorder sleeping.load() ahead of gen.store().
        for (uint32_t t = 1u; t < active; ++t) {
            slots_[t].gen.store(my_gen, std::memory_order_seq_cst);
        }
        for (uint32_t t = 1u; t < active; ++t) {
            auto& sl = slots_[t];
            if (sl.sleeping.load(std::memory_order_seq_cst) != 0u) {
                std::lock_guard<std::mutex> lk(sl.mu);
                sl.cv.notify_one();
            }
        }

        // Calling thread executes slice 0
        fn(0u, active);

        // Wait only for the active workers 1..active-1 (per-worker cache line, zero
        // cross-worker atomic contention).
        for (uint32_t t = 1u; t < active; ++t) {
            auto& sl = slots_[t];
            while (sl.done_gen.load(std::memory_order_acquire) != my_gen) {
#if defined(__x86_64__) || defined(_M_X64)
                _mm_pause();
#endif
            }
        }
    }

private:
    struct alignas(64) WorkerSlot {
        std::atomic<uint64_t>   gen{0u};
        std::atomic<uint64_t>   done_gen{0u};
        std::atomic<uint32_t>   sleeping{0u};
        std::mutex              mu;
        std::condition_variable cv;
    };

    void worker_loop(uint32_t tid) {
        auto& sl = slots_[tid];
        uint64_t seen_gen = 0u;
        constexpr uint32_t kFastSpinIters = 256u;
        constexpr auto kSpinWindow = std::chrono::microseconds(150);
        constexpr auto kActiveSpinWindow = std::chrono::microseconds(4000);
        while (true) {
            uint64_t cur = sl.gen.load(std::memory_order_acquire);
            if (cur == seen_gen) {
                bool woke = false;
                for (uint32_t s = 0; s < kFastSpinIters; ++s) {
#if defined(__x86_64__) || defined(_M_X64)
                    _mm_pause();
#endif
                    cur = sl.gen.load(std::memory_order_acquire);
                    if (cur != seen_gen) {
                        woke = true;
                        break;
                    }
                }
                if (!woke && !stop_.load(std::memory_order_acquire)) {
                    bool saw_active = active_step_.load(std::memory_order_acquire);
                    const auto t_start = std::chrono::steady_clock::now();
                    while (!woke) {
                        for (uint32_t s = 0; s < kFastSpinIters; ++s) {
#if defined(__x86_64__) || defined(_M_X64)
                            _mm_pause();
#endif
                            cur = sl.gen.load(std::memory_order_acquire);
                            if (cur != seen_gen) {
                                woke = true;
                                break;
                            }
                        }
                        if (woke || stop_.load(std::memory_order_acquire)) break;
                        const bool is_active = active_step_.load(std::memory_order_acquire);
                        if (saw_active && !is_active) break; // step ended -> sleep right away
                        saw_active = is_active;
                        const auto win = is_active ? kActiveSpinWindow : kSpinWindow;
                        if ((std::chrono::steady_clock::now() - t_start) >= win) break;
                    }
                }
                if (!woke) {
                    if (stop_.load(std::memory_order_acquire)) return;
                    sl.sleeping.store(1u, std::memory_order_seq_cst);
                    std::unique_lock<std::mutex> lk(sl.mu);
                    sl.cv.wait(lk, [&]() {
                        return sl.gen.load(std::memory_order_seq_cst) != seen_gen ||
                               stop_.load(std::memory_order_seq_cst);
                    });
                    sl.sleeping.store(0u, std::memory_order_release);
                    cur = sl.gen.load(std::memory_order_acquire);
                }
            }
            if (stop_.load(std::memory_order_acquire)) return;
            seen_gen = cur;

            const uint32_t active = active_threads_.load(std::memory_order_relaxed);
            trampoline_(fn_ptr_, tid, active);
            sl.done_gen.store(cur, std::memory_order_release);
        }
    }

    uint32_t n_threads_;
    std::unique_ptr<WorkerSlot[]> slots_;
    std::vector<std::thread> workers_;
    uint64_t              dispatch_gen_ = 0u;
    std::atomic<uint32_t> active_threads_{1u};
    std::atomic<bool>     active_step_{false};
    std::atomic<bool>     stop_{false};
    void*                 fn_ptr_ = nullptr;
    void (*trampoline_)(void*, uint32_t, uint32_t) = nullptr;
};

} // namespace

// ---------------------------------------------------------------------------
// Public CPUID detection
// ---------------------------------------------------------------------------

const char* simd_isa_name(SimdIsa isa) {
    switch (isa) {
        case SimdIsa::Scalar:     return "scalar";
        case SimdIsa::Avx2:       return "avx2";
        case SimdIsa::Avx2Vnni:   return "avx2+vnni";
        case SimdIsa::Avx512Vnni: return "avx512+vnni";
    }
    return "unknown";
}

bool cpu_supports_isa(SimdIsa isa) {
    if (isa == SimdIsa::Scalar) return true;
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
    if (isa == SimdIsa::Avx512Vnni) {
        return __builtin_cpu_supports("avx512f") &&
               __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512vl") &&
               __builtin_cpu_supports("avx512vnni");
    }
    if (isa == SimdIsa::Avx2Vnni) {
        return __builtin_cpu_supports("avx2") &&
               __builtin_cpu_supports("fma") &&
               __builtin_cpu_supports("avxvnni");
    }
    if (isa == SimdIsa::Avx2) {
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    }
#endif
    return false;
}

SimdIsa detect_simd_isa() {
    if (const char* env = std::getenv("EMBER_CPU_ISA"); env && env[0] != '\0') {
        if (std::strcmp(env, "scalar") == 0) return SimdIsa::Scalar;
        if (std::strcmp(env, "avx2") == 0 && cpu_supports_isa(SimdIsa::Avx2)) {
            return SimdIsa::Avx2;
        }
        if ((std::strcmp(env, "avx2+vnni") == 0 || std::strcmp(env, "avx2vnni") == 0 ||
             std::strcmp(env, "avx2_vnni") == 0) &&
            cpu_supports_isa(SimdIsa::Avx2Vnni)) {
            return SimdIsa::Avx2Vnni;
        }
        if ((std::strcmp(env, "avx512") == 0 || std::strcmp(env, "avx512+vnni") == 0 ||
             std::strcmp(env, "avx512vnni") == 0) &&
            cpu_supports_isa(SimdIsa::Avx512Vnni)) {
            return SimdIsa::Avx512Vnni;
        }
    }
    if (cpu_supports_isa(SimdIsa::Avx512Vnni)) return SimdIsa::Avx512Vnni;
    if (cpu_supports_isa(SimdIsa::Avx2Vnni)) return SimdIsa::Avx2Vnni;
    if (cpu_supports_isa(SimdIsa::Avx2)) return SimdIsa::Avx2;
    return SimdIsa::Scalar;
}

bool cpu_has_avx512_bf16() {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512bf16");
#else
    return false;
#endif
}

// ---------------------------------------------------------------------------
// CpuMoeExecutor::Impl
// ---------------------------------------------------------------------------

struct CpuMoeExecutor::Impl {
    SimdIsa  isa;
    bool     has_bf16;
    SpinPool pool;

    // Reusable per-step scratch (avoids heap allocs on decode hot path)
    struct ColdItem {
        uint32_t token;
        uint32_t expert;
        float    weight;
    };
    struct ColdGroup {
        uint32_t expert;
        uint32_t cnt;      // 1..4 tokens sharing this expert
        uint32_t items[4]; // indices into cold_items
    };
    std::vector<ColdItem>            cold_items;
    std::vector<uint32_t>            cold_order;
    std::vector<ColdGroup>           cold_groups;
    std::vector<uint8_t>             tok_has_cold;
    std::vector<uint32_t>            cold_tokens;  // compact sorted list of tokens with cold experts
    std::vector<uint32_t>            tok_c_begin;  // [M] start index in cold_items
    std::vector<uint32_t>            tok_c_end;    // [M] end index in cold_items
    std::vector<float>               x_stage;      // [M * H] L1/L2-cached stage of cold task.x rows
    std::vector<float>               y_accum;      // [M * H] L1/L2-cached accumulation buffer for task.y_cold
    std::vector<QuantAct>            x_acts;       // [M]
    std::vector<std::vector<float>>  gu_act;       // [n_cold][F]
    std::vector<QuantAct>            gu_qacts;     // [n_cold]
    std::vector<std::vector<float>>  t_gate;       // [n_threads][4 * F]
    std::vector<std::vector<float>>  t_up;         // [n_threads][4 * F]
    std::vector<std::vector<float>>  t_down;       // [n_threads][4 * H]
    std::vector<std::vector<float>>  t_scratch;    // [n_threads][max(H, F)]

    // Reusable scratch for FITQ cold-expert execution (zero per-layer heap allocs)
    struct FitqRowSlice {
        uint32_t item;
        uint32_t row0;
        uint32_t nrows;
    };
    std::vector<int8_t>              fitq_a_gu;
    std::vector<fitq::A8Stats>       fitq_st_gu;
    std::vector<float>               fitq_gu;
    std::vector<float>               fitq_h;
    std::vector<int8_t>              fitq_a_dn;
    std::vector<fitq::A8Stats>       fitq_st_dn;
    std::vector<float>               fitq_yd;
    std::vector<std::vector<float>>  fitq_t_xt;
    std::vector<std::vector<int32_t>> fitq_t_acc;
    std::vector<FitqRowSlice>        fitq_slices;

    Impl(uint32_t n_threads, int isa_override)
        : isa(isa_override >= 0 ? static_cast<SimdIsa>(isa_override) : detect_simd_isa()),
          has_bf16(cpu_has_avx512_bf16()),
          pool(pick_threads(n_threads)) {
        (void)luts(); // initialize LUTs eagerly at construction
        const uint32_t nt = pool.n_threads();
        t_gate.resize(nt);
        t_up.resize(nt);
        t_down.resize(nt);
        t_scratch.resize(nt);
    }

    static uint32_t detect_physical_cores() {
#if defined(__linux__)
        std::ifstream in("/proc/cpuinfo");
        if (in) {
            std::set<std::pair<int, int>> cores;
            int phys_id = 0;
            int core_id = -1;
            std::string line;
            auto flush = [&]() {
                if (core_id >= 0) {
                    cores.emplace(phys_id, core_id);
                    core_id = -1;
                }
            };
            while (std::getline(in, line)) {
                if (line.empty()) {
                    flush();
                    phys_id = 0;
                    continue;
                }
                const auto colon = line.find(':');
                if (colon == std::string::npos) continue;
                const std::string key = line.substr(0, colon);
                const std::string val = line.substr(colon + 1);
                if (key.find("physical id") != std::string::npos) {
                    phys_id = std::atoi(val.c_str());
                } else if (key.find("core id") != std::string::npos) {
                    core_id = std::atoi(val.c_str());
                }
            }
            flush();
            if (!cores.empty()) return uint32_t(cores.size());
        }
#endif
        return 0u;
    }

    static uint32_t pick_threads(uint32_t req) {
        if (req > 0u) return std::min(req, 64u);
        const uint32_t phys = detect_physical_cores();
        if (phys > 0u) {
            // Match actual physical cores (avoids SMT oversubscription on 4C/8T and 6C/12T
            // CPUs while capping to 16 to stay polite and avoid cross-CCD/NUMA stalls).
            return std::max(1u, std::min(16u, phys));
        }
        const uint32_t hw = std::thread::hardware_concurrency();
        if (hw == 0u) return 8u;
        const uint32_t polite = (hw >= 8u) ? std::min(16u, hw / 2u) : hw;
        return std::max(1u, polite);
    }
};

CpuMoeExecutor::CpuMoeExecutor(uint32_t n_threads, int isa_override)
    : impl_(std::make_unique<Impl>(n_threads, isa_override)) {}

CpuMoeExecutor::~CpuMoeExecutor() = default;

uint32_t CpuMoeExecutor::n_threads() const { return impl_->pool.n_threads(); }
SimdIsa  CpuMoeExecutor::isa() const { return impl_->isa; }
void     CpuMoeExecutor::set_active_step(bool active) { impl_->pool.set_active_step(active); }

void CpuMoeExecutor::parallel_memcpy(void* dst, const void* src, uint64_t bytes) {
    if (bytes == 0u) return;
    auto* d = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);
    if (bytes < (256ull << 10) || impl_->pool.n_threads() <= 1u) {
        std::memcpy(d, s, size_t(bytes));
        return;
    }
    const uint32_t nt = std::min<uint32_t>(impl_->pool.n_threads(), 8u);
    impl_->pool.parallel_for(nt, [&](uint32_t tid, uint32_t active) {
        const uint64_t off0 = (bytes * tid) / active;
        const uint64_t off1 = (bytes * (tid + 1u)) / active;
        if (off1 > off0) std::memcpy(d + off0, s + off0, size_t(off1 - off0));
    });
}

void CpuMoeExecutor::parallel_for_items(uint32_t count,
                                        void (*fn)(uint32_t begin, uint32_t end, void* ctx),
                                        void* ctx) {
    if (count == 0u || !fn) return;
    if (count == 1u || impl_->pool.n_threads() <= 1u) {
        fn(0u, count, ctx);
        return;
    }
    impl_->pool.parallel_for(count, [&](uint32_t tid, uint32_t active) {
        const uint32_t i0 = (count * tid) / active;
        const uint32_t i1 = (count * (tid + 1u)) / active;
        if (i1 > i0) fn(i0, i1, ctx);
    });
}

CpuMoeStats CpuMoeExecutor::run(const CpuMoeTask& task) {
    CpuMoeStats stats{};
    if (task.M == 0u || task.k == 0u || task.H == 0u || task.F == 0u) return stats;

    auto& st = *impl_;
    st.cold_items.clear();
    st.tok_has_cold.assign(task.M, 0u);
    st.cold_tokens.clear();

    // 1. Collect all cold (token, expert, weight) items and sort by (token, ascending expert)
    for (uint32_t m = 0; m < task.M; ++m) {
        bool has = false;
        for (uint32_t j = 0; j < task.k; ++j) {
            const int32_t eid = task.ids[size_t(m) * task.k + j];
            if (eid < 0 || uint32_t(eid) >= task.E) continue;
            if (task.resident_mask && task.resident_mask[eid] != 0u) continue;
            st.cold_items.push_back({m, uint32_t(eid), task.weights[size_t(m) * task.k + j]});
            has = true;
        }
        if (has) {
            st.tok_has_cold[m] = 1u;
            st.cold_tokens.push_back(m);
        }
    }

    const uint32_t n_cold = uint32_t(st.cold_items.size());
    if (n_cold == 0u) {
        std::memset(task.y_cold, 0, size_t(task.M) * task.H * sizeof(float));
        return stats;
    }

    std::sort(st.cold_items.begin(), st.cold_items.end(),
              [](const Impl::ColdItem& a, const Impl::ColdItem& b) {
                  if (a.token != b.token) return a.token < b.token;
                  return a.expert < b.expert;
              });

    stats.cold_expert_evals = n_cold;
    // Build expert-grouped schedule for M > 1 (deduplicates shared cold experts across MTP/batch tokens)
    // and count unique cold experts without heap allocations.
    bool use_grouped = false;
    st.cold_groups.clear();
    if (task.M > 1u) {
        st.cold_order.resize(n_cold);
        for (uint32_t i = 0; i < n_cold; ++i) st.cold_order[i] = i;
        std::sort(st.cold_order.begin(), st.cold_order.end(),
                  [&](uint32_t a, uint32_t b) {
                      const auto& ia = st.cold_items[a];
                      const auto& ib = st.cold_items[b];
                      if (ia.expert != ib.expert) return ia.expert < ib.expert;
                      return ia.token < ib.token;
                  });
        uint32_t uniq = 0u;
        uint32_t i = 0u;
        while (i < n_cold) {
            const uint32_t eid = st.cold_items[st.cold_order[i]].expert;
            ++uniq;
            while (i < n_cold && st.cold_items[st.cold_order[i]].expert == eid) {
                Impl::ColdGroup grp{};
                grp.expert = eid;
                grp.cnt = 0u;
                while (i < n_cold && st.cold_items[st.cold_order[i]].expert == eid && grp.cnt < 4u) {
                    grp.items[grp.cnt++] = st.cold_order[i++];
                }
                st.cold_groups.push_back(grp);
            }
        }
        stats.cold_unique_experts = uniq;
        use_grouped = (st.cold_groups.size() < n_cold);
    } else {
        // M == 1: cold_items is already sorted by ascending expert_id (all unique unless router repeated)
        uint32_t uniq = 0u;
        for (uint32_t i = 0; i < n_cold; ++i) {
            if (i == 0u || st.cold_items[i].expert != st.cold_items[i - 1u].expert) ++uniq;
        }
        stats.cold_unique_experts = uniq;
    }

    const auto& gu_ti = ggml_type_info(task.gu_type);
    const auto& dn_ti = ggml_type_info(task.down_type);
    const uint64_t gu_row_bytes = (uint64_t(task.H) / gu_ti.block_size) * gu_ti.type_size;
    const uint64_t dn_row_bytes = (uint64_t(task.F) / dn_ti.block_size) * dn_ti.type_size;

    auto needs_q8_act = [](GgmlType t) {
        return t == GgmlType::Q4_K || t == GgmlType::Q5_K ||
               t == GgmlType::Q6_K || t == GgmlType::Q8_0 ||
               t == GgmlType::MXFP4 ||
               t == GgmlType::IQ4_NL || t == GgmlType::IQ4_XS ||
               t == GgmlType::Q2_0 || t == GgmlType::IQ2_S ||
               t == GgmlType::IQ3_XXS || t == GgmlType::IQ3_S ||
               t == GgmlType::IQ2_XXS || t == GgmlType::IQ2_XS ||
               t == GgmlType::IQ1_S || t == GgmlType::IQ1_M;
    };
    const bool gu_need_nv = (task.gu_type == GgmlType::NVFP4);
    const bool gu_need_q8 = needs_q8_act(task.gu_type);
    const bool gu_need_bf16 = ((task.gu_type == GgmlType::F8_E4M3 || task.gu_type == GgmlType::BF16) &&
                               st.isa == SimdIsa::Avx512Vnni && st.has_bf16);

    const bool dn_need_nv = (task.down_type == GgmlType::NVFP4);
    const bool dn_need_q8 = needs_q8_act(task.down_type);
    const bool dn_need_bf16 = ((task.down_type == GgmlType::F8_E4M3 || task.down_type == GgmlType::BF16) &&
                               st.isa == SimdIsa::Avx512Vnni && st.has_bf16);

    // 2. Stage cold tokens' input activations once from coherent/WC host memory into
    //    L1/L2-cached scratch, then prepare quantized activations once per cold token.
    const uint32_t n_cold_toks = uint32_t(st.cold_tokens.size());
    st.x_stage.resize(size_t(task.M) * task.H);
    if (st.x_acts.size() < task.M) st.x_acts.resize(task.M);
    for (uint32_t ti = 0; ti < n_cold_toks; ++ti) {
        const uint32_t m = st.cold_tokens[ti];
        float* xm = st.x_stage.data() + size_t(m) * task.H;
        std::memcpy(xm, task.x + size_t(m) * task.H, size_t(task.H) * sizeof(float));
        st.x_acts[m].prepare(xm, task.H, gu_need_q8, gu_need_nv, gu_need_bf16);
    }

    if (st.gu_act.size() < n_cold) st.gu_act.resize(n_cold);
    if (st.gu_qacts.size() < n_cold) st.gu_qacts.resize(n_cold);
    for (uint32_t c = 0; c < n_cold; ++c) {
        if (st.gu_act[c].size() < task.F) st.gu_act[c].resize(task.F);
    }

    // Ensure per-thread scratch (4x rows for grouped multi-token batching when M > 1)
    const uint32_t nt = st.pool.n_threads();
    const uint32_t mult = use_grouped ? 4u : 1u;
    for (uint32_t t = 0; t < nt; ++t) {
        if (st.t_gate[t].size() < size_t(mult) * task.F) st.t_gate[t].resize(size_t(mult) * task.F);
        if (st.t_up[t].size() < size_t(mult) * task.F) st.t_up[t].resize(size_t(mult) * task.F);
        if (st.t_down[t].size() < size_t(mult) * task.H) st.t_down[t].resize(size_t(mult) * task.H);
        const uint32_t max_k = std::max(task.H, task.F);
        if (st.t_scratch[t].size() < max_k) st.t_scratch[t].resize(max_k);
    }

    // 3. SWEEP 1 (1 barrier): gate + up + SiLU for ALL cold items in parallel!
    // Partition in blocks of 4 rows so SIMD 4-row/2-row unrolls stay aligned.
    const uint32_t F_blocks = (task.F + 3u) / 4u;
    if (use_grouped) {
        const uint32_t n_groups = uint32_t(st.cold_groups.size());
        const uint32_t total_gu_blocks = n_groups * F_blocks;
        st.pool.parallel_for(total_gu_blocks, [&](uint32_t tid, uint32_t active) {
            const uint32_t b0 = (total_gu_blocks * tid) / active;
            const uint32_t b1 = (total_gu_blocks * (tid + 1u)) / active;
            float* gbase = st.t_gate[tid].data();
            float* ubase = st.t_up[tid].data();
            auto& scr = st.t_scratch[tid];

            uint32_t bi = b0;
            while (bi < b1) {
                const uint32_t gi = bi / F_blocks;
                const uint32_t fb_start = bi - gi * F_blocks;
                const uint32_t fb_end = std::min(F_blocks, fb_start + (b1 - bi));
                const uint32_t r0 = fb_start * 4u;
                const uint32_t r1 = std::min(task.F, fb_end * 4u);

                const auto& grp = st.cold_groups[gi];
                const HostExpert& ex = task.experts[grp.expert];
                if (grp.cnt == 1u) {
                    const uint32_t c = grp.items[0];
                    const QuantAct& xa = st.x_acts[st.cold_items[c].token];
                    matvec_rows_dispatch(st.isa, st.has_bf16, task.gu_type,
                                         ex.gate, gu_row_bytes, ex.side_gate,
                                         ex.side_block_n, ex.side_block_k,
                                         r0, r1, task.H, xa, gbase, scr);
                    matvec_rows_dispatch(st.isa, st.has_bf16, task.gu_type,
                                         ex.up, gu_row_bytes, ex.side_up,
                                         ex.side_block_n, ex.side_block_k,
                                         r0, r1, task.H, xa, ubase, scr);
                    float* dst = st.gu_act[c].data();
                    for (uint32_t r = r0; r < r1; ++r) {
                        dst[r] = silu_f32(gbase[r]) * ubase[r];
                    }
                } else {
                    const QuantAct* xas[4]{};
                    float* gdsts[4]{};
                    float* udsts[4]{};
                    for (uint32_t t = 0; t < grp.cnt; ++t) {
                        xas[t]   = &st.x_acts[st.cold_items[grp.items[t]].token];
                        gdsts[t] = gbase + size_t(t) * task.F;
                        udsts[t] = ubase + size_t(t) * task.F;
                    }
                    matvec_rows_batch_dispatch(st.isa, st.has_bf16, task.gu_type,
                                               ex.gate, gu_row_bytes, ex.side_gate,
                                               ex.side_block_n, ex.side_block_k,
                                               r0, r1, task.H, grp.cnt, xas, gdsts, scr);
                    matvec_rows_batch_dispatch(st.isa, st.has_bf16, task.gu_type,
                                               ex.up, gu_row_bytes, ex.side_up,
                                               ex.side_block_n, ex.side_block_k,
                                               r0, r1, task.H, grp.cnt, xas, udsts, scr);
                    for (uint32_t t = 0; t < grp.cnt; ++t) {
                        float* dst = st.gu_act[grp.items[t]].data();
                        const float* gb = gdsts[t];
                        const float* ub = udsts[t];
                        for (uint32_t r = r0; r < r1; ++r) {
                            dst[r] = silu_f32(gb[r]) * ub[r];
                        }
                    }
                }
                bi += (fb_end - fb_start);
            }
        });
    } else {
        const uint32_t total_gu_blocks = n_cold * F_blocks;
        st.pool.parallel_for(total_gu_blocks, [&](uint32_t tid, uint32_t active) {
            const uint32_t b0 = (total_gu_blocks * tid) / active;
            const uint32_t b1 = (total_gu_blocks * (tid + 1u)) / active;
            float* gbuf = st.t_gate[tid].data();
            float* ubuf = st.t_up[tid].data();
            auto& scr = st.t_scratch[tid];

            uint32_t bi = b0;
            while (bi < b1) {
                const uint32_t c = bi / F_blocks;
                const uint32_t fb_start = bi - c * F_blocks;
                const uint32_t fb_end = std::min(F_blocks, fb_start + (b1 - bi));
                const uint32_t r0 = fb_start * 4u;
                const uint32_t r1 = std::min(task.F, fb_end * 4u);

                const auto& item = st.cold_items[c];
                const HostExpert& ex = task.experts[item.expert];
                const QuantAct& xa = st.x_acts[item.token];

                matvec_rows_dispatch(st.isa, st.has_bf16, task.gu_type,
                                     ex.gate, gu_row_bytes, ex.side_gate,
                                     ex.side_block_n, ex.side_block_k,
                                     r0, r1, task.H, xa, gbuf, scr);
                matvec_rows_dispatch(st.isa, st.has_bf16, task.gu_type,
                                     ex.up, gu_row_bytes, ex.side_up,
                                     ex.side_block_n, ex.side_block_k,
                                     r0, r1, task.H, xa, ubuf, scr);

                float* dst = st.gu_act[c].data();
                for (uint32_t r = r0; r < r1; ++r) {
                    dst[r] = silu_f32(gbuf[r]) * ubuf[r];
                }
                bi += (fb_end - fb_start);
            }
        });
    }

    // 4. Quantize gu_act[c] for down projection (small F=512..640; parallel if n_cold >= 4)
    if (n_cold >= 4u) {
        st.pool.parallel_for(n_cold, [&](uint32_t tid, uint32_t active) {
            const uint32_t c0 = (n_cold * tid) / active;
            const uint32_t c1 = (n_cold * (tid + 1u)) / active;
            for (uint32_t c = c0; c < c1; ++c) {
                st.gu_qacts[c].prepare(st.gu_act[c].data(), task.F,
                                       dn_need_q8, dn_need_nv, dn_need_bf16);
            }
        });
    } else {
        for (uint32_t c = 0; c < n_cold; ++c) {
            st.gu_qacts[c].prepare(st.gu_act[c].data(), task.F,
                                   dn_need_q8, dn_need_nv, dn_need_bf16);
        }
    }

    // 5. SWEEP 2 (1 barrier): down projection + deterministic ascending-expert-order sum
    //    into L1/L2-cached st.y_accum (eliminating direct RMW on WC/coherent task.y_cold).
    st.y_accum.resize(size_t(task.M) * task.H);
    const uint32_t H_blocks = (task.H + 3u) / 4u;
    if (use_grouped) {
        // Each thread owns a disjoint output row slice [r0, r1) across all cold tokens and walks
        // cold_groups in STRICT ascending expert_id order (bit-identical to M=1 accumulation!).
        const uint32_t n_groups = uint32_t(st.cold_groups.size());
        st.pool.parallel_for(H_blocks, [&](uint32_t tid, uint32_t active) {
            const uint32_t hb0 = (H_blocks * tid) / active;
            const uint32_t hb1 = (H_blocks * (tid + 1u)) / active;
            const uint32_t r0 = hb0 * 4u;
            const uint32_t r1 = std::min(task.H, hb1 * 4u);
            if (r0 >= r1) return;

            for (uint32_t ti = 0; ti < n_cold_toks; ++ti) {
                const uint32_t m = st.cold_tokens[ti];
                float* ym = st.y_accum.data() + size_t(m) * task.H;
                for (uint32_t r = r0; r < r1; ++r) ym[r] = 0.0f;
            }

            float* dbase = st.t_down[tid].data();
            auto& scr = st.t_scratch[tid];

            for (uint32_t gi = 0; gi < n_groups; ++gi) {
                const auto& grp = st.cold_groups[gi];
                const HostExpert& ex = task.experts[grp.expert];
                if (grp.cnt == 1u) {
                    const uint32_t c = grp.items[0];
                    const auto& item = st.cold_items[c];
                    matvec_rows_dispatch(st.isa, st.has_bf16, task.down_type,
                                         ex.down, dn_row_bytes, ex.side_down,
                                         ex.side_block_n, ex.side_block_k,
                                         r0, r1, task.F, st.gu_qacts[c], dbase, scr);
                    float* ym = st.y_accum.data() + size_t(item.token) * task.H;
                    const float w = item.weight;
                    for (uint32_t r = r0; r < r1; ++r) ym[r] += w * dbase[r];
                } else {
                    const QuantAct* xas[4]{};
                    float* ddsts[4]{};
                    for (uint32_t t = 0; t < grp.cnt; ++t) {
                        xas[t]   = &st.gu_qacts[grp.items[t]];
                        ddsts[t] = dbase + size_t(t) * task.H;
                    }
                    matvec_rows_batch_dispatch(st.isa, st.has_bf16, task.down_type,
                                               ex.down, dn_row_bytes, ex.side_down,
                                               ex.side_block_n, ex.side_block_k,
                                               r0, r1, task.F, grp.cnt, xas, ddsts, scr);
                    for (uint32_t t = 0; t < grp.cnt; ++t) {
                        const auto& item = st.cold_items[grp.items[t]];
                        float* ym = st.y_accum.data() + size_t(item.token) * task.H;
                        const float w = item.weight;
                        const float* db = ddsts[t];
                        for (uint32_t r = r0; r < r1; ++r) ym[r] += w * db[r];
                    }
                }
            }
        });
    } else {
        // Build per-token [c_begin, c_end) ranges (cold_items is sorted by (token, ascending expert)).
        st.tok_c_begin.resize(task.M);
        st.tok_c_end.resize(task.M);
        {
            uint32_t idx = 0u;
            for (uint32_t m = 0; m < task.M; ++m) {
                st.tok_c_begin[m] = idx;
                while (idx < n_cold && st.cold_items[idx].token == m) ++idx;
                st.tok_c_end[m] = idx;
            }
        }

        const uint32_t total_dn_blocks = n_cold_toks * H_blocks;
        st.pool.parallel_for(total_dn_blocks, [&](uint32_t tid, uint32_t active) {
            const uint32_t b0 = (total_dn_blocks * tid) / active;
            const uint32_t b1 = (total_dn_blocks * (tid + 1u)) / active;
            float* dbuf = st.t_down[tid].data();
            auto& scr = st.t_scratch[tid];

            uint32_t bi = b0;
            while (bi < b1) {
                const uint32_t ti = bi / H_blocks;
                const uint32_t m = st.cold_tokens[ti];
                const uint32_t hb_start = bi - ti * H_blocks;
                const uint32_t hb_end = std::min(H_blocks, hb_start + (b1 - bi));
                const uint32_t r0 = hb_start * 4u;
                const uint32_t r1 = std::min(task.H, hb_end * 4u);

                const uint32_t cb = st.tok_c_begin[m];
                const uint32_t ce = st.tok_c_end[m];
                float* ym = st.y_accum.data() + size_t(m) * task.H;
                for (uint32_t r = r0; r < r1; ++r) ym[r] = 0.0f;

                // Accumulate in STRICT ascending expert_id order (bit-deterministic!)
                for (uint32_t c = cb; c < ce; ++c) {
                    const auto& item = st.cold_items[c];
                    const HostExpert& ex = task.experts[item.expert];
                    matvec_rows_dispatch(st.isa, st.has_bf16, task.down_type,
                                         ex.down, dn_row_bytes, ex.side_down,
                                         ex.side_block_n, ex.side_block_k,
                                         r0, r1, task.F, st.gu_qacts[c], dbuf, scr);
                    const float w = item.weight;
                    for (uint32_t r = r0; r < r1; ++r) {
                        ym[r] += w * dbuf[r];
                    }
                }
                bi += (hb_end - hb_start);
            }
        });
    }

    // One write-only sequential stream per token to mapped/coherent task.y_cold.
    for (uint32_t m = 0; m < task.M; ++m) {
        float* dst = task.y_cold + size_t(m) * task.H;
        if (st.tok_has_cold[m]) {
            std::memcpy(dst, st.y_accum.data() + size_t(m) * task.H,
                        size_t(task.H) * sizeof(float));
        } else {
            std::memset(dst, 0, size_t(task.H) * sizeof(float));
        }
    }

    return stats;
}

CpuMoeStats CpuMoeExecutor::run_fitq(const CpuFitqMoeTask& task) {
    Impl& st = *impl_;
    CpuMoeStats stats{};
    if (task.M == 0u || task.topk == 0u || task.H == 0u || task.F == 0u) return stats;
    if (!task.x || !task.ids || !task.weights || !task.y_cold || !task.experts) {
        throw std::runtime_error("cpu_moe run_fitq: null task pointer");
    }

    st.cold_items.clear();
    st.tok_has_cold.assign(task.M, 0u);
    st.cold_tokens.clear();
    const uint32_t total_slots = task.M * task.topk;
    st.cold_items.reserve(total_slots);
    for (uint32_t m = 0; m < task.M; ++m) {
        bool has = false;
        for (uint32_t k = 0; k < task.topk; ++k) {
            const int32_t eid = task.ids[size_t(m) * task.topk + k];
            if (eid < 0) continue;
            if (task.resident_mask && task.resident_mask[eid] != 0u) continue;
            st.cold_items.push_back({m, uint32_t(eid), task.weights[size_t(m) * task.topk + k]});
            has = true;
        }
        if (has) {
            st.tok_has_cold[m] = 1u;
            st.cold_tokens.push_back(m);
        }
    }
    if (st.cold_items.empty()) {
        std::memset(task.y_cold, 0, size_t(task.M) * task.H * sizeof(float));
        return stats;
    }

    // Sort by (token, ascending expert_id) so reduction matches GPU k_fitq_moe_reduce.
    std::sort(st.cold_items.begin(), st.cold_items.end(), [](const Impl::ColdItem& a, const Impl::ColdItem& b) {
        if (a.token != b.token) return a.token < b.token;
        return a.expert < b.expert;
    });
    const uint32_t n_cold = uint32_t(st.cold_items.size());
    stats.cold_expert_evals = n_cold;
    // Build expert-grouped schedule for M > 1 so shared cold FITQ experts unpack once across 2..4 tokens.
    st.cold_groups.clear();
    if (task.M > 1u) {
        st.cold_order.resize(n_cold);
        for (uint32_t i = 0; i < n_cold; ++i) st.cold_order[i] = i;
        std::sort(st.cold_order.begin(), st.cold_order.end(),
                  [&](uint32_t a, uint32_t b) {
                      const auto& ia = st.cold_items[a];
                      const auto& ib = st.cold_items[b];
                      if (ia.expert != ib.expert) return ia.expert < ib.expert;
                      return ia.token < ib.token;
                  });
        uint32_t uniq = 0u;
        uint32_t i = 0u;
        while (i < n_cold) {
            const uint32_t eid = st.cold_items[st.cold_order[i]].expert;
            ++uniq;
            while (i < n_cold && st.cold_items[st.cold_order[i]].expert == eid) {
                Impl::ColdGroup grp{};
                grp.expert = eid;
                grp.cnt = 0u;
                while (i < n_cold && st.cold_items[st.cold_order[i]].expert == eid && grp.cnt < 4u) {
                    grp.items[grp.cnt++] = st.cold_order[i++];
                }
                st.cold_groups.push_back(grp);
            }
        }
        stats.cold_unique_experts = uniq;
    } else {
        uint32_t uniq = 0u;
        for (uint32_t i = 0; i < n_cold; ++i) {
            if (i == 0u || st.cold_items[i].expert != st.cold_items[i - 1u].expert) ++uniq;
            Impl::ColdGroup grp{};
            grp.expert = st.cold_items[i].expert;
            grp.cnt = 1u;
            grp.items[0] = i;
            st.cold_groups.push_back(grp);
        }
        stats.cold_unique_experts = uniq;
    }
    const uint32_t n_groups = uint32_t(st.cold_groups.size());

    // Step 1: rotate + quantize ONLY tokens that actually have cold experts (zero heap allocs).
    // Note: fitq::rotate_quantize copies task.x into cached st.fitq_t_xt[tid] once via std::memcpy
    // before running the Hadamard rotation and A8 quantization in-place on cached scratch.
    const uint32_t n_threads = st.pool.n_threads();
    if (st.fitq_t_xt.size() < n_threads) st.fitq_t_xt.resize(n_threads);
    if (st.fitq_t_acc.size() < n_threads) st.fitq_t_acc.resize(n_threads);
    st.fitq_a_gu.resize(size_t(task.M) * task.H);
    st.fitq_st_gu.resize(task.M);
    const uint32_t n_cold_toks = uint32_t(st.cold_tokens.size());
    if (n_cold_toks == 1u) {
        const uint32_t m = st.cold_tokens[0];
        if (st.fitq_t_xt[0].size() < task.H) st.fitq_t_xt[0].resize(task.H);
        st.fitq_st_gu[m] = fitq::rotate_quantize(
            task.x + size_t(m) * task.H, task.H, task.gu_in_signs, task.gu_rot_in,
            st.fitq_t_xt[0].data(), st.fitq_a_gu.data() + size_t(m) * task.H);
    } else {
        st.pool.parallel_for(n_cold_toks, [&](uint32_t tid, uint32_t active) {
            const uint32_t i0 = (n_cold_toks * tid) / active;
            const uint32_t i1 = (n_cold_toks * (tid + 1u)) / active;
            auto& xt = st.fitq_t_xt[tid];
            if (xt.size() < task.H) xt.resize(task.H);
            for (uint32_t i = i0; i < i1; ++i) {
                const uint32_t m = st.cold_tokens[i];
                st.fitq_st_gu[m] = fitq::rotate_quantize(
                    task.x + size_t(m) * task.H, task.H, task.gu_in_signs, task.gu_rot_in,
                    xt.data(), st.fitq_a_gu.data() + size_t(m) * task.H);
            }
        });
    }

    auto pick_fitq_rb = [](const fitq::MatrixView& w) -> uint32_t {
        const uint32_t min_rb = std::max<uint32_t>(32u, w.rot_out);
        const uint32_t pref_rb = std::max<uint32_t>(64u, min_rb);
        if (w.N % pref_rb == 0u) return pref_rb;
        if (w.N % min_rb == 0u) return min_rb;
        return w.N;
    };
    auto slice_fitq_mat = [](const fitq::MatrixView& w, uint32_t row0,
                             uint32_t nrows) -> fitq::MatrixView {
        fitq::MatrixView sub = w;
        sub.N = nrows;
        sub.s_row = w.s_row + row0;
        if (w.code == fitq::kPlain8) {
            sub.data = static_cast<const uint8_t*>(w.data) + uint64_t(row0) * w.K;
        } else {
            const uint64_t nt = w.K / 16u;
            const uint64_t W = fitq::kCodes[w.code].W;
            const uint64_t tile_row0 = row0 / 16u;
            sub.data = static_cast<const uint32_t*>(w.data) + tile_row0 * nt * W;
        }
        if (w.rot_out > 1u && w.out_signs != nullptr) {
            sub.out_signs = w.out_signs + (row0 >> 5);
        }
        return sub;
    };

    // Step 2a: gate_up across (cold_group, row_block) so shared cold experts unpack once across 2..4 tokens.
    const FitqIsa fisa = fitq_best_isa();
    const uint32_t gu_N = 2u * task.F;
    st.fitq_gu.resize(size_t(n_cold) * gu_N);
    st.fitq_h.resize(size_t(n_cold) * task.F);
    st.fitq_a_dn.resize(size_t(n_cold) * task.F);
    st.fitq_st_dn.resize(n_cold);
    st.fitq_yd.resize(size_t(n_cold) * task.H);

    st.fitq_slices.clear();
    for (uint32_t gi = 0; gi < n_groups; ++gi) {
        const auto& gu_mat = task.experts[st.cold_groups[gi].expert].gate_up;
        const uint32_t rb = pick_fitq_rb(gu_mat);
        for (uint32_t r0 = 0; r0 < gu_N; r0 += rb) {
            st.fitq_slices.push_back({gi, r0, std::min<uint32_t>(rb, gu_N - r0)});
        }
    }
    const uint32_t n_gu_slices = uint32_t(st.fitq_slices.size());
    st.pool.parallel_for(n_gu_slices, [&](uint32_t tid, uint32_t active) {
        const uint32_t s0 = (n_gu_slices * tid) / active;
        const uint32_t s1 = (n_gu_slices * (tid + 1u)) / active;
        auto& acc = st.fitq_t_acc[tid];
        for (uint32_t si = s0; si < s1; ++si) {
            const auto sl = st.fitq_slices[si];
            const auto& grp = st.cold_groups[sl.item];
            const fitq::MatrixView sub = slice_fitq_mat(task.experts[grp.expert].gate_up,
                                                        sl.row0, sl.nrows);
            const size_t need_acc = size_t(grp.cnt) * sl.nrows;
            if (acc.size() < need_acc) acc.resize(need_acc);
            if (grp.cnt == 1u) {
                const uint32_t c = grp.items[0];
                const auto& item = st.cold_items[c];
                fitq_accumulate(fisa, sub, st.fitq_a_gu.data() + size_t(item.token) * task.H,
                                task.H, 1u, acc.data());
                fitq::finish_rows(sub, acc.data(), st.fitq_st_gu[item.token],
                                  st.fitq_gu.data() + size_t(c) * gu_N + sl.row0);
            } else {
                const int8_t* a_ptrs[4]{};
                const fitq::A8Stats* st_ptrs[4]{};
                float* y_ptrs[4]{};
                for (uint32_t t = 0; t < grp.cnt; ++t) {
                    const uint32_t c = grp.items[t];
                    const uint32_t tok = st.cold_items[c].token;
                    a_ptrs[t] = st.fitq_a_gu.data() + size_t(tok) * task.H;
                    st_ptrs[t] = &st.fitq_st_gu[tok];
                    y_ptrs[t] = st.fitq_gu.data() + size_t(c) * gu_N + sl.row0;
                }
                fitq_matvec_batch(fisa, sub, a_ptrs, st_ptrs, y_ptrs, grp.cnt, acc.data());
            }
        }
    });

    // Step 2b: SiLU(gate)*up + down rotate_quantize per cold item.
    st.pool.parallel_for(n_cold, [&](uint32_t tid, uint32_t active) {
        const uint32_t c0 = (n_cold * tid) / active;
        const uint32_t c1 = (n_cold * (tid + 1u)) / active;
        for (uint32_t c = c0; c < c1; ++c) {
            const float* gu = st.fitq_gu.data() + size_t(c) * gu_N;
            float* h = st.fitq_h.data() + size_t(c) * task.F;
            for (uint32_t j = 0; j < task.F; ++j) {
                const float g = gu[j];
                h[j] = (g / (1.0f + std::exp(-g))) * gu[task.F + j];
            }
            const FitqCpuExpert& ex = task.experts[st.cold_items[c].expert];
            st.fitq_st_dn[c] = fitq::rotate_quantize(
                h, task.F, ex.down.in_signs, ex.down.rot_in, h,
                st.fitq_a_dn.data() + size_t(c) * task.F);
        }
    });

    // Step 2c: down projection across (cold_group, row_block).
    st.fitq_slices.clear();
    for (uint32_t gi = 0; gi < n_groups; ++gi) {
        const auto& dn_mat = task.experts[st.cold_groups[gi].expert].down;
        const uint32_t rb = pick_fitq_rb(dn_mat);
        for (uint32_t r0 = 0; r0 < task.H; r0 += rb) {
            st.fitq_slices.push_back({gi, r0, std::min<uint32_t>(rb, task.H - r0)});
        }
    }
    const uint32_t n_dn_slices = uint32_t(st.fitq_slices.size());
    st.pool.parallel_for(n_dn_slices, [&](uint32_t tid, uint32_t active) {
        const uint32_t s0 = (n_dn_slices * tid) / active;
        const uint32_t s1 = (n_dn_slices * (tid + 1u)) / active;
        auto& acc = st.fitq_t_acc[tid];
        for (uint32_t si = s0; si < s1; ++si) {
            const auto sl = st.fitq_slices[si];
            const auto& grp = st.cold_groups[sl.item];
            const fitq::MatrixView sub = slice_fitq_mat(task.experts[grp.expert].down,
                                                        sl.row0, sl.nrows);
            const size_t need_acc = size_t(grp.cnt) * sl.nrows;
            if (acc.size() < need_acc) acc.resize(need_acc);
            if (grp.cnt == 1u) {
                const uint32_t c = grp.items[0];
                fitq_accumulate(fisa, sub, st.fitq_a_dn.data() + size_t(c) * task.F,
                                task.F, 1u, acc.data());
                fitq::finish_rows(sub, acc.data(), st.fitq_st_dn[c],
                                  st.fitq_yd.data() + size_t(c) * task.H + sl.row0);
            } else {
                const int8_t* a_ptrs[4]{};
                const fitq::A8Stats* st_ptrs[4]{};
                float* y_ptrs[4]{};
                for (uint32_t t = 0; t < grp.cnt; ++t) {
                    const uint32_t c = grp.items[t];
                    a_ptrs[t] = st.fitq_a_dn.data() + size_t(c) * task.F;
                    st_ptrs[t] = &st.fitq_st_dn[c];
                    y_ptrs[t] = st.fitq_yd.data() + size_t(c) * task.H + sl.row0;
                }
                fitq_matvec_batch(fisa, sub, a_ptrs, st_ptrs, y_ptrs, grp.cnt, acc.data());
            }
        }
    });

    // Step 3: deterministic weighted accumulation per token in ascending expert order
    // into L1/L2-cached st.y_accum, followed by one sequential write-only copy to task.y_cold.
    st.tok_c_begin.resize(task.M);
    st.tok_c_end.resize(task.M);
    {
        uint32_t idx = 0u;
        for (uint32_t m = 0; m < task.M; ++m) {
            st.tok_c_begin[m] = idx;
            while (idx < n_cold && st.cold_items[idx].token == m) ++idx;
            st.tok_c_end[m] = idx;
        }
    }
    st.y_accum.resize(size_t(task.M) * task.H);
    constexpr uint32_t kAccumBlock = 64u; // 256 B = 4 cache lines (no cross-thread false sharing)
    const uint32_t j_blocks = (task.H + kAccumBlock - 1u) / kAccumBlock;
    const uint32_t total_accum_blocks = n_cold_toks * j_blocks;
    if (uint64_t(n_cold) * task.H >= 16384u && n_threads > 1u && total_accum_blocks > 1u) {
        st.pool.parallel_for(total_accum_blocks, [&](uint32_t tid, uint32_t active) {
            const uint32_t b0 = (total_accum_blocks * tid) / active;
            const uint32_t b1 = (total_accum_blocks * (tid + 1u)) / active;
            uint32_t bi = b0;
            while (bi < b1) {
                const uint32_t ti = bi / j_blocks;
                const uint32_t m = st.cold_tokens[ti];
                const uint32_t jb_start = bi - ti * j_blocks;
                const uint32_t jb_end = std::min(j_blocks, jb_start + (b1 - bi));
                const uint32_t j0 = jb_start * kAccumBlock;
                const uint32_t j1 = std::min(task.H, jb_end * kAccumBlock);
                const uint32_t cb = st.tok_c_begin[m];
                const uint32_t ce = st.tok_c_end[m];
                float* ym = st.y_accum.data() + size_t(m) * task.H;
                for (uint32_t j = j0; j < j1; ++j) ym[j] = 0.0f;
                for (uint32_t c = cb; c < ce; ++c) {
                    const float* yd = st.fitq_yd.data() + size_t(c) * task.H;
                    const float w = st.cold_items[c].weight;
                    for (uint32_t j = j0; j < j1; ++j) {
                        ym[j] = ym[j] + w * yd[j];
                    }
                }
                bi += (jb_end - jb_start);
            }
        });
    } else {
        for (uint32_t ti = 0; ti < n_cold_toks; ++ti) {
            const uint32_t m = st.cold_tokens[ti];
            const uint32_t cb = st.tok_c_begin[m];
            const uint32_t ce = st.tok_c_end[m];
            float* ym = st.y_accum.data() + size_t(m) * task.H;
            for (uint32_t j = 0; j < task.H; ++j) ym[j] = 0.0f;
            for (uint32_t c = cb; c < ce; ++c) {
                const float* yd = st.fitq_yd.data() + size_t(c) * task.H;
                const float w = st.cold_items[c].weight;
                for (uint32_t j = 0; j < task.H; ++j) {
                    ym[j] = ym[j] + w * yd[j];
                }
            }
        }
    }

    // One write-only sequential stream per token to mapped/coherent task.y_cold.
    for (uint32_t m = 0; m < task.M; ++m) {
        float* dst = task.y_cold + size_t(m) * task.H;
        if (st.tok_has_cold[m]) {
            std::memcpy(dst, st.y_accum.data() + size_t(m) * task.H,
                        size_t(task.H) * sizeof(float));
        } else {
            std::memset(dst, 0, size_t(task.H) * sizeof(float));
        }
    }
    return stats;
}

} // namespace ember::cpu
