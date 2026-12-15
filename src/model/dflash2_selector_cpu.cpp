// ember — DFlash2 CPU SIMD Candidate Selector (pinned-RAM codebook path).
// See include/ember/dflash2.h and docs/DFLASH2_PLAN.md §4.5.
//
// Compiles cleanly on both AVX-512 (Zen 4) and AVX2-only (i9-13900K Salad) hosts
// without global -m flags: every SIMD function carries __attribute__((target(...)))
// and is dispatched after a CPUID + XGETBV check.
#include "ember/dflash2.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#include <immintrin.h>
#define EMBER_DFLASH2_X86 1
#endif

namespace ember {

namespace {

inline float bf16_to_f32_scalar(uint16_t b) {
    uint32_t bits = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

DFlash2CpuIsa detect_cpu_isa() {
#ifdef EMBER_DFLASH2_X86
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return DFlash2CpuIsa::Scalar;
    const bool osxsave = (ecx & (1u << 27)) != 0;
    const bool avx = (ecx & (1u << 28)) != 0;
    const bool fma = (ecx & (1u << 12)) != 0;
    if (!osxsave || !avx || !fma) return DFlash2CpuIsa::Scalar;

    uint32_t xcr0_lo = 0, xcr0_hi = 0;
    __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    const bool ymm_ok = (xcr0_lo & 0x6u) == 0x6u;
    if (!ymm_ok) return DFlash2CpuIsa::Scalar;

    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return DFlash2CpuIsa::Scalar;
    const bool avx2 = (ebx & (1u << 5)) != 0;
    if (!avx2) return DFlash2CpuIsa::Scalar;

    const bool zmm_ok = (xcr0_lo & 0xE6u) == 0xE6u;
    const bool avx512f = (ebx & (1u << 16)) != 0;
    const bool avx512bw = (ebx & (1u << 30)) != 0;
    if (zmm_ok && avx512f && avx512bw) {
        return DFlash2CpuIsa::Avx512;
    }
    return DFlash2CpuIsa::Avx2;
#else
    return DFlash2CpuIsa::Scalar;
#endif
}

// Compute w_row[r] = bf16_to_f32(pred_row[r]) * z_row[r] and dot(w_row, bf16_to_f32(succ_row))
// in fp32.

float dot_pred_z_succ_scalar(const float* pz, const uint16_t* succ_bf16, uint32_t R) {
    float acc = 0.0f;
    for (uint32_t r = 0; r < R; ++r) {
        acc += pz[r] * bf16_to_f32_scalar(succ_bf16[r]);
    }
    return acc;
}

void mul_pred_z_scalar(const uint16_t* pred_bf16, const float* z, float* pz, uint32_t R) {
    for (uint32_t r = 0; r < R; ++r) {
        pz[r] = bf16_to_f32_scalar(pred_bf16[r]) * z[r];
    }
}

#ifdef EMBER_DFLASH2_X86

__attribute__((target("avx2,fma")))
void mul_pred_z_avx2(const uint16_t* pred_bf16, const float* z, float* pz, uint32_t R) {
    uint32_t r = 0;
    for (; r + 8u <= R; r += 8u) {
        const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pred_bf16 + r));
        const __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b16), 16);
        const __m256 pf = _mm256_castsi256_ps(u32);
        const __m256 zf = _mm256_loadu_ps(z + r);
        _mm256_storeu_ps(pz + r, _mm256_mul_ps(pf, zf));
    }
    for (; r < R; ++r) {
        pz[r] = bf16_to_f32_scalar(pred_bf16[r]) * z[r];
    }
}

__attribute__((target("avx2,fma")))
float dot_pred_z_succ_avx2(const float* pz, const uint16_t* succ_bf16, uint32_t R) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    uint32_t r = 0;
    for (; r + 16u <= R; r += 16u) {
        const __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(succ_bf16 + r));
        const __m128i s1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(succ_bf16 + r + 8u));
        const __m256 sf0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(s0), 16));
        const __m256 sf1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(s1), 16));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pz + r), sf0, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(pz + r + 8u), sf1, acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; r + 8u <= R; r += 8u) {
        const __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(succ_bf16 + r));
        const __m256 sf0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(s0), 16));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pz + r), sf0, acc0);
    }
    const __m128 lo = _mm256_castps256_ps128(acc0);
    const __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
    float res = _mm_cvtss_f32(sum);
    for (; r < R; ++r) {
        res += pz[r] * bf16_to_f32_scalar(succ_bf16[r]);
    }
    return res;
}

__attribute__((target("avx512f,avx512bw")))
void mul_pred_z_avx512(const uint16_t* pred_bf16, const float* z, float* pz, uint32_t R) {
    uint32_t r = 0;
    for (; r + 16u <= R; r += 16u) {
        const __m256i b16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pred_bf16 + r));
        const __m512i u32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(b16), 16);
        const __m512 pf = _mm512_castsi512_ps(u32);
        const __m512 zf = _mm512_loadu_ps(z + r);
        _mm512_storeu_ps(pz + r, _mm512_mul_ps(pf, zf));
    }
    for (; r < R; ++r) {
        pz[r] = bf16_to_f32_scalar(pred_bf16[r]) * z[r];
    }
}

__attribute__((target("avx512f,avx512bw")))
float dot_pred_z_succ_avx512(const float* pz, const uint16_t* succ_bf16, uint32_t R) {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    uint32_t r = 0;
    for (; r + 32u <= R; r += 32u) {
        const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(succ_bf16 + r));
        const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(succ_bf16 + r + 16u));
        const __m512 sf0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(s0), 16));
        const __m512 sf1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(s1), 16));
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(pz + r), sf0, acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(pz + r + 16u), sf1, acc1);
    }
    acc0 = _mm512_add_ps(acc0, acc1);
    for (; r + 16u <= R; r += 16u) {
        const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(succ_bf16 + r));
        const __m512 sf0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(s0), 16));
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(pz + r), sf0, acc0);
    }
    float res = _mm512_reduce_add_ps(acc0);
    for (; r < R; ++r) {
        res += pz[r] * bf16_to_f32_scalar(succ_bf16[r]);
    }
    return res;
}

#endif // EMBER_DFLASH2_X86

inline void mul_pred_z_dispatch(DFlash2CpuIsa isa, const uint16_t* pred_row,
                                const float* z_row, float* pz, uint32_t R) {
#ifdef EMBER_DFLASH2_X86
    if (isa == DFlash2CpuIsa::Avx512) {
        mul_pred_z_avx512(pred_row, z_row, pz, R);
        return;
    }
    if (isa == DFlash2CpuIsa::Avx2) {
        mul_pred_z_avx2(pred_row, z_row, pz, R);
        return;
    }
#endif
    (void)isa;
    mul_pred_z_scalar(pred_row, z_row, pz, R);
}

inline float dot_pred_z_succ_dispatch(DFlash2CpuIsa isa, const float* pz,
                                      const uint16_t* succ_row, uint32_t R) {
#ifdef EMBER_DFLASH2_X86
    if (isa == DFlash2CpuIsa::Avx512) {
        return dot_pred_z_succ_avx512(pz, succ_row, R);
    }
    if (isa == DFlash2CpuIsa::Avx2) {
        return dot_pred_z_succ_avx2(pz, succ_row, R);
    }
#endif
    (void)isa;
    return dot_pred_z_succ_scalar(pz, succ_row, R);
}

inline uint32_t walk_step_cpu(const float* scores, const int32_t* cand_e, uint32_t K,
                              float temperature, spec::Rng* rng, int32_t* c_ids,
                              double* c_probs, spec::SparseDist& out_prop) {
    if (temperature <= 0.0f) {
        uint32_t best_c = 0;
        float best_s = scores[0];
        for (uint32_t c = 1; c < K; ++c) {
            if (scores[c] > best_s) { // strictly greater -> lowest index tie-break
                best_s = scores[c];
                best_c = c;
            }
        }
        out_prop.ids.assign(1, cand_e[best_c]);
        out_prop.probs.assign(1, 1.0);
        return best_c;
    }

    const double inv_t = 1.0 / double(temperature);
    double smax = double(scores[0]) * inv_t;
    for (uint32_t c = 1; c < K; ++c) {
        const double v = double(scores[c]) * inv_t;
        if (v > smax) smax = v;
    }
    double sum = 0.0;
    for (uint32_t c = 0; c < K; ++c) {
        const double w = std::exp(double(scores[c]) * inv_t - smax);
        c_ids[c] = cand_e[c];
        c_probs[c] = w;
        sum += w;
    }
    const double inv_sum = (sum > 0.0) ? (1.0 / sum) : 0.0;
    for (uint32_t c = 0; c < K; ++c) c_probs[c] *= inv_sum;

    // Sample in candidate order 0..K-1 (matches GPU selector_score_and_walk bit-for-bit).
    const double u = rng->next_f64();
    double acc = 0.0;
    uint32_t chosen = K - 1u;
    for (uint32_t c = 0; c < K; ++c) {
        acc += c_probs[c];
        if (u < acc) {
            chosen = c;
            break;
        }
    }
    out_prop = spec::make_sparse(
        std::vector<int32_t>(c_ids, c_ids + K), std::vector<double>(c_probs, c_probs + K));
    return chosen;
}

} // namespace

const char* dflash2_cpu_isa_name(DFlash2CpuIsa isa) {
    switch (isa) {
        case DFlash2CpuIsa::Scalar: return "scalar";
        case DFlash2CpuIsa::Avx2: return "avx2";
        case DFlash2CpuIsa::Avx512: return "avx512";
    }
    return "unknown";
}

DFlash2CpuIsa dflash2_cpu_isa() {
    static const DFlash2CpuIsa detected = detect_cpu_isa();
    return detected;
}

void dflash2_selector_lattice_cpu(
    const uint16_t* pred_cb_bf16,
    const uint16_t* succ_cb_bf16,
    const float*    z,
    const int32_t*  cand_ids,
    const float*    unary_logits,
    int32_t         anchor_token,
    uint32_t        E,
    uint32_t        K,
    uint32_t        R,
    uint32_t        V,
    float*          out_lattice,
    DFlash2CpuIsa   max_isa) {
    if (!pred_cb_bf16 || !succ_cb_bf16 || !z || !cand_ids || !unary_logits || !out_lattice) {
        throw std::invalid_argument("dflash2_selector_lattice_cpu: null pointer");
    }
    if (E == 0 || K == 0 || R == 0 || V == 0) {
        throw std::invalid_argument("dflash2_selector_lattice_cpu: zero dimension");
    }
    if (anchor_token < 0 || uint32_t(anchor_token) >= V) {
        throw std::invalid_argument("dflash2_selector_lattice_cpu: anchor_token out of range");
    }

    const DFlash2CpuIsa hw = dflash2_cpu_isa();
    const DFlash2CpuIsa isa = (uint8_t(max_isa) < uint8_t(hw)) ? max_isa : hw;

    float pz_stack[512];
    std::vector<float> pz_heap;
    float* pz = (R <= 512u) ? pz_stack : (pz_heap.resize(R), pz_heap.data());

    for (uint32_t e = 0; e < E; ++e) {
        const float* z_e = z + uint64_t(e) * R;
        const int32_t* cand_e = cand_ids + uint64_t(e) * K;
        const float* unary_e = unary_logits + uint64_t(e) * K;
        float* lat_e = out_lattice + uint64_t(e) * K * K;

        for (uint32_t c = 0; c < K; ++c) {
            if (cand_e[c] < 0 || uint32_t(cand_e[c]) >= V) {
                throw std::invalid_argument("dflash2_selector_lattice_cpu: candidate token out of range");
            }
        }

        if (e == 0) {
            const uint16_t* pred_row = pred_cb_bf16 + uint64_t(anchor_token) * R;
            mul_pred_z_dispatch(isa, pred_row, z_e, pz, R);
            for (uint32_t c = 0; c < K; ++c) {
                const uint16_t* succ_row = succ_cb_bf16 + uint64_t(cand_e[c]) * R;
                lat_e[c] = unary_e[c] + dot_pred_z_succ_dispatch(isa, pz, succ_row, R);
            }
            if (K > 1) {
                std::memset(lat_e + K, 0, size_t(K - 1u) * K * sizeof(float));
            }
        } else {
            const int32_t* prev_cand = cand_ids + uint64_t(e - 1u) * K;
            for (uint32_t p = 0; p < K; ++p) {
                const uint16_t* pred_row = pred_cb_bf16 + uint64_t(prev_cand[p]) * R;
                mul_pred_z_dispatch(isa, pred_row, z_e, pz, R);
                float* row_out = lat_e + uint64_t(p) * K;
                for (uint32_t c = 0; c < K; ++c) {
                    const uint16_t* succ_row = succ_cb_bf16 + uint64_t(cand_e[c]) * R;
                    row_out[c] = unary_e[c] + dot_pred_z_succ_dispatch(isa, pz, succ_row, R);
                }
            }
        }
    }
}

DFlash2SelectorResult dflash2_selector_walk_cpu(
    const float*   lattice,
    const int32_t* cand_ids,
    uint32_t       E,
    uint32_t       K,
    float          temperature,
    spec::Rng*     rng,
    bool           keep_lattice) {
    if (!lattice || !cand_ids) {
        throw std::invalid_argument("dflash2_selector_walk_cpu: null pointer");
    }
    if (E == 0 || K == 0) {
        throw std::invalid_argument("dflash2_selector_walk_cpu: zero dimension");
    }
    if (temperature > 0.0f && !rng) {
        throw std::invalid_argument("dflash2_selector_walk_cpu: rng required when temperature > 0");
    }

    DFlash2SelectorResult res;
    res.draft_tokens.resize(E);
    res.proposals.resize(E);
    if (keep_lattice) {
        res.lattice.assign(lattice, lattice + uint64_t(E) * K * K);
    }

    int32_t ids_stack[64];
    double probs_stack[64];
    std::vector<int32_t> ids_heap;
    std::vector<double> probs_heap;
    int32_t* c_ids = (K <= 64u) ? ids_stack : (ids_heap.resize(K), ids_heap.data());
    double* c_probs = (K <= 64u) ? probs_stack : (probs_heap.resize(K), probs_heap.data());

    uint32_t prev_idx = 0;
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t row_idx = (e == 0) ? 0u : prev_idx;
        const float* scores = lattice + (uint64_t(e) * K + row_idx) * K;
        const int32_t* cand_e = cand_ids + uint64_t(e) * K;

        const uint32_t chosen =
            walk_step_cpu(scores, cand_e, K, temperature, rng, c_ids, c_probs, res.proposals[e]);
        prev_idx = chosen;
        res.draft_tokens[e] = cand_e[chosen];
    }

    return res;
}

DFlash2SelectorResult dflash2_selector_cpu(
    const uint16_t* pred_cb_bf16,
    const uint16_t* succ_cb_bf16,
    const float*    z,
    const int32_t*  cand_ids,
    const float*    unary_logits,
    int32_t         anchor_token,
    uint32_t        E,
    uint32_t        K,
    uint32_t        R,
    uint32_t        V,
    float           temperature,
    spec::Rng*      rng,
    bool            keep_lattice,
    DFlash2CpuIsa   max_isa) {
    if (keep_lattice) {
        std::vector<float> lat(uint64_t(E) * K * K);
        dflash2_selector_lattice_cpu(pred_cb_bf16, succ_cb_bf16, z, cand_ids, unary_logits,
                                     anchor_token, E, K, R, V, lat.data(), max_isa);
        return dflash2_selector_walk_cpu(lat.data(), cand_ids, E, K, temperature, rng, true);
    }

    if (!pred_cb_bf16 || !succ_cb_bf16 || !z || !cand_ids || !unary_logits) {
        throw std::invalid_argument("dflash2_selector_lattice_cpu: null pointer");
    }
    if (E == 0 || K == 0 || R == 0 || V == 0) {
        throw std::invalid_argument("dflash2_selector_lattice_cpu: zero dimension");
    }
    if (anchor_token < 0 || uint32_t(anchor_token) >= V) {
        throw std::invalid_argument("dflash2_selector_lattice_cpu: anchor_token out of range");
    }
    if (temperature > 0.0f && !rng) {
        throw std::invalid_argument("dflash2_selector_walk_cpu: rng required when temperature > 0");
    }
    for (uint64_t i = 0; i < uint64_t(E) * K; ++i) {
        if (cand_ids[i] < 0 || uint32_t(cand_ids[i]) >= V) {
            throw std::invalid_argument("dflash2_selector_lattice_cpu: candidate token out of range");
        }
    }

    const DFlash2CpuIsa hw = dflash2_cpu_isa();
    const DFlash2CpuIsa isa = (uint8_t(max_isa) < uint8_t(hw)) ? max_isa : hw;

    DFlash2SelectorResult res;
    res.draft_tokens.resize(E);
    res.proposals.resize(E);

    float pz_stack[512];
    float scores_stack[64];
    int32_t ids_stack[64];
    double probs_stack[64];
    std::vector<float> pz_heap, scores_heap;
    std::vector<int32_t> ids_heap;
    std::vector<double> probs_heap;
    float* pz = (R <= 512u) ? pz_stack : (pz_heap.resize(R), pz_heap.data());
    float* scores = (K <= 64u) ? scores_stack : (scores_heap.resize(K), scores_heap.data());
    int32_t* c_ids = (K <= 64u) ? ids_stack : (ids_heap.resize(K), ids_heap.data());
    double* c_probs = (K <= 64u) ? probs_stack : (probs_heap.resize(K), probs_heap.data());

    // Prune the (K-1)/K (~92.8%) unreachable predecessor rows by fusing scoring & walking
    // step-by-step: only the chosen predecessor at e-1 is scored at step e.
    int32_t pred_tok = anchor_token;
    for (uint32_t e = 0; e < E; ++e) {
        const float* z_e = z + uint64_t(e) * R;
        const int32_t* cand_e = cand_ids + uint64_t(e) * K;
        const float* unary_e = unary_logits + uint64_t(e) * K;

        const uint16_t* pred_row = pred_cb_bf16 + uint64_t(pred_tok) * R;
        mul_pred_z_dispatch(isa, pred_row, z_e, pz, R);
        for (uint32_t c = 0; c < K; ++c) {
            const uint16_t* succ_row = succ_cb_bf16 + uint64_t(cand_e[c]) * R;
            scores[c] = unary_e[c] + dot_pred_z_succ_dispatch(isa, pz, succ_row, R);
        }

        const uint32_t chosen =
            walk_step_cpu(scores, cand_e, K, temperature, rng, c_ids, c_probs, res.proposals[e]);
        pred_tok = cand_e[chosen];
        res.draft_tokens[e] = pred_tok;
    }

    return res;
}

} // namespace ember
