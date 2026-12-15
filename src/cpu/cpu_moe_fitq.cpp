// ember — FITQ cold-expert CPU kernels: Scalar / AVX2 / AVX2+AVX-VNNI / AVX-512+VNNI.
// See include/ember/cpu_moe_fitq.h. Builds with GCC >= 11 / clang >= 14 without any -m
// flags: every SIMD body carries its own __attribute__((target(...))) and is only called
// after a CPUID + XGETBV check, so one binary runs on AVX2-only, AVX-VNNI (no AVX-512) and
// AVX-512 hosts.
#include "ember/cpu_moe_fitq.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#include <immintrin.h>
#define EMBER_FITQ_X86 1
#endif

namespace ember::cpu {

using fitq::A8Stats;
using fitq::MatrixView;

namespace {

// ---------------------------------------------------------------------------
// Per-code step tables: every quantity the SWAR decode needs for step t of a tile, so the
// SIMD tiers decode 8 / 16 steps with in-register VPERMD/VPERMT2D + variable shifts and no gathers.
// The table reproduces fitq::tile_step<C> exactly (checked by the 4-tier parity test).
// ---------------------------------------------------------------------------
struct alignas(64) StepTab {
    int32_t  i0[64], i1[64], sh[64], rsh[64];   // coarse/monolithic window words + shifts
    int32_t  perm_i0[64], perm_i1[64];          // AVX2 VPERMD indices within per-chunk 8-word window
    uint32_t k0[64], k1[64];                    // per-phase multipliers
    int32_t  fa_i[64], fa_s[64], fb_i[64], fb_s[64];
    int32_t  fa_rel[64], fb_rel[64];            // fine indices relative to W_c (for AVX-512 VPERMD/VPERMT2D)
    int32_t  perm_fa[64], perm_fb[64];          // fine indices within per-chunk 8-word AVX2 window
    uint32_t fa_m[64], fb_m[64];                // fine-word masks (fb_m == 0 unless f == 3)
    uint32_t lmask = 0xFFFFFFFFu;
    uint32_t sc = 0, delta = 0;
    uint32_t wc = 0, w_coarse = 0, w_fine = 0;
    int      f_bits = 0;
    bool     split = false, q2 = false;
};

inline int32_t map_coarse_avx2_perm(int code, uint32_t p, int32_t idx) {
    if (code == fitq::kT2 || code == fitq::kT4 || code == fitq::kT5 || code == fitq::kT6) {
        if (p == 0u || p == 7u) return (idx + 4) & 7;
        if (p <= 2u) return idx;
        if (p <= 4u) return idx - 4;
        return idx - 8;
    }
    if (code == fitq::kT3p5) {
        if (p == 0u || p == 7u) return (idx >= 8) ? (idx - 8) : (idx + 4);
        if (p <= 4u) return idx;
        return idx - 4;
    }
    if (code == fitq::kT2p5) {
        if (p == 0u || p == 7u) return (idx >= 16) ? (idx - 16) : (idx + 4);
        if (p <= 2u) return idx;
        if (p == 3u) return idx - 4;
        if (p <= 5u) return idx - 8;
        return idx - 12;
    }
    // kT3
    if (p == 0u || p == 7u) return (idx >= 20) ? (idx - 20) : (idx + 4);
    if (p == 1u) return idx;
    if (p == 2u) return idx - 4;
    if (p <= 4u) return idx - 8;
    if (p == 5u) return idx - 12;
    return idx - 16;
}

inline int32_t fine_avx2_base(int f_bits, uint32_t p) {
    if (f_bits == 2) return (p < 4u) ? 0 : 8;
    if (f_bits == 4) return int32_t((p >> 1) * 8u);
    if (f_bits == 3) {
        if (p <= 1u) return 0;
        if (p == 2u) return 4;
        if (p <= 4u) return 8;
        if (p == 5u) return 12;
        return 16;
    }
    return 0;
}

StepTab build_tab(int code) {
    const fitq::CodeInfo& ci = fitq::kCodes[code];
    StepTab T{};
    T.split = ci.f_bits != 0;
    T.q2 = ci.is_q2 != 0;
    T.f_bits = ci.f_bits;
    T.sc = ci.sc;
    T.delta = ci.delta;
    T.lmask = ci.L == 32 ? 0xFFFFFFFFu : ((1u << ci.L) - 1u);
    const uint32_t words = T.split ? ci.W_c : ci.W;
    T.wc = ci.W_c;
    T.w_coarse = words;
    T.w_fine = T.split ? uint32_t(ci.W - ci.W_c) : 0u;
    const uint32_t step_bits = ci.kS_c;
    const uint32_t B = 32u * words;
    for (uint32_t t = 0; t < 64; ++t) {
        const uint32_t p = t >> 3;
        const uint32_t e = (t + 1) * step_bits;
        const uint32_t start = (e + B - 32u) % B;
        const uint32_t sw = start >> 5, s = start & 31u;
        T.i0[t] = int32_t(sw);
        T.i1[t] = int32_t((sw + 1) % words);
        T.perm_i0[t] = map_coarse_avx2_perm(code, p, T.i0[t]);
        T.perm_i1[t] = map_coarse_avx2_perm(code, p, T.i1[t]);
        if (T.perm_i0[t] < 0 || T.perm_i0[t] > 7 || T.perm_i1[t] < 0 || T.perm_i1[t] > 7) {
            throw std::logic_error("fitq cpu: coarse AVX2 perm index out of range");
        }
        T.sh[t] = int32_t(s);
        T.rsh[t] = int32_t(32u - s); // 32 -> srlv gives 0
        T.k0[t] = T.split ? fitq::split_k0(t & 3u) : fitq::syav_k(t & 3u);
        T.k1[t] = fitq::split_k1(t & 3u);
        const int32_t wc = int32_t(ci.W_c);
        T.fa_i[t] = T.fb_i[t] = 0;
        T.fa_rel[t] = T.fb_rel[t] = 0;
        T.perm_fa[t] = T.perm_fb[t] = 0;
        T.fa_s[t] = T.fb_s[t] = 0;
        T.fa_m[t] = T.fb_m[t] = 0;
        if (ci.f_bits == 2) {
            T.fa_i[t] = wc + int32_t(t >> 2);
            T.fa_rel[t] = int32_t(t >> 2);
            T.fa_s[t] = int32_t(2u * (t & 3u));
            T.fa_m[t] = 0x03030303u;
        } else if (ci.f_bits == 4) {
            T.fa_i[t] = wc + int32_t(t >> 1);
            T.fa_rel[t] = int32_t(t >> 1);
            T.fa_s[t] = int32_t(4u * (t & 1u));
            T.fa_m[t] = 0x0F0F0F0Fu;
        } else if (ci.f_bits == 3) {
            const int32_t g = wc + 3 * int32_t(t >> 3);
            const int32_t gr = 3 * int32_t(t >> 3);
            const uint32_t s7 = t & 7u;
            if (s7 < 6) {
                T.fa_i[t] = g + int32_t(s7 >> 1);
                T.fa_rel[t] = gr + int32_t(s7 >> 1);
                T.fa_s[t] = int32_t(3u * (s7 & 1u));
                T.fa_m[t] = 0x07070707u;
            } else if (s7 == 6) {
                T.fa_i[t] = g; T.fa_rel[t] = gr; T.fa_s[t] = 6; T.fa_m[t] = 0x03030303u;
                T.fb_i[t] = g + 1; T.fb_rel[t] = gr + 1; T.fb_s[t] = 4; T.fb_m[t] = 0x04040404u;
            } else {
                T.fa_i[t] = g + 1; T.fa_rel[t] = gr + 1; T.fa_s[t] = 7; T.fa_m[t] = 0x01010101u;
                T.fb_i[t] = g + 2; T.fb_rel[t] = gr + 2; T.fb_s[t] = 5; T.fb_m[t] = 0x06060606u;
            }
        }
        if (ci.f_bits != 0) {
            const int32_t fbase = fine_avx2_base(ci.f_bits, p);
            T.perm_fa[t] = T.fa_rel[t] - fbase;
            T.perm_fb[t] = (T.fb_m[t] != 0u) ? (T.fb_rel[t] - fbase) : 0;
            if (T.perm_fa[t] < 0 || T.perm_fa[t] > 7 || T.perm_fb[t] < 0 || T.perm_fb[t] > 7) {
                throw std::logic_error("fitq cpu: fine AVX2 perm index out of range");
            }
        }
    }
    return T;
}

const StepTab& step_tab(int code) {
    static const std::vector<StepTab> tabs = [] {
        std::vector<StepTab> v;
        for (int c = 0; c < fitq::kNumTrellis; ++c) v.push_back(build_tab(c));
        return v;
    }();
    return tabs[size_t(code)];
}

void check_view(const MatrixView& w) {
    if (w.N == 0 || w.K == 0 || w.N % 16 || w.K % 16) {
        throw std::runtime_error("fitq cpu: matrix dims must be positive multiples of 16");
    }
    if (!(w.code == fitq::kPlain8 || (w.code >= 0 && w.code < fitq::kNumTrellis))) {
        throw std::runtime_error("fitq cpu: bad code");
    }
    if (!w.data || !w.s_row) throw std::runtime_error("fitq cpu: null matrix data");
}

constexpr uint32_t kChunkM = 16; // tokens per decode pass

// ---------------------------------------------------------------------------
// Scalar
// ---------------------------------------------------------------------------
void acc_scalar(const MatrixView& w, const int8_t* a, uint32_t lda, uint32_t M, int32_t* acc) {
    if (w.code == fitq::kPlain8) {
        const uint8_t* u = static_cast<const uint8_t*>(w.data);
        for (uint32_t r = 0; r < w.N; ++r) {
            const uint8_t* row = u + uint64_t(r) * w.K;
            for (uint32_t m = 0; m < M; ++m) {
                const int8_t* am = a + uint64_t(m) * lda;
                int32_t s = 0;
                for (uint32_t j = 0; j < w.K; ++j) s += int32_t(row[j]) * int32_t(am[j]);
                acc[uint64_t(m) * w.N + r] = s;
            }
        }
        return;
    }
    const uint32_t nt = w.K / 16, W = fitq::kCodes[w.code].W;
    const uint32_t* st = static_cast<const uint32_t*>(w.data);
    std::vector<int32_t> racc(size_t(M) * 16);
    uint8_t q[256];
    for (uint32_t ti = 0; ti < w.N / 16; ++ti) {
        std::fill(racc.begin(), racc.end(), 0);
        for (uint32_t tj = 0; tj < nt; ++tj) {
            fitq::decode_tile(w.code, st + (uint64_t(ti) * nt + tj) * W, q);
            for (uint32_t m = 0; m < M; ++m) {
                const int8_t* am = a + uint64_t(m) * lda + 16 * tj;
                for (uint32_t r = 0; r < 16; ++r) {
                    int32_t s = 0;
                    for (uint32_t c = 0; c < 16; ++c) s += int32_t(q[16 * r + c]) * int32_t(am[c]);
                    racc[m * 16 + r] += s;
                }
            }
        }
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t r = 0; r < 16; ++r) acc[uint64_t(m) * w.N + 16 * ti + r] = racc[m * 16 + r];
        }
    }
}

#ifdef EMBER_FITQ_X86

// ---------------------------------------------------------------------------
// AVX2 zero-gather decode: 8 steps (= 2 tile rows, 32 bytes) per YMM via VPERMD
// ---------------------------------------------------------------------------
__attribute__((target("avx2,fma"))) inline __m256i ld8(const int32_t* p) {
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(p));
}
__attribute__((target("avx2,fma"))) inline __m256i ld8u(const uint32_t* p) {
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(p));
}

struct TileYmm {
    __m256i zc0, zc1, zc2, zc01, zc12, zc_wrap;
    __m256i zf0, zf1, zf2, zf3, zf01, zf12;
};

template <int Code>
__attribute__((target("avx2,fma"))) inline TileYmm load_tile_ymm(const uint32_t* tile) {
    TileYmm z{};
    if constexpr (Code == fitq::kT2 || Code == fitq::kT4 || Code == fitq::kT5 || Code == fitq::kT6) {
        z.zc0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile));
        z.zc1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile + 8));
        z.zc01 = _mm256_permute2x128_si256(z.zc0, z.zc1, 0x21);
        z.zc_wrap = _mm256_permute2x128_si256(z.zc1, z.zc0, 0x21);
    } else if constexpr (Code == fitq::kT3p5) {
        z.zc0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile));
        z.zc1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile + 4));
        z.zc_wrap = _mm256_permute2x128_si256(z.zc1, z.zc0, 0x21);
    } else if constexpr (Code == fitq::kT2p5) {
        z.zc0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile));
        z.zc1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile + 8));
        const __m128i tail = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile + 16));
        z.zc01 = _mm256_permute2x128_si256(z.zc0, z.zc1, 0x21);
        z.zc12 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm256_extracti128_si256(z.zc1, 1)), tail, 1);
        z.zc_wrap = _mm256_inserti128_si256(_mm256_castsi128_si256(tail), _mm256_castsi256_si128(z.zc0), 1);
    } else { // kT3
        z.zc0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile));
        z.zc1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile + 8));
        z.zc2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile + 16));
        z.zc01 = _mm256_permute2x128_si256(z.zc0, z.zc1, 0x21);
        z.zc12 = _mm256_permute2x128_si256(z.zc1, z.zc2, 0x21);
        z.zc_wrap = _mm256_permute2x128_si256(z.zc2, z.zc0, 0x21);
    }

    if constexpr (Code == fitq::kT3p5) {
        z.zf0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile + 12));
        z.zf1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile + 20));
    } else if constexpr (Code == fitq::kT4) {
        z.zf0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile + 16));
        z.zf1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile + 24));
    } else if constexpr (Code == fitq::kT5) {
        z.zf0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile + 16));
        z.zf1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile + 24));
        z.zf2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile + 32));
        z.zf01 = _mm256_permute2x128_si256(z.zf0, z.zf1, 0x21);
        z.zf12 = _mm256_permute2x128_si256(z.zf1, z.zf2, 0x21);
    } else if constexpr (Code == fitq::kT6) {
        z.zf0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile + 16));
        z.zf1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile + 24));
        z.zf2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile + 32));
        z.zf3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile + 40));
    }
    return z;
}

template <int Code, int P>
__attribute__((target("avx2,fma"))) inline __m256i dec8_vperm(const TileYmm& z, const StepTab& T) {
    constexpr int b = 8 * P;
    __m256i zc_win;
    if constexpr (Code == fitq::kT2 || Code == fitq::kT4 || Code == fitq::kT5 || Code == fitq::kT6) {
        if constexpr (P == 0 || P == 7) zc_win = z.zc_wrap;
        else if constexpr (P <= 2) zc_win = z.zc0;
        else if constexpr (P <= 4) zc_win = z.zc01;
        else zc_win = z.zc1;
    } else if constexpr (Code == fitq::kT3p5) {
        if constexpr (P == 0 || P == 7) zc_win = z.zc_wrap;
        else if constexpr (P <= 4) zc_win = z.zc0;
        else zc_win = z.zc1;
    } else if constexpr (Code == fitq::kT2p5) {
        if constexpr (P == 0 || P == 7) zc_win = z.zc_wrap;
        else if constexpr (P <= 2) zc_win = z.zc0;
        else if constexpr (P == 3) zc_win = z.zc01;
        else if constexpr (P <= 5) zc_win = z.zc1;
        else zc_win = z.zc12;
    } else { // kT3
        if constexpr (P == 0 || P == 7) zc_win = z.zc_wrap;
        else if constexpr (P == 1) zc_win = z.zc0;
        else if constexpr (P == 2) zc_win = z.zc01;
        else if constexpr (P <= 4) zc_win = z.zc1;
        else if constexpr (P == 5) zc_win = z.zc12;
        else zc_win = z.zc2;
    }

    const __m256i w0 = _mm256_permutevar8x32_epi32(zc_win, ld8(T.perm_i0 + b));
    const __m256i w1 = _mm256_permutevar8x32_epi32(zc_win, ld8(T.perm_i1 + b));
    __m256i x = _mm256_or_si256(_mm256_sllv_epi32(w0, ld8(T.sh + b)), _mm256_srlv_epi32(w1, ld8(T.rsh + b)));

    if constexpr (Code == fitq::kT2 || Code == fitq::kT2p5 || Code == fitq::kT3) {
        const __m256i r1 = _mm256_mullo_epi32(x, ld8u(T.k0 + b));
        const __m256i y = _mm256_and_si256(r1, _mm256_set1_epi32(int(0x87878787u)));
        return _mm256_add_epi32(_mm256_add_epi32(y, _mm256_slli_epi32(y, 4)), r1);
    } else {
        if constexpr (Code == fitq::kT3p5) {
            x = _mm256_and_si256(x, _mm256_set1_epi32(0x00FFFFFF));
        }
        const __m256i m0f = _mm256_set1_epi32(0x0F0F0F0F);
        const __m256i A = _mm256_mullo_epi32(x, ld8u(T.k0 + b));
        __m256i c = _mm256_add_epi32(_mm256_and_si256(A, m0f), _mm256_and_si256(_mm256_srli_epi32(A, 4), m0f));
        if constexpr (Code != fitq::kT3p5) {
            const __m256i B = _mm256_mullo_epi32(x, ld8u(T.k1 + b));
            c = _mm256_add_epi32(c, _mm256_and_si256(B, m0f));
        }
        if constexpr (Code == fitq::kT3p5 || Code == fitq::kT4) {
            const __m256i zf_win = (P < 4) ? z.zf0 : z.zf1;
            const __m256i fa = _mm256_permutevar8x32_epi32(zf_win, ld8(T.perm_fa + b));
            const __m256i fv = _mm256_and_si256(_mm256_srlv_epi32(fa, ld8(T.fa_s + b)),
                                                _mm256_set1_epi32(0x03030303));
            return _mm256_add_epi32(c, _mm256_slli_epi32(fv, 2));
        } else if constexpr (Code == fitq::kT5) {
            __m256i zf_win;
            if constexpr (P <= 1) zf_win = z.zf0;
            else if constexpr (P == 2) zf_win = z.zf01;
            else if constexpr (P <= 4) zf_win = z.zf1;
            else if constexpr (P == 5) zf_win = z.zf12;
            else zf_win = z.zf2;
            const __m256i fa = _mm256_permutevar8x32_epi32(zf_win, ld8(T.perm_fa + b));
            const __m256i fb = _mm256_permutevar8x32_epi32(zf_win, ld8(T.perm_fb + b));
            const __m256i fva = _mm256_and_si256(_mm256_srlv_epi32(fa, ld8(T.fa_s + b)), ld8u(T.fa_m + b));
            const __m256i fvb = _mm256_and_si256(_mm256_srlv_epi32(fb, ld8(T.fb_s + b)), ld8u(T.fb_m + b));
            const __m256i fv = _mm256_or_si256(fva, fvb);
            const __m256i fv7 = _mm256_sub_epi32(_mm256_slli_epi32(fv, 3), fv);
            return _mm256_add_epi32(_mm256_slli_epi32(c, 2), fv7);
        } else { // kT6
            __m256i zf_win;
            if constexpr (P <= 1) zf_win = z.zf0;
            else if constexpr (P <= 3) zf_win = z.zf1;
            else if constexpr (P <= 5) zf_win = z.zf2;
            else zf_win = z.zf3;
            const __m256i fa = _mm256_permutevar8x32_epi32(zf_win, ld8(T.perm_fa + b));
            const __m256i fv = _mm256_and_si256(_mm256_srlv_epi32(fa, ld8(T.fa_s + b)), m0f);
            const __m256i fv3 = _mm256_add_epi32(fv, _mm256_slli_epi32(fv, 1));
            return _mm256_add_epi32(_mm256_slli_epi32(c, 2), fv3);
        }
    }
}

template <int Code>
__attribute__((target("avx2,fma"))) inline void dec8_vperm_all(const TileYmm& z, const StepTab& T,
                                                                __m256i rv[8]) {
    rv[0] = dec8_vperm<Code, 0>(z, T);
    rv[1] = dec8_vperm<Code, 1>(z, T);
    rv[2] = dec8_vperm<Code, 2>(z, T);
    rv[3] = dec8_vperm<Code, 3>(z, T);
    rv[4] = dec8_vperm<Code, 4>(z, T);
    rv[5] = dec8_vperm<Code, 5>(z, T);
    rv[6] = dec8_vperm<Code, 6>(z, T);
    rv[7] = dec8_vperm<Code, 7>(z, T);
}

__attribute__((target("avx2,fma"))) inline __m256i bcast16(const int8_t* a) {
    return _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a)));
}

// row sums of an accumulator whose dwords 0..3 belong to row lo and 4..7 to row hi
__attribute__((target("avx2,fma"))) inline void reduce_halves(__m256i v, int32_t& lo, int32_t& hi) {
    alignas(32) int32_t t[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(t), v);
    lo = t[0] + t[1] + t[2] + t[3];
    hi = t[4] + t[5] + t[6] + t[7];
}
// layout after hadd(p0, p1): row lo = dwords 0,1,4,5; row hi = 2,3,6,7
__attribute__((target("avx2,fma"))) inline void reduce_hadd(__m256i v, int32_t& lo, int32_t& hi) {
    alignas(32) int32_t t[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(t), v);
    lo = t[0] + t[1] + t[4] + t[5];
    hi = t[2] + t[3] + t[6] + t[7];
}

template <int Code>
__attribute__((target("avx2,fma"))) void acc_packed_avx2_impl(const MatrixView& w, const int8_t* a, uint32_t lda,
                                                               uint32_t M, int32_t* acc) {
    const StepTab& T = step_tab(Code);
    const uint32_t nt = w.K / 16u;
    constexpr uint32_t W = fitq::kCodes[Code].W;
    const uint32_t* st = static_cast<const uint32_t*>(w.data);
    constexpr bool narrow = fitq::kCodes[Code].q_max <= 127; // vpmaddubsw cannot saturate
    const __m256i ones = _mm256_set1_epi16(1);

    if (M == 1u) {
        for (uint32_t ti = 0; ti < w.N / 16u; ++ti) {
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
            __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
            __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
            __m256i a6 = _mm256_setzero_si256(), a7 = _mm256_setzero_si256();
            const uint32_t* row_tiles = st + uint64_t(ti) * nt * W;
            for (uint32_t tj = 0; tj < nt; ++tj) {
                const uint32_t* tile = row_tiles + uint64_t(tj) * W;
                if (tj + 2u < nt) {
                    _mm_prefetch(reinterpret_cast<const char*>(tile + 2u * W), _MM_HINT_T0);
                    if constexpr (W > 16u) {
                        _mm_prefetch(reinterpret_cast<const char*>(tile + 2u * W + 16u), _MM_HINT_T0);
                    }
                    if constexpr (W > 32u) {
                        _mm_prefetch(reinterpret_cast<const char*>(tile + 2u * W + 32u), _MM_HINT_T0);
                    }
                }
                const TileYmm z = load_tile_ymm<Code>(tile);
                if constexpr (narrow) {
                    const __m256i A = bcast16(a + 16u * tj);
                    a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(dec8_vperm<Code, 0>(z, T), A), ones));
                    a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(dec8_vperm<Code, 1>(z, T), A), ones));
                    a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(dec8_vperm<Code, 2>(z, T), A), ones));
                    a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(dec8_vperm<Code, 3>(z, T), A), ones));
                    a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(_mm256_maddubs_epi16(dec8_vperm<Code, 4>(z, T), A), ones));
                    a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(_mm256_maddubs_epi16(dec8_vperm<Code, 5>(z, T), A), ones));
                    a6 = _mm256_add_epi32(a6, _mm256_madd_epi16(_mm256_maddubs_epi16(dec8_vperm<Code, 6>(z, T), A), ones));
                    a7 = _mm256_add_epi32(a7, _mm256_madd_epi16(_mm256_maddubs_epi16(dec8_vperm<Code, 7>(z, T), A), ones));
                } else {
                    const __m256i aw = _mm256_cvtepi8_epi16(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + 16u * tj)));
#define EMBER_STEP_WIDE(ACCV, ...) do { \
                        const __m256i rv_ = (__VA_ARGS__); \
                        const __m256i lo16_ = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(rv_)); \
                        const __m256i hi16_ = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(rv_, 1)); \
                        const __m256i h_ = _mm256_hadd_epi32(_mm256_madd_epi16(lo16_, aw), \
                                                             _mm256_madd_epi16(hi16_, aw)); \
                        (ACCV) = _mm256_add_epi32((ACCV), h_); \
                    } while (0)
                    EMBER_STEP_WIDE(a0, dec8_vperm<Code, 0>(z, T));
                    EMBER_STEP_WIDE(a1, dec8_vperm<Code, 1>(z, T));
                    EMBER_STEP_WIDE(a2, dec8_vperm<Code, 2>(z, T));
                    EMBER_STEP_WIDE(a3, dec8_vperm<Code, 3>(z, T));
                    EMBER_STEP_WIDE(a4, dec8_vperm<Code, 4>(z, T));
                    EMBER_STEP_WIDE(a5, dec8_vperm<Code, 5>(z, T));
                    EMBER_STEP_WIDE(a6, dec8_vperm<Code, 6>(z, T));
                    EMBER_STEP_WIDE(a7, dec8_vperm<Code, 7>(z, T));
#undef EMBER_STEP_WIDE
                }
            }
            int32_t* out = acc + 16u * ti;
            const __m256i ap[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
            for (int p = 0; p < 8; ++p) {
                if constexpr (narrow) reduce_halves(ap[p], out[2 * p], out[2 * p + 1]);
                else reduce_hadd(ap[p], out[2 * p], out[2 * p + 1]);
            }
        }
        return;
    }

    constexpr uint32_t kBatchM = 4u;
    __m256i accs[kBatchM][8];
    for (uint32_t m0 = 0; m0 < M; m0 += kBatchM) {
        const uint32_t mc = std::min(kBatchM, M - m0);
        for (uint32_t ti = 0; ti < w.N / 16u; ++ti) {
            for (uint32_t m = 0; m < mc; ++m) {
                for (int p = 0; p < 8; ++p) accs[m][p] = _mm256_setzero_si256();
            }
            const uint32_t* row_tiles = st + uint64_t(ti) * nt * W;
            for (uint32_t tj = 0; tj < nt; ++tj) {
                const uint32_t* tile = row_tiles + uint64_t(tj) * W;
                const TileYmm z = load_tile_ymm<Code>(tile);
                __m256i rv[8];
                dec8_vperm_all<Code>(z, T, rv);
                for (uint32_t m = 0; m < mc; ++m) {
                    const int8_t* am = a + uint64_t(m0 + m) * lda + 16u * tj;
                    if constexpr (narrow) {
                        const __m256i A = bcast16(am);
                        for (int p = 0; p < 8; ++p) {
                            accs[m][p] = _mm256_add_epi32(
                                accs[m][p], _mm256_madd_epi16(_mm256_maddubs_epi16(rv[p], A), ones));
                        }
                    } else {
                        const __m256i aw = _mm256_cvtepi8_epi16(
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(am)));
                        for (int p = 0; p < 8; ++p) {
                            const __m256i lo16 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(rv[p]));
                            const __m256i hi16 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(rv[p], 1));
                            const __m256i h = _mm256_hadd_epi32(_mm256_madd_epi16(lo16, aw),
                                                                _mm256_madd_epi16(hi16, aw));
                            accs[m][p] = _mm256_add_epi32(accs[m][p], h);
                        }
                    }
                }
            }
            for (uint32_t m = 0; m < mc; ++m) {
                int32_t* out = acc + uint64_t(m0 + m) * w.N + 16u * ti;
                for (int p = 0; p < 8; ++p) {
                    if constexpr (narrow) reduce_halves(accs[m][p], out[2 * p], out[2 * p + 1]);
                    else reduce_hadd(accs[m][p], out[2 * p], out[2 * p + 1]);
                }
            }
        }
    }
}

void acc_packed_avx2(const MatrixView& w, const int8_t* a, uint32_t lda, uint32_t M, int32_t* acc) {
    switch (w.code) {
        case fitq::kT2:   acc_packed_avx2_impl<fitq::kT2>(w, a, lda, M, acc); return;
        case fitq::kT2p5: acc_packed_avx2_impl<fitq::kT2p5>(w, a, lda, M, acc); return;
        case fitq::kT3:   acc_packed_avx2_impl<fitq::kT3>(w, a, lda, M, acc); return;
        case fitq::kT3p5: acc_packed_avx2_impl<fitq::kT3p5>(w, a, lda, M, acc); return;
        case fitq::kT4:   acc_packed_avx2_impl<fitq::kT4>(w, a, lda, M, acc); return;
        case fitq::kT5:   acc_packed_avx2_impl<fitq::kT5>(w, a, lda, M, acc); return;
        case fitq::kT6:   acc_packed_avx2_impl<fitq::kT6>(w, a, lda, M, acc); return;
        default: break;
    }
    throw std::runtime_error("fitq cpu: bad code in acc_packed_avx2");
}

__attribute__((target("avx2,fma"))) inline int32_t hsum8(__m256i v) {
    alignas(32) int32_t t[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(t), v);
    return t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7];
}

__attribute__((target("avx2,fma"))) void acc_plain8_avx2(const MatrixView& w, const int8_t* a, uint32_t lda,
                                                         uint32_t M, int32_t* acc) {
    const uint8_t* u = static_cast<const uint8_t*>(w.data);
    for (uint32_t r = 0; r < w.N; ++r) {
        const uint8_t* row = u + uint64_t(r) * w.K;
        for (uint32_t m = 0; m < M; ++m) {
            const int8_t* am = a + uint64_t(m) * lda;
            __m256i s = _mm256_setzero_si256();
            for (uint32_t j = 0; j < w.K; j += 16) {
                const __m256i q16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + j)));
                const __m256i a16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(am + j)));
                s = _mm256_add_epi32(s, _mm256_madd_epi16(q16, a16));
            }
            acc[uint64_t(m) * w.N + r] = hsum8(s);
        }
    }
}

template <int NT, int Code>
__attribute__((target("avx2,fma"))) void acc_packed_batch_avx2_impl(const MatrixView& w, const int8_t* const a[4],
                                                                    int32_t* acc) {
    const StepTab& T = step_tab(Code);
    const uint32_t nt = w.K / 16u;
    constexpr uint32_t W = fitq::kCodes[Code].W;
    constexpr bool narrow = fitq::kCodes[Code].q_max <= 127;
    const uint32_t* st = static_cast<const uint32_t*>(w.data);
    for (uint32_t ti = 0; ti < w.N / 16u; ++ti) {
        __m256i accs[NT][8];
        for (int t = 0; t < NT; ++t) {
            for (int p = 0; p < 8; ++p) accs[t][p] = _mm256_setzero_si256();
        }
        const uint32_t* row_tiles = st + uint64_t(ti) * nt * W;
        for (uint32_t tj = 0; tj < nt; ++tj) {
            const uint32_t* tile = row_tiles + uint64_t(tj) * W;
            const TileYmm z = load_tile_ymm<Code>(tile);
            __m256i rv[8];
            dec8_vperm_all<Code>(z, T, rv);
            if constexpr (narrow) {
                const __m256i ones = _mm256_set1_epi16(1);
                __m256i A[NT];
                for (int t = 0; t < NT; ++t) A[t] = bcast16(a[t] + 16u * tj);
                for (int p = 0; p < 8; ++p) {
                    for (int t = 0; t < NT; ++t) {
                        accs[t][p] = _mm256_add_epi32(
                            accs[t][p], _mm256_madd_epi16(_mm256_maddubs_epi16(rv[p], A[t]), ones));
                    }
                }
            } else {
                __m256i aw[NT];
                for (int t = 0; t < NT; ++t) {
                    aw[t] = _mm256_cvtepi8_epi16(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(a[t] + 16u * tj)));
                }
                for (int p = 0; p < 8; ++p) {
                    const __m256i lo16 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(rv[p]));
                    const __m256i hi16 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(rv[p], 1));
                    for (int t = 0; t < NT; ++t) {
                        const __m256i h = _mm256_hadd_epi32(_mm256_madd_epi16(lo16, aw[t]),
                                                            _mm256_madd_epi16(hi16, aw[t]));
                        accs[t][p] = _mm256_add_epi32(accs[t][p], h);
                    }
                }
            }
        }
        for (int t = 0; t < NT; ++t) {
            int32_t* out = acc + uint64_t(t) * w.N + 16u * ti;
            for (int p = 0; p < 8; ++p) {
                if constexpr (narrow) reduce_halves(accs[t][p], out[2 * p], out[2 * p + 1]);
                else reduce_hadd(accs[t][p], out[2 * p], out[2 * p + 1]);
            }
        }
    }
}

template <int NT>
void acc_packed_batch_avx2(const MatrixView& w, const int8_t* const a[4], int32_t* acc) {
    switch (w.code) {
        case fitq::kT2:   acc_packed_batch_avx2_impl<NT, fitq::kT2>(w, a, acc); return;
        case fitq::kT2p5: acc_packed_batch_avx2_impl<NT, fitq::kT2p5>(w, a, acc); return;
        case fitq::kT3:   acc_packed_batch_avx2_impl<NT, fitq::kT3>(w, a, acc); return;
        case fitq::kT3p5: acc_packed_batch_avx2_impl<NT, fitq::kT3p5>(w, a, acc); return;
        case fitq::kT4:   acc_packed_batch_avx2_impl<NT, fitq::kT4>(w, a, acc); return;
        case fitq::kT5:   acc_packed_batch_avx2_impl<NT, fitq::kT5>(w, a, acc); return;
        case fitq::kT6:   acc_packed_batch_avx2_impl<NT, fitq::kT6>(w, a, acc); return;
        default: break;
    }
    throw std::runtime_error("fitq cpu: bad code in acc_packed_batch_avx2");
}

template <int NT>
__attribute__((target("avx2,fma"))) void acc_plain8_batch_avx2(const MatrixView& w, const int8_t* const a[4],
                                                               int32_t* acc) {
    const uint8_t* u = static_cast<const uint8_t*>(w.data);
    const uint32_t K = w.K;
    uint32_t r = 0;
    for (; r + 2u <= w.N; r += 2u) {
        const uint8_t* row0 = u + uint64_t(r + 0u) * K;
        const uint8_t* row1 = u + uint64_t(r + 1u) * K;
        __m256i s0[NT], s1[NT];
        for (int t = 0; t < NT; ++t) {
            s0[t] = _mm256_setzero_si256();
            s1[t] = _mm256_setzero_si256();
        }
        for (uint32_t j = 0; j < K; j += 16u) {
            __m256i a16[NT];
            for (int t = 0; t < NT; ++t) {
                a16[t] = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a[t] + j)));
            }
            const __m256i q0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row0 + j)));
            for (int t = 0; t < NT; ++t) s0[t] = _mm256_add_epi32(s0[t], _mm256_madd_epi16(q0, a16[t]));
            const __m256i q1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row1 + j)));
            for (int t = 0; t < NT; ++t) s1[t] = _mm256_add_epi32(s1[t], _mm256_madd_epi16(q1, a16[t]));
        }
        for (int t = 0; t < NT; ++t) {
            int32_t* out = acc + uint64_t(t) * w.N + r;
            out[0] = hsum8(s0[t]);
            out[1] = hsum8(s1[t]);
        }
    }
    for (; r < w.N; ++r) {
        const uint8_t* row = u + uint64_t(r) * K;
        __m256i s[NT];
        for (int t = 0; t < NT; ++t) s[t] = _mm256_setzero_si256();
        for (uint32_t j = 0; j < K; j += 16u) {
            const __m256i q16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + j)));
            for (int t = 0; t < NT; ++t) {
                const __m256i a16_t =
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a[t] + j)));
                s[t] = _mm256_add_epi32(s[t], _mm256_madd_epi16(q16, a16_t));
            }
        }
        for (int t = 0; t < NT; ++t) acc[uint64_t(t) * w.N + r] = hsum8(s[t]);
    }
}

// ---------------------------------------------------------------------------
// AVX2 + AVX-VNNI (VEX vpdpbusd: u8 x i8 -> i32, no saturation, no bias XOR)
// ---------------------------------------------------------------------------
template <int Code>
__attribute__((target("avx2,fma,avxvnni"))) void acc_packed_avx2vnni_impl(const MatrixView& w, const int8_t* a,
                                                                          uint32_t lda, uint32_t M, int32_t* acc) {
    const StepTab& T = step_tab(Code);
    const uint32_t nt = w.K / 16u;
    constexpr uint32_t W = fitq::kCodes[Code].W;
    const uint32_t* st = static_cast<const uint32_t*>(w.data);

    if (M == 1u) {
        for (uint32_t ti = 0; ti < w.N / 16u; ++ti) {
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
            __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
            __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
            __m256i a6 = _mm256_setzero_si256(), a7 = _mm256_setzero_si256();
            const uint32_t* row_tiles = st + uint64_t(ti) * nt * W;
            for (uint32_t tj = 0; tj < nt; ++tj) {
                const uint32_t* tile = row_tiles + uint64_t(tj) * W;
                if (tj + 2u < nt) {
                    _mm_prefetch(reinterpret_cast<const char*>(tile + 2u * W), _MM_HINT_T0);
                    if constexpr (W > 16u) {
                        _mm_prefetch(reinterpret_cast<const char*>(tile + 2u * W + 16u), _MM_HINT_T0);
                    }
                    if constexpr (W > 32u) {
                        _mm_prefetch(reinterpret_cast<const char*>(tile + 2u * W + 32u), _MM_HINT_T0);
                    }
                }
                const TileYmm z = load_tile_ymm<Code>(tile);
                const __m256i A = bcast16(a + 16u * tj);
                a0 = _mm256_dpbusd_avx_epi32(a0, dec8_vperm<Code, 0>(z, T), A);
                a1 = _mm256_dpbusd_avx_epi32(a1, dec8_vperm<Code, 1>(z, T), A);
                a2 = _mm256_dpbusd_avx_epi32(a2, dec8_vperm<Code, 2>(z, T), A);
                a3 = _mm256_dpbusd_avx_epi32(a3, dec8_vperm<Code, 3>(z, T), A);
                a4 = _mm256_dpbusd_avx_epi32(a4, dec8_vperm<Code, 4>(z, T), A);
                a5 = _mm256_dpbusd_avx_epi32(a5, dec8_vperm<Code, 5>(z, T), A);
                a6 = _mm256_dpbusd_avx_epi32(a6, dec8_vperm<Code, 6>(z, T), A);
                a7 = _mm256_dpbusd_avx_epi32(a7, dec8_vperm<Code, 7>(z, T), A);
            }
            int32_t* out = acc + 16u * ti;
            const __m256i ap[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
            for (int p = 0; p < 8; ++p) reduce_halves(ap[p], out[2 * p], out[2 * p + 1]);
        }
        return;
    }

    constexpr uint32_t kBatchM = 4u;
    __m256i accs[kBatchM][8];
    for (uint32_t m0 = 0; m0 < M; m0 += kBatchM) {
        const uint32_t mc = std::min(kBatchM, M - m0);
        for (uint32_t ti = 0; ti < w.N / 16u; ++ti) {
            for (uint32_t m = 0; m < mc; ++m) {
                for (int p = 0; p < 8; ++p) accs[m][p] = _mm256_setzero_si256();
            }
            const uint32_t* row_tiles = st + uint64_t(ti) * nt * W;
            for (uint32_t tj = 0; tj < nt; ++tj) {
                const uint32_t* tile = row_tiles + uint64_t(tj) * W;
                const TileYmm z = load_tile_ymm<Code>(tile);
                __m256i rv[8];
                dec8_vperm_all<Code>(z, T, rv);
                for (uint32_t m = 0; m < mc; ++m) {
                    const __m256i A = bcast16(a + uint64_t(m0 + m) * lda + 16u * tj);
                    for (int p = 0; p < 8; ++p) accs[m][p] = _mm256_dpbusd_avx_epi32(accs[m][p], rv[p], A);
                }
            }
            for (uint32_t m = 0; m < mc; ++m) {
                int32_t* out = acc + uint64_t(m0 + m) * w.N + 16u * ti;
                for (int p = 0; p < 8; ++p) reduce_halves(accs[m][p], out[2 * p], out[2 * p + 1]);
            }
        }
    }
}

void acc_packed_avx2vnni(const MatrixView& w, const int8_t* a, uint32_t lda, uint32_t M, int32_t* acc) {
    switch (w.code) {
        case fitq::kT2:   acc_packed_avx2vnni_impl<fitq::kT2>(w, a, lda, M, acc); return;
        case fitq::kT2p5: acc_packed_avx2vnni_impl<fitq::kT2p5>(w, a, lda, M, acc); return;
        case fitq::kT3:   acc_packed_avx2vnni_impl<fitq::kT3>(w, a, lda, M, acc); return;
        case fitq::kT3p5: acc_packed_avx2vnni_impl<fitq::kT3p5>(w, a, lda, M, acc); return;
        case fitq::kT4:   acc_packed_avx2vnni_impl<fitq::kT4>(w, a, lda, M, acc); return;
        case fitq::kT5:   acc_packed_avx2vnni_impl<fitq::kT5>(w, a, lda, M, acc); return;
        case fitq::kT6:   acc_packed_avx2vnni_impl<fitq::kT6>(w, a, lda, M, acc); return;
        default: break;
    }
    throw std::runtime_error("fitq cpu: bad code in acc_packed_avx2vnni");
}

__attribute__((target("avx2,fma,avxvnni"))) void acc_plain8_avx2vnni(const MatrixView& w, const int8_t* a,
                                                                     uint32_t lda, uint32_t M, int32_t* acc) {
    const uint8_t* u = static_cast<const uint8_t*>(w.data);
    for (uint32_t r = 0; r < w.N; ++r) {
        const uint8_t* row = u + uint64_t(r) * w.K;
        for (uint32_t m = 0; m < M; ++m) {
            const int8_t* am = a + uint64_t(m) * lda;
            __m256i s = _mm256_setzero_si256();
            uint32_t j = 0;
            for (; j + 32 <= w.K; j += 32) {
                s = _mm256_dpbusd_avx_epi32(s, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + j)),
                                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(am + j)));
            }
            int32_t tail = 0;
            for (; j < w.K; ++j) tail += int32_t(row[j]) * int32_t(am[j]);
            acc[uint64_t(m) * w.N + r] = hsum8(s) + tail;
        }
    }
}

template <int NT, int Code>
__attribute__((target("avx2,fma,avxvnni"))) void acc_packed_batch_avx2vnni_impl(const MatrixView& w,
                                                                                const int8_t* const a[4],
                                                                                int32_t* acc) {
    const StepTab& T = step_tab(Code);
    const uint32_t nt = w.K / 16u;
    constexpr uint32_t W = fitq::kCodes[Code].W;
    const uint32_t* st = static_cast<const uint32_t*>(w.data);
    for (uint32_t ti = 0; ti < w.N / 16u; ++ti) {
        __m256i accs[NT][8];
        for (int t = 0; t < NT; ++t) {
            for (int p = 0; p < 8; ++p) accs[t][p] = _mm256_setzero_si256();
        }
        const uint32_t* row_tiles = st + uint64_t(ti) * nt * W;
        for (uint32_t tj = 0; tj < nt; ++tj) {
            const uint32_t* tile = row_tiles + uint64_t(tj) * W;
            if (tj + 2u < nt) {
                _mm_prefetch(reinterpret_cast<const char*>(tile + 2u * W), _MM_HINT_T0);
                if constexpr (W > 16u) {
                    _mm_prefetch(reinterpret_cast<const char*>(tile + 2u * W + 16u), _MM_HINT_T0);
                }
                if constexpr (W > 32u) {
                    _mm_prefetch(reinterpret_cast<const char*>(tile + 2u * W + 32u), _MM_HINT_T0);
                }
            }
            const TileYmm z = load_tile_ymm<Code>(tile);
            __m256i rv[8];
            dec8_vperm_all<Code>(z, T, rv);
            for (int t = 0; t < NT; ++t) {
                const __m256i At = bcast16(a[t] + 16u * tj);
                for (int p = 0; p < 8; ++p) {
                    accs[t][p] = _mm256_dpbusd_avx_epi32(accs[t][p], rv[p], At);
                }
            }
        }
        for (int t = 0; t < NT; ++t) {
            int32_t* out = acc + uint64_t(t) * w.N + 16u * ti;
            for (int p = 0; p < 8; ++p) reduce_halves(accs[t][p], out[2 * p], out[2 * p + 1]);
        }
    }
}

template <int NT>
void acc_packed_batch_avx2vnni(const MatrixView& w, const int8_t* const a[4], int32_t* acc) {
    switch (w.code) {
        case fitq::kT2:   acc_packed_batch_avx2vnni_impl<NT, fitq::kT2>(w, a, acc); return;
        case fitq::kT2p5: acc_packed_batch_avx2vnni_impl<NT, fitq::kT2p5>(w, a, acc); return;
        case fitq::kT3:   acc_packed_batch_avx2vnni_impl<NT, fitq::kT3>(w, a, acc); return;
        case fitq::kT3p5: acc_packed_batch_avx2vnni_impl<NT, fitq::kT3p5>(w, a, acc); return;
        case fitq::kT4:   acc_packed_batch_avx2vnni_impl<NT, fitq::kT4>(w, a, acc); return;
        case fitq::kT5:   acc_packed_batch_avx2vnni_impl<NT, fitq::kT5>(w, a, acc); return;
        case fitq::kT6:   acc_packed_batch_avx2vnni_impl<NT, fitq::kT6>(w, a, acc); return;
        default: break;
    }
    throw std::runtime_error("fitq cpu: bad code in acc_packed_batch_avx2vnni");
}

template <int NT>
__attribute__((target("avx2,fma,avxvnni"))) void acc_plain8_batch_avx2vnni(const MatrixView& w,
                                                                           const int8_t* const a[4], int32_t* acc) {
    const uint8_t* u = static_cast<const uint8_t*>(w.data);
    const uint32_t K = w.K;
    uint32_t r = 0;
    for (; r + 2u <= w.N; r += 2u) {
        const uint8_t* row0 = u + uint64_t(r + 0u) * K;
        const uint8_t* row1 = u + uint64_t(r + 1u) * K;
        __m256i s0[NT], s1[NT];
        for (int t = 0; t < NT; ++t) {
            s0[t] = _mm256_setzero_si256();
            s1[t] = _mm256_setzero_si256();
        }
        uint32_t j = 0;
        for (; j + 32u <= K; j += 32u) {
            __m256i A[NT];
            for (int t = 0; t < NT; ++t) {
                A[t] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[t] + j));
            }
            const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row0 + j));
            for (int t = 0; t < NT; ++t) s0[t] = _mm256_dpbusd_avx_epi32(s0[t], w0, A[t]);
            const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row1 + j));
            for (int t = 0; t < NT; ++t) s1[t] = _mm256_dpbusd_avx_epi32(s1[t], w1, A[t]);
        }
        if (j + 16u <= K) {
            __m256i A[NT];
            for (int t = 0; t < NT; ++t) {
                A[t] = _mm256_zextsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a[t] + j)));
            }
            const __m256i w0 = _mm256_zextsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row0 + j)));
            for (int t = 0; t < NT; ++t) s0[t] = _mm256_dpbusd_avx_epi32(s0[t], w0, A[t]);
            const __m256i w1 = _mm256_zextsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row1 + j)));
            for (int t = 0; t < NT; ++t) s1[t] = _mm256_dpbusd_avx_epi32(s1[t], w1, A[t]);
            j += 16u;
        }
        for (int t = 0; t < NT; ++t) {
            int32_t tail0 = 0, tail1 = 0;
            for (uint32_t jj = j; jj < K; ++jj) {
                const int32_t av = int32_t(a[t][jj]);
                tail0 += int32_t(row0[jj]) * av;
                tail1 += int32_t(row1[jj]) * av;
            }
            int32_t* out = acc + uint64_t(t) * w.N + r;
            out[0] = hsum8(s0[t]) + tail0;
            out[1] = hsum8(s1[t]) + tail1;
        }
    }
    for (; r < w.N; ++r) {
        const uint8_t* row = u + uint64_t(r) * K;
        __m256i s[NT];
        for (int t = 0; t < NT; ++t) s[t] = _mm256_setzero_si256();
        uint32_t j = 0;
        for (; j + 32u <= K; j += 32u) {
            const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + j));
            for (int t = 0; t < NT; ++t) {
                s[t] = _mm256_dpbusd_avx_epi32(s[t], wv,
                                               _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[t] + j)));
            }
        }
        if (j + 16u <= K) {
            const __m256i wv = _mm256_zextsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + j)));
            for (int t = 0; t < NT; ++t) {
                const __m256i av128 =
                    _mm256_zextsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a[t] + j)));
                s[t] = _mm256_dpbusd_avx_epi32(s[t], wv, av128);
            }
            j += 16u;
        }
        for (int t = 0; t < NT; ++t) {
            int32_t tail = 0;
            for (uint32_t jj = j; jj < K; ++jj) tail += int32_t(row[jj]) * int32_t(a[t][jj]);
            acc[uint64_t(t) * w.N + r] = hsum8(s[t]) + tail;
        }
    }
}

// ---------------------------------------------------------------------------
// AVX-512 + VNNI: 16 steps (= 4 tile rows, 64 bytes) per ZMM
// ---------------------------------------------------------------------------
#define EMBER_T512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma")))

EMBER_T512 inline __m512i ld16(const int32_t* p) { return _mm512_load_si512(p); }
EMBER_T512 inline __m512i ld16u(const uint32_t* p) { return _mm512_load_si512(p); }

// Zero-gather AVX-512 tile decode: every FITQ 16x16 tile fits in 1..3 ZMM registers
// (coarse <= 24 words, fine <= 32 words). Loading the tile once with contiguous/masked
// vector loads and indexing via in-register VPERMD / VPERMT2D eliminates all 12..16
// microcoded VPGATHERDD instructions per tile and replaces sc/delta multiplies with shifts.
struct TileZmm {
    __m512i zc0, zc1, zf0, zf1;
};

template <int Code>
EMBER_T512 inline TileZmm load_tile_zmm(const uint32_t* tile) {
    TileZmm z{};
    if constexpr (Code == fitq::kT2) {
        z.zc0 = _mm512_loadu_si512(tile);
    } else if constexpr (Code == fitq::kT2p5) {
        z.zc0 = _mm512_loadu_si512(tile);
        z.zc1 = _mm512_maskz_loadu_epi32(__mmask16(0x000Fu), tile + 16);
    } else if constexpr (Code == fitq::kT3) {
        z.zc0 = _mm512_loadu_si512(tile);
        z.zc1 = _mm512_maskz_loadu_epi32(__mmask16(0x00FFu), tile + 16);
    } else if constexpr (Code == fitq::kT3p5) {
        z.zc0 = _mm512_maskz_loadu_epi32(__mmask16(0x0FFFu), tile);
        z.zf0 = _mm512_loadu_si512(tile + 12);
    } else if constexpr (Code == fitq::kT4) {
        z.zc0 = _mm512_loadu_si512(tile);
        z.zf0 = _mm512_loadu_si512(tile + 16);
    } else if constexpr (Code == fitq::kT5) {
        z.zc0 = _mm512_loadu_si512(tile);
        z.zf0 = _mm512_loadu_si512(tile + 16);
        z.zf1 = _mm512_maskz_loadu_epi32(__mmask16(0x00FFu), tile + 32);
    } else { // kT6
        z.zc0 = _mm512_loadu_si512(tile);
        z.zf0 = _mm512_loadu_si512(tile + 16);
        z.zf1 = _mm512_loadu_si512(tile + 32);
    }
    return z;
}

template <int Code>
EMBER_T512 inline __m512i dec16_vperm(const TileZmm& z, const StepTab& T, int p) {
    const int b = 16 * p;
    __m512i w0, w1;
    if constexpr (Code == fitq::kT2p5 || Code == fitq::kT3) {
        w0 = _mm512_permutex2var_epi32(z.zc0, ld16(T.i0 + b), z.zc1);
        w1 = _mm512_permutex2var_epi32(z.zc0, ld16(T.i1 + b), z.zc1);
    } else {
        w0 = _mm512_permutexvar_epi32(ld16(T.i0 + b), z.zc0);
        w1 = _mm512_permutexvar_epi32(ld16(T.i1 + b), z.zc0);
    }
    __m512i x = _mm512_or_si512(_mm512_sllv_epi32(w0, ld16(T.sh + b)), _mm512_srlv_epi32(w1, ld16(T.rsh + b)));
    if constexpr (Code == fitq::kT2 || Code == fitq::kT2p5 || Code == fitq::kT3) {
        const __m512i r1 = _mm512_mullo_epi32(x, ld16u(T.k0 + b));
        const __m512i y = _mm512_and_si512(r1, _mm512_set1_epi32(int(0x87878787u)));
        return _mm512_add_epi32(_mm512_add_epi32(y, _mm512_slli_epi32(y, 4)), r1);
    } else {
        if constexpr (Code == fitq::kT3p5) {
            x = _mm512_and_si512(x, _mm512_set1_epi32(0x00FFFFFF));
        }
        const __m512i m0f = _mm512_set1_epi32(0x0F0F0F0F);
        const __m512i A = _mm512_mullo_epi32(x, ld16u(T.k0 + b));
        __m512i c = _mm512_add_epi32(_mm512_and_si512(A, m0f), _mm512_and_si512(_mm512_srli_epi32(A, 4), m0f));
        if constexpr (Code != fitq::kT3p5) {
            const __m512i B = _mm512_mullo_epi32(x, ld16u(T.k1 + b));
            c = _mm512_add_epi32(c, _mm512_and_si512(B, m0f));
        }
        if constexpr (Code == fitq::kT3p5 || Code == fitq::kT4) {
            // sc = 1, delta = 4, f_bits = 2 (mask 0x03030303)
            const __m512i fa = _mm512_permutexvar_epi32(ld16(T.fa_rel + b), z.zf0);
            const __m512i fv = _mm512_and_si512(_mm512_srlv_epi32(fa, ld16(T.fa_s + b)),
                                                _mm512_set1_epi32(0x03030303));
            return _mm512_add_epi32(c, _mm512_slli_epi32(fv, 2));
        } else if constexpr (Code == fitq::kT5) {
            // sc = 4, delta = 7, f_bits = 3 (fa_rel/fb_rel in 0..23)
            const __m512i fa = _mm512_permutex2var_epi32(z.zf0, ld16(T.fa_rel + b), z.zf1);
            const __m512i fb = _mm512_permutex2var_epi32(z.zf0, ld16(T.fb_rel + b), z.zf1);
            const __m512i fva = _mm512_and_si512(_mm512_srlv_epi32(fa, ld16(T.fa_s + b)), ld16u(T.fa_m + b));
            const __m512i fvb = _mm512_and_si512(_mm512_srlv_epi32(fb, ld16(T.fb_s + b)), ld16u(T.fb_m + b));
            const __m512i fv = _mm512_or_si512(fva, fvb);
            const __m512i fv7 = _mm512_sub_epi32(_mm512_slli_epi32(fv, 3), fv);
            return _mm512_add_epi32(_mm512_slli_epi32(c, 2), fv7);
        } else { // kT6: sc = 4, delta = 3, f_bits = 4 (p<2 reads zf0[0..15], p>=2 reads zf1[0..15])
            const __m512i zf = (p < 2) ? z.zf0 : z.zf1;
            const __m512i fa = _mm512_permutexvar_epi32(ld16(T.fa_rel + b), zf);
            const __m512i fv = _mm512_and_si512(_mm512_srlv_epi32(fa, ld16(T.fa_s + b)), m0f);
            const __m512i fv3 = _mm512_add_epi32(fv, _mm512_slli_epi32(fv, 1));
            return _mm512_add_epi32(_mm512_slli_epi32(c, 2), fv3);
        }
    }
}

template <int Code>
EMBER_T512 void acc_packed_avx512_impl(const MatrixView& w, const int8_t* a, uint32_t lda, uint32_t M, int32_t* acc) {
    const StepTab& T = step_tab(Code);
    const uint32_t nt = w.K / 16u;
    constexpr uint32_t W = fitq::kCodes[Code].W;
    const uint32_t* st = static_cast<const uint32_t*>(w.data);

    if (M == 1u) {
        for (uint32_t ti = 0; ti < w.N / 16u; ++ti) {
            __m512i acc0 = _mm512_setzero_si512();
            __m512i acc1 = _mm512_setzero_si512();
            __m512i acc2 = _mm512_setzero_si512();
            __m512i acc3 = _mm512_setzero_si512();
            const uint32_t* row_tiles = st + uint64_t(ti) * nt * W;
            for (uint32_t tj = 0; tj < nt; ++tj) {
                const uint32_t* tile = row_tiles + uint64_t(tj) * W;
                if (tj + 2u < nt) {
                    _mm_prefetch(reinterpret_cast<const char*>(tile + 2u * W), _MM_HINT_T0);
                    if constexpr (W > 16u) {
                        _mm_prefetch(reinterpret_cast<const char*>(tile + 2u * W + 16u), _MM_HINT_T0);
                    }
                    if constexpr (W > 32u) {
                        _mm_prefetch(reinterpret_cast<const char*>(tile + 2u * W + 32u), _MM_HINT_T0);
                    }
                }
                const TileZmm z = load_tile_zmm<Code>(tile);
                const __m512i A =
                    _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + 16u * tj)));
                acc0 = _mm512_dpbusd_epi32(acc0, dec16_vperm<Code>(z, T, 0), A);
                acc1 = _mm512_dpbusd_epi32(acc1, dec16_vperm<Code>(z, T, 1), A);
                acc2 = _mm512_dpbusd_epi32(acc2, dec16_vperm<Code>(z, T, 2), A);
                acc3 = _mm512_dpbusd_epi32(acc3, dec16_vperm<Code>(z, T, 3), A);
            }
            int32_t* out = acc + 16u * ti;
            __m512i ap[4] = {acc0, acc1, acc2, acc3};
            for (int p = 0; p < 4; ++p) {
                alignas(64) int32_t t[16];
                _mm512_store_si512(t, ap[p]);
                for (int k = 0; k < 4; ++k) out[4 * p + k] = t[4 * k] + t[4 * k + 1] + t[4 * k + 2] + t[4 * k + 3];
            }
        }
        return;
    }

    __m512i accs[kChunkM][4];
    for (uint32_t m0 = 0; m0 < M; m0 += kChunkM) {
        const uint32_t mc = std::min(kChunkM, M - m0);
        for (uint32_t ti = 0; ti < w.N / 16u; ++ti) {
            for (uint32_t m = 0; m < mc; ++m) {
                for (int p = 0; p < 4; ++p) accs[m][p] = _mm512_setzero_si512();
            }
            const uint32_t* row_tiles = st + uint64_t(ti) * nt * W;
            for (uint32_t tj = 0; tj < nt; ++tj) {
                const uint32_t* tile = row_tiles + uint64_t(tj) * W;
                const TileZmm z = load_tile_zmm<Code>(tile);
                __m512i rv[4];
                for (int p = 0; p < 4; ++p) rv[p] = dec16_vperm<Code>(z, T, p);
                for (uint32_t m = 0; m < mc; ++m) {
                    const __m512i A = _mm512_broadcast_i32x4(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + uint64_t(m0 + m) * lda + 16u * tj)));
                    for (int p = 0; p < 4; ++p) accs[m][p] = _mm512_dpbusd_epi32(accs[m][p], rv[p], A);
                }
            }
            for (uint32_t m = 0; m < mc; ++m) {
                int32_t* out = acc + uint64_t(m0 + m) * w.N + 16u * ti;
                for (int p = 0; p < 4; ++p) {
                    alignas(64) int32_t t[16];
                    _mm512_store_si512(t, accs[m][p]);
                    for (int k = 0; k < 4; ++k) out[4 * p + k] = t[4 * k] + t[4 * k + 1] + t[4 * k + 2] + t[4 * k + 3];
                }
            }
        }
    }
}

void acc_packed_avx512(const MatrixView& w, const int8_t* a, uint32_t lda, uint32_t M, int32_t* acc) {
    switch (w.code) {
        case fitq::kT2:   acc_packed_avx512_impl<fitq::kT2>(w, a, lda, M, acc); return;
        case fitq::kT2p5: acc_packed_avx512_impl<fitq::kT2p5>(w, a, lda, M, acc); return;
        case fitq::kT3:   acc_packed_avx512_impl<fitq::kT3>(w, a, lda, M, acc); return;
        case fitq::kT3p5: acc_packed_avx512_impl<fitq::kT3p5>(w, a, lda, M, acc); return;
        case fitq::kT4:   acc_packed_avx512_impl<fitq::kT4>(w, a, lda, M, acc); return;
        case fitq::kT5:   acc_packed_avx512_impl<fitq::kT5>(w, a, lda, M, acc); return;
        case fitq::kT6:   acc_packed_avx512_impl<fitq::kT6>(w, a, lda, M, acc); return;
        default: break;
    }
    throw std::runtime_error("fitq cpu: bad code in acc_packed_avx512");
}

EMBER_T512 void acc_plain8_avx512(const MatrixView& w, const int8_t* a, uint32_t lda, uint32_t M, int32_t* acc) {
    const uint8_t* u = static_cast<const uint8_t*>(w.data);
    for (uint32_t r = 0; r < w.N; ++r) {
        const uint8_t* row = u + uint64_t(r) * w.K;
        for (uint32_t m = 0; m < M; ++m) {
            const int8_t* am = a + uint64_t(m) * lda;
            __m512i s = _mm512_setzero_si512();
            uint32_t j = 0;
            for (; j + 64 <= w.K; j += 64) {
                s = _mm512_dpbusd_epi32(s, _mm512_loadu_si512(row + j), _mm512_loadu_si512(am + j));
            }
            int32_t tail = 0;
            for (; j < w.K; ++j) tail += int32_t(row[j]) * int32_t(am[j]);
            acc[uint64_t(m) * w.N + r] = _mm512_reduce_add_epi32(s) + tail;
        }
    }
}

template <int NT, int Code>
EMBER_T512 void acc_packed_batch_avx512_impl(const MatrixView& w, const int8_t* const a[4], int32_t* acc) {
    const StepTab& T = step_tab(Code);
    const uint32_t nt = w.K / 16u;
    constexpr uint32_t W = fitq::kCodes[Code].W;
    const uint32_t* st = static_cast<const uint32_t*>(w.data);
    for (uint32_t ti = 0; ti < w.N / 16u; ++ti) {
        __m512i accs[NT][4];
        for (int t = 0; t < NT; ++t) {
            for (int p = 0; p < 4; ++p) accs[t][p] = _mm512_setzero_si512();
        }
        const uint32_t* row_tiles = st + uint64_t(ti) * nt * W;
        for (uint32_t tj = 0; tj < nt; ++tj) {
            const uint32_t* tile = row_tiles + uint64_t(tj) * W;
            if (tj + 2u < nt) {
                _mm_prefetch(reinterpret_cast<const char*>(tile + 2u * W), _MM_HINT_T0);
                if constexpr (W > 16u) {
                    _mm_prefetch(reinterpret_cast<const char*>(tile + 2u * W + 16u), _MM_HINT_T0);
                }
                if constexpr (W > 32u) {
                    _mm_prefetch(reinterpret_cast<const char*>(tile + 2u * W + 32u), _MM_HINT_T0);
                }
            }
            __m512i rv[4];
            {
                const TileZmm z = load_tile_zmm<Code>(tile);
                rv[0] = dec16_vperm<Code>(z, T, 0);
                rv[1] = dec16_vperm<Code>(z, T, 1);
                rv[2] = dec16_vperm<Code>(z, T, 2);
                rv[3] = dec16_vperm<Code>(z, T, 3);
            }
            for (int t = 0; t < NT; ++t) {
                const __m512i At = _mm512_broadcast_i32x4(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(a[t] + 16u * tj)));
                accs[t][0] = _mm512_dpbusd_epi32(accs[t][0], rv[0], At);
                accs[t][1] = _mm512_dpbusd_epi32(accs[t][1], rv[1], At);
                accs[t][2] = _mm512_dpbusd_epi32(accs[t][2], rv[2], At);
                accs[t][3] = _mm512_dpbusd_epi32(accs[t][3], rv[3], At);
            }
        }
        for (int t = 0; t < NT; ++t) {
            int32_t* out = acc + uint64_t(t) * w.N + 16u * ti;
            for (int p = 0; p < 4; ++p) {
                alignas(64) int32_t tmp[16];
                _mm512_store_si512(tmp, accs[t][p]);
                for (int k = 0; k < 4; ++k) {
                    out[4 * p + k] = tmp[4 * k] + tmp[4 * k + 1] + tmp[4 * k + 2] + tmp[4 * k + 3];
                }
            }
        }
    }
}

template <int NT>
void acc_packed_batch_avx512(const MatrixView& w, const int8_t* const a[4], int32_t* acc) {
    switch (w.code) {
        case fitq::kT2:   acc_packed_batch_avx512_impl<NT, fitq::kT2>(w, a, acc); return;
        case fitq::kT2p5: acc_packed_batch_avx512_impl<NT, fitq::kT2p5>(w, a, acc); return;
        case fitq::kT3:   acc_packed_batch_avx512_impl<NT, fitq::kT3>(w, a, acc); return;
        case fitq::kT3p5: acc_packed_batch_avx512_impl<NT, fitq::kT3p5>(w, a, acc); return;
        case fitq::kT4:   acc_packed_batch_avx512_impl<NT, fitq::kT4>(w, a, acc); return;
        case fitq::kT5:   acc_packed_batch_avx512_impl<NT, fitq::kT5>(w, a, acc); return;
        case fitq::kT6:   acc_packed_batch_avx512_impl<NT, fitq::kT6>(w, a, acc); return;
        default: break;
    }
    throw std::runtime_error("fitq cpu: bad code in acc_packed_batch_avx512");
}

template <int NT>
EMBER_T512 void acc_plain8_batch_avx512(const MatrixView& w, const int8_t* const a[4], int32_t* acc) {
    const uint8_t* u = static_cast<const uint8_t*>(w.data);
    const uint32_t K = w.K;
    const uint32_t k_main = K & ~63u;
    const uint32_t k_rem = K - k_main;
    const __mmask64 kmask = k_rem ? __mmask64((uint64_t(1) << k_rem) - 1u) : __mmask64(0);

    uint32_t r = 0;
    for (; r + 4u <= w.N; r += 4u) {
        const uint8_t* row0 = u + uint64_t(r + 0u) * K;
        const uint8_t* row1 = u + uint64_t(r + 1u) * K;
        const uint8_t* row2 = u + uint64_t(r + 2u) * K;
        const uint8_t* row3 = u + uint64_t(r + 3u) * K;
        __m512i s0[NT], s1[NT], s2[NT], s3[NT];
        for (int t = 0; t < NT; ++t) {
            s0[t] = _mm512_setzero_si512();
            s1[t] = _mm512_setzero_si512();
            s2[t] = _mm512_setzero_si512();
            s3[t] = _mm512_setzero_si512();
        }
        for (uint32_t j = 0; j < k_main; j += 64u) {
            __m512i A[NT];
            for (int t = 0; t < NT; ++t) A[t] = _mm512_loadu_si512(a[t] + j);
            const __m512i w0 = _mm512_loadu_si512(row0 + j);
            for (int t = 0; t < NT; ++t) s0[t] = _mm512_dpbusd_epi32(s0[t], w0, A[t]);
            const __m512i w1 = _mm512_loadu_si512(row1 + j);
            for (int t = 0; t < NT; ++t) s1[t] = _mm512_dpbusd_epi32(s1[t], w1, A[t]);
            const __m512i w2 = _mm512_loadu_si512(row2 + j);
            for (int t = 0; t < NT; ++t) s2[t] = _mm512_dpbusd_epi32(s2[t], w2, A[t]);
            const __m512i w3 = _mm512_loadu_si512(row3 + j);
            for (int t = 0; t < NT; ++t) s3[t] = _mm512_dpbusd_epi32(s3[t], w3, A[t]);
        }
        if (k_rem) {
            __m512i A[NT];
            for (int t = 0; t < NT; ++t) A[t] = _mm512_maskz_loadu_epi8(kmask, a[t] + k_main);
            const __m512i w0 = _mm512_maskz_loadu_epi8(kmask, row0 + k_main);
            for (int t = 0; t < NT; ++t) s0[t] = _mm512_dpbusd_epi32(s0[t], w0, A[t]);
            const __m512i w1 = _mm512_maskz_loadu_epi8(kmask, row1 + k_main);
            for (int t = 0; t < NT; ++t) s1[t] = _mm512_dpbusd_epi32(s1[t], w1, A[t]);
            const __m512i w2 = _mm512_maskz_loadu_epi8(kmask, row2 + k_main);
            for (int t = 0; t < NT; ++t) s2[t] = _mm512_dpbusd_epi32(s2[t], w2, A[t]);
            const __m512i w3 = _mm512_maskz_loadu_epi8(kmask, row3 + k_main);
            for (int t = 0; t < NT; ++t) s3[t] = _mm512_dpbusd_epi32(s3[t], w3, A[t]);
        }
        for (int t = 0; t < NT; ++t) {
            int32_t* out = acc + uint64_t(t) * w.N + r;
            out[0] = _mm512_reduce_add_epi32(s0[t]);
            out[1] = _mm512_reduce_add_epi32(s1[t]);
            out[2] = _mm512_reduce_add_epi32(s2[t]);
            out[3] = _mm512_reduce_add_epi32(s3[t]);
        }
    }
    for (; r < w.N; ++r) {
        const uint8_t* row = u + uint64_t(r) * K;
        __m512i s[NT];
        for (int t = 0; t < NT; ++t) s[t] = _mm512_setzero_si512();
        for (uint32_t j = 0; j < k_main; j += 64u) {
            const __m512i wv = _mm512_loadu_si512(row + j);
            for (int t = 0; t < NT; ++t) {
                s[t] = _mm512_dpbusd_epi32(s[t], wv, _mm512_loadu_si512(a[t] + j));
            }
        }
        if (k_rem) {
            const __m512i wv = _mm512_maskz_loadu_epi8(kmask, row + k_main);
            for (int t = 0; t < NT; ++t) {
                s[t] = _mm512_dpbusd_epi32(s[t], wv, _mm512_maskz_loadu_epi8(kmask, a[t] + k_main));
            }
        }
        for (int t = 0; t < NT; ++t) acc[uint64_t(t) * w.N + r] = _mm512_reduce_add_epi32(s[t]);
    }
}

#undef EMBER_T512

// ---------------------------------------------------------------------------
// CPUID
// ---------------------------------------------------------------------------
struct CpuFeat {
    bool avx2 = false, fma = false, avxvnni = false, avx512f = false, avx512bw = false, avx512vl = false,
         avx512vnni = false, os_ymm = false, os_zmm = false;
};

CpuFeat detect() {
    CpuFeat f;
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return f;
    const bool osxsave = (c >> 27) & 1u;
    f.fma = (c >> 12) & 1u;
    if (osxsave) {
        unsigned lo = 0, hi = 0;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        f.os_ymm = (lo & 0x6u) == 0x6u;
        f.os_zmm = (lo & 0xE6u) == 0xE6u;
    }
    if (__get_cpuid_count(7, 0, &a, &b, &c, &d)) {
        f.avx2 = (b >> 5) & 1u;
        f.avx512f = (b >> 16) & 1u;
        f.avx512bw = (b >> 30) & 1u;
        f.avx512vl = (b >> 31) & 1u;
        f.avx512vnni = (c >> 11) & 1u;
    }
    if (__get_cpuid_count(7, 1, &a, &b, &c, &d)) f.avxvnni = (a >> 4) & 1u;
    return f;
}

#endif // EMBER_FITQ_X86

} // namespace

const char* fitq_isa_name(FitqIsa isa) {
    switch (isa) {
        case FitqIsa::Scalar: return "scalar";
        case FitqIsa::Avx2: return "avx2";
        case FitqIsa::Avx2Vnni: return "avx2vnni";
        case FitqIsa::Avx512Vnni: return "avx512vnni";
    }
    return "?";
}

bool fitq_isa_supported(FitqIsa isa) {
    if (isa == FitqIsa::Scalar) return true;
#ifdef EMBER_FITQ_X86
    static const CpuFeat f = detect();
    const bool avx2 = f.avx2 && f.fma && f.os_ymm;
    switch (isa) {
        case FitqIsa::Avx2: return avx2;
        case FitqIsa::Avx2Vnni: return avx2 && f.avxvnni;
        case FitqIsa::Avx512Vnni: return avx2 && f.os_zmm && f.avx512f && f.avx512bw && f.avx512vl && f.avx512vnni;
        default: return false;
    }
#else
    return false;
#endif
}

FitqIsa fitq_best_isa() {
    if (const char* e = std::getenv("EMBER_FITQ_ISA")) {
        const std::string s(e);
        for (FitqIsa i : {FitqIsa::Scalar, FitqIsa::Avx2, FitqIsa::Avx2Vnni, FitqIsa::Avx512Vnni}) {
            if (s == fitq_isa_name(i)) {
                if (!fitq_isa_supported(i)) throw std::runtime_error("EMBER_FITQ_ISA=" + s + ": not supported by this CPU");
                return i;
            }
        }
        throw std::runtime_error("EMBER_FITQ_ISA=" + s + ": unknown tier");
    }
    for (FitqIsa i : {FitqIsa::Avx512Vnni, FitqIsa::Avx2Vnni, FitqIsa::Avx2}) {
        if (fitq_isa_supported(i)) return i;
    }
    return FitqIsa::Scalar;
}

void fitq_accumulate(FitqIsa isa, const MatrixView& w, const int8_t* a, uint32_t lda, uint32_t M, int32_t* acc) {
    check_view(w);
    if (!fitq_isa_supported(isa)) {
        throw std::runtime_error(std::string("fitq cpu: tier ") + fitq_isa_name(isa) + " is not supported here");
    }
    const bool plain = w.code == fitq::kPlain8;
    switch (isa) {
        case FitqIsa::Scalar: acc_scalar(w, a, lda, M, acc); return;
#ifdef EMBER_FITQ_X86
        case FitqIsa::Avx2:
            if (plain) acc_plain8_avx2(w, a, lda, M, acc);
            else acc_packed_avx2(w, a, lda, M, acc);
            return;
        case FitqIsa::Avx2Vnni:
            if (plain) acc_plain8_avx2vnni(w, a, lda, M, acc);
            else acc_packed_avx2vnni(w, a, lda, M, acc);
            return;
        case FitqIsa::Avx512Vnni:
            if (plain) acc_plain8_avx512(w, a, lda, M, acc);
            else acc_packed_avx512(w, a, lda, M, acc);
            return;
#endif
        default: break;
    }
    throw std::runtime_error("fitq cpu: unreachable tier");
}

void fitq_gemv_a8(FitqIsa isa, const MatrixView& w, const int8_t* a, uint32_t lda, const A8Stats* st, uint32_t M,
                  float* y) {
    std::vector<int32_t> acc(size_t(M) * w.N);
    fitq_accumulate(isa, w, a, lda, M, acc.data());
    for (uint32_t m = 0; m < M; ++m) {
        fitq::finish_rows(w, acc.data() + size_t(m) * w.N, st[m], y + size_t(m) * w.N);
    }
}

void fitq_matvec_batch(FitqIsa isa, const MatrixView& w, const int8_t* const a[4], const A8Stats* const st[4],
                       float* const y[4], uint32_t cnt, int32_t* acc_scratch) {
    if (cnt == 0u) return;
    if (cnt > 4u) {
        throw std::runtime_error("fitq cpu: fitq_matvec_batch cnt must be in [1..4]");
    }
    check_view(w);
    if (!fitq_isa_supported(isa)) {
        throw std::runtime_error(std::string("fitq cpu: tier ") + fitq_isa_name(isa) + " is not supported here");
    }
    for (uint32_t t = 0; t < cnt; ++t) {
        if (!a[t] || !st[t] || !y[t]) {
            throw std::runtime_error("fitq cpu: null batch pointer");
        }
    }
    std::vector<int32_t> fallback_scratch;
    int32_t* acc = acc_scratch;
    if (!acc) {
        fallback_scratch.resize(size_t(cnt) * w.N);
        acc = fallback_scratch.data();
    }
    if (cnt == 1u) {
        fitq_accumulate(isa, w, a[0], w.K, 1u, acc);
        fitq::finish_rows(w, acc, *st[0], y[0]);
        return;
    }
    if (isa == FitqIsa::Scalar) {
        for (uint32_t t = 0; t < cnt; ++t) {
            int32_t* acc_t = acc + size_t(t) * w.N;
            acc_scalar(w, a[t], w.K, 1u, acc_t);
            fitq::finish_rows(w, acc_t, *st[t], y[t]);
        }
        return;
    }
#ifdef EMBER_FITQ_X86
    const bool plain = w.code == fitq::kPlain8;
    switch (isa) {
        case FitqIsa::Avx2:
            switch (cnt) {
                case 2u:
                    if (plain) acc_plain8_batch_avx2<2>(w, a, acc);
                    else acc_packed_batch_avx2<2>(w, a, acc);
                    break;
                case 3u:
                    if (plain) acc_plain8_batch_avx2<3>(w, a, acc);
                    else acc_packed_batch_avx2<3>(w, a, acc);
                    break;
                case 4u:
                    if (plain) acc_plain8_batch_avx2<4>(w, a, acc);
                    else acc_packed_batch_avx2<4>(w, a, acc);
                    break;
                default: break;
            }
            break;
        case FitqIsa::Avx2Vnni:
            switch (cnt) {
                case 2u:
                    if (plain) acc_plain8_batch_avx2vnni<2>(w, a, acc);
                    else acc_packed_batch_avx2vnni<2>(w, a, acc);
                    break;
                case 3u:
                    if (plain) acc_plain8_batch_avx2vnni<3>(w, a, acc);
                    else acc_packed_batch_avx2vnni<3>(w, a, acc);
                    break;
                case 4u:
                    if (plain) acc_plain8_batch_avx2vnni<4>(w, a, acc);
                    else acc_packed_batch_avx2vnni<4>(w, a, acc);
                    break;
                default: break;
            }
            break;
        case FitqIsa::Avx512Vnni:
            switch (cnt) {
                case 2u:
                    if (plain) acc_plain8_batch_avx512<2>(w, a, acc);
                    else acc_packed_batch_avx512<2>(w, a, acc);
                    break;
                case 3u:
                    if (plain) acc_plain8_batch_avx512<3>(w, a, acc);
                    else acc_packed_batch_avx512<3>(w, a, acc);
                    break;
                case 4u:
                    if (plain) acc_plain8_batch_avx512<4>(w, a, acc);
                    else acc_packed_batch_avx512<4>(w, a, acc);
                    break;
                default: break;
            }
            break;
        default:
            throw std::runtime_error("fitq cpu: unreachable tier");
    }
    for (uint32_t t = 0; t < cnt; ++t) {
        fitq::finish_rows(w, acc + size_t(t) * w.N, *st[t], y[t]);
    }
    return;
#else
    throw std::runtime_error("fitq cpu: unreachable tier");
#endif
}

#ifdef EMBER_FITQ_X86
__attribute__((target("avx2,fma"))) void silu_mul_avx2(const float* g, const float* u, uint32_t F, float* h) {
    uint32_t j = 0;
    const __m256 one = _mm256_set1_ps(1.0f);
    for (; j + 8u <= F; j += 8u) {
        alignas(32) float ex[8];
        for (uint32_t q = 0; q < 8u; ++q) ex[q] = std::exp(-g[j + q]);
        const __m256 vg = _mm256_loadu_ps(g + j);
        const __m256 vu = _mm256_loadu_ps(u + j);
        const __m256 vex = _mm256_load_ps(ex);
        const __m256 vs = _mm256_div_ps(vg, _mm256_add_ps(one, vex));
        _mm256_storeu_ps(h + j, _mm256_mul_ps(vs, vu));
    }
    for (; j < F; ++j) {
        const float gv = g[j];
        h[j] = (gv / (1.0f + std::exp(-gv))) * u[j];
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma"))) void silu_mul_avx512(
    const float* g, const float* u, uint32_t F, float* h) {
    uint32_t j = 0;
    const __m512 one = _mm512_set1_ps(1.0f);
    for (; j + 16u <= F; j += 16u) {
        alignas(64) float ex[16];
        for (uint32_t q = 0; q < 16u; ++q) ex[q] = std::exp(-g[j + q]);
        const __m512 vg = _mm512_loadu_ps(g + j);
        const __m512 vu = _mm512_loadu_ps(u + j);
        const __m512 vex = _mm512_load_ps(ex);
        const __m512 vs = _mm512_div_ps(vg, _mm512_add_ps(one, vex));
        _mm512_storeu_ps(h + j, _mm512_mul_ps(vs, vu));
    }
    for (; j < F; ++j) {
        const float gv = g[j];
        h[j] = (gv / (1.0f + std::exp(-gv))) * u[j];
    }
}

__attribute__((target("avx2"), optimize("fp-contract=off"))) void accum_weighted_avx2(
    float wgt, const float* yd, uint32_t H, float* y_out) {
    uint32_t j = 0;
    const __m256 vw = _mm256_set1_ps(wgt);
    for (; j + 8u <= H; j += 8u) {
        const __m256 vy = _mm256_loadu_ps(y_out + j);
        const __m256 vd = _mm256_loadu_ps(yd + j);
        _mm256_storeu_ps(y_out + j, _mm256_add_ps(vy, _mm256_mul_ps(vw, vd)));
    }
    for (; j < H; ++j) {
        const float p = wgt * yd[j];
        y_out[j] = y_out[j] + p;
    }
}

__attribute__((target("avx512f"), optimize("fp-contract=off"))) void accum_weighted_avx512(
    float wgt, const float* yd, uint32_t H, float* y_out) {
    uint32_t j = 0;
    const __m512 vw = _mm512_set1_ps(wgt);
    for (; j + 16u <= H; j += 16u) {
        const __m512 vy = _mm512_loadu_ps(y_out + j);
        const __m512 vd = _mm512_loadu_ps(yd + j);
        _mm512_storeu_ps(y_out + j, _mm512_add_ps(vy, _mm512_mul_ps(vw, vd)));
    }
    for (; j < H; ++j) {
        const float p = wgt * yd[j];
        y_out[j] = y_out[j] + p;
    }
}
#endif

void fitq_moe_token(FitqIsa isa, const FitqCpuExpert* experts, const int32_t* ids, const float* weights, uint32_t n,
                    const int8_t* a_gu, const A8Stats& st_gu, uint32_t H, uint32_t F, float* y_out) {
    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [ids](uint32_t x, uint32_t z) { return ids[x] < ids[z]; });
    std::vector<int32_t> acc(std::max(2 * F, H));
    std::vector<float> gu(2 * size_t(F)), h(F), yd(H);
    std::vector<int8_t> a_dn(F);
    std::fill(y_out, y_out + H, 0.0f);
    for (uint32_t k : order) {
        const FitqCpuExpert& ex = experts[ids[k]];
        if (ex.gate_up.N != 2 * F || ex.gate_up.K != H || ex.down.N != H || ex.down.K != F) {
            throw std::runtime_error("fitq cpu moe: expert " + std::to_string(ids[k]) + " has the wrong shapes");
        }
        fitq_accumulate(isa, ex.gate_up, a_gu, H, 1, acc.data());
        fitq::finish_rows(ex.gate_up, acc.data(), st_gu, gu.data());
#ifdef EMBER_FITQ_X86
        if (isa == FitqIsa::Avx512Vnni) {
            silu_mul_avx512(gu.data(), gu.data() + F, F, h.data());
        } else if (isa == FitqIsa::Avx2 || isa == FitqIsa::Avx2Vnni) {
            silu_mul_avx2(gu.data(), gu.data() + F, F, h.data());
        } else
#endif
        {
            for (uint32_t j = 0; j < F; ++j) {
                const float g = gu[j];
                const float s = g / (1.0f + std::exp(-g));
                h[j] = s * gu[F + j];
            }
        }
        const A8Stats st = fitq::rotate_quantize(h.data(), F, ex.down.in_signs, ex.down.rot_in, h.data(), a_dn.data());
        fitq_accumulate(isa, ex.down, a_dn.data(), F, 1, acc.data());
        fitq::finish_rows(ex.down, acc.data(), st, yd.data());
        const float wgt = weights[k];
#ifdef EMBER_FITQ_X86
        if (isa == FitqIsa::Avx512Vnni) {
            accum_weighted_avx512(wgt, yd.data(), H, y_out);
        } else if (isa == FitqIsa::Avx2 || isa == FitqIsa::Avx2Vnni) {
            accum_weighted_avx2(wgt, yd.data(), H, y_out);
        } else
#endif
        {
            for (uint32_t j = 0; j < H; ++j) {
                const float p = wgt * yd[j];
                y_out[j] = y_out[j] + p;
            }
        }
    }
}

} // namespace ember::cpu
