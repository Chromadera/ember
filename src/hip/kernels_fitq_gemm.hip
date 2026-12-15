// ember — HIP FITQ prefill GEMM and grouped MoE prefill kernels (M > 16).
// Uses RDNA3 (gfx11) and RDNA4 (gfx12) hardware INT8/UINT8 WMMA tensor cores
// (v_wmma_i32_16x16x16_iu8: int8 activations x uint8 weights -> exact int32 accumulators,
// bit-identical to sudot4_u8i8 and the CPU reference) with wave-cooperative trellis tile
// decoding (dev_tile_decode_pair) and zero dead workgroups.
#include "fitq_core.h"
#include "hip_common.h"
#include "wmma_traits.h"

namespace ember::kern {

namespace {

using namespace ::ember::fitqdev;
namespace wmma = ::ember::dev::wmma;

constexpr uint32_t kBmGemm = 64;
constexpr uint32_t kBnGemm = 128;
constexpr uint32_t kBmGu = 64;
constexpr uint32_t kBnGu = 128;
constexpr uint32_t kGuThreads = 512;
constexpr uint32_t kWavesGu = kGuThreads / 32;
constexpr uint32_t kMaxTopk = 16;

// Shared union for dense GEMM and MoE Down prefill (16 KiB LDS -> 4 WGs/CU).
// Double-buffered XOR-swizzled K-loop uses 12 KiB (2 * (64 + 128) * 32 B); epilogue stages
// 32 tokens x 128 rows = 16 KiB when rot_out > 1 (rot_out == 1 writes directly without LDS).
union alignas(16) GemmLds {
    struct {
        alignas(16) int32_t s_a[2][kBmGemm][8]; // 2 * 64 * 32 B = 4 KiB
        alignas(16) int32_t s_w[2][kBnGemm][8]; // 2 * 128 * 32 B = 8 KiB
    } k;
    float ly[32u * kBnGemm]; // 16 KiB
};

// Shared union for fused MoE Gate+Up prefill (20 KiB LDS, 512 threads -> 2 WGs/CU).
// Double-buffered XOR-swizzled K-loop uses 20 KiB (4 KiB A + 16 KiB gate+up W); epilogue
// stages 16 tokens x 128 rows for gate + up = 16 KiB. 512 threads (16 waves) give each
// stream-half tile its own wave so acc is 4x8 VGPRs instead of 8x8.
union alignas(16) GuLds {
    struct {
        alignas(16) int32_t s_a[2][kBmGu][8];    // 2 * 64 * 32 B = 4 KiB
        alignas(16) int32_t s_w[2][2][kBnGu][8]; // [buf][0=gate,1=up][128][8] = 16 KiB
    } k;
    struct {
        float lg[16u * kBnGu]; // 8 KiB
        float lu[16u * kBnGu]; // 8 KiB
    } o;
};

__device__ __forceinline__ void fitq_sched_barrier() {
#ifdef __HIP_DEVICE_COMPILE__
    __builtin_amdgcn_sched_barrier(0);
#endif
}

// Prefetch 8 bytes (one ch8 in 0..3) of activations into registers (4-byte aligned safe).
__device__ __forceinline__ uint2 prefetch_a_chunk(const int8_t* __restrict__ aq, uint64_t row_off,
                                                  uint32_t tj, uint32_t kcnt, uint32_t a_ch,
                                                  bool valid_row) {
    if (valid_row && (a_ch >> 1) < kcnt) {
        const int32_t* ap = reinterpret_cast<const int32_t*>(aq + row_off + tj * 16u + a_ch * 8u);
        return make_uint2(uint32_t(ap[0]), uint32_t(ap[1]));
    }
    return make_uint2(0u, 0u);
}

__device__ __forceinline__ void commit_a_chunk(int32_t (*s_a)[8], uint32_t a_row, uint32_t a_ch,
                                               uint2 v) {
    *reinterpret_cast<uint2*>(&s_a[a_row][wmma::swiz_iu8_col(a_row, a_ch)]) = v;
}

template <int C> struct WPrefetchFitq {
    TileRaw<C> t0;
    TileRaw<C> t1;
};

template <> struct WPrefetchFitq<kPlain8> {
    uint2 v0;
    uint2 v1;
};

// Software-pipelined weight prefetch (global -> VGPRs) for dense GEMM / MoE Down.
template <int C>
__device__ __forceinline__ void prefetch_w_k2(const void* __restrict__ data, uint32_t K,
                                              uint32_t row0, uint32_t count_n, uint32_t tj,
                                              uint32_t kcnt, WPrefetchFitq<C>& pf) {
    const uint32_t tid = threadIdx.x;
    if constexpr (C == kPlain8) {
        const uint32_t r0 = tid >> 2;
        const uint32_t c = tid & 3u;
        const uint32_t ksub = c >> 1;
        pf.v0 = make_uint2(0u, 0u);
        pf.v1 = make_uint2(0u, 0u);
        if (ksub < kcnt) {
            if (r0 < count_n) {
                const uint8_t* rp =
                    static_cast<const uint8_t*>(data) + uint64_t(row0 + r0) * K + tj * 16u + c * 8u;
                pf.v0 = *reinterpret_cast<const uint2*>(rp);
            }
            const uint32_t r1 = r0 + 64u;
            if (r1 < count_n) {
                const uint8_t* rp =
                    static_cast<const uint8_t*>(data) + uint64_t(row0 + r1) * K + tj * 16u + c * 8u;
                pf.v1 = *reinterpret_cast<const uint2*>(rp);
            }
        }
    } else {
        constexpr uint32_t W = uint32_t(CodeT<C>::kW);
        const uint32_t wave = tid >> 5;
        const uint32_t lane = tid & 31u;
        const uint32_t tr_cnt = count_n >> 4;
        if (wave < tr_cnt) {
            const uint32_t nt = K >> 4;
            const uint32_t ti = (row0 >> 4) + wave;
            const uint32_t* base = static_cast<const uint32_t*>(data) + (uint64_t(ti) * nt + tj) * W;
            pf.t0 = dev_tile_load_raw<C>(base, lane);
            if (kcnt > 1u) {
                pf.t1 = dev_tile_load_raw<C>(base + W, lane);
            }
        }
    }
}

// Decode prefetched weight tiles and write XOR-swizzled into s_w[count_n][8].
template <int C>
__device__ __forceinline__ void commit_w_k2(const WPrefetchFitq<C>& pf, uint32_t count_n,
                                            uint32_t kcnt, int32_t (*s_w)[8]) {
    const uint32_t tid = threadIdx.x;
    if constexpr (C == kPlain8) {
        const uint32_t r0 = tid >> 2;
        const uint32_t c = tid & 3u;
        if ((c >> 1) < kcnt) {
            if (r0 < count_n) {
                *reinterpret_cast<uint2*>(&s_w[r0][wmma::swiz_iu8_col(r0, c)]) = pf.v0;
            }
            const uint32_t r1 = r0 + 64u;
            if (r1 < count_n) {
                *reinterpret_cast<uint2*>(&s_w[r1][wmma::swiz_iu8_col(r1, c)]) = pf.v1;
            }
        }
    } else {
        const uint32_t wave = tid >> 5;
        const uint32_t lane = tid & 31u;
        const uint32_t tr_cnt = count_n >> 4;
        if (wave < tr_cnt) {
            const uint32_t r = wave * 16u + (lane >> 1);
            const uint32_t h = lane & 1u;
            uint32_t q0, q1;
            dev_tile_decode_raw<C>(pf.t0, lane, q0, q1);
            *reinterpret_cast<uint2*>(&s_w[r][wmma::swiz_iu8_col(r, h)]) = make_uint2(q0, q1);
            if (kcnt > 1u) {
                dev_tile_decode_raw<C>(pf.t1, lane, q0, q1);
                *reinterpret_cast<uint2*>(&s_w[r][wmma::swiz_iu8_col(r, 2u + h)]) =
                    make_uint2(q0, q1);
            }
        }
    }
}

// Prefetch & commit one 128-row half (gate or up) in fused Gate+Up with a 512-thread
// workgroup: for trellis codes waves 0..7 load gate rows, waves 8..15 load up rows; for
// plain8 threads 0..255 load gate and 256..511 load up.  Each thread/wave holds one half's
// raw tile pair only.
template <int C>
__device__ __forceinline__ void prefetch_w_gu_half(const void* __restrict__ data, uint32_t K,
                                                   uint32_t row0, uint32_t F, uint32_t tj,
                                                   uint32_t kcnt, WPrefetchFitq<C>& pf) {
    const uint32_t tid = threadIdx.x;
    if constexpr (C == kPlain8) {
        const uint32_t half = tid >> 8;
        const uint32_t t2 = tid & 255u;
        const uint32_t r = t2 >> 1;
        const uint32_t h = t2 & 1u;
        const uint32_t row = row0 + r;
        const uint8_t* rp = static_cast<const uint8_t*>(data) +
                            uint64_t(half ? (F + row) : row) * K + tj * 16u + h * 8u;
        pf.v0 = *reinterpret_cast<const uint2*>(rp);
        if (kcnt > 1u) {
            pf.v1 = *reinterpret_cast<const uint2*>(rp + 16u);
        }
    } else {
        constexpr uint32_t W = uint32_t(CodeT<C>::kW);
        const uint32_t wave = tid >> 5;
        const uint32_t lane = tid & 31u;
        const uint32_t half = wave >> 3;
        const uint32_t wlocal = wave & 7u;
        const uint32_t nt = K >> 4;
        const uint32_t ti = ((half ? (F + row0) : row0) >> 4) + wlocal;
        const uint32_t* base = static_cast<const uint32_t*>(data) + (uint64_t(ti) * nt + tj) * W;
        pf.t0 = dev_tile_load_raw<C>(base, lane);
        if (kcnt > 1u) {
            pf.t1 = dev_tile_load_raw<C>(base + W, lane);
        }
    }
}

template <int C>
__device__ __forceinline__ void commit_w_gu_half(const WPrefetchFitq<C>& pf, uint32_t kcnt,
                                                 int32_t (*s_w)[kBnGu][8]) {
    const uint32_t tid = threadIdx.x;
    if constexpr (C == kPlain8) {
        const uint32_t half = tid >> 8;
        const uint32_t t2 = tid & 255u;
        const uint32_t r = t2 >> 1;
        const uint32_t h = t2 & 1u;
        *reinterpret_cast<uint2*>(&s_w[half][r][wmma::swiz_iu8_col(r, h)]) = pf.v0;
        if (kcnt > 1u) {
            *reinterpret_cast<uint2*>(&s_w[half][r][wmma::swiz_iu8_col(r, 2u + h)]) = pf.v1;
        }
    } else {
        const uint32_t wave = tid >> 5;
        const uint32_t lane = tid & 31u;
        const uint32_t half = wave >> 3;
        const uint32_t wlocal = wave & 7u;
        const uint32_t r = wlocal * 16u + (lane >> 1);
        const uint32_t h = lane & 1u;
        uint32_t q0, q1;
        dev_tile_decode_raw<C>(pf.t0, lane, q0, q1);
        *reinterpret_cast<uint2*>(&s_w[half][r][wmma::swiz_iu8_col(r, h)]) = make_uint2(q0, q1);
        if (kcnt > 1u) {
            dev_tile_decode_raw<C>(pf.t1, lane, q0, q1);
            *reinterpret_cast<uint2*>(&s_w[half][r][wmma::swiz_iu8_col(r, 2u + h)]) =
                make_uint2(q0, q1);
        }
    }
}

template <int C>
__device__ __forceinline__ void gemm_tile_wmma(const void* __restrict__ data,
                                               const uint16_t* __restrict__ s_row,
                                               const uint32_t* __restrict__ out_signs, float unit,
                                               uint32_t rot_out, const int8_t* __restrict__ aq,
                                               uint32_t lda, const float* __restrict__ amax127,
                                               const int32_t* __restrict__ asum, uint32_t K,
                                               uint32_t m0, uint32_t count_m, uint32_t row0,
                                               uint32_t count_n, GemmLds& sh, float* __restrict__ y,
                                               uint32_t N) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm = wave >> 2;  // 0..1 (each owns 32 M-rows)
    const uint32_t wn = wave & 3u;  // 0..3 (each owns 32 N-rows)
    const uint32_t lr = lane & 15u;
    const uint32_t nt = K >> 4;

    wmma::int32x8 acc[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) acc[mi][ni] = wmma::int32x8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const uint32_t a_row = tid >> 2; // 0..63
    const uint32_t a_ch = tid & 3u;  // 0..3 (8-byte chunks across BK=32)
    const bool a_valid = (a_row < count_m);
    const uint64_t a_row_off = a_valid ? uint64_t(m0 + a_row) * lda : 0ull;

    auto run_mma = [&](uint32_t buf, uint32_t kcnt) {
#pragma unroll
        for (uint32_t ksub = 0; ksub < 2u; ++ksub) {
            if (ksub < kcnt) {
                wmma::iu8_frag fa0, fa1, fb0, fb1;
                wmma::load_iu8_frag_swiz(fa0, sh.k.s_a[buf], wm * 32u + 0u + lr, ksub, lane);
                wmma::load_iu8_frag_swiz(fa1, sh.k.s_a[buf], wm * 32u + 16u + lr, ksub, lane);
                wmma::load_iu8_frag_swiz(fb0, sh.k.s_w[buf], wn * 32u + 0u + lr, ksub, lane);
                wmma::load_iu8_frag_swiz(fb1, sh.k.s_w[buf], wn * 32u + 16u + lr, ksub, lane);
                acc[0][0] = wmma::mma_iu8<true, false, false>(fa0, fb0, acc[0][0]);
                acc[0][1] = wmma::mma_iu8<true, false, false>(fa0, fb1, acc[0][1]);
                acc[1][0] = wmma::mma_iu8<true, false, false>(fa1, fb0, acc[1][0]);
                acc[1][1] = wmma::mma_iu8<true, false, false>(fa1, fb1, acc[1][1]);
                fitq_sched_barrier();
            }
        }
    };

    // Prologue: load + decode tj = 0 into buffer 0
    uint32_t kcnt_cur = (1u < nt) ? 2u : 1u;
    {
        const uint2 apf = prefetch_a_chunk(aq, a_row_off, 0u, kcnt_cur, a_ch, a_valid);
        WPrefetchFitq<C> wpf;
        prefetch_w_k2<C>(data, K, row0, count_n, 0u, kcnt_cur, wpf);
        commit_w_k2<C>(wpf, count_n, kcnt_cur, sh.k.s_w[0]);
        commit_a_chunk(sh.k.s_a[0], a_row, a_ch, apf);
    }
    __syncthreads();

    uint32_t buf = 0u;
    for (uint32_t tj = 2u; tj < nt; tj += 2u) {
        const uint32_t kcnt_nxt = (tj + 1u < nt) ? 2u : 1u;
        const uint2 apf = prefetch_a_chunk(aq, a_row_off, tj, kcnt_nxt, a_ch, a_valid);
        WPrefetchFitq<C> wpf;
        prefetch_w_k2<C>(data, K, row0, count_n, tj, kcnt_nxt, wpf);
        fitq_sched_barrier();

        run_mma(buf, 2u);

        const uint32_t nxt = buf ^ 1u;
        commit_w_k2<C>(wpf, count_n, kcnt_nxt, sh.k.s_w[nxt]);
        commit_a_chunk(sh.k.s_a[nxt], a_row, a_ch, apf);
        __syncthreads();
        buf = nxt;
        kcnt_cur = kcnt_nxt;
    }

    run_mma(buf, kcnt_cur);

    const int32_t c256 = CodeT<C>::kC256;
    const float u = C == kPlain8 ? 1.0f : unit;
    const uint32_t col = wmma::acc_col(lane);

    if (rot_out <= 1u) {
        // Direct coalesced global stores — zero LDS staging!
        for (uint32_t ni = 0; ni < 2u; ++ni) {
            const uint32_t rr = wn * 32u + ni * 16u + col;
            if (rr < count_n) {
                const float sr = f16_to_f32(s_row[row0 + rr]);
                for (uint32_t mi = 0; mi < 2u; ++mi) {
#pragma nounroll
                    for (uint32_t l = 0; l < 8u; ++l) {
                        const uint32_t tm = wm * 32u + mi * 16u + wmma::acc_row(lane, l);
                        if (tm < count_m) {
                            y[uint64_t(m0 + tm) * N + row0 + rr] =
                                epilogue(acc[mi][ni][l], asum[m0 + tm], c256, amax127[m0 + tm], u, sr);
                        }
                    }
                }
            }
        }
    } else {
        // Wait for all waves to finish reading sh.k before aliasing sh.ly!
        __syncthreads();
        // Stage 32 tokens at a time in sh.ly[32 * count_n] (<= 16 KiB) for R_out^-1 butterflies.
        const float inv = inv_sqrt_pow2(rot_out);
        for (uint32_t wm_pass = 0; wm_pass < 2u; ++wm_pass) {
            const uint32_t m_base = wm_pass * 32u;
            if (m_base >= count_m) break;
            const uint32_t pass_m = (count_m - m_base < 32u) ? (count_m - m_base) : 32u;
            if (wm == wm_pass) {
                for (uint32_t ni = 0; ni < 2u; ++ni) {
                    const uint32_t rr = wn * 32u + ni * 16u + col;
                    if (rr < count_n) {
                        const float sr = f16_to_f32(s_row[row0 + rr]);
                        for (uint32_t mi = 0; mi < 2u; ++mi) {
#pragma nounroll
                            for (uint32_t l = 0; l < 8u; ++l) {
                                const uint32_t lm = mi * 16u + wmma::acc_row(lane, l);
                                if (lm < pass_m) {
                                    const uint32_t tm = m_base + lm;
                                    sh.ly[lm * count_n + rr] =
                                        epilogue(acc[mi][ni][l], asum[m0 + tm], c256, amax127[m0 + tm], u, sr);
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
            if (count_n == 128u) {
                // Fast wave-register Hadamard + direct global store (zero extra LDS barrier!).
                for (uint32_t lm = wave; lm < pass_m; lm += kWaves) {
                    const float* p = sh.ly + (lm << 7);
                    float v0 = p[lane + 0u], v1 = p[lane + 32u], v2 = p[lane + 64u], v3 = p[lane + 96u];
                    wave_had_128(v0, v1, v2, v3, lane, rot_out);
                    float* dst = y + uint64_t(m0 + m_base + lm) * N + row0;
                    v0 *= inv; dst[lane + 0u]  = sign_of(out_signs, row0 + lane + 0u)  ? -v0 : v0;
                    v1 *= inv; dst[lane + 32u] = sign_of(out_signs, row0 + lane + 32u) ? -v1 : v1;
                    v2 *= inv; dst[lane + 64u] = sign_of(out_signs, row0 + lane + 64u) ? -v2 : v2;
                    v3 *= inv; dst[lane + 96u] = sign_of(out_signs, row0 + lane + 96u) ? -v3 : v3;
                }
            } else {
                lds_butterflies(sh.ly, count_n, pass_m, rot_out);
                for (uint32_t idx = tid; idx < pass_m * count_n; idx += kThreads) {
                    const uint32_t lm = idx / count_n;
                    const uint32_t rr = idx - lm * count_n;
                    const float v = sh.ly[idx] * inv;
                    y[uint64_t(m0 + m_base + lm) * N + row0 + rr] = sign_of(out_signs, row0 + rr) ? -v : v;
                }
            }
            if (wm_pass == 0u && count_m > 32u) __syncthreads();
        }
    }
}

// L2 / Infinity Cache-friendly tile swizzle (8-row M-groups, matching gemm_core.h).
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

template <int C>
__global__ void __launch_bounds__(kThreads, 4)
k_fitq_gemm(const void* __restrict__ data, const uint16_t* __restrict__ s_row,
            const uint32_t* __restrict__ out_signs, float unit, uint32_t rot_out,
            const int8_t* __restrict__ aq, uint32_t lda, const float* __restrict__ amax127,
            const int32_t* __restrict__ asum, float* __restrict__ y, uint32_t M, uint32_t N,
            uint32_t K) {
    __shared__ GemmLds sh;
    const uint32_t num_n = (N + kBnGemm - 1u) / kBnGemm;
    const uint32_t num_m = (M + kBmGemm - 1u) / kBmGemm;
    if (blockIdx.x >= num_n || blockIdx.y >= num_m) return;
    uint32_t bm_idx, bn_idx;
    swizzle_tile_2d(num_m, num_n, bm_idx, bn_idx);
    const uint32_t row0 = bn_idx * kBnGemm;
    if (row0 >= N) return;
    const uint32_t m0 = bm_idx * kBmGemm;
    if (m0 >= M) return;
    const uint32_t count_n = (N - row0 < kBnGemm) ? (N - row0) : kBnGemm;
    const uint32_t count_m = (M - m0 < kBmGemm) ? (M - m0) : kBmGemm;
    gemm_tile_wmma<C>(data, s_row, out_signs, unit, rot_out, aq, lda, amax127, asum, K, m0, count_m,
                      row0, count_n, sh, y, N);
}

// ---------------------------------------------------------------------------
// Grouped MoE prefill
// ---------------------------------------------------------------------------

struct MoeTask {
    uint32_t e;
    uint32_t off;
    uint32_t cnt;
};

struct MoePfScratch {
    float* h;
    int8_t* qdn;
    float* amax_dn;
    int32_t* sum_dn;
    float* ydn;
    uint32_t* counts;
    uint32_t* offsets;
    uint32_t* write_idx;
    uint32_t* pair_m;
    uint32_t* pair_slot;
    MoeTask* tasks_gu; // tiles of <= kBmGu tokens
    MoeTask* tasks_dn; // tiles of <= kBmGemm tokens
    uint32_t* n_tasks; // [0]=n_gu, [1]=n_dn
};

constexpr uint64_t al256(uint64_t n) { return (n + 255u) & ~255ull; }

MoePfScratch carve_pf(void* p, uint32_t A, uint32_t F, uint32_t H, uint32_t E) {
    uint8_t* b = static_cast<uint8_t*>(p);
    MoePfScratch s{};
    auto take = [&](uint64_t bytes) -> void* {
        void* out = b;
        b += al256(bytes);
        return out;
    };
    const uint32_t max_tasks_gu = E + A / kBmGu + 1u;
    const uint32_t max_tasks_dn = E + A / kBmGemm + 1u;
    s.h = static_cast<float*>(take(uint64_t(A) * F * 4u));
    s.qdn = static_cast<int8_t*>(take(uint64_t(A) * F));
    s.amax_dn = static_cast<float*>(take(uint64_t(A) * 4u));
    s.sum_dn = static_cast<int32_t*>(take(uint64_t(A) * 4u));
    s.ydn = static_cast<float*>(take(uint64_t(A) * H * 4u));
    s.counts = static_cast<uint32_t*>(take(uint64_t(E) * 4u));
    s.offsets = static_cast<uint32_t*>(take(uint64_t(E) * 4u));
    s.write_idx = static_cast<uint32_t*>(take(uint64_t(E) * 4u));
    s.pair_m = static_cast<uint32_t*>(take(uint64_t(A) * 4u));
    s.pair_slot = static_cast<uint32_t*>(take(uint64_t(A) * 4u));
    s.tasks_gu = static_cast<MoeTask*>(take(uint64_t(max_tasks_gu) * sizeof(MoeTask)));
    s.tasks_dn = static_cast<MoeTask*>(take(uint64_t(max_tasks_dn) * sizeof(MoeTask)));
    s.n_tasks = static_cast<uint32_t*>(take(16u));
    return s;
}

__global__ void __launch_bounds__(kThreads)
k_fitq_moe_pf_build(const FitqMoESlot* __restrict__ slots, const int32_t* __restrict__ ids,
                    uint32_t A, uint32_t topk, uint32_t E, uint32_t* __restrict__ counts,
                    uint32_t* __restrict__ offsets, uint32_t* __restrict__ write_idx,
                    uint32_t* __restrict__ pair_m, uint32_t* __restrict__ pair_slot,
                    MoeTask* __restrict__ tasks_gu, MoeTask* __restrict__ tasks_dn,
                    uint32_t* __restrict__ n_tasks) {
    const uint32_t tid = threadIdx.x;
    for (uint32_t e = tid; e < E; e += kThreads) counts[e] = 0u;
    __syncthreads();
    for (uint32_t i = tid; i < A; i += kThreads) {
        const int32_t e = ids[i];
        if (e >= 0 && uint32_t(e) < E && slots[e].gu_data != nullptr &&
            slots[e].dn_data != nullptr) {
            atomicAdd(&counts[e], 1u);
        }
    }
    __syncthreads();
    if (tid == 0u) {
        uint32_t off = 0u;
        uint32_t ngu = 0u;
        uint32_t ndn = 0u;
        for (uint32_t e = 0u; e < E; ++e) {
            const uint32_t c = counts[e];
            offsets[e] = off;
            write_idx[e] = off;
            for (uint32_t pos = 0u; pos < c; pos += kBmGu) {
                const uint32_t n = (c - pos < kBmGu) ? (c - pos) : kBmGu;
                tasks_gu[ngu++] = MoeTask{e, off + pos, n};
            }
            for (uint32_t pos = 0u; pos < c; pos += kBmGemm) {
                const uint32_t n = (c - pos < kBmGemm) ? (c - pos) : kBmGemm;
                tasks_dn[ndn++] = MoeTask{e, off + pos, n};
            }
            off += c;
        }
        n_tasks[0] = ngu;
        n_tasks[1] = ndn;
    }
    __syncthreads();
    for (uint32_t i = tid; i < A; i += kThreads) {
        const int32_t e = ids[i];
        if (e >= 0 && uint32_t(e) < E && slots[e].gu_data != nullptr &&
            slots[e].dn_data != nullptr) {
            const uint32_t pos = atomicAdd(&write_idx[e], 1u);
            pair_m[pos] = i / topk;
            pair_slot[pos] = i;
        }
    }
}

// Fused parallel Gate + Up WMMA tile: BM=64, BN=128 (waves 0..7 = gate N tiles,
// waves 8..15 = up N tiles with 512 threads). Activations are loaded ONCE per BK=32 step
// and shared between gate and up!
template <int C>
__device__ __forceinline__ void gu_tile_wmma(const FitqMoESlot& sl, const int8_t* __restrict__ aq,
                                             uint32_t lda, const float* __restrict__ amax127,
                                             const int32_t* __restrict__ asum,
                                             const uint32_t* __restrict__ pair_m,
                                             const uint32_t* __restrict__ pair_slot,
                                             uint32_t off, uint32_t cnt, uint32_t H, uint32_t F,
                                             uint32_t row0, GuLds& sh, float* __restrict__ h_out) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5; // 0..15
    const uint32_t lane = tid & 31u;
    const uint32_t wg = wave >> 3;   // 0 = gate, 1 = up
    const uint32_t ntile = wave & 7u; // 0..7 (16 N-rows each)
    const uint32_t lr = lane & 15u;
    const uint32_t nt = H >> 4;

    wmma::int32x8 acc[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) acc[mi] = wmma::int32x8{0, 0, 0, 0, 0, 0, 0, 0};

    const bool a_active = tid < 256u;
    const uint32_t a_row = (tid >> 2) & 63u; // 0..63
    const uint32_t a_ch = tid & 3u;          // 0..3
    const bool a_row_active = (cnt > 32u) || (a_row < 32u);
    const bool a_valid = a_active && a_row_active && (a_row < cnt);
    const uint64_t a_row_off = a_valid ? uint64_t(pair_m[off + a_row]) * lda : 0ull;

    auto run_gu_mma = [&](uint32_t buf, uint32_t kcnt) {
#pragma unroll
        for (uint32_t ksub = 0; ksub < 2u; ++ksub) {
            if (ksub < kcnt) {
                wmma::iu8_frag fb;
                wmma::load_iu8_frag_swiz(fb, sh.k.s_w[buf][wg], ntile * 16u + lr, ksub, lane);
#pragma unroll
                for (uint32_t mi = 0; mi < 4u; ++mi) {
                    if (mi * 16u < cnt) {
                        wmma::iu8_frag fa;
                        wmma::load_iu8_frag_swiz(fa, sh.k.s_a[buf], mi * 16u + lr, ksub, lane);
                        acc[mi] = wmma::mma_iu8<true, false, false>(fa, fb, acc[mi]);
                    }
                }
            }
        }
    };

    // Prologue: tj = 0 -> buf = 0
    uint32_t kcnt_cur = (1u < nt) ? 2u : 1u;
    {
        const uint2 apf = prefetch_a_chunk(aq, a_row_off, 0u, kcnt_cur, a_ch, a_valid);
        WPrefetchFitq<C> wpf;
        prefetch_w_gu_half<C>(sl.gu_data, H, row0, F, 0u, kcnt_cur, wpf);
        commit_w_gu_half<C>(wpf, kcnt_cur, sh.k.s_w[0]);
        if (a_active && a_row_active) commit_a_chunk(sh.k.s_a[0], a_row, a_ch, apf);
    }
    __syncthreads();

    uint32_t buf = 0u;
    for (uint32_t tj = 2u; tj < nt; tj += 2u) {
        const uint32_t kcnt_nxt = (tj + 1u < nt) ? 2u : 1u;
        const uint2 apf = prefetch_a_chunk(aq, a_row_off, tj, kcnt_nxt, a_ch, a_valid);
        WPrefetchFitq<C> wpf;
        prefetch_w_gu_half<C>(sl.gu_data, H, row0, F, tj, kcnt_nxt, wpf);
        fitq_sched_barrier();

        run_gu_mma(buf, 2u);

        const uint32_t nxt = buf ^ 1u;
        commit_w_gu_half<C>(wpf, kcnt_nxt, sh.k.s_w[nxt]);
        if (a_active && a_row_active) commit_a_chunk(sh.k.s_a[nxt], a_row, a_ch, apf);
        __syncthreads();
        buf = nxt;
        kcnt_cur = kcnt_nxt;
    }

    run_gu_mma(buf, kcnt_cur);
    // All waves must finish reading sh.k before epilogue writes sh.o.lg / sh.o.lu!
    __syncthreads();

    const int32_t c256 = CodeT<C>::kC256;
    const float u = C == kPlain8 ? 1.0f : sl.gu_unit;
    const uint32_t col = wmma::acc_col(lane);
    const uint32_t rr = ntile * 16u + col;
    const uint32_t r_base = wg * F + row0;
    const uint32_t rot = uint32_t(sl.gu_rot_out);
    const float inv = (rot > 1u) ? inv_sqrt_pow2(rot) : 1.0f;

    // Stage 16 tokens at a time into sh.o.lg[16*128] and sh.o.lu[16*128].
#pragma unroll
    for (uint32_t mi = 0; mi < 4u; ++mi) {
        const uint32_t m_base = mi * 16u;
        if (m_base >= cnt) break;
        const uint32_t pass_m = (cnt - m_base < 16u) ? (cnt - m_base) : 16u;
        float* dst = (wg == 0u) ? sh.o.lg : sh.o.lu;
        const float sr = f16_to_f32(sl.gu_s_row[r_base + rr]);
#pragma nounroll
        for (uint32_t l = 0; l < 8u; ++l) {
            const uint32_t lm = wmma::acc_row(lane, l);
            if (lm < pass_m) {
                const uint32_t tok = pair_m[off + m_base + lm];
                dst[lm * kBnGu + rr] =
                    epilogue(acc[mi][l], asum[tok], c256, amax127[tok], u, sr);
            }
        }
        __syncthreads();
        // Wave-register Hadamard (when rot > 1) + fused SiLU*up + direct global store!
        for (uint32_t lm = wave; lm < pass_m; lm += kWavesGu) {
            const float* pg = sh.o.lg + (lm << 7);
            const float* pu = sh.o.lu + (lm << 7);
            float g0 = pg[lane + 0u], g1 = pg[lane + 32u], g2 = pg[lane + 64u], g3 = pg[lane + 96u];
            float u0 = pu[lane + 0u], u1 = pu[lane + 32u], u2 = pu[lane + 64u], u3 = pu[lane + 96u];
            if (rot > 1u) {
                wave_had_128(g0, g1, g2, g3, lane, rot);
                wave_had_128(u0, u1, u2, u3, lane, rot);
                g0 *= inv; if (sign_of(sl.gu_out_signs, row0 + lane + 0u))  g0 = -g0;
                g1 *= inv; if (sign_of(sl.gu_out_signs, row0 + lane + 32u)) g1 = -g1;
                g2 *= inv; if (sign_of(sl.gu_out_signs, row0 + lane + 64u)) g2 = -g2;
                g3 *= inv; if (sign_of(sl.gu_out_signs, row0 + lane + 96u)) g3 = -g3;
                u0 *= inv; if (sign_of(sl.gu_out_signs, F + row0 + lane + 0u))  u0 = -u0;
                u1 *= inv; if (sign_of(sl.gu_out_signs, F + row0 + lane + 32u)) u1 = -u1;
                u2 *= inv; if (sign_of(sl.gu_out_signs, F + row0 + lane + 64u)) u2 = -u2;
                u3 *= inv; if (sign_of(sl.gu_out_signs, F + row0 + lane + 96u)) u3 = -u3;
            }
            const uint32_t a_slot = pair_slot[off + m_base + lm];
            float* outp = h_out + uint64_t(a_slot) * F + row0;
            outp[lane + 0u]  = (g0 * (1.0f / (1.0f + __expf(-g0)))) * u0;
            outp[lane + 32u] = (g1 * (1.0f / (1.0f + __expf(-g1)))) * u1;
            outp[lane + 64u] = (g2 * (1.0f / (1.0f + __expf(-g2)))) * u2;
            outp[lane + 96u] = (g3 * (1.0f / (1.0f + __expf(-g3)))) * u3;
        }
        if (m_base + 16u < cnt) __syncthreads();
    }
}

__global__ void __launch_bounds__(kGuThreads, 2)
k_fitq_moe_pf_gate_up(const FitqMoESlot* __restrict__ slots, const MoeTask* __restrict__ tasks,
                      const uint32_t* __restrict__ n_tasks, const uint32_t* __restrict__ pair_m,
                      const uint32_t* __restrict__ pair_slot, const int8_t* __restrict__ aq,
                      uint32_t lda, const float* __restrict__ amax127,
                      const int32_t* __restrict__ asum, uint32_t H, uint32_t F,
                      float* __restrict__ h_out) {
    __shared__ GuLds sh;
    const uint32_t row0 = blockIdx.x * kBnGu;
    if (row0 >= F) return;
    if (blockIdx.y >= n_tasks[0]) return;
    const MoeTask tk = tasks[blockIdx.y];
    const FitqMoESlot sl = slots[tk.e];
    const uint32_t code = uint32_t(__builtin_amdgcn_readfirstlane(int(sl.gu_code)));
    switch (code) {
        case kT2: gu_tile_wmma<kT2>(sl, aq, lda, amax127, asum, pair_m, pair_slot, tk.off, tk.cnt, H, F, row0, sh, h_out); break;
        case kT2p5: gu_tile_wmma<kT2p5>(sl, aq, lda, amax127, asum, pair_m, pair_slot, tk.off, tk.cnt, H, F, row0, sh, h_out); break;
        case kT3: gu_tile_wmma<kT3>(sl, aq, lda, amax127, asum, pair_m, pair_slot, tk.off, tk.cnt, H, F, row0, sh, h_out); break;
        case kT3p5: gu_tile_wmma<kT3p5>(sl, aq, lda, amax127, asum, pair_m, pair_slot, tk.off, tk.cnt, H, F, row0, sh, h_out); break;
        case kT4: gu_tile_wmma<kT4>(sl, aq, lda, amax127, asum, pair_m, pair_slot, tk.off, tk.cnt, H, F, row0, sh, h_out); break;
        case kT5: gu_tile_wmma<kT5>(sl, aq, lda, amax127, asum, pair_m, pair_slot, tk.off, tk.cnt, H, F, row0, sh, h_out); break;
        case kT6: gu_tile_wmma<kT6>(sl, aq, lda, amax127, asum, pair_m, pair_slot, tk.off, tk.cnt, H, F, row0, sh, h_out); break;
        default: gu_tile_wmma<kPlain8>(sl, aq, lda, amax127, asum, pair_m, pair_slot, tk.off, tk.cnt, H, F, row0, sh, h_out); break;
    }
}

__global__ void __launch_bounds__(kThreads)
k_fitq_moe_pf_dn_prep(const FitqMoESlot* __restrict__ slots, const int32_t* __restrict__ ids,
                      uint32_t F, float* h, int8_t* __restrict__ qdn, float* __restrict__ amax_dn,
                      int32_t* __restrict__ sum_dn, uint32_t A) {
    __shared__ float lds[kMaxRotIn];
    __shared__ float fred[kWaves];
    __shared__ int32_t ired[kWaves];
    const uint32_t a = blockIdx.x;
    if (a >= A) return;
    const int32_t e = __builtin_amdgcn_readfirstlane(ids[a]);
    if (e < 0) return;
    const FitqMoESlot sl = slots[e];
    if (sl.gu_data == nullptr || sl.dn_data == nullptr) return;
    float* row = h + uint64_t(a) * F;
    rotate_quant_row(row, F, sl.dn_in_signs, sl.dn_rot_in, row, qdn + uint64_t(a) * F, amax_dn + a,
                     sum_dn + a, lds, fred, ired);
}

template <int C>
__device__ __forceinline__ void dn_tile_wmma(const FitqMoESlot& sl, const int8_t* __restrict__ qdn,
                                             const float* __restrict__ amax_dn,
                                             const int32_t* __restrict__ sum_dn,
                                             const uint32_t* __restrict__ pair_slot, uint32_t off,
                                             uint32_t cnt, uint32_t H, uint32_t F, uint32_t row0,
                                             GemmLds& sh, float* __restrict__ ydn) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm = wave >> 2;  // 0..1 (32 M-rows each)
    const uint32_t wn = wave & 3u;  // 0..3 (32 N-rows each)
    const uint32_t lr = lane & 15u;
    const uint32_t nt = F >> 4;

    wmma::int32x8 acc[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) acc[mi][ni] = wmma::int32x8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const uint32_t a_row = tid >> 2; // 0..63
    const uint32_t a_ch = tid & 3u;  // 0..3
    const bool a_active = (cnt > 32u) || (a_row < 32u);
    const bool a_valid = a_active && (a_row < cnt);
    const uint64_t a_row_off = a_valid ? uint64_t(pair_slot[off + a_row]) * F : 0ull;

    auto run_dn_mma = [&](uint32_t buf, uint32_t kcnt) {
        if (wm * 32u < cnt) {
#pragma unroll
            for (uint32_t ksub = 0; ksub < 2u; ++ksub) {
                if (ksub < kcnt) {
                    wmma::iu8_frag fa0, fa1, fb0, fb1;
                    wmma::load_iu8_frag_swiz(fa0, sh.k.s_a[buf], wm * 32u + 0u + lr, ksub, lane);
                    wmma::load_iu8_frag_swiz(fb0, sh.k.s_w[buf], wn * 32u + 0u + lr, ksub, lane);
                    wmma::load_iu8_frag_swiz(fb1, sh.k.s_w[buf], wn * 32u + 16u + lr, ksub, lane);
                    acc[0][0] = wmma::mma_iu8<true, false, false>(fa0, fb0, acc[0][0]);
                    acc[0][1] = wmma::mma_iu8<true, false, false>(fa0, fb1, acc[0][1]);
                    if (wm * 32u + 16u < cnt) {
                        wmma::load_iu8_frag_swiz(fa1, sh.k.s_a[buf], wm * 32u + 16u + lr, ksub,
                                                 lane);
                        acc[1][0] = wmma::mma_iu8<true, false, false>(fa1, fb0, acc[1][0]);
                        acc[1][1] = wmma::mma_iu8<true, false, false>(fa1, fb1, acc[1][1]);
                    }
                }
            }
        }
    };

    // Prologue: tj = 0 -> buf = 0
    uint32_t kcnt_cur = (1u < nt) ? 2u : 1u;
    {
        const uint2 apf = prefetch_a_chunk(qdn, a_row_off, 0u, kcnt_cur, a_ch, a_valid);
        WPrefetchFitq<C> wpf;
        prefetch_w_k2<C>(sl.dn_data, F, row0, kBnGemm, 0u, kcnt_cur, wpf);
        commit_w_k2<C>(wpf, kBnGemm, kcnt_cur, sh.k.s_w[0]);
        if (a_active) commit_a_chunk(sh.k.s_a[0], a_row, a_ch, apf);
    }
    __syncthreads();

    uint32_t buf = 0u;
    for (uint32_t tj = 2u; tj < nt; tj += 2u) {
        const uint32_t kcnt_nxt = (tj + 1u < nt) ? 2u : 1u;
        const uint2 apf = prefetch_a_chunk(qdn, a_row_off, tj, kcnt_nxt, a_ch, a_valid);
        WPrefetchFitq<C> wpf;
        prefetch_w_k2<C>(sl.dn_data, F, row0, kBnGemm, tj, kcnt_nxt, wpf);
        fitq_sched_barrier();

        run_dn_mma(buf, 2u);

        const uint32_t nxt = buf ^ 1u;
        commit_w_k2<C>(wpf, kBnGemm, kcnt_nxt, sh.k.s_w[nxt]);
        if (a_active) commit_a_chunk(sh.k.s_a[nxt], a_row, a_ch, apf);
        __syncthreads();
        buf = nxt;
        kcnt_cur = kcnt_nxt;
    }

    run_dn_mma(buf, kcnt_cur);

    const int32_t c256 = CodeT<C>::kC256;
    const float u = C == kPlain8 ? 1.0f : sl.dn_unit;
    const uint32_t col = wmma::acc_col(lane);
    const uint32_t rot = uint32_t(sl.dn_rot_out);

    if (rot <= 1u) {
        if (wm * 32u < cnt) {
            for (uint32_t ni = 0; ni < 2u; ++ni) {
                const uint32_t rr = wn * 32u + ni * 16u + col;
                const float sr = f16_to_f32(sl.dn_s_row[row0 + rr]);
                for (uint32_t mi = 0; mi < 2u; ++mi) {
#pragma nounroll
                    for (uint32_t l = 0; l < 8u; ++l) {
                        const uint32_t tm = wm * 32u + mi * 16u + wmma::acc_row(lane, l);
                        if (tm < cnt) {
                            const uint32_t sl_idx = pair_slot[off + tm];
                            ydn[uint64_t(sl_idx) * H + row0 + rr] =
                                epilogue(acc[mi][ni][l], sum_dn[sl_idx], c256, amax_dn[sl_idx], u,
                                         sr);
                        }
                    }
                }
            }
        }
    } else {
        // Wait for all waves to finish reading sh.k before aliasing sh.ly!
        __syncthreads();
        const float inv = inv_sqrt_pow2(rot);
        for (uint32_t wm_pass = 0; wm_pass < 2u; ++wm_pass) {
            const uint32_t m_base = wm_pass * 32u;
            if (m_base >= cnt) break;
            const uint32_t pass_m = (cnt - m_base < 32u) ? (cnt - m_base) : 32u;
            if (wm == wm_pass) {
                for (uint32_t ni = 0; ni < 2u; ++ni) {
                    const uint32_t rr = wn * 32u + ni * 16u + col;
                    const float sr = f16_to_f32(sl.dn_s_row[row0 + rr]);
                    for (uint32_t mi = 0; mi < 2u; ++mi) {
#pragma nounroll
                        for (uint32_t l = 0; l < 8u; ++l) {
                            const uint32_t lm = mi * 16u + wmma::acc_row(lane, l);
                            if (lm < pass_m) {
                                const uint32_t sl_idx = pair_slot[off + m_base + lm];
                                sh.ly[lm * kBnGemm + rr] =
                                    epilogue(acc[mi][ni][l], sum_dn[sl_idx], c256, amax_dn[sl_idx], u, sr);
                            }
                        }
                    }
                }
            }
            __syncthreads();
            for (uint32_t lm = wave; lm < pass_m; lm += kWaves) {
                const float* p = sh.ly + (lm << 7);
                float v0 = p[lane + 0u], v1 = p[lane + 32u], v2 = p[lane + 64u], v3 = p[lane + 96u];
                wave_had_128(v0, v1, v2, v3, lane, rot);
                const uint32_t sl_idx = pair_slot[off + m_base + lm];
                float* dst = ydn + uint64_t(sl_idx) * H + row0;
                v0 *= inv; dst[lane + 0u]  = sign_of(sl.dn_out_signs, row0 + lane + 0u)  ? -v0 : v0;
                v1 *= inv; dst[lane + 32u] = sign_of(sl.dn_out_signs, row0 + lane + 32u) ? -v1 : v1;
                v2 *= inv; dst[lane + 64u] = sign_of(sl.dn_out_signs, row0 + lane + 64u) ? -v2 : v2;
                v3 *= inv; dst[lane + 96u] = sign_of(sl.dn_out_signs, row0 + lane + 96u) ? -v3 : v3;
            }
            if (wm_pass == 0u && cnt > 32u) __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(kThreads, 2)
k_fitq_moe_pf_down(const FitqMoESlot* __restrict__ slots, const MoeTask* __restrict__ tasks,
                   const uint32_t* __restrict__ n_tasks, const uint32_t* __restrict__ pair_slot,
                   const int8_t* __restrict__ qdn, const float* __restrict__ amax_dn,
                   const int32_t* __restrict__ sum_dn, uint32_t H, uint32_t F,
                   float* __restrict__ ydn) {
    __shared__ GemmLds sh;
    const uint32_t row0 = blockIdx.x * kBnGemm;
    if (row0 >= H) return;
    if (blockIdx.y >= n_tasks[1]) return;
    const MoeTask tk = tasks[blockIdx.y];
    const FitqMoESlot sl = slots[tk.e];
    const uint32_t code = uint32_t(__builtin_amdgcn_readfirstlane(int(sl.dn_code)));
    switch (code) {
        case kT2: dn_tile_wmma<kT2>(sl, qdn, amax_dn, sum_dn, pair_slot, tk.off, tk.cnt, H, F, row0, sh, ydn); break;
        case kT2p5: dn_tile_wmma<kT2p5>(sl, qdn, amax_dn, sum_dn, pair_slot, tk.off, tk.cnt, H, F, row0, sh, ydn); break;
        case kT3: dn_tile_wmma<kT3>(sl, qdn, amax_dn, sum_dn, pair_slot, tk.off, tk.cnt, H, F, row0, sh, ydn); break;
        case kT3p5: dn_tile_wmma<kT3p5>(sl, qdn, amax_dn, sum_dn, pair_slot, tk.off, tk.cnt, H, F, row0, sh, ydn); break;
        case kT4: dn_tile_wmma<kT4>(sl, qdn, amax_dn, sum_dn, pair_slot, tk.off, tk.cnt, H, F, row0, sh, ydn); break;
        case kT5: dn_tile_wmma<kT5>(sl, qdn, amax_dn, sum_dn, pair_slot, tk.off, tk.cnt, H, F, row0, sh, ydn); break;
        case kT6: dn_tile_wmma<kT6>(sl, qdn, amax_dn, sum_dn, pair_slot, tk.off, tk.cnt, H, F, row0, sh, ydn); break;
        default: dn_tile_wmma<kPlain8>(sl, qdn, amax_dn, sum_dn, pair_slot, tk.off, tk.cnt, H, F, row0, sh, ydn); break;
    }
}

__global__ void __launch_bounds__(kThreads)
k_fitq_moe_pf_reduce(const FitqMoESlot* __restrict__ slots, const int32_t* __restrict__ ids,
                     const float* __restrict__ weights, const float* __restrict__ ydn,
                     uint32_t topk, uint32_t H, float* __restrict__ y) {
    if (uint64_t(blockIdx.x) * kThreads >= H) return;
    const uint32_t m = blockIdx.y;
    const uint32_t j = blockIdx.x * kThreads + threadIdx.x;
    uint32_t order[kMaxTopk];
    for (uint32_t k = 0; k < topk; ++k) {
        const int32_t id = ids[m * topk + k];
        uint32_t p = k;
        while (p > 0 && ids[m * topk + order[p - 1]] > id) {
            order[p] = order[p - 1];
            --p;
        }
        order[p] = k;
    }
    float acc = 0.0f;
    for (uint32_t k = 0; k < topk; ++k) {
        const uint32_t a = m * topk + order[k];
        const int32_t id = ids[a];
        if (id < 0 || slots[id].dn_data == nullptr) continue;
        acc = __fadd_rn(acc, __fmul_rn(weights[a], ydn[uint64_t(a) * H + j]));
    }
    y[uint64_t(m) * H + j] = acc;
}

} // namespace

void fitq_gemm(rt::Device& d, rt::StreamHandle s, const FitqMat& w, const FitqAct& a, float* y,
               uint32_t M, uint32_t N, uint32_t K) {
    if (M <= 16u) {
        fitq_gemv(d, s, w, a, y, M, N, K);
        return;
    }
    if (N == 0 || K == 0) throw std::runtime_error("fitq_gemm: zero dims");
    if (N % 16 || K % 16) throw std::runtime_error("fitq_gemm: N and K must be multiples of 16");
    if (w.code > kPlain8) throw std::runtime_error("fitq_gemm: bad code " + std::to_string(int(w.code)));
    if (!w.data || !w.s_row || !a.q || !a.amax127 || !a.sum || !y) {
        throw std::runtime_error("fitq_gemm: null pointer");
    }
    if (a.ld < K || a.ld % 4) throw std::runtime_error("fitq_gemm: activation ld must be >= K and a multiple of 4");
    check_rot(w.rot_out, N, kMaxRotOut, "fitq_gemm: rot_out");
    if (w.rot_out > 1 && !w.out_signs) throw std::runtime_error("fitq_gemm: rot_out > 1 needs out_signs");
    if (w.code == kPlain8 && (reinterpret_cast<uintptr_t>(w.data) & 7u)) {
        throw std::runtime_error("fitq_gemm: plain8 data must be 8-byte aligned");
    }
    const uint32_t gn = (N + kBnGemm - 1u) / kBnGemm;
    const uint32_t gm = (M + kBmGemm - 1u) / kBmGemm;
    const dim3 grid(::ember::dev::rdna4_wave_pad_x(gn, gm, kThreads), gm);
    const hipStream_t st = hs(s);
    switch (w.code) {
        case kT2: EMBER_FITQ_LAUNCH(k_fitq_gemm<kT2>, grid, dim3(kThreads), 0, st, w.data, w.s_row, w.out_signs, w.unit, w.rot_out, a.q, a.ld, a.amax127, a.sum, y, M, N, K); break;
        case kT2p5: EMBER_FITQ_LAUNCH(k_fitq_gemm<kT2p5>, grid, dim3(kThreads), 0, st, w.data, w.s_row, w.out_signs, w.unit, w.rot_out, a.q, a.ld, a.amax127, a.sum, y, M, N, K); break;
        case kT3: EMBER_FITQ_LAUNCH(k_fitq_gemm<kT3>, grid, dim3(kThreads), 0, st, w.data, w.s_row, w.out_signs, w.unit, w.rot_out, a.q, a.ld, a.amax127, a.sum, y, M, N, K); break;
        case kT3p5: EMBER_FITQ_LAUNCH(k_fitq_gemm<kT3p5>, grid, dim3(kThreads), 0, st, w.data, w.s_row, w.out_signs, w.unit, w.rot_out, a.q, a.ld, a.amax127, a.sum, y, M, N, K); break;
        case kT4: EMBER_FITQ_LAUNCH(k_fitq_gemm<kT4>, grid, dim3(kThreads), 0, st, w.data, w.s_row, w.out_signs, w.unit, w.rot_out, a.q, a.ld, a.amax127, a.sum, y, M, N, K); break;
        case kT5: EMBER_FITQ_LAUNCH(k_fitq_gemm<kT5>, grid, dim3(kThreads), 0, st, w.data, w.s_row, w.out_signs, w.unit, w.rot_out, a.q, a.ld, a.amax127, a.sum, y, M, N, K); break;
        case kT6: EMBER_FITQ_LAUNCH(k_fitq_gemm<kT6>, grid, dim3(kThreads), 0, st, w.data, w.s_row, w.out_signs, w.unit, w.rot_out, a.q, a.ld, a.amax127, a.sum, y, M, N, K); break;
        default: EMBER_FITQ_LAUNCH(k_fitq_gemm<kPlain8>, grid, dim3(kThreads), 0, st, w.data, w.s_row, w.out_signs, w.unit, w.rot_out, a.q, a.ld, a.amax127, a.sum, y, M, N, K); break;
    }
}

uint64_t fitq_moe_prefill_scratch_bytes(uint32_t M, uint32_t topk, uint32_t H, uint32_t F, uint32_t E) {
    const uint32_t A = M * topk;
    const uint32_t max_tasks_gu = E + A / kBmGu + 1u;
    const uint32_t max_tasks_dn = E + A / kBmGemm + 1u;
    return al256(uint64_t(A) * F * 4u) + al256(uint64_t(A) * F) + al256(uint64_t(A) * 4u) +
           al256(uint64_t(A) * 4u) + al256(uint64_t(A) * H * 4u) +
           3u * al256(uint64_t(E) * 4u) + 2u * al256(uint64_t(A) * 4u) +
           al256(uint64_t(max_tasks_gu) * sizeof(MoeTask)) +
           al256(uint64_t(max_tasks_dn) * sizeof(MoeTask)) + 256ull;
}

void fitq_moe_prefill(rt::Device& d, rt::StreamHandle s, const FitqMoESlot* slots, const FitqAct& a_gu,
                      const int32_t* ids, const float* weights, uint32_t M, uint32_t topk, uint32_t H, uint32_t F,
                      uint32_t E, void* scratch, float* y) {
    if (M <= 16u) {
        fitq_moe_decode(d, s, slots, a_gu, ids, weights, M, topk, H, F, scratch, y);
        return;
    }
    if (topk == 0 || topk > kMaxTopk) throw std::runtime_error("fitq_moe_prefill: bad topk");
    if (H == 0 || F == 0 || E == 0) throw std::runtime_error("fitq_moe_prefill: zero dims");
    if (H % 128 || F % 128) throw std::runtime_error("fitq_moe_prefill: H and F must be multiples of 128");
    if (F > kMaxRotIn) throw std::runtime_error("fitq_moe_prefill: F > 4096");
    if (a_gu.ld < H || a_gu.ld % 4) throw std::runtime_error("fitq_moe_prefill: activation ld");
    if (!slots || !ids || !weights || !scratch || !y) {
        throw std::runtime_error("fitq_moe_prefill: null pointer");
    }
    const uint32_t A = M * topk;
    const uint32_t max_tasks_gu = E + A / kBmGu + 1u;
    const uint32_t max_tasks_dn = E + A / kBmGemm + 1u;
    const MoePfScratch sc = carve_pf(scratch, A, F, H, E);
    const hipStream_t st = hs(s);
    EMBER_FITQ_LAUNCH(k_fitq_moe_pf_build, dim3(1), dim3(kThreads), 0, st, slots, ids, A, topk, E,
                      sc.counts, sc.offsets, sc.write_idx, sc.pair_m, sc.pair_slot, sc.tasks_gu,
                      sc.tasks_dn, sc.n_tasks);
    const uint32_t gu_gx = ::ember::dev::rdna4_wave_pad_x(F / kBnGu, max_tasks_gu, kGuThreads);
    EMBER_FITQ_LAUNCH(k_fitq_moe_pf_gate_up, dim3(gu_gx, max_tasks_gu), dim3(kGuThreads), 0, st,
                      slots, sc.tasks_gu, sc.n_tasks, sc.pair_m, sc.pair_slot, a_gu.q, a_gu.ld,
                      a_gu.amax127, a_gu.sum, H, F, sc.h);
    const uint32_t prep_gx = ::ember::dev::rdna4_wave_pad_x(A, 1u, kThreads);
    EMBER_FITQ_LAUNCH(k_fitq_moe_pf_dn_prep, dim3(prep_gx), dim3(kThreads), 0, st, slots, ids, F,
                      sc.h, sc.qdn, sc.amax_dn, sc.sum_dn, A);
    const uint32_t dn_gx = ::ember::dev::rdna4_wave_pad_x(H / kBnGemm, max_tasks_dn, kThreads);
    EMBER_FITQ_LAUNCH(k_fitq_moe_pf_down, dim3(dn_gx, max_tasks_dn), dim3(kThreads), 0, st,
                      slots, sc.tasks_dn, sc.n_tasks, sc.pair_slot, sc.qdn, sc.amax_dn, sc.sum_dn,
                      H, F, sc.ydn);
    const uint32_t red_gx =
        ::ember::dev::rdna4_wave_pad_x((H + kThreads - 1u) / kThreads, M, kThreads);
    EMBER_FITQ_LAUNCH(k_fitq_moe_pf_reduce, dim3(red_gx, M),
                      dim3(kThreads), 0, st, slots, ids, weights, sc.ydn, topk, H, y);
}

} // namespace ember::kern
