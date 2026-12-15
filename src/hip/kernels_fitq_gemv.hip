// ember — FITQ decode GEMV, M = 1..16, all seven trellis codes + plain8, fused or decoupled R_out^-1.
// See include/ember/kernels_fitq.h and src/hip/fitq_core.h.
#include "fitq_core.h"
#include "hip_common.h"
#include "wmma_traits.h"

namespace ember::kern {

namespace {

using namespace ::ember::fitqdev;
namespace wmma = ::ember::dev::wmma;

// grid.x = N / RB row blocks, RB = max(16, rot_out).
template <int C, int MAXM>
__global__ void __launch_bounds__(kThreads)
k_fitq_gemv(const void* __restrict__ data, const uint16_t* __restrict__ s_row, const uint32_t* __restrict__ out_signs,
            float unit, uint32_t rot_out, const int8_t* __restrict__ aq, uint32_t lda,
            const float* __restrict__ amax127, const int32_t* __restrict__ asum, float* __restrict__ y, uint32_t M,
            uint32_t N, uint32_t K, uint32_t RB) {
    __shared__ int32_t lpart[kMaxRotOut * MAXM];
    __shared__ float ly[kMaxRotOut * MAXM];
    const uint32_t row0 = blockIdx.x * RB;
    if (row0 >= N) return;
    rows_block<C, MAXM>(data, s_row, out_signs, unit, rot_out, aq, lda, amax127, asum, M, K, row0, RB, lpart, ly);
    const uint32_t rb_mask = RB - 1u;
    const uint32_t rb_shift = uint32_t(__ffs(int(RB)) - 1);
    for (uint32_t idx = threadIdx.x; idx < RB * M; idx += kThreads) {
        const uint32_t m = idx >> rb_shift, rr = idx & rb_mask;
        y[uint64_t(m) * N + row0 + rr] = ly[idx];
    }
}

// Fast WMMA small-batch GEMV for trellis codes (M in 4..16, RB = 16, rot_out <= 16):
// 8 waves split K across one 16-row tile-row, zero LDS and zero barriers in the K-loop!
// 1-stage load/decode pipelining + dev_tile_decode_raw<C> -> v_wmma_i32_16x16x16_iu8.
template <int C>
__global__ void __launch_bounds__(kThreads)
k_fitq_gemv_wmma(const void* __restrict__ data, const uint16_t* __restrict__ s_row,
                 const uint32_t* __restrict__ out_signs, float unit, uint32_t rot_out,
                 const int8_t* __restrict__ aq, uint32_t lda, const float* __restrict__ amax127,
                 const int32_t* __restrict__ asum, float* __restrict__ y, uint32_t M, uint32_t N,
                 uint32_t K) {
    __shared__ int32_t lpart[kWaves * 16u * 16u]; // 8 KiB
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t ti = blockIdx.x;
    const uint32_t row0 = ti * 16u;
    if (row0 >= N) return;
    const uint32_t nt = K >> 4;
    const uint32_t tm = lane & 15u;

    wmma::int32x8 acc = wmma::int32x8{0, 0, 0, 0, 0, 0, 0, 0};

    constexpr uint32_t W = uint32_t(CodeT<C>::kW);
    const uint32_t* base = static_cast<const uint32_t*>(data) + uint64_t(ti) * nt * W;

    auto load_fa = [&](uint32_t tj) -> wmma::iu8_frag {
        wmma::iu8_frag fa;
        if (tm < M) {
            const int32_t* ap = reinterpret_cast<const int32_t*>(aq + uint64_t(tm) * lda + tj * 16u);
#if defined(__GFX12__)
            const uint32_t off = (lane >> 4) * 2u;
            fa[0] = ap[off + 0u];
            fa[1] = ap[off + 1u];
#else
            fa[0] = ap[0];
            fa[1] = ap[1];
            fa[2] = ap[2];
            fa[3] = ap[3];
#endif
        } else {
#if defined(__GFX12__)
            fa = wmma::iu8_frag{0, 0};
#else
            fa = wmma::iu8_frag{0, 0, 0, 0};
#endif
        }
        return fa;
    };

    if (wave < nt) {
        uint32_t tj = wave;
        TileRaw<C> cur_raw = dev_tile_load_raw<C>(base + uint64_t(tj) * W, lane);
        wmma::iu8_frag cur_fa = load_fa(tj);
        for (; tj + kWaves < nt; tj += kWaves) {
            const uint32_t nxt_tj = tj + kWaves;
            const TileRaw<C> nxt_raw = dev_tile_load_raw<C>(base + uint64_t(nxt_tj) * W, lane);
            const wmma::iu8_frag nxt_fa = load_fa(nxt_tj);
#ifdef __HIP_DEVICE_COMPILE__
            __builtin_amdgcn_sched_barrier(0);
#endif
            uint32_t q0, q1;
            dev_tile_decode_raw<C>(cur_raw, lane, q0, q1);
            wmma::iu8_frag fb;
#if defined(__GFX12__)
            const int src = int((lane & 15u) * 2u + (lane >> 4));
            fb[0] = __shfl(int(q0), src, 32);
            fb[1] = __shfl(int(q1), src, 32);
#else
            const int src0 = int((lane & 15u) * 2u);
            fb[0] = __shfl(int(q0), src0, 32);
            fb[1] = __shfl(int(q1), src0, 32);
            fb[2] = __shfl(int(q0), src0 + 1, 32);
            fb[3] = __shfl(int(q1), src0 + 1, 32);
#endif
            acc = wmma::mma_iu8<true, false, false>(cur_fa, fb, acc);
            cur_raw = nxt_raw;
            cur_fa = nxt_fa;
        }
        {
            uint32_t q0, q1;
            dev_tile_decode_raw<C>(cur_raw, lane, q0, q1);
            wmma::iu8_frag fb;
#if defined(__GFX12__)
            const int src = int((lane & 15u) * 2u + (lane >> 4));
            fb[0] = __shfl(int(q0), src, 32);
            fb[1] = __shfl(int(q1), src, 32);
#else
            const int src0 = int((lane & 15u) * 2u);
            fb[0] = __shfl(int(q0), src0, 32);
            fb[1] = __shfl(int(q1), src0, 32);
            fb[2] = __shfl(int(q0), src0 + 1, 32);
            fb[3] = __shfl(int(q1), src0 + 1, 32);
#endif
            acc = wmma::mma_iu8<true, false, false>(cur_fa, fb, acc);
        }
    }

    const uint32_t r = wmma::acc_col(lane);
#pragma unroll
    for (uint32_t l = 0; l < 8u; ++l) {
        const uint32_t m = wmma::acc_row(lane, l);
        if (m < M) lpart[(wave * 16u + m) * 16u + r] = acc[l];
    }
    __syncthreads();

    const int32_t c256 = CodeT<C>::kC256;
    const uint32_t m = tid >> 4;
    const uint32_t rr = tid & 15u;
    float v = 0.0f;
    if (m < M) {
        int32_t s = 0;
#pragma unroll
        for (uint32_t k = 0; k < kWaves; ++k) s += lpart[(k * 16u + m) * 16u + rr];
        v = epilogue(s, asum[m], c256, amax127[m], unit, f16_to_f32(s_row[row0 + rr]));
    }
    if (rot_out > 1u) {
        auto shfl_bf = [&](uint32_t step) {
            const float peer = __shfl_xor(v, int(step), 32);
            v = (rr & step) ? (peer - v) : (v + peer);
        };
        if (rot_out >= 2u) shfl_bf(1u);
        if (rot_out >= 4u) shfl_bf(2u);
        if (rot_out >= 8u) shfl_bf(4u);
        if (rot_out >= 16u) shfl_bf(8u);
        v *= inv_sqrt_pow2(rot_out);
        if (m < M && sign_of(out_signs, row0 + rr)) v = -v;
    }
    if (m < M) y[uint64_t(m) * N + row0 + rr] = v;
}

template <int C, int MAXM>
void launch(const FitqMat& w, const FitqAct& a, float* y, uint32_t M, uint32_t N, uint32_t K, uint32_t RB,
            uint32_t rot_out, hipStream_t st) {
    const uint32_t gx = ::ember::dev::rdna4_wave_pad_x(N / RB, 1u, kThreads);
    EMBER_FITQ_LAUNCH((k_fitq_gemv<C, MAXM>), dim3(gx), dim3(kThreads), 0, st, w.data, w.s_row, w.out_signs,
                      w.unit, rot_out, a.q, a.ld, a.amax127, a.sum, y, M, N, K, RB);
}

template <int C>
void launch_m(const FitqMat& w, const FitqAct& a, float* y, uint32_t M, uint32_t N, uint32_t K, uint32_t RB,
              uint32_t rot_out, hipStream_t st) {
    if constexpr (C != kPlain8) {
        if (RB == 16u && rot_out <= 16u && M >= 4u) {
            const uint32_t gx = ::ember::dev::rdna4_wave_pad_x(N / 16u, 1u, kThreads);
            EMBER_FITQ_LAUNCH((k_fitq_gemv_wmma<C>), dim3(gx), dim3(kThreads), 0, st, w.data, w.s_row,
                              w.out_signs, w.unit, rot_out, a.q, a.ld, a.amax127, a.sum, y, M, N, K);
            return;
        }
    }
    if (M <= 1) launch<C, 1>(w, a, y, M, N, K, RB, rot_out, st);
    else if (M <= 4) launch<C, 4>(w, a, y, M, N, K, RB, rot_out, st);
    else if (M <= 8) launch<C, 8>(w, a, y, M, N, K, RB, rot_out, st);
    else launch<C, 16>(w, a, y, M, N, K, RB, rot_out, st);
}

} // namespace

void fitq_gemv(rt::Device& d, rt::StreamHandle s, const FitqMat& w, const FitqAct& a, float* y, uint32_t M,
               uint32_t N, uint32_t K) {
    if (M == 0 || N == 0 || K == 0) throw std::runtime_error("fitq_gemv: zero dims");
    if (M > 16) throw std::runtime_error("fitq_gemv: M > 16 (prefill GEMM is a separate kernel)");
    if (N % 16 || K % 16) throw std::runtime_error("fitq_gemv: N and K must be multiples of 16");
    if (w.code > kPlain8) throw std::runtime_error("fitq_gemv: bad code " + std::to_string(int(w.code)));
    if (!w.data || !w.s_row || !a.q || !a.amax127 || !a.sum) throw std::runtime_error("fitq_gemv: null pointer");
    if (a.ld < K || a.ld % 4) throw std::runtime_error("fitq_gemv: activation ld must be >= K and a multiple of 4");
    check_rot(w.rot_out, N, kMaxRotOut, "fitq_gemv: rot_out");
    if (w.rot_out > 1 && !w.out_signs) throw std::runtime_error("fitq_gemv: rot_out > 1 needs out_signs");
    if (w.code == kPlain8 && (reinterpret_cast<uintptr_t>(w.data) & 7u)) {
        throw std::runtime_error("fitq_gemv: plain8 data must be 8-byte aligned");
    }
    // When rot_out > 16 causes low CU occupancy (N / rot_out < 192 WGs), decouple into
    // high-occupancy RB=16 (KS=8) GEMV + in-place fitq_had_out (bit-identical, 2-3x faster!).
    const bool decouple_rot = (w.rot_out > 16u && (N / w.rot_out) < 192u);
    const uint32_t eff_rot = decouple_rot ? 1u : w.rot_out;
    const uint32_t RB = eff_rot > 16u ? eff_rot : 16u;
    const hipStream_t st = hs(s);
    switch (w.code) {
        case kT2: launch_m<kT2>(w, a, y, M, N, K, RB, eff_rot, st); break;
        case kT2p5: launch_m<kT2p5>(w, a, y, M, N, K, RB, eff_rot, st); break;
        case kT3: launch_m<kT3>(w, a, y, M, N, K, RB, eff_rot, st); break;
        case kT3p5: launch_m<kT3p5>(w, a, y, M, N, K, RB, eff_rot, st); break;
        case kT4: launch_m<kT4>(w, a, y, M, N, K, RB, eff_rot, st); break;
        case kT5: launch_m<kT5>(w, a, y, M, N, K, RB, eff_rot, st); break;
        case kT6: launch_m<kT6>(w, a, y, M, N, K, RB, eff_rot, st); break;
        default: launch_m<kPlain8>(w, a, y, M, N, K, RB, eff_rot, st); break;
    }
    if (decouple_rot) {
        fitq_had_out(d, s, y, M, N, w.out_signs, w.rot_out);
    }
}

} // namespace ember::kern
