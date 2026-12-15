// ember — FITQ heterogeneous routed-expert decode (M = 1..16 tokens, topk <= 16).
//
// High-occupancy zero-dead-WG pipeline for assignments a = m * topk + k (expert e = ids[a]):
//   1. k_fitq_moe_gu_raw        grid (2*F/16, A): 16-row tile-rows of gate and up with KS=8
//                               K-splitting + dev_tile_decode_pair -> gu_raw[A][2F] (L2-resident).
//   2. k_fitq_moe_gu_act_prep   grid (A): fused wave_had_128 R_out^-1 + silu(gate)*up +
//                               per-expert R_in(dn_in_signs, dn_rot_in) + A8 quantize in LDS.
//   3. k_fitq_moe_dn_raw        grid (H/16, A): 16-row tile-rows of down with KS=8 K-splitting
//                               + dev_tile_decode_pair -> ydn[A][H] (L2-resident).
//   4. k_fitq_moe_dn_unrot_red  grid (H/128, M), 1 wave32/WG: fused per-expert wave_had_128
//                               R_out^-1 + deterministic ascending-expert-id weighted sum.
#include "fitq_core.h"
#include "hip_common.h"
#include "wmma_traits.h"

#include <algorithm>

namespace ember::kern {

namespace {

using namespace ::ember::fitqdev;
namespace wmma = ::ember::dev::wmma;

constexpr uint32_t kMaxTopk = 16;

struct alignas(8) FitqMoeGroup {
    int32_t  expert;
    uint16_t off;
    uint16_t cnt;
};

struct Scratch {
    int8_t*       qdn;      // [A][F]
    float*        amax_dn;  // [A]
    int32_t*      sum_dn;   // [A]
    float*        buf;      // [A][max(2*F, H)] — gu_raw during gate_up, ydn during down/reduce
    FitqMoeGroup* groups;   // [A]
    uint32_t*     act_a;    // [A]
    uint32_t*     act_m;    // [A]
    uint32_t*     counts;   // [2]: [0] = n_groups, [1] = n_active
};

inline uint64_t al256(uint64_t v) { return (v + 255u) & ~uint64_t(255); }

Scratch carve(void* base, uint32_t A, uint32_t F, uint32_t H) {
    uint8_t* p = static_cast<uint8_t*>(base);
    Scratch s{};
    s.qdn = reinterpret_cast<int8_t*>(p);
    p += al256(uint64_t(A) * F);
    s.amax_dn = reinterpret_cast<float*>(p);
    p += al256(uint64_t(A) * 4);
    s.sum_dn = reinterpret_cast<int32_t*>(p);
    p += al256(uint64_t(A) * 4);
    s.buf = reinterpret_cast<float*>(p);
    const uint64_t max_buf = std::max<uint64_t>(uint64_t(H), 2ull * uint64_t(F));
    p += al256(uint64_t(A) * max_buf * 4);
    s.groups = reinterpret_cast<FitqMoeGroup*>(p);
    p += al256(uint64_t(A) * sizeof(FitqMoeGroup));
    s.act_a = reinterpret_cast<uint32_t*>(p);
    p += al256(uint64_t(A) * 4);
    s.act_m = reinterpret_cast<uint32_t*>(p);
    p += al256(uint64_t(A) * 4);
    s.counts = reinterpret_cast<uint32_t*>(p);
    return s;
}

template <int C>
__device__ __forceinline__ void raw_rows16(const void* data, const uint16_t* s_row, float unit,
                                           const int8_t* aq, const float* amax, const int32_t* asum,
                                           uint32_t K, uint32_t row0, float* dst, int32_t* lpart, float* ly) {
    rows_block<C, 1>(data, s_row, nullptr, unit, 1u, aq, K, amax, asum, 1u, K, row0, 16u, lpart, ly);
    if (threadIdx.x < 16u) dst[row0 + threadIdx.x] = ly[threadIdx.x];
}

template <int C>
__device__ __forceinline__ void raw_rows16_grouped(
    const void* __restrict__ data, const uint16_t* __restrict__ s_row, float unit,
    const int8_t* __restrict__ aq, uint32_t lda, const float* __restrict__ amax127,
    const int32_t* __restrict__ asum, const uint32_t* __restrict__ act_idx,
    const uint32_t* __restrict__ out_a, uint32_t cnt, uint32_t K, uint32_t row0,
    uint32_t out_stride, float* __restrict__ dst_base, int32_t* lpart) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    if constexpr (C == kPlain8) {
        const uint32_t r_sub = lane >> 4;
        const uint32_t c_lane = lane & 15u;
        const uint32_t k128 = K >> 7;
        const uint32_t k_rem = K & 127u;
        for (uint32_t rp = 0; rp < 16u; rp += 2u) {
            const uint32_t rr_cur = rp + r_sub;
            const uint8_t* rowp = static_cast<const uint8_t*>(data) + uint64_t(row0 + rr_cur) * K;
            int32_t pacc[16];
#pragma unroll
            for (uint32_t t = 0; t < 16u; ++t) pacc[t] = 0;
            for (uint32_t jc = wave; jc < k128; jc += kWaves) {
                const uint32_t c0 = jc * 128u + c_lane * 8u;
                const uint2 qv = *reinterpret_cast<const uint2*>(rowp + c0);
                for (uint32_t t = 0; t < cnt; ++t) {
                    const int* ap = reinterpret_cast<const int*>(aq + uint64_t(act_idx[t]) * lda + c0);
                    pacc[t] = sudot4_u8i8(qv.x, ap[0], pacc[t]);
                    pacc[t] = sudot4_u8i8(qv.y, ap[1], pacc[t]);
                }
            }
            if (k_rem && wave == 0u && c_lane * 8u < k_rem) {
                const uint32_t c0 = k128 * 128u + c_lane * 8u;
                const uint2 qv = *reinterpret_cast<const uint2*>(rowp + c0);
                for (uint32_t t = 0; t < cnt; ++t) {
                    const int* ap = reinterpret_cast<const int*>(aq + uint64_t(act_idx[t]) * lda + c0);
                    pacc[t] = sudot4_u8i8(qv.x, ap[0], pacc[t]);
                    pacc[t] = sudot4_u8i8(qv.y, ap[1], pacc[t]);
                }
            }
            for (uint32_t t = 0; t < cnt; ++t) {
                pacc[t] += __shfl_xor(pacc[t], 8, 32);
                pacc[t] += __shfl_xor(pacc[t], 4, 32);
                pacc[t] += __shfl_xor(pacc[t], 2, 32);
                pacc[t] += __shfl_xor(pacc[t], 1, 32);
            }
            if (c_lane == 0u) {
                for (uint32_t t = 0; t < cnt; ++t) {
                    lpart[(wave * 16u + t) * 16u + rr_cur] = pacc[t];
                }
            }
        }
    } else if (cnt >= 4u) {
        constexpr uint32_t W = uint32_t(CodeT<C>::kW);
        const uint32_t ti = row0 >> 4;
        const uint32_t nt = K >> 4;
        const uint32_t* base = static_cast<const uint32_t*>(data) + uint64_t(ti) * nt * W;
        const uint32_t tm = lane & 15u;
        const uint64_t a_row_off = (tm < cnt) ? uint64_t(act_idx[tm]) * lda : 0ull;
        wmma::int32x8 acc = wmma::int32x8{0, 0, 0, 0, 0, 0, 0, 0};

        auto load_fa = [&](uint32_t tj) -> wmma::iu8_frag {
            wmma::iu8_frag fa;
            if (tm < cnt) {
                const int32_t* ap = reinterpret_cast<const int32_t*>(aq + a_row_off + tj * 16u);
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
            const uint32_t t = wmma::acc_row(lane, l);
            if (t < cnt) lpart[(wave * 16u + t) * 16u + r] = acc[l];
        }
    } else {
        constexpr uint32_t W = uint32_t(CodeT<C>::kW);
        const uint32_t ti = row0 >> 4;
        const uint32_t nt = K >> 4;
        const uint32_t* base = static_cast<const uint32_t*>(data) + uint64_t(ti) * nt * W;
        const uint32_t r = lane >> 1;
        const uint32_t h = lane & 1u;
        const int8_t* ap0 = aq + uint64_t(act_idx[0]) * lda;
        const int8_t* ap1 = (cnt >= 2u) ? (aq + uint64_t(act_idx[1]) * lda) : ap0;
        const int8_t* ap2 = (cnt >= 3u) ? (aq + uint64_t(act_idx[2]) * lda) : ap0;
        int32_t acc0 = 0, acc1 = 0, acc2 = 0;
        if (wave < nt) {
            uint32_t tj = wave;
            TileRaw<C> cur_raw = dev_tile_load_raw<C>(base + uint64_t(tj) * W, lane);
            for (; tj + kWaves < nt; tj += kWaves) {
                const uint32_t nxt_tj = tj + kWaves;
                const TileRaw<C> nxt_raw = dev_tile_load_raw<C>(base + uint64_t(nxt_tj) * W, lane);
#ifdef __HIP_DEVICE_COMPILE__
                __builtin_amdgcn_sched_barrier(0);
#endif
                uint32_t q0, q1;
                dev_tile_decode_raw<C>(cur_raw, lane, q0, q1);
                const uint32_t c0 = 16u * tj + 8u * h;
                const int* p0 = reinterpret_cast<const int*>(ap0 + c0);
                acc0 = sudot4_u8i8(q0, p0[0], acc0);
                acc0 = sudot4_u8i8(q1, p0[1], acc0);
                if (cnt >= 2u) {
                    const int* p1 = reinterpret_cast<const int*>(ap1 + c0);
                    acc1 = sudot4_u8i8(q0, p1[0], acc1);
                    acc1 = sudot4_u8i8(q1, p1[1], acc1);
                }
                if (cnt >= 3u) {
                    const int* p2 = reinterpret_cast<const int*>(ap2 + c0);
                    acc2 = sudot4_u8i8(q0, p2[0], acc2);
                    acc2 = sudot4_u8i8(q1, p2[1], acc2);
                }
                cur_raw = nxt_raw;
            }
            {
                uint32_t q0, q1;
                dev_tile_decode_raw<C>(cur_raw, lane, q0, q1);
                const uint32_t c0 = 16u * tj + 8u * h;
                const int* p0 = reinterpret_cast<const int*>(ap0 + c0);
                acc0 = sudot4_u8i8(q0, p0[0], acc0);
                acc0 = sudot4_u8i8(q1, p0[1], acc0);
                if (cnt >= 2u) {
                    const int* p1 = reinterpret_cast<const int*>(ap1 + c0);
                    acc1 = sudot4_u8i8(q0, p1[0], acc1);
                    acc1 = sudot4_u8i8(q1, p1[1], acc1);
                }
                if (cnt >= 3u) {
                    const int* p2 = reinterpret_cast<const int*>(ap2 + c0);
                    acc2 = sudot4_u8i8(q0, p2[0], acc2);
                    acc2 = sudot4_u8i8(q1, p2[1], acc2);
                }
            }
        }
        acc0 += __shfl_xor(acc0, 1, 32);
        if (cnt >= 2u) acc1 += __shfl_xor(acc1, 1, 32);
        if (cnt >= 3u) acc2 += __shfl_xor(acc2, 1, 32);
        if (h == 0u) {
            lpart[(wave * 16u + 0u) * 16u + r] = acc0;
            if (cnt >= 2u) lpart[(wave * 16u + 1u) * 16u + r] = acc1;
            if (cnt >= 3u) lpart[(wave * 16u + 2u) * 16u + r] = acc2;
        }
    }

    __syncthreads();
    const int32_t c256 = CodeT<C>::kC256;
    const float u = (C == kPlain8) ? 1.0f : unit;
    for (uint32_t idx = tid; idx < cnt * 16u; idx += kThreads) {
        const uint32_t t = idx >> 4;
        const uint32_t rr = idx & 15u;
        int32_t s = 0;
#pragma unroll
        for (uint32_t k = 0; k < kWaves; ++k) s += lpart[(k * 16u + t) * 16u + rr];
        const uint32_t in_i = act_idx[t];
        const uint32_t oa = out_a[t];
        dst_base[uint64_t(oa) * out_stride + row0 + rr] =
            epilogue(s, asum[in_i], c256, amax127[in_i], u, f16_to_f32(s_row[row0 + rr]));
    }
}

// On-device grouping of active (token, slot) assignments by unique resident expert (M = 2..16).
__global__ void __launch_bounds__(kThreads)
k_fitq_moe_group(const FitqMoESlot* __restrict__ slots, const int32_t* __restrict__ ids,
                 uint32_t A, uint32_t topk, FitqMoeGroup* __restrict__ groups,
                 uint32_t* __restrict__ act_a, uint32_t* __restrict__ act_m,
                 uint32_t* __restrict__ counts) {
    __shared__ int32_t s_e[256];
    __shared__ uint16_t s_a[256];
    const uint32_t tid = threadIdx.x;

    int32_t e = 0x7FFFFFFF;
    if (tid < A) {
        const int32_t id = ids[tid];
        if (id >= 0) {
            const FitqMoESlot sl = slots[id];
            if (sl.gu_data != nullptr && sl.dn_data != nullptr) e = id;
        }
    }
    s_e[tid] = e;
    s_a[tid] = uint16_t(tid);
    __syncthreads();

    for (uint32_t k = 2u; k <= 256u; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            const uint32_t ixj = tid ^ j;
            if (ixj > tid) {
                const bool asc = ((tid & k) == 0u);
                const int32_t ei = s_e[tid];
                const int32_t ej = s_e[ixj];
                const uint16_t ai = s_a[tid];
                const uint16_t aj = s_a[ixj];
                const bool swap = asc ? (ei > ej || (ei == ej && ai > aj))
                                      : (ei < ej || (ei == ej && ai < aj));
                if (swap) {
                    s_e[tid] = ej;
                    s_e[ixj] = ei;
                    s_a[tid] = aj;
                    s_a[ixj] = ai;
                }
            }
            __syncthreads();
        }
    }

    if (s_e[tid] != 0x7FFFFFFF) {
        const uint32_t a = uint32_t(s_a[tid]);
        act_a[tid] = a;
        act_m[tid] = a / topk;
    }

    if (tid == 0u) {
        uint32_t n_act = 0u;
        uint32_t n_grp = 0u;
        while (n_act < A && s_e[n_act] != 0x7FFFFFFF) {
            const int32_t cur_e = s_e[n_act];
            uint32_t end = n_act + 1u;
            while (end < A && s_e[end] == cur_e && (end - n_act) < 16u) ++end;
            groups[n_grp++] = FitqMoeGroup{cur_e, uint16_t(n_act), uint16_t(end - n_act)};
            n_act = end;
        }
        counts[0] = n_grp;
        counts[1] = n_act;
    }
}

// 1. Gate + Up raw (pre-R_out^-1): grid (2*F/16, A), KS = 8 waves splitting H, zero dead WGs.
__global__ void __launch_bounds__(kThreads)
k_fitq_moe_gu_raw(const FitqMoESlot* __restrict__ slots, const int8_t* __restrict__ aq, uint32_t lda,
                  const float* __restrict__ amax127, const int32_t* __restrict__ asum,
                  const int32_t* __restrict__ ids, uint32_t topk, uint32_t H, uint32_t F,
                  float* __restrict__ gu_raw) {
    __shared__ int32_t lpart[kWaves * 16u];
    __shared__ float ly[16u];
    const uint32_t row0 = blockIdx.x * 16u;
    if (row0 >= 2u * F) return;
    const uint32_t a = blockIdx.y;
    const uint32_t m = a / topk;
    const int32_t e = __builtin_amdgcn_readfirstlane(ids[a]);
    if (e < 0) return;
    const FitqMoESlot sl = slots[e];
    if (sl.gu_data == nullptr || sl.dn_data == nullptr) return;
    const int8_t* am = aq + uint64_t(m) * lda;
    float* dst = gu_raw + uint64_t(a) * (2u * F);
    const int code = __builtin_amdgcn_readfirstlane(int(sl.gu_code));
    switch (code) {
        case kT2: raw_rows16<kT2>(sl.gu_data, sl.gu_s_row, sl.gu_unit, am, amax127 + m, asum + m, H, row0, dst, lpart, ly); break;
        case kT2p5: raw_rows16<kT2p5>(sl.gu_data, sl.gu_s_row, sl.gu_unit, am, amax127 + m, asum + m, H, row0, dst, lpart, ly); break;
        case kT3: raw_rows16<kT3>(sl.gu_data, sl.gu_s_row, sl.gu_unit, am, amax127 + m, asum + m, H, row0, dst, lpart, ly); break;
        case kT3p5: raw_rows16<kT3p5>(sl.gu_data, sl.gu_s_row, sl.gu_unit, am, amax127 + m, asum + m, H, row0, dst, lpart, ly); break;
        case kT4: raw_rows16<kT4>(sl.gu_data, sl.gu_s_row, sl.gu_unit, am, amax127 + m, asum + m, H, row0, dst, lpart, ly); break;
        case kT5: raw_rows16<kT5>(sl.gu_data, sl.gu_s_row, sl.gu_unit, am, amax127 + m, asum + m, H, row0, dst, lpart, ly); break;
        case kT6: raw_rows16<kT6>(sl.gu_data, sl.gu_s_row, sl.gu_unit, am, amax127 + m, asum + m, H, row0, dst, lpart, ly); break;
        default: raw_rows16<kPlain8>(sl.gu_data, sl.gu_s_row, sl.gu_unit, am, amax127 + m, asum + m, H, row0, dst, lpart, ly); break;
    }
}

__global__ void __launch_bounds__(kThreads)
k_fitq_moe_gu_raw_grouped(const FitqMoESlot* __restrict__ slots, const int8_t* __restrict__ aq, uint32_t lda,
                          const float* __restrict__ amax127, const int32_t* __restrict__ asum,
                          const FitqMoeGroup* __restrict__ groups, const uint32_t* __restrict__ act_a,
                          const uint32_t* __restrict__ act_m, const uint32_t* __restrict__ counts,
                          uint32_t H, uint32_t F, float* __restrict__ gu_raw) {
    __shared__ int32_t lpart[kWaves * 16u * 16u];
    const uint32_t row0 = blockIdx.x * 16u;
    if (row0 >= 2u * F) return;
    if (blockIdx.y >= counts[0]) return;
    const FitqMoeGroup grp = groups[blockIdx.y];
    const int32_t e = __builtin_amdgcn_readfirstlane(grp.expert);
    const uint32_t off = __builtin_amdgcn_readfirstlane(uint32_t(grp.off));
    const uint32_t cnt = __builtin_amdgcn_readfirstlane(uint32_t(grp.cnt));
    const FitqMoESlot sl = slots[e];
    const int code = __builtin_amdgcn_readfirstlane(int(sl.gu_code));
    const uint32_t* in_m = act_m + off;
    const uint32_t* out_a = act_a + off;
    const uint32_t out_stride = 2u * F;
    switch (code) {
        case kT2: raw_rows16_grouped<kT2>(sl.gu_data, sl.gu_s_row, sl.gu_unit, aq, lda, amax127, asum, in_m, out_a, cnt, H, row0, out_stride, gu_raw, lpart); break;
        case kT2p5: raw_rows16_grouped<kT2p5>(sl.gu_data, sl.gu_s_row, sl.gu_unit, aq, lda, amax127, asum, in_m, out_a, cnt, H, row0, out_stride, gu_raw, lpart); break;
        case kT3: raw_rows16_grouped<kT3>(sl.gu_data, sl.gu_s_row, sl.gu_unit, aq, lda, amax127, asum, in_m, out_a, cnt, H, row0, out_stride, gu_raw, lpart); break;
        case kT3p5: raw_rows16_grouped<kT3p5>(sl.gu_data, sl.gu_s_row, sl.gu_unit, aq, lda, amax127, asum, in_m, out_a, cnt, H, row0, out_stride, gu_raw, lpart); break;
        case kT4: raw_rows16_grouped<kT4>(sl.gu_data, sl.gu_s_row, sl.gu_unit, aq, lda, amax127, asum, in_m, out_a, cnt, H, row0, out_stride, gu_raw, lpart); break;
        case kT5: raw_rows16_grouped<kT5>(sl.gu_data, sl.gu_s_row, sl.gu_unit, aq, lda, amax127, asum, in_m, out_a, cnt, H, row0, out_stride, gu_raw, lpart); break;
        case kT6: raw_rows16_grouped<kT6>(sl.gu_data, sl.gu_s_row, sl.gu_unit, aq, lda, amax127, asum, in_m, out_a, cnt, H, row0, out_stride, gu_raw, lpart); break;
        default: raw_rows16_grouped<kPlain8>(sl.gu_data, sl.gu_s_row, sl.gu_unit, aq, lda, amax127, asum, in_m, out_a, cnt, H, row0, out_stride, gu_raw, lpart); break;
    }
}

__device__ __forceinline__ void gu_act_prep_one(const FitqMoESlot& sl, uint32_t a, uint32_t F,
                                                const float* __restrict__ gu_raw,
                                                int8_t* __restrict__ qdn,
                                                float* __restrict__ amax_dn,
                                                int32_t* __restrict__ sum_dn,
                                                float* lds, float* fred, int32_t* ired) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float* pg_base = gu_raw + uint64_t(a) * (2u * F);
    const float* pu_base = pg_base + F;
    const uint32_t rot_gu = uint32_t(sl.gu_rot_out);
    const float inv_gu = (rot_gu > 1u) ? inv_sqrt_pow2(rot_gu) : 1.0f;
    const uint32_t rot_dn = uint32_t(sl.dn_rot_in);
    const float inv_dn = (rot_dn > 1u) ? inv_sqrt_pow2(rot_dn) : 1.0f;
    const uint32_t nblk = F >> 7; // F is a multiple of 128

    float mx = 0.0f;
    for (uint32_t blk = wave; blk < nblk; blk += kWaves) {
        const uint32_t base = blk << 7;
        float g0 = pg_base[base + lane + 0u];
        float g1 = pg_base[base + lane + 32u];
        float g2 = pg_base[base + lane + 64u];
        float g3 = pg_base[base + lane + 96u];
        float u0 = pu_base[base + lane + 0u];
        float u1 = pu_base[base + lane + 32u];
        float u2 = pu_base[base + lane + 64u];
        float u3 = pu_base[base + lane + 96u];
        if (rot_gu > 1u) {
            wave_had_128(g0, g1, g2, g3, lane, rot_gu);
            wave_had_128(u0, u1, u2, u3, lane, rot_gu);
            g0 *= inv_gu; if (sign_of(sl.gu_out_signs, base + lane + 0u))  g0 = -g0;
            g1 *= inv_gu; if (sign_of(sl.gu_out_signs, base + lane + 32u)) g1 = -g1;
            g2 *= inv_gu; if (sign_of(sl.gu_out_signs, base + lane + 64u)) g2 = -g2;
            g3 *= inv_gu; if (sign_of(sl.gu_out_signs, base + lane + 96u)) g3 = -g3;
            u0 *= inv_gu; if (sign_of(sl.gu_out_signs, F + base + lane + 0u))  u0 = -u0;
            u1 *= inv_gu; if (sign_of(sl.gu_out_signs, F + base + lane + 32u)) u1 = -u1;
            u2 *= inv_gu; if (sign_of(sl.gu_out_signs, F + base + lane + 64u)) u2 = -u2;
            u3 *= inv_gu; if (sign_of(sl.gu_out_signs, F + base + lane + 96u)) u3 = -u3;
        }
        float h0 = (g0 / (1.0f + expf(-g0))) * u0;
        float h1 = (g1 / (1.0f + expf(-g1))) * u1;
        float h2 = (g2 / (1.0f + expf(-g2))) * u2;
        float h3 = (g3 / (1.0f + expf(-g3))) * u3;
        if (rot_dn > 1u) {
            if (sign_of(sl.dn_in_signs, base + lane + 0u))  h0 = -h0;
            if (sign_of(sl.dn_in_signs, base + lane + 32u)) h1 = -h1;
            if (sign_of(sl.dn_in_signs, base + lane + 64u)) h2 = -h2;
            if (sign_of(sl.dn_in_signs, base + lane + 96u)) h3 = -h3;
            if (rot_dn <= 128u) {
                wave_had_128(h0, h1, h2, h3, lane, rot_dn);
                h0 *= inv_dn;
                h1 *= inv_dn;
                h2 *= inv_dn;
                h3 *= inv_dn;
            }
        }
        if (rot_dn <= 128u) {
            mx = fmaxf(mx, fabsf(h0));
            mx = fmaxf(mx, fabsf(h1));
            mx = fmaxf(mx, fabsf(h2));
            mx = fmaxf(mx, fabsf(h3));
        }
        lds[base + lane + 0u]  = h0;
        lds[base + lane + 32u] = h1;
        lds[base + lane + 64u] = h2;
        lds[base + lane + 96u] = h3;
    }

    if (rot_dn > 128u) {
        __syncthreads();
        lds_butterflies(lds, F, 1u, rot_dn);
        for (uint32_t i = tid; i < F; i += kThreads) {
            const float v = lds[i] * inv_dn;
            lds[i] = v;
            mx = fmaxf(mx, fabsf(v));
        }
    }

    float amax = wg_max(mx, fred);
    amax = fmaxf(amax, 1e-8f);
    const float sc = 127.0f / amax;
    int32_t sum = 0;
    int8_t* qout = qdn + uint64_t(a) * F;
    for (uint32_t i = tid; i < F; i += kThreads) {
        float r = rintf(lds[i] * sc);
        r = fminf(fmaxf(r, -127.0f), 127.0f);
        const int8_t qi = int8_t(r);
        qout[i] = qi;
        sum += int32_t(qi);
    }
    const int32_t total = wg_sum_i32(sum, ired);
    if (tid == 0u) {
        amax_dn[a] = amax / 127.0f;
        sum_dn[a] = total;
    }
}

// 2. Fused gu R_out^-1 + silu(gate)*up + dn R_in + A8 quantize entirely in LDS (grid A).
__global__ void __launch_bounds__(kThreads)
k_fitq_moe_gu_act_prep(const FitqMoESlot* __restrict__ slots, const int32_t* __restrict__ ids,
                       uint32_t A, uint32_t F, const float* __restrict__ gu_raw,
                       int8_t* __restrict__ qdn, float* __restrict__ amax_dn,
                       int32_t* __restrict__ sum_dn) {
    __shared__ float lds[kMaxRotIn];
    __shared__ float fred[kWaves];
    __shared__ int32_t ired[kWaves];
    const uint32_t a = blockIdx.x;
    if (a >= A) return;
    const int32_t e = __builtin_amdgcn_readfirstlane(ids[a]);
    if (e < 0) return;
    const FitqMoESlot sl = slots[e];
    if (sl.gu_data == nullptr || sl.dn_data == nullptr) return;
    gu_act_prep_one(sl, a, F, gu_raw, qdn, amax_dn, sum_dn, lds, fred, ired);
}

__global__ void __launch_bounds__(kThreads)
k_fitq_moe_gu_act_prep_grouped(const FitqMoESlot* __restrict__ slots, const int32_t* __restrict__ ids,
                               const uint32_t* __restrict__ act_a, const uint32_t* __restrict__ counts,
                               uint32_t F, const float* __restrict__ gu_raw, int8_t* __restrict__ qdn,
                               float* __restrict__ amax_dn, int32_t* __restrict__ sum_dn) {
    __shared__ float lds[kMaxRotIn];
    __shared__ float fred[kWaves];
    __shared__ int32_t ired[kWaves];
    const uint32_t idx = blockIdx.x;
    if (idx >= counts[1]) return;
    const uint32_t a = __builtin_amdgcn_readfirstlane(act_a[idx]);
    const int32_t e = __builtin_amdgcn_readfirstlane(ids[a]);
    const FitqMoESlot sl = slots[e];
    gu_act_prep_one(sl, a, F, gu_raw, qdn, amax_dn, sum_dn, lds, fred, ired);
}

// 3. Down raw (pre-R_out^-1): grid (H/16, A), KS = 8 waves splitting F, zero dead WGs.
__global__ void __launch_bounds__(kThreads)
k_fitq_moe_dn_raw(const FitqMoESlot* __restrict__ slots, const int32_t* __restrict__ ids,
                  uint32_t H, uint32_t F, const int8_t* __restrict__ qdn,
                  const float* __restrict__ amax_dn, const int32_t* __restrict__ sum_dn,
                  float* __restrict__ ydn) {
    __shared__ int32_t lpart[kWaves * 16u];
    __shared__ float ly[16u];
    const uint32_t row0 = blockIdx.x * 16u;
    if (row0 >= H) return;
    const uint32_t a = blockIdx.y;
    const int32_t e = __builtin_amdgcn_readfirstlane(ids[a]);
    if (e < 0) return;
    const FitqMoESlot sl = slots[e];
    if (sl.gu_data == nullptr || sl.dn_data == nullptr) return;
    const int8_t* aq = qdn + uint64_t(a) * F;
    float* dst = ydn + uint64_t(a) * H;
    const int code = __builtin_amdgcn_readfirstlane(int(sl.dn_code));
    switch (code) {
        case kT2: raw_rows16<kT2>(sl.dn_data, sl.dn_s_row, sl.dn_unit, aq, amax_dn + a, sum_dn + a, F, row0, dst, lpart, ly); break;
        case kT2p5: raw_rows16<kT2p5>(sl.dn_data, sl.dn_s_row, sl.dn_unit, aq, amax_dn + a, sum_dn + a, F, row0, dst, lpart, ly); break;
        case kT3: raw_rows16<kT3>(sl.dn_data, sl.dn_s_row, sl.dn_unit, aq, amax_dn + a, sum_dn + a, F, row0, dst, lpart, ly); break;
        case kT3p5: raw_rows16<kT3p5>(sl.dn_data, sl.dn_s_row, sl.dn_unit, aq, amax_dn + a, sum_dn + a, F, row0, dst, lpart, ly); break;
        case kT4: raw_rows16<kT4>(sl.dn_data, sl.dn_s_row, sl.dn_unit, aq, amax_dn + a, sum_dn + a, F, row0, dst, lpart, ly); break;
        case kT5: raw_rows16<kT5>(sl.dn_data, sl.dn_s_row, sl.dn_unit, aq, amax_dn + a, sum_dn + a, F, row0, dst, lpart, ly); break;
        case kT6: raw_rows16<kT6>(sl.dn_data, sl.dn_s_row, sl.dn_unit, aq, amax_dn + a, sum_dn + a, F, row0, dst, lpart, ly); break;
        default: raw_rows16<kPlain8>(sl.dn_data, sl.dn_s_row, sl.dn_unit, aq, amax_dn + a, sum_dn + a, F, row0, dst, lpart, ly); break;
    }
}

__global__ void __launch_bounds__(kThreads)
k_fitq_moe_dn_raw_grouped(const FitqMoESlot* __restrict__ slots, const FitqMoeGroup* __restrict__ groups,
                          const uint32_t* __restrict__ act_a, const uint32_t* __restrict__ counts,
                          uint32_t H, uint32_t F, const int8_t* __restrict__ qdn,
                          const float* __restrict__ amax_dn, const int32_t* __restrict__ sum_dn,
                          float* __restrict__ ydn) {
    __shared__ int32_t lpart[kWaves * 16u * 16u];
    const uint32_t row0 = blockIdx.x * 16u;
    if (row0 >= H) return;
    if (blockIdx.y >= counts[0]) return;
    const FitqMoeGroup grp = groups[blockIdx.y];
    const int32_t e = __builtin_amdgcn_readfirstlane(grp.expert);
    const uint32_t off = __builtin_amdgcn_readfirstlane(uint32_t(grp.off));
    const uint32_t cnt = __builtin_amdgcn_readfirstlane(uint32_t(grp.cnt));
    const FitqMoESlot sl = slots[e];
    const int code = __builtin_amdgcn_readfirstlane(int(sl.dn_code));
    const uint32_t* in_a = act_a + off;
    switch (code) {
        case kT2: raw_rows16_grouped<kT2>(sl.dn_data, sl.dn_s_row, sl.dn_unit, qdn, F, amax_dn, sum_dn, in_a, in_a, cnt, F, row0, H, ydn, lpart); break;
        case kT2p5: raw_rows16_grouped<kT2p5>(sl.dn_data, sl.dn_s_row, sl.dn_unit, qdn, F, amax_dn, sum_dn, in_a, in_a, cnt, F, row0, H, ydn, lpart); break;
        case kT3: raw_rows16_grouped<kT3>(sl.dn_data, sl.dn_s_row, sl.dn_unit, qdn, F, amax_dn, sum_dn, in_a, in_a, cnt, F, row0, H, ydn, lpart); break;
        case kT3p5: raw_rows16_grouped<kT3p5>(sl.dn_data, sl.dn_s_row, sl.dn_unit, qdn, F, amax_dn, sum_dn, in_a, in_a, cnt, F, row0, H, ydn, lpart); break;
        case kT4: raw_rows16_grouped<kT4>(sl.dn_data, sl.dn_s_row, sl.dn_unit, qdn, F, amax_dn, sum_dn, in_a, in_a, cnt, F, row0, H, ydn, lpart); break;
        case kT5: raw_rows16_grouped<kT5>(sl.dn_data, sl.dn_s_row, sl.dn_unit, qdn, F, amax_dn, sum_dn, in_a, in_a, cnt, F, row0, H, ydn, lpart); break;
        case kT6: raw_rows16_grouped<kT6>(sl.dn_data, sl.dn_s_row, sl.dn_unit, qdn, F, amax_dn, sum_dn, in_a, in_a, cnt, F, row0, H, ydn, lpart); break;
        default: raw_rows16_grouped<kPlain8>(sl.dn_data, sl.dn_s_row, sl.dn_unit, qdn, F, amax_dn, sum_dn, in_a, in_a, cnt, F, row0, H, ydn, lpart); break;
    }
}

// 4. Fused per-expert down R_out^-1 (wave_had_128) + deterministic ascending-expert-id reduce.
// grid (H/128, M), block (32) = 1 wave32 per 128-element output chunk.
__global__ void __launch_bounds__(32)
k_fitq_moe_dn_unrot_reduce(const FitqMoESlot* __restrict__ slots, const int32_t* __restrict__ ids,
                           const float* __restrict__ weights, const float* __restrict__ ydn,
                           uint32_t topk, uint32_t H, float* __restrict__ y) {
    const uint32_t m = blockIdx.y;
    const uint32_t row0 = blockIdx.x * 128u;
    if (row0 >= H) return;
    const uint32_t lane = threadIdx.x;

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

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint32_t k = 0; k < topk; ++k) {
        const uint32_t a = m * topk + order[k];
        const int32_t id = ids[a];
        if (id < 0) continue;
        const FitqMoESlot sl = slots[id];
        if (sl.gu_data == nullptr || sl.dn_data == nullptr) continue;
        const float* p = ydn + uint64_t(a) * H + row0;
        float v0 = p[lane + 0u];
        float v1 = p[lane + 32u];
        float v2 = p[lane + 64u];
        float v3 = p[lane + 96u];
        const uint32_t rot = uint32_t(sl.dn_rot_out);
        if (rot > 1u) {
            wave_had_128(v0, v1, v2, v3, lane, rot);
            const float inv = inv_sqrt_pow2(rot);
            v0 *= inv; if (sign_of(sl.dn_out_signs, row0 + lane + 0u))  v0 = -v0;
            v1 *= inv; if (sign_of(sl.dn_out_signs, row0 + lane + 32u)) v1 = -v1;
            v2 *= inv; if (sign_of(sl.dn_out_signs, row0 + lane + 64u)) v2 = -v2;
            v3 *= inv; if (sign_of(sl.dn_out_signs, row0 + lane + 96u)) v3 = -v3;
        }
        const float w = weights[a];
        acc0 = __fadd_rn(acc0, __fmul_rn(w, v0));
        acc1 = __fadd_rn(acc1, __fmul_rn(w, v1));
        acc2 = __fadd_rn(acc2, __fmul_rn(w, v2));
        acc3 = __fadd_rn(acc3, __fmul_rn(w, v3));
    }
    float* out = y + uint64_t(m) * H + row0;
    out[lane + 0u]  = acc0;
    out[lane + 32u] = acc1;
    out[lane + 64u] = acc2;
    out[lane + 96u] = acc3;
}

} // namespace

uint64_t fitq_moe_scratch_bytes(uint32_t M, uint32_t topk, uint32_t H, uint32_t F) {
    const uint64_t A = uint64_t(M) * topk;
    const uint64_t max_buf = std::max<uint64_t>(uint64_t(H), 2ull * uint64_t(F));
    return al256(A * F) + al256(A * 4) + al256(A * 4) + al256(A * max_buf * 4) +
           al256(A * sizeof(FitqMoeGroup)) + al256(A * 4) + al256(A * 4) + al256(8);
}

void fitq_moe_decode(rt::Device& d, rt::StreamHandle s, const FitqMoESlot* slots, const FitqAct& a_gu,
                     const int32_t* ids, const float* weights, uint32_t M, uint32_t topk, uint32_t H, uint32_t F,
                     void* scratch, float* y) {
    (void)d;
    if (M == 0 || topk == 0 || H == 0 || F == 0) throw std::runtime_error("fitq_moe_decode: zero dims");
    if (M > 16) throw std::runtime_error("fitq_moe_decode: M > 16 (prefill is a separate path)");
    if (topk > kMaxTopk) throw std::runtime_error("fitq_moe_decode: topk > 16");
    if (H % 16 || F % 16) throw std::runtime_error("fitq_moe_decode: H and F must be multiples of 16");
    if (F > kMaxRotIn) throw std::runtime_error("fitq_moe_decode: F > 4096");
    if (H % 128 || F % 128) {
        // every legal rot_out (<= 128) must divide F and H for the per-WG block mapping
        throw std::runtime_error("fitq_moe_decode: H and F must be multiples of 128");
    }
    if (a_gu.ld < H || a_gu.ld % 4) throw std::runtime_error("fitq_moe_decode: activation ld");
    if (!slots || !ids || !weights || !scratch || !y) throw std::runtime_error("fitq_moe_decode: null pointer");
    const uint32_t A = M * topk;
    const Scratch sc = carve(scratch, A, F, H);
    const hipStream_t st = hs(s);
    const uint32_t gx_gu = ::ember::dev::rdna4_wave_pad_x((2u * F) / 16u, A, kThreads);
    const uint32_t gx_act = ::ember::dev::rdna4_wave_pad_x(A, 1u, kThreads);
    const uint32_t gx_dn = ::ember::dev::rdna4_wave_pad_x(H / 16u, A, kThreads);
    const uint32_t gx_red = ::ember::dev::rdna4_wave_pad_x(H / 128u, M, 32u);

    if (M == 1u) {
        EMBER_FITQ_LAUNCH(k_fitq_moe_gu_raw, dim3(gx_gu, A), dim3(kThreads), 0, st, slots, a_gu.q, a_gu.ld,
                          a_gu.amax127, a_gu.sum, ids, topk, H, F, sc.buf);
        EMBER_FITQ_LAUNCH(k_fitq_moe_gu_act_prep, dim3(gx_act), dim3(kThreads), 0, st, slots, ids, A, F,
                          sc.buf, sc.qdn, sc.amax_dn, sc.sum_dn);
        EMBER_FITQ_LAUNCH(k_fitq_moe_dn_raw, dim3(gx_dn, A), dim3(kThreads), 0, st, slots, ids, H, F,
                          sc.qdn, sc.amax_dn, sc.sum_dn, sc.buf);
        EMBER_FITQ_LAUNCH(k_fitq_moe_dn_unrot_reduce, dim3(gx_red, M), dim3(32u), 0, st, slots, ids, weights,
                          sc.buf, topk, H, y);
        return;
    }

    EMBER_FITQ_LAUNCH(k_fitq_moe_group, dim3(1u), dim3(kThreads), 0, st, slots, ids, A, topk, sc.groups,
                      sc.act_a, sc.act_m, sc.counts);
    EMBER_FITQ_LAUNCH(k_fitq_moe_gu_raw_grouped, dim3(gx_gu, A), dim3(kThreads), 0, st, slots, a_gu.q,
                      a_gu.ld, a_gu.amax127, a_gu.sum, sc.groups, sc.act_a, sc.act_m, sc.counts, H, F,
                      sc.buf);
    EMBER_FITQ_LAUNCH(k_fitq_moe_gu_act_prep_grouped, dim3(gx_act), dim3(kThreads), 0, st, slots, ids,
                      sc.act_a, sc.counts, F, sc.buf, sc.qdn, sc.amax_dn, sc.sum_dn);
    EMBER_FITQ_LAUNCH(k_fitq_moe_dn_raw_grouped, dim3(gx_dn, A), dim3(kThreads), 0, st, slots, sc.groups,
                      sc.act_a, sc.counts, H, F, sc.qdn, sc.amax_dn, sc.sum_dn, sc.buf);
    EMBER_FITQ_LAUNCH(k_fitq_moe_dn_unrot_reduce, dim3(gx_red, M), dim3(32u), 0, st, slots, ids, weights,
                      sc.buf, topk, H, y);
}

} // namespace ember::kern
