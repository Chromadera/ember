// ember — grouped-expert MoE kernels: plan, sigmoid gate, reduce & host dispatcher (P1b-B, item 2).
//
// Per-type gate_up and down kernels are instantiated in split
// kernels_moe_*.hip TUs so 7-arch fat-binary builds parallelise across -j8 cores.
#include "ember/kernels.h"
#include "ember/kernels_moe.h"

#include "gemv_core.h"

#include <hip/hip_runtime.h>

#include <stdexcept>
#include <string>

namespace ember::kern {

namespace {

namespace embdev = ::ember::dev;

constexpr uint32_t kWG = detail::kWG;
constexpr uint32_t kMaxMoeM = detail::kMaxMoeM;
constexpr uint32_t kMaxMoeK = 16;
constexpr uint32_t kMaxExperts = 4096; // plan bitmap in shared memory

__device__ __forceinline__ float u32_as_f32_moe(uint32_t bits) {
#ifdef __HIP_DEVICE_COMPILE__
    return __uint_as_float(bits);
#else
    float f;
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
#endif
}

__device__ __forceinline__ float wave_max32_moe(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ void moe_build_plan_parallel_e512(
    uint32_t tid, uint32_t M, uint32_t k, uint32_t E, uint32_t nslot,
    const int32_t* __restrict__ s_id, uint32_t* __restrict__ e_cnt, uint32_t* __restrict__ e_off,
    uint32_t* __restrict__ w_u, uint32_t* __restrict__ w_c, uint32_t& total_u,
    int32_t* __restrict__ u_ids, int32_t* __restrict__ u_off, int32_t* __restrict__ u_slots,
    int32_t* __restrict__ m_order) {
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    for (uint32_t e = tid; e < E; e += kWG) e_cnt[e] = 0u;
    __syncthreads();

    uint32_t my_pos = 0u;
    uint32_t my_id = 0u;
    if (tid < nslot) {
        const uint32_t m = tid / k;
        const uint32_t base_s = m * k;
        my_id = uint32_t(s_id[tid]);
        uint32_t rank = 0u;
        for (uint32_t j = 0u; j < k; ++j) {
            rank += (uint32_t(s_id[base_s + j]) < my_id) ? 1u : 0u;
        }
        m_order[base_s + rank] = int32_t(tid);

        for (uint32_t j = 0u; j < tid; ++j) {
            my_pos += (uint32_t(s_id[j]) == my_id) ? 1u : 0u;
        }
        atomicAdd(&e_cnt[my_id], 1u);
    }
    __syncthreads();

    const uint32_t e0 = tid;
    const uint32_t c0 = (e0 < E) ? e_cnt[e0] : 0u;
    const uint32_t h0 = (c0 > 0u) ? 1u : 0u;
    uint32_t h0_inc = h0, c0_inc = c0;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const uint32_t nh = __shfl_up(h0_inc, d, 32);
        const uint32_t nc = __shfl_up(c0_inc, d, 32);
        if (lane >= uint32_t(d)) {
            h0_inc += nh;
            c0_inc += nc;
        }
    }
    if (lane == 31u) {
        w_u[warp] = h0_inc;
        w_c[warp] = c0_inc;
    }

    uint32_t c1 = 0u, h1 = 0u, h1_inc = 0u, c1_inc = 0u;
    const uint32_t e1 = tid + 256u;
    if (E > 256u) {
        c1 = (e1 < E) ? e_cnt[e1] : 0u;
        h1 = (c1 > 0u) ? 1u : 0u;
        h1_inc = h1;
        c1_inc = c1;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const uint32_t nh = __shfl_up(h1_inc, d, 32);
            const uint32_t nc = __shfl_up(c1_inc, d, 32);
            if (lane >= uint32_t(d)) {
                h1_inc += nh;
                c1_inc += nc;
            }
        }
        if (lane == 31u) {
            w_u[8u + warp] = h1_inc;
            w_c[8u + warp] = c1_inc;
        }
    }
    __syncthreads();

    if (warp == 0u) {
        const uint32_t vu = (lane < 16u) ? w_u[lane] : 0u;
        const uint32_t vc = (lane < 16u) ? w_c[lane] : 0u;
        uint32_t su = vu, sc = vc;
#pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            const uint32_t nu = __shfl_up(su, d, 32);
            const uint32_t nc = __shfl_up(sc, d, 32);
            if (lane >= uint32_t(d)) {
                su += nu;
                sc += nc;
            }
        }
        if (lane < 16u) {
            w_u[lane] = su - vu;
            w_c[lane] = sc - vc;
        }
        if (lane == ((E > 256u) ? 15u : 7u)) {
            total_u = su;
        }
    }
    __syncthreads();

    if (h0 != 0u) {
        const uint32_t u_idx = w_u[warp] + (h0_inc - h0);
        const uint32_t off = w_c[warp] + (c0_inc - c0);
        u_ids[u_idx] = int32_t(e0);
        u_off[u_idx] = int32_t(off);
        e_off[e0] = off;
    }
    if (E > 256u && h1 != 0u) {
        const uint32_t u_idx = w_u[8u + warp] + (h1_inc - h1);
        const uint32_t off = w_c[8u + warp] + (c1_inc - c1);
        u_ids[u_idx] = int32_t(e1);
        u_off[u_idx] = int32_t(off);
        e_off[e1] = off;
    }
    __syncthreads();

    if (tid < nslot) {
        u_slots[e_off[my_id] + my_pos] = int32_t(tid);
    }
    const uint32_t U = total_u;
    if (tid >= U && tid < nslot) {
        u_off[tid] = int32_t(nslot);
    }
    if (tid < M) {
        u_slots[uint64_t(nslot) + tid] = int32_t(nslot + tid);
    }
    if (tid == 0u) {
        u_ids[nslot] = int32_t(E);
        u_off[nslot] = int32_t(nslot);
        u_off[nslot + 1u] = int32_t(nslot + M);
    }
}

// ---------------------------------------------------------------------------
// 1. Fused prep: plan (bx=0) + shared sigmoid gate (bx=1..M) + x->Q8_1 (bx>=1+M)
//    All 3 write to disjoint buffers — 100% bit-identical to 3 separate launches.
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(kWG)
k_moe_prep_fused(const int32_t* __restrict__ ids, const float* __restrict__ rw,
                 const uint16_t* __restrict__ w_sg, const float* __restrict__ x,
                 uint32_t M, uint32_t k, uint32_t E, uint32_t H, uint32_t x_b32,
                 int32_t* __restrict__ u_ids, int32_t* __restrict__ u_off,
                 int32_t* __restrict__ u_slots, int32_t* __restrict__ m_order,
                 float* __restrict__ mult, embdev::Q8_1_Lds* __restrict__ x_q8) {
    union Smem {
        struct {
            uint32_t bitmap[(kMaxExperts + 31) / 32];
            int32_t  s_id[kMaxMoeM * kMaxMoeK];
        } plan;
        struct {
            int32_t  s_id[kMaxMoeM * kMaxMoeK];
            uint32_t e_cnt[512];
            uint32_t e_off[512];
            uint32_t w_u[16];
            uint32_t w_c[16];
            uint32_t total_u;
        } fast;
        float red[kWG];
    };
    __shared__ Smem smem;

    const uint32_t bx = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t nslot = M * k;

    if (bx == 0u) {
        if (M == 1u) {
            // Fast path: k <= 16 distinct experts in token 0 -> parallel LDS rank sort.
            if (tid < k) {
                const int32_t my_id = ids[tid];
                mult[tid] = rw[tid];
                smem.plan.s_id[tid] = my_id;
            }
            __syncthreads();
            if (tid < k) {
                const uint32_t my_id = uint32_t(smem.plan.s_id[tid]);
                uint32_t rank = 0u;
                for (uint32_t j = 0u; j < k; ++j) {
                    rank += (uint32_t(smem.plan.s_id[j]) < my_id) ? 1u : 0u;
                }
                u_ids[rank] = int32_t(my_id);
                u_off[rank] = int32_t(rank);
                u_slots[rank] = int32_t(tid);
                m_order[rank] = int32_t(tid);
            } else if (tid == k) {
                u_ids[k] = int32_t(E);
                u_off[k] = int32_t(k);
                u_slots[k] = int32_t(k);
                u_off[k + 1u] = int32_t(k + 1u);
            }
            return;
        }

        if (E <= 512u) {
            if (tid < nslot) {
                smem.fast.s_id[tid] = ids[tid];
                mult[tid] = rw[tid];
            }
            moe_build_plan_parallel_e512(tid, M, k, E, nslot, smem.fast.s_id, smem.fast.e_cnt,
                                         smem.fast.e_off, smem.fast.w_u, smem.fast.w_c,
                                         smem.fast.total_u, u_ids, u_off, u_slots, m_order);
            return;
        }

        const uint32_t bm_words = (E + 31u) >> 5;
        for (uint32_t w = tid; w < bm_words; w += kWG) {
            smem.plan.bitmap[w] = 0u;
        }
        if (tid < nslot) {
            smem.plan.s_id[tid] = ids[tid];
            mult[tid] = rw[tid];
        }
        __syncthreads();

        // Parallel per-token ascending expert ID rank -> m_order
        if (tid < nslot) {
            const uint32_t m = tid / k;
            const uint32_t base_s = m * k;
            const uint32_t my_id = uint32_t(smem.plan.s_id[tid]);
            uint32_t rank = 0u;
            for (uint32_t j = 0u; j < k; ++j) {
                rank += (uint32_t(smem.plan.s_id[base_s + j]) < my_id) ? 1u : 0u;
            }
            m_order[base_s + rank] = int32_t(tid);
        }

        if (tid != 0u) return;

        const uint32_t ngroups = nslot + 1u;
        for (uint32_t s = 0u; s < nslot; ++s) {
            const uint32_t e = uint32_t(smem.plan.s_id[s]);
            smem.plan.bitmap[e >> 5] |= 1u << (e & 31u);
        }
        uint32_t U = 0u;
        uint32_t off = 0u;
        for (uint32_t w = 0u; w < bm_words; ++w) {
            uint32_t mask = smem.plan.bitmap[w];
            while (mask != 0u) {
                const uint32_t bit = uint32_t(__ffs(int(mask)) - 1);
                const int32_t e = int32_t((w << 5) + bit);
                u_ids[U] = e;
                u_off[U] = int32_t(off);
                for (uint32_t s = 0u; s < nslot; ++s) {
                    if (smem.plan.s_id[s] == e) {
                        u_slots[off] = int32_t(s);
                        ++off;
                    }
                }
                ++U;
                mask &= mask - 1u;
            }
        }
        for (uint32_t u = U; u < ngroups; ++u) u_off[u] = int32_t(nslot);
        u_ids[ngroups - 1u] = int32_t(E);
        u_off[ngroups - 1u] = int32_t(nslot);
        for (uint32_t m = 0u; m < M; ++m) u_slots[uint64_t(nslot) + m] = int32_t(nslot + m);
        u_off[ngroups] = int32_t(nslot + M);
        return;
    }

    if (bx <= M) {
        const uint32_t m = bx - 1u;
        const float* xm = x + uint64_t(m) * H;
        float acc = 0.0f;
        for (uint32_t i = tid; i < H; i += kWG) {
            acc += embdev::bf16_to_f32(w_sg[i]) * xm[i];
        }
        const float total = embdev::block_sum(smem.red, acc, tid, kWG);
        if (tid == 0u) mult[nslot + m] = embdev::sigmoid_f32(total);
        return;
    }

    const uint32_t qx_wg = bx - (1u + M);
    const uint32_t gtid = qx_wg * kWG + tid;
    const uint32_t b = gtid >> 3;
    const uint32_t sub_lane = gtid & 7u;
    if (b < x_b32) {
        embdev::quantize_x32_q8lane<XKind::F32>(x, uint64_t(b) * 32, sub_lane, x_q8[b]);
    }
}

// ---------------------------------------------------------------------------
// 1b. Fused router-select + MoE prep (bx=0) + shared gate (bx=1..M) + x->Q8_1
//     Covers E <= MAX_P * 256 (MAX_P=1 -> E<=256, MAX_P=2 -> E<=512).
//     100% bit-exact with router_select + k_moe_prep_fused.
// ---------------------------------------------------------------------------

template <uint32_t MAX_P>
__global__ void __launch_bounds__(kWG)
k_router_select_moe_prep_fused(const float* __restrict__ logits,
                               int32_t* __restrict__ ids_out,
                               float* __restrict__ weights_out,
                               const uint16_t* __restrict__ w_sg,
                               const float* __restrict__ x,
                               uint32_t M, uint32_t k, uint32_t E, uint32_t H, uint32_t x_b32,
                               int32_t* __restrict__ u_ids, int32_t* __restrict__ u_off,
                               int32_t* __restrict__ u_slots, int32_t* __restrict__ m_order,
                               float* __restrict__ mult, embdev::Q8_1_Lds* __restrict__ x_q8) {
    union Smem {
        struct {
            int32_t  s_id[kMaxMoeM * kMaxMoeK];
            uint32_t e_cnt[512];
            uint32_t e_off[512];
            uint32_t w_u[16];
            uint32_t w_c[16];
            uint32_t total_u;
        } plan;
        float red[kWG];
    };
    __shared__ Smem smem;

    const uint32_t bx = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t nslot = M * k;

    if (bx == 0u) {
        const uint32_t warp = tid >> 5;
        const uint32_t lane = tid & 31u;

        if (M == 1u) {
            // Single-wave, zero-LDS, zero-barrier selector + __shfl parallel rank sort!
            if (warp != 0u) return;
            constexpr uint32_t MAX_U = MAX_P * 8u;
            float vals[MAX_U];
            float lmax = u32_as_f32_moe(0xFF800000u);
#pragma unroll
            for (uint32_t u = 0u; u < MAX_U; ++u) {
                const uint32_t e = u * 32u + lane;
                const float v = (e < E) ? logits[e] : u32_as_f32_moe(0xFF800000u);
                vals[u] = v;
                lmax = fmaxf(lmax, v);
            }
            lmax = wave_max32_moe(lmax);

#pragma unroll
            for (uint32_t u = 0u; u < MAX_U; ++u) {
                const uint32_t e = u * 32u + lane;
                vals[u] = (e < E) ? expf(vals[u] - lmax) : -1.0f;
            }

            float my_kv = 0.0f;
            int32_t my_kid = -1;
            float ksum = 0.0f;
            for (uint32_t round = 0u; round < k; ++round) {
                float best = -1.0f;
                int32_t best_idx = 0x7FFFFFFF;
#pragma unroll
                for (uint32_t u = 0u; u < MAX_U; ++u) {
                    const uint32_t e = u * 32u + lane;
                    const float v = vals[u];
                    if (v >= 0.0f && v > best) {
                        best = v;
                        best_idx = int32_t(e);
                    }
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float nv = __shfl_xor(best, off, 32);
                    const int32_t ni = __shfl_xor(best_idx, off, 32);
                    if (nv > best || (nv == best && ni < best_idx)) {
                        best = nv;
                        best_idx = ni;
                    }
                }
                if (best < 0.0f) best_idx = -1;
                if (lane == round) {
                    my_kv = best;
                    my_kid = best_idx;
                }
                ksum += best;
#pragma unroll
                for (uint32_t u = 0u; u < MAX_U; ++u) {
                    if (int32_t(u * 32u + lane) == best_idx) {
                        vals[u] = -1.0f;
                    }
                }
            }

            // Compute exact ascending rank in registers via __shfl (ZERO barriers, ZERO LDS).
            uint32_t rank = 0u;
            for (uint32_t j = 0u; j < k; ++j) {
                const int32_t other_id = __shfl(my_kid, int(j), 32);
                rank += (uint32_t(other_id) < uint32_t(my_kid)) ? 1u : 0u;
            }
            if (lane < k) {
                const float inv_ksum = 1.0f / ksum;
                const float my_rw = my_kv * inv_ksum;
                ids_out[lane] = my_kid;
                if (weights_out != nullptr) weights_out[lane] = my_rw;
                mult[lane] = my_rw;
                u_ids[rank] = my_kid;
                u_off[rank] = int32_t(rank);
                u_slots[rank] = int32_t(lane);
                m_order[rank] = int32_t(lane);
            } else if (lane == k) {
                u_ids[k] = int32_t(E);
                u_off[k] = int32_t(k);
                u_slots[k] = int32_t(k);
                u_off[k + 1u] = int32_t(k + 1u);
            }
            return;
        }

        // M > 1: 8 warps select tokens in parallel (1 wave per token), then build plan in parallel.
        constexpr uint32_t MAX_U = MAX_P * 8u;
        for (uint32_t m = warp; m < M; m += 8u) {
            const float* lm = logits + size_t(m) * E;
            float vals[MAX_U];
            float lmax = u32_as_f32_moe(0xFF800000u);
#pragma unroll
            for (uint32_t u = 0u; u < MAX_U; ++u) {
                const uint32_t e = u * 32u + lane;
                const float v = (e < E) ? lm[e] : u32_as_f32_moe(0xFF800000u);
                vals[u] = v;
                lmax = fmaxf(lmax, v);
            }
            lmax = wave_max32_moe(lmax);
#pragma unroll
            for (uint32_t u = 0u; u < MAX_U; ++u) {
                const uint32_t e = u * 32u + lane;
                vals[u] = (e < E) ? expf(vals[u] - lmax) : -1.0f;
            }
            float my_kv = 0.0f;
            int32_t my_kid = -1;
            float ksum = 0.0f;
            for (uint32_t round = 0u; round < k; ++round) {
                float best = -1.0f;
                int32_t best_idx = 0x7FFFFFFF;
#pragma unroll
                for (uint32_t u = 0u; u < MAX_U; ++u) {
                    const uint32_t e = u * 32u + lane;
                    const float v = vals[u];
                    if (v >= 0.0f && v > best) {
                        best = v;
                        best_idx = int32_t(e);
                    }
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float nv = __shfl_xor(best, off, 32);
                    const int32_t ni = __shfl_xor(best_idx, off, 32);
                    if (nv > best || (nv == best && ni < best_idx)) {
                        best = nv;
                        best_idx = ni;
                    }
                }
                if (best < 0.0f) best_idx = -1;
                if (lane == round) {
                    my_kv = best;
                    my_kid = best_idx;
                }
                ksum += best;
#pragma unroll
                for (uint32_t u = 0u; u < MAX_U; ++u) {
                    if (int32_t(u * 32u + lane) == best_idx) vals[u] = -1.0f;
                }
            }
            if (lane < k) {
                const float inv_ksum = 1.0f / ksum;
                const float my_rw = my_kv * inv_ksum;
                const uint32_t slot = m * k + lane;
                ids_out[slot] = my_kid;
                if (weights_out != nullptr) weights_out[slot] = my_rw;
                mult[slot] = my_rw;
                smem.plan.s_id[slot] = my_kid;
            }
        }
        moe_build_plan_parallel_e512(tid, M, k, E, nslot, smem.plan.s_id, smem.plan.e_cnt,
                                     smem.plan.e_off, smem.plan.w_u, smem.plan.w_c,
                                     smem.plan.total_u, u_ids, u_off, u_slots, m_order);
        return;
    }

    if (bx <= M) {
        const uint32_t m = bx - 1u;
        const float* xm = x + uint64_t(m) * H;
        float acc = 0.0f;
        for (uint32_t i = tid; i < H; i += kWG) {
            acc += embdev::bf16_to_f32(w_sg[i]) * xm[i];
        }
        const float total = embdev::block_sum(smem.red, acc, tid, kWG);
        if (tid == 0u) mult[nslot + m] = embdev::sigmoid_f32(total);
        return;
    }

    const uint32_t qx_wg = bx - (1u + M);
    const uint32_t gtid = qx_wg * kWG + tid;
    const uint32_t b = gtid >> 3;
    const uint32_t sub_lane = gtid & 7u;
    if (b < x_b32) {
        embdev::quantize_x32_q8lane<XKind::F32>(x, uint64_t(b) * 32, sub_lane, x_q8[b]);
    }
}

// ---------------------------------------------------------------------------
// 5. reduce: routed slots in ascending expert id, then the shared slot
// ---------------------------------------------------------------------------

__global__ void k_moe_reduce(const MoESlot* __restrict__ slots, const int32_t* __restrict__ ids,
                             const float* __restrict__ yslot, const int32_t* __restrict__ m_order,
                             uint32_t M, uint32_t k, uint32_t H, float* __restrict__ y) {
    const uint32_t m = blockIdx.y;
    const uint32_t h = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || h >= H) return;
    float s = 0.0f;
    for (uint32_t r = 0; r < k; ++r) {
        const int32_t s_idx = m_order[m * k + r];
        if (slots[ids[s_idx]].down != nullptr) {
            s += yslot[uint64_t(s_idx) * H + h];
        }
    }
    s += yslot[(uint64_t(M) * k + m) * H + h]; // shared, already * sigma gate
    y[uint64_t(m) * H + h] = s;
}

// ---------------------------------------------------------------------------
// pre-quantize activations to Q8_1 once per MoE step (for Q8_0 / NVFP4)
// ---------------------------------------------------------------------------

static_assert(sizeof(embdev::Q8_1_Lds) == 36, "Q8_1_Lds must be 36 bytes");

__global__ void __launch_bounds__(kWG) k_quant_q8_1(const float* __restrict__ src,
                                                     embdev::Q8_1_Lds* __restrict__ dst,
                                                     uint32_t total_b32) {
    const uint32_t gtid = blockIdx.x * kWG + threadIdx.x;
    const uint32_t b = gtid >> 3;
    const uint32_t sub_lane = gtid & 7u;
    if (b < total_b32) {
        embdev::quantize_x32_q8lane<XKind::F32>(src, uint64_t(b) * 32, sub_lane, dst[b]);
    }
}

// ---------------------------------------------------------------------------
// typed dispatch
// ---------------------------------------------------------------------------

struct MoeDispatch {
    void (*gate_up)(rt::StreamHandle, const MoESlot*, const int32_t*, const int32_t*,
                    const int32_t*, const float*, float*, uint32_t, uint32_t, uint32_t, uint64_t,
                    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                    const embdev::Q8_1_Lds*);
    void (*down)(rt::StreamHandle, const MoESlot*, const int32_t*, const int32_t*, const int32_t*,
                 const float*, const float*, float*, uint64_t, uint32_t, uint32_t, uint32_t,
                 uint32_t, uint32_t, uint32_t, uint32_t, const embdev::Q8_1_Lds*);
};

const MoeDispatch& moe_dispatch(GgmlType t) {
    static const MoeDispatch table[] = {
#define ROW(TYPE)                                                                                 \
    {&detail::moe_gate_up_decode_type<GgmlType::TYPE>,                                            \
     &detail::moe_down_decode_type<GgmlType::TYPE>}
        ROW(F32), ROW(F16), ROW(BF16), ROW(Q8_0), ROW(IQ4_NL), ROW(NVFP4),
        ROW(Q4_K), ROW(Q5_K), ROW(Q6_K), ROW(IQ4_XS), ROW(F8_E4M3),
        ROW(Q2_0), ROW(IQ2_S), ROW(IQ3_XXS), ROW(IQ3_S),
        ROW(IQ2_XXS), ROW(IQ2_XS), ROW(IQ1_S), ROW(IQ1_M),
#undef ROW
    };
    switch (t) {
    case GgmlType::F32: return table[0];
    case GgmlType::F16: return table[1];
    case GgmlType::BF16: return table[2];
    case GgmlType::Q8_0: return table[3];
    case GgmlType::IQ4_NL: return table[4];
    case GgmlType::NVFP4: return table[5];
    case GgmlType::Q4_K: return table[6];
    case GgmlType::Q5_K: return table[7];
    case GgmlType::Q6_K: return table[8];
    case GgmlType::IQ4_XS: return table[9];
    case GgmlType::F8_E4M3: return table[10];
    case GgmlType::Q2_0: return table[11];
    case GgmlType::IQ2_S: return table[12];
    case GgmlType::IQ3_XXS: return table[13];
    case GgmlType::IQ3_S: return table[14];
    case GgmlType::IQ2_XXS: return table[15];
    case GgmlType::IQ2_XS: return table[16];
    case GgmlType::IQ1_S: return table[17];
    case GgmlType::IQ1_M: return table[18];
    default:
        throw std::runtime_error(std::string("moe: quant type ") + ggml_type_name(t) +
                                 " is not in the Phase-1 kernel set");
    }
}

inline std::pair<uint32_t, uint32_t> lane_split_moe(uint64_t K, uint32_t out_rows, uint32_t grid_x,
                                                    GgmlType t) {
    const uint32_t work =
        (t == GgmlType::F32 || t == GgmlType::F8_E4M3)
            ? uint32_t(K / 4)
            : ((t == GgmlType::F16 || t == GgmlType::BF16)
                   ? uint32_t(K / 8)
                   : ((t == GgmlType::NVFP4) ? uint32_t(K / 64) : uint32_t(K / 32)));
    uint32_t lanes = detail::pow2_floor(work);
    while (lanes < 128u && (lanes * 2u) <= work &&
           uint64_t(grid_x) * ((out_rows + (kWG / lanes) - 1u) / (kWG / lanes)) < 384u) {
        lanes *= 2u;
    }
    return {lanes, kWG / lanes};
}

void moe_validate_dims_split(const char* api, GgmlType exp_gu, GgmlType exp_dn, GgmlType shr_gu,
                             GgmlType shr_dn, uint32_t M, uint32_t E, uint32_t k, uint32_t H,
                             uint32_t F) {
    if (M == 0 || M > kMaxMoeM) {
        throw std::runtime_error(std::string(api) + ": M must be 1..16 (batched decode contract)");
    }
    if (k == 0 || k > kMaxMoeK) throw std::runtime_error(std::string(api) + ": k must be 1..16");
    if (E == 0 || E > kMaxExperts) {
        throw std::runtime_error(std::string(api) + ": E exceeds the plan bitmap budget (4096)");
    }
    if (k > E) throw std::runtime_error(std::string(api) + ": k > E");
    if (H == 0 || F == 0) throw std::runtime_error(std::string(api) + ": zero H or F");
    if (!gemv_supported(exp_gu) || !gemv_supported(exp_dn) ||
        !gemv_supported(shr_gu) || !gemv_supported(shr_dn)) {
        throw std::runtime_error(std::string(api) +
                                 ": expert or shared type not in the Phase-1 kernel set");
    }
    const auto& tegu = ggml_type_info(exp_gu);
    const auto& tedn = ggml_type_info(exp_dn);
    const auto& tsgu = ggml_type_info(shr_gu);
    const auto& tsdn = ggml_type_info(shr_dn);
    if (H % tegu.block_size || F % tedn.block_size || H % tsgu.block_size || F % tsdn.block_size ||
        H % 32 || F % 32) {
        throw std::runtime_error(
            std::string(api) +
            ": H and F must be multiples of gate/up and down block sizes and of 32");
    }
}

void moe_block_run_compute(rt::StreamHandle s, GgmlType exp_gu_type, GgmlType exp_dn_type,
                           GgmlType shr_gu_type, GgmlType shr_dn_type, const MoESlot* slot_tab,
                           const int32_t* ids_i32, const int32_t* u_ids, const int32_t* u_off,
                           const int32_t* u_slots, const int32_t* m_order, const float* x_f32,
                           float* mult, float* gu, float* yslot, embdev::Q8_1_Lds* x_q8,
                           embdev::Q8_1_Lds* gu_q8, float* y_f32, uint32_t M, uint32_t E,
                           uint32_t k, uint32_t H, uint32_t F, uint32_t exp_side_bk) {
    hipStream_t st = static_cast<hipStream_t>(s);
    const uint32_t nslot = M * k;
    auto is_q8 = [](GgmlType t) { return t == GgmlType::Q8_0 || t == GgmlType::NVFP4; };
    const bool exp_gu_q8 = is_q8(exp_gu_type);
    const bool exp_dn_q8 = is_q8(exp_dn_type);
    const bool shr_gu_q8 = is_q8(shr_gu_type);
    const bool shr_dn_q8 = is_q8(shr_dn_type);

    if (exp_gu_type == exp_dn_type && shr_gu_type == shr_dn_type && exp_gu_q8 && shr_gu_q8) {
        if (exp_gu_type == GgmlType::NVFP4 && shr_gu_type == GgmlType::Q8_0) {
            detail::moe_fused_decode_pair<GgmlType::NVFP4, GgmlType::Q8_0>(
                s, slot_tab, ids_i32, u_ids, u_off, u_slots, m_order, x_q8, gu_q8, mult, yslot,
                y_f32, M, E, k, H, F);
        } else if (exp_gu_type == GgmlType::Q8_0 && shr_gu_type == GgmlType::Q8_0) {
            detail::moe_fused_decode_pair<GgmlType::Q8_0, GgmlType::Q8_0>(
                s, slot_tab, ids_i32, u_ids, u_off, u_slots, m_order, x_q8, gu_q8, mult, yslot,
                y_f32, M, E, k, H, F);
        } else if (exp_gu_type == GgmlType::NVFP4 && shr_gu_type == GgmlType::NVFP4) {
            detail::moe_fused_decode_pair<GgmlType::NVFP4, GgmlType::NVFP4>(
                s, slot_tab, ids_i32, u_ids, u_off, u_slots, m_order, x_q8, gu_q8, mult, yslot,
                y_f32, M, E, k, H, F);
        } else {
            detail::moe_fused_decode_pair<GgmlType::Q8_0, GgmlType::NVFP4>(
                s, slot_tab, ids_i32, u_ids, u_off, u_slots, m_order, x_q8, gu_q8, mult, yslot,
                y_f32, M, E, k, H, F);
        }
        return;
    }

    const MoeDispatch& de_gu = moe_dispatch(exp_gu_type);
    const MoeDispatch& de_dn = moe_dispatch(exp_dn_type);
    const MoeDispatch& ds_gu = moe_dispatch(shr_gu_type);
    const MoeDispatch& ds_dn = moe_dispatch(shr_dn_type);

    // gate_up: routed groups 0..nslot-1, then shared group nslot
    {
        auto [lanes, rows] = lane_split_moe(H, F, nslot, exp_gu_type);
        de_gu.gate_up(s, slot_tab, u_ids, u_off, u_slots, x_f32, gu, k, nslot, F, H,
                      exp_side_bk, /*u_base=*/0, nslot, lanes, rows, M,
                      exp_gu_q8 ? x_q8 : nullptr);
    }
    {
        auto [lanes, rows] = lane_split_moe(H, F, 1u, shr_gu_type);
        ds_gu.gate_up(s, slot_tab, u_ids, u_off, u_slots, x_f32, gu, k, nslot, F, H,
                      /*side_bk=*/0, /*u_base=*/nslot, /*grid_x=*/1, lanes, rows, M,
                      shr_gu_q8 ? x_q8 : nullptr);
    }

    if (exp_dn_q8 || shr_dn_q8) {
        const uint32_t gu_b32 = M * (k + 1) * (F / 32);
        k_quant_q8_1<<<dim3((gu_b32 + 31u) / 32u), dim3(kWG), 0, st>>>(gu, gu_q8, gu_b32);
        detail::check_hip_launch(__FILE__, __LINE__, "k_quant_q8_1_gu");
    }

    // down: routed groups 0..nslot-1, then shared group nslot
    {
        auto [lanes, rows] = lane_split_moe(F, H, nslot, exp_dn_type);
        de_dn.down(s, slot_tab, u_ids, u_off, u_slots, gu, mult, yslot, F, H,
                   exp_side_bk, /*u_base=*/0, nslot, lanes, rows, M,
                   exp_dn_q8 ? gu_q8 : nullptr);
    }
    {
        auto [lanes, rows] = lane_split_moe(F, H, 1u, shr_dn_type);
        ds_dn.down(s, slot_tab, u_ids, u_off, u_slots, gu, mult, yslot, F, H,
                   /*side_bk=*/0, /*u_base=*/nslot, /*grid_x=*/1, lanes, rows, M,
                   shr_dn_q8 ? gu_q8 : nullptr);
    }

    k_moe_reduce<<<dim3((H + 63u) / 64u, M), dim3(64), 0, st>>>(slot_tab, ids_i32, yslot, m_order, M,
                                                                k, H, y_f32);
    detail::check_hip_launch(__FILE__, __LINE__, "k_moe_reduce");
}

} // namespace

// ---------------------------------------------------------------------------
// host side
// ---------------------------------------------------------------------------

std::vector<MoESlot> moe_identity_slots_split(
    GgmlType expert_gu_type, GgmlType expert_down_type, uint32_t E, uint32_t F, uint32_t H,
    const void* gate_base, const void* up_base, const void* down_base, const float* side_gate,
    const float* side_up, const float* side_down, GgmlType shared_gu_type,
    GgmlType shared_down_type, const void* shared_gate, const void* shared_up,
    const void* shared_down, const float* shared_side_gate, const float* shared_side_up,
    const float* shared_side_down) {
    (void)shared_gu_type;
    (void)shared_down_type;
    std::vector<MoESlot> out(size_t(E) + 1);
    const auto& tgu = ggml_type_info(expert_gu_type);
    const auto& tdn = ggml_type_info(expert_down_type);
    const uint64_t row_gu = uint64_t(F) * H / tgu.block_size * tgu.type_size; // [F][H] packed
    const uint64_t row_dn = uint64_t(H) * F / tdn.block_size * tdn.type_size; // [H][F] packed
    const uint8_t* g = static_cast<const uint8_t*>(gate_base);
    const uint8_t* u = static_cast<const uint8_t*>(up_base);
    const uint8_t* d = static_cast<const uint8_t*>(down_base);
    for (uint32_t e = 0; e < E; ++e) {
        out[e].gate = g + uint64_t(e) * row_gu;
        out[e].up = u + uint64_t(e) * row_gu;
        out[e].down = d + uint64_t(e) * row_dn;
        out[e].side_gate = side_gate ? side_gate + e : nullptr;
        out[e].side_up = side_up ? side_up + e : nullptr;
        out[e].side_down = side_down ? side_down + e : nullptr;
    }
    out[E].gate = static_cast<const uint8_t*>(shared_gate);
    out[E].up = static_cast<const uint8_t*>(shared_up);
    out[E].down = static_cast<const uint8_t*>(shared_down);
    out[E].side_gate = shared_side_gate;
    out[E].side_up = shared_side_up;
    out[E].side_down = shared_side_down;
    return out;
}

std::vector<MoESlot> moe_identity_slots(GgmlType expert_type, uint32_t E, uint32_t F, uint32_t H,
                                        const void* gate_base, const void* up_base,
                                        const void* down_base, const float* side_gate,
                                        const float* side_up, const float* side_down,
                                        GgmlType shared_type, const void* shared_gate,
                                        const void* shared_up, const void* shared_down,
                                        const float* shared_side_gate, const float* shared_side_up,
                                        const float* shared_side_down) {
    return moe_identity_slots_split(expert_type, expert_type, E, F, H, gate_base, up_base,
                                    down_base, side_gate, side_up, side_down, shared_type,
                                    shared_type, shared_gate, shared_up, shared_down,
                                    shared_side_gate, shared_side_up, shared_side_down);
}

MoEScratchLayout moe_scratch_layout(uint32_t M, uint32_t k, uint32_t H, uint32_t F) {
    MoEScratchLayout L;
    L.plan_bytes = (uint64_t(M) * k + 1 + uint64_t(M) * k + 2 + uint64_t(M) * k + M +
                    uint64_t(M) * k) * 4;
    L.plan_off = 0;
    L.mult_bytes = uint64_t(M) * (k + 1) * 4;
    L.mult_off = L.plan_off + L.plan_bytes;
    L.gu_bytes = uint64_t(M) * (k + 1) * F * 4;
    L.gu_off = L.mult_off + L.mult_bytes;
    L.yslot_bytes = uint64_t(M) * (k + 1) * H * 4;
    L.yslot_off = L.gu_off + L.gu_bytes;
    auto align16 = [](uint64_t v) -> uint64_t { return (v + 15ull) & ~15ull; };
    L.xq8_off = align16(L.yslot_off + L.yslot_bytes);
    L.xq8_bytes = uint64_t(M) * (H / 32) * sizeof(embdev::Q8_1_Lds);
    L.guq8_off = align16(L.xq8_off + L.xq8_bytes);
    L.guq8_bytes = uint64_t(M) * (k + 1) * (F / 32) * sizeof(embdev::Q8_1_Lds);
    L.total_bytes = align16(L.guq8_off + L.guq8_bytes);
    return L;
}

void moe_block_split(rt::Device&, rt::StreamHandle s, GgmlType expert_gu_type,
                     GgmlType expert_down_type, GgmlType shared_gu_type,
                     GgmlType shared_down_type, const void* slots, const void* ids,
                     const void* weights, const void* x, const void* w_sg_bf16, void* y,
                     void* scratch, uint32_t M, uint32_t E, uint32_t k, uint32_t H, uint32_t F,
                     uint32_t expert_side_bk) {
    if (slots == nullptr || ids == nullptr || weights == nullptr || x == nullptr ||
        w_sg_bf16 == nullptr || y == nullptr || scratch == nullptr) {
        throw std::runtime_error("moe_block_split: null pointer argument");
    }
    moe_validate_dims_split("moe_block_split", expert_gu_type, expert_down_type, shared_gu_type,
                            shared_down_type, M, E, k, H, F);

    const MoEScratchLayout L = moe_scratch_layout(M, k, H, F);
    auto* base = static_cast<uint8_t*>(scratch);
    const uint32_t nslot = M * k;
    int32_t* u_ids = reinterpret_cast<int32_t*>(base + L.plan_off);
    int32_t* u_off = reinterpret_cast<int32_t*>(base + L.plan_off + (uint64_t(nslot) + 1) * 4);
    int32_t* u_slots =
        reinterpret_cast<int32_t*>(base + L.plan_off + (uint64_t(nslot) + 1 + uint64_t(nslot) + 2) * 4);
    int32_t* m_order = reinterpret_cast<int32_t*>(base + L.plan_off +
                                                  (uint64_t(nslot) + 1 + uint64_t(nslot) + 2 +
                                                   uint64_t(nslot) + M) * 4);
    float* mult = reinterpret_cast<float*>(base + L.mult_off);
    float* gu = reinterpret_cast<float*>(base + L.gu_off);
    float* yslot = reinterpret_cast<float*>(base + L.yslot_off);
    embdev::Q8_1_Lds* x_q8 = reinterpret_cast<embdev::Q8_1_Lds*>(base + L.xq8_off);
    embdev::Q8_1_Lds* gu_q8 = reinterpret_cast<embdev::Q8_1_Lds*>(base + L.guq8_off);

    hipStream_t st = static_cast<hipStream_t>(s);
    const bool exp_q8 = (expert_gu_type == GgmlType::Q8_0 || expert_gu_type == GgmlType::NVFP4);
    const bool shr_q8 = (shared_gu_type == GgmlType::Q8_0 || shared_gu_type == GgmlType::NVFP4);
    const uint32_t x_b32 = (exp_q8 || shr_q8) ? (M * (H / 32u)) : 0u;
    const uint32_t n_x_q8_wgs = (exp_q8 || shr_q8) ? ((x_b32 + 31u) / 32u) : 0u;

    k_moe_prep_fused<<<dim3(1u + M + n_x_q8_wgs), dim3(kWG), 0, st>>>(
        static_cast<const int32_t*>(ids), static_cast<const float*>(weights),
        static_cast<const uint16_t*>(w_sg_bf16), static_cast<const float*>(x),
        M, k, E, H, x_b32, u_ids, u_off, u_slots, m_order, mult, x_q8);
    detail::check_hip_launch(__FILE__, __LINE__, "k_moe_prep_fused");

    moe_block_run_compute(s, expert_gu_type, expert_down_type, shared_gu_type, shared_down_type,
                          static_cast<const MoESlot*>(slots), static_cast<const int32_t*>(ids),
                          u_ids, u_off, u_slots, m_order, static_cast<const float*>(x), mult, gu,
                          yslot, x_q8, gu_q8, static_cast<float*>(y), M, E, k, H, F,
                          expert_side_bk);
}

void moe_block(rt::Device& d, rt::StreamHandle s, GgmlType expert_type, GgmlType shared_type,
               const void* slots, const void* ids, const void* weights, const void* x,
               const void* w_sg_bf16, void* y, void* scratch, uint32_t M, uint32_t E, uint32_t k,
               uint32_t H, uint32_t F) {
    moe_block_split(d, s, expert_type, expert_type, shared_type, shared_type, slots, ids, weights,
                    x, w_sg_bf16, y, scratch, M, E, k, H, F);
}

void moe_block_from_logits_split(rt::Device& d, rt::StreamHandle s, GgmlType expert_gu_type,
                                 GgmlType expert_down_type, GgmlType shared_gu_type,
                                 GgmlType shared_down_type, const void* slots, const void* logits,
                                 void* ids_out, void* weights_out, const void* x,
                                 const void* w_sg_bf16, void* y, void* scratch, uint32_t M,
                                 uint32_t E, uint32_t k, uint32_t H, uint32_t F,
                                 uint32_t expert_side_bk) {
    if (slots == nullptr || logits == nullptr || ids_out == nullptr || x == nullptr ||
        w_sg_bf16 == nullptr || y == nullptr || scratch == nullptr) {
        throw std::runtime_error("moe_block_from_logits_split: null pointer argument");
    }
    moe_validate_dims_split("moe_block_from_logits_split", expert_gu_type, expert_down_type,
                            shared_gu_type, shared_down_type, M, E, k, H, F);

    const MoEScratchLayout L = moe_scratch_layout(M, k, H, F);
    auto* base = static_cast<uint8_t*>(scratch);
    const uint32_t nslot = M * k;
    int32_t* u_ids = reinterpret_cast<int32_t*>(base + L.plan_off);
    int32_t* u_off = reinterpret_cast<int32_t*>(base + L.plan_off + (uint64_t(nslot) + 1) * 4);
    int32_t* u_slots =
        reinterpret_cast<int32_t*>(base + L.plan_off + (uint64_t(nslot) + 1 + uint64_t(nslot) + 2) * 4);
    int32_t* m_order = reinterpret_cast<int32_t*>(base + L.plan_off +
                                                  (uint64_t(nslot) + 1 + uint64_t(nslot) + 2 +
                                                   uint64_t(nslot) + M) * 4);
    float* mult = reinterpret_cast<float*>(base + L.mult_off);
    float* gu = reinterpret_cast<float*>(base + L.gu_off);
    float* yslot = reinterpret_cast<float*>(base + L.yslot_off);
    embdev::Q8_1_Lds* x_q8 = reinterpret_cast<embdev::Q8_1_Lds*>(base + L.xq8_off);
    embdev::Q8_1_Lds* gu_q8 = reinterpret_cast<embdev::Q8_1_Lds*>(base + L.guq8_off);

    hipStream_t st = static_cast<hipStream_t>(s);
    const bool exp_q8 = (expert_gu_type == GgmlType::Q8_0 || expert_gu_type == GgmlType::NVFP4);
    const bool shr_q8 = (shared_gu_type == GgmlType::Q8_0 || shared_gu_type == GgmlType::NVFP4);
    const uint32_t x_b32 = (exp_q8 || shr_q8) ? (M * (H / 32u)) : 0u;
    const uint32_t n_x_q8_wgs = (exp_q8 || shr_q8) ? ((x_b32 + 31u) / 32u) : 0u;

    if (E <= 256u) {
        k_router_select_moe_prep_fused<1u><<<dim3(1u + M + n_x_q8_wgs), dim3(kWG), 0, st>>>(
            static_cast<const float*>(logits), static_cast<int32_t*>(ids_out),
            static_cast<float*>(weights_out), static_cast<const uint16_t*>(w_sg_bf16),
            static_cast<const float*>(x), M, k, E, H, x_b32, u_ids, u_off, u_slots, m_order, mult,
            x_q8);
        detail::check_hip_launch(__FILE__, __LINE__, "k_router_select_moe_prep_fused<1>");
    } else if (E <= 512u) {
        k_router_select_moe_prep_fused<2u><<<dim3(1u + M + n_x_q8_wgs), dim3(kWG), 0, st>>>(
            static_cast<const float*>(logits), static_cast<int32_t*>(ids_out),
            static_cast<float*>(weights_out), static_cast<const uint16_t*>(w_sg_bf16),
            static_cast<const float*>(x), M, k, E, H, x_b32, u_ids, u_off, u_slots, m_order, mult,
            x_q8);
        detail::check_hip_launch(__FILE__, __LINE__, "k_router_select_moe_prep_fused<2>");
    } else {
        void* w_dst = (weights_out != nullptr) ? weights_out : static_cast<void*>(mult);
        router_select(d, s, logits, ids_out, w_dst, M, E, k);
        k_moe_prep_fused<<<dim3(1u + M + n_x_q8_wgs), dim3(kWG), 0, st>>>(
            static_cast<const int32_t*>(ids_out), static_cast<const float*>(w_dst),
            static_cast<const uint16_t*>(w_sg_bf16), static_cast<const float*>(x),
            M, k, E, H, x_b32, u_ids, u_off, u_slots, m_order, mult, x_q8);
        detail::check_hip_launch(__FILE__, __LINE__, "k_moe_prep_fused_fallback");
    }

    moe_block_run_compute(s, expert_gu_type, expert_down_type, shared_gu_type, shared_down_type,
                          static_cast<const MoESlot*>(slots), static_cast<const int32_t*>(ids_out),
                          u_ids, u_off, u_slots, m_order, static_cast<const float*>(x), mult, gu,
                          yslot, x_q8, gu_q8, static_cast<float*>(y), M, E, k, H, F,
                          expert_side_bk);
}

void moe_block_from_logits(rt::Device& d, rt::StreamHandle s, GgmlType expert_type,
                           GgmlType shared_type, const void* slots, const void* logits,
                           void* ids_out, void* weights_out, const void* x, const void* w_sg_bf16,
                           void* y, void* scratch, uint32_t M, uint32_t E, uint32_t k, uint32_t H,
                           uint32_t F) {
    moe_block_from_logits_split(d, s, expert_type, expert_type, shared_type, shared_type, slots,
                                logits, ids_out, weights_out, x, w_sg_bf16, y, scratch, M, E, k, H,
                                F);
}

} // namespace ember::kern
