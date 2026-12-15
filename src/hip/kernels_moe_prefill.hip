// ember — sync-free grouped MoE prefill kernels + host dispatcher (P3c-1).
//
// Layout of one call (all on the caller's stream, ZERO hipStreamSynchronize,
// ZERO D2H readbacks):
//   zero counts -> count slots per expert -> parallel block prefix sum ->
//   scatter slot ids -> parallel per-token morder/mult + parallel block-scan
//   big/small expert partition
//   big experts:   device-guarded grouped WMMA (gate, up, vec4 SiLU*up, down)
//   small experts: device-guarded register-resident moe_block (excess WGs see
//                  small_off[u] == small_off[u+1] and exit immediately)
//   shared expert: device-slot WMMA (T >= 16) or device-slot exact FP32 (T < 16),
//                  vectorized 128-bit sigmoid gate
//   reduce:        vectorized float4 ascending-expert-id sum + shared output.
#include "ember/kernels_moe_prefill.h"

#include "gemm_core.h"
#include "gemv_core.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ember::kern {

namespace {

namespace embdev = ::ember::dev;
using detail::GemmWork;
using detail::kMoeGemmBM;
using detail::kPfDown;
using detail::kPfGate;
using detail::kPfUp;

constexpr uint32_t kPfThreads = 256;
constexpr uint32_t kPfMaxExperts = 4096;

inline uint64_t align16(uint64_t v) { return (v + 15u) & ~uint64_t(15u); }

__device__ __forceinline__ bool is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

__device__ __forceinline__ float wave_sum32(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ int32_t wave_inc_scan(int32_t v, uint32_t lane) {
#pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1) {
        const int32_t y = __shfl_up(v, int(d), 32);
        if (lane >= d) v += y;
    }
    return v;
}

// ---------------------------------------------------------------------------
// Workspace layout
// ---------------------------------------------------------------------------
struct PfLayout {
    uint64_t cnt_off, cur_off, off_off, tok_off, inv_tok_off, morder_off;
    uint64_t small_ids_off, small_off_off, small_tok_off;
    uint64_t work64_off, work16_off, ns_off;
    uint64_t sh_id_off, sh_off_off, sh_tok_off, sh_ones_off;
    uint64_t mult_off, mult_packed_off, sg_off;
    uint64_t x_elm_off, gu_act_off, yslot_off;
    uint64_t sg_gate_off, sg_up_off, sg_down_off;
    uint64_t total;
};

inline PfLayout pf_layout(uint32_t T, uint32_t E, uint32_t k, uint32_t H, uint32_t F) {
    const uint64_t Tk = uint64_t(T) * k;
    const uint64_t max_nb64 =
        (Tk < 17u) ? 0ull : (std::min<uint64_t>(E, Tk / 17u) + Tk / uint64_t(kMoeGemmBM));
    const uint64_t max_nb16 = std::min<uint64_t>(E, Tk);
    const uint64_t max_nsml = std::min<uint64_t>(E, Tk) + Tk / 16ull;
    PfLayout L{};
    uint64_t o = 0;
    auto take = [&o](uint64_t bytes) {
        const uint64_t r = o;
        o = align16(o + (bytes ? bytes : 16));
        return r;
    };
    L.cnt_off = take(4ull * E);
    L.cur_off = take(4ull * E);
    L.off_off = take(4ull * (E + 1));
    L.tok_off = take(4ull * Tk);
    L.inv_tok_off = take(4ull * Tk);
    L.morder_off = take(4ull * Tk);
    L.small_ids_off = take(4ull * std::max<uint64_t>(1ull, max_nsml));
    L.small_off_off = take(4ull * (max_nsml + 1ull));
    L.small_tok_off = take(4ull * Tk);
    L.work64_off = take(16ull * std::max<uint64_t>(1ull, max_nb64));
    // work16 list [0, max_nb16) + work32 list [max_nb16, 2*max_nb16) share one region.
    L.work16_off = take(16ull * 2ull * std::max<uint64_t>(1ull, max_nb16));
    L.ns_off = take(4ull * 4);
    L.sh_id_off = take(4ull * 4);
    L.sh_off_off = take(4ull * 4);
    L.sh_tok_off = take(4ull * 16);
    L.sh_ones_off = take(4ull * 16);
    L.mult_off = take(4ull * Tk);
    L.mult_packed_off = take(4ull * Tk);
    L.sg_off = take(4ull * T);
    L.x_elm_off = take(2ull * uint64_t(T) * H);
    // Keep 4B/elem capacity so F32 exact fallback also fits without changing workspace_bytes API.
    L.gu_act_off = take(4ull * Tk * F);
    L.yslot_off = take(4ull * Tk * H);
    L.sg_gate_off = take(4ull * uint64_t(T) * F);
    L.sg_up_off = take(4ull * uint64_t(T) * F);
    L.sg_down_off = take(4ull * uint64_t(T) * H);
    L.total = o;
    return L;
}

// ---------------------------------------------------------------------------
// Parallel plan kernels (integer atomics only, 100% deterministic)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(kPfThreads)
k_pf_zero(int32_t* __restrict__ cnt, int32_t* __restrict__ cur, uint32_t E) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < E) {
        cnt[i] = 0;
        cur[i] = 0;
    }
}

__global__ void __launch_bounds__(kPfThreads)
k_pf_count(const MoESlot* __restrict__ slots, const int32_t* __restrict__ ids,
           int32_t* __restrict__ cnt, uint32_t nslot) {
    if (uint64_t(blockIdx.x) * blockDim.x >= nslot) return;
    const uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s < nslot) {
        const uint32_t e = uint32_t(ids[s]);
        if (slots[e].gate != nullptr) atomicAdd(&cnt[e], 1);
    }
}

// Parallel 256-thread exclusive prefix scan over E <= 4096 experts.
__global__ void __launch_bounds__(kPfThreads)
k_pf_prefix(const int32_t* __restrict__ cnt, int32_t* __restrict__ off, uint32_t E) {
    __shared__ int32_t s_wsum[8];
    __shared__ int32_t s_woff[8];
    __shared__ int32_t s_tot;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    int32_t running = 0;

    for (uint32_t base = 0u; base < E; base += kPfThreads) {
        const uint32_t e = base + tid;
        const int32_t val = (e < E) ? cnt[e] : 0;
        const int32_t inc = wave_inc_scan(val, lane);
        if (lane == 31u) s_wsum[warp] = inc;
        __syncthreads();
        if (warp == 0u) {
            const int32_t wv = (lane < 8u) ? s_wsum[lane] : 0;
            const int32_t winc = wave_inc_scan(wv, lane);
            if (lane < 8u) s_woff[lane] = winc - wv;
            if (lane == 7u) s_tot = winc;
        }
        __syncthreads();
        if (e < E) off[e] = running + s_woff[warp] + (inc - val);
        running += s_tot;
        __syncthreads();
    }
    if (tid == 0u) off[E] = running;
}

__global__ void __launch_bounds__(kPfThreads)
k_pf_scatter(const MoESlot* __restrict__ slots, const int32_t* __restrict__ ids,
             const float* __restrict__ rw, const int32_t* __restrict__ off,
             int32_t* __restrict__ cur, int32_t* __restrict__ tok, int32_t* __restrict__ inv_tok,
             float* __restrict__ mult_packed, uint32_t nslot) {
    if (uint64_t(blockIdx.x) * blockDim.x >= nslot) return;
    const uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s < nslot) {
        const uint32_t e = uint32_t(ids[s]);
        if (slots[e].gate != nullptr) {
            const int32_t pos = off[e] + atomicAdd(&cur[e], 1);
            tok[uint32_t(pos)] = int32_t(s);
            inv_tok[s] = pos;
            mult_packed[uint32_t(pos)] = rw[s];
        } else {
            inv_tok[s] = -1;
        }
    }
}

// Fused 256-thread block scan building BM=64/BM=32/BM=16 GemmWork lists
// (or the F32 small-expert list) plus per-token mult copy and ascending-expert
// reduce order. morder stores packed row indices when inv_tok != nullptr
// (WMMA path), else token indices (-1 for experts whose gate == nullptr).
__global__ void __launch_bounds__(kPfThreads)
k_pf_partition(const int32_t* __restrict__ off, const int32_t* __restrict__ tok,
               const MoESlot* __restrict__ slots, const int32_t* __restrict__ ids,
               const float* __restrict__ rw, const int32_t* __restrict__ inv_tok,
               float* __restrict__ mult, int32_t* __restrict__ morder,
               GemmWork* __restrict__ work64, GemmWork* __restrict__ work16,
               GemmWork* __restrict__ work32, int32_t* __restrict__ small_ids,
               int32_t* __restrict__ small_off, int32_t* __restrict__ small_tok,
               int32_t* __restrict__ ns_out, int32_t* __restrict__ sh_id,
               int32_t* __restrict__ sh_off, int32_t* __restrict__ sh_tok,
               float* __restrict__ sh_ones, uint32_t T, uint32_t E, uint32_t k,
               uint32_t max_nsml, uint32_t use_packed_wmma) {
    __shared__ int32_t s_wsum[4][8];
    __shared__ int32_t s_woff[4][8];
    __shared__ int32_t s_tot[4];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    int32_t run_n0 = 0;  // nb64 (WMMA) or unused (F32)
    int32_t run_n1 = 0;  // nb16 (WMMA) or nsml (F32)
    int32_t run_n32 = 0; // nb32 (WMMA)
    int32_t run_sp = 0;  // small_tok cursor (F32 only)

    for (uint32_t base = 0u; base < E; base += kPfThreads) {
        const uint32_t e = base + tid;
        const int32_t o0 = (e < E) ? off[e] : 0;
        const int32_t c = (e < E) ? (off[e + 1u] - o0) : 0;

        int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        if (use_packed_wmma) {
            if (c > 0) {
                const int32_t full64 = c / int32_t(kMoeGemmBM);
                const int32_t rem = c - full64 * int32_t(kMoeGemmBM);
                c0 = full64 + ((rem > 32) ? 1 : 0);
                c1 = (rem > 0 && rem <= 16) ? 1 : 0;
                c2 = (rem > 16 && rem <= 32) ? 1 : 0;
            }
        } else {
            c1 = (c > 0) ? ((c + 15) / 16) : 0;
            c3 = (c > 0) ? c : 0;
        }

        const int32_t inc0 = wave_inc_scan(c0, lane);
        const int32_t inc1 = wave_inc_scan(c1, lane);
        const int32_t inc2 = wave_inc_scan(c2, lane);
        const int32_t inc3 = wave_inc_scan(c3, lane);
        if (lane == 31u) {
            s_wsum[0][warp] = inc0;
            s_wsum[1][warp] = inc1;
            s_wsum[2][warp] = inc2;
            s_wsum[3][warp] = inc3;
        }
        __syncthreads();
        if (warp == 0u) {
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                const int32_t wv = (lane < 8u) ? s_wsum[q][lane] : 0;
                const int32_t winc = wave_inc_scan(wv, lane);
                if (lane < 8u) s_woff[q][lane] = winc - wv;
                if (lane == 7u) s_tot[q] = winc;
            }
        }
        __syncthreads();

        if (use_packed_wmma) {
            if (c0 > 0) {
                int32_t p64 = run_n0 + s_woff[0][warp] + (inc0 - c0);
                int32_t t = 0;
                for (int32_t ti = 0; ti < c0; ++ti) {
                    const int32_t nr = (c - t < int32_t(kMoeGemmBM)) ? (c - t) : int32_t(kMoeGemmBM);
                    GemmWork w;
                    w.rows_off = o0 + t;
                    w.nrows = nr;
                    w.expert = int32_t(e);
                    w.rows_div = int32_t(k);
                    work64[uint32_t(p64)] = w;
                    ++p64;
                    t += nr;
                }
            }
            if (c1 > 0) {
                const int32_t p16 = run_n1 + s_woff[1][warp] + (inc1 - c1);
                const int32_t t = c0 * int32_t(kMoeGemmBM);
                GemmWork w;
                w.rows_off = o0 + t;
                w.nrows = c - t;
                w.expert = int32_t(e);
                w.rows_div = int32_t(k);
                work16[uint32_t(p16)] = w;
            }
            if (c2 > 0) {
                const int32_t p32 = run_n32 + s_woff[2][warp] + (inc2 - c2);
                const int32_t t = c0 * int32_t(kMoeGemmBM);
                GemmWork w;
                w.rows_off = o0 + t;
                w.nrows = c - t;
                w.expert = int32_t(e);
                w.rows_div = int32_t(k);
                work32[uint32_t(p32)] = w;
            }
        } else if (c1 != 0) {
            const int32_t ns_pos = run_n1 + s_woff[1][warp] + (inc1 - c1);
            const int32_t sp_pos = run_sp + s_woff[3][warp] + (inc3 - c3);
            for (int32_t ci = 0; ci < c1; ++ci) {
                small_ids[uint32_t(ns_pos + ci)] = int32_t(e);
                small_off[uint32_t(ns_pos + ci)] = sp_pos + ci * 16;
            }
            for (int32_t t = 0; t < c; ++t) {
                small_tok[uint32_t(sp_pos + t)] = tok[uint32_t(o0 + t)];
            }
        }
        run_n0 += s_tot[0];
        run_n1 += s_tot[1];
        run_n32 += s_tot[2];
        run_sp += s_tot[3];
        __syncthreads();
    }

    if (!use_packed_wmma) {
        for (uint32_t u = uint32_t(run_n1) + tid; u <= max_nsml; u += kPfThreads) {
            small_off[u] = run_sp;
        }
    }

    if (tid == 0u) {
        ns_out[0] = run_n0;
        ns_out[1] = run_n1;
        ns_out[2] = run_n32;
    }

    // Per-token mult copy + stable ascending-expert reduce order (fused from k_pf_morder).
    for (uint32_t m = tid; m < T; m += kPfThreads) {
        const uint32_t base = m * k;
        int32_t ord[16];
        for (uint32_t i = 0u; i < k; ++i) {
            mult[base + i] = rw[base + i];
            ord[i] = int32_t(base + i);
        }
        for (uint32_t i = 1u; i < k; ++i) {
            const int32_t sv = ord[i];
            const uint32_t key = uint32_t(ids[sv]);
            int32_t j = int32_t(i) - 1;
            while (j >= 0 && uint32_t(ids[ord[j]]) > key) {
                ord[j + 1] = ord[j];
                --j;
            }
            ord[j + 1] = sv;
        }
        if (inv_tok != nullptr) {
            for (uint32_t r = 0u; r < k; ++r) morder[base + r] = inv_tok[uint32_t(ord[r])];
        } else {
            for (uint32_t r = 0u; r < k; ++r) {
                const int32_t s_idx = ord[r];
                morder[base + r] = (slots[uint32_t(ids[s_idx])].gate != nullptr) ? s_idx : -1;
            }
        }
    }

    // Populate 1-expert device descriptor for small-T (< 16) shared expert.
    if (T < 16u) {
        if (tid == 0u) {
            sh_id[0] = int32_t(E);
            sh_off[0] = 0;
            sh_off[1] = int32_t(T);
        }
        if (tid < T) {
            sh_tok[tid] = int32_t(tid);
            sh_ones[tid] = 1.0f;
        }
    }
}

// Coalesced float4 -> 4x half/bf16 pre-conversion of x[T][H] once per MoE layer.
__global__ void __launch_bounds__(kPfThreads)
k_pf_cvt_x(const float4* __restrict__ x4, uint2* __restrict__ out4, uint64_t n4, uint32_t to_bf16) {
    if (uint64_t(blockIdx.x) * blockDim.x >= n4) return;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const float4 v = x4[i];
        uint2 r;
        if (to_bf16) {
            r.x = detail::pack2_f32<__bf16>(v.x, v.y);
            r.y = detail::pack2_f32<__bf16>(v.z, v.w);
        } else {
            r.x = detail::pack2_f32<_Float16>(v.x, v.y);
            r.y = detail::pack2_f32<_Float16>(v.z, v.w);
        }
        out4[i] = r;
    }
}

// ---------------------------------------------------------------------------
// Vectorized elementwise / sigmoid gate / reduce kernels
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(kPfThreads)
k_pf_silu_vec4(float4* __restrict__ g4, const float4* __restrict__ u4,
               const int32_t* __restrict__ n_work_dev, uint64_t n4) {
    if (uint64_t(blockIdx.x) * blockDim.x >= n4) return;
    if (n_work_dev != nullptr && *n_work_dev == 0) return;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const float4 gv = g4[i];
        const float4 uv = u4[i];
        float4 ov;
        ov.x = embdev::silu_f32(gv.x) * uv.x;
        ov.y = embdev::silu_f32(gv.y) * uv.y;
        ov.z = embdev::silu_f32(gv.z) * uv.z;
        ov.w = embdev::silu_f32(gv.w) * uv.w;
        g4[i] = ov;
    }
}

__global__ void __launch_bounds__(kPfThreads)
k_pf_sg(const uint16_t* __restrict__ w_sg, const float* __restrict__ x, float* __restrict__ sg,
        uint32_t T, uint32_t H) {
    __shared__ float wred[8];
    const uint32_t m = blockIdx.x;
    if (m >= T) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float* xm = x + uint64_t(m) * H;

    float acc = 0.0f;
    if (is_aligned16(w_sg) && is_aligned16(xm) && ((H & 7u) == 0u)) {
        const uint32_t nvec = H >> 3;
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(w_sg);
        const uint8_t* xb = reinterpret_cast<const uint8_t*>(xm);
        for (uint32_t v = tid; v < nvec; v += kPfThreads) {
            const uint4 w = embdev::load_u128_a16<true>(wb + uint64_t(v) * 16u);
            const uint4 x0 = embdev::ld_u128(xb + uint64_t(v) * 32u);
            const uint4 x1 = embdev::ld_u128(xb + uint64_t(v) * 32u + 16u);
            acc = fmaf(embdev::u32_as_f32(w.x << 16), embdev::u32_as_f32(x0.x), acc);
            acc = fmaf(embdev::u32_as_f32(w.x & 0xFFFF0000u), embdev::u32_as_f32(x0.y), acc);
            acc = fmaf(embdev::u32_as_f32(w.y << 16), embdev::u32_as_f32(x0.z), acc);
            acc = fmaf(embdev::u32_as_f32(w.y & 0xFFFF0000u), embdev::u32_as_f32(x0.w), acc);
            acc = fmaf(embdev::u32_as_f32(w.z << 16), embdev::u32_as_f32(x1.x), acc);
            acc = fmaf(embdev::u32_as_f32(w.z & 0xFFFF0000u), embdev::u32_as_f32(x1.y), acc);
            acc = fmaf(embdev::u32_as_f32(w.w << 16), embdev::u32_as_f32(x1.z), acc);
            acc = fmaf(embdev::u32_as_f32(w.w & 0xFFFF0000u), embdev::u32_as_f32(x1.w), acc);
        }
    } else {
        for (uint32_t i = tid; i < H; i += kPfThreads) {
            acc = fmaf(embdev::bf16_to_f32(w_sg[i]), xm[i], acc);
        }
    }

    acc = wave_sum32(acc);
    if (lane == 0u) wred[warp] = acc;
    __syncthreads();
    if (tid == 0u) {
        const float total = (wred[0] + wred[1]) + (wred[2] + wred[3]) +
                            (wred[4] + wred[5]) + (wred[6] + wred[7]);
        sg[m] = embdev::sigmoid_f32(total);
    }
}

template <uint32_t K>
__global__ void __launch_bounds__(kPfThreads)
k_pf_reduce(const float* __restrict__ yslot, const int32_t* __restrict__ morder,
            const float* __restrict__ sg, const float* __restrict__ shared_down, uint32_t T,
            uint32_t H, uint32_t add_shared, uint32_t accum_y, float* __restrict__ y) {
    __shared__ int32_t s_ord[K];
    const uint32_t m = blockIdx.x;
    if (m >= T) return;
    const uint32_t tid = threadIdx.x;
    if (tid < K) s_ord[tid] = morder[m * K + tid];
    __syncthreads();
    int32_t ord[K];
#pragma unroll
    for (uint32_t r = 0u; r < K; ++r) ord[r] = s_ord[r];

    const float sgm = add_shared ? sg[m] : 0.0f;
    if (is_aligned16(y) && ((H & 3u) == 0u)) {
        const uint32_t H4 = H >> 2;
        const float4* ys4 = reinterpret_cast<const float4*>(yslot);
        const float4* sd4 = add_shared
            ? (reinterpret_cast<const float4*>(shared_down) + uint64_t(m) * H4)
            : nullptr;
        float4* y4 = reinterpret_cast<float4*>(y) + uint64_t(m) * H4;
        for (uint32_t h4 = tid; h4 < H4; h4 += kPfThreads) {
            float4 s = accum_y ? y4[h4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (uint32_t r = 0u; r < K; ++r) {
                const int32_t idx = ord[r];
                if (idx >= 0) {
                    const float4 v = ys4[uint64_t(uint32_t(idx)) * H4 + h4];
                    s.x += v.x;
                    s.y += v.y;
                    s.z += v.z;
                    s.w += v.w;
                }
            }
            if (add_shared) {
                const float4 sh = sd4[h4];
                s.x += sgm * sh.x;
                s.y += sgm * sh.y;
                s.z += sgm * sh.z;
                s.w += sgm * sh.w;
            }
            y4[h4] = s;
        }
    } else {
        for (uint32_t h = tid; h < H; h += kPfThreads) {
            float s = accum_y ? y[uint64_t(m) * H + h] : 0.0f;
#pragma unroll
            for (uint32_t r = 0u; r < K; ++r) {
                const int32_t idx = ord[r];
                if (idx >= 0) s += yslot[uint64_t(uint32_t(idx)) * H + h];
            }
            if (add_shared) s += sgm * shared_down[uint64_t(m) * H + h];
            y[uint64_t(m) * H + h] = s;
        }
    }
}

inline void launch_pf_reduce(hipStream_t st, uint32_t red_gx, uint32_t k,
                             const float* yslot, const int32_t* morder, const float* sg,
                             const float* shared_down, uint32_t T, uint32_t H,
                             uint32_t add_shared, uint32_t accum_y, float* y) {
#define EMBER_PF_REDUCE_CASE(KV)                                                                   \
    case KV:                                                                                       \
        k_pf_reduce<KV><<<dim3(red_gx), dim3(kPfThreads), 0, st>>>(                                \
            yslot, morder, sg, shared_down, T, H, add_shared, accum_y, y);                         \
        detail::check_hip_launch(__FILE__, __LINE__, "k_pf_reduce");                               \
        break
    switch (k) {
        EMBER_PF_REDUCE_CASE(1u);
        EMBER_PF_REDUCE_CASE(2u);
        EMBER_PF_REDUCE_CASE(3u);
        EMBER_PF_REDUCE_CASE(4u);
        EMBER_PF_REDUCE_CASE(5u);
        EMBER_PF_REDUCE_CASE(6u);
        EMBER_PF_REDUCE_CASE(7u);
        EMBER_PF_REDUCE_CASE(8u);
        EMBER_PF_REDUCE_CASE(9u);
        EMBER_PF_REDUCE_CASE(10u);
        EMBER_PF_REDUCE_CASE(11u);
        EMBER_PF_REDUCE_CASE(12u);
        EMBER_PF_REDUCE_CASE(13u);
        EMBER_PF_REDUCE_CASE(14u);
        EMBER_PF_REDUCE_CASE(15u);
        EMBER_PF_REDUCE_CASE(16u);
    default:
        throw std::runtime_error("moe_prefill: k must be 1..16 for reduce");
    }
#undef EMBER_PF_REDUCE_CASE
}

// ---------------------------------------------------------------------------
// Per-type dispatch (fused packed WMMA for all quantized/half types; exact
// FP32 fallback for F32 synthetic tests)
// ---------------------------------------------------------------------------

using GuFn = void (*)(rt::StreamHandle, const MoESlot*, const GemmWork*, const int32_t*, uint32_t,
                      const GemmWork*, const int32_t*, uint32_t, const int32_t*, const uint16_t*,
                      uint16_t*, uint32_t, uint32_t, uint64_t, uint32_t);
using DownFn = void (*)(rt::StreamHandle, const MoESlot*, const GemmWork*, const int32_t*, uint32_t,
                        const GemmWork*, const int32_t*, uint32_t, const uint16_t*, const float*,
                        float*, uint32_t, uint64_t, uint32_t);
using SmallGuFn = void (*)(rt::StreamHandle, const MoESlot*, const int32_t*, const int32_t*,
                           const int32_t*, const float*, float*, uint32_t, uint32_t, uint32_t,
                           uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
using SmallDnFn = void (*)(rt::StreamHandle, const MoESlot*, const int32_t*, const int32_t*,
                           const int32_t*, const float*, const float*, float*, uint64_t, uint32_t,
                           uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
using SharedGuFn = void (*)(rt::StreamHandle, const MoESlot*, uint32_t, const void*, uint16_t*,
                            uint32_t, uint32_t, uint32_t, uint64_t);
using SharedDnFn = void (*)(rt::StreamHandle, const MoESlot*, uint32_t, const uint16_t*, float*,
                            uint32_t, uint32_t, uint64_t);
using SharedF32Fn = void (*)(rt::StreamHandle, const MoESlot*, uint32_t, int32_t, const void*,
                             float*, uint32_t, uint32_t, uint64_t);

struct PfDispatch {
    GuFn gu_wmma;
    DownFn dn_wmma;
    SmallGuFn small_gu;
    SmallDnFn small_dn;
    SharedGuFn shared_gu;
    SharedDnFn shared_dn;
    SharedF32Fn shared_f32;
};

const PfDispatch& pf_dispatch(GgmlType t) {
    static const PfDispatch table[] = {
#define ROW(TYPE)                                                                                 \
    {&detail::moe_pf_gu_type<GgmlType::TYPE>, &detail::moe_pf_down_type<GgmlType::TYPE>,          \
     &detail::moe_gate_up_type<GgmlType::TYPE>, &detail::moe_down_type<GgmlType::TYPE>,           \
     &detail::moe_pf_shared_gu_type<GgmlType::TYPE>,                                              \
     &detail::moe_pf_shared_down_type<GgmlType::TYPE>,                                            \
     &detail::moe_pf_shared_f32_type<GgmlType::TYPE>}
        ROW(F32), ROW(F16), ROW(BF16), ROW(Q8_0), ROW(IQ4_NL), ROW(NVFP4), ROW(Q4_K),
        ROW(Q5_K), ROW(Q6_K), ROW(IQ4_XS), ROW(F8_E4M3),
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
        throw std::runtime_error(std::string("moe_prefill: quant type ") + ggml_type_name(t) +
                                 " is not in the Phase-1 kernel set");
    }
}

inline std::pair<uint32_t, uint32_t> lane_split(uint64_t K, GgmlType t) {
    const auto& ti = ggml_type_info(t);
    const uint32_t nb = uint32_t(K / ti.block_size);
    const uint32_t lanes = detail::pow2_floor(nb);
    return {lanes, detail::kWG / lanes};
}

struct MoePfSubProf {
    bool enabled = false;
    uint64_t calls = 0, sum_nb64 = 0, sum_nb16 = 0;
    double ms_plan = 0, ms_cvt = 0, ms_gu_wmma = 0, ms_dn_wmma = 0;
    double ms_small_gu = 0, ms_small_dn = 0, ms_shared = 0, ms_reduce = 0;
    hipEvent_t e0 = nullptr, e1 = nullptr;
    MoePfSubProf() {
        const char* e = std::getenv("EMBER_PROFILE_PREFILL_SUB");
        enabled = (e && e[0] != '\0' && std::strcmp(e, "0") != 0);
    }
    ~MoePfSubProf() {
        if (enabled && calls > 0) {
            const double gpu_tot = ms_plan + ms_cvt + ms_gu_wmma + ms_dn_wmma + ms_small_gu +
                                   ms_small_dn + ms_shared + ms_reduce;
            std::fprintf(stderr,
                         "\n[ember-moe-pf-sub] calls=%llu avg_nb64=%.1f avg_nb16=%.1f "
                         "gpu_sum=%.2f s (sync-free)\n"
                         "  plan=%.3f s | cvt_x=%.3f s | gu_silu=%.3f s | down=%.3f s\n"
                         "  small_gu=%.3f s | small_dn=%.3f s | shared=%.3f s | reduce=%.3f s\n",
                         static_cast<unsigned long long>(calls),
                         double(sum_nb64) / double(calls), double(sum_nb16) / double(calls),
                         gpu_tot / 1000.0, ms_plan / 1000.0, ms_cvt / 1000.0, ms_gu_wmma / 1000.0,
                         ms_dn_wmma / 1000.0, ms_small_gu / 1000.0, ms_small_dn / 1000.0,
                         ms_shared / 1000.0, ms_reduce / 1000.0);
        }
        if (e0) (void)hipEventDestroy(e0);
        if (e1) (void)hipEventDestroy(e1);
    }
    void ensure_events() {
        if (!e0) {
            (void)hipEventCreate(&e0);
            (void)hipEventCreate(&e1);
        }
    }
    template <typename Fn>
    void time(hipStream_t stream, double& acc, Fn&& fn) {
        if (!enabled) {
            fn();
            return;
        }
        ensure_events();
        (void)hipEventRecord(e0, stream);
        fn();
        (void)hipEventRecord(e1, stream);
        (void)hipEventSynchronize(e1);
        float ms = 0.0f;
        (void)hipEventElapsedTime(&ms, e0, e1);
        acc += double(ms);
    }
};

} // namespace

// ---------------------------------------------------------------------------
// Host API
// ---------------------------------------------------------------------------

size_t moe_prefill_workspace_bytes(uint32_t T, uint32_t E, uint32_t k, uint32_t H, uint32_t F) {
    if (T == 0 || E == 0 || k == 0 || H == 0 || F == 0) return 0;
    return size_t(pf_layout(T, E, k, H, F).total);
}

void moe_prefill_split_ex(rt::Device&, rt::StreamHandle s, GgmlType expert_gu_type,
                          GgmlType expert_down_type, GgmlType shared_gu_type,
                          GgmlType shared_down_type, const void* slots, const void* ids,
                          const void* weights, const void* x, const void* w_sg_bf16, void* y,
                          void* workspace, size_t workspace_bytes, uint32_t T, uint32_t E,
                          uint32_t k, uint32_t H, uint32_t F, bool run_shared, bool accum_y,
                          uint32_t expert_side_bk) {
    if (slots == nullptr || ids == nullptr || weights == nullptr || x == nullptr ||
        (run_shared && w_sg_bf16 == nullptr) || y == nullptr || workspace == nullptr) {
        throw std::runtime_error("moe_prefill_split: null pointer argument");
    }
    if (T == 0 || T > 8192) throw std::runtime_error("moe_prefill: T must be 1..8192");
    if (E == 0 || E > kPfMaxExperts) throw std::runtime_error("moe_prefill: E must be 1..4096");
    if (k == 0 || k > 16) throw std::runtime_error("moe_prefill: k must be 1..16");
    if (H == 0 || F == 0) throw std::runtime_error("moe_prefill: zero H or F");
    if (!gemm_supported(expert_gu_type) || !gemm_supported(expert_down_type) ||
        !gemm_supported(shared_gu_type) || !gemm_supported(shared_down_type)) {
        throw std::runtime_error("moe_prefill: expert or shared type not in the Phase-1 kernel set");
    }
    {
        const auto& tegu = ggml_type_info(expert_gu_type);
        const auto& tedn = ggml_type_info(expert_down_type);
        const auto& tsgu = ggml_type_info(shared_gu_type);
        const auto& tsdn = ggml_type_info(shared_down_type);
        if (H % tegu.block_size || F % tedn.block_size || H % tsgu.block_size ||
            F % tsdn.block_size || H % 32 || F % 32) {
            throw std::runtime_error(
                "moe_prefill: H and F must be multiples of gate/up and down block sizes and of 32");
        }
    }
    const PfLayout L = pf_layout(T, E, k, H, F);
    if (workspace_bytes < L.total) {
        throw std::runtime_error("moe_prefill: workspace too small (need " +
                                 std::to_string(L.total) + " bytes)");
    }

    auto* base = static_cast<uint8_t*>(workspace);
    auto* cnt = reinterpret_cast<int32_t*>(base + L.cnt_off);
    auto* cur = reinterpret_cast<int32_t*>(base + L.cur_off);
    auto* off = reinterpret_cast<int32_t*>(base + L.off_off);
    auto* tok = reinterpret_cast<int32_t*>(base + L.tok_off);
    auto* inv_tok = reinterpret_cast<int32_t*>(base + L.inv_tok_off);
    auto* morder = reinterpret_cast<int32_t*>(base + L.morder_off);
    auto* small_ids = reinterpret_cast<int32_t*>(base + L.small_ids_off);
    auto* small_off = reinterpret_cast<int32_t*>(base + L.small_off_off);
    auto* small_tok = reinterpret_cast<int32_t*>(base + L.small_tok_off);
    auto* work64 = reinterpret_cast<GemmWork*>(base + L.work64_off);
    auto* work16 = reinterpret_cast<GemmWork*>(base + L.work16_off);
    auto* ns_out = reinterpret_cast<int32_t*>(base + L.ns_off);
    auto* sh_id = reinterpret_cast<int32_t*>(base + L.sh_id_off);
    auto* sh_off = reinterpret_cast<int32_t*>(base + L.sh_off_off);
    auto* sh_tok = reinterpret_cast<int32_t*>(base + L.sh_tok_off);
    auto* sh_ones = reinterpret_cast<float*>(base + L.sh_ones_off);
    auto* mult = reinterpret_cast<float*>(base + L.mult_off);
    auto* mult_packed = reinterpret_cast<float*>(base + L.mult_packed_off);
    auto* sg = reinterpret_cast<float*>(base + L.sg_off);
    auto* x_elm = reinterpret_cast<uint16_t*>(base + L.x_elm_off);
    auto* gu_act_f32 = reinterpret_cast<float*>(base + L.gu_act_off);
    auto* gu_act_u16 = reinterpret_cast<uint16_t*>(base + L.gu_act_off);
    auto* yslot = reinterpret_cast<float*>(base + L.yslot_off);
    auto* sg_gate = reinterpret_cast<float*>(base + L.sg_gate_off);
    auto* sg_act_u16 = reinterpret_cast<uint16_t*>(base + L.sg_gate_off);
    auto* sg_up = reinterpret_cast<float*>(base + L.sg_up_off);
    auto* sg_down = reinterpret_cast<float*>(base + L.sg_down_off);

    static MoePfSubProf sub;
    if (sub.enabled) sub.calls++;

    const hipStream_t st = static_cast<hipStream_t>(s);
    const uint32_t Tk = T * k;
    const uint32_t max_nb64 =
        (Tk < 17u) ? 0u : (std::min<uint32_t>(E, Tk / 17u) + Tk / kMoeGemmBM);
    const uint32_t max_nb16 = std::min<uint32_t>(E, Tk);
    auto* work32 = work16 + max_nb16;
    const uint32_t max_nsml = std::min<uint32_t>(E, Tk) + Tk / 16u;
    const bool use_packed_wmma =
        (expert_gu_type != GgmlType::F32 && expert_down_type != GgmlType::F32);
    const PfDispatch& de_gu = pf_dispatch(expert_gu_type);
    const PfDispatch& de_dn = pf_dispatch(expert_down_type);
    const PfDispatch& ds_gu = pf_dispatch(shared_gu_type);
    const PfDispatch& ds_dn = pf_dispatch(shared_down_type);
    const auto* dev_slots = static_cast<const MoESlot*>(slots);

    sub.time(st, sub.ms_plan, [&]() {
        k_pf_zero<<<dim3((E + kPfThreads - 1u) / kPfThreads), dim3(kPfThreads), 0, st>>>(cnt, cur,
                                                                                         E);
        detail::check_hip_launch(__FILE__, __LINE__, "k_pf_zero");
        const uint32_t tk_gx =
            embdev::rdna4_wave_pad_x((Tk + kPfThreads - 1u) / kPfThreads, 1u, kPfThreads);
        k_pf_count<<<dim3(tk_gx), dim3(kPfThreads), 0, st>>>(
            dev_slots, static_cast<const int32_t*>(ids), cnt, Tk);
        detail::check_hip_launch(__FILE__, __LINE__, "k_pf_count");
        k_pf_prefix<<<dim3(1), dim3(kPfThreads), 0, st>>>(cnt, off, E);
        detail::check_hip_launch(__FILE__, __LINE__, "k_pf_prefix");
        k_pf_scatter<<<dim3(tk_gx), dim3(kPfThreads), 0, st>>>(
            dev_slots, static_cast<const int32_t*>(ids), static_cast<const float*>(weights), off,
            cur, tok, inv_tok, mult_packed, Tk);
        detail::check_hip_launch(__FILE__, __LINE__, "k_pf_scatter");
        k_pf_partition<<<dim3(1), dim3(kPfThreads), 0, st>>>(
            off, tok, dev_slots, static_cast<const int32_t*>(ids),
            static_cast<const float*>(weights), use_packed_wmma ? inv_tok : nullptr, mult, morder,
            work64, work16, work32, small_ids, small_off, small_tok, ns_out, sh_id, sh_off, sh_tok,
            sh_ones, T, E, k, max_nsml, use_packed_wmma ? 1u : 0u);
        detail::check_hip_launch(__FILE__, __LINE__, "k_pf_partition");
    });

    if (sub.enabled) {
        int32_t ns[2] = {0, 0};
        (void)hipMemcpyAsync(ns, ns_out, sizeof(ns), hipMemcpyDeviceToHost, st);
        (void)hipStreamSynchronize(st);
        sub.sum_nb64 += uint64_t(ns[0]);
        sub.sum_nb16 += uint64_t(ns[1]);
    }

    if (use_packed_wmma) {
        const uint32_t x_to_bf16 = (expert_gu_type == GgmlType::BF16) ? 1u : 0u;
        const uint32_t gu_out_bf16 = (expert_down_type == GgmlType::BF16) ? 1u : 0u;
        sub.time(st, sub.ms_cvt, [&]() {
            const uint64_t n4 = (uint64_t(T) * H) >> 2;
            const uint32_t gx = embdev::rdna4_wave_pad_x(
                uint32_t(std::min<uint64_t>(65535ull, (n4 + kPfThreads - 1u) / kPfThreads)), 1u,
                kPfThreads);
            k_pf_cvt_x<<<dim3(gx), dim3(kPfThreads), 0, st>>>(
                static_cast<const float4*>(x), reinterpret_cast<uint2*>(x_elm), n4, x_to_bf16);
            detail::check_hip_launch(__FILE__, __LINE__, "k_pf_cvt_x");
        });
        sub.time(st, sub.ms_gu_wmma, [&]() {
            de_gu.gu_wmma(s, dev_slots, work64, ns_out + 0, max_nb64, work16, ns_out + 1, max_nb16,
                          tok, x_elm, gu_act_u16, gu_out_bf16, F, H, expert_side_bk);
        });
        sub.time(st, sub.ms_dn_wmma, [&]() {
            de_dn.dn_wmma(s, dev_slots, work64, ns_out + 0, max_nb64, work16, ns_out + 1, max_nb16,
                          gu_act_u16, mult_packed, yslot, H, F, expert_side_bk);
        });
    } else if (max_nsml > 0u) {
        // Exact FP32 fallback (for synthetic F32 parity tests; experts chunked to <= 16 tokens)
        sub.time(st, sub.ms_small_gu, [&]() {
            auto [lanes, rows] = lane_split(H, expert_gu_type);
            de_gu.small_gu(s, dev_slots, small_ids, small_off, small_tok,
                           static_cast<const float*>(x), gu_act_f32, k, Tk, F, H, expert_side_bk,
                           /*u_base=*/0u, max_nsml, lanes, rows);
        });
        sub.time(st, sub.ms_small_dn, [&]() {
            auto [lanes, rows] = lane_split(F, expert_down_type);
            de_dn.small_dn(s, dev_slots, small_ids, small_off, small_tok, gu_act_f32, mult, yslot,
                           F, H, expert_side_bk, /*u_base=*/0u, max_nsml, lanes, rows);
        });
    }

    // Shared expert (entry E, device-side slot read, ZERO D2H copy).
    if (run_shared) {
        sub.time(st, sub.ms_shared, [&]() {
            if (T >= 16u && shared_gu_type != GgmlType::F32 && shared_down_type != GgmlType::F32) {
                const uint32_t sh_out_bf16 = (shared_down_type == GgmlType::BF16) ? 1u : 0u;
                ds_gu.shared_gu(s, dev_slots, E, x, sg_act_u16, sh_out_bf16, T, F, H);
                ds_dn.shared_dn(s, dev_slots, E, sg_act_u16, sg_down, T, H, F);
            } else if (T >= 16u && shared_gu_type == GgmlType::F32 &&
                       shared_down_type == GgmlType::F32) {
                ds_gu.shared_f32(s, dev_slots, E, kPfGate, x, sg_gate, T, F, H);
                ds_gu.shared_f32(s, dev_slots, E, kPfUp, x, sg_up, T, F, H);
                const uint64_t n4 = (uint64_t(T) * F) >> 2;
                const uint32_t gx = embdev::rdna4_wave_pad_x(
                    uint32_t(std::min<uint64_t>(65535ull, (n4 + kPfThreads - 1u) / kPfThreads)),
                    1u, kPfThreads);
                k_pf_silu_vec4<<<dim3(gx), dim3(kPfThreads), 0, st>>>(
                    reinterpret_cast<float4*>(sg_gate), reinterpret_cast<const float4*>(sg_up),
                    nullptr, n4);
                detail::check_hip_launch(__FILE__, __LINE__, "k_pf_silu_vec4(shared)");
                ds_dn.shared_f32(s, dev_slots, E, kPfDown, sg_gate, sg_down, T, H, F);
            } else {
                auto [lanes_gu, rows_gu] = lane_split(H, shared_gu_type);
                ds_gu.small_gu(s, dev_slots, sh_id, sh_off, sh_tok, static_cast<const float*>(x),
                               sg_gate, 1u, /*nslot=*/0u, F, H, /*side_bk=*/0u, /*u_base=*/0u,
                               /*grid_x=*/1u, lanes_gu, rows_gu);
                auto [lanes_dn, rows_dn] = lane_split(F, shared_down_type);
                ds_dn.small_dn(s, dev_slots, sh_id, sh_off, sh_tok, sg_gate, sh_ones, sg_down, F, H,
                               /*side_bk=*/0u, /*u_base=*/0u, /*grid_x=*/1u, lanes_dn, rows_dn);
            }
            const uint32_t sg_gx = embdev::rdna4_wave_pad_x(T, 1u, kPfThreads);
            k_pf_sg<<<dim3(sg_gx), dim3(kPfThreads), 0, st>>>(static_cast<const uint16_t*>(w_sg_bf16),
                                                          static_cast<const float*>(x), sg, T, H);
            detail::check_hip_launch(__FILE__, __LINE__, "k_pf_sg");
        });
    }

    sub.time(st, sub.ms_reduce, [&]() {
        const uint32_t red_gx = embdev::rdna4_wave_pad_x(T, 1u, kPfThreads);
        launch_pf_reduce(st, red_gx, k, yslot, morder, sg, sg_down, T, H,
                         run_shared ? 1u : 0u, accum_y ? 1u : 0u, static_cast<float*>(y));
    });
}

void moe_prefill_split(rt::Device& d, rt::StreamHandle s, GgmlType expert_gu_type,
                       GgmlType expert_down_type, GgmlType shared_gu_type,
                       GgmlType shared_down_type, const void* slots, const void* ids,
                       const void* weights, const void* x, const void* w_sg_bf16, void* y,
                       void* workspace, size_t workspace_bytes, uint32_t T, uint32_t E, uint32_t k,
                       uint32_t H, uint32_t F, uint32_t expert_side_bk) {
    moe_prefill_split_ex(d, s, expert_gu_type, expert_down_type, shared_gu_type, shared_down_type,
                         slots, ids, weights, x, w_sg_bf16, y, workspace, workspace_bytes, T, E, k,
                         H, F, /*run_shared=*/true, /*accum_y=*/false, expert_side_bk);
}

void moe_prefill(rt::Device& d, rt::StreamHandle s, GgmlType expert_type, GgmlType shared_type,
                 const void* slots, const void* ids, const void* weights, const void* x,
                 const void* w_sg_bf16, void* y, void* workspace, size_t workspace_bytes,
                 uint32_t T, uint32_t E, uint32_t k, uint32_t H, uint32_t F) {
    moe_prefill_split(d, s, expert_type, expert_type, shared_type, shared_type, slots, ids, weights,
                      x, w_sg_bf16, y, workspace, workspace_bytes, T, E, k, H, F);
}

} // namespace ember::kern
