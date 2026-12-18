// ember — small HIP utility kernels for the decode engine.
#include "engine_internal.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ember::detail {

namespace {

constexpr uint32_t kBlock = 256;

#define EMBER_ENG_CHECK(expr)                                                         \
    do {                                                                              \
        const hipError_t e_ = (expr);                                                 \
        if (e_ != hipSuccess) {                                                       \
            throw std::runtime_error(std::string("HIP error at ") + __FILE__ + ":" +  \
                                     std::to_string(__LINE__) + ": " +                \
                                     hipGetErrorString(e_));                          \
        }                                                                             \
    } while (0)

#define EMBER_ENG_LAUNCH(kern, grid, block, smem, stream, ...)                        \
    do {                                                                              \
        kern<<<(grid), (block), (smem), (stream)>>>(__VA_ARGS__);                     \
        const hipError_t e_ = hipGetLastError();                                      \
        if (e_ != hipSuccess) {                                                       \
            throw std::runtime_error(std::string("HIP launch error at ") + __FILE__ + \
                                     ":" + std::to_string(__LINE__) + ": " #kern    \
                                     ": " + hipGetErrorString(e_));                 \
        }                                                                             \
    } while (0)

__global__ void k_add_f32(float* __restrict__ dst, const float* __restrict__ src, uint64_t count) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) dst[i] += src[i];
}

__global__ void k_f32_to_bf16(uint16_t* __restrict__ dst, const float* __restrict__ src, uint64_t count) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const uint32_t u = __float_as_uint(src[i]);
        const uint32_t r = ((u & 0x7FFFFFFFu) > 0x7F800000u)
                               ? ((u >> 16) | 0x0040u)
                               : ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        dst[i] = uint16_t(r);
    }
}

__global__ void k_bf16_to_f32(float* __restrict__ dst, const uint16_t* __restrict__ src, uint64_t count) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        dst[i] = __uint_as_float(uint32_t(src[i]) << 16);
    }
}

__global__ void k_pack_qsa_idx(const float* __restrict__ q_idx, const float* __restrict__ k_idx,
                               float* __restrict__ out_idx, uint32_t M, uint32_t q_dim,
                               uint32_t k_dim) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t row_dim = q_dim + k_dim;
    float* dst = out_idx + size_t(m) * row_dim;
    const float* qs = q_idx + size_t(m) * q_dim;
    const float* ks = k_idx + size_t(m) * k_dim;
    for (uint32_t i = threadIdx.x; i < row_dim; i += blockDim.x) {
        dst[i] = (i < q_dim) ? qs[i] : ks[i - q_dim];
    }
}

__global__ void k_gather_seen_i32(const int32_t* __restrict__ per_slot_seen,
                                  const uint32_t* __restrict__ batch_slots,
                                  int32_t* __restrict__ out_seen, uint32_t M, uint32_t V) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t slot = batch_slots[m];
    const int32_t* src = per_slot_seen + size_t(slot) * V;
    int32_t* dst = out_seen + size_t(m) * V;
    for (uint32_t i = uint32_t(blockIdx.y) * blockDim.x + threadIdx.x; i < V;
         i += uint32_t(gridDim.y) * blockDim.x) {
        dst[i] = src[i];
    }
}

__global__ void k_update_seen_i32(int32_t* __restrict__ per_slot_seen,
                                  const uint32_t* __restrict__ batch_slots,
                                  const int32_t* __restrict__ out_tokens,
                                  const uint8_t* __restrict__ update_flags, uint32_t M,
                                  uint32_t V) {
    const uint32_t m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    if (!update_flags[m]) return;
    const uint32_t slot = batch_slots[m];
    const int32_t tok = out_tokens[m];
    if (tok >= 0 && uint32_t(tok) < V) {
        per_slot_seen[size_t(slot) * V + uint32_t(tok)] += 1;
    }
}

__global__ void k_mtp_concat_eh(const float* __restrict__ e_norm,
                                const float* __restrict__ h_norm,
                                float* __restrict__ eh_in,
                                uint32_t M, uint32_t hc, uint32_t H) {
    const uint32_t row = blockIdx.x; // 0 .. M*hc - 1
    if (row >= M * hc) return;
    const uint32_t m = row / hc;
    const uint32_t s = row - m * hc;
    const float* em = e_norm + size_t(m) * H;
    const float* hs = h_norm + (size_t(m) * hc + s) * H;
    float* dst = eh_in + size_t(row) * (2u * H);
    for (uint32_t i = threadIdx.x; i < 2u * H; i += blockDim.x) {
        dst[i] = (i < H) ? em[i] : hs[i - H];
    }
}

__global__ void k_gather_rows_f32(const float* __restrict__ src,
                                  const uint32_t* __restrict__ row_idx,
                                  float* __restrict__ dst,
                                  uint32_t count, uint32_t D) {
    const uint32_t i = blockIdx.x;
    if (i >= count) return;
    const float* srow = src + size_t(row_idx[i]) * D;
    float* drow = dst + size_t(i) * D;
    for (uint32_t j = threadIdx.x; j < D; j += blockDim.x) {
        drow[j] = srow[j];
    }
}

__global__ void k_embed_tokens_f32(const float* __restrict__ table,
                                   const int32_t* __restrict__ tokens,
                                   float* __restrict__ dst,
                                   uint32_t count, uint32_t H, uint32_t n_rows) {
    const uint32_t i = blockIdx.x;
    if (i >= count) return;
    const int32_t t = tokens[i];
    const uint32_t r = (t < 0) ? 0u : (uint32_t(t) >= n_rows ? n_rows - 1u : uint32_t(t));
    const float* srow = table + size_t(r) * H;
    float* drow = dst + size_t(i) * H;
    for (uint32_t j = threadIdx.x; j < H; j += blockDim.x) {
        drow[j] = srow[j];
    }
}

__global__ void k_build_verify_embd(const float* __restrict__ tok0_emb,
                                    const float* __restrict__ table,
                                    const int32_t* __restrict__ chain_tokens,
                                    float* __restrict__ dst,
                                    uint32_t B, uint32_t win, uint32_t H, uint32_t hc,
                                    uint32_t n_rows) {
    const uint32_t m = blockIdx.x;
    if (m >= B * win) return;
    const uint32_t b = m / win;
    const uint32_t i = m % win;
    const float* srow = tok0_emb + size_t(b) * H;
    if (i > 0u) {
        const int32_t t = chain_tokens[size_t(i - 1u) * B + b];
        const uint32_t r = (t < 0) ? 0u : (uint32_t(t) >= n_rows ? n_rows - 1u : uint32_t(t));
        srow = table + size_t(r) * H;
    }
    float* drow = dst + size_t(m) * hc * H;
    for (uint32_t j = threadIdx.x; j < H; j += blockDim.x) {
        const float v = srow[j];
        for (uint32_t st = 0; st < hc; ++st) drow[size_t(st) * H + j] = v;
    }
}

__global__ void k_scatter_rows_f32(const float* __restrict__ src,
                                   const uint32_t* __restrict__ row_idx,
                                   float* __restrict__ dst,
                                   uint32_t count, uint32_t D) {
    const uint32_t i = blockIdx.x;
    if (i >= count) return;
    const float* srow = src + size_t(i) * D;
    float* drow = dst + size_t(row_idx[i]) * D;
    for (uint32_t j = threadIdx.x; j < D; j += blockDim.x) {
        drow[j] = srow[j];
    }
}

__global__ void k_increment_seen_list_i32(int32_t* __restrict__ per_slot_seen,
                                          const uint32_t* __restrict__ slots,
                                          const int32_t* __restrict__ tokens,
                                          uint32_t count, uint32_t V) {
    // Sequential single-thread loop: count is tiny (<= max_batch <= 16) and
    // duplicate (slot, tok) pairs inside one speculative round must accumulate cleanly.
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (uint32_t i = 0; i < count; ++i) {
        const int32_t tok = tokens[i];
        if (tok >= 0 && uint32_t(tok) < V) {
            per_slot_seen[size_t(slots[i]) * V + uint32_t(tok)] += 1;
        }
    }
}

__global__ void k_silu_mul_f32(float* __restrict__ dst, const float* __restrict__ gate,
                               const float* __restrict__ up, uint64_t count) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const float g = gate[i];
        const float sig = 1.0f / (1.0f + __expf(-g));
        dst[i] = (g * sig) * up[i];
    }
}

__global__ void k_shexp_gate_add_f32(float* __restrict__ y, const float* __restrict__ shexp_out,
                                     const uint16_t* __restrict__ gate_bf16,
                                     const float* __restrict__ x_mix, uint32_t M, uint32_t H) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const float* xm = x_mix + size_t(m) * H;
    const float* sm = shexp_out + size_t(m) * H;
    float* ym = y + size_t(m) * H;

    float partial = 0.0f;
    for (uint32_t j = threadIdx.x; j < H; j += blockDim.x) {
        const float w = __uint_as_float(uint32_t(gate_bf16[j]) << 16);
        partial += w * xm[j];
    }
    __shared__ float s_red[kBlock / 32];
    for (int off = 16; off > 0; off >>= 1) {
        partial += __shfl_down(partial, off, 32);
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    if (lane == 0u) s_red[warp] = partial;
    __syncthreads();

    __shared__ float s_gate;
    if (warp == 0u) {
        float acc = (lane < (kBlock / 32u)) ? s_red[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down(acc, off, 32);
        }
        if (lane == 0u) {
            s_gate = 1.0f / (1.0f + __expf(-acc));
        }
    }
    __syncthreads();

    const float g = s_gate;
    for (uint32_t j = threadIdx.x; j < H; j += blockDim.x) {
        ym[j] += g * sm[j];
    }
}

__global__ void k_copy_tap_f32(const float* __restrict__ d_mix, float* __restrict__ dst,
                               uint32_t M, uint32_t H, uint32_t T_tap, uint32_t tap_idx) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const float* src = d_mix + size_t(m) * H;
    float* out = dst + (size_t(m) * T_tap + tap_idx) * H;
    for (uint32_t h = threadIdx.x; h < H; h += blockDim.x) {
        out[h] = src[h];
    }
}

__global__ void k_dflash2_fill_mask_rows_f32(float* __restrict__ dst,
                                             const float* __restrict__ mask_embed,
                                             uint32_t B, uint32_t H) {
    const uint32_t row = blockIdx.x + 1u;
    if (row >= B) return;
    float* out = dst + size_t(row) * H;
    for (uint32_t h = threadIdx.x; h < H; h += blockDim.x) {
        out[h] = mask_embed[h];
    }
}

__global__ void __launch_bounds__(256)
k_hybrid_doorbell_ring(HybridDoorbell* __restrict__ db, uint32_t* __restrict__ d_state,
                       const void* __restrict__ slots_dev, uint32_t is_fitq,
                       const int32_t* __restrict__ d_ids, const float* __restrict__ d_weights,
                       const float* __restrict__ d_mix,
                       uint32_t il, uint32_t M, uint32_t k, uint32_t H, uint32_t E) {
    __shared__ uint32_t s_cold_mask;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) s_cold_mask = 0u;
    __syncthreads();

    const uint32_t total_ids = M * k;
    for (uint32_t i = tid; i < total_ids; i += 256u) {
        const int32_t e = d_ids[i];
        if (e >= 0 && uint32_t(e) < E) {
            const bool is_cold = is_fitq
                ? (reinterpret_cast<const kern::FitqMoESlot*>(slots_dev)[e].gu_data == nullptr)
                : (reinterpret_cast<const kern::MoESlot*>(slots_dev)[e].gate == nullptr);
            if (is_cold) {
                const uint32_t m = i / k;
                atomicOr(&s_cold_mask, 1u << m);
            }
        }
    }
    __syncthreads();

    const uint32_t cold_mask = s_cold_mask;
    if (cold_mask == 0u) {
        if (tid == 0u) {
            d_state[1] = 0u;
            d_state[2] = 0u;
        }
        return;
    }

    volatile int32_t* dst_ids = db->ids;
    volatile float* dst_wts = db->weights;
    for (uint32_t i = tid; i < total_ids; i += 256u) {
        dst_ids[i] = d_ids[i];
        dst_wts[i] = d_weights[i];
    }

    const bool vec4_ok = ((H & 3u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(d_mix) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(db->mix) & 15u) == 0u);
    if (vec4_ok) {
        const uint32_t H4 = H >> 2;
        for (uint32_t m = 0u; m < M; ++m) {
            if ((cold_mask & (1u << m)) == 0u) continue;
            const float4* src4 = reinterpret_cast<const float4*>(d_mix + size_t(m) * H);
            float4* dst4 = reinterpret_cast<float4*>(db->mix + size_t(m) * H);
            for (uint32_t i = tid; i < H4; i += 256u) {
                dst4[i] = src4[i];
            }
        }
    } else {
        volatile float* dst_mix = db->mix;
        for (uint32_t m = 0u; m < M; ++m) {
            if ((cold_mask & (1u << m)) == 0u) continue;
            const float* src = d_mix + size_t(m) * H;
            volatile float* dst = dst_mix + size_t(m) * H;
            for (uint32_t i = tid; i < H; i += 256u) {
                dst[i] = src[i];
            }
        }
    }
    // Every wave must flush its stores to system scope before thread 0 rings seq_gpu.
    __threadfence_system();
    __syncthreads();

    if (tid == 0u) {
        const uint32_t next_seq = d_state[0] + 1u;
        d_state[0] = next_seq;
        d_state[1] = next_seq;
        d_state[2] = cold_mask;
        volatile uint32_t* hdr = &db->layer;
        hdr[0] = il;
        hdr[1] = M;
        hdr[2] = k;
        hdr[3] = H;
        hdr[4] = cold_mask;
        __threadfence_system();
        __hip_atomic_store(&db->seq_gpu, next_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ void __launch_bounds__(256)
k_hybrid_doorbell_wait_add(HybridDoorbell* __restrict__ db, const uint32_t* __restrict__ d_state,
                           float* __restrict__ d_y, uint32_t M, uint32_t H) {
    __shared__ uint32_t s_need;
    __shared__ uint32_t s_cold_mask;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        s_need = d_state[1];
        s_cold_mask = d_state[2];
    }
    __syncthreads();

    if (s_need == 0u) return;

    if (tid == 0u) {
        while (__hip_atomic_load(&db->seq_cpu, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < s_need) {
            __builtin_amdgcn_s_sleep(16);
        }
    }
    __syncthreads();
    // Every wave invalidates its L0/L1 view at system scope before reading host y_cold.
    __threadfence_system();

    const uint32_t cold_mask = s_cold_mask;
    const bool vec4_ok = ((H & 3u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(d_y) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(db->y_cold) & 15u) == 0u);
    if (vec4_ok) {
        const uint32_t H4 = H >> 2;
        for (uint32_t m = 0u; m < M; ++m) {
            if ((cold_mask & (1u << m)) == 0u) continue;
            const float4* src4 = reinterpret_cast<const float4*>(db->y_cold + size_t(m) * H);
            float4* dst4 = reinterpret_cast<float4*>(d_y + size_t(m) * H);
            for (uint32_t i = tid; i < H4; i += 256u) {
                const float4 v = src4[i];
                float4 cur = dst4[i];
                cur.x += v.x;
                cur.y += v.y;
                cur.z += v.z;
                cur.w += v.w;
                dst4[i] = cur;
            }
        }
    } else {
        for (uint32_t m = 0u; m < M; ++m) {
            if ((cold_mask & (1u << m)) == 0u) continue;
            const float* src = db->y_cold + size_t(m) * H;
            float* dst = d_y + size_t(m) * H;
            for (uint32_t i = tid; i < H; i += 256u) {
                const float v = __hip_atomic_load(&src[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                dst[i] += v;
            }
        }
    }
}

} // namespace

void hip_zero_async(rt::StreamHandle s, void* dst, uint64_t bytes) {
    if (bytes == 0) return;
    EMBER_ENG_CHECK(hipMemsetAsync(dst, 0, size_t(bytes), static_cast<hipStream_t>(s)));
}

void hip_add_f32(rt::StreamHandle s, float* dst, const float* src, uint64_t count) {
    if (count == 0) return;
    const uint32_t gx = uint32_t((count + kBlock - 1) / kBlock);
    EMBER_ENG_LAUNCH(k_add_f32, dim3(gx), dim3(kBlock), 0, static_cast<hipStream_t>(s),
                     dst, src, count);
}

void hip_f32_to_bf16(rt::StreamHandle s, uint16_t* dst, const float* src, uint64_t count) {
    if (count == 0) return;
    const uint32_t gx = uint32_t((count + kBlock - 1) / kBlock);
    EMBER_ENG_LAUNCH(k_f32_to_bf16, dim3(gx), dim3(kBlock), 0, static_cast<hipStream_t>(s),
                     dst, src, count);
}

void hip_bf16_to_f32(rt::StreamHandle s, float* dst, const uint16_t* src, uint64_t count) {
    if (count == 0) return;
    const uint32_t gx = uint32_t((count + kBlock - 1) / kBlock);
    EMBER_ENG_LAUNCH(k_bf16_to_f32, dim3(gx), dim3(kBlock), 0, static_cast<hipStream_t>(s),
                     dst, src, count);
}

void hip_pack_qsa_idx(rt::StreamHandle s, const float* q_idx, const float* k_idx,
                      float* out_idx, uint32_t M, uint32_t q_dim, uint32_t k_dim) {
    if (M == 0) return;
    EMBER_ENG_LAUNCH(k_pack_qsa_idx, dim3(M), dim3(kBlock), 0, static_cast<hipStream_t>(s),
                     q_idx, k_idx, out_idx, M, q_dim, k_dim);
}

void hip_gather_seen_i32(rt::StreamHandle s, const int32_t* per_slot_seen,
                         const uint32_t* batch_slots_dev, int32_t* out_seen,
                         uint32_t M, uint32_t V) {
    if (M == 0 || V == 0) return;
    const uint32_t gy = std::min<uint32_t>(uint32_t((V + kBlock - 1) / kBlock), 1024u);
    EMBER_ENG_LAUNCH(k_gather_seen_i32, dim3(M, gy), dim3(kBlock), 0, static_cast<hipStream_t>(s),
                     per_slot_seen, batch_slots_dev, out_seen, M, V);
}

void hip_update_seen_i32(rt::StreamHandle s, int32_t* per_slot_seen,
                         const uint32_t* batch_slots_dev, const int32_t* out_tokens_dev,
                         const uint8_t* update_flags_dev, uint32_t M, uint32_t V) {
    if (M == 0 || V == 0) return;
    const uint32_t gx = (M + kBlock - 1) / kBlock;
    EMBER_ENG_LAUNCH(k_update_seen_i32, dim3(gx), dim3(kBlock), 0, static_cast<hipStream_t>(s),
                     per_slot_seen, batch_slots_dev, out_tokens_dev, update_flags_dev, M, V);
}

void hip_mtp_concat_eh(rt::StreamHandle s, const float* e_norm, const float* h_norm,
                       float* eh_in, uint32_t M, uint32_t hc, uint32_t H) {
    if (M == 0 || hc == 0 || H == 0) return;
    EMBER_ENG_LAUNCH(k_mtp_concat_eh, dim3(M * hc), dim3(kBlock), 0, static_cast<hipStream_t>(s),
                     e_norm, h_norm, eh_in, M, hc, H);
}

void hip_gather_rows_f32(rt::StreamHandle s, const float* src, const uint32_t* row_idx_dev,
                         float* dst, uint32_t count, uint32_t D) {
    if (count == 0 || D == 0) return;
    EMBER_ENG_LAUNCH(k_gather_rows_f32, dim3(count), dim3(kBlock), 0, static_cast<hipStream_t>(s),
                     src, row_idx_dev, dst, count, D);
}

void hip_embed_tokens_f32(rt::StreamHandle s, const float* table, const int32_t* tokens_dev,
                          float* dst, uint32_t count, uint32_t H, uint32_t n_rows) {
    if (count == 0 || H == 0 || n_rows == 0) return;
    EMBER_ENG_LAUNCH(k_embed_tokens_f32, dim3(count), dim3(kBlock), 0, static_cast<hipStream_t>(s),
                     table, tokens_dev, dst, count, H, n_rows);
}

void hip_build_verify_embd(rt::StreamHandle s, const float* tok0_emb, const float* table,
                           const int32_t* chain_tokens_dev, float* dst, uint32_t B, uint32_t win,
                           uint32_t H, uint32_t hc, uint32_t n_rows) {
    if (B == 0 || win == 0 || H == 0 || hc == 0 || n_rows == 0) return;
    EMBER_ENG_LAUNCH(k_build_verify_embd, dim3(B * win), dim3(kBlock), 0,
                     static_cast<hipStream_t>(s), tok0_emb, table, chain_tokens_dev, dst, B, win, H,
                     hc, n_rows);
}

void hip_scatter_rows_f32(rt::StreamHandle s, const float* src, const uint32_t* row_idx_dev,
                          float* dst, uint32_t count, uint32_t D) {
    if (count == 0 || D == 0) return;
    EMBER_ENG_LAUNCH(k_scatter_rows_f32, dim3(count), dim3(kBlock), 0, static_cast<hipStream_t>(s),
                     src, row_idx_dev, dst, count, D);
}

void hip_increment_seen_list_i32(rt::StreamHandle s, int32_t* per_slot_seen,
                                 const uint32_t* slots_dev, const int32_t* tokens_dev,
                                 uint32_t count, uint32_t V) {
    if (count == 0 || V == 0) return;
    EMBER_ENG_LAUNCH(k_increment_seen_list_i32, dim3(1), dim3(1), 0, static_cast<hipStream_t>(s),
                     per_slot_seen, slots_dev, tokens_dev, count, V);
}

void hip_silu_mul_f32(rt::StreamHandle s, float* dst, const float* gate, const float* up,
                      uint64_t count) {
    if (count == 0) return;
    const uint32_t gx = uint32_t((count + kBlock - 1) / kBlock);
    EMBER_ENG_LAUNCH(k_silu_mul_f32, dim3(gx), dim3(kBlock), 0, static_cast<hipStream_t>(s),
                     dst, gate, up, count);
}

void hip_shexp_gate_add_f32(rt::StreamHandle s, float* y, const float* shexp_out,
                            const uint16_t* shared_gate_bf16, const float* x_mix,
                            uint32_t M, uint32_t H) {
    if (M == 0 || H == 0) return;
    EMBER_ENG_LAUNCH(k_shexp_gate_add_f32, dim3(M), dim3(kBlock), 0, static_cast<hipStream_t>(s),
                     y, shexp_out, shared_gate_bf16, x_mix, M, H);
}

void hip_copy_tap_f32(rt::StreamHandle s, const float* d_mix, float* dst,
                      uint32_t M, uint32_t H, uint32_t T_tap, uint32_t tap_idx) {
    if (M == 0 || H == 0 || tap_idx >= T_tap) return;
    EMBER_ENG_LAUNCH(k_copy_tap_f32, dim3(M), dim3(kBlock), 0, static_cast<hipStream_t>(s),
                     d_mix, dst, M, H, T_tap, tap_idx);
}

void hip_dflash2_fill_mask_rows_f32(rt::StreamHandle s, float* dst, const float* mask_embed,
                                    uint32_t B, uint32_t H) {
    if (B <= 1u || H == 0) return;
    EMBER_ENG_LAUNCH(k_dflash2_fill_mask_rows_f32, dim3(B - 1u), dim3(kBlock), 0,
                     static_cast<hipStream_t>(s), dst, mask_embed, B, H);
}

void hip_hybrid_doorbell_ring(rt::StreamHandle s, HybridDoorbell* d_db, uint32_t* d_state,
                              const void* slots_dev, bool is_fitq,
                              const int32_t* d_ids, const float* d_weights, const float* d_mix,
                              uint32_t il, uint32_t M, uint32_t k, uint32_t H, uint32_t E) {
    if (M == 0 || k == 0 || H == 0) return;
    EMBER_ENG_LAUNCH(k_hybrid_doorbell_ring, dim3(1), dim3(kBlock), 0,
                     static_cast<hipStream_t>(s), d_db, d_state, slots_dev,
                     is_fitq ? 1u : 0u, d_ids, d_weights, d_mix, il, M, k, H, E);
}

void hip_hybrid_doorbell_wait_add(rt::StreamHandle s, HybridDoorbell* d_db,
                                  const uint32_t* d_state, float* d_y, uint32_t M, uint32_t H) {
    if (M == 0 || H == 0) return;
    EMBER_ENG_LAUNCH(k_hybrid_doorbell_wait_add, dim3(1), dim3(kBlock), 0,
                     static_cast<hipStream_t>(s), d_db, d_state, d_y, M, H);
}

} // namespace ember::detail
