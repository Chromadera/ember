// ember — PLE GPU layer kernels (P1a, item 5; DESIGN 2.1 PLE / HF
// Qwen4ExpTextPLELayer, modeling_qwen4_exp.py:1179-1251).
//
// The n-gram ROW IDS are hashed on the CPU (PleHasher, validated against
// HF); this file receives the 16 gathered rows per token as fp32 `e` and
// runs the projections, the two grouped norms of the gate path, the
// signed-sqrt gate and the dilated depthwise conv:
//   key  = W_key . e                      [streams*H]
//   val  = W_val . e                      [H]
//   qn   = norm_query(S)   (grouped)      [streams*H]  } k_ple_gate
//   kn   = norm_key(key)   (grouped)      [streams*H]  }
//   g_s  = sign(<kn_s, qn_s>/sqrt(H)) * sqrt(max(|.|, 1e-6))
//   gv   = sigmoid(g_s) * val             [streams*H]
//   nconv = norm_conv(gv)   (grouped)     [rmsnorm_grouped from kernels_norm]
//   out  = gv + silu(w0*x[t-9] + w1*x[t-6] + w2*x[t-3] + w3*x[t])
//   with x = nconv and x[t-i] the 9-token conv state (k = 4, dilation = 3)
//
// Conv weight layout is the GGUF one ({kernel, channels}, row-major), i.e.
// w[k][c] at k*channels + c. The state SHIFTS IN PLACE.
#include "ember/kernels.h"

#include "hip_common.h"

#include <hip/hip_runtime.h>

#include <stdexcept>

namespace ember::kern {

#define EMBER_LAUNCH(kern, grid, block, smem, stream, ...)                           \
    do {                                                                            \
        kern<<<(grid), (block), (smem), (stream)>>>(__VA_ARGS__);                    \
        const hipError_t e_ = hipGetLastError();                                     \
        if (e_ != hipSuccess) {                                                      \
            throw std::runtime_error(std::string("HIP launch error at ") + __FILE__ + \
                                     ":" + std::to_string(__LINE__) + ": " #kern    \
                                     ": " + hipGetErrorString(e_));                 \
        }                                                                           \
    } while (0)

namespace {

namespace embdev = ::ember::dev;

constexpr uint32_t kBlock = 256;
constexpr uint32_t kRedFloats = 1024;

__device__ __forceinline__ float ple_wave_sum32(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float ple_u32_f32(uint32_t bits) {
#ifdef __HIP_DEVICE_COMPILE__
    return __uint_as_float(bits);
#else
    float f;
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
#endif
}

// Fused three-way fixed-order block reduction (bit-identical to three block_sum calls).
__device__ __forceinline__ void ple_block_sum3(float* red, uint32_t tid, float a, float b, float c,
                                               float& oa, float& ob, float& oc) {
    red[tid] = a;
    red[kBlock + tid] = b;
    red[2u * kBlock + tid] = c;
    __syncthreads();
    for (uint32_t s = kBlock >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            red[tid] += red[tid + s];
            red[kBlock + tid] += red[kBlock + tid + s];
            red[2u * kBlock + tid] += red[2u * kBlock + tid + s];
        }
        __syncthreads();
    }
    oa = red[0];
    ob = red[kBlock];
    oc = red[2u * kBlock];
}

// Coalesced wave32-per-row BF16 x F32 projection for PLE key/val:
// 8 waves (256 threads) = 8 output rows per WG, BM tokens batched per WG.
// Streams weight row once with 128-bit loads across all BM tokens (bit-exact across M).
template <uint32_t BM>
__global__ void __launch_bounds__(kBlock)
k_ple_proj_wave(const uint16_t* __restrict__ w, const float* __restrict__ e,
                float* __restrict__ out, uint32_t M, uint32_t N, uint32_t ple) {
    const uint32_t warp = threadIdx.x >> 5;  // 0..7
    const uint32_t lane = threadIdx.x & 31u; // 0..31
    const uint32_t row = blockIdx.x * 8u + warp;
    const uint32_t m0 = blockIdx.y * BM;
    if (row >= N || m0 >= M) return;
    const uint32_t bm = (M - m0 < BM) ? (M - m0) : BM;

    const uint16_t* wr = w + size_t(row) * ple;
    const float* em0 = e + size_t(m0) * ple;
    float acc[BM];
#pragma unroll
    for (uint32_t bi = 0; bi < BM; ++bi) acc[bi] = 0.0f;

    const bool vec_ok =
        ((reinterpret_cast<uintptr_t>(wr) & 15ull) == 0ull) &&
        ((reinterpret_cast<uintptr_t>(em0) & 15ull) == 0ull) && ((ple & 7u) == 0u);
    if (vec_ok) {
        const uint32_t nvec = ple >> 3;
        for (uint32_t v = lane; v < nvec; v += 32u) {
            const uint32_t k0 = v << 3;
            const uint4 raw = *reinterpret_cast<const uint4*>(wr + k0);
            const float w0 = ple_u32_f32(raw.x << 16);
            const float w1 = ple_u32_f32(raw.x & 0xFFFF0000u);
            const float w2 = ple_u32_f32(raw.y << 16);
            const float w3 = ple_u32_f32(raw.y & 0xFFFF0000u);
            const float w4 = ple_u32_f32(raw.z << 16);
            const float w5 = ple_u32_f32(raw.z & 0xFFFF0000u);
            const float w6 = ple_u32_f32(raw.w << 16);
            const float w7 = ple_u32_f32(raw.w & 0xFFFF0000u);
#pragma unroll
            for (uint32_t bi = 0; bi < BM; ++bi) {
                if (bi < bm) {
                    const float* xp = em0 + size_t(bi) * ple + k0;
                    const float4 x0 = *reinterpret_cast<const float4*>(xp);
                    const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
                    float a = 0.0f;
                    a = fmaf(w0, x0.x, a);
                    a = fmaf(w1, x0.y, a);
                    a = fmaf(w2, x0.z, a);
                    a = fmaf(w3, x0.w, a);
                    a = fmaf(w4, x1.x, a);
                    a = fmaf(w5, x1.y, a);
                    a = fmaf(w6, x1.z, a);
                    a = fmaf(w7, x1.w, a);
                    acc[bi] += a;
                }
            }
        }
    } else {
        for (uint32_t i = lane; i < ple; i += 32u) {
            const float wv = embdev::bf16_to_f32(wr[i]);
#pragma unroll
            for (uint32_t bi = 0; bi < BM; ++bi) {
                if (bi < bm) acc[bi] = fmaf(wv, em0[size_t(bi) * ple + i], acc[bi]);
            }
        }
    }

#pragma unroll
    for (uint32_t bi = 0; bi < BM; ++bi) acc[bi] = ple_wave_sum32(acc[bi]);
    if (lane == 0u) {
#pragma unroll
        for (uint32_t bi = 0; bi < BM; ++bi) {
            if (bi < bm) out[size_t(m0 + bi) * N + row] = acc[bi];
        }
    }
}

void launch_ple_proj(hipStream_t st, const uint16_t* w, const float* e, float* out, uint32_t M,
                     uint32_t N, uint32_t ple) {
    const uint32_t gx = (N + 7u) / 8u;
    if (M == 1u) {
        EMBER_LAUNCH(k_ple_proj_wave<1u>, dim3(gx, 1u), dim3(kBlock), 0, st, w, e, out, M, N, ple);
    } else if (M <= 4u) {
        EMBER_LAUNCH(k_ple_proj_wave<4u>, dim3(gx, 1u), dim3(kBlock), 0, st, w, e, out, M, N, ple);
    } else if (M <= 8u) {
        EMBER_LAUNCH(k_ple_proj_wave<8u>, dim3(gx, 1u), dim3(kBlock), 0, st, w, e, out, M, N, ple);
    } else {
        const uint32_t gy = (M + 15u) / 16u;
        EMBER_LAUNCH(k_ple_proj_wave<16u>, dim3(gx, gy), dim3(kBlock), 0, st, w, e, out, M, N, ple);
    }
}

// One block per (token, stream): grouped-norm S and key, their dot, the
// signed-sqrt gate, then gv = sigmoid(g) * val.
__global__ void k_ple_gate(const float* __restrict__ S, const float* __restrict__ key,
                           const float* __restrict__ w_norm_query, const float* __restrict__ w_norm_key,
                           const float* __restrict__ val, float* __restrict__ gv, uint32_t M,
                           uint32_t streams, uint32_t H, float eps) {
    __shared__ float red[kRedFloats];
    const uint32_t m = blockIdx.x;
    const uint32_t s = blockIdx.y;
    if (m >= M) return;
    const size_t row = size_t(m) * streams * H + size_t(s) * H;
    const float* Sm = S + row;
    const float* Km = key + row;
    const float* wq = w_norm_query + size_t(s) * H;
    const float* wk = w_norm_key + size_t(s) * H;

    // per-thread partials: sumsq(S), sumsq(key), dot(normS, normK)
    float ssS = 0.0f, ssK = 0.0f, dot = 0.0f;
    for (uint32_t i = threadIdx.x; i < H; i += kBlock) {
        const float q = Sm[i];
        const float k = Km[i];
        ssS += q * q;
        ssK += k * k;
        dot += q * wq[i] * k * wk[i]; // normed pair product (scales applied
                                      // once at the end, below)
    }
    // three fixed-order block sums fused into one reduction tree
    float sumS, sumK, sumDot;
    ple_block_sum3(red, threadIdx.x, ssS, ssK, dot, sumS, sumK, sumDot);
    const float meanS = sumS / float(H);
    const float meanK = sumK / float(H);
    const float dotn = sumDot;

    const float invS = rsqrtf(meanS + eps);
    const float invK = rsqrtf(meanK + eps);
    // g = sign(d) * sqrt(max(|d/sqrt(H)|, 1e-6)); torch.sign(0) == 0, kept
    const float d = dotn * invS * invK / sqrtf(float(H));
    const float mag = fmaxf(fabsf(d), 1e-6f);
    const float g = (d == 0.0f) ? 0.0f : (d > 0.0f ? sqrtf(mag) : -sqrtf(mag));
    const float sg = embdev::sigmoid_f32(g);

    for (uint32_t i = threadIdx.x; i < H; i += kBlock) {
        gv[row + i] = sg * val[size_t(m) * H + i];
    }
}

// One thread per channel: conv over the shifted 9-token state + out.
__global__ void k_ple_conv(const uint16_t* __restrict__ w_conv, const float* __restrict__ gv,
                           const float* __restrict__ nconv, float* __restrict__ state,
                           float* __restrict__ out, uint32_t M, uint32_t streams, uint32_t H,
                           uint32_t kernel, uint32_t dilation, uint32_t state_len) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t H4 = streams * H;
    const uint32_t c = blockIdx.y * kBlock + threadIdx.x;
    if (c >= H4) return;
    float* st = state + size_t(m) * state_len * H4 + c; // [state_len][H4]
    const float x = nconv[size_t(m) * H4 + c];

    // y = sum_k w[k] * x[t - k*dilation]; state[0] is t-9 for k=4 d=3
    float y = 0.0f;
    for (uint32_t k = 0; k < kernel; ++k) {
        const uint32_t back = (kernel - 1 - k) * dilation; // 9, 6, 3, 0
        float xv;
        if (back == 0) {
            xv = x;
        } else {
            xv = st[size_t(state_len - back) * H4]; // st rows are t-9 .. t-1
        }
        y += embdev::bf16_to_f32(w_conv[size_t(k) * H4 + c]) * xv;
    }
    out[size_t(m) * H4 + c] = gv[size_t(m) * H4 + c] + embdev::silu_f32(y);

    // shift the state: [t-9..t-1] -> drop t-9, append x
    for (uint32_t r = 0; r + 1 < state_len; ++r) {
        st[size_t(r) * H4] = st[size_t(r + 1) * H4];
    }
    if (state_len > 0) st[size_t(state_len - 1) * H4] = x;
}

__global__ void k_ple_conv_indexed(const uint16_t* __restrict__ w_conv,
                                   const float* __restrict__ gv,
                                   const float* __restrict__ nconv,
                                   uint8_t* __restrict__ states_base,
                                   const uint32_t* __restrict__ batch_slots,
                                   uint64_t slot_stride_bytes, uint64_t ple_conv_off_bytes,
                                   float* __restrict__ out, uint32_t M, uint32_t streams,
                                   uint32_t H, uint32_t kernel, uint32_t dilation,
                                   uint32_t state_len) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t H4 = streams * H;
    const uint32_t c = blockIdx.y * kBlock + threadIdx.x;
    if (c >= H4) return;
    const uint32_t slot = batch_slots[m];
    float* st = reinterpret_cast<float*>(
        states_base + uint64_t(slot) * slot_stride_bytes + ple_conv_off_bytes) + c;
    const float x = nconv[size_t(m) * H4 + c];

    float y = 0.0f;
    for (uint32_t k = 0; k < kernel; ++k) {
        const uint32_t back = (kernel - 1 - k) * dilation;
        float xv;
        if (back == 0) {
            xv = x;
        } else {
            xv = st[size_t(state_len - back) * H4];
        }
        y += embdev::bf16_to_f32(w_conv[size_t(k) * H4 + c]) * xv;
    }
    out[size_t(m) * H4 + c] = gv[size_t(m) * H4 + c] + embdev::silu_f32(y);

    for (uint32_t r = 0; r + 1 < state_len; ++r) {
        st[size_t(r) * H4] = st[size_t(r + 1) * H4];
    }
    if (state_len > 0) st[size_t(state_len - 1) * H4] = x;
}

// Stage 1 of sequential T-token PLE conv (read-only on `state`):
// Computes out[t][c] = gv[t][c] + silu(sum_k w[k][c] * x[t - (kernel-1-k)*dilation][c]).
__global__ void k_ple_conv_prefill_out(const uint16_t* __restrict__ w_conv,
                                       const float* __restrict__ gv,
                                       const float* __restrict__ nconv,
                                       const float* __restrict__ state, float* __restrict__ out,
                                       uint32_t T, uint32_t H4, uint32_t kernel, uint32_t dilation,
                                       uint32_t state_len) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t c = blockIdx.y * kBlock + threadIdx.x;
    if (c >= H4) return;

    float y = 0.0f;
    for (uint32_t k = 0; k < kernel; ++k) {
        const uint32_t back = (kernel - 1u - k) * dilation;
        float xv;
        if (back <= t) {
            xv = nconv[size_t(t - back) * H4 + c];
        } else {
            // back > t -> read from state[state_len + t - back]
            xv = state[size_t(state_len + t - back) * H4 + c];
        }
        y += embdev::bf16_to_f32(w_conv[size_t(k) * H4 + c]) * xv;
    }
    out[size_t(t) * H4 + c] = gv[size_t(t) * H4 + c] + embdev::silu_f32(y);
}

// Capture-safe multi-slot read-only PLE conv verify over SlotStates.
// Grid: (max_M, ceil(H4/256), B), Block: 256.
__global__ void k_ple_conv_verify_spans(const uint16_t* __restrict__ w_conv,
                                        const float* __restrict__ gv,
                                        const float* __restrict__ nconv,
                                        const uint8_t* __restrict__ states_base,
                                        const PleVerifySpan* __restrict__ spans,
                                        uint64_t slot_stride_bytes, uint64_t ple_conv_off_bytes,
                                        float* __restrict__ out, uint32_t B, uint32_t H4,
                                        uint32_t kernel, uint32_t dilation, uint32_t state_len) {
    const uint32_t b = blockIdx.z;
    if (b >= B) return;
    const PleVerifySpan sp = spans[b];
    const uint32_t t = blockIdx.x;
    if (t >= sp.M) return;
    const uint32_t c = blockIdx.y * kBlock + threadIdx.x;
    if (c >= H4) return;

    const float* state = reinterpret_cast<const float*>(
        states_base + uint64_t(sp.slot) * slot_stride_bytes + ple_conv_off_bytes);
    const size_t base_row = size_t(sp.tok_off);

    float y = 0.0f;
    for (uint32_t k = 0; k < kernel; ++k) {
        const uint32_t back = (kernel - 1u - k) * dilation;
        float xv;
        if (back <= t) {
            xv = nconv[(base_row + t - back) * H4 + c];
        } else {
            xv = state[size_t(state_len + t - back) * H4 + c];
        }
        y += embdev::bf16_to_f32(w_conv[size_t(k) * H4 + c]) * xv;
    }
    const size_t row = (base_row + t) * H4 + c;
    out[row] = gv[row] + embdev::silu_f32(y);
}

// Stage 2 of sequential T-token PLE conv (runs after Stage 1):
// Updates state[0..state_len-1][c] to the last state_len rows of [old_state, nconv[0..T-1]].
__global__ void k_ple_conv_prefill_state(const float* __restrict__ nconv, float* __restrict__ state,
                                         uint32_t T, uint32_t H4, uint32_t state_len) {
    const uint32_t c = blockIdx.x * kBlock + threadIdx.x;
    if (c >= H4) return;

    if (T >= state_len) {
        const float* src = nconv + size_t(T - state_len) * H4 + c;
        for (uint32_t r = 0; r < state_len; ++r) {
            state[size_t(r) * H4 + c] = src[size_t(r) * H4];
        }
    } else {
        // T >= 1: forward in-place shift is safe since source row T+r is not yet overwritten.
        const uint32_t keep = state_len - T;
        for (uint32_t r = 0; r < keep; ++r) {
            state[size_t(r) * H4 + c] = state[size_t(T + r) * H4 + c];
        }
        for (uint32_t r = keep; r < state_len; ++r) {
            state[size_t(r) * H4 + c] = nconv[size_t(r - keep) * H4 + c];
        }
    }
}

} // namespace

void ple_key_proj(rt::Device&, rt::StreamHandle s, const void* w_key_bf16, const void* e,
                  void* key, uint32_t M, uint32_t streams, uint32_t H, uint32_t ple_dim) {
    if (M == 0 || streams == 0 || H == 0 || ple_dim == 0) {
        throw std::runtime_error("ple_key_proj: zero dims");
    }
    launch_ple_proj(static_cast<hipStream_t>(s), static_cast<const uint16_t*>(w_key_bf16),
                    static_cast<const float*>(e), static_cast<float*>(key), M, streams * H,
                    ple_dim);
}

void ple_val_proj(rt::Device&, rt::StreamHandle s, const void* w_val_bf16, const void* e, void* val,
                  uint32_t M, uint32_t H, uint32_t ple_dim) {
    if (M == 0 || H == 0 || ple_dim == 0) throw std::runtime_error("ple_val_proj: zero dims");
    launch_ple_proj(static_cast<hipStream_t>(s), static_cast<const uint16_t*>(w_val_bf16),
                    static_cast<const float*>(e), static_cast<float*>(val), M, H, ple_dim);
}

void ple_gate(rt::Device&, rt::StreamHandle s, const void* S, const void* key,
              const void* w_norm_query, const void* w_norm_key, const void* val, void* gv,
              uint32_t M, uint32_t streams, uint32_t H, float eps) {
    if (M == 0 || streams == 0 || H == 0) throw std::runtime_error("ple_gate: zero dims");
    EMBER_LAUNCH(k_ple_gate, dim3(M, streams), dim3(kBlock), 0,
                                 static_cast<hipStream_t>(s), (const float*)S,
                                 (const float*)key, (const float*)w_norm_query,
                                 (const float*)w_norm_key, (const float*)val, (float*)gv, M,
                                 streams, H, eps);
}

void ple_conv(rt::Device&, rt::StreamHandle s, const void* w_conv_bf16, const void* gv,
              const void* nconv, void* state, void* out, uint32_t M, uint32_t streams, uint32_t H,
              uint32_t conv_kernel, uint32_t dilation, uint32_t state_len) {
    if (M == 0 || streams == 0 || H == 0 || conv_kernel == 0 || state_len == 0) {
        throw std::runtime_error("ple_conv: zero dims");
    }
    if (conv_kernel < 2 || (conv_kernel - 1) * dilation != state_len) {
        throw std::runtime_error("ple_conv: state_len must be (kernel-1)*dilation");
    }
    const uint32_t H4 = streams * H;
    const uint32_t gy = (H4 + kBlock - 1) / kBlock;
    EMBER_LAUNCH(k_ple_conv, dim3(M, gy), dim3(kBlock), 0,
                                 static_cast<hipStream_t>(s), (const uint16_t*)w_conv_bf16,
                                 (const float*)gv, (const float*)nconv, (float*)state,
                                 (float*)out, M, streams, H, conv_kernel, dilation, state_len);
}

void ple_conv_indexed(rt::Device&, rt::StreamHandle s, const void* w_conv_bf16, const void* gv,
                      const void* nconv, void* states_base, const uint32_t* batch_slots_dev,
                      uint64_t slot_stride_bytes, uint64_t ple_conv_off_bytes, void* out,
                      uint32_t M, uint32_t streams, uint32_t H, uint32_t conv_kernel,
                      uint32_t dilation, uint32_t state_len) {
    if (M == 0 || streams == 0 || H == 0 || conv_kernel == 0 || state_len == 0) {
        throw std::runtime_error("ple_conv_indexed: zero dims");
    }
    if (conv_kernel < 2 || (conv_kernel - 1) * dilation != state_len) {
        throw std::runtime_error("ple_conv_indexed: state_len must be (kernel-1)*dilation");
    }
    if (!states_base || !batch_slots_dev) {
        throw std::runtime_error("ple_conv_indexed: null state/slot pointer");
    }
    const uint32_t H4 = streams * H;
    const uint32_t gy = (H4 + kBlock - 1) / kBlock;
    EMBER_LAUNCH(k_ple_conv_indexed, dim3(M, gy), dim3(kBlock), 0, static_cast<hipStream_t>(s),
                 static_cast<const uint16_t*>(w_conv_bf16), static_cast<const float*>(gv),
                 static_cast<const float*>(nconv), static_cast<uint8_t*>(states_base),
                 batch_slots_dev, slot_stride_bytes, ple_conv_off_bytes, static_cast<float*>(out),
                 M, streams, H, conv_kernel, dilation, state_len);
}

void ple_conv_prefill(rt::Device&, rt::StreamHandle s, const void* w_conv_bf16, const void* gv,
                      const void* nconv, void* state, void* out, uint32_t T, uint32_t streams,
                      uint32_t H, uint32_t conv_kernel, uint32_t dilation, uint32_t state_len) {
    if (T == 0 || streams == 0 || H == 0 || conv_kernel == 0 || state_len == 0) {
        throw std::runtime_error("ple_conv_prefill: zero dims");
    }
    if (conv_kernel < 2 || (conv_kernel - 1) * dilation != state_len) {
        throw std::runtime_error("ple_conv_prefill: state_len must be (kernel-1)*dilation");
    }
    if (state_len > 32u) {
        throw std::runtime_error("ple_conv_prefill: state_len > 32 unsupported");
    }
    const uint32_t H4 = streams * H;
    const uint32_t gy = (H4 + kBlock - 1) / kBlock;
    auto st = static_cast<hipStream_t>(s);
    EMBER_LAUNCH(k_ple_conv_prefill_out, dim3(T, gy), dim3(kBlock), 0, st,
                 (const uint16_t*)w_conv_bf16, (const float*)gv, (const float*)nconv,
                 (const float*)state, (float*)out, T, H4, conv_kernel, dilation, state_len);
    EMBER_LAUNCH(k_ple_conv_prefill_state, dim3(gy), dim3(kBlock), 0, st, (const float*)nconv,
                 (float*)state, T, H4, state_len);
}

void ple_conv_verify_out(rt::Device&, rt::StreamHandle s, const void* w_conv_bf16, const void* gv,
                         const void* nconv, const void* state, void* out, uint32_t T,
                         uint32_t streams, uint32_t H, uint32_t conv_kernel, uint32_t dilation,
                         uint32_t state_len) {
    if (T == 0 || streams == 0 || H == 0 || conv_kernel == 0 || state_len == 0) {
        throw std::runtime_error("ple_conv_verify_out: zero dims");
    }
    if (conv_kernel < 2 || (conv_kernel - 1) * dilation != state_len) {
        throw std::runtime_error("ple_conv_verify_out: state_len must be (kernel-1)*dilation");
    }
    const uint32_t H4 = streams * H;
    const uint32_t gy = (H4 + kBlock - 1) / kBlock;
    EMBER_LAUNCH(k_ple_conv_prefill_out, dim3(T, gy), dim3(kBlock), 0, static_cast<hipStream_t>(s),
                 (const uint16_t*)w_conv_bf16, (const float*)gv, (const float*)nconv,
                 (const float*)state, (float*)out, T, H4, conv_kernel, dilation, state_len);
}

void ple_conv_verify_spans(rt::Device&, rt::StreamHandle s, const void* w_conv_bf16,
                           const void* gv, const void* nconv, const void* states_base,
                           const PleVerifySpan* spans_dev, uint64_t slot_stride_bytes,
                           uint64_t ple_conv_off_bytes, void* out, uint32_t B, uint32_t max_M,
                           uint32_t streams, uint32_t H, uint32_t conv_kernel, uint32_t dilation,
                           uint32_t state_len) {
    if (B == 0 || max_M == 0 || streams == 0 || H == 0 || conv_kernel == 0 || state_len == 0) {
        throw std::runtime_error("ple_conv_verify_spans: zero dims");
    }
    if (conv_kernel < 2 || (conv_kernel - 1) * dilation != state_len) {
        throw std::runtime_error("ple_conv_verify_spans: state_len must be (kernel-1)*dilation");
    }
    if (!states_base || !spans_dev) {
        throw std::runtime_error("ple_conv_verify_spans: null state/spans pointer");
    }
    const uint32_t H4 = streams * H;
    const uint32_t gy = (H4 + kBlock - 1) / kBlock;
    EMBER_LAUNCH(k_ple_conv_verify_spans, dim3(max_M, gy, B), dim3(kBlock), 0,
                 static_cast<hipStream_t>(s), static_cast<const uint16_t*>(w_conv_bf16),
                 static_cast<const float*>(gv), static_cast<const float*>(nconv),
                 static_cast<const uint8_t*>(states_base), spans_dev, slot_stride_bytes,
                 ple_conv_off_bytes, static_cast<float*>(out), B, H4, conv_kernel, dilation,
                 state_len);
}

void ple_conv_state_advance(rt::Device&, rt::StreamHandle s, const void* nconv, void* state,
                            uint32_t T, uint32_t streams, uint32_t H, uint32_t state_len) {
    if (T == 0) return;
    if (streams == 0 || H == 0 || state_len == 0) {
        throw std::runtime_error("ple_conv_state_advance: zero dims");
    }
    if (state_len > 32u) {
        throw std::runtime_error("ple_conv_state_advance: state_len > 32 unsupported");
    }
    const uint32_t H4 = streams * H;
    const uint32_t gy = (H4 + kBlock - 1) / kBlock;
    EMBER_LAUNCH(k_ple_conv_prefill_state, dim3(gy), dim3(kBlock), 0, static_cast<hipStream_t>(s),
                 (const float*)nconv, (float*)state, T, H4, state_len);
}

} // namespace ember::kern
