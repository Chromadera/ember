// ember — the GDN core device kernels (P1b-A1; DESIGN 2.1 GDN, 5.4 MTP).
//
// One workgroup = one (slot, V head, 16-column block of the 128x128 state),
// 128 threads = 4 waves (wave32). Thread t owns the 16 state rows [16*(t/16) ..)
// of column (colblock*16 + t%16), kept in registers across the whole token
// loop; 16 consecutive lanes access 64 contiguous bytes per state row (fully
// coalesced, <=95 VGPRs, high occupancy on RDNA 3 & RDNA 4). The state crosses
// workgroups only through the column split, which the recurrent update never
// needs to combine (kv/delta/o are per column).
//
// Work split inside one token (mirrors ref/ember_ref/ops.py
// recurrent_gated_delta_rule exactly):
//   S = e^g . S;  kv = S^T k;  S += k (beta (v - kv));  o = S^T q
// with g = ssm_a[h] . softplus(a + dt_bias[h])  (ssm_a stores -exp(A_log)),
// beta = sigmoid(b), q/k L2-normed per QK head (eps 1e-6, q scaled 1/sqrt
// 128) and the V head's QK head being h mod n_qk (GGUF tiled order).
//
// MTP (DESIGN 5.4): k_gdn_core with verify=1 writes the all-accepted state
// to the second buffer, stashes (k, v, g, beta) + raw conv inputs + the
// pre-step history in the scratch, and leaves S0 + the live conv history
// untouched; k_gdn_commit then rebuilds "advanced by the first c tokens"
// through the SAME gdn_token_update arithmetic (bit-exact vs gdn_step with
// M = c) or copies state1 via vectorized float4 when c = M.
//
// Conv-history ownership (single writer per channel, no races): the v
// channels of head h are written by the tid<16 lanes of each (h, colblock)
// workgroup; the q/k channels of QK head qh only by the (owns_qk, colblock
// 0) workgroup. Every workgroup still COMPUTES the q/k conv of its own QK
// head (heads sharing a QK head do it redundantly) — reads are free of
// ordering hazards, writes are disjoint.
#include "ember/kernels.h"
#include "ember/kernels_gdn.h"

#include "hip_common.h"

#include <hip/hip_runtime.h>

#include <stdexcept>

namespace ember::kern {
namespace embdev = ::ember::dev;

#define EMBER_LAUNCH(kern, grid, block, smem, stream, ...)                            \
    do {                                                                              \
        kern<<<(grid), (block), (smem), (stream)>>>(__VA_ARGS__);                     \
        const hipError_t e_ = hipGetLastError();                                      \
        if (e_ != hipSuccess) {                                                       \
            throw std::runtime_error(std::string("HIP launch error at ") + __FILE__ + \
                                     ":" + std::to_string(__LINE__) + ": " #kern     \
                                     + ": " + hipGetErrorString(e_));                \
        }                                                                             \
    } while (0)

namespace {

constexpr uint32_t kThreads = 128;   // 4 waves (coalesced 16-col x 8-slice layout)
constexpr uint32_t kSlice = 16;      // state rows per thread (8 slices x 16 = 128)
constexpr uint32_t kColBlk = 16;     // state columns per workgroup (64 B coalesced/row)
constexpr uint32_t kColBlocks = 8;   // 128 / 16 (256 WGs for 35B B=1)
constexpr uint32_t kHd = 128;
constexpr uint32_t kConvK = 4;
constexpr uint32_t kPostBlock = 128; // fused gated-norm (0 idle threads) + conv-history advance
constexpr float kQScale = 0.08838834764831845f; // 1/sqrt(128)

__device__ __forceinline__ float softplus_f32(float x) {
    // torch F.softplus default: beta=1, threshold=20.
    return x > 20.0f ? x : log1pf(expf(x));
}

__device__ __forceinline__ float4 load_f4(const float* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
        return *reinterpret_cast<const float4*>(p);
    }
    return make_float4(p[0], p[1], p[2], p[3]);
}

__device__ __forceinline__ float wave_sum32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

// One token's recurrent update on the owning thread's 16-row slice.
// S: the thread's state slice (registers); k_l: LDS, the L2-normed k of the
// QK head (k_l[r] = k row r); eg = expf(g); beta; yv = this column's
// post-conv value. s_kv is workgroup-shared [4][16]; single barrier uniform
// over the whole block, fixed-order tree reduction (deterministic).
__device__ __forceinline__ void gdn_token_update(float* S, const float* __restrict__ k_l,
                                                 float eg, float beta, float yv, uint32_t tid,
                                                 float (*s_kv)[kColBlk]) {
    const uint32_t rs = kSlice * (tid >> 4); // own 16-row slice base (8 slices)
    const uint32_t c = tid & 15u;            // own column within the 16-col block
#pragma unroll
    for (uint32_t j = 0; j < kSlice; ++j) S[j] *= eg;
    float kvp = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kSlice; ++j) kvp += k_l[rs + j] * S[j];
    // Combine the 2 slices resident in each wave32 (lanes 0..15 + lanes 16..31)
    kvp += __shfl_xor(kvp, 16, 32);
    if ((tid & 31u) < kColBlk) {
        s_kv[tid >> 5][c] = kvp;
    }
    __syncthreads();
    // Fixed-order tree over the 4 warps (all 8 threads owning column c share identical yv/beta)
    const float kv = (s_kv[0][c] + s_kv[1][c]) + (s_kv[2][c] + s_kv[3][c]);
    const float dlt = (yv - kv) * beta;
#pragma unroll
    for (uint32_t j = 0; j < kSlice; ++j) S[j] += k_l[rs + j] * dlt;
}

struct CoreArgs {
    const float* qkv_pre;  // [B*M][conv_dim]
    const float* a;        // [B*M][n_v]
    const float* b;        // [B*M][n_v]
    const float* w_conv;   // [conv_dim][4] GGUF stored order (4*c + k)
    const float* ssm_a;    // [n_v]
    const float* dt_bias;  // [n_v]
    float* state;          // step: io; verify: const (S0)
    float* state1;         // verify: out (S1); null in step mode
    float* conv_hist;      // step: io; verify: const
    float* o_raw;          // [B*M][vd] pre-norm output
    float* scratch;        // verify only, per-slot layout GdnScratchLayout
    uint64_t state_stride; // floats between slot records
    uint64_t conv_stride;  // floats between slot records
    uint64_t scratch_stride;
    uint32_t B, M, kd, vd, n_qk, n_v;
    uint32_t conv_dim;
    bool v_grouped;
    uint64_t sc_hist_pre, sc_conv_in, sc_k, sc_v, sc_g, sc_beta; // scratch offsets
    float l2_eps;
    // Device-indexed slot lookup (used by gdn_step_indexed when batch_slots != nullptr,
    // or gdn_step_verify_spans when spans != nullptr)
    uint8_t* states_base;
    const uint32_t* batch_slots;
    const GdnVerifySpan* spans;
    uint64_t slot_stride_bytes;
    uint64_t state_layer_off_bytes;
    uint64_t state1_layer_off_bytes;
    uint64_t conv_layer_off_bytes;
};

// Fast M==1, verify==0 decode kernel: computes conv+L2 norm BEFORE loading state
// slice S[16] so conv/history VGPRs are completely dead before state enters registers.
// Arithmetic and reduction order are bit-identical to k_gdn_core_gen<false>.
__global__ void __launch_bounds__(kThreads)
k_gdn_core_m1(CoreArgs A) {
    const uint32_t s = blockIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t cb = blockIdx.z;
    if (h >= A.n_v || cb >= kColBlocks) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t col_loc = tid & 15u;
    const uint32_t ratio = A.n_v / A.n_qk;
    const uint32_t qh = A.v_grouped ? (h / ratio) : (h % A.n_qk);
    const uint32_t c = cb * kColBlk + col_loc;
    const uint32_t rs = kSlice * (tid >> 4);

    __shared__ float s_q[kThreads], s_k[kThreads];
    __shared__ float s_red[4], s_red2[4];
    __shared__ float s_kv[4][kColBlk], s_o[4][kColBlk];

    const uint32_t ch_q = qh * kHd + tid;
    const uint32_t ch_k = A.kd + qh * kHd + tid;
    const uint32_t ch_v = 2u * A.kd + h * kHd + c;
    const uint32_t cd = A.conv_dim;
    const uint32_t slot = A.batch_slots ? A.batch_slots[s] : s;
    const float* hist = A.batch_slots
        ? reinterpret_cast<const float*>(A.states_base + uint64_t(slot) * A.slot_stride_bytes +
                                         A.conv_layer_off_bytes)
        : (A.conv_hist + s * A.conv_stride);
    const float* xrow = A.qkv_pre + uint64_t(s) * cd;

    const float4 wq = load_f4(A.w_conv + uint64_t(ch_q) * kConvK);
    const float4 wk = load_f4(A.w_conv + uint64_t(ch_k) * kConvK);
    const float4 wv = load_f4(A.w_conv + uint64_t(ch_v) * kConvK);

    const float yq = embdev::silu_f32(wq.x * hist[0 * cd + ch_q] + wq.y * hist[1 * cd + ch_q] +
                                      wq.z * hist[2 * cd + ch_q] + wq.w * xrow[ch_q]);
    const float yk = embdev::silu_f32(wk.x * hist[0 * cd + ch_k] + wk.y * hist[1 * cd + ch_k] +
                                      wk.z * hist[2 * cd + ch_k] + wk.w * xrow[ch_k]);
    const float yv = embdev::silu_f32(wv.x * hist[0 * cd + ch_v] + wv.y * hist[1 * cd + ch_v] +
                                      wv.z * hist[2 * cd + ch_v] + wv.w * xrow[ch_v]);

    // Wave32 shuffle + 4-float LDS L2 norm (1 barrier instead of 7)
    const float yq2 = wave_sum32(yq * yq);
    const float yk2 = wave_sum32(yk * yk);
    if (lane == 0u) {
        s_red[warp] = yq2;
        s_red2[warp] = yk2;
    }
    __syncthreads();
    const float sum_q = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
    const float sum_k = (s_red2[0] + s_red2[1]) + (s_red2[2] + s_red2[3]);
    s_q[tid] = (yq * rsqrtf(sum_q + A.l2_eps)) * kQScale;
    s_k[tid] = yk * rsqrtf(sum_k + A.l2_eps);

    // Load state slice while s_q/s_k are committed; single barrier synchronizes s_q/s_k reads.
    float* st_base = A.batch_slots
        ? reinterpret_cast<float*>(A.states_base + uint64_t(slot) * A.slot_stride_bytes +
                                   A.state_layer_off_bytes)
        : (A.state + s * A.state_stride);
    float* st_ptr = st_base + (uint64_t(h) * kHd + rs) * kHd + c;
    float S[kSlice];
#pragma unroll
    for (uint32_t j = 0; j < kSlice; ++j) S[j] = st_ptr[uint64_t(j) * kHd];

    const float g_t = A.ssm_a[h] * softplus_f32(A.a[uint64_t(s) * A.n_v + h] + A.dt_bias[h]);
    const float beta_t = embdev::sigmoid_f32(A.b[uint64_t(s) * A.n_v + h]);
    const float eg = expf(g_t);
    __syncthreads();

    gdn_token_update(S, s_k, eg, beta_t, yv, tid, s_kv);

    float op = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kSlice; ++j) op += s_q[rs + j] * S[j];
    op += __shfl_xor(op, 16, 32);
    if (lane < kColBlk) {
        s_o[warp][col_loc] = op;
    }
    __syncthreads();
    if (tid < kColBlk) {
        const float ov = (s_o[0][tid] + s_o[1][tid]) + (s_o[2][tid] + s_o[3][tid]);
        A.o_raw[uint64_t(s) * A.vd + uint64_t(h) * kHd + c] = ov;
    }

#pragma unroll
    for (uint32_t j = 0; j < kSlice; ++j) st_ptr[uint64_t(j) * kHd] = S[j];
}

// General step (VERIFY == false) and MTP verify (VERIFY == true) kernel:
// byte-identical arithmetic to k_gdn_core_m1.
template <bool VERIFY>
__global__ void __launch_bounds__(kThreads)
k_gdn_core_gen(CoreArgs A) {
    const uint32_t s = blockIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t cb = blockIdx.z;
    if (h >= A.n_v || cb >= kColBlocks) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t col_loc = tid & 15u;
    const uint32_t ratio = A.n_v / A.n_qk;
    const uint32_t qh = A.v_grouped ? (h / ratio) : (h % A.n_qk);
    const bool owns_qk = A.v_grouped ? ((h % ratio) == 0u) : (h < A.n_qk);
    const uint32_t c = cb * kColBlk + col_loc;
    const uint32_t rs = kSlice * (tid >> 4);

    __shared__ float s_q[kThreads], s_k[kThreads];
    __shared__ float s_red[4], s_red2[4];
    __shared__ float s_kv[4][kColBlk], s_o[4][kColBlk];

    // channels owned by this thread (conv + history ownership rules)
    const uint32_t ch_q = qh * kHd + tid;
    const uint32_t ch_k = A.kd + qh * kHd + tid;
    const uint32_t ch_v = 2u * A.kd + h * kHd + c;
    const uint32_t cd = A.conv_dim;
    const bool use_spans = (A.spans != nullptr);
    const uint64_t tok0 = use_spans ? uint64_t(A.spans[s].tok_off) : (uint64_t(s) * A.M);
    const uint32_t M_s = use_spans ? A.spans[s].M : A.M;
    const uint32_t slot = use_spans ? A.spans[s].slot : (A.batch_slots ? A.batch_slots[s] : s);
    const bool use_states = use_spans || (A.batch_slots != nullptr);
    const float* hist = use_states
        ? reinterpret_cast<const float*>(A.states_base + uint64_t(slot) * A.slot_stride_bytes +
                                         A.conv_layer_off_bytes)
        : (A.conv_hist + s * A.conv_stride);
    float* sc = VERIFY ? (A.scratch + s * A.scratch_stride) : nullptr;

    // conv taps, loaded once (GGUF stored order: 4*c + k)
    const float4 wq = load_f4(A.w_conv + uint64_t(ch_q) * kConvK);
    const float4 wk = load_f4(A.w_conv + uint64_t(ch_k) * kConvK);
    const float4 wv = load_f4(A.w_conv + uint64_t(ch_v) * kConvK);

    // rolling conv window of RAW pre-conv inputs, oldest first
    float hq[3], hk[3], hv[3];
#pragma unroll
    for (uint32_t t = 0; t < 3; ++t) {
        hq[t] = hist[t * cd + ch_q];
        hk[t] = hist[t * cd + ch_k];
        hv[t] = hist[t * cd + ch_v];
    }
    if constexpr (VERIFY) {
        if (tid < kColBlk) {
            const uint64_t o = s * A.scratch_stride + A.sc_hist_pre;
#pragma unroll
            for (uint32_t t = 0; t < 3; ++t) A.scratch[o + t * cd + ch_v] = hv[t];
        }
        if (cb == 0 && owns_qk) {
            const uint64_t o = s * A.scratch_stride + A.sc_hist_pre;
#pragma unroll
            for (uint32_t t = 0; t < 3; ++t) {
                A.scratch[o + t * cd + ch_q] = hq[t];
                A.scratch[o + t * cd + ch_k] = hk[t];
            }
        }
    }

    // state slice in registers: rows rs..rs+15 of column c
    float* st_base = use_states
        ? reinterpret_cast<float*>(A.states_base + uint64_t(slot) * A.slot_stride_bytes +
                                   A.state_layer_off_bytes)
        : (A.state + s * A.state_stride);
    const float* st_in = st_base + (uint64_t(h) * kHd + rs) * kHd + c;
    float S[kSlice];
#pragma unroll
    for (uint32_t j = 0; j < kSlice; ++j) S[j] = st_in[uint64_t(j) * kHd];

    for (uint32_t t = 0; t < M_s; ++t) {
        const uint64_t row = tok0 + t;
        const float* xrow = A.qkv_pre + row * cd;
        const float xq = xrow[ch_q];
        const float xk = xrow[ch_k];
        const float xv = xrow[ch_v];

        // causal depthwise conv (window [h0,h1,h2,x]) + SiLU
        const float yq = embdev::silu_f32(wq.x * hq[0] + wq.y * hq[1] + wq.z * hq[2] + wq.w * xq);
        const float yk = embdev::silu_f32(wk.x * hk[0] + wk.y * hk[1] + wk.z * hk[2] + wk.w * xk);
        const float yv = embdev::silu_f32(wv.x * hv[0] + wv.y * hv[1] + wv.z * hv[2] + wv.w * xv);

        if constexpr (VERIFY) {
            if (tid < kColBlk)
                A.scratch[s * A.scratch_stride + A.sc_conv_in + uint64_t(t) * cd + ch_v] = xv;
            if (cb == 0 && owns_qk) {
                A.scratch[s * A.scratch_stride + A.sc_conv_in + uint64_t(t) * cd + ch_q] = xq;
                A.scratch[s * A.scratch_stride + A.sc_conv_in + uint64_t(t) * cd + ch_k] = xk;
            }
        }

        // L2-normalise the QK head: wave32 shuffle + 4-float LDS reduce (1 barrier)
        const float yq2 = wave_sum32(yq * yq);
        const float yk2 = wave_sum32(yk * yk);
        if (lane == 0u) {
            s_red[warp] = yq2;
            s_red2[warp] = yk2;
        }
        __syncthreads();
        const float sum_q = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
        const float sum_k = (s_red2[0] + s_red2[1]) + (s_red2[2] + s_red2[3]);
        // ref order: l2norm then q/sqrt(128) (two multiplies, kept separate)
        s_q[tid] = (yq * rsqrtf(sum_q + A.l2_eps)) * kQScale;
        s_k[tid] = yk * rsqrtf(sum_k + A.l2_eps);
        __syncthreads();

        // g / beta (uniform across the block)
        const float g_t = A.ssm_a[h] * softplus_f32(A.a[row * A.n_v + h] + A.dt_bias[h]);
        const float beta_t = embdev::sigmoid_f32(A.b[row * A.n_v + h]);

        if constexpr (VERIFY) {
            if (cb == 0 && owns_qk)
                sc[A.sc_k + uint64_t(t) * A.kd + ch_q] = s_k[tid];
            if (tid < kColBlk) sc[A.sc_v + uint64_t(t) * A.vd + h * kHd + c] = yv;
            if (cb == 0 && tid == 0) {
                sc[A.sc_g + t * A.n_v + h] = g_t;
                sc[A.sc_beta + t * A.n_v + h] = beta_t;
            }
        }

        gdn_token_update(S, s_k, expf(g_t), beta_t, yv, tid, s_kv);

        // o = S^T q for the owning column
        float op = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < kSlice; ++j) op += s_q[rs + j] * S[j];
        op += __shfl_xor(op, 16, 32);
        if (lane < kColBlk) {
            s_o[warp][col_loc] = op;
        }
        __syncthreads();
        if (tid < kColBlk) {
            const float ov = (s_o[0][tid] + s_o[1][tid]) + (s_o[2][tid] + s_o[3][tid]);
            A.o_raw[row * A.vd + uint64_t(h) * kHd + c] = ov;
        }

        // shift the raw conv window
        hq[0] = hq[1]; hq[1] = hq[2]; hq[2] = xq;
        hk[0] = hk[1]; hk[1] = hk[2]; hk[2] = xk;
        hv[0] = hv[1]; hv[1] = hv[2]; hv[2] = xv;
    }

    // write the state slice back (verify: to the second buffer)
    float* st_out = VERIFY
        ? (use_spans
               ? (reinterpret_cast<float*>(A.states_base + uint64_t(slot) * A.slot_stride_bytes +
                                           A.state1_layer_off_bytes) +
                  (uint64_t(h) * kHd + rs) * kHd + c)
               : (A.state1 + s * A.state_stride + (uint64_t(h) * kHd + rs) * kHd + c))
        : (st_base + (uint64_t(h) * kHd + rs) * kHd + c);
#pragma unroll
    for (uint32_t j = 0; j < kSlice; ++j) st_out[uint64_t(j) * kHd] = S[j];
}

// Fused post-core kernel: gdn_gated_norm (bx < n_norm_blocks) +
// conv-history advance (bx >= n_norm_blocks) in ONE launch.
// 128 threads = 4 Wave32s: 0 idle threads in norm, Wave32 shuffle + 4-float LDS
// (1 barrier instead of 9). Bit-identical to k_gdn_gated_norm_128.
template <bool INDEXED>
__global__ void __launch_bounds__(kPostBlock)
k_gdn_post_fused(const float* __restrict__ o_raw, const float* __restrict__ z,
                 const float* __restrict__ norm_w, float* __restrict__ o,
                 uint32_t n_norm_blocks, uint32_t n_v, float norm_eps,
                 uint8_t* states_base, const uint32_t* __restrict__ batch_slots,
                 uint64_t slot_stride_bytes, uint64_t conv_layer_off_bytes,
                 float* conv_hist, const float* __restrict__ qkv_pre,
                 uint32_t B, uint32_t M, uint32_t conv_dim, uint64_t conv_stride) {
    const uint32_t bx = blockIdx.x;
    const uint32_t tid = threadIdx.x;

    if (bx < n_norm_blocks) {
        __shared__ float s_red[4];
        const uint32_t m = bx / n_v;
        const uint32_t h = bx - m * n_v;
        const size_t row = (size_t(m) * n_v + h) * kHd;
        const float* om = o_raw + row;
        const float* zm = z + row;
        float* ym = o + row;

        const float v = om[tid];
        const float ss = wave_sum32(v * v);
        if ((tid & 31u) == 0u) s_red[tid >> 5] = ss;
        __syncthreads();
        const float mean_sq = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) / float(kHd);
        const float inv = rsqrtf(mean_sq + norm_eps);
        ym[tid] = v * inv * norm_w[tid] * embdev::sigmoid_f32(zm[tid]);
        return;
    }

    const uint64_t total = uint64_t(B) * conv_dim;
    if (uint64_t(bx - n_norm_blocks) * kPostBlock >= total) return;
    const uint64_t idx = uint64_t(bx - n_norm_blocks) * kPostBlock + tid;
    if (idx >= total) return;
    const uint32_t b = uint32_t(idx / conv_dim);
    const uint32_t c = uint32_t(idx - uint64_t(b) * conv_dim);

    if constexpr (INDEXED) {
        const uint32_t slot = batch_slots[b];
        float* hrow = reinterpret_cast<float*>(
            states_base + uint64_t(slot) * slot_stride_bytes + conv_layer_off_bytes);
        const float w1 = hrow[1 * conv_dim + c];
        const float w2 = hrow[2 * conv_dim + c];
        const float x = qkv_pre[uint64_t(b) * conv_dim + c];
        hrow[0 * conv_dim + c] = w1;
        hrow[1 * conv_dim + c] = w2;
        hrow[2 * conv_dim + c] = x;
    } else {
        float* hrow = conv_hist + uint64_t(b) * conv_stride;
        float w0 = hrow[0 * conv_dim + c];
        float w1 = hrow[1 * conv_dim + c];
        float w2 = hrow[2 * conv_dim + c];
        for (uint32_t t = 0; t < M; ++t) {
            w0 = w1;
            w1 = w2;
            w2 = qkv_pre[(uint64_t(b) * M + t) * conv_dim + c];
        }
        hrow[0 * conv_dim + c] = w0;
        hrow[1 * conv_dim + c] = w1;
        hrow[2 * conv_dim + c] = w2;
    }
}

// Vectorized 128-thread copy of one (h, cb) 128x16 state block (512 float4 = 4/thread).
__device__ __forceinline__ void copy_state_blk_f4(float* __restrict__ st0_base,
                                                  const float* __restrict__ st1_base,
                                                  uint32_t h, uint32_t cb, uint32_t tid) {
    if (st0_base == st1_base) return;
    const uint64_t head_col_off = uint64_t(h) * kHd * kHd + cb * kColBlk;
    if (((reinterpret_cast<uintptr_t>(st0_base) | reinterpret_cast<uintptr_t>(st1_base)) & 15u) ==
        0u) {
        const uint32_t col4 = tid & 3u;   // 4 float4s = 16 contiguous floats per row
        const uint32_t row32 = tid >> 2;  // 32 rows per pass
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t row = j * 32u + row32;
            const uint64_t off = head_col_off + uint64_t(row) * kHd;
            reinterpret_cast<float4*>(st0_base + off)[col4] =
                reinterpret_cast<const float4*>(st1_base + off)[col4];
        }
        return;
    }
    const uint32_t cloc = cb * kColBlk + (tid & 15u);
    const uint32_t rs = kSlice * (tid >> 4);
    const uint64_t elem_off = (uint64_t(h) * kHd + rs) * kHd + cloc;
    float* st0 = st0_base + elem_off;
    const float* st1 = st1_base + elem_off;
#pragma unroll
    for (uint32_t j = 0u; j < kSlice; ++j) st0[uint64_t(j) * kHd] = st1[uint64_t(j) * kHd];
}

// MTP commit: state0/conv_hist <- "S0 advanced by exactly the first c
// tokens" (c <= M). c == M copies the verify kernel's all-accepted state1
// (vectorized float4, no-op if src == dst); c < M recomputes from S0 with
// the stashed (k, v, g, beta) through gdn_token_update — the same
// arithmetic order as k_gdn_core, hence bit-exact vs gdn_step(M = c).
__global__ void __launch_bounds__(kThreads)
k_gdn_commit(const float* scratch, uint64_t scratch_stride, float* state0,
             const float* state1, uint64_t state_stride, float* conv_hist,
             uint64_t conv_stride, uint32_t B, uint32_t M, uint32_t c,
             uint32_t kd, uint32_t vd, uint32_t n_qk, uint32_t n_v, bool v_grouped,
             uint64_t sc_hist_pre, uint64_t sc_conv_in, uint64_t sc_k,
             uint64_t sc_v, uint64_t sc_g, uint64_t sc_beta) {
    const uint32_t s = blockIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t cb = blockIdx.z;
    if (h >= n_v || cb >= kColBlocks) return;
    const uint32_t tid = threadIdx.x;
    (void)B; // slots are validated by the launcher; the grid is (B, n_v, kColBlocks)
    const uint32_t ratio = n_v / n_qk;
    const uint32_t qh = v_grouped ? (h / ratio) : (h % n_qk);
    const bool owns_qk = v_grouped ? ((h % ratio) == 0u) : (h < n_qk);
    const uint32_t cloc = cb * kColBlk + (tid & 15u);
    const uint32_t rs = kSlice * (tid >> 4);

    __shared__ float s_k[kThreads];
    __shared__ float s_kv[4][kColBlk];

    const uint32_t cd = 2 * kd + vd;
    const uint32_t ch_q = qh * kHd + tid;
    const uint32_t ch_k = kd + qh * kHd + tid;
    const uint32_t ch_v = 2 * kd + h * kHd + cloc;
    const float* sc = scratch + s * scratch_stride;

    // conv history rebuild: last 3 raw inputs of [hist_pre, conv_in[0..c)]
    float* ho = conv_hist + s * conv_stride;
    if (tid < kColBlk) {
        float hv0 = sc[sc_hist_pre + 0 * cd + ch_v];
        float hv1 = sc[sc_hist_pre + 1 * cd + ch_v];
        float hv2 = sc[sc_hist_pre + 2 * cd + ch_v];
        for (uint32_t t = 0; t < c; ++t) {
            hv0 = hv1; hv1 = hv2; hv2 = sc[sc_conv_in + uint64_t(t) * cd + ch_v];
        }
        ho[0 * cd + ch_v] = hv0;
        ho[1 * cd + ch_v] = hv1;
        ho[2 * cd + ch_v] = hv2;
    }
    if (cb == 0 && owns_qk) {
        float hq0 = sc[sc_hist_pre + 0 * cd + ch_q];
        float hq1 = sc[sc_hist_pre + 1 * cd + ch_q];
        float hq2 = sc[sc_hist_pre + 2 * cd + ch_q];
        float hk0 = sc[sc_hist_pre + 0 * cd + ch_k];
        float hk1 = sc[sc_hist_pre + 1 * cd + ch_k];
        float hk2 = sc[sc_hist_pre + 2 * cd + ch_k];
        for (uint32_t t = 0; t < c; ++t) {
            hq0 = hq1; hq1 = hq2; hq2 = sc[sc_conv_in + uint64_t(t) * cd + ch_q];
            hk0 = hk1; hk1 = hk2; hk2 = sc[sc_conv_in + uint64_t(t) * cd + ch_k];
        }
        ho[0 * cd + ch_q] = hq0;
        ho[1 * cd + ch_q] = hq1;
        ho[2 * cd + ch_q] = hq2;
        ho[0 * cd + ch_k] = hk0;
        ho[1 * cd + ch_k] = hk1;
        ho[2 * cd + ch_k] = hk2;
    }

    if (c == 0u) return;

    float* st0_base = state0 + s * state_stride;
    if (c == M) {
        copy_state_blk_f4(st0_base, state1 + s * state_stride, h, cb, tid);
        return;
    }

    const uint64_t elem_off = (uint64_t(h) * kHd + rs) * kHd + cloc;
    float* st0 = st0_base + elem_off;
    float S[kSlice];
#pragma unroll
    for (uint32_t j = 0; j < kSlice; ++j) S[j] = st0[uint64_t(j) * kHd];
    for (uint32_t t = 0; t < c; ++t) {
        __syncthreads(); // previous iteration's s_k / s_kv reads are done
        s_k[tid] = sc[sc_k + uint64_t(t) * kd + ch_q]; // ch_q == qh*128+tid == k row tid
        __syncthreads();
        const float g_t = sc[sc_g + t * n_v + h];
        const float beta_t = sc[sc_beta + t * n_v + h];
        const float yv = sc[sc_v + uint64_t(t) * vd + h * kHd + cloc];
        gdn_token_update(S, s_k, expf(g_t), beta_t, yv, tid, s_kv);
    }
#pragma unroll
    for (uint32_t j = 0; j < kSlice; ++j) st0[uint64_t(j) * kHd] = S[j];
}

// Heterogeneous multi-slot MTP commit over SlotStates in one launch.
__global__ void __launch_bounds__(kThreads)
k_gdn_commit_spans(const float* scratch, uint64_t scratch_stride, uint8_t* states_base,
                   const GdnVerifySpan* spans, uint64_t slot_stride_bytes,
                   uint64_t state0_layer_off_bytes, uint64_t state1_layer_off_bytes,
                   uint64_t conv_layer_off_bytes, uint32_t kd, uint32_t vd, uint32_t n_qk,
                   uint32_t n_v, bool v_grouped, uint64_t sc_hist_pre, uint64_t sc_conv_in, uint64_t sc_k,
                   uint64_t sc_v, uint64_t sc_g, uint64_t sc_beta) {
    const uint32_t s = blockIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t cb = blockIdx.z;
    if (h >= n_v || cb >= kColBlocks) return;
    const uint32_t tid = threadIdx.x;

    const GdnVerifySpan sp = spans[s];
    const uint32_t slot = sp.slot;
    const uint32_t M_s = sp.M;
    const uint32_t c_s = sp.accept_c;

    const uint32_t ratio = n_v / n_qk;
    const uint32_t qh = v_grouped ? (h / ratio) : (h % n_qk);
    const bool owns_qk = v_grouped ? ((h % ratio) == 0u) : (h < n_qk);
    const uint32_t cloc = cb * kColBlk + (tid & 15u);
    const uint32_t rs = kSlice * (tid >> 4);

    __shared__ float s_k[kThreads];
    __shared__ float s_kv[4][kColBlk];

    const uint32_t cd = 2 * kd + vd;
    const uint32_t ch_q = qh * kHd + tid;
    const uint32_t ch_k = kd + qh * kHd + tid;
    const uint32_t ch_v = 2 * kd + h * kHd + cloc;
    const float* sc = scratch + s * scratch_stride;

    uint8_t* slot_base = states_base + uint64_t(slot) * slot_stride_bytes;
    float* ho = reinterpret_cast<float*>(slot_base + conv_layer_off_bytes);

    // conv history rebuild: last 3 raw inputs of [hist_pre, conv_in[0..c_s)]
    if (tid < kColBlk) {
        float hv0 = sc[sc_hist_pre + 0 * cd + ch_v];
        float hv1 = sc[sc_hist_pre + 1 * cd + ch_v];
        float hv2 = sc[sc_hist_pre + 2 * cd + ch_v];
        for (uint32_t t = 0; t < c_s; ++t) {
            hv0 = hv1; hv1 = hv2; hv2 = sc[sc_conv_in + uint64_t(t) * cd + ch_v];
        }
        ho[0 * cd + ch_v] = hv0;
        ho[1 * cd + ch_v] = hv1;
        ho[2 * cd + ch_v] = hv2;
    }
    if (cb == 0 && owns_qk) {
        float hq0 = sc[sc_hist_pre + 0 * cd + ch_q];
        float hq1 = sc[sc_hist_pre + 1 * cd + ch_q];
        float hq2 = sc[sc_hist_pre + 2 * cd + ch_q];
        float hk0 = sc[sc_hist_pre + 0 * cd + ch_k];
        float hk1 = sc[sc_hist_pre + 1 * cd + ch_k];
        float hk2 = sc[sc_hist_pre + 2 * cd + ch_k];
        for (uint32_t t = 0; t < c_s; ++t) {
            hq0 = hq1; hq1 = hq2; hq2 = sc[sc_conv_in + uint64_t(t) * cd + ch_q];
            hk0 = hk1; hk1 = hk2; hk2 = sc[sc_conv_in + uint64_t(t) * cd + ch_k];
        }
        ho[0 * cd + ch_q] = hq0;
        ho[1 * cd + ch_q] = hq1;
        ho[2 * cd + ch_q] = hq2;
        ho[0 * cd + ch_k] = hk0;
        ho[1 * cd + ch_k] = hk1;
        ho[2 * cd + ch_k] = hk2;
    }

    if (c_s == 0u) return;

    float* st0_base = reinterpret_cast<float*>(slot_base + state0_layer_off_bytes);
    if (c_s == M_s) {
        const float* st1_base = reinterpret_cast<const float*>(slot_base + state1_layer_off_bytes);
        copy_state_blk_f4(st0_base, st1_base, h, cb, tid);
        return;
    }

    const uint64_t elem_off = (uint64_t(h) * kHd + rs) * kHd + cloc;
    float* st0 = st0_base + elem_off;
    float S[kSlice];
#pragma unroll
    for (uint32_t j = 0; j < kSlice; ++j) S[j] = st0[uint64_t(j) * kHd];
    for (uint32_t t = 0; t < c_s; ++t) {
        __syncthreads();
        s_k[tid] = sc[sc_k + uint64_t(t) * kd + ch_q];
        __syncthreads();
        const float g_t = sc[sc_g + t * n_v + h];
        const float beta_t = sc[sc_beta + t * n_v + h];
        const float yv = sc[sc_v + uint64_t(t) * vd + h * kHd + cloc];
        gdn_token_update(S, s_k, expf(g_t), beta_t, yv, tid, s_kv);
    }
#pragma unroll
    for (uint32_t j = 0; j < kSlice; ++j) st0[uint64_t(j) * kHd] = S[j];
}

} // namespace

GdnScratchLayout gdn_scratch_layout(const GdnDims& dm, uint32_t M) {
    GdnScratchLayout L;
    const uint64_t cd = dm.conv_dim();
    L.hist_pre = 0;
    L.conv_in = L.hist_pre + 3 * cd;
    L.k = L.conv_in + uint64_t(M) * cd;
    L.v = L.k + uint64_t(M) * dm.kd;
    L.g = L.v + uint64_t(M) * dm.vd;
    L.beta = L.g + uint64_t(M) * dm.n_v;
    L.total = L.beta + uint64_t(M) * dm.n_v;
    return L;
}

namespace {

CoreArgs make_core_args(const void* qkv_pre, const void* z, const void* a, const void* b,
                        const void* w_conv, const void* ssm_a, const void* dt_bias,
                        const void* norm_w, void* state, void* conv_hist, void* o_raw,
                        uint32_t B, uint32_t M, const GdnDims& dm, uint64_t state_stride,
                        uint64_t conv_stride, float l2_eps) {
    (void)z;
    (void)norm_w;
    CoreArgs A;
    A.qkv_pre = static_cast<const float*>(qkv_pre);
    A.a = static_cast<const float*>(a);
    A.b = static_cast<const float*>(b);
    A.w_conv = static_cast<const float*>(w_conv);
    A.ssm_a = static_cast<const float*>(ssm_a);
    A.dt_bias = static_cast<const float*>(dt_bias);
    A.state = static_cast<float*>(state);
    A.state1 = nullptr;
    A.conv_hist = static_cast<float*>(conv_hist);
    A.o_raw = static_cast<float*>(o_raw);
    A.scratch = nullptr;
    A.state_stride = state_stride;
    A.conv_stride = conv_stride;
    A.scratch_stride = 0;
    A.B = B;
    A.M = M;
    A.kd = dm.kd;
    A.vd = dm.vd;
    A.n_qk = dm.n_qk;
    A.n_v = dm.n_v;
    A.conv_dim = dm.conv_dim();
    A.v_grouped = dm.v_grouped;
    A.sc_hist_pre = A.sc_conv_in = A.sc_k = A.sc_v = A.sc_g = A.sc_beta = 0;
    A.l2_eps = l2_eps;
    A.states_base = nullptr;
    A.batch_slots = nullptr;
    A.spans = nullptr;
    A.slot_stride_bytes = 0;
    A.state_layer_off_bytes = 0;
    A.state1_layer_off_bytes = 0;
    A.conv_layer_off_bytes = 0;
    return A;
}

void check_gdn_call(uint32_t B, uint32_t M, const GdnDims& dm, uint64_t state_stride,
                    uint64_t conv_stride) {
    if (B == 0 || M == 0) throw std::runtime_error("gdn: B and M must be nonzero");
    if (!dm.valid())
        throw std::runtime_error(
            "gdn: dims invalid (need kd == n_qk*128, vd == n_v*128, n_v % n_qk == 0)");
    if (dm.head_dim() != kHd || dm.conv_k() != kConvK)
        throw std::runtime_error("gdn: head_dim 128 and conv kernel 4 are compiled in");
    if (state_stride < uint64_t(dm.n_v) * kHd * kHd)
        throw std::runtime_error("gdn: state_stride smaller than one slot's state");
    if (conv_stride < uint64_t(3) * dm.conv_dim())
        throw std::runtime_error("gdn: conv_stride smaller than one slot's history");
}

} // namespace

void gdn_step(rt::Device& d, rt::StreamHandle s, const void* qkv_pre, const void* z,
              const void* a, const void* b, const void* w_conv, const void* ssm_a,
              const void* dt_bias, const void* norm_w, void* state, void* conv_hist,
              void* o_raw, void* o, uint32_t B, uint32_t M, const GdnDims& dm,
              uint64_t state_stride, uint64_t conv_stride, float l2_eps, float norm_eps) {
    (void)d;
    check_gdn_call(B, M, dm, state_stride, conv_stride);
    CoreArgs A = make_core_args(qkv_pre, z, a, b, w_conv, ssm_a, dt_bias, norm_w, state,
                                conv_hist, o_raw, B, M, dm, state_stride, conv_stride, l2_eps);
    hipStream_t hs = static_cast<hipStream_t>(s);
    const uint32_t gy = embdev::rdna4_wave_pad_dim(dm.n_v, uint64_t(B) * kColBlocks, kThreads);
    if (M == 1u) {
        EMBER_LAUNCH(k_gdn_core_m1, dim3(B, gy, kColBlocks), dim3(kThreads), 0, hs, A);
    } else {
        EMBER_LAUNCH(k_gdn_core_gen<false>, dim3(B, gy, kColBlocks), dim3(kThreads), 0, hs, A);
    }
    const uint32_t n_norm_blocks = uint32_t(uint64_t(B) * M * dm.n_v);
    const uint64_t chans = uint64_t(B) * dm.conv_dim();
    const uint32_t n_hist_blocks = uint32_t((chans + kPostBlock - 1u) / kPostBlock);
    const uint32_t post_gx = embdev::rdna4_wave_pad_x(n_norm_blocks + n_hist_blocks, 1u, kPostBlock);
    EMBER_LAUNCH(k_gdn_post_fused<false>, dim3(post_gx), dim3(kPostBlock), 0,
                 hs, static_cast<const float*>(o_raw), static_cast<const float*>(z),
                 static_cast<const float*>(norm_w), static_cast<float*>(o), n_norm_blocks, dm.n_v,
                 norm_eps, nullptr, nullptr, 0ull, 0ull, static_cast<float*>(conv_hist),
                 static_cast<const float*>(qkv_pre), B, M, dm.conv_dim(), conv_stride);
}

void gdn_step_indexed(rt::Device& d, rt::StreamHandle s, const void* qkv_pre, const void* z,
                      const void* a, const void* b, const void* w_conv, const void* ssm_a,
                      const void* dt_bias, const void* norm_w, void* states_base,
                      const uint32_t* batch_slots_dev, uint64_t slot_stride_bytes,
                      uint64_t gdn_state_off_bytes, uint64_t gdn_conv_off_bytes,
                      uint32_t layer_sub_idx, void* o_raw, void* o, uint32_t B,
                      const GdnDims& dm, float l2_eps, float norm_eps) {
    (void)d;
    const uint64_t single_state_floats = uint64_t(dm.n_v) * kHd * kHd;
    const uint64_t single_conv_floats = uint64_t(3) * dm.conv_dim();
    check_gdn_call(B, 1u, dm, single_state_floats, single_conv_floats);
    if (!states_base || !batch_slots_dev) {
        throw std::runtime_error("gdn_step_indexed: null state/slot pointer");
    }
    CoreArgs A = make_core_args(qkv_pre, z, a, b, w_conv, ssm_a, dt_bias, norm_w, nullptr,
                                nullptr, o_raw, B, 1u, dm, single_state_floats,
                                single_conv_floats, l2_eps);
    A.states_base = static_cast<uint8_t*>(states_base);
    A.batch_slots = batch_slots_dev;
    A.slot_stride_bytes = slot_stride_bytes;
    A.state_layer_off_bytes =
        gdn_state_off_bytes + uint64_t(layer_sub_idx) * single_state_floats * sizeof(float);
    A.conv_layer_off_bytes =
        gdn_conv_off_bytes + uint64_t(layer_sub_idx) * single_conv_floats * sizeof(float);

    hipStream_t hs = static_cast<hipStream_t>(s);
    const uint32_t gy = embdev::rdna4_wave_pad_dim(dm.n_v, uint64_t(B) * kColBlocks, kThreads);
    EMBER_LAUNCH(k_gdn_core_m1, dim3(B, gy, kColBlocks), dim3(kThreads), 0, hs, A);
    const uint32_t n_norm_blocks = B * dm.n_v;
    const uint64_t chans = uint64_t(B) * dm.conv_dim();
    const uint32_t n_hist_blocks = uint32_t((chans + kPostBlock - 1u) / kPostBlock);
    const uint32_t post_gx = embdev::rdna4_wave_pad_x(n_norm_blocks + n_hist_blocks, 1u, kPostBlock);
    EMBER_LAUNCH(k_gdn_post_fused<true>, dim3(post_gx), dim3(kPostBlock), 0,
                 hs, static_cast<const float*>(o_raw), static_cast<const float*>(z),
                 static_cast<const float*>(norm_w), static_cast<float*>(o), n_norm_blocks, dm.n_v,
                 norm_eps, A.states_base, batch_slots_dev, slot_stride_bytes,
                 A.conv_layer_off_bytes, nullptr, static_cast<const float*>(qkv_pre), B, 1u,
                 dm.conv_dim(), single_conv_floats);
}

void gdn_step_verify(rt::Device& d, rt::StreamHandle s, const void* qkv_pre, const void* z,
                     const void* a, const void* b, const void* w_conv, const void* ssm_a,
                     const void* dt_bias, const void* norm_w, const void* state0,
                     const void* conv_hist, void* state1, void* scratch,
                     uint64_t scratch_stride, void* o_raw, void* o, uint32_t B, uint32_t M,
                     const GdnDims& dm, uint64_t state_stride, uint64_t conv_stride,
                     float l2_eps, float norm_eps) {
    (void)d;
    check_gdn_call(B, M, dm, state_stride, conv_stride);
    const GdnScratchLayout L = gdn_scratch_layout(dm, M);
    if (scratch_stride < L.total)
        throw std::runtime_error("gdn: scratch_stride smaller than the scratch layout");
    CoreArgs A = make_core_args(qkv_pre, z, a, b, w_conv, ssm_a, dt_bias, norm_w,
                                const_cast<void*>(state0), const_cast<void*>(conv_hist), o_raw,
                                B, M, dm, state_stride, conv_stride, l2_eps);
    A.state1 = static_cast<float*>(state1);
    A.scratch = static_cast<float*>(scratch);
    A.scratch_stride = scratch_stride;
    A.sc_hist_pre = L.hist_pre;
    A.sc_conv_in = L.conv_in;
    A.sc_k = L.k;
    A.sc_v = L.v;
    A.sc_g = L.g;
    A.sc_beta = L.beta;
    const uint32_t gy = embdev::rdna4_wave_pad_dim(dm.n_v, uint64_t(B) * kColBlocks, kThreads);
    EMBER_LAUNCH(k_gdn_core_gen<true>, dim3(B, gy, kColBlocks), dim3(kThreads), 0,
                 static_cast<hipStream_t>(s), A);
    gdn_gated_norm(d, s, o_raw, z, norm_w, o, uint64_t(B) * M, dm.n_v, dm.head_dim(), norm_eps);
}

void gdn_commit(rt::Device& d, rt::StreamHandle s, const void* scratch, uint64_t scratch_stride,
                void* state0, const void* state1, void* conv_hist, uint32_t B, uint32_t M,
                uint32_t c, const GdnDims& dm, uint64_t state_stride, uint64_t conv_stride) {
    (void)d;
    check_gdn_call(B, M, dm, state_stride, conv_stride);
    if (c > M) throw std::runtime_error("gdn_commit: c must be <= M");
    const GdnScratchLayout L = gdn_scratch_layout(dm, M);
    if (scratch_stride < L.total)
        throw std::runtime_error("gdn_commit: scratch_stride smaller than the scratch layout");
    const uint32_t gy = embdev::rdna4_wave_pad_dim(dm.n_v, uint64_t(B) * kColBlocks, kThreads);
    EMBER_LAUNCH(k_gdn_commit, dim3(B, gy, kColBlocks), dim3(kThreads), 0,
                 static_cast<hipStream_t>(s), static_cast<const float*>(scratch),
                 scratch_stride, static_cast<float*>(state0),
                 static_cast<const float*>(state1), state_stride,
                 static_cast<float*>(conv_hist), conv_stride, B, M, c, dm.kd, dm.vd, dm.n_qk,
                 dm.n_v, dm.v_grouped, L.hist_pre, L.conv_in, L.k, L.v, L.g, L.beta);
}

void gdn_step_verify_spans(rt::Device& d, rt::StreamHandle s, const void* qkv_pre, const void* z,
                           const void* a, const void* b, const void* w_conv, const void* ssm_a,
                           const void* dt_bias, const void* norm_w, void* states_base,
                           const GdnVerifySpan* spans_dev, uint64_t slot_stride_bytes,
                           uint64_t gdn_state_off_bytes, uint64_t mtp_gdn_state_off_bytes,
                           uint64_t gdn_conv_off_bytes, uint32_t layer_sub_idx, void* scratch,
                           uint64_t scratch_stride, void* o_raw, void* o, uint32_t B,
                           uint32_t M_total, uint32_t max_M, const GdnDims& dm, float l2_eps,
                           float norm_eps) {
    const uint64_t single_state_floats = uint64_t(dm.n_v) * kHd * kHd;
    const uint64_t single_conv_floats = uint64_t(3) * dm.conv_dim();
    check_gdn_call(B, max_M, dm, single_state_floats, single_conv_floats);
    if (M_total == 0) throw std::runtime_error("gdn_step_verify_spans: M_total == 0");
    if (!states_base || !spans_dev || !scratch) {
        throw std::runtime_error("gdn_step_verify_spans: null state/spans/scratch pointer");
    }
    const GdnScratchLayout L = gdn_scratch_layout(dm, max_M);
    if (scratch_stride < L.total) {
        throw std::runtime_error("gdn_step_verify_spans: scratch_stride smaller than layout");
    }
    CoreArgs A = make_core_args(qkv_pre, z, a, b, w_conv, ssm_a, dt_bias, norm_w, nullptr,
                                nullptr, o_raw, B, max_M, dm, single_state_floats,
                                single_conv_floats, l2_eps);
    A.states_base = static_cast<uint8_t*>(states_base);
    A.spans = spans_dev;
    A.slot_stride_bytes = slot_stride_bytes;
    A.state_layer_off_bytes =
        gdn_state_off_bytes + uint64_t(layer_sub_idx) * single_state_floats * sizeof(float);
    A.state1_layer_off_bytes =
        mtp_gdn_state_off_bytes + uint64_t(layer_sub_idx) * single_state_floats * sizeof(float);
    A.conv_layer_off_bytes =
        gdn_conv_off_bytes + uint64_t(layer_sub_idx) * single_conv_floats * sizeof(float);
    A.scratch = static_cast<float*>(scratch);
    A.scratch_stride = scratch_stride;
    A.sc_hist_pre = L.hist_pre;
    A.sc_conv_in = L.conv_in;
    A.sc_k = L.k;
    A.sc_v = L.v;
    A.sc_g = L.g;
    A.sc_beta = L.beta;
    const uint32_t gy = embdev::rdna4_wave_pad_dim(dm.n_v, uint64_t(B) * kColBlocks, kThreads);
    EMBER_LAUNCH(k_gdn_core_gen<true>, dim3(B, gy, kColBlocks), dim3(kThreads), 0,
                 static_cast<hipStream_t>(s), A);
    gdn_gated_norm(d, s, o_raw, z, norm_w, o, M_total, dm.n_v, dm.head_dim(), norm_eps);
}

void gdn_commit_spans(rt::Device& d, rt::StreamHandle s, const void* scratch,
                      uint64_t scratch_stride, void* states_base, const GdnVerifySpan* spans_dev,
                      uint64_t slot_stride_bytes, uint64_t gdn_state_off_bytes,
                      uint64_t mtp_gdn_state_off_bytes, uint64_t gdn_conv_off_bytes,
                      uint32_t layer_sub_idx, uint32_t B, uint32_t max_M, const GdnDims& dm) {
    (void)d;
    const uint64_t single_state_floats = uint64_t(dm.n_v) * kHd * kHd;
    const uint64_t single_conv_floats = uint64_t(3) * dm.conv_dim();
    check_gdn_call(B, max_M, dm, single_state_floats, single_conv_floats);
    if (!states_base || !spans_dev || !scratch) {
        throw std::runtime_error("gdn_commit_spans: null state/spans/scratch pointer");
    }
    const GdnScratchLayout L = gdn_scratch_layout(dm, max_M);
    if (scratch_stride < L.total) {
        throw std::runtime_error("gdn_commit_spans: scratch_stride smaller than layout");
    }
    const uint64_t st0_off =
        gdn_state_off_bytes + uint64_t(layer_sub_idx) * single_state_floats * sizeof(float);
    const uint64_t st1_off =
        mtp_gdn_state_off_bytes + uint64_t(layer_sub_idx) * single_state_floats * sizeof(float);
    const uint64_t conv_off =
        gdn_conv_off_bytes + uint64_t(layer_sub_idx) * single_conv_floats * sizeof(float);
    const uint32_t gy = embdev::rdna4_wave_pad_dim(dm.n_v, uint64_t(B) * kColBlocks, kThreads);
    EMBER_LAUNCH(k_gdn_commit_spans, dim3(B, gy, kColBlocks), dim3(kThreads), 0,
                 static_cast<hipStream_t>(s), static_cast<const float*>(scratch), scratch_stride,
                 static_cast<uint8_t*>(states_base), spans_dev, slot_stride_bytes, st0_off,
                 st1_off, conv_off, dm.kd, dm.vd, dm.n_qk, dm.n_v, dm.v_grouped, L.hist_pre, L.conv_in, L.k,
                 L.v, L.g, L.beta);
}

} // namespace ember::kern
