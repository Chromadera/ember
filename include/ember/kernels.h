// ember — host launch API for the P1a HIP kernels (item 5).
//
// Every kernel batches over M tokens (M = 1..16, mixed slots, DESIGN 5.4)
// with one grid dimension for the token index. All launchers take an
// explicit rt::StreamHandle (nullptr = the null stream) and throw
// std::runtime_error on any HIP failure (they never swallow errors).
//
// Weights are BF16 in ggml row-major layout (the loader's identity repack
// keeps the file bytes in place); activations and outputs are fp32 unless
// a name says otherwise. Quantised GEMVs are NOT here: their form is
// decided by the P0.8 microbench, so P1a uses bf16 dot products only.
//
// Norm numerics (DESIGN 2.1): GGUF norm weights already include the +1 —
// every norm below multiplies by the stored weight AS-IS. The GDN gated
// norm uses plain w and a sigmoid gate (Qwen4ExpTextRMSNormGated).
#pragma once

#include "ember/runtime.h"

#include <cstdint>

namespace ember::kern {

// ---------------------------------------------------------------------------
// Norms (kernels_norm.hip)
// ---------------------------------------------------------------------------

// y[m][j] = w[j] * x[m][j] * rsqrt(mean(x^2) + eps) over H.
void rmsnorm_plain(rt::Device& d, rt::StreamHandle s, const void* x, const void* w, void* y,
                   uint32_t M, uint32_t H, float eps);

// HC norm over 4 streams: n[m][g][j] = w[g*H+j] * x[m][g*H+j] * rsqrt(mean
// over the GROUP + eps). Also serves the PLE norm_conv/norm_key/norm_query.
void rmsnorm_grouped(rt::Device& d, rt::StreamHandle s, const void* x /*[M][groups][H]*/,
                     const void* w /*[groups][H]*/, void* y, uint32_t M, uint32_t groups,
                     uint32_t H, float eps);

// Per-head norm (QSA q/k over 256, indexer over 128):
// y[m][h][j] = w[j] * x[m][h][j] * rsqrt(mean over head_dim + eps).
void rmsnorm_perhead(rt::Device& d, rt::StreamHandle s, const void* x /*[M][heads][hd]*/,
                     const void* w /*[hd]*/, void* y, uint32_t M, uint32_t heads, uint32_t hd,
                     float eps);

// GDN output norm, per head (plain w, sigmoid gate, fp32):
// y[m][h][j] = w[j] * rms(x[m][h])[j] * sigmoid(z[m][h][j]).
void gdn_gated_norm(rt::Device& d, rt::StreamHandle s, const void* o, const void* z,
                    const void* w, void* y, uint32_t M, uint32_t heads, uint32_t hd, float eps);

// ---------------------------------------------------------------------------
// Hyper-connections (kernels_hc.hip). HF Qwen4ExpTextGatedResidual:
//   n  = rmsnorm_grouped(S)            (the kernel above)
//   t  = silu(W_down . n / streams)                          W_down [r][4H]
//   m  = sigmoid(W_up . t)                                  W_up   [4H][r]
//   mix[j]   = mean_s(m[s][j] * n[s][j])                    (HC pre)
//   inj[s]   = 2 * sigmoid(W_inj[s] . n / streams)          W_inj [streams][4H]
//   HC post: S[m][s][j] += inj[m][s] * y[m][j]
// ---------------------------------------------------------------------------

void hc_down(rt::Device& d, rt::StreamHandle s, const void* w_down_bf16 /*[r][streams*H]*/,
             const void* n /*[M][streams*H]*/, void* t /*[M][r]*/, uint32_t M, uint32_t streams,
             uint32_t H, uint32_t r);

// mix: [M][H] fp32; inj: [M][streams] fp32. t: [M][r] from hc_down.
void hc_mix_inject(rt::Device& d, rt::StreamHandle s, const void* w_up_bf16 /*[streams*H][r]*/,
                   const void* w_inj_bf16 /*[streams][streams*H]*/, const void* t /*[M][r]*/,
                   const void* n /*[M][streams*H]*/, void* mix, void* inj, uint32_t M,
                   uint32_t streams, uint32_t H, uint32_t r);

void hc_post(rt::Device& d, rt::StreamHandle s, void* S /*[M][streams*H] io*/,
             const void* inj /*[M][streams]*/, const void* y /*[M][H]*/, uint32_t M,
             uint32_t streams, uint32_t H);

// Fused HC post + next grouped RMSNorm:
//   S[m][g][j]        += inj[m][g] * y[m][j]
//   norm_out[m][g][j]  = S[m][g][j] * rsqrt(mean_j(S[m][g][j]^2) + eps) * w[g][j]
void hc_post_rmsnorm_grouped(rt::Device& d, rt::StreamHandle s, void* S /*[M][streams*H] io*/,
                             const void* inj /*[M][streams]*/, const void* y /*[M][H]*/,
                             const void* w /*[streams*H]*/, void* norm_out /*[M][streams*H]*/,
                             uint32_t M, uint32_t streams, uint32_t H, float eps);

// ---------------------------------------------------------------------------
// MoE router (kernels_router.hip): fp32 logits -> softmax -> top-k ->
// renormalise, deterministic lowest-index tie-break (DESIGN 2.1).
// w_router_bf16: [E][H]; x: [M][H] fp32; ids: [M][k] int32 (ascending
// order of selection); weights: [M][k] fp32 renormalised over the k.
// ---------------------------------------------------------------------------

void router_topk(rt::Device& d, rt::StreamHandle s, const void* w_router_bf16, const void* x,
                 void* ids, void* weights, uint32_t M, uint32_t E, uint32_t H, uint32_t k);

// High-bandwidth two-stage MoE router with caller-provided [M][E] fp32
// logits workspace (capture-safe, zero device allocations, deterministic).
void router_topk_ws(rt::Device& d, rt::StreamHandle s, const void* w_router_bf16, const void* x,
                    void* logits_ws /*[M][E] fp32*/, void* ids, void* weights, uint32_t M,
                    uint32_t E, uint32_t H, uint32_t k);

// Stage 1 only: compute [M][E] fp32 router logits (for fused router_select + MoE prep).
void router_logits(rt::Device& d, rt::StreamHandle s, const void* w_router_bf16, const void* x,
                   void* logits_ws /*[M][E] fp32*/, uint32_t M, uint32_t E, uint32_t H);

// Stage 2 only: softmax + deterministic lowest-index tie-break top-k + renormalise.
void router_select(rt::Device& d, rt::StreamHandle s, const void* logits_ws /*[M][E] fp32*/,
                   void* ids, void* weights, uint32_t M, uint32_t E, uint32_t k);

// ---------------------------------------------------------------------------
// Sampler (kernels_sample.hip)
// ---------------------------------------------------------------------------

// Fixed order (documented, mirrors the common server chains):
//   1. presence: l -= presence_penalty * (seen count > 0)
//   2. temperature: l /= T (T == 0 -> greedy argmax, done)
//   3. softmax over V (fp32, max-shifted)
//   4. top-k: k largest logits (bit-exact radix; ties by lowest index);
//      when top_k == 0 a default cap of kMaxSamplerCandidates (2048) is
//      applied — Phase-1 simplification, flagged in the docs
//   5. top-p: smallest prefix of the sorted-desc probs with cumsum >= p
//   6. min-p: drop p < min_p * p_max
//   7. renormalise, inverse-CDF sample
// The sampled token for a given (seed, logits) is bit-reproducible.
struct SampleParams {
    float    temperature = 0.0f;      // 0 = greedy
    int32_t  top_k = 0;               // 0 = default cap
    float    top_p = 1.0f;             // 1 = disabled
    float    min_p = 0.0f;             // 0 = disabled
    float    presence_penalty = 0.0f;  // 0 = disabled
    uint64_t seed = 0;                 // per (slot, step) from the engine
};
constexpr uint32_t kMaxSamplerCandidates = 2048;

// Two-stage multi-workgroup top-k shared by sample() and sample_sparse_dist():
// stage 1 runs one workgroup per kSampleChunk-token chunk of every row (chunk in
// LDS: max/argmax, softmax partial sum, exact chunk top-k), stage 2 merges the
// chunk candidates per row. `ws` holds the per-chunk partials.
constexpr uint32_t kSampleChunk = 8192;
constexpr uint64_t sample_ws_bytes(uint32_t M, uint32_t V) {
    const uint64_t G = (uint64_t(V) + kSampleChunk - 1u) / kSampleChunk;
    const uint64_t row = (G * 16ull + G * uint64_t(kMaxSamplerCandidates) * 8ull + 255ull) &
                         ~uint64_t(255);
    return uint64_t(M) * row;
}

// logits: [M][V] fp32; seen: [M][V] int32 presence counts; params: [M];
// out_token: [M] int32. ws: sample_ws_bytes(M, V) bytes of scratch.
void sample(rt::Device& d, rt::StreamHandle s, const void* logits, const void* seen,
            const void* params, void* ws, void* out_token, uint32_t M, uint32_t V);

// Multi-WG parallel greedy argmax (temperature == 0, presence_penalty == 0):
// 64 workgroups per row across all CUs, read-only on logits, exact lowest-index
// tie-break (bit-identical to sample() with temperature == 0 and presence_penalty == 0).
// Reuses `ws` (needs M * 64 * 8 bytes, always << M * V * 4).
void sample_argmax_fast(rt::Device& d, rt::StreamHandle s, const void* logits, void* ws,
                        void* out_token, uint32_t M, uint32_t V);

// ---------------------------------------------------------------------------
// Sparse filtered distribution (lossless stochastic MTP, DESIGN §5.4).
//
// Runs steps 1-4 of the sampler chain on the GPU for M rows and writes only
// the k_eff top-k candidates, so the host never copies the [M][V] logits:
//   1. presence: l -= presence_penalty if (per_slot_seen[seen_slot][i] > 0 ||
//      i is one of the row's `extra` tokens)  -- the in-window drafts that
//      precede this row, so draft step / verify row i see exactly the seen set
//      a plain decode would see at that position
//   2. temperature: l /= T            (T <= 0 -> greedy: 1 entry, the argmax)
//   3. lmax = max l; total = sum_i exp(l_i - lmax) over all V
//      (fp32 expf, per-lane compensated sum, fp64 lane combine in lane order)
//   4. top-k: the k_eff largest l (bit-exact radix select on fp32 keys, lowest
//      index on ties; top_k == 0 -> kMaxSamplerCandidates), sorted by
//      (l desc, id asc)
// Steps 5-7 (top-p, min-p, renormalise) are applied on the host in fp64 by
// spec::finalize_sparse(), the same code spec::filtered_probs() runs, so the
// GPU path and the dense CPU reference make identical cut decisions.
//
// Output layout (one buffer, one D2H): SparseDistHeader[M], then the entries,
// row m at entry offset sum_{m' < m} sparse_dist_k_eff(params[m'], V).
// Deterministic: identical inputs give identical bytes.
// ---------------------------------------------------------------------------
constexpr uint32_t kSparseDistMaxExtra = 8;

struct SparseDistRowMeta {
    int32_t  seen_slot = -1; // row of per_slot_seen [slots][V]; -1 = no stored counts
    uint32_t n_extra = 0;    // number of valid `extra` tokens (<= kSparseDistMaxExtra)
    int32_t  extra[kSparseDistMaxExtra]{};
};
static_assert(sizeof(SparseDistRowMeta) == 40, "SparseDistRowMeta layout");

struct SparseDistHeader {
    uint32_t count = 0;   // entries written for this row (== sparse_dist_k_eff)
    int32_t  argmax = -1; // lowest-index argmax of the penalised, scaled logits
    float    lmax = 0.0f; // max penalised, scaled logit
    uint32_t greedy = 0;  // 1 when temperature <= 0 (single argmax entry)
    double   total = 0.0; // sum_i exp(l_i - lmax) over V
    uint64_t reserved = 0;
};
static_assert(sizeof(SparseDistHeader) == 32, "SparseDistHeader layout");

struct SparseDistEntry {
    int32_t id = 0;
    float   logit = 0.0f; // penalised, temperature-scaled logit (fp32, bit-exact)
};
static_assert(sizeof(SparseDistEntry) == 8, "SparseDistEntry layout");

// Number of candidates the kernel emits for one row (host and device agree;
// constexpr functions are host+device under HIP-Clang).
constexpr uint32_t sparse_dist_k_eff(const SampleParams& pa, uint32_t V) {
    if (pa.temperature <= 0.0f) return 1u;
    uint32_t k = pa.top_k > 0 ? uint32_t(pa.top_k) : kMaxSamplerCandidates;
    if (k > V) k = V;
    if (k > kMaxSamplerCandidates) k = kMaxSamplerCandidates;
    return k;
}

// Bytes of the output buffer for M rows with these params (headers + entries).
inline uint64_t sparse_dist_out_bytes(const SampleParams* params, uint32_t M, uint32_t V) {
    uint64_t n = 0;
    for (uint32_t m = 0; m < M; ++m) n += sparse_dist_k_eff(params[m], V);
    return uint64_t(M) * sizeof(SparseDistHeader) + n * sizeof(SparseDistEntry);
}
// Worst case for M rows (capacity to allocate).
constexpr uint64_t sparse_dist_out_capacity(uint32_t M) {
    return uint64_t(M) * (sizeof(SparseDistHeader) +
                          uint64_t(kMaxSamplerCandidates) * sizeof(SparseDistEntry));
}

// logits: [M][V] fp32 (read-only). per_slot_seen: [slots][V] int32 presence
// counts, or nullptr. params: [M] SampleParams (device). row_meta: [M]
// SparseDistRowMeta (device) or nullptr (no seen rows, no extras). ws:
// sample_ws_bytes(M, V) bytes. out: sparse_dist_out_capacity(M) bytes.
// Capture-safe: no allocations, no host reads, no atomics on global memory.
void sample_sparse_dist(rt::Device& d, rt::StreamHandle s, const void* logits,
                        const void* per_slot_seen, const void* params, const void* row_meta,
                        void* ws, void* out, uint32_t M, uint32_t V);

// On-device draft pick from sample_sparse_dist() output (chained MTP draft): for each of
// the M rows, runs steps 5-7 of the sampler chain (top-p, min-p, renormalise; fp64, the
// arithmetic of spec::finalize_candidates) and the ascending-token-id inverse-CDF walk of
// spec::sample_categorical_sparse with the caller's uniform u01[m] in [0, 1), and writes
// the picked token to out_token[m]. Greedy rows (temperature <= 0) pick entry 0.
// The host still owns the distribution: it rebuilds q from the same sample_sparse_dist
// bytes and re-derives the pick with the same uniform, so a device/host libm difference
// can only ever shorten a draft, never change what is emitted.
// dist: the `out` buffer of sample_sparse_dist(M, V); params: [M] SampleParams (device);
// u01: [M] fp64 (device); out_token: [M] int32. Capture-safe.
void sample_sparse_pick(rt::Device& d, rt::StreamHandle s, const void* dist, const void* params,
                        const void* u01, void* out_token, uint32_t M, uint32_t V);

// ---------------------------------------------------------------------------
// PLE GPU layer (kernels_ple.hip). HF Qwen4ExpTextPLELayer:
//   e    = 16 gathered n-gram rows (fp32, produced host-side by PleHasher
//          + the row gather — P1a feeds it directly)
//   key  = W_key . e                       [4H]      (ple_key_proj)
//   val  = W_val . e                       [H]       (ple_val_proj)
//   q    = norm_query(S)  (grouped)        [4H]  |
//   keyn = norm_key(key) (grouped)         [4H]  |  ple_gate also
//   g_s  = sign(d)*sqrt(max(|<keyn_s,qn_s>|/sqrt(H),1e-6))  |  computes gv
//   gv   = sigmoid(g_s) * val              [4H]  |
//   nconv = norm_conv(gv) (grouped)        [4H]      (rmsnorm_grouped)
//   out  = gv + silu(w0*x[t-9] + w1*x[t-6] + w2*x[t-3] + w3*x[t])
//          where x = nconv and x[t-i] come from the 9-token conv state
//          (k=4, dilation=3); the state shifts in the same kernel.
// ---------------------------------------------------------------------------

void ple_key_proj(rt::Device& d, rt::StreamHandle s, const void* w_key_bf16 /*[streams*H][ple]*/,
                  const void* e /*[M][ple]*/, void* key /*[M][streams*H]*/, uint32_t M,
                  uint32_t streams, uint32_t H, uint32_t ple_dim);
void ple_val_proj(rt::Device& d, rt::StreamHandle s, const void* w_val_bf16 /*[H][ple]*/,
                  const void* e, void* val /*[M][H]*/, uint32_t M, uint32_t H,
                  uint32_t ple_dim);

// weights of the two grouped norms; writes gv: [M][streams*H].
void ple_gate(rt::Device& d, rt::StreamHandle s, const void* S, const void* key,
              const void* w_norm_query /*[streams*H]*/, const void* w_norm_key,
              const void* val, void* gv, uint32_t M, uint32_t streams, uint32_t H, float eps);

// state: [M][9][streams*H] fp32, SHIFTED IN PLACE (io). w_conv_bf16: [4][streams*H].
void ple_conv(rt::Device& d, rt::StreamHandle s, const void* w_conv_bf16, const void* gv,
              const void* nconv, void* state, void* out, uint32_t M, uint32_t streams,
              uint32_t H, uint32_t conv_kernel, uint32_t dilation,
              uint32_t state_len /* (kernel-1)*dilation */);

// Capture-safe device-indexed PLE conv across M active slots: reads/shifts
// `states_base + batch_slots_dev[m] * slot_stride_bytes + ple_conv_off_bytes`.
void ple_conv_indexed(rt::Device& d, rt::StreamHandle s, const void* w_conv_bf16, const void* gv,
                      const void* nconv, void* states_base, const uint32_t* batch_slots_dev,
                      uint64_t slot_stride_bytes, uint64_t ple_conv_off_bytes, void* out,
                      uint32_t M, uint32_t streams, uint32_t H, uint32_t conv_kernel,
                      uint32_t dilation, uint32_t state_len);

// Sequential T-token PLE dilated depthwise conv for ONE slot (prefill).
// gv, nconv, out: [T][streams*H] fp32; state: [state_len][streams*H] fp32 (updated in-place).
void ple_conv_prefill(rt::Device& d, rt::StreamHandle s, const void* w_conv_bf16, const void* gv,
                      const void* nconv, void* state, void* out, uint32_t T, uint32_t streams,
                      uint32_t H, uint32_t conv_kernel, uint32_t dilation,
                      uint32_t state_len /* (kernel-1)*dilation */);

// MTP verify Stage 1 only (read-only on `state`): computes out[0..T-1] without mutating state.
void ple_conv_verify_out(rt::Device& d, rt::StreamHandle s, const void* w_conv_bf16, const void* gv,
                         const void* nconv, const void* state, void* out, uint32_t T,
                         uint32_t streams, uint32_t H, uint32_t conv_kernel, uint32_t dilation,
                         uint32_t state_len);

// Per-slot span for capture-safe multi-slot PLE conv verify in one launch.
struct PleVerifySpan {
    uint32_t slot = 0;
    uint32_t tok_off = 0;
    uint32_t M = 0;
    uint32_t pad = 0;
};

// Capture-safe multi-slot read-only PLE conv verify over SlotStates in one launch.
void ple_conv_verify_spans(rt::Device& d, rt::StreamHandle s, const void* w_conv_bf16,
                           const void* gv, const void* nconv, const void* states_base,
                           const PleVerifySpan* spans_dev, uint64_t slot_stride_bytes,
                           uint64_t ple_conv_off_bytes, void* out, uint32_t B, uint32_t max_M,
                           uint32_t streams, uint32_t H, uint32_t conv_kernel, uint32_t dilation,
                           uint32_t state_len);

// MTP commit Stage 2 only: advances `state` by T committed tokens from `nconv[0..T-1]`.
void ple_conv_state_advance(rt::Device& d, rt::StreamHandle s, const void* nconv, void* state,
                            uint32_t T, uint32_t streams, uint32_t H, uint32_t state_len);

} // namespace ember::kern
