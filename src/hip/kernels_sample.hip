// ember — sampler (P1a, item 5): greedy, temperature, top-k, top-p, min-p,
// presence penalty, fixed-seed reproducible; plus the sparse filtered
// distribution for lossless stochastic MTP (sample_sparse_dist).
//
// Two stages, both capture-safe (no allocations, no global atomics):
//   stage 1  grid (G, M), G = ceil(V / kSampleChunk): each workgroup loads
//            one 8,192-token chunk of a row into LDS (coalesced), applies the
//            presence penalty and temperature, and writes the chunk's
//            max/argmax, its compensated softmax partial sum (relative to the
//            chunk max), and its exact top-min(k_eff, chunk) candidates.
//   stage 2  grid (M): merges the G chunk results per row: global max/argmax,
//            total = sum_g partial_g * exp(max_g - max), and the exact
//            top-k_eff of the union (an element of the global top-k is always
//            in its chunk's top-k under the same total order). Small unions
//            are bitonic-sorted in LDS; large ones (top_k == 0 -> 2048) go
//            through a radix select on the 32-bit key plus, only when exact
//            ties straddle the boundary, a radix select on the index word.
// The first version used one workgroup per row with lane-contiguous chunks:
// latency-bound at ~1 load in flight per wave (measured native RX 7900 XTX,
// V = 248,320, M = 1: 830 us per sample()).
//
// Order: candidates are packed (order key << 32 | ~index) and sorted
// descending == (logit desc, index asc), the CPU reference order; the
// lowest index wins every exact tie (argmax and the top-k boundary).
//
// Determinism: chunk collection is lane-contiguous with exclusive prefixes;
// LDS atomics only feed histograms and an append whose result is fully
// sorted afterwards; float sums run in fixed per-lane order and combine in
// lane / chunk order; the CDF walk is single-thread. Identical inputs give
// identical output, bit for bit.
//
// The PRNG (xorshift64 -> 53-bit uniform) is mirrored exactly by the CPU
// reference in tests/hip, so CPU and GPU draw the same uniforms.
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
constexpr uint32_t kHistBins = 2048;                         // 11-bit radix digits
constexpr uint32_t kBcast = 8;                               // broadcast slots
constexpr uint32_t kKcCap = kMaxSamplerCandidates;           // per-chunk candidate stride
constexpr uint32_t kMergeCap = kMaxSamplerCandidates;        // stage-2 LDS candidates (2048)
static_assert(kKcCap <= kSampleChunk, "chunk candidate stride");
static_assert(kMaxSamplerCandidates <= kMergeCap, "merge capacity");

struct PartialHdr {
    float   cmax;   // chunk max of the penalised, scaled logits
    int32_t carg;   // lowest index attaining it
    double  sum;    // sum over the chunk of exp(l - cmax)
};
static_assert(sizeof(PartialHdr) == 16, "PartialHdr layout");

__device__ __host__ inline uint32_t n_chunks(uint32_t V) {
    return (V + kSampleChunk - 1u) / kSampleChunk;
}
__device__ inline uint64_t ws_row_bytes(uint32_t V) {
    const uint64_t G = n_chunks(V);
    return (G * 16ull + G * uint64_t(kKcCap) * 8ull + 255ull) & ~uint64_t(255);
}
__device__ inline uint32_t key_of_f32(float v) {
    return embdev::f32_order_key(__float_as_uint(v));
}
__device__ inline float cand_logit(uint64_t c) {
    return __uint_as_float(embdev::f32_from_order_key(uint32_t(c >> 32)));
}
__device__ inline int32_t cand_index(uint64_t c) {
    return int32_t(~uint32_t(c & 0xFFFFFFFFull));
}

constexpr uint32_t kWaves = kBlock / 32; // wave32 everywhere (DESIGN 6)

// Inclusive block scan over one int per thread: wave32 shuffles, then the 8
// wave totals through LDS (2 barriers). suffix == true: sum over t' >= t, else
// over t' <= t. `scan` holds kWaves ints.
__device__ inline int32_t block_scan_incl(int32_t* scan, int32_t v, bool suffix) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    int32_t x = v;
#pragma unroll
    for (uint32_t off = 1; off < 32u; off <<= 1) {
        const int32_t y = suffix ? __shfl_down(x, int(off), 32) : __shfl_up(x, int(off), 32);
        if (suffix ? (lane + off < 32u) : (lane >= off)) x += y;
    }
    if (lane == (suffix ? 0u : 31u)) scan[wave] = x;
    __syncthreads();
    int32_t add = 0;
#pragma unroll
    for (uint32_t w = 0; w < kWaves; ++w) {
        if (suffix ? (w > wave) : (w < wave)) add += scan[w];
    }
    __syncthreads();
    return x + add;
}

// (v', i') beats (v, i): larger value, or equal value and lower valid index.
__device__ inline bool argmax_better(float ov, int32_t oi, float v, int32_t i) {
    return ov > v || (ov == v && oi >= 0 && (i < 0 || oi < i));
}

// Block argmax with the lowest index on exact ties: wave32 shuffles, then the
// 8 wave winners in wave order through LDS (2 barriers). red_v/red_i: kWaves.
__device__ inline void block_argmax_w(float* red_v, int32_t* red_i, float v, int32_t i,
                                      float* out_v, int32_t* out_i) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(v, off, 32);
        const int32_t oi = __shfl_xor(i, off, 32);
        if (argmax_better(ov, oi, v, i)) {
            v = ov;
            i = oi;
        }
    }
    if ((threadIdx.x & 31u) == 0u) {
        red_v[threadIdx.x >> 5] = v;
        red_i[threadIdx.x >> 5] = i;
    }
    __syncthreads();
    float bv = red_v[0];
    int32_t bi = red_i[0];
#pragma unroll
    for (uint32_t w = 1; w < kWaves; ++w) {
        if (argmax_better(red_v[w], red_i[w], bv, bi)) {
            bv = red_v[w];
            bi = red_i[w];
        }
    }
    __syncthreads();
    *out_v = bv;
    *out_i = bi;
}

// One radix level over n items: histogram of digit(key_at(t)) for the items
// that `match`, then find the bin holding the target-th largest (counted from
// the top) with a parallel suffix scan (thread t owns bins/kBlock adjacent
// bins; exactly one thread's range contains the boundary).
// bcast[slot] = bin, bcast[3] = base_above + count strictly above the bin,
// bcast[4] = count in the bin. `scan` holds kBlock ints.
template <class KeyAt, class Match, class Digit>
__device__ inline void radix_level(uint32_t n, KeyAt key_at, uint32_t bins, uint32_t target,
                                   uint32_t base_above, Match match, Digit digit, int slot,
                                   int32_t* hist, int32_t* bcast, int32_t* scan) {
    for (uint32_t b = threadIdx.x; b < bins; b += kBlock) hist[b] = 0;
    __syncthreads();
#pragma unroll 4
    for (uint32_t t = threadIdx.x; t < n; t += kBlock) {
        const uint32_t key = key_at(t);
        if (match(t, key)) atomicAdd(&hist[digit(key)], 1);
    }
    __syncthreads();
    const uint32_t per = bins / kBlock;
    const uint32_t b0 = threadIdx.x * per;
    int32_t local = 0;
    for (uint32_t b = b0; b < b0 + per; ++b) local += hist[b];
    const int32_t incl = block_scan_incl(scan, local, /*suffix=*/true);
    const uint32_t above_me = uint32_t(incl - local); // items in higher threads' bins
    if (above_me < target && above_me + uint32_t(local) >= target) {
        uint32_t cum = above_me;
        for (int32_t b = int32_t(b0 + per) - 1; b >= int32_t(b0); --b) {
            const uint32_t cnt = uint32_t(hist[b]);
            if (cnt != 0 && cum + cnt >= target) {
                bcast[slot] = b;
                bcast[3] = int32_t(base_above + cum);
                bcast[4] = int32_t(cnt);
                break;
            }
            cum += cnt;
        }
    }
    __syncthreads();
}

// Three levels (11 + 11 + 10 bits) -> the exact 32-bit value T* such that
// #(value > T*) < target <= #(value >= T*) among the matching items.
// Returns T*; *above = #(value > T*), *eq = #(value == T*).
template <class KeyAt, class Match>
__device__ inline uint32_t radix_select32(uint32_t n, KeyAt key_at, Match match, uint32_t target,
                                          int32_t* hist, int32_t* bcast, int32_t* scan,
                                          uint32_t* above, uint32_t* eq) {
    if (threadIdx.x < kBcast) bcast[threadIdx.x] = 0;
    __syncthreads();
    radix_level(
        n, key_at, kHistBins, target, 0u, match, [](uint32_t k) { return k >> 21; }, 0, hist,
        bcast, scan);
    const uint32_t b_hi = uint32_t(bcast[0]);
    const uint32_t c_hi = uint32_t(bcast[3]);
    radix_level(
        n, key_at, kHistBins, target - c_hi, c_hi,
        [&](uint32_t t, uint32_t k) { return match(t, k) && (k >> 21) == b_hi; },
        [](uint32_t k) { return (k >> 10) & 0x7FFu; }, 1, hist, bcast, scan);
    const uint32_t b_lo = uint32_t(bcast[1]);
    const uint32_t c_lo = uint32_t(bcast[3]);
    radix_level(
        n, key_at, 1024u, target - c_lo, c_lo,
        [&](uint32_t t, uint32_t k) {
            return match(t, k) && (k >> 21) == b_hi && ((k >> 10) & 0x7FFu) == b_lo;
        },
        [](uint32_t k) { return k & 0x3FFu; }, 2, hist, bcast, scan);
    const uint32_t thresh = (b_hi << 21) | (b_lo << 10) | uint32_t(bcast[2]);
    *above = uint32_t(bcast[3]);
    *eq = uint32_t(bcast[4]);
    __syncthreads(); // everyone has read bcast before it is reused
    return thresh;
}

// Bitonic sort of cand[0..n), n a power of two, descending.
__device__ inline void bitonic_desc(uint64_t* cand, uint32_t n) {
    for (uint32_t size = 2; size <= n; size <<= 1) {
        for (uint32_t stride = size >> 1; stride > 0; stride >>= 1) {
            for (uint32_t i = threadIdx.x; i < n; i += kBlock) {
                const uint32_t l = i ^ stride;
                if (l > i) {
                    const bool up = (i & size) == 0;
                    const uint64_t vi = cand[i];
                    const uint64_t vl = cand[l];
                    if ((up && vl > vi) || (!up && vl < vi)) {
                        cand[i] = vl;
                        cand[l] = vi;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 1: one workgroup per (chunk g, row m).
// Keeps the <=32 chunk logits/thread in static registers (lv[32]) so stage-1
// LDS stays at 11,296 bytes (<= 24 KiB, ~11.0 KiB) instead of 47 KiB.
// ---------------------------------------------------------------------------
constexpr size_t kS1SmemBytes = size_t(kHistBins) * 4 + size_t(kBlock) * 4 +
                                size_t(kBcast) * 4 + size_t(kBlock) * 8;
static_assert(kS1SmemBytes <= 24u * 1024u, "stage 1 LDS <= 24 KiB");

template <class Match, class Digit>
__device__ inline void radix_level_s1(const float (&lv)[32], uint32_t len, uint32_t bins,
                                      uint32_t target, uint32_t base_above, Match match,
                                      Digit digit, int slot, int32_t* hist, int32_t* bcast,
                                      int32_t* scan) {
    const uint32_t tid = threadIdx.x;
    for (uint32_t b = tid; b < bins; b += kBlock) hist[b] = 0;
    __syncthreads();
#pragma unroll
    for (uint32_t u = 0u; u < 32u; ++u) {
        const uint32_t j = tid + u * kBlock;
        if (j < len) {
            const uint32_t key = key_of_f32(lv[u]);
            if (match(key)) atomicAdd(&hist[digit(key)], 1);
        }
    }
    __syncthreads();
    const uint32_t per = bins / kBlock;
    const uint32_t b0 = tid * per;
    int32_t local = 0;
    for (uint32_t b = b0; b < b0 + per; ++b) local += hist[b];
    const int32_t incl = block_scan_incl(scan, local, /*suffix=*/true);
    const uint32_t above_me = uint32_t(incl - local);
    if (above_me < target && above_me + uint32_t(local) >= target) {
        uint32_t cum = above_me;
        for (int32_t b = int32_t(b0 + per) - 1; b >= int32_t(b0); --b) {
            const uint32_t cnt = uint32_t(hist[b]);
            if (cnt != 0 && cum + cnt >= target) {
                bcast[slot] = b;
                bcast[3] = int32_t(base_above + cum);
                bcast[4] = int32_t(cnt);
                break;
            }
            cum += cnt;
        }
    }
    __syncthreads();
}

__device__ inline uint32_t radix_select32_s1(const float (&lv)[32], uint32_t len, uint32_t target,
                                             int32_t* hist, int32_t* bcast, int32_t* scan,
                                             uint32_t* above, uint32_t* eq) {
    if (threadIdx.x < kBcast) bcast[threadIdx.x] = 0;
    __syncthreads();
    radix_level_s1(
        lv, len, kHistBins, target, 0u, [](uint32_t) { return true; },
        [](uint32_t k) { return k >> 21; }, 0, hist, bcast, scan);
    const uint32_t b_hi = uint32_t(bcast[0]);
    const uint32_t c_hi = uint32_t(bcast[3]);
    radix_level_s1(
        lv, len, kHistBins, target - c_hi, c_hi,
        [&](uint32_t k) { return (k >> 21) == b_hi; },
        [](uint32_t k) { return (k >> 10) & 0x7FFu; }, 1, hist, bcast, scan);
    const uint32_t b_lo = uint32_t(bcast[1]);
    const uint32_t c_lo = uint32_t(bcast[3]);
    radix_level_s1(
        lv, len, 1024u, target - c_lo, c_lo,
        [&](uint32_t k) { return (k >> 21) == b_hi && ((k >> 10) & 0x7FFu) == b_lo; },
        [](uint32_t k) { return k & 0x3FFu; }, 2, hist, bcast, scan);
    const uint32_t thresh = (b_hi << 21) | (b_lo << 10) | uint32_t(bcast[2]);
    *above = uint32_t(bcast[3]);
    *eq = uint32_t(bcast[4]);
    __syncthreads();
    return thresh;
}

template <class Pen>
__device__ inline void topk_stage1(const float* __restrict__ lm, uint32_t V, uint32_t g,
                                   float temperature, uint32_t k_eff, Pen pen,
                                   uint8_t* __restrict__ ws_row, uint8_t* smem_raw) {
    int32_t* hist = reinterpret_cast<int32_t*>(smem_raw);                  // [kHistBins]
    int32_t* scan = hist + kHistBins;                                      // [kBlock]
    int32_t* bcast = scan + kBlock;                                        // [kBcast]
    double* red_d = reinterpret_cast<double*>(bcast + kBcast);             // [kBlock]

    const uint32_t tid = threadIdx.x;
    const uint32_t G = n_chunks(V);
    const uint32_t c0 = g * kSampleChunk;
    const uint32_t len = min(kSampleChunk, V - c0);
    auto* phdr = reinterpret_cast<PartialHdr*>(ws_row);
    uint64_t* pcand = reinterpret_cast<uint64_t*>(ws_row + size_t(G) * 16) + size_t(g) * kKcCap;

    // load + penalty + temperature + chunk argmax (register-cached in lv[32])
    float lv[32];
    float lmax = -3.0e38f;
    int32_t lmax_i = -1;
#pragma unroll
    for (uint32_t u = 0u; u < 32u; ++u) {
        const uint32_t j = tid + u * kBlock;
        if (j < len) {
            const uint32_t i = c0 + j;
            float v = pen(i, lm[i]);
            if (temperature > 0.0f) v /= temperature;
            lv[u] = v;
            if (v > lmax) {
                lmax = v;
                lmax_i = int32_t(i);
            }
        }
    }
    float cmax = 0.0f;
    int32_t carg = -1;
    block_argmax_w(reinterpret_cast<float*>(scan), scan + kWaves, lmax, lmax_i, &cmax, &carg);
    if (temperature <= 0.0f) {
        if (tid == 0u) phdr[g] = PartialHdr{cmax, carg, 0.0};
        return;
    }

    // softmax partial sum relative to the chunk max: compensated fp32 per lane,
    // fp64 combine in lane order
    {
        float sum = 0.0f, c = 0.0f;
#pragma unroll
        for (uint32_t u = 0u; u < 32u; ++u) {
            const uint32_t j = tid + u * kBlock;
            if (j < len) {
                const float y = expf(lv[u] - cmax) - c;
                const float t = sum + y;
                c = (t - sum) - y;
                sum = t;
            }
        }
        red_d[tid] = double(sum) - double(c);
    }

    // exact chunk top-k_c (lowest index on ties) from lv[32]
    const uint32_t k_c = min(k_eff, len);
    uint32_t above = 0, n_eq = 0;
    const uint32_t thresh = radix_select32_s1(lv, len, k_c, hist, bcast, scan, &above, &n_eq);
    const uint32_t quota_eq = k_c - above;

    // When exact ties straddle the boundary, find the exact local-index cutoff
    // among key == thresh items via a 1-pass 4-wide bucket histogram in hist[].
    uint32_t cutoff_j = len;
    if (n_eq > quota_eq) {
        for (uint32_t b = tid; b < kHistBins; b += kBlock) hist[b] = 0;
        __syncthreads();
#pragma unroll
        for (uint32_t u = 0u; u < 32u; ++u) {
            const uint32_t j = tid + u * kBlock;
            if (j < len && key_of_f32(lv[u]) == thresh) atomicAdd(&hist[j >> 2], 1);
        }
        __syncthreads();
        const uint32_t per = kHistBins / kBlock; // 8
        const uint32_t b0 = tid * per;
        int32_t local = 0;
        for (uint32_t b = b0; b < b0 + per; ++b) local += hist[b];
        const int32_t incl = block_scan_incl(scan, local, /*suffix=*/false);
        const uint32_t below_me = uint32_t(incl - local);
        if (below_me < quota_eq && below_me + uint32_t(local) >= quota_eq) {
            uint32_t cum = below_me;
            for (uint32_t b = b0; b < b0 + per; ++b) {
                const uint32_t cnt = uint32_t(hist[b]);
                if (cnt != 0u && cum + cnt >= quota_eq) {
                    bcast[0] = int32_t(b);
                    bcast[1] = int32_t(quota_eq - cum);
                    break;
                }
                cum += cnt;
            }
        }
        __syncthreads();
        const uint32_t b4 = uint32_t(bcast[0]);
        const uint32_t rem = uint32_t(bcast[1]);
        __syncthreads();
        if (tid < 4u) bcast[tid] = 0;
        __syncthreads();
#pragma unroll
        for (uint32_t u = 0u; u < 32u; ++u) {
            const uint32_t j = tid + u * kBlock;
            if (j < len && (j >> 2) == b4 && key_of_f32(lv[u]) == thresh) bcast[j & 3u] = 1;
        }
        __syncthreads();
        uint32_t cum4 = 0u;
        uint32_t sub = 0u;
        for (uint32_t s = 0u; s < 4u; ++s) {
            cum4 += uint32_t(bcast[s]);
            if (cum4 >= rem) {
                sub = s;
                break;
            }
        }
        cutoff_j = (b4 << 2) + sub;
    }

    int32_t n_acc = 0;
#pragma unroll
    for (uint32_t u = 0u; u < 32u; ++u) {
        const uint32_t j = tid + u * kBlock;
        if (j < len) {
            const uint32_t key = key_of_f32(lv[u]);
            if (key > thresh || (key == thresh && j <= cutoff_j)) ++n_acc;
        }
    }
    uint32_t pos = uint32_t(block_scan_incl(scan, n_acc, /*suffix=*/false) - n_acc);
#pragma unroll
    for (uint32_t u = 0u; u < 32u; ++u) {
        const uint32_t j = tid + u * kBlock;
        if (j < len) {
            const uint32_t key = key_of_f32(lv[u]);
            if (key > thresh || (key == thresh && j <= cutoff_j)) {
                pcand[pos++] = (uint64_t(key) << 32) | uint64_t(~(c0 + j));
            }
        }
    }
    if (tid == 0u) {
        double s = 0.0;
        for (uint32_t l = 0u; l < kBlock; ++l) s += red_d[l];
        phdr[g] = PartialHdr{cmax, carg, s};
    }
}

// ---------------------------------------------------------------------------
// Stage 2: one workgroup per row. Returns k_eff (0 for greedy rows) with
// cand[0..k_eff) sorted (logit desc, index asc), plus lmax/argmax/total.
// Overlaps hist[2048] with cand[2048] (disjoint lifetimes) -> 17,448 B (<= 24 KiB).
// ---------------------------------------------------------------------------
constexpr size_t kS2SmemBytes = size_t(kMergeCap) * 8 + size_t(kBlock) * 4 +
                                size_t(kBcast) * 4 + 8;
static_assert(size_t(kMergeCap) * 8 >= size_t(kHistBins) * 4, "cand aliases hist");
static_assert(kS2SmemBytes <= 24u * 1024u, "stage 2 LDS <= 24 KiB");

struct Stage2Out {
    float    lmax;
    int32_t  argmax;
    double   total;
    uint32_t k;
};

__device__ inline Stage2Out topk_stage2(const uint8_t* __restrict__ ws_row, uint32_t V,
                                        float temperature, uint32_t k_eff, uint8_t* smem_raw) {
    uint64_t* cand = reinterpret_cast<uint64_t*>(smem_raw);               // [kMergeCap] (16 KiB)
    int32_t* hist = reinterpret_cast<int32_t*>(smem_raw);                 // aliases cand before write
    int32_t* scan = reinterpret_cast<int32_t*>(cand + kMergeCap);         // [kBlock]
    int32_t* bcast = scan + kBlock;                                       // [kBcast]
    double* tot = reinterpret_cast<double*>(bcast + kBcast);              // [1]

    const uint32_t tid = threadIdx.x;
    const uint32_t G = n_chunks(V);
    const auto* phdr = reinterpret_cast<const PartialHdr*>(ws_row);
    const uint64_t* pcand = reinterpret_cast<const uint64_t*>(ws_row + size_t(G) * 16);
    const bool greedy = temperature <= 0.0f;

    // global max/argmax over the chunk winners (G <= kBlock, host-checked)
    PartialHdr h{-3.0e38f, -1, 0.0};
    if (tid < G) h = phdr[tid];
    float lmax = 0.0f;
    int32_t arg = -1;
    block_argmax_w(reinterpret_cast<float*>(scan), scan + kWaves, h.cmax, h.carg, &lmax, &arg);
    Stage2Out r;
    r.lmax = lmax;
    r.argmax = arg;
    r.total = 0.0;
    r.k = 0;
    if (greedy) return r;
    // total = sum_g partial_g * exp(max_g - max), fp64, combined in chunk order
    double* terms = reinterpret_cast<double*>(cand); // cand/hist not live yet (G <= 256 -> <= 2 KiB)
    if (tid < G) terms[tid] = h.sum * exp(double(h.cmax) - double(lmax));
    __syncthreads();
    if (tid == 0u) {
        double total = 0.0;
        for (uint32_t g = 0u; g < G; ++g) total += terms[g];
        *tot = total;
    }
    __syncthreads();
    r.total = *tot;

    // chunk g holds k_c(g) = min(k_eff, len_g) candidates at g * kKcCap
    const uint32_t kc_max = min(k_eff, kSampleChunk);
    const uint32_t last_len = V - (G - 1u) * kSampleChunk;
    const uint32_t kc_last = min(k_eff, last_len);
    const uint32_t n_items = G * kc_max;
    auto valid = [&](uint32_t t) {
        const uint32_t g = t / kc_max;
        return g + 1u < G || (t - g * kc_max) < kc_last;
    };
    auto item = [&](uint32_t t) {
        const uint32_t g = t / kc_max;
        return pcand[size_t(g) * kKcCap + (t - g * kc_max)];
    };

    if (n_items <= kMergeCap) {
        uint32_t n = 1;
        while (n < n_items) n <<= 1;
        for (uint32_t t = tid; t < n; t += kBlock) {
            cand[t] = (t < n_items && valid(t)) ? item(t) : 0ull; // 0 sorts last
        }
        __syncthreads();
        bitonic_desc(cand, n);
    } else {
        // Exact top-k_eff of the union: radix on the key word; if exact ties
        // straddle the boundary, a second radix on the ~index word picks the
        // lowest indices among them (the ~index words are all distinct).
        uint32_t above = 0, n_eq = 0;
        const uint32_t t_key = radix_select32(
            n_items, [&](uint32_t t) { return uint32_t(item(t) >> 32); },
            [&](uint32_t t, uint32_t) { return valid(t); }, k_eff, hist, bcast, scan, &above,
            &n_eq);
        const uint32_t quota_eq = k_eff - above;
        uint32_t t_lo = 0;
        if (n_eq != quota_eq) {
            uint32_t a2 = 0, e2 = 0;
            t_lo = radix_select32(
                n_items, [&](uint32_t t) { return uint32_t(item(t) & 0xFFFFFFFFull); },
                [&](uint32_t t, uint32_t) {
                    return valid(t) && uint32_t(item(t) >> 32) == t_key;
                },
                quota_eq, hist, bcast, scan, &a2, &e2);
        }
        if (tid == 0u) bcast[5] = 0;
        __syncthreads();
#pragma unroll 4
        for (uint32_t t = tid; t < n_items; t += kBlock) {
            if (!valid(t)) continue;
            const uint64_t c = item(t);
            const uint32_t kw = uint32_t(c >> 32);
            if (kw > t_key || (kw == t_key && uint32_t(c & 0xFFFFFFFFull) >= t_lo)) {
                cand[atomicAdd(&bcast[5], 1)] = c;
            }
        }
        __syncthreads();
        uint32_t n = 1;
        while (n < k_eff) n <<= 1;
        for (uint32_t t = k_eff + tid; t < n; t += kBlock) cand[t] = 0ull;
        __syncthreads();
        bitonic_desc(cand, n);
    }
    r.k = k_eff;
    return r;
}

// ---------------------------------------------------------------------------
// sample(): stage 1 + stage 2 with parallel expf caching into prob[k_eff]
// and single-thread CDF walk.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(kBlock)
k_sample_stage1(const float* __restrict__ logits, const int32_t* __restrict__ seen,
                const SampleParams* __restrict__ params, uint8_t* __restrict__ ws, uint32_t M,
                uint32_t V) {
    extern __shared__ uint8_t smem_raw[];
    const uint32_t g = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (m >= M || g >= n_chunks(V)) return;
    const SampleParams pa = params[m];
    const int32_t* sm = seen + size_t(m) * V;
    topk_stage1(
        logits + size_t(m) * V, V, g, pa.temperature, sparse_dist_k_eff(pa, V),
        [&](uint32_t i, float v) {
            if (pa.presence_penalty != 0.0f && sm[i] > 0) v -= pa.presence_penalty;
            return v;
        },
        ws + size_t(m) * ws_row_bytes(V), smem_raw);
}

__global__ void __launch_bounds__(kBlock)
k_sample_stage2(const SampleParams* __restrict__ params, const uint8_t* __restrict__ ws,
                int32_t* __restrict__ out, uint32_t M, uint32_t V) {
    extern __shared__ uint8_t smem_raw[];
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const SampleParams pa = params[m];
    const Stage2Out r = topk_stage2(ws + size_t(m) * ws_row_bytes(V), V, pa.temperature,
                                    sparse_dist_k_eff(pa, V), smem_raw);
    if (r.k == 0) {
        if (threadIdx.x == 0u) out[m] = r.argmax;
        return;
    }

    // Compute prob[i] and cand_index[i] in parallel across all 256 threads,
    // replacing the 16 KiB uint64 cand[] array in-place with prob[2048] + cidx[2048].
    const uint64_t* cand = reinterpret_cast<const uint64_t*>(smem_raw);
    const uint32_t k_eff = r.k;
    const float lmax = r.lmax;
    const float inv_total = 1.0f / float(r.total);
    float p_reg[8];
    int32_t id_reg[8];
#pragma unroll
    for (uint32_t u = 0u; u < 8u; ++u) {
        const uint32_t i = threadIdx.x + u * kBlock;
        if (i < k_eff) {
            const uint64_t c = cand[i];
            p_reg[u] = expf(cand_logit(c) - lmax) * inv_total;
            id_reg[u] = cand_index(c);
        }
    }
    __syncthreads();
    float* prob = reinterpret_cast<float*>(smem_raw);
    int32_t* cidx = reinterpret_cast<int32_t*>(prob + kMaxSamplerCandidates);
#pragma unroll
    for (uint32_t u = 0u; u < 8u; ++u) {
        const uint32_t i = threadIdx.x + u * kBlock;
        if (i < k_eff) {
            prob[i] = p_reg[u];
            cidx[i] = id_reg[u];
        }
    }
    __syncthreads();

    if (threadIdx.x != 0u) return;

    const float pmax = prob[0];
    uint32_t n_keep = k_eff;
    if (pa.top_p < 1.0f) {
        float cum = 0.0f;
        for (uint32_t i = 0u; i < k_eff; ++i) {
            cum += prob[i];
            if (cum >= pa.top_p) {
                n_keep = i + 1u;
                break;
            }
        }
    }
    if (pa.min_p > 0.0f) {
        const float floor_p = pa.min_p * pmax;
        for (uint32_t i = 0u; i < n_keep; ++i) {
            if (prob[i] < floor_p) {
                n_keep = i > 0u ? i : 1u;
                break;
            }
        }
    }
    float keep_sum = 0.0f;
    for (uint32_t i = 0u; i < n_keep; ++i) keep_sum += prob[i];
    uint64_t rng = pa.seed ? pa.seed : 1u;
    rng ^= uint64_t(m) * 0x9E3779B97F4A7C15ull;
    const double u = embdev::xs64_uniform01(rng);
    float walk = 0.0f;
    int32_t picked = cidx[n_keep - 1u];
    for (uint32_t i = 0u; i < n_keep; ++i) {
        walk += prob[i];
        if (double(walk) >= u * double(keep_sum)) {
            picked = cidx[i];
            break;
        }
    }
    out[m] = picked;
}

// ---------------------------------------------------------------------------
// Multi-WG parallel greedy argmax (temperature == 0, presence_penalty == 0).
// 128 WGs per row saturates 32/64/84/96 CUs even at M == 1, vectorized float4
// loads, exact lowest-index tie-break bit-identical to k_sample(T=0, pp=0).
// ---------------------------------------------------------------------------
constexpr uint32_t kArgmaxChunks = 128u;

struct ArgmaxPair {
    float   val;
    int32_t idx;
};

__device__ __forceinline__ void argmax_reduce_wave(float& v, int32_t& idx) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(v, off, 32);
        const int32_t oi = __shfl_xor(idx, off, 32);
        if (ov > v || (ov == v && oi >= 0 && (idx < 0 || oi < idx))) {
            v = ov;
            idx = oi;
        }
    }
}

__global__ void __launch_bounds__(kBlock)
k_argmax_stage1(const float* __restrict__ logits, ArgmaxPair* __restrict__ partials,
                uint32_t M, uint32_t V) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];

    const uint32_t chunk = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (m >= M || chunk >= kArgmaxChunks) return;

    const float* lm = logits + size_t(m) * V;
    const uint32_t per_chunk = ((V + kArgmaxChunks - 1u) / kArgmaxChunks + 3u) & ~3u;
    const uint32_t lo = min(chunk * per_chunk, V);
    const uint32_t hi = min(lo + per_chunk, V);

    float bv = -3.0e38f;
    int32_t bi = -1;
    auto upd = [&](float v, int32_t ii) {
        if (v > bv || (v == bv && (bi < 0 || ii < bi))) {
            bv = v;
            bi = ii;
        }
    };

    if ((reinterpret_cast<uintptr_t>(lm) & 15u) == 0u) {
        const uint32_t hi_vec = hi & ~3u;
        for (uint32_t i = lo + threadIdx.x * 4u; i < hi_vec; i += kBlock * 4u) {
            const float4 v4 = *reinterpret_cast<const float4*>(lm + i);
            upd(v4.x, int32_t(i + 0u));
            upd(v4.y, int32_t(i + 1u));
            upd(v4.z, int32_t(i + 2u));
            upd(v4.w, int32_t(i + 3u));
        }
        for (uint32_t i = hi_vec + threadIdx.x; i < hi; i += kBlock) {
            upd(lm[i], int32_t(i));
        }
    } else {
        for (uint32_t i = lo + threadIdx.x; i < hi; i += kBlock) {
            upd(lm[i], int32_t(i));
        }
    }

    argmax_reduce_wave(bv, bi);
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (lane == 0u) {
        s_val[warp] = bv;
        s_idx[warp] = bi;
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
        float fv = -3.0e38f;
        int32_t fi = -1;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            const float wv = s_val[w];
            const int32_t wi = s_idx[w];
            if (wi >= 0 && (wv > fv || (wv == fv && (fi < 0 || wi < fi)))) {
                fv = wv;
                fi = wi;
            }
        }
        partials[size_t(m) * kArgmaxChunks + chunk] = ArgmaxPair{fv, fi};
    }
}

__global__ void __launch_bounds__(kArgmaxChunks)
k_argmax_stage2(const ArgmaxPair* __restrict__ partials, int32_t* __restrict__ out, uint32_t M) {
    constexpr uint32_t kStage2Warps = kArgmaxChunks >> 5;
    __shared__ float s_val[kStage2Warps];
    __shared__ int32_t s_idx[kStage2Warps];

    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const ArgmaxPair p = partials[size_t(m) * kArgmaxChunks + threadIdx.x];
    float bv = p.val;
    int32_t bi = p.idx;
    argmax_reduce_wave(bv, bi);
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (lane == 0u) {
        s_val[warp] = bv;
        s_idx[warp] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float fv = s_val[0];
        int32_t fi = s_idx[0];
#pragma unroll
        for (uint32_t w = 1u; w < kStage2Warps; ++w) {
            if (s_idx[w] >= 0 && (s_val[w] > fv || (s_val[w] == fv && (fi < 0 || s_idx[w] < fi)))) {
                fv = s_val[w];
                fi = s_idx[w];
            }
        }
        out[m] = fi;
    }
}

// ---------------------------------------------------------------------------
// sample_sparse_dist(): same two stages; the penalty reads the slot's stored
// seen row directly plus up to kSparseDistMaxExtra in-window tokens, and the
// sorted (id, scaled logit) candidates + header are written instead of a
// token (fp64 top-p/min-p/renormalise run on the host).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(kBlock)
k_sparse_stage1(const float* __restrict__ logits, const int32_t* __restrict__ per_slot_seen,
                const SampleParams* __restrict__ params, const SparseDistRowMeta* __restrict__ meta,
                uint8_t* __restrict__ ws, uint32_t M, uint32_t V) {
    extern __shared__ uint8_t smem_raw[];
    const uint32_t g = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (m >= M || g >= n_chunks(V)) return;
    const SampleParams pa = params[m];

    // Presence sources. All `extra` loops are fully unrolled over the constant
    // bound so the array stays in registers.
    const bool use_pp = pa.presence_penalty != 0.0f;
    const int32_t* sm = nullptr;
    uint32_t n_extra = 0;
    int32_t extra[kSparseDistMaxExtra];
#pragma unroll
    for (uint32_t j = 0; j < kSparseDistMaxExtra; ++j) extra[j] = -1;
    if (use_pp && meta != nullptr) {
        const SparseDistRowMeta rm = meta[m];
        if (rm.seen_slot >= 0 && per_slot_seen != nullptr) {
            sm = per_slot_seen + size_t(rm.seen_slot) * V;
        }
        n_extra = rm.n_extra < kSparseDistMaxExtra ? rm.n_extra : kSparseDistMaxExtra;
#pragma unroll
        for (uint32_t j = 0; j < kSparseDistMaxExtra; ++j) extra[j] = rm.extra[j];
    }
    // Lane t visits indices == t (mod kBlock) (chunk starts are multiples of
    // kBlock): only lanes owning an extra's residue class run the compare.
    bool lane_has_extra = false;
#pragma unroll
    for (uint32_t j = 0; j < kSparseDistMaxExtra; ++j) {
        lane_has_extra =
            lane_has_extra || (j < n_extra && (uint32_t(extra[j]) % kBlock) == threadIdx.x);
    }
    topk_stage1(
        logits + size_t(m) * V, V, g, pa.temperature, sparse_dist_k_eff(pa, V),
        [&](uint32_t i, float v) {
            if (use_pp) {
                bool seen = (sm != nullptr) && sm[i] > 0;
                if (!seen && lane_has_extra) {
#pragma unroll
                    for (uint32_t j = 0; j < kSparseDistMaxExtra; ++j) {
                        seen = seen || (j < n_extra && uint32_t(extra[j]) == i);
                    }
                }
                if (seen) v -= pa.presence_penalty;
            }
            return v;
        },
        ws + size_t(m) * ws_row_bytes(V), smem_raw);
}

__global__ void __launch_bounds__(kBlock)
k_sparse_stage2(const SampleParams* __restrict__ params, const uint8_t* __restrict__ ws,
                uint8_t* __restrict__ out, uint32_t M, uint32_t V) {
    extern __shared__ uint8_t smem_raw[];
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const SampleParams pa = params[m];

    // Output offsets: headers first, then each row's k_eff entries in row order.
    uint64_t ent_off = 0;
    for (uint32_t r = 0; r < m; ++r) ent_off += sparse_dist_k_eff(params[r], V);
    auto* hdr = reinterpret_cast<SparseDistHeader*>(out) + m;
    auto* ent = reinterpret_cast<SparseDistEntry*>(out + size_t(M) * sizeof(SparseDistHeader)) +
                ent_off;

    const Stage2Out r = topk_stage2(ws + size_t(m) * ws_row_bytes(V), V, pa.temperature,
                                    sparse_dist_k_eff(pa, V), smem_raw);
    if (r.k == 0) {
        if (threadIdx.x == 0) {
            SparseDistHeader h{};
            h.count = 1u;
            h.argmax = r.argmax;
            h.lmax = r.lmax;
            h.greedy = 1u;
            h.total = 1.0;
            *hdr = h;
            ent[0] = SparseDistEntry{r.argmax, r.lmax};
        }
        return;
    }
    const uint64_t* cand = reinterpret_cast<const uint64_t*>(smem_raw);
    for (uint32_t i = threadIdx.x; i < r.k; i += kBlock) {
        ent[i] = SparseDistEntry{cand_index(cand[i]), cand_logit(cand[i])};
    }
    if (threadIdx.x == 0) {
        SparseDistHeader h{};
        h.count = r.k;
        h.argmax = r.argmax;
        h.lmax = r.lmax;
        h.greedy = 0u;
        h.total = r.total;
        *hdr = h;
    }
}

// ---------------------------------------------------------------------------
// sample_sparse_pick(): steps 5-7 + inverse-CDF pick on the device, one
// workgroup per row. Mirrors spec::finalize_candidates() (candidate order,
// sequential fp64 sums on lane 0) and spec::sample_categorical_sparse()
// (ascending token id, sequential fp64 CDF on lane 0). The exp() and the
// O(n^2 / kBlock) id ranking are the only lane-parallel parts.
// LDS: fp64 prob [2048] + id [2048] + id-order permutation [2048] + scalars.
// ---------------------------------------------------------------------------
constexpr size_t kPickSmemBytes = size_t(kMaxSamplerCandidates) * 8 +
                                  size_t(kMaxSamplerCandidates) * 4 +
                                  size_t(kMaxSamplerCandidates) * 2 + 32;
static_assert(kPickSmemBytes <= 32u * 1024u, "pick LDS <= 32 KiB");

__global__ void __launch_bounds__(kBlock)
k_sparse_pick(const uint8_t* __restrict__ dist, const SampleParams* __restrict__ params,
              const double* __restrict__ u01, int32_t* __restrict__ out_tok, uint32_t M,
              uint32_t V) {
    extern __shared__ uint8_t smem_raw[];
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const SampleParams pa = params[m];

    uint64_t ent_off = 0;
    for (uint32_t r = 0; r < m; ++r) ent_off += sparse_dist_k_eff(params[r], V);
    const SparseDistHeader h = reinterpret_cast<const SparseDistHeader*>(dist)[m];
    const SparseDistEntry* ent =
        reinterpret_cast<const SparseDistEntry*>(dist + size_t(M) * sizeof(SparseDistHeader)) +
        ent_off;

    // Greedy row, or a single candidate: a point mass on entry 0.
    if (h.greedy != 0u || pa.temperature <= 0.0f || h.count <= 1u) {
        if (threadIdx.x == 0u) out_tok[m] = (h.count > 0u) ? ent[0].id : h.argmax;
        return;
    }

    double* sp = reinterpret_cast<double*>(smem_raw);
    int32_t* sid = reinterpret_cast<int32_t*>(smem_raw + size_t(kMaxSamplerCandidates) * 8);
    uint16_t* sperm = reinterpret_cast<uint16_t*>(smem_raw + size_t(kMaxSamplerCandidates) * 12);
    double* s_inv = reinterpret_cast<double*>(smem_raw + size_t(kMaxSamplerCandidates) * 14);
    uint32_t* s_nk = reinterpret_cast<uint32_t*>(smem_raw + size_t(kMaxSamplerCandidates) * 14 + 8);

    const uint32_t n = h.count < kMaxSamplerCandidates ? h.count : kMaxSamplerCandidates;
    const double lmax = double(h.lmax);
    const double inv_total = (h.total > 0.0) ? (1.0 / h.total) : 0.0;
    for (uint32_t j = threadIdx.x; j < n; j += kBlock) {
        const SparseDistEntry e = ent[j];
        sp[j] = exp(double(e.logit) - lmax) * inv_total;
        sid[j] = e.id;
    }
    __syncthreads();

    // Steps 5-6: keep the prefix until min-p fails or the cumulative sum reaches top-p.
    if (threadIdx.x == 0u) {
        const double p_max = sp[0];
        const double min_p_thresh = (pa.min_p > 0.0f) ? (double(pa.min_p) * p_max) : 0.0;
        double cum = 0.0;
        double kept_sum = 0.0;
        uint32_t nk = 0u;
        for (uint32_t j = 0; j < n; ++j) {
            const double p = sp[j];
            if (j > 0u && pa.min_p > 0.0f && p < min_p_thresh) break;
            ++nk;
            kept_sum += p;
            cum += p;
            if (pa.top_p < 1.0f && cum >= double(pa.top_p)) break;
        }
        if (nk == 0u || !(kept_sum > 0.0)) {
            nk = 1u; // degenerate: point mass on entry 0
            kept_sum = 1.0;
        }
        *s_nk = nk;
        *s_inv = 1.0 / kept_sum;
    }
    __syncthreads();
    const uint32_t nk = *s_nk;
    if (nk <= 1u) {
        if (threadIdx.x == 0u) out_tok[m] = sid[0];
        return;
    }

    // Step 7 + ascending-id order: sperm[rank] = candidate index (token ids are unique).
    const double inv_kept = *s_inv;
    for (uint32_t j = threadIdx.x; j < nk; j += kBlock) {
        const int32_t idj = sid[j];
        uint32_t rank = 0u;
        for (uint32_t i = 0; i < nk; ++i) rank += (sid[i] < idj) ? 1u : 0u;
        sperm[rank] = uint16_t(j);
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
        double sum = 0.0;
        for (uint32_t i = 0; i < nk; ++i) {
            const double p = sp[sperm[i]] * inv_kept;
            if (p > 0.0) sum += p;
        }
        int32_t pick = sid[0];
        if (sum > 0.0) {
            const double u = u01[m] * sum;
            double acc = 0.0;
            int32_t last_pos = 0;
            bool found = false;
            for (uint32_t i = 0; i < nk && !found; ++i) {
                const uint32_t j = sperm[i];
                const double p = sp[j] * inv_kept;
                if (p > 0.0) {
                    last_pos = sid[j];
                    acc += p;
                    if (u < acc) {
                        pick = sid[j];
                        found = true;
                    }
                }
            }
            if (!found) pick = last_pos;
        }
        out_tok[m] = pick;
    }
}

} // namespace

void sample_sparse_pick(rt::Device&, rt::StreamHandle s, const void* dist, const void* params,
                        const void* u01, void* out_token, uint32_t M, uint32_t V) {
    if (M == 0 || V == 0) throw std::runtime_error("sample_sparse_pick: zero dims");
    hipStream_t hs = static_cast<hipStream_t>(s);
    const uint32_t gx = embdev::rdna4_wave_pad_x(M, 1u, kBlock);
    EMBER_LAUNCH(k_sparse_pick, dim3(gx), dim3(kBlock), kPickSmemBytes, hs,
                 static_cast<const uint8_t*>(dist), static_cast<const SampleParams*>(params),
                 static_cast<const double*>(u01), static_cast<int32_t*>(out_token), M, V);
}

void sample_sparse_dist(rt::Device&, rt::StreamHandle s, const void* logits,
                        const void* per_slot_seen, const void* params, const void* row_meta,
                        void* ws, void* out, uint32_t M, uint32_t V) {
    if (M == 0 || V == 0) throw std::runtime_error("sample_sparse_dist: zero dims");
    if (n_chunks(V) > kBlock) throw std::runtime_error("sample_sparse_dist: V too large");
    hipStream_t hs = static_cast<hipStream_t>(s);
    const uint32_t gx = embdev::rdna4_wave_pad_x(n_chunks(V), M, kBlock);
    const uint32_t s2_gx = embdev::rdna4_wave_pad_x(M, 1u, kBlock);
    EMBER_LAUNCH(k_sparse_stage1, dim3(gx, M), dim3(kBlock), kS1SmemBytes, hs,
                 static_cast<const float*>(logits), static_cast<const int32_t*>(per_slot_seen),
                 static_cast<const SampleParams*>(params),
                 static_cast<const SparseDistRowMeta*>(row_meta), static_cast<uint8_t*>(ws), M,
                 V);
    EMBER_LAUNCH(k_sparse_stage2, dim3(s2_gx), dim3(kBlock), kS2SmemBytes, hs,
                 static_cast<const SampleParams*>(params), static_cast<const uint8_t*>(ws),
                 static_cast<uint8_t*>(out), M, V);
}

void sample(rt::Device&, rt::StreamHandle s, const void* logits, const void* seen,
            const void* params, void* ws, void* out_token, uint32_t M, uint32_t V) {
    if (M == 0 || V == 0) throw std::runtime_error("sample: zero dims");
    if (n_chunks(V) > kBlock) throw std::runtime_error("sample: V too large");
    hipStream_t hs = static_cast<hipStream_t>(s);
    const uint32_t gx = embdev::rdna4_wave_pad_x(n_chunks(V), M, kBlock);
    const uint32_t s2_gx = embdev::rdna4_wave_pad_x(M, 1u, kBlock);
    EMBER_LAUNCH(k_sample_stage1, dim3(gx, M), dim3(kBlock), kS1SmemBytes, hs,
                 static_cast<const float*>(logits), static_cast<const int32_t*>(seen),
                 static_cast<const SampleParams*>(params), static_cast<uint8_t*>(ws), M, V);
    EMBER_LAUNCH(k_sample_stage2, dim3(s2_gx), dim3(kBlock), kS2SmemBytes, hs,
                 static_cast<const SampleParams*>(params), static_cast<const uint8_t*>(ws),
                 static_cast<int32_t*>(out_token), M, V);
}

void sample_argmax_fast(rt::Device&, rt::StreamHandle s, const void* logits, void* ws,
                        void* out_token, uint32_t M, uint32_t V) {
    if (M == 0 || V == 0) throw std::runtime_error("sample_argmax_fast: zero dims");
    hipStream_t hs = static_cast<hipStream_t>(s);
    auto* partials = static_cast<ArgmaxPair*>(ws);
    const uint32_t gx = embdev::rdna4_wave_pad_x(kArgmaxChunks, M, kBlock);
    const uint32_t s2_gx = embdev::rdna4_wave_pad_x(M, 1u, kArgmaxChunks);
    EMBER_LAUNCH(k_argmax_stage1, dim3(gx, M), dim3(kBlock), 0, hs,
                 static_cast<const float*>(logits), partials, M, V);
    EMBER_LAUNCH(k_argmax_stage2, dim3(s2_gx), dim3(kArgmaxChunks), 0, hs, partials,
                 static_cast<int32_t*>(out_token), M);
}

} // namespace ember::kern
