// ember — QSA prefill HIP kernels (P2a-2B / P3c-2; DESIGN 2.1, 5.2).
//
// Wave32 everywhere; gfx11 + gfx12 BF16-WMMA via wmma_traits.h; supports all
// three KvType::{BF16, Q8, NVFP4} paged layouts and matches kernels_qsa.hip
// state updates (KV pages, finalised block keys, open_keys) seamlessly.
//
// Phase 3c-2 optimisations (zero quality loss, gfx11 + gfx12 portable):
//  - XOR-swizzled 32-bf16 LDS tiles (wmma::load_frag_swiz32) eliminate 16-way
//    LDS bank conflicts in dense/sparse flash-attn and indexer score GEMM.
//  - 25.5 KiB LDS (<= 32 KiB) in dense/sparse flash-attn guarantees 2 WGs/CU.
//  - Wave-cooperative vectorized K (uint4) and V (uint2 transposed) page loads
//    with uniform SGPR page pointers per 4-token block.
//  - 256-thread (8-wave) parallel online softmax via wave_max/wave_sum.
//  - 32-query x 64-block BF16-WMMA indexer score GEMM (8x less bkey HBM traffic,
//    12 KiB LDS, register-only ReLU + 4-head sum, 16-byte aligned score_stride
//    so k_qsa_radix_select always takes its vec4 fast path).
//  - Single full-chunk sparse_wmma launch (all_sel_blocks in workspace) instead
//    of 43x tiny 96-WG launches.
//  - Per-token shared RoPE sin/cos in prep_q, kv_append, and prep_idx_q.
#include "ember/kernels_qsa_prefill.h"
#include "ember/quant.h"

#include "hip_common.h"
#include "qsa_bkey.h"
#include "wmma_traits.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ember::kern {
namespace embdev = ::ember::dev;
namespace wmma = ::ember::dev::wmma;

#define EMBER_QSAP_LAUNCH(kern, grid, block, smem, stream, ...)                       \
    do {                                                                              \
        kern<<<(grid), (block), (smem), (stream)>>>(__VA_ARGS__);                     \
        const hipError_t e_ = hipGetLastError();                                      \
        if (e_ != hipSuccess) {                                                       \
            throw std::runtime_error(std::string("HIP launch error at ") + __FILE__ + \
                                     ":" + std::to_string(__LINE__) + ": " #kern     \
                                     + ": " + hipGetErrorString(e_));                \
        }                                                                             \
    } while (0)

#define EMBER_QSAP_CHECK(expr)                                                        \
    do {                                                                              \
        const hipError_t e_ = (expr);                                                 \
        if (e_ != hipSuccess) {                                                       \
            throw std::runtime_error(std::string("HIP error at ") + __FILE__ + ":" +  \
                                     std::to_string(__LINE__) + ": " +                \
                                     hipGetErrorString(e_));                          \
        }                                                                             \
    } while (0)

namespace {

constexpr uint32_t kBlock = 256;
constexpr uint32_t kMaxScoreQTile = 256;
constexpr uint32_t kMinScoreQTile = 32;
constexpr size_t   kScoreTileBudgetBytes = 32ull << 20; // 32 MiB cap (64Q-aligned tiles when budget allows)
constexpr uint32_t kDenseBQ = 16;      // dense flash-attn query tile
constexpr uint32_t kDenseBKV = 32;     // dense/sparse flash-attn KV tile
constexpr uint32_t kMaxSparseSplits = 4;
constexpr uint32_t kSparseSplitThresh = 24; // use split-K only when T_sparse < 24

// ---------------------------------------------------------------------------
// Conversion, quantisation, and TokenPool helpers (matching kernels_qsa.hip)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float x) {
    uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t((bits >> 16) | 0x0040u);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return uint16_t(bits >> 16);
}

__device__ __forceinline__ __bf16 bf16_from_bits(uint16_t u) {
    union {
        uint16_t u;
        __bf16 b;
    } v;
    v.u = u;
    return v.b;
}

__device__ __forceinline__ __bf16 f32_to_bf16(float x) {
    return bf16_from_bits(f32_to_bf16_bits(x));
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits_finite(float x) {
    uint32_t bits = __float_as_uint(x);
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    return uint16_t(bits >> 16);
}

__device__ __forceinline__ uint32_t pack_2bf16_finite(float a, float b) {
    return uint32_t(f32_to_bf16_bits_finite(a)) | (uint32_t(f32_to_bf16_bits_finite(b)) << 16);
}

// Bit-exact for products of E2M1 (<=2 sig bits) x UE4M3 (<=4 sig bits): <=6 sig bits
// fit strictly inside BF16's 8 sig bits, so the low 16 bits of the fp32 product are 0.
__device__ __forceinline__ uint16_t f32_to_bf16_bits_exact(float x) {
    return uint16_t(__float_as_uint(x) >> 16);
}

__device__ __forceinline__ uint32_t pack_2bf16_exact(float a, float b) {
    return (__float_as_uint(a) >> 16) | (__float_as_uint(b) & 0xFFFF0000u);
}

__device__ __forceinline__ uint16_t f32_to_fp16_bits(float x) {
    return __half_as_ushort(__float2half(x));
}

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ uint8_t f32_to_ue4m3(float s) {
    if (!(s > 0.0f)) return 0u;
    if (s >= 448.0f) return 0x7Eu;
    if (s < 0.015625f) {
        int man = int(rintf(s * 512.0f));
        if (man < 1) man = 1;
        if (man >= 8) return 0x08u;
        return uint8_t(man);
    }
    const uint32_t fbits = __float_as_uint(s);
    const int fexp = int((fbits >> 23) & 0xFFu) - 127;
    int exp = fexp + 7;
    int man = int(rintf(float(fbits & 0x7FFFFFu) / float(1u << 20)));
    if (man == 8) {
        man = 0;
        ++exp;
    }
    const uint32_t code = (uint32_t(exp) << 3) | uint32_t(man);
    return code >= 0x7Fu ? uint8_t(0x7Eu) : uint8_t(code);
}

__device__ __forceinline__ float ue4m3_to_f32_half(uint8_t x) {
    const uint32_t u = x & 0x7Fu;
    const float normal = __uint_as_float((((u >> 3) + 119u) << 23) | ((u & 7u) << 20));
    const float sub = float(u) * (1.0f / 1024.0f);
    const float val = (u < 8u) ? sub : normal;
    return (u == 0x7Fu) ? 0.0f : val;
}

__device__ __forceinline__ uint32_t f32_to_e2m1_nibble(float x, float d_half) {
    if (d_half <= 0.0f) return 0u;
    const float v = fabsf(x) / d_half;
    uint32_t mag;
    if (v < 0.5f)       mag = 0u;
    else if (v < 1.5f)  mag = 1u;
    else if (v < 2.5f)  mag = 2u;
    else if (v < 3.5f)  mag = 3u;
    else if (v < 5.0f)  mag = 4u;
    else if (v < 7.0f)  mag = 5u;
    else if (v < 10.0f) mag = 6u;
    else                mag = 7u;
    return (x < 0.0f && mag > 0u) ? (mag | 8u) : mag;
}

// Branchless bit-packed LUT for E2M1 nibbles:
// {0, 1, 2, 3, 4, 6, 8, 12} with bit 3 as sign (0 for nib==8).
__device__ __forceinline__ float k_fp4_val(uint32_t nib) {
    const int32_t mag = int32_t((0xC8643210u >> ((nib & 7u) * 4u)) & 0xFu);
    return float((nib & 8u) ? -mag : mag);
}

__device__ __forceinline__ float wave_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ float wave_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ __forceinline__ float halfwave16_max(float v) {
    for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ __forceinline__ float block_sum_256(float* s_w, float val, uint32_t tid) {
    const float ws = wave_sum(val);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (lane == 0u) s_w[wave] = ws;
    __syncthreads();
    return ((s_w[0] + s_w[1]) + (s_w[2] + s_w[3])) + ((s_w[4] + s_w[5]) + (s_w[6] + s_w[7]));
}

__device__ __forceinline__ float block_sum_128(float* s_w, float val, uint32_t tid) {
    const float ws = wave_sum(val);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (lane == 0u) s_w[wave] = ws;
    __syncthreads();
    return (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]);
}

__device__ __forceinline__ uint8_t* get_page_ptr(const QsaPoolView& pv, uint32_t slot,
                                                 uint32_t page_idx) {
    const int32_t g = pv.page_table[size_t(slot) * pv.max_pages_per_slot + page_idx];
    return pv.arena_base + uint64_t(g) * pv.granule_bytes;
}

__device__ __forceinline__ uint64_t page_k_off(const KvLayout& l, uint32_t qsa_layer,
                                               uint32_t tok_in_page) {
    return uint64_t(qsa_layer) * l.layer_stride + uint64_t(tok_in_page) * l.k_tok_bytes;
}

__device__ __forceinline__ uint64_t page_v_off(const KvLayout& l, uint32_t qsa_layer,
                                               uint32_t tok_in_page) {
    return uint64_t(qsa_layer) * l.layer_stride +
           uint64_t(l.k_tok_bytes) * l.page_tokens +
           uint64_t(tok_in_page) * l.v_tok_bytes;
}

__device__ inline uint64_t page_bkey_off(const KvLayout& l, uint32_t qsa_layer,
                                         uint32_t blk_in_page) {
    return uint64_t(qsa_layer) * l.layer_stride +
           uint64_t(l.k_tok_bytes + l.v_tok_bytes) * l.page_tokens +
           uint64_t(blk_in_page) * (l.bkey_layer_bytes / l.blocks_per_page);
}

// ---------------------------------------------------------------------------
// HostTiered addressing (mirrors kernels_qsa.hip; see KvStorageMode)
// Legacy bkey/cold/hot: [slot][layer][...]. Shared one-pool host layout
// (host_shared_pool): [layer][...] pool-wide, pool block = span_start[slot] +
// local block, hot cache/dir/owner/clock shared across slots per QSA layer.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint64_t ht_ls(const QsaPoolView& pv, uint32_t slot, uint32_t layer) {
    return uint64_t(slot) * pv.kv_layout.qsa_layers + layer;
}

// Pool-global block for a stream-local block (see kernels_qsa.hip ht_gblk).
__device__ __forceinline__ uint64_t ht_gblk(const QsaPoolView& pv, uint32_t slot,
                                            uint64_t local_blk) {
    return pv.host_shared_pool ? uint64_t(pv.span_start[slot]) + local_blk : local_blk;
}

__device__ __forceinline__ uint8_t* ht_bkey_ptr(const QsaPoolView& pv, uint32_t slot,
                                                uint32_t layer, uint64_t blk) {
    if (pv.host_shared_pool) {
        return pv.bkey_base +
               (uint64_t(layer) * pv.bkey_max_blocks + ht_gblk(pv, slot, blk)) * pv.bkey_stride;
    }
    return pv.bkey_base + (ht_ls(pv, slot, layer) * pv.bkey_max_blocks + blk) * pv.bkey_stride;
}

__device__ __forceinline__ int32_t ht_hot_lookup(const QsaPoolView& pv, uint32_t slot,
                                                 uint32_t layer, uint32_t blk) {
    if (pv.host_shared_pool) {
        const uint64_t gblk = ht_gblk(pv, slot, blk);
        if (gblk >= pv.bkey_max_blocks) return -1;
        return pv.hot_dir[uint64_t(layer) * pv.bkey_max_blocks + gblk];
    }
    if (blk >= pv.bkey_max_blocks) return -1;
    return pv.hot_dir[ht_ls(pv, slot, layer) * pv.bkey_max_blocks + blk];
}

__device__ __forceinline__ uint8_t* ht_hot_block(const QsaPoolView& pv, uint32_t slot,
                                                 uint32_t layer, uint32_t hot_slot) {
    if (pv.host_shared_pool) {
        return pv.hot_cache +
               (uint64_t(layer) * pv.hot_blocks + hot_slot) * pv.kv_block_bytes;
    }
    return pv.hot_cache +
           (ht_ls(pv, slot, layer) * pv.hot_blocks + hot_slot) * pv.kv_block_bytes;
}

__device__ __forceinline__ uint8_t* ht_cold_block(const QsaPoolView& pv, uint32_t slot,
                                                  uint32_t layer, uint32_t blk) {
    if (pv.host_shared_pool) {
        return pv.cold_kv + (uint64_t(layer) * pv.bkey_max_blocks + ht_gblk(pv, slot, blk)) *
                                pv.kv_block_bytes;
    }
    return pv.cold_kv +
           (ht_ls(pv, slot, layer) * pv.bkey_max_blocks + blk) * pv.kv_block_bytes;
}

// ---------------------------------------------------------------------------
// Slim, pre-folded QSA attention KV view.
// The hot dense/sparse WMMA kernels do not need the full QsaPoolView (which
// carries page/key/state metadata for every other QSA kernel); each template
// instantiation carries only the exact base pointers & strides its path reads,
// letting the compiler keep all live kernel scalars in SGPRs with zero SGPR
// spills on gfx11 and gfx12.
// ---------------------------------------------------------------------------
template <bool HOST_TIERED>
struct QsaKvAttnView;

template <>
struct QsaKvAttnView<false> {
    // VRAM-resident (page-table) addressing.
    const uint8_t* arena_base;
    const int32_t* page_table_slot; // pv.page_table + slot * max_pages_per_slot
    uint64_t granule_bytes;
    uint64_t k_tok_bytes;
    uint64_t v_tok_bytes;
    uint64_t layer_k_off;           // layer * layer_stride
    uint64_t layer_v_off;           // layer * layer_stride + page_tokens * k_tok_bytes
    uint32_t blocks_per_page;
};

template <>
struct QsaKvAttnView<true> {
    // HostTiered addressing (pre-folded slot/layer bases).
    const uint8_t* cold_kv_layer;
    const uint8_t* hot_cache_layer;
    const int32_t* hot_dir_layer;
    const uint32_t* span_start_slot; // pv.span_start + slot (shared pool only)
    uint64_t kv_block_bytes;
    uint64_t k_tok_bytes;
    uint64_t v_tok_bytes;
    uint32_t bkey_max_blocks;
    uint32_t host_shared_pool;
};

template <bool HOST_TIERED>
inline QsaKvAttnView<HOST_TIERED> make_kv_attn_view(const QsaPoolView& pv, uint32_t slot,
                                                    uint32_t layer) {
    QsaKvAttnView<HOST_TIERED> v{};
    v.k_tok_bytes = pv.kv_layout.k_tok_bytes;
    v.v_tok_bytes = pv.kv_layout.v_tok_bytes;
    if constexpr (HOST_TIERED) {
        v.kv_block_bytes = pv.kv_block_bytes;
        v.bkey_max_blocks = pv.bkey_max_blocks;
        v.host_shared_pool = pv.host_shared_pool ? 1u : 0u;
        if (pv.host_shared_pool) {
            v.span_start_slot = pv.span_start ? (pv.span_start + slot) : nullptr;
            v.hot_dir_layer = pv.hot_dir + uint64_t(layer) * pv.bkey_max_blocks;
            v.hot_cache_layer = pv.hot_cache +
                uint64_t(layer) * pv.hot_blocks * pv.kv_block_bytes;
            v.cold_kv_layer = pv.cold_kv +
                uint64_t(layer) * pv.bkey_max_blocks * pv.kv_block_bytes;
        } else {
            const uint64_t ls = uint64_t(slot) * pv.kv_layout.qsa_layers + layer;
            v.span_start_slot = nullptr;
            v.hot_dir_layer = pv.hot_dir + ls * pv.bkey_max_blocks;
            v.hot_cache_layer = pv.hot_cache + ls * pv.hot_blocks * pv.kv_block_bytes;
            v.cold_kv_layer = pv.cold_kv + ls * pv.bkey_max_blocks * pv.kv_block_bytes;
        }
    } else {
        v.arena_base = pv.arena_base;
        v.page_table_slot = pv.page_table
            ? (pv.page_table + size_t(slot) * pv.max_pages_per_slot) : nullptr;
        v.granule_bytes = pv.granule_bytes;
        v.layer_k_off = uint64_t(layer) * pv.kv_layout.layer_stride;
        v.layer_v_off = v.layer_k_off +
                        pv.kv_layout.k_tok_bytes * uint64_t(pv.kv_layout.page_tokens);
        v.blocks_per_page = pv.kv_layout.blocks_per_page;
    }
    return v;
}

// K/V base of the 4-token group holding block `blk` (HOST_TIERED selected at compile time).
template <bool HOST_TIERED>
__device__ __forceinline__ void kv_group_bases(const QsaKvAttnView<HOST_TIERED>& v, uint32_t blk,
                                               const uint8_t** k_out, const uint8_t** v_out) {
    if constexpr (HOST_TIERED) {
        // Use VRAM hot cache when resident (960 GB/s); fall back to mapped cold store otherwise.
        // Promotion runs strictly between kernel launches, so there is zero intra-tile eviction hazard.
        uint64_t gblk = uint64_t(blk);
        if (v.host_shared_pool) {
            gblk += uint64_t(*v.span_start_slot);
        }
        const int32_t hs = (gblk < v.bkey_max_blocks)
            ? v.hot_dir_layer[gblk] : -1;
        const uint8_t* base = (hs >= 0)
            ? (v.hot_cache_layer + uint64_t(uint32_t(hs)) * v.kv_block_bytes)
            : (v.cold_kv_layer + gblk * v.kv_block_bytes);
        *k_out = base;
        *v_out = base + 4ull * v.k_tok_bytes;
        return;
    } else {
        const uint32_t bpp = v.blocks_per_page;
        const uint32_t page_idx = blk / bpp;
        const uint32_t tok_in_page = (blk % bpp) * 4u;
        const uint8_t* page =
            v.arena_base + uint64_t(v.page_table_slot[page_idx]) * v.granule_bytes;
        *k_out = page + v.layer_k_off + uint64_t(tok_in_page) * v.k_tok_bytes;
        *v_out = page + v.layer_v_off + uint64_t(tok_in_page) * v.v_tok_bytes;
    }
}

// Per-token K/V base (generic / unaligned paths).
template <bool HOST_TIERED>
__device__ __forceinline__ void kv_tok_bases(const QsaKvAttnView<HOST_TIERED>& v, uint64_t tok,
                                             const uint8_t** k_out, const uint8_t** v_out) {
    const uint8_t* kb = nullptr;
    const uint8_t* vb = nullptr;
    kv_group_bases<HOST_TIERED>(v, uint32_t(tok >> 2), &kb, &vb);
    const uint32_t u = uint32_t(tok & 3ull);
    *k_out = kb + uint64_t(u) * v.k_tok_bytes;
    *v_out = vb + uint64_t(u) * v.v_tok_bytes;
}

// Resolve one sparse token's K/V base from the selected-block table.
template <bool HOST_TIERED>
__device__ __forceinline__ void kv_sparse_tok_bases(
    const QsaKvAttnView<HOST_TIERED>& v, const int32_t* sel_blk, uint32_t idx_s,
    uint32_t n_budget_toks, uint32_t nc, uint32_t block_size,
    const uint8_t** k_out, const uint8_t** v_out) {
    uint64_t tok_idx;
    if (idx_s < n_budget_toks) {
        const int32_t b = sel_blk[idx_s >> 2];
        tok_idx = (uint64_t(uint32_t(b)) << 2) | (idx_s & 3u);
    } else {
        tok_idx = uint64_t(nc) * block_size + (idx_s - n_budget_toks);
    }
    kv_tok_bases<HOST_TIERED>(v, tok_idx, k_out, v_out);
}

// Quantised K/V store into one destination (page or cold block), with optional
// write-through to a second destination (hot block) without re-quantising.
template <KvType KV>
__device__ __forceinline__ void kv_store_quant(uint8_t* k_dst_base, uint8_t* v_dst_base,
                                               uint32_t kvh, float k_val, float v_val,
                                               uint32_t head_dim, uint32_t head_dim_v,
                                               uint32_t tid, uint8_t* k_dst2 = nullptr,
                                               uint8_t* v_dst2 = nullptr) {
    if constexpr (KV == KvType::BF16) {
        if (tid < head_dim) {
            const uint16_t kb = f32_to_bf16_bits(k_val);
            reinterpret_cast<uint16_t*>(k_dst_base)[size_t(kvh) * head_dim + tid] = kb;
            if (k_dst2) {
                reinterpret_cast<uint16_t*>(k_dst2)[size_t(kvh) * head_dim + tid] = kb;
            }
        }
        if (tid < head_dim_v) {
            const uint16_t vb = f32_to_bf16_bits(v_val);
            reinterpret_cast<uint16_t*>(v_dst_base)[size_t(kvh) * head_dim_v + tid] = vb;
            if (v_dst2) {
                reinterpret_cast<uint16_t*>(v_dst2)[size_t(kvh) * head_dim_v + tid] = vb;
            }
        }
    } else if constexpr (KV == KvType::Q8) {
        const uint32_t wave = tid >> 5;
        const uint32_t lane = tid & 31u;
        if (tid < head_dim) {
            block_q8_0* kb =
                reinterpret_cast<block_q8_0*>(k_dst_base) + kvh * (head_dim / QK8_0);
            const float amax = wave_max(fabsf(k_val));
            const float d = amax / 127.0f;
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = int(rintf(k_val * id));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            const uint16_t db = (lane == 0u) ? f32_to_fp16_bits(d) : 0u;
            if (lane == 0u) kb[wave].d = db;
            kb[wave].qs[lane] = int8_t(q);
            if (k_dst2) {
                block_q8_0* kb2 =
                    reinterpret_cast<block_q8_0*>(k_dst2) + kvh * (head_dim / QK8_0);
                if (lane == 0u) kb2[wave].d = db;
                kb2[wave].qs[lane] = int8_t(q);
            }
        }
        if (tid < head_dim_v) {
            block_q8_0* vb =
                reinterpret_cast<block_q8_0*>(v_dst_base) + kvh * (head_dim_v / QK8_0);
            const float amax = wave_max(fabsf(v_val));
            const float d = amax / 127.0f;
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = int(rintf(v_val * id));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            const uint16_t db = (lane == 0u) ? f32_to_fp16_bits(d) : 0u;
            if (lane == 0u) vb[wave].d = db;
            vb[wave].qs[lane] = int8_t(q);
            if (v_dst2) {
                block_q8_0* vb2 =
                    reinterpret_cast<block_q8_0*>(v_dst2) + kvh * (head_dim_v / QK8_0);
                if (lane == 0u) vb2[wave].d = db;
                vb2[wave].qs[lane] = int8_t(q);
            }
        }
    } else { // KvType::NVFP4
        const uint32_t sb = tid >> 6;
        const uint32_t sub = (tid >> 4) & 3u;
        const uint32_t e = tid & 15u;
        if (tid < head_dim) {
            block_nvfp4* kb =
                reinterpret_cast<block_nvfp4*>(k_dst_base) + kvh * (head_dim / QK_NVFP4);
            const float amax = halfwave16_max(fabsf(k_val));
            const uint8_t code = f32_to_ue4m3(amax / 6.0f);
            const float d_half = ue4m3_to_f32_half(code);
            const uint32_t nib = f32_to_e2m1_nibble(k_val, d_half);
            const uint32_t partner = __shfl_xor(nib, 8, 32);
            const uint8_t pk = uint8_t(nib | (partner << 4));
            if (e == 0u) kb[sb].d[sub] = code;
            if (e < 8u) kb[sb].qs[sub * 8u + e] = pk;
            if (k_dst2) {
                block_nvfp4* kb2 =
                    reinterpret_cast<block_nvfp4*>(k_dst2) + kvh * (head_dim / QK_NVFP4);
                if (e == 0u) kb2[sb].d[sub] = code;
                if (e < 8u) kb2[sb].qs[sub * 8u + e] = pk;
            }
        }
        if (tid < head_dim_v) {
            block_nvfp4* vb =
                reinterpret_cast<block_nvfp4*>(v_dst_base) + kvh * (head_dim_v / QK_NVFP4);
            const float amax = halfwave16_max(fabsf(v_val));
            const uint8_t code = f32_to_ue4m3(amax / 6.0f);
            const float d_half = ue4m3_to_f32_half(code);
            const uint32_t nib = f32_to_e2m1_nibble(v_val, d_half);
            const uint32_t partner = __shfl_xor(nib, 8, 32);
            const uint8_t pk = uint8_t(nib | (partner << 4));
            if (e == 0u) vb[sb].d[sub] = code;
            if (e < 8u) vb[sb].qs[sub * 8u + e] = pk;
            if (v_dst2) {
                block_nvfp4* vb2 =
                    reinterpret_cast<block_nvfp4*>(v_dst2) + kvh * (head_dim_v / QK_NVFP4);
                if (e == 0u) vb2[sb].d[sub] = code;
                if (e < 8u) vb2[sb].qs[sub * 8u + e] = pk;
            }
        }
    }
}

// Write-through append of one token (cold block always, hot block when resident).
template <KvType KV>
__device__ __forceinline__ void kv_append_token(const QsaPoolView& pv, uint32_t slot,
                                                uint64_t pos, uint32_t layer, uint32_t kvh,
                                                float k_val, float v_val, uint32_t head_dim,
                                                uint32_t head_dim_v, uint32_t tid) {
    if (pv.host_tiered) {
        const uint32_t blk = uint32_t(pos >> 2);
        const uint32_t u = uint32_t(pos & 3ull);
        const uint64_t k_tok = pv.kv_layout.k_tok_bytes;
        const uint64_t v_tok = pv.kv_layout.v_tok_bytes;
        uint8_t* cb = ht_cold_block(pv, slot, layer, blk);
        const int32_t hs = ht_hot_lookup(pv, slot, layer, blk);
        uint8_t* hb = (hs >= 0) ? ht_hot_block(pv, slot, layer, uint32_t(hs)) : nullptr;
        kv_store_quant<KV>(cb + u * k_tok, cb + 4u * k_tok + u * v_tok, kvh, k_val, v_val,
                           head_dim, head_dim_v, tid, hb ? (hb + u * k_tok) : nullptr,
                           hb ? (hb + 4u * k_tok + u * v_tok) : nullptr);
        return;
    }
    const uint32_t page_tokens = pv.kv_layout.page_tokens;
    const uint32_t page_idx = uint32_t(pos / page_tokens);
    const uint32_t tok_in_page = uint32_t(pos % page_tokens);
    uint8_t* page = get_page_ptr(pv, slot, page_idx);
    kv_store_quant<KV>(page + page_k_off(pv.kv_layout, layer, tok_in_page),
                       page + page_v_off(pv.kv_layout, layer, tok_in_page), kvh, k_val, v_val,
                       head_dim, head_dim_v, tid);
}

__device__ __forceinline__ uint16_t* get_open_key_ptr(const QsaPoolView& pv, uint32_t slot,
                                                      uint32_t qsa_layer, uint32_t j,
                                                      uint32_t block_size, uint32_t idx_dim) {
    uint8_t* base = pv.slot_states_base + uint64_t(slot) * pv.slot_stride_bytes + pv.open_keys_off;
    const size_t elem_off = (size_t(qsa_layer) * (block_size - 1u) + j) * idx_dim;
    return reinterpret_cast<uint16_t*>(base) + elem_off;
}

template <KvType KV>
__device__ __forceinline__ float load_kv_elem_f32(const uint8_t* base, uint32_t kvh, uint32_t d,
                                                  uint32_t dim) {
    if (d >= dim) return 0.0f;
    if constexpr (KV == KvType::BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(base) + size_t(kvh) * dim;
        return embdev::bf16_to_f32(p[d]);
    } else if constexpr (KV == KvType::Q8) {
        const uint32_t wave = d >> 5;
        const uint32_t lane = d & 31u;
        const block_q8_0* b = reinterpret_cast<const block_q8_0*>(base) + kvh * (dim / QK8_0);
        return fp16_bits_to_f32(b[wave].d) * float(b[wave].qs[lane]);
    } else {
        const uint32_t sb = d >> 6;
        const uint32_t sub = (d >> 4) & 3u;
        const uint32_t e = d & 15u;
        const block_nvfp4* b =
            reinterpret_cast<const block_nvfp4*>(base) + kvh * (dim / QK_NVFP4);
        const float dh = ue4m3_to_f32_half(b[sb].d[sub]);
        const uint8_t pk = b[sb].qs[sub * 8u + (e & 7u)];
        const uint32_t nib = (e < 8u) ? (pk & 0xFu) : (pk >> 4);
        return k_fp4_val(nib) * dh;
    }
}

template <KvType KV>
__device__ __forceinline__ uint16_t load_kv_elem_bf16_bits(const uint8_t* base, uint32_t kvh,
                                                           uint32_t d, uint32_t dim) {
    if (d >= dim) return 0u;
    if constexpr (KV == KvType::BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(base) + size_t(kvh) * dim;
        return p[d];
    } else if constexpr (KV == KvType::NVFP4) {
        return f32_to_bf16_bits_exact(load_kv_elem_f32<KV>(base, kvh, d, dim));
    } else {
        return f32_to_bf16_bits_finite(load_kv_elem_f32<KV>(base, kvh, d, dim));
    }
}

// Vectorised load of 8 consecutive bf16 elements [d0 .. d0+7] (d0 multiple of 8) into uint4.
template <KvType KV>
__device__ __forceinline__ uint4 load_kv_vec8_bf16(const uint8_t* base, uint32_t kvh, uint32_t d0,
                                                   uint32_t dim) {
    if (d0 >= dim) return make_uint4(0u, 0u, 0u, 0u);
    if (d0 + 8u <= dim) {
        if constexpr (KV == KvType::BF16) {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(base) + size_t(kvh) * dim + d0;
            uint4 v;
            if ((reinterpret_cast<uintptr_t>(p) & 15ull) == 0ull) {
                v = *reinterpret_cast<const uint4*>(p);
            } else {
                v.x = uint32_t(p[0]) | (uint32_t(p[1]) << 16);
                v.y = uint32_t(p[2]) | (uint32_t(p[3]) << 16);
                v.z = uint32_t(p[4]) | (uint32_t(p[5]) << 16);
                v.w = uint32_t(p[6]) | (uint32_t(p[7]) << 16);
            }
            return v;
        } else if constexpr (KV == KvType::Q8) {
            const uint32_t blk = d0 >> 5;
            const uint32_t off = d0 & 31u;
            const block_q8_0* b =
                reinterpret_cast<const block_q8_0*>(base) + kvh * (dim / QK8_0) + blk;
            const float sc = fp16_bits_to_f32(b->d);
            // block_q8_0 is 34 bytes (2-byte aligned); load 4 x uint16_t safely.
            const uint16_t* qp = reinterpret_cast<const uint16_t*>(b->qs + off);
            const uint16_t p0 = qp[0], p1 = qp[1], p2 = qp[2], p3 = qp[3];
            const float v0 = float(int8_t(p0 & 0xFFu)) * sc;
            const float v1 = float(int8_t(p0 >> 8)) * sc;
            const float v2 = float(int8_t(p1 & 0xFFu)) * sc;
            const float v3 = float(int8_t(p1 >> 8)) * sc;
            const float v4 = float(int8_t(p2 & 0xFFu)) * sc;
            const float v5 = float(int8_t(p2 >> 8)) * sc;
            const float v6 = float(int8_t(p3 & 0xFFu)) * sc;
            const float v7 = float(int8_t(p3 >> 8)) * sc;
            return make_uint4(pack_2bf16_finite(v0, v1), pack_2bf16_finite(v2, v3),
                              pack_2bf16_finite(v4, v5), pack_2bf16_finite(v6, v7));
        } else { // KvType::NVFP4
            const uint32_t sb = d0 >> 6;
            const uint32_t sub = (d0 >> 4) & 3u;
            const uint32_t hi = (d0 >> 3) & 1u;
            const block_nvfp4* b =
                reinterpret_cast<const block_nvfp4*>(base) + kvh * (dim / QK_NVFP4) + sb;
            const float dh = ue4m3_to_f32_half(b->d[sub]);
            // sizeof(block_nvfp4) == 36 (4-byte aligned), qs starts at offset 4.
            const uint32_t* qp = reinterpret_cast<const uint32_t*>(b->qs + sub * 8u);
            const uint32_t w0 = qp[0] >> (hi * 4u);
            const uint32_t w1 = qp[1] >> (hi * 4u);
            const float v0 = k_fp4_val(w0 & 0xFu) * dh;
            const float v1 = k_fp4_val((w0 >> 8) & 0xFu) * dh;
            const float v2 = k_fp4_val((w0 >> 16) & 0xFu) * dh;
            const float v3 = k_fp4_val((w0 >> 24) & 0xFu) * dh;
            const float v4 = k_fp4_val(w1 & 0xFu) * dh;
            const float v5 = k_fp4_val((w1 >> 8) & 0xFu) * dh;
            const float v6 = k_fp4_val((w1 >> 16) & 0xFu) * dh;
            const float v7 = k_fp4_val((w1 >> 24) & 0xFu) * dh;
            return make_uint4(pack_2bf16_exact(v0, v1), pack_2bf16_exact(v2, v3),
                              pack_2bf16_exact(v4, v5), pack_2bf16_exact(v6, v7));
        }
    }
    uint16_t tmp[8];
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        tmp[i] = load_kv_elem_bf16_bits<KV>(base, kvh, d0 + i, dim);
    }
    return make_uint4(uint32_t(tmp[0]) | (uint32_t(tmp[1]) << 16),
                      uint32_t(tmp[2]) | (uint32_t(tmp[3]) << 16),
                      uint32_t(tmp[4]) | (uint32_t(tmp[5]) << 16),
                      uint32_t(tmp[6]) | (uint32_t(tmp[7]) << 16));
}

// Interleaved 3-D M-RoPE position selector (matches HF Qwen4ExpTextRotaryEmbedding::recomposition_frequencies).
// mrope_section = [sec_t, sec_h, sec_w] (e.g. [11, 11, 10] for half_r = 32):
//   pair_idx % 3 == 1 && pair_idx < sec_h * 3 -> pos_h
//   pair_idx % 3 == 2 && pair_idx < sec_w * 3 -> pos_w
//   otherwise                                  -> pos_t
__device__ __forceinline__ int64_t mrope_select_pos(uint32_t pair_idx, int64_t pos_t, int64_t pos_h,
                                                    int64_t pos_w, uint32_t sec_h, uint32_t sec_w) {
    const uint32_t r = pair_idx % 3u;
    if (r == 1u && pair_idx < sec_h * 3u) return pos_h;
    if (r == 2u && pair_idx < sec_w * 3u) return pos_w;
    return pos_t;
}

// ---------------------------------------------------------------------------
// Kernel 1: Q RMSNorm + partial RoPE -> q_normed_bf16[T][nh][head_dim] bf16
//   1 WG per token t computes RoPE sin/cos ONCE in fp64 and loops over nh heads
//   (16x fewer fp64 pow/sincos calls, bit-exact to kernels_qsa.hip).
// Grid: (T), Block: 256
// ---------------------------------------------------------------------------
__global__ void k_qsa_prefill_prep_q(const float* __restrict__ qg,
                                     const float* __restrict__ q_norm_w,
                                     uint16_t* __restrict__ q_out, uint64_t pos_start, uint32_t T,
                                     uint32_t nh, uint32_t head_dim, uint32_t rope_dims,
                                     double rope_theta, float eps,
                                     const int32_t* __restrict__ pos_thw, int64_t rope_delta,
                                     uint32_t mrope_sec_h, uint32_t mrope_sec_w) {
    __shared__ float s_w[8];
    __shared__ float s_cos[64];
    __shared__ float s_sin[64];
    __shared__ float rope_buf[128];

    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t half_r = rope_dims >> 1;

    if (tid < half_r) {
        int64_t rpos;
        if (pos_thw) {
            const int64_t pt = int64_t(pos_thw[size_t(t) * 3u + 0u]);
            const int64_t ph = int64_t(pos_thw[size_t(t) * 3u + 1u]);
            const int64_t pw = int64_t(pos_thw[size_t(t) * 3u + 2u]);
            rpos = mrope_select_pos(tid, pt, ph, pw, mrope_sec_h, mrope_sec_w);
        } else {
            rpos = int64_t(pos_start + t) + rope_delta;
        }
        const double inv_freq = pow(rope_theta, -double(2u * tid) / double(rope_dims));
        const double angle = double(rpos) * inv_freq;
        double s_d, c_d;
        sincos(angle, &s_d, &c_d);
        s_cos[tid] = float(c_d);
        s_sin[tid] = float(s_d);
    }
    const float nw = (tid < head_dim) ? q_norm_w[tid] : 0.0f;
    __syncthreads();

    const float c_f = (tid < half_r) ? s_cos[tid] : 0.0f;
    const float s_f = (tid < half_r) ? s_sin[tid] : 0.0f;

    for (uint32_t h = 0; h < nh; ++h) {
        const float* src = qg + (size_t(t) * nh + h) * (2u * head_dim);
        uint16_t* dst = q_out + (size_t(t) * nh + h) * head_dim;

        const float x_val = (tid < head_dim) ? src[tid] : 0.0f;
        const float mean_sq = block_sum_256(s_w, x_val * x_val, tid) / float(head_dim);
        const float inv = rsqrtf(mean_sq + eps);
        const float xn = x_val * inv * nw;
        if (tid < rope_dims) rope_buf[tid] = xn;
        __syncthreads();

        if (tid < half_r) {
            const float x1 = rope_buf[tid];
            const float x2 = rope_buf[tid + half_r];
            dst[tid] = f32_to_bf16_bits(x1 * c_f - x2 * s_f);
            dst[tid + half_r] = f32_to_bf16_bits(x2 * c_f + x1 * s_f);
        } else if (tid >= rope_dims && tid < head_dim) {
            dst[tid] = f32_to_bf16_bits(xn);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: K RMSNorm + partial RoPE + KV append into TokenPool (BF16/Q8/NVFP4)
//   1 WG per token t computes RoPE sin/cos ONCE in fp64 and loops over nkv heads.
// Grid: (T), Block: 256
// ---------------------------------------------------------------------------
template <KvType KV>
__global__ void k_qsa_prefill_kv_append(const float* __restrict__ k_in,
                                        const float* __restrict__ v_in,
                                        const float* __restrict__ k_norm_w, QsaPoolView pv,
                                        uint32_t slot, uint64_t pos_start, uint32_t T, uint32_t nkv,
                                        uint32_t head_dim, uint32_t head_dim_v, uint32_t rope_dims,
                                        double rope_theta, float eps, uint32_t qsa_layer_idx,
                                        const int32_t* __restrict__ pos_thw, int64_t rope_delta,
                                        uint32_t mrope_sec_h, uint32_t mrope_sec_w) {
    __shared__ float s_w[8];
    __shared__ float s_cos[64];
    __shared__ float s_sin[64];
    __shared__ float rope_buf[128];

    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t half_r = rope_dims >> 1;

    const uint64_t pos = pos_start + t;

    if (tid < half_r) {
        int64_t rpos;
        if (pos_thw) {
            const int64_t pt = int64_t(pos_thw[size_t(t) * 3u + 0u]);
            const int64_t ph = int64_t(pos_thw[size_t(t) * 3u + 1u]);
            const int64_t pw = int64_t(pos_thw[size_t(t) * 3u + 2u]);
            rpos = mrope_select_pos(tid, pt, ph, pw, mrope_sec_h, mrope_sec_w);
        } else {
            rpos = int64_t(pos) + rope_delta;
        }
        const double inv_freq = pow(rope_theta, -double(2u * tid) / double(rope_dims));
        const double angle = double(rpos) * inv_freq;
        double s_d, c_d;
        sincos(angle, &s_d, &c_d);
        s_cos[tid] = float(c_d);
        s_sin[tid] = float(s_d);
    }
    const float nw = (tid < head_dim) ? k_norm_w[tid] : 0.0f;
    __syncthreads();

    const float c_f = (tid < half_r) ? s_cos[tid] : 0.0f;
    const float s_f = (tid < half_r) ? s_sin[tid] : 0.0f;

    for (uint32_t kvh = 0; kvh < nkv; ++kvh) {
        const float* ks = k_in + (size_t(t) * nkv + kvh) * head_dim;
        const float x_val = (tid < head_dim) ? ks[tid] : 0.0f;
        const float mean_sq = block_sum_256(s_w, x_val * x_val, tid) / float(head_dim);
        const float inv = rsqrtf(mean_sq + eps);
        float k_val = x_val * inv * nw;
        if (tid < rope_dims) rope_buf[tid] = k_val;
        __syncthreads();

        if (tid < half_r) {
            const float x1 = rope_buf[tid];
            const float x2 = rope_buf[tid + half_r];
            rope_buf[tid] = x1 * c_f - x2 * s_f;
            rope_buf[tid + half_r] = x2 * c_f + x1 * s_f;
        }
        __syncthreads();
        if (tid < rope_dims) k_val = rope_buf[tid];

        const float* vs = v_in + (size_t(t) * nkv + kvh) * head_dim_v;
        const float v_val = (tid < head_dim_v) ? vs[tid] : 0.0f;

        kv_append_token<KV>(pv, slot, pos, qsa_layer_idx, kvh, k_val, v_val, head_dim, head_dim_v,
                            tid);
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Indexer q_idx RMSNorm + RoPE -> q_idx_bf16[T_sub][idx_heads][idx_dim]
//   1 WG per token computes RoPE sin/cos ONCE in fp64 across idx_heads.
// Grid: (T_sub), Block: 128
// ---------------------------------------------------------------------------
__global__ void k_qsa_prefill_prep_idx_q(const float* __restrict__ idx,
                                         const float* __restrict__ idx_q_norm_w,
                                         uint16_t* __restrict__ q_idx_bf16, uint64_t pos_start,
                                         uint32_t t_off, uint32_t T_sub, uint32_t idx_heads,
                                         uint32_t idx_dim, uint32_t rope_dims, double rope_theta,
                                         float eps, const int32_t* __restrict__ pos_thw,
                                         int64_t rope_delta, uint32_t mrope_sec_h,
                                         uint32_t mrope_sec_w) {
    __shared__ float s_w[4];
    __shared__ float s_cos[64];
    __shared__ float s_sin[64];
    __shared__ float rope_buf[128];

    const uint32_t tl = blockIdx.x;
    if (tl >= T_sub) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t t = t_off + tl;
    const uint32_t half_r = rope_dims >> 1;

    if (tid < half_r) {
        int64_t rpos;
        if (pos_thw) {
            const int64_t pt = int64_t(pos_thw[size_t(t) * 3u + 0u]);
            const int64_t ph = int64_t(pos_thw[size_t(t) * 3u + 1u]);
            const int64_t pw = int64_t(pos_thw[size_t(t) * 3u + 2u]);
            rpos = mrope_select_pos(tid, pt, ph, pw, mrope_sec_h, mrope_sec_w);
        } else {
            rpos = int64_t(pos_start + t) + rope_delta;
        }
        const double inv_freq = pow(rope_theta, -double(2u * tid) / double(rope_dims));
        const double angle = double(rpos) * inv_freq;
        double s_d, c_d;
        sincos(angle, &s_d, &c_d);
        s_cos[tid] = float(c_d);
        s_sin[tid] = float(s_d);
    }
    const float nw = (tid < idx_dim) ? idx_q_norm_w[tid] : 0.0f;
    __syncthreads();

    const float c_f = (tid < half_r) ? s_cos[tid] : 0.0f;
    const float s_f = (tid < half_r) ? s_sin[tid] : 0.0f;

    for (uint32_t h = 0; h < idx_heads; ++h) {
        const float* src = idx + size_t(t) * (idx_heads + 1u) * idx_dim + size_t(h) * idx_dim;
        uint16_t* dst = q_idx_bf16 + (size_t(tl) * idx_heads + h) * idx_dim;

        const float x_val = (tid < idx_dim) ? src[tid] : 0.0f;
        const float mean_sq = block_sum_128(s_w, x_val * x_val, tid) / float(idx_dim);
        const float inv = rsqrtf(mean_sq + eps);
        const float xn = x_val * inv * nw;
        if (tid < rope_dims) rope_buf[tid] = xn;
        __syncthreads();

        if (tid < half_r) {
            const float x1 = rope_buf[tid];
            const float x2 = rope_buf[tid + half_r];
            dst[tid] = f32_to_bf16_bits(x1 * c_f - x2 * s_f);
            dst[tid + half_r] = f32_to_bf16_bits(x2 * c_f + x1 * s_f);
        } else if (tid >= rope_dims && tid < idx_dim) {
            dst[tid] = f32_to_bf16_bits(xn);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Kernel 4a: Finalise completed indexer blocks [b_first .. b_end - 1]
// Grid: (n_blocks), Block: 128
// ---------------------------------------------------------------------------
__global__ void k_qsa_prefill_finalize_blocks(const float* __restrict__ idx,
                                              const float* __restrict__ idx_k_norm_w,
                                              QsaPoolView pv, uint32_t slot, uint64_t pos_start,
                                              uint64_t b_first, uint32_t n_blocks,
                                              uint32_t idx_heads, uint32_t idx_dim,
                                              uint32_t block_size, uint32_t rope_dims,
                                              double rope_theta, float eps,
                                              uint32_t qsa_layer_idx,
                                              const int32_t* __restrict__ pos_thw,
                                              int64_t rope_delta, uint32_t mrope_sec_h,
                                              uint32_t mrope_sec_w, uint32_t has_open_blk_pos,
                                              int32_t open_blk_t, int32_t open_blk_h,
                                              int32_t open_blk_w) {
    __shared__ float s_w[4];
    __shared__ float rope_buf[128];

    const uint32_t bi = blockIdx.x;
    if (bi >= n_blocks) return;
    const uint64_t block_idx = b_first + bi;
    const uint32_t tid = threadIdx.x;

    float mean_bf16_f32 = 0.0f;
    if (tid < idx_dim) {
        float sum = 0.0f;
        for (uint32_t k = 0; k < block_size; ++k) {
            const uint64_t p_k = block_idx * block_size + k;
            uint16_t raw_bf16;
            if (p_k < pos_start) {
                const uint16_t* op =
                    get_open_key_ptr(pv, slot, qsa_layer_idx, k, block_size, idx_dim);
                raw_bf16 = op[tid];
            } else {
                const uint64_t t = p_k - pos_start;
                const float raw_f =
                    idx[t * (idx_heads + 1u) * idx_dim + size_t(idx_heads) * idx_dim + tid];
                raw_bf16 = f32_to_bf16_bits(raw_f);
            }
            sum += embdev::bf16_to_f32(raw_bf16);
        }
        const float mean_f32 = sum / float(block_size);
        mean_bf16_f32 = embdev::bf16_to_f32(f32_to_bf16_bits(mean_f32));
    }

    const float mean_sq = block_sum_128(s_w, mean_bf16_f32 * mean_bf16_f32, tid) / float(idx_dim);
    const float inv = rsqrtf(mean_sq + eps);
    float kn = 0.0f;
    if (tid < idx_dim) {
        kn = mean_bf16_f32 * inv * idx_k_norm_w[tid];
        if (tid < rope_dims) rope_buf[tid] = kn;
    }
    __syncthreads();

    const uint64_t blk_start_pos = block_idx * block_size;
    const uint32_t page_idx = uint32_t(block_idx / pv.kv_layout.blocks_per_page);
    const uint32_t blk_in_page = uint32_t(block_idx % pv.kv_layout.blocks_per_page);
    uint8_t* rec = pv.host_tiered
        ? ht_bkey_ptr(pv, slot, qsa_layer_idx, block_idx)
        : (get_page_ptr(pv, slot, page_idx) +
           page_bkey_off(pv.kv_layout, qsa_layer_idx, blk_in_page));
    __shared__ float fin[128];
    __shared__ float s_red[128];

    const uint32_t half_r = rope_dims >> 1;
    if (tid < half_r) {
        const float x1 = rope_buf[tid];
        const float x2 = rope_buf[tid + half_r];
        int64_t rpos;
        if (blk_start_pos < pos_start) {
            if (has_open_blk_pos) {
                rpos = mrope_select_pos(tid, int64_t(open_blk_t), int64_t(open_blk_h),
                                        int64_t(open_blk_w), mrope_sec_h, mrope_sec_w);
            } else {
                rpos = int64_t(blk_start_pos) + rope_delta;
            }
        } else if (pos_thw) {
            const uint64_t t_blk = blk_start_pos - pos_start;
            const int64_t pt = int64_t(pos_thw[size_t(t_blk) * 3u + 0u]);
            const int64_t ph = int64_t(pos_thw[size_t(t_blk) * 3u + 1u]);
            const int64_t pw = int64_t(pos_thw[size_t(t_blk) * 3u + 2u]);
            rpos = mrope_select_pos(tid, pt, ph, pw, mrope_sec_h, mrope_sec_w);
        } else {
            rpos = int64_t(blk_start_pos) + rope_delta;
        }
        const double inv_freq = pow(rope_theta, -double(2u * tid) / double(rope_dims));
        const double angle = double(rpos) * inv_freq;
        double s_d, c_d;
        sincos(angle, &s_d, &c_d);
        const float c_f = float(c_d);
        const float s_f = float(s_d);
        fin[tid] = x1 * c_f - x2 * s_f;
        fin[tid + half_r] = x2 * c_f + x1 * s_f;
    } else if (tid >= rope_dims && tid < idx_dim) {
        fin[tid] = kn;
    }
    __syncthreads();
    bkey::store_record(rec, (tid < idx_dim) ? fin[tid] : 0.0f, tid, idx_dim,
                       pv.kv_layout.bkey_int8, s_red,
                       [](float x) { return f32_to_bf16_bits(x); });
}

// ---------------------------------------------------------------------------
// Kernel 4b: Update SlotStates::open_keys for trailing (pos_start + T) % 4 keys
// Grid: 1, Block: 128
// ---------------------------------------------------------------------------
__global__ void k_qsa_prefill_update_open_keys(const float* __restrict__ idx, QsaPoolView pv,
                                               uint32_t slot, uint64_t pos_start, uint32_t T,
                                               uint32_t idx_heads, uint32_t idx_dim,
                                               uint32_t block_size, uint32_t qsa_layer_idx) {
    const uint32_t tid = threadIdx.x;
    if (tid >= idx_dim) return;
    const uint64_t pos_end = pos_start + T;
    const uint32_t rem = uint32_t(pos_end % block_size);
    const uint64_t open_base = pos_end - rem;
    for (uint32_t j = 0; j < rem; ++j) {
        const uint64_t p_j = open_base + j;
        if (p_j >= pos_start) {
            const uint64_t t = p_j - pos_start;
            const float raw_f =
                idx[t * (idx_heads + 1u) * idx_dim + size_t(idx_heads) * idx_dim + tid];
            uint16_t* dst = get_open_key_ptr(pv, slot, qsa_layer_idx, j, block_size, idx_dim);
            dst[tid] = f32_to_bf16_bits(raw_f);
        }
    }
}

// ---------------------------------------------------------------------------
// Shared Flash-Attention helpers (used by both dense and sparse WMMA kernels):
//   - s_Q[8][16*32]: XOR-swizzled 16x256 Q tile (8 KiB)
//   - s_kv union (16 KiB):
//       qk.k[4][32*32] (8 KiB, 128-dim K half-tile) + qk.red[4][16][32] (8 KiB)
//       vt[256*32]     (16 KiB, XOR-swizzled transposed V tile)
//   - s_P[16*32]     (1 KiB, XOR-swizzled softmax probabilities)
//   Total LDS <= 25.5 KiB -> 2 WGs/CU on gfx11 and gfx12.
// ---------------------------------------------------------------------------

template <KvType KV, typename GetKPtr>
__device__ __forceinline__ void load_k_half_regs_core(GetKPtr get_k, uint32_t valid_n,
                                                      uint32_t kvh, uint32_t d_half,
                                                      uint32_t head_dim, uint32_t lane,
                                                      uint4 (&kreg)[2]) {
    const uint32_t hw = lane >> 4;        // 0 or 1
    const uint32_t c8_loc = lane & 15u;   // 0..15 (16 x 8 = 128 bf16)
    const uint32_t d0 = d_half + c8_loc * 8u;
#pragma unroll
    for (uint32_t step = 0; step < 2u; ++step) {
        const uint32_t j = step * 2u + hw;
        kreg[step] = (j < valid_n)
            ? load_kv_vec8_bf16<KV>(get_k(j), kvh, d0, head_dim)
            : make_uint4(0u, 0u, 0u, 0u);
    }
}

__device__ __forceinline__ void store_k_half_swiz(const uint4 (&kreg)[2], uint32_t wave,
                                                  uint32_t lane, __bf16 s_k[4][32 * 32]) {
    const uint32_t u0 = wave * 4u;
    const uint32_t hw = lane >> 4;
    const uint32_t c8_loc = lane & 15u;
    const uint32_t t32 = c8_loc >> 2;
    const uint32_t c8 = c8_loc & 3u;
#pragma unroll
    for (uint32_t step = 0; step < 2u; ++step) {
        const uint32_t j = step * 2u + hw;
        const uint32_t u = u0 + j;
        *reinterpret_cast<uint4*>(&s_k[t32][u * 32u + wmma::swiz_col32(u, c8)]) = kreg[step];
    }
}

// Contiguous 4-token group: single K base + scalar token stride.
template <KvType KV>
__device__ __forceinline__ void load_k_half_regs(const uint8_t* kb0, uint64_t k_tok_bytes,
                                                 uint32_t valid_n, uint32_t kvh,
                                                 uint32_t d_half, uint32_t head_dim,
                                                 uint32_t lane, uint4 (&kreg)[2]) {
    load_k_half_regs_core<KV>(
        [&](uint32_t j) { return kb0 + uint64_t(j) * k_tok_bytes; },
        valid_n, kvh, d_half, head_dim, lane, kreg);
}

template <KvType KV>
__device__ __forceinline__ void load_k_half_swiz(const uint8_t* kb0, uint64_t k_tok_bytes,
                                                 uint32_t valid_n, uint32_t kvh,
                                                 uint32_t d_half, uint32_t head_dim,
                                                 uint32_t wave, uint32_t lane,
                                                 __bf16 s_k[4][32 * 32]) {
    uint4 kreg[2];
    load_k_half_regs<KV>(kb0, k_tok_bytes, valid_n, kvh, d_half, head_dim, lane, kreg);
    store_k_half_swiz(kreg, wave, lane, s_k);
}

// Sparse generic path: resolve each token base on demand (no 4-pointer array).
template <KvType KV, bool HOST_TIERED>
__device__ __forceinline__ void load_k_half_regs_sparse(
    const QsaKvAttnView<HOST_TIERED>& kvv, const int32_t* sel_blk, uint32_t t_base,
    uint32_t valid_n,
    uint32_t n_budget_toks, uint32_t nc, uint32_t block_size,
    uint32_t kvh, uint32_t d_half, uint32_t head_dim, uint32_t wave, uint32_t lane,
    uint4 (&kreg)[2]) {
    const uint32_t u0 = wave * 4u;
    load_k_half_regs_core<KV>(
        [&](uint32_t j) {
            const uint8_t* kp = nullptr;
            const uint8_t* vp = nullptr;
            kv_sparse_tok_bases<HOST_TIERED>(kvv, sel_blk, t_base + u0 + j,
                                             n_budget_toks, nc, block_size, &kp, &vp);
            return kp;
        },
        valid_n, kvh, d_half, head_dim, lane, kreg);
}

template <KvType KV, bool HOST_TIERED>
__device__ __forceinline__ void load_k_half_swiz_sparse(
    const QsaKvAttnView<HOST_TIERED>& kvv, const int32_t* sel_blk, uint32_t t_base,
    uint32_t valid_n,
    uint32_t n_budget_toks, uint32_t nc, uint32_t block_size,
    uint32_t kvh, uint32_t d_half, uint32_t head_dim, uint32_t wave, uint32_t lane,
    __bf16 s_k[4][32 * 32]) {
    uint4 kreg[2];
    load_k_half_regs_sparse<KV, HOST_TIERED>(
        kvv, sel_blk, t_base, valid_n, n_budget_toks, nc, block_size,
        kvh, d_half, head_dim, wave, lane, kreg);
    store_k_half_swiz(kreg, wave, lane, s_k);
}

template <KvType KV, typename GetVPtr>
__device__ __forceinline__ void load_v_transposed_regs_core(GetVPtr get_v, uint32_t valid_n,
                                                             uint32_t kvh, uint32_t head_dim_v,
                                                             uint32_t lane, uint4& v0, uint4& v1,
                                                             uint4& v2, uint4& v3) {
    // Vectorized load of 8 contiguous dims per lane (32 lanes * 8 = 256 dims):
    // 8x fewer global loads and NVFP4/Q8 scale decodes than scalar per-element loads.
    const uint32_t d0 = lane * 8u;
    auto load_v = [&](uint32_t j) -> uint4 {
        if (j < valid_n && d0 < head_dim_v) {
            return load_kv_vec8_bf16<KV>(get_v(j), kvh, d0, head_dim_v);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };
    v0 = load_v(0u);
    v1 = load_v(1u);
    v2 = load_v(2u);
    v3 = load_v(3u);
}

__device__ __forceinline__ void store_v_transposed_swiz(const uint4& v0, const uint4& v1,
                                                        const uint4& v2, const uint4& v3,
                                                        uint32_t head_dim_v, uint32_t wave,
                                                        uint32_t lane, __bf16* s_vt) {
    const uint32_t chunk8 = wave >> 1;      // 0..3 (which 8-token chunk in 0..31)
    const uint32_t sub4 = (wave & 1u) << 2; // 0 or 4
    const uint32_t d0 = lane * 8u;
    auto store_pair = [&](uint32_t d_off, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
        const uint32_t d_e = d0 + d_off;
        const uint32_t d_o = d_e + 1u;
        if (d_e < head_dim_v) {
            const uint32_t w0 = (a0 & 0xFFFFu) | ((a1 & 0xFFFFu) << 16);
            const uint32_t w1 = (a2 & 0xFFFFu) | ((a3 & 0xFFFFu) << 16);
            const uint32_t col = wmma::swiz_col32(d_e, chunk8) + sub4;
            *reinterpret_cast<uint2*>(&s_vt[d_e * 32u + col]) = make_uint2(w0, w1);
        }
        if (d_o < head_dim_v) {
            const uint32_t w0 = (a0 >> 16) | (a1 & 0xFFFF0000u);
            const uint32_t w1 = (a2 >> 16) | (a3 & 0xFFFF0000u);
            const uint32_t col = wmma::swiz_col32(d_o, chunk8) + sub4;
            *reinterpret_cast<uint2*>(&s_vt[d_o * 32u + col]) = make_uint2(w0, w1);
        }
    };
    const uint32_t v0a[4] = {v0.x, v0.y, v0.z, v0.w};
    const uint32_t v1a[4] = {v1.x, v1.y, v1.z, v1.w};
    const uint32_t v2a[4] = {v2.x, v2.y, v2.z, v2.w};
    const uint32_t v3a[4] = {v3.x, v3.y, v3.z, v3.w};
    // Rotate pair order by lane&3 to spread LDS bank accesses across 4 bank-quads.
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t p = (lane + s) & 3u;
        store_pair(p * 2u, v0a[p], v1a[p], v2a[p], v3a[p]);
    }
}

// Contiguous 4-token group: single V base + scalar token stride.
template <KvType KV>
__device__ __forceinline__ void load_v_transposed_regs(const uint8_t* vb0, uint64_t v_tok_bytes,
                                                       uint32_t valid_n, uint32_t kvh,
                                                       uint32_t head_dim_v, uint32_t lane,
                                                       uint4& v0, uint4& v1, uint4& v2,
                                                       uint4& v3) {
    load_v_transposed_regs_core<KV>(
        [&](uint32_t j) { return vb0 + uint64_t(j) * v_tok_bytes; },
        valid_n, kvh, head_dim_v, lane, v0, v1, v2, v3);
}

// Sparse generic path: resolve each token base on demand.
template <KvType KV, bool HOST_TIERED>
__device__ __forceinline__ void load_v_transposed_regs_sparse(
    const QsaKvAttnView<HOST_TIERED>& kvv, const int32_t* sel_blk, uint32_t t_base,
    uint32_t valid_n,
    uint32_t n_budget_toks, uint32_t nc, uint32_t block_size, uint32_t kvh,
    uint32_t head_dim_v, uint32_t wave, uint32_t lane,
    uint4& v0, uint4& v1, uint4& v2, uint4& v3) {
    const uint32_t u0 = wave * 4u;
    load_v_transposed_regs_core<KV>(
        [&](uint32_t j) {
            const uint8_t* kp = nullptr;
            const uint8_t* vp = nullptr;
            kv_sparse_tok_bases<HOST_TIERED>(kvv, sel_blk, t_base + u0 + j,
                                             n_budget_toks, nc, block_size, &kp, &vp);
            return vp;
        },
        valid_n, kvh, head_dim_v, lane, v0, v1, v2, v3);
}

// ---------------------------------------------------------------------------
// Kernel 5: Dense Causal Flash-Attention using BF16-WMMA (gfx11 + gfx12)
//   Covers query tokens t in [0, T_dense) (all with n_complete <= block_budget),
//   attending causally over KV positions [0 .. pos_start + t].
// Grid: (ceil(T_dense / 16), nh), Block: 256 (8 waves)
// LDS: ~25.5 KiB (2 WGs/CU)
// ---------------------------------------------------------------------------
template <KvType KV, bool HOST_TIERED>
__global__ __launch_bounds__(256, 2) void k_qsa_prefill_dense_wmma(
    const uint16_t* __restrict__ q_normed, // [T][nh][head_dim] bf16
    const float* __restrict__ qg,          // [T][nh][2 * head_dim] (for gate)
    QsaKvAttnView<HOST_TIERED> kvv, uint64_t pos_start, uint32_t T_dense, uint32_t nh, uint32_t nkv,
    uint32_t head_dim, uint32_t head_dim_v, float* __restrict__ out) {
    const uint32_t q0 = blockIdx.x * kDenseBQ;
    const uint32_t h = blockIdx.y;
    if (q0 >= T_dense || h >= nh) return;

    const uint32_t G = nh / nkv;
    const uint32_t kvh = h / G;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;  // 0..7
    const uint32_t lane = tid & 31u; // 0..31

    const uint32_t nq = (T_dense - q0 < kDenseBQ) ? (T_dense - q0) : kDenseBQ;
    const uint64_t kv_end = pos_start + q0 + nq;

    __shared__ alignas(16) __bf16 s_Q[8][kDenseBQ * 32]; // 8 KiB
    __shared__ alignas(16) union {
        struct {
            __bf16 k[4][kDenseBKV * 32];     // 8 KiB (128-dim K half-tile)
            float red[4][kDenseBQ][kDenseBKV]; // 8 KiB
        } qk;
        __bf16 vt[256 * kDenseBKV];          // 16 KiB (transposed V)
    } s_kv;
    __shared__ alignas(16) __bf16 s_P[kDenseBQ * kDenseBKV]; // 1 KiB
    __shared__ float s_m[kDenseBQ];
    __shared__ float s_l[kDenseBQ];
    __shared__ float s_alpha[kDenseBQ];

    // Load Q[q0..q0+nq-1][h][0..head_dim-1] into XOR-swizzled s_Q (2 uint4s per thread).
    {
        const uint32_t r_pair = tid >> 5;     // 0..7
        const uint32_t c8_glob = tid & 31u;   // 0..31
        const uint32_t t32 = c8_glob >> 2;    // 0..7
        const uint32_t c8 = c8_glob & 3u;     // 0..3
        const uint32_t d0 = c8_glob * 8u;
#pragma unroll
        for (uint32_t dr = 0; dr < 2u; ++dr) {
            const uint32_t r = r_pair * 2u + dr;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (r < nq && d0 < head_dim) {
                const uint16_t* qp = q_normed + (size_t(q0 + r) * nh + h) * head_dim + d0;
                if (d0 + 8u <= head_dim && (reinterpret_cast<uintptr_t>(qp) & 15ull) == 0ull) {
                    v = *reinterpret_cast<const uint4*>(qp);
                } else {
                    uint16_t tmp[8];
#pragma unroll
                    for (uint32_t i = 0; i < 8u; ++i) {
                        tmp[i] = (d0 + i < head_dim) ? qp[i] : 0u;
                    }
                    v = make_uint4(uint32_t(tmp[0]) | (uint32_t(tmp[1]) << 16),
                                   uint32_t(tmp[2]) | (uint32_t(tmp[3]) << 16),
                                   uint32_t(tmp[4]) | (uint32_t(tmp[5]) << 16),
                                   uint32_t(tmp[6]) | (uint32_t(tmp[7]) << 16));
                }
            }
            *reinterpret_cast<uint4*>(&s_Q[t32][r * 32u + wmma::swiz_col32(r, c8)]) = v;
        }
    }
    if (tid < kDenseBQ) {
        s_m[tid] = -3.4e38f;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 0.0f;
    }
    __syncthreads();

    wmma::floatx8 acc0 = {};
    wmma::floatx8 acc1 = {};

    const float attn_scale = rsqrtf(float(head_dim));
    const uint64_t k_tok_bytes = kvv.k_tok_bytes;
    const uint64_t v_tok_bytes = kvv.v_tok_bytes;
    const uint32_t ks = wave >> 1; // 0..3
    const uint32_t nt = wave & 1u; // 0..1

    for (uint64_t kv0 = 0; kv0 < kv_end; kv0 += kDenseBKV) {
        const uint32_t nkv_t = (kv_end - kv0 < kDenseBKV) ? uint32_t(kv_end - kv0) : kDenseBKV;

        // Wave w resolves its 4 contiguous KV tokens' page pointers in uniform SGPRs (no LDS/sync).
        const uint32_t u0 = wave * 4u;
        const uint8_t* kb0 = nullptr;
        const uint8_t* vb0 = nullptr;
        uint32_t valid_n = 0u;
        if (u0 < nkv_t) {
            const uint64_t p0 = kv0 + u0;
            // kv0 is a multiple of 32 and page_tokens is a multiple of 4 (and the
            // HostTiered block is 4 tokens), so all 4 share one group either way.
            kv_group_bases<HOST_TIERED>(kvv, uint32_t(p0 >> 2), &kb0, &vb0);
            valid_n = min(4u, nkv_t - u0);
        }

        // 1 & 2. Stream K in two 128-dim halves -> S = Q @ K^T (16 x 32) into s_kv.qk.red.
        // K-half 1 and V global loads are issued into registers before the WMMA math
        // so their latency overlaps Q*K^T / P*V.
        wmma::floatx8 sc = {};
        uint4 v0, v1, v2, v3;
        {
            load_k_half_swiz<KV>(kb0, k_tok_bytes, valid_n, kvh, 0u, head_dim, wave, lane,
                                 s_kv.qk.k);
            __syncthreads();
            const uint32_t row_q = lane & 15u;
            const uint32_t row_k = nt * 16u + (lane & 15u);
            uint4 k1reg[2];
            if (head_dim > 128u) {
                load_k_half_regs<KV>(kb0, k_tok_bytes, valid_n, kvh, 128u, head_dim, lane,
                                     k1reg);
            }
#pragma unroll
            for (uint32_t sub16 = 0; sub16 < 2u; ++sub16) {
                wmma::bf16_frag fa, fb;
                wmma::load_frag_swiz32(fa, s_Q[ks], row_q, lane, sub16);
                wmma::load_frag_swiz32(fb, s_kv.qk.k[ks], row_k, lane, sub16);
                sc = wmma::mma_bf16(fa, fb, sc);
            }
            if (head_dim > 128u) {
                __syncthreads();
                store_k_half_swiz(k1reg, wave, lane, s_kv.qk.k);
                __syncthreads();
#pragma unroll
                for (uint32_t sub16 = 0; sub16 < 2u; ++sub16) {
                    wmma::bf16_frag fa, fb;
                    wmma::load_frag_swiz32(fa, s_Q[4u + ks], row_q, lane, sub16);
                    wmma::load_frag_swiz32(fb, s_kv.qk.k[ks], row_k, lane, sub16);
                    sc = wmma::mma_bf16(fa, fb, sc);
                }
            }
            const uint32_t col = nt * 16u + wmma::acc_col(lane);
#pragma unroll
            for (uint32_t l = 0; l < 8u; ++l) {
                s_kv.qk.red[ks][wmma::acc_row(lane, l)][col] = sc[l];
            }
        }
        __syncthreads();

        // Issue V global loads into registers so they overlap the softmax phase.
        load_v_transposed_regs<KV>(vb0, v_tok_bytes, valid_n, kvh, head_dim_v, lane,
                                   v0, v1, v2, v3);

        // 3. 256-thread (8-wave) parallel online fp32 softmax: each wave handles 2 query rows.
        {
            const uint32_t u = lane;
#pragma unroll
            for (uint32_t r_it = 0; r_it < 2u; ++r_it) {
                const uint32_t r = r_it * 8u + wave;
                if (r < nq) {
                    const uint64_t q_pos = pos_start + q0 + r;
                    const bool valid = (u < nkv_t) && ((kv0 + u) <= q_pos);
                    float sv = -3.4e38f;
                    if (valid) {
                        const float dot = (s_kv.qk.red[0][r][u] + s_kv.qk.red[1][r][u]) +
                                          (s_kv.qk.red[2][r][u] + s_kv.qk.red[3][r][u]);
                        sv = dot * attn_scale;
                    }
                    const float m_old = s_m[r];
                    const float m_new = fmaxf(m_old, wave_max(sv));
                    const float p = valid ? expf(sv - m_new) : 0.0f;
                    const float l_tile = wave_sum(p);
                    s_P[r * 32u + wmma::swiz_col32(r, u >> 3) + (u & 7u)] = f32_to_bf16(p);
                    if (lane == 0u) {
                        const float l_old = s_l[r];
                        const float alpha = (l_old > 0.0f) ? expf(m_old - m_new) : 0.0f;
                        s_m[r] = m_new;
                        s_l[r] = l_old * alpha + l_tile;
                        s_alpha[r] = alpha;
                    }
                } else {
                    s_P[r * 32u + wmma::swiz_col32(r, u >> 3) + (u & 7u)] = bf16_from_bits(0u);
                    if (lane == 0u) s_alpha[r] = 1.0f;
                }
            }
        }
        __syncthreads();

        // 4. Store prefetched V tile transposed into XOR-swizzled s_kv.vt[256*32].
        store_v_transposed_swiz(v0, v1, v2, v3, head_dim_v, wave, lane, s_kv.vt);
        __syncthreads();

        // 5. Rescale running O accumulators and accumulate O += P @ V (two 16x16 tiles per wave).
#pragma unroll
        for (uint32_t l = 0; l < 8u; ++l) {
            const float a = s_alpha[wmma::acc_row(lane, l)];
            acc0[l] *= a;
            acc1[l] *= a;
        }
        {
            const uint32_t row_p = lane & 15u;
            const uint32_t d0 = wave * 32u + (lane & 15u);
            const uint32_t d1 = d0 + 16u;
#pragma unroll
            for (uint32_t sub16 = 0; sub16 < 2u; ++sub16) {
                wmma::bf16_frag fp, fv0, fv1;
                wmma::load_frag_swiz32(fp, s_P, row_p, lane, sub16);
                wmma::load_frag_swiz32(fv0, s_kv.vt, d0, lane, sub16);
                wmma::load_frag_swiz32(fv1, s_kv.vt, d1, lane, sub16);
                acc0 = wmma::mma_bf16(fp, fv0, acc0);
                acc1 = wmma::mma_bf16(fp, fv1, acc1);
            }
        }
        __syncthreads();
    }

    // 6. Normalise by 1 / l and multiply by sigmoid(gate) -> out[T][nh][head_dim_v].
    const uint32_t c0 = wave * 32u + wmma::acc_col(lane);
    const uint32_t c1 = c0 + 16u;
#pragma unroll
    for (uint32_t l = 0; l < 8u; ++l) {
        const uint32_t r = wmma::acc_row(lane, l);
        if (r < nq) {
            const uint32_t qt = q0 + r;
            const float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
            const size_t qg_base = (size_t(qt) * nh + h) * (2u * head_dim) + head_dim;
            const size_t out_base = (size_t(qt) * nh + h) * head_dim_v;
            if (c0 < head_dim_v) {
                const float g0 = qg[qg_base + c0];
                out[out_base + c0] = (acc0[l] * inv_l) * embdev::sigmoid_f32(g0);
            }
            if (c1 < head_dim_v) {
                const float g1 = qg[qg_base + c1];
                out[out_base + c1] = (acc1[l] * inv_l) * embdev::sigmoid_f32(g1);
            }
        }
    }
}

// Block-key record pointer (bf16 or int8+scale) for block `b` of (slot, layer).
__device__ __forceinline__ const uint8_t* bkey_rec_ptr(const QsaPoolView& pv, uint32_t slot,
                                                       uint32_t qsa_layer_idx, uint32_t b) {
    if (pv.host_tiered) return ht_bkey_ptr(pv, slot, qsa_layer_idx, b);
    const uint32_t bpp = pv.kv_layout.blocks_per_page;
    return get_page_ptr(pv, slot, b / bpp) + page_bkey_off(pv.kv_layout, qsa_layer_idx, b % bpp);
}

// ---------------------------------------------------------------------------
// Kernel 6a: BF16-WMMA Indexer Block Score GEMM (for idx_heads == 4, idx_dim == 128)
//   32 queries (= 128 M-rows) x 64 blocks (4 N-tiles of 16) per WG:
//   8x less block-key HBM traffic than the old 4-query tile, 12 KiB XOR-swizzled
//   LDS (streaming K=128 in BK=32), register-only ReLU + 4-head sum (no s_c LDS).
// Grid: (ceil(max_nc / 64), ceil(q_len / 32)), Block: 256 (8 waves)
// LDS: 12 KiB
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2) void k_qsa_prefill_score_wmma(
    const uint16_t* __restrict__ q_idx_bf16, // [q_len][4][128]
    QsaPoolView pv, uint32_t slot, uint64_t pos_start, uint32_t t_tile_start, uint32_t q_len,
    uint32_t max_nc, uint32_t score_stride, uint32_t qsa_layer_idx, float* __restrict__ scores) {
    const uint32_t b0 = blockIdx.x * 64u;
    const uint32_t q0 = blockIdx.y * 32u;
    if (b0 >= max_nc || q0 >= q_len) return;

    const uint32_t tid = threadIdx.x; // 0..255
    const uint32_t wave = tid >> 5;   // 0..7
    const uint32_t lane = tid & 31u;  // 0..31
    const uint32_t mw = wave >> 1;    // 0..3 (each covers 2 M-tiles = 8 queries = 32 rows)
    const uint32_t nw = wave & 1u;    // 0..1 (each covers 2 N-tiles = 32 blocks)

    __shared__ alignas(16) __bf16 s_q[128 * 32]; // 8 KiB
    __shared__ alignas(16) __bf16 s_k[64 * 32];  // 4 KiB

    const uint32_t bpp = pv.kv_layout.blocks_per_page;
    const uint32_t rec_bytes = pv.kv_layout.bkey_rec_bytes; // bf16 records here (int8 -> _i8 kernel)
    const uint32_t kr = tid >> 2;        // 0..63 (block within tile)
    const uint32_t kc8 = tid & 3u;       // 0..3  (8-key chunk within BK=32)
    const uint32_t kb_idx = b0 + kr;
    // Byte pointer to this block's key record (bf16 keys, or int8 codes + fp32 scale).
    const uint8_t* kb_row_ptr = nullptr;
    if (kb_idx < max_nc) {
        if (pv.host_tiered) {
            kb_row_ptr = ht_bkey_ptr(pv, slot, qsa_layer_idx, kb_idx);
        } else if (bpp == 64u) {
            const uint8_t* pg = get_page_ptr(pv, slot, b0 >> 6);
            kb_row_ptr = pg + page_bkey_off(pv.kv_layout, qsa_layer_idx, 0u) +
                         size_t(kr) * rec_bytes;
        } else {
            const uint32_t p_idx = kb_idx / bpp;
            const uint32_t b_in_p = kb_idx % bpp;
            kb_row_ptr = get_page_ptr(pv, slot, p_idx) +
                         page_bkey_off(pv.kv_layout, qsa_layer_idx, b_in_p);
        }
    }
    // 8 consecutive bf16 keys [k0 + kc8*8, +8) of this block.
    auto load_k8 = [&](uint32_t k0) -> uint4 {
        if (kb_row_ptr == nullptr) return make_uint4(0u, 0u, 0u, 0u);
        return *reinterpret_cast<const uint4*>(kb_row_ptr + (k0 + kc8 * 8u) * 2u);
    };

    const uint32_t qr0 = (tid >> 2) * 2u; // 0..126 (2 rows per thread)
    const uint32_t qc8 = tid & 3u;

    wmma::floatx8 acc00 = {}, acc01 = {}, acc10 = {}, acc11 = {};

    // Prefetch the k0=0 slice into registers, then pipeline the next k0+32
    // Q/bkey global loads with the current 32-wide BF16-WMMA block.
    uint4 pq0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pq1 = make_uint4(0u, 0u, 0u, 0u);
    {
        const uint32_t r0 = qr0;
        const uint32_t r1 = qr0 + 1u;
        if (q0 + (r0 >> 2) < q_len) {
            const uint32_t h = r0 & 3u;
            const uint16_t* qp =
                q_idx_bf16 + (size_t(q0 + (r0 >> 2)) * 4u + h) * 128u + qc8 * 8u;
            pq0 = *reinterpret_cast<const uint4*>(qp);
        }
        if (q0 + (r1 >> 2) < q_len) {
            const uint32_t h = r1 & 3u;
            const uint16_t* qp =
                q_idx_bf16 + (size_t(q0 + (r1 >> 2)) * 4u + h) * 128u + qc8 * 8u;
            pq1 = *reinterpret_cast<const uint4*>(qp);
        }
    }
    uint4 pk = load_k8(0u);

#pragma unroll
    for (uint32_t k0 = 0; k0 < 128u; k0 += 32u) {
        // Publish the prefetched slice to XOR-swizzled LDS.
        const uint32_t r0 = qr0;
        const uint32_t r1 = qr0 + 1u;
        *reinterpret_cast<uint4*>(&s_q[r0 * 32u + wmma::swiz_col32(r0, qc8)]) = pq0;
        *reinterpret_cast<uint4*>(&s_q[r1 * 32u + wmma::swiz_col32(r1, qc8)]) = pq1;
        *reinterpret_cast<uint4*>(&s_k[kr * 32u + wmma::swiz_col32(kr, kc8)]) = pk;
        __syncthreads();

        // Issue next k-slice global loads so they overlap the WMMA math below.
        const uint32_t kn = k0 + 32u;
        if (kn < 128u) {
            uint4 nq0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 nq1 = make_uint4(0u, 0u, 0u, 0u);
            if (q0 + (r0 >> 2) < q_len) {
                const uint32_t h = r0 & 3u;
                const uint16_t* qp =
                    q_idx_bf16 + (size_t(q0 + (r0 >> 2)) * 4u + h) * 128u + kn + qc8 * 8u;
                nq0 = *reinterpret_cast<const uint4*>(qp);
            }
            if (q0 + (r1 >> 2) < q_len) {
                const uint32_t h = r1 & 3u;
                const uint16_t* qp =
                    q_idx_bf16 + (size_t(q0 + (r1 >> 2)) * 4u + h) * 128u + kn + qc8 * 8u;
                nq1 = *reinterpret_cast<const uint4*>(qp);
            }
            const uint4 nk = load_k8(kn);
            pq0 = nq0;
            pq1 = nq1;
            pk = nk;
        }

        const uint32_t mq0 = (mw * 2u + 0u) * 16u + (lane & 15u);
        const uint32_t mq1 = mq0 + 16u;
        const uint32_t nb0 = (nw * 2u + 0u) * 16u + (lane & 15u);
        const uint32_t nb1 = nb0 + 16u;

#pragma unroll
        for (uint32_t sub16 = 0; sub16 < 2u; ++sub16) {
            wmma::bf16_frag fa0, fa1, fb0, fb1;
            wmma::load_frag_swiz32(fa0, s_q, mq0, lane, sub16);
            wmma::load_frag_swiz32(fa1, s_q, mq1, lane, sub16);
            wmma::load_frag_swiz32(fb0, s_k, nb0, lane, sub16);
            wmma::load_frag_swiz32(fb1, s_k, nb1, lane, sub16);
            acc00 = wmma::mma_bf16(fa0, fb0, acc00);
            acc01 = wmma::mma_bf16(fa0, fb1, acc01);
            acc10 = wmma::mma_bf16(fa1, fb0, acc10);
            acc11 = wmma::mma_bf16(fa1, fb1, acc11);
        }
        __syncthreads();
    }

    // Register-only per-head ReLU + 4-head sum + coalesced store to scores.
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    const uint32_t b_col0 = b0 + (nw * 2u + 0u) * 16u + wmma::acc_col(lane);
    const uint32_t b_col1 = b_col0 + 16u;
    const uint32_t q_base0 = q0 + (mw * 2u + 0u) * 4u;
    const uint32_t q_base1 = q_base0 + 4u;

    auto emit_tile = [&](const wmma::floatx8& a, uint32_t qb, uint32_t b) {
#if defined(__GFX12__)
        const uint32_t hw = lane >> 4; // 0: queries 0,1; 1: queries 2,3
        const uint32_t qa = qb + hw * 2u;
        if (qa < q_len) {
            const uint32_t nc = uint32_t((pos_start + t_tile_start + qa + 1ull) / 4u);
            if (b < nc) {
                const float r0 = fmaxf(a[0], 0.0f);
                const float r1 = fmaxf(a[1], 0.0f);
                const float r2 = fmaxf(a[2], 0.0f);
                const float r3 = fmaxf(a[3], 0.0f);
                scores[size_t(qa) * score_stride + b] = ((r0 + r1) + (r2 + r3)) * kInvSqrt128;
            }
        }
        const uint32_t qb2 = qa + 1u;
        if (qb2 < q_len) {
            const uint32_t nc = uint32_t((pos_start + t_tile_start + qb2 + 1ull) / 4u);
            if (b < nc) {
                const float r0 = fmaxf(a[4], 0.0f);
                const float r1 = fmaxf(a[5], 0.0f);
                const float r2 = fmaxf(a[6], 0.0f);
                const float r3 = fmaxf(a[7], 0.0f);
                scores[size_t(qb2) * score_stride + b] = ((r0 + r1) + (r2 + r3)) * kInvSqrt128;
            }
        }
#else
        const bool is_lo = (lane < 16u);
#pragma unroll
        for (uint32_t qi = 0; qi < 4u; ++qi) {
            const float re0 = fmaxf(a[2u * qi + 0u], 0.0f);
            const float re1 = fmaxf(a[2u * qi + 1u], 0.0f);
            const float pe0 = __shfl_xor(re0, 16, 32);
            const float pe1 = __shfl_xor(re1, 16, 32);
            if (is_lo) {
                const uint32_t q_idx = qb + qi;
                if (q_idx < q_len) {
                    const uint32_t nc =
                        uint32_t((pos_start + t_tile_start + q_idx + 1ull) / 4u);
                    if (b < nc) {
                        scores[size_t(q_idx) * score_stride + b] =
                            ((re0 + pe0) + (re1 + pe1)) * kInvSqrt128;
                    }
                }
            }
        }
#endif
    };

    emit_tile(acc00, q_base0, b_col0);
    emit_tile(acc01, q_base0, b_col1);
    emit_tile(acc10, q_base1, b_col0);
    emit_tile(acc11, q_base1, b_col1);
}

// ---------------------------------------------------------------------------
// Kernel 6a-i8: INT8-WMMA indexer block score GEMM for int8 block-key records
// (KvLayout::bkey_int8; idx_heads == 4, idx_dim == 128). Same 32-query x 64-block
// tiling as the BF16 kernel above. The query tile is quantised per head to int8
// exactly like the decode path (qsa_bkey.h quant_head_i8), the dots are exact
// int32 (wmma_i32_16x16x16_iu8) and the fp32 combine is the shared
// bkey::combine_score, so prefill and decode produce bit-identical scores
// (hence identical top-k selections) from identical keys/queries.
// LDS: 6 KiB (128 x 32 B query tile + 64 x 32 B key tile per BK=32 chunk).
// ---------------------------------------------------------------------------
// Grid: (q_len), Block: 32 (one 8-lane group per head).
// q_i8: [q_len][4][128] int8 codes; q_scale: [q_len][4] (absmax / 127) / sqrt(d).
__global__ void __launch_bounds__(32) k_qsa_prefill_quant_idx_q_i8(
    const uint16_t* __restrict__ q_idx_bf16, uint32_t q_len, uint32_t idx_dim,
    uint8_t* __restrict__ q_i8, float* __restrict__ q_scale) {
    const uint32_t q = blockIdx.x;
    if (q >= q_len) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t h = lane >> 3;
    const uint32_t j = lane & 7u;
    const float inv_sqrt_d = rsqrtf(float(idx_dim)); // same expression as the decode kernels
    uint32_t words[4];
    float qs;
    bkey::quant_head_i8(q_idx_bf16 + (size_t(q) * 4u + h) * 128u, j, inv_sqrt_d, words, qs);
    uint4 w4;
    w4.x = words[0];
    w4.y = words[1];
    w4.z = words[2];
    w4.w = words[3];
    *reinterpret_cast<uint4*>(q_i8 + (size_t(q) * 4u + h) * 128u + j * 16u) = w4;
    if (j == 0u) q_scale[size_t(q) * 4u + h] = qs;
}

// Grid: (ceil(max_nc / 64), ceil(q_len / 32)), Block: 256 (8 waves)
__global__ __launch_bounds__(256, 2) void k_qsa_prefill_score_wmma_i8(
    const uint8_t* __restrict__ q_i8, const float* __restrict__ q_scale, QsaPoolView pv,
    uint32_t slot, uint64_t pos_start, uint32_t t_tile_start, uint32_t q_len, uint32_t max_nc,
    uint32_t score_stride, uint32_t qsa_layer_idx, float* __restrict__ scores) {
    const uint32_t b0 = blockIdx.x * 64u;
    const uint32_t q0 = blockIdx.y * 32u;
    if (b0 >= max_nc || q0 >= q_len) return;

    const uint32_t tid = threadIdx.x; // 0..255
    const uint32_t wave = tid >> 5;   // 0..7
    const uint32_t lane = tid & 31u;  // 0..31
    const uint32_t mw = wave >> 1;    // 0..3 (2 M-tiles = 8 queries = 32 rows each)
    const uint32_t nw = wave & 1u;    // 0..1 (2 N-tiles = 32 blocks each)

    __shared__ alignas(16) int32_t s_q8[128][8]; // 4 KiB: 128 rows x 32 int8 (BK = 32)
    __shared__ alignas(16) int32_t s_k8[64][8];  // 2 KiB: 64 blocks x 32 int8

    const uint32_t scale_off = kv_bkey_scale_off(pv.kv_layout.idx_dim);

    // K tile: thread -> (block row kr, 8-byte chunk kc) of the BK=32 slice.
    const uint32_t kr = tid >> 2;  // 0..63
    const uint32_t kc = tid & 3u;  // 0..3
    const uint32_t kb_idx = b0 + kr;
    const uint8_t* kb_row_ptr =
        (kb_idx < max_nc) ? bkey_rec_ptr(pv, slot, qsa_layer_idx, kb_idx) : nullptr;
    // Q tile: thread -> (row qr = query*4 + head, 16-byte half qh) of the BK=32 slice.
    const uint32_t qr = tid >> 1;  // 0..127
    const uint32_t qh = tid & 1u;  // 0..1
    const uint32_t q_tok = q0 + (qr >> 2);
    const uint8_t* q_row_ptr =
        (q_tok < q_len) ? (q_i8 + (size_t(q_tok) * 4u + (qr & 3u)) * 128u) : nullptr;

    auto load_q = [&](uint32_t k0) -> uint4 {
        if (q_row_ptr == nullptr) return make_uint4(0u, 0u, 0u, 0u);
        return *reinterpret_cast<const uint4*>(q_row_ptr + k0 + qh * 16u);
    };
    auto load_k = [&](uint32_t k0) -> uint2 {
        if (kb_row_ptr == nullptr) return make_uint2(0u, 0u);
        return *reinterpret_cast<const uint2*>(kb_row_ptr + k0 + kc * 8u);
    };

    wmma::int32x8 acc00 = {}, acc01 = {}, acc10 = {}, acc11 = {};
    uint4 pq = load_q(0u);
    uint2 pk = load_k(0u);

#pragma unroll
    for (uint32_t k0 = 0; k0 < 128u; k0 += 32u) {
        // Publish the prefetched slices into the XOR-swizzled iu8 LDS tiles.
        {
            const uint32_t c0 = wmma::swiz_iu8_col(qr, 2u * qh);
            const uint32_t c1 = wmma::swiz_iu8_col(qr, 2u * qh + 1u);
            s_q8[qr][c0] = int32_t(pq.x);
            s_q8[qr][c0 + 1u] = int32_t(pq.y);
            s_q8[qr][c1] = int32_t(pq.z);
            s_q8[qr][c1 + 1u] = int32_t(pq.w);
            const uint32_t ck = wmma::swiz_iu8_col(kr, kc);
            s_k8[kr][ck] = int32_t(pk.x);
            s_k8[kr][ck + 1u] = int32_t(pk.y);
        }
        __syncthreads();

        // Issue the next k-slice loads so they overlap the WMMA math below.
        const uint32_t kn = k0 + 32u;
        if (kn < 128u) {
            pq = load_q(kn);
            pk = load_k(kn);
        }

        const uint32_t mq0 = (mw * 2u + 0u) * 16u + (lane & 15u);
        const uint32_t mq1 = mq0 + 16u;
        const uint32_t nb0 = (nw * 2u + 0u) * 16u + (lane & 15u);
        const uint32_t nb1 = nb0 + 16u;
#pragma unroll
        for (uint32_t sub16 = 0; sub16 < 2u; ++sub16) {
            wmma::iu8_frag fa0, fa1, fb0, fb1;
            wmma::load_iu8_frag_swiz(fa0, s_q8, mq0, sub16, lane);
            wmma::load_iu8_frag_swiz(fa1, s_q8, mq1, sub16, lane);
            wmma::load_iu8_frag_swiz(fb0, s_k8, nb0, sub16, lane);
            wmma::load_iu8_frag_swiz(fb1, s_k8, nb1, sub16, lane);
            acc00 = wmma::mma_iu8<true, true>(fa0, fb0, acc00);
            acc01 = wmma::mma_iu8<true, true>(fa0, fb1, acc01);
            acc10 = wmma::mma_iu8<true, true>(fa1, fb0, acc10);
            acc11 = wmma::mma_iu8<true, true>(fa1, fb1, acc11);
        }
        __syncthreads();
    }

    // Epilogue: per-head scale * relu(exact dot), fixed-order combine, * block scale.
    const uint32_t b_col0 = b0 + (nw * 2u + 0u) * 16u + wmma::acc_col(lane);
    const uint32_t b_col1 = b_col0 + 16u;
    const uint32_t q_base0 = q0 + (mw * 2u + 0u) * 4u;
    const uint32_t q_base1 = q_base0 + 4u;

    auto k_scale_of = [&](uint32_t b) -> float {
        if (b >= max_nc) return 0.0f;
        return *reinterpret_cast<const float*>(bkey_rec_ptr(pv, slot, qsa_layer_idx, b) +
                                               scale_off);
    };

    auto emit_tile = [&](const wmma::int32x8& a, uint32_t qb, uint32_t b) {
        const float sk = k_scale_of(b);
#if defined(__GFX12__)
        // Lane half hw holds 8 consecutive rows: query qb + 2hw (a[0..3] = heads 0..3)
        // and query qb + 2hw + 1 (a[4..7]).
        const uint32_t hw = lane >> 4;
#pragma unroll
        for (uint32_t qq = 0; qq < 2u; ++qq) {
            const uint32_t q_idx = qb + hw * 2u + qq;
            if (q_idx < q_len) {
                const uint32_t nc = uint32_t((pos_start + t_tile_start + q_idx + 1ull) / 4u);
                if (b < nc) {
                    const float* qs = q_scale + size_t(q_idx) * 4u;
                    const float v0 = bkey::head_term(qs[0], a[4u * qq + 0u]);
                    const float v1 = bkey::head_term(qs[1], a[4u * qq + 1u]);
                    const float v2 = bkey::head_term(qs[2], a[4u * qq + 2u]);
                    const float v3 = bkey::head_term(qs[3], a[4u * qq + 3u]);
                    scores[size_t(q_idx) * score_stride + b] =
                        bkey::combine_score(v0, v1, v2, v3, sk);
                }
            }
        }
#else
        // gfx11 wave32: VGPR i of lane l holds row 2i + (l >> 4). For query qi (rows
        // 4qi .. 4qi+3): lanes < 16 hold heads 0 and 2 in a[2qi], a[2qi+1]; lanes >= 16
        // hold heads 1 and 3. Exchange through the partner lane (l ^ 16).
        const bool is_lo = (lane < 16u);
#pragma unroll
        for (uint32_t qi = 0; qi < 4u; ++qi) {
            const uint32_t q_idx = qb + qi;
            const uint32_t q_safe = (q_idx < q_len) ? q_idx : (q_len - 1u);
            const float* qs = q_scale + size_t(q_safe) * 4u;
            const float va = bkey::head_term(qs[is_lo ? 0u : 1u], a[2u * qi + 0u]);
            const float vb = bkey::head_term(qs[is_lo ? 2u : 3u], a[2u * qi + 1u]);
            const float pa = __shfl_xor(va, 16, 32); // lo receives head 1
            const float pb = __shfl_xor(vb, 16, 32); // lo receives head 3
            if (is_lo && q_idx < q_len) {
                const uint32_t nc = uint32_t((pos_start + t_tile_start + q_idx + 1ull) / 4u);
                if (b < nc) {
                    scores[size_t(q_idx) * score_stride + b] =
                        bkey::combine_score(va, pa, vb, pb, sk);
                }
            }
        }
#endif
    };

    emit_tile(acc00, q_base0, b_col0);
    emit_tile(acc01, q_base0, b_col1);
    emit_tile(acc10, q_base1, b_col0);
    emit_tile(acc11, q_base1, b_col1);
}

// ---------------------------------------------------------------------------
// Kernel 6b: Generic fallback indexer score kernel for non-(4, 128) configs
// Grid: (ceil(max_nc / 8), q_len), Block: 256 (8 waves = 8 blocks/WG)
// ---------------------------------------------------------------------------
__global__ void k_qsa_prefill_score_generic(const uint16_t* __restrict__ q_idx_bf16, QsaPoolView pv,
                                            uint32_t slot, uint64_t pos_start,
                                            uint32_t t_tile_start, uint32_t q_len, uint32_t max_nc,
                                            uint32_t score_stride, uint32_t idx_heads,
                                            uint32_t idx_dim, uint32_t block_size,
                                            uint32_t qsa_layer_idx, float* __restrict__ scores) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t b = blockIdx.x * 8u + wave;
    const uint32_t ql = blockIdx.y;
    if (ql >= q_len || b >= max_nc) return;

    const uint32_t qt = t_tile_start + ql;
    const uint32_t nc = uint32_t((pos_start + qt + 1ull) / block_size);
    if (b >= nc) return;

    const uint32_t p_idx = b / pv.kv_layout.blocks_per_page;
    const uint32_t b_in_p = b % pv.kv_layout.blocks_per_page;
    const uint8_t* rec = pv.host_tiered
        ? ht_bkey_ptr(pv, slot, qsa_layer_idx, b)
        : (get_page_ptr(pv, slot, p_idx) +
           page_bkey_off(pv.kv_layout, qsa_layer_idx, b_in_p));
    const bool k_int8 = pv.kv_layout.bkey_int8;
    const uint16_t* kb = reinterpret_cast<const uint16_t*>(rec);
    const float k_scale =
        k_int8 ? *reinterpret_cast<const float*>(rec + kv_bkey_scale_off(idx_dim)) : 1.0f;

    const float inv_sqrt_d = rsqrtf(float(idx_dim));
    float total_relu = 0.0f;
    for (uint32_t h = 0; h < idx_heads; ++h) {
        const uint16_t* qh = q_idx_bf16 + (size_t(ql) * idx_heads + h) * idx_dim;
        float dot = 0.0f;
        for (uint32_t d = lane; d < idx_dim; d += 32u) {
            const float kv = k_int8 ? float(int8_t(rec[d])) : embdev::bf16_to_f32(kb[d]);
            dot += embdev::bf16_to_f32(qh[d]) * kv;
        }
        dot = wave_sum(dot) * k_scale;
        total_relu += fmaxf(dot, 0.0f);
    }
    if (lane == 0u) {
        scores[size_t(ql) * score_stride + b] = total_relu * inv_sqrt_d;
    }
}

// Helper: populate n_complete_per_tok[q_len] on device without H2D sync
__global__ void k_qsa_fill_nc(uint32_t* __restrict__ out_nc, uint64_t pos_start,
                              uint32_t t_tile_start, uint32_t q_len, uint32_t block_size) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < q_len) {
        out_nc[i] = uint32_t((pos_start + t_tile_start + i + 1ull) / block_size);
    }
}

// Helper: fill dense prefix selected_blocks[0..T_dense-1] if dbg->selected_blocks is requested
__global__ void k_qsa_fill_dense_sel(int32_t* __restrict__ sel, uint64_t pos_start,
                                     uint32_t T_dense, uint32_t block_size, uint32_t block_budget) {
    const uint32_t t = blockIdx.x;
    if (t >= T_dense) return;
    const uint32_t nc = uint32_t((pos_start + t + 1ull) / block_size);
    int32_t* dst = sel + size_t(t) * block_budget;
    for (uint32_t i = threadIdx.x; i < block_budget; i += blockDim.x) {
        dst[i] = (i < nc) ? int32_t(i) : -1;
    }
}

// ---------------------------------------------------------------------------
// Kernel 7a: Sparse Flash-Attention (GQA-shared BF16-WMMA) over selected blocks + open tail
//   One WG handles 1 sparse token x 1 KV head x all G = nh/nkv query heads (G <= 16),
//   sharing every K/V page load across all G query heads via 16x16x16 BF16-WMMA.
//   Launched ONCE for the entire chunk's sparse suffix (e.g. 4,096 WGs).
// Grid: (T_tile, nkv, n_splits), Block: 256 (8 waves)
// LDS: ~25.5 KiB (2 WGs/CU)
// ---------------------------------------------------------------------------
template <KvType KV, bool HOST_TIERED>
__global__ __launch_bounds__(256, 2) void k_qsa_prefill_sparse_wmma(
    const uint16_t* __restrict__ q_normed, const float* __restrict__ qg,
    QsaKvAttnView<HOST_TIERED> kvv,
    const int32_t* __restrict__ selected_blocks, float* __restrict__ partial_out,
    float* __restrict__ out, uint64_t pos_start, uint32_t t_tile_start,
    uint32_t T_tile, uint32_t nh, uint32_t nkv, uint32_t head_dim, uint32_t head_dim_v,
    uint32_t block_size, uint32_t block_budget, uint32_t n_splits) {
    const uint32_t ts = blockIdx.x;
    const uint32_t kvh = blockIdx.y;
    const uint32_t sp_id = blockIdx.z;
    if (ts >= T_tile || kvh >= nkv || sp_id >= n_splits) return;

    const uint32_t t = t_tile_start + ts;
    const uint64_t pos = pos_start + t;
    const uint32_t nc = uint32_t((pos + 1ull) / block_size);
    const uint32_t tail_len = uint32_t((pos + 1ull) % block_size);
    const uint32_t n_budget_toks = block_budget * block_size;
    const uint32_t S_sel = n_budget_toks + tail_len;

    const uint32_t G = nh / nkv;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t per_split = (S_sel + n_splits - 1u) / n_splits;
    const uint32_t t_lo = min(sp_id * per_split, S_sel);
    const uint32_t t_hi = min(t_lo + per_split, S_sel);
    const uint32_t part_stride = head_dim_v + 2u;

    if (t_lo >= t_hi) {
        if (n_splits > 1u) {
            for (uint32_t g = 0; g < G; ++g) {
                const uint32_t h = kvh * G + g;
                float* po =
                    partial_out + ((size_t(ts) * nh + h) * n_splits + sp_id) * part_stride;
                if (tid < head_dim_v) po[tid] = 0.0f;
                if (tid == 0u) {
                    po[head_dim_v] = -3.4e38f;
                    po[head_dim_v + 1u] = 0.0f;
                }
            }
        }
        return;
    }

    __shared__ alignas(16) __bf16 s_Q[8][16 * 32]; // 8 KiB
    __shared__ alignas(16) union {
        struct {
            __bf16 k[4][kDenseBKV * 32]; // 8 KiB
            float red[4][16][kDenseBKV]; // 8 KiB
        } qk;
        __bf16 vt[256 * kDenseBKV];      // 16 KiB
    } s_kv;
    __shared__ alignas(16) __bf16 s_P[16 * kDenseBKV]; // 1 KiB
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];

    // Load all G query heads of token t into XOR-swizzled s_Q (2 uint4s per thread).
    {
        const uint32_t r_pair = tid >> 5;   // 0..7
        const uint32_t c8_glob = tid & 31u; // 0..31
        const uint32_t t32 = c8_glob >> 2;  // 0..7
        const uint32_t c8 = c8_glob & 3u;   // 0..3
        const uint32_t d0 = c8_glob * 8u;
#pragma unroll
        for (uint32_t dr = 0; dr < 2u; ++dr) {
            const uint32_t r = r_pair * 2u + dr;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (r < G && d0 < head_dim) {
                const uint32_t h = kvh * G + r;
                const uint16_t* qp = q_normed + (size_t(t) * nh + h) * head_dim + d0;
                if (d0 + 8u <= head_dim && (reinterpret_cast<uintptr_t>(qp) & 15ull) == 0ull) {
                    v = *reinterpret_cast<const uint4*>(qp);
                } else {
                    uint16_t tmp[8];
#pragma unroll
                    for (uint32_t i = 0; i < 8u; ++i) {
                        tmp[i] = (d0 + i < head_dim) ? qp[i] : 0u;
                    }
                    v = make_uint4(uint32_t(tmp[0]) | (uint32_t(tmp[1]) << 16),
                                   uint32_t(tmp[2]) | (uint32_t(tmp[3]) << 16),
                                   uint32_t(tmp[4]) | (uint32_t(tmp[5]) << 16),
                                   uint32_t(tmp[6]) | (uint32_t(tmp[7]) << 16));
                }
            }
            *reinterpret_cast<uint4*>(&s_Q[t32][r * 32u + wmma::swiz_col32(r, c8)]) = v;
        }
    }
    if (tid < 16u) {
        s_m[tid] = -3.4e38f;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 0.0f;
    }
    __syncthreads();

    wmma::floatx8 acc0 = {};
    wmma::floatx8 acc1 = {};

    const float attn_scale = rsqrtf(float(head_dim));
    const uint64_t k_tok_bytes = kvv.k_tok_bytes;
    const uint64_t v_tok_bytes = kvv.v_tok_bytes;
    const int32_t* sel_blk = selected_blocks + size_t(ts) * block_budget;
    const uint32_t ks = wave >> 1;
    const uint32_t nt = wave & 1u;

    for (uint32_t t_base = t_lo; t_base < t_hi; t_base += kDenseBKV) {
        const uint32_t n_t = min(kDenseBKV, t_hi - t_base);

        // Wave w resolves its 4 selected tokens' base pointers in uniform SGPRs (no LDS/sync).
        // Fast path: aligned 4-token budget block -> 1 group lookup shared by all 4 tokens!
        // Generic path resolves each token on demand (no 4-pointer SGPR array).
        const uint32_t u0 = wave * 4u;
        const uint8_t* kb0 = nullptr;
        const uint8_t* vb0 = nullptr;
        uint32_t valid_n = 0u;
        bool slow = false;
        if (u0 < n_t) {
            const uint32_t idx0 = t_base + u0;
            if (((idx0 & 3u) == 0u) && (u0 + 4u <= n_t) && (idx0 + 4u <= n_budget_toks)) {
                const int32_t b = sel_blk[idx0 >> 2];
                const uint64_t tok0 = uint64_t(uint32_t(b)) << 2;
                kv_group_bases<HOST_TIERED>(kvv, uint32_t(tok0 >> 2), &kb0, &vb0);
                valid_n = 4u;
            } else {
                valid_n = min(4u, n_t - u0);
                slow = true;
            }
        }

        // 1 & 2. Stream K in two 128-dim halves -> S = Q_group @ K^T (16 x 32).
        // Prefetch K-half 1 and V into registers to overlap WMMA latency.
        wmma::floatx8 sc = {};
        uint4 v0, v1, v2, v3;
        {
            if (slow) {
                load_k_half_swiz_sparse<KV, HOST_TIERED>(
                    kvv, sel_blk, t_base, valid_n, n_budget_toks, nc, block_size,
                    kvh, 0u, head_dim, wave, lane, s_kv.qk.k);
            } else {
                load_k_half_swiz<KV>(kb0, k_tok_bytes, valid_n, kvh, 0u, head_dim, wave, lane,
                                     s_kv.qk.k);
            }
            __syncthreads();
            const uint32_t row_q = lane & 15u;
            const uint32_t row_k = nt * 16u + (lane & 15u);
            uint4 k1reg[2];
            if (head_dim > 128u) {
                if (slow) {
                    load_k_half_regs_sparse<KV, HOST_TIERED>(
                        kvv, sel_blk, t_base, valid_n, n_budget_toks, nc, block_size,
                        kvh, 128u, head_dim, wave, lane, k1reg);
                } else {
                    load_k_half_regs<KV>(kb0, k_tok_bytes, valid_n, kvh, 128u, head_dim, lane,
                                         k1reg);
                }
            }
#pragma unroll
            for (uint32_t sub16 = 0; sub16 < 2u; ++sub16) {
                wmma::bf16_frag fa, fb;
                wmma::load_frag_swiz32(fa, s_Q[ks], row_q, lane, sub16);
                wmma::load_frag_swiz32(fb, s_kv.qk.k[ks], row_k, lane, sub16);
                sc = wmma::mma_bf16(fa, fb, sc);
            }
            if (head_dim > 128u) {
                __syncthreads();
                store_k_half_swiz(k1reg, wave, lane, s_kv.qk.k);
                __syncthreads();
#pragma unroll
                for (uint32_t sub16 = 0; sub16 < 2u; ++sub16) {
                    wmma::bf16_frag fa, fb;
                    wmma::load_frag_swiz32(fa, s_Q[4u + ks], row_q, lane, sub16);
                    wmma::load_frag_swiz32(fb, s_kv.qk.k[ks], row_k, lane, sub16);
                    sc = wmma::mma_bf16(fa, fb, sc);
                }
            }
            const uint32_t col = nt * 16u + wmma::acc_col(lane);
#pragma unroll
            for (uint32_t l = 0; l < 8u; ++l) {
                s_kv.qk.red[ks][wmma::acc_row(lane, l)][col] = sc[l];
            }
        }
        __syncthreads();

        // Issue V global loads into registers so they overlap the softmax phase.
        if (slow) {
            load_v_transposed_regs_sparse<KV, HOST_TIERED>(
                kvv, sel_blk, t_base, valid_n, n_budget_toks, nc, block_size,
                kvh, head_dim_v, wave, lane, v0, v1, v2, v3);
        } else {
            load_v_transposed_regs<KV>(vb0, v_tok_bytes, valid_n, kvh, head_dim_v, lane,
                                       v0, v1, v2, v3);
        }

        // 3. 256-thread (8-wave) parallel online fp32 softmax over n_t tokens per head g.
        {
            const uint32_t u = lane;
            const bool valid = (u < n_t);
#pragma unroll
            for (uint32_t r_it = 0; r_it < 2u; ++r_it) {
                const uint32_t g = r_it * 8u + wave;
                if (g < G) {
                    float sv = -3.4e38f;
                    if (valid) {
                        const float dot = (s_kv.qk.red[0][g][u] + s_kv.qk.red[1][g][u]) +
                                          (s_kv.qk.red[2][g][u] + s_kv.qk.red[3][g][u]);
                        sv = dot * attn_scale;
                    }
                    const float m_old = s_m[g];
                    const float m_new = fmaxf(m_old, wave_max(sv));
                    const float p = valid ? expf(sv - m_new) : 0.0f;
                    const float l_tile = wave_sum(p);
                    s_P[g * 32u + wmma::swiz_col32(g, u >> 3) + (u & 7u)] = f32_to_bf16(p);
                    if (lane == 0u) {
                        const float l_old = s_l[g];
                        const float alpha = (l_old > 0.0f) ? expf(m_old - m_new) : 0.0f;
                        s_m[g] = m_new;
                        s_l[g] = l_old * alpha + l_tile;
                        s_alpha[g] = alpha;
                    }
                } else {
                    s_P[g * 32u + wmma::swiz_col32(g, u >> 3) + (u & 7u)] = bf16_from_bits(0u);
                    if (lane == 0u) s_alpha[g] = 1.0f;
                }
            }
        }
        __syncthreads();

        // 4. Store prefetched V tile transposed into XOR-swizzled s_kv.vt[256*32].
        store_v_transposed_swiz(v0, v1, v2, v3, head_dim_v, wave, lane, s_kv.vt);
        __syncthreads();

        // 5. Rescale running O accumulators and accumulate O += P @ V via BF16-WMMA.
#pragma unroll
        for (uint32_t l = 0; l < 8u; ++l) {
            const float a = s_alpha[wmma::acc_row(lane, l)];
            acc0[l] *= a;
            acc1[l] *= a;
        }
        {
            const uint32_t row_p = lane & 15u;
            const uint32_t d0 = wave * 32u + (lane & 15u);
            const uint32_t d1 = d0 + 16u;
#pragma unroll
            for (uint32_t sub16 = 0; sub16 < 2u; ++sub16) {
                wmma::bf16_frag fp, fv0, fv1;
                wmma::load_frag_swiz32(fp, s_P, row_p, lane, sub16);
                wmma::load_frag_swiz32(fv0, s_kv.vt, d0, lane, sub16);
                wmma::load_frag_swiz32(fv1, s_kv.vt, d1, lane, sub16);
                acc0 = wmma::mma_bf16(fp, fv0, acc0);
                acc1 = wmma::mma_bf16(fp, fv1, acc1);
            }
        }
        __syncthreads();
    }

    const uint32_t c0 = wave * 32u + wmma::acc_col(lane);
    const uint32_t c1 = c0 + 16u;
    if (n_splits == 1u) {
#pragma unroll
        for (uint32_t l = 0; l < 8u; ++l) {
            const uint32_t g = wmma::acc_row(lane, l);
            if (g < G) {
                const uint32_t h = kvh * G + g;
                const float inv_l = (s_l[g] > 0.0f) ? (1.0f / s_l[g]) : 0.0f;
                const size_t qg_base = (size_t(t) * nh + h) * (2u * head_dim) + head_dim;
                const size_t out_base = (size_t(t) * nh + h) * head_dim_v;
                if (c0 < head_dim_v) {
                    out[out_base + c0] = (acc0[l] * inv_l) * embdev::sigmoid_f32(qg[qg_base + c0]);
                }
                if (c1 < head_dim_v) {
                    out[out_base + c1] = (acc1[l] * inv_l) * embdev::sigmoid_f32(qg[qg_base + c1]);
                }
            }
        }
    } else {
#pragma unroll
        for (uint32_t l = 0; l < 8u; ++l) {
            const uint32_t g = wmma::acc_row(lane, l);
            if (g < G) {
                const uint32_t h = kvh * G + g;
                float* po =
                    partial_out + ((size_t(ts) * nh + h) * n_splits + sp_id) * part_stride;
                if (c0 < head_dim_v) po[c0] = acc0[l];
                if (c1 < head_dim_v) po[c1] = acc1[l];
            }
        }
        if (tid < G) {
            const uint32_t h = kvh * G + tid;
            float* po = partial_out + ((size_t(ts) * nh + h) * n_splits + sp_id) * part_stride;
            po[head_dim_v] = s_m[tid];
            po[head_dim_v + 1u] = s_l[tid];
        }
    }
}

__device__ __forceinline__ uint32_t lds_lower_bound(const int32_t* arr, uint32_t n, int32_t key) {
    uint32_t lo = 0u, hi = n;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (arr[mid] < key) lo = mid + 1u;
        else hi = mid;
    }
    return lo;
}

// ---------------------------------------------------------------------------
// Kernel 7a-union: 2-Query Block-Union Sparse Flash-Attention (G <= 8, n_splits == 1)
//   Packs 2 adjacent sparse tokens (ts0, ts1) x G query heads into all 16 WMMA rows
//   (100% WMMA utilization on 35B G=8 instead of 50% zero-padding) and iterates over
//   the exact deduplicated union of their top-512 selected blocks with per-token masking
//   (~1.7x less KV traffic & dequant, 100% exact top-512 math).
// Grid: (ceil(T_tile / 2), nkv, 1), Block: 256 (8 waves)
// LDS: ~30.2 KiB (<= 32 KiB -> 2 WGs/CU on gfx11 and gfx12)
// ---------------------------------------------------------------------------
template <KvType KV, bool HOST_TIERED>
__global__ __launch_bounds__(256, 2) void k_qsa_prefill_sparse_union_wmma(
    const uint16_t* __restrict__ q_normed, const float* __restrict__ qg,
    QsaKvAttnView<HOST_TIERED> kvv,
    const int32_t* __restrict__ selected_blocks, float* __restrict__ out,
    uint64_t pos_start, uint32_t t_tile_start, uint32_t T_tile, uint32_t nh, uint32_t nkv,
    uint32_t head_dim, uint32_t head_dim_v, uint32_t block_size, uint32_t block_budget) {
    const uint32_t ts0 = blockIdx.x * 2u;
    const uint32_t kvh = blockIdx.y;
    if (ts0 >= T_tile || kvh >= nkv) return;
    const uint32_t ts1 = ts0 + 1u;
    const bool has_q1 = (ts1 < T_tile);

    const uint32_t t0 = t_tile_start + ts0;
    const uint32_t t1 = t0 + 1u;
    const uint64_t pos0 = pos_start + t0;
    const uint32_t nc0 = uint32_t((pos0 + 1ull) / block_size);
    const uint32_t tail0 = uint32_t((pos0 + 1ull) % block_size);
    const uint64_t pos1 = pos0 + 1ull;
    const uint32_t nc1 = has_q1 ? uint32_t((pos1 + 1ull) / block_size) : nc0;
    const uint32_t tail1 = has_q1 ? uint32_t((pos1 + 1ull) % block_size) : 0u;

    const uint32_t G = nh / nkv; // <= 8
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ alignas(16) __bf16 s_Q[8][16 * 32]; // 8 KiB
    __shared__ alignas(16) union {
        struct {
            int32_t a[512];
            int32_t b[512];
            uint16_t pref_b[513];
            uint16_t wsum[8];
            uint16_t woff[8];
            uint16_t wtot;
        } merge;
        struct {
            __bf16 k[4][kDenseBKV * 32]; // 8 KiB
            float red[4][16][kDenseBKV]; // 8 KiB
        } qk;
        __bf16 vt[256 * kDenseBKV];      // 16 KiB
    } s_kv;
    __shared__ alignas(16) __bf16 s_P[16 * kDenseBKV]; // 1 KiB
    __shared__ int32_t s_union_blk[1024];              // 4 KiB
    __shared__ uint8_t s_union_mask[1024];             // 1 KiB
    __shared__ uint8_t s_tile_mask[32];                // 32 B
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];

    // 1. Load Q for ts0 into rows [0..G-1] and ts1 into rows [8..8+G-1] of XOR-swizzled s_Q.
    {
        const uint32_t r_pair = tid >> 5;   // 0..7
        const uint32_t c8_glob = tid & 31u; // 0..31
        const uint32_t t32 = c8_glob >> 2;  // 0..7
        const uint32_t c8 = c8_glob & 3u;   // 0..3
        const uint32_t d0 = c8_glob * 8u;
#pragma unroll
        for (uint32_t dr = 0u; dr < 2u; ++dr) {
            const uint32_t r = r_pair * 2u + dr;
            const uint32_t q_sel = r >> 3; // 0 -> ts0, 1 -> ts1
            const uint32_t g = r & 7u;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (g < G && (q_sel == 0u || has_q1) && d0 < head_dim) {
                const uint32_t qt = (q_sel == 0u) ? t0 : t1;
                const uint32_t h = kvh * G + g;
                const uint16_t* qp = q_normed + (size_t(qt) * nh + h) * head_dim + d0;
                if (d0 + 8u <= head_dim && (reinterpret_cast<uintptr_t>(qp) & 15ull) == 0ull) {
                    v = *reinterpret_cast<const uint4*>(qp);
                } else {
                    uint16_t tmp[8];
#pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        tmp[i] = (d0 + i < head_dim) ? qp[i] : 0u;
                    }
                    v = make_uint4(uint32_t(tmp[0]) | (uint32_t(tmp[1]) << 16),
                                   uint32_t(tmp[2]) | (uint32_t(tmp[3]) << 16),
                                   uint32_t(tmp[4]) | (uint32_t(tmp[5]) << 16),
                                   uint32_t(tmp[6]) | (uint32_t(tmp[7]) << 16));
                }
            }
            *reinterpret_cast<uint4*>(&s_Q[t32][r * 32u + wmma::swiz_col32(r, c8)]) = v;
        }
    }
    if (tid < 16u) {
        s_m[tid] = -3.4e38f;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 0.0f;
    }

    // 2. Parallel exact sorted union of sel_blk[ts0] and sel_blk[ts1] in LDS.
    const int32_t* sel0 = selected_blocks + size_t(ts0) * block_budget;
    uint32_t U = block_budget;
    if (!has_q1) {
        for (uint32_t i = tid; i < block_budget; i += 256u) {
            s_union_blk[i] = sel0[i];
            s_union_mask[i] = 1u;
        }
        __syncthreads();
    } else {
        const int32_t* sel1 = selected_blocks + size_t(ts1) * block_budget;
        for (uint32_t i = tid; i < block_budget; i += 256u) {
            s_kv.merge.a[i] = sel0[i];
            s_kv.merge.b[i] = sel1[i];
        }
        __syncthreads();

        uint32_t pa[2] = {0u, 0u};
        uint32_t fb[2] = {0u, 0u};
#pragma unroll
        for (uint32_t k = 0u; k < 2u; ++k) {
            const uint32_t j = tid + k * 256u;
            if (j < block_budget) {
                const int32_t x = s_kv.merge.b[j];
                const uint32_t p = lds_lower_bound(s_kv.merge.a, block_budget, x);
                pa[k] = p;
                fb[k] = (p < block_budget && s_kv.merge.a[p] == x) ? 0u : 1u;
                s_kv.merge.pref_b[j] = uint16_t(fb[k]);
            }
        }
        __syncthreads();

        // 256-thread exclusive prefix sum over s_kv.merge.pref_b[0..block_budget-1]
        uint32_t running = 0u;
        for (uint32_t base = 0u; base < block_budget; base += 256u) {
            const uint32_t idx = base + tid;
            const uint32_t val = (idx < block_budget) ? uint32_t(s_kv.merge.pref_b[idx]) : 0u;
            uint32_t inc = val;
#pragma unroll
            for (uint32_t d = 1u; d < 32u; d <<= 1) {
                const uint32_t y = __shfl_up(inc, int(d), 32);
                if (lane >= d) inc += y;
            }
            if (lane == 31u) s_kv.merge.wsum[wave] = uint16_t(inc);
            __syncthreads();
            if (wave == 0u) {
                const uint32_t wv = (lane < 8u) ? uint32_t(s_kv.merge.wsum[lane]) : 0u;
                uint32_t winc = wv;
#pragma unroll
                for (uint32_t d = 1u; d < 8u; d <<= 1) {
                    const uint32_t y = __shfl_up(winc, int(d), 32);
                    if (lane >= d) winc += y;
                }
                if (lane < 8u) s_kv.merge.woff[lane] = uint16_t(winc - wv);
                if (lane == 7u) s_kv.merge.wtot = uint16_t(winc);
            }
            __syncthreads();
            if (idx < block_budget) {
                s_kv.merge.pref_b[idx] =
                    uint16_t(running + uint32_t(s_kv.merge.woff[wave]) + (inc - val));
            }
            running += uint32_t(s_kv.merge.wtot);
            __syncthreads();
        }
        if (tid == 0u) s_kv.merge.pref_b[block_budget] = uint16_t(running);
        __syncthreads();

        for (uint32_t i = tid; i < block_budget; i += 256u) {
            const int32_t x = s_kv.merge.a[i];
            const uint32_t pb = lds_lower_bound(s_kv.merge.b, block_budget, x);
            const bool in_b = (pb < block_budget && s_kv.merge.b[pb] == x);
            const uint32_t out_idx = i + uint32_t(s_kv.merge.pref_b[pb]);
            s_union_blk[out_idx] = x;
            s_union_mask[out_idx] = in_b ? 3u : 1u;
        }
#pragma unroll
        for (uint32_t k = 0u; k < 2u; ++k) {
            const uint32_t j = tid + k * 256u;
            if (j < block_budget && fb[k] != 0u) {
                const uint32_t out_idx = pa[k] + uint32_t(s_kv.merge.pref_b[j]);
                s_union_blk[out_idx] = s_kv.merge.b[j];
                s_union_mask[out_idx] = 2u;
            }
        }
        U = block_budget + uint32_t(s_kv.merge.pref_b[block_budget]);
        __syncthreads();
    }

    // 3. Determine if a final tail tile (1..3 open-block tokens) is needed.
    uint32_t n_tail_tot = 0u;
    uint64_t tail_tok_base = 0ull;
    uint8_t tail_m[4] = {0u, 0u, 0u, 0u};
    if (tail0 > 0u) {
        tail_tok_base = uint64_t(nc0) * block_size;
        if (has_q1 && nc1 == nc0) {
            n_tail_tot = tail1; // == tail0 + 1 <= 3
            for (uint32_t j = 0u; j < tail0; ++j) tail_m[j] = 3u;
            tail_m[tail0] = 2u;
        } else {
            n_tail_tot = tail0; // <= 3
            for (uint32_t j = 0u; j < tail0; ++j) tail_m[j] = 1u;
        }
    } else if (has_q1 && tail1 > 0u) {
        tail_tok_base = uint64_t(nc1) * block_size;
        n_tail_tot = tail1; // == 1
        tail_m[0] = 2u;
    }

    const uint32_t n_union_tiles = (U + 7u) >> 3;
    const uint32_t total_tiles = n_union_tiles + (n_tail_tot > 0u ? 1u : 0u);

    wmma::floatx8 acc0 = {};
    wmma::floatx8 acc1 = {};

    const float attn_scale = rsqrtf(float(head_dim));
    const uint64_t k_tok_bytes = kvv.k_tok_bytes;
    const uint64_t v_tok_bytes = kvv.v_tok_bytes;
    const uint32_t ks = wave >> 1;
    const uint32_t nt = wave & 1u;

    for (uint32_t tile = 0u; tile < total_tiles; ++tile) {
        const uint8_t* kb0 = nullptr;
        const uint8_t* vb0 = nullptr;
        uint32_t valid_n = 0u;

        if (tile < n_union_tiles) {
            const uint32_t ub = tile * 8u + wave;
            uint8_t m2 = 0u;
            if (ub < U) {
                const int32_t b = s_union_blk[ub];
                m2 = s_union_mask[ub];
                const uint64_t tok0 = uint64_t(uint32_t(b)) << 2;
                kv_group_bases<HOST_TIERED>(kvv, uint32_t(tok0 >> 2), &kb0, &vb0);
                valid_n = 4u;
            }
            if (lane < 4u) s_tile_mask[wave * 4u + lane] = m2;
        } else {
            if (wave == 0u) {
                kv_group_bases<HOST_TIERED>(kvv, uint32_t(tail_tok_base >> 2), &kb0, &vb0);
                valid_n = n_tail_tot;
                if (lane < 4u) s_tile_mask[lane] = tail_m[lane];
            } else {
                if (lane < 4u) s_tile_mask[wave * 4u + lane] = 0u;
            }
        }

        // Stream K in two 128-dim halves -> S = Q_pair @ K^T (16 x 32).
        // Prefetch K-half 1 and V into registers to overlap WMMA latency.
        wmma::floatx8 sc = {};
        uint4 v0, v1, v2, v3;
        {
            load_k_half_swiz<KV>(kb0, k_tok_bytes, valid_n, kvh, 0u, head_dim, wave, lane,
                                 s_kv.qk.k);
            __syncthreads();
            const uint32_t row_q = lane & 15u;
            const uint32_t row_k = nt * 16u + (lane & 15u);
            uint4 k1reg[2];
            if (head_dim > 128u) {
                load_k_half_regs<KV>(kb0, k_tok_bytes, valid_n, kvh, 128u, head_dim, lane,
                                     k1reg);
            }
#pragma unroll
            for (uint32_t sub16 = 0u; sub16 < 2u; ++sub16) {
                wmma::bf16_frag fa, fb;
                wmma::load_frag_swiz32(fa, s_Q[ks], row_q, lane, sub16);
                wmma::load_frag_swiz32(fb, s_kv.qk.k[ks], row_k, lane, sub16);
                sc = wmma::mma_bf16(fa, fb, sc);
            }
            if (head_dim > 128u) {
                __syncthreads();
                store_k_half_swiz(k1reg, wave, lane, s_kv.qk.k);
                __syncthreads();
#pragma unroll
                for (uint32_t sub16 = 0u; sub16 < 2u; ++sub16) {
                    wmma::bf16_frag fa, fb;
                    wmma::load_frag_swiz32(fa, s_Q[4u + ks], row_q, lane, sub16);
                    wmma::load_frag_swiz32(fb, s_kv.qk.k[ks], row_k, lane, sub16);
                    sc = wmma::mma_bf16(fa, fb, sc);
                }
            }
            const uint32_t col = nt * 16u + wmma::acc_col(lane);
#pragma unroll
            for (uint32_t l = 0u; l < 8u; ++l) {
                s_kv.qk.red[ks][wmma::acc_row(lane, l)][col] = sc[l];
            }
        }
        __syncthreads();

        // Issue V global loads into registers so they overlap the softmax phase.
        load_v_transposed_regs<KV>(vb0, v_tok_bytes, valid_n, kvh, head_dim_v, lane,
                                   v0, v1, v2, v3);

        // 256-thread parallel online fp32 softmax for all 16 rows (ts0 heads 0..G-1, ts1 heads 0..G-1).
        {
            const uint32_t u = lane;
            const uint8_t umask = s_tile_mask[u];
#pragma unroll
            for (uint32_t r_it = 0u; r_it < 2u; ++r_it) {
                const uint32_t row = r_it * 8u + wave;
                const bool row_active = (wave < G) && (r_it == 0u || has_q1);
                const uint8_t q_bit = (r_it == 0u) ? 1u : 2u;
                if (row_active) {
                    const bool valid = ((umask & q_bit) != 0u);
                    float sv = -3.4e38f;
                    if (valid) {
                        const float dot = (s_kv.qk.red[0][row][u] + s_kv.qk.red[1][row][u]) +
                                          (s_kv.qk.red[2][row][u] + s_kv.qk.red[3][row][u]);
                        sv = dot * attn_scale;
                    }
                    const float m_old = s_m[row];
                    const float m_new = fmaxf(m_old, wave_max(sv));
                    const float p = valid ? expf(sv - m_new) : 0.0f;
                    const float l_tile = wave_sum(p);
                    s_P[row * 32u + wmma::swiz_col32(row, u >> 3) + (u & 7u)] = f32_to_bf16(p);
                    if (lane == 0u) {
                        const float l_old = s_l[row];
                        const float alpha = (l_old > 0.0f) ? expf(m_old - m_new) : 0.0f;
                        s_m[row] = m_new;
                        s_l[row] = l_old * alpha + l_tile;
                        s_alpha[row] = alpha;
                    }
                } else {
                    s_P[row * 32u + wmma::swiz_col32(row, u >> 3) + (u & 7u)] = bf16_from_bits(0u);
                    if (lane == 0u) s_alpha[row] = 1.0f;
                }
            }
        }
        __syncthreads();

        // Store prefetched V tile transposed into XOR-swizzled s_kv.vt[256*32].
        store_v_transposed_swiz(v0, v1, v2, v3, head_dim_v, wave, lane, s_kv.vt);
        __syncthreads();

        // Rescale running O accumulators and accumulate O += P @ V via BF16-WMMA.
#pragma unroll
        for (uint32_t l = 0u; l < 8u; ++l) {
            const float a = s_alpha[wmma::acc_row(lane, l)];
            acc0[l] *= a;
            acc1[l] *= a;
        }
        {
            const uint32_t row_p = lane & 15u;
            const uint32_t d0 = wave * 32u + (lane & 15u);
            const uint32_t d1 = d0 + 16u;
#pragma unroll
            for (uint32_t sub16 = 0u; sub16 < 2u; ++sub16) {
                wmma::bf16_frag fp, fv0, fv1;
                wmma::load_frag_swiz32(fp, s_P, row_p, lane, sub16);
                wmma::load_frag_swiz32(fv0, s_kv.vt, d0, lane, sub16);
                wmma::load_frag_swiz32(fv1, s_kv.vt, d1, lane, sub16);
                acc0 = wmma::mma_bf16(fp, fv0, acc0);
                acc1 = wmma::mma_bf16(fp, fv1, acc1);
            }
        }
        __syncthreads();
    }

    const uint32_t c0 = wave * 32u + wmma::acc_col(lane);
    const uint32_t c1 = c0 + 16u;
#pragma unroll
    for (uint32_t l = 0u; l < 8u; ++l) {
        const uint32_t row = wmma::acc_row(lane, l);
        const uint32_t q_sel = row >> 3;
        const uint32_t g = row & 7u;
        if (g < G && (q_sel == 0u || has_q1)) {
            const uint32_t qt = (q_sel == 0u) ? t0 : t1;
            const uint32_t h = kvh * G + g;
            const float inv_l = (s_l[row] > 0.0f) ? (1.0f / s_l[row]) : 0.0f;
            const size_t qg_base = (size_t(qt) * nh + h) * (2u * head_dim) + head_dim;
            const size_t out_base = (size_t(qt) * nh + h) * head_dim_v;
            if (c0 < head_dim_v) {
                out[out_base + c0] = (acc0[l] * inv_l) * embdev::sigmoid_f32(qg[qg_base + c0]);
            }
            if (c1 < head_dim_v) {
                out[out_base + c1] = (acc1[l] * inv_l) * embdev::sigmoid_f32(qg[qg_base + c1]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 7b: Split-K reduce for small sparse tiles (T_sparse < kSparseSplitThresh)
// Grid: (T_sparse, nh), Block: 256
// ---------------------------------------------------------------------------
__global__ void k_qsa_prefill_sparse_reduce(const float* __restrict__ partial_out,
                                            const float* __restrict__ qg, float* __restrict__ out,
                                            uint32_t t_tile_start, uint32_t T_tile, uint32_t nh,
                                            uint32_t head_dim, uint32_t head_dim_v,
                                            uint32_t n_splits) {
    const uint32_t ts = blockIdx.x;
    const uint32_t h = blockIdx.y;
    if (ts >= T_tile || h >= nh) return;
    const uint32_t d = threadIdx.x;
    if (d >= head_dim_v) return;

    const uint32_t part_stride = head_dim_v + 2u;
    const float* po_base = partial_out + (size_t(ts) * nh + h) * n_splits * part_stride;

    float m_max = -3.4e38f;
    for (uint32_t s = 0; s < n_splits; ++s) {
        const float l_s = po_base[s * part_stride + head_dim_v + 1u];
        if (l_s > 0.0f) m_max = fmaxf(m_max, po_base[s * part_stride + head_dim_v]);
    }

    float l_tot = 0.0f;
    float o_sum = 0.0f;
    for (uint32_t s = 0; s < n_splits; ++s) {
        const float* po = po_base + s * part_stride;
        const float l_s = po[head_dim_v + 1u];
        if (l_s > 0.0f) {
            const float w_s = expf(po[head_dim_v] - m_max);
            l_tot += l_s * w_s;
            o_sum += po[d] * w_s;
        }
    }

    const uint32_t t = t_tile_start + ts;
    const float o_norm = (l_tot > 0.0f) ? (o_sum / l_tot) : 0.0f;
    const float gate = qg[(size_t(t) * nh + h) * (2u * head_dim) + head_dim + d];
    out[(size_t(t) * nh + h) * head_dim_v + d] = o_norm * embdev::sigmoid_f32(gate);
}

// ---------------------------------------------------------------------------
// Validation, workspace layout, and template dispatchers
// ---------------------------------------------------------------------------

constexpr size_t align256(size_t x) { return (x + 255u) & ~size_t(255u); }

void validate_cfg(const QsaConfig& cfg) {
    if (cfg.nh == 0 || cfg.nkv == 0 || (cfg.nh % cfg.nkv) != 0) {
        throw std::runtime_error("qsa_prefill: invalid nh / nkv");
    }
    const uint32_t G = cfg.nh / cfg.nkv;
    if (G > 16u) throw std::runtime_error("qsa_prefill: GQA ratio > 16 unsupported");
    if (cfg.head_dim == 0 || cfg.head_dim > 256u || cfg.head_dim_v == 0 || cfg.head_dim_v > 256u) {
        throw std::runtime_error("qsa_prefill: head_dim must be in 1..256");
    }
    if (cfg.rope_dims > cfg.head_dim || cfg.rope_dims > cfg.idx_dim || (cfg.rope_dims % 2u) != 0u ||
        cfg.rope_dims > 128u) {
        throw std::runtime_error("qsa_prefill: invalid rope_dims");
    }
    if (cfg.idx_heads == 0 || cfg.idx_dim == 0 || cfg.idx_dim > 128u || cfg.block_size != 4u) {
        throw std::runtime_error("qsa_prefill: invalid indexer dims (block_size=4, idx_dim<=128)");
    }
    if (cfg.block_budget == 0 || cfg.block_budget > 512u) {
        throw std::runtime_error("qsa_prefill: block_budget must be in 1..512");
    }
    if (cfg.qsa_layer_idx >= cfg.n_qsa_layers) {
        throw std::runtime_error("qsa_prefill: qsa_layer_idx out of range");
    }
}

uint32_t choose_score_q_tile(uint32_t max_T, uint64_t stride_blocks) {
    const uint32_t cap = std::min(max_T, kMaxScoreQTile);
    if (stride_blocks == 0) return cap;
    const uint64_t row_bytes = stride_blocks * sizeof(float);
    uint64_t fit = kScoreTileBudgetBytes / row_bytes;
    // Prefer 64-query tiles when the budget fits them (32-query minimum).
    const uint64_t align = (fit >= 64u) ? 64ull : uint64_t(kMinScoreQTile);
    fit = (fit / align) * align;
    if (fit < kMinScoreQTile) fit = kMinScoreQTile;
    return uint32_t(std::min<uint64_t>(cap, fit));
}

struct QsaPrefillLayout {
    size_t q_normed_off = 0;
    size_t q_idx_off = 0;
    size_t q_i8_off = 0;     // int8 block keys: quantised query tile [q_cap][4][128] int8
    size_t q_scale_off = 0;  // int8 block keys: per-(query, head) scales [q_cap][4] fp32
    size_t sel_blk_off = 0;
    size_t tile_scores_off = 0;
    size_t tile_nc_off = 0;
    size_t partial_off = 0;
    uint32_t q_tile = 0;
    size_t total = 0;
};

QsaPrefillLayout make_layout(const QsaConfig& cfg, uint32_t max_T, uint64_t max_ctx_tokens) {
    QsaPrefillLayout L;
    const uint64_t max_blocks = (max_ctx_tokens + cfg.block_size - 1u) / cfg.block_size;
    // Round block stride up to multiple of 4 so every score row is 16-byte aligned for radix vec4.
    const uint64_t max_stride = (max_blocks + 3ull) & ~3ull;
    const uint32_t q_cap = std::min(max_T, kMaxScoreQTile);
    L.q_tile = choose_score_q_tile(max_T, max_stride);
    const size_t scores_bytes = std::max(
        size_t(L.q_tile) * max_stride * sizeof(float),
        std::min(size_t(q_cap) * max_stride * sizeof(float), kScoreTileBudgetBytes));
    const uint32_t max_split_T = std::min(max_T, kSparseSplitThresh);
    size_t off = 0;
    L.q_normed_off = off;
    off = align256(off + size_t(max_T) * cfg.nh * cfg.head_dim * sizeof(uint16_t));
    L.q_idx_off = off;
    off = align256(off + size_t(q_cap) * cfg.idx_heads * cfg.idx_dim * sizeof(uint16_t));
    L.q_i8_off = off;
    off = align256(off + size_t(q_cap) * cfg.idx_heads * cfg.idx_dim);
    L.q_scale_off = off;
    off = align256(off + size_t(q_cap) * cfg.idx_heads * sizeof(float));
    L.sel_blk_off = off;
    off = align256(off + size_t(max_T) * cfg.block_budget * sizeof(int32_t));
    L.tile_scores_off = off;
    off = align256(off + scores_bytes);
    L.tile_nc_off = off;
    off = align256(off + size_t(q_cap) * sizeof(uint32_t));
    L.partial_off = off;
    off = align256(off + size_t(max_split_T) * cfg.nh * kMaxSparseSplits *
                             (cfg.head_dim_v + 2u) * sizeof(float));
    L.total = off;
    return L;
}

template <KvType KV>
void launch_kv_append(hipStream_t st, const float* k, const float* v, const float* k_norm,
                      const QsaPoolView& pv, uint32_t slot, uint64_t pos_start, uint32_t T,
                      const QsaConfig& cfg, const int32_t* pos_thw, int64_t rope_delta) {
    EMBER_QSAP_LAUNCH(k_qsa_prefill_kv_append<KV>, dim3(T), dim3(kBlock), 0, st, k, v, k_norm, pv,
                      slot, pos_start, T, cfg.nkv, cfg.head_dim, cfg.head_dim_v, cfg.rope_dims,
                      cfg.rope_theta, cfg.rms_eps, cfg.qsa_layer_idx, pos_thw, rope_delta,
                      cfg.mrope_sec[1], cfg.mrope_sec[2]);
}

template <KvType KV, bool HOST_TIERED>
void launch_dense_wmma_impl(hipStream_t st, const uint16_t* q_normed, const float* qg,
                            const QsaPoolView& pv, uint32_t slot, uint64_t pos_start,
                            uint32_t T_dense, const QsaConfig& cfg, float* out) {
    const QsaKvAttnView<HOST_TIERED> kvv =
        make_kv_attn_view<HOST_TIERED>(pv, slot, cfg.qsa_layer_idx);
    const uint32_t q_tiles = (T_dense + kDenseBQ - 1u) / kDenseBQ;
#define EMBER_QSA_DENSE_KERN k_qsa_prefill_dense_wmma<KV, HOST_TIERED>
    EMBER_QSAP_LAUNCH(EMBER_QSA_DENSE_KERN, dim3(q_tiles, cfg.nh),
                      dim3(kBlock), 0, st, q_normed, qg, kvv, pos_start, T_dense, cfg.nh, cfg.nkv,
                      cfg.head_dim, cfg.head_dim_v, out);
#undef EMBER_QSA_DENSE_KERN
}

template <KvType KV>
void launch_dense_wmma(hipStream_t st, const uint16_t* q_normed, const float* qg,
                       const QsaPoolView& pv, uint32_t slot, uint64_t pos_start, uint32_t T_dense,
                       const QsaConfig& cfg, float* out) {
    if (pv.host_tiered) {
        launch_dense_wmma_impl<KV, true>(st, q_normed, qg, pv, slot, pos_start, T_dense, cfg, out);
    } else {
        launch_dense_wmma_impl<KV, false>(st, q_normed, qg, pv, slot, pos_start, T_dense, cfg, out);
    }
}

template <KvType KV, bool HOST_TIERED>
void launch_sparse_wmma_impl(hipStream_t st, const uint16_t* q_normed, const float* qg,
                             const QsaPoolView& pv, const int32_t* sel_blk, float* partial_out,
                             float* out, uint32_t slot, uint64_t pos_start,
                             uint32_t t_tile_start, uint32_t T_tile, const QsaConfig& cfg,
                             uint32_t n_splits) {
    const QsaKvAttnView<HOST_TIERED> kvv =
        make_kv_attn_view<HOST_TIERED>(pv, slot, cfg.qsa_layer_idx);
    const uint32_t G = cfg.nh / cfg.nkv;
    if (G <= 8u && n_splits == 1u && T_tile >= 2u) {
        const uint32_t pairs = (T_tile + 1u) / 2u;
#define EMBER_QSA_UNION_KERN k_qsa_prefill_sparse_union_wmma<KV, HOST_TIERED>
        EMBER_QSAP_LAUNCH(EMBER_QSA_UNION_KERN,
                          dim3(pairs, cfg.nkv, 1u), dim3(kBlock), 0, st, q_normed, qg, kvv,
                          sel_blk, out, pos_start, t_tile_start, T_tile, cfg.nh, cfg.nkv,
                          cfg.head_dim, cfg.head_dim_v, cfg.block_size, cfg.block_budget);
#undef EMBER_QSA_UNION_KERN
        return;
    }
#define EMBER_QSA_SPARSE_KERN k_qsa_prefill_sparse_wmma<KV, HOST_TIERED>
    EMBER_QSAP_LAUNCH(EMBER_QSA_SPARSE_KERN,
                      dim3(T_tile, cfg.nkv, n_splits), dim3(kBlock), 0, st, q_normed, qg, kvv,
                      sel_blk, partial_out, out, pos_start, t_tile_start, T_tile, cfg.nh,
                      cfg.nkv, cfg.head_dim, cfg.head_dim_v, cfg.block_size, cfg.block_budget,
                      n_splits);
#undef EMBER_QSA_SPARSE_KERN
}

template <KvType KV>
void launch_sparse_wmma(hipStream_t st, const uint16_t* q_normed, const float* qg,
                        const QsaPoolView& pv, const int32_t* sel_blk, float* partial_out,
                        float* out, uint32_t slot, uint64_t pos_start, uint32_t t_tile_start,
                        uint32_t T_tile, const QsaConfig& cfg, uint32_t n_splits) {
    if (pv.host_tiered) {
        launch_sparse_wmma_impl<KV, true>(st, q_normed, qg, pv, sel_blk, partial_out, out, slot,
                                          pos_start, t_tile_start, T_tile, cfg, n_splits);
    } else {
        launch_sparse_wmma_impl<KV, false>(st, q_normed, qg, pv, sel_blk, partial_out, out, slot,
                                           pos_start, t_tile_start, T_tile, cfg, n_splits);
    }
}

struct QsaPfSubProf {
    bool enabled = false;
    uint64_t calls = 0;
    uint64_t tiles = 0;
    double ms_prep_q = 0, ms_kv_append = 0, ms_bkey = 0, ms_dense = 0;
    double ms_prep_idx = 0, ms_score = 0, ms_radix = 0, ms_sparse = 0, ms_reduce = 0;
    hipEvent_t e0 = nullptr, e1 = nullptr;

    QsaPfSubProf() {
        const char* e = std::getenv("EMBER_PROFILE_PREFILL_SUB");
        enabled = (e && e[0] != '\0' && std::strcmp(e, "0") != 0);
    }
    ~QsaPfSubProf() {
        if (enabled && calls > 0) {
            const double tot = ms_prep_q + ms_kv_append + ms_bkey + ms_dense + ms_prep_idx +
                               ms_score + ms_radix + ms_sparse + ms_reduce;
            std::fprintf(stderr,
                         "\n[ember-qsa-pf-sub] calls=%llu tiles=%llu sum=%.2f s\n"
                         "  prep_q=%.3f s | kv_append=%.3f s | bkey=%.3f s | dense_wmma=%.3f s\n"
                         "  prep_idx_q=%.3f s | score_wmma=%.3f s | radix=%.3f s | "
                         "sparse_wmma=%.3f s | sparse_red=%.3f s\n",
                         static_cast<unsigned long long>(calls),
                         static_cast<unsigned long long>(tiles), tot / 1000.0,
                         ms_prep_q / 1000.0, ms_kv_append / 1000.0, ms_bkey / 1000.0,
                         ms_dense / 1000.0, ms_prep_idx / 1000.0, ms_score / 1000.0,
                         ms_radix / 1000.0, ms_sparse / 1000.0, ms_reduce / 1000.0);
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
    void time(hipStream_t st, double& acc, Fn&& fn) {
        if (!enabled) {
            fn();
            return;
        }
        ensure_events();
        (void)hipEventRecord(e0, st);
        fn();
        (void)hipEventRecord(e1, st);
        (void)hipEventSynchronize(e1);
        float ms = 0.0f;
        (void)hipEventElapsedTime(&ms, e0, e1);
        acc += double(ms);
    }
};

// ---------------------------------------------------------------------------
// HostTiered prefill hot-cache promotion: batch-promote cold blocks accessed by
// the dense or sparse WMMA pass ONCE over PCIe into VRAM hot_cache before the
// attention kernel runs, turning O(T * budget) PCIe reads into 960 GB/s VRAM reads.
// ---------------------------------------------------------------------------
__global__ void k_qsa_prefill_plan_promote(QsaPoolView pv, uint32_t slot, uint32_t layer,
                                           uint32_t rng_lo, uint32_t rng_hi,
                                           const int32_t* __restrict__ sel_blocks,
                                           uint32_t T_sparse, uint32_t budget) {
    if (!pv.host_tiered || pv.hot_blocks == 0u || pv.promote_capacity == 0u) return;
    constexpr uint32_t kMaxHot = 8192u;
    constexpr uint32_t kKeepWords = kMaxHot >> 5u; // 256 uint32s = 1 KiB
    __shared__ uint32_t s_n;
    __shared__ uint32_t s_keep[kKeepWords];
    __shared__ uint8_t  s_tier[kMaxHot];
    __shared__ uint16_t s_victims[kMaxHot];
    __shared__ uint16_t s_scan0[256u];
    __shared__ uint16_t s_scan1[256u];
    __shared__ uint16_t s_scan2[256u];

    const bool shared = pv.host_shared_pool;
    const uint32_t max_blocks = pv.bkey_max_blocks;
    const uint32_t hot = min(pv.hot_blocks, kMaxHot);
    const uint32_t cap = min(pv.promote_capacity, hot);
    const uint32_t base = shared ? pv.span_start[slot] : 0u;
    const uint64_t ls = shared ? uint64_t(layer) : ht_ls(pv, slot, layer);
    const uint32_t miss_slot = shared ? 0u : slot;
    int32_t* dir = pv.hot_dir + ls * max_blocks;
    int32_t* owner = pv.hot_owner + ls * pv.hot_blocks;
    uint32_t* clock_p = pv.hot_clock + ls;
    int32_t* count_p = pv.promote_count + miss_slot;
    int32_t* miss = pv.promote_miss + size_t(miss_slot) * pv.promote_capacity * 2u;

    const uint32_t g_rng_lo = base + rng_lo;
    const uint32_t g_rng_hi = min(base + rng_hi, max_blocks);
    const uint32_t g_sink_lo = base;
    const uint32_t g_sink_hi = min(base + pv.sink_blocks, max_blocks);

    const uint32_t tid = threadIdx.x;
    if (tid == 0u) s_n = 0u;
    for (uint32_t i = tid; i < kKeepWords; i += blockDim.x) s_keep[i] = 0u;
    __syncthreads();

    // Stage 1a: Current chunk range [rng_lo, rng_hi) — protect already-hot blocks
    // in s_keep and claim cold blocks into miss[] with dir[gb] = -3.
    for (uint32_t b = rng_lo + tid; b < rng_hi; b += blockDim.x) {
        const uint32_t gb = base + b;
        if (gb >= max_blocks) continue;
        const int32_t d = dir[gb];
        if (d >= 0) {
            if (uint32_t(d) < hot) {
                atomicOr(&s_keep[uint32_t(d) >> 5u], 1u << (uint32_t(d) & 31u));
            }
        } else if (d == -1 && s_n < cap) {
            const uint32_t idx = atomicAdd(&s_n, 1u);
            if (idx < cap) {
                miss[2u * idx] = int32_t(gb);
                atomicExch(&dir[gb], -3);
            }
        }
    }
    __threadfence();
    __syncthreads();

    // Stage 1b/1c: Sample across T_sparse (up to 128 evenly spaced rows) so
    // blocks referenced by >= 2 sampled queries are promoted BEFORE single-hit
    // blocks, while already-hot selected blocks are protected in s_keep.
    if (sel_blocks != nullptr && T_sparse > 0u && budget > 0u) {
        const uint32_t n_rows = min(T_sparse, 128u);
        const uint32_t total = n_rows * budget;
        const bool had_room_before_1b = (s_n < cap);
        for (uint32_t idx = tid; idx < total; idx += blockDim.x) {
            const uint32_t r = idx / budget;
            const uint32_t j = idx - r * budget;
            const uint32_t t = (n_rows == T_sparse || n_rows <= 1u)
                ? r
                : uint32_t((uint64_t(r) * uint64_t(T_sparse - 1u)) / uint64_t(n_rows - 1u));
            const int32_t b = sel_blocks[size_t(t) * budget + j];
            if (b < 0) continue;
            const uint32_t gb = base + uint32_t(b);
            if (gb >= max_blocks) continue;
            const int32_t d = dir[gb];
            if (d >= 0) {
                if (uint32_t(d) < hot) {
                    atomicOr(&s_keep[uint32_t(d) >> 5u], 1u << (uint32_t(d) & 31u));
                }
            } else if (had_room_before_1b && (d == -1 || d == -2)) {
                int32_t cur = d;
                if (cur == -1) {
                    const int32_t prev = atomicCAS(&dir[gb], -1, -2);
                    if (prev != -2) continue;
                    cur = -2;
                }
                if (cur == -2 && s_n < cap) {
                    if (atomicCAS(&dir[gb], -2, -4) == -2) {
                        const uint32_t m_idx = atomicAdd(&s_n, 1u);
                        if (m_idx < cap) {
                            miss[2u * m_idx] = int32_t(gb);
                            atomicExch(&dir[gb], -3);
                        }
                        // else stays -4 and is restored to -1 in Stage 1c
                    }
                }
            }
        }
        __threadfence();
        __syncthreads();

        if (had_room_before_1b) {
            // Stage 1c: If capacity remains, promote single-hit (-2) blocks up
            // to cap; otherwise restore all -2/-4 markers back to -1.
            const bool can_fill = (s_n < cap);
            for (uint32_t idx = tid; idx < total; idx += blockDim.x) {
                const uint32_t r = idx / budget;
                const uint32_t j = idx - r * budget;
                const uint32_t t = (n_rows == T_sparse || n_rows <= 1u)
                    ? r
                    : uint32_t((uint64_t(r) * uint64_t(T_sparse - 1u)) / uint64_t(n_rows - 1u));
                const int32_t b = sel_blocks[size_t(t) * budget + j];
                if (b < 0) continue;
                const uint32_t gb = base + uint32_t(b);
                if (gb >= max_blocks) continue;
                const int32_t d = dir[gb];
                if (!can_fill) {
                    if (d == -4) {
                        atomicCAS(&dir[gb], -4, -1);
                    } else if (d == -2) {
                        atomicCAS(&dir[gb], -2, -1);
                    }
                } else if (d == -2) {
                    if (s_n < cap) {
                        if (atomicCAS(&dir[gb], -2, -5) == -2) {
                            const uint32_t m_idx = atomicAdd(&s_n, 1u);
                            if (m_idx < cap) {
                                miss[2u * m_idx] = int32_t(gb);
                                atomicExch(&dir[gb], -3);
                            } else {
                                atomicExch(&dir[gb], -1);
                            }
                        }
                    } else {
                        atomicCAS(&dir[gb], -2, -1);
                    }
                }
            }
            __threadfence();
            __syncthreads();
        }
    }

    const uint32_t n_miss = min(s_n, cap);
    if (n_miss == 0u) {
        if (tid == 0u) *count_p = 0;
        return;
    }

    // Stage 2: Parallel workgroup victim classification, prefix-sum compaction,
    // eviction, and assignment in clock order (replaces O(n_miss * hot) serial scan).
    uint32_t clock = *clock_p;
    if (clock >= hot) clock %= hot;

    const uint32_t chunk = (hot + blockDim.x - 1u) / blockDim.x;
    const uint32_t p0 = tid * chunk;
    const uint32_t p1 = min(p0 + chunk, hot);
    uint16_t c0 = 0u, c1 = 0u, c2 = 0u;
    for (uint32_t p = p0; p < p1; ++p) {
        const uint32_t hs = (clock + p < hot) ? (clock + p) : (clock + p - hot);
        const int32_t own = owner[hs];
        uint8_t tier;
        if (own < 0) {
            tier = 0u; // free slot
        } else {
            const uint32_t uown = uint32_t(own);
            const int32_t odir = (uown < max_blocks) ? dir[uown] : -1;
            if (odir != int32_t(hs)) {
                tier = 0u; // orphan slot (dir invalidated or re-assigned)
            } else if (((s_keep[hs >> 5u] >> (hs & 31u)) & 1u) != 0u) {
                tier = 3u; // protected: already hot and needed by this chunk
            } else if ((uown >= g_sink_lo && uown < g_sink_hi) ||
                       (uown >= g_rng_lo && uown < g_rng_hi)) {
                tier = 2u; // sink or current-chunk slot not in s_keep
            } else {
                tier = 1u; // normal evictable victim
            }
        }
        s_tier[p] = tier;
        if (tier == 0u) {
            ++c0;
        } else if (tier == 1u) {
            ++c1;
        } else if (tier == 2u) {
            ++c2;
        }
    }
    s_scan0[tid] = c0;
    s_scan1[tid] = c1;
    s_scan2[tid] = c2;
    __syncthreads();

    for (uint32_t off = 1u; off < blockDim.x; off <<= 1u) {
        const uint16_t v0 = (tid >= off) ? s_scan0[tid - off] : 0u;
        const uint16_t v1 = (tid >= off) ? s_scan1[tid - off] : 0u;
        const uint16_t v2 = (tid >= off) ? s_scan2[tid - off] : 0u;
        __syncthreads();
        if (tid >= off) {
            s_scan0[tid] = uint16_t(s_scan0[tid] + v0);
            s_scan1[tid] = uint16_t(s_scan1[tid] + v1);
            s_scan2[tid] = uint16_t(s_scan2[tid] + v2);
        }
        __syncthreads();
    }

    const uint32_t tot0 = uint32_t(s_scan0[blockDim.x - 1u]);
    const uint32_t tot1 = uint32_t(s_scan1[blockDim.x - 1u]);
    const uint32_t tot2 = uint32_t(s_scan2[blockDim.x - 1u]);
    const uint32_t n_victims = tot0 + tot1 + tot2;
    const uint32_t n_assign = min(n_miss, n_victims);

    uint32_t off0 = (tid > 0u) ? uint32_t(s_scan0[tid - 1u]) : 0u;
    uint32_t off1 = tot0 + ((tid > 0u) ? uint32_t(s_scan1[tid - 1u]) : 0u);
    uint32_t off2 = tot0 + tot1 + ((tid > 0u) ? uint32_t(s_scan2[tid - 1u]) : 0u);
    for (uint32_t p = p0; p < p1; ++p) {
        const uint8_t tier = s_tier[p];
        if (tier < 3u) {
            const uint32_t hs = (clock + p < hot) ? (clock + p) : (clock + p - hot);
            uint32_t dst;
            if (tier == 0u) {
                dst = off0++;
            } else if (tier == 1u) {
                dst = off1++;
            } else {
                dst = off2++;
            }
            s_victims[dst] = uint16_t(hs);
        }
    }
    __syncthreads();

    // Evict previous live owners of the chosen victim slots, and release any
    // excess misses that could not get a non-keep victim back to cold (-1).
    for (uint32_t i = tid; i < n_assign; i += blockDim.x) {
        const uint32_t hs = uint32_t(s_victims[i]);
        const int32_t old_own = owner[hs];
        if (old_own >= 0 && uint32_t(old_own) < max_blocks &&
            dir[uint32_t(old_own)] == int32_t(hs)) {
            dir[uint32_t(old_own)] = -1;
        }
    }
    for (uint32_t i = n_assign + tid; i < n_miss; i += blockDim.x) {
        const uint32_t b = uint32_t(miss[2u * i]);
        dir[b] = -1;
    }
    __threadfence();
    __syncthreads();

    // Install the newly promoted blocks into owner[], dir[], and miss[].
    for (uint32_t i = tid; i < n_assign; i += blockDim.x) {
        const uint32_t b = uint32_t(miss[2u * i]);
        const uint32_t hs = uint32_t(s_victims[i]);
        owner[hs] = int32_t(b);
        dir[b] = int32_t(hs);
        miss[2u * i + 1u] = int32_t(hs);
    }
    if (tid == 0u) {
        if (n_assign > 0u) {
            const uint32_t last_hs = uint32_t(s_victims[n_assign - 1u]);
            *clock_p = (last_hs + 1u < hot) ? (last_hs + 1u) : 0u;
        }
        *count_p = int32_t(n_assign);
    }
}

__global__ void k_qsa_prefill_copy_promote(QsaPoolView pv, uint32_t slot, uint32_t layer) {
    if (!pv.host_tiered || pv.kv_block_bytes == 0ull) return;
    const uint32_t miss_slot = pv.host_shared_pool ? 0u : slot;
    const int32_t n = pv.promote_count[miss_slot];
    if (n <= 0) return;
    const uint32_t n_vec = uint32_t(pv.kv_block_bytes >> 4);
    const int32_t* miss = pv.promote_miss + size_t(miss_slot) * pv.promote_capacity * 2u;
    if (pv.host_shared_pool) {
        const uint64_t cold_layer_off = uint64_t(layer) * pv.bkey_max_blocks;
        const uint64_t hot_layer_off = uint64_t(layer) * pv.hot_blocks;
        for (int32_t j = int32_t(blockIdx.x); j < n; j += int32_t(gridDim.x)) {
            const uint32_t gblk = uint32_t(miss[2 * j]);
            const uint32_t hs = uint32_t(miss[2 * j + 1]);
            const uint4* __restrict__ src = reinterpret_cast<const uint4*>(
                pv.cold_kv + (cold_layer_off + gblk) * pv.kv_block_bytes);
            uint4* __restrict__ dst = reinterpret_cast<uint4*>(
                pv.hot_cache + (hot_layer_off + hs) * pv.kv_block_bytes);
            for (uint32_t i = threadIdx.x; i < n_vec; i += blockDim.x) dst[i] = src[i];
        }
        return;
    }
    for (int32_t j = int32_t(blockIdx.x); j < n; j += int32_t(gridDim.x)) {
        const uint32_t b = uint32_t(miss[2 * j]);
        const uint32_t hs = uint32_t(miss[2 * j + 1]);
        const uint4* __restrict__ src =
            reinterpret_cast<const uint4*>(ht_cold_block(pv, slot, layer, b));
        uint4* __restrict__ dst =
            reinterpret_cast<uint4*>(ht_hot_block(pv, slot, layer, hs));
        for (uint32_t i = threadIdx.x; i < n_vec; i += blockDim.x) dst[i] = src[i];
    }
}

void launch_prefill_promote(hipStream_t st, const QsaPoolView& pv, uint32_t slot, uint32_t layer,
                            uint32_t rng_lo, uint32_t rng_hi, const int32_t* sel_blocks,
                            uint32_t T_sparse, uint32_t budget, bool copy_cold = true) {
    if (!pv.host_tiered) return;
    EMBER_QSAP_LAUNCH(k_qsa_prefill_plan_promote, dim3(1u), dim3(256u), 0, st, pv, slot, layer,
                      rng_lo, rng_hi, sel_blocks, T_sparse, budget);
    if (copy_cold) {
        EMBER_QSAP_LAUNCH(k_qsa_prefill_copy_promote, dim3(64u), dim3(256u), 0, st, pv, slot,
                          layer);
    }
}

} // namespace

size_t qsa_prefill_workspace_bytes(const QsaConfig& cfg, uint32_t max_T, uint64_t max_ctx_tokens) {
    validate_cfg(cfg);
    if (max_T == 0) return 0;
    return make_layout(cfg, max_T, max_ctx_tokens).total;
}

void qsa_prefill(rt::Device& d, rt::StreamHandle s, const QsaConfig& cfg, const QsaPoolView& pool,
                 uint32_t slot, uint64_t pos_start, uint32_t T, const QsaNormWeights& weights,
                 const float* qg, const float* k, const float* v, const float* idx, float* out,
                 void* workspace, size_t workspace_bytes, const QsaDebugOut* dbg,
                 const QsaPrefillRope* mrope) {
    validate_cfg(cfg);
    if (T == 0) return;
    if (slot >= pool.n_slots) throw std::runtime_error("qsa_prefill: bad slot id");
    if (!weights.q_norm || !weights.k_norm || !weights.idx_q_norm || !weights.idx_k_norm) {
        throw std::runtime_error("qsa_prefill: null norm weights");
    }

    const int32_t* pos_thw_dev = mrope ? mrope->pos_thw_dev : nullptr;
    const int64_t  rope_delta = mrope ? mrope->rope_delta : 0;
    const uint32_t has_open_blk_pos = (mrope && mrope->has_open_blk_pos) ? 1u : 0u;
    const int32_t  open_blk_t = has_open_blk_pos ? mrope->open_blk_pos[0] : 0;
    const int32_t  open_blk_h = has_open_blk_pos ? mrope->open_blk_pos[1] : 0;
    const int32_t  open_blk_w = has_open_blk_pos ? mrope->open_blk_pos[2] : 0;

    const uint64_t pos_end = pos_start + T;
    const QsaPrefillLayout L = make_layout(cfg, T, pos_end);
    if (workspace == nullptr || workspace_bytes < L.total) {
        throw std::runtime_error("qsa_prefill: workspace too small (need " +
                                 std::to_string(L.total) + " bytes)");
    }

    auto* ws = static_cast<uint8_t*>(workspace);
    auto* q_normed = reinterpret_cast<uint16_t*>(ws + L.q_normed_off);
    auto* q_idx_tile = reinterpret_cast<uint16_t*>(ws + L.q_idx_off);
    auto* q_i8_tile = ws + L.q_i8_off;
    auto* q_scale_tile = reinterpret_cast<float*>(ws + L.q_scale_off);
    auto* all_sel_blocks = reinterpret_cast<int32_t*>(ws + L.sel_blk_off);
    auto* tile_scores = reinterpret_cast<float*>(ws + L.tile_scores_off);
    auto* tile_nc = reinterpret_cast<uint32_t*>(ws + L.tile_nc_off);
    auto* partial_out = reinterpret_cast<float*>(ws + L.partial_off);

    auto st = static_cast<hipStream_t>(s);
    static QsaPfSubProf sub;
    if (sub.enabled) sub.calls++;

    // 1. Q RMSNorm + partial RoPE -> BF16 (1 WG per token, shared fp64 RoPE across nh heads)
    sub.time(st, sub.ms_prep_q, [&]() {
        EMBER_QSAP_LAUNCH(k_qsa_prefill_prep_q, dim3(T), dim3(kBlock), 0, st, qg, weights.q_norm,
                          q_normed, pos_start, T, cfg.nh, cfg.head_dim, cfg.rope_dims,
                          cfg.rope_theta, cfg.rms_eps, pos_thw_dev, rope_delta, cfg.mrope_sec[1],
                          cfg.mrope_sec[2]);
    });

    // 1b. HostTiered zero-copy write-through reservation: reserve hot slots for
    //     the chunk's blocks BEFORE kv_append so kv_append writes cold_kv and
    //     hot_cache in a single pass (eliminating the cold->hot PCIe round-trip
    //     for newly written blocks). If pos_start lands mid-block, promote+copy
    //     that single partial leading block first (if cold) so its earlier
    //     tokens remain intact in hot_cache, then keep it protected in s_keep
    //     while reserving all strictly-new blocks without copying.
    if (pool.host_tiered) {
        const uint32_t append_blk_lo = uint32_t(pos_start / cfg.block_size);
        const uint32_t append_blk_hi =
            uint32_t((pos_start + uint64_t(T) - 1ull) / cfg.block_size) + 1u;
        const bool partial_first_blk = (pos_start % cfg.block_size) != 0ull;
        if (partial_first_blk) {
            launch_prefill_promote(st, pool, slot, cfg.qsa_layer_idx, append_blk_lo,
                                   append_blk_lo + 1u, nullptr, 0u, 0u, /*copy_cold=*/true);
        }
        const uint32_t first_full_new_blk = append_blk_lo + (partial_first_blk ? 1u : 0u);
        if (first_full_new_blk < append_blk_hi) {
            launch_prefill_promote(st, pool, slot, cfg.qsa_layer_idx, append_blk_lo, append_blk_hi,
                                   nullptr, 0u, 0u, /*copy_cold=*/false);
        }
    }

    // 2. K RMSNorm + partial RoPE + paged KV append (BF16 / Q8 / NVFP4)
    sub.time(st, sub.ms_kv_append, [&]() {
        switch (cfg.kv_type) {
            case KvType::BF16:
                launch_kv_append<KvType::BF16>(st, k, v, weights.k_norm, pool, slot, pos_start, T,
                                               cfg, pos_thw_dev, rope_delta);
                break;
            case KvType::Q8:
                launch_kv_append<KvType::Q8>(st, k, v, weights.k_norm, pool, slot, pos_start, T,
                                             cfg, pos_thw_dev, rope_delta);
                break;
            case KvType::NVFP4:
                launch_kv_append<KvType::NVFP4>(st, k, v, weights.k_norm, pool, slot, pos_start, T,
                                                cfg, pos_thw_dev, rope_delta);
                break;
        }
    });

    // 3. Finalise completed indexer blocks, then update open_keys (stream-ordered, no race).
    const uint64_t b_first = pos_start / cfg.block_size;
    const uint64_t b_end = pos_end / cfg.block_size;
    sub.time(st, sub.ms_bkey, [&]() {
        if (b_end > b_first) {
            const uint32_t n_blocks = uint32_t(b_end - b_first);
            EMBER_QSAP_LAUNCH(k_qsa_prefill_finalize_blocks, dim3(n_blocks), dim3(128u), 0, st, idx,
                              weights.idx_k_norm, pool, slot, pos_start, b_first, n_blocks,
                              cfg.idx_heads, cfg.idx_dim, cfg.block_size, cfg.rope_dims,
                              cfg.rope_theta, cfg.rms_eps, cfg.qsa_layer_idx, pos_thw_dev,
                              rope_delta, cfg.mrope_sec[1], cfg.mrope_sec[2], has_open_blk_pos,
                              open_blk_t, open_blk_h, open_blk_w);
        }
        EMBER_QSAP_LAUNCH(k_qsa_prefill_update_open_keys, dim3(1u), dim3(128u), 0, st, idx, pool,
                          slot, pos_start, T, cfg.idx_heads, cfg.idx_dim, cfg.block_size,
                          cfg.qsa_layer_idx);
    });

    // Partition [0, T) into dense prefix [0, T_dense) and sparse suffix [T_dense, T).
    // Dense iff (pos + 1) / block_size <= block_budget  <=>  pos <= (budget + 1)*block_size - 2.
    const uint64_t max_dense_pos = uint64_t(cfg.block_budget + 1u) * cfg.block_size - 2ull;
    uint32_t T_dense = 0;
    if (pos_start <= max_dense_pos) {
        const uint64_t avail = max_dense_pos - pos_start + 1ull;
        T_dense = uint32_t(std::min<uint64_t>(T, avail));
    }
    const uint32_t T_sparse = T - T_dense;

    // 4. Dense prefix: BF16-WMMA causal Flash-Attention.
    if (T_dense > 0) {
        if (pool.host_tiered) {
            const uint32_t dense_blk_hi =
                uint32_t((pos_start + uint64_t(T_dense) - 1ull) / cfg.block_size) + 1u;
            launch_prefill_promote(st, pool, slot, cfg.qsa_layer_idx, 0u, dense_blk_hi, nullptr,
                                   0u, 0u);
        }
        sub.time(st, sub.ms_dense, [&]() {
            switch (cfg.kv_type) {
                case KvType::BF16:
                    launch_dense_wmma<KvType::BF16>(st, q_normed, qg, pool, slot, pos_start,
                                                    T_dense, cfg, out);
                    break;
                case KvType::Q8:
                    launch_dense_wmma<KvType::Q8>(st, q_normed, qg, pool, slot, pos_start, T_dense,
                                                  cfg, out);
                    break;
                case KvType::NVFP4:
                    launch_dense_wmma<KvType::NVFP4>(st, q_normed, qg, pool, slot, pos_start,
                                                     T_dense, cfg, out);
                    break;
            }
        });
        if (dbg && dbg->selected_blocks) {
            EMBER_QSAP_LAUNCH(k_qsa_fill_dense_sel, dim3(T_dense), dim3(kBlock), 0, st,
                              dbg->selected_blocks, pos_start, T_dense, cfg.block_size,
                              cfg.block_budget);
        }
    }

    // 5. Sparse suffix (and optional debug score capture):
    //    Stage A: query-tiled score GEMM + radix top-K -> all_sel_blocks[T_sparse][block_budget]
    //    Stage B: ONE full-chunk GQA-shared BF16-WMMA sparse Flash-Attention launch.
    const bool score_all_dbg = (dbg && dbg->scores && dbg->force_score_always);
    const uint32_t score_t_start = score_all_dbg ? 0u : T_dense;
    const uint32_t score_t_count = T - score_t_start;

    if (score_t_count > 0) {
        const bool use_wmma_score = (cfg.idx_heads == 4u && cfg.idx_dim == 128u);
        const uint32_t q_tile = std::max(1u, L.q_tile);
        for (uint32_t off = 0; off < score_t_count; off += q_tile) {
            const uint32_t q_len = std::min(q_tile, score_t_count - off);
            const uint32_t t_tile_start = score_t_start + off;
            const uint32_t max_nc =
                uint32_t((pos_start + t_tile_start + q_len) / cfg.block_size);
            if (max_nc == 0) continue;
            if (sub.enabled) sub.tiles++;

            // Prep q_idx bf16 for this query tile.
            sub.time(st, sub.ms_prep_idx, [&]() {
                EMBER_QSAP_LAUNCH(k_qsa_prefill_prep_idx_q, dim3(q_len), dim3(128u), 0, st, idx,
                                  weights.idx_q_norm, q_idx_tile, pos_start, t_tile_start, q_len,
                                  cfg.idx_heads, cfg.idx_dim, cfg.rope_dims, cfg.rope_theta,
                                  cfg.rms_eps, pos_thw_dev, rope_delta, cfg.mrope_sec[1],
                                  cfg.mrope_sec[2]);
            });

            // Compute block scores for this tile (16-byte aligned row stride for radix vec4).
            const uint32_t score_stride = (max_nc + 3u) & ~3u;
            sub.time(st, sub.ms_score, [&]() {
                if (use_wmma_score && pool.kv_layout.bkey_int8) {
                    // int8 records: quantise the query tile like the decode path, then
                    // exact-int32 WMMA (bit-identical scores to decode's sdot4 kernel).
                    EMBER_QSAP_LAUNCH(k_qsa_prefill_quant_idx_q_i8, dim3(q_len), dim3(32u), 0, st,
                                      q_idx_tile, q_len, cfg.idx_dim, q_i8_tile, q_scale_tile);
                    const uint32_t bx = (max_nc + 63u) / 64u;
                    const uint32_t by = (q_len + 31u) / 32u;
                    EMBER_QSAP_LAUNCH(k_qsa_prefill_score_wmma_i8, dim3(bx, by), dim3(kBlock), 0,
                                      st, q_i8_tile, q_scale_tile, pool, slot, pos_start,
                                      t_tile_start, q_len, max_nc, score_stride,
                                      cfg.qsa_layer_idx, tile_scores);
                } else if (use_wmma_score) {
                    const uint32_t bx = (max_nc + 63u) / 64u;
                    const uint32_t by = (q_len + 31u) / 32u;
                    EMBER_QSAP_LAUNCH(k_qsa_prefill_score_wmma, dim3(bx, by), dim3(kBlock), 0, st,
                                      q_idx_tile, pool, slot, pos_start, t_tile_start, q_len,
                                      max_nc, score_stride, cfg.qsa_layer_idx, tile_scores);
                } else {
                    const uint32_t bx = (max_nc + 7u) / 8u;
                    EMBER_QSAP_LAUNCH(k_qsa_prefill_score_generic, dim3(bx, q_len), dim3(kBlock), 0,
                                      st, q_idx_tile, pool, slot, pos_start, t_tile_start, q_len,
                                      max_nc, score_stride, cfg.idx_heads, cfg.idx_dim,
                                      cfg.block_size, cfg.qsa_layer_idx, tile_scores);
                }
            });

            // Copy debug scores if requested.
            if (dbg && dbg->scores && dbg->score_stride >= max_nc) {
                for (uint32_t ql = 0; ql < q_len; ++ql) {
                    const uint32_t qt = t_tile_start + ql;
                    const uint32_t nc = uint32_t((pos_start + qt + 1ull) / cfg.block_size);
                    if (nc > 0) {
                        EMBER_QSAP_CHECK(hipMemcpyAsync(
                            dbg->scores + size_t(qt) * dbg->score_stride,
                            tile_scores + size_t(ql) * score_stride, nc * sizeof(float),
                            hipMemcpyDeviceToDevice, st));
                    }
                }
            }

            // Radix top-K select for the sparse tokens within this tile -> all_sel_blocks.
            const uint32_t sp_lo = (t_tile_start < T_dense) ? (T_dense - t_tile_start) : 0u;
            if (sp_lo < q_len) {
                const uint32_t sp_len = q_len - sp_lo;
                const uint32_t sp_t0 = t_tile_start + sp_lo;
                int32_t* sp_sel_dst =
                    all_sel_blocks + size_t(sp_t0 - T_dense) * cfg.block_budget;
                sub.time(st, sub.ms_radix, [&]() {
                    const uint32_t nc_blocks = (sp_len + 63u) / 64u;
                    EMBER_QSAP_LAUNCH(k_qsa_fill_nc, dim3(nc_blocks), dim3(64u), 0, st, tile_nc,
                                      pos_start, sp_t0, sp_len, cfg.block_size);
                    qsa_indexer_radix_select(d, s, tile_scores + size_t(sp_lo) * score_stride,
                                             sp_len, score_stride, tile_nc, cfg.block_budget,
                                             sp_sel_dst);
                });
            }
        }
    }

    // Stage B: Single full-chunk sparse Flash-Attention launch over all T_sparse tokens.
    if (T_sparse > 0) {
        if (pool.host_tiered) {
            const uint32_t chunk_blk_lo = uint32_t((pos_start + uint64_t(T_dense)) / cfg.block_size);
            const uint32_t chunk_blk_hi =
                uint32_t((pos_start + uint64_t(T) - 1ull) / cfg.block_size) + 1u;
            launch_prefill_promote(st, pool, slot, cfg.qsa_layer_idx, chunk_blk_lo, chunk_blk_hi,
                                   all_sel_blocks, T_sparse, cfg.block_budget);
        }
        if (dbg && dbg->selected_blocks) {
            EMBER_QSAP_CHECK(hipMemcpyAsync(
                dbg->selected_blocks + size_t(T_dense) * cfg.block_budget, all_sel_blocks,
                size_t(T_sparse) * cfg.block_budget * sizeof(int32_t), hipMemcpyDeviceToDevice,
                st));
        }

        const uint32_t n_splits = (T_sparse < kSparseSplitThresh) ? kMaxSparseSplits : 1u;
        sub.time(st, sub.ms_sparse, [&]() {
            switch (cfg.kv_type) {
                case KvType::BF16:
                    launch_sparse_wmma<KvType::BF16>(st, q_normed, qg, pool, all_sel_blocks,
                                                     partial_out, out, slot, pos_start, T_dense,
                                                     T_sparse, cfg, n_splits);
                    break;
                case KvType::Q8:
                    launch_sparse_wmma<KvType::Q8>(st, q_normed, qg, pool, all_sel_blocks,
                                                   partial_out, out, slot, pos_start, T_dense,
                                                   T_sparse, cfg, n_splits);
                    break;
                case KvType::NVFP4:
                    launch_sparse_wmma<KvType::NVFP4>(st, q_normed, qg, pool, all_sel_blocks,
                                                      partial_out, out, slot, pos_start, T_dense,
                                                      T_sparse, cfg, n_splits);
                    break;
            }
        });
        if (n_splits > 1u) {
            sub.time(st, sub.ms_reduce, [&]() {
                EMBER_QSAP_LAUNCH(k_qsa_prefill_sparse_reduce, dim3(T_sparse, cfg.nh), dim3(kBlock),
                                  0, st, partial_out, qg, out, T_dense, T_sparse, cfg.nh,
                                  cfg.head_dim, cfg.head_dim_v, n_splits);
            });
        }
    }
}

} // namespace ember::kern
