// ember — QSA (Qwen Sparse Attention: indexer + sparse attention) HIP kernels (P1b-A2).
//
// Wave32 everywhere. Deterministic fixed-order reductions and lowest-index
// tie-breaking. Supports KvType::{BF16, Q8, NVFP4}, arbitrary GQA ratios
// (12:1 Flash, 8:1 35B), multi-slot parallel execution, causal visibility
// across M tokens per slot, and MTP rollback-to-position.
#include "ember/kernels_qsa.h"
#include "ember/quant.h"

#include "hip_common.h"
#include "qsa_bkey.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace ember::kern {
namespace embdev = ::ember::dev;

#define EMBER_QSA_LAUNCH(kern, grid, block, smem, stream, ...)                        \
    do {                                                                              \
        kern<<<(grid), (block), (smem), (stream)>>>(__VA_ARGS__);                     \
        const hipError_t e_ = hipGetLastError();                                      \
        if (e_ != hipSuccess) {                                                       \
            throw std::runtime_error(std::string("HIP launch error at ") + __FILE__ + \
                                     ":" + std::to_string(__LINE__) + ": " #kern    \
                                     ": " + hipGetErrorString(e_));                 \
        }                                                                             \
    } while (0)

#define EMBER_QSA_CHECK(expr)                                                         \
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
constexpr uint32_t kMaxInlineTokens = 32;
constexpr uint32_t kMaxInlineSlots = 16;
constexpr uint32_t kMaxFlashSplits = 32;
constexpr uint32_t kHistBins = 2048; // 11-bit radix digits -> 8 KiB LDS

struct QsaSpanDev {
    uint32_t slot;
    uint64_t pos_start;
    uint32_t M;
    uint32_t tok_offset;
    uint32_t max_n_complete;
};

struct QsaBatchInline {
    QsaTokMeta tok[kMaxInlineTokens];
    QsaSpanDev span[kMaxInlineSlots];
};

struct QsaBlkJob {
    uint32_t slot;
    uint64_t pos_start;
    uint32_t tok_offset;
    uint64_t block_idx;
    int64_t  pos_t;
    int64_t  pos_h;
    int64_t  pos_w;
};

__device__ __forceinline__ int64_t mrope_select_pos(uint32_t pair_idx, int64_t pos_t, int64_t pos_h,
                                                    int64_t pos_w, uint32_t sec_h, uint32_t sec_w) {
    const uint32_t r = pair_idx % 3u;
    if (r == 1u && pair_idx < sec_h * 3u) return pos_h;
    if (r == 2u && pair_idx < sec_w * 3u) return pos_w;
    return pos_t;
}

__device__ __forceinline__ double qsa_rope_inv_freq(uint32_t pair_idx, uint32_t rope_dims,
                                                    double rope_theta) {
    if (rope_dims == 64u && rope_theta == 1e7 && pair_idx < 32u) {
        static constexpr double kInvFreq_1e7_64[32] = {
            0x1.0000000000000p+0,   // 0
            0x1.3566562253c7ep-1,   // 1
            0x1.75f034d79e965p-2,   // 2
            0x1.c3f06b4e265cep-3,   // 3
            0x1.111aedafb9a9dp-3,   // 4
            0x1.4a12ad8379eb8p-4,   // 5
            0x1.8eec7def5d56cp-5,   // 6
            0x1.e222ec75094e2p-6,   // 7
            0x1.235a71c5ee5ccp-6,   // 8
            0x1.6020a364b1284p-7,   // 9
            0x1.a99428b3d26b3p-8,   // 10
            0x1.012cfaad0da13p-8,   // 11
            0x1.36d219065ac0cp-9,   // 12
            0x1.77a7d87ee61b0p-10,  // 13
            0x1.c603c39630446p-11,  // 14
            0x1.125c04ab2d71fp-11,  // 15
            0x1.4b96be9c2da2cp-12,  // 16
            0x1.90c181b38fe22p-13,  // 17
            0x1.e459c57e28a47p-14,  // 18
            0x1.24b0fd0e890d4p-14,  // 19
            0x1.61bea2721385fp-15,  // 20
            0x1.ab88830de4ad5p-16,  // 21
            0x1.025b57369650bp-16,  // 22
            0x1.383f8796f72a9p-17,  // 23
            0x1.7961810874a9fp-18,  // 24
            0x1.c8198c91f9fccp-19,  // 25
            0x1.139e9527f964ep-19,  // 26
            0x1.4d1c97f4e952fp-20,  // 27
            0x1.9298ace36f12ep-21,  // 28
            0x1.e69338f8adcd3p-22,  // 29
            0x1.26091b11c8665p-22,  // 30
            0x1.635e883bbc816p-23,  // 31
        };
        return kInvFreq_1e7_64[pair_idx];
    }
    return pow(rope_theta, -double(2u * pair_idx) / double(rope_dims));
}

// ---------------------------------------------------------------------------
// Device conversion, wave reduction, and KV layout helpers
// ---------------------------------------------------------------------------

__device__ inline uint16_t f32_to_bf16(float x) {
    uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t((bits >> 16) | 0x0040u);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return uint16_t(bits >> 16);
}

__device__ inline uint16_t f32_to_fp16_bits(float x) {
    return __half_as_ushort(__float2half(x));
}

__device__ inline float fp16_bits_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

// UE4M3 (unsigned E4M3, bias 7, 0x7F forbidden/0) for s >= 0.
__device__ inline uint8_t f32_to_ue4m3(float s) {
    if (!(s > 0.0f)) return 0u;
    if (s >= 448.0f) return 0x7Eu;
    if (s < 0.015625f) { // < 2^-6: subnormal exp=0, value = man * 2^-9
        int man = int(rintf(s * 512.0f));
        if (man < 1) man = 1;
        if (man >= 8) return 0x08u; // smallest normal 2^-6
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

// Exact bit-for-bit match with quant.h::ue4m3_to_fp32_half.
__device__ inline float ue4m3_to_f32_half(uint8_t x) {
    const uint32_t u = x & 0x7Fu;
    if (u == 0u || u == 0x7Fu) return 0.0f;
    const uint32_t exp = (u >> 3) & 0xFu;
    const uint32_t man = u & 0x7u;
    if (exp == 0u) return float(man) * (1.0f / 1024.0f);
    const uint32_t fbits = ((exp + 119u) << 23) | (man << 20);
    return __uint_as_float(fbits);
}

__device__ inline uint32_t f32_to_e2m1_nibble(float x, float d_half) {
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

__device__ inline float k_fp4_val(uint32_t nib) {
    // Matches quant_ref.cpp::kvalues_fp4
    static constexpr int8_t lut[16] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
    };
    return float(lut[nib & 0xFu]);
}

__device__ inline float wave_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ inline float wave_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ inline float halfwave16_max(float v) {
    for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ inline uint8_t* get_page_ptr(const QsaPoolView& pv, uint32_t slot, uint32_t page_idx) {
    const int32_t g = pv.page_table[size_t(slot) * pv.max_pages_per_slot + page_idx];
    return pv.arena_base + uint64_t(g) * pv.granule_bytes;
}

__device__ inline uint64_t page_k_off(const KvLayout& l, uint32_t qsa_layer, uint32_t tok_in_page) {
    return uint64_t(qsa_layer) * l.layer_stride + uint64_t(tok_in_page) * l.k_tok_bytes;
}

__device__ inline uint64_t page_v_off(const KvLayout& l, uint32_t qsa_layer, uint32_t tok_in_page) {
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
// HostTiered (KvStorageMode::HostTiered) addressing
//
//   bkey      VRAM, block-key records (bf16 or int8+scale, kv_layout.bkey_rec_bytes).
//             Legacy: [slot][layer][max_blocks]. Shared one-pool (host_shared_pool):
//             [layer][max_blocks], pool block = span_start[slot] + local block.
//   cold_kv   pinned non-coherent mapped host RAM, blocks of (K[4] V[4]) —
//             block bytes = 4 * (k_tok + v_tok). Legacy: [slot][layer][max_blocks].
//             Shared one-pool: [layer][max_blocks], pool block as above.
//   hot_cache VRAM. Legacy: [slot][layer][hot_blocks] blocks.
//             Shared one-pool: [layer][hot_blocks] blocks (shared across slots).
//   hot_dir   int32. Legacy: [slot][layer][max_blocks] (local block ids).
//             Shared one-pool: [layer][max_blocks] (global block ids).
//
// The cold store is authoritative: a kernel may always read it, so a missing
// hot entry costs bandwidth, never correctness (bit-exact either way).
// ---------------------------------------------------------------------------

__device__ inline uint64_t ht_ls(const QsaPoolView& pv, uint32_t slot, uint32_t layer) {
    return uint64_t(slot) * pv.kv_layout.qsa_layers + layer;
}

// Pool-global block for a stream-local block. Shared one-pool host layout:
// span_start[slot] + local_blk. Legacy: local_blk (slot folded into ht_ls).
__device__ inline uint64_t ht_gblk(const QsaPoolView& pv, uint32_t slot, uint64_t local_blk) {
    return pv.host_shared_pool ? uint64_t(pv.span_start[slot]) + local_blk : local_blk;
}

__device__ inline uint8_t* ht_bkey_ptr(const QsaPoolView& pv, uint32_t slot, uint32_t layer,
                                       uint64_t blk) {
    if (pv.host_shared_pool) {
        return pv.bkey_base +
               (uint64_t(layer) * pv.bkey_max_blocks + ht_gblk(pv, slot, blk)) * pv.bkey_stride;
    }
    return pv.bkey_base + (ht_ls(pv, slot, layer) * pv.bkey_max_blocks + blk) * pv.bkey_stride;
}

__device__ inline int32_t ht_hot_lookup(const QsaPoolView& pv, uint32_t slot, uint32_t layer,
                                        uint32_t blk) {
    if (pv.host_shared_pool) {
        const uint64_t gblk = ht_gblk(pv, slot, blk);
        if (gblk >= pv.bkey_max_blocks) return -1;
        return pv.hot_dir[uint64_t(layer) * pv.bkey_max_blocks + gblk];
    }
    if (blk >= pv.bkey_max_blocks) return -1;
    return pv.hot_dir[ht_ls(pv, slot, layer) * pv.bkey_max_blocks + blk];
}

__device__ inline uint8_t* ht_hot_block(const QsaPoolView& pv, uint32_t slot, uint32_t layer,
                                        uint32_t hot_slot) {
    if (pv.host_shared_pool) {
        return pv.hot_cache +
               (uint64_t(layer) * pv.hot_blocks + hot_slot) * pv.kv_block_bytes;
    }
    return pv.hot_cache +
           (ht_ls(pv, slot, layer) * pv.hot_blocks + hot_slot) * pv.kv_block_bytes;
}

__device__ inline uint8_t* ht_cold_block(const QsaPoolView& pv, uint32_t slot, uint32_t layer,
                                         uint32_t blk) {
    if (pv.host_shared_pool) {
        return pv.cold_kv + (uint64_t(layer) * pv.bkey_max_blocks + ht_gblk(pv, slot, blk)) *
                                pv.kv_block_bytes;
    }
    return pv.cold_kv +
           (ht_ls(pv, slot, layer) * pv.bkey_max_blocks + blk) * pv.kv_block_bytes;
}

// K/V base of the 4-token group that holds block `blk` (both pointers advance
// by k_tok_bytes / v_tok_bytes per token inside the group).
//   VramOnly : the block lives in a pool page of this layer.
//   HostTiered: the hot copy when resident (use_hot), else the cold block.
__device__ inline void kv_group_bases(const QsaPoolView& pv, uint32_t slot, uint32_t layer,
                                      uint32_t blk, bool use_hot, const uint8_t** k_out,
                                      const uint8_t** v_out) {
    if (pv.host_tiered) {
        uint8_t* base = nullptr;
        if (use_hot) {
            const int32_t hs = ht_hot_lookup(pv, slot, layer, blk);
            if (hs >= 0) base = ht_hot_block(pv, slot, layer, uint32_t(hs));
        }
        if (base == nullptr) base = ht_cold_block(pv, slot, layer, blk);
        *k_out = base;
        *v_out = base + 4u * pv.kv_layout.k_tok_bytes;
        return;
    }
    const uint32_t bpp = pv.kv_layout.blocks_per_page;
    const uint32_t page_idx = blk / bpp;
    const uint32_t tok_in_page = (blk % bpp) * 4u;
    const uint8_t* page = get_page_ptr(pv, slot, page_idx);
    *k_out = page + page_k_off(pv.kv_layout, layer, tok_in_page);
    *v_out = page + page_v_off(pv.kv_layout, layer, tok_in_page);
}

// Per-token K/V base (generic fallback kernels).
__device__ inline void kv_tok_bases(const QsaPoolView& pv, uint32_t slot, uint32_t layer,
                                    uint64_t tok, bool use_hot, const uint8_t** k_out,
                                    const uint8_t** v_out) {
    const uint8_t* kb = nullptr;
    const uint8_t* vb = nullptr;
    kv_group_bases(pv, slot, layer, uint32_t(tok >> 2), use_hot, &kb, &vb);
    const uint32_t u = uint32_t(tok & 3ull);
    *k_out = kb + uint64_t(u) * pv.kv_layout.k_tok_bytes;
    *v_out = vb + uint64_t(u) * pv.kv_layout.v_tok_bytes;
}

// Quantised K/V store into one destination (page, cold block or hot block).
// Extracted so the HostTiered write-through can hit every destination with
// exactly the same bytes (quantisation runs per destination but is a pure
// function of (k_val, v_val, tid), so the copies are bit-identical).
template <KvType KV>
__device__ __forceinline__ void kv_store_quant(uint8_t* k_dst_base, uint8_t* v_dst_base,
                                               uint32_t kvh, float k_val, float v_val,
                                               uint32_t head_dim, uint32_t head_dim_v,
                                               uint32_t tid) {
    if constexpr (KV == KvType::BF16) {
        if (tid < head_dim) {
            reinterpret_cast<uint16_t*>(k_dst_base)[size_t(kvh) * head_dim + tid] =
                f32_to_bf16(k_val);
        }
        if (tid < head_dim_v) {
            reinterpret_cast<uint16_t*>(v_dst_base)[size_t(kvh) * head_dim_v + tid] =
                f32_to_bf16(v_val);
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
            if (lane == 0) kb[wave].d = f32_to_fp16_bits(d);
            kb[wave].qs[lane] = int8_t(q);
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
            if (lane == 0) vb[wave].d = f32_to_fp16_bits(d);
            vb[wave].qs[lane] = int8_t(q);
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
            if (e == 0u) kb[sb].d[sub] = code;
            if (e < 8u) kb[sb].qs[sub * 8u + e] = uint8_t(nib | (partner << 4));
        }
        if (tid < head_dim_v) {
            block_nvfp4* vb =
                reinterpret_cast<block_nvfp4*>(v_dst_base) + kvh * (head_dim_v / QK_NVFP4);
            const float amax = halfwave16_max(fabsf(v_val));
            const uint8_t code = f32_to_ue4m3(amax / 6.0f);
            const float d_half = ue4m3_to_f32_half(code);
            const uint32_t nib = f32_to_e2m1_nibble(v_val, d_half);
            const uint32_t partner = __shfl_xor(nib, 8, 32);
            if (e == 0u) vb[sb].d[sub] = code;
            if (e < 8u) vb[sb].qs[sub * 8u + e] = uint8_t(nib | (partner << 4));
        }
    }
}

// Write-through append of one token into whichever K/V store the pool uses.
//   VramOnly  : the arena page of the token's position.
//   HostTiered: the cold block ALWAYS, plus the hot block when resident
//               (eviction is then an instant drop: no write-back exists).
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
        kv_store_quant<KV>(cb + u * k_tok, cb + 4u * k_tok + u * v_tok, kvh, k_val, v_val,
                           head_dim, head_dim_v, tid);
        const int32_t hs = ht_hot_lookup(pv, slot, layer, blk);
        if (hs >= 0) {
            uint8_t* hb = ht_hot_block(pv, slot, layer, uint32_t(hs));
            kv_store_quant<KV>(hb + u * k_tok, hb + 4u * k_tok + u * v_tok, kvh, k_val, v_val,
                               head_dim, head_dim_v, tid);
        }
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

__device__ inline uint16_t* get_open_key_ptr(const QsaPoolView& pv, uint32_t slot,
                                             uint32_t qsa_layer, uint32_t j, uint32_t block_size,
                                             uint32_t idx_dim) {
    uint8_t* base = pv.slot_states_base + uint64_t(slot) * pv.slot_stride_bytes + pv.open_keys_off;
    const size_t elem_off = (size_t(qsa_layer) * (block_size - 1) + j) * idx_dim;
    return reinterpret_cast<uint16_t*>(base) + elem_off;
}

__device__ inline uint16_t* get_mtp_open_key_ptr(const QsaPoolView& pv, uint32_t slot,
                                                 uint32_t qsa_layer, uint32_t j,
                                                 uint32_t block_size, uint32_t idx_dim) {
    uint8_t* base =
        pv.slot_states_base + uint64_t(slot) * pv.slot_stride_bytes + pv.mtp_open_keys_off;
    const size_t elem_off = (size_t(qsa_layer) * (block_size - 1) + j) * idx_dim;
    return reinterpret_cast<uint16_t*>(base) + elem_off;
}

__device__ inline const QsaTokMeta& get_tok_meta(const QsaBatchInline& inl,
                                                 const QsaTokMeta* dev_ptr, uint32_t m) {
    return dev_ptr ? dev_ptr[m] : inl.tok[m];
}

__device__ inline const QsaSpanDev& get_span_meta(const QsaBatchInline& inl,
                                                  const QsaSpanDev* dev_ptr, uint32_t s) {
    return dev_ptr ? dev_ptr[s] : inl.span[s];
}

// Non-negative fp32 score -> monotonically ordered uint32 key (normalises -0.0f -> +0.0f).
__device__ inline uint32_t nonneg_f32_key(float v) {
    return (v == 0.0f) ? 0u : __float_as_uint(v);
}

__device__ inline void divmod_u32(uint32_t val, uint32_t d, uint32_t& q, uint32_t& r) {
    if ((d & (d - 1u)) == 0u) {
        const uint32_t shift = uint32_t(__ffs(int(d)) - 1);
        q = val >> shift;
        r = val & (d - 1u);
    } else {
        q = val / d;
        r = val % d;
    }
}

__device__ inline void divmod_u64(uint64_t val, uint32_t d, uint32_t& q, uint32_t& r) {
    if ((d & (d - 1u)) == 0u) {
        const uint32_t shift = uint32_t(__ffs(int(d)) - 1);
        q = uint32_t(val >> shift);
        r = uint32_t(val) & (d - 1u);
    } else {
        q = uint32_t(val / d);
        r = uint32_t(val % d);
    }
}

// ---------------------------------------------------------------------------
// Kernel 1-4 Fused (graph decode): Q norm+RoPE, K norm+RoPE+KV append,
// q_idx norm+RoPE, and mutually-exclusive finalize_block / update_open_keys.
// Grid: (nh + nkv + idx_heads + 1, M), Block: 256
// ---------------------------------------------------------------------------
template <KvType KV, bool DO_BLK_KEYS = true>
__global__ void __launch_bounds__(kBlock) k_qsa_prep_fused(
    const float* __restrict__ qg, const float* __restrict__ k_in,
    const float* __restrict__ v_in, const float* __restrict__ idx,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    const float* __restrict__ idx_q_norm_w, const float* __restrict__ idx_k_norm_w,
    QsaPoolView pv, const QsaTokMeta* __restrict__ tok_dev, float* __restrict__ q_out,
    uint16_t* __restrict__ q_idx_bf16, uint32_t M, uint32_t nh, uint32_t nkv,
    uint32_t head_dim, uint32_t head_dim_v, uint32_t idx_heads, uint32_t idx_dim,
    uint32_t block_size, uint32_t rope_dims, double rope_theta, float eps,
    uint32_t qsa_layer_idx, uint32_t mrope_sec_h, uint32_t mrope_sec_w) {
    __shared__ float red[kBlock];
    __shared__ float rope_buf[128]; // >= rope_dims (64)

    const uint32_t bx = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (m >= M) return;

    const uint32_t tid = threadIdx.x;
    const QsaTokMeta meta = tok_dev[m];
    const uint32_t half_r = rope_dims >> 1;
    const double inv_freq = (tid < half_r) ? qsa_rope_inv_freq(tid, rope_dims, rope_theta) : 0.0;

    if (bx < nh) {
        // 1. Q RMSNorm + partial RoPE
        const uint32_t h = bx;
        const float* src = qg + (size_t(m) * nh + h) * (2u * head_dim);
        float* dst = q_out + (size_t(m) * nh + h) * head_dim;

        float ss = 0.0f;
        float x_val = 0.0f;
        if (tid < head_dim) {
            x_val = src[tid];
            ss = x_val * x_val;
        }
        const float mean_sq = embdev::block_sum(red, ss, tid, kBlock) / float(head_dim);
        const float inv = rsqrtf(mean_sq + eps);
        float xn = 0.0f;
        if (tid < head_dim) {
            xn = x_val * inv * q_norm_w[tid];
            if (tid < rope_dims) rope_buf[tid] = xn;
        }
        __syncthreads();

        if (tid < half_r) {
            const float x1 = rope_buf[tid];
            const float x2 = rope_buf[tid + half_r];
            const double angle = double(int64_t(meta.pos) + meta.rope_delta) * inv_freq;
            double s_d, c_d;
            sincos(angle, &s_d, &c_d);
            const float c_f = float(c_d);
            const float s_f = float(s_d);
            dst[tid] = x1 * c_f - x2 * s_f;
            dst[tid + half_r] = x2 * c_f + x1 * s_f;
        } else if (tid >= rope_dims && tid < head_dim) {
            dst[tid] = xn;
        }
    } else if (bx < nh + nkv) {
        // 2. K RMSNorm + partial RoPE + KV append
        const uint32_t kvh = bx - nh;

        const float* ks = k_in + (size_t(m) * nkv + kvh) * head_dim;
        float ss = 0.0f;
        float x_val = 0.0f;
        if (tid < head_dim) {
            x_val = ks[tid];
            ss = x_val * x_val;
        }
        const float mean_sq = embdev::block_sum(red, ss, tid, kBlock) / float(head_dim);
        const float inv = rsqrtf(mean_sq + eps);
        float k_val = 0.0f;
        if (tid < head_dim) {
            k_val = x_val * inv * k_norm_w[tid];
            if (tid < rope_dims) rope_buf[tid] = k_val;
        }
        __syncthreads();

        if (tid < half_r) {
            const float x1 = rope_buf[tid];
            const float x2 = rope_buf[tid + half_r];
            const double angle = double(int64_t(meta.pos) + meta.rope_delta) * inv_freq;
            double s_d, c_d;
            sincos(angle, &s_d, &c_d);
            const float c_f = float(c_d);
            const float s_f = float(s_d);
            rope_buf[tid] = x1 * c_f - x2 * s_f;
            rope_buf[tid + half_r] = x2 * c_f + x1 * s_f;
        }
        __syncthreads();
        if (tid < rope_dims) k_val = rope_buf[tid];

        const float* vs = v_in + (size_t(m) * nkv + kvh) * head_dim_v;
        const float v_val = (tid < head_dim_v) ? vs[tid] : 0.0f;

        kv_append_token<KV>(pv, meta.slot, meta.pos, qsa_layer_idx, kvh, k_val, v_val, head_dim,
                            head_dim_v, tid);
    } else if (bx < nh + nkv + idx_heads) {
        // 3. Indexer q_idx RMSNorm + partial RoPE -> bf16 (bit-exact with block=128)
        const uint32_t h = bx - nh - nkv;
        const float* src = idx + size_t(m) * (idx_heads + 1u) * idx_dim + size_t(h) * idx_dim;
        uint16_t* dst = q_idx_bf16 + (size_t(m) * idx_heads + h) * idx_dim;

        float ss = 0.0f;
        float x_val = 0.0f;
        if (tid < idx_dim) {
            x_val = src[tid];
            ss = x_val * x_val;
        }
        // All 256 threads must participate in embdev::block_sum barriers; width=128 reduces red[0..127].
        const float mean_sq = embdev::block_sum(red, ss, tid, 128u) / float(idx_dim);
        const float inv = rsqrtf(mean_sq + eps);
        float xn = 0.0f;
        if (tid < idx_dim) {
            xn = x_val * inv * idx_q_norm_w[tid];
            if (tid < rope_dims) rope_buf[tid] = xn;
        }
        __syncthreads();

        if (tid < half_r) {
            const float x1 = rope_buf[tid];
            const float x2 = rope_buf[tid + half_r];
            const double angle = double(int64_t(meta.pos) + meta.rope_delta) * inv_freq;
            double s_d, c_d;
            sincos(angle, &s_d, &c_d);
            const float c_f = float(c_d);
            const float s_f = float(s_d);
            dst[tid] = f32_to_bf16(x1 * c_f - x2 * s_f);
            dst[tid + half_r] = f32_to_bf16(x2 * c_f + x1 * s_f);
        } else if (tid >= rope_dims && tid < idx_dim) {
            dst[tid] = f32_to_bf16(xn);
        }
    } else if constexpr (DO_BLK_KEYS) {
        if (bx == nh + nkv + idx_heads) {
            // 4a / 4b. Mutually exclusive: finalize completed block vs update open keys
            const uint32_t rem = uint32_t((meta.pos + 1ull) % block_size);
            if (rem == 0u) {
                const uint64_t block_idx = meta.pos / block_size;
                float mean_bf16_f32 = 0.0f;
                if (tid < idx_dim) {
                    float sum = 0.0f;
                    for (uint32_t k = 0; k < block_size - 1u; ++k) {
                        const uint16_t* op =
                            get_open_key_ptr(pv, meta.slot, qsa_layer_idx, k, block_size, idx_dim);
                        sum += embdev::bf16_to_f32(op[tid]);
                    }
                    const float raw_f =
                        idx[size_t(m) * (idx_heads + 1u) * idx_dim + size_t(idx_heads) * idx_dim + tid];
                    sum += embdev::bf16_to_f32(f32_to_bf16(raw_f));
                    const float mean_f32 = sum / float(block_size);
                    mean_bf16_f32 = embdev::bf16_to_f32(f32_to_bf16(mean_f32));
                }
                const float ss = mean_bf16_f32 * mean_bf16_f32;
                const float mean_sq = embdev::block_sum(red, ss, tid, 128u) / float(idx_dim);
                const float inv = rsqrtf(mean_sq + eps);
                float kn = 0.0f;
                if (tid < idx_dim) {
                    kn = mean_bf16_f32 * inv * idx_k_norm_w[tid];
                    if (tid < rope_dims) rope_buf[tid] = kn;
                }
                __syncthreads();

                const uint64_t blk_start_pos = block_idx * block_size;
                uint8_t* rec;
                if (pv.host_tiered) {
                    rec = ht_bkey_ptr(pv, meta.slot, qsa_layer_idx, block_idx);
                } else {
                    uint32_t page_idx, blk_in_page;
                    divmod_u64(block_idx, pv.kv_layout.blocks_per_page, page_idx, blk_in_page);
                    rec = get_page_ptr(pv, meta.slot, page_idx) +
                          page_bkey_off(pv.kv_layout, qsa_layer_idx, blk_in_page);
                }

                __shared__ float fin[128];
                if (tid < half_r) {
                    const float x1 = rope_buf[tid];
                    const float x2 = rope_buf[tid + half_r];
                    const int64_t rpos = meta.blk_pos_valid
                        ? mrope_select_pos(tid, int64_t(meta.blk_pos_t), int64_t(meta.blk_pos_h),
                                           int64_t(meta.blk_pos_w), mrope_sec_h, mrope_sec_w)
                        : (int64_t(blk_start_pos) + meta.rope_delta);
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
                                   pv.kv_layout.bkey_int8, red,
                                   [](float x) { return f32_to_bf16(x); });
            } else {
                if (tid < idx_dim) {
                    const float raw_f =
                        idx[size_t(m) * (idx_heads + 1u) * idx_dim + size_t(idx_heads) * idx_dim + tid];
                    uint16_t* dst =
                        get_open_key_ptr(pv, meta.slot, qsa_layer_idx, rem - 1u, block_size, idx_dim);
                    dst[tid] = f32_to_bf16(raw_f);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: Q RMSNorm + partial RoPE (first rope_dims)
// Input:  qg[M][nh][2 * head_dim] (interleaved [q | gate])
// Output: q_out[M][nh][head_dim] fp32
// Grid:   (M, nh), Block: 256
// ---------------------------------------------------------------------------
__global__ void k_qsa_prep_q(const float* __restrict__ qg, const float* __restrict__ q_norm_w,
                             float* __restrict__ q_out, QsaBatchInline inl,
                             const QsaTokMeta* __restrict__ tok_dev, uint32_t M, uint32_t nh,
                             uint32_t head_dim, uint32_t rope_dims, double rope_theta,
                             float eps) {
    __shared__ float red[kBlock];
    __shared__ float rope_buf[128]; // >= rope_dims (64)

    const uint32_t m = blockIdx.x;
    const uint32_t h = blockIdx.y;
    if (m >= M || h >= nh) return;

    const uint32_t tid = threadIdx.x;
    const QsaTokMeta meta = get_tok_meta(inl, tok_dev, m);
    const float* src = qg + (size_t(m) * nh + h) * (2u * head_dim);
    float* dst = q_out + (size_t(m) * nh + h) * head_dim;

    float ss = 0.0f;
    float x_val = 0.0f;
    if (tid < head_dim) {
        x_val = src[tid];
        ss = x_val * x_val;
    }
    const float mean_sq = embdev::block_sum(red, ss, tid, kBlock) / float(head_dim);
    const float inv = rsqrtf(mean_sq + eps);
    float xn = 0.0f;
    if (tid < head_dim) {
        xn = x_val * inv * q_norm_w[tid];
        if (tid < rope_dims) rope_buf[tid] = xn;
    }
    __syncthreads();

    const uint32_t half_r = rope_dims >> 1;
    if (tid < half_r) {
        const float x1 = rope_buf[tid];
        const float x2 = rope_buf[tid + half_r];
        const double inv_freq = qsa_rope_inv_freq(tid, rope_dims, rope_theta);
        const double angle = double(int64_t(meta.pos) + meta.rope_delta) * inv_freq;
        double s_d, c_d;
        sincos(angle, &s_d, &c_d);
        const float c_f = float(c_d);
        const float s_f = float(s_d);
        dst[tid] = x1 * c_f - x2 * s_f;
        dst[tid + half_r] = x2 * c_f + x1 * s_f;
    } else if (tid >= rope_dims && tid < head_dim) {
        dst[tid] = xn;
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: K RMSNorm + partial RoPE + KV append into TokenPool (BF16/Q8/NVFP4)
// Grid: (M, nkv), Block: 256
// ---------------------------------------------------------------------------
template <KvType KV>
__global__ void k_qsa_prep_kv_append(const float* __restrict__ k_in,
                                     const float* __restrict__ v_in,
                                     const float* __restrict__ k_norm_w, QsaPoolView pv,
                                     QsaBatchInline inl, const QsaTokMeta* __restrict__ tok_dev,
                                     uint32_t M, uint32_t nkv, uint32_t head_dim,
                                     uint32_t head_dim_v, uint32_t rope_dims, double rope_theta,
                                     float eps, uint32_t qsa_layer_idx) {
    __shared__ float red[kBlock];
    __shared__ float rope_buf[128];

    const uint32_t m = blockIdx.x;
    const uint32_t kvh = blockIdx.y;
    if (m >= M || kvh >= nkv) return;

    const uint32_t tid = threadIdx.x;
    const QsaTokMeta meta = get_tok_meta(inl, tok_dev, m);

    // ---- K: RMSNorm + RoPE ----
    const float* ks = k_in + (size_t(m) * nkv + kvh) * head_dim;
    float ss = 0.0f;
    float x_val = 0.0f;
    if (tid < head_dim) {
        x_val = ks[tid];
        ss = x_val * x_val;
    }
    const float mean_sq = embdev::block_sum(red, ss, tid, kBlock) / float(head_dim);
    const float inv = rsqrtf(mean_sq + eps);
    float k_val = 0.0f;
    if (tid < head_dim) {
        k_val = x_val * inv * k_norm_w[tid];
        if (tid < rope_dims) rope_buf[tid] = k_val;
    }
    __syncthreads();

    const uint32_t half_r = rope_dims >> 1;
    if (tid < half_r) {
        const float x1 = rope_buf[tid];
        const float x2 = rope_buf[tid + half_r];
        const double inv_freq = qsa_rope_inv_freq(tid, rope_dims, rope_theta);
        const double angle = double(int64_t(meta.pos) + meta.rope_delta) * inv_freq;
        double s_d, c_d;
        sincos(angle, &s_d, &c_d);
        const float c_f = float(c_d);
        const float s_f = float(s_d);
        rope_buf[tid] = x1 * c_f - x2 * s_f;
        rope_buf[tid + half_r] = x2 * c_f + x1 * s_f;
    }
    __syncthreads();
    if (tid < rope_dims) k_val = rope_buf[tid];

    // ---- V: raw value ----
    const float* vs = v_in + (size_t(m) * nkv + kvh) * head_dim_v;
    const float v_val = (tid < head_dim_v) ? vs[tid] : 0.0f;

    kv_append_token<KV>(pv, meta.slot, meta.pos, qsa_layer_idx, kvh, k_val, v_val, head_dim,
                        head_dim_v, tid);
}

// ---------------------------------------------------------------------------
// Kernel 3: Indexer q_idx RMSNorm + partial RoPE -> bf16
// Input:  idx[M][(idx_heads + 1) * idx_dim]
// Output: q_idx_bf16[M][idx_heads][idx_dim] uint16_t
// Grid:   (M, idx_heads), Block: 128
// ---------------------------------------------------------------------------
__global__ void k_qsa_prep_idx_q(const float* __restrict__ idx,
                                 const float* __restrict__ idx_q_norm_w,
                                 uint16_t* __restrict__ q_idx_bf16, QsaBatchInline inl,
                                 const QsaTokMeta* __restrict__ tok_dev, uint32_t M,
                                 uint32_t idx_heads, uint32_t idx_dim, uint32_t rope_dims,
                                 double rope_theta, float eps) {
    __shared__ float red[128];
    __shared__ float rope_buf[128];

    const uint32_t m = blockIdx.x;
    const uint32_t h = blockIdx.y;
    if (m >= M || h >= idx_heads) return;

    const uint32_t tid = threadIdx.x; // 0..127
    const QsaTokMeta meta = get_tok_meta(inl, tok_dev, m);
    const float* src = idx + size_t(m) * (idx_heads + 1u) * idx_dim + size_t(h) * idx_dim;
    uint16_t* dst = q_idx_bf16 + (size_t(m) * idx_heads + h) * idx_dim;

    float ss = 0.0f;
    float x_val = 0.0f;
    if (tid < idx_dim) {
        x_val = src[tid];
        ss = x_val * x_val;
    }
    const float mean_sq = embdev::block_sum(red, ss, tid, 128u) / float(idx_dim);
    const float inv = rsqrtf(mean_sq + eps);
    float xn = 0.0f;
    if (tid < idx_dim) {
        xn = x_val * inv * idx_q_norm_w[tid];
        if (tid < rope_dims) rope_buf[tid] = xn;
    }
    __syncthreads();

    const uint32_t half_r = rope_dims >> 1;
    if (tid < half_r) {
        const float x1 = rope_buf[tid];
        const float x2 = rope_buf[tid + half_r];
        const double inv_freq = qsa_rope_inv_freq(tid, rope_dims, rope_theta);
        const double angle = double(int64_t(meta.pos) + meta.rope_delta) * inv_freq;
        double s_d, c_d;
        sincos(angle, &s_d, &c_d);
        const float c_f = float(c_d);
        const float s_f = float(s_d);
        dst[tid] = f32_to_bf16(x1 * c_f - x2 * s_f);
        dst[tid + half_r] = f32_to_bf16(x2 * c_f + x1 * s_f);
    } else if (tid >= rope_dims && tid < idx_dim) {
        dst[tid] = f32_to_bf16(xn);
    }
}

// ---------------------------------------------------------------------------
// Kernel 4a: Finalise completed indexer blocks of 4 raw keys -> pool bkey page
// Grid: (n_jobs), Block: 128
// ---------------------------------------------------------------------------
__global__ void k_qsa_finalize_blocks(const float* __restrict__ idx,
                                      const float* __restrict__ idx_k_norm_w, QsaPoolView pv,
                                      const QsaBlkJob* __restrict__ jobs, uint32_t n_jobs,
                                      uint32_t idx_heads, uint32_t idx_dim, uint32_t block_size,
                                      uint32_t rope_dims, double rope_theta, float eps,
                                      uint32_t qsa_layer_idx, uint32_t mrope_sec_h,
                                      uint32_t mrope_sec_w) {
    __shared__ float red[128];
    __shared__ float rope_buf[128];

    const uint32_t j_idx = blockIdx.x;
    if (j_idx >= n_jobs) return;
    const QsaBlkJob job = jobs[j_idx];
    const uint32_t tid = threadIdx.x; // 0..127

    float mean_bf16_f32 = 0.0f;
    if (tid < idx_dim) {
        float sum = 0.0f;
        for (uint32_t k = 0; k < block_size; ++k) {
            const uint64_t p_k = job.block_idx * block_size + k;
            uint16_t raw_bf16;
            if (p_k < job.pos_start) {
                const uint16_t* op =
                    get_open_key_ptr(pv, job.slot, qsa_layer_idx, k, block_size, idx_dim);
                raw_bf16 = op[tid];
            } else {
                const uint64_t tok_m = uint64_t(job.tok_offset) + (p_k - job.pos_start);
                const float raw_f =
                    idx[tok_m * (idx_heads + 1u) * idx_dim + size_t(idx_heads) * idx_dim + tid];
                raw_bf16 = f32_to_bf16(raw_f);
            }
            sum += embdev::bf16_to_f32(raw_bf16);
        }
        const float mean_f32 = sum / float(block_size);
        // HF casts the fp32 block mean to stored dtype (bf16) before k_norm.
        mean_bf16_f32 = embdev::bf16_to_f32(f32_to_bf16(mean_f32));
    }

    const float ss = mean_bf16_f32 * mean_bf16_f32;
    const float mean_sq = embdev::block_sum(red, ss, tid, 128u) / float(idx_dim);
    const float inv = rsqrtf(mean_sq + eps);
    float kn = 0.0f;
    if (tid < idx_dim) {
        kn = mean_bf16_f32 * inv * idx_k_norm_w[tid];
        if (tid < rope_dims) rope_buf[tid] = kn;
    }
    __syncthreads();

    const uint32_t page_idx = uint32_t(job.block_idx / pv.kv_layout.blocks_per_page);
    const uint32_t blk_in_page = uint32_t(job.block_idx % pv.kv_layout.blocks_per_page);
    uint8_t* rec = pv.host_tiered
        ? ht_bkey_ptr(pv, job.slot, qsa_layer_idx, job.block_idx)
        : (get_page_ptr(pv, job.slot, page_idx) +
           page_bkey_off(pv.kv_layout, qsa_layer_idx, blk_in_page));

    __shared__ float fin[128];
    const uint32_t half_r = rope_dims >> 1;
    if (tid < half_r) {
        const float x1 = rope_buf[tid];
        const float x2 = rope_buf[tid + half_r];
        const int64_t rpos =
            mrope_select_pos(tid, job.pos_t, job.pos_h, job.pos_w, mrope_sec_h, mrope_sec_w);
        const double inv_freq = qsa_rope_inv_freq(tid, rope_dims, rope_theta);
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
                       pv.kv_layout.bkey_int8, red, [](float x) { return f32_to_bf16(x); });
}

// ---------------------------------------------------------------------------
// Kernel 4b: Update open-block raw key buffer for each active slot
// Grid: (n_slots), Block: 128
// ---------------------------------------------------------------------------
__global__ void k_qsa_update_open_keys(const float* __restrict__ idx, QsaPoolView pv,
                                       QsaBatchInline inl, const QsaSpanDev* __restrict__ span_dev,
                                       uint32_t n_slots, uint32_t idx_heads, uint32_t idx_dim,
                                       uint32_t block_size, uint32_t qsa_layer_idx,
                                       bool mtp_verify) {
    const uint32_t s = blockIdx.x;
    if (s >= n_slots) return;
    const uint32_t tid = threadIdx.x;
    if (tid >= idx_dim) return;

    const QsaSpanDev sp = get_span_meta(inl, span_dev, s);
    if (mtp_verify) {
        for (uint32_t j = 0; j < block_size - 1u; ++j) {
            const uint16_t* src =
                get_open_key_ptr(pv, sp.slot, qsa_layer_idx, j, block_size, idx_dim);
            uint16_t* snap =
                get_mtp_open_key_ptr(pv, sp.slot, qsa_layer_idx, j, block_size, idx_dim);
            snap[tid] = src[tid];
        }
    }

    const uint64_t pos_end = sp.pos_start + sp.M;
    const uint32_t rem = uint32_t(pos_end % block_size);
    const uint64_t open_base = pos_end - rem;
    for (uint32_t j = 0; j < rem; ++j) {
        const uint64_t p_j = open_base + j;
        if (p_j >= sp.pos_start) {
            const uint64_t tok_m = uint64_t(sp.tok_offset) + (p_j - sp.pos_start);
            const float raw_f =
                idx[tok_m * (idx_heads + 1u) * idx_dim + size_t(idx_heads) * idx_dim + tid];
            uint16_t* dst = get_open_key_ptr(pv, sp.slot, qsa_layer_idx, j, block_size, idx_dim);
            dst[tid] = f32_to_bf16(raw_f);
        }
    }
}

// Capture-safe fused MTP verify block-finalise + open_keys snapshot + open_keys update.
// Grid: (B), Block: 128. Bit-exact with k_qsa_finalize_blocks + k_qsa_update_open_keys(mtp=true).
__global__ void k_qsa_verify_blocks_and_open_keys(const float* __restrict__ idx,
                                                  const float* __restrict__ idx_k_norm_w,
                                                  QsaPoolView pv,
                                                  const QsaVerifySpan* __restrict__ spans,
                                                  uint32_t B, uint32_t idx_heads, uint32_t idx_dim,
                                                  uint32_t block_size, uint32_t rope_dims,
                                                  double rope_theta, float eps,
                                                  uint32_t qsa_layer_idx, uint32_t mrope_sec_h,
                                                  uint32_t mrope_sec_w) {
    __shared__ float red[128];
    __shared__ float rope_buf[128];

    const uint32_t s = blockIdx.x;
    if (s >= B) return;
    const QsaVerifySpan sp = spans[s];
    const uint32_t tid = threadIdx.x;

    // 1. Finalise any complete blocks in [sp.pos_start / block_size, (sp.pos_start + sp.M) / block_size)
    //    reading pre-verify open_keys for positions < sp.pos_start.
    const uint64_t b_first = sp.pos_start / block_size;
    const uint64_t b_end = (sp.pos_start + sp.M) / block_size;
    const uint32_t half_r = rope_dims >> 1;
    const double inv_freq = (tid < half_r) ? qsa_rope_inv_freq(tid, rope_dims, rope_theta) : 0.0;

    for (uint64_t b = b_first; b < b_end; ++b) {
        float mean_bf16_f32 = 0.0f;
        if (tid < idx_dim) {
            float sum = 0.0f;
            for (uint32_t k = 0; k < block_size; ++k) {
                const uint64_t p_k = b * block_size + k;
                uint16_t raw_bf16;
                if (p_k < sp.pos_start) {
                    const uint16_t* op =
                        get_open_key_ptr(pv, sp.slot, qsa_layer_idx, k, block_size, idx_dim);
                    raw_bf16 = op[tid];
                } else {
                    const uint64_t tok_m = uint64_t(sp.tok_off) + (p_k - sp.pos_start);
                    const float raw_f =
                        idx[tok_m * (idx_heads + 1u) * idx_dim + size_t(idx_heads) * idx_dim + tid];
                    raw_bf16 = f32_to_bf16(raw_f);
                }
                sum += embdev::bf16_to_f32(raw_bf16);
            }
            const float mean_f32 = sum / float(block_size);
            mean_bf16_f32 = embdev::bf16_to_f32(f32_to_bf16(mean_f32));
        }

        const float ss = mean_bf16_f32 * mean_bf16_f32;
        const float mean_sq = embdev::block_sum(red, ss, tid, 128u) / float(idx_dim);
        const float inv = rsqrtf(mean_sq + eps);
        float kn = 0.0f;
        if (tid < idx_dim) {
            kn = mean_bf16_f32 * inv * idx_k_norm_w[tid];
            if (tid < rope_dims) rope_buf[tid] = kn;
        }
        __syncthreads();

        const uint64_t blk_start_pos = b * block_size;
        const uint32_t page_idx = uint32_t(b / pv.kv_layout.blocks_per_page);
        const uint32_t blk_in_page = uint32_t(b % pv.kv_layout.blocks_per_page);
        uint8_t* rec = pv.host_tiered
            ? ht_bkey_ptr(pv, sp.slot, qsa_layer_idx, b)
            : (get_page_ptr(pv, sp.slot, page_idx) +
               page_bkey_off(pv.kv_layout, qsa_layer_idx, blk_in_page));

        __shared__ float fin[128];
        if (tid < half_r) {
            const float x1 = rope_buf[tid];
            const float x2 = rope_buf[tid + half_r];
            const int64_t rpos = (blk_start_pos < sp.pos_start && sp.open_blk_pos_valid)
                ? mrope_select_pos(tid, int64_t(sp.open_blk_pos_t), int64_t(sp.open_blk_pos_h),
                                   int64_t(sp.open_blk_pos_w), mrope_sec_h, mrope_sec_w)
                : (int64_t(blk_start_pos) + sp.rope_delta);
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
                           pv.kv_layout.bkey_int8, red, [](float x) { return f32_to_bf16(x); });
        __syncthreads();
    }

    // 2. Snapshot pre-verify open_keys -> mtp_open_keys_off, then update open_keys.
    if (tid < idx_dim) {
        for (uint32_t j = 0; j < block_size - 1u; ++j) {
            const uint16_t* src =
                get_open_key_ptr(pv, sp.slot, qsa_layer_idx, j, block_size, idx_dim);
            uint16_t* snap =
                get_mtp_open_key_ptr(pv, sp.slot, qsa_layer_idx, j, block_size, idx_dim);
            snap[tid] = src[tid];
        }
        const uint64_t pos_end = sp.pos_start + sp.M;
        const uint32_t rem = uint32_t(pos_end % block_size);
        const uint64_t open_base = pos_end - rem;
        for (uint32_t j = 0; j < rem; ++j) {
            const uint64_t p_j = open_base + j;
            if (p_j >= sp.pos_start) {
                const uint64_t tok_m = uint64_t(sp.tok_off) + (p_j - sp.pos_start);
                const float raw_f =
                    idx[tok_m * (idx_heads + 1u) * idx_dim + size_t(idx_heads) * idx_dim + tid];
                uint16_t* dst =
                    get_open_key_ptr(pv, sp.slot, qsa_layer_idx, j, block_size, idx_dim);
                dst[tid] = f32_to_bf16(raw_f);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 5: Indexer block scoring (n_blocks mapped to gridDim.x)
// bf16 inputs -> fp32 accumulation, relu per head, sum over 4 heads / sqrt(128).
// Grid: (ceil(max_blocks / 8), n_slots), Block: 256 (8 waves = 8 blocks/WG)
// ---------------------------------------------------------------------------
__global__ void k_qsa_score_blocks(const uint16_t* __restrict__ q_idx_bf16, QsaPoolView pv,
                                   float* __restrict__ scores, uint32_t score_stride,
                                   QsaBatchInline inl, const QsaSpanDev* __restrict__ span_dev,
                                   const QsaTokMeta* __restrict__ tok_dev, uint32_t n_slots,
                                   uint32_t idx_heads, uint32_t idx_dim, uint32_t qsa_layer_idx) {
    // Load up to 16 tokens' q_idx for this slot into LDS: 16 * 4 * 128 * 2 = 16 KiB
    extern __shared__ uint16_t q_lds[];
    typedef uint32_t v2u32_a8 __attribute__((ext_vector_type(2), aligned(8)));

    const uint32_t s = blockIdx.y;
    if (s >= n_slots) return;
    const QsaSpanDev sp = get_span_meta(inl, span_dev, s);

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t b = blockIdx.x * 8u + wave;

    const float inv_sqrt_d = rsqrtf(float(idx_dim));
    const uint32_t n_q_elems = sp.M * idx_heads * idx_dim;
    const bool use_lds = (sp.M <= 16u && idx_heads == 4u && idx_dim == 128u);

    if (use_lds) {
        const uint16_t* q_src = q_idx_bf16 + size_t(sp.tok_offset) * idx_heads * idx_dim;
        for (uint32_t i = tid; i < n_q_elems; i += kBlock) {
            q_lds[i] = q_src[i];
        }
        __syncthreads();
    }

    if (b >= sp.max_n_complete) return;

    uint32_t page_idx, blk_in_page;
    divmod_u32(b, pv.kv_layout.blocks_per_page, page_idx, blk_in_page);
    const uint16_t* kb = reinterpret_cast<const uint16_t*>(
        pv.host_tiered ? ht_bkey_ptr(pv, sp.slot, qsa_layer_idx, b)
                       : (get_page_ptr(pv, sp.slot, page_idx) +
                          page_bkey_off(pv.kv_layout, qsa_layer_idx, blk_in_page)));

    // Each lane in wave32 loads 4 contiguous bf16 elements of K_b (128 / 32 = 4).
    const uint32_t d0 = lane * 4u;
    float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
    if (d0 + 3u < idx_dim) {
        const v2u32_a8 packed =
            __builtin_nontemporal_load(reinterpret_cast<const v2u32_a8*>(kb + d0));
        k0 = embdev::bf16_to_f32(uint16_t(packed[0] & 0xFFFFu));
        k1 = embdev::bf16_to_f32(uint16_t(packed[0] >> 16));
        k2 = embdev::bf16_to_f32(uint16_t(packed[1] & 0xFFFFu));
        k3 = embdev::bf16_to_f32(uint16_t(packed[1] >> 16));
    }

    for (uint32_t t_s = 0; t_s < sp.M; ++t_s) {
        const uint32_t m = sp.tok_offset + t_s;
        const QsaTokMeta tm = get_tok_meta(inl, tok_dev, m);
        if (b >= tm.n_complete) continue;

        float total_relu = 0.0f;
        for (uint32_t h = 0; h < idx_heads; ++h) {
            float dot = 0.0f;
            if (d0 + 3u < idx_dim) {
                const uint16_t* qh = use_lds
                    ? (q_lds + (size_t(t_s) * idx_heads + h) * idx_dim + d0)
                    : (q_idx_bf16 + (size_t(m) * idx_heads + h) * idx_dim + d0);
                const uint2 qp = *reinterpret_cast<const uint2*>(qh);
                dot += embdev::bf16_to_f32(uint16_t(qp.x & 0xFFFFu)) * k0;
                dot += embdev::bf16_to_f32(uint16_t(qp.x >> 16)) * k1;
                dot += embdev::bf16_to_f32(uint16_t(qp.y & 0xFFFFu)) * k2;
                dot += embdev::bf16_to_f32(uint16_t(qp.y >> 16)) * k3;
            }
            dot = wave_sum(dot);
            total_relu += fmaxf(dot, 0.0f);
        }
        if (lane == 0) {
            scores[size_t(m) * score_stride + b] = total_relu * inv_sqrt_d;
        }
    }
}

// ---------------------------------------------------------------------------
// Capture-safe device-meta block scoring for hipGraph decode & verify
// ---------------------------------------------------------------------------
constexpr uint32_t kScoreTokTile = 16u;

__device__ __forceinline__ const uint8_t* load_bkey_ptr(const QsaPoolView& pv, uint32_t slot,
                                                        uint32_t qsa_layer_idx, uint32_t b,
                                                        uint32_t bpp) {
    if (pv.host_tiered) {
        return ht_bkey_ptr(pv, slot, qsa_layer_idx, b);
    }
    uint32_t page_idx, blk_in_page;
    divmod_u32(b, bpp, page_idx, blk_in_page);
    return get_page_ptr(pv, slot, page_idx) +
           page_bkey_off(pv.kv_layout, qsa_layer_idx, blk_in_page);
}

__global__ void __launch_bounds__(kBlock) k_qsa_score_blocks_dev(
    const uint16_t* __restrict__ q_idx_bf16, QsaPoolView pv, float* __restrict__ scores,
    uint32_t score_stride, const QsaTokMeta* __restrict__ tok_dev, uint32_t M, uint32_t idx_heads,
    uint32_t idx_dim, uint32_t block_budget, uint32_t qsa_layer_idx) {
    typedef uint32_t v2u32_a8 __attribute__((ext_vector_type(2), aligned(8)));
    extern __shared__ uint4 q_lds_u4[];
    __shared__ uint32_t s_tok_idx[kScoreTokTile];
    __shared__ uint32_t s_nc[kScoreTokTile];
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_max_nc;
    __shared__ uint32_t s_has_more;

    const uint32_t m = blockIdx.y;
    const uint32_t b_start = blockIdx.x * 8u;
    if (m >= M || b_start >= score_stride) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d0 = lane * 4u;
    const float inv_sqrt_d = rsqrtf(float(idx_dim));
    const uint32_t bpp = pv.kv_layout.blocks_per_page;

    if (idx_heads == 4u && idx_dim == 128u) {
        if (M == 1u) {
            const QsaTokMeta tm = tok_dev[0];
            if (b_start >= tm.n_complete || tm.n_complete <= block_budget) return;
            const uint16_t* q_m = q_idx_bf16 + d0;
            float q_reg[4][4];
            #pragma unroll
            for (uint32_t h = 0u; h < 4u; ++h) {
                const uint2 qp = *reinterpret_cast<const uint2*>(q_m + size_t(h) * 128u);
                q_reg[h][0] = embdev::bf16_to_f32(uint16_t(qp.x & 0xFFFFu));
                q_reg[h][1] = embdev::bf16_to_f32(uint16_t(qp.x >> 16));
                q_reg[h][2] = embdev::bf16_to_f32(uint16_t(qp.y & 0xFFFFu));
                q_reg[h][3] = embdev::bf16_to_f32(uint16_t(qp.y >> 16));
            }
            for (uint32_t b = b_start + wave; b < tm.n_complete; b += uint32_t(gridDim.x) * 8u) {
                const uint16_t* kb = reinterpret_cast<const uint16_t*>(load_bkey_ptr(pv, tm.slot, qsa_layer_idx, b, bpp));
                const v2u32_a8 packed =
                    __builtin_nontemporal_load(reinterpret_cast<const v2u32_a8*>(kb + d0));
                const float k0 = embdev::bf16_to_f32(uint16_t(packed[0] & 0xFFFFu));
                const float k1 = embdev::bf16_to_f32(uint16_t(packed[0] >> 16));
                const float k2 = embdev::bf16_to_f32(uint16_t(packed[1] & 0xFFFFu));
                const float k3 = embdev::bf16_to_f32(uint16_t(packed[1] >> 16));
                float total_relu = 0.0f;
                #pragma unroll
                for (uint32_t h = 0u; h < 4u; ++h) {
                    float dot = 0.0f;
                    dot += q_reg[h][0] * k0;
                    dot += q_reg[h][1] * k1;
                    dot += q_reg[h][2] * k2;
                    dot += q_reg[h][3] * k3;
                    dot = wave_sum(dot);
                    total_relu += fmaxf(dot, 0.0f);
                }
                if (lane == 0u) {
                    scores[b] = total_relu * inv_sqrt_d;
                }
            }
            return;
        }

        const QsaTokMeta tm0 = tok_dev[m];
        const uint32_t my_slot = tm0.slot;
        if (tid == 0u) {
            bool dup_prev = false;
            for (uint32_t p = 0u; p < m; ++p) {
                if (tok_dev[p].slot == my_slot) {
                    dup_prev = true;
                    break;
                }
            }
            if (dup_prev) {
                s_cnt = 0u;
            } else {
                uint32_t cnt = 1u;
                for (uint32_t p = m + 1u; p < M; ++p) {
                    if (tok_dev[p].slot == my_slot) {
                        ++cnt;
                        if (cnt > 1u) break;
                    }
                }
                s_cnt = cnt;
            }
        }
        __syncthreads();
        const uint32_t init_cnt = s_cnt;
        if (init_cnt == 0u) return;

        if (init_cnt == 1u) {
            if (b_start >= tm0.n_complete || tm0.n_complete <= block_budget) return;
            const uint16_t* q_m = q_idx_bf16 + size_t(m) * (4u * 128u) + d0;
            float q_reg[4][4];
            #pragma unroll
            for (uint32_t h = 0u; h < 4u; ++h) {
                const uint2 qp = *reinterpret_cast<const uint2*>(q_m + size_t(h) * 128u);
                q_reg[h][0] = embdev::bf16_to_f32(uint16_t(qp.x & 0xFFFFu));
                q_reg[h][1] = embdev::bf16_to_f32(uint16_t(qp.x >> 16));
                q_reg[h][2] = embdev::bf16_to_f32(uint16_t(qp.y & 0xFFFFu));
                q_reg[h][3] = embdev::bf16_to_f32(uint16_t(qp.y >> 16));
            }
            for (uint32_t b = b_start + wave; b < tm0.n_complete; b += uint32_t(gridDim.x) * 8u) {
                const uint16_t* kb = reinterpret_cast<const uint16_t*>(load_bkey_ptr(pv, my_slot, qsa_layer_idx, b, bpp));
                const v2u32_a8 packed =
                    __builtin_nontemporal_load(reinterpret_cast<const v2u32_a8*>(kb + d0));
                const float k0 = embdev::bf16_to_f32(uint16_t(packed[0] & 0xFFFFu));
                const float k1 = embdev::bf16_to_f32(uint16_t(packed[0] >> 16));
                const float k2 = embdev::bf16_to_f32(uint16_t(packed[1] & 0xFFFFu));
                const float k3 = embdev::bf16_to_f32(uint16_t(packed[1] >> 16));
                float total_relu = 0.0f;
                #pragma unroll
                for (uint32_t h = 0u; h < 4u; ++h) {
                    float dot = 0.0f;
                    dot += q_reg[h][0] * k0;
                    dot += q_reg[h][1] * k1;
                    dot += q_reg[h][2] * k2;
                    dot += q_reg[h][3] * k3;
                    dot = wave_sum(dot);
                    total_relu += fmaxf(dot, 0.0f);
                }
                if (lane == 0u) {
                    scores[size_t(m) * score_stride + b] = total_relu * inv_sqrt_d;
                }
            }
            return;
        }

        // Multiple tokens share `my_slot`: load bkey ONCE per block across up to kScoreTokTile tokens.
        uint16_t* q_lds = reinterpret_cast<uint16_t*>(q_lds_u4);
        for (uint32_t match_skip = 0u;; match_skip += kScoreTokTile) {
            if (tid == 0u) {
                uint32_t seen = 0u;
                uint32_t t_cnt = 0u;
                uint32_t mx = 0u;
                uint32_t more = 0u;
                for (uint32_t p = m; p < M; ++p) {
                    const QsaTokMeta tp = tok_dev[p];
                    if (tp.slot != my_slot) continue;
                    if (seen < match_skip) {
                        ++seen;
                        continue;
                    }
                    if (t_cnt == kScoreTokTile) {
                        more = 1u;
                        break;
                    }
                    s_tok_idx[t_cnt] = p;
                    s_nc[t_cnt] = tp.n_complete;
                    if (tp.n_complete > block_budget && tp.n_complete > mx) mx = tp.n_complete;
                    ++t_cnt;
                }
                s_cnt = t_cnt;
                s_max_nc = mx;
                s_has_more = more;
            }
            __syncthreads();

            const uint32_t tile_cnt = s_cnt;
            const uint32_t max_nc = s_max_nc;
            const bool more = (s_has_more != 0u);
            if (tile_cnt > 0u && b_start < max_nc) {
                const uint32_t n_u4 = tile_cnt << 6u; // tile_cnt * (4 * 128 / 8)
                for (uint32_t idx4 = tid; idx4 < n_u4; idx4 += kBlock) {
                    const uint32_t u = idx4 >> 6u;
                    const uint32_t off4 = idx4 & 63u;
                    const uint32_t tok_m = s_tok_idx[u];
                    const uint4* src4 =
                        reinterpret_cast<const uint4*>(q_idx_bf16 + size_t(tok_m) * (4u * 128u));
                    q_lds_u4[idx4] = src4[off4];
                }
                __syncthreads();

                for (uint32_t b = b_start + wave; b < max_nc; b += uint32_t(gridDim.x) * 8u) {
                    const uint16_t* kb = reinterpret_cast<const uint16_t*>(load_bkey_ptr(pv, my_slot, qsa_layer_idx, b, bpp));
                    const v2u32_a8 packed =
                        __builtin_nontemporal_load(reinterpret_cast<const v2u32_a8*>(kb + d0));
                    const float k0 = embdev::bf16_to_f32(uint16_t(packed[0] & 0xFFFFu));
                    const float k1 = embdev::bf16_to_f32(uint16_t(packed[0] >> 16));
                    const float k2 = embdev::bf16_to_f32(uint16_t(packed[1] & 0xFFFFu));
                    const float k3 = embdev::bf16_to_f32(uint16_t(packed[1] >> 16));

                    for (uint32_t u = 0u; u < tile_cnt; ++u) {
                        const uint32_t nc_u = s_nc[u];
                        if (nc_u <= block_budget || b >= nc_u) continue;
                        const uint32_t tok_m = s_tok_idx[u];
                        float total_relu = 0.0f;
                        #pragma unroll
                        for (uint32_t h = 0u; h < 4u; ++h) {
                            const uint2 qp = *reinterpret_cast<const uint2*>(
                                q_lds + (size_t(u) * 4u + h) * 128u + d0);
                            float dot = 0.0f;
                            dot += embdev::bf16_to_f32(uint16_t(qp.x & 0xFFFFu)) * k0;
                            dot += embdev::bf16_to_f32(uint16_t(qp.x >> 16)) * k1;
                            dot += embdev::bf16_to_f32(uint16_t(qp.y & 0xFFFFu)) * k2;
                            dot += embdev::bf16_to_f32(uint16_t(qp.y >> 16)) * k3;
                            dot = wave_sum(dot);
                            total_relu += fmaxf(dot, 0.0f);
                        }
                        if (lane == 0u) {
                            scores[size_t(tok_m) * score_stride + b] = total_relu * inv_sqrt_d;
                        }
                    }
                }
            }
            if (!more) break;
            __syncthreads();
        }
        return;
    }

    // Generic fallback for non-(4, 128) shapes
    const QsaTokMeta tm = tok_dev[m];
    if (b_start >= tm.n_complete || tm.n_complete <= block_budget) return;
    for (uint32_t b = b_start + wave; b < tm.n_complete; b += uint32_t(gridDim.x) * 8u) {
        const uint16_t* kb = reinterpret_cast<const uint16_t*>(load_bkey_ptr(pv, tm.slot, qsa_layer_idx, b, bpp));

        float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
        if (d0 + 3u < idx_dim) {
            const v2u32_a8 packed =
                __builtin_nontemporal_load(reinterpret_cast<const v2u32_a8*>(kb + d0));
            k0 = embdev::bf16_to_f32(uint16_t(packed[0] & 0xFFFFu));
            k1 = embdev::bf16_to_f32(uint16_t(packed[0] >> 16));
            k2 = embdev::bf16_to_f32(uint16_t(packed[1] & 0xFFFFu));
            k3 = embdev::bf16_to_f32(uint16_t(packed[1] >> 16));
        }

        float total_relu = 0.0f;
        for (uint32_t h = 0u; h < idx_heads; ++h) {
            float dot = 0.0f;
            if (d0 + 3u < idx_dim) {
                const uint16_t* qh = q_idx_bf16 + (size_t(m) * idx_heads + h) * idx_dim + d0;
                const uint2 qp = *reinterpret_cast<const uint2*>(qh);
                dot += embdev::bf16_to_f32(uint16_t(qp.x & 0xFFFFu)) * k0;
                dot += embdev::bf16_to_f32(uint16_t(qp.x >> 16)) * k1;
                dot += embdev::bf16_to_f32(uint16_t(qp.y & 0xFFFFu)) * k2;
                dot += embdev::bf16_to_f32(uint16_t(qp.y >> 16)) * k3;
            }
            dot = wave_sum(dot);
            total_relu += fmaxf(dot, 0.0f);
        }
        if (lane == 0u) {
            scores[size_t(m) * score_stride + b] = total_relu * inv_sqrt_d;
        }
    }
}

// Span-batched capture-safe block scoring for qsa_forward_verify_graph.
// Grid: (gx, B), Block: 256. Each WG scores all sp.M tokens in spans_dev[blockIdx.y],
// loading each bkey block for sp.slot ONCE across all tokens in the span.
__global__ void __launch_bounds__(kBlock) k_qsa_score_blocks_span_dev(
    const uint16_t* __restrict__ q_idx_bf16, QsaPoolView pv, float* __restrict__ scores,
    uint32_t score_stride, const QsaTokMeta* __restrict__ tok_dev,
    const QsaVerifySpan* __restrict__ spans_dev, uint32_t B, uint32_t idx_heads,
    uint32_t idx_dim, uint32_t block_budget, uint32_t qsa_layer_idx) {
    typedef uint32_t v2u32_a8 __attribute__((ext_vector_type(2), aligned(8)));
    extern __shared__ uint4 q_lds_u4[];
    __shared__ uint32_t s_nc[kScoreTokTile];
    __shared__ uint32_t s_max_nc;

    const uint32_t s = blockIdx.y;
    const uint32_t b_start = blockIdx.x * 8u;
    if (s >= B || b_start >= score_stride) return;

    const QsaVerifySpan sp = spans_dev[s];
    if (sp.M == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d0 = lane * 4u;
    const float inv_sqrt_d = rsqrtf(float(idx_dim));
    const uint32_t bpp = pv.kv_layout.blocks_per_page;

    if (idx_heads == 4u && idx_dim == 128u) {
        if (sp.M == 1u) {
            const uint32_t m = sp.tok_off;
            const QsaTokMeta tm = tok_dev[m];
            if (b_start >= tm.n_complete || tm.n_complete <= block_budget) return;
            const uint16_t* q_m = q_idx_bf16 + size_t(m) * (4u * 128u) + d0;
            float q_reg[4][4];
            #pragma unroll
            for (uint32_t h = 0u; h < 4u; ++h) {
                const uint2 qp = *reinterpret_cast<const uint2*>(q_m + size_t(h) * 128u);
                q_reg[h][0] = embdev::bf16_to_f32(uint16_t(qp.x & 0xFFFFu));
                q_reg[h][1] = embdev::bf16_to_f32(uint16_t(qp.x >> 16));
                q_reg[h][2] = embdev::bf16_to_f32(uint16_t(qp.y & 0xFFFFu));
                q_reg[h][3] = embdev::bf16_to_f32(uint16_t(qp.y >> 16));
            }
            for (uint32_t b = b_start + wave; b < tm.n_complete; b += uint32_t(gridDim.x) * 8u) {
                const uint16_t* kb = reinterpret_cast<const uint16_t*>(load_bkey_ptr(pv, sp.slot, qsa_layer_idx, b, bpp));
                const v2u32_a8 packed =
                    __builtin_nontemporal_load(reinterpret_cast<const v2u32_a8*>(kb + d0));
                const float k0 = embdev::bf16_to_f32(uint16_t(packed[0] & 0xFFFFu));
                const float k1 = embdev::bf16_to_f32(uint16_t(packed[0] >> 16));
                const float k2 = embdev::bf16_to_f32(uint16_t(packed[1] & 0xFFFFu));
                const float k3 = embdev::bf16_to_f32(uint16_t(packed[1] >> 16));
                float total_relu = 0.0f;
                #pragma unroll
                for (uint32_t h = 0u; h < 4u; ++h) {
                    float dot = 0.0f;
                    dot += q_reg[h][0] * k0;
                    dot += q_reg[h][1] * k1;
                    dot += q_reg[h][2] * k2;
                    dot += q_reg[h][3] * k3;
                    dot = wave_sum(dot);
                    total_relu += fmaxf(dot, 0.0f);
                }
                if (lane == 0u) {
                    scores[size_t(m) * score_stride + b] = total_relu * inv_sqrt_d;
                }
            }
            return;
        }

        uint16_t* q_lds = reinterpret_cast<uint16_t*>(q_lds_u4);
        for (uint32_t t0 = 0u; t0 < sp.M; t0 += kScoreTokTile) {
            const uint32_t tile_m = min(kScoreTokTile, sp.M - t0);
            if (wave == 0u) {
                const uint32_t nc = (lane < tile_m) ? tok_dev[sp.tok_off + t0 + lane].n_complete : 0u;
                if (lane < tile_m) s_nc[lane] = nc;
                uint32_t mx = (nc > block_budget) ? nc : 0u;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    mx = max(mx, __shfl_xor(mx, off, 32));
                }
                if (lane == 0u) s_max_nc = mx;
            }
            __syncthreads();

            const uint32_t max_nc = s_max_nc;
            if (b_start < max_nc) {
                const uint32_t n_u4 = tile_m << 6u; // tile_m * (4 * 128 / 8)
                const uint4* q_src4 = reinterpret_cast<const uint4*>(
                    q_idx_bf16 + size_t(sp.tok_off + t0) * (4u * 128u));
                for (uint32_t i = tid; i < n_u4; i += kBlock) {
                    q_lds_u4[i] = q_src4[i];
                }
                __syncthreads();

                for (uint32_t b = b_start + wave; b < max_nc; b += uint32_t(gridDim.x) * 8u) {
                    const uint16_t* kb = reinterpret_cast<const uint16_t*>(load_bkey_ptr(pv, sp.slot, qsa_layer_idx, b, bpp));
                    const v2u32_a8 packed =
                        __builtin_nontemporal_load(reinterpret_cast<const v2u32_a8*>(kb + d0));
                    const float k0 = embdev::bf16_to_f32(uint16_t(packed[0] & 0xFFFFu));
                    const float k1 = embdev::bf16_to_f32(uint16_t(packed[0] >> 16));
                    const float k2 = embdev::bf16_to_f32(uint16_t(packed[1] & 0xFFFFu));
                    const float k3 = embdev::bf16_to_f32(uint16_t(packed[1] >> 16));

                    for (uint32_t u = 0u; u < tile_m; ++u) {
                        const uint32_t nc_u = s_nc[u];
                        if (nc_u <= block_budget || b >= nc_u) continue;
                        const uint32_t m = sp.tok_off + t0 + u;
                        float total_relu = 0.0f;
                        #pragma unroll
                        for (uint32_t h = 0u; h < 4u; ++h) {
                            const uint2 qp = *reinterpret_cast<const uint2*>(
                                q_lds + (size_t(u) * 4u + h) * 128u + d0);
                            float dot = 0.0f;
                            dot += embdev::bf16_to_f32(uint16_t(qp.x & 0xFFFFu)) * k0;
                            dot += embdev::bf16_to_f32(uint16_t(qp.x >> 16)) * k1;
                            dot += embdev::bf16_to_f32(uint16_t(qp.y & 0xFFFFu)) * k2;
                            dot += embdev::bf16_to_f32(uint16_t(qp.y >> 16)) * k3;
                            dot = wave_sum(dot);
                            total_relu += fmaxf(dot, 0.0f);
                        }
                        if (lane == 0u) {
                            scores[size_t(m) * score_stride + b] = total_relu * inv_sqrt_d;
                        }
                    }
                }
            }
            if (t0 + kScoreTokTile < sp.M) __syncthreads();
        }
        return;
    }

    // Generic fallback for non-(4, 128) shapes
    uint32_t max_nc = 0u;
    for (uint32_t u = 0u; u < sp.M; ++u) {
        const uint32_t nc = tok_dev[sp.tok_off + u].n_complete;
        if (nc > block_budget && nc > max_nc) max_nc = nc;
    }
    if (b_start >= max_nc) return;
    for (uint32_t b = b_start + wave; b < max_nc; b += uint32_t(gridDim.x) * 8u) {
        const uint16_t* kb = reinterpret_cast<const uint16_t*>(load_bkey_ptr(pv, sp.slot, qsa_layer_idx, b, bpp));
        float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
        if (d0 + 3u < idx_dim) {
            const v2u32_a8 packed =
                __builtin_nontemporal_load(reinterpret_cast<const v2u32_a8*>(kb + d0));
            k0 = embdev::bf16_to_f32(uint16_t(packed[0] & 0xFFFFu));
            k1 = embdev::bf16_to_f32(uint16_t(packed[0] >> 16));
            k2 = embdev::bf16_to_f32(uint16_t(packed[1] & 0xFFFFu));
            k3 = embdev::bf16_to_f32(uint16_t(packed[1] >> 16));
        }
        for (uint32_t u = 0u; u < sp.M; ++u) {
            const uint32_t m = sp.tok_off + u;
            const uint32_t nc = tok_dev[m].n_complete;
            if (nc <= block_budget || b >= nc) continue;
            float total_relu = 0.0f;
            for (uint32_t h = 0u; h < idx_heads; ++h) {
                float dot = 0.0f;
                if (d0 + 3u < idx_dim) {
                    const uint16_t* qh = q_idx_bf16 + (size_t(m) * idx_heads + h) * idx_dim + d0;
                    const uint2 qp = *reinterpret_cast<const uint2*>(qh);
                    dot += embdev::bf16_to_f32(uint16_t(qp.x & 0xFFFFu)) * k0;
                    dot += embdev::bf16_to_f32(uint16_t(qp.x >> 16)) * k1;
                    dot += embdev::bf16_to_f32(uint16_t(qp.y & 0xFFFFu)) * k2;
                    dot += embdev::bf16_to_f32(uint16_t(qp.y >> 16)) * k3;
                }
                dot = wave_sum(dot);
                total_relu += fmaxf(dot, 0.0f);
            }
            if (lane == 0u) {
                scores[size_t(m) * score_stride + b] = total_relu * inv_sqrt_d;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 5 (int8 records, KvLayout::bkey_int8): block scoring with 8 lanes per
// block (one 16-B load of codes per lane), 4 blocks per wave, 32 per WG, the
// tile's <= 16 queries quantised once to int8 in LDS (qsa_bkey.h). Same token
// tiling / slot-dedup / budget-skip semantics as the three bf16 kernels above.
// Requires idx_heads == 4 && idx_dim == 128 (checked at launch).
// ---------------------------------------------------------------------------
constexpr uint32_t kI8BlocksPerWG = 32u; // 8 waves x 4 blocks

// Scores blocks [b_start, max_nc) (grid-stride `stride`) for the tile in `L`.
// Wave-uniform control flow: every lane runs every iteration (group shuffles);
// lanes whose block is out of range clamp the load and skip the store.
__device__ __forceinline__ void score_tile_i8(const QsaPoolView& pv, uint32_t slot,
                                              uint32_t qsa_layer_idx, const bkey::TileI8& L,
                                              uint32_t tile_cnt, uint32_t max_nc,
                                              uint32_t b_start, uint32_t stride,
                                              float* __restrict__ scores, uint32_t score_stride,
                                              uint32_t block_budget, uint32_t tid) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 3;
    const uint32_t j = lane & 7u;
    const uint32_t bpp = pv.kv_layout.blocks_per_page;
    const uint32_t scale_off = kv_bkey_scale_off(pv.kv_layout.idx_dim);
    for (uint32_t base = b_start + wave * 4u; base < max_nc; base += stride) {
        const uint32_t b = base + g;
        const uint32_t b_ld = (b < max_nc) ? b : (max_nc - 1u);
        const uint8_t* rec = load_bkey_ptr(pv, slot, qsa_layer_idx, b_ld, bpp);
        bkey::v4u32_a16 kw;
        float sk;
        bkey::load_record(rec, j, scale_off, kw, sk);
        for (uint32_t u = 0u; u < tile_cnt; ++u) {
            const uint32_t nc_u = L.nc[u];
            const float sc = bkey::score_record(kw, sk, L, u, j);
            if (j == 0u && b < nc_u && nc_u > block_budget) {
                scores[size_t(L.tok_idx[u]) * score_stride + b] = sc;
            }
        }
    }
}

// Quantise the tile's tokens (L.tok_idx[0..tile_cnt)) into L; one 8-lane group per token.
__device__ __forceinline__ void quant_tile_i8(const uint16_t* __restrict__ q_idx_bf16,
                                              bkey::TileI8& L, uint32_t tile_cnt,
                                              float inv_sqrt_d, uint32_t tid) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 3;
    const uint32_t j = lane & 7u;
    for (uint32_t u = wave * 4u + g; u < tile_cnt; u += 32u) {
        bkey::quant_tok(q_idx_bf16 + size_t(L.tok_idx[u]) * (4u * 128u), j, u, L, inv_sqrt_d);
    }
}

// Kernel 5-i8 (host-known spans, qsa_forward). Grid: (ceil(max_blocks / 32), n_slots).
__global__ void __launch_bounds__(kBlock) k_qsa_score_blocks_i8(
    const uint16_t* __restrict__ q_idx_bf16, QsaPoolView pv, float* __restrict__ scores,
    uint32_t score_stride, QsaBatchInline inl, const QsaSpanDev* __restrict__ span_dev,
    const QsaTokMeta* __restrict__ tok_dev, uint32_t n_slots, uint32_t idx_dim,
    uint32_t qsa_layer_idx) {
    __shared__ bkey::TileI8 L;
    const uint32_t s = blockIdx.y;
    if (s >= n_slots) return;
    const QsaSpanDev sp = get_span_meta(inl, span_dev, s);
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float inv_sqrt_d = rsqrtf(float(idx_dim));
    const uint32_t b_start = blockIdx.x * kI8BlocksPerWG;
    const uint32_t stride = uint32_t(gridDim.x) * kI8BlocksPerWG;
    if (b_start >= sp.max_n_complete) return;

    for (uint32_t t0 = 0u; t0 < sp.M; t0 += bkey::kTile) {
        const uint32_t tile_cnt = min(bkey::kTile, sp.M - t0);
        if (t0 != 0u) __syncthreads();
        if (wave == 0u && lane < tile_cnt) {
            const uint32_t m = sp.tok_offset + t0 + lane;
            L.tok_idx[lane] = m;
            L.nc[lane] = get_tok_meta(inl, tok_dev, m).n_complete;
        }
        __syncthreads();
        quant_tile_i8(q_idx_bf16, L, tile_cnt, inv_sqrt_d, tid);
        __syncthreads();
        score_tile_i8(pv, sp.slot, qsa_layer_idx, L, tile_cnt, sp.max_n_complete, b_start, stride,
                      scores, score_stride, /*block_budget=*/0u, tid);
    }
}

// Kernel 5-i8 (capture-safe decode, qsa_forward_graph). Grid: (gx, M).
__global__ void __launch_bounds__(kBlock) k_qsa_score_blocks_dev_i8(
    const uint16_t* __restrict__ q_idx_bf16, QsaPoolView pv, float* __restrict__ scores,
    uint32_t score_stride, const QsaTokMeta* __restrict__ tok_dev, uint32_t M, uint32_t idx_dim,
    uint32_t block_budget, uint32_t qsa_layer_idx) {
    __shared__ bkey::TileI8 L;
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_max_nc;
    __shared__ uint32_t s_has_more;

    const uint32_t m = blockIdx.y;
    const uint32_t b_start = blockIdx.x * kI8BlocksPerWG;
    const uint32_t stride = uint32_t(gridDim.x) * kI8BlocksPerWG;
    if (m >= M || b_start >= score_stride) return;
    const uint32_t tid = threadIdx.x;
    const float inv_sqrt_d = rsqrtf(float(idx_dim));
    const QsaTokMeta tm0 = tok_dev[m];
    const uint32_t my_slot = tm0.slot;

    if (M == 1u) {
        if (b_start >= tm0.n_complete || tm0.n_complete <= block_budget) return;
        if (tid == 0u) {
            L.tok_idx[0] = 0u;
            L.nc[0] = tm0.n_complete;
        }
        __syncthreads();
        quant_tile_i8(q_idx_bf16, L, 1u, inv_sqrt_d, tid);
        __syncthreads();
        score_tile_i8(pv, my_slot, qsa_layer_idx, L, 1u, tm0.n_complete, b_start, stride, scores,
                      score_stride, block_budget, tid);
        return;
    }

    // Only the first token of a slot scores that slot's blocks (for all its tokens).
    if (tid == 0u) {
        uint32_t first = 1u;
        for (uint32_t p = 0u; p < m; ++p) {
            if (tok_dev[p].slot == my_slot) {
                first = 0u;
                break;
            }
        }
        s_cnt = first;
    }
    __syncthreads();
    if (s_cnt == 0u) return;

    for (uint32_t match_skip = 0u;; match_skip += bkey::kTile) {
        if (tid == 0u) {
            uint32_t seen = 0u, t_cnt = 0u, mx = 0u, more = 0u;
            for (uint32_t p = m; p < M; ++p) {
                const QsaTokMeta tp = tok_dev[p];
                if (tp.slot != my_slot) continue;
                if (seen < match_skip) {
                    ++seen;
                    continue;
                }
                if (t_cnt == bkey::kTile) {
                    more = 1u;
                    break;
                }
                L.tok_idx[t_cnt] = p;
                L.nc[t_cnt] = tp.n_complete;
                if (tp.n_complete > block_budget && tp.n_complete > mx) mx = tp.n_complete;
                ++t_cnt;
            }
            s_cnt = t_cnt;
            s_max_nc = mx;
            s_has_more = more;
        }
        __syncthreads();
        const uint32_t tile_cnt = s_cnt;
        const uint32_t max_nc = s_max_nc;
        const bool more = (s_has_more != 0u);
        if (tile_cnt > 0u && b_start < max_nc) {
            quant_tile_i8(q_idx_bf16, L, tile_cnt, inv_sqrt_d, tid);
            __syncthreads();
            score_tile_i8(pv, my_slot, qsa_layer_idx, L, tile_cnt, max_nc, b_start, stride,
                          scores, score_stride, block_budget, tid);
        }
        if (!more) break;
        __syncthreads();
    }
}

// Kernel 5-i8 (capture-safe verify spans, qsa_forward_verify_graph). Grid: (gx, B).
__global__ void __launch_bounds__(kBlock) k_qsa_score_blocks_span_dev_i8(
    const uint16_t* __restrict__ q_idx_bf16, QsaPoolView pv, float* __restrict__ scores,
    uint32_t score_stride, const QsaTokMeta* __restrict__ tok_dev,
    const QsaVerifySpan* __restrict__ spans_dev, uint32_t B, uint32_t idx_dim,
    uint32_t block_budget, uint32_t qsa_layer_idx) {
    __shared__ bkey::TileI8 L;
    __shared__ uint32_t s_max_nc;

    const uint32_t s = blockIdx.y;
    const uint32_t b_start = blockIdx.x * kI8BlocksPerWG;
    const uint32_t stride = uint32_t(gridDim.x) * kI8BlocksPerWG;
    if (s >= B || b_start >= score_stride) return;
    const QsaVerifySpan sp = spans_dev[s];
    if (sp.M == 0u) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float inv_sqrt_d = rsqrtf(float(idx_dim));

    for (uint32_t t0 = 0u; t0 < sp.M; t0 += bkey::kTile) {
        const uint32_t tile_m = min(bkey::kTile, sp.M - t0);
        if (t0 != 0u) __syncthreads();
        if (wave == 0u) {
            const uint32_t nc = (lane < tile_m) ? tok_dev[sp.tok_off + t0 + lane].n_complete : 0u;
            if (lane < tile_m) {
                L.tok_idx[lane] = sp.tok_off + t0 + lane;
                L.nc[lane] = nc;
            }
            uint32_t mx = (nc > block_budget) ? nc : 0u;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) mx = max(mx, __shfl_xor(mx, off, 32));
            if (lane == 0u) s_max_nc = mx;
        }
        __syncthreads();
        const uint32_t max_nc = s_max_nc;
        if (b_start < max_nc) {
            quant_tile_i8(q_idx_bf16, L, tile_m, inv_sqrt_d, tid);
            __syncthreads();
            score_tile_i8(pv, sp.slot, qsa_layer_idx, L, tile_m, max_nc, b_start, stride, scores,
                          score_stride, block_budget, tid);
        }
    }
}

inline void check_i8_shape(const QsaConfig& cfg, const QsaPoolView& pool) {
    if (pool.kv_layout.bkey_int8 && (cfg.idx_heads != 4u || cfg.idx_dim != 128u)) {
        throw std::runtime_error("qsa: int8 indexer block keys require idx_heads == 4 && idx_dim == 128");
    }
}

// ---------------------------------------------------------------------------
// Kernel 6: Top-512 radix select on ordered bits of non-negative fp32 scores.
// Digits: [30:20] (2048 bins), [19:10] (1024 bins), [9:0] (1024 bins).
// Parallel wave32+LDS prefix scans, wave-peeled histogram updates,
// single-pass LDS candidate compaction when cnt_hi <= 2048,
// ties broken by LOWEST block index, wave32-shfl bitonic sort.
// Grid: (M), Block: 1024
// ---------------------------------------------------------------------------
constexpr uint32_t kRadixBlock = 1024u;
constexpr uint32_t kMaxLdsCand = 2048u;

__device__ inline void wave_hist_add(uint32_t* hist, bool active, uint32_t bin, uint32_t lane) {
    const uint32_t act_mask = uint32_t(__ballot(active));
    if (act_mask == 0u) return;
    const uint32_t first_lane = uint32_t(__ffs(int(act_mask)) - 1);
    const uint32_t b0 = __shfl(bin, int(first_lane), 32);
    if (uint32_t(__ballot(active && bin != b0)) == 0u) {
        if (lane == first_lane) atomicAdd(&hist[b0], uint32_t(__popc(act_mask)));
        return;
    }
    if (active) atomicAdd(&hist[bin], 1u);
}

template <uint32_t NBINS>
__device__ inline void radix_scan_thresh(const uint32_t* hist, uint32_t* wave_scan,
                                         uint32_t* bcast, uint32_t target, uint32_t tid,
                                         uint32_t wave, uint32_t lane) {
    uint32_t b0 = 0u, b1 = 0u, c0 = 0u, c1 = 0u, pair = 0u;
    if constexpr (NBINS == 2048u) {
        b0 = 2047u - 2u * tid;
        b1 = 2046u - 2u * tid;
        c0 = hist[b0];
        c1 = hist[b1];
        pair = c0 + c1;
    } else {
        b0 = 1023u - tid;
        c0 = hist[b0];
        pair = c0;
    }

    uint32_t w_inc = pair;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up(w_inc, off, 32);
        if (lane >= uint32_t(off)) w_inc += up;
    }
    if (lane == 31u) wave_scan[wave] = w_inc;
    __syncthreads();

    if (wave == 0u) {
        uint32_t ws = wave_scan[lane];
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up(ws, off, 32);
            if (lane >= uint32_t(off)) ws += up;
        }
        wave_scan[lane] = ws;
    }
    __syncthreads();

    const uint32_t w_base = (wave == 0u) ? 0u : wave_scan[wave - 1u];
    const uint32_t inc1 = w_base + w_inc;
    const uint32_t exc0 = inc1 - pair;
    const uint32_t inc0 = exc0 + c0;
    if (exc0 < target && inc1 >= target) {
        if constexpr (NBINS == 2048u) {
            if (inc0 >= target) {
                bcast[0] = b0;
                bcast[1] = exc0;
                bcast[2] = c0;
            } else {
                bcast[0] = b1;
                bcast[1] = inc0;
                bcast[2] = c1;
            }
        } else {
            bcast[0] = b0;
            bcast[1] = exc0;
            bcast[2] = c0;
        }
    }
    __syncthreads();
}

__device__ inline void wave_append_sel(bool take, int32_t val, uint32_t* cnt_lds,
                                       int32_t* out_lds, uint32_t lane, uint32_t lower_mask) {
    const uint32_t m_take = uint32_t(__ballot(take));
    if (m_take != 0u) {
        uint32_t w_off = 0u;
        if (lane == 0u) w_off = atomicAdd(cnt_lds, uint32_t(__popc(m_take)));
        w_off = __shfl(w_off, 0, 32);
        if (take) {
            out_lds[w_off + uint32_t(__popc(m_take & lower_mask))] = val;
        }
    }
}

__device__ inline void wave_append_cand(bool take, uint32_t key20, int32_t idx_val,
                                        uint32_t* cnt_lds, uint32_t* c_key, int32_t* c_idx,
                                        uint32_t lane, uint32_t lower_mask) {
    const uint32_t m_take = uint32_t(__ballot(take));
    if (m_take != 0u) {
        uint32_t w_off = 0u;
        if (lane == 0u) w_off = atomicAdd(cnt_lds, uint32_t(__popc(m_take)));
        w_off = __shfl(w_off, 0, 32);
        if (take) {
            const uint32_t pos = w_off + uint32_t(__popc(m_take & lower_mask));
            c_key[pos] = key20;
            c_idx[pos] = idx_val;
        }
    }
}

__global__ void k_qsa_radix_select(const float* __restrict__ scores, uint32_t M,
                                   uint32_t score_stride,
                                   const uint32_t* __restrict__ n_complete_per_tok,
                                   QsaBatchInline inl, const QsaTokMeta* __restrict__ tok_dev,
                                   bool use_tok_meta, uint32_t block_budget,
                                   int32_t* __restrict__ out_selected_blocks) {
    __shared__ uint32_t hist[kHistBins];        // 8192 B
    __shared__ uint32_t wave_scan[32];          // 128 B
    __shared__ uint32_t bcast[8];               // 32 B
    __shared__ uint32_t wave_gt[32];            // 128 B
    __shared__ uint32_t wave_eq[32];            // 128 B
    __shared__ uint32_t wave_base_gt[32];       // 128 B
    __shared__ uint32_t wave_base_eq[32];       // 128 B
    __shared__ uint32_t wave_quota_eq[32];      // 128 B
    __shared__ uint32_t cand_key[kMaxLdsCand];  // 8192 B
    __shared__ int32_t  cand_idx[kMaxLdsCand];  // 8192 B
    __shared__ int32_t  sel_lds[512];           // 2048 B

    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t tid = threadIdx.x; // 0..1023
    const uint32_t wave = tid >> 5;   // 0..31
    const uint32_t lane = tid & 31u;

    const uint32_t N = use_tok_meta ? get_tok_meta(inl, tok_dev, m).n_complete
                                    : n_complete_per_tok[m];
    int32_t* dst = out_selected_blocks + size_t(m) * block_budget;

    if (N <= block_budget) {
        for (uint32_t i = tid; i < block_budget; i += kRadixBlock) {
            dst[i] = (i < N) ? int32_t(i) : -1;
        }
        return;
    }

    const float* sm = scores + size_t(m) * score_stride;
    const bool vec4_ok = ((reinterpret_cast<uintptr_t>(sm) & 15ull) == 0ull);
    const float4* sm4 = reinterpret_cast<const float4*>(sm);
    const uint32_t n_vec = N >> 2;
    const uint32_t tail_base = n_vec << 2;
    const uint32_t lower_mask = (1u << lane) - 1u;

    // Pass 1: high 11 bits of non-negative fp32 (bits 30..20, key >> 20)
    hist[tid] = 0u;
    hist[tid + 1024u] = 0u;
    if (tid < 8u) bcast[tid] = 0u;
    __syncthreads();

    if (vec4_ok) {
        for (uint32_t base = 0u; base < n_vec; base += kRadixBlock) {
            const uint32_t v = base + tid;
            const bool act = (v < n_vec);
            const float4 f = act ? sm4[v] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            wave_hist_add(hist, act, nonneg_f32_key(f.x) >> 20, lane);
            wave_hist_add(hist, act, nonneg_f32_key(f.y) >> 20, lane);
            wave_hist_add(hist, act, nonneg_f32_key(f.z) >> 20, lane);
            wave_hist_add(hist, act, nonneg_f32_key(f.w) >> 20, lane);
        }
        if ((N & 3u) != 0u) {
            const uint32_t i = tail_base + tid;
            const bool act = (i < N);
            const uint32_t bin = act ? (nonneg_f32_key(sm[i]) >> 20) : 0u;
            wave_hist_add(hist, act, bin, lane);
        }
    } else {
        for (uint32_t base = 0u; base < N; base += kRadixBlock) {
            const uint32_t i = base + tid;
            const bool act = (i < N);
            const uint32_t bin = act ? (nonneg_f32_key(sm[i]) >> 20) : 0u;
            wave_hist_add(hist, act, bin, lane);
        }
    }
    __syncthreads();

    radix_scan_thresh<2048u>(hist, wave_scan, bcast, block_budget, tid, wave, lane);
    const uint32_t b_hi = bcast[0];
    const uint32_t c_above_hi = bcast[1];
    const uint32_t cnt_hi = bcast[2];

    uint32_t thresh = 0u;
    uint32_t total_gt_expect = 0u;
    uint32_t quota_eq = 0u;
    bool collected = false;

    if (cnt_hi <= kMaxLdsCand) {
        // Fast single-pass candidate compaction into LDS
        if (tid == 0u) {
            bcast[4] = 0u; // gt_pos
            bcast[5] = 0u; // cand_pos
        }
        hist[tid] = 0u;
        __syncthreads();

        if (vec4_ok) {
            for (uint32_t base = 0u; base < n_vec; base += kRadixBlock) {
                const uint32_t v = base + tid;
                const bool act = (v < n_vec);
                const uint32_t idx0 = v * 4u;
                const float4 f = act ? sm4[v] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const uint32_t k0 = act ? nonneg_f32_key(f.x) : 0u;
                const uint32_t k1 = act ? nonneg_f32_key(f.y) : 0u;
                const uint32_t k2 = act ? nonneg_f32_key(f.z) : 0u;
                const uint32_t k3 = act ? nonneg_f32_key(f.w) : 0u;
                wave_append_sel(act && ((k0 >> 20) > b_hi), int32_t(idx0), &bcast[4], sel_lds, lane, lower_mask);
                wave_append_sel(act && ((k1 >> 20) > b_hi), int32_t(idx0 + 1u), &bcast[4], sel_lds, lane, lower_mask);
                wave_append_sel(act && ((k2 >> 20) > b_hi), int32_t(idx0 + 2u), &bcast[4], sel_lds, lane, lower_mask);
                wave_append_sel(act && ((k3 >> 20) > b_hi), int32_t(idx0 + 3u), &bcast[4], sel_lds, lane, lower_mask);
                wave_append_cand(act && ((k0 >> 20) == b_hi), k0 & 0xFFFFFu, int32_t(idx0), &bcast[5], cand_key, cand_idx, lane, lower_mask);
                wave_append_cand(act && ((k1 >> 20) == b_hi), k1 & 0xFFFFFu, int32_t(idx0 + 1u), &bcast[5], cand_key, cand_idx, lane, lower_mask);
                wave_append_cand(act && ((k2 >> 20) == b_hi), k2 & 0xFFFFFu, int32_t(idx0 + 2u), &bcast[5], cand_key, cand_idx, lane, lower_mask);
                wave_append_cand(act && ((k3 >> 20) == b_hi), k3 & 0xFFFFFu, int32_t(idx0 + 3u), &bcast[5], cand_key, cand_idx, lane, lower_mask);
            }
            if ((N & 3u) != 0u) {
                const uint32_t i = tail_base + tid;
                const bool act = (i < N);
                const uint32_t k = act ? nonneg_f32_key(sm[i]) : 0u;
                wave_append_sel(act && ((k >> 20) > b_hi), int32_t(i), &bcast[4], sel_lds, lane, lower_mask);
                wave_append_cand(act && ((k >> 20) == b_hi), k & 0xFFFFFu, int32_t(i), &bcast[5], cand_key, cand_idx, lane, lower_mask);
            }
        } else {
            for (uint32_t base = 0u; base < N; base += kRadixBlock) {
                const uint32_t i = base + tid;
                const bool act = (i < N);
                const uint32_t k = act ? nonneg_f32_key(sm[i]) : 0u;
                wave_append_sel(act && ((k >> 20) > b_hi), int32_t(i), &bcast[4], sel_lds, lane, lower_mask);
                wave_append_cand(act && ((k >> 20) == b_hi), k & 0xFFFFFu, int32_t(i), &bcast[5], cand_key, cand_idx, lane, lower_mask);
            }
        }
        __syncthreads();

        // Pass 2 in LDS: bits [19:10]
        for (uint32_t base = 0u; base < cnt_hi; base += kRadixBlock) {
            const uint32_t c = base + tid;
            const bool act = (c < cnt_hi);
            const uint32_t bin = act ? (cand_key[c] >> 10) : 0u;
            wave_hist_add(hist, act, bin, lane);
        }
        __syncthreads();
        radix_scan_thresh<1024u>(hist, wave_scan, bcast, block_budget - c_above_hi, tid, wave, lane);
        const uint32_t b_mid = bcast[0];
        const uint32_t c_above_mid_rel = bcast[1];

        // Pass 3 in LDS: bits [9:0]
        hist[tid] = 0u;
        __syncthreads();
        for (uint32_t base = 0u; base < cnt_hi; base += kRadixBlock) {
            const uint32_t c = base + tid;
            const bool act = (c < cnt_hi);
            const uint32_t k20 = act ? cand_key[c] : 0u;
            const bool match = act && ((k20 >> 10) == b_mid);
            const uint32_t bin = match ? (k20 & 0x3FFu) : 0u;
            wave_hist_add(hist, match, bin, lane);
        }
        __syncthreads();
        radix_scan_thresh<1024u>(hist, wave_scan, bcast,
                                 block_budget - (c_above_hi + c_above_mid_rel), tid, wave, lane);
        const uint32_t b_lo = bcast[0];
        const uint32_t c_above_lo_rel = bcast[1];
        const uint32_t cnt_lo = bcast[2];

        const uint32_t thresh20 = (b_mid << 10) | b_lo;
        thresh = (b_hi << 20) | thresh20;
        total_gt_expect = c_above_hi + c_above_mid_rel + c_above_lo_rel;
        quota_eq = block_budget - total_gt_expect;

        if (cnt_lo == quota_eq) {
            // No boundary tie: take all cand with k20 >= thresh20 directly from LDS!
            for (uint32_t base = 0u; base < cnt_hi; base += kRadixBlock) {
                const uint32_t c = base + tid;
                const bool act = (c < cnt_hi);
                const bool take = act && (cand_key[c] >= thresh20);
                const int32_t cidx = act ? cand_idx[c] : 0;
                wave_append_sel(take, cidx, &bcast[4], sel_lds, lane, lower_mask);
            }
            __syncthreads();
            collected = true;
        } else {
            // Boundary tie inside LDS (cnt_hi <= 2048): avoid Pass 4 global reads!
            const uint32_t k0 = (tid < cnt_hi) ? cand_key[tid] : 0u;
            const int32_t i0 = (tid < cnt_hi) ? cand_idx[tid] : 0;
            const uint32_t k1 = (tid + 1024u < cnt_hi) ? cand_key[tid + 1024u] : 0u;
            const int32_t i1 = (tid + 1024u < cnt_hi) ? cand_idx[tid + 1024u] : 0;
            if (tid == 0u) bcast[5] = 0u;
            __syncthreads();

            wave_append_sel(tid < cnt_hi && k0 > thresh20, i0, &bcast[4], sel_lds, lane,
                            lower_mask);
            wave_append_sel(tid + 1024u < cnt_hi && k1 > thresh20, i1, &bcast[4], sel_lds, lane,
                            lower_mask);

            int32_t* eq_lds = reinterpret_cast<int32_t*>(cand_key);
            wave_append_sel(tid < cnt_hi && k0 == thresh20, i0, &bcast[5], eq_lds, lane,
                            lower_mask);
            wave_append_sel(tid + 1024u < cnt_hi && k1 == thresh20, i1, &bcast[5], eq_lds, lane,
                            lower_mask);
            __syncthreads();

            uint32_t eq_pow2 = 32u;
            while (eq_pow2 < cnt_lo) eq_pow2 <<= 1u;
            for (uint32_t i = cnt_lo + tid; i < eq_pow2; i += kRadixBlock) {
                eq_lds[i] = 0x7FFFFFFF;
            }
            __syncthreads();

            for (uint32_t off = 0u; off < eq_pow2; off += kRadixBlock) {
                const uint32_t idx = off + tid;
                if (idx < eq_pow2) {
                    int32_t v = eq_lds[idx];
                    for (uint32_t size = 2u; size <= 32u; size <<= 1u) {
                        const bool up = (idx & size) == 0u;
                        for (uint32_t stride = size >> 1u; stride > 0u; stride >>= 1u) {
                            const int32_t other = __shfl_xor(v, int(stride), 32);
                            const bool want_min = (up == ((idx & stride) == 0u));
                            v = want_min ? min(v, other) : max(v, other);
                        }
                    }
                    eq_lds[idx] = v;
                }
            }
            __syncthreads();

            for (uint32_t size = 64u; size <= eq_pow2; size <<= 1u) {
                for (uint32_t stride = size >> 1u; stride >= 32u; stride >>= 1u) {
                    for (uint32_t idx = tid; idx < eq_pow2; idx += kRadixBlock) {
                        const uint32_t l = idx ^ stride;
                        if (l > idx) {
                            const bool up = (idx & size) == 0u;
                            const int32_t vi = eq_lds[idx];
                            const int32_t vl = eq_lds[l];
                            if ((up && vi > vl) || (!up && vi < vl)) {
                                eq_lds[idx] = vl;
                                eq_lds[l] = vi;
                            }
                        }
                    }
                    __syncthreads();
                }
                for (uint32_t idx = tid; idx < eq_pow2; idx += kRadixBlock) {
                    const bool up = (idx & size) == 0u;
                    int32_t v = eq_lds[idx];
                    #pragma unroll
                    for (uint32_t stride = 16u; stride > 0u; stride >>= 1u) {
                        const int32_t other = __shfl_xor(v, int(stride), 32);
                        const bool want_min = (up == ((idx & stride) == 0u));
                        v = want_min ? min(v, other) : max(v, other);
                    }
                    eq_lds[idx] = v;
                }
                __syncthreads();
            }

            if (tid < quota_eq) {
                sel_lds[total_gt_expect + tid] = eq_lds[tid];
            }
            __syncthreads();
            collected = true;
        }
    } else {
        // Fallback: cnt_hi > 2048 -> Pass 2 (bits 19..10) + Pass 3 (bits 9..0)
        hist[tid] = 0u;
        __syncthreads();
        if (vec4_ok) {
            for (uint32_t base = 0u; base < n_vec; base += kRadixBlock) {
                const uint32_t v = base + tid;
                const bool act = (v < n_vec);
                const float4 f = act ? sm4[v] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const uint32_t k0 = act ? nonneg_f32_key(f.x) : 0u;
                const uint32_t k1 = act ? nonneg_f32_key(f.y) : 0u;
                const uint32_t k2 = act ? nonneg_f32_key(f.z) : 0u;
                const uint32_t k3 = act ? nonneg_f32_key(f.w) : 0u;
                wave_hist_add(hist, act && ((k0 >> 20) == b_hi), (k0 >> 10) & 0x3FFu, lane);
                wave_hist_add(hist, act && ((k1 >> 20) == b_hi), (k1 >> 10) & 0x3FFu, lane);
                wave_hist_add(hist, act && ((k2 >> 20) == b_hi), (k2 >> 10) & 0x3FFu, lane);
                wave_hist_add(hist, act && ((k3 >> 20) == b_hi), (k3 >> 10) & 0x3FFu, lane);
            }
            if ((N & 3u) != 0u) {
                const uint32_t i = tail_base + tid;
                const bool act = (i < N);
                const uint32_t k = act ? nonneg_f32_key(sm[i]) : 0u;
                wave_hist_add(hist, act && ((k >> 20) == b_hi), (k >> 10) & 0x3FFu, lane);
            }
        } else {
            for (uint32_t base = 0u; base < N; base += kRadixBlock) {
                const uint32_t i = base + tid;
                const bool act = (i < N);
                const uint32_t k = act ? nonneg_f32_key(sm[i]) : 0u;
                wave_hist_add(hist, act && ((k >> 20) == b_hi), (k >> 10) & 0x3FFu, lane);
            }
        }
        __syncthreads();
        radix_scan_thresh<1024u>(hist, wave_scan, bcast, block_budget - c_above_hi, tid, wave, lane);
        const uint32_t b_mid = bcast[0];
        const uint32_t c_above_mid_rel = bcast[1];
        const uint32_t c_above_mid = c_above_hi + c_above_mid_rel;

        // Pass 3: bits [9:0]
        hist[tid] = 0u;
        __syncthreads();
        const uint32_t prefix21 = (b_hi << 10) | b_mid;
        if (vec4_ok) {
            for (uint32_t base = 0u; base < n_vec; base += kRadixBlock) {
                const uint32_t v = base + tid;
                const bool act = (v < n_vec);
                const float4 f = act ? sm4[v] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const uint32_t k0 = act ? nonneg_f32_key(f.x) : 0u;
                const uint32_t k1 = act ? nonneg_f32_key(f.y) : 0u;
                const uint32_t k2 = act ? nonneg_f32_key(f.z) : 0u;
                const uint32_t k3 = act ? nonneg_f32_key(f.w) : 0u;
                wave_hist_add(hist, act && ((k0 >> 10) == prefix21), k0 & 0x3FFu, lane);
                wave_hist_add(hist, act && ((k1 >> 10) == prefix21), k1 & 0x3FFu, lane);
                wave_hist_add(hist, act && ((k2 >> 10) == prefix21), k2 & 0x3FFu, lane);
                wave_hist_add(hist, act && ((k3 >> 10) == prefix21), k3 & 0x3FFu, lane);
            }
            if ((N & 3u) != 0u) {
                const uint32_t i = tail_base + tid;
                const bool act = (i < N);
                const uint32_t k = act ? nonneg_f32_key(sm[i]) : 0u;
                wave_hist_add(hist, act && ((k >> 10) == prefix21), k & 0x3FFu, lane);
            }
        } else {
            for (uint32_t base = 0u; base < N; base += kRadixBlock) {
                const uint32_t i = base + tid;
                const bool act = (i < N);
                const uint32_t k = act ? nonneg_f32_key(sm[i]) : 0u;
                wave_hist_add(hist, act && ((k >> 10) == prefix21), k & 0x3FFu, lane);
            }
        }
        __syncthreads();
        radix_scan_thresh<1024u>(hist, wave_scan, bcast, block_budget - c_above_mid, tid, wave, lane);
        const uint32_t b_lo = bcast[0];
        const uint32_t c_above_lo_rel = bcast[1];
        const uint32_t cnt_lo = bcast[2];

        thresh = (prefix21 << 10) | b_lo;
        total_gt_expect = c_above_mid + c_above_lo_rel;
        quota_eq = block_budget - total_gt_expect;

        if (cnt_lo == quota_eq) {
            // No boundary tie: single pass collecting key >= thresh into sel_lds
            if (tid == 0u) bcast[4] = 0u;
            __syncthreads();
            if (vec4_ok) {
                for (uint32_t base = 0u; base < n_vec; base += kRadixBlock) {
                    const uint32_t v = base + tid;
                    const bool act = (v < n_vec);
                    const uint32_t idx0 = v * 4u;
                    const float4 f = act ? sm4[v] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    wave_append_sel(act && (nonneg_f32_key(f.x) >= thresh), int32_t(idx0), &bcast[4], sel_lds, lane, lower_mask);
                    wave_append_sel(act && (nonneg_f32_key(f.y) >= thresh), int32_t(idx0 + 1u), &bcast[4], sel_lds, lane, lower_mask);
                    wave_append_sel(act && (nonneg_f32_key(f.z) >= thresh), int32_t(idx0 + 2u), &bcast[4], sel_lds, lane, lower_mask);
                    wave_append_sel(act && (nonneg_f32_key(f.w) >= thresh), int32_t(idx0 + 3u), &bcast[4], sel_lds, lane, lower_mask);
                }
                if ((N & 3u) != 0u) {
                    const uint32_t i = tail_base + tid;
                    const bool act = (i < N);
                    const uint32_t k = act ? nonneg_f32_key(sm[i]) : 0u;
                    wave_append_sel(act && (k >= thresh), int32_t(i), &bcast[4], sel_lds, lane, lower_mask);
                }
            } else {
                for (uint32_t base = 0u; base < N; base += kRadixBlock) {
                    const uint32_t i = base + tid;
                    const bool act = (i < N);
                    const uint32_t k = act ? nonneg_f32_key(sm[i]) : 0u;
                    wave_append_sel(act && (k >= thresh), int32_t(i), &bcast[4], sel_lds, lane, lower_mask);
                }
            }
            __syncthreads();
            collected = true;
        }
    }

    if (!collected) {
        // Exact lowest-index tie-breaking Pass 4 across 32 waves in strictly ascending order
        const uint32_t w_chunk = (((N + 31u) / 32u) + 127u) & ~127u;
        const uint32_t w_lo = wave * w_chunk;
        const uint32_t w_hi = min(w_lo + w_chunk, N);

        uint32_t n_gt = 0u, n_eq = 0u;
        uint32_t base = w_lo;
        if (vec4_ok) {
            for (; base + 128u <= w_hi; base += 128u) {
                const float4 f = sm4[(base >> 2) + lane];
                const uint32_t k0 = nonneg_f32_key(f.x);
                const uint32_t k1 = nonneg_f32_key(f.y);
                const uint32_t k2 = nonneg_f32_key(f.z);
                const uint32_t k3 = nonneg_f32_key(f.w);
                n_gt += uint32_t(__popc(uint32_t(__ballot(k0 > thresh)))) +
                        uint32_t(__popc(uint32_t(__ballot(k1 > thresh)))) +
                        uint32_t(__popc(uint32_t(__ballot(k2 > thresh)))) +
                        uint32_t(__popc(uint32_t(__ballot(k3 > thresh))));
                n_eq += uint32_t(__popc(uint32_t(__ballot(k0 == thresh)))) +
                        uint32_t(__popc(uint32_t(__ballot(k1 == thresh)))) +
                        uint32_t(__popc(uint32_t(__ballot(k2 == thresh)))) +
                        uint32_t(__popc(uint32_t(__ballot(k3 == thresh))));
            }
        }
        for (; base < w_hi; base += 32u) {
            const uint32_t i = base + lane;
            const bool valid = (i < w_hi);
            const uint32_t key = valid ? nonneg_f32_key(sm[i]) : 0u;
            n_gt += uint32_t(__popc(uint32_t(__ballot(valid && key > thresh))));
            n_eq += uint32_t(__popc(uint32_t(__ballot(valid && key == thresh))));
        }
        if (lane == 0u) {
            wave_gt[wave] = n_gt;
            wave_eq[wave] = n_eq;
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t bg = 0u, eq_seen = 0u;
            for (uint32_t w = 0u; w < 32u; ++w) {
                wave_base_gt[w] = bg;
                bg += wave_gt[w];
                const uint32_t take = min(wave_eq[w], quota_eq - eq_seen);
                wave_base_eq[w] = eq_seen;
                wave_quota_eq[w] = take;
                eq_seen += take;
            }
            bcast[0] = bg;
        }
        __syncthreads();

        const uint32_t total_gt = bcast[0];
        uint32_t out_gt = wave_base_gt[wave];
        uint32_t out_eq = total_gt + wave_base_eq[wave];
        uint32_t rem_eq = wave_quota_eq[wave];
        uint32_t rem_gt = n_gt;

        if (rem_gt > 0u || rem_eq > 0u) {
            for (uint32_t b4b = w_lo; b4b < w_hi && (rem_gt > 0u || rem_eq > 0u); b4b += 32u) {
                const uint32_t i = b4b + lane;
                const bool valid = (i < w_hi);
                const uint32_t key = valid ? nonneg_f32_key(sm[i]) : 0u;
                const bool is_gt = valid && (key > thresh);
                const bool is_eq = valid && (key == thresh);
                const uint32_t m_gt = uint32_t(__ballot(is_gt));
                const uint32_t m_eq = uint32_t(__ballot(is_eq));
                if (is_gt) {
                    const uint32_t r = uint32_t(__popc(m_gt & lower_mask));
                    sel_lds[out_gt + r] = int32_t(i);
                } else if (is_eq && rem_eq > 0u) {
                    const uint32_t r = uint32_t(__popc(m_eq & lower_mask));
                    if (r < rem_eq) {
                        sel_lds[out_eq + r] = int32_t(i);
                    }
                }
                const uint32_t cnt_gt = uint32_t(__popc(m_gt));
                out_gt += cnt_gt;
                rem_gt -= cnt_gt;
                const uint32_t cnt_eq = uint32_t(__popc(m_eq));
                const uint32_t took = min(cnt_eq, rem_eq);
                out_eq += took;
                rem_eq -= took;
            }
        }
        __syncthreads();
    }

    // Ascending bitonic sort in LDS + wave32 __shfl_xor for stride < 32
    uint32_t n_pow2 = 32u;
    while (n_pow2 < block_budget) n_pow2 <<= 1u;
    if (tid >= block_budget && tid < n_pow2) {
        sel_lds[tid] = 0x7FFFFFFF;
    }
    __syncthreads();

    if (tid < n_pow2) {
        int32_t v = sel_lds[tid];
        for (uint32_t size = 2u; size <= 32u; size <<= 1u) {
            const bool up = (tid & size) == 0u;
            for (uint32_t stride = size >> 1u; stride > 0u; stride >>= 1u) {
                const int32_t other = __shfl_xor(v, int(stride), 32);
                const bool want_min = (up == ((tid & stride) == 0u));
                v = want_min ? min(v, other) : max(v, other);
            }
        }
        sel_lds[tid] = v;
    }
    __syncthreads();

    for (uint32_t size = 64u; size <= n_pow2; size <<= 1u) {
        const bool up = (tid & size) == 0u;
        for (uint32_t stride = size >> 1u; stride >= 32u; stride >>= 1u) {
            if (tid < n_pow2) {
                const uint32_t l = tid ^ stride;
                if (l > tid) {
                    const int32_t vi = sel_lds[tid];
                    const int32_t vl = sel_lds[l];
                    if ((up && vi > vl) || (!up && vi < vl)) {
                        sel_lds[tid] = vl;
                        sel_lds[l] = vi;
                    }
                }
            }
            __syncthreads();
        }
        if (tid < n_pow2) {
            int32_t v = sel_lds[tid];
            #pragma unroll
            for (uint32_t stride = 16u; stride > 0u; stride >>= 1u) {
                const int32_t other = __shfl_xor(v, int(stride), 32);
                const bool want_min = (up == ((tid & stride) == 0u));
                v = want_min ? min(v, other) : max(v, other);
            }
            sel_lds[tid] = v;
        }
        __syncthreads();
    }

    if (tid < block_budget) {
        dst[tid] = sel_lds[tid];
    }
}

// ---------------------------------------------------------------------------
// Kernel 7a: Split-K sparse flash-decode over selected blocks + 0..3 tail tokens.
// Fast path (FAST_256=true): wave-per-token (8 dims/lane, zero barriers in KV
// loop), G_TILE=4 across grid.y, hoisted 4-tok block page ptr, vectorized KV loads.
// Generic fallback (FAST_256=false) for head_dim != 256 || head_dim_v != 256.
// ---------------------------------------------------------------------------
constexpr uint32_t kFlashGTile = 4u;

template <KvType KV, uint32_t G_CAP, bool FAST_256>
__global__ void __launch_bounds__(kBlock) k_qsa_flash_decode_splitk(
    const float* __restrict__ q_normed, QsaPoolView pv,
    const int32_t* __restrict__ selected_blocks, float* __restrict__ partial_out,
    QsaBatchInline inl, const QsaTokMeta* __restrict__ tok_dev, uint32_t M, uint32_t nh,
    uint32_t nkv, uint32_t head_dim, uint32_t head_dim_v, uint32_t block_size,
    uint32_t block_budget, uint32_t qsa_layer_idx, uint32_t n_splits) {
    if constexpr (FAST_256) {
        typedef uint32_t v2u32_a2 __attribute__((ext_vector_type(2), aligned(2)));
        typedef uint32_t v2u32_a4 __attribute__((ext_vector_type(2), aligned(4)));

        __shared__ float merge_m[kFlashGTile][8];
        __shared__ float merge_l[kFlashGTile][8];
        __shared__ float merge_o[8][256];

        const uint32_t G = nh / nkv;
        const uint32_t n_g_tiles = (G + kFlashGTile - 1u) / kFlashGTile;
        const uint32_t m = blockIdx.x;
        const uint32_t kvh = blockIdx.y / n_g_tiles;
        const uint32_t g_tile = blockIdx.y % n_g_tiles;
        const uint32_t sp_id = blockIdx.z;
        if (m >= M || kvh >= nkv || sp_id >= n_splits) return;

        const uint32_t g0 = g_tile * kFlashGTile;
        const uint32_t g_cnt = min(kFlashGTile, G - g0);

        const uint32_t tid = threadIdx.x;
        const uint32_t wave = tid >> 5;
        const uint32_t lane = tid & 31u;
        const uint32_t d0 = lane * 8u;

        const QsaTokMeta meta = get_tok_meta(inl, tok_dev, m);
        const bool dense = (meta.n_complete <= block_budget);
        const uint32_t n_budget_toks = block_budget * block_size;
        const uint32_t S_sel = dense ? uint32_t(meta.pos + 1ull) : (n_budget_toks + meta.tail_len);

        const uint32_t m_splits = min(n_splits, max(1u, (S_sel + 63u) / 64u));
        const uint32_t per_split = (S_sel + m_splits - 1u) / m_splits;
        const uint32_t t_lo = (sp_id < m_splits) ? min(sp_id * per_split, S_sel) : S_sel;
        const uint32_t t_hi = (sp_id < m_splits) ? min(t_lo + per_split, S_sel) : S_sel;

        constexpr uint32_t part_stride = 258u;
        if (t_lo >= t_hi) {
            #pragma unroll
            for (uint32_t g = 0u; g < kFlashGTile; ++g) {
                if (g >= g_cnt) break;
                const uint32_t h = kvh * G + g0 + g;
                float* po = partial_out + ((size_t(m) * nh + h) * n_splits + sp_id) * part_stride;
                po[tid] = 0.0f;
                if (tid == 0u) {
                    po[256u] = -3.4e38f;
                    po[257u] = 0.0f;
                }
            }
            return;
        }

        float q_reg[kFlashGTile][8];
        float acc_w[kFlashGTile][8];
        float m_w[kFlashGTile];
        float l_w[kFlashGTile];
        #pragma unroll
        for (uint32_t g = 0u; g < kFlashGTile; ++g) {
            m_w[g] = -3.4e38f;
            l_w[g] = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                acc_w[g][j] = 0.0f;
                q_reg[g][j] = 0.0f;
            }
        }
        #pragma unroll
        for (uint32_t g = 0u; g < kFlashGTile; ++g) {
            if (g >= g_cnt) break;
            const uint32_t h = kvh * G + g0 + g;
            const float* qh = q_normed + (size_t(m) * nh + h) * 256u + d0;
            const float4 q0 = *reinterpret_cast<const float4*>(qh);
            const float4 q1 = *reinterpret_cast<const float4*>(qh + 4u);
            q_reg[g][0] = q0.x; q_reg[g][1] = q0.y; q_reg[g][2] = q0.z; q_reg[g][3] = q0.w;
            q_reg[g][4] = q1.x; q_reg[g][5] = q1.y; q_reg[g][6] = q1.z; q_reg[g][7] = q1.w;
        }

        constexpr float attn_scale = 0.0625f; // rsqrtf(256.0f)
        const uint64_t k_tok_bytes = pv.kv_layout.k_tok_bytes;
        const uint64_t v_tok_bytes = pv.kv_layout.v_tok_bytes;
        const int32_t* sel_blk =
            dense ? nullptr : (selected_blocks + size_t(m) * block_budget);

        const uint32_t blk_lo = t_lo >> 2;
        const uint32_t blk_hi = (t_hi + 3u) >> 2;

        for (uint32_t blk_iter = blk_lo + wave; blk_iter < blk_hi; blk_iter += 8u) {
            const uint32_t t0 = blk_iter << 2;
            uint64_t tok_base;
            if (dense) {
                tok_base = t0;
            } else if (t0 < n_budget_toks) {
                const int32_t b = sel_blk[blk_iter];
                tok_base = uint64_t(uint32_t(b)) << 2;
            } else {
                tok_base = uint64_t(meta.n_complete) * block_size;
            }

            // HostTiered: the hot copy when resident, the cold block otherwise.
            const uint8_t* k_blk_base = nullptr;
            const uint8_t* v_blk_base = nullptr;
            kv_group_bases(pv, meta.slot, qsa_layer_idx, uint32_t(tok_base >> 2), true,
                           &k_blk_base, &v_blk_base);

            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t t = t0 + u;
                if (t < t_lo || t >= t_hi) continue;

                float alpha_u[kFlashGTile];
                float beta_u[kFlashGTile];

                // Phase K: load + dequant K only, score all g_cnt heads, update online softmax.
                {
                    const uint8_t* k_base = k_blk_base + uint64_t(u) * k_tok_bytes;
                    if constexpr (KV == KvType::BF16) {
                        const uint4 kp = *reinterpret_cast<const uint4*>(
                            reinterpret_cast<const uint16_t*>(k_base) + size_t(kvh) * 256u + d0);
                        #pragma unroll
                        for (uint32_t g = 0u; g < kFlashGTile; ++g) {
                            if (g >= g_cnt) break;
                            float pd = 0.0f;
                            pd += q_reg[g][0] * __uint_as_float((kp.x & 0xFFFFu) << 16);
                            pd += q_reg[g][1] * __uint_as_float(kp.x & 0xFFFF0000u);
                            pd += q_reg[g][2] * __uint_as_float((kp.y & 0xFFFFu) << 16);
                            pd += q_reg[g][3] * __uint_as_float(kp.y & 0xFFFF0000u);
                            pd += q_reg[g][4] * __uint_as_float((kp.z & 0xFFFFu) << 16);
                            pd += q_reg[g][5] * __uint_as_float(kp.z & 0xFFFF0000u);
                            pd += q_reg[g][6] * __uint_as_float((kp.w & 0xFFFFu) << 16);
                            pd += q_reg[g][7] * __uint_as_float(kp.w & 0xFFFF0000u);
                            const float sc = wave_sum(pd) * attn_scale;
                            const float m_old = m_w[g];
                            const float l_old = l_w[g];
                            const float m_new = fmaxf(m_old, sc);
                            const float alpha = (l_old > 0.0f) ? expf(m_old - m_new) : 0.0f;
                            const float beta = expf(sc - m_new);
                            m_w[g] = m_new;
                            l_w[g] = l_old * alpha + beta;
                            alpha_u[g] = alpha;
                            beta_u[g] = beta;
                        }
                    } else {
                        float k_vals[8];
                        if constexpr (KV == KvType::Q8) {
                            const uint32_t qb = lane >> 2;
                            const uint32_t qoff = (lane & 3u) * 8u;
                            const block_q8_0* kb =
                                reinterpret_cast<const block_q8_0*>(k_base) + kvh * 8u;
                            const float kd = fp16_bits_to_f32(kb[qb].d);
                            const v2u32_a2 kq =
                                *reinterpret_cast<const v2u32_a2*>(kb[qb].qs + qoff);
                            #pragma unroll
                            for (int w = 0; w < 2; ++w) {
                                uint32_t kw = kq[w];
                                #pragma unroll
                                for (int b_i = 0; b_i < 4; ++b_i) {
                                    k_vals[w * 4 + b_i] = kd * float(int8_t(kw & 0xFFu));
                                    kw >>= 8;
                                }
                            }
                        } else { // KvType::NVFP4
                            const uint32_t sb = lane >> 3;
                            const uint32_t sub = (lane >> 1) & 3u;
                            const uint32_t shift = (lane & 1u) * 4u;
                            const block_nvfp4* kb =
                                reinterpret_cast<const block_nvfp4*>(k_base) + kvh * 4u;
                            const float kdh = ue4m3_to_f32_half(kb[sb].d[sub]);
                            const v2u32_a4 kpk =
                                *reinterpret_cast<const v2u32_a4*>(kb[sb].qs + sub * 8u);
                            constexpr uint32_t kMagLut = 0xC8643210u;
                            #pragma unroll
                            for (int w = 0; w < 2; ++w) {
                                uint32_t kw = kpk[w] >> shift;
                                #pragma unroll
                                for (int b_i = 0; b_i < 4; ++b_i) {
                                    const uint32_t kn = kw & 0xFu;
                                    const int32_t kmag =
                                        int32_t((kMagLut >> ((kn & 7u) * 4u)) & 0xFu);
                                    k_vals[w * 4 + b_i] = float((kn & 8u) ? -kmag : kmag) * kdh;
                                    kw >>= 8;
                                }
                            }
                        }
                        #pragma unroll
                        for (uint32_t g = 0u; g < kFlashGTile; ++g) {
                            if (g >= g_cnt) break;
                            float pd = 0.0f;
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                pd += q_reg[g][j] * k_vals[j];
                            }
                            const float sc = wave_sum(pd) * attn_scale;
                            const float m_old = m_w[g];
                            const float l_old = l_w[g];
                            const float m_new = fmaxf(m_old, sc);
                            const float alpha = (l_old > 0.0f) ? expf(m_old - m_new) : 0.0f;
                            const float beta = expf(sc - m_new);
                            m_w[g] = m_new;
                            l_w[g] = l_old * alpha + beta;
                            alpha_u[g] = alpha;
                            beta_u[g] = beta;
                        }
                    }
                }

                // Split K/V register lifetimes so V loads/dequant never overlap K_vals.
                __builtin_amdgcn_sched_barrier(0);

                // Phase V: load + dequant V only, update acc_w[0..g_cnt-1].
                {
                    const uint8_t* v_base = v_blk_base + uint64_t(u) * v_tok_bytes;
                    if constexpr (KV == KvType::BF16) {
                        const uint4 vp = *reinterpret_cast<const uint4*>(
                            reinterpret_cast<const uint16_t*>(v_base) + size_t(kvh) * 256u + d0);
                        #pragma unroll
                        for (uint32_t g = 0u; g < kFlashGTile; ++g) {
                            if (g >= g_cnt) break;
                            const float a = alpha_u[g];
                            const float b = beta_u[g];
                            acc_w[g][0] = acc_w[g][0] * a + b * __uint_as_float((vp.x & 0xFFFFu) << 16);
                            acc_w[g][1] = acc_w[g][1] * a + b * __uint_as_float(vp.x & 0xFFFF0000u);
                            acc_w[g][2] = acc_w[g][2] * a + b * __uint_as_float((vp.y & 0xFFFFu) << 16);
                            acc_w[g][3] = acc_w[g][3] * a + b * __uint_as_float(vp.y & 0xFFFF0000u);
                            acc_w[g][4] = acc_w[g][4] * a + b * __uint_as_float((vp.z & 0xFFFFu) << 16);
                            acc_w[g][5] = acc_w[g][5] * a + b * __uint_as_float(vp.z & 0xFFFF0000u);
                            acc_w[g][6] = acc_w[g][6] * a + b * __uint_as_float((vp.w & 0xFFFFu) << 16);
                            acc_w[g][7] = acc_w[g][7] * a + b * __uint_as_float(vp.w & 0xFFFF0000u);
                        }
                    } else {
                        float v_vals[8];
                        if constexpr (KV == KvType::Q8) {
                            const uint32_t qb = lane >> 2;
                            const uint32_t qoff = (lane & 3u) * 8u;
                            const block_q8_0* vb =
                                reinterpret_cast<const block_q8_0*>(v_base) + kvh * 8u;
                            const float vd = fp16_bits_to_f32(vb[qb].d);
                            const v2u32_a2 vq =
                                *reinterpret_cast<const v2u32_a2*>(vb[qb].qs + qoff);
                            #pragma unroll
                            for (int w = 0; w < 2; ++w) {
                                uint32_t vw = vq[w];
                                #pragma unroll
                                for (int b_i = 0; b_i < 4; ++b_i) {
                                    v_vals[w * 4 + b_i] = vd * float(int8_t(vw & 0xFFu));
                                    vw >>= 8;
                                }
                            }
                        } else { // KvType::NVFP4
                            const uint32_t sb = lane >> 3;
                            const uint32_t sub = (lane >> 1) & 3u;
                            const uint32_t shift = (lane & 1u) * 4u;
                            const block_nvfp4* vb =
                                reinterpret_cast<const block_nvfp4*>(v_base) + kvh * 4u;
                            const float vdh = ue4m3_to_f32_half(vb[sb].d[sub]);
                            const v2u32_a4 vpk =
                                *reinterpret_cast<const v2u32_a4*>(vb[sb].qs + sub * 8u);
                            constexpr uint32_t kMagLut = 0xC8643210u;
                            #pragma unroll
                            for (int w = 0; w < 2; ++w) {
                                uint32_t vw = vpk[w] >> shift;
                                #pragma unroll
                                for (int b_i = 0; b_i < 4; ++b_i) {
                                    const uint32_t vn = vw & 0xFu;
                                    const int32_t vmag =
                                        int32_t((kMagLut >> ((vn & 7u) * 4u)) & 0xFu);
                                    v_vals[w * 4 + b_i] = float((vn & 8u) ? -vmag : vmag) * vdh;
                                    vw >>= 8;
                                }
                            }
                        }
                        #pragma unroll
                        for (uint32_t g = 0u; g < kFlashGTile; ++g) {
                            if (g >= g_cnt) break;
                            const float a = alpha_u[g];
                            const float b = beta_u[g];
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                acc_w[g][j] = acc_w[g][j] * a + b * v_vals[j];
                            }
                        }
                    }
                }
            }
        }

        // Single deterministic cross-wave merge at split end (waves 0..7 in order)
        if (lane == 0u) {
            #pragma unroll
            for (uint32_t g = 0u; g < kFlashGTile; ++g) {
                if (g >= g_cnt) break;
                merge_m[g][wave] = m_w[g];
                merge_l[g][wave] = l_w[g];
            }
        }
        #pragma unroll
        for (uint32_t g = 0u; g < kFlashGTile; ++g) {
            if (g >= g_cnt) break;
            if (l_w[g] > 0.0f) {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    merge_o[wave][d0 + j] = acc_w[g][j];
                }
            }
            __syncthreads();

            float m_tot = -3.4e38f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (merge_l[g][w] > 0.0f) m_tot = fmaxf(m_tot, merge_m[g][w]);
            }
            float l_tot = 0.0f;
            float o_tot = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                const float lw = merge_l[g][w];
                if (lw > 0.0f) {
                    const float alpha_w = expf(merge_m[g][w] - m_tot);
                    l_tot += lw * alpha_w;
                    o_tot += merge_o[w][tid] * alpha_w;
                }
            }
            const uint32_t h = kvh * G + g0 + g;
            float* po = partial_out + ((size_t(m) * nh + h) * n_splits + sp_id) * part_stride;
            po[tid] = o_tot;
            if (tid == 0u) {
                po[256u] = m_tot;
                po[257u] = l_tot;
            }
            if (g + 1u < g_cnt) __syncthreads();
        }
        return;
    }

    // Generic scalar fallback (head_dim != 256 || head_dim_v != 256)
    constexpr uint32_t kTileT = 8u;
    __shared__ float wave_dots[kTileT][G_CAP][8];
    __shared__ float alpha_s[G_CAP];
    __shared__ float beta_s[kTileT][G_CAP];
    __shared__ float m_s[G_CAP];
    __shared__ float l_s[G_CAP];

    const uint32_t m = blockIdx.x;
    const uint32_t kvh = blockIdx.y;
    const uint32_t sp_id = blockIdx.z;
    if (m >= M || kvh >= nkv || sp_id >= n_splits) return;

    const uint32_t G = nh / nkv;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d = tid;

    const QsaTokMeta meta = get_tok_meta(inl, tok_dev, m);
    const bool dense = (meta.n_complete <= block_budget);
    const uint32_t n_budget_toks = block_budget * block_size;
    const uint32_t S_sel = dense ? uint32_t(meta.pos + 1ull) : (n_budget_toks + meta.tail_len);

    const uint32_t m_splits = min(n_splits, max(1u, (S_sel + 63u) / 64u));
    const uint32_t per_split = (S_sel + m_splits - 1u) / m_splits;
    const uint32_t t_lo = (sp_id < m_splits) ? min(sp_id * per_split, S_sel) : S_sel;
    const uint32_t t_hi = (sp_id < m_splits) ? min(t_lo + per_split, S_sel) : S_sel;

    const uint32_t part_stride = head_dim_v + 2u;
    if (t_lo >= t_hi) {
        for (uint32_t g = 0; g < G; ++g) {
            const uint32_t h = kvh * G + g;
            float* po = partial_out + ((size_t(m) * nh + h) * n_splits + sp_id) * part_stride;
            if (d < head_dim_v) po[d] = 0.0f;
            if (d == 0u) {
                po[head_dim_v] = -3.4e38f;
                po[head_dim_v + 1u] = 0.0f;
            }
        }
        return;
    }

    float q_reg[G_CAP];
    float acc[G_CAP];
    for (uint32_t g = 0; g < G; ++g) {
        const uint32_t h = kvh * G + g;
        q_reg[g] = (d < head_dim) ? q_normed[(size_t(m) * nh + h) * head_dim + d] : 0.0f;
        acc[g] = 0.0f;
    }
    if (tid < G) {
        m_s[tid] = -3.4e38f;
        l_s[tid] = 0.0f;
    }
    __syncthreads();

    const float attn_scale = rsqrtf(float(head_dim));
    const int32_t* sel_blk =
        dense ? nullptr : (selected_blocks + size_t(m) * block_budget);

    for (uint32_t t_base = t_lo; t_base < t_hi; t_base += kTileT) {
        const uint32_t n_t = min(kTileT, t_hi - t_base);
        float v_reg[kTileT];

        for (uint32_t u = 0; u < n_t; ++u) {
            const uint32_t t = t_base + u;
            uint64_t tok_idx;
            if (dense) {
                tok_idx = t;
            } else if (t < n_budget_toks) {
                const int32_t b = sel_blk[t >> 2];
                tok_idx = (uint64_t(uint32_t(b)) << 2) | (t & 3u);
            } else {
                tok_idx = uint64_t(meta.n_complete) * block_size + (t - n_budget_toks);
            }
            const uint8_t* k_base = nullptr;
            const uint8_t* v_base = nullptr;
            kv_tok_bases(pv, meta.slot, qsa_layer_idx, tok_idx, true, &k_base, &v_base);

            float k_val = 0.0f;
            float v_val = 0.0f;
            if constexpr (KV == KvType::BF16) {
                if (d < head_dim) {
                    const uint16_t* kp =
                        reinterpret_cast<const uint16_t*>(k_base) + size_t(kvh) * head_dim;
                    k_val = embdev::bf16_to_f32(kp[d]);
                }
                if (d < head_dim_v) {
                    const uint16_t* vp =
                        reinterpret_cast<const uint16_t*>(v_base) + size_t(kvh) * head_dim_v;
                    v_val = embdev::bf16_to_f32(vp[d]);
                }
            } else if constexpr (KV == KvType::Q8) {
                if (d < head_dim) {
                    const block_q8_0* kb =
                        reinterpret_cast<const block_q8_0*>(k_base) + kvh * (head_dim / QK8_0);
                    k_val = fp16_bits_to_f32(kb[wave].d) * float(kb[wave].qs[lane]);
                }
                if (d < head_dim_v) {
                    const block_q8_0* vb =
                        reinterpret_cast<const block_q8_0*>(v_base) + kvh * (head_dim_v / QK8_0);
                    v_val = fp16_bits_to_f32(vb[wave].d) * float(vb[wave].qs[lane]);
                }
            } else { // KvType::NVFP4
                const uint32_t sb = d >> 6;
                const uint32_t sub = (d >> 4) & 3u;
                const uint32_t e = d & 15u;
                if (d < head_dim) {
                    const block_nvfp4* kb =
                        reinterpret_cast<const block_nvfp4*>(k_base) + kvh * (head_dim / QK_NVFP4);
                    const float dh = ue4m3_to_f32_half(kb[sb].d[sub]);
                    const uint8_t pk = kb[sb].qs[sub * 8u + (e & 7u)];
                    const uint32_t nib = (e < 8u) ? (pk & 0xFu) : (pk >> 4);
                    k_val = k_fp4_val(nib) * dh;
                }
                if (d < head_dim_v) {
                    const block_nvfp4* vb =
                        reinterpret_cast<const block_nvfp4*>(v_base) +
                        kvh * (head_dim_v / QK_NVFP4);
                    const float dh = ue4m3_to_f32_half(vb[sb].d[sub]);
                    const uint8_t pk = vb[sb].qs[sub * 8u + (e & 7u)];
                    const uint32_t nib = (e < 8u) ? (pk & 0xFu) : (pk >> 4);
                    v_val = k_fp4_val(nib) * dh;
                }
            }
            v_reg[u] = v_val;
            for (uint32_t g = 0; g < G; ++g) {
                const float wsum = wave_sum(q_reg[g] * k_val);
                if (lane == 0u) wave_dots[u][g][wave] = wsum;
            }
        }
        __syncthreads();

        if (tid < G) {
            const uint32_t g = tid;
            float sc[kTileT];
            float tile_max = m_s[g];
            for (uint32_t u = 0; u < n_t; ++u) {
                float dot = 0.0f;
                for (uint32_t w = 0; w < 8u; ++w) dot += wave_dots[u][g][w];
                sc[u] = dot * attn_scale;
                tile_max = fmaxf(tile_max, sc[u]);
            }
            const float l_old = l_s[g];
            const float alpha = (l_old > 0.0f) ? expf(m_s[g] - tile_max) : 0.0f;
            float l_new = l_old * alpha;
            for (uint32_t u = 0; u < n_t; ++u) {
                const float b_u = expf(sc[u] - tile_max);
                beta_s[u][g] = b_u;
                l_new += b_u;
            }
            alpha_s[g] = alpha;
            m_s[g] = tile_max;
            l_s[g] = l_new;
        }
        __syncthreads();

        for (uint32_t g = 0; g < G; ++g) {
            float a = acc[g] * alpha_s[g];
            for (uint32_t u = 0; u < n_t; ++u) {
                a += beta_s[u][g] * v_reg[u];
            }
            acc[g] = a;
        }
        __syncthreads();
    }

    for (uint32_t g = 0; g < G; ++g) {
        const uint32_t h = kvh * G + g;
        float* po = partial_out + ((size_t(m) * nh + h) * n_splits + sp_id) * part_stride;
        if (d < head_dim_v) po[d] = acc[g];
        if (d == 0u) {
            po[head_dim_v] = m_s[g];
            po[head_dim_v + 1u] = l_s[g];
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 7b: Deterministic split-K reduce + sigmoid(gate) -> out[M][nh * head_dim_v]
// Wave 0 computes all n_splits <= 32 softmax weights & l_tot once in LDS;
// all 256 threads accumulate po[d] * w_lds[s] without redundant expf/m_s/l_s loads.
// Grid: (M, nh), Block: 256
// ---------------------------------------------------------------------------
__global__ void k_qsa_splitk_reduce(const float* __restrict__ partial_out,
                                    const float* __restrict__ qg, float* __restrict__ out,
                                    uint32_t M, uint32_t nh, uint32_t head_dim,
                                    uint32_t head_dim_v, uint32_t n_splits) {
    __shared__ float w_lds[kMaxFlashSplits];
    __shared__ float inv_l_s;

    const uint32_t m = blockIdx.x;
    const uint32_t h = blockIdx.y;
    if (m >= M || h >= nh) return;
    const uint32_t d = threadIdx.x;

    const uint32_t part_stride = head_dim_v + 2u;
    const float* po_base = partial_out + (size_t(m) * nh + h) * n_splits * part_stride;

    if (d < 32u) {
        const bool act = (d < n_splits);
        const float l_s = act ? po_base[d * part_stride + head_dim_v + 1u] : 0.0f;
        const float m_s = (l_s > 0.0f) ? po_base[d * part_stride + head_dim_v] : -3.4e38f;
        const float m_max = wave_max(m_s);
        const float w_s = (l_s > 0.0f) ? expf(m_s - m_max) : 0.0f;
        if (act) w_lds[d] = w_s;
        const float l_term = l_s * w_s;
        float l_tot = 0.0f;
        for (uint32_t s = 0u; s < n_splits; ++s) {
            const float lt = __shfl(l_term, int(s), 32);
            if (d == 0u) l_tot += lt;
        }
        if (d == 0u) {
            inv_l_s = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        }
    }
    __syncthreads();

    if (d >= head_dim_v) return;

    float o_sum = 0.0f;
    #pragma unroll 4
    for (uint32_t s = 0u; s < n_splits; ++s) {
        const float w_s = w_lds[s];
        if (w_s > 0.0f) {
            o_sum += po_base[s * part_stride + d] * w_s;
        }
    }

    const float o_norm = o_sum * inv_l_s;
    const float gate = qg[(size_t(m) * nh + h) * (2u * head_dim) + head_dim + d];
    out[(size_t(m) * nh + h) * head_dim_v + d] = o_norm * embdev::sigmoid_f32(gate);
}

// ---------------------------------------------------------------------------
// Kernel 8a: HostTiered hot-cache planner — one WG per slot, static grid.
// Builds the union of the blocks this step needs, then thread 0 walks them in
// ascending block-id order and hands each cold one a hot slot from the
// deterministic clock hand, protecting (in this order) the blocks selected in
// this step, the sink prefix and the recent window. Writes hot_dir/hot_owner/
// hot_clock and the (block, hot_slot) miss list. Grid: (n_slots), Block: 256,
// LDS: (max_blocks + 31) / 32 words + hot_blocks entries (32 KiB at 512K ctx).
//
// The residency gather runs on the whole workgroup and the serial walk then
// only touches LDS: a single-thread walk of 512 dependent *global* directory
// reads measured 100+ us/layer, which would dominate the entire step.
// ---------------------------------------------------------------------------
constexpr uint32_t kHotSlotBits = 13;      // hot slot packed next to the block id
constexpr uint32_t kHotSlotNone = 0x1FFFu; // "not resident"; 13 bits <-> < 8191 hot slots

__global__ void __launch_bounds__(kBlock) k_qsa_cache_plan(
    QsaPoolView pv, const QsaTokMeta* __restrict__ tok_dev, uint32_t M,
    const int32_t* __restrict__ selected_blocks, uint32_t block_budget, uint32_t qsa_layer_idx,
    uint32_t n_slots) {
    extern __shared__ uint32_t s_ent[]; // [n_words] bitmap, [hot] pack, [hot] owners
    constexpr uint32_t kMaxProtSlots = 64u;
    constexpr uint32_t kProtHotWords = 256u; // 1 bit per hot slot (up to 8192 hot slots)
    __shared__ uint32_t s_off[kBlock];
    __shared__ uint32_t s_prot_slot[kMaxProtSlots];
    __shared__ uint32_t s_prot_base[kMaxProtSlots];
    __shared__ uint32_t s_prot_max_nc[kMaxProtSlots];
    __shared__ uint32_t s_n_prot_slots;
    __shared__ uint32_t s_evict_p0[kProtHotWords];
    __shared__ uint32_t s_evict_p1[kProtHotWords];
    const bool shared = pv.host_shared_pool;
    const uint32_t s = blockIdx.x;
    if (!pv.host_tiered) return;
    if (shared) {
        if (s != 0u) return;
    } else {
        if (s >= n_slots) return;
    }
    const uint32_t tid = threadIdx.x;
    // Hoist every QsaPoolView field first: `pv` lives in the kernarg segment,
    // and a global store through hot_dir/hot_owner makes the compiler reload it
    // (it may alias), which costs a dependent L2 load per loop iteration.
    const uint32_t max_blocks = pv.bkey_max_blocks;
    const uint32_t hot = pv.hot_blocks;
    const uint32_t sink = pv.sink_blocks;
    const uint32_t recent = pv.recent_blocks;
    const uint32_t cap = pv.promote_capacity;
    if (max_blocks == 0u || hot == 0u) return;
    const uint32_t n_words = (max_blocks + 31u) >> 5;
    const uint64_t ls = shared ? uint64_t(qsa_layer_idx) : ht_ls(pv, s, qsa_layer_idx);
    int32_t* __restrict__ dir = pv.hot_dir + ls * max_blocks;
    int32_t* __restrict__ owner = pv.hot_owner + ls * hot;
    uint32_t* clock_p = pv.hot_clock + ls;
    int32_t* __restrict__ miss = pv.promote_miss + size_t(s) * cap * 2;
    int32_t* count_p = pv.promote_count + s;
    if (hot > (kProtHotWords << 5u)) {
        if (tid == 0u) *count_p = 0;
        return;
    }
    uint32_t* s_bits = s_ent;
    uint32_t* s_pack = s_ent + n_words;
    int32_t* s_own = reinterpret_cast<int32_t*>(s_ent + n_words + hot);

    for (uint32_t i = tid; i < n_words; i += blockDim.x) s_bits[i] = 0u;
    // Mirror hot_owner in LDS and heal orphaned hot slots (whose hot_dir was
    // invalidated by rollback/free_slot/relocation) in parallel so they are
    // reclaimed first and can never clobber a re-promoted block's directory.
    for (uint32_t i = tid; i < hot; i += blockDim.x) {
        int32_t o = owner[i];
        if (o >= 0) {
            if (uint32_t(o) >= max_blocks || dir[uint32_t(o)] != int32_t(i)) {
                o = -1;
                owner[i] = -1;
            }
        }
        s_own[i] = o;
    }
    if (tid == 0u) s_n_prot_slots = 0u;
    __syncthreads();

    // 1. Union of every block this step will touch (shared: all active slots
    //    in global block coordinates; legacy: slot s in local coordinates).
    uint32_t max_nc = 0u;
    for (uint32_t m = 0u; m < M; ++m) {
        const QsaTokMeta tm = tok_dev[m];
        if (!shared && tm.slot != s) continue;
        if (tm.slot >= n_slots) continue;
        const uint32_t base = shared ? pv.span_start[tm.slot] : 0u;
        if (!shared && tm.n_complete > max_nc) max_nc = tm.n_complete;
        if (tm.n_complete <= block_budget) {
            // dense: the kernel reads blocks [0 .. dense_hi] directly (skip empty tail block when tail_len == 0)
            const uint32_t dense_hi =
                (tm.tail_len > 0u) ? tm.n_complete : (tm.n_complete > 0u ? tm.n_complete - 1u : 0u);
            for (uint32_t b = tid; b <= dense_hi; b += blockDim.x) {
                const uint32_t gb = base + b;
                if (gb < max_blocks) {
                    atomicOr(&s_bits[gb >> 5], 1u << (gb & 31u));
                }
            }
        } else {
            const int32_t* sel = selected_blocks + size_t(m) * block_budget;
            for (uint32_t r = tid; r < block_budget; r += blockDim.x) {
                const int32_t b = sel[r];
                if (b >= 0) {
                    const uint32_t gb = base + uint32_t(b);
                    if (gb < max_blocks) {
                        atomicOr(&s_bits[gb >> 5], 1u << (gb & 31u));
                    }
                }
            }
            // the open block (tail of the current position), if partially filled
            if (tm.tail_len > 0u && tid == 0u) {
                const uint32_t gb = base + tm.n_complete;
                if (gb < max_blocks) {
                    atomicOr(&s_bits[gb >> 5], 1u << (gb & 31u));
                }
            }
        }
    }
    if (tid == 0u) {
        if (shared) {
            uint32_t n_act = 0u;
            for (uint32_t m = 0u; m < M; ++m) {
                const QsaTokMeta tm = tok_dev[m];
                if (tm.slot >= n_slots) continue;
                uint32_t idx = n_act;
                for (uint32_t k = 0u; k < n_act; ++k) {
                    if (s_prot_slot[k] == tm.slot) {
                        idx = k;
                        break;
                    }
                }
                if (idx < n_act) {
                    if (tm.n_complete > s_prot_max_nc[idx]) s_prot_max_nc[idx] = tm.n_complete;
                } else if (n_act < kMaxProtSlots) {
                    s_prot_slot[n_act] = tm.slot;
                    s_prot_base[n_act] = pv.span_start[tm.slot];
                    s_prot_max_nc[n_act] = tm.n_complete;
                    ++n_act;
                }
            }
            s_n_prot_slots = n_act;
        } else {
            s_prot_base[0] = 0u;
            s_prot_max_nc[0] = max_nc;
            s_n_prot_slots = 1u;
        }
    }
    __syncthreads();

    // 2. Ordinal of each set bit (contiguous word chunk per thread + scan), so
    //    the pack array below is in ascending block order.
    const uint32_t chunk = (n_words + blockDim.x - 1u) / blockDim.x;
    const uint32_t w0 = tid * chunk;
    const uint32_t w1 = min(w0 + chunk, n_words);
    uint32_t cnt = 0;
    for (uint32_t w = w0; w < w1; ++w) cnt += uint32_t(__popc(s_bits[w]));
    s_off[tid] = cnt;
    __syncthreads();
    for (uint32_t off = 1u; off < blockDim.x; off <<= 1u) {
        const uint32_t v = (tid >= off) ? s_off[tid - off] : 0u;
        __syncthreads();
        if (tid >= off) s_off[tid] += v;
        __syncthreads();
    }
    const uint32_t needed = s_off[blockDim.x - 1u];

    if (needed > hot || needed == 0u) {
        // The step's working set does not fit: promote nothing and let the
        // decode kernels read the cold store (same bytes, PCIe speed).
        if (tid == 0u) *count_p = 0;
        return;
    }

    // 3a. Ascending block list (256-thread parallel extraction using Step 2's s_off).
    {
        uint32_t out_pos = (tid == 0u) ? 0u : s_off[tid - 1u];
        for (uint32_t w = w0; w < w1; ++w) {
            uint32_t word = s_bits[w];
            while (word != 0u) {
                const uint32_t bit = uint32_t(__ffs(int(word)) - 1u);
                word &= word - 1u;
                s_pack[out_pos++] = (w << 5u) + bit;
            }
        }
    }
    __syncthreads();

    // 3b. Residency gather on the whole workgroup (independent loads).
    for (uint32_t i = tid; i < needed; i += blockDim.x) {
        const uint32_t b = s_pack[i];
        const int32_t hs = dir[b];
        s_pack[i] = (b << kHotSlotBits) | ((hs < 0) ? kHotSlotNone : uint32_t(hs));
    }
    // 3c. Parallel cooperative eviction bitmaps (`s_evict_p0` = free or !sel && !prot,
    //     `s_evict_p1` = free or !sel) built via Wave32 __ballot (O(hot / 256)).
    const uint32_t n_hot_words = (hot + 31u) >> 5u;
    const uint32_t n_act = s_n_prot_slots;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    uint32_t p0_wave_cnt = 0u;
    for (uint32_t base = 0u; base < hot; base += kBlock) {
        const uint32_t i = base + tid;
        bool p0 = false;
        bool p1 = false;
        if (i < hot) {
            const int32_t own = s_own[i];
            if (own < 0) {
                p0 = true;
                p1 = true;
            } else {
                const uint32_t uown = uint32_t(own);
                const bool sel = ((s_bits[uown >> 5u] >> (uown & 31u)) & 1u) != 0u;
                if (!sel) {
                    p1 = true;
                    bool prot = false;
                    for (uint32_t k = 0u; k < n_act; ++k) {
                        const uint32_t pbase = s_prot_base[k];
                        const uint32_t nc = s_prot_max_nc[k];
                        const uint32_t recent_lo = (nc > recent) ? (nc - recent) : 0u;
                        if ((uown >= pbase && uown < pbase + sink) ||
                            (uown >= pbase + recent_lo && uown <= pbase + nc)) {
                            prot = true;
                            break;
                        }
                    }
                    p0 = !prot;
                }
            }
        }
        const uint32_t m0 = uint32_t(__ballot(p0));
        const uint32_t m1 = uint32_t(__ballot(p1));
        const uint32_t widx = (base >> 5u) + wave;
        if (lane == 0u && widx < n_hot_words) {
            s_evict_p0[widx] = m0;
            s_evict_p1[widx] = m1;
            p0_wave_cnt += uint32_t(__popc(m0));
        }
    }
    if (lane == 0u) s_off[wave] = p0_wave_cnt;
    __syncthreads();
    if (tid != 0u) return;

    // 4. Deterministic victim extraction in ascending block order via __ffs over
    //    `s_evict_p0` (pass 0) / `s_evict_p1` (pass 1), bit-exact with clock scan.
    uint32_t p0_rem = 0u;
    for (uint32_t w = 0u; w < 8u; ++w) p0_rem += s_off[w];

    auto find_victim = [&](const uint32_t* bm, uint32_t start, uint32_t& out_pick,
                           uint32_t& out_steps) -> bool {
        const uint32_t w0_h = start >> 5u;
        const uint32_t b0_h = start & 31u;
        const uint32_t tail = bm[w0_h] & (~0u << b0_h);
        if (tail != 0u) {
            const uint32_t bit = uint32_t(__ffs(int(tail)) - 1u);
            out_pick = (w0_h << 5u) + bit;
            out_steps = out_pick - start;
            return true;
        }
        for (uint32_t w = w0_h + 1u; w < n_hot_words; ++w) {
            const uint32_t word = bm[w];
            if (word != 0u) {
                const uint32_t bit = uint32_t(__ffs(int(word)) - 1u);
                out_pick = (w << 5u) + bit;
                out_steps = out_pick - start;
                return true;
            }
        }
        for (uint32_t w = 0u; w < w0_h; ++w) {
            const uint32_t word = bm[w];
            if (word != 0u) {
                const uint32_t bit = uint32_t(__ffs(int(word)) - 1u);
                out_pick = (w << 5u) + bit;
                out_steps = (hot - start) + out_pick;
                return true;
            }
        }
        if (b0_h > 0u) {
            const uint32_t head = bm[w0_h] & ((1u << b0_h) - 1u);
            if (head != 0u) {
                const uint32_t bit = uint32_t(__ffs(int(head)) - 1u);
                out_pick = (w0_h << 5u) + bit;
                out_steps = (hot - start) + out_pick;
                return true;
            }
        }
        return false;
    };

    uint32_t clock = *clock_p;
    uint32_t n_miss = 0;

    for (uint32_t i = 0u; i < needed; ++i) {
        const uint32_t pk = s_pack[i];
        const uint32_t b = pk >> kHotSlotBits;
        if ((pk & kHotSlotNone) != kHotSlotNone) continue; // already resident
        if (n_miss >= cap) break; // keep remaining misses cold so dir never aliases uncopied slots
        uint32_t pick = hot;
        uint32_t steps = 0u;
        if (p0_rem > 0u && find_victim(s_evict_p0, clock % hot, pick, steps)) {
            clock += steps + 1u;
            --p0_rem;
        } else {
            clock += hot;
            if (find_victim(s_evict_p1, clock % hot, pick, steps)) {
                clock += steps + 1u;
            } else {
                clock += hot;
            }
        }
        if (pick >= hot) break;
        const uint32_t pw = pick >> 5u;
        const uint32_t pm = ~(1u << (pick & 31u));
        s_evict_p0[pw] &= pm;
        s_evict_p1[pw] &= pm;
        const int32_t old_own = s_own[pick];
        if (old_own >= 0 && dir[uint32_t(old_own)] == int32_t(pick)) {
            dir[uint32_t(old_own)] = -1;
        }
        s_own[pick] = int32_t(b);
        owner[pick] = int32_t(b);
        dir[b] = int32_t(pick);
        miss[2u * n_miss] = int32_t(b);
        miss[2u * n_miss + 1u] = int32_t(pick);
        ++n_miss;
    }
    *clock_p = clock;
    *count_p = int32_t(n_miss);
}

// ---------------------------------------------------------------------------
// Kernel 8b: HostTiered hot-cache promote — 64 WGs cooperatively burst the
// missed cold blocks (mapped non-coherent host RAM) into their VRAM hot slots
// with 16 B vector loads. Grid: (64), Block: 256.
// ---------------------------------------------------------------------------
__global__ void k_qsa_cache_promote(QsaPoolView pv, uint32_t qsa_layer_idx, uint32_t n_slots) {
    if (!pv.host_tiered || pv.kv_block_bytes == 0ull) return;
    const uint32_t n_vec = uint32_t(pv.kv_block_bytes >> 4);
    if (pv.host_shared_pool) {
        const int32_t n = pv.promote_count[0];
        if (n <= 0) return;
        const int32_t* miss = pv.promote_miss;
        const uint64_t cold_layer_off = uint64_t(qsa_layer_idx) * pv.bkey_max_blocks;
        const uint64_t hot_layer_off = uint64_t(qsa_layer_idx) * pv.hot_blocks;
        for (int32_t j = int32_t(blockIdx.x); j < n; j += int32_t(gridDim.x)) {
            const uint32_t gblk = uint32_t(miss[2 * j]);
            const uint32_t hs = uint32_t(miss[2 * j + 1]);
            // __restrict__ is load-bearing: without it the compiler must assume
            // the VRAM store may alias the host-RAM load and serialises the
            // (independent) 16 B transactions, collapsing the zero-copy burst.
            const uint4* __restrict__ src = reinterpret_cast<const uint4*>(
                pv.cold_kv + (cold_layer_off + gblk) * pv.kv_block_bytes);
            uint4* __restrict__ dst = reinterpret_cast<uint4*>(
                pv.hot_cache + (hot_layer_off + hs) * pv.kv_block_bytes);
            for (uint32_t i = threadIdx.x; i < n_vec; i += blockDim.x) dst[i] = src[i];
        }
        return;
    }
    for (uint32_t s = 0; s < n_slots; ++s) {
        const int32_t n = pv.promote_count[s];
        if (n <= 0) continue;
        const int32_t* miss = pv.promote_miss + size_t(s) * pv.promote_capacity * 2;
        for (int32_t j = int32_t(blockIdx.x); j < n; j += int32_t(gridDim.x)) {
            const uint32_t b = uint32_t(miss[2 * j]);
            const uint32_t hs = uint32_t(miss[2 * j + 1]);
            // __restrict__ is load-bearing: without it the compiler must assume
            // the VRAM store may alias the host-RAM load and serialises the
            // (independent) 16 B transactions, collapsing the zero-copy burst.
            const uint4* __restrict__ src =
                reinterpret_cast<const uint4*>(ht_cold_block(pv, s, qsa_layer_idx, b));
            uint4* __restrict__ dst =
                reinterpret_cast<uint4*>(ht_hot_block(pv, s, qsa_layer_idx, hs));
            for (uint32_t i = threadIdx.x; i < n_vec; i += blockDim.x) dst[i] = src[i];
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 8: Rollback — invalidate dead block keys in retained partial page
// and rebuild open-block buffer from snapshot + spec_idx.
// Grid: 1, Block: 128
// ---------------------------------------------------------------------------
__global__ void k_qsa_rollback_layer(QsaPoolView pv, uint32_t slot, uint32_t qsa_layer_idx,
                                     uint32_t idx_heads, uint32_t idx_dim, uint32_t block_size,
                                     uint64_t pos_commit, uint64_t new_pos,
                                     const uint16_t* __restrict__ open_keys_snap_layer,
                                     const float* __restrict__ spec_idx, uint32_t spec_M) {
    const uint32_t tid = threadIdx.x;
    const uint32_t page_tokens = pv.kv_layout.page_tokens;

    // 1. Invalidate any dead block keys >= new_pos / block_size in retained partial page
    if (new_pos > 0ull && (new_pos % page_tokens) != 0ull) {
        const uint32_t page_idx = uint32_t((new_pos - 1ull) / page_tokens);
        const uint64_t valid_blocks = new_pos / block_size;
        const uint32_t first_dead_blk = uint32_t(valid_blocks % pv.kv_layout.blocks_per_page);
        if (uint32_t(valid_blocks / pv.kv_layout.blocks_per_page) == page_idx) {
            uint8_t* page = pv.host_tiered ? nullptr : get_page_ptr(pv, slot, page_idx);
            const uint64_t blk_hi = uint64_t(page_idx + 1u) * pv.kv_layout.blocks_per_page;
            for (uint32_t b = first_dead_blk; b < pv.kv_layout.blocks_per_page; ++b) {
                const uint64_t abs_blk = uint64_t(page_idx) * pv.kv_layout.blocks_per_page + b;
                uint8_t* bk;
                if (pv.host_tiered) {
                    const uint64_t gblk = ht_gblk(pv, slot, abs_blk);
                    if (abs_blk >= blk_hi || gblk >= pv.bkey_max_blocks) continue;
                    bk = ht_bkey_ptr(pv, slot, qsa_layer_idx, abs_blk);
                } else {
                    bk = page + page_bkey_off(pv.kv_layout, qsa_layer_idx, b);
                }
                // Zero the whole record (bf16 keys, or int8 codes + scale): score 0.
                const uint32_t rec_words = pv.kv_layout.bkey_rec_bytes >> 2;
                if (tid < rec_words) reinterpret_cast<uint32_t*>(bk)[tid] = 0u;
            }
        }
    }

    // 2. Rebuild open_keys[qsa_layer_idx][0 .. block_size - 2]
    if (tid < idx_dim) {
        const uint32_t rem = uint32_t(new_pos % block_size);
        const uint64_t open_base = new_pos - rem;
        for (uint32_t j = 0; j < block_size - 1u; ++j) {
            uint16_t* dst = get_open_key_ptr(pv, slot, qsa_layer_idx, j, block_size, idx_dim);
            if (j < rem) {
                const uint64_t p_j = open_base + j;
                if (p_j < pos_commit) {
                    const uint16_t* src = open_keys_snap_layer
                        ? (open_keys_snap_layer + size_t(j) * idx_dim)
                        : get_mtp_open_key_ptr(pv, slot, qsa_layer_idx, j, block_size, idx_dim);
                    dst[tid] = src[tid];
                } else if (spec_idx != nullptr) {
                    const uint64_t m = p_j - pos_commit;
                    if (m < spec_M) {
                        const float raw_f =
                            spec_idx[m * (idx_heads + 1u) * idx_dim +
                                     size_t(idx_heads) * idx_dim + tid];
                        dst[tid] = f32_to_bf16(raw_f);
                    }
                }
            } else {
                dst[tid] = 0u;
            }
        }
    }

    // 3. Update slot position in SlotStates
    if (tid == 0u) {
        int64_t* pos_ptr = reinterpret_cast<int64_t*>(
            pv.slot_states_base + uint64_t(slot) * pv.slot_stride_bytes + pv.position_off);
        *pos_ptr = int64_t(new_pos);
    }
}

inline size_t align_up(size_t x, size_t a) { return (x + a - 1u) & ~(a - 1u); }

void validate_config(const QsaConfig& cfg) {
    if (cfg.nh == 0 || cfg.nkv == 0 || (cfg.nh % cfg.nkv) != 0) {
        throw std::runtime_error("qsa: invalid nh / nkv");
    }
    const uint32_t G = cfg.nh / cfg.nkv;
    if (G > 16u) throw std::runtime_error("qsa: GQA ratio > 16 unsupported");
    if (cfg.head_dim == 0 || cfg.head_dim > 256u || cfg.head_dim_v == 0 || cfg.head_dim_v > 256u) {
        throw std::runtime_error("qsa: head_dim must be in 1..256");
    }
    if (cfg.rope_dims > cfg.head_dim || cfg.rope_dims > cfg.idx_dim || (cfg.rope_dims % 2u) != 0u ||
        cfg.rope_dims > 128u) {
        throw std::runtime_error("qsa: invalid rope_dims");
    }
    if (cfg.idx_heads == 0 || cfg.idx_dim == 0 || cfg.idx_dim > 128u || cfg.block_size != 4u) {
        throw std::runtime_error("qsa: invalid indexer dims (block_size must be 4, idx_dim <= 128)");
    }
    if (cfg.block_budget == 0 || cfg.block_budget > 512u) {
        throw std::runtime_error("qsa: block_budget must be in 1..512");
    }
    if (cfg.qsa_layer_idx >= cfg.n_qsa_layers) {
        throw std::runtime_error("qsa: qsa_layer_idx out of range");
    }
}

template <KvType KV>
void launch_kv_append(hipStream_t st, const float* k, const float* v, const float* k_norm,
                      const QsaPoolView& pv, const QsaBatchInline& inl, const QsaTokMeta* tok_dev,
                      uint32_t M, const QsaConfig& cfg) {
    EMBER_QSA_LAUNCH(k_qsa_prep_kv_append<KV>, dim3(M, cfg.nkv), dim3(kBlock), 0, st, k, v,
                     k_norm, pv, inl, tok_dev, M, cfg.nkv, cfg.head_dim, cfg.head_dim_v,
                     cfg.rope_dims, cfg.rope_theta, cfg.rms_eps, cfg.qsa_layer_idx);
}

template <KvType KV, bool DO_BLK_KEYS = true>
void launch_prep_fused(hipStream_t st, const float* qg, const float* k, const float* v,
                       const float* idx, const QsaNormWeights& weights, const QsaPoolView& pv,
                       const QsaTokMeta* tok_dev, float* q_normed, uint16_t* q_idx_bf16,
                       uint32_t M, const QsaConfig& cfg) {
    const uint32_t total_bx = cfg.nh + cfg.nkv + cfg.idx_heads + (DO_BLK_KEYS ? 1u : 0u);
    EMBER_QSA_LAUNCH((k_qsa_prep_fused<KV, DO_BLK_KEYS>), dim3(total_bx, M), dim3(kBlock), 0, st,
                     qg, k, v, idx, weights.q_norm, weights.k_norm, weights.idx_q_norm,
                     weights.idx_k_norm, pv, tok_dev, q_normed, q_idx_bf16, M, cfg.nh, cfg.nkv,
                     cfg.head_dim, cfg.head_dim_v, cfg.idx_heads, cfg.idx_dim, cfg.block_size,
                     cfg.rope_dims, cfg.rope_theta, cfg.rms_eps, cfg.qsa_layer_idx,
                     cfg.mrope_sec[1], cfg.mrope_sec[2]);
}

inline uint32_t flash_dynamic_n_splits(uint32_t M, const QsaConfig& cfg) {
    const uint32_t n_g_tiles =
        (cfg.head_dim == 256u && cfg.head_dim_v == 256u)
            ? ((cfg.nh / cfg.nkv + kFlashGTile - 1u) / kFlashGTile)
            : 1u;
    const uint32_t base_wgs = std::max(1u, M * cfg.nkv * n_g_tiles);
    const uint32_t by_m = std::max(1u, kMaxFlashSplits / std::max(M, 1u));
    const uint32_t by_wgs = (128u + base_wgs - 1u) / base_wgs;
    return std::clamp(std::max(by_m, by_wgs), 1u, kMaxFlashSplits);
}

template <KvType KV, uint32_t G_CAP>
void launch_flash_splitk(hipStream_t st, const float* q_normed, const QsaPoolView& pv,
                         const int32_t* selected_blocks, float* partial_out,
                         const QsaBatchInline& inl, const QsaTokMeta* tok_dev, uint32_t M,
                         const QsaConfig& cfg, uint32_t n_splits) {
    if (cfg.head_dim == 256u && cfg.head_dim_v == 256u) {
        const uint32_t G = cfg.nh / cfg.nkv;
        const uint32_t n_g_tiles = (G + kFlashGTile - 1u) / kFlashGTile;
        const uint32_t gz =
            embdev::rdna4_wave_pad_dim(n_splits, uint64_t(M) * (cfg.nkv * n_g_tiles), kBlock);
        EMBER_QSA_LAUNCH((k_qsa_flash_decode_splitk<KV, 4u, true>),
                         dim3(M, cfg.nkv * n_g_tiles, gz), dim3(kBlock), 0, st, q_normed, pv,
                         selected_blocks, partial_out, inl, tok_dev, M, cfg.nh, cfg.nkv,
                         cfg.head_dim, cfg.head_dim_v, cfg.block_size, cfg.block_budget,
                         cfg.qsa_layer_idx, n_splits);
    } else {
        const uint32_t gz = embdev::rdna4_wave_pad_dim(n_splits, uint64_t(M) * cfg.nkv, kBlock);
        EMBER_QSA_LAUNCH((k_qsa_flash_decode_splitk<KV, G_CAP, false>),
                         dim3(M, cfg.nkv, gz), dim3(kBlock), 0, st, q_normed, pv,
                         selected_blocks, partial_out, inl, tok_dev, M, cfg.nh, cfg.nkv,
                         cfg.head_dim, cfg.head_dim_v, cfg.block_size, cfg.block_budget,
                         cfg.qsa_layer_idx, n_splits);
    }
}

template <KvType KV>
void launch_flash_splitk_kv(hipStream_t st, const float* q_normed, const QsaPoolView& pv,
                            const int32_t* selected_blocks, float* partial_out,
                            const QsaBatchInline& inl, const QsaTokMeta* tok_dev, uint32_t M,
                            const QsaConfig& cfg, uint32_t n_splits) {
    if (cfg.head_dim == 256u && cfg.head_dim_v == 256u) {
        launch_flash_splitk<KV, 4u>(st, q_normed, pv, selected_blocks, partial_out, inl, tok_dev, M,
                                    cfg, n_splits);
        return;
    }
    const uint32_t G = cfg.nh / cfg.nkv;
    if (G <= 8u) {
        launch_flash_splitk<KV, 8u>(st, q_normed, pv, selected_blocks, partial_out, inl, tok_dev,
                                    M, cfg, n_splits);
    } else if (G <= 12u) {
        launch_flash_splitk<KV, 12u>(st, q_normed, pv, selected_blocks, partial_out, inl, tok_dev,
                                     M, cfg, n_splits);
    } else {
        launch_flash_splitk<KV, 16u>(st, q_normed, pv, selected_blocks, partial_out, inl, tok_dev,
                                     M, cfg, n_splits);
    }
}

} // namespace

size_t qsa_workspace_bytes(const QsaConfig& cfg, uint32_t max_M, uint64_t max_ctx_tokens) {
    validate_config(cfg);
    const uint64_t max_blocks = (max_ctx_tokens + cfg.block_size - 1u) / cfg.block_size;
    size_t off = 0;
    off = align_up(off + size_t(max_M) * cfg.nh * cfg.head_dim * sizeof(float), 256); // q_normed
    off = align_up(off + size_t(max_M) * cfg.idx_heads * cfg.idx_dim * sizeof(uint16_t), 256); // q_idx_bf16
    off = align_up(off + size_t(max_M) * cfg.block_budget * sizeof(int32_t), 256); // selected_blocks
    off = align_up(off + size_t(max_M) * cfg.nh * kMaxFlashSplits * (cfg.head_dim_v + 2u) * sizeof(float), 256); // partial_out
    off = align_up(off + size_t(max_M) * max_blocks * sizeof(float), 256); // idx_scores
    off = align_up(off + size_t(max_M) * sizeof(QsaBlkJob), 256); // block finalize jobs (<= max_M)
    off = align_up(off + size_t(max_M) * sizeof(QsaTokMeta), 256); // optional tok_meta
    off = align_up(off + size_t(max_M) * sizeof(QsaSpanDev), 256); // optional span_meta
    return off;
}

uint32_t qsa_block_bucket(uint32_t max_n_complete, uint32_t max_blocks_cap) {
    static constexpr uint32_t kBuckets[] = {
        512u, 2048u, 8192u, 32768u, 65536u, 131072u
    };
    const uint32_t need = std::max(max_n_complete, 1u);
    uint32_t bucket = 0u;
    for (uint32_t b : kBuckets) {
        if (need <= b) {
            bucket = b;
            break;
        }
    }
    if (bucket == 0u) {
        bucket = 131072u;
        while (bucket < need && bucket < 0x80000000u) bucket <<= 1u;
        if (bucket < need) bucket = need;
    }
    if (max_blocks_cap > 0u) {
        if (max_blocks_cap < need) {
            throw std::runtime_error("qsa_block_bucket: max_n_complete exceeds max_blocks_cap");
        }
        bucket = std::min(bucket, max_blocks_cap);
    }
    return bucket;
}

void qsa_forward(rt::Device& d, rt::StreamHandle s, const QsaConfig& cfg,
                 const QsaPoolView& pool, const QsaSlotSpan* slots, uint32_t n_slots,
                 const QsaNormWeights& weights, const float* qg, const float* k, const float* v,
                 const float* idx, float* out, void* workspace, size_t workspace_bytes,
                 const QsaDebugOut* dbg, bool mtp_verify) {
    (void)d;
    validate_config(cfg);
    if (n_slots == 0 || slots == nullptr) {
        throw std::runtime_error("qsa_forward: zero slots");
    }
    if (!weights.q_norm || !weights.k_norm || !weights.idx_q_norm || !weights.idx_k_norm) {
        throw std::runtime_error("qsa_forward: null norm weights");
    }
    if (mtp_verify && pool.mtp_open_keys_off == 0) {
        throw std::runtime_error("qsa_forward: mtp_open_keys_off not initialized in QsaPoolView");
    }

    uint32_t M_total = 0;
    uint32_t max_n_complete = 0;
    uint32_t max_sel_tokens = 0;
    std::vector<QsaTokMeta> tok_vec;
    std::vector<QsaSpanDev> span_vec;
    std::vector<QsaBlkJob> blk_jobs;
    span_vec.reserve(n_slots);

    for (uint32_t si = 0; si < n_slots; ++si) {
        const QsaSlotSpan& sp = slots[si];
        if (sp.M == 0) throw std::runtime_error("qsa_forward: slot span has M == 0");
        if (sp.slot >= pool.n_slots) throw std::runtime_error("qsa_forward: bad slot id");

        const uint32_t tok_off = M_total;
        uint32_t slot_max_nc = 0;
        for (uint32_t u = 0; u < sp.M; ++u) {
            const uint64_t pos = sp.pos_start + u;
            const uint32_t nc = uint32_t((pos + 1ull) / cfg.block_size);
            const uint32_t tl = uint32_t((pos + 1ull) % cfg.block_size);
            QsaTokMeta tm{};
            tm.slot = sp.slot;
            tm.slot_idx = si;
            tm.pos = pos;
            tm.n_complete = nc;
            tm.tail_len = tl;
            tm.rope_delta = sp.rope_delta;
            tok_vec.push_back(tm);
            slot_max_nc = std::max(slot_max_nc, nc);
            max_n_complete = std::max(max_n_complete, nc);
            const uint32_t sel_t = (nc <= cfg.block_budget)
                ? uint32_t(pos + 1ull)
                : (cfg.block_budget * cfg.block_size + tl);
            max_sel_tokens = std::max(max_sel_tokens, sel_t);
        }
        span_vec.push_back(QsaSpanDev{sp.slot, sp.pos_start, sp.M, tok_off, slot_max_nc});

        const uint64_t b_first = sp.pos_start / cfg.block_size;
        const uint64_t b_end = (sp.pos_start + sp.M) / cfg.block_size;
        for (uint64_t b = b_first; b < b_end; ++b) {
            const uint64_t blk_start = b * cfg.block_size;
            int64_t pt, ph, pw;
            if (blk_start < sp.pos_start && sp.has_open_blk_pos) {
                pt = sp.open_blk_pos[0];
                ph = sp.open_blk_pos[1];
                pw = sp.open_blk_pos[2];
            } else {
                pt = ph = pw = int64_t(blk_start) + sp.rope_delta;
            }
            blk_jobs.push_back(QsaBlkJob{sp.slot, sp.pos_start, tok_off, b, pt, ph, pw});
        }
        M_total += sp.M;
    }

    const uint64_t max_pos = [&]() {
        uint64_t mx = 0;
        for (const auto& t : tok_vec) mx = std::max<uint64_t>(mx, t.pos + 1ull);
        return mx;
    }();
    const size_t needed_ws = qsa_workspace_bytes(cfg, M_total, std::max<uint64_t>(max_pos, 1ull));
    if (workspace == nullptr || workspace_bytes < needed_ws) {
        throw std::runtime_error("qsa_forward: insufficient workspace");
    }

    uint8_t* ws = static_cast<uint8_t*>(workspace);
    size_t off = 0;
    auto alloc_ws = [&](size_t bytes) -> void* {
        void* p = ws + off;
        off = align_up(off + bytes, 256);
        return p;
    };

    auto* q_normed = static_cast<float*>(
        alloc_ws(size_t(M_total) * cfg.nh * cfg.head_dim * sizeof(float)));
    auto* q_idx_bf16 = static_cast<uint16_t*>(
        alloc_ws(size_t(M_total) * cfg.idx_heads * cfg.idx_dim * sizeof(uint16_t)));
    auto* selected_blocks =
        static_cast<int32_t*>(alloc_ws(size_t(M_total) * cfg.block_budget * sizeof(int32_t)));
    auto* partial_out = static_cast<float*>(
        alloc_ws(size_t(M_total) * cfg.nh * kMaxFlashSplits * (cfg.head_dim_v + 2u) *
                 sizeof(float)));
    auto* idx_scores = static_cast<float*>(
        alloc_ws(size_t(M_total) * std::max<uint32_t>(max_n_complete, 1u) * sizeof(float)));
    auto* blk_jobs_dev =
        static_cast<QsaBlkJob*>(alloc_ws(std::max<size_t>(blk_jobs.size(), 1u) * sizeof(QsaBlkJob)));
    auto* tok_meta_dev_buf =
        static_cast<QsaTokMeta*>(alloc_ws(size_t(M_total) * sizeof(QsaTokMeta)));
    auto* span_dev_buf =
        static_cast<QsaSpanDev*>(alloc_ws(size_t(n_slots) * sizeof(QsaSpanDev)));

    const hipStream_t st = static_cast<hipStream_t>(s);

    QsaBatchInline inl{};
    const QsaTokMeta* tok_dev = nullptr;
    const QsaSpanDev* span_dev = nullptr;
    if (M_total <= kMaxInlineTokens && n_slots <= kMaxInlineSlots) {
        std::memcpy(inl.tok, tok_vec.data(), M_total * sizeof(QsaTokMeta));
        std::memcpy(inl.span, span_vec.data(), n_slots * sizeof(QsaSpanDev));
    } else {
        EMBER_QSA_CHECK(hipMemcpyAsync(tok_meta_dev_buf, tok_vec.data(),
                                       M_total * sizeof(QsaTokMeta), hipMemcpyHostToDevice, st));
        EMBER_QSA_CHECK(hipMemcpyAsync(span_dev_buf, span_vec.data(),
                                       n_slots * sizeof(QsaSpanDev), hipMemcpyHostToDevice, st));
        tok_dev = tok_meta_dev_buf;
        span_dev = span_dev_buf;
    }
    // HostTiered promotion needs the token meta in device memory even for the
    // inline batch (this path may H2D; the captured graph path never does).
    if (pool.host_tiered && tok_dev == nullptr) {
        EMBER_QSA_CHECK(hipMemcpyAsync(tok_meta_dev_buf, tok_vec.data(),
                                       M_total * sizeof(QsaTokMeta), hipMemcpyHostToDevice, st));
        tok_dev = tok_meta_dev_buf;
    }

    // 1. Q norm + RoPE
    EMBER_QSA_LAUNCH(k_qsa_prep_q, dim3(M_total, cfg.nh), dim3(kBlock), 0, st, qg,
                     weights.q_norm, q_normed, inl, tok_dev, M_total, cfg.nh, cfg.head_dim,
                     cfg.rope_dims, cfg.rope_theta, cfg.rms_eps);

    // 2. K norm + RoPE + KV append (K & V)
    switch (cfg.kv_type) {
    case KvType::BF16:
        launch_kv_append<KvType::BF16>(st, k, v, weights.k_norm, pool, inl, tok_dev, M_total, cfg);
        break;
    case KvType::Q8:
        launch_kv_append<KvType::Q8>(st, k, v, weights.k_norm, pool, inl, tok_dev, M_total, cfg);
        break;
    case KvType::NVFP4:
        launch_kv_append<KvType::NVFP4>(st, k, v, weights.k_norm, pool, inl, tok_dev, M_total, cfg);
        break;
    }

    // 3. q_idx norm + RoPE
    EMBER_QSA_LAUNCH(k_qsa_prep_idx_q, dim3(M_total, cfg.idx_heads), dim3(128u), 0, st, idx,
                     weights.idx_q_norm, q_idx_bf16, inl, tok_dev, M_total, cfg.idx_heads,
                     cfg.idx_dim, cfg.rope_dims, cfg.rope_theta, cfg.rms_eps);

    // 4a. Finalise completed indexer blocks (reads open_keys before step 4b updates it)
    if (!blk_jobs.empty()) {
        EMBER_QSA_CHECK(hipMemcpyAsync(blk_jobs_dev, blk_jobs.data(),
                                       blk_jobs.size() * sizeof(QsaBlkJob),
                                       hipMemcpyHostToDevice, st));
        EMBER_QSA_LAUNCH(k_qsa_finalize_blocks, dim3(uint32_t(blk_jobs.size())), dim3(128u), 0, st,
                         idx, weights.idx_k_norm, pool, blk_jobs_dev, uint32_t(blk_jobs.size()),
                         cfg.idx_heads, cfg.idx_dim, cfg.block_size, cfg.rope_dims, cfg.rope_theta,
                         cfg.rms_eps, cfg.qsa_layer_idx, cfg.mrope_sec[1], cfg.mrope_sec[2]);
    }

    // 4b. Update open-block raw keys buffer for each active slot (snapshotting to
    // mtp_open_keys_off beforehand when mtp_verify == true).
    EMBER_QSA_LAUNCH(k_qsa_update_open_keys, dim3(n_slots), dim3(128u), 0, st, idx, pool, inl,
                     span_dev, n_slots, cfg.idx_heads, cfg.idx_dim, cfg.block_size,
                     cfg.qsa_layer_idx, mtp_verify);

    // 5 & 6. Indexer block scoring + top-512 radix select (when sparse or dbg requested)
    const bool need_score =
        (max_n_complete > cfg.block_budget) ||
        (dbg != nullptr && dbg->force_score_always && max_n_complete > 0u);
    if (dbg && dbg->scores && dbg->score_stride < max_n_complete) {
        throw std::runtime_error("qsa_forward: dbg->score_stride < max_n_complete");
    }
    float* score_dst = (dbg && dbg->scores) ? dbg->scores : idx_scores;
    const uint32_t score_stride =
        (dbg && dbg->scores) ? dbg->score_stride : max_n_complete;

    if (need_score) {
        if (pool.kv_layout.bkey_int8) {
            check_i8_shape(cfg, pool);
            const uint32_t n_blk_tiles = (max_n_complete + kI8BlocksPerWG - 1u) / kI8BlocksPerWG;
            EMBER_QSA_LAUNCH(k_qsa_score_blocks_i8, dim3(n_blk_tiles, n_slots), dim3(kBlock), 0,
                             st, q_idx_bf16, pool, score_dst, score_stride, inl, span_dev,
                             tok_dev, n_slots, cfg.idx_dim, cfg.qsa_layer_idx);
        } else {
            const uint32_t n_blk_tiles = (max_n_complete + 7u) / 8u;
            const size_t q_lds_bytes =
                size_t(16u) * cfg.idx_heads * cfg.idx_dim * sizeof(uint16_t);
            EMBER_QSA_LAUNCH(k_qsa_score_blocks, dim3(n_blk_tiles, n_slots), dim3(kBlock),
                             q_lds_bytes, st, q_idx_bf16, pool, score_dst, score_stride, inl,
                             span_dev, tok_dev, n_slots, cfg.idx_heads, cfg.idx_dim,
                             cfg.qsa_layer_idx);
        }

        int32_t* sel_dst = (dbg && dbg->selected_blocks) ? dbg->selected_blocks : selected_blocks;
        EMBER_QSA_LAUNCH(k_qsa_radix_select, dim3(M_total), dim3(kRadixBlock), 0, st, score_dst,
                         M_total, score_stride, nullptr, inl, tok_dev, true, cfg.block_budget,
                         sel_dst);
        if (dbg && dbg->selected_blocks && sel_dst != selected_blocks) {
            EMBER_QSA_CHECK(hipMemcpyAsync(selected_blocks, sel_dst,
                                           size_t(M_total) * cfg.block_budget * sizeof(int32_t),
                                           hipMemcpyDeviceToDevice, st));
        }
    } else if (dbg && dbg->selected_blocks) {
        EMBER_QSA_LAUNCH(k_qsa_radix_select, dim3(M_total), dim3(kRadixBlock), 0, st, score_dst,
                         M_total, score_stride, nullptr, inl, tok_dev, true, cfg.block_budget,
                         dbg->selected_blocks);
    }

    // 6b. HostTiered: plan + promote the hot cache for this step (no-op for
    // VramOnly). Runs after the select so every block the attention will read
    // is either already hot or copied in now, on the compute stream.
    if (pool.host_tiered) {
        qsa_cache_promote(d, s, cfg, pool, tok_dev, M_total, selected_blocks);
    }

    // 7. Split-K sparse flash-decode + deterministic reduce * sigmoid(gate)
    const uint32_t split_cap =
        (n_slots == M_total) ? flash_dynamic_n_splits(M_total, cfg) : kMaxFlashSplits;
    uint32_t n_splits = (max_sel_tokens + 63u) / 64u;
    if (n_splits == 0u) n_splits = 1u;
    if (n_splits > split_cap) n_splits = split_cap;

    switch (cfg.kv_type) {
    case KvType::BF16:
        launch_flash_splitk_kv<KvType::BF16>(st, q_normed, pool, selected_blocks, partial_out, inl,
                                             tok_dev, M_total, cfg, n_splits);
        break;
    case KvType::Q8:
        launch_flash_splitk_kv<KvType::Q8>(st, q_normed, pool, selected_blocks, partial_out, inl,
                                           tok_dev, M_total, cfg, n_splits);
        break;
    case KvType::NVFP4:
        launch_flash_splitk_kv<KvType::NVFP4>(st, q_normed, pool, selected_blocks, partial_out,
                                              inl, tok_dev, M_total, cfg, n_splits);
        break;
    }

    EMBER_QSA_LAUNCH(k_qsa_splitk_reduce, dim3(M_total, cfg.nh), dim3(kBlock), 0, st, partial_out,
                     qg, out, M_total, cfg.nh, cfg.head_dim, cfg.head_dim_v, n_splits);
}

void qsa_forward_graph(rt::Device& d, rt::StreamHandle s, const QsaConfig& cfg,
                       const QsaPoolView& pool, const QsaTokMeta* tok_dev, uint32_t M,
                       bool is_sparse, uint32_t block_bucket, const QsaNormWeights& weights,
                       const float* qg, const float* k, const float* v, const float* idx,
                       float* out, void* workspace, size_t workspace_bytes) {
    (void)d;
    validate_config(cfg);
    if (M == 0 || tok_dev == nullptr) {
        throw std::runtime_error("qsa_forward_graph: zero M or null tok_dev");
    }
    if (!weights.q_norm || !weights.k_norm || !weights.idx_q_norm || !weights.idx_k_norm) {
        throw std::runtime_error("qsa_forward_graph: null norm weights");
    }
    if (is_sparse && block_bucket == 0u) {
        throw std::runtime_error("qsa_forward_graph: sparse mode requires block_bucket > 0");
    }

    const uint64_t ws_ctx_tokens = is_sparse ? uint64_t(block_bucket) * cfg.block_size : 1ull;
    const size_t needed_ws = qsa_workspace_bytes(cfg, M, ws_ctx_tokens);
    if (workspace == nullptr || workspace_bytes < needed_ws) {
        throw std::runtime_error("qsa_forward_graph: insufficient workspace");
    }

    uint8_t* ws = static_cast<uint8_t*>(workspace);
    size_t off = 0;
    auto alloc_ws = [&](size_t bytes) -> void* {
        void* p = ws + off;
        off = align_up(off + bytes, 256);
        return p;
    };

    auto* q_normed = static_cast<float*>(
        alloc_ws(size_t(M) * cfg.nh * cfg.head_dim * sizeof(float)));
    auto* q_idx_bf16 = static_cast<uint16_t*>(
        alloc_ws(size_t(M) * cfg.idx_heads * cfg.idx_dim * sizeof(uint16_t)));
    auto* selected_blocks =
        static_cast<int32_t*>(alloc_ws(size_t(M) * cfg.block_budget * sizeof(int32_t)));
    auto* partial_out = static_cast<float*>(
        alloc_ws(size_t(M) * cfg.nh * kMaxFlashSplits * (cfg.head_dim_v + 2u) *
                 sizeof(float)));
    auto* idx_scores = static_cast<float*>(
        alloc_ws(size_t(M) * std::max<uint32_t>(is_sparse ? block_bucket : 1u, 1u) *
                 sizeof(float)));

    const hipStream_t st = static_cast<hipStream_t>(s);
    const QsaBatchInline empty_inl{};

    static const bool qsa_prof_env = []() {
        const char* e = std::getenv("EMBER_PROFILE_QSA");
        return e && e[0] != '\0' && std::strcmp(e, "0") != 0;
    }();
    bool qsa_prof = qsa_prof_env;
    if (qsa_prof) {
        hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(st, &cap_st) == hipSuccess &&
            cap_st != hipStreamCaptureStatusNone) {
            qsa_prof = false;
        }
    }
    hipEvent_t pev[6]{};
    auto rec = [&](int idx) {
        if (qsa_prof) (void)hipEventRecord(pev[idx], st);
    };
    if (qsa_prof) {
        for (int i = 0; i < 6; ++i) (void)hipEventCreate(&pev[i]);
    }
    rec(0);

    // 1-4 fused: Q norm+RoPE, K norm+RoPE+KV append, q_idx norm+RoPE, finalize/open_keys
    switch (cfg.kv_type) {
    case KvType::BF16:
        launch_prep_fused<KvType::BF16>(st, qg, k, v, idx, weights, pool, tok_dev, q_normed,
                                        q_idx_bf16, M, cfg);
        break;
    case KvType::Q8:
        launch_prep_fused<KvType::Q8>(st, qg, k, v, idx, weights, pool, tok_dev, q_normed,
                                      q_idx_bf16, M, cfg);
        break;
    case KvType::NVFP4:
        launch_prep_fused<KvType::NVFP4>(st, qg, k, v, idx, weights, pool, tok_dev, q_normed,
                                         q_idx_bf16, M, cfg);
        break;
    }
    rec(1);

    // 5 & 6. Indexer block scoring + top-k radix select (when sparse)
    if (is_sparse) {
        if (pool.kv_layout.bkey_int8) {
            check_i8_shape(cfg, pool);
            const uint32_t n_blk_tiles = std::min<uint32_t>(
                (block_bucket + kI8BlocksPerWG - 1u) / kI8BlocksPerWG, 4096u);
            const uint32_t gx = embdev::rdna4_wave_pad_x(n_blk_tiles, M, kBlock);
            EMBER_QSA_LAUNCH(k_qsa_score_blocks_dev_i8, dim3(gx, M), dim3(kBlock), 0, st,
                             q_idx_bf16, pool, idx_scores, block_bucket, tok_dev, M, cfg.idx_dim,
                             cfg.block_budget, cfg.qsa_layer_idx);
        } else {
            const uint32_t n_blk_tiles = std::min<uint32_t>((block_bucket + 7u) / 8u, 4096u);
            const uint32_t gx = embdev::rdna4_wave_pad_x(n_blk_tiles, M, kBlock);
            const size_t score_smem =
                (M > 1u && cfg.idx_heads == 4u && cfg.idx_dim == 128u)
                    ? size_t(std::min(M, kScoreTokTile)) * cfg.idx_heads * cfg.idx_dim *
                          sizeof(uint16_t)
                    : 0u;
            EMBER_QSA_LAUNCH(k_qsa_score_blocks_dev, dim3(gx, M), dim3(kBlock), score_smem, st,
                             q_idx_bf16, pool, idx_scores, block_bucket, tok_dev, M, cfg.idx_heads,
                             cfg.idx_dim, cfg.block_budget, cfg.qsa_layer_idx);
        }
        rec(2);

        EMBER_QSA_LAUNCH(k_qsa_radix_select, dim3(M), dim3(kRadixBlock), 0, st, idx_scores, M,
                         block_bucket, nullptr, empty_inl, tok_dev, true, cfg.block_budget,
                         selected_blocks);
        rec(3);
    } else {
        rec(2);
        rec(3);
    }

    // 6b. HostTiered hot-cache plan + promote (static grids, capture-safe).
    if (pool.host_tiered) {
        qsa_cache_promote(d, s, cfg, pool, tok_dev, M, selected_blocks);
    }

    // 7. Split-K sparse flash-decode + deterministic reduce * sigmoid(gate)
    const uint32_t n_splits = flash_dynamic_n_splits(M, cfg);
    switch (cfg.kv_type) {
    case KvType::BF16:
        launch_flash_splitk_kv<KvType::BF16>(st, q_normed, pool, selected_blocks, partial_out,
                                             empty_inl, tok_dev, M, cfg, n_splits);
        break;
    case KvType::Q8:
        launch_flash_splitk_kv<KvType::Q8>(st, q_normed, pool, selected_blocks, partial_out,
                                           empty_inl, tok_dev, M, cfg, n_splits);
        break;
    case KvType::NVFP4:
        launch_flash_splitk_kv<KvType::NVFP4>(st, q_normed, pool, selected_blocks, partial_out,
                                              empty_inl, tok_dev, M, cfg, n_splits);
        break;
    }
    rec(4);

    EMBER_QSA_LAUNCH(k_qsa_splitk_reduce, dim3(M, cfg.nh), dim3(kBlock), 0, st, partial_out, qg,
                     out, M, cfg.nh, cfg.head_dim, cfg.head_dim_v, n_splits);
    rec(5);

    if (qsa_prof) {
        (void)hipEventSynchronize(pev[5]);
        static const char* kSNames[5] = {
            "prep_fused", "score_blks", "radix_select", "flash_splitk", "splitk_reduce"
        };
        float tot = 0.0f;
        std::fprintf(stderr, "[qsa-prof] M=%u sparse=%d bucket=%u kv=%d |", M, int(is_sparse),
                     block_bucket, int(cfg.kv_type));
        for (int i = 0; i < 5; ++i) {
            float ms = 0.0f;
            (void)hipEventElapsedTime(&ms, pev[i], pev[i + 1]);
            tot += ms * 1000.0f;
            std::fprintf(stderr, " %s=%.1f", kSNames[i], ms * 1000.0f);
        }
        std::fprintf(stderr, " | sum=%.1f us\n", tot);
        for (int i = 0; i < 6; ++i) (void)hipEventDestroy(pev[i]);
    }
}

void qsa_forward_verify_graph(rt::Device& d, rt::StreamHandle s, const QsaConfig& cfg,
                              const QsaPoolView& pool, const QsaTokMeta* tok_dev,
                              const QsaVerifySpan* spans_dev, uint32_t B, uint32_t M_total,
                              bool is_sparse, uint32_t block_bucket, const QsaNormWeights& weights,
                              const float* qg, const float* k, const float* v, const float* idx,
                              float* out, void* workspace, size_t workspace_bytes) {
    (void)d;
    validate_config(cfg);
    if (B == 0 || M_total == 0 || tok_dev == nullptr || spans_dev == nullptr) {
        throw std::runtime_error("qsa_forward_verify_graph: zero B/M or null meta pointer");
    }
    if (!weights.q_norm || !weights.k_norm || !weights.idx_q_norm || !weights.idx_k_norm) {
        throw std::runtime_error("qsa_forward_verify_graph: null norm weights");
    }
    if (is_sparse && block_bucket == 0u) {
        throw std::runtime_error("qsa_forward_verify_graph: sparse mode requires block_bucket > 0");
    }

    const uint64_t ws_ctx_tokens = is_sparse ? uint64_t(block_bucket) * cfg.block_size : 1ull;
    const size_t needed_ws = qsa_workspace_bytes(cfg, M_total, ws_ctx_tokens);
    if (workspace == nullptr || workspace_bytes < needed_ws) {
        throw std::runtime_error("qsa_forward_verify_graph: insufficient workspace");
    }

    uint8_t* ws = static_cast<uint8_t*>(workspace);
    size_t off = 0;
    auto alloc_ws = [&](size_t bytes) -> void* {
        void* p = ws + off;
        off = align_up(off + bytes, 256);
        return p;
    };

    auto* q_normed = static_cast<float*>(
        alloc_ws(size_t(M_total) * cfg.nh * cfg.head_dim * sizeof(float)));
    auto* q_idx_bf16 = static_cast<uint16_t*>(
        alloc_ws(size_t(M_total) * cfg.idx_heads * cfg.idx_dim * sizeof(uint16_t)));
    auto* selected_blocks =
        static_cast<int32_t*>(alloc_ws(size_t(M_total) * cfg.block_budget * sizeof(int32_t)));
    auto* partial_out = static_cast<float*>(
        alloc_ws(size_t(M_total) * cfg.nh * kMaxFlashSplits * (cfg.head_dim_v + 2u) *
                 sizeof(float)));
    auto* idx_scores = static_cast<float*>(
        alloc_ws(size_t(M_total) * std::max<uint32_t>(is_sparse ? block_bucket : 1u, 1u) *
                 sizeof(float)));

    const hipStream_t st = static_cast<hipStream_t>(s);
    const QsaBatchInline empty_inl{};

    // 1-3 fused: Q norm+RoPE, K norm+RoPE+KV append, q_idx norm+RoPE
    switch (cfg.kv_type) {
    case KvType::BF16:
        launch_prep_fused<KvType::BF16, false>(st, qg, k, v, idx, weights, pool, tok_dev, q_normed,
                                               q_idx_bf16, M_total, cfg);
        break;
    case KvType::Q8:
        launch_prep_fused<KvType::Q8, false>(st, qg, k, v, idx, weights, pool, tok_dev, q_normed,
                                             q_idx_bf16, M_total, cfg);
        break;
    case KvType::NVFP4:
        launch_prep_fused<KvType::NVFP4, false>(st, qg, k, v, idx, weights, pool, tok_dev,
                                                q_normed, q_idx_bf16, M_total, cfg);
        break;
    }

    // 4. Fused capture-safe block finalise + open_keys snapshot + open_keys update
    EMBER_QSA_LAUNCH(k_qsa_verify_blocks_and_open_keys, dim3(B), dim3(128u), 0, st, idx,
                     weights.idx_k_norm, pool, spans_dev, B, cfg.idx_heads, cfg.idx_dim,
                     cfg.block_size, cfg.rope_dims, cfg.rope_theta, cfg.rms_eps, cfg.qsa_layer_idx,
                     cfg.mrope_sec[1], cfg.mrope_sec[2]);

    // 5 & 6. Indexer block scoring (span-batched) + top-k radix select (when sparse)
    if (is_sparse) {
        if (pool.kv_layout.bkey_int8) {
            check_i8_shape(cfg, pool);
            const uint32_t n_blk_tiles = std::min<uint32_t>(
                (block_bucket + kI8BlocksPerWG - 1u) / kI8BlocksPerWG, 4096u);
            const uint32_t gx = embdev::rdna4_wave_pad_x(n_blk_tiles, B, kBlock);
            EMBER_QSA_LAUNCH(k_qsa_score_blocks_span_dev_i8, dim3(gx, B), dim3(kBlock), 0, st,
                             q_idx_bf16, pool, idx_scores, block_bucket, tok_dev, spans_dev, B,
                             cfg.idx_dim, cfg.block_budget, cfg.qsa_layer_idx);
        } else {
            const uint32_t n_blk_tiles = std::min<uint32_t>((block_bucket + 7u) / 8u, 4096u);
            const uint32_t gx = embdev::rdna4_wave_pad_x(n_blk_tiles, B, kBlock);
            const size_t score_smem =
                (M_total > 1u && cfg.idx_heads == 4u && cfg.idx_dim == 128u)
                    ? size_t(std::min(M_total, kScoreTokTile)) * cfg.idx_heads * cfg.idx_dim *
                          sizeof(uint16_t)
                    : 0u;
            EMBER_QSA_LAUNCH(k_qsa_score_blocks_span_dev, dim3(gx, B), dim3(kBlock), score_smem,
                             st, q_idx_bf16, pool, idx_scores, block_bucket, tok_dev, spans_dev, B,
                             cfg.idx_heads, cfg.idx_dim, cfg.block_budget, cfg.qsa_layer_idx);
        }
        EMBER_QSA_LAUNCH(k_qsa_radix_select, dim3(M_total), dim3(kRadixBlock), 0, st, idx_scores,
                         M_total, block_bucket, nullptr, empty_inl, tok_dev, true, cfg.block_budget,
                         selected_blocks);
    }

    // 6b. HostTiered hot-cache plan + promote for BOTH dense and sparse verify
    //     (capture-safe, zero CPU sync; dense path ignores selected_blocks).
    if (pool.host_tiered) {
        qsa_cache_promote(d, s, cfg, pool, tok_dev, M_total, selected_blocks);
    }

    // 7. Split-K sparse flash-decode + deterministic reduce * sigmoid(gate)
    const uint32_t n_splits = flash_dynamic_n_splits(M_total, cfg);
    switch (cfg.kv_type) {
    case KvType::BF16:
        launch_flash_splitk_kv<KvType::BF16>(st, q_normed, pool, selected_blocks, partial_out,
                                             empty_inl, tok_dev, M_total, cfg, n_splits);
        break;
    case KvType::Q8:
        launch_flash_splitk_kv<KvType::Q8>(st, q_normed, pool, selected_blocks, partial_out,
                                           empty_inl, tok_dev, M_total, cfg, n_splits);
        break;
    case KvType::NVFP4:
        launch_flash_splitk_kv<KvType::NVFP4>(st, q_normed, pool, selected_blocks, partial_out,
                                              empty_inl, tok_dev, M_total, cfg, n_splits);
        break;
    }

    EMBER_QSA_LAUNCH(k_qsa_splitk_reduce, dim3(M_total, cfg.nh), dim3(kBlock), 0, st, partial_out,
                     qg, out, M_total, cfg.nh, cfg.head_dim, cfg.head_dim_v, n_splits);
}

void qsa_indexer_radix_select(rt::Device& d, rt::StreamHandle s, const float* scores, uint32_t M,
                              uint32_t score_stride, const uint32_t* n_complete_per_tok,
                              uint32_t block_budget, int32_t* out_selected_blocks) {
    (void)d;
    if (M == 0 || block_budget == 0 || block_budget > 512u) {
        throw std::runtime_error("qsa_indexer_radix_select: invalid args");
    }
    const QsaBatchInline empty_inl{};
    EMBER_QSA_LAUNCH(k_qsa_radix_select, dim3(M), dim3(kRadixBlock), 0, static_cast<hipStream_t>(s),
                     scores, M, score_stride, n_complete_per_tok, empty_inl, nullptr, false,
                     block_budget, out_selected_blocks);
}

void qsa_cache_promote(rt::Device& d, rt::StreamHandle s, const QsaConfig& cfg,
                       const QsaPoolView& pool, const QsaTokMeta* tok_dev, uint32_t M,
                       const int32_t* selected_blocks) {
    (void)d;
    if (!pool.host_tiered) return; // VramOnly: the whole step is untouched
    if (tok_dev == nullptr || M == 0 || selected_blocks == nullptr) return;
    if (pool.hot_blocks > (256u << 5u)) return;
    const uint32_t n_words = (pool.bkey_max_blocks + 31u) >> 5u;
    const size_t lds = (size_t(n_words) + 2u * size_t(pool.hot_blocks)) * sizeof(uint32_t);
    if (lds > (48u << 10)) {
        // Bitmap + pack + owner mirror no longer fit one workgroup's LDS.
        // Correctness never depends on promotion: read the cold store instead.
        return;
    }
    const hipStream_t st = static_cast<hipStream_t>(s);
    const uint32_t n_slots = pool.n_slots;
    const uint32_t plan_wgs = pool.host_shared_pool ? 1u : n_slots;
    // 1. deterministic slot plan (1 WG across all slots when shared; 1 WG/slot legacy)
    EMBER_QSA_LAUNCH(k_qsa_cache_plan, dim3(plan_wgs), dim3(kBlock), lds, st, pool, tok_dev, M,
                     selected_blocks, cfg.block_budget, cfg.qsa_layer_idx, n_slots);
    // 2. 64-WG zero-copy burst of the misses
    EMBER_QSA_LAUNCH(k_qsa_cache_promote, dim3(64u), dim3(kBlock), 0, st, pool,
                     cfg.qsa_layer_idx, n_slots);
}

void qsa_snapshot_open_keys(rt::Device& d, rt::StreamHandle s, const QsaPoolView& pool,
                            uint32_t slot) {
    (void)d;
    if (slot >= pool.n_slots || pool.mtp_open_keys_off == 0) {
        throw std::runtime_error("qsa_snapshot_open_keys: invalid args");
    }
    uint8_t* slot_base = pool.slot_states_base + uint64_t(slot) * pool.slot_stride_bytes;
    const uint8_t* src = slot_base + pool.open_keys_off;
    uint8_t* dst = slot_base + pool.mtp_open_keys_off;
    const size_t bytes =
        size_t(pool.kv_layout.qsa_layers) * (kQsaBlockSize - 1u) *
        (pool.kv_layout.bkey_layer_bytes / pool.kv_layout.blocks_per_page);
    EMBER_QSA_CHECK(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice,
                                   static_cast<hipStream_t>(s)));
}

void qsa_snapshot_open_keys(rt::Device& d, rt::StreamHandle s, const QsaPoolView& pool,
                            uint32_t slot, void* dst_snapshot_dev) {
    (void)d;
    if (slot >= pool.n_slots || dst_snapshot_dev == nullptr) {
        throw std::runtime_error("qsa_snapshot_open_keys: invalid args");
    }
    const uint8_t* src =
        pool.slot_states_base + uint64_t(slot) * pool.slot_stride_bytes + pool.open_keys_off;
    const size_t bytes =
        size_t(pool.kv_layout.qsa_layers) * (kQsaBlockSize - 1u) *
        (pool.kv_layout.bkey_layer_bytes / pool.kv_layout.blocks_per_page);
    EMBER_QSA_CHECK(hipMemcpyAsync(dst_snapshot_dev, src, bytes, hipMemcpyDeviceToDevice,
                                   static_cast<hipStream_t>(s)));
}

void qsa_rollback_layer_state(rt::Device& d, rt::StreamHandle s, const QsaConfig& cfg,
                              const QsaPoolView& pool, uint32_t slot, uint64_t pos_commit,
                              uint64_t new_pos, const float* spec_idx_dev, uint32_t spec_M) {
    qsa_rollback_layer_state(d, s, cfg, pool, slot, pos_commit, new_pos, nullptr, spec_idx_dev,
                             spec_M);
}

void qsa_rollback_layer_state(rt::Device& d, rt::StreamHandle s, const QsaConfig& cfg,
                              const QsaPoolView& pool, uint32_t slot, uint64_t pos_commit,
                              uint64_t new_pos, const void* open_keys_snapshot_dev,
                              const float* spec_idx_dev, uint32_t spec_M) {
    (void)d;
    validate_config(cfg);
    if (slot >= pool.n_slots) throw std::runtime_error("qsa_rollback_layer_state: bad slot");
    const uint64_t rem = new_pos % cfg.block_size;
    const uint64_t open_base = new_pos - rem;
    const bool needs_committed_tail = (rem != 0ull) && (open_base < pos_commit);
    if (needs_committed_tail && open_keys_snapshot_dev == nullptr && pool.mtp_open_keys_off == 0) {
        throw std::runtime_error(
            "qsa_rollback_layer_state: mtp_open_keys_off or snapshot needed when rolling back into committed block");
    }
    const uint16_t* snap_layer = nullptr;
    if (open_keys_snapshot_dev != nullptr) {
        const size_t layer_elems = size_t(cfg.block_size - 1u) * cfg.idx_dim;
        snap_layer = static_cast<const uint16_t*>(open_keys_snapshot_dev) +
                     size_t(cfg.qsa_layer_idx) * layer_elems;
    }
    EMBER_QSA_LAUNCH(k_qsa_rollback_layer, dim3(1u), dim3(128u), 0, static_cast<hipStream_t>(s),
                     pool, slot, cfg.qsa_layer_idx, cfg.idx_heads, cfg.idx_dim, cfg.block_size,
                     pos_commit, new_pos, snap_layer, spec_idx_dev, spec_M);
}

void qsa_rollback(rt::Device& d, rt::StreamHandle s, const QsaConfig& cfg, TokenPool& pool,
                  const VramArena& arena, SlotStates& states, uint32_t slot, uint64_t pos_commit,
                  uint64_t new_pos, const float* spec_idx_dev, uint32_t spec_M) {
    qsa_rollback(d, s, cfg, pool, arena, states, slot, pos_commit, new_pos, nullptr, spec_idx_dev,
                 spec_M);
}

void qsa_rollback(rt::Device& d, rt::StreamHandle s, const QsaConfig& cfg, TokenPool& pool,
                  const VramArena& arena, SlotStates& states, uint32_t slot, uint64_t pos_commit,
                  uint64_t new_pos, const void* open_keys_snapshot_dev, const float* spec_idx_dev,
                  uint32_t spec_M) {
    pool.rollback(slot, new_pos);
    const QsaPoolView pv = make_qsa_pool_view(pool, arena, states);
    qsa_rollback_layer_state(d, s, cfg, pv, slot, pos_commit, new_pos, open_keys_snapshot_dev,
                             spec_idx_dev, spec_M);
}

} // namespace ember::kern
