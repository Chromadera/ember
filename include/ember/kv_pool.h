// ember — the paged token pool and per-slot state (P1a, item 3; DESIGN §4.3,
// §5.4).
//
// Pool: pages of QSA_PAGE = 256 tokens (= 64 indexer blocks). A page holds,
// for EVERY QSA layer, K and V for its 256 tokens at the configured KV type
// plus the indexer block-key records of its 64 blocks (bf16, or int8 + fp32
// scale when KvLayout::bkey_int8; see kv_bkey_rec_bytes). Pages are carved from
// the elastic VramArena, so a solo slot can grow into the whole pool and KV
// pressure evicts expert slots (never below the expert floor).
//
// Per-slot page tables live in device memory (int32 granule ids, -1 = none);
// the host keeps a mirror. Prefix sharing is by page refcount: whole pages
// only, copy-on-write NOT required yet (a slot never writes into a page it
// did not allocate; shared pages are always complete).
//
// Per-slot state (DESIGN §5.4) lives in one tracked device buffer with
// offsets from ModelSpec: fp32 GDN recurrent state, GDN conv history, PLE
// token history (last ngram-1 tokens, EOS-aware) + PLE conv state
// (9 tokens x 4H), open-block raw indexer keys (<= 3 tokens), position, and
// the MTP double-buffer of the GDN state.
#pragma once

#include "ember/arena.h"
#include "ember/model_spec.h"
#include "ember/runtime.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace ember {

enum class KvType : uint8_t {
    BF16,  // 2 B/elem
    Q8,    // Q8_0-style: 34 B / 32 elems = 1.0625 B/elem (fp8 E4M3 + scale on RDNA4)
    NVFP4, // 36 B / 64 elems = 0.5625 B/elem
};

// Exact bytes per element (ggml block sizes; DESIGN §4.3 rows).
double kv_bytes_per_elem(KvType t);
const char* kv_type_name(KvType t);

constexpr uint32_t kQsaPageTokens = 256; // QSA_PAGE
constexpr uint32_t kQsaBlockSize  = 4;   // indexer block (tokens)

// Indexer block-key record (one finalised 4-token block, one QSA layer):
//   bf16 (legacy): [idx_dim] bf16                                  -> idx_dim * 2 B
//   int8         : [idx_dim_pad] int8 codes | fp32 scale | pad     -> idx_dim_pad + 16 B
// idx_dim_pad = idx_dim rounded up to 16 so every lane can issue 16-B loads and
// the scale sits 16-B aligned. For idx_dim = 128: 256 B (bf16) vs 144 B (int8).
// int8 codes are symmetric per-block absmax: q = rn(x * 127 / absmax), scale =
// absmax / 127 (scale 0 and all-zero codes for an all-zero / invalidated block).
constexpr uint32_t kv_bkey_pad_dim(uint32_t idx_dim) { return (idx_dim + 15u) & ~15u; }
constexpr uint32_t kv_bkey_scale_off(uint32_t idx_dim) { return kv_bkey_pad_dim(idx_dim); }
constexpr uint32_t kv_bkey_rec_bytes(uint32_t idx_dim, bool int8) {
    return int8 ? (kv_bkey_pad_dim(idx_dim) + 16u) : idx_dim * 2u;
}

// Where a TokenPool keeps the K/V payload of an indexer block.
//
//   VramOnly   (default) — unchanged: one arena page holds 256 tokens of K/V
//              plus the 64 indexer block keys of EVERY QSA layer.
//
//   HostTiered (Phase 4b/5, "Ember Host-Tiered QSA KV") —
//     * `bkey` is decoupled and stays 100% VRAM-resident, packed densely as
//       [slot][layer][max_blocks] records of bkey_rec_bytes (bf16 or int8+scale;
//       the indexer scans every key each step, so tiering them would cost PCIe
//       bandwidth on the critical path).
//     * K/V lives in a *cold store* of per-(slot, layer, block) 4-token blocks
//       in pinned NON-COHERENT host RAM the GPU maps directly (zero-copy):
//       8,192 B BF16 / 4,352 B Q8 / 2,304 B NVFP4 — every size a multiple of
//       the 256 B PCIe MPS, so promotion is a plain vectorised burst copy.
//     * a small VRAM *hot cache* holds the last `hot_blocks_per_layer` blocks
//       that were promoted; `hot_dir` maps block id -> hot slot (-1 = cold),
//       `hot_owner` maps hot slot -> block id (-1 = free) and `hot_clock` is a
//       deterministic clock hand. `sink_blocks` (prefix) and `recent_blocks`
//       (most recent window) are preferred never to be evicted.
//     * append is WRITE-THROUGH: K/V goes to the cold block always and to the
//       hot slot when the block is resident, so a hot copy is never stale and
//       eviction is an instant drop (there is no write-back path).
//     * the cold store is the source of truth. Kernels read the hot copy when
//       `hot_dir[blk] >= 0` and fall back to the cold block otherwise, so a
//       promotion miss costs PCIe bandwidth, never correctness.
enum class KvStorageMode : uint8_t {
    VramOnly = 0,
    HostTiered = 1,
};

// Page geometry, from ModelSpec + KvType. All bytes are exact integers.
struct KvLayout {
    uint32_t qsa_layers = 0;
    uint32_t page_tokens = kQsaPageTokens;
    uint32_t blocks_per_page = kQsaPageTokens / kQsaBlockSize;
    uint64_t kv_elems_per_token = 0;   // (kv_dim + v_dim) per layer
    uint64_t kv_bytes_per_token = 0;   // summed over layers
    uint64_t bkey_bytes_per_token = 0; // indexer block keys, amortised
    uint32_t idx_dim = 0;              // indexer key dim (block-key columns)
    bool     bkey_int8 = false;        // block keys stored as int8 + fp32 scale (see kv_bkey_rec_bytes)
    uint32_t bkey_rec_bytes = 0;       // bytes of ONE block key record (kv_bkey_rec_bytes(idx_dim, bkey_int8))
    uint64_t k_tok_bytes = 0;          // one token's K in one layer
    uint64_t v_tok_bytes = 0;          // one token's V in one layer
    uint64_t bkey_layer_bytes = 0;     // all 64 block keys of one layer
    uint64_t layer_stride = 0;         // K + V + block keys, one layer
    uint64_t page_bytes = 0;           // layer_stride * qsa_layers
    uint64_t page_granules(uint64_t granule_bytes) const {
        return (page_bytes + granule_bytes - 1) / granule_bytes;
    }
    uint64_t bytes_per_token() const { return kv_bytes_per_token + bkey_bytes_per_token; }
    uint32_t pages_for(uint64_t tokens) const {
        return uint32_t((tokens + page_tokens - 1) / page_tokens);
    }
};
// bkey_int8 selects the int8 block-key record (default false = legacy bf16, so
// every existing caller/test keeps its layout).
KvLayout kv_layout_for(const ModelSpec& spec, KvType t, bool bkey_int8 = false);

// Offsets inside one slot's state record. fp32 unless noted.
struct SlotStateLayout {
    uint64_t gdn_state_off = 0, gdn_state_bytes = 0;   // [n_gdn][v_heads][hk][hv]
    uint64_t gdn_conv_off = 0, gdn_conv_bytes = 0;     // [n_gdn][k-1][conv_dim]
    uint64_t ple_hist_off = 0, ple_hist_bytes = 0;     // [ngram-1] int64
    uint64_t ple_conv_off = 0, ple_conv_bytes = 0;     // [(k-1)*dilation][hc_dim]
    uint64_t open_keys_off = 0, open_keys_bytes = 0;  // [n_qsa][block-1][idx_dim] bf16
    uint64_t mtp_open_keys_off = 0, mtp_open_keys_bytes = 0; // MTP shadow of open_keys
    uint64_t position_off = 0;                        // 1 x int64
    uint64_t mtp_gdn_state_off = 0, mtp_gdn_state_bytes = 0; // double buffer
    uint64_t total_bytes = 0;
    uint32_t n_gdn_layers = 0;
    uint32_t gdn_v_heads = 0;
    uint32_t gdn_head_dim = 0;
    uint32_t ple_hist_len = 0;      // ngram_size - 1
    uint32_t ple_conv_len = 0;      // (conv_kernel - 1) * ngram_size
};
// with_mtp == false drops the MTP shadows (mtp_gdn_state_bytes = mtp_open_keys_bytes = 0;
// their offsets still point at a valid, zero-length position inside the record).
SlotStateLayout slot_state_layout_for(const ModelSpec& spec, bool with_mtp = true);

// ---------------------------------------------------------------------------
// KvLease — one stream's span into the shared pool (Phase 0/1, phase01-api.md).
// ---------------------------------------------------------------------------

// Host backend unit: one segment = max_ctx/slots, block-aligned at runtime
// (legacy HostTiered keeps the old 65,536-token logical unit). Resident unit: one page =
// kQsaPageTokens (256) tokens. The scheduler contract (claim/grow/release,
// span_ctx, waiting_expand) is identical for both backends; in Phase 1 the
// resident backend is fully implemented here and the host backend keeps its
// existing per-slot cold store (the lease fields are logical only, Phase 2).
// Phase 2 (opt-in `shared_host_pool`, HostTiered only) makes the host lease a
// real contiguous range of one pool-wide segment array; the legacy host path
// (`shared_host_pool == false`) keeps the Phase 1 logical lease unchanged.
constexpr uint32_t kKvHostSegmentTokens = 65536;

struct KvLease {
    // host backend (logical in Phase 1, contiguous pool range in Phase 2)
    uint32_t start_seg = 0, n_seg = 0;
    // resident backend: physical page ids in logical order. Each entry is the
    // arena granule base of that page (the same id page_base()/the device page
    // table carry), cast to uint32_t; pages need NOT be contiguous granules.
    // A shared (prefix) page appears in every sharing stream's lease.
    std::vector<uint32_t> pages;
    uint32_t span_ctx = 0; // resident: pages.size()*256; host: actual lease extent
};

// ---------------------------------------------------------------------------
// TokenPool
// ---------------------------------------------------------------------------

class TokenPool {
public:
    struct Config {
        KvType kv = KvType::BF16;
        uint32_t n_slots = 1;
        uint64_t max_ctx_tokens = 0; // the shared budget (sum over slots)
        std::string name = "token_pool";

        // -- HostTiered only (ignored by VramOnly) ---------------------------
        KvStorageMode storage_mode = KvStorageMode::VramOnly;
        // NEW (Phase 2): opt-in one-pool host layout for the trunk token pool.
        // Default false so direct TokenPool tests keep the legacy per-slot
        // HostTiered layout unchanged. The engine sets true for the trunk
        // pool and (Phase 2b) for the MTP shadow pool. Effective only with
        // HostTiered storage.
        bool shared_host_pool = false;
        uint32_t hot_blocks_per_layer = 4096; // per (slot, layer) legacy; shared per layer when shared_host_pool
        uint32_t sink_blocks = 16;            // blocks [0, sink) prefer residency
        uint32_t recent_blocks = 256;         // most recent window prefers residency

        // Indexer block keys as int8 + per-block fp32 scale instead of bf16
        // (44% smaller, sdot4 scoring). Applies to BOTH storage modes (in-page
        // keys for VramOnly, the decoupled VRAM array for HostTiered). Default
        // false keeps every direct TokenPool test bit-identical; the engine
        // enables it (EngineConfig::indexer_int8) for the 4x128 indexer shape.
        bool bkey_int8 = false;
    };

    // The pool does not own device memory for pages (the arena does); it
    // allocates the per-slot page tables in device memory (tracked, State).
    // HostTiered additionally allocates the cold store (pinned host, KvPool),
    // the VRAM hot cache, the decoupled VRAM bkey array and the three
    // hot-cache directories. It throws when the device cannot map host memory
    // (see rt::Device::alloc_host_mapped_noncoherent); call
    // host_tiered_available() first to pick a mode without throwing.
    TokenPool(rt::Device& device, VramArena& arena, const ModelSpec& spec, Config cfg);
    ~TokenPool();
    TokenPool(const TokenPool&) = delete;
    TokenPool& operator=(const TokenPool&) = delete;

    // True when HostTiered can be used on this device right now.
    static bool host_tiered_available(const rt::Device& device);

    // -- per-slot token accounting --------------------------------------------
    // Append n tokens; allocates pages from the arena on boundaries. Returns
    // false (with the slot unchanged) when the arena cannot fit the pages.
    bool append(uint32_t slot, uint64_t n_tokens);
    // Truncate to new_pos (must be <= current pos): whole pages beyond the
    // position are freed; a partial last page stays allocated.
    // In HostTiered mode, hot-cache invalidation is enqueued asynchronously on
    // `s` when non-null (or synchronously on the default stream when nullptr).
    void rollback(uint32_t slot, uint64_t new_pos, rt::StreamHandle s = nullptr);
    // Drop every page of the slot (refcount-aware).
    void free_slot(uint32_t slot);
    // Share src's COMPLETE pages below upto_tokens with dst. Returns the
    // token position dst now sits at (a page multiple), or 0 on failure
    // (dst not empty / src shorter). dst resumes by appending the rest.
    //
    // Safety invariant (Concurrency Phase 2): a slot only ever writes at or
    // beyond its own pos, so it never writes into a shared page as long as
    // it never rolls back INTO one. rollback() to a position inside a page
    // that is still shared keeps that page shared; the next append() would
    // then write into it, so append() refuses (throws std::logic_error)
    // rather than corrupt another slot's KV. Rolling back to a page
    // boundary, or past the shared prefix, is always safe.
    uint64_t share_prefix(uint32_t dst, uint32_t src, uint64_t upto_tokens);

    // -- span leases (Phase 0/1 resident backend; phase01-api.md) -------------
    // claim_span appends max(need_pages, min_pages) fresh pages (resident) or
    // segments (host, logical only in Phase 1) to `stream`'s lease and marks
    // the span claimed. Returns false — leaving the lease, page table,
    // refcounts and pos untouched — when the pool cannot supply that many
    // units right now; the scheduler queues/retries. grow_span appends
    // add_pages more units the same way (add_pages==0 is a true no-op).
    // release_span returns the whole lease: resident drops every page
    // (refcount-aware, pos->0, exactly free_slot semantics); host clears the
    // logical lease only (the per-slot cold store is untouched in Phase 1).
    // While a span is claimed, append() refuses (false, slot unchanged) to
    // write past span_ctx instead of allocating; when no span was ever
    // claimed, append()/rollback()/free_slot() keep their legacy behaviour.
    //
    // Phase 2 shared host pool (`shared_host_pool()`): claim_span first-fits a
    // contiguous run of segments from the one pool (want==0 is a true no-op);
    // claim_span on an already-leased stream forward-appends `want` more
    // segments (the Phase 1 additive/deficit semantics the scheduler relies
    // on); grow_span grows forward when free or relocates to the lowest
    // contiguous run of free/self-owned segments (claims fresh when unleased);
    // release_span frees the run, pos->0, hot-invalidates and clears the
    // device span start. append() auto-claims/grows atomically (see .cpp).
    bool claim_span(uint32_t stream, uint32_t need_pages, uint32_t min_pages);
    bool grow_span(uint32_t stream, uint32_t add_pages);
    // Exact-range claim (Phase 2b MTP mirror; shared host only): with no
    // lease, claim exactly [start_seg, start_seg+n_seg) iff that in-pool
    // range is all free; with a lease, start_seg must match the lease start
    // and n_seg > current grows forward to n_seg while n_seg <= current is
    // a no-op success. Any other start or unavailable segment is an atomic
    // false (lease, owners, pos and span start untouched). n_seg==0 claims
    // nothing (leased: the start must still match; unleased: start_seg must
    // be <= the pool's segment count). Non-shared pools always return
    // false. pos is never touched.
    bool claim_span_at(uint32_t stream, uint32_t start_seg, uint32_t n_seg);
    // True iff grow_span(stream, add_seg) would succeed right now; never
    // mutates anything. add_seg==0 is true for a valid stream; a bad stream
    // is false. Exact for the shared and legacy host layouts; the resident
    // layout checks the per-stream page cap plus whole free arena pages.
    bool can_grow_span(uint32_t stream, uint32_t add_seg) const;
    void release_span(uint32_t stream);
    uint32_t span_ctx(uint32_t stream) const;
    // The stream's current lease (empty span_ctx==0 when none/legacy-empty).
    const KvLease& lease(uint32_t stream) const { return leases_[stream]; }
    bool span_claimed(uint32_t stream) const {
        return stream < span_claimed_.size() && span_claimed_[stream] != 0;
    }
    // Pool capacity in tokens (NOT n_slots*max_ctx): the configured max_ctx
    // budget, i.e. max_ctx/streams per default span. The resident arena may
    // carry a few spare pages beyond it for allocation edges; those are not
    // pool capacity and never count toward a span. Host is logical in Phase 1.
    uint64_t pool_tokens() const;
    // Units in use: resident = distinct live physical pages (a shared page
    // counts once, pool-wide); host = claimed segments (legacy: segments
    // touched by pos for unclaimed streams).
    uint32_t used_units() const;
    uint32_t unit_tokens() const; // 256 resident, runtime span host

    // Page accounting (VramOnly; all zero for HostTiered).
    struct PageStats {
        uint64_t pages = 0;        // distinct live pages
        uint64_t shared_pages = 0; // distinct pages with refcount >= 2
        uint64_t slot_refs = 0;    // sum of per-slot live page references
    };
    PageStats page_stats() const;
    // Live pages of `slot` that are shared with at least one other slot.
    uint32_t shared_pages(uint32_t slot) const;

    uint64_t pos(uint32_t slot) const { return slots_[slot].pos; }

    // -- aggregate capacity (admission control / overflow isolation) -----------
    // Total KV tokens the pool can hold across all slots (whole pages).
    uint64_t capacity_tokens() const;
    // KV tokens still allocatable right now: whole free pages x page_tokens
    // (VramOnly; conservative, ignores partially-filled tail pages), or the
    // summed per-slot headroom of the block-dense store (HostTiered).
    uint64_t free_tokens() const;
    // Tokens of free_tokens() that append(slot, n_tokens) would consume
    // (fresh pages x page_tokens; HostTiered: n_tokens). 0 when nothing new.
    uint64_t append_cost_tokens(uint32_t slot, uint64_t n_tokens) const;
    uint32_t n_slots() const { return cfg_.n_slots; }
    const KvLayout& layout() const { return layout_; }

    // -- device views ------------------------------------------------------------
    // Granule base of a slot's page (== arena granule id), or -1.
    int32_t page_base(uint32_t slot, uint32_t page_idx) const {
        return slots_[slot].pages[page_idx];
    }
    uint8_t* page_ptr(int32_t granule_base) const { return arena_.granule_ptr(granule_base); }
    // Byte offset of (layer, token_in_page, part) inside a page's data.
    uint64_t k_off(uint32_t layer, uint32_t tok) const;
    uint64_t v_off(uint32_t layer, uint32_t tok) const;
    uint64_t bkey_off(uint32_t layer, uint32_t block) const;
    uint32_t page_granules() const { return page_granules_; }

    // Page tables in device memory: int32 [n_slots][max_pages_per_slot].
    rt::DeviceBuffer& page_table() { return page_table_dev_; }
    const rt::DeviceBuffer& page_table() const { return page_table_dev_; }
    uint32_t max_pages_per_slot() const { return max_pages_; }

    // -- HostTiered views (all null/0 for VramOnly) -----------------------------
    KvStorageMode storage_mode() const { return cfg_.storage_mode; }
    bool host_tiered() const { return cfg_.storage_mode == KvStorageMode::HostTiered; }
    // Byte size of one 4-token (K,V) block: 4 * (k_tok + v_tok).
    uint64_t kv_block_bytes() const { return kv_block_bytes_; }
    uint32_t max_blocks() const { return max_blocks_; }        // per slot & per layer (legacy);
    // pool-wide when shared_host_pool() (blocks in the whole host pool)
    uint32_t hot_blocks_per_layer() const { return cfg_.hot_blocks_per_layer; }
    uint32_t sink_blocks() const { return cfg_.sink_blocks; }
    uint32_t recent_blocks() const { return cfg_.recent_blocks; }
    // Decoupled indexer block keys, VRAM, [slot][layer][max_blocks] records of
    // layout().bkey_rec_bytes each (pool-wide [layer][max_blocks] when
    // shared_host_pool()); bf16 or int8+scale per layout().bkey_int8.
    uint8_t* bkey_dev() const { return static_cast<uint8_t*>(bkey_dev_.dev); }
    uint32_t bkey_rec_bytes() const { return layout_.bkey_rec_bytes; }
    // Cold store, GPU-mapped pinned host memory, [slot][layer][max_blocks] blocks
    // (pool-wide [layer][max_blocks] when shared_host_pool()).
    uint8_t* cold_kv_dev() const { return static_cast<uint8_t*>(cold_kv_.dev); }
    uint8_t* cold_kv_host() const { return static_cast<uint8_t*>(cold_kv_.host); }
    uint32_t idx_dim() const { return idx_dim_; }
    bool cold_kv_mapped() const { return cold_kv_.mapped; }
    // Hot cache, VRAM: legacy [slot][layer][hot_blocks_per_layer],
    // shared_host_pool [layer][hot_blocks_per_layer] blocks.
    uint8_t* hot_cache_dev() const { return static_cast<uint8_t*>(hot_cache_.dev); }
    // Directories (see KvStorageMode): legacy [slot][layer][...],
    // shared_host_pool [layer][...] indexed by global block id.
    int32_t* hot_dir_dev() const { return static_cast<int32_t*>(hot_dir_.dev); }
    int32_t* hot_owner_dev() const { return static_cast<int32_t*>(hot_owner_.dev); }
    uint32_t* hot_clock_dev() const { return static_cast<uint32_t*>(hot_clock_.dev); }
    // Per-step promotion scratch: int32 [n_slots] (or [1] when shared) counts and
    // int2 [n_slots][cap] (or [1][cap] when shared) (blk, hot_slot) miss lists
    // written by the plan kernel and consumed by the copy kernel (static grids).
    int32_t* promote_count_dev() const { return static_cast<int32_t*>(promote_.dev); }
    int32_t* promote_miss_dev() const { return promote_miss_; }
    uint32_t promote_capacity() const { return promote_capacity_; }
    // Cold-store bytes (host RAM) and hot-cache / directory bytes (VRAM).
    uint64_t cold_store_bytes() const { return cold_kv_.bytes; }
    uint64_t hot_cache_bytes() const { return hot_cache_.bytes; }
    uint64_t hot_dir_bytes() const { return hot_dir_.bytes; }
    uint64_t hot_owner_bytes() const { return hot_owner_.bytes; }
    uint64_t bkey_bytes() const { return bkey_dev_.bytes; }
    uint64_t host_tiered_vram_bytes() const {
        return bkey_dev_.bytes + hot_cache_.bytes + hot_dir_.bytes + hot_owner_.bytes +
               hot_clock_.bytes + promote_.bytes + span_start_dev_.bytes;
    }

    // -- Phase 2 shared host pool (effective only for shared HostTiered) ----------
    // True iff Config::shared_host_pool is set AND storage is HostTiered (the
    // flag alone, e.g. on a VramOnly trunk pool, changes nothing).
    bool shared_host_pool() const {
        return cfg_.shared_host_pool && cfg_.storage_mode == KvStorageMode::HostTiered;
    }
    // Device uint32 [n_slots] global-block span starts; nullptr unless shared host.
    const uint32_t* span_start_dev() const {
        return shared_host_pool() ? static_cast<const uint32_t*>(span_start_dev_.dev) : nullptr;
    }
    // Host mirror of span_start_dev_[stream] (global block start); 0 otherwise
    // (unleased, legacy, VramOnly, or bad stream).
    uint32_t span_start_blocks(uint32_t stream) const {
        return (shared_host_pool() && stream < span_start_blocks_.size())
                   ? span_start_blocks_[stream]
                   : 0u;
    }
    // Cold/bkey element for a stream-local block: shared adds the span start
    // (pool-wide [layer][max_blocks] addressing) and is bounded to the
    // stream's own lease (Phase 2b: nullptr unless n_seg > 0 and
    // local_blk < span_ctx/4, so a read/restore past the lease can never
    // alias a neighbour stream's blocks); legacy is [slot][layer].
    // nullptr for bad slot/layer/block (shared: also out of lease/pool).
    uint8_t*  cold_block_host(uint32_t slot, uint32_t layer, uint64_t local_blk) const;
    uint8_t*  bkey_block_dev(uint32_t slot, uint32_t layer, uint64_t local_blk) const;

    // Drop the hot-cache entries of `slot` for blocks in
    // [first_dead_block, min(end_block, span_blocks)) (frees the slots they
    // pinned) and reset the deterministic clock hand (legacy mode).
    // Cold data is untouched; enqueued asynchronously on `s` when non-null
    // (synchronous on the default stream when nullptr).
    void invalidate_hot(uint32_t slot, uint32_t first_dead_block,
                        uint32_t end_block = UINT32_MAX, rt::StreamHandle s = nullptr);
    // invalidate_hot(slot, 0) for every slot (full hot-cache reset).
    void reset_hot_cache();

    // Bookkeeping report (page counts, refcounts, arena split).
    std::string report() const;

    // Refcount of a page granule (prefix-sharing hook; test access).
    uint32_t page_refcount(int32_t base) const;

    // O(1) resident page counters maintained on every alloc/free/refcount change
    // (VramOnly; both zero for HostTiered). Scheduler/health telemetry uses these
    // instead of walking pages_ or the arena granule bitmap every tick.
    uint64_t live_pages() const { return resident_pages_used_; }
    uint64_t free_pages() const { return resident_pages_free_; }

private:
    struct PageEntry {
        int32_t  base = -1;    // arena granule id
        uint32_t n_granules = 0;
        uint32_t refcount = 1;
    };
    struct SlotEntry {
        std::vector<int32_t> pages; // page index -> granule base (-1: none)
        uint64_t pos = 0;
    };

    bool ensure_page(uint32_t slot, uint32_t page_idx);
    // Highest live page index + 1 for `slot` (0 when empty); the logical
    // append point for claim/grow. Live pages are a prefix in every path.
    uint32_t live_page_extent(uint32_t slot) const;
    // Rebuild leases_[slot] from the slot's live page table (resident only):
    // pages = granule bases in logical order, span_ctx = count*page_tokens.
    void sync_lease(uint32_t slot);
    // Shared claim/grow core (resident, add_pages>0): pre-allocates every
    // page before mutating anything; false leaves the slot unchanged.
    bool add_resident_pages(uint32_t stream, uint32_t add_pages);
    // Shared host pool (Phase 2): first-fit / grow-or-relocate segment spans.
    // All are atomic on failure (lease, owners, pos, span start untouched).
    bool shared_find_run(uint32_t want, uint32_t& start_seg) const;
    // Lowest contiguous run of `want` segments where every segment is either
    // free (-1) or already owned by `stream` (deterministic for mirror pools).
    bool shared_find_reloc_run(uint32_t stream, uint32_t want, uint32_t& start_seg) const;
    // True iff [start_seg, start_seg+n_seg) is in-pool and all free.
    bool shared_range_free(uint32_t start_seg, uint32_t n_seg) const;
    bool shared_claim_fresh(uint32_t stream, uint32_t want);  // unleased stream
    bool shared_grow_forward(uint32_t stream, uint32_t add);  // leased (grow or relocate); unleased -> fresh claim
    void shared_free_run(uint32_t stream); // segments of the lease only; pos/hot untouched
    void publish_span_start(uint32_t stream); // one-int H2D of span_start_blocks_[stream]
    // Shared host pool only: clear hot_dir for global blocks [gblk_lo, gblk_hi) across all QSA layers.
    void invalidate_hot_global_range(uint32_t gblk_lo, uint32_t gblk_hi,
                                     rt::StreamHandle s = nullptr);
    // Runtime host geometry: span = ceil(max_ctx/slots rounded to 4-token
    // blocks); the final segment may be partial. Shared host only.
    uint32_t host_span_blocks(uint32_t start_seg, uint32_t n_seg) const;
    uint32_t host_span_tokens(uint32_t start_seg, uint32_t n_seg) const;
    uint32_t host_seg_tokens_at(uint32_t seg) const;
    // Updates the host mirror only; callers publish with publish_rows().
    void drop_page(uint32_t slot, uint32_t page_idx);
    // One contiguous H2D copy of mirror entries [first, last_excl) of `slot`.
    void publish_rows(uint32_t slot, uint32_t first, uint32_t last_excl);

    // HostTiered: 2048 miss entries per slot per step (4-token blocks), enough
    // for a 4-token MTP verify at block_budget=512. Beyond that the plan kernel
    // promotes nothing and the decode kernels read the cold store directly.
    static constexpr uint32_t kPromoteCapacity = 2048;

    rt::Device& device_;
    VramArena& arena_;
    Config cfg_;
    KvLayout layout_;
    SlotStateLayout state_layout_;
    uint32_t page_granules_ = 1;
    uint32_t max_pages_ = 1;
    std::vector<SlotEntry> slots_;
    std::vector<KvLease> leases_;        // per-stream span lease (Phase 0/1)
    std::vector<uint8_t> span_claimed_;  // per-stream: scheduler owns the span
    std::map<int32_t, PageEntry> pages_; // granule base -> entry
    // O(1) resident page accounting (mirrors pages_ / arena occupancy; see live_pages()).
    uint64_t resident_pages_total_ = 0;  // arena capacity in whole pages
    uint64_t resident_pages_used_ = 0;   // distinct live pages == pages_.size()
    uint64_t resident_pages_free_ = 0;   // whole pages still allocatable
    uint64_t resident_shared_pages_ = 0; // distinct live pages with refcount >= 2
    uint64_t resident_slot_refs_ = 0;    // sum of per-page refcounts
    rt::DeviceBuffer page_table_dev_;
    std::vector<int32_t> table_mirror_;   // host mirror of page_table_dev_

    // -- HostTiered storage (allocated only when storage_mode == HostTiered) --
    uint64_t kv_block_bytes_ = 0; // 4 * (k_tok + v_tok), 256 B multiple
    uint32_t max_blocks_ = 0;     // blocks per slot (== per layer)
    uint32_t idx_dim_ = 0;        // indexer head dim (bkey columns)
    rt::HostBuffer cold_kv_;      // pinned non-coherent mapped K/V cold store
    rt::DeviceBuffer hot_cache_;  // VRAM hot cache ([layer][hot_blocks] when shared)
    rt::DeviceBuffer bkey_dev_;   // VRAM decoupled block keys
    rt::DeviceBuffer hot_dir_;    // int32 [slot][layer][max_blocks] (or [layer][max_blocks] shared)
    rt::DeviceBuffer hot_owner_;  // int32 [slot][layer][hot_blocks] (or [layer][hot_blocks] shared)
    rt::DeviceBuffer hot_clock_;  // uint32 [slot][layer] (or [layer] shared)
    rt::DeviceBuffer promote_;    // int32 counts [+ padding], then miss lists
    int32_t* promote_miss_ = nullptr;
    uint32_t promote_capacity_ = kPromoteCapacity;
    // -- Phase 2 shared host pool (allocated only when shared_host_pool()) ---
    uint32_t n_segments_ = 0;                 // ceil(max_blocks / host_seg_blocks)
    uint32_t host_seg_blocks_ = 0;            // block-aligned span = max_ctx/slots
    uint32_t host_seg_tokens_ = 0;            // host_seg_blocks * 4
    std::vector<int32_t> seg_owner_;          // [n_segments_] stream id or -1
    rt::DeviceBuffer span_start_dev_;         // uint32 [n_slots], MemClass::State
    std::vector<uint32_t> span_start_blocks_; // host mirror: start_seg * host_seg_blocks
};

// ---------------------------------------------------------------------------
// SlotStates — the per-slot fixed state in one tracked device buffer
// ---------------------------------------------------------------------------

class SlotStates {
public:
    // with_mtp == false: no MTP shadow sections (see slot_state_layout_for); the
    // snapshot/restore helpers below become no-ops.
    SlotStates(rt::Device& device, const ModelSpec& spec, uint32_t n_slots,
               std::string name = "slot_states", bool with_mtp = true);
    ~SlotStates();
    SlotStates(const SlotStates&) = delete;
    SlotStates& operator=(const SlotStates&) = delete;

    const SlotStateLayout& layout() const { return lay_; }
    uint32_t n_slots() const { return n_slots_; }
    uint64_t slot_bytes() const { return lay_.total_bytes; }
    rt::DeviceBuffer& buffer() { return buf_; }
    uint8_t* slot_ptr(uint32_t slot) const {
        return static_cast<uint8_t*>(buf_.dev) + uint64_t(slot) * lay_.total_bytes;
    }
    uint8_t* section_ptr(uint32_t slot, uint64_t off) const { return slot_ptr(slot) + off; }

    // MTP double-buffer: copy the GDN recurrent state into the shadow buffer
    // (snapshot) and back (restore). Device-to-device, synchronous.
    void gdn_snapshot_to_mtp(uint32_t slot);
    void gdn_restore_from_mtp(uint32_t slot);

    // MTP double-buffer for open-block raw indexer keys.
    void open_keys_snapshot_to_mtp(uint32_t slot);
    void open_keys_restore_from_mtp(uint32_t slot);

private:
    rt::Device& device_;
    SlotStateLayout lay_;
    uint32_t n_slots_ = 0;
    rt::DeviceBuffer buf_;
};

} // namespace ember
