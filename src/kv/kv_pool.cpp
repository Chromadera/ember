// ember — paged token pool + per-slot state implementation (P1a, item 3).
#include "ember/kv_pool.h"

#include <algorithm>
#include <cstring>
#include <sstream>
#include <stdexcept>

namespace ember {

double kv_bytes_per_elem(KvType t) {
    switch (t) {
    case KvType::BF16: return 2.0;
    case KvType::Q8:   return 34.0 / 32.0; // Q8_0: 34 B per 32-elem block
    case KvType::NVFP4: return 36.0 / 64.0; // NVFP4 super-block
    }
    return 0.0;
}

const char* kv_type_name(KvType t) {
    switch (t) {
    case KvType::BF16: return "bf16";
    case KvType::Q8:   return "q8_0-style";
    case KvType::NVFP4: return "nvfp4-style";
    }
    return "?";
}

KvLayout kv_layout_for(const ModelSpec& spec, KvType t, bool bkey_int8) {
    KvLayout l;
    l.qsa_layers = spec.n_qsa_layers();
    // exact integers: bf16 x2; Q8: ceil(dim/32)*34; NVFP4: ceil(dim/64)*36
    auto kv_bytes = [&](uint64_t elems) -> uint64_t {
        switch (t) {
        case KvType::BF16:  return elems * 2;
        case KvType::Q8:    return ((elems + 31) / 32) * 34;
        case KvType::NVFP4: return ((elems + 63) / 64) * 36;
        }
        return 0;
    };
    const uint64_t kv_elems = spec.qsa_kv_dim + spec.qsa_v_dim;
    l.kv_elems_per_token = kv_elems;
    l.k_tok_bytes = kv_bytes(spec.qsa_kv_dim);
    l.v_tok_bytes = kv_bytes(spec.qsa_v_dim);
    l.kv_bytes_per_token = (l.k_tok_bytes + l.v_tok_bytes) * l.qsa_layers;
    // indexer block keys: one record (bf16 or int8+scale) per block of
    // kQsaBlockSize tokens per layer
    l.idx_dim = spec.indexer_dim;
    l.bkey_int8 = bkey_int8;
    l.bkey_rec_bytes = kv_bkey_rec_bytes(spec.indexer_dim, bkey_int8);
    l.bkey_layer_bytes = uint64_t(l.blocks_per_page) * l.bkey_rec_bytes;
    l.bkey_bytes_per_token = l.bkey_layer_bytes * l.qsa_layers / l.page_tokens;
    l.layer_stride = l.k_tok_bytes * l.page_tokens + l.v_tok_bytes * l.page_tokens +
                     l.bkey_layer_bytes;
    l.page_bytes = l.layer_stride * l.qsa_layers;
    return l;
}

SlotStateLayout slot_state_layout_for(const ModelSpec& spec, bool with_mtp) {
    SlotStateLayout l;
    l.n_gdn_layers = spec.n_gdn_layers();
    l.gdn_v_heads = spec.gdn_v_heads;
    l.gdn_head_dim = spec.gdn_head_dim;

    l.gdn_state_bytes =
        uint64_t(l.n_gdn_layers) * l.gdn_v_heads * l.gdn_head_dim * l.gdn_head_dim * 4;
    l.gdn_conv_bytes =
        uint64_t(l.n_gdn_layers) * (spec.gdn_conv_kernel - 1) * spec.gdn_conv_dim * 4;

    l.ple_hist_len = spec.ple.present ? (spec.ple.ngram_size - 1) : 0;
    l.ple_hist_bytes = uint64_t(l.ple_hist_len) * 8;

    l.ple_conv_len = spec.ple.present
        ? (spec.ple.conv_kernel - 1) * spec.ple.ngram_size
        : 0;
    l.ple_conv_bytes = uint64_t(l.ple_conv_len) * spec.hc_dim * 4;

    l.open_keys_bytes =
        uint64_t(spec.n_qsa_layers()) * (kQsaBlockSize - 1) * spec.indexer_dim * 2;
    // MTP shadows (GDN double buffer + open-block indexer keys) are only touched by the
    // speculative verify/rollback path; without MTP they are dead VRAM, so drop them.
    l.mtp_open_keys_bytes = with_mtp ? l.open_keys_bytes : 0;

    l.mtp_gdn_state_bytes = with_mtp ? l.gdn_state_bytes : 0;

    uint64_t off = 0;
    // 8-byte alignment for every section (int64 position, fp32 states)
    auto place_aligned = [&](uint64_t bytes) {
        off = (off + 7) / 8 * 8;
        const uint64_t at = off;
        off += bytes;
        return at;
    };
    l.position_off = place_aligned(8);
    l.ple_hist_off = place_aligned(l.ple_hist_bytes);
    l.gdn_state_off = place_aligned(l.gdn_state_bytes);
    l.mtp_gdn_state_off = place_aligned(l.mtp_gdn_state_bytes);
    l.gdn_conv_off = place_aligned(l.gdn_conv_bytes);
    l.ple_conv_off = place_aligned(l.ple_conv_bytes);
    l.open_keys_off = place_aligned(l.open_keys_bytes);
    l.mtp_open_keys_off = place_aligned(l.mtp_open_keys_bytes);
    l.total_bytes = (off + 7) / 8 * 8;
    return l;
}

// ---------------------------------------------------------------------------
// TokenPool
// ---------------------------------------------------------------------------

bool TokenPool::host_tiered_available(const rt::Device& device) {
    // Integrated APUs (e.g. Strix Halo gfx1151) share one unified memory pool
    // with the CPU, so tiering KV out to a second pinned host copy only wastes
    // memory and bandwidth; keep VramOnly on APUs (DESIGN §4.1).
    return device.info().host_tiered_capable() && !device.info().integrated;
}

TokenPool::TokenPool(rt::Device& device, VramArena& arena, const ModelSpec& spec, Config cfg)
    : device_(device), arena_(arena), cfg_(std::move(cfg)), layout_(kv_layout_for(spec, cfg_.kv, cfg_.bkey_int8)),
      state_layout_(slot_state_layout_for(spec)) {
    if (cfg_.n_slots == 0) throw std::runtime_error("TokenPool: n_slots is zero");
    if (cfg_.max_ctx_tokens == 0) {
        throw std::runtime_error("TokenPool: max_ctx_tokens is zero");
    }
    page_granules_ = uint32_t(layout_.page_granules(arena_.config().granule_bytes));
    max_pages_ = layout_.pages_for(cfg_.max_ctx_tokens);
    slots_.assign(cfg_.n_slots, SlotEntry{});
    for (auto& s : slots_) s.pages.assign(max_pages_, -1);
    leases_.assign(cfg_.n_slots, KvLease{});
    span_claimed_.assign(cfg_.n_slots, uint8_t{0});

    if (cfg_.storage_mode != KvStorageMode::HostTiered) {
        resident_pages_total_ = arena_.config().n_granules / page_granules_;
        resident_pages_free_ = arena_.stats().free_granules / page_granules_;
        resident_pages_used_ = 0;
        resident_shared_pages_ = 0;
        resident_slot_refs_ = 0;
        table_mirror_.assign(size_t(cfg_.n_slots) * max_pages_, -1);
        page_table_dev_ = device_.alloc(uint64_t(table_mirror_.size()) * 4,
                                        cfg_.name + ".page_table", rt::MemClass::State);
        device_.memcpy_h2d(page_table_dev_.dev, table_mirror_.data(),
                           uint64_t(table_mirror_.size()) * 4);
        return;
    }

    // ---- HostTiered storage -------------------------------------------------
    idx_dim_ = layout_.idx_dim;
    if (idx_dim_ == 0) throw std::runtime_error("TokenPool: cannot derive indexer dim");
    if (cfg_.hot_blocks_per_layer == 0) {
        throw std::runtime_error("TokenPool: HostTiered needs hot_blocks_per_layer > 0");
    }
    if (cfg_.hot_blocks_per_layer > max_pages_ * layout_.blocks_per_page) {
        throw std::runtime_error("TokenPool: hot_blocks_per_layer exceeds the block budget");
    }
    // The plan kernel packs (block id, hot slot) into one uint32: 13 bits of
    // hot slot (0x1FFF is the "cold" sentinel) and 19 bits of block id.
    if (cfg_.hot_blocks_per_layer >= 0x1FFFu) {
        throw std::runtime_error("TokenPool: hot_blocks_per_layer must be < 8191");
    }
    kv_block_bytes_ = layout_.page_tokens / layout_.blocks_per_page * // == 4 tokens
                      (layout_.k_tok_bytes + layout_.v_tok_bytes);
    max_blocks_ = uint32_t((cfg_.max_ctx_tokens + kQsaBlockSize - 1) / kQsaBlockSize);
    if (kv_block_bytes_ == 0 || max_blocks_ == 0) {
        throw std::runtime_error("TokenPool: HostTiered with an empty KV layout");
    }
    if (max_blocks_ >= (1u << 19u)) {
        throw std::runtime_error("TokenPool: HostTiered supports up to 2M tokens per lane");
    }
    // Every block must be a whole number of 16 B vectors for the promote copy.
    if ((kv_block_bytes_ % 16ull) != 0ull) {
        throw std::runtime_error("TokenPool: HostTiered block size is not 16 B aligned");
    }

    // Phase 2 shared pool: the host span is derived from the configured
    // context and stream count, not a fixed 65,536 constant:
    //   span_blocks = ceil(max_blocks / n_slots)
    //   span_tokens = span_blocks * 4
    //   n_segments  = ceil(max_blocks / span_blocks)
    // The final segment may be partial when max_ctx is not block-aligned.
    if (shared_host_pool()) {
        const uint32_t max_blocks = std::max<uint32_t>(
            1u, uint32_t((cfg_.max_ctx_tokens + kQsaBlockSize - 1u) / kQsaBlockSize));
        host_seg_blocks_ = std::max<uint32_t>(
            1u, (max_blocks + cfg_.n_slots - 1u) / cfg_.n_slots);
        host_seg_tokens_ = host_seg_blocks_ * kQsaBlockSize;
        n_segments_ = std::max<uint32_t>(
            1u, (max_blocks + host_seg_blocks_ - 1u) / host_seg_blocks_);
        seg_owner_.assign(n_segments_, -1);
        span_start_blocks_.assign(cfg_.n_slots, 0u);
    }

    const uint64_t n_layers = layout_.qsa_layers;
    const uint64_t layer_slots = uint64_t(cfg_.n_slots) * n_layers;
    // Shared: cold, bkey, hot_cache, hot_dir, hot_owner, and hot_clock are all
    // pool-wide per QSA layer (indexed by global block id span_start[slot]+blk).
    // Legacy (!shared_host_pool): statically partitioned per (slot, layer).
    const uint64_t pool_layer_slots = shared_host_pool() ? n_layers : layer_slots;
    cold_kv_ = device_.alloc_host_mapped_noncoherent(
        pool_layer_slots * max_blocks_ * kv_block_bytes_,
        cfg_.name + ".cold_kv", rt::MemClass::PinnedHost);
    if (!cold_kv_.mapped) {
        throw std::runtime_error(
            "TokenPool: HostTiered needs mapped pinned host memory "
            "(WSL2 / !canMapHostMemory fall back to VramOnly)");
    }
    hot_cache_ = device_.alloc(pool_layer_slots * cfg_.hot_blocks_per_layer * kv_block_bytes_,
                               cfg_.name + ".hot_cache", rt::MemClass::KvPool);
    bkey_dev_ = device_.alloc(pool_layer_slots * uint64_t(max_blocks_) * layout_.bkey_rec_bytes,
                              cfg_.name + ".bkey", rt::MemClass::KvPool);
    hot_dir_ = device_.alloc(pool_layer_slots * max_blocks_ * 4ull, cfg_.name + ".hot_dir",
                             rt::MemClass::State);
    hot_owner_ = device_.alloc(pool_layer_slots * cfg_.hot_blocks_per_layer * 4ull,
                               cfg_.name + ".hot_owner", rt::MemClass::State);
    hot_clock_ = device_.alloc(pool_layer_slots * 4ull, cfg_.name + ".hot_clock",
                               rt::MemClass::State);

    // counts first (padded to 256 B), then the miss lists. Shared mode uses a
    // single unified miss list (slot 0) sized to cover up to hot_blocks_per_layer.
    promote_capacity_ = shared_host_pool()
        ? std::max<uint32_t>(kPromoteCapacity, cfg_.hot_blocks_per_layer)
        : kPromoteCapacity;
    const uint64_t promote_slots = shared_host_pool() ? 1ull : uint64_t(cfg_.n_slots);
    const uint64_t counts_bytes = ((promote_slots * 4ull + 255ull) / 256ull) * 256ull;
    const uint64_t miss_bytes = promote_slots * uint64_t(promote_capacity_) * 8ull;
    promote_ = device_.alloc(counts_bytes + miss_bytes, cfg_.name + ".promote",
                             rt::MemClass::Workspace);
    promote_miss_ = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(promote_.dev) + counts_bytes);

    // Device span-start table (shared host only), initialized to 0 (no lease).
    if (shared_host_pool()) {
        span_start_dev_ = device_.alloc(uint64_t(cfg_.n_slots) * 4ull,
                                        cfg_.name + ".span_start", rt::MemClass::State);
        device_.memcpy_h2d(span_start_dev_.dev, span_start_blocks_.data(),
                           uint64_t(span_start_blocks_.size()) * 4ull);
    }

    // cold store: zero it so an un-written block can never leak stale bytes.
    std::memset(cold_kv_.host, 0, size_t(cold_kv_.bytes));
    // directories: everything cold, every slot free, clock hands at 0.
    device_.fill_i32(hot_dir_.dev, -1, pool_layer_slots * max_blocks_);
    device_.fill_i32(hot_owner_.dev, -1, pool_layer_slots * cfg_.hot_blocks_per_layer);
    device_.fill_i32(hot_clock_.dev, 0, pool_layer_slots);
    device_.fill_i32(promote_.dev, 0, promote_slots);
}

TokenPool::~TokenPool() {
    if (page_table_dev_.dev != nullptr) device_.free(page_table_dev_);
    if (cold_kv_.host != nullptr) device_.free_host(cold_kv_);
    if (hot_cache_.dev != nullptr) device_.free(hot_cache_);
    if (bkey_dev_.dev != nullptr) device_.free(bkey_dev_);
    if (hot_dir_.dev != nullptr) device_.free(hot_dir_);
    if (hot_owner_.dev != nullptr) device_.free(hot_owner_);
    if (hot_clock_.dev != nullptr) device_.free(hot_clock_);
    if (promote_.dev != nullptr) device_.free(promote_);
    if (span_start_dev_.dev != nullptr) device_.free(span_start_dev_);
}

bool TokenPool::ensure_page(uint32_t slot, uint32_t page_idx) {
    SlotEntry& s = slots_[slot];
    if (s.pages[page_idx] >= 0) return true;
    const int32_t base = arena_.kv_page_alloc(page_granules_);
    if (base < 0) return false;
    s.pages[page_idx] = base;
    pages_[base] = PageEntry{base, page_granules_, 1};
    ++resident_pages_used_;
    if (resident_pages_free_ > 0u) --resident_pages_free_;
    ++resident_slot_refs_;
    table_mirror_[size_t(slot) * max_pages_ + page_idx] = base;
    publish_rows(slot, page_idx, page_idx + 1u);
    sync_lease(slot);
    return true;
}

void TokenPool::drop_page(uint32_t slot, uint32_t page_idx) {
    SlotEntry& s = slots_[slot];
    const int32_t base = s.pages[page_idx];
    if (base < 0) return;
    auto it = pages_.find(base);
    if (it == pages_.end()) {
        throw std::runtime_error("TokenPool: page bookkeeping lost granule " +
                                 std::to_string(base));
    }
    PageEntry& e = it->second;
    if (e.refcount > 0u) --resident_slot_refs_;
    if (e.refcount == 2u) --resident_shared_pages_;
    if (--e.refcount == 0) {
        arena_.kv_page_free(base, e.n_granules);
        pages_.erase(it);
        if (resident_pages_used_ > 0u) --resident_pages_used_;
        ++resident_pages_free_;
    }
    s.pages[page_idx] = -1;
    table_mirror_[size_t(slot) * max_pages_ + page_idx] = -1; // caller publishes
}

void TokenPool::publish_rows(uint32_t slot, uint32_t first, uint32_t last_excl) {
    if (first >= last_excl || page_table_dev_.dev == nullptr) return;
    const size_t at = size_t(slot) * max_pages_ + first;
    device_.memcpy_h2d(static_cast<uint8_t*>(page_table_dev_.dev) + at * 4, &table_mirror_[at],
                       uint64_t(last_excl - first) * 4);
}

bool TokenPool::append(uint32_t slot, uint64_t n_tokens) {
    if (slot >= cfg_.n_slots) {
        throw std::runtime_error("TokenPool::append: bad slot " + std::to_string(slot));
    }
    SlotEntry& s = slots_[slot];
    if (s.pos + n_tokens > cfg_.max_ctx_tokens) return false;
    if (n_tokens == 0) return true;
    if (host_tiered()) {
        // Block-dense storage: no arena pages, the cold store is indexed by
        // (slot, layer, block) and written by the append kernels.
        if (s.pos + n_tokens > uint64_t(max_blocks_) * kQsaBlockSize) return false;
        if (shared_host_pool()) {
            // Phase 2 shared pool: auto-claim/grow so direct engine callers
            // (save/restore snapshots) work without the scheduler. Any
            // failure is atomic: pos and lease unchanged.
            const uint64_t end = s.pos + n_tokens;
            const KvLease& l = leases_[slot];
            const uint64_t seg = std::max<uint32_t>(1u, host_seg_tokens_);
            if (l.n_seg == 0) {
                const uint32_t need_segs =
                    uint32_t((end + seg - 1u) / seg);
                if (!shared_claim_fresh(slot, need_segs)) return false;
            } else if (end > l.span_ctx) {
                uint32_t need_total =
                    std::max(l.n_seg + 1u, uint32_t((end + seg - 1u) / seg));
                if (need_total < n_segments_ &&
                    uint64_t(l.start_seg) + need_total == n_segments_ &&
                    end > host_span_tokens(l.start_seg, need_total)) {
                    ++need_total;
                }
                if (need_total > l.n_seg &&
                    !shared_grow_forward(slot, need_total - l.n_seg)) return false;
            }
            s.pos = end;
            return true;
        }
        // Phase 1 claimed span (logical): refuse to write past it; the
        // scheduler parks the request (waiting_expand) and retries grow_span.
        if (span_claimed_[slot] && s.pos + n_tokens > leases_[slot].span_ctx) return false;
        s.pos += n_tokens;
        return true;
    }

    if (span_claimed_[slot]) {
        // Claimed resident span: every page up to span_ctx was pre-allocated
        // by claim_span/grow_span (or shared by share_prefix). Never allocate
        // beyond it in Phase 1 — fail cleanly so the scheduler can park the
        // request (waiting_expand) and retry grow_span.
        const uint64_t end = s.pos + n_tokens;
        if (end > leases_[slot].span_ctx) return false;
        const uint32_t last_page = uint32_t((end - 1) / layout_.page_tokens);
        for (uint32_t p = uint32_t(s.pos / layout_.page_tokens); p <= last_page; ++p) {
            if (s.pages[p] < 0) return false; // hole in the claimed span: refuse
        }
        // fall through to the shared-page guard below, which will throw if
        // the partial page at s.pos is shared; the allocation path then finds
        // every needed page already present and allocates nothing.
    }

    // Never write into a page another slot still references (share_prefix
    // invariant): the partially-filled page at s.pos must be private.
    if (s.pos % layout_.page_tokens != 0) {
        const int32_t cur = s.pages[size_t(s.pos / layout_.page_tokens)];
        if (cur >= 0 && page_refcount(cur) > 1u) {
            throw std::logic_error("TokenPool::append: slot " + std::to_string(slot) +
                                   " would write into shared page at pos " +
                                   std::to_string(s.pos));
        }
    }

    // page indices that would become live: every page boundary crossed,
    // starting at s.pos (a boundary itself means the page at that index).
    std::vector<uint32_t> need;
    const uint64_t end = s.pos + n_tokens;
    uint64_t t = (s.pos % layout_.page_tokens == 0)
        ? s.pos
        : (s.pos - s.pos % layout_.page_tokens) + layout_.page_tokens;
    for (; t < end; t += layout_.page_tokens) {
        const uint32_t idx = uint32_t(t / layout_.page_tokens);
        if (s.pages[idx] < 0) need.push_back(idx);
    }

    // secure every new page BEFORE mutating the slot (a failed append must
    // leave the slot untouched)
    std::vector<std::pair<uint32_t, int32_t>> got;
    got.reserve(need.size());
    for (uint32_t idx : need) {
        const int32_t base = arena_.kv_page_alloc(page_granules_);
        if (base < 0) {
            for (const auto& [i, b] : got) {
                arena_.kv_page_free(b, page_granules_);
            }
            return false;
        }
        got.emplace_back(idx, base);
    }
    // `need` is ascending: publish [first, last] in ONE contiguous H2D copy
    // (entries in between are already live and their mirror values are current).
    const size_t row = size_t(slot) * max_pages_;
    for (const auto& [idx, base] : got) {
        s.pages[idx] = base;
        pages_[base] = PageEntry{base, page_granules_, 1};
        ++resident_pages_used_;
        if (resident_pages_free_ > 0u) --resident_pages_free_;
        ++resident_slot_refs_;
        table_mirror_[row + idx] = base;
    }
    if (!got.empty()) publish_rows(slot, got.front().first, got.back().first + 1u);
    s.pos += n_tokens;
    sync_lease(slot); // no-op page-wise when claimed (pages already present)
    return true;
}

void TokenPool::rollback(uint32_t slot, uint64_t new_pos, rt::StreamHandle stream) {
    if (slot >= cfg_.n_slots) {
        throw std::runtime_error("TokenPool::rollback: bad slot " + std::to_string(slot));
    }
    SlotEntry& s = slots_[slot];
    if (new_pos > s.pos) {
        throw std::runtime_error("TokenPool::rollback: new_pos " + std::to_string(new_pos) +
                                 " > current pos " + std::to_string(s.pos));
    }
    if (host_tiered()) {
        // Every block at or beyond new_pos/4 is either dead or open again; the
        // cold store keeps the (authoritative) bytes, the hot entries go away.
        // Only blocks up to ceil(old_pos/4) can have been written or promoted
        // before rollback, so bounding by end_block avoids memsetting the
        // entire leased span.
        // The lease span is unchanged by a rollback (release frees it).
        const uint64_t old_pos = s.pos;
        const uint32_t end_block = uint32_t((old_pos + kQsaBlockSize - 1) / kQsaBlockSize);
        s.pos = new_pos;
        if (shared_host_pool()) {
            // Shared: invalidate only wholly-dead blocks [ceil(new_pos/4), end_block);
            // the partial block stays (append writes through to hot anyway).
            const uint32_t first_dead_block =
                uint32_t((new_pos + kQsaBlockSize - 1) / kQsaBlockSize);
            invalidate_hot(slot, first_dead_block, end_block, stream);
        } else {
            invalidate_hot(slot, uint32_t(new_pos / kQsaBlockSize), end_block, stream);
        }
        return;
    }
    if (span_claimed_[slot]) {
        // Claimed span: rollback is cursor-only. The leased pages (incl.
        // headroom past pos) stay allocated and in the page table — they are
        // already reserved against the pool, speculative re-append overwrites
        // them token by token, and release_span is what frees them. (Legacy
        // unclaimed rollback frees tail pages below, unchanged.)
        s.pos = new_pos;
        return;
    }
    // free pages whose FIRST token is >= new_pos: the page containing
    // new_pos-1 stays (its tail beyond the cut is logically dead, `pos`
    // marks the live length). first_dead = 1 + floor((new_pos-1)/page).
    const uint32_t first_dead =
        new_pos == 0 ? 0 : uint32_t((new_pos - 1) / layout_.page_tokens) + 1;
    uint32_t lo = max_pages_, hi = 0;
    for (uint32_t p = first_dead; p < max_pages_; ++p) {
        if (s.pages[p] >= 0) {
            drop_page(slot, p);
            lo = std::min(lo, p);
            hi = p + 1u;
        }
    }
    publish_rows(slot, lo, hi);
    s.pos = new_pos;
    sync_lease(slot);
}

void TokenPool::free_slot(uint32_t slot) {
    if (slot >= cfg_.n_slots) {
        throw std::runtime_error("TokenPool::free_slot: bad slot " + std::to_string(slot));
    }
    SlotEntry& s = slots_[slot];
    if (host_tiered()) {
        if (shared_host_pool()) {
            // Invalidate ONLY this slot's leased global block range BEFORE
            // clearing the lease so other active slots' hot entries survive
            // untouched, and repeated free_slot/release_span calls are no-ops.
            invalidate_hot(slot, 0);
            shared_free_run(slot);
            s.pos = 0;
            return;
        }
        s.pos = 0;
        invalidate_hot(slot, 0);
        leases_[slot] = KvLease{}; // legacy reset also drops the logical lease
        span_claimed_[slot] = 0;
        return;
    }
    uint32_t lo = max_pages_, hi = 0;
    for (uint32_t p = 0; p < max_pages_; ++p) {
        if (s.pages[p] >= 0) {
            drop_page(slot, p);
            lo = std::min(lo, p);
            hi = p + 1u;
        }
    }
    publish_rows(slot, lo, hi);
    s.pos = 0;
    leases_[slot] = KvLease{};
    span_claimed_[slot] = 0; // legacy reset: a later append allocates as before
}

uint8_t* TokenPool::cold_block_host(uint32_t slot, uint32_t layer, uint64_t local_blk) const {
    if (!host_tiered() || cold_kv_.host == nullptr) return nullptr;
    if (slot >= cfg_.n_slots || layer >= layout_.qsa_layers) return nullptr;
    uint64_t blk = 0;
    if (shared_host_pool()) {
        // Phase 2b span bound: only blocks inside this stream's own lease
        // are addressable; anything past it would alias a neighbour's range.
        const KvLease& l = leases_[slot];
        if (l.n_seg == 0) return nullptr;
        if (local_blk >= (uint64_t(l.span_ctx) + kQsaBlockSize - 1u) / kQsaBlockSize)
            return nullptr;
        blk = uint64_t(span_start_blocks_[slot]) + local_blk; // pool-wide block
        if (blk >= max_blocks_) return nullptr;
    } else {
        if (local_blk >= max_blocks_) return nullptr;
        const uint64_t ls = uint64_t(slot) * layout_.qsa_layers + layer;
        blk = ls * max_blocks_ + local_blk;
        return static_cast<uint8_t*>(cold_kv_.host) + blk * kv_block_bytes_;
    }
    const uint64_t idx = uint64_t(layer) * max_blocks_ + blk;
    return static_cast<uint8_t*>(cold_kv_.host) + idx * kv_block_bytes_;
}

uint8_t* TokenPool::bkey_block_dev(uint32_t slot, uint32_t layer, uint64_t local_blk) const {
    if (!host_tiered() || bkey_dev_.dev == nullptr) return nullptr;
    if (slot >= cfg_.n_slots || layer >= layout_.qsa_layers) return nullptr;
    uint64_t blk = 0;
    if (shared_host_pool()) {
        // Phase 2b span bound: only blocks inside this stream's own lease
        // are addressable; anything past it would alias a neighbour's range.
        const KvLease& l = leases_[slot];
        if (l.n_seg == 0) return nullptr;
        if (local_blk >= (uint64_t(l.span_ctx) + kQsaBlockSize - 1u) / kQsaBlockSize)
            return nullptr;
        blk = uint64_t(span_start_blocks_[slot]) + local_blk; // pool-wide block
        if (blk >= max_blocks_) return nullptr;
    } else {
        if (local_blk >= max_blocks_) return nullptr;
        const uint64_t ls = uint64_t(slot) * layout_.qsa_layers + layer;
        blk = ls * max_blocks_ + local_blk;
        return static_cast<uint8_t*>(bkey_dev_.dev) + blk * uint64_t(layout_.bkey_rec_bytes);
    }
    const uint64_t idx = uint64_t(layer) * max_blocks_ + blk;
    return static_cast<uint8_t*>(bkey_dev_.dev) + idx * uint64_t(layout_.bkey_rec_bytes);
}

void TokenPool::invalidate_hot_global_range(uint32_t gblk_lo, uint32_t gblk_hi,
                                            rt::StreamHandle stream) {
    if (!host_tiered() || !shared_host_pool()) return;
    const uint32_t lo = std::min(gblk_lo, max_blocks_);
    const uint32_t hi = std::min(gblk_hi, max_blocks_);
    if (lo >= hi) return;
    const uint32_t n_layers = layout_.qsa_layers;
    int32_t* dir = hot_dir_dev();
    for (uint32_t layer = 0; layer < n_layers; ++layer) {
        // Hot slots whose global block id falls in [lo, hi) become orphans
        // (hot_owner[s] >= 0 && hot_dir[owner] != s), which the plan kernels
        // heal and reclaim without disturbing any other active slot's entries.
        device_.fill_i32(dir + uint64_t(layer) * max_blocks_ + lo, -1, hi - lo, stream);
    }
}

void TokenPool::invalidate_hot(uint32_t slot, uint32_t first_dead_block, uint32_t end_block,
                               rt::StreamHandle stream) {
    if (!host_tiered()) return;
    if (slot >= cfg_.n_slots) {
        throw std::runtime_error("TokenPool::invalidate_hot: bad slot " + std::to_string(slot));
    }
    if (shared_host_pool()) {
        const KvLease& l = leases_[slot];
        if (l.n_seg == 0) return;
        const uint32_t span_blocks = host_span_blocks(l.start_seg, l.n_seg);
        const uint32_t hi = std::min(end_block, span_blocks);
        if (first_dead_block >= hi) return;
        const uint32_t base = span_start_blocks_[slot];
        invalidate_hot_global_range(base + first_dead_block, base + hi, stream);
        return;
    }
    const uint32_t n_layers = layout_.qsa_layers;
    const int32_t* dir = hot_dir_dev();
    uint32_t* clock = hot_clock_dev();
    const uint32_t b0 = std::min(first_dead_block, max_blocks_);
    const uint32_t hi = std::min(end_block, max_blocks_);
    for (uint32_t layer = 0; layer < n_layers; ++layer) {
        const uint64_t ls = uint64_t(slot) * n_layers + layer;
        // hot slots whose block id is >= b0 become orphans: the plan kernel
        // treats `hot_owner[s] >= 0 && hot_dir[owner] != s` as free.
        if (b0 < hi) {
            device_.fill_i32(const_cast<int32_t*>(dir) + ls * max_blocks_ + b0, -1,
                             hi - b0, stream);
        }
        device_.fill_i32(clock + ls, 0, 1, stream);
    }
}

void TokenPool::reset_hot_cache() {
    if (!host_tiered()) return;
    if (shared_host_pool()) {
        const uint64_t n_layers = layout_.qsa_layers;
        device_.fill_i32(hot_dir_.dev, -1, n_layers * max_blocks_);
        device_.fill_i32(hot_owner_.dev, -1, n_layers * cfg_.hot_blocks_per_layer);
        device_.fill_i32(hot_clock_.dev, 0, n_layers);
        return;
    }
    for (uint32_t slot = 0; slot < cfg_.n_slots; ++slot) invalidate_hot(slot, 0);
}

uint64_t TokenPool::share_prefix(uint32_t dst, uint32_t src, uint64_t upto_tokens) {
    if (dst >= cfg_.n_slots || src >= cfg_.n_slots) {
        throw std::runtime_error("TokenPool::share_prefix: bad slot");
    }
    // HostTiered keeps K/V per slot (a shared page table would alias the
    // directories); prefix sharing is a VramOnly feature. Report "no prefix".
    if (host_tiered()) return 0;
    SlotEntry& d = slots_[dst];
    const SlotEntry& s = slots_[src];
    if (d.pos != 0) return 0;                    // dst must be empty
    if (upto_tokens > s.pos) upto_tokens = s.pos; // clamp to what src has
    const uint32_t whole = uint32_t(upto_tokens / layout_.page_tokens); // complete pages
    if (whole == 0) return 0;
    for (uint32_t p = 0; p < whole; ++p) {
        if (s.pages[p] < 0) return 0; // src page missing: refuse
    }
    // Phase 1: create dst's lease over the prefix pages. A dst that was
    // claim_span()ed but not yet written (pos==0, pages pre-allocated) must
    // give those pages back first — overwriting them here would leak their
    // arena granules and refcounts. Validation above already passed, so a
    // failure return never disturbs dst. The claimed flag is preserved: a
    // claimed dst stays claimed (now over the shared pages, span = whole
    // pages) and must grow_span() before appending past the prefix, while an
    // unclaimed dst keeps the legacy append-allocates behaviour.
    SlotEntry& dmut = slots_[dst];
    uint32_t dropped_hi = 0;
    for (uint32_t p = 0; p < max_pages_; ++p) {
        if (dmut.pages[p] >= 0) {
            drop_page(dst, p);
            dropped_hi = p + 1u;
        }
    }
    const size_t row = size_t(dst) * max_pages_;
    for (uint32_t p = 0; p < whole; ++p) {
        const int32_t base = s.pages[p];
        d.pages[p] = base;
        PageEntry& e = pages_[base];
        if (e.refcount == 1u) ++resident_shared_pages_;
        ++e.refcount;
        ++resident_slot_refs_;
        table_mirror_[row + p] = base;
    }
    publish_rows(dst, 0u, std::max(whole, dropped_hi));
    d.pos = uint64_t(whole) * layout_.page_tokens;
    sync_lease(dst);
    return d.pos;
}

// ---------------------------------------------------------------------------
// Span leases (Phase 0/1). Resident pages are arena granule runs tracked by
// pages_ (refcount>=1 per live granule base); the lease list mirrors the
// slot's page-table entries in logical order.
// ---------------------------------------------------------------------------

uint32_t TokenPool::live_page_extent(uint32_t slot) const {
    const SlotEntry& s = slots_[slot];
    for (uint32_t p = max_pages_; p-- > 0;) {
        if (s.pages[p] >= 0) return p + 1u;
    }
    return 0;
}

void TokenPool::sync_lease(uint32_t slot) {
    if (host_tiered()) return; // host lease is maintained logically, not from pages
    KvLease& l = leases_[slot];
    l.start_seg = 0;
    l.n_seg = 0;
    l.pages.clear();
    for (int32_t base : slots_[slot].pages) {
        if (base >= 0) l.pages.push_back(uint32_t(base));
    }
    l.span_ctx = uint32_t(l.pages.size()) * layout_.page_tokens;
}

bool TokenPool::add_resident_pages(uint32_t stream, uint32_t add_pages) {
    SlotEntry& s = slots_[stream];
    const uint32_t extent = live_page_extent(stream);
    if (extent + add_pages > max_pages_) return false; // per-stream span cap
    // Secure every page BEFORE mutating the slot (append()'s discipline):
    // a failed claim/grow leaves lease, table, refcounts and pos untouched.
    std::vector<int32_t> got;
    got.reserve(add_pages);
    for (uint32_t i = 0; i < add_pages; ++i) {
        const int32_t base = arena_.kv_page_alloc(page_granules_);
        if (base < 0) {
            for (int32_t b : got) arena_.kv_page_free(b, page_granules_);
            return false;
        }
        got.push_back(base);
    }
    const size_t row = size_t(stream) * max_pages_;
    for (uint32_t i = 0; i < add_pages; ++i) {
        const uint32_t idx = extent + i;
        s.pages[idx] = got[i];
        pages_[got[i]] = PageEntry{got[i], page_granules_, 1};
        ++resident_pages_used_;
        if (resident_pages_free_ > 0u) --resident_pages_free_;
        ++resident_slot_refs_;
        table_mirror_[row + idx] = got[i];
    }
    publish_rows(stream, extent, extent + add_pages);
    return true;
}

// ---------------------------------------------------------------------------
// Phase 2 shared host pool: contiguous segment spans over seg_owner_.
// Invariant: a segment is owned by at most one stream; a lease's [start_seg,
// start_seg+n_seg) is exactly the segments it owns; span_start_blocks_ is
// start_seg * host_seg_blocks_ for a leased stream and 0 for an unleased one.
// ---------------------------------------------------------------------------

void TokenPool::publish_span_start(uint32_t stream) {
    if (!shared_host_pool() || span_start_dev_.dev == nullptr) return;
    if (stream >= span_start_blocks_.size()) return;
    device_.memcpy_h2d(static_cast<uint8_t*>(span_start_dev_.dev) + uint64_t(stream) * 4ull,
                       &span_start_blocks_[stream], 4ull);
}

uint32_t TokenPool::host_seg_tokens_at(uint32_t seg) const {
    const uint64_t start = uint64_t(seg) * host_seg_blocks_;
    if (start >= max_blocks_) return 0;
    const uint64_t end = std::min<uint64_t>(max_blocks_, start + host_seg_blocks_);
    return uint32_t((end - start) * kQsaBlockSize);
}

uint32_t TokenPool::host_span_blocks(uint32_t start_seg, uint32_t n_seg) const {
    const uint64_t start = uint64_t(start_seg) * host_seg_blocks_;
    if (start >= max_blocks_ || n_seg == 0) return 0;
    const uint64_t end = std::min<uint64_t>(
        max_blocks_, (uint64_t(start_seg) + n_seg) * host_seg_blocks_);
    return end > start ? uint32_t(end - start) : 0u;
}

uint32_t TokenPool::host_span_tokens(uint32_t start_seg, uint32_t n_seg) const {
    const uint64_t start_tok = uint64_t(start_seg) * host_seg_tokens_;
    const uint64_t block_tok = uint64_t(host_span_blocks(start_seg, n_seg)) * kQsaBlockSize;
    const uint64_t end_tok = std::min<uint64_t>(cfg_.max_ctx_tokens, start_tok + block_tok);
    return end_tok > start_tok ? uint32_t(end_tok - start_tok) : 0u;
}

bool TokenPool::shared_find_run(uint32_t want, uint32_t& start_seg) const {
    if (want == 0 || want > n_segments_) return false;
    uint32_t run = 0;
    for (uint32_t s = 0; s < n_segments_; ++s) {
        if (seg_owner_[s] < 0) {
            if (++run == want) {
                start_seg = s + 1u - want;
                return true;
            }
        } else {
            run = 0;
        }
    }
    return false;
}

bool TokenPool::shared_find_reloc_run(uint32_t stream, uint32_t want,
                                      uint32_t& start_seg) const {
    if (want == 0 || want > n_segments_) return false;
    uint32_t run = 0;
    for (uint32_t s = 0; s < n_segments_; ++s) {
        if (seg_owner_[s] < 0 || seg_owner_[s] == int32_t(stream)) {
            if (++run == want) {
                start_seg = s + 1u - want;
                return true;
            }
        } else {
            run = 0;
        }
    }
    return false;
}

bool TokenPool::shared_range_free(uint32_t start_seg, uint32_t n_seg) const {
    if (uint64_t(start_seg) + n_seg > n_segments_) return false;
    const uint32_t end = start_seg + n_seg; // <= n_segments_: cannot overflow
    for (uint32_t s = start_seg; s < end; ++s) {
        if (seg_owner_[s] >= 0) return false;
    }
    return true;
}

bool TokenPool::shared_claim_fresh(uint32_t stream, uint32_t want) {
    if (want == 0) return true; // true no-op: no lease, no publish
    uint32_t start_seg = 0;
    if (!shared_find_run(want, start_seg)) return false; // untouched on failure
    for (uint32_t s = start_seg; s < start_seg + want; ++s) {
        seg_owner_[s] = int32_t(stream);
    }
    KvLease& l = leases_[stream];
    l.start_seg = start_seg;
    l.n_seg = want;
    l.span_ctx = host_span_tokens(start_seg, want);
    span_claimed_[stream] = 1;
    span_start_blocks_[stream] = uint32_t(uint64_t(start_seg) * host_seg_blocks_);
    publish_span_start(stream);
    return true;
}

bool TokenPool::shared_grow_forward(uint32_t stream, uint32_t add) {
    if (add == 0) return true; // no-op success
    KvLease& l = leases_[stream];
    if (l.n_seg == 0) return shared_claim_fresh(stream, add); // grow == claim when unleased
    const uint32_t next = l.start_seg + l.n_seg;
    if (shared_range_free(next, add)) {
        for (uint32_t s = next; s < next + add; ++s) {
            seg_owner_[s] = int32_t(stream);
        }
        l.n_seg += add;
        l.span_ctx = host_span_tokens(l.start_seg, l.n_seg);
        span_claimed_[stream] = 1;
        // Newly claimed tail segments start clean in hot_dir; existing live blocks stay hot.
        const uint32_t next_blk = uint32_t(uint64_t(next) * host_seg_blocks_);
        const uint32_t add_blks = host_span_blocks(next, add);
        invalidate_hot_global_range(next_blk, next_blk + add_blks);
        publish_span_start(stream); // start unchanged; keeps device mirror authoritative
        return true;
    }

    // Forward run unavailable or hits the pool edge: relocate to the lowest
    // contiguous run of (l.n_seg + add) segments that are free or already
    // owned by `stream`. Deterministic so trunk and MTP mirror pools agree.
    const uint64_t new_n64 = uint64_t(l.n_seg) + add;
    if (new_n64 > n_segments_) return false;
    const uint32_t new_n = uint32_t(new_n64);
    uint32_t new_start = 0;
    if (!shared_find_reloc_run(stream, new_n, new_start)) return false;

    const uint64_t old_base_blk = uint64_t(l.start_seg) * host_seg_blocks_;
    const uint64_t new_base_blk = uint64_t(new_start) * host_seg_blocks_;
    const uint64_t live_blocks =
        (slots_[stream].pos + kQsaBlockSize - 1u) / kQsaBlockSize;
    const uint64_t used_blocks =
        std::min(live_blocks, uint64_t(host_span_blocks(l.start_seg, l.n_seg)));

    if (used_blocks > 0 && new_base_blk != old_base_blk) {
        const uint32_t n_qsa = layout_.qsa_layers;
        device_.sync_device();
        if (cold_kv_.host != nullptr) {
            const uint64_t move_bytes = used_blocks * kv_block_bytes_;
            uint8_t* cold_base = static_cast<uint8_t*>(cold_kv_.host);
            for (uint32_t il = 0; il < n_qsa; ++il) {
                uint8_t* layer_base =
                    cold_base + uint64_t(il) * max_blocks_ * kv_block_bytes_;
                std::memmove(layer_base + new_base_blk * kv_block_bytes_,
                             layer_base + old_base_blk * kv_block_bytes_,
                             size_t(move_bytes));
            }
        }
        if (bkey_dev_.dev != nullptr) {
            const uint64_t bkey_blk_bytes = uint64_t(layout_.bkey_rec_bytes);
            const uint64_t move_bytes = used_blocks * bkey_blk_bytes;
            uint8_t* bkey_base = static_cast<uint8_t*>(bkey_dev_.dev);
            if (device_.is_null()) {
                for (uint32_t il = 0; il < n_qsa; ++il) {
                    uint8_t* layer_base =
                        bkey_base + uint64_t(il) * max_blocks_ * bkey_blk_bytes;
                    std::memmove(layer_base + new_base_blk * bkey_blk_bytes,
                                 layer_base + old_base_blk * bkey_blk_bytes,
                                 size_t(move_bytes));
                }
            } else {
                // Stage one layer at a time through host memory so overlapping
                // source/destination spans (new_start < old_start < new_start + new_n)
                // move safely without transient VRAM spikes.
                std::vector<uint8_t> tmp(static_cast<size_t>(move_bytes));
                for (uint32_t il = 0; il < n_qsa; ++il) {
                    uint8_t* layer_base =
                        bkey_base + uint64_t(il) * max_blocks_ * bkey_blk_bytes;
                    device_.memcpy_d2h(tmp.data(),
                                       layer_base + old_base_blk * bkey_blk_bytes,
                                       move_bytes);
                    device_.memcpy_h2d(layer_base + new_base_blk * bkey_blk_bytes,
                                       tmp.data(), move_bytes);
                }
            }
        }
    }

    // Shared hot_dir is indexed by global block id: invalidate both the old
    // span and the destination span (every segment in both ranges is either
    // free or owned by `stream`, so no other active slot's hot entries are touched).
    if (new_base_blk != old_base_blk) {
        const uint32_t old_span_blks = host_span_blocks(l.start_seg, l.n_seg);
        const uint32_t new_span_blks = host_span_blocks(new_start, new_n);
        invalidate_hot_global_range(uint32_t(old_base_blk),
                                    uint32_t(old_base_blk) + old_span_blks);
        invalidate_hot_global_range(uint32_t(new_base_blk),
                                    uint32_t(new_base_blk) + new_span_blks);
    }

    const uint32_t old_end = std::min(n_segments_, l.start_seg + l.n_seg);
    for (uint32_t s = l.start_seg; s < old_end; ++s) {
        if (seg_owner_[s] == int32_t(stream)) seg_owner_[s] = -1;
    }
    for (uint32_t s = new_start; s < new_start + new_n; ++s) {
        seg_owner_[s] = int32_t(stream);
    }
    l.start_seg = new_start;
    l.n_seg = new_n;
    l.span_ctx = host_span_tokens(new_start, new_n);
    span_claimed_[stream] = 1;
    span_start_blocks_[stream] = uint32_t(new_base_blk);
    publish_span_start(stream);
    return true;
}

void TokenPool::shared_free_run(uint32_t stream) {
    KvLease& l = leases_[stream];
    if (l.n_seg > 0) {
        const uint32_t end = std::min(n_segments_, l.start_seg + l.n_seg);
        for (uint32_t s = l.start_seg; s < end; ++s) {
            if (seg_owner_[s] == int32_t(stream)) seg_owner_[s] = -1;
        }
    }
    leases_[stream] = KvLease{};
    span_claimed_[stream] = 0;
    if (stream < span_start_blocks_.size()) span_start_blocks_[stream] = 0;
    publish_span_start(stream);
}

bool TokenPool::claim_span(uint32_t stream, uint32_t need_pages, uint32_t min_pages) {
    if (stream >= cfg_.n_slots) {
        throw std::runtime_error("TokenPool::claim_span: bad stream " +
                                 std::to_string(stream));
    }
    const uint32_t want = std::max(need_pages, min_pages);
    if (host_tiered()) {
        if (shared_host_pool()) {
            // Phase 2: fresh lease = first-fit contiguous run; want==0 is a
            // true no-op. An already-leased stream forward-appends `want`
            // (Phase 1 additive claim semantics; the scheduler claims only
            // the deficit on a partial lease, and moving a live span would
            // orphan the KV already written at its start).
            if (want == 0) return true;
            if (leases_[stream].n_seg > 0) return shared_grow_forward(stream, want);
            return shared_claim_fresh(stream, want);
        }
        // Phase 1 host: logical segments only. Bounded by this slot's legacy
        // cold-store token capacity; no pool-wide contention, store untouched.
        const uint64_t cap_tokens = uint64_t(max_blocks_) * kQsaBlockSize;
        KvLease& l = leases_[stream];
        const uint64_t want_tokens = l.span_ctx + uint64_t(want) * kKvHostSegmentTokens;
        if (want_tokens > cap_tokens) return false;
        const uint32_t segs_per_slot =
            uint32_t((cap_tokens + kKvHostSegmentTokens - 1) / kKvHostSegmentTokens);
        if (l.n_seg == 0 && want > 0) l.start_seg = stream * segs_per_slot;
        l.n_seg += want;
        l.span_ctx = uint32_t(uint64_t(l.n_seg) * kKvHostSegmentTokens);
        span_claimed_[stream] = 1;
        return true;
    }
    if (want > 0 && !add_resident_pages(stream, want)) return false;
    span_claimed_[stream] = 1;
    sync_lease(stream);
    return true;
}

bool TokenPool::grow_span(uint32_t stream, uint32_t add_pages) {
    if (stream >= cfg_.n_slots) {
        throw std::runtime_error("TokenPool::grow_span: bad stream " +
                                 std::to_string(stream));
    }
    if (add_pages == 0) return true;
    if (host_tiered()) {
        // Shared: forward-only append (fresh claim when unleased). Legacy:
        // logical additive claim, unchanged.
        if (shared_host_pool()) return shared_grow_forward(stream, add_pages);
        return claim_span(stream, add_pages, 0);
    }
    if (!add_resident_pages(stream, add_pages)) return false;
    span_claimed_[stream] = 1;
    sync_lease(stream);
    return true;
}

bool TokenPool::claim_span_at(uint32_t stream, uint32_t start_seg, uint32_t n_seg) {
    if (stream >= cfg_.n_slots) {
        throw std::runtime_error("TokenPool::claim_span_at: bad stream " +
                                 std::to_string(stream));
    }
    // Exact ranges exist only in the shared pool (seg_owner_); elsewhere
    // this is an atomic no-op failure (lease/owner/pos untouched).
    if (!shared_host_pool()) return false;
    KvLease& l = leases_[stream];
    if (l.n_seg > 0) {
        if (start_seg != l.start_seg) return false; // fully atomic
        if (n_seg <= l.n_seg) return true;          // no-op, incl. n_seg == 0
        // Exact-range grow: only extend in-place at start_seg (never relocate).
        if (!shared_range_free(l.start_seg + l.n_seg, n_seg - l.n_seg)) return false;
        return shared_grow_forward(stream, n_seg - l.n_seg);
    }
    if (n_seg == 0) return start_seg <= n_segments_; // empty claim at a valid range
    if (!shared_range_free(start_seg, n_seg)) return false; // fully atomic
    // Mark the exact range, mirroring shared_claim_fresh's bookkeeping.
    const uint32_t end = start_seg + n_seg; // in-pool: checked above
    for (uint32_t s = start_seg; s < end; ++s) {
        seg_owner_[s] = int32_t(stream);
    }
    l.start_seg = start_seg;
    l.n_seg = n_seg;
    l.span_ctx = host_span_tokens(start_seg, n_seg);
    span_claimed_[stream] = 1;
    span_start_blocks_[stream] = uint32_t(uint64_t(start_seg) * host_seg_blocks_);
    publish_span_start(stream);
    return true;
}

bool TokenPool::can_grow_span(uint32_t stream, uint32_t add_seg) const {
    // Const predicate (cf. span_ctx/span_start_blocks): a bad stream is
    // false rather than the throw grow_span() would raise.
    if (stream >= cfg_.n_slots) return false;
    if (add_seg == 0) return true; // grow_span's no-op success, every layout
    if (host_tiered()) {
        if (shared_host_pool()) {
            const KvLease& l = leases_[stream];
            if (l.n_seg == 0) {
                uint32_t start_seg = 0;
                return shared_find_run(add_seg, start_seg); // == fresh claim
            }
            if (shared_range_free(l.start_seg + l.n_seg, add_seg)) return true;
            const uint64_t new_n64 = uint64_t(l.n_seg) + add_seg;
            if (new_n64 > n_segments_) return false;
            uint32_t new_start = 0;
            return shared_find_reloc_run(stream, uint32_t(new_n64), new_start);
        }
        // Legacy host: grow_span delegates to claim_span, whose only
        // failure condition is exceeding this slot's token capacity.
        const uint64_t cap_tokens = uint64_t(max_blocks_) * kQsaBlockSize;
        return uint64_t(leases_[stream].span_ctx) +
                   uint64_t(add_seg) * kKvHostSegmentTokens <=
               cap_tokens;
    }
    // Resident: add_resident_pages' per-stream page cap plus whole free
    // arena pages (the O(1) free-page counter free_tokens() uses).
    if (uint64_t(live_page_extent(stream)) + add_seg > max_pages_) return false;
    return uint64_t(add_seg) <= resident_pages_free_;
}

void TokenPool::release_span(uint32_t stream) {
    if (stream >= cfg_.n_slots) {
        throw std::runtime_error("TokenPool::release_span: bad stream " +
                                 std::to_string(stream));
    }
    if (host_tiered()) {
        if (shared_host_pool()) {
            // Invalidate ONLY this stream's leased global block range BEFORE
            // freeing the segment run, then reset pos and device span start.
            // No-op when the stream holds no lease.
            if (leases_[stream].n_seg == 0 && !span_claimed_[stream]) return;
            invalidate_hot(stream, 0);
            shared_free_run(stream);
            slots_[stream].pos = 0;
            return;
        }
        // Lease-only: pos and the per-slot cold store are reset via
        // free_slot()/reset_slot(), exactly as before Phase 1.
        leases_[stream] = KvLease{};
        span_claimed_[stream] = 0;
        return;
    }
    free_slot(stream); // drops every page refcount-aware, pos->0, lease cleared
}

uint32_t TokenPool::span_ctx(uint32_t stream) const {
    if (stream >= cfg_.n_slots) return 0;
    return leases_[stream].span_ctx;
}

uint64_t TokenPool::pool_tokens() const {
    // The shared pool is exactly the configured context budget. The arena may
    // carry a few spare pages (pages_for(max_ctx) + n_slots) to absorb allocation
    // edges, but they are not part of any stream's span contract: spans and
    // admission derive from max_ctx / streams (block-aligned), not from the
    // page-rounded arena capacity.
    return cfg_.max_ctx_tokens;
}

uint32_t TokenPool::used_units() const {
    if (!host_tiered()) {
        // Distinct live physical pages: a page shared by N leases counts once
        // pool-wide (per-stream span_ctx counts it in each stream instead).
        return uint32_t(resident_pages_used_);
    }
    uint32_t used = 0;
    for (uint32_t i = 0; i < cfg_.n_slots; ++i) {
        if (shared_host_pool()) {
            used += leases_[i].n_seg; // host exclusive: no sharing, sum of leases
        } else if (span_claimed_[i]) {
            used += leases_[i].n_seg;
        } else {
            used += uint32_t((slots_[i].pos + kKvHostSegmentTokens - 1) /
                             kKvHostSegmentTokens);
        }
    }
    return used;
}

uint32_t TokenPool::unit_tokens() const {
    if (!host_tiered()) return layout_.page_tokens;
    return shared_host_pool() ? host_seg_tokens_ : kKvHostSegmentTokens;
}

uint64_t TokenPool::k_off(uint32_t layer, uint32_t tok) const {
    return uint64_t(layer) * layout_.layer_stride + uint64_t(tok) * layout_.k_tok_bytes;
}

uint64_t TokenPool::v_off(uint32_t layer, uint32_t tok) const {
    return uint64_t(layer) * layout_.layer_stride +
           uint64_t(layout_.k_tok_bytes) * layout_.page_tokens +
           uint64_t(tok) * layout_.v_tok_bytes;
}

uint64_t TokenPool::bkey_off(uint32_t layer, uint32_t block) const {
    return uint64_t(layer) * layout_.layer_stride +
           uint64_t(layout_.k_tok_bytes + layout_.v_tok_bytes) * layout_.page_tokens +
           uint64_t(block) * (layout_.bkey_layer_bytes / layout_.blocks_per_page);
}

uint64_t TokenPool::capacity_tokens() const {
    if (host_tiered()) {
        if (shared_host_pool()) return cfg_.max_ctx_tokens; // one shared pool
        // Block-dense per-slot cold store: every slot owns max_blocks * 4 tokens.
        return uint64_t(cfg_.n_slots) * max_blocks_ * kQsaBlockSize;
    }
    return (arena_.config().n_granules / page_granules_) * layout_.page_tokens;
}

uint64_t TokenPool::free_tokens() const {
    if (host_tiered()) {
        if (shared_host_pool()) {
            // Exact free extent of the one pool (the final segment may be
            // partial when max_ctx is not block-aligned).
            uint64_t free = 0;
            for (uint32_t s = 0; s < n_segments_; ++s) {
                if (seg_owner_[s] < 0) free += host_span_tokens(s, 1u);
            }
            return free;
        }
        const uint64_t per_slot = uint64_t(max_blocks_) * kQsaBlockSize;
        uint64_t f = 0;
        for (const auto& s : slots_) f += (s.pos < per_slot) ? (per_slot - s.pos) : 0u;
        return f;
    }
    // Whole free pages only (a slot's partially-filled last page is not counted:
    // conservative). O(1): mirrors the arena's free-page count maintained on
    // every page alloc/free instead of walking the granule bitmap.
    return resident_pages_free_ * layout_.page_tokens;
}

uint64_t TokenPool::append_cost_tokens(uint32_t slot, uint64_t n_tokens) const {
    if (slot >= cfg_.n_slots || n_tokens == 0) return 0;
    if (host_tiered()) {
        if (shared_host_pool()) {
            // A host span is pre-claimed: appending inside it is free (no page
            // or segment allocation). Only the part past span_ctx needs a new
            // segment. This is what lets the decode budget see a full 262K
            // claimed pool as "0 cost" instead of parking every slot.
            const KvLease& l = leases_[slot];
            const uint64_t end = slots_[slot].pos + n_tokens;
            if (l.n_seg == 0) return n_tokens; // auto-claim path
            if (end <= l.span_ctx) return 0;
            return end - l.span_ctx;
        }
        return n_tokens; // legacy per-slot HostTiered (MTP shadow)
    }
    const SlotEntry& s = slots_[slot];
    const uint64_t end = s.pos + n_tokens;
    uint64_t t = (s.pos % layout_.page_tokens == 0)
        ? s.pos
        : (s.pos - s.pos % layout_.page_tokens) + layout_.page_tokens;
    uint64_t new_pages = 0;
    for (; t < end; t += layout_.page_tokens) {
        const uint64_t idx = t / layout_.page_tokens;
        if (idx >= max_pages_ || s.pages[idx] < 0) ++new_pages;
    }
    return new_pages * layout_.page_tokens;
}

TokenPool::PageStats TokenPool::page_stats() const {
    PageStats st{};
    if (host_tiered()) return st;
    // O(1): counters maintained by alloc/free/refcount transitions.
    st.pages = resident_pages_used_;
    st.shared_pages = resident_shared_pages_;
    st.slot_refs = resident_slot_refs_;
    return st;
}

uint32_t TokenPool::shared_pages(uint32_t slot) const {
    if (slot >= cfg_.n_slots || host_tiered()) return 0;
    uint32_t n = 0;
    for (int32_t b : slots_[slot].pages) {
        if (b >= 0 && page_refcount(b) > 1u) ++n;
    }
    return n;
}

uint32_t TokenPool::page_refcount(int32_t base) const {
    const auto it = pages_.find(base);
    return it == pages_.end() ? 0 : it->second.refcount;
}

std::string TokenPool::report() const {
    std::ostringstream o;
    o << "token pool '" << cfg_.name << "': kv=" << kv_type_name(cfg_.kv)
      << " page=" << layout_.page_tokens << " tokens (" << layout_.page_bytes << " B, "
      << page_granules_ << " granules), slots=" << cfg_.n_slots
      << ", budget=" << cfg_.max_ctx_tokens << " tokens\n";
    if (host_tiered()) {
        o << "  storage: HostTiered (bkey VRAM " << (bkey_dev_.bytes >> 20) << " MiB, hot VRAM "
          << (hot_cache_.bytes >> 20) << " MiB x " << cfg_.hot_blocks_per_layer
          << " blocks/layer, cold host " << (cold_kv_.bytes >> 20) << " MiB, block "
          << kv_block_bytes_ << " B, " << max_blocks_
          << (shared_host_pool() ? " blocks/pool (shared pool, sink " : " blocks/slot, sink ")
          << cfg_.sink_blocks << ", recent " << cfg_.recent_blocks;
        if (shared_host_pool()) {
            o << ", " << n_segments_ << " segments of " << host_seg_tokens_
              << " tokens, used " << used_units();
        }
        o << ")\n";
    }
    for (uint32_t sIdx = 0; sIdx < cfg_.n_slots; ++sIdx) {
        const SlotEntry& s = slots_[sIdx];
        uint32_t live = 0;
        for (int32_t b : s.pages) {
            if (b >= 0) ++live;
        }
        o << "  slot " << sIdx << ": pos " << s.pos << " tokens, " << live
          << " pages live, span_ctx " << leases_[sIdx].span_ctx
          << (span_claimed_[sIdx] ? " (claimed)" : " (unclaimed)") << "\n";
    }
    uint32_t shared = 0;
    for (const auto& [base, e] : pages_) {
        if (e.refcount > 1) ++shared;
    }
    o << "  pool pages: " << pages_.size() << " (" << shared << " shared), "
      << pages_.size() * page_granules_ << " granules\n";
    return o.str();
}

// ---------------------------------------------------------------------------
// SlotStates
// ---------------------------------------------------------------------------

SlotStates::SlotStates(rt::Device& device, const ModelSpec& spec, uint32_t n_slots,
                       std::string name, bool with_mtp)
    : device_(device), lay_(slot_state_layout_for(spec, with_mtp)), n_slots_(n_slots) {
    if (n_slots_ == 0) throw std::runtime_error("SlotStates: n_slots is zero");
    buf_ = device_.alloc(lay_.total_bytes * n_slots_, std::move(name) + ".state",
                         rt::MemClass::State);
}

SlotStates::~SlotStates() {
    if (buf_.dev != nullptr) device_.free(buf_);
}

void SlotStates::gdn_snapshot_to_mtp(uint32_t slot) {
    if (lay_.mtp_gdn_state_bytes == 0) return; // no MTP shadow (with_mtp == false)
    uint8_t* base = slot_ptr(slot);
    device_.memcpy_d2d(base + lay_.mtp_gdn_state_off, base + lay_.gdn_state_off,
                       lay_.gdn_state_bytes);
}

void SlotStates::gdn_restore_from_mtp(uint32_t slot) {
    if (lay_.mtp_gdn_state_bytes == 0) return;
    uint8_t* base = slot_ptr(slot);
    device_.memcpy_d2d(base + lay_.gdn_state_off, base + lay_.mtp_gdn_state_off,
                       lay_.mtp_gdn_state_bytes);
}

void SlotStates::open_keys_snapshot_to_mtp(uint32_t slot) {
    if (slot >= n_slots_) {
        throw std::runtime_error("SlotStates::open_keys_snapshot_to_mtp: bad slot " +
                                 std::to_string(slot));
    }
    if (lay_.open_keys_bytes == 0 || lay_.mtp_open_keys_bytes == 0) return;
    uint8_t* base = slot_ptr(slot);
    device_.memcpy_d2d(base + lay_.mtp_open_keys_off, base + lay_.open_keys_off,
                       lay_.open_keys_bytes);
}

void SlotStates::open_keys_restore_from_mtp(uint32_t slot) {
    if (slot >= n_slots_) {
        throw std::runtime_error("SlotStates::open_keys_restore_from_mtp: bad slot " +
                                 std::to_string(slot));
    }
    if (lay_.mtp_open_keys_bytes == 0) return;
    uint8_t* base = slot_ptr(slot);
    device_.memcpy_d2d(base + lay_.open_keys_off, base + lay_.mtp_open_keys_off,
                       lay_.mtp_open_keys_bytes);
}

} // namespace ember
