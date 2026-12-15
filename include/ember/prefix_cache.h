// ember — Phase 6A tiered prefix-reuse cache: Host RAM LRU -> SSD/NVMe `.embkv` LRU.
//
// Persists full turn-boundary qwen4exp slot snapshots (GDN recurrent state +
// conv history + PLE state + QSA KV pages + indexer block keys + optional MTP)
// so agent loops re-sending 128K-256K prompts restore in ~0.15-0.35s and
// prefill only the newly appended tokens (DESIGN §5.4, Gate G6).
//
// When ram_budget_bytes == 0 and ssd_dir is non-empty, snapshots stream
// directly GPU <-> pinned bounce buffer <-> SSD with zero host RAM footprint
// (preserving host RAM for Flash-Next's cold experts).
//
// Ancestor replacement (long agent sessions). Every save says what kind of
// boundary it is (SnapshotKind). The cached strict-prefix ancestors of a new
// snapshot T form a chain; with A1 the longest (T's parent), A2 the next:
//   * A1 is kept (the next request may extend it rather than T);
//   * A2 becomes STALE: kept while the budget allows (a "regenerate" re-sends
//     exactly A1's tokens and needs A2), evicted first under pressure, never
//     spilled to SSD; restoring it makes it live again;
//   * A3, A4, ... are SUPERSEDED: dropped from RAM at once, never spilled;
//   * a Prompt save also supersedes Generation snapshots that branched from
//     T's parent but are not a prefix of T (replies the client re-rendered,
//     e.g. reasoning stripped);
//   * Checkpoints (shared system prompt) and ancestors <= shared_prefix_tokens
//     are never stale or superseded.
// SSD entries are only marked: stale/superseded ones are evicted first under
// SSD pressure, and superseded ones are deleted at once in SSD-only mode (where
// T itself is persisted).
// Budget eviction: stale entries; then, for a Prompt save, its own parent (the
// client has moved past it; dropped, not spilled) before anything that belongs
// to another session; then ordinary LRU (spilled); then Checkpoints. A
// Generation save never evicts its own parent (when both cannot fit, the
// generation snapshot goes to SSD or is not cached), so a client that does not
// re-send the generated tokens still hits the prompt snapshot. Once a
// conversation has shown that it re-renders replies (a dead sibling was
// superseded), its generation snapshots are no longer written to SSD.
// Net effect: a growing conversation holds <= 3 snapshots (2 under pressure)
// plus checkpoints instead of one per turn, and concurrent sessions sharing a
// system prompt keep hitting its checkpoint.
//
// Concurrency Phase 2 — background I/O. Every `.embkv` file operation (writes of
// direct-to-SSD saves and LRU spills, deletions, and SSD reads) runs on one
// dedicated I/O thread, never on the caller's (GPU scheduler) thread:
//   * save(): the GPU -> host capture (pinned DMA) happens on the caller; the file
//     write is queued. Until it lands, the SSD entry is "pending" and a hit is served
//     straight from its in-memory snapshot. Pending bytes are bounded
//     (max_pending_io_bytes); past that, save() waits for the disk (back-pressure).
//   * begin_restore(): a RAM hit restores at once; an SSD hit queues a read and
//     returns a ticket — the caller keeps decoding other slots, polls
//     restore_ready(), then finish_restore() uploads to VRAM.
//   * flush_io() waits for the queue to drain (tests, graceful shutdown); the
//     destructor flushes.
// The index is guarded by one mutex; telemetry getters stay lock-free atomics.
//
// Multimodal keys. A prefix containing images is keyed by its tokens AND a content
// hash of the images inside it (mm_hash), so a text-only lookup never aliases a
// prefix whose <|image_pad|> tokens hold different pixels; identical
// (images, prompt) prefixes still hit.
#pragma once

#include "ember/engine.h"

#include <condition_variable>
#include <cstdint>
#include <atomic>
#include <chrono>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ember {

struct PrefixCacheConfig {
    uint64_t    ram_budget_bytes = 2ull << 30;  // 2 GiB default RAM LRU; 0 = direct SSD only
    std::string ssd_dir;                        // empty = RAM-only; non-empty = persistent SSD dir
    uint64_t    ssd_budget_bytes = 32ull << 30; // 32 GiB default SSD LRU budget
    uint32_t    min_tokens = 64;                // skip snapshotting prompts shorter than this
    uint32_t    shared_prefix_tokens = 8192;    // ancestors this short are never superseded
    // Background `.embkv` I/O (see above). false = the pre-Phase-2 synchronous behaviour
    // (direct GPU <-> SSD streaming on the caller's thread; for A/B measurement).
    bool        async_io = true;
    // Host bytes of snapshots waiting for the disk before save() applies back-pressure.
    // 0 = auto: 1/8 of physical RAM (at least 1 GiB).
    uint64_t    max_pending_io_bytes = 0;
    // Max time save() waits for pending-write room before dropping the snapshot (never
    // blocks the GPU worker indefinitely on a sick cache dir). 0 = wait indefinitely.
    uint32_t    pending_room_timeout_ms = 2000;
    // Test hook: the I/O thread sleeps this long before each write (simulates a slow disk).
    uint32_t    debug_io_delay_ms = 0;
    // Background I/O only: make each written `.embkv` durable (fdatasync) and drop it, and
    // every file read back, from the OS page cache (POSIX_FADV_DONTNEED), so gigabytes of
    // snapshot traffic never build up as dirty pages / evict the model's mmap'd tables.
    bool        drop_page_cache = true;
};

// One image of a request, for multimodal prefix keys: where its first <|image_pad|>
// token sits in the prompt and a content hash of its pixels (preprocessed tensor).
struct PrefixImageKey {
    uint64_t token_offset = 0;
    uint64_t hash = 0;
};
using PrefixImageKeys = std::vector<PrefixImageKey>;
// Combined content hash of the images that start before `pos` (0 = none: text-only).
uint64_t prefix_mm_hash(const PrefixImageKeys& images, uint64_t pos);

// What a saved snapshot marks (drives ancestor replacement, see above).
enum class SnapshotKind : uint8_t {
    Prompt = 0,     // end of a received prompt (the client sent exactly these tokens)
    Generation = 1, // end of a generation (speculative: the next prompt may not extend it)
    Checkpoint = 2, // shared-prefix checkpoint (system prompt): never superseded
};

enum class PrefixHitTier : uint8_t {
    None = 0,
    Ram = 1,
    Ssd = 2,
};

struct PrefixRestoreStats {
    PrefixHitTier tier = PrefixHitTier::None;
    uint64_t      reused_tokens = 0;
    uint64_t      restored_bytes = 0;
    double        restore_ms = 0.0;
};

struct PrefixIoJob;    // internal
struct PrefixPinnedBuf; // internal: a reusable pinned host buffer

// An in-flight restore (begin_restore). Opaque apart from the fields below.
struct PrefixRestoreTicket {
    uint32_t      slot = 0;
    uint64_t      pos = 0;                  // tokens the restore will provide
    PrefixHitTier tier = PrefixHitTier::None;
    uint64_t      bytes = 0;
    bool          finished = false;         // already restored into the slot (RAM hit)
    std::chrono::steady_clock::time_point t0{};
    std::shared_ptr<PrefixIoJob> job;       // SSD read
};

// Pre-capture admission decision for a snapshot of `bytes` (see PrefixCache::save):
// Ram = fits the RAM budget, Ssd = only fits via the SSD tier, Reject = fits nowhere and
// must be skipped BEFORE any GPU->host capture is paid for.
enum class PrefixCaptureDisposition : uint8_t { Ram, Ssd, Reject };

inline PrefixCaptureDisposition prefix_capture_disposition(uint64_t bytes,
                                                           uint64_t ram_budget_bytes,
                                                           bool has_ssd_dir,
                                                           uint64_t ssd_budget_bytes) {
    if (ram_budget_bytes > 0u && bytes <= ram_budget_bytes) return PrefixCaptureDisposition::Ram;
    if (has_ssd_dir && (ssd_budget_bytes == 0u || bytes <= ssd_budget_bytes)) {
        return PrefixCaptureDisposition::Ssd;
    }
    return PrefixCaptureDisposition::Reject;
}

class PrefixCache {
public:
    PrefixCache(Engine& engine, PrefixCacheConfig cfg = {});
    ~PrefixCache(); // flushes pending I/O, joins the I/O thread

    PrefixCache(const PrefixCache&) = delete;
    PrefixCache& operator=(const PrefixCache&) = delete;

    // Query the longest cached prefix length (in tokens) without restoring (0 on miss).
    // `images` (sorted by token_offset) keys multimodal prompts; empty = text-only.
    uint64_t best_match_len(const std::vector<int32_t>& tokens,
                            bool require_strict_prefix = true,
                            const PrefixImageKeys& images = {}) const;

    // Find the longest cached snapshot matching a prefix of `tokens`, restore it
    // into `slot`, and return the number of reused tokens (0 on miss).
    // When `require_strict_prefix` is true (default), only matches with
    // snap.pos < tokens.size() are chosen so at least 1 token runs through
    // prefill() to produce fresh next-token logits. Synchronous (waits for an SSD read).
    uint64_t restore_best(uint32_t slot, const std::vector<int32_t>& tokens,
                          bool require_strict_prefix = true,
                          PrefixRestoreStats* stats = nullptr,
                          const PrefixImageKeys& images = {});

    // Asynchronous restore. nullptr on a miss. A RAM hit, or an SSD-tier entry whose write
    // is still in flight (served from its host buffer, tier Ssd), is restored into `slot`
    // before returning (ticket->finished). An SSD hit queues a background
    // read: poll restore_ready(), then call finish_restore() on the GPU thread, which
    // uploads to VRAM and returns the reused tokens (0 if the read failed: the slot is
    // left reset and the entry is dropped). Dropping an unfinished ticket is allowed.
    std::shared_ptr<PrefixRestoreTicket> begin_restore(uint32_t slot,
                                                       const std::vector<int32_t>& tokens,
                                                       bool require_strict_prefix = true,
                                                       const PrefixImageKeys& images = {});
    bool     restore_ready(const PrefixRestoreTicket& t) const;
    // Blocks until restore_ready(t) or `timeout_ms` elapsed; returns restore_ready(t).
    bool     wait_restore(const PrefixRestoreTicket& t, double timeout_ms) const;
    uint64_t finish_restore(PrefixRestoreTicket& t, PrefixRestoreStats* stats = nullptr);

    // Save a turn-boundary snapshot of `slot` at `tokens` (size must equal slot_pos(slot)).
    // Applies ancestor replacement for `kind`, then stores in the RAM LRU (spilling to SSD
    // when over budget) or writes directly to SSD when ram_budget_bytes == 0 (in the
    // background with async_io). Returns true if cached (in either tier).
    bool save(uint32_t slot, const std::vector<int32_t>& tokens,
              SnapshotKind kind = SnapshotKind::Prompt,
              const PrefixImageKeys& images = {});

    // Wait until every queued `.embkv` write / read / delete has completed.
    void     flush_io();
    uint64_t pending_io_jobs() const { return io_pending_n_.load(std::memory_order_relaxed); }
    uint64_t pending_io_bytes() const { return pending_write_bytes_.load(std::memory_order_relaxed); }
    uint64_t io_writes() const { return io_writes_.load(std::memory_order_relaxed); }
    uint64_t io_reads() const { return io_reads_.load(std::memory_order_relaxed); }
    uint64_t io_backpressure_waits() const { return io_waits_.load(std::memory_order_relaxed); }
    uint64_t capture_admission_drops() const { return dropped_admission_.load(std::memory_order_relaxed); }
    uint64_t capture_timeout_drops() const { return dropped_timeout_.load(std::memory_order_relaxed); }
    uint64_t pinned_pool_bytes() const { return pinned_bytes_.load(std::memory_order_relaxed); }
    bool     async_io() const { return cfg_.async_io; }

    // Stats & diagnostics
    // All telemetry getters are lock-free atomic reads, safe from any thread (e.g. the
    // server's /metrics handler) while the scheduler thread mutates the cache.
    uint64_t ram_bytes_used() const { return ram_used_.load(std::memory_order_relaxed); }
    uint64_t ssd_bytes_used() const { return ssd_used_.load(std::memory_order_relaxed); }
    size_t   ram_entries() const { return size_t(ram_n_.load(std::memory_order_relaxed)); }
    size_t   ssd_entries() const { return size_t(ssd_n_.load(std::memory_order_relaxed)); }
    uint64_t hits_ram() const { return hits_ram_; }
    uint64_t hits_ssd() const { return hits_ssd_; }
    uint64_t misses() const { return misses_; }
    uint64_t total_reused_tokens() const { return total_reused_tokens_; }
    uint64_t evictions_ram() const { return evictions_ram_; }         // budget (LRU) evictions
    uint64_t superseded_ram() const { return superseded_ram_; }       // dropped as superseded
    uint64_t stale_evictions() const { return stale_evictions_; }     // stale/parent, evicted first
    uint64_t superseded_ssd() const { return superseded_ssd_; }       // deleted as superseded
    uint64_t spills_to_ssd() const { return spills_to_ssd_; }
    uint64_t skipped_saves() const { return skipped_saves_; }         // generation saves not cached
    std::string report() const;

private:
    struct RamEntry {
        uint64_t     key = 0;
        uint64_t     bytes = 0;
        // Shared so a lookup can keep the snapshot alive across mu_-released DMA
        // even if a concurrent eviction erases the LRU entry mid-restore.
        std::shared_ptr<const SlotSnapshot> snap;
        SnapshotKind kind = SnapshotKind::Prompt;
        uint64_t     parent_key = 0; // longest cached ancestor at save time (0 = none)
        bool         stale = false;  // evict first, never spill (see above)
        bool         strips_replies = false; // this lineage re-renders replies
    };
    struct SsdEntry {
        uint64_t             key = 0;
        uint64_t             bytes = 0;
        uint64_t             pos = 0;
        uint64_t             mm_hash = 0;
        std::string          path;
        std::vector<int32_t> tokens;
        SnapshotKind         kind = SnapshotKind::Prompt;
        uint64_t             parent_key = 0;
        bool                 stale = false;
        bool                 superseded = false;
        bool                 strips_replies = false;
        std::shared_ptr<PrefixIoJob> pending_write; // non-null until the file has landed
    };
    struct Lineage {
        uint64_t parent_key = 0;
        uint64_t parent_pos = 0;
        bool     parent_in_ram = false;
        uint64_t parent_bytes = 0;
        bool     strips_replies = false; // parent's lineage flag, or a dead reply found now
    };

    static uint64_t hash_tokens(const int32_t* toks, size_t n);
    static uint64_t entry_key(const int32_t* toks, size_t n, uint64_t mm_hash);
    void scan_ssd_dir();
    // Find T's parent, drop superseded RAM entries, mark superseded SSD entries.
    Lineage supersede_ancestors(const std::vector<int32_t>& tokens, SnapshotKind kind,
                                const PrefixImageKeys& images);
    bool supersedable(SnapshotKind kind, uint64_t pos) const;
    // Evict to fit `incoming_bytes`: stale entries, then `drop_key` (dropped, not spilled),
    // then LRU, then Checkpoints; never `protect_key`. Returns whether it fits.
    bool evict_ram_to_budget(std::unique_lock<std::mutex>& lk, uint64_t incoming_bytes,
                             uint64_t protect_key = 0, uint64_t drop_key = 0);
    void evict_ssd_to_budget(uint64_t incoming_bytes);
    void delete_superseded_ssd();
    void insert_ssd(uint64_t key, uint64_t written, uint64_t pos, uint64_t mm_hash,
                    const std::string& path, std::vector<int32_t> tokens, SnapshotKind kind,
                    uint64_t parent_key, bool strips_replies,
                    std::shared_ptr<PrefixIoJob> pending_write = nullptr);
    // Drop an SSD entry from the index and delete its file (in the background).
    std::list<SsdEntry>::iterator erase_ssd(std::list<SsdEntry>::iterator it);
    // Queue a background write of `snap` to `path` (caller holds mu_). Applies back-pressure;
    // returns nullptr when the bounded pending-room wait timed out (snapshot dropped).
    std::shared_ptr<PrefixIoJob> queue_write(std::unique_lock<std::mutex>& lk,
                                             std::shared_ptr<const SlotSnapshot> snap,
                                             const std::string& path, uint64_t key);
    void queue_remove(const std::string& path);
    // Wait (mu_ released) until `bytes` more pending-write bytes fit the budget, at most
    // cfg_.pending_room_timeout_ms (0 = indefinitely). False on timeout: the caller must
    // drop the snapshot instead of blocking the worker forever.
    bool wait_pending_room(std::unique_lock<std::mutex>& lk, uint64_t bytes);
    // Rate-limited (one per 10 s) stderr line for a dropped save.
    void log_save_drop(const char* why, uint64_t bytes);
    // Pinned buffer of >= bytes from the pool (allocates / trims on the caller's thread).
    std::shared_ptr<PrefixPinnedBuf> acquire_pinned(uint64_t bytes);
    void io_loop();
    void io_complete(PrefixIoJob& job);
    std::string ssd_path_for(uint64_t key, uint64_t pos) const;

    Engine&           engine_;
    PrefixCacheConfig cfg_;

    // Guards the LRU lists/maps and the I/O queue. mutable: const lookups lock too.
    mutable std::mutex              mu_;
    mutable std::condition_variable io_cv_;   // work for the I/O thread
    mutable std::condition_variable done_cv_; // an I/O job completed
    std::deque<std::shared_ptr<PrefixIoJob>> io_q_;
    bool                            io_busy_ = false;
    bool                            io_stop_ = false;
    std::thread                     io_thr_;
    std::atomic<uint64_t>           pending_write_bytes_{0};
    std::atomic<uint64_t>           io_pending_n_{0};
    std::atomic<uint64_t>           io_writes_{0};
    std::atomic<uint64_t>           io_reads_{0};
    std::atomic<uint64_t>           io_waits_{0};
    std::atomic<uint64_t>           dropped_admission_{0}; // pre-capture budget rejects
    std::atomic<uint64_t>           dropped_timeout_{0};   // pending-room wait timed out
    std::atomic<int64_t>            last_drop_log_ms_{0};  // steady-clock ms of last drop log
    // Reusable pinned snapshot images (DMA-speed capture / upload). Allocated and freed only
    // on the cache owner's thread; a buffer is reusable once its `busy` flag drops.
    std::vector<std::shared_ptr<PrefixPinnedBuf>> pinned_;
    std::atomic<uint64_t>           pinned_bytes_{0};

    std::list<RamEntry> ram_lru_; // front = MRU, back = LRU
    std::unordered_map<uint64_t, std::list<RamEntry>::iterator> ram_map_;
    std::atomic<uint64_t> ram_used_{0};

    std::list<SsdEntry> ssd_lru_; // front = MRU, back = LRU
    std::unordered_map<uint64_t, std::list<SsdEntry>::iterator> ssd_map_;
    std::atomic<uint64_t> ssd_used_{0};

    // Entry counts mirrored from the LRU lists (sync_counts()) so readers never touch the lists.
    std::atomic<uint64_t> ram_n_{0};
    std::atomic<uint64_t> ssd_n_{0};
    void sync_counts() {
        ram_n_.store(ram_lru_.size(), std::memory_order_relaxed);
        ssd_n_.store(ssd_lru_.size(), std::memory_order_relaxed);
    }

    std::atomic<uint64_t> hits_ram_{0};
    std::atomic<uint64_t> hits_ssd_{0};
    std::atomic<uint64_t> misses_{0};
    std::atomic<uint64_t> spills_to_ssd_{0};
    std::atomic<uint64_t> evictions_ram_{0};
    std::atomic<uint64_t> evictions_ssd_{0};
    std::atomic<uint64_t> superseded_ram_{0};
    std::atomic<uint64_t> stale_evictions_{0};
    std::atomic<uint64_t> superseded_ssd_{0};
    std::atomic<uint64_t> skipped_saves_{0};
    std::atomic<uint64_t> total_reused_tokens_{0};
};

} // namespace ember
