// ember — Phase 6B single-GPU-thread continuous-batching scheduler (DESIGN §5.4).
//
// Features:
//   - Admission by longest reusable prefix (idle VRAM slot zero-copy -> Host RAM LRU -> SSD `.embkv` LRU)
//   - Chunked-prefill interleave: prefills new prompts in chunks while interleaving batched
//     decode/MTP steps for active decoding slots. With no slot decoding a chunk is the full
//     `prefill_chunk_size`; with >= 1 slot decoding it is time-budgeted from a measured EMA of
//     prefill throughput (SchedulerConfig::interleave_prefill_ms), so decode keeps flowing.
//   - Round-robin prefill across all prefilling slots (a long prompt never starves a new one)
//   - KV-aware admission: a queued request starts only when its estimated KV need fits;
//     shorter requests may overtake a waiting one at most `admission_max_skips` times
//   - Per-slot overflow isolation: a slot that hits its context limit finishes alone with
//     finish_reason "length"; a slot whose KV span cannot grow parks (waiting_expand) and
//     retries each tick instead of truncating — only the expand/request timeouts finish it
//   - Nib-style admission: prompt span in segments (pool_tokens / slots) plus a bounded
//     growth reserve; queued requests wait oldest-first and are never evicted
//   - Turn-boundary snapshotting (end of prompt + end of generation) into PrefixCache
//   - Per-request sampling params, stop strings, EOS handling, and cooperative cancel
//   - stop() returns within one decode/MTP step or prefill chunk: every active and
//     queued request finishes with finish_reason "cancelled" (on_done is always called)
//
// Concurrency Phase 2:
//   - Async prefix I/O: SSD restores run on the PrefixCache I/O thread while the slot sits
//     in a Restoring state (other slots keep decoding); snapshot writes never block here.
//   - Zero-copy shared-prefix forks: while prefilling, a slot captures a page-aligned state
//     checkpoint (SlotStateSnapshot, non-KV state only) at its system-prompt boundary
//     (first <|im_end|>, floored to kQsaPageTokens) or, without one, at the last page
//     boundary of its prompt. A request whose prompt matches a checkpoint shares those KV
//     pages by refcount (Engine::fork_slot_prefix; 0 new KV pages) and prefills only the
//     tail. A request that would duplicate a prefix another slot is about to checkpoint
//     waits for it instead. HostTiered KV (no page sharing) falls back to the PrefixCache.
//   - Chunked multimodal prefill: an image prompt is encoded once, then prefilled through
//     the same time-budgeted, round-robin chunk loop as text (Engine::prefill_multimodal_chunk),
//     so it no longer freezes every other stream. Multimodal prefixes are keyed by an image
//     content hash (no aliasing across different images with the same token sequence).
#pragma once

#include "ember/engine.h"
#include "ember/prefix_cache.h"
#include "ember/tokenizer.h"
#include "ember/vision.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace ember {

struct InferSummary {
    uint64_t      prompt_tokens = 0;
    uint64_t      cached_tokens = 0;
    uint64_t      generated_tokens = 0;
    PrefixHitTier cache_tier = PrefixHitTier::None;
    double        restore_ms = 0.0;
    double        prefill_ms = 0.0;
    double        decode_ms = 0.0;
    std::string   finish_reason = "length"; // "stop" | "length" | "cancelled" | "error"
    std::string   error;
};

struct InferRequest {
    std::vector<int32_t>           prompt_tokens;
    std::vector<PreprocessedImage> images; // optional preprocessed images (encoded on GPU thread)
    // Optional pre-encoded images (ViT already run, e.g. embeddings supplied by the client or
    // a test): used instead of `images` when non-empty; no VisionEncoder is needed then.
    std::vector<EncodedImage>      encoded_images;
    // Content hash per image (grid + pixels / embeddings). Filled by submit() when empty.
    std::vector<uint64_t>          image_hashes;

    size_t n_images() const { return encoded_images.empty() ? images.size() : encoded_images.size(); }
    uint32_t                       max_tokens = 512;
    kern::SampleParams   sample{};
    bool                 ignore_eos = false;
    std::vector<std::string> stop_sequences;
    std::atomic<bool>    cancelled{false};

    // Invoked on the scheduler thread for each emitted token piece (keep fast/non-blocking).
    std::function<void(int32_t tok_id, const std::string& piece)> on_piece;
    // Invoked once when the request completes (or fails).
    std::function<void(const InferSummary& summary)> on_done;
};

// Sequenced reset-request state machine (worker-consumed, any-thread producers).
// Requests arriving before the worker consumes the flag coalesce into one reset
// (consume() returns the latest sequence); a request arriving while a reset is
// being processed stays pending for the next step boundary.
struct ResetControl {
    uint64_t request() {
        std::lock_guard<std::mutex> lk(mu_);
        pending_ = true;
        return ++requested_;
    }
    bool pending() const {
        std::lock_guard<std::mutex> lk(mu_);
        return pending_;
    }
    // Worker side: take the pending request (0 = none). The returned sequence is
    // the value complete() must be called with once the reset has run.
    uint64_t consume() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!pending_) return 0;
        pending_ = false;
        return requested_;
    }
    void complete(uint64_t seq) {
        std::lock_guard<std::mutex> lk(mu_);
        if (seq > completed_) completed_ = seq;
    }
    bool completed_at_least(uint64_t seq) const {
        std::lock_guard<std::mutex> lk(mu_);
        return completed_ >= seq;
    }

private:
    mutable std::mutex mu_;
    bool               pending_   = false;
    uint64_t           requested_ = 0;
    uint64_t           completed_ = 0;
};

struct SchedulerConfig {
    // Target duration of one prefill chunk while >= 1 slot is decoding (bounds the decode
    // inter-token gap a concurrent prefill adds). 0 = always use the full prefill_chunk_size.
    double   interleave_prefill_ms = 200.0;
    // Smallest adaptive chunk (clamped to prefill_chunk_size when that is smaller).
    uint32_t min_prefill_chunk = 128;
    // KV tokens reserved for generation at admission: min(max_tokens, this).
    uint32_t admission_decode_reserve = 256;
    // How many times later requests may overtake the oldest waiting request before admission
    // holds until it fits (anti-starvation). Legacy: admission is now strict oldest-first
    // (phase01-api.md), so this no longer gates anything.
    uint32_t admission_max_skips = 4;
    // Growth reserve granted to an admitted request whose max_tokens exceeds the headroom
    // inside its prompt span (in segments); 0 = never reserve. See admit_pending().
    uint32_t growth_reserve_segments = 1;
    // Maximum queued (not yet admitted) requests; on overflow submit() completes the new
    // request at once with finish_reason "error" / "busy". 0 = unbounded.
    uint32_t max_admit_queue = 64;
    // Per-request wall-clock cap measured from admission (enforced at a step boundary).
    // 0 = off. Time spent waiting in the admission queue is not counted.
    double   request_timeout_s = 0.0;
    // How long a slot may stay parked in waiting_expand before it finishes with
    // finish_reason "error". 0 = off (park forever; not recommended).
    double   expand_timeout_s = 120.0;
    // Zero-copy shared-prefix forks (VramOnly KV). false = every slot prefills/restores its
    // own copy (reference behaviour for A/B and bit-exactness tests).
    bool     enable_prefix_fork = true;
    // Route multimodal prefill through the chunked interleave loop (false = one blocking
    // prefill_multimodal call, the pre-Phase-2 behaviour).
    bool     chunked_multimodal = true;
    // Token id of <|image_pad|> (-1 = look it up in the tokenizer).
    int32_t  image_pad_token_id = -1;
    // Max macro-window passed to Engine::prefill() when running in hybrid mode with no other
    // slot decoding or prefilling. Allows Engine::prefill()'s layer-major hybrid path to
    // amortize cold-expert PCIe transfers across multiple prefill chunks. 0 = cap at
    // prefill_chunk_size (chunk-major only).
    uint32_t solo_hybrid_macro_tokens = 16384;
};

struct SchedulerStats {
    uint64_t requests_total = 0;
    uint64_t requests_active = 0;
    uint64_t requests_queued = 0;
    uint64_t prompt_tokens_total = 0;
    uint64_t cached_tokens_total = 0;
    uint64_t generated_tokens_total = 0;
    uint64_t vram_slot_hits = 0;
    uint64_t ram_cache_hits = 0;
    uint64_t ssd_cache_hits = 0;
    uint64_t admission_skips = 0;      // times a request overtook a waiting, non-fitting one
    uint64_t admission_holds = 0;      // admission passes that held for KV to free up
    uint64_t prefill_deferrals = 0;    // prefill chunks deferred (KV pool full, decoders running)
    uint64_t kv_overflow_finishes = 0; // slots finished "length" by per-slot/pool overflow
    uint64_t idle_kv_reclaims = 0;     // idle slots whose cached KV was dropped to make room
    uint64_t last_prefill_chunk = 0;   // tokens in the most recent text prefill chunk
    double   prefill_tok_s_ema = 0.0;  // measured prefill throughput EMA (tokens/s)
    // Concurrency Phase 2
    uint64_t shared_prefix_forks = 0;  // requests started by a zero-copy KV fork
    uint64_t shared_prefix_pages = 0;  // KV pages (trunk + MTP) reused by reference in forks
    uint64_t shared_prefix_tokens = 0; // prompt tokens skipped by forks
    uint64_t shared_kv_pages_live = 0; // distinct KV pages currently shared by >= 2 slots
    uint64_t kv_pages_live = 0;        // distinct KV pages currently live
    uint64_t fork_waits = 0;           // prefill turns yielded to a slot about to checkpoint
    uint64_t state_checkpoints = 0;    // page-aligned state checkpoints captured
    uint64_t async_ssd_restores = 0;   // SSD restores completed off the GPU thread
    uint64_t restoring_slots = 0;      // slots currently waiting for an SSD read
    uint64_t mm_prefill_chunks = 0;    // multimodal prefill chunks run
};

class Scheduler {
public:
    Scheduler(Engine& engine, const Tokenizer& tokenizer,
              PrefixCache* prefix_cache = nullptr,
              VisionEncoder* vision = nullptr,
              SchedulerConfig cfg = {});
    ~Scheduler();

    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;

    // After stop(), submit() completes the request at once with finish_reason "cancelled".
    // A prompt longer than Engine::max_ctx_tokens() completes at once with "error".
    void submit(std::shared_ptr<InferRequest> req);
    // Cancels all active and queued requests at the next step boundary and joins the worker
    // (does not wait for in-flight generations to finish). Idempotent.
    void stop();
    // Queue a KV reset for the worker at its next step boundary (busy slots are
    // cancelled there; the engine is never touched from the caller's thread) and
    // wait up to timeout_ms for it to run. False on timeout (the reset stays
    // queued), after stop(), or when the engine reset itself failed.
    bool request_reset(unsigned timeout_ms);
    // True when the most recently completed reset failed in the engine. Valid
    // after request_reset() returns false; the scheduler-side state is still cleared.
    bool reset_failed() const { return reset_failed_.load(); }

    SchedulerStats stats() const;
    // Live per-slot snapshot for telemetry (dashboard in-flight table, KV position).
    struct SlotInfo {
        uint32_t slot = 0;
        bool     busy = false;
        bool     prefilling = false;
        size_t   prompt_tokens = 0;
        size_t   generated_tokens = 0;
        uint32_t max_tokens = 0;
        size_t   kv_position = 0;   // tokens currently resident in the slot's KV
        uint32_t span_ctx = 0;      // current KV span (lease tokens) for this slot
        bool     waiting_expand = false; // parked at its span edge, waiting to grow
        double   prefill_ms = 0.0;
        double   decode_ms = 0.0;
        double   elapsed_ms = 0.0;
    };
    std::vector<SlotInfo> slot_snapshot() const;

    // Combined telemetry snapshot for /health: stats, per-slot table, KV spans and
    // cached pool/speculative counters collected under ONE mu_ acquisition.
    struct HealthSnapshot {
        SchedulerStats        stats{};
        std::vector<SlotInfo> slots;
        std::vector<uint32_t> kv_spans;
        uint64_t              free_kv_tokens = 0;
        uint32_t              kv_used_units = 0;
        uint32_t              kv_unit_tokens = 0;
        SpeculativeStats      speculative{};
    };
    HealthSnapshot health_snapshot() const;

    // Read-only KV pool & speculative telemetry for the health layer (phase01-api.md
    // names: kv_pool_tokens / kv_used_units / kv_unit / kv_spans). Mutable engine
    // telemetry is cached under mu_ by the worker thread so HTTP threads never race
    // with live TokenPool / speculative state mutations.
    uint64_t              kv_pool_tokens() const;
    uint64_t              free_kv_tokens() const;
    uint32_t              kv_used_units() const;
    uint32_t              kv_unit_tokens() const;
    // Per-slot span in pool units (pages resident, segments host), indexed by slot.
    std::vector<uint32_t> kv_spans() const;
    SpeculativeStats      speculative_stats() const;

    std::string    status_report() const;
    const SchedulerConfig& config() const { return cfg_; }

private:
    struct ActiveSlot {
        bool                          busy = false;
        uint64_t                      last_used_seq = 0;
        std::vector<int32_t>          resident_tokens; // exact tokens currently inside slot
        std::shared_ptr<InferRequest> req;
        std::unique_ptr<Tokenizer::StreamDecoder> decoder;

        // Prefill progress
        bool     prefilling = false;
        size_t   pf_cursor = 0;
        size_t   checkpoint_pos = 0; // optional mid-prompt system-boundary checkpoint
        // Concurrency Phase 2
        size_t   ckpt_target = 0;    // page-aligned state checkpoint to capture (0 = none)
        std::shared_ptr<const SlotStateSnapshot> state_ckpt; // valid while the slot holds it
        PrefixImageKeys mm_keys;     // images of resident_tokens (and of the request)
        std::vector<uint32_t> mm_lens; // <|image_pad|> run length per image of the request
        bool     restoring = false;  // waiting for an async SSD read
        std::shared_ptr<PrefixRestoreTicket> restore_ticket;
        std::unique_ptr<MultimodalPrefillPlan> mm_plan;
        std::vector<EncodedImage> mm_enc; // ViT embeddings (kept alive for mm_plan)
        uint64_t cached_tokens = 0;
        PrefixHitTier cache_tier = PrefixHitTier::None;
        double   restore_ms = 0.0;
        double   prefill_ms = 0.0;
        double   decode_ms = 0.0;

        // Decode progress
        int32_t              next_in_token = -1;
        std::vector<int32_t> gen_tokens;
        std::string          tail_buf; // for multi-token stop sequence detection
        uint64_t             decode_step_idx = 0;
        uint64_t             admit_seq = 0; // admission order (older keeps KV under pressure)
        std::chrono::steady_clock::time_point started_at{}; // for the dashboard's elapsed column

        // KV span state (phase01-api.md). The pool owns the KvLease; the scheduler only
        // mirrors its token size here and drives claim/grow/release by slot id.
        uint32_t             span_ctx = 0;       // current lease tokens (mirrors pool)
        bool                 waiting_expand = false; // parked at the span edge
        uint32_t             expand_need = 0;    // tokens needed beyond the span (diagnostic)
        uint32_t             growth_reserve = 0; // segments reserved at admission (guard only)
        uint32_t             claim_target_span = 0; // span to claim once an async restore/fork lands
        bool                 fork_pending = false; // waiting on an older slot's checkpoint; span claim deferred
        uint64_t             deferred_claim_tokens = 0; // new KV tokens reserved for a deferred claim
        std::chrono::steady_clock::time_point expand_since{}; // when waiting_expand was set
    };

    void worker_loop();
    int  pick_slot_for_request(const InferRequest& req, uint64_t& out_vram_reused);
    // Request image keys (offsets of each <|image_pad|> run + content hash).
    PrefixImageKeys image_keys(const InferRequest& req, std::vector<uint32_t>* lens = nullptr) const;
    // True when `pos` falls strictly inside one of the request's image token runs.
    static bool cuts_image_runs(const PrefixImageKeys& mm_keys,
                                const std::vector<uint32_t>& mm_lens,
                                uint64_t pos);
    static bool cuts_image(const ActiveSlot& sl, uint64_t pos);
    // Longest page-aligned checkpoint of ANOTHER slot that `sid`'s prompt can fork from now
    // (> min_pos), and whether a busy slot will soon capture a longer matching one.
    struct ForkPick { int src = -1; uint64_t len = 0; uint64_t pending_len = 0; };
    ForkPick find_fork_for(int exclude_slot,
                           const std::vector<int32_t>& prompt,
                           const PrefixImageKeys& mm_keys,
                           const std::vector<uint32_t>& mm_lens,
                           uint64_t max_admit_seq,
                           uint64_t min_pos) const;
    ForkPick find_fork(uint32_t sid, uint64_t min_pos) const;
    uint32_t compute_target_span(size_t prompt_len, uint64_t reused_tokens) const;
    bool try_fork(uint32_t sid, const ForkPick& fp);
    void finish_restore_slot(uint32_t sid);
    // Clears fork/restore/snapshot state AND releases the slot's KV span in the pool
    // (span_ctx/waiting_expand/expand_need/growth_reserve reset). Pool calls are
    // host-side only and safe on the worker thread (the sole caller context).
    void clear_slot_state(uint32_t sid);
    void publish_kv_page_stats();
    void admit_pending();
    // Returns false when the chunk was deferred (no progress: KV pool full while decoding).
    bool step_one_prefill_chunk(uint32_t slot_id);
    // True when a decode/speculative step actually ran.
    bool step_decode_batch();

    // -- KV span helpers (worker thread only; leases via Engine wrappers) ----------
    uint64_t         seg_tokens() const;  // runtime span: max_ctx/slots or host span
    uint32_t         unit_tokens() const; // pool unit (256 resident, host span)
    // Effective span limit for a slot: max(scheduler mirror, pool lease, tokens already
    // resident rounded up to whole units), capped at max_ctx. The last term keeps
    // restore/fork paths that materialise pages outside a claim from looking spanless.
    uint32_t         span_limit(uint32_t sid) const;
    // Grow the slot's lease until it covers need_abs tokens (absolute position). On
    // success span_ctx is re-mirrored and a satisfied waiting_expand is cleared.
    bool             ensure_span(uint32_t sid, uint64_t need_abs);
    // Park a slot at its span edge: waiting_expand=true, expand_need + expand_since set.
    void             park_slot(uint32_t sid, uint32_t need_tokens);
    // Tick-top retry for parked slots (growth is scheduler-local; no cross-stream event).
    void             retry_expansions();
    // Claim the admission target span (ActiveSlot::claim_target_span) into the pool.
    void             do_claim_span(uint32_t sid);
    // Step-boundary timeout enforcement (request_timeout_s / expand_timeout_s).
    void             enforce_timeouts();
    void finish_slot(uint32_t slot_id, const std::string& reason, const std::string& err = {});
    void process_pending_reset(); // worker thread, step boundary only
    void cancel_all_for_shutdown();
    bool is_eos_token(int32_t id) const;

    size_t   next_prefill_take(size_t rem, bool is_mm) const;
    uint32_t n_decoding() const;
    uint32_t n_prefilling() const;
    // Drop the cached KV of idle (not busy) slots, LRU first, until free_kv_tokens() >= need.
    // Never touches `keep_slot`. Returns engine_.free_kv_tokens() afterwards.
    uint64_t ensure_kv_free(uint64_t need, int keep_slot);
    uint64_t reclaimable_idle_kv(int keep_slot) const;
    uint64_t outstanding_kv_need() const;

    Engine&          engine_;
    const Tokenizer& tok_;
    PrefixCache*     pcache_ = nullptr;
    VisionEncoder*   vision_ = nullptr;
    SchedulerConfig  cfg_{};
    uint32_t         n_slots_ = 1;
    uint32_t         chunk_w_ = 2048;
    int32_t          im_end_id_ = -1;
    int32_t          image_pad_id_ = -1;

    mutable std::mutex              mu_;
    std::condition_variable         cv_;
    std::deque<std::shared_ptr<InferRequest>> queue_;
    bool                            stop_ = false;
    bool                            stopping_ = false; // worker thread only
    bool                            resetting_ = false; // worker thread only
    std::atomic<bool>               reset_failed_{false}; // engine reset failure
    std::shared_ptr<std::atomic<bool>> worker_done_ =
        std::make_shared<std::atomic<bool>>(false);       // worker reached its stop branch
    std::thread                     worker_;

    // Reset control plane: producers only touch reset_control_; the worker is
    // the sole consumer and the only thread that calls Engine reset APIs.
    ResetControl                    reset_control_;
    mutable std::mutex              reset_mu_;
    std::condition_variable         reset_cv_;

    std::vector<ActiveSlot> slots_;
    uint64_t                use_seq_ = 0;

    // Cached engine telemetry (updated under mu_ by the worker thread; read by /health)
    uint64_t                cached_free_kv_tokens_ = 0;
    uint32_t                cached_kv_used_units_ = 0;
    std::vector<uint32_t>   cached_kv_span_ctx_;
    SpeculativeStats        cached_spec_stats_{};

    // Worker-thread-only scheduling state
    uint32_t            prefill_rr_ = 0;          // round-robin cursor over prefilling slots
    double              prefill_tok_s_ema_ = 0.0; // measured prefill tokens/s
    const InferRequest* skip_head_ = nullptr;     // oldest waiting request being overtaken
    uint32_t            skip_count_ = 0;          // times skip_head_ has been overtaken
    uint64_t            admit_seq_ = 0;

    // Atomics / locked counters
    std::atomic<uint64_t> requests_total_{0};
    std::atomic<uint64_t> requests_active_{0};
    std::atomic<uint64_t> prompt_tokens_total_{0};
    std::atomic<uint64_t> cached_tokens_total_{0};
    std::atomic<uint64_t> generated_tokens_total_{0};
    std::atomic<uint64_t> vram_slot_hits_{0};
    std::atomic<uint64_t> ram_cache_hits_{0};
    std::atomic<uint64_t> ssd_cache_hits_{0};
    std::atomic<uint64_t> admission_skips_{0};
    std::atomic<uint64_t> admission_holds_{0};
    std::atomic<uint64_t> prefill_deferrals_{0};
    std::atomic<uint64_t> kv_overflow_finishes_{0};
    std::atomic<uint64_t> idle_kv_reclaims_{0};
    std::atomic<uint64_t> last_prefill_chunk_{0};
    std::atomic<double>   prefill_tok_s_ema_pub_{0.0};
    std::atomic<uint64_t> shared_prefix_forks_{0};
    std::atomic<uint64_t> shared_prefix_pages_{0};
    std::atomic<uint64_t> shared_prefix_tokens_{0};
    std::atomic<uint64_t> shared_kv_pages_live_{0};
    std::atomic<uint64_t> kv_pages_live_{0};
    std::atomic<uint64_t> fork_waits_{0};
    std::atomic<uint64_t> state_checkpoints_{0};
    std::atomic<uint64_t> async_ssd_restores_{0};
    std::atomic<uint64_t> restoring_slots_{0};
    std::atomic<uint64_t> mm_prefill_chunks_{0};
};

} // namespace ember
