// ember — Phase 6B single-GPU-thread continuous-batching scheduler (DESIGN §5.4).
#include "ember/scheduler.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace ember {

namespace {

using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

uint64_t mix_req_seed(uint64_t base, uint64_t step) {
    uint64_t x = (base ? base : 1234ull) ^ ((step + 1ull) * 0x9E3779B97F4A7C15ull);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return x ? x : 1ull;
}

bool is_strict_prefix(const std::vector<int32_t>& pref, const std::vector<int32_t>& full) {
    if (pref.empty() || pref.size() >= full.size()) return false;
    return std::memcmp(pref.data(), full.data(), pref.size() * sizeof(int32_t)) == 0;
}

bool same_prefix(const std::vector<int32_t>& a, const std::vector<int32_t>& b, size_t n) {
    if (a.size() < n || b.size() < n) return false;
    return n == 0u || std::memcmp(a.data(), b.data(), n * sizeof(int32_t)) == 0;
}

// Content hash of one preprocessed image: grid + every pixel byte.
uint64_t hash_image(const PreprocessedImage& im) {
    uint64_t h = 0xCBF29CE484222325ull ^ (uint64_t(im.grid_t) << 40) ^
                 (uint64_t(im.grid_h) << 20) ^ uint64_t(im.grid_w);
    const auto* p = reinterpret_cast<const uint8_t*>(im.patches.data());
    const size_t n = im.patches.size() * sizeof(float);
    size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, 8u);
        h = (h ^ w) * 0x100000001B3ull;
        h ^= h >> 29;
    }
    for (; i < n; ++i) h = (h ^ p[i]) * 0x100000001B3ull;
    h ^= uint64_t(n);
    h ^= h >> 31;
    h *= 0x94D049BB133111EBull;
    h ^= h >> 32;
    return h ? h : 1ull;
}

// Content hash of a pre-encoded image: grid + embedding bytes.
uint64_t hash_encoded(const EncodedImage& ei) {
    PreprocessedImage tmp{};
    tmp.grid_t = ei.grid_t;
    tmp.grid_h = ei.grid_h;
    tmp.grid_w = ei.grid_w;
    tmp.patches = ei.embeds;
    return hash_image(tmp) ^ 0x5EEDull;
}

} // namespace

Scheduler::Scheduler(Engine& engine, const Tokenizer& tokenizer,
                     PrefixCache* prefix_cache, VisionEncoder* vision, SchedulerConfig cfg)
    : engine_(engine),
      tok_(tokenizer),
      pcache_(prefix_cache),
      vision_(vision),
      cfg_(cfg),
      n_slots_(engine.config().max_slots),
      chunk_w_(std::max<uint32_t>(1u, engine.config().prefill_chunk_size)),
      im_end_id_(tokenizer.token_id("<|im_end|>")),
      image_pad_id_(cfg.image_pad_token_id >= 0 ? cfg.image_pad_token_id
                                                : tokenizer.token_id("<|image_pad|>")),
      slots_(n_slots_),
      cached_kv_span_ctx_(n_slots_, 0u) {
    publish_kv_page_stats();
    worker_ = std::thread([this]() { worker_loop(); });
}

Scheduler::~Scheduler() { stop(); }

// Fast shutdown: the worker notices stop_ at its next loop boundary (after at most one
// decode/MTP step or one prefill chunk), finishes every active slot and every queued
// request with finish_reason "cancelled" (so blocked handler threads wake at once), and
// returns. In-flight generations are NOT run to completion.
void Scheduler::stop() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
        for (auto& r : queue_) r->cancelled.store(true, std::memory_order_relaxed);
    }
    cv_.notify_all();
    {
        // Wake any request_reset() waiter; its predicate sees stop_ and returns false.
        std::lock_guard<std::mutex> lk(reset_mu_);
    }
    reset_cv_.notify_all();
    // (from a callback on the worker thread itself we cannot join; the worker exits after
    // the current step and the destructor joins)
    if (worker_.joinable() && std::this_thread::get_id() != worker_.get_id()) {
        // A wedged worker must not turn SIGTERM into a many-minute hang. The watchdog
        // force-exits after 10 s; the worker normally sets worker_done_ at loop exit.
        // Capture the shared_ptr by value so destroying Scheduler can never UAF.
        auto done_flag = worker_done_;
        std::thread watchdog([done_flag]() {
            for (int i = 0; i < 100; ++i) {
                if (done_flag->load(std::memory_order_acquire)) return;
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            std::fprintf(stderr, "[scheduler] worker did not stop within 10s; _exit(130)\n");
            std::fflush(stderr);
            std::_Exit(130);
        });
        watchdog.detach();
        worker_.join();
        worker_done_->store(true, std::memory_order_release);
    }
}

void Scheduler::submit(std::shared_ptr<InferRequest> req) {
    if (!req) return;
    requests_total_.fetch_add(1u, std::memory_order_relaxed);
    // Image content hashes for multimodal prefix keys (on the caller's thread, not the GPU's).
    if (req->n_images() > 0u && req->image_hashes.size() != req->n_images()) {
        req->image_hashes.clear();
        if (!req->encoded_images.empty()) {
            for (const auto& ei : req->encoded_images) req->image_hashes.push_back(hash_encoded(ei));
        } else {
            for (const auto& im : req->images) req->image_hashes.push_back(hash_image(im));
        }
    }
    // Upfront context check: a prompt longer than the per-slot context can never run.
    if (req->prompt_tokens.size() > engine_.max_ctx_tokens()) {
        if (req->on_done) {
            InferSummary sum{};
            sum.prompt_tokens = req->prompt_tokens.size();
            sum.finish_reason = "error";
            sum.error = "prompt is " + std::to_string(req->prompt_tokens.size()) +
                        " tokens, exceeds max context " + std::to_string(engine_.max_ctx_tokens());
            req->on_done(sum);
        }
        return;
    }
    bool rejected = false;
    bool busy_rejected = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_) rejected = true;
        else if (cfg_.max_admit_queue > 0u && queue_.size() >= cfg_.max_admit_queue) {
            busy_rejected = true; // admission queue full: fail fast, never grow unbounded
        } else {
            queue_.push_back(req);
        }
    }
    if (busy_rejected) {
        if (req->on_done) {
            InferSummary sum{};
            sum.prompt_tokens = req->prompt_tokens.size();
            sum.finish_reason = "error";
            sum.error = "busy: admission queue full (max_admit_queue=" +
                        std::to_string(cfg_.max_admit_queue) + ")";
            req->on_done(sum);
        }
        return;
    }
    if (rejected) {
        // Stopped: never queue (nothing would ever serve it).
        req->cancelled.store(true, std::memory_order_relaxed);
        if (req->on_done) {
            InferSummary sum{};
            sum.prompt_tokens = req->prompt_tokens.size();
            sum.finish_reason = "cancelled";
            req->on_done(sum);
        }
        return;
    }
    cv_.notify_one();
}

bool Scheduler::request_reset(unsigned timeout_ms) {
    const uint64_t seq = reset_control_.request();
    {
        // Pair with the worker's cv_ predicate. The empty critical section closes
        // the lost-wakeup window: a worker between predicate-check and wait either
        // sees pending_ on its next check or is already asleep when notify_all runs.
        std::lock_guard<std::mutex> lk(mu_);
    }
    cv_.notify_all(); // wake an idle worker; a busy one sees it at the loop head
    if (reset_control_.completed_at_least(seq)) return !reset_failed_.load();
    if (timeout_ms == 0u) return false;
    std::unique_lock<std::mutex> lk(reset_mu_);
    reset_cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() {
        if (reset_control_.completed_at_least(seq)) return true;
        std::lock_guard<std::mutex> ml(mu_);
        return stop_;
    });
    return reset_control_.completed_at_least(seq) && !reset_failed_.load();
}

// Worker thread, at a step boundary (never mid-step): cancel busy slots (each
// gets its single "cancelled" on_done via finish_slot), reset every slot's
// engine KV, then drop all scheduler-side reuse state so nothing can fork or
// resume from the wiped pages. Queued requests stay queued for clean slots.
void Scheduler::process_pending_reset() {
    const uint64_t target = reset_control_.consume();
    if (target == 0u) return;
    reset_failed_.store(false);
    resetting_ = true; // finish_slot skips the end-of-generation snapshot
    for (uint32_t s = 0; s < n_slots_; ++s) {
        if (!slots_[s].busy) continue;
        if (slots_[s].req) slots_[s].req->cancelled.store(true, std::memory_order_relaxed);
        finish_slot(s, "cancelled");
    }
    resetting_ = false;
    try {
        engine_.reset_all_slots();
    } catch (...) {
        // A failed slot reset must not strand waiters or kill the worker; the
        // scheduler-side state below is still cleared, but the failure is
        // reported to the HTTP caller instead of being masked as success.
        reset_failed_.store(true);
    }
    for (uint32_t s = 0; s < n_slots_; ++s) {
        ActiveSlot& sl = slots_[s];
        clear_slot_state(s); // releases the span, clears span_ctx/waiting_expand
        {
            std::lock_guard<std::mutex> lk(mu_);
            sl.resident_tokens.clear();
            sl.prefilling = false;
            sl.gen_tokens.clear();
        }
        sl.mm_keys.clear();
        sl.mm_lens.clear();
        sl.pf_cursor = 0;
        sl.checkpoint_pos = 0;
        sl.decoder.reset();
        sl.next_in_token = -1;
        sl.tail_buf.clear();
        sl.decode_step_idx = 0;
    }
    skip_head_ = nullptr;
    skip_count_ = 0;
    prefill_rr_ = 0;
    publish_kv_page_stats();
    reset_control_.complete(target);
    {
        std::lock_guard<std::mutex> lk(reset_mu_); // no missed wakeup (see request_reset)
    }
    reset_cv_.notify_all();
}

void Scheduler::cancel_all_for_shutdown() {
    stopping_ = true; // finish_slot skips the end-of-generation snapshot
    std::deque<std::shared_ptr<InferRequest>> pending;
    {
        std::lock_guard<std::mutex> lk(mu_);
        pending.swap(queue_);
    }
    for (uint32_t s = 0; s < n_slots_; ++s) {
        if (!slots_[s].busy) continue;
        if (slots_[s].req) slots_[s].req->cancelled.store(true, std::memory_order_relaxed);
        finish_slot(s, "cancelled");
    }
    for (auto& r : pending) {
        r->cancelled.store(true, std::memory_order_relaxed);
        if (r->on_done) {
            InferSummary sum{};
            sum.prompt_tokens = r->prompt_tokens.size();
            sum.finish_reason = "cancelled";
            r->on_done(sum);
        }
    }
}

SchedulerStats Scheduler::stats() const {
    SchedulerStats s{};
    s.requests_total = requests_total_.load(std::memory_order_relaxed);
    s.requests_active = requests_active_.load(std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(mu_);
        s.requests_queued = queue_.size();
    }
    s.prompt_tokens_total = prompt_tokens_total_.load(std::memory_order_relaxed);
    s.cached_tokens_total = cached_tokens_total_.load(std::memory_order_relaxed);
    s.generated_tokens_total = generated_tokens_total_.load(std::memory_order_relaxed);
    s.vram_slot_hits = vram_slot_hits_.load(std::memory_order_relaxed);
    s.ram_cache_hits = ram_cache_hits_.load(std::memory_order_relaxed);
    s.ssd_cache_hits = ssd_cache_hits_.load(std::memory_order_relaxed);
    s.admission_skips = admission_skips_.load(std::memory_order_relaxed);
    s.admission_holds = admission_holds_.load(std::memory_order_relaxed);
    s.prefill_deferrals = prefill_deferrals_.load(std::memory_order_relaxed);
    s.kv_overflow_finishes = kv_overflow_finishes_.load(std::memory_order_relaxed);
    s.idle_kv_reclaims = idle_kv_reclaims_.load(std::memory_order_relaxed);
    s.last_prefill_chunk = last_prefill_chunk_.load(std::memory_order_relaxed);
    s.prefill_tok_s_ema = prefill_tok_s_ema_pub_.load(std::memory_order_relaxed);
    s.shared_prefix_forks = shared_prefix_forks_.load(std::memory_order_relaxed);
    s.shared_prefix_pages = shared_prefix_pages_.load(std::memory_order_relaxed);
    s.shared_prefix_tokens = shared_prefix_tokens_.load(std::memory_order_relaxed);
    s.shared_kv_pages_live = shared_kv_pages_live_.load(std::memory_order_relaxed);
    s.kv_pages_live = kv_pages_live_.load(std::memory_order_relaxed);
    s.fork_waits = fork_waits_.load(std::memory_order_relaxed);
    s.state_checkpoints = state_checkpoints_.load(std::memory_order_relaxed);
    s.async_ssd_restores = async_ssd_restores_.load(std::memory_order_relaxed);
    s.restoring_slots = restoring_slots_.load(std::memory_order_relaxed);
    s.mm_prefill_chunks = mm_prefill_chunks_.load(std::memory_order_relaxed);
    return s;
}

std::vector<Scheduler::SlotInfo> Scheduler::slot_snapshot() const {
    std::vector<SlotInfo> out;
    std::lock_guard<std::mutex> lk(mu_);
    const auto now = std::chrono::steady_clock::now();
    out.reserve(slots_.size());
    for (size_t i = 0; i < slots_.size(); ++i) {
        const auto& sl = slots_[i];
        SlotInfo si;
        si.slot = uint32_t(i);
        si.busy = sl.busy;
        si.prefilling = sl.prefilling;
        si.prompt_tokens = sl.req ? sl.req->prompt_tokens.size() : 0;
        si.generated_tokens = sl.gen_tokens.size();
        si.max_tokens = sl.req ? sl.req->max_tokens : 0;
        si.kv_position = sl.resident_tokens.size();
        si.span_ctx = sl.span_ctx;
        si.waiting_expand = sl.waiting_expand;
        si.prefill_ms = sl.prefill_ms;
        si.decode_ms = sl.decode_ms;
        if (sl.busy && sl.started_at.time_since_epoch().count() != 0) {
            si.elapsed_ms = std::chrono::duration<double, std::milli>(now - sl.started_at).count();
        }
        out.push_back(si);
    }
    return out;
}

Scheduler::HealthSnapshot Scheduler::health_snapshot() const {
    HealthSnapshot hs{};
    hs.kv_unit_tokens = unit_tokens();
    std::lock_guard<std::mutex> lk(mu_);
    SchedulerStats& s = hs.stats;
    s.requests_total = requests_total_.load(std::memory_order_relaxed);
    s.requests_active = requests_active_.load(std::memory_order_relaxed);
    s.requests_queued = queue_.size();
    s.prompt_tokens_total = prompt_tokens_total_.load(std::memory_order_relaxed);
    s.cached_tokens_total = cached_tokens_total_.load(std::memory_order_relaxed);
    s.generated_tokens_total = generated_tokens_total_.load(std::memory_order_relaxed);
    s.vram_slot_hits = vram_slot_hits_.load(std::memory_order_relaxed);
    s.ram_cache_hits = ram_cache_hits_.load(std::memory_order_relaxed);
    s.ssd_cache_hits = ssd_cache_hits_.load(std::memory_order_relaxed);
    s.admission_skips = admission_skips_.load(std::memory_order_relaxed);
    s.admission_holds = admission_holds_.load(std::memory_order_relaxed);
    s.prefill_deferrals = prefill_deferrals_.load(std::memory_order_relaxed);
    s.kv_overflow_finishes = kv_overflow_finishes_.load(std::memory_order_relaxed);
    s.idle_kv_reclaims = idle_kv_reclaims_.load(std::memory_order_relaxed);
    s.last_prefill_chunk = last_prefill_chunk_.load(std::memory_order_relaxed);
    s.prefill_tok_s_ema = prefill_tok_s_ema_pub_.load(std::memory_order_relaxed);
    s.shared_prefix_forks = shared_prefix_forks_.load(std::memory_order_relaxed);
    s.shared_prefix_pages = shared_prefix_pages_.load(std::memory_order_relaxed);
    s.shared_prefix_tokens = shared_prefix_tokens_.load(std::memory_order_relaxed);
    s.shared_kv_pages_live = shared_kv_pages_live_.load(std::memory_order_relaxed);
    s.kv_pages_live = kv_pages_live_.load(std::memory_order_relaxed);
    s.fork_waits = fork_waits_.load(std::memory_order_relaxed);
    s.state_checkpoints = state_checkpoints_.load(std::memory_order_relaxed);
    s.async_ssd_restores = async_ssd_restores_.load(std::memory_order_relaxed);
    s.restoring_slots = restoring_slots_.load(std::memory_order_relaxed);
    s.mm_prefill_chunks = mm_prefill_chunks_.load(std::memory_order_relaxed);

    const auto now = std::chrono::steady_clock::now();
    hs.slots.reserve(slots_.size());
    hs.kv_spans.reserve(slots_.size());
    const uint32_t unit = hs.kv_unit_tokens;
    for (size_t i = 0; i < slots_.size(); ++i) {
        const auto& sl = slots_[i];
        SlotInfo si;
        si.slot = uint32_t(i);
        si.busy = sl.busy;
        si.prefilling = sl.prefilling;
        si.prompt_tokens = sl.req ? sl.req->prompt_tokens.size() : 0;
        si.generated_tokens = sl.gen_tokens.size();
        si.max_tokens = sl.req ? sl.req->max_tokens : 0;
        si.kv_position = sl.resident_tokens.size();
        si.span_ctx = sl.span_ctx;
        si.waiting_expand = sl.waiting_expand;
        si.prefill_ms = sl.prefill_ms;
        si.decode_ms = sl.decode_ms;
        if (sl.busy && sl.started_at.time_since_epoch().count() != 0) {
            si.elapsed_ms = std::chrono::duration<double, std::milli>(now - sl.started_at).count();
        }
        hs.slots.push_back(si);
        const uint32_t eng_span = (i < cached_kv_span_ctx_.size()) ? cached_kv_span_ctx_[i] : 0u;
        const uint32_t span = std::max(sl.span_ctx, eng_span);
        hs.kv_spans.push_back(unit ? span / unit : span);
    }
    hs.free_kv_tokens = cached_free_kv_tokens_;
    hs.kv_used_units = cached_kv_used_units_;
    hs.speculative = cached_spec_stats_;
    return hs;
}

uint64_t Scheduler::kv_pool_tokens() const {
    uint64_t pt = engine_.kv_pool_tokens();
    if (pt == 0u) pt = engine_.kv_capacity_tokens();
    if (pt == 0u) pt = engine_.max_ctx_tokens();
    return pt;
}

uint64_t Scheduler::free_kv_tokens() const {
    std::lock_guard<std::mutex> lk(mu_);
    return cached_free_kv_tokens_;
}

uint32_t Scheduler::kv_used_units() const {
    std::lock_guard<std::mutex> lk(mu_);
    return cached_kv_used_units_;
}

uint32_t Scheduler::kv_unit_tokens() const { return unit_tokens(); }

std::vector<uint32_t> Scheduler::kv_spans() const {
    std::vector<uint32_t> out;
    const uint32_t unit = unit_tokens();
    std::lock_guard<std::mutex> lk(mu_);
    out.reserve(slots_.size());
    for (size_t i = 0; i < slots_.size(); ++i) {
        const uint32_t eng_span = (i < cached_kv_span_ctx_.size()) ? cached_kv_span_ctx_[i] : 0u;
        const uint32_t span = std::max(slots_[i].span_ctx, eng_span);
        out.push_back(unit ? span / unit : span);
    }
    return out;
}

SpeculativeStats Scheduler::speculative_stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return cached_spec_stats_;
}

std::string Scheduler::status_report() const {
    const SchedulerStats s = stats();
    std::ostringstream o;
    const double reuse_pct = (s.prompt_tokens_total > 0u)
        ? (100.0 * double(s.cached_tokens_total) / double(s.prompt_tokens_total)) : 0.0;
    o << "scheduler: slots=" << n_slots_ << " active=" << s.requests_active
      << " queued=" << s.requests_queued << " total_reqs=" << s.requests_total
      << " prompt_toks=" << s.prompt_tokens_total
      << " cached_toks=" << s.cached_tokens_total << " (" << reuse_pct << "%)"
      << " gen_toks=" << s.generated_tokens_total
      << " hits(vram=" << s.vram_slot_hits << ",ram=" << s.ram_cache_hits
      << ",ssd=" << s.ssd_cache_hits << ")"
      << " prefill_ema=" << s.prefill_tok_s_ema << " tok/s"
      << " adm_skips=" << s.admission_skips << " adm_holds=" << s.admission_holds
      << " pf_defer=" << s.prefill_deferrals << " kv_overflow=" << s.kv_overflow_finishes
      << " idle_reclaims=" << s.idle_kv_reclaims << "\n"
      << "  forks=" << s.shared_prefix_forks << " (pages=" << s.shared_prefix_pages
      << ", tokens=" << s.shared_prefix_tokens << ") shared_pages_live=" << s.shared_kv_pages_live
      << "/" << s.kv_pages_live << " fork_waits=" << s.fork_waits
      << " state_ckpts=" << s.state_checkpoints << " async_ssd_restores=" << s.async_ssd_restores
      << " mm_chunks=" << s.mm_prefill_chunks << "\n";
    if (pcache_) o << pcache_->report();
    return o.str();
}

bool Scheduler::is_eos_token(int32_t id) const {
    if (id < 0) return false;
    return (int64_t(id) == engine_.spec().eos_token_id) ||
           (tok_.has_eos() && uint32_t(id) == tok_.eos_id());
}

PrefixImageKeys Scheduler::image_keys(const InferRequest& req, std::vector<uint32_t>* lens) const {
    PrefixImageKeys keys;
    if (lens) lens->clear();
    if (req.n_images() == 0u || image_pad_id_ < 0) return keys;
    const auto& pt = req.prompt_tokens;
    size_t k = 0;
    for (size_t i = 0; i < pt.size();) {
        if (pt[i] != image_pad_id_) {
            ++i;
            continue;
        }
        size_t j = i;
        while (j < pt.size() && pt[j] == image_pad_id_) ++j;
        PrefixImageKey key{};
        key.token_offset = i;
        key.hash = (k < req.image_hashes.size()) ? req.image_hashes[k] : 0x1D1D1D1Dull + k;
        keys.push_back(key);
        if (lens) lens->push_back(uint32_t(j - i));
        ++k;
        i = j;
    }
    return keys;
}

bool Scheduler::cuts_image_runs(const PrefixImageKeys& mm_keys,
                                const std::vector<uint32_t>& mm_lens,
                                uint64_t pos) {
    for (size_t k = 0; k < mm_keys.size() && k < mm_lens.size(); ++k) {
        const uint64_t off = mm_keys[k].token_offset;
        if (pos > off && pos < off + mm_lens[k]) return true;
    }
    return false;
}

bool Scheduler::cuts_image(const ActiveSlot& sl, uint64_t pos) {
    return cuts_image_runs(sl.mm_keys, sl.mm_lens, pos);
}

int Scheduler::pick_slot_for_request(const InferRequest& req, uint64_t& out_vram_reused) {
    out_vram_reused = 0;
    int best_match = -1;
    uint64_t best_match_len = 0;
    int lru_idle = -1;
    uint64_t oldest_seq = ~0ull;
    const std::vector<int32_t>& prompt = req.prompt_tokens;
    const PrefixImageKeys keys = image_keys(req);

    int lru_plain = -1; // LRU idle slot that does not hold a checkpoint this prompt can fork
    uint64_t oldest_plain = ~0ull;
    for (uint32_t s = 0; s < n_slots_; ++s) {
        if (slots_[s].busy) continue;
        if (is_strict_prefix(slots_[s].resident_tokens, prompt)) {
            const uint64_t len = slots_[s].resident_tokens.size();
            // the resident prefix must hold the same images (content hash), not just tokens
            if (len > best_match_len && engine_.slot_pos(s) == len &&
                prefix_mm_hash(keys, len) == prefix_mm_hash(slots_[s].mm_keys, len)) {
                best_match_len = len;
                best_match = int(s);
            }
        }
        if (slots_[s].last_used_seq < oldest_seq) {
            oldest_seq = slots_[s].last_used_seq;
            lru_idle = int(s);
        }
        const auto& ck = slots_[s].state_ckpt;
        const bool forkable = ck && ck->pos < prompt.size() &&
                              engine_.slot_pos(s) >= ck->pos &&
                              same_prefix(ck->tokens, prompt, size_t(ck->pos)) &&
                              ck->mm_hash == prefix_mm_hash(keys, ck->pos);
        if (!forkable && slots_[s].last_used_seq < oldest_plain) {
            oldest_plain = slots_[s].last_used_seq;
            lru_plain = int(s);
        }
    }
    if (best_match >= 0) {
        out_vram_reused = best_match_len;
        return best_match;
    }
    // Do not overwrite the slot whose checkpoint this request is about to fork from.
    return lru_plain >= 0 ? lru_plain : lru_idle;
}

void Scheduler::clear_slot_state(uint32_t sid) {
    ActiveSlot& sl = slots_[sid];
    sl.state_ckpt.reset();
    sl.ckpt_target = 0;
    sl.mm_plan.reset();
    sl.mm_enc.clear();
    if (sl.restoring) restoring_slots_.fetch_sub(1u, std::memory_order_relaxed);
    sl.restoring = false;
    sl.restore_ticket.reset();
    // Release the KV span (brief: finish/reset paths). Guarded on a live lease so a
    // slot that never claimed (or was already reset by the engine) is a no-op here.
    if (engine_.kv_span_ctx(sid) > 0u) engine_.release_span(sid);
    {
        std::lock_guard<std::mutex> lk(mu_);
        sl.span_ctx = 0;
        sl.waiting_expand = false;
    }
    sl.expand_need = 0;
    sl.expand_since = {};
    sl.growth_reserve = 0;
    sl.claim_target_span = 0;
    sl.fork_pending = false;
    sl.deferred_claim_tokens = 0;
}

// -- KV span helpers ---------------------------------------------------------------

uint64_t Scheduler::seg_tokens() const {
    // Host: the runtime span (max_ctx/slots, block-aligned). Resident: the
    // default page budget (pool_tokens/slots). Both come from one getter so
    // admission and the pool's allocation unit always agree.
    const uint64_t st = engine_.kv_span_tokens();
    if (st) return std::max<uint64_t>(1u, st);
    const uint64_t pt = kv_pool_tokens();
    const uint64_t n = n_slots_ ? n_slots_ : 1u;
    return std::max<uint64_t>(1u, pt / n);
}

uint32_t Scheduler::unit_tokens() const {
    const uint32_t u = engine_.kv_unit_tokens();
    return u ? u : kQsaPageTokens; // Phase 1 resident unit; A reports 256 / 65536
}

uint32_t Scheduler::span_limit(uint32_t sid) const {
    const ActiveSlot& sl = slots_[sid];
    uint64_t lim = std::max<uint64_t>(sl.span_ctx, engine_.kv_span_ctx(sid));
    const uint64_t pos = engine_.slot_pos(sid);
    const uint32_t unit = unit_tokens();
    if (unit && pos) {
        // Pages materialised by restore/fork outside a claim are real capacity.
        lim = std::max(lim, ((pos + unit - 1u) / unit) * uint64_t(unit));
    }
    const uint64_t mx = engine_.max_ctx_tokens();
    if (mx && lim > mx) lim = mx;
    return uint32_t(lim);
}

bool Scheduler::ensure_span(uint32_t sid, uint64_t need_abs) {
    ActiveSlot& sl = slots_[sid];
    uint32_t lim = span_limit(sid);
    if (need_abs > lim) {
        const uint32_t unit = unit_tokens() ? unit_tokens() : 1u;
        // Nib-style allocation: a stream grows by whole segments, not by the
        // handful of pages the next chunk happens to need. With one free segment
        // left, the first stream to reach its edge takes it and the others park
        // (waiting_expand) until a release hands a segment back.
        const uint64_t seg = std::max<uint64_t>(1u, seg_tokens());
        const uint32_t seg_units =
            uint32_t((seg + unit - 1u) / unit); // resident 256, host 1
        const uint64_t cur_units = (uint64_t(lim) + unit - 1u) / unit;
        const uint64_t need_units = (need_abs + unit - 1u) / unit;
        const uint64_t target_units =
            ((need_units + seg_units - 1u) / seg_units) * seg_units;
        uint32_t add_units =
            target_units > cur_units ? uint32_t(target_units - cur_units) : 1u;
        if (add_units == 0u) add_units = 1u;
        if (!engine_.grow_span(sid, add_units)) return false;
        const uint32_t new_span = engine_.kv_span_ctx(sid);
        {
            std::lock_guard<std::mutex> lk(mu_);
            sl.span_ctx = new_span;
        }
        lim = span_limit(sid);
        if (need_abs > lim) return false; // grow lied/short: caller parks
    }
    // Span now covers the next token: a parked slot is runnable again.
    const uint64_t pos = sl.prefilling ? uint64_t(sl.pf_cursor) : engine_.slot_pos(sid);
    if (sl.waiting_expand && lim >= pos + 1u) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            sl.waiting_expand = false;
        }
        sl.expand_need = 0;
        sl.expand_since = {};
    }
    return true;
}

void Scheduler::park_slot(uint32_t sid, uint32_t need_tokens) {
    ActiveSlot& sl = slots_[sid];
    if (!sl.waiting_expand) {
        sl.expand_since = Clock::now();
        std::fprintf(stderr,
                     "[scheduler] slot %u waiting_expand (need +%u tokens beyond span %u)\n",
                     sid, need_tokens, sl.span_ctx);
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        sl.waiting_expand = true;
    }
    sl.expand_need = need_tokens;
}

void Scheduler::retry_expansions() {
    for (uint32_t s = 0; s < n_slots_; ++s) {
        ActiveSlot& sl = slots_[s];
        if (!sl.busy || !sl.waiting_expand || !sl.req) continue;
        if (sl.req->cancelled.load(std::memory_order_relaxed)) {
            finish_slot(s, "cancelled"); // a parked slot must still observe cancellation
            continue;
        }
        const uint64_t pos = sl.prefilling ? uint64_t(sl.pf_cursor) : engine_.slot_pos(s);
        ensure_span(s, pos + 1u); // clears waiting_expand when the span covers pos+1
    }
}

void Scheduler::do_claim_span(uint32_t sid) {
    ActiveSlot& sl = slots_[sid];
    const uint32_t target = sl.claim_target_span;
    sl.claim_target_span = 0;
    sl.deferred_claim_tokens = 0;
    if (target == 0u) {
        const uint32_t cur_span = engine_.kv_span_ctx(sid);
        std::lock_guard<std::mutex> lk(mu_);
        sl.span_ctx = cur_span;
        return;
    }
    const uint32_t unit = unit_tokens();
    const uint32_t cur = engine_.kv_span_ctx(sid);
    if (cur < target) {
        const uint32_t deficit_pages = uint32_t((uint64_t(target - cur) + unit - 1u) / unit);
        // Fresh lease: min span is one segment. Partial lease (fork/restore already
        // materialised pages): claim only the deficit.
        const uint32_t seg_pages = uint32_t((seg_tokens() + unit - 1u) / unit);
        const uint32_t min_pages = (cur == 0u) ? seg_pages : deficit_pages;
        if (!engine_.claim_span(sid, deficit_pages, min_pages)) {
            // Not fatal: the request is admitted; the span-boundary logic parks it
            // (waiting_expand) and the expand timeout bounds the wait.
            std::fprintf(stderr,
                         "[scheduler] slot %u claim_span failed (target span %u, pool span %u); "
                         "will park at span edge\n",
                         sid, target, cur);
        }
    }
    const uint32_t final_span = engine_.kv_span_ctx(sid);
    std::lock_guard<std::mutex> lk(mu_);
    sl.span_ctx = final_span;
}

void Scheduler::enforce_timeouts() {
    const auto now = Clock::now();
    for (uint32_t s = 0; s < n_slots_; ++s) {
        ActiveSlot& sl = slots_[s];
        if (!sl.busy || !sl.req) continue;
        if (cfg_.expand_timeout_s > 0.0 && sl.waiting_expand &&
            sl.expand_since.time_since_epoch().count() != 0 &&
            std::chrono::duration<double>(now - sl.expand_since).count() > cfg_.expand_timeout_s) {
            std::fprintf(stderr,
                         "[scheduler] slot %u expand timeout after %.1fs waiting_expand "
                         "(need +%u tokens, span %u)\n",
                         s, cfg_.expand_timeout_s, sl.expand_need, sl.span_ctx);
            finish_slot(s, "error", "expand timeout: KV span could not grow within " +
                                        std::to_string(cfg_.expand_timeout_s) + "s");
            continue;
        }
        if (cfg_.request_timeout_s > 0.0 &&
            sl.started_at.time_since_epoch().count() != 0 &&
            std::chrono::duration<double>(now - sl.started_at).count() > cfg_.request_timeout_s) {
            std::fprintf(stderr, "[scheduler] slot %u request timeout after %.1fs\n",
                         s, cfg_.request_timeout_s);
            finish_slot(s, "error", "request timeout after " +
                                        std::to_string(cfg_.request_timeout_s) + "s");
        }
    }
}

void Scheduler::publish_kv_page_stats() {
    // All pool counters below are O(1): TokenPool maintains live/free/shared/ref
    // page counts incrementally, so the per-tick telemetry refresh no longer
    // walks TokenPool::pages_ or the arena granule bitmap.
    const KvPageStats ps = engine_.kv_page_stats();
    shared_kv_pages_live_.store(ps.shared_pages, std::memory_order_relaxed);
    kv_pages_live_.store(ps.pages, std::memory_order_relaxed);

    const uint64_t free_tok = engine_.free_kv_tokens();
    const uint32_t used_units = engine_.kv_used_units();
    const SpeculativeStats spec = engine_.speculative_stats();
    std::lock_guard<std::mutex> lk(mu_);
    cached_free_kv_tokens_ = free_tok;
    cached_kv_used_units_ = used_units;
    if (cached_kv_span_ctx_.size() != n_slots_) cached_kv_span_ctx_.assign(n_slots_, 0u);
    for (uint32_t s = 0; s < n_slots_; ++s) {
        cached_kv_span_ctx_[s] = engine_.kv_span_ctx(s);
    }
    cached_spec_stats_ = spec;
}

uint32_t Scheduler::compute_target_span(size_t prompt_len, uint64_t reused_tokens) const {
    const uint64_t seg = seg_tokens();
    const uint32_t unit = unit_tokens();
    const uint64_t reused_clamped = std::min<uint64_t>(prompt_len, reused_tokens);
    const uint64_t reused_span =
        (reused_clamped > 0u && unit > 0u)
            ? ((reused_clamped + unit - 1u) / unit) * uint64_t(unit)
            : 0u;
    const uint64_t entry =
        (uint64_t(prompt_len) > reused_span) ? (uint64_t(prompt_len) - reused_span) : 0u;
    uint64_t need_segments = (entry + seg - 1u) / seg;
    if (reused_span == 0u && need_segments == 0u) need_segments = 1u;
    uint64_t target64 = reused_span + need_segments * seg;
    const uint64_t cap = engine_.max_ctx_tokens() ? engine_.max_ctx_tokens() : kv_pool_tokens();
    if (cap && target64 > cap) target64 = cap;
    return uint32_t(target64);
}

Scheduler::ForkPick Scheduler::find_fork_for(int exclude_slot,
                                             const std::vector<int32_t>& prompt,
                                             const PrefixImageKeys& mm_keys,
                                             const std::vector<uint32_t>& mm_lens,
                                             uint64_t max_admit_seq,
                                             uint64_t min_pos) const {
    ForkPick fp{};
    if (!cfg_.enable_prefix_fork || !engine_.supports_prefix_sharing()) return fp;
    for (uint32_t s = 0; s < n_slots_; ++s) {
        if (int(s) == exclude_slot) continue;
        const ActiveSlot& o = slots_[s];
        if (o.restoring) continue;
        // (a) a captured checkpoint whose KV pages the other slot still holds
        if (o.state_ckpt) {
            const uint64_t P = o.state_ckpt->pos;
            if (P > min_pos && P > fp.len && P < prompt.size() &&
                engine_.slot_pos(s) >= P && o.resident_tokens.size() >= P &&
                same_prefix(o.state_ckpt->tokens, prompt, size_t(P)) &&
                o.state_ckpt->mm_hash == prefix_mm_hash(mm_keys, P) &&
                !cuts_image_runs(mm_keys, mm_lens, P)) {
                fp.len = P;
                fp.src = int(s);
            }
        }
        // (b) an OLDER slot still prefilling toward a checkpoint this prompt shares: waiting
        //     for it beats computing (and storing) the same KV twice
        if (o.busy && o.prefilling && o.req && o.ckpt_target > 0u && o.admit_seq < max_admit_seq &&
            o.pf_cursor < o.ckpt_target) {
            const uint64_t P = o.ckpt_target;
            if (P > min_pos && P > fp.pending_len && P < prompt.size() &&
                same_prefix(o.req->prompt_tokens, prompt, size_t(P)) &&
                prefix_mm_hash(o.mm_keys, P) == prefix_mm_hash(mm_keys, P) &&
                !cuts_image_runs(mm_keys, mm_lens, P)) {
                fp.pending_len = P;
            }
        }
    }
    return fp;
}

Scheduler::ForkPick Scheduler::find_fork(uint32_t sid, uint64_t min_pos) const {
    const ActiveSlot& me = slots_[sid];
    if (!me.req) return ForkPick{};
    return find_fork_for(int(sid), me.req->prompt_tokens, me.mm_keys, me.mm_lens,
                         me.admit_seq, min_pos);
}

bool Scheduler::try_fork(uint32_t sid, const ForkPick& fp) {
    if (fp.src < 0 || fp.len == 0u) return false;
    auto& sl = slots_[sid];
    const auto ck = slots_[size_t(fp.src)].state_ckpt; // shared_ptr copy: stays alive
    if (!ck) return false;
    const uint64_t prev_cached = sl.cached_tokens;
    sl.mm_plan.reset();
    sl.mm_enc.clear();
    const uint64_t got = engine_.fork_slot_prefix(sid, uint32_t(fp.src), ck->pos, *ck);
    if (got != ck->pos) {
        // fork unavailable (e.g. HostTiered): the slot was reset, prefill from scratch
        const uint32_t cur_span = engine_.kv_span_ctx(sid); // engine reset dropped the lease
        {
            std::lock_guard<std::mutex> lk(mu_);
            sl.resident_tokens.clear();
            sl.span_ctx = cur_span;
            sl.waiting_expand = false;
        }
        sl.state_ckpt.reset();
        sl.pf_cursor = 0;
        sl.cached_tokens = 0;
        sl.cache_tier = PrefixHitTier::None;
        sl.expand_need = 0;
        return false;
    }
    sl.pf_cursor = size_t(got);
    const uint32_t cur_span = engine_.kv_span_ctx(sid); // lease now covers the shared prefix pages
    {
        std::lock_guard<std::mutex> lk(mu_);
        sl.resident_tokens.assign(ck->tokens.begin(), ck->tokens.end());
        sl.span_ctx = cur_span;
    }
    sl.state_ckpt = ck; // this slot now holds the same pages
    if (span_limit(sid) >= size_t(got) + 1u) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            sl.waiting_expand = false;
        }
        sl.expand_need = 0;
    }
    if (sl.ckpt_target <= got) sl.ckpt_target = 0;
    if (sl.checkpoint_pos <= got) sl.checkpoint_pos = 0;
    sl.cached_tokens = got;
    sl.cache_tier = PrefixHitTier::Ram; // in-VRAM zero-copy hit
    if (got > prev_cached) cached_tokens_total_.fetch_add(got - prev_cached, std::memory_order_relaxed);
    const uint64_t pages_per_pool = got / kQsaPageTokens;
    shared_prefix_forks_.fetch_add(1u, std::memory_order_relaxed);
    shared_prefix_pages_.fetch_add(pages_per_pool * (engine_.has_mtp() ? 2u : 1u),
                                   std::memory_order_relaxed);
    shared_prefix_tokens_.fetch_add(got, std::memory_order_relaxed);
    publish_kv_page_stats();
    return true;
}

void Scheduler::finish_restore_slot(uint32_t sid) {
    auto& sl = slots_[sid];
    auto ticket = std::move(sl.restore_ticket);
    sl.restoring = false;
    restoring_slots_.fetch_sub(1u, std::memory_order_relaxed);
    if (!ticket || !pcache_) return;
    PrefixRestoreStats ps{};
    const bool from_disk = ticket->job != nullptr; // a background read (not a buffer hit)
    const uint64_t got = pcache_->finish_restore(*ticket, &ps);
    if (got > 0u) {
        sl.pf_cursor = size_t(got);
        sl.cached_tokens = got;
        sl.cache_tier = ps.tier;
        sl.restore_ms = ps.restore_ms;
        {
            std::lock_guard<std::mutex> lk(mu_);
            sl.resident_tokens.assign(sl.req->prompt_tokens.begin(),
                                      sl.req->prompt_tokens.begin() + ptrdiff_t(got));
        }
        if (ps.tier == PrefixHitTier::Ssd) {
            ssd_cache_hits_.fetch_add(1u, std::memory_order_relaxed);
            if (from_disk && pcache_->async_io()) {
                async_ssd_restores_.fetch_add(1u, std::memory_order_relaxed);
            }
        } else {
            ram_cache_hits_.fetch_add(1u, std::memory_order_relaxed);
        }
        cached_tokens_total_.fetch_add(got, std::memory_order_relaxed);
        if (sl.ckpt_target <= got) sl.ckpt_target = 0;
    } else {
        sl.pf_cursor = 0;
        std::lock_guard<std::mutex> lk(mu_);
        sl.resident_tokens.clear();
    }
    // The restore materialised its pages (and reset the slot first): mirror the lease
    // and claim the deferred admission target now that the slot is no longer restoring.
    sl.deferred_claim_tokens = 0;
    if (sl.claim_target_span > 0u) {
        do_claim_span(sid);
    } else {
        const uint32_t cur_span = engine_.kv_span_ctx(sid);
        std::lock_guard<std::mutex> lk(mu_);
        sl.span_ctx = cur_span;
    }
    publish_kv_page_stats();
}

uint32_t Scheduler::n_decoding() const {
    uint32_t n = 0;
    for (uint32_t s = 0; s < n_slots_; ++s) {
        if (slots_[s].busy && !slots_[s].prefilling) ++n;
    }
    return n;
}

uint32_t Scheduler::n_prefilling() const {
    uint32_t n = 0;
    for (uint32_t s = 0; s < n_slots_; ++s) {
        if (slots_[s].busy && slots_[s].prefilling && !slots_[s].restoring) ++n;
    }
    return n;
}

uint64_t Scheduler::reclaimable_idle_kv(int keep_slot) const {
    uint64_t r = 0;
    for (uint32_t s = 0; s < n_slots_; ++s) {
        if (slots_[s].busy || int(s) == keep_slot) continue;
        r += engine_.slot_pos(s);
    }
    return r;
}

uint64_t Scheduler::outstanding_kv_need() const {
    // KV the already-admitted requests are still expected to claim: the rest of their
    // prompt plus a bounded generation reserve.
    uint64_t need = 0;
    for (uint32_t s = 0; s < n_slots_; ++s) {
        const auto& sl = slots_[s];
        if (!sl.busy || !sl.req) continue;
        if (sl.prefilling) need += sl.req->prompt_tokens.size() - std::min(sl.pf_cursor, sl.req->prompt_tokens.size());
        const uint64_t gen_left = sl.req->max_tokens > sl.gen_tokens.size()
            ? uint64_t(sl.req->max_tokens) - sl.gen_tokens.size() : 0u;
        need += std::min<uint64_t>(gen_left, cfg_.admission_decode_reserve);
    }
    return need;
}

uint64_t Scheduler::ensure_kv_free(uint64_t need, int keep_slot) {
    uint64_t f = engine_.free_kv_tokens();
    while (f < need) {
        int victim = -1;
        uint64_t oldest = ~0ull;
        for (uint32_t s = 0; s < n_slots_; ++s) {
            if (slots_[s].busy || int(s) == keep_slot || engine_.slot_pos(s) == 0u) continue;
            if (slots_[s].last_used_seq < oldest) {
                oldest = slots_[s].last_used_seq;
                victim = int(s);
            }
        }
        if (victim < 0) break;
        // The idle slot only held a reusable VRAM prefix (its turn-boundary snapshot, if any,
        // stays in the PrefixCache); dropping it changes no request's output.
        engine_.reset_slot(uint32_t(victim));
        {
            std::lock_guard<std::mutex> lk(mu_);
            slots_[size_t(victim)].resident_tokens.clear();
        }
        slots_[size_t(victim)].mm_keys.clear();
        clear_slot_state(uint32_t(victim));
        idle_kv_reclaims_.fetch_add(1u, std::memory_order_relaxed);
        f = engine_.free_kv_tokens();
    }
    return f;
}

void Scheduler::admit_pending() {
    for (;;) {
        std::shared_ptr<InferRequest> next_req;
        std::vector<std::shared_ptr<InferRequest>> dropped; // cancelled / empty, finish unlocked
        int chosen_slot = -1;
        uint64_t vram_reused = 0;
        uint32_t admit_reserve = 0;      // growth reserve (segments) for the chosen request
        uint32_t admit_target_span = 0;  // span tokens to claim for the chosen request
        uint64_t admit_deferred_tokens = 0; // new KV tokens needed if fork claim is deferred

        bool any_busy = false;
        for (uint32_t s = 0; s < n_slots_; ++s) any_busy = any_busy || slots_[s].busy;

        {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto it = queue_.begin(); it != queue_.end();) {
                if ((*it)->cancelled.load(std::memory_order_relaxed) || (*it)->prompt_tokens.empty()) {
                    dropped.push_back(std::move(*it));
                    it = queue_.erase(it);
                } else {
                    ++it;
                }
            }
            if (!queue_.empty()) {
                // Strict oldest-first admission (phase01-api.md §3.1): only the head is
                // considered. Nib-style arithmetic in segments:
                //   seg            = pool_tokens / n_slots
                //   need_segments  = max(1, ceil((prompt - reused_span) / seg))
                //   headroom       = (reused_span + need_segments*seg) - prompt
                //   growth_reserve = (max_tokens > headroom && max_tokens > 0)
                //                      ? cfg.growth_reserve_segments : 0
                //   admit iff free_segments >= need_segments + growth_reserve
                // Zero-copy prefix forks (ready or pending on an older slot) share their
                // prefix pages by refcount (0 new pages) and defer claiming their tail
                // segments until the fork lands; their deferred tail need is subtracted
                // from free_kv_tokens() so admission never over-commits the pool.
                const InferRequest& r = *queue_.front();
                uint64_t reused = 0;
                const int slot = pick_slot_for_request(r, reused);
                if (slot >= 0) { // an idle slot exists
                    const uint64_t seg = seg_tokens();
                    const uint32_t unit = unit_tokens();
                    const uint64_t prompt = r.prompt_tokens.size();
                    std::vector<uint32_t> req_mm_lens;
                    const PrefixImageKeys req_mm_keys = image_keys(r, &req_mm_lens);
                    if (cuts_image_runs(req_mm_keys, req_mm_lens, reused)) reused = 0;

                    uint64_t kv_reused = reused;
                    const ForkPick fp_admit = find_fork_for(
                        slot, r.prompt_tokens, req_mm_keys, req_mm_lens, ~0ull, 0u);
                    const uint64_t fork_best = std::max(fp_admit.len, fp_admit.pending_len);
                    if (fork_best > 0u) {
                        uint64_t cache_len = pcache_
                            ? pcache_->best_match_len(r.prompt_tokens,
                                                      /*require_strict_prefix=*/true,
                                                      req_mm_keys)
                            : 0u;
                        if (cuts_image_runs(req_mm_keys, req_mm_lens, cache_len)) cache_len = 0;
                        const bool prefer_fork = (fork_best + kQsaPageTokens > cache_len);
                        if (prefer_fork && fork_best > kv_reused) kv_reused = fork_best;
                    }

                    const uint64_t reused_clamped = std::min(prompt, kv_reused);
                    const uint64_t reused_span =
                        (reused_clamped > 0u && unit > 0u)
                            ? ((reused_clamped + unit - 1u) / unit) * uint64_t(unit)
                            : 0u;
                    const uint64_t entry = (prompt > reused_span) ? (prompt - reused_span) : 0u;
                    uint64_t need_segments = (entry + seg - 1u) / seg;
                    if (reused_span == 0u && need_segments == 0u) need_segments = 1u;
                    const uint64_t total_span = reused_span + need_segments * seg;
                    const uint64_t headroom = total_span > prompt ? (total_span - prompt) : 0u;
                    const uint32_t reserve =
                        (cfg_.growth_reserve_segments > 0u && r.max_tokens > 0u &&
                         uint64_t(r.max_tokens) > headroom)
                            ? cfg_.growth_reserve_segments
                            : 0u;

                    uint64_t deferred = 0;
                    for (uint32_t s = 0; s < n_slots_; ++s) {
                        if (slots_[s].busy) deferred += slots_[s].deferred_claim_tokens;
                    }
                    const uint64_t raw_free = engine_.free_kv_tokens();
                    const uint64_t avail_free = raw_free > deferred ? (raw_free - deferred) : 0u;
                    const uint64_t free_segments = seg ? avail_free / seg : 0u;
                    // Nothing running means nothing will ever free up: always admit the
                    // head (a failed claim then parks it at the span edge, bounded by
                    // the expand/request timeouts, instead of queueing forever).
                    const bool fits =
                        !any_busy || (free_segments >= need_segments + reserve);
                    if (fits) {
                        uint64_t target64 = total_span;
                        const uint64_t cap =
                            engine_.max_ctx_tokens() ? engine_.max_ctx_tokens() : kv_pool_tokens();
                        if (cap && target64 > cap) target64 = cap;
                        chosen_slot = slot;
                        vram_reused = reused;
                        admit_reserve = reserve;
                        admit_target_span = uint32_t(target64);
                        admit_deferred_tokens = need_segments * seg;
                        next_req = std::move(queue_.front());
                        queue_.pop_front();
                        skip_head_ = nullptr; // legacy skip accounting no longer used
                        skip_count_ = 0;
                    } else {
                        admission_holds_.fetch_add(1u, std::memory_order_relaxed);
                    }
                }
            }
        }

        for (auto& r : dropped) {
            if (!r->on_done) continue;
            InferSummary sum{};
            sum.prompt_tokens = r->prompt_tokens.size();
            if (r->cancelled.load(std::memory_order_relaxed)) {
                sum.finish_reason = "cancelled";
            } else {
                sum.finish_reason = "error";
                sum.error = "empty prompt";
            }
            r->on_done(sum);
        }
        if (!next_req) return;

        const uint32_t sid = uint32_t(chosen_slot);
        auto& sl = slots_[sid];
        auto decoder = std::make_unique<Tokenizer::StreamDecoder>(&tok_);
        const size_t prompt_len = next_req->prompt_tokens.size();
        {
            std::lock_guard<std::mutex> lk(mu_);
            sl.busy = true;
            sl.started_at = std::chrono::steady_clock::now();
            sl.req = std::move(next_req);
            sl.prefilling = true;
            sl.prefill_ms = 0.0;
            sl.decode_ms = 0.0;
            sl.gen_tokens.clear();
            sl.span_ctx = 0;
            sl.waiting_expand = false;
        }
        sl.last_used_seq = ++use_seq_;
        sl.admit_seq = ++admit_seq_;
        sl.decoder = std::move(decoder);
        sl.pf_cursor = 0;
        sl.checkpoint_pos = 0;
        sl.cached_tokens = 0;
        sl.cache_tier = PrefixHitTier::None;
        sl.restore_ms = 0.0;
        sl.next_in_token = -1;
        sl.tail_buf.clear();
        sl.decode_step_idx = 0;
        sl.expand_need = 0;
        sl.expand_since = {};
        sl.growth_reserve = admit_reserve;
        sl.claim_target_span = 0; // set at the claim step, after prefix acquisition
        sl.fork_pending = false;
        sl.deferred_claim_tokens = 0;
        requests_active_.fetch_add(1u, std::memory_order_relaxed);
        prompt_tokens_total_.fetch_add(prompt_len, std::memory_order_relaxed);

        try {
            const auto& pt = sl.req->prompt_tokens;
            sl.mm_keys = image_keys(*sl.req, &sl.mm_lens);
            sl.mm_plan.reset();
            sl.mm_enc.clear();
            sl.ckpt_target = 0;
            // A reused prefix must never end inside an image (its tail would need a partial
            // image schedule); such hits are simply not used.
            if (cuts_image(sl, vram_reused)) vram_reused = 0;

            // 1. Compare idle VRAM slot prefix vs a zero-copy fork vs PrefixCache (RAM/SSD).
            uint64_t cache_len = pcache_
                ? pcache_->best_match_len(pt, /*require_strict_prefix=*/true, sl.mm_keys)
                : 0u;
            if (cuts_image(sl, cache_len)) cache_len = 0;
            const ForkPick fp = find_fork(sid, 0u);
            const uint64_t fork_best = std::max(fp.len, fp.pending_len);
            bool fork_pending = false;
            if (vram_reused > 0u && vram_reused >= cache_len && vram_reused >= fork_best) {
                // Continue in place: the slot keeps its pages (and its state checkpoint, which
                // lies inside the reused prefix).
                sl.pf_cursor = size_t(vram_reused);
                sl.cached_tokens = vram_reused;
                sl.cache_tier = PrefixHitTier::Ram; // in-VRAM zero-copy hit
                vram_slot_hits_.fetch_add(1u, std::memory_order_relaxed);
                cached_tokens_total_.fetch_add(vram_reused, std::memory_order_relaxed);
                admit_target_span = compute_target_span(prompt_len, vram_reused);
            } else {
                engine_.reset_slot(sid);
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    sl.resident_tokens.clear();
                }
                clear_slot_state(sid);
                // A fork (now, or once an older slot reaches its checkpoint) shares KV pages by
                // reference; prefer it unless the cache saves at least one more whole page.
                const bool prefer_fork = fork_best > 0u && fork_best + kQsaPageTokens > cache_len;
                if (prefer_fork && fp.len > 0u && fp.len >= fp.pending_len) {
                    const bool forked = try_fork(sid, fp);
                    admit_target_span = compute_target_span(prompt_len, forked ? sl.pf_cursor : 0u);
                } else if (prefer_fork) {
                    // Pending fork: an older slot is prefilling toward a matching checkpoint.
                    // Defer do_claim_span() until try_fork() runs so we do not allocate
                    // duplicate pages for the shared prefix while waiting.
                    fork_pending = true;
                } else if (cache_len > 0u && pcache_) {
                    admit_target_span = compute_target_span(prompt_len, 0u);
                    ensure_kv_free(cache_len, int(sid));
                    auto ticket = pcache_->begin_restore(sid, pt, /*require_strict_prefix=*/true,
                                                         sl.mm_keys);
                    if (ticket && ticket->finished) {
                        sl.restore_ticket = std::move(ticket);
                        sl.restoring = true;
                        restoring_slots_.fetch_add(1u, std::memory_order_relaxed);
                        finish_restore_slot(sid);
                    } else if (ticket) {
                        // SSD read in the background: the slot waits, the others keep going.
                        sl.restore_ticket = std::move(ticket);
                        sl.restoring = true;
                        restoring_slots_.fetch_add(1u, std::memory_order_relaxed);
                    }
                } else {
                    admit_target_span = compute_target_span(prompt_len, 0u);
                }
            }

            // 2. If starting before the end of the first `<|im_end|>` message (shared system prompt),
            //    schedule a mid-prompt checkpoint there so subsequent requests sharing the system
            //    prompt (concurrent workers, Anthropic/OpenAI sessions) hit the PrefixCache!
            size_t sys_end = 0;
            if (im_end_id_ >= 0 && pt.size() >= 80u) {
                for (size_t i = 64u; i + 9u < pt.size(); ++i) {
                    if (pt[i] == im_end_id_) {
                        sys_end = i + 1u;
                        break;
                    }
                }
            }
            if (pcache_ && sl.pf_cursor == 0u && sl.req->n_images() == 0u && !sl.restoring) {
                sl.checkpoint_pos = sys_end;
            }
            if (sl.restoring) sl.checkpoint_pos = sys_end; // decided after the read lands

            // 3. Concurrency Phase 2: page-aligned state checkpoint for zero-copy forks. The
            //    system-prompt boundary floored to a page; without one, the prompt's last page
            //    boundary (a re-sent / extended conversation).
            if (cfg_.enable_prefix_fork && engine_.supports_prefix_sharing()) {
                size_t tgt = (sys_end / kQsaPageTokens) * kQsaPageTokens;
                if (tgt == 0u && pt.size() > kQsaPageTokens) {
                    tgt = ((pt.size() - 1u) / kQsaPageTokens) * kQsaPageTokens;
                }
                const bool have = sl.state_ckpt && sl.state_ckpt->pos == tgt;
                if (tgt >= kQsaPageTokens && tgt > sl.pf_cursor && !have && !cuts_image(sl, tgt)) {
                    sl.ckpt_target = tgt;
                }
            }

            // 4. Claim the admission span into the pool lease. Deferred while an async
            //    SSD restore or pending zero-copy prefix fork is in flight (claimed once
            //    the restore/fork materialises the prefix pages); a failed claim is not
            //    fatal — the span-edge logic parks the slot.
            sl.growth_reserve = admit_reserve;
            sl.claim_target_span = admit_target_span;
            sl.fork_pending = fork_pending;
            if (sl.restoring) {
                sl.deferred_claim_tokens = admit_target_span;
                const uint32_t cur_span = engine_.kv_span_ctx(sid);
                std::lock_guard<std::mutex> lk(mu_);
                sl.span_ctx = cur_span;
            } else if (sl.fork_pending) {
                sl.deferred_claim_tokens = admit_deferred_tokens;
                const uint32_t cur_span = engine_.kv_span_ctx(sid);
                std::lock_guard<std::mutex> lk(mu_);
                sl.span_ctx = cur_span;
            } else {
                sl.deferred_claim_tokens = 0;
                do_claim_span(sid);
            }
            publish_kv_page_stats();
        } catch (const std::exception& e) {
            finish_slot(sid, "error", e.what());
        }
    }
}

size_t Scheduler::next_prefill_take(size_t rem, bool is_mm) const {
    const size_t full = std::min<size_t>(chunk_w_, rem);
    const uint32_t dec = n_decoding();
    // Solo hybrid text prefill: when no slot is decoding and no other slot is actively
    // prefilling, pass up to solo_hybrid_macro_tokens so Engine::prefill() engages its
    // layer-major hybrid path (amortizing cold-expert PCIe sweeps across multiple W chunks).
    if (!is_mm && dec == 0u && n_prefilling() <= 1u &&
        engine_.is_hybrid() && cfg_.solo_hybrid_macro_tokens > chunk_w_) {
        return std::min<size_t>(cfg_.solo_hybrid_macro_tokens, rem);
    }
    // No decoder to protect (or adaptive shrinking disabled): maximum prefill throughput.
    if (cfg_.interleave_prefill_ms <= 0.0 || dec == 0u) return full;
    const size_t lo = std::max<size_t>(1u, std::min<size_t>(cfg_.min_prefill_chunk, chunk_w_));
    size_t t = lo; // no measurement yet: start small, the first chunk calibrates the EMA
    if (prefill_tok_s_ema_ > 0.0) {
        const double want = prefill_tok_s_ema_ * cfg_.interleave_prefill_ms / 1000.0;
        t = (want >= double(chunk_w_)) ? size_t(chunk_w_)
                                       : std::max(lo, size_t(std::max(0.0, want)));
        if (t < chunk_w_) {
            // WMMA/GDN-friendly sizes: multiples of 64 (128 once the chunk is >= 256).
            const size_t gran = (t >= 256u) ? 128u : 64u;
            if (t >= gran) t = (t / gran) * gran;
            t = std::max(t, lo);
        }
    }
    return std::min(t, rem);
}

bool Scheduler::step_one_prefill_chunk(uint32_t sid) {
    auto& sl = slots_[sid];
    if (!sl.busy || !sl.prefilling) return false;
    if (sl.req->cancelled.load(std::memory_order_relaxed)) {
        finish_slot(sid, "cancelled");
        return true;
    }
    if (sl.waiting_expand) return false; // parked at its span edge; retried at tick top
    if (sl.restoring) return false; // waiting for its SSD read (polled by the worker loop)

    // Concurrency Phase 2: share another slot's page-aligned prefix instead of recomputing
    // it, or wait for an older slot that is about to checkpoint the same prefix.
    if (cfg_.enable_prefix_fork && (!sl.mm_plan || sl.mm_plan->cursor == 0u)) {
        const ForkPick fp = find_fork(sid, sl.pf_cursor);
        if (fp.len > 0u && fp.len >= fp.pending_len) {
            const bool forked = try_fork(sid, fp);
            if (sl.fork_pending) {
                sl.fork_pending = false;
                sl.deferred_claim_tokens = 0;
                sl.claim_target_span =
                    compute_target_span(sl.req->prompt_tokens.size(), forked ? sl.pf_cursor : 0u);
                do_claim_span(sid);
                publish_kv_page_stats();
            }
        } else if (fp.pending_len > 0u) {
            fork_waits_.fetch_add(1u, std::memory_order_relaxed);
            return false; // yield this turn; the older slot prefills toward the checkpoint
        } else if (sl.fork_pending) {
            // The older slot we were waiting on did not produce the checkpoint (e.g. cancelled
            // or finished early): claim our full span now and prefill from scratch.
            sl.fork_pending = false;
            sl.deferred_claim_tokens = 0;
            sl.claim_target_span =
                compute_target_span(sl.req->prompt_tokens.size(), sl.pf_cursor);
            do_claim_span(sid);
            publish_kv_page_stats();
        }
    }

    const size_t total = sl.req->prompt_tokens.size();
    const size_t rem = total - sl.pf_cursor;
    const bool mm = sl.req->n_images() > 0u;
    size_t take = (mm && !cfg_.chunked_multimodal) ? rem : next_prefill_take(rem, mm);
    bool hit_sys_checkpoint = false;
    if (sl.checkpoint_pos > sl.pf_cursor && sl.pf_cursor + take >= sl.checkpoint_pos &&
        sl.checkpoint_pos < total) {
        take = sl.checkpoint_pos - sl.pf_cursor;
        hit_sys_checkpoint = true;
    }
    // Stop exactly at the page-aligned state checkpoint (it may precede the sys checkpoint).
    bool hit_state_ckpt = false;
    if (sl.ckpt_target > sl.pf_cursor && sl.pf_cursor + take >= sl.ckpt_target &&
        sl.ckpt_target < total) {
        if (sl.pf_cursor + take > sl.ckpt_target) hit_sys_checkpoint = false;
        take = sl.ckpt_target - sl.pf_cursor;
        hit_state_ckpt = true;
    }
    const bool is_last = (sl.pf_cursor + take == total);

    // Span pre-check: never start a chunk the slot's KV span cannot hold. Grow the lease
    // by the deficit; if the pool cannot grow it, park (waiting_expand) instead of
    // truncating or failing — retry_expansions() retries at the top of each tick and
    // only the expand/request timeouts finish the slot.
    {
        const uint64_t need_abs = uint64_t(sl.pf_cursor) + uint64_t(take);
        // Reclaim idle slots' cached KV first (cheap; usually already released).
        if (need_abs > span_limit(sid) &&
            engine_.free_kv_tokens() < engine_.kv_append_cost_tokens(sid, take)) {
            ensure_kv_free(engine_.kv_append_cost_tokens(sid, take), int(sid));
        }
        if (!ensure_span(sid, need_abs)) {
            const uint32_t lim = span_limit(sid);
            const uint32_t need = need_abs > lim ? uint32_t(need_abs - lim) : 1u;
            prefill_deferrals_.fetch_add(1u, std::memory_order_relaxed);
            park_slot(sid, need);
            return false;
        }
    }

    std::vector<int32_t> chunk(
        sl.req->prompt_tokens.begin() + ptrdiff_t(sl.pf_cursor),
        sl.req->prompt_tokens.begin() + ptrdiff_t(sl.pf_cursor + take));

    kern::SampleParams sp = sl.req->sample;
    if (sp.temperature > 0.0f) {
        sp.seed = mix_req_seed(sp.seed, 0u);
    }

    const auto t0 = Clock::now();
    try {
        StepOutput out{};
        if (mm) {
            const bool pre_encoded = !sl.req->encoded_images.empty();
            if (!vision_ && !pre_encoded) {
                throw std::runtime_error("multimodal request received but --mmproj was not loaded");
            }
            if (!sl.mm_plan) {
                if (sl.mm_keys.size() != sl.req->n_images()) {
                    throw std::runtime_error("multimodal prompt has " +
                                             std::to_string(sl.mm_keys.size()) +
                                             " <|image_pad|> runs for " +
                                             std::to_string(sl.req->n_images()) + " images");
                }
                // Encode only the images not already inside the reused prefix, once per
                // request; the plan holds the whole remaining prompt's 3-D M-RoPE schedule.
                std::vector<PreprocessedImage> todo;
                std::vector<size_t> todo_idx;
                sl.mm_enc.clear();
                for (size_t k = 0; k < sl.mm_keys.size(); ++k) {
                    if (sl.mm_keys[k].token_offset >= sl.pf_cursor) {
                        if (pre_encoded) sl.mm_enc.push_back(sl.req->encoded_images[k]);
                        else todo.push_back(sl.req->images[k]);
                        todo_idx.push_back(k);
                    }
                }
                if (!pre_encoded && !todo.empty()) sl.mm_enc = vision_->encode_batch(todo);
                PrefillInput pin{};
                pin.tokens.assign(sl.req->prompt_tokens.begin() + ptrdiff_t(sl.pf_cursor),
                                  sl.req->prompt_tokens.end());
                for (size_t j = 0; j < sl.mm_enc.size(); ++j) {
                    const auto& ei = sl.mm_enc[j];
                    const size_t k = todo_idx[j];
                    if (ei.n_tokens() != sl.mm_lens[k]) {
                        throw std::runtime_error("multimodal prompt missing <|image_pad|> tokens");
                    }
                    ImageEmbedSlice slc{};
                    slc.token_offset = size_t(sl.mm_keys[k].token_offset) - sl.pf_cursor;
                    slc.grid_t = ei.grid_t;
                    slc.grid_h = ei.grid_h;
                    slc.grid_w = ei.grid_w;
                    slc.spatial_merge = ei.spatial_merge;
                    slc.embeds = ei.embeds.data();
                    pin.images.push_back(slc);
                }
                sl.mm_plan = std::make_unique<MultimodalPrefillPlan>(
                    engine_.prepare_multimodal_prefill(sid, pin));
            }
            out = engine_.prefill_multimodal_chunk(*sl.mm_plan, take, sp,
                                                   /*update_seen=*/(is_last && sl.req->max_tokens > 0u));
            mm_prefill_chunks_.fetch_add(1u, std::memory_order_relaxed);
            if (sl.mm_plan->done()) {
                sl.mm_plan.reset();
                sl.mm_enc.clear();
            }
        } else {
            out = engine_.prefill(
                sid, chunk, sp, /*update_seen=*/(is_last && sl.req->max_tokens > 0u));
        }
        {
            const double dt_ms = ms_since(t0);
            last_prefill_chunk_.store(take, std::memory_order_relaxed);
            // Throughput EMA for the time-budgeted chunk size (tiny chunks are launch-bound noise;
            // solo hybrid macro-windows > chunk_w_ run layer-major and must not bias the
            // chunk-major interleaved EMA).
            if (take >= 64u && take <= chunk_w_ && dt_ms > 0.0) {
                const double tps = double(take) * 1000.0 / dt_ms;
                prefill_tok_s_ema_ = (prefill_tok_s_ema_ <= 0.0)
                    ? tps : (0.75 * prefill_tok_s_ema_ + 0.25 * tps);
                prefill_tok_s_ema_pub_.store(prefill_tok_s_ema_, std::memory_order_relaxed);
            }
            sl.pf_cursor += take;
            std::lock_guard<std::mutex> lk(mu_);
            sl.prefill_ms += dt_ms;
            sl.resident_tokens.insert(sl.resident_tokens.end(), chunk.begin(), chunk.end());
        }

        if (hit_state_ckpt && sl.pf_cursor == sl.ckpt_target &&
            sl.resident_tokens.size() == engine_.slot_pos(sid)) {
            auto st = std::make_shared<SlotStateSnapshot>(
                engine_.save_slot_state(sid, sl.resident_tokens));
            st->mm_hash = prefix_mm_hash(sl.mm_keys, st->pos);
            sl.state_ckpt = std::move(st);
            sl.ckpt_target = 0;
            state_checkpoints_.fetch_add(1u, std::memory_order_relaxed);
        }
        const bool finished_prefill = (sl.pf_cursor >= total);

        if (hit_sys_checkpoint) {
            sl.checkpoint_pos = 0;
            if (pcache_ && sl.resident_tokens.size() == engine_.slot_pos(sid)) {
                pcache_->save(sid, sl.resident_tokens, SnapshotKind::Checkpoint, sl.mm_keys);
            }
        }

        if (finished_prefill) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                sl.prefilling = false;
            }
            // Prompt turn-boundary snapshot: captured AFTER the first token is
            // emitted below so prefix-cache capture/serialization never blocks
            // TTFT. The early-finish paths (max_tokens==0 / immediate EOS / stop
            // sequence on the first piece) still save before finishing.
            bool prompt_saved = false;
            auto save_prompt_snapshot = [&]() {
                if (prompt_saved) return;
                prompt_saved = true;
                if (pcache_ && sl.resident_tokens.size() == engine_.slot_pos(sid)) {
                    pcache_->save(sid, sl.resident_tokens, SnapshotKind::Prompt, sl.mm_keys);
                }
            };
            if (sl.req->max_tokens == 0u) {
                save_prompt_snapshot();
                finish_slot(sid, "length");
                return true;
            }
            const int32_t first_tok = out.tokens[0];
            {
                std::lock_guard<std::mutex> lk(mu_);
                sl.gen_tokens.push_back(first_tok);
            }
            generated_tokens_total_.fetch_add(1u, std::memory_order_relaxed);
            sl.next_in_token = first_tok;

            if (!sl.req->ignore_eos && is_eos_token(first_tok)) {
                save_prompt_snapshot();
                finish_slot(sid, "stop");
                return true;
            }
            const std::string piece = sl.decoder->feed(uint32_t(first_tok));
            if (!piece.empty()) {
                sl.tail_buf += piece;
                if (sl.tail_buf.size() > 256u) {
                    sl.tail_buf.erase(0, sl.tail_buf.size() - 256u);
                }
                if (sl.req->on_piece) sl.req->on_piece(first_tok, piece);
                // First token is on the wire: now persist the prompt snapshot.
                save_prompt_snapshot();
                for (const auto& sseq : sl.req->stop_sequences) {
                    if (!sseq.empty() && sl.tail_buf.find(sseq) != std::string::npos) {
                        finish_slot(sid, "stop");
                        return true;
                    }
                }
            }
            // (piece can be empty while the stream decoder buffers a multi-byte
            // token; the snapshot is still saved right after the emission attempt.)
            save_prompt_snapshot();
            if (sl.gen_tokens.size() >= sl.req->max_tokens) {
                finish_slot(sid, "length");
            }
        }
    } catch (const std::exception& e) {
        const std::string msg = e.what();
        const bool capacity = msg.find("capacity") != std::string::npos;
        // Park instead of failing only when the engine provably mutated nothing
        // (slot_pos still matches our tracked resident tokens): retrying then
        // re-appends the same chunk safely. Any partial append keeps today's
        // fail-the-slot behaviour.
        if (capacity && engine_.slot_pos(sid) == sl.resident_tokens.size()) {
            const uint32_t lim = span_limit(sid);
            const uint64_t need_abs = uint64_t(sl.pf_cursor) + uint64_t(take);
            park_slot(sid, need_abs > lim ? uint32_t(need_abs - lim) : 1u);
            std::fprintf(stderr, "[scheduler] slot %u parked on prefill capacity: %s\n",
                         sid, msg.c_str());
            return false;
        }
        finish_slot(sid, "error", e.what());
    }
    return true;
}

bool Scheduler::step_decode_batch() {
    std::vector<uint32_t> dec_slots;
    for (uint32_t s = 0; s < n_slots_; ++s) {
        if (slots_[s].busy && !slots_[s].prefilling && !slots_[s].waiting_expand) {
            if (slots_[s].req->cancelled.load(std::memory_order_relaxed)) {
                finish_slot(s, "cancelled");
                continue;
            }
            dec_slots.push_back(s);
        }
    }
    if (dec_slots.empty()) return false;

    // ---- Per-slot overflow isolation (before any engine work) ------------------------
    // 1. Per-slot context: a decode step appends at slot_pos; a slot already at max_ctx
    //    finishes alone with "length".
    // 2. Shared KV pool: if the step's page needs exceed the free pool (after reclaiming idle
    //    slots' cached KV), MTP slots first fall back to d = 0 (newest first, lossless), then
    //    the newest decoding request finishes alone with "length" and its KV is reclaimed,
    //    until the older requests fit.
    const uint64_t max_ctx = engine_.max_ctx_tokens();
    const bool use_spec = engine_.has_speculative();
    const uint64_t win_max = engine_.has_dflash2()
        ? uint64_t(engine_.config().dflash2_max_verify)
        : (engine_.has_mtp() ? 1ull + engine_.config().mtp_max_draft : 1ull);
    std::vector<int32_t> d_override(n_slots_, -1);
    std::vector<uint64_t> want_tokens(n_slots_, 0);
    {
        std::vector<uint32_t> keep;
        keep.reserve(dec_slots.size());
        // 1. Genuine context end: pos+1 > max_ctx can never grow — finish "length".
        for (uint32_t sid : dec_slots) {
            if (engine_.slot_pos(sid) + 1u > max_ctx) {
                kv_overflow_finishes_.fetch_add(1u, std::memory_order_relaxed);
                finish_slot(sid, "length");
            } else {
                keep.push_back(sid);
            }
        }
        dec_slots.swap(keep);
        if (dec_slots.empty()) return false;

        // 2. Span boundary: room inside the current lease. No room -> grow by the
        //    deficit (1 unit for a single token); growth failure parks the slot
        //    (waiting_expand) instead of truncating it. Want is capped to the room
        //    (lossless: the draft override shrinks the speculative window to fit).
        keep.clear();
        for (uint32_t sid : dec_slots) {
            const uint64_t pos = engine_.slot_pos(sid);
            uint64_t room = 0;
            const uint32_t lim = span_limit(sid);
            if (lim > pos) room = lim - pos;
            if (room == 0u) {
                if (!ensure_span(sid, pos + 1u)) {
                    park_slot(sid, 1u);
                    continue;
                }
                const uint32_t lim2 = span_limit(sid);
                room = lim2 > pos ? lim2 - pos : 0u;
                if (room == 0u) { park_slot(sid, 1u); continue; }
            }
            uint64_t want = std::min<uint64_t>(win_max, max_ctx - pos);
            want = std::min(want, room);
            want_tokens[sid] = want;
            if (use_spec && want < win_max) d_override[sid] = int32_t(want - 1u);
            keep.push_back(sid);
        }
        dec_slots.swap(keep);
        if (dec_slots.empty()) return false;

        auto want_n = [&](uint32_t sid) -> uint64_t {
            if (d_override[sid] >= 0) return uint64_t(d_override[sid]) + 1u;
            return want_tokens[sid];
        };
        auto total_cost = [&]() {
            uint64_t t = 0;
            for (uint32_t sid : dec_slots) t += engine_.kv_append_cost_tokens(sid, want_n(sid));
            return t;
        };
        uint64_t budget = engine_.free_kv_tokens();
        if (total_cost() > budget) budget = ensure_kv_free(total_cost(), -1);
        if (total_cost() > budget && use_spec) {
            // Cheapest lossless relief first: newest requests verify 1 token (d = 0).
            std::vector<uint32_t> newest_first = dec_slots;
            std::sort(newest_first.begin(), newest_first.end(), [&](uint32_t a, uint32_t b) {
                return slots_[a].admit_seq > slots_[b].admit_seq;
            });
            for (uint32_t sid : newest_first) {
                if (total_cost() <= budget) break;
                d_override[sid] = 0;
            }
        }
        // Still short: park the newest decoding request (waiting_expand) instead of
        // finishing it — a slot finishing frees pages, retry_expansions() unparks it,
        // and only the expand/request timeouts may finish it for real.
        while (!dec_slots.empty() && total_cost() > budget) {
            size_t vi = 0;
            for (size_t i = 1; i < dec_slots.size(); ++i) {
                if (slots_[dec_slots[i]].admit_seq > slots_[dec_slots[vi]].admit_seq) vi = i;
            }
            const uint32_t victim = dec_slots[vi];
            dec_slots.erase(dec_slots.begin() + ptrdiff_t(vi));
            const uint64_t shortfall = total_cost() > budget ? total_cost() - budget : 1u;
            park_slot(victim, uint32_t(std::min<uint64_t>(shortfall, 0xFFFFFFFFull)));
            budget = ensure_kv_free(total_cost(), -1);
        }
        if (dec_slots.empty()) return false;
    }

    const auto t0 = Clock::now();
    try {
        if (use_spec) {
            std::vector<SpecSlotReq> sbatch;
            sbatch.reserve(dec_slots.size());
            for (uint32_t sid : dec_slots) {
                auto& sl = slots_[sid];
                SpecSlotReq r{};
                r.slot = sid;
                r.token_id = sl.next_in_token;
                r.update_seen = true;
                r.sample = sl.req->sample;
                if (r.sample.temperature > 0.0f) {
                    r.sample.seed = mix_req_seed(r.sample.seed, ++sl.decode_step_idx);
                }
                r.draft_override = d_override[sid];
                sbatch.push_back(r);
            }
            const SpecStepOutput sout = engine_.speculative_step(sbatch);
            const double dt = ms_since(t0);

            for (size_t i = 0; i < dec_slots.size(); ++i) {
                const uint32_t sid = dec_slots[i];
                auto& sl = slots_[sid];
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    sl.decode_ms += dt;
                    // Record the committed input token in resident_tokens before emitted drafts
                    sl.resident_tokens.push_back(sl.next_in_token);
                }
                const auto& res = sout.results[i];
                // All emitted tokens except the last (which is pending next step) are in KV now
                bool done = false;
                std::string done_reason;
                for (size_t j = 0; j < res.emitted.size(); ++j) {
                    const int32_t tid = res.emitted[j];
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        if (j + 1u < res.emitted.size()) {
                            sl.resident_tokens.push_back(tid);
                        }
                        sl.gen_tokens.push_back(tid);
                    }
                    sl.next_in_token = tid;
                    generated_tokens_total_.fetch_add(1u, std::memory_order_relaxed);
                    if (!sl.req->ignore_eos && is_eos_token(tid)) {
                        done = true;
                        done_reason = "stop";
                        break;
                    }
                    const std::string piece = sl.decoder->feed(uint32_t(tid));
                    if (!piece.empty()) {
                        sl.tail_buf += piece;
                        if (sl.tail_buf.size() > 256u) {
                            sl.tail_buf.erase(0, sl.tail_buf.size() - 256u);
                        }
                        if (sl.req->on_piece) sl.req->on_piece(tid, piece);
                        for (const auto& sseq : sl.req->stop_sequences) {
                            if (!sseq.empty() && sl.tail_buf.find(sseq) != std::string::npos) {
                                done = true;
                                done_reason = "stop";
                                break;
                            }
                        }
                        if (done) break;
                    }
                    if (sl.gen_tokens.size() >= sl.req->max_tokens) {
                        done = true;
                        done_reason = "length";
                        break;
                    }
                }
                if (done) finish_slot(sid, done_reason);
            }
        } else {
            std::vector<SlotToken> batch;
            batch.reserve(dec_slots.size());
            for (uint32_t sid : dec_slots) {
                auto& sl = slots_[sid];
                SlotToken st{};
                st.slot = sid;
                st.token_id = sl.next_in_token;
                st.update_seen = true;
                st.sample = sl.req->sample;
                if (st.sample.temperature > 0.0f) {
                    st.sample.seed = mix_req_seed(st.sample.seed, ++sl.decode_step_idx);
                }
                batch.push_back(st);
            }
            const StepOutput out = engine_.decode_step(batch);
            const double dt = ms_since(t0);

            for (size_t i = 0; i < dec_slots.size(); ++i) {
                const uint32_t sid = dec_slots[i];
                auto& sl = slots_[sid];
                const int32_t tid = out.tokens[i];
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    sl.decode_ms += dt;
                    sl.resident_tokens.push_back(sl.next_in_token);
                    sl.gen_tokens.push_back(tid);
                }
                sl.next_in_token = tid;
                generated_tokens_total_.fetch_add(1u, std::memory_order_relaxed);

                if (!sl.req->ignore_eos && is_eos_token(tid)) {
                    finish_slot(sid, "stop");
                    continue;
                }
                const std::string piece = sl.decoder->feed(uint32_t(tid));
                if (!piece.empty()) {
                    sl.tail_buf += piece;
                    if (sl.tail_buf.size() > 256u) {
                        sl.tail_buf.erase(0, sl.tail_buf.size() - 256u);
                    }
                    if (sl.req->on_piece) sl.req->on_piece(tid, piece);
                    bool hit_stop = false;
                    for (const auto& sseq : sl.req->stop_sequences) {
                        if (!sseq.empty() && sl.tail_buf.find(sseq) != std::string::npos) {
                            hit_stop = true;
                            break;
                        }
                    }
                    if (hit_stop) {
                        finish_slot(sid, "stop");
                        continue;
                    }
                }
                if (sl.gen_tokens.size() >= sl.req->max_tokens) {
                    finish_slot(sid, "length");
                }
            }
        }
    } catch (const std::exception& e) {
        // Capacity failures are thrown by the engine BEFORE any state is mutated (appends are
        // rolled back atomically), so only the overflowing slot needs to go; every other slot
        // retries on the next step. Anything else leaves the batch state unknown: fail it.
        const std::string msg = e.what();
        const bool capacity = msg == "engine::decode_step: KV pool capacity exceeded" ||
                              msg == "engine::speculative_step: KV pool capacity exceeded" ||
                              msg == "engine::speculative_step: slot at max_ctx_tokens";
        if (capacity) {
            bool isolated = false;
            for (uint32_t sid : dec_slots) {
                if (slots_[sid].busy && engine_.slot_pos(sid) + 1u > max_ctx) {
                    kv_overflow_finishes_.fetch_add(1u, std::memory_order_relaxed);
                    finish_slot(sid, "length");
                    isolated = true;
                }
            }
            if (!isolated) {
                // Shared pool ran dry: park the newest request (waiting_expand)
                // instead of finishing it — the older slots retry next tick, the
                // parked one retries growth each tick, and only a timeout may
                // finish it. (The engine threw before mutating any slot.)
                int newest = -1;
                for (uint32_t sid : dec_slots) {
                    if (!slots_[sid].busy || slots_[sid].waiting_expand) continue;
                    if (newest < 0 || slots_[sid].admit_seq > slots_[size_t(newest)].admit_seq) {
                        newest = int(sid);
                    }
                }
                if (newest >= 0) {
                    const uint32_t lim = span_limit(uint32_t(newest));
                    const uint64_t pos = engine_.slot_pos(uint32_t(newest));
                    park_slot(uint32_t(newest), lim > pos ? 1u : uint32_t(pos + 1u - lim));
                    std::fprintf(stderr, "[scheduler] slot %d parked on decode capacity: %s\n",
                                 newest, msg.c_str());
                }
            }
        } else {
            for (uint32_t sid : dec_slots) {
                if (slots_[sid].busy) finish_slot(sid, "error", e.what());
            }
        }
    }
    return true; // a step ran (or was attempted and isolated above)
}

void Scheduler::finish_slot(uint32_t sid, const std::string& reason, const std::string& err) {
    auto& sl = slots_[sid];
    if (!sl.busy) return;
    if (sl.decoder && reason != "error" && reason != "cancelled") {
        const std::string tail = sl.decoder->finish();
        if (!tail.empty() && sl.req->on_piece) {
            sl.req->on_piece(-1, tail);
        }
    }
    // Turn-boundary snapshot at end of generation (so next agent turn reuses prompt + assistant
    // reply!). Skipped during shutdown: the process is exiting and the copy would delay it.
    // (Not for a slot stopped inside its multimodal plan or an image: that prefix is unusable.)
    if (pcache_ && reason != "error" && !stopping_ && !resetting_ && !sl.resident_tokens.empty() &&
        !sl.restoring && !sl.mm_plan && !cuts_image(sl, sl.resident_tokens.size()) &&
        sl.resident_tokens.size() == engine_.slot_pos(sid)) {
        try {
            pcache_->save(sid, sl.resident_tokens, SnapshotKind::Generation, sl.mm_keys);
        } catch (...) {}
    }

    InferSummary sum{};
    sum.prompt_tokens = sl.req ? sl.req->prompt_tokens.size() : 0u;
    sum.cached_tokens = sl.cached_tokens;
    sum.generated_tokens = sl.gen_tokens.size();
    sum.cache_tier = sl.cache_tier;
    sum.restore_ms = sl.restore_ms;
    sum.prefill_ms = sl.prefill_ms;
    sum.decode_ms = sl.decode_ms;
    sum.finish_reason = reason;
    sum.error = err;

    sl.decoder.reset();
    if (sl.restoring) {
        // the slot's KV is whatever the cancelled read left: forget it
        clear_slot_state(sid);
        try {
            engine_.reset_slot(sid);
        } catch (...) {
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            sl.resident_tokens.clear();
        }
        sl.mm_keys.clear();
    }
    sl.mm_plan.reset();
    sl.mm_enc.clear();
    sl.ckpt_target = 0;
    // Release the KV span back to the pool (the turn-boundary snapshot above already
    // captured whatever the PrefixCache keeps). Guarded on a live lease; clearing the
    // mirror here wakes admission implicitly — the worker loop admits queued heads on
    // its next pass with the freed segments visible.
    bool released_span = false;
    if (engine_.kv_span_ctx(sid) > 0u) {
        engine_.release_span(sid);
        released_span = true;
    }
    std::shared_ptr<InferRequest> req;
    std::shared_ptr<const SlotStateSnapshot> drop_ckpt;
    {
        std::lock_guard<std::mutex> lk(mu_);
        req = std::move(sl.req);
        if (released_span) {
            drop_ckpt = std::move(sl.state_ckpt);
            sl.resident_tokens.clear();
        }
        sl.span_ctx = 0;
        sl.waiting_expand = false;
        sl.busy = false;
        sl.prefilling = false;
    }
    drop_ckpt.reset();
    if (released_span) {
        sl.mm_keys.clear();
    }
    sl.expand_need = 0;
    sl.expand_since = {};
    sl.growth_reserve = 0;
    sl.claim_target_span = 0;
    sl.fork_pending = false;
    sl.deferred_claim_tokens = 0;
    sl.last_used_seq = ++use_seq_;
    requests_active_.fetch_sub(1u, std::memory_order_relaxed);
    publish_kv_page_stats();
    if (req && req->on_done) {
        req->on_done(sum);
    }
}

void Scheduler::worker_loop() {
    for (;;) {
        {
            bool stopping = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                stopping = stop_;
            }
            if (stopping) {
                cancel_all_for_shutdown();
                worker_done_->store(true, std::memory_order_release);
                return;
            }
        }
        process_pending_reset();
        enforce_timeouts();   // step boundary: expand/request timeouts may free spans
        retry_expansions();   // tick top: parked slots retry growth before any step
        admit_pending();

        bool any_busy = false;
        for (uint32_t s = 0; s < n_slots_; ++s) any_busy = any_busy || slots_[s].busy;

        if (!any_busy) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&]() { return stop_ || !queue_.empty() || reset_control_.pending(); });
            continue; // the loop head handles stop_
        }

        // Async SSD restores: finish the ones whose background read has landed (upload to
        // VRAM here, on the GPU thread); the others keep waiting without blocking anyone.
        int waiting_restore = -1;
        for (uint32_t s = 0; s < n_slots_; ++s) {
            auto& sl = slots_[s];
            if (!sl.busy || !sl.restoring) continue;
            if (sl.req->cancelled.load(std::memory_order_relaxed)) {
                finish_slot(s, "cancelled");
                continue;
            }
            if (!pcache_ || !sl.restore_ticket || pcache_->restore_ready(*sl.restore_ticket)) {
                try {
                    finish_restore_slot(s);
                } catch (const std::exception& e) {
                    finish_slot(s, "error", e.what());
                }
            } else if (waiting_restore < 0) {
                waiting_restore = int(s);
            }
        }

        // Chunked-prefill interleave: 1 prefill chunk (round-robin over every prefilling slot,
        // so a long prompt never monopolises prefill), then 1 batched decode step. A deferred
        // chunk (KV pool full) gives the next prefilling slot a turn.
        bool ran_prefill = false;
        for (uint32_t k = 0; k < n_slots_; ++k) {
            const uint32_t s = (prefill_rr_ + k) % n_slots_;
            if (!slots_[s].busy || !slots_[s].prefilling) continue;
            prefill_rr_ = (s + 1u) % n_slots_;
            if (step_one_prefill_chunk(s)) {
                ran_prefill = true;
                break;
            }
        }
        const bool had_decoders = n_decoding() > 0u;
        const bool ran_decode = step_decode_batch();
        publish_kv_page_stats();
        // Every busy slot parked at its span edge and nothing ran: sleep briefly
        // instead of spinning (bounded; stop/reset/submit wake us immediately).
        bool any_parked = false;
        for (uint32_t s = 0; s < n_slots_; ++s) {
            if (slots_[s].busy && slots_[s].waiting_expand) { any_parked = true; break; }
        }
        if (!ran_prefill && !ran_decode && any_parked && !reset_control_.pending()) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait_for(lk, std::chrono::milliseconds(5), [&]() {
                return stop_ || reset_control_.pending() || !queue_.empty();
            });
        } else if (!ran_prefill && !had_decoders && waiting_restore >= 0 && pcache_ && !reset_control_.pending()) {
            // Nothing else to run: sleep until the read lands (bounded, so new submissions
            // are still admitted promptly).
            auto& wl = slots_[size_t(waiting_restore)];
            if (wl.restoring && wl.restore_ticket) pcache_->wait_restore(*wl.restore_ticket, 5.0);
        }
    }
}

} // namespace ember
