// ember — Phase 6A tiered prefix-reuse cache (Host RAM LRU -> SSD/NVMe `.embkv` LRU),
// with the Concurrency Phase 2 background I/O thread and multimodal content keys.
#include "ember/prefix_cache.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <fcntl.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace ember {

// A pinned host buffer from the cache's pool. `refs` counts active users (the I/O job
// that owns it plus any temporary DMA pin held by a caller that released mu_);
// atomically incremented/decremented from any thread. Only the owner thread frees it,
// and only while refs == 0 and no other shared_ptr copy exists.
struct PrefixPinnedBuf {
    rt::HostBuffer         hb{};
    std::atomic<uint32_t> refs{0};
    void release() { refs.fetch_sub(1u, std::memory_order_acq_rel); }
};

// One background `.embkv` operation. All fields are guarded by PrefixCache::mu_ except
// the payload, which only the I/O thread touches while the job is in flight.
struct PrefixIoJob {
    ~PrefixIoJob() {
        if (image) image->release();
    }
    std::shared_ptr<PrefixPinnedBuf> image; // pinned `.embkv` image (write source / read target)
    uint64_t    image_bytes = 0;
    enum class Kind : uint8_t { Write, Read, Remove };
    Kind        kind = Kind::Write;
    std::string path;
    uint64_t    key = 0;
    uint64_t    reserve_bytes = 0;                // Write: pending bytes it holds
    std::shared_ptr<const SlotSnapshot> snap;     // Write payload (also serves pending hits)
    std::shared_ptr<SlotSnapshot>       out;      // Read result
    bool        cancelled = false;                // Write: entry evicted before it landed
    bool        done = false;
    bool        ok = false;
    uint64_t    bytes = 0;
    std::string err;
};

namespace {

using Clock = std::chrono::steady_clock;

inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return x;
}

bool tokens_equal_prefix(const std::vector<int32_t>& full, const std::vector<int32_t>& pref) {
    if (pref.size() > full.size()) return false;
    if (pref.empty()) return true;
    return std::memcmp(full.data(), pref.data(), pref.size() * sizeof(int32_t)) == 0;
}

bool strict_prefix_of(const std::vector<int32_t>& pref, const std::vector<int32_t>& full) {
    return pref.size() < full.size() && tokens_equal_prefix(full, pref);
}

uint64_t auto_pending_budget() {
    const long pages = ::sysconf(_SC_PHYS_PAGES);
    const long psz = ::sysconf(_SC_PAGESIZE);
    const uint64_t phys = (pages > 0 && psz > 0) ? uint64_t(pages) * uint64_t(psz) : 0ull;
    return std::max<uint64_t>(1ull << 30, phys / 8u);
}

inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// EMBER_PREFIX_IO_LOG=1: one stderr line per save / background job with its timings.
std::string tmp_path_for(const std::string& path) {
    static std::atomic<uint64_t> seq{0};
    return path + ".tmp." + std::to_string(::getpid()) + ".io" +
           std::to_string(seq.fetch_add(1u, std::memory_order_relaxed));
}

// Atomic file write of a serialized image (tmp + rename).
uint64_t write_image_file(const uint8_t* data, uint64_t n, const std::string& path) {
    const std::string tmp = tmp_path_for(path);
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) throw std::runtime_error("prefix_cache: cannot open " + tmp);
    const bool ok = std::fwrite(data, 1, size_t(n), f) == size_t(n);
    const bool closed = std::fclose(f) == 0;
    std::error_code ec;
    if (!ok || !closed) {
        fs::remove(tmp, ec);
        throw std::runtime_error("prefix_cache: short write to " + tmp);
    }
    fs::rename(tmp, path, ec);
    if (ec) {
        fs::remove(tmp, ec);
        throw std::runtime_error("prefix_cache: rename failed for " + path);
    }
    return n;
}

uint64_t read_image_file(const std::string& path, uint8_t* dst, uint64_t cap) {
    std::error_code ec;
    const uint64_t n = fs::file_size(path, ec);
    if (ec || n > cap) throw std::runtime_error("prefix_cache: unexpected size of " + path);
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("prefix_cache: cannot open " + path);
    const bool ok = std::fread(dst, 1, size_t(n), f) == size_t(n);
    std::fclose(f);
    if (!ok) throw std::runtime_error("prefix_cache: short read from " + path);
    return n;
}

// fdatasync (optional) + drop the file's pages from the page cache. Best effort.
void settle_file(const std::string& path, bool sync_data) {
#if defined(__linux__) || defined(__unix__)
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return;
    if (sync_data) (void)::fdatasync(fd);
    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
#else
    (void)path;
    (void)sync_data;
#endif
}

bool io_log_on() {
    static const bool on = []() {
        const char* e = std::getenv("EMBER_PREFIX_IO_LOG");
        return e && e[0] != '\0' && std::strcmp(e, "0") != 0;
    }();
    return on;
}

} // namespace

uint64_t prefix_mm_hash(const PrefixImageKeys& images, uint64_t pos) {
    uint64_t h = 0;
    for (const auto& im : images) {
        if (im.token_offset >= pos) break;
        h = mix64(h ^ mix64(im.hash + 0x9E3779B97F4A7C15ull) ^ (im.token_offset * 0xD6E8FEB86659FD93ull));
    }
    return h;
}

uint64_t PrefixCache::hash_tokens(const int32_t* toks, size_t n) {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ uint64_t(n);
    for (size_t i = 0; i < n; ++i) {
        h = mix64(h ^ (uint64_t(uint32_t(toks[i])) + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2)));
    }
    return h ? h : 1ull;
}

uint64_t PrefixCache::entry_key(const int32_t* toks, size_t n, uint64_t mm_hash) {
    const uint64_t h = hash_tokens(toks, n);
    if (mm_hash == 0u) return h; // text-only keys are unchanged (existing `.embkv` files)
    const uint64_t k = mix64(h ^ mix64(mm_hash ^ 0xA5A5A5A55A5A5A5Aull));
    return k ? k : 1ull;
}

PrefixCache::PrefixCache(Engine& engine, PrefixCacheConfig cfg)
    : engine_(engine), cfg_(std::move(cfg)) {
    if (cfg_.max_pending_io_bytes == 0u) cfg_.max_pending_io_bytes = auto_pending_budget();
    if (!cfg_.ssd_dir.empty()) {
        std::error_code ec;
        fs::create_directories(cfg_.ssd_dir, ec);
        scan_ssd_dir();
    }
    io_thr_ = std::thread([this]() { io_loop(); });
}

std::shared_ptr<PrefixPinnedBuf> PrefixCache::acquire_pinned(uint64_t bytes) {
    // best fit among idle buffers (idle == refs 0); CAS 0 -> 1 to pin it.
    for (;;) {
        std::shared_ptr<PrefixPinnedBuf> best;
        for (auto& b : pinned_) {
            if (b->refs.load(std::memory_order_acquire) != 0u || b->hb.bytes < bytes) continue;
            if (!best || b->hb.bytes < best->hb.bytes) best = b;
        }
        if (!best) break;
        uint32_t zero = 0;
        if (best->refs.compare_exchange_strong(zero, 1u, std::memory_order_acq_rel)) return best;
    }
    // Allocate with headroom (prompts grow turn by turn) in 16 MiB steps. Idle buffers are
    // kept for reuse (a fresh pinned allocation costs far more than the DMA it enables) but
    // trimmed, smallest first, once the pool would exceed its cap: min(pending-I/O budget,
    // max(1 GiB, RAM / 32)), so pinned memory stays small next to hybrid cold experts.
    const uint64_t want = ((bytes + bytes / 8u) + (16ull << 20) - 1u) / (16ull << 20) * (16ull << 20);
    const uint64_t cap = std::min<uint64_t>(cfg_.max_pending_io_bytes,
                                            std::max<uint64_t>(1ull << 30, auto_pending_budget() / 4u));
    std::sort(pinned_.begin(), pinned_.end(),
              [](const auto& a, const auto& b) { return a->hb.bytes < b->hb.bytes; });
    for (size_t i = 0; i < pinned_.size() && pinned_bytes_.load(std::memory_order_relaxed) + want > cap;) {
        if (pinned_[i]->refs.load(std::memory_order_acquire) == 0u && pinned_[i].use_count() == 1) {
            pinned_bytes_ -= pinned_[i]->hb.bytes;
            engine_.device().free_host(pinned_[i]->hb);
            pinned_.erase(pinned_.begin() + ptrdiff_t(i));
        } else {
            ++i;
        }
    }
    auto nb = std::make_shared<PrefixPinnedBuf>();
    nb->hb = engine_.device().alloc_host(want, "prefix_cache.image");
    nb->refs.store(1u, std::memory_order_release);
    pinned_bytes_ += want;
    pinned_.push_back(nb);
    return nb;
}

PrefixCache::~PrefixCache() {
    try {
        flush_io();
    } catch (...) {
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        io_stop_ = true;
    }
    io_cv_.notify_all();
    if (io_thr_.joinable()) io_thr_.join();
    // (the owner destroys the scheduler, and with it any unfinished restore ticket, first)
    for (auto& b : pinned_) {
        try {
            engine_.device().free_host(b->hb);
        } catch (...) {
        }
    }
    pinned_.clear();
}

std::string PrefixCache::ssd_path_for(uint64_t key, uint64_t pos) const {
    std::ostringstream o;
    o << cfg_.ssd_dir << "/pfx_" << std::hex << std::setw(16) << std::setfill('0') << key
      << "_" << std::dec << pos << ".embkv";
    return o.str();
}

// ---------------------------------------------------------------------------
// Background I/O
// ---------------------------------------------------------------------------

void PrefixCache::io_loop() {
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        io_cv_.wait(lk, [&]() { return io_stop_ || !io_q_.empty(); });
        if (io_q_.empty()) {
            if (io_stop_) return;
            continue;
        }
        // Reads (cache-hit restores) take priority over background Write jobs
        // (which include fdatasync) and Remove jobs, so TTFT never queues behind
        // a disk-flush backlog. Reads stay FIFO among themselves.
        auto read_it = io_q_.begin();
        while (read_it != io_q_.end() && (*read_it)->kind != PrefixIoJob::Kind::Read) {
            ++read_it;
        }
        std::shared_ptr<PrefixIoJob> job;
        if (read_it != io_q_.end()) {
            job = std::move(*read_it);
            io_q_.erase(read_it);
        } else {
            job = std::move(io_q_.front());
            io_q_.pop_front();
        }
        io_busy_ = true;
        const bool skip = job->kind == PrefixIoJob::Kind::Write && job->cancelled;
        lk.unlock();
        const auto t_job = Clock::now();

        try {
            switch (job->kind) {
            case PrefixIoJob::Kind::Write:
                if (!skip) {
                    if (cfg_.debug_io_delay_ms > 0u) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(cfg_.debug_io_delay_ms));
                    }
                    job->bytes = job->image
                        ? write_image_file(static_cast<const uint8_t*>(job->image->hb.host),
                                           job->image_bytes, job->path)
                        : Engine::write_slot_snapshot_file(*job->snap, job->path);
                    job->ok = true;
                }
                break;
            case PrefixIoJob::Kind::Read:
                if (job->image) {
                    job->bytes = read_image_file(job->path, static_cast<uint8_t*>(job->image->hb.host),
                                                 job->image->hb.bytes);
                    job->image_bytes = job->bytes;
                } else {
                    job->bytes = Engine::read_slot_snapshot_file(job->path, *job->out);
                }
                job->ok = true;
                break;
            case PrefixIoJob::Kind::Remove: {
                std::error_code ec;
                fs::remove(job->path, ec);
                job->ok = true;
                break;
            }
            }
        } catch (const std::exception& e) {
            job->ok = false;
            job->err = e.what();
        } catch (...) {
            job->ok = false;
            job->err = "unknown I/O error";
        }
        if (cfg_.drop_page_cache && job->ok && !skip && job->kind != PrefixIoJob::Kind::Remove) {
            settle_file(job->path, /*sync_data=*/job->kind == PrefixIoJob::Kind::Write);
        }

        if (io_log_on()) {
            static const char* kKind[] = {"write", "read", "remove"};
            std::fprintf(stderr, "[prefix-io] %s %.1f MiB in %.1f ms%s%s\n",
                         kKind[int(job->kind)], double(job->bytes) / double(1u << 20),
                         ms_since(t_job), skip ? " (cancelled)" : "",
                         job->ok || skip ? "" : (" FAILED: " + job->err).c_str());
        }
        lk.lock();
        io_complete(*job);
        job->done = true;
        io_busy_ = false;
        io_pending_n_.fetch_sub(1u, std::memory_order_relaxed);
        done_cv_.notify_all();
    }
}

void PrefixCache::io_complete(PrefixIoJob& job) {
    struct CountSync { PrefixCache* p; ~CountSync() { p->sync_counts(); } } count_sync{this};
    switch (job.kind) {
    case PrefixIoJob::Kind::Write: {
        pending_write_bytes_.fetch_sub(job.reserve_bytes, std::memory_order_relaxed);
        if (job.ok) io_writes_.fetch_add(1u, std::memory_order_relaxed);
        auto it = ssd_map_.find(job.key);
        const bool mine = it != ssd_map_.end() && it->second->pending_write.get() == &job;
        if (mine) {
            SsdEntry& e = *it->second;
            if (job.ok) {
                // the index charged the estimate; settle on the real size
                ssd_used_ = ssd_used_ - std::min<uint64_t>(ssd_used_, e.bytes) + job.bytes;
                e.bytes = job.bytes;
                e.pending_write.reset();
            } else {
                // the write failed: the entry has no file, drop it (best effort cache)
                ssd_used_ = (ssd_used_ >= e.bytes) ? (ssd_used_ - e.bytes) : 0ull;
                ssd_lru_.erase(it->second);
                ssd_map_.erase(it);
            }
        }
        job.snap.reset(); // free the host copy now that it is on disk
        if (job.image) {   // drop the job's pin; the image is reusable at refs==0
            job.image->release();
            job.image.reset();
        }
        break;
    }
    case PrefixIoJob::Kind::Read:
        if (job.ok) io_reads_.fetch_add(1u, std::memory_order_relaxed);
        break;
    case PrefixIoJob::Kind::Remove:
        break;
    }
}

void PrefixCache::log_save_drop(const char* why, uint64_t bytes) {
    const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               Clock::now().time_since_epoch())
                               .count();
    int64_t last = last_drop_log_ms_.load(std::memory_order_relaxed);
    while (now_ms - last >= 10000) {
        if (last_drop_log_ms_.compare_exchange_weak(last, now_ms, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[prefix-cache] dropped snapshot save (%s, %.1f MiB)\n", why,
                         double(bytes) / double(1u << 20));
            return;
        }
    }
}

bool PrefixCache::wait_pending_room(std::unique_lock<std::mutex>& lk, uint64_t bytes) {
    // Back-pressure: bound host memory held by snapshots that have not reached the disk.
    // Bounded (cfg_.pending_room_timeout_ms): a sick cache dir must never stall the GPU
    // worker indefinitely — on timeout the caller drops the snapshot.
    auto fits = [&]() {
        const uint64_t p = pending_write_bytes_.load(std::memory_order_relaxed);
        return p == 0u || p + bytes <= cfg_.max_pending_io_bytes;
    };
    if (fits()) return true;
    io_waits_.fetch_add(1u, std::memory_order_relaxed);
    bool ok = true;
    if (cfg_.pending_room_timeout_ms == 0u) {
        done_cv_.wait(lk, fits);
    } else {
        ok = done_cv_.wait_for(lk, std::chrono::milliseconds(cfg_.pending_room_timeout_ms), fits);
    }
    if (!ok) {
        dropped_timeout_.fetch_add(1u, std::memory_order_relaxed);
        log_save_drop("pending-room timeout", bytes);
    }
    return ok;
}

std::shared_ptr<PrefixIoJob> PrefixCache::queue_write(std::unique_lock<std::mutex>& lk,
                                                      std::shared_ptr<const SlotSnapshot> snap,
                                                      const std::string& path, uint64_t key) {
    const uint64_t bytes = Engine::snapshot_file_bytes(*snap);
    if (!wait_pending_room(lk, bytes)) return nullptr; // timed out: caller drops the snapshot
    auto job = std::make_shared<PrefixIoJob>();
    job->kind = PrefixIoJob::Kind::Write;
    job->path = path;
    job->key = key;
    job->reserve_bytes = bytes;
    job->snap = std::move(snap);
    pending_write_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    io_pending_n_.fetch_add(1u, std::memory_order_relaxed);
    io_q_.push_back(job);
    io_cv_.notify_one();
    return job;
}

void PrefixCache::queue_remove(const std::string& path) {
    if (!cfg_.async_io) {
        std::error_code ec;
        fs::remove(path, ec);
        return;
    }
    auto job = std::make_shared<PrefixIoJob>();
    job->kind = PrefixIoJob::Kind::Remove;
    job->path = path;
    io_pending_n_.fetch_add(1u, std::memory_order_relaxed);
    io_q_.push_back(std::move(job));
    io_cv_.notify_one();
}

void PrefixCache::flush_io() {
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&]() { return io_q_.empty() && !io_busy_; });
}

// ---------------------------------------------------------------------------
// Index maintenance (caller holds mu_)
// ---------------------------------------------------------------------------

void PrefixCache::scan_ssd_dir() {
    struct CountSync { PrefixCache* p; ~CountSync() { p->sync_counts(); } } count_sync{this};
    if (cfg_.ssd_dir.empty()) return;
    std::error_code ec;
    if (!fs::exists(cfg_.ssd_dir, ec)) return;

    struct Found {
        fs::file_time_type mtime;
        SsdEntry           entry;
    };
    std::vector<Found> found;
    const uint64_t fp = engine_.model_fingerprint();
    const KvType kvt = engine_.config().kv_type;
    const bool want_mtp = engine_.has_mtp();

    for (const auto& de : fs::directory_iterator(cfg_.ssd_dir, ec)) {
        if (!de.is_regular_file(ec)) continue;
        const auto p = de.path();
        if (p.extension() != ".embkv") continue;
        SlotSnapshotMeta meta{};
        if (!Engine::read_slot_snapshot_meta(p.string(), meta)) continue;
        if (meta.model_fingerprint != fp || meta.kv_type != kvt || meta.has_mtp != want_mtp) {
            continue;
        }
        if (meta.tokens.empty()) continue;
        SsdEntry e{};
        e.key = entry_key(meta.tokens.data(), meta.tokens.size(), meta.mm_hash);
        e.bytes = meta.file_bytes;
        e.pos = meta.pos;
        e.mm_hash = meta.mm_hash;
        e.path = p.string();
        e.tokens = std::move(meta.tokens);
        found.push_back({de.last_write_time(ec), std::move(e)});
    }
    // Newest first -> front of ssd_lru_ (MRU)
    std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) {
        return a.mtime > b.mtime;
    });
    for (auto& f : found) {
        if (ssd_map_.count(f.entry.key)) continue;
        if (cfg_.ssd_budget_bytes > 0u && ssd_used_ + f.entry.bytes > cfg_.ssd_budget_bytes) {
            std::error_code rm_ec;
            fs::remove(f.entry.path, rm_ec);
            ++evictions_ssd_;
            continue;
        }
        ssd_used_ += f.entry.bytes;
        ssd_lru_.push_back(std::move(f.entry));
        auto it = std::prev(ssd_lru_.end());
        ssd_map_[it->key] = it;
    }
}

std::list<PrefixCache::SsdEntry>::iterator PrefixCache::erase_ssd(std::list<SsdEntry>::iterator it) {
    if (it->pending_write) it->pending_write->cancelled = true; // skip or undo the write
    queue_remove(it->path); // FIFO after any write of the same path
    ssd_used_ = (ssd_used_ >= it->bytes) ? (ssd_used_ - it->bytes) : 0ull;
    ssd_map_.erase(it->key);
    return ssd_lru_.erase(it);
}

void PrefixCache::evict_ssd_to_budget(uint64_t incoming_bytes) {
    if (cfg_.ssd_budget_bytes == 0u) return;
    while (!ssd_lru_.empty() && ssd_used_ + incoming_bytes > cfg_.ssd_budget_bytes) {
        // superseded entries first (LRU among them), then plain LRU
        auto it = ssd_lru_.end();
        for (auto r = ssd_lru_.rbegin(); r != ssd_lru_.rend(); ++r) {
            if (r->superseded || r->stale) {
                it = std::prev(r.base());
                break;
            }
        }
        const bool sup = it != ssd_lru_.end();
        if (!sup) it = std::prev(ssd_lru_.end());
        erase_ssd(it);
        if (sup) ++superseded_ssd_;
        else ++evictions_ssd_;
    }
}

void PrefixCache::delete_superseded_ssd() {
    for (auto it = ssd_lru_.begin(); it != ssd_lru_.end();) {
        if (!it->superseded) {
            ++it;
            continue;
        }
        it = erase_ssd(it);
        ++superseded_ssd_;
    }
}

void PrefixCache::insert_ssd(uint64_t key, uint64_t written, uint64_t pos, uint64_t mm_hash,
                             const std::string& path, std::vector<int32_t> tokens,
                             SnapshotKind kind, uint64_t parent_key, bool strips_replies,
                             std::shared_ptr<PrefixIoJob> pending_write) {
    SsdEntry se{};
    se.key = key;
    se.bytes = written;
    se.pos = pos;
    se.mm_hash = mm_hash;
    se.path = path;
    se.tokens = std::move(tokens);
    se.kind = kind;
    se.parent_key = parent_key;
    se.strips_replies = strips_replies;
    se.pending_write = std::move(pending_write);
    ssd_lru_.push_front(std::move(se));
    ssd_map_[key] = ssd_lru_.begin();
    ssd_used_ += written;
}

bool PrefixCache::supersedable(SnapshotKind kind, uint64_t pos) const {
    return kind != SnapshotKind::Checkpoint && pos > uint64_t(cfg_.shared_prefix_tokens);
}

PrefixCache::Lineage PrefixCache::supersede_ancestors(const std::vector<int32_t>& tokens,
                                                      SnapshotKind kind,
                                                      const PrefixImageKeys& images) {
    Lineage lin;
    // An entry is an ancestor of T when its tokens are a strict prefix of T's AND it holds
    // the same images (a text-only entry is never the ancestor of a multimodal T and v.v.).
    auto ancestor = [&](const std::vector<int32_t>& toks, uint64_t pos, uint64_t mm) {
        return strict_prefix_of(toks, tokens) && mm == prefix_mm_hash(images, pos);
    };
    // 1. The ancestors of T (a chain): parent A1 = longest, A2 = second longest.
    uint64_t a2_key = 0, a2_pos = 0;
    auto consider = [&](uint64_t key, uint64_t pos, bool in_ram, uint64_t bytes, bool strips) {
        if (pos > lin.parent_pos) {
            a2_key = lin.parent_key;
            a2_pos = lin.parent_pos;
            lin.parent_key = key;
            lin.parent_pos = pos;
            lin.parent_in_ram = in_ram;
            lin.parent_bytes = bytes;
            lin.strips_replies = strips;
        } else if (pos > a2_pos) {
            a2_key = key;
            a2_pos = pos;
        }
    };
    for (const auto& e : ram_lru_) {
        if (e.snap && ancestor(e.snap->tokens, e.snap->pos, e.snap->mm_hash)) {
            consider(e.key, e.snap->pos, true, e.bytes, e.strips_replies);
        }
    }
    for (const auto& e : ssd_lru_) {
        if (ancestor(e.tokens, e.pos, e.mm_hash)) {
            consider(e.key, e.pos, false, e.bytes, e.strips_replies);
        }
    }
    // 2. 0 = keep, 1 = stale (A2), 2 = superseded (A3+, and for a received prompt the
    //    Generation replies that branched from T's parent but are not a prefix of T).
    auto verdict = [&](uint64_t key, SnapshotKind k, uint64_t pos, uint64_t parent_key,
                       const std::vector<int32_t>& toks, uint64_t mm) {
        if (key == lin.parent_key || !supersedable(k, pos)) return 0;
        if (ancestor(toks, pos, mm)) return key == a2_key ? 1 : 2;
        const bool dead_reply = kind == SnapshotKind::Prompt && k == SnapshotKind::Generation &&
                                lin.parent_key != 0u && parent_key == lin.parent_key;
        if (dead_reply) lin.strips_replies = true;
        return dead_reply ? 2 : 0;
    };
    for (auto it = ram_lru_.begin(); it != ram_lru_.end();) {
        const int v = verdict(it->key, it->kind, it->snap->pos, it->parent_key, it->snap->tokens,
                              it->snap->mm_hash);
        if (v == 2) {
            ram_used_ = (ram_used_ >= it->bytes) ? (ram_used_ - it->bytes) : 0ull;
            ram_map_.erase(it->key);
            it = ram_lru_.erase(it); // dropped, never spilled
            ++superseded_ram_;
            continue;
        }
        if (v == 1) it->stale = true;
        ++it;
    }
    for (auto& e : ssd_lru_) {
        const int v = verdict(e.key, e.kind, e.pos, e.parent_key, e.tokens, e.mm_hash);
        if (v == 1) e.stale = true;
        if (v == 2) e.superseded = true;
    }
    return lin;
}

bool PrefixCache::evict_ram_to_budget(std::unique_lock<std::mutex>& lk, uint64_t incoming_bytes,
                                      uint64_t protect_key, uint64_t drop_key) {
    while (ram_used_ + incoming_bytes > cfg_.ram_budget_bytes) {
        // stale entries, then `drop_key`, then ordinary LRU, then Checkpoints;
        // never `protect_key`
        auto it = ram_lru_.end();
        bool drop = false;
        for (int pass = 0; pass < 4 && it == ram_lru_.end(); ++pass) {
            for (auto r = ram_lru_.rbegin(); r != ram_lru_.rend(); ++r) {
                if (r->key == protect_key && protect_key != 0u) continue;
                if (pass == 0 && !r->stale) continue;
                if (pass == 1 && (drop_key == 0u || r->key != drop_key ||
                                  r->kind == SnapshotKind::Checkpoint)) {
                    continue;
                }
                if (pass == 2 && r->kind == SnapshotKind::Checkpoint) continue;
                it = std::prev(r.base());
                drop = pass <= 1;
                break;
            }
        }
        if (it == ram_lru_.end()) return false;
        if (drop) {
            ram_used_ = (ram_used_ >= it->bytes) ? (ram_used_ - it->bytes) : 0ull;
            ram_map_.erase(it->key);
            ram_lru_.erase(it); // never spilled
            ++stale_evictions_;
            continue;
        }
        // Extract all fields and remove the victim from RAM structures BEFORE any
        // call that may release `lk` (such as queue_write's back-pressure wait), so
        // no half-moved node or stale iterator is ever visible in ram_lru_/ram_map_.
        const uint64_t v_key = it->key;
        const uint64_t v_bytes = it->bytes;
        const SnapshotKind v_kind = it->kind;
        const uint64_t v_parent_key = it->parent_key;
        const bool v_strips_replies = it->strips_replies;
        auto v_snap = std::move(it->snap);

        ram_used_ = (ram_used_ >= v_bytes) ? (ram_used_ - v_bytes) : 0ull;
        ram_map_.erase(v_key);
        ram_lru_.erase(it);
        ++evictions_ram_;

        // Spill victim to SSD if SSD cache is configured and entry is not already on SSD
        if (v_snap && !cfg_.ssd_dir.empty() && !ssd_map_.count(v_key) &&
            (cfg_.ssd_budget_bytes == 0u || v_bytes <= cfg_.ssd_budget_bytes)) {
            const std::string spath = ssd_path_for(v_key, v_snap->pos);
            try {
                evict_ssd_to_budget(v_bytes);
                std::vector<int32_t> toks = v_snap->tokens;
                const uint64_t mm = v_snap->mm_hash;
                const uint64_t spos = v_snap->pos;
                bool spilled = false;
                if (cfg_.async_io) {
                    // The snapshot moves to the write job (and keeps serving hits until the
                    // file lands); the GPU thread does no disk I/O.
                    auto sp = std::move(v_snap);
                    const uint64_t est = Engine::snapshot_file_bytes(*sp);
                    auto job = queue_write(lk, sp, spath, v_key);
                    if (job) { // nullptr = pending-room timeout: spill dropped
                        if (!ssd_map_.count(v_key)) {
                            insert_ssd(v_key, est, spos, mm, spath, std::move(toks), v_kind,
                                       v_parent_key, v_strips_replies, std::move(job));
                            spilled = true;
                        } else {
                            job->cancelled = true;
                        }
                    }
                } else {
                    // Synchronous mode: release mu_ across the block/DMA write.
                    lk.unlock();
                    uint64_t written = 0;
                    try {
                        written = Engine::write_slot_snapshot_file(*v_snap, spath);
                    } catch (...) {
                        lk.lock();
                        throw;
                    }
                    lk.lock();
                    insert_ssd(v_key, written, spos, mm, spath, std::move(toks), v_kind,
                               v_parent_key, v_strips_replies);
                    spilled = true;
                }
                if (spilled) ++spills_to_ssd_;
            } catch (...) {
                if (!lk.owns_lock()) lk.lock();
                // Best-effort spill; drop if disk write fails
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Lookup / restore
// ---------------------------------------------------------------------------

uint64_t PrefixCache::best_match_len(const std::vector<int32_t>& tokens,
                                     bool require_strict_prefix,
                                     const PrefixImageKeys& images) const {
    const size_t max_len = require_strict_prefix
        ? (tokens.size() > 1u ? tokens.size() - 1u : 0u)
        : tokens.size();
    if (max_len == 0u) return 0u;

    std::lock_guard<std::mutex> lk(mu_);
    uint64_t best = 0;
    for (const auto& e : ram_lru_) {
        if (e.snap && e.snap->pos <= max_len && e.snap->pos > best &&
            e.snap->mm_hash == prefix_mm_hash(images, e.snap->pos) &&
            tokens_equal_prefix(tokens, e.snap->tokens)) {
            best = e.snap->pos;
        }
    }
    for (const auto& e : ssd_lru_) {
        if (e.pos <= max_len && e.pos > best && e.mm_hash == prefix_mm_hash(images, e.pos) &&
            tokens_equal_prefix(tokens, e.tokens)) {
            best = e.pos;
        }
    }
    return best;
}

std::shared_ptr<PrefixRestoreTicket> PrefixCache::begin_restore(uint32_t slot,
                                                                const std::vector<int32_t>& tokens,
                                                                bool require_strict_prefix,
                                                                const PrefixImageKeys& images) {
    struct BeginLog {
        Clock::time_point t0 = Clock::now();
        ~BeginLog() {
            if (io_log_on()) {
                std::fprintf(stderr, "[prefix-io] begin_restore caller %.1f ms\n", ms_since(t0));
            }
        }
    } begin_log;
    std::unique_lock<std::mutex> lk(mu_);
    struct CountSync { PrefixCache* p; ~CountSync() { p->sync_counts(); } } count_sync{this};
    const size_t max_len = require_strict_prefix
        ? (tokens.size() > 1u ? tokens.size() - 1u : 0u)
        : tokens.size();
    if (max_len == 0u) {
        ++misses_;
        return nullptr;
    }

    auto best_ram = ram_lru_.end();
    uint64_t best_ram_pos = 0;
    for (auto it = ram_lru_.begin(); it != ram_lru_.end(); ++it) {
        if (it->snap && it->snap->pos <= max_len && it->snap->pos > best_ram_pos &&
            it->snap->mm_hash == prefix_mm_hash(images, it->snap->pos) &&
            tokens_equal_prefix(tokens, it->snap->tokens)) {
            best_ram = it;
            best_ram_pos = it->snap->pos;
        }
    }
    auto best_ssd = ssd_lru_.end();
    uint64_t best_ssd_pos = 0;
    for (auto it = ssd_lru_.begin(); it != ssd_lru_.end(); ++it) {
        if (it->pos <= max_len && it->pos > best_ssd_pos &&
            it->mm_hash == prefix_mm_hash(images, it->pos) &&
            tokens_equal_prefix(tokens, it->tokens)) {
            best_ssd = it;
            best_ssd_pos = it->pos;
        }
    }
    if (best_ram_pos == 0u && best_ssd_pos == 0u) {
        ++misses_;
        return nullptr;
    }

    auto t = std::make_shared<PrefixRestoreTicket>();
    t->slot = slot;
    t->t0 = Clock::now();

    // Prefer RAM on tie; pick SSD if SSD has a strictly longer prefix.
    // Both hit paths pin their payload (shared_ptr snapshot / pinned-buffer
    // ref) under mu_, then release mu_ across the VRAM<->host DMA.
    if (best_ram_pos >= best_ssd_pos) {
        std::shared_ptr<const SlotSnapshot> snap = best_ram->snap;
        const uint64_t ram_key = best_ram->key;
        t->pos = snap ? snap->pos : 0u;
        t->bytes = best_ram->bytes;
        t->tier = PrefixHitTier::Ram;
        t->finished = true;
        lk.unlock();
        try {
            engine_.restore_slot_snapshot(slot, *snap);
        } catch (...) {
            lk.lock();
            throw;
        }
        lk.lock();
        if (auto it = ram_map_.find(ram_key); it != ram_map_.end()) {
            it->second->stale = false; // live again (e.g. a regenerate)
            ram_lru_.splice(ram_lru_.begin(), ram_lru_, it->second);
        }
        ++hits_ram_;
        total_reused_tokens_ += t->pos;
        return t;
    }

    best_ssd->stale = false;
    best_ssd->superseded = false;
    t->pos = best_ssd->pos;
    t->bytes = best_ssd->bytes;
    if (best_ssd->pending_write &&
        (best_ssd->pending_write->snap || best_ssd->pending_write->image)) {
        // An SSD-tier entry whose file has not landed yet: serve it from the in-flight write
        // buffer (host RAM) instead of waiting for the disk. Still an SSD-tier hit.
        const auto& pw = best_ssd->pending_write;
        std::shared_ptr<const SlotSnapshot> pw_snap = pw->snap;
        std::shared_ptr<PrefixPinnedBuf> pw_img = pw->image;
        const uint64_t pw_bytes = pw->image_bytes;
        if (pw_img) pw_img->refs.fetch_add(1u, std::memory_order_acq_rel); // DMA pin
        t->tier = PrefixHitTier::Ssd;
        t->finished = true;
        ssd_lru_.splice(ssd_lru_.begin(), ssd_lru_, best_ssd);
        lk.unlock();
        try {
            if (pw_img) {
                engine_.restore_slot_snapshot_image(slot, pw_img->hb.host, pw_bytes);
            } else {
                engine_.restore_slot_snapshot(slot, *pw_snap);
            }
        } catch (...) {
            if (pw_img) pw_img->release();
            lk.lock();
            throw;
        }
        if (pw_img) pw_img->release();
        lk.lock();
        ++hits_ssd_;
        total_reused_tokens_ += t->pos;
        return t;
    }
    t->tier = PrefixHitTier::Ssd;
    ssd_lru_.splice(ssd_lru_.begin(), ssd_lru_, best_ssd);
    auto job = std::make_shared<PrefixIoJob>();
    job->kind = PrefixIoJob::Kind::Read;
    job->path = best_ssd->path;
    job->key = best_ssd->key;
    t->job = job;
    if (cfg_.async_io) {
        job->image = acquire_pinned(best_ssd->bytes); // the file lands straight in pinned memory
        io_pending_n_.fetch_add(1u, std::memory_order_relaxed);
        // Queue ahead of pending Write/Remove jobs; reads stay FIFO among themselves.
        auto pos = io_q_.begin();
        while (pos != io_q_.end() && (*pos)->kind == PrefixIoJob::Kind::Read) ++pos;
        io_q_.insert(pos, job);
        io_cv_.notify_one();
    } else {
        // synchronous mode: stream the file straight into the slot on this thread
        // (mu_ released across the read/DMA).
        lk.unlock();
        try {
            t->pos = engine_.restore_slot_snapshot_file(slot, job->path);
            job->ok = true;
            io_reads_.fetch_add(1u, std::memory_order_relaxed);
        } catch (const std::exception& e) {
            job->ok = false;
            job->err = e.what();
        }
        lk.lock();
        job->done = true;
        t->finished = job->ok;
        if (job->ok) {
            ++hits_ssd_;
            total_reused_tokens_ += t->pos;
        } else {
            erase_ssd(ssd_map_.at(job->key));
            ++misses_;
            return nullptr;
        }
    }
    return t;
}

bool PrefixCache::restore_ready(const PrefixRestoreTicket& t) const {
    if (t.finished || !t.job) return true;
    std::lock_guard<std::mutex> lk(mu_);
    return t.job->done;
}

bool PrefixCache::wait_restore(const PrefixRestoreTicket& t, double timeout_ms) const {
    if (t.finished || !t.job) return true;
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait_for(lk, std::chrono::microseconds(int64_t(timeout_ms * 1000.0)),
                      [&]() { return t.job->done; });
    return t.job->done;
}

uint64_t PrefixCache::finish_restore(PrefixRestoreTicket& t, PrefixRestoreStats* stats) {
    if (stats) *stats = PrefixRestoreStats{};
    struct FinishLog {
        Clock::time_point t0 = Clock::now();
        const PrefixRestoreTicket* tk;
        bool was_finished;
        ~FinishLog() {
            if (io_log_on() && !was_finished) {
                std::fprintf(stderr, "[prefix-io] finish_restore caller %.1f ms pos=%llu\n",
                             ms_since(t0), static_cast<unsigned long long>(tk->pos));
            }
        }
    } finish_log{Clock::now(), &t, t.finished};
    if (!t.finished) {
        if (!t.job) return 0u;
        {
            std::unique_lock<std::mutex> lk(mu_);
            done_cv_.wait(lk, [&]() { return t.job->done; });
        }
        bool ok = t.job->ok && (t.job->image || (t.job->out && t.job->out->pos == t.pos));
        if (ok) {
            try {
                if (t.job->image) {
                    // DMA straight from the pinned image the I/O thread filled
                    ok = engine_.restore_slot_snapshot_image(t.slot, t.job->image->hb.host,
                                                             t.job->image_bytes) == t.pos;
                } else {
                    engine_.restore_slot_snapshot(t.slot, *t.job->out);
                }
            } catch (...) {
                ok = false;
            }
        }
        std::lock_guard<std::mutex> lk(mu_);
        struct CountSync { PrefixCache* p; ~CountSync() { p->sync_counts(); } } count_sync{this};
        t.job->out.reset();
        if (t.job->image) {
            t.job->image->release();
            t.job->image.reset();
        }
        if (!ok) {
            // unreadable / mismatched file: forget it so it is not chosen again
            auto it = ssd_map_.find(t.job->key);
            if (it != ssd_map_.end() && !it->second->pending_write) erase_ssd(it->second);
            ++misses_;
            try {
                engine_.reset_slot(t.slot);
            } catch (...) {
            }
            t.finished = true;
            t.pos = 0;
            return 0u;
        }
        ++hits_ssd_;
        total_reused_tokens_ += t.pos;
        t.finished = true;
    }
    if (stats) {
        stats->tier = t.tier;
        stats->reused_tokens = t.pos;
        stats->restored_bytes = t.bytes;
        stats->restore_ms = ms_since(t.t0);
    }
    return t.pos;
}

uint64_t PrefixCache::restore_best(uint32_t slot, const std::vector<int32_t>& tokens,
                                   bool require_strict_prefix, PrefixRestoreStats* stats,
                                   const PrefixImageKeys& images) {
    if (stats) *stats = PrefixRestoreStats{};
    auto t = begin_restore(slot, tokens, require_strict_prefix, images);
    if (!t) return 0u;
    return finish_restore(*t, stats);
}

// ---------------------------------------------------------------------------
// Save
// ---------------------------------------------------------------------------

bool PrefixCache::save(uint32_t slot, const std::vector<int32_t>& tokens, SnapshotKind kind,
                       const PrefixImageKeys& images) {
    const auto t_save = Clock::now();
    struct SaveLog {
        Clock::time_point t0;
        size_t n;
        int kind;
        ~SaveLog() {
            if (io_log_on()) {
                std::fprintf(stderr, "[prefix-io] save kind=%d tokens=%zu caller %.1f ms\n", kind, n,
                             ms_since(t0));
            }
        }
    } save_log{t_save, tokens.size(), int(kind)};
    std::unique_lock<std::mutex> lk(mu_);
    struct CountSync { PrefixCache* p; ~CountSync() { p->sync_counts(); } } count_sync{this};
    if (tokens.size() < cfg_.min_tokens) return false;
    if (engine_.slot_pos(slot) != tokens.size()) return false;

    const uint64_t mm = prefix_mm_hash(images, tokens.size());
    const uint64_t key = entry_key(tokens.data(), tokens.size(), mm);
    auto mark_existing = [&]() -> bool {
        if (auto it = ram_map_.find(key); it != ram_map_.end()) {
            if (it->second->snap && it->second->snap->tokens == tokens &&
                it->second->snap->mm_hash == mm) {
                if (kind == SnapshotKind::Checkpoint) it->second->kind = kind;
                it->second->stale = false;
                ram_lru_.splice(ram_lru_.begin(), ram_lru_, it->second);
                return true;
            }
        }
        if (auto it = ssd_map_.find(key); it != ssd_map_.end()) {
            if (it->second->tokens == tokens && it->second->mm_hash == mm) {
                if (kind == SnapshotKind::Checkpoint) it->second->kind = kind;
                it->second->superseded = false;
                it->second->stale = false;
                ssd_lru_.splice(ssd_lru_.begin(), ssd_lru_, it->second);
                return true;
            }
        }
        return false;
    };
    if (mark_existing()) return true;

    // Ancestor replacement first: superseded RAM entries are dropped (never spilled), so
    // the budget below is spent on live snapshots only.
    const Lineage lin = supersede_ancestors(tokens, kind, images);
    const bool gen = kind == SnapshotKind::Generation;

    // Zero-RAM-budget mode: the snapshot goes straight to SSD.
    if (cfg_.ram_budget_bytes == 0u) {
        if (cfg_.ssd_dir.empty()) return false;
        if (gen && lin.strips_replies) { // this lineage never extends its replies
            ++skipped_saves_;
            return false;
        }
        // T itself is persisted here, so its superseded ancestors are dead weight on disk
        delete_superseded_ssd();
        const std::string spath = ssd_path_for(key, tokens.size());
        if (!cfg_.async_io) {
            // pre-Phase-2: GPU -> pinned bounce -> SSD on this thread (blocks the caller).
            // Release mu_ across the capture/DMA; re-validate duplicates afterwards.
            lk.unlock();
            uint64_t written = 0;
            try {
                written = engine_.save_slot_snapshot_file(slot, tokens, spath, mm);
            } catch (...) {
                lk.lock();
                throw;
            }
            lk.lock();
            if (mark_existing()) {
                if (!ssd_map_.count(key)) {
                    std::error_code ec;
                    fs::remove(spath, ec);
                }
                return true;
            }
            if (cfg_.ssd_budget_bytes > 0u && written > cfg_.ssd_budget_bytes) {
                std::error_code ec;
                fs::remove(spath, ec);
                return false;
            }
            evict_ssd_to_budget(written);
            insert_ssd(key, written, tokens.size(), mm, spath, tokens, kind, lin.parent_key,
                       lin.strips_replies);
            return true;
        }
        // GPU -> pinned image by DMA on this thread (the exact file bytes); the file write
        // runs in the background.
        const uint64_t est = engine_.snapshot_image_bytes(slot);
        if (cfg_.ssd_budget_bytes > 0u && est > cfg_.ssd_budget_bytes) return false;
        evict_ssd_to_budget(est);
        if (!wait_pending_room(lk, est)) return false; // timed out pre-capture: drop, don't capture
        auto job = std::make_shared<PrefixIoJob>();
        job->kind = PrefixIoJob::Kind::Write;
        job->path = spath;
        job->key = key;
        job->reserve_bytes = est;
        job->image = acquire_pinned(est);
        // Reserve the pending-write budget before releasing mu_ for the DMA so a
        // concurrent save's wait_pending_room() sees this in-flight capture.
        pending_write_bytes_.fetch_add(est, std::memory_order_relaxed);
        lk.unlock();
        try {
            job->image_bytes = engine_.save_slot_snapshot_image(slot, tokens,
                                job->image->hb.host, job->image->hb.bytes, mm);
        } catch (...) {
            lk.lock();
            pending_write_bytes_.fetch_sub(est, std::memory_order_relaxed);
            throw; // job destructor releases the pinned-image ref
        }
        lk.lock();
        if (mark_existing()) {
            // Another save installed the same key while mu_ was released: drop ours.
            pending_write_bytes_.fetch_sub(est, std::memory_order_relaxed);
            return true; // job destructor releases the pinned-image ref
        }
        evict_ssd_to_budget(est); // re-balance in case concurrent inserts happened
        io_pending_n_.fetch_add(1u, std::memory_order_relaxed);
        io_q_.push_back(job);
        io_cv_.notify_one();
        insert_ssd(key, est, tokens.size(), mm, spath, tokens, kind, lin.parent_key,
                   lin.strips_replies, std::move(job));
        return true;
    }

    // A generation snapshot never evicts its own parent. Without SSD, skip the GPU -> host
    // copy when the two cannot both fit (the generation snapshot is at least as large).
    const uint64_t protect = (gen && lin.parent_in_ram) ? lin.parent_key : 0u;
    if (protect != 0u && cfg_.ssd_dir.empty() &&
        lin.parent_bytes + lin.parent_bytes > cfg_.ram_budget_bytes) {
        ++skipped_saves_;
        return false;
    }

    // Pre-capture admission: size the snapshot from metadata alone (no D2H) and skip the
    // capture entirely when it fits nowhere — over RAM budget with no (fitting) SSD dir,
    // or an SSD-bound generation on a lineage that re-renders replies.
    const uint64_t est_bytes = engine_.snapshot_image_bytes(slot);
    const PrefixCaptureDisposition disp = prefix_capture_disposition(
        est_bytes, cfg_.ram_budget_bytes, !cfg_.ssd_dir.empty(), cfg_.ssd_budget_bytes);
    if (disp == PrefixCaptureDisposition::Reject ||
        (disp == PrefixCaptureDisposition::Ssd && gen && lin.strips_replies)) {
        dropped_admission_.fetch_add(1u, std::memory_order_relaxed);
        ++skipped_saves_;
        log_save_drop("pre-capture admission: over RAM+SSD budget", est_bytes);
        return false;
    }
    if (disp == PrefixCaptureDisposition::Ssd && cfg_.async_io && !cfg_.ssd_dir.empty() &&
        !wait_pending_room(lk, est_bytes)) {
        return false; // timed out pre-capture: drop, don't capture
    }

    const uint64_t drop_first =
        (kind == SnapshotKind::Prompt && lin.parent_in_ram) ? lin.parent_key : 0u;
    // Evict old RAM entries BEFORE allocating the new snapshot to avoid a 2x RAM spike.
    if (est_bytes <= cfg_.ram_budget_bytes) {
        evict_ram_to_budget(lk, est_bytes, protect, drop_first);
    }

    // RAM-first path: snapshot into RAM, spill LRU entries to SSD if needed.
    // Release mu_ across the VRAM -> host DMA (the snapshot is a fresh local, so
    // no cache entry is exposed mid-capture); re-validate under mu_ afterwards.
    lk.unlock();
    SlotSnapshot snap;
    try {
        snap = engine_.save_slot_snapshot(slot, tokens);
    } catch (...) {
        lk.lock();
        throw;
    }
    lk.lock();
    if (mark_existing()) return true; // lost a same-key race while unlocked
    snap.mm_hash = mm;
    const uint64_t bytes = snap.total_bytes();
    auto straight_to_ssd = [&]() {
        if (cfg_.ssd_dir.empty() || (cfg_.ssd_budget_bytes != 0u && bytes > cfg_.ssd_budget_bytes)) {
            return false;
        }
        // a lineage that re-renders replies never extends its generation snapshots
        if (gen && lin.strips_replies) return false;
        const std::string spath = ssd_path_for(key, snap.pos);
        evict_ssd_to_budget(bytes);
        const uint64_t spos = snap.pos;
        if (cfg_.async_io) {
            auto sp = std::make_shared<const SlotSnapshot>(std::move(snap));
            const uint64_t est = Engine::snapshot_file_bytes(*sp);
            auto job = queue_write(lk, sp, spath, key);
            if (!job) return false; // pending-room timeout: drop (counted in wait_pending_room)
            insert_ssd(key, est, spos, mm, spath, sp->tokens, kind, lin.parent_key,
                       lin.strips_replies, std::move(job));
        } else {
            // Synchronous spill: release mu_ across the file/DMA write.
            lk.unlock();
            uint64_t written = 0;
            try {
                written = Engine::write_slot_snapshot_file(snap, spath);
            } catch (...) {
                lk.lock();
                throw;
            }
            lk.lock();
            if (mark_existing()) {
                if (!ssd_map_.count(key)) {
                    std::error_code ec;
                    fs::remove(spath, ec);
                }
                return true;
            }
            insert_ssd(key, written, spos, mm, spath, std::move(snap.tokens), kind,
                       lin.parent_key, lin.strips_replies);
        }
        ++spills_to_ssd_;
        return true;
    };
    if (bytes > cfg_.ram_budget_bytes) {
        return straight_to_ssd(); // too large for the RAM budget
    }
    const bool fits = evict_ram_to_budget(lk, bytes, protect, drop_first);
    if (!fits) {
        // only the protected parent is left: keep it, send this generation snapshot to SSD
        if (straight_to_ssd()) return true;
        ++skipped_saves_;
        return false;
    }

    RamEntry re{};
    re.key = key;
    re.bytes = bytes;
    re.snap = std::make_shared<const SlotSnapshot>(std::move(snap));
    re.kind = kind;
    re.parent_key = lin.parent_key;
    re.strips_replies = lin.strips_replies;
    ram_lru_.push_front(std::move(re));
    ram_map_[key] = ram_lru_.begin();
    ram_used_ += bytes;
    return true;
}

std::string PrefixCache::report() const {
    std::ostringstream o;
    const double mib = double(1ull << 20);
    o << std::fixed << std::setprecision(2);
    o << "prefix_cache: ram=" << ram_entries() << " (" << (double(ram_used_) / mib)
      << " / " << (double(cfg_.ram_budget_bytes) / mib) << " MiB)"
      << " ssd=" << ssd_entries() << " (" << (double(ssd_used_) / mib)
      << " / " << (double(cfg_.ssd_budget_bytes) / mib) << " MiB";
    if (!cfg_.ssd_dir.empty()) o << ", dir=" << cfg_.ssd_dir;
    o << ")\n"
      << "  stats: hits_ram=" << hits_ram_ << " hits_ssd=" << hits_ssd_
      << " misses=" << misses_ << " reused_tokens=" << total_reused_tokens_
      << " spills_to_ssd=" << spills_to_ssd_
      << " evict_ram=" << evictions_ram_ << " evict_ssd=" << evictions_ssd_
      << " superseded_ram=" << superseded_ram_ << " stale_evict=" << stale_evictions_
      << " superseded_ssd=" << superseded_ssd_
      << " skipped_saves=" << skipped_saves_ << "\n"
      << "  io: " << (cfg_.async_io ? "async" : "sync") << " writes=" << io_writes()
      << " reads=" << io_reads() << " pending=" << pending_io_jobs() << " ("
      << (double(pending_io_bytes()) / mib) << " MiB) backpressure_waits="
      << io_backpressure_waits() << " dropped_admission=" << capture_admission_drops()
      << " dropped_timeout=" << capture_timeout_drops() << " pinned_pool="
      << (double(pinned_pool_bytes()) / mib)
      << " MiB\n";
    return o.str();
}

} // namespace ember
