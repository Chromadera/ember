// ember — PLE / n-gram table row gather, CPU implementation (P1b-B / P3c-2).
#include "ember/ngram_table.h"
#include "ember/fitq.h"

#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/syscall.h>
#if defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
#define EMBER_HAVE_IO_URING 1
#endif
#endif

#ifndef O_DIRECT
#define O_DIRECT 0
#endif

namespace ember {

namespace {

uint64_t page_size() {
    static const uint64_t ps = uint64_t(::sysconf(_SC_PAGESIZE));
    return ps ? ps : 4096;
}

uint64_t read_mem_available_bytes() {
    FILE* fp = std::fopen("/proc/meminfo", "r");
    if (!fp) return 0ull;
    char line[256];
    uint64_t avail = 0ull;
    while (std::fgets(line, sizeof(line), fp)) {
        unsigned long long kb = 0;
        if (std::sscanf(line, "MemAvailable: %llu", &kb) == 1) {
            avail = uint64_t(kb) * 1024ull;
            break;
        }
    }
    std::fclose(fp);
    return avail;
}

constexpr uint32_t kParallelThresholdM = 64;
constexpr uint32_t kMaxGatherThreads = 8;

#ifdef MADV_PAGEOUT
constexpr int kReclaimAdvice = MADV_PAGEOUT;
#else
constexpr int kReclaimAdvice = MADV_DONTNEED;
#endif

// -- io_uring O_DIRECT page fetch -------------------------------------------
#if defined(EMBER_HAVE_IO_URING)
constexpr uint32_t kIoDirectMinM = 16;     // M < 16 uses bounded decode row cache + parallel io_uring
constexpr uint32_t kIoPage = 4096;         // O_DIRECT granularity on ext4/ntfs3
constexpr uint32_t kIoWave = 256;          // requests per submit
constexpr uint32_t kIoInFlight = 4;        // waves in flight (QD = wave * in-flight)
constexpr uint32_t kIoBufBytes = kIoPage * 2; // one row spans at most 2 pages
constexpr uint32_t kIoSlots = kIoInFlight * kIoWave;

std::string errno_str(int e) {
    char buf[128];
    buf[0] = '\0';
#if defined(__GLIBC__) && defined(_GNU_SOURCE)
    return std::string(::strerror_r(e, buf, sizeof(buf)));
#else
    if (::strerror_r(e, buf, sizeof(buf)) != 0) return "errno " + std::to_string(e);
    return std::string(buf);
#endif
}

std::string io_errno(const char* what, int e) {
    return std::string(what) + " failed: " + errno_str(e) + " (errno " + std::to_string(e) + ")";
}
#endif // EMBER_HAVE_IO_URING

#if defined(EMBER_HAVE_IO_URING)
// Minimal raw-syscall io_uring: liburing headers are not installed on this box
// (runtime .so only), so the ring is set up exactly as liburing's
// io_uring_queue_init does, minus the library.
struct IoRing {
    int fd = -1;
    void* sq_ring = nullptr;
    void* cq_ring = nullptr;
    size_t sq_ring_sz = 0;
    size_t cq_ring_sz = 0;
    size_t sqes_sz = 0;
    uint32_t* sq_head = nullptr;
    uint32_t* sq_tail = nullptr;
    uint32_t* sq_mask = nullptr;
    uint32_t* sq_entries = nullptr;
    uint32_t* sq_array = nullptr;
    struct io_uring_sqe* sqes = nullptr;
    uint32_t* cq_head = nullptr;
    uint32_t* cq_tail = nullptr;
    uint32_t* cq_mask = nullptr;
    struct io_uring_cqe* cqes = nullptr;
    int cq_overflow = 0; // kernel-reported CQ overflow (sticky, diagnostic only)

    bool setup(uint32_t entries) {
        struct io_uring_params p;
        std::memset(&p, 0, sizeof(p));
        fd = int(::syscall(__NR_io_uring_setup, entries, &p));
        if (fd < 0) return false;

        sq_ring_sz = p.sq_off.array + size_t(p.sq_entries) * sizeof(uint32_t);
        cq_ring_sz = p.cq_off.cqes + size_t(p.cq_entries) * sizeof(struct io_uring_cqe);
        const unsigned char* sqp = nullptr;
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cq_ring_sz > sq_ring_sz) sq_ring_sz = cq_ring_sz;
            cq_ring_sz = sq_ring_sz;
        }
        sq_ring = ::mmap(nullptr, sq_ring_sz, PROT_READ | PROT_WRITE,
                         MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
        if (sq_ring == MAP_FAILED) {
            sq_ring = nullptr;
            return false;
        }
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ring = sq_ring;
        } else {
            cq_ring = ::mmap(nullptr, cq_ring_sz, PROT_READ | PROT_WRITE,
                             MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
            if (cq_ring == MAP_FAILED) {
                cq_ring = nullptr;
                return false;
            }
        }
        sqes_sz = size_t(p.sq_entries) * sizeof(struct io_uring_sqe);
        sqes = static_cast<struct io_uring_sqe*>(
            ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd,
                   IORING_OFF_SQES));
        if (sqes == MAP_FAILED) {
            sqes = nullptr;
            return false;
        }
        sqp = static_cast<const unsigned char*>(sq_ring);
        sq_head = const_cast<uint32_t*>(reinterpret_cast<const uint32_t*>(sqp + p.sq_off.head));
        sq_tail = const_cast<uint32_t*>(reinterpret_cast<const uint32_t*>(sqp + p.sq_off.tail));
        sq_mask = const_cast<uint32_t*>(
            reinterpret_cast<const uint32_t*>(sqp + p.sq_off.ring_mask));
        sq_entries = const_cast<uint32_t*>(
            reinterpret_cast<const uint32_t*>(sqp + p.sq_off.ring_entries));
        sq_array = const_cast<uint32_t*>(
            reinterpret_cast<const uint32_t*>(sqp + p.sq_off.array));
        const unsigned char* cqp = static_cast<const unsigned char*>(cq_ring);
        cq_head = const_cast<uint32_t*>(reinterpret_cast<const uint32_t*>(cqp + p.cq_off.head));
        cq_tail = const_cast<uint32_t*>(reinterpret_cast<const uint32_t*>(cqp + p.cq_off.tail));
        cq_mask = const_cast<uint32_t*>(
            reinterpret_cast<const uint32_t*>(cqp + p.cq_off.ring_mask));
        cqes = const_cast<struct io_uring_cqe*>(
            reinterpret_cast<const struct io_uring_cqe*>(cqp + p.cq_off.cqes));
        return true;
    }

    // SQE `k` of the batch currently being filled (0-based); nullptr when the SQ
    // is full.
    struct io_uring_sqe* sqe_at(uint32_t k) {
        if (!sqes) return nullptr;
        const uint32_t idx = *sq_tail + k;
        if (idx - *sq_head >= *sq_entries) return nullptr;
        struct io_uring_sqe* s = &sqes[idx & *sq_mask];
        std::memset(s, 0, sizeof(*s));
        sq_array[idx & *sq_mask] = idx & *sq_mask;
        return s;
    }

    int enter(uint32_t to_submit, uint32_t min_complete) {
        int rc = 0;
        for (;;) {
            rc = int(::syscall(__NR_io_uring_enter, unsigned(fd), to_submit, min_complete,
                               min_complete ? unsigned(IORING_ENTER_GETEVENTS) : 0u, nullptr, 0));
            if (rc >= 0) return rc;
            if (errno != EINTR) return -errno;
        }
    }

    int submit(uint32_t n, uint32_t min_complete = 0) {
        if (n == 0) return 0;
        std::atomic_thread_fence(std::memory_order_release);
        *sq_tail += n;
        uint32_t left = n;
        while (left > 0) {
            const int rc = enter(left, (left == n) ? min_complete : 0u);
            if (rc < 0) return (left == n) ? rc : int(n - left);
            if (rc == 0) return int(n - left);
            left = (uint32_t(rc) >= left) ? 0u : (left - uint32_t(rc));
        }
        return int(n);
    }

    bool peek(struct io_uring_cqe& out) {
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint32_t head = *cq_head;
        if (head == *cq_tail) return false;
        out = cqes[head & *cq_mask];
        return true;
    }
    void seen() {
        std::atomic_thread_fence(std::memory_order_release);
        ++*cq_head;
    }

    void teardown() {
        if (sqes && sqes != MAP_FAILED) ::munmap(sqes, sqes_sz);
        sqes = nullptr;
        if (cq_ring && cq_ring != sq_ring) ::munmap(cq_ring, cq_ring_sz);
        cq_ring = nullptr;
        if (sq_ring) ::munmap(sq_ring, sq_ring_sz);
        sq_ring = nullptr;
        if (fd >= 0) ::close(fd);
        fd = -1;
    }
};
#endif // EMBER_HAVE_IO_URING

} // namespace

struct NgramRowGather::Pool {
    uint32_t n_total = 1; // caller + workers.size()
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    bool stop = false;
    uint64_t gen = 0;
    uint32_t remaining = 0;

    const NgramRowGather* owner = nullptr;
    const int64_t* rows = nullptr;
    float* dst_base = nullptr;
    uint32_t M = 0;

    explicit Pool(uint32_t total_threads) : n_total(std::max(1u, total_threads)) {
        const uint32_t nw = n_total - 1u;
        workers.reserve(nw);
        for (uint32_t wid = 1; wid <= nw; ++wid) {
            workers.emplace_back([this, wid]() { worker_loop(wid); });
        }
    }

    ~Pool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            ++gen;
        }
        cv_work.notify_all();
        for (auto& t : workers) {
            if (t.joinable()) t.join();
        }
    }

    static void run_slice(const NgramRowGather* own, const int64_t* r,
                          uint32_t m0, uint32_t m1, float* d) {
        if (m0 >= m1) return;
        // When M is between kParallelThresholdM (64) and 16 * n_total, each worker
        // gets < 16 tokens so gather_range() won't activate its 16-token streaming
        // window; prefetch and reclaim the slice once here instead.
        const bool slice_advise = (m1 - m0 < 16u) && (own->total_bytes_ >= (64ull << 20));
        if (slice_advise) {
            own->advise_range(r + uint64_t(m0) * own->cfg_.heads, m1 - m0, MADV_WILLNEED);
        }
        own->gather_range(r, m0, m1, d);
        if (slice_advise && own->total_bytes_ >= (16ull << 30)) {
            own->advise_range(r + uint64_t(m0) * own->cfg_.heads, m1 - m0, kReclaimAdvice);
        }
    }

    void worker_loop(uint32_t wid) {
        uint64_t my_gen = 0;
        for (;;) {
            const NgramRowGather* own = nullptr;
            const int64_t* r = nullptr;
            float* d = nullptr;
            uint32_t m_tot = 0;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_work.wait(lk, [&]() { return stop || gen != my_gen; });
                if (stop) return;
                my_gen = gen;
                own = owner;
                r = rows;
                d = dst_base;
                m_tot = M;
            }
            const uint32_t m0 = uint32_t((uint64_t(m_tot) * wid) / n_total);
            const uint32_t m1 = uint32_t((uint64_t(m_tot) * (wid + 1u)) / n_total);
            run_slice(own, r, m0, m1, d);
            {
                std::lock_guard<std::mutex> lk(mu);
                if (--remaining == 0u) {
                    cv_done.notify_one();
                }
            }
        }
    }

    void run(const NgramRowGather* own, const int64_t* r, uint32_t m_tot, float* d) {
        if (workers.empty()) {
            own->gather_range(r, 0u, m_tot, d);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            owner = own;
            rows = r;
            dst_base = d;
            M = m_tot;
            remaining = uint32_t(workers.size());
            ++gen;
        }
        cv_work.notify_all();

        // Calling thread processes slice 0.
        const uint32_t m1 = uint32_t(uint64_t(m_tot) / n_total);
        run_slice(own, r, 0u, m1, d);

        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return remaining == 0u; });
    }
};

// io_uring + O_DIRECT backend state. Owns the shard fd, the ring and the 4 KiB
// aligned bounce buffers; one instance per NgramRowGather.
struct NgramRowGather::Direct {
#if defined(EMBER_HAVE_IO_URING)
    IoRing ring;
#endif
    std::vector<int> fds;            // one O_DIRECT fd per shard (1 entry for single-file GGUF)
    std::vector<uint64_t> file_sizes; // shard file sizes (fstat)
    uint8_t* bufs = nullptr;         // kIoSlots * kIoBufBytes, 4 KiB aligned
    uint64_t tensor_off = 0;         // absolute byte offset of row 0 (single-file GGUF)
    bool ok = false;
    bool broken = false;             // ring stopped producing completions: stay on mmap

    // Per-gather scratch (sized once per gather).
    struct Ent {
        uint32_t shard;    // shard index in fds[] / file_sizes[]
        uint64_t page;     // first 4 KiB page of the row in that shard file
        uint64_t off;      // absolute byte offset of the row in that shard file
        uint64_t global_r; // global row index (for decode cache tag and diagnostics)
        uint64_t local_r;  // row index within shards_[shard] (avoids re-running locate_row)
        uint32_t npages;   // 1 or 2 (a row straddles at most one boundary)
        uint32_t rb;       // row_bytes for this row
        uint32_t row;      // flattened [M][heads] index
    };

    // Dequantize one row using an already-resolved shard (sh == nullptr iff shards_.empty()).
    // Uses a small stack buffer for unaligned FitqPackedRow rows (<= 4 KiB) to avoid heap allocs.
    static void dequant_resolved(const NgramRowGather& self, const FitqShard* sh,
                                 uint64_t local_r, uint64_t global_r,
                                 const uint8_t* src, float* dst) {
        const uint32_t rv = self.cfg_.row_values;
        if (sh == nullptr || sh->raw_ggml) {
            if (self.type_ == GgmlType::F8_E4M3) {
                const float* lut = self.f8_lut_;
                for (uint32_t j = 0; j < rv; ++j) {
                    dst[j] = lut[src[j]];
                }
            } else {
                dequantize_row(self.type_, src, dst, rv);
            }
            return;
        }
        if (sh->codec == WeightCodec::FitqInt8Row) {
            fitq::decode_int8row_row(src, sh->scales + local_r, rv, 0u, dst);
        } else {
            const uint32_t* wptr = reinterpret_cast<const uint32_t*>(src);
            uint32_t stack_tmp[1024];
            std::vector<uint32_t> heap_tmp;
            if (reinterpret_cast<uintptr_t>(src) % 4u != 0u) {
                const size_t n_u32 = (size_t(sh->row_bytes) + 3u) / 4u;
                uint32_t* dst_u32 = stack_tmp;
                if (n_u32 > 1024u) {
                    heap_tmp.resize(n_u32);
                    dst_u32 = heap_tmp.data();
                }
                std::memcpy(dst_u32, src, sh->row_bytes);
                wptr = dst_u32;
            }
            if (!fitq::decode_packedrow_row(sh->row_code, wptr, sh->scales + local_r, sh->unit,
                                            rv, 0u, dst)) {
                throw std::runtime_error("ngram gather: invalid packedrow tail pad bits at row " +
                                         std::to_string(global_r));
            }
        }
    }
    struct Req {
        uint32_t shard = 0; // shard index in fds[]
        size_t begin = 0;   // Ent range [begin, end) covered by this read
        size_t end = 0;
        uint64_t start = 0; // absolute byte offset of the extent in fds[shard]
        uint32_t len = 0;   // extent bytes (multiple of kIoPage)
    };
    std::vector<Ent> ents;
    std::vector<Req> reqs;
    std::vector<uint8_t> done; // per (wave parity, slot) completion flag

    // Compact, bounded 2-way set-associative decode row cache (lazily allocated
    // only on M < kIoDirectMinM gathers when io_uring + O_DIRECT is active, so
    // prefill-only instances use 0 B extra RAM). Stores raw quantized row bytes
    // (8-byte aligned per slot so FITQ packedrow needs no unaligned copy) capped
    // at 32 MiB regardless of row width.
    struct DecodeRowCache {
        static constexpr uint64_t kEmptyTag = ~uint64_t(0);
        static constexpr uint32_t kMaxSlots = 65536u;       // up to 32,768 sets x 2 ways
        static constexpr uint64_t kMaxBytes = 32ull << 20;  // 32 MiB ceiling

        uint32_t n_sets = 0;      // power of 2
        uint32_t set_mask = 0;    // n_sets - 1
        uint32_t slot_stride = 0; // 8-byte aligned >= max row_bytes
        std::vector<uint64_t> tags; // [n_sets * 2]
        std::vector<uint8_t>  lru;  // [n_sets]: next way (0 or 1) to replace
        std::vector<uint8_t>  data; // [n_sets * 2 * slot_stride]

        bool initialized() const { return n_sets != 0u; }

        void init(uint64_t max_row_bytes) {
            if (initialized() || max_row_bytes == 0u) return;
            const uint64_t stride = (max_row_bytes + 7ull) & ~7ull;
            const uint64_t per_slot = stride + sizeof(uint64_t) + 1ull;
            uint32_t slots = kMaxSlots;
            while (slots > 256u && uint64_t(slots) * per_slot > kMaxBytes) {
                slots >>= 1u;
            }
            n_sets = std::max<uint32_t>(1u, slots >> 1u);
            set_mask = n_sets - 1u;
            slot_stride = uint32_t(stride);
            tags.assign(size_t(n_sets) * 2u, kEmptyTag);
            lru.assign(size_t(n_sets), 0u);
            data.resize(size_t(n_sets) * 2u * size_t(slot_stride));
        }

        void reset() {
            n_sets = 0;
            set_mask = 0;
            slot_stride = 0;
            tags.clear();
            lru.clear();
            data.clear();
        }

        static inline uint64_t mix64(uint64_t x) {
            x ^= x >> 30;
            x *= 0xbf58476d1ce4e5b9ull;
            x ^= x >> 27;
            x *= 0x94d049bb133111ebull;
            x ^= x >> 31;
            return x;
        }

        const uint8_t* lookup(uint64_t tag) {
            const uint32_t set = uint32_t(mix64(tag)) & set_mask;
            const size_t base = size_t(set) * 2u;
            if (tags[base] == tag) {
                lru[set] = 1u;
                return data.data() + base * size_t(slot_stride);
            }
            if (tags[base + 1u] == tag) {
                lru[set] = 0u;
                return data.data() + (base + 1u) * size_t(slot_stride);
            }
            return nullptr;
        }

        void insert(uint64_t tag, const uint8_t* src, uint32_t nbytes) {
            const uint32_t set = uint32_t(mix64(tag)) & set_mask;
            const size_t base = size_t(set) * 2u;
            size_t way = 0u;
            if (tags[base] == tag) {
                way = 0u;
            } else if (tags[base + 1u] == tag) {
                way = 1u;
            } else if (tags[base] == kEmptyTag) {
                way = 0u;
            } else if (tags[base + 1u] == kEmptyTag) {
                way = 1u;
            } else {
                way = size_t(lru[set] & 1u);
            }
            tags[base + way] = tag;
            lru[set] = uint8_t(way ^ 1u);
            std::memcpy(data.data() + (base + way) * size_t(slot_stride), src, size_t(nbytes));
        }

        void evict_tag(uint64_t tag) {
            if (!initialized()) return;
            const uint32_t set = uint32_t(mix64(tag)) & set_mask;
            const size_t base = size_t(set) * 2u;
            if (tags[base] == tag) {
                tags[base] = kEmptyTag;
                lru[set] = 0u;
            } else if (tags[base + 1u] == tag) {
                tags[base + 1u] = kEmptyTag;
                lru[set] = 1u;
            }
        }
    };
    DecodeRowCache decode_cache;

    void teardown() {
        decode_cache.reset();
        std::free(bufs);
        bufs = nullptr;
#if defined(EMBER_HAVE_IO_URING)
        ring.teardown();
#endif
        for (int f : fds) {
            if (f >= 0) ::close(f);
        }
        fds.clear();
        file_sizes.clear();
        ok = false;
    }
    ~Direct() { teardown(); }
    Direct() = default;
    Direct(const Direct&) = delete;
    Direct& operator=(const Direct&) = delete;
};

std::optional<float> NgramRowGather::read_side_scale(const GgufFile& file,
                                                    const std::string& tensor_name) {
    std::string side = tensor_name;
    const std::string suf = ".weight";
    if (side.size() > suf.size() && side.compare(side.size() - suf.size(), suf.size(), suf) == 0) {
        side = side.substr(0, side.size() - suf.size()) + ".scale";
    } else {
        side += ".scale";
    }
    const GgufTensorInfo* info = file.find_tensor(side);
    if (info == nullptr || info->ggml_type_id != uint32_t(GgmlType::F32)) return std::nullopt;
    if (info->n_dims != 1 || info->ne[0] != 1) return std::nullopt; // scalar only
    const TensorView v = file.tensor_view(*info);
    float f = 0.0f;
    std::memcpy(&f, v.data, 4);
    return f;
}

NgramRowGather::NgramRowGather(const TensorView& view, const NgramGatherConfig& cfg,
                               rt::Device* dev)
    : view_(view), cfg_(cfg), dev_(dev) {
    if (view_.data == nullptr) throw std::runtime_error("ngram gather: null tensor view");
    if (cfg_.n_buffers == 0) cfg_.n_buffers = 1;
    type_ = ggml_type_from_id(view_.ggml_type_id);
    const auto& ti = ggml_type_info(type_);
    if (view_.ne[0] != cfg_.row_values) {
        throw std::runtime_error("ngram gather: tensor ne[0] (" + std::to_string(view_.ne[0]) +
                                 ") != row_values (" + std::to_string(cfg_.row_values) + ")");
    }
    if (cfg_.row_values % ti.block_size != 0) {
        throw std::runtime_error(std::string("ngram gather: row_values not a multiple of the ") +
                                 ti.name + " block size");
    }
    row_bytes_ = uint64_t(cfg_.row_values) / ti.block_size * ti.type_size;
    n_rows_ = view_.nbytes / row_bytes_; // file may pad rows past the hash range
    if (view_.nbytes % row_bytes_ != 0) {
        throw std::runtime_error("ngram gather: tensor bytes are not a whole number of rows");
    }
    total_bytes_ = view_.nbytes;
    if (type_ == GgmlType::F8_E4M3) {
        for (uint32_t b = 0; b < 256u; ++b) {
            const uint8_t u = uint8_t(b);
            float v = 0.0f;
            dequantize_row(GgmlType::F8_E4M3, &u, &v, 1u);
            f8_lut_[b] = (cfg_.f8_scale != 1.0f) ? (v * cfg_.f8_scale) : v;
        }
    }
    init_staging_and_io();
}

NgramRowGather::NgramRowGather(const std::vector<WeightView>& shards, const NgramGatherConfig& cfg,
                               rt::Device* dev)
    : cfg_(cfg), dev_(dev) {
    if (shards.empty()) throw std::runtime_error("ngram gather: empty FITQ shard list");
    if (cfg_.n_buffers == 0) cfg_.n_buffers = 1;
    uint64_t cursor = 0;
    uint64_t max_rb = 0;
    shards_.reserve(shards.size());
    for (size_t i = 0; i < shards.size(); ++i) {
        const WeightView& w = shards[i];
        if (w.data == nullptr || w.s_row == nullptr) {
            throw std::runtime_error("ngram gather: null data or scale in FITQ shard " + std::to_string(i));
        }
        if (w.ne[0] != cfg_.row_values || w.ne[1] == 0) {
            throw std::runtime_error("ngram gather: FITQ shard shape mismatch in shard " + std::to_string(i));
        }
        FitqShard s;
        s.codec = w.codec;
        s.row_start = cursor;
        s.n_rows = w.ne[1];
        s.unit = w.unit;
        s.data = w.data;
        s.scales = w.s_row;
        s.nbytes = w.nbytes;
        s.data_file_offset = w.file_offset;
        s.file_path = w.file_path;
        if (w.codec == WeightCodec::FitqInt8Row) {
            s.row_bytes = cfg_.row_values;
        } else if (w.codec == WeightCodec::FitqPackedRow) {
            const int rc = int(w.row_code) - 64;
            if (rc < 0 || rc >= int(std::size(fitq::kCodes))) {
                throw std::runtime_error("ngram gather: invalid FITQ packedrow sub-code");
            }
            s.row_code = rc;
            const uint32_t stride = w.row_stride_words ? w.row_stride_words
                                                       : fitq::packedrow_stride_words(rc, cfg_.row_values);
            s.row_bytes = uint64_t(stride) * 4u;
        } else {
            throw std::runtime_error("ngram gather: unsupported FITQ shard codec");
        }
        if (s.nbytes != s.n_rows * s.row_bytes) {
            throw std::runtime_error("ngram gather: FITQ shard byte length mismatch in shard " + std::to_string(i));
        }
        max_rb = std::max(max_rb, s.row_bytes);
        total_bytes_ += s.nbytes;
        cursor += s.n_rows;
        shards_.push_back(s);
    }
    row_bytes_ = max_rb;
    n_rows_ = cursor;
    type_ = GgmlType::I8; // informational label for FITQ int8row/packedrow
    init_staging_and_io();
}

namespace {

bool extract_json_string_field(const std::string& json, const char* key, std::string* out) {
    const std::string needle = std::string("\"") + key + "\"";
    size_t pos = json.find(needle);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    pos = json.find('"', pos + 1);
    if (pos == std::string::npos) return false;
    const size_t end = json.find('"', pos + 1);
    if (end == std::string::npos) return false;
    *out = json.substr(pos + 1, end - (pos + 1));
    return true;
}

bool extract_json_double_field(const std::string& json, const char* key, double* out) {
    const std::string needle = std::string("\"") + key + "\"";
    size_t pos = json.find(needle);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\r' || json[pos] == '\n')) ++pos;
    char* ep = nullptr;
    const double v = std::strtod(json.c_str() + pos, &ep);
    if (ep == json.c_str() + pos) return false;
    *out = v;
    return true;
}

bool extract_json_string_array(const std::string& json, const char* key, std::vector<std::string>* out) {
    const std::string needle = std::string("\"") + key + "\"";
    size_t pos = json.find(needle);
    if (pos == std::string::npos) return false;
    pos = json.find('[', pos + needle.size());
    if (pos == std::string::npos) return false;
    const size_t close = json.find(']', pos + 1);
    if (close == std::string::npos) return false;
    out->clear();
    size_t cur = pos + 1;
    while (cur < close) {
        const size_t q0 = json.find('"', cur);
        if (q0 == std::string::npos || q0 >= close) break;
        const size_t q1 = json.find('"', q0 + 1);
        if (q1 == std::string::npos || q1 >= close) break;
        out->push_back(json.substr(q0 + 1, q1 - (q0 + 1)));
        cur = q1 + 1;
    }
    return !out->empty();
}

bool extract_json_u64_array(const std::string& json, const char* key, std::vector<uint64_t>* out) {
    const std::string needle = std::string("\"") + key + "\"";
    size_t pos = json.find(needle);
    if (pos == std::string::npos) return false;
    pos = json.find('[', pos + needle.size());
    if (pos == std::string::npos) return false;
    const size_t close = json.find(']', pos + 1);
    if (close == std::string::npos) return false;
    out->clear();
    size_t cur = pos + 1;
    while (cur < close) {
        while (cur < close && (json[cur] < '0' || json[cur] > '9')) ++cur;
        if (cur >= close) break;
        char* ep = nullptr;
        const unsigned long long v = std::strtoull(json.c_str() + cur, &ep, 10);
        if (ep == json.c_str() + cur) break;
        out->push_back(uint64_t(v));
        cur = size_t(ep - json.c_str());
    }
    return !out->empty();
}

} // namespace

NgramRowGather::NgramRowGather(const std::string& meta_or_dir_path, const NgramGatherConfig& cfg,
                               rt::Device* dev)
    : cfg_(cfg), dev_(dev) {
    if (cfg_.n_buffers == 0) cfg_.n_buffers = 1;
    namespace fs = std::filesystem;
    fs::path p(meta_or_dir_path);
    fs::path meta_path = fs::is_directory(p) ? (p / "ple_ngram_meta.json") : p;
    fs::path base_dir = meta_path.parent_path();

    std::ifstream mf(meta_path);
    if (!mf) {
        throw std::runtime_error("ngram gather: cannot open sharded metadata '" + meta_path.string() + "'");
    }
    const std::string json((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());

    std::string dtype_str;
    if (!extract_json_string_field(json, "dtype", &dtype_str)) {
        throw std::runtime_error("ngram gather: missing 'dtype' in " + meta_path.string());
    }
    if (dtype_str == "bfloat16" || dtype_str == "bf16" || dtype_str == "BF16") {
        type_ = GgmlType::BF16;
    } else if (dtype_str == "fp8_e4m3" || dtype_str == "f8_e4m3" || dtype_str == "F8_E4M3" || dtype_str == "fp8") {
        type_ = GgmlType::F8_E4M3;
    } else if (dtype_str == "float16" || dtype_str == "f16" || dtype_str == "F16") {
        type_ = GgmlType::F16;
    } else if (dtype_str == "float32" || dtype_str == "f32" || dtype_str == "F32") {
        type_ = GgmlType::F32;
    } else {
        throw std::runtime_error("ngram gather: unsupported sharded dtype '" + dtype_str + "'");
    }

    double dim_val = 0.0;
    if (extract_json_double_field(json, "dim", &dim_val) && uint64_t(dim_val) != cfg_.row_values) {
        throw std::runtime_error("ngram gather: sharded dim (" + std::to_string(uint64_t(dim_val)) +
                                 ") != row_values (" + std::to_string(cfg_.row_values) + ")");
    }
    double f8s_val = 0.0;
    if (extract_json_double_field(json, "f8_scale", &f8s_val) && f8s_val > 0.0) {
        cfg_.f8_scale = float(f8s_val);
    }

    const auto& ti = ggml_type_info(type_);
    if (cfg_.row_values % ti.block_size != 0) {
        throw std::runtime_error("ngram gather: row_values not divisible by shard block size");
    }
    row_bytes_ = uint64_t(cfg_.row_values) / ti.block_size * ti.type_size;

    std::vector<std::string> shard_names;
    if (!extract_json_string_array(json, "shards", &shard_names)) {
        throw std::runtime_error("ngram gather: missing 'shards' list in " + meta_path.string());
    }
    std::vector<uint64_t> shard_rows;
    const bool has_shard_rows = extract_json_u64_array(json, "shard_rows", &shard_rows);
    if (has_shard_rows && shard_rows.size() != shard_names.size()) {
        throw std::runtime_error("ngram gather: 'shard_rows' length != 'shards' length");
    }

    owned_mmaps_.reserve(shard_names.size());
    shards_.reserve(shard_names.size());
    uint64_t cursor = 0;
    try {
        for (size_t i = 0; i < shard_names.size(); ++i) {
            const fs::path sp = base_dir / shard_names[i];
            const std::string sp_str = sp.string();
            const int fd = ::open(sp_str.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd < 0) {
                throw std::runtime_error("ngram gather: failed to open shard '" + sp_str + "'");
            }
            struct stat st{};
            if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
                ::close(fd);
                throw std::runtime_error("ngram gather: failed to stat shard '" + sp_str + "'");
            }
            const size_t fsz = size_t(st.st_size);
            if (fsz % row_bytes_ != 0) {
                ::close(fd);
                throw std::runtime_error("ngram gather: shard '" + sp_str + "' byte size not a multiple of row_bytes");
            }
            const uint64_t rows_in_file = uint64_t(fsz) / row_bytes_;
            if (has_shard_rows && shard_rows[i] != rows_in_file) {
                ::close(fd);
                throw std::runtime_error("ngram gather: shard '" + sp_str + "' row count (" +
                                         std::to_string(rows_in_file) + ") != metadata (" +
                                         std::to_string(shard_rows[i]) + ")");
            }
            void* base = ::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
            if (base == MAP_FAILED) {
                ::close(fd);
                throw std::runtime_error("ngram gather: mmap failed on shard '" + sp_str + "'");
            }
            OwnedMmap om;
            om.base = base;
            om.size = fsz;
            om.fd = fd;
            om.path = sp_str;
            owned_mmaps_.push_back(std::move(om));

            FitqShard s;
            s.raw_ggml = true;
            s.row_start = cursor;
            s.n_rows = rows_in_file;
            s.row_bytes = row_bytes_;
            s.data = static_cast<const uint8_t*>(owned_mmaps_.back().base);
            s.scales = nullptr;
            s.nbytes = uint64_t(fsz);
            s.data_file_offset = 0;
            s.file_path = owned_mmaps_.back().path.c_str();
            shards_.push_back(s);

            total_bytes_ += uint64_t(fsz);
            cursor += rows_in_file;
        }
    } catch (...) {
        for (auto& om : owned_mmaps_) {
            if (om.base != nullptr && om.size > 0) ::munmap(om.base, om.size);
            if (om.fd >= 0) ::close(om.fd);
        }
        owned_mmaps_.clear();
        throw;
    }

    n_rows_ = cursor;
    if (type_ == GgmlType::F8_E4M3) {
        for (uint32_t b = 0; b < 256u; ++b) {
            const uint8_t u = uint8_t(b);
            float v = 0.0f;
            dequantize_row(GgmlType::F8_E4M3, &u, &v, 1u);
            f8_lut_[b] = (cfg_.f8_scale != 1.0f) ? (v * cfg_.f8_scale) : v;
        }
    }
    init_staging_and_io();
}

void NgramRowGather::init_staging_and_io() {
    buf_floats_ = uint64_t(cfg_.max_M) * cfg_.heads * cfg_.row_values;
    staging_floats_ = buf_floats_ * cfg_.n_buffers;
    if (dev_ != nullptr) {
        pinned_ = dev_->alloc_host(staging_floats_ * 4, "ngram_staging");
        staging_ = static_cast<float*>(pinned_.host);
    } else {
        plain_.resize(staging_floats_);
        staging_ = plain_.data();
    }
    std::memset(staging_, 0, size_t(staging_floats_) * 4);

    bool preloaded_fitq_scales = false;
    if (!shards_.empty()) {
        // Stream FITQ per-row scales (~305 MiB on 6.00bpw) sequentially in the
        // background via MADV_WILLNEED when > 4 GiB RAM is available, avoiding
        // ~37k random synchronous 4 KiB major faults during early prefill/decode.
        uint64_t total_scales_bytes = 0ull;
        for (const auto& s : shards_) {
            if (s.scales != nullptr && s.n_rows > 0u) {
                total_scales_bytes += s.n_rows * sizeof(uint16_t);
            }
        }
        if (total_scales_bytes > 0ull) {
            const uint64_t mem_avail = read_mem_available_bytes();
            constexpr uint64_t kMinFreeBytes = 4ull << 30;
            if (mem_avail > kMinFreeBytes && (mem_avail - kMinFreeBytes) >= total_scales_bytes) {
                const uint64_t ps = page_size();
                const uint64_t psm = ps - 1ull;
                for (const auto& s : shards_) {
                    if (s.scales == nullptr || s.n_rows == 0u) continue;
                    const uint64_t sb = s.n_rows * sizeof(uint16_t);
                    const uintptr_t lo = reinterpret_cast<uintptr_t>(s.scales) & ~psm;
                    const uintptr_t hi = (reinterpret_cast<uintptr_t>(s.scales) + sb + psm) & ~psm;
                    if (hi > lo) {
                        ::madvise(reinterpret_cast<void*>(lo), size_t(hi - lo), MADV_WILLNEED);
                    }
                }
                preloaded_fitq_scales = true;
            }
        }
    }

    if (total_bytes_ >= (64ull << 20)) {
        const uint64_t ps = page_size();
        auto advise_region = [&](const uint8_t* ptr, uint64_t nbytes) {
            if (!ptr || nbytes == 0) return;
            const uintptr_t lo = reinterpret_cast<uintptr_t>(ptr) & ~(ps - 1);
            const uintptr_t hi = (reinterpret_cast<uintptr_t>(ptr) + nbytes + ps - 1) & ~(ps - 1);
            ::madvise(reinterpret_cast<void*>(lo), size_t(hi - lo), MADV_RANDOM);
        };
        if (shards_.empty()) advise_region(view_.data, view_.nbytes);
        else {
            for (const auto& s : shards_) {
                advise_region(s.data, s.nbytes);
                if (!preloaded_fitq_scales && s.scales != nullptr && s.n_rows > 0) {
                    advise_region(reinterpret_cast<const uint8_t*>(s.scales),
                                  s.n_rows * sizeof(uint16_t));
                }
            }
        }
    }

    // I/O backend (P3d). cfg_.io wins over EMBER_PLE_IO; Auto uses io_uring
    // O_DIRECT for both prefill (M >= 16) and decode (M < 16 via the bounded
    // in-process decode row cache) whenever the direct probe succeeds.
    io_mode_ = cfg_.io;
    if (io_mode_ == NgramIo::Auto) {
        const char* env = std::getenv("EMBER_PLE_IO");
        if (env != nullptr && *env != '\0') {
            if (std::strcmp(env, "mmap") == 0) {
                io_mode_ = NgramIo::Mmap;
            } else if (std::strcmp(env, "uring") == 0 || std::strcmp(env, "io_uring") == 0 ||
                       std::strcmp(env, "odirect") == 0) {
                io_mode_ = NgramIo::Uring;
            } else if (std::strcmp(env, "auto") != 0) {
                io_note_ = std::string("unknown EMBER_PLE_IO='") + env + "' (using auto)";
            }
        }
    }
    if (io_mode_ != NgramIo::Mmap) {
        open_direct();
    } else {
        io_note_ = "mmap backend forced by config";
    }
}

std::unique_ptr<NgramRowGather> NgramRowGather::open(const TensorView& view,
                                                      const NgramGatherConfig& cfg,
                                                      rt::Device* dev) {
    return std::unique_ptr<NgramRowGather>(new NgramRowGather(view, cfg, dev));
}

std::unique_ptr<NgramRowGather> NgramRowGather::open_fitq(const std::vector<WeightView>& shards,
                                                           const NgramGatherConfig& cfg,
                                                           rt::Device* dev) {
    return std::unique_ptr<NgramRowGather>(new NgramRowGather(shards, cfg, dev));
}

std::unique_ptr<NgramRowGather> NgramRowGather::open_raw_shards(const std::string& meta_or_dir_path,
                                                                 const NgramGatherConfig& cfg,
                                                                 rt::Device* dev) {
    return std::unique_ptr<NgramRowGather>(new NgramRowGather(meta_or_dir_path, cfg, dev));
}

void NgramRowGather::locate_row(uint64_t r, const FitqShard** sh, uint64_t* local_r) const {
    if (shards_.size() <= 16) {
        for (const auto& s : shards_) {
            if (r < s.row_start + s.n_rows) {
                *sh = &s;
                *local_r = r - s.row_start;
                return;
            }
        }
    } else {
        auto it = std::upper_bound(
            shards_.begin(), shards_.end(), r,
            [](uint64_t row_id, const FitqShard& s) { return row_id < s.row_start + s.n_rows; });
        if (it != shards_.end()) {
            *sh = &(*it);
            *local_r = r - it->row_start;
            return;
        }
    }
    throw std::runtime_error("ngram gather: row id out of shard bounds");
}

NgramRowGather::~NgramRowGather() {
    pool_.reset();
    direct_.reset(); // closes the shard fd and unmaps the ring
    for (auto& om : owned_mmaps_) {
        if (om.base != nullptr && om.size > 0) ::munmap(om.base, om.size);
        if (om.fd >= 0) ::close(om.fd);
    }
    owned_mmaps_.clear();
    if (dev_ != nullptr && pinned_.host != nullptr) dev_->free_host(pinned_);
}

void NgramRowGather::advise_row(uint64_t r, int advice, bool include_scales) const {
    const uint64_t ps = page_size();
    const uint64_t psm = ps - 1ull;
    if (shards_.empty()) {
        const uint8_t* p = view_.data + r * row_bytes_;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(p) & ~psm;
        const uintptr_t hi = (reinterpret_cast<uintptr_t>(p) + row_bytes_ + psm) & ~psm;
        ::madvise(reinterpret_cast<void*>(lo), size_t(hi - lo), advice);
        return;
    }
    const FitqShard* sh = nullptr;
    uint64_t lr = 0;
    locate_row(r, &sh, &lr);
    const uint8_t* p = sh->data + lr * sh->row_bytes;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(p) & ~psm;
    const uintptr_t hi = (reinterpret_cast<uintptr_t>(p) + sh->row_bytes + psm) & ~psm;
    ::madvise(reinterpret_cast<void*>(lo), size_t(hi - lo), advice);
    if (include_scales && sh->scales != nullptr) {
        const uint8_t* sp = reinterpret_cast<const uint8_t*>(sh->scales + lr);
        const uintptr_t slo = reinterpret_cast<uintptr_t>(sp) & ~psm;
        const uintptr_t shi = (reinterpret_cast<uintptr_t>(sp) + sizeof(uint16_t) + psm) & ~psm;
        ::madvise(reinterpret_cast<void*>(slo), size_t(shi - slo), advice);
    }
}

void NgramRowGather::advise_range(const int64_t* rows, uint32_t M, int advice) const {
    for (uint64_t i = 0; i < uint64_t(M) * cfg_.heads; ++i) {
        const uint64_t r = uint64_t(rows[i]);
        if (r >= n_rows_) continue; // gather() reports the hard error
        advise_row(r, advice, /*include_scales=*/false);
    }
}

void NgramRowGather::record_decode_reclaim(const int64_t* rows, uint32_t M) {
    const size_t cap = size_t(kDecodeReclaimMaxTokens) * cfg_.heads;
    const uint64_t total = uint64_t(M) * cfg_.heads;
    if (cap == 0 || total == 0) return;
    if (decode_reclaim_ring_.size() < cap) {
        decode_reclaim_ring_.resize(cap);
    }
    for (uint64_t i = 0; i < total; ++i) {
        const uint64_t r = uint64_t(rows[i]);
        if (decode_reclaim_count_ < cap) {
            decode_reclaim_ring_[(decode_reclaim_head_ + decode_reclaim_count_) % cap] = r;
            ++decode_reclaim_count_;
        } else {
            const uint64_t evict_r = decode_reclaim_ring_[decode_reclaim_head_];
            decode_reclaim_ring_[decode_reclaim_head_] = r;
            decode_reclaim_head_ = (decode_reclaim_head_ + 1) % cap;
            if (evict_r != r && evict_r < n_rows_) {
                // Evict only the 19-20 GiB data pages, NOT FITQ s.scales (~305 MiB total,
                // 2,048 rows/page) so hot neighbor rows are not forced to re-fault.
                advise_row(evict_r, kReclaimAdvice, /*include_scales=*/false);
            }
        }
    }
}

void NgramRowGather::prefetch(const int64_t* rows, uint32_t M) const {
    // The direct backend deliberately never touches the page cache, so a
    // WILLNEED pass here would only pull 25.6x read amplification into the
    // cache we are trying to protect (the cold MoE experts live there).
    if (direct_ != nullptr) return;
    advise_range(rows, M, MADV_WILLNEED);
}

void NgramRowGather::evict(const int64_t* rows, uint32_t M) const {
    advise_range(rows, M, MADV_DONTNEED);
    if (direct_ != nullptr && direct_->decode_cache.initialized()) {
        const uint64_t total = uint64_t(M) * cfg_.heads;
        for (uint64_t i = 0; i < total; ++i) {
            const uint64_t r = uint64_t(rows[i]);
            if (r < n_rows_) direct_->decode_cache.evict_tag(r);
        }
    }
}

void NgramRowGather::dequant_row(uint64_t global_r, const uint8_t* src, float* dst) const {
    if (shards_.empty()) {
        Direct::dequant_resolved(*this, nullptr, global_r, global_r, src, dst);
        return;
    }
    const FitqShard* sh = nullptr;
    uint64_t lr = 0;
    locate_row(global_r, &sh, &lr);
    Direct::dequant_resolved(*this, sh, lr, global_r, src, dst);
}

void NgramRowGather::gather_range(const int64_t* rows, uint32_t m0, uint32_t m1,
                                  float* dst_base) const {
    const uint32_t heads = cfg_.heads;
    const uint32_t rv = cfg_.row_values;
    const bool large_tbl = (total_bytes_ >= (64ull << 20));
    const bool reclaim_pages = (total_bytes_ >= (16ull << 30));

    auto advise_toks = [&](uint32_t a, uint32_t b, int advice) {
        for (uint32_t m = a; m < b; ++m) {
            const int64_t* mr = rows + uint64_t(m) * heads;
            for (uint32_t h = 0; h < heads; ++h) {
                advise_row(uint64_t(mr[h]), advice, /*include_scales=*/false);
            }
        }
    };

    // For large mmap tables (>= 64 MiB), prefetch in 16-token lookahead windows per worker
    // thread (256 random rows ahead per thread -> high NVMe queue depth instead of QD=1),
    // and on >= 16 GiB tables reclaim each finished window in parallel right after reading.
    // Threshold is 16 tokens so decode/DFlash2 verify (M = 1..15) stays on the hot decode
    // reclaim ring with a single WILLNEED pass instead of double-WILLNEED + immediate PAGEOUT.
    constexpr uint32_t kWinM = 16u;
    const bool use_win = large_tbl && (m1 - m0 >= kWinM);
    if (use_win) {
        advise_toks(m0, std::min(m1, m0 + kWinM), MADV_WILLNEED);
    }

    for (uint32_t wm = m0; wm < m1; wm += use_win ? kWinM : (m1 - m0)) {
        const uint32_t wm_end = use_win ? std::min(m1, wm + kWinM) : m1;
        if (use_win && wm_end < m1) {
            advise_toks(wm_end, std::min(m1, wm_end + kWinM), MADV_WILLNEED);
        }
        for (uint32_t m = wm; m < wm_end; ++m) {
            for (uint32_t h = 0; h < heads; ++h) {
                const uint64_t r = uint64_t(rows[uint64_t(m) * heads + h]);
                float* dst = dst_base + (uint64_t(m) * heads + h) * rv;
                if (shards_.empty()) {
                    Direct::dequant_resolved(*this, nullptr, r, r, view_.data + r * row_bytes_, dst);
                } else {
                    const FitqShard* sh = nullptr;
                    uint64_t lr = 0;
                    locate_row(r, &sh, &lr);
                    Direct::dequant_resolved(*this, sh, lr, r, sh->data + lr * sh->row_bytes, dst);
                }
            }
        }
        if (use_win && reclaim_pages) {
            advise_toks(wm, wm_end, kReclaimAdvice);
        }
    }
}

void NgramRowGather::gather(const int64_t* rows, uint32_t M, uint32_t buf) {
    if (M > cfg_.max_M) {
        throw std::runtime_error("ngram gather: M exceeds the staging capacity (max_M=" +
                                 std::to_string(cfg_.max_M) + ")");
    }
    if (buf >= cfg_.n_buffers) {
        throw std::runtime_error("ngram gather: buf index out of range");
    }
    const uint64_t total_rows = uint64_t(M) * cfg_.heads;
    for (uint64_t i = 0; i < total_rows; ++i) {
        const uint64_t r = uint64_t(rows[i]);
        if (r >= n_rows_) {
            throw std::runtime_error("ngram gather: row id " + std::to_string(r) +
                                     " out of range (" + std::to_string(n_rows_) + " rows)");
        }
    }
    float* dst_base = staging_ + uint64_t(buf) * buf_floats_;
    // P3d: when io_uring + O_DIRECT is active, both prefill (M >= 16) and decode
    // (M < 16, backed by the lazily allocated in-process decode row cache) use
    // parallel O_DIRECT batches instead of serialized mmap page faults.
    if (direct_ != nullptr && direct_->ok && !direct_->broken) {
        io_backend_ = 1;
        gather_direct(rows, M, dst_base);
        return;
    }
    io_backend_ = 0;
    if (M < kParallelThresholdM) {
        // For M < 16 (decode / DFlash2 verify), batch all random head page faults once
        // into the NVMe queue (QD=M*heads) and track pages in the hot decode reclaim ring.
        // For M >= 16 (prefill), gather_range()'s 16-token streaming window handles
        // chunked WILLNEED + reclaim, so skip the outer WILLNEED to avoid duplicate syscalls.
        if (M < 16u && total_bytes_ >= (64ull << 20) && total_rows >= 4u) {
            advise_range(rows, M, MADV_WILLNEED);
        }
        gather_range(rows, 0u, M, dst_base);
        if (M < 16u && total_bytes_ >= (16ull << 30)) {
            record_decode_reclaim(rows, M);
        }
        return;
    }
    if (!pool_) {
        const uint32_t hw = std::thread::hardware_concurrency();
        const uint32_t nt = std::min(kMaxGatherThreads, std::max(1u, hw));
        pool_ = std::make_unique<Pool>(nt);
    }
    pool_->run(this, rows, M, dst_base);
}

void NgramRowGather::open_direct() {
#if defined(EMBER_HAVE_IO_URING)
    if (row_bytes_ == 0 || row_bytes_ > kIoPage) {
        io_note_ = "row_bytes " + std::to_string(row_bytes_) + " does not fit 2 O_DIRECT pages";
        return;
    }

    struct ShardOpenSpec {
        const char* path = nullptr;
        uint64_t base_off = 0;
    };
    std::vector<ShardOpenSpec> specs;
    uint64_t single_tensor_off = 0;

    if (shards_.empty()) {
        const char* path = (cfg_.file_path != nullptr) ? cfg_.file_path : view_.shard_path;
        if (view_.file_offset != 0 && cfg_.file_offset != 0 &&
            cfg_.file_offset != view_.file_offset) {
            io_note_ = "cfg.file_offset disagrees with view.file_offset (inconsistent metadata)";
            return;
        }
        single_tensor_off = view_.file_offset != 0 ? view_.file_offset : cfg_.file_offset;
        if (path == nullptr || *path == '\0' || single_tensor_off == 0) {
            io_note_ = "tensor view carries no shard path/offset (mmap only)";
            return;
        }
        specs.push_back(ShardOpenSpec{path, single_tensor_off});
    } else {
        specs.reserve(shards_.size());
        for (size_t si = 0; si < shards_.size(); ++si) {
            const FitqShard& s = shards_[si];
            const char* path = (cfg_.file_path != nullptr) ? cfg_.file_path : s.file_path;
            if (path == nullptr || *path == '\0') {
                io_note_ = "shard " + std::to_string(si) + " carries no file path (mmap only)";
                return;
            }
            if (!s.raw_ggml && s.data_file_offset == 0) {
                io_note_ = "FITQ shard " + std::to_string(si) + " lacks file offset (mmap only)";
                return;
            }
            specs.push_back(ShardOpenSpec{path, s.data_file_offset});
        }
    }

    auto d = std::make_unique<Direct>();
    d->fds.reserve(specs.size());
    d->file_sizes.reserve(specs.size());
    d->tensor_off = single_tensor_off;

    // One shared 4 KiB aligned bounce buffer for probing each shard.
    // ext4 rejects unaligned direct I/O with EINVAL; 9p/drvfs (WSL2 /mnt/*)
    // rejects O_DIRECT outright. Failure on any shard falls back cleanly to mmap.
    void* probe = nullptr;
    if (::posix_memalign(&probe, kIoPage, kIoPage) != 0) {
        io_note_ = "posix_memalign failed for the O_DIRECT probe buffer";
        return;
    }

    for (size_t si = 0; si < specs.size(); ++si) {
        const char* path = specs[si].path;
        const int fd = ::open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd < 0) {
            std::free(probe);
            io_note_ = io_errno("open(O_DIRECT)", errno) + " on '" + path + "'";
            return;
        }
        d->fds.push_back(fd); // owned by d->teardown() from here on

        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
            std::free(probe);
            io_note_ = io_errno("fstat", errno) + " on '" + path + "'";
            return;
        }
        const uint64_t fsz = uint64_t(st.st_size);
        d->file_sizes.push_back(fsz);

        const uint64_t probe_off = specs[si].base_off & ~uint64_t(kIoPage - 1);
        if (probe_off + kIoPage > fsz) {
            std::free(probe);
            io_note_ = "shard " + std::to_string(si) + " first page lies beyond EOF";
            return;
        }
        errno = 0;
        const ssize_t got = ::pread(fd, probe, kIoPage, off_t(probe_off));
        const int probe_errno = errno;
        if (got != ssize_t(kIoPage)) {
            std::free(probe);
            io_note_ = "aligned O_DIRECT probe read on shard " + std::to_string(si) +
                       " returned " + std::to_string(got) + " of " + std::to_string(kIoPage) +
                       " bytes" +
                       (probe_errno ? (", " + errno_str(probe_errno)) : std::string());
            return;
        }
    }
    std::free(probe);

    constexpr uint32_t kRingEntries = kIoSlots + kIoWave; // + one wave of SQ slack
    if (!d->ring.setup(kRingEntries)) {
        io_note_ = io_errno("io_uring_setup", errno);
        return;
    }
    void* mem = nullptr;
    if (::posix_memalign(&mem, kIoPage, size_t(kIoSlots) * kIoBufBytes) != 0) {
        io_note_ = "posix_memalign failed for the bounce buffers";
        return;
    }
    d->bufs = static_cast<uint8_t*>(mem);
    d->ok = true;
    direct_ = std::move(d);
    io_note_.clear();
    io_backend_ = 1; // the next M >= 16 gather takes the direct path
#else
    io_note_ = "built without the io_uring syscalls (non-Linux toolchain)";
#endif
}

// Batched O_DIRECT page fetch. Bit-exact with gather_range(): the same bytes are
// fed to the same dequant_row(), the only difference is where they come from.
void NgramRowGather::gather_direct(const int64_t* rows, uint32_t M, float* dst_base) {
#if defined(EMBER_HAVE_IO_URING)
    Direct& d = *direct_;
    const uint32_t heads = cfg_.heads;
    const uint32_t rv = cfg_.row_values;
    const uint64_t total = uint64_t(M) * heads;
    pages_fetched_ = 0;
    if (total == 0) return;

    const uint64_t tbase = d.tensor_off;
    auto src_at = [&](const Direct::Ent& e) -> const uint8_t* {
        if (shards_.empty()) return view_.data + e.global_r * row_bytes_;
        const FitqShard& sh = shards_[e.shard];
        return sh.data + e.local_r * sh.row_bytes;
    };
    auto dequant_ent = [&](const Direct::Ent& e, const uint8_t* raw) {
        const FitqShard* sh = shards_.empty() ? nullptr : &shards_[e.shard];
        Direct::dequant_resolved(*this, sh, e.local_r, e.global_r, raw,
                                 dst_base + uint64_t(e.row) * rv);
    };

    const bool use_decode_cache = (M < kIoDirectMinM);
    if (use_decode_cache && !d.decode_cache.initialized()) {
        d.decode_cache.init(row_bytes_);
    }

    // Exact byte extent of every row (or only cache misses on the decode path).
    // A row spans one 4 KiB page or two consecutive ones, so one IORING_OP_READ
    // of 4 KiB / 8 KiB always covers it.
    d.ents.clear();
    d.ents.reserve(size_t(total));
    for (uint64_t i = 0; i < total; ++i) {
        const uint64_t gr = uint64_t(rows[i]);
        if (use_decode_cache) {
            if (const uint8_t* cached = d.decode_cache.lookup(gr)) {
                dequant_row(gr, cached, dst_base + i * rv);
                continue;
            }
        }
        uint32_t shard_idx = 0u;
        uint64_t off = 0;
        uint64_t local_r = gr;
        uint32_t rb = uint32_t(row_bytes_);
        if (shards_.empty()) {
            off = tbase + gr * row_bytes_;
        } else {
            const FitqShard* sh = nullptr;
            locate_row(gr, &sh, &local_r);
            shard_idx = uint32_t(sh - shards_.data());
            off = sh->data_file_offset + local_r * sh->row_bytes;
            rb = uint32_t(sh->row_bytes);
        }
        const uint64_t p0 = off / kIoPage;
        const uint64_t p1 = (off + rb - 1) / kIoPage;
        d.ents.push_back(Direct::Ent{shard_idx, p0, off, gr, local_r, uint32_t(p1 - p0 + 1), rb, uint32_t(i)});
    }
    if (d.ents.empty()) return;
    std::sort(d.ents.begin(), d.ents.end(),
              [](const Direct::Ent& a, const Direct::Ent& b) {
                  if (a.shard != b.shard) return a.shard < b.shard;
                  return a.page != b.page ? (a.page < b.page) : (a.global_r < b.global_r);
              });

    // One request per distinct (shard, 4 KiB page). Rows are 160-320 B, so 12-25
    // of them share a page: dedup inside a wave is not a special case but the
    // common one, and a wave of 256 requests covers 3k-6k rows.
    d.reqs.clear();
    for (size_t i = 0; i < d.ents.size();) {
        const uint32_t shard = d.ents[i].shard;
        const uint64_t page = d.ents[i].page;
        uint32_t np = d.ents[i].npages;
        size_t j = i + 1;
        while (j < d.ents.size() && d.ents[j].shard == shard && d.ents[j].page == page) {
            np = std::max(np, d.ents[j].npages);
            ++j;
        }
        const uint64_t start = page * kIoPage;
        const uint64_t fsz = d.file_sizes[shard];
        uint32_t np_use = np;
        if (start >= fsz) {
            np_use = 0;
        } else {
            const uint64_t avail = (fsz - start) / kIoPage;
            if (avail < np_use) np_use = uint32_t(avail);
        }
        if (np_use == 0) {
            // A partial trailing page cannot be an O_DIRECT target; those rows go
            // through the mmap (same bytes, so still bit-exact).
            for (size_t k = i; k < j; ++k) {
                const Direct::Ent& e = d.ents[k];
                const uint8_t* raw = src_at(e);
                dequant_ent(e, raw);
                if (use_decode_cache && (k == i || d.ents[k - 1].global_r != e.global_r)) {
                    d.decode_cache.insert(e.global_r, raw, e.rb);
                }
            }
        } else {
            d.reqs.push_back(Direct::Req{shard, i, j, start, np_use * kIoPage});
        }
        i = j;
    }

    const size_t nreq = d.reqs.size();
    if (nreq == 0) return;
    const size_t nwaves = (nreq + kIoWave - 1) / kIoWave;
    if (d.done.size() < size_t(kIoSlots)) d.done.assign(size_t(kIoSlots), 0);

    auto mmap_req = [&](const Direct::Req& rq) {
        for (size_t k = rq.begin; k < rq.end; ++k) {
            const Direct::Ent& e = d.ents[k];
            const uint8_t* raw = src_at(e);
            dequant_ent(e, raw);
            if (use_decode_cache && (k == rq.begin || d.ents[k - 1].global_r != e.global_r)) {
                d.decode_cache.insert(e.global_r, raw, e.rb);
            }
        }
    };

    // kIoInFlight waves are in flight at once, so their completions interleave in
    // the single CQ: every cqe is routed by the parity in its user_data, never by
    // "the wave this thread is waiting for". Parity p owns buffer set p, the
    // wave in `wave_of[p]`, and the `remaining[p]` count still outstanding.
    uint32_t remaining[kIoInFlight] = {};
    size_t wave_of[kIoInFlight] = {};

    auto finish_req = [&](uint32_t parity, uint32_t slot, int32_t res) {
        const uint32_t tag = parity * kIoWave + slot;
        if (d.done[tag]) return; // already served from the mmap
        d.done[tag] = 1;
        const Direct::Req& rq = d.reqs[wave_of[parity] * kIoWave + slot];
        const uint8_t* buf = d.bufs + uint64_t(tag) * kIoBufBytes;
        const bool good = (res == int32_t(rq.len));
        if (good) pages_fetched_ += rq.len / kIoPage;
        for (size_t k = rq.begin; k < rq.end; ++k) {
            const Direct::Ent& e = d.ents[k];
            const uint8_t* raw = (good && e.off >= rq.start && e.off + e.rb <= rq.start + rq.len)
                                     ? (buf + (e.off - rq.start))
                                     : src_at(e);
            dequant_ent(e, raw);
            if (use_decode_cache && (k == rq.begin || d.ents[k - 1].global_r != e.global_r)) {
                d.decode_cache.insert(e.global_r, raw, e.rb);
            }
        }
        if (!good) {
            io_note_ = "O_DIRECT read of " + std::to_string(rq.len) + " B at " +
                       std::to_string(rq.start) + " returned " + std::to_string(res) +
                       "; those rows came from the mmap instead";
        }
    };

    // Submit wave `w` into buffer set `parity`; returns how many requests went to
    // the ring. When `wait_all` is true (single-wave decode/verify), fuse submit +
    // wait into 1 single io_uring_enter(filled, filled) syscall.
    auto submit_wave = [&](size_t w, uint32_t parity, bool wait_all) -> uint32_t {
        const size_t b = w * kIoWave;
        const uint32_t n = uint32_t(std::min<size_t>(kIoWave, nreq - b));
        wave_of[parity] = w;
        remaining[parity] = 0;
        std::fill(d.done.begin() + ptrdiff_t(parity * kIoWave),
                  d.done.begin() + ptrdiff_t((parity + 1) * kIoWave), uint8_t(0));
        uint32_t filled = 0;
        for (; filled < n; ++filled) {
            const Direct::Req& rq = d.reqs[b + filled];
            struct io_uring_sqe* sqe = d.ring.sqe_at(filled);
            if (sqe == nullptr) break;
            uint8_t* buf = d.bufs + (uint64_t(parity) * kIoWave + filled) * kIoBufBytes;
            sqe->opcode = IORING_OP_READ;
            sqe->fd = d.fds[rq.shard];
            sqe->off = rq.start;
            sqe->addr = uint64_t(reinterpret_cast<uintptr_t>(buf));
            sqe->len = rq.len;
            sqe->user_data = (uint64_t(parity) << 32) | filled;
        }
        for (uint32_t s = filled; s < n; ++s) mmap_req(d.reqs[b + s]);
        if (filled == 0) return 0;
        const int rc = d.ring.submit(filled, wait_all ? filled : 0u);
        if (rc < 0) {
            for (uint32_t s = 0; s < filled; ++s) mmap_req(d.reqs[b + s]);
            io_note_ = io_errno("io_uring_enter(submit)", -rc);
            return 0;
        }
        if (uint32_t(rc) < filled) {
            for (uint32_t s = uint32_t(rc); s < filled; ++s) mmap_req(d.reqs[b + s]);
            io_note_ = "io_uring_enter(submit) short submit";
        }
        remaining[parity] = uint32_t(rc);
        return uint32_t(rc);
    };

    // Broken ring (should never happen on a healthy kernel): serve everything from
    // wave `w_from` on through the mmap and stop using this backend. Re-dequantising
    // an already-served row is idempotent — same bytes, same arithmetic.
    auto abort_ring = [&](size_t w_from) {
        d.broken = true;
        for (uint32_t p = 0; p < kIoInFlight; ++p) remaining[p] = 0;
        for (size_t w = w_from; w < nwaves; ++w) {
            const size_t e = std::min(nreq, (w + 1) * kIoWave);
            for (size_t r = w * kIoWave; r < e; ++r) mmap_req(d.reqs[r]);
        }
    };

    auto drain_until = [&](uint32_t parity, size_t w, bool wait_all) {
        int starved = 0;
        while (remaining[parity] > 0) {
            struct io_uring_cqe cqe;
            if (d.ring.peek(cqe)) {
                d.ring.seen();
                const uint32_t p = uint32_t((cqe.user_data >> 32) % kIoInFlight);
                finish_req(p, uint32_t(cqe.user_data & 0xffffffffu), cqe.res);
                if (remaining[p] > 0) --remaining[p];
                starved = 0;
                continue;
            }
            // For single-wave fallback (e.g. signal interrupted fused submit+wait), wait for
            // all remaining completions in 1 call; for multi-wave prefill, batch up to 16
            // completions per enter() to cut syscall overhead while overlapping dequant.
            const uint32_t min_c = wait_all ? remaining[parity]
                                            : std::min<uint32_t>(remaining[parity], 16u);
            if (d.ring.enter(0, min_c) < 0 && ++starved > 8) {
                io_note_ = "io_uring completions stopped arriving; remaining rows taken from the mmap";
                abort_ring(w);
                return;
            }
        }
    };

    if (nwaves == 1) {
        // Single-wave decode/verify (nreq <= kIoWave): submit + wait in 1 syscall,
        // then reap all completed CQEs in userspace with 0 additional syscalls.
        const uint32_t filled = submit_wave(0, 0, /*wait_all=*/true);
        if (filled > 0) {
            drain_until(0, 0, /*wait_all=*/true);
        }
    } else {
        // Pipeline: kIoInFlight waves (kIoInFlight * kIoWave pages) are kept in the
        // ring, so this thread dequantises wave w while w+1..w+3 are still in flight.
        // Serialising I/O and dequant instead costs the dequant leg every wave.
        for (size_t i = 0; i < kIoInFlight && i < nwaves; ++i) {
            submit_wave(i, uint32_t(i % kIoInFlight), /*wait_all=*/false);
        }
        for (size_t w = 0; w < nwaves && !d.broken; ++w) {
            drain_until(uint32_t(w % kIoInFlight), w, /*wait_all=*/false);
            const size_t nw = w + kIoInFlight;
            if (nw < nwaves && !d.broken) {
                submit_wave(nw, uint32_t(nw % kIoInFlight), /*wait_all=*/false);
            }
        }
    }
#else
    (void)rows;
    (void)M;
    (void)dst_base;
#endif
}

void NgramRowGather::copy_h2d(rt::Device& d, void* dst, uint32_t M, rt::StreamHandle s,
                              uint32_t buf) {
    if (M > cfg_.max_M) throw std::runtime_error("ngram gather: M exceeds max_M");
    if (buf >= cfg_.n_buffers) throw std::runtime_error("ngram gather: buf index out of range");
    if (pinned_.host == nullptr) {
        throw std::runtime_error("ngram gather: staging is not pinned (open with a rt::Device)");
    }
    const float* src = staging_ + uint64_t(buf) * buf_floats_;
    d.memcpy_h2d(dst, src, uint64_t(M) * cfg_.heads * cfg_.row_values * 4, s);
}

} // namespace ember
