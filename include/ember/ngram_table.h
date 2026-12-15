// ember — PLE / n-gram table row gather (P1b-B, item 4; CPU side).
//
// The n-gram table is the one tensor that NEVER fits in VRAM (51.2 B params
// Flash / 20.5 B 35B, DESIGN §2.1): it stays in the GGUF mmap and is read
// 16 rows (~2.5 KB) per token from the NVMe page cache. This class is the
// CPU half of K6/PLE: given the row ids P1a's PleHasher produced (16 per
// token), it dequantises those rows into PINNED staging memory shaped
// [M][heads][row_values] fp32, ready for one H2D copy (zero-copy of the
// file-backed mmap itself is forbidden by DESIGN §4.1 — never
// hipHostRegister a file-backed mmap — so staging it is).
//
// Formats (DESIGN §3): Q8_0, Q5_1, Q4_0, IQ4_NL, BF16, F16, F8_E4M3. The
// decode is ember::dequantize_row itself (the bit-exact P0.2 oracle), so
// the gather's own bug surface is exactly the row arithmetic and the
// staging layout. F8_E4M3 tables ship a scalar side scale (converter
// `.scale` tensor); read_side_scale() finds it, or pass it explicitly.
//
// prefetch() issues madvise(MADV_WILLNEED) over the touched pages (the
// mmap belongs to GgufFile; madvise needs no fd); evict() issues
// MADV_DONTNEED over the same ranges — a per-file, no-root way to force
// cold reads for measurement (clean MAP_PRIVATE pages simply drop).
//
// P3d: for prefill-sized gathers (M >= 16) this class can bypass the page
// cache entirely — a raw-syscall `io_uring` ring issues 4 KiB/8 KiB-aligned
// `IORING_OP_READ`s under `O_DIRECT` into bounce buffers, deduplicating the
// 4 KiB pages shared by several rows of one wave, and dequantises the
// completed rows with the very same dequantize_row()/f8_lut_ arithmetic, so
// the output is bit-identical to the mmap path (measured max_abs == 0). The
// point is not less NVMe traffic (a 160 B row still costs a 4 KiB page) but
// latency at depth and, crucially, cache isolation: a 14–54 GiB PLE table
// read through mmap evicts the cold MoE experts that the same step needs.
// Everything is guarded by a runtime probe (open+O_DIRECT, a 4 KiB aligned
// pread of the table's first page, io_uring_setup) and any failure silently
// keeps the mmap path, so 9p/drvfs mounts under WSL2 and kernels without
// io_uring still work. EMBER_PLE_IO=mmap|uring|auto overrides the choice.
#pragma once

#include "ember/gguf.h"
#include "ember/quant.h"
#include "ember/runtime.h"
#include "ember/weight_source.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ember {

// PLE gather I/O backend. Auto picks io_uring O_DIRECT for prefill-sized
// gathers (M >= 16) once the direct probe on the shard file succeeded.
//
// Measured (2026-12-08, cold, 25.6 GB Flash-Next PLE table on ntfs3, median of
// 4 A/B reps): the ring costs 2.3–2.6 µs per 4 KiB page of wall time on ONE
// core, Ember's 8-thread mmap + WILLNEED path 2.2–2.4 µs on ~7.5 cores. So the
// ring is 2.7–2.9x faster at M = 16…32 (where the mmap path is still
// single-threaded), ties at M ≈ 1024…2048 and is ~13% slower at M = 4096,
// while using 6.7x less CPU and inserting nothing into the page cache.
// 2.4 µs/page is this drive's / kernel's random-4 KiB ceiling; both backends
// sit on it. See the report in build-p1c/ngram_io/.
enum class NgramIo : uint8_t {
    Auto = 0,
    Mmap = 1,
    Uring = 2,
};

struct NgramGatherConfig {
    uint32_t row_values = 160; // values per row (ple head_dim: 160 Flash / 128 35B)
    uint32_t heads = 16;       // rows per token (PleHasher::rows_per_token())
    uint32_t max_M = 16;       // tokens per gather (staging capacity per buffer)
    float    f8_scale = 1.0f;  // F8_E4M3 scalar side scale
    uint32_t n_buffers = 1;    // >1 enables double-buffered staging for overlapped prefill

    // PLE I/O backend (P3d). Auto = io_uring `O_DIRECT` page fetch for prefill
    // batches (M >= 16) when the shard file can be opened direct, else the
    // existing mmap + madvise path. Env var EMBER_PLE_IO=mmap|uring|auto
    // overrides Auto; these fields override the env (tests want determinism).
    // `file_path` / `file_offset` default to view.shard_path / view.file_offset.
    NgramIo  io = NgramIo::Auto;
    const char* file_path = nullptr; // override: shard file that holds the table
    uint64_t    file_offset = 0;     // override: absolute byte offset of row 0
};

class NgramRowGather {
public:
    // `view` is the zero-copy tensor view from GgufFile::tensor_view (the
    // GgufFile must outlive the gather). `dev` (optional) makes the staging
    // pinned host memory for the H2D copy; without it the staging is plain
    // host memory (the CPU tests). When `dev` is given it must outlive the
    // gather (the pinned staging is freed through it).
    static std::unique_ptr<NgramRowGather> open(const TensorView& view,
                                                const NgramGatherConfig& cfg,
                                                rt::Device* dev = nullptr);
    // Open multi-shard FITQ n-gram table views (int8row / packedrow) in shard index order.
    static std::unique_ptr<NgramRowGather> open_fitq(const std::vector<WeightView>& shards,
                                                     const NgramGatherConfig& cfg,
                                                     rt::Device* dev = nullptr);
    // Open an external sharded raw n-gram directory (containing ple_ngram_meta.json +
    // ple_ngram_shard_*.bin, e.g. BF16 or FP8 E4M3) or a direct path to ple_ngram_meta.json.
    static std::unique_ptr<NgramRowGather> open_raw_shards(const std::string& meta_or_dir_path,
                                                           const NgramGatherConfig& cfg,
                                                           rt::Device* dev = nullptr);
    ~NgramRowGather();
    NgramRowGather(const NgramRowGather&) = delete;
    NgramRowGather& operator=(const NgramRowGather&) = delete;

    GgmlType  type() const { return type_; }
    uint32_t  row_values() const { return cfg_.row_values; }
    uint32_t  heads() const { return cfg_.heads; }
    uint64_t  n_rows() const { return n_rows_; }
    uint64_t  row_bytes() const { return row_bytes_; }

    // -- I/O backend ---------------------------------------------------------
    // Backend the last gather() actually used (0 = mmap + madvise, 1 = io_uring
    // O_DIRECT page fetch). Before the first gather() this reports the mode the
    // next gather would use for M >= 16 (i.e. whether the direct path opened).
    int io_backend() const { return io_backend_; }
    // Why the direct path is unavailable / was not used; empty when it is fine.
    const char* io_backend_note() const { return io_note_.c_str(); }
    // 4 KiB-aligned page reads issued by the io_uring path (0 for mmap); lets a
    // test prove the direct path really ran instead of silently falling back.
    uint64_t io_pages_fetched() const { return pages_fetched_; }

    // madvise(WILLNEED) over the pages of rows[M][heads] — issue one
    // layer ahead of the gather so readahead overlaps other work.
    void prefetch(const int64_t* rows, uint32_t M) const;

    // Dequantise rows[M][heads] into staging buffer `buf`: [M][heads][row_values] fp32.
    // M must be <= cfg.max_M and buf < cfg.n_buffers. Throws on an out-of-range row id.
    void gather(const int64_t* rows, uint32_t M, uint32_t buf = 0);

    // Staging pointer ([max_M][heads][row_values] fp32 for buffer `buf`; the first
    // M*heads*row_values values are valid after gather()).
    const float* staging(uint32_t buf = 0) const {
        return staging_ + uint64_t(buf) * buf_floats_;
    }

    // One H2D of the gathered region from staging buffer `buf` into a device buffer
    // (pinned staging makes this a DMA). dst must hold M*heads*row_values floats.
    void copy_h2d(rt::Device& d, void* dst, uint32_t M, rt::StreamHandle s = nullptr,
                  uint32_t buf = 0);

    // MADV_DONTNEED over the pages of rows[M][heads]: cold-read helper for
    // measurement only (drops the table's own clean pages, nothing else).
    void evict(const int64_t* rows, uint32_t M) const;

    // The converter's fp32 `<name>.scale` side tensor for F8 tables
    // ("per_layer_token_embd.scale"); absent -> std::nullopt.
    static std::optional<float> read_side_scale(const GgufFile& file,
                                                const std::string& tensor_name);

private:
    struct FitqShard {
        WeightCodec codec = WeightCodec::FitqInt8Row;
        bool        raw_ggml = false;
        int         row_code = -1;
        uint64_t    row_start = 0;
        uint64_t    n_rows = 0;
        uint64_t    row_bytes = 0;
        float       unit = 1.0f;
        const uint8_t*  data = nullptr;
        const uint16_t* scales = nullptr; // F16 scales per row
        uint64_t    nbytes = 0;
        uint64_t    data_file_offset = 0;
        const char* file_path = nullptr;
    };

    struct OwnedMmap {
        void*       base = nullptr;
        size_t      size = 0;
        int         fd = -1;
        std::string path;
    };

    NgramRowGather(const TensorView& view, const NgramGatherConfig& cfg, rt::Device* dev);
    NgramRowGather(const std::vector<WeightView>& shards, const NgramGatherConfig& cfg, rt::Device* dev);
    NgramRowGather(const std::string& meta_or_dir_path, const NgramGatherConfig& cfg, rt::Device* dev);

    void init_staging_and_io();
    void locate_row(uint64_t r, const FitqShard** sh, uint64_t* local_r) const;
    const uint8_t* row_ptr(uint64_t r, uint64_t* rb_out = nullptr) const {
        if (shards_.empty()) {
            if (rb_out) *rb_out = row_bytes_;
            return view_.data + r * row_bytes_;
        }
        const FitqShard* sh = nullptr;
        uint64_t lr = 0;
        locate_row(r, &sh, &lr);
        if (rb_out) *rb_out = sh->row_bytes;
        return sh->data + lr * sh->row_bytes;
    }
    void advise_row(uint64_t r, int advice, bool include_scales) const;
    void advise_range(const int64_t* rows, uint32_t M, int advice) const;
    void record_decode_reclaim(const int64_t* rows, uint32_t M);

    void gather_range(const int64_t* rows, uint32_t m0, uint32_t m1, float* dst_base) const;
    // One row's packed bytes -> row_values fp32. Shared by both backends so the
    // mmap and io_uring paths cannot drift apart.
    void dequant_row(uint64_t r, const uint8_t* src, float* dst) const;

    // io_uring + O_DIRECT page fetch for prefill batches: exact same dequant as
    // gather_range(), so the staging bytes are bit-identical to the mmap path.
    void gather_direct(const int64_t* rows, uint32_t M, float* dst_base);
    void open_direct(); // probe + ring setup; falls back to mmap on any failure

    struct Pool;
    struct Direct;

    TensorView view_{};
    std::vector<FitqShard> shards_;
    std::vector<OwnedMmap> owned_mmaps_;
    uint64_t total_bytes_ = 0;
    NgramGatherConfig cfg_;
    GgmlType type_ = GgmlType::F32;
    uint64_t n_rows_ = 0;
    uint64_t row_bytes_ = 0;
    float* staging_ = nullptr;
    uint64_t buf_floats_ = 0;
    uint64_t staging_floats_ = 0;
    float f8_lut_[256]{};
    std::vector<float> plain_;         // backing when dev == nullptr
    rt::Device* dev_ = nullptr;        // owner of pinned_ (must outlive *this)
    rt::HostBuffer pinned_{};           // backing when dev != nullptr
    std::unique_ptr<Pool> pool_;       // lazily created for M >= 64 (<= 8 threads)
    std::unique_ptr<Direct> direct_;   // io_uring O_DIRECT backend (null = mmap only)
    NgramIo io_mode_ = NgramIo::Auto;  // resolved from cfg_ / EMBER_PLE_IO at open
    std::string io_note_;
    mutable int io_backend_ = 0;       // 0 mmap / 1 uring, as used by the last gather
    mutable uint64_t pages_fetched_ = 0;

    // Bounded FIFO ring for decode-sized mmap gathers (M < 8) on >= 16 GiB tables:
    // keeps up to kDecodeReclaimMaxTokens tokens (~32,768 rows = ~128 MiB) warm while
    // reclaiming evicted older data pages via MADV_PAGEOUT / MADV_DONTNEED.
    static constexpr uint32_t kDecodeReclaimMaxTokens = 2048;
    std::vector<uint64_t> decode_reclaim_ring_;
    size_t decode_reclaim_head_ = 0;
    size_t decode_reclaim_count_ = 0;
};

} // namespace ember
