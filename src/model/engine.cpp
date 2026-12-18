// ember — Phase-1 end-to-end resident decode engine (DESIGN §2.1, §4, §5, §7).
#include "engine_internal.h"
#include "ember/fitq.h"
#include "ember/spec_sample.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <sys/resource.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>

namespace ember {

namespace {

uint64_t mix_seed(uint64_t a, uint64_t b, uint64_t c) {
    uint64_t x = a ^ (b * 0x9E3779B97F4A7C15ull) ^ (c * 0xBF58476D1CE4E5B9ull);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return x ? x : 1ull;
}

constexpr size_t align256(size_t x) { return (x + 255u) & ~size_t(255u); }

uint64_t read_live_mem_available_bytes() {
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return 0ull;
    uint64_t avail_kb = 0ull;
    char line[256];
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "MemAvailable:", 13) == 0) {
            unsigned long long kb = 0;
            if (std::sscanf(line + 13, "%llu", &kb) == 1) {
                avail_kb = uint64_t(kb);
            }
            break;
        }
    }
    std::fclose(f);
    return avail_kb * 1024ull;
}

uint64_t read_live_mem_total_bytes() {
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return 0ull;
    uint64_t total_kb = 0ull;
    char line[256];
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "MemTotal:", 9) == 0) {
            unsigned long long kb = 0;
            if (std::sscanf(line + 9, "%llu", &kb) == 1) {
                total_kb = uint64_t(kb);
            }
            break;
        }
    }
    std::fclose(f);
    return total_kb * 1024ull;
}

// Single fixed pinned+device parameter block transferred once per decode_step.
struct StepMetaBlock {
    uint32_t           batch_slots[16]{};
    uint8_t            batch_flags[16]{};
    uint8_t            pad0[48]{};
    kern::SampleParams sample_params[16]{};
    kern::QsaTokMeta   qsa_tok_meta[16]{};
};
static_assert(sizeof(StepMetaBlock) <= 2048);

// Fixed pinned+device parameter block for capture-safe MTP verify + GDN commit.
struct VerifyMetaBlock {
    kern::GdnVerifySpan gdn_spans[16]{};
    kern::PleVerifySpan ple_spans[16]{};
    kern::QsaVerifySpan qsa_spans[16]{};
    kern::QsaTokMeta    qsa_tok_meta[16]{};
    kern::SampleParams  sample_params[16]{};
};
static_assert(sizeof(VerifyMetaBlock) <= 4096);

// Fixed pinned+device parameter block for kern::sample_sparse_dist (stochastic MTP draft and
// verify rows): one H2D per draft step / verify, capture-safe at a fixed device address.
struct SpecDistMetaBlock {
    kern::SampleParams       params[16]{};
    kern::SparseDistRowMeta  rows[16]{};
};
static_assert(sizeof(SpecDistMetaBlock) <= 2048);

// Fixed pinned+device parameter block for the chained MTP draft graph (all draft steps of a
// round in one captured graph): per-step QSA token metadata and, for stochastic rounds, the
// per-step per-slot uniforms the on-device draft pick consumes. One H2D per round.
constexpr uint32_t kMtpChainMaxSteps = 5u; // == the largest accepted cfg.mtp_max_draft
struct MtpChainMetaBlock {
    kern::QsaTokMeta tok_meta[kMtpChainMaxSteps][16]{};
    double           u01[kMtpChainMaxSteps][16]{};
};
static_assert(sizeof(MtpChainMetaBlock) <= 8192);

// Phase 6A: On-disk `.embkv` turn-boundary snapshot binary header (144 bytes).
constexpr char     kEmbKvMagic[8] = {'E', 'M', 'B', 'K', 'V', '0', '0', '1'};
constexpr uint32_t kEmbKvVersion = 2u; // v2: model_fingerprint folds sampled weight bytes

struct EmbKvHeader {
    char     magic[8]{};
    uint32_t version = 0;
    uint32_t flags = 0; // bit 0: has_mtp, bit 1: has_dflash2 (mutually exclusive)
    uint64_t model_fingerprint = 0;
    uint32_t kv_type = 0;
    uint32_t vocab = 0;
    uint64_t pos = 0;
    uint64_t slot_steps = 0;
    int64_t  rope_delta = 0;
    int32_t  open_blk_pos[3]{};
    uint8_t  open_blk_valid = 0;
    uint8_t  mtp_open_blk_valid = 0;
    uint8_t  pad0[2]{};
    int32_t  mtp_open_blk_pos[3]{};
    uint32_t n_ple_hist = 0;
    uint64_t slot_state_bytes = 0;
    uint64_t kv_page_bytes = 0;
    uint32_t n_kv_pages = 0;
    uint32_t n_mtp_kv_pages = 0;
    uint64_t mtp_slot_state_bytes = 0;
    uint64_t mtp_kv_page_bytes = 0;
    uint32_t mtp_last_hidden_floats = 0;
    uint32_t reserved0 = 0;
    uint64_t mm_hash = 0; // image content hash of the prefix (0 = text-only; was reserved1)
};
static_assert(sizeof(EmbKvHeader) == 144, "EmbKvHeader layout");

inline void write_exact(FILE* f, const void* src, size_t nbytes, const std::string& path) {
    if (nbytes == 0u) return;
    if (std::fwrite(src, 1, nbytes, f) != nbytes) {
        throw std::runtime_error("embkv: short write to " + path);
    }
}

inline void read_exact(FILE* f, void* dst, size_t nbytes, const std::string& path) {
    if (nbytes == 0u) return;
    if (std::fread(dst, 1, nbytes, f) != nbytes) {
        throw std::runtime_error("embkv: short read from " + path);
    }
}

// Unique temp name per writer (process + call), so a background I/O thread and the GPU
// thread never collide on the same `.tmp` file.
inline std::string embkv_tmp_path(const std::string& path) {
    static std::atomic<uint64_t> seq{0};
    return path + ".tmp." + std::to_string(::getpid()) + "." +
           std::to_string(seq.fetch_add(1u, std::memory_order_relaxed));
}

// Multimodal chunk context for prefill_impl (Concurrency Phase 2): the chunk's slice of a
// precomputed whole-prompt 3-D M-RoPE schedule, and where it starts in the prompt.
struct MmChunkCtx {
    const int32_t* pos_thw = nullptr;   // [T][3] for this chunk
    size_t         tok_base = 0;        // index of the chunk's first token in the prompt
    uint64_t       prompt_end_pos = 0;  // total prompt end position (base_pos + full_prompt_len)
    int64_t        rope_delta_after = 0;
    bool           final_chunk = true;
};

using detail::dequant_loaded_embd_row;

} // namespace

struct Engine::Impl {
    EngineConfig cfg;
    std::unique_ptr<WeightSource> weight_src;
    bool weights_gdn_v_grouped = false;
    ModelSpec spec;
    Catalog catalog;
    std::unique_ptr<rt::Device> dev;
    rt::StreamHandle stream = nullptr;
    std::unique_ptr<EventSplitSyncBackend> sync;
    detail::LoadedWeights weights;

    std::unique_ptr<VramArena> arena;
    std::unique_ptr<TokenPool> pool;
    std::unique_ptr<SlotStates> states;
    kern::QsaPoolView pool_view{};

    std::vector<std::unique_ptr<PleHasher>> ple_hashers;
    std::unique_ptr<GgufFile> ext_ngram_gguf;
    std::unique_ptr<NgramRowGather> ngram_gather;
    std::vector<int64_t> ple_rows_host;

    std::unique_ptr<NgramRowGather> open_ngram_gather(NgramGatherConfig gcfg, bool log_ext = false) {
        if (!cfg.ngram_table_path.empty()) {
            std::error_code ec;
            const bool is_dir = std::filesystem::is_directory(cfg.ngram_table_path, ec);
            const bool is_json = cfg.ngram_table_path.size() >= 5 &&
                cfg.ngram_table_path.compare(cfg.ngram_table_path.size() - 5, 5, ".json") == 0;
            std::unique_ptr<NgramRowGather> g;
            if (is_dir || is_json) {
                g = NgramRowGather::open_raw_shards(cfg.ngram_table_path, gcfg, dev.get());
            } else {
                if (!ext_ngram_gguf) {
                    ext_ngram_gguf = std::make_unique<GgufFile>(GgufFile::open(cfg.ngram_table_path));
                }
                const GgufTensorInfo* ple_info = ext_ngram_gguf->find_tensor("per_layer_token_embd.weight");
                if (!ple_info) {
                    throw std::runtime_error("engine: external --ngram-table GGUF missing per_layer_token_embd.weight: " +
                                             cfg.ngram_table_path);
                }
                const auto f8s = NgramRowGather::read_side_scale(*ext_ngram_gguf, "per_layer_token_embd.weight");
                if (f8s) gcfg.f8_scale = *f8s;
                g = NgramRowGather::open(ext_ngram_gguf->tensor_view(*ple_info), gcfg, dev.get());
            }
            if (log_ext) {
                std::fprintf(stderr,
                             "[ember] external PLE n-gram table: %s (type=%s rows=%llu row_bytes=%llu)\n",
                             cfg.ngram_table_path.c_str(),
                             ggml_type_info(g->type()).name,
                             (unsigned long long)g->n_rows(),
                             (unsigned long long)g->row_bytes());
            }
            return g;
        }
        if (weight_src->kind() == ContainerKind::Fitq) {
            const auto shards = weight_src->ngram_table_shards();
            if (shards.empty()) {
                throw std::runtime_error("engine: missing FITQ PLE n-gram table shards");
            }
            return NgramRowGather::open_fitq(shards, gcfg, dev.get());
        }
        const GgufFile* gptr = weight_src->as_gguf();
        const GgufTensorInfo* ple_info = gptr->find_tensor("per_layer_token_embd.weight");
        if (!ple_info) {
            throw std::runtime_error("engine: missing per_layer_token_embd.weight");
        }
        const auto f8s = NgramRowGather::read_side_scale(*gptr, "per_layer_token_embd.weight");
        if (f8s) gcfg.f8_scale = *f8s;
        return NgramRowGather::open(gptr->tensor_view(*ple_info), gcfg, dev.get());
    }

    std::vector<uint64_t> slot_steps;
    std::vector<int64_t>  slot_rope_delta;
    std::vector<std::array<int32_t, 3>> slot_open_blk_pos;
    std::vector<uint8_t>  slot_open_blk_valid;
    std::vector<std::array<int32_t, 3>> mtp_open_blk_pos;
    std::vector<uint8_t>  mtp_open_blk_valid;
    // Lossless 4-gram suffix-lookup history & index per slot (used in greedy speculative_step).
    std::vector<std::vector<int32_t>> slot_tok_history;
    std::vector<std::unordered_map<uint64_t, uint32_t>> slot_ngram_index;
    std::vector<rt::DeviceBuffer> scratch_bufs;

    static inline uint64_t hash_4gram(int32_t t0, int32_t t1, int32_t t2, int32_t t3) {
        uint64_t h = uint64_t(uint32_t(t0)) * 0x9E3779B97F4A7C15ull;
        h ^= uint64_t(uint32_t(t1)) * 0xBF58476D1CE4E5B9ull + (h << 6) + (h >> 2);
        h ^= uint64_t(uint32_t(t2)) * 0x94D049BB133111EBull + (h << 6) + (h >> 2);
        h ^= uint64_t(uint32_t(t3)) * 0xD6E8FEB86659FD93ull + (h << 6) + (h >> 2);
        return h;
    }

    void record_slot_token(uint32_t slot, int32_t tok) {
        auto& hist = slot_tok_history[slot];
        hist.push_back(tok);
        const size_t n = hist.size();
        if (n >= 4u) {
            const uint64_t key = hash_4gram(hist[n - 4u], hist[n - 3u], hist[n - 2u], hist[n - 1u]);
            slot_ngram_index[slot][key] = uint32_t(n - 1u);
        }
    }

    uint32_t lookup_suffix_draft(uint32_t slot, int32_t cur_tok, uint32_t max_d,
                                 std::vector<int32_t>& out_drafts) const {
        out_drafts.clear();
        if (max_d == 0u) return 0u;
        const auto& hist = slot_tok_history[slot];
        const size_t n = hist.size();
        if (n < 4u) return 0u;
        const int32_t q0 = hist[n - 3u];
        const int32_t q1 = hist[n - 2u];
        const int32_t q2 = hist[n - 1u];
        const int32_t q3 = cur_tok;
        const auto& idx = slot_ngram_index[slot];
        const auto it = idx.find(hash_4gram(q0, q1, q2, q3));
        if (it == idx.end()) return 0u;
        const size_t p = size_t(it->second);
        if (p < 3u || p + 1u >= n) return 0u;
        if (hist[p - 3u] != q0 || hist[p - 2u] != q1 || hist[p - 1u] != q2 || hist[p] != q3) {
            return 0u;
        }
        const uint32_t avail = uint32_t(std::min<size_t>(max_d, n - (p + 1u)));
        out_drafts.reserve(avail);
        for (uint32_t i = 0u; i < avail; ++i) {
            out_drafts.push_back(hist[p + 1u + i]);
        }
        return avail;
    }

    rt::HostBuffer h_embd{};
    std::vector<float> tmp_embd_row;

    // Concurrency Phase 2: reusable double-buffered PINNED staging for slot snapshot / state
    // transfers, so GPU<->host copies run at DMA speed (pageable hipMemcpy stages through a
    // driver bounce buffer and blocks per call). Allocated lazily on first use.
    struct StageSeg {
        uint8_t*       host = nullptr;
        const uint8_t* dev_src = nullptr; // D2H source
        uint8_t*       dev_dst = nullptr; // H2D destination
        const uint8_t* host_src = nullptr;
        uint64_t       bytes = 0;
    };
    mutable rt::HostBuffer   snap_stage[2]{};
    mutable rt::EventHandle  snap_stage_ev[2]{nullptr, nullptr};
    mutable uint64_t         snap_stage_chunk = 0;

    float* d_S = nullptr;
    float* d_norm_s = nullptr;
    float* d_hc_t = nullptr;
    float* d_mix = nullptr;
    float* d_inj = nullptr;
    float* d_y = nullptr;

    float* d_ple_e = nullptr;
    float* d_ple_key = nullptr;
    float* d_ple_val = nullptr;
    float* d_ple_gv = nullptr;
    float* d_ple_nconv = nullptr;
    float* d_ple_out = nullptr;

    float* d_gdn_qkv = nullptr;
    float* d_gdn_z = nullptr;
    float* d_gdn_a = nullptr;
    float* d_gdn_b = nullptr;
    float* d_gdn_oraw = nullptr;
    float* d_gdn_o = nullptr;

    float* d_qsa_qg = nullptr;
    float* d_qsa_k = nullptr;
    float* d_qsa_v = nullptr;
    float* d_qsa_idx = nullptr;
    float*   d_qsa_out = nullptr;
    float*   d_qsa_idx_q = nullptr;
    float*   d_qsa_idx_k = nullptr;
    void*    d_qsa_ws = nullptr;
    size_t   qsa_ws_bytes = 0;

    // Decode FITQ A8 & shared-expert scratch
    float*   d_fitq_xt = nullptr;
    int8_t*  d_fitq_aq = nullptr;
    float*   d_fitq_amax = nullptr;
    int32_t* d_fitq_asum = nullptr;
    uint32_t fitq_max_K = 0;
    float*   d_shexp_g = nullptr;
    float*   d_shexp_u = nullptr;
    float*   d_shexp_yd = nullptr;

    float*   d_router_logits = nullptr;
    int32_t* d_moe_ids = nullptr;
    float*   d_moe_weights = nullptr;
    void*    d_moe_ws = nullptr;
    size_t   moe_ws_bytes = 0;

    int32_t*  d_slot_seen = nullptr;
    int32_t*  d_batch_seen = nullptr;
    uint32_t* d_batch_slots = nullptr;
    uint8_t*  d_batch_flags = nullptr;

    float*              d_logits = nullptr;
    float*              d_sample_ws = nullptr;
    kern::SampleParams* d_sample_params = nullptr;
    int32_t*            d_out_tokens = nullptr;
    rt::HostBuffer      h_out_tokens{};

    rt::HostBuffer      h_step_meta{};
    uint8_t*            d_step_meta = nullptr;
    kern::QsaTokMeta*   d_qsa_tok_meta = nullptr;

    struct DecodeGraphKey {
        uint32_t M = 0;
        bool     is_sparse = false;
        uint32_t block_bucket = 0;
        bool     has_ple = false;
        uint8_t  screen_mode = 0; // 0 = off, 1 = greedy top_k=1, 2 = top_k=24

        bool operator==(const DecodeGraphKey& o) const {
            return M == o.M && is_sparse == o.is_sparse &&
                   block_bucket == o.block_bucket && has_ple == o.has_ple &&
                   screen_mode == o.screen_mode;
        }
    };
    struct DecodeGraphEntry {
        DecodeGraphKey      key;
        rt::GraphExecHandle exec = nullptr;
        uint64_t            last_used = 0;
    };
    // 16 decode graphs: max_slots <= 4 active batch sizes x dense/sparse/buckets without
    // hoarding dozens of full-model ROCm hipGraphExec_t command buffers in VRAM.
    static constexpr size_t       kMaxGraphCache = 16;
    std::vector<DecodeGraphEntry> graph_cache;
    uint64_t                      graph_use_seq = 0;

    // Per-layer hipGraph fragment cache for Phase 4 hybrid decode & MTP verify.
    // Captures Pre-MoE (+ previous hc_post + router), GPU MoE, and Tail (HC_final + lm_head + sample)
    // as separate graph fragments so CPU cold-expert overlap runs cleanly between fragments
    // while eliminating ~500-650 individual HIP kernel launches per token.
    struct HybridFragKey {
        uint8_t  mode = 0;         // 0=dec_pre, 1=dec_moe, 2=dec_tail, 3=ver_pre, 4=ver_moe, 5=ver_tail
        uint32_t layer = 0;
        uint32_t B = 0;
        uint32_t M = 0;
        bool     is_sparse = false;
        uint32_t block_bucket = 0;
        uint8_t  sample_mode = 0;
        bool     has_ple = false;

        bool operator==(const HybridFragKey& o) const {
            return mode == o.mode && layer == o.layer && B == o.B && M == o.M &&
                   is_sparse == o.is_sparse && block_bucket == o.block_bucket &&
                   sample_mode == o.sample_mode && has_ple == o.has_ple;
        }
    };
    struct HybridFragKeyHash {
        size_t operator()(const HybridFragKey& k) const noexcept {
            uint64_t h = uint64_t(k.mode) | (uint64_t(k.layer) << 8) | (uint64_t(k.B) << 24) |
                         (uint64_t(k.M) << 32) | (uint64_t(k.is_sparse ? 1u : 0u) << 40) |
                         (uint64_t(k.sample_mode) << 41) | (uint64_t(k.has_ple ? 1u : 0u) << 45);
            h ^= uint64_t(k.block_bucket) * 0x9E3779B97F4A7C15ull;
            h ^= h >> 30;
            h *= 0xBF58476D1CE4E5B9ull;
            h ^= h >> 27;
            return size_t(h);
        }
    };
    struct HybridFragEntry {
        rt::GraphExecHandle exec = nullptr;
        uint64_t            last_used = 0;
    };
    // Cap hybrid fragment cache (~16 full-model layer sets) so c=1/c=2/c=4 + adaptive
    // DFlash2 transitions do not thrash hipGraph captures while still bounding VRAM.
    static constexpr size_t kMaxHybridFrags = 1024;
    std::unordered_map<HybridFragKey, HybridFragEntry, HybridFragKeyHash> hybrid_frag_cache;
    uint64_t                                                              hybrid_frag_seq = 0;
    uint64_t                                                              graph_capture_count = 0;

    static bool hybrid_graph_enabled() {
        static const bool en = []() {
            const char* e = std::getenv("EMBER_HYBRID_GRAPH");
            return !(e && std::strcmp(e, "0") == 0);
        }();
        return en;
    }

    template <typename Fn>
    void run_hybrid_frag(const HybridFragKey& key, Fn&& emit_fn) {
        auto it = hybrid_frag_cache.find(key);
        if (it != hybrid_frag_cache.end()) {
            it->second.last_used = ++hybrid_frag_seq;
            dev->launch_graph(it->second.exec, stream);
            return;
        }
        rt::GraphHandle g = nullptr;
        rt::GraphExecHandle exec = nullptr;
        bool capturing = false;
        try {
            dev->begin_capture(stream);
            capturing = true;
            emit_fn();
            g = dev->end_capture(stream);
            capturing = false;
            exec = dev->instantiate_graph(g);
            ++graph_capture_count;
            dev->destroy_graph(g);
            g = nullptr;
        } catch (...) {
            if (capturing) {
                try {
                    rt::GraphHandle ab = dev->end_capture(stream);
                    if (ab) dev->destroy_graph(ab);
                } catch (...) {
                }
            }
            if (g) {
                try {
                    dev->destroy_graph(g);
                } catch (...) {
                }
            }
            throw;
        }
        const size_t max_frags =
            std::max<size_t>(kMaxHybridFrags, std::min<size_t>(2048u, size_t(spec.n_layers) * 32u));
        if (hybrid_frag_cache.size() >= max_frags) {
            auto victim = hybrid_frag_cache.begin();
            for (auto vit = hybrid_frag_cache.begin(); vit != hybrid_frag_cache.end(); ++vit) {
                if (vit->second.last_used < victim->second.last_used) victim = vit;
            }
            if (victim->second.exec) {
                dev->destroy_graph_exec(victim->second.exec);
            }
            hybrid_frag_cache.erase(victim);
        }
        hybrid_frag_cache.emplace(key, HybridFragEntry{exec, ++hybrid_frag_seq});
        dev->launch_graph(exec, stream);
    }

    // Lazily allocated Phase-2 prefill scratch (0 extra VRAM for decode-only callers).
    // Disjoint per-subblock buffers (PLE / GDN / QSA / MoE) share one aliased `d_union`.
    struct PrefillScratch {
        bool ready = false;
        bool elastic_enabled = false;
        uint64_t estimated_vram_bytes = 0ull;
        uint64_t alloc_cushion_bytes = 0ull;
        uint64_t vram_ceiling_bytes = 0ull;
        uint32_t cap_W = 0;
        std::vector<rt::DeviceBuffer> bufs;
        rt::HostBuffer h_embd[2]{};
        std::unique_ptr<NgramRowGather> ngram_gather;
        std::vector<int64_t> ple_rows_host;

        float* d_S = nullptr;
        float* d_norm_s = nullptr;
        float* d_hc_t = nullptr;
        float* d_mix = nullptr;
        float* d_inj = nullptr;
        float* d_y = nullptr;
        float* d_y_cold_wave = nullptr;
        float* d_ple_e = nullptr;
        int32_t* d_pos_thw = nullptr; // [cap_W][3] for multimodal 3-D M-RoPE

        float*   d_fitq_xt = nullptr;
        int8_t*  d_fitq_aq = nullptr;
        float*   d_fitq_amax = nullptr;
        int32_t* d_fitq_asum = nullptr;
        uint32_t fitq_max_K = 0;
        float*   d_shexp_g = nullptr;
        float*   d_shexp_u = nullptr;
        float*   d_shexp_yd = nullptr;

        uint8_t* d_union = nullptr;
        size_t   union_bytes = 0;

        // PLE union slice
        size_t ple_key_off = 0;
        size_t ple_val_off = 0;
        size_t ple_gv_off = 0;
        size_t ple_nconv_off = 0;
        size_t ple_out_off = 0;

        // GDN union slice
        size_t gdn_qkv_off = 0;
        size_t gdn_z_off = 0;
        size_t gdn_a_off = 0;
        size_t gdn_b_off = 0;
        size_t gdn_o_off = 0;
        size_t gdn_ws_off = 0;
        size_t gdn_ws_bytes = 0;

        // QSA union slice
        size_t qsa_qg_off = 0;
        size_t qsa_k_off = 0;
        size_t qsa_v_off = 0;
        size_t qsa_idx_q_off = 0;
        size_t qsa_idx_k_off = 0;
        size_t qsa_idx_off = 0;
        size_t qsa_out_off = 0;
        size_t qsa_ws_off = 0;
        size_t qsa_ws_bytes = 0;

        // MoE union slice
        size_t moe_logits_off = 0;
        size_t moe_ids_off = 0;
        size_t moe_weights_off = 0;
        size_t moe_ws_off = 0;
        size_t moe_ws_bytes = 0;

        // MTP prefill single-stream embedding buffer [cap_W][H] (only when mtp.enabled)
        rt::HostBuffer h_mtp_emb[2]{};
        float* d_mtp_emb = nullptr;

        // DFlash2 prefill tap & context KV materialization buffers (only when dflash.enabled)
        float*   d_df_tap = nullptr;      // [cap_W, T_tap * H]
        float*   d_df_ctx_fc = nullptr;   // [cap_W, H]
        float*   d_df_ctx_h = nullptr;    // [cap_W, H]
        float*   d_df_ctx_k = nullptr;    // [cap_W, kv_dim]
        float*   d_df_ctx_v = nullptr;    // [cap_W, kv_dim]
        float*   d_df_fitq_xt = nullptr;  // [cap_W, df_fitq_max_K] (when FITQ drafter)
        int8_t*  d_df_fitq_aq = nullptr;  // [cap_W, df_fitq_max_K]
        float*   d_df_fitq_amax = nullptr;
        int32_t* d_df_fitq_asum = nullptr;

        // Phase 4: Double-buffered cold-expert staging for hybrid layer-major prefill
        static constexpr uint32_t kStageB = 48;
        bool hybrid_ready = false;
        rt::DeviceBuffer stage_dev[2]{};
        rt::HostBuffer   stage_host[2]{};
        rt::DeviceBuffer stage_slots_dev[2]{};
        rt::HostBuffer   stage_slots_host[2]{};
        rt::HostBuffer   h_pf_ids{};
        rt::EventHandle  ev_stage_ready[2]{nullptr, nullptr};
        rt::EventHandle  ev_stage_consumed[2]{nullptr, nullptr};
        rt::EventHandle  ev_ple_consumed[2]{nullptr, nullptr};
        rt::EventHandle  ev_layer_h2d_done[2]{nullptr, nullptr};
        // Double-buffered d_S + dedicated copy stream for overlapping lm_S H2D/D2H with Pass A
        float*           d_S_alt = nullptr;
        uint16_t*        d_S_bf16 = nullptr;
        uint32_t         d_S_bf16_W = 0;
        rt::StreamHandle lm_copy_stream = nullptr;
        rt::EventHandle  ev_s_h2d_ready[2]{nullptr, nullptr};
        rt::EventHandle  ev_s_d2h_start[2]{nullptr, nullptr};
        rt::EventHandle  ev_s_d2h_done[2]{nullptr, nullptr};
        rt::EventHandle  ev_passb_done{nullptr};

        // Cached host activation staging for macro-window layer-major hybrid prefill
        struct LmHostBuf {
            rt::HostBuffer       pinned{};
            std::vector<uint8_t> fallback;
            void*                ptr = nullptr;
            void release(rt::Device* d) {
                if (pinned.host && d) d->free_host(pinned);
                pinned = rt::HostBuffer{};
                std::vector<uint8_t>().swap(fallback);
                ptr = nullptr;
            }
            void alloc(rt::Device* d, size_t bytes, const char* name, bool allow_fallback = true) {
                release(d);
                try {
                    pinned = d->alloc_host(bytes, name);
                    ptr = pinned.host;
                } catch (...) {
                    if (allow_fallback) {
                        fallback.resize(bytes);
                        ptr = fallback.data();
                    }
                }
            }
        };
        size_t    lm_cap_N = 0;
        size_t    lm_elem_bytes = 0;
        LmHostBuf lm_S{}, lm_inj{}, lm_mix{}, lm_y{}, lm_ids{}, lm_wts{};
        rt::DeviceBuffer d_lm_ids{}, d_lm_wts{};
        // Ping-pong full-layer pinned wave staging (up to 2 banks) so pack_bg(il) packs
        // Layer il without waiting for Layer il-1's Pass B H2D to finish.
        LmHostBuf lm_wave_stage[2]{}, lm_wave_slots[2]{};
        uint32_t  lm_wave_cap = 0;
        uint64_t  lm_wave_bytes_cap = 0;
        uint32_t  lm_wave_banks = 0;
    } pf;

    // Phase 4: Tiered expert cache + CPU cold-expert executor + pinned mailbox overlap.
    struct HybridRuntime {
        detail::ExpertCache expert_cache;
        std::unique_ptr<cpu::CpuMoeExecutor> cpu_moe;
        rt::StreamHandle copy_stream = nullptr;
        static constexpr uint32_t kPromoteRing = 2;
        rt::EventHandle  ev_router_ready[kPromoteRing] = {};
        rt::EventHandle  ev_mailbox_d2h[kPromoteRing] = {};
        rt::EventHandle  ev_cold_done[kPromoteRing] = {};
        // The promotion handshake spans two layers: layer L records layer_moe_done,
        // the copy stream waits it and records promote_done, layer L+1 waits promote_done.
        // A single event object per role is unsafe because a wait can bind to the next
        // layer's record and deadlock (run 3). Alternate ring slots per layer.
        rt::EventHandle  ev_layer_moe_done[kPromoteRing] = {};
        rt::EventHandle  ev_promote_done[kPromoteRing] = {};
        uint32_t         promote_ring = 0;
        uint32_t         pending_promote_idx = 0;
        bool             has_pending_promote = false;
        rt::HostBuffer   h_mb_ids{};
        rt::HostBuffer   h_mb_weights{};
        rt::HostBuffer   h_mb_mix{};
        rt::HostBuffer   h_mb_y_cold{};
        float*           d_y_cold = nullptr;

        // Mapped-host GPU<->CPU doorbell (zero per-layer host sync + full 40-layer hipGraph).
        bool                     doorbell_ready = false;
        rt::HostBuffer           h_doorbell{};
        detail::HybridDoorbell*  d_doorbell = nullptr;
        uint32_t*                d_db_state = nullptr; // [0]=gpu_seq, [1]=last_ring_seq, [2]=tok_cold_mask
        uint32_t                 doorbell_step_M = 0u;
        uint32_t                 doorbell_step_layers = 0u;
        std::thread              doorbell_thread;
        std::mutex               doorbell_mu;
        std::condition_variable  doorbell_cv;
        std::atomic<bool>        doorbell_spinning{false};
        std::atomic<bool>        doorbell_stop{false};
        struct DbMissRec {
            uint32_t il = 0;
            uint32_t n_ids = 0;
            int32_t  ids[detail::kDoorbellMaxM * detail::kDoorbellMaxK]{};
        };
        std::vector<DbMissRec>   doorbell_misses;

        bool doorbell_can_run(uint32_t M_cur) const {
            return doorbell_ready && M_cur > 0u && M_cur <= detail::kDoorbellMaxM;
        }

        // EMBER_PROFILE_HYBRID=1: host-side split of the hybrid MoE layer (printed at teardown).
        struct Prof {
            bool     on = false;
            uint64_t layers = 0, rows = 0, cold_evals = 0, cold_unique = 0;
            uint64_t doorbell_rings = 0;
            double   wait_mailbox_ms = 0.0, cpu_ms = 0.0, layer_host_ms = 0.0;
            uint64_t by_M[17]{};
            void dump() const {
                if (!on || (layers == 0 && doorbell_rings == 0)) return;
                if (doorbell_rings > 0 && layers == 0) {
                    const double R = double(doorbell_rings);
                    std::fprintf(stderr,
                                 "[ember-hybrid-doorbell] rings=%llu rows/ring=%.2f | per ring: "
                                 "cpu_cold=%.1f us | cold_evals=%llu unique=%llu | cpu %.1f us/cold_eval\n",
                                 static_cast<unsigned long long>(doorbell_rings),
                                 double(rows) / R,
                                 1000.0 * cpu_ms / R,
                                 static_cast<unsigned long long>(cold_evals),
                                 static_cast<unsigned long long>(cold_unique),
                                 cold_evals ? 1000.0 * cpu_ms / double(cold_evals) : 0.0);
                    return;
                }
                const double L = double(layers);
                std::fprintf(stderr,
                             "[ember-hybrid] layers=%llu rows/layer=%.2f | per layer: mailbox_wait=%.1f us "
                             "cpu_cold=%.1f us host_total=%.1f us | cold evals/row=%.2f unique/layer=%.2f | "
                             "cpu %.1f us per cold eval\n",
                             static_cast<unsigned long long>(layers), double(rows) / L,
                             1000.0 * wait_mailbox_ms / L, 1000.0 * cpu_ms / L,
                             1000.0 * layer_host_ms / L,
                             rows ? double(cold_evals) / double(rows) : 0.0,
                             double(cold_unique) / L,
                             cold_evals ? 1000.0 * cpu_ms / double(cold_evals) : 0.0);
                std::fprintf(stderr, "[ember-hybrid] layer calls by M:");
                for (int m = 1; m <= 16; ++m) {
                    if (by_M[m]) std::fprintf(stderr, " M%d=%llu", m, static_cast<unsigned long long>(by_M[m]));
                }
                std::fprintf(stderr, "\n");
            }
        } prof;
    } hybrid;

    // Phase 3d-2: Lossless MTP speculative runtime state (allocated only when enabled).
    struct MtpRuntime {
        bool enabled = false;
        ModelSpec mtp_spec{};
        std::unique_ptr<VramArena> arena;
        std::unique_ptr<TokenPool> pool;
        std::unique_ptr<SlotStates> states;
        kern::QsaPoolView pool_view{};

        uint32_t max_draft = 3;
        uint32_t max_M_win = 4;      // 1 + max_draft
        uint32_t max_verify_slots = 1;
        uint64_t gdn_scratch_stride = 0; // floats per slot per GDN layer
        uint64_t qsa_idx_row_dim = 0;    // (idx_heads + 1) * idx_dim

        // Persistent per-slot target pre-final-mixer hidden S_{pos-1} [max_slots][hc_dim]
        float* d_last_hidden = nullptr;
        // Working buffers for draft / verify / extend
        float* d_carry_hidden = nullptr; // [max_batch][hc_dim]
        float* d_e_emb = nullptr;        // [max_batch][H]
        float* d_e_norm = nullptr;       // [max_batch][H]
        float* d_h_norm = nullptr;       // [max_batch][hc_dim]
        float* d_eh_in = nullptr;        // [max_batch * hc][2 * H]
        float* d_verify_hiddens = nullptr; // [max_batch][hc_dim]
        float* d_verify_ple_nconv = nullptr; // [max_batch][hc_dim] (when ple.present)
        float* d_verify_qsa_idx = nullptr;   // [n_qsa][max_batch][qsa_idx_row_dim]
        float* d_gdn_verify_scratch = nullptr; // [n_gdn][max_verify_slots][gdn_scratch_stride]

        kern::GdnVerifySpan* d_gdn_spans = nullptr; // [max_verify_slots] (aliased into d_verify_meta)
        rt::HostBuffer       h_verify_meta{};
        uint8_t*             d_verify_meta = nullptr;
        uint32_t* d_row_idx = nullptr;      // [max_batch]
        uint32_t* d_seen_slots = nullptr;   // [max_batch]
        int32_t*  d_seen_tokens = nullptr;  // [max_batch]
        rt::HostBuffer h_row_idx{};         // [max_batch] uint32 (pinned)
        rt::HostBuffer h_seen_slots{};      // [max_batch] uint32 (pinned)
        rt::HostBuffer h_seen_tokens{};     // [max_batch] int32 (pinned)
        rt::HostBuffer h_ext_embd{};        // [max_batch][H] fp32 (pinned)
        rt::EventHandle ev_commit_h2d_done = nullptr;
        bool            has_pending_commit_h2d = false;

        // Stochastic MTP: GPU sparse filtered distributions (kern::sample_sparse_dist).
        rt::HostBuffer h_dist_meta{};         // SpecDistMetaBlock (pinned)
        uint8_t*       d_dist_meta = nullptr; // SpecDistMetaBlock (device)
        rt::HostBuffer h_dist_out{};          // sparse_dist_out_capacity(max_batch) (pinned)
        uint8_t*       d_dist_out = nullptr;  // sparse_dist_out_capacity(max_batch) (device)

        // Chained round (EMBER_MTP_CHAIN, default on): every draft step of a round runs in
        // one captured graph with the draft tokens embedded on the device, and the verify
        // layers that need no host data (those before the PLE layer) are queued right behind
        // it, so the host waits once for the drafts instead of once per draft step and the
        // PLE row gather overlaps GPU work.
        //   chain_mode: 0 = off, 1 = chained draft only, 2 = chained draft + early verify.
        // The fp32 embedding rows a draft can produce ([0, embd_table_rows)) live in pinned
        // host memory the GPU addresses directly (no VRAM).
        uint32_t        chain_mode = 2;
        bool            chain_enabled = false;
        rt::HostBuffer  h_embd_table{};        // [embd_table_rows][H] fp32, GPU-mapped host memory
        uint32_t        embd_table_rows = 0;
        rt::HostBuffer  h_chain_meta{};        // MtpChainMetaBlock (pinned)
        uint8_t*        d_chain_meta = nullptr; // MtpChainMetaBlock (device)
        rt::HostBuffer  h_chain_tokens{};      // [kMtpChainMaxSteps * 16] int32 (pinned)
        int32_t*        d_chain_tokens = nullptr; // [steps][B] int32, compact
        rt::HostBuffer  h_tok0_emb{};          // [max_batch][H] fp32 (pinned)
        float*          d_tok0_emb = nullptr;  // [max_batch][H] embeddings of each slot's input token
        rt::EventHandle ev_chain_tok = nullptr; // recorded after the chain's token D2H
        // Second pinned staging copy of the verify meta block: rounds alternate between the
        // two, so a round may fill its block while the previous round's commit / extend H2Ds
        // (which read the other copy) are still in flight.
        rt::HostBuffer  h_verify_meta_alt{};
        uint32_t        verify_meta_flip = 0;

        // How a captured draft/verify graph ends: 0 = logits stay in d_logits (host path),
        // 1 = GPU greedy argmax, 2 = GPU sparse filtered distributions.
        enum SampleMode : uint8_t { kSampleHost = 0, kSampleGreedy = 1, kSampleSparse = 2 };

        struct MtpGraphKey {
            // 0 = draft step, 1 = verify, 2 = gdn_commit, 3 = chained draft (M_total = steps),
            // 4 = verify layers before the PLE layer, 5 = verify from the PLE layer to the head
            uint8_t  kind = 0;
            uint32_t B = 0;
            uint32_t M_total = 0;
            bool     is_sparse = false;
            uint32_t block_bucket = 0;
            uint8_t  sample_mode = kSampleHost;
            bool     has_ple = false;

            bool operator==(const MtpGraphKey& o) const {
                return kind == o.kind && B == o.B && M_total == o.M_total &&
                       is_sparse == o.is_sparse && block_bucket == o.block_bucket &&
                       sample_mode == o.sample_mode && has_ple == o.has_ple;
            }
        };
        struct MtpGraphEntry {
            MtpGraphKey         key;
            rt::GraphExecHandle exec = nullptr;
            uint64_t            last_used = 0;
        };
        // Per QSA variant a slot count can keep 1 commit + per window size (2 verify parts or
        // 1 whole verify) + 1 chained draft per depth live: 16 at mtp_max_draft = 5.
        static constexpr size_t    kMaxMtpGraphCache = 24;
        static constexpr size_t    kMaxMtpGraphCacheHybrid = 12;
        std::vector<MtpGraphEntry> graph_cache;
        uint64_t                   graph_use_seq = 0;

        // Per-slot adaptive draft state + self-calibrating hardware-agnostic round cost model
        // Indexed [bi_cost][d] with bi_cost = min(B, 4) (1, 2, 3, 4+; index 0 unused) and
        // d = 0..5: each concurrency level self-calibrates its own measured round latency
        // (normalized ms/slot) on whatever GPU/CPU/quant is running.
        static constexpr uint32_t kCostBuckets = 5u;
        static uint32_t cost_bucket(uint32_t B) { return std::min<uint32_t>(B, kCostBuckets - 1u); }
        std::vector<float>    slot_ema;
        std::vector<float>    slot_acc_ema;
        std::vector<float>    slot_draft_ema;
        std::vector<uint32_t> slot_cur_draft;
        std::vector<uint32_t> slot_skip_rounds;
        std::vector<uint32_t> slot_skip_limit;
        double                round_ms_ema[kCostBuckets][6]{};
        uint32_t              round_n[kCostBuckets][6]{};
        uint32_t              rounds_since_base_reprobe[kCostBuckets]{};
        uint32_t              total_adaptive_rounds = 0;

        float* gdn_scratch_for_layer(uint32_t gdn_sub_idx) const {
            return d_gdn_verify_scratch +
                   uint64_t(gdn_sub_idx) * max_verify_slots * gdn_scratch_stride;
        }
        float* qsa_idx_for_layer(uint32_t qsa_sub_idx, uint32_t max_batch) const {
            return d_verify_qsa_idx +
                   uint64_t(qsa_sub_idx) * max_batch * qsa_idx_row_dim;
        }
    } mtp;

    // Cumulative speculative decoding stats (covers both MTP and DFlash2).
    SpeculativeStats spec_stats{};

    // Phase D3/D4: Lossless DFlash2 block-diffusion speculative runtime state
    // (allocated ONLY when cfg.enable_dflash2 || !cfg.dflash2_model_path.empty()).
    struct DFlash2Runtime {
        bool     enabled = false;
        uint32_t max_verify = 8; // clamped to min(cfg.dflash2_max_verify, spec.block_size)
        uint32_t n_taps = 0;

        // Precomputed Qwen4 next-site tap plan (DFLASH2_PLAN.md §3.1)
        uint64_t            tap_next_mask = 0;          // bit (l + 1) set for l in target_layer_ids
        std::vector<int8_t> tap_slot_of_next_layer;     // [n_layers] -> tap_idx or -1
        int8_t              tap_final_slot = -1;        // >= 0 if n_layers - 1 in target_layer_ids

        // Per-slot sliding-window draft KV ring buffer:
        //   layout: [max_slots][L_d][2 (0=K, 1=V)][sliding_window][kv_dim] BF16
        uint16_t* d_kv_ring = nullptr;
        uint64_t  ring_layer_elems = 0; // sliding_window * kv_dim
        uint64_t  ring_slot_elems = 0;  // 2 * L_d * ring_layer_elems
        uint64_t  ring_slot_bytes = 0;

        uint16_t* k_ring(uint32_t slot, uint32_t layer) const {
            return d_kv_ring + uint64_t(slot) * ring_slot_elems +
                   uint64_t(layer) * 2ull * ring_layer_elems;
        }
        uint16_t* v_ring(uint32_t slot, uint32_t layer) const {
            return k_ring(slot, layer) + ring_layer_elems;
        }
        uint16_t* slot_ring_ptr(uint32_t slot) const {
            return d_kv_ring + uint64_t(slot) * ring_slot_elems;
        }

        // Capture-safe per-slot metadata on host & device
        std::vector<kern::DFlash2SlotMeta> slot_meta_host;
        std::vector<uint64_t>              slot_kv_pos_u64; // full 64-bit logical position
        rt::HostBuffer                     h_slot_meta{};
        kern::DFlash2SlotMeta*             d_slot_meta = nullptr;

        // Target tap & decode/verify context KV materialization scratch
        float* d_tap_buf = nullptr; // [max_batch, T_tap * H]
        float* d_ctx_fc = nullptr;  // [max_batch, H]
        float* d_ctx_h = nullptr;   // [max_batch, H]
        float* d_ctx_k = nullptr;   // [max_batch, kv_dim]
        float* d_ctx_v = nullptr;   // [max_batch, kv_dim]

        // Draft block forward scratch (B = spec.block_size)
        float* d_R = nullptr;        // [B, H]
        float* d_u = nullptr;        // [B, H]
        float* d_u_conv = nullptr;   // [B, H]
        float* d_deltas = nullptr;   // [B, kp_out]
        float* d_q = nullptr;        // [B, q_dim]
        float* d_k = nullptr;        // [B, kv_dim]
        float* d_v = nullptr;        // [B, kv_dim]
        float* d_attn_out = nullptr; // [B, q_dim]
        float* d_y_sub = nullptr;    // [B, H]
        float* d_gate = nullptr;     // [B, I]
        float* d_up = nullptr;       // [B, I]
        float* d_h_out = nullptr;    // [B, H]

        // CandidateSelector scratch (E = B - 1, K = selector_top_k, R = selector_rank)
        float*    d_sel_z = nullptr;        // [E, R]
        void*     d_topk_ws = nullptr;      // dflash2_topk_ws_bytes(E, V, K)
        int32_t*  d_cand_ids = nullptr;     // [E, K]
        float*    d_cand_vals = nullptr;    // [E, K]
        float*    d_lattice = nullptr;      // [E, K, K] (VRAM codebook mode)
        int32_t*  d_draft_tokens = nullptr; // [E]
        double*   d_draft_probs = nullptr;  // [E, K]
        int32_t*  d_anchor_tok = nullptr;   // [1]
        uint64_t* d_rng_state = nullptr;    // [1]

        // Pinned host staging buffers
        rt::HostBuffer h_anchor_emb{};  // [H] fp32
        rt::HostBuffer h_anchor_tok{};  // [1] int32
        rt::HostBuffer h_cand_ids{};    // [E, K] int32
        rt::HostBuffer h_cand_vals{};   // [E, K] fp32
        rt::HostBuffer h_sel_z{};       // [E, R] fp32
        rt::HostBuffer h_draft_toks{};  // [E] int32
        rt::HostBuffer h_draft_probs{}; // [E, K] fp64
        rt::HostBuffer h_rng_state{};   // [1] uint64

        // FITQ activation scratch for FITQ draft weights (independent of target format)
        uint32_t fitq_max_K = 0;
        float*   d_fitq_xt = nullptr;
        int8_t*  d_fitq_aq = nullptr;
        float*   d_fitq_amax = nullptr;
        int32_t* d_fitq_asum = nullptr;

        // Capture-safe draft hipGraph cache (keyed by slot + selector mode + lm_head screen)
        struct DraftGraphKey {
            uint32_t slot = 0;
            bool     greedy_vram_sel = false; // true when VRAM selector walk is inside graph
            bool     screened = false;        // true when 2-bit screened lm_head is used
            bool     operator==(const DraftGraphKey& o) const {
                return slot == o.slot && greedy_vram_sel == o.greedy_vram_sel &&
                       screened == o.screened;
            }
        };
        struct DraftGraphEntry {
            DraftGraphKey       key;
            rt::GraphExecHandle exec = nullptr;
            uint64_t            last_used = 0;
        };
        static constexpr size_t      kMaxDraftGraphCache = 8;
        std::vector<DraftGraphEntry> draft_graph_cache;
        uint64_t                     draft_graph_use_seq = 0;

        // Self-calibrating adaptive verify_B controller in {1, 2, 4, 6, 8}
        static constexpr uint32_t kNumWidths = 5u;
        static constexpr uint32_t kWidths[kNumWidths] = {1u, 2u, 4u, 6u, 8u};
        static constexpr uint32_t kCostBuckets = 5u;
        static uint32_t cost_bucket(uint32_t B) { return std::min<uint32_t>(B, kCostBuckets - 1u); }
        static int width_index(uint32_t w) {
            for (uint32_t i = 0; i < kNumWidths; ++i) {
                if (kWidths[i] == w) return int(i);
            }
            return -1;
        }
        std::vector<float>    slot_acc_ema;
        std::vector<float>    slot_draft_ema;
        std::vector<uint32_t> slot_cur_verify_B;
        std::vector<uint32_t> slot_skip_rounds;
        std::vector<uint32_t> slot_skip_limit;
        double                round_ms_ema[kCostBuckets][kNumWidths]{};
        uint32_t              round_n[kCostBuckets][kNumWidths]{};
        uint32_t              rounds_since_reprobe[kCostBuckets]{};
        uint32_t              total_adaptive_rounds = 0;
    } dflash;

    // Optional env-gated decode profiler (EMBER_PROFILE=1, EMBER_DECODE_LAYERS=N).
    enum ProfPhase : int {
        PP_PLE = 0,
        PP_HC_NORM,
        PP_HC_DOWN,
        PP_HC_MIX_INJ,
        PP_HC_POST,
        PP_HC_POST_NORM,
        PP_GDN_PROJ,
        PP_GDN_CORE,
        PP_GDN_OUT,
        PP_QSA_PROJ,
        PP_QSA_CORE,
        PP_QSA_OUT,
        PP_ROUTER,
        PP_MOE,
        PP_LM_HEAD,
        PP_SAMP_SEEN,
        PP_SAMP_CORE,
        PP_COUNT
    };
    struct ProfSpan {
        int phase = 0;
        uint32_t ev_start = 0;
        uint32_t ev_end = 0;
    };
    struct DecodeProf {
        bool enabled = false;
        uint32_t graph_steps = 8;
        uint32_t event_steps = 8;
        uint32_t decode_layers_cap = 0; // 0 = all layers
        uint64_t step_idx = 0;

        // Graph capture stats
        uint64_t graph_nodes = 0;
        double capture_ms = 0.0;
        double instantiate_ms = 0.0;
        bool graph_captured = false;

        // Steady-state graph steps (skipping step 0 capture)
        uint64_t g_count = 0;
        double g_wall_ms = 0.0;
        double g_embd_ms = 0.0;
        double g_ple_ms = 0.0;
        double g_meta_ms = 0.0;
        double g_launch_ms = 0.0;
        double g_sync_ms = 0.0;
        long g_majflt = 0;
        long g_minflt = 0;

        // Steady-state non-graph event-profiled steps
        uint64_t e_count = 0;
        double e_wall_ms = 0.0;
        double e_embd_ms = 0.0;
        double e_ple_ms = 0.0;
        double e_meta_ms = 0.0;
        double e_enqueue_ms = 0.0;
        double e_sync_ms = 0.0;
        double e_gpu_span_ms = 0.0;
        long e_majflt = 0;
        long e_minflt = 0;
        std::array<double, PP_COUNT> phase_ms{};
        std::array<uint64_t, PP_COUNT> phase_calls{};

        // Per-step HIP event pool (created lazily on demand)
        std::vector<rt::EventHandle> ev_pool;
        uint32_t ev_used = 0;
        std::vector<ProfSpan> spans;

        uint32_t alloc_ev(rt::Device& d) {
            if (ev_used >= ev_pool.size()) {
                ev_pool.push_back(d.make_event(/*enable_timing=*/true));
            }
            return ev_used++;
        }

        void dump(rt::Device& d) const {
            if (!enabled) return;
            static constexpr const char* kNames[PP_COUNT] = {
                "ple",         "hc_rmsnorm",  "hc_down",      "hc_mix_inject",
                "hc_post",     "hc_post_norm","gdn_proj",     "gdn_core",
                "gdn_out",     "qsa_proj",    "qsa_core",     "qsa_out",
                "router_topk", "moe_block",   "lm_head",      "samp_seen",
                "samp_core",
            };
            uint64_t vfree = 0, vtot = 0;
            d.vram_usage(vfree, vtot);
            std::fprintf(stderr,
                         "\n[ember-profile] === DECODE STEP BREAKDOWN ===\n"
                         "[ember-profile] vram_used=%.2f GiB / %.2f GiB (free=%.2f GiB)\n",
                         double(vtot - vfree) / 1073741824.0, double(vtot) / 1073741824.0,
                         double(vfree) / 1073741824.0);
            if (graph_captured) {
                std::fprintf(stderr,
                             "[ember-profile] hipGraph: nodes=%llu capture=%.3f ms instantiate=%.3f ms\n",
                             static_cast<unsigned long long>(graph_nodes), capture_ms,
                             instantiate_ms);
            }
            if (g_count > 0) {
                const double n = double(g_count);
                std::fprintf(stderr,
                             "[ember-profile] GRAPH steady (%llu steps): wall=%.3f ms/tok (%.2f tok/s) | "
                             "embd=%.3f ple=%.3f meta=%.3f launch=%.3f d2h+sync=%.3f ms | "
                             "majflt=%ld minflt=%ld\n",
                             static_cast<unsigned long long>(g_count), g_wall_ms / n,
                             1000.0 / (g_wall_ms / n), g_embd_ms / n, g_ple_ms / n, g_meta_ms / n,
                             g_launch_ms / n, g_sync_ms / n, g_majflt, g_minflt);
            }
            if (e_count > 0) {
                const double n = double(e_count);
                double sum_phases = 0.0;
                for (int i = 0; i < PP_COUNT; ++i) sum_phases += phase_ms[i];
                const double gpu_span = e_gpu_span_ms / n;
                const double phase_sum = sum_phases / n;
                std::fprintf(stderr,
                             "[ember-profile] NON-GRAPH steady (%llu steps): wall=%.3f ms/tok (%.2f tok/s) | "
                             "embd=%.3f ple=%.3f meta=%.3f enqueue=%.3f d2h+sync=%.3f ms | "
                             "gpu_span=%.3f ms phase_sum=%.3f ms gap=%.3f ms | majflt=%ld minflt=%ld\n",
                             static_cast<unsigned long long>(e_count), e_wall_ms / n,
                             1000.0 / (e_wall_ms / n), e_embd_ms / n, e_ple_ms / n, e_meta_ms / n,
                             e_enqueue_ms / n, e_sync_ms / n, gpu_span, phase_sum,
                             gpu_span - phase_sum, e_majflt, e_minflt);
                std::fprintf(stderr, "[ember-profile] %-14s %9s %9s %9s %7s\n",
                             "phase", "ms/tok", "calls", "us/call", "%gpu");
                for (int i = 0; i < PP_COUNT; ++i) {
                    if (phase_calls[i] == 0) continue;
                    const double ms_tok = phase_ms[i] / n;
                    const double calls = double(phase_calls[i]) / n;
                    const double us_call = (calls > 0.0) ? (ms_tok * 1000.0 / calls) : 0.0;
                    const double pct = (gpu_span > 0.0) ? (100.0 * ms_tok / gpu_span) : 0.0;
                    std::fprintf(stderr, "[ember-profile] %-14s %9.3f %9.1f %9.1f %6.1f%%\n",
                                 kNames[i], ms_tok, calls, us_call, pct);
                }
            }
            std::fflush(stderr);
        }
    } prof;

    // 2-bit Walsh-Hadamard screened LM head (optional, exact top-K logits at ~4x lower BW)
    kern::HeadScreenState head_screen{};
    uint64_t              head_screen_calls = 0;
    uint64_t              head_screen_fallbacks = 0;

    ~Impl() {
        if (!dev) return;
        try {
            if (stream) dev->sync_stream(stream);
        } catch (...) {
        }
        stop_hybrid_doorbell();
        head_screen.release(dev.get());
        try {
            prof.dump(*dev);
            hybrid.prof.dump();
        } catch (...) {
        }
        for (auto ev : prof.ev_pool) {
            if (ev) {
                try {
                    dev->destroy_event(ev);
                } catch (...) {
                }
            }
        }
        prof.ev_pool.clear();
        for (auto& ge : graph_cache) {
            if (ge.exec) {
                try {
                    dev->destroy_graph_exec(ge.exec);
                } catch (...) {
                }
            }
        }
        graph_cache.clear();
        for (auto& kv : hybrid_frag_cache) {
            if (kv.second.exec) {
                try {
                    dev->destroy_graph_exec(kv.second.exec);
                } catch (...) {
                }
            }
        }
        hybrid_frag_cache.clear();
        for (auto& ge : mtp.graph_cache) {
            if (ge.exec) {
                try {
                    dev->destroy_graph_exec(ge.exec);
                } catch (...) {
                }
            }
        }
        mtp.graph_cache.clear();
        for (int i = 0; i < 2; ++i) {
            try {
                if (snap_stage_ev[i]) dev->destroy_event(snap_stage_ev[i]);
                if (snap_stage[i].host) dev->free_host(snap_stage[i]);
            } catch (...) {
            }
        }
        if (mtp.h_verify_meta.host) dev->free_host(mtp.h_verify_meta);
        if (mtp.h_dist_meta.host) dev->free_host(mtp.h_dist_meta);
        if (mtp.h_dist_out.host) dev->free_host(mtp.h_dist_out);
        if (mtp.h_row_idx.host) dev->free_host(mtp.h_row_idx);
        if (mtp.h_seen_slots.host) dev->free_host(mtp.h_seen_slots);
        if (mtp.h_seen_tokens.host) dev->free_host(mtp.h_seen_tokens);
        if (mtp.h_ext_embd.host) dev->free_host(mtp.h_ext_embd);
        if (mtp.h_verify_meta_alt.host) dev->free_host(mtp.h_verify_meta_alt);
        if (mtp.h_embd_table.host) dev->free_host(mtp.h_embd_table);
        if (mtp.h_chain_meta.host) dev->free_host(mtp.h_chain_meta);
        if (mtp.h_chain_tokens.host) dev->free_host(mtp.h_chain_tokens);
        if (mtp.h_tok0_emb.host) dev->free_host(mtp.h_tok0_emb);
        if (mtp.ev_chain_tok) dev->destroy_event(mtp.ev_chain_tok);
        if (mtp.ev_commit_h2d_done) dev->destroy_event(mtp.ev_commit_h2d_done);
        for (auto& ge : dflash.draft_graph_cache) {
            if (ge.exec) {
                try {
                    dev->destroy_graph_exec(ge.exec);
                } catch (...) {
                }
            }
        }
        dflash.draft_graph_cache.clear();
        if (dflash.h_slot_meta.host) dev->free_host(dflash.h_slot_meta);
        if (dflash.h_anchor_emb.host) dev->free_host(dflash.h_anchor_emb);
        if (dflash.h_anchor_tok.host) dev->free_host(dflash.h_anchor_tok);
        if (dflash.h_cand_ids.host) dev->free_host(dflash.h_cand_ids);
        if (dflash.h_cand_vals.host) dev->free_host(dflash.h_cand_vals);
        if (dflash.h_sel_z.host) dev->free_host(dflash.h_sel_z);
        if (dflash.h_draft_toks.host) dev->free_host(dflash.h_draft_toks);
        if (dflash.h_draft_probs.host) dev->free_host(dflash.h_draft_probs);
        if (dflash.h_rng_state.host) dev->free_host(dflash.h_rng_state);
        for (int i = 0; i < 2; ++i) {
            if (pf.h_embd[i].host) dev->free_host(pf.h_embd[i]);
            if (pf.h_mtp_emb[i].host) dev->free_host(pf.h_mtp_emb[i]);
        }
        for (auto& b : pf.bufs) {
            if (b.dev) dev->free(b);
        }
        pf.ngram_gather.reset();
        if (hybrid.copy_stream) dev->sync_stream(hybrid.copy_stream);
        if (pf.lm_copy_stream) dev->sync_stream(pf.lm_copy_stream);
        for (int i = 0; i < 2; ++i) {
            if (pf.ev_stage_ready[i]) dev->destroy_event(pf.ev_stage_ready[i]);
            if (pf.ev_stage_consumed[i]) dev->destroy_event(pf.ev_stage_consumed[i]);
            if (pf.ev_ple_consumed[i]) dev->destroy_event(pf.ev_ple_consumed[i]);
            if (pf.ev_layer_h2d_done[i]) dev->destroy_event(pf.ev_layer_h2d_done[i]);
            if (pf.ev_s_h2d_ready[i]) dev->destroy_event(pf.ev_s_h2d_ready[i]);
            if (pf.ev_s_d2h_start[i]) dev->destroy_event(pf.ev_s_d2h_start[i]);
            if (pf.ev_s_d2h_done[i]) dev->destroy_event(pf.ev_s_d2h_done[i]);
            if (pf.stage_dev[i].dev) dev->free(pf.stage_dev[i]);
            if (pf.stage_host[i].host) dev->free_host(pf.stage_host[i]);
            if (pf.stage_slots_dev[i].dev) dev->free(pf.stage_slots_dev[i]);
            if (pf.stage_slots_host[i].host) dev->free_host(pf.stage_slots_host[i]);
        }
        if (pf.ev_passb_done) dev->destroy_event(pf.ev_passb_done);
        if (pf.lm_copy_stream) dev->destroy_stream(pf.lm_copy_stream);
        if (pf.h_pf_ids.host) dev->free_host(pf.h_pf_ids);
        pf.lm_S.release(dev.get());
        pf.lm_inj.release(dev.get());
        pf.lm_mix.release(dev.get());
        pf.lm_y.release(dev.get());
        pf.lm_ids.release(dev.get());
        pf.lm_wts.release(dev.get());
        if (pf.d_lm_ids.dev) { dev->free(pf.d_lm_ids); pf.d_lm_ids = rt::DeviceBuffer{}; }
        if (pf.d_lm_wts.dev) { dev->free(pf.d_lm_wts); pf.d_lm_wts = rt::DeviceBuffer{}; }
        for (int i = 0; i < 2; ++i) {
            pf.lm_wave_stage[i].release(dev.get());
            pf.lm_wave_slots[i].release(dev.get());
        }
        pf.lm_wave_cap = 0;
        pf.lm_wave_bytes_cap = 0;
        pf.lm_wave_banks = 0;
        pf.lm_cap_N = 0;
        if (!cfg.dump_profile_path.empty() && hybrid.expert_cache.is_hybrid()) {
            try {
                hybrid.expert_cache.dump_profile(cfg.dump_profile_path);
            } catch (...) {}
        }
        if (hybrid.copy_stream) {
            dev->sync_stream(hybrid.copy_stream);
            hybrid.expert_cache.flush_promotions(hybrid.copy_stream);
        }
        for (uint32_t i = 0; i < HybridRuntime::kPromoteRing; ++i) {
            if (hybrid.ev_router_ready[i]) dev->destroy_event(hybrid.ev_router_ready[i]);
            if (hybrid.ev_mailbox_d2h[i]) dev->destroy_event(hybrid.ev_mailbox_d2h[i]);
            if (hybrid.ev_cold_done[i]) dev->destroy_event(hybrid.ev_cold_done[i]);
            if (hybrid.ev_layer_moe_done[i]) dev->destroy_event(hybrid.ev_layer_moe_done[i]);
            if (hybrid.ev_promote_done[i]) dev->destroy_event(hybrid.ev_promote_done[i]);
        }
        if (hybrid.h_mb_ids.host) dev->free_host(hybrid.h_mb_ids);
        if (hybrid.h_mb_weights.host) dev->free_host(hybrid.h_mb_weights);
        if (hybrid.h_mb_mix.host) dev->free_host(hybrid.h_mb_mix);
        if (hybrid.h_mb_y_cold.host) dev->free_host(hybrid.h_mb_y_cold);
        if (hybrid.copy_stream) {
            dev->destroy_stream(hybrid.copy_stream);
            hybrid.copy_stream = nullptr;
        }
        if (h_step_meta.host) dev->free_host(h_step_meta);
        if (h_out_tokens.host) dev->free_host(h_out_tokens);
        if (h_embd.host) dev->free_host(h_embd);
        for (auto& b : scratch_bufs) {
            if (b.dev) dev->free(b);
        }
        ngram_gather.reset();
        ext_ngram_gguf.reset();
        mtp.pool.reset();
        mtp.states.reset();
        mtp.arena.reset();
        pool.reset();
        states.reset();
        arena.reset();
        sync.reset();

        for (auto& b : weights.owned_bufs) {
            if (b.dev) dev->free(b);
        }
        for (auto& lt : weights.tier_g.tensors) {
            if (lt.host_pinned) {
                if (lt.host_buf.host) dev->free_host(lt.host_buf);
            } else {
                if (lt.buf.dev) dev->free(lt.buf);
            }
        }
        weights.dflash2.release();
        hybrid.expert_cache.release();
        if (stream) {
            dev->destroy_stream(stream);
            stream = nullptr;
        }
        dev.reset();
    }

    template <typename T>
    T* alloc_ws(uint64_t count, const std::string& name,
                rt::MemClass cls = rt::MemClass::Workspace) {
        const uint64_t bytes = count * sizeof(T);
        if (bytes == 0) return nullptr;
        rt::DeviceBuffer b = dev->alloc(bytes, name, cls);
        T* p = static_cast<T*>(b.dev);
        scratch_bufs.push_back(std::move(b));
        return p;
    }

    template <typename T>
    T* alloc_pf(uint64_t count, const std::string& name) {
        const uint64_t bytes = count * sizeof(T);
        if (bytes == 0) return nullptr;
        rt::DeviceBuffer b = dev->alloc(bytes, name, rt::MemClass::Workspace);
        T* p = static_cast<T*>(b.dev);
        pf.bufs.push_back(std::move(b));
        return p;
    }

    struct FitqScratchPtrs {
        float*   xt = nullptr;
        int8_t*  aq = nullptr;
        float*   amax = nullptr;
        int32_t* asum = nullptr;
        float*   shexp_g = nullptr;
        float*   shexp_u = nullptr;
        float*   shexp_yd = nullptr;
        float*   idx_q = nullptr;
        float*   idx_k = nullptr;
    };

    FitqScratchPtrs get_fitq_scratch(bool use_pf_bufs) const {
        if (use_pf_bufs) {
            return FitqScratchPtrs{
                pf.d_fitq_xt,
                pf.d_fitq_aq,
                pf.d_fitq_amax,
                pf.d_fitq_asum,
                pf.d_shexp_g,
                pf.d_shexp_u,
                pf.d_shexp_yd,
                reinterpret_cast<float*>(pf.d_union + pf.qsa_idx_q_off),
                reinterpret_cast<float*>(pf.d_union + pf.qsa_idx_k_off),
            };
        }
        return FitqScratchPtrs{
            d_fitq_xt,
            d_fitq_aq,
            d_fitq_amax,
            d_fitq_asum,
            d_shexp_g,
            d_shexp_u,
            d_shexp_yd,
            d_qsa_idx_q,
            d_qsa_idx_k,
        };
    }

    kern::FitqAct prepare_fitq_act(const float* x, uint32_t M, uint32_t K,
                                   const uint32_t* signs, uint32_t rot_in,
                                   const FitqScratchPtrs& fs) {
        kern::fitq_had_in_a8(*dev, stream, x, K, M, K, signs, rot_in, fs.xt, fs.aq, fs.amax,
                             fs.asum);
        return kern::FitqAct{fs.aq, fs.amax, fs.asum, K};
    }

    static bool sample_allows_head_screen(const kern::SampleParams& sp, uint32_t max_k = 24u) {
        if (sp.presence_penalty != 0.0f) return false;
        if (sp.temperature <= 0.0f) return true;
        return sp.top_k > 0 && uint32_t(sp.top_k) <= max_k &&
               sp.top_p >= 1.0f && sp.min_p <= 0.0f;
    }

    void run_lm_head(const float* x, float* y, uint32_t M, bool allow_screen,
                     uint32_t top_k_req = 24u) {
        if (allow_screen && head_screen.enabled) {
            const float* x_in = x;
            if (weights.lm_head.is_fitq && weights.lm_head.rot_in > 1u) {
                const FitqScratchPtrs fs = get_fitq_scratch(/*use_pf_bufs=*/false);
                prepare_fitq_act(x, M, spec.hidden, weights.lm_head.dev_in_signs,
                                 weights.lm_head.rot_in, fs);
                x_in = fs.xt;
            }
            kern::head_screen_run(*dev, stream, head_screen, x_in, y, M, top_k_req);
            ++head_screen_calls;
            return;
        }
        run_proj(weights.lm_head, x, y, M, spec.vocab, spec.hidden, /*use_pf_bufs=*/false);
    }

    void run_proj(const detail::DevWeight& w, const float* x, float* y, uint32_t M, uint32_t N,
                  uint32_t K, bool use_pf_bufs = false) {
        if (w.is_fitq) {
            const FitqScratchPtrs fs = get_fitq_scratch(use_pf_bufs);
            const kern::FitqAct a = prepare_fitq_act(x, M, K, w.dev_in_signs, w.rot_in, fs);
            if (M <= 16u) {
                kern::fitq_gemv(*dev, stream, w.fitq, a, y, M, N, K);
            } else {
                kern::fitq_gemm(*dev, stream, w.fitq, a, y, M, N, K);
            }
            return;
        }
        if (M <= 16u) {
            kern::gemv(*dev, stream, w.type, w.ptr, w.side, x, kern::XKind::F32, y, M, N, K);
        } else {
            kern::gemm(*dev, stream, w.type, w.ptr, w.side, x, kern::XKind::F32, y, M, N, K);
        }
    }

    struct ProjDesc {
        const detail::DevWeight* w = nullptr;
        float*                   dst = nullptr;
        uint32_t                 N = 0;
        uint32_t                 ld = 0;
        uint32_t                 col_off = 0;
    };

    void run_proj_group(const ProjDesc* items, uint32_t n_items, uint32_t M, uint32_t K,
                        const float* x, bool use_pf_bufs = false) {
        // 1. Run non-FITQ items via existing grouped GEMV (M <= 16) or GEMM (M > 16)
        if (M <= 16u) {
            struct ProjGroup {
                GgmlType              type = GgmlType::F32;
                kern::GemvMultiTarget tgts[kern::kMaxGemvMulti];
                uint32_t              n = 0;
                bool                  emitted = false;
            };
            ProjGroup groups[kern::kMaxGemvMulti];
            uint32_t  n_groups = 0;
            for (uint32_t i = 0; i < n_items; ++i) {
                if (items[i].w->is_fitq) continue;
                uint32_t gi = n_groups;
                for (uint32_t g = 0; g < n_groups; ++g) {
                    if (groups[g].type == items[i].w->type) {
                        gi = g;
                        break;
                    }
                }
                if (gi == n_groups) {
                    groups[n_groups].type = items[i].w->type;
                    groups[n_groups].n = 0;
                    groups[n_groups].emitted = false;
                    ++n_groups;
                }
                groups[gi].tgts[groups[gi].n++] = {items[i].w->ptr, items[i].w->side,
                                                   items[i].dst,    items[i].N,
                                                   items[i].ld,     items[i].col_off};
            }
            auto is_q8_fam = [](GgmlType t) {
                return t == GgmlType::Q8_0 || t == GgmlType::NVFP4;
            };
            for (uint32_t g = 0; g < n_groups; ++g) {
                if (groups[g].emitted) continue;
                uint32_t partner = n_groups;
                if (is_q8_fam(groups[g].type)) {
                    for (uint32_t p = g + 1u; p < n_groups; ++p) {
                        if (!groups[p].emitted && groups[p].type == GgmlType::BF16) {
                            partner = p;
                            break;
                        }
                    }
                } else if (groups[g].type == GgmlType::BF16) {
                    for (uint32_t p = g + 1u; p < n_groups; ++p) {
                        if (!groups[p].emitted && is_q8_fam(groups[p].type)) {
                            partner = p;
                            break;
                        }
                    }
                }
                groups[g].emitted = true;
                if (partner < n_groups) {
                    groups[partner].emitted = true;
                    kern::gemv_multi_dual(*dev, stream, groups[g].type, groups[g].tgts,
                                          groups[g].n, groups[partner].type,
                                          groups[partner].tgts, groups[partner].n, x,
                                          kern::XKind::F32, M, K);
                } else {
                    kern::gemv_multi(*dev, stream, groups[g].type, groups[g].tgts, groups[g].n, x,
                                     kern::XKind::F32, M, K);
                }
            }
        } else {
            for (uint32_t i = 0; i < n_items; ++i) {
                if (!items[i].w->is_fitq) {
                    kern::gemm(*dev, stream, items[i].w->type, items[i].w->ptr, items[i].w->side,
                               x, kern::XKind::F32, items[i].dst, M, items[i].N, K);
                }
            }
        }

        // 2. Run FITQ items, sharing A8 input rotation per unique input-sign group
        bool any_fitq = false;
        for (uint32_t i = 0; i < n_items; ++i) {
            if (items[i].w->is_fitq) {
                any_fitq = true;
                break;
            }
        }
        if (!any_fitq) return;

        const FitqScratchPtrs fs = get_fitq_scratch(use_pf_bufs);
        bool done[8] = {};
        for (uint32_t i = 0; i < n_items; ++i) {
            if (!items[i].w->is_fitq || done[i]) continue;
            const uint32_t rot = items[i].w->rot_in;
            const uint32_t* signs = items[i].w->dev_in_signs;
            const kern::FitqAct a = prepare_fitq_act(x, M, K, signs, rot, fs);
            for (uint32_t j = i; j < n_items; ++j) {
                if (!items[j].w->is_fitq || done[j]) continue;
                if (items[j].w->rot_in != rot || items[j].w->dev_in_signs != signs) continue;
                done[j] = true;
                if (M <= 16u) {
                    kern::fitq_gemv(*dev, stream, items[j].w->fitq, a, items[j].dst, M,
                                    items[j].N, K);
                } else {
                    kern::fitq_gemm(*dev, stream, items[j].w->fitq, a, items[j].dst, M,
                                    items[j].N, K);
                }
            }
        }
    }

    void run_gdn_projs(const detail::LayerWeights& lw, uint32_t M, const float* x_mix,
                       float* qkv, float* z, float* a, float* b, bool use_pf_bufs = false) {
        const uint32_t cd = uint32_t(spec.gdn_conv_dim);
        const uint32_t vd = uint32_t(spec.gdn_value_dim);
        const uint32_t nv = spec.gdn_v_heads;
        const uint32_t H = spec.hidden;
        const ProjDesc items[4] = {
            {&lw.attn_qkv, qkv, cd, 0u, 0u},
            {&lw.attn_gate, z, vd, 0u, 0u},
            {&lw.ssm_alpha, a, nv, 0u, 0u},
            {&lw.ssm_beta, b, nv, 0u, 0u},
        };
        run_proj_group(items, 4u, M, H, x_mix, use_pf_bufs);
    }

    void run_qsa_projs(const detail::LayerWeights& lw, uint32_t M, const float* x_mix,
                       float* q_out, float* k_out, float* v_out, float* idx_out,
                       bool use_pf_bufs = false) {
        const uint32_t H = spec.hidden;
        const uint32_t idx_q_dim = spec.indexer_heads * spec.indexer_dim;
        const uint32_t idx_k_dim = spec.indexer_dim;
        const uint32_t idx_stride = idx_q_dim + idx_k_dim;
        if (lw.has_fused_idx_qk) {
            const ProjDesc items[4] = {
                {&lw.attn_q, q_out, uint32_t(spec.qsa_q_dim), 0u, 0u},
                {&lw.attn_k, k_out, uint32_t(spec.qsa_kv_dim), 0u, 0u},
                {&lw.attn_v, v_out, uint32_t(spec.qsa_v_dim), 0u, 0u},
                {&lw.idx_qk_proj, idx_out, idx_stride, 0u, 0u},
            };
            run_proj_group(items, 4u, M, H, x_mix, use_pf_bufs);
            return;
        }
        const bool need_idx_tmp = (M > 16u) || lw.idx_q_proj.is_fitq || lw.idx_k_proj.is_fitq;
        const FitqScratchPtrs fs = get_fitq_scratch(use_pf_bufs);
        float* iq_dst = need_idx_tmp ? fs.idx_q : idx_out;
        float* ik_dst = need_idx_tmp ? fs.idx_k : idx_out;
        const uint32_t iq_ld = need_idx_tmp ? 0u : idx_stride;
        const uint32_t ik_ld = need_idx_tmp ? 0u : idx_stride;
        const uint32_t ik_col = need_idx_tmp ? 0u : idx_q_dim;
        const ProjDesc items[5] = {
            {&lw.attn_q, q_out, uint32_t(spec.qsa_q_dim), 0u, 0u},
            {&lw.attn_k, k_out, uint32_t(spec.qsa_kv_dim), 0u, 0u},
            {&lw.attn_v, v_out, uint32_t(spec.qsa_v_dim), 0u, 0u},
            {&lw.idx_q_proj, iq_dst, idx_q_dim, iq_ld, 0u},
            {&lw.idx_k_proj, ik_dst, idx_k_dim, ik_ld, ik_col},
        };
        run_proj_group(items, 5u, M, H, x_mix, use_pf_bufs);
        if (need_idx_tmp) {
            detail::hip_pack_qsa_idx(stream, fs.idx_q, fs.idx_k, idx_out, M, idx_q_dim, idx_k_dim);
        }
    }

    void run_fitq_shexp(const detail::LayerWeights& lw, const float* x_mix, float* y_dst,
                        uint32_t M, bool use_pf_bufs, const kern::FitqAct* cached_act,
                        const uint32_t* cached_signs, uint32_t cached_rot_in) {
        const FitqScratchPtrs fs = get_fitq_scratch(use_pf_bufs);
        const uint32_t H = spec.hidden;
        const uint32_t Fs = spec.f_shared;
        auto run_gu = [&](const detail::DevWeight& w, float* dst) {
            if (w.is_fitq && cached_act != nullptr && w.rot_in == cached_rot_in &&
                w.dev_in_signs == cached_signs) {
                if (M <= 16u) {
                    kern::fitq_gemv(*dev, stream, w.fitq, *cached_act, dst, M, Fs, H);
                } else {
                    kern::fitq_gemm(*dev, stream, w.fitq, *cached_act, dst, M, Fs, H);
                }
            } else {
                run_proj(w, x_mix, dst, M, Fs, H, use_pf_bufs);
            }
        };
        run_gu(lw.shexp_gate, fs.shexp_g);
        run_gu(lw.shexp_up, fs.shexp_u);
        detail::hip_silu_mul_f32(stream, fs.shexp_g, fs.shexp_g, fs.shexp_u, uint64_t(M) * Fs);
        run_proj(lw.shexp_down, fs.shexp_g, fs.shexp_yd, M, H, Fs, use_pf_bufs);
        detail::hip_shexp_gate_add_f32(stream, y_dst, fs.shexp_yd,
                                       static_cast<const uint16_t*>(lw.shared_gate_bf16), x_mix, M,
                                       H);
    }

    void run_fitq_moe_and_shexp(uint32_t il, const void* slots_dev, const int32_t* ids,
                                const float* wts, const float* x_mix, float* y_dst, void* moe_ws,
                                uint32_t M, bool run_shared, bool use_pf_bufs) {
        const detail::LayerWeights& lw = weights.layers[il];
        const FitqScratchPtrs fs = get_fitq_scratch(use_pf_bufs);
        const uint32_t H = spec.hidden;
        const uint32_t F = spec.f_expert;
        const uint32_t k = spec.n_experts_used;
        const uint32_t E = spec.n_experts;
        const kern::FitqAct a_gu =
            prepare_fitq_act(x_mix, M, H, lw.fitq_moe_in_signs, lw.fitq_moe_rot_in, fs);
        const auto* fitq_slots = static_cast<const kern::FitqMoESlot*>(slots_dev);
        if (M <= 16u) {
            kern::fitq_moe_decode(*dev, stream, fitq_slots, a_gu, ids, wts, M, k, H, F, moe_ws,
                                  y_dst);
        } else {
            kern::fitq_moe_prefill(*dev, stream, fitq_slots, a_gu, ids, wts, M, k, H, F, E, moe_ws,
                                   y_dst);
        }
        if (run_shared && lw.has_fitq_shexp) {
            run_fitq_shexp(lw, x_mix, y_dst, M, use_pf_bufs, &a_gu, lw.fitq_moe_in_signs,
                           lw.fitq_moe_rot_in);
        }
    }

    void init(const std::string& model_path, const EngineConfig& c) {
        cfg = c;
        if (const char* ng = std::getenv("EMBER_NO_GRAPH")) {
            if (ng[0] != '\0' && std::strcmp(ng, "0") != 0) {
                cfg.use_hip_graph = false;
            }
        }
        if (const char* ep = std::getenv("EMBER_PROFILE")) {
            if (ep[0] != '\0' && std::strcmp(ep, "0") != 0) {
                prof.enabled = true;
            }
        }
        if (const char* eh = std::getenv("EMBER_PROFILE_HYBRID")) {
            hybrid.prof.on = eh[0] != '\0' && std::strcmp(eh, "0") != 0;
        }
        if (const char* gs = std::getenv("EMBER_PROFILE_GRAPH_STEPS")) {
            const long v = std::strtol(gs, nullptr, 10);
            if (v >= 0 && v <= 1024) prof.graph_steps = uint32_t(v);
        }
        if (const char* es = std::getenv("EMBER_PROFILE_EVENT_STEPS")) {
            const long v = std::strtol(es, nullptr, 10);
            if (v >= 0 && v <= 1024) prof.event_steps = uint32_t(v);
        }
        if (const char* dl = std::getenv("EMBER_DECODE_LAYERS")) {
            const long v = std::strtol(dl, nullptr, 10);
            if (v > 0 && v <= 1024) prof.decode_layers_cap = uint32_t(v);
        }
        if (cfg.max_slots == 0) throw std::runtime_error("engine: max_slots must be > 0");
        if (cfg.max_batch == 0 || cfg.max_batch > 16) {
            throw std::runtime_error("engine: max_batch must be in 1..16");
        }
        if (cfg.prefill_chunk_size == 0 || cfg.prefill_chunk_size > 8192) {
            throw std::runtime_error("engine: prefill_chunk_size must be in 1..8192");
        }

        weight_src = open_weight_source(model_path);
        weights_gdn_v_grouped = weight_src->gdn_v_grouped();
        spec = weight_src->build_model_spec();
        catalog = build_catalog(spec, weight_src->tensors());
        if (!catalog.ok()) {
            std::ostringstream err;
            err << "engine: weight catalog check failed (" << catalog.missing.size()
                << " missing, " << catalog.shape_mismatch.size() << " shape mismatch)";
            if (!catalog.missing.empty()) err << "; first missing: " << catalog.missing[0].name;
            if (!catalog.shape_mismatch.empty()) {
                err << "; first mismatch: " << catalog.shape_mismatch[0].name;
            }
            throw std::runtime_error(err.str());
        }

        if (spec.gdn_head_dim != 128 || spec.gdn_conv_kernel != 4) {
            throw std::runtime_error("engine: GDN kernel requires head_dim==128 and conv_kernel==4");
        }

        // Context default: 0 means "auto". Use the smaller of the 256K
        // product default and the model's trained context. An explicit value
        // larger than the model's ctx_train is a configuration error.
        {
            constexpr uint64_t kDefaultMaxCtx = 262144;
            const bool auto_ctx = (cfg.max_ctx_tokens == 0);
            if (auto_ctx) {
                cfg.max_ctx_tokens = spec.ctx_train
                    ? std::min<uint64_t>(kDefaultMaxCtx, spec.ctx_train)
                    : kDefaultMaxCtx;
                std::fprintf(stderr,
                             "[engine] max_ctx auto = %llu tokens "
                             "(model ctx_train=%u, default cap=%llu)\n",
                             (unsigned long long)cfg.max_ctx_tokens,
                             spec.ctx_train, (unsigned long long)kDefaultMaxCtx);
            } else if (spec.ctx_train && cfg.max_ctx_tokens > spec.ctx_train) {
                throw std::runtime_error(
                    "engine: max_ctx_tokens " + std::to_string(cfg.max_ctx_tokens) +
                    " exceeds the model's trained context " +
                    std::to_string(spec.ctx_train) +
                    "; lower --max-ctx or pass 0 for auto");
            }
            if (cfg.max_ctx_tokens == 0) {
                throw std::runtime_error("engine: max_ctx_tokens resolved to zero");
            }
        }
        if (weight_src->kind() == ContainerKind::Gguf && spec.f_expert != spec.f_shared) {
            throw std::runtime_error("engine: f_expert != f_shared is not yet supported by moe_block");
        }

        dev = rt::Device::open(cfg.device_ordinal);
        if (dev->is_null()) {
            throw std::runtime_error("engine: HIP device unavailable (null device)");
        }
        if (!dev->info().is_rdna3_plus()) {
            std::ostringstream err;
            err << "engine: device " << dev->info().ordinal << " (" << dev->info().name
                << ", arch=" << dev->info().gcn_arch
                << ") is not RDNA3+ (gfx11xx/gfx12xx required). "
                << "Pass --device -1 (default) to auto-select an RDNA3+ GPU.";
            throw std::runtime_error(err.str());
        }
        stream = dev->make_stream();
        sync = std::make_unique<EventSplitSyncBackend>(*dev);

        weights = detail::load_engine_weights_source(*dev, *weight_src, spec, catalog);

        // Resolve QSA KV placement (Resident vs Host) using the shared pool, routed
        // expert footprint, and live VRAM headroom.
        // Indexer block-key format: int8 + fp32 scale (KvLayout::bkey_int8) for the
        // 4x128 indexer shape unless disabled (EngineConfig::indexer_int8 / env).
        const bool bkey_int8_env_off = [] {
            const char* e = std::getenv("EMBER_INDEXER_INT8");
            return e != nullptr && std::strcmp(e, "0") == 0;
        }();
        auto want_bkey_int8 = [&](const ModelSpec& sp) {
            return cfg.indexer_int8 && !bkey_int8_env_off && sp.indexer_heads == 4u &&
                   sp.indexer_dim == 128u;
        };
        const bool bkey_int8 = want_bkey_int8(spec);
        const KvLayout kvl = kv_layout_for(spec, cfg.kv_type, bkey_int8);
        uint64_t est_all_experts_bytes = 0ull;
        if (weight_src->kind() == ContainerKind::Fitq) {
            for (const auto& fm : weights.fitq_expert_metas) {
                est_all_experts_bytes += fm.total_expert_bytes;
            }
        } else {
            for (const auto& em : weights.expert_metas) {
                est_all_experts_bytes +=
                    uint64_t(spec.n_experts) * (em.gate_bytes + em.up_bytes + em.down_bytes);
            }
        }
        // Phase 2b: the MTP shadow is one QSA layer of the same shared pool, so
        // account for it in the resident estimate or Auto would keep a pool that
        // only fits without the shadow resident. DFlash2 has no MTP shadow pool
        // (its draft KV ring is per-slot VRAM, unchanged). want_mtp/want_dflash2
        // are defined just below the placement block; mirror their definitions.
        const bool mtp_wanted_for_placement = cfg.enable_mtp || !cfg.mtp_model_path.empty();
        const bool dflash2_wanted_for_placement =
            cfg.enable_dflash2 || !cfg.dflash2_model_path.empty();
        // Use the same aligned arena granule that VramArena will allocate below so
        // BF16 / large-page pools are not underestimated.
        const uint64_t kv_page_64k =
            std::max<uint64_t>(65536ull, ((kvl.page_bytes + 65535ull) / 65536ull) * 65536ull);
        const uint64_t kv_gran =
            (kvl.page_bytes <= (8ull << 20)) ? kv_page_64k : cfg.arena_granule_bytes;
        const uint64_t pg_gran = kvl.page_granules(kv_gran);
        const uint64_t n_pages = uint64_t(kvl.pages_for(cfg.max_ctx_tokens)) + cfg.max_slots;
        const uint64_t mtp_est_gran =
            std::max<uint64_t>(4096ull, ((kvl.layer_stride + 4095ull) / 4096ull) * 4096ull);
        const uint64_t mtp_resident_bytes =
            (mtp_wanted_for_placement && !dflash2_wanted_for_placement && kvl.layer_stride > 0ull)
                ? mtp_est_gran * n_pages
                : 0ull;
        const uint64_t est_vram_kv_bytes =
            n_pages * pg_gran * kv_gran + mtp_resident_bytes;
        const uint32_t max_blocks_ctx =
            std::max<uint32_t>(1u, uint32_t((cfg.max_ctx_tokens + kQsaBlockSize - 1ull) / kQsaBlockSize));
        // When max_ctx_tokens >= kQsaBlockSize, HostTiered uses the shared one-pool layout
        // where bkey_, hot_cache_, hot_dir_, hot_owner_, and hot_clock_ are shared per QSA
        // layer (NOT multiplied by max_slots). Keep the full shared pool size (e.g. 4096
        // blocks/layer = 16K tokens, 40 KiB <= 48 KiB LDS) instead of dividing by max_slots;
        // only divide for the legacy per-slot tiny-context path.
        const bool ht_shared_pool_eligible = (cfg.max_ctx_tokens >= kQsaBlockSize);
        const uint32_t raw_hot_blocks =
            (!ht_shared_pool_eligible && !cfg.kv_hot_blocks_explicit && cfg.max_slots > 1u)
                ? std::min<uint32_t>(cfg.kv_hot_blocks_per_layer,
                                     std::max<uint32_t>(512u, cfg.kv_hot_blocks_per_layer / cfg.max_slots))
                : cfg.kv_hot_blocks_per_layer;
        const uint32_t lds_n_words = (max_blocks_ctx + 31u) >> 5u;
        const uint32_t lds_max_hot = (12288u > lds_n_words) ? ((12288u - lds_n_words) / 2u) : 1u;
        const uint32_t ht_hot_blocks =
            std::max<uint32_t>(1u, std::min<uint32_t>(
                raw_hot_blocks,
                std::min<uint32_t>(max_blocks_ctx, std::min<uint32_t>(lds_max_hot, 8190u))));
        const uint32_t ht_sink_blocks = std::min<uint32_t>(16u, ht_hot_blocks / 4u);
        const uint32_t ht_recent_blocks = std::min<uint32_t>(256u, ht_hot_blocks / 2u);

        const uint64_t kv_block_bytes =
            uint64_t(kQsaBlockSize) * (kvl.k_tok_bytes + kvl.v_tok_bytes);
        const uint64_t n_ht_qsa =
            uint64_t(kvl.qsa_layers) +
            ((mtp_wanted_for_placement && !dflash2_wanted_for_placement) ? 1ull : 0ull);
        const uint64_t ht_layer_slots = uint64_t(cfg.max_slots) * n_ht_qsa;
        const uint64_t ht_pool_layers =
            ht_shared_pool_eligible ? n_ht_qsa : ht_layer_slots;
        const uint64_t est_ht_vram_bytes =
            ht_pool_layers * uint64_t(max_blocks_ctx) * uint64_t(kvl.bkey_rec_bytes) +
            ht_pool_layers * uint64_t(ht_hot_blocks) * kv_block_bytes +
            ht_pool_layers * uint64_t(max_blocks_ctx) * 4ull +
            ht_pool_layers * uint64_t(ht_hot_blocks) * 4ull;
        const uint64_t est_slot_states_bytes =
            uint64_t(cfg.max_slots) *
            slot_state_layout_for(spec, mtp_wanted_for_placement || dflash2_wanted_for_placement)
                .total_bytes;
        // Accurate DFlash2 VRAM footprint (per-slot 40 MiB BF16 draft KV ring + ~210 MiB
        // FITQ/draft weights + 64 MiB draft/verify scratch) and realistic 128 MiB decode
        // workspace (reserve_b already holds >=1024 MiB + vision reserve for prefill/HIP).
        const uint64_t est_dflash_bytes =
            dflash2_wanted_for_placement
                ? (uint64_t(cfg.max_slots) * (40ull << 20) + (210ull << 20) + (64ull << 20))
                : 0ull;
        const uint64_t est_non_kv_overhead =
            est_slot_states_bytes + (128ull << 20) + est_dflash_bytes;

        const bool ht_ok = TokenPool::host_tiered_available(*dev);
        KvStorageMode kv_storage_mode = KvStorageMode::VramOnly;
        if (cfg.kv_tier == KvTierPolicy::HostTiered) {
            if (!ht_ok) {
                throw std::runtime_error(
                    "engine: --kv-tier host requested but device does not support mapped "
                    "non-coherent host memory (WSL2 / APU must use auto)");
            }
            kv_storage_mode = KvStorageMode::HostTiered;
        } else if (cfg.kv_tier == KvTierPolicy::Auto && ht_ok) {
            uint64_t free_b = 0, total_b = 0;
            dev->vram_usage(free_b, total_b);
            const uint64_t tracked_total = dev->tracker().live_bytes();
            const uint64_t tracked_pinned = dev->tracker().live_bytes(rt::MemClass::PinnedHost);
            const uint64_t used_vram =
                (tracked_total > tracked_pinned) ? (tracked_total - tracked_pinned) : 0ull;
            uint64_t reserve_b = 0ull;
            if (cfg.vram_reserve_mib > 0u) {
                reserve_b = cfg.vram_reserve_mib << 20;
            } else {
                const uint64_t def_res = dev->info().is_wsl ? (1536ull << 20) : (1024ull << 20);
                const uint64_t frac = dev->info().is_wsl ? (total_b / 6ull) : (total_b / 8ull);
                reserve_b = (total_b > 0ull) ? std::min<uint64_t>(def_res, frac) : def_res;
            }
            uint64_t eff_free = (free_b > reserve_b) ? (free_b - reserve_b) : 0ull;
            if (cfg.vram_cap_gib > 0.0) {
                const uint64_t cap_b = uint64_t(cfg.vram_cap_gib * double(1ull << 30));
                const uint64_t cap_avail = (cap_b > used_vram) ? (cap_b - used_vram) : 0ull;
                eff_free = std::min(eff_free, cap_avail);
            }
            if (est_vram_kv_bytes > eff_free ||
                (est_all_experts_bytes + est_vram_kv_bytes + est_non_kv_overhead > eff_free &&
                 est_ht_vram_bytes < est_vram_kv_bytes)) {
                kv_storage_mode = KvStorageMode::HostTiered;
            }
        }

        // The resident shared KV pool is supported/validated at up to four
        // concurrent streams (the default span is max_ctx/4 = 65,536 there).
        // The decode batch can go higher, but the shared-pool configuration
        // above that is intentionally not supported.
        if (kv_storage_mode == KvStorageMode::VramOnly && cfg.max_slots > 4u) {
            throw std::runtime_error(
                "engine: the resident shared KV pool supports at most 4 slots (got " +
                std::to_string(cfg.max_slots) + "); lower --slots to 4 or less");
        }

        // One-pool host layout for any configured context. The host span is
        // derived from max_ctx and slots at construction; there is no fixed
        // 65,536-token tiling requirement. Tiny contexts (< one 4-token block)
        // keep the legacy path.
        const bool host_shared_pool =
            kv_storage_mode == KvStorageMode::HostTiered &&
            cfg.max_ctx_tokens >= kQsaBlockSize;

        // Sample MemAvailable BEFORE TokenPool allocates host cold_kv_ (MTP + trunk)
        // so ExpertCache does not double-subtract host_kv_bytes from post-KV MemAvailable.
        const uint64_t mem_avail_before_kv = read_live_mem_available_bytes();

        // Optional Phase 3d-2 MTP / Phase D3 DFlash2 speculative decoding
        const bool want_mtp = cfg.enable_mtp || !cfg.mtp_model_path.empty();
        const bool want_dflash2 = cfg.enable_dflash2 || !cfg.dflash2_model_path.empty();
        if (want_mtp && want_dflash2) {
            throw std::runtime_error(
                "engine: enable_mtp and enable_dflash2 are mutually exclusive");
        }
        if (want_dflash2) {
            if (cfg.dflash2_model_path.empty()) {
                throw std::runtime_error(
                    "engine: enable_dflash2 requires a non-empty dflash2_model_path");
            }
            if (cfg.dflash2_max_verify < 2u || cfg.dflash2_max_verify > 8u) {
                throw std::runtime_error("engine: dflash2_max_verify must be in 2..8");
            }
            cfg.enable_dflash2 = true;
        }
        if (want_mtp) {
            if (cfg.mtp_max_draft == 0 || cfg.mtp_max_draft > 5) {
                throw std::runtime_error("engine: mtp_max_draft must be in 1..5");
            }
            if (!cfg.mtp_model_path.empty()) {
                GgufFile mtp_gguf = GgufFile::open(cfg.mtp_model_path);
                detail::load_mtp_weights(*dev, mtp_gguf, /*is_standalone_file=*/true, spec, weights);
            } else if (weight_src->kind() == ContainerKind::Gguf && spec.n_layers_nextn > 0u) {
                detail::load_mtp_weights(*dev, *weight_src->as_gguf(), /*is_standalone_file=*/false,
                                         spec, weights);
            } else {
                throw std::runtime_error(
                    "engine: --mtp needs a model with an embedded MTP head; this container has none. "
                    "Use --mtp-model <mtp.gguf> to attach a separate head, or "
                    "--dflash2 <drafter> for DFlash2");
            }
            mtp.enabled = true;
            mtp.max_draft = cfg.mtp_max_draft;
            mtp.max_M_win = 1u + cfg.mtp_max_draft;
            mtp.max_verify_slots = std::min(cfg.max_slots, cfg.max_batch);

            mtp.mtp_spec = spec;
            mtp.mtp_spec.n_layers = 1;
            mtp.mtp_spec.n_layers_nextn = 0;
            mtp.mtp_spec.layers = {LayerKind::Qsa};
            mtp.mtp_spec.compress_ratios = {kQsaBlockSize};
            mtp.mtp_spec.ple.present = false;

            const KvLayout mtp_kvl = kv_layout_for(mtp.mtp_spec, cfg.kv_type, want_bkey_int8(mtp.mtp_spec));
            // MTP has 1 QSA layer (~160 KiB/page at NVFP4); size its arena granule to its
            // page size (4 KiB-aligned) instead of the 2 MiB trunk granule to avoid 13x waste.
            // Under HostTiered, pages are never allocated from the arena; keep a 1-granule stub.
            const uint64_t mtp_gran =
                std::max<uint64_t>(4096ull, ((mtp_kvl.page_bytes + 4095ull) / 4096ull) * 4096ull);
            const uint64_t mtp_pg_gran = mtp_kvl.page_granules(mtp_gran);
            const uint64_t mtp_n_pages =
                uint64_t(mtp_kvl.pages_for(cfg.max_ctx_tokens)) + cfg.max_slots;
            ArenaConfig mtp_acfg;
            if (kv_storage_mode == KvStorageMode::HostTiered) {
                mtp_acfg.granule_bytes = 4096ull;
                mtp_acfg.n_granules = 1ull;
            } else {
                mtp_acfg.granule_bytes = mtp_gran;
                mtp_acfg.n_granules = mtp_n_pages * mtp_pg_gran;
            }
            mtp.arena = std::make_unique<VramArena>(*dev, mtp_acfg, "mtp_arena");

            TokenPool::Config mtp_pcfg;
            mtp_pcfg.kv = cfg.kv_type;
            mtp_pcfg.n_slots = cfg.max_slots;
            mtp_pcfg.max_ctx_tokens = cfg.max_ctx_tokens;
            // Phase 2b: the MTP shadow is a second shared host pool (same
            // 4x65,536 segment geometry) whose leases mirror the trunk leases
            // via the Engine span wrappers. Host mode only effectively: for
            // VramOnly, shared_host_pool() is false and the legacy MTP path is
            // untouched.
            mtp_pcfg.shared_host_pool = host_shared_pool;
            mtp_pcfg.name = "mtp_token_pool";
            mtp_pcfg.storage_mode = kv_storage_mode;
            mtp_pcfg.hot_blocks_per_layer = ht_hot_blocks;
            mtp_pcfg.sink_blocks = ht_sink_blocks;
            mtp_pcfg.recent_blocks = ht_recent_blocks;
            mtp_pcfg.bkey_int8 = want_bkey_int8(mtp.mtp_spec);
            mtp.pool = std::make_unique<TokenPool>(*dev, *mtp.arena, mtp.mtp_spec, mtp_pcfg);
            mtp.states = std::make_unique<SlotStates>(*dev, mtp.mtp_spec, cfg.max_slots, "mtp");
            detail::hip_zero_async(stream, mtp.states->buffer().dev, mtp.states->buffer().bytes);
            mtp.pool_view = kern::make_qsa_pool_view(*mtp.pool, *mtp.arena, *mtp.states);

            mtp.slot_ema.assign(cfg.max_slots, 0.75f);
            mtp.slot_acc_ema.assign(cfg.max_slots, 3.0f);
            mtp.slot_draft_ema.assign(cfg.max_slots, 4.0f);
            mtp.slot_cur_draft.assign(cfg.max_slots, std::min<uint32_t>(2u, cfg.mtp_max_draft));
            mtp.slot_skip_rounds.assign(cfg.max_slots, 0u);
            mtp.slot_skip_limit.assign(cfg.max_slots, 12u);
        }

        // The engine arena holds KV pages only (no expert slots), so size the granule to the
        // 64 KiB-aligned KV page size: one page = one granule, no padding. Rounding a page in
        // (2 MiB, 8 MiB] up to whole 2 MiB granules wasted 29-42% of every page. Pages beyond
        // 8 MiB keep the configured granule (padding <= granule / page <= 25%).
        // Under HostTiered, TokenPool owns bkey + hot_cache directly and never allocates arena pages.
        ArenaConfig acfg;
        if (kv_storage_mode == KvStorageMode::HostTiered) {
            acfg.granule_bytes = 65536ull;
            acfg.n_granules = 1ull;
        } else {
            acfg.granule_bytes = kv_gran;
            acfg.n_granules = n_pages * pg_gran;
        }
        arena = std::make_unique<VramArena>(*dev, acfg, "engine_arena");

        TokenPool::Config pcfg;
        pcfg.kv = cfg.kv_type;
        pcfg.n_slots = cfg.max_slots;
        pcfg.max_ctx_tokens = cfg.max_ctx_tokens;
        // Phase 2: opt in to the one-pool host layout for the trunk pool (and,
        // per Phase 2b, the MTP shadow pool above, which mirrors these leases).
        // No-op for the resident backend.
        pcfg.shared_host_pool = host_shared_pool;
        pcfg.storage_mode = kv_storage_mode;
        pcfg.hot_blocks_per_layer = ht_hot_blocks;
        pcfg.sink_blocks = ht_sink_blocks;
        pcfg.recent_blocks = ht_recent_blocks;
        pcfg.bkey_int8 = bkey_int8;
        pool = std::make_unique<TokenPool>(*dev, *arena, spec, pcfg);
        std::fprintf(stderr, "[ember] indexer block keys: %s (%u B/block/layer%s)\n",
                     bkey_int8 ? "int8 + fp32 scale" : "bf16", pool->layout().bkey_rec_bytes,
                     bkey_int8 ? ", sdot4 scoring" : "");

        // Trunk speculative shadows (GDN double buffer + open-key snapshot) exist with MTP or DFlash2.
        states = std::make_unique<SlotStates>(*dev, spec, cfg.max_slots, "engine",
                                              mtp.enabled || want_dflash2);
        detail::hip_zero_async(stream, states->buffer().dev, states->buffer().bytes);
        pool_view = kern::make_qsa_pool_view(*pool, *arena, *states);

        // Optional Phase D3/D4 DFlash2 draft model weights & runtime (loaded after target + KV pool
        // so we can measure live free VRAM and auto-enable pinned-RAM codebooks when < 1.5 GiB).
        if (want_dflash2) {
            bool use_ram_cb = cfg.dflash2_codebooks_in_ram;
            if (!use_ram_cb) {
                uint64_t free_b = 0, total_b = 0;
                dev->vram_usage(free_b, total_b);
                uint64_t eff_free = free_b;
                if (cfg.vram_cap_gib > 0.0) {
                    const uint64_t tracked_total = dev->tracker().live_bytes();
                    const uint64_t tracked_pinned =
                        dev->tracker().live_bytes(rt::MemClass::PinnedHost);
                    const uint64_t used_vram = (tracked_total > tracked_pinned)
                                                   ? (tracked_total - tracked_pinned)
                                                   : 0ull;
                    const uint64_t cap_b = uint64_t(cfg.vram_cap_gib * double(1ull << 30));
                    const uint64_t cap_avail = (cap_b > used_vram) ? (cap_b - used_vram) : 0ull;
                    eff_free = std::min(eff_free, cap_avail);
                }
                if (eff_free < (1536ull << 20) ||
                    (est_all_experts_bytes > 0ull &&
                     est_all_experts_bytes + (512ull << 20) > eff_free)) {
                    use_ram_cb = true;
                }
            }
            detail::load_dflash2_weights(*dev, cfg.dflash2_model_path, spec, use_ram_cb, weights);
            const DFlash2Spec& ds = weights.dflash2.spec;
            dflash.enabled = true;
            dflash.max_verify = std::min(cfg.dflash2_max_verify, ds.block_size);
            cfg.dflash2_max_verify = dflash.max_verify;
            cfg.dflash2_codebooks_in_ram = weights.dflash2.codebooks_in_ram;
            dflash.n_taps = ds.n_target_taps();

            // Precompute Qwen4 next-site tap plan (DFLASH2_PLAN.md §3.1)
            dflash.tap_next_mask = 0ull;
            dflash.tap_slot_of_next_layer.assign(spec.n_layers, int8_t(-1));
            dflash.tap_final_slot = int8_t(-1);
            for (uint32_t ti = 0; ti < dflash.n_taps; ++ti) {
                const uint32_t l = ds.target_layer_ids[ti];
                if (l + 1u < spec.n_layers) {
                    dflash.tap_next_mask |= (1ull << (l + 1u));
                    dflash.tap_slot_of_next_layer[l + 1u] = int8_t(ti);
                } else {
                    dflash.tap_final_slot = int8_t(ti);
                }
            }

            // Per-slot sliding-window BF16 draft KV ring buffer
            dflash.ring_layer_elems = uint64_t(ds.sliding_window) * ds.kv_dim();
            dflash.ring_slot_elems = 2ull * uint64_t(ds.num_hidden_layers) * dflash.ring_layer_elems;
            dflash.ring_slot_bytes = dflash.ring_slot_elems * sizeof(uint16_t);
            dflash.d_kv_ring = alloc_ws<uint16_t>(
                uint64_t(cfg.max_slots) * dflash.ring_slot_elems,
                "dflash2.kv_ring", rt::MemClass::KvPool);
            detail::hip_zero_async(stream, dflash.d_kv_ring,
                                   uint64_t(cfg.max_slots) * dflash.ring_slot_bytes);

            dflash.slot_meta_host.assign(cfg.max_slots, kern::DFlash2SlotMeta{});
            dflash.slot_kv_pos_u64.assign(cfg.max_slots, 0ull);
            dflash.h_slot_meta = dev->alloc_host(
                uint64_t(cfg.max_slots) * sizeof(kern::DFlash2SlotMeta), "dflash2.h_slot_meta");
            std::memset(dflash.h_slot_meta.host, 0, dflash.h_slot_meta.bytes);
            dflash.d_slot_meta = alloc_ws<kern::DFlash2SlotMeta>(
                cfg.max_slots, "dflash2.slot_meta", rt::MemClass::State);
            detail::hip_zero_async(stream, dflash.d_slot_meta,
                                   uint64_t(cfg.max_slots) * sizeof(kern::DFlash2SlotMeta));

            dflash.slot_acc_ema.assign(cfg.max_slots, 4.0f);
            dflash.slot_draft_ema.assign(cfg.max_slots, 5.0f);
            dflash.slot_cur_verify_B.assign(cfg.max_slots, dflash.max_verify);
            dflash.slot_skip_rounds.assign(cfg.max_slots, 0u);
            dflash.slot_skip_limit.assign(cfg.max_slots, 12u);

            mtp.max_M_win = dflash.max_verify;
            mtp.max_verify_slots = std::min(cfg.max_slots, cfg.max_batch);
        }

        if (spec.ple.present) {
            ple_hashers.reserve(cfg.max_slots);
            for (uint32_t s = 0; s < cfg.max_slots; ++s) {
                ple_hashers.push_back(std::make_unique<PleHasher>(spec.ple));
            }
            NgramGatherConfig gcfg;
            gcfg.row_values = spec.ple.head_dim;
            gcfg.heads = spec.ple.n_heads;
            gcfg.max_M = cfg.max_batch;
            gcfg.io = NgramIo::Mmap; // Decode M<=16 benefits from hot OS page cache; prefill uses io_uring O_DIRECT.
            ngram_gather = open_ngram_gather(gcfg, /*log_ext=*/true);
            ple_rows_host.resize(size_t(cfg.max_batch) * spec.ple.n_heads);
        }

        const uint64_t M = cfg.max_batch;
        const uint64_t H = spec.hidden;
        const uint64_t hcd = spec.hc_dim;
        const uint64_t hclr = spec.hc_low_rank;
        const uint64_t V = spec.vocab;

        slot_steps.assign(cfg.max_slots, 0);
        slot_rope_delta.assign(cfg.max_slots, 0);
        slot_open_blk_pos.assign(cfg.max_slots, {0, 0, 0});
        slot_open_blk_valid.assign(cfg.max_slots, 0u);
        mtp_open_blk_pos.assign(cfg.max_slots, {0, 0, 0});
        mtp_open_blk_valid.assign(cfg.max_slots, 0u);
        slot_tok_history.assign(cfg.max_slots, {});
        slot_ngram_index.assign(cfg.max_slots, {});
        h_embd = dev->alloc_host(M * hcd * sizeof(float), "engine.h_embd");
        tmp_embd_row.resize(size_t(H));

        d_S = alloc_ws<float>(M * hcd, "ws.S");
        d_norm_s = alloc_ws<float>(M * hcd, "ws.norm_s");
        d_hc_t = alloc_ws<float>(M * hclr, "ws.hc_t");
        d_mix = alloc_ws<float>(M * H, "ws.mix");
        d_inj = alloc_ws<float>(M * spec.hc_streams, "ws.inj");
        d_y = alloc_ws<float>(M * H, "ws.y");

        if (spec.ple.present) {
            d_ple_e = alloc_ws<float>(M * H, "ws.ple_e");
            d_ple_key = alloc_ws<float>(M * hcd, "ws.ple_key");
            d_ple_val = alloc_ws<float>(M * H, "ws.ple_val");
            d_ple_gv = alloc_ws<float>(M * hcd, "ws.ple_gv");
            d_ple_nconv = alloc_ws<float>(M * hcd, "ws.ple_nconv");
            d_ple_out = alloc_ws<float>(M * hcd, "ws.ple_out");
        }

        if (spec.n_gdn_layers() > 0) {
            d_gdn_qkv = alloc_ws<float>(M * spec.gdn_conv_dim, "ws.gdn_qkv");
            d_gdn_z = alloc_ws<float>(M * spec.gdn_value_dim, "ws.gdn_z");
            d_gdn_a = alloc_ws<float>(M * spec.gdn_v_heads, "ws.gdn_a");
            d_gdn_b = alloc_ws<float>(M * spec.gdn_v_heads, "ws.gdn_b");
            d_gdn_oraw = alloc_ws<float>(M * spec.gdn_value_dim, "ws.gdn_oraw");
            d_gdn_o = alloc_ws<float>(M * spec.gdn_value_dim, "ws.gdn_o");
        }

        if (spec.n_qsa_layers() > 0 || mtp.enabled) {
            d_qsa_qg = alloc_ws<float>(M * spec.qsa_q_dim, "ws.qsa_qg");
            d_qsa_k = alloc_ws<float>(M * spec.qsa_kv_dim, "ws.qsa_k");
            d_qsa_v = alloc_ws<float>(M * spec.qsa_v_dim, "ws.qsa_v");
            d_qsa_idx = alloc_ws<float>(M * (spec.indexer_heads + 1) * spec.indexer_dim, "ws.qsa_idx");
            d_qsa_idx_q = alloc_ws<float>(M * spec.indexer_heads * spec.indexer_dim, "ws.qsa_idx_q");
            d_qsa_idx_k = alloc_ws<float>(M * spec.indexer_dim, "ws.qsa_idx_k");
            d_qsa_out = alloc_ws<float>(M * spec.qsa_heads * spec.qsa_head_dim_v, "ws.qsa_out");
            const kern::QsaConfig qcfg =
                kern::QsaConfig::from_spec(spec.n_qsa_layers() > 0 ? spec : mtp.mtp_spec, 0,
                                           cfg.kv_type);
            qsa_ws_bytes = kern::qsa_workspace_bytes(qcfg, cfg.max_batch, cfg.max_ctx_tokens);
            d_qsa_ws = alloc_ws<uint8_t>(qsa_ws_bytes, "ws.qsa_ws");
        }

        d_router_logits = alloc_ws<float>(M * spec.n_experts, "ws.router_logits");
        d_moe_ids = alloc_ws<int32_t>(M * spec.n_experts_used, "ws.moe_ids");
        d_moe_weights = alloc_ws<float>(M * spec.n_experts_used, "ws.moe_weights");
        moe_ws_bytes = kern::moe_scratch_layout(cfg.max_batch, spec.n_experts_used,
                                                spec.hidden, spec.f_expert).total_bytes;
        if (weight_src->kind() == ContainerKind::Fitq) {
            moe_ws_bytes = std::max(moe_ws_bytes,
                                    kern::fitq_moe_scratch_bytes(cfg.max_batch, spec.n_experts_used,
                                                                 uint32_t(H), spec.f_expert));
            fitq_max_K = std::max<uint32_t>({uint32_t(H), uint32_t(spec.gdn_value_dim),
                                             spec.qsa_heads * spec.qsa_head_dim_v,
                                             spec.f_shared, spec.f_expert});
            const uint64_t fitq_M = dflash.enabled
                ? std::max<uint64_t>(M, uint64_t(weights.dflash2.spec.n_proposals()))
                : M;
            d_fitq_xt = alloc_ws<float>(fitq_M * fitq_max_K, "ws.fitq_xt");
            d_fitq_aq = alloc_ws<int8_t>(fitq_M * fitq_max_K, "ws.fitq_aq");
            d_fitq_amax = alloc_ws<float>(fitq_M, "ws.fitq_amax");
            d_fitq_asum = alloc_ws<int32_t>(fitq_M, "ws.fitq_asum");
            d_shexp_g = alloc_ws<float>(M * spec.f_shared, "ws.shexp_g");
            d_shexp_u = alloc_ws<float>(M * spec.f_shared, "ws.shexp_u");
            d_shexp_yd = alloc_ws<float>(M * H, "ws.shexp_yd");
        }
        d_moe_ws = alloc_ws<uint8_t>(moe_ws_bytes, "ws.moe_ws");

        d_slot_seen = alloc_ws<int32_t>(uint64_t(cfg.max_slots) * V, "state.slot_seen",
                                        rt::MemClass::State);
        detail::hip_zero_async(stream, d_slot_seen, uint64_t(cfg.max_slots) * V * sizeof(int32_t));

        d_batch_seen = alloc_ws<int32_t>(M * V, "ws.batch_seen");

        h_step_meta = dev->alloc_host(sizeof(StepMetaBlock), "engine.h_step_meta");
        std::memset(h_step_meta.host, 0, sizeof(StepMetaBlock));
        d_step_meta = alloc_ws<uint8_t>(sizeof(StepMetaBlock), "ws.step_meta");
        auto* d_meta_view = reinterpret_cast<StepMetaBlock*>(d_step_meta);
        d_batch_slots = d_meta_view->batch_slots;
        d_batch_flags = d_meta_view->batch_flags;
        d_sample_params = d_meta_view->sample_params;
        d_qsa_tok_meta = d_meta_view->qsa_tok_meta;

        const uint64_t logits_M = dflash.enabled
            ? std::max<uint64_t>(M, uint64_t(weights.dflash2.spec.n_proposals()))
            : M;
        d_logits = alloc_ws<float>(logits_M * V, "ws.logits");
        d_sample_ws = alloc_ws<float>(
            std::max<uint64_t>(M * 128ull,
                               (kern::sample_ws_bytes(uint32_t(M), uint32_t(V)) + 3ull) / 4ull),
            "ws.sample");
        d_out_tokens = alloc_ws<int32_t>(M, "ws.out_tokens");
        h_out_tokens = dev->alloc_host(M * sizeof(int32_t), "engine.h_out_tokens");

        if (mtp.enabled) {
            mtp.d_last_hidden = alloc_ws<float>(uint64_t(cfg.max_slots) * hcd,
                                                "mtp.state.last_hidden", rt::MemClass::State);
            detail::hip_zero_async(stream, mtp.d_last_hidden,
                                   uint64_t(cfg.max_slots) * hcd * sizeof(float));
            mtp.d_carry_hidden = alloc_ws<float>(M * hcd, "mtp.ws.carry_hidden");
            mtp.d_e_emb = alloc_ws<float>(M * H, "mtp.ws.e_emb");
            mtp.d_e_norm = alloc_ws<float>(M * H, "mtp.ws.e_norm");
            mtp.d_h_norm = alloc_ws<float>(M * hcd, "mtp.ws.h_norm");
            mtp.d_eh_in = alloc_ws<float>(M * spec.hc_streams * (2ull * H), "mtp.ws.eh_in");
            mtp.d_verify_hiddens = alloc_ws<float>(M * hcd, "mtp.ws.verify_hiddens");
            mtp.d_row_idx = alloc_ws<uint32_t>(M, "mtp.ws.row_idx");
            mtp.h_row_idx = dev->alloc_host(M * sizeof(uint32_t), "mtp.h_row_idx");
            mtp.h_ext_embd = dev->alloc_host(M * H * sizeof(float), "mtp.h_ext_embd");

            // Chained round: decode the embedding rows a draft can produce into GPU-mapped
            // pinned host memory (the embedding table itself is host-only; no VRAM is spent).
            // Skipped, leaving the per-step draft loop, when the device cannot map host
            // memory or the rows would exceed 1 GiB (an uncapped draft vocabulary).
            const char* chain_env = std::getenv("EMBER_MTP_CHAIN");
            mtp.chain_mode = (chain_env && chain_env[0] != '\0')
                ? uint32_t(std::clamp(std::atoi(chain_env), 0, 2))
                : 2u;
            const uint64_t chain_rows =
                (cfg.mtp_draft_vocab > 0u && cfg.mtp_draft_vocab < V) ? cfg.mtp_draft_vocab : V;
            const uint64_t chain_table_bytes = chain_rows * H * sizeof(float);
            constexpr uint64_t kChainTableMaxBytes = 1ull << 30;
            if (mtp.chain_mode != 0u && cfg.use_hip_graph &&
                cfg.mtp_max_draft <= kMtpChainMaxSteps && M <= 16u &&
                chain_table_bytes <= kChainTableMaxBytes) {
                rt::HostBuffer tb =
                    dev->alloc_host_mapped_noncoherent(chain_table_bytes, "mtp.h_embd_table");
                if (tb.mapped && tb.dev != nullptr) {
                    float* rows_f = static_cast<float*>(tb.host);
                    for (uint64_t t = 0; t < chain_rows; ++t) {
                        dequant_loaded_embd_row(weights, uint32_t(H), int32_t(t), rows_f + t * H);
                    }
                    mtp.h_embd_table = std::move(tb);
                    mtp.embd_table_rows = uint32_t(chain_rows);
                    mtp.h_chain_meta =
                        dev->alloc_host(sizeof(MtpChainMetaBlock), "mtp.h_chain_meta");
                    std::memset(mtp.h_chain_meta.host, 0, sizeof(MtpChainMetaBlock));
                    mtp.d_chain_meta =
                        alloc_ws<uint8_t>(sizeof(MtpChainMetaBlock), "mtp.ws.chain_meta");
                    mtp.h_chain_tokens = dev->alloc_host(
                        uint64_t(kMtpChainMaxSteps) * 16u * sizeof(int32_t), "mtp.h_chain_tokens");
                    mtp.d_chain_tokens =
                        alloc_ws<int32_t>(uint64_t(kMtpChainMaxSteps) * 16u, "mtp.ws.chain_tokens");
                    mtp.h_tok0_emb = dev->alloc_host(M * H * sizeof(float), "mtp.h_tok0_emb");
                    mtp.d_tok0_emb = alloc_ws<float>(M * H, "mtp.ws.tok0_emb");
                    mtp.ev_chain_tok = dev->make_event();
                    mtp.chain_enabled = true;
                } else if (tb.host) {
                    dev->free_host(tb);
                }
            }
            if (mtp.chain_mode != 0u) {
                if (mtp.chain_enabled) {
                    std::fprintf(stderr,
                                 "[ember] mtp chained round: ready (mode %u, %u draft rows, "
                                 "%.0f MiB pinned host)\n",
                                 mtp.chain_mode, mtp.embd_table_rows,
                                 double(chain_table_bytes) / double(1ull << 20));
                } else {
                    std::fprintf(stderr, "[ember] mtp chained round: off (%s)\n",
                                 chain_table_bytes > kChainTableMaxBytes
                                     ? "draft row table over 1 GiB; set --mtp-draft-vocab"
                                     : "needs hipGraph, draft depth <= 5, batch <= 16 and "
                                       "GPU-mapped host memory");
                }
            }
        }
        if (mtp.enabled || dflash.enabled) {
            if (spec.ple.present) {
                mtp.d_verify_ple_nconv = alloc_ws<float>(M * hcd, "spec.ws.verify_ple_nconv");
            }
            mtp.qsa_idx_row_dim = uint64_t(spec.indexer_heads + 1u) * spec.indexer_dim;
            if (spec.n_qsa_layers() > 0) {
                mtp.d_verify_qsa_idx = alloc_ws<float>(
                    uint64_t(spec.n_qsa_layers()) * M * mtp.qsa_idx_row_dim,
                    "spec.ws.verify_qsa_idx");
            }
            if (spec.n_gdn_layers() > 0) {
                const kern::GdnDims gdn_dims{
                    uint32_t(spec.gdn_key_dim),
                    uint32_t(spec.gdn_value_dim),
                    spec.gdn_qk_heads,
                    spec.gdn_v_heads,
                    weights_gdn_v_grouped,
                };
                mtp.gdn_scratch_stride = kern::gdn_scratch_layout(gdn_dims, mtp.max_M_win).total;
                mtp.d_gdn_verify_scratch = alloc_ws<float>(
                    uint64_t(spec.n_gdn_layers()) * mtp.max_verify_slots * mtp.gdn_scratch_stride,
                    "spec.ws.gdn_verify_scratch");
            }
            mtp.h_verify_meta = dev->alloc_host(sizeof(VerifyMetaBlock), "spec.h_verify_meta");
            std::memset(mtp.h_verify_meta.host, 0, sizeof(VerifyMetaBlock));
            mtp.h_verify_meta_alt =
                dev->alloc_host(sizeof(VerifyMetaBlock), "spec.h_verify_meta_alt");
            std::memset(mtp.h_verify_meta_alt.host, 0, sizeof(VerifyMetaBlock));
            mtp.d_verify_meta = alloc_ws<uint8_t>(sizeof(VerifyMetaBlock), "spec.ws.verify_meta");
            mtp.d_gdn_spans = reinterpret_cast<VerifyMetaBlock*>(mtp.d_verify_meta)->gdn_spans;
            mtp.d_seen_slots = alloc_ws<uint32_t>(M, "spec.ws.seen_slots");
            mtp.d_seen_tokens = alloc_ws<int32_t>(M, "spec.ws.seen_tokens");
            mtp.h_seen_slots = dev->alloc_host(M * sizeof(uint32_t), "spec.h_seen_slots");
            mtp.h_seen_tokens = dev->alloc_host(M * sizeof(int32_t), "spec.h_seen_tokens");
            mtp.ev_commit_h2d_done = dev->make_event();

            mtp.h_dist_meta = dev->alloc_host(sizeof(SpecDistMetaBlock), "spec.h_dist_meta");
            std::memset(mtp.h_dist_meta.host, 0, sizeof(SpecDistMetaBlock));
            mtp.d_dist_meta = alloc_ws<uint8_t>(sizeof(SpecDistMetaBlock), "spec.ws.dist_meta");
            const uint64_t dist_cap = kern::sparse_dist_out_capacity(uint32_t(M));
            mtp.h_dist_out = dev->alloc_host(dist_cap, "spec.h_dist_out");
            mtp.d_dist_out = alloc_ws<uint8_t>(dist_cap, "spec.ws.dist_out");
        }
        if (dflash.enabled) {
            const DFlash2Spec& ds = weights.dflash2.spec;
            const uint64_t B_blk = ds.block_size;
            const uint64_t E_prop = ds.n_proposals();
            const uint64_t K_sel = ds.selector_top_k;
            const uint64_t R_sel = ds.selector_rank;
            const uint64_t q_dim = ds.q_dim();
            const uint64_t kv_dim = ds.kv_dim();
            const uint64_t I_df = ds.intermediate_size;
            const uint64_t kp_out = ds.conv_proj_out_dim();

            dflash.d_tap_buf = alloc_ws<float>(M * ds.fc_in_dim(), "dflash2.ws.tap_buf");
            dflash.d_ctx_fc = alloc_ws<float>(M * H, "dflash2.ws.ctx_fc");
            dflash.d_ctx_h = alloc_ws<float>(M * H, "dflash2.ws.ctx_h");
            dflash.d_ctx_k = alloc_ws<float>(M * kv_dim, "dflash2.ws.ctx_k");
            dflash.d_ctx_v = alloc_ws<float>(M * kv_dim, "dflash2.ws.ctx_v");

            dflash.d_R = alloc_ws<float>(B_blk * H, "dflash2.ws.R");
            dflash.d_u = alloc_ws<float>(B_blk * H, "dflash2.ws.u");
            dflash.d_u_conv = alloc_ws<float>(B_blk * H, "dflash2.ws.u_conv");
            dflash.d_deltas = alloc_ws<float>(B_blk * kp_out, "dflash2.ws.deltas");
            dflash.d_q = alloc_ws<float>(B_blk * q_dim, "dflash2.ws.q");
            dflash.d_k = alloc_ws<float>(B_blk * kv_dim, "dflash2.ws.k");
            dflash.d_v = alloc_ws<float>(B_blk * kv_dim, "dflash2.ws.v");
            dflash.d_attn_out = alloc_ws<float>(B_blk * q_dim, "dflash2.ws.attn_out");
            dflash.d_y_sub = alloc_ws<float>(B_blk * H, "dflash2.ws.y_sub");
            dflash.d_gate = alloc_ws<float>(B_blk * I_df, "dflash2.ws.gate");
            dflash.d_up = alloc_ws<float>(B_blk * I_df, "dflash2.ws.up");
            dflash.d_h_out = alloc_ws<float>(B_blk * H, "dflash2.ws.h_out");

            dflash.d_sel_z = alloc_ws<float>(E_prop * R_sel, "dflash2.ws.sel_z");
            dflash.d_topk_ws = alloc_ws<uint8_t>(
                kern::dflash2_topk_ws_bytes(uint32_t(E_prop), uint32_t(V), uint32_t(K_sel)),
                "dflash2.ws.topk");
            dflash.d_cand_ids = alloc_ws<int32_t>(E_prop * K_sel, "dflash2.ws.cand_ids");
            dflash.d_cand_vals = alloc_ws<float>(E_prop * K_sel, "dflash2.ws.cand_vals");
            if (!weights.dflash2.codebooks_in_ram) {
                dflash.d_lattice = alloc_ws<float>(E_prop * K_sel * K_sel, "dflash2.ws.lattice");
            }
            dflash.d_draft_tokens = alloc_ws<int32_t>(E_prop, "dflash2.ws.draft_tokens");
            dflash.d_draft_probs = alloc_ws<double>(E_prop * K_sel, "dflash2.ws.draft_probs");
            dflash.d_anchor_tok = alloc_ws<int32_t>(1, "dflash2.ws.anchor_tok");
            dflash.d_rng_state = alloc_ws<uint64_t>(1, "dflash2.ws.rng_state");

            dflash.h_anchor_emb = dev->alloc_host(H * sizeof(float), "dflash2.h_anchor_emb");
            dflash.h_anchor_tok = dev->alloc_host(sizeof(int32_t), "dflash2.h_anchor_tok");
            dflash.h_cand_ids = dev->alloc_host(E_prop * K_sel * sizeof(int32_t), "dflash2.h_cand_ids");
            dflash.h_cand_vals = dev->alloc_host(E_prop * K_sel * sizeof(float), "dflash2.h_cand_vals");
            dflash.h_sel_z = dev->alloc_host(E_prop * R_sel * sizeof(float), "dflash2.h_sel_z");
            dflash.h_draft_toks = dev->alloc_host(E_prop * sizeof(int32_t), "dflash2.h_draft_toks");
            dflash.h_draft_probs = dev->alloc_host(E_prop * K_sel * sizeof(double), "dflash2.h_draft_probs");
            dflash.h_rng_state = dev->alloc_host(sizeof(uint64_t), "dflash2.h_rng_state");

            if (weights.dflash2.container == DFlash2ContainerKind::Fitq) {
                dflash.fitq_max_K = std::max<uint32_t>({ds.fc_in_dim(), uint32_t(H),
                                                        uint32_t(I_df), uint32_t(q_dim)});
                const uint64_t df_M = std::max<uint64_t>(M, B_blk);
                dflash.d_fitq_xt = alloc_ws<float>(df_M * dflash.fitq_max_K, "dflash2.ws.fitq_xt");
                dflash.d_fitq_aq = alloc_ws<int8_t>(df_M * dflash.fitq_max_K, "dflash2.ws.fitq_aq");
                dflash.d_fitq_amax = alloc_ws<float>(df_M, "dflash2.ws.fitq_amax");
                dflash.d_fitq_asum = alloc_ws<int32_t>(df_M, "dflash2.ws.fitq_asum");
            }
        }

        // Phase 4: Measure live VRAM AFTER Tier-G, KV pool, states, and decode workspaces
        // (DESIGN §4.2), then plan & load resident vs cold routed experts.
        uint64_t pf_headroom = 0ull;
        const char* ep_env = std::getenv("EMBER_ELASTIC_PREFILL");
        // Opt-in via EMBER_ELASTIC_PREFILL=1: borrowing/restoring ExpertCache slabs on every
        // prefill<->decode transition adds ~300 ms TTFT and slows interleaved c=2/4 & 256K PP.
        const bool elastic_prefill_cfg = (ep_env && std::strcmp(ep_env, "1") == 0);
        {
            const uint32_t cap_W = std::max<uint32_t>(
                1u, uint32_t(std::min<uint64_t>(cfg.prefill_chunk_size, cfg.max_ctx_tokens)));
            const uint64_t W64 = cap_W;
            uint64_t max_slot_b = 0ull;
            if (weight_src->kind() == ContainerKind::Fitq) {
                for (const auto& fm : weights.fitq_expert_metas) {
                    max_slot_b = std::max(max_slot_b, fm.max_expert_bytes);
                }
            } else {
                for (const auto& em : weights.expert_metas) {
                    max_slot_b = std::max(max_slot_b, em.slot_bytes);
                }
            }
            uint64_t pf_base =
                (W64 * hcd * 3ull + W64 * hclr + W64 * H * 2ull + W64 * spec.hc_streams +
                 W64 * 3ull) * sizeof(float);
            if (spec.ple.present) pf_base += W64 * H * sizeof(float);
            if (mtp.enabled) pf_base += W64 * H * sizeof(float);
            if (dflash.enabled) {
                const DFlash2Spec& ds = weights.dflash2.spec;
                pf_base += W64 * (uint64_t(ds.fc_in_dim()) + 2ull * H + 2ull * ds.kv_dim()) *
                           sizeof(float);
                if (weights.dflash2.container == DFlash2ContainerKind::Fitq) {
                    pf_base += W64 * dflash.fitq_max_K * (sizeof(float) + sizeof(int8_t)) +
                               W64 * (sizeof(float) + sizeof(int32_t));
                }
            }
            if (weight_src->kind() == ContainerKind::Fitq) {
                pf_base += W64 * fitq_max_K * (sizeof(float) + sizeof(int8_t)) +
                           W64 * (sizeof(float) + sizeof(int32_t)) +
                           W64 * (2ull * spec.f_shared + 2ull * H) * sizeof(float);
            }

            uint64_t max_union = 0ull;
            if (spec.ple.present) {
                max_union = std::max<uint64_t>(
                    max_union, (W64 * hcd * 4ull + W64 * H) * sizeof(float) + 2048ull);
            }
            if (spec.n_gdn_layers() > 0) {
                const kern::GdnDims gd{uint32_t(spec.gdn_key_dim), uint32_t(spec.gdn_value_dim),
                                       spec.gdn_qk_heads, spec.gdn_v_heads,
                                       weights_gdn_v_grouped};
                const uint64_t u_gdn =
                    (W64 * (spec.gdn_conv_dim + 2ull * spec.gdn_value_dim + 2ull * spec.gdn_v_heads)) *
                        sizeof(float) +
                    kern::gdn_prefill_workspace_bytes(gd, cap_W) + 2048ull;
                max_union = std::max(max_union, u_gdn);
            }
            if (spec.n_qsa_layers() > 0 || mtp.enabled) {
                const kern::QsaConfig qcfg = kern::QsaConfig::from_spec(
                    spec.n_qsa_layers() > 0 ? spec : mtp.mtp_spec, 0, cfg.kv_type);
                const uint64_t idx_q_dim = uint64_t(spec.indexer_heads) * spec.indexer_dim;
                const uint64_t idx_k_dim = spec.indexer_dim;
                const uint64_t out_k_dim = uint64_t(spec.qsa_heads) * spec.qsa_head_dim_v;
                const uint64_t u_qsa =
                    (W64 * (spec.qsa_q_dim + spec.qsa_kv_dim + spec.qsa_v_dim +
                            2ull * (idx_q_dim + idx_k_dim) + out_k_dim)) * sizeof(float) +
                    kern::qsa_prefill_workspace_bytes(qcfg, cap_W, cfg.max_ctx_tokens) + 4096ull;
                max_union = std::max(max_union, u_qsa);
            }
            {
                uint64_t pf_moe_b = kern::moe_prefill_workspace_bytes(
                    cap_W, spec.n_experts, spec.n_experts_used, spec.hidden, spec.f_expert);
                if (weight_src->kind() == ContainerKind::Fitq) {
                    pf_moe_b = std::max(pf_moe_b,
                                        kern::fitq_moe_prefill_scratch_bytes(
                                            cap_W, spec.n_experts_used, uint32_t(H), spec.f_expert,
                                            spec.n_experts));
                }
                const uint64_t u_moe =
                    pf_moe_b +
                    W64 * (spec.n_experts + 2ull * spec.n_experts_used) * sizeof(float) + 2048ull;
                max_union = std::max(max_union, u_moe);
            }
            const size_t slot_elem_b = (weight_src->kind() == ContainerKind::Fitq)
                                           ? sizeof(kern::FitqMoESlot)
                                           : sizeof(kern::MoESlot);
            const uint64_t pf_stage = 2ull * uint64_t(PrefillScratch::kStageB) * max_slot_b +
                2ull * uint64_t(spec.n_experts + 1u) * slot_elem_b;
            const uint64_t mb_extra = M * H * sizeof(float);
            // Include 256 MiB allocator/alignment headroom (384 MiB for DFlash2 hipGraph
            // pools + live vision encoding) so AMDGPU TTM never rides 100% VRAM while
            // preserving maximum VRAM for ExpertCache resident experts.
            const uint64_t alloc_cushion = dflash.enabled ? (384ull << 20) : (256ull << 20);
            pf.estimated_vram_bytes = pf_base + max_union + pf_stage;
            pf.alloc_cushion_bytes = alloc_cushion;
            pf_headroom = elastic_prefill_cfg
                              ? (mb_extra + alloc_cushion)
                              : (pf.estimated_vram_bytes + mb_extra + alloc_cushion);
        }

        // Optional 2-bit Walsh-Hadamard screened LM head (built BEFORE ExpertCache so
        // ExpertCache sees exact live free VRAM). EMBER_HEAD_SCREEN=0 disables.
        {
            const char* hs_env = std::getenv("EMBER_HEAD_SCREEN");
            const bool hs_want = !(hs_env && std::strcmp(hs_env, "0") == 0);
            const bool hs_supported =
                weights.lm_head.is_fitq
                    ? kern::head_screen_supported_fitq(weights.lm_head.fitq, uint32_t(V),
                                                       uint32_t(H), weights.lm_head.rot_in,
                                                       weights.lm_head.dev_in_signs)
                    : kern::head_screen_supported_gguf(weights.lm_head.type, uint32_t(V),
                                                       uint32_t(H), weights.lm_head.side);
            const uint64_t hs_bytes = kern::head_screen_vram_bytes(uint32_t(V), uint32_t(H));
            uint64_t hs_free = 0ull, hs_total = 0ull;
            dev->vram_usage(hs_free, hs_total);
            const bool hs_vram_ok =
                (cfg.vram_cap_gib <= 0.0 || cfg.vram_cap_gib >= 4.0) &&
                (hs_free > hs_bytes + (512ull << 20));

            // Never let the 2-bit head screen (~123 MiB) push an otherwise 100%-resident
            // model over the fits_all threshold into hybrid cold-expert spill.
            bool hs_breaks_resident = false;
            if (hs_want && hs_supported && hs_vram_ok) {
                uint64_t reserve_b = 0ull;
                if (cfg.vram_reserve_mib > 0u) {
                    reserve_b = cfg.vram_reserve_mib << 20;
                } else if (dev->info().is_wsl) {
                    const uint64_t wsl_default = 1536ull << 20;
                    reserve_b = (hs_total > 0ull) ? std::min<uint64_t>(wsl_default, hs_total / 6ull)
                                                  : wsl_default;
                } else {
                    const uint64_t native_default = 1024ull << 20;
                    reserve_b = (hs_total > 0ull)
                                    ? std::min<uint64_t>(native_default, hs_total / 8ull)
                                    : native_default;
                }
                const uint64_t trk_tot = dev->tracker().live_bytes();
                const uint64_t trk_pin = dev->tracker().live_bytes(rt::MemClass::PinnedHost);
                const uint64_t used_v = (trk_tot > trk_pin) ? (trk_tot - trk_pin) : 0ull;
                uint64_t eff_free = (hs_free > reserve_b) ? (hs_free - reserve_b) : 0ull;
                if (cfg.vram_cap_gib > 0.0) {
                    const uint64_t cap_b = uint64_t(cfg.vram_cap_gib * double(1ull << 30));
                    const uint64_t cap_avail = (cap_b > used_v) ? (cap_b - used_v) : 0ull;
                    eff_free = std::min(eff_free, cap_avail);
                }
                uint64_t all_exp_req = 0ull;
                if (weight_src->kind() == ContainerKind::Fitq) {
                    for (uint32_t il = 0; il < spec.n_layers && il < weights.fitq_expert_metas.size(); ++il) {
                        all_exp_req += weights.fitq_expert_metas[il].total_expert_bytes;
                    }
                    all_exp_req += uint64_t(spec.n_layers) * uint64_t(spec.n_experts + 1u) *
                                   sizeof(kern::FitqMoESlot);
                } else {
                    for (uint32_t il = 0; il < spec.n_layers && il < weights.expert_metas.size(); ++il) {
                        const auto& m = weights.expert_metas[il];
                        all_exp_req += uint64_t(spec.n_experts) *
                                       (m.gate_bytes + m.up_bytes + m.down_bytes);
                    }
                    all_exp_req += uint64_t(spec.n_layers) * uint64_t(spec.n_experts + 1u) *
                                   sizeof(kern::MoESlot);
                }
                const uint64_t hs_budget = hs_bytes + (64ull << 20);
                if (all_exp_req > 0ull && all_exp_req <= eff_free &&
                    (eff_free < hs_budget || all_exp_req > eff_free - hs_budget)) {
                    hs_breaks_resident = true;
                    std::fprintf(stderr,
                                 "[ember] 2-bit screened LM head skipped (would break 100%% "
                                 "expert residency); using full LM head\n");
                }
            }

            if (hs_want && hs_supported && hs_vram_ok && !hs_breaks_resident &&
                dev->info().host_tiered_capable()) {
                try {
                    kern::HeadScreenConfig hcfg{};
                    hcfg.V = uint32_t(V);
                    hcfg.H = uint32_t(H);
                    hcfg.top_k = 24u;
                    hcfg.is_fitq = weights.lm_head.is_fitq;
                    hcfg.gguf_type = weights.lm_head.type;
                    hcfg.weight_ptr = weights.lm_head.ptr;
                    hcfg.side = weights.lm_head.side;
                    hcfg.fitq = weights.lm_head.fitq;
                    kern::head_screen_build(*dev, stream, hcfg, head_screen);
                    std::fprintf(stderr,
                                 "[ember] 2-bit screened LM head enabled (%.1f MiB VRAM, "
                                 "top_k=%u exact, rest_mean=%.4f)\n",
                                 double(head_screen.vram_bytes) / double(1ull << 20),
                                 head_screen.cfg.top_k, double(head_screen.rest_mean));
                } catch (const std::exception& e) {
                    head_screen.release(dev.get());
                    std::fprintf(stderr,
                                 "[ember] 2-bit screened LM head skipped (%s); using full LM head\n",
                                 e.what());
                }
            }
        }

        // Phase 3 host budget (quant-agnostic): both KV pools are built above,
        // so reserve their host cold-store bytes against the total host budget
        // before the expert cache sizes its anonymous cold-expert store.
        // host_budget_gib == 0 (or negative) = auto, resolved inside ExpertCache.
        const uint64_t host_kv_bytes =
            (pool ? pool->cold_store_bytes() : 0ull) +
            (mtp.enabled && mtp.pool ? mtp.pool->cold_store_bytes() : 0ull);
        const uint64_t host_budget_bytes =
            cfg.host_budget_gib > 0.0
                ? uint64_t(cfg.host_budget_gib * double(1ull << 30))
                : 0ull;
        if (weight_src->kind() == ContainerKind::Fitq) {
            hybrid.expert_cache.init_fitq(*dev, spec, weights.fitq_expert_metas,
                                          weights.host_fitq_experts, cfg.vram_cap_gib,
                                          cfg.vram_reserve_mib, pf_headroom,
                                          cfg.expert_profile_path, cfg.online_lfu,
                                          cfg.warm_cold_experts, host_budget_bytes,
                                          host_kv_bytes, cfg.host_cold_anon,
                                          mem_avail_before_kv);
        } else {
            hybrid.expert_cache.init(*dev, *weight_src->as_gguf(), spec, weights.expert_metas,
                                     weights.host_experts, cfg.vram_cap_gib, cfg.vram_reserve_mib,
                                     pf_headroom, cfg.expert_profile_path, cfg.online_lfu,
                                     cfg.warm_cold_experts, host_budget_bytes, host_kv_bytes,
                                     cfg.host_cold_anon, mem_avail_before_kv);
        }
        for (uint32_t il = 0; il < spec.n_layers; ++il) {
            weights.layers[il].moe_slots_dev = hybrid.expert_cache.moe_slots_dev(il);
        }
        pf.elastic_enabled = elastic_prefill_cfg && hybrid.expert_cache.is_hybrid();
        {
            const uint64_t tracked_total = dev->tracker().live_bytes();
            const uint64_t tracked_pinned = dev->tracker().live_bytes(rt::MemClass::PinnedHost);
            pf.vram_ceiling_bytes =
                (tracked_total > tracked_pinned) ? (tracked_total - tracked_pinned) : 0ull;
        }

        if (hybrid.expert_cache.is_hybrid()) {
            hybrid.cpu_moe = std::make_unique<cpu::CpuMoeExecutor>(cfg.cpu_threads);
            hybrid.copy_stream = dev->make_stream();
            for (uint32_t i = 0; i < HybridRuntime::kPromoteRing; ++i) {
                hybrid.ev_router_ready[i] = dev->make_event();
                hybrid.ev_mailbox_d2h[i] = dev->make_event();
                hybrid.ev_cold_done[i] = dev->make_event();
                hybrid.ev_layer_moe_done[i] = dev->make_event();
                hybrid.ev_promote_done[i] = dev->make_event();
            }
            hybrid.h_mb_ids = dev->alloc_host(M * spec.n_experts_used * sizeof(int32_t),
                                              "hybrid.mb_ids");
            hybrid.h_mb_weights = dev->alloc_host(M * spec.n_experts_used * sizeof(float),
                                                  "hybrid.mb_weights");
            hybrid.h_mb_mix = dev->alloc_host(M * H * sizeof(float), "hybrid.mb_mix");
            hybrid.h_mb_y_cold = dev->alloc_host(M * H * sizeof(float), "hybrid.mb_y_cold");
            hybrid.d_y_cold = alloc_ws<float>(M * H, "hybrid.d_y_cold");
            start_hybrid_doorbell();
        }

        sync->record_and_sync(stream);
    }

    void start_hybrid_doorbell() {
        const char* env_db = std::getenv("EMBER_HYBRID_DOORBELL");
        if (env_db && std::strcmp(env_db, "0") == 0) return;
        if (!dev || !dev->info().have_hip || !dev->info().can_map_host_memory) return;
        if (spec.hidden > detail::kDoorbellMaxH || spec.n_experts_used > detail::kDoorbellMaxK) {
            return;
        }
        hybrid.h_doorbell = dev->alloc_host_mapped_coherent(sizeof(detail::HybridDoorbell),
                                                            "hybrid.doorbell");
        if (!hybrid.h_doorbell.mapped || !hybrid.h_doorbell.dev) {
            if (hybrid.h_doorbell.host) dev->free_host(hybrid.h_doorbell);
            return;
        }
        std::memset(hybrid.h_doorbell.host, 0, sizeof(detail::HybridDoorbell));
        hybrid.d_doorbell = static_cast<detail::HybridDoorbell*>(hybrid.h_doorbell.dev);
        hybrid.d_db_state = alloc_ws<uint32_t>(3u, "hybrid.db_state");
        detail::hip_zero_async(stream, hybrid.d_db_state, 3ull * sizeof(uint32_t));
        sync->record_and_sync(stream);

        hybrid.doorbell_misses.reserve(spec.n_layers);
        hybrid.doorbell_stop.store(false, std::memory_order_relaxed);
        hybrid.doorbell_spinning.store(false, std::memory_order_relaxed);

        auto* h_db = static_cast<detail::HybridDoorbell*>(hybrid.h_doorbell.host);
        hybrid.doorbell_thread = std::thread([this, h_db]() {
            using HClk = std::chrono::steady_clock;
            uint32_t cur_seq = 0u;
            const uint32_t E = spec.n_experts;
            const uint32_t F = spec.f_expert;
            for (;;) {
                if (!hybrid.doorbell_spinning.load(std::memory_order_acquire)) {
                    std::unique_lock<std::mutex> lk(hybrid.doorbell_mu);
                    hybrid.doorbell_cv.wait(lk, [&]() {
                        return hybrid.doorbell_spinning.load(std::memory_order_acquire) ||
                               hybrid.doorbell_stop.load(std::memory_order_acquire);
                    });
                    if (hybrid.doorbell_stop.load(std::memory_order_acquire)) break;
                }
                if (hybrid.doorbell_stop.load(std::memory_order_acquire)) break;

                const uint32_t g = __atomic_load_n(&h_db->seq_gpu, __ATOMIC_ACQUIRE);
                if (g <= cur_seq) {
#if defined(__x86_64__) || defined(_M_X64)
                    __builtin_ia32_pause();
#endif
                    continue;
                }
                cur_seq = g;

                const auto tc0 = hybrid.prof.on ? HClk::now() : HClk::time_point{};
                const uint32_t il = h_db->layer;
                const uint32_t M_cur = h_db->M;
                const uint32_t k_cur = h_db->k;
                const uint32_t H_cur = h_db->H;
                const detail::LayerWeights& lw = weights.layers[il];

                cpu::CpuMoeStats cstats{};
                if (lw.has_fitq_experts) {
                    cpu::CpuFitqMoeTask ftask{};
                    ftask.experts = hybrid.expert_cache.host_fitq_experts(il).data();
                    ftask.resident_mask = hybrid.expert_cache.resident_mask(il);
                    ftask.gu_in_signs = weights.fitq_expert_metas[il].gu_in_signs;
                    ftask.gu_rot_in = weights.fitq_expert_metas[il].gu_rot_in;
                    ftask.x = h_db->mix;
                    ftask.ids = h_db->ids;
                    ftask.weights = h_db->weights;
                    ftask.y_cold = h_db->y_cold;
                    ftask.M = M_cur;
                    ftask.topk = k_cur;
                    ftask.H = H_cur;
                    ftask.F = F;
                    cstats = hybrid.cpu_moe->run_fitq(ftask);
                } else {
                    cpu::CpuMoeTask task{};
                    task.gu_type = lw.expert_type;
                    task.down_type = lw.expert_down_type;
                    task.experts = hybrid.expert_cache.host_experts(il).data();
                    task.resident_mask = hybrid.expert_cache.resident_mask(il);
                    task.ids = h_db->ids;
                    task.weights = h_db->weights;
                    task.x = h_db->mix;
                    task.y_cold = h_db->y_cold;
                    task.M = M_cur;
                    task.E = E;
                    task.k = k_cur;
                    task.H = H_cur;
                    task.F = F;
                    cstats = hybrid.cpu_moe->run(task);
                }

                // Snapshot cold-miss IDs BEFORE releasing seq_cpu so the GPU cannot
                // overwrite h_db->ids on the next layer while we copy them.
                if (hybrid.doorbell_misses.size() < spec.n_layers) {
                    HybridRuntime::DbMissRec rec{};
                    rec.il = il;
                    rec.n_ids = M_cur * k_cur;
                    std::memcpy(rec.ids, h_db->ids, size_t(rec.n_ids) * sizeof(int32_t));
                    hybrid.doorbell_misses.push_back(rec);
                }

                std::atomic_thread_fence(std::memory_order_release);
                __atomic_store_n(&h_db->seq_cpu, cur_seq, __ATOMIC_RELEASE);
                if (hybrid.prof.on) {
                    const auto tc1 = HClk::now();
                    hybrid.prof.doorbell_rings += 1;
                    hybrid.prof.rows += M_cur;
                    hybrid.prof.cold_evals += cstats.cold_expert_evals;
                    hybrid.prof.cold_unique += cstats.cold_unique_experts;
                    hybrid.prof.cpu_ms +=
                        std::chrono::duration<double, std::milli>(tc1 - tc0).count();
                }
            }
        });

        hybrid.doorbell_ready = true;
        std::fprintf(stderr,
                     "[ember] hybrid GPU<->CPU doorbell enabled (mapped coherent, zero per-layer host sync)\n");
    }

    void stop_hybrid_doorbell() {
        if (!hybrid.doorbell_ready) return;
        hybrid.doorbell_ready = false;
        hybrid.doorbell_stop.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(hybrid.doorbell_mu);
            hybrid.doorbell_spinning.store(false, std::memory_order_release);
        }
        hybrid.doorbell_cv.notify_all();
        if (hybrid.doorbell_thread.joinable()) {
            hybrid.doorbell_thread.join();
        }
        if (hybrid.h_doorbell.host && dev) {
            try {
                dev->free_host(hybrid.h_doorbell);
            } catch (...) {
            }
        }
        hybrid.d_doorbell = nullptr;
    }

    void doorbell_begin_step(uint32_t M_step, uint32_t n_hybrid_layers) {
        hybrid.doorbell_misses.clear();
        hybrid.doorbell_step_M = M_step;
        hybrid.doorbell_step_layers = n_hybrid_layers;
        if (hybrid.cpu_moe) hybrid.cpu_moe->set_active_step(true);
        {
            std::lock_guard<std::mutex> lk(hybrid.doorbell_mu);
            hybrid.doorbell_spinning.store(true, std::memory_order_release);
        }
        hybrid.doorbell_cv.notify_one();
    }

    void doorbell_end_step(bool drain_lfu) {
        hybrid.doorbell_spinning.store(false, std::memory_order_release);
        if (hybrid.cpu_moe) hybrid.cpu_moe->set_active_step(false);
        if (drain_lfu) {
            const uint32_t missed_layers = uint32_t(hybrid.doorbell_misses.size());
            const uint32_t hit_layers =
                (hybrid.doorbell_step_layers > missed_layers)
                    ? (hybrid.doorbell_step_layers - missed_layers)
                    : 0u;
            if (hit_layers > 0u) {
                hybrid.expert_cache.record_gpu_hits(
                    uint64_t(hit_layers) * hybrid.doorbell_step_M * spec.n_experts_used);
            }
            if (!hybrid.doorbell_misses.empty()) {
                const uint32_t ring = hybrid.promote_ring++ & (HybridRuntime::kPromoteRing - 1u);
                bool any_promoted = false;
                for (const auto& rec : hybrid.doorbell_misses) {
                    if (hybrid.expert_cache.record_and_maybe_promote(
                            rec.il, rec.ids, rec.n_ids, hybrid.copy_stream, nullptr,
                            hybrid.ev_promote_done[ring])) {
                        any_promoted = true;
                    }
                }
                if (any_promoted) {
                    hybrid.has_pending_promote = true;
                    hybrid.pending_promote_idx = ring;
                }
            }
        }
        hybrid.doorbell_misses.clear();
    }

    void wait_pending_promote_on_stream() {
        if (hybrid.has_pending_promote) {
            dev->wait_event(stream, hybrid.ev_promote_done[hybrid.pending_promote_idx]);
            hybrid.has_pending_promote = false;
        }
    }

    void sync_dflash_slot_meta(uint32_t slot) {
        auto* hm = static_cast<kern::DFlash2SlotMeta*>(dflash.h_slot_meta.host);
        hm[slot] = dflash.slot_meta_host[slot];
        dev->memcpy_h2d(dflash.d_slot_meta + slot, &hm[slot], sizeof(kern::DFlash2SlotMeta),
                        stream);
    }

    struct DoorbellStepGuard {
        Impl& impl;
        bool  active = false;
        DoorbellStepGuard(Impl& im, bool enable, uint32_t M_step, uint32_t n_hybrid_layers)
            : impl(im), active(enable) {
            if (active) impl.doorbell_begin_step(M_step, n_hybrid_layers);
        }
        void finish(bool drain_lfu = true) {
            if (!active) return;
            active = false;
            impl.doorbell_end_step(drain_lfu);
        }
        ~DoorbellStepGuard() {
            if (!active) return;
            // Exception unwind safety: ensure GPU stream finished before sleeping worker.
            try {
                if (impl.dev && impl.stream) impl.dev->sync_stream(impl.stream);
            } catch (...) {
            }
            impl.doorbell_end_step(false);
        }
    };

    // Phase 4: Execute GPU+CPU overlapped hybrid MoE after router_logits + router_select.
    // When `moe_frag_key != nullptr`, router already ran inside the pre-MoE graph fragment and
    // GPU hot+shared moe_block_split is launched via its per-layer hipGraph fragment.
    void run_hybrid_moe_post_router(uint32_t il, uint32_t M_cur,
                                    const HybridFragKey* moe_frag_key) {
        const detail::LayerWeights& lw = weights.layers[il];
        const uint32_t E = spec.n_experts;
        const uint32_t k = spec.n_experts_used;
        const uint32_t H = spec.hidden;
        const uint32_t F = spec.f_expert;

        using HClk = std::chrono::steady_clock;
        const auto th0 = hybrid.prof.on ? HClk::now() : HClk::time_point{};
        // One ring index for all five cross-stream events of this layer. Reusing a
        // single event object across layers lets a wait bind to the next layer's
        // record (run 3); the ring makes every layer's handshake distinct.
        const uint32_t ring = hybrid.promote_ring++ & (HybridRuntime::kPromoteRing - 1u);

        // 1. Signal router completion & kick off async D2H mailbox (ids, weights, mix) on copy_stream
        dev->record_event(hybrid.ev_router_ready[ring], stream);
        dev->wait_event(hybrid.copy_stream, hybrid.ev_router_ready[ring]);
        dev->memcpy_d2h(hybrid.h_mb_ids.host, d_moe_ids,
                        uint64_t(M_cur) * k * sizeof(int32_t), hybrid.copy_stream);
        dev->memcpy_d2h(hybrid.h_mb_weights.host, d_moe_weights,
                        uint64_t(M_cur) * k * sizeof(float), hybrid.copy_stream);
        dev->memcpy_d2h(hybrid.h_mb_mix.host, d_mix,
                        uint64_t(M_cur) * H * sizeof(float), hybrid.copy_stream);
        dev->record_event(hybrid.ev_mailbox_d2h[ring], hybrid.copy_stream);

        // 2. Wait for any previous layer's async promotion copy before reading moe_slots_dev
        if (hybrid.has_pending_promote) {
            dev->wait_event(stream, hybrid.ev_promote_done[hybrid.pending_promote_idx]);
            hybrid.has_pending_promote = false;
        }

        // 3. Immediately launch GPU hot experts + shared expert (cold slots have gate==null)
        auto emit_gpu_moe = [&]() {
            if (lw.has_fitq_experts) {
                run_fitq_moe_and_shexp(il, lw.moe_slots_dev, d_moe_ids, d_moe_weights, d_mix, d_y,
                                       d_moe_ws, M_cur, /*run_shared=*/true,
                                       /*use_pf_bufs=*/false);
            } else {
                const uint32_t side_bk = weights.expert_metas[il].side_block_k;
                kern::moe_block_split(*dev, stream, lw.expert_type, lw.expert_down_type,
                                      lw.shared_type, lw.shared_down_type, lw.moe_slots_dev,
                                      d_moe_ids, d_moe_weights, d_mix, lw.shared_gate_bf16, d_y,
                                      d_moe_ws, M_cur, E, k, H, F, side_bk);
            }
        };
        if (moe_frag_key != nullptr) {
            run_hybrid_frag(*moe_frag_key, emit_gpu_moe);
        } else {
            emit_gpu_moe();
        }

        // 4. Overlapped on CPU: wait for mailbox D2H, compute cold experts in ascending order
        const auto tw0 = hybrid.prof.on ? HClk::now() : HClk::time_point{};
        dev->sync_event(hybrid.ev_mailbox_d2h[ring]);
        const auto tw1 = hybrid.prof.on ? HClk::now() : HClk::time_point{};
        auto* h_ids = static_cast<const int32_t*>(hybrid.h_mb_ids.host);
        auto* h_wts = static_cast<const float*>(hybrid.h_mb_weights.host);
        auto* h_mix = static_cast<const float*>(hybrid.h_mb_mix.host);
        auto* h_ycold = static_cast<float*>(hybrid.h_mb_y_cold.host);

        cpu::CpuMoeStats cstats{};
        if (lw.has_fitq_experts) {
            cpu::CpuFitqMoeTask ftask{};
            ftask.experts = hybrid.expert_cache.host_fitq_experts(il).data();
            ftask.resident_mask = hybrid.expert_cache.resident_mask(il);
            ftask.gu_in_signs = weights.fitq_expert_metas[il].gu_in_signs;
            ftask.gu_rot_in = weights.fitq_expert_metas[il].gu_rot_in;
            ftask.x = h_mix;
            ftask.ids = h_ids;
            ftask.weights = h_wts;
            ftask.y_cold = h_ycold;
            ftask.M = M_cur;
            ftask.topk = k;
            ftask.H = H;
            ftask.F = F;
            cstats = hybrid.cpu_moe->run_fitq(ftask);
        } else {
            cpu::CpuMoeTask task{};
            task.gu_type = lw.expert_type;
            task.down_type = lw.expert_down_type;
            task.experts = hybrid.expert_cache.host_experts(il).data();
            task.resident_mask = hybrid.expert_cache.resident_mask(il);
            task.ids = h_ids;
            task.weights = h_wts;
            task.x = h_mix;
            task.y_cold = h_ycold;
            task.M = M_cur;
            task.E = E;
            task.k = k;
            task.H = H;
            task.F = F;
            cstats = hybrid.cpu_moe->run(task);
        }
        if (hybrid.prof.on) {
            const auto tc1 = HClk::now();
            auto& hp = hybrid.prof;
            hp.layers += 1;
            hp.rows += M_cur;
            hp.by_M[std::min<uint32_t>(M_cur, 16u)] += 1;
            hp.cold_evals += cstats.cold_expert_evals;
            hp.cold_unique += cstats.cold_unique_experts;
            hp.wait_mailbox_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();
            hp.cpu_ms += std::chrono::duration<double, std::milli>(tc1 - tw1).count();
            hp.layer_host_ms += std::chrono::duration<double, std::milli>(tc1 - th0).count();
        }

        // 5. Async H2D cold sum + event-split handoff to compute_stream
        if (cstats.cold_expert_evals > 0u) {
            dev->memcpy_h2d(hybrid.d_y_cold, h_ycold, uint64_t(M_cur) * H * sizeof(float),
                            hybrid.copy_stream);
            dev->record_event(hybrid.ev_cold_done[ring], hybrid.copy_stream);
            sync->arm_host_event(hybrid.ev_cold_done[ring]);
            sync->wait_host_event(stream);
            detail::hip_add_f32(stream, d_y, hybrid.d_y_cold, uint64_t(M_cur) * H);
        }

        // 6. Online LFU update + optional async hot-swap promotion (after layer MoE finishes)
        dev->record_event(hybrid.ev_layer_moe_done[ring], stream);
        if (hybrid.expert_cache.record_and_maybe_promote(
                il, h_ids, M_cur * k, hybrid.copy_stream,
                hybrid.ev_layer_moe_done[ring], hybrid.ev_promote_done[ring])) {
            hybrid.has_pending_promote = true;
            hybrid.pending_promote_idx = ring;
        }
    }

    // Phase 4: Execute one MoE decode layer (resident fast path OR GPU+CPU overlapped hybrid).
    void run_moe_decode_layer(uint32_t il, uint32_t M_cur, bool graph_mode) {
        const detail::LayerWeights& lw = weights.layers[il];
        const uint32_t E = spec.n_experts;
        const uint32_t k = spec.n_experts_used;
        const uint32_t H = spec.hidden;
        const uint32_t F = spec.f_expert;

        if (!hybrid.expert_cache.is_hybrid() || hybrid.expert_cache.layer_all_resident(il)) {
            if (lw.has_fitq_experts) {
                kern::router_topk_ws(*dev, stream, lw.router_bf16, d_mix, d_router_logits, d_moe_ids,
                                     d_moe_weights, M_cur, E, H, k);
                run_fitq_moe_and_shexp(il, lw.moe_slots_dev, d_moe_ids, d_moe_weights, d_mix, d_y,
                                       d_moe_ws, M_cur, /*run_shared=*/true,
                                       /*use_pf_bufs=*/false);
            } else {
                const uint32_t side_bk = weights.expert_metas[il].side_block_k;
                kern::router_logits(*dev, stream, lw.router_bf16, d_mix, d_router_logits, M_cur, E, H);
                kern::moe_block_from_logits_split(*dev, stream, lw.expert_type, lw.expert_down_type,
                                                  lw.shared_type, lw.shared_down_type,
                                                  lw.moe_slots_dev, d_router_logits, d_moe_ids,
                                                  d_moe_weights, d_mix, lw.shared_gate_bf16, d_y,
                                                  d_moe_ws, M_cur, E, k, H, F, side_bk);
            }
            return;
        }

        (void)graph_mode;
        kern::router_logits(*dev, stream, lw.router_bf16, d_mix, d_router_logits, M_cur, E, H);
        kern::router_select(*dev, stream, d_router_logits, d_moe_ids, d_moe_weights, M_cur, E, k);
        if (hybrid.doorbell_can_run(M_cur)) {
            detail::hip_hybrid_doorbell_ring(stream, hybrid.d_doorbell, hybrid.d_db_state,
                                             lw.moe_slots_dev, lw.has_fitq_experts,
                                             d_moe_ids, d_moe_weights, d_mix,
                                             il, M_cur, k, H, E);
            if (lw.has_fitq_experts) {
                run_fitq_moe_and_shexp(il, lw.moe_slots_dev, d_moe_ids, d_moe_weights, d_mix, d_y,
                                       d_moe_ws, M_cur, /*run_shared=*/true,
                                       /*use_pf_bufs=*/false);
            } else {
                const uint32_t side_bk = weights.expert_metas[il].side_block_k;
                kern::moe_block_split(*dev, stream, lw.expert_type, lw.expert_down_type,
                                      lw.shared_type, lw.shared_down_type, lw.moe_slots_dev,
                                      d_moe_ids, d_moe_weights, d_mix, lw.shared_gate_bf16, d_y,
                                      d_moe_ws, M_cur, E, k, H, F, side_bk);
            }
            detail::hip_hybrid_doorbell_wait_add(stream, hybrid.d_doorbell, hybrid.d_db_state,
                                                 d_y, M_cur, H);
            return;
        }
        run_hybrid_moe_post_router(il, M_cur, nullptr);
    }

    void reset_slot(uint32_t slot) {
        if (slot >= cfg.max_slots) {
            throw std::runtime_error("engine::reset_slot: invalid slot " + std::to_string(slot));
        }
        sync->record_and_sync(stream);
        mtp.has_pending_commit_h2d = false;
        pool->free_slot(slot);
        detail::hip_zero_async(stream, states->slot_ptr(slot), states->slot_bytes());
        detail::hip_zero_async(stream, d_slot_seen + size_t(slot) * spec.vocab,
                               uint64_t(spec.vocab) * sizeof(int32_t));
        if (spec.ple.present && ple_hashers[slot]) {
            ple_hashers[slot]->reset();
        }
        if (mtp.enabled) {
            mtp.pool->free_slot(slot);
            detail::hip_zero_async(stream, mtp.states->slot_ptr(slot), mtp.states->slot_bytes());
            detail::hip_zero_async(stream, mtp.d_last_hidden + size_t(slot) * spec.hc_dim,
                                   uint64_t(spec.hc_dim) * sizeof(float));
            mtp.slot_ema[slot] = 0.75f;
            mtp.slot_acc_ema[slot] = 3.0f;
            mtp.slot_draft_ema[slot] = 4.0f;
            mtp.slot_cur_draft[slot] = std::min<uint32_t>(2u, cfg.mtp_max_draft);
            mtp.slot_skip_rounds[slot] = 0u;
            mtp.slot_skip_limit[slot] = 12u;
        }
        if (dflash.enabled) {
            detail::hip_zero_async(stream, dflash.slot_ring_ptr(slot), dflash.ring_slot_bytes);
            dflash.slot_meta_host[slot] = kern::DFlash2SlotMeta{};
            dflash.slot_kv_pos_u64[slot] = 0ull;
            sync_dflash_slot_meta(slot);
            dflash.slot_acc_ema[slot] = 4.0f;
            dflash.slot_draft_ema[slot] = 5.0f;
            dflash.slot_cur_verify_B[slot] = dflash.max_verify;
            dflash.slot_skip_rounds[slot] = 0u;
            dflash.slot_skip_limit[slot] = 12u;
        }
        slot_steps[slot] = 0;
        slot_rope_delta[slot] = 0;
        slot_open_blk_pos[slot] = {0, 0, 0};
        slot_open_blk_valid[slot] = 0u;
        mtp_open_blk_pos[slot] = {0, 0, 0};
        mtp_open_blk_valid[slot] = 0u;
        slot_tok_history[slot].clear();
        slot_ngram_index[slot].clear();
        sync->record_and_sync(stream);
    }

    // Phase D3: Run one DFlash2 linear projection (BF16 safetensors OR FITQ t6/plain8).
    void run_dflash2_linear(const DFlash2LinearWeight& w, const float* x, float* y, uint32_t M,
                            bool use_pf_bufs = false) {
        if (!w.is_fitq) {
            if (M <= 16u) {
                kern::gemv(*dev, stream, w.type, w.ptr, kern::SideScale{}, x, kern::XKind::F32, y,
                           M, w.N, w.K);
            } else {
                kern::gemm(*dev, stream, w.type, w.ptr, kern::SideScale{}, x, kern::XKind::F32, y,
                           M, w.N, w.K);
            }
            return;
        }
        float*   xt = use_pf_bufs ? pf.d_df_fitq_xt : dflash.d_fitq_xt;
        int8_t*  aq = use_pf_bufs ? pf.d_df_fitq_aq : dflash.d_fitq_aq;
        float*   amax = use_pf_bufs ? pf.d_df_fitq_amax : dflash.d_fitq_amax;
        int32_t* asum = use_pf_bufs ? pf.d_df_fitq_asum : dflash.d_fitq_asum;
        kern::fitq_had_in_a8(*dev, stream, x, w.K, M, w.K, w.dev_in_signs, w.rot_in, xt, aq, amax,
                             asum);
        kern::FitqAct act{aq, amax, asum, w.K};
        if (M <= 16u) {
            kern::fitq_gemv(*dev, stream, w.fitq, act, y, M, w.N, w.K);
        } else {
            kern::fitq_gemm(*dev, stream, w.fitq, act, y, M, w.N, w.K);
        }
    }

    // Phase D3: Materialize `c` tapped target hidden rows into slot's DFlash2 BF16 KV ring buffer.
    void dflash2_materialize_ctx_kv(uint32_t slot, const float* d_tap_rows, uint32_t c,
                                    uint64_t start_pos, int64_t rope_delta,
                                    bool use_pf_bufs = false) {
        if (!dflash.enabled || c == 0u) return;
        const DFlash2Weights& dw = weights.dflash2;
        const DFlash2Spec& ds = dw.spec;
        const uint32_t H = ds.hidden_size;
        const uint32_t W_sw = ds.sliding_window;
        if (c > W_sw) {
            const uint32_t drop = c - W_sw;
            d_tap_rows += uint64_t(drop) * ds.fc_in_dim();
            start_pos += drop;
            c = W_sw;
        }
        // If prefill skipped earlier chunks (start_pos > previous kv_pos), reset kv_len first.
        if (start_pos > dflash.slot_kv_pos_u64[slot]) {
            dflash.slot_meta_host[slot].kv_len = 0u;
        }
        float* d_fc = use_pf_bufs ? pf.d_df_ctx_fc : dflash.d_ctx_fc;
        float* d_h = use_pf_bufs ? pf.d_df_ctx_h : dflash.d_ctx_h;
        float* d_k = use_pf_bufs ? pf.d_df_ctx_k : dflash.d_ctx_k;
        float* d_v = use_pf_bufs ? pf.d_df_ctx_v : dflash.d_ctx_v;

        run_dflash2_linear(dw.fc, d_tap_rows, d_fc, c, use_pf_bufs);
        kern::rmsnorm_plain(*dev, stream, d_fc, dw.hidden_norm_f32, d_h, c, H, ds.rms_norm_eps);
        for (uint32_t i = 0; i < ds.num_hidden_layers; ++i) {
            const DFlash2LayerWeights& dlw = dw.layers[i];
            run_dflash2_linear(dlw.k_proj, d_h, d_k, c, use_pf_bufs);
            run_dflash2_linear(dlw.v_proj, d_h, d_v, c, use_pf_bufs);
            kern::dflash2_ctx_kv_write_ring_bf16(
                *dev, stream, d_k, d_v, dlw.k_norm_f32,
                dflash.k_ring(slot, i), dflash.v_ring(slot, i),
                /*meta_dev=*/nullptr, uint32_t(start_pos), int32_t(rope_delta), c,
                ds.num_key_value_heads, ds.head_dim, ds.rope_dims(), W_sw,
                ds.rope_theta, ds.rms_norm_eps);
        }
        auto& sm = dflash.slot_meta_host[slot];
        dflash.slot_kv_pos_u64[slot] = start_pos + c;
        sm.kv_pos = uint32_t(start_pos + c);
        sm.kv_len = std::min<uint32_t>(sm.kv_len + c, W_sw);
        sm.rope_delta = int32_t(rope_delta);
    }

    template <typename EmitFn>
    void run_dflash2_draft_graph(const DFlash2Runtime::DraftGraphKey& key, EmitFn&& emit) {
        if (!cfg.use_hip_graph) {
            emit();
            return;
        }
        for (auto& ge : dflash.draft_graph_cache) {
            if (ge.key == key) {
                ge.last_used = ++dflash.draft_graph_use_seq;
                dev->launch_graph(ge.exec, stream);
                return;
            }
        }
        if (dflash.draft_graph_cache.size() >= DFlash2Runtime::kMaxDraftGraphCache) {
            auto victim = std::min_element(
                dflash.draft_graph_cache.begin(), dflash.draft_graph_cache.end(),
                [](const DFlash2Runtime::DraftGraphEntry& a,
                   const DFlash2Runtime::DraftGraphEntry& b) {
                    return a.last_used < b.last_used;
                });
            if (victim->exec) dev->destroy_graph_exec(victim->exec);
            dflash.draft_graph_cache.erase(victim);
        }
        dev->begin_capture(stream);
        rt::GraphHandle g = nullptr;
        try {
            emit();
            g = dev->end_capture(stream);
        } catch (...) {
            try {
                rt::GraphHandle bad = dev->end_capture(stream);
                if (bad) dev->destroy_graph(bad);
            } catch (...) {
            }
            throw;
        }
        rt::GraphExecHandle exec = nullptr;
        try {
            exec = dev->instantiate_graph(g);
        } catch (...) {
            dev->destroy_graph(g);
            throw;
        }
        dev->destroy_graph(g);
        ++graph_capture_count;
        dflash.draft_graph_cache.push_back({key, exec, ++dflash.draft_graph_use_seq});
        dev->launch_graph(exec, stream);
    }

    StepOutput decode_step(const std::vector<SlotToken>& batch, bool return_logits,
                           const LayerCaptureFn& on_layer) {
        release_prefill_scratch_if_elastic();
        const uint32_t M = uint32_t(batch.size());
        if (M == 0 || M > cfg.max_batch) {
            throw std::runtime_error("engine::decode_step: invalid batch size " +
                                     std::to_string(M));
        }

        // Validate slots & tokens
        std::vector<uint8_t> seen_slot(cfg.max_slots, 0);
        std::vector<uint64_t> pos_before(M, 0);
        for (uint32_t m = 0; m < M; ++m) {
            const uint32_t s = batch[m].slot;
            if (s >= cfg.max_slots) {
                throw std::runtime_error("engine::decode_step: bad slot " + std::to_string(s));
            }
            if (seen_slot[s]) {
                throw std::runtime_error("engine::decode_step: duplicate slot " + std::to_string(s));
            }
            seen_slot[s] = 1;
            if (batch[m].token_id < 0 || uint32_t(batch[m].token_id) >= spec.vocab) {
                throw std::runtime_error("engine::decode_step: token_id out of range (" +
                                         std::to_string(batch[m].token_id) + " vs vocab " +
                                         std::to_string(spec.vocab) + ")");
            }
            pos_before[m] = pool->pos(s);
        }

        // Append 1 KV token per slot atomically across the batch
        uint32_t appended = 0;
        for (uint32_t m = 0; m < M; ++m) {
            if (!pool->append(batch[m].slot, 1)) {
                for (uint32_t r = 0; r < appended; ++r) {
                    pool->rollback(batch[r].slot, pos_before[r], stream);
                }
                throw std::runtime_error("engine::decode_step: KV pool capacity exceeded");
            }
            ++appended;
        }

        const uint32_t H = spec.hidden;
        const uint32_t hc = spec.hc_streams;
        const uint32_t hcd = uint32_t(spec.hc_dim);
        const uint32_t hclr = spec.hc_low_rank;
        const uint32_t E = spec.n_experts;
        const uint32_t k = spec.n_experts_used;
        const uint32_t F = spec.f_expert;
        const uint32_t V = spec.vocab;
        const float eps = spec.rms_eps;

        using ProfClock = std::chrono::steady_clock;
        const bool prof_on = prof.enabled && !on_layer;
        const uint64_t pstep = prof_on ? prof.step_idx++ : 0;
        const uint64_t g_lim = (prof_on && cfg.use_hip_graph) ? uint64_t(prof.graph_steps) : 0;
        const bool prof_graph_step = prof_on && (pstep < g_lim);
        const bool prof_event_step =
            prof_on && (pstep >= g_lim) && (pstep < g_lim + uint64_t(prof.event_steps));
        const bool prof_measure = prof_graph_step || prof_event_step;

        rusage ru0{};
        ProfClock::time_point t_step0{}, t_embd1{}, t_ple1{}, t_meta1{}, t_submit1{}, t_sync1{};
        if (prof_measure) {
            getrusage(RUSAGE_SELF, &ru0);
            t_step0 = ProfClock::now();
        }

        // 1. CPU token embedding lookup + repeat hc_streams -> H2D to d_S
        {
            float* emb_dst = static_cast<float*>(h_embd.host);
            for (uint32_t m = 0; m < M; ++m) {
                dequant_loaded_embd_row(weights, H, batch[m].token_id, tmp_embd_row.data());
                for (uint32_t s = 0; s < hc; ++s) {
                    std::memcpy(emb_dst + (size_t(m) * hc + s) * H, tmp_embd_row.data(),
                                size_t(H) * sizeof(float));
                }
            }
            dev->memcpy_h2d(d_S, emb_dst, uint64_t(M) * hcd * sizeof(float), stream);
        }
        if (prof_measure) t_embd1 = ProfClock::now();

        // 2. CPU PLE n-gram hashing + mmap row gather -> H2D to d_ple_e
        if (spec.ple.present) {
            const uint32_t n_heads = spec.ple.n_heads;
            for (uint32_t m = 0; m < M; ++m) {
                ple_hashers[batch[m].slot]->push_and_rows(
                    int64_t(batch[m].token_id), ple_rows_host.data() + size_t(m) * n_heads);
            }
            ngram_gather->gather(ple_rows_host.data(), M);
            ngram_gather->copy_h2d(*dev, d_ple_e, M, stream);
        }
        if (prof_measure) t_ple1 = ProfClock::now();

        // 3. Populate unified pinned StepMetaBlock & issue fixed H2D staging copies
        auto* hm = static_cast<StepMetaBlock*>(h_step_meta.host);
        uint32_t max_n_complete = 0;
        for (uint32_t m = 0; m < M; ++m) {
            const uint32_t slot = batch[m].slot;
            const uint64_t pos = pos_before[m];
            const uint32_t nc = uint32_t((pos + 1ull) / kQsaBlockSize);
            const uint32_t tl = uint32_t((pos + 1ull) % kQsaBlockSize);
            max_n_complete = std::max(max_n_complete, nc);

            hm->batch_slots[m] = slot;
            hm->batch_flags[m] = batch[m].update_seen ? 1u : 0u;
            hm->sample_params[m] = batch[m].sample;
            if (hm->sample_params[m].temperature > 0.0f && hm->sample_params[m].seed == 0ull) {
                hm->sample_params[m].seed = mix_seed(0x454D424552ull, slot, slot_steps[slot]);
            }
            const int64_t rd = slot_rope_delta[slot];
            kern::QsaTokMeta tm{};
            tm.slot = slot;
            tm.slot_idx = m;
            tm.pos = pos;
            tm.n_complete = nc;
            tm.tail_len = tl;
            tm.rope_delta = rd;
            if ((pos + 1ull) % kQsaBlockSize == 0ull && slot_open_blk_valid[slot]) {
                tm.blk_pos_t = slot_open_blk_pos[slot][0];
                tm.blk_pos_h = slot_open_blk_pos[slot][1];
                tm.blk_pos_w = slot_open_blk_pos[slot][2];
                tm.blk_pos_valid = 1u;
            }
            hm->qsa_tok_meta[m] = tm;
        }
        dev->memcpy_h2d(d_step_meta, hm, sizeof(StepMetaBlock), stream);
        if (prof_measure) t_meta1 = ProfClock::now();

        const auto& sl = states->layout();
        const kern::GdnDims gdn_dims{
            uint32_t(spec.gdn_key_dim),
            uint32_t(spec.gdn_value_dim),
            spec.gdn_qk_heads,
            spec.gdn_v_heads,
            weights_gdn_v_grouped,
        };

        const uint32_t n_decode_layers =
            (prof.decode_layers_cap > 0 && prof.decode_layers_cap < spec.n_layers)
                ? prof.decode_layers_cap
                : spec.n_layers;

        const bool use_doorbell = hybrid.doorbell_can_run(M);
        uint32_t n_hybrid_layers = 0u;
        if (use_doorbell) {
            for (uint32_t il = 0; il < n_decode_layers; ++il) {
                if (!hybrid.expert_cache.layer_all_resident(il)) ++n_hybrid_layers;
            }
        }
        bool step_can_screen = head_screen.enabled && !return_logits;
        bool step_all_greedy = true;
        if (step_can_screen) {
            for (uint32_t m = 0; m < M; ++m) {
                if (batch[m].sample.temperature > 0.0f) step_all_greedy = false;
                if (!sample_allows_head_screen(batch[m].sample, 24u)) {
                    step_can_screen = false;
                    break;
                }
            }
        }
        const uint32_t screen_top_k = (step_can_screen && step_all_greedy) ? 1u : 24u;
        const uint8_t screen_mode = step_can_screen ? (step_all_greedy ? 1u : 2u) : 0u;
        const bool use_graph =
            cfg.use_hip_graph && (!hybrid.expert_cache.is_hybrid() || use_doorbell) &&
            !on_layer && !prof_event_step;
        const bool use_hybrid_graph =
            cfg.use_hip_graph && hybrid.expert_cache.is_hybrid() && !use_doorbell &&
            hybrid_graph_enabled() && !on_layer && !prof_event_step;
        if (hybrid.expert_cache.is_hybrid()) {
            hybrid.expert_cache.tick_step();
        }
        wait_pending_promote_on_stream();
        DoorbellStepGuard db_guard(*this, use_doorbell, M, n_hybrid_layers);

        std::vector<kern::QsaSlotSpan> qsa_spans;
        if (!use_graph && !use_hybrid_graph && spec.n_qsa_layers() > 0) {
            qsa_spans.resize(M);
            for (uint32_t m = 0; m < M; ++m) {
                const uint32_t slot = batch[m].slot;
                kern::QsaSlotSpan sp{};
                sp.slot = slot;
                sp.pos_start = pos_before[m];
                sp.M = 1u;
                sp.rope_delta = slot_rope_delta[slot];
                if (slot_open_blk_valid[slot]) {
                    sp.has_open_blk_pos = true;
                    sp.open_blk_pos[0] = slot_open_blk_pos[slot][0];
                    sp.open_blk_pos[1] = slot_open_blk_pos[slot][1];
                    sp.open_blk_pos[2] = slot_open_blk_pos[slot][2];
                }
                qsa_spans[m] = sp;
            }
        }

        std::vector<float> capture_buf;
        if (on_layer) capture_buf.resize(size_t(M) * hcd);

        uint32_t span_ev_start = 0, span_ev_end = 0;
        if (prof_event_step) {
            prof.ev_used = 0;
            prof.spans.clear();
            span_ev_start = prof.alloc_ev(*dev);
            dev->record_event(prof.ev_pool[span_ev_start], stream);
        }

        auto emit_decode_compute = [&](bool graph_mode, bool graph_is_sparse,
                                       uint32_t graph_block_bucket) {
            const bool rec_ev = prof_event_step && !graph_mode;
            auto timed = [&](ProfPhase ph, auto&& fn) {
                if (!rec_ev) {
                    fn();
                    return;
                }
                const uint32_t es = prof.alloc_ev(*dev);
                dev->record_event(prof.ev_pool[es], stream);
                fn();
                const uint32_t ee = prof.alloc_ev(*dev);
                dev->record_event(prof.ev_pool[ee], stream);
                prof.spans.push_back(ProfSpan{int(ph), es, ee});
            };

            // 4. Decoder layers
            bool prev_ffn_fused = false;
            for (uint32_t il = 0; il < n_decode_layers; ++il) {
                const detail::LayerWeights& lw = weights.layers[il];
                if (!graph_mode) sync->on_layer_begin(il, stream);

                // PLE injection (only on PLE layer)
                if (lw.has_ple) {
                    timed(PP_PLE, [&]() {
                        if ((H % 32u) == 0u) {
                            const kern::GemvMultiTarget ple_tgts[2] = {
                                {lw.ple_key_bf16, {}, d_ple_key, hcd, 0u, 0u},
                                {lw.ple_val_bf16, {}, d_ple_val, H, 0u, 0u},
                            };
                            kern::gemv_multi(*dev, stream, GgmlType::BF16, ple_tgts, 2u, d_ple_e,
                                             kern::XKind::F32, M, H);
                        } else {
                            kern::ple_key_proj(*dev, stream, lw.ple_key_bf16, d_ple_e, d_ple_key, M,
                                               hc, H, H);
                            kern::ple_val_proj(*dev, stream, lw.ple_val_bf16, d_ple_e, d_ple_val, M,
                                               H, H);
                        }
                        kern::ple_gate(*dev, stream, d_S, d_ple_key, lw.ple_norm_query_f32,
                                       lw.ple_norm_key_f32, d_ple_val, d_ple_gv, M, hc, H, eps);
                        kern::rmsnorm_grouped(*dev, stream, d_ple_gv, lw.ple_norm_conv_f32,
                                              d_ple_nconv, M, hc, H, eps);
                        kern::ple_conv_indexed(*dev, stream, lw.ple_conv_bf16, d_ple_gv,
                                               d_ple_nconv, states->buffer().dev, d_batch_slots,
                                               states->slot_bytes(), sl.ple_conv_off, d_ple_out, M,
                                               hc, H, spec.ple.conv_kernel, spec.ple.ngram_size,
                                               sl.ple_conv_len);
                        detail::hip_add_f32(stream, d_S, d_ple_out, uint64_t(M) * hcd);
                    });
                }

                // Attention HC-pre (norm skipped if fused into previous layer's FFN hc_post)
                if (!prev_ffn_fused) {
                    timed(PP_HC_NORM, [&]() {
                        kern::rmsnorm_grouped(*dev, stream, d_S, lw.hc_attn_norm_f32, d_norm_s, M,
                                              hc, H, eps);
                    });
                }
                timed(PP_HC_DOWN, [&]() {
                    kern::hc_down(*dev, stream, lw.hc_attn_down_bf16, d_norm_s, d_hc_t, M, hc, H,
                                  hclr);
                });
                timed(PP_HC_MIX_INJ, [&]() {
                    kern::hc_mix_inject(*dev, stream, lw.hc_attn_up_bf16, lw.hc_attn_inj_bf16,
                                        d_hc_t, d_norm_s, d_mix, d_inj, M, hc, H, hclr);
                });
                if (dflash.enabled && ((dflash.tap_next_mask >> il) & 1ull)) {
                    detail::hip_copy_tap_f32(stream, d_mix, dflash.d_tap_buf, M, H, dflash.n_taps,
                                             uint32_t(dflash.tap_slot_of_next_layer[il]));
                }

                // Attention block (GDN or QSA)
                if (lw.kind == LayerKind::Gdn) {
                    const uint32_t vd = uint32_t(spec.gdn_value_dim);

                    timed(PP_GDN_PROJ, [&]() {
                        run_gdn_projs(lw, M, d_mix, d_gdn_qkv, d_gdn_z, d_gdn_a, d_gdn_b,
                                      /*use_pf_bufs=*/false);
                    });

                    timed(PP_GDN_CORE, [&]() {
                        kern::gdn_step_indexed(*dev, stream, d_gdn_qkv, d_gdn_z, d_gdn_a, d_gdn_b,
                                               lw.ssm_conv_f32, lw.ssm_a_f32, lw.ssm_dt_bias_f32,
                                               lw.ssm_norm_f32, states->buffer().dev, d_batch_slots,
                                               states->slot_bytes(), sl.gdn_state_off,
                                               sl.gdn_conv_off, lw.sub_idx, d_gdn_oraw, d_gdn_o, M,
                                               gdn_dims, 1e-6f, eps);
                    });

                    timed(PP_GDN_OUT, [&]() {
                        run_proj(lw.ssm_out, d_gdn_o, d_y, M, H, vd, /*use_pf_bufs=*/false);
                    });
                } else {
                    const uint32_t out_k_dim = spec.qsa_heads * spec.qsa_head_dim_v;

                    timed(PP_QSA_PROJ, [&]() {
                        run_qsa_projs(lw, M, d_mix, d_qsa_qg, d_qsa_k, d_qsa_v, d_qsa_idx,
                                      /*use_pf_bufs=*/false);
                    });

                    const kern::QsaConfig qcfg =
                        kern::QsaConfig::from_spec(spec, lw.sub_idx, cfg.kv_type);
                    const kern::QsaNormWeights qnw{
                        lw.attn_q_norm_f32,
                        lw.attn_k_norm_f32,
                        lw.idx_q_norm_f32,
                        lw.idx_k_norm_f32,
                    };
                    timed(PP_QSA_CORE, [&]() {
                        if (graph_mode) {
                            kern::qsa_forward_graph(*dev, stream, qcfg, pool_view, d_qsa_tok_meta,
                                                    M, graph_is_sparse, graph_block_bucket, qnw,
                                                    d_qsa_qg, d_qsa_k, d_qsa_v, d_qsa_idx,
                                                    d_qsa_out, d_qsa_ws, qsa_ws_bytes);
                        } else {
                            kern::qsa_forward(*dev, stream, qcfg, pool_view, qsa_spans.data(), M,
                                              qnw, d_qsa_qg, d_qsa_k, d_qsa_v, d_qsa_idx, d_qsa_out,
                                              d_qsa_ws, qsa_ws_bytes);
                        }
                    });

                    timed(PP_QSA_OUT, [&]() {
                        run_proj(lw.attn_output, d_qsa_out, d_y, M, H, out_k_dim,
                                 /*use_pf_bufs=*/false);
                    });
                }

                // Site 1: Attention HC-post fused with FFN HC-pre RMSNorm
                timed(PP_HC_POST_NORM, [&]() {
                    kern::hc_post_rmsnorm_grouped(*dev, stream, d_S, d_inj, d_y,
                                                  lw.hc_ffn_norm_f32, d_norm_s, M, hc, H, eps);
                });
                timed(PP_HC_DOWN, [&]() {
                    kern::hc_down(*dev, stream, lw.hc_ffn_down_bf16, d_norm_s, d_hc_t, M, hc, H,
                                  hclr);
                });
                timed(PP_HC_MIX_INJ, [&]() {
                    kern::hc_mix_inject(*dev, stream, lw.hc_ffn_up_bf16, lw.hc_ffn_inj_bf16, d_hc_t,
                                        d_norm_s, d_mix, d_inj, M, hc, H, hclr);
                });

                // MoE (resident fused fast path OR Phase 4 GPU+CPU overlapped hybrid)
                if (!hybrid.expert_cache.is_hybrid() || hybrid.expert_cache.layer_all_resident(il)) {
                    if (lw.has_fitq_experts) {
                        timed(PP_ROUTER, [&]() {
                            kern::router_topk_ws(*dev, stream, lw.router_bf16, d_mix,
                                                 d_router_logits, d_moe_ids, d_moe_weights, M, E, H,
                                                 k);
                        });
                        timed(PP_MOE, [&]() {
                            run_fitq_moe_and_shexp(il, lw.moe_slots_dev, d_moe_ids, d_moe_weights,
                                                   d_mix, d_y, d_moe_ws, M, /*run_shared=*/true,
                                                   /*use_pf_bufs=*/false);
                        });
                    } else {
                        timed(PP_ROUTER, [&]() {
                            kern::router_logits(*dev, stream, lw.router_bf16, d_mix,
                                                d_router_logits, M, E, H);
                        });
                        timed(PP_MOE, [&]() {
                            kern::moe_block_from_logits_split(
                                *dev, stream, lw.expert_type, lw.expert_down_type, lw.shared_type,
                                lw.shared_down_type, lw.moe_slots_dev, d_router_logits, d_moe_ids,
                                d_moe_weights, d_mix, lw.shared_gate_bf16, d_y, d_moe_ws, M, E, k,
                                H, F, weights.expert_metas[il].side_block_k);
                        });
                    }
                } else {
                    timed(PP_MOE, [&]() { run_moe_decode_layer(il, M, graph_mode); });
                }

                // Site 2 & 3: FFN HC-post fused with next layer's Attn HC-pre or HC_final RMSNorm
                if (il + 1 < n_decode_layers) {
                    if (!on_layer && !weights.layers[il + 1].has_ple) {
                        timed(PP_HC_POST_NORM, [&]() {
                            kern::hc_post_rmsnorm_grouped(
                                *dev, stream, d_S, d_inj, d_y,
                                weights.layers[il + 1].hc_attn_norm_f32, d_norm_s, M, hc, H, eps);
                        });
                        prev_ffn_fused = true;
                    } else {
                        timed(PP_HC_POST, [&]() {
                            kern::hc_post(*dev, stream, d_S, d_inj, d_y, M, hc, H);
                        });
                        prev_ffn_fused = false;
                    }
                } else {
                    if (!on_layer) {
                        timed(PP_HC_POST_NORM, [&]() {
                            kern::hc_post_rmsnorm_grouped(*dev, stream, d_S, d_inj, d_y,
                                                          weights.out_hc_norm_f32, d_norm_s, M, hc,
                                                          H, eps);
                        });
                        prev_ffn_fused = true;
                    } else {
                        timed(PP_HC_POST, [&]() {
                            kern::hc_post(*dev, stream, d_S, d_inj, d_y, M, hc, H);
                        });
                        prev_ffn_fused = false;
                    }
                }

                if (!graph_mode) {
                    sync->on_layer_end(il, stream);
                    if (on_layer) {
                        dev->memcpy_d2h(capture_buf.data(), d_S, uint64_t(M) * hcd * sizeof(float),
                                        stream);
                        sync->record_and_sync(stream);
                        on_layer(il, capture_buf.data(), M, hcd);
                    }
                }
            }

            // 5. HC_final -> mix [M][H]
            if (!prev_ffn_fused) {
                timed(PP_HC_NORM, [&]() {
                    kern::rmsnorm_grouped(*dev, stream, d_S, weights.out_hc_norm_f32, d_norm_s, M,
                                          hc, H, eps);
                });
            }
            timed(PP_HC_DOWN, [&]() {
                kern::hc_down(*dev, stream, weights.out_hc_down_bf16, d_norm_s, d_hc_t, M, hc, H,
                              hclr);
            });
            timed(PP_HC_MIX_INJ, [&]() {
                kern::hc_mix_inject(*dev, stream, weights.out_hc_up_bf16,
                                    weights.out_hc_dummy_inj_bf16, d_hc_t, d_norm_s, d_mix, d_inj,
                                    M, hc, H, hclr);
            });
            if (dflash.enabled && dflash.tap_final_slot >= 0) {
                detail::hip_copy_tap_f32(stream, d_mix, dflash.d_tap_buf, M, H, dflash.n_taps,
                                         uint32_t(dflash.tap_final_slot));
            }

            // 6. LM Head GEMV -> logits [M][V]
            timed(PP_LM_HEAD, [&]() {
                run_lm_head(d_mix, d_logits, M, step_can_screen, screen_top_k);
            });

            // 7. Sampler + seen update (device-indexed from StepMetaBlock)
            timed(PP_SAMP_SEEN, [&]() {
                detail::hip_gather_seen_i32(stream, d_slot_seen, d_batch_slots, d_batch_seen, M, V);
            });
            timed(PP_SAMP_CORE, [&]() {
                kern::sample(*dev, stream, d_logits, d_batch_seen, d_sample_params, d_sample_ws,
                             d_out_tokens, M, V);
                detail::hip_update_seen_i32(stream, d_slot_seen, d_batch_slots, d_out_tokens,
                                            d_batch_flags, M, V);
            });
        };

        sync->wait_host_event(stream);

        bool captured_now = false;
        if (use_graph) {
            const uint32_t qsa_budget =
                (spec.indexer_top_k + kQsaBlockSize - 1u) / kQsaBlockSize;
            const bool is_sparse = (spec.n_qsa_layers() > 0) && (max_n_complete > qsa_budget);
            const uint32_t max_blocks_cap =
                uint32_t((cfg.max_ctx_tokens + kQsaBlockSize - 1ull) / kQsaBlockSize);
            const uint32_t block_bucket =
                is_sparse ? kern::qsa_block_bucket(max_n_complete, max_blocks_cap) : 0u;
            const DecodeGraphKey key{M, is_sparse, block_bucket, spec.ple.present, screen_mode};

            rt::GraphExecHandle exec = nullptr;
            for (auto& e : graph_cache) {
                if (e.key == key) {
                    e.last_used = ++graph_use_seq;
                    exec = e.exec;
                    break;
                }
            }
            if (exec == nullptr) {
                rt::GraphHandle g = nullptr;
                bool capturing = false;
                const auto tc0 = prof_on ? ProfClock::now() : ProfClock::time_point{};
                try {
                    dev->begin_capture(stream);
                    capturing = true;
                    emit_decode_compute(true, is_sparse, block_bucket);
                    g = dev->end_capture(stream);
                    capturing = false;
                    const auto tc1 = prof_on ? ProfClock::now() : ProfClock::time_point{};
                    if (prof_on) {
                        prof.graph_nodes = dev->graph_node_count(g);
                        prof.capture_ms =
                            std::chrono::duration<double, std::milli>(tc1 - tc0).count();
                    }
                    exec = dev->instantiate_graph(g);
                    ++graph_capture_count;
                    if (prof_on) {
                        const auto tc2 = ProfClock::now();
                        prof.instantiate_ms =
                            std::chrono::duration<double, std::milli>(tc2 - tc1).count();
                        prof.graph_captured = true;
                    }
                    captured_now = true;
                    dev->destroy_graph(g);
                    g = nullptr;
                } catch (...) {
                    if (capturing) {
                        try {
                            rt::GraphHandle aborted = dev->end_capture(stream);
                            if (aborted) dev->destroy_graph(aborted);
                        } catch (...) {
                        }
                    }
                    if (g) {
                        try {
                            dev->destroy_graph(g);
                        } catch (...) {
                        }
                    }
                    throw;
                }
                if (graph_cache.size() >= kMaxGraphCache) {
                    size_t victim = 0;
                    for (size_t i = 1; i < graph_cache.size(); ++i) {
                        if (graph_cache[i].last_used < graph_cache[victim].last_used) {
                            victim = i;
                        }
                    }
                    if (graph_cache[victim].exec) {
                        dev->destroy_graph_exec(graph_cache[victim].exec);
                    }
                    graph_cache.erase(graph_cache.begin() + ptrdiff_t(victim));
                }
                graph_cache.push_back(DecodeGraphEntry{key, exec, ++graph_use_seq});
            }
            dev->launch_graph(exec, stream);
        } else if (use_hybrid_graph) {
            // Per-layer hipGraph fragments for hybrid decode: collapses ~12-20 pre-MoE+router
            // launches and ~3-6 GPU MoE launches per layer + final head/sampler into graph
            // launches while preserving full CPU cold-expert overlap between fragments.
            const uint32_t qsa_budget =
                (spec.indexer_top_k + kQsaBlockSize - 1u) / kQsaBlockSize;
            const bool is_sparse = (spec.n_qsa_layers() > 0) && (max_n_complete > qsa_budget);
            const uint32_t max_blocks_cap =
                uint32_t((cfg.max_ctx_tokens + kQsaBlockSize - 1ull) / kQsaBlockSize);
            const uint32_t block_bucket =
                is_sparse ? kern::qsa_block_bucket(max_n_complete, max_blocks_cap) : 0u;

            for (uint32_t il = 0; il < n_decode_layers; ++il) {
                const detail::LayerWeights& lw = weights.layers[il];
                const bool is_qsa = (lw.kind == LayerKind::Qsa);
                const bool layer_res = hybrid.expert_cache.layer_all_resident(il);
                const HybridFragKey pre_key{
                    0u, il, M, M, is_qsa ? is_sparse : false, is_qsa ? block_bucket : 0u, 0u,
                    lw.has_ple};
                run_hybrid_frag(pre_key, [&]() {
                    bool fused_attn_norm = false;
                    if (il > 0u) {
                        if (!lw.has_ple) {
                            kern::hc_post_rmsnorm_grouped(*dev, stream, d_S, d_inj, d_y,
                                                          lw.hc_attn_norm_f32, d_norm_s, M, hc, H,
                                                          eps);
                            fused_attn_norm = true;
                        } else {
                            kern::hc_post(*dev, stream, d_S, d_inj, d_y, M, hc, H);
                        }
                    }
                    if (lw.has_ple) {
                        if ((H % 32u) == 0u) {
                            const kern::GemvMultiTarget ple_tgts[2] = {
                                {lw.ple_key_bf16, {}, d_ple_key, hcd, 0u, 0u},
                                {lw.ple_val_bf16, {}, d_ple_val, H, 0u, 0u},
                            };
                            kern::gemv_multi(*dev, stream, GgmlType::BF16, ple_tgts, 2u, d_ple_e,
                                             kern::XKind::F32, M, H);
                        } else {
                            kern::ple_key_proj(*dev, stream, lw.ple_key_bf16, d_ple_e, d_ple_key, M,
                                               hc, H, H);
                            kern::ple_val_proj(*dev, stream, lw.ple_val_bf16, d_ple_e, d_ple_val, M,
                                               H, H);
                        }
                        kern::ple_gate(*dev, stream, d_S, d_ple_key, lw.ple_norm_query_f32,
                                       lw.ple_norm_key_f32, d_ple_val, d_ple_gv, M, hc, H, eps);
                        kern::rmsnorm_grouped(*dev, stream, d_ple_gv, lw.ple_norm_conv_f32,
                                              d_ple_nconv, M, hc, H, eps);
                        kern::ple_conv_indexed(*dev, stream, lw.ple_conv_bf16, d_ple_gv,
                                               d_ple_nconv, states->buffer().dev, d_batch_slots,
                                               states->slot_bytes(), sl.ple_conv_off, d_ple_out, M,
                                               hc, H, spec.ple.conv_kernel, spec.ple.ngram_size,
                                               sl.ple_conv_len);
                        detail::hip_add_f32(stream, d_S, d_ple_out, uint64_t(M) * hcd);
                    }
                    if (!fused_attn_norm) {
                        kern::rmsnorm_grouped(*dev, stream, d_S, lw.hc_attn_norm_f32, d_norm_s, M,
                                              hc, H, eps);
                    }
                    kern::hc_down(*dev, stream, lw.hc_attn_down_bf16, d_norm_s, d_hc_t, M, hc, H,
                                  hclr);
                    kern::hc_mix_inject(*dev, stream, lw.hc_attn_up_bf16, lw.hc_attn_inj_bf16,
                                        d_hc_t, d_norm_s, d_mix, d_inj, M, hc, H, hclr);
                    if (dflash.enabled && ((dflash.tap_next_mask >> il) & 1ull)) {
                        detail::hip_copy_tap_f32(stream, d_mix, dflash.d_tap_buf, M, H,
                                                 dflash.n_taps,
                                                 uint32_t(dflash.tap_slot_of_next_layer[il]));
                    }

                    if (lw.kind == LayerKind::Gdn) {
                        const uint32_t vd = uint32_t(spec.gdn_value_dim);
                        run_gdn_projs(lw, M, d_mix, d_gdn_qkv, d_gdn_z, d_gdn_a, d_gdn_b,
                                      /*use_pf_bufs=*/false);
                        kern::gdn_step_indexed(*dev, stream, d_gdn_qkv, d_gdn_z, d_gdn_a, d_gdn_b,
                                               lw.ssm_conv_f32, lw.ssm_a_f32, lw.ssm_dt_bias_f32,
                                               lw.ssm_norm_f32, states->buffer().dev, d_batch_slots,
                                               states->slot_bytes(), sl.gdn_state_off,
                                               sl.gdn_conv_off, lw.sub_idx, d_gdn_oraw, d_gdn_o, M,
                                               gdn_dims, 1e-6f, eps);
                        run_proj(lw.ssm_out, d_gdn_o, d_y, M, H, vd, /*use_pf_bufs=*/false);
                    } else {
                        const uint32_t out_k_dim = spec.qsa_heads * spec.qsa_head_dim_v;
                        run_qsa_projs(lw, M, d_mix, d_qsa_qg, d_qsa_k, d_qsa_v, d_qsa_idx,
                                      /*use_pf_bufs=*/false);
                        const kern::QsaConfig qcfg =
                            kern::QsaConfig::from_spec(spec, lw.sub_idx, cfg.kv_type);
                        const kern::QsaNormWeights qnw{
                            lw.attn_q_norm_f32, lw.attn_k_norm_f32, lw.idx_q_norm_f32,
                            lw.idx_k_norm_f32};
                        kern::qsa_forward_graph(*dev, stream, qcfg, pool_view, d_qsa_tok_meta, M,
                                                is_sparse, block_bucket, qnw, d_qsa_qg, d_qsa_k,
                                                d_qsa_v, d_qsa_idx, d_qsa_out, d_qsa_ws,
                                                qsa_ws_bytes);
                        run_proj(lw.attn_output, d_qsa_out, d_y, M, H, out_k_dim,
                                 /*use_pf_bufs=*/false);
                    }

                    kern::hc_post_rmsnorm_grouped(*dev, stream, d_S, d_inj, d_y,
                                                  lw.hc_ffn_norm_f32, d_norm_s, M, hc, H, eps);
                    kern::hc_down(*dev, stream, lw.hc_ffn_down_bf16, d_norm_s, d_hc_t, M, hc, H,
                                  hclr);
                    kern::hc_mix_inject(*dev, stream, lw.hc_ffn_up_bf16, lw.hc_ffn_inj_bf16,
                                        d_hc_t, d_norm_s, d_mix, d_inj, M, hc, H, hclr);
                    if (layer_res) {
                        if (lw.has_fitq_experts) {
                            kern::router_topk_ws(*dev, stream, lw.router_bf16, d_mix,
                                                 d_router_logits, d_moe_ids, d_moe_weights, M, E, H,
                                                 k);
                            run_fitq_moe_and_shexp(il, lw.moe_slots_dev, d_moe_ids, d_moe_weights,
                                                   d_mix, d_y, d_moe_ws, M, /*run_shared=*/true,
                                                   /*use_pf_bufs=*/false);
                        } else {
                            kern::router_logits(*dev, stream, lw.router_bf16, d_mix,
                                                d_router_logits, M, E, H);
                            kern::moe_block_from_logits_split(
                                *dev, stream, lw.expert_type, lw.expert_down_type, lw.shared_type,
                                lw.shared_down_type, lw.moe_slots_dev, d_router_logits, d_moe_ids,
                                d_moe_weights, d_mix, lw.shared_gate_bf16, d_y, d_moe_ws, M, E, k,
                                H, F, weights.expert_metas[il].side_block_k);
                        }
                    } else {
                        kern::router_logits(*dev, stream, lw.router_bf16, d_mix, d_router_logits, M,
                                            E, H);
                        kern::router_select(*dev, stream, d_router_logits, d_moe_ids, d_moe_weights,
                                            M, E, k);
                    }
                });

                if (!layer_res) {
                    const HybridFragKey moe_key{1u, il, M, M, false, 0u, 0u, false};
                    run_hybrid_moe_post_router(il, M, &moe_key);
                }
            }

            const HybridFragKey tail_key{2u, 0u, M, M, false, 0u, screen_mode, false};
            run_hybrid_frag(tail_key, [&]() {
                kern::hc_post_rmsnorm_grouped(*dev, stream, d_S, d_inj, d_y,
                                              weights.out_hc_norm_f32, d_norm_s, M, hc, H, eps);
                kern::hc_down(*dev, stream, weights.out_hc_down_bf16, d_norm_s, d_hc_t, M, hc, H,
                              hclr);
                kern::hc_mix_inject(*dev, stream, weights.out_hc_up_bf16,
                                    weights.out_hc_dummy_inj_bf16, d_hc_t, d_norm_s, d_mix, d_inj,
                                    M, hc, H, hclr);
                if (dflash.enabled && dflash.tap_final_slot >= 0) {
                    detail::hip_copy_tap_f32(stream, d_mix, dflash.d_tap_buf, M, H, dflash.n_taps,
                                             uint32_t(dflash.tap_final_slot));
                }
                run_lm_head(d_mix, d_logits, M, step_can_screen, screen_top_k);
                detail::hip_gather_seen_i32(stream, d_slot_seen, d_batch_slots, d_batch_seen, M, V);
                kern::sample(*dev, stream, d_logits, d_batch_seen, d_sample_params, d_sample_ws,
                             d_out_tokens, M, V);
                detail::hip_update_seen_i32(stream, d_slot_seen, d_batch_slots, d_out_tokens,
                                            d_batch_flags, M, V);
            });
        } else {
            emit_decode_compute(false, false, 0u);
        }
        if (prof_event_step) {
            span_ev_end = prof.alloc_ev(*dev);
            dev->record_event(prof.ev_pool[span_ev_end], stream);
        }
        if (prof_measure) t_submit1 = ProfClock::now();

        if (dflash.enabled) {
            const uint32_t tap_stride = dflash.n_taps * H;
            for (uint32_t m = 0; m < M; ++m) {
                const uint32_t sl_id = batch[m].slot;
                const uint64_t tok_pos = pool->pos(sl_id) - 1ull;
                dflash2_materialize_ctx_kv(sl_id, dflash.d_tap_buf + uint64_t(m) * tap_stride, 1u,
                                           tok_pos, slot_rope_delta[sl_id], /*use_pf_bufs=*/false);
            }
        }

        // 8. Queue D2H readback on stream, THEN synchronize before host reads buffers
        StepOutput out;
        out.tokens.resize(M);
        auto* h_out_toks = static_cast<int32_t*>(h_out_tokens.host);
        dev->memcpy_d2h(h_out_toks, d_out_tokens, uint64_t(M) * sizeof(int32_t), stream);
        if (return_logits) {
            out.logits.resize(size_t(M) * V);
            dev->memcpy_d2h(out.logits.data(), d_logits, uint64_t(M) * V * sizeof(float), stream);
        }
        sync->record_and_sync(stream);
        db_guard.finish();
        if (step_can_screen && !head_screen.last_step_ok()) {
            ++head_screen_fallbacks;
            run_proj(weights.lm_head, d_mix, d_logits, M, V, H, /*use_pf_bufs=*/false);
            kern::sample(*dev, stream, d_logits, d_batch_seen, d_sample_params, d_sample_ws,
                         d_out_tokens, M, V);
            detail::hip_update_seen_i32(stream, d_slot_seen, d_batch_slots, d_out_tokens,
                                        d_batch_flags, M, V);
            dev->memcpy_d2h(h_out_toks, d_out_tokens, uint64_t(M) * sizeof(int32_t), stream);
            sync->record_and_sync(stream);
        }
        std::memcpy(out.tokens.data(), h_out_toks, size_t(M) * sizeof(int32_t));

        if (prof_measure) {
            rusage ru1{};
            getrusage(RUSAGE_SELF, &ru1);
            auto ms_between = [](ProfClock::time_point a, ProfClock::time_point b) {
                return std::chrono::duration<double, std::milli>(b - a).count();
            };
            if (prof_graph_step && !captured_now) {
                prof.g_count++;
                prof.g_wall_ms += ms_between(t_step0, t_sync1);
                prof.g_embd_ms += ms_between(t_step0, t_embd1);
                prof.g_ple_ms += ms_between(t_embd1, t_ple1);
                prof.g_meta_ms += ms_between(t_ple1, t_meta1);
                prof.g_launch_ms += ms_between(t_meta1, t_submit1);
                prof.g_sync_ms += ms_between(t_submit1, t_sync1);
                prof.g_majflt += (ru1.ru_majflt - ru0.ru_majflt);
                prof.g_minflt += (ru1.ru_minflt - ru0.ru_minflt);
            } else if (prof_event_step) {
                prof.e_count++;
                prof.e_wall_ms += ms_between(t_step0, t_sync1);
                prof.e_embd_ms += ms_between(t_step0, t_embd1);
                prof.e_ple_ms += ms_between(t_embd1, t_ple1);
                prof.e_meta_ms += ms_between(t_ple1, t_meta1);
                prof.e_enqueue_ms += ms_between(t_meta1, t_submit1);
                prof.e_sync_ms += ms_between(t_submit1, t_sync1);
                prof.e_majflt += (ru1.ru_majflt - ru0.ru_majflt);
                prof.e_minflt += (ru1.ru_minflt - ru0.ru_minflt);
                prof.e_gpu_span_ms += double(
                    dev->elapsed_ms(prof.ev_pool[span_ev_start], prof.ev_pool[span_ev_end]));
                for (const auto& sp : prof.spans) {
                    prof.phase_ms[size_t(sp.phase)] += double(
                        dev->elapsed_ms(prof.ev_pool[sp.ev_start], prof.ev_pool[sp.ev_end]));
                    prof.phase_calls[size_t(sp.phase)] += 1;
                }
            }
        }

        for (uint32_t m = 0; m < M; ++m) {
            const uint32_t slot = batch[m].slot;
            const uint64_t pos = pos_before[m];
            if (pos % kQsaBlockSize == 0ull) {
                const int32_t p = int32_t(int64_t(pos) + slot_rope_delta[slot]);
                slot_open_blk_pos[slot] = {p, p, p};
                slot_open_blk_valid[slot] = 1u;
            } else if ((pos + 1ull) % kQsaBlockSize == 0ull) {
                slot_open_blk_valid[slot] = 0u;
            }
            slot_steps[slot] += 1;
            record_slot_token(slot, batch[m].token_id);
        }
        return out;
    }

    void release_prefill_scratch_device_and_restore() {
        if (!dev) return;
        if (stream) sync->record_and_sync(stream);
        if (pf.lm_copy_stream) dev->sync_stream(pf.lm_copy_stream);
        if (hybrid.copy_stream) dev->sync_stream(hybrid.copy_stream);
        for (auto& b : pf.bufs) {
            if (b.dev) dev->free(b);
        }
        pf.bufs.clear();
        for (int i = 0; i < 2; ++i) {
            if (pf.stage_dev[i].dev) dev->free(pf.stage_dev[i]);
            if (pf.stage_slots_dev[i].dev) dev->free(pf.stage_slots_dev[i]);
        }
        pf.d_S = nullptr;
        pf.d_norm_s = nullptr;
        pf.d_hc_t = nullptr;
        pf.d_mix = nullptr;
        pf.d_inj = nullptr;
        pf.d_y = nullptr;
        pf.d_y_cold_wave = nullptr;
        pf.d_ple_e = nullptr;
        pf.d_pos_thw = nullptr;
        pf.d_fitq_xt = nullptr;
        pf.d_fitq_aq = nullptr;
        pf.d_fitq_amax = nullptr;
        pf.d_fitq_asum = nullptr;
        pf.d_shexp_g = nullptr;
        pf.d_shexp_u = nullptr;
        pf.d_shexp_yd = nullptr;
        pf.d_union = nullptr;
        pf.d_mtp_emb = nullptr;
        pf.d_df_tap = nullptr;
        pf.d_df_ctx_fc = nullptr;
        pf.d_df_ctx_h = nullptr;
        pf.d_df_ctx_k = nullptr;
        pf.d_df_ctx_v = nullptr;
        pf.d_df_fitq_xt = nullptr;
        pf.d_df_fitq_aq = nullptr;
        pf.d_df_fitq_amax = nullptr;
        pf.d_df_fitq_asum = nullptr;
        pf.d_S_alt = nullptr;
        pf.d_S_bf16 = nullptr;
        pf.ready = false;
        pf.hybrid_ready = false;
        if (hybrid.expert_cache.has_borrowed_vram()) {
            hybrid.expert_cache.restore_vram(hybrid.copy_stream);
            hybrid.has_pending_promote = false;
        }
    }

    void release_prefill_scratch_if_elastic() {
        if (!pf.elastic_enabled) return;
        if (!pf.ready && pf.bufs.empty() && !hybrid.expert_cache.has_borrowed_vram()) return;
        release_prefill_scratch_device_and_restore();
    }

    void ensure_prefill_scratch() {
        if (pf.ready) return;

        const uint32_t cap_W = std::max<uint32_t>(
            1u, uint32_t(std::min<uint64_t>(cfg.prefill_chunk_size, cfg.max_ctx_tokens)));
        pf.cap_W = cap_W;

        const uint64_t W64 = cap_W;
        const uint64_t H = spec.hidden;
        const uint64_t hcd = spec.hc_dim;
        const uint64_t hclr = spec.hc_low_rank;

        if (pf.elastic_enabled && hybrid.expert_cache.is_hybrid() &&
            !hybrid.expert_cache.has_borrowed_vram()) {
            uint64_t free_b = 0ull, total_b = 0ull;
            dev->vram_usage(free_b, total_b);
            const auto& eplan = hybrid.expert_cache.plan();
            const uint64_t reserve_plus_cushion = eplan.vram_reserve_bytes + pf.alloc_cushion_bytes;
            uint64_t avail_b =
                (free_b > reserve_plus_cushion) ? (free_b - reserve_plus_cushion) : 0ull;
            const uint64_t tracked_total = dev->tracker().live_bytes();
            const uint64_t tracked_pinned = dev->tracker().live_bytes(rt::MemClass::PinnedHost);
            const uint64_t used_vram =
                (tracked_total > tracked_pinned) ? (tracked_total - tracked_pinned) : 0ull;
            if (pf.vram_ceiling_bytes > 0ull) {
                const uint64_t ceil_avail =
                    (pf.vram_ceiling_bytes > used_vram) ? (pf.vram_ceiling_bytes - used_vram) : 0ull;
                avail_b = std::min(avail_b, ceil_avail);
            }
            if (eplan.vram_cap_bytes > 0ull) {
                const uint64_t cap_avail =
                    (eplan.vram_cap_bytes > used_vram) ? (eplan.vram_cap_bytes - used_vram) : 0ull;
                avail_b = std::min(avail_b, cap_avail);
            }
            const uint64_t pf_need = pf.estimated_vram_bytes + (64ull << 20);
            if (avail_b < pf_need) {
                const uint64_t deficit = pf_need - avail_b;
                hybrid.expert_cache.borrow_vram(deficit, hybrid.copy_stream);
                hybrid.has_pending_promote = false;
            }
        }

        try {
        if (!pf.h_embd[0].host) pf.h_embd[0] = dev->alloc_host(W64 * hcd * sizeof(float), "engine.pf_h_embd0");
        if (!pf.h_embd[1].host) pf.h_embd[1] = dev->alloc_host(W64 * hcd * sizeof(float), "engine.pf_h_embd1");
        pf.d_S = alloc_pf<float>(W64 * hcd, "pf.S");
        pf.d_norm_s = alloc_pf<float>(W64 * hcd, "pf.norm_s");
        pf.d_hc_t = alloc_pf<float>(W64 * hclr, "pf.hc_t");
        pf.d_mix = alloc_pf<float>(W64 * H, "pf.mix");
        pf.d_inj = alloc_pf<float>(W64 * spec.hc_streams, "pf.inj");
        pf.d_y = alloc_pf<float>(W64 * H, "pf.y");

        size_t max_union = 0;

        // PLE slice
        if (spec.ple.present) {
            pf.d_ple_e = alloc_pf<float>(W64 * H, "pf.ple_e");
            if (!pf.ngram_gather) {
                NgramGatherConfig gcfg;
                gcfg.row_values = spec.ple.head_dim;
                gcfg.heads = spec.ple.n_heads;
                gcfg.max_M = cap_W;
                gcfg.n_buffers = 2;
                pf.ngram_gather = open_ngram_gather(gcfg, /*log_ext=*/false);
                pf.ple_rows_host.resize(size_t(cap_W) * spec.ple.n_heads);
            }

            size_t u = 0;
            pf.ple_key_off = u;
            u = align256(u + size_t(W64 * hcd * sizeof(float)));
            pf.ple_val_off = u;
            u = align256(u + size_t(W64 * H * sizeof(float)));
            pf.ple_gv_off = u;
            u = align256(u + size_t(W64 * hcd * sizeof(float)));
            pf.ple_nconv_off = u;
            u = align256(u + size_t(W64 * hcd * sizeof(float)));
            pf.ple_out_off = u;
            u = align256(u + size_t(W64 * hcd * sizeof(float)));
            max_union = std::max(max_union, u);
        }

        // GDN slice
        if (spec.n_gdn_layers() > 0) {
            const kern::GdnDims gdn_dims{
                uint32_t(spec.gdn_key_dim),
                uint32_t(spec.gdn_value_dim),
                spec.gdn_qk_heads,
                spec.gdn_v_heads,
                weights_gdn_v_grouped,
            };
            pf.gdn_ws_bytes = kern::gdn_prefill_workspace_bytes(gdn_dims, cap_W);
            size_t u = 0;
            pf.gdn_qkv_off = u;
            u = align256(u + size_t(W64 * spec.gdn_conv_dim * sizeof(float)));
            pf.gdn_z_off = u;
            u = align256(u + size_t(W64 * spec.gdn_value_dim * sizeof(float)));
            pf.gdn_a_off = u;
            u = align256(u + size_t(W64 * spec.gdn_v_heads * sizeof(float)));
            pf.gdn_b_off = u;
            u = align256(u + size_t(W64 * spec.gdn_v_heads * sizeof(float)));
            pf.gdn_o_off = u;
            u = align256(u + size_t(W64 * spec.gdn_value_dim * sizeof(float)));
            pf.gdn_ws_off = u;
            u = align256(u + pf.gdn_ws_bytes);
            max_union = std::max(max_union, u);
        }

        // QSA slice (also needed when mtp.enabled on a GDN-only trunk)
        if (spec.n_qsa_layers() > 0 || mtp.enabled) {
            const kern::QsaConfig qcfg = kern::QsaConfig::from_spec(
                spec.n_qsa_layers() > 0 ? spec : mtp.mtp_spec, 0, cfg.kv_type);
            pf.qsa_ws_bytes = kern::qsa_prefill_workspace_bytes(qcfg, cap_W, cfg.max_ctx_tokens);
            const uint64_t idx_q_dim = uint64_t(spec.indexer_heads) * spec.indexer_dim;
            const uint64_t idx_k_dim = spec.indexer_dim;
            const uint64_t out_k_dim = uint64_t(spec.qsa_heads) * spec.qsa_head_dim_v;
            size_t u = 0;
            pf.qsa_qg_off = u;
            u = align256(u + size_t(W64 * spec.qsa_q_dim * sizeof(float)));
            pf.qsa_k_off = u;
            u = align256(u + size_t(W64 * spec.qsa_kv_dim * sizeof(float)));
            pf.qsa_v_off = u;
            u = align256(u + size_t(W64 * spec.qsa_v_dim * sizeof(float)));
            pf.qsa_idx_q_off = u;
            u = align256(u + size_t(W64 * idx_q_dim * sizeof(float)));
            pf.qsa_idx_k_off = u;
            u = align256(u + size_t(W64 * idx_k_dim * sizeof(float)));
            pf.qsa_idx_off = u;
            u = align256(u + size_t(W64 * (idx_q_dim + idx_k_dim) * sizeof(float)));
            pf.qsa_out_off = u;
            u = align256(u + size_t(W64 * out_k_dim * sizeof(float)));
            pf.qsa_ws_off = u;
            u = align256(u + pf.qsa_ws_bytes);
            max_union = std::max(max_union, u);
        }

        // MoE slice
        {
            pf.moe_ws_bytes = kern::moe_prefill_workspace_bytes(
                cap_W, spec.n_experts, spec.n_experts_used, spec.hidden, spec.f_expert);
            if (weight_src->kind() == ContainerKind::Fitq) {
                pf.moe_ws_bytes = std::max<size_t>(
                    pf.moe_ws_bytes,
                    kern::fitq_moe_prefill_scratch_bytes(cap_W, spec.n_experts_used, uint32_t(H),
                                                         spec.f_expert, spec.n_experts));
            }
            size_t u = 0;
            pf.moe_logits_off = u;
            u = align256(u + size_t(W64 * spec.n_experts * sizeof(float)));
            pf.moe_ids_off = u;
            u = align256(u + size_t(W64 * spec.n_experts_used * sizeof(int32_t)));
            pf.moe_weights_off = u;
            u = align256(u + size_t(W64 * spec.n_experts_used * sizeof(float)));
            pf.moe_ws_off = u;
            u = align256(u + pf.moe_ws_bytes);
            max_union = std::max(max_union, u);
        }

        if (weight_src->kind() == ContainerKind::Fitq) {
            pf.fitq_max_K = fitq_max_K;
            pf.d_fitq_xt = alloc_pf<float>(W64 * pf.fitq_max_K, "pf.fitq_xt");
            pf.d_fitq_aq = alloc_pf<int8_t>(W64 * pf.fitq_max_K, "pf.fitq_aq");
            pf.d_fitq_amax = alloc_pf<float>(W64, "pf.fitq_amax");
            pf.d_fitq_asum = alloc_pf<int32_t>(W64, "pf.fitq_asum");
            pf.d_shexp_g = alloc_pf<float>(W64 * spec.f_shared, "pf.shexp_g");
            pf.d_shexp_u = alloc_pf<float>(W64 * spec.f_shared, "pf.shexp_u");
            pf.d_shexp_yd = alloc_pf<float>(W64 * H, "pf.shexp_yd");
            pf.d_y_cold_wave = alloc_pf<float>(W64 * H, "pf.y_cold_wave");
        }

        if (mtp.enabled) {
            if (!pf.h_mtp_emb[0].host) pf.h_mtp_emb[0] = dev->alloc_host(W64 * H * sizeof(float), "engine.pf_h_mtp_emb0");
            if (!pf.h_mtp_emb[1].host) pf.h_mtp_emb[1] = dev->alloc_host(W64 * H * sizeof(float), "engine.pf_h_mtp_emb1");
            pf.d_mtp_emb = alloc_pf<float>(W64 * H, "pf.mtp_emb");
            const uint64_t eh_sub = std::min<uint64_t>(64ull, W64);
            const size_t eh_bytes =
                align256(size_t(eh_sub * spec.hc_streams * (2ull * H) * sizeof(float)));
            max_union = std::max(max_union, eh_bytes);
        }
        if (dflash.enabled) {
            const DFlash2Spec& ds = weights.dflash2.spec;
            pf.d_df_tap = alloc_pf<float>(W64 * ds.fc_in_dim(), "pf.df_tap");
            pf.d_df_ctx_fc = alloc_pf<float>(W64 * H, "pf.df_ctx_fc");
            pf.d_df_ctx_h = alloc_pf<float>(W64 * H, "pf.df_ctx_h");
            pf.d_df_ctx_k = alloc_pf<float>(W64 * ds.kv_dim(), "pf.df_ctx_k");
            pf.d_df_ctx_v = alloc_pf<float>(W64 * ds.kv_dim(), "pf.df_ctx_v");
            if (weights.dflash2.container == DFlash2ContainerKind::Fitq) {
                pf.d_df_fitq_xt = alloc_pf<float>(W64 * dflash.fitq_max_K, "pf.df_fitq_xt");
                pf.d_df_fitq_aq = alloc_pf<int8_t>(W64 * dflash.fitq_max_K, "pf.df_fitq_aq");
                pf.d_df_fitq_amax = alloc_pf<float>(W64, "pf.df_fitq_amax");
                pf.d_df_fitq_asum = alloc_pf<int32_t>(W64, "pf.df_fitq_asum");
            }
        }

        pf.d_pos_thw = alloc_pf<int32_t>(W64 * 3ull, "pf.pos_thw");
        pf.union_bytes = max_union;
        pf.d_union = alloc_pf<uint8_t>(max_union, "pf.union_ws");

        if (hybrid.expert_cache.is_hybrid() && !pf.hybrid_ready) {
            const uint64_t slot_b = hybrid.expert_cache.max_expert_slot_bytes();
            const uint64_t stage_bytes =
                std::max<uint64_t>(256ull, uint64_t(PrefillScratch::kStageB) * slot_b);
            const size_t slot_elem_b = hybrid.expert_cache.is_fitq() ? sizeof(kern::FitqMoESlot)
                                                                     : sizeof(kern::MoESlot);
            const uint64_t slots_tbl_bytes = uint64_t(spec.n_experts + 1u) * slot_elem_b;
            for (int i = 0; i < 2; ++i) {
                pf.stage_dev[i] = dev->alloc(stage_bytes, "pf.stage_dev" + std::to_string(i),
                                             rt::MemClass::Workspace);
                pf.stage_slots_dev[i] =
                    dev->alloc(slots_tbl_bytes, "pf.stage_slots_dev" + std::to_string(i),
                               rt::MemClass::Workspace);
                if (!pf.ev_stage_ready[i]) pf.ev_stage_ready[i] = dev->make_event();
                if (!pf.ev_stage_consumed[i]) pf.ev_stage_consumed[i] = dev->make_event();
                if (!pf.ev_ple_consumed[i]) pf.ev_ple_consumed[i] = dev->make_event();
                if (!pf.ev_layer_h2d_done[i]) pf.ev_layer_h2d_done[i] = dev->make_event();
                if (!pf.ev_s_h2d_ready[i]) pf.ev_s_h2d_ready[i] = dev->make_event();
                if (!pf.ev_s_d2h_start[i]) pf.ev_s_d2h_start[i] = dev->make_event();
                if (!pf.ev_s_d2h_done[i]) pf.ev_s_d2h_done[i] = dev->make_event();
            }
            pf.d_S_alt = alloc_pf<float>(W64 * hcd, "pf.S_alt");
            pf.d_S_bf16_W = std::min<uint32_t>(uint32_t(W64), 1024u);
            pf.d_S_bf16 = alloc_pf<uint16_t>(uint64_t(pf.d_S_bf16_W) * hcd, "pf.S_bf16");
            if (!pf.lm_copy_stream) pf.lm_copy_stream = dev->make_stream();
            if (!pf.ev_passb_done) pf.ev_passb_done = dev->make_event();
            if (!pf.h_pf_ids.host) pf.h_pf_ids = dev->alloc_host(W64 * spec.n_experts_used * sizeof(int32_t), "pf.h_ids");
            pf.hybrid_ready = true;
        }
        pf.ready = true;
        } catch (...) {
            release_prefill_scratch_device_and_restore();
            throw;
        }
    }

    // Lazily allocate pf.stage_host[0..1] + pf.stage_slots_host[0..1] only when
    // actually needed (chunk-major prefill or layer-major without lm_wave_stage).
    void ensure_pf_stage_host() {
        if (pf.stage_host[0].host != nullptr && pf.stage_slots_host[0].host != nullptr &&
            pf.stage_host[1].host != nullptr && pf.stage_slots_host[1].host != nullptr) {
            return;
        }
        const uint64_t slot_b = hybrid.expert_cache.max_expert_slot_bytes();
        const uint64_t stage_bytes =
            std::max<uint64_t>(256ull, uint64_t(PrefillScratch::kStageB) * slot_b);
        const size_t slot_elem_b = hybrid.expert_cache.is_fitq() ? sizeof(kern::FitqMoESlot)
                                                                 : sizeof(kern::MoESlot);
        const uint64_t slots_tbl_bytes = uint64_t(spec.n_experts + 1u) * slot_elem_b;
        for (int i = 0; i < 2; ++i) {
            if (!pf.stage_host[i].host) {
                pf.stage_host[i] = dev->alloc_host(stage_bytes, "pf.stage_host" + std::to_string(i));
            }
            if (!pf.stage_slots_host[i].host) {
                pf.stage_slots_host[i] =
                    dev->alloc_host(slots_tbl_bytes, "pf.stage_slots_host" + std::to_string(i));
            }
        }
    }

    struct ColdWave {
        uint32_t              i0 = 0;
        uint32_t              i1 = 0;
        uint64_t              total_bytes = 0;
        uint64_t              stage_off = 0;
        std::vector<uint64_t> rel_off;
    };

    std::vector<ColdWave> build_cold_waves(uint32_t il, const std::vector<uint32_t>& active_cold,
                                           uint64_t stage_cap_bytes) const {
        std::vector<ColdWave> waves;
        if (active_cold.empty()) return waves;
        uint64_t running_off = 0ull;
        if (hybrid.expert_cache.is_fitq()) {
            const auto& fexps = hybrid.expert_cache.fitq_meta(il).experts;
            uint32_t i = 0u;
            while (i < active_cold.size()) {
                ColdWave wv;
                wv.i0 = i;
                wv.stage_off = running_off;
                uint64_t bytes = 0ull;
                while (i < active_cold.size()) {
                    const uint64_t eb = fexps[active_cold[i]].packed_bytes;
                    if (!wv.rel_off.empty() && bytes + eb > stage_cap_bytes) break;
                    wv.rel_off.push_back(bytes);
                    bytes += eb;
                    ++i;
                }
                wv.i1 = i;
                wv.total_bytes = bytes;
                running_off += (bytes + 255ull) & ~255ull;
                waves.push_back(std::move(wv));
            }
            return waves;
        }
        const uint64_t lsb = weights.expert_metas[il].slot_bytes;
        const uint32_t B_il = std::max<uint32_t>(1u, uint32_t(stage_cap_bytes / lsb));
        for (uint32_t i0 = 0; i0 < active_cold.size(); i0 += B_il) {
            ColdWave wv;
            wv.i0 = i0;
            wv.i1 = std::min<uint32_t>(uint32_t(active_cold.size()), i0 + B_il);
            wv.stage_off = running_off;
            const uint32_t cnt = wv.i1 - wv.i0;
            wv.rel_off.resize(cnt);
            for (uint32_t j = 0; j < cnt; ++j) wv.rel_off[j] = uint64_t(j) * lsb;
            wv.total_bytes = uint64_t(cnt) * lsb;
            running_off += (wv.total_bytes + 255ull) & ~255ull;
            waves.push_back(std::move(wv));
        }
        return waves;
    }

    void pack_cold_wave(uint32_t il, const ColdWave& wv, const std::vector<uint32_t>& active_cold,
                        uint8_t* h_stage, uint8_t* d_stage, void* h_tbl_raw,
                        uint64_t slots_tbl_bytes) const {
        std::memset(h_tbl_raw, 0, size_t(slots_tbl_bytes));
        const uint32_t cnt = wv.i1 - wv.i0;
        const bool is_fq = hybrid.expert_cache.is_fitq();
        if (cnt >= 4u && hybrid.cpu_moe) {
            struct PackCtx {
                const detail::ExpertCache* cache;
                const uint32_t*            active;
                const uint64_t*            rel_off;
                uint32_t                   il;
                uint32_t                   i0;
                uint8_t*                   h_stage;
                uint8_t*                   d_stage;
                void*                      h_tbl;
                bool                       is_fq;
            };
            PackCtx pctx{&hybrid.expert_cache, active_cold.data(), wv.rel_off.data(), il,
                         wv.i0,                h_stage,            d_stage,           h_tbl_raw,
                         is_fq};
            hybrid.cpu_moe->parallel_for_items(
                cnt,
                [](uint32_t j0, uint32_t j1, void* raw) {
                    const auto* ctx = static_cast<const PackCtx*>(raw);
                    for (uint32_t j = j0; j < j1; ++j) {
                        const uint32_t eid = ctx->active[ctx->i0 + j];
                        const uint64_t off = ctx->rel_off[j];
                        if (ctx->is_fq) {
                            ctx->cache->pack_fitq_expert_host(ctx->il, eid, ctx->h_stage + off,
                                                              nullptr);
                            static_cast<kern::FitqMoESlot*>(ctx->h_tbl)[eid] =
                                ctx->cache->make_fitq_staged_slot(ctx->il, eid, ctx->d_stage + off);
                        } else {
                            ctx->cache->pack_expert_host(ctx->il, eid, ctx->h_stage + off, nullptr);
                            static_cast<kern::MoESlot*>(ctx->h_tbl)[eid] =
                                ctx->cache->make_staged_slot(ctx->il, eid, ctx->d_stage + off);
                        }
                    }
                },
                &pctx);
        } else {
            for (uint32_t j = 0; j < cnt; ++j) {
                const uint32_t eid = active_cold[wv.i0 + j];
                const uint64_t off = wv.rel_off[j];
                if (is_fq) {
                    hybrid.expert_cache.pack_fitq_expert_host(il, eid, h_stage + off,
                                                              hybrid.cpu_moe.get());
                    static_cast<kern::FitqMoESlot*>(h_tbl_raw)[eid] =
                        hybrid.expert_cache.make_fitq_staged_slot(il, eid, d_stage + off);
                } else {
                    hybrid.expert_cache.pack_expert_host(il, eid, h_stage + off,
                                                         hybrid.cpu_moe.get());
                    static_cast<kern::MoESlot*>(h_tbl_raw)[eid] =
                        hybrid.expert_cache.make_staged_slot(il, eid, d_stage + off);
                }
            }
        }
    }

    // Phase 4: Hybrid layer-major double-buffered cold-expert streaming prefill.
    void run_moe_prefill_hybrid(uint32_t il, uint32_t W, int32_t* u_moe_ids,
                                float* u_moe_weights, void* u_moe_ws) {
        const detail::LayerWeights& lw = weights.layers[il];
        const uint32_t E = spec.n_experts;
        const uint32_t k = spec.n_experts_used;
        const uint32_t H = spec.hidden;
        const uint32_t F = spec.f_expert;
        const bool is_fq = hybrid.expert_cache.is_fitq();
        const uint64_t stage_cap_bytes =
            uint64_t(PrefillScratch::kStageB) * hybrid.expert_cache.max_expert_slot_bytes();
        const size_t slot_elem_b = is_fq ? sizeof(kern::FitqMoESlot) : sizeof(kern::MoESlot);
        const uint64_t slots_tbl_bytes = uint64_t(E + 1u) * slot_elem_b;

        // 1. Copy routed expert ids [W][k] to pinned host while Pass 1 runs resident + shared
        const uint32_t ring = hybrid.promote_ring++ & (HybridRuntime::kPromoteRing - 1u);
        dev->record_event(hybrid.ev_router_ready[ring], stream);
        dev->wait_event(hybrid.copy_stream, hybrid.ev_router_ready[ring]);
        dev->memcpy_d2h(pf.h_pf_ids.host, u_moe_ids, uint64_t(W) * k * sizeof(int32_t),
                        hybrid.copy_stream);
        dev->record_event(hybrid.ev_mailbox_d2h[ring], hybrid.copy_stream);

        // Pass 1: resident experts + shared expert (cold slots have null ptrs -> skipped)
        if (lw.has_fitq_experts) {
            run_fitq_moe_and_shexp(il, lw.moe_slots_dev, u_moe_ids, u_moe_weights, pf.d_mix, pf.d_y,
                                   u_moe_ws, W, /*run_shared=*/true, /*use_pf_bufs=*/true);
        } else {
            const uint32_t side_bk = weights.expert_metas[il].side_block_k;
            kern::moe_prefill_split_ex(*dev, stream, lw.expert_type, lw.expert_down_type,
                                       lw.shared_type, lw.shared_down_type, lw.moe_slots_dev,
                                       u_moe_ids, u_moe_weights, pf.d_mix, lw.shared_gate_bf16,
                                       pf.d_y, u_moe_ws, pf.moe_ws_bytes, W, E, k, H, F,
                                       /*run_shared=*/true, /*accum_y=*/false, side_bk);
        }

        // 2. Build sorted unique list of active cold experts in this W-token window
        dev->sync_event(hybrid.ev_mailbox_d2h[ring]);
        const auto* h_ids = static_cast<const int32_t*>(pf.h_pf_ids.host);
        const uint8_t* rmask = hybrid.expert_cache.resident_mask(il);
        std::vector<uint8_t> seen(E, 0u);
        const uint32_t nslot = W * k;
        for (uint32_t i = 0; i < nslot; ++i) {
            const int32_t e = h_ids[i];
            if (e >= 0 && uint32_t(e) < E && rmask[uint32_t(e)] == 0u) {
                seen[uint32_t(e)] = 1u;
            }
        }
        std::vector<uint32_t> active_cold;
        active_cold.reserve(E);
        for (uint32_t e = 0; e < E; ++e) {
            if (seen[e]) active_cold.push_back(e);
        }
        if (active_cold.empty()) return;

        ensure_pf_stage_host();
        const std::vector<ColdWave> waves = build_cold_waves(il, active_cold, stage_cap_bytes);
        const uint32_t n_waves = uint32_t(waves.size());
        auto stage_wave = [&](uint32_t w) {
            const uint32_t buf = w & 1u;
            if (w >= 2u) {
                dev->sync_event(pf.ev_stage_consumed[buf]);
            }
            const ColdWave& wv = waves[w];
            auto* h_stage = static_cast<uint8_t*>(pf.stage_host[buf].host);
            auto* d_stage = static_cast<uint8_t*>(pf.stage_dev[buf].dev);
            void* h_tbl = pf.stage_slots_host[buf].host;
            pack_cold_wave(il, wv, active_cold, h_stage, d_stage, h_tbl, slots_tbl_bytes);
            dev->memcpy_h2d(d_stage, h_stage, wv.total_bytes, hybrid.copy_stream);
            dev->memcpy_h2d(pf.stage_slots_dev[buf].dev, h_tbl, slots_tbl_bytes,
                            hybrid.copy_stream);
            dev->record_event(pf.ev_stage_ready[buf], hybrid.copy_stream);
        };

        // Prime wave 0 while Pass 1 executes on compute_stream
        if (n_waves == 0u) return;
        stage_wave(0u);
        for (uint32_t w = 0; w < n_waves; ++w) {
            const uint32_t buf = w & 1u;
            dev->wait_event(stream, pf.ev_stage_ready[buf]);
            if (waves[w].i1 > waves[w].i0) {
                if (lw.has_fitq_experts) {
                    run_fitq_moe_and_shexp(il, pf.stage_slots_dev[buf].dev, u_moe_ids,
                                           u_moe_weights, pf.d_mix, pf.d_y_cold_wave, u_moe_ws, W,
                                           /*run_shared=*/false, /*use_pf_bufs=*/true);
                    detail::hip_add_f32(stream, pf.d_y, pf.d_y_cold_wave, uint64_t(W) * H);
                } else {
                    const uint32_t side_bk = weights.expert_metas[il].side_block_k;
                    kern::moe_prefill_split_ex(*dev, stream, lw.expert_type, lw.expert_down_type,
                                               lw.shared_type, lw.shared_down_type,
                                               pf.stage_slots_dev[buf].dev, u_moe_ids,
                                               u_moe_weights, pf.d_mix, lw.shared_gate_bf16, pf.d_y,
                                               u_moe_ws, pf.moe_ws_bytes, W, E, k, H, F,
                                               /*run_shared=*/false, /*accum_y=*/true, side_bk);
                }
            }
            dev->record_event(pf.ev_stage_consumed[buf], stream);
            if (w + 1u < n_waves) {
                stage_wave(w + 1u);
            }
        }
        // Ensure last wave finishes reading staging buffer before next layer reuses it
        dev->sync_event(pf.ev_stage_consumed[(n_waves - 1u) & 1u]);
    }

    StepOutput prefill(uint32_t slot, const std::vector<int32_t>& tokens,
                       const kern::SampleParams& sample_params, bool update_seen,
                       bool return_logits, bool return_all_logits,
                       const LayerCaptureFn& on_layer) {
        return prefill_impl(slot, tokens, /*images=*/nullptr, 0, sample_params, update_seen,
                            return_logits, return_all_logits, on_layer);
    }

    // Validate image slices against a T-token prompt and build the exact HF
    // Qwen4ExpModel::get_rope_index 3-D (t, h, w) coordinates for all T tokens, starting at
    // absolute position pos_before with the slot's current rope_delta. Returns the new
    // rope_delta after the prompt.
    static int64_t build_mrope_schedule(size_t T, const ImageEmbedSlice* images, size_t n_images,
                                        uint64_t pos_before, int64_t rope_delta,
                                        std::vector<int32_t>& pos_thw_all) {
        size_t prev_end = 0;
        for (size_t ii = 0; ii < n_images; ++ii) {
            const auto& im = images[ii];
            if (im.spatial_merge == 0 || im.grid_t == 0 ||
                im.grid_h == 0 || im.grid_w == 0 ||
                (im.grid_h % im.spatial_merge) != 0 ||
                (im.grid_w % im.spatial_merge) != 0) {
                throw std::runtime_error("engine::prefill_multimodal: invalid image grid_thw");
            }
            const size_t llm_h = im.grid_h / im.spatial_merge;
            const size_t llm_w = im.grid_w / im.spatial_merge;
            const size_t n_tok = size_t(im.grid_t) * llm_h * llm_w;
            if (!im.embeds) {
                throw std::runtime_error("engine::prefill_multimodal: null image embeds");
            }
            if (im.token_offset < prev_end || im.token_offset + n_tok > T) {
                throw std::runtime_error(
                    "engine::prefill_multimodal: image slice out of range or overlapping");
            }
            prev_end = im.token_offset + n_tok;
        }
        pos_thw_all.resize(T * 3u);
        int64_t cur_pos = int64_t(pos_before) + rope_delta;
        size_t cursor = 0;
        for (size_t ii = 0; ii < n_images; ++ii) {
            const auto& im = images[ii];
            while (cursor < im.token_offset) {
                const int32_t p = int32_t(cur_pos++);
                pos_thw_all[cursor * 3u + 0u] = p;
                pos_thw_all[cursor * 3u + 1u] = p;
                pos_thw_all[cursor * 3u + 2u] = p;
                ++cursor;
            }
            const uint32_t llm_t = im.grid_t;
            const uint32_t llm_h = im.grid_h / im.spatial_merge;
            const uint32_t llm_w = im.grid_w / im.spatial_merge;
            for (uint32_t tt = 0; tt < llm_t; ++tt) {
                for (uint32_t hh = 0; hh < llm_h; ++hh) {
                    for (uint32_t ww = 0; ww < llm_w; ++ww) {
                        pos_thw_all[cursor * 3u + 0u] = int32_t(cur_pos + int64_t(tt));
                        pos_thw_all[cursor * 3u + 1u] = int32_t(cur_pos + int64_t(hh));
                        pos_thw_all[cursor * 3u + 2u] = int32_t(cur_pos + int64_t(ww));
                        ++cursor;
                    }
                }
            }
            cur_pos += int64_t(std::max(llm_h, llm_w));
        }
        while (cursor < T) {
            const int32_t p = int32_t(cur_pos++);
            pos_thw_all[cursor * 3u + 0u] = p;
            pos_thw_all[cursor * 3u + 1u] = p;
            pos_thw_all[cursor * 3u + 2u] = p;
            ++cursor;
        }
        return cur_pos - int64_t(pos_before + uint64_t(T));
    }

    MultimodalPrefillPlan prepare_multimodal_prefill(uint32_t slot, const PrefillInput& input) const {
        if (slot >= cfg.max_slots) {
            throw std::runtime_error("engine::prepare_multimodal_prefill: bad slot " +
                                     std::to_string(slot));
        }
        if (input.tokens.empty()) {
            throw std::runtime_error("engine::prepare_multimodal_prefill: empty token sequence");
        }
        MultimodalPrefillPlan plan{};
        plan.slot = slot;
        plan.base_pos = pool->pos(slot);
        plan.rope_delta_before = slot_rope_delta[slot];
        plan.input = input;
        plan.rope_delta_after = build_mrope_schedule(
            input.tokens.size(), input.images.empty() ? nullptr : input.images.data(),
            input.images.size(), plan.base_pos, plan.rope_delta_before, plan.pos_thw);
        plan.cursor = 0;
        return plan;
    }

    StepOutput prefill_multimodal_chunk(MultimodalPrefillPlan& plan, size_t chunk_len,
                                        const kern::SampleParams& sample_params, bool update_seen,
                                        bool return_logits) {
        const uint32_t slot = plan.slot;
        if (slot >= cfg.max_slots) {
            throw std::runtime_error("engine::prefill_multimodal_chunk: bad slot");
        }
        const size_t T_all = plan.input.tokens.size();
        if (plan.cursor >= T_all) {
            throw std::runtime_error("engine::prefill_multimodal_chunk: plan already complete");
        }
        if (pool->pos(slot) != plan.base_pos + plan.cursor) {
            throw std::runtime_error("engine::prefill_multimodal_chunk: slot position moved since "
                                     "the plan was prepared");
        }
        if (plan.cursor == 0u && slot_rope_delta[slot] != plan.rope_delta_before) {
            throw std::runtime_error("engine::prefill_multimodal_chunk: rope_delta changed");
        }
        if (chunk_len == 0u) {
            throw std::runtime_error("engine::prefill_multimodal_chunk: chunk_len is zero");
        }
        const size_t n = std::min(std::max<size_t>(1u, chunk_len), T_all - plan.cursor);
        const std::vector<int32_t> sub(plan.input.tokens.begin() + ptrdiff_t(plan.cursor),
                                       plan.input.tokens.begin() + ptrdiff_t(plan.cursor + n));
        MmChunkCtx mc{};
        mc.pos_thw = plan.pos_thw.data() + plan.cursor * 3u;
        mc.tok_base = plan.cursor;
        mc.prompt_end_pos = plan.base_pos + uint64_t(T_all);
        mc.final_chunk = (plan.cursor + n == T_all);
        if (mc.final_chunk) {
            mc.rope_delta_after = plan.rope_delta_after;
        } else {
            // rope_delta for a text continuation at the chunk end (what decode / text prefill
            // would use if the plan stopped here). Inside an image: the delta at its start.
            // The image chunks themselves carry explicit 3-D positions, so this never changes
            // their numerics (rope_delta only feeds 1-D positions).
            size_t c = plan.cursor + n;
            for (const auto& im : plan.input.images) {
                const size_t len = size_t(im.grid_t) * (im.grid_h / im.spatial_merge) *
                                   (im.grid_w / im.spatial_merge);
                if (c > im.token_offset && c < im.token_offset + len) {
                    c = im.token_offset;
                    break;
                }
            }
            mc.rope_delta_after = int64_t(plan.pos_thw[c * 3u]) - int64_t(plan.base_pos + c);
        }
        StepOutput out = prefill_impl(
            slot, sub, plan.input.images.empty() ? nullptr : plan.input.images.data(),
            plan.input.images.size(), sample_params, mc.final_chunk && update_seen,
            mc.final_chunk && return_logits, /*return_all_logits=*/false, nullptr, &mc);
        plan.cursor += n;
        if (!mc.final_chunk) {
            out.tokens.clear();
            out.logits.clear();
        }
        return out;
    }

    StepOutput prefill_multimodal(uint32_t slot, const PrefillInput& input,
                                  const kern::SampleParams& sample_params, bool update_seen,
                                  bool return_logits, bool return_all_logits,
                                  const LayerCaptureFn& on_layer) {
        return prefill_impl(slot, input.tokens,
                            input.images.empty() ? nullptr : input.images.data(),
                            input.images.size(), sample_params, update_seen, return_logits,
                            return_all_logits, on_layer);
    }

    StepOutput prefill_impl(uint32_t slot, const std::vector<int32_t>& tokens,
                            const ImageEmbedSlice* images, size_t n_images,
                            const kern::SampleParams& sample_params, bool update_seen,
                            bool return_logits, bool return_all_logits,
                            const LayerCaptureFn& on_layer, const MmChunkCtx* mmc = nullptr) {
        if (slot >= cfg.max_slots) {
            throw std::runtime_error("engine::prefill: bad slot " + std::to_string(slot));
        }
        if (tokens.empty()) {
            throw std::runtime_error("engine::prefill: empty token sequence");
        }
        const size_t T = tokens.size();
        for (size_t i = 0; i < T; ++i) {
            if (tokens[i] < 0 || uint32_t(tokens[i]) >= spec.vocab) {
                throw std::runtime_error("engine::prefill: token_id out of range (" +
                                         std::to_string(tokens[i]) + " vs vocab " +
                                         std::to_string(spec.vocab) + ")");
            }
        }

        // Validate image slices (sorted, non-overlapping, in-bounds) and compute 3-D M-RoPE
        // positions if any images are present.
        const bool has_images = (images != nullptr && n_images > 0);
        std::vector<int32_t> pos_thw_all;
        const uint64_t pos_before = pool->pos(slot);
        int64_t new_rope_delta = slot_rope_delta[slot];
        const size_t img_tok_base = mmc ? mmc->tok_base : 0u;
        if (has_images && mmc) {
            // Resumable chunk of a prepared plan: positions were computed for the whole prompt
            // (images may straddle chunk boundaries); rope_delta only changes on the last chunk,
            // exactly as single-shot prefill keeps it fixed until the end.
            if (!mmc->pos_thw) throw std::runtime_error("engine::prefill: null chunk schedule");
            pos_thw_all.assign(mmc->pos_thw, mmc->pos_thw + T * 3u);
            new_rope_delta = mmc->rope_delta_after;
        } else if (has_images) {
            new_rope_delta = build_mrope_schedule(T, images, n_images, pos_before,
                                                  slot_rope_delta[slot], pos_thw_all);
        }

        const uint64_t df_prompt_end =
            (mmc && mmc->prompt_end_pos > 0ull) ? mmc->prompt_end_pos : (pos_before + uint64_t(T));
        const uint64_t df_keep_from =
            (dflash.enabled && df_prompt_end > uint64_t(weights.dflash2.spec.sliding_window))
                ? (df_prompt_end - uint64_t(weights.dflash2.spec.sliding_window))
                : 0ull;

        if (!pool->append(slot, uint64_t(T))) {
            throw std::runtime_error("engine::prefill: KV pool capacity exceeded");
        }
        const uint64_t mtp_pos_before = mtp.enabled ? mtp.pool->pos(slot) : 0ull;
        if (mtp.enabled) {
            if (mtp_pos_before != pos_before) {
                pool->rollback(slot, pos_before, stream);
                throw std::runtime_error("engine::prefill: MTP pool position out of sync with trunk");
            }
            if (!mtp.pool->append(slot, uint64_t(T))) {
                pool->rollback(slot, pos_before, stream);
                throw std::runtime_error("engine::prefill: MTP KV pool capacity exceeded");
            }
        }

        try {
            if (hybrid.expert_cache.is_hybrid()) {
                hybrid.expert_cache.flush_promotions(hybrid.copy_stream);
                hybrid.has_pending_promote = false;
            }
            ensure_prefill_scratch();
        } catch (...) {
            pool->rollback(slot, pos_before, stream);
            if (mtp.enabled) mtp.pool->rollback(slot, mtp_pos_before, stream);
            throw;
        }

        const uint32_t H = spec.hidden;
        const uint32_t hc = spec.hc_streams;
        const uint32_t hcd = uint32_t(spec.hc_dim);
        const uint32_t hclr = spec.hc_low_rank;
        const uint32_t E = spec.n_experts;
        const uint32_t k = spec.n_experts_used;
        const uint32_t F = spec.f_expert;
        const uint32_t V = spec.vocab;
        const float eps = spec.rms_eps;

        const auto& sl = states->layout();
        const kern::GdnDims gdn_dims{
            uint32_t(spec.gdn_key_dim),
            uint32_t(spec.gdn_value_dim),
            spec.gdn_qk_heads,
            spec.gdn_v_heads,
            weights_gdn_v_grouped,
        };
        const uint64_t single_gdn_state_floats = uint64_t(spec.gdn_v_heads) * 128u * 128u;
        const uint64_t single_gdn_conv_floats = uint64_t(3) * spec.gdn_conv_dim;

        StepOutput out;
        out.tokens.resize(1);
        if (return_all_logits) {
            out.logits.resize(T * size_t(V));
        } else if (return_logits) {
            out.logits.resize(size_t(V));
        }

        std::vector<float> capture_buf;
        if (on_layer) capture_buf.resize(size_t(pf.cap_W) * hcd);

        // Union slice pointers (disjoint lifetimes across PLE / GDN / QSA / MoE).
        auto* u_ple_key = reinterpret_cast<float*>(pf.d_union + pf.ple_key_off);
        auto* u_ple_val = reinterpret_cast<float*>(pf.d_union + pf.ple_val_off);
        auto* u_ple_gv = reinterpret_cast<float*>(pf.d_union + pf.ple_gv_off);
        auto* u_ple_nconv = reinterpret_cast<float*>(pf.d_union + pf.ple_nconv_off);
        auto* u_ple_out = reinterpret_cast<float*>(pf.d_union + pf.ple_out_off);

        auto* u_gdn_qkv = reinterpret_cast<float*>(pf.d_union + pf.gdn_qkv_off);
        auto* u_gdn_z = reinterpret_cast<float*>(pf.d_union + pf.gdn_z_off);
        auto* u_gdn_a = reinterpret_cast<float*>(pf.d_union + pf.gdn_a_off);
        auto* u_gdn_b = reinterpret_cast<float*>(pf.d_union + pf.gdn_b_off);
        auto* u_gdn_o = reinterpret_cast<float*>(pf.d_union + pf.gdn_o_off);
        void* u_gdn_ws = pf.d_union + pf.gdn_ws_off;

        auto* u_qsa_qg = reinterpret_cast<float*>(pf.d_union + pf.qsa_qg_off);
        auto* u_qsa_k = reinterpret_cast<float*>(pf.d_union + pf.qsa_k_off);
        auto* u_qsa_v = reinterpret_cast<float*>(pf.d_union + pf.qsa_v_off);
        auto* u_qsa_idx = reinterpret_cast<float*>(pf.d_union + pf.qsa_idx_off);
        auto* u_qsa_out = reinterpret_cast<float*>(pf.d_union + pf.qsa_out_off);
        void* u_qsa_ws = pf.d_union + pf.qsa_ws_off;

        auto* u_moe_logits = reinterpret_cast<float*>(pf.d_union + pf.moe_logits_off);
        auto* u_moe_ids = reinterpret_cast<int32_t*>(pf.d_union + pf.moe_ids_off);
        auto* u_moe_weights = reinterpret_cast<float*>(pf.d_union + pf.moe_weights_off);
        void* u_moe_ws = pf.d_union + pf.moe_ws_off;

        // Host staging for the final-token sampler (kept alive across chunk sync).
        kern::SampleParams h_sp = sample_params;
        if (h_sp.temperature > 0.0f && h_sp.seed == 0ull) {
            h_sp.seed = mix_seed(0x454D424552ull, slot, slot_steps[slot] + uint64_t(T - 1));
        }
        const uint32_t h_slot = slot;
        const uint8_t h_flag = update_seen ? 1u : 0u;

        auto sample_last_token = [&](const float* last_logits_dev) {
            dev->memcpy_h2d(d_sample_params, &h_sp, sizeof(kern::SampleParams), stream);
            dev->memcpy_h2d(d_batch_slots, &h_slot, sizeof(uint32_t), stream);
            dev->memcpy_h2d(d_batch_flags, &h_flag, sizeof(uint8_t), stream);
            detail::hip_gather_seen_i32(stream, d_slot_seen, d_batch_slots, d_batch_seen, 1u, V);
            kern::sample(*dev, stream, last_logits_dev, d_batch_seen, d_sample_params, d_sample_ws,
                         d_out_tokens, 1u, V);
            detail::hip_update_seen_i32(stream, d_slot_seen, d_batch_slots, d_out_tokens,
                                        d_batch_flags, 1u, V);
            dev->memcpy_d2h(out.tokens.data(), d_out_tokens, sizeof(int32_t), stream);
        };

        const bool pf_prof_on = []() {
            const char* e = std::getenv("EMBER_PROFILE_PREFILL");
            return e && e[0] != '\0' && std::strcmp(e, "0") != 0;
        }();
        using PfClock = std::chrono::steady_clock;
        auto pf_ms = [](PfClock::time_point a, PfClock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        std::array<double, PP_COUNT> pf_phase_ms{};
        std::array<uint64_t, PP_COUNT> pf_phase_calls{};
        double pf_wall_total_ms = 0.0;
        double pf_embd_ms = 0.0;
        double pf_ple_host_ms = 0.0;
        double pf_ovl_prep_ms = 0.0;
        double pf_gpu_span_ms = 0.0;
        uint32_t pf_chunks = 0;

        auto prep_chunk_host = [&](uint32_t buf_idx, size_t c_off, uint32_t c_W,
                                   double& emb_acc_ms, double& ple_acc_ms) {
            const auto t0 = pf_prof_on ? PfClock::now() : PfClock::time_point{};
            float* emb_dst = static_cast<float*>(pf.h_embd[buf_idx].host);
            float* mtp_emb_dst =
                mtp.enabled ? static_cast<float*>(pf.h_mtp_emb[buf_idx].host) : nullptr;
            size_t img_cursor = 0;
            for (uint32_t m = 0; m < c_W; ++m) {
                const size_t tok_idx = c_off + m;
                const size_t img_idx = tok_idx + img_tok_base; // index in the full prompt
                const float* img_vec = nullptr;
                if (has_images) {
                    while (img_cursor < n_images) {
                        const auto& im = images[img_cursor];
                        const size_t im_len = size_t(im.grid_t) *
                                              (im.grid_h / im.spatial_merge) *
                                              (im.grid_w / im.spatial_merge);
                        if (img_idx < im.token_offset) break;
                        if (img_idx < im.token_offset + im_len) {
                            img_vec = im.embeds + (img_idx - im.token_offset) * size_t(H);
                            break;
                        }
                        ++img_cursor;
                    }
                }
                const float* row_ptr = tmp_embd_row.data();
                if (img_vec) {
                    row_ptr = img_vec;
                } else {
                    dequant_loaded_embd_row(weights, H, tokens[tok_idx], tmp_embd_row.data());
                }
                if (mtp_emb_dst) {
                    std::memcpy(mtp_emb_dst + size_t(m) * H, row_ptr, size_t(H) * sizeof(float));
                }
                for (uint32_t s = 0; s < hc; ++s) {
                    std::memcpy(emb_dst + (size_t(m) * hc + s) * H, row_ptr,
                                size_t(H) * sizeof(float));
                }
            }
            const auto t1 = pf_prof_on ? PfClock::now() : PfClock::time_point{};
            if (spec.ple.present) {
                const uint32_t n_heads = spec.ple.n_heads;
                for (uint32_t m = 0; m < c_W; ++m) {
                    ple_hashers[slot]->push_and_rows(
                        int64_t(tokens[c_off + m]), pf.ple_rows_host.data() + size_t(m) * n_heads);
                }
                pf.ngram_gather->gather(pf.ple_rows_host.data(), c_W, buf_idx);
            }
            const auto t2 = pf_prof_on ? PfClock::now() : PfClock::time_point{};
            if (pf_prof_on) {
                emb_acc_ms += pf_ms(t0, t1);
                ple_acc_ms += pf_ms(t1, t2);
            }
        };

        // Phase 4: Macro-window layer-major hybrid prefill.
        // Streams each layer's cold experts across PCIe ONCE per macro-window instead of
        // once per W-token chunk. Auto-enabled by cost model when saved cold-expert PCIe
        // traffic ((C - 1) * cold_experts_bytes) >= 0.85 * added host activation traffic.
        // Override with EMBER_LAYER_MAJOR=1 (force) / 0 (off), EMBER_LAYER_MAJOR_MACRO=N,
        // and EMBER_LM_BF16=0 (all FP32) / 1 (default: lm_S FP32, lm_mix/lm_y BF16) / 2 (all BF16).
        int lm_env_mode = -1; // -1 = auto, 0 = force off, 1 = force on
        if (const char* e = std::getenv("EMBER_LAYER_MAJOR")) {
            if (e[0] != '\0') {
                if (std::strcmp(e, "0") == 0) lm_env_mode = 0;
                else if (std::strcmp(e, "1") == 0) lm_env_mode = 1;
            }
        }
        const bool can_my_bf16 =
            (pf.moe_ws_off + pf.moe_ws_bytes) >= size_t(pf.cap_W) * H * sizeof(uint16_t);
        const bool can_s_bf16 =
            can_my_bf16 && (pf.union_bytes >= size_t(pf.cap_W) * hcd * sizeof(uint16_t));
        int lm_bf16_mode = can_my_bf16 ? 1 : 0; // 0=f32, 1=mix/y bf16 + S f32, 2=all bf16
        if (const char* eb = std::getenv("EMBER_LM_BF16")) {
            if (eb[0] != '\0') {
                if (std::strcmp(eb, "0") == 0) lm_bf16_mode = 0;
                else if (std::strcmp(eb, "1") == 0) lm_bf16_mode = can_my_bf16 ? 1 : 0;
                else if (std::strcmp(eb, "2") == 0) lm_bf16_mode = can_s_bf16 ? 2 : (can_my_bf16 ? 1 : 0);
            }
        }
        const bool lm_s_bf16 = (lm_bf16_mode >= 2);
        const bool lm_my_bf16 = (lm_bf16_mode >= 1);
        const size_t lm_s_eb = lm_s_bf16 ? sizeof(uint16_t) : sizeof(float);
        const size_t lm_my_eb = lm_my_bf16 ? sizeof(uint16_t) : sizeof(float);
        const size_t lm_elem_b = lm_s_eb * 16u + lm_my_eb; // cache key for buffer reallocation
        const bool lm_eligible = (lm_env_mode != 0) && hybrid.expert_cache.is_hybrid() &&
                                 T > size_t(pf.cap_W) && !return_all_logits && !on_layer &&
                                 !has_images;
        size_t T_macro = 16384u;
        bool use_layer_major = false;
        if (lm_eligible) {
            const uint64_t ple_rows_bpt =
                spec.ple.present ? uint64_t(spec.ple.n_heads) * sizeof(int64_t) : 0ull;
            const uint64_t pinned_bpt =
                uint64_t(hcd) * uint64_t(lm_s_eb) + uint64_t(2u * H) * uint64_t(lm_my_eb) +
                uint64_t(hc) * sizeof(float) +
                uint64_t(k) * (sizeof(int32_t) + sizeof(float));
            const uint64_t bytes_per_tok = std::max<uint64_t>(1ull, pinned_bpt + ple_rows_bpt);

            uint32_t n_cold_layers = 0u;
            for (uint32_t il = 0; il < spec.n_layers; ++il) {
                if (!hybrid.expert_cache.layer_all_resident(il)) ++n_cold_layers;
            }
            const uint64_t cold_bytes = hybrid.expert_cache.plan().cold_experts_bytes;
            const uint64_t avg_layer_cold =
                (n_cold_layers > 0u)
                    ? ((cold_bytes + uint64_t(n_cold_layers) - 1ull) / uint64_t(n_cold_layers))
                    : 0ull;
            // Estimate temporary pinned wave staging (2 banks <= 2 GiB, else 1 bank <= 1.5 GiB)
            // plus DFlash2 tap buffer (sliding_window rows on the final macro-batch).
            const uint64_t est_wave_bytes =
                (avg_layer_cold * 2ull <= (2048ull << 20))
                    ? std::min<uint64_t>(2048ull << 20,
                                         avg_layer_cold * 2ull + (avg_layer_cold / 4ull))
                    : std::min<uint64_t>(1536ull << 20, avg_layer_cold);
            const uint64_t est_tap_bytes =
                dflash.enabled
                    ? uint64_t(weights.dflash2.spec.sliding_window) * uint64_t(dflash.n_taps) *
                          uint64_t(H) * sizeof(float)
                    : 0ull;

            const uint64_t live_host = read_live_mem_available_bytes();
            const uint64_t avail_host =
                (live_host > 0ull) ? live_host : hybrid.expert_cache.plan().host_mem_avail_bytes;
            const uint64_t total_host = read_live_mem_total_bytes();
            const uint64_t pinned_now = dev->tracker().live_bytes(rt::MemClass::PinnedHost);

            // Cap pinned staging below AMDGPU TTM pinned ceiling (~50% of MemTotal minus 1 GiB).
            uint64_t ttm_pinned_avail = ~uint64_t(0);
            if (total_host > 0ull) {
                const uint64_t ttm_cap = total_host / 2ull;
                const uint64_t ttm_used = pinned_now + est_wave_bytes + (1024ull << 20);
                ttm_pinned_avail =
                    (ttm_cap > ttm_used) ? std::max<uint64_t>(256ull << 20, ttm_cap - ttm_used)
                                         : (256ull << 20);
            }

            // Adaptive macro-batch sizing (RAII-released immediately on prefill() exit):
            // Scale up to 32,768 tokens (16 x 2048 chunks) whenever live MemAvailable comfortably
            // holds pf.lm_* + lm_wave_stage + tap + >= 6 GiB safety margin (and TTM pinned limit);
            // otherwise gracefully shrink to <= 16K / 8K / 4K on lower-RAM boxes.
            constexpr uint64_t kSafetyMargin = 6ull << 30;
            const uint64_t fixed_extra = est_wave_bytes + est_tap_bytes + kSafetyMargin;
            uint64_t base_budget = (avail_host > 0ull)
                ? std::min<uint64_t>(1536ull << 20,
                                     std::max<uint64_t>(256ull << 20, avail_host / 4ull))
                : (1536ull << 20);
            uint64_t safe_budget = (avail_host > fixed_extra)
                ? std::min<uint64_t>(4096ull << 20, avail_host - fixed_extra)
                : 0ull;
            base_budget = std::min(base_budget, ttm_pinned_avail);
            safe_budget = std::min(safe_budget, ttm_pinned_avail);

            bool lm_macro_explicit = false;
            uint64_t explicit_budget = std::max(base_budget, safe_budget);
            if (const char* em = std::getenv("EMBER_LAYER_MAJOR_MACRO")) {
                if (em[0] != '\0') {
                    const long long v = std::atoll(em);
                    if (v > 0) {
                        T_macro = size_t(v);
                        lm_macro_explicit = true;
                        if (avail_host >= (24ull << 30)) {
                            explicit_budget = std::min<uint64_t>(
                                ttm_pinned_avail,
                                std::min<uint64_t>(6144ull << 20, avail_host / 4ull));
                        }
                    }
                }
            }
            if (lm_macro_explicit) {
                const size_t max_by_ram = size_t(
                    std::max<uint64_t>(pf.cap_W, explicit_budget / bytes_per_tok));
                T_macro = std::min(T_macro, max_by_ram);
            } else {
                const size_t max_base = std::min<size_t>(
                    16384u, size_t(base_budget / bytes_per_tok));
                const size_t max_safe = std::min<size_t>(
                    32768u, size_t(safe_budget / bytes_per_tok));
                T_macro = std::max<size_t>(size_t(pf.cap_W), std::max(max_base, max_safe));
            }
            if (T_macro >= size_t(pf.cap_W)) {
                T_macro = (T_macro / size_t(pf.cap_W)) * size_t(pf.cap_W);
            } else {
                T_macro = size_t(pf.cap_W);
            }

            if (lm_env_mode == 1) {
                use_layer_major = true;
            } else {
                const size_t N0 = std::min(T, T_macro);
                const uint32_t C0 = uint32_t((N0 + pf.cap_W - 1u) / pf.cap_W);
                const uint64_t saved_cold_bytes =
                    (C0 > 1u) ? uint64_t(C0 - 1u) * cold_bytes : 0ull;
                const uint64_t added_act_bytes =
                    uint64_t(N0) * (uint64_t(spec.n_layers) * 2u * hcd * lm_s_eb +
                                    uint64_t(n_cold_layers) * 5u * H * lm_my_eb);
                use_layer_major =
                    (C0 > 1u) && (saved_cold_bytes * 100ull >= added_act_bytes * 85ull);
                if (!use_layer_major && (prof.enabled || pf_prof_on)) {
                    std::fprintf(stderr,
                                 "[prefill] mode=chunk-major (auto: cold_saved=%.2f GiB < "
                                 "0.85*act=%.2f GiB, C=%u)\n",
                                 double(saved_cold_bytes) / double(1ull << 30),
                                 0.85 * double(added_act_bytes) / double(1ull << 30), C0);
                }
            }
        }

        if (use_layer_major) {
            struct LmHostReleaseGuard {
                Engine::Impl* self;
                ~LmHostReleaseGuard() {
                    // Sync all streams that may still be touching the temporary pinned
                    // layer-major staging buffers before freeing them back to the OS.
                    try {
                        if (self->sync && self->stream) {
                            self->sync->record_and_sync(self->stream);
                        } else if (self->dev && self->stream) {
                            self->dev->sync_stream(self->stream);
                        }
                    } catch (...) {}
                    try {
                        if (self->dev && self->pf.lm_copy_stream) {
                            self->dev->sync_stream(self->pf.lm_copy_stream);
                        }
                    } catch (...) {}
                    try {
                        if (self->dev && self->hybrid.copy_stream) {
                            self->dev->sync_stream(self->hybrid.copy_stream);
                        }
                    } catch (...) {}
                    self->pf.lm_S.release(self->dev.get());
                    self->pf.lm_inj.release(self->dev.get());
                    self->pf.lm_mix.release(self->dev.get());
                    self->pf.lm_y.release(self->dev.get());
                    self->pf.lm_ids.release(self->dev.get());
                    self->pf.lm_wts.release(self->dev.get());
                    if (self->pf.d_lm_ids.dev && self->dev) {
                        self->dev->free(self->pf.d_lm_ids);
                        self->pf.d_lm_ids = rt::DeviceBuffer{};
                    }
                    if (self->pf.d_lm_wts.dev && self->dev) {
                        self->dev->free(self->pf.d_lm_wts);
                        self->pf.d_lm_wts = rt::DeviceBuffer{};
                    }
                    for (int i = 0; i < 2; ++i) {
                        self->pf.lm_wave_stage[i].release(self->dev.get());
                        self->pf.lm_wave_slots[i].release(self->dev.get());
                    }
                    self->pf.lm_cap_N = 0;
                    self->pf.lm_elem_bytes = 0;
                    self->pf.lm_wave_cap = 0;
                    self->pf.lm_wave_bytes_cap = 0;
                    self->pf.lm_wave_banks = 0;
                }
            } lm_host_guard{this};
            const size_t alloc_N = std::min(T, T_macro);
            const auto t_lm_start = pf_prof_on ? PfClock::now() : PfClock::time_point{};
            if (alloc_N > pf.lm_cap_N || lm_elem_b != pf.lm_elem_bytes) {
                pf.lm_S.alloc(dev.get(), alloc_N * size_t(hcd) * lm_s_eb, "pf.lm_S");
                pf.lm_inj.alloc(dev.get(), alloc_N * size_t(hc) * sizeof(float), "pf.lm_inj");
                pf.lm_mix.alloc(dev.get(), alloc_N * size_t(H) * lm_my_eb, "pf.lm_mix");
                pf.lm_y.alloc(dev.get(), alloc_N * size_t(H) * lm_my_eb, "pf.lm_y");
                pf.lm_ids.alloc(dev.get(), alloc_N * size_t(k) * sizeof(int32_t), "pf.lm_ids");
                pf.lm_wts.alloc(dev.get(), alloc_N * size_t(k) * sizeof(float), "pf.lm_wts");
                // Stage all C chunks' routing ids/weights in VRAM (~1 MiB each for 32K*8)
                // so Pass B eliminates per-(wave, chunk) H2D copies on the compute stream.
                if (pf.d_lm_ids.dev) { dev->free(pf.d_lm_ids); pf.d_lm_ids = rt::DeviceBuffer{}; }
                if (pf.d_lm_wts.dev) { dev->free(pf.d_lm_wts); pf.d_lm_wts = rt::DeviceBuffer{}; }
                try {
                    pf.d_lm_ids = dev->alloc(alloc_N * size_t(k) * sizeof(int32_t), "pf.d_lm_ids",
                                             rt::MemClass::Workspace);
                    pf.d_lm_wts = dev->alloc(alloc_N * size_t(k) * sizeof(float), "pf.d_lm_wts",
                                             rt::MemClass::Workspace);
                } catch (...) {
                    if (pf.d_lm_ids.dev) { dev->free(pf.d_lm_ids); pf.d_lm_ids = rt::DeviceBuffer{}; }
                    if (pf.d_lm_wts.dev) { dev->free(pf.d_lm_wts); pf.d_lm_wts = rt::DeviceBuffer{}; }
                }
                pf.lm_cap_N = alloc_N;
                pf.lm_elem_bytes = lm_elem_b;
            }
            const auto t_lm_alloc = pf_prof_on ? PfClock::now() : PfClock::time_point{};

            auto* S_host_b = static_cast<uint8_t*>(pf.lm_S.ptr);
            auto* inj_host = static_cast<float*>(pf.lm_inj.ptr);
            auto* mix_host_b = static_cast<uint8_t*>(pf.lm_mix.ptr);
            auto* y_host_b = static_cast<uint8_t*>(pf.lm_y.ptr);
            auto* ids_host = static_cast<int32_t*>(pf.lm_ids.ptr);
            auto* wts_host = static_cast<float*>(pf.lm_wts.ptr);
            auto* d_lm_ids_all = static_cast<int32_t*>(pf.d_lm_ids.dev);
            auto* d_lm_wts_all = static_cast<float*>(pf.d_lm_wts.dev);
            const bool have_vram_routing = (d_lm_ids_all != nullptr && d_lm_wts_all != nullptr);
            auto* d_bf16_tmp = reinterpret_cast<uint16_t*>(pf.d_union);

            auto f32_to_bf16_host = [](float x) -> uint16_t {
                uint32_t u = 0;
                std::memcpy(&u, &x, 4);
                if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
                return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
            };
            auto lm_h2d = [&](float* d_dst, const uint8_t* h_src, size_t elems, bool use_bf16) {
                if (use_bf16) {
                    dev->memcpy_h2d(d_bf16_tmp, h_src, uint64_t(elems) * sizeof(uint16_t), stream);
                    detail::hip_bf16_to_f32(stream, d_dst, d_bf16_tmp, uint64_t(elems));
                } else {
                    dev->memcpy_h2d(d_dst, h_src, uint64_t(elems) * sizeof(float), stream);
                }
            };
            auto lm_d2h = [&](uint8_t* h_dst, const float* d_src, size_t elems, bool use_bf16) {
                if (use_bf16) {
                    detail::hip_f32_to_bf16(stream, d_bf16_tmp, d_src, uint64_t(elems));
                    dev->memcpy_d2h(h_dst, d_bf16_tmp, uint64_t(elems) * sizeof(uint16_t), stream);
                } else {
                    dev->memcpy_d2h(h_dst, d_src, uint64_t(elems) * sizeof(float), stream);
                }
            };

            // Build pool of free [cap_W][H] FP32 VRAM slices available during Pass B
            // (0 extra VRAM allocated: reuses pf.d_S, pf.d_norm_s, pf.d_ple_e, and pf.d_union tail).
            const size_t wh_floats = size_t(pf.cap_W) * H;
            const size_t wh_bytes = wh_floats * sizeof(float);
            std::vector<float*> passb_free_slices;
            passb_free_slices.reserve(24);
            for (uint32_t s = 0; s < hc; ++s) {
                passb_free_slices.push_back(pf.d_S + size_t(s) * wh_floats);
                if (pf.d_S_alt != nullptr) {
                    passb_free_slices.push_back(pf.d_S_alt + size_t(s) * wh_floats);
                }
                passb_free_slices.push_back(pf.d_norm_s + size_t(s) * wh_floats);
            }
            if (pf.d_ple_e != nullptr &&
                uint64_t(spec.ple.n_heads) * spec.ple.head_dim >= uint64_t(H)) {
                passb_free_slices.push_back(pf.d_ple_e);
            }
            if (pf.d_mtp_emb != nullptr) {
                passb_free_slices.push_back(pf.d_mtp_emb);
            }
            {
                const size_t moe_end = (pf.moe_ws_off + pf.moe_ws_bytes + 255ull) & ~255ull;
                if (pf.union_bytes > moe_end) {
                    const size_t tail_slots = (pf.union_bytes - moe_end) / wh_bytes;
                    for (size_t i = 0; i < tail_slots; ++i) {
                        passb_free_slices.push_back(
                            reinterpret_cast<float*>(pf.d_union + moe_end + i * wh_bytes));
                    }
                }
            }

            double lm_embd_ms = 0.0, lm_passA_ms = 0.0, lm_passB_ms = 0.0, lm_head_ms = 0.0;
            double lm_ple_wait_ms = 0.0, lm_pb_pack_ms = 0.0, lm_pb_sync_ms = 0.0;
            double lm_pa_l1_ms = 0.0;
            uint32_t lm_last_C = 0, lm_last_Cvram = 0;

            auto make_chunk_mrope = [&](uint64_t chunk_pos,
                                        kern::QsaPrefillRope& mr) -> const kern::QsaPrefillRope* {
                mr = kern::QsaPrefillRope{};
                mr.pos_thw_dev = nullptr;
                mr.rope_delta = slot_rope_delta[slot];
                if ((chunk_pos % kQsaBlockSize) != 0ull) {
                    const uint64_t blk_start = (chunk_pos / kQsaBlockSize) * kQsaBlockSize;
                    if (blk_start < pos_before && slot_open_blk_valid[slot]) {
                        mr.has_open_blk_pos = true;
                        mr.open_blk_pos[0] = slot_open_blk_pos[slot][0];
                        mr.open_blk_pos[1] = slot_open_blk_pos[slot][1];
                        mr.open_blk_pos[2] = slot_open_blk_pos[slot][2];
                    }
                }
                return (mr.rope_delta != 0 || mr.has_open_blk_pos) ? &mr : nullptr;
            };

            const uint64_t stage_cap_bytes =
                uint64_t(PrefillScratch::kStageB) * hybrid.expert_cache.max_expert_slot_bytes();
            const bool fitq_exp = hybrid.expert_cache.is_fitq();
            const size_t slot_elem_b =
                fitq_exp ? sizeof(kern::FitqMoESlot) : sizeof(kern::MoESlot);
            const uint64_t slots_tbl_bytes = uint64_t(E + 1u) * slot_elem_b;
            bool stage_buf_used[2] = {false, false};
            bool layer_h2d_pending[2] = {false, false};
            uint32_t wave_bank_seq = 0u;
            bool passb_used_s = false;
            bool s_d2h_pending = false;
            uint32_t s_d2h_last_buf = 0u;

            // Compute max waves & exact cold byte footprint needed for any hybrid layer
            // and allocate ping-pong full-layer pinned wave buffers (2 banks when host
            // RAM permits, else 1) so pack_bg(il) packs Layer il immediately while
            // Layer il-1's Pass B H2D streams from the other bank.
            uint32_t max_layer_waves = 0u;
            uint64_t max_layer_cold_bytes = 0ull;
            std::vector<uint32_t> tmp_cold(E);
            for (uint32_t il = 0; il < spec.n_layers; ++il) {
                if (hybrid.expert_cache.layer_all_resident(il)) continue;
                const uint8_t* rm = hybrid.expert_cache.resident_mask(il);
                tmp_cold.clear();
                for (uint32_t e = 0; e < E; ++e) {
                    if (rm[e] == 0u) tmp_cold.push_back(e);
                }
                const auto lwaves = build_cold_waves(il, tmp_cold, stage_cap_bytes);
                const uint32_t nw = uint32_t(lwaves.size());
                uint64_t layer_b = 0ull;
                for (const auto& wv : lwaves) {
                    layer_b += (wv.total_bytes + 255ull) & ~255ull;
                }
                max_layer_waves = std::max(max_layer_waves, nw);
                max_layer_cold_bytes = std::max(max_layer_cold_bytes, layer_b);
            }
            if ((max_layer_waves > pf.lm_wave_cap || max_layer_cold_bytes > pf.lm_wave_bytes_cap) &&
                max_layer_waves > 0u && max_layer_cold_bytes > 0ull) {
                const uint64_t wave_bytes = max_layer_cold_bytes;
                const uint64_t live_h = read_live_mem_available_bytes();
                const uint64_t avail_h =
                    (live_h > 0ull) ? live_h : hybrid.expert_cache.plan().host_mem_avail_bytes;
                const uint32_t want_banks =
                    (wave_bytes * 2ull <= (2048ull << 20) &&
                     (avail_h == 0ull || wave_bytes * 6ull <= avail_h))
                        ? 2u
                        : ((wave_bytes <= (1536ull << 20) &&
                            (avail_h == 0ull || wave_bytes * 4ull <= avail_h))
                               ? 1u
                               : 0u);
                for (int i = 0; i < 2; ++i) {
                    pf.lm_wave_stage[i].release(dev.get());
                    pf.lm_wave_slots[i].release(dev.get());
                }
                pf.lm_wave_cap = 0u;
                pf.lm_wave_bytes_cap = 0ull;
                pf.lm_wave_banks = 0u;
                if (want_banks > 0u) {
                    uint32_t got_banks = 0u;
                    for (uint32_t b = 0; b < want_banks; ++b) {
                        pf.lm_wave_stage[b].alloc(dev.get(), size_t(wave_bytes),
                                                  b == 0u ? "pf.lm_wave_stage0"
                                                          : "pf.lm_wave_stage1",
                                                  /*allow_fallback=*/false);
                        pf.lm_wave_slots[b].alloc(
                            dev.get(), size_t(uint64_t(max_layer_waves) * slots_tbl_bytes),
                            b == 0u ? "pf.lm_wave_slots0" : "pf.lm_wave_slots1",
                            /*allow_fallback=*/false);
                        if (pf.lm_wave_stage[b].pinned.host && pf.lm_wave_slots[b].pinned.host) {
                            ++got_banks;
                        } else {
                            pf.lm_wave_stage[b].release(dev.get());
                            pf.lm_wave_slots[b].release(dev.get());
                            break;
                        }
                    }
                    if (got_banks > 0u) {
                        pf.lm_wave_cap = max_layer_waves;
                        pf.lm_wave_bytes_cap = wave_bytes;
                        pf.lm_wave_banks = got_banks;
                    }
                }
            }

            // Reusable single background worker for full-layer cold-expert wave packing.
            // Declared AFTER lm_host_guard so RAII joins before pinned wave buffers are released.
            struct PrepackWorker {
                std::mutex              mu;
                std::condition_variable cv_work;
                std::condition_variable cv_done;
                std::thread             worker;
                bool                    stop = false;
                bool                    busy = false;
                bool                    active = false;
                uint32_t                job_layer = UINT32_MAX;
                uint32_t                job_bank = 0u;
                bool                    job_wait_h2d = false;
                std::vector<uint32_t>   job_cold;
                std::vector<ColdWave>   job_waves;
                double                  job_sync_ms = 0.0;
                double                  job_pack_ms = 0.0;
                std::exception_ptr      job_err;

                Engine::Impl*           self = nullptr;
                uint64_t                slots_tbl_bytes = 0;
                bool                    prof_on = false;

                PrepackWorker(Engine::Impl* s, uint64_t stb, bool prof)
                    : self(s), slots_tbl_bytes(stb), prof_on(prof) {}

                void ensure_started() {
                    if (worker.joinable()) return;
                    worker = std::thread([this]() { loop(); });
                }

                void loop() {
                    for (;;) {
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv_work.wait(lk, [&]() { return stop || busy; });
                            if (stop && !busy) return;
                        }
                        double sync_ms = 0.0;
                        double pack_ms = 0.0;
                        std::exception_ptr err;
                        try {
                            const auto t_ws0 = prof_on ? PfClock::now() : PfClock::time_point{};
                            if (job_wait_h2d) {
                                self->dev->sync_event(self->pf.ev_layer_h2d_done[job_bank]);
                            }
                            const auto t_ws1 = prof_on ? PfClock::now() : PfClock::time_point{};
                            if (prof_on) {
                                sync_ms =
                                    std::chrono::duration<double, std::milli>(t_ws1 - t_ws0).count();
                            }
                            auto* stage_base =
                                static_cast<uint8_t*>(self->pf.lm_wave_stage[job_bank].ptr);
                            auto* slots_base =
                                static_cast<uint8_t*>(self->pf.lm_wave_slots[job_bank].ptr);
                            const uint32_t nw = uint32_t(job_waves.size());
                            for (uint32_t w = 0; w < nw; ++w) {
                                const uint32_t buf = w & 1u;
                                uint8_t* h_stage = stage_base + job_waves[w].stage_off;
                                auto* d_stage =
                                    static_cast<uint8_t*>(self->pf.stage_dev[buf].dev);
                                void* h_tbl = slots_base + uint64_t(w) * slots_tbl_bytes;
                                self->pack_cold_wave(job_layer, job_waves[w], job_cold, h_stage,
                                                     d_stage, h_tbl, slots_tbl_bytes);
                            }
                            const auto t_wp1 = prof_on ? PfClock::now() : PfClock::time_point{};
                            if (prof_on) {
                                pack_ms =
                                    std::chrono::duration<double, std::milli>(t_wp1 - t_ws1).count();
                            }
                        } catch (...) {
                            err = std::current_exception();
                        }
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            job_sync_ms = sync_ms;
                            job_pack_ms = pack_ms;
                            job_err = err;
                            busy = false;
                        }
                        cv_done.notify_one();
                    }
                }

                void submit(uint32_t il, uint32_t bank, bool wait_h2d,
                            std::vector<uint32_t>&& cold, std::vector<ColdWave>&& waves) {
                    wait_busy();
                    ensure_started();
                    job_layer = il;
                    job_bank = bank;
                    job_wait_h2d = wait_h2d;
                    job_cold = std::move(cold);
                    job_waves = std::move(waves);
                    job_sync_ms = 0.0;
                    job_pack_ms = 0.0;
                    job_err = nullptr;
                    active = true;
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        busy = true;
                    }
                    cv_work.notify_one();
                }

                void wait_busy() {
                    std::unique_lock<std::mutex> lk(mu);
                    cv_done.wait(lk, [&]() { return !busy; });
                }

                void wait_and_rethrow() {
                    wait_busy();
                    if (job_err) {
                        std::exception_ptr e = job_err;
                        job_err = nullptr;
                        active = false;
                        std::rethrow_exception(e);
                    }
                }

                ~PrepackWorker() {
                    if (worker.joinable()) {
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            stop = true;
                        }
                        cv_work.notify_one();
                        worker.join();
                    }
                }
            } prepack_worker(this, slots_tbl_bytes, pf_prof_on);

            // Double-buffered background PLE gather for macro-batch m+1 while macro-batch m
            // executes its layers on GPU (0 pinned TTM overhead; uses plain pageable host RAM
            // and reuses already-allocated pinned pf.h_embd[0..1] for chunk DMA).
            // Declared AFTER lm_host_guard so RAII joins cleanly before teardown.
            const uint64_t ple_row_floats =
                spec.ple.present ? uint64_t(spec.ple.n_heads) * uint64_t(spec.ple.head_dim) : 0ull;
            const uint64_t ple_macro_bytes =
                uint64_t(alloc_N) * ple_row_floats * sizeof(float);
            uint32_t ple_prefetch_banks = 0u;
            if (spec.ple.present && T > T_macro && ple_row_floats > 0ull &&
                ple_row_floats <= uint64_t(hcd) &&
                pf.h_embd[0].host != nullptr && pf.h_embd[1].host != nullptr &&
                ple_macro_bytes <= (512ull << 20)) {
                const uint64_t live_h = read_live_mem_available_bytes();
                const uint64_t avail_h =
                    (live_h > 0ull) ? live_h : hybrid.expert_cache.plan().host_mem_avail_bytes;
                constexpr uint64_t kPleHeadroom = 4ull << 30;
                const bool need_two = (T > 2u * T_macro);
                if (avail_h == 0ull ||
                    avail_h >= kPleHeadroom + (need_two ? 2ull : 1ull) * ple_macro_bytes) {
                    ple_prefetch_banks = need_two ? 2u : 1u;
                } else if (need_two && avail_h >= kPleHeadroom + ple_macro_bytes) {
                    ple_prefetch_banks = 1u;
                }
            }
            struct PleMacroPrefetch {
                std::vector<float>   buf[2];
                std::vector<int64_t> end_hist;
                std::exception_ptr   err;
                std::thread          thread;
                bool                 active = false;
                size_t               target_off = 0;
                size_t               target_N = 0;
                uint32_t             target_bank = 0u;

                void wait_and_rethrow() {
                    if (thread.joinable()) thread.join();
                    if (err) {
                        std::exception_ptr e = err;
                        err = nullptr;
                        active = false;
                        std::rethrow_exception(e);
                    }
                }

                ~PleMacroPrefetch() {
                    if (thread.joinable()) thread.join();
                }
            } ple_mp;

            auto launch_ple_macro_prefetch = [&](size_t next_off, uint32_t next_bank,
                                                 bool wait_ev0) {
                if (ple_prefetch_banks == 0u || next_off >= T || next_bank >= ple_prefetch_banks) {
                    return;
                }
                if (ple_mp.active) return;
                const size_t next_N = std::min(T_macro, T - next_off);
                if (next_N == 0u) return;
                try {
                    ple_mp.buf[next_bank].resize(next_N * size_t(ple_row_floats));
                } catch (const std::bad_alloc&) {
                    ple_mp.buf[next_bank].clear();
                    ple_mp.buf[next_bank].shrink_to_fit();
                    return;
                }
                PleHasher hasher_copy = *ple_hashers[slot];
                ple_mp.err = nullptr;
                ple_mp.target_off = next_off;
                ple_mp.target_N = next_N;
                ple_mp.target_bank = next_bank;
                ple_mp.active = true;
                const uint32_t n_heads = spec.ple.n_heads;
                const uint32_t cap_W_local = pf.cap_W;
                const int32_t* tok_ptr = tokens.data() + next_off;
                float* dst_buf = ple_mp.buf[next_bank].data();
                ple_mp.thread = std::thread(
                    [this, &ple_mp, next_N, wait_ev0, n_heads, cap_W_local, tok_ptr, dst_buf,
                     ple_row_floats, hasher_copy = std::move(hasher_copy)]() mutable {
                        try {
                            if (wait_ev0) {
                                dev->sync_event(pf.ev_ple_consumed[0]);
                            }
                            std::vector<int64_t> chunk_rows(size_t(cap_W_local) * size_t(n_heads));
                            for (size_t off = 0; off < next_N; off += cap_W_local) {
                                const uint32_t W_p =
                                    uint32_t(std::min<size_t>(cap_W_local, next_N - off));
                                for (uint32_t m = 0; m < W_p; ++m) {
                                    hasher_copy.push_and_rows(
                                        int64_t(tok_ptr[off + m]),
                                        chunk_rows.data() + size_t(m) * size_t(n_heads));
                                }
                                pf.ngram_gather->gather(chunk_rows.data(), W_p, 0u);
                                std::memcpy(dst_buf + off * size_t(ple_row_floats),
                                            pf.ngram_gather->staging(0u),
                                            size_t(W_p) * size_t(ple_row_floats) * sizeof(float));
                            }
                            ple_mp.end_hist = hasher_copy.snapshot();
                        } catch (...) {
                            ple_mp.err = std::current_exception();
                        }
                    });
            };

            for (size_t macro_off = 0; macro_off < T; macro_off += T_macro) {
                const size_t N = std::min(T_macro, T - macro_off);
                const uint32_t C = uint32_t((N + pf.cap_W - 1u) / pf.cap_W);
                const bool is_last_macro = (macro_off + N == T);
                const uint64_t macro_pos_start = pos_before + uint64_t(macro_off);
                const uint64_t macro_pos_end = macro_pos_start + uint64_t(N);
                const bool lm_tap_macro = dflash.enabled && (macro_pos_end > df_keep_from);
                const uint64_t lm_tap_pos0 =
                    lm_tap_macro ? std::max(macro_pos_start, df_keep_from) : macro_pos_end;
                const size_t lm_tap_rows =
                    lm_tap_macro ? size_t(macro_pos_end - lm_tap_pos0) : 0u;
                std::vector<float> lm_df_tap;
                if (lm_tap_rows > 0u) {
                    lm_df_tap.resize(lm_tap_rows * size_t(dflash.n_taps) * size_t(H));
                }

                if (prof.enabled || pf_prof_on) {
                    std::fprintf(stderr, "[prefill] mode=layer-major macro=%zu chunks=%u S=%s my=%s\n",
                                 N, C, lm_s_bf16 ? "bf16" : "f32", lm_my_bf16 ? "bf16" : "f32");
                }

                // 1. Dequantize token embeddings + HC_init [N][hc][H] into S_host_b
                const auto t_e0 = pf_prof_on ? PfClock::now() : PfClock::time_point{};
                if (N >= 256u && hybrid.cpu_moe) {
                    struct EmbCtx {
                        const detail::LoadedWeights* lw;
                        const int32_t*               toks;
                        uint32_t                     H;
                        uint32_t                     hc;
                        bool                         bf16;
                        uint8_t*                     S_dst;
                    };
                    EmbCtx ectx{&weights, tokens.data() + macro_off, H, hc, lm_s_bf16, S_host_b};
                    hybrid.cpu_moe->parallel_for_items(
                        uint32_t(N),
                        [](uint32_t j0, uint32_t j1, void* raw) {
                            const auto* ctx = static_cast<const EmbCtx*>(raw);
                            std::vector<float> row(ctx->H);
                            std::vector<uint16_t> row_bf16(ctx->bf16 ? ctx->H : 0u);
                            for (uint32_t m = j0; m < j1; ++m) {
                                dequant_loaded_embd_row(*ctx->lw, ctx->H, ctx->toks[m], row.data());
                                if (ctx->bf16) {
                                    for (uint32_t j = 0; j < ctx->H; ++j) {
                                        uint32_t u = 0;
                                        std::memcpy(&u, &row[j], 4);
                                        row_bf16[j] = ((u & 0x7FFFFFFFu) > 0x7F800000u)
                                            ? uint16_t((u >> 16) | 0x0040u)
                                            : uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
                                    }
                                    auto* dst_u16 = reinterpret_cast<uint16_t*>(ctx->S_dst);
                                    for (uint32_t s = 0; s < ctx->hc; ++s) {
                                        std::memcpy(dst_u16 + (size_t(m) * ctx->hc + s) * ctx->H,
                                                    row_bf16.data(),
                                                    size_t(ctx->H) * sizeof(uint16_t));
                                    }
                                } else {
                                    auto* dst_f32 = reinterpret_cast<float*>(ctx->S_dst);
                                    for (uint32_t s = 0; s < ctx->hc; ++s) {
                                        std::memcpy(dst_f32 + (size_t(m) * ctx->hc + s) * ctx->H,
                                                    row.data(), size_t(ctx->H) * sizeof(float));
                                    }
                                }
                            }
                        },
                        &ectx);
                } else {
                    std::vector<uint16_t> tmp_bf16(lm_s_bf16 ? H : 0u);
                    for (size_t m = 0; m < N; ++m) {
                        dequant_loaded_embd_row(weights, H, tokens[macro_off + m],
                                                tmp_embd_row.data());
                        if (lm_s_bf16) {
                            for (uint32_t j = 0; j < H; ++j) {
                                tmp_bf16[j] = f32_to_bf16_host(tmp_embd_row[j]);
                            }
                            auto* dst_u16 = reinterpret_cast<uint16_t*>(S_host_b);
                            for (uint32_t s = 0; s < hc; ++s) {
                                std::memcpy(dst_u16 + (m * hc + s) * H, tmp_bf16.data(),
                                            size_t(H) * sizeof(uint16_t));
                            }
                        } else {
                            auto* dst_f32 = reinterpret_cast<float*>(S_host_b);
                            for (uint32_t s = 0; s < hc; ++s) {
                                std::memcpy(dst_f32 + (m * hc + s) * H, tmp_embd_row.data(),
                                            size_t(H) * sizeof(float));
                            }
                        }
                    }
                }
                if (pf_prof_on) lm_embd_ms += pf_ms(t_e0, PfClock::now());

                // Build per-chunk VRAM (mix, y) cache pointers for Pass B from unused existing VRAM.
                // When lm_my_bf16 is enabled, pack 2 BF16 vram_mix chunks per FP32 slice (1.5x slices/chunk
                // instead of 2x) while keeping vram_y in exact FP32 for accum_y=true.
                // If enough free FP32 slices exist for all chunks, prefer FP32 vram_mix so each chunk
                // is expanded bf16->f32 ONCE before the wave loop instead of once per cold wave.
                std::vector<void*> vram_mix;
                std::vector<float*> vram_y;
                const bool vram_mix_is_bf16 =
                    lm_my_bf16 && (passb_free_slices.size() + 2u < size_t(2u * C));
                {
                    std::vector<float*> avail = passb_free_slices;
                    uint32_t max_c = 0u;
                    if (vram_mix_is_bf16) {
                        // Need pf.d_mix as FP32 unpack target; pf.d_y is free if all C chunks fit in VRAM.
                        const size_t n_base = avail.size();
                        const size_t need_all = size_t(C) + (size_t(C) + 1u) / 2u;
                        if (n_base + 1u >= need_all) {
                            avail.push_back(pf.d_y);
                        }
                        // Largest c such that c + ceil(c/2) <= avail.size()
                        while ((max_c + 1u) + ((max_c + 2u) / 2u) <= avail.size() && max_c < C) {
                            ++max_c;
                        }
                        vram_y.resize(max_c);
                        vram_mix.resize(max_c);
                        for (uint32_t c = 0; c < max_c; ++c) {
                            vram_y[c] = avail[c];
                        }
                        for (uint32_t c = 0; c < max_c; ++c) {
                            auto* base_u16 = reinterpret_cast<uint16_t*>(avail[max_c + (c / 2u)]);
                            vram_mix[c] = base_u16 + (c & 1u) * wh_floats;
                        }
                    } else {
                        if (avail.size() + 2u >= size_t(2u * C)) {
                            avail.push_back(pf.d_mix);
                            avail.push_back(pf.d_y);
                        }
                        max_c = std::min<uint32_t>(C, uint32_t(avail.size() / 2u));
                        vram_mix.resize(max_c);
                        vram_y.resize(max_c);
                        for (uint32_t c = 0; c < max_c; ++c) {
                            vram_mix[c] = avail[size_t(2u * c)];
                            vram_y[c] = avail[size_t(2u * c + 1u)];
                        }
                    }
                    lm_last_C = C;
                    lm_last_Cvram = max_c;
                }
                const uint32_t C_vram = uint32_t(vram_mix.size());

                // 2. Layer-major decoder loop
                bool pending_ffn_post = false;
                std::vector<uint8_t> seen(E, 0u);
                std::vector<uint8_t> chunk_seen(size_t(C) * E, 0u);
                std::vector<uint32_t> active_cold;
                active_cold.reserve(E);

                // Precompute PLE row IDs for the macro-window once (or consume the
                // background-prefetched PLE buffer from the previous macro-batch).
                std::vector<int64_t> ple_rows_macro;
                std::thread ple_bg;
                std::exception_ptr ple_bg_err;
                struct PleJoinGuard {
                    std::thread& t;
                    ~PleJoinGuard() { if (t.joinable()) t.join(); }
                } ple_guard{ple_bg};
                auto start_ple_chunk = [&](uint32_t c_idx) {
                    const size_t c_off_p = size_t(c_idx) * pf.cap_W;
                    const uint32_t W_p = uint32_t(std::min<size_t>(pf.cap_W, N - c_off_p));
                    const uint32_t pbuf_p = c_idx & 1u;
                    const int64_t* rows_p =
                        ple_rows_macro.data() + c_off_p * size_t(spec.ple.n_heads);
                    ple_bg_err = nullptr;
                    ple_bg = std::thread([this, &ple_bg_err, c_idx, pbuf_p, rows_p, W_p]() {
                        try {
                            if (c_idx >= 2u) {
                                dev->sync_event(pf.ev_ple_consumed[pbuf_p]);
                            }
                            pf.ngram_gather->gather(rows_p, W_p, pbuf_p);
                        } catch (...) {
                            ple_bg_err = std::current_exception();
                        }
                    });
                };
                bool use_prefetched_ple = false;
                uint32_t cur_ple_bank = 0u;
                if (spec.ple.present && C > 0u) {
                    if (ple_mp.active && ple_mp.target_off == macro_off && ple_mp.target_N == N) {
                        const auto t_pw0 = pf_prof_on ? PfClock::now() : PfClock::time_point{};
                        ple_mp.wait_and_rethrow();
                        if (pf_prof_on) lm_ple_wait_ms += pf_ms(t_pw0, PfClock::now());
                        ple_hashers[slot]->restore(ple_mp.end_hist);
                        use_prefetched_ple = true;
                        cur_ple_bank = ple_mp.target_bank;
                        ple_mp.active = false;
                        // With 2 banks, pf.ngram_gather is completely idle during this
                        // macro-batch — start gathering macro-batch m+1 right away!
                        if (ple_prefetch_banks >= 2u && (macro_off + N < T)) {
                            launch_ple_macro_prefetch(macro_off + N, 1u - cur_ple_bank,
                                                      /*wait_ev0=*/false);
                        }
                    } else {
                        if (ple_mp.active) {
                            ple_mp.wait_and_rethrow();
                            ple_mp.active = false;
                        }
                        const uint32_t n_heads = spec.ple.n_heads;
                        ple_rows_macro.resize(N * size_t(n_heads));
                        for (size_t m = 0; m < N; ++m) {
                            ple_hashers[slot]->push_and_rows(
                                int64_t(tokens[macro_off + m]),
                                ple_rows_macro.data() + m * size_t(n_heads));
                        }
                        start_ple_chunk(0u);
                    }
                }

                const bool can_fast_prepack_macro =
                    (uint64_t(N) * uint64_t(k) >= 12ull * uint64_t(E));
                // Find the next cold non-PLE layer reachable without crossing a PLE layer
                // (whose Pass B may use synchronous stage_wave on hybrid.cpu_moe).
                auto find_next_prepack_layer = [&](uint32_t from_il) -> uint32_t {
                    for (uint32_t j = from_il; j < spec.n_layers; ++j) {
                        if (weights.layers[j].has_ple) return spec.n_layers;
                        if (!hybrid.expert_cache.layer_all_resident(j)) return j;
                    }
                    return spec.n_layers;
                };
                auto launch_full_prepack = [&](uint32_t target_il, int avoid_bank = -1) -> bool {
                    if (pf.lm_wave_banks == 0u || prepack_worker.active) return false;
                    const uint32_t bank = wave_bank_seq % pf.lm_wave_banks;
                    if (avoid_bank >= 0 && bank == uint32_t(avoid_bank)) return false;
                    const uint8_t* rmask = hybrid.expert_cache.resident_mask(target_il);
                    std::vector<uint32_t> job_cold;
                    job_cold.reserve(E);
                    for (uint32_t e = 0; e < E; ++e) {
                        if (rmask[e] == 0u) job_cold.push_back(e);
                    }
                    if (job_cold.empty()) return false;
                    std::vector<ColdWave> job_waves =
                        build_cold_waves(target_il, job_cold, stage_cap_bytes);
                    const uint32_t nw = uint32_t(job_waves.size());
                    const uint64_t layer_wave_bytes =
                        job_waves.empty()
                            ? 0ull
                            : (job_waves.back().stage_off +
                               ((job_waves.back().total_bytes + 255ull) & ~255ull));
                    if (nw == 0u || pf.lm_wave_cap < nw ||
                        pf.lm_wave_bytes_cap < layer_wave_bytes) {
                        return false;
                    }
                    ++wave_bank_seq;
                    const bool wait_prev_h2d = layer_h2d_pending[bank];
                    layer_h2d_pending[bank] = false;
                    prepack_worker.submit(target_il, bank, wait_prev_h2d, std::move(job_cold),
                                          std::move(job_waves));
                    return true;
                };

                for (uint32_t il = 0; il < spec.n_layers; ++il) {
                    const detail::LayerWeights& lw = weights.layers[il];
                    const bool all_res = hybrid.expert_cache.layer_all_resident(il);
                    sync->on_layer_begin(il, stream);
                    const auto t_pa0 = pf_prof_on ? PfClock::now() : PfClock::time_point{};

                    // When N * k >= 12 * E (>99.999% of cold experts active per layer), pre-pack
                    // cold waves on a background worker thread while GPU executes Pass A/B,
                    // eliminating the Pass A -> Pass B GPU-CPU barrier and hiding cold packing.
                    const bool fast_prepack = !all_res && !lw.has_ple && can_fast_prepack_macro;
                    std::vector<ColdWave> waves;

                    auto stage_wave = [&](uint32_t w, bool wait_consumed) {
                        const uint32_t buf = w & 1u;
                        const auto t_ws0 = pf_prof_on ? PfClock::now() : PfClock::time_point{};
                        if (wait_consumed) {
                            dev->sync_event(pf.ev_stage_consumed[buf]);
                        }
                        const auto t_ws1 = pf_prof_on ? PfClock::now() : PfClock::time_point{};
                        if (pf_prof_on) lm_pb_sync_ms += pf_ms(t_ws0, t_ws1);
                        const ColdWave& wv = waves[w];
                        auto* h_stage = static_cast<uint8_t*>(pf.stage_host[buf].host);
                        auto* d_stage = static_cast<uint8_t*>(pf.stage_dev[buf].dev);
                        void* h_tbl = pf.stage_slots_host[buf].host;
                        pack_cold_wave(il, wv, active_cold, h_stage, d_stage, h_tbl,
                                       slots_tbl_bytes);
                        const auto t_wp1 = pf_prof_on ? PfClock::now() : PfClock::time_point{};
                        if (pf_prof_on) lm_pb_pack_ms += pf_ms(t_ws1, t_wp1);
                        dev->memcpy_h2d(d_stage, h_stage, wv.total_bytes, hybrid.copy_stream);
                        dev->memcpy_h2d(pf.stage_slots_dev[buf].dev, h_tbl, slots_tbl_bytes,
                                        hybrid.copy_stream);
                        dev->record_event(pf.ev_stage_ready[buf], hybrid.copy_stream);
                    };

                    std::thread pack_bg_fallback;
                    std::exception_ptr pack_fallback_err;
                    struct PackJoinGuard {
                        std::thread& t;
                        ~PackJoinGuard() { if (t.joinable()) t.join(); }
                    } pack_guard{pack_bg_fallback};
                    bool full_wave_prepacked = false;
                    uint32_t wave_bank = 0u;
                    uint32_t prepack_waves = 0u;
                    if (all_res) {
                        // Look ahead across resident non-PLE layers so the first cold layer is
                        // already packed in background before it starts Pass A.
                        if (!lw.has_ple && can_fast_prepack_macro && pf.lm_wave_banks >= 1u &&
                            !prepack_worker.active) {
                            const uint32_t next_il = find_next_prepack_layer(il + 1u);
                            if (next_il < spec.n_layers) {
                                launch_full_prepack(next_il);
                            }
                        }
                    } else {
                        // Safety: never overlap a mismatched prepack job with synchronous stage_wave
                        if (prepack_worker.active && prepack_worker.job_layer != il) {
                            prepack_worker.wait_and_rethrow();
                            prepack_worker.active = false;
                        }
                        if (fast_prepack) {
                            if (prepack_worker.active && prepack_worker.job_layer == il) {
                                // Already launched during layer il-1 Pass B (or a prior all_res layer)
                                full_wave_prepacked = true;
                            } else if (launch_full_prepack(il)) {
                                // First cold layer (or 1-bank mode): pack during Pass A
                                full_wave_prepacked = true;
                            } else {
                                // 0-bank fallback: pack Wave 0 & Wave 1 into stage_host[0..1] during Pass A
                                const uint8_t* rmask = hybrid.expert_cache.resident_mask(il);
                                active_cold.clear();
                                for (uint32_t e = 0; e < E; ++e) {
                                    if (rmask[e] == 0u) active_cold.push_back(e);
                                }
                                if (!active_cold.empty()) {
                                    waves = build_cold_waves(il, active_cold, stage_cap_bytes);
                                    const uint32_t nw = uint32_t(waves.size());
                                    ensure_pf_stage_host();
                                    prepack_waves = std::min<uint32_t>(2u, nw);
                                    const bool w0_wait = stage_buf_used[0];
                                    const bool w1_wait = stage_buf_used[1];
                                    pack_bg_fallback = std::thread(
                                        [&, prepack_waves, w0_wait, w1_wait]() {
                                            try {
                                                stage_wave(0u, w0_wait);
                                                if (prepack_waves >= 2u) {
                                                    stage_wave(1u, w1_wait);
                                                }
                                            } catch (...) {
                                                pack_fallback_err = std::current_exception();
                                            }
                                        });
                                }
                            }
                        }
                    }

                    // Pass A: Attn/GDN + PLE + Router + Resident/Shared MoE sequentially over c=0..C-1
                    // Double-buffer d_S across pf.d_S and pf.d_S_alt on pf.lm_copy_stream for both
                    // FP32 and BF16 lm_S so H2D(c+1) and D2H(c) overlap 100% with GPU compute.
                    const bool async_s =
                        (pf.d_S_alt != nullptr && pf.lm_copy_stream != nullptr && C >= 2u &&
                         (!lm_s_bf16 || (pf.d_S_bf16 != nullptr && pf.d_S_bf16_W > 0u)));
                    auto lm_s_h2d_async = [&](float* d_dst, const uint8_t* h_src, uint32_t W_n) {
                        if (!lm_s_bf16) {
                            dev->memcpy_h2d(d_dst, h_src, uint64_t(W_n) * hcd * sizeof(float),
                                            pf.lm_copy_stream);
                        } else {
                            uint32_t done = 0u;
                            while (done < W_n) {
                                const uint32_t step_w = std::min<uint32_t>(pf.d_S_bf16_W, W_n - done);
                                const uint64_t elems = uint64_t(step_w) * hcd;
                                dev->memcpy_h2d(pf.d_S_bf16,
                                                h_src + uint64_t(done) * hcd * sizeof(uint16_t),
                                                elems * sizeof(uint16_t), pf.lm_copy_stream);
                                detail::hip_bf16_to_f32(pf.lm_copy_stream,
                                                        d_dst + uint64_t(done) * hcd, pf.d_S_bf16,
                                                        elems);
                                done += step_w;
                            }
                        }
                    };
                    auto lm_s_d2h_async = [&](uint8_t* h_dst, const float* d_src, uint32_t W_n) {
                        if (!lm_s_bf16) {
                            dev->memcpy_d2h(h_dst, d_src, uint64_t(W_n) * hcd * sizeof(float),
                                            pf.lm_copy_stream);
                        } else {
                            uint32_t done = 0u;
                            while (done < W_n) {
                                const uint32_t step_w = std::min<uint32_t>(pf.d_S_bf16_W, W_n - done);
                                const uint64_t elems = uint64_t(step_w) * hcd;
                                detail::hip_f32_to_bf16(pf.lm_copy_stream, pf.d_S_bf16,
                                                        d_src + uint64_t(done) * hcd, elems);
                                dev->memcpy_d2h(h_dst + uint64_t(done) * hcd * sizeof(uint16_t),
                                                pf.d_S_bf16, elems * sizeof(uint16_t),
                                                pf.lm_copy_stream);
                                done += step_w;
                            }
                        }
                    };
                    float* const d_S_buf[2] = {pf.d_S, pf.d_S_alt};
                    if (async_s) {
                        if (passb_used_s) {
                            dev->wait_event(pf.lm_copy_stream, pf.ev_passb_done);
                            passb_used_s = false;
                        }
                        const uint32_t W_0 = uint32_t(std::min<size_t>(pf.cap_W, N));
                        lm_s_h2d_async(d_S_buf[0], S_host_b, W_0);
                        dev->record_event(pf.ev_s_h2d_ready[0], pf.lm_copy_stream);
                    }

                    for (uint32_t c = 0; c < C; ++c) {
                        const size_t c_off = size_t(c) * pf.cap_W;
                        const uint32_t W_c = uint32_t(std::min<size_t>(pf.cap_W, N - c_off));
                        const uint64_t chunk_pos = pos_before + uint64_t(macro_off + c_off);

                        uint8_t* s_h = S_host_b + c_off * size_t(hcd) * lm_s_eb;
                        float* inj_h = inj_host + c_off * hc;
                        uint8_t* mix_h = mix_host_b + c_off * size_t(H) * lm_my_eb;
                        uint8_t* y_h = y_host_b + c_off * size_t(H) * lm_my_eb;
                        int32_t* ids_h = ids_host + c_off * k;
                        float* wts_h = wts_host + c_off * k;

                        const uint32_t s_cur = async_s ? (c & 1u) : 0u;
                        float* d_S_cur = d_S_buf[s_cur];
                        if (async_s) {
                            dev->wait_event(stream, pf.ev_s_h2d_ready[s_cur]);
                            if (c + 1u < C) {
                                const uint32_t s_nxt = s_cur ^ 1u;
                                const size_t nxt_off = size_t(c + 1u) * pf.cap_W;
                                const uint32_t W_nxt =
                                    uint32_t(std::min<size_t>(pf.cap_W, N - nxt_off));
                                lm_s_h2d_async(d_S_buf[s_nxt],
                                               S_host_b + nxt_off * size_t(hcd) * lm_s_eb, W_nxt);
                                dev->record_event(pf.ev_s_h2d_ready[s_nxt], pf.lm_copy_stream);
                            }
                        } else {
                            lm_h2d(d_S_cur, s_h, size_t(W_c) * hcd, lm_s_bf16);
                        }

                        bool attn_norm_done = false;
                        if (pending_ffn_post) {
                            dev->memcpy_h2d(pf.d_inj, inj_h, uint64_t(W_c) * hc * sizeof(float),
                                            stream);
                            lm_h2d(pf.d_y, y_h, size_t(W_c) * H, lm_my_bf16);
                            if (!lw.has_ple) {
                                kern::hc_post_rmsnorm_grouped(*dev, stream, d_S_cur, pf.d_inj,
                                                              pf.d_y, lw.hc_attn_norm_f32,
                                                              pf.d_norm_s, W_c, hc, H, eps);
                                attn_norm_done = true;
                            } else {
                                kern::hc_post(*dev, stream, d_S_cur, pf.d_inj, pf.d_y, W_c, hc, H);
                            }
                        }

                        if (lw.has_ple) {
                            const uint32_t pbuf = c & 1u;
                            if (use_prefetched_ple) {
                                const auto t_pw0 =
                                    pf_prof_on ? PfClock::now() : PfClock::time_point{};
                                if (c >= 2u) {
                                    dev->sync_event(pf.ev_ple_consumed[pbuf]);
                                }
                                if (pf_prof_on) lm_ple_wait_ms += pf_ms(t_pw0, PfClock::now());
                                const size_t ple_bytes =
                                    size_t(W_c) * size_t(ple_row_floats) * sizeof(float);
                                std::memcpy(pf.h_embd[pbuf].host,
                                            ple_mp.buf[cur_ple_bank].data() +
                                                c_off * size_t(ple_row_floats),
                                            ple_bytes);
                                dev->memcpy_h2d(pf.d_ple_e, pf.h_embd[pbuf].host,
                                                uint64_t(ple_bytes), stream);
                                dev->record_event(pf.ev_ple_consumed[pbuf], stream);
                                if (c + 1u == C && il == spec.ple.layer &&
                                    ple_prefetch_banks == 1u && (macro_off + N < T)) {
                                    launch_ple_macro_prefetch(macro_off + N, 0u,
                                                              /*wait_ev0=*/false);
                                }
                            } else {
                                const auto t_pw0 =
                                    pf_prof_on ? PfClock::now() : PfClock::time_point{};
                                if (ple_bg.joinable()) ple_bg.join();
                                if (ple_bg_err) {
                                    std::exception_ptr e = ple_bg_err;
                                    ple_bg_err = nullptr;
                                    std::rethrow_exception(e);
                                }
                                if (pf_prof_on) lm_ple_wait_ms += pf_ms(t_pw0, PfClock::now());
                                pf.ngram_gather->copy_h2d(*dev, pf.d_ple_e, W_c, stream, pbuf);
                                dev->record_event(pf.ev_ple_consumed[pbuf], stream);
                                if (c + 1u < C) {
                                    start_ple_chunk(c + 1u);
                                } else if (il == spec.ple.layer && ple_prefetch_banks >= 1u &&
                                           (macro_off + N < T)) {
                                    launch_ple_macro_prefetch(macro_off + N, 0u,
                                                              /*wait_ev0=*/true);
                                }
                            }

                            if (W_c >= 16u && (H % 32u == 0u)) {
                                kern::gemm(*dev, stream, GgmlType::BF16, lw.ple_key_bf16, {},
                                           pf.d_ple_e, kern::XKind::F32, u_ple_key, W_c, hcd, H);
                                kern::gemm(*dev, stream, GgmlType::BF16, lw.ple_val_bf16, {},
                                           pf.d_ple_e, kern::XKind::F32, u_ple_val, W_c, H, H);
                            } else {
                                kern::ple_key_proj(*dev, stream, lw.ple_key_bf16, pf.d_ple_e,
                                                   u_ple_key, W_c, hc, H, H);
                                kern::ple_val_proj(*dev, stream, lw.ple_val_bf16, pf.d_ple_e,
                                                   u_ple_val, W_c, H, H);
                            }
                            kern::ple_gate(*dev, stream, d_S_cur, u_ple_key, lw.ple_norm_query_f32,
                                           lw.ple_norm_key_f32, u_ple_val, u_ple_gv, W_c, hc, H,
                                           eps);
                            kern::rmsnorm_grouped(*dev, stream, u_ple_gv, lw.ple_norm_conv_f32,
                                                  u_ple_nconv, W_c, hc, H, eps);
                            kern::ple_conv_prefill(*dev, stream, lw.ple_conv_bf16, u_ple_gv,
                                                   u_ple_nconv,
                                                   states->section_ptr(slot, sl.ple_conv_off),
                                                   u_ple_out, W_c, hc, H, spec.ple.conv_kernel,
                                                   spec.ple.ngram_size, sl.ple_conv_len);
                            detail::hip_add_f32(stream, d_S_cur, u_ple_out, uint64_t(W_c) * hcd);
                        }

                        if (!attn_norm_done) {
                            kern::rmsnorm_grouped(*dev, stream, d_S_cur, lw.hc_attn_norm_f32,
                                                  pf.d_norm_s, W_c, hc, H, eps);
                        }
                        kern::hc_down(*dev, stream, lw.hc_attn_down_bf16, pf.d_norm_s, pf.d_hc_t,
                                      W_c, hc, H, hclr);
                        kern::hc_mix_inject(*dev, stream, lw.hc_attn_up_bf16, lw.hc_attn_inj_bf16,
                                            pf.d_hc_t, pf.d_norm_s, pf.d_mix, pf.d_inj, W_c, hc, H,
                                            hclr);
                        if (lm_tap_macro && ((dflash.tap_next_mask >> il) & 1ull) &&
                            chunk_pos + W_c > lm_tap_pos0) {
                            const uint32_t skip = (lm_tap_pos0 > chunk_pos)
                                                      ? uint32_t(lm_tap_pos0 - chunk_pos)
                                                      : 0u;
                            const uint32_t take = W_c - skip;
                            const uint32_t ti = uint32_t(dflash.tap_slot_of_next_layer[il]);
                            std::vector<float> tmp_mix(size_t(take) * H);
                            dev->memcpy_d2h(tmp_mix.data(), pf.d_mix + size_t(skip) * H,
                                            uint64_t(take) * H * sizeof(float), stream);
                            sync->record_and_sync(stream);
                            const size_t dst_row0 = size_t(chunk_pos + skip - lm_tap_pos0);
                            const size_t tap_stride = size_t(dflash.n_taps) * H;
                            for (uint32_t r = 0; r < take; ++r) {
                                std::memcpy(lm_df_tap.data() + (dst_row0 + r) * tap_stride +
                                                size_t(ti) * H,
                                            tmp_mix.data() + size_t(r) * H,
                                            size_t(H) * sizeof(float));
                            }
                        }

                        if (lw.kind == LayerKind::Gdn) {
                            const uint32_t vd = uint32_t(spec.gdn_value_dim);
                            run_gdn_projs(lw, W_c, pf.d_mix, u_gdn_qkv, u_gdn_z, u_gdn_a, u_gdn_b,
                                          /*use_pf_bufs=*/true);

                            float* st = reinterpret_cast<float*>(
                                            states->section_ptr(slot, sl.gdn_state_off)) +
                                        uint64_t(lw.sub_idx) * single_gdn_state_floats;
                            float* ch = reinterpret_cast<float*>(
                                            states->section_ptr(slot, sl.gdn_conv_off)) +
                                        uint64_t(lw.sub_idx) * single_gdn_conv_floats;

                            kern::gdn_prefill(*dev, stream, u_gdn_qkv, u_gdn_z, u_gdn_a, u_gdn_b,
                                              lw.ssm_conv_f32, lw.ssm_a_f32, lw.ssm_dt_bias_f32,
                                              lw.ssm_norm_f32, st, ch, u_gdn_o, u_gdn_ws,
                                              pf.gdn_ws_bytes, W_c, gdn_dims, 1e-6f, eps);
                            run_proj(lw.ssm_out, u_gdn_o, pf.d_y, W_c, H, vd,
                                     /*use_pf_bufs=*/true);
                        } else {
                            const uint32_t out_k_dim = spec.qsa_heads * spec.qsa_head_dim_v;
                            run_qsa_projs(lw, W_c, pf.d_mix, u_qsa_qg, u_qsa_k, u_qsa_v, u_qsa_idx,
                                          /*use_pf_bufs=*/true);

                            const kern::QsaConfig qcfg =
                                kern::QsaConfig::from_spec(spec, lw.sub_idx, cfg.kv_type);
                            const kern::QsaNormWeights qnw{
                                lw.attn_q_norm_f32,
                                lw.attn_k_norm_f32,
                                lw.idx_q_norm_f32,
                                lw.idx_k_norm_f32,
                            };
                            kern::QsaPrefillRope chunk_mrope{};
                            const kern::QsaPrefillRope* chunk_mrope_ptr =
                                make_chunk_mrope(chunk_pos, chunk_mrope);
                            kern::qsa_prefill(*dev, stream, qcfg, pool_view, slot, chunk_pos, W_c,
                                              qnw, u_qsa_qg, u_qsa_k, u_qsa_v, u_qsa_idx, u_qsa_out,
                                              u_qsa_ws, pf.qsa_ws_bytes, nullptr, chunk_mrope_ptr);
                            run_proj(lw.attn_output, u_qsa_out, pf.d_y, W_c, H, out_k_dim,
                                     /*use_pf_bufs=*/true);
                        }

                        // Attention HC-post + FFN HC-pre norm (fused)
                        kern::hc_post_rmsnorm_grouped(*dev, stream, d_S_cur, pf.d_inj, pf.d_y,
                                                      lw.hc_ffn_norm_f32, pf.d_norm_s, W_c, hc, H,
                                                      eps);
                        if (async_s && !all_res) {
                            // d_S_cur is final for this layer; start D2H on lm_copy_stream
                            // immediately so it overlaps with FFN HC, Router, and Resident MoE!
                            dev->record_event(pf.ev_s_d2h_start[s_cur], stream);
                            dev->wait_event(pf.lm_copy_stream, pf.ev_s_d2h_start[s_cur]);
                            lm_s_d2h_async(s_h, d_S_cur, W_c);
                            dev->record_event(pf.ev_s_d2h_done[s_cur], pf.lm_copy_stream);
                            s_d2h_pending = true;
                            s_d2h_last_buf = s_cur;
                        }
                        kern::hc_down(*dev, stream, lw.hc_ffn_down_bf16, pf.d_norm_s, pf.d_hc_t, W_c,
                                      hc, H, hclr);
                        kern::hc_mix_inject(*dev, stream, lw.hc_ffn_up_bf16, lw.hc_ffn_inj_bf16,
                                            pf.d_hc_t, pf.d_norm_s, pf.d_mix, pf.d_inj, W_c, hc, H,
                                            hclr);
                        int32_t* d_ids_c = (!all_res && have_vram_routing)
                                               ? (d_lm_ids_all + c_off * k)
                                               : u_moe_ids;
                        float* d_wts_c = (!all_res && have_vram_routing)
                                             ? (d_lm_wts_all + c_off * k)
                                             : u_moe_weights;
                        kern::router_topk_ws(*dev, stream, lw.router_bf16, pf.d_mix, u_moe_logits,
                                             d_ids_c, d_wts_c, W_c, E, H, k);

                        if (all_res) {
                            if (lw.has_fitq_experts) {
                                run_fitq_moe_and_shexp(il, lw.moe_slots_dev, d_ids_c,
                                                       d_wts_c, pf.d_mix, pf.d_y, u_moe_ws,
                                                       W_c, /*run_shared=*/true,
                                                       /*use_pf_bufs=*/true);
                            } else {
                                kern::moe_prefill_split(
                                    *dev, stream, lw.expert_type, lw.expert_down_type,
                                    lw.shared_type, lw.shared_down_type, lw.moe_slots_dev,
                                    d_ids_c, d_wts_c, pf.d_mix, lw.shared_gate_bf16, pf.d_y,
                                    u_moe_ws, pf.moe_ws_bytes, W_c, E, k, H, F,
                                    weights.expert_metas[il].side_block_k);
                            }
                            kern::hc_post(*dev, stream, d_S_cur, pf.d_inj, pf.d_y, W_c, hc, H);
                            if (async_s) {
                                dev->record_event(pf.ev_s_d2h_start[s_cur], stream);
                                dev->wait_event(pf.lm_copy_stream, pf.ev_s_d2h_start[s_cur]);
                                lm_s_d2h_async(s_h, d_S_cur, W_c);
                                dev->record_event(pf.ev_s_d2h_done[s_cur], pf.lm_copy_stream);
                                s_d2h_pending = true;
                                s_d2h_last_buf = s_cur;
                            } else {
                                lm_d2h(s_h, d_S_cur, size_t(W_c) * hcd, lm_s_bf16);
                            }
                        } else {
                            // Pass 1: resident + shared experts
                            if (lw.has_fitq_experts) {
                                run_fitq_moe_and_shexp(il, lw.moe_slots_dev, d_ids_c,
                                                       d_wts_c, pf.d_mix, pf.d_y, u_moe_ws,
                                                       W_c, /*run_shared=*/true,
                                                       /*use_pf_bufs=*/true);
                            } else {
                                kern::moe_prefill_split_ex(
                                    *dev, stream, lw.expert_type, lw.expert_down_type,
                                    lw.shared_type, lw.shared_down_type, lw.moe_slots_dev,
                                    d_ids_c, d_wts_c, pf.d_mix, lw.shared_gate_bf16, pf.d_y,
                                    u_moe_ws, pf.moe_ws_bytes, W_c, E, k, H, F,
                                    /*run_shared=*/true, /*accum_y=*/false,
                                    weights.expert_metas[il].side_block_k);
                            }
                            // Copy ids/weights out of pf.d_union BEFORE lm_d2h reuses pf.d_union
                            // (skipped when VRAM-staged; ids D2H is still needed when !fast_prepack
                            // so CPU can build active_cold/chunk_seen).
                            if (!have_vram_routing || !fast_prepack) {
                                dev->memcpy_d2h(ids_h, d_ids_c, uint64_t(W_c) * k * sizeof(int32_t),
                                                stream);
                            }
                            if (!have_vram_routing) {
                                dev->memcpy_d2h(wts_h, d_wts_c, uint64_t(W_c) * k * sizeof(float),
                                                stream);
                            }
                            dev->memcpy_d2h(inj_h, pf.d_inj, uint64_t(W_c) * hc * sizeof(float),
                                            stream);
                            if (!async_s) {
                                lm_d2h(s_h, d_S_cur, size_t(W_c) * hcd, lm_s_bf16);
                            }
                            lm_d2h(mix_h, pf.d_mix, size_t(W_c) * H, lm_my_bf16);
                            lm_d2h(y_h, pf.d_y, size_t(W_c) * H, lm_my_bf16);
                        }
                    }

                    if (all_res) {
                        if (pf_prof_on) {
                            sync->record_and_sync(stream);
                            lm_passA_ms += pf_ms(t_pa0, PfClock::now());
                        }
                        pending_ffn_post = false;
                    } else {
                        // Pass B: Stream layer `il`'s cold experts ONCE across all C chunks
                        if (full_wave_prepacked) {
                            prepack_worker.wait_and_rethrow();
                            wave_bank = prepack_worker.job_bank;
                            waves = std::move(prepack_worker.job_waves);
                            active_cold = std::move(prepack_worker.job_cold);
                            if (pf_prof_on) {
                                lm_pb_sync_ms += prepack_worker.job_sync_ms;
                                lm_pb_pack_ms += prepack_worker.job_pack_ms;
                            }
                            prepack_worker.active = false;
                        } else if (fast_prepack) {
                            // Wave 0 (& Wave 1) were packed + H2D-submitted during Pass A;
                            // no Pass A -> Pass B GPU-CPU barrier needed!
                            if (pack_bg_fallback.joinable()) pack_bg_fallback.join();
                            if (pack_fallback_err) {
                                std::exception_ptr e = pack_fallback_err;
                                pack_fallback_err = nullptr;
                                std::rethrow_exception(e);
                            }
                        } else {
                            sync->record_and_sync(stream);
                            stage_buf_used[0] = false;
                            stage_buf_used[1] = false;
                        }
                        const auto t_pb0 = pf_prof_on ? PfClock::now() : PfClock::time_point{};
                        if (pf_prof_on) {
                            const double pa_dt = pf_ms(t_pa0, t_pb0);
                            lm_passA_ms += pa_dt;
                            if (lw.has_ple) lm_pa_l1_ms += pa_dt;
                        }
                        if (!fast_prepack) {
                            std::fill(seen.begin(), seen.end(), 0u);
                            std::fill(chunk_seen.begin(), chunk_seen.end(), 0u);
                            const uint8_t* rmask = hybrid.expert_cache.resident_mask(il);
                            for (uint32_t c = 0; c < C; ++c) {
                                const size_t c_off = size_t(c) * pf.cap_W;
                                const uint32_t W_c =
                                    uint32_t(std::min<size_t>(pf.cap_W, N - c_off));
                                const int32_t* ids_h = ids_host + c_off * k;
                                uint8_t* cseen = chunk_seen.data() + size_t(c) * E;
                                const uint32_t nslot = W_c * k;
                                for (uint32_t i = 0; i < nslot; ++i) {
                                    const int32_t e = ids_h[i];
                                    if (e >= 0 && uint32_t(e) < E && rmask[uint32_t(e)] == 0u) {
                                        seen[uint32_t(e)] = 1u;
                                        cseen[uint32_t(e)] = 1u;
                                    }
                                }
                            }
                            active_cold.clear();
                            for (uint32_t e = 0; e < E; ++e) {
                                if (seen[e]) active_cold.push_back(e);
                            }
                            waves = build_cold_waves(il, active_cold, stage_cap_bytes);
                        }

                        if (!active_cold.empty()) {
                            const uint32_t n_waves = uint32_t(waves.size());
                            if (!fast_prepack) {
                                ensure_pf_stage_host();
                                stage_wave(0u, false);
                            }
                            auto submit_prepacked_h2d = [&](uint32_t w) {
                                const uint32_t buf = w & 1u;
                                const ColdWave& wv = waves[w];
                                const uint8_t* h_stage =
                                    static_cast<const uint8_t*>(pf.lm_wave_stage[wave_bank].ptr) +
                                    wv.stage_off;
                                const uint8_t* h_tbl =
                                    static_cast<const uint8_t*>(pf.lm_wave_slots[wave_bank].ptr) +
                                    uint64_t(w) * slots_tbl_bytes;
                                if (stage_buf_used[buf]) {
                                    dev->wait_event(hybrid.copy_stream, pf.ev_stage_consumed[buf]);
                                }
                                dev->memcpy_h2d(pf.stage_dev[buf].dev, h_stage, wv.total_bytes,
                                                hybrid.copy_stream);
                                dev->memcpy_h2d(pf.stage_slots_dev[buf].dev, h_tbl,
                                                slots_tbl_bytes, hybrid.copy_stream);
                                dev->record_event(pf.ev_stage_ready[buf], hybrid.copy_stream);
                            };
                            if (full_wave_prepacked) {
                                submit_prepacked_h2d(0u);
                                if (n_waves >= 2u) submit_prepacked_h2d(1u);
                                // Overlap CPU packing of the next cold layer into the alternate
                                // bank while GPU Pass B executes this layer's waves from wave_bank.
                                if (pf.lm_wave_banks >= 2u && !prepack_worker.active) {
                                    const uint32_t next_il = find_next_prepack_layer(il + 1u);
                                    if (next_il < spec.n_layers) {
                                        launch_full_prepack(next_il, int(wave_bank));
                                    }
                                }
                            }
                            // Ensure async d_S D2H finished before Pass B reuses pf.d_S / pf.d_S_alt
                            if (s_d2h_pending && C_vram > 0u) {
                                dev->wait_event(stream, pf.ev_s_d2h_done[s_d2h_last_buf]);
                                s_d2h_pending = false;
                            }
                            // Upload (mix, y) ONCE per layer for the C_vram chunks cached in
                            // existing unused VRAM, overlapping with wave 0 staging.
                            for (uint32_t c = 0; c < C_vram; ++c) {
                                const size_t c_off = size_t(c) * pf.cap_W;
                                const uint32_t W_c =
                                    uint32_t(std::min<size_t>(pf.cap_W, N - c_off));
                                if (vram_mix_is_bf16) {
                                    dev->memcpy_h2d(vram_mix[c],
                                                    mix_host_b + c_off * size_t(H) * lm_my_eb,
                                                    uint64_t(W_c) * H * sizeof(uint16_t), stream);
                                } else {
                                    lm_h2d(static_cast<float*>(vram_mix[c]),
                                           mix_host_b + c_off * size_t(H) * lm_my_eb,
                                           size_t(W_c) * H, lm_my_bf16);
                                }
                                lm_h2d(vram_y[c], y_host_b + c_off * size_t(H) * lm_my_eb,
                                       size_t(W_c) * H, lm_my_bf16);
                            }

                            for (uint32_t w = 0; w < n_waves; ++w) {
                                const uint32_t buf = w & 1u;
                                const uint32_t i0 = waves[w].i0;
                                const uint32_t i1 = waves[w].i1;
                                dev->wait_event(stream, pf.ev_stage_ready[buf]);

                                // Empty wave (no active routed experts): no GPU kernel launch.
                                for (uint32_t c = 0; c < C && i1 > i0; ++c) {
                                    if (!fast_prepack) {
                                        const uint8_t* cseen = chunk_seen.data() + size_t(c) * E;
                                        bool used = false;
                                        for (uint32_t i = i0; i < i1; ++i) {
                                            if (cseen[active_cold[i]]) {
                                                used = true;
                                                break;
                                            }
                                        }
                                        if (!used) continue;
                                    }

                                    const size_t c_off = size_t(c) * pf.cap_W;
                                    const uint32_t W_c =
                                        uint32_t(std::min<size_t>(pf.cap_W, N - c_off));
                                    const bool in_vram = (c < C_vram);
                                    float* d_mix_c = pf.d_mix;
                                    float* d_y_c = in_vram ? vram_y[c] : pf.d_y;
                                    if (in_vram) {
                                        if (vram_mix_is_bf16) {
                                            detail::hip_bf16_to_f32(
                                                stream, pf.d_mix,
                                                static_cast<const uint16_t*>(vram_mix[c]),
                                                uint64_t(W_c) * H);
                                        } else {
                                            d_mix_c = static_cast<float*>(vram_mix[c]);
                                        }
                                    } else {
                                        lm_h2d(d_mix_c, mix_host_b + c_off * size_t(H) * lm_my_eb,
                                               size_t(W_c) * H, lm_my_bf16);
                                        lm_h2d(d_y_c, y_host_b + c_off * size_t(H) * lm_my_eb,
                                               size_t(W_c) * H, lm_my_bf16);
                                    }
                                    int32_t* d_ids_b = have_vram_routing
                                                           ? (d_lm_ids_all + c_off * k)
                                                           : u_moe_ids;
                                    float* d_wts_b = have_vram_routing
                                                         ? (d_lm_wts_all + c_off * k)
                                                         : u_moe_weights;
                                    if (!have_vram_routing) {
                                        dev->memcpy_h2d(u_moe_ids, ids_host + c_off * k,
                                                        uint64_t(W_c) * k * sizeof(int32_t),
                                                        stream);
                                        dev->memcpy_h2d(u_moe_weights, wts_host + c_off * k,
                                                        uint64_t(W_c) * k * sizeof(float), stream);
                                    }
                                    if (lw.has_fitq_experts) {
                                        run_fitq_moe_and_shexp(il, pf.stage_slots_dev[buf].dev,
                                                               d_ids_b, d_wts_b, d_mix_c,
                                                               pf.d_y_cold_wave, u_moe_ws, W_c,
                                                               /*run_shared=*/false,
                                                               /*use_pf_bufs=*/true);
                                        detail::hip_add_f32(stream, d_y_c, pf.d_y_cold_wave,
                                                            uint64_t(W_c) * H);
                                    } else {
                                        kern::moe_prefill_split_ex(
                                            *dev, stream, lw.expert_type, lw.expert_down_type,
                                            lw.shared_type, lw.shared_down_type,
                                            pf.stage_slots_dev[buf].dev, d_ids_b, d_wts_b,
                                            d_mix_c, lw.shared_gate_bf16, d_y_c, u_moe_ws,
                                            pf.moe_ws_bytes, W_c, E, k, H, F, /*run_shared=*/false,
                                            /*accum_y=*/true,
                                            weights.expert_metas[il].side_block_k);
                                    }
                                    if (!in_vram) {
                                        lm_d2h(y_host_b + c_off * size_t(H) * lm_my_eb, d_y_c,
                                               size_t(W_c) * H, lm_my_bf16);
                                    }
                                }
                                dev->record_event(pf.ev_stage_consumed[buf], stream);
                                stage_buf_used[buf] = true;
                                if (full_wave_prepacked) {
                                    // Pure GPU-side async H2D for wave (w + 2) into the buffer
                                    // just consumed by wave w (zero CPU sync, zero CPU memcpy!).
                                    if (w + 2u < n_waves) {
                                        submit_prepacked_h2d(w + 2u);
                                    }
                                } else if (fast_prepack) {
                                    // Waves 0 and 1 were pre-staged by pack_bg; starting at w >= 1,
                                    // stage wave (w + 1) into the buffer just consumed by wave (w - 1).
                                    if (w >= 1u && w + 1u < n_waves) {
                                        stage_wave(w + 1u, true);
                                    }
                                } else {
                                    if (w + 1u < n_waves) {
                                        stage_wave(w + 1u, (w + 1u) >= 2u);
                                    }
                                }
                            }
                            if (full_wave_prepacked) {
                                dev->record_event(pf.ev_layer_h2d_done[wave_bank],
                                                  hybrid.copy_stream);
                                layer_h2d_pending[wave_bank] = true;
                            }
                            // Copy final accumulated y back ONCE per layer for VRAM-cached chunks
                            for (uint32_t c = 0; c < C_vram; ++c) {
                                const size_t c_off = size_t(c) * pf.cap_W;
                                const uint32_t W_c =
                                    uint32_t(std::min<size_t>(pf.cap_W, N - c_off));
                                lm_d2h(y_host_b + c_off * size_t(H) * lm_my_eb, vram_y[c],
                                       size_t(W_c) * H, lm_my_bf16);
                            }
                            if (C_vram > 0u && pf.ev_passb_done != nullptr) {
                                dev->record_event(pf.ev_passb_done, stream);
                                passb_used_s = true;
                            }
                        }
                        if (pf_prof_on && !fast_prepack) {
                            sync->record_and_sync(stream);
                            stage_buf_used[0] = false;
                            stage_buf_used[1] = false;
                        }
                        if (pf_prof_on) {
                            lm_passB_ms += pf_ms(t_pb0, PfClock::now());
                        }
                        pending_ffn_post = true;
                    }
                    sync->on_layer_end(il, stream);
                }
                if (prepack_worker.active) {
                    prepack_worker.wait_and_rethrow();
                    prepack_worker.active = false;
                }

                // 3. Final HC_ffn_post + Head/Sampler + MTP KV seeding
                if (s_d2h_pending) {
                    dev->wait_event(stream, pf.ev_s_d2h_done[s_d2h_last_buf]);
                    s_d2h_pending = false;
                }
                const auto t_hd0 = pf_prof_on ? PfClock::now() : PfClock::time_point{};
                if (mtp.enabled) {
                    const detail::MtpWeights& mw = weights.mtp;
                    const detail::LayerWeights& ml = mw.layer;
                    float* slot_last_h = mtp.d_last_hidden + size_t(slot) * hcd;
                    for (uint32_t c = 0; c < C; ++c) {
                        const size_t c_off = size_t(c) * pf.cap_W;
                        const uint32_t W_c = uint32_t(std::min<size_t>(pf.cap_W, N - c_off));
                        const uint64_t chunk_pos = pos_before + uint64_t(macro_off + c_off);

                        lm_h2d(pf.d_S, S_host_b + c_off * size_t(hcd) * lm_s_eb,
                               size_t(W_c) * hcd, lm_s_bf16);
                        if (pending_ffn_post) {
                            dev->memcpy_h2d(pf.d_inj, inj_host + c_off * hc,
                                            uint64_t(W_c) * hc * sizeof(float), stream);
                            lm_h2d(pf.d_y, y_host_b + c_off * size_t(H) * lm_my_eb,
                                   size_t(W_c) * H, lm_my_bf16);
                            kern::hc_post(*dev, stream, pf.d_S, pf.d_inj, pf.d_y, W_c, hc, H);
                        }
                        if (is_last_macro && (c + 1u == C)) {
                            const float* s_last = pf.d_S + size_t(W_c - 1u) * hcd;
                            kern::rmsnorm_grouped(*dev, stream, s_last, weights.out_hc_norm_f32,
                                                  d_norm_s, 1u, hc, H, eps);
                            kern::hc_down(*dev, stream, weights.out_hc_down_bf16, d_norm_s, d_hc_t,
                                          1u, hc, H, hclr);
                            kern::hc_mix_inject(*dev, stream, weights.out_hc_up_bf16,
                                                weights.out_hc_dummy_inj_bf16, d_hc_t, d_norm_s,
                                                d_mix, d_inj, 1u, hc, H, hclr);
                            run_proj(weights.lm_head, d_mix, d_logits, 1u, V, H,
                                     /*use_pf_bufs=*/false);
                            sample_last_token(d_logits);
                            if (return_logits) {
                                dev->memcpy_d2h(out.logits.data(), d_logits,
                                                uint64_t(V) * sizeof(float), stream);
                            }
                        }

                        // Re-gather single-stream embeddings for MTP into double-buffered h_mtp_emb
                        const uint32_t mbuf = c & 1u;
                        if (c >= 2u) {
                            dev->sync_event(pf.ev_stage_consumed[mbuf]);
                        }
                        auto* mtp_emb_dst = static_cast<float*>(pf.h_mtp_emb[mbuf].host);
                        for (uint32_t m = 0; m < W_c; ++m) {
                            dequant_loaded_embd_row(weights, H, tokens[macro_off + c_off + m],
                                                    mtp_emb_dst + size_t(m) * H);
                        }
                        dev->memcpy_h2d(pf.d_mtp_emb, mtp_emb_dst,
                                        uint64_t(W_c) * H * sizeof(float), stream);
                        dev->record_event(pf.ev_stage_consumed[mbuf], stream);

                        dev->memcpy_d2d(pf.d_norm_s, slot_last_h, uint64_t(hcd) * sizeof(float),
                                        stream);
                        if (W_c > 1u) {
                            dev->memcpy_d2d(pf.d_norm_s + hcd, pf.d_S,
                                            uint64_t(W_c - 1u) * hcd * sizeof(float), stream);
                        }
                        dev->memcpy_d2d(slot_last_h, pf.d_S + size_t(W_c - 1u) * hcd,
                                        uint64_t(hcd) * sizeof(float), stream);

                        kern::rmsnorm_plain(*dev, stream, pf.d_mtp_emb, mw.enorm_f32, pf.d_mix, W_c,
                                            H, eps);
                        kern::rmsnorm_plain(*dev, stream, pf.d_norm_s, mw.hnorm_f32, pf.d_norm_s,
                                            W_c, hcd, eps);
                        auto* u_eh_in = reinterpret_cast<float*>(pf.d_union);
                        constexpr uint32_t kEhSub = 64u;
                        for (uint32_t s0 = 0; s0 < W_c; s0 += kEhSub) {
                            const uint32_t sub = std::min<uint32_t>(kEhSub, W_c - s0);
                            detail::hip_mtp_concat_eh(stream, pf.d_mix + size_t(s0) * H,
                                                      pf.d_norm_s + size_t(s0) * hcd, u_eh_in, sub,
                                                      hc, H);
                            kern::gemm(*dev, stream, mw.eh_proj.type, mw.eh_proj.ptr,
                                       mw.eh_proj.side, u_eh_in, kern::XKind::F32,
                                       pf.d_S + size_t(s0) * hcd, sub * hc, H, 2u * H);
                        }

                        kern::rmsnorm_grouped(*dev, stream, pf.d_S, ml.hc_attn_norm_f32,
                                              pf.d_norm_s, W_c, hc, H, eps);
                        kern::hc_down(*dev, stream, ml.hc_attn_down_bf16, pf.d_norm_s, pf.d_hc_t,
                                      W_c, hc, H, hclr);
                        kern::hc_mix_inject(*dev, stream, ml.hc_attn_up_bf16, ml.hc_attn_inj_bf16,
                                            pf.d_hc_t, pf.d_norm_s, pf.d_mix, pf.d_inj, W_c, hc, H,
                                            hclr);

                        run_qsa_projs(ml, W_c, pf.d_mix, u_qsa_qg, u_qsa_k, u_qsa_v, u_qsa_idx,
                                      /*use_pf_bufs=*/true);

                        const kern::QsaConfig mtp_qcfg =
                            kern::QsaConfig::from_spec(mtp.mtp_spec, 0u, cfg.kv_type);
                        const kern::QsaNormWeights mtp_qnw{
                            ml.attn_q_norm_f32,
                            ml.attn_k_norm_f32,
                            ml.idx_q_norm_f32,
                            ml.idx_k_norm_f32,
                        };
                        kern::QsaPrefillRope chunk_mrope{};
                        const kern::QsaPrefillRope* chunk_mrope_ptr =
                            make_chunk_mrope(chunk_pos, chunk_mrope);
                        kern::qsa_prefill(*dev, stream, mtp_qcfg, mtp.pool_view, slot, chunk_pos,
                                          W_c, mtp_qnw, u_qsa_qg, u_qsa_k, u_qsa_v, u_qsa_idx,
                                          u_qsa_out, u_qsa_ws, pf.qsa_ws_bytes, nullptr,
                                          chunk_mrope_ptr);
                    }
                } else if (is_last_macro) {
                    const size_t idx_last = N - 1u;
                    lm_h2d(pf.d_S, S_host_b + idx_last * size_t(hcd) * lm_s_eb, size_t(hcd), lm_s_bf16);
                    if (pending_ffn_post) {
                        dev->memcpy_h2d(pf.d_inj, inj_host + idx_last * hc,
                                        uint64_t(hc) * sizeof(float), stream);
                        lm_h2d(pf.d_y, y_host_b + idx_last * size_t(H) * lm_my_eb, size_t(H), lm_my_bf16);
                        kern::hc_post(*dev, stream, pf.d_S, pf.d_inj, pf.d_y, 1u, hc, H);
                    }
                    kern::rmsnorm_grouped(*dev, stream, pf.d_S, weights.out_hc_norm_f32, d_norm_s,
                                          1u, hc, H, eps);
                    kern::hc_down(*dev, stream, weights.out_hc_down_bf16, d_norm_s, d_hc_t, 1u, hc,
                                  H, hclr);
                    kern::hc_mix_inject(*dev, stream, weights.out_hc_up_bf16,
                                        weights.out_hc_dummy_inj_bf16, d_hc_t, d_norm_s, d_mix,
                                        d_inj, 1u, hc, H, hclr);
                    run_proj(weights.lm_head, d_mix, d_logits, 1u, V, H, /*use_pf_bufs=*/false);
                    sample_last_token(d_logits);
                    if (return_logits) {
                        dev->memcpy_d2h(out.logits.data(), d_logits, uint64_t(V) * sizeof(float),
                                        stream);
                    }
                }
                if (lm_tap_rows > 0u) {
                    if (dflash.tap_final_slot >= 0) {
                        const uint32_t ti = uint32_t(dflash.tap_final_slot);
                        const size_t tap_stride = size_t(dflash.n_taps) * H;
                        for (uint32_t c = 0; c < C; ++c) {
                            const size_t c_off = size_t(c) * pf.cap_W;
                            const uint32_t W_c = uint32_t(std::min<size_t>(pf.cap_W, N - c_off));
                            const uint64_t chunk_pos = pos_before + uint64_t(macro_off + c_off);
                            if (chunk_pos + W_c <= lm_tap_pos0) continue;
                            const uint32_t skip = (lm_tap_pos0 > chunk_pos)
                                                      ? uint32_t(lm_tap_pos0 - chunk_pos)
                                                      : 0u;
                            const uint32_t take = W_c - skip;
                            lm_h2d(pf.d_S, S_host_b + (c_off + skip) * size_t(hcd) * lm_s_eb,
                                   size_t(take) * hcd, lm_s_bf16);
                            if (pending_ffn_post) {
                                dev->memcpy_h2d(pf.d_inj, inj_host + (c_off + skip) * hc,
                                                uint64_t(take) * hc * sizeof(float), stream);
                                lm_h2d(pf.d_y, y_host_b + (c_off + skip) * size_t(H) * lm_my_eb,
                                       size_t(take) * H, lm_my_bf16);
                                kern::hc_post(*dev, stream, pf.d_S, pf.d_inj, pf.d_y, take, hc, H);
                            }
                            kern::rmsnorm_grouped(*dev, stream, pf.d_S, weights.out_hc_norm_f32,
                                                  pf.d_norm_s, take, hc, H, eps);
                            kern::hc_down(*dev, stream, weights.out_hc_down_bf16, pf.d_norm_s,
                                          pf.d_hc_t, take, hc, H, hclr);
                            kern::hc_mix_inject(*dev, stream, weights.out_hc_up_bf16,
                                                weights.out_hc_dummy_inj_bf16, pf.d_hc_t,
                                                pf.d_norm_s, pf.d_mix, pf.d_inj, take, hc, H, hclr);
                            std::vector<float> tmp_mix(size_t(take) * H);
                            dev->memcpy_d2h(tmp_mix.data(), pf.d_mix,
                                            uint64_t(take) * H * sizeof(float), stream);
                            sync->record_and_sync(stream);
                            const size_t dst_row0 = size_t(chunk_pos + skip - lm_tap_pos0);
                            for (uint32_t r = 0; r < take; ++r) {
                                std::memcpy(lm_df_tap.data() + (dst_row0 + r) * tap_stride +
                                                size_t(ti) * H,
                                            tmp_mix.data() + size_t(r) * H,
                                            size_t(H) * sizeof(float));
                            }
                        }
                    }
                    const size_t tap_stride = size_t(dflash.n_taps) * H;
                    for (size_t r0 = 0; r0 < lm_tap_rows; r0 += pf.cap_W) {
                        const uint32_t sub = uint32_t(std::min<size_t>(pf.cap_W, lm_tap_rows - r0));
                        dev->memcpy_h2d(pf.d_df_tap, lm_df_tap.data() + r0 * tap_stride,
                                        uint64_t(sub) * tap_stride * sizeof(float), stream);
                        dflash2_materialize_ctx_kv(slot, pf.d_df_tap, sub, lm_tap_pos0 + r0,
                                                   new_rope_delta, /*use_pf_bufs=*/true);
                    }
                }
                sync->record_and_sync(stream);
                if (pf_prof_on) lm_head_ms += pf_ms(t_hd0, PfClock::now());
            }
            if (pf_prof_on) {
                const double tot_ms = pf_ms(t_lm_start, PfClock::now());
                const double alloc_ms = pf_ms(t_lm_start, t_lm_alloc);
                std::fprintf(stderr,
                             "[ember-profile] layer-major T=%zu macro=%zu W=%u vram_chunks=%u/%u "
                             "wall=%.3f s (%.1f tok/s) | alloc=%.1f ms embd=%.1f ms "
                             "passA=%.1f ms (l1=%.1f ple_wait=%.1f) passB=%.1f ms (pack=%.1f sync=%.1f) "
                             "head_mtp=%.1f ms\n",
                             T, T_macro, pf.cap_W, lm_last_Cvram, lm_last_C, tot_ms / 1000.0,
                             double(T) / (tot_ms / 1000.0), alloc_ms, lm_embd_ms, lm_passA_ms,
                             lm_pa_l1_ms, lm_ple_wait_ms, lm_passB_ms, lm_pb_pack_ms,
                             lm_pb_sync_ms, lm_head_ms);
            }
        } else {
        // Prepare chunk 0 into host buffer 0 before entering the overlapped chunk loop.
        {
            const uint32_t W0 = uint32_t(std::min<size_t>(pf.cap_W, T));
            const auto t_p0 = pf_prof_on ? PfClock::now() : PfClock::time_point{};
            prep_chunk_host(0u, 0u, W0, pf_embd_ms, pf_ple_host_ms);
            if (pf_prof_on) {
                pf_wall_total_ms += pf_ms(t_p0, PfClock::now());
            }
        }

        uint32_t cur_buf = 0u;
        for (size_t off = 0; off < T; off += pf.cap_W) {
            const uint32_t W = uint32_t(std::min<size_t>(pf.cap_W, T - off));
            const uint64_t chunk_pos = pos_before + uint64_t(off);
            const bool is_last_chunk = (off + W == T);

            const auto t_c0 = pf_prof_on ? PfClock::now() : PfClock::time_point{};
            if (pf_prof_on) {
                prof.ev_used = 0;
                prof.spans.clear();
            }
            auto pf_begin = [&]() -> uint32_t {
                if (!pf_prof_on) return 0u;
                const uint32_t id = prof.alloc_ev(*dev);
                dev->record_event(prof.ev_pool[id], stream);
                return id;
            };
            auto pf_end = [&](int phase, uint32_t ev_s) {
                if (!pf_prof_on) return;
                const uint32_t ev_e = prof.alloc_ev(*dev);
                dev->record_event(prof.ev_pool[ev_e], stream);
                prof.spans.push_back(ProfSpan{phase, ev_s, ev_e});
            };

            // 1 & 2. Async H2D of pre-gathered embeddings + PLE rows from cur_buf.
            dev->memcpy_h2d(pf.d_S, pf.h_embd[cur_buf].host, uint64_t(W) * hcd * sizeof(float),
                            stream);
            if (has_images) {
                dev->memcpy_h2d(pf.d_pos_thw, pos_thw_all.data() + off * 3u,
                                uint64_t(W) * 3ull * sizeof(int32_t), stream);
            }
            kern::QsaPrefillRope chunk_mrope{};
            chunk_mrope.pos_thw_dev = has_images ? pf.d_pos_thw : nullptr;
            chunk_mrope.rope_delta = slot_rope_delta[slot];
            if ((chunk_pos % kQsaBlockSize) != 0ull) {
                const uint64_t blk_start = (chunk_pos / kQsaBlockSize) * kQsaBlockSize;
                if (blk_start >= pos_before && has_images) {
                    const size_t rel = size_t(blk_start - pos_before);
                    chunk_mrope.has_open_blk_pos = true;
                    chunk_mrope.open_blk_pos[0] = pos_thw_all[rel * 3u + 0u];
                    chunk_mrope.open_blk_pos[1] = pos_thw_all[rel * 3u + 1u];
                    chunk_mrope.open_blk_pos[2] = pos_thw_all[rel * 3u + 2u];
                } else if (slot_open_blk_valid[slot]) {
                    chunk_mrope.has_open_blk_pos = true;
                    chunk_mrope.open_blk_pos[0] = slot_open_blk_pos[slot][0];
                    chunk_mrope.open_blk_pos[1] = slot_open_blk_pos[slot][1];
                    chunk_mrope.open_blk_pos[2] = slot_open_blk_pos[slot][2];
                }
            }
            const kern::QsaPrefillRope* chunk_mrope_ptr =
                (has_images || chunk_mrope.rope_delta != 0 || chunk_mrope.has_open_blk_pos)
                    ? &chunk_mrope
                    : nullptr;
            if (mtp.enabled) {
                dev->memcpy_h2d(pf.d_mtp_emb, pf.h_mtp_emb[cur_buf].host,
                                uint64_t(W) * H * sizeof(float), stream);
            }
            if (spec.ple.present) {
                pf.ngram_gather->copy_h2d(*dev, pf.d_ple_e, W, stream, cur_buf);
            }
            const uint32_t ev_chunk_s = pf_begin();

            // 3. Decoder layers
            bool prev_ffn_fused = false;
            for (uint32_t il = 0; il < spec.n_layers; ++il) {
                const detail::LayerWeights& lw = weights.layers[il];
                sync->on_layer_begin(il, stream);

                // PLE injection
                if (lw.has_ple) {
                    const uint32_t ev0 = pf_begin();
                    if (W >= 16u && (H % 32u == 0u)) {
                        kern::gemm(*dev, stream, GgmlType::BF16, lw.ple_key_bf16, {}, pf.d_ple_e,
                                   kern::XKind::F32, u_ple_key, W, hcd, H);
                        kern::gemm(*dev, stream, GgmlType::BF16, lw.ple_val_bf16, {}, pf.d_ple_e,
                                   kern::XKind::F32, u_ple_val, W, H, H);
                    } else {
                        kern::ple_key_proj(*dev, stream, lw.ple_key_bf16, pf.d_ple_e, u_ple_key, W,
                                           hc, H, H);
                        kern::ple_val_proj(*dev, stream, lw.ple_val_bf16, pf.d_ple_e, u_ple_val, W,
                                           H, H);
                    }
                    kern::ple_gate(*dev, stream, pf.d_S, u_ple_key, lw.ple_norm_query_f32,
                                   lw.ple_norm_key_f32, u_ple_val, u_ple_gv, W, hc, H, eps);
                    kern::rmsnorm_grouped(*dev, stream, u_ple_gv, lw.ple_norm_conv_f32, u_ple_nconv,
                                          W, hc, H, eps);
                    kern::ple_conv_prefill(*dev, stream, lw.ple_conv_bf16, u_ple_gv, u_ple_nconv,
                                           states->section_ptr(slot, sl.ple_conv_off), u_ple_out, W,
                                           hc, H, spec.ple.conv_kernel, spec.ple.ngram_size,
                                           sl.ple_conv_len);
                    detail::hip_add_f32(stream, pf.d_S, u_ple_out, uint64_t(W) * hcd);
                    pf_end(PP_PLE, ev0);
                }

                // Attention HC-pre (norm skipped if fused into previous layer's FFN hc_post)
                if (!prev_ffn_fused) {
                    const uint32_t ev0 = pf_begin();
                    kern::rmsnorm_grouped(*dev, stream, pf.d_S, lw.hc_attn_norm_f32, pf.d_norm_s, W,
                                          hc, H, eps);
                    pf_end(PP_HC_NORM, ev0);
                }
                {
                    const uint32_t ev0 = pf_begin();
                    kern::hc_down(*dev, stream, lw.hc_attn_down_bf16, pf.d_norm_s, pf.d_hc_t, W, hc, H,
                                  hclr);
                    pf_end(PP_HC_DOWN, ev0);
                }
                {
                    const uint32_t ev0 = pf_begin();
                    kern::hc_mix_inject(*dev, stream, lw.hc_attn_up_bf16, lw.hc_attn_inj_bf16,
                                        pf.d_hc_t, pf.d_norm_s, pf.d_mix, pf.d_inj, W, hc, H, hclr);
                    pf_end(PP_HC_MIX_INJ, ev0);
                }
                if (dflash.enabled && (chunk_pos + W > df_keep_from) &&
                    ((dflash.tap_next_mask >> il) & 1ull)) {
                    detail::hip_copy_tap_f32(stream, pf.d_mix, pf.d_df_tap, W, H, dflash.n_taps,
                                             uint32_t(dflash.tap_slot_of_next_layer[il]));
                }

                // Attention block (GDN or QSA)
                if (lw.kind == LayerKind::Gdn) {
                    const uint32_t vd = uint32_t(spec.gdn_value_dim);

                    {
                        const uint32_t ev0 = pf_begin();
                        run_gdn_projs(lw, W, pf.d_mix, u_gdn_qkv, u_gdn_z, u_gdn_a, u_gdn_b,
                                      /*use_pf_bufs=*/true);
                        pf_end(PP_GDN_PROJ, ev0);
                    }

                    float* st = reinterpret_cast<float*>(
                                    states->section_ptr(slot, sl.gdn_state_off)) +
                                uint64_t(lw.sub_idx) * single_gdn_state_floats;
                    float* ch = reinterpret_cast<float*>(
                                    states->section_ptr(slot, sl.gdn_conv_off)) +
                                uint64_t(lw.sub_idx) * single_gdn_conv_floats;

                    {
                        const uint32_t ev0 = pf_begin();
                        kern::gdn_prefill(*dev, stream, u_gdn_qkv, u_gdn_z, u_gdn_a, u_gdn_b,
                                          lw.ssm_conv_f32, lw.ssm_a_f32, lw.ssm_dt_bias_f32,
                                          lw.ssm_norm_f32, st, ch, u_gdn_o, u_gdn_ws, pf.gdn_ws_bytes,
                                          W, gdn_dims, 1e-6f, eps);
                        pf_end(PP_GDN_CORE, ev0);
                    }

                    {
                        const uint32_t ev0 = pf_begin();
                        run_proj(lw.ssm_out, u_gdn_o, pf.d_y, W, H, vd, /*use_pf_bufs=*/true);
                        pf_end(PP_GDN_OUT, ev0);
                    }
                } else {
                    const uint32_t out_k_dim = spec.qsa_heads * spec.qsa_head_dim_v;

                    {
                        const uint32_t ev0 = pf_begin();
                        run_qsa_projs(lw, W, pf.d_mix, u_qsa_qg, u_qsa_k, u_qsa_v, u_qsa_idx,
                                      /*use_pf_bufs=*/true);
                        pf_end(PP_QSA_PROJ, ev0);
                    }

                    const kern::QsaConfig qcfg =
                        kern::QsaConfig::from_spec(spec, lw.sub_idx, cfg.kv_type);
                    const kern::QsaNormWeights qnw{
                        lw.attn_q_norm_f32,
                        lw.attn_k_norm_f32,
                        lw.idx_q_norm_f32,
                        lw.idx_k_norm_f32,
                    };
                    {
                        const uint32_t ev0 = pf_begin();
                        kern::qsa_prefill(*dev, stream, qcfg, pool_view, slot, chunk_pos, W, qnw,
                                          u_qsa_qg, u_qsa_k, u_qsa_v, u_qsa_idx, u_qsa_out, u_qsa_ws,
                                          pf.qsa_ws_bytes, nullptr, chunk_mrope_ptr);
                        pf_end(PP_QSA_CORE, ev0);
                    }

                    {
                        const uint32_t ev0 = pf_begin();
                        run_proj(lw.attn_output, u_qsa_out, pf.d_y, W, H, out_k_dim,
                                 /*use_pf_bufs=*/true);
                        pf_end(PP_QSA_OUT, ev0);
                    }
                }

                // Attention HC-post + FFN HC-pre norm (fused)
                {
                    const uint32_t ev0 = pf_begin();
                    kern::hc_post_rmsnorm_grouped(*dev, stream, pf.d_S, pf.d_inj, pf.d_y,
                                                  lw.hc_ffn_norm_f32, pf.d_norm_s, W, hc, H, eps);
                    pf_end(PP_HC_POST_NORM, ev0);
                }

                // FFN HC-pre (norm already fused above)
                {
                    const uint32_t ev0 = pf_begin();
                    kern::hc_down(*dev, stream, lw.hc_ffn_down_bf16, pf.d_norm_s, pf.d_hc_t, W, hc, H,
                                  hclr);
                    pf_end(PP_HC_DOWN, ev0);
                }
                {
                    const uint32_t ev0 = pf_begin();
                    kern::hc_mix_inject(*dev, stream, lw.hc_ffn_up_bf16, lw.hc_ffn_inj_bf16, pf.d_hc_t,
                                        pf.d_norm_s, pf.d_mix, pf.d_inj, W, hc, H, hclr);
                    pf_end(PP_HC_MIX_INJ, ev0);
                }

                // Grouped MoE prefill
                {
                    const uint32_t ev0 = pf_begin();
                    kern::router_topk_ws(*dev, stream, lw.router_bf16, pf.d_mix, u_moe_logits,
                                         u_moe_ids, u_moe_weights, W, E, H, k);
                    pf_end(PP_ROUTER, ev0);
                }
                {
                    const uint32_t ev0 = pf_begin();
                    if (!hybrid.expert_cache.is_hybrid() ||
                        hybrid.expert_cache.layer_all_resident(il)) {
                        if (lw.has_fitq_experts) {
                            run_fitq_moe_and_shexp(il, lw.moe_slots_dev, u_moe_ids, u_moe_weights,
                                                   pf.d_mix, pf.d_y, u_moe_ws, W,
                                                   /*run_shared=*/true, /*use_pf_bufs=*/true);
                        } else {
                            kern::moe_prefill_split(*dev, stream, lw.expert_type,
                                                    lw.expert_down_type, lw.shared_type,
                                                    lw.shared_down_type, lw.moe_slots_dev,
                                                    u_moe_ids, u_moe_weights, pf.d_mix,
                                                    lw.shared_gate_bf16, pf.d_y, u_moe_ws,
                                                    pf.moe_ws_bytes, W, E, k, H, F,
                                                    weights.expert_metas[il].side_block_k);
                        }
                    } else {
                        run_moe_prefill_hybrid(il, W, u_moe_ids, u_moe_weights, u_moe_ws);
                    }
                    pf_end(PP_MOE, ev0);
                }

                // FFN HC-post (fuse next layer's Attention rmsnorm_grouped when no PLE / on_layer)
                if (!on_layer && (il + 1u < spec.n_layers) && !weights.layers[il + 1u].has_ple) {
                    const uint32_t ev0 = pf_begin();
                    kern::hc_post_rmsnorm_grouped(*dev, stream, pf.d_S, pf.d_inj, pf.d_y,
                                                  weights.layers[il + 1u].hc_attn_norm_f32,
                                                  pf.d_norm_s, W, hc, H, eps);
                    pf_end(PP_HC_POST_NORM, ev0);
                    prev_ffn_fused = true;
                } else {
                    const uint32_t ev0 = pf_begin();
                    kern::hc_post(*dev, stream, pf.d_S, pf.d_inj, pf.d_y, W, hc, H);
                    pf_end(PP_HC_POST, ev0);
                    prev_ffn_fused = false;
                }

                sync->on_layer_end(il, stream);

                if (on_layer) {
                    dev->memcpy_d2h(capture_buf.data(), pf.d_S, uint64_t(W) * hcd * sizeof(float),
                                    stream);
                    sync->record_and_sync(stream);
                    on_layer(il, capture_buf.data(), W, hcd);
                }
            }

            // 4. HC_final + LM head + sampler (only last token unless return_all_logits=true)
            if (return_all_logits) {
                for (uint32_t s0 = 0; s0 < W; s0 += cfg.max_batch) {
                    const uint32_t sub = std::min<uint32_t>(cfg.max_batch, W - s0);
                    const float* s_sub = pf.d_S + size_t(s0) * hcd;
                    kern::rmsnorm_grouped(*dev, stream, s_sub, weights.out_hc_norm_f32, d_norm_s,
                                          sub, hc, H, eps);
                    kern::hc_down(*dev, stream, weights.out_hc_down_bf16, d_norm_s, d_hc_t, sub, hc,
                                  H, hclr);
                    kern::hc_mix_inject(*dev, stream, weights.out_hc_up_bf16,
                                        weights.out_hc_dummy_inj_bf16, d_hc_t, d_norm_s, d_mix,
                                        d_inj, sub, hc, H, hclr);
                    run_proj(weights.lm_head, d_mix, d_logits, sub, V, H, /*use_pf_bufs=*/false);
                    dev->memcpy_d2h(out.logits.data() + (off + s0) * size_t(V), d_logits,
                                    uint64_t(sub) * V * sizeof(float), stream);
                    if (is_last_chunk && (s0 + sub == W)) {
                        sample_last_token(d_logits + size_t(sub - 1u) * V);
                    }
                }
            } else if (is_last_chunk) {
                const uint32_t ev0 = pf_begin();
                const float* s_last = pf.d_S + size_t(W - 1u) * hcd;
                kern::rmsnorm_grouped(*dev, stream, s_last, weights.out_hc_norm_f32, d_norm_s, 1u,
                                      hc, H, eps);
                kern::hc_down(*dev, stream, weights.out_hc_down_bf16, d_norm_s, d_hc_t, 1u, hc, H,
                              hclr);
                kern::hc_mix_inject(*dev, stream, weights.out_hc_up_bf16,
                                    weights.out_hc_dummy_inj_bf16, d_hc_t, d_norm_s, d_mix, d_inj,
                                    1u, hc, H, hclr);
                run_proj(weights.lm_head, d_mix, d_logits, 1u, V, H, /*use_pf_bufs=*/false);
                sample_last_token(d_logits);
                if (return_logits) {
                    dev->memcpy_d2h(out.logits.data(), d_logits, uint64_t(V) * sizeof(float),
                                    stream);
                }
                pf_end(PP_LM_HEAD, ev0);
            }

            // 4b. Phase D3: DFlash2 tail-window context KV materialization (skip chunks before
            //     prompt_end_pos - sliding_window for 0 overhead on early chunks of long prompts).
            if (dflash.enabled && (chunk_pos + W > df_keep_from)) {
                const uint32_t skip = (df_keep_from > chunk_pos)
                                          ? uint32_t(df_keep_from - chunk_pos)
                                          : 0u;
                const uint32_t take = W - skip;
                if (dflash.tap_final_slot >= 0) {
                    const float* s_tail = pf.d_S + size_t(skip) * hcd;
                    kern::rmsnorm_grouped(*dev, stream, s_tail, weights.out_hc_norm_f32,
                                          pf.d_norm_s, take, hc, H, eps);
                    kern::hc_down(*dev, stream, weights.out_hc_down_bf16, pf.d_norm_s, pf.d_hc_t,
                                  take, hc, H, hclr);
                    kern::hc_mix_inject(*dev, stream, weights.out_hc_up_bf16,
                                        weights.out_hc_dummy_inj_bf16, pf.d_hc_t, pf.d_norm_s,
                                        pf.d_mix, pf.d_inj, take, hc, H, hclr);
                    detail::hip_copy_tap_f32(stream, pf.d_mix,
                                             pf.d_df_tap + uint64_t(skip) * dflash.n_taps * H,
                                             take, H, dflash.n_taps,
                                             uint32_t(dflash.tap_final_slot));
                }
                dflash2_materialize_ctx_kv(slot,
                                           pf.d_df_tap + uint64_t(skip) * dflash.n_taps * H,
                                           take, chunk_pos + skip, new_rope_delta,
                                           /*use_pf_bufs=*/true);
            }

            // 4b. Phase 3d-2: Seed MTP KV/indexer cache from this chunk's pre-final-mixer pf.d_S.
            // Token p pairs with S_{p-1} (zeros at p == 0; last_hidden from previous chunk for p > 0).
            if (mtp.enabled) {
                const detail::MtpWeights& mw = weights.mtp;
                const detail::LayerWeights& ml = mw.layer;
                float* slot_last_h = mtp.d_last_hidden + size_t(slot) * hcd;

                // Build shifted in_hidden [W][hcd] in pf.d_norm_s, then update d_last_hidden[slot].
                dev->memcpy_d2d(pf.d_norm_s, slot_last_h, uint64_t(hcd) * sizeof(float), stream);
                if (W > 1u) {
                    dev->memcpy_d2d(pf.d_norm_s + hcd, pf.d_S,
                                    uint64_t(W - 1u) * hcd * sizeof(float), stream);
                }
                dev->memcpy_d2d(slot_last_h, pf.d_S + size_t(W - 1u) * hcd,
                                uint64_t(hcd) * sizeof(float), stream);

                // Fuse: e_norm = rmsnorm_plain(emb, enorm), h_norm = rmsnorm_plain(in_h, hnorm),
                // pf.d_S = eh_proj([e_norm | h_norm_s]).
                kern::rmsnorm_plain(*dev, stream, pf.d_mtp_emb, mw.enorm_f32, pf.d_mix, W, H, eps);
                kern::rmsnorm_plain(*dev, stream, pf.d_norm_s, mw.hnorm_f32, pf.d_norm_s, W, hcd,
                                    eps);
                auto* u_eh_in = reinterpret_cast<float*>(pf.d_union);
                constexpr uint32_t kEhSub = 64u;
                for (uint32_t s0 = 0; s0 < W; s0 += kEhSub) {
                    const uint32_t sub = std::min<uint32_t>(kEhSub, W - s0);
                    detail::hip_mtp_concat_eh(stream, pf.d_mix + size_t(s0) * H,
                                              pf.d_norm_s + size_t(s0) * hcd, u_eh_in, sub, hc, H);
                    kern::gemm(*dev, stream, mw.eh_proj.type, mw.eh_proj.ptr, mw.eh_proj.side,
                               u_eh_in, kern::XKind::F32, pf.d_S + size_t(s0) * hcd, sub * hc, H,
                               2u * H);
                }

                // Single MTP QSA + MoE layer (no PLE, no GDN)
                kern::rmsnorm_grouped(*dev, stream, pf.d_S, ml.hc_attn_norm_f32, pf.d_norm_s, W,
                                      hc, H, eps);
                kern::hc_down(*dev, stream, ml.hc_attn_down_bf16, pf.d_norm_s, pf.d_hc_t, W, hc, H,
                              hclr);
                kern::hc_mix_inject(*dev, stream, ml.hc_attn_up_bf16, ml.hc_attn_inj_bf16, pf.d_hc_t,
                                    pf.d_norm_s, pf.d_mix, pf.d_inj, W, hc, H, hclr);

                run_qsa_projs(ml, W, pf.d_mix, u_qsa_qg, u_qsa_k, u_qsa_v, u_qsa_idx,
                              /*use_pf_bufs=*/true);

                const kern::QsaConfig mtp_qcfg =
                    kern::QsaConfig::from_spec(mtp.mtp_spec, 0u, cfg.kv_type);
                const kern::QsaNormWeights mtp_qnw{
                    ml.attn_q_norm_f32,
                    ml.attn_k_norm_f32,
                    ml.idx_q_norm_f32,
                    ml.idx_k_norm_f32,
                };
                kern::qsa_prefill(*dev, stream, mtp_qcfg, mtp.pool_view, slot, chunk_pos, W,
                                  mtp_qnw, u_qsa_qg, u_qsa_k, u_qsa_v, u_qsa_idx, u_qsa_out,
                                  u_qsa_ws, pf.qsa_ws_bytes, nullptr, chunk_mrope_ptr);

                // MTP prefill only needs to populate MTP KV/indexer cache (K, V, block keys,
                // open keys); draft_0 consumes target's d_last_hidden, not MTP prefill output.
            }

            const uint32_t ev_chunk_e = pf_begin();

            // Overlap next chunk's CPU embedding + PLE gather into (cur_buf ^ 1) while GPU runs chunk c.
            if (!is_last_chunk) {
                const size_t next_off = off + W;
                const uint32_t next_W = uint32_t(std::min<size_t>(pf.cap_W, T - next_off));
                double ovl_e = 0.0, ovl_p = 0.0;
                prep_chunk_host(cur_buf ^ 1u, next_off, next_W, ovl_e, ovl_p);
                if (pf_prof_on) pf_ovl_prep_ms += ovl_e + ovl_p;
            }

            // Sync at chunk boundary so cur_buf H2D has drained before chunk c+2 reuses cur_buf.
            sync->record_and_sync(stream);
            cur_buf ^= 1u;

            if (pf_prof_on) {
                const auto t_c1 = PfClock::now();
                pf_wall_total_ms += pf_ms(t_c0, t_c1);
                const double c_gpu = double(dev->elapsed_ms(prof.ev_pool[ev_chunk_s],
                                                            prof.ev_pool[ev_chunk_e]));
                pf_gpu_span_ms += c_gpu;
                double c_qsa = 0.0, c_moe = 0.0;
                for (const auto& sp : prof.spans) {
                    const double dt = double(dev->elapsed_ms(prof.ev_pool[sp.ev_start],
                                                             prof.ev_pool[sp.ev_end]));
                    pf_phase_ms[size_t(sp.phase)] += dt;
                    pf_phase_calls[size_t(sp.phase)] += 1;
                    if (sp.phase == PP_QSA_CORE) c_qsa += dt;
                    if (sp.phase == PP_MOE) c_moe += dt;
                }
                if (pf_chunks == 0 || pf_chunks == 1 || pf_chunks == 15 || pf_chunks == 31 ||
                    pf_chunks == 47 || is_last_chunk) {
                    std::fprintf(stderr,
                                 "[ember-pf-chunk %2u] pos=%6llu W=%u wall=%.1f ms gpu=%.1f ms "
                                 "(qsa_core=%.1f ms, moe=%.1f ms)\n",
                                 pf_chunks, static_cast<unsigned long long>(chunk_pos), W,
                                 pf_ms(t_c0, t_c1), c_gpu, c_qsa, c_moe);
                }
                ++pf_chunks;
            }
        }

        if (pf_prof_on && pf_chunks > 0) {
            static constexpr const char* kPfNames[PP_COUNT] = {
                "ple",         "hc_rmsnorm",  "hc_down",      "hc_mix_inject",
                "hc_post",     "hc_post_norm","gdn_proj",     "gdn_core",
                "gdn_out",     "qsa_proj",    "qsa_core",     "qsa_out",
                "router_topk", "moe_prefill", "lm_head",      "samp_seen",
                "samp_core",
            };
            double phase_sum = 0.0;
            for (int i = 0; i < PP_COUNT; ++i) phase_sum += pf_phase_ms[size_t(i)];
            std::fprintf(stderr,
                         "\n[ember-profile] === PREFILL BREAKDOWN (T=%zu, chunks=%u, W=%u) ===\n"
                         "[ember-profile] wall=%.2f s (%.1f tok/s) | c0_embd=%.2f s c0_ple=%.2f s "
                         "ovl_prep=%.2f s gpu_span=%.2f s phase_sum=%.2f s gap=%.2f s\n",
                         T, pf_chunks, pf.cap_W, pf_wall_total_ms / 1000.0,
                         double(T) / (pf_wall_total_ms / 1000.0), pf_embd_ms / 1000.0,
                         pf_ple_host_ms / 1000.0, pf_ovl_prep_ms / 1000.0, pf_gpu_span_ms / 1000.0,
                         phase_sum / 1000.0, (pf_gpu_span_ms - phase_sum) / 1000.0);
            std::fprintf(stderr, "[ember-profile] %-14s %9s %9s %9s %7s\n",
                         "phase", "total_s", "ms/chunk", "calls", "%wall");
            for (int i = 0; i < PP_COUNT; ++i) {
                if (pf_phase_calls[size_t(i)] == 0) continue;
                const double tot_s = pf_phase_ms[size_t(i)] / 1000.0;
                const double per_c = pf_phase_ms[size_t(i)] / double(pf_chunks);
                const double pct = 100.0 * pf_phase_ms[size_t(i)] / pf_wall_total_ms;
                std::fprintf(stderr, "[ember-profile] %-14s %9.3f %9.2f %9llu %6.1f%%\n",
                             kPfNames[i], tot_s, per_c,
                             static_cast<unsigned long long>(pf_phase_calls[size_t(i)]), pct);
            }
        }
        } // end else (chunk-major prefill)

        // Update per-slot rope_delta and open-block 3-D position for subsequent chunks/decode/MTP.
        const uint64_t pos_after = pos_before + uint64_t(T);
        if ((pos_after % kQsaBlockSize) == 0ull) {
            slot_open_blk_valid[slot] = 0u;
        } else {
            const uint64_t open_start = (pos_after / kQsaBlockSize) * kQsaBlockSize;
            if (open_start >= pos_before) {
                if (has_images) {
                    const size_t rel = size_t(open_start - pos_before);
                    slot_open_blk_pos[slot] = {pos_thw_all[rel * 3u + 0u],
                                               pos_thw_all[rel * 3u + 1u],
                                               pos_thw_all[rel * 3u + 2u]};
                } else {
                    const int32_t p = int32_t(int64_t(open_start) + slot_rope_delta[slot]);
                    slot_open_blk_pos[slot] = {p, p, p};
                }
                slot_open_blk_valid[slot] = 1u;
            }
        }
        if (mtp.enabled) {
            mtp_open_blk_pos[slot] = slot_open_blk_pos[slot];
            mtp_open_blk_valid[slot] = slot_open_blk_valid[slot];
        }
        slot_rope_delta[slot] = new_rope_delta;
        slot_steps[slot] += uint64_t(T);
        slot_tok_history[slot].reserve(slot_tok_history[slot].size() + T);
        for (size_t i = 0; i < T; ++i) {
            record_slot_token(slot, tokens[i]);
        }
        return out;
    }

    SpecStepOutput speculative_step_dflash2(const std::vector<SpecSlotReq>& batch,
                                            bool return_logits) {
        release_prefill_scratch_if_elastic();
        const uint32_t B = uint32_t(batch.size());
        if (B == 0 || B > mtp.max_verify_slots) {
            throw std::runtime_error("engine::speculative_step: invalid batch size " +
                                     std::to_string(B));
        }

        const DFlash2Weights& dw = weights.dflash2;
        const DFlash2Spec& ds = dw.spec;
        const uint32_t H = spec.hidden;
        const uint32_t hc = spec.hc_streams;
        const uint32_t hcd = uint32_t(spec.hc_dim);
        const uint32_t hclr = spec.hc_low_rank;
        const uint32_t E = spec.n_experts;
        const uint32_t k = spec.n_experts_used;
        const uint32_t F = spec.f_expert;
        const uint32_t V = spec.vocab;
        const float eps = spec.rms_eps;
        const uint32_t B_blk = ds.block_size;
        const uint32_t E_prop = ds.n_proposals();
        const uint32_t K_sel = ds.selector_top_k;
        const uint32_t R_sel = ds.selector_rank;
        const uint32_t out_k_dim = spec.qsa_heads * spec.qsa_head_dim_v;

        using DfClk = std::chrono::steady_clock;
        const auto t_round0 = DfClk::now();
        const uint64_t captures_before = graph_capture_count;
        const uint32_t bi_cost = DFlash2Runtime::cost_bucket(B);
        const auto& eplan = hybrid.expert_cache.plan();
        const uint64_t ec_hits = hybrid.expert_cache.total_gpu_hits();
        const uint64_t ec_misses = hybrid.expert_cache.total_cpu_misses();
        const uint64_t ec_lookups = ec_hits + ec_misses;
        const bool cold_heavy_static =
            eplan.total_experts > 0u &&
            uint64_t(eplan.cold_experts) * 20ull > uint64_t(eplan.total_experts) * 9ull;
        const bool cold_heavy_live =
            (ec_lookups >= 4096ull)
                ? (ec_misses * 100ull > ec_lookups * 15ull)
                : cold_heavy_static;
        const bool heavy_hybrid_cold =
            hybrid.expert_cache.is_hybrid() && cold_heavy_live;
        // When >45% of experts are cold in hybrid mode (e.g. Swift Q8 / FP8 on 24 GiB),
        // cap adaptive verify_B at 4 (unique-expert CPU cost saturates above B=4); lighter
        // hybrid models (e.g. FITQ ~28% cold that warm to >90% GPU hit rate) keep full
        // B=6/8 range, and --dflash2-fixed always honors dflash.max_verify verbatim.
        const uint32_t eff_max_verify =
            (cfg.dflash2_adaptive && heavy_hybrid_cold)
                ? std::min<uint32_t>(dflash.max_verify, 4u)
                : dflash.max_verify;
        const uint32_t max_slot_B =
            std::min<uint32_t>(eff_max_verify, std::max<uint32_t>(1u, cfg.max_batch / B));

        bool any_override = false;
        for (uint32_t b = 0; b < B; ++b) {
            if (batch[b].draft_override >= 0) any_override = true;
        }

        // Self-calibrating probe over indexed verify_B in {1, 2, 4, 6, 8} <= max_slot_B.
        // Restricting active_widths to DFlash2Runtime::kWidths guarantees every width has a
        // valid width_index() (avoiding out-of-bounds indexing when max_slot_B is 3, 5, or 7).
        constexpr uint32_t kCalSamples = 2u;
        std::vector<uint32_t> active_widths;
        for (uint32_t wi = 0; wi < DFlash2Runtime::kNumWidths; ++wi) {
            const uint32_t w = DFlash2Runtime::kWidths[wi];
            if (w <= max_slot_B) active_widths.push_back(w);
        }
        if (active_widths.empty()) active_widths.push_back(1u);

        // Probe B=4 directly whenever active_widths.back() > 4 because MoE unique-expert cost
        // is concave in B; when max_slot_B <= 4 (e.g. heavy hybrid or c=4), probe only widths
        // <= active_widths.back() so calibration completes cleanly without waiting for B=4/8.
        std::vector<uint32_t> cal_widths;
        const uint32_t w_max_active = active_widths.back();
        if (w_max_active > 4u) {
            cal_widths.push_back(4u);
        }
        if (w_max_active > 1u) {
            cal_widths.push_back(w_max_active);
        }
        cal_widths.push_back(1u);

        int32_t cal_probe_B = -1;
        auto bucket_calibrated = [&](uint32_t bi) {
            for (uint32_t pw : cal_widths) {
                const int wi = DFlash2Runtime::width_index(pw);
                if (wi >= 0 && dflash.round_n[bi][wi] < kCalSamples) return false;
            }
            return true;
        };
        if (cfg.dflash2_adaptive && !any_override && !return_logits &&
            dflash.total_adaptive_rounds >= 1u) {
            for (uint32_t pw : cal_widths) {
                const int wi = DFlash2Runtime::width_index(pw);
                if (wi >= 0 && dflash.round_n[bi_cost][wi] < kCalSamples) {
                    cal_probe_B = int32_t(pw);
                    break;
                }
            }
            if (cal_probe_B < 0 && hybrid.expert_cache.is_hybrid() &&
                dflash.rounds_since_reprobe[bi_cost] >= 96u) {
                cal_probe_B = 1;
            }
        }

        // 1. Validate slots, tokens, max_ctx, and pick per-slot verify width win_len[b].
        std::vector<uint8_t> seen_slot(cfg.max_slots, 0);
        std::vector<uint64_t> base_pos(B, 0);
        std::vector<uint32_t> draft_d(B, 0);
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t slot = batch[b].slot;
            if (slot >= cfg.max_slots) {
                throw std::runtime_error("engine::speculative_step: bad slot " +
                                         std::to_string(slot));
            }
            if (seen_slot[slot]) {
                throw std::runtime_error("engine::speculative_step: duplicate slot " +
                                         std::to_string(slot));
            }
            seen_slot[slot] = 1;
            if (batch[b].token_id < 0 || uint32_t(batch[b].token_id) >= V) {
                throw std::runtime_error("engine::speculative_step: token_id out of range");
            }
            const uint64_t p_trunk = pool->pos(slot);
            if (p_trunk >= cfg.max_ctx_tokens) {
                throw std::runtime_error("engine::speculative_step: slot at max_ctx_tokens");
            }
            base_pos[b] = p_trunk;

            uint32_t vB = max_slot_B;
            if (batch[b].draft_override >= 0) {
                vB = std::min<uint32_t>(1u + uint32_t(batch[b].draft_override), dflash.max_verify);
            } else if (cal_probe_B > 0) {
                vB = std::min<uint32_t>(uint32_t(cal_probe_B), w_max_active);
            } else if (cfg.dflash2_adaptive) {
                vB = std::min<uint32_t>(dflash.slot_cur_verify_B[slot], w_max_active);
                if (vB <= 1u && dflash.slot_skip_rounds[slot] >= dflash.slot_skip_limit[slot]) {
                    vB = std::min<uint32_t>(2u, w_max_active);
                }
            }
            const uint64_t rem_ctx = cfg.max_ctx_tokens - p_trunk;
            if (uint64_t(vB) > rem_ctx) vB = uint32_t(rem_ctx);
            if (vB < 1u) vB = 1u;
            draft_d[b] = vB - 1u;
        }

        // Clamp draft_d round-robin so sum(1 + d_b) <= cfg.max_batch.
        uint32_t sum_M = B;
        for (uint32_t b = 0; b < B; ++b) sum_M += draft_d[b];
        while (sum_M > cfg.max_batch) {
            bool reduced = false;
            for (int32_t b = int32_t(B) - 1; b >= 0 && sum_M > cfg.max_batch; --b) {
                if (draft_d[size_t(b)] > 0u) {
                    --draft_d[size_t(b)];
                    --sum_M;
                    reduced = true;
                }
            }
            if (!reduced) break;
        }

        auto embed_single_to_host = [&](int32_t tok, float* dst) {
            dequant_loaded_embd_row(weights, H, tok, dst);
        };

        // Determine sampling path (GPU greedy argmax vs GPU sparse dist vs host fallback).
        bool all_greedy = true;
        bool any_pp = false;
        for (uint32_t b = 0; b < B; ++b) {
            if (batch[b].sample.temperature > 0.0f) all_greedy = false;
            if (batch[b].sample.presence_penalty != 0.0f) any_pp = true;
        }
        const bool fast_gpu_greedy = all_greedy && !any_pp && !return_logits;
        const bool fast_gpu_sparse = !fast_gpu_greedy && !return_logits;
        bool screen_verify = head_screen.enabled && !return_logits && (fast_gpu_greedy || fast_gpu_sparse);
        if (screen_verify && !fast_gpu_greedy) {
            for (uint32_t b = 0; b < B; ++b) {
                if (!sample_allows_head_screen(batch[b].sample, 24u)) {
                    screen_verify = false;
                    break;
                }
            }
        }
        const uint8_t graph_sample_mode =
            uint8_t((fast_gpu_greedy ? MtpRuntime::kSampleGreedy
                                     : (fast_gpu_sparse ? MtpRuntime::kSampleSparse
                                                        : MtpRuntime::kSampleHost)) |
                    (screen_verify ? 0x10u : 0u));

        std::vector<std::vector<int32_t>> host_seen(B);
        if (any_pp && !fast_gpu_sparse) {
            for (uint32_t b = 0; b < B; ++b) {
                if (batch[b].sample.presence_penalty != 0.0f) {
                    host_seen[b].resize(V);
                    dev->memcpy_d2h(host_seen[b].data(),
                                    d_slot_seen + size_t(batch[b].slot) * V,
                                    uint64_t(V) * sizeof(int32_t), stream);
                }
            }
            sync->record_and_sync(stream);
            mtp.has_pending_commit_h2d = false;
        }

        // Per-slot RNGs for lossless stochastic rejection sampling.
        std::vector<spec::Rng> slot_rngs;
        slot_rngs.reserve(B);
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t slot = batch[b].slot;
            slot_rngs.emplace_back(mix_seed(batch[b].sample.seed, slot_steps[slot], slot));
        }

        // Helpers for GPU sparse dist (shared with MTP).
        auto* hdm = static_cast<SpecDistMetaBlock*>(mtp.h_dist_meta.host);
        auto* ddm = reinterpret_cast<SpecDistMetaBlock*>(mtp.d_dist_meta);
        auto set_dist_row = [&](uint32_t r, uint32_t b, const int32_t* prev, uint32_t n_prev) {
            const kern::SampleParams& sp = batch[b].sample;
            hdm->params[r] = sp;
            kern::SparseDistRowMeta rm{};
            if (sp.presence_penalty != 0.0f) {
                rm.seen_slot = int32_t(batch[b].slot);
                if (batch[b].update_seen) {
                    if (n_prev > kern::kSparseDistMaxExtra) {
                        throw std::runtime_error("engine::speculative_step: too many in-window "
                                                 "tokens for the sparse sampler");
                    }
                    rm.n_extra = n_prev;
                    for (uint32_t j = 0; j < n_prev; ++j) rm.extra[j] = prev[j];
                }
            }
            hdm->rows[r] = rm;
        };
        auto launch_sparse_dist = [&](uint32_t rows) {
            kern::sample_sparse_dist(*dev, stream, d_logits, d_slot_seen, ddm->params, ddm->rows,
                                     d_sample_ws, mtp.d_dist_out, rows, V);
        };
        auto fetch_sparse_dist = [&](uint32_t rows) {
            const uint64_t bytes = kern::sparse_dist_out_bytes(hdm->params, rows, V);
            dev->memcpy_d2h(mtp.h_dist_out.host, mtp.d_dist_out, bytes, stream);
            sync->record_and_sync(stream);
            mtp.has_pending_commit_h2d = false;
        };
        auto dist_header = [&](uint32_t r) -> const kern::SparseDistHeader& {
            return reinterpret_cast<const kern::SparseDistHeader*>(mtp.h_dist_out.host)[r];
        };
        auto dist_row = [&](uint32_t rows, uint32_t r, uint32_t b) -> spec::SparseDist {
            const auto* base = static_cast<const uint8_t*>(mtp.h_dist_out.host);
            const auto* ent = reinterpret_cast<const kern::SparseDistEntry*>(
                base + size_t(rows) * sizeof(kern::SparseDistHeader));
            uint64_t off = 0;
            for (uint32_t q = 0; q < r; ++q) off += kern::sparse_dist_k_eff(hdm->params[q], V);
            return spec::sparse_from_gpu(dist_header(r), ent + off, batch[b].sample);
        };

        auto make_sorted_sparse = [&](const int32_t* cids, const double* cprobs,
                                      uint32_t K) -> spec::SparseDist {
            std::vector<uint32_t> ord(K);
            for (uint32_t i = 0; i < K; ++i) ord[i] = i;
            std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b_idx) {
                return cids[a] < cids[b_idx];
            });
            spec::SparseDist sd;
            sd.ids.reserve(K);
            sd.probs.reserve(K);
            for (uint32_t idx : ord) {
                if (cprobs[idx] <= 0.0) continue;
                if (!sd.ids.empty() && sd.ids.back() == cids[idx]) {
                    sd.probs.back() += cprobs[idx];
                } else {
                    sd.ids.push_back(cids[idx]);
                    sd.probs.push_back(cprobs[idx]);
                }
            }
            if (sd.ids.empty()) {
                sd.ids.push_back(cids[0]);
                sd.probs.push_back(1.0);
            }
            return sd;
        };

        // 2. Single-pass DFlash2 draft forward + CandidateSelector per slot with draft_d[b] > 0.
        std::vector<std::vector<int32_t>> drafts(B);
        std::vector<std::vector<spec::SparseDist>> draft_sparse(B);
        std::vector<std::vector<std::vector<double>>> draft_probs(B);

        SpecStepOutput out;
        out.results.resize(B);
        for (uint32_t b = 0; b < B; ++b) out.results[b].slot = batch[b].slot;

        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t d_b = draft_d[b];
            if (d_b == 0u) continue;
            const uint32_t slot = batch[b].slot;
            const int32_t anchor = batch[b].token_id;
            const float draft_temp =
                (batch[b].sample.temperature > 0.0f) ? batch[b].sample.temperature : 0.0f;

            // Sync slot metadata to device (capture-safe).
            auto& sm = dflash.slot_meta_host[slot];
            sm.kv_pos = uint32_t(base_pos[b]);
            sm.rope_delta = int32_t(slot_rope_delta[slot]);
            sync_dflash_slot_meta(slot);

            // Row 0 = anchor embedding, rows 1..B_blk-1 = cached mask embedding.
            embed_single_to_host(anchor, static_cast<float*>(dflash.h_anchor_emb.host));
            dev->memcpy_h2d(dflash.d_R, dflash.h_anchor_emb.host, uint64_t(H) * sizeof(float),
                            stream);
            detail::hip_dflash2_fill_mask_rows_f32(stream, dflash.d_R,
                                                   weights.dflash2_mask_embed_dev, B_blk, H);

            const bool vram_cb = !dw.codebooks_in_ram;
            const bool vram_greedy_in_graph = vram_cb && (draft_temp <= 0.0f);
            if (vram_cb) {
                *static_cast<int32_t*>(dflash.h_anchor_tok.host) = anchor;
                dev->memcpy_h2d(dflash.d_anchor_tok, dflash.h_anchor_tok.host, sizeof(int32_t),
                                stream);
                if (draft_temp > 0.0f) {
                    *static_cast<uint64_t*>(dflash.h_rng_state.host) = slot_rngs[b].state;
                    dev->memcpy_h2d(dflash.d_rng_state, dflash.h_rng_state.host, sizeof(uint64_t),
                                    stream);
                }
            }

            auto emit_draft_backbone = [&]() {
                const kern::DFlash2SlotMeta* meta_ptr = dflash.d_slot_meta + slot;
                // Layer 0 input norm (subsequent layers fuse post-MLP conv + next input norm)
                kern::rmsnorm_plain(*dev, stream, dflash.d_R, dw.layers[0].input_layernorm_f32,
                                    dflash.d_u, B_blk, H, ds.rms_norm_eps);
                for (uint32_t i = 0; i < ds.num_hidden_layers; ++i) {
                    const DFlash2LayerWeights& dlw = dw.layers[i];

                    // attention_conv.prepare
                    run_dflash2_linear(dlw.attention_conv.kernel_projection, dflash.d_u,
                                       dflash.d_deltas, B_blk, /*use_pf_bufs=*/false);
                    kern::dflash2_grouped_conv_f32(
                        *dev, stream, dflash.d_u, dlw.attention_conv.base_kernel_f32,
                        dflash.d_deltas, nullptr, nullptr, dflash.d_u_conv,
                        1u, B_blk, H, ds.conv_kernel_size, ds.conv_group_size,
                        /*side=*/0u, ds.rms_norm_eps);

                    // Q/K/V projections + QK-norm + RoPE
                    run_dflash2_linear(dlw.q_proj, dflash.d_u_conv, dflash.d_q, B_blk, false);
                    run_dflash2_linear(dlw.k_proj, dflash.d_u_conv, dflash.d_k, B_blk, false);
                    run_dflash2_linear(dlw.v_proj, dflash.d_u_conv, dflash.d_v, B_blk, false);
                    kern::dflash2_qk_norm_rope_f32(
                        *dev, stream, dflash.d_q, dlw.q_norm_f32, dflash.d_q,
                        nullptr, meta_ptr, 0, B_blk, ds.num_attention_heads, ds.head_dim,
                        ds.rope_dims(), ds.rope_theta, ds.rms_norm_eps);
                    kern::dflash2_qk_norm_rope_f32(
                        *dev, stream, dflash.d_k, dlw.k_norm_f32, dflash.d_k,
                        nullptr, meta_ptr, 0, B_blk, ds.num_key_value_heads, ds.head_dim,
                        ds.rope_dims(), ds.rope_theta, ds.rms_norm_eps);

                    // Sliding-window GQA attention over [K_ctx_ring, K_noise]
                    kern::dflash2_attn_sw_f32(
                        *dev, stream, dflash.d_q, dflash.d_k, dflash.d_v,
                        dflash.k_ring(slot, i), dflash.v_ring(slot, i), dflash.d_attn_out,
                        meta_ptr, 0u, 0u, B_blk, ds.num_attention_heads, ds.num_key_value_heads,
                        ds.head_dim, ds.sliding_window, ds.is_causal);
                    run_dflash2_linear(dlw.o_proj, dflash.d_attn_out, dflash.d_y_sub, B_blk, false);

                    // Fused attention_conv.finish + residual + post_attention_layernorm
                    kern::dflash2_grouped_conv_f32(
                        *dev, stream, dflash.d_y_sub, dlw.attention_conv.base_kernel_f32,
                        dflash.d_deltas, dflash.d_R, dlw.post_attention_layernorm_f32, dflash.d_u,
                        1u, B_blk, H, ds.conv_kernel_size, ds.conv_group_size,
                        /*side=*/1u, ds.rms_norm_eps);

                    // mlp_conv.prepare
                    run_dflash2_linear(dlw.mlp_conv.kernel_projection, dflash.d_u,
                                       dflash.d_deltas, B_blk, false);
                    kern::dflash2_grouped_conv_f32(
                        *dev, stream, dflash.d_u, dlw.mlp_conv.base_kernel_f32, dflash.d_deltas,
                        nullptr, nullptr, dflash.d_u_conv, 1u, B_blk, H, ds.conv_kernel_size,
                        ds.conv_group_size, /*side=*/0u, ds.rms_norm_eps);

                    // SwiGLU MLP
                    run_dflash2_linear(dlw.gate_proj, dflash.d_u_conv, dflash.d_gate, B_blk, false);
                    run_dflash2_linear(dlw.up_proj, dflash.d_u_conv, dflash.d_up, B_blk, false);
                    kern::dflash2_swiglu_mul_f32(*dev, stream, dflash.d_gate, dflash.d_up,
                                                 dflash.d_gate, B_blk * ds.intermediate_size);
                    run_dflash2_linear(dlw.down_proj, dflash.d_gate, dflash.d_y_sub, B_blk, false);

                    // Fused mlp_conv.finish + residual + (next layer input_layernorm or final norm)
                    const bool last_l = (i + 1u == ds.num_hidden_layers);
                    const float* next_nw =
                        last_l ? dw.norm_f32 : dw.layers[i + 1u].input_layernorm_f32;
                    float* next_out = last_l ? dflash.d_h_out : dflash.d_u;
                    kern::dflash2_grouped_conv_f32(
                        *dev, stream, dflash.d_y_sub, dlw.mlp_conv.base_kernel_f32, dflash.d_deltas,
                        dflash.d_R, next_nw, next_out, 1u, B_blk, H, ds.conv_kernel_size,
                        ds.conv_group_size, /*side=*/1u, ds.rms_norm_eps);
                }

                // Shared target lm_head ONCE for positions 1..B_blk-1 (E_prop rows).
                const float* d_h_prop = dflash.d_h_out + H;
                const bool screen_draft = head_screen.enabled && !return_logits;
                const uint32_t draft_top_k = std::max<uint32_t>(24u, K_sel);
                run_lm_head(d_h_prop, d_logits, E_prop, screen_draft, draft_top_k);
                kern::dflash2_topk_candidates(*dev, stream, d_logits, dflash.d_topk_ws,
                                              dflash.d_cand_ids, dflash.d_cand_vals, E_prop, V,
                                              K_sel, ds.output_multiplier,
                                              ds.final_logit_softcapping);
                run_dflash2_linear(dw.selector_hidden_proj, d_h_prop, dflash.d_sel_z, E_prop,
                                   false);
                if (vram_greedy_in_graph) {
                    kern::dflash2_selector_score_and_walk(
                        *dev, stream, dw.pred_codebook_dev, dw.succ_codebook_dev,
                        dflash.d_sel_z, dflash.d_cand_ids, dflash.d_cand_vals,
                        dflash.d_anchor_tok, 0, dflash.d_lattice, dflash.d_draft_tokens,
                        dflash.d_draft_probs, nullptr, 0ull, E_prop, K_sel, R_sel, V, 0.0f);
                }
            };

            const bool screen_draft = head_screen.enabled && !return_logits;
            const DFlash2Runtime::DraftGraphKey dkey{slot, vram_greedy_in_graph, screen_draft};
            run_dflash2_draft_graph(dkey, emit_draft_backbone);

            if (return_logits) {
                out.results[b].draft_logits.resize(size_t(d_b) * V);
                dev->memcpy_d2h(out.results[b].draft_logits.data(), d_logits,
                                uint64_t(d_b) * V * sizeof(float), stream);
            }

            if (vram_cb) {
                if (!vram_greedy_in_graph) {
                    kern::dflash2_selector_score_and_walk(
                        *dev, stream, dw.pred_codebook_dev, dw.succ_codebook_dev,
                        dflash.d_sel_z, dflash.d_cand_ids, dflash.d_cand_vals,
                        dflash.d_anchor_tok, 0, dflash.d_lattice, dflash.d_draft_tokens,
                        dflash.d_draft_probs, dflash.d_rng_state, 0ull, E_prop, K_sel, R_sel, V,
                        draft_temp);
                }
                dev->memcpy_d2h(dflash.h_draft_toks.host, dflash.d_draft_tokens,
                                uint64_t(E_prop) * sizeof(int32_t), stream);
                if (draft_temp > 0.0f) {
                    dev->memcpy_d2h(dflash.h_cand_ids.host, dflash.d_cand_ids,
                                    uint64_t(E_prop) * K_sel * sizeof(int32_t), stream);
                    dev->memcpy_d2h(dflash.h_draft_probs.host, dflash.d_draft_probs,
                                    uint64_t(E_prop) * K_sel * sizeof(double), stream);
                    dev->memcpy_d2h(dflash.h_rng_state.host, dflash.d_rng_state,
                                    sizeof(uint64_t), stream);
                }
                sync->record_and_sync(stream);
                mtp.has_pending_commit_h2d = false;
                if (screen_draft && !head_screen.last_step_ok()) {
                    ++head_screen_fallbacks;
                    const float* d_h_prop = dflash.d_h_out + H;
                    run_proj(weights.lm_head, d_h_prop, d_logits, E_prop, V, H, /*use_pf_bufs=*/false);
                    kern::dflash2_topk_candidates(*dev, stream, d_logits, dflash.d_topk_ws,
                                                  dflash.d_cand_ids, dflash.d_cand_vals, E_prop, V,
                                                  K_sel, ds.output_multiplier,
                                                  ds.final_logit_softcapping);
                    kern::dflash2_selector_score_and_walk(
                        *dev, stream, dw.pred_codebook_dev, dw.succ_codebook_dev,
                        dflash.d_sel_z, dflash.d_cand_ids, dflash.d_cand_vals,
                        dflash.d_anchor_tok, 0, dflash.d_lattice, dflash.d_draft_tokens,
                        dflash.d_draft_probs,
                        (draft_temp > 0.0f) ? dflash.d_rng_state : nullptr, 0ull, E_prop, K_sel,
                        R_sel, V, draft_temp);
                    dev->memcpy_d2h(dflash.h_draft_toks.host, dflash.d_draft_tokens,
                                    uint64_t(E_prop) * sizeof(int32_t), stream);
                    if (draft_temp > 0.0f) {
                        dev->memcpy_d2h(dflash.h_cand_ids.host, dflash.d_cand_ids,
                                        uint64_t(E_prop) * K_sel * sizeof(int32_t), stream);
                        dev->memcpy_d2h(dflash.h_draft_probs.host, dflash.d_draft_probs,
                                        uint64_t(E_prop) * K_sel * sizeof(double), stream);
                        dev->memcpy_d2h(dflash.h_rng_state.host, dflash.d_rng_state,
                                        sizeof(uint64_t), stream);
                    }
                    sync->record_and_sync(stream);
                }
                const auto* h_toks = static_cast<const int32_t*>(dflash.h_draft_toks.host);
                drafts[b].assign(h_toks, h_toks + d_b);
                if (draft_temp > 0.0f) {
                    slot_rngs[b].state = *static_cast<const uint64_t*>(dflash.h_rng_state.host);
                    const auto* h_cids = static_cast<const int32_t*>(dflash.h_cand_ids.host);
                    const auto* h_cprobs = static_cast<const double*>(dflash.h_draft_probs.host);
                    draft_sparse[b].resize(d_b);
                    for (uint32_t e = 0; e < d_b; ++e) {
                        draft_sparse[b][e] = make_sorted_sparse(
                            h_cids + size_t(e) * K_sel, h_cprobs + size_t(e) * K_sel, K_sel);
                    }
                    if (!fast_gpu_sparse) {
                        draft_probs[b].assign(d_b, std::vector<double>(V, 0.0));
                        for (uint32_t e = 0; e < d_b; ++e) {
                            const auto& sd = draft_sparse[b][e];
                            for (size_t j = 0; j < sd.ids.size(); ++j) {
                                draft_probs[b][e][size_t(sd.ids[j])] = sd.probs[j];
                            }
                        }
                    }
                }
            } else {
                // Pinned-RAM codebook selector on CPU (AVX-512 / AVX2 / Scalar)
                dev->memcpy_d2h(dflash.h_cand_ids.host, dflash.d_cand_ids,
                                uint64_t(E_prop) * K_sel * sizeof(int32_t), stream);
                dev->memcpy_d2h(dflash.h_cand_vals.host, dflash.d_cand_vals,
                                uint64_t(E_prop) * K_sel * sizeof(float), stream);
                dev->memcpy_d2h(dflash.h_sel_z.host, dflash.d_sel_z,
                                uint64_t(E_prop) * R_sel * sizeof(float), stream);
                sync->record_and_sync(stream);
                mtp.has_pending_commit_h2d = false;
                if (screen_draft && !head_screen.last_step_ok()) {
                    ++head_screen_fallbacks;
                    const float* d_h_prop = dflash.d_h_out + H;
                    run_proj(weights.lm_head, d_h_prop, d_logits, E_prop, V, H, /*use_pf_bufs=*/false);
                    kern::dflash2_topk_candidates(*dev, stream, d_logits, dflash.d_topk_ws,
                                                  dflash.d_cand_ids, dflash.d_cand_vals, E_prop, V,
                                                  K_sel, ds.output_multiplier,
                                                  ds.final_logit_softcapping);
                    dev->memcpy_d2h(dflash.h_cand_ids.host, dflash.d_cand_ids,
                                    uint64_t(E_prop) * K_sel * sizeof(int32_t), stream);
                    dev->memcpy_d2h(dflash.h_cand_vals.host, dflash.d_cand_vals,
                                    uint64_t(E_prop) * K_sel * sizeof(float), stream);
                    sync->record_and_sync(stream);
                }
                const DFlash2SelectorResult sres = dflash2_selector_cpu(
                    dw.pred_codebook_host, dw.succ_codebook_host,
                    static_cast<const float*>(dflash.h_sel_z.host),
                    static_cast<const int32_t*>(dflash.h_cand_ids.host),
                    static_cast<const float*>(dflash.h_cand_vals.host),
                    anchor, E_prop, K_sel, R_sel, V, draft_temp,
                    (draft_temp > 0.0f) ? &slot_rngs[b] : nullptr);
                drafts[b].assign(sres.draft_tokens.begin(), sres.draft_tokens.begin() + d_b);
                if (draft_temp > 0.0f) {
                    draft_sparse[b].assign(sres.proposals.begin(), sres.proposals.begin() + d_b);
                    if (!fast_gpu_sparse) {
                        draft_probs[b].assign(d_b, std::vector<double>(V, 0.0));
                        for (uint32_t e = 0; e < d_b; ++e) {
                            const auto& sd = draft_sparse[b][e];
                            for (size_t j = 0; j < sd.ids.size(); ++j) {
                                draft_probs[b][e][size_t(sd.ids[j])] = sd.probs[j];
                            }
                        }
                    }
                }
            }
        }
        const auto t_after_draft = DfClk::now();

        // 3. Build target verify batch: slot b verifies [batch[b].token_id, drafts[b]...].
        uint32_t M_total = 0;
        std::vector<uint32_t> win_off(B, 0);
        std::vector<uint32_t> win_len(B, 0);
        std::vector<int32_t> all_win_tokens;
        std::vector<kern::GdnVerifySpan> gdn_spans(B);
        std::vector<kern::QsaSlotSpan> qsa_spans(B);
        for (uint32_t b = 0; b < B; ++b) {
            win_off[b] = M_total;
            win_len[b] = 1u + uint32_t(drafts[b].size());
            all_win_tokens.push_back(batch[b].token_id);
            for (int32_t dt : drafts[b]) all_win_tokens.push_back(dt);
            gdn_spans[b] = kern::GdnVerifySpan{batch[b].slot, win_off[b], win_len[b], 0u};
            const uint32_t sl_id = batch[b].slot;
            kern::QsaSlotSpan qsp{};
            qsp.slot = sl_id;
            qsp.pos_start = base_pos[b];
            qsp.M = win_len[b];
            qsp.rope_delta = slot_rope_delta[sl_id];
            if (slot_open_blk_valid[sl_id]) {
                qsp.has_open_blk_pos = true;
                qsp.open_blk_pos[0] = slot_open_blk_pos[sl_id][0];
                qsp.open_blk_pos[1] = slot_open_blk_pos[sl_id][1];
                qsp.open_blk_pos[2] = slot_open_blk_pos[sl_id][2];
            }
            qsa_spans[b] = qsp;
            M_total += win_len[b];
        }

        // Append M_b tokens to target pool atomically.
        uint32_t target_appended = 0;
        for (uint32_t b = 0; b < B; ++b) {
            if (!pool->append(batch[b].slot, win_len[b])) {
                for (uint32_t r = 0; r < target_appended; ++r) {
                    pool->rollback(batch[r].slot, base_pos[r], stream);
                }
                sync->record_and_sync(stream);
                mtp.has_pending_commit_h2d = false;
                throw std::runtime_error("engine::speculative_step: KV pool capacity exceeded");
            }
            ++target_appended;
        }

        // Embed all M_total verify tokens (repeated hc times) -> d_S
        {
            float* emb_dst = static_cast<float*>(h_embd.host);
            for (uint32_t m = 0; m < M_total; ++m) {
                embed_single_to_host(all_win_tokens[m], tmp_embd_row.data());
                for (uint32_t s = 0; s < hc; ++s) {
                    std::memcpy(emb_dst + (size_t(m) * hc + s) * H, tmp_embd_row.data(),
                                size_t(H) * sizeof(float));
                }
            }
            dev->memcpy_h2d(d_S, emb_dst, uint64_t(M_total) * hcd * sizeof(float), stream);
        }

        // Snapshot PLE hashers & push verify windows
        std::vector<std::vector<int64_t>> ple_hash_snap(B);
        if (spec.ple.present) {
            const uint32_t n_heads = spec.ple.n_heads;
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t slot = batch[b].slot;
                ple_hash_snap[b] = ple_hashers[slot]->snapshot();
                for (uint32_t t = 0; t < win_len[b]; ++t) {
                    const uint32_t row = win_off[b] + t;
                    ple_hashers[slot]->push_and_rows(int64_t(all_win_tokens[row]),
                                                     ple_rows_host.data() + size_t(row) * n_heads);
                }
            }
            ngram_gather->gather(ple_rows_host.data(), M_total);
            ngram_gather->copy_h2d(*dev, d_ple_e, M_total, stream);
        }

        if (mtp.has_pending_commit_h2d) {
            if (mtp.ev_commit_h2d_done) dev->sync_event(mtp.ev_commit_h2d_done);
            mtp.has_pending_commit_h2d = false;
        }
        // Populate VerifyMetaBlock & copy once H2D
        auto* hvm = static_cast<VerifyMetaBlock*>(mtp.h_verify_meta.host);
        auto* dvm = reinterpret_cast<VerifyMetaBlock*>(mtp.d_verify_meta);
        uint32_t verify_max_nc = 0;
        for (uint32_t b = 0; b < B; ++b) {
            hvm->gdn_spans[b] = gdn_spans[b];
            hvm->ple_spans[b] = kern::PleVerifySpan{batch[b].slot, win_off[b], win_len[b], 0u};
            const uint32_t sl_id = batch[b].slot;
            const int64_t rd = slot_rope_delta[sl_id];
            kern::QsaVerifySpan vsp{};
            vsp.slot = sl_id;
            vsp.tok_off = win_off[b];
            vsp.M = win_len[b];
            vsp.open_blk_pos_valid = slot_open_blk_valid[sl_id] ? 1u : 0u;
            vsp.pos_start = base_pos[b];
            vsp.rope_delta = rd;
            vsp.open_blk_pos_t = slot_open_blk_pos[sl_id][0];
            vsp.open_blk_pos_h = slot_open_blk_pos[sl_id][1];
            vsp.open_blk_pos_w = slot_open_blk_pos[sl_id][2];
            hvm->qsa_spans[b] = vsp;
            for (uint32_t u = 0; u < win_len[b]; ++u) {
                const uint32_t m = win_off[b] + u;
                const uint64_t pos = base_pos[b] + u;
                const uint32_t nc = uint32_t((pos + 1ull) / kQsaBlockSize);
                const uint32_t tl = uint32_t((pos + 1ull) % kQsaBlockSize);
                verify_max_nc = std::max(verify_max_nc, nc);
                kern::QsaTokMeta tm{};
                tm.slot = sl_id;
                tm.slot_idx = b;
                tm.pos = pos;
                tm.n_complete = nc;
                tm.tail_len = tl;
                tm.rope_delta = rd;
                hvm->qsa_tok_meta[m] = tm;
                hvm->sample_params[m] = kern::SampleParams{};
            }
        }
        dev->memcpy_h2d(mtp.d_verify_meta, hvm, sizeof(VerifyMetaBlock), stream);
        if (fast_gpu_sparse) {
            for (uint32_t b = 0; b < B; ++b) {
                for (uint32_t i = 0; i < win_len[b]; ++i) {
                    set_dist_row(win_off[b] + i, b, drafts[b].data(), i);
                }
            }
            dev->memcpy_h2d(ddm, hdm, sizeof(SpecDistMetaBlock), stream);
        }

        const auto& sl = states->layout();
        const kern::GdnDims gdn_dims{
            uint32_t(spec.gdn_key_dim),
            uint32_t(spec.gdn_value_dim),
            spec.gdn_qk_heads,
            spec.gdn_v_heads,
            weights_gdn_v_grouped,
        };
        const uint32_t qsa_budget =
            (spec.indexer_top_k + kQsaBlockSize - 1u) / kQsaBlockSize;
        const uint32_t max_blocks_cap = uint32_t(
            std::max<uint64_t>(1ull, (cfg.max_ctx_tokens + kQsaBlockSize - 1ull) / kQsaBlockSize));

        auto run_verify_graph = [&](const MtpRuntime::MtpGraphKey& key, auto&& emit) {
            for (auto& ge : mtp.graph_cache) {
                if (ge.key == key) {
                    ge.last_used = ++mtp.graph_use_seq;
                    dev->launch_graph(ge.exec, stream);
                    return;
                }
            }
            const size_t mtp_graph_cap = hybrid.expert_cache.is_hybrid()
                ? MtpRuntime::kMaxMtpGraphCacheHybrid
                : MtpRuntime::kMaxMtpGraphCache;
            if (mtp.graph_cache.size() >= mtp_graph_cap) {
                auto victim = std::min_element(
                    mtp.graph_cache.begin(), mtp.graph_cache.end(),
                    [](const MtpRuntime::MtpGraphEntry& a, const MtpRuntime::MtpGraphEntry& b_e) {
                        return a.last_used < b_e.last_used;
                    });
                if (victim->exec) dev->destroy_graph_exec(victim->exec);
                mtp.graph_cache.erase(victim);
            }
            dev->begin_capture(stream);
            rt::GraphHandle g = nullptr;
            try {
                emit();
                g = dev->end_capture(stream);
            } catch (...) {
                try {
                    rt::GraphHandle bad = dev->end_capture(stream);
                    if (bad) dev->destroy_graph(bad);
                } catch (...) {
                }
                throw;
            }
            rt::GraphExecHandle exec = nullptr;
            try {
                exec = dev->instantiate_graph(g);
            } catch (...) {
                dev->destroy_graph(g);
                throw;
            }
            dev->destroy_graph(g);
            ++graph_capture_count;
            mtp.graph_cache.push_back({key, exec, ++mtp.graph_use_seq});
            dev->launch_graph(exec, stream);
        };

        // 4. Target verify forward pass over all spec.n_layers (M_total tokens) with Qwen4 tap.
        auto emit_verify_compute = [&](bool graph_mode, bool graph_is_sparse,
                                       uint32_t graph_bucket) {
            bool prev_ffn_fused = false;
            for (uint32_t il = 0; il < spec.n_layers; ++il) {
                const detail::LayerWeights& lw = weights.layers[il];

                if (lw.has_ple) {
                    if ((H % 32u) == 0u) {
                        const kern::GemvMultiTarget ple_tgts[2] = {
                            {lw.ple_key_bf16, {}, d_ple_key, hcd, 0u, 0u},
                            {lw.ple_val_bf16, {}, d_ple_val, H, 0u, 0u},
                        };
                        kern::gemv_multi(*dev, stream, GgmlType::BF16, ple_tgts, 2u, d_ple_e,
                                         kern::XKind::F32, M_total, H);
                    } else {
                        kern::ple_key_proj(*dev, stream, lw.ple_key_bf16, d_ple_e, d_ple_key,
                                           M_total, hc, H, H);
                        kern::ple_val_proj(*dev, stream, lw.ple_val_bf16, d_ple_e, d_ple_val,
                                           M_total, H, H);
                    }
                    kern::ple_gate(*dev, stream, d_S, d_ple_key, lw.ple_norm_query_f32,
                                   lw.ple_norm_key_f32, d_ple_val, d_ple_gv, M_total, hc, H, eps);
                    kern::rmsnorm_grouped(*dev, stream, d_ple_gv, lw.ple_norm_conv_f32,
                                          mtp.d_verify_ple_nconv, M_total, hc, H, eps);
                    kern::ple_conv_verify_spans(
                        *dev, stream, lw.ple_conv_bf16, d_ple_gv, mtp.d_verify_ple_nconv,
                        states->buffer().dev, dvm->ple_spans, states->slot_bytes(),
                        sl.ple_conv_off, d_ple_out, B, mtp.max_M_win, hc, H, spec.ple.conv_kernel,
                        spec.ple.ngram_size, sl.ple_conv_len);
                    detail::hip_add_f32(stream, d_S, d_ple_out, uint64_t(M_total) * hcd);
                }

                if (!prev_ffn_fused) {
                    kern::rmsnorm_grouped(*dev, stream, d_S, lw.hc_attn_norm_f32, d_norm_s, M_total,
                                          hc, H, eps);
                }
                kern::hc_down(*dev, stream, lw.hc_attn_down_bf16, d_norm_s, d_hc_t, M_total, hc, H,
                              hclr);
                kern::hc_mix_inject(*dev, stream, lw.hc_attn_up_bf16, lw.hc_attn_inj_bf16, d_hc_t,
                                    d_norm_s, d_mix, d_inj, M_total, hc, H, hclr);
                if ((dflash.tap_next_mask >> il) & 1ull) {
                    detail::hip_copy_tap_f32(stream, d_mix, dflash.d_tap_buf, M_total, H,
                                             dflash.n_taps,
                                             uint32_t(dflash.tap_slot_of_next_layer[il]));
                }

                if (lw.kind == LayerKind::Gdn) {
                    const uint32_t vd = uint32_t(spec.gdn_value_dim);
                    run_gdn_projs(lw, M_total, d_mix, d_gdn_qkv, d_gdn_z, d_gdn_a, d_gdn_b,
                                  /*use_pf_bufs=*/false);
                    kern::gdn_step_verify_spans(
                        *dev, stream, d_gdn_qkv, d_gdn_z, d_gdn_a, d_gdn_b, lw.ssm_conv_f32,
                        lw.ssm_a_f32, lw.ssm_dt_bias_f32, lw.ssm_norm_f32, states->buffer().dev,
                        dvm->gdn_spans, states->slot_bytes(), sl.gdn_state_off,
                        sl.mtp_gdn_state_off, sl.gdn_conv_off, lw.sub_idx,
                        mtp.gdn_scratch_for_layer(lw.sub_idx), mtp.gdn_scratch_stride, d_gdn_oraw,
                        d_gdn_o, B, M_total, mtp.max_M_win, gdn_dims, 1e-6f, eps);
                    run_proj(lw.ssm_out, d_gdn_o, d_y, M_total, H, vd, /*use_pf_bufs=*/false);
                } else {
                    float* layer_qsa_idx = mtp.qsa_idx_for_layer(lw.sub_idx, cfg.max_batch);
                    run_qsa_projs(lw, M_total, d_mix, d_qsa_qg, d_qsa_k, d_qsa_v, layer_qsa_idx,
                                  /*use_pf_bufs=*/false);
                    const kern::QsaConfig qcfg =
                        kern::QsaConfig::from_spec(spec, lw.sub_idx, cfg.kv_type);
                    const kern::QsaNormWeights qnw{
                        lw.attn_q_norm_f32, lw.attn_k_norm_f32, lw.idx_q_norm_f32,
                        lw.idx_k_norm_f32};
                    if (graph_mode) {
                        kern::qsa_forward_verify_graph(*dev, stream, qcfg, pool_view,
                                                       dvm->qsa_tok_meta, dvm->qsa_spans, B,
                                                       M_total, graph_is_sparse, graph_bucket, qnw,
                                                       d_qsa_qg, d_qsa_k, d_qsa_v, layer_qsa_idx,
                                                       d_qsa_out, d_qsa_ws, qsa_ws_bytes);
                    } else {
                        kern::qsa_forward_verify(*dev, stream, qcfg, pool_view, qsa_spans.data(), B,
                                                 qnw, d_qsa_qg, d_qsa_k, d_qsa_v, layer_qsa_idx,
                                                 d_qsa_out, d_qsa_ws, qsa_ws_bytes);
                    }
                    run_proj(lw.attn_output, d_qsa_out, d_y, M_total, H, out_k_dim,
                             /*use_pf_bufs=*/false);
                }

                kern::hc_post_rmsnorm_grouped(*dev, stream, d_S, d_inj, d_y, lw.hc_ffn_norm_f32,
                                              d_norm_s, M_total, hc, H, eps);
                kern::hc_down(*dev, stream, lw.hc_ffn_down_bf16, d_norm_s, d_hc_t, M_total, hc, H,
                              hclr);
                kern::hc_mix_inject(*dev, stream, lw.hc_ffn_up_bf16, lw.hc_ffn_inj_bf16, d_hc_t,
                                    d_norm_s, d_mix, d_inj, M_total, hc, H, hclr);
                run_moe_decode_layer(il, M_total, graph_mode);

                if (il + 1u < spec.n_layers) {
                    if (!weights.layers[il + 1u].has_ple) {
                        kern::hc_post_rmsnorm_grouped(*dev, stream, d_S, d_inj, d_y,
                                                      weights.layers[il + 1u].hc_attn_norm_f32,
                                                      d_norm_s, M_total, hc, H, eps);
                        prev_ffn_fused = true;
                    } else {
                        kern::hc_post(*dev, stream, d_S, d_inj, d_y, M_total, hc, H);
                        prev_ffn_fused = false;
                    }
                } else {
                    kern::hc_post_rmsnorm_grouped(*dev, stream, d_S, d_inj, d_y,
                                                  weights.out_hc_norm_f32, d_norm_s, M_total, hc, H,
                                                  eps);
                    prev_ffn_fused = true;
                }
            }

            kern::hc_down(*dev, stream, weights.out_hc_down_bf16, d_norm_s, d_hc_t, M_total, hc, H,
                          hclr);
            kern::hc_mix_inject(*dev, stream, weights.out_hc_up_bf16, weights.out_hc_dummy_inj_bf16,
                                d_hc_t, d_norm_s, d_mix, d_inj, M_total, hc, H, hclr);
            if (dflash.tap_final_slot >= 0) {
                detail::hip_copy_tap_f32(stream, d_mix, dflash.d_tap_buf, M_total, H, dflash.n_taps,
                                         uint32_t(dflash.tap_final_slot));
            }
            const uint32_t verify_screen_top_k = fast_gpu_greedy ? 1u : 24u;
            run_lm_head(d_mix, d_logits, M_total, screen_verify, verify_screen_top_k);
            if (fast_gpu_greedy) {
                kern::sample_argmax_fast(*dev, stream, d_logits, d_sample_ws, d_out_tokens,
                                         M_total, V);
            } else if (fast_gpu_sparse) {
                launch_sparse_dist(M_total);
            }
        };

        const bool use_doorbell = hybrid.doorbell_can_run(M_total);
        uint32_t n_hybrid_layers = 0u;
        if (use_doorbell) {
            for (uint32_t il = 0; il < spec.n_layers; ++il) {
                if (!hybrid.expert_cache.layer_all_resident(il)) ++n_hybrid_layers;
            }
        }
        if (hybrid.expert_cache.is_hybrid()) {
            hybrid.expert_cache.tick_step();
        }
        wait_pending_promote_on_stream();
        DoorbellStepGuard db_guard(*this, use_doorbell, M_total, n_hybrid_layers);
        if (cfg.use_hip_graph && (!hybrid.expert_cache.is_hybrid() || use_doorbell)) {
            const bool v_sparse = (spec.n_qsa_layers() > 0) && (verify_max_nc > qsa_budget);
            const uint32_t v_bkt =
                v_sparse ? kern::qsa_block_bucket(verify_max_nc, max_blocks_cap) : 0u;
            const MtpRuntime::MtpGraphKey vkey{3u, B, M_total, v_sparse, v_bkt, graph_sample_mode,
                                               spec.ple.present};
            run_verify_graph(vkey, [&]() { emit_verify_compute(true, v_sparse, v_bkt); });
        } else if (cfg.use_hip_graph && hybrid.expert_cache.is_hybrid() && !use_doorbell &&
                   hybrid_graph_enabled()) {
            const bool v_sparse = (spec.n_qsa_layers() > 0) && (verify_max_nc > qsa_budget);
            const uint32_t v_bkt =
                v_sparse ? kern::qsa_block_bucket(verify_max_nc, max_blocks_cap) : 0u;
            for (uint32_t il = 0; il < spec.n_layers; ++il) {
                const detail::LayerWeights& lw = weights.layers[il];
                const bool is_qsa = (lw.kind == LayerKind::Qsa);
                const bool layer_res = hybrid.expert_cache.layer_all_resident(il);
                const HybridFragKey pre_key{
                    6u, il, B, M_total, is_qsa ? v_sparse : false, is_qsa ? v_bkt : 0u, 0u,
                    lw.has_ple};
                run_hybrid_frag(pre_key, [&]() {
                    bool fused_attn_norm = false;
                    if (il > 0u) {
                        if (!lw.has_ple) {
                            kern::hc_post_rmsnorm_grouped(*dev, stream, d_S, d_inj, d_y,
                                                          lw.hc_attn_norm_f32, d_norm_s, M_total,
                                                          hc, H, eps);
                            fused_attn_norm = true;
                        } else {
                            kern::hc_post(*dev, stream, d_S, d_inj, d_y, M_total, hc, H);
                        }
                    }
                    if (lw.has_ple) {
                        if ((H % 32u) == 0u) {
                            const kern::GemvMultiTarget ple_tgts[2] = {
                                {lw.ple_key_bf16, {}, d_ple_key, hcd, 0u, 0u},
                                {lw.ple_val_bf16, {}, d_ple_val, H, 0u, 0u},
                            };
                            kern::gemv_multi(*dev, stream, GgmlType::BF16, ple_tgts, 2u, d_ple_e,
                                             kern::XKind::F32, M_total, H);
                        } else {
                            kern::ple_key_proj(*dev, stream, lw.ple_key_bf16, d_ple_e, d_ple_key,
                                               M_total, hc, H, H);
                            kern::ple_val_proj(*dev, stream, lw.ple_val_bf16, d_ple_e, d_ple_val,
                                               M_total, H, H);
                        }
                        kern::ple_gate(*dev, stream, d_S, d_ple_key, lw.ple_norm_query_f32,
                                       lw.ple_norm_key_f32, d_ple_val, d_ple_gv, M_total, hc, H,
                                       eps);
                        kern::rmsnorm_grouped(*dev, stream, d_ple_gv, lw.ple_norm_conv_f32,
                                              mtp.d_verify_ple_nconv, M_total, hc, H, eps);
                        kern::ple_conv_verify_spans(
                            *dev, stream, lw.ple_conv_bf16, d_ple_gv, mtp.d_verify_ple_nconv,
                            states->buffer().dev, dvm->ple_spans, states->slot_bytes(),
                            sl.ple_conv_off, d_ple_out, B, mtp.max_M_win, hc, H,
                            spec.ple.conv_kernel, spec.ple.ngram_size, sl.ple_conv_len);
                        detail::hip_add_f32(stream, d_S, d_ple_out, uint64_t(M_total) * hcd);
                    }
                    if (!fused_attn_norm) {
                        kern::rmsnorm_grouped(*dev, stream, d_S, lw.hc_attn_norm_f32, d_norm_s,
                                              M_total, hc, H, eps);
                    }
                    kern::hc_down(*dev, stream, lw.hc_attn_down_bf16, d_norm_s, d_hc_t, M_total, hc,
                                  H, hclr);
                    kern::hc_mix_inject(*dev, stream, lw.hc_attn_up_bf16, lw.hc_attn_inj_bf16,
                                        d_hc_t, d_norm_s, d_mix, d_inj, M_total, hc, H, hclr);
                    if ((dflash.tap_next_mask >> il) & 1ull) {
                        detail::hip_copy_tap_f32(stream, d_mix, dflash.d_tap_buf, M_total, H,
                                                 dflash.n_taps,
                                                 uint32_t(dflash.tap_slot_of_next_layer[il]));
                    }
                    if (lw.kind == LayerKind::Gdn) {
                        const uint32_t vd = uint32_t(spec.gdn_value_dim);
                        run_gdn_projs(lw, M_total, d_mix, d_gdn_qkv, d_gdn_z, d_gdn_a, d_gdn_b,
                                      /*use_pf_bufs=*/false);
                        kern::gdn_step_verify_spans(
                            *dev, stream, d_gdn_qkv, d_gdn_z, d_gdn_a, d_gdn_b, lw.ssm_conv_f32,
                            lw.ssm_a_f32, lw.ssm_dt_bias_f32, lw.ssm_norm_f32, states->buffer().dev,
                            dvm->gdn_spans, states->slot_bytes(), sl.gdn_state_off,
                            sl.mtp_gdn_state_off, sl.gdn_conv_off, lw.sub_idx,
                            mtp.gdn_scratch_for_layer(lw.sub_idx), mtp.gdn_scratch_stride,
                            d_gdn_oraw, d_gdn_o, B, M_total, mtp.max_M_win, gdn_dims, 1e-6f, eps);
                        run_proj(lw.ssm_out, d_gdn_o, d_y, M_total, H, vd, /*use_pf_bufs=*/false);
                    } else {
                        float* layer_qsa_idx = mtp.qsa_idx_for_layer(lw.sub_idx, cfg.max_batch);
                        run_qsa_projs(lw, M_total, d_mix, d_qsa_qg, d_qsa_k, d_qsa_v, layer_qsa_idx,
                                      /*use_pf_bufs=*/false);
                        const kern::QsaConfig qcfg =
                            kern::QsaConfig::from_spec(spec, lw.sub_idx, cfg.kv_type);
                        const kern::QsaNormWeights qnw{
                            lw.attn_q_norm_f32, lw.attn_k_norm_f32, lw.idx_q_norm_f32,
                            lw.idx_k_norm_f32};
                        kern::qsa_forward_verify_graph(*dev, stream, qcfg, pool_view,
                                                       dvm->qsa_tok_meta, dvm->qsa_spans, B,
                                                       M_total, v_sparse, v_bkt, qnw, d_qsa_qg,
                                                       d_qsa_k, d_qsa_v, layer_qsa_idx, d_qsa_out,
                                                       d_qsa_ws, qsa_ws_bytes);
                        run_proj(lw.attn_output, d_qsa_out, d_y, M_total, H, out_k_dim,
                                 /*use_pf_bufs=*/false);
                    }
                    kern::hc_post_rmsnorm_grouped(*dev, stream, d_S, d_inj, d_y,
                                                  lw.hc_ffn_norm_f32, d_norm_s, M_total, hc, H,
                                                  eps);
                    kern::hc_down(*dev, stream, lw.hc_ffn_down_bf16, d_norm_s, d_hc_t, M_total, hc,
                                  H, hclr);
                    kern::hc_mix_inject(*dev, stream, lw.hc_ffn_up_bf16, lw.hc_ffn_inj_bf16,
                                        d_hc_t, d_norm_s, d_mix, d_inj, M_total, hc, H, hclr);
                    if (layer_res) {
                        if (lw.has_fitq_experts) {
                            kern::router_topk_ws(*dev, stream, lw.router_bf16, d_mix,
                                                 d_router_logits, d_moe_ids, d_moe_weights, M_total,
                                                 E, H, k);
                            run_fitq_moe_and_shexp(il, lw.moe_slots_dev, d_moe_ids, d_moe_weights,
                                                   d_mix, d_y, d_moe_ws, M_total,
                                                   /*run_shared=*/true, /*use_pf_bufs=*/false);
                        } else {
                            kern::router_logits(*dev, stream, lw.router_bf16, d_mix, d_router_logits,
                                                M_total, E, H);
                            kern::moe_block_from_logits_split(
                                *dev, stream, lw.expert_type, lw.expert_down_type, lw.shared_type,
                                lw.shared_down_type, lw.moe_slots_dev, d_router_logits, d_moe_ids,
                                d_moe_weights, d_mix, lw.shared_gate_bf16, d_y, d_moe_ws, M_total,
                                E, k, H, F, weights.expert_metas[il].side_block_k);
                        }
                    } else {
                        kern::router_logits(*dev, stream, lw.router_bf16, d_mix, d_router_logits,
                                            M_total, E, H);
                        kern::router_select(*dev, stream, d_router_logits, d_moe_ids, d_moe_weights,
                                            M_total, E, k);
                    }
                });
                if (!layer_res) {
                    const HybridFragKey moe_key{4u, il, B, M_total, false, 0u, 0u, false};
                    run_hybrid_moe_post_router(il, M_total, &moe_key);
                }
            }
            const HybridFragKey tail_key{7u, 0u, B, M_total, false, 0u, graph_sample_mode, false};
            run_hybrid_frag(tail_key, [&]() {
                kern::hc_post_rmsnorm_grouped(*dev, stream, d_S, d_inj, d_y,
                                              weights.out_hc_norm_f32, d_norm_s, M_total, hc, H,
                                              eps);
                kern::hc_down(*dev, stream, weights.out_hc_down_bf16, d_norm_s, d_hc_t, M_total, hc,
                              H, hclr);
                kern::hc_mix_inject(*dev, stream, weights.out_hc_up_bf16,
                                    weights.out_hc_dummy_inj_bf16, d_hc_t, d_norm_s, d_mix, d_inj,
                                    M_total, hc, H, hclr);
                if (dflash.tap_final_slot >= 0) {
                    detail::hip_copy_tap_f32(stream, d_mix, dflash.d_tap_buf, M_total, H,
                                             dflash.n_taps, uint32_t(dflash.tap_final_slot));
                }
                run_lm_head(d_mix, d_logits, M_total, screen_verify, fast_gpu_greedy ? 1u : 24u);
                if (fast_gpu_greedy) {
                    kern::sample_argmax_fast(*dev, stream, d_logits, d_sample_ws, d_out_tokens,
                                             M_total, V);
                } else if (fast_gpu_sparse) {
                    launch_sparse_dist(M_total);
                }
            });
        } else {
            emit_verify_compute(false, false, 0u);
        }

        // 5. Lossless accept / reject.
        std::vector<uint32_t> commit_c(B, 1u);
        if (fast_gpu_greedy) {
            auto* target_toks = static_cast<int32_t*>(h_out_tokens.host);
            dev->memcpy_d2h(target_toks, d_out_tokens, uint64_t(M_total) * sizeof(int32_t),
                            stream);
            sync->record_and_sync(stream);
            mtp.has_pending_commit_h2d = false;
            if (screen_verify && !head_screen.last_step_ok()) {
                ++head_screen_fallbacks;
                run_proj(weights.lm_head, d_mix, d_logits, M_total, V, H, /*use_pf_bufs=*/false);
                kern::sample_argmax_fast(*dev, stream, d_logits, d_sample_ws, d_out_tokens,
                                         M_total, V);
                dev->memcpy_d2h(target_toks, d_out_tokens,
                                uint64_t(M_total) * sizeof(int32_t), stream);
                sync->record_and_sync(stream);
            }
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t d = uint32_t(drafts[b].size());
                uint32_t acc = 0;
                for (uint32_t i = 0; i < d; ++i) {
                    if (drafts[b][i] == target_toks[win_off[b] + i]) ++acc;
                    else break;
                }
                const int32_t bonus = target_toks[win_off[b] + acc];
                auto& res = out.results[b];
                res.drafted = d;
                res.accepted = acc;
                res.emitted.reserve(acc + 1u);
                for (uint32_t i = 0; i < acc; ++i) res.emitted.push_back(drafts[b][i]);
                res.emitted.push_back(bonus);
                commit_c[b] = acc + 1u;
            }
        } else if (fast_gpu_sparse) {
            fetch_sparse_dist(M_total);
            if (screen_verify && !head_screen.last_step_ok()) {
                ++head_screen_fallbacks;
                run_proj(weights.lm_head, d_mix, d_logits, M_total, V, H, /*use_pf_bufs=*/false);
                launch_sparse_dist(M_total);
                fetch_sparse_dist(M_total);
            }
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t d = uint32_t(drafts[b].size());
                auto& res = out.results[b];
                res.drafted = d;
                res.emitted.reserve(d + 1u);
                uint32_t acc = 0;
                if (batch[b].sample.temperature <= 0.0f) {
                    int32_t bonus = 0;
                    bool rejected = false;
                    for (uint32_t i = 0; i < d; ++i) {
                        const int32_t target = dist_header(win_off[b] + i).argmax;
                        if (drafts[b][i] != target) {
                            bonus = target;
                            rejected = true;
                            break;
                        }
                        ++acc;
                    }
                    if (!rejected) bonus = dist_header(win_off[b] + d).argmax;
                    for (uint32_t i = 0; i < acc; ++i) res.emitted.push_back(drafts[b][i]);
                    res.emitted.push_back(bonus);
                } else {
                    bool rejected = false;
                    for (uint32_t i = 0; i < d; ++i) {
                        const spec::SparseDist p = dist_row(M_total, win_off[b] + i, b);
                        const spec::RejectionResult rr = spec::rejection_step_sparse(
                            p, draft_sparse[b][i], drafts[b][i], slot_rngs[b]);
                        if (!rr.accepted) {
                            res.emitted.push_back(rr.correction);
                            rejected = true;
                            break;
                        }
                        res.emitted.push_back(drafts[b][i]);
                        ++acc;
                    }
                    if (!rejected) {
                        const spec::SparseDist p_last = dist_row(M_total, win_off[b] + d, b);
                        res.emitted.push_back(spec::sample_categorical_sparse(p_last, slot_rngs[b]));
                    }
                }
                res.accepted = acc;
                commit_c[b] = acc + 1u;
            }
        } else {
            std::vector<float> vlogits(size_t(M_total) * V);
            dev->memcpy_d2h(vlogits.data(), d_logits, uint64_t(M_total) * V * sizeof(float),
                            stream);
            sync->record_and_sync(stream);
            mtp.has_pending_commit_h2d = false;
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t d = uint32_t(drafts[b].size());
                const uint32_t Mb = win_len[b];
                auto& res = out.results[b];
                res.drafted = d;
                if (return_logits) {
                    const float* base_l = vlogits.data() + size_t(win_off[b]) * V;
                    res.target_logits.assign(base_l, base_l + size_t(Mb) * V);
                }
                int32_t* seen_ptr = host_seen[b].empty() ? nullptr : host_seen[b].data();
                if (batch[b].sample.temperature <= 0.0f) {
                    const float pp = batch[b].sample.presence_penalty;
                    auto host_argmax = [&](uint32_t row) -> int32_t {
                        const float* lrow = vlogits.data() + size_t(row) * V;
                        float lmax = -3.0e38f;
                        int32_t best = 0;
                        for (uint32_t i = 0; i < V; ++i) {
                            float v = lrow[i];
                            if (pp != 0.0f && seen_ptr && seen_ptr[i] > 0) v -= pp;
                            if (v > lmax) {
                                lmax = v;
                                best = int32_t(i);
                            }
                        }
                        return best;
                    };
                    uint32_t acc = 0;
                    int32_t bonus = 0;
                    bool rejected = false;
                    for (uint32_t i = 0; i < d; ++i) {
                        const int32_t target = host_argmax(win_off[b] + i);
                        if (drafts[b][i] == target) {
                            ++acc;
                            if (batch[b].update_seen && seen_ptr && target >= 0 &&
                                uint32_t(target) < V) {
                                seen_ptr[size_t(target)] += 1;
                            }
                        } else {
                            bonus = target;
                            rejected = true;
                            break;
                        }
                    }
                    if (!rejected) bonus = host_argmax(win_off[b] + d);
                    res.accepted = acc;
                    res.emitted.reserve(acc + 1u);
                    for (uint32_t i = 0; i < acc; ++i) res.emitted.push_back(drafts[b][i]);
                    res.emitted.push_back(bonus);
                    commit_c[b] = acc + 1u;
                } else {
                    uint32_t acc = 0;
                    bool rejected = false;
                    res.emitted.reserve(d + 1u);
                    for (uint32_t i = 0; i < d; ++i) {
                        const float* lrow = vlogits.data() + size_t(win_off[b] + i) * V;
                        std::vector<double> p =
                            spec::filtered_probs(lrow, seen_ptr, V, batch[b].sample);
                        const spec::RejectionResult rr =
                            spec::rejection_step(p, draft_probs[b][i], drafts[b][i], slot_rngs[b]);
                        if (!rr.accepted) {
                            res.emitted.push_back(rr.correction);
                            rejected = true;
                            break;
                        }
                        res.emitted.push_back(drafts[b][i]);
                        ++acc;
                        if (batch[b].update_seen && seen_ptr && drafts[b][i] >= 0 &&
                            uint32_t(drafts[b][i]) < V) {
                            seen_ptr[size_t(drafts[b][i])] += 1;
                        }
                    }
                    if (!rejected) {
                        const float* lrow = vlogits.data() + size_t(win_off[b] + d) * V;
                        std::vector<double> p_last =
                            spec::filtered_probs(lrow, seen_ptr, V, batch[b].sample);
                        res.emitted.push_back(spec::sample_categorical(p_last, slot_rngs[b]));
                    }
                    res.accepted = acc;
                    commit_c[b] = acc + 1u;
                }
            }
        }
        db_guard.finish();
        const auto t_after_verify = DfClk::now();

        // 6. Commit & rollback target state (bit-exact) + append commit_c rows to draft KV ring.
        if (spec.n_gdn_layers() > 0) {
            for (uint32_t b = 0; b < B; ++b) {
                gdn_spans[b].accept_c = commit_c[b];
                hvm->gdn_spans[b].accept_c = commit_c[b];
            }
            dev->memcpy_h2d(dvm->gdn_spans, hvm->gdn_spans,
                            uint64_t(B) * sizeof(kern::GdnVerifySpan), stream);
            auto emit_gdn_commit = [&]() {
                for (uint32_t il = 0; il < spec.n_layers; ++il) {
                    const detail::LayerWeights& lw = weights.layers[il];
                    if (lw.kind != LayerKind::Gdn) continue;
                    kern::gdn_commit_spans(*dev, stream, mtp.gdn_scratch_for_layer(lw.sub_idx),
                                           mtp.gdn_scratch_stride, states->buffer().dev,
                                           dvm->gdn_spans, states->slot_bytes(), sl.gdn_state_off,
                                           sl.mtp_gdn_state_off, sl.gdn_conv_off, lw.sub_idx, B,
                                           mtp.max_M_win, gdn_dims);
                }
            };
            if (cfg.use_hip_graph &&
                (!hybrid.expert_cache.is_hybrid() || hybrid_graph_enabled())) {
                const MtpRuntime::MtpGraphKey ckey{2u, B, B, false, 0u, MtpRuntime::kSampleHost,
                                                   false};
                run_verify_graph(ckey, emit_gdn_commit);
            } else {
                emit_gdn_commit();
            }
        }

        // QSA rollback for any slot with partial accept
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t slot = batch[b].slot;
            if (commit_c[b] < win_len[b]) {
                const uint64_t new_pos = base_pos[b] + commit_c[b];
                pool->rollback(slot, new_pos, stream);
                for (uint32_t il = 0; il < spec.n_layers; ++il) {
                    const detail::LayerWeights& lw = weights.layers[il];
                    if (lw.kind != LayerKind::Qsa) continue;
                    const kern::QsaConfig qcfg =
                        kern::QsaConfig::from_spec(spec, lw.sub_idx, cfg.kv_type);
                    const float* spec_idx_slot =
                        mtp.qsa_idx_for_layer(lw.sub_idx, cfg.max_batch) +
                        size_t(win_off[b]) * mtp.qsa_idx_row_dim;
                    kern::qsa_rollback_layer_state(*dev, stream, qcfg, pool_view, slot,
                                                   base_pos[b], new_pos, spec_idx_slot, win_len[b]);
                }
            }
        }

        // PLE commit (restore+replay CPU hasher on partial accept, advance GPU conv state by c_b)
        if (spec.ple.present) {
            std::vector<int64_t> dummy_rows(spec.ple.n_heads);
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t slot = batch[b].slot;
                if (commit_c[b] < win_len[b]) {
                    ple_hashers[slot]->restore(ple_hash_snap[b]);
                    for (uint32_t t = 0; t < commit_c[b]; ++t) {
                        ple_hashers[slot]->push_and_rows(
                            int64_t(all_win_tokens[win_off[b] + t]), dummy_rows.data());
                    }
                }
                kern::ple_conv_state_advance(
                    *dev, stream, mtp.d_verify_ple_nconv + size_t(win_off[b]) * hcd,
                    states->section_ptr(slot, sl.ple_conv_off), commit_c[b], hc, H,
                    sl.ple_conv_len);
            }
        }

        // Update d_slot_seen for all emitted tokens across slots with update_seen == true
        {
            auto* s_slots = static_cast<uint32_t*>(mtp.h_seen_slots.host);
            auto* s_toks = static_cast<int32_t*>(mtp.h_seen_tokens.host);
            uint32_t cnt = 0u;
            for (uint32_t b = 0; b < B; ++b) {
                if (!batch[b].update_seen) continue;
                for (int32_t tok : out.results[b].emitted) {
                    s_slots[cnt] = batch[b].slot;
                    s_toks[cnt] = tok;
                    ++cnt;
                }
            }
            if (cnt > 0u) {
                dev->memcpy_h2d(mtp.d_seen_slots, s_slots, uint64_t(cnt) * sizeof(uint32_t),
                                stream);
                dev->memcpy_h2d(mtp.d_seen_tokens, s_toks, uint64_t(cnt) * sizeof(int32_t),
                                stream);
                detail::hip_increment_seen_list_i32(stream, d_slot_seen, mtp.d_seen_slots,
                                                    mtp.d_seen_tokens, cnt, V);
            }
        }
        if (mtp.ev_commit_h2d_done) {
            dev->record_event(mtp.ev_commit_h2d_done, stream);
            mtp.has_pending_commit_h2d = true;
        }

        // Post-verify DFlash2 draft KV ring commit: append first commit_c[b] tapped rows per slot.
        // Zero draft KV rollback needed because self-block K/V were never cached!
        {
            const uint32_t tap_stride = dflash.n_taps * H;
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t slot = batch[b].slot;
                dflash2_materialize_ctx_kv(slot,
                                           dflash.d_tap_buf + uint64_t(win_off[b]) * tap_stride,
                                           commit_c[b], base_pos[b], slot_rope_delta[slot],
                                           /*use_pf_bufs=*/false);
                slot_steps[slot] += commit_c[b];
                if ((base_pos[b] + commit_c[b]) / kQsaBlockSize > base_pos[b] / kQsaBlockSize) {
                    slot_open_blk_valid[slot] = 0u;
                }
                for (uint32_t t = 0; t < commit_c[b]; ++t) {
                    record_slot_token(slot, all_win_tokens[win_off[b] + t]);
                }
            }
        }
        const auto t_round1 = DfClk::now();

        // 7. Update telemetry & self-calibrating adaptive verify_B controller.
        const double draft_ms = std::chrono::duration<double, std::milli>(t_after_draft - t_round0).count();
        const double verify_ms = std::chrono::duration<double, std::milli>(t_after_verify - t_after_draft).count();
        const double commit_ms = std::chrono::duration<double, std::milli>(t_round1 - t_after_verify).count();
        const double round_ms = draft_ms + verify_ms + commit_ms;

        spec_stats.rounds += B;
        spec_stats.draft_ms += draft_ms;
        spec_stats.verify_ms += verify_ms;
        spec_stats.commit_ms += commit_ms;
        uint32_t max_win_this_round = 1u;
        for (uint32_t b = 0; b < B; ++b) {
            spec_stats.drafted_tokens += out.results[b].drafted;
            spec_stats.accepted_tokens += out.results[b].accepted;
            spec_stats.emitted_tokens += uint64_t(out.results[b].emitted.size());
            max_win_this_round = std::max(max_win_this_round, win_len[b]);
        }
        spec_stats.last_verify_B = max_win_this_round;

        if (cfg.dflash2_adaptive && !any_override && !return_logits) {
            const bool steady = (graph_capture_count == captures_before);
            bool uniform_w = true;
            for (uint32_t b = 1; b < B; ++b) {
                if (win_len[b] != win_len[0]) uniform_w = false;
            }
            const int wi_obs = uniform_w ? DFlash2Runtime::width_index(win_len[0]) : -1;
            if (steady && wi_obs >= 0) {
                const double ms_per_slot = round_ms / double(B);
                auto& cnt = dflash.round_n[bi_cost][wi_obs];
                auto& ema_ms = dflash.round_ms_ema[bi_cost][wi_obs];
                if (cnt == 0u) {
                    ema_ms = ms_per_slot;
                    ++cnt;
                } else if (cnt == 1u) {
                    if (ema_ms > 2.2 * ms_per_slot) {
                        // Sample 0 was a cold spike (e.g. PLE page fault); adopt the clean sample.
                        ema_ms = ms_per_slot;
                    } else if (ms_per_slot <= 2.2 * ema_ms) {
                        ema_ms = 0.5 * ema_ms + 0.5 * ms_per_slot;
                    }
                    ++cnt;
                } else if (ms_per_slot <= 2.2 * ema_ms) {
                    // Reject extreme spike rounds (>2.2x EMA) from cold PLE faults / OS preemption.
                    ema_ms = 0.8 * ema_ms + 0.2 * ms_per_slot;
                    ++cnt;
                }
                if (win_len[0] == 1u) dflash.rounds_since_reprobe[bi_cost] = 0u;
                else ++dflash.rounds_since_reprobe[bi_cost];
            }
            ++dflash.total_adaptive_rounds;

            const bool cal_now = bucket_calibrated(bi_cost);
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t slot = batch[b].slot;
                const uint32_t d = out.results[b].drafted;
                const uint32_t acc = out.results[b].accepted;
                if (d == 0u) {
                    ++dflash.slot_skip_rounds[slot];
                } else {
                    dflash.slot_skip_rounds[slot] = 0u;
                    const float trials = float(std::min<uint32_t>(acc + 1u, d));
                    dflash.slot_acc_ema[slot] = 0.85f * dflash.slot_acc_ema[slot] + float(acc);
                    dflash.slot_draft_ema[slot] = 0.85f * dflash.slot_draft_ema[slot] + trials;
                }
                if (cal_now) {
                    const double q_hat = std::clamp(
                        double(dflash.slot_acc_ema[slot]) /
                            std::max(1e-6, double(dflash.slot_draft_ema[slot])),
                        0.0, 0.995);
                    const int wi1 = DFlash2Runtime::width_index(1u);
                    const double t1 = std::max(1e-4, dflash.round_ms_ema[bi_cost][wi1]);
                    uint32_t best_w = 1u;
                    double best_tps = 1.0 / t1;
                    for (uint32_t w : active_widths) {
                        if (w <= 1u) continue;
                        const int wi = DFlash2Runtime::width_index(w);
                        double tw = 0.0;
                        if (wi >= 0 && dflash.round_n[bi_cost][wi] > 0u) {
                            tw = dflash.round_ms_ema[bi_cost][wi];
                        } else {
                            // Piecewise-linear interpolation between nearest measured widths
                            // (e.g. {1, 4} for B=2 and {4, 8} for B=6) preserving B=4 concavity.
                            uint32_t w_lo = 1u;
                            double t_lo = t1;
                            uint32_t w_hi = active_widths.back();
                            const int wimax = DFlash2Runtime::width_index(w_hi);
                            double t_hi = (wimax >= 0 && dflash.round_n[bi_cost][wimax] > 0u)
                                              ? std::max(t1, dflash.round_ms_ema[bi_cost][wimax])
                                              : t1;
                            for (uint32_t mw : active_widths) {
                                const int mwi = DFlash2Runtime::width_index(mw);
                                if (mwi < 0 || dflash.round_n[bi_cost][mwi] == 0u) continue;
                                const double tm = std::max(1e-4, dflash.round_ms_ema[bi_cost][mwi]);
                                if (mw < w && mw >= w_lo) {
                                    w_lo = mw;
                                    t_lo = tm;
                                } else if (mw > w && mw <= w_hi) {
                                    w_hi = mw;
                                    t_hi = tm;
                                }
                            }
                            const double span = std::max(1.0, double(w_hi - w_lo));
                            tw = t_lo + (t_hi - t_lo) * (double(w - w_lo) / span);
                        }
                        tw = std::max(1e-4, tw);
                        const double e_tok = (q_hat >= 0.994)
                                                 ? double(w)
                                                 : (1.0 - std::pow(q_hat, double(w))) / (1.0 - q_hat);
                        const double tps = e_tok / tw;
                        if (tps > best_tps * 1.02) {
                            best_tps = tps;
                            best_w = w;
                        }
                    }
                    dflash.slot_cur_verify_B[slot] = best_w;
                    if (best_w == 1u && d > 0u) {
                        dflash.slot_skip_limit[slot] =
                            std::min<uint32_t>(48u, dflash.slot_skip_limit[slot] * 2u);
                    } else if (best_w > 1u) {
                        dflash.slot_skip_limit[slot] = 12u;
                    }
                }
            }
        }

        return out;
    }

    SpecStepOutput speculative_step(const std::vector<SpecSlotReq>& batch, bool return_logits) {
        release_prefill_scratch_if_elastic();
        if (dflash.enabled) {
            return speculative_step_dflash2(batch, return_logits);
        }
        if (!mtp.enabled) {
            throw std::runtime_error("engine::speculative_step: neither MTP nor DFlash2 is enabled");
        }
        const uint32_t B = uint32_t(batch.size());
        if (B == 0 || B > mtp.max_verify_slots) {
            throw std::runtime_error("engine::speculative_step: invalid batch size " +
                                     std::to_string(B));
        }

        const uint32_t H = spec.hidden;
        const uint32_t hc = spec.hc_streams;
        const uint32_t hcd = uint32_t(spec.hc_dim);
        const uint32_t hclr = spec.hc_low_rank;
        const uint32_t E = spec.n_experts;
        const uint32_t k = spec.n_experts_used;
        const uint32_t F = spec.f_expert;
        const uint32_t V = spec.vocab;
        const float eps = spec.rms_eps;

        // 1. Validate slots, tokens, pool sync, and determine per-slot draft depth d_b.
        static const bool mtp_prof = []() {
            const char* e = std::getenv("EMBER_PROFILE_MTP");
            return e && e[0] != '\0' && std::strcmp(e, "0") != 0;
        }();
        using MtpClk = std::chrono::steady_clock;
        const bool measure_round = mtp_prof || (cfg.mtp_adaptive && !return_logits);
        const auto mtp_t0 = measure_round ? MtpClk::now() : MtpClk::time_point{};
        const uint64_t captures_before = graph_capture_count;
        MtpClk::time_point mtp_t_draft{}, mtp_t_verify{}, mtp_t_commit{}, mtp_t_ext{};
        MtpClk::time_point mtp_t_vembed{}, mtp_t_vple{}, mtp_t_vlaunch{};
        const uint32_t bi_cost = MtpRuntime::cost_bucket(B);
        bool any_override = false;
        for (uint32_t b = 0; b < B; ++b) {
            if (batch[b].draft_override >= 0) any_override = true;
        }
        // Self-calibrating cost probe: measure steady d=0..min(2, max_draft) (2 steady
        // post-capture samples each, ~6 rounds once per engine) so the adaptive controller
        // knows the true concave hardware cost curve (fixed MTP activation step + marginal
        // per-draft slope) on whatever GPU/CPU/RAM/quant is running (zero magic constants).
        int32_t cal_probe_d = -1;
        const uint32_t cal_max_d = std::min<uint32_t>(2u, cfg.mtp_max_draft);
        constexpr uint32_t kCalSamples = 2u;
        // True once this concurrency bucket has measured d = 0..cal_max_d: from then on the
        // E[tok(d, q)] / measured_ms[bi_cost][d] objective alone picks d (no fixed B caps).
        auto bucket_calibrated = [&](uint32_t bi) {
            for (uint32_t cd = 0u; cd <= cal_max_d; ++cd) {
                if (mtp.round_n[bi][cd] < kCalSamples) return false;
            }
            return true;
        };
        const bool cost_calibrated = bucket_calibrated(bi_cost);
        if (cfg.mtp_adaptive && !any_override && !return_logits && mtp.total_adaptive_rounds >= 1u) {
            for (uint32_t cd = 0u; cd <= cal_max_d; ++cd) {
                if (mtp.round_n[bi_cost][cd] < kCalSamples) {
                    cal_probe_d = int32_t(cd);
                    break;
                }
            }
            if (cal_probe_d < 0 && hybrid.expert_cache.is_hybrid() &&
                mtp.rounds_since_base_reprobe[bi_cost] >= 96u) {
                cal_probe_d = 0;
            }
        }

        std::vector<uint8_t> seen_slot(cfg.max_slots, 0);
        std::vector<uint64_t> base_pos(B, 0);
        std::vector<uint32_t> draft_d(B, 0);
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t slot = batch[b].slot;
            if (slot >= cfg.max_slots) {
                throw std::runtime_error("engine::speculative_step: bad slot " +
                                         std::to_string(slot));
            }
            if (seen_slot[slot]) {
                throw std::runtime_error("engine::speculative_step: duplicate slot " +
                                         std::to_string(slot));
            }
            seen_slot[slot] = 1;
            if (batch[b].token_id < 0 || uint32_t(batch[b].token_id) >= V) {
                throw std::runtime_error("engine::speculative_step: token_id out of range");
            }
            const uint64_t p_trunk = pool->pos(slot);
            const uint64_t p_mtp = mtp.pool->pos(slot);
            if (p_trunk != p_mtp) {
                throw std::runtime_error(
                    "engine::speculative_step: MTP pool pos (" + std::to_string(p_mtp) +
                    ") != trunk pool pos (" + std::to_string(p_trunk) + ") on slot " +
                    std::to_string(slot));
            }
            if (p_trunk >= cfg.max_ctx_tokens) {
                throw std::runtime_error("engine::speculative_step: slot at max_ctx_tokens");
            }
            base_pos[b] = p_trunk;

            uint32_t d = cfg.mtp_max_draft;
            if (batch[b].draft_override >= 0) {
                d = std::min<uint32_t>(uint32_t(batch[b].draft_override), cfg.mtp_max_draft);
            } else if (cal_probe_d >= 0) {
                d = std::min<uint32_t>(uint32_t(cal_probe_d), cfg.mtp_max_draft);
            } else if (cfg.mtp_adaptive) {
                d = mtp.slot_cur_draft[slot];
                if (!cost_calibrated) {
                    // Safe warmup caps until this B bucket has its own measured cost curve.
                    if (B >= 3u && mtp.slot_ema[slot] < 0.88f) {
                        d = std::min<uint32_t>(d, 1u);
                    } else if (B == 2u) {
                        d = std::min<uint32_t>(d, 2u);
                    }
                }
                if (d == 0u && mtp.slot_skip_rounds[slot] >= mtp.slot_skip_limit[slot]) {
                    d = std::min<uint32_t>(1u, cfg.mtp_max_draft); // exponential-backoff recovery probe
                }
            }
            const uint64_t rem_ctx = cfg.max_ctx_tokens - p_trunk - 1ull;
            if (uint64_t(d) > rem_ctx) d = uint32_t(rem_ctx);
            draft_d[b] = d;
        }

        // Clamp draft_d round-robin so sum(1 + d_b) <= cfg.max_batch.
        uint32_t sum_M = B;
        for (uint32_t b = 0; b < B; ++b) sum_M += draft_d[b];
        while (sum_M > cfg.max_batch) {
            bool reduced = false;
            for (int32_t b = int32_t(B) - 1; b >= 0 && sum_M > cfg.max_batch; --b) {
                if (draft_d[size_t(b)] > 0) {
                    --draft_d[size_t(b)];
                    --sum_M;
                    reduced = true;
                }
            }
            if (!reduced) break;
        }

        auto embed_single_to_host = [&](int32_t tok, float* dst) {
            dequant_loaded_embd_row(weights, H, tok, dst);
        };

        const detail::MtpWeights& mw = weights.mtp;
        const detail::LayerWeights& ml = mw.layer;
        const kern::QsaConfig mtp_qcfg = kern::QsaConfig::from_spec(mtp.mtp_spec, 0u, cfg.kv_type);
        const kern::QsaNormWeights mtp_qnw{
            ml.attn_q_norm_f32,
            ml.attn_k_norm_f32,
            ml.idx_q_norm_f32,
            ml.idx_k_norm_f32,
        };
        const uint32_t out_k_dim = spec.qsa_heads * spec.qsa_head_dim_v;

        // Helper: look up or capture & instantiate an MTP HIP graph on `stream`.
        auto run_mtp_graph = [&](const MtpRuntime::MtpGraphKey& key, auto&& emit_fn) {
            rt::GraphExecHandle exec = nullptr;
            for (auto& e : mtp.graph_cache) {
                if (e.key == key) {
                    e.last_used = ++mtp.graph_use_seq;
                    exec = e.exec;
                    break;
                }
            }
            if (exec == nullptr) {
                rt::GraphHandle g = nullptr;
                bool capturing = false;
                try {
                    dev->begin_capture(stream);
                    capturing = true;
                    emit_fn();
                    g = dev->end_capture(stream);
                    capturing = false;
                    exec = dev->instantiate_graph(g);
                    ++graph_capture_count;
                    dev->destroy_graph(g);
                    g = nullptr;
                } catch (...) {
                    if (capturing) {
                        try {
                            rt::GraphHandle aborted = dev->end_capture(stream);
                            if (aborted) dev->destroy_graph(aborted);
                        } catch (...) {
                        }
                    }
                    if (g) {
                        try {
                            dev->destroy_graph(g);
                        } catch (...) {
                        }
                    }
                    throw;
                }
                const size_t mtp_graph_cap = hybrid.expert_cache.is_hybrid()
                    ? MtpRuntime::kMaxMtpGraphCacheHybrid
                    : MtpRuntime::kMaxMtpGraphCache;
                if (mtp.graph_cache.size() >= mtp_graph_cap) {
                    size_t victim = 0;
                    for (size_t i = 1; i < mtp.graph_cache.size(); ++i) {
                        if (mtp.graph_cache[i].last_used < mtp.graph_cache[victim].last_used) {
                            victim = i;
                        }
                    }
                    if (mtp.graph_cache[victim].exec) {
                        dev->destroy_graph_exec(mtp.graph_cache[victim].exec);
                    }
                    mtp.graph_cache.erase(mtp.graph_cache.begin() + ptrdiff_t(victim));
                }
                mtp.graph_cache.push_back(
                    MtpRuntime::MtpGraphEntry{key, exec, ++mtp.graph_use_seq});
            }
            dev->launch_graph(exec, stream);
        };

        const uint32_t qsa_budget =
            (spec.indexer_top_k + kQsaBlockSize - 1u) / kQsaBlockSize;
        const uint32_t max_blocks_cap =
            uint32_t((cfg.max_ctx_tokens + kQsaBlockSize - 1ull) / kQsaBlockSize);

        // Determine if we can use the zero-D2H-logits GPU greedy path.
        bool any_sampled = false;
        bool any_presence = false;
        for (uint32_t b = 0; b < B; ++b) {
            if (batch[b].sample.temperature > 0.0f) any_sampled = true;
            if (batch[b].sample.presence_penalty != 0.0f) any_presence = true;
        }
        const bool fast_gpu_greedy = !any_sampled && !any_presence && !return_logits;
        const char* sparse_env = std::getenv("EMBER_SPEC_SPARSE");
        const bool sparse_env_on = !(sparse_env && std::strcmp(sparse_env, "0") == 0);
        const bool fast_gpu_sparse = !fast_gpu_greedy && !return_logits && sparse_env_on;
        bool screen_mtp = head_screen.enabled && !return_logits && (fast_gpu_greedy || fast_gpu_sparse);
        if (screen_mtp && !fast_gpu_greedy) {
            for (uint32_t b = 0; b < B; ++b) {
                if (!sample_allows_head_screen(batch[b].sample, 24u)) {
                    screen_mtp = false;
                    break;
                }
            }
        }
        const uint8_t graph_sample_mode =
            uint8_t((fast_gpu_greedy ? MtpRuntime::kSampleGreedy
                                     : (fast_gpu_sparse ? MtpRuntime::kSampleSparse
                                                        : MtpRuntime::kSampleHost)) |
                    (screen_mtp ? 0x10u : 0u));

        // MTP draft-vocab cap: draft steps evaluate only LM-head rows [0, Vd) (the low,
        // frequent token ids of a BPE vocabulary), cutting draft head bandwidth ~V/Vd.
        // Verify always scores the full V rows, so acceptance stays lossless: a target
        // token >= Vd can never match a draft and is emitted as the bonus token instead.
        // Not applied with the screened head (it already prunes rows) or when the caller
        // wants full draft logits back.
        const uint32_t Vd = (cfg.mtp_draft_vocab > 0u && cfg.mtp_draft_vocab < V &&
                             !return_logits && !screen_mtp)
                                ? cfg.mtp_draft_vocab
                                : V;

        // Run MTP fusion + 1 QSA(+MoE+head) layer over M_rows tokens.
        // Inputs: e_emb_ptr (default mtp.d_e_emb) [M_rows][H] and h_in_ptr [M_rows][hcd].
        // graph_tok_meta (default d_qsa_tok_meta) is the device [M_rows] QsaTokMeta the
        // capture-safe decode QSA reads when graph_qsa is set.
        auto run_mtp_layer = [&](uint32_t M_rows, const kern::QsaSlotSpan* spans, uint32_t n_spans,
                                 const float* h_in_ptr, bool compute_post_and_logits,
                                 float* out_hidden_ptr, bool graph_qsa = false,
                                 bool graph_is_sparse = false, uint32_t graph_bucket = 0u,
                                 bool verify_graph_qsa = false,
                                 const kern::QsaTokMeta* graph_tok_meta = nullptr,
                                 const float* e_emb_ptr = nullptr) {
            kern::rmsnorm_plain(*dev, stream, e_emb_ptr ? e_emb_ptr : mtp.d_e_emb, mw.enorm_f32,
                                mtp.d_e_norm, M_rows, H, eps);
            kern::rmsnorm_plain(*dev, stream, h_in_ptr, mw.hnorm_f32, mtp.d_h_norm, M_rows, hcd,
                                eps);
            detail::hip_mtp_concat_eh(stream, mtp.d_e_norm, mtp.d_h_norm, mtp.d_eh_in, M_rows, hc,
                                      H);
            kern::gemv(*dev, stream, mw.eh_proj.type, mw.eh_proj.ptr, mw.eh_proj.side, mtp.d_eh_in,
                       kern::XKind::F32, d_S, M_rows * hc, H, 2u * H);

            // Attn HC-pre
            kern::rmsnorm_grouped(*dev, stream, d_S, ml.hc_attn_norm_f32, d_norm_s, M_rows, hc, H,
                                  eps);
            kern::hc_down(*dev, stream, ml.hc_attn_down_bf16, d_norm_s, d_hc_t, M_rows, hc, H,
                          hclr);
            kern::hc_mix_inject(*dev, stream, ml.hc_attn_up_bf16, ml.hc_attn_inj_bf16, d_hc_t,
                                d_norm_s, d_mix, d_inj, M_rows, hc, H, hclr);

            // QSA projections + core (populates MTP KV/indexer)
            run_qsa_projs(ml, M_rows, d_mix, d_qsa_qg, d_qsa_k, d_qsa_v, d_qsa_idx,
                          /*use_pf_bufs=*/false);
            if (verify_graph_qsa) {
                auto* dvm_qsa = reinterpret_cast<VerifyMetaBlock*>(mtp.d_verify_meta);
                kern::qsa_forward_verify_graph(*dev, stream, mtp_qcfg, mtp.pool_view,
                                               dvm_qsa->qsa_tok_meta, dvm_qsa->qsa_spans, n_spans,
                                               M_rows, graph_is_sparse, graph_bucket, mtp_qnw,
                                               d_qsa_qg, d_qsa_k, d_qsa_v, d_qsa_idx, d_qsa_out,
                                               d_qsa_ws, qsa_ws_bytes);
            } else if (graph_qsa) {
                kern::qsa_forward_graph(*dev, stream, mtp_qcfg, mtp.pool_view,
                                        graph_tok_meta ? graph_tok_meta : d_qsa_tok_meta,
                                        M_rows, graph_is_sparse, graph_bucket, mtp_qnw, d_qsa_qg,
                                        d_qsa_k, d_qsa_v, d_qsa_idx, d_qsa_out, d_qsa_ws,
                                        qsa_ws_bytes);
            } else {
                kern::qsa_forward(*dev, stream, mtp_qcfg, mtp.pool_view, spans, n_spans, mtp_qnw,
                                  d_qsa_qg, d_qsa_k, d_qsa_v, d_qsa_idx, d_qsa_out, d_qsa_ws,
                                  qsa_ws_bytes);
            }

            if (!compute_post_and_logits) return;

            kern::gemv(*dev, stream, ml.attn_output.type, ml.attn_output.ptr, ml.attn_output.side,
                       d_qsa_out, kern::XKind::F32, d_y, M_rows, H, out_k_dim);

            // Attn HC-post + FFN HC-pre norm (fused)
            kern::hc_post_rmsnorm_grouped(*dev, stream, d_S, d_inj, d_y, ml.hc_ffn_norm_f32,
                                          d_norm_s, M_rows, hc, H, eps);
            kern::hc_down(*dev, stream, ml.hc_ffn_down_bf16, d_norm_s, d_hc_t, M_rows, hc, H, hclr);
            kern::hc_mix_inject(*dev, stream, ml.hc_ffn_up_bf16, ml.hc_ffn_inj_bf16, d_hc_t,
                                d_norm_s, d_mix, d_inj, M_rows, hc, H, hclr);

            // MoE
            kern::router_logits(*dev, stream, ml.router_bf16, d_mix, d_router_logits, M_rows, E, H);
            kern::moe_block_from_logits_split(*dev, stream, ml.expert_type, ml.expert_down_type,
                                              ml.shared_type, ml.shared_down_type, ml.moe_slots_dev,
                                              d_router_logits, d_moe_ids, d_moe_weights, d_mix,
                                              ml.shared_gate_bf16, d_y, d_moe_ws, M_rows, E, k, H,
                                              F, mw.expert_side_bk);

            // FFN HC-post + MTP HC_final norm (fused; updates d_S to post-layer pre-final-mixer)
            kern::hc_post_rmsnorm_grouped(*dev, stream, d_S, d_inj, d_y, mw.hc_head_norm_f32,
                                          d_norm_s, M_rows, hc, H, eps);
            if (out_hidden_ptr != nullptr) {
                dev->memcpy_d2d(out_hidden_ptr, d_S, uint64_t(M_rows) * hcd * sizeof(float),
                                stream);
            }

            // MTP HC_final (no inject) + shared LM head
            kern::hc_down(*dev, stream, mw.hc_head_down_bf16, d_norm_s, d_hc_t, M_rows, hc, H,
                          hclr);
            kern::hc_mix_inject(*dev, stream, mw.hc_head_up_bf16, weights.out_hc_dummy_inj_bf16,
                                d_hc_t, d_norm_s, d_mix, d_inj, M_rows, hc, H, hclr);
            if (Vd < V) {
                // Draft-only: plain GEMV over the first Vd head rows -> d_logits [M_rows][Vd].
                run_proj(weights.lm_head, d_mix, d_logits, M_rows, Vd, H, /*use_pf_bufs=*/false);
            } else {
                run_lm_head(d_mix, d_logits, M_rows, screen_mtp, fast_gpu_greedy ? 1u : 24u);
            }
        };

        // Sparse-dist plumbing: row r of SpecDistMetaBlock carries slot b's params, its stored
        // seen row (when presence is on) and the in-window tokens that precede row r (counted
        // only when update_seen, exactly like the host path's seen mirror).
        auto* hdm = static_cast<SpecDistMetaBlock*>(mtp.h_dist_meta.host);
        auto* ddm = reinterpret_cast<SpecDistMetaBlock*>(mtp.d_dist_meta);
        auto set_dist_row = [&](uint32_t r, uint32_t b, const int32_t* prev, uint32_t n_prev) {
            const kern::SampleParams& sp = batch[b].sample;
            hdm->params[r] = sp;
            kern::SparseDistRowMeta rm{};
            if (sp.presence_penalty != 0.0f) {
                rm.seen_slot = int32_t(batch[b].slot);
                if (batch[b].update_seen) {
                    if (n_prev > kern::kSparseDistMaxExtra) {
                        throw std::runtime_error("engine::speculative_step: too many in-window "
                                                 "tokens for the sparse sampler");
                    }
                    rm.n_extra = n_prev;
                    for (uint32_t j = 0; j < n_prev; ++j) rm.extra[j] = prev[j];
                }
            }
            hdm->rows[r] = rm;
        };
        // `Vv` is the logits row width: Vd for draft rows, V for verify rows.
        auto launch_sparse_dist = [&](uint32_t rows, uint32_t Vv) {
            kern::sample_sparse_dist(*dev, stream, d_logits, d_slot_seen, ddm->params, ddm->rows,
                                     d_sample_ws, mtp.d_dist_out, rows, Vv);
        };
        auto fetch_sparse_dist = [&](uint32_t rows, uint32_t Vv) {
            const uint64_t bytes = kern::sparse_dist_out_bytes(hdm->params, rows, Vv);
            dev->memcpy_d2h(mtp.h_dist_out.host, mtp.d_dist_out, bytes, stream);
            sync->record_and_sync(stream);
            mtp.has_pending_commit_h2d = false;
        };
        // Host copy the row parsers read: the start of h_dist_out, or one chained draft
        // step's region inside it.
        const uint8_t* dist_host_base = static_cast<const uint8_t*>(mtp.h_dist_out.host);
        auto dist_header = [&](uint32_t r) -> const kern::SparseDistHeader& {
            return reinterpret_cast<const kern::SparseDistHeader*>(dist_host_base)[r];
        };
        auto dist_row = [&](uint32_t rows, uint32_t Vv, uint32_t r, uint32_t b) -> spec::SparseDist {
            const auto* base = dist_host_base;
            const auto* ent = reinterpret_cast<const kern::SparseDistEntry*>(
                base + size_t(rows) * sizeof(kern::SparseDistHeader));
            uint64_t off = 0;
            for (uint32_t q = 0; q < r; ++q) off += kern::sparse_dist_k_eff(hdm->params[q], Vv);
            return spec::sparse_from_gpu(dist_header(r), ent + off, batch[b].sample);
        };

        // Per-slot RNGs and optional host seen mirrors (only when needed).
        std::vector<spec::Rng> slot_rngs;
        slot_rngs.reserve(B);
        std::vector<std::vector<int32_t>> host_seen(B);
        std::vector<std::vector<int32_t>> draft_seen(B);
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t slot = batch[b].slot;
            uint64_t seed = batch[b].sample.seed;
            if (seed == 0ull) {
                seed = mix_seed(0x454D424552ull, slot, slot_steps[slot]);
            }
            slot_rngs.emplace_back(seed);
            if (batch[b].sample.presence_penalty != 0.0f && !fast_gpu_sparse) {
                host_seen[b].resize(V);
                dev->memcpy_d2h(host_seen[b].data(), d_slot_seen + size_t(slot) * V,
                                uint64_t(V) * sizeof(int32_t), stream);
            }
        }
        if (any_presence && !fast_gpu_sparse) {
            sync->record_and_sync(stream);
            mtp.has_pending_commit_h2d = false;
            for (uint32_t b = 0; b < B; ++b) {
                if (!host_seen[b].empty()) draft_seen[b] = host_seen[b];
            }
        }

        SpecStepOutput out;
        out.results.resize(B);
        for (uint32_t b = 0; b < B; ++b) out.results[b].slot = batch[b].slot;

        // 2. Lossless 4-gram suffix-lookup draft (greedy, 0 ms) + batched MTP draft loop.
        std::vector<std::vector<int32_t>> drafts(B);
        std::vector<std::vector<std::vector<double>>> draft_probs(B);
        std::vector<std::vector<spec::SparseDist>> draft_sparse(B);
        std::vector<uint8_t> mtp_drafted(B, 0u);
        std::vector<uint8_t> used_suffix(B, 0u);
        bool any_suffix = false;
        std::vector<int32_t> cur_tok(B);
        for (uint32_t b = 0; b < B; ++b) cur_tok[b] = batch[b].token_id;

        if (cfg.enable_suffix_draft && !return_logits && cal_probe_d < 0) {
            // Try 0-ms lossless 4-gram suffix lookup for greedy slots before invoking MTP.
            // Suffix proposals are verified identically by the target model (100% bit-exact).
            std::vector<uint32_t> suffix_d(B, 0u);
            std::vector<std::vector<int32_t>> suffix_cand(B);
            for (uint32_t b = 0; b < B; ++b) {
                if (batch[b].sample.temperature > 0.0f) continue;
                if (batch[b].draft_override == 0) continue;
                if (cfg.mtp_adaptive && batch[b].draft_override < 0 && draft_d[b] == 0u) continue;
                const uint64_t rem_ctx = cfg.max_ctx_tokens - base_pos[b] - 1ull;
                uint32_t want_d = (batch[b].draft_override > 0)
                    ? std::min<uint32_t>(uint32_t(batch[b].draft_override), cfg.mtp_max_draft)
                    : cfg.mtp_max_draft;
                if (uint64_t(want_d) > rem_ctx) want_d = uint32_t(rem_ctx);
                if (want_d == 0u) continue;
                const uint32_t got = lookup_suffix_draft(batch[b].slot, batch[b].token_id, want_d,
                                                         suffix_cand[b]);
                if (got >= 2u || (got > 0u && got >= draft_d[b])) {
                    suffix_d[b] = got;
                }
            }
            // Clamp combined draft_d + suffix_d to cfg.max_batch.
            uint32_t tot_M = B;
            for (uint32_t b = 0; b < B; ++b) {
                tot_M += (suffix_d[b] > 0u) ? suffix_d[b] : draft_d[b];
            }
            while (tot_M > cfg.max_batch) {
                bool reduced = false;
                for (int32_t b = int32_t(B) - 1; b >= 0 && tot_M > cfg.max_batch; --b) {
                    if (suffix_d[size_t(b)] > 0u) {
                        --suffix_d[size_t(b)];
                        --tot_M;
                        reduced = true;
                    } else if (draft_d[size_t(b)] > 0u) {
                        --draft_d[size_t(b)];
                        --tot_M;
                        reduced = true;
                    }
                }
                if (!reduced) break;
            }
            for (uint32_t b = 0; b < B; ++b) {
                if (suffix_d[b] > 0u) {
                    suffix_cand[b].resize(suffix_d[b]);
                    drafts[b] = std::move(suffix_cand[b]);
                    draft_d[b] = 0u; // skip MTP draft for this slot
                    used_suffix[b] = 1u;
                    any_suffix = true;
                }
            }
        }

        uint32_t d_max = 0;
        for (uint32_t b = 0; b < B; ++b) d_max = std::max(d_max, draft_d[b]);

        // Verify meta block: two pinned staging copies, alternated per round, so a chained
        // round can fill this round's block while the previous round's commit / extend H2Ds
        // (reading the other copy) are still in flight.
        mtp.verify_meta_flip ^= 1u;
        auto* hvm = static_cast<VerifyMetaBlock*>(
            (mtp.verify_meta_flip != 0u ? mtp.h_verify_meta_alt : mtp.h_verify_meta).host);
        auto* dvm = reinterpret_cast<VerifyMetaBlock*>(mtp.d_verify_meta);

        // Verify window layout (filled by build_windows) and the verify emitter. Both are
        // defined before drafting: a chained round queues the first verify layers right
        // behind the draft chain.
        std::vector<uint32_t> win_off(B, 0);
        std::vector<uint32_t> win_len(B, 0);
        std::vector<int32_t> all_win_tokens;
        std::vector<kern::QsaSlotSpan> qsa_spans(B);
        std::vector<kern::GdnVerifySpan> gdn_spans(B);
        uint32_t M_total = 0;
        uint32_t verify_max_nc = 0;

        const auto& sl = states->layout();
        const kern::GdnDims gdn_dims{
            uint32_t(spec.gdn_key_dim),
            uint32_t(spec.gdn_value_dim),
            spec.gdn_qk_heads,
            spec.gdn_v_heads,
            weights_gdn_v_grouped,
        };

        // 4. Target verify forward pass over all spec.n_layers (M_total tokens).
        // Emits layers [il_begin, il_end) and, with_tail, HC_final + LM head + sampling.
        // A range may only start at layer 0 or right after a layer boundary; whether that
        // boundary already produced the fused attention norm follows from has_ple, exactly
        // as inside the loop.
        auto emit_verify_compute = [&](bool graph_mode, bool graph_is_sparse,
                                       uint32_t graph_bucket, uint32_t il_begin,
                                       uint32_t il_end, bool with_tail) {
            bool prev_ffn_fused = (il_begin > 0u) && !weights.layers[il_begin].has_ple;
            for (uint32_t il = il_begin; il < il_end; ++il) {
                const detail::LayerWeights& lw = weights.layers[il];

                if (lw.has_ple) {
                    if ((H % 32u) == 0u) {
                        const kern::GemvMultiTarget ple_tgts[2] = {
                            {lw.ple_key_bf16, {}, d_ple_key, hcd, 0u, 0u},
                            {lw.ple_val_bf16, {}, d_ple_val, H, 0u, 0u},
                        };
                        kern::gemv_multi(*dev, stream, GgmlType::BF16, ple_tgts, 2u, d_ple_e,
                                         kern::XKind::F32, M_total, H);
                    } else {
                        kern::ple_key_proj(*dev, stream, lw.ple_key_bf16, d_ple_e, d_ple_key,
                                           M_total, hc, H, H);
                        kern::ple_val_proj(*dev, stream, lw.ple_val_bf16, d_ple_e, d_ple_val,
                                           M_total, H, H);
                    }
                    kern::ple_gate(*dev, stream, d_S, d_ple_key, lw.ple_norm_query_f32,
                                   lw.ple_norm_key_f32, d_ple_val, d_ple_gv, M_total, hc, H, eps);
                    kern::rmsnorm_grouped(*dev, stream, d_ple_gv, lw.ple_norm_conv_f32,
                                          mtp.d_verify_ple_nconv, M_total, hc, H, eps);
                    kern::ple_conv_verify_spans(
                        *dev, stream, lw.ple_conv_bf16, d_ple_gv, mtp.d_verify_ple_nconv,
                        states->buffer().dev, dvm->ple_spans, states->slot_bytes(),
                        sl.ple_conv_off, d_ple_out, B, mtp.max_M_win, hc, H, spec.ple.conv_kernel,
                        spec.ple.ngram_size, sl.ple_conv_len);
                    detail::hip_add_f32(stream, d_S, d_ple_out, uint64_t(M_total) * hcd);
                }

                if (!prev_ffn_fused) {
                    kern::rmsnorm_grouped(*dev, stream, d_S, lw.hc_attn_norm_f32, d_norm_s, M_total,
                                          hc, H, eps);
                }
                kern::hc_down(*dev, stream, lw.hc_attn_down_bf16, d_norm_s, d_hc_t, M_total, hc, H,
                              hclr);
                kern::hc_mix_inject(*dev, stream, lw.hc_attn_up_bf16, lw.hc_attn_inj_bf16, d_hc_t,
                                    d_norm_s, d_mix, d_inj, M_total, hc, H, hclr);

                if (lw.kind == LayerKind::Gdn) {
                    const uint32_t vd = uint32_t(spec.gdn_value_dim);
                    run_gdn_projs(lw, M_total, d_mix, d_gdn_qkv, d_gdn_z, d_gdn_a, d_gdn_b,
                                  /*use_pf_bufs=*/false);

                    kern::gdn_step_verify_spans(
                        *dev, stream, d_gdn_qkv, d_gdn_z, d_gdn_a, d_gdn_b, lw.ssm_conv_f32,
                        lw.ssm_a_f32, lw.ssm_dt_bias_f32, lw.ssm_norm_f32, states->buffer().dev,
                        dvm->gdn_spans, states->slot_bytes(), sl.gdn_state_off,
                        sl.mtp_gdn_state_off, sl.gdn_conv_off, lw.sub_idx,
                        mtp.gdn_scratch_for_layer(lw.sub_idx), mtp.gdn_scratch_stride, d_gdn_oraw,
                        d_gdn_o, B, M_total, mtp.max_M_win, gdn_dims, 1e-6f, eps);

                    run_proj(lw.ssm_out, d_gdn_o, d_y, M_total, H, vd, /*use_pf_bufs=*/false);
                } else {
                    float* layer_qsa_idx = mtp.qsa_idx_for_layer(lw.sub_idx, cfg.max_batch);
                    run_qsa_projs(lw, M_total, d_mix, d_qsa_qg, d_qsa_k, d_qsa_v, layer_qsa_idx,
                                  /*use_pf_bufs=*/false);

                    const kern::QsaConfig qcfg =
                        kern::QsaConfig::from_spec(spec, lw.sub_idx, cfg.kv_type);
                    const kern::QsaNormWeights qnw{
                        lw.attn_q_norm_f32,
                        lw.attn_k_norm_f32,
                        lw.idx_q_norm_f32,
                        lw.idx_k_norm_f32,
                    };
                    if (graph_mode) {
                        kern::qsa_forward_verify_graph(*dev, stream, qcfg, pool_view,
                                                       dvm->qsa_tok_meta, dvm->qsa_spans, B,
                                                       M_total, graph_is_sparse, graph_bucket, qnw,
                                                       d_qsa_qg, d_qsa_k, d_qsa_v, layer_qsa_idx,
                                                       d_qsa_out, d_qsa_ws, qsa_ws_bytes);
                    } else {
                        kern::qsa_forward_verify(*dev, stream, qcfg, pool_view, qsa_spans.data(), B,
                                                 qnw, d_qsa_qg, d_qsa_k, d_qsa_v, layer_qsa_idx,
                                                 d_qsa_out, d_qsa_ws, qsa_ws_bytes);
                    }

                    run_proj(lw.attn_output, d_qsa_out, d_y, M_total, H, out_k_dim,
                             /*use_pf_bufs=*/false);
                }

                kern::hc_post_rmsnorm_grouped(*dev, stream, d_S, d_inj, d_y, lw.hc_ffn_norm_f32,
                                              d_norm_s, M_total, hc, H, eps);
                kern::hc_down(*dev, stream, lw.hc_ffn_down_bf16, d_norm_s, d_hc_t, M_total, hc, H,
                              hclr);
                kern::hc_mix_inject(*dev, stream, lw.hc_ffn_up_bf16, lw.hc_ffn_inj_bf16, d_hc_t,
                                    d_norm_s, d_mix, d_inj, M_total, hc, H, hclr);

                run_moe_decode_layer(il, M_total, graph_mode);

                if (il + 1u < spec.n_layers) {
                    if (!weights.layers[il + 1u].has_ple) {
                        kern::hc_post_rmsnorm_grouped(*dev, stream, d_S, d_inj, d_y,
                                                      weights.layers[il + 1u].hc_attn_norm_f32,
                                                      d_norm_s, M_total, hc, H, eps);
                        prev_ffn_fused = true;
                    } else {
                        kern::hc_post(*dev, stream, d_S, d_inj, d_y, M_total, hc, H);
                        prev_ffn_fused = false;
                    }
                } else {
                    // Final layer: hc_post_rmsnorm_grouped writes pre-final-mixer S to d_S AND
                    // grouped-normed d_norm_s for HC_final. Save d_S to mtp.d_verify_hiddens!
                    kern::hc_post_rmsnorm_grouped(*dev, stream, d_S, d_inj, d_y,
                                                  weights.out_hc_norm_f32, d_norm_s, M_total, hc, H,
                                                  eps);
                    dev->memcpy_d2d(mtp.d_verify_hiddens, d_S,
                                    uint64_t(M_total) * hcd * sizeof(float), stream);
                    prev_ffn_fused = true;
                }
            }

            if (!with_tail) return;

            // Target HC_final + LM head -> d_logits [M_total][V]
            kern::hc_down(*dev, stream, weights.out_hc_down_bf16, d_norm_s, d_hc_t, M_total, hc, H,
                          hclr);
            kern::hc_mix_inject(*dev, stream, weights.out_hc_up_bf16, weights.out_hc_dummy_inj_bf16,
                                d_hc_t, d_norm_s, d_mix, d_inj, M_total, hc, H, hclr);
            run_lm_head(d_mix, d_logits, M_total, screen_mtp, fast_gpu_greedy ? 1u : 24u);
            if (fast_gpu_greedy) {
                kern::sample_argmax_fast(*dev, stream, d_logits, d_sample_ws, d_out_tokens,
                                         M_total, V);
            } else if (fast_gpu_sparse) {
                launch_sparse_dist(M_total, V);
            }
        };

        // Slot b's window is [token_id, n_draft[b] drafts] at rows [win_off[b], +win_len[b]).
        auto build_windows = [&](const std::vector<uint32_t>& n_draft) {
            M_total = 0;
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t Mb = 1u + n_draft[b];
                win_off[b] = M_total;
                win_len[b] = Mb;
                kern::QsaSlotSpan sp{};
                sp.slot = batch[b].slot;
                sp.pos_start = base_pos[b];
                sp.M = Mb;
                sp.rope_delta = slot_rope_delta[batch[b].slot];
                if (slot_open_blk_valid[batch[b].slot]) {
                    sp.has_open_blk_pos = true;
                    sp.open_blk_pos[0] = slot_open_blk_pos[batch[b].slot][0];
                    sp.open_blk_pos[1] = slot_open_blk_pos[batch[b].slot][1];
                    sp.open_blk_pos[2] = slot_open_blk_pos[batch[b].slot][2];
                }
                qsa_spans[b] = sp;
                gdn_spans[b] = kern::GdnVerifySpan{batch[b].slot, M_total, Mb, 0u};
                M_total += Mb;
            }
        };
        auto fill_win_tokens = [&]() {
            all_win_tokens.clear();
            for (uint32_t b = 0; b < B; ++b) {
                all_win_tokens.push_back(batch[b].token_id);
                for (uint32_t i = 0; i + 1u < win_len[b]; ++i) {
                    all_win_tokens.push_back(drafts[b][i]);
                }
            }
        };
        // True once a chained round has appended its draft window to the MTP pool: the pool
        // must be rolled back on a failed target append even though no draft token exists yet.
        bool mtp_pool_ahead = false;
        auto append_target_pool = [&]() {
            uint32_t target_appended = 0;
            for (uint32_t b = 0; b < B; ++b) {
                if (!pool->append(batch[b].slot, win_len[b])) {
                    for (uint32_t r = 0; r < target_appended; ++r) {
                        pool->rollback(batch[r].slot, base_pos[r], stream);
                    }
                    for (uint32_t r = 0; r < B; ++r) {
                        if (mtp_drafted[r] && (mtp_pool_ahead || !drafts[r].empty())) {
                            mtp.pool->rollback(batch[r].slot, base_pos[r], stream);
                            kern::qsa_rollback_layer_state(*dev, stream, mtp_qcfg, mtp.pool_view,
                                                           batch[r].slot, base_pos[r], base_pos[r],
                                                           nullptr, 0u);
                        }
                    }
                    sync->record_and_sync(stream);
                    mtp.has_pending_commit_h2d = false;
                    throw std::runtime_error("engine::speculative_step: KV pool capacity exceeded");
                }
                ++target_appended;
            }
        };
        // Fills this round's VerifyMetaBlock from the window layout and uploads it once.
        // Returns the largest completed-block count across the window (QSA graph variant).
        auto fill_verify_meta = [&]() -> uint32_t {
            uint32_t max_nc = 0;
            for (uint32_t b = 0; b < B; ++b) {
                hvm->gdn_spans[b] = gdn_spans[b];
                hvm->ple_spans[b] = kern::PleVerifySpan{batch[b].slot, win_off[b], win_len[b], 0u};
                const uint32_t sl_id = batch[b].slot;
                const int64_t rd = slot_rope_delta[sl_id];
                kern::QsaVerifySpan vsp{};
                vsp.slot = sl_id;
                vsp.tok_off = win_off[b];
                vsp.M = win_len[b];
                vsp.open_blk_pos_valid = slot_open_blk_valid[sl_id] ? 1u : 0u;
                vsp.pos_start = base_pos[b];
                vsp.rope_delta = rd;
                vsp.open_blk_pos_t = slot_open_blk_pos[sl_id][0];
                vsp.open_blk_pos_h = slot_open_blk_pos[sl_id][1];
                vsp.open_blk_pos_w = slot_open_blk_pos[sl_id][2];
                hvm->qsa_spans[b] = vsp;
                for (uint32_t u = 0; u < win_len[b]; ++u) {
                    const uint32_t m = win_off[b] + u;
                    const uint64_t pos = base_pos[b] + u;
                    const uint32_t nc = uint32_t((pos + 1ull) / kQsaBlockSize);
                    const uint32_t tl = uint32_t((pos + 1ull) % kQsaBlockSize);
                    max_nc = std::max(max_nc, nc);
                    kern::QsaTokMeta tm{};
                    tm.slot = sl_id;
                    tm.slot_idx = b;
                    tm.pos = pos;
                    tm.n_complete = nc;
                    tm.tail_len = tl;
                    tm.rope_delta = rd;
                    hvm->qsa_tok_meta[m] = tm;
                    hvm->sample_params[m] = kern::SampleParams{};
                }
            }
            dev->memcpy_h2d(mtp.d_verify_meta, hvm, sizeof(VerifyMetaBlock), stream);
            return max_nc;
        };

        // 2b. Chained round: all draft steps in ONE captured graph and one host wait.
        //   - Step s embeds its own output token on the device (fp32 rows in GPU-mapped host
        //     memory) for step s + 1, so no per-step D2H / host embed / H2D / sync.
        //   - The verify window is laid out up front (its length is fixed at 1 + d), the
        //     target pool is appended and the verify meta uploaded before drafting, and the
        //     verify layers below the PLE layer are queued right behind the chain: they run
        //     while the host waits for the draft tokens and gathers their PLE rows.
        // Exactness: greedy picks are the same argmax kernel over the same logits. Stochastic
        // picks are made on the device from sample_sparse_dist output with uniforms drawn
        // from a copy of the slot Rng; the host then replays the pick from the same bytes
        // with the real Rng (one draw per step, as the per-step loop does). A disagreement
        // (a device/host libm rounding difference at a CDF boundary) truncates that slot's
        // usable drafts at that step; the emitted tokens stay an exact sample of the target.
        // Falls back to the per-step loop for host sampling, presence penalty, head screening,
        // suffix drafts, hybrid experts, ragged per-slot depths, or no GPU-mapped table.
        uint32_t v_split = 0u; // verify layers [0, v_split) need no host data (no PLE yet)
        if (mtp.chain_mode >= 2u && spec.ple.present) {
            for (uint32_t il = 0; il < spec.n_layers; ++il) {
                if (weights.layers[il].has_ple) {
                    v_split = il;
                    break;
                }
            }
        }
        bool chain_round = false;        // drafts came from the chained graph
        bool v0_launched = false;        // verify layers [0, v_split) already queued
        bool chain_v_sparse = false;     // QSA graph variant of this round's verify window
        uint32_t chain_v_bkt = 0u;
        std::vector<uint32_t> eff_d(B, 0u); // usable drafts per slot (<= drafts[b].size())
        bool chain_ok = mtp.chain_enabled && cfg.use_hip_graph && d_max > 0u &&
                        d_max <= kMtpChainMaxSteps && B <= 16u &&
                        !hybrid.expert_cache.is_hybrid() && !return_logits && !screen_mtp &&
                        !any_suffix &&
                        (fast_gpu_greedy || (fast_gpu_sparse && !any_presence)) &&
                        Vd <= mtp.embd_table_rows;
        for (uint32_t b = 0; b < B && chain_ok; ++b) {
            if (draft_d[b] != d_max) chain_ok = false;
        }
        bool chain_sp = false;
        uint32_t chain_bkt = 0u;
        if (chain_ok) {
            auto* hcm = static_cast<MtpChainMetaBlock*>(mtp.h_chain_meta.host);
            // Snapshot MTP open_keys before drafting so we can roll back cleanly to base_pos[b].
            for (uint32_t b = 0; b < B; ++b) {
                kern::qsa_snapshot_open_keys(*dev, stream, mtp.pool_view, batch[b].slot);
                mtp_drafted[b] = 1u;
            }
            // Append the whole draft window to the MTP pool and lay out every step's QSA
            // token metadata. All steps of one graph share a QSA variant (dense, or a sparse
            // block bucket): a variant change or pool exhaustion ends the chain before it.
            uint32_t d_chain = 0u;
            for (uint32_t step = 0; step < d_max; ++step) {
                uint32_t appended = 0u;
                uint32_t max_nc = 0u;
                bool stop = false;
                for (uint32_t b = 0; b < B; ++b) {
                    const uint32_t slot = batch[b].slot;
                    const uint64_t pos = mtp.pool->pos(slot);
                    if (!mtp.pool->append(slot, 1u)) {
                        stop = true;
                        break;
                    }
                    ++appended;
                    const uint32_t nc = uint32_t((pos + 1ull) / kQsaBlockSize);
                    const uint32_t tl = uint32_t((pos + 1ull) % kQsaBlockSize);
                    max_nc = std::max(max_nc, nc);
                    kern::QsaTokMeta tm{};
                    tm.slot = slot;
                    tm.slot_idx = b;
                    tm.pos = pos;
                    tm.n_complete = nc;
                    tm.tail_len = tl;
                    tm.rope_delta = slot_rope_delta[slot];
                    if ((pos + 1ull) % kQsaBlockSize == 0ull && mtp_open_blk_valid[slot] &&
                        (pos / kQsaBlockSize) == (base_pos[b] / kQsaBlockSize)) {
                        tm.blk_pos_t = mtp_open_blk_pos[slot][0];
                        tm.blk_pos_h = mtp_open_blk_pos[slot][1];
                        tm.blk_pos_w = mtp_open_blk_pos[slot][2];
                        tm.blk_pos_valid = 1u;
                    }
                    hcm->tok_meta[step][b] = tm;
                }
                const bool is_sp = (max_nc > qsa_budget);
                const uint32_t bkt = is_sp ? kern::qsa_block_bucket(max_nc, max_blocks_cap) : 0u;
                if (!stop && step > 0u && (is_sp != chain_sp || bkt != chain_bkt)) stop = true;
                if (stop) {
                    for (uint32_t r = 0; r < appended; ++r) {
                        mtp.pool->rollback(batch[r].slot, base_pos[r] + step, stream);
                    }
                    break;
                }
                if (step == 0u) {
                    chain_sp = is_sp;
                    chain_bkt = bkt;
                }
                d_chain = step + 1u;
            }
            for (uint32_t b = 0; b < B; ++b) draft_d[b] = d_chain;
            d_max = d_chain;
            if (d_chain == 0u) chain_ok = false; // nothing to draft this round
        }
        if (chain_ok) {
            chain_round = true;
            mtp_pool_ahead = true;
            const uint32_t d = d_max;
            auto* hcm = static_cast<MtpChainMetaBlock*>(mtp.h_chain_meta.host);
            auto* dcm = reinterpret_cast<MtpChainMetaBlock*>(mtp.d_chain_meta);
            const float* embd_table = static_cast<const float*>(mtp.h_embd_table.dev);

            // Verify window (length known up front), target pool, verify meta.
            {
                const std::vector<uint32_t> n_draft(B, d);
                build_windows(n_draft);
            }
            append_target_pool();
            verify_max_nc = fill_verify_meta();

            // Gather target's last_hidden[slot_b] -> mtp.d_carry_hidden[b].
            auto* slot_ids = static_cast<uint32_t*>(mtp.h_row_idx.host);
            for (uint32_t b = 0; b < B; ++b) slot_ids[b] = batch[b].slot;
            dev->memcpy_h2d(mtp.d_row_idx, slot_ids, uint64_t(B) * sizeof(uint32_t), stream);
            detail::hip_gather_rows_f32(stream, mtp.d_last_hidden, mtp.d_row_idx,
                                        mtp.d_carry_hidden, B, hcd);

            // Input-token embeddings (any id, so decoded on the host): draft step 0 and row 0
            // of each verify window.
            float* tok0 = static_cast<float*>(mtp.h_tok0_emb.host);
            for (uint32_t b = 0; b < B; ++b) {
                embed_single_to_host(batch[b].token_id, tok0 + size_t(b) * H);
            }
            dev->memcpy_h2d(mtp.d_tok0_emb, tok0, uint64_t(B) * H * sizeof(float), stream);

            if (fast_gpu_sparse) {
                // No presence penalty in a chained round: the per-row sampler meta does not
                // depend on earlier drafts, so one block serves every step.
                for (uint32_t b = 0; b < B; ++b) set_dist_row(b, b, nullptr, 0u);
                dev->memcpy_h2d(ddm, hdm, sizeof(SpecDistMetaBlock), stream);
                // The uniforms the host will draw for steps 0..d-1, from a copy of each Rng.
                for (uint32_t b = 0; b < B; ++b) {
                    spec::Rng peek = slot_rngs[b];
                    for (uint32_t s = 0; s < d; ++s) {
                        hcm->u01[s][b] =
                            (batch[b].sample.temperature > 0.0f) ? peek.next_f64() : 0.0;
                    }
                }
            }
            dev->memcpy_h2d(mtp.d_chain_meta, hcm, sizeof(MtpChainMetaBlock), stream);

            const uint64_t step_cap = kern::sparse_dist_out_capacity(B);
            const MtpRuntime::MtpGraphKey ckey{3u, B, d, chain_sp, chain_bkt, graph_sample_mode,
                                               false};
            run_mtp_graph(ckey, [&]() {
                for (uint32_t s = 0; s < d; ++s) {
                    int32_t* tok_s = mtp.d_chain_tokens + size_t(s) * B;
                    run_mtp_layer(B, nullptr, B, mtp.d_carry_hidden,
                                  /*compute_post_and_logits=*/true,
                                  /*out_hidden_ptr=*/mtp.d_carry_hidden, /*graph_qsa=*/true,
                                  chain_sp, chain_bkt, /*verify_graph_qsa=*/false,
                                  dcm->tok_meta[s], s == 0u ? mtp.d_tok0_emb : mtp.d_e_emb);
                    if (fast_gpu_greedy) {
                        kern::sample_argmax_fast(*dev, stream, d_logits, d_sample_ws, tok_s, B,
                                                 Vd);
                    } else {
                        uint8_t* dist_s = mtp.d_dist_out + size_t(s) * step_cap;
                        kern::sample_sparse_dist(*dev, stream, d_logits, d_slot_seen, ddm->params,
                                                 ddm->rows, d_sample_ws, dist_s, B, Vd);
                        kern::sample_sparse_pick(*dev, stream, dist_s, ddm->params, dcm->u01[s],
                                                 tok_s, B, Vd);
                    }
                    if (s + 1u < d) {
                        detail::hip_embed_tokens_f32(stream, embd_table, tok_s, mtp.d_e_emb, B, H,
                                                     mtp.embd_table_rows);
                    }
                }
            });

            // One D2H for every step's tokens (and sparse distributions), one event.
            auto* chain_tok = static_cast<int32_t*>(mtp.h_chain_tokens.host);
            dev->memcpy_d2h(chain_tok, mtp.d_chain_tokens, uint64_t(d) * B * sizeof(int32_t),
                            stream);
            if (fast_gpu_sparse) {
                const uint64_t step_bytes = kern::sparse_dist_out_bytes(hdm->params, B, Vd);
                dev->memcpy_d2h(mtp.h_dist_out.host, mtp.d_dist_out,
                                uint64_t(d - 1u) * step_cap + step_bytes, stream);
            }
            dev->record_event(mtp.ev_chain_tok, stream);

            // Queue the verify layers that need no host data behind the chain.
            if (v_split > 0u) {
                chain_v_sparse = (spec.n_qsa_layers() > 0) && (verify_max_nc > qsa_budget);
                chain_v_bkt =
                    chain_v_sparse ? kern::qsa_block_bucket(verify_max_nc, max_blocks_cap) : 0u;
                const MtpRuntime::MtpGraphKey v0key{4u, B, M_total, chain_v_sparse, chain_v_bkt,
                                                    MtpRuntime::kSampleHost, false};
                run_mtp_graph(v0key, [&]() {
                    detail::hip_build_verify_embd(stream, mtp.d_tok0_emb, embd_table,
                                                  mtp.d_chain_tokens, d_S, B, 1u + d, H, hc,
                                                  mtp.embd_table_rows);
                    emit_verify_compute(true, chain_v_sparse, chain_v_bkt, 0u, v_split, false);
                });
                v0_launched = true;
            }

            // The one host wait of the draft phase.
            dev->sync_event(mtp.ev_chain_tok);
            mtp.has_pending_commit_h2d = false; // everything queued before the event is done
            if (mtp_prof) mtp_t_draft = MtpClk::now();

            for (uint32_t b = 0; b < B; ++b) {
                drafts[b].resize(d);
                for (uint32_t s = 0; s < d; ++s) drafts[b][s] = chain_tok[size_t(s) * B + b];
                eff_d[b] = d;
                if (!fast_gpu_sparse) continue;
                // Replay the device picks with the real Rng (same draws, same order).
                for (uint32_t s = 0; s < d; ++s) {
                    dist_host_base =
                        static_cast<const uint8_t*>(mtp.h_dist_out.host) + size_t(s) * step_cap;
                    int32_t tok = 0;
                    if (batch[b].sample.temperature <= 0.0f) {
                        tok = dist_header(b).argmax;
                    } else {
                        spec::SparseDist q = dist_row(B, Vd, b, b);
                        tok = spec::sample_categorical_sparse(q, slot_rngs[b]);
                        draft_sparse[b].push_back(std::move(q));
                    }
                    if (tok != drafts[b][s]) {
                        eff_d[b] = s; // drafts from this step on are not samples of q: unused
                        break;
                    }
                }
            }
            dist_host_base = static_cast<const uint8_t*>(mtp.h_dist_out.host);
        }

        if (d_max > 0 && !chain_round) {
            // Snapshot MTP open_keys before drafting so we can roll back cleanly to base_pos[b].
            for (uint32_t b = 0; b < B; ++b) {
                if (draft_d[b] > 0) {
                    kern::qsa_snapshot_open_keys(*dev, stream, mtp.pool_view, batch[b].slot);
                    mtp_drafted[b] = 1u;
                }
            }
            // Gather target's last_hidden[slot_b] -> mtp.d_carry_hidden[b].
            auto* slot_ids = static_cast<uint32_t*>(mtp.h_row_idx.host);
            for (uint32_t b = 0; b < B; ++b) slot_ids[b] = batch[b].slot;
            dev->memcpy_h2d(mtp.d_row_idx, slot_ids, uint64_t(B) * sizeof(uint32_t), stream);
            detail::hip_gather_rows_f32(stream, mtp.d_last_hidden, mtp.d_row_idx,
                                        mtp.d_carry_hidden, B, hcd);

            std::vector<float> logits_host;
            auto* tok_host = static_cast<int32_t*>(h_out_tokens.host);
            std::vector<uint32_t> act;
            std::vector<kern::QsaSlotSpan> step_spans;

            for (uint32_t step = 0; step < d_max; ++step) {
                act.clear();
                step_spans.clear();
                for (uint32_t b = 0; b < B; ++b) {
                    if (step < draft_d[b]) {
                        act.push_back(b);
                    }
                }
                const uint32_t A = uint32_t(act.size());
                if (A == 0) break;

                // Append 1 token to MTP pool for each active slot (if OOM, stop drafting cleanly).
                uint32_t appended = 0;
                bool mtp_oom = false;
                for (uint32_t a = 0; a < A; ++a) {
                    const uint32_t b = act[a];
                    const uint32_t slot = batch[b].slot;
                    const uint64_t pos = mtp.pool->pos(slot);
                    if (!mtp.pool->append(slot, 1u)) {
                        for (uint32_t r = 0; r < appended; ++r) {
                            const uint32_t rb = act[r];
                            mtp.pool->rollback(batch[rb].slot, base_pos[rb] + step, stream);
                        }
                        mtp_oom = true;
                        break;
                    }
                    kern::QsaSlotSpan sp{};
                    sp.slot = slot;
                    sp.pos_start = pos;
                    sp.M = 1u;
                    sp.rope_delta = slot_rope_delta[slot];
                    if ((pos + 1ull) % kQsaBlockSize == 0ull && mtp_open_blk_valid[slot] &&
                        (pos / kQsaBlockSize) == (base_pos[b] / kQsaBlockSize)) {
                        sp.has_open_blk_pos = true;
                        sp.open_blk_pos[0] = mtp_open_blk_pos[slot][0];
                        sp.open_blk_pos[1] = mtp_open_blk_pos[slot][1];
                        sp.open_blk_pos[2] = mtp_open_blk_pos[slot][2];
                    }
                    step_spans.push_back(sp);
                    ++appended;
                }
                if (mtp_oom) {
                    for (uint32_t b = 0; b < B; ++b) {
                        draft_d[b] = uint32_t(drafts[b].size());
                    }
                    break;
                }

                // Embed cur_tok for active slots into h_embd [A][H] -> mtp.d_e_emb
                float* emb_dst = static_cast<float*>(h_embd.host);
                for (uint32_t a = 0; a < A; ++a) {
                    embed_single_to_host(cur_tok[act[a]], emb_dst + size_t(a) * H);
                }
                dev->memcpy_h2d(mtp.d_e_emb, emb_dst, uint64_t(A) * H * sizeof(float), stream);

                if (fast_gpu_sparse) {
                    for (uint32_t a = 0; a < A; ++a) {
                        const uint32_t b = act[a];
                        set_dist_row(a, b, drafts[b].data(), uint32_t(drafts[b].size()));
                    }
                    dev->memcpy_h2d(ddm, hdm, sizeof(SpecDistMetaBlock), stream);
                }

                // Select input hidden for active slots & execute MTP draft step
                const bool use_draft_graph = cfg.use_hip_graph && (A == B);
                if (use_draft_graph) {
                    auto* hm = static_cast<StepMetaBlock*>(h_step_meta.host);
                    uint32_t max_nc = 0;
                    for (uint32_t a = 0; a < A; ++a) {
                        const uint32_t slot = step_spans[a].slot;
                        const uint64_t pos = step_spans[a].pos_start;
                        const uint32_t nc = uint32_t((pos + 1ull) / kQsaBlockSize);
                        const uint32_t tl = uint32_t((pos + 1ull) % kQsaBlockSize);
                        max_nc = std::max(max_nc, nc);
                        kern::QsaTokMeta tm{};
                        tm.slot = slot;
                        tm.slot_idx = a;
                        tm.pos = pos;
                        tm.n_complete = nc;
                        tm.tail_len = tl;
                        tm.rope_delta = slot_rope_delta[slot];
                        if (step_spans[a].has_open_blk_pos) {
                            tm.blk_pos_t = step_spans[a].open_blk_pos[0];
                            tm.blk_pos_h = step_spans[a].open_blk_pos[1];
                            tm.blk_pos_w = step_spans[a].open_blk_pos[2];
                            tm.blk_pos_valid = 1u;
                        }
                        hm->qsa_tok_meta[a] = tm;
                        hm->sample_params[a] = kern::SampleParams{};
                    }
                    dev->memcpy_h2d(d_step_meta, hm, sizeof(StepMetaBlock), stream);

                    const bool is_sp = (max_nc > qsa_budget);
                    const uint32_t bkt =
                        is_sp ? kern::qsa_block_bucket(max_nc, max_blocks_cap) : 0u;
                    const MtpRuntime::MtpGraphKey gkey{0u, A, A, is_sp, bkt, graph_sample_mode,
                                                       false};
                    run_mtp_graph(gkey, [&]() {
                        run_mtp_layer(A, nullptr, A, mtp.d_carry_hidden,
                                      /*compute_post_and_logits=*/true,
                                      /*out_hidden_ptr=*/mtp.d_carry_hidden,
                                      /*graph_qsa=*/true, is_sp, bkt);
                        if (fast_gpu_greedy) {
                            kern::sample_argmax_fast(*dev, stream, d_logits, d_sample_ws,
                                                     d_out_tokens, A, Vd);
                        } else if (fast_gpu_sparse) {
                            launch_sparse_dist(A, Vd);
                        }
                    });
                } else {
                    const float* h_in_ptr = mtp.d_carry_hidden;
                    if (A < B) {
                        auto* row_idx = static_cast<uint32_t*>(mtp.h_row_idx.host);
                        std::memcpy(row_idx, act.data(), uint64_t(A) * sizeof(uint32_t));
                        dev->memcpy_h2d(mtp.d_row_idx, row_idx, uint64_t(A) * sizeof(uint32_t),
                                        stream);
                        detail::hip_gather_rows_f32(stream, mtp.d_carry_hidden, mtp.d_row_idx,
                                                    mtp.d_verify_hiddens, A, hcd);
                        h_in_ptr = mtp.d_verify_hiddens;
                    }

                    run_mtp_layer(A, step_spans.data(), A, h_in_ptr,
                                  /*compute_post_and_logits=*/true,
                                  /*out_hidden_ptr=*/(A == B ? mtp.d_carry_hidden : nullptr));
                    if (A < B) {
                        detail::hip_scatter_rows_f32(stream, d_S, mtp.d_row_idx, mtp.d_carry_hidden,
                                                     A, hcd);
                    }
                }

                // Sample drafted tokens
                if (fast_gpu_greedy) {
                    if (!use_draft_graph) {
                        kern::sample_argmax_fast(*dev, stream, d_logits, d_sample_ws,
                                                 d_out_tokens, A, Vd);
                    }
                    dev->memcpy_d2h(tok_host, d_out_tokens, uint64_t(A) * sizeof(int32_t), stream);
                    sync->record_and_sync(stream);
                    mtp.has_pending_commit_h2d = false;
                    if (screen_mtp && !head_screen.last_step_ok()) {
                        ++head_screen_fallbacks;
                        run_proj(weights.lm_head, d_mix, d_logits, A, V, H, /*use_pf_bufs=*/false);
                        kern::sample_argmax_fast(*dev, stream, d_logits, d_sample_ws,
                                                 d_out_tokens, A, Vd);
                        dev->memcpy_d2h(tok_host, d_out_tokens, uint64_t(A) * sizeof(int32_t),
                                        stream);
                        sync->record_and_sync(stream);
                    }
                    for (uint32_t a = 0; a < A; ++a) {
                        const uint32_t b = act[a];
                        cur_tok[b] = tok_host[a];
                        drafts[b].push_back(tok_host[a]);
                    }
                } else if (fast_gpu_sparse) {
                    if (!use_draft_graph) launch_sparse_dist(A, Vd);
                    fetch_sparse_dist(A, Vd);
                    if (screen_mtp && !head_screen.last_step_ok()) {
                        ++head_screen_fallbacks;
                        run_proj(weights.lm_head, d_mix, d_logits, A, V, H, /*use_pf_bufs=*/false);
                        launch_sparse_dist(A, Vd);
                        fetch_sparse_dist(A, Vd);
                    }
                    for (uint32_t a = 0; a < A; ++a) {
                        const uint32_t b = act[a];
                        int32_t tok = 0;
                        if (batch[b].sample.temperature <= 0.0f) {
                            tok = dist_header(a).argmax;
                        } else {
                            spec::SparseDist q = dist_row(A, Vd, a, b);
                            tok = spec::sample_categorical_sparse(q, slot_rngs[b]);
                            draft_sparse[b].push_back(std::move(q));
                        }
                        cur_tok[b] = tok;
                        drafts[b].push_back(tok);
                    }
                } else {
                    logits_host.resize(size_t(A) * Vd);
                    dev->memcpy_d2h(logits_host.data(), d_logits,
                                    uint64_t(A) * Vd * sizeof(float), stream);
                    sync->record_and_sync(stream);
                    mtp.has_pending_commit_h2d = false;
                    for (uint32_t a = 0; a < A; ++a) {
                        const uint32_t b = act[a];
                        const float* lrow = logits_host.data() + size_t(a) * Vd;
                        if (return_logits) {
                            auto& dst = out.results[b].draft_logits;
                            dst.insert(dst.end(), lrow, lrow + Vd);
                        }
                        const int32_t* seen_ptr =
                            draft_seen[b].empty() ? nullptr : draft_seen[b].data();
                        int32_t tok = 0;
                        if (batch[b].sample.temperature <= 0.0f) {
                            float lmax = -3.0e38f;
                            const float pp = batch[b].sample.presence_penalty;
                            for (uint32_t i = 0; i < Vd; ++i) {
                                float v = lrow[i];
                                if (pp != 0.0f && seen_ptr && seen_ptr[i] > 0) v -= pp;
                                if (v > lmax) {
                                    lmax = v;
                                    tok = int32_t(i);
                                }
                            }
                        } else {
                            std::vector<double> q =
                                spec::filtered_probs(lrow, seen_ptr, Vd, batch[b].sample);
                            tok = spec::sample_categorical(q, slot_rngs[b]);
                            draft_probs[b].push_back(std::move(q));
                        }
                        if (batch[b].update_seen && !draft_seen[b].empty() && tok >= 0 &&
                            uint32_t(tok) < Vd) {
                            draft_seen[b][size_t(tok)] += 1;
                        }
                        cur_tok[b] = tok;
                        drafts[b].push_back(tok);
                    }
                }
            }
        }
        if (mtp_prof && !chain_round) {
            sync->record_and_sync(stream);
            mtp_t_draft = MtpClk::now();
        }

        // 3. Build single batched target verify window M_total = sum(1 + d_b).
        //    (A chained round laid its windows out, appended the pool and uploaded the verify
        //    meta before drafting; only the tokens and the PLE rows are filled in here.)
        if (!chain_round) {
            for (uint32_t b = 0; b < B; ++b) eff_d[b] = uint32_t(drafts[b].size());
            build_windows(eff_d);
        }
        fill_win_tokens();

        // Append M_b tokens to target pool atomically.
        if (!chain_round) append_target_pool();

        // Embed all M_total verify tokens (repeated hc times) -> d_S
        // (built on the device from the chain's tokens when the early verify layers ran).
        if (!v0_launched) {
            float* emb_dst = static_cast<float*>(h_embd.host);
            for (uint32_t m = 0; m < M_total; ++m) {
                embed_single_to_host(all_win_tokens[m], tmp_embd_row.data());
                for (uint32_t s = 0; s < hc; ++s) {
                    std::memcpy(emb_dst + (size_t(m) * hc + s) * H, tmp_embd_row.data(),
                                size_t(H) * sizeof(float));
                }
            }
            dev->memcpy_h2d(d_S, emb_dst, uint64_t(M_total) * hcd * sizeof(float), stream);
        }
        if (mtp_prof) mtp_t_vembed = MtpClk::now();

        // Snapshot PLE hashers & push verify windows
        std::vector<std::vector<int64_t>> ple_hash_snap(B);
        if (spec.ple.present) {
            const uint32_t n_heads = spec.ple.n_heads;
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t slot = batch[b].slot;
                ple_hash_snap[b] = ple_hashers[slot]->snapshot();
                for (uint32_t t = 0; t < win_len[b]; ++t) {
                    const uint32_t row = win_off[b] + t;
                    ple_hashers[slot]->push_and_rows(int64_t(all_win_tokens[row]),
                                                     ple_rows_host.data() + size_t(row) * n_heads);
                }
            }
            ngram_gather->gather(ple_rows_host.data(), M_total);
            ngram_gather->copy_h2d(*dev, d_ple_e, M_total, stream);
        }
        if (mtp_prof) mtp_t_vple = MtpClk::now();

        // Populate unified VerifyMetaBlock & copy once H2D
        if (!chain_round) {
            if (mtp.has_pending_commit_h2d && mtp.ev_commit_h2d_done) {
                dev->sync_event(mtp.ev_commit_h2d_done);
                mtp.has_pending_commit_h2d = false;
            }
            verify_max_nc = fill_verify_meta();
        }
        if (fast_gpu_sparse) {
            for (uint32_t b = 0; b < B; ++b) {
                for (uint32_t i = 0; i < win_len[b]; ++i) {
                    set_dist_row(win_off[b] + i, b, drafts[b].data(), i);
                }
            }
            dev->memcpy_h2d(ddm, hdm, sizeof(SpecDistMetaBlock), stream);
        }

        uint32_t n_hybrid_layers = 0u;
        if (hybrid.expert_cache.is_hybrid()) {
            for (uint32_t il = 0; il < spec.n_layers; ++il) {
                if (!hybrid.expert_cache.layer_all_resident(il)) ++n_hybrid_layers;
            }
            hybrid.expert_cache.tick_step();
        }
        const bool use_doorbell = hybrid.doorbell_can_run(M_total);
        wait_pending_promote_on_stream();
        DoorbellStepGuard db_guard(*this, use_doorbell, M_total, n_hybrid_layers);
        if (v0_launched) {
            // Layers [0, v_split) are already queued behind the draft chain; the PLE rows
            // were gathered while they ran. Finish from the PLE layer through the head.
            const MtpRuntime::MtpGraphKey vkey{5u, B, M_total, chain_v_sparse, chain_v_bkt,
                                               graph_sample_mode, spec.ple.present};
            run_mtp_graph(vkey, [&]() {
                emit_verify_compute(true, chain_v_sparse, chain_v_bkt, v_split, spec.n_layers,
                                    true);
            });
        } else if (cfg.use_hip_graph && (!hybrid.expert_cache.is_hybrid() || use_doorbell)) {
            const bool v_sparse = (spec.n_qsa_layers() > 0) && (verify_max_nc > qsa_budget);
            const uint32_t v_bkt =
                v_sparse ? kern::qsa_block_bucket(verify_max_nc, max_blocks_cap) : 0u;
            const MtpRuntime::MtpGraphKey vkey{1u, B, M_total, v_sparse, v_bkt, graph_sample_mode,
                                               spec.ple.present};
            run_mtp_graph(vkey, [&]() {
                emit_verify_compute(true, v_sparse, v_bkt, 0u, spec.n_layers, true);
            });
        } else if (cfg.use_hip_graph && hybrid.expert_cache.is_hybrid() && !use_doorbell &&
                   hybrid_graph_enabled()) {
            const bool v_sparse = (spec.n_qsa_layers() > 0) && (verify_max_nc > qsa_budget);
            const uint32_t v_bkt =
                v_sparse ? kern::qsa_block_bucket(verify_max_nc, max_blocks_cap) : 0u;
            for (uint32_t il = 0; il < spec.n_layers; ++il) {
                const detail::LayerWeights& lw = weights.layers[il];
                const bool is_qsa = (lw.kind == LayerKind::Qsa);
                const bool layer_res = hybrid.expert_cache.layer_all_resident(il);
                const HybridFragKey pre_key{
                    3u, il, B, M_total, is_qsa ? v_sparse : false, is_qsa ? v_bkt : 0u, 0u,
                    lw.has_ple};
                run_hybrid_frag(pre_key, [&]() {
                    bool fused_attn_norm = false;
                    if (il > 0u) {
                        if (!lw.has_ple) {
                            kern::hc_post_rmsnorm_grouped(*dev, stream, d_S, d_inj, d_y,
                                                          lw.hc_attn_norm_f32, d_norm_s, M_total,
                                                          hc, H, eps);
                            fused_attn_norm = true;
                        } else {
                            kern::hc_post(*dev, stream, d_S, d_inj, d_y, M_total, hc, H);
                        }
                    }
                    if (lw.has_ple) {
                        if ((H % 32u) == 0u) {
                            const kern::GemvMultiTarget ple_tgts[2] = {
                                {lw.ple_key_bf16, {}, d_ple_key, hcd, 0u, 0u},
                                {lw.ple_val_bf16, {}, d_ple_val, H, 0u, 0u},
                            };
                            kern::gemv_multi(*dev, stream, GgmlType::BF16, ple_tgts, 2u, d_ple_e,
                                             kern::XKind::F32, M_total, H);
                        } else {
                            kern::ple_key_proj(*dev, stream, lw.ple_key_bf16, d_ple_e, d_ple_key,
                                               M_total, hc, H, H);
                            kern::ple_val_proj(*dev, stream, lw.ple_val_bf16, d_ple_e, d_ple_val,
                                               M_total, H, H);
                        }
                        kern::ple_gate(*dev, stream, d_S, d_ple_key, lw.ple_norm_query_f32,
                                       lw.ple_norm_key_f32, d_ple_val, d_ple_gv, M_total, hc, H,
                                       eps);
                        kern::rmsnorm_grouped(*dev, stream, d_ple_gv, lw.ple_norm_conv_f32,
                                              mtp.d_verify_ple_nconv, M_total, hc, H, eps);
                        kern::ple_conv_verify_spans(
                            *dev, stream, lw.ple_conv_bf16, d_ple_gv, mtp.d_verify_ple_nconv,
                            states->buffer().dev, dvm->ple_spans, states->slot_bytes(),
                            sl.ple_conv_off, d_ple_out, B, mtp.max_M_win, hc, H,
                            spec.ple.conv_kernel, spec.ple.ngram_size, sl.ple_conv_len);
                        detail::hip_add_f32(stream, d_S, d_ple_out, uint64_t(M_total) * hcd);
                    }
                    if (!fused_attn_norm) {
                        kern::rmsnorm_grouped(*dev, stream, d_S, lw.hc_attn_norm_f32, d_norm_s,
                                              M_total, hc, H, eps);
                    }
                    kern::hc_down(*dev, stream, lw.hc_attn_down_bf16, d_norm_s, d_hc_t, M_total, hc,
                                  H, hclr);
                    kern::hc_mix_inject(*dev, stream, lw.hc_attn_up_bf16, lw.hc_attn_inj_bf16,
                                        d_hc_t, d_norm_s, d_mix, d_inj, M_total, hc, H, hclr);

                    if (lw.kind == LayerKind::Gdn) {
                        const uint32_t vd = uint32_t(spec.gdn_value_dim);
                        run_gdn_projs(lw, M_total, d_mix, d_gdn_qkv, d_gdn_z, d_gdn_a, d_gdn_b,
                                      /*use_pf_bufs=*/false);
                        kern::gdn_step_verify_spans(
                            *dev, stream, d_gdn_qkv, d_gdn_z, d_gdn_a, d_gdn_b, lw.ssm_conv_f32,
                            lw.ssm_a_f32, lw.ssm_dt_bias_f32, lw.ssm_norm_f32, states->buffer().dev,
                            dvm->gdn_spans, states->slot_bytes(), sl.gdn_state_off,
                            sl.mtp_gdn_state_off, sl.gdn_conv_off, lw.sub_idx,
                            mtp.gdn_scratch_for_layer(lw.sub_idx), mtp.gdn_scratch_stride,
                            d_gdn_oraw, d_gdn_o, B, M_total, mtp.max_M_win, gdn_dims, 1e-6f, eps);
                        run_proj(lw.ssm_out, d_gdn_o, d_y, M_total, H, vd,
                                 /*use_pf_bufs=*/false);
                    } else {
                        float* layer_qsa_idx = mtp.qsa_idx_for_layer(lw.sub_idx, cfg.max_batch);
                        run_qsa_projs(lw, M_total, d_mix, d_qsa_qg, d_qsa_k, d_qsa_v, layer_qsa_idx,
                                      /*use_pf_bufs=*/false);
                        const kern::QsaConfig qcfg =
                            kern::QsaConfig::from_spec(spec, lw.sub_idx, cfg.kv_type);
                        const kern::QsaNormWeights qnw{
                            lw.attn_q_norm_f32, lw.attn_k_norm_f32, lw.idx_q_norm_f32,
                            lw.idx_k_norm_f32};
                        kern::qsa_forward_verify_graph(*dev, stream, qcfg, pool_view,
                                                       dvm->qsa_tok_meta, dvm->qsa_spans, B,
                                                       M_total, v_sparse, v_bkt, qnw, d_qsa_qg,
                                                       d_qsa_k, d_qsa_v, layer_qsa_idx, d_qsa_out,
                                                       d_qsa_ws, qsa_ws_bytes);
                        run_proj(lw.attn_output, d_qsa_out, d_y, M_total, H, out_k_dim,
                                 /*use_pf_bufs=*/false);
                    }

                    kern::hc_post_rmsnorm_grouped(*dev, stream, d_S, d_inj, d_y,
                                                  lw.hc_ffn_norm_f32, d_norm_s, M_total, hc, H,
                                                  eps);
                    kern::hc_down(*dev, stream, lw.hc_ffn_down_bf16, d_norm_s, d_hc_t, M_total, hc,
                                  H, hclr);
                    kern::hc_mix_inject(*dev, stream, lw.hc_ffn_up_bf16, lw.hc_ffn_inj_bf16,
                                        d_hc_t, d_norm_s, d_mix, d_inj, M_total, hc, H, hclr);
                    if (layer_res) {
                        if (lw.has_fitq_experts) {
                            kern::router_topk_ws(*dev, stream, lw.router_bf16, d_mix,
                                                 d_router_logits, d_moe_ids, d_moe_weights, M_total,
                                                 E, H, k);
                            run_fitq_moe_and_shexp(il, lw.moe_slots_dev, d_moe_ids, d_moe_weights,
                                                   d_mix, d_y, d_moe_ws, M_total,
                                                   /*run_shared=*/true, /*use_pf_bufs=*/false);
                        } else {
                            kern::router_logits(*dev, stream, lw.router_bf16, d_mix, d_router_logits,
                                                M_total, E, H);
                            kern::moe_block_from_logits_split(
                                *dev, stream, lw.expert_type, lw.expert_down_type, lw.shared_type,
                                lw.shared_down_type, lw.moe_slots_dev, d_router_logits, d_moe_ids,
                                d_moe_weights, d_mix, lw.shared_gate_bf16, d_y, d_moe_ws, M_total,
                                E, k, H, F, weights.expert_metas[il].side_block_k);
                        }
                    } else {
                        kern::router_logits(*dev, stream, lw.router_bf16, d_mix, d_router_logits,
                                            M_total, E, H);
                        kern::router_select(*dev, stream, d_router_logits, d_moe_ids, d_moe_weights,
                                            M_total, E, k);
                    }
                });

                if (!layer_res) {
                    const HybridFragKey moe_key{4u, il, B, M_total, false, 0u, 0u, false};
                    run_hybrid_moe_post_router(il, M_total, &moe_key);
                }
            }

            const HybridFragKey tail_key{5u, 0u, B, M_total, false, 0u, graph_sample_mode, false};
            run_hybrid_frag(tail_key, [&]() {
                kern::hc_post_rmsnorm_grouped(*dev, stream, d_S, d_inj, d_y,
                                              weights.out_hc_norm_f32, d_norm_s, M_total, hc, H,
                                              eps);
                dev->memcpy_d2d(mtp.d_verify_hiddens, d_S,
                                uint64_t(M_total) * hcd * sizeof(float), stream);
                kern::hc_down(*dev, stream, weights.out_hc_down_bf16, d_norm_s, d_hc_t, M_total, hc,
                              H, hclr);
                kern::hc_mix_inject(*dev, stream, weights.out_hc_up_bf16,
                                    weights.out_hc_dummy_inj_bf16, d_hc_t, d_norm_s, d_mix, d_inj,
                                    M_total, hc, H, hclr);
                run_lm_head(d_mix, d_logits, M_total, screen_mtp, fast_gpu_greedy ? 1u : 24u);
                if (fast_gpu_greedy) {
                    kern::sample_argmax_fast(*dev, stream, d_logits, d_sample_ws, d_out_tokens,
                                             M_total, V);
                } else if (fast_gpu_sparse) {
                    launch_sparse_dist(M_total, V);
                }
            });
        } else {
            emit_verify_compute(false, false, 0u, 0u, spec.n_layers, true);
        }
        if (mtp_prof) mtp_t_vlaunch = MtpClk::now();

        // 5. Lossless accept / reject.
        std::vector<uint32_t> commit_c(B, 1u);
        if (fast_gpu_greedy) {
            auto* target_toks = static_cast<int32_t*>(h_out_tokens.host);
            dev->memcpy_d2h(target_toks, d_out_tokens, uint64_t(M_total) * sizeof(int32_t), stream);
            sync->record_and_sync(stream);
            mtp.has_pending_commit_h2d = false;
            if (screen_mtp && !head_screen.last_step_ok()) {
                ++head_screen_fallbacks;
                run_proj(weights.lm_head, d_mix, d_logits, M_total, V, H, /*use_pf_bufs=*/false);
                kern::sample_argmax_fast(*dev, stream, d_logits, d_sample_ws, d_out_tokens,
                                         M_total, V);
                dev->memcpy_d2h(target_toks, d_out_tokens, uint64_t(M_total) * sizeof(int32_t),
                                stream);
                sync->record_and_sync(stream);
            }

            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t d = eff_d[b];
                uint32_t acc = 0;
                for (uint32_t i = 0; i < d; ++i) {
                    if (drafts[b][i] == target_toks[win_off[b] + i]) {
                        ++acc;
                    } else {
                        break;
                    }
                }
                const int32_t bonus = target_toks[win_off[b] + acc];
                auto& res = out.results[b];
                res.drafted = d;
                res.accepted = acc;
                res.emitted.reserve(acc + 1u);
                for (uint32_t i = 0; i < acc; ++i) res.emitted.push_back(drafts[b][i]);
                res.emitted.push_back(bonus);
                commit_c[b] = acc + 1u;
            }
        } else if (fast_gpu_sparse) {
            fetch_sparse_dist(M_total, V);
            if (screen_mtp && !head_screen.last_step_ok()) {
                ++head_screen_fallbacks;
                run_proj(weights.lm_head, d_mix, d_logits, M_total, V, H, /*use_pf_bufs=*/false);
                launch_sparse_dist(M_total, V);
                fetch_sparse_dist(M_total, V);
            }
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t d = eff_d[b];
                auto& res = out.results[b];
                res.drafted = d;
                res.emitted.reserve(d + 1u);
                uint32_t acc = 0;
                if (batch[b].sample.temperature <= 0.0f) {
                    // Greedy (presence-penalised) row: exact argmax match, as on the host path.
                    int32_t bonus = 0;
                    bool rejected = false;
                    for (uint32_t i = 0; i < d; ++i) {
                        const int32_t target = dist_header(win_off[b] + i).argmax;
                        if (drafts[b][i] != target) {
                            bonus = target;
                            rejected = true;
                            break;
                        }
                        ++acc;
                    }
                    if (!rejected) bonus = dist_header(win_off[b] + d).argmax;
                    for (uint32_t i = 0; i < acc; ++i) res.emitted.push_back(drafts[b][i]);
                    res.emitted.push_back(bonus);
                } else {
                    bool rejected = false;
                    for (uint32_t i = 0; i < d; ++i) {
                        const spec::SparseDist p = dist_row(M_total, V, win_off[b] + i, b);
                        const spec::RejectionResult rr = spec::rejection_step_sparse(
                            p, draft_sparse[b][i], drafts[b][i], slot_rngs[b]);
                        if (!rr.accepted) {
                            res.emitted.push_back(rr.correction);
                            rejected = true;
                            break;
                        }
                        res.emitted.push_back(drafts[b][i]);
                        ++acc;
                    }
                    if (!rejected) {
                        const spec::SparseDist p_last = dist_row(M_total, V, win_off[b] + d, b);
                        res.emitted.push_back(spec::sample_categorical_sparse(p_last, slot_rngs[b]));
                    }
                }
                res.accepted = acc;
                commit_c[b] = acc + 1u;
            }
        } else {
            std::vector<float> vlogits(size_t(M_total) * V);
            dev->memcpy_d2h(vlogits.data(), d_logits, uint64_t(M_total) * V * sizeof(float),
                            stream);
            sync->record_and_sync(stream);
            mtp.has_pending_commit_h2d = false;

            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t d = eff_d[b];
                const uint32_t Mb = win_len[b];
                auto& res = out.results[b];
                res.drafted = d;
                if (return_logits) {
                    const float* base_l = vlogits.data() + size_t(win_off[b]) * V;
                    res.target_logits.assign(base_l, base_l + size_t(Mb) * V);
                }

                int32_t* seen_ptr = host_seen[b].empty() ? nullptr : host_seen[b].data();
                if (batch[b].sample.temperature <= 0.0f) {
                    const float pp = batch[b].sample.presence_penalty;
                    auto host_argmax = [&](uint32_t row) -> int32_t {
                        const float* lrow = vlogits.data() + size_t(row) * V;
                        float lmax = -3.0e38f;
                        int32_t best = 0;
                        for (uint32_t i = 0; i < V; ++i) {
                            float v = lrow[i];
                            if (pp != 0.0f && seen_ptr && seen_ptr[i] > 0) v -= pp;
                            if (v > lmax) {
                                lmax = v;
                                best = int32_t(i);
                            }
                        }
                        return best;
                    };
                    uint32_t acc = 0;
                    int32_t bonus = 0;
                    bool rejected = false;
                    for (uint32_t i = 0; i < d; ++i) {
                        const int32_t target = host_argmax(win_off[b] + i);
                        if (drafts[b][i] == target) {
                            ++acc;
                            if (batch[b].update_seen && seen_ptr && target >= 0 &&
                                uint32_t(target) < V) {
                                seen_ptr[size_t(target)] += 1;
                            }
                        } else {
                            bonus = target;
                            rejected = true;
                            break;
                        }
                    }
                    if (!rejected) {
                        bonus = host_argmax(win_off[b] + d);
                    }
                    res.accepted = acc;
                    res.emitted.reserve(acc + 1u);
                    for (uint32_t i = 0; i < acc; ++i) res.emitted.push_back(drafts[b][i]);
                    res.emitted.push_back(bonus);
                    commit_c[b] = acc + 1u;
                } else {
                    uint32_t acc = 0;
                    bool rejected = false;
                    res.emitted.reserve(d + 1u);
                    for (uint32_t i = 0; i < d; ++i) {
                        const float* lrow = vlogits.data() + size_t(win_off[b] + i) * V;
                        std::vector<double> p =
                            spec::filtered_probs(lrow, seen_ptr, V, batch[b].sample);
                        const spec::RejectionResult rr =
                            spec::rejection_step(p, draft_probs[b][i], drafts[b][i], slot_rngs[b]);
                        if (!rr.accepted) {
                            res.emitted.push_back(rr.correction);
                            rejected = true;
                            break;
                        }
                        res.emitted.push_back(drafts[b][i]);
                        ++acc;
                        if (batch[b].update_seen && seen_ptr && drafts[b][i] >= 0 &&
                            uint32_t(drafts[b][i]) < V) {
                            seen_ptr[size_t(drafts[b][i])] += 1;
                        }
                    }
                    if (!rejected) {
                        const float* lrow = vlogits.data() + size_t(win_off[b] + d) * V;
                        std::vector<double> p_last =
                            spec::filtered_probs(lrow, seen_ptr, V, batch[b].sample);
                        res.emitted.push_back(spec::sample_categorical(p_last, slot_rngs[b]));
                    }
                    res.accepted = acc;
                    commit_c[b] = acc + 1u;
                }
            }
        }

        db_guard.finish();

        // 6. Commit & rollback target state (bit-exact).
        if (mtp_prof) mtp_t_verify = MtpClk::now();
        if (spec.n_gdn_layers() > 0) {
            for (uint32_t b = 0; b < B; ++b) {
                gdn_spans[b].accept_c = commit_c[b];
                hvm->gdn_spans[b].accept_c = commit_c[b];
            }
            dev->memcpy_h2d(dvm->gdn_spans, hvm->gdn_spans,
                            uint64_t(B) * sizeof(kern::GdnVerifySpan), stream);
            auto emit_gdn_commit = [&]() {
                for (uint32_t il = 0; il < spec.n_layers; ++il) {
                    const detail::LayerWeights& lw = weights.layers[il];
                    if (lw.kind != LayerKind::Gdn) continue;
                    kern::gdn_commit_spans(*dev, stream, mtp.gdn_scratch_for_layer(lw.sub_idx),
                                           mtp.gdn_scratch_stride, states->buffer().dev,
                                           dvm->gdn_spans, states->slot_bytes(), sl.gdn_state_off,
                                           sl.mtp_gdn_state_off, sl.gdn_conv_off, lw.sub_idx, B,
                                           mtp.max_M_win, gdn_dims);
                }
            };
            if (cfg.use_hip_graph &&
                (!hybrid.expert_cache.is_hybrid() || hybrid_graph_enabled())) {
                const MtpRuntime::MtpGraphKey ckey{2u, B, B, false, 0u, MtpRuntime::kSampleHost,
                                                   false};
                run_mtp_graph(ckey, emit_gdn_commit);
            } else {
                emit_gdn_commit();
            }
        }

        // QSA rollback for any slot with partial accept (commit_c[b] < win_len[b])
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t slot = batch[b].slot;
            if (commit_c[b] < win_len[b]) {
                const uint64_t new_pos = base_pos[b] + commit_c[b];
                pool->rollback(slot, new_pos, stream);
                for (uint32_t il = 0; il < spec.n_layers; ++il) {
                    const detail::LayerWeights& lw = weights.layers[il];
                    if (lw.kind != LayerKind::Qsa) continue;
                    const kern::QsaConfig qcfg =
                        kern::QsaConfig::from_spec(spec, lw.sub_idx, cfg.kv_type);
                    const float* spec_idx_slot =
                        mtp.qsa_idx_for_layer(lw.sub_idx, cfg.max_batch) +
                        size_t(win_off[b]) * mtp.qsa_idx_row_dim;
                    kern::qsa_rollback_layer_state(*dev, stream, qcfg, pool_view, slot,
                                                   base_pos[b], new_pos, spec_idx_slot, win_len[b]);
                }
            }
        }

        // PLE commit (restore+replay CPU hasher on partial accept, advance GPU conv state by c_b)
        if (spec.ple.present) {
            std::vector<int64_t> dummy_rows(spec.ple.n_heads);
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t slot = batch[b].slot;
                if (commit_c[b] < win_len[b]) {
                    ple_hashers[slot]->restore(ple_hash_snap[b]);
                    for (uint32_t t = 0; t < commit_c[b]; ++t) {
                        ple_hashers[slot]->push_and_rows(
                            int64_t(all_win_tokens[win_off[b] + t]), dummy_rows.data());
                    }
                }
                kern::ple_conv_state_advance(
                    *dev, stream, mtp.d_verify_ple_nconv + size_t(win_off[b]) * hcd,
                    states->section_ptr(slot, sl.ple_conv_off), commit_c[b], hc, H,
                    sl.ple_conv_len);
            }
        }

        // Update d_slot_seen for all emitted tokens across slots with update_seen == true
        {
            auto* s_slots = static_cast<uint32_t*>(mtp.h_seen_slots.host);
            auto* s_toks = static_cast<int32_t*>(mtp.h_seen_tokens.host);
            uint32_t cnt = 0;
            for (uint32_t b = 0; b < B; ++b) {
                if (!batch[b].update_seen) continue;
                for (int32_t tok : out.results[b].emitted) {
                    s_slots[cnt] = batch[b].slot;
                    s_toks[cnt] = tok;
                    ++cnt;
                }
            }
            if (cnt > 0u) {
                dev->memcpy_h2d(mtp.d_seen_slots, s_slots, uint64_t(cnt) * sizeof(uint32_t), stream);
                dev->memcpy_h2d(mtp.d_seen_tokens, s_toks, uint64_t(cnt) * sizeof(int32_t), stream);
                detail::hip_increment_seen_list_i32(stream, d_slot_seen, mtp.d_seen_slots,
                                                    mtp.d_seen_tokens, cnt, V);
            }
        }

        // 7. Rollback MTP cache to base_pos[b] and re-extend over all committed tokens
        //    with target pre-final-mixer hiddens (kv/indexer only; no MoE/LM-head needed!).
        if (mtp_prof) {
            sync->record_and_sync(stream);
            mtp.has_pending_commit_h2d = false;
            mtp_t_commit = MtpClk::now();
        }
        uint32_t M_ext = 0;
        uint32_t ext_max_nc = 0;
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t slot = batch[b].slot;
            if (mtp_drafted[b] && !drafts[b].empty()) {
                mtp.pool->rollback(slot, base_pos[b], stream);
                kern::qsa_rollback_layer_state(*dev, stream, mtp_qcfg, mtp.pool_view, slot,
                                               base_pos[b], base_pos[b], nullptr, 0u);
            }
            if (!mtp.pool->append(slot, commit_c[b])) {
                sync->record_and_sync(stream);
                mtp.has_pending_commit_h2d = false;
                throw std::runtime_error(
                    "engine::speculative_step: MTP KV pool capacity exceeded on extend");
            }
            const int64_t rd = slot_rope_delta[slot];
            kern::QsaVerifySpan esp{};
            esp.slot = slot;
            esp.tok_off = M_ext;
            esp.M = commit_c[b];
            esp.open_blk_pos_valid = mtp_open_blk_valid[slot] ? 1u : 0u;
            esp.pos_start = base_pos[b];
            esp.rope_delta = rd;
            esp.open_blk_pos_t = mtp_open_blk_pos[slot][0];
            esp.open_blk_pos_h = mtp_open_blk_pos[slot][1];
            esp.open_blk_pos_w = mtp_open_blk_pos[slot][2];
            hvm->qsa_spans[b] = esp;
            for (uint32_t u = 0; u < commit_c[b]; ++u) {
                const uint32_t m = M_ext + u;
                const uint64_t pos = base_pos[b] + u;
                const uint32_t nc = uint32_t((pos + 1ull) / kQsaBlockSize);
                const uint32_t tl = uint32_t((pos + 1ull) % kQsaBlockSize);
                ext_max_nc = std::max(ext_max_nc, nc);
                kern::QsaTokMeta tm{};
                tm.slot = slot;
                tm.slot_idx = b;
                tm.pos = pos;
                tm.n_complete = nc;
                tm.tail_len = tl;
                tm.rope_delta = rd;
                hvm->qsa_tok_meta[m] = tm;
            }
            M_ext += commit_c[b];
        }
        dev->memcpy_h2d(dvm->qsa_spans, hvm->qsa_spans, uint64_t(B) * sizeof(kern::QsaVerifySpan),
                        stream);
        dev->memcpy_h2d(dvm->qsa_tok_meta, hvm->qsa_tok_meta,
                        uint64_t(M_ext) * sizeof(kern::QsaTokMeta), stream);

        // Assemble committed token embeddings [M_ext][H] and shifted target hiddens [M_ext][hcd],
        // and update mtp.d_last_hidden[slot_b] to the target hidden at base_pos[b] + accepted_b.
        {
            float* emb_dst = static_cast<float*>(mtp.h_ext_embd.host);
            uint32_t ext_off = 0;
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t slot = batch[b].slot;
                const uint32_t cb = commit_c[b];
                for (uint32_t t = 0; t < cb; ++t) {
                    embed_single_to_host(all_win_tokens[win_off[b] + t],
                                         emb_dst + size_t(ext_off + t) * H);
                }
                float* slot_last_h = mtp.d_last_hidden + size_t(slot) * hcd;
                // Row 0 of slot b's extend consumes hidden_before (slot_last_h)
                dev->memcpy_d2d(mtp.d_carry_hidden + size_t(ext_off) * hcd, slot_last_h,
                                uint64_t(hcd) * sizeof(float), stream);
                // Rows 1..cb-1 consume target hiddens [win_off[b] .. win_off[b] + cb - 2]
                if (cb > 1u) {
                    dev->memcpy_d2d(mtp.d_carry_hidden + size_t(ext_off + 1u) * hcd,
                                    mtp.d_verify_hiddens + size_t(win_off[b]) * hcd,
                                    uint64_t(cb - 1u) * hcd * sizeof(float), stream);
                }
                // Save target hidden at accepted_b (= cb - 1) for next round's hidden_before
                dev->memcpy_d2d(slot_last_h,
                                mtp.d_verify_hiddens + size_t(win_off[b] + cb - 1u) * hcd,
                                uint64_t(hcd) * sizeof(float), stream);
                ext_off += cb;
            }
            dev->memcpy_h2d(mtp.d_e_emb, emb_dst, uint64_t(M_ext) * H * sizeof(float), stream);
        }
        if (mtp.ev_commit_h2d_done) {
            dev->record_event(mtp.ev_commit_h2d_done, stream);
            mtp.has_pending_commit_h2d = true;
        }

        const bool ext_sparse = (ext_max_nc > qsa_budget);
        const uint32_t ext_bkt =
            ext_sparse ? kern::qsa_block_bucket(ext_max_nc, max_blocks_cap) : 0u;
        run_mtp_layer(M_ext, nullptr, B, mtp.d_carry_hidden,
                      /*compute_post_and_logits=*/false, nullptr, /*graph_qsa=*/false, ext_sparse,
                      ext_bkt, /*verify_graph_qsa=*/true);
        if (mtp_prof) {
            sync->record_and_sync(stream);
            mtp.has_pending_commit_h2d = false;
            mtp_t_ext = MtpClk::now();
            auto ms = [](MtpClk::time_point a, MtpClk::time_point b) {
                return std::chrono::duration<double, std::milli>(b - a).count();
            };
            uint32_t tot_em = 0, tot_dr = 0, tot_ac = 0;
            for (const auto& r : out.results) {
                tot_em += uint32_t(r.emitted.size());
                tot_dr += r.drafted;
                tot_ac += r.accepted;
            }
            std::fprintf(stderr,
                         "[mtp-prof] B=%u M_tot=%u M_ext=%u mode=%u | draft=%.2f verify=%.2f "
                         "(embed=%.2f ple=%.2f launch=%.2f wait=%.2f) commit=%.2f ext=%.2f "
                         "total=%.2f ms | acc=%u/%u em=%u\n",
                         B, M_total, M_ext, unsigned(graph_sample_mode), ms(mtp_t0, mtp_t_draft),
                         ms(mtp_t_draft, mtp_t_verify), ms(mtp_t_draft, mtp_t_vembed),
                         ms(mtp_t_vembed, mtp_t_vple), ms(mtp_t_vple, mtp_t_vlaunch),
                         ms(mtp_t_vlaunch, mtp_t_verify),
                         ms(mtp_t_verify, mtp_t_commit), ms(mtp_t_commit, mtp_t_ext),
                         ms(mtp_t0, mtp_t_ext), tot_ac, tot_dr, tot_em);
        }

        // 8. Update slot_steps, open-block positions, hardware cost model, and adaptive draft depth.
        const bool round_captured = (graph_capture_count != captures_before);
        if (cfg.mtp_adaptive && !return_logits && !any_override) {
            mtp.total_adaptive_rounds += 1u;
            if (!round_captured && !any_suffix) {
                bool uniform = true;
                const uint32_t d0 = out.results[0].drafted;
                for (uint32_t b = 1; b < B; ++b) {
                    if (out.results[b].drafted != d0) { uniform = false; break; }
                }
                if (uniform && d0 <= 5u) {
                    const double round_ms =
                        std::chrono::duration<double, std::milli>(MtpClk::now() - mtp_t0).count();
                    const double per_slot_ms = round_ms / double(B);
                    spec_stats.timed_rounds += 1u;
                    spec_stats.round_ms += round_ms;
                    if (mtp.round_n[bi_cost][d0] == 0u) {
                        mtp.round_ms_ema[bi_cost][d0] = per_slot_ms;
                    } else if (mtp.round_n[bi_cost][d0] == 1u) {
                        mtp.round_ms_ema[bi_cost][d0] =
                            0.5 * mtp.round_ms_ema[bi_cost][d0] + 0.5 * per_slot_ms;
                    } else {
                        mtp.round_ms_ema[bi_cost][d0] =
                            0.85 * mtp.round_ms_ema[bi_cost][d0] + 0.15 * per_slot_ms;
                    }
                    mtp.round_n[bi_cost][d0] += 1u;
                    if (d0 == 0u) {
                        mtp.rounds_since_base_reprobe[bi_cost] = 0u;
                    } else {
                        mtp.rounds_since_base_reprobe[bi_cost] += 1u;
                    }
                }
            }
        }

        auto expected_toks = [](uint32_t cd, double p) -> double {
            double sum = 1.0;
            double pw = p;
            for (uint32_t j = 0; j < cd; ++j) {
                sum += pw;
                pw *= p;
            }
            return sum;
        };

        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t slot = batch[b].slot;
            const uint64_t new_pos = base_pos[b] + commit_c[b];
            if ((new_pos % kQsaBlockSize) == 0ull) {
                slot_open_blk_valid[slot] = 0u;
            } else {
                const uint64_t open_start = (new_pos / kQsaBlockSize) * kQsaBlockSize;
                if (open_start >= base_pos[b]) {
                    const int32_t p = int32_t(int64_t(open_start) + slot_rope_delta[slot]);
                    slot_open_blk_pos[slot] = {p, p, p};
                    slot_open_blk_valid[slot] = 1u;
                }
            }
            mtp_open_blk_pos[slot] = slot_open_blk_pos[slot];
            mtp_open_blk_valid[slot] = slot_open_blk_valid[slot];
            slot_steps[slot] += commit_c[b];
            for (uint32_t t = 0; t < commit_c[b]; ++t) {
                record_slot_token(slot, all_win_tokens[win_off[b] + t]);
            }
            if (cfg.mtp_adaptive && batch[b].draft_override < 0 && !used_suffix[b]) {
                const uint32_t d = out.results[b].drafted;
                if (d > 0u) {
                    // Exact unbiased geometric MLE for per-position acceptance probability q:
                    // only min(accepted + 1, d) positions were actually tested (positions after
                    // the first rejection are never evaluated), avoiding the E[acc]/d downward bias.
                    const uint32_t trials = std::min<uint32_t>(out.results[b].accepted + 1u, d);
                    mtp.slot_acc_ema[slot] =
                        0.92f * mtp.slot_acc_ema[slot] + float(out.results[b].accepted);
                    mtp.slot_draft_ema[slot] =
                        0.92f * mtp.slot_draft_ema[slot] + float(trials);
                    mtp.slot_ema[slot] =
                        mtp.slot_acc_ema[slot] / std::max(1e-3f, mtp.slot_draft_ema[slot]);
                    mtp.slot_skip_rounds[slot] = 0u;
                } else {
                    mtp.slot_skip_rounds[slot] += 1u;
                }
                const float ema = mtp.slot_ema[slot];
                // Calibrated bucket: explore up to mtp_max_draft (the per-round clamp keeps
                // sum(1 + d_b) <= max_batch). Uncalibrated: no decision is taken here (warmup).
                const bool cal_ready = bucket_calibrated(bi_cost);
                const uint32_t max_d_cap = cfg.mtp_max_draft;
                uint32_t next_d = 0u;
                if (cal_ready) {
                    // Self-calibrated throughput optimization: maximize E[tok/round] / measured_ms[d].
                    const double p = std::clamp(double(ema), 0.05, 0.99);
                    double best_tps = 1.0 / std::max(0.05, mtp.round_ms_ema[bi_cost][0]);
                    uint32_t best_d = 0u;
                    for (uint32_t cd = 1u; cd <= max_d_cap; ++cd) {
                        if (mtp.round_n[bi_cost][cd] > 0u) {
                            const double tps =
                                expected_toks(cd, p) / std::max(0.05, mtp.round_ms_ema[bi_cost][cd]);
                            if (tps > best_tps * 1.01) {
                                best_tps = tps;
                                best_d = cd;
                            }
                        } else {
                            // Explore cd >= 3 only if cd-1 is winning and marginal gain exceeds
                            // the true marginal per-draft slope (ms[cd-1] / ms[cd-2] for cd>=3).
                            if (best_d == cd - 1u && cd >= 3u) {
                                const double marginal_gain =
                                    expected_toks(cd, p) / expected_toks(cd - 1u, p);
                                const double marginal_slope =
                                    mtp.round_ms_ema[bi_cost][cd - 1u] /
                                    std::max(0.05, mtp.round_ms_ema[bi_cost][cd - 2u]);
                                if (marginal_gain > std::max(1.03, marginal_slope * 1.01)) {
                                    best_d = cd;
                                }
                            }
                            break;
                        }
                    }
                    next_d = best_d;
                    if (next_d == 0u) {
                        if (d > 0u) {
                            mtp.slot_skip_limit[slot] =
                                std::min<uint32_t>(48u, mtp.slot_skip_limit[slot] * 2u);
                        }
                    } else {
                        mtp.slot_skip_limit[slot] = 12u;
                    }
                } else {
                    // Warmup fallback before calibration completes (first 2-4 tokens).
                    if (B == 1u) {
                        if (ema >= 0.90f) next_d = std::min<uint32_t>(5u, cfg.mtp_max_draft);
                        else if (ema >= 0.85f) next_d = std::min<uint32_t>(4u, cfg.mtp_max_draft);
                        else if (ema >= 0.78f) next_d = std::min<uint32_t>(3u, cfg.mtp_max_draft);
                        else if (ema >= 0.45f) next_d = std::min<uint32_t>(2u, cfg.mtp_max_draft);
                        else if (ema >= 0.15f) next_d = std::min<uint32_t>(1u, cfg.mtp_max_draft);
                    } else if (B == 2u) {
                        if (ema >= 0.65f) next_d = std::min<uint32_t>(2u, cfg.mtp_max_draft);
                        else if (ema >= 0.20f) next_d = std::min<uint32_t>(1u, cfg.mtp_max_draft);
                    } else {
                        if (ema >= 0.88f) next_d = std::min<uint32_t>(2u, cfg.mtp_max_draft);
                        else if (ema >= 0.25f) next_d = std::min<uint32_t>(1u, cfg.mtp_max_draft);
                    }
                }
                mtp.slot_cur_draft[slot] = next_d;
            }
        }

        spec_stats.rounds += B;
        uint32_t max_win_mtp = 1u;
        for (uint32_t b = 0; b < B; ++b) {
            spec_stats.drafted_tokens += out.results[b].drafted;
            spec_stats.accepted_tokens += out.results[b].accepted;
            spec_stats.emitted_tokens += uint64_t(out.results[b].emitted.size());
            max_win_mtp = std::max<uint32_t>(max_win_mtp, 1u + out.results[b].drafted);
        }
        spec_stats.last_verify_B = max_win_mtp;

        return out;
    }

    uint64_t model_fingerprint() const {
        uint64_t h = 0x5157454E34454D42ull; // "QWEN4EMB"
        auto fold = [&](uint64_t v) { h = mix_seed(h, v, 0x9E3779B97F4A7C15ull); };
        fold(spec.n_layers);
        fold(spec.hidden);
        fold(spec.vocab);
        fold(spec.n_experts);
        fold(spec.n_experts_used);
        fold(spec.f_expert);
        fold(spec.hc_streams);
        fold(spec.gdn_v_heads);
        fold(spec.qsa_heads);
        fold(spec.qsa_kv_heads);
        fold(spec.qsa_head_dim);
        fold(spec.qsa_head_dim_v);
        fold(spec.ple.present ? spec.ple.total_rows : 0ull);
        // Container identity: GGUF folds descriptors + sampled payload bytes, FITQ folds
        // meta.weights_sha256 — a same-architecture fine-tune never reuses stale KV.
        fold(uint64_t(uint8_t(weight_src->kind())));
        fold(weight_src->weights_fingerprint());
        if (!cfg.ngram_table_path.empty() && ngram_gather) {
            fold(uint64_t(uint32_t(ngram_gather->type())));
            fold(ngram_gather->n_rows());
            fold(ngram_gather->row_bytes());
            for (unsigned char ch : cfg.ngram_table_path) fold(uint64_t(ch));
        }
        return h;
    }

    // Pack one canonical KV page (identical to VramOnly layout) into `dst_page` on host.
    // Works for both VramOnly and HostTiered, keeping `.embkv` snapshots 100% cross-tier compatible.
    void read_kv_page_to_host(const TokenPool& tp, uint32_t slot, uint32_t p,
                              uint8_t* dst_page) const {
        const KvLayout& kl = tp.layout();
        if (!tp.host_tiered()) {
            const int32_t base = tp.page_base(slot, p);
            dev->memcpy_d2h(dst_page, tp.page_ptr(base), kl.page_bytes, stream);
            return;
        }
        std::memset(dst_page, 0, size_t(kl.page_bytes));
        const uint32_t bpp = kl.blocks_per_page;
        const uint64_t blk0 = uint64_t(p) * bpp;
        const uint32_t n_blks = (blk0 < tp.max_blocks())
            ? uint32_t(std::min<uint64_t>(bpp, tp.max_blocks() - blk0))
            : 0u;
        const uint64_t k4 = 4ull * kl.k_tok_bytes;
        const uint64_t v4 = 4ull * kl.v_tok_bytes;
        const uint64_t bk_row_bytes = uint64_t(kl.bkey_rec_bytes);
        for (uint32_t l = 0; l < kl.qsa_layers; ++l) {
            // Per-block addressing via the pool helpers: the shared host layout
            // adds the slot's span start (legacy keeps [slot][layer] addressing).
            // A nullptr (bad/out-of-span block) leaves the zero-filled page bytes.
            for (uint32_t b = 0; b < n_blks; ++b) {
                const uint8_t* cb = tp.cold_block_host(slot, l, blk0 + b);
                if (cb != nullptr) {
                    std::memcpy(dst_page + tp.k_off(l, b * 4u), cb, size_t(k4));
                    std::memcpy(dst_page + tp.v_off(l, b * 4u), cb + k4, size_t(v4));
                }
                const uint8_t* bk_src = tp.bkey_block_dev(slot, l, blk0 + b);
                if (bk_src != nullptr) {
                    dev->memcpy_d2h(dst_page + tp.bkey_off(l, b), bk_src, bk_row_bytes, stream);
                }
            }
        }
    }

    // Unpack one canonical KV page from `src_page` on host into `tp` (VramOnly or HostTiered).
    void write_kv_page_from_host(TokenPool& tp, uint32_t slot, uint32_t p,
                                 const uint8_t* src_page) {
        const KvLayout& kl = tp.layout();
        if (!tp.host_tiered()) {
            const int32_t base = tp.page_base(slot, p);
            dev->memcpy_h2d(tp.page_ptr(base), src_page, kl.page_bytes, stream);
            return;
        }
        const uint32_t bpp = kl.blocks_per_page;
        const uint64_t blk0 = uint64_t(p) * bpp;
        const uint32_t n_blks = (blk0 < tp.max_blocks())
            ? uint32_t(std::min<uint64_t>(bpp, tp.max_blocks() - blk0))
            : 0u;
        const uint64_t k4 = 4ull * kl.k_tok_bytes;
        const uint64_t v4 = 4ull * kl.v_tok_bytes;
        const uint64_t bk_row_bytes = uint64_t(kl.bkey_rec_bytes);
        for (uint32_t l = 0; l < kl.qsa_layers; ++l) {
            // Per-block addressing via the pool helpers (see read_kv_page_to_host).
            // Callers must have claimed the slot's span first (reset_slot +
            // append(pos)); a nullptr block is skipped rather than written.
            for (uint32_t b = 0; b < n_blks; ++b) {
                uint8_t* cb = tp.cold_block_host(slot, l, blk0 + b);
                if (cb != nullptr) {
                    std::memcpy(cb, src_page + tp.k_off(l, b * 4u), size_t(k4));
                    std::memcpy(cb + k4, src_page + tp.v_off(l, b * 4u), size_t(v4));
                }
                uint8_t* bk_dst = tp.bkey_block_dev(slot, l, blk0 + b);
                if (bk_dst != nullptr) {
                    dev->memcpy_h2d(bk_dst, src_page + tp.bkey_off(l, b), bk_row_bytes, stream);
                }
            }
        }
    }

    void ensure_snap_stage() const {
        if (snap_stage_chunk != 0u) return;
        // Pipelining granularity (not a hardware constant): large enough to amortise a copy
        // launch, and >= one KV page / vocab row so the HostTiered bounce path fits.
        uint64_t c = 32ull << 20;
        c = std::max<uint64_t>(c, pool->layout().page_bytes);
        if (mtp.enabled) c = std::max<uint64_t>(c, mtp.pool->layout().page_bytes);
        c = std::max<uint64_t>(c, uint64_t(spec.vocab) * sizeof(int32_t));
        c = (c + 4095u) / 4096u * 4096u;
        for (int i = 0; i < 2; ++i) {
            snap_stage[i] = dev->alloc_host(c, "snapshot.stage" + std::to_string(i));
            snap_stage_ev[i] = dev->make_event();
        }
        snap_stage_chunk = c;
    }

    // GPU -> pageable host through the pinned double buffer: chunk i+1's DMA overlaps the CPU
    // copy-out of chunk i. Segments may be split across chunks. Returns after all data landed.
    void d2h_staged(const std::vector<StageSeg>& segs) const {
        ensure_snap_stage();
        struct Item { uint8_t* dst; uint64_t off; uint64_t n; };
        std::vector<Item> pend[2];
        bool live[2] = {false, false};
        auto drain = [&](uint32_t b) {
            if (!live[b]) return;
            dev->sync_event(snap_stage_ev[b]);
            const auto* st = static_cast<const uint8_t*>(snap_stage[b].host);
            for (const auto& it : pend[b]) std::memcpy(it.dst, st + it.off, size_t(it.n));
            pend[b].clear();
            live[b] = false;
        };
        size_t si = 0;
        uint64_t so = 0;
        uint32_t b = 0;
        while (si < segs.size()) {
            drain(b);
            auto* st = static_cast<uint8_t*>(snap_stage[b].host);
            uint64_t used = 0;
            while (si < segs.size() && used < snap_stage_chunk) {
                const StageSeg& sg = segs[si];
                if (sg.bytes == 0u) { ++si; so = 0; continue; }
                const uint64_t n = std::min<uint64_t>(sg.bytes - so, snap_stage_chunk - used);
                dev->memcpy_d2h(st + used, sg.dev_src + so, n, stream);
                pend[b].push_back(Item{sg.host + so, used, n});
                used += n;
                so += n;
                if (so == sg.bytes) { ++si; so = 0; }
            }
            if (used > 0u) {
                dev->record_event(snap_stage_ev[b], stream);
                live[b] = true;
            }
            b ^= 1u;
        }
        drain(b);
        drain(b ^ 1u);
    }

    // Pageable host -> GPU through the pinned double buffer (CPU fill of chunk i+1 overlaps
    // the DMA of chunk i). All copies are enqueued on `stream`; callers finish with a single
    // stream-level sync (record_and_sync / sync_stream) before reusing the staging buffers or
    // returning to the caller.
    void h2d_staged(const std::vector<StageSeg>& segs) {
        ensure_snap_stage();
        bool live[2] = {false, false};
        size_t si = 0;
        uint64_t so = 0;
        uint32_t b = 0;
        while (si < segs.size()) {
            if (live[b]) {
                dev->sync_event(snap_stage_ev[b]);
                live[b] = false;
            }
            auto* st = static_cast<uint8_t*>(snap_stage[b].host);
            uint64_t used = 0;
            while (si < segs.size() && used < snap_stage_chunk) {
                const StageSeg& sg = segs[si];
                if (sg.bytes == 0u) { ++si; so = 0; continue; }
                const uint64_t n = std::min<uint64_t>(sg.bytes - so, snap_stage_chunk - used);
                std::memcpy(st + used, sg.host_src + so, size_t(n));
                dev->memcpy_h2d(sg.dev_dst + so, st + used, n, stream);
                used += n;
                so += n;
                if (so == sg.bytes) { ++si; so = 0; }
            }
            if (used > 0u) {
                dev->record_event(snap_stage_ev[b], stream);
                live[b] = true;
            }
            b ^= 1u;
        }
        // Callers (restore_slot_snapshot / fork_slot_prefix) finish with one stream-level
        // sync, which also guarantees these DMA reads from the pinned staging buffers are done
        // before the buffers are reused by the next call.
    }

    static StageSeg seg_d2h(void* host, const void* dev_src, uint64_t bytes) {
        StageSeg sg{};
        sg.host = static_cast<uint8_t*>(host);
        sg.dev_src = static_cast<const uint8_t*>(dev_src);
        sg.bytes = bytes;
        return sg;
    }
    static StageSeg seg_h2d(void* dev_dst, const void* host_src, uint64_t bytes) {
        StageSeg sg{};
        sg.dev_dst = static_cast<uint8_t*>(dev_dst);
        sg.host_src = static_cast<const uint8_t*>(host_src);
        sg.bytes = bytes;
        return sg;
    }

    SlotSnapshot save_slot_snapshot(uint32_t slot, const std::vector<int32_t>& tokens) const {
        if (slot >= cfg.max_slots) {
            throw std::runtime_error("engine::save_slot_snapshot: bad slot " + std::to_string(slot));
        }
        sync->record_and_sync(stream);
        const uint64_t pos = pool->pos(slot);
        if (tokens.size() != pos) {
            throw std::runtime_error("engine::save_slot_snapshot: tokens.size() (" +
                                     std::to_string(tokens.size()) + ") != slot_pos (" +
                                     std::to_string(pos) + ")");
        }

        SlotSnapshot snap{};
        snap.model_fingerprint = model_fingerprint();
        snap.kv_type = cfg.kv_type;
        snap.pos = pos;
        snap.slot_steps = slot_steps[slot];
        snap.rope_delta = slot_rope_delta[slot];
        snap.open_blk_pos = slot_open_blk_pos[slot];
        snap.open_blk_valid = slot_open_blk_valid[slot];
        snap.mtp_open_blk_pos = mtp_open_blk_pos[slot];
        snap.mtp_open_blk_valid = mtp_open_blk_valid[slot];
        snap.has_mtp = mtp.enabled;
        snap.has_dflash2 = dflash.enabled;
        snap.tokens = tokens;
        if (spec.ple.present && ple_hashers[slot]) {
            snap.ple_hist = ple_hashers[slot]->snapshot();
        }

        std::vector<StageSeg> segs;
        snap.seen_counts.resize(spec.vocab);
        segs.push_back(seg_d2h(snap.seen_counts.data(), d_slot_seen + size_t(slot) * spec.vocab,
                               uint64_t(spec.vocab) * sizeof(int32_t)));
        snap.slot_state.resize(states->slot_bytes());
        segs.push_back(seg_d2h(snap.slot_state.data(), states->slot_ptr(slot), states->slot_bytes()));

        const uint64_t pbytes = pool->layout().page_bytes;
        const uint32_t npages = (pos > 0u) ? pool->layout().pages_for(pos) : 0u;
        snap.kv_page_bytes = pbytes;
        snap.kv_pages.resize(uint64_t(npages) * pbytes);
        if (!pool->host_tiered()) {
            for (uint32_t p = 0; p < npages; ++p) {
                segs.push_back(seg_d2h(snap.kv_pages.data() + uint64_t(p) * pbytes,
                                       pool->page_ptr(pool->page_base(slot, p)), pbytes));
            }
        }

        uint32_t mnpages = 0;
        uint64_t mpbytes = 0;
        if (mtp.enabled) {
            snap.mtp_slot_state.resize(mtp.states->slot_bytes());
            segs.push_back(seg_d2h(snap.mtp_slot_state.data(), mtp.states->slot_ptr(slot),
                                   mtp.states->slot_bytes()));
            snap.mtp_last_hidden.resize(spec.hc_dim);
            segs.push_back(seg_d2h(snap.mtp_last_hidden.data(),
                                   mtp.d_last_hidden + size_t(slot) * spec.hc_dim,
                                   uint64_t(spec.hc_dim) * sizeof(float)));
            mpbytes = mtp.pool->layout().page_bytes;
            mnpages = (pos > 0u) ? mtp.pool->layout().pages_for(pos) : 0u;
            snap.mtp_kv_page_bytes = mpbytes;
            snap.mtp_kv_pages.resize(uint64_t(mnpages) * mpbytes);
            if (!mtp.pool->host_tiered()) {
                for (uint32_t p = 0; p < mnpages; ++p) {
                    segs.push_back(seg_d2h(snap.mtp_kv_pages.data() + uint64_t(p) * mpbytes,
                                           mtp.pool->page_ptr(mtp.pool->page_base(slot, p)),
                                           mpbytes));
                }
            }
        }
        if (dflash.enabled) {
            snap.dflash2_kv_len = dflash.slot_meta_host[slot].kv_len;
            snap.dflash2_kv_pos = dflash.slot_kv_pos_u64[slot];
            snap.dflash2_kv_ring.resize(dflash.ring_slot_bytes);
            segs.push_back(seg_d2h(snap.dflash2_kv_ring.data(), dflash.slot_ring_ptr(slot),
                                   dflash.ring_slot_bytes));
        }
        d2h_staged(segs);
        // HostTiered pages: the K/V cold store is already host memory (CPU copy) and only the
        // small decoupled block keys come from VRAM.
        if (pool->host_tiered()) {
            for (uint32_t p = 0; p < npages; ++p) {
                read_kv_page_to_host(*pool, slot, p, snap.kv_pages.data() + uint64_t(p) * pbytes);
            }
        }
        if (mtp.enabled && mtp.pool->host_tiered()) {
            for (uint32_t p = 0; p < mnpages; ++p) {
                read_kv_page_to_host(*mtp.pool, slot, p,
                                     snap.mtp_kv_pages.data() + uint64_t(p) * mpbytes);
            }
        }
        sync->record_and_sync(stream);
        return snap;
    }

    void restore_slot_snapshot(uint32_t slot, const SlotSnapshot& snap) {
        if (slot >= cfg.max_slots) {
            throw std::runtime_error("engine::restore_slot_snapshot: bad slot " + std::to_string(slot));
        }
        if (snap.model_fingerprint != model_fingerprint() || snap.kv_type != cfg.kv_type ||
            snap.has_mtp != mtp.enabled) {
            throw std::runtime_error("engine::restore_slot_snapshot: snapshot model/kv/mtp mismatch");
        }
        const SlotStateLayout plain_sl = slot_state_layout_for(spec, false);
        const SlotStateLayout spec_sl = slot_state_layout_for(spec, true);
        const bool exact_state_sz = (snap.slot_state.size() == states->slot_bytes());
        const bool cross_state_sz =
            !mtp.enabled &&
            (snap.slot_state.size() == plain_sl.total_bytes ||
             snap.slot_state.size() == spec_sl.total_bytes);
        if ((!exact_state_sz && !cross_state_sz) ||
            snap.seen_counts.size() != spec.vocab ||
            snap.kv_page_bytes != pool->layout().page_bytes) {
            throw std::runtime_error("engine::restore_slot_snapshot: snapshot layout size mismatch");
        }
        std::vector<uint8_t> remapped_state;
        const uint8_t* state_src_ptr = snap.slot_state.data();
        if (!exact_state_sz) {
            const SlotStateLayout& src_sl =
                (snap.slot_state.size() == plain_sl.total_bytes) ? plain_sl : spec_sl;
            const SlotStateLayout& dst_sl = states->layout();
            remapped_state.assign(size_t(states->slot_bytes()), 0u);
            auto cp_sec = [&](uint64_t doff, uint64_t soff, uint64_t n) {
                if (n) std::memcpy(remapped_state.data() + doff, snap.slot_state.data() + soff, size_t(n));
            };
            cp_sec(dst_sl.position_off, src_sl.position_off, 8ull);
            cp_sec(dst_sl.ple_hist_off, src_sl.ple_hist_off, dst_sl.ple_hist_bytes);
            cp_sec(dst_sl.gdn_state_off, src_sl.gdn_state_off, dst_sl.gdn_state_bytes);
            cp_sec(dst_sl.gdn_conv_off, src_sl.gdn_conv_off, dst_sl.gdn_conv_bytes);
            cp_sec(dst_sl.ple_conv_off, src_sl.ple_conv_off, dst_sl.ple_conv_bytes);
            cp_sec(dst_sl.open_keys_off, src_sl.open_keys_off, dst_sl.open_keys_bytes);
            state_src_ptr = remapped_state.data();
        }
        const uint32_t npages = (snap.pos > 0u) ? pool->layout().pages_for(snap.pos) : 0u;
        if (snap.kv_pages.size() != uint64_t(npages) * snap.kv_page_bytes) {
            throw std::runtime_error("engine::restore_slot_snapshot: truncated KV pages");
        }
        uint32_t mnpages = 0;
        if (mtp.enabled) {
            if (snap.mtp_slot_state.size() != mtp.states->slot_bytes() ||
                snap.mtp_last_hidden.size() != spec.hc_dim ||
                snap.mtp_kv_page_bytes != mtp.pool->layout().page_bytes) {
                throw std::runtime_error("engine::restore_slot_snapshot: MTP snapshot layout mismatch");
            }
            mnpages = (snap.pos > 0u) ? mtp.pool->layout().pages_for(snap.pos) : 0u;
            if (snap.mtp_kv_pages.size() != uint64_t(mnpages) * snap.mtp_kv_page_bytes) {
                throw std::runtime_error("engine::restore_slot_snapshot: truncated MTP KV pages");
            }
        }

        reset_slot(slot);
        if (snap.pos > 0u) {
            if (!pool->append(slot, snap.pos)) {
                throw std::runtime_error("engine::restore_slot_snapshot: KV pool capacity exceeded");
            }
            if (mtp.enabled && !mtp.pool->append(slot, snap.pos)) {
                pool->free_slot(slot);
                throw std::runtime_error("engine::restore_slot_snapshot: MTP KV pool capacity exceeded");
            }
        }

        std::vector<StageSeg> segs;
        segs.push_back(seg_h2d(d_slot_seen + size_t(slot) * spec.vocab, snap.seen_counts.data(),
                               uint64_t(spec.vocab) * sizeof(int32_t)));
        segs.push_back(seg_h2d(states->slot_ptr(slot), state_src_ptr, states->slot_bytes()));
        if (!pool->host_tiered()) {
            for (uint32_t p = 0; p < npages; ++p) {
                segs.push_back(seg_h2d(pool->page_ptr(pool->page_base(slot, p)),
                                       snap.kv_pages.data() + uint64_t(p) * snap.kv_page_bytes,
                                       snap.kv_page_bytes));
            }
        }
        if (mtp.enabled) {
            segs.push_back(seg_h2d(mtp.states->slot_ptr(slot), snap.mtp_slot_state.data(),
                                   mtp.states->slot_bytes()));
            segs.push_back(seg_h2d(mtp.d_last_hidden + size_t(slot) * spec.hc_dim,
                                   snap.mtp_last_hidden.data(),
                                   uint64_t(spec.hc_dim) * sizeof(float)));
            if (!mtp.pool->host_tiered()) {
                for (uint32_t p = 0; p < mnpages; ++p) {
                    segs.push_back(seg_h2d(mtp.pool->page_ptr(mtp.pool->page_base(slot, p)),
                                           snap.mtp_kv_pages.data() +
                                               uint64_t(p) * snap.mtp_kv_page_bytes,
                                           snap.mtp_kv_page_bytes));
                }
            }
        }
        if (dflash.enabled && snap.has_dflash2 &&
            snap.dflash2_kv_ring.size() == dflash.ring_slot_bytes) {
            segs.push_back(seg_h2d(dflash.slot_ring_ptr(slot), snap.dflash2_kv_ring.data(),
                                   dflash.ring_slot_bytes));
        }
        h2d_staged(segs);
        if (pool->host_tiered()) {
            for (uint32_t p = 0; p < npages; ++p) {
                write_kv_page_from_host(*pool, slot, p,
                                        snap.kv_pages.data() + uint64_t(p) * snap.kv_page_bytes);
            }
        }
        if (mtp.enabled && mtp.pool->host_tiered()) {
            for (uint32_t p = 0; p < mnpages; ++p) {
                write_kv_page_from_host(*mtp.pool, slot, p,
                                        snap.mtp_kv_pages.data() +
                                            uint64_t(p) * snap.mtp_kv_page_bytes);
            }
        }

        slot_steps[slot] = snap.slot_steps;
        slot_rope_delta[slot] = snap.rope_delta;
        slot_open_blk_pos[slot] = snap.open_blk_pos;
        slot_open_blk_valid[slot] = snap.open_blk_valid;
        mtp_open_blk_pos[slot] = snap.mtp_open_blk_pos;
        mtp_open_blk_valid[slot] = snap.mtp_open_blk_valid;
        if (dflash.enabled) {
            auto& sm = dflash.slot_meta_host[slot];
            if (snap.has_dflash2 && snap.dflash2_kv_ring.size() == dflash.ring_slot_bytes) {
                sm.kv_len = std::min<uint32_t>(snap.dflash2_kv_len, weights.dflash2.spec.sliding_window);
                sm.kv_pos = uint32_t(snap.dflash2_kv_pos);
                dflash.slot_kv_pos_u64[slot] = snap.dflash2_kv_pos;
            } else {
                // Cross-mode restore without DFlash2 ring state: cleanly reset kv_len=0 (lossless).
                sm.kv_len = 0u;
                sm.kv_pos = uint32_t(snap.pos);
                dflash.slot_kv_pos_u64[slot] = snap.pos;
            }
            sm.rope_delta = int32_t(snap.rope_delta);
            sync_dflash_slot_meta(slot);
        }
        if (spec.ple.present && ple_hashers[slot]) {
            if (!snap.ple_hist.empty()) ple_hashers[slot]->restore(snap.ple_hist);
            else ple_hashers[slot]->reset();
        }
        slot_tok_history[slot].reserve(snap.tokens.size());
        for (int32_t t : snap.tokens) record_slot_token(slot, t);
        sync->record_and_sync(stream);
    }

    // -- Concurrency Phase 2: page-aligned state checkpoints + zero-copy forks -------------
    SlotStateSnapshot save_slot_state(uint32_t slot, const std::vector<int32_t>& tokens) const {
        if (slot >= cfg.max_slots) {
            throw std::runtime_error("engine::save_slot_state: bad slot " + std::to_string(slot));
        }
        sync->record_and_sync(stream);
        const uint64_t pos = pool->pos(slot);
        if (tokens.size() != pos) {
            throw std::runtime_error("engine::save_slot_state: tokens.size() != slot_pos");
        }
        if (pos == 0u || (pos % pool->layout().page_tokens) != 0u) {
            throw std::runtime_error("engine::save_slot_state: slot_pos " + std::to_string(pos) +
                                     " is not a non-zero page multiple");
        }
        SlotStateSnapshot st{};
        st.model_fingerprint = model_fingerprint();
        st.kv_type = cfg.kv_type;
        st.pos = pos;
        st.slot_steps = slot_steps[slot];
        st.rope_delta = slot_rope_delta[slot];
        st.open_blk_pos = slot_open_blk_pos[slot];
        st.open_blk_valid = slot_open_blk_valid[slot];
        st.mtp_open_blk_pos = mtp_open_blk_pos[slot];
        st.mtp_open_blk_valid = mtp_open_blk_valid[slot];
        st.has_mtp = mtp.enabled;
        st.has_dflash2 = dflash.enabled;
        st.tokens = tokens;
        if (spec.ple.present && ple_hashers[slot]) st.ple_hist = ple_hashers[slot]->snapshot();
        std::vector<StageSeg> segs;
        st.seen_counts.resize(spec.vocab);
        segs.push_back(seg_d2h(st.seen_counts.data(), d_slot_seen + size_t(slot) * spec.vocab,
                               uint64_t(spec.vocab) * sizeof(int32_t)));
        st.slot_state.resize(states->slot_bytes());
        segs.push_back(seg_d2h(st.slot_state.data(), states->slot_ptr(slot), states->slot_bytes()));
        if (mtp.enabled) {
            st.mtp_slot_state.resize(mtp.states->slot_bytes());
            segs.push_back(seg_d2h(st.mtp_slot_state.data(), mtp.states->slot_ptr(slot),
                                   mtp.states->slot_bytes()));
            st.mtp_last_hidden.resize(spec.hc_dim);
            segs.push_back(seg_d2h(st.mtp_last_hidden.data(),
                                   mtp.d_last_hidden + size_t(slot) * spec.hc_dim,
                                   uint64_t(spec.hc_dim) * sizeof(float)));
        }
        if (dflash.enabled) {
            st.dflash2_kv_len = dflash.slot_meta_host[slot].kv_len;
            st.dflash2_kv_pos = dflash.slot_kv_pos_u64[slot];
            st.dflash2_kv_ring.resize(dflash.ring_slot_bytes);
            segs.push_back(seg_d2h(st.dflash2_kv_ring.data(), dflash.slot_ring_ptr(slot),
                                   dflash.ring_slot_bytes));
        }
        d2h_staged(segs);
        return st;
    }

    uint64_t fork_slot_prefix(uint32_t dst, uint32_t src, uint64_t P, const SlotStateSnapshot& st) {
        if (dst >= cfg.max_slots || src >= cfg.max_slots || dst == src) {
            throw std::runtime_error("engine::fork_slot_prefix: bad slots");
        }
        const uint64_t page = pool->layout().page_tokens;
        if (P == 0u || (P % page) != 0u || st.pos != P || st.tokens.size() != P) {
            throw std::runtime_error("engine::fork_slot_prefix: position is not page aligned");
        }
        if (st.model_fingerprint != model_fingerprint() || st.kv_type != cfg.kv_type ||
            st.has_mtp != mtp.enabled || st.slot_state.size() != states->slot_bytes() ||
            st.seen_counts.size() != spec.vocab) {
            throw std::runtime_error("engine::fork_slot_prefix: state checkpoint mismatch");
        }
        if (mtp.enabled && (st.mtp_slot_state.size() != mtp.states->slot_bytes() ||
                            st.mtp_last_hidden.size() != spec.hc_dim)) {
            throw std::runtime_error("engine::fork_slot_prefix: MTP state checkpoint mismatch");
        }
        reset_slot(dst);
        // HostTiered keeps K/V per slot: share_prefix answers 0 and the caller falls back.
        if (pool->host_tiered() || pool->pos(src) < P) return 0;
        if (mtp.enabled && (mtp.pool->host_tiered() || mtp.pool->pos(src) < P)) return 0;
        if (pool->share_prefix(dst, src, P) != P) {
            reset_slot(dst);
            return 0;
        }
        if (mtp.enabled && mtp.pool->share_prefix(dst, src, P) != P) {
            reset_slot(dst);
            return 0;
        }
        // Live-slot fast path: when `src` is still at the checkpoint position with the exact
        // same committed prefix, all per-slot device state is already bit-identical to `st`
        // on the GPU. Copy it device-to-device on `stream` (async) instead of round-tripping
        // the 63-220 MiB checkpoint through pinned host staging. All copies are enqueued
        // asynchronously and completed by the single record_and_sync(stream) at function end.
        bool live_src = (pool->pos(src) == P) && (!mtp.enabled || mtp.pool->pos(src) == P);
        if (live_src) {
            const auto& hist = slot_tok_history[src];
            if (hist.size() < P) {
                live_src = false;
            } else {
                for (uint64_t i = 0; i < P; ++i) {
                    if (hist[size_t(i)] != st.tokens[size_t(i)]) {
                        live_src = false;
                        break;
                    }
                }
            }
        }
        if (live_src &&
            (slot_steps[src] != st.slot_steps || slot_rope_delta[src] != st.rope_delta ||
             slot_open_blk_pos[src] != st.open_blk_pos ||
             slot_open_blk_valid[src] != st.open_blk_valid ||
             mtp_open_blk_pos[src] != st.mtp_open_blk_pos ||
             mtp_open_blk_valid[src] != st.mtp_open_blk_valid)) {
            live_src = false;
        }
        const bool copy_dflash_ring = dflash.enabled && st.has_dflash2 &&
                                      st.dflash2_kv_ring.size() == dflash.ring_slot_bytes;
        if (live_src && copy_dflash_ring &&
            (dflash.slot_meta_host[src].kv_len != st.dflash2_kv_len ||
             dflash.slot_kv_pos_u64[src] != st.dflash2_kv_pos ||
             dflash.slot_meta_host[src].rope_delta != int32_t(st.rope_delta))) {
            live_src = false;
        }
        if (live_src) {
            dev->memcpy_d2d(d_slot_seen + size_t(dst) * spec.vocab,
                            d_slot_seen + size_t(src) * spec.vocab,
                            uint64_t(spec.vocab) * sizeof(int32_t), stream);
            dev->memcpy_d2d(states->slot_ptr(dst), states->slot_ptr(src), states->slot_bytes(),
                            stream);
            if (mtp.enabled) {
                dev->memcpy_d2d(mtp.states->slot_ptr(dst), mtp.states->slot_ptr(src),
                                mtp.states->slot_bytes(), stream);
                dev->memcpy_d2d(mtp.d_last_hidden + size_t(dst) * spec.hc_dim,
                                mtp.d_last_hidden + size_t(src) * spec.hc_dim,
                                uint64_t(spec.hc_dim) * sizeof(float), stream);
            }
            if (copy_dflash_ring) {
                dev->memcpy_d2d(dflash.slot_ring_ptr(dst), dflash.slot_ring_ptr(src),
                                dflash.ring_slot_bytes, stream);
            }
        } else {
            std::vector<StageSeg> segs;
            segs.push_back(seg_h2d(d_slot_seen + size_t(dst) * spec.vocab, st.seen_counts.data(),
                                   uint64_t(spec.vocab) * sizeof(int32_t)));
            segs.push_back(
                seg_h2d(states->slot_ptr(dst), st.slot_state.data(), states->slot_bytes()));
            if (mtp.enabled) {
                segs.push_back(seg_h2d(mtp.states->slot_ptr(dst), st.mtp_slot_state.data(),
                                       mtp.states->slot_bytes()));
                segs.push_back(seg_h2d(mtp.d_last_hidden + size_t(dst) * spec.hc_dim,
                                       st.mtp_last_hidden.data(),
                                       uint64_t(spec.hc_dim) * sizeof(float)));
            }
            if (copy_dflash_ring) {
                segs.push_back(seg_h2d(dflash.slot_ring_ptr(dst), st.dflash2_kv_ring.data(),
                                       dflash.ring_slot_bytes));
            }
            h2d_staged(segs);
        }
        slot_steps[dst] = st.slot_steps;
        slot_rope_delta[dst] = st.rope_delta;
        slot_open_blk_pos[dst] = st.open_blk_pos;
        slot_open_blk_valid[dst] = st.open_blk_valid;
        mtp_open_blk_pos[dst] = st.mtp_open_blk_pos;
        mtp_open_blk_valid[dst] = st.mtp_open_blk_valid;
        if (dflash.enabled) {
            auto& sm = dflash.slot_meta_host[dst];
            if (st.has_dflash2 && st.dflash2_kv_ring.size() == dflash.ring_slot_bytes) {
                sm.kv_len = std::min<uint32_t>(st.dflash2_kv_len, weights.dflash2.spec.sliding_window);
                sm.kv_pos = uint32_t(st.dflash2_kv_pos);
                dflash.slot_kv_pos_u64[dst] = st.dflash2_kv_pos;
            } else {
                sm.kv_len = 0u;
                sm.kv_pos = uint32_t(st.pos);
                dflash.slot_kv_pos_u64[dst] = st.pos;
            }
            sm.rope_delta = int32_t(st.rope_delta);
            sync_dflash_slot_meta(dst);
        }
        if (spec.ple.present && ple_hashers[dst]) {
            if (!st.ple_hist.empty()) ple_hashers[dst]->restore(st.ple_hist);
            else ple_hashers[dst]->reset();
        }
        slot_tok_history[dst].reserve(st.tokens.size());
        for (int32_t t : st.tokens) record_slot_token(dst, t);
        sync->record_and_sync(stream);
        return P;
    }

    KvPageStats kv_page_stats() const {
        KvPageStats out{};
        const TokenPool::PageStats a = pool->page_stats();
        out.pages = a.pages;
        out.shared_pages = a.shared_pages;
        out.slot_refs = a.slot_refs;
        if (mtp.enabled) {
            const TokenPool::PageStats b = mtp.pool->page_stats();
            out.pages += b.pages;
            out.shared_pages += b.shared_pages;
            out.slot_refs += b.slot_refs;
        }
        return out;
    }

    uint64_t save_slot_snapshot_file(uint32_t slot, const std::vector<int32_t>& tokens,
                                     const std::string& path, uint64_t mm_hash) const {
        if (slot >= cfg.max_slots) {
            throw std::runtime_error("engine::save_slot_snapshot_file: bad slot " + std::to_string(slot));
        }
        sync->record_and_sync(stream);
        const uint64_t pos = pool->pos(slot);
        if (tokens.size() != pos) {
            throw std::runtime_error("engine::save_slot_snapshot_file: tokens.size() != slot_pos");
        }

        const std::vector<int64_t> ple_hist =
            (spec.ple.present && ple_hashers[slot]) ? ple_hashers[slot]->snapshot() : std::vector<int64_t>{};
        const uint64_t pbytes = pool->layout().page_bytes;
        const uint32_t npages = (pos > 0u) ? pool->layout().pages_for(pos) : 0u;
        const uint64_t mpbytes = mtp.enabled ? mtp.pool->layout().page_bytes : 0ull;
        const uint32_t mnpages = (mtp.enabled && pos > 0u) ? mtp.pool->layout().pages_for(pos) : 0u;

        EmbKvHeader hdr{};
        std::memcpy(hdr.magic, kEmbKvMagic, 8);
        hdr.version = kEmbKvVersion;
        hdr.flags = (mtp.enabled ? 1u : 0u) | (dflash.enabled ? 2u : 0u);
        hdr.model_fingerprint = model_fingerprint();
        hdr.kv_type = uint32_t(cfg.kv_type);
        hdr.vocab = spec.vocab;
        hdr.pos = pos;
        hdr.slot_steps = slot_steps[slot];
        hdr.rope_delta = slot_rope_delta[slot];
        for (int i = 0; i < 3; ++i) {
            hdr.open_blk_pos[i] = slot_open_blk_pos[slot][size_t(i)];
            hdr.mtp_open_blk_pos[i] = mtp_open_blk_pos[slot][size_t(i)];
        }
        hdr.open_blk_valid = slot_open_blk_valid[slot];
        hdr.mtp_open_blk_valid = mtp_open_blk_valid[slot];
        hdr.n_ple_hist = uint32_t(ple_hist.size());
        hdr.slot_state_bytes = states->slot_bytes();
        hdr.kv_page_bytes = pbytes;
        hdr.n_kv_pages = npages;
        if (mtp.enabled) {
            hdr.n_mtp_kv_pages = mnpages;
            hdr.mtp_slot_state_bytes = mtp.states->slot_bytes();
            hdr.mtp_kv_page_bytes = mpbytes;
            hdr.mtp_last_hidden_floats = uint32_t(spec.hc_dim);
        } else if (dflash.enabled) {
            hdr.n_mtp_kv_pages = dflash.slot_meta_host[slot].kv_len;
            hdr.mtp_slot_state_bytes = dflash.ring_slot_bytes;
            hdr.mtp_kv_page_bytes = dflash.slot_kv_pos_u64[slot];
            hdr.mtp_last_hidden_floats = 0u;
        }
        hdr.mm_hash = mm_hash;

        const std::string tmp_path = embkv_tmp_path(path);
        FILE* f = std::fopen(tmp_path.c_str(), "wb");
        if (!f) {
            throw std::runtime_error("engine::save_slot_snapshot_file: cannot open " + tmp_path);
        }

        // Reuse the engine's pinned staging buffer as the bounce (no per-call hipHostMalloc).
        ensure_snap_stage();
        const uint64_t bounce_bytes = snap_stage_chunk;
        rt::HostBuffer& bounce = snap_stage[0];
        uint64_t total_written = 0;
        auto stream_d2f = [&](const void* dev_ptr, uint64_t nbytes) {
            const auto* src = static_cast<const uint8_t*>(dev_ptr);
            uint64_t off = 0;
            while (off < nbytes) {
                const uint64_t chunk = std::min<uint64_t>(bounce_bytes, nbytes - off);
                dev->memcpy_d2h(bounce.host, src + off, chunk, stream);
                sync->record_and_sync(stream);
                write_exact(f, bounce.host, size_t(chunk), tmp_path);
                off += chunk;
                total_written += chunk;
            }
        };

        try {
            write_exact(f, &hdr, sizeof(hdr), tmp_path);
            total_written += sizeof(hdr);
            write_exact(f, tokens.data(), tokens.size() * sizeof(int32_t), tmp_path);
            total_written += tokens.size() * sizeof(int32_t);
            write_exact(f, ple_hist.data(), ple_hist.size() * sizeof(int64_t), tmp_path);
            total_written += ple_hist.size() * sizeof(int64_t);

            stream_d2f(d_slot_seen + size_t(slot) * spec.vocab, uint64_t(spec.vocab) * sizeof(int32_t));
            stream_d2f(states->slot_ptr(slot), states->slot_bytes());
            for (uint32_t p = 0; p < npages; ++p) {
                if (!pool->host_tiered()) {
                    stream_d2f(pool->page_ptr(pool->page_base(slot, p)), pbytes);
                } else {
                    read_kv_page_to_host(*pool, slot, p, static_cast<uint8_t*>(bounce.host));
                    sync->record_and_sync(stream);
                    write_exact(f, bounce.host, size_t(pbytes), tmp_path);
                    total_written += pbytes;
                }
            }
            if (mtp.enabled) {
                stream_d2f(mtp.states->slot_ptr(slot), mtp.states->slot_bytes());
                stream_d2f(mtp.d_last_hidden + size_t(slot) * spec.hc_dim,
                           uint64_t(spec.hc_dim) * sizeof(float));
                for (uint32_t p = 0; p < mnpages; ++p) {
                    if (!mtp.pool->host_tiered()) {
                        stream_d2f(mtp.pool->page_ptr(mtp.pool->page_base(slot, p)), mpbytes);
                    } else {
                        read_kv_page_to_host(*mtp.pool, slot, p, static_cast<uint8_t*>(bounce.host));
                        sync->record_and_sync(stream);
                        write_exact(f, bounce.host, size_t(mpbytes), tmp_path);
                        total_written += mpbytes;
                    }
                }
            } else if (dflash.enabled) {
                stream_d2f(dflash.slot_ring_ptr(slot), dflash.ring_slot_bytes);
            }
            std::fflush(f);
            std::fclose(f);
            f = nullptr;
            std::error_code ec;
            std::filesystem::rename(tmp_path, path, ec);
            if (ec) {
                std::filesystem::remove(tmp_path, ec);
                throw std::runtime_error("engine::save_slot_snapshot_file: rename failed for " + path);
            }
        } catch (...) {
            if (f) std::fclose(f);
            std::error_code ec;
            std::filesystem::remove(tmp_path, ec);
            throw;
        }
        return total_written;
    }

    uint64_t restore_slot_snapshot_file(uint32_t slot, const std::string& path) {
        if (slot >= cfg.max_slots) {
            throw std::runtime_error("engine::restore_slot_snapshot_file: bad slot " + std::to_string(slot));
        }
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) {
            throw std::runtime_error("engine::restore_slot_snapshot_file: cannot open " + path);
        }
        try {
            EmbKvHeader hdr{};
            read_exact(f, &hdr, sizeof(hdr), path);
            if (std::memcmp(hdr.magic, kEmbKvMagic, 8) != 0 || hdr.version != kEmbKvVersion) {
                throw std::runtime_error("engine::restore_slot_snapshot_file: invalid header " + path);
            }
            const bool file_mtp = (hdr.flags & 1u) != 0u;
            const bool file_dflash2 = (hdr.flags & 2u) != 0u;
            const SlotStateLayout plain_sl = slot_state_layout_for(spec, false);
            const SlotStateLayout spec_sl = slot_state_layout_for(spec, true);
            const bool exact_state_sz = (hdr.slot_state_bytes == states->slot_bytes());
            const bool cross_state_sz =
                !mtp.enabled &&
                (hdr.slot_state_bytes == plain_sl.total_bytes ||
                 hdr.slot_state_bytes == spec_sl.total_bytes);
            if (hdr.model_fingerprint != model_fingerprint() ||
                hdr.kv_type != uint32_t(cfg.kv_type) ||
                file_mtp != mtp.enabled ||
                hdr.vocab != spec.vocab ||
                (!exact_state_sz && !cross_state_sz) ||
                hdr.kv_page_bytes != pool->layout().page_bytes) {
                throw std::runtime_error("engine::restore_slot_snapshot_file: model/kv/mtp mismatch " + path);
            }
            const uint32_t expect_pages = (hdr.pos > 0u) ? pool->layout().pages_for(hdr.pos) : 0u;
            if (hdr.n_kv_pages != expect_pages) {
                throw std::runtime_error("engine::restore_slot_snapshot_file: page count mismatch");
            }
            if (mtp.enabled) {
                const uint32_t expect_mpages = (hdr.pos > 0u) ? mtp.pool->layout().pages_for(hdr.pos) : 0u;
                if (hdr.mtp_slot_state_bytes != mtp.states->slot_bytes() ||
                    hdr.mtp_kv_page_bytes != mtp.pool->layout().page_bytes ||
                    hdr.n_mtp_kv_pages != expect_mpages ||
                    hdr.mtp_last_hidden_floats != spec.hc_dim) {
                    throw std::runtime_error("engine::restore_slot_snapshot_file: MTP layout mismatch");
                }
            }

            std::vector<int32_t> file_tokens(hdr.pos);
            if (hdr.pos > 0u) {
                read_exact(f, file_tokens.data(), file_tokens.size() * sizeof(int32_t), path);
            }
            std::vector<int64_t> ple_hist(hdr.n_ple_hist);
            read_exact(f, ple_hist.data(), ple_hist.size() * sizeof(int64_t), path);

            reset_slot(slot);
            if (hdr.pos > 0u) {
                if (!pool->append(slot, hdr.pos)) {
                    throw std::runtime_error("engine::restore_slot_snapshot_file: KV pool capacity exceeded");
                }
                if (mtp.enabled && !mtp.pool->append(slot, hdr.pos)) {
                    pool->free_slot(slot);
                    throw std::runtime_error("engine::restore_slot_snapshot_file: MTP KV pool capacity exceeded");
                }
            }

            ensure_snap_stage();
            const uint64_t bounce_bytes = snap_stage_chunk;
            rt::HostBuffer& bounce = snap_stage[0];
            auto stream_f2d = [&](void* dev_ptr, uint64_t nbytes) {
                auto* dst = static_cast<uint8_t*>(dev_ptr);
                uint64_t off = 0;
                while (off < nbytes) {
                    const uint64_t chunk = std::min<uint64_t>(bounce_bytes, nbytes - off);
                    read_exact(f, bounce.host, size_t(chunk), path);
                    dev->memcpy_h2d(dst + off, bounce.host, chunk, stream);
                    sync->record_and_sync(stream);
                    off += chunk;
                }
            };

            stream_f2d(d_slot_seen + size_t(slot) * spec.vocab, uint64_t(spec.vocab) * sizeof(int32_t));
            if (exact_state_sz) {
                stream_f2d(states->slot_ptr(slot), states->slot_bytes());
            } else {
                std::vector<uint8_t> raw_st(size_t(hdr.slot_state_bytes));
                read_exact(f, raw_st.data(), raw_st.size(), path);
                const SlotStateLayout& src_sl =
                    (hdr.slot_state_bytes == plain_sl.total_bytes) ? plain_sl : spec_sl;
                const SlotStateLayout& dst_sl = states->layout();
                std::vector<uint8_t> remapped(size_t(states->slot_bytes()), 0u);
                auto cp_sec = [&](uint64_t doff, uint64_t soff, uint64_t n) {
                    if (n) std::memcpy(remapped.data() + doff, raw_st.data() + soff, size_t(n));
                };
                cp_sec(dst_sl.position_off, src_sl.position_off, 8ull);
                cp_sec(dst_sl.ple_hist_off, src_sl.ple_hist_off, dst_sl.ple_hist_bytes);
                cp_sec(dst_sl.gdn_state_off, src_sl.gdn_state_off, dst_sl.gdn_state_bytes);
                cp_sec(dst_sl.gdn_conv_off, src_sl.gdn_conv_off, dst_sl.gdn_conv_bytes);
                cp_sec(dst_sl.ple_conv_off, src_sl.ple_conv_off, dst_sl.ple_conv_bytes);
                cp_sec(dst_sl.open_keys_off, src_sl.open_keys_off, dst_sl.open_keys_bytes);
                dev->memcpy_h2d(states->slot_ptr(slot), remapped.data(), remapped.size(), stream);
                sync->record_and_sync(stream);
            }
            for (uint32_t p = 0; p < hdr.n_kv_pages; ++p) {
                if (!pool->host_tiered()) {
                    stream_f2d(pool->page_ptr(pool->page_base(slot, p)), hdr.kv_page_bytes);
                } else {
                    read_exact(f, bounce.host, size_t(hdr.kv_page_bytes), path);
                    write_kv_page_from_host(*pool, slot, p, static_cast<const uint8_t*>(bounce.host));
                    sync->record_and_sync(stream);
                }
            }
            if (mtp.enabled) {
                stream_f2d(mtp.states->slot_ptr(slot), mtp.states->slot_bytes());
                stream_f2d(mtp.d_last_hidden + size_t(slot) * spec.hc_dim,
                           uint64_t(spec.hc_dim) * sizeof(float));
                for (uint32_t p = 0; p < hdr.n_mtp_kv_pages; ++p) {
                    if (!mtp.pool->host_tiered()) {
                        stream_f2d(mtp.pool->page_ptr(mtp.pool->page_base(slot, p)), hdr.mtp_kv_page_bytes);
                    } else {
                        read_exact(f, bounce.host, size_t(hdr.mtp_kv_page_bytes), path);
                        write_kv_page_from_host(*mtp.pool, slot, p,
                                                static_cast<const uint8_t*>(bounce.host));
                        sync->record_and_sync(stream);
                    }
                }
            } else if (dflash.enabled) {
                auto& sm = dflash.slot_meta_host[slot];
                if (file_dflash2 && hdr.mtp_slot_state_bytes == dflash.ring_slot_bytes) {
                    stream_f2d(dflash.slot_ring_ptr(slot), dflash.ring_slot_bytes);
                    sm.kv_len = std::min<uint32_t>(hdr.n_mtp_kv_pages,
                                                   weights.dflash2.spec.sliding_window);
                    sm.kv_pos = uint32_t(hdr.mtp_kv_page_bytes);
                    dflash.slot_kv_pos_u64[slot] = hdr.mtp_kv_page_bytes;
                } else {
                    sm.kv_len = 0u;
                    sm.kv_pos = uint32_t(hdr.pos);
                    dflash.slot_kv_pos_u64[slot] = hdr.pos;
                }
                sm.rope_delta = int32_t(hdr.rope_delta);
                sync_dflash_slot_meta(slot);
                sync->record_and_sync(stream);
            }

            slot_steps[slot] = hdr.slot_steps;
            slot_rope_delta[slot] = hdr.rope_delta;
            for (int i = 0; i < 3; ++i) {
                slot_open_blk_pos[slot][size_t(i)] = hdr.open_blk_pos[i];
                mtp_open_blk_pos[slot][size_t(i)] = hdr.mtp_open_blk_pos[i];
            }
            slot_open_blk_valid[slot] = hdr.open_blk_valid;
            mtp_open_blk_valid[slot] = hdr.mtp_open_blk_valid;
            if (spec.ple.present && ple_hashers[slot]) {
                if (!ple_hist.empty()) ple_hashers[slot]->restore(ple_hist);
                else ple_hashers[slot]->reset();
            }
            slot_tok_history[slot].reserve(file_tokens.size());
            for (int32_t t : file_tokens) record_slot_token(slot, t);

            std::fclose(f);
            return hdr.pos;
        } catch (...) {
            if (f) std::fclose(f);
            throw;
        }
    }

    // -- Concurrency Phase 2: snapshot images (exact `.embkv` bytes in a host buffer) -------
    EmbKvHeader image_header(uint32_t slot, uint64_t pos, uint32_t n_ple, uint64_t mm_hash) const {
        EmbKvHeader hdr{};
        std::memcpy(hdr.magic, kEmbKvMagic, 8);
        hdr.version = kEmbKvVersion;
        hdr.flags = (mtp.enabled ? 1u : 0u) | (dflash.enabled ? 2u : 0u);
        hdr.model_fingerprint = model_fingerprint();
        hdr.kv_type = uint32_t(cfg.kv_type);
        hdr.vocab = spec.vocab;
        hdr.pos = pos;
        hdr.slot_steps = slot_steps[slot];
        hdr.rope_delta = slot_rope_delta[slot];
        for (int i = 0; i < 3; ++i) {
            hdr.open_blk_pos[i] = slot_open_blk_pos[slot][size_t(i)];
            hdr.mtp_open_blk_pos[i] = mtp_open_blk_pos[slot][size_t(i)];
        }
        hdr.open_blk_valid = slot_open_blk_valid[slot];
        hdr.mtp_open_blk_valid = mtp_open_blk_valid[slot];
        hdr.n_ple_hist = n_ple;
        hdr.slot_state_bytes = states->slot_bytes();
        hdr.kv_page_bytes = pool->layout().page_bytes;
        hdr.n_kv_pages = (pos > 0u) ? pool->layout().pages_for(pos) : 0u;
        if (mtp.enabled) {
            hdr.n_mtp_kv_pages = (pos > 0u) ? mtp.pool->layout().pages_for(pos) : 0u;
            hdr.mtp_slot_state_bytes = mtp.states->slot_bytes();
            hdr.mtp_kv_page_bytes = mtp.pool->layout().page_bytes;
            hdr.mtp_last_hidden_floats = uint32_t(spec.hc_dim);
        } else if (dflash.enabled) {
            hdr.n_mtp_kv_pages = dflash.slot_meta_host[slot].kv_len;
            hdr.mtp_slot_state_bytes = dflash.ring_slot_bytes;
            hdr.mtp_kv_page_bytes = dflash.slot_kv_pos_u64[slot];
            hdr.mtp_last_hidden_floats = 0u;
        }
        hdr.mm_hash = mm_hash;
        return hdr;
    }

    static uint64_t image_bytes_for(const EmbKvHeader& h) {
        const bool m = (h.flags & 1u) != 0u;
        const bool df = (h.flags & 2u) != 0u;
        return uint64_t(sizeof(EmbKvHeader)) + h.pos * 4u + uint64_t(h.n_ple_hist) * 8u +
               uint64_t(h.vocab) * 4u + h.slot_state_bytes + uint64_t(h.n_kv_pages) * h.kv_page_bytes +
               (m ? h.mtp_slot_state_bytes + uint64_t(h.mtp_last_hidden_floats) * 4u +
                        uint64_t(h.n_mtp_kv_pages) * h.mtp_kv_page_bytes
                  : (df ? h.mtp_slot_state_bytes : 0u));
    }

    uint64_t snapshot_image_bytes(uint32_t slot) const {
        if (slot >= cfg.max_slots) throw std::runtime_error("engine::snapshot_image_bytes: bad slot");
        const uint32_t n_ple = (spec.ple.present && ple_hashers[slot])
            ? uint32_t(ple_hashers[slot]->snapshot().size()) : 0u;
        return image_bytes_for(image_header(slot, pool->pos(slot), n_ple, 0u));
    }

    uint64_t save_slot_snapshot_image(uint32_t slot, const std::vector<int32_t>& tokens, void* dst_v,
                                      uint64_t capacity, uint64_t mm_hash) const {
        if (slot >= cfg.max_slots) throw std::runtime_error("engine::save_slot_snapshot_image: bad slot");
        sync->record_and_sync(stream);
        const uint64_t pos = pool->pos(slot);
        if (tokens.size() != pos) {
            throw std::runtime_error("engine::save_slot_snapshot_image: tokens.size() != slot_pos");
        }
        const std::vector<int64_t> ple_hist =
            (spec.ple.present && ple_hashers[slot]) ? ple_hashers[slot]->snapshot() : std::vector<int64_t>{};
        const EmbKvHeader hdr = image_header(slot, pos, uint32_t(ple_hist.size()), mm_hash);
        const uint64_t total = image_bytes_for(hdr);
        if (dst_v == nullptr || capacity < total) {
            throw std::runtime_error("engine::save_slot_snapshot_image: buffer too small");
        }
        auto* dst = static_cast<uint8_t*>(dst_v);
        uint64_t off = 0;
        auto put_host = [&](const void* src, uint64_t n) {
            if (n) std::memcpy(dst + off, src, size_t(n));
            off += n;
        };
        auto put_dev = [&](const void* src, uint64_t n) { // D2H straight into the image
            dev->memcpy_d2h(dst + off, src, n, stream);
            off += n;
        };
        put_host(&hdr, sizeof(hdr));
        put_host(tokens.data(), tokens.size() * sizeof(int32_t));
        put_host(ple_hist.data(), ple_hist.size() * sizeof(int64_t));
        put_dev(d_slot_seen + size_t(slot) * spec.vocab, uint64_t(spec.vocab) * sizeof(int32_t));
        put_dev(states->slot_ptr(slot), states->slot_bytes());
        for (uint32_t p = 0; p < hdr.n_kv_pages; ++p) {
            if (!pool->host_tiered()) {
                put_dev(pool->page_ptr(pool->page_base(slot, p)), hdr.kv_page_bytes);
            } else {
                read_kv_page_to_host(*pool, slot, p, dst + off);
                off += hdr.kv_page_bytes;
            }
        }
        if (mtp.enabled) {
            put_dev(mtp.states->slot_ptr(slot), mtp.states->slot_bytes());
            put_dev(mtp.d_last_hidden + size_t(slot) * spec.hc_dim, uint64_t(spec.hc_dim) * sizeof(float));
            for (uint32_t p = 0; p < hdr.n_mtp_kv_pages; ++p) {
                if (!mtp.pool->host_tiered()) {
                    put_dev(mtp.pool->page_ptr(mtp.pool->page_base(slot, p)), hdr.mtp_kv_page_bytes);
                } else {
                    read_kv_page_to_host(*mtp.pool, slot, p, dst + off);
                    off += hdr.mtp_kv_page_bytes;
                }
            }
        } else if (dflash.enabled) {
            put_dev(dflash.slot_ring_ptr(slot), dflash.ring_slot_bytes);
        }
        sync->record_and_sync(stream);
        if (off != total) throw std::runtime_error("engine::save_slot_snapshot_image: size accounting");
        return off;
    }

    uint64_t restore_slot_snapshot_image(uint32_t slot, const void* img_v, uint64_t bytes) {
        if (slot >= cfg.max_slots) throw std::runtime_error("engine::restore_slot_snapshot_image: bad slot");
        const auto* img = static_cast<const uint8_t*>(img_v);
        if (img == nullptr || bytes < sizeof(EmbKvHeader)) {
            throw std::runtime_error("engine::restore_slot_snapshot_image: truncated image");
        }
        EmbKvHeader hdr{};
        std::memcpy(&hdr, img, sizeof(hdr));
        if (std::memcmp(hdr.magic, kEmbKvMagic, 8) != 0 || hdr.version != kEmbKvVersion) {
            throw std::runtime_error("engine::restore_slot_snapshot_image: invalid header");
        }
        const bool img_mtp = (hdr.flags & 1u) != 0u;
        const bool img_dflash2 = (hdr.flags & 2u) != 0u;
        const SlotStateLayout plain_sl = slot_state_layout_for(spec, false);
        const SlotStateLayout spec_sl = slot_state_layout_for(spec, true);
        const bool exact_state_sz = (hdr.slot_state_bytes == states->slot_bytes());
        const bool cross_state_sz =
            !mtp.enabled &&
            (hdr.slot_state_bytes == plain_sl.total_bytes ||
             hdr.slot_state_bytes == spec_sl.total_bytes);
        if (hdr.model_fingerprint != model_fingerprint() || hdr.kv_type != uint32_t(cfg.kv_type) ||
            img_mtp != mtp.enabled || hdr.vocab != spec.vocab ||
            (!exact_state_sz && !cross_state_sz) ||
            hdr.kv_page_bytes != pool->layout().page_bytes ||
            hdr.n_kv_pages != ((hdr.pos > 0u) ? pool->layout().pages_for(hdr.pos) : 0u)) {
            throw std::runtime_error("engine::restore_slot_snapshot_image: model/kv/mtp mismatch");
        }
        if (mtp.enabled &&
            (hdr.mtp_slot_state_bytes != mtp.states->slot_bytes() ||
             hdr.mtp_kv_page_bytes != mtp.pool->layout().page_bytes ||
             hdr.n_mtp_kv_pages != ((hdr.pos > 0u) ? mtp.pool->layout().pages_for(hdr.pos) : 0u) ||
             hdr.mtp_last_hidden_floats != spec.hc_dim)) {
            throw std::runtime_error("engine::restore_slot_snapshot_image: MTP layout mismatch");
        }
        if (image_bytes_for(hdr) != bytes) {
            throw std::runtime_error("engine::restore_slot_snapshot_image: size mismatch");
        }
        uint64_t off = sizeof(hdr);
        const auto* toks = reinterpret_cast<const int32_t*>(img + off);
        off += hdr.pos * sizeof(int32_t);
        std::vector<int64_t> ple_hist(hdr.n_ple_hist);
        if (!ple_hist.empty()) std::memcpy(ple_hist.data(), img + off, ple_hist.size() * sizeof(int64_t));
        off += uint64_t(hdr.n_ple_hist) * sizeof(int64_t);

        reset_slot(slot);
        if (hdr.pos > 0u) {
            if (!pool->append(slot, hdr.pos)) {
                throw std::runtime_error("engine::restore_slot_snapshot_image: KV pool capacity exceeded");
            }
            if (mtp.enabled && !mtp.pool->append(slot, hdr.pos)) {
                pool->free_slot(slot);
                throw std::runtime_error("engine::restore_slot_snapshot_image: MTP KV pool capacity exceeded");
            }
        }
        auto get_dev = [&](void* dst, uint64_t n) { // H2D straight from the image
            dev->memcpy_h2d(dst, img + off, n, stream);
            off += n;
        };
        get_dev(d_slot_seen + size_t(slot) * spec.vocab, uint64_t(spec.vocab) * sizeof(int32_t));
        if (exact_state_sz) {
            get_dev(states->slot_ptr(slot), states->slot_bytes());
        } else {
            const SlotStateLayout& src_sl =
                (hdr.slot_state_bytes == plain_sl.total_bytes) ? plain_sl : spec_sl;
            const SlotStateLayout& dst_sl = states->layout();
            std::vector<uint8_t> remapped(size_t(states->slot_bytes()), 0u);
            auto cp_sec = [&](uint64_t doff, uint64_t soff, uint64_t n) {
                if (n) std::memcpy(remapped.data() + doff, img + off + soff, size_t(n));
            };
            cp_sec(dst_sl.position_off, src_sl.position_off, 8ull);
            cp_sec(dst_sl.ple_hist_off, src_sl.ple_hist_off, dst_sl.ple_hist_bytes);
            cp_sec(dst_sl.gdn_state_off, src_sl.gdn_state_off, dst_sl.gdn_state_bytes);
            cp_sec(dst_sl.gdn_conv_off, src_sl.gdn_conv_off, dst_sl.gdn_conv_bytes);
            cp_sec(dst_sl.ple_conv_off, src_sl.ple_conv_off, dst_sl.ple_conv_bytes);
            cp_sec(dst_sl.open_keys_off, src_sl.open_keys_off, dst_sl.open_keys_bytes);
            dev->memcpy_h2d(states->slot_ptr(slot), remapped.data(), remapped.size(), stream);
            off += hdr.slot_state_bytes;
        }
        for (uint32_t p = 0; p < hdr.n_kv_pages; ++p) {
            if (!pool->host_tiered()) {
                get_dev(pool->page_ptr(pool->page_base(slot, p)), hdr.kv_page_bytes);
            } else {
                write_kv_page_from_host(*pool, slot, p, img + off);
                off += hdr.kv_page_bytes;
            }
        }
        if (mtp.enabled) {
            get_dev(mtp.states->slot_ptr(slot), mtp.states->slot_bytes());
            get_dev(mtp.d_last_hidden + size_t(slot) * spec.hc_dim, uint64_t(spec.hc_dim) * sizeof(float));
            for (uint32_t p = 0; p < hdr.n_mtp_kv_pages; ++p) {
                if (!mtp.pool->host_tiered()) {
                    get_dev(mtp.pool->page_ptr(mtp.pool->page_base(slot, p)), hdr.mtp_kv_page_bytes);
                } else {
                    write_kv_page_from_host(*mtp.pool, slot, p, img + off);
                    off += hdr.mtp_kv_page_bytes;
                }
            }
        } else if (dflash.enabled) {
            auto& sm = dflash.slot_meta_host[slot];
            if (img_dflash2 && hdr.mtp_slot_state_bytes == dflash.ring_slot_bytes) {
                get_dev(dflash.slot_ring_ptr(slot), dflash.ring_slot_bytes);
                sm.kv_len = std::min<uint32_t>(hdr.n_mtp_kv_pages,
                                               weights.dflash2.spec.sliding_window);
                sm.kv_pos = uint32_t(hdr.mtp_kv_page_bytes);
                dflash.slot_kv_pos_u64[slot] = hdr.mtp_kv_page_bytes;
            } else {
                sm.kv_len = 0u;
                sm.kv_pos = uint32_t(hdr.pos);
                dflash.slot_kv_pos_u64[slot] = hdr.pos;
            }
            sm.rope_delta = int32_t(hdr.rope_delta);
            sync_dflash_slot_meta(slot);
        }
        slot_steps[slot] = hdr.slot_steps;
        slot_rope_delta[slot] = hdr.rope_delta;
        for (int i = 0; i < 3; ++i) {
            slot_open_blk_pos[slot][size_t(i)] = hdr.open_blk_pos[i];
            mtp_open_blk_pos[slot][size_t(i)] = hdr.mtp_open_blk_pos[i];
        }
        slot_open_blk_valid[slot] = hdr.open_blk_valid;
        mtp_open_blk_valid[slot] = hdr.mtp_open_blk_valid;
        if (spec.ple.present && ple_hashers[slot]) {
            if (!ple_hist.empty()) ple_hashers[slot]->restore(ple_hist);
            else ple_hashers[slot]->reset();
        }
        slot_tok_history[slot].reserve(hdr.pos);
        for (uint64_t i = 0; i < hdr.pos; ++i) record_slot_token(slot, toks[i]);
        sync->record_and_sync(stream);
        return hdr.pos;
    }

    std::string memory_report() const {
        std::ostringstream o;
        o << model_spec_summary(spec) << "\n"
          << "sync_backend: " << sync->name() << "\n"
          << dev->probe_report()
          << arena->report()
          << pool->report();
        if (mtp.enabled) {
            o << "mtp: enabled blk=" << weights.mtp.block_idx
              << " weights=" << (double(weights.mtp.vram_bytes) / (1024.0 * 1024.0)) << " MiB"
              << " max_draft=" << cfg.mtp_max_draft
              << " adaptive=" << (cfg.mtp_adaptive ? "on" : "off")
              << " legacy_head_norm=" << (weights.mtp.legacy_head_norm ? "yes" : "no");
            bool any_cost = false;
            for (uint32_t d = 0; d <= 5u; ++d) {
                if (mtp.round_n[1][d] > 0u) {
                    if (!any_cost) { o << " solo_ms["; any_cost = true; }
                    else { o << " "; }
                    o << "d" << d << "=" << std::fixed << std::setprecision(2)
                      << mtp.round_ms_ema[1][d];
                }
            }
            if (any_cost) o << "]";
            for (uint32_t bi = 2u; bi < MtpRuntime::kCostBuckets; ++bi) {
                bool any_b = false;
                for (uint32_t d = 0; d <= 5u; ++d) {
                    if (mtp.round_n[bi][d] == 0u) continue;
                    o << (any_b ? " " : (" b" + std::to_string(bi) +
                                         (bi + 1u == MtpRuntime::kCostBuckets ? "+" : "") +
                                         "_ms["));
                    any_b = true;
                    o << "d" << d << "=" << std::fixed << std::setprecision(2)
                      << mtp.round_ms_ema[bi][d];
                }
                if (any_b) o << "]";
            }
            o << "\n"
              << mtp.arena->report()
              << mtp.pool->report();
        }
        if (dflash.enabled) {
            const DFlash2Spec& ds = weights.dflash2.spec;
            o << "dflash2: enabled"
              << " container="
              << (weights.dflash2.container == DFlash2ContainerKind::Fitq ? "fitq" : "safetensors")
              << " weights=" << (double(weights.dflash2.vram_bytes) / (1024.0 * 1024.0)) << " MiB"
              << " codebooks=" << (weights.dflash2.codebooks_in_ram ? "ram" : "vram")
              << " kv_ring="
              << (double(uint64_t(cfg.max_slots) * dflash.ring_slot_bytes) / (1024.0 * 1024.0))
              << " MiB"
              << " block_size=" << ds.block_size
              << " max_verify=" << dflash.max_verify
              << " is_causal=" << (ds.is_causal ? "true" : "false")
              << " adaptive=" << (cfg.dflash2_adaptive ? "on" : "off") << "\n";
        }
        o << hybrid.expert_cache.report();
        if (hybrid.cpu_moe) {
            o << "cpu_moe: threads=" << hybrid.cpu_moe->n_threads()
              << " isa=" << cpu::simd_isa_name(hybrid.cpu_moe->isa())
              << " avx512_bf16=" << (cpu::cpu_has_avx512_bf16() ? "yes" : "no") << "\n";
        }
        o << dev->tracker().report();
        return o.str();
    }
};

Engine::Engine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Engine::~Engine() = default;

std::unique_ptr<Engine> Engine::open(const std::string& model_path, const EngineConfig& cfg) {
    auto impl = std::make_unique<Impl>();
    impl->init(model_path, cfg);
    return std::unique_ptr<Engine>(new Engine(std::move(impl)));
}

const ModelSpec& Engine::spec() const { return impl_->spec; }
const Catalog& Engine::catalog() const { return impl_->catalog; }
const GgufFile& Engine::gguf() const {
    if (impl_->weight_src->kind() != ContainerKind::Gguf || !impl_->weight_src->as_gguf()) {
        throw std::runtime_error("engine::gguf: loaded model is not GGUF");
    }
    return *impl_->weight_src->as_gguf();
}
const WeightSource& Engine::weight_source() const { return *impl_->weight_src; }
bool Engine::is_fitq() const { return impl_->weight_src->kind() == ContainerKind::Fitq; }
Tokenizer Engine::load_tokenizer() const { return impl_->weight_src->load_tokenizer(); }
ChatTemplate Engine::detect_chat_template() const { return impl_->weight_src->detect_chat_template(); }
const EngineConfig& Engine::config() const { return impl_->cfg; }
rt::Device& Engine::device() { return *impl_->dev; }
const rt::Device& Engine::device() const { return *impl_->dev; }
SyncBackend& Engine::sync_backend() { return *impl_->sync; }
uint64_t Engine::slot_pos(uint32_t slot) const { return impl_->pool->pos(slot); }
int64_t  Engine::slot_rope_delta(uint32_t slot) const {
    if (slot >= impl_->cfg.max_slots) {
        throw std::runtime_error("engine::slot_rope_delta: bad slot " + std::to_string(slot));
    }
    return impl_->slot_rope_delta[slot];
}

bool Engine::has_mtp() const { return impl_->mtp.enabled; }
bool Engine::has_dflash2() const { return impl_->dflash.enabled; }
SpeculativeStats Engine::speculative_stats() const { return impl_->spec_stats; }
void Engine::reset_speculative_stats() { impl_->spec_stats = SpeculativeStats{}; }
uint64_t Engine::max_ctx_tokens() const { return impl_->cfg.max_ctx_tokens; }
uint64_t Engine::kv_capacity_tokens() const {
    uint64_t c = impl_->pool->capacity_tokens();
    if (impl_->mtp.enabled) c = std::min(c, impl_->mtp.pool->capacity_tokens());
    return c;
}
uint64_t Engine::free_kv_tokens() const {
    uint64_t f = impl_->pool->free_tokens();
    if (impl_->mtp.enabled) f = std::min(f, impl_->mtp.pool->free_tokens());
    return f;
}
uint64_t Engine::kv_append_cost_tokens(uint32_t slot, uint64_t n_tokens) const {
    if (slot >= impl_->cfg.max_slots) return 0;
    uint64_t c = impl_->pool->append_cost_tokens(slot, n_tokens);
    if (impl_->mtp.enabled) c = std::max(c, impl_->mtp.pool->append_cost_tokens(slot, n_tokens));
    return c;
}
// Phase 0/1 trunk-pool span telemetry + leases (see engine.h). Phase 2b: in
// shared-host mode the MTP shadow pool (mtp_pcfg.shared_host_pool == true) is
// a second shared pool whose leases mirror the trunk leases exactly — same
// start_seg/n_seg per stream, so both pools have identical occupancy maps.
// The legacy VramOnly MTP path (shared_host_pool() == false) is untouched:
// the scheduler's claim/grow/release only ever touches the trunk pool there.
uint64_t Engine::kv_pool_tokens() const { return impl_->pool->pool_tokens(); }
uint64_t Engine::kv_span_tokens() const {
    const TokenPool& p = *impl_->pool;
    if (p.shared_host_pool()) return p.unit_tokens();
    const uint64_t n = p.n_slots();
    return n ? (p.pool_tokens() / n) : p.pool_tokens();
}
uint32_t Engine::kv_used_units() const { return impl_->pool->used_units(); }
uint32_t Engine::kv_unit_tokens() const { return impl_->pool->unit_tokens(); }
uint32_t Engine::kv_span_ctx(uint32_t slot) const { return impl_->pool->span_ctx(slot); }
bool Engine::kv_span_claimed(uint32_t slot) const { return impl_->pool->span_claimed(slot); }
const char* Engine::kv_placement() const {
    return impl_->pool->host_tiered() ? "host" : "resident";
}
uint64_t Engine::kv_cold_bytes() const {
    return impl_->pool ? impl_->pool->cold_store_bytes() : 0ull;
}
uint64_t Engine::host_kv_bytes() const {
    // Trunk + MTP host cold stores: exactly the bytes reserved against the
    // Phase 3 host budget when the expert cache was initialised.
    return kv_cold_bytes() +
           (impl_->mtp.enabled && impl_->mtp.pool ? impl_->mtp.pool->cold_store_bytes() : 0ull);
}
bool Engine::claim_span(uint32_t stream, uint32_t need_pages, uint32_t min_pages) {
    const bool mtp_mirror = impl_->mtp.enabled && impl_->mtp.pool &&
                            impl_->mtp.pool->shared_host_pool();
    if (mtp_mirror && impl_->mtp.pool->lease(stream).n_seg > 0u) {
        // Already leased in shared-host mode: claim_span appends `want` segments
        // (potentially relocating both pools identically via grow_span).
        const uint32_t want = std::max(need_pages, min_pages);
        return want == 0u ? true : grow_span(stream, want);
    }
    if (!impl_->pool->claim_span(stream, need_pages, min_pages)) return false;
    if (mtp_mirror) {
        const auto& l = impl_->pool->lease(stream);
        if (!impl_->mtp.pool->claim_span_at(stream, l.start_seg, l.n_seg)) {
            impl_->pool->release_span(stream); // keep both pools in lockstep
            return false;
        }
    }
    return true;
}
bool Engine::grow_span(uint32_t stream, uint32_t add_pages) {
    const bool mtp_mirror = impl_->mtp.enabled && impl_->mtp.pool &&
                            impl_->mtp.pool->shared_host_pool();
    if (mtp_mirror && (!impl_->pool->can_grow_span(stream, add_pages) ||
                       !impl_->mtp.pool->can_grow_span(stream, add_pages))) {
        return false;
    }
    if (!impl_->pool->grow_span(stream, add_pages)) return false;
    if (mtp_mirror && !impl_->mtp.pool->grow_span(stream, add_pages)) {
        // Must succeed after the can-check above; reaching here means the two
        // pools' occupancy maps had already diverged. Do not silently
        // continue decoded against mismatched spans: log and fail so the
        // scheduler parks and retries.
        std::fprintf(stderr,
                     "[ember] grow_span: MTP mirror grow failed for stream %u after the "
                     "trunk grow succeeded (pools diverged)\n",
                     stream);
        return false;
    }
    return true;
}
void Engine::release_span(uint32_t stream) {
    impl_->pool->release_span(stream);
    if (impl_->mtp.enabled && impl_->mtp.pool) {
        impl_->mtp.pool->release_span(stream);
    }
}
bool Engine::is_hybrid() const { return impl_->hybrid.expert_cache.is_hybrid(); }
uint64_t Engine::borrow_vram_for_vision(uint64_t need_bytes) {
    if (!impl_->hybrid.expert_cache.is_hybrid()) return 0ull;
    // Release elastic prefill scratch first so elastic vision and elastic prefill
    // never stack or corrupt ExpertCache borrowed-slab bookkeeping.
    impl_->release_prefill_scratch_if_elastic();
    impl_->dev->sync_stream(impl_->stream);
    impl_->mtp.has_pending_commit_h2d = false;
    const uint64_t borrowed =
        impl_->hybrid.expert_cache.borrow_vram(need_bytes, impl_->hybrid.copy_stream);
    impl_->hybrid.has_pending_promote = false;
    return borrowed;
}
void Engine::restore_vram_after_vision() {
    if (!impl_->hybrid.expert_cache.has_borrowed_vram()) return;
    impl_->hybrid.expert_cache.restore_vram(impl_->hybrid.copy_stream);
}
uint64_t Engine::expert_cold_host_bytes() const {
    return impl_->hybrid.expert_cache.plan().cold_host_store_bytes;
}
uint64_t Engine::expert_host_budget_bytes() const {
    return impl_->hybrid.expert_cache.plan().host_budget_bytes;
}
bool Engine::expert_cold_store_anon() const {
    return impl_->hybrid.expert_cache.plan().cold_store_anon;
}
bool Engine::expert_cold_store_mlocked() const {
    return impl_->hybrid.expert_cache.cold_store_mlocked();
}
uint64_t Engine::host_pinned_bytes() const {
    return impl_->dev ? impl_->dev->tracker().live_bytes(rt::MemClass::PinnedHost) : 0ull;
}
const char* Engine::ngram_io_backend() const {
    if (!impl_->spec.ple.present) return "none";
    if (impl_->pf.ngram_gather) {
        return impl_->pf.ngram_gather->io_backend() == 1 ? "uring" : "mmap";
    }
    return "auto";
}
void Engine::dump_expert_profile(const std::string& path) const {
    impl_->hybrid.expert_cache.dump_profile(path);
}

uint64_t Engine::model_fingerprint() const { return impl_->model_fingerprint(); }

SlotSnapshot Engine::save_slot_snapshot(uint32_t slot, const std::vector<int32_t>& tokens) const {
    return impl_->save_slot_snapshot(slot, tokens);
}

void Engine::restore_slot_snapshot(uint32_t slot, const SlotSnapshot& snap) {
    impl_->restore_slot_snapshot(slot, snap);
}

uint64_t Engine::save_slot_snapshot_file(uint32_t slot, const std::vector<int32_t>& tokens,
                                         const std::string& path, uint64_t mm_hash) const {
    return impl_->save_slot_snapshot_file(slot, tokens, path, mm_hash);
}

SlotStateSnapshot Engine::save_slot_state(uint32_t slot, const std::vector<int32_t>& tokens) const {
    return impl_->save_slot_state(slot, tokens);
}

uint64_t Engine::fork_slot_prefix(uint32_t dst, uint32_t src, uint64_t page_aligned_pos,
                                  const SlotStateSnapshot& state) {
    return impl_->fork_slot_prefix(dst, src, page_aligned_pos, state);
}

KvPageStats Engine::kv_page_stats() const { return impl_->kv_page_stats(); }

uint64_t Engine::snapshot_image_bytes(uint32_t slot) const { return impl_->snapshot_image_bytes(slot); }

uint64_t Engine::save_slot_snapshot_image(uint32_t slot, const std::vector<int32_t>& tokens,
                                          void* dst, uint64_t capacity, uint64_t mm_hash) const {
    return impl_->save_slot_snapshot_image(slot, tokens, dst, capacity, mm_hash);
}

uint64_t Engine::restore_slot_snapshot_image(uint32_t slot, const void* image, uint64_t bytes) {
    return impl_->restore_slot_snapshot_image(slot, image, bytes);
}

bool Engine::supports_prefix_sharing() const {
    return !impl_->pool->host_tiered() && (!impl_->mtp.enabled || !impl_->mtp.pool->host_tiered());
}

uint64_t Engine::restore_slot_snapshot_file(uint32_t slot, const std::string& path) {
    return impl_->restore_slot_snapshot_file(slot, path);
}

bool Engine::read_slot_snapshot_meta(const std::string& path, SlotSnapshotMeta& out) {
    out = SlotSnapshotMeta{};
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    EmbKvHeader hdr{};
    if (std::fread(&hdr, 1, sizeof(hdr), f) != sizeof(hdr)) {
        std::fclose(f);
        return false;
    }
    if (std::memcmp(hdr.magic, kEmbKvMagic, 8) != 0 || hdr.version != kEmbKvVersion) {
        std::fclose(f);
        return false;
    }
    out.model_fingerprint = hdr.model_fingerprint;
    out.kv_type = KvType(hdr.kv_type);
    out.pos = hdr.pos;
    out.has_mtp = (hdr.flags & 1u) != 0u;
    out.has_dflash2 = (hdr.flags & 2u) != 0u;
    out.mm_hash = hdr.mm_hash;
    out.tokens.resize(size_t(hdr.pos));
    if (hdr.pos > 0u &&
        std::fread(out.tokens.data(), sizeof(int32_t), size_t(hdr.pos), f) != size_t(hdr.pos)) {
        std::fclose(f);
        return false;
    }
    std::fclose(f);
    std::error_code ec;
    out.file_bytes = std::filesystem::file_size(path, ec);
    return !ec;
}

uint64_t Engine::write_slot_snapshot_file(const SlotSnapshot& snap, const std::string& path) {
    EmbKvHeader hdr{};
    std::memcpy(hdr.magic, kEmbKvMagic, 8);
    hdr.version = kEmbKvVersion;
    hdr.flags = (snap.has_mtp ? 1u : 0u) | (snap.has_dflash2 ? 2u : 0u);
    hdr.model_fingerprint = snap.model_fingerprint;
    hdr.kv_type = uint32_t(snap.kv_type);
    hdr.vocab = uint32_t(snap.seen_counts.size());
    hdr.pos = snap.pos;
    hdr.slot_steps = snap.slot_steps;
    hdr.rope_delta = snap.rope_delta;
    for (int i = 0; i < 3; ++i) {
        hdr.open_blk_pos[i] = snap.open_blk_pos[size_t(i)];
        hdr.mtp_open_blk_pos[i] = snap.mtp_open_blk_pos[size_t(i)];
    }
    hdr.open_blk_valid = snap.open_blk_valid;
    hdr.mtp_open_blk_valid = snap.mtp_open_blk_valid;
    hdr.n_ple_hist = uint32_t(snap.ple_hist.size());
    hdr.slot_state_bytes = snap.slot_state.size();
    hdr.kv_page_bytes = snap.kv_page_bytes;
    hdr.n_kv_pages = (snap.kv_page_bytes > 0u) ? uint32_t(snap.kv_pages.size() / snap.kv_page_bytes) : 0u;
    if (snap.has_mtp) {
        hdr.n_mtp_kv_pages = (snap.mtp_kv_page_bytes > 0u)
            ? uint32_t(snap.mtp_kv_pages.size() / snap.mtp_kv_page_bytes) : 0u;
        hdr.mtp_slot_state_bytes = snap.mtp_slot_state.size();
        hdr.mtp_kv_page_bytes = snap.mtp_kv_page_bytes;
        hdr.mtp_last_hidden_floats = uint32_t(snap.mtp_last_hidden.size());
    } else if (snap.has_dflash2) {
        hdr.n_mtp_kv_pages = snap.dflash2_kv_len;
        hdr.mtp_slot_state_bytes = snap.dflash2_kv_ring.size();
        hdr.mtp_kv_page_bytes = snap.dflash2_kv_pos;
        hdr.mtp_last_hidden_floats = 0u;
    }
    hdr.mm_hash = snap.mm_hash;

    const std::string tmp_path = embkv_tmp_path(path);
    FILE* f = std::fopen(tmp_path.c_str(), "wb");
    if (!f) {
        throw std::runtime_error("engine::write_slot_snapshot_file: cannot open " + tmp_path);
    }
    uint64_t written = 0;
    try {
        auto wr = [&](const void* ptr, size_t n) {
            write_exact(f, ptr, n, tmp_path);
            written += n;
        };
        wr(&hdr, sizeof(hdr));
        wr(snap.tokens.data(), snap.tokens.size() * sizeof(int32_t));
        wr(snap.ple_hist.data(), snap.ple_hist.size() * sizeof(int64_t));
        wr(snap.seen_counts.data(), snap.seen_counts.size() * sizeof(int32_t));
        wr(snap.slot_state.data(), snap.slot_state.size());
        wr(snap.kv_pages.data(), snap.kv_pages.size());
        if (snap.has_mtp) {
            wr(snap.mtp_slot_state.data(), snap.mtp_slot_state.size());
            wr(snap.mtp_last_hidden.data(), snap.mtp_last_hidden.size() * sizeof(float));
            wr(snap.mtp_kv_pages.data(), snap.mtp_kv_pages.size());
        } else if (snap.has_dflash2) {
            wr(snap.dflash2_kv_ring.data(), snap.dflash2_kv_ring.size());
        }
        std::fflush(f);
        std::fclose(f);
        f = nullptr;
        std::error_code ec;
        std::filesystem::rename(tmp_path, path, ec);
        if (ec) {
            std::filesystem::remove(tmp_path, ec);
            throw std::runtime_error("engine::write_slot_snapshot_file: rename failed for " + path);
        }
    } catch (...) {
        if (f) std::fclose(f);
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        throw;
    }
    return written;
}

uint64_t Engine::snapshot_file_bytes(const SlotSnapshot& snap) {
    return uint64_t(sizeof(EmbKvHeader)) + snap.tokens.size() * sizeof(int32_t) +
           snap.ple_hist.size() * sizeof(int64_t) + snap.seen_counts.size() * sizeof(int32_t) +
           snap.slot_state.size() + snap.kv_pages.size() +
           (snap.has_mtp ? snap.mtp_slot_state.size() + snap.mtp_last_hidden.size() * sizeof(float) +
                               snap.mtp_kv_pages.size()
                         : (snap.has_dflash2 ? snap.dflash2_kv_ring.size() : 0u));
}

uint64_t Engine::read_slot_snapshot_file(const std::string& path, SlotSnapshot& out) {
    out = SlotSnapshot{};
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("engine::read_slot_snapshot_file: cannot open " + path);
    uint64_t nread = 0;
    try {
        auto rd = [&](void* dst, size_t n) {
            read_exact(f, dst, n, path);
            nread += n;
        };
        EmbKvHeader hdr{};
        rd(&hdr, sizeof(hdr));
        if (std::memcmp(hdr.magic, kEmbKvMagic, 8) != 0 || hdr.version != kEmbKvVersion) {
            throw std::runtime_error("engine::read_slot_snapshot_file: invalid header " + path);
        }
        const bool has_mtp = (hdr.flags & 1u) != 0u;
        const bool has_dflash2 = (hdr.flags & 2u) != 0u;
        // Bounds sanity before allocating (a corrupt header must not allocate terabytes).
        std::error_code ec;
        const uint64_t fsize = std::filesystem::file_size(path, ec);
        const uint64_t body = uint64_t(hdr.pos) * 4u + uint64_t(hdr.n_ple_hist) * 8u +
                              uint64_t(hdr.vocab) * 4u + hdr.slot_state_bytes +
                              uint64_t(hdr.n_kv_pages) * hdr.kv_page_bytes +
                              (has_mtp ? hdr.mtp_slot_state_bytes +
                                             uint64_t(hdr.mtp_last_hidden_floats) * 4u +
                                             uint64_t(hdr.n_mtp_kv_pages) * hdr.mtp_kv_page_bytes
                                       : (has_dflash2 ? hdr.mtp_slot_state_bytes : 0u));
        if (ec || sizeof(hdr) + body != fsize) {
            throw std::runtime_error("engine::read_slot_snapshot_file: size mismatch " + path);
        }
        out.model_fingerprint = hdr.model_fingerprint;
        out.kv_type = KvType(hdr.kv_type);
        out.pos = hdr.pos;
        out.slot_steps = hdr.slot_steps;
        out.rope_delta = hdr.rope_delta;
        for (int i = 0; i < 3; ++i) {
            out.open_blk_pos[size_t(i)] = hdr.open_blk_pos[i];
            out.mtp_open_blk_pos[size_t(i)] = hdr.mtp_open_blk_pos[i];
        }
        out.open_blk_valid = hdr.open_blk_valid;
        out.mtp_open_blk_valid = hdr.mtp_open_blk_valid;
        out.has_mtp = has_mtp;
        out.has_dflash2 = has_dflash2;
        out.mm_hash = hdr.mm_hash;
        out.tokens.resize(size_t(hdr.pos));
        rd(out.tokens.data(), out.tokens.size() * sizeof(int32_t));
        out.ple_hist.resize(hdr.n_ple_hist);
        rd(out.ple_hist.data(), out.ple_hist.size() * sizeof(int64_t));
        out.seen_counts.resize(hdr.vocab);
        rd(out.seen_counts.data(), out.seen_counts.size() * sizeof(int32_t));
        out.slot_state.resize(size_t(hdr.slot_state_bytes));
        rd(out.slot_state.data(), out.slot_state.size());
        out.kv_page_bytes = hdr.kv_page_bytes;
        out.kv_pages.resize(size_t(uint64_t(hdr.n_kv_pages) * hdr.kv_page_bytes));
        rd(out.kv_pages.data(), out.kv_pages.size());
        if (has_mtp) {
            out.mtp_slot_state.resize(size_t(hdr.mtp_slot_state_bytes));
            rd(out.mtp_slot_state.data(), out.mtp_slot_state.size());
            out.mtp_last_hidden.resize(hdr.mtp_last_hidden_floats);
            rd(out.mtp_last_hidden.data(), out.mtp_last_hidden.size() * sizeof(float));
            out.mtp_kv_page_bytes = hdr.mtp_kv_page_bytes;
            out.mtp_kv_pages.resize(size_t(uint64_t(hdr.n_mtp_kv_pages) * hdr.mtp_kv_page_bytes));
            rd(out.mtp_kv_pages.data(), out.mtp_kv_pages.size());
        } else if (has_dflash2) {
            out.dflash2_kv_len = hdr.n_mtp_kv_pages;
            out.dflash2_kv_pos = hdr.mtp_kv_page_bytes;
            out.dflash2_kv_ring.resize(size_t(hdr.mtp_slot_state_bytes));
            rd(out.dflash2_kv_ring.data(), out.dflash2_kv_ring.size());
        }
        std::fclose(f);
    } catch (...) {
        std::fclose(f);
        throw;
    }
    return nread;
}

void Engine::reset_slot(uint32_t slot) { impl_->reset_slot(slot); }

void Engine::reset_all_slots() {
    for (uint32_t s = 0; s < impl_->cfg.max_slots; ++s) {
        impl_->reset_slot(s);
    }
}

StepOutput Engine::decode_step(const std::vector<SlotToken>& batch, bool return_logits,
                               const LayerCaptureFn& on_layer) {
    return impl_->decode_step(batch, return_logits, on_layer);
}

SpecStepOutput Engine::speculative_step(const std::vector<SpecSlotReq>& batch, bool return_logits) {
    return impl_->speculative_step(batch, return_logits);
}

StepOutput Engine::prefill(uint32_t slot, const std::vector<int32_t>& tokens,
                           const kern::SampleParams& sample, bool update_seen, bool return_logits,
                           bool return_all_logits, const LayerCaptureFn& on_layer) {
    return impl_->prefill(slot, tokens, sample, update_seen, return_logits, return_all_logits,
                          on_layer);
}

StepOutput Engine::prefill_multimodal(uint32_t slot, const PrefillInput& input,
                                      const kern::SampleParams& sample, bool update_seen,
                                      bool return_logits, bool return_all_logits,
                                      const LayerCaptureFn& on_layer) {
    return impl_->prefill_multimodal(slot, input, sample, update_seen, return_logits,
                                     return_all_logits, on_layer);
}

MultimodalPrefillPlan Engine::prepare_multimodal_prefill(uint32_t slot,
                                                        const PrefillInput& input) const {
    return impl_->prepare_multimodal_prefill(slot, input);
}

StepOutput Engine::prefill_multimodal_chunk(MultimodalPrefillPlan& plan, size_t chunk_len,
                                            const kern::SampleParams& sample, bool update_seen,
                                            bool return_logits) {
    return impl_->prefill_multimodal_chunk(plan, chunk_len, sample, update_seen, return_logits);
}

std::string Engine::memory_report() const { return impl_->memory_report(); }

} // namespace ember
