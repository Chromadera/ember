// ember — Phase-1 resident decode engine (DESIGN §2.1, §4, §5, §7).
#pragma once

#include "ember/gguf.h"
#include "ember/kernels.h"
#include "ember/kv_pool.h"
#include "ember/model_spec.h"
#include "ember/runtime.h"
#include "ember/sync_backend.h"
#include "ember/tensor_catalog.h"
#include "ember/tokenizer.h"
#include "ember/chat.h"
#include "ember/weight_source.h"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ember {

enum class KvTierPolicy : uint8_t {
    Auto = 0,       // Placement follows the shared KV pool alone: Resident when the one max_ctx pool fits the VRAM headroom, Host when it does not. Expert placement is decided separately.
    Resident = 1,   // All QSA KV pages of the one shared pool resident in the VRAM arena
    Host = 2,       // Decoupled VRAM bkey + hot cache + pinned non-coherent host cold store
    // Deprecated spellings (kept so existing callers/tests keep compiling).
    // The user-facing CLI maps "vram" to Auto; there is no forced-resident mode.
    VramOnly = Resident,
    HostTiered = Host,
};

struct EngineConfig {
    KvType       kv_type = KvType::BF16;
    KvTierPolicy kv_tier = KvTierPolicy::Auto;
    uint32_t     kv_hot_blocks_per_layer = 4096; // HostTiered VRAM hot blocks per (slot, layer) (4096 = 16K tok)
    bool         kv_hot_blocks_explicit = false; // true when caller/CLI explicitly set kv_hot_blocks_per_layer
    bool         indexer_int8 = true;            // QSA indexer block keys as int8 + fp32 scale (44% less key VRAM/bandwidth,
                                                 // sdot4 scoring) instead of bf16; used for the 4x128 indexer shape only.
                                                 // EMBER_INDEXER_INT8=0 forces bf16 at runtime.
    uint32_t     max_slots = 1;                  // resident shared pool: 1..4; host pool: at most 4 active
    uint64_t     max_ctx_tokens = 0;             // shared KV budget; 0 = auto: min(262144, model ctx_train)
    uint32_t     max_batch = 16;                 // max M per decode_step (<= 16)
    uint32_t     prefill_chunk_size = 512;       // max window W per prefill chunk (lazily allocated)
    int          device_ordinal = -1;            // -1 = auto best RDNA3+ GPU; >= 0 = explicit ordinal
    uint64_t     arena_granule_bytes = 2ull << 20; // 2 MiB
    bool         use_hip_graph = true;             // capture & replay decode_step via hipGraph

    // Phase 3d-2: Lossless MTP speculative decoding (single-stream and parallel slots).
    // When enable_mtp is true (or mtp_model_path is non-empty), the engine loads the
    // 1-layer QSA+MoE MTP head either from mtp_model_path (standalone GGUF, e.g. Flash)
    // or from blk.<n_layers>.* inside the main GGUF (combined, e.g. Qwen4-35B-A3B).
    bool        enable_mtp = false;
    std::string mtp_model_path;               // optional standalone MTP GGUF
    uint32_t    mtp_max_draft = 3;            // max draft tokens d per round (1..5)
    bool        mtp_adaptive = true;          // self-tuning per-slot d in {0..mtp_max_draft} via acceptance EMA + measured round ms/tok
    uint32_t    mtp_draft_vocab = 0;          // 0 = full vocab. N > 0: MTP *draft* steps score only LM-head rows [0, N)
                                              // (verify always uses the full head, so decoding stays lossless; drafts of
                                              // tokens >= N are simply never proposed). Ignored when the 2-bit screened head is active.
    bool        enable_suffix_draft = true;   // lossless 4-gram suffix-lookup drafter in greedy speculative_step

    // Phase D3/D4: Lossless DFlash2 block-diffusion speculative decoding (docs/DFLASH2_PLAN.md).
    // Non-empty dflash2_model_path implies enable_dflash2 = true. Mutually exclusive with enable_mtp.
    bool        enable_dflash2 = false;
    std::string dflash2_model_path;           // HF safetensors dir/file or FITQ .fitq file/dir
    uint32_t    dflash2_max_verify = 8;       // max verified block width B in 2..8 (clamped to draft block_size)
    bool        dflash2_adaptive = true;      // self-calibrating verify_B in {1, 2, 4, 6, 8}
    bool        dflash2_codebooks_in_ram = false; // auto-enabled when free VRAM < 1.5 GiB, or forced here

    // Phase 4: Tiered memory (Flash-Next & 16 GB VRAM cap, DESIGN §4.2, §5.2–5.3).
    double      vram_cap_gib = 0.0;           // 0 = uncapped; >0 caps total engine VRAM (e.g. 16.0)
    uint64_t    vram_reserve_mib = 0;         // 0 = auto (1024 MiB native, 1536 MiB WSL)
    uint32_t    cpu_threads = 0;              // 0 = auto polite physical cores (capped to 16)
    bool        online_lfu = true;            // online LFU-with-decay expert hot-swap in hybrid mode
    bool        warm_cold_experts = false;    // pre-fault cold experts into host RAM after resident MADV_PAGEOUT
    double      host_budget_gib = 0.0;        // Phase 3: total host RAM budget (cold experts + host KV); 0 = auto (32 GiB / MemAvailable-4 GiB)
    bool        host_cold_anon = true;        // Phase 3: copy cold experts into an anonymous host store instead of file-backed mmap
    std::string expert_profile_path;          // optional routing profile for static hot fill
    std::string dump_profile_path;            // optional path to write routing counts on close
    std::string ngram_table_path;             // optional external PLE n-gram table (sharded BF16/FP8 dir or .gguf)
};

struct SlotToken {
    uint32_t slot = 0;
    int32_t  token_id = 0;
    kern::SampleParams sample{};          // temperature == 0 -> greedy argmax
    bool     update_seen = true;          // increment per-slot seen count for sampled token
};

struct StepOutput {
    std::vector<int32_t> tokens;          // [M] sampled output token per batch item
    std::vector<float>   logits;          // [M][vocab] when return_logits=true, else empty
};

// One encoded image (or video) slice inside a multimodal prefill prompt.
// `embeds` points to [n_tokens][hidden] fp32 on host, where
// n_tokens = grid_t * (grid_h / spatial_merge) * (grid_w / spatial_merge).
struct ImageEmbedSlice {
    size_t       token_offset = 0;  // index in PrefillInput::tokens where image tokens start
    uint32_t     grid_t = 1;        // temporal grid (1 for still images)
    uint32_t     grid_h = 0;        // ViT patch grid height (before spatial_merge)
    uint32_t     grid_w = 0;        // ViT patch grid width (before spatial_merge)
    uint32_t     spatial_merge = 2; // spatial merge factor (2 for Qwen4 / Qwen3-VL)
    const float* embeds = nullptr;  // [n_tokens][hidden] fp32 on host
};

// Unified prefill input supporting mixed text + image sequences.
// `tokens` retains `image_token_id` at image positions so PLE n-gram hashing
// and dilated conv match HF `ple_input_ids` / llama.cpp `llm_graph_input_ple`.
struct PrefillInput {
    std::vector<int32_t>         tokens;
    std::vector<ImageEmbedSlice> images; // sorted by token_offset, non-overlapping
};

struct SpecSlotReq {
    uint32_t slot = 0;
    int32_t  token_id = 0;                // last emitted (pending) token for this slot
    kern::SampleParams sample{};          // temperature == 0 -> exact greedy; > 0 -> lossless rejection
    bool     update_seen = true;          // increment per-slot seen count for every emitted token
    int32_t  draft_override = -1;         // -1 = use adaptive/config d; >= 0 = force exact d (0..mtp_max_draft)
};

struct SpecSlotResult {
    uint32_t             slot = 0;
    std::vector<int32_t> emitted;         // 1 .. d+1 tokens (accepted drafts + bonus/correction)
    uint32_t             drafted = 0;     // number of tokens drafted this round
    uint32_t             accepted = 0;    // number of drafted tokens accepted (0..drafted)
    std::vector<float>   draft_logits;    // [drafted][vocab] when return_logits=true, else empty
    std::vector<float>   target_logits;   // [drafted+1][vocab] when return_logits=true, else empty
};

struct SpecStepOutput {
    std::vector<SpecSlotResult> results;  // [B] in the same order as input batch
};

// Cumulative speculative decoding telemetry (covers both MTP and DFlash2).
struct SpeculativeStats {
    uint64_t rounds = 0;          // total slot-rounds executed
    uint64_t drafted_tokens = 0;  // total draft tokens proposed
    uint64_t accepted_tokens = 0; // total draft tokens accepted
    uint64_t emitted_tokens = 0;  // total tokens emitted (accepted + bonus/correction)
    uint32_t last_verify_B = 1;   // most recent verify window width (1 + d)
    double   draft_ms = 0.0;      // cumulative draft time (ms)   [DFlash2 only]
    double   verify_ms = 0.0;     // cumulative target verify time (ms) [DFlash2 only]
    double   commit_ms = 0.0;     // cumulative commit/rollback/KV-update time (ms)
    // MTP measures a whole round (draft+verify+commit+extend) for its adaptive cost
    // model; only rounds that pass that path are timed, hence the separate count.
    uint64_t timed_rounds = 0;
    double   round_ms = 0.0;      // cumulative measured round wall time (ms) [MTP]

    double acceptance_rate() const {
        return drafted_tokens > 0 ? double(accepted_tokens) / double(drafted_tokens) : 0.0;
    }
    double acceptance_length() const {
        return rounds > 0 ? double(emitted_tokens) / double(rounds) : 0.0;
    }
};

// Phase 6A: Complete turn-boundary snapshot of a slot (GDN + conv + PLE +
// QSA KV pages + indexer block keys + open block + seen counts + optional MTP).
struct SlotSnapshot {
    uint64_t               model_fingerprint = 0;
    KvType                 kv_type = KvType::BF16;
    uint64_t               pos = 0;
    uint64_t               slot_steps = 0;
    int64_t                rope_delta = 0;
    std::array<int32_t, 3> open_blk_pos{0, 0, 0};
    uint8_t                open_blk_valid = 0;
    std::array<int32_t, 3> mtp_open_blk_pos{0, 0, 0};
    uint8_t                mtp_open_blk_valid = 0;
    bool                   has_mtp = false;
    bool                   has_dflash2 = false;
    // Content hash of the images inside this prefix (0 = text-only). Set by the PrefixCache;
    // persisted in the `.embkv` header so text-only lookups never alias multimodal prefixes.
    uint64_t               mm_hash = 0;

    std::vector<int32_t>   tokens;           // [pos] exact prefix tokens
    std::vector<int64_t>   ple_hist;         // PleHasher::snapshot()
    std::vector<int32_t>   seen_counts;      // [vocab] presence-penalty counts
    std::vector<uint8_t>   slot_state;       // SlotStates flat blob
    uint64_t               kv_page_bytes = 0;
    std::vector<uint8_t>   kv_pages;         // [n_pages * kv_page_bytes]

    // Optional MTP state (populated when has_mtp == true)
    std::vector<uint8_t>   mtp_slot_state;
    std::vector<float>     mtp_last_hidden;  // [hc_dim]
    uint64_t               mtp_kv_page_bytes = 0;
    std::vector<uint8_t>   mtp_kv_pages;

    // Optional DFlash2 sliding-window draft KV ring state (populated when has_dflash2 == true)
    uint32_t               dflash2_kv_len = 0;
    uint64_t               dflash2_kv_pos = 0;
    std::vector<uint8_t>   dflash2_kv_ring;

    uint64_t total_bytes() const {
        return tokens.size() * sizeof(int32_t) +
               ple_hist.size() * sizeof(int64_t) +
               seen_counts.size() * sizeof(int32_t) +
               slot_state.size() + kv_pages.size() +
               mtp_slot_state.size() + mtp_last_hidden.size() * sizeof(float) +
               mtp_kv_pages.size() + dflash2_kv_ring.size();
    }
};

// Lightweight header + token prefix read from an on-disk `.embkv` snapshot file
// without reading the KV/GDN payload (used for instant startup cache indexing).
struct SlotSnapshotMeta {
    uint64_t             model_fingerprint = 0;
    KvType               kv_type = KvType::BF16;
    uint64_t             pos = 0;
    bool                 has_mtp = false;
    bool                 has_dflash2 = false;
    uint64_t             mm_hash = 0;   // see SlotSnapshot::mm_hash
    uint64_t             file_bytes = 0;
    std::vector<int32_t> tokens;
};

// Concurrency Phase 2: the NON-KV per-slot state at a page-aligned position
// (pos % kQsaPageTokens == 0): GDN recurrent state + conv history, PLE conv state and
// n-gram hasher, open-block keys, seen counts, rope_delta / open-block 3-D position,
// and (MTP) the drafter's slot state + d_last_hidden. With the trunk (and MTP) KV pages
// below `pos` shared by refcount (TokenPool::share_prefix), it reconstructs the slot
// exactly: Engine::fork_slot_prefix. ~63-220 MiB, vs multi-GiB for the KV itself.
struct SlotStateSnapshot {
    uint64_t               model_fingerprint = 0;
    KvType                 kv_type = KvType::BF16;
    uint64_t               pos = 0;
    uint64_t               slot_steps = 0;
    int64_t                rope_delta = 0;
    std::array<int32_t, 3> open_blk_pos{0, 0, 0};
    uint8_t                open_blk_valid = 0;
    std::array<int32_t, 3> mtp_open_blk_pos{0, 0, 0};
    uint8_t                mtp_open_blk_valid = 0;
    bool                   has_mtp = false;
    bool                   has_dflash2 = false;
    uint64_t               mm_hash = 0;
    std::vector<int32_t>   tokens;           // [pos]
    std::vector<int64_t>   ple_hist;
    std::vector<int32_t>   seen_counts;      // [vocab]
    std::vector<uint8_t>   slot_state;
    std::vector<uint8_t>   mtp_slot_state;
    std::vector<float>     mtp_last_hidden;  // [hc_dim]
    uint32_t               dflash2_kv_len = 0;
    uint64_t               dflash2_kv_pos = 0;
    std::vector<uint8_t>   dflash2_kv_ring;

    uint64_t total_bytes() const {
        return tokens.size() * sizeof(int32_t) + ple_hist.size() * sizeof(int64_t) +
               seen_counts.size() * sizeof(int32_t) + slot_state.size() +
               mtp_slot_state.size() + mtp_last_hidden.size() * sizeof(float) +
               dflash2_kv_ring.size();
    }
};

// KV page accounting across both pools (trunk + MTP), for shared-prefix metrics.
struct KvPageStats {
    uint64_t pages = 0;         // distinct live pages
    uint64_t shared_pages = 0;  // distinct pages referenced by >= 2 slots
    uint64_t slot_refs = 0;     // sum over slots of live page references
};

// Concurrency Phase 2: a prepared multimodal prompt for resumable chunked prefill.
// prepare_multimodal_prefill() validates the image slices and computes the exact HF
// get_rope_index 3-D (t, h, w) schedule for the WHOLE prompt once; each
// prefill_multimodal_chunk() call then advances `cursor` by up to `chunk_len` tokens.
// The image embeds are NOT copied: the caller keeps `input.images[*].embeds` alive until
// the plan is done. Chunk boundaries that are multiples of EngineConfig::prefill_chunk_size
// reproduce single-shot prefill_multimodal bit for bit.
struct MultimodalPrefillPlan {
    uint32_t             slot = 0;
    uint64_t             base_pos = 0;        // slot_pos(slot) when the plan was made
    int64_t              rope_delta_before = 0;
    int64_t              rope_delta_after = 0;
    PrefillInput         input;               // full prompt (tokens + image slices)
    std::vector<int32_t> pos_thw;             // [tokens.size()][3]
    size_t               cursor = 0;          // tokens already prefilled
    bool done() const { return cursor >= input.tokens.size(); }
};

// Optional diagnostic callback invoked on host after each layer `layer_idx`,
// receiving the post-layer hidden state S [M][hc_streams * hidden] fp32.
using LayerCaptureFn =
    std::function<void(uint32_t layer_idx, const float* s_host, uint32_t M, uint32_t hc_dim)>;

class Engine {
public:
    static std::unique_ptr<Engine> open(const std::string& model_path,
                                        const EngineConfig& cfg = {});
    ~Engine();

    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    const ModelSpec&    spec() const;
    const Catalog&      catalog() const;
    const GgufFile&     gguf() const;
    const WeightSource& weight_source() const;
    bool                is_fitq() const;
    Tokenizer           load_tokenizer() const;
    ChatTemplate        detect_chat_template() const;
    const EngineConfig& config() const;

    rt::Device&         device();
    const rt::Device&   device() const;
    SyncBackend&        sync_backend();

    uint64_t slot_pos(uint32_t slot) const;
    int64_t  slot_rope_delta(uint32_t slot) const;
    void     reset_slot(uint32_t slot);
    void     reset_all_slots();

    // True when MTP speculative weights and state were loaded.
    bool     has_mtp() const;
    // True when DFlash2 block-diffusion speculative weights and state were loaded.
    bool     has_dflash2() const;
    // True when either MTP or DFlash2 speculative decoding is active.
    bool     has_speculative() const { return has_mtp() || has_dflash2(); }
    // Cumulative speculative decoding telemetry (MTP or DFlash2).
    SpeculativeStats speculative_stats() const;
    void             reset_speculative_stats();

    // KV capacity accounting (scheduler admission control / per-slot overflow isolation).
    // max_ctx_tokens(): the per-slot position limit (== EngineConfig::max_ctx_tokens, which
    //   is also the shared pool budget).
    // kv_capacity_tokens(): total KV tokens the pool(s) can hold across all slots.
    // free_kv_tokens(): KV tokens still allocatable now (whole free pages; min over the
    //   trunk and MTP pools).
    // kv_append_cost_tokens(slot, n): how many of free_kv_tokens() appending n tokens to
    //   `slot` would consume (0 when it stays inside already-allocated pages).
    uint64_t max_ctx_tokens() const;
    uint64_t kv_capacity_tokens() const;
    uint64_t free_kv_tokens() const;
    uint64_t kv_append_cost_tokens(uint32_t slot, uint64_t n_tokens) const;

    // Phase 0/1 span-lease telemetry (trunk pool; read-only).
    // kv_pool_tokens(): shared pool capacity in tokens (not slots*max_ctx).
    // kv_used_units()/kv_unit_tokens(): resident pages of 256 tokens, or host
    //   segments of the runtime span size (max_ctx/slots, block-aligned).
    // kv_span_tokens(): the effective default span / allocation unit.
    // kv_span_ctx(slot): the stream's current lease tokens (0 if none).
    // kv_span_claimed(slot): a claim_span() lease is active for the slot.
    // kv_placement(): "resident" or "host".
    uint64_t kv_pool_tokens() const;
    // Phase 3 host-memory telemetry: host cold-store bytes of the trunk pool
    // (kv_cold_bytes) and of trunk+MTP combined (host_kv_bytes, the amount
    // reserved against the Phase 3 host budget at load). Zero for a resident pool.
    uint64_t kv_cold_bytes() const;
    uint64_t host_kv_bytes() const;
    uint64_t kv_span_tokens() const;
    uint32_t kv_used_units() const;
    uint32_t kv_unit_tokens() const;
    uint32_t kv_span_ctx(uint32_t slot) const;
    bool     kv_span_claimed(uint32_t slot) const;
    const char* kv_placement() const;

    // Phase 0/1 span leases on the trunk pool (scheduler admission/growth/
    // release). Phase 2b: with MTP in shared-host mode the MTP shadow pool is
    // a second shared pool and these wrappers mirror every claim/grow/release
    // into it so both pools keep identical occupancy maps; in VramOnly mode
    // release_span also frees the MTP pool's pages for the stream.
    // claim_span appends max(need_pages, min_pages) units (resident pages /
    // host segments) or returns false unchanged; grow_span appends add_pages;
    // release_span returns the whole lease. See TokenPool::claim_span.
    bool claim_span(uint32_t stream, uint32_t need_pages, uint32_t min_pages);
    bool grow_span(uint32_t stream, uint32_t add_pages);
    void release_span(uint32_t stream);

    // True when one or more routed experts are offloaded to host RAM/mmap (Phase 4 hybrid mode).
    bool     is_hybrid() const;

    // Elastic Vision VRAM lending: temporarily release hybrid expert VRAM slabs for
    // on-demand image encoding, then restore them verbatim before prefill/decode resumes.
    uint64_t borrow_vram_for_vision(uint64_t need_bytes);
    void     restore_vram_after_vision();

    // Phase 3 cold-expert host-store telemetry (ExpertCache placement plan;
    // both container paths — GGUF init() and FITQ init_fitq(); zero/false when
    // there is no hybrid cold set or the legacy mmap path is in use):
    //   expert_cold_host_bytes(): packed bytes of the cold-expert set;
    //   expert_host_budget_bytes(): effective TOTAL host budget (cold + host KV);
    //   expert_cold_store_anon(): cold experts were copied to an anonymous store;
    //   expert_cold_store_mlocked(): anonymous cold-expert store is mlock()'d;
    //   host_pinned_bytes(): live tracked PinnedHost bytes on the engine device;
    //   ngram_io_backend(): "none" | "uring" | "mmap" | "auto" for PLE prefill I/O.
    uint64_t expert_cold_host_bytes() const;
    uint64_t expert_host_budget_bytes() const;
    bool     expert_cold_store_anon() const;
    bool     expert_cold_store_mlocked() const;
    uint64_t host_pinned_bytes() const;
    const char* ngram_io_backend() const;

    // Write observed expert routing counts to `path` (reusable via EngineConfig::expert_profile_path).
    void     dump_expert_profile(const std::string& path) const;

    // Stable 64-bit model+KV fingerprint used to validate RAM/SSD prefix snapshots.
    uint64_t model_fingerprint() const;

    // Phase 6A: Bit-exact slot snapshot & restore (RAM or direct-streamed SSD `.embkv` file).
    // `tokens` must have size == slot_pos(slot).
    SlotSnapshot save_slot_snapshot(uint32_t slot, const std::vector<int32_t>& tokens) const;
    void         restore_slot_snapshot(uint32_t slot, const SlotSnapshot& snap);

    // Direct GPU <-> pinned-host <-> SSD streaming (no full-size RAM copy; ideal for Flash-Next).
    // Returns bytes written / restored token count.
    uint64_t     save_slot_snapshot_file(uint32_t slot, const std::vector<int32_t>& tokens,
                                         const std::string& path, uint64_t mm_hash = 0) const;
    uint64_t     restore_slot_snapshot_file(uint32_t slot, const std::string& path);

    // Read only header + token array from an `.embkv` file (fast startup scan).
    static bool  read_slot_snapshot_meta(const std::string& path, SlotSnapshotMeta& out);

    // Serialize / deserialize an in-memory SlotSnapshot to an atomic `.embkv` file.
    // Both are pure host I/O (no GPU, no engine state): safe on a background I/O thread.
    static uint64_t write_slot_snapshot_file(const SlotSnapshot& snap, const std::string& path);
    // Reads a whole `.embkv` file into `out` (validated by restore_slot_snapshot later).
    // Returns the bytes read; throws on a malformed or truncated file.
    static uint64_t read_slot_snapshot_file(const std::string& path, SlotSnapshot& out);
    // Exact `.embkv` size of `snap` once written (header + payload).
    static uint64_t snapshot_file_bytes(const SlotSnapshot& snap);

    // Serialized snapshot IMAGES (Concurrency Phase 2): the exact `.embkv` file bytes in a
    // caller-provided host buffer. With a PINNED buffer the GPU parts move by DMA straight
    // into / out of the image (no intermediate copy), and a background thread can write the
    // image to disk or read a file into it with no GPU involvement.
    // Bytes the image of `slot` at its current position needs.
    uint64_t snapshot_image_bytes(uint32_t slot) const;
    // Serialize `slot` (tokens.size() == slot_pos) into dst[0..capacity). Returns the bytes.
    uint64_t save_slot_snapshot_image(uint32_t slot, const std::vector<int32_t>& tokens,
                                      void* dst, uint64_t capacity, uint64_t mm_hash = 0) const;
    // Restore `slot` from an image (validated like restore_slot_snapshot_file). Returns pos.
    uint64_t restore_slot_snapshot_image(uint32_t slot, const void* image, uint64_t bytes);

    // -- Concurrency Phase 2: zero-copy shared-prefix forks --------------------------
    // Capture the non-KV state of `slot` (tokens.size() must equal slot_pos(slot), and be a
    // multiple of kQsaPageTokens).
    SlotStateSnapshot save_slot_state(uint32_t slot, const std::vector<int32_t>& tokens) const;
    // Make `dst` an exact copy of a slot that sat at `page_aligned_pos` with `state`: the
    // first page_aligned_pos / kQsaPageTokens trunk (and MTP) KV pages of `src` are shared by
    // refcount (no KV bytes copied, no new KV pages), and `state` is uploaded. `src` must
    // still hold those pages (slot_pos(src) >= page_aligned_pos, same prefix). `dst` is reset
    // first. Returns page_aligned_pos, or 0 (dst left reset) when sharing is unavailable
    // (HostTiered KV, mismatched state, src shorter).
    uint64_t fork_slot_prefix(uint32_t dst, uint32_t src, uint64_t page_aligned_pos,
                              const SlotStateSnapshot& state);
    // Page accounting of the trunk + MTP pools (VramOnly; zeros for HostTiered).
    KvPageStats kv_page_stats() const;
    // True when KV pages can be shared between slots (VramOnly trunk and MTP pools).
    bool supports_prefix_sharing() const;

    // Execute one resident decode step across M slots (1 <= M <= max_batch).
    // All slots in `batch` must be distinct and < max_slots.
    StepOutput decode_step(const std::vector<SlotToken>& batch,
                           bool return_logits = false,
                           const LayerCaptureFn& on_layer = nullptr);

    // Execute one lossless MTP speculative decode round across B distinct slots.
    // Total verified tokens sum_i(1 + d_i) must fit in max_batch (clamped automatically
    // if needed, or at least 1 token per slot).
    // Requires has_mtp() == true; throws otherwise.
    SpecStepOutput speculative_step(const std::vector<SpecSlotReq>& batch,
                                    bool return_logits = false);

    // Prefill T >= 1 prompt tokens into `slot` using the Phase-2 chunked prefill path
    // (WMMA GEMM, grouped MoE prefill, chunked C=64 GDN, BF16-WMMA QSA dense/sparse).
    // Samples the next token after tokens[T-1] using `sample` (and `update_seen`).
    //   - return_logits=true, return_all_logits=false: out.logits has [1][vocab] (last token).
    //   - return_all_logits=true: out.logits has [T][vocab] (all prompt positions).
    StepOutput prefill(uint32_t slot,
                       const std::vector<int32_t>& tokens,
                       const kern::SampleParams& sample = {},
                       bool update_seen = false,
                       bool return_logits = false,
                       bool return_all_logits = false,
                       const LayerCaptureFn& on_layer = nullptr);

    // Multimodal prefill: supports interleaved text and encoded image slices with
    // exact 3-D M-RoPE (mrope_section = [11, 11, 10]), per-slot rope_delta tracking
    // for subsequent text prefill / decode / MTP, and exact PLE image_token_id hashing.
    StepOutput prefill_multimodal(uint32_t slot,
                                  const PrefillInput& input,
                                  const kern::SampleParams& sample = {},
                                  bool update_seen = false,
                                  bool return_logits = false,
                                  bool return_all_logits = false,
                                  const LayerCaptureFn& on_layer = nullptr);

    // Resumable chunked multimodal prefill (see MultimodalPrefillPlan). `prepare` touches no
    // GPU state. Each chunk appends tokens [cursor, cursor + n) to plan.slot (whose position
    // must still be base_pos + cursor) with the plan's exact 3-D M-RoPE positions, and
    // samples the next token only on the final chunk (out.tokens is empty otherwise).
    MultimodalPrefillPlan prepare_multimodal_prefill(uint32_t slot, const PrefillInput& input) const;
    StepOutput prefill_multimodal_chunk(MultimodalPrefillPlan& plan, size_t chunk_len,
                                        const kern::SampleParams& sample = {},
                                        bool update_seen = false,
                                        bool return_logits = false);

    // Human-readable VRAM + arena + pool breakdown.
    std::string memory_report() const;

private:
    struct Impl;
    explicit Engine(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace ember
