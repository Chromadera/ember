// Phase 2 host-pool unit test (Brief D, tests/phase02/).
//
// Standalone main() (via ../cpu/harness.h, like tests/phase01/
// test_kv_lease.cpp) for the shared host TokenPool added by agent A per
// Shared host KV pool segment allocator contract:
//
//   Config::shared_host_pool            (default false)
//   bool     shared_host_pool() const
//   const uint32_t* span_start_dev() const        (null unless shared host)
//   uint32_t span_start_blocks(stream) const      (global block start; 0 else)
//   uint8_t*  cold_block_host(slot, layer, local_blk) const
//   uint8_t*  bkey_block_dev(slot, layer, local_blk) const   (bf16 or int8 record)
//   uint64_t  bkey_bytes() const
//   claim_span / grow_span / release_span / span_ctx / pool_tokens /
//   used_units / unit_tokens / free_tokens        (shared-host semantics)
//
// Backend under test: HostTiered on the null device. The null device
// maps host memory directly (Device::alloc_host_mapped_noncoherent
// returns mapped=true on !have_hip, src/runtime/runtime.cpp), so host
// memory *is* device memory and cold/bkey/span_start_dev pointers can
// be dereferenced and offset-checked here; no kernel ever runs.
//
// Scale: production, deliberately NOT shrunk. max_ctx = 262,144 tokens
// with the fixed 65,536-token segment gives exactly n_segments = 4, and
// the tiny spec (2 QSA layers, kv_dim=v_dim=32, idx_dim=16, BF16) keeps
// the allocations test-sized: kv_block_bytes = 4*(64+64) = 512 B, so the
// shared cold pool is 2*65,536*512 = 64 MiB (legacy: 4 slots x = 256 MiB).
// Every expected size below is derived from layout()/kv_block_bytes()/
// idx_dim() formulas, not hardcoded MiB (except where the report-string
// check derives its own expected MiB the same way).
//
// NOT registered in CMake (per brief); the integrator compiles it
// manually (see README.md in this directory). It will NOT compile
// against the pre-Phase-2 tree (shared_host_pool & friends do not exist
// yet) — that compile failure is itself the contract check on agent A.
//
// Assumptions the contract leaves implicit — each asserted here and
// flagged in README.md; if A chose different semantics these are the
// assertions to revisit (report, don't silently weaken):
//   S1. Shared claim/grow failure is atomic: lease (start_seg/n_seg/
//       span_ctx), span_claimed, pos, span_start_blocks/dev entry,
//       used_units and free_tokens are all unchanged on `false`
//       (contract SS1 "leave lease/owner/pos/span untouched").
//   S2. want==0 claim and add==0 grow are TRUE no-ops: success, no lease
//       created, span_claimed stays false (contract SS1 wording).
//   S3. append() past a claimed span: SS1 says append tries a forward
//       grow_span to cover pos+n. SS4's shorthand "append fills and is
//       refused past the span" is therefore tested two ways: refused
//       when the forward segment is owned/full (this file), and
//       auto-grows when the forward segment is free (this file too).
//       The refusal at the pool edge (span already 262,144) is the
//       only unconditional refusal.
//   S4. append() auto-claim (no lease) sets span_claimed, exactly like
//       an explicit claim_span of ceil((pos+n)/65,536) segments.
//   S5. Shared double-claim of an already-leased stream is UNSPECIFIED
//       in SS1 and deliberately NOT tested on the shared path. (The
//       legacy path pins the 13014ad accumulating behaviour instead,
//       per SS1 "exactly as at 13014ad".)
//   S6. cold_block_host/bkey_block_dev return nullptr for slot >=
//       n_slots, layer >= qsa_layers, or a block whose (shared: global,
//       legacy: local) index >= max_blocks. A local block inside the
//       pool but past the stream's span is caller error and NOT tested.
//   S7. capacity_tokens() on the shared path is unspecified in SS1 and
//       deliberately NOT asserted (legacy value IS asserted: SS1 pins
//       legacy accounting exactly).
//   S8. Legacy (shared_host_pool=false) pinning, all from the 13014ad
//       code: cold/bkey [slot][layer] addressing, claim_span
//       accumulating start_seg = stream * (max_ctx/65,536), lease-only
//       release_span (pos NOT reset; free_slot resets pos), claimed
//       append refused past span_ctx (no auto-grow), free_tokens() =
//       sum of per-slot headroom, capacity = n_slots * max_ctx.
//   S9. rollback(shared) truncates pos only (span/segments untouched)
//       and invalidates hot from ceil(new_pos/4); tested at a
//       block-aligned new_pos where ceil == legacy floor, so hot_dir
//       local indexing is pinned without pinning ceil-vs-floor.
//       rollback(new_pos > pos) throwing is pre-existing behaviour
//       (both backends at 13014ad), asserted as a flagged extra.
//  S10. report() still prints the Phase-1 format with the word sizes
//       swapped for the shared layout ("cold host N MiB" / "bkey VRAM
//       N MiB"); the expected N is derived (bytes>>20), so a format
//       change fails here first — integrator to update both together.

#include "ember/arena.h"
#include "ember/kv_pool.h"
#include "ember/model_spec.h"
#include "ember/runtime.h"

#include "../cpu/harness.h"

#include <cstdint>
#include <memory>
#include <string>

namespace {

using ember::ArenaConfig;
using ember::KvType;
using ember::ModelSpec;
using ember::TokenPool;
using ember::VramArena;

constexpr uint32_t kSlots = 4;
constexpr uint64_t kMaxCtx = 262144;
constexpr uint32_t kSegTokens = ember::kKvHostSegmentTokens; // 65,536
constexpr uint32_t kNSeg = uint32_t(kMaxCtx / kSegTokens);   // 4
constexpr uint32_t kBlocksPerSeg = kSegTokens / ember::kQsaBlockSize; // 16,384
constexpr uint32_t kMaxBlocks = uint32_t(kMaxCtx / ember::kQsaBlockSize); // 65,536
constexpr uint32_t kHotBlocks = 128; // per (slot, layer); formula-checked below

// Same tiny spec as tests/phase01/test_kv_lease.cpp: 8 layers, QSA at
// 3 and 7 => exactly 2 QSA layers, kv 1x32, indexer dim 16.
ModelSpec spec_tiny() {
    ModelSpec s;
    s.arch = "qwen4exp";
    s.n_layers = 8;
    for (uint32_t i = 0; i < 8; ++i) {
        s.layers.push_back(i % 4 == 3 ? ember::LayerKind::Qsa : ember::LayerKind::Gdn);
    }
    s.hidden = 64;
    s.vocab = 8;
    s.ctx_train = 1048576;
    s.qsa_heads = 2;
    s.qsa_kv_heads = 1;
    s.qsa_head_dim = 32;
    s.qsa_head_dim_v = 32;
    s.qsa_kv_dim = 32;
    s.qsa_v_dim = 32;
    s.indexer_heads = 2;
    s.indexer_dim = 16;
    s.indexer_top_k = 2048;
    s.gdn_head_dim = 16;
    s.gdn_qk_heads = 2;
    s.gdn_v_heads = 3;
    s.gdn_key_dim = 32;
    s.gdn_value_dim = 48;
    s.gdn_conv_kernel = 4;
    s.gdn_conv_dim = 2 * 32 + 48;
    // ple.present == false (default).
    return s;
}

struct Fixture {
    std::unique_ptr<ember::rt::Device> dev;
    ModelSpec spec;
    VramArena arena;
    TokenPool pool;

    explicit Fixture(bool shared) : Fixture(shared, next_id()) {}

    Fixture(bool shared, const std::string& id)
        : dev(ember::rt::Device::open_null()), spec(spec_tiny()),
          arena(*dev, arena_cfg(), "phase02_arena_" + id),
          pool(*dev, arena, spec, pool_cfg(shared, id)) {
        // Geometry every assertion below assumes (contract SS4/SS1).
        ember_test::expect_eq(pool.layout().qsa_layers, uint64_t(2),
                              "tiny spec: exactly 2 QSA layers");
        ember_test::expect_eq(pool.max_blocks(), uint64_t(kMaxBlocks),
                              "max_blocks == max_ctx/4 == 65,536");
        ember_test::expect_eq(pool.kv_block_bytes(),
                              uint64_t(ember::kQsaBlockSize) *
                                  (pool.layout().k_tok_bytes + pool.layout().v_tok_bytes),
                              "kv_block_bytes == 4*(k_tok+v_tok) per layer");
        ember_test::expect_true(pool.host_tiered(), "HostTiered fixture");
        ember_test::expect_eq(pool.layout().page_granules(128ull << 10), uint64_t(1),
                              "tiny page == 1 granule (arena sanity)");
    }

    static int next_id() {
        static int n = 0;
        return ++n;
    }
    // Distinct arena/pool names per fixture (device tracker records by
    // name; sequential fixtures are destroyed before the next is built).
    Fixture(bool shared, int id) : Fixture(shared, std::to_string(id)) {}

    static ArenaConfig arena_cfg() {
        ArenaConfig c;
        c.granule_bytes = 128ull << 10;
        c.n_granules = 16; // host path never allocates pages; size is a sanity floor
        return c;
    }
    static TokenPool::Config pool_cfg(bool shared, const std::string& id) {
        TokenPool::Config pc;
        pc.kv = KvType::BF16;
        pc.n_slots = kSlots;
        pc.max_ctx_tokens = kMaxCtx;
        pc.name = "phase02_pool_" + id;
        pc.storage_mode = ember::KvStorageMode::HostTiered;
        pc.shared_host_pool = shared;
        pc.hot_blocks_per_layer = kHotBlocks;
        return pc;
    }

    // Shared-path accounting (SS1): used = sum of n_seg, free = free segs.
    void expect_shared_accounting(uint32_t used_segs, const char* what) const {
        ember_test::expect_eq(pool.used_units(), uint64_t(used_segs), what);
        ember_test::expect_eq(pool.free_tokens(),
                              uint64_t(kNSeg - used_segs) * kSegTokens,
                              "shared free_tokens == free_segments*65,536 (SS1)");
        ember_test::expect_eq(pool.pool_tokens(), uint64_t(kMaxCtx), "pool_tokens");
        ember_test::expect_eq(pool.unit_tokens(), uint64_t(kSegTokens), "unit 65,536");
    }
    void expect_shared_drained(const char* what) const {
        expect_shared_accounting(0, what);
        for (uint32_t s = 0; s < kSlots; ++s) {
            ember_test::expect_eq(pool.span_ctx(s), uint64_t(0), "drained: span 0");
            ember_test::expect_eq(pool.pos(s), uint64_t(0), "drained: pos 0");
            ember_test::expect_eq(pool.span_start_blocks(s), uint64_t(0),
                                  "drained: span_start_blocks 0");
            ember_test::expect_true(!pool.span_claimed(s), "drained: unclaimed");
            ember_test::expect_eq(pool.lease(s).n_seg, uint64_t(0), "drained: n_seg 0");
        }
        expect_span_start_dev_synced("drained");
    }
    // On the null device span_start_dev is host memory: the device entry
    // must equal the host-mirror accessor after every mutation (SS1).
    void expect_span_start_dev_synced(const char* what) const {
        ember_test::expect_true(pool.span_start_dev() != nullptr,
                                "shared: span_start_dev non-null");
        if (pool.span_start_dev() == nullptr) return;
        for (uint32_t s = 0; s < kSlots; ++s) {
            ember_test::expect_eq(pool.span_start_dev()[s], pool.span_start_blocks(s),
                                  what);
        }
    }
};

void expect_offset(const void* ptr, const void* base, uint64_t want_bytes,
                   const char* what) {
    ember_test::expect_true(ptr != nullptr, what);
    if (ptr == nullptr || base == nullptr) return;
    const uint64_t got = uint64_t(reinterpret_cast<uintptr_t>(ptr) -
                                  reinterpret_cast<uintptr_t>(base));
    ember_test::expect_eq(got, want_bytes, what);
}

void expect_report_sizes(const TokenPool& pool, uint64_t cold_bytes,
                         uint64_t bkey_bytes, const char* what) {
    const std::string r = pool.report();
    const std::string cold = "cold host " + std::to_string(cold_bytes >> 20) + " MiB";
    const std::string bkey = "bkey VRAM " + std::to_string(bkey_bytes >> 20) + " MiB";
    ember_test::expect_true(r.find(cold) != std::string::npos, what);
    ember_test::expect_true(r.find(bkey) != std::string::npos, what);
}

// ---------------------------------------------------------------------------
// SS4 config/sizes: 4 segments, exact pool accounting, shared allocation
// sizes (cold/bkey pool-wide, hot per-slot), default flag false.
// ---------------------------------------------------------------------------
EMBER_TEST(shared_config_and_sizes) {
    TokenPool::Config def;
    ember_test::expect_true(!def.shared_host_pool,
                            "SS1: Config::shared_host_pool defaults false");

    Fixture f(true);
    TokenPool& pool = f.pool;
    const uint64_t qsa = pool.layout().qsa_layers;
    const uint64_t bb = pool.kv_block_bytes();
    const uint64_t want_cold = qsa * kMaxBlocks * bb;
    const uint64_t want_bkey = qsa * kMaxBlocks * pool.idx_dim() * 2;

    ember_test::expect_true(pool.shared_host_pool(), "shared_host_pool() true");
    ember_test::expect_true(pool.page_table().dev == nullptr,
                            "HostTiered skips unused page_table_dev_");
    ember_test::expect_true(pool.span_start_dev() != nullptr, "span_start_dev present");
    ember_test::expect_eq(pool.idx_dim(), uint64_t(16), "tiny idx_dim");
    ember_test::expect_eq(pool.cold_store_bytes(), want_cold,
                          "shared cold == qsa_layers*max_blocks*kv_block_bytes (SS1)");
    ember_test::expect_eq(pool.bkey_bytes(), want_bkey,
                          "shared bkey == qsa_layers*max_blocks*idx_dim*2 (SS1)");
    ember_test::expect_eq(pool.hot_cache_bytes(),
                          qsa * pool.hot_blocks_per_layer() * bb,
                          "shared hot cache is per-layer (NOT n_slots x)");
    ember_test::expect_eq(pool.hot_dir_bytes(), qsa * kMaxBlocks * 4ull,
                          "shared hot_dir is per-layer [layer][max_blocks]");
    ember_test::expect_eq(pool.hot_owner_bytes(), qsa * pool.hot_blocks_per_layer() * 4ull,
                          "shared hot_owner is per-layer [layer][hot_blocks]");
    ember_test::expect_true(
        pool.host_tiered_vram_bytes() >=
            want_bkey + pool.hot_cache_bytes() + pool.hot_dir_bytes() + pool.hot_owner_bytes(),
        "host_tiered_vram_bytes reflects shared-per-layer buffers");
    expect_report_sizes(pool, want_cold, want_bkey, "report shows shared sizes (S10)");
    f.expect_shared_accounting(0, "fresh shared pool: nothing used");
    f.expect_span_start_dev_synced("fresh: span_start_dev all zero");
    ember_test::expect_eq(pool.share_prefix(1, 0, 1000), uint64_t(0),
                          "SS1: share_prefix stays 0 for HostTiered");
}

// ---------------------------------------------------------------------------
// SS4 bullet 2 (first part) + SS1 append-grow: claim 1, grow 1, append
// fills, append past span auto-grows forward while a segment is free,
// refusal only at the full-pool edge; release drains and resets; re-claim.
// ---------------------------------------------------------------------------
EMBER_TEST(shared_claim_grow_append_release_reclaim) {
    Fixture f(true);
    TokenPool& pool = f.pool;

    ember_test::expect_true(pool.claim_span(0, /*need_seg=*/1, /*min_seg=*/1),
                            "claim 1 segment");
    ember_test::expect_eq(pool.span_ctx(0), uint64_t(kSegTokens), "span_ctx 65,536");
    ember_test::expect_eq(pool.lease(0).start_seg, uint64_t(0), "first-fit seg 0");
    ember_test::expect_eq(pool.lease(0).n_seg, uint64_t(1), "n_seg 1");
    ember_test::expect_true(pool.span_claimed(0), "claimed");
    ember_test::expect_eq(pool.span_start_blocks(0), uint64_t(0), "start block 0");
    f.expect_shared_accounting(1, "1 used");
    f.expect_span_start_dev_synced("after claim");

    ember_test::expect_true(pool.grow_span(0, 1), "grow forward 1");
    ember_test::expect_eq(pool.span_ctx(0), uint64_t(2 * kSegTokens), "span 131,072");
    ember_test::expect_eq(pool.lease(0).start_seg, uint64_t(0), "grow keeps start");
    ember_test::expect_eq(pool.lease(0).n_seg, uint64_t(2), "n_seg 2");
    f.expect_shared_accounting(2, "2 used");

    ember_test::expect_true(pool.append(0, 2 * kSegTokens), "append fills the span");
    ember_test::expect_eq(pool.pos(0), uint64_t(2 * kSegTokens), "pos at span edge");

    // S3: one token past the span auto-grows forward (seg 2 is free).
    ember_test::expect_true(pool.append(0, 1), "append past span: forward grow (SS1)");
    ember_test::expect_eq(pool.span_ctx(0), uint64_t(3 * kSegTokens), "span 196,608");
    ember_test::expect_eq(pool.pos(0), uint64_t(2 * kSegTokens + 1), "pos 131,073");
    f.expect_shared_accounting(3, "3 used after append-grow");

    ember_test::expect_true(pool.append(0, kSegTokens - 1), "fill to 196,608");
    ember_test::expect_true(pool.append(0, 1), "append: forward grow to whole pool");
    ember_test::expect_eq(pool.span_ctx(0), uint64_t(kMaxCtx), "span == pool");
    ember_test::expect_true(pool.append(0, kSegTokens - 1), "fill the pool");
    ember_test::expect_eq(pool.pos(0), uint64_t(kMaxCtx), "pos == max_ctx");

    ember_test::expect_true(!pool.append(0, 1), "append past full pool refused");
    ember_test::expect_eq(pool.pos(0), uint64_t(kMaxCtx), "refusal: pos unchanged (S1)");
    ember_test::expect_eq(pool.span_ctx(0), uint64_t(kMaxCtx), "refusal: span unchanged");
    f.expect_shared_accounting(4, "refusal allocated nothing");

    pool.release_span(0);
    ember_test::expect_eq(pool.span_ctx(0), uint64_t(0), "release: span 0");
    ember_test::expect_eq(pool.pos(0), uint64_t(0), "release: pos reset (SS1)");
    ember_test::expect_eq(pool.span_start_blocks(0), uint64_t(0), "release: start 0");
    ember_test::expect_eq(pool.lease(0).start_seg, uint64_t(0), "release: lease cleared");
    f.expect_shared_drained("after release");

    ember_test::expect_true(pool.claim_span(0, 1, 1), "re-claim works (no leak)");
    ember_test::expect_true(pool.append(0, 10), "append after re-claim");
    pool.release_span(0);
    f.expect_shared_drained("re-claim/release drained");
}

// ---------------------------------------------------------------------------
// SS4 "append fills and is refused past the span" in its SS1 form: the
// forward segment is owned by another stream, so append/grow refuse
// atomically; freeing the neighbour unblocks the forward grow.
// ---------------------------------------------------------------------------
EMBER_TEST(shared_append_refused_when_forward_blocked) {
    Fixture f(true);
    TokenPool& pool = f.pool;

    ember_test::expect_true(pool.claim_span(0, 1, 1), "s0 seg 0");
    ember_test::expect_true(pool.claim_span(1, 1, 1), "s1 seg 1 (first-fit)");
    ember_test::expect_true(pool.claim_span(2, 1, 1), "s2 seg 2 (blocks relocation run)");
    ember_test::expect_eq(pool.lease(1).start_seg, uint64_t(1), "s1 start_seg 1");
    ember_test::expect_eq(pool.span_start_blocks(1), uint64_t(kBlocksPerSeg),
                          "s1 span_start_blocks == 16,384");
    f.expect_shared_accounting(3, "3 used");
    f.expect_span_start_dev_synced("three streams claimed");

    ember_test::expect_true(pool.append(0, kSegTokens), "s0 fills its span");
    ember_test::expect_true(!pool.append(0, 1), "append past span refused: no 2-seg run");
    ember_test::expect_eq(pool.pos(0), uint64_t(kSegTokens), "refused append: pos unchanged");
    ember_test::expect_eq(pool.span_ctx(0), uint64_t(kSegTokens), "refused append: span unchanged");
    ember_test::expect_true(!pool.grow_span(0, 1), "grow refuses (seg 1 owned, no 2-seg run)");
    ember_test::expect_eq(pool.lease(0).n_seg, uint64_t(1), "failed grow: lease unchanged (S1)");
    f.expect_shared_accounting(3, "failed grow allocated nothing");

    pool.release_span(1); // frees seg 1, the forward segment
    ember_test::expect_true(pool.append(0, 1), "append grows forward once free");
    ember_test::expect_eq(pool.span_ctx(0), uint64_t(2 * kSegTokens), "span 131,072");
    ember_test::expect_eq(pool.pos(0), uint64_t(kSegTokens + 1), "pos advanced");
    ember_test::expect_eq(pool.lease(0).start_seg, uint64_t(0), "start unchanged on forward grow");

    pool.release_span(2);
    pool.release_span(0);
    f.expect_shared_drained("forward-blocked scenario drained");
}

// ---------------------------------------------------------------------------
// SS4 fragmentation: no contiguous run => atomic failure even with enough
// free segments in total; first-fit reuses the lowest hole; forward-only
// grow; whole-pool claim succeeds only when free; release/wake re-claims.
// ---------------------------------------------------------------------------
EMBER_TEST(shared_fragmentation_first_fit_atomic) {
    Fixture f(true);
    TokenPool& pool = f.pool;

    ember_test::expect_true(pool.claim_span(0, 1, 1), "s0 seg 0");
    ember_test::expect_true(pool.claim_span(1, 1, 1), "s1 seg 1");
    ember_test::expect_true(pool.claim_span(2, 1, 1), "s2 seg 2");
    pool.release_span(1); // hole at seg 1; free runs [1] and [3], 2 segs total
    f.expect_shared_accounting(2, "hole punched");

    ember_test::expect_true(!pool.claim_span(3, 2, 2),
                            "2 contiguous segs unavailable despite 2 free (fragmentation)");
    ember_test::expect_eq(pool.span_ctx(3), uint64_t(0), "failed claim: no lease (S1)");
    ember_test::expect_true(!pool.span_claimed(3), "failed claim: unclaimed");
    ember_test::expect_eq(pool.span_start_blocks(3), uint64_t(0), "failed claim: start 0");
    f.expect_shared_accounting(2, "failed claim allocated nothing");

    ember_test::expect_true(pool.claim_span(3, 1, 1), "1 seg fits the hole");
    ember_test::expect_eq(pool.lease(3).start_seg, uint64_t(1),
                          "first-fit picks the lowest hole (seg 1)");
    ember_test::expect_eq(pool.span_start_blocks(3), uint64_t(kBlocksPerSeg),
                          "span_start_blocks == 16,384");
    f.expect_shared_accounting(3, "3 used");

    ember_test::expect_true(!pool.grow_span(3, 1), "grow: seg 2 owned by s2");
    ember_test::expect_eq(pool.span_ctx(3), uint64_t(kSegTokens), "failed grow: span unchanged");
    ember_test::expect_true(pool.grow_span(3, 0), "grow 0 is a no-op success (SS1)");
    ember_test::expect_eq(pool.span_ctx(3), uint64_t(kSegTokens), "grow 0 changed nothing");

    pool.release_span(2); // segs 2,3 now a contiguous free run after s3
    ember_test::expect_true(pool.grow_span(3, 1), "grow forward into freed seg 2");
    ember_test::expect_eq(pool.lease(3).start_seg, uint64_t(1), "grow keeps start_seg");
    ember_test::expect_eq(pool.span_start_blocks(3), uint64_t(kBlocksPerSeg),
                          "grow keeps span_start_blocks");
    ember_test::expect_eq(pool.span_ctx(3), uint64_t(2 * kSegTokens), "s3 span 131,072");

    ember_test::expect_true(pool.claim_span(2, 1, 1), "s2 re-claims the tail");
    ember_test::expect_eq(pool.lease(2).start_seg, uint64_t(3), "s2 start_seg 3");
    ember_test::expect_eq(pool.span_start_blocks(2), uint64_t(3 * kBlocksPerSeg),
                          "s2 span_start_blocks == 49,152");
    f.expect_shared_accounting(4, "pool full");
    f.expect_span_start_dev_synced("fragmented layout");

    pool.release_span(0);
    pool.release_span(3);
    pool.release_span(2);
    f.expect_shared_drained("fragmentation drained");

    // Whole pool (4 segments) succeeds only when free; then re-claims.
    ember_test::expect_true(pool.claim_span(1, 4, 4), "whole-pool claim on empty pool");
    ember_test::expect_eq(pool.span_ctx(1), uint64_t(kMaxCtx), "span == pool");
    f.expect_shared_accounting(4, "whole pool used");
    ember_test::expect_true(!pool.claim_span(0, 1, 1), "no claim on a full pool");
    ember_test::expect_true(!pool.grow_span(0, 1),
                            "grow with no lease == claim (SS1): fails when full");
    ember_test::expect_eq(pool.span_ctx(0), uint64_t(0), "failed grow-no-lease: no lease");
    pool.release_span(1);
    f.expect_shared_drained("whole-pool released");
    ember_test::expect_true(pool.claim_span(2, 4, 0), "whole pool re-claimed (no leak)");
    pool.release_span(2);
    f.expect_shared_drained("second whole-pool released");
}

// ---------------------------------------------------------------------------
// SS1 arithmetic: want = max(need, min) both directions; over-pool wants
// (5 > n_segments) fail atomically; grow past the forward edge fails.
// ---------------------------------------------------------------------------
EMBER_TEST(shared_max_need_min_arithmetic) {
    Fixture f(true);
    TokenPool& pool = f.pool;

    ember_test::expect_true(pool.claim_span(0, /*need=*/0, /*min=*/2), "min wins");
    ember_test::expect_eq(pool.span_ctx(0), uint64_t(2 * kSegTokens), "span = min*65,536");
    ember_test::expect_true(pool.claim_span(1, /*need=*/2, /*min=*/1), "need wins");
    ember_test::expect_eq(pool.span_ctx(1), uint64_t(2 * kSegTokens), "span = need*65,536");
    ember_test::expect_eq(pool.lease(1).start_seg, uint64_t(2), "s1 contiguous at seg 2");
    ember_test::expect_eq(pool.span_start_blocks(1), uint64_t(2 * kBlocksPerSeg),
                          "s1 span_start_blocks == 32,768");
    f.expect_shared_accounting(4, "2+2 fills the pool");
    ember_test::expect_true(!pool.claim_span(2, 1, 1), "full: claim fails");

    pool.release_span(0);
    pool.release_span(1);
    f.expect_shared_drained("max/min drained");

    ember_test::expect_true(!pool.claim_span(0, 5, 1), "want 5 > 4 segments fails");
    ember_test::expect_true(!pool.claim_span(0, 1, 5), "min 5 > 4 segments fails");
    ember_test::expect_eq(pool.span_ctx(0), uint64_t(0), "over-pool claims left no lease");
    f.expect_shared_accounting(0, "over-pool claims allocated nothing");

    ember_test::expect_true(pool.claim_span(0, 3, 3), "claim 3");
    ember_test::expect_true(!pool.grow_span(0, 2), "grow 2 with only 1 forward seg fails");
    ember_test::expect_eq(pool.span_ctx(0), uint64_t(3 * kSegTokens),
                          "failed grow: span unchanged (S1)");
    ember_test::expect_true(pool.grow_span(0, 1), "grow exactly to the pool edge");
    ember_test::expect_eq(pool.span_ctx(0), uint64_t(kMaxCtx), "span == pool");
    pool.release_span(0);
    f.expect_shared_drained("arithmetic drained");
}

// ---------------------------------------------------------------------------
// SS1 append auto-claim: no lease => claim ceil((pos+n)/65,536) segments
// first-fit before mutating; failure leaves pos/lease untouched (S1/S4).
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// append_cost_tokens: a claimed host span is pre-paid. Decode budget must see
// 0 cost inside it, or a full 262K claim parks every slot at its first token
// even though the span covers the whole context (Phase 2 host probe stall).
// ---------------------------------------------------------------------------
EMBER_TEST(shared_append_cost_inside_span) {
    Fixture f(true);
    TokenPool& pool = f.pool;

    ember_test::expect_eq(pool.append_cost_tokens(0, 100), uint64_t(100),
                          "no lease: append cost == n (auto-claim path)");
    ember_test::expect_true(pool.claim_span(0, 4, 4), "s0 whole pool");
    ember_test::expect_true(pool.append(0, 255997), "s0 prompt inside span");
    ember_test::expect_eq(pool.append_cost_tokens(0, 64), uint64_t(0),
                          "inside claimed span: 0 cost");
    ember_test::expect_eq(pool.append_cost_tokens(0, 262144 - 255997), uint64_t(0),
                          "up to the span edge: 0 cost");
    ember_test::expect_eq(pool.append_cost_tokens(0, 262144 - 255997 + 1), uint64_t(1),
                          "past the span edge: only the excess costs");
    pool.release_span(0);
    f.expect_shared_drained("append cost case drained");
}

EMBER_TEST(shared_append_autoclaim_no_lease) {
    Fixture f(true);
    TokenPool& pool = f.pool;

    ember_test::expect_true(pool.append(2, kSegTokens + 1), "append 65,537 no lease");
    ember_test::expect_eq(pool.span_ctx(2), uint64_t(2 * kSegTokens),
                          "auto-claim exactly ceil(n/65,536) == 2 segs");
    ember_test::expect_eq(pool.lease(2).n_seg, uint64_t(2), "n_seg 2");
    ember_test::expect_eq(pool.lease(2).start_seg, uint64_t(0), "first-fit seg 0");
    ember_test::expect_true(pool.span_claimed(2), "auto-claim marks claimed (S4)");
    ember_test::expect_eq(pool.pos(2), uint64_t(kSegTokens + 1), "pos advanced once");
    f.expect_shared_accounting(2, "2 used by auto-claim");
    ember_test::expect_true(pool.append(2, 1), "append inside span");
    ember_test::expect_eq(pool.span_ctx(2), uint64_t(2 * kSegTokens), "span unchanged");
    pool.release_span(2);
    f.expect_shared_drained("auto-claim 2-seg released");

    ember_test::expect_true(pool.append(3, 1), "append 1 token no lease");
    ember_test::expect_eq(pool.span_ctx(3), uint64_t(kSegTokens), "ceil(1/65,536) == 1 seg");
    // pos+n = 131,073 needs 3 segments total; forward segs 1,2 are free.
    ember_test::expect_true(pool.append(3, 2 * kSegTokens), "append grows forward 2 segs");
    ember_test::expect_eq(pool.span_ctx(3), uint64_t(3 * kSegTokens), "span 196,608");
    ember_test::expect_eq(pool.pos(3), uint64_t(2 * kSegTokens + 1), "pos 131,073");
    f.expect_shared_accounting(3, "3 used");

    // s0 needs ceil(196,609/65,536) == 4 contiguous segs; only seg 3 free.
    ember_test::expect_true(!pool.append(0, 3 * kSegTokens + 1),
                            "auto-claim failure: no 4-seg run");
    ember_test::expect_eq(pool.pos(0), uint64_t(0), "failed auto-claim: pos untouched");
    ember_test::expect_eq(pool.span_ctx(0), uint64_t(0), "failed auto-claim: no lease");
    ember_test::expect_true(!pool.span_claimed(0), "failed auto-claim: unclaimed");
    ember_test::expect_true(!pool.append(0, kMaxCtx + 1), "append past max_ctx refused");
    f.expect_shared_accounting(3, "failed auto-claims allocated nothing");

    ember_test::expect_true(pool.append(0, kSegTokens), "auto-claim the tail seg");
    ember_test::expect_eq(pool.lease(0).start_seg, uint64_t(3), "first-fit seg 3");
    ember_test::expect_eq(pool.span_start_blocks(0), uint64_t(3 * kBlocksPerSeg),
                          "span_start_blocks == 49,152");
    pool.release_span(3);
    pool.release_span(0);
    f.expect_shared_drained("auto-claim phase 1 drained");

    // Fragmented auto-claim: free runs of 2 and 1 cannot cover 3 segs.
    ember_test::expect_true(pool.claim_span(0, 2, 2), "s0 segs 0-1");
    ember_test::expect_true(pool.claim_span(1, 1, 1), "s1 seg 2");
    pool.release_span(0);
    ember_test::expect_true(!pool.append(2, 3 * kSegTokens),
                            "append 3 segs: fragmented pool refuses atomically");
    ember_test::expect_eq(pool.pos(2), uint64_t(0), "fragmented auto-claim: pos untouched");
    ember_test::expect_eq(pool.span_ctx(2), uint64_t(0), "fragmented auto-claim: no lease");
    ember_test::expect_true(pool.append(2, 2 * kSegTokens), "append 2 segs fits run [0-1]");
    ember_test::expect_eq(pool.lease(2).start_seg, uint64_t(0), "first-fit lowest run");
    pool.release_span(2);
    pool.release_span(1);
    f.expect_shared_drained("auto-claim phase 2 drained");
}

// ---------------------------------------------------------------------------
// SS1 edge semantics: grow with no lease == claim(add, 0); zero claim/grow
// are true no-ops (S2); release of an unleased stream is a no-op.
// ---------------------------------------------------------------------------
EMBER_TEST(shared_grow_no_lease_and_zero_noops) {
    Fixture f(true);
    TokenPool& pool = f.pool;

    ember_test::expect_true(pool.grow_span(1, 0), "grow 0 no lease: success");
    ember_test::expect_eq(pool.span_ctx(1), uint64_t(0), "grow 0 created no lease (S2)");
    ember_test::expect_true(!pool.span_claimed(1), "grow 0 unclaimed (S2)");
    ember_test::expect_true(pool.claim_span(1, 0, 0), "claim want==0: success (SS1)");
    ember_test::expect_eq(pool.span_ctx(1), uint64_t(0), "claim 0 created no lease (S2)");
    ember_test::expect_true(!pool.span_claimed(1), "claim 0 unclaimed (S2)");
    f.expect_shared_accounting(0, "zero ops allocated nothing");

    ember_test::expect_true(pool.grow_span(1, 2), "grow no-lease behaves as claim (SS1)");
    ember_test::expect_eq(pool.span_ctx(1), uint64_t(2 * kSegTokens), "span 131,072");
    ember_test::expect_eq(pool.lease(1).start_seg, uint64_t(0), "first-fit seg 0");
    ember_test::expect_true(pool.span_claimed(1), "grow-no-lease marks claimed");
    ember_test::expect_true(pool.grow_span(1, 0), "grow 0 on a lease: no-op success");
    ember_test::expect_eq(pool.span_ctx(1), uint64_t(2 * kSegTokens), "grow 0 unchanged");

    pool.release_span(1);
    f.expect_shared_drained("grow-no-lease released");
    pool.release_span(1); // no lease held
    pool.release_span(3); // never claimed
    f.expect_shared_drained("release no-lease is a no-op (SS1)");
}

// ---------------------------------------------------------------------------
// SS1/SS4 addressing (shared): cold = base + (layer*max_blocks +
// span_start_blocks + local)*kv_block_bytes; bkey = base +
// (layer*max_blocks + global)*idx_dim elements. Bad slot/layer/block
// (S6) => nullptr. Null device: pointers are host memory, so a
// write-through-alias check is real.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Non-multiple max_ctx: the host span is derived from max_ctx/slots, not a
// fixed 65,536. 300,001 tokens / 4 slots => 18,751 blocks (75,004 tokens)
// per span, 4 segments, final segment partial.
// ---------------------------------------------------------------------------
EMBER_TEST(shared_non_multiple_context_geometry) {
    auto dev = ember::rt::Device::open_null();
    ModelSpec spec = spec_tiny();
    ArenaConfig acfg;
    acfg.granule_bytes = 128ull << 10;
    acfg.n_granules = 16;
    VramArena arena(*dev, acfg, "phase02_nonmultiple_arena");
    TokenPool::Config pc;
    pc.kv = KvType::BF16;
    pc.n_slots = kSlots;
    pc.max_ctx_tokens = 300001;
    pc.storage_mode = ember::KvStorageMode::HostTiered;
    pc.shared_host_pool = true;
    pc.hot_blocks_per_layer = kHotBlocks;
    pc.sink_blocks = 16;
    pc.recent_blocks = 32;
    TokenPool pool(*dev, arena, spec, pc);

    ember_test::expect_eq(pool.max_blocks(), uint64_t(75001), "300001 => 75,001 blocks");
    ember_test::expect_eq(pool.unit_tokens(), uint64_t(75004),
                          "span = ceil(75,001/4) blocks = 75,004 tokens");
    ember_test::expect_eq(pool.pool_tokens(), uint64_t(300001), "pool is max_ctx");
    ember_test::expect_eq(pool.free_tokens(), uint64_t(300001), "idle free = max_ctx");

    ember_test::expect_true(pool.claim_span(0, 4, 4), "whole non-multiple pool");
    ember_test::expect_eq(pool.span_ctx(0), uint64_t(300001),
                          "four segments cover the configured context exactly");
    ember_test::expect_eq(pool.used_units(), uint64_t(4), "4 segments used");
    ember_test::expect_eq(pool.free_tokens(), uint64_t(0), "no free tokens");
    ember_test::expect_true(pool.cold_block_host(0, 0, 75000) != nullptr,
                            "last in-pool block addressable");
    ember_test::expect_true(pool.cold_block_host(0, 0, 75001) == nullptr,
                            "block past the lease -> nullptr");
    pool.release_span(0);
    ember_test::expect_eq(pool.free_tokens(), uint64_t(300001), "release restores max_ctx");

    ember_test::expect_true(pool.claim_span_at(1, 3, 1), "exact last segment");
    ember_test::expect_eq(pool.span_ctx(1), uint64_t(74989),
                          "partial final segment span");
    ember_test::expect_eq(pool.span_start_blocks(1), uint64_t(56253),
                          "start = 3 * 18,751 blocks");
    ember_test::expect_eq(pool.free_tokens(), uint64_t(225012),
                          "three full segments remain free");
    ember_test::expect_true(pool.cold_block_host(1, 0, 18747) != nullptr,
                            "last block of the partial segment");
    ember_test::expect_true(pool.cold_block_host(1, 0, 18748) == nullptr,
                            "past the partial segment -> nullptr");
    pool.release_span(1);
    ember_test::expect_eq(pool.free_tokens(), uint64_t(300001), "drained again");
}

EMBER_TEST(shared_cold_bkey_addressing) {
    Fixture f(true);
    TokenPool& pool = f.pool;
    const uint64_t B = kMaxBlocks;
    const uint64_t BB = pool.kv_block_bytes();
    const uint64_t IDX = pool.idx_dim();
    uint8_t* cold = pool.cold_kv_host();
    uint16_t* bkey = reinterpret_cast<uint16_t*>(pool.bkey_dev()); // bf16 records (default)
    ember_test::expect_true(cold != nullptr, "cold host base present");
    ember_test::expect_true(pool.cold_kv_dev() != nullptr, "cold dev base present");
    ember_test::expect_true(bkey != nullptr, "bkey base present");

    // No lease yet: the shared block view is span-bounded, so every
    // stream-local block is nullptr until the stream owns a segment.
    for (uint64_t l = 0; l < 2; ++l) {
        ember_test::expect_true(pool.cold_block_host(0, uint32_t(l), 0) == nullptr,
                                "cold(l,0) no lease -> nullptr");
        ember_test::expect_true(pool.cold_block_host(0, uint32_t(l), 7) == nullptr,
                                "cold(l,7) no lease -> nullptr");
        ember_test::expect_true(pool.bkey_block_dev(0, uint32_t(l), 5) == nullptr,
                                "bkey(l,5) no lease -> nullptr");
    }

    ember_test::expect_true(pool.claim_span(0, 1, 1), "s0 seg 0");
    ember_test::expect_true(pool.claim_span(1, 1, 1), "s1 seg 1");
    ember_test::expect_eq(pool.span_start_blocks(1), uint64_t(kBlocksPerSeg), "s1 start blk");
    f.expect_span_start_dev_synced("addressing layout");

    expect_offset(pool.cold_block_host(1, 0, 0), cold, uint64_t(kBlocksPerSeg) * BB,
                  "cold s1 l0 blk0 == seg1 base");
    expect_offset(pool.cold_block_host(1, 1, 5), cold,
                  (B + kBlocksPerSeg + 5) * BB, "cold s1 l1 blk5 (SS4 formula)");
    expect_offset(pool.cold_block_host(0, 1, 5), cold, (B + 5) * BB, "cold s0 l1 blk5");
    expect_offset(pool.bkey_block_dev(1, 1, 5), bkey,
                  (B + kBlocksPerSeg + 5) * IDX * 2, "bkey s1 l1 blk5 (SS4 formula)");
    expect_offset(pool.bkey_block_dev(0, 0, 0), bkey, uint64_t(0), "bkey s0 origin");
    // Span bound: s1 owns one segment, so its first forward-segment block is
    // nullptr even though it is inside the pool allocation.
    ember_test::expect_true(pool.cold_block_host(1, 0, kBlocksPerSeg) == nullptr,
                            "s1 block past span -> nullptr before grow");
    ember_test::expect_true(pool.bkey_block_dev(1, 0, kBlocksPerSeg) == nullptr,
                            "s1 bkey past span -> nullptr before grow");

    // Adjacent segments differ by exactly one segment of blocks; no alias.
    ember_test::expect_true(pool.cold_block_host(1, 0, 0) != pool.cold_block_host(0, 0, 0),
                            "distinct segments do not alias");

    // Forward grow extends the global range without moving the start.
    ember_test::expect_true(pool.grow_span(1, 1), "s1 grows into seg 2");
    expect_offset(pool.cold_block_host(1, 0, kBlocksPerSeg), cold,
                  uint64_t(2 * kBlocksPerSeg) * BB, "cold s1 first forward-seg block");

    // Write-through sanity on the null device (host mem == device mem):
    // a byte written via stream 1's block is visible at the pool offset
    // and does not touch stream 0's block.
    uint8_t* mine = pool.cold_block_host(1, 0, 0);
    *mine = uint8_t(0xAB);
    ember_test::expect_true(cold[uint64_t(kBlocksPerSeg) * BB] == uint8_t(0xAB),
                            "write visible at pool offset");
    ember_test::expect_true(pool.cold_block_host(0, 0, 0)[0] == uint8_t(0),
                            "neighbour segment untouched (ctor-zeroed)");
    *reinterpret_cast<uint16_t*>(pool.bkey_block_dev(1, 0, 0)) = uint16_t(0x1234);
    ember_test::expect_true(bkey[uint64_t(kBlocksPerSeg) * IDX] == uint16_t(0x1234),
                            "bkey write visible at pool offset");

    // Bad coordinates (S6).
    ember_test::expect_true(pool.cold_block_host(kSlots, 0, 0) == nullptr, "bad slot cold");
    ember_test::expect_true(pool.cold_block_host(0, 2, 0) == nullptr, "bad layer cold");
    ember_test::expect_true(pool.cold_block_host(0, 0, B) == nullptr, "block == max_blocks");
    ember_test::expect_true(pool.cold_block_host(0, 0, B + 1000) == nullptr, "block past pool");
    ember_test::expect_true(pool.bkey_block_dev(kSlots, 0, 0) == nullptr, "bad slot bkey");
    ember_test::expect_true(pool.bkey_block_dev(0, 2, 0) == nullptr, "bad layer bkey");
    ember_test::expect_true(pool.bkey_block_dev(0, 0, B) == nullptr, "bkey block == max_blocks");

    pool.release_span(1);
    ember_test::expect_eq(pool.span_start_blocks(1), uint64_t(0), "release: start reset");
    ember_test::expect_eq(pool.span_start_dev()[1], uint32_t(0), "release: dev start 0");
    ember_test::expect_true(pool.cold_block_host(1, 0, 3) == nullptr,
                            "post-release block view is span-bounded -> nullptr");
    pool.release_span(0);
    f.expect_shared_drained("addressing drained");
}

// ---------------------------------------------------------------------------
// SS1 free_slot/rollback (shared): free_slot releases the run, is
// idempotent, and release_span followed by free_slot must not
// double-free; rollback truncates pos only (hot invalidation pinned at
// a block-aligned cut, S9).
// ---------------------------------------------------------------------------
EMBER_TEST(shared_free_slot_idempotent_and_rollback) {
    Fixture f(true);
    TokenPool& pool = f.pool;
    const uint64_t B = kMaxBlocks;

    ember_test::expect_true(pool.claim_span(0, 2, 2), "s0 2 segs");
    ember_test::expect_true(pool.append(0, 100000), "s0 append");
    pool.rollback(0, 40000);
    ember_test::expect_eq(pool.pos(0), uint64_t(40000), "rollback truncates pos");
    ember_test::expect_eq(pool.span_ctx(0), uint64_t(2 * kSegTokens),
                          "rollback frees no segment (SS1)");
    f.expect_shared_accounting(2, "rollback kept the span");
    pool.rollback(0, 40000);
    ember_test::expect_eq(pool.pos(0), uint64_t(40000), "rollback to same pos ok");
    ember_test::expect_throw<std::runtime_error>([&] { pool.rollback(0, 40001); }, "",
                                                 "rollback past pos throws (S9, pre-existing)");
    ember_test::expect_eq(pool.pos(0), uint64_t(40000), "failed rollback: pos unchanged");

    pool.free_slot(0);
    ember_test::expect_eq(pool.pos(0), uint64_t(0), "free_slot: pos 0");
    ember_test::expect_eq(pool.span_ctx(0), uint64_t(0), "free_slot: lease gone");
    f.expect_shared_accounting(0, "free_slot released the run");
    pool.free_slot(0);
    f.expect_shared_accounting(0, "free_slot idempotent (SS1)");

    // release_span then free_slot: no double-free (owner table intact).
    ember_test::expect_true(pool.claim_span(1, 2, 0), "s1 2 segs");
    ember_test::expect_true(pool.append(1, 1000), "s1 append");
    pool.release_span(1);
    pool.free_slot(1);
    pool.release_span(1);
    f.expect_shared_accounting(0, "release+free_slot released exactly once");
    pool.free_slot(3); // never claimed
    f.expect_shared_accounting(0, "free_slot unclaimed stream no-op");

    ember_test::expect_true(pool.claim_span(2, 4, 4),
                            "whole pool claimable after free_slot sequence (no leak)");
    pool.release_span(2);
    f.expect_shared_drained("free_slot sequence drained");

    // Hot invalidation on rollback and free_slot in shared-per-layer mode:
    // hot_dir is [layer][max_blocks] indexed by global block id, hot_owner is
    // [layer][hot_blocks]. Invalidating slot 1 must only touch slot 1's global
    // block range and leave slot 0's live hot_dir/hot_owner entries intact.
    ember_test::expect_true(pool.claim_span(0, 1, 1), "s0 seg 0 for hot isolation check");
    ember_test::expect_true(pool.claim_span(1, 1, 1), "s1 seg 1 for hot check");
    ember_test::expect_true(pool.append(0, 200), "s0 append 200 tok == 50 blocks");
    ember_test::expect_true(pool.append(1, 200), "s1 append 200 tok == 50 blocks");
    int32_t* dir = pool.hot_dir_dev();
    int32_t* own = pool.hot_owner_dev();
    ember_test::expect_true(dir != nullptr && own != nullptr, "hot_dir/hot_owner present");
    const uint64_t s0_base = pool.span_start_blocks(0);
    const uint64_t s1_base = pool.span_start_blocks(1);
    ember_test::expect_eq(s0_base, uint64_t(0), "s0 global start 0");
    ember_test::expect_eq(s1_base, uint64_t(kBlocksPerSeg), "s1 global start seg 1");
    // Seed live hot entries for s0 (hot slots 5, 6) and s1 (hot slots 11, 12, 13, 14).
    dir[0 * B + s0_base + 12] = 5;
    own[0 * kHotBlocks + 5] = int32_t(s0_base + 12);
    dir[1 * B + s0_base + 12] = 6;
    own[1 * kHotBlocks + 6] = int32_t(s0_base + 12);
    dir[0 * B + s1_base + 9] = 11;
    own[0 * kHotBlocks + 11] = int32_t(s1_base + 9);
    dir[0 * B + s1_base + 10] = 12;
    own[0 * kHotBlocks + 12] = int32_t(s1_base + 10);
    dir[1 * B + s1_base + 9] = 13;
    own[1 * kHotBlocks + 13] = int32_t(s1_base + 9);
    dir[1 * B + s1_base + 10] = 14;
    own[1 * kHotBlocks + 14] = int32_t(s1_base + 10);

    pool.rollback(1, 40);
    ember_test::expect_eq(pool.pos(1), uint64_t(40), "hot-check rollback pos");
    ember_test::expect_eq(pool.span_ctx(1), uint64_t(kSegTokens), "rollback kept span");
    ember_test::expect_eq_i(dir[0 * B + s1_base + 10], int64_t(-1), "s1 hot block 10 invalidated");
    ember_test::expect_eq_i(dir[1 * B + s1_base + 10], int64_t(-1),
                            "s1 hot block 10 invalidated (l1)");
    ember_test::expect_eq_i(dir[0 * B + s1_base + 9], int64_t(11), "s1 hot block 9 survives");
    ember_test::expect_eq_i(dir[1 * B + s1_base + 9], int64_t(13), "s1 hot block 9 survives (l1)");
    // Active peer slot 0's hot_dir and hot_owner bijection must be untouched.
    ember_test::expect_eq_i(dir[0 * B + s0_base + 12], int64_t(5), "s0 l0 hot_dir preserved");
    ember_test::expect_eq_i(own[0 * kHotBlocks + 5], int64_t(s0_base + 12),
                            "s0 l0 hot_owner preserved");
    ember_test::expect_eq_i(dir[1 * B + s0_base + 12], int64_t(6), "s0 l1 hot_dir preserved");
    ember_test::expect_eq_i(own[1 * kHotBlocks + 6], int64_t(s0_base + 12),
                            "s0 l1 hot_owner preserved");

    // free_slot(1) invalidates s1's remaining range [s1_base, s1_base+kBlocksPerSeg)
    // while preserving s0's live hot entries; repeated free_slot(1) is a no-op.
    pool.free_slot(1);
    ember_test::expect_eq_i(dir[0 * B + s1_base + 9], int64_t(-1),
                            "free_slot invalidated s1 block 9 (l0)");
    ember_test::expect_eq_i(dir[1 * B + s1_base + 9], int64_t(-1),
                            "free_slot invalidated s1 block 9 (l1)");
    ember_test::expect_eq_i(dir[0 * B + s0_base + 12], int64_t(5),
                            "free_slot(s1) preserved s0 l0 hot_dir");
    ember_test::expect_eq_i(own[0 * kHotBlocks + 5], int64_t(s0_base + 12),
                            "free_slot(s1) preserved s0 l0 hot_owner");
    ember_test::expect_eq_i(dir[1 * B + s0_base + 12], int64_t(6),
                            "free_slot(s1) preserved s0 l1 hot_dir");
    ember_test::expect_eq_i(own[1 * kHotBlocks + 6], int64_t(s0_base + 12),
                            "free_slot(s1) preserved s0 l1 hot_owner");
    pool.free_slot(1); // idempotent: must NOT wipe s0 (at global base 0)!
    ember_test::expect_eq_i(dir[0 * B + s0_base + 12], int64_t(5),
                            "idempotent free_slot(s1) did not wipe s0");
    pool.release_span(0);
    ember_test::expect_eq_i(dir[0 * B + s0_base + 12], int64_t(-1),
                            "release_span(s0) invalidated s0 l0");
    ember_test::expect_eq_i(dir[1 * B + s0_base + 12], int64_t(-1),
                            "release_span(s0) invalidated s0 l1");
    f.expect_shared_drained("rollback/hot drained");
}

// ---------------------------------------------------------------------------
// SS1 legacy path (shared_host_pool=false): allocation sizes, [slot]
// [layer] addressing, claim/append/release logical behaviour and
// free_tokens headroom accounting are exactly as at 13014ad (S8).
// ---------------------------------------------------------------------------
EMBER_TEST(legacy_layout_addressing_and_accounting_unchanged) {
    Fixture f(false);
    TokenPool& pool = f.pool;
    const uint64_t B = kMaxBlocks;
    const uint64_t BB = pool.kv_block_bytes();
    const uint64_t IDX = pool.idx_dim();
    const uint64_t qsa = pool.layout().qsa_layers;
    const uint64_t want_cold = uint64_t(kSlots) * qsa * B * BB;
    const uint64_t want_bkey = uint64_t(kSlots) * qsa * B * IDX * 2;

    ember_test::expect_true(!pool.shared_host_pool(), "legacy flag false");
    ember_test::expect_true(pool.span_start_dev() == nullptr,
                            "SS1: span_start_dev null for legacy");
    ember_test::expect_eq(pool.cold_store_bytes(), want_cold,
                          "legacy cold == slots*qsa*max_blocks*block_bytes (S8)");
    ember_test::expect_eq(pool.bkey_bytes(), want_bkey,
                          "legacy bkey == slots*qsa*max_blocks*idx_dim*2 (S8)");
    ember_test::expect_eq(pool.hot_cache_bytes(),
                          uint64_t(kSlots) * qsa * pool.hot_blocks_per_layer() * BB,
                          "legacy hot cache stays per-slot/per-layer");
    ember_test::expect_eq(pool.hot_dir_bytes(), uint64_t(kSlots) * qsa * B * 4ull,
                          "legacy hot_dir stays per-slot/per-layer");
    ember_test::expect_eq(pool.hot_owner_bytes(),
                          uint64_t(kSlots) * qsa * pool.hot_blocks_per_layer() * 4ull,
                          "legacy hot_owner stays per-slot/per-layer");
    expect_report_sizes(pool, want_cold, want_bkey, "report shows legacy sizes (S10)");
    ember_test::expect_eq(pool.capacity_tokens(), uint64_t(kSlots) * kMaxCtx,
                          "legacy capacity == slots*max_ctx (S8)");
    ember_test::expect_eq(pool.free_tokens(), uint64_t(kSlots) * kMaxCtx,
                          "legacy free == summed per-slot headroom at pos 0 (S8)");

    uint8_t* cold = pool.cold_kv_host();
    uint16_t* bkey = reinterpret_cast<uint16_t*>(pool.bkey_dev()); // bf16 records (default)
    ember_test::expect_true(cold != nullptr && bkey != nullptr, "legacy bases present");
    // [slot][layer] addressing: ((slot*qsa+layer)*B + local).
    expect_offset(pool.cold_block_host(0, 0, 0), cold, uint64_t(0), "legacy origin");
    expect_offset(pool.cold_block_host(3, 1, 7), cold, ((3 * qsa + 1) * B + 7) * BB,
                  "legacy cold slot3 l1 blk7");
    expect_offset(pool.cold_block_host(1, 0, 0), cold, qsa * B * BB,
                  "legacy slot stride == qsa*max_blocks blocks");
    expect_offset(pool.bkey_block_dev(3, 1, 7), bkey, ((3 * qsa + 1) * B + 7) * IDX * 2,
                  "legacy bkey slot3 l1 blk7");
    ember_test::expect_true(pool.cold_block_host(kSlots, 0, 0) == nullptr, "legacy bad slot");
    ember_test::expect_true(pool.cold_block_host(0, 2, 0) == nullptr, "legacy bad layer");
    ember_test::expect_true(pool.cold_block_host(0, 0, B) == nullptr, "legacy bad block");
    ember_test::expect_true(pool.bkey_block_dev(0, 0, B) == nullptr, "legacy bad bkey block");

    // Legacy claim: per-slot logical segments, start_seg = stream*4.
    ember_test::expect_true(pool.claim_span(1, 2, 0), "legacy claim 2 segs on s1");
    ember_test::expect_eq(pool.span_ctx(1), uint64_t(2 * kSegTokens), "legacy span");
    ember_test::expect_eq(pool.lease(1).start_seg, uint64_t(1 * kNSeg),
                          "legacy start_seg == stream*segs_per_slot (S8)");
    ember_test::expect_eq(pool.lease(1).n_seg, uint64_t(2), "legacy n_seg");
    ember_test::expect_eq(pool.span_start_blocks(1), uint64_t(0),
                          "SS1: span_start_blocks 0 off the shared path");
    ember_test::expect_eq(pool.used_units(), uint64_t(2), "legacy claimed counts n_seg");
    ember_test::expect_eq(pool.free_tokens(), uint64_t(kSlots) * kMaxCtx,
                          "legacy free ignores claims (headroom sum, S8)");

    ember_test::expect_true(pool.append(1, 2 * kSegTokens), "legacy append fills span");
    ember_test::expect_true(!pool.append(1, 1),
                            "legacy claimed append refused past span (no auto-grow, S8)");
    ember_test::expect_eq(pool.pos(1), uint64_t(2 * kSegTokens), "legacy refused append pos");
    ember_test::expect_true(pool.append(2, kSegTokens + 1), "legacy unclaimed append");
    ember_test::expect_eq(pool.span_ctx(2), uint64_t(0), "legacy unclaimed: no lease");
    // used: s1 claimed 2 + s2 unclaimed ceil(65,537/65,536)=2.
    ember_test::expect_eq(pool.used_units(), uint64_t(4), "legacy used mixes claimed+pos");
    ember_test::expect_eq(pool.free_tokens(),
                          uint64_t(kSlots) * kMaxCtx - (2 * kSegTokens + kSegTokens + 1),
                          "legacy free == headroom sum (S8)");
    ember_test::expect_eq(pool.share_prefix(3, 2, kSegTokens + 1), uint64_t(0),
                          "legacy host share_prefix 0");
    ember_test::expect_eq(pool.pos(3), uint64_t(0), "failed share left dst empty");

    ember_test::expect_true(pool.grow_span(3, 1), "legacy grow-no-lease == claim (13014ad)");
    ember_test::expect_eq(pool.span_ctx(3), uint64_t(kSegTokens), "legacy grown span");
    ember_test::expect_eq(pool.lease(3).start_seg, uint64_t(3 * kNSeg),
                          "legacy grow start_seg == stream*4 (S8)");
    ember_test::expect_eq(pool.used_units(), uint64_t(5), "legacy used after grow");

    // Legacy release_span is lease-only at 13014ad: pos survives until
    // free_slot. Pinned (S8); shared release resets pos instead (SS1).
    pool.release_span(1);
    ember_test::expect_eq(pool.span_ctx(1), uint64_t(0), "legacy release clears lease");
    ember_test::expect_true(!pool.span_claimed(1), "legacy release unclaims");
    ember_test::expect_eq(pool.pos(1), uint64_t(2 * kSegTokens),
                          "legacy release leaves pos (S8)");
    // used: s1 unclaimed ceil(131,072/65,536)=2 + s2 2 + s3 claimed 1.
    ember_test::expect_eq(pool.used_units(), uint64_t(5), "legacy used after lease release");
    pool.free_slot(1);
    ember_test::expect_eq(pool.pos(1), uint64_t(0), "legacy free_slot resets pos");
    ember_test::expect_eq(pool.used_units(), uint64_t(3), "legacy used after free_slot");
    pool.free_slot(2);
    pool.free_slot(3);
    ember_test::expect_eq(pool.used_units(), uint64_t(0), "legacy drained used");
    ember_test::expect_eq(pool.free_tokens(), uint64_t(kSlots) * kMaxCtx, "legacy drained free");

    // Legacy double-claim accumulates at 13014ad (S8/S5 counterpart).
    ember_test::expect_true(pool.claim_span(0, 1, 0), "legacy claim #1");
    ember_test::expect_true(pool.claim_span(0, 1, 0), "legacy claim #2 (accumulates)");
    ember_test::expect_eq(pool.span_ctx(0), uint64_t(2 * kSegTokens),
                          "legacy double-claim accumulates n_seg (S8)");
    ember_test::expect_eq(pool.lease(0).start_seg, uint64_t(0), "legacy s0 start 0");
    pool.release_span(0);
    pool.free_slot(0);
    ember_test::expect_eq(pool.used_units(), uint64_t(0), "legacy final drained");
}

// ---------------------------------------------------------------------------
// Regression: append() on a stream at start_seg >= 1 crossing its span
// boundary must compute stream-local segment needs (never subtract pool-global
// start_seg * seg), grow when free, and fail atomically when blocked without
// advancing pos past span_ctx or overwriting a neighbour.
// ---------------------------------------------------------------------------
EMBER_TEST(shared_append_nonzero_start_seg_boundary) {
    Fixture f(true);
    TokenPool& pool = f.pool;

    ember_test::expect_true(pool.claim_span(0, 1, 1), "s0 seg 0");
    ember_test::expect_true(pool.claim_span(1, 1, 1), "s1 seg 1");
    ember_test::expect_true(pool.claim_span(2, 1, 1), "s2 seg 2");
    ember_test::expect_true(pool.claim_span(3, 1, 1), "s3 seg 3");
    ember_test::expect_eq(pool.lease(1).start_seg, uint64_t(1), "s1 at start_seg=1");
    ember_test::expect_eq(pool.lease(1).n_seg, uint64_t(1), "s1 n_seg=1");

    // Sentinel byte at the start of neighbour s2's segment.
    *pool.cold_block_host(2, 0, 0) = uint8_t(0x5A);

    ember_test::expect_true(pool.append(1, kSegTokens), "s1 fills its 1-seg span");
    ember_test::expect_eq(pool.pos(1), uint64_t(kSegTokens), "s1 pos at boundary");
    // Pool is full: appending 1 more token across span boundary MUST refuse.
    ember_test::expect_true(!pool.append(1, 1),
                            "s1 at start_seg>=1 refused past span when pool full");
    ember_test::expect_eq(pool.pos(1), uint64_t(kSegTokens), "pos never exceeds span_ctx");
    ember_test::expect_eq(pool.span_ctx(1), uint64_t(kSegTokens), "span unchanged on refusal");
    ember_test::expect_true(*pool.cold_block_host(2, 0, 0) == uint8_t(0x5A),
                            "neighbour s2 untouched");

    // Freeing s2 makes forward segment 2 available: append now grows s1 to 2 segs.
    pool.release_span(2);
    ember_test::expect_true(pool.append(1, 1), "s1 grows forward across span boundary");
    ember_test::expect_eq(pool.lease(1).start_seg, uint64_t(1), "s1 kept start_seg=1");
    ember_test::expect_eq(pool.lease(1).n_seg, uint64_t(2), "s1 grew to n_seg=2");
    ember_test::expect_eq(pool.span_ctx(1), uint64_t(2 * kSegTokens), "s1 span 131,072");
    ember_test::expect_eq(pool.pos(1), uint64_t(kSegTokens + 1), "s1 pos <= span_ctx");

    pool.release_span(0);
    pool.release_span(1);
    pool.release_span(3);
    f.expect_shared_drained("nonzero start_seg boundary drained");
}

// ---------------------------------------------------------------------------
// Contiguous relocation on grow_span(): when a stream at start_seg=3 cannot
// grow forward (pool edge) while segs 0..2 are free, grow_span(3, 3) relocates
// it deterministically to start_seg=0 (n_seg=4) and preserves live cold_kv_
// and bkey_dev_ bytes verbatim.
// ---------------------------------------------------------------------------
EMBER_TEST(shared_grow_relocates_preserving_cold_and_bkey) {
    Fixture f(true);
    TokenPool& pool = f.pool;
    const uint64_t bb = pool.kv_block_bytes();
    const uint32_t idx = pool.idx_dim();
    const uint32_t n_qsa = pool.layout().qsa_layers;

    ember_test::expect_true(pool.claim_span(0, 1, 1), "s0 seg 0");
    ember_test::expect_true(pool.claim_span(1, 1, 1), "s1 seg 1");
    ember_test::expect_true(pool.claim_span(2, 1, 1), "s2 seg 2");
    ember_test::expect_true(pool.claim_span(3, 1, 1), "s3 seg 3");
    ember_test::expect_eq(pool.lease(3).start_seg, uint64_t(3), "s3 at start_seg=3");

    const uint32_t live_tokens = 128; // 32 live blocks
    const uint32_t live_blocks = live_tokens / ember::kQsaBlockSize;
    ember_test::expect_true(pool.append(3, live_tokens), "s3 append 128 tokens");

    auto cold_byte = [](uint32_t il, uint32_t blk, uint64_t j) -> uint8_t {
        return uint8_t(((il * 73u + blk * 29u + j * 7u + 11u) & 0xFFu) | 1u);
    };
    auto bkey_val = [](uint32_t il, uint32_t blk, uint32_t d) -> uint16_t {
        return uint16_t(0x1000u + il * 512u + blk * 17u + d);
    };

    for (uint32_t il = 0; il < n_qsa; ++il) {
        for (uint32_t blk = 0; blk < live_blocks; ++blk) {
            uint8_t* cb = pool.cold_block_host(3, il, blk);
            uint16_t* bk = reinterpret_cast<uint16_t*>(pool.bkey_block_dev(3, il, blk));
            ember_test::expect_true(cb != nullptr && bk != nullptr, "pre-reloc ptrs non-null");
            for (uint64_t j = 0; j < bb; ++j) cb[j] = cold_byte(il, blk, j);
            for (uint32_t d = 0; d < idx; ++d) bk[d] = bkey_val(il, blk, d);
        }
    }

    // Free segs 0..2 while s3 remains at start_seg=3.
    pool.release_span(0);
    pool.release_span(1);
    pool.release_span(2);
    f.expect_shared_accounting(1, "only s3 at seg 3");

    ember_test::expect_true(pool.can_grow_span(3, 3), "can_grow_span sees relocation to seg 0");
    ember_test::expect_true(!pool.can_grow_span(3, 4), "cannot exceed pool size");
    ember_test::expect_true(pool.grow_span(3, 3), "grow_span(3, 3) relocates to [0..3]");
    ember_test::expect_eq(pool.lease(3).start_seg, uint64_t(0), "relocated start_seg=0");
    ember_test::expect_eq(pool.lease(3).n_seg, uint64_t(4), "grown n_seg=4");
    ember_test::expect_eq(pool.span_ctx(3), uint64_t(kMaxCtx), "span == full pool");
    ember_test::expect_eq(pool.span_start_blocks(3), uint64_t(0), "span_start_blocks=0");
    f.expect_shared_accounting(4, "full pool owned by s3");
    f.expect_span_start_dev_synced("after relocation");

    bool cold_ok = true;
    bool bkey_ok = true;
    for (uint32_t il = 0; il < n_qsa; ++il) {
        for (uint32_t blk = 0; blk < live_blocks; ++blk) {
            const uint8_t* cb = pool.cold_block_host(3, il, blk);
            const uint16_t* bk = reinterpret_cast<const uint16_t*>(pool.bkey_block_dev(3, il, blk));
            if (!cb || !bk) {
                cold_ok = bkey_ok = false;
                continue;
            }
            for (uint64_t j = 0; j < bb; ++j) {
                if (cb[j] != cold_byte(il, blk, j)) cold_ok = false;
            }
            for (uint32_t d = 0; d < idx; ++d) {
                if (bk[d] != bkey_val(il, blk, d)) bkey_ok = false;
            }
        }
    }
    ember_test::expect_true(cold_ok, "cold_kv_ bytes preserved verbatim across relocation");
    ember_test::expect_true(bkey_ok, "bkey_dev_ bytes preserved verbatim across relocation");

    pool.release_span(3);
    f.expect_shared_drained("relocation scenario drained");
}

// ---------------------------------------------------------------------------
// Shared hot-cache isolation across grow_span() relocation and forward grow:
// relocating slot 3 from seg 3 to [1..2] invalidates slot 3's old/new global
// ranges while preserving active slot 0's hot_dir and hot_owner invariants;
// forward in-place grow preserves the growing slot's existing hot entries.
// ---------------------------------------------------------------------------
EMBER_TEST(shared_grow_relocation_preserves_peer_hot_invariants) {
    Fixture f(true);
    TokenPool& pool = f.pool;
    const uint64_t B = kMaxBlocks;

    ember_test::expect_true(pool.claim_span(0, 1, 1), "s0 seg 0");
    ember_test::expect_true(pool.claim_span(1, 1, 1), "s1 seg 1");
    ember_test::expect_true(pool.claim_span(2, 1, 1), "s2 seg 2");
    ember_test::expect_true(pool.claim_span(3, 1, 1), "s3 seg 3");
    ember_test::expect_true(pool.append(0, 128), "s0 append 32 blocks");
    ember_test::expect_true(pool.append(3, 128), "s3 append 32 blocks");

    int32_t* dir = pool.hot_dir_dev();
    int32_t* own = pool.hot_owner_dev();
    const uint64_t s0_base = pool.span_start_blocks(0); // 0
    const uint64_t s3_old_base = pool.span_start_blocks(3); // 3 * kBlocksPerSeg

    // Seed active hot entries for s0 (peer that stays put) and s3 (about to relocate).
    dir[0 * B + s0_base + 7] = 3;
    own[0 * kHotBlocks + 3] = int32_t(s0_base + 7);
    dir[1 * B + s0_base + 7] = 4;
    own[1 * kHotBlocks + 4] = int32_t(s0_base + 7);
    dir[0 * B + s3_old_base + 5] = 20;
    own[0 * kHotBlocks + 20] = int32_t(s3_old_base + 5);
    dir[1 * B + s3_old_base + 5] = 21;
    own[1 * kHotBlocks + 21] = int32_t(s3_old_base + 5);

    // Free segs 1 and 2 so s3 relocates from seg 3 to [1..2] while s0 remains live at seg 0.
    pool.release_span(1);
    pool.release_span(2);
    ember_test::expect_true(pool.grow_span(3, 1), "s3 relocates from seg 3 to [1..2]");
    ember_test::expect_eq(pool.lease(3).start_seg, uint64_t(1), "s3 relocated start_seg=1");
    ember_test::expect_eq(pool.lease(3).n_seg, uint64_t(2), "s3 n_seg=2");

    // s3's old global range must be invalidated so stale hot blocks cannot be read.
    ember_test::expect_eq_i(dir[0 * B + s3_old_base + 5], int64_t(-1),
                            "relocation invalidated s3 old l0 hot_dir");
    ember_test::expect_eq_i(dir[1 * B + s3_old_base + 5], int64_t(-1),
                            "relocation invalidated s3 old l1 hot_dir");
    // Peer s0's hot_dir <-> hot_owner bijection must remain 100% intact.
    ember_test::expect_eq_i(dir[0 * B + s0_base + 7], int64_t(3),
                            "relocation preserved peer s0 l0 hot_dir");
    ember_test::expect_eq_i(own[0 * kHotBlocks + 3], int64_t(s0_base + 7),
                            "relocation preserved peer s0 l0 hot_owner");
    ember_test::expect_eq_i(dir[1 * B + s0_base + 7], int64_t(4),
                            "relocation preserved peer s0 l1 hot_dir");
    ember_test::expect_eq_i(own[1 * kHotBlocks + 4], int64_t(s0_base + 7),
                            "relocation preserved peer s0 l1 hot_owner");

    // Forward in-place grow of s3 into free seg 3 must preserve s3's hot entries in [1..2]
    // and peer s0's hot entries in [0].
    const uint64_t s3_new_base = pool.span_start_blocks(3);
    dir[0 * B + s3_new_base + 2] = 30;
    own[0 * kHotBlocks + 30] = int32_t(s3_new_base + 2);
    ember_test::expect_true(pool.grow_span(3, 1), "s3 grows forward in-place into seg 3");
    ember_test::expect_eq(pool.lease(3).start_seg, uint64_t(1), "forward grow kept start_seg=1");
    ember_test::expect_eq_i(dir[0 * B + s3_new_base + 2], int64_t(30),
                            "forward grow preserved s3 existing hot_dir");
    ember_test::expect_eq_i(own[0 * kHotBlocks + 30], int64_t(s3_new_base + 2),
                            "forward grow preserved s3 existing hot_owner");
    ember_test::expect_eq_i(dir[0 * B + s0_base + 7], int64_t(3),
                            "forward grow preserved peer s0 hot_dir");

    pool.release_span(3);
    pool.release_span(0);
    f.expect_shared_drained("relocation hot-isolation scenario drained");
}

} // namespace

int main() { return ember_test::run_all(); }
