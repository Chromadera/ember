// Phase 0/1 KV lease unit test (Brief C, tests/phase01/).
//
// Standalone main() (via ../cpu/harness.h, like tests/cpu/test_kv_pool.cpp)
// for the TokenPool lease surface added by agent A per
// Shared KV pool span-lease allocator contract:
//
//   bool     claim_span(stream, need_pages, min_pages)
//   bool     grow_span(stream, add_pages)
//   void     release_span(stream)
//   uint32_t span_ctx(stream) const
//   uint64_t pool_tokens() const
//   uint32_t used_units() const
//   uint32_t unit_tokens() const          (256 resident, 65,536 host)
//
// plus the pre-existing append/share_prefix/free_tokens/capacity_tokens/
// page_stats/page_refcount surface.
//
// Backend under test: RESIDENT (VramOnly) on the null device, exactly like
// tests/cpu/test_kv_pool.cpp (Device::open_null(), tiny spec, one 128 KiB
// arena granule per 256-token page). The host backend needs mapped pinned
// memory (TokenPool ctor throws when unmapped) and is covered by the
// integration probe (phase01_probe.py --kv-tier host), not here.
//
// Scale translation: production numbers are pool=262,144 tokens, segment
// (default span at 4 streams)=65,536 tokens=256 pages. This test shrinks
// the pool to 16 pages (4,096 tokens) so one "segment" (pool/streams at
// 4 streams) is kSegPages=4 pages = 1,024 tokens. Every assertion is
// written in pages/units first and tokens second so the production-scale
// equivalents are obvious.
//
// NOT registered in CMake (per brief); the integrator compiles it manually
// (see README.md in this directory). It will NOT compile against the
// pre-Phase-1 tree (claim_span & friends do not exist yet) — that compile
// failure is itself the contract check against agent A's landing.
//
// Assumptions the contract (phase01-api.md) leaves implicit — each is
// asserted here and flagged in README.md; if A chose different semantics,
// these are the assertions to revisit (report, don't silently weaken):
//   A1. Failed claim/grow are atomic: span, used_units and free_tokens are
//       unchanged on `false`.
//   A2. claim_span allocates max(need_pages, min_pages) units eagerly
//       (resident: physical pages, §2.1 of NIB-PORT-PLAN), and append()
//       writes only inside the claimed span: appending past span_ctx
//       returns false with pos unchanged (Phase 1: "append must not
//       allocate beyond the claimed span").
//   A3. release_span(stream) drops that stream's lease: span_ctx->0,
//       pos->0, each page's refcount decremented, freed at 0; shared
//       pages survive until the last lease releases them.
//   A4. share_prefix(dst, src, n) into a stream with no lease creates
//       dst's lease over src's complete pages (existing semantics:
//       dst pos = shared tokens), and afterwards release_span(dst)
//       decrements (does not free) the shared pages.
//   A5. used_units/free_tokens count each PHYSICAL page once, even when
//       two leases share it (NIB-PORT-PLAN §2.1 accounting); per-stream
//       span_ctx counts shared pages in that stream.
//   A6. pool_tokens() == arena capacity in tokens (16 pages * 256 here),
//       NOT n_slots * max_ctx_tokens. (Configured max_ctx == arena size
//       here, so the two candidate definitions coincide deliberately.)
//
// Untested because unspecified (see README): double-claim of one stream,
// release of a never-claimed stream, rollback()/free_slot() interplay
// with an outstanding lease, host-segment units for claim_span params.

#include "ember/arena.h"
#include "ember/kv_pool.h"
#include "ember/model_spec.h"
#include "ember/runtime.h"

#include "../cpu/harness.h"

#include <cstdint>
#include <memory>

namespace {

using ember::ArenaConfig;
using ember::KvType;
using ember::ModelSpec;
using ember::TokenPool;
using ember::VramArena;

// Test-scale geometry (see header comment).
constexpr uint32_t kPageTokens = 256;                 // resident unit
constexpr uint32_t kPoolPages = 16;                   // granules == pages
constexpr uint32_t kSlots = 4;
constexpr uint64_t kPoolTokens = kPoolPages * kPageTokens; // 4,096
constexpr uint32_t kSegPages = kPoolPages / kSlots;        // 1 "segment"

// Directly-built tiny spec (avoids duplicating tests/cpu/test_kv_pool.cpp's
// GGUF shape_kv builder): 8 layers, QSA at 3 and 7 (matching that file's
// spec_tiny arithmetic: 2 QSA layers, kv 1x32, indexer dim 16), so a BF16
// page is 69,632 B and fits one 128 KiB granule (page_granules == 1,
// asserted in the fixture).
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
    s.gdn_key_dim = 32;                     // 16 * 2
    s.gdn_value_dim = 48;                   // 16 * 3
    s.gdn_conv_kernel = 4;
    s.gdn_conv_dim = 2 * 32 + 48;           // key_dim*2 + value_dim
    // ple.present == false (default): slot-state layout stays minimal.
    return s;
}

struct Fixture {
    std::unique_ptr<ember::rt::Device> dev;
    ModelSpec spec;
    VramArena arena;
    TokenPool pool;

    explicit Fixture(uint32_t n_granules = kPoolPages)
        : dev(ember::rt::Device::open_null()), spec(spec_tiny()),
          arena(*dev, arena_cfg(n_granules), "phase01_arena"),
          pool(*dev, arena, spec, pool_cfg()) {
        // Sanity: the geometry every assertion below assumes.
        ember_test::expect_eq(pool.layout().page_granules(128ull << 10), uint64_t(1),
                              "tiny page == 1 granule");
        ember_test::expect_eq(pool.layout().page_tokens, uint64_t(kPageTokens),
                              "page = 256 tokens");
    }

    static ArenaConfig arena_cfg(uint32_t n_granules) {
        ArenaConfig c;
        c.granule_bytes = 128ull << 10;
        c.n_granules = n_granules;
        return c;
    }
    static TokenPool::Config pool_cfg() {
        TokenPool::Config pc;
        pc.kv = KvType::BF16;
        pc.n_slots = kSlots;
        pc.max_ctx_tokens = kPoolTokens; // == arena capacity (see A6)
        pc.name = "phase01_pool";
        // storage_mode defaults to VramOnly (resident backend under test).
        return pc;
    }

    void expect_bookkeeping(uint32_t used_pages, const char* what) const {
        ember_test::expect_eq(pool.used_units(), uint64_t(used_pages), what);
        ember_test::expect_eq(pool.free_tokens(), pool.pool_tokens() - uint64_t(used_pages) * kPageTokens,
                              "free_tokens == pool - used*unit");
    }
    void expect_drained(const char* what) const {
        ember_test::expect_eq(pool.used_units(), uint64_t(0), what);
        ember_test::expect_eq(pool.free_tokens(), pool.pool_tokens(), "all tokens free again");
        ember_test::expect_eq(pool.free_tokens(), pool.capacity_tokens(),
                              "free == capacity when drained");
        ember_test::expect_eq(pool.page_stats().pages, uint64_t(0), "no live pages");
        ember_test::expect_eq(arena.stats().kv_granules, uint64_t(0), "arena empty");
    }
};

// ---------------------------------------------------------------------------
// Contract shape: KvLease exists with the fields phase01-api.md specifies.
// (Compile-time contract check plus default-init behaviour; TokenPool has
// no lease() accessor in the contract, so the lease interior is exercised
// through page_base/page_refcount instead.)
// ---------------------------------------------------------------------------
EMBER_TEST(kv_lease_struct_shape) {
    ember::KvLease lease;
    ember_test::expect_eq(lease.start_seg, uint64_t(0), "host start_seg default 0");
    ember_test::expect_eq(lease.n_seg, uint64_t(0), "host n_seg default 0");
    ember_test::expect_true(lease.pages.empty(), "resident pages default empty");
    ember_test::expect_eq(lease.span_ctx, uint64_t(0), "span_ctx default 0");

    lease.pages = {7, 9, 11};
    lease.span_ctx = uint32_t(lease.pages.size()) * kPageTokens;
    ember_test::expect_eq(lease.span_ctx, uint64_t(768), "span_ctx == pages*256");
}

// ---------------------------------------------------------------------------
// Brief case 1: claim 1 page, grow, release; refcount back to 0.
// ---------------------------------------------------------------------------
EMBER_TEST(lease_claim_grow_release_refcount) {
    Fixture f;
    TokenPool& pool = f.pool;

    ember_test::expect_eq(pool.unit_tokens(), uint64_t(kPageTokens),
                          "resident unit == 256 tokens");
    ember_test::expect_true(!pool.host_tiered(), "resident backend");
    ember_test::expect_eq(pool.pool_tokens(), uint64_t(kPoolTokens), "pool_tokens (A6)");
    ember_test::expect_eq(pool.span_ctx(0), uint64_t(0), "no lease yet");
    f.expect_bookkeeping(0, "fresh pool: nothing used");

    ember_test::expect_true(pool.claim_span(0, /*need_pages=*/1, /*min_pages=*/1),
                            "claim 1 page");
    ember_test::expect_eq(pool.span_ctx(0), uint64_t(256), "span_ctx == 1 page");
    f.expect_bookkeeping(1, "1 page used");
    const int32_t base0 = pool.page_base(0, 0);
    ember_test::expect_true(base0 >= 0, "claim allocated a physical page (A2)");
    ember_test::expect_eq(pool.page_refcount(base0), uint32_t(1), "refcount 1 after claim");
    ember_test::expect_eq(pool.page_stats().slot_refs, uint64_t(1), "one slot ref");

    ember_test::expect_true(pool.grow_span(0, /*add_pages=*/1), "grow by 1 page");
    ember_test::expect_eq(pool.span_ctx(0), uint64_t(512), "span_ctx == 2 pages");
    f.expect_bookkeeping(2, "2 pages used");
    const int32_t base1 = pool.page_base(0, 1);
    ember_test::expect_true(base1 >= 0 && base1 != base0, "second physical page");
    ember_test::expect_eq(pool.page_refcount(base1), uint32_t(1), "refcount 1 on grown page");

    // append writes WITHIN the claimed span (A2), and not beyond it.
    ember_test::expect_true(pool.append(0, 512), "append fills the claimed span");
    ember_test::expect_eq(pool.pos(0), uint64_t(512), "pos at span edge");
    ember_test::expect_true(!pool.append(0, 1), "append past claimed span refused (A2)");
    ember_test::expect_eq(pool.pos(0), uint64_t(512), "refused append leaves pos unchanged");
    ember_test::expect_eq(pool.span_ctx(0), uint64_t(512), "refused append leaves span unchanged");

    pool.release_span(0);
    ember_test::expect_eq(pool.span_ctx(0), uint64_t(0), "span released");
    ember_test::expect_eq(pool.pos(0), uint64_t(0), "release resets pos (A3)");
    ember_test::expect_eq(pool.page_refcount(base0), uint32_t(0), "refcount 0 after release");
    ember_test::expect_eq(pool.page_refcount(base1), uint32_t(0), "refcount 0 after release");
    f.expect_drained("drained after release");

    // A released page is claimable again (no leak).
    ember_test::expect_true(pool.claim_span(0, 1, 1), "re-claim after release");
    pool.release_span(0);
    f.expect_drained("drained after re-claim/release");
}

// ---------------------------------------------------------------------------
// Brief case 2: claim 4 segments' worth of pages (the whole test-scale
// pool), free, claim again — no leak. Plus the segment-per-stream split.
// ---------------------------------------------------------------------------
EMBER_TEST(lease_whole_pool_four_segments_no_leak) {
    Fixture f;
    TokenPool& pool = f.pool;
    constexpr uint32_t kWhole = 4 * kSegPages; // 16 pages == whole pool == 4 segments
    static_assert(kWhole == kPoolPages, "test scale: whole pool is 4 segments");

    ember_test::expect_true(pool.claim_span(0, kWhole, kWhole),
                            "claim 4 segments' worth (whole pool)");
    ember_test::expect_eq(pool.span_ctx(0), pool.pool_tokens(), "solo span == whole pool");
    f.expect_bookkeeping(kPoolPages, "whole pool used");

    // Pool exhausted: another claim must fail atomically (A1) — this is
    // the scheduler's queue trigger.
    ember_test::expect_true(!pool.claim_span(1, 1, 1), "no pages left: claim fails");
    ember_test::expect_eq(pool.span_ctx(1), uint64_t(0), "failed claim leaves no lease (A1)");
    f.expect_bookkeeping(kPoolPages, "failed claim allocated nothing (A1)");

    pool.release_span(0);
    f.expect_drained("whole-pool release drains");

    // Claim the same 4 segments again on a different stream: no leak.
    ember_test::expect_true(pool.claim_span(2, kWhole, kWhole), "re-claim whole pool");
    ember_test::expect_eq(pool.span_ctx(2), pool.pool_tokens(), "span restored");
    pool.release_span(2);
    f.expect_drained("second whole-pool release drains");

    // The 4-stream split: one test-scale segment (pool/4) per stream.
    for (uint32_t s = 0; s < kSlots; ++s) {
        ember_test::expect_true(pool.claim_span(s, kSegPages, kSegPages), "claim 1 segment");
        ember_test::expect_eq(pool.span_ctx(s), uint64_t(kSegPages) * kPageTokens,
                              "one segment == 1,024 test tokens (65,536 prod)");
    }
    f.expect_bookkeeping(kPoolPages, "4 streams x 1 segment == whole pool");
    ember_test::expect_true(!pool.grow_span(0, 1), "no room to grow a full pool");
    for (uint32_t s = 0; s < kSlots; ++s) {
        pool.release_span(s);
        ember_test::expect_eq(pool.span_ctx(s), uint64_t(0), "released");
    }
    f.expect_drained("segment split fully released");
}

// ---------------------------------------------------------------------------
// Brief case 3: two streams sharing a prefix page — refcount 2, release
// one -> 1, release both -> 0. Prefix sharing must survive Phase 1
// (phase01-api.md: "Preserve prefix sharing in the resident backend").
// ---------------------------------------------------------------------------
EMBER_TEST(lease_shared_prefix_refcounts) {
    Fixture f;
    TokenPool& pool = f.pool;

    ember_test::expect_true(pool.claim_span(0, 1, 1), "src claims 1 page");
    ember_test::expect_true(pool.append(0, kPageTokens), "src fills its page");
    const int32_t base = pool.page_base(0, 0);
    ember_test::expect_true(base >= 0, "src page allocated");
    ember_test::expect_eq(pool.page_refcount(base), uint32_t(1), "refcount 1 before share");

    // dst has no lease/pos yet: share_prefix creates its lease (A4).
    ember_test::expect_eq(pool.share_prefix(1, 0, kPageTokens), uint64_t(kPageTokens),
                          "dst shares the complete page");
    ember_test::expect_eq(pool.pos(1), uint64_t(kPageTokens), "dst pos at page boundary");
    ember_test::expect_eq_i(pool.page_base(1, 0), base, "dst maps the same physical page");
    ember_test::expect_eq(pool.page_refcount(base), uint32_t(2), "refcount 2 after share");
    ember_test::expect_eq(pool.span_ctx(0), uint64_t(256), "src span counts the shared page");
    ember_test::expect_eq(pool.span_ctx(1), uint64_t(256), "dst span counts the shared page");
    ember_test::expect_eq(pool.shared_pages(1), uint32_t(1), "dst sees 1 shared page");
    {
        const TokenPool::PageStats st = pool.page_stats();
        ember_test::expect_eq(st.pages, uint64_t(1), "1 distinct physical page");
        ember_test::expect_eq(st.shared_pages, uint64_t(1), "1 page with refcount >= 2");
        ember_test::expect_eq(st.slot_refs, uint64_t(2), "2 slot refs");
    }
    // Physical accounting counts the shared page ONCE (A5).
    f.expect_bookkeeping(1, "shared page counted once in used_units");

    // Grow after share (plan SS5.1: share -> grow -> release -> share again):
    // new pages append after the shared prefix; the shared page's refcount is
    // untouched and the new page is exclusive to dst.
    ember_test::expect_true(pool.grow_span(1, 1), "dst grows one page after share");
    ember_test::expect_eq(pool.span_ctx(1), uint64_t(512), "dst span 512 after grow");
    ember_test::expect_true(pool.append(1, kPageTokens), "dst appends into its new page");
    ember_test::expect_eq(pool.page_refcount(base), uint32_t(2),
                          "shared page refcount unchanged by grow");
    const int32_t base2 = pool.page_base(1, 1);
    ember_test::expect_true(base2 >= 0 && base2 != base, "dst grew a distinct physical page");
    ember_test::expect_eq(pool.page_refcount(base2), uint32_t(1), "grown page refcount 1");
    f.expect_bookkeeping(2, "shared + exclusive page counted once each");

    pool.release_span(1);
    ember_test::expect_eq(pool.page_refcount(base), uint32_t(1), "refcount 1 after dst release");
    ember_test::expect_eq(pool.page_refcount(base2), uint32_t(0), "grown page freed");
    ember_test::expect_eq(pool.span_ctx(1), uint64_t(0), "dst lease gone");
    ember_test::expect_eq(pool.span_ctx(0), uint64_t(256), "src lease intact");
    ember_test::expect_eq_i(pool.page_base(0, 0), base, "src still maps the page");
    f.expect_bookkeeping(1, "page still used by src");

    pool.release_span(0);
    ember_test::expect_eq(pool.page_refcount(base), uint32_t(0), "refcount 0 after both release");
    ember_test::expect_eq(pool.span_ctx(0), uint64_t(0), "src lease gone");
    f.expect_drained("shared prefix fully drained");

    // Share again from scratch proves no refcount leak across cycles.
    ember_test::expect_true(pool.claim_span(0, 1, 1), "cycle 2: src claim");
    ember_test::expect_true(pool.append(0, kPageTokens), "cycle 2: src fill");
    ember_test::expect_eq(pool.share_prefix(1, 0, kPageTokens), uint64_t(kPageTokens),
                          "cycle 2: share");
    pool.release_span(0);
    pool.release_span(1);
    f.expect_drained("cycle 2 drained");
}

// ---------------------------------------------------------------------------
// Brief case 4: span_ctx / free_tokens arithmetic, max(need, min), and
// atomic failure of over-large claim/grow.
// ---------------------------------------------------------------------------
EMBER_TEST(lease_span_and_free_arithmetic) {
    Fixture f;
    TokenPool& pool = f.pool;

    ember_test::expect_eq(pool.pool_tokens(), uint64_t(kPoolTokens), "pool_tokens == 16 pages");
    ember_test::expect_true(pool.pool_tokens() != uint64_t(kSlots) * kPoolTokens,
                            "pool is NOT slots*max_ctx (contract)");
    ember_test::expect_eq(pool.capacity_tokens(), pool.pool_tokens(),
                          "test-scale: arena capacity == configured max_ctx (A6)");
    ember_test::expect_eq(pool.unit_tokens(), uint64_t(kPageTokens), "unit == 256");

    // need > min: claim gets `need` units.
    ember_test::expect_true(pool.claim_span(0, /*need=*/kSegPages, /*min=*/1), "s0 claim 4/1");
    ember_test::expect_eq(pool.span_ctx(0), uint64_t(4 * kPageTokens), "s0 span = need");
    // min > need: claim gets `min` units (the default-span floor).
    ember_test::expect_true(pool.claim_span(1, /*need=*/1, /*min=*/kSegPages), "s1 claim 1/4");
    ember_test::expect_eq(pool.span_ctx(1), uint64_t(4 * kPageTokens), "s1 span = min");
    // Small exact claim.
    ember_test::expect_true(pool.claim_span(2, 2, 2), "s2 claim 2/2");
    ember_test::expect_eq(pool.span_ctx(2), uint64_t(512), "s2 span");

    f.expect_bookkeeping(10, "4+4+2 pages used");
    ember_test::expect_eq(pool.free_tokens(), uint64_t(kPoolTokens) - 10 * kPageTokens,
                          "free == pool - 2560");

    // Grow s2 by 2 pages: span and bookkeeping move together.
    ember_test::expect_true(pool.grow_span(2, 2), "s2 grow 2");
    ember_test::expect_eq(pool.span_ctx(2), uint64_t(4 * kPageTokens), "s2 span after grow");
    f.expect_bookkeeping(12, "12 pages used after grow");

    // Over-large grow fails atomically (A1): 12 used, 4 free, ask 100.
    ember_test::expect_true(!pool.grow_span(2, 100), "grow past pool fails");
    ember_test::expect_eq(pool.span_ctx(2), uint64_t(4 * kPageTokens), "failed grow: span unchanged");
    f.expect_bookkeeping(12, "failed grow: nothing allocated");

    // Over-large claim fails atomically (A1): ask 5 with only 4 free.
    ember_test::expect_true(!pool.claim_span(3, /*need=*/5, /*min=*/1), "claim past pool fails");
    ember_test::expect_eq(pool.span_ctx(3), uint64_t(0), "failed claim: no lease");
    f.expect_bookkeeping(12, "failed claim: nothing allocated");

    // Exactly the remaining 4 pages succeed and exhaust the pool.
    ember_test::expect_true(pool.claim_span(3, 4, 4), "s3 claims the last 4 pages");
    ember_test::expect_eq(pool.span_ctx(3), uint64_t(4 * kPageTokens), "s3 span");
    f.expect_bookkeeping(16, "pool exhausted");
    ember_test::expect_eq(pool.free_tokens(), uint64_t(0), "free == 0 at exhaustion");
    ember_test::expect_true(!pool.grow_span(3, 1), "grow at exhaustion fails");

    for (uint32_t s = 0; s < kSlots; ++s) {
        pool.release_span(s);
        ember_test::expect_eq(pool.span_ctx(s), uint64_t(0), "span zero after release");
    }
    f.expect_drained("arithmetic scenario fully drained");
}

} // namespace

int main() { return ember_test::run_all(); }
