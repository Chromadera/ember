// Phase 2b MTP-mirror unit test (Brief D2, tests/phase02b/).
//
// Standalone main() (../cpu/harness.h, like tests/phase02/
// test_host_pool.cpp) for the A2 additions to the shared host TokenPool
// (MTP shadow host KV pool mirror) that the engine
// wrappers (SS C2) use to mirror trunk leases into the 1-QSA-layer MTP
// shadow pool:
//
//   bool claim_span_at(stream, start_seg, n_seg)   // exact-range claim
//   bool can_grow_span(stream, add_seg) const      // pure grow predicate
//   cold_block_host()/bkey_block_dev(): shared-mode guard (nullptr unless
//       leases_[slot].n_seg > 0 and local_blk < span_ctx/4); legacy unchanged
//
// Two shared HostTiered pools on the null device: a trunk spec (tiny spec
// from tests/phase01, 2 QSA layers) and a shadow spec (same dims, exactly
// 1 QSA layer, like the real MTP head). Production geometry: max_ctx =
// 262,144 => 4 segments x 65,536 tokens / 16,384 blocks per segment in
// BOTH pools; the shadow pool is a separate physical store (half the
// trunk's cold/bkey bytes at this spec) with the same segment geometry.
//
// NOT registered in CMake (per brief); the integrator compiles it manually
// (see README.md in this directory). It will NOT compile against a tree
// without A2 (claim_span_at/can_grow_span do not exist yet) — that compile
// failure is itself the contract check on A2, same pattern as phase02.
//
// Assumptions A2's text leaves implicit — each asserted here and flagged
// in README.md; if A2 chose different semantics these are the assertions
// to revisit (report, don't silently weaken):
//   M1. claim_span_at(stream, start, 0) is a no-op SUCCESS: fresh stream
//       gets no lease (mirrors shared_claim_fresh want==0 and Phase-2
//       claim_span want==0); leased stream is the n<=current no-op.
//       C2's claim wrapper relies on this: a trunk want==0 claim leaves
//       n_seg==0 and the mirror call must not fail (else C2 releases a
//       span the trunk just no-op-claimed).
//   M2. claim_span_at with stream >= n_slots THROWS std::runtime_error,
//       like claim_span/grow_span/release_span (kv_pool.cpp family
//       pattern). can_grow_span bad-stream behaviour is deliberately NOT
//       pinned (throw vs false both plausible for a const predicate).
//   M3. A successful fresh claim_span_at sets span_claimed, exactly like
//       shared_claim_fresh (C2's release_span mirror depends on the
//       claimed flag tracking the lease in both pools).
//   M4. can_grow_span(stream,0)==true always (grow_span add==0 is a no-op
//       success); unleased can_grow_span(add) == "a contiguous free run
//       of `add` segments exists" (grow-with-no-lease == claim, SS1).
//   M5. claim_span_at/can_grow_span on LEGACY (shared_host_pool=false) or
//       VramOnly pools are UNSPECIFIED by A2 and deliberately not called
//       here. Only the accessor tightening is pinned legacy-side, because
//       A2 explicitly says "Legacy path unchanged".
//   M6. claim_span_at/can_grow_span never touch pos. Mirror equality
//       therefore EXCLUDES pos: the engine appends to the trunk pool (and
//       to the MTP pool through the MTP path, not through the C2 claim /
//       grow / release wrappers). Pos equality is asserted only in the
//       drained state (both 0 after release).
//   M7. seg_owner_ is private, so "identical owner maps" is asserted via
//       the strongest public observable: per-stream (start_seg, n_seg,
//       span_ctx, span_claimed, span_start_blocks, span_start_dev entry)
//       plus used_units/free_tokens/pool_tokens/unit_tokens per pool.
//       Under the pool invariant (a lease owns exactly its run) equal
//       leases + equal used/free <=> equal owner maps.
//   M8. KNOWN CONFLICT with tests/phase02/test_host_pool.cpp: its
//       shared_cold_bkey_addressing case asserts non-null accessors with
//       no lease and after release (start 0 addressing). A2's guard makes
//       both nullptr. That file is not D2's to edit; the integrator must
//       update those expectations when A2 lands (cases pinned here are
//       the replacement semantics).

#include "ember/arena.h"
#include "ember/kv_pool.h"
#include "ember/model_spec.h"
#include "ember/runtime.h"

#include "../cpu/harness.h"

#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

namespace {

using ember::ArenaConfig;
using ember::KvType;
using ember::ModelSpec;
using ember::TokenPool;
using ember::VramArena;

constexpr uint64_t kMaxCtx = 262144;
constexpr uint32_t kSegTokens = ember::kKvHostSegmentTokens; // 65,536
constexpr uint32_t kNSeg = uint32_t(kMaxCtx / kSegTokens);   // 4
constexpr uint32_t kBlocksPerSeg = kSegTokens / ember::kQsaBlockSize; // 16,384
constexpr uint32_t kMaxBlocks = uint32_t(kMaxCtx / ember::kQsaBlockSize); // 65,536
constexpr uint32_t kHotBlocks = 128;

// Tiny spec (phase01/phase02): layers 0..7, QSA at 3 and 7 => 2 QSA layers.
ModelSpec spec_trunk() {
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
    return s;
}

// Shadow spec: identical dims, exactly ONE QSA layer (the MTP head shape).
ModelSpec spec_shadow() {
    ModelSpec s = spec_trunk();
    s.n_layers = 4;
    s.layers = {ember::LayerKind::Gdn, ember::LayerKind::Gdn,
                ember::LayerKind::Gdn, ember::LayerKind::Qsa};
    return s;
}

// A trunk+shadow pool pair on one null device, each with its own arena
// (the engine gives the MTP pool its own arena too).
struct PairFixture {
    std::unique_ptr<ember::rt::Device> dev;
    VramArena trunk_arena;
    VramArena mtp_arena;
    TokenPool trunk;
    TokenPool mtp;
    uint32_t n_slots;

    explicit PairFixture(uint32_t slots = 4) : PairFixture(slots, next_id()) {}

    PairFixture(uint32_t slots, const std::string& id)
        : dev(ember::rt::Device::open_null()),
          trunk_arena(*dev, arena_cfg(), "phase02b_trunk_arena_" + id),
          mtp_arena(*dev, arena_cfg(), "phase02b_mtp_arena_" + id),
          trunk(*dev, trunk_arena, spec_trunk(), pool_cfg(slots, "trunk_" + id)),
          mtp(*dev, mtp_arena, spec_shadow(), pool_cfg(slots, "mtp_" + id)),
          n_slots(slots) {
        ember_test::expect_eq(trunk.layout().qsa_layers, uint64_t(2),
                              "trunk spec: exactly 2 QSA layers");
        ember_test::expect_eq(mtp.layout().qsa_layers, uint64_t(1),
                              "shadow spec: exactly 1 QSA layer (MTP head)");
        ember_test::expect_true(trunk.shared_host_pool() && mtp.shared_host_pool(),
                                "both pools shared host");
        ember_test::expect_eq(trunk.max_blocks(), uint64_t(kMaxBlocks), "trunk max_blocks");
        ember_test::expect_eq(mtp.max_blocks(), uint64_t(kMaxBlocks), "shadow max_blocks");
        ember_test::expect_eq(trunk.kv_block_bytes(), mtp.kv_block_bytes(),
                              "same dims => same kv_block_bytes in both pools");
        // Separate physical stores: shadow cold/bkey are exactly the
        // 1-layer share of the trunk's at this spec.
        ember_test::expect_eq(trunk.cold_store_bytes(), 2 * mtp.cold_store_bytes(),
                              "trunk cold == 2x shadow cold (2 vs 1 QSA layers)");
        ember_test::expect_eq(trunk.bkey_bytes(), 2 * mtp.bkey_bytes(),
                              "trunk bkey == 2x shadow bkey");
    }

    static int next_id() {
        static int n = 0;
        return ++n;
    }
    PairFixture(uint32_t slots, int id) : PairFixture(slots, std::to_string(id)) {}

    static ArenaConfig arena_cfg() {
        ArenaConfig c;
        c.granule_bytes = 128ull << 10;
        c.n_granules = 16; // host path never allocates pages; sanity floor
        return c;
    }
    static TokenPool::Config pool_cfg(uint32_t slots, const std::string& id) {
        TokenPool::Config pc;
        pc.kv = KvType::BF16;
        pc.n_slots = slots;
        pc.max_ctx_tokens = kMaxCtx;
        pc.name = "phase02b_pool_" + id;
        pc.storage_mode = ember::KvStorageMode::HostTiered;
        pc.shared_host_pool = true;
        pc.hot_blocks_per_layer = kHotBlocks;
        return pc;
    }

    // Full public snapshot of one pool (M7): per-stream lease tuple plus
    // pool accounting. pos is included in the tuple; mirror comparison
    // below excludes it (M6), atomicity comparison includes it.
    using Snap = std::vector<std::tuple<uint32_t, uint32_t, uint32_t, bool, uint32_t, uint64_t>>;
    Snap snapshot(const TokenPool& p) const {
        Snap s;
        for (uint32_t i = 0; i < n_slots; ++i) {
            const auto& l = p.lease(i);
            s.emplace_back(l.start_seg, l.n_seg, p.span_ctx(i), p.span_claimed(i),
                           p.span_start_blocks(i), p.pos(i));
        }
        return s;
    }
    void expect_snapshot_eq(const TokenPool& p, const Snap& before, const char* what) const {
        Snap after = snapshot(p);
        ember_test::expect_true(after.size() == before.size(), what);
        for (size_t i = 0; i < after.size() && i < before.size(); ++i) {
            ember_test::expect_true(after[i] == before[i], what);
        }
    }
    void expect_pool_eq(const TokenPool& p, uint64_t used, uint64_t free_tok,
                        const char* what) const {
        ember_test::expect_eq(p.used_units(), used, what);
        ember_test::expect_eq(p.free_tokens(), free_tok, what);
        ember_test::expect_eq(p.pool_tokens(), uint64_t(kMaxCtx), "pool_tokens 262,144");
        ember_test::expect_eq(p.unit_tokens(), p.pool_tokens() / p.n_slots(),
                              "unit == max_ctx / slots");
    }

    // The C2 mirror invariant (M6/M7): identical leases, claimed flags,
    // span starts (host mirror AND device entry) and accounting in both
    // pools. pos excluded by design.
    void expect_mirrored(const char* what) const {
        for (uint32_t i = 0; i < n_slots; ++i) {
            const auto& lt = trunk.lease(i);
            const auto& lm = mtp.lease(i);
            ember_test::expect_eq(lt.start_seg, uint64_t(lm.start_seg), what);
            ember_test::expect_eq(lt.n_seg, uint64_t(lm.n_seg), what);
            ember_test::expect_eq(trunk.span_ctx(i), uint64_t(mtp.span_ctx(i)), what);
            ember_test::expect_true(trunk.span_claimed(i) == mtp.span_claimed(i), what);
            ember_test::expect_eq(trunk.span_start_blocks(i),
                                  uint64_t(mtp.span_start_blocks(i)), what);
            ember_test::expect_true(trunk.span_start_dev() != nullptr, "trunk span_start_dev");
            ember_test::expect_true(mtp.span_start_dev() != nullptr, "shadow span_start_dev");
            if (trunk.span_start_dev() && mtp.span_start_dev()) {
                ember_test::expect_eq(trunk.span_start_dev()[i],
                                      uint64_t(mtp.span_start_dev()[i]), what);
                ember_test::expect_eq(trunk.span_start_dev()[i],
                                      uint64_t(trunk.span_start_blocks(i)), what);
                ember_test::expect_eq(mtp.span_start_dev()[i],
                                      uint64_t(mtp.span_start_blocks(i)), what);
            }
        }
        ember_test::expect_eq(trunk.used_units(), uint64_t(mtp.used_units()), what);
        ember_test::expect_eq(trunk.free_tokens(), uint64_t(mtp.free_tokens()), what);
    }

    void expect_both_drained(const char* what) const {
        expect_mirrored(what);
        expect_pool_eq(trunk, 0, uint64_t(kNSeg) * kSegTokens, "trunk drained");
        expect_pool_eq(mtp, 0, uint64_t(kNSeg) * kSegTokens, "shadow drained");
        for (uint32_t i = 0; i < n_slots; ++i) {
            ember_test::expect_eq(trunk.pos(i), uint64_t(0), "trunk drained pos 0 (M6)");
            ember_test::expect_eq(mtp.pos(i), uint64_t(0), "shadow drained pos 0 (M6)");
            ember_test::expect_eq(trunk.lease(i).n_seg, uint64_t(0), "trunk drained n_seg 0");
            ember_test::expect_eq(mtp.lease(i).n_seg, uint64_t(0), "shadow drained n_seg 0");
        }
    }

    // can_grow_span that also proves purity (A2: "must not mutate
    // anything"): full snapshot (incl. pos/accounting) identical after.
    void expect_can_grow(const TokenPool& p, uint32_t stream, uint32_t add, bool want,
                         const char* what) const {
        const Snap before = snapshot(p);
        const uint64_t used_b = p.used_units(), free_b = p.free_tokens();
        ember_test::expect_true(p.can_grow_span(stream, add) == want, what);
        expect_snapshot_eq(p, before, "can_grow_span mutated the pool (A2 purity)");
        ember_test::expect_eq(p.used_units(), used_b, "can_grow_span: used changed");
        ember_test::expect_eq(p.free_tokens(), free_b, "can_grow_span: free changed");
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

// ---------------------------------------------------------------------------
// D2/C2 lockstep: claim trunk -> claim_span_at shadow at the same start/n;
// grow both (grow_span path, and claim_span_at grow-to-n path); release
// both; leases/accounting/span starts identical at every step.
// ---------------------------------------------------------------------------
EMBER_TEST(mirror_claim_grow_release_lockstep) {
    PairFixture f(4);
    TokenPool& t = f.trunk;
    TokenPool& m = f.mtp;
    f.expect_both_drained("fresh pair drained");

    // Claim trunk 1 segment; mirror it exactly into the shadow.
    ember_test::expect_true(t.claim_span(0, 1, 1), "trunk claim s0 1 seg");
    ember_test::expect_eq(t.lease(0).start_seg, uint64_t(0), "trunk s0 first-fit seg 0");
    ember_test::expect_true(m.claim_span_at(0, t.lease(0).start_seg, t.lease(0).n_seg),
                            "shadow claim_span_at mirrors trunk lease");
    ember_test::expect_true(m.span_claimed(0), "shadow claimed set by claim_span_at (M3)");
    f.expect_mirrored("after mirrored claim s0");
    f.expect_pool_eq(t, 1, 3 * uint64_t(kSegTokens), "trunk 1 used");
    f.expect_pool_eq(m, 1, 3 * uint64_t(kSegTokens), "shadow 1 used");

    // Grow both forward via grow_span (the C2 Engine::grow_span path).
    ember_test::expect_true(t.grow_span(0, 1), "trunk grow s0 +1");
    ember_test::expect_true(m.grow_span(0, 1), "shadow grow s0 +1 (grow_span)");
    ember_test::expect_eq(m.lease(0).n_seg, uint64_t(2), "shadow s0 n_seg 2");
    f.expect_mirrored("after both grow s0");

    // Second stream: trunk first-fit lands at seg 2; mirror at seg 2.
    ember_test::expect_true(t.claim_span(1, 1, 1), "trunk claim s1 1 seg");
    ember_test::expect_eq(t.lease(1).start_seg, uint64_t(2), "trunk s1 seg 2 (first-fit)");
    ember_test::expect_true(m.claim_span_at(1, t.lease(1).start_seg, t.lease(1).n_seg),
                            "shadow mirrors s1 at seg 2");
    f.expect_mirrored("after mirrored claim s1");

    // Grow trunk s1, then grow the shadow via claim_span_at grow-to-n
    // (existing lease, same start, larger n) — the other C2 mirror path.
    ember_test::expect_true(t.grow_span(1, 1), "trunk grow s1 +1 (seg 3)");
    ember_test::expect_true(m.claim_span_at(1, t.lease(1).start_seg, 2),
                            "shadow claim_span_at grows existing lease to n=2");
    f.expect_mirrored("after s1 grow (grow_span vs grow-to-n)");
    f.expect_pool_eq(t, 4, 0, "pool full in trunk");
    f.expect_pool_eq(m, 4, 0, "pool full in shadow");

    // Trunk appends (decode); shadow pos stays 0 by design (M6) but the
    // lease/accounting mirror must not move.
    ember_test::expect_true(t.append(0, 100000), "trunk append s0");
    ember_test::expect_true(t.append(1, 10), "trunk append s1");
    ember_test::expect_eq(m.pos(0), uint64_t(0), "shadow pos untouched by trunk append (M6)");
    f.expect_mirrored("mirror unaffected by trunk append");

    // Release both, stream by stream; invariant holds throughout.
    t.release_span(0);
    m.release_span(0);
    f.expect_mirrored("after releasing s0 in both");
    t.release_span(1);
    m.release_span(1);
    f.expect_both_drained("lockstep drained");

    // No leak: the whole pool is claimable+mirable again at seg 0.
    ember_test::expect_true(t.claim_span(2, 4, 4), "trunk whole-pool re-claim");
    ember_test::expect_true(m.claim_span_at(2, t.lease(2).start_seg, t.lease(2).n_seg),
                            "shadow whole-pool mirror");
    f.expect_mirrored("whole pool mirrored");
    t.release_span(2);
    m.release_span(2);
    f.expect_both_drained("whole-pool released");
}

// ---------------------------------------------------------------------------
// claim_span_at failures are atomic: different start (either direction),
// partially/fully occupied exact range, grow-to-n into an occupied
// forward segment, and out-of-pool ranges. Trunk pool never touched.
// ---------------------------------------------------------------------------
EMBER_TEST(claim_span_at_wrong_start_and_unavailable_atomic) {
    PairFixture f(4);
    TokenPool& t = f.trunk;
    TokenPool& m = f.mtp;

    // Shadow occupancy: s1 owns seg 1, s0 owns seg 0 (via exact claims).
    ember_test::expect_true(m.claim_span_at(1, 1, 1), "shadow s1 exact-claim seg 1");
    ember_test::expect_true(m.claim_span_at(0, 0, 1), "shadow s0 exact-claim seg 0");
    ember_test::expect_true(m.span_claimed(1) && m.span_claimed(0),
                            "exact claims mark claimed (M3)");

    const auto mtp_snap = f.snapshot(m);
    const auto trunk_snap = f.snapshot(t);

    // Different start than the existing lease — both directions, even
    // though seg 2/3 are free in the shadow.
    ember_test::expect_true(!m.claim_span_at(1, 2, 1), "s1 wrong start (higher) fails");
    ember_test::expect_true(!m.claim_span_at(1, 0, 1), "s1 wrong start (lower) fails");
    // Grow-to-n into the occupied forward segment (s1 owns seg 1).
    ember_test::expect_true(!m.claim_span_at(0, 0, 2), "s0 grow-to-n blocked by s1 fails");
    ember_test::expect_true(!m.claim_span_at(0, 0, 4), "s0 grow-to-whole blocked fails");
    // Fresh stream exact-claiming an occupied or partly occupied range.
    ember_test::expect_true(!m.claim_span_at(2, 0, 1), "s2 claim owned seg 0 fails");
    ember_test::expect_true(!m.claim_span_at(2, 0, 2), "s2 claim partly owned range fails");
    ember_test::expect_true(!m.claim_span_at(2, 3, 2), "s2 range past pool edge fails");
    ember_test::expect_true(!m.claim_span_at(2, 4, 1), "s2 start == n_segments fails");
    ember_test::expect_true(!m.claim_span_at(2, 0, 5), "s2 n > pool fails");
    // Bad stream throws like the rest of the span family (M2).
    ember_test::expect_throw<std::runtime_error>(
        [&] { (void)m.claim_span_at(4, 0, 1); }, "", "claim_span_at bad stream throws (M2)");

    f.expect_snapshot_eq(m, mtp_snap, "every failed claim_span_at left shadow unchanged");
    f.expect_snapshot_eq(t, trunk_snap, "failed shadow claims never touched trunk");
    ember_test::expect_eq(m.used_units(), uint64_t(2), "shadow used still 2");
    ember_test::expect_eq(m.free_tokens(), uint64_t(2) * kSegTokens, "shadow free still 2 segs");

    // The free tail is still exactly claimable afterwards (no corruption).
    ember_test::expect_true(m.claim_span_at(2, 2, 2), "s2 exact-claims free tail [2,4)");
    m.release_span(0);
    m.release_span(1);
    m.release_span(2);
    f.expect_both_drained("wrong-start scenario drained (trunk was never used)");
}

// ---------------------------------------------------------------------------
// claim_span_at on an existing lease: same start + n <= current is a
// no-op success (never shrinks); n > current grows forward to exactly n.
// Fresh n==0 is a no-op success creating no lease (M1).
// ---------------------------------------------------------------------------
EMBER_TEST(claim_span_at_existing_lease_grow_and_noop) {
    PairFixture f(4);
    TokenPool& m = f.mtp;

    // M1: zero exact-claim on a fresh stream.
    ember_test::expect_true(m.claim_span_at(0, 0, 0), "fresh claim_span_at n=0 succeeds (M1)");
    ember_test::expect_eq(m.lease(0).n_seg, uint64_t(0), "n=0 created no lease (M1)");
    ember_test::expect_true(!m.span_claimed(0), "n=0 left stream unclaimed (M1)");
    ember_test::expect_eq(m.used_units(), uint64_t(0), "n=0 allocated nothing");

    ember_test::expect_true(m.claim_span_at(0, 0, 2), "exact-claim [0,2)");
    ember_test::expect_eq(m.span_ctx(0), uint64_t(2 * kSegTokens), "span 131,072");
    const auto snap2 = f.snapshot(m);

    // n == current and n < current, same start: no-op success, no shrink.
    ember_test::expect_true(m.claim_span_at(0, 0, 2), "grow-to-n == current: no-op success");
    ember_test::expect_true(m.claim_span_at(0, 0, 1), "grow-to-n < current: no-op success");
    ember_test::expect_true(m.claim_span_at(0, 0, 0), "grow-to-n 0 <= current: no-op success");
    f.expect_snapshot_eq(m, snap2, "no-op claim_span_at calls changed nothing");
    ember_test::expect_eq(m.lease(0).n_seg, uint64_t(2), "no shrink: n_seg still 2");

    // n > current grows forward to exactly n when the forward run is free.
    ember_test::expect_true(m.claim_span_at(1, 2, 1), "s1 exact-claim seg 2");
    ember_test::expect_true(!m.claim_span_at(0, 0, 4),
                            "grow-to-4 blocked at seg 2 fails atomically");
    ember_test::expect_eq(m.lease(0).n_seg, uint64_t(2), "failed grow-to-n: lease unchanged");
    m.release_span(1);
    ember_test::expect_true(m.claim_span_at(0, 0, 4), "grow-to-4 once forward run free");
    ember_test::expect_eq(m.lease(0).start_seg, uint64_t(0), "grow-to-n keeps start");
    ember_test::expect_eq(m.span_ctx(0), uint64_t(kMaxCtx), "span == pool");
    ember_test::expect_eq(m.span_start_blocks(0), uint64_t(0), "start seg 0 => blocks 0");

    // Grow-to-n on a non-zero start keeps that start (C2 mirror case).
    m.release_span(0);
    ember_test::expect_true(m.claim_span_at(3, 1, 2), "s3 exact-claim [1,3)");
    ember_test::expect_true(m.claim_span_at(3, 1, 3), "s3 grow-to-n 3 into seg 3");
    ember_test::expect_eq(m.lease(3).start_seg, uint64_t(1), "s3 start kept at seg 1");
    ember_test::expect_eq(m.span_start_blocks(3), uint64_t(kBlocksPerSeg),
                          "s3 span_start_blocks == 16,384");
    // Seg 0 is free, so contiguous relocation to [0,4) allows growing by 1;
    // blocking seg 0 makes can_grow_span false.
    ember_test::expect_true(m.can_grow_span(3, 1), "s3 can relocate into free seg 0");
    ember_test::expect_true(m.claim_span_at(0, 0, 1), "s0 blocks seg 0");
    ember_test::expect_true(!m.can_grow_span(3, 1), "s3 blocked at pool edge + seg 0 occupied");
    m.release_span(0);
    m.release_span(3);
    f.expect_both_drained("existing-lease scenario drained");
}

// ---------------------------------------------------------------------------
// can_grow_span == (grow_span would succeed now), in every allocator
// state, and pure (A2). Equivalence is proven by calling the real grow
// immediately after each can_grow_span and comparing outcomes.
// ---------------------------------------------------------------------------
EMBER_TEST(can_grow_span_matches_grow_and_is_pure) {
    PairFixture f(4);
    TokenPool& t = f.trunk;
    TokenPool& m = f.mtp;

    // Shadow spot-parity first, while both pools are mirrored: when s1 holds
    // seg 1 and seg 2..3 are free, s0 can grow by relocating to [2,4); when s2
    // also holds seg 2, no contiguous 2-seg run exists so can_grow is false in
    // BOTH pools.
    ember_test::expect_true(t.claim_span(0, 1, 1), "trunk s0 seg 0");
    ember_test::expect_true(m.claim_span_at(0, 0, 1), "shadow mirrors s0");
    ember_test::expect_true(t.claim_span(1, 1, 1), "trunk s1 seg 1");
    ember_test::expect_true(m.claim_span_at(1, 1, 1), "shadow mirrors s1");
    f.expect_can_grow(t, 0, 1, true, "trunk s0 can relocate to free [2,4)");
    f.expect_can_grow(m, 0, 1, true, "shadow s0 can relocate to free [2,4)");
    ember_test::expect_true(t.claim_span(2, 1, 1), "trunk s2 seg 2");
    ember_test::expect_true(m.claim_span_at(2, 2, 1), "shadow mirrors s2");
    f.expect_can_grow(t, 0, 1, false, "trunk s0 blocked (no 2-seg run)");
    f.expect_can_grow(m, 0, 1, false, "shadow s0 blocked (no 2-seg run)");
    f.expect_can_grow(m, 2, 1, true, "shadow s2 forward seg 3 free");
    f.expect_mirrored("can_grow parity left pools mirrored");
    m.release_span(0);
    m.release_span(1);
    m.release_span(2); // shadow drained; trunk sequence below is trunk-only

    // Unleased: can_grow(add) == a contiguous free run of `add` exists (M4).
    t.release_span(0);
    t.release_span(1);
    t.release_span(2);
    f.expect_can_grow(t, 0, 0, true, "unleased can_grow 0 (M4)");
    f.expect_can_grow(t, 0, 1, true, "unleased can_grow 1");
    f.expect_can_grow(t, 0, 4, true, "unleased can_grow whole pool");
    f.expect_can_grow(t, 0, 5, false, "unleased can_grow > pool");
    ember_test::expect_true(t.grow_span(0, 0), "real grow 0 matches can_grow");
    ember_test::expect_eq(t.lease(0).n_seg, uint64_t(0), "grow 0 created no lease");

    // Leased, forward blocked by neighbour: can == real grow == false.
    ember_test::expect_true(t.claim_span(0, 2, 2), "s0 segs 0-1");
    ember_test::expect_true(t.claim_span(1, 1, 1), "s1 seg 2");
    f.expect_can_grow(t, 0, 1, false, "s0 forward seg 2 owned");
    ember_test::expect_true(!t.grow_span(0, 1), "real grow matches can_grow (false)");
    f.expect_can_grow(t, 0, 2, false, "s0 grow 2 also blocked");

    // s1 CAN grow into seg 3 — and the real grow agrees and lands there.
    f.expect_can_grow(t, 1, 1, true, "s1 forward seg 3 free");
    ember_test::expect_true(t.grow_span(1, 1), "real grow matches can_grow (true)");
    ember_test::expect_eq(t.lease(1).n_seg, uint64_t(2), "s1 grown to 2 segs");

    // Freeing the neighbour unblocks s0; walk s0 to the pool edge.
    t.release_span(1); // segs 2,3 free
    f.expect_can_grow(t, 0, 1, true, "s0 forward freed");
    ember_test::expect_true(t.grow_span(0, 1), "s0 real grow into seg 2");
    f.expect_can_grow(t, 0, 1, true, "s0 forward seg 3 free");
    ember_test::expect_true(t.grow_span(0, 1), "s0 real grow into seg 3 (edge)");
    f.expect_can_grow(t, 0, 1, false, "s0 at pool edge cannot grow");
    ember_test::expect_true(!t.grow_span(0, 1), "real grow at edge matches (false)");
    f.expect_can_grow(t, 0, 0, true, "can_grow 0 at edge still true (M4)");
    t.release_span(0);

    // Fragmented pool, unleased stream: total free >= add is NOT enough —
    // can_grow tracks the contiguous-run (grow==claim) semantics.
    ember_test::expect_true(t.claim_span(0, 1, 1), "frag: s0 seg 0");
    ember_test::expect_true(t.claim_span(1, 1, 1), "frag: s1 seg 1");
    ember_test::expect_true(t.claim_span(2, 1, 1), "frag: s2 seg 2");
    t.release_span(1); // free runs [1] and [3]: 2 free, no run of 2
    f.expect_can_grow(t, 3, 2, false, "fragmented: no 2-seg run for unleased s3");
    f.expect_can_grow(t, 3, 1, true, "fragmented: 1-seg run exists");
    ember_test::expect_true(!t.grow_span(3, 2), "real grow-as-claim matches (false)");
    ember_test::expect_eq(t.lease(3).n_seg, uint64_t(0), "failed grow-as-claim: no lease");
    ember_test::expect_true(t.grow_span(3, 1), "real grow-as-claim 1 into the hole");
    ember_test::expect_eq(t.lease(3).start_seg, uint64_t(1), "first-fit hole seg 1");

    t.release_span(0);
    t.release_span(2);
    t.release_span(3);
    f.expect_both_drained("can_grow scenario drained");
}

// ---------------------------------------------------------------------------
// A2 accessor tightening (shared): cold_block_host()/bkey_block_dev()
// return nullptr unless the stream holds a lease AND
// local_blk < span_ctx/4. In particular a read at/past the lease end can
// no longer alias a neighbour stream's segment, and an unleased or
// released stream addresses nothing (supersedes phase02 S6/M8).
// ---------------------------------------------------------------------------
EMBER_TEST(shared_accessors_guard_past_lease) {
    PairFixture f(4);
    TokenPool& t = f.trunk;
    TokenPool& m = f.mtp;
    const uint64_t BB = t.kv_block_bytes();
    const uint64_t IDX = t.idx_dim();
    uint8_t* tcold = t.cold_kv_host();
    uint8_t* mcold = m.cold_kv_host();
    ember_test::expect_true(tcold != nullptr && mcold != nullptr, "cold bases present");

    // No lease anywhere: every local block is nullptr (both pools, both
    // accessors, both layers of the trunk / the shadow's only layer).
    for (uint32_t s = 0; s < 4; ++s) {
        ember_test::expect_true(t.cold_block_host(s, 0, 0) == nullptr, "trunk unleased cold null");
        ember_test::expect_true(t.bkey_block_dev(s, 0, 0) == nullptr, "trunk unleased bkey null");
        ember_test::expect_true(m.cold_block_host(s, 0, 0) == nullptr, "shadow unleased cold null");
        ember_test::expect_true(m.bkey_block_dev(s, 0, 0) == nullptr, "shadow unleased bkey null");
    }
    ember_test::expect_true(t.cold_block_host(0, 1, 5) == nullptr, "trunk unleased l1 null");
    ember_test::expect_true(m.cold_block_host(0, 1, 0) == nullptr, "shadow layer>=qsa null");

    // s0 -> seg 0 (1 seg), s1 -> seg 1 (1 seg), mirrored in the shadow.
    ember_test::expect_true(t.claim_span(0, 1, 1), "trunk s0 seg 0");
    ember_test::expect_true(m.claim_span_at(0, 0, 1), "shadow s0 seg 0");
    ember_test::expect_true(t.claim_span(1, 1, 1), "trunk s1 seg 1");
    ember_test::expect_true(m.claim_span_at(1, 1, 1), "shadow s1 seg 1");

    // Inside the lease: exact SS4 offsets in both pools.
    expect_offset(t.cold_block_host(0, 1, 5), tcold, (kMaxBlocks + 5) * BB,
                  "trunk s0 l1 blk5 inside lease");
    expect_offset(t.cold_block_host(1, 0, kBlocksPerSeg - 1), tcold,
                  uint64_t(kBlocksPerSeg + kBlocksPerSeg - 1) * BB,
                  "trunk s1 last in-lease block");
    expect_offset(m.cold_block_host(1, 0, 0), mcold, uint64_t(kBlocksPerSeg) * BB,
                  "shadow s1 blk0 == seg1 base");
    expect_offset(m.bkey_block_dev(1, 0, 5), m.bkey_dev(),
                  uint64_t(kBlocksPerSeg + 5) * IDX * 2, "shadow s1 bkey blk5");

    // At/past the lease end: nullptr even though the global block is
    // in-pool — s0 local 16384 would global-address s1's segment.
    ember_test::expect_true(t.cold_block_host(0, 0, kBlocksPerSeg) == nullptr,
                            "trunk s0 at lease end null (neighbour seg1)");
    ember_test::expect_true(t.bkey_block_dev(0, 1, kBlocksPerSeg) == nullptr,
                            "trunk s0 bkey at lease end null");
    ember_test::expect_true(m.cold_block_host(0, 0, kBlocksPerSeg) == nullptr,
                            "shadow s0 at lease end null");
    ember_test::expect_true(t.cold_block_host(1, 0, kBlocksPerSeg) == nullptr,
                            "trunk s1 at lease end null (free seg2)");
    ember_test::expect_true(t.cold_block_host(1, 0, kMaxBlocks - 1) == nullptr,
                            "trunk s1 far past lease null");
    ember_test::expect_true(t.cold_block_host(4, 0, 0) == nullptr, "bad slot still null");
    ember_test::expect_true(t.cold_block_host(0, 2, 0) == nullptr, "bad layer still null");
    ember_test::expect_true(m.cold_block_host(0, 1, 0) == nullptr, "shadow bad layer null");

    // Separate physical stores: a trunk write at seg1 blk0 does not
    // appear in the shadow at the same offset (null device => real mem).
    *t.cold_block_host(1, 0, 0) = uint8_t(0xAB);
    ember_test::expect_true(mcold[uint64_t(kBlocksPerSeg) * BB] == uint8_t(0),
                            "shadow store independent of trunk store");

    // Growing the lease extends the guard boundary exactly by the span.
    t.release_span(1);
    m.release_span(1); // seg 1 free in both
    ember_test::expect_true(t.grow_span(0, 1), "trunk s0 grows into seg 1");
    ember_test::expect_true(m.grow_span(0, 1), "shadow s0 grows into seg 1");
    expect_offset(t.cold_block_host(0, 0, kBlocksPerSeg), tcold,
                  uint64_t(kBlocksPerSeg) * BB, "trunk s0 first forward-seg block now valid");
    ember_test::expect_true(t.cold_block_host(0, 0, 2 * kBlocksPerSeg) == nullptr,
                            "trunk s0 new lease end null again");
    f.expect_mirrored("after accessor-guard grows");

    // Release reimposes the guard in full: nullptr, not start-0 addressing.
    t.release_span(0);
    m.release_span(0);
    ember_test::expect_true(t.cold_block_host(0, 0, 0) == nullptr, "trunk post-release null");
    ember_test::expect_true(t.bkey_block_dev(0, 0, 3) == nullptr, "trunk post-release bkey null");
    ember_test::expect_true(m.cold_block_host(0, 0, 0) == nullptr, "shadow post-release null");
    f.expect_both_drained("accessor-guard scenario drained");
}

// ---------------------------------------------------------------------------
// Legacy path unchanged by the A2 guard (A2 text): with
// shared_host_pool=false the accessors keep [slot][layer] addressing and
// serve blocks with no lease at all; nullptr only at >= max_blocks /
// bad slot / bad layer. claim_span_at/can_grow_span are NOT called on
// legacy here (unspecified, M5).
// ---------------------------------------------------------------------------
EMBER_TEST(legacy_accessors_unchanged_by_guard) {
    std::unique_ptr<ember::rt::Device> dev(ember::rt::Device::open_null());
    VramArena arena(*dev, PairFixture::arena_cfg(), "phase02b_legacy_arena");
    TokenPool::Config pc = PairFixture::pool_cfg(4, "legacy");
    pc.shared_host_pool = false;
    TokenPool pool(*dev, arena, spec_trunk(), pc);
    const uint64_t B = kMaxBlocks;
    const uint64_t BB = pool.kv_block_bytes();
    const uint64_t IDX = pool.idx_dim();
    const uint64_t qsa = pool.layout().qsa_layers;
    uint8_t* cold = pool.cold_kv_host();

    ember_test::expect_true(!pool.shared_host_pool(), "legacy flag false");
    ember_test::expect_true(pool.span_start_dev() == nullptr, "legacy span_start_dev null");
    // No lease: legacy addressing serves local blocks (guard is shared-only).
    expect_offset(pool.cold_block_host(3, 1, 7), cold, ((3 * qsa + 1) * B + 7) * BB,
                  "legacy slot3 l1 blk7 with no lease");
    expect_offset(pool.cold_block_host(0, 0, B - 1), cold, (B - 1) * BB,
                  "legacy last local block with no lease");
    expect_offset(pool.bkey_block_dev(3, 1, 7), pool.bkey_dev(),
                  ((3 * qsa + 1) * B + 7) * IDX * 2, "legacy bkey no lease");
    ember_test::expect_true(pool.cold_block_host(0, 0, B) == nullptr, "legacy block==max null");
    ember_test::expect_true(pool.cold_block_host(4, 0, 0) == nullptr, "legacy bad slot null");
    ember_test::expect_true(pool.cold_block_host(0, 2, 0) == nullptr, "legacy bad layer null");
    ember_test::expect_true(pool.bkey_block_dev(0, 0, B) == nullptr, "legacy bkey==max null");

    // A legacy claim does not engage any span guard either.
    ember_test::expect_true(pool.claim_span(1, 1, 0), "legacy claim 1 seg on s1");
    expect_offset(pool.cold_block_host(1, 0, B - 1), cold, (qsa * B + B - 1) * BB,
                  "legacy in-slot last block after claim");
}

// ---------------------------------------------------------------------------
// slots=1 geometry (probe matrix runs --slots 1): one stream, but the span
// is the whole pool (unit == max_ctx). Mirror, edge guard, can_grow false.
// ---------------------------------------------------------------------------
EMBER_TEST(mirror_at_slots_1_to_pool_edge) {
    PairFixture f(1);
    TokenPool& t = f.trunk;
    TokenPool& m = f.mtp;

    ember_test::expect_true(t.claim_span(0, 1, 1), "trunk claim 1 seg (slots=1)");
    ember_test::expect_true(m.claim_span_at(0, t.lease(0).start_seg, t.lease(0).n_seg),
                            "shadow mirrors slots=1 claim");
    ember_test::expect_eq(t.unit_tokens(), t.pool_tokens(),
                          "slots=1 unit is the whole pool");
    ember_test::expect_eq(t.span_ctx(0), t.pool_tokens(),
                          "slots=1 span is the whole pool");
    ember_test::expect_true(t.cold_block_host(0, 0, kMaxBlocks) == nullptr,
                            "slots=1 guard past the whole-pool lease");
    ember_test::expect_true(t.cold_block_host(0, 0, kMaxBlocks - 1) != nullptr,
                            "slots=1 last block inside the whole-pool lease");
    f.expect_can_grow(t, 0, 1, false, "slots=1 at edge can_grow false");
    f.expect_can_grow(m, 0, 1, false, "shadow at edge can_grow false");
    ember_test::expect_true(!t.grow_span(0, 1), "slots=1 real grow at edge false");
    ember_test::expect_true(!m.grow_span(0, 1), "shadow real grow at edge false");

    t.release_span(0);
    m.release_span(0);
    f.expect_both_drained("slots=1 drained");
    ember_test::expect_true(t.claim_span(0, 1, 1), "slots=1 whole-pool re-claim (no leak)");
    ember_test::expect_true(m.claim_span_at(0, 0, 1), "slots=1 shadow re-mirror");
    t.release_span(0);
    m.release_span(0);
    f.expect_both_drained("slots=1 re-claim released");
}

} // namespace

int main() { return ember_test::run_all(); }
