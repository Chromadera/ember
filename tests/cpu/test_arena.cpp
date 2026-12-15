// Elastic VRAM arena tests (P1a, item 2): KV page alloc/free, failure
// counting, and fragmentation, on the null device (pure bookkeeping; the
// device backing is host memory there). The arena carves KV pages only —
// expert weights live in the ExpertCache's own allocations.
#include "ember/arena.h"
#include "ember/runtime.h"

#include "harness.h"

#include <cstdio>
#include <string>

namespace {

using ember::ArenaConfig;
using ember::VramArena;

// small granules so the arithmetic is readable in tests
ArenaConfig tiny_cfg(uint64_t n_granules) {
    ArenaConfig c;
    c.granule_bytes = 4096;
    c.n_granules = n_granules;
    return c;
}

EMBER_TEST(arena_kv_alloc_and_stats) {
    auto dev = ember::rt::Device::open_null();
    VramArena a(*dev, tiny_cfg(16), "a1");

    ember_test::expect_eq_i(a.kv_page_alloc(3), 0, "first page at granule 0");
    ember_test::expect_eq_i(a.kv_page_alloc(2), 3, "second page follows");
    ember_test::expect_eq_i(a.kv_page_alloc(1), 5, "third page follows");
    auto st = a.stats();
    ember_test::expect_eq(st.kv_granules, uint64_t(6), "kv granules");
    ember_test::expect_eq(st.free_granules, uint64_t(10), "free granules");
    ember_test::expect_eq(st.largest_free_run, uint64_t(10), "one free run");
    ember_test::expect_eq(st.n_free_runs, uint64_t(1), "one free run");
    ember_test::expect_eq(st.failed_kv_allocs_total, 0u, "no failures yet");
    ember_test::expect_eq_str(a.report(), a.report(), "report stable");
}

EMBER_TEST(arena_kv_alloc_failure_counted) {
    auto dev = ember::rt::Device::open_null();
    VramArena a(*dev, tiny_cfg(4), "a2");

    ember_test::expect_true(a.kv_page_alloc(4) >= 0, "fill the pool");
    ember_test::expect_eq_i(a.kv_page_alloc(1), -1, "full pool rejects");
    ember_test::expect_eq(a.stats().failed_kv_allocs_total, 1u, "failure counted");
    ember_test::expect_eq_i(a.kv_page_alloc(5), -1, "oversized page rejects");
    EXPECT_THROW_MSG([&] { a.kv_page_free(0, 8); }, "range out of the pool", "free range checked");
    // freeing a granule that is not a live KV page is an error
    a.kv_page_free(0, 4);
    EXPECT_THROW_MSG([&] { a.kv_page_free(0, 1); }, "not a live KV page", "double free rejected");
}

EMBER_TEST(arena_freed_pages_return_to_pool) {
    auto dev = ember::rt::Device::open_null();
    VramArena a(*dev, tiny_cfg(8), "a3");

    ember_test::expect_eq_i(a.kv_page_alloc(4), 0, "page at 0");
    ember_test::expect_eq_i(a.kv_page_alloc(4), 4, "page at 4");
    ember_test::expect_eq_i(a.kv_page_alloc(1), -1, "pool full");
    a.kv_page_free(4, 4);
    ember_test::expect_eq(a.stats().free_granules, uint64_t(4), "page freed");
    ember_test::expect_eq_i(a.kv_page_alloc(4), 4, "freed run is reused");
}

EMBER_TEST(arena_fragmentation_real) {
    auto dev = ember::rt::Device::open_null();
    VramArena a(*dev, tiny_cfg(24), "a4");

    // pattern: P1 P2 P1 P2 ... (P1=1-granule page, P2=2-granule page),
    // 24 granules: 1-pages at 0,3,6,...,21 and 2-pages at 1,4,...,22
    for (uint32_t i = 0; i < 8; ++i) {
        ember_test::expect_true(a.kv_page_alloc(1) >= 0, "1-page");
        ember_test::expect_true(a.kv_page_alloc(2) >= 0, "2-page");
    }
    ember_test::expect_eq(a.stats().free_granules, uint64_t(0), "pool full");

    // free the 2-pages only: 8 runs of 2 free granules, no run of 3
    for (int32_t b : {1, 4, 7, 10, 13, 16, 19, 22}) {
        a.kv_page_free(b, 2);
    }
    auto st = a.stats();
    ember_test::expect_eq(st.free_granules, uint64_t(16), "free granules");
    ember_test::expect_eq(st.largest_free_run, uint64_t(2), "fragmented: max run 2");
    ember_test::expect_eq(st.n_free_runs, uint64_t(8), "8 runs");
    // a 3-granule page cannot fit despite 16 free granules
    ember_test::expect_eq_i(a.kv_page_alloc(3), -1, "fragmentation blocks the page");

    // freeing the 1-page at granule 0 merges it with the free page at
    // 1-2 into one 3-granule run
    a.kv_page_free(0, 1);
    ember_test::expect_eq(a.stats().largest_free_run, uint64_t(3), "runs merged");
    ember_test::expect_eq_i(a.kv_page_alloc(3), 0, "merged run fits the 3-page");
    // and a 2-granule page still fits elsewhere
    ember_test::expect_true(a.kv_page_alloc(2) >= 0, "small page fits");
}

} // namespace

int main() { return ember_test::run_all(); }
