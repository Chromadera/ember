// Runtime layer tests (P1a, item 1): allocation tracker planned-vs-actual,
// pinned pool reuse, null-device fallback. On a HIP build the same binary
// runs against the real GPU in tests/hip instead.
#include "ember/runtime.h"

#include "harness.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using ember::rt::AllocTracker;
using ember::rt::Device;
using ember::rt::MemClass;
using ember::rt::PinnedPool;

EMBER_TEST(tracker_plan_vs_actual) {
    AllocTracker t;
    t.plan("tier_g.dense", 1000, MemClass::Weights);
    t.plan("tier_g.norms", 60, MemClass::Weights);
    t.plan("kv.pool", 4096, MemClass::KvPool);

    ember_test::expect_eq(t.planned_bytes(), uint64_t(5156), "planned total");
    ember_test::expect_eq(t.live_bytes(), uint64_t(0), "nothing live yet");

    void* a = reinterpret_cast<void*>(0x1000);
    void* b = reinterpret_cast<void*>(0x2000);
    void* c = reinterpret_cast<void*>(0x3000);
    t.record("tier_g.dense", 1000, MemClass::Weights, a);
    t.record("tier_g.norms", 60, MemClass::Weights, b);
    t.record("kv.pool", 4096, MemClass::KvPool, c);

    ember_test::expect_eq(t.live_bytes(), uint64_t(5156), "live total");
    ember_test::expect_eq(t.peak_live_bytes(), uint64_t(5156), "peak");
    ember_test::expect_eq(t.live_bytes(MemClass::Weights), uint64_t(1060), "live weights");

    const std::string rep = t.report();
    ember_test::expect_true(rep.find("planned vs actual") != std::string::npos, "report title");
    ember_test::expect_true(rep.find("MISMATCH") == std::string::npos,
                            "matching rows: no MISMATCH");
    ember_test::expect_true(rep.find("UNPLANNED") == std::string::npos, "no UNPLANNED");

    t.unrecord(a);
    ember_test::expect_eq(t.live_bytes(), uint64_t(4156), "after free");

    // unrecord of a foreign pointer counts as a bad unrecord, not UB
    t.unrecord(reinterpret_cast<void*>(0xdead));
    ember_test::expect_eq(uint32_t(t.bad_unrecords()), 1u, "bad unrecord counted");
    ember_test::expect_true(t.report().find("unrecord() of unknown") != std::string::npos,
                            "warning surfaced");
}

EMBER_TEST(tracker_flags_mismatches) {
    AllocTracker t;
    t.plan("planned.only", 128, MemClass::Other);
    t.plan("planned.wrong", 256, MemClass::Other);
    t.record("planned.wrong", 999, MemClass::Other, reinterpret_cast<void*>(0x10));
    t.record("never.planned", 7, MemClass::Other, reinterpret_cast<void*>(0x20));

    const std::string rep = t.report();
    ember_test::expect_true(rep.find("MISMATCH") != std::string::npos,
                            "wrong-size row flagged");
    ember_test::expect_true(rep.find("UNPLANNED") != std::string::npos,
                            "unplanned row flagged");
    ember_test::expect_true(rep.find("WARNING: plan and actual differ") != std::string::npos,
                            "guardrail warning present");
    // planned-only row still shows planned vs 0 actual
    ember_test::expect_true(rep.find("planned.only") != std::string::npos,
                            "planned-only row listed");
}

EMBER_TEST(null_device_roundtrip) {
    auto d = Device::open_null();
    // explicit null device in EVERY build: a plain ctest must never touch
    // the GPU.
    ember_test::expect_true(d->is_null(), "open_null gives the null device");
    ember_test::expect_true(!d->info().have_hip, "no HIP in the info");
    ember_test::expect_true(d->probe_report().find("null") != std::string::npos,
                            "probe says null");

    auto& tr = d->tracker();
    const size_t planned_before = tr.planned_count();
    tr.plan("test.buf", 4096, MemClass::Workspace);

    auto buf = d->alloc(4096, "test.buf", MemClass::Workspace);
    ember_test::expect_true(buf.dev != nullptr, "allocation");
    ember_test::expect_eq(tr.live_bytes(MemClass::Workspace), uint64_t(4096), "tracked live");
    ember_test::expect_eq(tr.actual_bytes_for("test.buf"), uint64_t(4096), "by name");

    // h2d + d2h behave as copies (null device: same memory)
    std::vector<uint8_t> src(4096, 0xAB), dst(4096, 0);
    d->memcpy_h2d(buf.dev, src.data(), 4096);
    d->memcpy_d2h(dst.data(), buf.dev, 4096);
    ember_test::expect_true(std::memcmp(src.data(), dst.data(), 4096) == 0, "copy roundtrip");

    d->free(buf);
    ember_test::expect_eq(tr.live_bytes(MemClass::Workspace), uint64_t(0), "freed");
    (void)planned_before;

    // stream/event handles are inert but consistent on the null device
    auto s = d->make_stream();
    auto e = d->make_event();
    d->record_event(e, s);
    d->wait_event(s, e);
    d->sync_event(e);
    d->sync_stream(s);
    d->sync_device();
    d->begin_capture(s);
    auto g = d->end_capture(s);
    auto ge = d->instantiate_graph(g);
    d->launch_graph(ge, s);
    d->destroy_graph_exec(ge);
    d->destroy_graph(g);
    ember_test::expect_true(g == nullptr && ge == nullptr, "null device graph handles are null");
    d->destroy_event(e);
    d->destroy_stream(s);
    ember_test::expect_true(d->last_error_text().empty(), "no lingering error");
}

EMBER_TEST(pinned_pool_reuse) {
    auto d = Device::open_null();
    auto& tr = d->tracker();
    {
        PinnedPool pool(*d, "test_pool");
        void* p1 = pool.get(1000, "small");
        ember_test::expect_true(p1 != nullptr, "small chunk");
        ember_test::expect_eq(pool.bytes_in_use(), uint64_t(4096), "rounded to 4K class");
        void* big = pool.get(300 * 1024, "big");
        ember_test::expect_true(big != nullptr && big != p1, "256K class chunk");
        pool.put(p1);
        ember_test::expect_eq(pool.bytes_cached(), uint64_t(4096), "cached after put");
        void* p2 = pool.get(1000, "small again");
        ember_test::expect_true(p2 == p1, "same chunk reused");
        pool.put(p2);
        pool.put(big);
        ember_test::expect_eq(pool.bytes_in_use(), uint64_t(0), "everything returned");
    }
    // destructor returned the blocks; nothing stays live
    ember_test::expect_eq(tr.live_bytes(MemClass::PinnedHost), uint64_t(0),
                          "pool blocks freed on destruction");

    // dedicated allocation above the largest class
    PinnedPool pool2(*d, "test_pool2");
    void* ded = pool2.get((4ull << 20) + 1, "dedicated");
    ember_test::expect_true(ded != nullptr, "dedicated chunk");
    ember_test::expect_eq(pool2.bytes_in_use(), (4ull << 20) + 1, "exact size, no rounding");
    pool2.put(ded);
    ember_test::expect_eq(tr.live_bytes(MemClass::PinnedHost), uint64_t(0),
                          "dedicated freed on put");
}

EMBER_TEST(rdna3_device_selection_policy) {
    using ember::rt::DeviceInfo;
    using ember::rt::pick_best_rdna3_device;

    auto mk = [](int ord, const char* arch, const char* fam, uint64_t gib, int cus, bool igpu) {
        DeviceInfo d;
        d.have_hip = true;
        d.ordinal = ord;
        d.gcn_arch = arch;
        d.family = fam;
        d.vram_total = gib << 30;
        d.cus = cus;
        d.integrated = igpu;
        d.can_map_host_memory = true;
        return d;
    };

    // 1. AM5 desktop: gfx1036 iGPU at ordinal 0 + discrete RX 7900 XTX at ordinal 1 -> picks 1
    {
        std::vector<DeviceInfo> devs = {
            mk(0, "gfx1036", "gfx10", 2, 2, true),
            mk(1, "gfx1100", "gfx11", 24, 96, false),
        };
        ember_test::expect_true(!devs[0].is_rdna3_plus(), "gfx1036 rejected");
        ember_test::expect_true(devs[1].is_rdna3_plus(), "gfx1100 accepted");
        ember_test::expect_eq(pick_best_rdna3_device(devs), 1, "skips gfx1036 iGPU");
    }

    // 2. Strix Halo APU (gfx1151, 96 GiB unified) alone -> picks 0
    {
        std::vector<DeviceInfo> devs = {
            mk(0, "gfx1151", "gfx11", 96, 40, true),
        };
        ember_test::expect_true(devs[0].is_rdna3_plus(), "gfx1151 accepted");
        ember_test::expect_eq(pick_best_rdna3_device(devs), 0, "picks Strix Halo APU");
    }

    // 3. Strix Halo 96 GiB APU + small 8 GiB dGPU -> picks 96 GiB APU;
    //    small 16 GiB APU + 24 GiB dGPU -> picks 24 GiB dGPU
    {
        std::vector<DeviceInfo> devs = {
            mk(0, "gfx1151", "gfx11", 96, 40, true),
            mk(1, "gfx1102", "gfx11", 8, 32, false),
        };
        ember_test::expect_eq(pick_best_rdna3_device(devs), 0, "96 GiB APU beats 8 GiB dGPU");

        devs[0].vram_total = 16ull << 30;
        devs[1].vram_total = 24ull << 30;
        ember_test::expect_eq(pick_best_rdna3_device(devs), 1, "24 GiB dGPU beats 16 GiB APU");

        // Equal memory: discrete wins over integrated
        devs[0].vram_total = 16ull << 30;
        devs[1].vram_total = 16ull << 30;
        ember_test::expect_eq(pick_best_rdna3_device(devs), 1, "dGPU wins equal-memory tie");
    }

    // 4. Multi-dGPU RDNA3 + RDNA4: larger VRAM wins; equal VRAM -> more CUs wins
    {
        std::vector<DeviceInfo> devs = {
            mk(0, "gfx1201", "gfx12", 16, 64, false),
            mk(1, "gfx1100", "gfx11", 24, 96, false),
        };
        ember_test::expect_true(devs[0].is_rdna3_plus(), "gfx1201 accepted");
        ember_test::expect_eq(pick_best_rdna3_device(devs), 1, "24 GiB beats 16 GiB");

        devs[1].vram_total = 16ull << 30;
        devs[0].cus = 64;
        devs[1].cus = 48;
        ember_test::expect_eq(pick_best_rdna3_device(devs), 0, "higher CUs breaks VRAM tie");
    }

    // 5. No RDNA3+ devices -> returns -1
    {
        std::vector<DeviceInfo> devs = {
            mk(0, "gfx1036", "gfx10", 2, 2, true),
            mk(1, "gfx90a", "gfx90", 64, 104, false),
        };
        ember_test::expect_eq(pick_best_rdna3_device(devs), -1, "non-RDNA3 returns -1");
    }
}

} // namespace

int main() { return ember_test::run_all(); }
