// Phase 3 anonymous cold-expert host store unit test (Brief C2, tests/phase03/).
//
// Standalone main() (via ../cpu/harness.h, like tests/phase02/
// test_host_pool.cpp) for the quant-agnostic Phase 3 cold store in
// Anonymous host cold-expert store and host memory budget contract:
//
//   ExpertCache::init      (GGUF: LayerExpertMeta + cpu::HostExpert)
//   ExpertCache::init_fitq (FITQ: LayerFitqExpertMeta + cpu::FitqCpuExpert)
//     ..., host_budget_bytes, host_kv_reserved_bytes, host_cold_anon)
//   plan().cold_host_store_bytes / cold_store_anon / host_budget_bytes /
//   host_kv_reserved_bytes / host_cold_budget_bytes
//   host_experts(il) / host_fitq_experts(il) / fitq_meta(il) / meta(il)
//   report() host_store line (cold_store=, cold_host=, host_budget=,
//   host_kv=, mlock=)
//
// Backend: Device::open_null() (vram_usage == 0), so every expert is
// cold (asserted via plan_.resident_experts == 0) and no kernel ever
// runs. The SAME assertion battery runs for both container families:
// anon store allocated, store bytes exact, every cold pointer repointed
// with byte-identical contents, FITQ shared gu_in_signs untouched,
// GGUF dev_side_* untouched, release()/re-init, too-small host budget
// throws with the byte counts, host_cold_anon=false keeps the original
// pointers (legacy mmap behaviour).
//
// NOT registered in CMake (per brief/contract SS3); the integrator
// wires it manually (see the compile note at the bottom). Compiling
// against a tree without the SS1 signatures above fails to compile —
// that failure is the contract check on agent A.
//
// Assumptions the contract leaves implicit — each asserted here and
// flagged below; if A chose different semantics these are the
// assertions to revisit (report, don't silently weaken):
//   S1. "All cold via VRAM budget 0": vram_cap_gib=0.0 means UNCAPPED
//       in this engine, so the all-cold fixture actually relies on the
//       null device reporting free VRAM == 0 (budget 0 after reserve).
//       resident_experts==0 / cold_experts==4 are asserted first, so a
//       tree where the null device reports nonzero VRAM fails loudly
//       here instead of silently testing the resident path.
//   S2. GGUF store bytes per expert == align64(gate+up+down+side bytes)
//       (SS1 "(64-byte aligned per expert)"), components packed
//       sequentially gate,up,down,side_gate,side_up,side_down with no
//       per-component padding; each expert block is 64-byte aligned.
//       Side sizes are derived from side_stride_* * sizeof(float) even
//       for experts whose side pointer is null (fixture: none null).
//   S3. FITQ store bytes == sum of Entry::packed_bytes, components at
//       the Entry offsets (gu_data at 0), Entry offsets preserved.
//   S4. Only components with bytes > 0 (and a non-null source) are
//       repointed; the fixture gives EVERY component bytes > 0. The
//       rot==1 zero-byte/null-signs case is contract-silent and is
//       deliberately NOT pinned here (gap G3 below).
//   S5. FITQ host views (FitqCpuExpert.gate_up/down) are repointed to
//       the same addresses as the Entry fields; the shared layer
//       gu_in_signs (meta field AND gate_up.in_signs view) is never
//       repointed or written.
//   S6. The budget throw message names the needed bytes, the allowance
//       bytes, and host_budget=/host KV= (SS1 example wording); this
//       test asserts those substrings, so a rewording fails here first.
//   S7. A throw during init leaves the cache release()-able and
//       re-initialisable on the same object (init() calls release()
//       first). release() itself is idempotent (double release ok).
//   S8. Legacy (host_cold_anon=false): budget check gated off (a 1-byte
//       budget must NOT throw), pointers untouched, cold_store_anon
//       false, report shows cold_store=mmap. cold_host_store_bytes in
//       legacy mode is NOT asserted (contract ambiguous: counted size
//       vs 0; gap G2).
//   S9. Auto budget (host_budget_bytes==0): resolved total ==
//       MemAvailable - 4 GiB (saturating at 0, no 32 GiB cap), cold
//       allowance == total - host_kv (saturating). Exact value is
//       MemAvailable-dependent, so invariants against
//       plan().host_mem_avail_bytes are asserted; the throw branch
//       (auto allowance < tiny cold set) needs MemAvailable < ~4 GiB +
//       cold set and is taken only when the pre-read of /proc/meminfo
//       says so (512 MiB race margin).
//  S10. report() pinned by substrings only (cold_store=anon|mmap,
//       cold_host=, host_budget=, host_kv=, mlock=); mlock is OFF by
//       default (opt-in via EMBER_MLOCK_COLD=1).
//
// Contract gaps found while writing (for A/integrator):
//   G1. (Resolved during writing) The GGUF signature/copy landed after
//       the first read of expert_cache.*; this test targets the landed
//       SS1 API. If either format's copy is absent, that format's
//       cases fail (pointers unchanged) — by design, not weakened.
//   G2. plan_.cold_host_store_bytes with host_cold_anon=false:
//       SS1 defines it as "sum of the copied bytes"; with no copy the
//       value is ambiguous (0 vs would-be size). Not asserted (S8).
//   G3. FITQ zero-byte components (rot==1 null signs, bytes==0):
//       repoint-or-not is unspecified; fixture avoids the case (S4).
//   G4. GGUF null side pointer with nonzero meta stride: bytes are
//       counted in the store (per gguf_cold_expert_store_bytes) but
//       nothing is copied/repointed. Fixture has no null sides; the
//       counting half is pinned only through S2's formula.
//   G5. mlock success is environment-dependent (RLIMIT_MEMLOCK);
//       only the report token is pinned (S10).
//   G6. warm_cold_experts=true with the anon store (SS1 "must not
//       touch the dropped source") has no observable unit-level
//       effect on the null device; covered only indirectly by the
//       probe (phase03_probe.py). Not asserted here.

#include "ember/cpu_moe.h"
#include "ember/cpu_moe_fitq.h"
#include "ember/expert_cache.h"
#include "ember/fitq.h"
#include "ember/gguf.h"
#include "ember/model_spec.h"
#include "ember/runtime.h"

#include "../cpu/harness.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace {

using ember::GgmlType;
using ember::ModelSpec;
using ember::detail::ExpertCache;
using ember::detail::LayerExpertMeta;
using ember::detail::LayerFitqExpertMeta;

constexpr uint32_t kLayers = 2;
constexpr uint32_t kExperts = 2;
constexpr uint64_t kGiB = 1ull << 30;

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

constexpr uint64_t align_up(uint64_t n, uint64_t a) {
    return (n + a - 1) & ~(a - 1);
}

// Deterministic byte pattern (LCG): distinct per (seed) so a swapped
// component/expert/layer is caught by memcmp.
std::vector<uint8_t> pattern_bytes(uint32_t seed, uint64_t n) {
    std::vector<uint8_t> v(static_cast<size_t>(n));
    uint32_t s = seed * 2654435761u + 12345u;
    for (uint64_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        v[size_t(i)] = uint8_t(s >> 24);
    }
    return v;
}

std::vector<float> pattern_floats(uint32_t seed, uint64_t n) {
    std::vector<float> v(static_cast<size_t>(n));
    for (uint64_t i = 0; i < n; ++i) {
        v[size_t(i)] = float(int32_t(seed * 1315423911u +
                                     uint32_t((i + 1) * 2654435761ull >> 8))) *
                       0.001f + float(i) + 1.0f;
    }
    return v;
}

void expect_bytes_eq(const void* got, const void* want, uint64_t n,
                     const char* what) {
    ember_test::expect_true(got != nullptr && want != nullptr, what);
    if (!got || !want) return;
    if (std::memcmp(got, want, size_t(n)) == 0) return;
    const auto* g = static_cast<const uint8_t*>(got);
    const auto* w = static_cast<const uint8_t*>(want);
    uint64_t at = 0;
    while (at < n && g[at] == w[at]) ++at;
    char msg[256];
    std::snprintf(msg, sizeof(msg), "%s: first byte diff at %llu/%llu",
                  what, (unsigned long long)at, (unsigned long long)n);
    ember_test::fail(msg);
}

void expect_ptr_changed(const void* now, const void* orig, const char* what) {
    ember_test::expect_true(now != nullptr, what);
    ember_test::expect_true(now != orig, what);
}
void expect_ptr_same(const void* now, const void* orig, const char* what) {
    ember_test::expect_true(now != nullptr, what);
    ember_test::expect_true(now == orig, what);
}
uint64_t ptr_off(const void* p, const void* base) {
    return uint64_t(reinterpret_cast<uintptr_t>(p) -
                    reinterpret_cast<uintptr_t>(base));
}

void expect_report(const ExpertCache& cache, const char* anon_token,
                   const char* what) {
    const std::string r = cache.report();
    ember_test::expect_true(r.find("cold_store=") != std::string::npos, what);
    ember_test::expect_true(r.find(anon_token) != std::string::npos, what);
    ember_test::expect_true(r.find("cold_host=") != std::string::npos, what);
    ember_test::expect_true(r.find("host_budget=") != std::string::npos, what);
    ember_test::expect_true(r.find("host_kv=") != std::string::npos, what);
    ember_test::expect_true(r.find("mlock=") != std::string::npos, what);
}

ModelSpec spec_tiny() {
    ModelSpec s;
    s.arch = "qwen4exp";
    s.n_layers = kLayers;
    s.layers = {ember::LayerKind::Gdn, ember::LayerKind::Gdn};
    s.hidden = 32;
    s.vocab = 8;
    s.ctx_train = 1048576;
    s.n_experts = kExperts;
    s.n_experts_used = 2;
    s.f_expert = 32;
    s.f_shared = 32;
    return s;
}

uint64_t read_mem_available_test() {
    std::ifstream in("/proc/meminfo");
    if (!in) return 0;
    std::string key;
    uint64_t kb = 0;
    std::string unit;
    while (in >> key >> kb >> unit) {
        if (key == "MemAvailable:") return kb * 1024ull;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// GGUF-like fixture: 2 layers x 2 experts, all sizes > 0, side arrays
// present with DISTINCT strides per component (swap detection), meta
// types differ per layer (NVFP4 vs Q8_0: the copy is byte-level).
// ---------------------------------------------------------------------------

constexpr uint64_t kGGate = 128, kGUp = 192, kGDown = 256;
constexpr uint32_t kSg = 4, kSu = 8, kSd = 16; // floats per expert
constexpr uint64_t gguf_store_per_expert() {
    return align_up(kGGate + kGUp + kGDown +
                        (uint64_t(kSg) + kSu + kSd) * sizeof(float),
                    64);
}
constexpr uint64_t kGgufColdBytes = uint64_t(kLayers) * kExperts *
                                    gguf_store_per_expert();

struct GgufFixture {
    ModelSpec spec;
    ember::GgufFile gguf; // default-empty: hybrid path never reads it (S1)
    std::vector<LayerExpertMeta> metas;
    std::vector<std::vector<ember::cpu::HostExpert>> hosts;

    // Owning source storage (the "mmap" the cache copies from).
    std::vector<std::vector<std::vector<uint8_t>>> gate, up, down;
    std::vector<std::vector<std::vector<float>>> side_g, side_u, side_d;
    std::vector<std::vector<float>> dev_side_g, dev_side_u, dev_side_d;
    std::vector<std::vector<uint8_t>> shared_bytes;
    // Independent snapshots (post-init memcmp targets; also proves the
    // source buffers themselves were not written through).
    std::vector<std::vector<std::vector<uint8_t>>> snap_gate, snap_up,
        snap_down;
    std::vector<std::vector<std::vector<float>>> snap_sg, snap_su, snap_sd;

    struct Orig {
        const uint8_t *gate, *up, *down;
        const float *sg, *su, *sd;
    };
    std::vector<std::vector<Orig>> orig;
    std::vector<const float*> orig_dev_sg, orig_dev_su, orig_dev_sd;
    std::vector<const uint8_t*> orig_shared_gate;
};

std::unique_ptr<GgufFixture> make_gguf_fixture() {
    auto f = std::make_unique<GgufFixture>();
    f->spec = spec_tiny();
    f->metas.resize(kLayers);
    f->hosts.assign(kLayers, std::vector<ember::cpu::HostExpert>(kExperts));
    f->gate.assign(kLayers, std::vector<std::vector<uint8_t>>(kExperts));
    f->up.assign(kLayers, std::vector<std::vector<uint8_t>>(kExperts));
    f->down.assign(kLayers, std::vector<std::vector<uint8_t>>(kExperts));
    f->side_g.assign(kLayers, std::vector<std::vector<float>>(kExperts));
    f->side_u.assign(kLayers, std::vector<std::vector<float>>(kExperts));
    f->side_d.assign(kLayers, std::vector<std::vector<float>>(kExperts));
    f->dev_side_g.assign(kLayers, pattern_floats(9001, uint64_t(kExperts) * kSg));
    f->dev_side_u.assign(kLayers, pattern_floats(9002, uint64_t(kExperts) * kSu));
    f->dev_side_d.assign(kLayers, pattern_floats(9003, uint64_t(kExperts) * kSd));
    f->shared_bytes.assign(kLayers, pattern_bytes(9100, 64));
    f->orig.assign(kLayers, std::vector<GgufFixture::Orig>(kExperts));

    for (uint32_t il = 0; il < kLayers; ++il) {
        LayerExpertMeta& m = f->metas[il];
        // Quant-agnostic pin: different declared types per layer, same
        // byte-level copy expected for both.
        m.gu_type = il == 0 ? GgmlType::NVFP4 : GgmlType::Q8_0;
        m.down_type = il == 0 ? GgmlType::NVFP4 : GgmlType::Q8_0;
        m.gate_bytes = kGGate;
        m.up_bytes = kGUp;
        m.down_bytes = kGDown;
        m.up_off = align_up(kGGate, 256);
        m.down_off = m.up_off + align_up(kGUp, 256);
        m.slot_bytes = m.down_off + align_up(kGDown, 256);
        m.side_stride_gate = kSg;
        m.side_stride_up = kSu;
        m.side_stride_down = kSd;
        m.dev_side_gate = f->dev_side_g[il].data();
        m.dev_side_up = f->dev_side_u[il].data();
        m.dev_side_down = f->dev_side_d[il].data();
        m.shared_slot.gate = f->shared_bytes[il].data();
        m.shared_slot.up = f->shared_bytes[il].data() + 16;
        m.shared_slot.down = f->shared_bytes[il].data() + 32;
        m.shared_slot.side_gate = f->dev_side_g[il].data();
        m.shared_slot.side_up = f->dev_side_u[il].data();
        m.shared_slot.side_down = f->dev_side_d[il].data();
        f->orig_dev_sg.push_back(m.dev_side_gate);
        f->orig_dev_su.push_back(m.dev_side_up);
        f->orig_dev_sd.push_back(m.dev_side_down);
        f->orig_shared_gate.push_back(m.shared_slot.gate);

        for (uint32_t e = 0; e < kExperts; ++e) {
            const uint32_t seed = 1000 + il * 100 + e;
            f->gate[il][e] = pattern_bytes(seed + 1, kGGate);
            f->up[il][e] = pattern_bytes(seed + 2, kGUp);
            f->down[il][e] = pattern_bytes(seed + 3, kGDown);
            f->side_g[il][e] = pattern_floats(seed + 4, kSg);
            f->side_u[il][e] = pattern_floats(seed + 5, kSu);
            f->side_d[il][e] = pattern_floats(seed + 6, kSd);
            auto& h = f->hosts[il][e];
            h.gate = f->gate[il][e].data();
            h.up = f->up[il][e].data();
            h.down = f->down[il][e].data();
            h.side_gate = f->side_g[il][e].data();
            h.side_up = f->side_u[il][e].data();
            h.side_down = f->side_d[il][e].data();
            f->orig[il][e] = {h.gate, h.up, h.down,
                              h.side_gate, h.side_up, h.side_down};
        }
    }
    f->snap_gate = f->gate;
    f->snap_up = f->up;
    f->snap_down = f->down;
    f->snap_sg = f->side_g;
    f->snap_su = f->side_u;
    f->snap_sd = f->side_d;
    return f;
}

void call_gguf_init(ExpertCache& cache, ember::rt::Device& dev,
                   const GgufFixture& f, uint64_t host_budget,
                   uint64_t host_kv, bool anon,
                   uint64_t pre_kv_mem_avail = 0,
                   uint64_t vram_reserve_mib = 0) {
    cache.init(dev, f.gguf, f.spec, f.metas, f.hosts,
               /*vram_cap_gib=*/0.0, vram_reserve_mib,
               /*prefill_headroom=*/0, /*profile_path=*/"",
               /*online_lfu=*/true, /*warm_cold=*/false,
               host_budget, host_kv, anon, pre_kv_mem_avail);
}

// ---------------------------------------------------------------------------
// FITQ-like fixture: 2x2, loader-style Entry layout (engine_weights.cpp:
// align256 data offsets, align16 small components, packed align256),
// DISTINCT packed sizes per expert, every component non-empty (S4).
// ---------------------------------------------------------------------------

struct FitqComps {
    std::vector<uint8_t> gu_data, dn_data, gu_srow, dn_srow, gu_os, dn_os,
        dn_is;
};

struct FitqFixture {
    ModelSpec spec;
    std::vector<LayerFitqExpertMeta> metas;
    std::vector<std::vector<ember::cpu::FitqCpuExpert>> hosts;
    std::vector<std::vector<FitqComps>> src;   // owning "mmap" storage
    std::vector<std::vector<FitqComps>> snap;  // independent copies
    std::vector<std::vector<uint32_t>> shared_signs;        // per layer
    std::vector<std::vector<uint32_t>> shared_signs_snap;
    uint64_t expected_cold_bytes = 0;

    struct Orig {
        const void *gu_data, *dn_data;
        const uint16_t *gu_srow, *dn_srow;
        const uint32_t *gu_os, *dn_os, *dn_is;
        const uint32_t* shared_in; // gate_up.in_signs view
    };
    std::vector<std::vector<Orig>> orig;
};

std::unique_ptr<FitqFixture> make_fitq_fixture() {
    auto f = std::make_unique<FitqFixture>();
    f->spec = spec_tiny();
    f->metas.resize(kLayers);
    f->hosts.assign(kLayers,
                    std::vector<ember::cpu::FitqCpuExpert>(kExperts));
    f->src.assign(kLayers, std::vector<FitqComps>(kExperts));
    f->orig.assign(kLayers, std::vector<FitqFixture::Orig>(kExperts));

    for (uint32_t il = 0; il < kLayers; ++il) {
        f->shared_signs.push_back({0xA5A50000u + il * 0x1111u,
                                   0x5A5A0000u + il * 0x2222u, 1u, 2u, 3u,
                                   0xFFFFFFFFu, 0u, 7u});
        LayerFitqExpertMeta& meta = f->metas[il];
        meta.gu_in_signs = f->shared_signs[il].data();
        meta.gu_rot_in = 1;
        meta.experts.resize(kExperts);

        for (uint32_t e = 0; e < kExperts; ++e) {
            const uint32_t seed = 5000 + il * 100 + e;
            FitqComps& c = f->src[il][e];
            c.gu_data = pattern_bytes(seed + 1, 300 + 40 * il + 90 * e);
            c.dn_data = pattern_bytes(seed + 2, 210 + 11 * il + 30 * e);
            c.gu_srow = pattern_bytes(seed + 3, (32 + 4 * e) * 2);
            c.dn_srow = pattern_bytes(seed + 4, (24 + 2 * il) * 2);
            c.gu_os = pattern_bytes(seed + 5, (8 + 2 * e) * 4);
            c.dn_os = pattern_bytes(seed + 6, (12 + il) * 4);
            c.dn_is = pattern_bytes(seed + 7, (6 + e) * 4);

            auto& en = meta.experts[e];
            en.gu_data = c.gu_data.data();
            en.gu_data_bytes = c.gu_data.size();
            en.gu_s_row = reinterpret_cast<const uint16_t*>(c.gu_srow.data());
            en.gu_s_row_bytes = c.gu_srow.size();
            en.gu_out_signs =
                reinterpret_cast<const uint32_t*>(c.gu_os.data());
            en.gu_out_signs_bytes = c.gu_os.size();
            en.gu_unit = 1.0f;
            en.gu_code = uint8_t(il == 0 ? ember::fitq::kT4
                                         : ember::fitq::kPlain8);
            en.gu_rot_out = 1;
            en.dn_data = c.dn_data.data();
            en.dn_data_bytes = c.dn_data.size();
            en.dn_s_row = reinterpret_cast<const uint16_t*>(c.dn_srow.data());
            en.dn_s_row_bytes = c.dn_srow.size();
            en.dn_out_signs =
                reinterpret_cast<const uint32_t*>(c.dn_os.data());
            en.dn_out_signs_bytes = c.dn_os.size();
            en.dn_in_signs =
                reinterpret_cast<const uint32_t*>(c.dn_is.data());
            en.dn_in_signs_bytes = c.dn_is.size();
            en.dn_unit = 1.0f;
            en.dn_code = uint8_t(il == 0 ? ember::fitq::kPlain8
                                         : ember::fitq::kT5);
            en.dn_rot_in = 1;
            en.dn_rot_out = 1;
            // Loader layout (engine_weights.cpp).
            uint64_t off = align_up(en.gu_data_bytes, 256);
            en.dn_data_off = off; off += align_up(en.dn_data_bytes, 256);
            en.gu_srow_off = off; off += align_up(en.gu_s_row_bytes, 16);
            en.dn_srow_off = off; off += align_up(en.dn_s_row_bytes, 16);
            en.gu_os_off = off; off += align_up(en.gu_out_signs_bytes, 16);
            en.dn_os_off = off; off += align_up(en.dn_out_signs_bytes, 16);
            en.dn_is_off = off; off += align_up(en.dn_in_signs_bytes, 16);
            en.packed_bytes = align_up(off, 256);
            en.need_granules = 1;
            meta.total_expert_bytes += en.packed_bytes;
            meta.max_expert_bytes =
                std::max(meta.max_expert_bytes, en.packed_bytes);
            f->expected_cold_bytes += en.packed_bytes;

            auto& ce = f->hosts[il][e];
            ce.gate_up.code = en.gu_code;
            ce.gate_up.data = en.gu_data;
            ce.gate_up.s_row = en.gu_s_row;
            ce.gate_up.out_signs = en.gu_out_signs;
            ce.gate_up.in_signs = meta.gu_in_signs; // shared (S5)
            ce.gate_up.unit = 1.0f;
            ce.gate_up.N = 2 * f->spec.f_expert;
            ce.gate_up.K = f->spec.hidden;
            ce.down.code = en.dn_code;
            ce.down.data = en.dn_data;
            ce.down.s_row = en.dn_s_row;
            ce.down.out_signs = en.dn_out_signs;
            ce.down.in_signs = en.dn_in_signs;
            ce.down.unit = 1.0f;
            ce.down.N = f->spec.hidden;
            ce.down.K = f->spec.f_expert;

            f->orig[il][e] = {en.gu_data, en.dn_data, en.gu_s_row,
                              en.dn_s_row, en.gu_out_signs, en.dn_out_signs,
                              en.dn_in_signs, meta.gu_in_signs};
        }
    }
    f->snap = f->src;
    f->shared_signs_snap = f->shared_signs;
    return f;
}

void call_fitq_init(ExpertCache& cache, ember::rt::Device& dev,
                    const FitqFixture& f, uint64_t host_budget,
                    uint64_t host_kv, bool anon,
                    uint64_t pre_kv_mem_avail = 0,
                    uint64_t vram_reserve_mib = 0) {
    cache.init_fitq(dev, f.spec, f.metas, f.hosts,
                    /*vram_cap_gib=*/0.0, vram_reserve_mib,
                    /*prefill_headroom=*/0, /*profile_path=*/"",
                    /*online_lfu=*/true, /*warm_cold=*/false,
                    host_budget, host_kv, anon, pre_kv_mem_avail);
}

void expect_all_cold(const ExpertCache& cache) {
    ember_test::expect_true(!cache.plan().all_resident,
                            "hybrid: not all resident (S1)");
    ember_test::expect_eq(cache.plan().resident_experts, uint64_t(0),
                          "all cold: 0 resident (S1)");
    ember_test::expect_eq(cache.plan().cold_experts,
                          uint64_t(kLayers) * kExperts, "all cold: 4 cold");
    for (uint32_t il = 0; il < kLayers; ++il) {
        const uint8_t* mask = cache.resident_mask(il);
        ember_test::expect_true(mask != nullptr, "resident_mask present");
        for (uint32_t e = 0; e < kExperts; ++e) {
            ember_test::expect_eq(mask[e], uint64_t(0), "resident_mask 0");
        }
    }
}

} // namespace

// ---------------------------------------------------------------------------
// GGUF anon path (SS1 byte-level copy incl. side arrays)
// ---------------------------------------------------------------------------
EMBER_TEST(gguf_anon_cold_store_repoints_and_copies) {
    auto dev = ember::rt::Device::open_null();
    auto f = make_gguf_fixture();
    ExpertCache cache;
    constexpr uint64_t kTotal = 1ull << 30;
    constexpr uint64_t kKv = 256ull << 20;
    call_gguf_init(cache, *dev, *f, kTotal, kKv, /*anon=*/true);

    expect_all_cold(cache);
    ember_test::expect_true(cache.plan().cold_store_anon, "GGUF: anon store");
    ember_test::expect_eq(cache.plan().cold_host_store_bytes, kGgufColdBytes,
                          "GGUF: cold_host_store_bytes == 4*align64(sum)");
    ember_test::expect_eq(cache.plan().host_budget_bytes, kTotal,
                          "GGUF: plan host_budget == passed total");
    ember_test::expect_eq(cache.plan().host_kv_reserved_bytes, kKv,
                          "GGUF: plan host_kv_reserved");
    ember_test::expect_eq(cache.plan().host_cold_budget_bytes, kTotal - kKv,
                          "GGUF: cold allowance == total - KV");
    expect_report(cache, "cold_store=anon", "GGUF: report anon line");

    const void* gates[kLayers][kExperts];
    for (uint32_t il = 0; il < kLayers; ++il) {
        // dev_side_* and VRAM meta offsets untouched (SS1).
        expect_ptr_same(cache.meta(il).dev_side_gate,
                                    f->orig_dev_sg[il], "GGUF: dev_side_gate");
        expect_ptr_same(cache.meta(il).dev_side_up,
                                    f->orig_dev_su[il], "GGUF: dev_side_up");
        expect_ptr_same(cache.meta(il).dev_side_down,
                                    f->orig_dev_sd[il], "GGUF: dev_side_down");
        ember_test::expect_eq(cache.meta(il).gate_bytes, kGGate, "meta gate");
        ember_test::expect_eq(cache.meta(il).up_off,
                              align_up(kGGate, 256), "meta up_off unchanged");
        ember_test::expect_eq(cache.meta(il).down_off,
                              align_up(kGGate, 256) + align_up(kGUp, 256),
                              "meta down_off unchanged");
        expect_ptr_same(cache.host_slot_entry(il, kExperts).gate,
                                    f->orig_shared_gate[il],
                                    "GGUF: shared slot entry preserved");

        for (uint32_t e = 0; e < kExperts; ++e) {
            const auto& h = cache.host_experts(il)[e];
            const auto& o = f->orig[il][e];
            expect_ptr_changed(h.gate, o.gate, "GGUF: gate repointed");
            expect_ptr_changed(h.up, o.up, "GGUF: up repointed");
            expect_ptr_changed(h.down, o.down, "GGUF: down repointed");
            expect_ptr_changed(h.side_gate, o.sg, "GGUF: side_gate repointed");
            expect_ptr_changed(h.side_up, o.su, "GGUF: side_up repointed");
            expect_ptr_changed(h.side_down, o.sd, "GGUF: side_down repointed");
            expect_bytes_eq(h.gate, f->snap_gate[il][e].data(), kGGate,
                            "GGUF: gate bytes equal");
            expect_bytes_eq(h.up, f->snap_up[il][e].data(), kGUp,
                            "GGUF: up bytes equal");
            expect_bytes_eq(h.down, f->snap_down[il][e].data(), kGDown,
                            "GGUF: down bytes equal");
            expect_bytes_eq(h.side_gate, f->snap_sg[il][e].data(),
                            uint64_t(kSg) * sizeof(float),
                            "GGUF: side_gate bytes equal");
            expect_bytes_eq(h.side_up, f->snap_su[il][e].data(),
                            uint64_t(kSu) * sizeof(float),
                            "GGUF: side_up bytes equal");
            expect_bytes_eq(h.side_down, f->snap_sd[il][e].data(),
                            uint64_t(kSd) * sizeof(float),
                            "GGUF: side_down bytes equal");
            // Sequential per-expert layout (S2): gate,up,down,side_gate,
            // side_up,side_down back-to-back; block 64-aligned (SS1).
            ember_test::expect_eq(ptr_off(h.up, h.gate), kGGate,
                                  "GGUF: up == gate+gate_bytes");
            ember_test::expect_eq(ptr_off(h.down, h.gate), kGGate + kGUp,
                                  "GGUF: down sequential");
            ember_test::expect_eq(ptr_off(h.side_gate, h.gate),
                                  kGGate + kGUp + kGDown,
                                  "GGUF: side_gate sequential");
            ember_test::expect_eq(ptr_off(h.side_up, h.gate),
                                  kGGate + kGUp + kGDown +
                                      uint64_t(kSg) * sizeof(float),
                                  "GGUF: side_up sequential");
            ember_test::expect_eq(ptr_off(h.side_down, h.gate),
                                  kGGate + kGUp + kGDown +
                                      (uint64_t(kSg) + kSu) * sizeof(float),
                                  "GGUF: side_down sequential");
            ember_test::expect_eq(
                reinterpret_cast<uintptr_t>(h.gate) % 64, uint64_t(0),
                "GGUF: expert block 64-aligned (SS1/S2)");
            gates[il][e] = h.gate;
        }
    }
    // No aliasing between experts: all four blocks distinct.
    for (uint32_t a = 0; a < kLayers * kExperts; ++a) {
        for (uint32_t b = a + 1; b < kLayers * kExperts; ++b) {
            ember_test::expect_true(
                gates[a / kExperts][a % kExperts] !=
                    gates[b / kExperts][b % kExperts],
                "GGUF: expert blocks do not alias");
        }
    }
    cache.release();
}

// ---------------------------------------------------------------------------
// FITQ anon path (SS1 Entry-offset copy; shared gu_in_signs untouched)
// ---------------------------------------------------------------------------
EMBER_TEST(fitq_anon_cold_store_repoints_and_copies) {
    auto dev = ember::rt::Device::open_null();
    auto f = make_fitq_fixture();
    ExpertCache cache;
    constexpr uint64_t kTotal = 2ull << 30;
    constexpr uint64_t kKv = 512ull << 20;
    call_fitq_init(cache, *dev, *f, kTotal, kKv, /*anon=*/true);

    expect_all_cold(cache);
    ember_test::expect_true(cache.plan().cold_store_anon, "FITQ: anon store");
    ember_test::expect_eq(cache.plan().cold_host_store_bytes,
                          f->expected_cold_bytes,
                          "FITQ: cold_host_store_bytes == sum packed_bytes");
    ember_test::expect_eq(cache.plan().host_budget_bytes, kTotal,
                          "FITQ: plan host_budget == passed total");
    ember_test::expect_eq(cache.plan().host_cold_budget_bytes, kTotal - kKv,
                          "FITQ: cold allowance == total - KV");
    expect_report(cache, "cold_store=anon", "FITQ: report anon line");

    const void* bases[kLayers][kExperts];
    for (uint32_t il = 0; il < kLayers; ++il) {
        // Shared layer input signs: pointer AND contents untouched (S5).
        expect_ptr_same(cache.fitq_meta(il).gu_in_signs,
                                    f->shared_signs[il].data(),
                                    "FITQ: meta gu_in_signs untouched");
        ember_test::expect_true(
            std::memcmp(f->shared_signs[il].data(),
                        f->shared_signs_snap[il].data(),
                        f->shared_signs[il].size() * sizeof(uint32_t)) == 0,
            "FITQ: shared gu_in_signs contents untouched");

        for (uint32_t e = 0; e < kExperts; ++e) {
            const auto& en = cache.fitq_meta(il).experts[e];
            const auto& ce = cache.host_fitq_experts(il)[e];
            const auto& o = f->orig[il][e];
            const auto& s = f->snap[il][e];
            expect_ptr_changed(en.gu_data, o.gu_data, "FITQ: gu_data moved");
            expect_ptr_changed(en.dn_data, o.dn_data, "FITQ: dn_data moved");
            expect_ptr_changed(en.gu_s_row, o.gu_srow, "FITQ: gu_s_row moved");
            expect_ptr_changed(en.dn_s_row, o.dn_srow, "FITQ: dn_s_row moved");
            expect_ptr_changed(en.gu_out_signs, o.gu_os, "FITQ: gu_os moved");
            expect_ptr_changed(en.dn_out_signs, o.dn_os, "FITQ: dn_os moved");
            expect_ptr_changed(en.dn_in_signs, o.dn_is, "FITQ: dn_is moved");
            expect_bytes_eq(en.gu_data, s.gu_data.data(), s.gu_data.size(),
                            "FITQ: gu_data bytes equal");
            expect_bytes_eq(en.dn_data, s.dn_data.data(), s.dn_data.size(),
                            "FITQ: dn_data bytes equal");
            expect_bytes_eq(en.gu_s_row, s.gu_srow.data(), s.gu_srow.size(),
                            "FITQ: gu_s_row bytes equal");
            expect_bytes_eq(en.dn_s_row, s.dn_srow.data(), s.dn_srow.size(),
                            "FITQ: dn_s_row bytes equal");
            expect_bytes_eq(en.gu_out_signs, s.gu_os.data(), s.gu_os.size(),
                            "FITQ: gu_os bytes equal");
            expect_bytes_eq(en.dn_out_signs, s.dn_os.data(), s.dn_os.size(),
                            "FITQ: dn_os bytes equal");
            expect_bytes_eq(en.dn_in_signs, s.dn_is.data(), s.dn_is.size(),
                            "FITQ: dn_is bytes equal (per-expert in-signs)");
            // Entry offsets preserved; components at those offsets (S3).
            ember_test::expect_eq(ptr_off(en.dn_data, en.gu_data),
                                  en.dn_data_off, "FITQ: dn_data_off intact");
            ember_test::expect_eq(ptr_off(en.gu_s_row, en.gu_data),
                                  en.gu_srow_off, "FITQ: gu_srow_off intact");
            ember_test::expect_eq(ptr_off(en.dn_s_row, en.gu_data),
                                  en.dn_srow_off, "FITQ: dn_srow_off intact");
            ember_test::expect_eq(ptr_off(en.gu_out_signs, en.gu_data),
                                  en.gu_os_off, "FITQ: gu_os_off intact");
            ember_test::expect_eq(ptr_off(en.dn_out_signs, en.gu_data),
                                  en.dn_os_off, "FITQ: dn_os_off intact");
            ember_test::expect_eq(ptr_off(en.dn_in_signs, en.gu_data),
                                  en.dn_is_off, "FITQ: dn_is_off intact");
            ember_test::expect_eq(
                reinterpret_cast<uintptr_t>(en.gu_data) % 64, uint64_t(0),
                "FITQ: expert base 64-aligned");
            // CPU views synced to Entry pointers (S5); shared in_signs not.
            expect_ptr_same(ce.gate_up.data, en.gu_data,
                                        "FITQ: view gate_up.data == Entry");
            expect_ptr_same(ce.gate_up.s_row, en.gu_s_row,
                                        "FITQ: view gate_up.s_row == Entry");
            expect_ptr_same(ce.gate_up.out_signs, en.gu_out_signs,
                                        "FITQ: view gate_up.out_signs == Entry");
            expect_ptr_same(ce.down.data, en.dn_data,
                                        "FITQ: view down.data == Entry");
            expect_ptr_same(ce.down.s_row, en.dn_s_row,
                                        "FITQ: view down.s_row == Entry");
            expect_ptr_same(ce.down.out_signs, en.dn_out_signs,
                                        "FITQ: view down.out_signs == Entry");
            expect_ptr_same(ce.down.in_signs, en.dn_in_signs,
                                        "FITQ: view down.in_signs == Entry");
            expect_ptr_same(ce.gate_up.in_signs,
                                        f->shared_signs[il].data(),
                                        "FITQ: gate_up.in_signs (shared) moved");
            bases[il][e] = en.gu_data;
        }
    }
    for (uint32_t a = 0; a < kLayers * kExperts; ++a) {
        for (uint32_t b = a + 1; b < kLayers * kExperts; ++b) {
            ember_test::expect_true(
                bases[a / kExperts][a % kExperts] !=
                    bases[b / kExperts][b % kExperts],
                "FITQ: expert blocks do not alias");
        }
    }
    cache.release();
}

// ---------------------------------------------------------------------------
// Too-small host budget throws (with byte counts), then re-init works.
// ---------------------------------------------------------------------------
namespace {

void expect_budget_throw(const std::function<void()>& attempt,
                         uint64_t expected_cold, uint64_t allowance,
                         const char* fmt) {
    bool threw = false;
    std::string msg;
    try {
        attempt();
    } catch (const std::runtime_error& e) {
        threw = true;
        msg = e.what();
    }
    ember_test::expect_true(threw, fmt);
    if (!threw) return;
    ember_test::expect_true(msg.find("cold experts need") !=
                                std::string::npos,
                            "throw: 'cold experts need' (S6)");
    ember_test::expect_true(
        msg.find(std::to_string(expected_cold)) != std::string::npos,
        "throw: message names needed bytes");
    ember_test::expect_true(
        msg.find(std::to_string(allowance)) != std::string::npos,
        "throw: message names allowance bytes");
    ember_test::expect_true(msg.find("host_budget=") != std::string::npos,
                            "throw: message names host_budget");
}

} // namespace

EMBER_TEST(gguf_low_host_budget_throws_then_reinit) {
    auto dev = ember::rt::Device::open_null();
    auto f = make_gguf_fixture();
    ExpertCache cache;
    constexpr uint64_t kKv = 8192;
    // Keep the allowance strictly below the cold set and above zero; the
    // fixture is only a few KiB, so do not subtract a page-sized constant.
    constexpr uint64_t kAllowance = kGgufColdBytes / 2;
    constexpr uint64_t kTotal = kAllowance + kKv;
    expect_budget_throw(
        [&] { call_gguf_init(cache, *dev, *f, kTotal, kKv, true); },
        kGgufColdBytes, kAllowance, "GGUF: low host budget throws");
    cache.release(); // S7: clean release after a failed init
    cache.release(); // idempotent
    // Same object, ample budget: must fully succeed (S7).
    call_gguf_init(cache, *dev, *f, 1ull << 30, 0, true);
    ember_test::expect_true(cache.plan().cold_store_anon,
                            "GGUF: re-init after throw is anon");
    expect_ptr_changed(cache.host_experts(0)[0].gate, f->orig[0][0].gate,
                       "GGUF: re-init gate repointed");
    expect_bytes_eq(cache.host_experts(0)[0].gate,
                    f->snap_gate[0][0].data(), kGGate,
                    "GGUF: re-init gate bytes equal");
    cache.release();
}

EMBER_TEST(fitq_low_host_budget_throws_then_reinit) {
    auto dev = ember::rt::Device::open_null();
    auto f = make_fitq_fixture();
    ExpertCache cache;
    constexpr uint64_t kKv = 8192;
    const uint64_t allowance = f->expected_cold_bytes - 4096;
    const uint64_t total = allowance + kKv;
    expect_budget_throw(
        [&] { call_fitq_init(cache, *dev, *f, total, kKv, true); },
        f->expected_cold_bytes, allowance, "FITQ: low host budget throws");
    cache.release();
    cache.release();
    call_fitq_init(cache, *dev, *f, 1ull << 30, 0, true);
    ember_test::expect_true(cache.plan().cold_store_anon,
                            "FITQ: re-init after throw is anon");
    expect_ptr_changed(cache.fitq_meta(0).experts[0].gu_data,
                       f->orig[0][0].gu_data,
                       "FITQ: re-init gu_data repointed");
    expect_bytes_eq(cache.fitq_meta(0).experts[0].gu_data,
                    f->snap[0][0].gu_data.data(), f->snap[0][0].gu_data.size(),
                    "FITQ: re-init gu_data bytes equal");
    cache.release();
}

// ---------------------------------------------------------------------------
// Legacy: host_cold_anon=false keeps original pointers, budget gated off.
// ---------------------------------------------------------------------------
EMBER_TEST(gguf_legacy_mmap_keeps_pointers) {
    auto dev = ember::rt::Device::open_null();
    auto f = make_gguf_fixture();
    ExpertCache cache;
    // 1-byte budget must NOT throw with anon off (S8).
    call_gguf_init(cache, *dev, *f, /*host_budget=*/1, /*host_kv=*/0,
                   /*anon=*/false);
    expect_all_cold(cache);
    ember_test::expect_true(!cache.plan().cold_store_anon,
                            "GGUF legacy: not anon");
    expect_report(cache, "cold_store=mmap", "GGUF legacy: report mmap line");
    for (uint32_t il = 0; il < kLayers; ++il) {
        for (uint32_t e = 0; e < kExperts; ++e) {
            const auto& h = cache.host_experts(il)[e];
            const auto& o = f->orig[il][e];
            expect_ptr_same(h.gate, o.gate, "GGUF legacy: gate original");
            expect_ptr_same(h.up, o.up, "GGUF legacy: up original");
            expect_ptr_same(h.down, o.down, "GGUF legacy: down original");
            expect_ptr_same(h.side_gate, o.sg, "GGUF legacy: side_g original");
            expect_ptr_same(h.side_up, o.su, "GGUF legacy: side_u original");
            expect_ptr_same(h.side_down, o.sd, "GGUF legacy: side_d original");
        }
    }
    cache.release();
}

EMBER_TEST(fitq_legacy_mmap_keeps_pointers) {
    auto dev = ember::rt::Device::open_null();
    auto f = make_fitq_fixture();
    ExpertCache cache;
    call_fitq_init(cache, *dev, *f, /*host_budget=*/1, /*host_kv=*/0,
                   /*anon=*/false);
    expect_all_cold(cache);
    ember_test::expect_true(!cache.plan().cold_store_anon,
                            "FITQ legacy: not anon");
    expect_report(cache, "cold_store=mmap", "FITQ legacy: report mmap line");
    for (uint32_t il = 0; il < kLayers; ++il) {
        expect_ptr_same(cache.fitq_meta(il).gu_in_signs,
                                    f->shared_signs[il].data(),
                                    "FITQ legacy: gu_in_signs original");
        for (uint32_t e = 0; e < kExperts; ++e) {
            const auto& en = cache.fitq_meta(il).experts[e];
            const auto& ce = cache.host_fitq_experts(il)[e];
            const auto& o = f->orig[il][e];
            expect_ptr_same(en.gu_data, o.gu_data, "FITQ legacy: gu_data orig");
            expect_ptr_same(en.dn_data, o.dn_data, "FITQ legacy: dn_data orig");
            expect_ptr_same(en.gu_s_row, o.gu_srow, "FITQ legacy: gu_s_row orig");
            expect_ptr_same(en.dn_s_row, o.dn_srow, "FITQ legacy: dn_srow orig");
            expect_ptr_same(en.gu_out_signs, o.gu_os, "FITQ legacy: gu_os orig");
            expect_ptr_same(en.dn_out_signs, o.dn_os, "FITQ legacy: dn_os orig");
            expect_ptr_same(en.dn_in_signs, o.dn_is, "FITQ legacy: dn_is orig");
            expect_ptr_same(ce.gate_up.data, o.gu_data, "FITQ legacy: view orig");
            expect_ptr_same(ce.gate_up.in_signs, f->shared_signs[il].data(),
                            "FITQ legacy: shared in_signs orig");
        }
    }
    cache.release();
}

// ---------------------------------------------------------------------------
// release() frees the block; re-init (explicit and implicit) works.
// ---------------------------------------------------------------------------
EMBER_TEST(gguf_release_and_reinit) {
    auto dev = ember::rt::Device::open_null();
    ExpertCache cache;
    {
        auto f1 = make_gguf_fixture();
        call_gguf_init(cache, *dev, *f1, 1ull << 30, 0, true);
        ember_test::expect_true(cache.plan().cold_store_anon,
                                "GGUF reinit: first init anon");
    } // f1 dies; cache pointers into its anon copy do not (by design)
    cache.release(); // frees the anon block (pointers now dangling: unused)
    cache.release(); // idempotent (S7)
    auto f2 = make_gguf_fixture();
    call_gguf_init(cache, *dev, *f2, 1ull << 30, 0, true);
    ember_test::expect_eq(cache.plan().cold_host_store_bytes, kGgufColdBytes,
                          "GGUF reinit: bytes after explicit release");
    expect_ptr_changed(cache.host_experts(1)[1].down, f2->orig[1][1].down,
                       "GGUF reinit: down repointed");
    expect_bytes_eq(cache.host_experts(1)[1].down,
                    f2->snap_down[1][1].data(), kGDown,
                    "GGUF reinit: down bytes equal");
    // Implicit release: init over a live cache without release() first.
    auto f3 = make_gguf_fixture();
    call_gguf_init(cache, *dev, *f3, 1ull << 30, 0, true);
    ember_test::expect_true(cache.plan().cold_store_anon,
                            "GGUF reinit: implicit-release init anon");
    expect_bytes_eq(cache.host_experts(0)[1].side_down,
                    f3->snap_sd[0][1].data(),
                    uint64_t(kSd) * sizeof(float),
                    "GGUF reinit: side_down bytes equal");
    cache.release();
}

EMBER_TEST(fitq_release_and_reinit) {
    auto dev = ember::rt::Device::open_null();
    ExpertCache cache;
    {
        auto f1 = make_fitq_fixture();
        call_fitq_init(cache, *dev, *f1, 1ull << 30, 0, true);
        ember_test::expect_true(cache.plan().cold_store_anon,
                                "FITQ reinit: first init anon");
    }
    cache.release();
    cache.release();
    auto f2 = make_fitq_fixture();
    call_fitq_init(cache, *dev, *f2, 1ull << 30, 0, true);
    ember_test::expect_eq(cache.plan().cold_host_store_bytes,
                          f2->expected_cold_bytes,
                          "FITQ reinit: bytes after explicit release");
    expect_ptr_changed(cache.fitq_meta(1).experts[1].dn_data,
                       f2->orig[1][1].dn_data, "FITQ reinit: dn_data moved");
    expect_bytes_eq(cache.fitq_meta(1).experts[1].dn_in_signs,
                    f2->snap[1][1].dn_is.data(), f2->snap[1][1].dn_is.size(),
                    "FITQ reinit: dn_is bytes equal");
    auto f3 = make_fitq_fixture();
    call_fitq_init(cache, *dev, *f3, 1ull << 30, 0, true);
    ember_test::expect_true(cache.plan().cold_store_anon,
                            "FITQ reinit: implicit-release init anon");
    expect_bytes_eq(cache.fitq_meta(0).experts[1].gu_s_row,
                    f3->snap[0][1].gu_srow.data(), f3->snap[0][1].gu_srow.size(),
                    "FITQ reinit: gu_s_row bytes equal");
    cache.release();
}

// ---------------------------------------------------------------------------
// Auto budget resolution (SS1: host_budget_bytes==0).
// ---------------------------------------------------------------------------
EMBER_TEST(auto_budget_resolves_both_formats) {
    auto dev = ember::rt::Device::open_null();
    constexpr uint64_t kKv = 1ull << 20;
    const uint64_t avail0 = read_mem_available_test();
    // Auto allowance must cover the tiny cold sets unless the box is
    // nearly out of RAM; the throw branch is only taken when the
    // pre-read proves it (512 MiB margin for MemAvailable drift, S9).
    const bool expect_throw =
        avail0 != 0 && avail0 < 4 * kGiB + kKv + kGgufColdBytes + (512ull << 20);

    {
        auto f = make_gguf_fixture();
        ExpertCache cache;
        if (expect_throw) {
            ember_test::expect_throw<std::runtime_error>(
                [&] { call_gguf_init(cache, *dev, *f, 0, kKv, true); },
                "cold experts need", "GGUF auto: starved box throws");
        } else {
            call_gguf_init(cache, *dev, *f, 0, kKv, true);
            const auto& p = cache.plan();
            ember_test::expect_true(p.host_budget_bytes > 0,
                                    "GGUF auto: resolved total > 0");
            const uint64_t want_total =
                (p.host_mem_avail_bytes > 4 * kGiB)
                    ? (p.host_mem_avail_bytes - 4 * kGiB)
                    : uint64_t(0);
            ember_test::expect_eq(p.host_budget_bytes, want_total,
                                  "GGUF auto: resolved total == avail - 4 GiB");
            ember_test::expect_eq(p.host_cold_budget_bytes,
                                  p.host_budget_bytes > kKv
                                      ? p.host_budget_bytes - kKv
                                      : uint64_t(0),
                                  "GGUF auto: allowance == total - KV");
            ember_test::expect_true(p.cold_store_anon, "GGUF auto: anon");
        }
        cache.release();
    }
    {
        auto f = make_fitq_fixture();
        ExpertCache cache;
        if (expect_throw) {
            ember_test::expect_throw<std::runtime_error>(
                [&] { call_fitq_init(cache, *dev, *f, 0, kKv, true); },
                "cold experts need", "FITQ auto: starved box throws");
        } else {
            call_fitq_init(cache, *dev, *f, 0, kKv, true);
            const auto& p = cache.plan();
            ember_test::expect_true(p.host_budget_bytes > 0,
                                    "FITQ auto: resolved total > 0");
            const uint64_t want_total =
                (p.host_mem_avail_bytes > 4 * kGiB)
                    ? (p.host_mem_avail_bytes - 4 * kGiB)
                    : uint64_t(0);
            ember_test::expect_eq(p.host_budget_bytes, want_total,
                                  "FITQ auto: resolved total == avail - 4 GiB");
            ember_test::expect_eq(p.host_cold_budget_bytes,
                                  p.host_budget_bytes > kKv
                                      ? p.host_budget_bytes - kKv
                                      : uint64_t(0),
                                  "FITQ auto: allowance == total - KV");
            ember_test::expect_true(p.cold_store_anon, "FITQ auto: anon");
        }
        cache.release();
    }
}

// ---------------------------------------------------------------------------
// Default mlock is OFF (cold_store_mlocked() == false unless EMBER_MLOCK_COLD=1).
// ---------------------------------------------------------------------------
EMBER_TEST(cold_store_mlocked_default_false) {
    const char* prev_env = std::getenv("EMBER_MLOCK_COLD");
    const std::string saved = prev_env ? std::string(prev_env) : std::string();
    ::unsetenv("EMBER_MLOCK_COLD");

    auto dev = ember::rt::Device::open_null();
    {
        auto f = make_gguf_fixture();
        ExpertCache cache;
        call_gguf_init(cache, *dev, *f, 1ull << 30, 0, true);
        ember_test::expect_true(cache.plan().cold_store_anon,
                                "GGUF mlock default: anon");
        ember_test::expect_true(!cache.cold_store_mlocked(),
                                "GGUF mlock default: cold_store_mlocked() is false");
        ember_test::expect_true(cache.report().find("mlock=no") != std::string::npos,
                                "GGUF mlock default: report shows mlock=no");
        cache.release();
    }
    {
        auto f = make_fitq_fixture();
        ExpertCache cache;
        call_fitq_init(cache, *dev, *f, 1ull << 30, 0, true);
        ember_test::expect_true(cache.plan().cold_store_anon,
                                "FITQ mlock default: anon");
        ember_test::expect_true(!cache.cold_store_mlocked(),
                                "FITQ mlock default: cold_store_mlocked() is false");
        ember_test::expect_true(cache.report().find("mlock=no") != std::string::npos,
                                "FITQ mlock default: report shows mlock=no");
        cache.release();
    }

    if (prev_env) {
        ::setenv("EMBER_MLOCK_COLD", saved.c_str(), 1);
    }
}

// ---------------------------------------------------------------------------
// GGUF resident lfu_freq_ seeded to 4.0f (3 hits must NOT evict) + online LFU
// 1:1 cold-store slot swap in both directions (bit-exact, size unchanged).
// ---------------------------------------------------------------------------
EMBER_TEST(gguf_lfu_seed_and_cold_store_1to1_swap) {
    auto dev = ember::rt::Device::open_null();
    auto f = make_gguf_fixture();
    ExpertCache cache;

    // Give VRAM budget for exactly 1 resident expert per layer (2 total) while
    // keeping all_experts_bytes (2304 B) > budget (1536 B) so hybrid mode runs.
    const uint64_t slot_tables_b =
        uint64_t(kLayers) * uint64_t(kExperts + 1u) * sizeof(ember::kern::MoESlot);
    const uint64_t round_b = f->metas[0].slot_bytes + f->metas[1].slot_bytes;
    const uint64_t reserve_b = 1ull << 20;
    const uint64_t sim_free = reserve_b + slot_tables_b + round_b;
    cache.set_null_device_vram_for_test(sim_free, sim_free * 2ull);

    call_gguf_init(cache, *dev, *f, 1ull << 30, 0, /*anon=*/true,
                   /*pre_kv_mem_avail=*/0, /*vram_reserve_mib=*/1);

    ember_test::expect_true(!cache.plan().all_resident, "GGUF swap: hybrid");
    ember_test::expect_eq(cache.plan().resident_experts, uint64_t(2),
                          "GGUF swap: 2 resident");
    ember_test::expect_eq(cache.plan().cold_experts, uint64_t(2),
                          "GGUF swap: 2 cold");
    const uint64_t init_store_bytes = uint64_t(2) * gguf_store_per_expert();
    ember_test::expect_eq(cache.plan().cold_host_store_bytes, init_store_bytes,
                          "GGUF swap: initial anon store == 2 cold experts");
    ember_test::expect_eq(cache.resident_mask(0)[0], uint64_t(1),
                          "GGUF swap: L0 E0 initially resident");
    ember_test::expect_eq(cache.resident_mask(0)[1], uint64_t(0),
                          "GGUF swap: L0 E1 initially cold");

    // E0 (resident) keeps original mmap; E1 (cold) lives in anon slot.
    expect_ptr_same(cache.host_experts(0)[0].gate, f->orig[0][0].gate,
                    "GGUF swap: resident E0 at orig");
    expect_ptr_changed(cache.host_experts(0)[1].gate, f->orig[0][1].gate,
                       "GGUF swap: cold E1 in anon store");
    const uint8_t* const anon_slot_ptr = cache.host_experts(0)[1].gate;

    // Seeded resident lfu_freq_ = 4.0f -> threshold is 4.0*1.5 + 3.0 = 9.0f.
    // 3 hits (and up to 8 hits) MUST NOT evict resident E0.
    const int32_t id_e1 = 1;
    for (int hit = 1; hit <= 8; ++hit) {
        const bool promoted = cache.record_and_maybe_promote(
            0, &id_e1, 1, nullptr, nullptr, nullptr);
        ember_test::expect_true(!promoted,
                                "GGUF seed: <=8 hits must not evict seeded resident");
    }
    ember_test::expect_eq(cache.total_promotions(), uint64_t(0),
                          "GGUF seed: 0 promotions after 8 hits");
    ember_test::expect_eq(cache.resident_mask(0)[0], uint64_t(1),
                          "GGUF seed: E0 still resident after 8 hits");

    // 9th hit reaches 9.0f >= 9.0f -> triggers 1:1 promotion (E1->VRAM, E0->anon_slot_ptr).
    const bool promoted1 = cache.record_and_maybe_promote(
        0, &id_e1, 1, nullptr, nullptr, nullptr);
    ember_test::expect_true(promoted1, "GGUF swap: 9th hit promotes E1");
    ember_test::expect_eq(cache.total_promotions(), uint64_t(1),
                          "GGUF swap: 1 promotion");
    ember_test::expect_eq(cache.resident_mask(0)[1], uint64_t(1),
                          "GGUF swap: E1 now resident");
    ember_test::expect_eq(cache.resident_mask(0)[0], uint64_t(0),
                          "GGUF swap: E0 now cold");
    ember_test::expect_eq(cache.plan().cold_host_store_bytes, init_store_bytes,
                          "GGUF swap: anon store size unchanged");

    // Victim E0 reused E1's exact anon slot with bit-exact contents.
    expect_ptr_same(cache.host_experts(0)[0].gate, anon_slot_ptr,
                    "GGUF swap: victim E0 occupies E1's exact anon slot");
    expect_bytes_eq(cache.host_experts(0)[0].gate, f->snap_gate[0][0].data(),
                    kGGate, "GGUF swap: E0 gate bit-exact");
    expect_bytes_eq(cache.host_experts(0)[0].up, f->snap_up[0][0].data(),
                    kGUp, "GGUF swap: E0 up bit-exact");
    expect_bytes_eq(cache.host_experts(0)[0].down, f->snap_down[0][0].data(),
                    kGDown, "GGUF swap: E0 down bit-exact");
    expect_bytes_eq(cache.host_experts(0)[0].side_gate, f->snap_sg[0][0].data(),
                    uint64_t(kSg) * sizeof(float), "GGUF swap: E0 side_gate bit-exact");
    expect_bytes_eq(cache.host_experts(0)[0].side_up, f->snap_su[0][0].data(),
                    uint64_t(kSu) * sizeof(float), "GGUF swap: E0 side_up bit-exact");
    expect_bytes_eq(cache.host_experts(0)[0].side_down, f->snap_sd[0][0].data(),
                    uint64_t(kSd) * sizeof(float), "GGUF swap: E0 side_down bit-exact");

    // Promoted E1 restored to original mmap pointers & uploaded bit-exact to VRAM slot.
    expect_ptr_same(cache.host_experts(0)[1].gate, f->orig[0][1].gate,
                    "GGUF swap: promoted E1 gate reset to orig");
    expect_ptr_same(cache.host_experts(0)[1].up, f->orig[0][1].up,
                    "GGUF swap: promoted E1 up reset to orig");
    expect_ptr_same(cache.host_experts(0)[1].down, f->orig[0][1].down,
                    "GGUF swap: promoted E1 down reset to orig");
    expect_ptr_same(cache.host_experts(0)[1].side_gate, f->orig[0][1].sg,
                    "GGUF swap: promoted E1 side_gate reset to orig");
    expect_bytes_eq(cache.host_slot_entry(0, 1).gate, f->snap_gate[0][1].data(),
                    kGGate, "GGUF swap: E1 VRAM gate bit-exact");
    expect_bytes_eq(cache.host_slot_entry(0, 1).down, f->snap_down[0][1].data(),
                    kGDown, "GGUF swap: E1 VRAM down bit-exact");

    // Swap back: E0 freq is 4.0f, E1 freq is 9.0f -> threshold = 16.5f (13 hits on E0).
    const int32_t id_e0 = 0;
    bool promoted2 = false;
    for (int hit = 1; hit <= 16; ++hit) {
        if (cache.record_and_maybe_promote(0, &id_e0, 1, nullptr, nullptr, nullptr)) {
            promoted2 = true;
            break;
        }
    }
    ember_test::expect_true(promoted2, "GGUF swap: reverse promotion E0->VRAM succeeds");
    ember_test::expect_eq(cache.total_promotions(), uint64_t(2),
                          "GGUF swap: 2 promotions");
    expect_ptr_same(cache.host_experts(0)[1].gate, anon_slot_ptr,
                    "GGUF swap: reverse victim E1 reuses same anon slot");
    expect_bytes_eq(cache.host_experts(0)[1].down, f->snap_down[0][1].data(),
                    kGDown, "GGUF swap: reverse victim E1 down bit-exact");
    expect_ptr_same(cache.host_experts(0)[0].gate, f->orig[0][0].gate,
                    "GGUF swap: reverse promoted E0 reset to orig");
    cache.release();
}

// ---------------------------------------------------------------------------
// FITQ online LFU cold-store swap & coalescing free-extent reuse (including
// >= 64 KiB interior MADV_DONTNEED and round-trip coalescing back to full size).
// ---------------------------------------------------------------------------
EMBER_TEST(fitq_lfu_cold_store_swap_and_extent_reuse) {
    auto dev = ember::rt::Device::open_null();
    auto f = std::make_unique<FitqFixture>();
    f->spec = spec_tiny();
    f->metas.resize(kLayers);
    f->hosts.assign(kLayers, std::vector<ember::cpu::FitqCpuExpert>(kExperts));
    f->src.assign(kLayers, std::vector<FitqComps>(kExperts));
    f->orig.assign(kLayers, std::vector<FitqFixture::Orig>(kExperts));

    // Size e=0 (~140 KiB, 1 granule) < e=1 (~224 KiB, 1 granule) so:
    //  - total = 2*(140+224) = 728 KiB > 512 KiB (2 granules) => hybrid mode!
    //  - unprofiled FITQ places smaller e=0 resident and larger e=1 cold.
    //  - promoting e=1 frees ~224 KiB; carving e=0 (~140 KiB) leaves ~84 KiB
    //    (>= 64 KiB, exercising MADV_DONTNEED); promoting e=0 back coalesces
    //    140 + 84 = 224 KiB so e=1 re-fits in the exact coalesced extent!
    for (uint32_t il = 0; il < kLayers; ++il) {
        f->shared_signs.push_back({0xA5A50000u + il * 0x1111u,
                                   0x5A5A0000u + il * 0x2222u, 1u, 2u, 3u,
                                   0xFFFFFFFFu, 0u, 7u});
        LayerFitqExpertMeta& meta = f->metas[il];
        meta.gu_in_signs = f->shared_signs[il].data();
        meta.gu_rot_in = 1;
        meta.experts.resize(kExperts);

        for (uint32_t e = 0; e < kExperts; ++e) {
            const uint32_t seed = 7000 + il * 100 + e;
            FitqComps& c = f->src[il][e];
            const uint64_t gu_sz = (e == 0u) ? (100ull << 10) : (180ull << 10);
            const uint64_t dn_sz = (e == 0u) ? (36ull << 10) : (40ull << 10);
            c.gu_data = pattern_bytes(seed + 1, gu_sz);
            c.dn_data = pattern_bytes(seed + 2, dn_sz);
            c.gu_srow = pattern_bytes(seed + 3, 64);
            c.dn_srow = pattern_bytes(seed + 4, 48);
            c.gu_os = pattern_bytes(seed + 5, 32);
            c.dn_os = pattern_bytes(seed + 6, 48);
            c.dn_is = pattern_bytes(seed + 7, 32);

            auto& en = meta.experts[e];
            en.gu_data = c.gu_data.data();
            en.gu_data_bytes = c.gu_data.size();
            en.gu_s_row = reinterpret_cast<const uint16_t*>(c.gu_srow.data());
            en.gu_s_row_bytes = c.gu_srow.size();
            en.gu_out_signs = reinterpret_cast<const uint32_t*>(c.gu_os.data());
            en.gu_out_signs_bytes = c.gu_os.size();
            en.gu_unit = 1.0f;
            en.gu_code = uint8_t(ember::fitq::kT4);
            en.gu_rot_out = 1;
            en.dn_data = c.dn_data.data();
            en.dn_data_bytes = c.dn_data.size();
            en.dn_s_row = reinterpret_cast<const uint16_t*>(c.dn_srow.data());
            en.dn_s_row_bytes = c.dn_srow.size();
            en.dn_out_signs = reinterpret_cast<const uint32_t*>(c.dn_os.data());
            en.dn_out_signs_bytes = c.dn_os.size();
            en.dn_in_signs = reinterpret_cast<const uint32_t*>(c.dn_is.data());
            en.dn_in_signs_bytes = c.dn_is.size();
            en.dn_unit = 1.0f;
            en.dn_code = uint8_t(ember::fitq::kT5);
            en.dn_rot_in = 1;
            en.dn_rot_out = 1;

            uint64_t off = align_up(en.gu_data_bytes, 256);
            en.dn_data_off = off; off += align_up(en.dn_data_bytes, 256);
            en.gu_srow_off = off; off += align_up(en.gu_s_row_bytes, 16);
            en.dn_srow_off = off; off += align_up(en.dn_s_row_bytes, 16);
            en.gu_os_off = off; off += align_up(en.gu_out_signs_bytes, 16);
            en.dn_os_off = off; off += align_up(en.dn_out_signs_bytes, 16);
            en.dn_is_off = off; off += align_up(en.dn_in_signs_bytes, 16);
            en.packed_bytes = align_up(off, 256);
            en.need_granules = 1;
            meta.total_expert_bytes += en.packed_bytes;
            meta.max_expert_bytes = std::max(meta.max_expert_bytes, en.packed_bytes);

            auto& ce = f->hosts[il][e];
            ce.gate_up.code = en.gu_code;
            ce.gate_up.data = en.gu_data;
            ce.gate_up.s_row = en.gu_s_row;
            ce.gate_up.out_signs = en.gu_out_signs;
            ce.gate_up.in_signs = meta.gu_in_signs;
            ce.gate_up.unit = 1.0f;
            ce.gate_up.N = 2 * f->spec.f_expert;
            ce.gate_up.K = f->spec.hidden;
            ce.down.code = en.dn_code;
            ce.down.data = en.dn_data;
            ce.down.s_row = en.dn_s_row;
            ce.down.out_signs = en.dn_out_signs;
            ce.down.in_signs = en.dn_in_signs;
            ce.down.unit = 1.0f;
            ce.down.N = f->spec.hidden;
            ce.down.K = f->spec.f_expert;

            f->orig[il][e] = {en.gu_data, en.dn_data, en.gu_s_row,
                              en.dn_s_row, en.gu_out_signs, en.dn_out_signs,
                              en.dn_in_signs, meta.gu_in_signs};
        }
    }
    f->snap = f->src;
    f->shared_signs_snap = f->shared_signs;

    ExpertCache cache;
    const uint64_t slot_tables_b =
        uint64_t(kLayers) * uint64_t(kExperts + 1u) * sizeof(ember::kern::FitqMoESlot);
    const uint64_t reserve_b = 1ull << 20;
    const uint64_t sim_free = reserve_b + slot_tables_b + (512ull << 10); // 2 granules
    cache.set_null_device_vram_for_test(sim_free, sim_free * 2ull);

    call_fitq_init(cache, *dev, *f, 1ull << 30, 0, /*anon=*/true,
                   /*pre_kv_mem_avail=*/0, /*vram_reserve_mib=*/1);

    ember_test::expect_true(!cache.plan().all_resident, "FITQ swap: hybrid");
    ember_test::expect_eq(cache.plan().resident_experts, uint64_t(2),
                          "FITQ swap: 2 resident");
    ember_test::expect_eq(cache.plan().cold_experts, uint64_t(2),
                          "FITQ swap: 2 cold");
    ember_test::expect_eq(cache.resident_mask(0)[0], uint64_t(1),
                          "FITQ swap: L0 E0 initially resident");
    ember_test::expect_eq(cache.resident_mask(0)[1], uint64_t(0),
                          "FITQ swap: L0 E1 initially cold");

    const void* const e1_anon_base = cache.fitq_meta(0).experts[1].gu_data;
    expect_ptr_changed(e1_anon_base, f->orig[0][1].gu_data,
                       "FITQ swap: E1 initially in anon store");

    // Promote E1 (9 hits to beat resident E0 seeded at 4.0f).
    const int32_t id_e1 = 1;
    bool promoted1 = false;
    for (int hit = 1; hit <= 9; ++hit) {
        promoted1 = cache.record_and_maybe_promote(0, &id_e1, 1, nullptr, nullptr, nullptr);
    }
    ember_test::expect_true(promoted1, "FITQ swap: E1 promoted on 9th hit");
    ember_test::expect_eq(cache.resident_mask(0)[1], uint64_t(1),
                          "FITQ swap: E1 now resident");
    ember_test::expect_eq(cache.resident_mask(0)[0], uint64_t(0),
                          "FITQ swap: E0 now cold");

    // Victim E0 carved from E1's freed extent (at e1_anon_base), bit-exact,
    // both Entry and FitqCpuExpert views updated, shared gu_in_signs untouched.
    const auto& en0 = cache.fitq_meta(0).experts[0];
    const auto& ce0 = cache.host_fitq_experts(0)[0];
    expect_ptr_same(en0.gu_data, e1_anon_base,
                    "FITQ swap: victim E0 reused E1's anon extent base");
    expect_ptr_same(ce0.gate_up.data, en0.gu_data, "FITQ swap: E0 view gu_data");
    expect_ptr_same(ce0.down.data, en0.dn_data, "FITQ swap: E0 view dn_data");
    expect_ptr_same(ce0.gate_up.in_signs, f->shared_signs[0].data(),
                    "FITQ swap: E0 shared in_signs untouched");
    expect_bytes_eq(en0.gu_data, f->snap[0][0].gu_data.data(),
                    f->snap[0][0].gu_data.size(), "FITQ swap: E0 gu_data bit-exact");
    expect_bytes_eq(en0.dn_data, f->snap[0][0].dn_data.data(),
                    f->snap[0][0].dn_data.size(), "FITQ swap: E0 dn_data bit-exact");
    expect_bytes_eq(en0.dn_in_signs, f->snap[0][0].dn_is.data(),
                    f->snap[0][0].dn_is.size(), "FITQ swap: E0 dn_is bit-exact");

    // Promoted E1 restored to original pointers.
    expect_ptr_same(cache.fitq_meta(0).experts[1].gu_data, f->orig[0][1].gu_data,
                    "FITQ swap: promoted E1 Entry reset to orig");
    expect_ptr_same(cache.host_fitq_experts(0)[1].gate_up.data, f->orig[0][1].gu_data,
                    "FITQ swap: promoted E1 view reset to orig");

    // Reverse swap: promote E0 back -> frees E0 (140 KiB), coalesces with the
    // ~84 KiB remainder into the full ~224 KiB extent so E1 re-fits at e1_anon_base!
    const int32_t id_e0 = 0;
    bool promoted2 = false;
    for (int hit = 1; hit <= 16; ++hit) {
        if (cache.record_and_maybe_promote(0, &id_e0, 1, nullptr, nullptr, nullptr)) {
            promoted2 = true;
            break;
        }
    }
    ember_test::expect_true(promoted2, "FITQ swap: reverse promotion E0->VRAM succeeds");
    expect_ptr_same(cache.fitq_meta(0).experts[1].gu_data, e1_anon_base,
                    "FITQ swap: coalesced extent reused by E1 at exact base");
    expect_ptr_same(cache.host_fitq_experts(0)[1].gate_up.data, e1_anon_base,
                    "FITQ swap: E1 CPU view synced after coalesced reuse");
    expect_bytes_eq(cache.fitq_meta(0).experts[1].gu_data, f->snap[0][1].gu_data.data(),
                    f->snap[0][1].gu_data.size(), "FITQ swap: E1 gu_data bit-exact");
    expect_bytes_eq(cache.fitq_meta(0).experts[1].dn_data, f->snap[0][1].dn_data.data(),
                    f->snap[0][1].dn_data.size(), "FITQ swap: E1 dn_data bit-exact");
    expect_ptr_same(cache.fitq_meta(0).experts[0].gu_data, f->orig[0][0].gu_data,
                    "FITQ swap: reverse promoted E0 reset to orig");
    cache.release();
}

// ---------------------------------------------------------------------------
// pre_kv_mem_avail_bytes prevents double-counting host_kv_reserved_bytes
// and removes the arbitrary 32 GiB auto-budget cap.
// ---------------------------------------------------------------------------
EMBER_TEST(pre_kv_mem_avail_prevents_double_count_and_no_32gib_cap) {
    auto dev = ember::rt::Device::open_null();
    // Large-RAM case (64 GiB pre-KV avail, 12 GiB host KV):
    // auto budget = 64 - 4 = 60 GiB (> 32 GiB!), cold allowance = 60 - 12 = 48 GiB.
    {
        auto f = make_gguf_fixture();
        ExpertCache cache;
        call_gguf_init(cache, *dev, *f, /*host_budget=*/0, /*host_kv=*/12 * kGiB,
                       /*anon=*/true, /*pre_kv_mem_avail=*/64 * kGiB);
        const auto& p = cache.plan();
        ember_test::expect_eq(p.host_mem_avail_bytes, 64 * kGiB,
                              "GGUF pre_kv: plan records pre_kv_mem_avail_bytes");
        ember_test::expect_eq(p.host_budget_bytes, 60 * kGiB,
                              "GGUF pre_kv: auto budget uncapped at 60 GiB");
        ember_test::expect_eq(p.host_cold_budget_bytes, 48 * kGiB,
                              "GGUF pre_kv: cold allowance == 60 - 12 GiB");
        cache.release();
    }
    // Tight-RAM case (16 GiB pre-KV avail, 8 GiB host KV):
    // auto budget = 16 - 4 = 12 GiB, cold allowance = 4 GiB (no double-count!).
    {
        auto f = make_fitq_fixture();
        ExpertCache cache;
        call_fitq_init(cache, *dev, *f, /*host_budget=*/0, /*host_kv=*/8 * kGiB,
                       /*anon=*/true, /*pre_kv_mem_avail=*/16 * kGiB);
        const auto& p = cache.plan();
        ember_test::expect_eq(p.host_mem_avail_bytes, 16 * kGiB,
                              "FITQ pre_kv: plan records pre_kv_mem_avail_bytes");
        ember_test::expect_eq(p.host_budget_bytes, 12 * kGiB,
                              "FITQ pre_kv: auto budget == 12 GiB");
        ember_test::expect_eq(p.host_cold_budget_bytes, 4 * kGiB,
                              "FITQ pre_kv: cold allowance == 12 - 8 GiB (no double count)");
        cache.release();
    }
}

// ---------------------------------------------------------------------------
// fits_all AND --no-host-anon-cold reject over-budget host_kv_reserved_bytes.
// ---------------------------------------------------------------------------
EMBER_TEST(fits_all_and_no_anon_reject_over_budget_host_kv) {
    auto dev = ember::rt::Device::open_null();
    const uint64_t kBudget = 1 * kGiB;
    const uint64_t kKv = 2 * kGiB;

    const std::string kv_str = std::to_string(kKv);
    const std::string kv8_str = std::to_string(8 * kGiB);

    // 1. GGUF fits_all with explicit host_budget < host_kv throws byte-count error.
    {
        auto f = make_gguf_fixture();
        ExpertCache cache;
        cache.set_null_device_vram_for_test(16ull << 20, 32ull << 20);
        ember_test::expect_throw<std::runtime_error>(
            [&] {
                call_gguf_init(cache, *dev, *f, kBudget, kKv, /*anon=*/true,
                               /*pre_kv_mem_avail=*/0, /*vram_reserve_mib=*/1);
            },
            kv_str.c_str(), "GGUF fits_all: over-budget host KV throws");
        cache.release();
    }
    // 2. FITQ fits_all with explicit host_budget < host_kv throws; fits when >= host_kv.
    {
        auto f = make_fitq_fixture();
        ExpertCache cache;
        cache.set_null_device_vram_for_test(16ull << 20, 32ull << 20);
        ember_test::expect_throw<std::runtime_error>(
            [&] {
                call_fitq_init(cache, *dev, *f, kBudget, kKv, /*anon=*/true,
                               /*pre_kv_mem_avail=*/0, /*vram_reserve_mib=*/1);
            },
            kv_str.c_str(), "FITQ fits_all: over-budget host KV throws");
        cache.release();
        // Auto budget with pre_kv_mem_avail = 10 GiB (budget = 6 GiB) < host_kv = 8 GiB throws.
        ember_test::expect_throw<std::runtime_error>(
            [&] {
                call_fitq_init(cache, *dev, *f, /*host_budget=*/0, 8 * kGiB,
                               /*anon=*/true, /*pre_kv_mem_avail=*/10 * kGiB,
                               /*vram_reserve_mib=*/1);
            },
            kv8_str.c_str(), "FITQ fits_all auto: over-budget host KV throws");
        cache.release();
        // Ample budget succeeds on fits_all.
        call_fitq_init(cache, *dev, *f, 4 * kGiB, kKv, /*anon=*/true,
                       /*pre_kv_mem_avail=*/0, /*vram_reserve_mib=*/1);
        ember_test::expect_true(cache.plan().all_resident,
                                "FITQ fits_all: succeeds when host KV <= budget");
        cache.release();
    }
    // 3. --no-host-anon-cold (host_cold_anon=false) also rejects host_kv > host_budget.
    {
        auto f = make_gguf_fixture();
        ExpertCache cache;
        ember_test::expect_throw<std::runtime_error>(
            [&] { call_gguf_init(cache, *dev, *f, kBudget, kKv, /*anon=*/false); },
            kv_str.c_str(), "GGUF no-anon: over-budget host KV throws");
        cache.release();
    }
    {
        auto f = make_fitq_fixture();
        ExpertCache cache;
        ember_test::expect_throw<std::runtime_error>(
            [&] { call_fitq_init(cache, *dev, *f, kBudget, kKv, /*anon=*/false); },
            kv_str.c_str(), "FITQ no-anon: over-budget host KV throws");
        cache.release();
    }
}

// ---------------------------------------------------------------------------
// fits_all MADV_PAGEOUT cleanup (larger > 16 KiB buffers) + online LFU
// promotion rate-limiting (same-step suppression & warm-cache cooldown).
// ---------------------------------------------------------------------------
EMBER_TEST(lfu_promotion_rate_limiting_and_fits_all_cleanup) {
    auto dev = ember::rt::Device::open_null();

    // 1. FITQ fits_all with > 16 KiB components exercises drop_interior_pages()
    //    without corrupting uploaded VRAM slots or anonymous source fixtures.
    {
        auto f = make_fitq_fixture();
        f->expected_cold_bytes = 0;
        for (uint32_t il = 0; il < kLayers; ++il) {
            f->metas[il].total_expert_bytes = 0;
            f->metas[il].max_expert_bytes = 0;
            for (uint32_t e = 0; e < kExperts; ++e) {
                const uint32_t seed = 8200 + il * 100 + e;
                auto& c = f->src[il][e];
                c.gu_data = pattern_bytes(seed + 1, 32ull << 10);
                c.dn_data = pattern_bytes(seed + 2, 24ull << 10);
                auto& en = f->metas[il].experts[e];
                en.gu_data = c.gu_data.data();
                en.gu_data_bytes = c.gu_data.size();
                en.dn_data = c.dn_data.data();
                en.dn_data_bytes = c.dn_data.size();
                uint64_t off = align_up(en.gu_data_bytes, 256);
                en.dn_data_off = off; off += align_up(en.dn_data_bytes, 256);
                en.gu_srow_off = off; off += align_up(en.gu_s_row_bytes, 16);
                en.dn_srow_off = off; off += align_up(en.dn_s_row_bytes, 16);
                en.gu_os_off = off; off += align_up(en.gu_out_signs_bytes, 16);
                en.dn_os_off = off; off += align_up(en.dn_out_signs_bytes, 16);
                en.dn_is_off = off; off += align_up(en.dn_in_signs_bytes, 16);
                en.packed_bytes = align_up(off, 256);
                f->metas[il].total_expert_bytes += en.packed_bytes;
                f->metas[il].max_expert_bytes =
                    std::max(f->metas[il].max_expert_bytes, en.packed_bytes);
                f->hosts[il][e].gate_up.data = en.gu_data;
                f->hosts[il][e].down.data = en.dn_data;
            }
        }
        f->snap = f->src;

        ExpertCache cache;
        cache.set_null_device_vram_for_test(16ull << 20, 32ull << 20);
        call_fitq_init(cache, *dev, *f, 1ull << 30, 0, /*anon=*/true,
                       /*pre_kv_mem_avail=*/0, /*vram_reserve_mib=*/1);
        ember_test::expect_true(cache.plan().all_resident, "FITQ fits_all cleanup: all_resident");
        ember_test::expect_eq(cache.plan().cold_experts, uint64_t(0),
                              "FITQ fits_all cleanup: 0 cold");
        ember_test::expect_true(cache.layer_all_resident(0) && cache.layer_all_resident(1),
                                "FITQ fits_all cleanup: all layers resident");
        for (uint32_t il = 0; il < kLayers; ++il) {
            for (uint32_t e = 0; e < kExperts; ++e) {
                expect_bytes_eq(cache.host_fitq_slot_entry(il, e).gu_data,
                                f->snap[il][e].gu_data.data(), f->snap[il][e].gu_data.size(),
                                "FITQ fits_all cleanup: VRAM gu_data bit-exact");
                expect_bytes_eq(f->src[il][e].gu_data.data(),
                                f->snap[il][e].gu_data.data(), f->snap[il][e].gu_data.size(),
                                "FITQ fits_all cleanup: anon source intact after MADV_PAGEOUT");
            }
        }
        cache.release();
    }

    // 2. Cold-start warmup allows fast multi-layer promotion (<= 4 layers/step)
    //    while enforcing per-layer cooldown (2 steps) against immediate ping-pong.
    {
        auto f = make_gguf_fixture();
        ExpertCache cache;
        const uint64_t slot_tables_b =
            uint64_t(kLayers) * uint64_t(kExperts + 1u) * sizeof(ember::kern::MoESlot);
        const uint64_t round_b = f->metas[0].slot_bytes + f->metas[1].slot_bytes;
        const uint64_t reserve_b = 1ull << 20;
        const uint64_t sim_free = reserve_b + slot_tables_b + round_b;
        cache.set_null_device_vram_for_test(sim_free, sim_free * 2ull);

        call_gguf_init(cache, *dev, *f, 1ull << 30, 0, /*anon=*/true,
                       /*pre_kv_mem_avail=*/0, /*vram_reserve_mib=*/1);

        const int32_t id_e1 = 1;
        for (int step = 1; step <= 8; ++step) {
            ember_test::expect_true(
                !cache.record_and_maybe_promote(0, &id_e1, 1, nullptr, nullptr, nullptr),
                "LFU warmup: L0 <=8 hits no promote");
            ember_test::expect_true(
                !cache.record_and_maybe_promote(1, &id_e1, 1, nullptr, nullptr, nullptr),
                "LFU warmup: L1 <=8 hits no promote");
        }
        // Step 9: both distinct layers L0 and L1 promote in parallel during warmup (<=4/step).
        ember_test::expect_true(
            cache.record_and_maybe_promote(0, &id_e1, 1, nullptr, nullptr, nullptr),
            "LFU warmup: L0 promotes on step 9");
        ember_test::expect_true(
            cache.record_and_maybe_promote(1, &id_e1, 1, nullptr, nullptr, nullptr),
            "LFU warmup: L1 promotes on same warmup step 9");
        ember_test::expect_eq(cache.total_promotions(), uint64_t(2),
                              "LFU warmup: 2 distinct-layer promotions after step 9");

        // Step 10: even if evicted E0 becomes hot immediately, L0 is in 2-step per-layer cooldown.
        const int32_t id_e0 = 0;
        int32_t burst_e0[16];
        for (int i = 0; i < 16; ++i) burst_e0[i] = id_e0;
        ember_test::expect_true(
            !cache.record_and_maybe_promote(0, burst_e0, 16, nullptr, nullptr, nullptr),
            "LFU warmup: L0 suppressed on step 10 during 2-step layer cooldown");
        // Step 11 (9 + 2): L0 per-layer cooldown elapsed -> promotes.
        ember_test::expect_true(
            cache.record_and_maybe_promote(0, &id_e0, 1, nullptr, nullptr, nullptr),
            "LFU warmup: L0 promotes on step 11 after layer cooldown");
        ember_test::expect_eq(cache.total_promotions(), uint64_t(3),
                              "LFU warmup: 3 promotions after step 11");
        cache.release();
    }

    // 3. Profiled (pre-warmed) cache enforces warm cooldown (8 steps between promotions).
    {
        const std::string prof_path = "/tmp/ember_test_lfu_throttle.prof";
        {
            std::ofstream out(prof_path);
            out << "# ember-expert-profile v1\n";
            out << "0 0 10\n";
            out << "1 0 10\n";
        }
        auto f = make_gguf_fixture();
        ExpertCache cache;
        const uint64_t slot_tables_b =
            uint64_t(kLayers) * uint64_t(kExperts + 1u) * sizeof(ember::kern::MoESlot);
        const uint64_t round_b = f->metas[0].slot_bytes + f->metas[1].slot_bytes;
        const uint64_t reserve_b = 1ull << 20;
        const uint64_t sim_free = reserve_b + slot_tables_b + round_b;
        cache.set_null_device_vram_for_test(sim_free, sim_free * 2ull);

        cache.init(*dev, f->gguf, f->spec, f->metas, f->hosts,
                   /*vram_cap_gib=*/0.0, /*vram_reserve_mib=*/1,
                   /*prefill_headroom=*/0, prof_path,
                   /*online_lfu=*/true, /*warm_cold=*/false,
                   1ull << 30, 0, /*host_cold_anon=*/true, 0);
        ember_test::expect_true(cache.plan().used_profile, "LFU warm cooldown: used_profile");

        const int32_t id_e1 = 1;
        for (int step = 1; step <= 8; ++step) {
            cache.record_and_maybe_promote(0, &id_e1, 1, nullptr, nullptr, nullptr);
            cache.record_and_maybe_promote(1, &id_e1, 1, nullptr, nullptr, nullptr);
        }
        // Step 9: L0 promotes; L1 suppressed on same step.
        ember_test::expect_true(
            cache.record_and_maybe_promote(0, &id_e1, 1, nullptr, nullptr, nullptr),
            "LFU warm cooldown: L0 promotes on step 9");
        ember_test::expect_true(
            !cache.record_and_maybe_promote(1, &id_e1, 1, nullptr, nullptr, nullptr),
            "LFU warm cooldown: L1 suppressed on step 9");

        // Steps 10..16: within 8-step warm cooldown -> L1 stays suppressed.
        for (int step = 10; step <= 16; ++step) {
            cache.record_and_maybe_promote(0, &id_e1, 1, nullptr, nullptr, nullptr);
            ember_test::expect_true(
                !cache.record_and_maybe_promote(1, &id_e1, 1, nullptr, nullptr, nullptr),
                "LFU warm cooldown: L1 suppressed during 8-step cooldown");
        }
        ember_test::expect_eq(cache.total_promotions(), uint64_t(1),
                              "LFU warm cooldown: still 1 promotion before step 17");

        // Step 17 (9 + 8): cooldown elapsed -> L1 promotes.
        cache.record_and_maybe_promote(0, &id_e1, 1, nullptr, nullptr, nullptr);
        ember_test::expect_true(
            cache.record_and_maybe_promote(1, &id_e1, 1, nullptr, nullptr, nullptr),
            "LFU warm cooldown: L1 promotes once 8-step cooldown elapses");
        ember_test::expect_eq(cache.total_promotions(), uint64_t(2),
                              "LFU warm cooldown: 2 promotions after step 17");
        cache.release();
        std::remove(prof_path.c_str());
    }
}

int main() { return ember_test::run_all(); }

// Registered in cmake/engine.cmake when EMBER_ENABLE_HIP=ON.
