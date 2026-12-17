// ember — Phase 4 tiered VRAM expert cache, placement planner, and online LFU.
#include "ember/expert_cache.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>

namespace ember::detail {

namespace {
inline uint64_t align256(uint64_t n) { return (n + 255ull) & ~255ull; }
constexpr uint64_t kFitqGranule = 256ull << 10; // 256 KiB hybrid slab granule

// Reclaim clean, file-backed page cache for VRAM-resident experts so cold host-RAM
// experts are not evicted under memory pressure. Interior pages only; boundary pages
// may still be shared with a cold neighbour. The VRAM copy is authoritative.
void drop_interior_pages(const void* ptr, uint64_t bytes) {
    if (!ptr || bytes < 8192ull) return;
    const uint64_t ps = uint64_t(::sysconf(_SC_PAGESIZE));
    const uint64_t psm = (ps ? ps : 4096ull) - 1ull;
    const uintptr_t lo = (reinterpret_cast<uintptr_t>(ptr) + psm) & ~psm;
    const uintptr_t hi = (reinterpret_cast<uintptr_t>(ptr) + bytes) & ~psm;
    if (hi <= lo) return;
#ifdef MADV_PAGEOUT
    ::madvise(reinterpret_cast<void*>(lo), size_t(hi - lo), MADV_PAGEOUT);
#else
    ::madvise(reinterpret_cast<void*>(lo), size_t(hi - lo), MADV_DONTNEED);
#endif
}

// Release copied cold-expert SOURCE pages after the Phase 3 anonymous copy.
// Interior pages only (boundary pages may be shared with a still-live neighbour,
// e.g. the layer-shared gu_in_signs) and only for large components, so small
// buffers are never madvise'd. MADV_PAGEOUT reclaims clean file-backed pages
// promptly so streaming copy avoids a 2x RSS load peak.
void drop_source_range(const void* ptr, uint64_t bytes) {
    if (!ptr || bytes < (64ull << 10)) return;
    const uint64_t ps = uint64_t(::sysconf(_SC_PAGESIZE));
    const uint64_t psm = (ps ? ps : 4096ull) - 1ull;
    const uintptr_t lo = (reinterpret_cast<uintptr_t>(ptr) + psm) & ~psm;
    const uintptr_t hi = (reinterpret_cast<uintptr_t>(ptr) + bytes) & ~psm;
    if (hi > lo) {
#ifdef MADV_PAGEOUT
        ::madvise(reinterpret_cast<void*>(lo), size_t(hi - lo), MADV_PAGEOUT);
#else
        ::madvise(reinterpret_cast<void*>(lo), size_t(hi - lo), MADV_DONTNEED);
#endif
    }
}

struct HostMemInfo {
    uint64_t mem_available = 0;
    uint64_t swap_total = 0;
    uint64_t swap_free = 0;
    bool     has_mem_available = false;
    bool     has_swap_total = false;
    bool     has_swap_free = false;
};

HostMemInfo read_host_meminfo() {
    HostMemInfo info{};
    std::ifstream in("/proc/meminfo");
    if (!in) return info;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream iss(line);
        std::string key;
        uint64_t kb = 0;
        if (!(iss >> key >> kb)) continue;
        if (key == "MemAvailable:") {
            info.mem_available = kb * 1024ull;
            info.has_mem_available = true;
        } else if (key == "SwapTotal:") {
            info.swap_total = kb * 1024ull;
            info.has_swap_total = true;
        } else if (key == "SwapFree:") {
            info.swap_free = kb * 1024ull;
            info.has_swap_free = true;
        }
    }
    return info;
}

uint64_t read_host_mem_available() {
    return read_host_meminfo().mem_available;
}

// Opt-in mlock gate for the anonymous cold store. Default is OFF (never mlock).
// Enabled ONLY when EMBER_MLOCK_COLD=1 AND /proc/meminfo has safe headroom:
//   (SwapTotal == 0 || SwapFree >= 1 GiB) && MemAvailable >= cold_bytes + 6 GiB.
bool can_mlock_cold_store_pre(uint64_t cold_bytes) {
    if (cold_bytes == 0ull) return false;
    const char* env = std::getenv("EMBER_MLOCK_COLD");
    if (!env || std::strcmp(env, "1") != 0) return false;
    const HostMemInfo mi = read_host_meminfo();
    if (!mi.has_mem_available || !mi.has_swap_total) return false;
    const uint64_t kGiB = 1ull << 30;
    const bool swap_ok = (mi.swap_total == 0ull) ||
                         (mi.has_swap_free && mi.swap_free >= 1ull * kGiB);
    const bool avail_ok = (mi.mem_available >= 6ull * kGiB) &&
                          (mi.mem_available - 6ull * kGiB >= cold_bytes);
    return swap_ok && avail_ok;
}

bool try_mlock_cold_store_post(void* block, uint64_t cold_bytes) {
    if (!block || cold_bytes == 0ull) return false;
    const HostMemInfo mi = read_host_meminfo();
    if (!mi.has_mem_available || !mi.has_swap_total) return false;
    const uint64_t kGiB = 1ull << 30;
    const bool swap_ok = (mi.swap_total == 0ull) ||
                         (mi.has_swap_free && mi.swap_free >= 1ull * kGiB);
    const bool avail_ok = (mi.mem_available >= 6ull * kGiB);
    if (!swap_ok || !avail_ok) return false;
    return ::mlock(block, size_t(cold_bytes)) == 0;
}

inline uint64_t align_up_64(uint64_t n) { return (n + 63ull) & ~63ull; }

// Phase 3 host budget (shared by init GGUF and init_fitq): 0 = auto
// (MemAvailable - 4 GiB, saturating at 0). plan.host_budget_bytes holds the
// resolved TOTAL; the cold-expert allowance is that total minus the host KV
// reserved inside it (saturating). mem_avail is sampled by the caller (using
// pre_kv_mem_avail_bytes when provided so cold_kv_ is not double-counted).
void resolve_host_budget(ExpertPlacementPlan& plan, uint64_t host_budget_bytes,
                         uint64_t host_kv_reserved_bytes, uint64_t mem_avail) {
    const uint64_t kGiB = 1ull << 30;
    uint64_t host_budget_total = host_budget_bytes;
    if (host_budget_total == 0ull) {
        host_budget_total = (mem_avail > 4ull * kGiB) ? (mem_avail - 4ull * kGiB) : 0ull;
    }
    plan.host_budget_bytes = host_budget_total;
    plan.host_kv_reserved_bytes = host_kv_reserved_bytes;
    plan.host_cold_budget_bytes = (host_budget_total > host_kv_reserved_bytes)
        ? (host_budget_total - host_kv_reserved_bytes) : 0ull;
}

// Throw when host KV alone exceeds the resolved host budget (closes the
// fits_all and --no-host-anon-cold loopholes).
void throw_if_host_kv_exceeds_budget(const ExpertPlacementPlan& plan,
                                     uint64_t raw_host_budget_bytes,
                                     uint64_t mem_avail) {
    if (plan.host_kv_reserved_bytes == 0ull) return;
    if (raw_host_budget_bytes == 0ull && mem_avail == 0ull) return;
    if (plan.host_kv_reserved_bytes <= plan.host_budget_bytes) return;
    const double gib = double(1ull << 30);
    std::ostringstream msg;
    msg << "expert_cache: host KV requires "
        << (double(plan.host_kv_reserved_bytes) / gib) << " GiB ("
        << plan.host_kv_reserved_bytes << " bytes)"
        << " which exceeds host_budget="
        << (double(plan.host_budget_bytes) / gib) << " GiB ("
        << plan.host_budget_bytes << " bytes)"
        << "; raise --host-budget or reduce --ctx / KV cache size";
    throw std::runtime_error(msg.str());
}

// Throw (never silently truncate) when the anonymous cold store would exceed
// the host budget allowance. Caller decides the host_cold_anon condition.
void throw_if_cold_exceeds_host_budget(uint64_t cold_bytes,
                                       const ExpertPlacementPlan& plan) {
    if (cold_bytes <= plan.host_cold_budget_bytes) return;
    const double gib = double(1ull << 30);
    std::ostringstream msg;
    msg << "expert_cache: cold experts need " << (double(cold_bytes) / gib)
        << " GiB (" << cold_bytes << " bytes)"
        << " but the host budget leaves " << (double(plan.host_cold_budget_bytes) / gib)
        << " GiB (" << plan.host_cold_budget_bytes << " bytes)"
        << " (host_budget=" << plan.host_budget_bytes << " bytes"
        << ", host KV=" << plan.host_kv_reserved_bytes << " bytes)"
        << "; raise --host-budget or --vram-cap (keep more experts resident),"
        << " or use a smaller context/quant";
    throw std::runtime_error(msg.str());
}

// One anonymous block for the whole cold set; throws with the byte count.
void* alloc_anon_cold_store(uint64_t bytes) {
    void* block = ::mmap(nullptr, size_t(bytes), PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (block == MAP_FAILED) {
        const int err = errno;
        std::ostringstream msg;
        msg << "expert_cache: cannot allocate anonymous cold-expert host store of "
            << bytes << " bytes: " << std::strerror(err);
        throw std::runtime_error(msg.str());
    }
    return block;
}

// Bytes one GGUF cold expert occupies in the anonymous store: gate+up+down+
// side arrays (side_stride_* floats each), the per-expert block 64-aligned.
// Byte-level sizes only — no quant-specific decoding. Side bytes are counted
// from the meta strides even if a given expert's host side pointer is null
// (that component is then simply not copied/repointed; see init()).
uint64_t gguf_cold_expert_store_bytes(const LayerExpertMeta& m) {
    const uint64_t side_g = uint64_t(m.side_stride_gate) * sizeof(float);
    const uint64_t side_u = uint64_t(m.side_stride_up) * sizeof(float);
    const uint64_t side_d = uint64_t(m.side_stride_down) * sizeof(float);
    return align_up_64(m.gate_bytes + m.up_bytes + m.down_bytes + side_g + side_u + side_d);
}

// Copy one GGUF expert's components from `orig` into `dst` (layout matching
// gguf_cold_expert_store_bytes), immediately stream-dropping copied source
// pages, and repoint `he` into `dst`.
void copy_gguf_expert_to_cold_slot(const LayerExpertMeta& m,
                                   const cpu::HostExpert& orig,
                                   cpu::HostExpert& he,
                                   uint8_t* dst) {
    const uint64_t side_g = uint64_t(m.side_stride_gate) * sizeof(float);
    const uint64_t side_u = uint64_t(m.side_stride_up) * sizeof(float);
    const uint64_t side_d = uint64_t(m.side_stride_down) * sizeof(float);
    const uint64_t goff = 0ull;
    const uint64_t uoff = goff + m.gate_bytes;
    const uint64_t doff = uoff + m.up_bytes;
    const uint64_t sgoff = doff + m.down_bytes;
    const uint64_t suoff = sgoff + side_g;
    const uint64_t sdoff = suoff + side_u;

    auto copy_and_drop = [&](uint64_t off, const void* src, uint64_t nb) {
        if (!src || nb == 0ull) return;
        std::memcpy(dst + off, src, size_t(nb));
        drop_source_range(src, nb);
    };
    copy_and_drop(goff, orig.gate, m.gate_bytes);
    copy_and_drop(uoff, orig.up, m.up_bytes);
    copy_and_drop(doff, orig.down, m.down_bytes);
    copy_and_drop(sgoff, orig.side_gate, side_g);
    copy_and_drop(suoff, orig.side_up, side_u);
    copy_and_drop(sdoff, orig.side_down, side_d);

    he = orig;
    if (orig.gate && m.gate_bytes > 0ull) he.gate = dst + goff;
    if (orig.up && m.up_bytes > 0ull) he.up = dst + uoff;
    if (orig.down && m.down_bytes > 0ull) he.down = dst + doff;
    if (orig.side_gate && side_g > 0ull) {
        he.side_gate = reinterpret_cast<const float*>(dst + sgoff);
    }
    if (orig.side_up && side_u > 0ull) {
        he.side_up = reinterpret_cast<const float*>(dst + suoff);
    }
    if (orig.side_down && side_d > 0ull) {
        he.side_down = reinterpret_cast<const float*>(dst + sdoff);
    }
}

// Copy one FITQ expert's 7 per-expert components from `orig_en` into `dst` at
// the Entry offsets, immediately stream-dropping copied source pages, and
// repoint `en` (and optional `ce`) into `dst`. Layer-shared gu_in_signs is
// never copied or repointed.
void copy_fitq_expert_to_cold_slot(const LayerFitqExpertMeta::Entry& orig_en,
                                   LayerFitqExpertMeta::Entry& en,
                                   const cpu::FitqCpuExpert* orig_ce,
                                   cpu::FitqCpuExpert* ce,
                                   uint8_t* dst) {
    auto copy_and_drop = [&](uint64_t off, const void* src, uint64_t nb) {
        if (!src || nb == 0ull || off + nb > orig_en.packed_bytes) return;
        std::memcpy(dst + off, src, size_t(nb));
        drop_source_range(src, nb);
    };
    copy_and_drop(0ull,                orig_en.gu_data,      orig_en.gu_data_bytes);
    copy_and_drop(orig_en.dn_data_off, orig_en.dn_data,      orig_en.dn_data_bytes);
    copy_and_drop(orig_en.gu_srow_off, orig_en.gu_s_row,     orig_en.gu_s_row_bytes);
    copy_and_drop(orig_en.dn_srow_off, orig_en.dn_s_row,     orig_en.dn_s_row_bytes);
    copy_and_drop(orig_en.gu_os_off,   orig_en.gu_out_signs, orig_en.gu_out_signs_bytes);
    copy_and_drop(orig_en.dn_os_off,   orig_en.dn_out_signs, orig_en.dn_out_signs_bytes);
    copy_and_drop(orig_en.dn_is_off,   orig_en.dn_in_signs,  orig_en.dn_in_signs_bytes);

    en = orig_en;
    if (ce && orig_ce) *ce = *orig_ce;
    if (orig_en.gu_data && orig_en.gu_data_bytes > 0ull &&
        orig_en.gu_data_bytes <= orig_en.packed_bytes) {
        en.gu_data = dst;
        if (ce) ce->gate_up.data = dst;
    }
    if (orig_en.gu_s_row && orig_en.gu_s_row_bytes > 0ull &&
        orig_en.gu_srow_off + orig_en.gu_s_row_bytes <= orig_en.packed_bytes) {
        en.gu_s_row = reinterpret_cast<const uint16_t*>(dst + orig_en.gu_srow_off);
        if (ce) ce->gate_up.s_row = en.gu_s_row;
    }
    if (orig_en.gu_out_signs && orig_en.gu_out_signs_bytes > 0ull &&
        orig_en.gu_os_off + orig_en.gu_out_signs_bytes <= orig_en.packed_bytes) {
        en.gu_out_signs = reinterpret_cast<const uint32_t*>(dst + orig_en.gu_os_off);
        if (ce) ce->gate_up.out_signs = en.gu_out_signs;
    }
    if (orig_en.dn_data && orig_en.dn_data_bytes > 0ull &&
        orig_en.dn_data_off + orig_en.dn_data_bytes <= orig_en.packed_bytes) {
        en.dn_data = dst + orig_en.dn_data_off;
        if (ce) ce->down.data = en.dn_data;
    }
    if (orig_en.dn_s_row && orig_en.dn_s_row_bytes > 0ull &&
        orig_en.dn_srow_off + orig_en.dn_s_row_bytes <= orig_en.packed_bytes) {
        en.dn_s_row = reinterpret_cast<const uint16_t*>(dst + orig_en.dn_srow_off);
        if (ce) ce->down.s_row = en.dn_s_row;
    }
    if (orig_en.dn_out_signs && orig_en.dn_out_signs_bytes > 0ull &&
        orig_en.dn_os_off + orig_en.dn_out_signs_bytes <= orig_en.packed_bytes) {
        en.dn_out_signs = reinterpret_cast<const uint32_t*>(dst + orig_en.dn_os_off);
        if (ce) ce->down.out_signs = en.dn_out_signs;
    }
    if (orig_en.dn_in_signs && orig_en.dn_in_signs_bytes > 0ull &&
        orig_en.dn_is_off + orig_en.dn_in_signs_bytes <= orig_en.packed_bytes) {
        en.dn_in_signs = reinterpret_cast<const uint32_t*>(dst + orig_en.dn_is_off);
        if (ce) ce->down.in_signs = en.dn_in_signs;
    }
}

// Per-instance online LFU promotion rate-limiter state (kept in .cpp so the
// public ExpertCache header stays ABI-stable; cleared in release()).
struct PromoteThrottleState {
    bool has_promoted = false;
    uint64_t last_promote_tick = 0;
    uint32_t promos_this_tick = 0;
    std::vector<uint64_t> layer_last_promote_tick;
    std::vector<uint8_t>  layer_has_promoted;
};

std::mutex& promote_throttle_mutex() {
    static auto* mu = new std::mutex();
    return *mu;
}

std::unordered_map<const ExpertCache*, PromoteThrottleState>& promote_throttle_map() {
    static auto* map = new std::unordered_map<const ExpertCache*, PromoteThrottleState>();
    return *map;
}

void clear_promote_throttle(const ExpertCache* self) {
    std::lock_guard<std::mutex> lk(promote_throttle_mutex());
    promote_throttle_map().erase(self);
}

// Rate-limit online LFU promotions with fast cold-start warmup and calm steady-state:
//   - Cold warmup (!used_profile, promotions < n_layers * 16, hit rate < 92%):
//     allow up to 4 promotions per decode step across distinct layers (2-step
//     per-layer cooldown) so an unprofiled hybrid model warms 300-600 hot experts
//     into VRAM within the first ~100-150 tokens instead of staying stuck at
//     cold-start hit rates.
//   - Warm / profiled steady-state: cap to 1 promotion per 4..8 decode steps
//     globally (16..32-step per-layer cooldown) to eliminate ping-pong thrash.
bool promotion_allowed(const ExpertCache* self, uint32_t il, uint32_t n_layers,
                       uint64_t tick, uint64_t promotions, uint64_t gpu_hits,
                       uint64_t cpu_misses, bool used_profile) {
    std::lock_guard<std::mutex> lk(promote_throttle_mutex());
    const auto& map = promote_throttle_map();
    auto it = map.find(self);
    if (it == map.end() || !it->second.has_promoted) {
        return true;
    }
    const PromoteThrottleState& st = it->second;

    const uint64_t total_lookups = gpu_hits + cpu_misses;
    const uint64_t warm_promos = uint64_t(std::max<uint32_t>(n_layers, 1u)) * 16ull;
    const bool high_hit_92 = (total_lookups >= 4096ull) &&
                             (gpu_hits * 100ull >= total_lookups * 92ull);
    const bool high_hit_95 = (total_lookups >= 4096ull) &&
                             (gpu_hits * 100ull >= total_lookups * 95ull);
    const bool is_warm = used_profile || (promotions >= warm_promos) || high_hit_92;

    if (!is_warm) {
        constexpr uint32_t kMaxWarmupPerTick = 4u;
        constexpr uint64_t kWarmupLayerCooldown = 2ull;
        if (tick < st.last_promote_tick) return false;
        if (tick == st.last_promote_tick && st.promos_this_tick >= kMaxWarmupPerTick) {
            return false;
        }
        if (il < st.layer_has_promoted.size() && st.layer_has_promoted[il] != 0u) {
            if (tick < st.layer_last_promote_tick[il] ||
                (tick - st.layer_last_promote_tick[il]) < kWarmupLayerCooldown) {
                return false;
            }
        }
        return true;
    }

    const uint64_t global_cooldown = (used_profile || high_hit_95) ? 8ull : 4ull;
    const uint64_t layer_cooldown = (used_profile || high_hit_95) ? 32ull : 16ull;
    if (tick <= st.last_promote_tick || (tick - st.last_promote_tick) < global_cooldown) {
        return false;
    }
    if (il < st.layer_has_promoted.size() && st.layer_has_promoted[il] != 0u) {
        if (tick < st.layer_last_promote_tick[il] ||
            (tick - st.layer_last_promote_tick[il]) < layer_cooldown) {
            return false;
        }
    }
    return true;
}

void note_promotion(const ExpertCache* self, uint32_t il, uint32_t n_layers, uint64_t tick) {
    std::lock_guard<std::mutex> lk(promote_throttle_mutex());
    PromoteThrottleState& st = promote_throttle_map()[self];
    if (st.has_promoted && st.last_promote_tick == tick) {
        ++st.promos_this_tick;
    } else {
        st.promos_this_tick = 1u;
    }
    st.has_promoted = true;
    st.last_promote_tick = tick;
    if (st.layer_last_promote_tick.size() < n_layers) {
        st.layer_last_promote_tick.resize(n_layers, 0ull);
        st.layer_has_promoted.resize(n_layers, 0u);
    }
    if (il < n_layers) {
        st.layer_last_promote_tick[il] = tick;
        st.layer_has_promoted[il] = 1u;
    }
}
} // namespace

ExpertCache::~ExpertCache() { release(); }

void ExpertCache::release() {
    clear_promote_throttle(this);
    // Free the Phase 3 anonymous cold store first and unconditionally: it is
    // plain host memory (no device), and a re-init must never leak/double-free it.
    if (cold_host_store_) {
        if (cold_store_mlocked_) {
            ::munlock(cold_host_store_, size_t(cold_host_store_alloc_));
        }
        ::munmap(cold_host_store_, size_t(cold_host_store_alloc_));
        cold_host_store_ = nullptr;
        cold_host_store_alloc_ = 0;
        cold_store_mlocked_ = false;
    }
    orig_host_experts_.clear();
    cold_store_slot_.clear();
    orig_fitq_metas_.clear();
    orig_host_fitq_experts_.clear();
    fitq_cold_off_.clear();
    fitq_cold_len_.clear();
    fitq_cold_free_.clear();
    borrowed_layer_mask_.clear();
    all_cold_mask_.clear();
    promote_inflight_ = false;
    stage_inflight_[0] = false;
    stage_inflight_[1] = false;
    promote_stage_idx_ = 0u;
    tick_step_used_ = false;
    if (!dev_) return;
    for (auto& b : slots_dev_) dev_->free(b);
    slots_dev_.clear();
    for (auto& b : full_exps_dev_) dev_->free(b);
    full_exps_dev_.clear();
    for (auto& b : layer_slabs_) {
        if (b.dev) dev_->free(b);
    }
    layer_slabs_.clear();
    layer_slab_bytes_.clear();
    borrowed_layers_.clear();
    if (vram_slab_.dev) dev_->free(vram_slab_);
    for (int i = 0; i < 2; ++i) {
        if (ev_stage_done_[i]) {
            dev_->destroy_event(ev_stage_done_[i]);
            ev_stage_done_[i] = nullptr;
        }
        if (promote_stage_[i].host) {
            dev_->free_host(promote_stage_[i]);
            promote_stage_[i] = {};
        }
        if (slot_patch_host_[i].host) {
            dev_->free_host(slot_patch_host_[i]);
            slot_patch_host_[i] = {};
        }
    }
    is_fitq_ = false;
    max_slot_bytes_ = 0;
    dev_ = nullptr;
}

void ExpertCache::load_profile(const std::string& path,
                               std::vector<std::vector<uint64_t>>& counts) const {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("expert_cache: cannot open profile file: " + path);
    }
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        uint32_t il = 0, e = 0;
        uint64_t cnt = 0;
        if (iss >> il >> e >> cnt) {
            if (il < n_layers_ && e < n_experts_) {
                counts[il][e] += cnt;
            }
        }
    }
}

void ExpertCache::dump_profile(const std::string& path) const {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("expert_cache: cannot write profile file: " + path);
    }
    out << "# ember-expert-profile v1\n";
    out << "# layer expert hits\n";
    for (uint32_t il = 0; il < n_layers_; ++il) {
        for (uint32_t e = 0; e < n_experts_; ++e) {
            if (profile_hits_[il][e] > 0u) {
                out << il << ' ' << e << ' ' << profile_hits_[il][e] << '\n';
            }
        }
    }
}

void ExpertCache::pack_expert_host(uint32_t il, uint32_t e, void* dst_host,
                                   cpu::CpuMoeExecutor* pool) const {
    const auto& m = metas_[il];
    const auto& he = host_experts_[il][e];
    auto* dst = static_cast<uint8_t*>(dst_host);
    if (pool) {
        pool->parallel_memcpy(dst, he.gate, m.gate_bytes);
        pool->parallel_memcpy(dst + m.up_off, he.up, m.up_bytes);
        pool->parallel_memcpy(dst + m.down_off, he.down, m.down_bytes);
    } else {
        std::memcpy(dst, he.gate, size_t(m.gate_bytes));
        std::memcpy(dst + m.up_off, he.up, size_t(m.up_bytes));
        std::memcpy(dst + m.down_off, he.down, size_t(m.down_bytes));
    }
}

kern::MoESlot ExpertCache::make_staged_slot(uint32_t il, uint32_t e, void* dev_base) const {
    const auto& m = metas_[il];
    const auto* base = static_cast<const uint8_t*>(dev_base);
    kern::MoESlot s{};
    s.gate = base;
    s.up = base + m.up_off;
    s.down = base + m.down_off;
    s.side_gate = m.dev_side_gate ? (m.dev_side_gate + size_t(e) * m.side_stride_gate) : nullptr;
    s.side_up = m.dev_side_up ? (m.dev_side_up + size_t(e) * m.side_stride_up) : nullptr;
    s.side_down = m.dev_side_down ? (m.dev_side_down + size_t(e) * m.side_stride_down) : nullptr;
    return s;
}

void ExpertCache::pack_fitq_expert_host(uint32_t il, uint32_t e, void* dst_host,
                                        cpu::CpuMoeExecutor* pool) const {
    const auto& en = fitq_metas_[il].experts[e];
    auto* dst = static_cast<uint8_t*>(dst_host);
    auto cp = [&](uint64_t off, const void* src, uint64_t nb) {
        if (!src || nb == 0u) return;
        if (pool && nb >= (1ull << 20)) pool->parallel_memcpy(dst + off, src, nb);
        else std::memcpy(dst + off, src, size_t(nb));
    };
    cp(0ull, en.gu_data, en.gu_data_bytes);
    cp(en.dn_data_off, en.dn_data, en.dn_data_bytes);
    cp(en.gu_srow_off, en.gu_s_row, en.gu_s_row_bytes);
    cp(en.dn_srow_off, en.dn_s_row, en.dn_s_row_bytes);
    cp(en.gu_os_off, en.gu_out_signs, en.gu_out_signs_bytes);
    cp(en.dn_os_off, en.dn_out_signs, en.dn_out_signs_bytes);
    cp(en.dn_is_off, en.dn_in_signs, en.dn_in_signs_bytes);
}

kern::FitqMoESlot ExpertCache::make_fitq_staged_slot(uint32_t il, uint32_t e, void* dev_base) const {
    const auto& en = fitq_metas_[il].experts[e];
    const auto* base = static_cast<const uint8_t*>(dev_base);
    kern::FitqMoESlot s{};
    s.gu_data = base;
    s.dn_data = base + en.dn_data_off;
    s.gu_s_row = reinterpret_cast<const uint16_t*>(base + en.gu_srow_off);
    s.dn_s_row = reinterpret_cast<const uint16_t*>(base + en.dn_srow_off);
    s.gu_out_signs = (en.gu_out_signs_bytes > 0u)
                         ? reinterpret_cast<const uint32_t*>(base + en.gu_os_off)
                         : nullptr;
    s.dn_out_signs = (en.dn_out_signs_bytes > 0u)
                         ? reinterpret_cast<const uint32_t*>(base + en.dn_os_off)
                         : nullptr;
    s.dn_in_signs = (en.dn_in_signs_bytes > 0u)
                        ? reinterpret_cast<const uint32_t*>(base + en.dn_is_off)
                        : nullptr;
    s.gu_unit = en.gu_unit;
    s.dn_unit = en.dn_unit;
    s.gu_code = en.gu_code;
    s.dn_code = en.dn_code;
    s.gu_rot_out = en.gu_rot_out;
    s.dn_rot_in = en.dn_rot_in;
    s.dn_rot_out = en.dn_rot_out;
    return s;
}

void ExpertCache::init(rt::Device& dev, const GgufFile& gguf, const ModelSpec& spec,
                       const std::vector<LayerExpertMeta>& metas,
                       const std::vector<std::vector<cpu::HostExpert>>& host_experts,
                       double vram_cap_gib, uint64_t vram_reserve_mib,
                       uint64_t prefill_headroom_bytes,
                       const std::string& profile_path, bool online_lfu,
                       bool warm_cold_experts,
                       uint64_t host_budget_bytes,
                       uint64_t host_kv_reserved_bytes,
                       bool host_cold_anon,
                       uint64_t pre_kv_mem_avail_bytes) {
    release();  // frees any previous anonymous cold store/device buffers (FITQ parity)
    plan_ = ExpertPlacementPlan{};  // drop stale fields from a previous init
    dev_ = &dev;
    n_layers_ = spec.n_layers;
    n_experts_ = spec.n_experts;
    online_lfu_ = online_lfu;
    metas_ = metas;
    host_experts_ = host_experts;
    orig_host_experts_ = host_experts;
    cold_store_slot_.assign(n_layers_, std::vector<uint8_t*>(n_experts_, nullptr));

    // 1. Measure live VRAM AFTER Tier-G, KV pool, states, and decode workspaces (DESIGN §4.2)
    uint64_t free_b = 0, total_b = 0;
    dev.vram_usage(free_b, total_b);
    if (dev.is_null() && null_vram_free_override_ > 0ull) {
        free_b = null_vram_free_override_;
        total_b = (null_vram_total_override_ >= free_b) ? null_vram_total_override_ : free_b;
    }
    const uint64_t tracked_total = dev.tracker().live_bytes();
    const uint64_t tracked_pinned = dev.tracker().live_bytes(rt::MemClass::PinnedHost);
    const uint64_t used_vram = (tracked_total > tracked_pinned) ? (tracked_total - tracked_pinned) : 0ull;

    uint64_t reserve_b = 0ull;
    if (vram_reserve_mib > 0u) {
        reserve_b = vram_reserve_mib << 20;
    } else if (dev.info().is_wsl) {
        const uint64_t wsl_default = 1536ull << 20;
        reserve_b = (total_b > 0ull) ? std::min<uint64_t>(wsl_default, total_b / 6ull) : wsl_default;
    } else {
        const uint64_t native_default = 1024ull << 20;
        reserve_b = (total_b > 0ull) ? std::min<uint64_t>(native_default, total_b / 8ull) : native_default;
    }

    uint64_t cap_b = 0ull;
    // Physical safety reserve applies to actual free VRAM (prevents TTM/WSL spill),
    // not subtracted a second time from an explicit user --vram-cap-gib ceiling.
    uint64_t effective_free = (free_b > reserve_b) ? (free_b - reserve_b) : 0ull;
    if (vram_cap_gib > 0.0) {
        cap_b = uint64_t(vram_cap_gib * double(1ull << 30));
        const uint64_t cap_avail = (cap_b > used_vram) ? (cap_b - used_vram) : 0ull;
        effective_free = std::min(effective_free, cap_avail);
    }

    uint64_t max_slot_bytes = 0ull;
    uint64_t all_experts_bytes = 0ull;
    for (uint32_t il = 0; il < n_layers_; ++il) {
        max_slot_bytes = std::max(max_slot_bytes, metas_[il].slot_bytes);
        all_experts_bytes += uint64_t(n_experts_) *
            (metas_[il].gate_bytes + metas_[il].up_bytes + metas_[il].down_bytes);
    }
    const uint64_t slot_tables_bytes =
        uint64_t(n_layers_) * uint64_t(n_experts_ + 1u) * sizeof(kern::MoESlot);

    is_fitq_ = false;
    max_slot_bytes_ = max_slot_bytes;
    plan_.vram_total_bytes = total_b;
    plan_.vram_free_before_experts = free_b;
    plan_.vram_used_before_experts = used_vram;
    plan_.vram_cap_bytes = cap_b;
    plan_.vram_reserve_bytes = reserve_b;
    plan_.all_experts_bytes = all_experts_bytes;
    plan_.slot_bytes = max_slot_bytes;
    plan_.total_experts = n_layers_ * n_experts_;
    const uint64_t mem_avail =
        (pre_kv_mem_avail_bytes > 0ull) ? pre_kv_mem_avail_bytes : read_host_mem_available();
    plan_.host_mem_avail_bytes = mem_avail;

    // Phase 3 host budget (shared with init_fitq): 0 = auto; see resolve_host_budget.
    resolve_host_budget(plan_, host_budget_bytes, host_kv_reserved_bytes, mem_avail);

    // Check if ALL experts fit with reserve (exact Phase 3 fast path!)
    const bool fits_all =
        (effective_free > slot_tables_bytes) &&
        (all_experts_bytes <= effective_free - slot_tables_bytes);

    host_slots_.resize(n_layers_);
    slots_dev_.resize(n_layers_);
    resident_mask_.assign(n_layers_, std::vector<uint8_t>(n_experts_, 0u));
    slot_of_.assign(n_layers_, std::vector<int32_t>(n_experts_, -1));
    resident_list_.resize(n_layers_);
    layer_cold_count_.assign(n_layers_, 0u);
    lfu_freq_.assign(n_layers_, std::vector<float>(n_experts_, 0.0f));
    profile_hits_.assign(n_layers_, std::vector<uint64_t>(n_experts_, 0u));

    if (fits_all) {
        plan_.all_resident = true;
        plan_.prefill_headroom_bytes = 0;
        plan_.expert_budget_bytes = all_experts_bytes;
        plan_.resident_experts = plan_.total_experts;
        plan_.cold_experts = 0;
        plan_.cold_experts_bytes = 0;
        plan_.cold_host_store_bytes = 0;
        plan_.cold_store_anon = false;
        throw_if_host_kv_exceeds_budget(plan_, host_budget_bytes, mem_avail);

        // Optional per-expert contiguous packing (EMBER_EXPERT_PACK=1): one VRAM
        // slab per layer laid out as [E][gate | up | down] (the hybrid slot layout,
        // metas_[il].{up_off, down_off, slot_bytes}) instead of three merged
        // [E][...] tensors 144 MiB apart, so one expert's three matrices sit in one
        // ~1.7 MiB run. Measured on an RX 7900 XTX (35B NVFP4, all resident, MTP):
        // no decode difference vs the merged layout (173.9 vs 175.2 tok/s, noise),
        // ~3 s slower load (30k small H2D copies), so it stays opt-in for experiments.
        const char* pack_env = std::getenv("EMBER_EXPERT_PACK");
        const bool pack_slots = (pack_env != nullptr && std::strcmp(pack_env, "0") != 0);
        if (pack_slots) {
            full_exps_dev_.reserve(size_t(n_layers_));
            for (uint32_t il = 0; il < n_layers_; ++il) {
                const std::string p = "blk." + std::to_string(il) + ".";
                const auto& m = metas_[il];
                if (m.slot_bytes == 0ull || m.up_off < m.gate_bytes ||
                    m.down_off < m.up_off + m.up_bytes || m.slot_bytes < m.down_off + m.down_bytes) {
                    throw std::runtime_error("expert_cache: invalid expert slot layout for " + p);
                }
                const uint64_t slab_bytes = uint64_t(n_experts_) * m.slot_bytes;
                rt::DeviceBuffer slab =
                    dev.alloc(slab_bytes, "expert.slab." + p, rt::MemClass::Expert);
                auto* base = static_cast<uint8_t*>(slab.dev);
                host_slots_[il].resize(size_t(n_experts_) + 1u);
                for (uint32_t e = 0; e < n_experts_; ++e) {
                    const cpu::HostExpert& he = host_experts_[il][e];
                    uint8_t* dst = base + uint64_t(e) * m.slot_bytes;
                    dev.memcpy_h2d(dst, he.gate, m.gate_bytes);
                    dev.memcpy_h2d(dst + m.up_off, he.up, m.up_bytes);
                    dev.memcpy_h2d(dst + m.down_off, he.down, m.down_bytes);
                    host_slots_[il][e] = make_staged_slot(il, e, dst);
                    resident_mask_[il][e] = 1u;
                }
                // Reclaim the clean file-backed page cache of the three source tensors
                // (same as the legacy path) once the synchronous H2D copies completed.
                for (const char* suf :
                     {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) {
                    if (const GgufTensorInfo* info = gguf.find_tensor(p + suf)) {
                        const TensorView tv = gguf.tensor_view(*info);
                        drop_interior_pages(tv.data, tv.nbytes);
                    }
                }
                full_exps_dev_.push_back(std::move(slab));
                host_slots_[il][n_experts_] = m.shared_slot;
                layer_cold_count_[il] = 0u;

                const uint64_t sb = uint64_t(host_slots_[il].size()) * sizeof(kern::MoESlot);
                slots_dev_[il] = dev.alloc(sb, "moe_slots." + p, rt::MemClass::Expert);
                dev.memcpy_h2d(slots_dev_[il].dev, host_slots_[il].data(), sb);
            }
            plan_.resident_packed = true;
            return;
        }

        full_exps_dev_.reserve(size_t(n_layers_) * 3u);
        for (uint32_t il = 0; il < n_layers_; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            const auto& m = metas_[il];
            auto upload_full = [&](const std::string& suf) -> const void* {
                const GgufTensorInfo* info = gguf.find_tensor(p + suf);
                if (!info) throw std::runtime_error("expert_cache: missing " + p + suf);
                const TensorView tv = gguf.tensor_view(*info);
                rt::DeviceBuffer buf = dev.alloc(tv.nbytes, "expert." + p + suf, rt::MemClass::Expert);
                dev.memcpy_h2d(buf.dev, tv.data, tv.nbytes);
                // Reclaim clean file-backed OS page cache once synchronous H2D completes
                // so VRAM-resident experts do not leave ~19 GiB of dead RssFile attached.
                drop_interior_pages(tv.data, tv.nbytes);
                const void* ptr = buf.dev;
                full_exps_dev_.push_back(std::move(buf));
                return ptr;
            };
            const void* ex_gate = upload_full("ffn_gate_exps.weight");
            const void* ex_up = upload_full("ffn_up_exps.weight");
            const void* ex_down = upload_full("ffn_down_exps.weight");

            host_slots_[il].resize(size_t(n_experts_) + 1u);
            const auto* gb = static_cast<const uint8_t*>(ex_gate);
            const auto* ub = static_cast<const uint8_t*>(ex_up);
            const auto* db = static_cast<const uint8_t*>(ex_down);
            for (uint32_t e = 0; e < n_experts_; ++e) {
                kern::MoESlot& s = host_slots_[il][e];
                s.gate = gb + uint64_t(e) * m.gate_bytes;
                s.up = ub + uint64_t(e) * m.up_bytes;
                s.down = db + uint64_t(e) * m.down_bytes;
                s.side_gate = m.dev_side_gate ? (m.dev_side_gate + size_t(e) * m.side_stride_gate) : nullptr;
                s.side_up = m.dev_side_up ? (m.dev_side_up + size_t(e) * m.side_stride_up) : nullptr;
                s.side_down = m.dev_side_down ? (m.dev_side_down + size_t(e) * m.side_stride_down) : nullptr;
                resident_mask_[il][e] = 1u;
            }
            host_slots_[il][n_experts_] = m.shared_slot;
            layer_cold_count_[il] = 0u;

            const uint64_t sb = uint64_t(host_slots_[il].size()) * sizeof(kern::MoESlot);
            slots_dev_[il] = dev.alloc(sb, "moe_slots." + p, rt::MemClass::Expert);
            dev.memcpy_h2d(slots_dev_[il].dev, host_slots_[il].data(), sb);
        }
        return;
    }

    // 2. HYBRID TIERED MODE (DESIGN §4.2): carve one contiguous VRAM slab using exact
    // per-layer slot sizes so mixed-quant models (e.g. GSQ-RCO IQ2_S/IQ3_S/IQ4_XS) never
    // waste VRAM padding small layers to the largest layer's slot size.
    // On uniform-quant models (NVFP4, FP8, Q4_K), every layer has identical slot_bytes and
    // produces the exact same slot count and layout.
    plan_.all_resident = false;
    plan_.prefill_headroom_bytes = prefill_headroom_bytes;
    const uint64_t overhead = prefill_headroom_bytes + slot_tables_bytes;
    const uint64_t budget = (effective_free > overhead) ? (effective_free - overhead) : 0ull;
    plan_.expert_budget_bytes = budget;

    // Optional routing profile to pick hottest experts globally (by hits / byte)
    std::vector<std::vector<uint64_t>> prof_counts(n_layers_, std::vector<uint64_t>(n_experts_, 0u));
    if (!profile_path.empty()) {
        load_profile(profile_path, prof_counts);
        plan_.used_profile = true;
    }

    std::vector<uint32_t> n_res_per_layer(n_layers_, 0u);
    uint64_t slab_bytes = 0ull;
    uint32_t total_resident = 0u;
    if (budget > 0ull && n_layers_ > 0u) {
        if (plan_.used_profile) {
            // Global frequency-per-byte greedy allocation across all layers:
            // puts more VRAM slots into hot / skewed / smaller-quant layers so
            // total expected VRAM hit rate is maximized for the exact same VRAM budget.
            struct GlobalCand {
                uint32_t il;
                uint32_t e;
                uint64_t cnt;
                uint64_t bytes;
                double   density;
            };
            std::vector<GlobalCand> cands;
            cands.reserve(size_t(n_layers_) * n_experts_);
            for (uint32_t il = 0; il < n_layers_; ++il) {
                const uint64_t sb = std::max<uint64_t>(1ull, metas_[il].slot_bytes);
                for (uint32_t e = 0; e < n_experts_; ++e) {
                    const uint64_t c = prof_counts[il][e];
                    cands.push_back(GlobalCand{il, e, c, metas_[il].slot_bytes, double(c) / double(sb)});
                }
            }
            std::stable_sort(cands.begin(), cands.end(), [](const GlobalCand& a, const GlobalCand& b) {
                if (a.density != b.density) return a.density > b.density;
                if (a.cnt != b.cnt) return a.cnt > b.cnt;
                if (a.bytes != b.bytes) return a.bytes < b.bytes;
                if (a.il != b.il) return a.il < b.il;
                return a.e < b.e;
            });
            for (const auto& c : cands) {
                if (n_res_per_layer[c.il] < n_experts_ && slab_bytes + c.bytes <= budget) {
                    n_res_per_layer[c.il] += 1u;
                    slab_bytes += c.bytes;
                    total_resident += 1u;
                }
            }
        } else {
            // Unprofiled: distribute VRAM budget evenly across layers (round-robin 1 expert per layer)
            uint64_t round_bytes = 0ull;
            for (uint32_t il = 0; il < n_layers_; ++il) round_bytes += metas_[il].slot_bytes;
            if (round_bytes > 0ull) {
                const uint32_t full_rounds =
                    uint32_t(std::min<uint64_t>(n_experts_, budget / round_bytes));
                for (uint32_t il = 0; il < n_layers_; ++il) {
                    n_res_per_layer[il] = full_rounds;
                }
                slab_bytes = uint64_t(full_rounds) * round_bytes;
                total_resident = full_rounds * n_layers_;

                // Greedily fill remaining budget one expert per layer (round-robin)
                bool placed = true;
                while (placed) {
                    placed = false;
                    for (uint32_t il = 0; il < n_layers_; ++il) {
                        if (n_res_per_layer[il] < n_experts_ &&
                            slab_bytes + metas_[il].slot_bytes <= budget) {
                            n_res_per_layer[il] += 1u;
                            slab_bytes += metas_[il].slot_bytes;
                            total_resident += 1u;
                            placed = true;
                        }
                    }
                }
            }
        }
    }

    uint64_t cold_bytes_exact = 0ull;
    layer_slab_bytes_.assign(n_layers_, 0ull);
    layer_slabs_.resize(n_layers_);
    borrowed_layers_.clear();
    borrowed_layer_mask_.assign(n_layers_, 0u);
    all_cold_mask_.assign(n_experts_, 0u);
    for (uint32_t il = 0; il < n_layers_; ++il) {
        layer_slab_bytes_[il] = uint64_t(n_res_per_layer[il]) * metas_[il].slot_bytes;
        cold_bytes_exact += uint64_t(n_experts_ - n_res_per_layer[il]) * metas_[il].slot_bytes;
    }

    plan_.resident_experts = total_resident;
    plan_.cold_experts = plan_.total_experts - total_resident;
    plan_.cold_experts_bytes = cold_bytes_exact;

    // Phase 3: cold set size for the anonymous store, BEFORE any VRAM slab
    // allocation, so an over-budget load fails cleanly (FITQ parity). Per-layer
    // experts are uniform-size in GGUF, so this count-based sum equals the
    // resident_mask-based sum computed after placement below.
    uint64_t cold_host_bytes = 0ull;
    for (uint32_t il = 0; il < n_layers_; ++il) {
        cold_host_bytes += uint64_t(n_experts_ - n_res_per_layer[il]) *
                           gguf_cold_expert_store_bytes(metas_[il]);
    }
    plan_.cold_host_store_bytes = cold_host_bytes;
    if (host_cold_anon) {
        if (cold_host_bytes > 0ull) {
            throw_if_cold_exceeds_host_budget(cold_host_bytes, plan_);
        } else {
            throw_if_host_kv_exceeds_budget(plan_, host_budget_bytes, mem_avail);
        }
    } else {
        throw_if_host_kv_exceeds_budget(plan_, host_budget_bytes, mem_avail);
    }

    if (slab_bytes > 0ull) {
        for (uint32_t il = 0; il < n_layers_; ++il) {
            if (layer_slab_bytes_[il] > 0ull) {
                layer_slabs_[il] = dev.alloc(layer_slab_bytes_[il],
                                             "expert_cache.slab.blk." + std::to_string(il),
                                             rt::MemClass::Expert);
            }
        }
        for (int i = 0; i < 2; ++i) {
            promote_stage_[i] =
                dev.alloc_host(max_slot_bytes, "expert_cache.promote_stage" + std::to_string(i));
            slot_patch_host_[i] = dev.alloc_host(2ull * sizeof(kern::MoESlot),
                                                 "expert_cache.slot_patch" + std::to_string(i));
            ev_stage_done_[i] = dev.make_event();
        }
    }

    for (uint32_t il = 0; il < n_layers_; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const uint32_t n_res = n_res_per_layer[il];
        const uint64_t lslot_b = metas_[il].slot_bytes;
        uint8_t* layer_base = static_cast<uint8_t*>(layer_slabs_[il].dev);

        // Rank experts by profile count descending (ties broken by lowest expert id)
        std::vector<uint32_t> order(n_experts_);
        std::iota(order.begin(), order.end(), 0u);
        if (plan_.used_profile) {
            std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                return prof_counts[il][a] > prof_counts[il][b];
            });
        }

        host_slots_[il].assign(size_t(n_experts_) + 1u, kern::MoESlot{});
        resident_list_[il].reserve(n_res);

        const uint64_t ps = uint64_t(::sysconf(_SC_PAGESIZE));
        const uint64_t psm = (ps ? ps : 4096ull) - 1ull;
        auto drop_interior = [&](const uint8_t* ptr, uint64_t bytes) {
            if (!ptr || bytes < ps * 2ull) return;
            const uintptr_t lo = (reinterpret_cast<uintptr_t>(ptr) + psm) & ~psm;
            const uintptr_t hi = (reinterpret_cast<uintptr_t>(ptr) + bytes) & ~psm;
            if (hi > lo) {
#ifdef MADV_PAGEOUT
                // Reclaim clean file-backed OS page cache for VRAM-resident experts so
                // cold host-RAM experts are not evicted under memory pressure.
                ::madvise(reinterpret_cast<void*>(lo), size_t(hi - lo), MADV_PAGEOUT);
#else
                ::madvise(reinterpret_cast<void*>(lo), size_t(hi - lo), MADV_DONTNEED);
#endif
            }
        };

        for (uint32_t i = 0; i < n_res; ++i) {
            const uint32_t e = order[i];
            const int32_t slot_id = int32_t(i);
            uint8_t* dev_slot_ptr = layer_base + uint64_t(slot_id) * lslot_b;

            pack_expert_host(il, e, promote_stage_[0].host);
            dev.memcpy_h2d(dev_slot_ptr, promote_stage_[0].host, lslot_b);

            // Release resident expert's duplicate host mmap pages so they don't consume RAM
            // or evict cold experts (interior pages only to avoid boundary cold neighbors).
            const auto& he = host_experts_[il][e];
            drop_interior(he.gate, metas_[il].gate_bytes);
            drop_interior(he.up, metas_[il].up_bytes);
            drop_interior(he.down, metas_[il].down_bytes);

            host_slots_[il][e] = make_staged_slot(il, e, dev_slot_ptr);
            resident_mask_[il][e] = 1u;
            slot_of_[il][e] = slot_id;
            resident_list_[il].push_back(e);
            if (plan_.used_profile && prof_counts[il][e] > 0u) {
                // Seed LFU slightly from profile (with a 4.0 floor matching unprofiled residents)
                // so initial hot set is protected from single-token noise.
                lfu_freq_[il][e] = std::max(4.0f, std::min(50.0f, float(prof_counts[il][e]) * 0.1f + 2.0f));
            } else {
                lfu_freq_[il][e] = 4.0f;
            }
        }

        host_slots_[il][n_experts_] = metas_[il].shared_slot;
        layer_cold_count_[il] = n_experts_ - n_res;

        const uint64_t sb = uint64_t(host_slots_[il].size()) * sizeof(kern::MoESlot);
        slots_dev_[il] = dev.alloc(sb, "moe_slots." + p, rt::MemClass::Expert);
        dev.memcpy_h2d(slots_dev_[il].dev, host_slots_[il].data(), sb);
    }

    // Phase 3 anonymous cold store (GGUF, quant-agnostic byte copy): copy every
    // cold expert's gate/up/down + side arrays into one anonymous block and
    // repoint host_experts_[il][e] at it, then drop the source file-backed
    // pages. Per-expert layout (sequential, block 64-aligned):
    //   gate[gate_bytes] up[up_bytes] down[down_bytes]
    //   side_gate[side_stride_gate*4] side_up[...] side_down[...]
    // Resident experts keep VRAM slots/original host pointers; metas_ VRAM
    // offsets and dev_side_* are untouched (pack/promotion read via the
    // repointed host_experts_, so both see the anon copy).
    if (host_cold_anon && plan_.cold_experts > 0u) {
        struct ColdGguf { uint32_t il, e; uint64_t bytes; };
        std::vector<ColdGguf> cold_list;
        cold_list.reserve(plan_.cold_experts);
        uint64_t cold_host_bytes_mask = 0ull;
        for (uint32_t il = 0; il < n_layers_; ++il) {
            const uint64_t eb = gguf_cold_expert_store_bytes(metas_[il]);
            for (uint32_t e = 0; e < n_experts_; ++e) {
                if (resident_mask_[il][e] == 0u) {
                    cold_list.push_back(ColdGguf{il, e, eb});
                    cold_host_bytes_mask += eb;
                }
            }
        }
        // Authoritative size from the placed resident mask (equals the
        // pre-slab count-based sum unless placement changed).
        plan_.cold_host_store_bytes = cold_host_bytes_mask;
        throw_if_cold_exceeds_host_budget(cold_host_bytes_mask, plan_);

        if (cold_host_bytes_mask > 0ull) {
            auto host_expert_ptr = [&](uint32_t il, uint32_t e) -> cpu::HostExpert* {
                if (il < host_experts_.size() && e < host_experts_[il].size()) {
                    return &host_experts_[il][e];
                }
                return nullptr;
            };
            // Validate gate/up/down BEFORE allocating/copying/repointing, so a
            // malformed cold expert fails with no partial state (FITQ parity).
            // Side arrays are best-effort: a null host side pointer with a
            // nonzero meta stride is left null (scalar-absent semantics).
            for (const auto& ci : cold_list) {
                const auto& m = metas_[ci.il];
                cpu::HostExpert* he = host_expert_ptr(ci.il, ci.e);
                auto check_comp = [&](const uint8_t* src, uint64_t nb, const char* name) {
                    if (nb == 0ull) return;
                    if (!src) {
                        std::ostringstream msg;
                        msg << "expert_cache: cold expert layer " << ci.il << " expert " << ci.e
                            << " component " << name << " (" << nb
                            << " bytes) has a null source pointer";
                        throw std::runtime_error(msg.str());
                    }
                };
                check_comp(he ? he->gate : nullptr, m.gate_bytes, "gate");
                check_comp(he ? he->up : nullptr, m.up_bytes, "up");
                check_comp(he ? he->down : nullptr, m.down_bytes, "down");
            }

            const bool pre_mlock_ok = can_mlock_cold_store_pre(cold_host_bytes_mask);
            void* block = alloc_anon_cold_store(cold_host_bytes_mask);
            auto* base = static_cast<uint8_t*>(block);

            uint64_t cursor = 0ull;
            for (const auto& ci : cold_list) {
                const auto& m = metas_[ci.il];
                uint8_t* dst = base + cursor;
                cursor += ci.bytes;
                cpu::HostExpert* he = host_expert_ptr(ci.il, ci.e);
                if (!he) continue;  // all-zero expert (validated above)

                copy_gguf_expert_to_cold_slot(m, orig_host_experts_[ci.il][ci.e], *he, dst);
                cold_store_slot_[ci.il][ci.e] = dst;
            }

            cold_host_store_ = block;
            cold_host_store_alloc_ = cold_host_bytes_mask;
            plan_.cold_store_anon = true;
            // Default OFF; opt-in only via EMBER_MLOCK_COLD=1 with verified RAM/swap headroom.
            cold_store_mlocked_ =
                pre_mlock_ok && try_mlock_cold_store_post(block, cold_host_bytes_mask);
        }
    }

    const char* wc_env = std::getenv("EMBER_WARM_COLD");
    const bool want_warm_cold =
        warm_cold_experts || (wc_env && wc_env[0] != '\0' && std::strcmp(wc_env, "0") != 0);
    if (want_warm_cold && !plan_.cold_store_anon && plan_.cold_experts > 0u) {
        // Pre-fault ONLY cold experts into host page cache using <= 8 threads so decode
        // starts with zero major faults while keeping safe RAM headroom (larger on unified APUs).
        const uint64_t live_avail = read_host_mem_available();
        uint64_t safety_floor = 2560ull << 20;
        if (dev.info().integrated && live_avail > 0ull) {
            safety_floor = std::max<uint64_t>(safety_floor, live_avail / 8ull);
        }
        const uint64_t warm_budget =
            (live_avail == 0ull)
                ? plan_.cold_experts_bytes
                : ((live_avail > safety_floor)
                       ? (live_avail - safety_floor)
                       : 0ull);

        struct ColdItem {
            uint32_t il;
            uint32_t e;
            uint64_t hits;
            uint64_t bytes;
        };
        std::vector<ColdItem> cold_items;
        cold_items.reserve(plan_.cold_experts);
        for (uint32_t il = 0; il < n_layers_; ++il) {
            const uint64_t eb =
                metas_[il].gate_bytes + metas_[il].up_bytes + metas_[il].down_bytes;
            for (uint32_t e = 0; e < n_experts_; ++e) {
                if (resident_mask_[il][e] == 0u) {
                    cold_items.push_back(ColdItem{il, e, prof_counts[il][e], eb});
                }
            }
        }
        if (plan_.used_profile) {
            std::stable_sort(cold_items.begin(), cold_items.end(),
                             [](const ColdItem& a, const ColdItem& b) {
                                 return a.hits > b.hits;
                             });
        }

        std::vector<ColdItem> to_warm;
        to_warm.reserve(cold_items.size());
        uint64_t sel_bytes = 0ull;
        for (const auto& ci : cold_items) {
            if (sel_bytes + ci.bytes > warm_budget) continue;
            sel_bytes += ci.bytes;
            to_warm.push_back(ci);
        }

        if (!to_warm.empty()) {
            const auto t_w0 = std::chrono::steady_clock::now();
            const uint64_t ps = std::max<uint64_t>(4096ull, uint64_t(::sysconf(_SC_PAGESIZE)));
            const uint32_t hw = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
            const uint32_t n_thr = std::min<uint32_t>(8u, std::min<uint32_t>(hw, uint32_t(to_warm.size())));
            std::atomic<size_t> next_idx{0};
            std::atomic<uint64_t> sink_acc{0};
            auto worker = [&]() {
                uint64_t local_acc = 0;
                auto touch = [&](const uint8_t* ptr, uint64_t len) {
                    if (!ptr || len == 0) return;
                    for (uint64_t off = 0; off < len; off += ps) {
                        local_acc += ptr[off];
                    }
                    local_acc += ptr[len - 1];
                };
                for (;;) {
                    const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= to_warm.size()) break;
                    const ColdItem& ci = to_warm[idx];
                    const auto& he = host_experts_[ci.il][ci.e];
                    const auto& m = metas_[ci.il];
                    touch(he.gate, m.gate_bytes);
                    touch(he.up, m.up_bytes);
                    touch(he.down, m.down_bytes);
                }
                sink_acc.fetch_add(local_acc, std::memory_order_relaxed);
            };
            std::vector<std::thread> threads;
            threads.reserve(n_thr > 1u ? n_thr - 1u : 0u);
            for (uint32_t t = 1; t < n_thr; ++t) threads.emplace_back(worker);
            worker();
            for (auto& th : threads) th.join();
            (void)sink_acc.load(std::memory_order_relaxed);

            const auto t_w1 = std::chrono::steady_clock::now();
            warmed_cold_experts_ = uint32_t(to_warm.size());
            warmed_cold_bytes_ = sel_bytes;
            warm_cold_ms_ = std::chrono::duration<double, std::milli>(t_w1 - t_w0).count();
        }
    }
}

void ExpertCache::flush_promotions(rt::StreamHandle copy_stream) {
    if (promote_inflight_ && dev_) {
        dev_->sync_stream(copy_stream);
        promote_inflight_ = false;
        stage_inflight_[0] = false;
        stage_inflight_[1] = false;
    }
}

void ExpertCache::tick_step() {
    tick_step_used_ = true;
    ++decay_ticks_;
    if ((decay_ticks_ & 255ull) == 0ull) {
        for (uint32_t l = 0; l < n_layers_; ++l) {
            for (float& f : lfu_freq_[l]) f *= 0.92f;
        }
    }
}

void ExpertCache::record_gpu_hits(uint64_t n_hits) {
    gpu_hits_ += n_hits;
}

bool ExpertCache::record_and_maybe_promote(uint32_t il, const int32_t* ids, uint32_t n_ids,
                                           rt::StreamHandle copy_stream,
                                           rt::EventHandle after_compute_ev,
                                           rt::EventHandle promote_done_ev) {
    if (il >= n_layers_ || n_ids == 0u) return false;

    auto& freq = lfu_freq_[il];
    auto& hits = profile_hits_[il];
    const auto& rmask = resident_mask_[il];

    int32_t hottest_cold = -1;
    float hottest_cold_freq = 0.0f;

    for (uint32_t i = 0; i < n_ids; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || uint32_t(e) >= n_experts_) continue;
        freq[uint32_t(e)] += 1.0f;
        hits[uint32_t(e)] += 1u;
        if (rmask[uint32_t(e)] != 0u) {
            ++gpu_hits_;
        } else {
            ++cpu_misses_;
            if (freq[uint32_t(e)] > hottest_cold_freq) {
                hottest_cold_freq = freq[uint32_t(e)];
                hottest_cold = e;
            }
        }
    }

    // Periodic exponential decay across all layers every 256 steps.
    // When tick_step() is used by the engine, decay_ticks_ advances once per step
    // unconditionally; otherwise (legacy unit tests) fall back to layer-0 tracking.
    if (!tick_step_used_ && il == 0u) {
        ++decay_ticks_;
        if ((decay_ticks_ & 255ull) == 0ull) {
            for (uint32_t l = 0; l < n_layers_; ++l) {
                for (float& f : lfu_freq_[l]) f *= 0.92f;
            }
        }
    }

    if (!online_lfu_ || plan_.all_resident || hottest_cold < 0 || resident_list_[il].empty()) {
        return false;
    }
    if (!promotion_allowed(this, il, n_layers_, decay_ticks_, promotions_,
                           gpu_hits_, cpu_misses_, plan_.used_profile)) {
        return false;
    }
    if (is_fitq_) {
        const bool promoted = promote_fitq(il, uint32_t(hottest_cold), hottest_cold_freq,
                                           copy_stream, after_compute_ev, promote_done_ev);
        if (promoted) {
            note_promotion(this, il, n_layers_, decay_ticks_);
        }
        return promoted;
    }

    // Find coldest resident victim in layer `il` (deterministic lowest-id tie-break)
    uint32_t vic_pos = 0u;
    uint32_t vic_e = resident_list_[il][0];
    float vic_freq = freq[vic_e];
    for (uint32_t i = 1; i < resident_list_[il].size(); ++i) {
        const uint32_t re = resident_list_[il][i];
        const float rf = freq[re];
        if (rf < vic_freq || (rf == vic_freq && re < vic_e)) {
            vic_freq = rf;
            vic_e = re;
            vic_pos = i;
        }
    }

    // Hysteresis prevents thrashing on one-off cold experts
    if (hottest_cold_freq < vic_freq * 1.5f + 3.0f) {
        return false;
    }

    const uint32_t s_idx = promote_stage_idx_;
    // Wait only if this ring slot's prior copy hasn't finished yet
    if (stage_inflight_[s_idx]) {
        if (ev_stage_done_[s_idx]) {
            dev_->sync_event(ev_stage_done_[s_idx]);
        } else {
            dev_->sync_stream(copy_stream);
        }
        stage_inflight_[s_idx] = false;
    }

    const uint32_t cold_e = uint32_t(hottest_cold);
    const int32_t slab_slot = slot_of_[il][vic_e];
    auto* dev_slot_ptr = static_cast<uint8_t*>(layer_slabs_[il].dev) +
                         uint64_t(slab_slot) * metas_[il].slot_bytes;

    // Stage cold expert weights into pinned host buffer
    pack_expert_host(il, cold_e, promote_stage_[s_idx].host);

    // 1:1 swap in anonymous cold store: recycle cold_e's anon slot for vic_e so
    // evicted experts stay in anon RAM instead of re-faulting file-backed mmap.
    if (cold_host_store_ != nullptr &&
        il < cold_store_slot_.size() &&
        cold_e < cold_store_slot_[il].size() &&
        vic_e < cold_store_slot_[il].size()) {
        uint8_t* slot_ptr = cold_store_slot_[il][cold_e];
        if (slot_ptr != nullptr &&
            il < orig_host_experts_.size() &&
            vic_e < orig_host_experts_[il].size() &&
            cold_e < orig_host_experts_[il].size()) {
            copy_gguf_expert_to_cold_slot(metas_[il], orig_host_experts_[il][vic_e],
                                          host_experts_[il][vic_e], slot_ptr);
            cold_store_slot_[il][vic_e] = slot_ptr;
            host_experts_[il][cold_e] = orig_host_experts_[il][cold_e];
            cold_store_slot_[il][cold_e] = nullptr;
        }
    }

    // Wait for compute_stream to finish layer `il` before overwriting victim's VRAM slot!
    if (after_compute_ev) {
        dev_->wait_event(copy_stream, after_compute_ev);
    }
    dev_->memcpy_h2d(dev_slot_ptr, promote_stage_[s_idx].host, metas_[il].slot_bytes, copy_stream);

    // Update host & device MoESlot table entries for vic_e (null) and cold_e (new ptrs)
    host_slots_[il][vic_e] = kern::MoESlot{};
    host_slots_[il][cold_e] = make_staged_slot(il, cold_e, dev_slot_ptr);

    auto* patch = static_cast<kern::MoESlot*>(slot_patch_host_[s_idx].host);
    patch[0] = host_slots_[il][vic_e];
    patch[1] = host_slots_[il][cold_e];
    auto* dev_tbl = static_cast<kern::MoESlot*>(slots_dev_[il].dev);
    dev_->memcpy_h2d(dev_tbl + vic_e, &patch[0], sizeof(kern::MoESlot), copy_stream);
    dev_->memcpy_h2d(dev_tbl + cold_e, &patch[1], sizeof(kern::MoESlot), copy_stream);
    if (ev_stage_done_[s_idx]) {
        dev_->record_event(ev_stage_done_[s_idx], copy_stream);
    }
    if (promote_done_ev) {
        dev_->record_event(promote_done_ev, copy_stream);
    }

    resident_mask_[il][vic_e] = 0u;
    resident_mask_[il][cold_e] = 1u;
    slot_of_[il][vic_e] = -1;
    slot_of_[il][cold_e] = slab_slot;
    resident_list_[il][vic_pos] = cold_e;
    stage_inflight_[s_idx] = true;
    promote_stage_idx_ = s_idx ^ 1u;
    promote_inflight_ = true;
    ++promotions_;
    note_promotion(this, il, n_layers_, decay_ticks_);
    return true;
}

void ExpertCache::init_fitq(rt::Device& dev, const ModelSpec& spec,
                            const std::vector<LayerFitqExpertMeta>& fitq_metas,
                            const std::vector<std::vector<cpu::FitqCpuExpert>>& host_fitq_experts,
                            double vram_cap_gib, uint64_t vram_reserve_mib,
                            uint64_t prefill_headroom_bytes,
                            const std::string& profile_path, bool online_lfu,
                            bool warm_cold_experts,
                            uint64_t host_budget_bytes,
                            uint64_t host_kv_reserved_bytes,
                            bool host_cold_anon,
                            uint64_t pre_kv_mem_avail_bytes) {
    release();
    plan_ = ExpertPlacementPlan{};  // drop any stale fields from a previous init
    is_fitq_ = true;
    dev_ = &dev;
    n_layers_ = spec.n_layers;
    n_experts_ = spec.n_experts;
    online_lfu_ = online_lfu;
    fitq_metas_ = fitq_metas;
    host_fitq_experts_ = host_fitq_experts;
    orig_fitq_metas_.resize(n_layers_);
    for (uint32_t il = 0; il < n_layers_; ++il) {
        if (il < fitq_metas_.size()) {
            orig_fitq_metas_[il] = fitq_metas_[il].experts;
        }
    }
    orig_host_fitq_experts_ = host_fitq_experts_;
    fitq_cold_off_.assign(n_layers_, std::vector<uint64_t>(n_experts_, 0ull));
    fitq_cold_len_.assign(n_layers_, std::vector<uint64_t>(n_experts_, 0ull));
    fitq_cold_free_.clear();

    uint64_t free_b = 0, total_b = 0;
    dev.vram_usage(free_b, total_b);
    if (dev.is_null() && null_vram_free_override_ > 0ull) {
        free_b = null_vram_free_override_;
        total_b = (null_vram_total_override_ >= free_b) ? null_vram_total_override_ : free_b;
    }
    const uint64_t tracked_total = dev.tracker().live_bytes();
    const uint64_t tracked_pinned = dev.tracker().live_bytes(rt::MemClass::PinnedHost);
    const uint64_t used_vram = (tracked_total > tracked_pinned) ? (tracked_total - tracked_pinned) : 0ull;

    uint64_t reserve_b = 0ull;
    if (vram_reserve_mib > 0u) {
        reserve_b = vram_reserve_mib << 20;
    } else if (dev.info().is_wsl) {
        const uint64_t wsl_default = 1536ull << 20;
        reserve_b = (total_b > 0ull) ? std::min<uint64_t>(wsl_default, total_b / 6ull) : wsl_default;
    } else {
        const uint64_t native_default = 1024ull << 20;
        reserve_b = (total_b > 0ull) ? std::min<uint64_t>(native_default, total_b / 8ull) : native_default;
    }

    uint64_t cap_b = 0ull;
    uint64_t effective_free = (free_b > reserve_b) ? (free_b - reserve_b) : 0ull;
    if (vram_cap_gib > 0.0) {
        cap_b = uint64_t(vram_cap_gib * double(1ull << 30));
        const uint64_t cap_avail = (cap_b > used_vram) ? (cap_b - used_vram) : 0ull;
        effective_free = std::min(effective_free, cap_avail);
    }

    uint64_t max_exp_bytes = 0ull;
    uint64_t all_experts_bytes = 0ull;
    for (uint32_t il = 0; il < n_layers_; ++il) {
        max_exp_bytes = std::max(max_exp_bytes, fitq_metas_[il].max_expert_bytes);
        all_experts_bytes += fitq_metas_[il].total_expert_bytes;
    }
    max_slot_bytes_ = max_exp_bytes;
    const uint64_t slot_tables_bytes =
        uint64_t(n_layers_) * uint64_t(n_experts_ + 1u) * sizeof(kern::FitqMoESlot);

    is_fitq_ = true;
    max_slot_bytes_ = max_exp_bytes;
    plan_.vram_total_bytes = total_b;
    plan_.vram_free_before_experts = free_b;
    plan_.vram_used_before_experts = used_vram;
    plan_.vram_cap_bytes = cap_b;
    plan_.vram_reserve_bytes = reserve_b;
    plan_.all_experts_bytes = all_experts_bytes;
    plan_.slot_bytes = max_exp_bytes;
    plan_.total_experts = n_layers_ * n_experts_;
    const uint64_t mem_avail =
        (pre_kv_mem_avail_bytes > 0ull) ? pre_kv_mem_avail_bytes : read_host_mem_available();
    plan_.host_mem_avail_bytes = mem_avail;

    // Phase 3 host budget (shared with init GGUF): 0 = auto; see resolve_host_budget.
    resolve_host_budget(plan_, host_budget_bytes, host_kv_reserved_bytes, mem_avail);

    const bool fits_all =
        (effective_free > slot_tables_bytes) &&
        (all_experts_bytes <= effective_free - slot_tables_bytes);

    host_fitq_slots_.assign(n_layers_, std::vector<kern::FitqMoESlot>(n_experts_ + 1u));
    slots_dev_.resize(n_layers_);
    resident_mask_.assign(n_layers_, std::vector<uint8_t>(n_experts_, 0u));
    slot_of_.assign(n_layers_, std::vector<int32_t>(n_experts_, -1));
    resident_list_.resize(n_layers_);
    layer_cold_count_.assign(n_layers_, 0u);
    lfu_freq_.assign(n_layers_, std::vector<float>(n_experts_, 0.0f));
    profile_hits_.assign(n_layers_, std::vector<uint64_t>(n_experts_, 0u));
    granule_owner_.resize(n_layers_);
    fitq_granule_start_.assign(n_layers_, std::vector<int32_t>(n_experts_, -1));
    fitq_granule_cnt_.assign(n_layers_, std::vector<uint32_t>(n_experts_, 0u));
    layer_granules_.assign(n_layers_, 0u);

    if (fits_all) {
        plan_.all_resident = true;
        plan_.prefill_headroom_bytes = 0;
        plan_.expert_budget_bytes = all_experts_bytes;
        plan_.resident_experts = plan_.total_experts;
        plan_.cold_experts = 0;
        plan_.cold_experts_bytes = 0;
        plan_.cold_host_store_bytes = 0;
        plan_.cold_store_anon = false;
        throw_if_host_kv_exceeds_budget(plan_, host_budget_bytes, mem_avail);

        if (all_experts_bytes > 0ull) {
            vram_slab_ = dev.alloc(all_experts_bytes, "expert_cache.fitq_all_slab", rt::MemClass::Expert);
            promote_stage_[0] = dev.alloc_host(std::max<uint64_t>(256ull, max_exp_bytes),
                                               "expert_cache.fitq_upload_stage");
        }
        auto* slab_base = static_cast<uint8_t*>(vram_slab_.dev);
        uint64_t cursor = 0ull;
        for (uint32_t il = 0; il < n_layers_; ++il) {
            for (uint32_t e = 0; e < n_experts_; ++e) {
                const auto& en = fitq_metas_[il].experts[e];
                pack_fitq_expert_host(il, e, promote_stage_[0].host);
                dev.memcpy_h2d(slab_base + cursor, promote_stage_[0].host, en.packed_bytes, nullptr);
                dev.sync_device();

                // Reclaim clean file-backed OS page cache once VRAM upload finishes so
                // 100%-resident FITQ models do not leave dead RssFile attached to the process.
                drop_interior_pages(en.gu_data, en.gu_data_bytes);
                drop_interior_pages(en.dn_data, en.dn_data_bytes);
                drop_interior_pages(en.gu_s_row, en.gu_s_row_bytes);
                drop_interior_pages(en.dn_s_row, en.dn_s_row_bytes);
                drop_interior_pages(en.gu_out_signs, en.gu_out_signs_bytes);
                drop_interior_pages(en.dn_out_signs, en.dn_out_signs_bytes);
                drop_interior_pages(en.dn_in_signs, en.dn_in_signs_bytes);

                host_fitq_slots_[il][e] = make_fitq_staged_slot(il, e, slab_base + cursor);
                resident_mask_[il][e] = 1u;
                resident_list_[il].push_back(e);
                cursor += en.packed_bytes;
            }
            const uint64_t tbl_b = uint64_t(n_experts_ + 1u) * sizeof(kern::FitqMoESlot);
            slots_dev_[il] = dev.alloc(tbl_b, "blk." + std::to_string(il) + ".fitq_slots",
                                       rt::MemClass::Expert);
            dev.memcpy_h2d(slots_dev_[il].dev, host_fitq_slots_[il].data(), tbl_b, nullptr);
        }
        dev.sync_device();
        if (promote_stage_[0].host) {
            dev.free_host(promote_stage_[0]);
            promote_stage_[0] = {};
        }
        return;
    }

    // Hybrid 256 KiB granule mode
    plan_.all_resident = false;
    plan_.prefill_headroom_bytes = prefill_headroom_bytes;
    const uint64_t overhead = prefill_headroom_bytes + slot_tables_bytes;
    const uint64_t budget = (effective_free > overhead) ? (effective_free - overhead) : 0ull;
    plan_.expert_budget_bytes = budget;

    std::vector<std::vector<uint64_t>> prof_counts(n_layers_, std::vector<uint64_t>(n_experts_, 0u));
    if (!profile_path.empty()) {
        load_profile(profile_path, prof_counts);
        plan_.used_profile = true;
    }

    // Build per-layer priority order and distribute 256 KiB granules round-robin across layers.
    std::vector<std::vector<uint32_t>> order(n_layers_, std::vector<uint32_t>(n_experts_));
    for (uint32_t il = 0; il < n_layers_; ++il) {
        std::iota(order[il].begin(), order[il].end(), 0u);
        if (plan_.used_profile) {
            std::stable_sort(order[il].begin(), order[il].end(), [&](uint32_t a, uint32_t b) {
                return prof_counts[il][a] > prof_counts[il][b];
            });
        } else {
            // Unprofiled mixed-precision FITQ: pack smaller experts into VRAM first to maximize
            // resident expert count (and minimize cold-expert miss rate) for the same VRAM budget.
            std::stable_sort(order[il].begin(), order[il].end(), [&](uint32_t a, uint32_t b) {
                return fitq_metas_[il].experts[a].packed_bytes <
                       fitq_metas_[il].experts[b].packed_bytes;
            });
        }
    }

    uint64_t slab_bytes = 0ull;
    uint32_t total_resident = 0u;
    std::vector<uint32_t> n_res_per_layer(n_layers_, 0u);
    if (budget >= kFitqGranule && n_layers_ > 0u) {
        if (plan_.used_profile) {
            // Global frequency-per-byte greedy allocation across all layers.
            struct FitqCand {
                uint32_t il;
                uint32_t e;
                uint64_t cnt;
                uint32_t need_granules;
                uint64_t gbytes;
                double   density;
            };
            std::vector<FitqCand> cands;
            cands.reserve(size_t(n_layers_) * n_experts_);
            for (uint32_t il = 0; il < n_layers_; ++il) {
                for (uint32_t e = 0; e < n_experts_; ++e) {
                    const uint32_t ng = fitq_metas_[il].experts[e].need_granules;
                    const uint64_t gb = uint64_t(ng) * kFitqGranule;
                    const uint64_t c = prof_counts[il][e];
                    cands.push_back(FitqCand{il, e, c, ng, gb, double(c) / double(std::max<uint64_t>(1ull, gb))});
                }
            }
            std::stable_sort(cands.begin(), cands.end(), [](const FitqCand& a, const FitqCand& b) {
                if (a.density != b.density) return a.density > b.density;
                if (a.cnt != b.cnt) return a.cnt > b.cnt;
                if (a.gbytes != b.gbytes) return a.gbytes < b.gbytes;
                if (a.il != b.il) return a.il < b.il;
                return a.e < b.e;
            });
            std::vector<std::vector<uint8_t>> picked(n_layers_, std::vector<uint8_t>(n_experts_, 0u));
            for (const auto& c : cands) {
                if (slab_bytes + c.gbytes <= budget) {
                    slab_bytes += c.gbytes;
                    layer_granules_[c.il] += c.need_granules;
                    ++n_res_per_layer[c.il];
                    ++total_resident;
                    picked[c.il][c.e] = 1u;
                }
            }
            // Reorder order[il] so picked experts come first [0..n_res_per_layer[il]), cold after.
            for (uint32_t il = 0; il < n_layers_; ++il) {
                std::stable_partition(order[il].begin(), order[il].end(), [&](uint32_t e) {
                    return picked[il][e] != 0u;
                });
            }
        } else {
            uint32_t rank = 0u;
            while (rank < n_experts_) {
                bool any = false;
                for (uint32_t il = 0; il < n_layers_; ++il) {
                    const uint32_t e = order[il][rank];
                    const uint64_t gbytes = uint64_t(fitq_metas_[il].experts[e].need_granules) * kFitqGranule;
                    if (slab_bytes + gbytes <= budget) {
                        slab_bytes += gbytes;
                        layer_granules_[il] += fitq_metas_[il].experts[e].need_granules;
                        ++n_res_per_layer[il];
                        ++total_resident;
                        any = true;
                    }
                }
                if (!any) break;
                ++rank;
            }
        }
    }

    plan_.resident_experts = total_resident;
    plan_.cold_experts = plan_.total_experts - total_resident;

    // Phase 3: the cold set is every expert ranked at/after n_res_per_layer[il]
    // in order[il]. Its packed size (Entry layout incl. s_row/signs) is what the
    // anonymous store must hold; check it against the host budget allowance
    // BEFORE any VRAM allocation/upload so an over-budget load fails cleanly.
    std::vector<std::pair<uint32_t, uint32_t>> cold_list;
    cold_list.reserve(plan_.cold_experts);
    uint64_t cold_host_bytes = 0ull;
    for (uint32_t il = 0; il < n_layers_; ++il) {
        for (uint32_t r = n_res_per_layer[il]; r < n_experts_; ++r) {
            const uint32_t e = order[il][r];
            cold_list.emplace_back(il, e);
            cold_host_bytes += fitq_metas_[il].experts[e].packed_bytes;
        }
    }
    plan_.cold_host_store_bytes = cold_host_bytes;
    if (host_cold_anon) {
        if (cold_host_bytes > 0ull) {
            throw_if_cold_exceeds_host_budget(cold_host_bytes, plan_);
        } else {
            throw_if_host_kv_exceeds_budget(plan_, host_budget_bytes, mem_avail);
        }
    } else {
        throw_if_host_kv_exceeds_budget(plan_, host_budget_bytes, mem_avail);
    }

    layer_slab_bytes_.assign(n_layers_, 0ull);
    layer_slabs_.resize(n_layers_);
    borrowed_layers_.clear();
    borrowed_layer_mask_.assign(n_layers_, 0u);
    all_cold_mask_.assign(n_experts_, 0u);
    if (slab_bytes > 0ull) {
        for (uint32_t il = 0; il < n_layers_; ++il) {
            const uint64_t lb = uint64_t(layer_granules_[il]) * kFitqGranule;
            layer_slab_bytes_[il] = lb;
            if (lb > 0ull) {
                layer_slabs_[il] = dev.alloc(lb,
                                             "expert_cache.fitq_slab.blk." + std::to_string(il),
                                             rt::MemClass::Expert);
            }
        }
        const uint64_t stage_bytes = std::max<uint64_t>(256ull, max_exp_bytes);
        for (int i = 0; i < 2; ++i) {
            promote_stage_[i] =
                dev.alloc_host(stage_bytes, "expert_cache.fitq_promote_stage" + std::to_string(i));
            slot_patch_host_[i] = dev.alloc_host(64ull * sizeof(kern::FitqMoESlot),
                                                 "expert_cache.fitq_slot_patch" + std::to_string(i));
            ev_stage_done_[i] = dev.make_event();
        }
    }

    uint64_t cold_bytes_exact = 0ull;

    for (uint32_t il = 0; il < n_layers_; ++il) {
        granule_owner_[il].assign(layer_granules_[il], -1);
        auto* layer_base = static_cast<uint8_t*>(layer_slabs_[il].dev);

        uint32_t g_cur = 0u;
        const uint32_t k_res = n_res_per_layer[il];
        for (uint32_t r = 0; r < k_res; ++r) {
            const uint32_t e = order[il][r];
            const auto& en = fitq_metas_[il].experts[e];
            void* dev_slot_ptr = layer_base + uint64_t(g_cur) * kFitqGranule;
            pack_fitq_expert_host(il, e, promote_stage_[0].host);
            dev.memcpy_h2d(dev_slot_ptr, promote_stage_[0].host, en.packed_bytes, nullptr);
            dev.sync_device();

            // Release the resident expert's duplicate host mmap pages; the VRAM copy is
            // authoritative. The dense init path already does this; FITQ did not, leaving
            // ~16 GiB of clean file pages competing with the cold-expert set.
            drop_interior_pages(en.gu_data, en.gu_data_bytes);
            drop_interior_pages(en.dn_data, en.dn_data_bytes);
            drop_interior_pages(en.gu_s_row, en.gu_s_row_bytes);
            drop_interior_pages(en.dn_s_row, en.dn_s_row_bytes);
            drop_interior_pages(en.gu_out_signs, en.gu_out_signs_bytes);
            drop_interior_pages(en.dn_out_signs, en.dn_out_signs_bytes);
            drop_interior_pages(en.dn_in_signs, en.dn_in_signs_bytes);

            host_fitq_slots_[il][e] = make_fitq_staged_slot(il, e, dev_slot_ptr);
            resident_mask_[il][e] = 1u;
            fitq_granule_start_[il][e] = int32_t(g_cur);
            fitq_granule_cnt_[il][e] = en.need_granules;
            for (uint32_t g = 0; g < en.need_granules; ++g) {
                granule_owner_[il][g_cur + g] = int32_t(e);
            }
            resident_list_[il].push_back(e);
            g_cur += en.need_granules;
            if (plan_.used_profile && prof_counts[il][e] > 0u) {
                lfu_freq_[il][e] = float(prof_counts[il][e]);
            } else {
                lfu_freq_[il][e] = 4.0f;
            }
        }
        for (uint32_t r = k_res; r < n_experts_; ++r) {
            const uint32_t e = order[il][r];
            const auto& en = fitq_metas_[il].experts[e];
            cold_bytes_exact += en.gu_data_bytes + en.dn_data_bytes;
            if (plan_.used_profile && prof_counts[il][e] > 0u) {
                lfu_freq_[il][e] = float(prof_counts[il][e]);
            }
        }
        layer_cold_count_[il] = n_experts_ - k_res;

        const uint64_t tbl_b = uint64_t(n_experts_ + 1u) * sizeof(kern::FitqMoESlot);
        slots_dev_[il] = dev.alloc(tbl_b, "blk." + std::to_string(il) + ".fitq_slots",
                                   rt::MemClass::Expert);
        dev.memcpy_h2d(slots_dev_[il].dev, host_fitq_slots_[il].data(), tbl_b, nullptr);
    }
    plan_.cold_experts_bytes = cold_bytes_exact;
    dev.sync_device();

    // Phase 3 anonymous cold store: copy every cold expert's components into one
    // anonymous block at the Entry offsets, repoint the host views at it, then
    // drop the (now unreferenced) source file-backed pages. Resident experts keep
    // their VRAM slots and their original host pointers; the layer-shared
    // gu_in_signs pointer is deliberately left alone. The copy already faults
    // every anon page in, so warm_cold below only touches this store.
    if (host_cold_anon && !cold_list.empty() && cold_host_bytes > 0ull) {
        // Validate every copied component BEFORE allocating/copying/repointing,
        // so a malformed Entry fails with no partial state left behind.
        for (const auto& [il, e] : cold_list) {
            const auto& en = fitq_metas_[il].experts[e];
            auto check_comp = [&](uint64_t off, const void* src, uint64_t nb,
                                  const char* name) {
                if (nb == 0ull) return;
                if (!src || off + nb > en.packed_bytes) {
                    std::ostringstream msg;
                    msg << "expert_cache: cold expert layer " << il << " expert " << e
                        << " component " << name << " (offset " << off << ", " << nb
                        << " bytes) does not fit its packed_bytes=" << en.packed_bytes
                        << (src ? "" : "; null source pointer");
                    throw std::runtime_error(msg.str());
                }
            };
            check_comp(0ull,           en.gu_data,      en.gu_data_bytes,      "gu_data");
            check_comp(en.dn_data_off, en.dn_data,      en.dn_data_bytes,      "dn_data");
            check_comp(en.gu_srow_off, en.gu_s_row,     en.gu_s_row_bytes,     "gu_s_row");
            check_comp(en.dn_srow_off, en.dn_s_row,     en.dn_s_row_bytes,     "dn_s_row");
            check_comp(en.gu_os_off,   en.gu_out_signs, en.gu_out_signs_bytes, "gu_out_signs");
            check_comp(en.dn_os_off,   en.dn_out_signs, en.dn_out_signs_bytes, "dn_out_signs");
            check_comp(en.dn_is_off,   en.dn_in_signs,  en.dn_in_signs_bytes,  "dn_in_signs");
        }

        const bool pre_mlock_ok = can_mlock_cold_store_pre(cold_host_bytes);
        void* block = alloc_anon_cold_store(cold_host_bytes);
        auto* base = static_cast<uint8_t*>(block);

        uint64_t cursor = 0ull;
        for (const auto& [il, e] : cold_list) {
            auto& en = fitq_metas_[il].experts[e];
            const auto& orig_en = orig_fitq_metas_[il][e];
            // CPU view for this expert, if the caller supplied one (prod always does).
            cpu::FitqCpuExpert* ce = nullptr;
            const cpu::FitqCpuExpert* orig_ce = nullptr;
            if (il < host_fitq_experts_.size() && e < host_fitq_experts_[il].size()) {
                ce = &host_fitq_experts_[il][e];
            }
            if (il < orig_host_fitq_experts_.size() && e < orig_host_fitq_experts_[il].size()) {
                orig_ce = &orig_host_fitq_experts_[il][e];
            }
            const uint64_t off = cursor;
            const uint64_t len = orig_en.packed_bytes;
            uint8_t* dst = base + off;
            cursor += len;

            copy_fitq_expert_to_cold_slot(orig_en, en, orig_ce, ce, dst);
            fitq_cold_off_[il][e] = off;
            fitq_cold_len_[il][e] = len;
        }

        cold_host_store_ = block;
        cold_host_store_alloc_ = cold_host_bytes;
        plan_.cold_store_anon = true;
        // Default OFF; opt-in only via EMBER_MLOCK_COLD=1 with verified RAM/swap headroom.
        cold_store_mlocked_ =
            pre_mlock_ok && try_mlock_cold_store_post(block, cold_host_bytes);
    }

    const char* wc_env = std::getenv("EMBER_WARM_COLD");
    const bool want_warm_cold =
        warm_cold_experts || (wc_env && wc_env[0] != '\0' && std::strcmp(wc_env, "0") != 0);
    if (want_warm_cold && !plan_.cold_store_anon && plan_.cold_experts > 0u) {
        const auto t_w0 = std::chrono::steady_clock::now();
        const uint64_t live_avail = read_host_mem_available();
        const uint64_t safety_floor = 4ull << 30;
        const uint64_t warm_cap =
            (live_avail == 0ull)
                ? plan_.cold_experts_bytes
                : ((live_avail > safety_floor)
                       ? (live_avail - safety_floor)
                       : 0ull);
        struct ColdItem { uint32_t il, e; uint64_t hits, bytes; };
        std::vector<ColdItem> cold_items;
        cold_items.reserve(plan_.cold_experts);
        for (uint32_t il = 0; il < n_layers_; ++il) {
            for (uint32_t e = 0; e < n_experts_; ++e) {
                if (resident_mask_[il][e] == 0u) {
                    const auto& en = fitq_metas_[il].experts[e];
                    cold_items.push_back({il, e, prof_counts[il][e], en.gu_data_bytes + en.dn_data_bytes});
                }
            }
        }
        if (plan_.used_profile) {
            std::stable_sort(cold_items.begin(), cold_items.end(),
                             [](const ColdItem& a, const ColdItem& b) { return a.hits > b.hits; });
        }
        uint64_t sel_bytes = 0ull;
        std::vector<ColdItem> to_warm;
        for (const auto& ci : cold_items) {
            if (sel_bytes + ci.bytes > warm_cap) break;
            sel_bytes += ci.bytes;
            to_warm.push_back(ci);
        }
        if (!to_warm.empty()) {
            const uint32_t n_thr = std::min<uint32_t>(8u, uint32_t(to_warm.size()));
            std::atomic<uint32_t> next_idx{0u};
            std::atomic<uint64_t> sink_acc{0ull};
            std::vector<std::thread> threads;
            threads.reserve(n_thr);
            for (uint32_t t = 0u; t < n_thr; ++t) {
                threads.emplace_back([&]() {
                    uint64_t local = 0ull;
                    for (;;) {
                        const uint32_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                        if (idx >= to_warm.size()) break;
                        const auto& en = fitq_metas_[to_warm[idx].il].experts[to_warm[idx].e];
                        auto touch = [&](const void* ptr, uint64_t nb) {
                            const auto* p = static_cast<const volatile uint8_t*>(ptr);
                            for (uint64_t off = 0ull; off < nb; off += 4096ull) local += p[off];
                            if (nb > 0ull) local += p[nb - 1ull];
                        };
                        touch(en.gu_data, en.gu_data_bytes);
                        touch(en.dn_data, en.dn_data_bytes);
                    }
                    sink_acc.fetch_add(local, std::memory_order_relaxed);
                });
            }
            for (auto& th : threads) th.join();
            (void)sink_acc.load(std::memory_order_relaxed);
            const auto t_w1 = std::chrono::steady_clock::now();
            warmed_cold_experts_ = uint32_t(to_warm.size());
            warmed_cold_bytes_ = sel_bytes;
            warm_cold_ms_ = std::chrono::duration<double, std::milli>(t_w1 - t_w0).count();
        }
    }
}

void ExpertCache::free_fitq_cold_extent(uint64_t off, uint64_t len) {
    if (len == 0ull) return;
    auto it = std::lower_bound(fitq_cold_free_.begin(), fitq_cold_free_.end(), off,
                               [](const std::pair<uint64_t, uint64_t>& a, uint64_t b) {
                                   return a.first < b;
                               });
    it = fitq_cold_free_.insert(it, {off, len});
    if (it != fitq_cold_free_.begin()) {
        auto prev = std::prev(it);
        if (prev->first + prev->second == it->first) {
            prev->second += it->second;
            fitq_cold_free_.erase(it);
            it = prev;
        }
    }
    auto next = std::next(it);
    if (next != fitq_cold_free_.end() && it->first + it->second == next->first) {
        it->second += next->second;
        fitq_cold_free_.erase(next);
    }
}

bool ExpertCache::alloc_fitq_cold_extent(uint64_t need, uint64_t& out_off) {
    if (need == 0ull) return false;
    for (auto it = fitq_cold_free_.begin(); it != fitq_cold_free_.end(); ++it) {
        if (it->second >= need) {
            out_off = it->first;
            if (it->second == need) {
                fitq_cold_free_.erase(it);
            } else {
                it->first += need;
                it->second -= need;
            }
            return true;
        }
    }
    return false;
}

bool ExpertCache::promote_fitq(uint32_t il, uint32_t cold_e, float hottest_cold_freq,
                               rt::StreamHandle copy_stream, rt::EventHandle after_compute_ev,
                               rt::EventHandle promote_done_ev) {
    const auto& en = fitq_metas_[il].experts[cold_e];
    const uint32_t need_g = en.need_granules;
    const uint32_t lg = layer_granules_[il];
    if (need_g == 0u || need_g > lg) return false;

    const auto& owners = granule_owner_[il];
    const auto& freq = lfu_freq_[il];

    // 1. Check for a contiguous free run of >= need_g granules (0 evictions)
    int32_t best_g0 = -1;
    std::vector<uint32_t> best_victims;
    uint32_t free_run = 0u;
    for (uint32_t g = 0u; g < lg; ++g) {
        if (owners[g] < 0) {
            if (++free_run >= need_g) {
                best_g0 = int32_t(g + 1u - need_g);
                break;
            }
        } else {
            free_run = 0u;
        }
    }

    // 2. Otherwise find the coldest contiguous block span covering >= need_g granules
    if (best_g0 < 0) {
        float best_max_freq = 1e30f;
        float best_sum_freq = 1e30f;
        for (uint32_t g0 = 0u; g0 + need_g <= lg; ) {
            if (g0 > 0u && owners[g0] >= 0 && owners[g0] == owners[g0 - 1u]) {
                ++g0;
                continue;
            }
            uint32_t g1 = g0;
            float max_f = 0.0f;
            float sum_f = 0.0f;
            std::vector<uint32_t> vics;
            while (g1 < lg && (g1 - g0) < need_g) {
                const int32_t ow = owners[g1];
                if (ow < 0) {
                    ++g1;
                } else {
                    const uint32_t vc = fitq_granule_cnt_[il][uint32_t(ow)];
                    if (vc == 0u) {
                        static bool warned_zero = false;
                        if (!warned_zero) {
                            warned_zero = true;
                            std::fprintf(stderr,
                                         "[expert_cache] zero FITQ granule count at layer %u expert %d; skipping\n",
                                         il, ow);
                        }
                        ++g1;
                        continue;
                    }
                    const float vf = freq[uint32_t(ow)];
                    max_f = std::max(max_f, vf);
                    sum_f += vf;
                    vics.push_back(uint32_t(ow));
                    g1 += vc;
                }
            }
            if ((g1 - g0) >= need_g && !vics.empty() && vics.size() <= 63u) {
                if (max_f < best_max_freq || (max_f == best_max_freq && sum_f < best_sum_freq)) {
                    best_max_freq = max_f;
                    best_sum_freq = sum_f;
                    best_g0 = int32_t(g0);
                    best_victims = std::move(vics);
                }
            }
            if (owners[g0] >= 0) {
                const uint32_t vc0 = fitq_granule_cnt_[il][uint32_t(owners[g0])];
                if (vc0 == 0u) {
                    static bool warned_zero0 = false;
                    if (!warned_zero0) {
                        warned_zero0 = true;
                        std::fprintf(stderr,
                                     "[expert_cache] zero FITQ granule count at layer %u expert %d; advancing\n",
                                     il, owners[g0]);
                    }
                    ++g0;
                } else {
                    g0 += vc0;
                }
            } else {
                ++g0;
            }
        }
        if (best_g0 < 0 || hottest_cold_freq < best_max_freq * 1.5f + 3.0f) {
            return false;
        }
    }

    const uint32_t s_idx = promote_stage_idx_;
    if (stage_inflight_[s_idx]) {
        if (ev_stage_done_[s_idx]) {
            dev_->sync_event(ev_stage_done_[s_idx]);
        } else {
            dev_->sync_stream(copy_stream);
        }
        stage_inflight_[s_idx] = false;
    }

    void* dev_slot_ptr = static_cast<uint8_t*>(layer_slabs_[il].dev) +
                         uint64_t(best_g0) * kFitqGranule;
    pack_fitq_expert_host(il, cold_e, promote_stage_[s_idx].host);

    // Recycle cold_e's anonymous cold-store extent for evicted victim(s), and
    // return any large unallocated interior pages back to the OS.
    if (cold_host_store_ != nullptr) {
        if (il < fitq_cold_len_.size() && cold_e < fitq_cold_len_[il].size() &&
            fitq_cold_len_[il][cold_e] > 0ull) {
            free_fitq_cold_extent(fitq_cold_off_[il][cold_e], fitq_cold_len_[il][cold_e]);
            fitq_cold_off_[il][cold_e] = 0ull;
            fitq_cold_len_[il][cold_e] = 0ull;
            if (il < orig_fitq_metas_.size() && cold_e < orig_fitq_metas_[il].size()) {
                fitq_metas_[il].experts[cold_e] = orig_fitq_metas_[il][cold_e];
            }
            if (il < host_fitq_experts_.size() && cold_e < host_fitq_experts_[il].size() &&
                il < orig_host_fitq_experts_.size() && cold_e < orig_host_fitq_experts_[il].size()) {
                host_fitq_experts_[il][cold_e] = orig_host_fitq_experts_[il][cold_e];
            }
        }

        auto* base = static_cast<uint8_t*>(cold_host_store_);
        for (uint32_t v : best_victims) {
            if (il >= orig_fitq_metas_.size() || v >= orig_fitq_metas_[il].size()) continue;
            const auto& v_orig = orig_fitq_metas_[il][v];
            uint64_t off = 0ull;
            if (v_orig.packed_bytes > 0ull && alloc_fitq_cold_extent(v_orig.packed_bytes, off)) {
                cpu::FitqCpuExpert* ce = nullptr;
                const cpu::FitqCpuExpert* orig_ce = nullptr;
                if (il < host_fitq_experts_.size() && v < host_fitq_experts_[il].size()) {
                    ce = &host_fitq_experts_[il][v];
                }
                if (il < orig_host_fitq_experts_.size() && v < orig_host_fitq_experts_[il].size()) {
                    orig_ce = &orig_host_fitq_experts_[il][v];
                }
                copy_fitq_expert_to_cold_slot(v_orig, fitq_metas_[il].experts[v],
                                              orig_ce, ce, base + off);
                fitq_cold_off_[il][v] = off;
                fitq_cold_len_[il][v] = v_orig.packed_bytes;
            }
        }

        if (!cold_store_mlocked_) {
            const uint64_t ps = uint64_t(::sysconf(_SC_PAGESIZE));
            const uint64_t psm = (ps ? ps : 4096ull) - 1ull;
            for (const auto& [f_off, f_len] : fitq_cold_free_) {
                if (f_len < (64ull << 10)) continue;
                const uintptr_t lo = (reinterpret_cast<uintptr_t>(base + f_off) + psm) & ~psm;
                const uintptr_t hi = (reinterpret_cast<uintptr_t>(base + f_off + f_len)) & ~psm;
                if (hi > lo) {
                    ::madvise(reinterpret_cast<void*>(lo), size_t(hi - lo), MADV_DONTNEED);
                }
            }
        }
    }

    if (after_compute_ev) dev_->wait_event(copy_stream, after_compute_ev);
    dev_->memcpy_h2d(dev_slot_ptr, promote_stage_[s_idx].host, en.packed_bytes, copy_stream);

    auto* patch = static_cast<kern::FitqMoESlot*>(slot_patch_host_[s_idx].host);
    auto* dev_tbl = static_cast<kern::FitqMoESlot*>(slots_dev_[il].dev);
    uint32_t p_idx = 0u;
    for (uint32_t v : best_victims) {
        const uint32_t vg0 = uint32_t(fitq_granule_start_[il][v]);
        const uint32_t vgc = fitq_granule_cnt_[il][v];
        for (uint32_t g = 0u; g < vgc; ++g) granule_owner_[il][vg0 + g] = -1;
        fitq_granule_start_[il][v] = -1;
        fitq_granule_cnt_[il][v] = 0u;
        resident_mask_[il][v] = 0u;
        host_fitq_slots_[il][v] = kern::FitqMoESlot{};
        patch[p_idx] = host_fitq_slots_[il][v];
        dev_->memcpy_h2d(dev_tbl + v, &patch[p_idx], sizeof(kern::FitqMoESlot), copy_stream);
        ++p_idx;
        auto it = std::find(resident_list_[il].begin(), resident_list_[il].end(), v);
        if (it != resident_list_[il].end()) resident_list_[il].erase(it);
    }

    host_fitq_slots_[il][cold_e] = make_fitq_staged_slot(il, cold_e, dev_slot_ptr);
    patch[p_idx] = host_fitq_slots_[il][cold_e];
    dev_->memcpy_h2d(dev_tbl + cold_e, &patch[p_idx], sizeof(kern::FitqMoESlot), copy_stream);
    if (ev_stage_done_[s_idx]) dev_->record_event(ev_stage_done_[s_idx], copy_stream);
    if (promote_done_ev) dev_->record_event(promote_done_ev, copy_stream);

    fitq_granule_start_[il][cold_e] = best_g0;
    fitq_granule_cnt_[il][cold_e] = need_g;
    for (uint32_t g = 0u; g < need_g; ++g) granule_owner_[il][uint32_t(best_g0) + g] = int32_t(cold_e);
    resident_mask_[il][cold_e] = 1u;
    resident_list_[il].push_back(cold_e);
    layer_cold_count_[il] = n_experts_ - uint32_t(resident_list_[il].size());
    stage_inflight_[s_idx] = true;
    promote_stage_idx_ = s_idx ^ 1u;
    promote_inflight_ = true;
    ++promotions_;
    return true;
}

uint64_t ExpertCache::borrow_vram(uint64_t need_bytes, rt::StreamHandle copy_stream) {
    if (!dev_ || need_bytes == 0ull || plan_.all_resident || layer_slabs_.empty()) {
        return 0ull;
    }
    flush_promotions(copy_stream);
    uint64_t freed = 0ull;
    const uint64_t slot_b = is_fitq_ ? sizeof(kern::FitqMoESlot) : sizeof(kern::MoESlot);
    static_assert(sizeof(kern::MoESlot) % sizeof(int32_t) == 0);
    static_assert(sizeof(kern::FitqMoESlot) % sizeof(int32_t) == 0);
    for (uint32_t idx = n_layers_; idx > 0u && freed < need_bytes; --idx) {
        const uint32_t il = idx - 1u;
        if (il >= layer_slabs_.size() || !layer_slabs_[il].dev || layer_slab_bytes_[il] == 0ull) {
            continue;
        }
        dev_->free(layer_slabs_[il]);
        borrowed_layers_.push_back(il);
        if (il < borrowed_layer_mask_.size()) {
            borrowed_layer_mask_[il] = 1u;
        }
        if (il < slots_dev_.size() && slots_dev_[il].dev && n_experts_ > 0u) {
            dev_->fill_i32(slots_dev_[il].dev, 0,
                           uint64_t(n_experts_) * (slot_b / sizeof(int32_t)), copy_stream);
        }
        freed += layer_slab_bytes_[il];
    }
    if (freed > 0ull) {
        dev_->sync_stream(copy_stream);
    }
    return freed;
}

void ExpertCache::restore_vram(rt::StreamHandle copy_stream) {
    if (!dev_ || borrowed_layers_.empty()) return;
    flush_promotions(copy_stream);
    uint32_t s_idx = promote_stage_idx_;
    for (uint32_t il : borrowed_layers_) {
        if (il >= layer_slabs_.size() || layer_slab_bytes_[il] == 0ull) continue;
        const std::string tag = (is_fitq_ ? "expert_cache.fitq_slab.blk." : "expert_cache.slab.blk.") +
                                std::to_string(il);
        layer_slabs_[il] = dev_->alloc(layer_slab_bytes_[il], tag, rt::MemClass::Expert);
        auto* layer_base = static_cast<uint8_t*>(layer_slabs_[il].dev);

        if (is_fitq_) {
            for (uint32_t e : resident_list_[il]) {
                const int32_t g0 = fitq_granule_start_[il][e];
                if (g0 < 0) continue;
                const auto& en = fitq_metas_[il].experts[e];
                void* dev_slot_ptr = layer_base + uint64_t(g0) * kFitqGranule;
                if (stage_inflight_[s_idx]) {
                    if (ev_stage_done_[s_idx]) dev_->sync_event(ev_stage_done_[s_idx]);
                    else dev_->sync_stream(copy_stream);
                    stage_inflight_[s_idx] = false;
                }
                pack_fitq_expert_host(il, e, promote_stage_[s_idx].host);
                dev_->memcpy_h2d(dev_slot_ptr, promote_stage_[s_idx].host, en.packed_bytes, copy_stream);
                if (ev_stage_done_[s_idx]) dev_->record_event(ev_stage_done_[s_idx], copy_stream);
                stage_inflight_[s_idx] = true;
                s_idx ^= 1u;
                host_fitq_slots_[il][e] = make_fitq_staged_slot(il, e, dev_slot_ptr);
            }
            const uint64_t tbl_b = uint64_t(host_fitq_slots_[il].size()) * sizeof(kern::FitqMoESlot);
            dev_->memcpy_h2d(slots_dev_[il].dev, host_fitq_slots_[il].data(), tbl_b, copy_stream);
        } else {
            const uint64_t lslot_b = metas_[il].slot_bytes;
            for (uint32_t e : resident_list_[il]) {
                const int32_t slot_id = slot_of_[il][e];
                if (slot_id < 0) continue;
                uint8_t* dev_slot_ptr = layer_base + uint64_t(slot_id) * lslot_b;
                if (stage_inflight_[s_idx]) {
                    if (ev_stage_done_[s_idx]) dev_->sync_event(ev_stage_done_[s_idx]);
                    else dev_->sync_stream(copy_stream);
                    stage_inflight_[s_idx] = false;
                }
                pack_expert_host(il, e, promote_stage_[s_idx].host);
                dev_->memcpy_h2d(dev_slot_ptr, promote_stage_[s_idx].host, lslot_b, copy_stream);
                if (ev_stage_done_[s_idx]) dev_->record_event(ev_stage_done_[s_idx], copy_stream);
                stage_inflight_[s_idx] = true;
                s_idx ^= 1u;
                host_slots_[il][e] = make_staged_slot(il, e, dev_slot_ptr);
            }
            const uint64_t sb = uint64_t(host_slots_[il].size()) * sizeof(kern::MoESlot);
            dev_->memcpy_h2d(slots_dev_[il].dev, host_slots_[il].data(), sb, copy_stream);
        }
        if (il < borrowed_layer_mask_.size()) {
            borrowed_layer_mask_[il] = 0u;
        }
    }
    dev_->sync_stream(copy_stream);
    stage_inflight_[0] = false;
    stage_inflight_[1] = false;
    promote_stage_idx_ = s_idx;
    promote_inflight_ = false;
    borrowed_layers_.clear();
}

std::string ExpertCache::report() const {
    std::ostringstream o;
    const double gib = double(1ull << 30);
    const double mib = double(1ull << 20);
    const double res_pct = plan_.total_experts > 0
        ? (100.0 * double(plan_.resident_experts) / double(plan_.total_experts))
        : 0.0;
    o << std::fixed << std::setprecision(2);
    o << "expert_cache: mode=" << (plan_.all_resident ? "resident" : "hybrid")
      << " resident=" << plan_.resident_experts << "/" << plan_.total_experts
      << " (" << res_pct << "%)"
      << " cold=" << plan_.cold_experts
      << " slot=" << (double(plan_.slot_bytes) / mib) << " MiB"
      << " all_exps=" << (double(plan_.all_experts_bytes) / gib) << " GiB\n";
    o << "  vram: total=" << (double(plan_.vram_total_bytes) / gib) << " GiB"
      << " free_pre_exp=" << (double(plan_.vram_free_before_experts) / gib) << " GiB"
      << " used_pre_exp=" << (double(plan_.vram_used_before_experts) / gib) << " GiB"
      << " reserve=" << (double(plan_.vram_reserve_bytes) / mib) << " MiB";
    if (plan_.vram_cap_bytes > 0u) {
        o << " cap=" << (double(plan_.vram_cap_bytes) / gib) << " GiB";
    }
    if (plan_.prefill_headroom_bytes > 0u) {
        o << " pf_headroom=" << (double(plan_.prefill_headroom_bytes) / mib) << " MiB";
    }
    o << " exp_budget=" << (double(plan_.expert_budget_bytes) / gib) << " GiB\n";
    if (!plan_.all_resident) {
        const uint64_t tot = gpu_hits_ + cpu_misses_;
        const double hit_pct = tot > 0 ? (100.0 * double(gpu_hits_) / double(tot)) : 0.0;
        o << "  host: cold_exps=" << (double(plan_.cold_experts_bytes) / gib) << " GiB";
        if (plan_.host_mem_avail_bytes > 0u) {
            const bool fits = plan_.cold_experts_bytes <= (plan_.host_mem_avail_bytes * 95ull) / 100ull;
            o << " host_avail=" << (double(plan_.host_mem_avail_bytes) / gib) << " GiB ("
              << (fits ? "fits RAM" : "EXCEEDS RAM — NVMe-bound") << ")";
        }
        o << "\n  runtime: profile=" << (plan_.used_profile ? "yes" : "no")
          << " online_lfu=" << (online_lfu_ ? "on" : "off")
          << " gpu_hits=" << gpu_hits_ << " cpu_misses=" << cpu_misses_
          << " hit_rate=" << hit_pct << "% promotions=" << promotions_;
        if (warmed_cold_experts_ > 0u) {
            o << " warm_cold=" << warmed_cold_experts_ << "/" << plan_.cold_experts
              << " (" << (double(warmed_cold_bytes_) / gib) << " GiB in "
              << warm_cold_ms_ << " ms)";
        }
        o << "\n";
    }
    if (is_fitq_ || !plan_.all_resident || plan_.host_budget_bytes > 0u ||
        plan_.cold_host_store_bytes > 0u) {
        o << "  host_store: cold_store=" << (plan_.cold_store_anon ? "anon" : "mmap")
          << " cold_host=" << (double(plan_.cold_host_store_bytes) / gib) << " GiB"
          << " host_budget=" << (double(plan_.host_budget_bytes) / gib) << " GiB"
          << " host_kv=" << (double(plan_.host_kv_reserved_bytes) / gib) << " GiB"
          << " mlock=" << (cold_store_mlocked_ ? "yes" : "no") << "\n";
    }
    return o.str();
}

} // namespace ember::detail
