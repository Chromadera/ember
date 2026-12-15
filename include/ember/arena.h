// ember — the elastic VRAM arena (P1a, item 2; DESIGN §5.4).
//
// ONE allocator of 2 MiB granules from which KV pages are carved. Expert
// weights are NOT allocated from this arena (the ExpertCache owns its own
// device allocations), so KV pages never evict anything: a page allocation
// either finds a contiguous free run or fails. Freed pages return their
// granules to the pool for reuse by later KV pages.
//
// The bookkeeping is pure host code; the backing store is one device
// allocation (tracked under the arena's name). Granule i lives at
// device_base() + i * granule_bytes.
#pragma once

#include "ember/runtime.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ember {

struct ArenaConfig {
    uint64_t granule_bytes = 2ull << 20; // 2 MiB (DESIGN 5.4)
    uint64_t n_granules = 0;             // total pool size
    // Slot ids are returned to callers; 2^31 granules is far beyond any card.
    static_assert(sizeof(int32_t) == 4, "int32 slot ids");
};

struct ArenaStats {
    uint64_t granule_bytes = 0;
    uint64_t total_granules = 0;
    uint64_t free_granules = 0;
    uint64_t kv_granules = 0;
    uint32_t failed_kv_allocs_total = 0;
    uint64_t largest_free_run = 0;   // fragmentation metric
    uint64_t n_free_runs = 0;
};

class VramArena {
public:
    // The arena allocates n_granules * granule_bytes from `device` in ONE
    // tracked allocation. n_granules must be > 0.
    VramArena(rt::Device& device, const ArenaConfig& cfg, const std::string& name = "vram_arena");
    ~VramArena();

    VramArena(const VramArena&) = delete;
    VramArena& operator=(const VramArena&) = delete;

    // -- KV pages ---------------------------------------------------------------
    // Carve `n_granules` contiguous granules for a page; returns the base
    // granule id, or -1 when no contiguous run is free.
    int32_t kv_page_alloc(uint32_t n_granules);
    // Return page granules to the pool.
    void kv_page_free(int32_t base, uint32_t n_granules);

    // -- state ---------------------------------------------------------------------
    ArenaStats stats() const;
    // Device pointer of granule 0; granule g at base + g * granule_bytes.
    uint8_t* device_base() const { return base_dev_; }
    uint8_t* granule_ptr(int32_t base) const {
        return base_dev_ + uint64_t(base) * cfg_.granule_bytes;
    }
    const ArenaConfig& config() const { return cfg_; }
    // Human report of the live split (the tracker owns the bytes view).
    std::string report() const;

private:
    int32_t find_free_run(uint32_t n) const;
    void mark_run(int32_t base, uint32_t n, uint8_t state);

    rt::Device& device_;
    ArenaConfig cfg_;
    std::string name_;
    rt::DeviceBuffer backing_;
    uint8_t* base_dev_ = nullptr;
    std::vector<uint8_t> granule_;   // 0 free, 1 kv
    uint32_t failed_kv_total_ = 0;
};

} // namespace ember
