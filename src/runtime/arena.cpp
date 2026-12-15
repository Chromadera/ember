// ember — elastic VRAM arena implementation (P1a, item 2; DESIGN §5.4).
// KV pages only: expert weights are owned by the ExpertCache, never carved
// from this arena, so allocation is first-fit over the granule bitmap.
#include "ember/arena.h"

#include <algorithm>
#include <sstream>
#include <stdexcept>

namespace ember {

VramArena::VramArena(rt::Device& device, const ArenaConfig& cfg, const std::string& name)
    : device_(device), cfg_(cfg), name_(name) {
    if (cfg_.n_granules == 0) {
        throw std::runtime_error("VramArena '" + name + "': n_granules is zero");
    }
    if (cfg_.granule_bytes == 0) {
        throw std::runtime_error("VramArena '" + name + "': granule_bytes is zero");
    }

    const uint64_t total = cfg_.n_granules * cfg_.granule_bytes;
    backing_ = device_.alloc(total, name + ".backing", rt::MemClass::Other);
    base_dev_ = static_cast<uint8_t*>(backing_.dev);

    granule_.assign(size_t(cfg_.n_granules), 0);
}

VramArena::~VramArena() {
    if (backing_.dev != nullptr) {
        device_.free(backing_);
    }
}

int32_t VramArena::find_free_run(uint32_t n) const {
    if (n == 0) throw std::runtime_error("VramArena: zero-length run");
    int32_t run = 0;
    for (size_t i = 0; i < granule_.size(); ++i) {
        if (granule_[i] == 0) {
            ++run;
            if (uint32_t(run) >= n) return int32_t(i) - int32_t(n) + 1;
        } else {
            run = 0;
        }
    }
    return -1;
}

void VramArena::mark_run(int32_t base, uint32_t n, uint8_t state) {
    for (uint32_t i = 0; i < n; ++i) {
        granule_[size_t(base) + i] = state;
    }
}

int32_t VramArena::kv_page_alloc(uint32_t n_granules) {
    if (n_granules == 0 || n_granules > cfg_.n_granules) return -1;

    const int32_t base = find_free_run(n_granules);
    if (base < 0) {
        ++failed_kv_total_;
        return -1;
    }
    mark_run(base, n_granules, 1);
    return base;
}

void VramArena::kv_page_free(int32_t base, uint32_t n_granules) {
    if (base < 0 || uint64_t(base) + n_granules > cfg_.n_granules) {
        throw std::runtime_error("VramArena::kv_page_free: range out of the pool");
    }
    for (uint32_t i = 0; i < n_granules; ++i) {
        if (granule_[size_t(base) + i] != 1) {
            throw std::runtime_error("VramArena::kv_page_free: granules are not a live KV page");
        }
    }
    mark_run(base, n_granules, 0); // back to the pool
}

ArenaStats VramArena::stats() const {
    ArenaStats st;
    st.granule_bytes = cfg_.granule_bytes;
    st.total_granules = cfg_.n_granules;
    st.kv_granules = 0;
    uint64_t run = 0;
    st.largest_free_run = 0;
    st.n_free_runs = 0;
    bool in_run = false;
    for (size_t i = 0; i < granule_.size(); ++i) {
        const uint8_t g = granule_[i];
        if (g == 0) {
            ++run;
            if (!in_run) { in_run = true; ++st.n_free_runs; }
        } else {
            st.largest_free_run = std::max(st.largest_free_run, run);
            run = 0;
            in_run = false;
            ++st.kv_granules;
        }
    }
    st.largest_free_run = std::max(st.largest_free_run, run);
    st.free_granules = st.total_granules - st.kv_granules;
    st.failed_kv_allocs_total = failed_kv_total_;
    return st;
}

std::string VramArena::report() const {
    const ArenaStats st = stats();
    std::ostringstream o;
    o << "arena '" << name_ << "': " << st.total_granules << " x "
      << (double(cfg_.granule_bytes) / (1024.0 * 1024.0)) << " MiB granules = "
      << (double(st.total_granules * cfg_.granule_bytes) / (1024.0 * 1024.0)) << " MiB\n";
    o << "  KV pages: " << st.kv_granules << " granules (" << double(st.kv_granules * cfg_.granule_bytes) / (1024.0 * 1024.0)
      << " MiB)\n";
    o << "  free: " << st.free_granules << " granules in " << st.n_free_runs
      << " runs, largest run " << st.largest_free_run
      << " (fragmentation " << (st.free_granules - st.largest_free_run) << " granules)\n";
    o << "  failed KV allocs " << st.failed_kv_allocs_total << "\n";
    return o.str();
}

} // namespace ember
