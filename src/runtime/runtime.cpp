// ember — HIP runtime wrappers, allocation tracking, pinned pools,
// capability probe (P1a, item 1). See include/ember/runtime.h.
//
// EMBER_HAVE_HIP is defined by CMake when find_package(hip) succeeded;
// without it every allocation is ordinary host memory and the class is
// still fully exercised by the CPU tests.
#include "ember/runtime.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <stdexcept>

#include <cstdlib>

namespace ember::rt {

const char* mem_class_name(MemClass c) {
    switch (c) {
    case MemClass::Weights:    return "Tier-G weights";
    case MemClass::Expert:    return "expert cache";
    case MemClass::KvPool:     return "KV pool";
    case MemClass::State:      return "per-slot state";
    case MemClass::Workspace:  return "workspace";
    case MemClass::PinnedHost: return "pinned host";
    case MemClass::Other:      return "other";
    }
    return "?";
}

const char* mem_class_tag(MemClass c) {
    switch (c) {
    case MemClass::Weights:    return "weights";
    case MemClass::Expert:    return "expert";
    case MemClass::KvPool:     return "kvpool";
    case MemClass::State:      return "state";
    case MemClass::Workspace:  return "workspace";
    case MemClass::PinnedHost: return "pinned";
    case MemClass::Other:      return "other";
    }
    return "?";
}

// ---------------------------------------------------------------------------
// AllocTracker
// ---------------------------------------------------------------------------

void AllocTracker::plan(std::string name, uint64_t bytes, MemClass cls) {
    planned_.push_back(PlannedAlloc{std::move(name), bytes, cls});
    planned_total_ += bytes;
}

void AllocTracker::record(std::string name, uint64_t bytes, MemClass cls, const void* ptr) {
    live_.push_back(ActualAlloc{std::move(name), bytes, cls, ptr});
    live_total_ += bytes;
    if (live_total_ > peak_live_) peak_live_ = live_total_;
}

void AllocTracker::unrecord(const void* ptr) {
    for (size_t i = 0; i < live_.size(); ++i) {
        if (live_[i].ptr == ptr) {
            live_total_ -= live_[i].bytes;
            live_.erase(live_.begin() + long(i));
            return;
        }
    }
    ++bad_unrecords_;
}

uint64_t AllocTracker::planned_bytes() const { return planned_total_; }

uint64_t AllocTracker::planned_bytes(MemClass cls) const {
    uint64_t b = 0;
    for (const auto& p : planned_) {
        if (p.cls == cls) b += p.bytes;
    }
    return b;
}

uint64_t AllocTracker::live_bytes() const { return live_total_; }

uint64_t AllocTracker::live_bytes(MemClass cls) const {
    uint64_t b = 0;
    for (const auto& a : live_) {
        if (a.cls == cls) b += a.bytes;
    }
    return b;
}

uint64_t AllocTracker::actual_bytes_for(const std::string& name) const {
    uint64_t b = 0;
    for (const auto& a : live_) {
        if (a.name == name) b += a.bytes;
    }
    return b;
}

namespace {

std::string fmt_mib(uint64_t bytes) {
    std::ostringstream o;
    o << (double(bytes) / (1024.0 * 1024.0)) << " MiB";
    return o.str();
}

std::string fmt_row(const std::string& name, MemClass cls, uint64_t planned,
                    uint64_t actual) {
    std::ostringstream o;
    o << "  " << name << " [" << mem_class_tag(cls) << "] planned "
      << fmt_mib(planned) << " actual " << fmt_mib(actual);
    if (planned != actual) o << "  <-- MISMATCH (delta " << int64_t(actual) - int64_t(planned) << " B)";
    return o.str();
}

} // namespace

std::string AllocTracker::report() const {
    std::ostringstream o;
    o << "ember allocation tracker: planned vs actual\n";
    for (const auto& p : planned_) {
        o << fmt_row(p.name, p.cls, p.bytes, actual_bytes_for(p.name)) << "\n";
    }
    // actuals that matched no plan
    for (const auto& a : live_) {
        bool planned_named = false;
        for (const auto& p : planned_) {
            if (p.name == a.name) { planned_named = true; break; }
        }
        if (!planned_named) {
            std::ostringstream u;
            u << "  " << a.name << " [" << mem_class_tag(a.cls) << "] planned 0 B actual "
              << fmt_mib(a.bytes) << "  <-- UNPLANNED";
            o << u.str() << "\n";
        }
    }
    o << "  totals: planned " << fmt_mib(planned_total_) << " (" << planned_.size() << " rows), "
      << "actual live " << fmt_mib(live_total_) << " (" << live_.size() << " allocs), "
      << "peak live " << fmt_mib(peak_live_) << "\n";
    bool clean = planned_total_ == live_total_;
    for (const auto& p : planned_) {
        clean = clean && (actual_bytes_for(p.name) == p.bytes);
    }
    if (!clean) o << "  WARNING: plan and actual differ — the planner must count its own allocations\n";
    if (bad_unrecords_ > 0) o << "  WARNING: " << bad_unrecords_ << " unrecord() of unknown pointers\n";
    return o.str();
}

std::string AllocTracker::summary_line() const {
    std::ostringstream o;
    o << "alloc: planned " << planned_total_ << " B, live " << live_total_ << " B, peak "
      << peak_live_ << " B, " << live_.size() << " live allocs";
    return o.str();
}

// ---------------------------------------------------------------------------
// PinnedPool
// ---------------------------------------------------------------------------

namespace {
constexpr uint64_t kPoolClasses[] = {4ull << 10, 16ull << 10, 64ull << 10,
                                     256ull << 10, 1ull << 20, 4ull << 20};
} // namespace

uint64_t PinnedPool::size_class(uint64_t bytes) {
    for (uint64_t c : kPoolClasses) {
        if (bytes <= c) return c;
    }
    return 0; // dedicated
}

PinnedPool::PinnedPool(Device& device, const std::string& name)
    : device_(device), name_(name) {}

PinnedPool::~PinnedPool() {
    for (const auto& c : all_) {
        if (!c.dedicated && c.p != nullptr) {
            // return the block to the device (tracked unrecord)
            HostBuffer b;
            b.host = c.p;
            b.bytes = c.block;
            b.name = name_ + ".block";
            b.cls = MemClass::PinnedHost;
            b.pinned = false; // the device decides; free_host handles either
            device_.free_host(b);
        } else if (c.dedicated && c.p != nullptr) {
            HostBuffer b;
            b.host = c.p;
            b.bytes = c.bytes;
            b.name = name_ + ".direct";
            b.cls = MemClass::PinnedHost;
            b.pinned = false;
            device_.free_host(b);
        }
    }
}

void* PinnedPool::get(uint64_t bytes, const std::string& name) {
    if (bytes == 0) throw std::runtime_error("PinnedPool::get: zero bytes");
    const uint64_t cls = size_class(bytes);
    if (cls == 0) {
        // dedicated allocation, exact size
        HostBuffer b = device_.alloc_host(bytes, name, MemClass::PinnedHost, true);
        all_.push_back(Chunk{b.host, bytes, bytes, true});
        ++live_;
        in_use_ += bytes;
        return b.host;
    }
    // reuse a cached chunk of the same class
    for (size_t i = free_.size(); i-- > 0;) {
        Chunk& c = all_[free_[i]];
        if (c.bytes == cls) {
            free_.erase(free_.begin() + long(i));
            cached_ -= c.bytes;
            ++live_;
            in_use_ += c.bytes;
            return c.p;
        }
    }
    HostBuffer b = device_.alloc_host(cls, name_ + ".block", MemClass::PinnedHost, true);
    all_.push_back(Chunk{b.host, cls, cls, false});
    ++live_;
    in_use_ += cls;
    return b.host;
}

void PinnedPool::put(void* p) {
    if (p == nullptr) return;
    for (size_t i = 0; i < all_.size(); ++i) {
        if (all_[i].p != p) continue;
        Chunk& c = all_[i];
        if (c.dedicated) {
            HostBuffer b;
            b.host = c.p;
            b.bytes = c.bytes;
            b.name = "pinned_pool.direct";
            b.cls = MemClass::PinnedHost;
            b.pinned = false;
            device_.free_host(b);
            c.p = nullptr;
            live_ -= 1;
            in_use_ -= c.bytes;
        } else {
            free_.push_back(uint32_t(i));
            live_ -= 1;
            in_use_ -= c.bytes;
            cached_ += c.bytes;
        }
        return;
    }
    throw std::runtime_error("PinnedPool::put: pointer does not come from this pool");
}

// ---------------------------------------------------------------------------
// Device
// ---------------------------------------------------------------------------

// The HIP header must be included OUTSIDE namespace ember (its includes
// would otherwise nest `std` inside ember::rt). Close, include, reopen.
} // namespace ember::rt

#if defined(EMBER_HAVE_HIP)
#include <hip/hip_runtime.h>
#endif

#if defined(__linux__)
#include <sys/mman.h> // madvise(MADV_HUGEPAGE) for the HostTiered cold store
#include <unistd.h>
#endif

namespace ember::rt {

namespace {

[[maybe_unused]] std::string family_from_arch(const std::string& gcn_arch) {
    if (gcn_arch.size() >= 5 && gcn_arch.compare(0, 3, "gfx") == 0) {
        return "gfx" + gcn_arch.substr(3, 2);
    }
    return "unknown";
}

} // namespace

int pick_best_rdna3_device(const std::vector<DeviceInfo>& devices) {
    int best_discrete = -1;
    uint64_t best_discrete_vram = 0;
    int best_discrete_cus = -1;

    int best_apu = -1;
    uint64_t best_apu_vram = 0;
    int best_apu_cus = -1;

    for (const auto& d : devices) {
        if (!d.have_hip || !d.is_rdna3_plus()) continue;
        if (!d.integrated) {
            if (best_discrete < 0 ||
                d.vram_total > best_discrete_vram ||
                (d.vram_total == best_discrete_vram && d.cus > best_discrete_cus) ||
                (d.vram_total == best_discrete_vram && d.cus == best_discrete_cus &&
                 d.ordinal < best_discrete)) {
                best_discrete = d.ordinal;
                best_discrete_vram = d.vram_total;
                best_discrete_cus = d.cus;
            }
        } else {
            if (best_apu < 0 ||
                d.vram_total > best_apu_vram ||
                (d.vram_total == best_apu_vram && d.cus > best_apu_cus) ||
                (d.vram_total == best_apu_vram && d.cus == best_apu_cus &&
                 d.ordinal < best_apu)) {
                best_apu = d.ordinal;
                best_apu_vram = d.vram_total;
                best_apu_cus = d.cus;
            }
        }
    }

    if (best_discrete >= 0 && best_apu >= 0) {
        // Prefer discrete RDNA3+ unless an integrated RDNA3+ APU (e.g. Strix Halo
        // unified memory) offers strictly larger total memory than the discrete GPU.
        return (best_apu_vram > best_discrete_vram) ? best_apu : best_discrete;
    }
    if (best_discrete >= 0) return best_discrete;
    return best_apu;
}

#if defined(EMBER_HAVE_HIP)

#define EMBER_HIP_CHECK(call)                                                        \
    do {                                                                            \
        hipError_t ember_hr_ = (call);                                               \
        if (ember_hr_ != hipSuccess) {                                               \
            throw std::runtime_error(std::string("HIP error at ") + __FILE__ + ":" + \
                                     std::to_string(__LINE__) + ": " #call ": " +  \
                                     hipGetErrorString(ember_hr_));                 \
        }                                                                           \
    } while (0)

namespace {

bool file_exists(const char* path) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    std::fclose(f);
    return true;
}

std::string first_line(const char* path) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) return "";
    char buf[256] = {0};
    const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
    (void)n;
    std::fclose(f);
    for (size_t i = 0; i < sizeof(buf) - 1; ++i) {
        if (buf[i] == '\n') { buf[i] = 0; break; }
    }
    return buf;
}

// The null-device bodies: plain host memory. Used by open_null() (CPU tests
// never touch a GPU, even in a HIP build) and by the no-HIP build below.
void* host_alloc(uint64_t bytes) {
    void* p = std::aligned_alloc(64, ((bytes + 63) / 64) * 64);
    if (!p) throw std::runtime_error("null device: host allocation of " +
                                     std::to_string(bytes) + " bytes failed");
    return p;
}
void host_free(void* p) { std::free(p); }

} // namespace

struct Device::Impl {
    bool have_hip = true;
    DeviceInfo info;
    AllocTracker tracker;
    int ordinal = 0;
};

Device::Device() = default;
Device::~Device() = default;

std::vector<DeviceInfo> Device::enumerate() {
    std::vector<DeviceInfo> out;
    int count = 0;
    const hipError_t e = hipGetDeviceCount(&count);
    if (e != hipSuccess || count <= 0) {
        (void)hipGetLastError();
        return out;
    }
    out.reserve(size_t(count));
    for (int i = 0; i < count; ++i) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, i) != hipSuccess) {
            (void)hipGetLastError();
            continue;
        }
        DeviceInfo di;
        di.have_hip = true;
        di.ordinal = i;
        di.name = prop.name;
        di.gcn_arch = prop.gcnArchName;
        di.family = family_from_arch(di.gcn_arch);
        di.cus = prop.multiProcessorCount;
        di.clock_khz = prop.clockRate;
        di.vram_total = uint64_t(prop.totalGlobalMem);
        di.can_map_host_memory = prop.canMapHostMemory != 0;
        di.integrated = prop.integrated != 0;
        out.push_back(std::move(di));
    }
    return out;
}

int Device::pick_best_ordinal() {
    return pick_best_rdna3_device(enumerate());
}

std::unique_ptr<Device> Device::open(int ordinal) {
    if (ordinal < 0) {
        const auto devs = enumerate();
        const int picked = pick_best_rdna3_device(devs);
        if (picked < 0) {
            std::ostringstream err;
            err << "Device::open(auto): no RDNA3+ (gfx11xx/gfx12xx) HIP GPU found";
            if (devs.empty()) {
                err << " (0 visible HIP devices)";
            } else {
                err << "; visible devices:";
                for (const auto& di : devs) {
                    err << " [" << di.ordinal << ": " << di.name << " ("
                        << (di.gcn_arch.empty() ? "unknown" : di.gcn_arch) << ", "
                        << (di.integrated ? "iGPU" : "dGPU") << ")]";
                }
            }
            throw std::runtime_error(err.str());
        }
        ordinal = picked;
    }

    std::unique_ptr<Device> d(new Device());
    d->impl_ = std::make_unique<Impl>();
    Impl& im = *d->impl_;
    im.ordinal = ordinal;

    EMBER_HIP_CHECK(hipSetDevice(ordinal)); // implicit runtime init

    hipDeviceProp_t prop;
    EMBER_HIP_CHECK(hipGetDeviceProperties(&prop, ordinal));
    im.info.have_hip = true;
    im.info.ordinal = ordinal;
    im.info.name = prop.name;
    im.info.gcn_arch = prop.gcnArchName;
    im.info.cus = prop.multiProcessorCount;
    im.info.clock_khz = prop.clockRate;
    im.info.vram_total = uint64_t(prop.totalGlobalMem);
    im.info.can_map_host_memory = prop.canMapHostMemory != 0;
    im.info.integrated = prop.integrated != 0;

    // family from the arch name: "gfx1100..." -> "gfx11"
    im.info.family = family_from_arch(im.info.gcn_arch);

    {
        int cwv = 0;
        const hipError_t e =
            hipDeviceGetAttribute(&cwv, hipDeviceAttributeCanUseStreamWaitValue, ordinal);
        im.info.can_use_stream_wait_value = (e == hipSuccess) ? cwv : -1;
    }
    EMBER_HIP_CHECK(hipRuntimeGetVersion(&im.info.hip_runtime_ver));
    EMBER_HIP_CHECK(hipDriverGetVersion(&im.info.hip_driver_ver));

    // WSL detection: /dev/dxg is the WSL2 DirectX paravirtual device; the
    // kernel version line also carries "microsoft" there.
    im.info.dxg_present = file_exists("/dev/dxg");
    im.info.kernel_version = first_line("/proc/version");
    im.info.is_wsl = im.info.dxg_present ||
                     im.info.kernel_version.find("icrosoft") != std::string::npos ||
                     im.info.kernel_version.find("WSL") != std::string::npos;

    // On WSL2 (ROCm 7.2+ / WDDM), live-probe whether mapped non-coherent host
    // memory works so HostTiered KV is unlocked when supported and safely
    // disabled on older WSL2 stacks (EMBER_WSL_HOST_TIERED=0 forces off).
    if (im.info.is_wsl && im.info.can_map_host_memory) {
        const char* env_wsl_ht = std::getenv("EMBER_WSL_HOST_TIERED");
        const bool allow_probe = !(env_wsl_ht && std::strcmp(env_wsl_ht, "0") == 0);
        if (allow_probe) {
            void* hp = nullptr;
            hipError_t pe = hipHostMalloc(&hp, 65536u, hipHostMallocMapped | hipHostMallocNonCoherent);
            if (pe != hipSuccess) {
                (void)hipGetLastError();
                hp = nullptr;
                pe = hipHostMalloc(&hp, 65536u, hipHostMallocMapped);
            }
            if (pe == hipSuccess && hp != nullptr) {
                void* dp = nullptr;
                if (hipHostGetDevicePointer(&dp, hp, 0) == hipSuccess && dp != nullptr) {
                    im.info.wsl_mapped_host_ok = true;
                } else {
                    (void)hipGetLastError();
                }
                (void)hipHostFree(hp);
            } else {
                (void)hipGetLastError();
            }
        }
    }

    // free VRAM at probe time (hipMemGetInfo)
    {
        uint64_t free_b = 0, total_b = 0;
        const hipError_t e = hipMemGetInfo(&free_b, &total_b);
        if (e == hipSuccess) {
            im.info.vram_free = free_b;
            im.info.vram_total = total_b > 0 ? total_b : im.info.vram_total;
        }
    }
    return d;
}

std::unique_ptr<Device> Device::open_null() {
    std::unique_ptr<Device> d(new Device());
    d->impl_ = std::make_unique<Impl>();
    d->impl_->have_hip = false;
    d->impl_->info.have_hip = false;
    d->impl_->info.name = "null-device (explicitly requested)";
    d->impl_->info.family = "null";
    d->impl_->info.kernel_version = "host";
    return d;
}

const DeviceInfo& Device::info() const { return impl_->info; }

bool Device::is_null() const { return !impl_ || !impl_->have_hip; }

AllocTracker& Device::tracker() { return impl_->tracker; }

DeviceBuffer Device::alloc(uint64_t bytes, const std::string& name, MemClass cls) {
    if (bytes == 0) throw std::runtime_error("Device::alloc: zero bytes (" + name + ")");
    if (!impl_->have_hip) {
        void* p = host_alloc(bytes);
        impl_->tracker.record(name, bytes, cls, p);
        return DeviceBuffer{p, bytes, name, cls};
    }
    void* p = nullptr;
    EMBER_HIP_CHECK(hipMalloc(&p, bytes));
    impl_->tracker.record(name, bytes, cls, p);
    return DeviceBuffer{p, bytes, name, cls};
}

HostBuffer Device::alloc_host(uint64_t bytes, const std::string& name, MemClass cls, bool pinned) {
    if (bytes == 0) throw std::runtime_error("Device::alloc_host: zero bytes (" + name + ")");
    if (!impl_->have_hip) {
        void* p = host_alloc(bytes);
        impl_->tracker.record(name, bytes, cls, p);
        return HostBuffer{p, bytes, false, name, cls};
    }
    (void)pinned; // hipHostMalloc is used for both forms
    void* p = nullptr;
    EMBER_HIP_CHECK(hipHostMalloc(&p, bytes, hipHostMallocDefault));
    impl_->tracker.record(name, bytes, cls, p);
    return HostBuffer{p, bytes, true, name, cls};
}

namespace {

// Register a >= 2 MiB pinned slab as transparent huge pages so the GPU's
// IOMMU/TLB does not thrash on 10-20 GiB cold KV stores. Best effort only.
void advise_hugepage(void* p, uint64_t bytes) {
#if defined(__linux__)
    const long page = ::sysconf(_SC_PAGESIZE);
    const uint64_t page_sz = page > 0 ? uint64_t(page) : 4096ull;
    if (bytes < (2ull << 20) || p == nullptr) return;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uintptr_t rounded = (addr + page_sz - 1u) / page_sz * page_sz;
    const uint64_t skip = rounded - addr;
    if (skip >= bytes) return;
    (void)::madvise(reinterpret_cast<void*>(rounded), size_t(bytes - skip), MADV_HUGEPAGE);
#else
    (void)p;
    (void)bytes;
#endif
}

} // namespace

HostBuffer Device::alloc_host_mapped_noncoherent(uint64_t bytes, const std::string& name,
                                                 MemClass cls) {
    if (bytes == 0) {
        throw std::runtime_error("Device::alloc_host_mapped_noncoherent: zero bytes (" + name + ")");
    }
    if (!impl_->have_hip) {
        // The null device addresses host memory directly: model that as a
        // successful mapping so the HostTiered bookkeeping stays testable on
        // the CPU (no kernel ever runs there).
        void* p = host_alloc(bytes);
        impl_->tracker.record(name, bytes, cls, p);
        HostBuffer b{p, bytes, false, name, cls};
        b.dev = p;
        b.mapped = true;
        return b;
    }

    void* p = nullptr;
    if (impl_->info.host_tiered_capable()) {
        hipError_t e = hipHostMalloc(&p, bytes, hipHostMallocMapped | hipHostMallocNonCoherent);
        if (e != hipSuccess) {
            (void)hipGetLastError(); // clear: the flag combination is optional
            p = nullptr;
            e = hipHostMalloc(&p, bytes, hipHostMallocMapped);
            if (e != hipSuccess) {
                (void)hipGetLastError();
                p = nullptr;
            }
        }
        if (p != nullptr) {
            void* dp = nullptr;
            if (hipHostGetDevicePointer(&dp, p, 0) == hipSuccess && dp != nullptr) {
                advise_hugepage(p, bytes);
                impl_->tracker.record(name, bytes, cls, p);
                HostBuffer b{p, bytes, true, name, cls};
                b.dev = dp;
                b.mapped = true;
                return b;
            }
            (void)hipGetLastError();
            EMBER_HIP_CHECK(hipHostFree(p));
            p = nullptr;
        }
    }

    // Fallback: pinned, CPU-coherent only. `mapped == false` tells the caller
    // that zero-copy GPU access is unavailable (WSL2 / no canMapHostMemory /
    // unsupported flags), so KvStorageMode::HostTiered must not be selected.
    EMBER_HIP_CHECK(hipHostMalloc(&p, bytes, hipHostMallocDefault));
    impl_->tracker.record(name, bytes, cls, p);
    HostBuffer b{p, bytes, true, name, cls};
    b.dev = nullptr;
    b.mapped = false;
    return b;
}

HostBuffer Device::alloc_host_mapped_coherent(uint64_t bytes, const std::string& name,
                                              MemClass cls) {
    if (bytes == 0) {
        throw std::runtime_error("Device::alloc_host_mapped_coherent: zero bytes (" + name + ")");
    }
    if (!impl_->have_hip) {
        void* p = host_alloc(bytes);
        impl_->tracker.record(name, bytes, cls, p);
        HostBuffer b{p, bytes, false, name, cls};
        b.dev = p;
        b.mapped = true;
        return b;
    }
    void* p = nullptr;
    if (impl_->info.can_map_host_memory) {
        hipError_t e = hipHostMalloc(&p, bytes, hipHostMallocMapped | hipHostMallocCoherent);
        if (e != hipSuccess) {
            (void)hipGetLastError();
            p = nullptr;
            e = hipHostMalloc(&p, bytes, hipHostMallocMapped);
            if (e != hipSuccess) {
                (void)hipGetLastError();
                p = nullptr;
            }
        }
        if (p != nullptr) {
            void* dp = nullptr;
            if (hipHostGetDevicePointer(&dp, p, 0) == hipSuccess && dp != nullptr) {
                impl_->tracker.record(name, bytes, cls, p);
                HostBuffer b{p, bytes, true, name, cls};
                b.dev = dp;
                b.mapped = true;
                return b;
            }
            (void)hipGetLastError();
            EMBER_HIP_CHECK(hipHostFree(p));
            p = nullptr;
        }
    }
    EMBER_HIP_CHECK(hipHostMalloc(&p, bytes, hipHostMallocDefault));
    impl_->tracker.record(name, bytes, cls, p);
    HostBuffer b{p, bytes, true, name, cls};
    b.dev = nullptr;
    b.mapped = false;
    return b;
}

void Device::free(DeviceBuffer& b) {
    if (b.dev == nullptr) return;
    if (impl_->have_hip) EMBER_HIP_CHECK(hipFree(b.dev));
    else host_free(b.dev);
    impl_->tracker.unrecord(b.dev);
    b.dev = nullptr;
    b.bytes = 0;
}

void Device::free_host(HostBuffer& b) {
    if (b.host == nullptr) return;
    if (impl_->have_hip) {
        EMBER_HIP_CHECK(hipHostFree(b.host));
    } else {
        host_free(b.host);
    }
    impl_->tracker.unrecord(b.host);
    b.host = nullptr;
    b.dev = nullptr;
    b.bytes = 0;
    b.pinned = false;
    b.mapped = false;
}

StreamHandle Device::make_stream() {
    if (!impl_->have_hip) return nullptr;
    hipStream_t s = nullptr;
    EMBER_HIP_CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    return s;
}

void Device::destroy_stream(StreamHandle s) {
    if (impl_->have_hip && s) EMBER_HIP_CHECK(hipStreamDestroy(static_cast<hipStream_t>(s)));
}

EventHandle Device::make_event(bool enable_timing) {
    if (!impl_->have_hip) return nullptr;
    hipEvent_t e = nullptr;
    if (enable_timing) {
        EMBER_HIP_CHECK(hipEventCreate(&e));
    } else {
        EMBER_HIP_CHECK(hipEventCreateWithFlags(&e, hipEventDisableTiming));
    }
    return e;
}

void Device::destroy_event(EventHandle e) {
    if (impl_->have_hip && e) EMBER_HIP_CHECK(hipEventDestroy(static_cast<hipEvent_t>(e)));
}

void Device::record_event(EventHandle e, StreamHandle s) {
    if (!impl_->have_hip) return;
    EMBER_HIP_CHECK(hipEventRecord(static_cast<hipEvent_t>(e), static_cast<hipStream_t>(s)));
}

void Device::wait_event(StreamHandle waiting, EventHandle e) {
    if (!impl_->have_hip) return;
    EMBER_HIP_CHECK(hipStreamWaitEvent(static_cast<hipStream_t>(waiting),
                                      static_cast<hipEvent_t>(e), 0));
}

void Device::sync_event(EventHandle e) {
    if (!impl_->have_hip) return;
    EMBER_HIP_CHECK(hipEventSynchronize(static_cast<hipEvent_t>(e)));
}

float Device::elapsed_ms(EventHandle start, EventHandle end) {
    if (!impl_->have_hip || !start || !end) return 0.0f;
    float ms = 0.0f;
    EMBER_HIP_CHECK(
        hipEventElapsedTime(&ms, static_cast<hipEvent_t>(start), static_cast<hipEvent_t>(end)));
    return ms;
}

void Device::sync_stream(StreamHandle s) {
    if (!impl_->have_hip) return;
    EMBER_HIP_CHECK(hipStreamSynchronize(static_cast<hipStream_t>(s)));
}

void Device::sync_device() {
    if (impl_->have_hip) EMBER_HIP_CHECK(hipDeviceSynchronize());
}

void Device::begin_capture(StreamHandle s) {
    if (!impl_->have_hip) return;
    EMBER_HIP_CHECK(hipStreamBeginCapture(static_cast<hipStream_t>(s),
                                          hipStreamCaptureModeThreadLocal));
}

GraphHandle Device::end_capture(StreamHandle s) {
    if (!impl_->have_hip) return nullptr;
    hipGraph_t g = nullptr;
    EMBER_HIP_CHECK(hipStreamEndCapture(static_cast<hipStream_t>(s), &g));
    return g;
}

uint64_t Device::graph_node_count(GraphHandle g) {
    if (!impl_->have_hip || !g) return 0;
    size_t n = 0;
    EMBER_HIP_CHECK(hipGraphGetNodes(static_cast<hipGraph_t>(g), nullptr, &n));
    return uint64_t(n);
}

GraphExecHandle Device::instantiate_graph(GraphHandle g) {
    if (!impl_->have_hip || !g) return nullptr;
    hipGraphExec_t ge = nullptr;
    EMBER_HIP_CHECK(hipGraphInstantiate(&ge, static_cast<hipGraph_t>(g), nullptr, nullptr, 0));
    return ge;
}

void Device::launch_graph(GraphExecHandle ge, StreamHandle s) {
    if (!impl_->have_hip || !ge) return;
    EMBER_HIP_CHECK(hipGraphLaunch(static_cast<hipGraphExec_t>(ge),
                                   static_cast<hipStream_t>(s)));
}

void Device::destroy_graph(GraphHandle g) {
    if (impl_->have_hip && g) EMBER_HIP_CHECK(hipGraphDestroy(static_cast<hipGraph_t>(g)));
}

void Device::destroy_graph_exec(GraphExecHandle ge) {
    if (impl_->have_hip && ge) EMBER_HIP_CHECK(hipGraphExecDestroy(static_cast<hipGraphExec_t>(ge)));
}

// Synchronous helpers (s == nullptr) must drain non-blocking streams created by
// make_stream() before issuing work on stream 0, because hipStreamNonBlocking
// streams do not implicitly synchronize with the legacy null stream.
void Device::memcpy_h2d(void* dst, const void* src, uint64_t bytes, StreamHandle s) {
    if (bytes == 0) return;
    if (!impl_->have_hip) {
        std::memcpy(dst, src, size_t(bytes));
        return;
    }
    if (s == nullptr) EMBER_HIP_CHECK(hipDeviceSynchronize());
    EMBER_HIP_CHECK(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice,
                                  static_cast<hipStream_t>(s)));
    if (s == nullptr) EMBER_HIP_CHECK(hipStreamSynchronize(nullptr));
}

void Device::memcpy_d2h(void* dst, const void* src, uint64_t bytes, StreamHandle s) {
    if (bytes == 0) return;
    if (!impl_->have_hip) {
        std::memcpy(dst, src, size_t(bytes));
        return;
    }
    if (s == nullptr) EMBER_HIP_CHECK(hipDeviceSynchronize());
    EMBER_HIP_CHECK(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost,
                                  static_cast<hipStream_t>(s)));
    if (s == nullptr) EMBER_HIP_CHECK(hipStreamSynchronize(nullptr));
}

void Device::memcpy_d2d(void* dst, const void* src, uint64_t bytes, StreamHandle s) {
    if (bytes == 0) return;
    if (!impl_->have_hip) {
        std::memcpy(dst, src, size_t(bytes));
        return;
    }
    if (s == nullptr) EMBER_HIP_CHECK(hipDeviceSynchronize());
    EMBER_HIP_CHECK(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice,
                                  static_cast<hipStream_t>(s)));
    if (s == nullptr) EMBER_HIP_CHECK(hipStreamSynchronize(nullptr));
}

void Device::fill_i32(void* dst, int32_t value, uint64_t count, StreamHandle s) {
    if (count == 0 || dst == nullptr) return;
    if (!impl_->have_hip) {
        int32_t* p = static_cast<int32_t*>(dst);
        for (uint64_t i = 0; i < count; ++i) p[i] = value;
        return;
    }
    if (s == nullptr) EMBER_HIP_CHECK(hipDeviceSynchronize());
    EMBER_HIP_CHECK(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(dst), int(value),
                                     size_t(count), static_cast<hipStream_t>(s)));
    if (s == nullptr) EMBER_HIP_CHECK(hipStreamSynchronize(nullptr));
}

void Device::vram_usage(uint64_t& free_out, uint64_t& total_out) {
    if (!impl_->have_hip) {
        free_out = 0;
        total_out = 0;
        return;
    }
    EMBER_HIP_CHECK(hipMemGetInfo(&free_out, &total_out));
}

std::string Device::last_error_text() {
    if (!impl_->have_hip) return {};
    const hipError_t e = hipGetLastError();
    return e == hipSuccess ? std::string() : hipGetErrorString(e);
}

#else // !EMBER_HAVE_HIP: the null device only (host memory)

struct Device::Impl {
    bool have_hip = false;
    DeviceInfo info;
    AllocTracker tracker;
};

namespace {

void* host_alloc(uint64_t bytes) {
    void* p = std::aligned_alloc(64, ((bytes + 63) / 64) * 64);
    if (!p) throw std::runtime_error("null device: host allocation of " +
                                     std::to_string(bytes) + " bytes failed");
    return p;
}
void host_free(void* p) { std::free(p); }

} // namespace

Device::Device() = default;
Device::~Device() = default;

std::vector<DeviceInfo> Device::enumerate() { return {}; }
int Device::pick_best_ordinal() { return -1; }

std::unique_ptr<Device> Device::open(int) {
    std::unique_ptr<Device> d(new Device());
    d->impl_ = std::make_unique<Impl>();
    d->impl_->info.have_hip = false;
    d->impl_->info.name = "null-device (ember built without HIP)";
    d->impl_->info.family = "null";
    d->impl_->info.kernel_version = "host";
    return d;
}

std::unique_ptr<Device> Device::open_null() { return Device::open(0); }

const DeviceInfo& Device::info() const { return impl_->info; }

bool Device::is_null() const { return !impl_ || !impl_->have_hip; }

AllocTracker& Device::tracker() { return impl_->tracker; }

DeviceBuffer Device::alloc(uint64_t bytes, const std::string& name, MemClass cls) {
    if (bytes == 0) throw std::runtime_error("Device::alloc: zero bytes (" + name + ")");
    void* p = host_alloc(bytes);
    impl_->tracker.record(name, bytes, cls, p);
    return DeviceBuffer{p, bytes, name, cls};
}

HostBuffer Device::alloc_host(uint64_t bytes, const std::string& name, MemClass cls, bool) {
    if (bytes == 0) throw std::runtime_error("Device::alloc_host: zero bytes (" + name + ")");
    void* p = host_alloc(bytes);
    impl_->tracker.record(name, bytes, cls, p);
    return HostBuffer{p, bytes, false, name, cls};
}

HostBuffer Device::alloc_host_mapped_noncoherent(uint64_t bytes, const std::string& name,
                                                 MemClass cls) {
    if (bytes == 0) {
        throw std::runtime_error("Device::alloc_host_mapped_noncoherent: zero bytes (" + name + ")");
    }
    void* p = host_alloc(bytes);
    impl_->tracker.record(name, bytes, cls, p);
    HostBuffer b{p, bytes, false, name, cls};
    b.dev = p; // no GPU here: the host pointer is the device pointer
    b.mapped = true;
    return b;
}

void Device::free(DeviceBuffer& b) {
    if (b.dev == nullptr) return;
    host_free(b.dev);
    impl_->tracker.unrecord(b.dev);
    b.dev = nullptr;
    b.bytes = 0;
}

void Device::free_host(HostBuffer& b) {
    if (b.host == nullptr) return;
    host_free(b.host);
    impl_->tracker.unrecord(b.host);
    b.host = nullptr;
    b.bytes = 0;
}

StreamHandle Device::make_stream() { return nullptr; }
void Device::destroy_stream(StreamHandle) {}
EventHandle Device::make_event(bool) { return nullptr; }
void Device::destroy_event(EventHandle) {}
void Device::record_event(EventHandle, StreamHandle) {}
void Device::wait_event(StreamHandle, EventHandle) {}
void Device::sync_event(EventHandle) {}
float Device::elapsed_ms(EventHandle, EventHandle) { return 0.0f; }
void Device::sync_stream(StreamHandle) {}
void Device::sync_device() {}

void Device::begin_capture(StreamHandle) {}
GraphHandle Device::end_capture(StreamHandle) { return nullptr; }
uint64_t Device::graph_node_count(GraphHandle) { return 0; }
GraphExecHandle Device::instantiate_graph(GraphHandle) { return nullptr; }
void Device::launch_graph(GraphExecHandle, StreamHandle) {}
void Device::destroy_graph(GraphHandle) {}
void Device::destroy_graph_exec(GraphExecHandle) {}

void Device::memcpy_h2d(void* dst, const void* src, uint64_t bytes, StreamHandle) {
    if (bytes) std::memcpy(dst, src, size_t(bytes));
}
void Device::memcpy_d2h(void* dst, const void* src, uint64_t bytes, StreamHandle) {
    if (bytes) std::memcpy(dst, src, size_t(bytes));
}
void Device::memcpy_d2d(void* dst, const void* src, uint64_t bytes, StreamHandle) {
    if (bytes) std::memcpy(dst, src, size_t(bytes));
}

void Device::fill_i32(void* dst, int32_t value, uint64_t count, StreamHandle) {
    if (count == 0 || dst == nullptr) return;
    int32_t* p = static_cast<int32_t*>(dst);
    for (uint64_t i = 0; i < count; ++i) p[i] = value;
}

void Device::vram_usage(uint64_t& free_out, uint64_t& total_out) {
    free_out = 0;
    total_out = 0;
}

std::string Device::last_error_text() { return {}; }

#endif // EMBER_HAVE_HIP

std::string Device::probe_report() const {
    const DeviceInfo& i = info();
    std::ostringstream o;
    o << "ember device " << i.ordinal << ": " << i.name << "\n";
    if (!i.have_hip) {
        o << "  mode: null device (host-memory backing, no HIP calls; open() for a GPU)\n";
        return o.str();
    }
    o << "  gcnArchName: " << i.gcn_arch << " (family " << i.family << ")\n";
    o << "  compute units: " << i.cus;
    if (i.clock_khz > 0) o << " @ " << (i.clock_khz / 1000) << " MHz";
    o << "\n";
    o << "  VRAM: total " << (double(i.vram_total) / (1024.0 * 1024.0 * 1024.0))
      << " GiB, free at probe " << (double(i.vram_free) / (1024.0 * 1024.0 * 1024.0)) << " GiB\n";
    o << "  hipDeviceAttributeCanUseStreamWaitValue: "
      << (i.can_use_stream_wait_value < 0 ? std::string("unavailable (query failed)")
                                          : std::to_string(i.can_use_stream_wait_value))
      << "\n";
    o << "  canMapHostMemory: " << (i.can_map_host_memory ? "yes" : "no") << "\n";
    o << "  " << (i.integrated ? "INTEGRATED (APU: one pool, DESIGN 4.1)"
                              : "discrete (VRAM + host RAM tiers)")
      << "\n";
    o << "  WSL: " << (i.is_wsl ? "YES" : "no")
      << " (/dev/dxg " << (i.dxg_present ? "present" : "absent")
      << ", /proc/version: " << (i.kernel_version.empty() ? "?" : i.kernel_version) << ")\n";
    o << "  HIP runtime " << (i.hip_runtime_ver / 1000000) << "."
      << ((i.hip_runtime_ver / 1000) % 1000) << " driver "
      << (i.hip_driver_ver / 1000000) << "." << ((i.hip_driver_ver / 1000) % 1000) << "\n";
    return o.str();
}

} // namespace ember::rt
