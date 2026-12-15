// ember — HIP runtime wrappers with allocation tracking (P1a, item 1).
//
// One `rt::Device` owns the HIP context, streams/events, device and pinned
// host memory. A previous engine's failure was a placement planner that did not
// count its own allocations, so EVERY allocation here goes through an
// `AllocTracker` (name, bytes, class), and `AllocTracker::report()` prints
// planned vs actual with per-class totals.
//
// When Ember is built without HIP (EMBER_ENABLE_HIP=OFF, or find_package(hip)
// failed), `Device::open()` returns a null device backed by ordinary host
// memory: the whole bookkeeping path (tracker, arena, pool, loader) stays
// unit-testable on the CPU, and this header never mentions a HIP type —
// streams and events are opaque handles (void*) either way.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ember::rt {

// Opaque stream/event/graph handles (hipStream_t / hipEvent_t / hipGraph_t / hipGraphExec_t).
using StreamHandle    = void*;
using EventHandle     = void*;
using GraphHandle     = void*;
using GraphExecHandle = void*;

// ---------------------------------------------------------------------------
// Allocation classes (the placement-planner vocabulary, DESIGN §4)
// ---------------------------------------------------------------------------

enum class MemClass : uint8_t {
    Weights,     // Tier-G weights
    Expert,      // expert-cache slots (Tier E)
    KvPool,      // paged token pool (KV + indexer block keys)
    State,       // per-slot state containers (GDN/conv/PLE, page tables)
    Workspace,   // activations / scratch
    PinnedHost,  // host allocations: token embedding, mailboxes, staging
    Other,
};
const char* mem_class_name(MemClass c);
const char* mem_class_tag(MemClass c); // short lowercase tag for reports

// ---------------------------------------------------------------------------
// AllocTracker — every device/pinned allocation is recorded here
// ---------------------------------------------------------------------------

// One planned row (from the placement plan, before anything is allocated).
struct PlannedAlloc {
    std::string name;
    uint64_t    bytes = 0;
    MemClass    cls = MemClass::Other;
};

// One live allocation. `ptr` keys the unrecord() path.
struct ActualAlloc {
    std::string name;
    uint64_t    bytes = 0;
    MemClass    cls = MemClass::Other;
    const void* ptr = nullptr;
};

class AllocTracker {
public:
    // Declare what the plan intends to allocate (may be called before or
    // after the actual allocations; matching is by name).
    void plan(std::string name, uint64_t bytes, MemClass cls);

    // Record a live allocation (called by Device::alloc / alloc_host).
    void record(std::string name, uint64_t bytes, MemClass cls, const void* ptr);
    // Mark freed (called by Device::free / free_host). Unknown ptr is a no-op
    // that increments a "bad unrecord" counter (surfaced in the report).
    void unrecord(const void* ptr);

    // --- queries --------------------------------------------------------------
    uint64_t planned_bytes() const;
    uint64_t planned_bytes(MemClass cls) const;
    size_t   planned_count() const { return planned_.size(); }
    uint64_t live_bytes() const;               // sum of live actuals
    uint64_t live_bytes(MemClass cls) const;
    size_t   live_count() const { return live_.size(); }
    uint64_t peak_live_bytes() const { return peak_live_; }
    uint32_t bad_unrecords() const { return bad_unrecords_; }

    // Actual bytes recorded for `name` so far (0 when the name is unknown).
    uint64_t actual_bytes_for(const std::string& name) const;

    // --- the guardrail report ---------------------------------------------------
    // Table of planned rows (name, class, planned bytes, actual bytes, delta)
    // followed by actuals that matched no plan, per-class totals, and the
    // total delta. Every mismatch prints a `MISMATCH` marker line so a
    // fat-fingered planner is impossible to miss.
    std::string report() const;

    // Compact machine line for logs: planned=X actual=Y live=Z.
    std::string summary_line() const;

private:
    std::vector<PlannedAlloc> planned_;
    std::vector<ActualAlloc> live_; // ptr-sorted? no: unrecord scans; sizes are small
    uint64_t planned_total_ = 0;
    uint64_t live_total_ = 0;
    uint64_t peak_live_ = 0;
    uint32_t bad_unrecords_ = 0;
};

// ---------------------------------------------------------------------------
// Pinned host pool — size-class pool over big pinned host blocks
// ---------------------------------------------------------------------------

class Device;

class PinnedPool {
public:
    // `device` provides the (pinned or plain-host) backing allocations; every
    // chunk is tracked under PinnedHost.
    explicit PinnedPool(Device& device, const std::string& name = "pinned_pool");
    ~PinnedPool();

    PinnedPool(const PinnedPool&) = delete;
    PinnedPool& operator=(const PinnedPool&) = delete;

    // Borrow a chunk of at least `bytes` (rounded up to a size class).
    // Chunks > 4 MiB are dedicated (exact size, unpooled).
    void* get(uint64_t bytes, const std::string& name);
    // Return a chunk (must come from get(); no-op on foreign pointers).
    void put(void* p);

    uint64_t bytes_in_use() const { return in_use_; }
    uint64_t bytes_cached() const { return cached_; }
    uint32_t chunks_live() const { return live_; }

private:
    struct Chunk {
        void*    p = nullptr;
        uint64_t bytes = 0;    // capacity handed to the caller
        uint64_t block = 0;    // backing block bytes
        bool    dedicated = false;
    };
    static uint64_t size_class(uint64_t bytes); // 0 => dedicated

    Device& device_;
    std::string name_;
    std::vector<Chunk> all_;     // every chunk handed out or cached
    std::vector<uint32_t> free_;// indices into all_ that are on the free list
    uint64_t in_use_ = 0;       // sum of chunk bytes currently borrowed
    uint64_t cached_ = 0;       // sum of chunk bytes sitting in free_
    uint32_t live_ = 0;
};

// ---------------------------------------------------------------------------
// Device — HIP context, streams, events, memory, capability probe
// ---------------------------------------------------------------------------

struct DeviceBuffer {
    void*       dev = nullptr;  // device pointer (host pointer on the null device)
    uint64_t    bytes = 0;
    std::string name;
    MemClass    cls = MemClass::Other;
};

struct HostBuffer {
    void*       host = nullptr;
    uint64_t    bytes = 0;
    bool        pinned = false;
    std::string name;
    MemClass    cls = MemClass::PinnedHost;
    // Device alias of `host` when the allocation is GPU-mappable
    // (alloc_host_mapped_noncoherent). nullptr elsewhere, so the older
    // aggregate initialisations keep compiling unchanged.
    void*       dev = nullptr;
    bool        mapped = false;
};

struct DeviceInfo {
    bool        have_hip = false;
    int         ordinal = 0;
    std::string name;            // "AMD Radeon RX 7900 XTX" or "null-device"
    std::string gcn_arch;        // "gfx1100" / "gfx1201" / ""
    std::string family;          // "gfx11" / "gfx12" / "" derived from gcn_arch
    int         cus = 0;         // compute units
    int         clock_khz = 0;
    uint64_t    vram_total = 0;  // hipDeviceProp totalGlobalMem
    uint64_t    vram_free = 0;   // hipMemGetInfo at probe time
    int         can_use_stream_wait_value = -1; // hipDeviceAttributeCanUseStreamWaitValue
    bool        can_map_host_memory = false;
    bool        integrated = false; // hipDeviceAttributeIntegrated
    int         hip_runtime_ver = 0;
    int         hip_driver_ver = 0;
    bool        is_wsl = false;      // /dev/dxg exists or /proc/version says microsoft
    bool        dxg_present = false; // /dev/dxg exists
    bool        wsl_mapped_host_ok = false; // live probe succeeded for mapped host memory on WSL2
    std::string kernel_version;      // /proc/version first line (WSL evidence)

    // HostTiered KV (kv_pool.h) needs pinned host memory the GPU can map
    // directly (zero-copy). Native Linux uses can_map_host_memory directly;
    // WSL2 requires a live probe (wsl_mapped_host_ok) so older ROCm/WDDM stacks
    // safely fall back to KvStorageMode::VramOnly while ROCm 7.2+ WSL2 unlocks
    // HostTiered KV. The null device answers true: host memory *is* device memory.
    bool host_tiered_capable() const {
        return !have_hip || (can_map_host_memory && (!is_wsl || wsl_mapped_host_ok));
    }

    // Ember targets RDNA 3 / 3.5 / 4 (gfx11xx, gfx12xx). Null device answers true.
    bool is_rdna3_plus() const {
        return !have_hip || family == "gfx11" || family == "gfx12";
    }
};

// Pure selection policy (unit-tested on CPU without touching a GPU):
// Picks the best RDNA3+ (gfx11/gfx12) device from `devices`, returning its
// ordinal or -1 if none is RDNA3+. Prefers discrete GPUs over integrated APUs
// unless an integrated RDNA3+ APU (e.g. Strix Halo) has strictly larger total
// memory than every discrete RDNA3+ GPU (or no discrete RDNA3+ GPU exists).
// Breaks ties by larger vram_total, then CU count, then lowest ordinal.
int pick_best_rdna3_device(const std::vector<DeviceInfo>& devices);

class Device {
public:
    // Enumerates visible HIP devices (honours ROCR_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES).
    // Returns empty when built without HIP or if no HIP devices exist.
    static std::vector<DeviceInfo> enumerate();
    // Picks the best RDNA3+ device ordinal via pick_best_rdna3_device(), or -1 if none.
    static int pick_best_ordinal();
    // Opens device `ordinal` (honours ROCR_VISIBLE_DEVICES). Passing ordinal < 0
    // auto-selects the best RDNA3+ GPU (skipping non-RDNA3 iGPUs such as gfx1036).
    // Returns the null device when Ember is built without HIP; a HIP failure throws.
    static std::unique_ptr<Device> open(int ordinal = 0);
    // The null device EXPLICITLY (host-memory backing, no HIP call at all):
    // the CPU test suite uses this in every build so a plain `ctest` never
    // touches a GPU. GPU coverage lives in tests/hip.
    static std::unique_ptr<Device> open_null();
    ~Device();

    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    bool is_null() const; // true when built without HIP (or not yet opened)
    const DeviceInfo& info() const;
    // Human-readable probe: arch, CUs, VRAM, wait-value, mappable host
    // memory, integrated vs discrete, WSL detection.
    std::string probe_report() const;

    AllocTracker& tracker();

    // -- memory (all tracked) ---------------------------------------------------
    DeviceBuffer alloc(uint64_t bytes, const std::string& name, MemClass cls = MemClass::Other);
    // Pinned (hipHostMalloc) on the real device; plain host memory otherwise.
    HostBuffer alloc_host(uint64_t bytes, const std::string& name,
                          MemClass cls = MemClass::PinnedHost, bool pinned = true);
    // Pinned host memory the GPU can address directly (zero-copy):
    // hipHostMallocMapped | hipHostMallocNonCoherent + hipHostGetDevicePointer,
    // with MADV_HUGEPAGE for >= 2 MiB slabs. Never hipHostMallocCoherent
    // (P0.8 measured -11% GEMV bandwidth under coherent polling).
    //
    // `dev` is set and `mapped == true` on success. When the device cannot map
    // host memory (WSL2, !canMapHostMemory) or the flag combination is
    // unsupported, this degrades to a plain pinned allocation with
    // `mapped == false` (the caller decides: KvStorageMode::HostTiered refuses
    // to construct, the placement planner keeps VramOnly).
    HostBuffer alloc_host_mapped_noncoherent(uint64_t bytes, const std::string& name,
                                             MemClass cls = MemClass::PinnedHost);
    // Small coherent mapped host allocation (hipHostMallocMapped | hipHostMallocCoherent)
    // for low-latency GPU<->CPU signaling (e.g. hybrid MoE doorbell). Degrades to
    // `mapped == false` if unsupported.
    HostBuffer alloc_host_mapped_coherent(uint64_t bytes, const std::string& name,
                                          MemClass cls = MemClass::PinnedHost);
    void free(DeviceBuffer& b);
    void free_host(HostBuffer& b);

    // -- streams / events ---------------------------------------------------------
    StreamHandle make_stream();
    void destroy_stream(StreamHandle s);
    EventHandle make_event(bool enable_timing = false);
    void destroy_event(EventHandle e);
    void record_event(EventHandle e, StreamHandle s);
    void wait_event(StreamHandle waiting, EventHandle e);
    void sync_event(EventHandle e);
    float elapsed_ms(EventHandle start, EventHandle end);
    void sync_stream(StreamHandle s);
    void sync_device();

    // -- HIP graphs (stream capture & execution) ---------------------------------
    void            begin_capture(StreamHandle s);
    GraphHandle     end_capture(StreamHandle s);
    uint64_t        graph_node_count(GraphHandle g);
    GraphExecHandle instantiate_graph(GraphHandle g);
    void            launch_graph(GraphExecHandle ge, StreamHandle s);
    void            destroy_graph(GraphHandle g);
    void            destroy_graph_exec(GraphExecHandle ge);

    // -- copies (synchronous; the null device memcpy's) ----------------------------
    void memcpy_h2d(void* dst, const void* src, uint64_t bytes, StreamHandle s = nullptr);
    void memcpy_d2h(void* dst, const void* src, uint64_t bytes, StreamHandle s = nullptr);
    void memcpy_d2d(void* dst, const void* src, uint64_t bytes, StreamHandle s = nullptr);
    // int32 fill (hipMemsetD32Async) — used to invalidate KV hot-cache
    // directories without a kernel launch. Synchronises when s == nullptr,
    // exactly like the memcpy helpers above.
    void fill_i32(void* dst, int32_t value, uint64_t count, StreamHandle s = nullptr);

    // -- device state ---------------------------------------------------------------
    void vram_usage(uint64_t& free_out, uint64_t& total_out);
    // Last error text from the HIP runtime ("" when clean); never throws.
    std::string last_error_text();

private:
    struct Impl;
    Device();
    std::unique_ptr<Impl> impl_;
};

} // namespace ember::rt
