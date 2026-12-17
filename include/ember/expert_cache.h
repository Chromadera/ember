// ember — Phase 4 tiered VRAM expert cache, placement planner, and online LFU (DESIGN §4.2, §5.3).
#pragma once

#include "ember/cpu_moe.h"
#include "ember/cpu_moe_fitq.h"
#include "ember/gguf.h"
#include "ember/kernels_fitq.h"
#include "ember/kernels_moe.h"
#include "ember/model_spec.h"
#include "ember/runtime.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace ember::detail {

struct LayerExpertMeta {
    GgmlType       gu_type = GgmlType::NVFP4;
    GgmlType       down_type = GgmlType::NVFP4;
    uint64_t       gate_bytes = 0;      // bytes for ONE expert's gate matrix
    uint64_t       up_bytes = 0;        // bytes for ONE expert's up matrix
    uint64_t       down_bytes = 0;      // bytes for ONE expert's down matrix
    uint64_t       up_off = 0;          // aligned offset inside one VRAM slot
    uint64_t       down_off = 0;        // aligned offset inside one VRAM slot
    uint64_t       slot_bytes = 0;      // total aligned bytes for one expert slot
    uint32_t       side_block_n = 0;    // 2-D block scale N block (0 for scalar/per-expert)
    uint32_t       side_block_k = 0;    // 2-D block scale K block (0 for scalar/per-expert)
    uint32_t       side_stride_gate = 0;// floats per expert in side_gate
    uint32_t       side_stride_up = 0;
    uint32_t       side_stride_down = 0;
    const float*   dev_side_gate = nullptr;
    const float*   dev_side_up = nullptr;
    const float*   dev_side_down = nullptr;
    kern::MoESlot  shared_slot{};       // entry [E] (always Tier-G resident)
};

// FITQ per-layer metadata (variable-size experts mixed across codes t2..t6 + plain8).
struct LayerFitqExpertMeta {
    struct Entry {
        const void*     gu_data = nullptr;
        uint64_t        gu_data_bytes = 0;
        const uint16_t* gu_s_row = nullptr;
        uint64_t        gu_s_row_bytes = 0;
        const uint32_t* gu_out_signs = nullptr;
        uint64_t        gu_out_signs_bytes = 0;
        float           gu_unit = 1.0f;
        uint8_t         gu_code = 255;
        uint16_t        gu_rot_out = 1;

        const void*     dn_data = nullptr;
        uint64_t        dn_data_bytes = 0;
        const uint16_t* dn_s_row = nullptr;
        uint64_t        dn_s_row_bytes = 0;
        const uint32_t* dn_out_signs = nullptr;
        uint64_t        dn_out_signs_bytes = 0;
        const uint32_t* dn_in_signs = nullptr;
        uint64_t        dn_in_signs_bytes = 0;
        float           dn_unit = 1.0f;
        uint8_t         dn_code = 255;
        uint16_t        dn_rot_in = 1;
        uint16_t        dn_rot_out = 1;

        uint64_t        dn_data_off = 0;
        uint64_t        gu_srow_off = 0;
        uint64_t        dn_srow_off = 0;
        uint64_t        gu_os_off = 0;
        uint64_t        dn_os_off = 0;
        uint64_t        dn_is_off = 0;
        uint64_t        packed_bytes = 0;
        uint32_t        need_granules = 1;
    };
    std::vector<Entry> experts;               // [E]
    const uint32_t*    gu_in_signs = nullptr; // layer shared group input signs (host ptr)
    uint32_t           gu_rot_in = 1;
    uint64_t           total_expert_bytes = 0;
    uint64_t           max_expert_bytes = 0;
};

struct ExpertPlacementPlan {
    uint64_t vram_total_bytes = 0;
    uint64_t vram_free_before_experts = 0;
    uint64_t vram_used_before_experts = 0;
    uint64_t vram_cap_bytes = 0;        // 0 if uncapped
    uint64_t vram_reserve_bytes = 0;
    uint64_t prefill_headroom_bytes = 0;
    uint64_t expert_budget_bytes = 0;
    uint64_t all_experts_bytes = 0;
    uint64_t cold_experts_bytes = 0;
    uint64_t host_mem_avail_bytes = 0;
    uint64_t host_budget_bytes = 0;       // effective TOTAL host budget (0 if auto resolved to 0);
                                          // auto-resolved when init/init_fitq got 0
    uint64_t host_kv_reserved_bytes = 0;  // host KV cold-store bytes reserved inside that budget
    uint64_t host_cold_budget_bytes = 0;  // host_budget_bytes - host_kv_reserved_bytes (saturating);
                                          // allowance for the anonymous cold-expert store
    uint64_t cold_host_store_bytes = 0;   // FITQ: sum of packed_bytes over cold experts;
                                          // GGUF: sum over cold experts of align64(gate+up+down+side);
                                          // actual bytes in the anon store when cold_store_anon
    bool     cold_store_anon = false;     // true if cold experts were copied to an anonymous block
    uint64_t slot_bytes = 0;
    uint32_t total_experts = 0;         // L * E
    uint32_t resident_experts = 0;
    uint32_t cold_experts = 0;
    bool     all_resident = true;
    bool     resident_packed = false; // all-resident experts packed per-expert [gate|up|down] (EMBER_EXPERT_PACK)
    bool     used_profile = false;
};

class ExpertCache {
public:
    ExpertCache() = default;
    ~ExpertCache();
    void release();

    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    // Inspect GGUF expert tensors, build zero-copy host pointers, measure live VRAM,
    // apply cap/reserve, allocate resident VRAM slots (contiguous fast path if all fit,
    // or fixed-slot slab in hybrid mode), and populate per-layer MoESlot[E+1] on device.
    // Phase 3 host budget (same semantics as init_fitq): host_budget_bytes==0 selects
    // auto (MemAvailable - 4 GiB, saturating at 0); host_kv_reserved_bytes is the trunk+MTP
    // host cold KV already accounted inside that budget; host_cold_anon copies the
    // cold-expert set (gate/up/down + side arrays, byte-level, quant-agnostic) into
    // one anonymous host block (legacy zero-copy mmap if false);
    // pre_kv_mem_avail_bytes > 0 supplies MemAvailable sampled BEFORE TokenPool KV
    // allocation so cold_kv_ is not double-counted.
    void init(rt::Device& dev, const GgufFile& gguf, const ModelSpec& spec,
              const std::vector<LayerExpertMeta>& metas,
              const std::vector<std::vector<cpu::HostExpert>>& host_experts,
              double vram_cap_gib, uint64_t vram_reserve_mib,
              uint64_t prefill_headroom_bytes,
              const std::string& profile_path, bool online_lfu,
              bool warm_cold_experts,
              uint64_t host_budget_bytes,
              uint64_t host_kv_reserved_bytes,
              bool host_cold_anon,
              uint64_t pre_kv_mem_avail_bytes = 0);

    // FITQ-only Phase 3 host budget: host_budget_bytes==0 selects auto
    // (MemAvailable - 4 GiB, saturating at 0); host_kv_reserved_bytes is the trunk+MTP
    // host cold KV already accounted inside that budget; host_cold_anon copies the
    // cold-expert set into one anonymous host block (legacy zero-copy mmap if false);
    // pre_kv_mem_avail_bytes > 0 supplies MemAvailable sampled BEFORE TokenPool KV
    // allocation so cold_kv_ is not double-counted.
    void init_fitq(rt::Device& dev, const ModelSpec& spec,
                   const std::vector<LayerFitqExpertMeta>& fitq_metas,
                   const std::vector<std::vector<cpu::FitqCpuExpert>>& host_fitq_experts,
                   double vram_cap_gib, uint64_t vram_reserve_mib,
                   uint64_t prefill_headroom_bytes,
                   const std::string& profile_path, bool online_lfu,
                   bool warm_cold_experts,
                   uint64_t host_budget_bytes,
                   uint64_t host_kv_reserved_bytes,
                   bool host_cold_anon,
                   uint64_t pre_kv_mem_avail_bytes = 0);

    bool     is_fitq() const { return is_fitq_; }
    bool     is_hybrid() const { return !plan_.all_resident; }
    bool     layer_all_resident(uint32_t il) const {
        return layer_cold_count_[il] == 0u &&
               (il >= borrowed_layer_mask_.size() || borrowed_layer_mask_[il] == 0u);
    }
    bool     cold_store_mlocked() const { return cold_store_mlocked_; }
    const ExpertPlacementPlan& plan() const { return plan_; }

    // Test-only override for null-device VRAM simulation (ignored on real GPUs).
    void set_null_device_vram_for_test(uint64_t free_bytes, uint64_t total_bytes) {
        null_vram_free_override_ = free_bytes;
        null_vram_total_override_ = total_bytes;
    }

    const void* moe_slots_dev(uint32_t il) const { return slots_dev_[il].dev; }
    const void* fitq_moe_slots_dev(uint32_t il) const { return slots_dev_[il].dev; }
    const std::vector<cpu::HostExpert>& host_experts(uint32_t il) const { return host_experts_[il]; }
    const std::vector<cpu::FitqCpuExpert>& host_fitq_experts(uint32_t il) const {
        return host_fitq_experts_[il];
    }
    const uint8_t* resident_mask(uint32_t il) const {
        if (il < borrowed_layer_mask_.size() && borrowed_layer_mask_[il] != 0u) {
            return all_cold_mask_.data();
        }
        return resident_mask_[il].data();
    }
    const LayerExpertMeta& meta(uint32_t il) const { return metas_[il]; }
    const LayerFitqExpertMeta& fitq_meta(uint32_t il) const { return fitq_metas_[il]; }
    const kern::MoESlot& host_slot_entry(uint32_t il, uint32_t e) const { return host_slots_[il][e]; }
    const kern::FitqMoESlot& host_fitq_slot_entry(uint32_t il, uint32_t e) const {
        return host_fitq_slots_[il][e];
    }

    // Advance LFU decay clock once per decode/verify step (doorbell and non-doorbell),
    // independent of whether layer 0 hit VRAM.
    void tick_step();

    // Credit GPU hits for layers that had zero cold misses in doorbell mode.
    void record_gpu_hits(uint64_t n_hits);

    // Record routed expert hits for layer `il` (from host mailbox) and optionally
    // schedule an async LFU hot-swap promotion on `copy_stream` AFTER `after_compute_ev`.
    // Returns true if a promotion was enqueued (caller should wait on `ev_promote_done`
    // before next step's layer `il` if needed, or sync copy_stream at step boundary).
    bool record_and_maybe_promote(uint32_t il, const int32_t* ids, uint32_t n_ids,
                                  rt::StreamHandle copy_stream,
                                  rt::EventHandle after_compute_ev,
                                  rt::EventHandle promote_done_ev);

    // Wait on any pending promotion copy before modifying slots (e.g. before prefill).
    void flush_promotions(rt::StreamHandle copy_stream);

    // Temporarily lend hybrid VRAM expert slabs to an on-demand consumer (e.g. elastic
    // VisionEncoder) and restore them verbatim afterwards without invalidating slots_dev_
    // pointers (so captured hipGraphs remain valid). Returns bytes freed.
    uint64_t borrow_vram(uint64_t need_bytes, rt::StreamHandle copy_stream);
    void     restore_vram(rt::StreamHandle copy_stream);
    bool     has_borrowed_vram() const { return !borrowed_layers_.empty(); }

    // Pack one cold expert `(il, e)` contiguously into `dst_host` (slot_bytes).
    void pack_expert_host(uint32_t il, uint32_t e, void* dst_host,
                          cpu::CpuMoeExecutor* pool = nullptr) const;
    void pack_fitq_expert_host(uint32_t il, uint32_t e, void* dst_host,
                               cpu::CpuMoeExecutor* pool = nullptr) const;

    // Build a MoESlot pointing at a temporary VRAM staging slot `dev_base` for `(il, e)`.
    kern::MoESlot make_staged_slot(uint32_t il, uint32_t e, void* dev_base) const;
    kern::FitqMoESlot make_fitq_staged_slot(uint32_t il, uint32_t e, void* dev_base) const;
    uint64_t max_expert_slot_bytes() const { return max_slot_bytes_; }

    void dump_profile(const std::string& path) const;
    std::string report() const;

    uint64_t total_gpu_hits() const { return gpu_hits_; }
    uint64_t total_cpu_misses() const { return cpu_misses_; }
    uint64_t total_promotions() const { return promotions_; }

private:
    void load_profile(const std::string& path,
                      std::vector<std::vector<uint64_t>>& counts) const;

    rt::Device* dev_ = nullptr;
    uint32_t n_layers_ = 0;
    uint32_t n_experts_ = 0;
    bool     online_lfu_ = true;
    bool     is_fitq_ = false;
    uint64_t max_slot_bytes_ = 0;

    ExpertPlacementPlan plan_{};
    std::vector<LayerExpertMeta> metas_;
    std::vector<std::vector<cpu::HostExpert>> host_experts_; // [L][E] zero-copy mmap ptrs
    std::vector<std::vector<kern::MoESlot>>   host_slots_;   // [L][E+1] mirror of device table
    std::vector<LayerFitqExpertMeta>                  fitq_metas_;
    std::vector<std::vector<cpu::FitqCpuExpert>>      host_fitq_experts_;
    std::vector<std::vector<kern::FitqMoESlot>>       host_fitq_slots_;
    std::vector<std::vector<int32_t>>                 granule_owner_;
    std::vector<std::vector<int32_t>>                 fitq_granule_start_;
    std::vector<std::vector<uint32_t>>                fitq_granule_cnt_;
    std::vector<uint32_t>                             layer_granules_;
    std::vector<rt::DeviceBuffer>             slots_dev_;    // [L] MoESlot[E+1] / FitqMoESlot[E+1]

    bool promote_fitq(uint32_t il, uint32_t cold_e, float hottest_cold_freq,
                      rt::StreamHandle copy_stream, rt::EventHandle after_compute_ev,
                      rt::EventHandle promote_done_ev);
    void free_fitq_cold_extent(uint64_t off, uint64_t len);
    bool alloc_fitq_cold_extent(uint64_t need, uint64_t& out_off);

    // Phase 3 anonymous cold-expert host store (hybrid only, GGUF or FITQ): one
    // mmap'd MAP_ANONYMOUS block holding every cold expert (FITQ Entry offsets, or
    // GGUF per-expert gate/up/down/side layout). The corresponding host cold
    // pointers are repointed into it; the source file-backed pages are then
    // dropped. Online LFU promotions recycle slots/extents 1:1. Freed by release().
    void*     cold_host_store_ = nullptr;
    uint64_t  cold_host_store_alloc_ = 0;  // mmap length (== plan_.cold_host_store_bytes)
    bool      cold_store_mlocked_ = false; // opt-in mlock result (EMBER_MLOCK_COLD=1)

    // GGUF online LFU 1:1 cold-store tracking
    std::vector<std::vector<cpu::HostExpert>> orig_host_experts_; // [L][E] original mmap ptrs
    std::vector<std::vector<uint8_t*>>        cold_store_slot_;   // [L][E] slot ptr in cold_host_store_ or nullptr

    // FITQ online LFU variable-size cold-store tracking
    std::vector<std::vector<LayerFitqExpertMeta::Entry>> orig_fitq_metas_;        // [L][E] original mmap Entries
    std::vector<std::vector<cpu::FitqCpuExpert>>         orig_host_fitq_experts_; // [L][E] original mmap CPU views
    std::vector<std::vector<uint64_t>>                   fitq_cold_off_;          // [L][E] offset in cold_host_store_
    std::vector<std::vector<uint64_t>>                   fitq_cold_len_;          // [L][E] length in cold_host_store_ (0=not stored)
    std::vector<std::pair<uint64_t, uint64_t>>           fitq_cold_free_;         // coalesced free (off, len) extents

    // Test-only simulated VRAM for null device (0 = disabled)
    uint64_t  null_vram_free_override_ = 0;
    uint64_t  null_vram_total_override_ = 0;

    // Fast path (all_resident): contiguous per-layer buffers (or single slab for FITQ)
    std::vector<rt::DeviceBuffer> full_exps_dev_;
    rt::DeviceBuffer              vram_slab_;

    // Hybrid path: per-layer VRAM slabs (enables fine-grained elastic VRAM borrowing
    // for on-demand VisionEncoder/prefill without touching unaffected layers or slots_dev_ addrs)
    std::vector<rt::DeviceBuffer> layer_slabs_;              // [L]
    std::vector<uint64_t>         layer_slab_bytes_;         // [L]
    std::vector<uint32_t>         borrowed_layers_;          // temporarily freed layers
    std::vector<uint8_t>          borrowed_layer_mask_;      // [L] 1 = currently borrowed
    std::vector<uint8_t>          all_cold_mask_;            // [E] all zeros (view for borrowed layers)
    rt::HostBuffer                promote_stage_[2]{};       // 2-slot pinned host bounce buffers
    rt::HostBuffer                slot_patch_host_[2]{};     // 2-slot MoESlot pinned bounce buffers
    rt::EventHandle               ev_stage_done_[2]{nullptr, nullptr};
    bool                          stage_inflight_[2]{false, false};
    uint32_t                      promote_stage_idx_ = 0u;
    bool                          promote_inflight_ = false;
    bool                          tick_step_used_ = false;
    std::vector<std::vector<uint8_t>> resident_mask_;        // [L][E] 1 = VRAM, 0 = host
    std::vector<std::vector<int32_t>> slot_of_;              // [L][E] per-layer slot index or -1
    std::vector<std::vector<uint32_t>> resident_list_;       // [L] list of resident expert IDs
    std::vector<uint32_t>             layer_cold_count_;     // [L]

    // Online LFU + profiling stats
    std::vector<std::vector<float>>    lfu_freq_;            // [L][E] decayed frequency
    std::vector<std::vector<uint64_t>> profile_hits_;        // [L][E] lifetime hits
    uint64_t decay_ticks_ = 0;
    uint64_t gpu_hits_ = 0;
    uint64_t cpu_misses_ = 0;
    uint64_t promotions_ = 0;
    uint32_t warmed_cold_experts_ = 0;
    uint64_t warmed_cold_bytes_ = 0;
    double   warm_cold_ms_ = 0.0;
};

} // namespace ember::detail
