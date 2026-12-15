// ember — Phase 4 runtime-dispatched SIMD CPU cold-expert MoE engine (DESIGN §5.3).
//
// Computes cold (host-resident / mmap) routed experts on a persistent
// spin-with-backoff CPU thread pool, overlapped with GPU hot-expert execution.
//
// Runtime ISA dispatch via CPUID (one portable binary builds on both Zen 4/5
// AVX-512 hosts and Intel AVX2+VNNI hosts):
//   - AVX-512 VNNI (+ AVX-512 BF16 for F8_E4M3)
//   - AVX2 + AVX-VNNI
//   - AVX2 + FMA
//   - Portable scalar fallback
//
// Determinism: cold expert contributions are accumulated in strict ascending
// expert-index order for every token (matching GPU k_moe_reduce and HF index_add_).
#pragma once

#include "ember/quant.h"
#include "ember/cpu_moe_fitq.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ember::cpu {

enum class SimdIsa : uint32_t {
    Scalar = 0,
    Avx2 = 1,
    Avx2Vnni = 2,
    Avx512Vnni = 3,
};

const char* simd_isa_name(SimdIsa isa);
SimdIsa     detect_simd_isa();
bool        cpu_supports_isa(SimdIsa isa);
bool        cpu_has_avx512_bf16();

// Host pointers for a single routed expert (mmap'd GGUF or host RAM).
// gate/up: [F][H] rows (K = H); down: [H][F] rows (K = F).
// side_* point at fp32 scale data for THIS expert (may be null).
// When side_block_n / side_block_k are both > 0, side_* is a 2-D block scale
// grid (e.g. 128x128 for F8_E4M3); otherwise side_*[0] is a scalar per-expert scale.
struct HostExpert {
    const uint8_t* gate = nullptr;
    const uint8_t* up = nullptr;
    const uint8_t* down = nullptr;
    const float*   side_gate = nullptr;
    const float*   side_up = nullptr;
    const float*   side_down = nullptr;
    uint32_t       side_block_n = 0;
    uint32_t       side_block_k = 0;
};

struct CpuMoeTask {
    GgmlType          gu_type = GgmlType::NVFP4;
    GgmlType          down_type = GgmlType::NVFP4;
    const HostExpert* experts = nullptr;       // [E]
    const uint8_t*    resident_mask = nullptr; // [E] 1 = resident on GPU (skip), 0 = cold on CPU
    const int32_t*    ids = nullptr;           // [M][k] routed expert ids
    const float*      weights = nullptr;       // [M][k] routing weights
    const float*      x = nullptr;             // [M][H] fp32 activations
    float*            y_cold = nullptr;        // [M][H] fp32 output (overwritten with cold sum)
    uint32_t          M = 1;
    uint32_t          E = 0;
    uint32_t          k = 0;
    uint32_t          H = 0;
    uint32_t          F = 0;
};

struct CpuMoeStats {
    uint32_t cold_expert_evals = 0; // sum of unique cold (expert, token) evaluations
    uint32_t cold_unique_experts = 0;
};

struct CpuFitqMoeTask {
    const FitqCpuExpert* experts = nullptr;       // [n_experts] mmap'd FITQ host experts
    const uint8_t*       resident_mask = nullptr; // [n_experts] 1 = on GPU (skip), 0 = on CPU; null = all CPU
    const uint32_t*      gu_in_signs = nullptr;   // shared layer input group signs (null if rot_in == 1)
    uint32_t             gu_rot_in = 1;
    const float*         x = nullptr;             // [M * H] fp32
    const int32_t*       ids = nullptr;           // [M * topk]
    const float*         weights = nullptr;       // [M * topk]
    float*               y_cold = nullptr;        // [M * H] fp32 output (zeroed if no cold hits)
    uint32_t             M = 0;
    uint32_t             topk = 0;
    uint32_t             H = 0;
    uint32_t             F = 0;
};

class CpuMoeExecutor {
public:
    // n_threads == 0 picks a polite default based on hardware concurrency (capped to 16).
    // isa_override < 0 uses runtime CPUID detection (recommended); >= 0 forces an ISA for tests.
    explicit CpuMoeExecutor(uint32_t n_threads = 0, int isa_override = -1);
    ~CpuMoeExecutor();

    CpuMoeExecutor(const CpuMoeExecutor&) = delete;
    CpuMoeExecutor& operator=(const CpuMoeExecutor&) = delete;

    uint32_t n_threads() const;
    SimdIsa  isa() const;

    // Execute all cold routed experts in `task`, writing the deterministic
    // ascending-expert-order sum into task.y_cold[0 .. M*H - 1].
    // If all routed experts are resident, zeroes y_cold and returns immediately.
    CpuMoeStats run(const CpuMoeTask& task);
    CpuMoeStats run_fitq(const CpuFitqMoeTask& task);

    // Parallel host memcpy helper using the same persistent thread pool (for staging
    // cold experts from mmap into pinned host buffers during prefill streaming).
    void parallel_memcpy(void* dst, const void* src, uint64_t bytes);

    // Parallel range dispatch over [0, count) using the persistent SpinPool (1 barrier).
    void parallel_for_items(uint32_t count,
                            void (*fn)(uint32_t begin, uint32_t end, void* ctx),
                            void* ctx);

    // Hint that an active decode/verify step is in progress: extends worker spin
    // window (4 ms vs 150 us) to avoid inter-layer futex wakes; setting false
    // lets workers return to idle sleep immediately (0% idle CPU burn).
    void set_active_step(bool active);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ember::cpu
