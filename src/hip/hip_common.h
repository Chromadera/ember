// ember — device-side helpers shared by the src/hip kernels (P1a, item 5).
//
// Header-only, device+host: no cross-TU device calls (each kernel stays
// self-contained so the static library needs no device link step).
// Wave32 everywhere (AGENTS/DESIGN 6: never -mwavefrontsize64); all blocks
// are 256 threads = 8 waves unless a kernel says otherwise.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ember::dev {

// BF16 -> fp32 by bit shift (identical to ggml GGML_BF16_TO_FP32; the CPU
// reference uses the same rule, so parity tests compare like with like).
__device__ __host__ inline float bf16_to_f32(uint16_t b) {
    uint32_t bits = uint32_t(b) << 16;
    float f;
#ifdef __HIP_DEVICE_COMPILE__
    f = __uint_as_float(bits);
#else
    __builtin_memcpy(&f, &bits, sizeof(f));
#endif
    return f;
}

__device__ inline float sigmoid_f32(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ inline float silu_f32(float x) { return x / (1.0f + expf(-x)); }

// ---------------------------------------------------------------------------
// Block reductions. `red` points at 1024 floats of dynamic shared memory;
// the caller is responsible for __syncthreads() before the first use and
// after the last store. blockDim.x must be a power of two <= 1024.
// ---------------------------------------------------------------------------

__device__ inline float block_sum(float* red, float v, uint32_t tid, uint32_t width) {
    red[tid] = v;
    __syncthreads();
    for (uint32_t s = width >> 1; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    return red[0];
}

// Max over the block; on exact ties the LOWEST thread id wins, which the
// caller turns into "lowest index" by feeding (value, index) pairs where
// index order matches thread order.
__device__ inline float block_max(float* red, float v, uint32_t tid, uint32_t width) {
    red[tid] = v;
    __syncthreads();
    for (uint32_t s = width >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            // strictly-greater wins; ties keep the lower thread's value
            if (red[tid + s] > red[tid]) red[tid] = red[tid + s];
        }
        __syncthreads();
    }
    return red[0];
}

// Argmax with the lowest index on exact ties. `red` needs 2 * width floats.
// Lane i must own a contiguous index range (see the sampler), so that
// "lower thread" == "lower index".
__device__ inline void block_argmax(float* red, float value, int32_t index, uint32_t tid,
                                    uint32_t width, float* out_val, int32_t* out_idx) {
    red[2 * tid] = value;
    red[2 * tid + 1] = float(index);
    __syncthreads();
    for (uint32_t s = width >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            const float ov = red[2 * tid], on = red[2 * tid + 1];
            const float nv = red[2 * (tid + s)], nn = red[2 * (tid + s) + 1];
            if (nv > ov || (nv == ov && int32_t(nn) < int32_t(on))) {
                red[2 * tid] = nv;
                red[2 * tid + 1] = nn;
            }
        }
        __syncthreads();
    }
    *out_val = red[0];
    *out_idx = int32_t(red[1]);
}

// ---------------------------------------------------------------------------
// Order-preserving uint32 key for ANY float (including negatives): sorting
// the key as unsigned int sorts the float ascending. "Largest float" ==
// "largest key".
// ---------------------------------------------------------------------------
__device__ __host__ inline uint32_t f32_order_key(uint32_t bits) {
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Inverse of f32_order_key: recover the original float bits. Needed wherever
// a packed key is used to recompute a probability (the key itself is NOT a
// float bit pattern).
__device__ __host__ inline uint32_t f32_from_order_key(uint32_t key) {
    return (key & 0x80000000u) ? (key & 0x7FFFFFFFu) : ~key;
}

// ---------------------------------------------------------------------------
// The sampler PRNG (mirrored bit-for-bit by the CPU reference):
// xorshift64 followed by a 53-bit uniform in [0, 1).
// ---------------------------------------------------------------------------
__device__ __host__ inline uint64_t xs64_next(uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}
__device__ __host__ inline double xs64_uniform01(uint64_t& s) {
    return double(xs64_next(s) >> 11) * (1.0 / 9007199254740992.0);
}

// ---------------------------------------------------------------------------
// RDNA 4 (gfx12xx) wave-count grid padding:
// On gfx1200 / gfx1201, grids with exactly 1,024 or 2,048 wavefronts hit a
// hardware distributor cliff where memory read bandwidth drops sharply.
// Launching 1 extra idle block breaks the power-of-2 wave count with bit-exact
// results on any kernel whose extra block returns early without memory ops.
// Auto-enabled on gfx12xx; overridable with EMBER_WAVE_PAD=0/1.
// ---------------------------------------------------------------------------
inline bool rdna4_wave_pad_enabled() {
    static const bool on = []() -> bool {
        const char* env = std::getenv("EMBER_WAVE_PAD");
        if (env != nullptr) return std::atoi(env) != 0;
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess) {
            return false;
        }
        return std::strncmp(prop.gcnArchName, "gfx12", 5) == 0;
    }();
    return on;
}

inline uint32_t rdna4_wave_pad_dim(uint32_t dim, uint64_t other_dims, uint32_t block_threads) {
    if (dim == 0u || other_dims == 0ull || block_threads == 0u) return dim;
    const uint64_t wpg = (uint64_t(block_threads) + 31ull) / 32ull;
    const uint64_t waves = uint64_t(dim) * other_dims * wpg;
    if (rdna4_wave_pad_enabled() && (waves == 1024ull || waves == 2048ull)) {
        // Avoid landing on 2,048 when dim == 1 and waves == 1,024.
        const uint64_t next_waves = uint64_t(dim + 1u) * other_dims * wpg;
        return (next_waves == 2048ull) ? (dim + 2u) : (dim + 1u);
    }
    return dim;
}

inline uint32_t rdna4_wave_pad_x(uint32_t grid_x, uint32_t grid_y, uint32_t block_threads) {
    return rdna4_wave_pad_dim(grid_x, uint64_t(grid_y), block_threads);
}

} // namespace ember::dev
