// ember HIP toolchain smoke (P0.2).
//
// Purpose: prove the local toolchain (ROCm 7.16 / clang 24) and the Salad
// toolchain (ROCm 7.2.4 / clang 22) accept every target arch we ship —
// gfx1100/1101/1102 (RDNA3), gfx1150/1151 (RDNA3.5), gfx1200/1201 (RDNA4) —
// and that one WMMA intrinsic per family compiles. The binary is built but
// NEVER run (no GPU is touched; the local card serves the owner's model).
//
// The kernel is visible to the host pass unconditionally so the fatbin with
// the real instruction is embedded (kernels hidden behind device-only
// #if guards produce an empty fatbin; see docs/BUILD.md).
//
// Arch macros: this toolchain predefines the UPPERCASE family macros
// __GFX11__ / __GFX12__ (and per-GPU __gfx1100__ etc.). The lowercase
// __gfx11__ / __gfx12__ names in DESIGN.md §6 do NOT exist here.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

typedef _Float16 halfx16 __attribute__((ext_vector_type(16)));
typedef _Float16 halfx8  __attribute__((ext_vector_type(8)));
typedef float    floatx8 __attribute__((ext_vector_type(8)));

// One kernel; the body picks the WMMA variant of the compiled device target.
__global__ void ember_wmma_smoke(const halfx16* a, const halfx16* b, float* c) {
#if defined(__GFX11__)
    // RDNA3 / RDNA3.5: 256b operand layout, A/B replicated across both
    // half-waves (16 halves per lane per operand).
    halfx16 ha = *a, hb = *b;
    floatx8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    floatx8 out = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ha, hb, acc);
    c[threadIdx.x & 7] = out[threadIdx.x & 7];
#elif defined(__GFX12__)
    // RDNA4: 128b operand layout, no replication (8 halves per lane).
    halfx8 ha = *(const halfx8*)a, hb = *(const halfx8*)b;
    floatx8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    floatx8 out = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ha, hb, acc);
    c[threadIdx.x & 7] = out[threadIdx.x & 7];
#else
    // host pass (or an unexpected target): empty body; the kernel is still
    // registered so the fatbin carries the device build.
    (void)a; (void)b; (void)c;
#endif
}

int main() {
    // Intentionally launches nothing: this target is build-only.
    std::printf("ember_hip_smoke: built for %s (never executed)\n",
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || \
    defined(__gfx1201__)
                "an RDNA3/3.5/4 target"
#else
                "host"
#endif
    );
    return 0;
}
