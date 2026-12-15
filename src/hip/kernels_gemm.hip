// ember — prefill GEMM host dispatcher (P2a-1).
//
// The WMMA tile code lives in gemm_core.h; per-family explicit instantiations
// are split across kernels_gemm_*.hip so 7-arch fat-binary builds parallelise
// across -j8. M < 16 delegates to kern::gemv (the exact fp32 small-M path).
#include "ember/kernels_gemm.h"

#include "gemm_core.h"

#include <stdexcept>
#include <string>

namespace ember::kern {

namespace {

using GemmFn = void (*)(rt::StreamHandle, const void*, const SideScale&, const void*, XKind, void*,
                        uint32_t, uint32_t, uint64_t);

const GemmFn* dispatch(GgmlType t) {
    static const GemmFn table[] = {
        &detail::gemm_launch_type<GgmlType::F32>,   &detail::gemm_launch_type<GgmlType::F16>,
        &detail::gemm_launch_type<GgmlType::BF16>,  &detail::gemm_launch_type<GgmlType::Q8_0>,
        &detail::gemm_launch_type<GgmlType::IQ4_NL>, &detail::gemm_launch_type<GgmlType::NVFP4>,
        &detail::gemm_launch_type<GgmlType::Q4_K>,  &detail::gemm_launch_type<GgmlType::Q5_K>,
        &detail::gemm_launch_type<GgmlType::Q6_K>,  &detail::gemm_launch_type<GgmlType::IQ4_XS>,
        &detail::gemm_launch_type<GgmlType::F8_E4M3>, &detail::gemm_launch_type<GgmlType::Q2_0>,
        &detail::gemm_launch_type<GgmlType::IQ2_S>, &detail::gemm_launch_type<GgmlType::IQ3_XXS>,
        &detail::gemm_launch_type<GgmlType::IQ3_S>,
        &detail::gemm_launch_type<GgmlType::IQ2_XXS>,
        &detail::gemm_launch_type<GgmlType::IQ2_XS>,
        &detail::gemm_launch_type<GgmlType::IQ1_S>,
        &detail::gemm_launch_type<GgmlType::IQ1_M>,
    };
    switch (t) {
    case GgmlType::F32: return &table[0];
    case GgmlType::F16: return &table[1];
    case GgmlType::BF16: return &table[2];
    case GgmlType::Q8_0: return &table[3];
    case GgmlType::IQ4_NL: return &table[4];
    case GgmlType::NVFP4: return &table[5];
    case GgmlType::Q4_K: return &table[6];
    case GgmlType::Q5_K: return &table[7];
    case GgmlType::Q6_K: return &table[8];
    case GgmlType::IQ4_XS: return &table[9];
    case GgmlType::F8_E4M3: return &table[10];
    case GgmlType::Q2_0: return &table[11];
    case GgmlType::IQ2_S: return &table[12];
    case GgmlType::IQ3_XXS: return &table[13];
    case GgmlType::IQ3_S: return &table[14];
    case GgmlType::IQ2_XXS: return &table[15];
    case GgmlType::IQ2_XS: return &table[16];
    case GgmlType::IQ1_S: return &table[17];
    case GgmlType::IQ1_M: return &table[18];
    default: return nullptr;
    }
}

} // namespace

bool gemm_supported(GgmlType t) { return gemv_supported(t); }

size_t gemm_workspace_bytes(GgmlType, uint32_t, uint32_t, uint32_t, XKind) {
    // Fused dequant -> WMMA: both operand tiles live in LDS, no global scratch.
    return 0;
}

void gemm(rt::Device& d, rt::StreamHandle s, GgmlType type, const void* w, const SideScale& side,
          const void* x, XKind xk, void* y, uint32_t M, uint32_t N, uint32_t K, void* workspace,
          size_t workspace_bytes) {
    (void)workspace;
    (void)workspace_bytes;
    const GemmFn* fn = dispatch(type);
    if (fn == nullptr) {
        throw std::runtime_error(std::string("gemm: quant type ") + ggml_type_name(type) +
                                 " is not in the Phase-1 kernel set");
    }
    if (w == nullptr || x == nullptr || y == nullptr) {
        throw std::runtime_error("gemm: null pointer argument");
    }
    if (M == 0 || N == 0 || K == 0) throw std::runtime_error("gemm: zero dimension");
    if (M > 8192) throw std::runtime_error("gemm: M > 8192 not supported");
    const auto& ti = ggml_type_info(type);
    if (K % ti.block_size != 0 || K % 32 != 0) {
        throw std::runtime_error("gemm: K must be a multiple of the type's block size and of 32 (K=" +
                                 std::to_string(K) + ", type " + ggml_type_name(type) + ")");
    }
    if (side.block_k != 0) {
        if (type != GgmlType::F8_E4M3 && type != GgmlType::F32 && type != GgmlType::F16 &&
            type != GgmlType::BF16) {
            throw std::runtime_error(std::string("gemm: 2-D block_k side scale not supported for ") +
                                     ggml_type_name(type));
        }
        if (side.block_k % 32 != 0 || K % side.block_k != 0) {
            throw std::runtime_error("gemm: side block_k must be a multiple of 32 and divide K");
        }
        if (side.data == nullptr) {
            throw std::runtime_error("gemm: block_k side scale requires data");
        }
    }

    if (M < 16) {
        // Exact fp32 small-M path; same tile semantics as the decode kernels.
        gemv(d, s, type, w, side, x, xk, y, M, N, K);
        return;
    }
    (*fn)(s, w, side, x, xk, y, M, N, K);
}

} // namespace ember::kern
