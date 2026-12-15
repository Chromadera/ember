// ember — generic quantised GEMV / small-M GEMM host dispatcher (P1b-B, item 1).
//
// Kernel templates live in gemv_core.h and are explicitly instantiated across
// per-family kernels_gemv_*.hip TUs so 7-arch fat-binary builds parallelise
// across -j8 cores. M in 17..64 slices cleanly into <=16-token launches.
#include "ember/kernels_gemv.h"

#include "gemv_core.h"

#include <limits>
#include <stdexcept>
#include <string>

namespace ember::kern {

namespace {

namespace embdev = ::ember::dev;

struct GemvDispatch {
    void (*gemv)(rt::StreamHandle, const void*, const SideScale&, const void*, XKind, void*,
                 uint32_t, uint32_t, uint64_t);
    void (*gemv_multi)(rt::StreamHandle, const detail::GemvMultiPlan&, const void*, XKind, uint32_t,
                       uint64_t);
    void (*deq)(rt::StreamHandle, const void*, void*, uint32_t, uint64_t);
    uint32_t block_vals;
    uint32_t block_bytes;
};

const GemvDispatch& dispatch(GgmlType t) {
    static const GemvDispatch table[] = {
#define ROW(TYPE)                                                                                 \
    {&detail::gemv_launch_type<GgmlType::TYPE>,                                                   \
     &detail::gemv_multi_launch_type<GgmlType::TYPE>,                                             \
     &detail::dequant_launch_type<GgmlType::TYPE>,                                                \
     embdev::QGeom<GgmlType::TYPE>::vals, embdev::QGeom<GgmlType::TYPE>::tbytes}
        ROW(F32), ROW(F16), ROW(BF16), ROW(Q8_0), ROW(IQ4_NL), ROW(NVFP4),
        ROW(Q4_K), ROW(Q5_K), ROW(Q6_K), ROW(IQ4_XS), ROW(F8_E4M3),
        ROW(Q2_0), ROW(IQ2_S), ROW(IQ3_XXS), ROW(IQ3_S),
        ROW(IQ2_XXS), ROW(IQ2_XS), ROW(IQ1_S), ROW(IQ1_M),
#undef ROW
    };
    switch (t) {
    case GgmlType::F32: return table[0];
    case GgmlType::F16: return table[1];
    case GgmlType::BF16: return table[2];
    case GgmlType::Q8_0: return table[3];
    case GgmlType::IQ4_NL: return table[4];
    case GgmlType::NVFP4: return table[5];
    case GgmlType::Q4_K: return table[6];
    case GgmlType::Q5_K: return table[7];
    case GgmlType::Q6_K: return table[8];
    case GgmlType::IQ4_XS: return table[9];
    case GgmlType::F8_E4M3: return table[10];
    case GgmlType::Q2_0: return table[11];
    case GgmlType::IQ2_S: return table[12];
    case GgmlType::IQ3_XXS: return table[13];
    case GgmlType::IQ3_S: return table[14];
    case GgmlType::IQ2_XXS: return table[15];
    case GgmlType::IQ2_XS: return table[16];
    case GgmlType::IQ1_S: return table[17];
    case GgmlType::IQ1_M: return table[18];
    default:
        throw std::runtime_error(std::string("gemv: quant type ") + ggml_type_name(t) +
                                 " is not in the Phase-1 kernel set");
    }
}

void validate_side_scale(const char* fn, GgmlType type, const SideScale& side, uint32_t K) {
    if (side.block_k != 0) {
        if (type != GgmlType::F8_E4M3 && type != GgmlType::F32 &&
            type != GgmlType::F16 && type != GgmlType::BF16) {
            throw std::runtime_error(std::string(fn) + ": 2-D block_k side scale not supported for " +
                                     ggml_type_name(type));
        }
        if (side.block_k % 32 != 0 || K % side.block_k != 0) {
            throw std::runtime_error(std::string(fn) + ": side block_k must be a multiple of 32 and divide K");
        }
        if (side.data == nullptr) {
            throw std::runtime_error(std::string(fn) + ": block_k side scale requires data");
        }
    }
}

} // namespace

bool gemv_supported(GgmlType t) {
    switch (t) {
    case GgmlType::F32:
    case GgmlType::F16:
    case GgmlType::BF16:
    case GgmlType::Q8_0:
    case GgmlType::IQ4_NL:
    case GgmlType::NVFP4:
    case GgmlType::Q4_K:
    case GgmlType::Q5_K:
    case GgmlType::Q6_K:
    case GgmlType::IQ4_XS:
    case GgmlType::F8_E4M3:
    case GgmlType::Q2_0:
    case GgmlType::IQ2_S:
    case GgmlType::IQ3_XXS:
    case GgmlType::IQ3_S:
    case GgmlType::IQ2_XXS:
    case GgmlType::IQ2_XS:
    case GgmlType::IQ1_S:
    case GgmlType::IQ1_M:
        return true;
    default:
        return false;
    }
}

void gemv(rt::Device&, rt::StreamHandle s, GgmlType type, const void* w, const SideScale& side,
          const void* x, XKind xk, void* y, uint32_t M, uint32_t N, uint32_t K) {
    if (!gemv_supported(type)) {
        throw std::runtime_error(std::string("gemv: quant type ") + ggml_type_name(type) +
                                 " is not in the Phase-1 kernel set");
    }
    if (w == nullptr || x == nullptr || y == nullptr) {
        throw std::runtime_error("gemv: null pointer argument");
    }
    if (M == 0 || N == 0 || K == 0) throw std::runtime_error("gemv: zero dimension");
    if (M > 64) throw std::runtime_error("gemv: M > 64 not supported (Phase-1 contract: 1..16, correct to 64)");
    const GemvDispatch& td = dispatch(type);
    if (K % td.block_vals != 0 || K % 32 != 0) {
        throw std::runtime_error("gemv: K must be a multiple of the type's block size and of 32 (K=" +
                                 std::to_string(K) + ", type " + ggml_type_name(type) + ")");
    }
    validate_side_scale("gemv", type, side, K);
    if (xk == XKind::BF16) {
        td.gemv(s, w, side, x, XKind::BF16, y, M, N, K);
    } else {
        td.gemv(s, w, side, x, XKind::F32, y, M, N, K);
    }
}

static detail::GemvMultiPlan build_multi_plan(const char* fn, GgmlType type,
                                              const GemvMultiTarget* targets, uint32_t n_targets,
                                              uint32_t K) {
    if (targets == nullptr) {
        throw std::runtime_error(std::string(fn) + ": null target array");
    }
    if (n_targets == 0 || n_targets > kMaxGemvMulti) {
        throw std::runtime_error(std::string(fn) + ": n_targets must be in 1.." +
                                 std::to_string(kMaxGemvMulti));
    }
    const GemvDispatch& td = dispatch(type);
    if (K % td.block_vals != 0 || K % 32 != 0) {
        throw std::runtime_error(
            std::string(fn) + ": K must be a multiple of the type's block size and of 32 (K=" +
            std::to_string(K) + ", type " + ggml_type_name(type) + ")");
    }
    detail::GemvMultiPlan plan{};
    plan.n_targets = n_targets;
    uint64_t running_N = 0;
    for (uint32_t t = 0; t < n_targets; ++t) {
        const GemvMultiTarget& tgt = targets[t];
        if (tgt.w == nullptr || tgt.y == nullptr) {
            throw std::runtime_error(std::string(fn) + ": null target pointer");
        }
        if (tgt.N == 0) {
            throw std::runtime_error(std::string(fn) + ": zero target N");
        }
        const uint32_t stride = (tgt.y_row_stride != 0u) ? tgt.y_row_stride : tgt.N;
        if (uint64_t(tgt.y_col_off) + uint64_t(tgt.N) > uint64_t(stride)) {
            throw std::runtime_error(std::string(fn) + ": y_col_off + N exceeds y_row_stride");
        }
        validate_side_scale(fn, type, tgt.side, K);
        running_N += tgt.N;
        if (running_N > std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error(std::string(fn) + ": total_N overflows uint32_t");
        }
        plan.w[t] = static_cast<const uint8_t*>(tgt.w);
        plan.side[t] = static_cast<const float*>(tgt.side.data);
        plan.y[t] = static_cast<float*>(tgt.y);
        plan.side_bn[t] = tgt.side.block_n ? tgt.side.block_n : 1u;
        plan.side_bk[t] = tgt.side.block_k;
        plan.n_end[t] = uint32_t(running_N);
        plan.y_stride[t] = stride;
        plan.y_col_off[t] = tgt.y_col_off;
    }
    plan.total_N = uint32_t(running_N);
    return plan;
}

void gemv_multi(rt::Device&, rt::StreamHandle s, GgmlType type, const GemvMultiTarget* targets,
                uint32_t n_targets, const void* x, XKind xk, uint32_t M, uint32_t K) {
    if (!gemv_supported(type)) {
        throw std::runtime_error(std::string("gemv_multi: quant type ") + ggml_type_name(type) +
                                 " is not in the Phase-1 kernel set");
    }
    if (targets == nullptr || x == nullptr) {
        throw std::runtime_error("gemv_multi: null pointer argument");
    }
    if (M == 0 || K == 0) throw std::runtime_error("gemv_multi: zero dimension");
    if (M > 64) {
        throw std::runtime_error("gemv_multi: M > 64 not supported (Phase-1 contract: 1..16, correct to 64)");
    }
    const GemvDispatch& td = dispatch(type);
    const detail::GemvMultiPlan plan = build_multi_plan("gemv_multi", type, targets, n_targets, K);

    const XKind xk_norm = (xk == XKind::BF16) ? XKind::BF16 : XKind::F32;
    if (n_targets == 1u && targets[0].y_col_off == 0u &&
        (targets[0].y_row_stride == 0u || targets[0].y_row_stride == targets[0].N)) {
        td.gemv(s, targets[0].w, targets[0].side, x, xk_norm, targets[0].y, M, targets[0].N, K);
        return;
    }
    td.gemv_multi(s, plan, x, xk_norm, M, K);
}

void gemv_multi_dual(rt::Device& d, rt::StreamHandle s, GgmlType type_a,
                     const GemvMultiTarget* targets_a, uint32_t n_a, GgmlType type_b,
                     const GemvMultiTarget* targets_b, uint32_t n_b, const void* x, XKind xk,
                     uint32_t M, uint32_t K) {
    if (n_a == 0u && n_b == 0u) {
        throw std::runtime_error("gemv_multi_dual: both target groups are empty");
    }
    if (n_a == 0u) {
        gemv_multi(d, s, type_b, targets_b, n_b, x, xk, M, K);
        return;
    }
    if (n_b == 0u) {
        gemv_multi(d, s, type_a, targets_a, n_a, x, xk, M, K);
        return;
    }
    if (x == nullptr) throw std::runtime_error("gemv_multi_dual: null x pointer");
    if (M == 0 || K == 0) throw std::runtime_error("gemv_multi_dual: zero dimension");
    if (M > 64) {
        throw std::runtime_error(
            "gemv_multi_dual: M > 64 not supported (Phase-1 contract: 1..16, correct to 64)");
    }
    if (!gemv_supported(type_a) || !gemv_supported(type_b)) {
        throw std::runtime_error("gemv_multi_dual: quant type not in the Phase-1 kernel set");
    }
    if (type_a == type_b) {
        if (n_a + n_b <= kMaxGemvMulti) {
            GemvMultiTarget merged[kMaxGemvMulti];
            for (uint32_t i = 0; i < n_a; ++i) merged[i] = targets_a[i];
            for (uint32_t i = 0; i < n_b; ++i) merged[n_a + i] = targets_b[i];
            gemv_multi(d, s, type_a, merged, n_a + n_b, x, xk, M, K);
        } else {
            gemv_multi(d, s, type_a, targets_a, n_a, x, xk, M, K);
            gemv_multi(d, s, type_b, targets_b, n_b, x, xk, M, K);
        }
        return;
    }

    auto is_q8_family = [](GgmlType t) {
        return t == GgmlType::Q8_0 || t == GgmlType::NVFP4;
    };
    const bool a_q8_b_bf16 = is_q8_family(type_a) && type_b == GgmlType::BF16;
    const bool b_q8_a_bf16 = is_q8_family(type_b) && type_a == GgmlType::BF16;
    if (a_q8_b_bf16 || b_q8_a_bf16) {
        const GgmlType qtype = a_q8_b_bf16 ? type_a : type_b;
        const detail::GemvMultiPlan plan_q = build_multi_plan(
            "gemv_multi_dual", qtype, a_q8_b_bf16 ? targets_a : targets_b,
            a_q8_b_bf16 ? n_a : n_b, K);
        const detail::GemvMultiPlan plan_bf16 = build_multi_plan(
            "gemv_multi_dual", GgmlType::BF16, a_q8_b_bf16 ? targets_b : targets_a,
            a_q8_b_bf16 ? n_b : n_a, K);
        const XKind xk_norm = (xk == XKind::BF16) ? XKind::BF16 : XKind::F32;
        if (qtype == GgmlType::Q8_0) {
            detail::gemv_multi_dual_launch_type<GgmlType::Q8_0>(s, plan_q, plan_bf16, x, xk_norm, M,
                                                                K);
        } else {
            detail::gemv_multi_dual_launch_type<GgmlType::NVFP4>(s, plan_q, plan_bf16, x, xk_norm, M,
                                                                 K);
        }
        return;
    }

    gemv_multi(d, s, type_a, targets_a, n_a, x, xk, M, K);
    gemv_multi(d, s, type_b, targets_b, n_b, x, xk, M, K);
}

void dequant_rows(rt::Device&, rt::StreamHandle s, GgmlType type, const void* w, void* y,
                  uint32_t N, uint32_t K) {
    if (!gemv_supported(type)) {
        throw std::runtime_error(std::string("dequant_rows: type ") + ggml_type_name(type) +
                                 " not supported");
    }
    if (w == nullptr || y == nullptr) throw std::runtime_error("dequant_rows: null pointer");
    if (N == 0 || K == 0) throw std::runtime_error("dequant_rows: zero dimension");
    const GemvDispatch& td = dispatch(type);
    if (K % td.block_vals != 0 || K % 32 != 0) {
        throw std::runtime_error("dequant_rows: K must be a multiple of the block size and of 32");
    }
    td.deq(s, w, y, N, K);
}

} // namespace ember::kern
