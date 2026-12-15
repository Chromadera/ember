// ember — prefill WMMA GEMM + MoE prefill instantiations: Q2_0, IQ2_S, IQ3_XXS, IQ3_S.
#include "gemm_core.h"

namespace ember::kern::detail {
EMBER_DEFINE_GEMM_TYPE(Q2_0)
EMBER_DEFINE_GEMM_TYPE(IQ2_S)
EMBER_DEFINE_GEMM_TYPE(IQ3_XXS)
EMBER_DEFINE_GEMM_TYPE(IQ3_S)
} // namespace ember::kern::detail
