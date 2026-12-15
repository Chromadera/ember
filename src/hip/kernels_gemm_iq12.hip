// ember — prefill WMMA GEMM + MoE prefill instantiations: IQ2_XXS, IQ2_XS, IQ1_S, IQ1_M.
#include "gemm_core.h"

namespace ember::kern::detail {
EMBER_DEFINE_GEMM_TYPE(IQ2_XXS)
EMBER_DEFINE_GEMM_TYPE(IQ2_XS)
EMBER_DEFINE_GEMM_TYPE(IQ1_S)
EMBER_DEFINE_GEMM_TYPE(IQ1_M)
} // namespace ember::kern::detail
