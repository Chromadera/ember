// ember — prefill GEMM instantiations: Q4_K, Q5_K, Q6_K (P2a-1).
#include "gemm_core.h"

namespace ember::kern::detail {

EMBER_DEFINE_GEMM_TYPE(Q4_K)
EMBER_DEFINE_GEMM_TYPE(Q5_K)
EMBER_DEFINE_GEMM_TYPE(Q6_K)

} // namespace ember::kern::detail
