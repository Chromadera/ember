// ember — prefill GEMM instantiations: F32, F16, BF16 (P2a-1).
#include "gemm_core.h"

namespace ember::kern::detail {

EMBER_DEFINE_GEMM_TYPE(F32)
EMBER_DEFINE_GEMM_TYPE(F16)
EMBER_DEFINE_GEMM_TYPE(BF16)

} // namespace ember::kern::detail
