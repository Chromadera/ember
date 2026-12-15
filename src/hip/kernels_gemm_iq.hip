// ember — prefill GEMM instantiations: IQ4_NL, IQ4_XS (P2a-1).
#include "gemm_core.h"

namespace ember::kern::detail {

EMBER_DEFINE_GEMM_TYPE(IQ4_NL)
EMBER_DEFINE_GEMM_TYPE(IQ4_XS)

} // namespace ember::kern::detail
