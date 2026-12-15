#include "gemv_core.h"

namespace ember::kern::detail {
EMBER_DEFINE_MOE_FUSED_PAIR(NVFP4, Q8_0)
EMBER_DEFINE_MOE_FUSED_PAIR(Q8_0, Q8_0)
EMBER_DEFINE_MOE_FUSED_PAIR(NVFP4, NVFP4)
EMBER_DEFINE_MOE_FUSED_PAIR(Q8_0, NVFP4)
} // namespace ember::kern::detail
