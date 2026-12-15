#include "gemv_core.h"

namespace ember::kern::detail {
EMBER_DEFINE_GEMV_TYPE(F32)
EMBER_DEFINE_GEMV_TYPE(F16)
EMBER_DEFINE_GEMV_TYPE(BF16)
EMBER_DEFINE_GEMV_TYPE(F8_E4M3)
} // namespace ember::kern::detail
