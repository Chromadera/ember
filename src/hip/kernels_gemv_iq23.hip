// ember — decode GEMV instantiations: Q2_0, IQ2_S, IQ3_XXS, IQ3_S.
#include "gemv_core.h"

namespace ember::kern::detail {
EMBER_DEFINE_GEMV_TYPE(Q2_0)
EMBER_DEFINE_GEMV_TYPE(IQ2_S)
EMBER_DEFINE_GEMV_TYPE(IQ3_XXS)
EMBER_DEFINE_GEMV_TYPE(IQ3_S)
} // namespace ember::kern::detail
