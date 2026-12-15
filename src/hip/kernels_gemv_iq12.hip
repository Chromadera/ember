// ember — decode GEMV instantiations: IQ2_XXS, IQ2_XS, IQ1_S, IQ1_M.
#include "gemv_core.h"

namespace ember::kern::detail {
EMBER_DEFINE_GEMV_TYPE(IQ2_XXS)
EMBER_DEFINE_GEMV_TYPE(IQ2_XS)
EMBER_DEFINE_GEMV_TYPE(IQ1_S)
EMBER_DEFINE_GEMV_TYPE(IQ1_M)
} // namespace ember::kern::detail
