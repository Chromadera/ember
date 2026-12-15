"""Ember reference implementation of the Qwen4-Exp hybrid architecture.

Pure PyTorch, CPU, fp32.  Validated against transformers' ``qwen4_exp`` on
tiny random configurations; used as the oracle for every engine kernel.
"""

from .config import RefConfig
from .model import ModelState, RefModel, VerifyResult
from .mtp import MtpState, RefMtp
from .spec import (
    SpecStats,
    greedy_generate,
    greedy_spec_generate,
    rejection_step,
    sample_from_probs,
    speculative_sample_round,
)
from .weights import (
    EagerWeights,
    GgufWeights,
    SafetensorsWeights,
    UnsupportedQuantError,
    WeightSource,
    load_state_dict_weights,
    open_weights,
)

__all__ = [
    "RefConfig",
    "RefModel",
    "ModelState",
    "VerifyResult",
    "RefMtp",
    "MtpState",
    "SpecStats",
    "greedy_generate",
    "greedy_spec_generate",
    "rejection_step",
    "sample_from_probs",
    "speculative_sample_round",
    "WeightSource",
    "EagerWeights",
    "GgufWeights",
    "SafetensorsWeights",
    "UnsupportedQuantError",
    "load_state_dict_weights",
    "open_weights",
]
