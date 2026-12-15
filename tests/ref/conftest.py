import os
import sys
from pathlib import Path

import pytest
import torch

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "ref") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "ref"))
if str(REPO_ROOT / "tests" / "ref") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tests" / "ref"))

torch.set_num_threads(8)


@pytest.fixture(scope="session", params=[3, 2], ids=["flash-like-r3", "35b-like-r2"])
def pair(request):
    """(hf_config, hf_model, ref_config, ref_model, eager_weights)."""
    from tiny_models import make_hf_model, ref_config

    from ember_ref import EagerWeights, RefModel

    hf_cfg, hf = make_hf_model(request.param, seed=1234)
    cfg = ref_config(hf_cfg)
    weights = EagerWeights(hf.state_dict())
    ref = RefModel(cfg, weights)
    return hf_cfg, hf, cfg, ref, weights
