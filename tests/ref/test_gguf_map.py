"""The GGUF and safetensors name mappings must describe the same model."""

from __future__ import annotations

import json

import pytest
import torch

from tiny_models import (
    make_hf_model,
    ref_config,
    write_synthetic_gguf,
    write_synthetic_safetensors,
)

from ember_ref import EagerWeights, GgufWeights, RefConfig, RefModel, SafetensorsWeights


@pytest.fixture(scope="module", params=[3, 2], ids=["r3", "r2"])
def sources(request, tmp_path_factory):
    root = tmp_path_factory.mktemp(f"maps_r{request.param}")
    hf_cfg, hf = make_hf_model(request.param, seed=99)
    state = {k: v.detach() for k, v in hf.state_dict().items()}
    gguf_path = root / "tiny.gguf"
    write_synthetic_gguf(hf_cfg, state, gguf_path)
    st_dir = root / "st"
    write_synthetic_safetensors(hf_cfg, state, st_dir)

    cfg_hf = ref_config(hf_cfg)
    gguf_reader = __import__("gguf").GGUFReader(str(gguf_path))
    cfg_gguf = RefConfig.from_gguf(gguf_reader)
    cfg_st = RefConfig.from_hf(st_dir / "config.json")
    return {
        "hf_cfg": hf_cfg,
        "state": state,
        "gguf_path": gguf_path,
        "st_dir": st_dir,
        "cfg_hf": cfg_hf,
        "cfg_gguf": cfg_gguf,
        "cfg_st": cfg_st,
    }


def test_config_from_gguf_matches_hf(sources):
    a, b, c = sources["cfg_hf"], sources["cfg_gguf"], sources["cfg_st"]
    for field in (
        "vocab_size",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "moe_intermediate_size",
        "shared_expert_intermediate_size",
        "num_experts",
        "num_experts_per_tok",
        "hc_count",
        "hc_lowrank",
        "indexer_n_heads",
        "indexer_budget",
        "indexer_compress_ratio",
        "indexer_head_dim",
        "ple_layer_ids",
        "ple_embed_dim",
        "ngram_size",
        "heads_per_ngram",
        "rotary_dim",
        "mrope_section",
        "layer_types",
        "eos_token_id",
    ):
        assert getattr(a, field) == getattr(b, field), field
        assert getattr(a, field) == getattr(c, field), field
    assert a.ngram_head_vocab_sizes == b.ngram_head_vocab_sizes == c.ngram_head_vocab_sizes
    assert a.ngram_head_offsets == b.ngram_head_offsets == c.ngram_head_offsets
    assert a.ngram_layer_multipliers == b.ngram_layer_multipliers == c.ngram_layer_multipliers
    assert a.ngram_layer_multipliers == c.ngram_layer_multipliers


def test_weights_agree(sources):
    state = sources["state"]
    g = GgufWeights(sources["gguf_path"], sources["cfg_gguf"])
    s = SafetensorsWeights(sources["st_dir"], sources["cfg_st"])
    e = EagerWeights(state)

    # Norm gammas: HF stores w, both loaders expose the effective (1 + w).
    norm_suffixes = (
        "hc_norm.weight",
        "q_norm.weight",
        "k_norm.weight",
        "indexer.q_layernorm.weight",
        "indexer.k_layernorm.weight",
        "norm_key.weight",
        "norm_query.weight",
        "norm_conv.weight",
    )
    for name, tensor in state.items():
        if name.endswith("layer_multipliers") or name.endswith("vocab_sizes"):
            continue
        if name.endswith("ngram_heads_offsets") or "ngram_embedding" in name:
            continue
        if name.endswith(("experts.gate_up_proj", "experts.down_proj", "embed_tokens.weight")):
            continue
        if name == "lm_head.weight":
            continue
        if name.endswith(norm_suffixes):
            expected = 1.0 + tensor.float()
            assert torch.equal(g.gamma(name), expected), name
            assert torch.equal(s.gamma(name), expected), name
        elif name.endswith("A_log"):
            expected = -torch.exp(tensor.float())
            assert torch.equal(g.a_coeff(int(name.split(".")[2])), expected), name
            assert torch.equal(s.a_coeff(int(name.split(".")[2])), expected), name
        else:
            a = e.get(name)
            b = g.get(name)
            c = s.get(name)
            assert a.shape == b.shape == c.shape, name
            assert torch.allclose(a, b, atol=0, rtol=0), name
            assert torch.allclose(a, c, atol=0, rtol=0), name


def test_expert_embeddings_and_head_agree(sources):
    state = sources["state"]
    g = GgufWeights(sources["gguf_path"], sources["cfg_gguf"])
    e = EagerWeights(state)
    cfg = sources["cfg_hf"]

    for layer in (0, 1):
        for expert in (0, 3, cfg.num_experts - 1):
            a = e.expert(layer, expert)
            b = g.expert(layer, expert)
            assert torch.equal(a[0], b[0])
            assert torch.equal(a[1], b[1])

    ids = torch.tensor([[1, 5, 400, 2]])
    for name in ("model.embed_tokens.weight", f"model.layers.{cfg.ple_layer_indices[0]}.ple.ple_embedding.ngram_embedding.weight"):
        assert torch.equal(e.embed_rows(name, ids), g.embed_rows(name, ids)), name

    hidden = torch.randn(2, 3, cfg.hidden_size)
    assert torch.equal(
        e.lm_head_logits("lm_head.weight", hidden),
        g.lm_head_logits("lm_head.weight", hidden),
    )


def test_full_forward_matches(sources):
    ids = torch.tensor([[1, 7, 42, 300, 2, 9, 10, 11]])
    cfg = sources["cfg_hf"]
    e = EagerWeights(sources["state"])
    g = GgufWeights(sources["gguf_path"], sources["cfg_gguf"])
    s = SafetensorsWeights(sources["st_dir"], sources["cfg_st"])

    with torch.no_grad():
        le, _ = RefModel(cfg, e).forward_prefill(ids)
        lg, _ = RefModel(cfg, g).forward_prefill(ids)
        ls, _ = RefModel(cfg, s).forward_prefill(ids)
    # Tiny last-bit differences are possible when the BLAS kernel picks a
    # different path for a differently-aligned buffer; the mapping itself is
    # checked tensor-for-tensor above.
    assert (le - lg).abs().max().item() <= 1e-5
    assert (le - ls).abs().max().item() <= 1e-5


def test_dump_manifest_roundtrip(sources, tmp_path):
    """golden.py's safetensors output must be loadable and self-consistent."""
    import subprocess
    import sys

    from safetensors.torch import load_file

    tokens = tmp_path / "tokens.json"
    tokens.write_text(json.dumps([1, 5, 7, 11, 42]))
    out = tmp_path / "golden.safetensors"
    manifest = tmp_path / "golden.json"
    cmd = [
        sys.executable,
        str(__import__("pathlib").Path(__file__).resolve().parents[2] / "ref" / "tools" / "golden.py"),
        "--source",
        str(sources["gguf_path"]),
        "--tokens",
        str(tokens),
        "--layers",
        "0:2",
        "--out",
        str(out),
        "--manifest",
        str(manifest),
        "--threads",
        "2",
    ]
    subprocess.run(cmd, check=True, cwd=str(__import__("pathlib").Path(__file__).resolve().parents[2]))
    tensors = load_file(str(out))
    man = json.loads(manifest.read_text())
    assert set(tensors) == set(man["tensors"])
    assert "model.layers.0.linear_attn.out" in tensors
    assert "model.layers.0.mlp.router_logits" in tensors
    assert man["truncated"] is True


def test_dump_from_safetensors(sources, tmp_path):
    """golden.py must also run from a safetensors directory + config.json."""
    import subprocess
    import sys

    from safetensors.torch import load_file

    tokens = tmp_path / "tokens.json"
    tokens.write_text("[1, 5, 7, 11, 42]")
    out = tmp_path / "golden.safetensors"
    cmd = [
        sys.executable,
        str(__import__("pathlib").Path(__file__).resolve().parents[2] / "ref" / "tools" / "golden.py"),
        "--source",
        str(sources["st_dir"]),
        "--tokens",
        str(tokens),
        "--layers",
        "0:3",
        "--out",
        str(out),
        "--threads",
        "2",
    ]
    subprocess.run(cmd, check=True, cwd=str(__import__("pathlib").Path(__file__).resolve().parents[2]))
    tensors = load_file(str(out))
    assert "model.layers.1.ple.out" in tensors
    assert "model.layers.2.mlp.router_logits" in tensors
