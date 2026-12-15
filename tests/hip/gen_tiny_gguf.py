#!/usr/bin/env python3
"""Generate tiny synthetic qwen4exp GGUFs (real per-head dims) + RefModel goldens."""

from __future__ import annotations

import argparse
import math
import struct
import sys
from pathlib import Path

import gguf
from gguf import quants
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "ref"))

from ember_ref import RefConfig, RefModel  # noqa: E402
from ember_ref.weights import WeightSource, gguf_dequantize  # noqa: E402
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig  # noqa: E402
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM  # noqa: E402


def bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def make_tiny_hf_config() -> Qwen4ExpTextConfig:
    return Qwen4ExpTextConfig(
        vocab_size=512,
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=256,
        rms_norm_eps=1e-6,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        moe_intermediate_size=256,
        shared_expert_intermediate_size=256,
        num_experts=8,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        hc_count=4,
        hc_lowrank=16,
        ple_layer_ids=[2],  # 1-based -> layer 1 (GDN)
        ple_embed_dim=256,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=1000,
        make_ngram_vocab_size_divisible_by=128,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=16,
        indexer_compress_ratio=4,
        output_gate_type="sigmoid",
        full_attention_interval=4,
        eos_token_id=2,
        bos_token_id=1,
        pad_token_id=0,
        tie_word_embeddings=False,
        max_position_embeddings=4096,
        attention_bias=False,
        attention_dropout=0.0,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10_000_000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
    )


def _reorder_v_heads(t: torch.Tensor, dim: int, n_k: int, r: int, hd: int) -> torch.Tensor:
    shape = list(t.shape)
    if dim < 0:
        dim += len(shape)
    new_shape = shape[:dim] + [n_k, r, hd] + shape[dim + 1 :]
    t = t.reshape(*new_shape)
    perm = list(range(len(new_shape)))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return t.permute(*perm).contiguous().reshape(*shape)


def pack_random_quant(rng: np.random.Generator, shape: tuple[int, ...], qtype: gguf.GGMLQuantizationType) -> np.ndarray:
    """Pack deterministic valid ggml blocks with bounded small scales."""
    k = shape[-1]
    rows = int(np.prod(shape[:-1])) if len(shape) > 1 else 1
    if qtype == gguf.GGMLQuantizationType.Q8_0:
        assert k % 32 == 0
        arr = rng.normal(0.0, 0.04, size=shape).astype(np.float32)
        return quants.quantize(arr, qtype)
    if qtype == gguf.GGMLQuantizationType.BF16:
        arr = rng.normal(0.0, 0.04, size=shape).astype(np.float32)
        return quants.quantize(arr, qtype)
    if qtype == gguf.GGMLQuantizationType.Q4_K:
        assert k % 256 == 0
        nb = k // 256
        out = np.zeros((rows, nb, 144), dtype=np.uint8)
        d = np.full((rows, nb), 0.008, dtype=np.float16).view(np.uint8).reshape(rows, nb, 2)
        dmin = np.full((rows, nb), 0.003, dtype=np.float16).view(np.uint8).reshape(rows, nb, 2)
        out[..., 0:2] = d
        out[..., 2:4] = dmin
        out[..., 4:16] = rng.integers(0, 16, size=(rows, nb, 12), dtype=np.uint8)
        out[..., 16:144] = rng.integers(0, 256, size=(rows, nb, 128), dtype=np.uint8)
        return out.reshape(*shape[:-1], nb * 144)
    if qtype == gguf.GGMLQuantizationType.IQ4_NL:
        assert k % 32 == 0
        nb = k // 32
        out = np.zeros((rows, nb, 18), dtype=np.uint8)
        d = np.full((rows, nb), 0.015, dtype=np.float16).view(np.uint8).reshape(rows, nb, 2)
        out[..., 0:2] = d
        out[..., 2:18] = rng.integers(0, 256, size=(rows, nb, 16), dtype=np.uint8)
        return out.reshape(*shape[:-1], nb * 18)
    if qtype == gguf.GGMLQuantizationType.NVFP4:
        assert k % 64 == 0
        nb = k // 64
        out = np.zeros((rows, nb, 36), dtype=np.uint8)
        # UE4M3 scales in 0x20..0x38 (~0.125 .. 1.0)
        out[..., 0:4] = rng.integers(0x20, 0x38, size=(rows, nb, 4), dtype=np.uint8)
        out[..., 4:36] = rng.integers(0, 256, size=(rows, nb, 32), dtype=np.uint8)
        return out.reshape(*shape[:-1], nb * 36)
    raise ValueError(f"Unsupported pack_random_quant type: {qtype}")


class ScaledGgufWeights(WeightSource):
    """Ref WeightSource backed by a GGUF file that ALSO applies `.scale` side tensors."""

    def __init__(self, path: Path, cfg: RefConfig):
        from ember_ref.weights import GgufWeights

        self.inner = GgufWeights(path, cfg)
        self.cfg = cfg

    def _scale_for(self, gguf_name: str, expert_idx: int | None = None) -> float:
        stem = gguf_name[:-7] if gguf_name.endswith(".weight") else gguf_name
        sname = stem + ".scale"
        if not self.inner.has(sname):
            return 1.0
        arr = np.asarray(self.inner._raw(sname), dtype=np.float32)
        if expert_idx is not None and arr.size > 1:
            return float(arr.reshape(-1)[expert_idx])
        return float(arr.reshape(-1)[0])

    def _get_gguf_scaled(self, gguf_name: str) -> torch.Tensor:
        t = self.inner._dequant(gguf_name)
        s = self._scale_for(gguf_name)
        return t * s if s != 1.0 else t

    def get(self, name: str) -> torch.Tensor:
        # Handle composite / transformed tensors so `.scale` propagates cleanly
        if name.endswith("linear_attn.in_proj_qkv.weight"):
            m = int(name.split(".")[2])
            return self.inner._reorder_qkv_rows(self._get_gguf_scaled(f"blk.{m}.attn_qkv.weight"))
        if name.endswith("linear_attn.in_proj_z.weight"):
            m = int(name.split(".")[2])
            return self.inner._v_inverse(
                self._get_gguf_scaled(f"blk.{m}.attn_gate.weight"),
                self.cfg.linear_value_head_dim,
            ).reshape(-1, self.cfg.hidden_size)
        if name.endswith("linear_attn.out_proj.weight"):
            m = int(name.split(".")[2])
            return self.inner._reorder_columns(self._get_gguf_scaled(f"blk.{m}.ssm_out.weight"))
        if name.endswith("self_attn.indexer.index_qk_proj.weight"):
            m = int(name.split(".")[2])
            q = self._get_gguf_scaled(f"blk.{m}.indexer.q_proj.weight")
            k = self._get_gguf_scaled(f"blk.{m}.indexer.k_proj.weight")
            return torch.cat([q, k], dim=0)
        try:
            gguf_name = self.inner._resolve(name)
            s = self._scale_for(gguf_name)
            t = self.inner.get(name)
            return t * s if s != 1.0 else t
        except KeyError:
            return self.inner.get(name)

    def gamma(self, name: str) -> torch.Tensor:
        return self.inner.gamma(name)

    def a_coeff(self, layer_idx: int) -> torch.Tensor:
        return self.inner.a_coeff(layer_idx)

    def embed_rows(self, canonical: str, ids: torch.Tensor) -> torch.Tensor:
        t = self.inner.embed_rows(canonical, ids)
        if canonical.endswith("ple.ple_embedding.ngram_embedding.weight"):
            s = self._scale_for("per_layer_token_embd.weight")
        else:
            s = self._scale_for("token_embd.weight")
        return t * s if s != 1.0 else t

    def lm_head_logits(self, canonical: str, hidden: torch.Tensor) -> torch.Tensor:
        gname = "output.weight" if self.inner.has("output.weight") else "token_embd.weight"
        s = self._scale_for(gname)
        out = self.inner.lm_head_logits(canonical, hidden)
        return out * s if s != 1.0 else out

    def expert(self, layer_idx: int, expert_idx: int, *, name_prefix: str | None = None):
        gu, d = self.inner.expert(layer_idx, expert_idx, name_prefix=name_prefix)
        f = self.cfg.moe_intermediate_size
        base = f"blk.{layer_idx}"
        sg = self._scale_for(f"{base}.ffn_gate_exps.weight", expert_idx)
        su = self._scale_for(f"{base}.ffn_up_exps.weight", expert_idx)
        sd = self._scale_for(f"{base}.ffn_down_exps.weight", expert_idx)
        g, u = gu[:f] * sg, gu[f:] * su
        return torch.cat([g, u], dim=0), d * sd


def add_tokenizer_metadata(w: gguf.GGUFWriter, vocab_size: int) -> None:
    b2u = bytes_to_unicode()
    tokens = ["<pad>", "<bos>", "<eos>"]
    ttypes = [3, 3, 3]
    for b in range(256):
        tokens.append(b2u[b])
        ttypes.append(1)
    while len(tokens) < vocab_size:
        tokens.append(f"<extra_{len(tokens)}>")
        ttypes.append(1)
    w.add_name("Qwen4-tiny-synthetic")
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen35")
    w.add_token_list(tokens)
    w.add_token_types(ttypes)
    w.add_token_merges([])
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_pad_token_id(0)
    w.add_add_bos_token(False)


def build_tiny_gguf(out_dir: Path, mode: str, seed: int) -> tuple[RefConfig, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_cfg = make_tiny_hf_config()
    cfg = RefConfig.from_hf(hf_cfg)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1000)

    model = Qwen4ExpForCausalLM(hf_cfg).eval()
    state = {k: v.detach().to(torch.float32) for k, v in model.state_dict().items()}

    # Give non-zero random norms/gates/biases so every path is exercised cleanly
    with torch.no_grad():
        for k, v in list(state.items()):
            if "hc_norm" in k or "norm" in k or "layernorm" in k:
                state[k] = torch.randn_like(v) * 0.05
            elif k.endswith("A_log"):
                state[k] = torch.randn_like(v) * 0.5 - 2.0
            elif k.endswith("dt_bias"):
                state[k] = torch.randn_like(v) * 0.2
            elif k.endswith("shared_expert_gate.weight"):
                state[k] = torch.randn_like(v) * 0.2

    gguf_path = out_dir / "model.gguf"
    w = gguf.GGUFWriter(str(gguf_path), "qwen4exp")
    add_tokenizer_metadata(w, cfg.vocab_size)

    w.add_block_count(cfg.num_hidden_layers)
    w.add_context_length(cfg.max_position_embeddings)
    w.add_embedding_length(cfg.hidden_size)
    w.add_head_count(cfg.num_attention_heads)
    w.add_head_count_kv(cfg.num_key_value_heads)
    w.add_key_length(cfg.head_dim)
    w.add_value_length(cfg.head_dim)
    w.add_rope_dimension_count(cfg.rotary_dim)
    w.add_rope_dimension_sections([*cfg.mrope_section, 0])
    w.add_rope_freq_base(cfg.rope_theta)
    w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    w.add_expert_count(cfg.num_experts)
    w.add_expert_used_count(cfg.num_experts_per_tok)
    w.add_expert_feed_forward_length(cfg.moe_intermediate_size)
    w.add_expert_shared_feed_forward_length(cfg.shared_expert_intermediate_size)
    w.add_ssm_conv_kernel(cfg.linear_conv_kernel_dim)
    w.add_ssm_state_size(cfg.linear_key_head_dim)
    w.add_ssm_group_count(cfg.linear_num_key_heads)
    w.add_ssm_time_step_rank(cfg.linear_num_value_heads)
    w.add_ssm_inner_size(cfg.value_dim)
    w.add_full_attention_interval(cfg.full_attention_interval)
    compress = [
        cfg.indexer_compress_ratio if t == "indexed_attention" else 0
        for t in cfg.layer_types
    ]
    w.add_attention_compress_ratios(compress)
    w.add_hyper_connection_count(cfg.hc_count)
    w.add_hyper_connection_low_rank(cfg.hc_lowrank)
    w.add_indexer_head_count(cfg.indexer_n_heads)
    w.add_indexer_key_length(cfg.indexer_head_dim)
    w.add_indexer_top_k(cfg.indexer_budget)
    w.add_ple_layers(cfg.ple_layer_indices)
    w.add_ple_ngram_size(cfg.ngram_size)
    w.add_ple_heads_per_ngram(cfg.heads_per_ngram)
    w.add_ple_conv_kernel(cfg.ple_conv_kernel_size)
    w.add_ple_eos_token_id(cfg.eos_token)
    w.add_embedding_length_per_layer_input(cfg.ple_embed_dim // cfg.ngram_heads)
    w.add_ple_layer_multipliers(cfg.ngram_layer_multipliers)
    w.add_ple_head_offsets(cfg.ngram_head_offsets)
    w.add_ple_head_vocab_sizes(cfg.ngram_head_vocab_sizes)

    def add_f32(name: str, t: torch.Tensor) -> None:
        arr = t.detach().to(torch.float32).contiguous().numpy()
        w.add_tensor(name, arr, raw_dtype=gguf.GGMLQuantizationType.F32)

    def add_q(name: str, t: torch.Tensor, qtype: gguf.GGMLQuantizationType, scale_val: float | np.ndarray | None = None) -> None:
        if qtype == gguf.GGMLQuantizationType.F32:
            add_f32(name, t)
            return
        if qtype in (gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.BF16):
            arr = t.detach().to(torch.float32).contiguous().numpy()
            q = quants.quantize(arr, qtype)
            w.add_tensor(name, q, raw_dtype=qtype)
            return
        q = pack_random_quant(rng, tuple(t.shape), qtype)
        w.add_tensor(name, q, raw_dtype=qtype)
        if qtype == gguf.GGMLQuantizationType.NVFP4 and scale_val is not None:
            stem = name[:-7] if name.endswith(".weight") else name
            s_arr = np.asarray(scale_val, dtype=np.float32)
            w.add_tensor(stem + ".scale", s_arr, raw_dtype=gguf.GGMLQuantizationType.F32)

    if mode == "fp32":
        q_dense_a = q_dense_b = q_idx = q_head = q_exp = q_sh = gguf.GGMLQuantizationType.F32
    elif mode == "mixed":
        q_dense_a = gguf.GGMLQuantizationType.Q4_K
        q_dense_b = gguf.GGMLQuantizationType.Q8_0
        q_idx = gguf.GGMLQuantizationType.IQ4_NL
        q_head = gguf.GGMLQuantizationType.Q8_0
        q_exp = gguf.GGMLQuantizationType.NVFP4
        q_sh = gguf.GGMLQuantizationType.Q4_K
    else:
        raise ValueError(f"unknown mode {mode}")

    nk, nv, r = cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.num_v_per_k
    hk, hv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
    qk = hk * nk

    for layer_idx in range(cfg.num_hidden_layers):
        p = f"model.layers.{layer_idx}"
        gp = f"blk.{layer_idx}"
        if cfg.layer_types[layer_idx] == "linear_attention":
            la = f"{p}.linear_attn"
            qkv = state[f"{la}.in_proj_qkv.weight"]
            q, k, v = qkv[:qk], qkv[qk : 2 * qk], qkv[2 * qk :]
            v = _reorder_v_heads(v, 0, nk, r, hv)
            add_q(f"{gp}.attn_qkv.weight", torch.cat([q, k, v], 0), q_dense_a)
            add_q(
                f"{gp}.attn_gate.weight",
                _reorder_v_heads(state[f"{la}.in_proj_z.weight"], 0, nk, r, hv),
                q_dense_b,
            )
            add_q(
                f"{gp}.ssm_alpha.weight",
                _reorder_v_heads(state[f"{la}.in_proj_a.weight"], 0, nk, r, 1),
                q_dense_b,
            )
            add_q(
                f"{gp}.ssm_beta.weight",
                _reorder_v_heads(state[f"{la}.in_proj_b.weight"], 0, nk, r, 1),
                q_dense_b,
            )
            add_f32(
                f"{gp}.ssm_a",
                _reorder_v_heads(-torch.exp(state[f"{la}.A_log"]).unsqueeze(-1), 0, nk, r, 1).squeeze(-1),
            )
            add_f32(
                f"{gp}.ssm_dt.bias",
                _reorder_v_heads(state[f"{la}.dt_bias"].unsqueeze(-1), 0, nk, r, 1).squeeze(-1),
            )
            conv = state[f"{la}.conv1d.weight"].squeeze(1)
            conv = torch.cat([conv[: 2 * qk], _reorder_v_heads(conv[2 * qk :], 0, nk, r, hv)], 0)
            add_f32(f"{gp}.ssm_conv1d.weight", conv)
            add_f32(f"{gp}.ssm_norm.weight", state[f"{la}.norm.weight"])
            add_q(
                f"{gp}.ssm_out.weight",
                _reorder_v_heads(state[f"{la}.out_proj.weight"], 1, nk, r, hv),
                q_dense_a,
            )
        else:
            sa = f"{p}.self_attn"
            add_q(
                f"{gp}.attn_q.weight",
                state[f"{sa}.q_proj.weight"],
                gguf.GGMLQuantizationType.NVFP4 if mode == "mixed" else q_dense_a,
                scale_val=np.array([0.35], dtype=np.float32) if mode == "mixed" else None,
            )
            add_q(f"{gp}.attn_k.weight", state[f"{sa}.k_proj.weight"], q_dense_b)
            add_q(f"{gp}.attn_v.weight", state[f"{sa}.v_proj.weight"], q_dense_b)
            add_q(f"{gp}.attn_output.weight", state[f"{sa}.o_proj.weight"], q_dense_a)
            add_f32(f"{gp}.attn_q_norm.weight", state[f"{sa}.q_norm.weight"] + 1)
            add_f32(f"{gp}.attn_k_norm.weight", state[f"{sa}.k_norm.weight"] + 1)
            qk_proj = state[f"{sa}.indexer.index_qk_proj.weight"]
            n_q = cfg.indexer_n_heads * cfg.indexer_head_dim
            add_q(f"{gp}.indexer.q_proj.weight", qk_proj[:n_q], q_idx)
            add_q(f"{gp}.indexer.k_proj.weight", qk_proj[n_q:], q_idx)
            add_f32(f"{gp}.indexer.q_norm.weight", state[f"{sa}.indexer.q_layernorm.weight"] + 1)
            add_f32(f"{gp}.indexer.k_norm.weight", state[f"{sa}.indexer.k_layernorm.weight"] + 1)

        mlp = f"{p}.mlp"
        add_f32(f"{gp}.ffn_gate_inp.weight", state[f"{mlp}.gate.weight"])
        gate_up = state[f"{mlp}.experts.gate_up_proj"]
        f = cfg.moe_intermediate_size
        exp_scales = (
            rng.uniform(0.25, 0.75, size=(cfg.num_experts,)).astype(np.float32)
            if mode == "mixed"
            else None
        )
        add_q(f"{gp}.ffn_gate_exps.weight", gate_up[:, :f], q_exp, scale_val=exp_scales)
        add_q(f"{gp}.ffn_up_exps.weight", gate_up[:, f:], q_exp, scale_val=exp_scales)
        add_q(f"{gp}.ffn_down_exps.weight", state[f"{mlp}.experts.down_proj"], q_exp, scale_val=exp_scales)
        add_q(f"{gp}.ffn_gate_shexp.weight", state[f"{mlp}.shared_expert.gate_proj.weight"], q_sh)
        add_q(f"{gp}.ffn_up_shexp.weight", state[f"{mlp}.shared_expert.up_proj.weight"], q_sh)
        add_q(f"{gp}.ffn_down_shexp.weight", state[f"{mlp}.shared_expert.down_proj.weight"], q_sh)
        add_f32(
            f"{gp}.ffn_gate_inp_shexp.weight",
            state[f"{mlp}.shared_expert_gate.weight"].reshape(-1),
        )

        for tag, hc in (("hc_attn", "attn_hyper_connection"), ("hc_ffn", "mlp_hyper_connection")):
            base = f"{p}.{hc}"
            add_f32(f"{gp}.{tag}_norm.weight", state[f"{base}.hc_norm.weight"] + 1)
            add_f32(f"{gp}.{tag}_down.weight", state[f"{base}.input_mix_weight_down.weight"])
            add_f32(f"{gp}.{tag}_up.weight", state[f"{base}.input_mix_weight_up.weight"])
            add_f32(f"{gp}.{tag}_inject.weight", state[f"{base}.block_inject_weight.weight"])

        if layer_idx in cfg.ple_layer_indices:
            ple = f"{p}.ple"
            add_f32(f"{gp}.ple_key.weight", state[f"{ple}.key_proj.weight"])
            add_f32(f"{gp}.ple_value.weight", state[f"{ple}.value_proj.weight"])
            add_f32(f"{gp}.ple_norm_key.weight", state[f"{ple}.norm_key.weight"] + 1)
            add_f32(f"{gp}.ple_norm_query.weight", state[f"{ple}.norm_query.weight"] + 1)
            add_f32(f"{gp}.ple_norm_conv.weight", state[f"{ple}.norm_conv.weight"] + 1)
            add_f32(f"{gp}.ple_conv1d.weight", state[f"{ple}.conv1d.weight"].squeeze(1))

    add_q("token_embd.weight", state["model.embed_tokens.weight"], q_head)
    add_q("output.weight", state["lm_head.weight"], q_head)
    add_f32("output_hc_norm.weight", state["model.hyper_connection_mixer.hc_norm.weight"] + 1)
    add_f32("output_hc_down.weight", state["model.hyper_connection_mixer.input_mix_weight_down.weight"])
    add_f32("output_hc_up.weight", state["model.hyper_connection_mixer.input_mix_weight_up.weight"])

    ple_layer = cfg.ple_layer_indices[0]
    add_q(
        "per_layer_token_embd.weight",
        state[f"model.layers.{ple_layer}.ple.ple_embedding.ngram_embedding.weight"],
        gguf.GGMLQuantizationType.BF16 if mode == "mixed" else gguf.GGMLQuantizationType.F32,
    )

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return cfg, gguf_path


def run_golden(cfg: RefConfig, gguf_path: Path, out_dir: Path, steps: int, seed: int) -> None:
    ws = ScaledGgufWeights(gguf_path, cfg)
    capture: dict[str, torch.Tensor] = {}
    ref = RefModel(
        cfg,
        ws,
        capture=capture,
        capture_filter=lambda n: n.endswith(".out") and n.startswith("model.layers."),
    )
    rng = np.random.default_rng(seed + 555)

    # Deterministic token stream covering BOS, regular tokens, mid-sequence EOS=2, and >16 tokens
    toks = [1]
    for s in range(1, steps):
        if s == 20:
            toks.append(cfg.eos_token)
        else:
            toks.append(int(rng.integers(3, cfg.vocab_size)))

    state = ref.new_state(1)
    hc_dim = cfg.hc_count * cfg.hidden_size
    layer_S = np.zeros((steps, cfg.num_hidden_layers, hc_dim), dtype=np.float32)
    logits_all = np.zeros((steps, cfg.vocab_size), dtype=np.float32)

    with torch.no_grad():
        for step, tok in enumerate(toks):
            capture.clear()
            logits, state = ref.forward_decode(tok, state)
            logits_all[step] = logits[0, 0].cpu().numpy().astype(np.float32)
            for l in range(cfg.num_hidden_layers):
                layer_S[step, l] = (
                    capture[f"model.layers.{l}.out"][0, 0].cpu().numpy().astype(np.float32)
                )

    golden_path = out_dir / "golden.bin"
    with open(golden_path, "wb") as f:
        f.write(struct.pack("<5I", 0x454D4247, steps, cfg.num_hidden_layers, hc_dim, cfg.vocab_size))
        f.write(np.asarray(toks, dtype=np.int32).tobytes())
        f.write(layer_S.tobytes())
        f.write(logits_all.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=("fp32", "mixed"), default="fp32")
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg, gguf_path = build_tiny_gguf(args.out, args.mode, args.seed)
    run_golden(cfg, gguf_path, args.out, args.steps, args.seed)
    print(f"generated {args.mode} tiny GGUF + {args.steps}-step golden in {args.out}")


if __name__ == "__main__":
    main()
