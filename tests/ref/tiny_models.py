"""Shared test fixtures: tiny configs and synthetic checkpoints."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "ref"))

from ember_ref import RefConfig  # noqa: E402

from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig  # noqa: E402


def tiny_config_dict(v_ratio: int = 3) -> dict:
    """A random tiny Qwen4-Exp config that actually exercises every branch.

    * 8 layers, every 4th is QSA;
    * indexer budget 16 / compress 4 => sparsity for T > 16;
    * 16 experts, top 4;
    * PLE on 1-based layer 2 (0-based layer 1);
    * V/QK head ratio 3 ("flash-like") or 2 ("35b-like");
    * head_dim 128 with partial rope 0.5 => the real 64 rotary dims and the
      real [11, 11, 10] mrope layout.
    """
    return dict(
        vocab_size=512,
        hidden_size=128,
        num_hidden_layers=8,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=128,
        rms_norm_eps=1e-6,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=2 * v_ratio,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_experts=16,
        num_experts_per_tok=4,
        norm_topk_prob=True,
        hc_count=4,
        hc_lowrank=32,
        ple_layer_ids=[2],
        ple_embed_dim=128,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=1000,
        make_ngram_vocab_size_divisible_by=128,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        indexer_budget=16,
        indexer_compress_ratio=4,
        output_gate_type="sigmoid",
        full_attention_interval=4,
        eos_token_id=2,
        bos_token_id=1,
        pad_token_id=0,
        tie_word_embeddings=False,
        max_position_embeddings=1024,
        attention_bias=False,
        attention_dropout=0.0,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10_000_000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
    )


def make_config(v_ratio: int = 3) -> Qwen4ExpTextConfig:
    cfg = Qwen4ExpTextConfig(**tiny_config_dict(v_ratio))
    cfg._attn_implementation = "eager"
    return cfg


def make_hf_model(v_ratio: int = 3, seed: int = 0):
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

    cfg = make_config(v_ratio)
    torch.manual_seed(seed)
    model = Qwen4ExpForCausalLM(cfg).eval()
    return cfg, model


def ref_config(hf_cfg: Qwen4ExpTextConfig) -> RefConfig:
    return RefConfig.from_hf(hf_cfg)


# ---------------------------------------------------------------------------
# Synthetic GGUF written exactly the way llama.cpp's converter would
# ---------------------------------------------------------------------------
def _reorder_v_heads(t: torch.Tensor, dim: int, n_k: int, r: int, hd: int) -> torch.Tensor:
    """conversion/qwen.py:466-476 (_LinearAttentionVReorderBase._reorder_v_heads)."""
    shape = list(t.shape)
    if dim < 0:
        dim += len(shape)
    new_shape = shape[:dim] + [n_k, r, hd] + shape[dim + 1 :]
    t = t.reshape(*new_shape)
    perm = list(range(len(new_shape)))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return t.permute(*perm).contiguous().reshape(*shape)


def write_synthetic_gguf(
    hf_cfg: Qwen4ExpTextConfig,
    state: dict,
    path: Path,
    *,
    mtp: bool = False,
    mtp_old_names: bool = False,
) -> None:
    import gguf

    cfg = RefConfig.from_hf(hf_cfg)
    n_target = cfg.num_hidden_layers
    n_all = n_target + (1 if mtp else 0)
    w = gguf.GGUFWriter(str(path), "qwen4exp")
    w.add_block_count(n_all)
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
    if mtp:
        compress.append(cfg.indexer_compress_ratio)
        w.add_nextn_predict_layers(1)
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

    def as_f32(name: str, t: torch.Tensor) -> None:
        arr = t.detach().to(torch.float32).contiguous().numpy()
        w.add_tensor(name, arr, raw_dtype=gguf.GGMLQuantizationType.F32)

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
            as_f32(f"{gp}.attn_qkv.weight", torch.cat([q, k, v], 0))
            as_f32(
                f"{gp}.attn_gate.weight",
                _reorder_v_heads(state[f"{la}.in_proj_z.weight"], 0, nk, r, hv),
            )
            as_f32(
                f"{gp}.ssm_alpha.weight",
                _reorder_v_heads(state[f"{la}.in_proj_a.weight"], 0, nk, r, 1),
            )
            as_f32(
                f"{gp}.ssm_beta.weight",
                _reorder_v_heads(state[f"{la}.in_proj_b.weight"], 0, nk, r, 1),
            )
            as_f32(
                f"{gp}.ssm_a",
                _reorder_v_heads(-torch.exp(state[f"{la}.A_log"]).unsqueeze(-1), 0, nk, r, 1).squeeze(-1),
            )
            as_f32(
                f"{gp}.ssm_dt.bias",
                _reorder_v_heads(state[f"{la}.dt_bias"].unsqueeze(-1), 0, nk, r, 1).squeeze(-1),
            )
            conv = state[f"{la}.conv1d.weight"].squeeze(1)
            conv = torch.cat(
                [
                    conv[: 2 * qk],
                    _reorder_v_heads(conv[2 * qk :], 0, nk, r, hv),
                ],
                0,
            )
            as_f32(f"{gp}.ssm_conv1d.weight", conv)
            as_f32(f"{gp}.ssm_norm.weight", state[f"{la}.norm.weight"])
            as_f32(
                f"{gp}.ssm_out.weight",
                _reorder_v_heads(state[f"{la}.out_proj.weight"], 1, nk, r, hv),
            )
        else:
            sa = f"{p}.self_attn"
            as_f32(f"{gp}.attn_q.weight", state[f"{sa}.q_proj.weight"])
            as_f32(f"{gp}.attn_k.weight", state[f"{sa}.k_proj.weight"])
            as_f32(f"{gp}.attn_v.weight", state[f"{sa}.v_proj.weight"])
            as_f32(f"{gp}.attn_output.weight", state[f"{sa}.o_proj.weight"])
            as_f32(f"{gp}.attn_q_norm.weight", state[f"{sa}.q_norm.weight"] + 1)
            as_f32(f"{gp}.attn_k_norm.weight", state[f"{sa}.k_norm.weight"] + 1)
            qk_proj = state[f"{sa}.indexer.index_qk_proj.weight"]
            n_q = cfg.indexer_n_heads * cfg.indexer_head_dim
            as_f32(f"{gp}.indexer.q_proj.weight", qk_proj[:n_q])
            as_f32(f"{gp}.indexer.k_proj.weight", qk_proj[n_q:])
            as_f32(f"{gp}.indexer.q_norm.weight", state[f"{sa}.indexer.q_layernorm.weight"] + 1)
            as_f32(f"{gp}.indexer.k_norm.weight", state[f"{sa}.indexer.k_layernorm.weight"] + 1)

        mlp = f"{p}.mlp"
        as_f32(f"{gp}.ffn_gate_inp.weight", state[f"{mlp}.gate.weight"])
        gate_up = state[f"{mlp}.experts.gate_up_proj"]
        f = cfg.moe_intermediate_size
        as_f32(f"{gp}.ffn_gate_exps.weight", gate_up[:, :f])
        as_f32(f"{gp}.ffn_up_exps.weight", gate_up[:, f:])
        as_f32(f"{gp}.ffn_down_exps.weight", state[f"{mlp}.experts.down_proj"])
        as_f32(f"{gp}.ffn_gate_shexp.weight", state[f"{mlp}.shared_expert.gate_proj.weight"])
        as_f32(f"{gp}.ffn_up_shexp.weight", state[f"{mlp}.shared_expert.up_proj.weight"])
        as_f32(f"{gp}.ffn_down_shexp.weight", state[f"{mlp}.shared_expert.down_proj.weight"])
        as_f32(
            f"{gp}.ffn_gate_inp_shexp.weight",
            state[f"{mlp}.shared_expert_gate.weight"].reshape(-1),
        )

        for tag, hc in (("hc_attn", "attn_hyper_connection"), ("hc_ffn", "mlp_hyper_connection")):
            base = f"{p}.{hc}"
            as_f32(f"{gp}.{tag}_norm.weight", state[f"{base}.hc_norm.weight"] + 1)
            as_f32(f"{gp}.{tag}_down.weight", state[f"{base}.input_mix_weight_down.weight"])
            as_f32(f"{gp}.{tag}_up.weight", state[f"{base}.input_mix_weight_up.weight"])
            as_f32(f"{gp}.{tag}_inject.weight", state[f"{base}.block_inject_weight.weight"])

        if layer_idx in cfg.ple_layer_indices:
            ple = f"{p}.ple"
            as_f32(f"{gp}.ple_key.weight", state[f"{ple}.key_proj.weight"])
            as_f32(f"{gp}.ple_value.weight", state[f"{ple}.value_proj.weight"])
            as_f32(f"{gp}.ple_norm_key.weight", state[f"{ple}.norm_key.weight"] + 1)
            as_f32(f"{gp}.ple_norm_query.weight", state[f"{ple}.norm_query.weight"] + 1)
            as_f32(f"{gp}.ple_norm_conv.weight", state[f"{ple}.norm_conv.weight"] + 1)
            as_f32(f"{gp}.ple_conv1d.weight", state[f"{ple}.conv1d.weight"].squeeze(1))

    if mtp:
        gp = f"blk.{n_target}"
        mp = "mtp.layers.0"
        as_f32(
            f"{gp}.nextn.eh_proj.weight",
            torch.cat(
                [state["mtp.fc_embedding.weight"], state["mtp.fc_hidden.weight"]],
                dim=1,
            ),
        )
        as_f32(f"{gp}.nextn.enorm.weight", state["mtp.pre_fc_norm_embedding.weight"] + 1)
        as_f32(f"{gp}.nextn.hnorm.weight", state["mtp.pre_fc_norm_hidden.weight"] + 1)
        if mtp_old_names:
            # 2026-09 export: only the norm is MTP-specific; the mixer down/up
            # are the top-level output_hc_* tensors.  That export stored the
            # raw w (the loader folds the +1), unlike the current converter.
            as_f32(
                f"{gp}.nextn.shared_head_norm.weight",
                state["mtp.hyper_connection_mixer.hc_norm.weight"],
            )
        else:
            as_f32(
                f"{gp}.nextn.hc_head_norm.weight",
                state["mtp.hyper_connection_mixer.hc_norm.weight"] + 1,
            )
            as_f32(
                f"{gp}.nextn.hc_head_down.weight",
                state["mtp.hyper_connection_mixer.input_mix_weight_down.weight"],
            )
            as_f32(
                f"{gp}.nextn.hc_head_up.weight",
                state["mtp.hyper_connection_mixer.input_mix_weight_up.weight"],
            )
        sa = f"{mp}.self_attn"
        as_f32(f"{gp}.attn_q.weight", state[f"{sa}.q_proj.weight"])
        as_f32(f"{gp}.attn_k.weight", state[f"{sa}.k_proj.weight"])
        as_f32(f"{gp}.attn_v.weight", state[f"{sa}.v_proj.weight"])
        as_f32(f"{gp}.attn_output.weight", state[f"{sa}.o_proj.weight"])
        as_f32(f"{gp}.attn_q_norm.weight", state[f"{sa}.q_norm.weight"] + 1)
        as_f32(f"{gp}.attn_k_norm.weight", state[f"{sa}.k_norm.weight"] + 1)
        qk_proj = state[f"{sa}.indexer.index_qk_proj.weight"]
        n_q = cfg.indexer_n_heads * cfg.indexer_head_dim
        as_f32(f"{gp}.indexer.q_proj.weight", qk_proj[:n_q])
        as_f32(f"{gp}.indexer.k_proj.weight", qk_proj[n_q:])
        as_f32(f"{gp}.indexer.q_norm.weight", state[f"{sa}.indexer.q_layernorm.weight"] + 1)
        as_f32(f"{gp}.indexer.k_norm.weight", state[f"{sa}.indexer.k_layernorm.weight"] + 1)

        mlp = f"{mp}.mlp"
        as_f32(f"{gp}.ffn_gate_inp.weight", state[f"{mlp}.gate.weight"])
        gate_up = state[f"{mlp}.experts.gate_up_proj"]
        f = cfg.moe_intermediate_size
        as_f32(f"{gp}.ffn_gate_exps.weight", gate_up[:, :f])
        as_f32(f"{gp}.ffn_up_exps.weight", gate_up[:, f:])
        as_f32(f"{gp}.ffn_down_exps.weight", state[f"{mlp}.experts.down_proj"])
        as_f32(f"{gp}.ffn_gate_shexp.weight", state[f"{mlp}.shared_expert.gate_proj.weight"])
        as_f32(f"{gp}.ffn_up_shexp.weight", state[f"{mlp}.shared_expert.up_proj.weight"])
        as_f32(f"{gp}.ffn_down_shexp.weight", state[f"{mlp}.shared_expert.down_proj.weight"])
        as_f32(
            f"{gp}.ffn_gate_inp_shexp.weight",
            state[f"{mlp}.shared_expert_gate.weight"].reshape(-1),
        )
        for tag, hc in (("hc_attn", "attn_hyper_connection"), ("hc_ffn", "mlp_hyper_connection")):
            base = f"{mp}.{hc}"
            as_f32(f"{gp}.{tag}_norm.weight", state[f"{base}.hc_norm.weight"] + 1)
            as_f32(f"{gp}.{tag}_down.weight", state[f"{base}.input_mix_weight_down.weight"])
            as_f32(f"{gp}.{tag}_up.weight", state[f"{base}.input_mix_weight_up.weight"])
            as_f32(f"{gp}.{tag}_inject.weight", state[f"{base}.block_inject_weight.weight"])

    as_f32("token_embd.weight", state["model.embed_tokens.weight"])
    as_f32("output.weight", state["lm_head.weight"])
    as_f32("output_hc_norm.weight", state["model.hyper_connection_mixer.hc_norm.weight"] + 1)
    as_f32("output_hc_down.weight", state["model.hyper_connection_mixer.input_mix_weight_down.weight"])
    as_f32("output_hc_up.weight", state["model.hyper_connection_mixer.input_mix_weight_up.weight"])

    ple_layer = cfg.ple_layer_indices[0]
    table = state[
        f"model.layers.{ple_layer}.ple.ple_embedding.ngram_embedding.weight"
    ]
    as_f32("per_layer_token_embd.weight", table)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def write_synthetic_safetensors(
    hf_cfg: Qwen4ExpTextConfig,
    state: dict,
    directory: Path,
    *,
    mtp: bool = False,
    dtype: torch.dtype = torch.float32,
) -> None:
    from safetensors.torch import save_file

    directory.mkdir(parents=True, exist_ok=True)
    clean = {k: v.detach().to(dtype).contiguous() for k, v in state.items()}
    save_file(clean, str(directory / "model.safetensors"))
    config = hf_cfg.to_dict()
    if mtp:
        config["mtp"] = {
            "hybrid": True,
            "layer_types": ["full_attention"],
            "num_hidden_layers": 1,
            "mtp_use_hidden_state_from_layer": None,
        }
        config["mtp_use_dedicated_embeddings"] = False
    (directory / "config.json").write_text(
        json.dumps({"architectures": ["Qwen4ExpForCausalLM"], "text_config": config}, indent=2)
    )
