"""Op-level tests against HF's own modules where possible."""

from __future__ import annotations

import torch

from ember_ref import ops


def test_rms_norm_matches_hf(pair):
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRMSNorm

    hf_cfg, _, cfg, _, _ = pair
    torch.manual_seed(3)
    x = torch.randn(2, 5, cfg.hidden_size)
    mod = Qwen4ExpTextRMSNorm(hf_cfg.hidden_size, eps=hf_cfg.rms_norm_eps)
    with torch.no_grad():
        mod.weight.normal_()
        want = mod(x)
    got = ops.rms_norm(x, 1.0 + mod.weight, cfg.rms_norm_eps)
    assert torch.equal(got, want)

    grouped = Qwen4ExpTextRMSNorm(
        hf_cfg.hc_count * hf_cfg.hidden_size,
        group_size=hf_cfg.hidden_size,
        eps=hf_cfg.rms_norm_eps,
    )
    with torch.no_grad():
        grouped.weight.normal_()
        x4 = torch.randn(2, 5, cfg.hc_hidden_size)
        want4 = grouped(x4)
    got4 = ops.grouped_rms_norm(x4, 1.0 + grouped.weight, cfg.hidden_size, cfg.rms_norm_eps)
    assert torch.equal(got4, want4)


def test_gated_rms_norm_matches_hf(pair):
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRMSNormGated

    hf_cfg, _, cfg, _, _ = pair
    torch.manual_seed(5)
    x = torch.randn(8, cfg.linear_value_head_dim)
    gate = torch.randn(8, cfg.linear_value_head_dim)
    for act in ("sigmoid", "silu"):
        mod = Qwen4ExpTextRMSNormGated(
            hf_cfg.linear_value_head_dim, eps=hf_cfg.rms_norm_eps, activation=act
        )
        with torch.no_grad():
            mod.weight.normal_()
            want = mod(x, gate)
        got = ops.gated_rms_norm(x, gate, mod.weight, cfg.rms_norm_eps, act)
        assert torch.equal(got, want), act


def test_rotary_matches_hf(pair):
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRotaryEmbedding

    hf_cfg, _, cfg, _, _ = pair
    positions = torch.arange(0, 37).view(1, -1)
    mod = Qwen4ExpTextRotaryEmbedding(hf_cfg)
    x = torch.zeros(1, 37, cfg.hidden_size)
    with torch.no_grad():
        want_cos, want_sin = mod(x, positions)
    got_cos, got_sin = ops.rotary_cos_sin(positions, cfg)
    assert torch.equal(got_cos, want_cos)
    assert torch.equal(got_sin, want_sin)
    # text positions commute: t == h == w, so the mrope layout is 1-D rope
    assert got_cos.shape == (1, 37, cfg.rotary_dim)


def test_apply_rotary_matches_hf(pair):
    from transformers.models.qwen4_exp.modeling_qwen4_exp import apply_rotary_pos_emb as hf_rope

    hf_cfg, _, cfg, _, _ = pair
    torch.manual_seed(9)
    q = torch.randn(1, 3, 5, cfg.head_dim)
    k = torch.randn(1, 2, 5, cfg.head_dim)
    positions = torch.arange(5).view(1, -1)
    cos, sin = ops.rotary_cos_sin(positions, cfg)
    got_q, got_k = ops.apply_rotary_pos_emb(q, cos, sin, k=k)
    want_q, want_k = hf_rope(q, k, cos, sin)
    assert torch.equal(got_q, want_q)
    assert torch.equal(got_k, want_k)
    # indexer layout: [B, T, H, D] with unsqueeze_dim=2
    qi = torch.randn(1, 5, 4, cfg.indexer_head_dim)
    got = ops.apply_rotary_pos_emb(qi, cos, sin, unsqueeze_dim=2)
    want = hf_rope(qi, None, cos, sin, unsqueeze_dim=2)
    assert torch.equal(got, want)


def test_shift_right_ignore_eos_matches_hf(pair):
    hf_cfg, hf, cfg, _, _ = pair
    ng = hf.model.layers[cfg.ple_layer_indices[0]].ple.ple_embedding
    ids = torch.tensor([[1, 2, 3, 4, 5, 2, 7, 8]])
    for shift in range(cfg.ngram_size):
        assert torch.equal(
            ops.shift_right_ignore_eos(ids, shift, cfg.eos_token),
            ng._shift_right_ignore_eos(ids, shift),
        )
    # The EOS token itself keeps its prefix; the token *after* it sees EOS.
    shifted = ops.shift_right_ignore_eos(ids, 1, cfg.eos_token)
    assert shifted[0, 5].item() == 5
    assert shifted[0, 6].item() == cfg.eos_token


def test_ngram_row_ids_match_hf_module(pair):
    """Hash rows must match HF's embedding module bit for bit."""
    _, hf, cfg, _, _ = pair
    ng = hf.model.layers[cfg.ple_layer_indices[0]].ple.ple_embedding
    torch.manual_seed(21)
    ids = torch.randint(3, 500, (1, 9))
    ids[0, 4] = cfg.eos_token
    history = torch.cat([torch.full((1, 2), cfg.eos_token), ids], dim=1)
    shifted = [ng._shift_right_ignore_eos(history, s) for s in range(cfg.ngram_size)]
    blocks = []
    for ngram in range(2, cfg.ngram_size + 1):
        start = (ngram - 2) * cfg.heads_per_ngram
        end = start + cfg.heads_per_ngram
        mixed = shifted[0] * ng.layer_multipliers[0]
        for position in range(1, ngram):
            mixed = torch.bitwise_xor(mixed, shifted[position] * ng.layer_multipliers[position])
        head_sizes = ng.ngram_heads_vocab_sizes[start:end]
        head_offsets = ng.ngram_heads_offsets[start:end]
        ngram_ids = torch.remainder(mixed.unsqueeze(-1), head_sizes.view(1, 1, -1))
        blocks.append(ngram_ids + head_offsets.view(1, 1, -1))
    want = torch.cat(blocks, dim=-1)[:, -ids.shape[1] :]
    got = ops.ngram_row_ids(ids, torch.full((1, 2), cfg.eos_token), cfg)
    assert torch.equal(got, want)


def test_conv_state_matches_full_prefill(pair):
    hf_cfg, _, cfg, _, _ = pair
    torch.manual_seed(27)
    x = torch.randn(1, cfg.conv_dim, 23)
    w = torch.randn(cfg.conv_dim, cfg.linear_conv_kernel_dim)
    full, state = ops.causal_conv1d(x, w, "silu")
    # incrementally feed the last 5 columns using the state from the prefix
    prefix, _ = ops.causal_conv1d(x[:, :, :18], w, "silu")
    st = None
    outs = []
    _, st = ops.causal_conv1d(x[:, :, :18], w, "silu")
    for t in range(18, 23):
        o, st = ops.causal_conv1d(x[:, :, t : t + 1], w, "silu", state=st)
        outs.append(o)
    inc = torch.cat(outs, dim=-1)
    assert (inc - full[:, :, 18:]).abs().max().item() <= 1e-6
