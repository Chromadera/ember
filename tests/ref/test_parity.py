"""Parity tests: RefModel vs transformers Qwen4ExpForCausalLM (eager, fp32).

Tolerance: max-abs <= 1e-5 on logits (the gate in docs/BUILD_PLAN.md G0).
"""

from __future__ import annotations

import torch

from ember_ref import RefModel
from ember_ref import ops


def _hf_logits(hf, ids, **kwargs):
    with torch.no_grad():
        return hf(ids, use_cache=False, **kwargs).logits


def test_prefill_sparse_qsa(pair):
    hf_cfg, hf, cfg, ref, weights = pair
    torch.manual_seed(7)
    ids = torch.randint(3, 500, (1, 64))
    capture = {}
    model = RefModel(cfg, weights, capture=capture)
    logits, state = model.forward_prefill(ids)
    hf_logits = _hf_logits(hf, ids)
    assert logits.shape == hf_logits.shape
    assert (logits - hf_logits).abs().max().item() <= 1e-5

    # T=64, budget=16 tokens => 4 blocks selected out of 16 at the last query.
    qsa_layers = [i for i, t in enumerate(cfg.layer_types) if t == "indexed_attention"]
    assert qsa_layers
    selected = capture[f"model.layers.{qsa_layers[0]}.indexer.selected"]
    last_valid = (selected[0, -1] >= 0).sum().item()
    assert last_valid < 64, "the test must actually exercise sparse selection"
    assert last_valid == cfg.indexer_budget


def test_prefill_plus_decode_matches_full_forward(pair):
    hf_cfg, hf, cfg, ref, weights = pair
    # seed 0 avoids a near-equal router top-k boundary in this random model;
    # HF itself is not 1e-5 self-consistent when a tie flips (see NOTES.md).
    torch.manual_seed(0)
    ids = torch.randint(3, 500, (1, 64))
    model = RefModel(cfg, weights)

    fresh_logits, _ = model.forward_prefill(ids)
    logits, state = model.forward_prefill(ids[:, :40])
    chunks = [logits]
    for j in range(24):
        logits, state = model.forward_decode(ids[:, 40 + j], state)
        chunks.append(logits)
    incremental = torch.cat(chunks, dim=1)

    hf_full = _hf_logits(hf, ids)
    assert (incremental - hf_full).abs().max().item() <= 1e-5
    assert (incremental - fresh_logits).abs().max().item() <= 1e-5

    # HF's own incremental path must agree with the reference as well.
    with torch.no_grad():
        out = hf(ids[:, :40], use_cache=True)
        hf_chunks = [out.logits]
        cache = out.cache
        for j in range(24):
            out = hf(ids[:, 40 + j : 41 + j], cache=cache, use_cache=True)
            hf_chunks.append(out.logits)
    hf_incremental = torch.cat(hf_chunks, dim=1)
    assert (incremental - hf_incremental).abs().max().item() <= 1e-5


def test_eos_mid_sequence_resets_ple(pair):
    hf_cfg, hf, cfg, ref, weights = pair
    torch.manual_seed(13)
    ids = torch.randint(3, 500, (1, 64))
    ids[0, 17] = cfg.eos_token
    ids[0, 45] = cfg.eos_token

    capture = {}
    model = RefModel(cfg, weights, capture=capture)
    logits, _ = model.forward_prefill(ids)
    hf_logits = _hf_logits(hf, ids)
    assert (logits - hf_logits).abs().max().item() <= 1e-5

    # The PLE rows must be identical to HF's own shift/hash computation.
    ple_layer = cfg.ple_layer_indices[0]
    hf_ngram = hf.model.layers[ple_layer].ple.ple_embedding
    history = torch.cat([torch.full((1, 2), cfg.eos_token), ids], dim=1)
    shifted = [
        hf_ngram._shift_right_ignore_eos(history, s) for s in range(cfg.ngram_size)
    ]
    ours = [
        ops.shift_right_ignore_eos(history, s, cfg.eos_token) for s in range(cfg.ngram_size)
    ]
    for a, b in zip(shifted, ours):
        assert torch.equal(a, b)
    # tokens 0.. are: embeddings at an EOS position use EOS for the previous
    # tokens, so the bigram head right after EOS sees (eos, eos).
    assert ours[1][0, 2 + 17 + 1].item() == cfg.eos_token
    assert ours[2][0, 2 + 17 + 1].item() == cfg.eos_token


def test_layer_hidden_states(pair):
    hf_cfg, hf, cfg, ref, weights = pair
    torch.manual_seed(17)
    ids = torch.randint(3, 500, (1, 48))
    capture = {}
    model = RefModel(cfg, weights, capture=capture)
    with torch.no_grad():
        out = hf(ids, use_cache=False, output_hidden_states=True)
    model.forward_prefill(ids)

    # HF exposes embedding + the input of every layer except the last + the
    # final mixer output (9 entries for 8 layers); see NOTES.md.
    assert len(out.hidden_states) == cfg.num_hidden_layers + 1
    assert (capture["model.hc_init"] - out.hidden_states[0]).abs().max().item() <= 1e-5
    for i in range(cfg.num_hidden_layers - 1):
        ours = capture[f"model.layers.{i}.out"]
        assert (ours - out.hidden_states[i + 1]).abs().max().item() <= 1e-5
    assert (
        capture["model.hyper_connection_mixer.out"] - out.hidden_states[-1]
    ).abs().max().item() <= 1e-5


def test_indexer_selection_matches_hf(pair):
    """The top-k *indices* (and their order) must match HF 5.26 exactly."""
    import transformers.models.qwen4_exp.modeling_qwen4_exp as hf_mod

    hf_cfg, hf, cfg, ref, weights = pair
    torch.manual_seed(19)
    ids = torch.randint(3, 500, (1, 64))

    original = hf_mod.select_compression_indices
    seen = []

    def spy(*args, **kwargs):
        result = original(*args, **kwargs)
        seen.append(result.clone())
        return result

    hf_mod.select_compression_indices = spy
    try:
        with torch.no_grad():
            hf(ids, use_cache=False)
    finally:
        hf_mod.select_compression_indices = original

    capture = {}
    model = RefModel(cfg, weights, capture=capture)
    model.forward_prefill(ids)

    qsa_layers = [i for i, t in enumerate(cfg.layer_types) if t == "indexed_attention"]
    assert len(seen) == len(qsa_layers)
    for hf_sel, layer in zip(seen, qsa_layers):
        ours = capture[f"model.layers.{layer}.indexer.selected"]
        assert torch.equal(hf_sel.to(ours.dtype), ours)


def test_gdn_chunked_vs_recurrent():
    torch.manual_seed(23)
    b, t, h, d = 1, 64, 4, 64
    q = torch.randn(b, t, h, d)
    k = torch.randn(b, t, h, d)
    v = torch.randn(b, t, h, d)
    g = -torch.rand(b, t, h) * 0.1
    beta = torch.rand(b, t, h)
    chunked, _ = ops.chunk_gated_delta_rule(
        q, k, v, g, beta, use_qk_l2norm_in_kernel=True
    )
    outs = []
    state = None
    for i in range(t):
        out, state = ops.recurrent_gated_delta_rule(
            q[:, i : i + 1],
            k[:, i : i + 1],
            v[:, i : i + 1],
            g[:, i : i + 1],
            beta[:, i : i + 1],
            initial_state=state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        outs.append(out)
    recurrent = torch.cat(outs, dim=1)
    assert (chunked - recurrent).abs().max().item() <= 1e-5


def test_indexer_selection_matches_hf_during_decode(pair):
    """Decode must keep HF's compressed-block selection at every step."""
    import transformers.models.qwen4_exp.modeling_qwen4_exp as hf_mod

    hf_cfg, hf, cfg, ref, weights = pair
    torch.manual_seed(0)
    ids = torch.randint(3, 500, (1, 40 + 8))

    original = hf_mod.select_compression_indices
    seen = []

    def spy(*args, **kwargs):
        result = original(*args, **kwargs)
        seen.append(result.clone())
        return result

    hf_mod.select_compression_indices = spy
    try:
        with torch.no_grad():
            out = hf(ids[:, :40], use_cache=True)
            for j in range(8):
                out = hf(ids[:, 40 + j : 41 + j], cache=out.cache, use_cache=True)
    finally:
        hf_mod.select_compression_indices = original

    qsa_layers = [i for i, t in enumerate(cfg.layer_types) if t == "indexed_attention"]
    capture = {}
    model = RefModel(cfg, weights, capture=capture)
    recorded = []

    def snapshot():
        recorded.append(
            {layer: capture[f"model.layers.{layer}.indexer.selected"].clone() for layer in qsa_layers}
        )

    logits, state = model.forward_prefill(ids[:, :40])
    snapshot()
    for j in range(8):
        logits, state = model.forward_decode(ids[:, 40 + j], state)
        snapshot()

    assert len(seen) == (1 + 8) * len(qsa_layers)
    for step in range(1 + 8):
        for pos, layer in enumerate(qsa_layers):
            ours = recorded[step][layer]
            hf_sel = seen[step * len(qsa_layers) + pos]
            assert torch.equal(hf_sel.to(ours.dtype), ours), (step, layer)
