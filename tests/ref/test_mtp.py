"""The Qwen4 MTP draft head and lossless speculative decoding.

The forward follows the serving engines (llama.cpp ``graph_mtp``, vLLM
``qwen4_exp/*/mtp.py``, SGLang ``qwen4_exp_mtp.py``); transformers has no MTP
implementation.  See ``ref/MTP.md`` for the citations.

The greedy equivalence test is exact (``torch.equal`` token sequences): the
reference verifies a window with the *same* single-token path as plain decode,
so any difference would be a real algorithmic bug rather than BLAS noise.
"""

from __future__ import annotations

import math

import pytest
import torch
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

from tiny_models import tiny_config_dict, write_synthetic_gguf, write_synthetic_safetensors

from ember_ref import (
    EagerWeights,
    GgufWeights,
    RefConfig,
    RefModel,
    RefMtp,
    SafetensorsWeights,
    SpecStats,
    greedy_generate,
    greedy_spec_generate,
    rejection_step,
    sample_from_probs,
    speculative_sample_round,
)


# ---------------------------------------------------------------------------
# tiny synthetic MTP checkpoint
# ---------------------------------------------------------------------------
def _small_config_dict(v_ratio: int) -> dict:
    """The 8-layer parity shape, shrunk so 64-token spec tests stay quick.

    Still exercises: three GDN layers plus a sparse QSA layer (budget 8 over a
    28-token cache), PLE, four HC streams, two MoE experts per token, and both
    V/QK head ratios.
    """
    d = tiny_config_dict(v_ratio)
    d.update(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=1,
        linear_num_value_heads=v_ratio,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=8,
        num_experts_per_tok=2,
        hc_lowrank=16,
        ple_layer_ids=[1],
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        indexer_n_heads=2,
        indexer_head_dim=64,
        indexer_budget=8,
        indexer_compress_ratio=4,
    )
    return d


def mtp_config(v_ratio: int = 3):
    data = _small_config_dict(v_ratio)
    hf_cfg = Qwen4ExpTextConfig(**data)
    hf_cfg._attn_implementation = "eager"
    torch.manual_seed(1234)
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

    hf = Qwen4ExpForCausalLM(hf_cfg).eval()
    cfg_data = hf_cfg.to_dict()
    cfg_data["mtp"] = {
        "hybrid": True,
        "layer_types": ["full_attention"],
        "num_hidden_layers": 1,
        "mtp_use_hidden_state_from_layer": None,
    }
    cfg_data["mtp_use_dedicated_embeddings"] = False
    return hf_cfg, hf, RefConfig.from_hf(cfg_data)


def add_mtp_weights(sd: dict[str, torch.Tensor], cfg: RefConfig) -> dict[str, torch.Tensor]:
    """Random MTP weights with plausible scales (fp32, HF naming)."""
    gen = torch.Generator().manual_seed(777)
    h = cfg.hidden_size
    hc = cfg.hc_count
    lr = cfg.hc_lowrank
    d = cfg.head_dim
    nh = cfg.num_attention_heads
    nkv = cfg.num_key_value_heads
    nhi = cfg.indexer_n_heads
    idxd = cfg.indexer_head_dim
    e = cfg.num_experts
    f = cfg.moe_intermediate_size
    sf = cfg.shared_expert_intermediate_size

    def lin(*shape, k=None):
        k = k if k is not None else shape[-1]
        return (torch.randn(*shape, generator=gen) / math.sqrt(k)).float()

    def norm(shape):
        return (torch.randn(*shape, generator=gen) * 0.02).float()

    out = dict(sd)
    out["mtp.pre_fc_norm_embedding.weight"] = norm((h,))
    out["mtp.pre_fc_norm_hidden.weight"] = norm((hc * h,))
    out["mtp.fc_embedding.weight"] = lin(h, h)
    out["mtp.fc_hidden.weight"] = lin(h, h)

    p = "mtp.layers.0"
    out[f"{p}.self_attn.q_proj.weight"] = lin(nh * 2 * d, h)
    out[f"{p}.self_attn.k_proj.weight"] = lin(nkv * d, h)
    out[f"{p}.self_attn.v_proj.weight"] = lin(nkv * d, h)
    out[f"{p}.self_attn.o_proj.weight"] = lin(h, nh * d)
    out[f"{p}.self_attn.q_norm.weight"] = norm((d,))
    out[f"{p}.self_attn.k_norm.weight"] = norm((d,))
    out[f"{p}.self_attn.indexer.index_qk_proj.weight"] = lin(
        (nhi + cfg.indexer_kv_heads) * idxd, h
    )
    out[f"{p}.self_attn.indexer.q_layernorm.weight"] = norm((idxd,))
    out[f"{p}.self_attn.indexer.k_layernorm.weight"] = norm((idxd,))

    out[f"{p}.mlp.gate.weight"] = lin(e, h)
    out[f"{p}.mlp.experts.gate_up_proj"] = lin(e, 2 * f, h, k=h)
    out[f"{p}.mlp.experts.down_proj"] = lin(e, h, f, k=f)
    out[f"{p}.mlp.shared_expert.gate_proj.weight"] = lin(sf, h)
    out[f"{p}.mlp.shared_expert.up_proj.weight"] = lin(sf, h)
    out[f"{p}.mlp.shared_expert.down_proj.weight"] = lin(h, sf)
    out[f"{p}.mlp.shared_expert_gate.weight"] = lin(1, h)

    for tag in ("attn_hyper_connection", "mlp_hyper_connection"):
        out[f"{p}.{tag}.hc_norm.weight"] = norm((hc * h,))
        out[f"{p}.{tag}.input_mix_weight_down.weight"] = lin(lr, hc * h)
        out[f"{p}.{tag}.input_mix_weight_up.weight"] = lin(hc * h, lr)
        out[f"{p}.{tag}.block_inject_weight.weight"] = lin(hc, hc * h)

    out["mtp.hyper_connection_mixer.hc_norm.weight"] = norm((hc * h,))
    out["mtp.hyper_connection_mixer.input_mix_weight_down.weight"] = lin(lr, hc * h)
    out["mtp.hyper_connection_mixer.input_mix_weight_up.weight"] = lin(hc * h, lr)
    return out


def build(v_ratio: int = 3):
    hf_cfg, hf, cfg = mtp_config(v_ratio)
    state = {k: v.detach().float() for k, v in hf.state_dict().items()}
    state = add_mtp_weights(state, cfg)
    weights = EagerWeights(state)
    return cfg, weights, RefModel(cfg, weights), RefMtp(cfg, weights), state


@pytest.fixture(scope="module", params=[3, 2], ids=["flash-like-r3", "35b-like-r2"])
def setup(request):
    return build(request.param)


# ---------------------------------------------------------------------------
# state comparison helpers
# ---------------------------------------------------------------------------
def _eq(a, b, what: str) -> None:
    if a is None or b is None:
        assert a is None and b is None, what
        return
    assert a.shape == b.shape, (what, tuple(a.shape), tuple(b.shape))
    assert torch.equal(a, b), what


def assert_same_model_state(a, b) -> None:
    assert a.position == b.position
    assert len(a.layers) == len(b.layers)
    for i, (la, lb) in enumerate(zip(a.layers, b.layers)):
        for name in ("conv", "rec", "k", "v", "raw_k", "block_k"):
            _eq(getattr(la, name), getattr(lb, name), f"layer{i}.{name}")
    _eq(a.ple_prev, b.ple_prev, "ple_prev")
    _eq(a.ple_conv, b.ple_conv, "ple_conv")
    _eq(a.last_hidden, b.last_hidden, "last_hidden")


def assert_same_mtp_state(a, b) -> None:
    assert a.position == b.position
    for name in ("conv", "rec", "k", "v", "raw_k", "block_k"):
        _eq(getattr(a.layer, name), getattr(b.layer, name), f"mtp.{name}")
    _eq(a.last_hidden, b.last_hidden, "mtp.last_hidden")


# ---------------------------------------------------------------------------
# MTP forward
# ---------------------------------------------------------------------------
def test_mtp_config_roundtrip():
    _, _, cfg = mtp_config(2)
    again = RefConfig.from_hf(cfg.to_hf_dict())
    assert again.mtp_num_hidden_layers == 1
    assert again.mtp_layer_index == cfg.num_hidden_layers
    assert again.mtp_layer_type == "indexed_attention"
    assert again.mtp_use_dedicated_embeddings is False
    assert again.mtp_use_hidden_state_from_layer is None


def test_mtp_forward_is_deterministic_and_finite(setup):
    cfg, weights, model, mtp, _ = setup
    torch.manual_seed(5)
    prompt = torch.randint(3, cfg.vocab_size - 2, (1, 20))
    with torch.no_grad():
        logits, state, hidden = model.forward_prefill(prompt, return_hidden=True)
        pending = logits[:, -1].argmax(dim=-1, keepdim=True)
        ms = mtp.prefill(prompt, hidden)
        d1, ms1 = mtp.draft(ms.clone(), state.last_hidden, pending)
        d2, ms2 = mtp.draft(ms.clone(), state.last_hidden, pending)
    assert d1.shape == (1, cfg.vocab_size)
    assert torch.isfinite(d1).all()
    assert torch.equal(d1, d2)
    assert_same_mtp_state(ms1, ms2)


def test_mtp_batched_extend_matches_token_loop(setup):
    """The batched prefill/extension is numerically the token-by-token one."""
    cfg, weights, model, mtp, _ = setup
    torch.manual_seed(6)
    prompt = torch.randint(3, cfg.vocab_size - 2, (1, 18))
    with torch.no_grad():
        _, _, hidden = model.forward_prefill(prompt, return_hidden=True)
        batched = mtp.prefill(prompt, hidden)
        loop = mtp.new_state()
        zero = hidden.new_zeros((1, 1, cfg.hc_count * cfg.hidden_size))
        for i in range(prompt.shape[1]):
            prev = zero if i == 0 else hidden[:, i - 1 : i]
            loop = mtp.extend(loop, prompt[:, i : i + 1], hidden[:, i : i + 1], prev)
    assert batched.position == loop.position
    for name in ("k", "v", "raw_k", "block_k"):
        a, b = getattr(batched.layer, name), getattr(loop.layer, name)
        if a is None:
            assert b is None, name
        else:
            assert (a - b).abs().max().item() <= 1e-5, name


def test_mtp_rollback_is_bit_identical(setup):
    cfg, weights, model, mtp, _ = setup
    torch.manual_seed(7)
    prompt = torch.randint(3, cfg.vocab_size - 2, (1, 20))
    with torch.no_grad():
        logits, state, hidden = model.forward_prefill(prompt, return_hidden=True)
        base = mtp.prefill(prompt, hidden)
        pristine = base.clone()
        token = logits[:, -1].argmax(dim=-1, keepdim=True)
        cur = base.clone()
        h = state.last_hidden
        for _ in range(3):
            _, cur = mtp.draft(cur, h, token)
            token = torch.randint(3, cfg.vocab_size - 2, (1, 1))
            h = cur.last_hidden
        assert cur.position == base.position + 3
        mtp.rollback(cur, base.position, last_hidden=pristine.last_hidden)
        assert_same_mtp_state(cur, pristine)
        # The draft logits from the rolled-back state equal the pristine ones.
        d_roll, _ = mtp.draft(cur.clone(), h0 := state.last_hidden, token)
        d_ref, _ = mtp.draft(pristine.clone(), h0, token)
        assert torch.equal(d_roll, d_ref)


def test_mtp_rollback_inside_an_indexer_block(setup):
    """Rolling back into an open block must keep its raw keys and finish it."""
    cfg, weights, model, mtp, _ = setup
    torch.manual_seed(31)
    tokens = torch.randint(3, cfg.vocab_size - 2, (1, 24))
    hiddens = torch.randn(1, 24, cfg.hc_count * cfg.hidden_size, generator=torch.Generator().manual_seed(32)) * 0.5
    ratio = cfg.indexer_compress_ratio
    zero = hiddens.new_zeros((1, 1, cfg.hc_count * cfg.hidden_size))
    with torch.no_grad():
        fresh = mtp.prefill(tokens[:, :20], hiddens[:, :20])
        fresh = mtp.extend(fresh, tokens[:, 20:], hiddens[:, 20:], hiddens[:, 19:20])

        cur = mtp.prefill(tokens[:, :20], hiddens[:, :20])
        cur = mtp.extend(cur, tokens[:, 20:22], hiddens[:, 20:22], hiddens[:, 19:20])
        mtp.draft_k(cur, cur.last_hidden, tokens[:, 21:22], 2)
        mtp.rollback(cur, 22, last_hidden=cur.last_hidden)
        cur = mtp.extend(cur, tokens[:, 22:24], hiddens[:, 22:24], hiddens[:, 21:22])
    assert fresh.position == cur.position == 24
    assert fresh.layer.raw_k.shape[1] == cur.layer.raw_k.shape[1] == 24
    assert fresh.layer.block_k.shape[1] == cur.layer.block_k.shape[1] == 24 // ratio
    for name in ("k", "v", "raw_k", "block_k"):
        a, b = getattr(fresh.layer, name), getattr(cur.layer, name)
        assert (a - b).abs().max().item() <= 1e-5, name


# ---------------------------------------------------------------------------
# verification and rollback of the target
# ---------------------------------------------------------------------------
def test_verify_snapshots_match_replay(setup):
    cfg, weights, model, mtp, _ = setup
    torch.manual_seed(8)
    prompt = torch.randint(3, cfg.vocab_size - 2, (1, 24))
    with torch.no_grad():
        _, base = model.forward_prefill(prompt)
        base_copy = base.clone()
        for k in (1, 2, 3):
            window = torch.randint(3, cfg.vocab_size - 2, (1, k + 1))
            vres = model.forward_verify(window, base)
            # the incoming state must not be mutated
            assert_same_model_state(base, base_copy)
            assert vres.logits.shape == (1, k + 1, cfg.vocab_size)
            for a in range(k + 1):
                snap = vres.snapshots[a + 1]
                replay = model.replay_state(base, window[:, : a + 1])
                assert_same_model_state(snap, replay)
                assert torch.equal(
                    snap.last_hidden, vres.hiddens[:, a].squeeze(1)
                )


def _scripted_window(model, base, pending, k, n_accept):
    """Build a window whose first ``n_accept`` drafts the target will accept."""
    window = [pending]
    for i in range(k):
        vres = model.forward_verify(torch.tensor([window]), base)
        target = int(vres.logits[0, -1].argmax())
        token = target if i < n_accept else (target + 1) % model.cfg.vocab_size
        window.append(token)
    return torch.tensor([window])


def test_partial_accept_commit_matches_snapshot_and_continues(setup):
    cfg, weights, model, mtp, _ = setup
    torch.manual_seed(9)
    prompt = torch.randint(3, cfg.vocab_size - 2, (1, 20))
    with torch.no_grad():
        logits, base = model.forward_prefill(prompt)
        pending = int(logits[:, -1].argmax())
        for k, a in ((1, 0), (1, 1), (2, 0), (2, 1), (2, 2), (3, 1), (3, 2), (3, 3)):
            window = _scripted_window(model, base, pending, k, a)
            vres = model.forward_verify(window, base)
            accepted = 0
            for i in range(k):
                if int(window[0, i + 1]) == int(vres.logits[0, i].argmax()):
                    accepted += 1
                else:
                    break
            assert accepted == a, (k, a, accepted)
            committed = window[:, : a + 1]
            snap = vres.snapshots[a + 1]
            replay = model.replay_state(base, committed)
            assert_same_model_state(snap, replay)
            bonus = int(vres.logits[0, a].argmax())
            # A few further decode steps from both committed states stay exact.
            s1, s2 = snap, replay
            tok = bonus
            for _ in range(3):
                l1, s1 = model.forward_decode(tok, s1)
                l2, s2 = model.forward_decode(tok, s2)
                assert torch.equal(l1, l2)
                tok = int(l1[:, -1].argmax())
            assert_same_model_state(s1, s2)


def test_mtp_rebuild_after_partial_accept(setup):
    cfg, weights, model, mtp, _ = setup
    torch.manual_seed(10)
    prompt = torch.randint(3, cfg.vocab_size - 2, (1, 20))
    with torch.no_grad():
        logits, base, hidden = model.forward_prefill(prompt, return_hidden=True)
        pending = int(logits[:, -1].argmax())
        window = _scripted_window(model, base, pending, 3, 2)
        vres = model.forward_verify(window, base)
        accepted = 2
        assert int(window[0, 3]) != int(vres.logits[0, 2].argmax())

        ms = mtp.prefill(prompt, hidden)
        ms_before = ms.clone()
        _, _, ms = mtp.draft_k(
            ms, base.last_hidden, torch.tensor([[pending]]), 3
        )
        assert ms.position == base.position + 3
        mtp.rollback(ms, base.position, last_hidden=ms_before.last_hidden)
        assert_same_mtp_state(ms, ms_before)
        committed = window[:, : accepted + 1]
        mtp.extend(
            ms,
            committed,
            vres.hiddens[:, : accepted + 1],
            base.last_hidden,
        )
        fresh = mtp.prefill(prompt, hidden)
        fresh = mtp.extend(
            fresh,
            committed,
            vres.hiddens[:, : accepted + 1],
            base.last_hidden,
        )
        assert_same_mtp_state(ms, fresh)


# ---------------------------------------------------------------------------
# greedy speculative decoding == plain greedy decoding
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [1, 2, 3])
def test_greedy_spec_matches_plain(setup, k):
    cfg, weights, model, mtp, _ = setup
    torch.manual_seed(11)
    prompt = torch.randint(3, cfg.vocab_size - 2, (1, 24))
    prompt[0, 17] = cfg.eos_token  # EOS in the middle of the cache
    with torch.no_grad():
        plain = greedy_generate(
            model, prompt, 64, eos_token_id=cfg.eos_token, stop_on_eos=False
        )
        stats = SpecStats()
        spec = greedy_spec_generate(
            model,
            mtp,
            prompt,
            64,
            k=k,
            eos_token_id=cfg.eos_token,
            stop_on_eos=False,
            stats=stats,
        )
    assert len(plain) == 64
    assert spec == plain
    assert stats.rounds > 0 and stats.drafted == stats.rounds * k


@pytest.mark.parametrize("k", [1, 2, 3])
def test_greedy_spec_matches_plain_with_forced_eos(setup, k):
    cfg, weights, model, mtp, _ = setup
    torch.manual_seed(12)
    prompt = torch.randint(3, cfg.vocab_size - 2, (1, 20))
    force_at = prompt.shape[1] + 9
    vocab = cfg.vocab_size

    def logits_fn(logits, position):
        if position == force_at:
            bias = torch.full_like(logits, -1e6)
            bias[..., cfg.eos_token] = 1e6
            return logits + bias
        return logits

    with torch.no_grad():
        plain = greedy_generate(
            model,
            prompt,
            40,
            eos_token_id=cfg.eos_token,
            stop_on_eos=True,
            logits_fn=logits_fn,
        )
        spec = greedy_spec_generate(
            model,
            mtp,
            prompt,
            40,
            k=k,
            eos_token_id=cfg.eos_token,
            stop_on_eos=True,
            logits_fn=logits_fn,
        )
    assert plain[-1] == cfg.eos_token
    assert plain == spec

    # Continue past the EOS so the PLE reset after it is exercised too.
    with torch.no_grad():
        plain2 = greedy_generate(
            model,
            prompt,
            40,
            eos_token_id=cfg.eos_token,
            stop_on_eos=False,
            logits_fn=logits_fn,
        )
        spec2 = greedy_spec_generate(
            model,
            mtp,
            prompt,
            40,
            k=k,
            eos_token_id=cfg.eos_token,
            stop_on_eos=False,
            logits_fn=logits_fn,
        )
    assert plain2 == spec2
    assert cfg.eos_token in plain2
    assert len(plain2) == 40


def test_sparse_qsa_is_exercised(setup):
    cfg, weights, model, mtp, _ = setup
    torch.manual_seed(13)
    prompt = torch.randint(3, cfg.vocab_size - 2, (1, 24))
    with torch.no_grad():
        logits, state, hidden = model.forward_prefill(prompt, return_hidden=True)
        pending = logits[:, -1].argmax(dim=-1, keepdim=True)
        ms = mtp.prefill(prompt, hidden)
        cap = {}
        mtp.capture = cap
        mtp._trunk.capture = cap
        try:
            mtp.draft_k(ms, state.last_hidden, pending, 4)
        finally:
            mtp.capture = None
            mtp._trunk.capture = None
    selected = cap["mtp.layers.0.indexer.selected"]
    total = 24 + 4
    assert total > cfg.indexer_budget
    assert int((selected[0, -1] >= 0).sum()) == cfg.indexer_budget
    assert int((selected[0, -1] >= 0).sum()) < total


# ---------------------------------------------------------------------------
# lossless sampling
# ---------------------------------------------------------------------------
def _gammaincc(a: float, x: float) -> float:
    """Regularised upper incomplete gamma Q(a, x) (Numerical Recipes)."""
    if x <= 0:
        return 1.0
    gln = math.lgamma(a)
    if x < a + 1.0:
        term = 1.0 / a
        total = term
        ap = a
        for _ in range(500):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return 1.0 - total * math.exp(-x + a * math.log(x) - gln)
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def chi2_sf(stat: float, df: int) -> float:
    return _gammaincc(df / 2.0, stat / 2.0)


@pytest.mark.parametrize("k", [1, 3])
def test_rejection_sampling_matches_target_distribution(k):
    p = torch.tensor([0.40, 0.25, 0.15, 0.10, 0.05, 0.03, 0.015, 0.005])
    q = torch.tensor([0.05, 0.05, 0.10, 0.10, 0.15, 0.15, 0.20, 0.20])
    p_list = [p] * (k + 1)
    q_list = [q] * k
    gen = torch.Generator().manual_seed(4242 + k)
    n = 30000
    counts = torch.zeros(len(p))
    for _ in range(n):
        emitted = speculative_sample_round(p_list, q_list, gen)
        counts[emitted[0]] += 1
    expected = p * n
    stat = float(((counts - expected) ** 2 / expected).sum())
    # df = V-1 = 7; P(chi2_7 > 29.9) ~ 1e-4.  A correct sampler fails this
    # only ~1e-4 of the time for a fixed seed.
    assert stat < 30.0, (stat, chi2_sf(stat, len(p) - 1))
    assert chi2_sf(stat, len(p) - 1) > 1e-4

    # Plain sampling of the same target gives the same histogram shape.
    plain = torch.zeros(len(p))
    gen2 = torch.Generator().manual_seed(77 + k)
    for _ in range(n):
        plain[sample_from_probs(p, gen2)] += 1
    stat_plain = float(((plain - expected) ** 2 / expected).sum())
    assert chi2_sf(stat_plain, len(p) - 1) > 1e-3


def test_rejection_step_edge_cases():
    gen = torch.Generator().manual_seed(1)
    p = torch.tensor([0.9, 0.1])
    q = p.clone()
    # q == p: every token is accepted.
    for token in (0, 1):
        accepted, correction = rejection_step(p, q, token, gen)
        assert accepted and correction is None
    # q has zero mass on the draft: reject and correct from p.
    q0 = torch.tensor([1.0, 0.0])
    accepted, correction = rejection_step(p, q0, 1, gen)
    assert not accepted and correction in (0, 1)


# ---------------------------------------------------------------------------
# GGUF MTP loading
# ---------------------------------------------------------------------------
def test_mtp_gguf_roundtrip(tmp_path):
    hf_cfg, hf, cfg = mtp_config(3)
    state = {k: v.detach().float() for k, v in hf.state_dict().items()}
    state = add_mtp_weights(state, cfg)
    path = tmp_path / "tiny_mtp.gguf"
    write_synthetic_gguf(hf_cfg, state, path, mtp=True)

    import gguf

    reader = gguf.GGUFReader(str(path))
    cfg_g = RefConfig.from_gguf(reader)
    assert cfg_g.num_hidden_layers == cfg.num_hidden_layers
    assert cfg_g.mtp_num_hidden_layers == 1
    assert cfg_g.mtp_layer_index == cfg.num_hidden_layers

    e = EagerWeights(state)
    g = GgufWeights(path, cfg_g)
    names = [
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.fc_embedding.weight",
        "mtp.fc_hidden.weight",
        "mtp.hyper_connection_mixer.hc_norm.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
    ]
    p = "mtp.layers.0"
    names += [
        f"{p}.self_attn.{n}"
        for n in ("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight")
    ]
    names += [
        f"{p}.self_attn.q_norm.weight",
        f"{p}.self_attn.k_norm.weight",
        f"{p}.self_attn.indexer.index_qk_proj.weight",
        f"{p}.self_attn.indexer.q_layernorm.weight",
        f"{p}.self_attn.indexer.k_layernorm.weight",
        f"{p}.mlp.gate.weight",
        f"{p}.mlp.shared_expert.gate_proj.weight",
        f"{p}.mlp.shared_expert.up_proj.weight",
        f"{p}.mlp.shared_expert.down_proj.weight",
        f"{p}.mlp.shared_expert_gate.weight",
    ]
    for tag in ("attn_hyper_connection", "mlp_hyper_connection"):
        names += [
            f"{p}.{tag}.hc_norm.weight",
            f"{p}.{tag}.input_mix_weight_down.weight",
            f"{p}.{tag}.input_mix_weight_up.weight",
            f"{p}.{tag}.block_inject_weight.weight",
        ]
    for name in names:
        if name.endswith(("hc_norm.weight", "q_norm.weight", "k_norm.weight",
                          "q_layernorm.weight", "k_layernorm.weight")) or name in (
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.pre_fc_norm_hidden.weight",
        ):
            a, b = e.gamma(name), g.gamma(name)
        else:
            a, b = e.get(name), g.get(name)
        assert torch.equal(a, b), name
    for expert in (0, cfg.num_experts - 1):
        a = e.expert(0, expert, name_prefix=f"{p}.mlp")
        b = g.expert(0, expert, name_prefix=f"{p}.mlp")
        assert torch.equal(a[0], b[0])
        assert torch.equal(a[1], b[1])

    torch.manual_seed(21)
    ids = torch.randint(3, cfg.vocab_size - 2, (1, 16))
    with torch.no_grad():
        logits_e, _, h_e = RefModel(cfg, e).forward_prefill(ids, return_hidden=True)
        logits_g, _, h_g = RefModel(cfg_g, g).forward_prefill(ids, return_hidden=True)
        assert (logits_e - logits_g).abs().max().item() <= 1e-5
        me = RefMtp(cfg, e)
        mg = RefMtp(cfg_g, g)
        se = me.prefill(ids, h_e)
        sg = mg.prefill(ids, h_g)
        de, _ = me.draft(se, se.last_hidden, logits_e[:, -1].argmax(dim=-1, keepdim=True))
        dg, _ = mg.draft(sg, sg.last_hidden, logits_g[:, -1].argmax(dim=-1, keepdim=True))
        assert (de - dg).abs().max().item() <= 1e-5


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_mtp_safetensors_dtypes(tmp_path, dtype):
    """The MTP uses the same safetensors loader paths as the trunk."""
    hf_cfg, hf, cfg = mtp_config(3)
    state = {k: v.detach().float() for k, v in hf.state_dict().items()}
    state = add_mtp_weights(state, cfg)
    directory = tmp_path / f"st_{dtype}"
    write_synthetic_safetensors(hf_cfg, state, directory, mtp=True, dtype=dtype)

    cfg_s = RefConfig.from_hf(directory / "config.json")
    # The loader dequantises to fp32; the reference values are the rounded ones.
    rounded = {k: v.to(dtype).float() for k, v in state.items()}
    e = EagerWeights(rounded)
    s = SafetensorsWeights(directory, cfg_s)
    for name, tensor in rounded.items():
        if not name.startswith("mtp."):
            continue
        if name.endswith(("experts.gate_up_proj", "experts.down_proj")):
            continue
        if name.endswith(("hc_norm.weight", "q_norm.weight", "k_norm.weight",
                          "q_layernorm.weight", "k_layernorm.weight",
                          "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight")):
            assert torch.equal(e.gamma(name), s.gamma(name)), name
        else:
            assert torch.equal(e.get(name), s.get(name)), name
    for expert in (0, cfg.num_experts - 1):
        a = e.expert(0, expert, name_prefix="mtp.layers.0.mlp")
        b = s.expert(0, expert, name_prefix="mtp.layers.0.mlp")
        assert torch.equal(a[0], b[0])
        assert torch.equal(a[1], b[1])

    torch.manual_seed(24)
    ids = torch.randint(3, cfg.vocab_size - 2, (1, 10))
    hidden = torch.randn(1, 10, cfg.hc_count * cfg.hidden_size) * 0.5
    with torch.no_grad():
        me = RefMtp(cfg, e)
        ms = RefMtp(cfg_s, s)
        se = me.prefill(ids, hidden)
        ss = ms.prefill(ids, hidden)
        de, _ = me.draft(se, hidden[:, -1], torch.tensor([[7]]))
        ds, _ = ms.draft(ss, hidden[:, -1], torch.tensor([[7]]))
    assert (de - ds).abs().max().item() <= 1e-5


def test_mtp_gguf_old_shared_head_names(tmp_path):
    """The 2026-09 export stores only ``nextn.shared_head_norm`` and shares
    the top-level ``output_hc_*`` as the MTP final mixer."""
    hf_cfg, hf, cfg = mtp_config(3)
    state = {k: v.detach().float() for k, v in hf.state_dict().items()}
    state = add_mtp_weights(state, cfg)
    # The old file had one mixer for both the trunk and the MTP head.
    for tail in ("hc_norm", "input_mix_weight_down", "input_mix_weight_up"):
        state[f"mtp.hyper_connection_mixer.{tail}.weight"] = state[
            f"model.hyper_connection_mixer.{tail}.weight"
        ].clone()
    path = tmp_path / "tiny_mtp_old.gguf"
    write_synthetic_gguf(hf_cfg, state, path, mtp=True, mtp_old_names=True)

    import gguf

    cfg_g = RefConfig.from_gguf(gguf.GGUFReader(str(path)))
    g = GgufWeights(path, cfg_g)
    e = EagerWeights(state)
    name = "mtp.hyper_connection_mixer.hc_norm.weight"
    assert torch.equal(g.gamma(name), e.gamma(name)), name
    for tail in ("input_mix_weight_down", "input_mix_weight_up"):
        name = f"mtp.hyper_connection_mixer.{tail}.weight"
        assert torch.equal(g.get(name), e.get(name)), name

    torch.manual_seed(22)
    ids = torch.randint(3, cfg.vocab_size - 2, (1, 12))
    hidden = torch.randn(1, 12, cfg.hc_count * cfg.hidden_size) * 0.5
    with torch.no_grad():
        me = RefMtp(cfg, e)
        mg = RefMtp(cfg_g, g)
        se = me.prefill(ids, hidden)
        sg = mg.prefill(ids, hidden)
        de, _ = me.draft(se, hidden[:, -1], torch.tensor([[7]]))
        dg, _ = mg.draft(sg, hidden[:, -1], torch.tensor([[7]]))
    assert (de - dg).abs().max().item() <= 1e-5
