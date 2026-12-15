"""Functional ops mirroring transformers/models/qwen4_exp/modeling_qwen4_exp.py.

Every function here is a line-by-line transcription of the HF 5.26 reference
(with the 5.23 behaviour noted where it differs only in code shape).  Keeping
the same op sequence - and the same dtypes - is what makes the parity tests
bit-comparable rather than merely close.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .config import RefConfig


# ---------------------------------------------------------------------------
# RMS norms
# ---------------------------------------------------------------------------
def rms_norm(x: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
    """Qwen4ExpTextRMSNorm with the effective (1 + w) gamma.

    The weight source returns ``1 + w`` already folded (HF folds it every
    forward with ``output * (1.0 + self.weight.float())``; folding it once is
    bit-identical because the addition is deterministic).
    """
    output = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
    output = output * gamma.float()
    return output.type_as(x)


def grouped_rms_norm(
    x: torch.Tensor, gamma: torch.Tensor, group_size: int, eps: float
) -> torch.Tensor:
    """Qwen4ExpTextRMSNorm(..., group_size=H) with the effective (1 + w) gamma."""
    xf = x.float()
    shaped = xf.reshape(*xf.shape[:-1], -1, group_size)
    out = shaped * torch.rsqrt(shaped.pow(2).mean(-1, keepdim=True) + eps)
    out = out.flatten(-2)
    out = out * gamma.float()
    return out.type_as(x)


def gated_rms_norm(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    activation: str = "sigmoid",
) -> torch.Tensor:
    """Qwen4ExpTextRMSNormGated: plain weight, activation applied to the gate."""
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + eps)
    hidden_states = weight * hidden_states.to(input_dtype)
    act = torch.sigmoid if activation == "sigmoid" else F.silu
    hidden_states = hidden_states * act(gate.to(torch.float32))
    return hidden_states.to(input_dtype)


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


# ---------------------------------------------------------------------------
# Causal depthwise convolutions
# ---------------------------------------------------------------------------
def causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    activation: str | None = None,
    state: torch.Tensor | None = None,
    dilation: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Depthwise causal conv over [B, C, T].

    ``weight`` is [C, K].  When ``state`` ([B, C, (K-1)*dilation]) is given the
    conv is a single step (T == 1) and the returned state is the new history.
    Otherwise the sequence starts from zero history and the returned state is
    the last (K-1)*dilation input columns (zeros when T is shorter).
    """
    b, c, t = x.shape
    k = weight.shape[-1]
    if state is not None:
        if t != 1:
            raise ValueError("stateful causal_conv1d expects a single step")
        z = torch.cat([state, x], dim=-1)
        out = F.conv1d(z, weight.unsqueeze(1), None, padding=0, groups=c, dilation=dilation)
        new_state = z[:, :, -(state.shape[-1]):] if state.shape[-1] else z[:, :, :0]
    else:
        pad = (k - 1) * dilation
        z = F.pad(x, (pad, 0))
        out = F.conv1d(z, weight.unsqueeze(1), None, padding=0, groups=c, dilation=dilation)
        keep = pad
        if keep:
            new_state = z[:, :, -keep:]
        else:
            new_state = z[:, :, :0]
    if activation is not None:
        out = torch.sigmoid(out) if activation == "sigmoid" else F.silu(out)
    return out, new_state


def ple_short_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    activation: str = "silu",
    state: torch.Tensor | None = None,
    dilation: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The PLE dilated conv (kernel 4, dilation ngram_size) with its 9-col state."""
    return causal_conv1d(x, weight, activation=activation, state=state, dilation=dilation)


# ---------------------------------------------------------------------------
# Gated delta rule
# ---------------------------------------------------------------------------
def chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Verbatim port of HF's torch_chunk_gated_delta_rule."""
    initial_dtype = query.dtype
    batch_size, sequence_length, num_k_heads, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    recurrent_state_shape = (batch_size, num_v_heads, k_head_dim, v_head_dim)
    padded_output_shape = (batch_size, num_v_heads, -1, v_head_dim)
    decay = g

    if num_k_heads != num_v_heads:
        query = query.repeat_interleave(num_v_heads // num_k_heads, dim=2)
        key = key.repeat_interleave(num_v_heads // num_k_heads, dim=2)

    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, decay)
    ]
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    scaling = query.shape[-1] ** -0.5
    query = query * scaling

    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query, key, value = (F.pad(x, (0, 0, 0, pad_size)) for x in (query, key, value))
    beta, decay = (F.pad(x, (0, pad_size)) for x in (beta, decay))

    total_sequence_length = sequence_length + pad_size
    num_chunks = total_sequence_length // chunk_size

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)

    query, key, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
        for x in (query, key, k_beta, v_beta)
    ]
    decay = decay.reshape(decay.shape[0], decay.shape[1], -1, chunk_size)

    strictly_upper_mask = torch.ones(
        chunk_size, chunk_size, dtype=torch.bool, device=query.device
    ).triu(1)

    cum_decay = decay.cumsum(dim=3)
    pairwise_decay = cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)
    pairwise_decay = pairwise_decay.masked_fill(strictly_upper_mask, float("-inf"))
    pairwise_decay = pairwise_decay.exp()

    ut_system = (k_beta @ key.transpose(-1, -2)) * pairwise_decay
    intra_chunk_attn = (query @ key.transpose(-1, -2)) * pairwise_decay
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)

    new_values = torch.linalg.solve_triangular(ut_system, v_beta, upper=False, unitriangular=True)
    k_cumdecay = torch.linalg.solve_triangular(
        ut_system, decayed_k_beta, upper=False, unitriangular=True
    )

    if initial_state is None:
        last_recurrent_state = torch.zeros(
            recurrent_state_shape, dtype=new_values.dtype, device=new_values.device
        )
    else:
        last_recurrent_state = initial_state.to(new_values)
    core_attn_out = torch.zeros_like(new_values)

    query = query * cum_decay.exp().unsqueeze(-1)
    key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]

    for i in range(num_chunks):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ last_recurrent_state
        inter_chunk_attn = query[:, :, i] @ last_recurrent_state
        core_attn_out[:, :, i] = inter_chunk_attn + intra_chunk_attn[:, :, i] @ v_new
        last_recurrent_state = (
            last_recurrent_state * chunk_decay[:, :, i]
            + key[:, :, i].transpose(-1, -2) @ v_new
        )

    last_recurrent_state = None if not output_final_state else last_recurrent_state
    core_attn_out = core_attn_out.reshape(padded_output_shape)
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).to(
        initial_dtype, memory_format=torch.contiguous_format
    )
    return core_attn_out, last_recurrent_state


def recurrent_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Verbatim port of HF's torch_recurrent_gated_delta_rule."""
    initial_dtype = query.dtype
    batch_size, sequence_length, num_k_heads, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    decay = g

    if num_k_heads != num_v_heads:
        query = query.repeat_interleave(num_v_heads // num_k_heads, dim=2)
        key = key.repeat_interleave(num_v_heads // num_k_heads, dim=2)

    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, decay)
    ]
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)

    query = query / (query.shape[-1] ** 0.5)

    if initial_state is None:
        recurrent_state_shape = (batch_size, num_v_heads, k_head_dim, v_head_dim)
        last_recurrent_state = torch.zeros(
            recurrent_state_shape, dtype=value.dtype, device=value.device
        )
    else:
        last_recurrent_state = initial_state.to(value)
    core_attn_out = torch.zeros_like(value)

    for i in range(sequence_length):
        q_t, k_t, v_t = query[:, :, i], key[:, :, i], value[:, :, i]
        decay_t = decay[:, :, i].exp()[..., None, None]
        last_recurrent_state = last_recurrent_state * decay_t
        beta_t = beta[:, :, i].unsqueeze(-1)
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)

    last_recurrent_state = None if not output_final_state else last_recurrent_state
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


# ---------------------------------------------------------------------------
# RoPE / mRoPE
# ---------------------------------------------------------------------------
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k: torch.Tensor | None = None,
    unsqueeze_dim: int = 1,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    rotary_dim = cos.shape[-1]

    q_rope, q_nope = q[..., :rotary_dim], q[..., rotary_dim:]
    q_rope = (q_rope * cos) + (rotate_half(q_rope) * sin)
    q_rotated = torch.cat([q_rope, q_nope], dim=-1)

    if k is not None:
        k_rope, k_nope = k[..., :rotary_dim], k[..., rotary_dim:]
        k_rope = (k_rope * cos) + (rotate_half(k_rope) * sin)
        k_rotated = torch.cat([k_rope, k_nope], dim=-1)
        return q_rotated, k_rotated
    return q_rotated


def rotary_cos_sin(
    positions: torch.Tensor, cfg: RefConfig, dtype: torch.dtype = torch.float32
) -> tuple[torch.Tensor, torch.Tensor]:
    """HF Qwen4ExpTextRotaryEmbedding for text (t == h == w).

    ``positions`` is [B, T] of absolute positions.  The mrope recomposition is
    implemented exactly as HF does it (sections [11, 11, 10]) even though the
    three grids are identical for text, so a future 3-D position input behaves
    the same.
    """
    dim = cfg.rotary_dim
    inv_freq = 1.0 / (
        cfg.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    )
    pos = positions[None, ...].expand(3, -1, -1)
    freqs = pos[..., None].float() * inv_freq
    cos = freqs.cos()
    sin = freqs.sin()

    def recomposition(freq: torch.Tensor) -> torch.Tensor:
        freqs_thw = freq[0]
        for d, offset in enumerate((1, 2), start=1):
            length = cfg.mrope_section[d] * 3
            idx = slice(offset, length, 3)
            freqs_thw[..., idx] = freq[d, ..., idx]
        return torch.cat((freqs_thw, freqs_thw), dim=-1)

    cos = recomposition(cos)
    sin = recomposition(sin)
    return cos.to(dtype), sin.to(dtype)


# ---------------------------------------------------------------------------
# QSA indexer selection (mirrors HF 5.26 select_compression_indices)
# ---------------------------------------------------------------------------
def select_compression_indices(
    scores: torch.Tensor,
    visible_counts: torch.Tensor,
    budget: int,
    group_size: int,
    include_tail: bool = True,
) -> torch.Tensor:
    """Select top groups (and the tail) for every query.

    Args:
        scores:   [B, T, G] group scores for every candidate group.
        visible_counts: [B, T] number of causal-visible tokens (>= 1).
        budget:   token budget (multiple of group_size).
        group_size: compress ratio.
    Returns:
        [B, T, budget + group_size - 1] indices in *token* space, -1 padded.
        The order is: the top groups in descending-score order, each expanded
        to its group_size tokens; then the unfinished tail tokens.
    """
    b, t, g = scores.shape
    complete = visible_counts // group_size  # [B, T]
    candidates = torch.arange(g, device=scores.device)
    invalid = candidates.view(1, 1, -1) >= complete.unsqueeze(-1)
    masked = scores.masked_fill(invalid, float("-inf"))

    group_budget = budget // group_size
    k = min(group_budget, g)
    _, groups = torch.topk(masked, k, dim=-1)
    top_scores = torch.gather(masked, -1, groups)
    groups = groups.masked_fill(top_scores == float("-inf"), -1)

    offsets = torch.arange(group_size, device=scores.device)
    indices = (groups.unsqueeze(-1) * group_size + offsets.view(1, 1, 1, -1)).flatten(-2)
    indices = indices.clamp_min(-1)
    if indices.shape[-1] < budget:
        indices = F.pad(indices, (0, budget - indices.shape[-1]), value=-1)

    if include_tail:
        base = complete * group_size
        tail = base.unsqueeze(-1) + offsets[:-1].view(1, 1, -1)
        tail = tail.masked_fill(tail >= visible_counts.unsqueeze(-1), -1)
        indices = torch.cat((indices, tail), dim=-1)
    return indices


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------
def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor,
    scaling: float,
    num_key_value_groups: int,
) -> torch.Tensor:
    key_states = repeat_kv(key, num_key_value_groups)
    value_states = repeat_kv(value, num_key_value_groups)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    attn_weights = attn_weights + attn_mask
    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_output = torch.matmul(attn_weights, value_states)
    return attn_output.transpose(1, 2).contiguous()


# ---------------------------------------------------------------------------
# Hyper-connection pieces
# ---------------------------------------------------------------------------
def hc_pre(
    hyper_input: torch.Tensor,
    gamma_norm: torch.Tensor,
    weight_down: torch.Tensor,
    weight_up: torch.Tensor,
    weight_inject: torch.Tensor | None,
    hc_count: int,
    hidden_size: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Qwen4ExpTextGatedResidual.forward (the 'mix' half)."""
    hyper_input_normed = grouped_rms_norm(hyper_input, gamma_norm, hidden_size, eps)

    down = F.linear(hyper_input_normed, weight_down)
    mix_weight = F.silu(down / hc_count)
    mix_weight = torch.sigmoid(F.linear(mix_weight, weight_up))
    mix_weight = mix_weight.unflatten(-1, (hc_count, hidden_size))
    mixed = (mix_weight * hyper_input_normed.unflatten(-1, (hc_count, hidden_size))).mean(dim=-2)

    injection = None
    if weight_inject is not None:
        injection = 2 * torch.sigmoid(F.linear(hyper_input_normed, weight_inject) / hc_count)
    return mixed, injection


def hc_post(
    hyper_input: torch.Tensor, block_out: torch.Tensor, injection: torch.Tensor
) -> torch.Tensor:
    injection = block_out.unsqueeze(-2) * injection.unsqueeze(-1)
    return hyper_input + injection.flatten(-2)


# ---------------------------------------------------------------------------
# MoE
# ---------------------------------------------------------------------------
def moe_forward(
    x: torch.Tensor,
    router_weight: torch.Tensor,
    shared_gate_weight: torch.Tensor,
    shared_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    num_experts: int,
    top_k: int,
    norm_topk_prob: bool,
    hidden_act: str,
    expert_fn,
) -> tuple[torch.Tensor, dict]:
    """Qwen4ExpTextSparseMoeBlock, including HF's exact expert iteration order.

    ``expert_fn(e)`` must return ``(gate_up [2F,H], down [H,F])`` for expert e.
    Returns the block output and a dict of intermediates (router logits etc.).
    """
    batch_size, sequence_length, hidden_dim = x.shape
    xr = x.view(-1, hidden_dim)

    gate_w, up_w, down_w = shared_weights
    shared_out = F.linear(
        F.silu(F.linear(xr, gate_w)) * F.linear(xr, up_w), down_w
    )

    router_logits = F.linear(xr, router_weight)
    router_probs = F.softmax(router_logits, dtype=torch.float, dim=-1)
    router_top_value, router_indices = torch.topk(router_probs, top_k, dim=-1)
    if norm_topk_prob:
        router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True)
    router_top_value = router_top_value.to(router_logits.dtype)

    final_hidden_states = torch.zeros_like(xr)
    expert_outputs = {}
    within_no_grad = torch.no_grad()
    with within_no_grad:
        expert_mask = F.one_hot(router_indices, num_classes=num_experts + 1)
        expert_mask = expert_mask.permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

    act = torch.sigmoid if hidden_act == "sigmoid" else F.silu
    for expert_idx in expert_hit:
        expert_idx = int(expert_idx[0])
        if expert_idx == num_experts:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
        current_state = xr[token_idx]
        gate_up, down = expert_fn(expert_idx)
        gate, up = F.linear(current_state, gate_up).chunk(2, dim=-1)
        current = act(gate) * up
        current = F.linear(current, down)
        current = current * router_top_value[token_idx, top_k_pos, None]
        expert_outputs[expert_idx] = current
        final_hidden_states.index_add_(0, token_idx, current.to(final_hidden_states.dtype))

    shared_gate = torch.sigmoid(F.linear(xr, shared_gate_weight))
    final_hidden_states = final_hidden_states + shared_gate * shared_out
    info = {
        "router_logits": router_logits,
        "router_probs": router_probs,
        "router_top_value": router_top_value,
        "router_indices": router_indices,
        "shared_gate": shared_gate,
        "shared_out": shared_out,
        "expert_outputs": expert_outputs,
    }
    return final_hidden_states.view(batch_size, sequence_length, hidden_dim), info


# ---------------------------------------------------------------------------
# PLE n-gram hashing
# ---------------------------------------------------------------------------
def shift_right_ignore_eos(
    token_ids: torch.Tensor, shift: int, eos_token_id: int
) -> torch.Tensor:
    """HF Qwen4ExpTextNGramEmbedding._shift_right_ignore_eos."""
    if shift == 0:
        return token_ids
    batch_size, seq_len = token_ids.shape
    positions = torch.arange(seq_len, device=token_ids.device, dtype=torch.long)
    eos_positions = torch.where(token_ids == eos_token_id, positions, -1)
    previous_eos_inclusive = torch.cummax(eos_positions, dim=1).values
    previous_eos = torch.cat(
        [eos_positions.new_full((batch_size, 1), -1), previous_eos_inclusive[:, :-1]], dim=1
    )
    segment_start = previous_eos + 1
    position_in_segment = positions.unsqueeze(0) - segment_start
    source_positions = positions - shift
    gather_positions = source_positions.clamp_min(0).unsqueeze(0).expand(batch_size, -1)
    shifted = token_ids.gather(dim=1, index=gather_positions)
    valid = (position_in_segment >= shift) & (source_positions.unsqueeze(0) >= 0)
    return torch.where(valid, shifted, token_ids.new_full((), eos_token_id))


def ngram_row_ids(
    input_ids: torch.Tensor,
    previous_context: torch.Tensor,
    cfg: RefConfig,
) -> torch.Tensor:
    """HF Qwen4ExpTextNGramEmbedding.forward up to the embedding gather."""
    eos = cfg.eos_token
    if eos is None:
        raise ValueError("PLE requires eos_token_id")
    input_ids = input_ids.long()
    token_history = torch.cat([previous_context.long(), input_ids], dim=-1)
    shifted = [
        shift_right_ignore_eos(token_history, shift, eos) for shift in range(cfg.ngram_size)
    ]

    multipliers = torch.tensor(cfg.ngram_layer_multipliers, dtype=torch.long)
    sizes = torch.tensor(cfg.ngram_head_vocab_sizes, dtype=torch.long)
    offsets = torch.tensor(cfg.ngram_head_offsets, dtype=torch.long)

    blocks = []
    for ngram in range(2, cfg.ngram_size + 1):
        start = (ngram - 2) * cfg.heads_per_ngram
        end = start + cfg.heads_per_ngram
        mixed = shifted[0] * multipliers[0]
        for position in range(1, ngram):
            mixed = torch.bitwise_xor(mixed, shifted[position] * multipliers[position])
        ids = torch.remainder(mixed.unsqueeze(-1), sizes[start:end].view(1, 1, -1))
        blocks.append(ids + offsets[start:end].view(1, 1, -1))

    return torch.cat(blocks, dim=-1)[:, -input_ids.shape[1] :]


def ple_layer(
    hidden_states: torch.Tensor,
    rows: torch.Tensor,
    key_proj: torch.Tensor,
    value_proj: torch.Tensor,
    gamma_key: torch.Tensor,
    gamma_query: torch.Tensor,
    gamma_conv: torch.Tensor,
    conv_w: torch.Tensor,
    cfg: RefConfig,
    conv_state: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Qwen4ExpTextPLELayer.forward."""
    key_norm, query_norm, conv_norm = gamma_key, gamma_query, gamma_conv

    embeddings = rows
    key_normed = grouped_rms_norm(F.linear(embeddings, key_proj), key_norm, cfg.hidden_size, cfg.rms_norm_eps)
    key_normed = key_normed.unflatten(-1, (cfg.hc_count, cfg.hidden_size))
    value = F.linear(embeddings, value_proj)
    query_normed = grouped_rms_norm(hidden_states, query_norm, cfg.hidden_size, cfg.rms_norm_eps)
    query_normed = query_normed.unflatten(-1, (cfg.hc_count, cfg.hidden_size))

    gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(cfg.hidden_size)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)
    gated_value_normed = grouped_rms_norm(
        gated_value.flatten(-2), conv_norm, cfg.hidden_size, cfg.rms_norm_eps
    )
    gated_value = gated_value.flatten(-2)

    conv_out, new_state = ple_short_conv(
        gated_value_normed.transpose(1, 2),
        conv_w,
        activation="silu",
        state=conv_state,
        dilation=cfg.ngram_size,
    )
    conv_out = conv_out.transpose(1, 2)
    info = {"gate": gate, "gated_value": gated_value, "conv_out": conv_out}
    return gated_value + conv_out, new_state, info
