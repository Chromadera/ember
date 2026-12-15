"""CPU fp32 PyTorch reference oracle for DFlash2 (block-diffusion speculative drafter).

Implements the exact SGLang ``dflash.py`` (c19e9c7d) math documented in
``docs/DFLASH2_PLAN.md`` §4:
  - Target hidden-state projection: ``fc`` + ``hidden_norm`` (plain w, no +1)
  - Per-layer context KV ring materialization: ``k_proj`` -> ``k_norm`` -> NeoX RoPE, ``v_proj``
  - ``DFlashGroupedConv`` (causal K_conv=2 grouped dynamic depthwise conv, prepare/finish)
  - ``DFlashAttention`` (GQA, sliding_window, runtime ``is_causal``, QK-Norm plain w, full NeoX RoPE)
  - SwiGLU MLP + final ``norm`` (plain w)
  - ``CandidateSelector`` (top-K unary logits + hidden_projection + bilinear [B-1, K, K] lattice
    + greedy/stochastic path walk with exact sparse proposal distribution)

Can also be invoked directly as a CLI oracle by ``tests/hip/test_dflash2_kernels.cpp``:
    python3 -I ref/ember_ref/dflash2.py --run-case <input.bin> <output.bin>
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


@dataclasses.dataclass
class DFlash2Config:
    num_hidden_layers: int = 5
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 128
    vocab_size: int = 248320
    rms_norm_eps: float = 1e-6
    sliding_window: int = 2048
    is_causal: bool = True
    rope_theta: float = 10000000.0
    partial_rotary_factor: float = 1.0
    block_size: int = 8
    mask_token_id: int = 248077
    target_layer_ids: Tuple[int, ...] = (19, 23, 27, 31, 35)
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16
    output_multiplier: float = 1.0
    final_logit_softcapping: float = 0.0

    @property
    def q_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def num_conv_groups(self) -> int:
        return self.hidden_size // self.conv_group_size

    @property
    def rope_dims(self) -> int:
        return int(round(self.head_dim * self.partial_rotary_factor))


# ---------------------------------------------------------------------------
# Primitive ops (fp32, plain w RMSNorm, full-dim NeoX RoPE)
# ---------------------------------------------------------------------------
def rmsnorm_plain(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm with plain ``w`` (NO +1; DFlash2 uses use_gemma_norm=False)."""
    xf = x.to(torch.float32)
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    return xf * torch.rsqrt(var + eps) * weight.to(torch.float32)


def apply_neox_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    rope_theta: float,
    rope_dims: Optional[int] = None,
) -> torch.Tensor:
    """Apply NeoX split-half RoPE to ``x`` of shape ``[T, heads, hd]``."""
    xf = x.to(torch.float32)
    T, _, hd = xf.shape
    rdim = hd if rope_dims is None else rope_dims
    half = rdim // 2

    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, half, dtype=torch.float64) * 2.0 / float(rdim))
    )
    pos = positions.to(torch.float64).reshape(T, 1)
    freqs = (pos * inv_freq.reshape(1, half)).to(torch.float32)
    cos = torch.cos(freqs).unsqueeze(1)  # [T, 1, half]
    sin = torch.sin(freqs).unsqueeze(1)  # [T, 1, half]

    x0 = xf[..., :half]
    x1 = xf[..., half:rdim]
    y0 = x0 * cos - x1 * sin
    y1 = x1 * cos + x0 * sin
    if rdim < hd:
        return torch.cat([y0, y1, xf[..., rdim:]], dim=-1)
    return torch.cat([y0, y1], dim=-1)


def grouped_conv_project_deltas(
    u: torch.Tensor,
    w_kp: torch.Tensor,
    k_conv: int,
    num_groups: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Project dynamic conv deltas from pre-sublayer normed input ``u`` [B, H].

    Returns ``(delta_in, delta_out)``, each of shape ``[B, K_conv, num_groups]``.
    """
    B = u.shape[0]
    proj = F.linear(u.to(torch.float32), w_kp.to(torch.float32))  # [B, 2*K_conv*N_g]
    delta = proj.reshape(B, 2, k_conv, num_groups)
    return delta[:, 0, :, :], delta[:, 1, :, :]


def grouped_conv_apply(
    x: torch.Tensor,
    base_kernel_side: torch.Tensor,
    delta_side: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Causal grouped dynamic depthwise conv over one block ``x`` [B, H].

    ``base_kernel_side``: ``[K_conv, H]``
    ``delta_side``: ``[B, K_conv, N_g]``
    Zero-padded at block boundary (``t < tau``).
    """
    xf = x.to(torch.float32)
    B, H = xf.shape
    k_conv = base_kernel_side.shape[0]
    delta_expanded = delta_side.to(torch.float32).repeat_interleave(group_size, dim=-1)  # [B, K, H]
    kernel = base_kernel_side.to(torch.float32).unsqueeze(0) + delta_expanded  # [B, K, H]

    out = torch.zeros_like(xf)
    for t in range(B):
        acc = torch.zeros(H, dtype=torch.float32)
        for tau in range(min(t + 1, k_conv)):
            acc = acc + kernel[t, tau] * xf[t - tau]
        out[t] = acc
    return out


# ---------------------------------------------------------------------------
# Draft KV ring buffer & sliding-window GQA attention
# ---------------------------------------------------------------------------
class DraftKVRing:
    """Bounded sliding-window BF16 KV ring buffer for all ``L_d`` draft layers."""

    def __init__(self, cfg: DFlash2Config):
        self.cfg = cfg
        self.k = [
            torch.zeros(cfg.sliding_window, cfg.num_key_value_heads, cfg.head_dim, dtype=torch.bfloat16)
            for _ in range(cfg.num_hidden_layers)
        ]
        self.v = [
            torch.zeros(cfg.sliding_window, cfg.num_key_value_heads, cfg.head_dim, dtype=torch.bfloat16)
            for _ in range(cfg.num_hidden_layers)
        ]
        self.kv_len: int = 0
        self.kv_pos: int = 0

    def append_layer(self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor, start_pos: int) -> None:
        """Write ``c`` context entries at ring slots ``(start_pos + t) % W_sw`` as BF16."""
        W = self.cfg.sliding_window
        c = k_new.shape[0]
        k_bf16 = k_new.to(torch.bfloat16)
        v_bf16 = v_new.to(torch.bfloat16)
        for t in range(c):
            slot = (start_pos + t) % W
            self.k[layer_idx][slot] = k_bf16[t]
            self.v[layer_idx][slot] = v_bf16[t]

    def advance(self, c: int) -> None:
        self.kv_pos += c
        self.kv_len = min(self.kv_len + c, self.cfg.sliding_window)


def sliding_window_attention(
    q_noise: torch.Tensor,      # [B, n_q, hd] fp32
    k_noise: torch.Tensor,      # [B, n_kv, hd] fp32
    v_noise: torch.Tensor,      # [B, n_kv, hd] fp32
    k_ctx_ring: torch.Tensor,   # [W_sw, n_kv, hd] bf16 or fp32
    v_ctx_ring: torch.Tensor,   # [W_sw, n_kv, hd] bf16 or fp32
    kv_len: int,
    kv_pos: int,
    sliding_window: int,
    is_causal: bool,
) -> torch.Tensor:
    """Exact sliding-window GQA attention over ``[K_ctx_ring, K_noise]``.

    Context keys cover absolute positions ``[kv_pos - kv_len .. kv_pos - 1]`` stored at
    ring index ``k_pos % sliding_window``.
    Query ``t`` is at position ``pos_q = kv_pos + t`` and attends to:
      - context key ``k_pos`` iff ``pos_q - k_pos < sliding_window``
      - noise key ``j`` iff ``j <= t`` (when ``is_causal``) else all ``j in [0..B-1]``.
    """
    B, n_q, hd = q_noise.shape
    n_kv = k_noise.shape[1]
    gqa_ratio = n_q // n_kv
    scale = 1.0 / math.sqrt(float(hd))

    qf = q_noise.to(torch.float32)
    kn = k_noise.to(torch.float32)
    vn = v_noise.to(torch.float32)
    k_ring = k_ctx_ring.to(torch.float32)
    v_ring = v_ctx_ring.to(torch.float32)

    out = torch.zeros((B, n_q, hd), dtype=torch.float32)
    ctx_start = kv_pos - kv_len

    for t in range(B):
        pos_q = kv_pos + t
        # Context keys visible to query t: pos_q - k_pos < sliding_window => k_pos > pos_q - sliding_window
        vis_ctx_start = max(ctx_start, pos_q - sliding_window + 1)
        vis_ctx_positions = list(range(vis_ctx_start, kv_pos))
        vis_noise_len = (t + 1) if is_causal else B

        for hq in range(n_q):
            hkv = hq // gqa_ratio
            q_vec = qf[t, hq]  # [hd]
            scores: List[float] = []
            vals: List[torch.Tensor] = []

            for k_pos in vis_ctx_positions:
                slot = k_pos % sliding_window
                scores.append(float(torch.dot(q_vec, k_ring[slot, hkv])) * scale)
                vals.append(v_ring[slot, hkv])
            for j in range(vis_noise_len):
                scores.append(float(torch.dot(q_vec, kn[j, hkv])) * scale)
                vals.append(vn[j, hkv])

            st = torch.tensor(scores, dtype=torch.float32)
            probs = torch.softmax(st, dim=0)
            v_stack = torch.stack(vals, dim=0)  # [N_vis, hd]
            out[t, hq] = torch.matmul(probs, v_stack)

    return out


# ---------------------------------------------------------------------------
# Full DFlash2 Draft Model Forward
# ---------------------------------------------------------------------------
def project_target_hidden(
    tapped_features: torch.Tensor,  # [c, T_tap * H]
    fc_weight: torch.Tensor,        # [H, T_tap * H]
    hidden_norm_weight: torch.Tensor,  # [H]
    eps: float,
) -> torch.Tensor:
    proj = F.linear(tapped_features.to(torch.float32), fc_weight.to(torch.float32))
    return rmsnorm_plain(proj, hidden_norm_weight, eps)


def materialize_context_kv(
    cfg: DFlash2Config,
    weights: Dict[str, torch.Tensor],
    ring: DraftKVRing,
    tapped_features: torch.Tensor,  # [c, T_tap * H]
    start_pos: int,
    rope_delta: int = 0,
) -> None:
    c = tapped_features.shape[0]
    if c == 0:
        return
    ctx = project_target_hidden(
        tapped_features, weights["fc.weight"], weights["hidden_norm.weight"], cfg.rms_norm_eps
    )
    positions = torch.arange(start_pos + rope_delta, start_pos + rope_delta + c, dtype=torch.int64)
    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}."
        k = F.linear(ctx, weights[p + "self_attn.k_proj.weight"].to(torch.float32))
        k = k.reshape(c, cfg.num_key_value_heads, cfg.head_dim)
        k = rmsnorm_plain(k, weights[p + "self_attn.k_norm.weight"], cfg.rms_norm_eps)
        k = apply_neox_rope(k, positions, cfg.rope_theta, cfg.rope_dims)

        v = F.linear(ctx, weights[p + "self_attn.v_proj.weight"].to(torch.float32))
        v = v.reshape(c, cfg.num_key_value_heads, cfg.head_dim)
        ring.append_layer(i, k, v, start_pos)
    ring.advance(c)


def dflash2_forward_hidden(
    cfg: DFlash2Config,
    weights: Dict[str, torch.Tensor],
    ring: DraftKVRing,
    block_embeds: torch.Tensor,  # [B, H] fp32
    rope_delta: int = 0,
) -> torch.Tensor:
    """Run all ``L_d`` draft layers + final ``norm`` on ``block_embeds`` [B, H].

    Returns ``H_draft`` of shape ``[B, H]`` fp32.
    """
    B = block_embeds.shape[0]
    R = block_embeds.to(torch.float32).clone()
    positions = torch.arange(
        ring.kv_pos + rope_delta, ring.kv_pos + rope_delta + B, dtype=torch.int64
    )

    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}."
        # 1. Pre-attention norm + attention_conv.prepare
        u = rmsnorm_plain(R, weights[p + "input_layernorm.weight"], cfg.rms_norm_eps)
        delta_in, delta_out = grouped_conv_project_deltas(
            u,
            weights[p + "attention_conv.kernel_projection.weight"],
            cfg.conv_kernel_size,
            cfg.num_conv_groups,
        )
        u_conv = grouped_conv_apply(
            u, weights[p + "attention_conv.base_kernel"][0], delta_in, cfg.conv_group_size
        )

        # 2. Q/K/V projections + QK-Norm + NeoX RoPE
        q = F.linear(u_conv, weights[p + "self_attn.q_proj.weight"].to(torch.float32))
        q = q.reshape(B, cfg.num_attention_heads, cfg.head_dim)
        q = rmsnorm_plain(q, weights[p + "self_attn.q_norm.weight"], cfg.rms_norm_eps)
        q = apply_neox_rope(q, positions, cfg.rope_theta, cfg.rope_dims)

        k = F.linear(u_conv, weights[p + "self_attn.k_proj.weight"].to(torch.float32))
        k = k.reshape(B, cfg.num_key_value_heads, cfg.head_dim)
        k = rmsnorm_plain(k, weights[p + "self_attn.k_norm.weight"], cfg.rms_norm_eps)
        k = apply_neox_rope(k, positions, cfg.rope_theta, cfg.rope_dims)

        v = F.linear(u_conv, weights[p + "self_attn.v_proj.weight"].to(torch.float32))
        v = v.reshape(B, cfg.num_key_value_heads, cfg.head_dim)

        # 3. Sliding-window attention + o_proj
        attn_out = sliding_window_attention(
            q, k, v,
            ring.k[i], ring.v[i],
            ring.kv_len, ring.kv_pos,
            cfg.sliding_window, cfg.is_causal,
        ).reshape(B, cfg.q_dim)
        y_attn = F.linear(attn_out, weights[p + "self_attn.o_proj.weight"].to(torch.float32))

        # 4. attention_conv.finish + residual
        y_attn_conv = grouped_conv_apply(
            y_attn, weights[p + "attention_conv.base_kernel"][1], delta_out, cfg.conv_group_size
        )
        R = R + y_attn_conv

        # 5. Post-attention norm + mlp_conv.prepare + SwiGLU MLP + mlp_conv.finish + residual
        u_mlp = rmsnorm_plain(R, weights[p + "post_attention_layernorm.weight"], cfg.rms_norm_eps)
        m_din, m_dout = grouped_conv_project_deltas(
            u_mlp,
            weights[p + "mlp_conv.kernel_projection.weight"],
            cfg.conv_kernel_size,
            cfg.num_conv_groups,
        )
        u_mlp_conv = grouped_conv_apply(
            u_mlp, weights[p + "mlp_conv.base_kernel"][0], m_din, cfg.conv_group_size
        )

        gate = F.linear(u_mlp_conv, weights[p + "mlp.gate_proj.weight"].to(torch.float32))
        up = F.linear(u_mlp_conv, weights[p + "mlp.up_proj.weight"].to(torch.float32))
        y_mlp = F.linear(F.silu(gate) * up, weights[p + "mlp.down_proj.weight"].to(torch.float32))

        y_mlp_conv = grouped_conv_apply(
            y_mlp, weights[p + "mlp_conv.base_kernel"][1], m_dout, cfg.conv_group_size
        )
        R = R + y_mlp_conv

    return rmsnorm_plain(R, weights["norm.weight"], cfg.rms_norm_eps)


# ---------------------------------------------------------------------------
# CandidateSelector (Top-K + Bilinear Lattice + Path Walk)
# ---------------------------------------------------------------------------
def topk_lowest_index_tiebreak(
    logits: torch.Tensor, k: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic top-K over ``[M, V]`` fp32 logits with lowest-index tie-break."""
    M, V = logits.shape
    arr = logits.to(torch.float32).cpu().numpy()
    out_ids = np.zeros((M, k), dtype=np.int32)
    out_vals = np.zeros((M, k), dtype=np.float32)
    for m in range(M):
        row = arr[m]
        # Lexicographic sort: (-value, index)
        order = sorted(range(V), key=lambda idx: (-float(row[idx]), idx))[:k]
        out_ids[m] = order
        out_vals[m] = [row[idx] for idx in order]
    return torch.from_numpy(out_ids), torch.from_numpy(out_vals)


def candidate_selector_lattice(
    pred_cb: torch.Tensor,       # [V, R]
    succ_cb: torch.Tensor,       # [V, R]
    z: torch.Tensor,             # [E, R]
    cand_ids: torch.Tensor,      # [E, K] int32/int64
    unary_logits: torch.Tensor,  # [E, K] fp32
    anchor_token: int,
) -> torch.Tensor:
    """Compute the ``[E, K, K]`` bilinear transition score lattice in fp32."""
    E, K = cand_ids.shape
    A = pred_cb.to(torch.float32)
    B_cb = succ_cb.to(torch.float32)
    zf = z.to(torch.float32)
    uf = unary_logits.to(torch.float32)

    lattice = torch.zeros((E, K, K), dtype=torch.float32)
    for e in range(E):
        succ_vecs = B_cb[cand_ids[e].long()]  # [K, R]
        if e == 0:
            pz = A[anchor_token] * zf[0]  # [R]
            lattice[0, 0, :] = uf[0] + torch.matmul(succ_vecs, pz)
        else:
            prev_vecs = A[cand_ids[e - 1].long()]  # [K, R]
            pz = prev_vecs * zf[e].unsqueeze(0)    # [K, R]
            lattice[e] = uf[e].unsqueeze(0) + torch.matmul(pz, succ_vecs.transpose(0, 1))
    return lattice


def candidate_selector_walk_greedy(
    lattice: torch.Tensor, cand_ids: torch.Tensor
) -> List[int]:
    """Greedy path walk over ``[E, K, K]`` lattice (strict ``>`` lowest-index tie-break)."""
    E, K = cand_ids.shape
    tokens: List[int] = []
    prev_idx = 0
    for e in range(E):
        row = lattice[e, 0 if e == 0 else prev_idx]
        best_c = 0
        best_v = float(row[0])
        for c in range(1, K):
            v = float(row[c])
            if v > best_v:
                best_v = v
                best_c = c
        prev_idx = best_c
        tokens.append(int(cand_ids[e, best_c]))
    return tokens


# ---------------------------------------------------------------------------
# CLI oracle helper for C++ GPU parity tests
# ---------------------------------------------------------------------------
def _run_forward_case(case_json_path: str, out_npz_path: str) -> None:
    """Load a binary test case written by C++ and emit fp32 oracle tensors."""
    with open(case_json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    cfg = DFlash2Config(
        num_hidden_layers=meta["num_hidden_layers"],
        hidden_size=meta["hidden_size"],
        intermediate_size=meta["intermediate_size"],
        num_attention_heads=meta["num_attention_heads"],
        num_key_value_heads=meta["num_key_value_heads"],
        head_dim=meta["head_dim"],
        vocab_size=meta["vocab_size"],
        rms_norm_eps=meta["rms_norm_eps"],
        sliding_window=meta["sliding_window"],
        is_causal=meta["is_causal"],
        rope_theta=meta["rope_theta"],
        partial_rotary_factor=meta.get("partial_rotary_factor", 1.0),
        block_size=meta["block_size"],
        mask_token_id=meta["mask_token_id"],
        target_layer_ids=tuple(meta["target_layer_ids"]),
        conv_kernel_size=meta["conv_kernel_size"],
        conv_group_size=meta["conv_group_size"],
        selector_rank=meta["selector_rank"],
        selector_top_k=meta["selector_top_k"],
    )

    bin_data = np.fromfile(meta["weights_bin"], dtype=np.float32)
    weights: Dict[str, torch.Tensor] = {}
    for name, info in meta["tensors"].items():
        off = info["offset_f32"]
        shape = tuple(info["shape"])
        numel = 1
        for d in shape:
            numel *= d
        weights[name] = torch.from_numpy(bin_data[off : off + numel].reshape(shape).copy())

    ring = DraftKVRing(cfg)
    ctx_off = meta["ctx_tapped"]["offset_f32"]
    ctx_shape = tuple(meta["ctx_tapped"]["shape"])
    ctx_numel = ctx_shape[0] * ctx_shape[1]
    ctx_tapped = torch.from_numpy(bin_data[ctx_off : ctx_off + ctx_numel].reshape(ctx_shape).copy())
    materialize_context_kv(cfg, weights, ring, ctx_tapped, start_pos=0)

    emb_off = meta["block_embeds"]["offset_f32"]
    emb_shape = tuple(meta["block_embeds"]["shape"])
    emb_numel = emb_shape[0] * emb_shape[1]
    block_embeds = torch.from_numpy(bin_data[emb_off : emb_off + emb_numel].reshape(emb_shape).copy())

    h_draft = dflash2_forward_hidden(cfg, weights, ring, block_embeds)
    h_draft.contiguous().numpy().astype(np.float32).tofile(out_npz_path)


def main() -> None:
    ap = argparse.ArgumentParser(description="DFlash2 fp32 Python reference oracle")
    ap.add_argument("--forward-case", nargs=2, metavar=("CASE_JSON", "OUT_F32_BIN"))
    args = ap.parse_args()
    if args.forward_case:
        _run_forward_case(args.forward_case[0], args.forward_case[1])


if __name__ == "__main__":
    main()
