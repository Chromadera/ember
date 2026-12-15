#!/usr/bin/env python3
"""Generate QSA parity test vectors from ref/ember_ref/ops.py.

Usage:
    PYTHONPATH=ref python3 -I tests/hip/gen_qsa_vectors.py --out build-qsa/vectors

Generates binary files in <out>/:
  - qsa_<shape>.bin:
      Header + norm weights + prefix sequence (k, v, idx up to max_ctx) +
      test cases for ctx in {1001, 6001} x M in {1, 4, 16}:
        * ctx = 1001 (below 2051 dense/sparse boundary, pos % 4 == 1)
        * ctx = 6001 (above 2051 dense/sparse boundary, pos % 4 == 1)
      Each case stores qg, k, v, idx for M tokens, plus reference indexer
      scores, selected block set, and attention*sigmoid(gate) output.
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_REF_DIR = Path(__file__).resolve().parents[2] / "ref"
if str(_REF_DIR) not in sys.path:
    sys.path.insert(0, str(_REF_DIR))

from ember_ref import ops
from ember_ref.config import RefConfig


MAGIC = b"EQSA"
VERSION = 1


def make_ref_cfg(nh: int, nkv: int) -> RefConfig:
    return RefConfig(
        vocab_size=1024,
        hidden_size=nh * 128,
        num_hidden_layers=4,
        num_attention_heads=nh,
        num_key_value_heads=nkv,
        head_dim=256,
        rms_norm_eps=1e-6,
        rope_theta=10_000_000.0,
        partial_rotary_factor=0.25,
        mrope_section=[11, 11, 10],
        mrope_interleaved=True,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        ngram_vocab_size_base=1024,
        make_ngram_vocab_size_divisible_by=128,
        ple_layer_ids=[],
        eos_token_id=1,
    )


def verify_1d_rope_equals_mrope(cfg: RefConfig) -> None:
    """Verify text-only 1-D RoPE equals mRoPE-interleaved with t = h = w."""
    pos = torch.tensor([[0, 1, 7, 1001, 6001, 32767]], dtype=torch.long)
    cos_m, sin_m = ops.rotary_cos_sin(pos, cfg, dtype=torch.float32)

    dim = cfg.rotary_dim
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    freqs = pos.float().unsqueeze(-1) * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    cos_1d = emb.cos()
    sin_1d = emb.sin()

    assert torch.equal(cos_m, cos_1d), f"cos mismatch: max {(cos_m - cos_1d).abs().max()}"
    assert torch.equal(sin_m, sin_1d), f"sin mismatch: max {(sin_m - sin_1d).abs().max()}"


def compute_qsa_case(
    cfg: RefConfig,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    idx_q_norm_w: torch.Tensor,
    idx_k_norm_w: torch.Tensor,
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    idx_seq: torch.Tensor,
    qg_q: torch.Tensor,
    ctx: int,
    M: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run ops.py QSA on prefix [0..ctx-1] + query [ctx..ctx+M-1]."""
    nh = cfg.num_attention_heads
    nkv = cfg.num_key_value_heads
    hd = cfg.head_dim
    idx_h = cfg.indexer_n_heads
    idx_d = cfg.indexer_head_dim
    bs = cfg.indexer_compress_ratio
    budget = cfg.indexer_budget
    eps = cfg.rms_norm_eps

    total_t = ctx + M
    k_all = k_seq[:total_t].view(1, total_t, nkv, hd)
    v_all = v_seq[:total_t].view(1, total_t, nkv, hd)
    idx_all = idx_seq[:total_t]

    qg_v = qg_q.view(1, M, nh, 2 * hd)
    q_cur, gate_cur = torch.chunk(qg_v, 2, dim=-1)

    q_normed = ops.rms_norm(q_cur, q_norm_w, eps)
    k_normed = ops.rms_norm(k_all, k_norm_w, eps)

    pos_all = torch.arange(total_t, dtype=torch.long).unsqueeze(0)
    cos_all, sin_all = ops.rotary_cos_sin(pos_all, cfg, dtype=torch.float32)
    q_rot = ops.apply_rotary_pos_emb(q_normed, cos_all[:, ctx:total_t], sin_all[:, ctx:total_t], unsqueeze_dim=2)
    k_rot = ops.apply_rotary_pos_emb(k_normed, cos_all, sin_all, unsqueeze_dim=2)

    # Simulate bf16 KV storage as the engine's bf16 KV reference
    k_kv = k_rot.bfloat16().float()
    v_kv = v_all.bfloat16().float()

    # Indexer
    q_idx = idx_all[ctx:total_t, : idx_h * idx_d].view(1, M, idx_h, idx_d)
    q_idx_normed = ops.rms_norm(q_idx, idx_q_norm_w, eps)
    q_idx_rot = ops.apply_rotary_pos_emb(q_idx_normed, cos_all[:, ctx:total_t], sin_all[:, ctx:total_t], unsqueeze_dim=2)
    q_idx_bf16 = q_idx_rot.bfloat16().float()

    n_blk_max = total_t // bs
    k_raw_bf16 = idx_all[:, idx_h * idx_d :].bfloat16().float()
    if n_blk_max > 0:
        # Mean in fp32, cast to stored dtype (bf16), then k_norm + RoPE at block start, stored bf16
        mean_raw = k_raw_bf16[: n_blk_max * bs].view(n_blk_max, bs, idx_d).mean(dim=1).bfloat16().float()
        k_blk_norm = ops.rms_norm(mean_raw, idx_k_norm_w, eps).view(1, n_blk_max, 1, idx_d)
        blk_pos = torch.arange(0, n_blk_max * bs, bs, dtype=torch.long).unsqueeze(0)
        cos_b, sin_b = ops.rotary_cos_sin(blk_pos, cfg, dtype=torch.float32)
        k_blk_rot = ops.apply_rotary_pos_emb(k_blk_norm, cos_b, sin_b, unsqueeze_dim=2).squeeze(2)
        k_blk_bf16 = k_blk_rot.bfloat16().float()  # [1, n_blk_max, idx_d]

        # Scores: [M, n_blk_max]
        dots = torch.einsum("mhd,bd->mhb", q_idx_bf16[0], k_blk_bf16[0])
        scores = F.relu(dots).sum(dim=1) / math.sqrt(idx_d)
    else:
        scores = torch.empty((M, 0), dtype=torch.float32)

    visible = torch.arange(ctx + 1, total_t + 1, dtype=torch.long).unsqueeze(0)
    sel_tokens = ops.select_compression_indices(
        scores.unsqueeze(0), visible, budget=budget, group_size=bs, include_tail=True
    )[0]  # [M, budget + 3]

    # Build sparse attention mask using ops.eager_attention
    # Shape: [1, 1, M, total_t]
    attn_mask = torch.full((1, 1, M, total_t), torch.finfo(torch.float32).min, dtype=torch.float32)
    sel_blocks_list = []
    block_budget = budget // bs
    for m in range(M):
        valid_toks = sel_tokens[m][sel_tokens[m] >= 0]
        attn_mask[0, 0, m, valid_toks] = 0.0
        # Also record selected block ids (-1 padded) for set parity
        n_comp = int(visible[0, m].item()) // bs
        if n_comp <= block_budget:
            blks = list(range(n_comp)) + [-1] * (block_budget - n_comp)
        else:
            # First `budget` entries in sel_tokens are `block_budget` blocks expanded by 4
            b_ids = (sel_tokens[m, :budget:bs] // bs).tolist()
            blks = b_ids
        sel_blocks_list.append(blks)

    # ops.eager_attention expects [B, nh, T_q, hd] and [B, nkv, T_k, hd]
    attn_out = ops.eager_attention(
        q_rot.transpose(1, 2),
        k_kv.transpose(1, 2),
        v_kv.transpose(1, 2),
        attn_mask,
        scaling=1.0 / math.sqrt(hd),
        num_key_value_groups=nh // nkv,
    )  # [1, M, nh, hd]
    out = (attn_out * torch.sigmoid(gate_cur))[0].reshape(M, nh * hd)

    return (
        scores.numpy().astype(np.float32),
        np.array(sel_blocks_list, dtype=np.int32),
        out.numpy().astype(np.float32),
    )


def write_shape_file(out_dir: Path, name: str, nh: int, nkv: int, seed: int) -> None:
    torch.manual_seed(seed)
    cfg = make_ref_cfg(nh, nkv)
    verify_1d_rope_equals_mrope(cfg)

    hd = cfg.head_dim
    idx_h = cfg.indexer_n_heads
    idx_d = cfg.indexer_head_dim
    block_budget = cfg.indexer_budget // cfg.indexer_compress_ratio

    contexts = [1001, 6001]  # below & above 2051 dense/sparse boundary, pos % 4 == 1
    ms = [1, 4, 16]
    max_total = max(contexts) + max(ms)

    # GGUF norm weights already include +1; centered around ~1.0
    q_norm_w = (1.0 + 0.1 * torch.randn(hd, dtype=torch.float32))
    k_norm_w = (1.0 + 0.1 * torch.randn(hd, dtype=torch.float32))
    idx_q_norm_w = (1.0 + 0.1 * torch.randn(idx_d, dtype=torch.float32))
    idx_k_norm_w = (1.0 + 0.1 * torch.randn(idx_d, dtype=torch.float32))

    # Shared base sequence so prefix up to ctx can be replayed directly
    k_seq = 0.5 * torch.randn(max_total, nkv * hd, dtype=torch.float32)
    v_seq = 0.5 * torch.randn(max_total, nkv * hd, dtype=torch.float32)
    idx_seq = 0.5 * torch.randn(max_total, (idx_h + 1) * idx_d, dtype=torch.float32)

    path = out_dir / f"qsa_{name}.bin"
    with path.open("wb") as f:
        # Header: magic(4), version(u32), nh, nkv, hd, rope_dims, idx_h, idx_d, block_budget,
        #         max_total, n_cases
        n_cases = len(contexts) * len(ms)
        f.write(MAGIC)
        f.write(
            struct.pack(
                "<IIIIIIIIII",
                VERSION,
                nh,
                nkv,
                hd,
                cfg.rotary_dim,
                idx_h,
                idx_d,
                block_budget,
                max_total,
                n_cases,
            )
        )
        f.write(struct.pack("<d f", cfg.rope_theta, cfg.rms_norm_eps))

        for arr in (q_norm_w, k_norm_w, idx_q_norm_w, idx_k_norm_w, k_seq, v_seq, idx_seq):
            f.write(arr.numpy().astype(np.float32).tobytes())

        for ctx in contexts:
            for M in ms:
                qg_q = 0.5 * torch.randn(M, nh * 2 * hd, dtype=torch.float32)
                scores, sel_blks, out = compute_qsa_case(
                    cfg,
                    q_norm_w,
                    k_norm_w,
                    idx_q_norm_w,
                    idx_k_norm_w,
                    k_seq,
                    v_seq,
                    idx_seq,
                    qg_q,
                    ctx,
                    M,
                )
                n_blk_max = (ctx + M) // cfg.indexer_compress_ratio
                f.write(struct.pack("<III", ctx, M, n_blk_max))
                f.write(qg_q.numpy().astype(np.float32).tobytes())
                f.write(scores.tobytes())
                f.write(sel_blks.tobytes())
                f.write(out.tobytes())

    print(f"wrote {path} ({path.stat().st_size / (1024 * 1024):.2f} MiB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    write_shape_file(args.out, "flash", nh=24, nkv=2, seed=4201)
    write_shape_file(args.out, "35b", nh=16, nkv=2, seed=4202)


if __name__ == "__main__":
    main()
