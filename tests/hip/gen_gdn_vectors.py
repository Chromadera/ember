#!/usr/bin/env python3
"""Generate GDN core reference vectors for tests/hip/test_gdn.cpp.

Run (the CMake fixture / manual):
    python3 -I tests/hip/gen_gdn_vectors.py --out build-gdn/vectors

Writes one binary per (shape, M in {1, 4, 16}) with B = 2 slots and S = 3
consecutive steps of M tokens each: random weights/inputs (fixed seed), the
pure-torch reference computed step by step through ref/ember_ref.ops
(causal_conv1d -> recurrent_gated_delta_rule -> gated_rms_norm, the tiled
V->QK mapping expanded to per-V-head q/k before the call), the reference
outputs o / final state, and a deliberately WRONG "grouped-mapping"
variant of o (HF's j//ratio pairing) that the GPU result must NOT match.

Golden mode (optional real-layer check, Flash layer 0):
    ... --golden [--gguf <first shard>] [--dump <safetensors>] --out DIR

extracts the raw GGUF layer-0 GDN weights (tiled order, dequantised) plus
the dump's post-projection inputs, recomputes the reference in python as a
self-check against the dump's own captures, and writes gdn_golden_l0.bin.
A failed self-check means the dump semantics were misread — the bin is
then NOT written and the C++ golden test skips.
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "ref"))

from ember_ref import ops  # noqa: E402

MAGIC = 0x4E444745  # 'EGDN' little-endian
MAGIC_GOLDEN = 0x47444745  # 'EGDG' little-endian
VERSION = 1
L2_EPS = 1e-6

SHAPES = {
    "flash": dict(kd=2048, vd=6144, n_qk=16, n_v=48),
    "b35": dict(kd=2048, vd=4096, n_qk=16, n_v=32),
}


def tile_map(n_qk: int, n_v: int) -> torch.Tensor:
    """Ember/GGUF tiled order: V head j uses QK head j mod n_qk."""
    return torch.tensor([j % n_qk for j in range(n_v)], dtype=torch.long)


def grouped_map(n_qk: int, n_v: int) -> torch.Tensor:
    """HF grouped order (the WRONG mapping for a GGUF-fed kernel)."""
    r = n_v // n_qk
    return torch.tensor([j // r for j in range(n_v)], dtype=torch.long)


def head_expand(x: torch.Tensor, head_to_qk: torch.Tensor) -> torch.Tensor:
    """x [T, n_qk, D] -> [T, n_v, D] with V head j taking QK head map[j]."""
    return x[:, head_to_qk, :]


def grouped_index(n_qk: int, n_v: int) -> torch.Tensor:
    """tiled j -> grouped p with GGUF[j] == HF[p]; p = (j%n_qk)*r + j//n_qk."""
    r = n_v // n_qk
    return torch.tensor([(j % n_qk) * r + j // n_qk for j in range(n_v)],
                        dtype=torch.long)


def write_f32(out, t: torch.Tensor) -> None:
    out.write(np.ascontiguousarray(t.detach().cpu().numpy(), dtype=np.float32).tobytes())


# ---------------------------------------------------------------------------
# synthetic cases
# ---------------------------------------------------------------------------

def ref_forward(qkv_pre: torch.Tensor, z_in: torch.Tensor, a_in: torch.Tensor,
                b_in: torch.Tensor, w_conv: torch.Tensor, ssm_a: torch.Tensor,
                dt_bias: torch.Tensor, norm_w: torch.Tensor, mapping: torch.Tensor,
                state: torch.Tensor, hist: torch.Tensor, norm_eps: float):
    """One step of M tokens through ref ops with a chosen V->QK mapping.

    qkv_pre [M][conv_dim]; state [n_v][128][128]; hist [conv_dim][3].
    Returns (o [M][vd], new_state, new_hist).
    """
    M, cd = qkv_pre.shape
    n_qk = mapping.max().item() + 1
    n_v = state.shape[0]
    conv_rows = []
    for t in range(M):
        xt = qkv_pre[t].reshape(1, cd, 1)
        conv_out, hist = ops.causal_conv1d(xt, w_conv, activation="silu", state=hist)
        conv_rows.append(conv_out.squeeze(0).t())
    qkv = torch.cat(conv_rows, 0)                       # [M][cd] post conv+silu
    kd = (cd - n_v * 128) // 2
    q = qkv[:, :kd].reshape(M, n_qk, 128)
    k = qkv[:, kd: 2 * kd].reshape(M, n_qk, 128)
    v = qkv[:, 2 * kd:].reshape(M, n_v, 128)
    g = ssm_a[None, :] * F.softplus(a_in + dt_bias[None, :])
    beta = torch.sigmoid(b_in)
    o_core, st_new = ops.recurrent_gated_delta_rule(
        head_expand(q, mapping).unsqueeze(0),
        head_expand(k, mapping).unsqueeze(0),
        v.unsqueeze(0),
        g.unsqueeze(0),
        beta.unsqueeze(0),
        initial_state=state.unsqueeze(0),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    o = ops.gated_rms_norm(o_core[0], z_in.reshape(M, n_v, 128), norm_w, norm_eps,
                           activation="sigmoid").reshape(M, n_v * 128)
    return o, st_new[0], hist


def gen_case(shape: str, dm: dict, M: int, B: int, S: int, out_dir: Path) -> None:
    kd, vd, n_qk, n_v = dm["kd"], dm["vd"], dm["n_qk"], dm["n_v"]
    cd = 2 * kd + vd
    torch.manual_seed(0x9E3779B9 ^ (sum(ord(c) for c in shape) << 8) ^ (M * 2654435761))

    # weights in the GGUF-stored layouts (see include/ember/kernels_gdn.h)
    w_conv = torch.randn(cd, 4) * 0.15                  # [c][k] -> file c*4+k
    ssm_a = -torch.exp(torch.empty(n_v).uniform_(-1.5, 0.8))  # -exp(A_log)
    dt_bias = torch.empty(n_v).uniform_(-1.0, 0.0)
    norm_w = torch.empty(128).uniform_(0.6, 1.4)
    norm_eps = 1e-6

    S0 = torch.randn(B, n_v, 128, 128) * 0.3            # rows = k dim, cols = v dim
    hist0 = torch.randn(B, cd, 3)                       # oldest first

    qkv_pre = torch.randn(B, S, M, cd)
    z_in = torch.randn(B, S, M, vd)
    a_in = torch.randn(B, S, M, n_v)
    b_in = torch.randn(B, S, M, n_v)

    o_ref = torch.zeros(B, S, M, vd)
    o_grp = torch.zeros(B, S, M, vd)
    state_ref = torch.zeros(B, n_v, 128, 128)

    tiled = tile_map(n_qk, n_v)
    grouped = grouped_map(n_qk, n_v)
    for s in range(B):
        st, hist = S0[s].clone(), hist0[s:s+1].clone()
        for step in range(S):
            o_t, st, hist = ref_forward(qkv_pre[s, step], z_in[s, step], a_in[s, step],
                                        b_in[s, step], w_conv, ssm_a, dt_bias, norm_w,
                                        tiled, st, hist, norm_eps)
            o_ref[s, step] = o_t
            state_ref[s] = st
            # wrong mapping: same inputs, HF's grouped q/k pairing; only the
            # core (pre-norm) output is needed to prove the mismatch
            o_g, _, _ = ref_forward(qkv_pre[s, step], z_in[s, step], a_in[s, step],
                                    b_in[s, step], w_conv, ssm_a, dt_bias, norm_w,
                                    grouped, S0[s].clone(), hist0[s:s+1].clone(), norm_eps)
            o_grp[s, step] = o_g

    path = out_dir / f"gdn_{shape}_m{M}.bin"
    with open(path, "wb") as f:
        f.write(struct.pack("<IIIIIIIII", MAGIC, VERSION, B, S, M, kd, vd, n_qk, n_v))
        f.write(struct.pack("<ff", L2_EPS, norm_eps))
        write_f32(f, w_conv)
        write_f32(f, ssm_a)
        write_f32(f, dt_bias)
        write_f32(f, norm_w)
        write_f32(f, S0)
        write_f32(f, hist0.permute(0, 2, 1))            # -> [B][3][C] time-major
        write_f32(f, qkv_pre)
        write_f32(f, z_in)
        write_f32(f, a_in)
        write_f32(f, b_in)
        write_f32(f, o_ref)
        write_f32(f, o_grp)
        write_f32(f, state_ref)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


# ---------------------------------------------------------------------------
# golden real-layer extraction (Flash layer 0 from the local GSQ-RCO GGUF)
# ---------------------------------------------------------------------------

def read_gguf_tensor(byname: dict, name: str) -> torch.Tensor:
    import gguf
    from gguf.quants import dequantize

    t = byname.get(name)
    if t is None:
        raise KeyError(name)
    shape = list(t.shape[::-1])  # ne is fastest-first -> torch shape
    if t.tensor_type == gguf.GGMLQuantizationType.F32:
        arr = np.frombuffer(t.data, dtype=np.float32)
    elif t.tensor_type == gguf.GGMLQuantizationType.F16:
        arr = np.frombuffer(t.data, dtype=np.float16).astype(np.float32)
    else:
        arr = np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32)
    return torch.from_numpy(np.ascontiguousarray(arr.reshape(shape)).copy())


def regroup_v(x: torch.Tensor, n_qk: int, n_v: int) -> torch.Tensor:
    """Permute a ref-side (HF grouped) V-head axis into GGUF tiled order.

    Works on [..., n_v, vdim] tensors (vdim blocks) and [..., n_v] rows.
    """
    idx = grouped_index(n_qk, n_v)
    if x.shape[-1] == n_v:                              # per-head rows [..., n_v]
        return x[..., idx]
    view = x.reshape(*x.shape[:-1], n_v, -1)             # vdim blocks
    return view[..., idx, :].reshape(x.shape)


def gen_golden(gguf_path: str, dump_path: str, out_dir: Path) -> None:
    import gguf
    from safetensors.torch import load_file

    kd, vd, n_qk, n_v = SHAPES["flash"].values()
    cd, r = 2 * kd + vd, n_v // n_qk
    reader = gguf.GGUFReader(gguf_path)
    byname = {t.name: t for t in reader.tensors}

    rms_eps = 1e-6
    fld = reader.get_field("qwen4exp.attention.layer_norm_rms_epsilon")
    if fld is not None:
        rms_eps = float(np.asarray(fld.parts[-1]).reshape(-1)[0])
    print(f"golden: rms_norm_eps from GGUF = {rms_eps}")

    w_conv = read_gguf_tensor(byname, "blk.0.ssm_conv1d.weight")  # [cd][4] as stored
    assert tuple(w_conv.shape) == (cd, 4), tuple(w_conv.shape)
    ssm_a = read_gguf_tensor(byname, "blk.0.ssm_a").reshape(-1)   # [n_v] tiled
    dt_bias = read_gguf_tensor(byname, "blk.0.ssm_dt.bias").reshape(-1)
    norm_w = read_gguf_tensor(byname, "blk.0.ssm_norm.weight").reshape(-1)
    w_gate = read_gguf_tensor(byname, "blk.0.attn_gate.weight")   # [vd][H] tiled rows
    w_alpha = read_gguf_tensor(byname, "blk.0.ssm_alpha.weight")  # [n_v][H] tiled
    w_beta = read_gguf_tensor(byname, "blk.0.ssm_beta.weight")

    dump = load_file(dump_path)
    mix = dump["model.layers.0.attn_hc.mix"][0]                 # [T][2560]
    mixed_qkv = dump["model.layers.0.linear_attn.mixed_qkv"][0]  # [T][cd] grouped v
    normed_grp = dump["model.layers.0.linear_attn.normed"][0]   # [T][vd] grouped v
    state_grp = dump["model.layers.0.linear_attn.state"][0]     # [n_v][128][128]
    g_grp = dump["model.layers.0.linear_attn.g"][0]             # [T][n_v] grouped
    beta_grp = dump["model.layers.0.linear_attn.beta"][0]
    T = mixed_qkv.shape[0]

    # tiled-side inputs: the dump inverted the GGUF tiling on load, so put
    # the V channels/heads back into the tiled order the kernel consumes.
    qkv_t = mixed_qkv.clone()
    qkv_t[:, 2 * kd:] = regroup_v(mixed_qkv[:, 2 * kd:], n_qk, n_v)
    z_t = (w_gate @ mix.t()).t()                     # [T][vd] tiled rows
    a_t = (w_alpha @ mix.t()).t()                    # [T][n_v] tiled rows
    b_t = (w_beta @ mix.t()).t()
    g_dump_t = regroup_v(g_grp, n_qk, n_v)
    beta_dump_t = regroup_v(beta_grp, n_qk, n_v)
    normed_dump_t = regroup_v(normed_grp, n_qk, n_v)
    state_dump_t = state_grp[grouped_index(n_qk, n_v)]

    # python self-check: emulate the kernel end to end from the tiled inputs
    # and compare against the dump's own captures.
    g_t = ssm_a[None, :] * F.softplus(a_t + dt_bias[None, :])
    beta_t = torch.sigmoid(b_t)
    dg = (g_t - g_dump_t).abs().max().item()
    db = (beta_t - beta_dump_t).abs().max().item()
    print(f"golden self-check: |g-dump.g|max = {dg:.3e}, |beta-dump.beta|max = {db:.3e}")

    hist = torch.zeros(1, cd, 3)
    conv_rows = []
    for t in range(T):
        conv_out, hist = ops.causal_conv1d(qkv_t[t].reshape(1, cd, 1), w_conv,
                                           activation="silu", state=hist)
        conv_rows.append(conv_out.squeeze(0).t())
    qkv = torch.cat(conv_rows, 0)
    q = qkv[:, :kd].reshape(T, n_qk, 128)
    k = qkv[:, kd: 2 * kd].reshape(T, n_qk, 128)
    v = qkv[:, 2 * kd:].reshape(T, n_v, 128)
    o_core, st_fin = ops.recurrent_gated_delta_rule(
        head_expand(q, tile_map(n_qk, n_v)).unsqueeze(0),
        head_expand(k, tile_map(n_qk, n_v)).unsqueeze(0),
        v.unsqueeze(0), g_t.unsqueeze(0), beta_t.unsqueeze(0),
        initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True,
    )
    normed_t = ops.gated_rms_norm(o_core[0], z_t.reshape(T, n_v, 128), norm_w, rms_eps,
                                  activation="sigmoid").reshape(T, vd)
    do_ = (normed_t - normed_dump_t).abs().max().item()
    ds_ = (st_fin[0] - state_dump_t).abs().max().item()
    smax = state_dump_t.abs().max().item()
    print(f"golden self-check: |normed-dump|max = {do_:.3e}, "
          f"|state-dump|max = {ds_:.3e} (state |max| {smax:.3f})")
    if do_ > 5e-4 or ds_ > 5e-4 * max(smax, 1.0) or dg > 5e-5 or db > 5e-5:
        print("golden self-check FAILED (dump semantics mismatch) — NOT writing the bin")
        return

    path = out_dir / "gdn_golden_l0.bin"
    with open(path, "wb") as f:
        f.write(struct.pack("<IIIIIII", MAGIC_GOLDEN, VERSION, T, kd, vd, n_qk, n_v))
        f.write(struct.pack("<ff", L2_EPS, rms_eps))
        write_f32(f, w_conv)
        write_f32(f, ssm_a)
        write_f32(f, dt_bias)
        write_f32(f, norm_w)
        write_f32(f, qkv_t)
        write_f32(f, z_t)
        write_f32(f, a_t)
        write_f32(f, b_t)
        write_f32(f, normed_dump_t)
        write_f32(f, state_dump_t)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT / "build-gdn" / "vectors"))
    ap.add_argument("--golden", action="store_true")
    ap.add_argument("--gguf", default="", help="Optional real GGUF path for --golden")
    ap.add_argument("--dump", default=str(REPO_ROOT / "results" / "ref" /
                                          "golden_flash_l0_2.safetensors"))
    args = ap.parse_args()

    torch.set_num_threads(8)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.golden:
        gen_golden(args.gguf, args.dump, out_dir)
        return 0

    for shape, dm in SHAPES.items():
        for M in (1, 4, 16):
            gen_case(shape, dm, M, B=2, S=3, out_dir=out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
