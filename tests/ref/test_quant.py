"""Dequantisation tests: ggml Q2_0 fallback, ModelOpt NVFP4, FP8 block."""

from __future__ import annotations

import numpy as np
import torch

from ember_ref.weights import (
    _dequant_q2_0,
    fp8_block_dequant,
    fp8_tensor_dequant,
    nvfp4_dequant,
    unpack_nvfp4_nibbles,
)


def _q2_0_elementwise(raw: np.ndarray) -> np.ndarray:
    values = []
    for blk in range(raw.shape[0] // 18):
        block = raw[blk * 18 : (blk + 1) * 18]
        d = np.frombuffer(block[:2].tobytes(), dtype=np.float16).astype(np.float32)[0]
        for j in range(64):
            q = (int(block[2 + j // 4]) >> ((j % 4) * 2)) & 3
            values.append((q - 1) * float(d))
    return np.array(values, dtype=np.float32)


def test_q2_0_fallback_matches_elementwise():
    rng = np.random.default_rng(0)
    for _ in range(16):
        raw = rng.integers(0, 256, size=3 * 18, dtype=np.uint8)
        got = _dequant_q2_0(raw)
        want = _q2_0_elementwise(raw)
        assert np.array_equal(got, want)


def test_q2_0_multirow_shape():
    rng = np.random.default_rng(1)
    raw = rng.integers(0, 256, size=(5, 2, 18), dtype=np.uint8)
    got = _dequant_q2_0(raw)
    assert got.shape == (5, 2, 64)
    for i in range(5):
        for j in range(2):
            assert np.array_equal(got[i, j], _q2_0_elementwise(raw[i, j]))


def test_nvfp4_codebook_and_nibble_order():
    # codes 0..15, two per byte, low nibble first
    codes = torch.arange(16, dtype=torch.uint8)
    packed = (codes[0::2] & 0x0F) | ((codes[1::2] & 0x0F) << 4)
    unpacked = unpack_nvfp4_nibbles(packed.unsqueeze(0))
    assert torch.equal(unpacked[0], codes.long())

    scale = torch.ones(1, 1)  # one block of 16
    scale2 = torch.tensor(2.0)
    out = nvfp4_dequant(packed.unsqueeze(0), scale, scale2)
    expected = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    ) * 2.0
    assert torch.equal(out[0], expected)


def test_nvfp4_scale_broadcast():
    packed = torch.full((2, 16), 0x22, dtype=torch.uint8)  # code 2 everywhere (1.0)
    scale = torch.tensor([[1.0, 2.0], [4.0, 8.0]])  # one scale per 16 values
    scale2 = torch.tensor([1.0, 0.5])
    out = nvfp4_dequant(packed, scale, scale2)
    assert out.shape == (2, 32)
    assert torch.equal(out[0], torch.tensor([1.0] * 16 + [2.0] * 16))
    assert torch.equal(out[1], torch.tensor([2.0] * 16 + [4.0] * 16))


def test_fp8_block_dequant():
    w = torch.ones(4, 8, dtype=torch.float32).to(torch.float8_e4m3fn)
    scale = torch.tensor([[2.0]])
    out = fp8_block_dequant(w, scale)
    # 4x8 with a single 128x128 block => every element scaled by 2
    assert out.shape == (4, 8)
    assert torch.equal(out, torch.full((4, 8), 2.0))

    w = torch.ones(256, 256, dtype=torch.float32).to(torch.float8_e4m3fn)
    scale = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    out = fp8_block_dequant(w, scale)
    assert torch.equal(out[:128, :128], torch.full((128, 128), 1.0))
    assert torch.equal(out[:128, 128:], torch.full((128, 128), 2.0))
    assert torch.equal(out[128:, :128], torch.full((128, 128), 3.0))
    assert torch.equal(out[128:, 128:], torch.full((128, 128), 4.0))


def test_fp8_tensor_dequant():
    w = torch.ones(2, 3).to(torch.float8_e4m3fn)
    out = fp8_tensor_dequant(w, torch.tensor(0.25))
    assert torch.equal(out, torch.full((2, 3), 0.25))


def test_safetensors_nvfp4_and_fp8_loaders(tmp_path):
    from safetensors.torch import save_file

    from ember_ref.weights import SafetensorsWeights

    # NVFP4 2-expert tensor: 2 experts x 4 rows x 8 values (4 packed bytes),
    # one scale per 16 values => 1 scale column.
    codes = torch.arange(16, dtype=torch.uint8).repeat(2, 4, 1)  # [2,4,16]
    packed = (codes[..., 0::2] & 0x0F) | ((codes[..., 1::2] & 0x0F) << 4)
    scale = torch.ones(2, 4, 1, dtype=torch.uint8)  # E4M3 bit pattern 0x38 is 1.0
    scale.fill_(0x38)
    scale2 = torch.tensor([1.0, 2.0], dtype=torch.float32)
    fp8 = torch.ones(4, 8, dtype=torch.float32).to(torch.float8_e4m3fn)
    save_file(
        {
            "w.weight": packed,
            "w.weight_scale": scale,
            "w.weight_scale_2": scale2.unsqueeze(-1),
            "f.weight": fp8,
            "f.weight_scale_inv": torch.tensor([[3.0]], dtype=torch.float32),
        },
        str(tmp_path / "model.safetensors"),
    )
    src = SafetensorsWeights(tmp_path)
    out = src.get("w.weight")
    expected = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    )
    assert torch.equal(out[0, 0], expected)
    assert torch.equal(out[1, 0], expected * 2.0)
    assert torch.equal(src.get("f.weight"), torch.full((4, 8), 3.0))


def test_safetensors_nvfp4_packed_expert_slices(tmp_path):
    """The lazy expert path must dequantise one 3-D NVFP4 expert at a time."""
    from safetensors.torch import save_file

    from ember_ref.weights import SafetensorsWeights

    packed = torch.full((2, 4, 4), 0x22, dtype=torch.uint8)  # code 2 = 1.0
    scale = torch.full((2, 4, 1), 0x38, dtype=torch.uint8)  # E4M3 1.0
    scale2 = torch.tensor([[1.0], [2.0]], dtype=torch.float32)
    save_file(
        {
            "model.layers.0.mlp.experts.gate_up_proj": packed.clone(),
            "model.layers.0.mlp.experts.gate_up_proj.weight_scale": scale.clone(),
            "model.layers.0.mlp.experts.gate_up_proj.weight_scale_2": scale2.clone(),
            "model.layers.0.mlp.experts.down_proj": packed.clone(),
            "model.layers.0.mlp.experts.down_proj.weight_scale": scale.clone(),
            "model.layers.0.mlp.experts.down_proj.weight_scale_2": scale2.clone(),
        },
        str(tmp_path / "model.safetensors"),
    )
    src = SafetensorsWeights(tmp_path)
    gu, dn = src.expert(0, 0)
    assert torch.equal(gu, torch.ones(4, 8))
    assert torch.equal(dn, torch.ones(4, 8))
    gu, dn = src.expert(0, 1)
    assert torch.equal(gu, torch.full((4, 8), 2.0))
    assert torch.equal(dn, torch.full((4, 8), 2.0))


def test_safetensors_fp8_block_row_gather(tmp_path):
    from safetensors.torch import save_file

    from ember_ref.weights import SafetensorsWeights

    w = torch.ones(256, 128).to(torch.float8_e4m3fn)
    scale_inv = torch.tensor([[2.0], [4.0]], dtype=torch.float32)
    save_file(
        {"t.weight": w, "t.weight_scale_inv": scale_inv},
        str(tmp_path / "model.safetensors"),
    )
    src = SafetensorsWeights(tmp_path)
    ids = torch.tensor([[5, 100, 200]])
    out = src.embed_rows("t.weight", ids)
    assert torch.equal(out[0, 0], torch.full((128,), 2.0))
    assert torch.equal(out[0, 1], torch.full((128,), 2.0))
    assert torch.equal(out[0, 2], torch.full((128,), 4.0))


def test_safetensors_bf16_and_fp8_per_tensor(tmp_path):
    from safetensors.torch import save_file

    from ember_ref.weights import SafetensorsWeights

    bf16 = torch.arange(24, dtype=torch.float32).reshape(2, 12).to(torch.bfloat16)
    fp8 = torch.full((4, 8), 2.0).to(torch.float8_e4m3fn)
    save_file(
        {
            "b.weight": bf16,
            "t.weight": fp8,
            "t.weight_scale": torch.tensor(0.5, dtype=torch.float32),
        },
        str(tmp_path / "model.safetensors"),
    )
    src = SafetensorsWeights(tmp_path)
    assert torch.equal(src.get("b.weight"), bf16.float())
    ids = torch.tensor([[1, 0]])
    assert torch.equal(src.embed_rows("b.weight", ids), bf16.float()[ids])
    assert torch.equal(src.get("t.weight"), torch.ones(4, 8))
    assert torch.equal(src.embed_rows("t.weight", torch.tensor([[3]])), torch.ones(1, 1, 8))
