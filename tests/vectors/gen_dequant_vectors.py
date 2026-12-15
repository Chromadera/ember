#!/usr/bin/env python
# Generate bit-exact dequantisation test vectors for ember's CPU reference.
#
#   python3 -I tests/vectors/gen_dequant_vectors.py \
#       --out build/vectors
#
# For every Phase-1 quant type this writes
#   <out>/<TYPE>.blocks.bin   raw random-but-valid packed blocks (>= 10k)
#   <out>/<TYPE>.f32.bin      gguf-py's dequantised output (float32)
#   <out>/manifest.json      bookkeeping
#
# The C++ test (tests/cpu/test_quant.cpp) dequantises the blocks and must
# match the .f32.bin bits exactly (uint32 compare). gguf-py used here is
# byte-identical with llama.cpp (commit 3cf03257) gguf-py; where gguf-py and
# ggml's C disagree the C wins — on this pinned tree they do NOT disagree
# for any type below (verified against ggml-quants.c; see docs/BUILD.md).
#
# Blocks are random but NaN-free and include edge scales (0, subnormal,
# max f16, UE4M3 0x00/0x7F, E8M0 0/1/2/255) so the bit-exactness covers
# the full representable range.

import json
import pathlib
import sys

import numpy as np

import gguf
from gguf.quants import dequantize
from gguf.constants import GGML_QUANT_SIZES
from gguf.constants import GGMLQuantizationType as QT

N_BLOCKS = 10000          # per type
SEED = 0x456D6265          # "Embe"


def finite_f16(n: int, rng: np.random.Generator) -> np.ndarray:
    """Random finite f16 bit patterns (no NaN, no Inf; subnormals kept)."""
    bits = rng.integers(0, 0x10000, size=n, dtype=np.uint16)
    # exponent all-ones => inf/nan (either sign): remap to a finite exponent
    bad = ((bits >> 10) & 0x1F) == 0x1F
    bits[bad] = (np.uint16(0x3C00) & np.uint16(0xFC00)) | (bits[bad] & np.uint16(0x03FF))
    return bits


def edge_f16() -> list:
    """Hand-picked finite f16 edge values as raw bits."""
    return [
        0x0000,              # +0
        0x8000,              # -0
        0x0001,              # smallest subnormal
        0x03FF,              # largest subnormal
        0x0400,              # smallest normal 2^-14
        0x3C00,              # 1.0
        0x7BFF,              # largest finite (65504)
        0xFBFF,              # -65504
        0x3555,              # arbitrary
        0x8001,              # -smallest subnormal
    ]


def gen_q4_0(rng):
    d = finite_f16(N_BLOCKS, rng)
    d[:len(edge_f16())] = edge_f16()
    qs = rng.integers(0, 256, size=(N_BLOCKS, 16), dtype=np.uint8)
    return np.concatenate([d.view(np.uint8).reshape(-1, 2), qs], axis=1)


def gen_q4_1(rng):
    d = finite_f16(N_BLOCKS, rng)
    d[:len(edge_f16())] = edge_f16()
    m = finite_f16(N_BLOCKS, rng)
    m[:len(edge_f16())] = edge_f16()[::-1]  # other magnitude orderings, all finite
    qs = rng.integers(0, 256, size=(N_BLOCKS, 16), dtype=np.uint8)
    return np.concatenate([d.view(np.uint8).reshape(-1, 2),
                           m.view(np.uint8).reshape(-1, 2), qs], axis=1)


def gen_q5_0(rng):
    d = finite_f16(N_BLOCKS, rng)
    d[:len(edge_f16())] = edge_f16()
    qh = rng.integers(0, 256, size=(N_BLOCKS, 4), dtype=np.uint8)
    qs = rng.integers(0, 256, size=(N_BLOCKS, 16), dtype=np.uint8)
    return np.concatenate([d.view(np.uint8).reshape(-1, 2), qh, qs], axis=1)


def gen_q5_1(rng):
    d = finite_f16(N_BLOCKS, rng)
    d[:len(edge_f16())] = edge_f16()
    m = finite_f16(N_BLOCKS, rng)
    m[:len(edge_f16())] = edge_f16()[::-1]
    qh = rng.integers(0, 256, size=(N_BLOCKS, 4), dtype=np.uint8)
    qs = rng.integers(0, 256, size=(N_BLOCKS, 16), dtype=np.uint8)
    return np.concatenate([d.view(np.uint8).reshape(-1, 2),
                           m.view(np.uint8).reshape(-1, 2), qh, qs], axis=1)


def gen_q8_0(rng):
    d = finite_f16(N_BLOCKS, rng)
    d[:len(edge_f16())] = edge_f16()
    qs = rng.integers(0, 256, size=(N_BLOCKS, 32), dtype=np.uint8)
    return np.concatenate([d.view(np.uint8).reshape(-1, 2), qs], axis=1)


def gen_iq4_nl(rng):
    d = finite_f16(N_BLOCKS, rng)
    d[:len(edge_f16())] = edge_f16()
    qs = rng.integers(0, 256, size=(N_BLOCKS, 16), dtype=np.uint8)
    return np.concatenate([d.view(np.uint8).reshape(-1, 2), qs], axis=1)


def gen_kq(rng, n_qs: int, extra: int, which: str):
    """Shared k-quant body: d, [dmin], scales[extra], [qh], qs[n_qs].

    which="q4" Q4_K: d, dmin, scales[12], qs[128]              (144 bytes)
    which="q5" Q5_K: d, dmin, scales[12], qh[32], qs[128]       (176 bytes)
    which="xs" IQ4_XS: d, scales_h+l[6], qs[128]                (136 bytes)
    """
    d = finite_f16(N_BLOCKS, rng)
    d[:len(edge_f16())] = edge_f16()
    parts = [d.view(np.uint8).reshape(-1, 2)]
    if which != "xs":  # Q4_K / Q5_K carry dmin; IQ4_XS does not
        m = finite_f16(N_BLOCKS, rng)
        m[:len(edge_f16())] = edge_f16()[::-1]
        parts.append(m.view(np.uint8).reshape(-1, 2))
    scales = rng.integers(0, 256, size=(N_BLOCKS, extra), dtype=np.uint8)
    parts.append(scales)
    if which == "q5":
        parts.append(rng.integers(0, 256, size=(N_BLOCKS, 32), dtype=np.uint8))
    qs = rng.integers(0, 256, size=(N_BLOCKS, n_qs), dtype=np.uint8)
    parts.append(qs)
    return np.concatenate(parts, axis=1)


def gen_q6_k(rng):
    """Q6_K layout: ql[128], qh[64], scales[16] (int8), d (f16 last)."""
    d = finite_f16(N_BLOCKS, rng)
    d[:len(edge_f16())] = edge_f16()
    ql = rng.integers(0, 256, size=(N_BLOCKS, 128), dtype=np.uint8)
    qh = rng.integers(0, 256, size=(N_BLOCKS, 64), dtype=np.uint8)
    sc = rng.integers(0, 256, size=(N_BLOCKS, 16), dtype=np.uint8)
    sc[:3, 0] = np.array([0, 128, 255], dtype=np.uint8)
    return np.concatenate([ql, qh, sc, d.view(np.uint8).reshape(-1, 2)], axis=1)


def gen_mxfp4(rng):
    e = rng.integers(0, 256, size=(N_BLOCKS, 1), dtype=np.uint8)
    e[0, 0] = 0
    e[1, 0] = 1
    e[2, 0] = 2
    e[3, 0] = 255
    qs = rng.integers(0, 256, size=(N_BLOCKS, 16), dtype=np.uint8)
    return np.concatenate([e, qs], axis=1)


def gen_nvfp4(rng):
    d = rng.integers(0, 128, size=(N_BLOCKS, 4), dtype=np.uint8)
    d[0] = [0x00, 0x00, 0x00, 0x00]
    d[1] = [0x7F, 0x7F, 0x7F, 0x7F]
    d[2] = [0x01, 0x08, 0x3F, 0x7E]
    d[3] = [0x07, 0x0F, 0x70, 0x7D]
    qs = rng.integers(0, 256, size=(N_BLOCKS, 32), dtype=np.uint8)
    return np.concatenate([d, qs], axis=1)


def gen_f16(rng):
    h = finite_f16(N_BLOCKS, rng)
    h[:len(edge_f16())] = edge_f16()
    return h.view(np.uint8).reshape(N_BLOCKS, 2)


def gen_bf16(rng):
    # finite bf16 bit patterns (exponent 0xFF in either sign remapped)
    bits = rng.integers(0, 0x10000, size=N_BLOCKS, dtype=np.uint16)
    bad = ((bits >> 7) & 0xFF) == 0xFF
    bits[bad] = (np.uint16(0x3F80) & np.uint16(0xFF80)) | (bits[bad] & np.uint16(0x007F))
    bits[:4] = [0x0000, 0x8000, 0x007F, 0x7F7F]  # +0, -0, subnormal, max
    return bits.view(np.uint8).reshape(N_BLOCKS, 2)


def gen_f32(rng):
    x = rng.standard_normal(size=N_BLOCKS, dtype=np.float32)
    x[:4] = [0.0, -0.0, 1e-38, 3.4e38]
    return x.view(np.uint8).reshape(N_BLOCKS, 4)


def gen_i8(rng):
    qs = rng.integers(0, 256, size=(N_BLOCKS, 1), dtype=np.uint8)
    qs[:4, 0] = [0x00, 0x80, 0x7F, 0xFF]
    return qs


def gen_d_body(rng, body: int):
    """Leading f16 d (with edge values) + `body` random bytes: IQ1_S, IQ2_XXS,
    IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S (every bit pattern of the body is a legal
    grid/sign/scale index)."""
    d = finite_f16(N_BLOCKS, rng)
    d[:len(edge_f16())] = edge_f16()
    rest = rng.integers(0, 256, size=(N_BLOCKS, body), dtype=np.uint8)
    return np.concatenate([d.view(np.uint8).reshape(-1, 2), rest], axis=1)


def gen_iq1_m(rng):
    """IQ1_M: qs[32], qh[16], scales[8]; the f16 super-scale lives in the top
    nibble of each of the 4 uint16 scale words (iq1m_scale_t)."""
    body = rng.integers(0, 256, size=(N_BLOCKS, 56), dtype=np.uint8)
    d = finite_f16(N_BLOCKS, rng)
    d[:len(edge_f16())] = edge_f16()
    sc = body[:, 48:56].copy().view(np.uint16)  # (N, 4) little-endian words
    sc &= np.uint16(0x0FFF)
    for w in range(4):
        sc[:, w] |= ((d >> np.uint16(4 * w)) & np.uint16(0xF)) << np.uint16(12)
    body[:, 48:56] = sc.view(np.uint8)
    return body


TYPES = {
    QT.F32:    ("f32",    gen_f32,    1),
    QT.F16:    ("f16",    gen_f16,    1),
    QT.BF16:   ("bf16",   gen_bf16,   1),
    QT.Q4_0:   ("q4_0",   gen_q4_0,   32),
    QT.Q4_1:   ("q4_1",   gen_q4_1,   32),
    QT.Q5_0:   ("q5_0",   gen_q5_0,   32),
    QT.Q5_1:   ("q5_1",   gen_q5_1,   32),
    QT.Q8_0:   ("q8_0",   gen_q8_0,   32),
    QT.IQ4_NL: ("iq4_nl",  gen_iq4_nl, 32),
    QT.Q4_K:   ("q4_k",   lambda rng: gen_kq(rng, 128, 12, "q4"),  256),
    QT.Q5_K:   ("q5_k",   lambda rng: gen_kq(rng, 128, 12, "q5"),  256),
    QT.Q6_K:   ("q6_k",   gen_q6_k,   256),
    QT.IQ4_XS: ("iq4_xs", lambda rng: gen_kq(rng, 128, 6, "xs"),   256),
    QT.MXFP4:  ("mxfp4",  gen_mxfp4,  32),
    QT.NVFP4:  ("nvfp4",  gen_nvfp4,  64),
    QT.IQ2_XXS: ("iq2_xxs", lambda rng: gen_d_body(rng, 64), 256),
    QT.IQ2_XS:  ("iq2_xs",  lambda rng: gen_d_body(rng, 72), 256),
    QT.IQ2_S:   ("iq2_s",   lambda rng: gen_d_body(rng, 80), 256),
    QT.IQ3_XXS: ("iq3_xxs", lambda rng: gen_d_body(rng, 96), 256),
    QT.IQ3_S:   ("iq3_s",   lambda rng: gen_d_body(rng, 108), 256),
    QT.IQ1_S:   ("iq1_s",   lambda rng: gen_d_body(rng, 48), 256),
    QT.IQ1_M:   ("iq1_m",   gen_iq1_m, 256),
    QT.I8:     ("i8",     gen_i8,     1),
}


def main() -> int:
    out = pathlib.Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else None
    if out is None:
        print("usage: gen_dequant_vectors.py --out DIR", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)

    manifest = {"seed": SEED, "n_blocks": N_BLOCKS, "types": {}}
    for qt, (name, gen, blk) in TYPES.items():
        bsz, tsz = GGML_QUANT_SIZES[qt]  # (block_size, type_size)
        assert bsz == blk, (name, bsz, blk)
        # stable per-type seed (hash() is salted per process; never rely on it)
        rng = np.random.default_rng(SEED ^ int.from_bytes(name.encode(), "little"))
        blocks = np.ascontiguousarray(gen(rng), dtype=np.uint8)
        assert blocks.shape[0] == N_BLOCKS, (name, blocks.shape)
        assert blocks.shape[1] == tsz, (name, blocks.shape, tsz)

        if qt == QT.I8:
            # gguf-py has no I8 dequant (plain passthrough); the reference is
            # the trivial sign-extension, computed directly and documented.
            ref = blocks.view(np.int8).astype(np.float32).reshape(-1)
        else:
            ref = np.ascontiguousarray(dequantize(blocks, qt)).reshape(-1)
        assert ref.dtype == np.float32, (name, ref.dtype)
        assert ref.shape == (N_BLOCKS * bsz,), (name, ref.shape)

        (out / f"{name}.blocks.bin").write_bytes(blocks.tobytes())
        (out / f"{name}.f32.bin").write_bytes(ref.tobytes())
        manifest["types"][name] = {
            "ggml_type": int(qt),
            "block_size": bsz,
            "type_size": tsz,
            "n_blocks": N_BLOCKS,
            "n_elements": int(N_BLOCKS * bsz),
            "oracle": "gguf-py" if qt != QT.I8 else "passthrough (sign extension)",
        }
        print(f"{name:8s} type={int(qt):2d} blocks={N_BLOCKS:6d} "
              f"elements={N_BLOCKS * bsz:9d} bytes={N_BLOCKS * bsz * 4:11d}")

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote manifest.json with {len(manifest['types'])} types")
    return 0


if __name__ == "__main__":
    sys.exit(main())
