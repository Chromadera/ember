#!/usr/bin/env python3
"""Quantize a BF16/F16/F32 Qwen-VL mmproj GGUF to per-row OCP F8_E4M3 + F32 .scale side tensors.

Preserves all GGUF metadata, biases, LayerNorms, patch_embd, and position_embd verbatim.
Quantizes all 2-D ViT block and patch-merger linear weights (attn_qkv, attn_out, ffn_up,
ffn_down, mm.0, mm.2) to ggml F8_E4M3 (type 43) with per-row F32 <base>.scale tensors.
"""
import argparse
import os
import struct
import sys
import numpy as np

GGML_F32 = 0
GGML_F16 = 1
GGML_BF16 = 30
GGML_F8_E4M3 = 43


def build_e4m3fn_pos_table():
    """Exact 127 non-negative finite OCP E4M3FN values matching ember::f8_e4m3_to_fp32."""
    vals = np.empty(127, dtype=np.float32)
    for b in range(127):  # 0x00..0x7E (0x7F is NaN)
        exp = (b >> 3) & 0xF
        man = b & 0x7
        if exp == 0:
            vals[b] = man * (2.0 ** -9)
        else:
            vals[b] = (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    # Midpoints between consecutive representable values for exact nearest rounding.
    mids = 0.5 * (vals[:-1] + vals[1:])
    return vals, mids


POS_VALS, POS_MIDS = build_e4m3fn_pos_table()


def quantize_per_row_e4m3fn(w_f32: np.ndarray):
    """Quantize [N, K] float32 matrix -> (u8 [N, K] F8_E4M3, f32 [N] scale)."""
    amax = np.max(np.abs(w_f32), axis=1)
    scale = np.maximum(amax / 448.0, 1e-12).astype(np.float32)
    inv_scale = (1.0 / scale)[:, None]
    scaled = w_f32 * inv_scale
    sign = (scaled < 0).astype(np.uint8) << 7
    mag = np.abs(scaled)
    # searchsorted on 126 midpoints maps [0, 448] -> index in [0..126] (0x00..0x7E)
    idx = np.searchsorted(POS_MIDS, mag, side="left").astype(np.uint8)
    # Avoid negative zero (0x80) -> canonicalize zero to 0x00
    q = np.where(idx == 0, np.uint8(0), sign | idx)
    return q, scale


def dequantize_per_row_e4m3fn(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    mag = POS_VALS[q & 0x7F]
    val = np.where((q & 0x80) != 0, -mag, mag)
    return val * scale[:, None]


def skip_gguf_value(f, vtype):
    if vtype in (0, 1, 7):
        f.seek(1, 1)
    elif vtype in (2, 3):
        f.seek(2, 1)
    elif vtype in (4, 5, 6):
        f.seek(4, 1)
    elif vtype in (10, 11, 12):
        f.seek(8, 1)
    elif vtype == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, 1)
    elif vtype == 9:
        et, c = struct.unpack("<IQ", f.read(12))
        for _ in range(c):
            skip_gguf_value(f, et)
    else:
        raise ValueError(f"Unsupported GGUF KV type {vtype}")


def should_quantize_tensor(name: str, ndims: int, gtype: int) -> bool:
    if ndims != 2:
        return False
    if gtype not in (GGML_F32, GGML_F16, GGML_BF16):
        return False
    if not name.endswith(".weight"):
        return False
    if name.startswith("v.patch_embd.") or name == "v.position_embd.weight":
        return False
    return True


def decode_raw_f32(raw: bytes, gtype: int, n_elems: int) -> np.ndarray:
    if gtype == GGML_F32:
        return np.frombuffer(raw, dtype=np.float32, count=n_elems).copy()
    if gtype == GGML_F16:
        return np.frombuffer(raw, dtype=np.float16, count=n_elems).astype(np.float32)
    if gtype == GGML_BF16:
        u16 = np.frombuffer(raw, dtype=np.uint16, count=n_elems)
        return (u16.astype(np.uint32) << 16).view(np.float32)
    raise ValueError(f"Cannot decode ggml type {gtype} to f32")


def quantize_mmproj(src_path: str, dst_path: str):
    alignment = 32
    with open(src_path, "rb") as f:
        magic, ver, nt, nkv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF" or ver not in (2, 3):
            raise RuntimeError(f"Not a GGUF v2/v3 file: {src_path}")
        kv_start = f.tell()
        for _ in range(nkv):
            klen = struct.unpack("<Q", f.read(8))[0]
            key = f.read(klen).decode("utf-8", "replace")
            vtype = struct.unpack("<I", f.read(4))[0]
            if key == "general.alignment" and vtype == 4:
                alignment = struct.unpack("<I", f.read(4))[0]
            else:
                skip_gguf_value(f, vtype)
        kv_end = f.tell()
        f.seek(kv_start)
        kv_blob = f.read(kv_end - kv_start)

        src_tensors = []
        for _ in range(nt):
            nlen = struct.unpack("<Q", f.read(8))[0]
            name = f.read(nlen).decode("utf-8")
            nd = struct.unpack("<I", f.read(4))[0]
            ne = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            gtype = struct.unpack("<I", f.read(4))[0]
            off = struct.unpack("<Q", f.read(8))[0]
            src_tensors.append((name, nd, ne, gtype, off))

        pos = f.tell()
        src_data_off = (pos + alignment - 1) & ~(alignment - 1)

        out_entries = []  # (name, ne, gtype, bytes_payload)
        q_count = 0
        min_cos = 1.0
        for name, nd, ne, gtype, off in src_tensors:
            n_elems = 1
            for d in ne:
                n_elems *= d
            elem_b = {GGML_F32: 4, GGML_F16: 2, GGML_BF16: 2, GGML_F8_E4M3: 1}.get(gtype)
            if elem_b is None:
                raise RuntimeError(f"Unsupported input tensor type {gtype} on {name}")
            f.seek(src_data_off + off)
            raw = f.read(n_elems * elem_b)

            if should_quantize_tensor(name, nd, gtype):
                K, N = ne[0], ne[1]
                w = decode_raw_f32(raw, gtype, n_elems).reshape(N, K)
                q, sc = quantize_per_row_e4m3fn(w)
                rec = dequantize_per_row_e4m3fn(q, sc)
                cos = float(np.dot(w.ravel(), rec.ravel()) / (np.linalg.norm(w) * np.linalg.norm(rec) + 1e-12))
                min_cos = min(min_cos, cos)
                out_entries.append((name, [K, N], GGML_F8_E4M3, q.tobytes()))
                scale_name = name[:-7] + ".scale"
                out_entries.append((scale_name, [N], GGML_F32, sc.tobytes()))
                q_count += 1
            else:
                out_entries.append((name, ne, gtype, raw))

    # Write output GGUF atomically via temp file.
    tmp_path = dst_path + ".tmp"
    cur_off = 0
    offsets = []
    for _, _, _, payload in out_entries:
        offsets.append(cur_off)
        cur_off = (cur_off + len(payload) + alignment - 1) & ~(alignment - 1)

    with open(tmp_path, "wb") as out:
        out.write(struct.pack("<4sIQQ", b"GGUF", 3, len(out_entries), nkv))
        out.write(kv_blob)
        for (name, ne, gtype, _), off in zip(out_entries, offsets):
            nb = name.encode("utf-8")
            out.write(struct.pack("<Q", len(nb)))
            out.write(nb)
            out.write(struct.pack("<I", len(ne)))
            for d in ne:
                out.write(struct.pack("<Q", d))
            out.write(struct.pack("<IQ", gtype, off))
        hdr_end = out.tell()
        pad = ((hdr_end + alignment - 1) & ~(alignment - 1)) - hdr_end
        if pad:
            out.write(b"\x00" * pad)
        data_start = out.tell()
        for (_, _, _, payload), off in zip(out_entries, offsets):
            assert out.tell() - data_start == off
            out.write(payload)
            rem = ((len(payload) + alignment - 1) & ~(alignment - 1)) - len(payload)
            if rem:
                out.write(b"\x00" * rem)
    os.replace(tmp_path, dst_path)

    src_mib = os.path.getsize(src_path) / (1 << 20)
    dst_mib = os.path.getsize(dst_path) / (1 << 20)
    print(
        f"Wrote {dst_path}: {dst_mib:.1f} MiB (down from {src_mib:.1f} MiB, "
        f"saved {src_mib - dst_mib:.1f} MiB) | quantized {q_count} matrices | "
        f"min weight cos={min_cos:.6f}"
    )


def main():
    ap = argparse.ArgumentParser(description="Quantize mmproj GGUF to per-row F8_E4M3 + F32 .scale")
    ap.add_argument("src", help="Input BF16/F16/F32 mmproj GGUF")
    ap.add_argument("dst", help="Output F8_E4M3 mmproj GGUF")
    args = ap.parse_args()
    quantize_mmproj(args.src, args.dst)


if __name__ == "__main__":
    main()
