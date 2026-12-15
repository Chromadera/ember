"""Weight loaders for the Ember reference implementation.

All loaders expose the same canonical, HF-style tensor names (the ones in
``Qwen4ExpForCausalLM.state_dict()``).  The GGUF loader contains the *single*
name-mapping layer together with every converter transform, documented with
file:line evidence in ``ref/WEIGHT_MAP.md``.

Memory policy: the reference is fp32.  Big tables (token embeddings, lm_head,
the PLE n-gram table) and routed experts are never materialised whole for a
real checkpoint: they are dequantised in row/expert slices on demand.  Small
tensors are cached in a bounded LRU.
"""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .config import RefConfig


class UnsupportedQuantError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# ggml dequantisation helpers
# ---------------------------------------------------------------------------
def _dequant_q2_0(data: np.ndarray) -> np.ndarray:
    """ggml Q2_0: block = fp16 d + 16 B of 2-bit codes (64 values).

    gguf-py 0.19 as shipped with the pinned llama.cpp has no Q2_0 decoder.
    This mirrors ``dequantize_row_q2_0`` in
    llama.cpp (3cf03257) ggml/src/ggml-quants.c:439 and the block layout in
    ggml-common.h:187-192: code 00=-1, 01=0, 10=+1, 11=+2, low 2 bits first.
    """
    arr = np.ascontiguousarray(data, dtype=np.uint8)
    if arr.shape[-1] % 18 != 0:
        raise ValueError(f"Q2_0 row bytes {arr.shape[-1]} is not a multiple of 18")
    nblocks = arr.shape[-1] // 18
    flat = arr.reshape(-1, nblocks, 18)
    d = flat[..., 0:2].reshape(-1, 2).view(np.float16).astype(np.float32).reshape(flat.shape[0], nblocks)
    qs = flat[..., 2:18]  # uint8
    shifts = np.array([0, 2, 4, 6], dtype=np.uint8)
    codes = ((qs[..., :, None] >> shifts) & 0x03).reshape(flat.shape[0], nblocks, 64)
    values = (codes.astype(np.float32) - 1.0) * d[..., None]
    return values.reshape(*arr.shape[:-1], nblocks * 64)


def gguf_dequantize(data: np.ndarray, qtype: Any) -> np.ndarray:
    import gguf
    from gguf import quants

    if qtype == gguf.GGMLQuantizationType.Q2_0:
        return _dequant_q2_0(data)
    try:
        return quants.dequantize(np.ascontiguousarray(data), qtype)
    except NotImplementedError as exc:  # pragma: no cover - reported per tensor
        raise UnsupportedQuantError(f"gguf-py cannot dequantise {qtype.name}: {exc}") from exc


# ---------------------------------------------------------------------------
# NVFP4 / FP8 dequantisation (ModelOpt safetensors)
# ---------------------------------------------------------------------------
# E2M1 codebook, codes 0..7 then the negative codes 8..15 (sign bit = bit 3).
_E2M1 = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _to_fp32(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.bfloat16:
        return t.float()
    if t.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        return t.float()
    if t.dtype == torch.uint8:
        return t
    return t.float()


def unpack_nvfp4_nibbles(packed: torch.Tensor) -> torch.Tensor:
    """[..., in/2] uint8 -> [..., in] codes (low nibble first)."""
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    codes = torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    return codes.long()


def nvfp4_dequant(packed: torch.Tensor, scale: torch.Tensor, scale2: torch.Tensor) -> torch.Tensor:
    """ModelOpt NVFP4: E2M1 code * block scale (per 16) * per-tensor scale2."""
    codes = unpack_nvfp4_nibbles(packed.to(torch.uint8))
    values = _E2M1[codes]
    if scale.dtype == torch.uint8:
        scale = scale.view(torch.float8_e4m3fn)
    scale = scale.float()
    while scale.ndim < values.ndim:
        scale = scale.unsqueeze(0)
    # one scale per 16 consecutive values on the last axis
    scale = scale.repeat_interleave(16, dim=-1)
    scale = scale[..., : values.shape[-1]]
    scale2 = _to_fp32(scale2).float()
    while scale2.ndim < values.ndim:
        scale2 = scale2.unsqueeze(-1)
    return values * scale * scale2


def fp8_block_dequant(
    weight: torch.Tensor, scale_inv: torch.Tensor, block_size: int = 128
) -> torch.Tensor:
    """FP8 E4M3 with 128x128 block scales; dequant = w * scale_inv.

    ``scale_inv`` has shape [ceil(out/128), ceil(in/128)] in every Qwen FP8
    release (``weight_block_size`` [128, 128]).
    """
    w = weight.float()
    s = scale_inv.float()
    out_f, in_f = w.shape[-2], w.shape[-1]
    rows, cols = s.shape[-2], s.shape[-1]
    if rows != (out_f + block_size - 1) // block_size or cols != (
        in_f + block_size - 1
    ) // block_size:
        raise ValueError(
            f"FP8 block scale shape {tuple(s.shape)} does not match a {block_size}x{block_size} "
            f"grid over {tuple(w.shape)}"
        )
    s = s.repeat_interleave(block_size, dim=-2).repeat_interleave(block_size, dim=-1)
    s = s[..., :out_f, :in_f]
    return w * s


def fp8_tensor_dequant(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return weight.float() * scale.float()


# ---------------------------------------------------------------------------
# canonical WeightSource interface
# ---------------------------------------------------------------------------
class WeightSource:
    """Canonical-named fp32 weights with specialised big-tensor paths."""

    def get(self, name: str) -> torch.Tensor:
        raise NotImplementedError

    # -- folded (1 + w) gamma for Qwen4ExpTextRMSNorm -----------------
    def gamma(self, name: str) -> torch.Tensor:
        return 1.0 + self.get(name).float()

    # -- GDN decay coefficient: -exp(A_log) --------------------------
    def a_coeff(self, layer_idx: int) -> torch.Tensor:
        a_log = self.get(f"model.layers.{layer_idx}.linear_attn.A_log")
        return -a_log.float().exp()

    def embed_rows(self, name: str, ids: torch.Tensor) -> torch.Tensor:
        table = self.get(name)
        flat = ids.reshape(-1)
        out = table.index_select(0, flat)
        return out.reshape(*ids.shape, table.shape[-1])

    def lm_head_logits(self, name: str, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden, self.get(name))

    def expert(
        self,
        layer_idx: int,
        expert_idx: int,
        *,
        name_prefix: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p = name_prefix or f"model.layers.{layer_idx}.mlp"
        gate_up = self.get(f"{p}.experts.gate_up_proj")
        down = self.get(f"{p}.experts.down_proj")
        return gate_up[expert_idx], down[expert_idx]


class EagerWeights(WeightSource):
    """In-memory dict of fp32 tensors (tiny tests, synthetic GGUF/safetensors)."""

    def __init__(self, tensors: dict[str, torch.Tensor]):
        self.tensors = {k: v.detach().float().contiguous() for k, v in tensors.items()}

    def get(self, name: str) -> torch.Tensor:
        if name not in self.tensors:
            raise KeyError(f"missing tensor {name}")
        return self.tensors[name]

    def keys(self) -> Iterable[str]:
        return self.tensors.keys()


# ---------------------------------------------------------------------------
# HF safetensors loader (BF16 / FP8 block / ModelOpt NVFP4)
# ---------------------------------------------------------------------------
class SafetensorsWeights(WeightSource):
    def __init__(
        self,
        path: str | Path,
        cfg: RefConfig | None = None,
        *,
        cache_bytes: int = 2 << 30,
        big_tensor_guard: int = 64 << 20,
    ):
        from safetensors import safe_open

        self._safe_open = safe_open
        path = Path(path)
        if path.is_dir():
            index = path / "model.safetensors.index.json"
            if not index.exists():
                cands = sorted(path.glob("*.safetensors.index.json"))
                index = cands[0] if cands else None
            if index is not None and index.exists():
                self.weight_map = json.loads(index.read_text())["weight_map"]
                self.files = {path / f for f in set(self.weight_map.values())}
            else:
                self.weight_map = None
                self.files = set(path.glob("*.safetensors"))
        else:
            self.weight_map = None
            self.files = {path}
        if not self.files:
            raise FileNotFoundError(f"no safetensors files under {path}")
        self.paths = {p.name: p for p in self.files}
        self._handles: dict[str, Any] = {}
        self._key_cache: set[str] | None = None
        self.cfg = cfg
        self.cache_bytes = cache_bytes
        self.big_tensor_guard = big_tensor_guard
        self._cache: OrderedDict[str, torch.Tensor] = OrderedDict()

    # -- low level ------------------------------------------------------
    def _handle(self, filename: str):
        if filename not in self._handles:
            self._handles[filename] = self._safe_open(
                str(self.paths[filename]), framework="pt", device="cpu"
            )
        return self._handles[filename]

    @staticmethod
    def _scale_candidates(name: str, kind: str) -> list[str]:
        """ModelOpt naming: ``X.weight`` -> ``X.weight_scale`` / ``X.weight_scale_2``.

        Packed expert parameters (``...gate_up_proj``) have no ``.weight``
        suffix, so also try the parameter name itself.
        """
        base = name[: -len(".weight")] if name.endswith(".weight") else name
        alt = kind[len("weight_") :] if kind.startswith("weight_") else kind
        return [f"{base}.{kind}", f"{base}_{alt}"]

    def _has_scale(self, name: str, kind: str) -> str | None:
        keys = self._keys()
        for cand in self._scale_candidates(name, kind):
            if cand in keys:
                return cand
        return None

    def _keys(self) -> set[str]:
        if self._key_cache is None:
            keys: set[str] = set()
            if self.weight_map is not None:
                keys.update(self.weight_map)
            else:
                for f in self.files:
                    with self._safe_open(str(f), framework="pt", device="cpu") as h:
                        keys.update(h.keys())
            self._key_cache = keys
        return self._key_cache

    def has(self, name: str) -> bool:
        return name in self._keys()

    def _file_for(self, name: str) -> str:
        if self.weight_map is not None:
            try:
                return self.weight_map[name]
            except KeyError as exc:
                raise KeyError(f"missing tensor {name}") from exc
        for f in self.files:
            with self._safe_open(str(f), framework="pt", device="cpu") as h:
                if name in h.keys():
                    return f.name
        raise KeyError(f"missing tensor {name}")

    def _raw(self, name: str) -> torch.Tensor:
        filename = self._file_for(name)
        return self._handle(filename).get_tensor(name)

    def _slice(self, name: str):
        filename = self._file_for(name)
        return self._handle(filename).get_slice(name)

    # -- quantisation detection ----------------------------------------
    def _kind_of(self, name: str) -> str | None:
        if self._has_scale(name, "weight_scale_2"):
            return "nvfp4"
        if name + "_scale_inv" in self._keys():
            return "fp8_block"
        if self._has_scale(name, "weight_scale"):
            return "fp8_tensor"
        return None

    def _quant_kind(self, name: str) -> str | None:
        kind = self._kind_of(name)
        if kind == "fp8_tensor":
            dtype = self._slice(name).get_dtype()
            if dtype not in ("F8_E4M3", "F8_E5M2", torch.float8_e4m3fn, torch.float8_e5m2):
                return None
        return kind

    def _dequant(self, name: str, weight: torch.Tensor | None = None) -> torch.Tensor:
        kind = self._quant_kind(name)
        if kind is None:
            w = self._raw(name) if weight is None else weight
            return _to_fp32(w).float()
        if weight is None:
            weight = self._raw(name)
        if kind == "nvfp4":
            scale = self._raw(self._has_scale(name, "weight_scale"))
            scale2 = self._raw(self._has_scale(name, "weight_scale_2"))
            return nvfp4_dequant(weight, scale, scale2)
        if kind == "fp8_block":
            scale_inv = self._raw(name + "_scale_inv")
            return fp8_block_dequant(weight, scale_inv)
        if kind == "fp8_tensor":
            scale = self._raw(self._has_scale(name, "weight_scale"))
            return fp8_tensor_dequant(weight, scale)
        raise AssertionError(kind)

    # -- public ---------------------------------------------------------
    def _put_cache(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        nbytes = tensor.numel() * tensor.element_size()
        if nbytes > self.big_tensor_guard:
            return tensor
        self._cache[name] = tensor
        self._cache.move_to_end(name)
        total = sum(t.numel() * t.element_size() for t in self._cache.values())
        while total > self.cache_bytes and len(self._cache) > 1:
            _, old = self._cache.popitem(last=False)
            total -= old.numel() * old.element_size()
        return tensor

    def get(self, name: str) -> torch.Tensor:
        if name in self._cache:
            self._cache.move_to_end(name)
            return self._cache[name]
        shape = self._slice(name).get_shape()
        kind = self._kind_of(name)
        elements = int(np.prod(shape))
        if kind == "nvfp4":
            elements *= 2
        if elements > self.big_tensor_guard:
            raise MemoryError(
                f"{name} has {elements} elements; use embed_rows/lm_head_logits/expert"
            )
        tensor = self._dequant(name)
        return self._put_cache(name, tensor)

    def embed_rows(self, name: str, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1).long()
        kind = self._kind_of(name)
        # Row-gather in contiguous runs so PySafeSlice only sees basic slices,
        # then dequantise just those rows (never the whole table).  Requested
        # ids are chunked by sorted unique id; each chunk loads the contiguous
        # id range that covers it, and the mapping below points back into it.
        uniq = torch.unique(flat, sorted=True)
        sl = self._slice(name)
        chunk = 4096
        gathered = []
        chunk_starts = []
        table_rows = 0
        for a in range(0, uniq.numel(), chunk):
            lo = int(uniq[a])
            hi = int(uniq[min(a + chunk, uniq.numel()) - 1]) + 1
            rows = self._dequant_rows(name, lo, hi)
            chunk_starts.append(table_rows)
            table_rows += rows.shape[0]
            gathered.append(rows)
        table = torch.cat(gathered, dim=0)
        j = torch.searchsorted(uniq, flat)
        c = torch.div(j, chunk, rounding_mode="floor")
        offsets = torch.tensor(chunk_starts, dtype=torch.long)[c]
        row = offsets + (flat - uniq[c * chunk])
        out = table.index_select(0, row)
        return out.reshape(*ids.shape, out.shape[-1])

    def _dequant_rows(self, name: str, lo: int, hi: int) -> torch.Tensor:
        """Dequantise rows [lo, hi) of a 2-D tensor, slicing scales too."""
        kind = self._quant_kind(name)
        sl = self._slice(name)
        if kind == "nvfp4":
            w = sl[lo:hi]
            scale = self._raw(self._has_scale(name, "weight_scale"))[lo:hi]
            scale2 = self._raw(self._has_scale(name, "weight_scale_2"))
            return nvfp4_dequant(w, scale, scale2)
        if kind == "fp8_block":
            lo0 = (lo // 128) * 128
            hi0 = ((hi + 127) // 128) * 128
            w = sl[lo0:hi0]
            scale_inv = self._raw(name + "_scale_inv")[lo0 // 128 : (hi0 + 127) // 128]
            out = fp8_block_dequant(w, scale_inv)
            return out[lo - lo0 : hi - lo0]
        if kind == "fp8_tensor":
            scale = self._raw(self._has_scale(name, "weight_scale"))
            return fp8_tensor_dequant(sl[lo:hi], scale)
        return _to_fp32(sl[lo:hi]).float()

    def _expert_slice(self, name: str, expert_idx: int, kind: str | None) -> torch.Tensor:
        # PySafeSlice supports a basic index, so one expert is loaded at a time.
        w = self._slice(name)[expert_idx]
        if kind is None:
            return _to_fp32(w).float()
        if kind == "nvfp4":
            scale = self._raw(self._has_scale(name, "weight_scale"))[expert_idx]
            scale2 = self._raw(self._has_scale(name, "weight_scale_2"))
            if scale2.ndim:
                scale2 = scale2[expert_idx]
            return nvfp4_dequant(w, scale, scale2)
        if kind == "fp8_block":
            scale_inv = self._raw(name + "_scale_inv")[expert_idx]
            return fp8_block_dequant(w, scale_inv)
        scale = self._raw(self._has_scale(name, "weight_scale"))
        if scale.ndim:
            scale = scale[expert_idx]
        return fp8_tensor_dequant(w, scale)

    def expert(
        self,
        layer_idx: int,
        expert_idx: int,
        *,
        name_prefix: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p = name_prefix or f"model.layers.{layer_idx}.mlp"
        gu_name = f"{p}.experts.gate_up_proj"
        dn_name = f"{p}.experts.down_proj"
        if gu_name in self._keys():
            gu = self._expert_slice(gu_name, expert_idx, self._quant_kind(gu_name))
            dn = self._expert_slice(dn_name, expert_idx, self._quant_kind(dn_name))
            return gu, dn
        # Some ModelOpt exports store one tensor per expert.
        base = f"{p}.experts.{expert_idx}"
        gate = self._dequant(f"{base}.gate_proj.weight")
        up = self._dequant(f"{base}.up_proj.weight")
        down = self._dequant(f"{base}.down_proj.weight")
        return torch.cat([gate, up], dim=0), down

    def lm_head_logits(self, name: str, hidden: torch.Tensor) -> torch.Tensor:
        kind = self._quant_kind(name)
        # Dequantise the head in row chunks (even BF16 heads are 0.6 B params)
        # to respect the RSS cap.
        filename = self._file_for(name)
        with self._safe_open(str(self.paths[filename]), framework="pt", device="cpu") as h:
            shape = h.get_slice(name).get_shape()
        vocab = shape[0]
        in_dim = shape[1] if len(shape) == 2 else shape[-1]
        if kind == "nvfp4":
            in_dim *= 2
            scale2 = self._raw(self._has_scale(name, "weight_scale_2"))
            scale = self._raw(self._has_scale(name, "weight_scale"))
        elif kind == "fp8_block":
            scale_inv = self._raw(name + "_scale_inv")
        elif kind == "fp8_tensor":
            scale = self._raw(self._has_scale(name, "weight_scale"))
        out = hidden.new_empty(*hidden.shape[:-1], vocab)
        sl = self._slice(name)
        chunk = 16384
        for a in range(0, vocab, chunk):
            b = min(a + chunk, vocab)
            w = sl[a:b]
            if kind == "nvfp4":
                s2 = scale2
                while s2.ndim > 1:
                    s2 = s2.squeeze(0)
                w = nvfp4_dequant(w, scale[a:b], s2)
            elif kind == "fp8_block":
                w = fp8_block_dequant(w, scale_inv[a // 128 : (b + 127) // 128])
            elif kind == "fp8_tensor":
                w = fp8_tensor_dequant(w, scale)
            else:
                w = _to_fp32(w).float()
            out[..., a:b] = F.linear(hidden, w)
        return out


# ---------------------------------------------------------------------------
# GGUF loader
# ---------------------------------------------------------------------------
def _split_paths(path: str | Path) -> list[Path]:
    path = Path(path)
    if path.is_dir():
        return sorted(path.glob("*.gguf"))
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", path.name)
    if m:
        n = int(m.group(2))
        base = path.name[: m.start()]
        paths = [path.with_name(f"{base}-{i:05d}-of-{n:05d}.gguf") for i in range(1, n + 1)]
        missing = [p for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"missing GGUF shard(s): {missing}")
        return paths
    return [path]


class GgufWeights(WeightSource):
    """GGUF tensors, dequantised on demand, presented as canonical HF tensors."""

    def __init__(
        self,
        path: str | Path | Sequence[str | Path],
        cfg: RefConfig,
        *,
        cache_bytes: int = 1 << 30,
        big_tensor_guard: int = 64 << 20,
        strict: bool = True,
    ):
        import gguf

        self._gguf = gguf
        self.cfg = cfg
        if isinstance(path, (str, Path)):
            paths = _split_paths(path)
        else:
            paths = [Path(p) for p in path]
        self.paths = paths
        self.readers = [gguf.GGUFReader(str(p)) for p in paths]
        self.tensors: dict[str, Any] = {}
        for r in self.readers:
            for t in r.tensors:
                self.tensors[t.name] = t
        self.strict = strict
        self.cache_bytes = cache_bytes
        self.big_tensor_guard = big_tensor_guard
        self._cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self.skipped: list[dict[str, str]] = []
        self.quant_counts: dict[str, int] = {}
        self.fallback_quants: dict[str, int] = {}

    # -- names -----------------------------------------------------------
    def has(self, gguf_name: str) -> bool:
        return gguf_name in self.tensors

    def _tensor(self, gguf_name: str):
        try:
            return self.tensors[gguf_name]
        except KeyError as exc:
            raise KeyError(f"GGUF tensor {gguf_name} is missing") from exc

    def _raw(self, gguf_name: str) -> np.ndarray:
        return self._tensor(gguf_name).data

    def _dequant(self, gguf_name: str, raw: np.ndarray | None = None) -> torch.Tensor:
        import gguf as _gguf

        t = self._tensor(gguf_name)
        name = t.tensor_type.name
        self.quant_counts[name] = self.quant_counts.get(name, 0) + 1
        if t.tensor_type == _gguf.GGMLQuantizationType.Q2_0:
            self.fallback_quants[name] = self.fallback_quants.get(name, 0) + 1
        data = t.data if raw is None else raw
        arr = gguf_dequantize(np.asarray(data), t.tensor_type)
        return torch.from_numpy(np.ascontiguousarray(arr).copy()).float()

    # -- transforms ------------------------------------------------------
    def _v_inverse(self, vec: torch.Tensor, head_dim: int) -> torch.Tensor:
        """Undo the converter's grouped->tiled V-head permutation.

        Operates on groups of ``head_dim`` rows of the first axis and keeps any
        trailing dimensions (a plain weight row slice is [rows, in_features]).
        """
        cfg = self.cfg
        n_k = cfg.linear_num_key_heads
        r = cfg.num_v_per_k
        tail = vec.shape[1:]
        x = vec.reshape(r, n_k, head_dim, *tail)
        perm = (1, 0, 2) + tuple(range(3, 3 + len(tail)))
        x = x.permute(*perm).contiguous().reshape(vec.shape)
        return x

    def _reorder_qkv_rows(self, w: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        q_dim = cfg.key_dim
        k_dim = cfg.key_dim
        q = w[:q_dim]
        k = w[q_dim : q_dim + k_dim]
        v = self._v_inverse(w[q_dim + k_dim :], cfg.linear_value_head_dim)
        return torch.cat([q, k, v], dim=0)

    def _reorder_columns(self, w: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        hd = cfg.linear_value_head_dim
        r = cfg.num_v_per_k
        n_k = cfg.linear_num_key_heads
        cols = w.shape[1]
        x = w.reshape(w.shape[0], r, n_k, hd)
        x = x.permute(0, 2, 1, 3).contiguous().reshape(w.shape[0], cols)
        return x

    def _gamma(self, gguf_name: str) -> torch.Tensor:
        return self._dequant(gguf_name) - 1.0

    # -- big-tensor paths -------------------------------------------------
    def embed_rows(self, canonical: str, ids: torch.Tensor) -> torch.Tensor:
        if canonical.endswith("ple.ple_embedding.ngram_embedding.weight"):
            name = "per_layer_token_embd.weight"
        else:
            name = "token_embd.weight"
        t = self._tensor(name)
        flat = ids.reshape(-1).long().numpy()
        raw = np.asarray(t.data[flat])
        out = self._dequant(name, raw)
        return out.reshape(*ids.shape, out.shape[-1])

    def lm_head_logits(self, canonical: str, hidden: torch.Tensor) -> torch.Tensor:
        name = "output.weight" if self.has("output.weight") else "token_embd.weight"
        t = self._tensor(name)
        raw = t.data
        vocab = raw.shape[0]
        out = hidden.new_empty(*hidden.shape[:-1], vocab)
        chunk = 16384
        for a in range(0, vocab, chunk):
            b = min(a + chunk, vocab)
            w = self._dequant(name, np.asarray(raw[a:b]))
            out[..., a:b] = F.linear(hidden, w)
        return out

    def expert(
        self,
        layer_idx: int,
        expert_idx: int,
        *,
        name_prefix: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p = name_prefix or f"model.layers.{layer_idx}.mlp"
        if p.startswith("mtp.layers."):
            parts = p.split(".")
            if len(parts) < 4 or parts[2] != "0":
                raise KeyError(f"RefConfig supports the single MTP layer 0, got {p}")
            base = self._mtp_blk
        else:
            m = re.match(r"model\.layers\.(\d+)\.mlp$", p)
            if m is None:
                raise KeyError(f"unmapped expert prefix {p}")
            base = f"blk.{int(m.group(1))}"
        g = self._dequant(f"{base}.ffn_gate_exps.weight", np.asarray(self._raw(f"{base}.ffn_gate_exps.weight")[expert_idx]))
        u = self._dequant(f"{base}.ffn_up_exps.weight", np.asarray(self._raw(f"{base}.ffn_up_exps.weight")[expert_idx]))
        d = self._dequant(f"{base}.ffn_down_exps.weight", np.asarray(self._raw(f"{base}.ffn_down_exps.weight")[expert_idx]))
        return torch.cat([g, u], dim=0), d

    # -- MTP helpers ------------------------------------------------------
    @property
    def _mtp_blk(self) -> str:
        return f"blk.{self.cfg.mtp_layer_index}"

    def _pick(self, *names: str) -> str:
        for name in names:
            if self.has(name):
                return name
        raise KeyError(f"none of the MTP tensors exist: {names}")

    def _resolve_mtp(self, name: str) -> str:
        idx = self.cfg.mtp_layer_index
        p = f"blk.{idx}"
        if name.startswith("mtp.layers.0."):
            rest = name[len("mtp.layers.0."):]
            return self._resolve(f"model.layers.{idx}.{rest}")
        if name == "mtp.pre_fc_norm_embedding.weight":
            return f"{p}.nextn.enorm.weight"
        if name == "mtp.pre_fc_norm_hidden.weight":
            return f"{p}.nextn.hnorm.weight"
        if name.startswith("mtp.hyper_connection_mixer."):
            tail = name[len("mtp.hyper_connection_mixer."):]
            if tail == "hc_norm.weight":
                return self._pick(
                    f"{p}.nextn.hc_head_norm.weight",
                    f"{p}.nextn.shared_head_norm.weight",  # 2026-09 export
                )
            # Only the 2026-09 standalone export kept the mixer's own down/up
            # at the top level; never fall back to a trunk-only file's mixer.
            old_names = self.has(f"{p}.nextn.shared_head_norm.weight")
            if tail == "input_mix_weight_down.weight":
                return self._pick(
                    f"{p}.nextn.hc_head_down.weight",
                    *(["output_hc_down.weight"] if old_names else []),
                )
            if tail == "input_mix_weight_up.weight":
                return self._pick(
                    f"{p}.nextn.hc_head_up.weight",
                    *(["output_hc_up.weight"] if old_names else []),
                )
            raise KeyError(f"unmapped MTP mixer tensor {name}")
        if name in ("mtp.fc_embedding.weight", "mtp.fc_hidden.weight"):
            return f"{p}.nextn.eh_proj.weight"
        raise KeyError(f"unmapped MTP tensor {name}")

    # -- canonical -> gguf mapping ---------------------------------------
    def _resolve(self, name: str) -> str:
        if name == "model.embed_tokens.weight":
            return "token_embd.weight"
        if name == "lm_head.weight":
            return "output.weight" if self.has("output.weight") else "token_embd.weight"
        if name.startswith("mtp."):
            return self._resolve_mtp(name)
        if name.startswith("model.hyper_connection_mixer."):
            tail = name[len("model.hyper_connection_mixer."):]
            mp = {
                "hc_norm.weight": "output_hc_norm.weight",
                "input_mix_weight_down.weight": "output_hc_down.weight",
                "input_mix_weight_up.weight": "output_hc_up.weight",
            }
            if tail not in mp:
                raise KeyError(f"unmapped mixer tensor {name}")
            return mp[tail]

        m = re.match(r"model\.layers\.(\d+)\.(.+)$", name)
        if not m:
            raise KeyError(f"unmapped tensor {name}")
        layer, rest = int(m.group(1)), m.group(2)
        p = f"blk.{layer}"

        if rest.startswith("linear_attn."):
            sub = rest[len("linear_attn."):]
            mp = {
                "in_proj_qkv.weight": p + ".attn_qkv.weight",
                "in_proj_z.weight": p + ".attn_gate.weight",
                "in_proj_a.weight": p + ".ssm_alpha.weight",
                "in_proj_b.weight": p + ".ssm_beta.weight",
                "in_proj_a.bias": None,
                "conv1d.weight": p + ".ssm_conv1d.weight",
                "dt_bias": p + ".ssm_dt.bias",
                "A_log": p + ".ssm_a",
                "norm.weight": p + ".ssm_norm.weight",
                "out_proj.weight": p + ".ssm_out.weight",
            }
            if sub not in mp or mp[sub] is None:
                raise KeyError(f"unmapped linear_attn tensor {name}")
            return mp[sub]

        if rest.startswith("self_attn."):
            sub = rest[len("self_attn."):]
            mp = {
                "q_proj.weight": p + ".attn_q.weight",
                "k_proj.weight": p + ".attn_k.weight",
                "v_proj.weight": p + ".attn_v.weight",
                "o_proj.weight": p + ".attn_output.weight",
                "q_norm.weight": p + ".attn_q_norm.weight",
                "k_norm.weight": p + ".attn_k_norm.weight",
            }
            if sub in mp:
                return mp[sub]
            if sub == "indexer.index_qk_proj.weight":
                return p + ".indexer.q_proj.weight"  # k part handled in get()
            if sub == "indexer.q_layernorm.weight":
                return p + ".indexer.q_norm.weight"
            if sub == "indexer.k_layernorm.weight":
                return p + ".indexer.k_norm.weight"
            raise KeyError(f"unmapped self_attn tensor {name}")

        if rest.startswith("mlp."):
            sub = rest[len("mlp."):]
            mp = {
                "gate.weight": p + ".ffn_gate_inp.weight",
                "shared_expert.gate_proj.weight": p + ".ffn_gate_shexp.weight",
                "shared_expert.up_proj.weight": p + ".ffn_up_shexp.weight",
                "shared_expert.down_proj.weight": p + ".ffn_down_shexp.weight",
                "shared_expert_gate.weight": p + ".ffn_gate_inp_shexp.weight",
                "experts.gate_up_proj": p + ".ffn_gate_exps.weight",
                "experts.down_proj": p + ".ffn_down_exps.weight",
            }
            if sub not in mp:
                raise KeyError(f"unmapped mlp tensor {name}")
            return mp[sub]

        if rest.startswith("attn_hyper_connection.") or rest.startswith("mlp_hyper_connection."):
            hc, tail = rest.split(".", 1)
            tag = "hc_attn" if hc == "attn_hyper_connection" else "hc_ffn"
            mp = {
                "hc_norm.weight": f"{p}.{tag}_norm.weight",
                "input_mix_weight_down.weight": f"{p}.{tag}_down.weight",
                "input_mix_weight_up.weight": f"{p}.{tag}_up.weight",
                "block_inject_weight.weight": f"{p}.{tag}_inject.weight",
            }
            if tail not in mp:
                raise KeyError(f"unmapped hyper-connection tensor {name}")
            return mp[tail]

        if rest.startswith("ple."):
            sub = rest[len("ple."):]
            mp = {
                "key_proj.weight": p + ".ple_key.weight",
                "value_proj.weight": p + ".ple_value.weight",
                "norm_key.weight": p + ".ple_norm_key.weight",
                "norm_query.weight": p + ".ple_norm_query.weight",
                "norm_conv.weight": p + ".ple_norm_conv.weight",
                "conv1d.weight": p + ".ple_conv1d.weight",
                "ple_embedding.ngram_embedding.weight": "per_layer_token_embd.weight",
            }
            if sub not in mp:
                raise KeyError(f"unmapped PLE tensor {name}")
            return mp[sub]

        raise KeyError(f"unmapped tensor {name}")

    def needs_gamma(self, name: str) -> bool:
        """True when the GGUF tensor already stores the folded (1 + w) gamma."""
        if name.endswith(".A_log") or name.endswith(".dt_bias"):
            return False
        return name.endswith("norm.weight") or name.endswith("layernorm.weight")

    # -- get() ------------------------------------------------------------
    def _cache_put(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        nbytes = tensor.numel() * tensor.element_size()
        if nbytes > self.big_tensor_guard:
            return tensor
        self._cache[name] = tensor
        self._cache.move_to_end(name)
        total = sum(t.numel() * t.element_size() for t in self._cache.values())
        while total > self.cache_bytes and len(self._cache) > 1:
            _, old = self._cache.popitem(last=False)
            total -= old.numel() * old.element_size()
        return tensor

    def get(self, name: str) -> torch.Tensor:
        if name in self._cache:
            self._cache.move_to_end(name)
            return self._cache[name]

        # The 2026-09 export stores the MTP final mixer's norm as the *raw*
        # w under `nextn.shared_head_norm` (current files store the folded
        # gamma under `nextn.hc_head_norm`).  Fold the +1 for the old name.
        if name == "mtp.hyper_connection_mixer.hc_norm.weight":
            src = self._resolve(name)
            tensor = self._dequant(src)
            if src.endswith("shared_head_norm.weight"):
                tensor = tensor + 1.0
            return self._cache_put(name, tensor)

        # The converter writes fc_embedding and fc_hidden as one stacked
        # eh_proj = [fc_embedding | fc_hidden] (torch [H, 2H]); split it back.
        if name in ("mtp.fc_embedding.weight", "mtp.fc_hidden.weight"):
            eh = self._dequant(f"{self._mtp_blk}.nextn.eh_proj.weight")
            half = eh.shape[1] // 2
            tensor = eh[:, :half] if name.endswith("fc_embedding.weight") else eh[:, half:]
            return self._cache_put(name, tensor)

        # MTP layer tensors share the trunk's block mapping; layer 0 of the
        # MTP always lives at the checkpoint's MTP block index.
        if name.startswith("mtp.layers."):
            parts = name.split(".", 3)
            if len(parts) != 4 or parts[2] != "0":
                raise KeyError(f"RefConfig supports the single MTP layer 0, got {name}")
            translated = f"model.layers.{self.cfg.mtp_layer_index}.{parts[3]}"
            tensor = self.get(translated)
            return self._cache_put(name, tensor)

        # experts, tables and the head are only reachable through the slices
        big = (
            name.endswith("mlp.experts.gate_up_proj")
            or name.endswith("mlp.experts.down_proj")
            or name.endswith("ple.ple_embedding.ngram_embedding.weight")
            or name.endswith("model.embed_tokens.weight")
            or name.endswith("lm_head.weight")
        )
        if big:
            raise MemoryError(
                f"{name} is a large tensor; use embed_rows/lm_head_logits/expert instead"
            )

        m = re.match(r"model\.layers\.(\d+)\.(linear_attn|self_attn|mlp|attn_hyper_connection|mlp_hyper_connection|ple)\.(.+)$", name)
        layer = int(m.group(1)) if m else None
        sub = m.group(2) if m else None
        rest = m.group(3) if m else None

        if name.endswith("self_attn.indexer.index_qk_proj.weight"):
            q = self._dequant(f"blk.{layer}.indexer.q_proj.weight")
            k = self._dequant(f"blk.{layer}.indexer.k_proj.weight")
            tensor = torch.cat([q, k], dim=0)
        elif name.endswith("linear_attn.conv1d.weight"):
            conv = self._dequant(f"blk.{layer}.ssm_conv1d.weight")
            qk_channels = 2 * self.cfg.key_dim
            conv = torch.cat(
                [
                    conv[:qk_channels],
                    self._v_inverse(conv[qk_channels:], self.cfg.linear_value_head_dim),
                ],
                dim=0,
            )
            tensor = conv.unsqueeze(1)
        elif name.endswith("ple.conv1d.weight"):
            tensor = self._dequant(f"blk.{layer}.ple_conv1d.weight").unsqueeze(1)
        elif name.endswith("shared_expert_gate.weight"):
            tensor = self._dequant(f"blk.{layer}.ffn_gate_inp_shexp.weight").reshape(1, -1)
        elif name.endswith("norm.weight") and sub != "linear_attn":
            # every 1+w RMSNorm in GGUF already stores the folded gamma
            tensor = self._dequant(self._resolve(name))
        elif name.endswith("indexer.q_layernorm.weight") or name.endswith("indexer.k_layernorm.weight"):
            tensor = self._dequant(self._resolve(name))
        elif name.endswith("ple.norm_key.weight") or name.endswith("ple.norm_query.weight") or name.endswith("ple.norm_conv.weight"):
            tensor = self._dequant(self._resolve(name))
        elif name.endswith(".A_log"):
            a = self._v_inverse(self._dequant(f"blk.{layer}.ssm_a"), 1)
            tensor = torch.log(-a)
        elif name.endswith("linear_attn.in_proj_qkv.weight"):
            tensor = self._reorder_qkv_rows(self._dequant(f"blk.{layer}.attn_qkv.weight"))
        elif name.endswith("linear_attn.in_proj_z.weight"):
            tensor = self._v_inverse(self._dequant(f"blk.{layer}.attn_gate.weight"), self.cfg.linear_value_head_dim).reshape(-1, self.cfg.hidden_size)
        elif name.endswith("linear_attn.in_proj_a.weight") or name.endswith("linear_attn.in_proj_b.weight"):
            n = "ssm_alpha" if name.endswith("in_proj_a.weight") else "ssm_beta"
            tensor = self._v_inverse(self._dequant(f"blk.{layer}.{n}.weight"), 1).reshape(self.cfg.linear_num_value_heads, self.cfg.hidden_size)
        elif name.endswith("linear_attn.dt_bias"):
            tensor = self._v_inverse(self._dequant(f"blk.{layer}.ssm_dt.bias"), 1)
        elif name.endswith("linear_attn.out_proj.weight"):
            tensor = self._reorder_columns(self._dequant(f"blk.{layer}.ssm_out.weight"))
        elif name.endswith("linear_attn.norm.weight"):
            tensor = self._dequant(f"blk.{layer}.ssm_norm.weight")
        else:
            gguf_name = self._resolve(name)
            tensor = self._dequant(gguf_name)
        return self._cache_put(name, tensor)

    def gamma(self, name: str) -> torch.Tensor:
        return self.get(name)

    def a_coeff(self, layer_idx: int) -> torch.Tensor:
        # GGUF stores ssm_a = -exp(A_log) directly (already in tiled V order);
        # do not round-trip log/exp, just undo the head permutation.
        return self._v_inverse(self._dequant(f"blk.{layer_idx}.ssm_a"), 1)


def open_weights(source: str | Path | WeightSource, cfg: RefConfig) -> WeightSource:
    if isinstance(source, WeightSource):
        return source
    p = Path(source)
    if p.is_dir():
        if any(p.glob("*.gguf")):
            return GgufWeights(p, cfg)
        return SafetensorsWeights(p, cfg)
    if p.suffix == ".gguf":
        return GgufWeights(p, cfg)
    if p.suffix == ".safetensors":
        return SafetensorsWeights(p, cfg)
    raise ValueError(f"unrecognised weights source {source}")


def load_state_dict_weights(model: Any, cfg: RefConfig) -> EagerWeights:
    """Copy a live HF module's state_dict into an EagerWeights."""
    sd = {k: v.detach() for k, v in model.state_dict().items()}
    return EagerWeights(sd)
