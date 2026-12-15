"""Configuration for the Ember reference implementation of the Qwen4-Exp family.

One dataclass holds every hyper-parameter needed by the forward pass.  It can
be built from three sources:

  * ``RefConfig.from_hf``      -- an HF ``Qwen4ExpTextConfig`` (object or the
    ``text_config`` block of a ``config.json``).
  * ``RefConfig.from_gguf``    -- the ``qwen4exp.*`` metadata of a real GGUF.
  * direct construction        -- used by the tiny parity tests.

Two defaults are deliberately *not* part of the checkpoints and must be set
here: ``seed=1234`` (the PLE hash seed) and ``norm_topk_prob=True`` (the router
renormalisation that both Qwen3.8-Flash-Next and Qwen4-35B-A3B use).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# PLE hash constants (copied verbatim from
# transformers/models/qwen4_exp/modeling_qwen4_exp.py 5.23/5.26)
# ---------------------------------------------------------------------------
_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def build_layer_multipliers(unigram_vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int) -> list[int]:
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return multipliers


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


@dataclass
class RefConfig:
    # --- text model shape -------------------------------------------------
    vocab_size: int = 248320
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    rms_norm_eps: float = 1e-6
    hidden_act: str = "silu"
    max_position_embeddings: int = 32768
    attention_bias: bool = False
    attention_dropout: float = 0.0
    tie_word_embeddings: bool = False
    init_std: float = 0.02

    # --- GatedDeltaNet ----------------------------------------------------
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32

    # --- MoE --------------------------------------------------------------
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    num_experts: int = 512
    num_experts_per_tok: int = 10
    norm_topk_prob: bool = True
    router_aux_loss_coef: float = 0.001

    # --- hyper-connections ------------------------------------------------
    hc_count: int = 4
    hc_lowrank: int = 320

    # --- PLE / n-gram -----------------------------------------------------
    ple_layer_ids: list[int] = field(default_factory=list)  # 1-based, as in HF config
    ple_embed_dim: int | None = None
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 20_000_000
    make_ngram_vocab_size_divisible_by: int = 128
    seed: int = 1234
    split_ngram_parts: int = 512

    # --- QSA indexer ------------------------------------------------------
    indexer_n_heads: int | None = None
    indexer_kv_heads: int | None = None
    indexer_head_dim: int | None = None
    indexer_budget: int | None = None
    indexer_compress_ratio: int | None = None

    # --- attention layout ------------------------------------------------
    layer_types: list[str] | None = None
    full_attention_interval: int = 4
    output_gate_type: str | None = None

    # --- rope -------------------------------------------------------------
    rope_theta: float = 10_000_000.0
    partial_rotary_factor: float = 0.25
    mrope_section: list[int] = field(default_factory=lambda: [11, 11, 10])
    mrope_interleaved: bool = True
    rope_type: str = "default"

    # --- special tokens ---------------------------------------------------
    eos_token_id: int | list[int] | None = None
    bos_token_id: int | None = None
    pad_token_id: int | None = None

    # --- multi-token prediction (MTP / NextN) -----------------------------
    # Both target checkpoints carry one full-attention QSA block after the
    # trunk.  ``mtp_layer_index`` is that block's absolute index: it is
    # ``num_hidden_layers`` for a target config and
    # ``block_count - nextn_predict_layers`` for a standalone MTP GGUF.
    mtp_num_hidden_layers: int = 0
    mtp_layer_type: str = "indexed_attention"
    mtp_use_hidden_state_from_layer: int | None = None
    mtp_use_dedicated_embeddings: bool = False

    # --- GGUF-only exact hash constants (override the derived ones) ------
    ngram_head_vocab_sizes: list[int] | None = None
    ngram_head_offsets: list[int] | None = None
    ngram_layer_multipliers: list[int] | None = None

    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        self.ple_layer_ids = sorted(set(int(x) for x in self.ple_layer_ids or []))
        if self.ple_embed_dim is None:
            self.ple_embed_dim = self.hidden_size

        if self.layer_types is None:
            interval = self.full_attention_interval
            self.layer_types = [
                "linear_attention" if (i + 1) % interval != 0 else "indexed_attention"
                for i in range(self.num_hidden_layers)
            ]
        else:
            self.layer_types = [
                "indexed_attention" if t == "full_attention" else t for t in self.layer_types
            ]
            if len(self.layer_types) != self.num_hidden_layers:
                raise ValueError(
                    f"layer_types has {len(self.layer_types)} entries, expected {self.num_hidden_layers}"
                )

        if self.output_gate_type is None:
            self.output_gate_type = self.hidden_act
        if self.ngram_size < 2:
            raise ValueError(f"ngram_size must be >= 2, got {self.ngram_size}")
        if self.ple_embed_dim % ((self.ngram_size - 1) * self.heads_per_ngram) != 0:
            raise ValueError(
                "ple_embed_dim must be divisible by (ngram_size-1)*heads_per_ngram: "
                f"{self.ple_embed_dim} % {(self.ngram_size - 1) * self.heads_per_ngram} != 0"
            )

        self._derive_ngram()

    # ------------------------------------------------------------------
    @property
    def ngram_heads(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def ple_layer_indices(self) -> list[int]:
        """0-based decoder-layer indices that carry a PLE module."""
        return [i - 1 for i in self.ple_layer_ids]

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def key_dim(self) -> int:
        return self.linear_key_head_dim * self.linear_num_key_heads

    @property
    def value_dim(self) -> int:
        return self.linear_value_head_dim * self.linear_num_value_heads

    @property
    def conv_dim(self) -> int:
        return 2 * self.key_dim + self.value_dim

    @property
    def num_v_per_k(self) -> int:
        if self.linear_num_value_heads % self.linear_num_key_heads:
            raise ValueError("linear_num_value_heads must be a multiple of linear_num_key_heads")
        return self.linear_num_value_heads // self.linear_num_key_heads

    @property
    def hc_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size

    @property
    def indexer_block_topk(self) -> int | None:
        if self.indexer_budget is None or self.indexer_compress_ratio is None:
            return None
        return self.indexer_budget // self.indexer_compress_ratio

    @property
    def eos_token(self) -> int | None:
        if isinstance(self.eos_token_id, list):
            return self.eos_token_id[0] if self.eos_token_id else None
        return self.eos_token_id

    @property
    def has_mtp(self) -> bool:
        return self.mtp_num_hidden_layers > 0

    @property
    def mtp_layer_index(self) -> int:
        """Absolute block index of the (single) MTP layer in the checkpoint."""
        return self.num_hidden_layers

    # ------------------------------------------------------------------
    def _derive_ngram(self) -> None:
        """Fill the per-head vocab sizes, offsets and hash multipliers."""
        nh = self.ngram_heads
        if self.ngram_head_vocab_sizes is not None:
            sizes = [int(x) for x in self.ngram_head_vocab_sizes]
            offsets = [int(x) for x in self.ngram_head_offsets]
            self.total_ngram_vocab_size = int(offsets[-1] + sizes[-1])
            self.padded_ngram_vocab_size = (
                math.ceil(self.total_ngram_vocab_size / self.make_ngram_vocab_size_divisible_by)
                * self.make_ngram_vocab_size_divisible_by
            )
            self.ngram_head_vocab_sizes = sizes
            self.ngram_head_offsets = offsets
        else:
            sizes, offsets = [], []
            total = 0
            for head_idx in range(nh):
                # HF uses the PLE module's *position in ple_layer_ids* to key the
                # prime sequence, not the absolute layer index.
                global_head_idx = 0 * nh + head_idx  # only the first PLE block exists in both models
                size = _find_nth_prime_after(self.ngram_vocab_size_base - 1, global_head_idx + 1)
                sizes.append(size)
                offsets.append(total)
                total += size
            self.total_ngram_vocab_size = total
            self.padded_ngram_vocab_size = (
                math.ceil(total / self.make_ngram_vocab_size_divisible_by)
                * self.make_ngram_vocab_size_divisible_by
            )
            self.ngram_head_vocab_sizes = sizes
            self.ngram_head_offsets = offsets

        if self.ngram_layer_multipliers is None:
            self.ngram_layer_multipliers = build_layer_multipliers(
                self.vocab_size, self.ngram_size, 0, self.seed
            )
        else:
            self.ngram_layer_multipliers = [int(x) for x in self.ngram_layer_multipliers]
        if len(self.ngram_layer_multipliers) != self.ngram_size:
            raise ValueError("ngram layer multipliers must have ngram_size entries")

    # ------------------------------------------------------------------
    @classmethod
    def from_hf(cls, source: Any) -> "RefConfig":
        """Build from an HF ``Qwen4ExpTextConfig`` or a config.json path/dict."""
        if isinstance(source, (str, Path)):
            data = json.loads(Path(source).read_text())
        elif isinstance(source, dict):
            data = source
        else:
            try:
                data = {
                    f.name: getattr(source, f.name)
                    for f in fields(source)
                    if hasattr(source, f.name)
                }
            except TypeError:
                data = dict(vars(source))
            # dataclass fields do not cover dynamic attributes; use __dict__ too
            if hasattr(source, "__dict__"):
                data.update(source.__dict__)
        if "text_config" in data:
            text = data["text_config"]
            if isinstance(text, dict):
                data = text
            elif hasattr(text, "__dict__"):
                data = dict(vars(text))

        rope = data.get("rope_parameters") or {}
        get = lambda k, d=None: data.get(k, d)

        # The MTP block lives in a nested "mtp" dict in both checkpoint
        # configs; the dedicated-embedding flag is top-level in one of them.
        mtp_block = get("mtp") or {}
        if not isinstance(mtp_block, dict):
            mtp_block = dict(vars(mtp_block)) if hasattr(mtp_block, "__dict__") else {}
        mtp_num_hidden_layers = int(mtp_block.get("num_hidden_layers", 0) or 0)
        if mtp_num_hidden_layers == 0:
            # Some exports carry only the flat field.
            mtp_num_hidden_layers = int(get("mtp_num_hidden_layers", 0) or 0)
        mtp_use_hidden = mtp_block.get(
            "mtp_use_hidden_state_from_layer",
            get("mtp_use_hidden_state_from_layer"),
        )
        mtp_dedicated = bool(
            mtp_block.get(
                "mtp_use_dedicated_embeddings",
                get("mtp_use_dedicated_embeddings", False),
            )
        )
        mtp_layer_types = mtp_block.get("layer_types") or []
        mtp_layer_type = (
            "indexed_attention"
            if not mtp_layer_types or mtp_layer_types[0] == "full_attention"
            else mtp_layer_types[0]
        )

        layer_types = get("layer_types")
        full_attn_interval = get("full_attention_interval", 4)
        if layer_types is None:
            n = int(get("num_hidden_layers"))
            layer_types = [
                "linear_attention" if (i + 1) % full_attn_interval != 0 else "indexed_attention"
                for i in range(n)
            ]
        else:
            layer_types = [
                "indexed_attention" if t == "full_attention" else t for t in layer_types
            ]

        kwargs = dict(
            vocab_size=get("vocab_size"),
            hidden_size=get("hidden_size"),
            num_hidden_layers=get("num_hidden_layers"),
            num_attention_heads=get("num_attention_heads"),
            num_key_value_heads=get("num_key_value_heads"),
            head_dim=get("head_dim", get("hidden_size") // get("num_attention_heads")),
            rms_norm_eps=get("rms_norm_eps", 1e-6),
            hidden_act=get("hidden_act", "silu"),
            max_position_embeddings=get("max_position_embeddings", 32768),
            attention_bias=get("attention_bias", False),
            attention_dropout=get("attention_dropout", 0.0),
            tie_word_embeddings=get("tie_word_embeddings", False),
            init_std=get("initializer_range", 0.02),
            linear_conv_kernel_dim=get("linear_conv_kernel_dim", 4),
            linear_key_head_dim=get("linear_key_head_dim", 128),
            linear_value_head_dim=get("linear_value_head_dim", 128),
            linear_num_key_heads=get("linear_num_key_heads", 16),
            linear_num_value_heads=get("linear_num_value_heads", 32),
            moe_intermediate_size=get("moe_intermediate_size", 512),
            shared_expert_intermediate_size=get("shared_expert_intermediate_size", 512),
            num_experts=get("num_experts", 512),
            num_experts_per_tok=get("num_experts_per_tok", 10),
            norm_topk_prob=get("norm_topk_prob", True),
            router_aux_loss_coef=get("router_aux_loss_coef", 0.001),
            hc_count=get("hc_count", 4),
            hc_lowrank=get("hc_lowrank", 320),
            ple_layer_ids=list(get("ple_layer_ids") or []),
            ple_embed_dim=get("ple_embed_dim"),
            ple_conv_kernel_size=get("ple_conv_kernel_size", 4),
            ngram_size=get("ngram_size", 3),
            heads_per_ngram=get("heads_per_ngram", 8),
            ngram_vocab_size_base=get("ngram_vocab_size_base", 20_000_000),
            make_ngram_vocab_size_divisible_by=get("make_ngram_vocab_size_divisible_by", 128),
            seed=get("seed", 1234),
            split_ngram_parts=get("split_ngram_parts", 512),
            indexer_n_heads=get("indexer_n_heads"),
            indexer_kv_heads=get("indexer_kv_heads"),
            indexer_head_dim=get("indexer_head_dim"),
            indexer_budget=get("indexer_budget"),
            indexer_compress_ratio=get("indexer_compress_ratio"),
            layer_types=layer_types,
            full_attention_interval=full_attn_interval,
            output_gate_type=get("output_gate_type"),
            rope_theta=rope.get("rope_theta", get("rope_theta", 10_000_000.0)),
            partial_rotary_factor=rope.get(
                "partial_rotary_factor", get("partial_rotary_factor", 0.25)
            ),
            mrope_section=list(rope.get("mrope_section", get("mrope_section", [11, 11, 10]))),
            mrope_interleaved=rope.get("mrope_interleaved", get("mrope_interleaved", True)),
            rope_type=rope.get("rope_type", "default"),
            eos_token_id=get("eos_token_id"),
            bos_token_id=get("bos_token_id"),
            pad_token_id=get("pad_token_id"),
            mtp_num_hidden_layers=mtp_num_hidden_layers,
            mtp_layer_type=mtp_layer_type,
            mtp_use_hidden_state_from_layer=mtp_use_hidden,
            mtp_use_dedicated_embeddings=mtp_dedicated,
        )
        # Accept None only for fields where None is meaningful.
        kwargs = {k: v for k, v in kwargs.items() if v is not None or k in (
            "ple_embed_dim", "indexer_n_heads", "indexer_kv_heads", "indexer_head_dim",
            "indexer_budget", "indexer_compress_ratio", "output_gate_type",
            "eos_token_id", "bos_token_id", "pad_token_id",
        )}
        return cls(**kwargs)

    # ------------------------------------------------------------------
    @classmethod
    def from_gguf(cls, reader: Any) -> "RefConfig":
        """Build from a ``gguf.GGUFReader`` (metadata + tensor shapes)."""
        fields_ = reader.fields

        def arr(key: str, default=None):
            f = fields_.get(key)
            if f is None:
                return default
            v = f.contents()
            if isinstance(v, (list, tuple)):
                return list(v)
            try:
                import numpy as np

                if isinstance(v, np.ndarray):
                    return v.tolist()
            except Exception:
                pass
            return v

        def num(key: str, default=None):
            v = arr(key, default)
            return default if v is None else (v.item() if hasattr(v, "item") else v)

        tensors = {t.name: t for t in reader.tensors}

        def tensor_scale(name: str) -> int | None:
            t = tensors.get(name)
            if t is None:
                return None
            # GGUF ne is fastest-first; reader .shape is already torch order
            return int(t.shape[-1])

        hidden = int(num("qwen4exp.embedding_length", tensor_scale("token_embd.weight")))
        vocab = tensor_scale("token_embd.weight")
        # `block_count` counts the trunk plus the MTP/NextN blocks.  A target
        # config is the trunk only; a standalone MTP GGUF has one extra block.
        n_all = int(num("qwen4exp.block_count"))
        n_mtp = int(num("qwen4exp.nextn_predict_layers", 0) or 0)
        if n_mtp == 0 and any(
            name.startswith(f"blk.{n_all - 1}.nextn.") for name in tensors
        ):
            # Some combined exports omit nextn_predict_layers; the trailing
            # nextn block is unambiguous.
            n_mtp = 1
        if not 0 <= n_mtp < n_all:
            raise ValueError(f"invalid nextn_predict_layers={n_mtp} for block_count={n_all}")
        n_layer = n_all - n_mtp
        head_dim = int(num("qwen4exp.attention.key_length", 256))
        rope_dim = int(num("qwen4exp.rope.dimension_count", 64))
        sections = [int(x) for x in arr("qwen4exp.rope.dimension_sections", [11, 11, 10, 0])]
        sections = [x for x in sections if x > 0]
        compress = arr("qwen4exp.attention.compress_ratios")
        recurrent = arr("qwen4exp.attention.recurrent_layers")
        interval = int(num("qwen4exp.full_attention_interval", 4))
        if compress is not None and len(compress) >= n_all:
            layer_types_all = [
                "indexed_attention" if int(compress[i]) > 0 else "linear_attention"
                for i in range(n_all)
            ]
        elif recurrent is not None and len(recurrent) >= n_all:
            layer_types_all = [
                "linear_attention" if bool(recurrent[i]) else "indexed_attention"
                for i in range(n_all)
            ]
        else:
            layer_types_all = [
                "linear_attention" if (i + 1) % interval != 0 else "indexed_attention"
                for i in range(n_all)
            ]
        layer_types = layer_types_all[:n_layer]
        # The MTP block is always a full-attention QSA layer.  Some MTP GGUFs
        # (the 2026-09 exports) write a 0 compress ratio for that block, so the
        # ratio array cannot be trusted for it.
        mtp_layer_type = "indexed_attention"

        nonzero_ratios = sorted({int(c) for c in (compress or []) if int(c) > 0})
        indexer_ratio = nonzero_ratios[0] if nonzero_ratios else None
        if nonzero_ratios and any(r != nonzero_ratios[0] for r in nonzero_ratios):
            raise ValueError("RefConfig supports a single indexer compress ratio per model")

        ple_layers = [int(x) for x in (arr("qwen4exp.ple.layers", []) or [])]
        ngram_size = int(num("qwen4exp.ple.ngram_size", 3))
        heads_per_ngram = int(num("qwen4exp.ple.heads_per_ngram", 8))
        ngram_heads = (ngram_size - 1) * heads_per_ngram
        row_dim = num("qwen4exp.embedding_length_per_layer_input", None)
        if row_dim is not None:
            row_dim = int(row_dim)

        eos = num("qwen4exp.ple.eos_token_id", None)
        if eos is None:
            eos = num("tokenizer.ggml.eos_token_id", None)
        bos = num("tokenizer.ggml.bos_token_id", None)

        idx_dim_cfg = int(num("qwen4exp.attention.indexer.key_length"))
        indexer_kv_heads = 1
        for i, lt in enumerate(layer_types_all):
            if lt != "indexed_attention":
                continue
            t = tensors.get(f"blk.{i}.indexer.k_proj.weight")
            if t is not None:
                indexer_kv_heads = max(1, int(t.shape[-1]) // idx_dim_cfg)
            break

        sizes = arr("qwen4exp.ple.head_vocab_sizes")
        offsets = arr("qwen4exp.ple.head_offsets")
        mults = arr("qwen4exp.ple.layer_multipliers")
        kwargs = dict(
            vocab_size=int(vocab),
            hidden_size=hidden,
            num_hidden_layers=n_layer,
            num_attention_heads=int(num("qwen4exp.attention.head_count")),
            num_key_value_heads=int(num("qwen4exp.attention.head_count_kv")),
            head_dim=head_dim,
            rms_norm_eps=float(num("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6)),
            hidden_act="silu",
            max_position_embeddings=int(num("qwen4exp.context_length", 32768)),
            attention_bias=False,
            attention_dropout=0.0,
            tie_word_embeddings="output.weight" not in tensors,
            linear_conv_kernel_dim=int(num("qwen4exp.ssm.conv_kernel", 4)),
            linear_key_head_dim=int(num("qwen4exp.ssm.state_size", 128)),
            linear_value_head_dim=int(num("qwen4exp.ssm.state_size", 128)),
            linear_num_key_heads=int(num("qwen4exp.ssm.group_count", 16)),
            linear_num_value_heads=int(num("qwen4exp.ssm.time_step_rank", 32)),
            moe_intermediate_size=int(num("qwen4exp.expert_feed_forward_length", 512)),
            shared_expert_intermediate_size=int(
                num("qwen4exp.expert_shared_feed_forward_length", 512)
            ),
            num_experts=int(num("qwen4exp.expert_count", 256)),
            num_experts_per_tok=int(num("qwen4exp.expert_used_count", 8)),
            # GGUF does not carry these two; both models use the renormalised router.
            norm_topk_prob=True,
            hc_count=int(num("qwen4exp.hyper_connection.count", 4)),
            hc_lowrank=int(num("qwen4exp.hyper_connection.low_rank", 320)),
            ple_layer_ids=[x + 1 for x in ple_layers],  # GGUF is 0-based, HF is 1-based
            ple_embed_dim=(row_dim * ngram_heads if row_dim is not None else None),
            ple_conv_kernel_size=int(num("qwen4exp.ple.conv_kernel", 4)),
            ngram_size=ngram_size,
            heads_per_ngram=heads_per_ngram,
            # GGUF does not store this: it stores the derived per-head sizes and
            # offsets, which override it, so keep the documented default.
            ngram_vocab_size_base=20_000_000,
            make_ngram_vocab_size_divisible_by=128,
            seed=1234,
            indexer_n_heads=int(num("qwen4exp.attention.indexer.head_count")),
            indexer_kv_heads=indexer_kv_heads,
            indexer_head_dim=idx_dim_cfg,
            indexer_budget=int(num("qwen4exp.attention.indexer.top_k")),
            indexer_compress_ratio=indexer_ratio,
            layer_types=layer_types,
            full_attention_interval=interval,
            output_gate_type="sigmoid",
            rope_theta=float(num("qwen4exp.rope.freq_base", 1e7)),
            partial_rotary_factor=rope_dim / head_dim,
            mrope_section=sections if sections else [11, 11, 10],
            mrope_interleaved=True,
            rope_type="default",
            eos_token_id=int(eos) if eos is not None else None,
            bos_token_id=int(bos) if bos is not None else None,
            pad_token_id=None,
            mtp_num_hidden_layers=n_mtp,
            mtp_layer_type=mtp_layer_type,
            mtp_use_hidden_state_from_layer=None,
            mtp_use_dedicated_embeddings=False,
            ngram_head_vocab_sizes=[int(x) for x in sizes] if sizes else None,
            ngram_head_offsets=[int(x) for x in offsets] if offsets else None,
            ngram_layer_multipliers=[int(x) for x in mults] if mults else None,
        )
        return cls(**kwargs)

    # ------------------------------------------------------------------
    def to_hf_dict(self) -> dict:
        """A dict accepted by ``Qwen4ExpTextConfig(**...)``."""
        out = dict(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            head_dim=self.head_dim,
            rms_norm_eps=self.rms_norm_eps,
            hidden_act=self.hidden_act,
            max_position_embeddings=self.max_position_embeddings,
            attention_bias=self.attention_bias,
            attention_dropout=self.attention_dropout,
            tie_word_embeddings=self.tie_word_embeddings,
            initializer_range=self.init_std,
            linear_conv_kernel_dim=self.linear_conv_kernel_dim,
            linear_key_head_dim=self.linear_key_head_dim,
            linear_value_head_dim=self.linear_value_head_dim,
            linear_num_key_heads=self.linear_num_key_heads,
            linear_num_value_heads=self.linear_num_value_heads,
            moe_intermediate_size=self.moe_intermediate_size,
            shared_expert_intermediate_size=self.shared_expert_intermediate_size,
            num_experts=self.num_experts,
            num_experts_per_tok=self.num_experts_per_tok,
            norm_topk_prob=self.norm_topk_prob,
            router_aux_loss_coef=self.router_aux_loss_coef,
            hc_count=self.hc_count,
            hc_lowrank=self.hc_lowrank,
            ple_layer_ids=list(self.ple_layer_ids),
            ple_embed_dim=self.ple_embed_dim,
            ple_conv_kernel_size=self.ple_conv_kernel_size,
            ngram_size=self.ngram_size,
            heads_per_ngram=self.heads_per_ngram,
            ngram_vocab_size_base=self.ngram_vocab_size_base,
            make_ngram_vocab_size_divisible_by=self.make_ngram_vocab_size_divisible_by,
            seed=self.seed,
            split_ngram_parts=self.split_ngram_parts,
            indexer_n_heads=self.indexer_n_heads,
            indexer_kv_heads=self.indexer_kv_heads,
            indexer_head_dim=self.indexer_head_dim,
            indexer_budget=self.indexer_budget,
            indexer_compress_ratio=self.indexer_compress_ratio,
            layer_types=list(self.layer_types),
            output_gate_type=self.output_gate_type,
            rope_parameters=dict(
                rope_type=self.rope_type,
                rope_theta=self.rope_theta,
                partial_rotary_factor=self.partial_rotary_factor,
                mrope_section=list(self.mrope_section),
                mrope_interleaved=self.mrope_interleaved,
            ),
            eos_token_id=self.eos_token_id,
            bos_token_id=self.bos_token_id,
            pad_token_id=self.pad_token_id,
        )
        if self.has_mtp:
            out["mtp"] = dict(
                hybrid=True,
                layer_types=[self.mtp_layer_type],
                num_hidden_layers=self.mtp_num_hidden_layers,
                mtp_use_hidden_state_from_layer=self.mtp_use_hidden_state_from_layer,
            )
            out["mtp_use_dedicated_embeddings"] = self.mtp_use_dedicated_embeddings
        return out

    # ------------------------------------------------------------------
    def validate(self) -> None:
        if self.hc_count <= 1:
            raise ValueError("hc_count must be > 1")
        if not 0 < self.num_experts_per_tok <= self.num_experts:
            raise ValueError("num_experts_per_tok out of range")
        if self.indexer_n_heads is not None:
            for name in (
                "indexer_kv_heads",
                "indexer_head_dim",
                "indexer_budget",
                "indexer_compress_ratio",
            ):
                if getattr(self, name) is None:
                    raise ValueError(f"QSA config is missing {name}")
            if self.indexer_kv_heads != 1:
                raise ValueError("Qwen4-Exp QSA requires indexer_kv_heads=1")
            if self.indexer_budget % self.indexer_compress_ratio != 0:
                raise ValueError("indexer_budget must be divisible by indexer_compress_ratio")
            if self.rotary_dim > self.indexer_head_dim:
                raise ValueError("rotary_dim must not exceed indexer_head_dim")
        if self.ple_layer_ids:
            if self.eos_token is None:
                raise ValueError("eos_token_id must be set when PLE is enabled")
            for layer_id in self.ple_layer_ids:
                if not 1 <= layer_id <= self.num_hidden_layers:
                    raise ValueError(f"ple_layer_ids out of range: {layer_id}")
                if self.layer_types[layer_id - 1] != "linear_attention":
                    raise ValueError("PLE is only supported on linear_attention layers")
        if self.mtp_num_hidden_layers:
            if self.mtp_num_hidden_layers != 1:
                raise ValueError("both target checkpoints carry exactly one MTP layer")
            if self.mtp_layer_type != "indexed_attention":
                raise ValueError("the Qwen4 MTP layer is a full-attention QSA layer")
            if self.indexer_n_heads is None:
                raise ValueError("the QSA MTP layer needs the indexer config")
