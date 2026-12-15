"""Reference model: the full Qwen4-Exp forward pass, prefill + incremental decode.

Design notes
------------
* The four hyper-connection streams stay fp32, as in HF.
* Linear-attention layers use the *chunked* gated-delta-rule during prefill and
  the *recurrent* rule for single-token decode, exactly as HF does.
* QSA layers cache K/V, the raw indexer keys and the finished compressed block
  keys.  Selection mirrors HF 5.26 (top groups + tail) and is equivalent to the
  5.23 mask over complete blocks.
* PLE keeps the last ``ngram_size-1`` token ids (EOS-filled) and the 9-column
  dilated-conv state, mirroring the two extra cache states HF allocates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.nn.functional as F

from . import ops
from .config import RefConfig
from .weights import WeightSource


@dataclass
class LayerState:
    conv: torch.Tensor | None = None
    rec: torch.Tensor | None = None
    k: torch.Tensor | None = None
    v: torch.Tensor | None = None
    raw_k: torch.Tensor | None = None
    block_k: torch.Tensor | None = None

    def clone(self) -> "LayerState":
        return LayerState(
            conv=None if self.conv is None else self.conv.clone(),
            rec=None if self.rec is None else self.rec.clone(),
            k=None if self.k is None else self.k.clone(),
            v=None if self.v is None else self.v.clone(),
            raw_k=None if self.raw_k is None else self.raw_k.clone(),
            block_k=None if self.block_k is None else self.block_k.clone(),
        )


@dataclass
class ModelState:
    layers: list[LayerState] = field(default_factory=list)
    position: int = 0
    ple_prev: torch.Tensor | None = None
    ple_conv: torch.Tensor | None = None
    # pre-final-mixer HC residual at the last processed position, [B, hc*H].
    # This is the state the MTP drafter consumes (DESIGN §2 lists the MTP
    # weights; the serving code feeds the *pre*-final-mixer streams).
    last_hidden: torch.Tensor | None = None

    @property
    def seq_len(self) -> int:
        return self.position

    def clone(self) -> "ModelState":
        return ModelState(
            layers=[layer.clone() for layer in self.layers],
            position=self.position,
            ple_prev=None if self.ple_prev is None else self.ple_prev.clone(),
            ple_conv=None if self.ple_conv is None else self.ple_conv.clone(),
            last_hidden=None if self.last_hidden is None else self.last_hidden.clone(),
        )


@dataclass
class VerifyResult:
    """Result of a single speculative-verification call.

    ``snapshots[i]`` is the exact model state after consuming the first ``i``
    tokens of the window (``i = 0`` is the incoming state).  The target state
    can therefore be committed by picking ``snapshots[n]`` (the per-position
    snapshot variant) or by replaying the first ``n`` tokens from the incoming
    state with the ordinary decode path; the two are bit-identical.
    """

    tokens: torch.Tensor
    logits: torch.Tensor
    hiddens: torch.Tensor
    snapshots: list[ModelState]


class RefModel:
    def __init__(
        self,
        cfg: RefConfig,
        weights: WeightSource,
        *,
        capture: dict[str, torch.Tensor] | None = None,
        capture_filter: Callable[[str], bool] | None = None,
    ):
        cfg.validate()
        self.cfg = cfg
        self.w = weights
        self.capture = capture
        self.capture_filter = capture_filter

    # ------------------------------------------------------------------
    def _cap(self, name: str, tensor: torch.Tensor) -> None:
        if self.capture is None:
            return
        if self.capture_filter is not None and not self.capture_filter(name):
            return
        self.capture[name] = tensor.detach().clone()

    def _cap_many(self, prefix: str, **tensors: torch.Tensor) -> None:
        for k, v in tensors.items():
            self._cap(f"{prefix}.{k}", v)

    def new_state(self, batch_size: int = 1) -> ModelState:
        return ModelState(layers=[LayerState() for _ in range(self.cfg.num_hidden_layers)])

    # ------------------------------------------------------------------
    def forward_prefill(
        self, tokens: torch.Tensor, *, return_hidden: bool = False
    ) -> tuple[torch.Tensor, ModelState] | tuple[torch.Tensor, ModelState, torch.Tensor]:
        """Prefill from an empty cache.

        With ``return_hidden`` the per-position pre-final-mixer HC residual
        ``[B, T, hc*H]`` is returned as a third value; the MTP drafter feeds
        token ``p`` with ``hidden[p-1]``.
        """
        if tokens.ndim == 1:
            tokens = tokens.unsqueeze(0)
        state = self.new_state(tokens.shape[0])
        out = self._forward(tokens, state, return_hidden=return_hidden)
        if return_hidden:
            logits, hidden = out
            return logits, state, hidden
        return out, state

    def forward_decode(
        self, token: torch.Tensor | int, state: ModelState, *, return_hidden: bool = False
    ) -> tuple[torch.Tensor, ModelState] | tuple[torch.Tensor, ModelState, torch.Tensor]:
        if not torch.is_tensor(token):
            token = torch.tensor([[token]], dtype=torch.long)
        if token.ndim == 1:
            token = token.unsqueeze(-1)
        out = self._forward(token, state, return_hidden=return_hidden)
        if return_hidden:
            logits, hidden = out
            return logits, state, hidden
        return out, state

    # ------------------------------------------------------------------
    def forward_verify(self, tokens: torch.Tensor, state: ModelState) -> VerifyResult:
        """Verify a speculative window in one call, exactly as decode would.

        The window is evaluated token by token with the ordinary single-token
        path.  That is deliberate: the reference must be a *bit-exact* oracle
        for accept/reject and rollback, and a batched forward (chunked GDN,
        GEMV-vs-GEMM rounding) is only numerically close to it.  ``snapshots``
        records the state after every prefix, so both rollback variants can be
        checked against each other.
        """
        if tokens.ndim == 1:
            tokens = tokens.unsqueeze(0)
        if tokens.shape[0] != 1:
            raise ValueError("forward_verify supports a single sequence (B == 1)")
        cur = state.clone()
        snapshots = [cur.clone()]
        logits = []
        hiddens = []
        for i in range(tokens.shape[1]):
            step_logits, cur, step_hidden = self.forward_decode(
                tokens[:, i], cur, return_hidden=True
            )
            logits.append(step_logits)
            hiddens.append(step_hidden)
            snapshots.append(cur.clone())
        return VerifyResult(
            tokens=tokens,
            logits=torch.cat(logits, dim=1),
            hiddens=torch.cat(hiddens, dim=1),
            snapshots=snapshots,
        )

    def replay_state(self, state: ModelState, tokens: torch.Tensor) -> ModelState:
        """Advance ``state`` over ``tokens`` with the ordinary decode path."""
        if tokens.ndim == 1:
            tokens = tokens.unsqueeze(0)
        cur = state.clone()
        for i in range(tokens.shape[1]):
            _, cur = self.forward_decode(tokens[:, i], cur)
        return cur

    # ------------------------------------------------------------------
    def _forward(
        self, input_ids: torch.Tensor, state: ModelState, *, return_hidden: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        b, t = input_ids.shape
        if len(state.layers) != cfg.num_hidden_layers:
            raise ValueError("state does not match the model")

        embedded = self.w.embed_rows("model.embed_tokens.weight", input_ids)
        self._cap("model.embed_tokens", embedded)
        hidden = embedded.repeat(1, 1, cfg.hc_count)
        self._cap("model.hc_init", hidden)

        start_pos = state.position
        for layer_idx in range(cfg.num_hidden_layers):
            hidden = self._decoder_layer(layer_idx, hidden, input_ids, state, start_pos)
            self._cap(f"model.layers.{layer_idx}.out", hidden)

        final_in = hidden
        self._cap("model.final_in", hidden)
        state.last_hidden = final_in[:, -1].detach().clone()
        hidden = self._final_mixer(hidden)
        self._cap("model.hyper_connection_mixer.out", hidden)
        logits = self.w.lm_head_logits("lm_head.weight", hidden)
        self._cap("logits", logits)
        state.position += t
        if return_hidden:
            return logits, final_in
        return logits

    # ------------------------------------------------------------------
    def _decoder_layer(
        self,
        layer_idx: int,
        hidden: torch.Tensor,
        input_ids: torch.Tensor,
        state: ModelState,
        start_pos: int,
    ) -> torch.Tensor:
        cfg = self.cfg
        st = state.layers[layer_idx]
        prefix = f"model.layers.{layer_idx}"

        if layer_idx in cfg.ple_layer_indices:
            hidden = self._ple(layer_idx, hidden, input_ids, state, st)

        # ---- attention hyper-connection ------------------------------
        hc = f"{prefix}.attn_hyper_connection"
        mix, inject = ops.hc_pre(
            hidden,
            self.w.gamma(f"{hc}.hc_norm.weight"),
            self.w.get(f"{hc}.input_mix_weight_down.weight"),
            self.w.get(f"{hc}.input_mix_weight_up.weight"),
            self.w.get(f"{hc}.block_inject_weight.weight"),
            cfg.hc_count,
            cfg.hidden_size,
            cfg.rms_norm_eps,
        )
        self._cap(f"{prefix}.attn_hc.mix", mix)
        self._cap(f"{prefix}.attn_hc.inject", inject)

        if cfg.layer_types[layer_idx] == "linear_attention":
            y = self._gdn(layer_idx, mix, st)
        else:
            y = self._qsa(layer_idx, mix, st, start_pos)
        hidden = ops.hc_post(hidden, y, inject)

        # ---- MLP hyper-connection ------------------------------------
        hc = f"{prefix}.mlp_hyper_connection"
        mix, inject = ops.hc_pre(
            hidden,
            self.w.gamma(f"{hc}.hc_norm.weight"),
            self.w.get(f"{hc}.input_mix_weight_down.weight"),
            self.w.get(f"{hc}.input_mix_weight_up.weight"),
            self.w.get(f"{hc}.block_inject_weight.weight"),
            cfg.hc_count,
            cfg.hidden_size,
            cfg.rms_norm_eps,
        )
        self._cap(f"{prefix}.mlp_hc.mix", mix)
        self._cap(f"{prefix}.mlp_hc.inject", inject)
        y = self._moe(layer_idx, mix)
        return ops.hc_post(hidden, y, inject)

    # ------------------------------------------------------------------
    def _gdn(self, layer_idx: int, x: torch.Tensor, st: LayerState) -> torch.Tensor:
        cfg = self.cfg
        p = f"model.layers.{layer_idx}.linear_attn"
        b, t, _ = x.shape

        mixed_qkv = F.linear(x, self.w.get(f"{p}.in_proj_qkv.weight"))
        z = F.linear(x, self.w.get(f"{p}.in_proj_z.weight"))
        beta = torch.sigmoid(F.linear(x, self.w.get(f"{p}.in_proj_b.weight")))
        a = F.linear(x, self.w.get(f"{p}.in_proj_a.weight"))
        dt_bias = self.w.get(f"{p}.dt_bias")
        g = self.w.a_coeff(layer_idx) * F.softplus(a.float() + dt_bias)

        conv_w = self.w.get(f"{p}.conv1d.weight").squeeze(1)
        mixed_t = mixed_qkv.transpose(1, 2)
        if t == 1 and st.conv is not None:
            conv_out, st.conv = ops.causal_conv1d(mixed_t, conv_w, "silu", state=st.conv)
        else:
            conv_out, st.conv = ops.causal_conv1d(mixed_t, conv_w, "silu", state=None)
        conv_out = conv_out.transpose(1, 2)

        query, key, value = torch.split(
            conv_out, [cfg.key_dim, cfg.key_dim, cfg.value_dim], dim=-1
        )
        query = query.reshape(b, t, -1, cfg.linear_key_head_dim)
        key = key.reshape(b, t, -1, cfg.linear_key_head_dim)
        value = value.reshape(b, t, -1, cfg.linear_value_head_dim)

        if t == 1 and st.rec is not None:
            core, st.rec = ops.recurrent_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=st.rec,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            core, st.rec = ops.chunk_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=st.rec,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )

        z = z.reshape(-1, cfg.linear_value_head_dim)
        core = core.reshape(-1, cfg.linear_value_head_dim)
        core = ops.gated_rms_norm(
            core, z, self.w.get(f"{p}.norm.weight"), cfg.rms_norm_eps, cfg.output_gate_type
        )
        core = core.reshape(b, t, -1)
        out = F.linear(core, self.w.get(f"{p}.out_proj.weight"))

        self._cap_many(
            f"model.layers.{layer_idx}.linear_attn",
            mixed_qkv=mixed_qkv,
            conv_out=conv_out,
            q=query,
            k=key,
            v=value,
            g=g,
            beta=beta,
            state=st.rec,
            normed=core,
            out=out,
        )
        return out

    # ------------------------------------------------------------------
    def _qsa(
        self,
        layer_idx: int,
        x: torch.Tensor,
        st: LayerState,
        start_pos: int,
        *,
        weight_prefix: str | None = None,
        capture_prefix: str | None = None,
    ) -> torch.Tensor:
        cfg = self.cfg
        p = weight_prefix or f"model.layers.{layer_idx}.self_attn"
        cap = capture_prefix or f"model.layers.{layer_idx}"
        b, t, _ = x.shape
        d = cfg.head_dim
        nh = cfg.num_attention_heads
        nkv = cfg.num_key_value_heads

        qg = F.linear(x, self.w.get(f"{p}.q_proj.weight")).view(b, t, nh, 2 * d)
        query = qg[..., :d]
        gate = qg[..., d:].reshape(b, t, nh * d)
        query = ops.rms_norm(query, self.w.gamma(f"{p}.q_norm.weight"), cfg.rms_norm_eps)

        key = F.linear(x, self.w.get(f"{p}.k_proj.weight")).view(b, t, nkv, d)
        key = ops.rms_norm(key, self.w.gamma(f"{p}.k_norm.weight"), cfg.rms_norm_eps)
        value = F.linear(x, self.w.get(f"{p}.v_proj.weight")).view(b, t, nkv, d)

        positions = torch.arange(start_pos, start_pos + t, dtype=torch.long).view(1, t)
        cos, sin = ops.rotary_cos_sin(positions, cfg, dtype=x.dtype)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        query, key = ops.apply_rotary_pos_emb(query, cos, sin, k=key)
        self._cap(f"{cap}.self_attn.q", query)
        self._cap(f"{cap}.self_attn.k", key)
        self._cap(f"{cap}.self_attn.v", value)
        self._cap(f"{cap}.self_attn.gate", gate)

        if st.k is None:
            k_all, v_all = key, value
        else:
            k_all = torch.cat([st.k, key], dim=-2)
            v_all = torch.cat([st.v, value], dim=-2)
        st.k, st.v = k_all, v_all
        total = k_all.shape[-2]

        # ---- indexer --------------------------------------------------
        idx_dim = cfg.indexer_head_dim
        nhi = cfg.indexer_n_heads
        qk = F.linear(x, self.w.get(f"{p}.indexer.index_qk_proj.weight"))
        qi, raw_k = torch.split(qk, [nhi * idx_dim, cfg.indexer_kv_heads * idx_dim], dim=-1)
        qi = qi.reshape(b, t, nhi, idx_dim)
        qi = ops.rms_norm(qi, self.w.gamma(f"{p}.indexer.q_layernorm.weight"), cfg.rms_norm_eps)
        qi = ops.apply_rotary_pos_emb(qi, cos, sin, unsqueeze_dim=2)
        raw_k = raw_k.reshape(b, t, idx_dim)
        self._cap(f"{cap}.indexer.q", qi)
        self._cap(f"{cap}.indexer.raw_k", raw_k)

        if st.raw_k is None:
            raw_all = raw_k
        else:
            raw_all = torch.cat([st.raw_k, raw_k], dim=1)
        st.raw_k = raw_all

        ratio = cfg.indexer_compress_ratio
        complete = total // ratio
        if st.block_k is None:
            st.block_k = raw_all.new_empty((b, 0, idx_dim))
        have = st.block_k.shape[1]
        if complete > have:
            new_raw = raw_all[:, have * ratio : complete * ratio].reshape(
                b, complete - have, ratio, idx_dim
            )
            pooled = new_raw.float().mean(dim=2).to(raw_all.dtype)
            pooled = ops.rms_norm(
                pooled, self.w.gamma(f"{p}.indexer.k_layernorm.weight"), cfg.rms_norm_eps
            )
            starts = (torch.arange(have, complete, dtype=torch.long) * ratio).view(1, -1)
            bcos, bsin = ops.rotary_cos_sin(starts, cfg, dtype=x.dtype)
            pooled = ops.apply_rotary_pos_emb(
                pooled.unsqueeze(2), bcos, bsin, unsqueeze_dim=2
            ).squeeze(2)
            st.block_k = torch.cat([st.block_k, pooled], dim=1)
        block_k = st.block_k
        self._cap(f"{cap}.indexer.block_k", block_k)

        # ---- group scores and selection ------------------------------
        if block_k.shape[1] > 0:
            scores = torch.matmul(
                qi.float(), block_k.float().transpose(-1, -2).unsqueeze(1)
            )
            scores = torch.relu(scores).sum(dim=-2) / math.sqrt(idx_dim)
        else:
            scores = qi.float().new_zeros((b, t, 0))
        self._cap(f"{cap}.indexer.scores", scores)

        query_pos = torch.arange(start_pos, start_pos + t, dtype=torch.long).view(1, t)
        visible = (query_pos + 1).expand(b, -1)
        selected = ops.select_compression_indices(
            scores, visible, cfg.indexer_budget, ratio, include_tail=True
        )
        self._cap(f"{cap}.indexer.selected", selected)

        # ---- masked dense attention over the selected tokens ----------
        safe = selected.clamp(0, max(total - 1, 0)).long()
        valid = (selected >= 0) & (selected < total)
        counts = torch.zeros(
            (*selected.shape[:-1], total), dtype=torch.int32, device=selected.device
        )
        counts.scatter_add_(-1, safe, valid.int())
        mask = counts.ne(0).unsqueeze(1)  # [B, 1, T, S]
        min_dtype = torch.finfo(query.dtype).min
        attn_mask = torch.where(
            mask,
            torch.zeros((), dtype=query.dtype, device=query.device),
            torch.full((), min_dtype, dtype=query.dtype, device=query.device),
        )
        attn = ops.eager_attention(
            query, k_all, v_all, attn_mask, cfg.head_dim**-0.5, nh // nkv
        )
        self._cap(f"{cap}.self_attn.attn", attn)
        attn = attn.reshape(b, t, nh * d) * torch.sigmoid(gate)
        out = F.linear(attn, self.w.get(f"{p}.o_proj.weight"))
        self._cap(f"{cap}.self_attn.out", out)
        return out

    # ------------------------------------------------------------------
    def _moe(
        self,
        layer_idx: int,
        x: torch.Tensor,
        *,
        weight_prefix: str | None = None,
        capture_prefix: str | None = None,
    ) -> torch.Tensor:
        cfg = self.cfg
        p = weight_prefix or f"model.layers.{layer_idx}.mlp"
        cap = capture_prefix or f"model.layers.{layer_idx}"
        shared = (
            self.w.get(f"{p}.shared_expert.gate_proj.weight"),
            self.w.get(f"{p}.shared_expert.up_proj.weight"),
            self.w.get(f"{p}.shared_expert.down_proj.weight"),
        )
        out, info = ops.moe_forward(
            x,
            self.w.get(f"{p}.gate.weight"),
            self.w.get(f"{p}.shared_expert_gate.weight"),
            shared,
            cfg.num_experts,
            cfg.num_experts_per_tok,
            cfg.norm_topk_prob,
            cfg.hidden_act,
            lambda e: self.w.expert(layer_idx, e, name_prefix=p),
        )
        self._cap(f"{cap}.mlp.router_logits", info["router_logits"])
        self._cap(f"{cap}.mlp.router_probs", info["router_probs"])
        self._cap(f"{cap}.mlp.topk_weights", info["router_top_value"])
        self._cap(f"{cap}.mlp.topk_indices", info["router_indices"])
        self._cap(f"{cap}.mlp.shared_gate", info["shared_gate"])
        self._cap(f"{cap}.mlp.shared_out", info["shared_out"])
        for e, value in info["expert_outputs"].items():
            self._cap(f"{cap}.mlp.expert.{e}.out", value)
        self._cap(f"{cap}.mlp.out", out)
        return out

    # ------------------------------------------------------------------
    def _ple(
        self,
        layer_idx: int,
        hidden: torch.Tensor,
        input_ids: torch.Tensor,
        state: ModelState,
        st: LayerState,
    ) -> torch.Tensor:
        cfg = self.cfg
        p = f"model.layers.{layer_idx}.ple"
        b, t = input_ids.shape
        context = cfg.ngram_size - 1
        eos = cfg.eos_token

        if state.ple_prev is None:
            previous = input_ids.new_full((b, context), eos)
        else:
            previous = state.ple_prev

        rows_ids = ops.ngram_row_ids(input_ids, previous, cfg)
        self._cap(f"{p}.ngram_rows", rows_ids)

        if state.ple_prev is None and t < context:
            to_cache = F.pad(input_ids, (context - t, 0), value=eos)
        else:
            to_cache = input_ids
        state.ple_prev = torch.cat([previous, to_cache], dim=1)[:, -context:]

        rows = self.w.embed_rows(
            f"model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.weight", rows_ids
        ).flatten(-2)
        self._cap(f"{p}.embeddings", rows)

        out, state.ple_conv, info = ops.ple_layer(
            hidden,
            rows,
            self.w.get(f"{p}.key_proj.weight"),
            self.w.get(f"{p}.value_proj.weight"),
            self.w.gamma(f"{p}.norm_key.weight"),
            self.w.gamma(f"{p}.norm_query.weight"),
            self.w.gamma(f"{p}.norm_conv.weight"),
            self.w.get(f"{p}.conv1d.weight").squeeze(1),
            cfg,
            state.ple_conv,
        )
        self._cap(f"{p}.gate", info["gate"])
        self._cap(f"{p}.gated_value", info["gated_value"])
        self._cap(f"{p}.conv_out", info["conv_out"])
        self._cap(f"{p}.out", out)
        return hidden + out

    # ------------------------------------------------------------------
    def _final_mixer(self, hidden: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        p = "model.hyper_connection_mixer"
        mix, _ = ops.hc_pre(
            hidden,
            self.w.gamma(f"{p}.hc_norm.weight"),
            self.w.get(f"{p}.input_mix_weight_down.weight"),
            self.w.get(f"{p}.input_mix_weight_up.weight"),
            None,
            cfg.hc_count,
            cfg.hidden_size,
            cfg.rms_norm_eps,
        )
        return mix
