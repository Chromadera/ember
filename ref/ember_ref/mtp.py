"""Reference implementation of the Qwen4 MTP / NextN draft head.

The authoritative forward is the serving-engine one, because transformers'
``modeling_qwen4_exp.py`` ignores every ``mtp.*`` tensor:

* llama.cpp master ``src/models/qwen4exp.cpp::graph_mtp`` (commit
  ``7258196bf3df9cd7d78e8a00111f5412cf8c55da``);
* vLLM ``vllm/models/qwen4_exp/{amd,nvidia,xpu}/mtp.py`` (commit
  ``eebc0751f7486942ff769b51d7a6acdb30ad851c``);
* SGLang ``python/sglang/srt/models/qwen4_exp_mtp.py`` (commit
  ``291fbfccf25aa22cf2237de75536bd8eb658bb38``).

All three agree on the shape of the computation.  Given the *pre-final-mixer*
HC residual ``H`` at position ``p-1`` and token ``x_p``:

    e = RMSNorm(embed(x_p),     pre_fc_norm_embedding)         # one stream, H
    h = RMSNorm(H.flatten(),    pre_fc_norm_hidden)            # ONE rms over hc*H
    x = fc_embedding(e) + fc_hidden(h.reshape(hc, H))          # shared over streams
    x = QSA_MTP_layer(x)                                       # HC attn + HC MoE
    draft_logits = lm_head(HC_final_mtp(x))                    # no inject
    next_H = x                                                 # pre-final-mixer again

Each draft step consumes ``(token at p, hidden at p-1)`` and produces the
logits for ``p+1`` and the MTP hidden at ``p``; positions advance by one and
the same single layer is reused.  The MTP layer owns its own QSA KV cache and
indexer (raw keys + compressed block keys), exactly like a target QSA layer.

``notes`` for the surprising bits:

* ``pre_fc_norm_hidden`` is a *single* RMS over the concatenated ``hc*H``
  vector, not the per-stream grouped RMSNorm used by the hyper-connections.
* the final MTP mixer has no ``block_inject_weight`` (``use_combine=False``);
  its output is the only norm before the shared LM head.
* ``fc_hidden`` is applied per stream, and ``fc_embedding`` is added to every
  stream (residual-linear-shared).  The GGUF converter packs the two into one
  ``eh_proj = [fc_embedding | fc_hidden]`` matmul; the maths is identical.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from . import ops
from .config import RefConfig
from .model import LayerState, RefModel
from .weights import WeightSource

MTP_LAYER = "mtp.layers.0"


@dataclass
class MtpState:
    """The drafter's own KV/indexer cache and the hidden it produced last."""

    layer: LayerState
    position: int = 0
    # MTP block output at the last processed position, [B, hc*H].
    last_hidden: torch.Tensor | None = None

    def clone(self) -> "MtpState":
        return MtpState(
            layer=self.layer.clone(),
            position=self.position,
            last_hidden=None if self.last_hidden is None else self.last_hidden.clone(),
        )


class RefMtp:
    """The 1-layer Qwen4 MTP draft head (fp32 CPU oracle)."""

    def __init__(
        self,
        cfg: RefConfig,
        weights: WeightSource,
        *,
        shared: WeightSource | None = None,
        capture: dict[str, torch.Tensor] | None = None,
    ):
        """``weights`` holds the ``mtp.*`` tensors.

        ``shared`` optionally supplies the trunk's `embed_tokens`/`lm_head`
        when a standalone MTP file is paired with a separately quantised
        target (``mtp_use_dedicated_embeddings=false``).  It defaults to
        ``weights``, which is correct for a combined checkpoint or an MTP-only
        export that carries copies of the shared tensors.
        """
        if cfg.mtp_num_hidden_layers != 1:
            raise ValueError("RefMtp implements the single MTP layer both models carry")
        if cfg.mtp_layer_type != "indexed_attention":
            raise ValueError("the Qwen4 MTP layer is a full-attention QSA layer")
        cfg.validate()
        self.cfg = cfg
        self.w = weights
        self.shared = shared or weights
        self.capture = capture
        # Reuse the trunk's QSA/MoE helpers with MTP weight prefixes; captures
        # land under the same mtp.* names.
        self._trunk = RefModel(cfg, weights, capture=capture)

    # ------------------------------------------------------------------
    @property
    def layer_prefix(self) -> str:
        return MTP_LAYER

    def new_state(self) -> MtpState:
        return MtpState(layer=LayerState())

    def _cap(self, name: str, tensor: torch.Tensor) -> None:
        if self.capture is not None:
            self.capture[name] = tensor.detach().clone()

    @staticmethod
    def _as_token(token: torch.Tensor) -> torch.Tensor:
        if token.ndim == 0:
            token = token.view(1, 1)
        elif token.ndim == 1:
            token = token.unsqueeze(-1)
        return token.long()

    def _as_hidden(self, hidden: torch.Tensor, batch: int) -> torch.Tensor:
        if hidden.ndim == 2:
            hidden = hidden.unsqueeze(1)
        if hidden.shape[0] != batch or hidden.shape[-1] != self.cfg.hc_count * self.cfg.hidden_size:
            raise ValueError(
                "MTP hidden must be [B, hc*H]; got "
                f"{tuple(hidden.shape)} for B={batch}, hc*H={self.cfg.hc_count * self.cfg.hidden_size}"
            )
        return hidden

    # ------------------------------------------------------------------
    def _fuse(self, tokens: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """[e_norm ; h_norm_s] -> fc_embedding(e) + fc_hidden(h_s), per stream."""
        cfg = self.cfg
        b, t = tokens.shape
        embed = self.shared.embed_rows("model.embed_tokens.weight", tokens)
        self._cap("mtp.fusion.embed", embed)
        e_norm = ops.rms_norm(
            embed, self.w.gamma("mtp.pre_fc_norm_embedding.weight"), cfg.rms_norm_eps
        )
        # ONE RMS over the whole hc*H vector (not the grouped HC norm).
        h_norm = ops.rms_norm(
            hidden, self.w.gamma("mtp.pre_fc_norm_hidden.weight"), cfg.rms_norm_eps
        )
        self._cap("mtp.fusion.e_norm", e_norm)
        self._cap("mtp.fusion.h_norm", h_norm)
        h_streams = h_norm.reshape(b, t, cfg.hc_count, cfg.hidden_size)
        fc_e = F.linear(e_norm, self.w.get("mtp.fc_embedding.weight"))
        fc_h = F.linear(h_streams, self.w.get("mtp.fc_hidden.weight"))
        fused = (fc_e.unsqueeze(-2) + fc_h).reshape(b, t, cfg.hc_count * cfg.hidden_size)
        self._cap("mtp.fusion.out", fused)
        return fused

    def _layer(self, x: torch.Tensor, state: MtpState, start_pos: int) -> torch.Tensor:
        cfg = self.cfg
        hc = f"{MTP_LAYER}.attn_hyper_connection"
        mix, inject = ops.hc_pre(
            x,
            self.w.gamma(f"{hc}.hc_norm.weight"),
            self.w.get(f"{hc}.input_mix_weight_down.weight"),
            self.w.get(f"{hc}.input_mix_weight_up.weight"),
            self.w.get(f"{hc}.block_inject_weight.weight"),
            cfg.hc_count,
            cfg.hidden_size,
            cfg.rms_norm_eps,
        )
        self._cap(f"{MTP_LAYER}.attn_hc.mix", mix)
        self._cap(f"{MTP_LAYER}.attn_hc.inject", inject)
        y = self._trunk._qsa(
            0,
            mix,
            state.layer,
            start_pos,
            weight_prefix=f"{MTP_LAYER}.self_attn",
            capture_prefix=MTP_LAYER,
        )
        x = ops.hc_post(x, y, inject)

        hc = f"{MTP_LAYER}.mlp_hyper_connection"
        mix, inject = ops.hc_pre(
            x,
            self.w.gamma(f"{hc}.hc_norm.weight"),
            self.w.get(f"{hc}.input_mix_weight_down.weight"),
            self.w.get(f"{hc}.input_mix_weight_up.weight"),
            self.w.get(f"{hc}.block_inject_weight.weight"),
            cfg.hc_count,
            cfg.hidden_size,
            cfg.rms_norm_eps,
        )
        self._cap(f"{MTP_LAYER}.mlp_hc.mix", mix)
        self._cap(f"{MTP_LAYER}.mlp_hc.inject", inject)
        y = self._trunk._moe(
            0,
            mix,
            weight_prefix=f"{MTP_LAYER}.mlp",
            capture_prefix=MTP_LAYER,
        )
        x = ops.hc_post(x, y, inject)
        self._cap(f"{MTP_LAYER}.out", x)
        return x

    def _head(self, x: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        p = "mtp.hyper_connection_mixer"
        mix, _ = ops.hc_pre(
            x,
            self.w.gamma(f"{p}.hc_norm.weight"),
            self.w.get(f"{p}.input_mix_weight_down.weight"),
            self.w.get(f"{p}.input_mix_weight_up.weight"),
            None,  # the MTP final mixer has no inject
            cfg.hc_count,
            cfg.hidden_size,
            cfg.rms_norm_eps,
        )
        self._cap("mtp.hyper_connection_mixer.out", mix)
        logits = self.shared.lm_head_logits("lm_head.weight", mix)
        self._cap("mtp.logits", logits)
        return logits

    # ------------------------------------------------------------------
    def extend(
        self,
        state: MtpState,
        tokens: torch.Tensor,
        hiddens: torch.Tensor,
        prev_hidden: torch.Tensor,
    ) -> MtpState:
        """Feed committed tokens through the MTP layer.

        ``hiddens[p]`` is the *target* pre-final-mixer hidden at the position of
        ``tokens[p]``.  Token ``p`` consumes ``hiddens[p-1]``; the first token
        consumes ``prev_hidden`` (the target hidden one position earlier, or
        zeros at the start of a sequence).  This mirrors llama.cpp's
        ``process()`` catch-up and vLLM/SGLang's draft extend.
        """
        tokens = self._as_token(tokens)
        b, t = tokens.shape
        hiddens = self._as_hidden(hiddens, b)
        if hiddens.shape[1] != t:
            raise ValueError("hiddens must have one row per token")
        prev_hidden = self._as_hidden(prev_hidden, b)
        if t == 1:
            in_hidden = prev_hidden
        else:
            in_hidden = torch.cat([prev_hidden, hiddens[:, :-1]], dim=1)
        x = self._fuse(tokens, in_hidden)
        out = self._layer(x, state, state.position)
        state.position += t
        state.last_hidden = out[:, -1].detach().clone()
        return state

    def prefill(
        self,
        tokens: torch.Tensor,
        hiddens: torch.Tensor,
        *,
        state: MtpState | None = None,
    ) -> MtpState:
        tokens = self._as_token(tokens)
        if state is None:
            state = self.new_state()
        b = tokens.shape[0]
        prev = hiddens.new_zeros((b, 1, self.cfg.hc_count * self.cfg.hidden_size))
        return self.extend(state, tokens, hiddens, prev)

    def draft(
        self,
        state: MtpState,
        last_hidden: torch.Tensor,
        next_token: torch.Tensor,
    ) -> tuple[torch.Tensor, MtpState]:
        """One draft step: ``(h_{p-1}, x_p) -> logits for p+1, state``."""
        tokens = self._as_token(next_token)
        b = tokens.shape[0]
        hidden = self._as_hidden(last_hidden, b)
        x = self._fuse(tokens, hidden)
        out = self._layer(x, state, state.position)
        state.position += 1
        state.last_hidden = out[:, -1].detach().clone()
        return self._head(out).squeeze(1), state

    def draft_k(
        self,
        state: MtpState,
        last_hidden: torch.Tensor,
        next_token: torch.Tensor,
        k: int,
        *,
        sample_fn=None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], MtpState]:
        """Autoregressively draft ``k`` tokens; returns ids, logits, state."""
        if k < 0:
            raise ValueError("k must be >= 0")
        if sample_fn is None:
            sample_fn = lambda logits: logits.argmax(dim=-1)  # noqa: E731
        token = self._as_token(next_token)
        hidden = self._as_hidden(last_hidden, token.shape[0])
        ids = []
        logits_list = []
        for _ in range(k):
            logits, state = self.draft(state, hidden, token)
            token = sample_fn(logits)
            ids.append(token.unsqueeze(-1))
            logits_list.append(logits)
            hidden = state.last_hidden
        if ids:
            return torch.cat(ids, dim=1), logits_list, state
        return token.new_empty((token.shape[0], 0)), logits_list, state

    # ------------------------------------------------------------------
    def rollback(
        self,
        state: MtpState,
        position: int,
        *,
        last_hidden: torch.Tensor | None = None,
    ) -> MtpState:
        """Truncate the drafter's QSA KV/indexer cache to ``position``.

        The MTP layer is a single full-attention QSA layer, so unlike the
        target's GDN state its cache can be truncated exactly.  Block keys for
        complete blocks before ``position`` stay valid; the open block's raw
        keys are kept so the next extend can finish it.
        """
        if not 0 <= position <= state.position:
            raise ValueError(f"cannot roll an MTP state back from {state.position} to {position}")
        lyr = state.layer
        if position == 0:
            lyr.k = lyr.v = lyr.raw_k = lyr.block_k = None
        else:
            if lyr.k is not None:
                lyr.k = lyr.k[:, :, :position].contiguous()
            if lyr.v is not None:
                lyr.v = lyr.v[:, :, :position].contiguous()
            if lyr.raw_k is not None:
                lyr.raw_k = lyr.raw_k[:, :position].contiguous()
            n_blocks = position // self.cfg.indexer_compress_ratio
            if lyr.block_k is not None:
                lyr.block_k = (
                    lyr.block_k[:, :n_blocks].contiguous() if n_blocks else None
                )
        state.position = position
        state.last_hidden = None if last_hidden is None else last_hidden.detach().clone()
        return state


__all__ = ["MtpState", "RefMtp", "MTP_LAYER"]
