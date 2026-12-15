"""Greedy and lossless speculative decoding for the reference model.

The greedy path is exact by construction: ``RefModel.forward_verify`` runs the
window through the same single-token decode path as plain generation, so the
only thing speculative decoding changes is *which* tokens are proposed.  The
target state is committed either from the per-position snapshot or by
replaying the accepted prefix from ``S0``; ``tests/ref/test_mtp.py`` asserts the
two are bit-identical.

Rollback follows DESIGN §5.4: GDN state cannot be truncated, so the target
keeps ``S0`` and recomputes the accepted tokens (here: with the ordinary
recurrent decode path).  Conv/PLE histories and the QSA KV/indexer are rebuilt
by that same replay; the MTP drafter's own QSA cache is truncated by position
and re-extended from the *target* hidden states, matching llama.cpp's
``process()`` catch-up.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .model import ModelState, RefModel
from .mtp import MtpState, RefMtp


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _trim_at_eos(tokens: list[int], eos: int | None) -> tuple[list[int], bool]:
    if eos is None:
        return tokens, False
    for i, token in enumerate(tokens):
        if token == eos:
            return tokens[: i + 1], True
    return tokens, False


def _argmax(logits: torch.Tensor, logits_fn=None, position: int | None = None) -> torch.Tensor:
    if logits_fn is not None:
        logits = logits_fn(logits, position)
    return logits.argmax(dim=-1)


@dataclass
class SpecStats:
    rounds: int = 0
    drafted: int = 0
    accepted: int = 0
    emitted: int = 0

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.drafted if self.drafted else 0.0


# ---------------------------------------------------------------------------
# plain greedy
# ---------------------------------------------------------------------------
@torch.no_grad()
def greedy_generate(
    model: RefModel,
    prompt: torch.Tensor,
    max_new_tokens: int,
    *,
    eos_token_id: int | None = None,
    stop_on_eos: bool = True,
    logits_fn=None,
) -> list[int]:
    if prompt.ndim == 1:
        prompt = prompt.unsqueeze(0)
    if max_new_tokens <= 0:
        return []
    logits, state = model.forward_prefill(prompt)
    pending = int(_argmax(logits[:, -1], logits_fn, state.position)[0])
    out = [pending]
    if stop_on_eos and eos_token_id is not None and pending == eos_token_id:
        return out
    while len(out) < max_new_tokens:
        logits, state = model.forward_decode(pending, state)
        pending = int(_argmax(logits[:, -1], logits_fn, state.position)[0])
        out.append(pending)
        if stop_on_eos and eos_token_id is not None and pending == eos_token_id:
            break
    return out[:max_new_tokens]


# ---------------------------------------------------------------------------
# greedy speculative
# ---------------------------------------------------------------------------
@torch.no_grad()
def greedy_spec_generate(
    model: RefModel,
    mtp: RefMtp,
    prompt: torch.Tensor,
    max_new_tokens: int,
    *,
    k: int = 3,
    eos_token_id: int | None = None,
    stop_on_eos: bool = True,
    logits_fn=None,
    mtp_state: MtpState | None = None,
    stats: SpecStats | None = None,
) -> list[int]:
    """Draft ``k`` tokens, verify the k+1 window once, accept the prefix.

    Invariant between rounds: ``state.position`` is the position of ``pending``
    minus one (``pending`` is the last emitted bonus token, not yet in the
    target state), and the MTP has processed every position before ``pending``.
    """
    if prompt.ndim == 1:
        prompt = prompt.unsqueeze(0)
    if max_new_tokens <= 0:
        return []
    if k < 1:
        raise ValueError("k must be >= 1")

    # Prefill the target and seed the drafter's own KV with the prompt.  The
    # MTP pairs token p with the target hidden at p-1 (zeros at p == 0).
    logits, state, prompt_hidden = model.forward_prefill(prompt, return_hidden=True)
    if mtp_state is None:
        mtp_state = mtp.prefill(prompt, prompt_hidden)
    else:
        # caller already owns an MTP state for this prefix
        pass
    pending = int(_argmax(logits[:, -1], logits_fn, state.position)[0])
    hidden_before = state.last_hidden  # pre-final-mixer H at position pending-1
    out = [pending]
    if stats is not None:
        stats.emitted += 1
    if stop_on_eos and eos_token_id is not None and pending == eos_token_id:
        return out

    while len(out) < max_new_tokens:
        base = state.position
        # ---- draft k tokens -------------------------------------------------
        drafts, _, mtp_state = mtp.draft_k(
            mtp_state, hidden_before, torch.tensor([[pending]]), k
        )
        window = torch.cat([torch.tensor([[pending]], dtype=torch.long), drafts], dim=1)
        if stats is not None:
            stats.rounds += 1
            stats.drafted += k

        # ---- one verification pass over the k+1 window ----------------------
        vres = model.forward_verify(window, state)
        # row i predicts the token at base+i+1; drafts[i] proposes it.
        accepted = 0
        for i in range(k):
            target = int(_argmax(vres.logits[:, i], logits_fn, base + i + 1)[0])
            if int(drafts[0, i]) == target:
                accepted += 1
            else:
                break
        bonus = int(_argmax(vres.logits[:, accepted], logits_fn, base + accepted + 1)[0])
        if stats is not None:
            stats.accepted += accepted

        # ---- commit the target ---------------------------------------------
        committed_tokens = window[:, : accepted + 1]
        # Recompute-on-partial-accept (the DESIGN path).  forward_verify also
        # returns snapshots[accepted+1], asserted bit-identical in the tests.
        new_state = model.replay_state(state, committed_tokens)

        # ---- rebuild the drafter from target hiddens -----------------------
        # llama.cpp's draft-mtp process() refreshes the draft KV from the
        # target hidden states after every verification batch; do the same and
        # drop the speculative positions past the commit point.
        mtp.rollback(mtp_state, base)
        mtp.extend(
            mtp_state,
            committed_tokens,
            vres.hiddens[:, : accepted + 1],
            hidden_before,
        )

        # ---- emit -----------------------------------------------------------
        new_tokens = [int(t) for t in drafts[0, :accepted]] + [bonus]
        out.extend(new_tokens)
        if stats is not None:
            stats.emitted += len(new_tokens)

        state = new_state
        pending = bonus
        hidden_before = vres.hiddens[:, accepted]

        if stop_on_eos and eos_token_id is not None:
            out, hit = _trim_at_eos(out, eos_token_id)
            if hit:
                break

    return out[:max_new_tokens]


# ---------------------------------------------------------------------------
# lossless sampling primitives
# ---------------------------------------------------------------------------
def _sample_probs(probs: torch.Tensor, generator: torch.Generator) -> int:
    probs = probs.to(torch.float64)
    total = probs.sum()
    if total <= 0:
        raise ValueError("cannot sample from an all-zero distribution")
    probs = probs / total
    return int(torch.multinomial(probs, 1, generator=generator).item())


def sample_from_probs(probs: torch.Tensor, generator: torch.Generator) -> int:
    """Plain categorical sampling (the baseline the speculative path matches)."""
    return _sample_probs(probs, generator)


def rejection_step(
    p: torch.Tensor,
    q: torch.Tensor,
    token: int,
    generator: torch.Generator,
) -> tuple[bool, int | None]:
    """Accept a draft token with min(1, p/q); otherwise sample the residual.

    Returns ``(accepted, correction)``.  ``correction`` is ``None`` when the
    token is accepted.  The residual is ``normalise(max(0, p - q))``.
    """
    p = p.to(torch.float64)
    q = q.to(torch.float64)
    qx = float(q[token])
    px = float(p[token])
    if qx <= 0:
        # q has no mass on the proposed token: the proposal is impossible
        # under q, treat it as rejected with acceptance 0.
        accept = False
    else:
        accept = bool(torch.rand((), generator=generator).item() < min(1.0, px / qx))
    if accept:
        return True, None
    residual = torch.clamp(p - q, min=0.0)
    if float(residual.sum()) <= 0.0:
        return False, _sample_probs(p, generator)
    return False, _sample_probs(residual, generator)


def speculative_sample_round(
    p_list: list[torch.Tensor],
    q_list: list[torch.Tensor],
    generator: torch.Generator,
) -> list[int]:
    """One speculative sampling round.

    ``q_list[i]`` is the drafter's distribution for draft ``i``; ``p_list`` has
    one more entry than ``q_list`` (the target distribution after the last
    draft).  The returned tokens are exactly distributed like sampling the
    corresponding prefix from ``p``: accepted drafts, then either the residual
    correction at the first rejection or the target sample when all drafts are
    accepted.
    """
    if len(p_list) != len(q_list) + 1:
        raise ValueError("p_list must have len(q_list)+1 entries")
    drafts = [_sample_probs(q, generator) for q in q_list]
    emitted = []
    for i, token in enumerate(drafts):
        accepted, correction = rejection_step(p_list[i], q_list[i], token, generator)
        if not accepted:
            emitted.append(correction)
            return emitted
        emitted.append(token)
    emitted.append(_sample_probs(p_list[-1], generator))
    return emitted
