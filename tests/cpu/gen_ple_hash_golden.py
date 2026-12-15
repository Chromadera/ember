#!/usr/bin/env python3
"""PLE n-gram hash golden generator (P1a, item 5).

Computes the n-gram hash row ids with the REAL transformers module
(transformers.models.qwen4_exp.modeling_qwen4_exp.Qwen4ExpTextNGramEmbedding,
installed in your Python environment) for a set of token sequences, including EOS
mid-sequence cases, and writes them in a tiny line format for
tests/cpu/test_ple_hash.cpp to consume.

Run (CTest fixture runs exactly this):
    python3 -I tests/cpu/gen_ple_hash_golden.py --out DIR

The per-case row ids come from the module's own buffers
(ngram_heads_vocab_sizes / ngram_heads_offsets / layer_multipliers) and its
own _shift_right_ignore_eos, driven exactly as its forward() drives them:
token_history = previous_context ++ input_ids, one mixed value per ngram
order, rows = remainder(mixed, P_h) + off_h. The `hist` cases emulate the
cached-decode path (a previous_context from the conv cache) which a
no-cache HF call cannot produce.
"""
import argparse
import math
import sys
from types import SimpleNamespace

import torch
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextNGramEmbedding


def make_module(ngram_size, heads_per_ngram, vocab_size, base, seed, eos):
    cfg = SimpleNamespace(
        ngram_size=ngram_size,
        heads_per_ngram=heads_per_ngram,
        vocab_size=vocab_size,
        ngram_vocab_size_base=base,
        seed=seed,
        eos_token_id=eos,
        make_ngram_vocab_size_divisible_by=8,
    )
    # embedding_dim only shapes the (unused) embedding table; the ids do not
    # depend on it
    emb = Qwen4ExpTextNGramEmbedding(cfg, embedding_dim=64, layer_idx=1, ple_layer_index=0)
    emb.eval()
    return emb


def compute_ids(emb, tokens, prev_ctx):
    """The id math of Qwen4ExpTextNGramEmbedding.forward, driven by the
    module's own buffers and _shift_right_ignore_eos (modeling_qwen4_exp.py:
    1125-1176). prev_ctx has emb.context_len entries."""
    token_history = torch.tensor([list(prev_ctx) + list(tokens)], dtype=torch.long)
    shifted = [emb._shift_right_ignore_eos(token_history, s) for s in range(emb.ngram_size)]
    blocks = []
    for ngram in range(2, emb.ngram_size + 1):
        start = (ngram - 2) * emb.heads_per_ngram
        end = start + emb.heads_per_ngram
        mixed = shifted[0] * emb.layer_multipliers[0]
        for pos in range(1, ngram):
            mixed = torch.bitwise_xor(mixed, shifted[pos] * emb.layer_multipliers[pos])
        sizes = emb.ngram_heads_vocab_sizes[start:end]
        offs = emb.ngram_heads_offsets[start:end]
        ids = torch.remainder(mixed.unsqueeze(-1), sizes.view(1, 1, -1)) + offs.view(1, 1, -1)
        blocks.append(ids)
    ngram_ids = torch.cat(blocks, dim=-1)[:, -len(tokens):]
    return ngram_ids[0].tolist()  # [T][n_heads]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    eos = 7  # arbitrary small eos id; the segment rule, not the value, is under test

    cases = []  # (module, name, hist or None, tokens)

    # shipped shape: ngram 3, 8 heads per ngram (16 rows/token)
    m3 = make_module(ngram_size=3, heads_per_ngram=8, vocab_size=50, base=53, seed=42, eos=eos)
    cases += [
        (m3, "plain", None, [1, 2, 3, 4, 5, 6]),
        (m3, "eos_mid", None, [5, eos, eos, 8, 9, 10]),
        (m3, "eos_first", None, [eos, 1, 2, 3]),
        (m3, "eos_last", None, [1, 2, eos]),
        (m3, "all_eos", None, [eos, eos, eos, eos]),
        (m3, "single", None, [3]),
        (m3, "pair_after_eos", None, [4, 5, eos, 6, 7]),
        (m3, "long", None, [11, 12, 13, eos, 14, 15, 16, 17, eos, eos, 18, 19, 20, 21, 22, 23]),
        # big ids: t*m wraps int64 into the negative range, so the rows also
        # pin the torch.remainder (Euclidean) semantics on negative mixed
        (m3, "big_ids", None, [248319, 151643, 7, 999999, 12345678, 248319, eos, 999999]),
        (m3, "cached_hist", [9, 4], [1, eos, 2, 5]),           # explicit previous_context
        (m3, "cached_hist_eos", [eos, 4], [1, 2]),            # EOS inside the history
        (m3, "cached_hist_all_eos", [eos, eos], [3, 4]),     # history is all EOS
    ]

    # a second layout: ngram 4, 4 heads per ngram (12 rows/token) exercises
    # the general multi-order loop (bigram + trigram + 4-gram)
    m4 = make_module(ngram_size=4, heads_per_ngram=4, vocab_size=1000, base=1009, seed=7, eos=eos)
    cases += [
        (m4, "ngram4_plain", None, [10, 11, 12, 13, 14]),
        (m4, "ngram4_eos_mid", None, [10, 11, eos, 12, 13, 14]),
    ]

    out_lines = ["PLEHASH v1"]
    for emb, name, hist, tokens in cases:
        ctx = emb.context_len
        prev = list(hist) if hist is not None else [eos] * ctx
        assert len(prev) == ctx, (name, ctx, len(prev))
        rows = compute_ids(emb, tokens, prev)
        out_lines.append(f"case {name} ngram {emb.ngram_size} hpn {emb.heads_per_ngram}")
        out_lines.append(f"eos {eos}")
        mults = emb.layer_multipliers.tolist()
        out_lines.append("mult " + " ".join(str(m) for m in mults))
        out_lines.append("off " + " ".join(str(int(x)) for x in emb.ngram_heads_offsets.tolist()))
        out_lines.append("voc " + " ".join(str(int(x)) for x in emb.ngram_heads_vocab_sizes.tolist()))
        out_lines.append("hist " + " ".join(str(t) for t in prev))
        out_lines.append("seq " + str(len(tokens)) + " " + " ".join(str(t) for t in tokens))
        flat = [str(int(v)) for row in rows for v in row]
        out_lines.append("rows " + str(len(flat)) + " " + " ".join(flat))
        # sanity: every row inside [off_h, off_h + P_h)
        n_heads = len(emb.ngram_heads_offsets)
        for i, row in enumerate(rows):
            for h in range(n_heads):
                lo = int(emb.ngram_heads_offsets[h])
                hi = lo + int(emb.ngram_heads_vocab_sizes[h])
                assert lo <= row[h] < hi, (name, i, h, row[h], lo, hi)

    path = f"{args.out}/ple_hash_golden.txt"
    with open(path, "w") as f:
        f.write("\n".join(out_lines) + "\n")
    print(f"wrote {path}: {len(cases)} cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
