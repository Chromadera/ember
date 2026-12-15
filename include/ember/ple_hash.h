// ember — PLE / n-gram table hashing (P1a, item 5; DESIGN §2.1).
//
// The hash is int64 with wrapping multiply and xor, segment-aware to EOS,
// exactly as transformers' Qwen4ExpTextNGramEmbedding
// (models/qwen4_exp/modeling_qwen4_exp.py:1074-1176):
//
//   token_history = [prev (ngram-1) tokens] ++ [tokens]
//   shifted[k][p] = history[p-k]  if p >= k and no EOS in history[p-k .. p-1]
//                   eos           otherwise            (_shift_right_ignore_eos)
//   for ngram g = 2..ngram_size, head h in the g-th group of
//   heads_per_ngram:
//       mixed   = shifted[0]*m[0] ^ shifted[1]*m[1] ^ ... ^ shifted[g-1]*m[g-1]
//       row     = euclidean_remainder(mixed, P_h) + off_h
//
// All multipliers m[], primes P_h and offsets off_h come from GGUF
// `qwen4exp.ple.*` (ModelSpec::ple). torch.remainder on int64 treats the
// bit pattern as SIGNED and returns a non-negative result for a positive
// divisor; the C++ mirrors that exactly ((m % P + P) % P).
//
// The incremental state is the last ngram-1 tokens (EOS-initialised), which
// is sufficient: validity of shift k at the current token depends only on
// the window [p-k, p-1]. Validated against the HF module by
// tests/cpu/gen_ple_hash_golden.py (run with python3
// -I; torch + transformers are installed there).
#pragma once

#include "ember/model_spec.h"

#include <cstdint>
#include <vector>

namespace ember {

class PleHasher {
public:
    // Throws when the spec lacks PLE data or its head layout is inconsistent.
    explicit PleHasher(const PleSpec& spec);

    // Rows per token == n_heads (8 bigram heads + 8 trigram heads for the
    // shipped models).
    uint32_t rows_per_token() const { return n_heads_; }
    uint32_t ngram_size() const { return ngram_; }

    // Fresh state: history all EOS (a brand-new slot / a no-cache HF call).
    void reset();

    // Snapshot / restore incremental n-gram history (for MTP speculative rollback).
    std::vector<int64_t> snapshot() const { return hist_; }
    void restore(const std::vector<int64_t>& h) { hist_ = h; }

    // Incremental decode: fold `tok` into the history and write its
    // rows_per_token() row ids into out_rows.
    void push_and_rows(int64_t tok, int64_t* out_rows);

    // Batch over `n` tokens with an explicit history prefix (the HF
    // one-shot call with past_key_values): out_rows[i * rows_per + h].
    // `hist` has ngram_size()-1 entries; pass nullptr for the fresh case.
    void rows_batch(const int64_t* hist, const int64_t* tokens, uint64_t n,
                    int64_t* out_rows) const;

private:
    void rows_at(const int64_t* window, int64_t* out_rows) const;
    // window[0] is the current token; window[1..ngram-1] are the previous
    // tokens, oldest last (already EOS-substituted by the caller).

    uint32_t ngram_ = 0;
    uint32_t heads_per_ngram_ = 0;
    uint32_t n_heads_ = 0;
    int64_t eos_ = 0;
    std::vector<uint64_t> mult_;    // m[0..ngram-1]
    std::vector<int64_t> off_;     // per head
    std::vector<int64_t> voc_;     // per head (the "P_h")
    std::vector<int64_t> hist_;    // incremental state, oldest first, size ngram-1
};

} // namespace ember
