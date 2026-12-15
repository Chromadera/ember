// ember — PLE n-gram hashing implementation (P1a, item 5).
#include "ember/ple_hash.h"

#include <cstring>
#include <stdexcept>

namespace ember {

PleHasher::PleHasher(const PleSpec& spec) {
    if (!spec.present || spec.ngram_size < 2) {
        throw std::runtime_error("PleHasher: the spec has no PLE layer");
    }
    if (spec.n_heads != (spec.ngram_size - 1) * spec.heads_per_ngram) {
        throw std::runtime_error("PleHasher: n_heads != (ngram_size-1)*heads_per_ngram");
    }
    ngram_ = spec.ngram_size;
    heads_per_ngram_ = spec.heads_per_ngram;
    n_heads_ = spec.n_heads;
    eos_ = spec.eos_token_id;
    mult_ = spec.layer_multipliers;
    if (mult_.size() < ngram_) {
        throw std::runtime_error("PleHasher: fewer layer multipliers than the ngram size");
    }
    off_.assign(spec.head_offsets.begin(), spec.head_offsets.end());
    voc_.assign(spec.head_vocab_sizes.begin(), spec.head_vocab_sizes.end());
    if (off_.size() < n_heads_ || voc_.size() < n_heads_) {
        throw std::runtime_error("PleHasher: fewer head offsets/vocab sizes than heads");
    }
    for (uint32_t h = 0; h < n_heads_; ++h) {
        if (voc_[h] <= 0) {
            throw std::runtime_error("PleHasher: head vocab size must be positive");
        }
    }
    reset();
}

void PleHasher::reset() {
    hist_.assign(size_t(ngram_ - 1), eos_);
}

// Euclidean remainder on the SIGNED int64 bit pattern (torch.remainder with
// a positive divisor): ((m % P) + P) % P.
static inline int64_t euclid_rem(uint64_t mixed_bits, int64_t p) {
    int64_t m;
    std::memcpy(&m, &mixed_bits, sizeof(m));
    const int64_t r = m % p;
    return r < 0 ? r + p : r;
}

void PleHasher::rows_at(const int64_t* window, int64_t* out_rows) const {
    // window[0] = current token (t0); window[k] = the k-th previous token,
    // already EOS when the segment window invalidated it.
    uint32_t written = 0;
    for (uint32_t g = 2; g <= ngram_; ++g) {
        uint64_t mixed = uint64_t(window[0]) * mult_[0]; // wrapping int64 mul
        for (uint32_t k = 1; k < g; ++k) {
            const uint64_t term = uint64_t(window[k]) * mult_[k];
            mixed ^= term; // xor on the bit pattern, exactly torch.bitwise_xor
        }
        for (uint32_t j = 0; j < heads_per_ngram_; ++j) {
            const uint32_t h = (g - 2) * heads_per_ngram_ + j;
            out_rows[written++] = euclid_rem(mixed, voc_[h]) + off_[h];
        }
    }
}

void PleHasher::push_and_rows(int64_t tok, int64_t* out_rows) {
    // window[k] = k-th token back (k >= 1), EOS when the shift is invalid:
    // no EOS may sit in hist[p-k .. p-1] (header). hist_ is oldest-first,
    // so the k-back token is hist_[hist_len - k].
    std::vector<int64_t> window;
    window.resize(ngram_);
    window[0] = tok;
    const size_t hl = hist_.size();
    for (uint32_t k = 1; k < ngram_; ++k) {
        bool ok = size_t(k) <= hl;
        if (ok) {
            // the last k entries of hist_ must all be non-EOS
            for (uint32_t i = 0; i < k; ++i) {
                if (hist_[hl - 1 - i] == eos_) { ok = false; break; }
            }
        }
        window[k] = ok ? hist_[hl - k] : eos_;
    }
    rows_at(window.data(), out_rows);
    // advance: drop the oldest, append tok
    if (ngram_ > 1) {
        hist_.erase(hist_.begin());
        hist_.push_back(tok);
    }
}

void PleHasher::rows_batch(const int64_t* hist, const int64_t* tokens, uint64_t n,
                           int64_t* out_rows) const {
    const uint32_t ctx = ngram_ - 1;
    std::vector<int64_t> histv;
    histv.reserve(ctx);
    if (hist != nullptr) {
        for (uint32_t i = 0; i < ctx; ++i) histv.push_back(hist[i]);
    } else {
        histv.assign(size_t(ctx), eos_);
    }
    for (uint64_t t = 0; t < n; ++t) {
        std::vector<int64_t> window;
        window.resize(ngram_);
        window[0] = tokens[t];
        for (uint32_t k = 1; k < ngram_; ++k) {
            // position of the current token inside the (hist ++ tokens)
            // stream: ctx + t
            const uint64_t p = uint64_t(ctx) + t;
            bool ok = p >= k;
            if (ok) {
                for (uint32_t i = 0; i < k; ++i) {
                    const uint64_t back = k - i; // 1..k tokens back
                    const uint64_t idx = p - back;
                    const bool in_hist = idx < uint64_t(ctx);
                    const int64_t v = in_hist ? histv[size_t(idx)] : tokens[idx - ctx];
                    if (v == eos_) { ok = false; break; }
                }
            }
            window[k] = ok ? (p - k < uint64_t(ctx) ? histv[size_t(p - k)]
                                                   : tokens[p - k - ctx])
                           : eos_;
        }
        rows_at(window.data(), out_rows + size_t(t) * n_heads_);
    }
}

} // namespace ember
