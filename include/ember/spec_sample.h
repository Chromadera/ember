// ember — Lossless speculative rejection sampling (Phase 3d-2; ref/ember_ref/spec.py).
//
// Exact fp64 probability construction matching kernels_sample.hip's fixed filter order:
//   1. presence_penalty: l[i] -= presence_penalty * (seen[i] > 0)
//   2. temperature:      l[i] /= T
//   3. softmax over V (max-shifted, fp64)
//   4. top_k: keep k largest logits (lowest-index tie break; 0 -> kMaxSamplerCandidates)
//   5. top_p: smallest prefix of descending probs with cumsum >= top_p
//   6. min_p: drop p < min_p * p_max
//   7. renormalise to sum == 1.0
//
// Plus lossless rejection sampling (Leviathan et al. 2023 / Chen et al. 2023):
//   - accept draft token x ~ q with probability min(1, p[x] / q[x])
//   - on reject, sample correction from normalise(max(0, p - q))
//   - on full accept, sample bonus from p_last
// Guarantees the emitted token sequence has the exact target marginal distribution p.
//
// Two representations of the same filtered distribution:
//   * dense  std::vector<double>[V]  (filtered_probs; the CPU reference)
//   * sparse SparseDist              (ids ascending + probs; built from the GPU
//                                     kern::sample_sparse_dist output or from a
//                                     dense vector). O(K), K <= kMaxSamplerCandidates.
// Steps 5-7 (top-p, min-p, renormalise) are ONE function, finalize_candidates(),
// used by both, so the cut decisions are identical. sample_categorical_sparse()
// and rejection_step_sparse() iterate in ascending token id, exactly like the
// dense versions, so for the same Rng state they return the same tokens.
#pragma once

#include "ember/kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace ember::spec {

// SplitMix64 / XorShift64* deterministic PRNG (matches kernels_sample.hip seed discipline).
struct Rng {
    uint64_t state;

    explicit Rng(uint64_t seed)
        : state(seed != 0 ? seed : 0x9E3779B97F4A7C15ull) {}

    uint64_t next_u64() {
        uint64_t x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        return x * 0x2545F4914F6CDD1Dull;
    }

    // Uniform in [0, 1) with 53 bits of mantissa precision.
    double next_f64() {
        return double(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

// Steps 5-7 of the chain over candidates sorted by (logit desc, id asc):
//   p_j = exp(l_j - lmax) / total; keep the prefix until min-p fails (j > 0,
//   p_j < min_p * p_0) or the cumulative sum reaches top_p; renormalise.
// Appends the kept (id, prob) pairs, in candidate order, to out_ids/out_probs.
inline void finalize_candidates(const kern::SparseDistEntry* cand, uint32_t n_cand, float lmax,
                                double total, const kern::SampleParams& pa,
                                std::vector<int32_t>& out_ids, std::vector<double>& out_probs) {
    out_ids.clear();
    out_probs.clear();
    if (n_cand == 0) throw std::invalid_argument("spec::finalize_candidates: no candidates");
    const double inv_total = (total > 0.0) ? (1.0 / total) : 0.0;
    const double p_max = std::exp(double(cand[0].logit) - double(lmax)) * inv_total;
    const double min_p_thresh = (pa.min_p > 0.0f) ? (double(pa.min_p) * p_max) : 0.0;

    double cum = 0.0;
    double kept_sum = 0.0;
    for (uint32_t j = 0; j < n_cand; ++j) {
        const double p = std::exp(double(cand[j].logit) - double(lmax)) * inv_total;
        if (j > 0 && pa.min_p > 0.0f && p < min_p_thresh) {
            break;
        }
        out_ids.push_back(cand[j].id);
        out_probs.push_back(p);
        kept_sum += p;
        cum += p;
        if (pa.top_p < 1.0f && cum >= double(pa.top_p)) {
            break;
        }
    }
    if (out_ids.empty() || kept_sum <= 0.0) {
        out_ids.assign(1, cand[0].id);
        out_probs.assign(1, 1.0);
        return;
    }
    // A single survivor is a point mass: exactly 1.0. (p * (1/p) can round to 1 - 2^-53, and
    // a target/draft ratio of 1 - eps instead of 1 consumes an extra uniform in the rejection
    // step, so two paths whose softmax totals differ in the last bits would draw differently.)
    if (out_probs.size() == 1u) {
        out_probs[0] = 1.0;
        return;
    }
    const double inv_kept = 1.0 / kept_sum;
    for (double& p : out_probs) p *= inv_kept;
}

// Filtered probability distribution as a dense fp64 [V] vector (the CPU reference;
// O(V) work and ~1.9 MB per row at V = 248,320).
inline std::vector<double> filtered_probs(const float* logits, const int32_t* seen,
                                          uint32_t V, const kern::SampleParams& pa) {
    if (V == 0) throw std::invalid_argument("spec::filtered_probs: V == 0");
    std::vector<double> probs(V, 0.0);

    // 1-2. Presence penalty + temperature + argmax
    std::vector<float> scaled(V);
    float lmax = -3.0e38f;
    uint32_t argmax_i = 0;
    for (uint32_t i = 0; i < V; ++i) {
        float v = logits[i];
        if (pa.presence_penalty != 0.0f && seen != nullptr && seen[i] > 0) {
            v -= pa.presence_penalty;
        }
        if (pa.temperature > 0.0f) {
            v /= pa.temperature;
        }
        scaled[i] = v;
        if (v > lmax) {
            lmax = v;
            argmax_i = i;
        }
    }

    // Greedy degenerate distribution (point mass at lowest-index argmax)
    if (pa.temperature <= 0.0f) {
        probs[argmax_i] = 1.0;
        return probs;
    }

    // 3. Softmax denominator over full V (matches kernels_sample.hip pass 2)
    double total = 0.0;
    for (uint32_t i = 0; i < V; ++i) {
        total += std::exp(double(scaled[i]) - double(lmax));
    }

    // 4. Top-k (lowest-index tie break, matches kernels_sample.hip)
    uint32_t k_eff = pa.top_k > 0 ? uint32_t(pa.top_k) : kern::kMaxSamplerCandidates;
    if (k_eff > V) k_eff = V;
    if (k_eff > kern::kMaxSamplerCandidates) k_eff = kern::kMaxSamplerCandidates;

    std::vector<uint32_t> idx(V);
    std::iota(idx.begin(), idx.end(), 0u);
    auto cmp_desc = [&](uint32_t a, uint32_t b) {
        if (scaled[a] != scaled[b]) return scaled[a] > scaled[b];
        return a < b; // lowest index wins ties
    };
    if (k_eff < V) {
        std::nth_element(idx.begin(), idx.begin() + k_eff, idx.end(), cmp_desc);
        idx.resize(k_eff);
    }
    std::sort(idx.begin(), idx.end(), cmp_desc);

    // 5-7. Top-p + min-p + renormalise (shared with the sparse GPU path)
    std::vector<kern::SparseDistEntry> cand(idx.size());
    for (size_t j = 0; j < idx.size(); ++j) {
        cand[j] = kern::SparseDistEntry{int32_t(idx[j]), scaled[idx[j]]};
    }
    std::vector<int32_t> kept_ids;
    std::vector<double> kept_probs;
    finalize_candidates(cand.data(), uint32_t(cand.size()), lmax, total, pa, kept_ids,
                        kept_probs);
    for (size_t j = 0; j < kept_ids.size(); ++j) probs[size_t(kept_ids[j])] = kept_probs[j];
    return probs;
}

// ---------------------------------------------------------------------------
// Sparse distribution: support sorted by ascending token id, probs > 0.
// ---------------------------------------------------------------------------
struct SparseDist {
    std::vector<int32_t> ids;
    std::vector<double>  probs;

    size_t size() const { return ids.size(); }
    bool   empty() const { return ids.empty(); }

    // O(log K) lookup; 0 outside the support.
    double prob_of(int32_t tok) const {
        const auto it = std::lower_bound(ids.begin(), ids.end(), tok);
        if (it == ids.end() || *it != tok) return 0.0;
        return probs[size_t(it - ids.begin())];
    }
};

// Sort (id, prob) pairs by ascending id, dropping non-positive probs.
inline SparseDist make_sparse(const std::vector<int32_t>& ids, const std::vector<double>& probs) {
    std::vector<size_t> order(ids.size());
    std::iota(order.begin(), order.end(), size_t(0));
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return ids[a] < ids[b]; });
    SparseDist d;
    d.ids.reserve(ids.size());
    d.probs.reserve(ids.size());
    for (size_t o : order) {
        if (probs[o] > 0.0) {
            d.ids.push_back(ids[o]);
            d.probs.push_back(probs[o]);
        }
    }
    return d;
}

inline SparseDist sparse_from_dense(const std::vector<double>& dense) {
    SparseDist d;
    for (size_t i = 0; i < dense.size(); ++i) {
        if (dense[i] > 0.0) {
            d.ids.push_back(int32_t(i));
            d.probs.push_back(dense[i]);
        }
    }
    return d;
}

// Build the filtered distribution of one row of kern::sample_sparse_dist output.
inline SparseDist sparse_from_gpu(const kern::SparseDistHeader& h,
                                  const kern::SparseDistEntry* entries,
                                  const kern::SampleParams& pa) {
    if (h.count == 0) throw std::runtime_error("spec::sparse_from_gpu: empty row");
    if (h.greedy != 0u || pa.temperature <= 0.0f) {
        SparseDist d;
        d.ids.assign(1, entries[0].id);
        d.probs.assign(1, 1.0);
        return d;
    }
    std::vector<int32_t> ids;
    std::vector<double> probs;
    finalize_candidates(entries, h.count, h.lmax, h.total, pa, ids, probs);
    return make_sparse(ids, probs);
}

// Same arithmetic, same order (ascending id) as sample_categorical(dense).
inline int32_t sample_categorical_sparse(const SparseDist& d, Rng& rng) {
    double sum = 0.0;
    for (double p : d.probs) {
        if (p > 0.0) sum += p;
    }
    if (sum <= 0.0) {
        throw std::runtime_error("spec::sample_categorical_sparse: all-zero distribution");
    }
    const double u = rng.next_f64() * sum;
    double acc = 0.0;
    int32_t last_pos = 0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        if (d.probs[i] > 0.0) {
            last_pos = d.ids[i];
            acc += d.probs[i];
            if (u < acc) return d.ids[i];
        }
    }
    return last_pos;
}

inline int32_t sample_categorical(const std::vector<double>& probs, Rng& rng) {
    double sum = 0.0;
    for (double p : probs) {
        if (p > 0.0) sum += p;
    }
    if (sum <= 0.0) {
        throw std::runtime_error("spec::sample_categorical: all-zero distribution");
    }
    const double u = rng.next_f64() * sum;
    double acc = 0.0;
    int32_t last_pos = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) {
            last_pos = int32_t(i);
            acc += probs[i];
            if (u < acc) return int32_t(i);
        }
    }
    return last_pos;
}

struct RejectionResult {
    bool    accepted = false;
    int32_t correction = -1; // valid iff !accepted
};

// Exact single-token rejection step: accept with min(1, p[tok] / q[tok]),
// else sample correction from normalise(max(0, p - q)).
inline RejectionResult rejection_step(const std::vector<double>& p,
                                      const std::vector<double>& q,
                                      int32_t token,
                                      Rng& rng) {
    if (p.size() != q.size() || token < 0 || size_t(token) >= p.size()) {
        throw std::invalid_argument("spec::rejection_step: size/token mismatch");
    }
    const double px = p[size_t(token)];
    const double qx = q[size_t(token)];
    bool accept = false;
    if (qx > 0.0) {
        const double ratio = px / qx;
        accept = (ratio >= 1.0) ? true : (rng.next_f64() < ratio);
    }
    if (accept) {
        return {true, -1};
    }

    // Sample from residual = normalise(max(0, p - q))
    std::vector<double> residual(p.size(), 0.0);
    double rsum = 0.0;
    for (size_t i = 0; i < p.size(); ++i) {
        const double d = p[i] - q[i];
        if (d > 0.0) {
            residual[i] = d;
            rsum += d;
        }
    }
    if (rsum <= 0.0) {
        return {false, sample_categorical(p, rng)};
    }
    return {false, sample_categorical(residual, rng)};
}

// Sparse twin of rejection_step: O(K log K), same Rng consumption, same result.
// The residual max(0, p - q) is positive only on p's support, which is walked in
// ascending id order (the dense version's index order).
inline RejectionResult rejection_step_sparse(const SparseDist& p, const SparseDist& q,
                                             int32_t token, Rng& rng) {
    if (token < 0) throw std::invalid_argument("spec::rejection_step_sparse: bad token");
    const double px = p.prob_of(token);
    const double qx = q.prob_of(token);
    bool accept = false;
    if (qx > 0.0) {
        const double ratio = px / qx;
        accept = (ratio >= 1.0) ? true : (rng.next_f64() < ratio);
    }
    if (accept) {
        return {true, -1};
    }
    SparseDist residual;
    residual.ids.reserve(p.size());
    residual.probs.reserve(p.size());
    double rsum = 0.0;
    for (size_t i = 0; i < p.ids.size(); ++i) {
        const double d = p.probs[i] - q.prob_of(p.ids[i]);
        if (d > 0.0) {
            residual.ids.push_back(p.ids[i]);
            residual.probs.push_back(d);
            rsum += d;
        }
    }
    if (rsum <= 0.0) {
        return {false, sample_categorical_sparse(p, rng)};
    }
    return {false, sample_categorical_sparse(residual, rng)};
}

// Verify k drafted tokens against p_list[0..k] and q_list[0..k-1].
// Returns the emitted tokens (accepted drafts followed by either residual correction
// or bonus sample from p_list[k]). Always returns 1..k+1 tokens.
inline std::vector<int32_t> verify_drafts_lossless(
    const std::vector<int32_t>& drafts,
    const std::vector<std::vector<double>>& p_list,
    const std::vector<std::vector<double>>& q_list,
    Rng& rng,
    uint32_t* out_accepted = nullptr) {
    const size_t k = drafts.size();
    if (p_list.size() != k + 1 || q_list.size() != k) {
        throw std::invalid_argument("spec::verify_drafts_lossless: list length mismatch");
    }
    std::vector<int32_t> emitted;
    emitted.reserve(k + 1);
    uint32_t accepted = 0;
    for (size_t i = 0; i < k; ++i) {
        const RejectionResult rr = rejection_step(p_list[i], q_list[i], drafts[i], rng);
        if (!rr.accepted) {
            emitted.push_back(rr.correction);
            if (out_accepted) *out_accepted = accepted;
            return emitted;
        }
        emitted.push_back(drafts[i]);
        ++accepted;
    }
    emitted.push_back(sample_categorical(p_list[k], rng));
    if (out_accepted) *out_accepted = accepted;
    return emitted;
}

// Standalone round helper (draws drafts from q_list then verifies against p_list).
inline std::vector<int32_t> speculative_sample_round(
    const std::vector<std::vector<double>>& p_list,
    const std::vector<std::vector<double>>& q_list,
    Rng& rng,
    uint32_t* out_accepted = nullptr) {
    const size_t k = q_list.size();
    if (p_list.size() != k + 1) {
        throw std::invalid_argument("spec::speculative_sample_round: p_list must have len(q_list)+1");
    }
    std::vector<int32_t> drafts(k);
    for (size_t i = 0; i < k; ++i) {
        drafts[i] = sample_categorical(q_list[i], rng);
    }
    return verify_drafts_lossless(drafts, p_list, q_list, rng, out_accepted);
}

} // namespace ember::spec
