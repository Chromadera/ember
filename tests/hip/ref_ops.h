// ember — scalar CPU references for the P1a kernels (tests/hip).
//
// These mirror the kernel math op-for-op (fp32, same formulas); where the
// GPU reduces in a different order the comparison is tolerance-based, and
// wherever both sides select on exact fp32 BITS (router top-k, sampler
// top-k) the reference implements the same lowest-index tie rule so the
// comparisons are exact.
#pragma once

#include "ember/kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ref {

using ember::kern::SampleParams;

inline float bf16(uint16_t b) {
    uint32_t bits = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
inline float sigmoidf_(float x) { return float(1.0 / (1.0 + std::exp(-double(x)))); }
inline float siluf_(float x) { return float(double(x) / (1.0 + std::exp(-double(x)))); }

// ---- norms ------------------------------------------------------------------

inline void rmsnorm_plain(const std::vector<float>& x, const std::vector<float>& w,
                          std::vector<float>& y, uint32_t M, uint32_t H, float eps) {
    for (uint32_t m = 0; m < M; ++m) {
        double ss = 0;
        for (uint32_t i = 0; i < H; ++i) ss += double(x[m * H + i]) * double(x[m * H + i]);
        const float inv = float(1.0 / std::sqrt(ss / double(H) + double(eps)));
        for (uint32_t i = 0; i < H; ++i) y[m * H + i] = x[m * H + i] * inv * w[i];
    }
}

inline void rmsnorm_grouped(const std::vector<float>& x, const std::vector<float>& w,
                            std::vector<float>& y, uint32_t M, uint32_t groups, uint32_t H,
                            float eps) {
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t g = 0; g < groups; ++g) {
            double ss = 0;
            for (uint32_t i = 0; i < H; ++i) {
                const double v = x[(size_t(m) * groups + g) * H + i];
                ss += v * v;
            }
            const float inv = float(1.0 / std::sqrt(ss / double(H) + double(eps)));
            for (uint32_t i = 0; i < H; ++i) {
                y[(size_t(m) * groups + g) * H + i] =
                    x[(size_t(m) * groups + g) * H + i] * inv * w[size_t(g) * H + i];
            }
        }
    }
}

inline void rmsnorm_perhead(const std::vector<float>& x, const std::vector<float>& w,
                             std::vector<float>& y, uint32_t M, uint32_t heads, uint32_t hd,
                             float eps) {
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t h = 0; h < heads; ++h) {
            double ss = 0;
            const size_t row = (size_t(m) * heads + h) * hd;
            for (uint32_t i = 0; i < hd; ++i) ss += double(x[row + i]) * double(x[row + i]);
            const float inv = float(1.0 / std::sqrt(ss / double(hd) + double(eps)));
            for (uint32_t i = 0; i < hd; ++i) y[row + i] = x[row + i] * inv * w[i];
        }
    }
}

inline void gdn_gated_norm(const std::vector<float>& o, const std::vector<float>& z,
                           const std::vector<float>& w, std::vector<float>& y, uint32_t M,
                           uint32_t heads, uint32_t hd, float eps) {
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t h = 0; h < heads; ++h) {
            double ss = 0;
            const size_t row = (size_t(m) * heads + h) * hd;
            for (uint32_t i = 0; i < hd; ++i) ss += double(o[row + i]) * double(o[row + i]);
            const float inv = float(1.0 / std::sqrt(ss / double(hd) + double(eps)));
            for (uint32_t i = 0; i < hd; ++i) {
                y[row + i] = o[row + i] * inv * w[i] * sigmoidf_(z[row + i]);
            }
        }
    }
}

// ---- hyper-connections --------------------------------------------------------

struct HcRefs {
    std::vector<float> n;   // [M][streams*H]
    std::vector<float> t;   // [M][r]
    std::vector<float> mix; // [M][H]
    std::vector<float> inj; // [M][streams]
};

inline HcRefs hc_pre(const std::vector<float>& S, const std::vector<uint16_t>& w_down,
                     const std::vector<uint16_t>& w_up, const std::vector<uint16_t>& w_inj,
                     const std::vector<float>& w_norm, uint32_t M, uint32_t streams, uint32_t H,
                     uint32_t r, float eps) {
    const uint32_t H4 = streams * H;
    HcRefs out;
    out.n.resize(size_t(M) * H4);
    out.t.resize(size_t(M) * r);
    out.mix.resize(size_t(M) * H);
    out.inj.resize(size_t(M) * streams);
    rmsnorm_grouped(S, w_norm, out.n, M, streams, H, eps);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t row = 0; row < r; ++row) {
            double acc = 0;
            for (uint32_t i = 0; i < H4; ++i) {
                acc += double(bf16(w_down[size_t(row) * H4 + i])) * double(out.n[m * H4 + i]);
            }
            const float v = float(acc / double(streams));
            out.t[size_t(m) * r + row] = siluf_(v);
        }
        std::vector<float> mm(H4);
        for (uint32_t j = 0; j < H4; ++j) {
            double acc = 0;
            for (uint32_t i = 0; i < r; ++i) {
                acc += double(bf16(w_up[size_t(j) * r + i])) * double(out.t[m * r + i]);
            }
            mm[j] = sigmoidf_(float(acc));
        }
        for (uint32_t j = 0; j < H; ++j) {
            double sum = 0;
            for (uint32_t s = 0; s < streams; ++s) {
                sum += double(mm[size_t(s) * H + j]) * double(out.n[m * H4 + size_t(s) * H + j]);
            }
            out.mix[size_t(m) * H + j] = float(sum / double(streams));
        }
        for (uint32_t s = 0; s < streams; ++s) {
            double acc = 0;
            for (uint32_t i = 0; i < H4; ++i) {
                acc += double(bf16(w_inj[size_t(s) * H4 + i])) * double(out.n[m * H4 + i]);
            }
            out.inj[size_t(m) * streams + s] =
                2.0f * sigmoidf_(float(acc / double(streams)));
        }
    }
    return out;
}

inline void hc_post(std::vector<float>& S, const std::vector<float>& inj,
                    const std::vector<float>& y, uint32_t M, uint32_t streams, uint32_t H) {
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t s = 0; s < streams; ++s) {
            for (uint32_t j = 0; j < H; ++j) {
                S[(size_t(m) * streams + s) * H + j] +=
                    inj[size_t(m) * streams + s] * y[size_t(m) * H + j];
            }
        }
    }
}

// ---- router -------------------------------------------------------------------

struct RouterRefs {
    std::vector<int32_t> ids;     // [M][k]
    std::vector<float> weights;   // [M][k] renormalised
    std::vector<float> probs;     // [M][E] full softmax (for diagnostics)
};

// Top-k with the LOWEST-INDEX tie rule, matching the kernel's bit-exact
// selection: candidates compare by raw fp32 (NaNs excluded as in the
// kernel's `v >= 0` filter after softmax).
inline RouterRefs router_topk(const std::vector<uint16_t>& w, const std::vector<float>& x,
                               uint32_t M, uint32_t E, uint32_t H, uint32_t k) {
    RouterRefs out;
    out.ids.resize(size_t(M) * k);
    out.weights.resize(size_t(M) * k);
    out.probs.resize(size_t(M) * E);
    std::vector<uint8_t> taken(E);
    for (uint32_t m = 0; m < M; ++m) {
        std::vector<float> logits(E);
        float lmax = -3.0e38f;
        for (uint32_t e = 0; e < E; ++e) {
            double acc = 0;
            for (uint32_t i = 0; i < H; ++i) {
                acc += double(bf16(w[size_t(e) * H + i])) * double(x[m * H + i]);
            }
            logits[e] = float(acc);
            lmax = std::max(lmax, logits[e]);
        }
        double total = 0;
        for (uint32_t e = 0; e < E; ++e) {
            const float ex = float(std::exp(double(logits[e] - lmax)));
            out.probs[m * E + e] = ex;
            total += ex;
        }
        (void)total;
        std::fill(taken.begin(), taken.end(), 0);
        std::vector<float> kv(k);
        std::vector<int32_t> ki(k);
        for (uint32_t round = 0; round < k; ++round) {
            float best = -1.0f;
            int32_t bi = -1;
            for (uint32_t e = 0; e < E; ++e) {
                if (taken[e]) continue;
                const float v = out.probs[m * E + e];
                if (v >= 0.0f && v > best) { // strictly greater: first max =
                    best = v;               // lowest index on exact ties
                    bi = int32_t(e);
                }
            }
            taken[size_t(bi)] = 1;
            kv[round] = best;
            ki[round] = bi;
        }
        double ksum = 0;
        for (uint32_t i = 0; i < k; ++i) ksum += kv[i];
        for (uint32_t i = 0; i < k; ++i) {
            out.ids[m * k + i] = ki[i];
            out.weights[m * k + i] = float(kv[i] / ksum);
        }
    }
    return out;
}

// ---- sampler ------------------------------------------------------------------

// The full documented chain, scalar, same PRNG as the kernel. Selection is
// bit-exact against the kernel (both radix on the same scaled logits);
// the final walk differs only in libm ulps, which the caller tolerates.
inline int32_t sample_chain(const std::vector<float>& logits, const std::vector<int32_t>& seen,
                            const SampleParams& pa, uint32_t m, uint32_t V) {
    std::vector<float> w_(V);
    for (uint32_t i = 0; i < V; ++i) {
        float v = logits[size_t(m) * V + i];
        if (pa.presence_penalty != 0.0f && seen[size_t(m) * V + i] > 0) v -= pa.presence_penalty;
        if (pa.temperature > 0.0f) v /= pa.temperature;
        w_[i] = v;
    }
    float lmax = w_[0];
    int32_t lmax_i = 0;
    for (uint32_t i = 1; i < V; ++i) {
        if (w_[i] > lmax) {
            lmax = w_[i];
            lmax_i = int32_t(i);
        }
    }
    if (pa.temperature == 0.0f) return lmax_i;

    double total = 0;
    for (uint32_t i = 0; i < V; ++i) total += std::exp(double(w_[i] - lmax));

    uint32_t k_eff = pa.top_k > 0 ? uint32_t(pa.top_k) : ember::kern::kMaxSamplerCandidates;
    if (k_eff > V) k_eff = V;
    if (k_eff > ember::kern::kMaxSamplerCandidates) k_eff = ember::kern::kMaxSamplerCandidates;

    auto key_of = [&](uint32_t i) {
        uint32_t bits;
        std::memcpy(&bits, &w_[i], 4);
        return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    };
    // select the k_eff largest by (key desc, index asc)
    std::vector<uint32_t> idx(V);
    for (uint32_t i = 0; i < V; ++i) idx[i] = i;
    if (k_eff < V) {
        std::nth_element(idx.begin(), idx.begin() + (V - k_eff), idx.end(), [&](uint32_t a, uint32_t b) {
            const uint32_t ka = key_of(a), kb = key_of(b);
            return ka != kb ? ka < kb : a > b; // ascending; ties: larger index first
        });
        idx.erase(idx.begin(), idx.begin() + (V - k_eff));
    }
    std::sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) {
        const uint32_t ka = key_of(a), kb = key_of(b);
        return ka != kb ? ka > kb : a < b; // descending; ties: lower index first
    });

    auto prob_at = [&](uint32_t i) { return float(std::exp(double(w_[idx[i]] - lmax)) / total); };
    const float pmax = prob_at(0);
    uint32_t n_keep = k_eff;
    if (pa.top_p < 1.0f) {
        double cum = 0;
        for (uint32_t i = 0; i < k_eff; ++i) {
            cum += prob_at(i);
            if (cum >= pa.top_p) {
                n_keep = i + 1;
                break;
            }
        }
    }
    if (pa.min_p > 0.0f) {
        const float floor_p = pa.min_p * pmax;
        for (uint32_t i = 0; i < n_keep; ++i) {
            if (prob_at(i) < floor_p) {
                n_keep = i > 0 ? i : 1;
                break;
            }
        }
    }
    double keep_sum = 0;
    for (uint32_t i = 0; i < n_keep; ++i) keep_sum += prob_at(i);
    uint64_t rng = pa.seed ? pa.seed : 1u;
    rng ^= uint64_t(m) * 0x9E3779B97F4A7C15ull;
    const double u = double((rng ^= (rng << 13), rng ^= (rng >> 7), rng ^= (rng << 17)) >> 11) *
                     (1.0 / 9007199254740992.0);
    double walk = 0;
    int32_t picked = int32_t(idx[n_keep - 1]);
    for (uint32_t i = 0; i < n_keep; ++i) {
        walk += prob_at(i);
        if (walk >= u * keep_sum) {
            picked = int32_t(idx[i]);
            break;
        }
    }
    return picked;
}

// The selected candidate ids (for the bit-exact GPU-vs-CPU set check).
inline std::vector<int32_t> sample_candidate_ids(const std::vector<float>& logits,
                                                  const std::vector<int32_t>& seen,
                                                  const SampleParams& pa, uint32_t m, uint32_t V) {
    std::vector<float> w_(V);
    for (uint32_t i = 0; i < V; ++i) {
        float v = logits[size_t(m) * V + i];
        if (pa.presence_penalty != 0.0f && seen[size_t(m) * V + i] > 0) v -= pa.presence_penalty;
        if (pa.temperature > 0.0f) v /= pa.temperature;
        w_[i] = v;
    }
    uint32_t k_eff = pa.top_k > 0 ? uint32_t(pa.top_k) : ember::kern::kMaxSamplerCandidates;
    if (k_eff > V) k_eff = V;
    if (k_eff > ember::kern::kMaxSamplerCandidates) k_eff = ember::kern::kMaxSamplerCandidates;
    auto key_of = [&](uint32_t i) {
        uint32_t bits;
        std::memcpy(&bits, &w_[i], 4);
        return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    };
    std::vector<uint32_t> idx(V);
    for (uint32_t i = 0; i < V; ++i) idx[i] = i;
    if (k_eff < V) {
        std::nth_element(idx.begin(), idx.begin() + (V - k_eff), idx.end(), [&](uint32_t a, uint32_t b) {
            const uint32_t ka = key_of(a), kb = key_of(b);
            return ka != kb ? ka < kb : a > b;
        });
        idx.erase(idx.begin(), idx.begin() + (V - k_eff));
    }
    std::sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) {
        const uint32_t ka = key_of(a), kb = key_of(b);
        return ka != kb ? ka > kb : a < b;
    });
    return std::vector<int32_t>(idx.begin(), idx.begin() + k_eff);
}

// ---- PLE ----------------------------------------------------------------------

inline std::vector<float> ple_key_proj(const std::vector<uint16_t>& w,
                                       const std::vector<float>& e, uint32_t M, uint32_t streams,
                                       uint32_t H, uint32_t ple) {
    const uint32_t H4 = streams * H;
    std::vector<float> key(size_t(M) * H4);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t j = 0; j < H4; ++j) {
            double acc = 0;
            for (uint32_t i = 0; i < ple; ++i) {
                acc += double(bf16(w[size_t(j) * ple + i])) * double(e[m * ple + i]);
            }
            key[size_t(m) * H4 + j] = float(acc);
        }
    }
    return key;
}

inline std::vector<float> ple_val_proj(const std::vector<uint16_t>& w,
                                       const std::vector<float>& e, uint32_t M, uint32_t H,
                                       uint32_t ple) {
    std::vector<float> val(size_t(M) * H);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t j = 0; j < H; ++j) {
            double acc = 0;
            for (uint32_t i = 0; i < ple; ++i) {
                acc += double(bf16(w[size_t(j) * ple + i])) * double(e[m * ple + i]);
            }
            val[size_t(m) * H + j] = float(acc);
        }
    }
    return val;
}

// gv = sigmoid(sign(d) sqrt(max(|d|,1e-6))) * val, with d = <kn_s, qn_s>/sqrt(H)
inline std::vector<float> ple_gate(const std::vector<float>& S, const std::vector<float>& key,
                                   const std::vector<float>& w_nq, const std::vector<float>& w_nk,
                                   const std::vector<float>& val, uint32_t M, uint32_t streams,
                                   uint32_t H, float eps) {
    const uint32_t H4 = streams * H;
    std::vector<float> gv(size_t(M) * H4);
    std::vector<float> qn(size_t(M) * H4), kn(size_t(M) * H4);
    rmsnorm_grouped(S, w_nq, qn, M, streams, H, eps);
    rmsnorm_grouped(key, w_nk, kn, M, streams, H, eps);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t s = 0; s < streams; ++s) {
            double d = 0;
            for (uint32_t i = 0; i < H; ++i) {
                d += double(qn[(size_t(m) * streams + s) * H + i]) *
                     double(kn[(size_t(m) * streams + s) * H + i]);
            }
            d /= std::sqrt(double(H));
            const float mag = std::fmax(std::fabs(float(d)), 1e-6f);
            const float g = d == 0.0 ? 0.0f : (d > 0 ? std::sqrt(mag) : -std::sqrt(mag));
            const float sg = sigmoidf_(g);
            for (uint32_t i = 0; i < H; ++i) {
                gv[(size_t(m) * streams + s) * H + i] = sg * val[m * H + i];
            }
        }
    }
    return gv;
}

// state: [M][state_len][H4] shifted in place; out = gv + silu(conv(nconv))
inline std::vector<float> ple_conv(const std::vector<uint16_t>& w, const std::vector<float>& gv,
                                  const std::vector<float>& nconv, std::vector<float>& state,
                                  uint32_t M, uint32_t streams, uint32_t H, uint32_t kernel,
                                  uint32_t dilation, uint32_t state_len) {
    const uint32_t H4 = streams * H;
    std::vector<float> out(size_t(M) * H4);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t c = 0; c < H4; ++c) {
            float* st = state.data() + (size_t(m) * state_len) * H4 + c;
            const float x = nconv[size_t(m) * H4 + c];
            float y = 0;
            for (uint32_t k = 0; k < kernel; ++k) {
                const uint32_t back = (kernel - 1 - k) * dilation;
                const float xv = back == 0 ? x : st[size_t(state_len - back) * H4];
                y += bf16(w[size_t(k) * H4 + c]) * xv;
            }
            out[size_t(m) * H4 + c] = gv[size_t(m) * H4 + c] + siluf_(y);
            for (uint32_t r = 0; r + 1 < state_len; ++r) st[size_t(r) * H4] = st[size_t(r + 1) * H4];
            st[size_t(state_len - 1) * H4] = x;
        }
    }
    return out;
}

} // namespace ref
