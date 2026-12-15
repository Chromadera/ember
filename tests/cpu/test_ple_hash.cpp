// PLE n-gram hash parity: C++ PleHasher vs the golden rows produced by the
// REAL transformers Qwen4ExpTextNGramEmbedding
// (tests/cpu/gen_ple_hash_golden.py, run with python3
// -I; the fixture writes ple_hash_golden.txt into the vectors dir).
//
// Every case checks three ways to compute the same rows:
//   1. batch with the case's explicit history (the HF one-shot call),
//   2. batch with a nullptr history when the history is all EOS (fresh slot),
//   3. incremental push_and_rows over history ++ tokens (decode loop),
// and all three must be identical to the HF golden, row for row.
#include "ember/ple_hash.h"

#include "harness.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::vector<std::string> split_ws(const std::string& line) {
    std::istringstream in(line);
    std::vector<std::string> out;
    std::string tok;
    while (in >> tok) out.push_back(tok);
    return out;
}

struct GoldenCase {
    std::string name;
    uint32_t ngram = 0, heads_per_ngram = 0;
    int64_t eos = 0;
    std::vector<uint64_t> mult;
    std::vector<int64_t> off, voc;
    std::vector<int64_t> hist, seq;
    std::vector<int64_t> rows; // [T][n_heads]
};

std::vector<GoldenCase> parse_golden(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<GoldenCase> out;
    std::string line;
    if (!std::getline(f, line) || line != "PLEHASH v1") {
        throw std::runtime_error(path + ": missing PLEHASH v1 header");
    }
    GoldenCase cur;
    bool in_case = false;
    auto to_i64 = [](const std::string& s) { return std::stoll(s); };
    while (std::getline(f, line)) {
        const auto t = split_ws(line);
        if (t.empty()) continue;
        if (t[0] == "case") {
            if (in_case) out.push_back(std::move(cur));
            cur = GoldenCase{};
            in_case = true;
            cur.name = t[1];
            cur.ngram = uint32_t(std::stoul(t[3]));
            cur.heads_per_ngram = uint32_t(std::stoul(t[5]));
        } else if (t[0] == "eos") {
            cur.eos = to_i64(t[1]);
        } else if (t[0] == "mult") {
            for (size_t i = 1; i < t.size(); ++i) cur.mult.push_back(std::stoull(t[i]));
        } else if (t[0] == "off") {
            for (size_t i = 1; i < t.size(); ++i) cur.off.push_back(to_i64(t[i]));
        } else if (t[0] == "voc") {
            for (size_t i = 1; i < t.size(); ++i) cur.voc.push_back(to_i64(t[i]));
        } else if (t[0] == "hist") {
            for (size_t i = 1; i < t.size(); ++i) cur.hist.push_back(to_i64(t[i]));
        } else if (t[0] == "seq") {
            for (size_t i = 2; i < t.size(); ++i) cur.seq.push_back(to_i64(t[i]));
        } else if (t[0] == "rows") {
            for (size_t i = 2; i < t.size(); ++i) cur.rows.push_back(to_i64(t[i]));
        } else {
            throw std::runtime_error(path + ": unknown golden line '" + line + "'");
        }
    }
    if (in_case) out.push_back(std::move(cur));
    return out;
}

std::string vec_dir() {
    const char* d = std::getenv("EMBER_TEST_VECTOR_DIR");
#ifdef EMBER_TEST_VECTOR_DIR
    if (!d) d = EMBER_TEST_VECTOR_DIR;
#endif
    return d ? d : "vectors";
}

void run_case(const GoldenCase& c) {
    const uint32_t n_heads = (c.ngram - 1) * c.heads_per_ngram;
    ember_test::expect_eq(size_t(c.off.size()), size_t(n_heads), "off count");
    ember_test::expect_eq(size_t(c.voc.size()), size_t(n_heads), "voc count");
    ember_test::expect_eq(size_t(c.mult.size()), size_t(c.ngram), "mult count");
    ember_test::expect_eq(size_t(c.hist.size()), size_t(c.ngram - 1), "hist count");
    ember_test::expect_eq(size_t(c.rows.size()), c.seq.size() * n_heads, "rows count");

    ember::PleSpec ps;
    ps.present = true;
    ps.ngram_size = c.ngram;
    ps.heads_per_ngram = c.heads_per_ngram;
    ps.n_heads = n_heads;
    ps.eos_token_id = c.eos;
    ps.layer_multipliers = c.mult;
    ps.head_offsets = std::vector<uint64_t>(c.off.begin(), c.off.end());
    ps.head_vocab_sizes = std::vector<uint64_t>(c.voc.begin(), c.voc.end());
    ps.layer = 1;
    ps.head_dim = 128;
    ps.conv_kernel = 4;

    const ember::PleHasher hasher(ps);
    const size_t T = c.seq.size();
    std::vector<int64_t> got(T * n_heads, -1);
    std::vector<int64_t> got_null(T * n_heads, -1);
    std::vector<int64_t> got_inc(T * n_heads, -1);

    // 1. batch with explicit history
    hasher.rows_batch(c.hist.data(), c.seq.data(), T, got.data());
    // 2. batch with nullptr history: identical only when the case's history
    // is all EOS (a real cached history legitimately differs)
    hasher.rows_batch(nullptr, c.seq.data(), T, got_null.data());
    const bool fresh = [&] {
        for (int64_t h : c.hist) {
            if (h != c.eos) return false;
        }
        return true;
    }();
    // 3. incremental: push history first, then collect per token
    {
        ember::PleHasher inc(ps);
        std::vector<int64_t> tmp(n_heads);
        for (int64_t h : c.hist) inc.push_and_rows(h, tmp.data());
        for (size_t i = 0; i < T; ++i) {
            inc.push_and_rows(c.seq[i], tmp.data());
            std::memcpy(&got_inc[i * n_heads], tmp.data(), n_heads * 8);
        }
    }

    for (size_t i = 0; i < T * n_heads; ++i) {
        if (got[i] != c.rows[i]) {
            std::fprintf(stderr, "FAIL [%s] row %zu (tok %zu head %zu): batch %lld vs HF %lld\n",
                         c.name.c_str(), i, i / n_heads, i % n_heads, (long long)got[i],
                         (long long)c.rows[i]);
            ++ember_test::failures();
            return;
        }
        if (fresh && got_null[i] != got[i]) {
            std::fprintf(stderr, "FAIL [%s] nullptr-history batch differs at row %zu\n",
                         c.name.c_str(), i);
            ++ember_test::failures();
            return;
        }
        if (got_inc[i] != got[i]) {
            std::fprintf(stderr, "FAIL [%s] incremental differs at row %zu (tok %zu head %zu)\n",
                         c.name.c_str(), i, i / n_heads, i % n_heads);
            ++ember_test::failures();
            return;
        }
    }
    std::printf("ok   ple_hash.%s (%zu tokens x %u heads == HF; batch%s/inc identical)\n",
                c.name.c_str(), T, n_heads, fresh ? "/null" : "");
}

} // namespace

int main() {
    const std::string path = vec_dir() + "/ple_hash_golden.txt";
    std::vector<GoldenCase> cases;
    try {
        cases = parse_golden(path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL [ple_hash.golden] %s\n", e.what());
        return 1;
    }
    if (cases.size() < 10) {
        std::fprintf(stderr, "FAIL [ple_hash.golden] only %zu cases, expected >= 10\n",
                    cases.size());
        return 1;
    }
    for (const auto& c : cases) run_case(c);

    // Euclidean-remainder edge, independent of the golden: a wrapped
    // negative mixed value must still land in [off_h, off_h + P_h).
    {
        const char* ctx = "ple_hash.remainder_edges";
        const int before = ember_test::failures();
        for (const auto& c : cases) {
            if (c.ngram != 3) continue;
            ember::PleSpec ps;
            ps.present = true;
            ps.ngram_size = c.ngram;
            ps.heads_per_ngram = c.heads_per_ngram;
            ps.n_heads = (c.ngram - 1) * c.heads_per_ngram;
            ps.eos_token_id = c.eos;
            ps.layer_multipliers = c.mult;
            ps.head_offsets = std::vector<uint64_t>(c.off.begin(), c.off.end());
            ps.head_vocab_sizes = std::vector<uint64_t>(c.voc.begin(), c.voc.end());
            ember::PleHasher h(ps); // non-const: push_and_rows mutates state
            std::vector<int64_t> rows(ps.n_heads);
            const int64_t big[4] = {248319, 999999, 31337, 1};
            h.reset();
            for (int64_t t : big) {
                h.push_and_rows(t, rows.data());
                for (uint32_t k = 0; k < ps.n_heads; ++k) {
                    const int64_t lo = c.off[k];
                    const int64_t hi = lo + c.voc[k];
                    if (rows[k] < lo || rows[k] >= hi) {
                        std::fprintf(stderr, "FAIL [%s] row out of head range: %lld not in [%lld,%lld)\n",
                                     ctx, (long long)rows[k], (long long)lo, (long long)hi);
                        ++ember_test::failures();
                    }
                }
            }
        }
        if (ember_test::failures() == before) std::printf("ok   %s\n", ctx);
    }

    std::printf("%s: ple hash parity, %d failure%s\n",
                ember_test::failures() == 0 ? "PASS" : "FAIL", ember_test::failures(),
                ember_test::failures() == 1 ? "" : "s");
    return ember_test::failures() == 0 ? 0 : 1;
}
