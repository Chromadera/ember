// P1b-B item 4: the n-gram table row gather (ember::NgramRowGather).
//
//   1. Synthetic tables for every shipped n-gram format (Q8_0, Q5_1, Q4_0,
//      IQ4_NL, BF16, F16, F8_E4M3) in small GGUFs written by gguf_writer.h:
//      the gathered staging must be BIT-IDENTICAL to ember::dequantize_row
//      of the same rows at independently computed addresses, and the F8
//      scalar side scale must be applied. read_side_scale is checked against
//      a written `.scale` tensor and against absence.
//   2. The P3d io_uring `O_DIRECT` page fetch, on synthetic tables for the
//      four formats that ship as PLE tables (IQ4_NL, F8_E4M3, Q8_0, BF16),
//      including rows that straddle a 4 KiB boundary and M = 1, 16, 256,
//      2048: byte-identical staging vs the mmap path (`max_abs == 0.0`), the
//      dedup counter, and the EMBER_PLE_IO env override.
//   3. The real local table when it exists (env EMBER_NGRAM_GGUF, default
//      the flash IQ3_S shard 1 — GgufFile opens splits from the first
//      shard): rows come from PleHasher on the real spec, including an EOS
//      mid-sequence; the gather is checked against direct dequant, and
//      timings are PRINTED (not asserted): us/token warm from the page
//      cache, with and without the madvise prefetch pass. `--cold` (argv)
//      first evicts the touched pages via MADV_DONTNEED and times cold
//      reads from NVMe; never registered in the timing path of ctest.
//   4. `io_uring_vs_mmap_real`: the review-§7 benchmark on the real 25.6 GB
//      PLE table — cold M = 2048 and M = 4096, mmap vs io_uring O_DIRECT,
//      interleaved A/B, first rep discarded, fresh random rows per rep, and
//      a bit-exact staging comparison. Numbers are printed, never asserted.
//
// This is a CPU test on purpose (plain ctest never touches the
// GPU); the pinned-staging H2D leg is exercised on the GPU in
// tests/hip/test_moe.cpp.
#include "ember/model_spec.h"
#include "ember/ngram_table.h"
#include "ember/ple_hash.h"
#include "ember/fitq.h"

#include "gguf_writer.h"
#include "harness.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_argc = 0;
char** g_argv = nullptr;

using ember::GgmlType;

struct Rng {
    uint64_t s = 0x51DE5;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1) {}
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * float((double)(next() >> 11) * (1.0 / 9007199254740992.0));
    }
};

uint16_t rand_f16_bits(Rng& r) {
    const uint32_t e = 1 + uint32_t(r.next() % 20);
    return uint16_t((e << 10) | (r.next() & 0x3FF));
}

// Random valid packed blocks for a row of `n` values of type `t`.
std::vector<uint8_t> rand_row(Rng& r, GgmlType t, uint32_t n) {
    const auto& ti = ember::ggml_type_info(t);
    const uint64_t nb = n / ti.block_size;
    std::vector<uint8_t> v(size_t(nb) * ti.type_size);
    for (uint64_t i = 0; i < nb; ++i) {
        uint8_t* b = v.data() + i * ti.type_size;
        switch (t) {
        case GgmlType::BF16:
        case GgmlType::F16: {
            for (size_t j = 0; j < ti.type_size / 2; ++j) {
                const uint16_t h = rand_f16_bits(r);
                std::memcpy(b + 2 * j, &h, 2);
            }
            break;
        }
        case GgmlType::F8_E4M3: {
            for (size_t j = 0; j < ti.type_size; ++j) {
                uint8_t x = uint8_t(r.next() & 0xFF);
                if ((x & 0x7F) == 0x7F) x &= 0x7E; // keep NaN out of the compare
                b[j] = x;
            }
            break;
        }
        case GgmlType::Q4_0:
        case GgmlType::Q5_1:
        case GgmlType::IQ4_NL:
        case GgmlType::Q8_0: {
            const uint16_t d = rand_f16_bits(r);
            std::memcpy(b, &d, 2);
            for (size_t j = 2; j < ti.type_size; ++j) b[j] = uint8_t(r.next() & 0xFF);
            break;
        }
        default:
            throw std::runtime_error("rand_row: unsupported type");
        }
    }
    return v;
}

// One GGUF holding the n-gram table (+ optionally an F32 `.scale` tensor).
std::string write_table_file(const std::string& path, GgmlType t, uint32_t row_values,
                             uint32_t rows, const std::vector<uint8_t>& table, float f8_scale,
                             bool with_scale) {
    ember_test::GgufBuilder g;
    g.kv_string("general.architecture", "test");
    const uint64_t ne[4] = {row_values, rows, 1, 1};
    uint64_t off = 0;
    g.tensor_info("per_layer_token_embd.weight", uint32_t(t), ne, 2, off);
    off = ember_test::align_up(off + table.size(), 32);
    if (with_scale) {
        const uint64_t ne_s[4] = {1, 1, 1, 1};
        g.tensor_info("per_layer_token_embd.scale", uint32_t(GgmlType::F32), ne_s, 1, off);
    }
    g.pad_to(ember_test::align_up(g.bytes().size(), 32), 0);
    g.raw(table.data(), table.size());
    if (with_scale) {
        g.pad_to(ember_test::align_up(g.bytes().size(), 32), 0);
        g.raw(reinterpret_cast<const uint8_t*>(&f8_scale), 4);
    }
    g.finalize();
    ember_test::write_file(path, g.bytes());
    return path;
}

// O_DIRECT needs a real filesystem (tmpfs rejects it), so the direct-path
// tables live under the build tree, next to the dequant vectors.
std::string ngram_io_dir() {
    const std::string dir = std::string(EMBER_TEST_VECTOR_DIR) + "/ngram_io";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    return dir;
}

// Row ids whose bytes cross a 4 KiB page boundary: they need the 8 KiB read.
std::vector<int64_t> straddling_rows(const ember::TensorView& view, uint64_t row_bytes,
                                    uint64_t n_rows, size_t want) {
    std::vector<int64_t> out;
    for (uint64_t r = 0; r < n_rows && out.size() < want; ++r) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(view.data) + r * row_bytes;
        if ((addr & 4095u) + row_bytes > 4096u) out.push_back(int64_t(r));
    }
    return out;
}

std::vector<uint8_t> random_table(Rng& rng, GgmlType t, uint32_t row_values, uint32_t rows,
                                  uint64_t row_bytes) {
    std::vector<uint8_t> table(size_t(rows) * row_bytes);
    for (uint32_t r = 0; r < rows; ++r) {
        const std::vector<uint8_t> row = rand_row(rng, t, row_values);
        std::memcpy(table.data() + size_t(r) * row_bytes, row.data(), row.size());
    }
    return table;
}

double max_abs_diff(const float* a, const float* b, size_t n) {
    double worst = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs(double(a[i]) - double(b[i]));
        if (d > worst) worst = d;
    }
    return worst;
}

void check_gather_bitexact(const ember::TensorView& view, ember::NgramRowGather& gather,
                           const std::vector<int64_t>& rows, uint32_t M, float f8_scale) {    gather.gather(rows.data(), M);
    const float* st = gather.staging();
    const auto& ti = ember::ggml_type_info(gather.type());
    const uint64_t row_bytes = uint64_t(gather.row_values()) / ti.block_size * ti.type_size;
    const uint32_t heads = gather.heads();
    bool ok = true;
    size_t bad = 0;
    for (uint32_t m = 0; m < M && ok; ++m) {
        for (uint32_t h = 0; h < heads && ok; ++h) {
            const uint64_t r = uint64_t(rows[size_t(m) * heads + h]);
            std::vector<float> ref(gather.row_values());
            // independent address arithmetic: straight from the view + row id
            ember::dequantize_row(gather.type(), view.data + r * row_bytes, ref.data(),
                                  gather.row_values());
            if (f8_scale != 1.0f) {
                for (auto& v : ref) v *= f8_scale;
            }
            const float* got = st + (size_t(m) * heads + h) * gather.row_values();
            if (std::memcmp(got, ref.data(), ref.size() * 4) != 0) {
                ok = false;
                bad = (size_t(m) * heads + h) * gather.row_values();
            }
        }
    }
    ember_test::expect_true(ok, "gather staging bit-exact vs dequantize_row (bad at " +
                                    std::to_string(bad) + ")");
}

EMBER_TEST(synthetic_formats) {
    const uint32_t row_values = 160, rows = 384, heads = 16, M = 4;
    const std::vector<std::pair<GgmlType, const char*>> types = {
        {GgmlType::Q8_0, "Q8_0"},   {GgmlType::Q5_1, "Q5_1"},   {GgmlType::Q4_0, "Q4_0"},
        {GgmlType::IQ4_NL, "IQ4_NL"}, {GgmlType::BF16, "BF16"}, {GgmlType::F16, "F16"},
        {GgmlType::F8_E4M3, "F8_E4M3"},
    };
    Rng rng(0xAB6);

    for (const auto& [t, tname] : types) {
        const auto& ti = ember::ggml_type_info(t);
        std::vector<uint8_t> table;
        {
            std::vector<uint8_t> tmp;
            tmp.reserve(size_t(rows) * (size_t(row_values) / ti.block_size * ti.type_size));
            for (uint32_t r = 0; r < rows; ++r) {
                std::vector<uint8_t> row = rand_row(rng, t, row_values);
                tmp.insert(tmp.end(), row.begin(), row.end());
            }
            table = std::move(tmp);
        }
        const bool is_f8 = t == GgmlType::F8_E4M3;
        const float f8_scale = 0.5f;
        const std::string path =
            write_table_file("/tmp/ember_p1b_ngram_" + std::string(tname) + ".gguf", t,
                             row_values, rows, table, f8_scale, is_f8);

        auto file = ember::GgufFile::open(path);
        const auto* info = file.find_tensor("per_layer_token_embd.weight");
        ember_test::expect_true(info != nullptr, std::string(tname) + ": tensor present");
        if (info == nullptr) continue;
        const ember::TensorView view = file.tensor_view(*info);

        if (is_f8) {
            const auto sc = ember::NgramRowGather::read_side_scale(file, info->name);
            ember_test::expect_true(sc.has_value(), "F8 .scale side tensor found");
            ember_test::expect_near(double(sc.value_or(0.0)), double(f8_scale), 0.0,
                                     "F8 .scale value");
        } else {
            const auto sc = ember::NgramRowGather::read_side_scale(file, info->name);
            ember_test::expect_true(!sc.has_value(), "no .scale for non-F8 table");
        }

        ember::NgramGatherConfig cfg;
        cfg.row_values = row_values;
        cfg.heads = heads;
        cfg.max_M = M;
        cfg.f8_scale = is_f8 ? f8_scale : 1.0f;
        auto gather = ember::NgramRowGather::open(view, cfg, nullptr);
        ember_test::expect_eq(gather->n_rows(), rows,
                              (std::string(tname) + ": row count").c_str());
        ember_test::expect_eq(gather->row_bytes(),
                              uint64_t(row_values) / ti.block_size * ti.type_size,
                              (std::string(tname) + ": row bytes").c_str());

        std::vector<int64_t> rids(size_t(M) * heads);
        for (auto& r : rids) r = int64_t(rng.next() % rows);
        check_gather_bitexact(view, *gather, rids, M, cfg.f8_scale);

        // out-of-range row id must throw (a hasher bug must not read garbage)
        {
            std::vector<int64_t> bad = rids;
            bad[0] = int64_t(rows) + 7;
            bool threw = false;
            try {
                gather->gather(bad.data(), M);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            ember_test::expect_true(threw, std::string(tname) + ": OOB row id throws");
        }
    }
}

// ---------------------------------------------------------------------------
// P3d: io_uring O_DIRECT page fetch, synthetic parity
// ---------------------------------------------------------------------------
EMBER_TEST(io_uring_synthetic_parity) {
    const uint32_t row_values = 160, heads = 16, rows = 16384;
    const uint32_t kMaxM = 2048;
    const uint32_t Ms[] = {1, 16, 256, 2048};
    const std::vector<std::pair<GgmlType, const char*>> types = {
        {GgmlType::IQ4_NL, "IQ4_NL"},
        {GgmlType::F8_E4M3, "F8_E4M3"},
        {GgmlType::Q8_0, "Q8_0"},
        {GgmlType::BF16, "BF16"},
    };
    Rng rng(0x1CE);
    const std::string dir = ngram_io_dir();
    int direct_types = 0;

    for (const auto& [t, tname] : types) {
        const auto& ti = ember::ggml_type_info(t);
        const uint64_t row_bytes = uint64_t(row_values) / ti.block_size * ti.type_size;
        const bool is_f8 = t == GgmlType::F8_E4M3;
        const float f8_scale = 0.75f;
        const std::string path = dir + "/synthetic_" + tname + ".gguf";
        write_table_file(path, t, row_values, rows,
                         random_table(rng, t, row_values, rows, row_bytes), f8_scale, is_f8);

        auto file = ember::GgufFile::open(path);
        const auto* info = file.find_tensor("per_layer_token_embd.weight");
        ember_test::expect_true(info != nullptr, std::string(tname) + ": tensor present");
        if (info == nullptr) continue;
        const ember::TensorView view = file.tensor_view(*info);

        // The direct path is only reachable through the shard path + absolute
        // byte offset that the TensorView now carries: check them against the
        // tensor's own metadata before using them.
        ember_test::expect_eq(view.file_offset,
                              file.shard_data_offset(view.file_index) + info->offset,
                              (std::string(tname) + ": view.file_offset == data_offset + offset")
                                  .c_str());
        ember_test::expect_true(view.shard_path != nullptr, std::string(tname) + ": shard_path set");
        if (view.shard_path != nullptr) {
            ember_test::expect_true(std::string(view.shard_path) == path,
                                    std::string(tname) + ": shard_path is the shard file");
        }

        ember::NgramGatherConfig base;
        base.row_values = row_values;
        base.heads = heads;
        base.max_M = kMaxM;
        base.f8_scale = is_f8 ? f8_scale : 1.0f;
        ember::NgramGatherConfig cm = base;
        cm.io = ember::NgramIo::Mmap;
        ember::NgramGatherConfig cu = base;
        cu.io = ember::NgramIo::Uring;
        auto gm = ember::NgramRowGather::open(view, cm, nullptr);
        auto gu = ember::NgramRowGather::open(view, cu, nullptr);
        if (gu->io_backend() != 1) {
            std::printf("SKIP io_uring_synthetic_parity (%s): %s\n", tname,
                        gu->io_backend_note());
            continue;
        }
        ++direct_types;

        const std::vector<int64_t> strad = straddling_rows(view, row_bytes, rows, 12);
        ember_test::expect_true(!strad.empty(),
                                std::string(tname) + ": table has page-straddling rows");

        for (uint32_t M : Ms) {
            std::vector<int64_t> ids(size_t(M) * heads);
            for (size_t i = 0; i < ids.size(); ++i) ids[i] = int64_t(rng.next() % rows);
            for (size_t i = 0; i < strad.size() && i < ids.size(); ++i) ids[i] = strad[i];

            gm->gather(ids.data(), M);
            gu->gather(ids.data(), M);
            const size_t nfloats = size_t(M) * heads * row_values;
            const double d = max_abs_diff(gm->staging(), gu->staging(), nfloats);
            ember_test::expect_true(d == 0.0,
                                    std::string(tname) + " M=" + std::to_string(M) +
                                        ": uring staging bit-identical to mmap (max_abs " +
                                        std::to_string(d) + ")");
            // and the direct gather is still bit-exact against dequantize_row
            check_gather_bitexact(view, *gu, ids, M, base.f8_scale);
            if (M >= 16) {
                ember_test::expect_true(gu->io_backend() == 1,
                                        std::string(tname) + ": direct backend actually used");
                ember_test::expect_true(gu->io_pages_fetched() > 0,
                                        std::string(tname) + ": O_DIRECT pages fetched");
                ember_test::expect_true(gu->io_pages_fetched() < uint64_t(M) * heads,
                                        std::string(tname) + ": shared 4 KiB pages deduplicated");
            }
            std::printf("JSON {\"area\":\"ngram_io\",\"table\":\"synthetic_%s\",\"M\":%u,"
                        "\"pages_fetched\":%llu,\"rows\":%u,\"max_abs\":%.1f}\n",
                        tname, M, static_cast<unsigned long long>(gu->io_pages_fetched()),
                        uint32_t(M) * heads, d);
        }
    }
    if (direct_types == 0) {
        std::printf("SKIP io_uring_synthetic_parity: no filesystem here supports O_DIRECT\n");
    }
}

// EMBER_PLE_IO=mmap|uring must override the Auto default (and cfg.io overrides
// the env, which is what makes the parity test above deterministic).
EMBER_TEST(io_uring_env_override) {
    const uint32_t row_values = 160, heads = 16, rows = 2048;
    const auto& ti = ember::ggml_type_info(GgmlType::IQ4_NL);
    const uint64_t row_bytes = uint64_t(row_values) / ti.block_size * ti.type_size;
    Rng rng(0xE17);
    const std::string path = ngram_io_dir() + "/env_override_IQ4_NL.gguf";
    write_table_file(path, GgmlType::IQ4_NL, row_values, rows,
                     random_table(rng, GgmlType::IQ4_NL, row_values, rows, row_bytes), 1.0f,
                     false);
    auto file = ember::GgufFile::open(path);
    const auto* info = file.find_tensor("per_layer_token_embd.weight");
    if (info == nullptr) {
        ember_test::expect_true(false, "env test: tensor present");
        return;
    }
    const ember::TensorView view = file.tensor_view(*info);

    ember::NgramGatherConfig cfg;
    cfg.row_values = row_values;
    cfg.heads = heads;
    cfg.max_M = 64;
    cfg.io = ember::NgramIo::Auto;
    std::vector<int64_t> ids(size_t(64) * heads);
    for (auto& r : ids) r = int64_t(rng.next() % rows);

    const bool have_direct = [&]() {
        auto g = ember::NgramRowGather::open(view, cfg, nullptr);
        return g->io_backend() == 1;
    }();

    ::setenv("EMBER_PLE_IO", "mmap", 1);
    {
        auto g = ember::NgramRowGather::open(view, cfg, nullptr);
        g->gather(ids.data(), 64);
        ember_test::expect_true(g->io_backend() == 0, "EMBER_PLE_IO=mmap forces the mmap path");
    }
    ::setenv("EMBER_PLE_IO", "uring", 1);
    {
        auto g = ember::NgramRowGather::open(view, cfg, nullptr);
        if (have_direct) {
            g->gather(ids.data(), 64);
            ember_test::expect_true(g->io_backend() == 1,
                                    "EMBER_PLE_IO=uring forces the direct path");
        } else {
            g->gather(ids.data(), 64); // must not throw when the ring is unavailable
            ember_test::expect_true(g->io_backend() == 0, "uring unavailable -> mmap fallback");
        }
    }
    ::unsetenv("EMBER_PLE_IO");
    {
        // Auto uses parallel io_uring + decode row cache at M < 16 and direct
        // prefill at M >= 16 whenever the O_DIRECT probe succeeds (else mmap).
        auto g = ember::NgramRowGather::open(view, cfg, nullptr);
        g->gather(ids.data(), 1);
        if (have_direct) {
            ember_test::expect_true(g->io_backend() == 1,
                                    "auto uses io_uring + decode cache for single-token decode");
            g->gather(ids.data(), 16);
            ember_test::expect_true(g->io_backend() == 1, "auto uses the direct path at M >= 16");
        } else {
            ember_test::expect_true(g->io_backend() == 0,
                                    "auto falls back to mmap when direct I/O is unavailable");
        }
    }
}

// ---------------------------------------------------------------------------
// P3d: the real 25.6 GB PLE table, cold, mmap vs io_uring O_DIRECT
// ---------------------------------------------------------------------------
EMBER_TEST(io_uring_vs_mmap_real) {
    const char* env = std::getenv("EMBER_NGRAM_GGUF");
    const std::string path = (env && *env) ? std::string(env) : std::string();
    FILE* probe = path.empty() ? nullptr : std::fopen(path.c_str(), "rb");
    if (probe == nullptr) {
        std::printf("SKIP io_uring_vs_mmap_real (set EMBER_NGRAM_GGUF to a real GGUF)\n");
        return;
    }
    std::fclose(probe);

    auto file = ember::GgufFile::open(path);
    const ember::ModelSpec spec = ember::build_model_spec(file);
    const auto* info = file.find_tensor("per_layer_token_embd.weight");
    ember_test::expect_true(info != nullptr, "real table present");
    if (info == nullptr) return;
    const ember::TensorView view = file.tensor_view(*info);

    ember::NgramGatherConfig base;
    base.row_values = spec.ple.head_dim;
    base.heads = spec.ple.n_heads;
    base.max_M = 4096;
    const auto f8s = ember::NgramRowGather::read_side_scale(file, "per_layer_token_embd.weight");
    if (f8s) base.f8_scale = *f8s;
    ember::NgramGatherConfig cm = base;
    cm.io = ember::NgramIo::Mmap;
    ember::NgramGatherConfig cu = base;
    cu.io = ember::NgramIo::Uring;

    auto gm = ember::NgramRowGather::open(view, cm, nullptr);
    auto gu = ember::NgramRowGather::open(view, cu, nullptr);
    if (gu->io_backend() != 1) {
        std::printf("SKIP io_uring_vs_mmap_real: %s\n", gu->io_backend_note());
        return;
    }
    const uint32_t heads = gu->heads();
    const uint32_t rv = gu->row_values();
    const uint64_t total_rows = gu->n_rows();
    std::printf("JSON {\"area\":\"ngram_io\",\"table\":\"real_flash_iq4nl\",\"rows\":%llu,"
                "\"row_bytes\":%llu,\"shard\":\"%s\"}\n",
                static_cast<unsigned long long>(total_rows),
                static_cast<unsigned long long>(gu->row_bytes()), view.shard_path);

    using clock = std::chrono::steady_clock;
    auto ms_since = [](clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    };
    Rng rng(0x5EED);

    for (uint32_t M : {2048u, 4096u}) {
        std::vector<int64_t> ids(size_t(M) * heads);
        double sum_m = 0.0, sum_u = 0.0;
        int kept = 0;
        for (int rep = 0; rep < 5; ++rep) {
            for (auto& r : ids) r = int64_t(rng.next() % total_rows);
            double tm = 0.0, tu = 0.0;
            auto run_mmap = [&]() {
                gm->evict(ids.data(), M); // cold: drop the pages we are about to touch
                const auto t0 = clock::now();
                gm->gather(ids.data(), M);
                return ms_since(t0);
            };
            auto run_uring = [&]() {
                gm->evict(ids.data(), M); // keeps the mmap side honest, not needed by O_DIRECT
                const auto t0 = clock::now();
                gu->gather(ids.data(), M);
                return ms_since(t0);
            };
            if (rep % 2 == 0) {
                tm = run_mmap();
                tu = run_uring();
            } else {
                tu = run_uring();
                tm = run_mmap();
            }
            const double d = max_abs_diff(gm->staging(), gu->staging(),
                                          size_t(M) * heads * rv);
            ember_test::expect_true(d == 0.0,
                                    "real M=" + std::to_string(M) +
                                        ": uring staging bit-identical to mmap (max_abs " +
                                        std::to_string(d) + ")");
            if (rep == 0) continue; // discard the first (cold driver / cold ring) rep
            sum_m += tm;
            sum_u += tu;
            ++kept;
        }
        const double mean_m = sum_m / kept;
        const double mean_u = sum_u / kept;
        std::printf("JSON {\"area\":\"ngram_io\",\"table\":\"real_flash_iq4nl\",\"M\":%u,"
                    "\"backend\":\"mmap\",\"ms\":%.3f,\"us_per_token\":%.3f,"
                    "\"label\":\"cold\",\"reps\":%d}\n",
                    M, mean_m, mean_m * 1000.0 / M, kept);
        std::printf("JSON {\"area\":\"ngram_io\",\"table\":\"real_flash_iq4nl\",\"M\":%u,"
                    "\"backend\":\"io_uring_odirect\",\"ms\":%.3f,\"us_per_token\":%.3f,"
                    "\"label\":\"cold\",\"reps\":%d}\n",
                    M, mean_u, mean_u * 1000.0 / M, kept);
        std::printf("JSON {\"area\":\"ngram_io\",\"table\":\"real_flash_iq4nl\",\"M\":%u,"
                    "\"speedup_mmap_over_uring\":%.3f,\"label\":\"cold\"}\n",
                    M, mean_m / mean_u);
    }
}

// A filesystem that refuses O_DIRECT (WSL2's 9p/drvfs) or a shard that cannot
// be opened direct must fall back to the mmap path silently and still produce
// identical bytes, even when the direct backend was explicitly requested.
EMBER_TEST(io_uring_fallback) {
    const uint32_t row_values = 160, heads = 16, rows = 512;
    const auto& ti = ember::ggml_type_info(GgmlType::IQ4_NL);
    const uint64_t row_bytes = uint64_t(row_values) / ti.block_size * ti.type_size;
    Rng rng(0xFA11);
    const std::string path = ngram_io_dir() + "/fallback_IQ4_NL.gguf";
    write_table_file(path, GgmlType::IQ4_NL, row_values, rows,
                     random_table(rng, GgmlType::IQ4_NL, row_values, rows, row_bytes), 1.0f,
                     false);
    auto file = ember::GgufFile::open(path);
    const auto* info = file.find_tensor("per_layer_token_embd.weight");
    if (info == nullptr) {
        ember_test::expect_true(false, "fallback: tensor present");
        return;
    }
    const ember::TensorView view = file.tensor_view(*info);

    ember::NgramGatherConfig cfg;
    cfg.row_values = row_values;
    cfg.heads = heads;
    cfg.max_M = 256;
    cfg.io = ember::NgramIo::Uring; // force it; this path cannot be opened direct
    cfg.file_path = "/nonexistent/ember/shard.gguf";
    auto g = ember::NgramRowGather::open(view, cfg, nullptr);
    std::vector<int64_t> ids(size_t(256) * heads);
    for (auto& r : ids) r = int64_t(rng.next() % rows);
    g->gather(ids.data(), 256);
    ember_test::expect_true(g->io_backend() == 0,
                            "a failed direct probe keeps the mmap backend");
    ember_test::expect_true(g->io_backend_note()[0] != '\0',
                            "the fallback records why the direct path is off");
    std::printf("JSON {\"area\":\"ngram_io\",\"test\":\"fallback\",\"note\":\"%s\"}\n",
                g->io_backend_note());
    ember_test::expect_eq(g->io_pages_fetched(), 0, "no O_DIRECT pages on the fallback path");
    check_gather_bitexact(view, *g, ids, 256, 1.0f);
}

EMBER_TEST(real_flash_table) {
    const char* env = std::getenv("EMBER_NGRAM_GGUF");
    const std::string path = (env && *env) ? std::string(env) : std::string();
    FILE* probe = path.empty() ? nullptr : std::fopen(path.c_str(), "rb");
    if (probe == nullptr) {
        std::printf("SKIP real_flash_table (set EMBER_NGRAM_GGUF to a real GGUF)\n");
        return;
    }
    std::fclose(probe);

    auto file = ember::GgufFile::open(path);
    const ember::ModelSpec spec = ember::build_model_spec(file);
    const auto* info = file.find_tensor("per_layer_token_embd.weight");
    ember_test::expect_true(info != nullptr, "real table: per_layer_token_embd.weight present");
    if (info == nullptr) return;
    const ember::TensorView view = file.tensor_view(*info);
    ember_test::expect_true(view.ggml_type_id == uint32_t(GgmlType::IQ4_NL),
                            "real table type is IQ4_NL");

    ember::PleHasher hasher(spec.ple);
    const uint32_t heads = hasher.rows_per_token();
    ember_test::expect_eq(heads, spec.ple.n_heads, "hasher heads == spec heads");
    ember_test::expect_eq(view.ne[0], spec.ple.head_dim,
                          "real table ne[0] == ple head dim");

    // a 64-token history with an EOS mid-sequence (segment reset) and
    // realistic token ids
    Rng rng(0xF1A5);
    const uint32_t T = 64;
    std::vector<int64_t> toks;
    for (uint32_t i = 0; i < T; ++i) {
        toks.push_back(i == 31 ? spec.ple.eos_token_id : int64_t(rng.next() % spec.vocab));
    }
    std::vector<int64_t> rows(size_t(T) * heads);
    hasher.reset();
    for (uint32_t i = 0; i < T; ++i) hasher.push_and_rows(toks[i], rows.data() + size_t(i) * heads);
    bool in_range = true;
    for (int64_t r : rows) in_range = in_range && r >= 0 && uint64_t(r) < spec.ple.total_rows;
    ember_test::expect_true(in_range, "hashed rows within the real table");

    ember::NgramGatherConfig cfg;
    cfg.row_values = spec.ple.head_dim;
    cfg.heads = heads;
    cfg.max_M = T;
    cfg.io = ember::NgramIo::Mmap; // "Ember today" numbers: the page-cache path
    auto gather = ember::NgramRowGather::open(view, cfg, nullptr);

    check_gather_bitexact(view, *gather, rows, T, 1.0f);

    // ---- timing (printed, never asserted) -----------------------------------
    auto time_gather = [&](bool advise) {
        gather->gather(rows.data(), T); // warm the touched pages once
        const auto t0 = std::chrono::steady_clock::now();
        constexpr int kReps = 8;
        for (int rep = 0; rep < kReps; ++rep) {
            if (advise) gather->prefetch(rows.data(), T);
            gather->gather(rows.data(), T);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count() / double(kReps);
        return ms;
    };
    const double ms_plain = time_gather(false);
    const double ms_advise = time_gather(true);
    std::printf("JSON {\"area\":\"ngram\",\"table\":\"real_flash_iq4nl\",\"rows\":%u,"
                "\"us_per_token_plain\":%.2f,\"us_per_token_prefetch\":%.2f,\"label\":\"warm\"}\n",
                uint32_t(gather->n_rows()), ms_plain * 1000.0 / T, ms_advise * 1000.0 / T);

    for (int i = 1; i < g_argc; ++i) {
        if (std::strcmp(g_argv[i], "--cold") == 0) {
            gather->evict(rows.data(), T);
            const auto t0 = std::chrono::steady_clock::now();
            gather->gather(rows.data(), T);
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::printf("JSON {\"area\":\"ngram\",\"table\":\"real_flash_iq4nl\","
                        "\"us_per_token_cold\":%.2f,\"label\":\"cold-madvise-dontneed\"}\n",
                        ms * 1000.0 / T);
            // and cold WITH a prefetch pass issued ahead
            gather->evict(rows.data(), T);
            const auto t2 = std::chrono::steady_clock::now();
            gather->prefetch(rows.data(), T);
            gather->gather(rows.data(), T);
            const auto t3 = std::chrono::steady_clock::now();
            std::printf("JSON {\"area\":\"ngram\",\"table\":\"real_flash_iq4nl\","
                        "\"us_per_token_cold_prefetch\":%.2f,\"label\":\"cold-madvise-willneed\"}\n",
                        std::chrono::duration<double, std::milli>(t3 - t2).count() * 1000.0 / T);
        }
    }
}

EMBER_TEST(fitq_multishard_int8row_and_packedrow) {
    namespace fs = std::filesystem;
    const fs::path tmp_path = fs::temp_directory_path() / "ember_test_fitq_ngram_backing.bin";
    constexpr uint32_t D = 160;
    constexpr uint32_t R0 = 96;
    constexpr uint32_t R1 = 80;
    constexpr uint32_t H = 4;
    constexpr uint32_t M = 18;
    Rng rng(0xF1701u);

    // 1. Int8Row multi-shard test (backed by a real file for both mmap & io_uring)
    std::vector<uint8_t> u8_0(size_t(R0) * D), u8_1(size_t(R1) * D);
    std::vector<uint16_t> sc_0(R0), sc_1(R1);
    for (auto& x : u8_0) x = uint8_t(rng.next() & 0xFF);
    for (auto& x : u8_1) x = uint8_t(rng.next() & 0xFF);
    for (auto& x : sc_0) x = rand_f16_bits(rng);
    for (auto& x : sc_1) x = rand_f16_bits(rng);

    std::vector<uint8_t> file_buf(4096, 0); // start shard 0 at page-aligned 4096
    const uint64_t off0 = file_buf.size();
    file_buf.insert(file_buf.end(), u8_0.begin(), u8_0.end());
    while (file_buf.size() % 64) file_buf.push_back(0);
    const uint64_t off1 = file_buf.size();
    file_buf.insert(file_buf.end(), u8_1.begin(), u8_1.end());
    file_buf.resize(file_buf.size() + 4096, 0);
    {
        FILE* fp = std::fopen(tmp_path.c_str(), "wb");
        ember_test::expect_true(fp != nullptr, "open fitq ngram temp file");
        std::fwrite(file_buf.data(), 1, file_buf.size(), fp);
        std::fclose(fp);
    }

    ember::WeightView s0, s1;
    s0.codec = ember::WeightCodec::FitqInt8Row;
    s0.ne[0] = D; s0.ne[1] = R0;
    s0.data = u8_0.data(); s0.nbytes = u8_0.size();
    s0.s_row = sc_0.data();
    s0.file_offset = off0; s0.file_path = tmp_path.c_str();
    s1.codec = ember::WeightCodec::FitqInt8Row;
    s1.ne[0] = D; s1.ne[1] = R1;
    s1.data = u8_1.data(); s1.nbytes = u8_1.size();
    s1.s_row = sc_1.data();
    s1.file_offset = off1; s1.file_path = tmp_path.c_str();

    std::vector<int64_t> rows(size_t(M) * H);
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = int64_t(rng.next() % (R0 + R1));

    ember::NgramGatherConfig cfg;
    cfg.heads = H; cfg.row_values = D; cfg.max_M = M; cfg.io = ember::NgramIo::Mmap;
    auto gm = ember::NgramRowGather::open_fitq({s0, s1}, cfg, nullptr);
    ember_test::expect_eq(gm->n_rows(), uint64_t(R0 + R1), "fitq int8row total rows");
    gm->gather(rows.data(), M);

    std::vector<float> ref(D);
    for (size_t i = 0; i < rows.size(); ++i) {
        const uint64_t r = uint64_t(rows[i]);
        if (r < R0) ember::fitq::decode_int8row_row(u8_0.data(), sc_0.data(), D, r, ref.data());
        else ember::fitq::decode_int8row_row(u8_1.data(), sc_1.data(), D, r - R0, ref.data());
        const float* got = gm->staging() + i * D;
        for (uint32_t j = 0; j < D; ++j) {
            ember_test::expect_true(std::memcmp(&got[j], &ref[j], 4) == 0, "int8row bitexact");
        }
    }

    // Check io_uring if supported on tmpfs/filesystem
    cfg.io = ember::NgramIo::Auto;
    auto gu = ember::NgramRowGather::open_fitq({s0, s1}, cfg, nullptr);
    gu->gather(rows.data(), M);
    ember_test::expect_true(std::memcmp(gu->staging(), gm->staging(), size_t(M) * H * D * 4) == 0,
                            "fitq int8row auto/uring matches mmap bit-exact");

    // 2. PackedRow multi-shard test (t3)
    const int code = 2; // FitqT3
    const uint32_t sw = ember::fitq::packedrow_stride_words(code, D);
    std::vector<uint32_t> pr_0(size_t(R0) * sw, 0), pr_1(size_t(R1) * sw, 0);
    for (auto& x : pr_0) x = uint32_t(rng.next() & 0xFFFFFFFFu);
    for (auto& x : pr_1) x = uint32_t(rng.next() & 0xFFFFFFFFu);
    // Clear tail pad bits so decode_packedrow_row accepts them cleanly
    const uint32_t full = D / 256u;
    const uint32_t tail = D % 256u;
    const uint32_t keep_bits = tail * ember::fitq::kCodes[code].kS;
    auto zero_tail_pad = [&](std::vector<uint32_t>& buf, uint32_t nr) {
        for (uint32_t r = 0; r < nr; ++r) {
            uint32_t* tw = buf.data() + size_t(r) * sw + full * ember::fitq::kCodes[code].W;
            const uint32_t rw = ember::fitq::ring_words(code, tail);
            for (uint32_t b = keep_bits; b < rw * 32u; ++b) {
                tw[b / 32u] &= ~(1u << (b % 32u));
            }
        }
    };
    zero_tail_pad(pr_0, R0);
    zero_tail_pad(pr_1, R1);

    ember::WeightView p0, p1;
    p0.codec = ember::WeightCodec::FitqPackedRow;
    p0.row_code = ember::WeightCodec::FitqT3;
    p0.row_stride_words = sw;
    p0.unit = 0.05f;
    p0.ne[0] = D; p0.ne[1] = R0;
    p0.data = reinterpret_cast<const uint8_t*>(pr_0.data()); p0.nbytes = pr_0.size() * 4;
    p0.s_row = sc_0.data();

    p1 = p0;
    p1.ne[1] = R1;
    p1.data = reinterpret_cast<const uint8_t*>(pr_1.data()); p1.nbytes = pr_1.size() * 4;
    p1.s_row = sc_1.data();

    cfg.io = ember::NgramIo::Mmap;
    auto gp = ember::NgramRowGather::open_fitq({p0, p1}, cfg, nullptr);
    gp->gather(rows.data(), M);
    for (size_t i = 0; i < rows.size(); ++i) {
        const uint64_t r = uint64_t(rows[i]);
        const bool ok = (r < R0)
            ? ember::fitq::decode_packedrow_row(code, pr_0.data(), sc_0.data(), 0.05f, D, r, ref.data())
            : ember::fitq::decode_packedrow_row(code, pr_1.data(), sc_1.data(), 0.05f, D, r - R0, ref.data());
        ember_test::expect_true(ok, "packedrow decode ref ok");
        const float* got = gp->staging() + i * D;
        for (uint32_t j = 0; j < D; ++j) {
            ember_test::expect_true(std::memcmp(&got[j], &ref[j], 4) == 0, "packedrow bitexact");
        }
    }
    fs::remove(tmp_path);
}

EMBER_TEST(repeated_decode_small_m_gathers) {
    const uint32_t row_values = 160, heads = 16, rows = 512;
    const auto& ti = ember::ggml_type_info(GgmlType::Q8_0);
    const uint64_t row_bytes = uint64_t(row_values) / ti.block_size * ti.type_size;
    Rng rng(0xDEC0DEu);
    const std::string path = "/tmp/ember_p1b_ngram_decode_ring_Q8_0.gguf";
    write_table_file(path, GgmlType::Q8_0, row_values, rows,
                     random_table(rng, GgmlType::Q8_0, row_values, rows, row_bytes), 1.0f, false);
    auto file = ember::GgufFile::open(path);
    const auto* info = file.find_tensor("per_layer_token_embd.weight");
    ember_test::expect_true(info != nullptr, "decode ring test: tensor present");
    if (info == nullptr) return;
    const ember::TensorView view = file.tensor_view(*info);

    ember::NgramGatherConfig cfg;
    cfg.row_values = row_values;
    cfg.heads = heads;
    cfg.max_M = 8;
    cfg.io = ember::NgramIo::Mmap;
    auto gather = ember::NgramRowGather::open(view, cfg, nullptr);

    // Exercise > 256 repeated M < 8 decode gathers (crossing kDecodeReclaimMaxTokens).
    const uint32_t ms[] = {1, 2, 4, 7};
    for (uint32_t step = 0; step < 300; ++step) {
        const uint32_t M = ms[step % 4];
        std::vector<int64_t> rids(size_t(M) * heads);
        for (auto& r : rids) r = int64_t(rng.next() % rows);
        if (step == 0 || step == 256 || step == 299) {
            check_gather_bitexact(view, *gather, rids, M, 1.0f);
        } else {
            gather->gather(rids.data(), M);
        }
    }
    ember_test::expect_true(gather->io_backend() == 0, "repeated decode stays on mmap");
}

// ---------------------------------------------------------------------------
// Parallel io_uring decode row cache parity (GGUF + FITQ): M < 16 vs M >= 16
// vs mmap reference, covering cold misses, warm cache hits, mixed hit+miss,
// duplicate rows inside a batch, page-straddling rows, and evict() reload.
// ---------------------------------------------------------------------------
EMBER_TEST(io_uring_decode_row_cache_parity) {
    namespace fs = std::filesystem;
    const std::string dir = ngram_io_dir();
    Rng rng(0xCA5E01u);

    // 1. GGUF formats (F8_E4M3 with side scale, Q8_0, IQ4_NL, BF16)
    const uint32_t row_values = 160u;
    const uint32_t heads = 16u;
    const uint32_t n_rows = 4096u;
    const std::vector<std::pair<GgmlType, const char*>> gguf_types = {
        {GgmlType::F8_E4M3, "F8_E4M3"},
        {GgmlType::Q8_0, "Q8_0"},
        {GgmlType::IQ4_NL, "IQ4_NL"},
        {GgmlType::BF16, "BF16"},
    };

    for (const auto& [t, tname] : gguf_types) {
        const auto& ti = ember::ggml_type_info(t);
        const uint64_t rb = uint64_t(row_values) / ti.block_size * ti.type_size;
        const bool is_f8 = (t == GgmlType::F8_E4M3);
        const float f8_scale = 0.625f;
        const std::string path = dir + "/decode_cache_" + tname + ".gguf";
        write_table_file(path, t, row_values, n_rows,
                         random_table(rng, t, row_values, n_rows, rb), f8_scale, is_f8);

        auto file = ember::GgufFile::open(path);
        const auto* info = file.find_tensor("per_layer_token_embd.weight");
        ember_test::expect_true(info != nullptr, std::string(tname) + ": decode cache tensor");
        if (info == nullptr) continue;
        const ember::TensorView view = file.tensor_view(*info);
        const std::vector<int64_t> strad = straddling_rows(view, rb, n_rows, 8);

        ember::NgramGatherConfig base;
        base.row_values = row_values;
        base.heads = heads;
        base.max_M = 16u;
        base.f8_scale = is_f8 ? f8_scale : 1.0f;

        ember::NgramGatherConfig cm = base;
        cm.io = ember::NgramIo::Mmap;
        ember::NgramGatherConfig ca = base;
        ca.io = ember::NgramIo::Auto;

        auto gm = ember::NgramRowGather::open(view, cm, nullptr);
        auto gd = ember::NgramRowGather::open(view, ca, nullptr);
        auto gp = ember::NgramRowGather::open(view, ca, nullptr);
        const bool direct_active = (gd->io_backend() == 1);

        // Cold M = 4 batch with straddling rows and repeated tokens/row ids.
        constexpr uint32_t kDecM = 4u;
        std::vector<int64_t> dec_ids(size_t(kDecM) * heads);
        for (size_t i = 0; i < dec_ids.size(); ++i) {
            dec_ids[i] = int64_t(rng.next() % (n_rows / 2u));
        }
        for (size_t i = 0; i < strad.size() && i < heads; ++i) {
            dec_ids[i] = strad[i];
        }
        // Repeat token 0 into token 2 (in-batch duplicates).
        for (uint32_t h = 0; h < heads; ++h) {
            dec_ids[size_t(2u) * heads + h] = dec_ids[h];
        }

        const size_t dec_bytes = size_t(kDecM) * heads * row_values * sizeof(float);
        gm->gather(dec_ids.data(), kDecM);
        gd->gather(dec_ids.data(), kDecM);
        ember_test::expect_true(std::memcmp(gm->staging(), gd->staging(), dec_bytes) == 0,
                                std::string(tname) + ": cold M=4 decode matches mmap bit-exact");
        if (direct_active) {
            ember_test::expect_true(gd->io_backend() == 1,
                                    std::string(tname) + ": cold M=4 uses io_uring");
            ember_test::expect_true(gd->io_pages_fetched() > 0u,
                                    std::string(tname) + ": cold M=4 fetches O_DIRECT pages");
        }

        // Warm hit: exact same M = 4 batch must hit the decode row cache with 0 pages fetched.
        gd->gather(dec_ids.data(), kDecM);
        ember_test::expect_true(std::memcmp(gm->staging(), gd->staging(), dec_bytes) == 0,
                                std::string(tname) + ": warm M=4 cache hit matches mmap bit-exact");
        if (direct_active) {
            ember_test::expect_true(gd->io_backend() == 1,
                                    std::string(tname) + ": warm M=4 reports io_uring backend");
            ember_test::expect_eq(gd->io_pages_fetched(), uint64_t(0),
                                  (std::string(tname) + ": warm M=4 fetches 0 pages").c_str());
        }

        // Mixed hit + miss batch: tokens 0..1 cached, tokens 2..3 brand-new rows from upper half.
        std::vector<int64_t> mix_ids = dec_ids;
        for (size_t i = size_t(2u) * heads; i < mix_ids.size(); ++i) {
            mix_ids[i] = int64_t((n_rows / 2u) + (rng.next() % (n_rows / 2u)));
        }
        gm->gather(mix_ids.data(), kDecM);
        gd->gather(mix_ids.data(), kDecM);
        ember_test::expect_true(std::memcmp(gm->staging(), gd->staging(), dec_bytes) == 0,
                                std::string(tname) + ": mixed hit+miss M=4 matches mmap bit-exact");
        if (direct_active) {
            ember_test::expect_true(gd->io_pages_fetched() > 0u,
                                    std::string(tname) + ": mixed M=4 fetches missed pages");
        }

        // Parity against M = 16 prefill io_uring gather on the same first 4 tokens.
        std::vector<int64_t> pf_ids(size_t(16u) * heads);
        std::memcpy(pf_ids.data(), mix_ids.data(), mix_ids.size() * sizeof(int64_t));
        for (size_t i = mix_ids.size(); i < pf_ids.size(); ++i) {
            pf_ids[i] = int64_t(rng.next() % n_rows);
        }
        gp->gather(pf_ids.data(), 16u);
        ember_test::expect_true(std::memcmp(gd->staging(), gp->staging(), dec_bytes) == 0,
                                std::string(tname) + ": M=4 decode cache matches M=16 prefill");

        // evict() invalidates the decode cache so a repeat gather re-fetches bit-identically.
        gd->evict(dec_ids.data(), kDecM);
        gm->gather(dec_ids.data(), kDecM);
        gd->gather(dec_ids.data(), kDecM);
        ember_test::expect_true(std::memcmp(gm->staging(), gd->staging(), dec_bytes) == 0,
                                std::string(tname) + ": post-evict M=4 matches mmap bit-exact");
        if (direct_active) {
            ember_test::expect_true(gd->io_pages_fetched() > 0u,
                                    std::string(tname) + ": post-evict M=4 re-fetches pages");
        }
    }

    // 2. FITQ multi-shard (FitqInt8Row AND FitqPackedRow backed by real file in ngram_io_dir)
    const uint32_t D = 160u;
    const uint32_t R0 = 320u;
    const uint32_t R1 = 288u;
    const uint32_t H = 8u;

    std::vector<uint8_t> u8_0(size_t(R0) * D), u8_1(size_t(R1) * D);
    std::vector<uint16_t> sc_0(R0), sc_1(R1);
    for (auto& x : u8_0) x = uint8_t(rng.next() & 0xFFu);
    for (auto& x : u8_1) x = uint8_t(rng.next() & 0xFFu);
    for (auto& x : sc_0) x = rand_f16_bits(rng);
    for (auto& x : sc_1) x = rand_f16_bits(rng);

    const int pr_code = 2; // FitqT3
    const uint32_t sw = ember::fitq::packedrow_stride_words(pr_code, D);
    std::vector<uint32_t> pr_0(size_t(R0) * sw, 0u), pr_1(size_t(R1) * sw, 0u);
    for (auto& x : pr_0) x = uint32_t(rng.next() & 0xFFFFFFFFu);
    for (auto& x : pr_1) x = uint32_t(rng.next() & 0xFFFFFFFFu);
    {
        const uint32_t full = D / 256u;
        const uint32_t tail = D % 256u;
        const uint32_t keep_bits = tail * ember::fitq::kCodes[pr_code].kS;
        const uint32_t rw = ember::fitq::ring_words(pr_code, tail);
        auto clear_tail = [&](std::vector<uint32_t>& buf, uint32_t nr) {
            for (uint32_t r = 0; r < nr; ++r) {
                uint32_t* tw = buf.data() + size_t(r) * sw + full * ember::fitq::kCodes[pr_code].W;
                for (uint32_t b = keep_bits; b < rw * 32u; ++b) {
                    tw[b / 32u] &= ~(1u << (b % 32u));
                }
            }
        };
        clear_tail(pr_0, R0);
        clear_tail(pr_1, R1);
    }

    const fs::path fitq_path = fs::path(dir) / "decode_cache_fitq.bin";
    std::vector<uint8_t> fbuf(4096u, 0u);
    const uint64_t u8_off0 = fbuf.size();
    fbuf.insert(fbuf.end(), u8_0.begin(), u8_0.end());
    while (fbuf.size() % 64u != 0u) fbuf.push_back(0u);
    const uint64_t u8_off1 = fbuf.size();
    fbuf.insert(fbuf.end(), u8_1.begin(), u8_1.end());
    while (fbuf.size() % 4096u != 0u) fbuf.push_back(0u);
    const uint64_t pr_off0 = fbuf.size();
    const auto* pr0_bytes = reinterpret_cast<const uint8_t*>(pr_0.data());
    fbuf.insert(fbuf.end(), pr0_bytes, pr0_bytes + pr_0.size() * 4u);
    while (fbuf.size() % 64u != 0u) fbuf.push_back(0u);
    const uint64_t pr_off1 = fbuf.size();
    const auto* pr1_bytes = reinterpret_cast<const uint8_t*>(pr_1.data());
    fbuf.insert(fbuf.end(), pr1_bytes, pr1_bytes + pr_1.size() * 4u);
    fbuf.resize(fbuf.size() + 4096u, 0u);
    {
        FILE* fp = std::fopen(fitq_path.c_str(), "wb");
        ember_test::expect_true(fp != nullptr, "FITQ decode cache: open backing file");
        if (fp != nullptr) {
            std::fwrite(fbuf.data(), 1, fbuf.size(), fp);
            std::fclose(fp);
        }
    }
    const std::string fitq_path_str = fitq_path.string();

    auto run_fitq_case = [&](const char* label, const std::vector<ember::WeightView>& shards) {
        ember::NgramGatherConfig base;
        base.heads = H;
        base.row_values = D;
        base.max_M = 16u;

        ember::NgramGatherConfig cm = base;
        cm.io = ember::NgramIo::Mmap;
        ember::NgramGatherConfig ca = base;
        ca.io = ember::NgramIo::Auto;

        auto gm = ember::NgramRowGather::open_fitq(shards, cm, nullptr);
        auto gd = ember::NgramRowGather::open_fitq(shards, ca, nullptr);
        auto gp = ember::NgramRowGather::open_fitq(shards, ca, nullptr);
        const bool direct_active = (gd->io_backend() == 1);

        constexpr uint32_t kDecM = 4u;
        const uint32_t tot_rows = R0 + R1;
        std::vector<int64_t> dec_ids(size_t(kDecM) * H);
        for (size_t i = 0; i < dec_ids.size(); ++i) {
            // Mix shard 0 and shard 1 rows, leaving upper part for mixed miss test.
            dec_ids[i] = int64_t((i % 2u == 0u) ? (rng.next() % (R0 / 2u))
                                                : (R0 + rng.next() % (R1 / 2u)));
        }
        // Duplicate token 0 into token 3.
        for (uint32_t h = 0; h < H; ++h) {
            dec_ids[size_t(3u) * H + h] = dec_ids[h];
        }

        const size_t dec_bytes = size_t(kDecM) * H * D * sizeof(float);
        gm->gather(dec_ids.data(), kDecM);
        gd->gather(dec_ids.data(), kDecM);
        ember_test::expect_true(std::memcmp(gm->staging(), gd->staging(), dec_bytes) == 0,
                                std::string(label) + ": cold M=4 matches mmap bit-exact");
        if (direct_active) {
            ember_test::expect_true(gd->io_backend() == 1,
                                    std::string(label) + ": cold M=4 uses io_uring");
            ember_test::expect_true(gd->io_pages_fetched() > 0u,
                                    std::string(label) + ": cold M=4 fetches O_DIRECT pages");
        }

        // Warm hit
        gd->gather(dec_ids.data(), kDecM);
        ember_test::expect_true(std::memcmp(gm->staging(), gd->staging(), dec_bytes) == 0,
                                std::string(label) + ": warm M=4 cache hit matches mmap bit-exact");
        if (direct_active) {
            ember_test::expect_eq(gd->io_pages_fetched(), uint64_t(0),
                                  (std::string(label) + ": warm M=4 fetches 0 pages").c_str());
        }

        // Mixed hit + miss across both shards
        std::vector<int64_t> mix_ids = dec_ids;
        for (size_t i = size_t(2u) * H; i < mix_ids.size(); ++i) {
            mix_ids[i] = int64_t((i % 2u == 0u) ? (R0 / 2u + rng.next() % (R0 / 2u))
                                                : (R0 + R1 / 2u + rng.next() % (R1 / 2u)));
        }
        gm->gather(mix_ids.data(), kDecM);
        gd->gather(mix_ids.data(), kDecM);
        ember_test::expect_true(std::memcmp(gm->staging(), gd->staging(), dec_bytes) == 0,
                                std::string(label) + ": mixed M=4 matches mmap bit-exact");
        if (direct_active) {
            ember_test::expect_true(gd->io_pages_fetched() > 0u,
                                    std::string(label) + ": mixed M=4 fetches missed pages");
        }

        // M = 4 vs M = 16 prefill
        std::vector<int64_t> pf_ids(size_t(16u) * H);
        std::memcpy(pf_ids.data(), mix_ids.data(), mix_ids.size() * sizeof(int64_t));
        for (size_t i = mix_ids.size(); i < pf_ids.size(); ++i) {
            pf_ids[i] = int64_t(rng.next() % tot_rows);
        }
        gp->gather(pf_ids.data(), 16u);
        ember_test::expect_true(std::memcmp(gd->staging(), gp->staging(), dec_bytes) == 0,
                                std::string(label) + ": M=4 decode cache matches M=16 prefill");
    };

    ember::WeightView s0{}, s1{};
    s0.codec = ember::WeightCodec::FitqInt8Row;
    s0.ne[0] = D; s0.ne[1] = R0;
    s0.data = u8_0.data(); s0.nbytes = u8_0.size();
    s0.s_row = sc_0.data();
    s0.file_offset = u8_off0; s0.file_path = fitq_path_str.c_str();
    s1.codec = ember::WeightCodec::FitqInt8Row;
    s1.ne[0] = D; s1.ne[1] = R1;
    s1.data = u8_1.data(); s1.nbytes = u8_1.size();
    s1.s_row = sc_1.data();
    s1.file_offset = u8_off1; s1.file_path = fitq_path_str.c_str();
    run_fitq_case("FITQ int8row", {s0, s1});

    ember::WeightView p0{}, p1{};
    p0.codec = ember::WeightCodec::FitqPackedRow;
    p0.row_code = ember::WeightCodec::FitqT3;
    p0.row_stride_words = sw;
    p0.unit = 0.05f;
    p0.ne[0] = D; p0.ne[1] = R0;
    p0.data = pr0_bytes; p0.nbytes = pr_0.size() * 4u;
    p0.s_row = sc_0.data();
    p0.file_offset = pr_off0; p0.file_path = fitq_path_str.c_str();
    p1 = p0;
    p1.ne[1] = R1;
    p1.data = pr1_bytes; p1.nbytes = pr_1.size() * 4u;
    p1.s_row = sc_1.data();
    p1.file_offset = pr_off1;
    run_fitq_case("FITQ packedrow", {p0, p1});

    std::error_code ec;
    fs::remove(fitq_path, ec);
}

EMBER_TEST(raw_sharded_bf16_and_fp8) {
    namespace fs = std::filesystem;
    const uint32_t D = 128, H = 16, R0 = 64, R1 = 48;
    const uint32_t tot_rows = R0 + R1;
    Rng rng(0xBF16F8);

    auto run_case = [&](const char* label, GgmlType ty, const char* dtype_str, float f8_scale) {
        const fs::path dir = fs::path(ngram_io_dir()) / (std::string("raw_shards_") + label);
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::create_directories(dir, ec);

        const auto& ti = ember::ggml_type_info(ty);
        const uint64_t rb = uint64_t(D) / ti.block_size * ti.type_size;
        const auto s0 = random_table(rng, ty, D, R0, rb);
        const auto s1 = random_table(rng, ty, D, R1, rb);
        {
            std::ofstream f0(dir / "ple_ngram_shard_00.bin", std::ios::binary);
            f0.write(reinterpret_cast<const char*>(s0.data()), std::streamsize(s0.size()));
            std::ofstream f1(dir / "ple_ngram_shard_01.bin", std::ios::binary);
            f1.write(reinterpret_cast<const char*>(s1.data()), std::streamsize(s1.size()));
            std::ofstream mf(dir / "ple_ngram_meta.json");
            mf << "{\n"
               << "  \"format\": \"sharded\",\n"
               << "  \"num_rows\": " << tot_rows << ",\n"
               << "  \"dim\": " << D << ",\n"
               << "  \"dtype\": \"" << dtype_str << "\",\n"
               << "  \"f8_scale\": " << f8_scale << ",\n"
               << "  \"shards\": [\"ple_ngram_shard_00.bin\", \"ple_ngram_shard_01.bin\"],\n"
               << "  \"shard_rows\": [" << R0 << ", " << R1 << "]\n"
               << "}\n";
        }

        ember::NgramGatherConfig cfg;
        cfg.row_values = D;
        cfg.heads = H;
        cfg.max_M = 8;
        cfg.io = ember::NgramIo::Auto;
        auto g = ember::NgramRowGather::open_raw_shards(dir.string(), cfg, nullptr);
        ember_test::expect_true(g->type() == ty, std::string(label) + ": dtype matches");
        ember_test::expect_true(g->n_rows() == tot_rows, std::string(label) + ": total rows match");
        ember_test::expect_true(g->row_bytes() == rb, std::string(label) + ": row_bytes match");

        std::vector<int64_t> ids(size_t(4) * H);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = int64_t(rng.next() % tot_rows);
        ids[0] = 0;
        ids[1] = int64_t(R0 - 1);
        ids[2] = int64_t(R0);
        ids[3] = int64_t(tot_rows - 1);
        g->gather(ids.data(), 4);

        std::vector<float> ref(D);
        double max_diff = 0.0;
        for (size_t i = 0; i < ids.size(); ++i) {
            const uint64_t r = uint64_t(ids[i]);
            const uint8_t* src = (r < R0) ? (s0.data() + r * rb) : (s1.data() + (r - R0) * rb);
            ember::dequantize_row(ty, src, ref.data(), D);
            if (ty == GgmlType::F8_E4M3 && f8_scale != 1.0f) {
                for (float& v : ref) v *= f8_scale;
            }
            const float* got = g->staging() + i * D;
            max_diff = std::max(max_diff, max_abs_diff(got, ref.data(), D));
        }
        ember_test::expect_true(max_diff == 0.0,
                                std::string(label) + ": raw sharded gather bit-exact (max_abs=" +
                                    std::to_string(max_diff) + ")");
        fs::remove_all(dir, ec);
    };

    run_case("bf16", GgmlType::BF16, "bfloat16", 1.0f);
    run_case("fp8", GgmlType::F8_E4M3, "fp8_e4m3", 0.25f);
}

EMBER_TEST(raw_sharded_io_uring_parity) {
    namespace fs = std::filesystem;
    // D = 160 -> rb = 320 B (BF16) or 160 B (FP8), neither divides 4096,
    // guaranteeing 4 KiB page-straddling rows and partial trailing pages in every shard.
    const uint32_t D = 160, H = 16;
    const uint32_t shard_rows[3] = {513, 407, 611};
    const uint32_t tot_rows = shard_rows[0] + shard_rows[1] + shard_rows[2];
    const uint32_t kMaxM = 256;
    const uint32_t Ms[] = {1, 16, 256};
    Rng rng(0x5A1D3F);
    int direct_types = 0;

    auto run_case = [&](const char* label, GgmlType ty, const char* dtype_str, float f8_scale) {
        const fs::path dir = fs::path(ngram_io_dir()) / (std::string("raw_uring_") + label);
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::create_directories(dir, ec);

        const auto& ti = ember::ggml_type_info(ty);
        const uint64_t rb = uint64_t(D) / ti.block_size * ti.type_size;
        std::vector<std::vector<uint8_t>> shard_data(3);
        for (int s = 0; s < 3; ++s) {
            shard_data[s] = random_table(rng, ty, D, shard_rows[s], rb);
            std::ofstream f(dir / ("ple_ngram_shard_0" + std::to_string(s) + ".bin"),
                            std::ios::binary);
            f.write(reinterpret_cast<const char*>(shard_data[s].data()),
                    std::streamsize(shard_data[s].size()));
        }
        {
            std::ofstream mf(dir / "ple_ngram_meta.json");
            mf << "{\n"
               << "  \"format\": \"sharded\",\n"
               << "  \"num_rows\": " << tot_rows << ",\n"
               << "  \"dim\": " << D << ",\n"
               << "  \"dtype\": \"" << dtype_str << "\",\n"
               << "  \"f8_scale\": " << f8_scale << ",\n"
               << "  \"shards\": [\"ple_ngram_shard_00.bin\", \"ple_ngram_shard_01.bin\", "
                  "\"ple_ngram_shard_02.bin\"],\n"
               << "  \"shard_rows\": [" << shard_rows[0] << ", " << shard_rows[1] << ", "
               << shard_rows[2] << "]\n"
               << "}\n";
        }

        ember::NgramGatherConfig base;
        base.row_values = D;
        base.heads = H;
        base.max_M = kMaxM;
        ember::NgramGatherConfig cm = base;
        cm.io = ember::NgramIo::Mmap;
        ember::NgramGatherConfig cu = base;
        cu.io = ember::NgramIo::Uring;

        auto gm = ember::NgramRowGather::open_raw_shards(dir.string(), cm, nullptr);
        auto gu = ember::NgramRowGather::open_raw_shards(dir.string(), cu, nullptr);
        ember_test::expect_true(gm->io_backend() == 0,
                                std::string(label) + ": mmap config selects mmap backend");
        if (gu->io_backend() != 1) {
            std::printf("SKIP raw_sharded_io_uring_parity (%s): %s\n", label,
                        gu->io_backend_note());
            fs::remove_all(dir, ec);
            return;
        }
        ++direct_types;

        // Collect boundary, straddling, and trailing partial-page row ids across all 3 shards.
        std::vector<int64_t> special;
        uint64_t row_base = 0;
        for (int s = 0; s < 3; ++s) {
            special.push_back(int64_t(row_base));
            special.push_back(int64_t(row_base + shard_rows[s] - 1));
            for (uint32_t lr = 0; lr < shard_rows[s]; ++lr) {
                const uint64_t off = uint64_t(lr) * rb;
                if ((off & 4095u) + rb > 4096u) {
                    special.push_back(int64_t(row_base + lr));
                    break;
                }
            }
            row_base += shard_rows[s];
        }

        for (uint32_t M : Ms) {
            std::vector<int64_t> ids(size_t(M) * H);
            for (size_t i = 0; i < ids.size(); ++i) ids[i] = int64_t(rng.next() % tot_rows);
            for (size_t i = 0; i < special.size() && i < ids.size(); ++i) ids[i] = special[i];

            gm->gather(ids.data(), M);
            gu->gather(ids.data(), M);
            const size_t nfloats = size_t(M) * H * D;
            const bool exact = (std::memcmp(gm->staging(), gu->staging(), nfloats * 4u) == 0);
            const double d = max_abs_diff(gm->staging(), gu->staging(), nfloats);
            ember_test::expect_true(exact && d == 0.0,
                                    std::string(label) + " M=" + std::to_string(M) +
                                        ": multi-fd uring matches mmap bit-exact (max_abs=" +
                                        std::to_string(d) + ")");
            ember_test::expect_true(gu->io_backend() == 1,
                                    std::string(label) + " M=" + std::to_string(M) +
                                        ": multi-fd uring backend active");
            if (M >= 16) {
                ember_test::expect_true(gu->io_pages_fetched() > 0,
                                        std::string(label) + " M=" + std::to_string(M) +
                                            ": multi-fd uring fetched O_DIRECT pages");
            }
            // Exercise decode-cache warm hit on M == 1
            if (M == 1) {
                gu->gather(ids.data(), M);
                ember_test::expect_true(
                    std::memcmp(gm->staging(), gu->staging(), nfloats * 4u) == 0,
                    std::string(label) + " M=1 warm cache: bit-exact");
                ember_test::expect_eq(gu->io_pages_fetched(), uint64_t(0),
                                      (std::string(label) + " M=1 warm cache: 0 pages").c_str());
            }
        }

        // Verify graceful fallback to mmap when one shard fails O_DIRECT probe (< 4 KiB).
        {
            const fs::path fb_dir =
                fs::path(ngram_io_dir()) / (std::string("raw_uring_fb_") + label);
            fs::remove_all(fb_dir, ec);
            fs::create_directories(fb_dir, ec);
            const uint32_t fb_r0 = 64, fb_r1 = 4; // shard 1 is < 4096 B
            const auto fb0 = random_table(rng, ty, D, fb_r0, rb);
            const auto fb1 = random_table(rng, ty, D, fb_r1, rb);
            {
                std::ofstream f0(fb_dir / "ple_ngram_shard_00.bin", std::ios::binary);
                f0.write(reinterpret_cast<const char*>(fb0.data()), std::streamsize(fb0.size()));
                std::ofstream f1(fb_dir / "ple_ngram_shard_01.bin", std::ios::binary);
                f1.write(reinterpret_cast<const char*>(fb1.data()), std::streamsize(fb1.size()));
                std::ofstream mf(fb_dir / "ple_ngram_meta.json");
                mf << "{\n"
                   << "  \"format\": \"sharded\",\n"
                   << "  \"num_rows\": " << (fb_r0 + fb_r1) << ",\n"
                   << "  \"dim\": " << D << ",\n"
                   << "  \"dtype\": \"" << dtype_str << "\",\n"
                   << "  \"f8_scale\": " << f8_scale << ",\n"
                   << "  \"shards\": [\"ple_ngram_shard_00.bin\", \"ple_ngram_shard_01.bin\"],\n"
                   << "  \"shard_rows\": [" << fb_r0 << ", " << fb_r1 << "]\n"
                   << "}\n";
            }
            auto gfb_m = ember::NgramRowGather::open_raw_shards(fb_dir.string(), cm, nullptr);
            auto gfb_u = ember::NgramRowGather::open_raw_shards(fb_dir.string(), cu, nullptr);
            ember_test::expect_true(gfb_u->io_backend() == 0,
                                    std::string(label) + ": tiny shard falls back cleanly to mmap");
            std::vector<int64_t> fb_ids(size_t(16) * H);
            for (size_t i = 0; i < fb_ids.size(); ++i) fb_ids[i] = int64_t(i % (fb_r0 + fb_r1));
            gfb_m->gather(fb_ids.data(), 16);
            gfb_u->gather(fb_ids.data(), 16);
            ember_test::expect_true(
                std::memcmp(gfb_m->staging(), gfb_u->staging(), fb_ids.size() * D * 4u) == 0,
                std::string(label) + ": fallback gather matches mmap bit-exact");
            fs::remove_all(fb_dir, ec);
        }

        fs::remove_all(dir, ec);
    };

    run_case("bf16", GgmlType::BF16, "bfloat16", 1.0f);
    run_case("fp8", GgmlType::F8_E4M3, "fp8_e4m3", 0.375f);
    if (direct_types == 0) {
        std::printf("SKIP raw_sharded_io_uring_parity: no filesystem here supports O_DIRECT\n");
    }
}

} // namespace

int main(int argc, char** argv) {
    g_argc = argc;
    g_argv = argv;
    return ember_test::run_all();
}
