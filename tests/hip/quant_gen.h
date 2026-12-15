// ember — tests/hip helpers for P1b-B: random VALID ggml blocks for every
// Phase-1 gemv type, packed-bytes bookkeeping, and the CPU oracle
// (ember::dequantize_row, the P0.2 bit-exact reference, + fp64 matmul).
//
// The blocks are random BYTES with constrained scale fields (finite, small
// fp16 / UE4M3 / fp32 scales): dequantization is total over all bit
// patterns, so any valid-looking bytes are a legal test matrix, and the
// oracle reads the same bytes the GPU does.
#pragma once

#include "ember/quant.h"

#include "../cpu/harness.h"
#include "hip_test.h"

#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace qgen {

using GgmlType = ember::GgmlType;
using hip_test::Rng;

inline const std::vector<std::pair<GgmlType, const char*>>& gemv_types() {
    static const std::vector<std::pair<GgmlType, const char*>> t = {
        {GgmlType::F32, "F32"},     {GgmlType::F16, "F16"},
        {GgmlType::BF16, "BF16"},   {GgmlType::Q8_0, "Q8_0"},
        {GgmlType::Q4_K, "Q4_K"},    {GgmlType::Q5_K, "Q5_K"},
        {GgmlType::Q6_K, "Q6_K"},    {GgmlType::IQ4_NL, "IQ4_NL"},
        {GgmlType::IQ4_XS, "IQ4_XS"}, {GgmlType::NVFP4, "NVFP4"},
        {GgmlType::F8_E4M3, "F8_E4M3"}, {GgmlType::Q2_0, "Q2_0"},
        {GgmlType::IQ2_S, "IQ2_S"}, {GgmlType::IQ3_XXS, "IQ3_XXS"},
        {GgmlType::IQ3_S, "IQ3_S"},   {GgmlType::IQ2_XXS, "IQ2_XXS"},
        {GgmlType::IQ2_XS, "IQ2_XS"}, {GgmlType::IQ1_S, "IQ1_S"},
        {GgmlType::IQ1_M, "IQ1_M"},
    };
    return t;
}

inline const char* name(GgmlType t) {
    for (const auto& p : gemv_types()) {
        if (p.first == t) return p.second;
    }
    return "?";
}

// A random FINITE normal fp16 bit pattern (exp bits in [1, 30]): dequant is
// total over bit patterns, so scale fields only need to be finite — no
// f32->f16 rounding is required anywhere in the tests.
inline uint16_t rand_f16_bits(Rng& r, uint32_t exp_lo = 1, uint32_t exp_hi = 20) {
    const uint32_t e = exp_lo + uint32_t(r.next() % (exp_hi - exp_lo + 1));
    return uint16_t((e << 10) | (r.next() & 0x3FF));
}

// IQ1_M has no leading d: the fp16 super-scale is spread over the top nibble of the
// four little-endian uint16 words at byte 48 (iq1m_scale_t). Overwrites only those nibbles.
inline void set_iq1m_d(uint8_t* blk, uint16_t d) {
    for (int w = 0; w < 4; ++w) {
        uint16_t sc;
        std::memcpy(&sc, blk + 48 + 2 * w, 2);
        sc = uint16_t((sc & 0x0FFFu) | (((d >> (4 * w)) & 0xFu) << 12));
        std::memcpy(blk + 48 + 2 * w, &sc, 2);
    }
}

// Random packed blocks.
inline void fill_blocks(Rng& r, GgmlType t, uint8_t* out, uint64_t n_blocks) {
    const auto& ti = ember::ggml_type_info(t);
    for (uint64_t i = 0; i < n_blocks; ++i) {
        uint8_t* b = out + i * ti.type_size;
        switch (t) {
        case GgmlType::F32: {
            const float v = r.uniform(-1.5f, 1.5f);
            std::memcpy(b, &v, 4);
            break;
        }
        case GgmlType::F16: {
            const uint16_t h = rand_f16_bits(r, 1, 17);
            std::memcpy(b, &h, 2);
            break;
        }
        case GgmlType::BF16: {
            const uint16_t h = hip_test::f32_to_bf16(r.uniform(-1.5f, 1.5f));
            std::memcpy(b, &h, 2);
            break;
        }
        case GgmlType::F8_E4M3: {
            uint8_t v = uint8_t(r.next() & 0xFF);
            if ((v & 0x7F) == 0x7F) v &= 0x7E; // keep the oracle NaN-free
            b[0] = v;
            break;
        }
        case GgmlType::Q8_0:
        case GgmlType::IQ4_NL: {
            const uint16_t d = rand_f16_bits(r, 1, 20);
            std::memcpy(b, &d, 2);
            for (uint32_t j = 0; j < ti.type_size - 2; ++j) b[2 + j] = uint8_t(r.next() & 0xFF);
            break;
        }
        case GgmlType::NVFP4: {
            for (int j = 0; j < 4; ++j) b[j] = uint8_t(r.next() & 0x7F); // incl. 0x7F -> 0 rule
            for (int j = 0; j < 32; ++j) b[4 + j] = uint8_t(r.next() & 0xFF);
            break;
        }
        case GgmlType::Q4_K:
        case GgmlType::Q5_K: {
            const uint16_t d = rand_f16_bits(r, 1, 20);
            const uint16_t dmin = rand_f16_bits(r, 1, 16);
            std::memcpy(b, &d, 2);
            std::memcpy(b + 2, &dmin, 2);
            for (uint32_t j = 0; j < ti.type_size - 4; ++j) b[4 + j] = uint8_t(r.next() & 0xFF);
            break;
        }
        case GgmlType::Q6_K: {
            for (uint32_t j = 0; j < ti.type_size - 2; ++j) b[j] = uint8_t(r.next() & 0xFF);
            const uint16_t d = rand_f16_bits(r, 1, 14);
            std::memcpy(b + ti.type_size - 2, &d, 2);
            break;
        }
        case GgmlType::IQ4_XS:
        case GgmlType::Q2_0:
        case GgmlType::IQ2_S:
        case GgmlType::IQ3_XXS:
        case GgmlType::IQ3_S:
        case GgmlType::IQ2_XXS:
        case GgmlType::IQ2_XS:
        case GgmlType::IQ1_S: {
            const uint16_t d = rand_f16_bits(r, 1, 14);
            std::memcpy(b, &d, 2);
            for (uint32_t j = 0; j < ti.type_size - 2; ++j) b[2 + j] = uint8_t(r.next() & 0xFF);
            break;
        }
        case GgmlType::IQ1_M: {
            for (uint32_t j = 0; j < ti.type_size; ++j) b[j] = uint8_t(r.next() & 0xFF);
            set_iq1m_d(b, rand_f16_bits(r, 1, 14));
            break;
        }
        default:
            throw std::runtime_error("qgen: unsupported type");
        }
    }
}

inline std::vector<uint8_t> rand_matrix(Rng& r, GgmlType t, uint64_t rows, uint64_t K) {
    const auto& ti = ember::ggml_type_info(t);
    const uint64_t nb = K / ti.block_size;
    std::vector<uint8_t> v(size_t(rows) * size_t(nb) * ti.type_size);
    fill_blocks(r, t, v.data(), rows * nb);
    return v;
}

inline uint64_t packed_bytes(GgmlType t, uint64_t rows, uint64_t K) {
    const auto& ti = ember::ggml_type_info(t);
    return rows * (K / ti.block_size) * ti.type_size;
}

// ---------------------------------------------------------------------------
// CPU oracle: dequantize_row (bit-exact reference) + fp64 matmul.
// side semantics mirror ember::kern::SideScale: data == nullptr -> 1.0;
// block_k == 0 -> per-row-block scalar (index n / block_n); block_k > 0 ->
// 2-D blocks (index (n / block_n) * (K / block_k) + k / block_k).
// Rows are split over <= 8 threads.
// ---------------------------------------------------------------------------

inline void ref_gemv(GgmlType t, const uint8_t* packed, const float* x, uint32_t M, uint32_t N,
                    uint32_t K, const float* side, uint32_t side_bn, uint32_t side_bk,
                    std::vector<double>& yout /* [M][N] */) {
    const auto& ti = ember::ggml_type_info(t);
    const uint64_t row_bytes = (K / ti.block_size) * ti.type_size;
    yout.assign(size_t(M) * N, 0.0);

    auto rows_range = [&](uint64_t n0, uint64_t n1) {
        std::vector<float> local(static_cast<size_t>(K));
        for (uint64_t n = n0; n < n1; ++n) {
            ember::dequantize_row(t, packed + n * row_bytes, local.data(), K);
            for (uint32_t m = 0; m < M; ++m) {
                double acc = 0.0;
                const float* xm = x + size_t(m) * K;
                for (uint32_t k = 0; k < K; ++k) {
                    double wk = double(local[k]);
                    if (side != nullptr && side_bk > 0) {
                        wk *= double(side[(n / side_bn) * (K / side_bk) + k / side_bk]);
                    }
                    acc += wk * double(xm[k]);
                }
                if (side != nullptr && side_bk == 0) acc *= double(side[n / side_bn]);
                yout[size_t(m) * N + n] = acc;
            }
        }
    };

    const unsigned hw = std::min(8u, std::max(1u, std::thread::hardware_concurrency()));
    const uint64_t chunk = (N + hw - 1) / hw;
    if (hw == 1 || N < 512) {
        rows_range(0, N);
        return;
    }
    std::vector<std::thread> ts;
    for (unsigned i = 0; i < hw; ++i) {
        const uint64_t n0 = uint64_t(i) * chunk;
        const uint64_t n1 = n0 + chunk < N ? n0 + chunk : N;
        if (n0 >= n1) break;
        ts.emplace_back(rows_range, n0, n1);
    }
    for (auto& th : ts) th.join();
}

// per-element dot error check: |got - ref| <= rel * max|ref| + abs_floor
inline bool dots_close(const float* got, const std::vector<double>& ref, size_t n, double rel,
                       double abs_floor, double* max_err_out = nullptr, double* max_ref_out = nullptr) {
    double max_err = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double e = std::fabs(double(got[i]) - ref[i]);
        if (e > max_err) max_err = e;
        const double a = std::fabs(ref[i]);
        if (a > max_ref) max_ref = a;
    }
    if (max_err_out) *max_err_out = max_err;
    if (max_ref_out) *max_ref_out = max_ref;
    return max_err <= rel * max_ref + abs_floor;
}

// ULP distance of two finite fp32 (0 when bit-identical).
inline int ulp_diff(float a, float b) {
    uint32_t ba, bb;
    std::memcpy(&ba, &a, 4);
    std::memcpy(&bb, &b, 4);
    if (ba == bb) return 0;
    const bool nana = std::isnan(a), nanb = std::isnan(b);
    if (nana || nanb) return (nana && nanb) ? 0 : 64;
    // map to monotone integers
    const int32_t ia = (ba & 0x80000000u) ? int32_t(~ba) : int32_t(ba | 0x80000000u);
    const int32_t ib = (bb & 0x80000000u) ? int32_t(~bb) : int32_t(bb | 0x80000000u);
    return ia > ib ? int(ia - ib) : int(ib - ia);
}

} // namespace qgen
