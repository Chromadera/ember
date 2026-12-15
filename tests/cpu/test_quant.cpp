// Bit-exact dequantisation test: C++ reference vs gguf-py vectors.
// Vectors are generated into EMBER_TEST_VECTOR_DIR by
// tests/vectors/gen_dequant_vectors.py (a ctest fixture).
#include "ember/quant.h"

#include "harness.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <vector>

namespace {

std::vector<uint8_t> slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + p);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                 std::istreambuf_iterator<char>());
}

struct TypeCase {
    const char* name;
    ember::GgmlType type;
    uint32_t block_size;
    uint32_t type_size;
    uint64_t n_blocks;
};

const std::vector<TypeCase>& type_cases() {
    static const std::vector<TypeCase> v = {
        {"f32", ember::GgmlType::F32, 1, 4, 10000},
        {"f16", ember::GgmlType::F16, 1, 2, 10000},
        {"bf16", ember::GgmlType::BF16, 1, 2, 10000},
        {"q4_0", ember::GgmlType::Q4_0, 32, 18, 10000},
        {"q4_1", ember::GgmlType::Q4_1, 32, 20, 10000},
        {"q5_0", ember::GgmlType::Q5_0, 32, 22, 10000},
        {"q5_1", ember::GgmlType::Q5_1, 32, 24, 10000},
        {"q8_0", ember::GgmlType::Q8_0, 32, 34, 10000},
        {"iq4_nl", ember::GgmlType::IQ4_NL, 32, 18, 10000},
        {"q4_k", ember::GgmlType::Q4_K, 256, 144, 10000},
        {"q5_k", ember::GgmlType::Q5_K, 256, 176, 10000},
        {"q6_k", ember::GgmlType::Q6_K, 256, 210, 10000},
        {"iq4_xs", ember::GgmlType::IQ4_XS, 256, 136, 10000},
        {"mxfp4", ember::GgmlType::MXFP4, 32, 17, 10000},
        {"nvfp4", ember::GgmlType::NVFP4, 64, 36, 10000},
        {"iq2_xxs", ember::GgmlType::IQ2_XXS, 256, 66, 10000},
        {"iq2_xs", ember::GgmlType::IQ2_XS, 256, 74, 10000},
        {"iq2_s", ember::GgmlType::IQ2_S, 256, 82, 10000},
        {"iq3_xxs", ember::GgmlType::IQ3_XXS, 256, 98, 10000},
        {"iq3_s", ember::GgmlType::IQ3_S, 256, 110, 10000},
        {"iq1_s", ember::GgmlType::IQ1_S, 256, 50, 10000},
        {"iq1_m", ember::GgmlType::IQ1_M, 256, 56, 10000},
        {"i8", ember::GgmlType::I8, 1, 1, 10000},
    };
    return v;
}

std::string vec_dir() {
    const char* d = std::getenv("EMBER_TEST_VECTOR_DIR");
#ifdef EMBER_TEST_VECTOR_DIR
    if (!d) d = EMBER_TEST_VECTOR_DIR;
#endif
    return d ? d : "vectors";
}

void check_type(const TypeCase& tc) {
    const std::string dir = vec_dir();
    const std::vector<uint8_t> blocks = slurp(dir + "/" + tc.name + ".blocks.bin");
    const std::vector<uint8_t> ref = slurp(dir + "/" + tc.name + ".f32.bin");

    if (blocks.size() != tc.n_blocks * tc.type_size) {
        std::fprintf(stderr, "FAIL [dequant.%s] block file has %zu bytes, expected %llu\n",
                     tc.name, blocks.size(), (unsigned long long)(tc.n_blocks * tc.type_size));
        ++ember_test::failures();
        return;
    }
    const uint64_t n_elem = tc.n_blocks * tc.block_size;
    if (ref.size() != n_elem * 4) {
        std::fprintf(stderr, "FAIL [dequant.%s] reference file has %zu bytes, expected %llu\n",
                     tc.name, ref.size(), (unsigned long long)(n_elem * 4));
        ++ember_test::failures();
        return;
    }

    std::vector<float> out(static_cast<size_t>(n_elem));
    ember::dequantize_row(tc.type, blocks.data(), out.data(), n_elem);

    // bit-for-bit: compare raw uint32 bits (a NaN payload mismatch would also fail)
    const uint32_t* got_bits = reinterpret_cast<const uint32_t*>(out.data());
    const uint32_t* ref_bits = reinterpret_cast<const uint32_t*>(ref.data());
    for (uint64_t i = 0; i < n_elem; ++i) {
        if (got_bits[i] != ref_bits[i]) {
            std::fprintf(stderr,
                         "FAIL [dequant.%s] element %llu (block %llu): bits got 0x%08x, ref 0x%08x "
                         "(%g vs %g)\n",
                         tc.name, (unsigned long long)i,
                         (unsigned long long)(i / tc.block_size), got_bits[i], ref_bits[i],
                         out[size_t(i)], *reinterpret_cast<const float*>(&ref_bits[i]));
            ++ember_test::failures();
            return;
        }
    }
    std::printf("ok   dequant.%s (%llu blocks, %llu elements, bit-exact vs gguf-py)\n",
                tc.name, (unsigned long long)tc.n_blocks, (unsigned long long)n_elem);
}

} // namespace

int main() {
    for (const auto& tc : type_cases()) check_type(tc);

    // ---- F8_E4M3: exhaustive over all 256 bytes vs an independent formula ---
    // The production decode (quant.h) uses bit shifts and integer multiplies;
    // this oracle rebuilds the same OCP E4M3 (bias 7, no inf, S.1111.111 =
    // NaN) with ldexp and a table-free multiply chain so the two share no
    // code path.
    {
        const char* ctx = "f8_e4m3.exhaustive";
        const int before = ember_test::failures();
        for (int b = 0; b < 256; ++b) {
            const uint8_t x = uint8_t(b);
            // oracle
            const float sign = (b & 0x80) ? -1.0f : 1.0f;
            const int mag = b & 0x7F;
            float want;
            if (mag == 0x7F) {
                want = std::numeric_limits<float>::quiet_NaN();
            } else {
                const int exp = (mag >> 3) & 0xF;
                const int man = mag & 0x7;
                float raw;
                if (exp == 0) {
                    raw = std::ldexp(float(man), -9);            // subnormal
                } else {
                    raw = std::ldexp(1.0f + float(man) * 0.125f, exp - 7); // normal
                }
                want = sign * raw;
            }
            const float got = ember::f8_e4m3_to_fp32(x);
            uint32_t gb = 0, wb = 0;
            std::memcpy(&gb, &got, 4);
            std::memcpy(&wb, &want, 4);
            if (gb != wb) {
                std::fprintf(stderr,
                             "FAIL [%s] byte 0x%02x: got 0x%08x (%g), want 0x%08x (%g)\n",
                             ctx, b, gb, got, wb, want);
                ++ember_test::failures();
                break;
            }
        }
        // spot values pinned by the OCP E4M3FN spec
        const float f448 = ember::f8_e4m3_to_fp32(0x7E);   // largest finite
        const float fmin = ember::f8_e4m3_to_fp32(0x01);    // smallest subnormal
        ember_test::expect_near(double(f448), 448.0, 0.0, "0x7E == 448");
        ember_test::expect_near(double(fmin), std::ldexp(1.0, -9), 0.0, "0x01 == 2^-9");
        ember_test::expect_near(double(ember::f8_e4m3_to_fp32(0x08)), std::ldexp(1.0, -6), 0.0,
                                "0x08 == min normal 2^-6");
        {
            uint32_t bits = 0;
            const float nan_pos = ember::f8_e4m3_to_fp32(0x7F);
            std::memcpy(&bits, &nan_pos, 4);
            ember_test::expect_true((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x7FFFFFu) != 0,
                                    "0x7F is NaN");
            const float nan_neg = ember::f8_e4m3_to_fp32(0xFF);
            std::memcpy(&bits, &nan_neg, 4);
            ember_test::expect_true((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x7FFFFFu) != 0,
                                    "0xFF is NaN");
        }
        if (ember_test::failures() == before) std::printf("ok   %s (256/256 bytes bit-exact)\n", ctx);
    }

    // ---- dequantize_row over an F8_E4M3 run ---------------------------------
    {
        const char* ctx = "f8_e4m3.dequant_row";
        const int before = ember_test::failures();
        uint8_t src[256];
        for (int i = 0; i < 256; ++i) src[i] = uint8_t(i);
        float out[256];
        ember::dequantize_row(ember::GgmlType::F8_E4M3, src, out, 256);
        for (int i = 0; i < 256; ++i) {
            const float want = ember::f8_e4m3_to_fp32(src[i]);
            const bool nan_pair = std::isnan(out[i]) && std::isnan(want);
            if (!nan_pair && out[i] != want) {
                std::fprintf(stderr, "FAIL [%s] byte %d: %g vs %g\n", ctx, i, out[i], want);
                ++ember_test::failures();
                break;
            }
        }
        if (ember_test::failures() == before) std::printf("ok   %s\n", ctx);
    }

    // ---- NVFP4 UE4M3 rule: byte 0x7F decodes as 0 --------------------------
    // ggml rule (ggml-impl.h ggml_ue4m3_to_fp32; ggml-cuda common.cuh does the
    // same "Convert NaN to 0.0f"): the block-scale byte 0x7F yields 0, NOT
    // NaN. Only 0x7F — 0x00 is a true zero.
    {
        const char* ctx = "nvfp4.ue4m3_nan_rule";
        const int before = ember_test::failures();
        float v;
        uint32_t bits = 0;
        v = ember::ue4m3_to_fp32_half(0x7F);
        std::memcpy(&bits, &v, 4);
        ember_test::expect_eq(bits, 0u, "0x7F -> 0.0f");
        v = ember::ue4m3_to_fp32_half(0x00);
        std::memcpy(&bits, &v, 4);
        ember_test::expect_eq(bits, 0u, "0x00 -> 0.0f");
        // 0x78 = exp 15, man 0 -> (1+0)*2^8 * 0.5 = 128: NOT the NaN byte
        ember_test::expect_near(double(ember::ue4m3_to_fp32_half(0x78)), 128.0, 0.0, "0x78 -> 128");
        // 0x08 = min normal exp 1 -> (1)*2^-6 * 0.5 = 2^-7
        ember_test::expect_near(double(ember::ue4m3_to_fp32_half(0x08)), std::ldexp(1.0, -7), 0.0,
                                 "0x08 -> 2^-7");
        // 0x01 = subnormal man 1 -> 2^-9 * 0.5 = 2^-10
        ember_test::expect_near(double(ember::ue4m3_to_fp32_half(0x01)), std::ldexp(1.0, -10), 0.0,
                                 "0x01 -> 2^-10");
        // end-to-end: an NVFP4 block whose sub-block 0 scale is 0x7F contributes
        // exact zeros regardless of its E2M1 nibbles; sub-block 1 (scale 0x78 =
        // 128.0) decodes normally, proving the rule is per-sub-block.
        {
            ember::block_nvfp4 blk = {};
            blk.d[0] = 0x7F; // NaN byte -> 0 (ggml rule)
            blk.d[1] = 0x78; // (1+0) * 2^8, halved -> 128.0
            for (int i = 0; i < 32; ++i) blk.qs[i] = uint8_t(0xFF ^ i);
            float out[64];
            ember::dequantize_row(ember::GgmlType::NVFP4, &blk, out, 64);
            // kvalues_fp4: {0,1,2,3,4,6,8,12,...,-12}. qs[8] = 0xF7: elem 16
            // takes the low nibble 0x7 -> kvalues[7] = 12 -> 12 * 128 = 1536.
            bool ok = true;
            for (int i = 0; i < 16; ++i) ok = ok && out[i] == 0.0f; // scale-0 sub-block
            ember_test::expect_true(ok, "0x7F sub-block decodes to all zeros");
            ember_test::expect_near(double(out[16]), 1536.0, 0.0, "elem16 = kvalues[7]*128");
            ember_test::expect_near(double(out[31]), double(-12.0f * 128.0f), 0.0,
                                    "elem31 = kvalues[0xF]*128");
        }
        if (ember_test::failures() == before) std::printf("ok   %s\n", ctx);
    }

    // ---- table/API sanity ------------------------------------------------------
    {
        const char* ctx = "table.sanity";
        const int before = ember_test::failures();
        ember_test::expect_eq(uint32_t(ember::GgmlType::NVFP4), 40u, "NVFP4 id");
        ember_test::expect_eq(uint32_t(ember::GgmlType::MXFP4), 39u, "MXFP4 id");
        ember_test::expect_eq(uint32_t(ember::GgmlType::IQ4_NL), 20u, "IQ4_NL id");
        ember_test::expect_eq(uint32_t(ember::GgmlType::IQ4_XS), 23u, "IQ4_XS id");
        ember_test::expect_eq(uint32_t(ember::GgmlType::BF16), 30u, "BF16 id");
        ember_test::expect_eq_str(ember::ggml_type_name(ember::GgmlType::Q6_K), "Q6_K", "type name");
        ember_test::expect_eq(ember::ggml_type_info(ember::GgmlType::Q4_K).type_size, 144u, "Q4_K tsz");
        ember_test::expect_eq(ember::ggml_type_info(ember::GgmlType::NVFP4).type_size, 36u, "NVFP4 tsz");
        ember_test::expect_eq(ember::ggml_type_info(ember::GgmlType::IQ4_XS).type_size, 136u, "IQ4_XS tsz");
        EXPECT_THROW_MSG([] { (void)ember::ggml_type_from_id(31); }, "removed", "hole id 31");
        // Q1_0 = 41 / Q2_0 = 42 are known ids (mainline table entries) but
        // carry no CPU reference dequant; id 44 is now the first out of range.
        ember_test::expect_eq_str(ember::ggml_type_name(ember::ggml_type_from_id(41)), "Q1_0", "Q1_0 known");
        ember_test::expect_eq_str(ember::ggml_type_name(ember::ggml_type_from_id(42)), "Q2_0", "Q2_0 known");
        ember_test::expect_eq(ember::ggml_type_info(ember::GgmlType::Q1_0).block_size, 128u, "Q1_0 blck");
        ember_test::expect_eq(ember::ggml_type_info(ember::GgmlType::Q2_0).type_size, 18u, "Q2_0 tsz");
        ember_test::expect_true(!ember::dequant_supported(ember::GgmlType::Q1_0), "Q1_0 unsupported");
        ember_test::expect_true(ember::dequant_supported(ember::GgmlType::Q2_0), "Q2_0 supported");
        ember_test::expect_true(ember::dequant_supported(ember::GgmlType::IQ2_S), "IQ2_S supported");
        ember_test::expect_true(ember::dequant_supported(ember::GgmlType::IQ3_XXS), "IQ3_XXS supported");
        ember_test::expect_true(ember::dequant_supported(ember::GgmlType::IQ3_S), "IQ3_S supported");
        ember_test::expect_true(ember::dequant_supported(ember::GgmlType::IQ2_XXS), "IQ2_XXS supported");
        ember_test::expect_true(ember::dequant_supported(ember::GgmlType::IQ2_XS), "IQ2_XS supported");
        ember_test::expect_true(ember::dequant_supported(ember::GgmlType::IQ1_S), "IQ1_S supported");
        ember_test::expect_true(ember::dequant_supported(ember::GgmlType::IQ1_M), "IQ1_M supported");
        ember_test::expect_eq(ember::ggml_type_info(ember::GgmlType::IQ2_XXS).type_size, 66u, "IQ2_XXS tsz");
        ember_test::expect_eq(ember::ggml_type_info(ember::GgmlType::IQ2_XS).type_size, 74u, "IQ2_XS tsz");
        ember_test::expect_eq(ember::ggml_type_info(ember::GgmlType::IQ1_S).type_size, 50u, "IQ1_S tsz");
        ember_test::expect_eq(ember::ggml_type_info(ember::GgmlType::IQ1_M).type_size, 56u, "IQ1_M tsz");
        ember_test::expect_eq(uint32_t(sizeof(ember::block_iq2_xxs)), 66u, "block_iq2_xxs");
        ember_test::expect_eq(uint32_t(sizeof(ember::block_iq2_xs)), 74u, "block_iq2_xs");
        ember_test::expect_eq(uint32_t(sizeof(ember::block_iq1_s)), 50u, "block_iq1_s");
        ember_test::expect_eq(uint32_t(sizeof(ember::block_iq1_m)), 56u, "block_iq1_m");
        // F8_E4M3 = 43 (mainline ggml; the pinned tree ends at Q2_0 = 42)
        ember_test::expect_eq(uint32_t(ember::GgmlType::F8_E4M3), 43u, "F8_E4M3 id");
        ember_test::expect_eq_str(ember::ggml_type_name(ember::GgmlType::F8_E4M3), "F8_E4M3", "F8_E4M3 name");
        ember_test::expect_eq(ember::ggml_type_info(ember::GgmlType::F8_E4M3).block_size, 1u, "F8_E4M3 blck");
        ember_test::expect_eq(ember::ggml_type_info(ember::GgmlType::F8_E4M3).type_size, 1u, "F8_E4M3 tsz");
        EXPECT_THROW_MSG([] { (void)ember::ggml_type_from_id(44); }, "out of range", "id 44");
        {
            uint64_t ne[4] = {160, 320001536, 1, 1};
            // [160, 320001536] IQ4_NL: 160/32 = 5 blocks/row x 320001536 rows x 18 B
            ember_test::expect_eq(ember::ggml_nbytes(ember::GgmlType::IQ4_NL, ne),
                                  (uint64_t(160) / 32) * 18 * 320001536,
                                  "per_layer_token_embd nbytes at IQ4_NL");
        }
        if (ember_test::failures() == before) std::printf("ok   %s\n", ctx);
    }

    // ---- partial rows / unsupported types rejected -------------------------------
    {
        const char* ctx = "api.bad_n";
        const int before = ember_test::failures();
        float out[64];
        uint8_t src[256];
        EXPECT_THROW_MSG([&] { ember::dequantize_row(ember::GgmlType::Q4_0, src, out, 33); },
                         "multiple of the block size", "n=33 for Q4_0");
        EXPECT_THROW_MSG([&] { ember::dequantize_row(ember::GgmlType::Q2_K, src, out, 64); },
                         "no CPU reference", "Q2_K unsupported in Phase 1");
        if (ember_test::failures() == before) std::printf("ok   %s\n", ctx);
    }

    std::printf("%s: dequant vectors, %d failure%s\n",
                ember_test::failures() == 0 ? "PASS" : "FAIL", ember_test::failures(), ember_test::failures() == 1 ? "" : "s");
    return ember_test::failures() == 0 ? 0 : 1;
}
