// Scalar CPU reference dequantisation — follows ggml/src/ggml-quants.c of the
// pinned llama.cpp tree (llama.cpp commit 3cf03257) element for element.
// Bit-exactness against gguf-py is enforced by tests/cpu/test_quant.cpp using
// vectors from tests/vectors/gen_dequant_vectors.py.
#include "ember/quant.h"
#include "ember/iq_tables.h"

#include <cmath>

namespace ember {
namespace {

const GgmlTypeInfo k_type_table[] = {
    /*  0 F32     */ {"F32",     1, 4},
    /*  1 F16     */ {"F16",     1, 2},
    /*  2 Q4_0    */ {"Q4_0",   32, 18},
    /*  3 Q4_1    */ {"Q4_1",   32, 20},
    /*  4 (hole)  */ {nullptr,   0, 0},
    /*  5 (hole)  */ {nullptr,   0, 0},
    /*  6 Q5_0    */ {"Q5_0",   32, 22},
    /*  7 Q5_1    */ {"Q5_1",   32, 24},
    /*  8 Q8_0    */ {"Q8_0",   32, 34},
    /*  9 Q8_1    */ {"Q8_1",   32, 36},
    /* 10 Q2_K    */ {"Q2_K",  256, 84},
    /* 11 Q3_K    */ {"Q3_K",  256, 110},
    /* 12 Q4_K    */ {"Q4_K",  256, 144},
    /* 13 Q5_K    */ {"Q5_K",  256, 176},
    /* 14 Q6_K    */ {"Q6_K",  256, 210},
    /* 15 Q8_K    */ {"Q8_K",  256, 292},
    /* 16 IQ2_XXS */ {"IQ2_XXS", 256, 66},
    /* 17 IQ2_XS  */ {"IQ2_XS", 256, 74},
    /* 18 IQ3_XXS */ {"IQ3_XXS", 256, 98},
    /* 19 IQ1_S   */ {"IQ1_S",  256, 50},
    /* 20 IQ4_NL  */ {"IQ4_NL", 32, 18},
    /* 21 IQ3_S   */ {"IQ3_S",  256, 110},
    /* 22 IQ2_S   */ {"IQ2_S",  256, 82},
    /* 23 IQ4_XS  */ {"IQ4_XS", 256, 136},
    /* 24 I8      */ {"I8",      1, 1},
    /* 25 I16     */ {"I16",     1, 2},
    /* 26 I32     */ {"I32",     1, 4},
    /* 27 I64     */ {"I64",     1, 8},
    /* 28 F64     */ {"F64",     1, 8},
    /* 29 IQ1_M   */ {"IQ1_M",  256, 56},
    /* 30 BF16    */ {"BF16",    1, 2},
    /* 31 (hole)  */ {nullptr,   0, 0},
    /* 32 (hole)  */ {nullptr,   0, 0},
    /* 33 (hole)  */ {nullptr,   0, 0},
    /* 34 TQ1_0   */ {"TQ1_0",  256, 54},
    /* 35 TQ2_0   */ {"TQ2_0",  256, 66},
    /* 36 (hole)  */ {nullptr,   0, 0},
    /* 37 (hole)  */ {nullptr,   0, 0},
    /* 38 (hole)  */ {nullptr,   0, 0},
    /* 39 MXFP4   */ {"MXFP4",  32, 17},
    /* 40 NVFP4   */ {"NVFP4",  64, 36},
    /* 41 Q1_0    */ {"Q1_0",  128, 18},
    /* 42 Q2_0    */ {"Q2_0",   64, 18},
    /* 43 F8_E4M3 */ {"F8_E4M3",  1, 1}, // mainline ggml (P0.5a); not in the pinned tree
};
static_assert(sizeof(k_type_table) / sizeof(k_type_table[0]) == size_t(GgmlType::COUNT), "type table size");

// kvalues_iq4nl (ggml-common.h, "TODO: fix name to kvalues_iq4_nl")
constexpr int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};
// e2m1 values doubled, shared by MXFP4 and NVFP4 (kvalues_fp4 == kvalues_mxfp4)
constexpr int8_t kvalues_fp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};

// get_scale_min_k4 (ggml-quants.c)
inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63; *m = q[j + 4] & 63;
    } else {
        *d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
        *m = (q[j+4] >>  4) | ((q[j-0] >> 6) << 4);
    }
}

void throw_bad(const char* fn, GgmlType t, const char* why) {
    throw std::runtime_error(std::string(fn) + ": " + why + " for type " +
                             ggml_type_name(t));
}

} // namespace

const GgmlTypeInfo& ggml_type_info(GgmlType t) {
    const auto idx = static_cast<uint32_t>(t);
    if (idx >= uint32_t(GgmlType::COUNT)) {
        throw std::runtime_error("ggml type id " + std::to_string(idx) +
                                 " is out of range (Ember's type enum has 44 entries, 0..43)");
    }
    if (k_type_table[idx].name == nullptr) {
        throw std::runtime_error("ggml type id " + std::to_string(idx) +
                                 " is removed/unknown in the pinned ggml enum (holes: 4,5,31-33,36-38)");
    }
    return k_type_table[idx];
}

GgmlType ggml_type_from_id(uint32_t id) {
    // ggml_type_info throws a clear error for out-of-range and removed ids
    (void)ggml_type_info(static_cast<GgmlType>(id));
    return static_cast<GgmlType>(id);
}

uint64_t ggml_nbytes(GgmlType t, const uint64_t ne[GGML_MAX_DIMS]) {
    const auto& ti = ggml_type_info(t);
    uint64_t n_elem = 1;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (ne[i] == 0) throw std::runtime_error("ggml_nbytes: zero dimension");
        // overflow-checked product
        if (n_elem > UINT64_MAX / ne[i]) throw std::runtime_error("ggml_nbytes: element count overflow");
        n_elem *= ne[i];
    }
    const uint64_t nbytes = n_elem / ti.block_size * ti.type_size;
    if (n_elem % ti.block_size != 0) {
        throw std::runtime_error(std::string("tensor element count ") + std::to_string(n_elem) +
                                 " is not a multiple of block size " + std::to_string(ti.block_size) +
                                 " for type " + ti.name);
    }
    return nbytes;
}

bool dequant_supported(GgmlType t) {
    switch (t) {
    case GgmlType::F32:
    case GgmlType::F16:
    case GgmlType::BF16:
    case GgmlType::Q4_0:
    case GgmlType::Q4_1:
    case GgmlType::Q5_0:
    case GgmlType::Q5_1:
    case GgmlType::Q8_0:
    case GgmlType::Q4_K:
    case GgmlType::Q5_K:
    case GgmlType::Q6_K:
    case GgmlType::IQ4_NL:
    case GgmlType::IQ4_XS:
    case GgmlType::IQ2_S:
    case GgmlType::IQ3_XXS:
    case GgmlType::IQ3_S:
    case GgmlType::IQ2_XXS:
    case GgmlType::IQ2_XS:
    case GgmlType::IQ1_S:
    case GgmlType::IQ1_M:
    case GgmlType::Q2_0:
    case GgmlType::NVFP4:
    case GgmlType::MXFP4:
    case GgmlType::F8_E4M3:
    case GgmlType::I8:
        return true;
    default:
        return false;
    }
}

void dequantize_row(GgmlType t, const void* src, float* dst, uint64_t n) {
    if (!dequant_supported(t)) {
        throw std::runtime_error(std::string("dequantize_row: no CPU reference for type ") +
                                 ggml_type_name(t) +
                                 " (Phase-1 set is F32,F16,BF16,F8_E4M3,Q4_0,Q4_1,Q5_0,Q5_1,Q8_0,Q4_K,Q5_K,Q6_K,"
                                 "IQ4_NL,IQ4_XS,IQ1_S,IQ1_M,IQ2_XXS,IQ2_XS,IQ2_S,IQ3_XXS,IQ3_S,Q2_0,NVFP4,MXFP4,I8; "
                                 "Q1_0 is known but unsupported)");
    }
    const auto& ti = ggml_type_info(t);
    if (n % ti.block_size != 0) {
        throw_bad("dequantize_row", t, "element count is not a multiple of the block size");
    }
    const uint64_t nb = n / ti.block_size;
    const uint8_t* x = static_cast<const uint8_t*>(src);

    switch (t) {
    case GgmlType::F32: {
        std::memcpy(dst, x, size_t(n) * 4);
        return;
    }
    case GgmlType::F16: {
        const auto* b = reinterpret_cast<const ggml_half*>(x);
        for (uint64_t i = 0; i < n; ++i) dst[i] = fp16_to_fp32(b[i]);
        return;
    }
    case GgmlType::BF16: {
        const auto* b = reinterpret_cast<const uint16_t*>(x);
        for (uint64_t i = 0; i < n; ++i) dst[i] = bf16_to_fp32(b[i]);
        return;
    }
    case GgmlType::I8: {
        const auto* b = reinterpret_cast<const int8_t*>(x);
        for (uint64_t i = 0; i < n; ++i) dst[i] = float(b[i]);
        return;
    }
    case GgmlType::F8_E4M3: {
        for (uint64_t i = 0; i < n; ++i) dst[i] = f8_e4m3_to_fp32(x[i]);
        return;
    }
    case GgmlType::Q4_0: {
        const auto* b = reinterpret_cast<const block_q4_0*>(x);
        for (uint64_t i = 0; i < nb; ++i) {
            const float d = fp16_to_fp32(b[i].d);
            for (int j = 0; j < QK4_0/2; ++j) {
                const int x0 = (b[i].qs[j] & 0x0F) - 8;
                const int x1 = (b[i].qs[j] >>   4) - 8;
                dst[i*QK4_0 + j + 0    ] = float(x0)*d;
                dst[i*QK4_0 + j + QK4_0/2] = float(x1)*d;
            }
        }
        return;
    }
    case GgmlType::Q4_1: {
        const auto* b = reinterpret_cast<const block_q4_1*>(x);
        for (uint64_t i = 0; i < nb; ++i) {
            const float d = fp16_to_fp32(b[i].d);
            const float m = fp16_to_fp32(b[i].m);
            for (int j = 0; j < QK4_1/2; ++j) {
                const int x0 = (b[i].qs[j] & 0x0F);
                const int x1 = (b[i].qs[j] >>   4);
                dst[i*QK4_1 + j + 0    ] = float(x0)*d + m;
                dst[i*QK4_1 + j + QK4_1/2] = float(x1)*d + m;
            }
        }
        return;
    }
    case GgmlType::Q5_0: {
        const auto* b = reinterpret_cast<const block_q5_0*>(x);
        for (uint64_t i = 0; i < nb; ++i) {
            const float d = fp16_to_fp32(b[i].d);
            uint32_t qh;
            std::memcpy(&qh, b[i].qh, sizeof(qh));
            for (int j = 0; j < QK5_0/2; ++j) {
                const uint8_t xh_0 = ((qh >> (j +  0)) << 4) & 0x10;
                const uint8_t xh_1 = ((qh >> (j + 12))     ) & 0x10;
                const int32_t x0 = ((b[i].qs[j] & 0x0F) | xh_0) - 16;
                const int32_t x1 = ((b[i].qs[j] >>   4) | xh_1) - 16;
                dst[i*QK5_0 + j + 0    ] = float(x0)*d;
                dst[i*QK5_0 + j + QK5_0/2] = float(x1)*d;
            }
        }
        return;
    }
    case GgmlType::Q5_1: {
        const auto* b = reinterpret_cast<const block_q5_1*>(x);
        for (uint64_t i = 0; i < nb; ++i) {
            const float d = fp16_to_fp32(b[i].d);
            const float m = fp16_to_fp32(b[i].m);
            uint32_t qh;
            std::memcpy(&qh, b[i].qh, sizeof(qh));
            for (int j = 0; j < QK5_1/2; ++j) {
                const uint8_t xh_0 = ((qh >> (j +  0)) << 4) & 0x10;
                const uint8_t xh_1 = ((qh >> (j + 12))     ) & 0x10;
                dst[i*QK5_1 + j + 0    ] = float((b[i].qs[j] & 0x0F) | xh_0)*d + m;
                dst[i*QK5_1 + j + QK5_1/2] = float((b[i].qs[j] >>   4) | xh_1)*d + m;
            }
        }
        return;
    }
    case GgmlType::Q8_0: {
        const auto* b = reinterpret_cast<const block_q8_0*>(x);
        for (uint64_t i = 0; i < nb; ++i) {
            const float d = fp16_to_fp32(b[i].d);
            for (int j = 0; j < QK8_0; ++j) dst[i*QK8_0 + j] = float(b[i].qs[j])*d;
        }
        return;
    }
    case GgmlType::Q4_K: {
        const auto* b = reinterpret_cast<const block_q4_K*>(x);
        for (uint64_t i = 0; i < nb; ++i) {
            const uint8_t* q = b[i].qs;
            const float d   = fp16_to_fp32(b[i].d);
            const float min = fp16_to_fp32(b[i].dmin);
            float* y = dst + i*QK_K;
            int is = 0;
            uint8_t sc, m;
            for (int j = 0; j < QK_K; j += 64) {
                get_scale_min_k4(is + 0, b[i].scales, &sc, &m);
                const float d1 = d * sc; const float m1 = min * m;
                get_scale_min_k4(is + 1, b[i].scales, &sc, &m);
                const float d2 = d * sc; const float m2 = min * m;
                for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
                for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l]  >> 4) - m2;
                q += 32; is += 2;
            }
        }
        return;
    }
    case GgmlType::Q5_K: {
        const auto* b = reinterpret_cast<const block_q5_K*>(x);
        for (uint64_t i = 0; i < nb; ++i) {
            const uint8_t* ql = b[i].qs;
            const uint8_t* qh = b[i].qh;
            const float d   = fp16_to_fp32(b[i].d);
            const float min = fp16_to_fp32(b[i].dmin);
            float* y = dst + i*QK_K;
            int is = 0;
            uint8_t sc, m;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < QK_K; j += 64) {
                get_scale_min_k4(is + 0, b[i].scales, &sc, &m);
                const float d1 = d * sc; const float m1 = min * m;
                get_scale_min_k4(is + 1, b[i].scales, &sc, &m);
                const float d2 = d * sc; const float m2 = min * m;
                for (int l = 0; l < 32; ++l) *y++ = d1 * float((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
                for (int l = 0; l < 32; ++l) *y++ = d2 * float((ql[l]  >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
                ql += 32; is += 2;
                u1 <<= 2; u2 <<= 2;
            }
        }
        return;
    }
    case GgmlType::Q6_K: {
        const auto* b = reinterpret_cast<const block_q6_K*>(x);
        for (uint64_t i = 0; i < nb; ++i) {
            const float d = fp16_to_fp32(b[i].d);
            const uint8_t* ql = b[i].ql;
            const uint8_t* qh = b[i].qh;
            const int8_t*  sc = b[i].scales;
            float* y = dst + i*QK_K;
            for (int nn = 0; nn < QK_K; nn += 128) {
                for (int l = 0; l < 32; ++l) {
                    int is = l/16;
                    const int8_t q1 = int8_t((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const int8_t q2 = int8_t((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const int8_t q3 = int8_t((ql[l +  0]  >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const int8_t q4 = int8_t((ql[l + 32]  >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    y[l +  0] = d * sc[is + 0] * q1;
                    y[l + 32] = d * sc[is + 2] * q2;
                    y[l + 64] = d * sc[is + 4] * q3;
                    y[l + 96] = d * sc[is + 6] * q4;
                }
                y  += 128;
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
        return;
    }
    case GgmlType::IQ4_NL: {
        const auto* b = reinterpret_cast<const block_iq4_nl*>(x);
        for (uint64_t i = 0; i < nb; ++i) {
            const uint8_t* qs = b[i].qs;
            const float d = fp16_to_fp32(b[i].d);
            float* y = dst + i*QK4_NL;
            for (int j = 0; j < QK4_NL/2; ++j) {
                y[j+       0] = d * float(kvalues_iq4nl[qs[j] & 0xf]);
                y[j+QK4_NL/2] = d * float(kvalues_iq4nl[qs[j] >>  4]);
            }
        }
        return;
    }
    case GgmlType::IQ4_XS: {
        const auto* b = reinterpret_cast<const block_iq4_xs*>(x);
        for (uint64_t i = 0; i < nb; ++i) {
            const uint8_t* qs = b[i].qs;
            const float d = fp16_to_fp32(b[i].d);
            float* y = dst + i*QK_K;
            for (int ib = 0; ib < QK_K/32; ++ib) {
                const int ls = ((b[i].scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((b[i].scales_h >> 2*ib) & 3) << 4);
                const float dl = d * float(ls - 32);
                for (int j = 0; j < 16; ++j) {
                    y[j+ 0] = dl * float(kvalues_iq4nl[qs[j] & 0xf]);
                    y[j+16] = dl * float(kvalues_iq4nl[qs[j] >>  4]);
                }
                y  += 32;
                qs += 16;
            }
        }
        return;
    }
    case GgmlType::Q2_0: {
        const auto* b = reinterpret_cast<const block_q2_0*>(x);
        for (uint64_t i = 0; i < nb; ++i) {
            const float d = fp16_to_fp32(b[i].d);
            float* y = dst + i * QK2_0;
            for (int j = 0; j < int(QK2_0); ++j) {
                const uint8_t q = (b[i].qs[j >> 2] >> ((j & 3) * 2)) & 0x03u;
                y[j] = float(int(q) - 1) * d;
            }
        }
        return;
    }
    case GgmlType::IQ2_S: {
        const auto* b = reinterpret_cast<const block_iq2_s*>(x);
        for (uint64_t i = 0; i < nb; ++i) {
            const float d = fp16_to_fp32(b[i].d);
            const uint8_t* qs = b[i].qs;
            const uint8_t* qh = b[i].qh;
            const uint8_t* signs = qs + QK_K / 8;
            float* y = dst + i * QK_K;
            for (int ib32 = 0; ib32 < int(QK_K / 32); ++ib32) {
                const float db0 = d * (0.5f + float(b[i].scales[ib32] & 0x0Fu)) * 0.25f;
                const float db1 = d * (0.5f + float(b[i].scales[ib32] >> 4)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const float dl = (l < 2) ? db0 : db1;
                    const uint32_t idx =
                        uint32_t(qs[l]) | ((uint32_t(qh[ib32]) << (8 - 2 * l)) & 0x300u);
                    const uint64_t g = iq::k_iq2s_grid[idx];
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t gv = uint8_t((g >> (8 * j)) & 0xFFu);
                        y[j] = dl * float(gv) * ((signs[l] & iq::k_mask_iq2xs[j]) ? -1.0f : 1.0f);
                    }
                    y += 8;
                }
                qs += 4;
                signs += 4;
            }
        }
        return;
    }
    case GgmlType::IQ3_XXS: {
        const auto* b = reinterpret_cast<const block_iq3_xxs*>(x);
        for (uint64_t i = 0; i < nb; ++i) {
            const float d = fp16_to_fp32(b[i].d);
            const uint8_t* qs = b[i].qs;
            const uint8_t* scales_and_signs = qs + QK_K / 4;
            float* y = dst + i * QK_K;
            for (int ib32 = 0; ib32 < int(QK_K / 32); ++ib32) {
                uint32_t aux32 = 0;
                std::memcpy(&aux32, scales_and_signs + 4 * ib32, sizeof(uint32_t));
                const float db = d * (0.5f + float(aux32 >> 28)) * 0.5f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t signs = iq::k_signs_iq2xs[(aux32 >> (7 * l)) & 127u];
                    const uint32_t g1 = iq::k_iq3xxs_grid[qs[2 * l + 0]];
                    const uint32_t g2 = iq::k_iq3xxs_grid[qs[2 * l + 1]];
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t gv1 = uint8_t((g1 >> (8 * j)) & 0xFFu);
                        const uint8_t gv2 = uint8_t((g2 >> (8 * j)) & 0xFFu);
                        y[j + 0] = db * float(gv1) * ((signs & iq::k_mask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                        y[j + 4] = db * float(gv2) * ((signs & iq::k_mask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                    }
                    y += 8;
                }
                qs += 8;
            }
        }
        return;
    }
    case GgmlType::IQ3_S: {
        const auto* b = reinterpret_cast<const block_iq3_s*>(x);
        for (uint64_t i = 0; i < nb; ++i) {
            const float d = fp16_to_fp32(b[i].d);
            const uint8_t* qs = b[i].qs;
            const uint8_t* qh = b[i].qh;
            const uint8_t* signs = b[i].signs;
            float* y = dst + i * QK_K;
            for (int ib32 = 0; ib32 < int(QK_K / 32); ++ib32) {
                const uint8_t sc_byte = b[i].scales[ib32 >> 1];
                const uint32_t sc = (ib32 & 1) ? uint32_t(sc_byte >> 4) : uint32_t(sc_byte & 0x0Fu);
                const float db = d * float(1u + 2u * sc);
                const uint32_t qh_b = qh[ib32];
                for (int l = 0; l < 4; ++l) {
                    const uint32_t idx1 = uint32_t(qs[2 * l + 0]) | ((qh_b << (8 - 2 * l)) & 256u);
                    const uint32_t idx2 = uint32_t(qs[2 * l + 1]) | ((qh_b << (7 - 2 * l)) & 256u);
                    const uint32_t g1 = iq::k_iq3s_grid[idx1];
                    const uint32_t g2 = iq::k_iq3s_grid[idx2];
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t gv1 = uint8_t((g1 >> (8 * j)) & 0xFFu);
                        const uint8_t gv2 = uint8_t((g2 >> (8 * j)) & 0xFFu);
                        y[j + 0] = db * float(gv1) * ((signs[l] & iq::k_mask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                        y[j + 4] = db * float(gv2) * ((signs[l] & iq::k_mask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                    }
                    y += 8;
                }
                qs += 8;
                signs += 4;
            }
        }
        return;
    }
    case GgmlType::IQ2_XXS: {
        // dequantize_row_iq2_xxs (ggml-quants.c)
        const auto* b = reinterpret_cast<const block_iq2_xxs*>(x);
        for (uint64_t i = 0; i < nb; ++i) {
            const float d = fp16_to_fp32(b[i].d);
            float* y = dst + i * QK_K;
            for (int ib32 = 0; ib32 < int(QK_K / 32); ++ib32) {
                uint32_t aux32[2];
                std::memcpy(aux32, b[i].qs + 4 * ib32, 2 * sizeof(uint32_t));
                const uint8_t* aux8 = reinterpret_cast<const uint8_t*>(aux32);
                const float db = d * (0.5f + float(aux32[1] >> 28)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint64_t g = iq::k_iq2xxs_grid[aux8[l]];
                    const uint8_t signs = iq::k_signs_iq2xs[(aux32[1] >> (7 * l)) & 127u];
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t gv = uint8_t((g >> (8 * j)) & 0xFFu);
                        y[j] = db * float(gv) * ((signs & iq::k_mask_iq2xs[j]) ? -1.0f : 1.0f);
                    }
                    y += 8;
                }
            }
        }
        return;
    }
    case GgmlType::IQ2_XS: {
        // dequantize_row_iq2_xs (ggml-quants.c)
        const auto* b = reinterpret_cast<const block_iq2_xs*>(x);
        for (uint64_t i = 0; i < nb; ++i) {
            const float d = fp16_to_fp32(b[i].d);
            float* y = dst + i * QK_K;
            for (int ib32 = 0; ib32 < int(QK_K / 32); ++ib32) {
                float db[2];
                db[0] = d * (0.5f + float(b[i].scales[ib32] & 0xFu)) * 0.25f;
                db[1] = d * (0.5f + float(b[i].scales[ib32] >> 4)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint16_t q = b[i].qs[4 * ib32 + l];
                    const uint64_t g = iq::k_iq2xs_grid[q & 511u];
                    const uint8_t signs = iq::k_signs_iq2xs[q >> 9];
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t gv = uint8_t((g >> (8 * j)) & 0xFFu);
                        y[j] = db[l / 2] * float(gv) * ((signs & iq::k_mask_iq2xs[j]) ? -1.0f : 1.0f);
                    }
                    y += 8;
                }
            }
        }
        return;
    }
    case GgmlType::IQ1_S: {
        // dequantize_row_iq1_s (ggml-quants.c)
        const auto* b = reinterpret_cast<const block_iq1_s*>(x);
        for (uint64_t i = 0; i < nb; ++i) {
            const float d = fp16_to_fp32(b[i].d);
            const uint8_t* qs = b[i].qs;
            const uint16_t* qh = b[i].qh;
            float* y = dst + i * QK_K;
            for (int ib = 0; ib < int(QK_K / 32); ++ib) {
                const float dl = d * float(2 * ((qh[ib] >> 12) & 7) + 1);
                const float delta = (qh[ib] & 0x8000) ? -EMBER_IQ1S_DELTA : EMBER_IQ1S_DELTA;
                for (int l = 0; l < 4; ++l) {
                    const uint64_t g = iq::k_iq1s_grid[qs[l] | (((qh[ib] >> (3 * l)) & 7) << 8)];
                    for (int j = 0; j < 8; ++j) {
                        const int8_t gv = int8_t(uint8_t((g >> (8 * j)) & 0xFFu));
                        y[j] = dl * (float(gv) + delta);
                    }
                    y += 8;
                }
                qs += 4;
            }
        }
        return;
    }
    case GgmlType::IQ1_M: {
        // dequantize_row_iq1_m (ggml-quants.c)
        const auto* b = reinterpret_cast<const block_iq1_m*>(x);
        for (uint64_t i = 0; i < nb; ++i) {
            uint16_t sc[4];
            std::memcpy(sc, b[i].scales, sizeof(sc));
            const float d = fp16_to_fp32(iq1m_scale_bits(b[i].scales));
            const uint8_t* qs = b[i].qs;
            const uint8_t* qh = b[i].qh;
            float* y = dst + i * QK_K;
            for (int ib = 0; ib < int(QK_K / 32); ++ib) {
                const float dl1 = d * float(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
                const float dl2 = d * float(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
                uint16_t idx[4];
                float delta[4];
                idx[0] = uint16_t(qs[0] | ((qh[0] << 8) & 0x700));
                idx[1] = uint16_t(qs[1] | ((qh[0] << 4) & 0x700));
                idx[2] = uint16_t(qs[2] | ((qh[1] << 8) & 0x700));
                idx[3] = uint16_t(qs[3] | ((qh[1] << 4) & 0x700));
                delta[0] = (qh[0] & 0x08) ? -EMBER_IQ1S_DELTA : EMBER_IQ1S_DELTA;
                delta[1] = (qh[0] & 0x80) ? -EMBER_IQ1S_DELTA : EMBER_IQ1S_DELTA;
                delta[2] = (qh[1] & 0x08) ? -EMBER_IQ1S_DELTA : EMBER_IQ1S_DELTA;
                delta[3] = (qh[1] & 0x80) ? -EMBER_IQ1S_DELTA : EMBER_IQ1S_DELTA;
                for (int l = 0; l < 4; ++l) {
                    const float dl = (l < 2) ? dl1 : dl2;
                    const uint64_t g = iq::k_iq1s_grid[idx[l]];
                    for (int j = 0; j < 8; ++j) {
                        const int8_t gv = int8_t(uint8_t((g >> (8 * j)) & 0xFFu));
                        y[j] = dl * (float(gv) + delta[l]);
                    }
                    y += 8;
                }
                qs += 4;
                qh += 2;
            }
        }
        return;
    }
    case GgmlType::MXFP4: {
        const auto* b = reinterpret_cast<const block_mxfp4*>(x);
        for (uint64_t i = 0; i < nb; ++i) {
            const float d = e8m0_to_fp32_half(b[i].e);
            for (int j = 0; j < QK_MXFP4/2; ++j) {
                const int8_t x0 = kvalues_fp4[b[i].qs[j] & 0x0F];
                const int8_t x1 = kvalues_fp4[b[i].qs[j] >>   4];
                dst[i*QK_MXFP4 + j + 0        ] = float(x0)*d;
                dst[i*QK_MXFP4 + j + QK_MXFP4/2] = float(x1)*d;
            }
        }
        return;
    }
    case GgmlType::NVFP4: {
        const auto* b = reinterpret_cast<const block_nvfp4*>(x);
        constexpr int qk = QK_NVFP4, qk_sub = QK_NVFP4_SUB, n_sub = QK_NVFP4/QK_NVFP4_SUB;
        for (uint64_t i = 0; i < nb; ++i) {
            for (int s = 0; s < n_sub; ++s) {
                const float d = ue4m3_to_fp32_half(b[i].d[s]);
                float* yb = dst + i*qk + s*qk_sub;
                for (int j = 0; j < qk_sub/2; ++j) {
                    const int8_t v0 = kvalues_fp4[b[i].qs[s*(qk_sub/2) + j] & 0x0F];
                    const int8_t v1 = kvalues_fp4[b[i].qs[s*(qk_sub/2) + j] >>   4];
                    yb[j + 0        ] = float(v0)*d;
                    yb[j + qk_sub/2] = float(v1)*d;
                }
            }
        }
        return;
    }
    default:
        throw_bad("dequantize_row", t, "unreachable switch default");
    }
}

} // namespace ember
