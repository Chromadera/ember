// ember — GPU test binary for the P1b-B MoE block (kernels_moe.hip).
//
// GPU MoE kernel test suite (run directly or enable -DEMBER_ENABLE_HIP_TESTS=ON
// --gpu. Oracle: a scalar CPU reference implementing the EXACT HF math
// (ref/NOTES.md): per expert in ascending expert index over the union,
// W_down(silu(W_gate x) * (W_up x)) scaled by the routing weight per
// (token, k) slot, then + sigmoid(w_sg . x) * SwiGLU_shared(x). Configs:
// Flash (E=512, k=10, F=640, H=2560) and 35B (E=256, k=8, F=512, H=2048),
// including tokens that share experts; expert/shared types mixed (NVFP4
// experts with per-expert .scale side + Q8_0 shared); identity slot table
// and a padded arena slot table (garbage between experts — proves the
// kernels really go through slot_of); one case routed end-to-end by P1a's
// router kernel; 3-run determinism; and the n-gram gather's pinned staging
// H2D round trip.
#include "ember/kernels.h"
#include "ember/kernels_moe.h"
#include "ember/ngram_table.h"
#include "ember/runtime.h"

#include "../cpu/gguf_writer.h"
#include "hip_test.h"
#include "quant_gen.h"
#include "ref_ops.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using ember::rt::Device;
using ember::rt::DeviceBuffer;
using ember::rt::MemClass;
using ember::rt::StreamHandle;
using hip_test::Rng;
using ember::kern::MoESlot;
using qgen::GgmlType;

int failures_at() { return ember_test::failures(); }

void section_ok(const char* name, int before) {
    if (ember_test::failures() == before) {
        std::printf("ok   %s\n", name);
    } else {
        std::printf("FAIL section %s\n", name);
    }
}

DeviceBuffer push(Device& d, const void* p, uint64_t bytes, const char* name) {
    DeviceBuffer b = d.alloc(bytes, name, MemClass::Weights);
    d.memcpy_h2d(b.dev, p, bytes);
    return b;
}

// ---------------------------------------------------------------------------
// CPU reference — HF Qwen4ExpTextSparseMoeBlock, scalar, ascending experts
// ---------------------------------------------------------------------------

struct MoeRefInput {
    GgmlType expert_type = GgmlType::Q8_0;
    GgmlType shared_type = GgmlType::Q8_0;
    const std::vector<uint8_t> *gate = nullptr, *up = nullptr, *down = nullptr;
    const std::vector<float> *side_gate = nullptr, *side_up = nullptr, *side_down = nullptr;
    const std::vector<uint8_t> *sh_gate = nullptr, *sh_up = nullptr, *sh_down = nullptr;
    const std::vector<uint16_t>* w_sg = nullptr;
    const std::vector<int32_t>* ids = nullptr; // [M][k]
    const std::vector<float>* rw = nullptr;     // [M][k]
    const std::vector<float>* x = nullptr;      // [M][H]
};

// dequant one packed matrix row (with the per-expert scalar side folded in)
void dequant_row_scaled(GgmlType t, const uint8_t* row, uint64_t K, float side_or_1,
                        std::vector<double>& out) {
    std::vector<float> tmp(K);
    ember::dequantize_row(t, row, tmp.data(), K);
    out.resize(K);
    for (uint64_t i = 0; i < K; ++i) out[i] = double(tmp[i]) * double(side_or_1);
}

void moe_ref(const MoeRefInput& in, uint32_t M, uint32_t E, uint32_t k, uint32_t F, uint32_t H,
             std::vector<double>& y /*[M][H]*/) {
    const auto& te = ember::ggml_type_info(in.expert_type);
    const uint64_t row_gu = uint64_t(H) / te.block_size * te.type_size;
    const uint64_t row_dn = uint64_t(F) / te.block_size * te.type_size;
    const uint64_t expert_gu = uint64_t(F) * row_gu; // one expert is contiguous
    const uint64_t expert_dn = uint64_t(H) * row_dn;
    y.assign(size_t(M) * H, 0.0);

    std::vector<double> grow_all, urow_all, drow_all, gu(F), xrow(H);
    std::vector<double> sh_grow(H), sh_urow(H), sh_drow(F), sh_gu(F);
    std::vector<double> tmp_row;

    for (uint32_t e = 0; e < E; ++e) { // ascending expert index (HF order)
        bool hit = false;
        for (uint32_t slot = 0; slot < M * k; ++slot) {
            if (uint32_t(in.ids->at(slot)) != e) continue;
            if (!hit) {
                hit = true; // dequant this expert once
                grow_all.resize(size_t(F) * H);
                urow_all.resize(size_t(F) * H);
                drow_all.resize(size_t(H) * F);
                const float sg = in.side_gate ? in.side_gate->at(e) : 1.0f;
                const float su = in.side_up ? in.side_up->at(e) : 1.0f;
                const float sd = in.side_down ? in.side_down->at(e) : 1.0f;
                for (uint32_t f = 0; f < F; ++f) {
                    dequant_row_scaled(in.expert_type, in.gate->data() + e * expert_gu + f * row_gu,
                                       H, sg, tmp_row);
                    std::copy(tmp_row.begin(), tmp_row.end(), grow_all.begin() + size_t(f) * H);
                    dequant_row_scaled(in.expert_type, in.up->data() + e * expert_gu + f * row_gu,
                                       H, su, tmp_row);
                    std::copy(tmp_row.begin(), tmp_row.end(), urow_all.begin() + size_t(f) * H);
                }
                for (uint32_t h = 0; h < H; ++h) {
                    dequant_row_scaled(in.expert_type, in.down->data() + e * expert_dn + h * row_dn,
                                       F, sd, tmp_row);
                    std::copy(tmp_row.begin(), tmp_row.end(), drow_all.begin() + size_t(h) * F);
                }
            }
            const uint32_t m = slot / k;
            const double rw = double(in.rw->at(slot));
            for (uint32_t i = 0; i < H; ++i) xrow[i] = double(in.x->at(size_t(m) * H + i));
            for (uint32_t f = 0; f < F; ++f) {
                const double* gr = grow_all.data() + size_t(f) * H;
                const double* ur = urow_all.data() + size_t(f) * H;
                double g = 0, u = 0;
                for (uint32_t i = 0; i < H; ++i) {
                    g += gr[i] * xrow[i];
                    u += ur[i] * xrow[i];
                }
                gu[f] = double(g / (1.0 + std::exp(-g))) * u; // silu(gate) * up
            }
            for (uint32_t h = 0; h < H; ++h) {
                const double* dr = drow_all.data() + size_t(h) * F;
                double acc = 0;
                for (uint32_t f = 0; f < F; ++f) acc += dr[f] * gu[f];
                y[size_t(m) * H + h] += rw * acc;
            }
        }
    }

    // shared expert, after all routed contributions
    const auto& ts = ember::ggml_type_info(in.shared_type);
    const uint64_t srow_gu = uint64_t(H) / ts.block_size * ts.type_size;
    const uint64_t srow_dn = uint64_t(F) / ts.block_size * ts.type_size;
    for (uint32_t m = 0; m < M; ++m) {
        double sgacc = 0;
        for (uint32_t i = 0; i < H; ++i) {
            sgacc += double(ref::bf16(in.w_sg->at(i))) * double(in.x->at(size_t(m) * H + i));
        }
        const double sgate = 1.0 / (1.0 + std::exp(-sgacc));
        for (uint32_t i = 0; i < H; ++i) xrow[i] = double(in.x->at(size_t(m) * H + i));
        for (uint32_t f = 0; f < F; ++f) {
            dequant_row_scaled(in.shared_type, in.sh_gate->data() + f * srow_gu, H, 1.0f, sh_grow);
            dequant_row_scaled(in.shared_type, in.sh_up->data() + f * srow_gu, H, 1.0f, sh_urow);
            double g = 0, u = 0;
            for (uint32_t i = 0; i < H; ++i) {
                g += sh_grow[i] * xrow[i];
                u += sh_urow[i] * xrow[i];
            }
            sh_gu[f] = double(g / (1.0 + std::exp(-g))) * u;
        }
        for (uint32_t h = 0; h < H; ++h) {
            dequant_row_scaled(in.shared_type, in.sh_down->data() + h * srow_dn, F, 1.0f, sh_drow);
            double acc = 0;
            for (uint32_t f = 0; f < F; ++f) acc += sh_drow[f] * sh_gu[f];
            y[size_t(m) * H + h] += sgate * acc;
        }
    }
}

// ---------------------------------------------------------------------------
// GPU-side case runner
// ---------------------------------------------------------------------------

struct MoeWeights {
    std::vector<uint8_t> gate, up, down;         // [E][F][H] / [E][H][F]
    std::vector<float> side_gate, side_up, side_down; // [E], empty when unused
    std::vector<uint8_t> sh_gate, sh_up, sh_down;
    std::vector<uint16_t> w_sg;
};

MoeWeights rand_moe_weights(Rng& r, GgmlType et, GgmlType st, uint32_t E, uint32_t F, uint32_t H,
                            bool with_sides) {
    MoeWeights w;
    w.gate = qgen::rand_matrix(r, et, uint64_t(E) * F, H);
    w.up = qgen::rand_matrix(r, et, uint64_t(E) * F, H);
    w.down = qgen::rand_matrix(r, et, uint64_t(E) * H, F);
    if (with_sides) {
        w.side_gate.resize(E);
        w.side_up.resize(E);
        w.side_down.resize(E);
        for (uint32_t e = 0; e < E; ++e) {
            w.side_gate[e] = r.uniform(0.5f, 2.f);
            w.side_up[e] = r.uniform(0.5f, 2.f);
            w.side_down[e] = r.uniform(0.5f, 2.f);
        }
    }
    w.sh_gate = qgen::rand_matrix(r, st, F, H);
    w.sh_up = qgen::rand_matrix(r, st, F, H);
    w.sh_down = qgen::rand_matrix(r, st, H, F);
    w.w_sg = hip_test::rand_bf16(r, H, -0.05f, 0.05f);
    return w;
}

void run_moe_case(Device& d, StreamHandle st, GgmlType et, GgmlType stype, const MoeWeights& w,
                  uint32_t M, uint32_t E, uint32_t k, uint32_t H, uint32_t F,
                  const std::vector<int32_t>& ids, const std::vector<float>& rw,
                  const std::vector<float>& x, const char* tag) {
    MoeRefInput rin;
    rin.expert_type = et;
    rin.shared_type = stype;
    rin.gate = &w.gate;
    rin.up = &w.up;
    rin.down = &w.down;
    rin.side_gate = w.side_gate.empty() ? nullptr : &w.side_gate;
    rin.side_up = w.side_up.empty() ? nullptr : &w.side_up;
    rin.side_down = w.side_down.empty() ? nullptr : &w.side_down;
    rin.sh_gate = &w.sh_gate;
    rin.sh_up = &w.sh_up;
    rin.sh_down = &w.sh_down;
    rin.w_sg = &w.w_sg;
    rin.ids = &ids;
    rin.rw = &rw;
    rin.x = &x;
    std::vector<double> ref;
    moe_ref(rin, M, E, k, F, H, ref);

    DeviceBuffer bg = push(d, w.gate.data(), w.gate.size(), "moe.g");
    DeviceBuffer bu = push(d, w.up.data(), w.up.size(), "moe.u");
    DeviceBuffer bd = push(d, w.down.data(), w.down.size(), "moe.d");
    DeviceBuffer bsg = push(d, w.sh_gate.data(), w.sh_gate.size(), "moe.sg");
    DeviceBuffer bsu = push(d, w.sh_up.data(), w.sh_up.size(), "moe.su");
    DeviceBuffer bsd = push(d, w.sh_down.data(), w.sh_down.size(), "moe.sd");
    DeviceBuffer bwsg = push(d, w.w_sg.data(), w.w_sg.size() * 2, "moe.wsg");
    DeviceBuffer bside_g, bside_u, bside_d;
    if (rin.side_gate) {
        bside_g = push(d, w.side_gate.data(), w.side_gate.size() * 4, "moe.sgside");
        bside_u = push(d, w.side_up.data(), w.side_up.size() * 4, "moe.suside");
        bside_d = push(d, w.side_down.data(), w.side_down.size() * 4, "moe.sdside");
    }
    std::vector<MoESlot> slots = ember::kern::moe_identity_slots(
        et, E, F, H, bg.dev, bu.dev, bd.dev,
        rin.side_gate ? static_cast<const float*>(bside_g.dev) : nullptr,
        rin.side_up ? static_cast<const float*>(bside_u.dev) : nullptr,
        rin.side_down ? static_cast<const float*>(bside_d.dev) : nullptr,
        stype, bsg.dev, bsu.dev, bsd.dev, nullptr, nullptr, nullptr);
    DeviceBuffer bslots = push(d, slots.data(), slots.size() * sizeof(MoESlot), "moe.slots");

    DeviceBuffer bIds = push(d, ids.data(), ids.size() * 4, "moe.ids");
    DeviceBuffer bRw = push(d, rw.data(), rw.size() * 4, "moe.rw");
    DeviceBuffer bX = push(d, x.data(), x.size() * 4, "moe.x");
    DeviceBuffer bY = d.alloc(size_t(M) * H * 4, "moe.y", MemClass::Workspace);
    const ember::kern::MoEScratchLayout lay = ember::kern::moe_scratch_layout(M, k, H, F);
    DeviceBuffer bScr = d.alloc(lay.total_bytes, "moe.scratch", MemClass::Workspace);

    ember::kern::moe_block(d, st, et, stype, bslots.dev, bIds.dev, bRw.dev, bX.dev, bwsg.dev,
                           bY.dev, bScr.dev, M, E, k, H, F);
    std::vector<float> got(size_t(M) * H);
    d.memcpy_d2h(got.data(), bY.dev, bY.bytes);

    double max_err = 0, max_ref = 0;
    const bool uses_q8_act = (et == GgmlType::Q8_0 || et == GgmlType::NVFP4 ||
                              stype == GgmlType::Q8_0 || stype == GgmlType::NVFP4);
    const double rel_tol = uses_q8_act ? 2e-2 : 4e-3;
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        ab += double(got[i]) * ref[i];
        aa += double(got[i]) * double(got[i]);
        bb += ref[i] * ref[i];
    }
    const double cos = (aa > 0 && bb > 0) ? ab / std::sqrt(aa * bb) : 1.0;
    const bool ok = qgen::dots_close(got.data(), ref, got.size(), rel_tol, 1e-3, &max_err, &max_ref) &&
                    (!uses_q8_act || cos >= 0.9998);
    char what[256];
    std::snprintf(what, sizeof what, "moe %s %s/%s M=%u E=%u k=%u", tag, qgen::name(et),
                  qgen::name(stype), M, E, k);
    if (!ok) {
        char buf[512];
        std::snprintf(buf, sizeof buf, "%s (max_err %.6g allowed %.6g, cos %.6f)", what, max_err,
                      rel_tol * max_ref + 1e-3, cos);
        ember_test::fail(buf);
    }
    for (auto* b : {&bslots, &bg, &bu, &bd, &bsg, &bsu, &bsd, &bwsg, &bIds, &bRw, &bX, &bY,
                    &bScr}) {
        if (b->dev != nullptr) d.free(*b);
    }
    if (bside_g.dev != nullptr) d.free(bside_g);
    if (bside_u.dev != nullptr) d.free(bside_u);
    if (bside_d.dev != nullptr) d.free(bside_d);
}

// routing with forced expert sharing between tokens
std::pair<std::vector<int32_t>, std::vector<float>> rand_routing(Rng& r, uint32_t M, uint32_t E,
                                                                uint32_t k, uint32_t share_tokens) {
    std::vector<int32_t> ids(size_t(M) * k);
    std::vector<float> rw(size_t(M) * k);
    std::vector<int32_t> shared_pool(k);
    for (uint32_t j = 0; j < k; ++j) {
        int32_t e = int32_t(r.next() % E);
        while (std::find(shared_pool.begin(), shared_pool.begin() + j, e) != shared_pool.begin() + j) {
            e = int32_t(r.next() % E);
        }
        shared_pool[j] = e;
    }
    for (uint32_t m = 0; m < M; ++m) {
        if (m < share_tokens) {
            for (uint32_t j = 0; j < k; ++j) ids[m * k + j] = shared_pool[j];
        } else {
            std::vector<int32_t> pick;
            while (pick.size() < k) {
                const int32_t e = int32_t(r.next() % E);
                if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
            }
            for (uint32_t j = 0; j < k; ++j) ids[m * k + j] = pick[j];
        }
        double sum = 0;
        for (uint32_t j = 0; j < k; ++j) {
            rw[m * k + j] = r.uniform(0.02f, 1.f);
            sum += rw[m * k + j];
        }
        for (uint32_t j = 0; j < k; ++j) rw[m * k + j] = float(rw[m * k + j] / sum);
    }
    return {ids, rw};
}

// ---------------------------------------------------------------------------
// sections
// ---------------------------------------------------------------------------

void test_moe_core(Device& d, StreamHandle st) {
    const int before = failures_at();
    struct Cfg {
        uint32_t E, k, F, H;
        const char* tag;
    };
    const Cfg cfgs[] = {
        {512, 10, 640, 2560, "flash"}, // Qwen3.8-Flash-Next
        {256, 8, 512, 2048, "35b"},   // Qwen4-35B-A3B
    };

    for (const Cfg& c : cfgs) {
        for (GgmlType et : {GgmlType::NVFP4, GgmlType::Q8_0, GgmlType::IQ4_NL, GgmlType::Q6_K,
                            GgmlType::IQ2_XXS, GgmlType::IQ2_XS, GgmlType::IQ1_S,
                            GgmlType::IQ1_M}) {
            const uint32_t bs = ember::ggml_type_info(et).block_size;
            if (c.F % bs != 0 || c.H % bs != 0) continue; // Flash F=640 is not a multiple of 256
            Rng rng(0xD0E00 + c.E + uint64_t(et));
            MoeWeights w = rand_moe_weights(rng, et, GgmlType::Q8_0, c.E, c.F, c.H,
                                            /*with_sides=*/et == GgmlType::NVFP4);
            for (uint32_t M : {1u, 4u, 16u}) {
                auto [ids, rw] = rand_routing(rng, M, c.E, c.k, M >= 4 ? 4u : 0u);
                std::vector<float> x = hip_test::rand_vec(rng, size_t(M) * c.H, -1.f, 1.f);
                run_moe_case(d, st, et, GgmlType::Q8_0, w, M, c.E, c.k, c.H, c.F, ids, rw, x,
                             c.tag);
            }
            std::printf("  moe %s %s x M{1,4,16} (sharing) ok\n", c.tag, qgen::name(et));
        }
    }
    section_ok("moe_core", before);
}

// padded arena slot table: experts at strided offsets with garbage between
void test_moe_slots(Device& d, StreamHandle st) {
    const int before = failures_at();
    Rng rng(0x5107ull);
    const uint32_t E = 64, k = 8, F = 512, H = 2048, M = 4;
    const GgmlType et = GgmlType::Q8_0;

    MoeWeights w = rand_moe_weights(rng, et, GgmlType::Q8_0, E, F, H, false);
    const uint64_t expert_gu_bytes = qgen::packed_bytes(et, F, H);
    const uint64_t expert_dn_bytes = qgen::packed_bytes(et, H, F);
    const uint64_t gap = 4096;

    std::vector<uint8_t> arena_g(size_t(E) * (expert_gu_bytes + gap), 0xEE);
    std::vector<uint8_t> arena_u(arena_g.size(), 0xEE);
    std::vector<uint8_t> arena_d(size_t(E) * (expert_dn_bytes + gap), 0xEE);
    for (uint32_t e = 0; e < E; ++e) {
        std::memcpy(arena_g.data() + size_t(e) * (expert_gu_bytes + gap),
                    w.gate.data() + size_t(e) * expert_gu_bytes, size_t(expert_gu_bytes));
        std::memcpy(arena_u.data() + size_t(e) * (expert_gu_bytes + gap),
                    w.up.data() + size_t(e) * expert_gu_bytes, size_t(expert_gu_bytes));
        std::memcpy(arena_d.data() + size_t(e) * (expert_dn_bytes + gap),
                    w.down.data() + size_t(e) * expert_dn_bytes, size_t(expert_dn_bytes));
    }

    DeviceBuffer bg = push(d, arena_g.data(), arena_g.size(), "sl.g");
    DeviceBuffer bu = push(d, arena_u.data(), arena_u.size(), "sl.u");
    DeviceBuffer bd = push(d, arena_d.data(), arena_d.size(), "sl.d");
    DeviceBuffer bsg = push(d, w.sh_gate.data(), w.sh_gate.size(), "sl.sg");
    DeviceBuffer bsu = push(d, w.sh_up.data(), w.sh_up.size(), "sl.su");
    DeviceBuffer bsd = push(d, w.sh_down.data(), w.sh_down.size(), "sl.sd");
    DeviceBuffer bwsg = push(d, w.w_sg.data(), w.w_sg.size() * 2, "sl.wsg");

    std::vector<MoESlot> slots(size_t(E) + 1);
    for (uint32_t e = 0; e < E; ++e) {
        slots[e].gate = reinterpret_cast<const uint8_t*>(bg.dev) + size_t(e) * (expert_gu_bytes + gap);
        slots[e].up = reinterpret_cast<const uint8_t*>(bu.dev) + size_t(e) * (expert_gu_bytes + gap);
        slots[e].down = reinterpret_cast<const uint8_t*>(bd.dev) + size_t(e) * (expert_dn_bytes + gap);
    }
    slots[E].gate = reinterpret_cast<const uint8_t*>(bsg.dev);
    slots[E].up = reinterpret_cast<const uint8_t*>(bsu.dev);
    slots[E].down = reinterpret_cast<const uint8_t*>(bsd.dev);
    DeviceBuffer bslots = push(d, slots.data(), slots.size() * sizeof(MoESlot), "sl.slots");

    auto [ids, rw] = rand_routing(rng, M, E, k, 2);
    std::vector<float> x = hip_test::rand_vec(rng, size_t(M) * H, -1.f, 1.f);

    MoeRefInput rin;
    rin.expert_type = et;
    rin.shared_type = GgmlType::Q8_0;
    rin.gate = &w.gate;
    rin.up = &w.up;
    rin.down = &w.down;
    rin.sh_gate = &w.sh_gate;
    rin.sh_up = &w.sh_up;
    rin.sh_down = &w.sh_down;
    rin.w_sg = &w.w_sg;
    rin.ids = &ids;
    rin.rw = &rw;
    rin.x = &x;
    std::vector<double> ref;
    moe_ref(rin, M, E, k, F, H, ref);

    DeviceBuffer bIds = push(d, ids.data(), ids.size() * 4, "sl.ids");
    DeviceBuffer bRw = push(d, rw.data(), rw.size() * 4, "sl.rw");
    DeviceBuffer bX = push(d, x.data(), x.size() * 4, "sl.x");
    DeviceBuffer bY = d.alloc(size_t(M) * H * 4, "sl.y", MemClass::Workspace);
    const ember::kern::MoEScratchLayout lay = ember::kern::moe_scratch_layout(M, k, H, F);
    DeviceBuffer bScr = d.alloc(lay.total_bytes, "sl.scratch", MemClass::Workspace);

    ember::kern::moe_block(d, st, et, GgmlType::Q8_0, bslots.dev, bIds.dev, bRw.dev, bX.dev,
                           bwsg.dev, bY.dev, bScr.dev, M, E, k, H, F);
    std::vector<float> got(size_t(M) * H);
    d.memcpy_d2h(got.data(), bY.dev, bY.bytes);
    double max_err = 0, max_ref = 0;
    const double rel_tol = 2e-2;
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        ab += double(got[i]) * ref[i];
        aa += double(got[i]) * double(got[i]);
        bb += ref[i] * ref[i];
    }
    const double cos = (aa > 0 && bb > 0) ? ab / std::sqrt(aa * bb) : 1.0;
    const bool ok = qgen::dots_close(got.data(), ref, got.size(), rel_tol, 1e-3, &max_err, &max_ref) &&
                    (cos >= 0.9998);
    if (!ok) {
        char buf[256];
        std::snprintf(buf, sizeof buf, "moe padded-arena slots (max_err %.6g allowed %.6g, cos %.6f)",
                      max_err, rel_tol * max_ref + 1e-3, cos);
        ember_test::fail(buf);
    }
    for (auto* b : {&bslots, &bg, &bu, &bd, &bsg, &bsu, &bsd, &bwsg, &bIds, &bRw, &bX, &bY,
                    &bScr}) {
        d.free(*b);
    }
    section_ok("moe_slots", before);
}

// end-to-end: P1a's router kernel feeds the routing
void test_moe_router_fed(Device& d, StreamHandle st) {
    const int before = failures_at();
    Rng rng(0x9007E2ull);
    const uint32_t M = 8, E = 256, k = 8, F = 512, H = 2048;
    const GgmlType et = GgmlType::Q4_K;

    std::vector<uint16_t> w_router = hip_test::rand_bf16(rng, size_t(E) * H, -0.03f, 0.03f);
    std::vector<float> x = hip_test::rand_vec(rng, size_t(M) * H, -1.f, 1.f);
    MoeWeights w = rand_moe_weights(rng, et, GgmlType::Q6_K, E, F, H, false);

    DeviceBuffer bR = push(d, w_router.data(), w_router.size() * 2, "rf.r");
    DeviceBuffer bX = push(d, x.data(), x.size() * 4, "rf.x");
    DeviceBuffer bIds = d.alloc(size_t(M) * k * 4, "rf.ids", MemClass::Workspace);
    DeviceBuffer bRw = d.alloc(size_t(M) * k * 4, "rf.rw", MemClass::Workspace);
    ember::kern::router_topk(d, st, bR.dev, bX.dev, bIds.dev, bRw.dev, M, E, H, k);
    std::vector<int32_t> ids(size_t(M) * k);
    std::vector<float> rw(size_t(M) * k);
    d.memcpy_d2h(ids.data(), bIds.dev, bIds.bytes);
    d.memcpy_d2h(rw.data(), bRw.dev, bRw.bytes);

    // routing ids match P1a CPU reference; weights match to fp32 tolerance
    const ref::RouterRefs rr = ref::router_topk(w_router, x, M, E, H, k);
    const bool routing_ok =
        (ids == rr.ids) &&
        hip_test::vec_close(rw.data(), rr.weights.data(), rw.size(), 1e-5, 1e-6);
    if (!routing_ok) ember_test::fail("router-fed: GPU routing != P1a CPU reference");

    run_moe_case(d, st, et, GgmlType::Q6_K, w, M, E, k, H, F, ids, rw, x, "router-fed");
    d.free(bR);
    d.free(bX);
    d.free(bIds);
    d.free(bRw);
    section_ok("moe_router_fed", before);
}

void test_moe_determinism(Device& d, StreamHandle st) {
    const int before = failures_at();
    Rng rng(0xDEC0DE);
    const uint32_t M = 16, E = 512, k = 10, F = 640, H = 2560;
    const GgmlType et = GgmlType::NVFP4;

    MoeWeights w = rand_moe_weights(rng, et, GgmlType::Q8_0, E, F, H, true);
    auto [ids, rw] = rand_routing(rng, M, E, k, 6);
    std::vector<float> x = hip_test::rand_vec(rng, size_t(M) * H, -1.f, 1.f);

    DeviceBuffer bg = push(d, w.gate.data(), w.gate.size(), "dm.g");
    DeviceBuffer bu = push(d, w.up.data(), w.up.size(), "dm.u");
    DeviceBuffer bd = push(d, w.down.data(), w.down.size(), "dm.d");
    DeviceBuffer bsg = push(d, w.sh_gate.data(), w.sh_gate.size(), "dm.sg");
    DeviceBuffer bsu = push(d, w.sh_up.data(), w.sh_up.size(), "dm.su");
    DeviceBuffer bsd = push(d, w.sh_down.data(), w.sh_down.size(), "dm.sd");
    DeviceBuffer bwsg = push(d, w.w_sg.data(), w.w_sg.size() * 2, "dm.wsg");
    DeviceBuffer bside_g = push(d, w.side_gate.data(), w.side_gate.size() * 4, "dm.sgsc");
    DeviceBuffer bside_u = push(d, w.side_up.data(), w.side_up.size() * 4, "dm.susc");
    DeviceBuffer bside_d = push(d, w.side_down.data(), w.side_down.size() * 4, "dm.sdsc");
    std::vector<MoESlot> slots = ember::kern::moe_identity_slots(
        et, E, F, H, bg.dev, bu.dev, bd.dev, static_cast<const float*>(bside_g.dev),
        static_cast<const float*>(bside_u.dev), static_cast<const float*>(bside_d.dev),
        GgmlType::Q8_0, bsg.dev, bsu.dev, bsd.dev, nullptr, nullptr, nullptr);
    DeviceBuffer bslots = push(d, slots.data(), slots.size() * sizeof(MoESlot), "dm.slots");

    DeviceBuffer bIds = push(d, ids.data(), ids.size() * 4, "dm.ids");
    DeviceBuffer bRw = push(d, rw.data(), rw.size() * 4, "dm.rw");
    DeviceBuffer bX = push(d, x.data(), x.size() * 4, "dm.x");
    DeviceBuffer bY = d.alloc(size_t(M) * H * 4, "dm.y", MemClass::Workspace);
    const ember::kern::MoEScratchLayout lay = ember::kern::moe_scratch_layout(M, k, H, F);
    DeviceBuffer bScr = d.alloc(lay.total_bytes, "dm.scratch", MemClass::Workspace);

    std::vector<float> runs[3];
    for (int r = 0; r < 3; ++r) {
        ember::kern::moe_block(d, st, et, GgmlType::Q8_0, bslots.dev, bIds.dev, bRw.dev, bX.dev,
                               bwsg.dev, bY.dev, bScr.dev, M, E, k, H, F);
        runs[r].resize(size_t(M) * H);
        d.memcpy_d2h(runs[r].data(), bY.dev, bY.bytes);
    }
    if (!(hip_test::bits_equal(runs[0].data(), runs[1].data(), runs[0].size() * 4) &&
          hip_test::bits_equal(runs[1].data(), runs[2].data(), runs[0].size() * 4))) {
        ember_test::fail("moe 3-run determinism (flash NVFP4 M=16)");
    }
    for (auto* b : {&bslots, &bg, &bu, &bd, &bsg, &bsu, &bsd, &bwsg, &bIds, &bRw, &bX, &bY,
                    &bScr, &bside_g, &bside_u, &bside_d}) {
        d.free(*b);
    }
    section_ok("moe_determinism", before);
}

// n-gram gather pinned staging -> H2D round trip on the GPU
void test_ngram_h2d(Device& d, StreamHandle st) {
    const int before = failures_at();
    Rng rng(0x462A0ull);

    // synthetic single-tensor GGUF holding a Q8_0 n-gram table
    const uint32_t row_values = 160, rows = 512, heads = 16, M = 4;
    std::vector<uint8_t> table = qgen::rand_matrix(rng, GgmlType::Q8_0, rows, row_values);
    {
        ember_test::GgufBuilder g;
        g.kv_string("general.architecture", "test");
        const uint64_t ne[4] = {row_values, rows, 1, 1};
        g.tensor_info("per_layer_token_embd.weight", uint32_t(GgmlType::Q8_0), ne, 2, 0);
        g.pad_to(ember_test::align_up(g.bytes().size(), 32), 0);
        g.raw(table.data(), table.size());
        g.finalize();
        ember_test::write_file("/tmp/ember_p1b_ngram.gguf", g.bytes());
    }
    auto file = ember::GgufFile::open("/tmp/ember_p1b_ngram.gguf");
    const auto* info = file.find_tensor("per_layer_token_embd.weight");
    if (info == nullptr) {
        ember_test::fail("ngram h2d: synthetic tensor missing");
        return;
    }
    const ember::TensorView view = file.tensor_view(*info);

    ember::NgramGatherConfig cfg;
    cfg.row_values = row_values;
    cfg.heads = heads;
    cfg.max_M = M;
    auto gather = ember::NgramRowGather::open(view, cfg, &d);

    std::vector<int64_t> row_ids(size_t(M) * heads);
    for (auto& r : row_ids) r = int64_t(rng.next() % rows);
    gather->gather(row_ids.data(), M);

    DeviceBuffer by = d.alloc(size_t(M) * heads * row_values * 4, "ng.y", MemClass::Workspace);
    gather->copy_h2d(d, by.dev, M, st);
    std::vector<float> got(size_t(M) * heads * row_values);
    d.memcpy_d2h(got.data(), by.dev, by.bytes);

    // oracle: the same rows dequantised straight from the view
    const uint64_t row_bytes = view.nbytes / rows;
    bool ok = true;
    for (uint32_t m = 0; m < M && ok; ++m) {
        for (uint32_t h = 0; h < heads && ok; ++h) {
            std::vector<float> ref(row_values);
            ember::dequantize_row(GgmlType::Q8_0,
                                  view.data + uint64_t(row_ids[m * heads + h]) * row_bytes,
                                  ref.data(), row_values);
            ok = ok && std::memcmp(ref.data(), got.data() + (size_t(m) * heads + h) * row_values,
                                   row_values * 4) == 0;
        }
    }
    if (!ok) ember_test::fail("ngram staging H2D round trip");
    d.free(by);
    section_ok("ngram_h2d", before);
}

void test_moe_fused_all_combos(Device& d, StreamHandle st) {
    const int before = failures_at();

    const std::pair<GgmlType, GgmlType> combos[] = {
        {GgmlType::NVFP4, GgmlType::Q8_0},
        {GgmlType::Q8_0, GgmlType::Q8_0},
        {GgmlType::NVFP4, GgmlType::NVFP4},
        {GgmlType::Q8_0, GgmlType::NVFP4},
    };

    // 1. All 4 fused combos at 35B F/H geometry + small H=64, F=64 edge shape (nb < 8, f_tiles < 16)
    struct ShapeCfg {
        uint32_t E, k, F, H;
        const char* tag;
    };
    const ShapeCfg shapes[] = {
        {64, 8, 512, 2048, "fused35b"},
        {16, 4, 64, 64, "fused_small"},
    };
    for (const ShapeCfg& sc : shapes) {
        for (const auto& [et, stype] : combos) {
            Rng rng(0xF05ED0ull + sc.H + uint64_t(et) * 17u + uint64_t(stype) * 31u);
            MoeWeights w = rand_moe_weights(rng, et, stype, sc.E, sc.F, sc.H,
                                            /*with_sides=*/et == GgmlType::NVFP4);
            for (uint32_t M : {1u, 4u, 16u}) {
                auto [ids, rw] = rand_routing(rng, M, sc.E, sc.k, M >= 4 ? 3u : 0u);
                std::vector<float> x = hip_test::rand_vec(rng, size_t(M) * sc.H, -1.f, 1.f);
                run_moe_case(d, st, et, stype, w, M, sc.E, sc.k, sc.H, sc.F, ids, rw, x, sc.tag);
            }
        }
        std::printf("  moe %s all 4 {NVFP4,Q8_0} combos x M{1,4,16} ok\n", sc.tag);
    }

    // 2. Bit-exact M=1 == M=4 multislot parity across all 4 fused combinations
    {
        const uint32_t E = 64, k = 8, F = 512, H = 2048, M = 4;
        for (const auto& [et, stype] : combos) {
            Rng rng(0xB17E00ull + uint64_t(et) * 13u + uint64_t(stype));
            MoeWeights w = rand_moe_weights(rng, et, stype, E, F, H,
                                            /*with_sides=*/et == GgmlType::NVFP4);
            auto [ids, rw] = rand_routing(rng, M, E, k, /*share_tokens=*/2u);
            std::vector<float> x = hip_test::rand_vec(rng, size_t(M) * H, -1.f, 1.f);

            DeviceBuffer bg = push(d, w.gate.data(), w.gate.size(), "mp.g");
            DeviceBuffer bu = push(d, w.up.data(), w.up.size(), "mp.u");
            DeviceBuffer bd = push(d, w.down.data(), w.down.size(), "mp.d");
            DeviceBuffer bsg = push(d, w.sh_gate.data(), w.sh_gate.size(), "mp.sg");
            DeviceBuffer bsu = push(d, w.sh_up.data(), w.sh_up.size(), "mp.su");
            DeviceBuffer bsd = push(d, w.sh_down.data(), w.sh_down.size(), "mp.sd");
            DeviceBuffer bwsg = push(d, w.w_sg.data(), w.w_sg.size() * 2, "mp.wsg");
            DeviceBuffer bside_g, bside_u, bside_d;
            if (!w.side_gate.empty()) {
                bside_g = push(d, w.side_gate.data(), w.side_gate.size() * 4, "mp.sgsc");
                bside_u = push(d, w.side_up.data(), w.side_up.size() * 4, "mp.susc");
                bside_d = push(d, w.side_down.data(), w.side_down.size() * 4, "mp.sdsc");
            }
            std::vector<MoESlot> slots = ember::kern::moe_identity_slots(
                et, E, F, H, bg.dev, bu.dev, bd.dev,
                w.side_gate.empty() ? nullptr : static_cast<const float*>(bside_g.dev),
                w.side_up.empty() ? nullptr : static_cast<const float*>(bside_u.dev),
                w.side_down.empty() ? nullptr : static_cast<const float*>(bside_d.dev),
                stype, bsg.dev, bsu.dev, bsd.dev, nullptr, nullptr, nullptr);
            DeviceBuffer bslots = push(d, slots.data(), slots.size() * sizeof(MoESlot), "mp.slots");

            DeviceBuffer bIds4 = push(d, ids.data(), ids.size() * 4, "mp.ids4");
            DeviceBuffer bRw4 = push(d, rw.data(), rw.size() * 4, "mp.rw4");
            DeviceBuffer bX4 = push(d, x.data(), x.size() * 4, "mp.x4");
            DeviceBuffer bY4 = d.alloc(size_t(M) * H * 4, "mp.y4", MemClass::Workspace);
            const auto lay4 = ember::kern::moe_scratch_layout(M, k, H, F);
            DeviceBuffer bScr4 = d.alloc(lay4.total_bytes, "mp.scr4", MemClass::Workspace);

            ember::kern::moe_block(d, st, et, stype, bslots.dev, bIds4.dev, bRw4.dev, bX4.dev,
                                   bwsg.dev, bY4.dev, bScr4.dev, M, E, k, H, F);
            std::vector<float> y4(size_t(M) * H);
            d.memcpy_d2h(y4.data(), bY4.dev, bY4.bytes);

            DeviceBuffer bIds1 = d.alloc(size_t(k) * 4, "mp.ids1", MemClass::Workspace);
            DeviceBuffer bRw1 = d.alloc(size_t(k) * 4, "mp.rw1", MemClass::Workspace);
            DeviceBuffer bX1 = d.alloc(size_t(H) * 4, "mp.x1", MemClass::Workspace);
            DeviceBuffer bY1 = d.alloc(size_t(H) * 4, "mp.y1", MemClass::Workspace);
            const auto lay1 = ember::kern::moe_scratch_layout(1u, k, H, F);
            DeviceBuffer bScr1 = d.alloc(lay1.total_bytes, "mp.scr1", MemClass::Workspace);

            std::vector<float> y1(H);
            bool bit_ok = true;
            for (uint32_t m = 0; m < M; ++m) {
                d.memcpy_h2d(bIds1.dev, ids.data() + size_t(m) * k, size_t(k) * 4);
                d.memcpy_h2d(bRw1.dev, rw.data() + size_t(m) * k, size_t(k) * 4);
                d.memcpy_h2d(bX1.dev, x.data() + size_t(m) * H, size_t(H) * 4);
                ember::kern::moe_block(d, st, et, stype, bslots.dev, bIds1.dev, bRw1.dev, bX1.dev,
                                       bwsg.dev, bY1.dev, bScr1.dev, 1u, E, k, H, F);
                d.memcpy_d2h(y1.data(), bY1.dev, bY1.bytes);
                if (!hip_test::bits_equal(y1.data(), y4.data() + size_t(m) * H, size_t(H) * 4)) {
                    bit_ok = false;
                }
            }
            if (!bit_ok) {
                char buf[256];
                std::snprintf(buf, sizeof buf, "moe bit-exact M=1 vs M=4 failed (%s/%s)",
                              qgen::name(et), qgen::name(stype));
                ember_test::fail(buf);
            }

            for (auto* b : {&bslots, &bg, &bu, &bd, &bsg, &bsu, &bsd, &bwsg, &bIds4, &bRw4, &bX4,
                            &bY4, &bScr4, &bIds1, &bRw1, &bX1, &bY1, &bScr1}) {
                d.free(*b);
            }
            if (bside_g.dev != nullptr) d.free(bside_g);
            if (bside_u.dev != nullptr) d.free(bside_u);
            if (bside_d.dev != nullptr) d.free(bside_d);
        }
        std::printf("  moe bit-exact M=1 == M=4 parity all 4 {NVFP4,Q8_0} combos ok\n");
    }

    // 3. Bit-exact parity: router_logits + moe_block_from_logits == router_topk_ws + moe_block
    //    for M={1,4}, E={256,512} (including explicit logit tie-breaking).
    {
        struct FusedRouterCfg {
            uint32_t E, k, F, H;
            const char* tag;
        };
        const FusedRouterCfg cfgs[] = {
            {256, 8, 512, 2048, "35b"},
            {512, 10, 256, 1024, "flash_e512"},
        };
        for (const FusedRouterCfg& fc : cfgs) {
            Rng rng(0xF05E0001ull + fc.E);
            std::vector<uint16_t> w_router =
                hip_test::rand_bf16(rng, size_t(fc.E) * fc.H, -0.03f, 0.03f);
            MoeWeights w =
                rand_moe_weights(rng, GgmlType::NVFP4, GgmlType::Q8_0, fc.E, fc.F, fc.H, true);

            DeviceBuffer bR = push(d, w_router.data(), w_router.size() * 2, "fr.r");
            DeviceBuffer bg = push(d, w.gate.data(), w.gate.size(), "fr.g");
            DeviceBuffer bu = push(d, w.up.data(), w.up.size(), "fr.u");
            DeviceBuffer bd = push(d, w.down.data(), w.down.size(), "fr.d");
            DeviceBuffer bsg = push(d, w.sh_gate.data(), w.sh_gate.size(), "fr.sg");
            DeviceBuffer bsu = push(d, w.sh_up.data(), w.sh_up.size(), "fr.su");
            DeviceBuffer bsd = push(d, w.sh_down.data(), w.sh_down.size(), "fr.sd");
            DeviceBuffer bwsg = push(d, w.w_sg.data(), w.w_sg.size() * 2, "fr.wsg");
            DeviceBuffer bside_g = push(d, w.side_gate.data(), w.side_gate.size() * 4, "fr.sgsc");
            DeviceBuffer bside_u = push(d, w.side_up.data(), w.side_up.size() * 4, "fr.susc");
            DeviceBuffer bside_d = push(d, w.side_down.data(), w.side_down.size() * 4, "fr.sdsc");
            std::vector<MoESlot> slots = ember::kern::moe_identity_slots(
                GgmlType::NVFP4, fc.E, fc.F, fc.H, bg.dev, bu.dev, bd.dev,
                static_cast<const float*>(bside_g.dev), static_cast<const float*>(bside_u.dev),
                static_cast<const float*>(bside_d.dev), GgmlType::Q8_0, bsg.dev, bsu.dev, bsd.dev,
                nullptr, nullptr, nullptr);
            DeviceBuffer bslots = push(d, slots.data(), slots.size() * sizeof(MoESlot), "fr.slots");

            for (uint32_t M : {1u, 4u}) {
                std::vector<float> x = hip_test::rand_vec(rng, size_t(M) * fc.H, -1.f, 1.f);
                DeviceBuffer bX = push(d, x.data(), x.size() * 4, "fr.x");
                DeviceBuffer bLog = d.alloc(size_t(M) * fc.E * 4, "fr.log", MemClass::Workspace);
                DeviceBuffer bIds0 = d.alloc(size_t(M) * fc.k * 4, "fr.ids0", MemClass::Workspace);
                DeviceBuffer bRw0 = d.alloc(size_t(M) * fc.k * 4, "fr.rw0", MemClass::Workspace);
                DeviceBuffer bY0 = d.alloc(size_t(M) * fc.H * 4, "fr.y0", MemClass::Workspace);
                DeviceBuffer bIds1 = d.alloc(size_t(M) * fc.k * 4, "fr.ids1", MemClass::Workspace);
                DeviceBuffer bRw1 = d.alloc(size_t(M) * fc.k * 4, "fr.rw1", MemClass::Workspace);
                DeviceBuffer bY1 = d.alloc(size_t(M) * fc.H * 4, "fr.y1", MemClass::Workspace);
                const auto lay = ember::kern::moe_scratch_layout(M, fc.k, fc.H, fc.F);
                DeviceBuffer bScr = d.alloc(lay.total_bytes, "fr.scr", MemClass::Workspace);

                // Path A: separate router_topk_ws + moe_block
                ember::kern::router_topk_ws(d, st, bR.dev, bX.dev, bLog.dev, bIds0.dev, bRw0.dev,
                                            M, fc.E, fc.H, fc.k);
                ember::kern::moe_block(d, st, GgmlType::NVFP4, GgmlType::Q8_0, bslots.dev,
                                       bIds0.dev, bRw0.dev, bX.dev, bwsg.dev, bY0.dev, bScr.dev, M,
                                       fc.E, fc.k, fc.H, fc.F);

                // Path B: fused router_logits + moe_block_from_logits
                ember::kern::router_logits(d, st, bR.dev, bX.dev, bLog.dev, M, fc.E, fc.H);
                ember::kern::moe_block_from_logits(d, st, GgmlType::NVFP4, GgmlType::Q8_0,
                                                   bslots.dev, bLog.dev, bIds1.dev, bRw1.dev,
                                                   bX.dev, bwsg.dev, bY1.dev, bScr.dev, M, fc.E,
                                                   fc.k, fc.H, fc.F);

                std::vector<int32_t> ids0(size_t(M) * fc.k), ids1(size_t(M) * fc.k);
                std::vector<float> rw0(size_t(M) * fc.k), rw1(size_t(M) * fc.k);
                std::vector<float> y0(size_t(M) * fc.H), y1(size_t(M) * fc.H);
                d.memcpy_d2h(ids0.data(), bIds0.dev, bIds0.bytes);
                d.memcpy_d2h(ids1.data(), bIds1.dev, bIds1.bytes);
                d.memcpy_d2h(rw0.data(), bRw0.dev, bRw0.bytes);
                d.memcpy_d2h(rw1.data(), bRw1.dev, bRw1.bytes);
                d.memcpy_d2h(y0.data(), bY0.dev, bY0.bytes);
                d.memcpy_d2h(y1.data(), bY1.dev, bY1.bytes);

                const bool ids_eq = (ids0 == ids1);
                const bool rw_eq = hip_test::bits_equal(rw0.data(), rw1.data(), rw0.size() * 4);
                const bool y_eq = hip_test::bits_equal(y0.data(), y1.data(), y0.size() * 4);
                if (!(ids_eq && rw_eq && y_eq)) {
                    char buf[256];
                    std::snprintf(buf, sizeof buf,
                                  "moe_block_from_logits parity failed (%s M=%u ids=%d rw=%d y=%d)",
                                  fc.tag, M, int(ids_eq), int(rw_eq), int(y_eq));
                    ember_test::fail(buf);
                }

                // Also test exact tie-breaking with synthetic tied logits
                std::vector<float> tied(size_t(M) * fc.E, 0.25f);
                for (uint32_t m = 0; m < M; ++m) {
                    tied[size_t(m) * fc.E + 3] = 2.0f;
                    tied[size_t(m) * fc.E + 7] = 2.0f;
                    tied[size_t(m) * fc.E + 11] = 2.0f;
                    tied[size_t(m) * fc.E + fc.E - 1] = 2.0f;
                }
                d.memcpy_h2d(bLog.dev, tied.data(), tied.size() * 4);
                ember::kern::router_select(d, st, bLog.dev, bIds0.dev, bRw0.dev, M, fc.E, fc.k);
                ember::kern::moe_block(d, st, GgmlType::NVFP4, GgmlType::Q8_0, bslots.dev,
                                       bIds0.dev, bRw0.dev, bX.dev, bwsg.dev, bY0.dev, bScr.dev, M,
                                       fc.E, fc.k, fc.H, fc.F);
                ember::kern::moe_block_from_logits(d, st, GgmlType::NVFP4, GgmlType::Q8_0,
                                                   bslots.dev, bLog.dev, bIds1.dev, bRw1.dev,
                                                   bX.dev, bwsg.dev, bY1.dev, bScr.dev, M, fc.E,
                                                   fc.k, fc.H, fc.F);
                d.memcpy_d2h(ids0.data(), bIds0.dev, bIds0.bytes);
                d.memcpy_d2h(ids1.data(), bIds1.dev, bIds1.bytes);
                d.memcpy_d2h(rw0.data(), bRw0.dev, bRw0.bytes);
                d.memcpy_d2h(rw1.data(), bRw1.dev, bRw1.bytes);
                d.memcpy_d2h(y0.data(), bY0.dev, bY0.bytes);
                d.memcpy_d2h(y1.data(), bY1.dev, bY1.bytes);
                if (!(ids0 == ids1 &&
                      hip_test::bits_equal(rw0.data(), rw1.data(), rw0.size() * 4) &&
                      hip_test::bits_equal(y0.data(), y1.data(), y0.size() * 4))) {
                    char buf[256];
                    std::snprintf(buf, sizeof buf,
                                  "moe_block_from_logits tie-break parity failed (%s M=%u)", fc.tag,
                                  M);
                    ember_test::fail(buf);
                }

                for (auto* b : {&bX, &bLog, &bIds0, &bRw0, &bY0, &bIds1, &bRw1, &bY1, &bScr}) {
                    d.free(*b);
                }
            }

            for (auto* b : {&bR, &bslots, &bg, &bu, &bd, &bsg, &bsu, &bsd, &bwsg, &bside_g,
                            &bside_u, &bside_d}) {
                d.free(*b);
            }
        }
        std::printf("  moe_block_from_logits bit-exact parity E={256,512} x M={1,4} (+ties) ok\n");
    }

    section_ok("moe_fused_all_combos", before);
}

void bench_moe(Device& d, StreamHandle st) {
    std::printf("[bench] native, MoE per-layer, first 2 reps discarded, 7 kept\n");
    struct Cfg {
        uint32_t E, k, F, H;
        const char* tag;
    };
    const Cfg cfgs[] = {
        {512, 10, 640, 2560, "flash"},
        {256, 8, 512, 2048, "35b"},
    };
    auto chk = [](hipError_t e) {
        if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
    };

    for (const Cfg& c : cfgs) {
        for (GgmlType et : {GgmlType::NVFP4, GgmlType::Q8_0}) {
            Rng rng(0xB30E0 + c.E + uint64_t(et));
            MoeWeights w = rand_moe_weights(rng, et, GgmlType::Q8_0, c.E, c.F, c.H,
                                            /*with_sides=*/et == GgmlType::NVFP4);
            DeviceBuffer bg = push(d, w.gate.data(), w.gate.size(), "bm.g");
            DeviceBuffer bu = push(d, w.up.data(), w.up.size(), "bm.u");
            DeviceBuffer bd = push(d, w.down.data(), w.down.size(), "bm.d");
            DeviceBuffer bsg = push(d, w.sh_gate.data(), w.sh_gate.size(), "bm.sg");
            DeviceBuffer bsu = push(d, w.sh_up.data(), w.sh_up.size(), "bm.su");
            DeviceBuffer bsd = push(d, w.sh_down.data(), w.sh_down.size(), "bm.sd");
            DeviceBuffer bwsg = push(d, w.w_sg.data(), w.w_sg.size() * 2, "bm.wsg");
            DeviceBuffer bside_g, bside_u, bside_d;
            if (!w.side_gate.empty()) {
                bside_g = push(d, w.side_gate.data(), w.side_gate.size() * 4, "bm.sgsc");
                bside_u = push(d, w.side_up.data(), w.side_up.size() * 4, "bm.susc");
                bside_d = push(d, w.side_down.data(), w.side_down.size() * 4, "bm.sdsc");
            }
            std::vector<MoESlot> slots = ember::kern::moe_identity_slots(
                et, c.E, c.F, c.H, bg.dev, bu.dev, bd.dev,
                w.side_gate.empty() ? nullptr : static_cast<const float*>(bside_g.dev),
                w.side_up.empty() ? nullptr : static_cast<const float*>(bside_u.dev),
                w.side_down.empty() ? nullptr : static_cast<const float*>(bside_d.dev),
                GgmlType::Q8_0, bsg.dev, bsu.dev, bsd.dev, nullptr, nullptr, nullptr);
            DeviceBuffer bslots = push(d, slots.data(), slots.size() * sizeof(MoESlot), "bm.slots");

            for (uint32_t M : {1u, 4u}) {
                auto [ids, rw] = rand_routing(rng, M, c.E, c.k, /*share_tokens=*/0);
                std::vector<float> x = hip_test::rand_vec(rng, size_t(M) * c.H, -1.f, 1.f);
                DeviceBuffer bIds = push(d, ids.data(), ids.size() * 4, "bm.ids");
                DeviceBuffer bRw = push(d, rw.data(), rw.size() * 4, "bm.rw");
                DeviceBuffer bX = push(d, x.data(), x.size() * 4, "bm.x");
                DeviceBuffer bY = d.alloc(size_t(M) * c.H * 4, "bm.y", MemClass::Workspace);
                const ember::kern::MoEScratchLayout lay =
                    ember::kern::moe_scratch_layout(M, c.k, c.H, c.F);
                DeviceBuffer bScr = d.alloc(lay.total_bytes, "bm.scratch", MemClass::Workspace);

                hipEvent_t e0, e1;
                chk(hipEventCreate(&e0));
                chk(hipEventCreate(&e1));
                for (int rep = 0; rep < 9; ++rep) {
                    chk(hipEventRecord(e0, static_cast<hipStream_t>(st)));
                    ember::kern::moe_block(d, st, et, GgmlType::Q8_0, bslots.dev, bIds.dev,
                                           bRw.dev, bX.dev, bwsg.dev, bY.dev, bScr.dev, M, c.E,
                                           c.k, c.H, c.F);
                    chk(hipEventRecord(e1, static_cast<hipStream_t>(st)));
                    chk(hipEventSynchronize(e1));
                    if (rep < 2) continue;
                    float ms = 0.f;
                    chk(hipEventElapsedTime(&ms, e0, e1));
                    std::printf(
                        "JSON {\"area\":\"moe\",\"model\":\"%s\",\"expert_type\":\"%s\","
                        "\"shared_type\":\"Q8_0\",\"M\":%u,\"E\":%u,\"k\":%u,\"H\":%u,\"F\":%u,"
                        "\"us\":%.2f}\n",
                        c.tag, qgen::name(et), M, c.E, c.k, c.H, c.F, double(ms) * 1000.0);
                }
                chk(hipEventDestroy(e0));
                chk(hipEventDestroy(e1));
                d.free(bIds);
                d.free(bRw);
                d.free(bX);
                d.free(bY);
                d.free(bScr);
            }

            // Cold-L3 M=1 latency for NVFP4/Q8_0: rotate across disjoint routed expert sets
            // (covering all E experts >= 450 MiB) + ring of shared experts (>= 160 MiB) so
            // every timed call reads cold weights from VRAM.
            if (et == GgmlType::NVFP4) {
                const uint32_t nsets = c.E / c.k; // 32 for 35B, 51 for Flash
                const uint64_t sh_gu_bytes = qgen::packed_bytes(GgmlType::Q8_0, c.F, c.H);
                const uint64_t sh_dn_bytes = qgen::packed_bytes(GgmlType::Q8_0, c.H, c.F);
                const uint64_t sh_one_bytes = 2 * sh_gu_bytes + sh_dn_bytes;
                const uint32_t nsh = std::max<uint32_t>(
                    nsets, uint32_t((160ull * 1024 * 1024 + sh_one_bytes - 1) / sh_one_bytes));
                DeviceBuffer bsh_g_ring = d.alloc(uint64_t(nsh) * sh_gu_bytes, "bm.shgr", MemClass::Weights);
                DeviceBuffer bsh_u_ring = d.alloc(uint64_t(nsh) * sh_gu_bytes, "bm.shur", MemClass::Weights);
                DeviceBuffer bsh_d_ring = d.alloc(uint64_t(nsh) * sh_dn_bytes, "bm.shdr", MemClass::Weights);
                for (uint32_t si = 0; si < nsh; ++si) {
                    d.memcpy_h2d(static_cast<uint8_t*>(bsh_g_ring.dev) + uint64_t(si) * sh_gu_bytes,
                                 w.sh_gate.data(), sh_gu_bytes);
                    d.memcpy_h2d(static_cast<uint8_t*>(bsh_u_ring.dev) + uint64_t(si) * sh_gu_bytes,
                                 w.sh_up.data(), sh_gu_bytes);
                    d.memcpy_h2d(static_cast<uint8_t*>(bsh_d_ring.dev) + uint64_t(si) * sh_dn_bytes,
                                 w.sh_down.data(), sh_dn_bytes);
                }

                std::vector<DeviceBuffer> ring_slots(nsets), ring_ids(nsets);
                for (uint32_t s_idx = 0; s_idx < nsets; ++s_idx) {
                    std::vector<MoESlot> sl = slots;
                    sl[c.E].gate = static_cast<const uint8_t*>(bsh_g_ring.dev) +
                                   uint64_t(s_idx % nsh) * sh_gu_bytes;
                    sl[c.E].up = static_cast<const uint8_t*>(bsh_u_ring.dev) +
                                 uint64_t(s_idx % nsh) * sh_gu_bytes;
                    sl[c.E].down = static_cast<const uint8_t*>(bsh_d_ring.dev) +
                                   uint64_t(s_idx % nsh) * sh_dn_bytes;
                    ring_slots[s_idx] = push(d, sl.data(), sl.size() * sizeof(MoESlot), "bm.rsl");
                    std::vector<int32_t> id_set(c.k);
                    for (uint32_t j = 0; j < c.k; ++j) id_set[j] = int32_t(s_idx * c.k + j);
                    ring_ids[s_idx] = push(d, id_set.data(), id_set.size() * 4, "bm.rids");
                }
                std::vector<float> rw1(c.k, 1.0f / float(c.k));
                std::vector<float> x1 = hip_test::rand_vec(rng, c.H, -1.f, 1.f);
                DeviceBuffer bRw1 = push(d, rw1.data(), rw1.size() * 4, "bm.crw");
                DeviceBuffer bX1 = push(d, x1.data(), x1.size() * 4, "bm.cx");
                DeviceBuffer bY1 = d.alloc(size_t(c.H) * 4, "bm.cy", MemClass::Workspace);
                const auto lay1 = ember::kern::moe_scratch_layout(1u, c.k, c.H, c.F);
                DeviceBuffer bScr1 = d.alloc(lay1.total_bytes, "bm.cscr", MemClass::Workspace);

                // Warmup 2 calls, then time nsets back-to-back calls (pipelined) and per-call
                for (uint32_t wrep = 0; wrep < 2u; ++wrep) {
                    ember::kern::moe_block(d, st, et, GgmlType::Q8_0, ring_slots[wrep % nsets].dev,
                                           ring_ids[wrep % nsets].dev, bRw1.dev, bX1.dev, bwsg.dev,
                                           bY1.dev, bScr1.dev, 1u, c.E, c.k, c.H, c.F);
                }
                d.sync_stream(st);
                hipEvent_t e0, e1;
                chk(hipEventCreate(&e0));
                chk(hipEventCreate(&e1));
                chk(hipEventRecord(e0, static_cast<hipStream_t>(st)));
                for (uint32_t r_idx = 0; r_idx < nsets; ++r_idx) {
                    ember::kern::moe_block(d, st, et, GgmlType::Q8_0, ring_slots[r_idx].dev,
                                           ring_ids[r_idx].dev, bRw1.dev, bX1.dev, bwsg.dev,
                                           bY1.dev, bScr1.dev, 1u, c.E, c.k, c.H, c.F);
                }
                chk(hipEventRecord(e1, static_cast<hipStream_t>(st)));
                chk(hipEventSynchronize(e1));
                float total_ms = 0.f;
                chk(hipEventElapsedTime(&total_ms, e0, e1));
                const double cold_us = double(total_ms) * 1000.0 / double(nsets);
                const double w_bytes =
                    double(c.k) * double(2 * qgen::packed_bytes(et, c.F, c.H) +
                                         qgen::packed_bytes(et, c.H, c.F)) +
                    double(sh_one_bytes);
                const double bw_gbps = w_bytes / (cold_us * 1e3);
                std::printf(
                    "JSON {\"area\":\"moe_cold_l3\",\"model\":\"%s\",\"expert_type\":\"%s\","
                    "\"shared_type\":\"Q8_0\",\"M\":1,\"nsets\":%u,\"us_per_layer\":%.2f,"
                    "\"w_mib\":%.2f,\"bw_gbps\":%.1f}\n",
                    c.tag, qgen::name(et), nsets, cold_us, w_bytes / (1024.0 * 1024.0), bw_gbps);
                chk(hipEventDestroy(e0));
                chk(hipEventDestroy(e1));
                for (auto& b : ring_slots) d.free(b);
                for (auto& b : ring_ids) d.free(b);
                d.free(bsh_g_ring);
                d.free(bsh_u_ring);
                d.free(bsh_d_ring);
                d.free(bRw1);
                d.free(bX1);
                d.free(bY1);
                d.free(bScr1);
            }

            for (auto* b : {&bslots, &bg, &bu, &bd, &bsg, &bsu, &bsd, &bwsg}) d.free(*b);
            if (bside_g.dev != nullptr) d.free(bside_g);
            if (bside_u.dev != nullptr) d.free(bside_u);
            if (bside_d.dev != nullptr) d.free(bside_d);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    std::printf("ember P1b-B MoE tests\n");
    auto d = Device::open();
    std::printf("%s", d->probe_report().c_str());
    if (d->is_null()) {
        std::fprintf(stderr, "FAIL: no GPU device\n");
        return 2;
    }
    StreamHandle st = d->make_stream();

    if (bench) {
        bench_moe(*d, st);
    } else {
        test_moe_core(*d, st);
        test_moe_fused_all_combos(*d, st);
        test_moe_slots(*d, st);
        test_moe_router_fed(*d, st);
        test_moe_determinism(*d, st);
        test_ngram_h2d(*d, st);
    }

    d->destroy_stream(st);
    std::printf("%s: P1b-B MoE suite, %d failure%s\n",
                ember_test::failures() == 0 ? "PASS" : "FAIL", ember_test::failures(),
                ember_test::failures() == 1 ? "" : "s");
    return ember_test::failures() == 0 ? 0 : 1;
}
