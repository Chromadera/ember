// Paged token pool + per-slot state tests (P1a, item 3). The layout
// assertions pin the DESIGN 4.3 table (35B: bf16 20.6 KiB/token, Q8
// 11.25 KiB, NVFP4 6.25 KiB; full 512K pool 10.3 GiB; per-slot state
// ~66 MB 35B / ~118 MB Flash). Pool behaviour (append/rollback/share,
// arena interplay) runs on the null device; tests/hip repeats the
// mechanics on the real GPU.
#include "ember/arena.h"
#include "ember/kv_pool.h"
#include "ember/model_spec.h"
#include "ember/runtime.h"

#include "harness.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using ember::GgufKV;
using ember::GgufValue;
using ember::KvLayout;
using ember::KvType;
using ember::ModelSpec;

GgufValue v_u64(uint64_t x) {
    GgufValue v;
    v.type = ember::GgufValueType::UINT64;
    v.u = x;
    v.f = double(x);
    return v;
}
GgufValue v_f64(double x) {
    GgufValue v;
    v.type = ember::GgufValueType::FLOAT64;
    v.f = x;
    return v;
}
GgufValue v_str(const std::string& s) {
    GgufValue v;
    v.type = ember::GgufValueType::STRING;
    v.s = s;
    return v;
}
GgufValue v_arr_u64(const std::vector<uint64_t>& xs) {
    GgufValue v;
    v.type = ember::GgufValueType::ARRAY;
    v.array_type = ember::GgufValueType::UINT64;
    for (uint64_t x : xs) v.arr.push_back(v_u64(x));
    return v;
}
GgufValue v_arr_str(const std::vector<std::string>& xs) {
    GgufValue v;
    v.type = ember::GgufValueType::ARRAY;
    v.array_type = ember::GgufValueType::STRING;
    for (const auto& x : xs) v.arr.push_back(v_str(x));
    return v;
}
void kv(std::vector<GgufKV>& out, const std::string& k, GgufValue v) {
    out.push_back(GgufKV{k, std::move(v)});
}

// Common KV-set builder for a qwen4exp spec (shape parameters supplied by
// the callers; PLE optional).
std::vector<GgufKV> shape_kv(uint32_t layers, uint32_t H, uint32_t q_heads, uint32_t kv_heads,
                             uint32_t head_dim, uint32_t idx_heads, uint32_t idx_dim,
                             uint32_t gdn_qk, uint32_t gdn_v, uint32_t gdn_dim,
                             uint32_t experts, uint32_t topk, uint32_t F, uint32_t Fs,
                             uint32_t hc_streams, uint32_t hc_lr, bool ple, uint32_t vocab,
                             uint32_t interval) {
    const std::string A = "qwen4exp";
    std::vector<GgufKV> k;
    kv(k, "general.architecture", v_str("qwen4exp"));
    kv(k, A + ".block_count", v_u64(layers));
    kv(k, A + ".embedding_length", v_u64(H));
    kv(k, A + ".context_length", v_u64(1048576));
    kv(k, A + ".attention.layer_norm_rms_epsilon", v_f64(1e-6));
    kv(k, A + ".attention.head_count", v_u64(q_heads));
    kv(k, A + ".attention.head_count_kv", v_u64(kv_heads));
    kv(k, A + ".attention.key_length", v_u64(head_dim));
    kv(k, A + ".attention.value_length", v_u64(head_dim));
    kv(k, A + ".attention.indexer.head_count", v_u64(idx_heads));
    kv(k, A + ".attention.indexer.key_length", v_u64(idx_dim));
    kv(k, A + ".attention.indexer.top_k", v_u64(2048));
    kv(k, A + ".rope.dimension_count", v_u64(64));
    kv(k, A + ".rope.freq_base", v_f64(10000000.0));
    kv(k, A + ".rope.dimension_sections", v_arr_u64({11, 11, 10, 0}));
    kv(k, A + ".ssm.state_size", v_u64(gdn_dim));
    kv(k, A + ".ssm.group_count", v_u64(gdn_qk));
    kv(k, A + ".ssm.time_step_rank", v_u64(gdn_v));
    kv(k, A + ".ssm.conv_kernel", v_u64(4));
    kv(k, A + ".expert_count", v_u64(experts));
    kv(k, A + ".expert_used_count", v_u64(topk));
    kv(k, A + ".expert_feed_forward_length", v_u64(F));
    kv(k, A + ".expert_shared_feed_forward_length", v_u64(Fs));
    kv(k, A + ".hyper_connection.count", v_u64(hc_streams));
    kv(k, A + ".hyper_connection.low_rank", v_u64(hc_lr));
    {
        std::vector<uint64_t> ratios(layers, 0);
        for (uint32_t i = interval - 1; i < layers; i += interval) ratios[i] = 4;
        kv(k, A + ".attention.compress_ratios", v_arr_u64(ratios));
    }
    kv(k, A + ".full_attention_interval", v_u64(interval));
    if (ple) {
        const uint32_t ngram = 3;
        const uint32_t heads_per_ngram = 8;
        const uint32_t n_heads = (ngram - 1) * heads_per_ngram;
        kv(k, A + ".ple.layers", v_arr_u64({1}));
        kv(k, A + ".ple.ngram_size", v_u64(ngram));
        kv(k, A + ".ple.heads_per_ngram", v_u64(heads_per_ngram));
        kv(k, A + ".ple.conv_kernel", v_u64(4));
        kv(k, A + ".ple.eos_token_id", v_u64(248044));
        kv(k, A + ".embedding_length_per_layer_input", v_u64(H / n_heads));
        kv(k, A + ".ple.layer_multipliers",
           v_arr_u64({23703573157769, 20109073645365, 8052911324071}));
        std::vector<uint64_t> offs, voc;
        for (uint64_t h = 0; h < n_heads; ++h) {
            offs.push_back(h * 10000003);
            voc.push_back(10000003);
        }
        kv(k, A + ".ple.head_offsets", v_arr_u64(offs));
        kv(k, A + ".ple.head_vocab_sizes", v_arr_u64(voc));
    }
    kv(k, "tokenizer.ggml.tokens", v_arr_str(std::vector<std::string>(vocab, "<x>")));
    kv(k, "tokenizer.ggml.eos_token_id", v_u64(248046));
    kv(k, "tokenizer.ggml.bos_token_id", v_u64(248044));
    return k;
}

// Qwen4-35B-A3B (docs/DESIGN.md 2): H=2048, 40 layers (10 QSA), 16/2 QSA
// heads x 256, indexer 4x128, GDN 16/48... wait: 35B GDN is 16 QK / 32 V.
ModelSpec spec_35b() {
    auto k = shape_kv(/*layers=*/40, /*H=*/2048, /*q=*/16, /*kv=*/2, /*hd=*/256,
                      /*idx_heads=*/4, /*idx_dim=*/128, /*gdn_qk=*/16, /*gdn_v=*/32,
                      /*gdn_dim=*/128, /*experts=*/256, /*topk=*/8, /*F=*/512, /*Fs=*/512,
                      /*hc=*/4, /*hc_lr=*/256, /*ple=*/true, /*vocab=*/248320, /*interval=*/4);
    return ember::build_model_spec(k, nullptr);
}

// Qwen3.8-Flash-Next: H=2560, 48 layers (12 QSA), 24/2 heads x 256, GDN
// 16 QK / 48 V, experts 512 top-10, F 640, HC low rank 320.
ModelSpec spec_flash() {
    auto k = shape_kv(/*layers=*/48, /*H=*/2560, /*q=*/24, /*kv=*/2, /*hd=*/256,
                      /*idx_heads=*/4, /*idx_dim=*/128, /*gdn_qk=*/16, /*gdn_v=*/48,
                      /*gdn_dim=*/128, /*experts=*/512, /*topk=*/10, /*F=*/640, /*Fs=*/640,
                      /*hc=*/4, /*hc_lr=*/320, /*ple=*/true, /*vocab=*/248320, /*interval=*/4);
    return ember::build_model_spec(k, nullptr);
}

EMBER_TEST(kv_layout_matches_design_table) {
    const ModelSpec s35 = spec_35b();
    // 35B: 10 QSA layers, kv 2x256 + v 2x256 elems
    const KvLayout bf = ember::kv_layout_for(s35, KvType::BF16);
    ember_test::expect_eq(bf.bytes_per_token(), uint64_t(21120), "35B bf16 B/token");
    ember_test::expect_near(double(bf.bytes_per_token()) / 1024.0, 20.625, 0.001,
                             "DESIGN 4.3 row: 20.6 KiB");
    ember_test::expect_eq(bf.page_tokens, uint64_t(256), "QSA_PAGE");
    ember_test::expect_eq(bf.blocks_per_page, uint64_t(64), "64 indexer blocks/page");
    ember_test::expect_eq(bf.page_bytes, uint64_t(21120) * 256, "page bytes");
    // full 512K pool
    const double pool_gib = double(bf.bytes_per_token()) * 524288.0 / (1024.0 * 1024.0 * 1024.0);
    ember_test::expect_near(pool_gib, 10.31, 0.01, "DESIGN 4.3: full pool 10.3 GiB");

    const KvLayout q8 = ember::kv_layout_for(s35, KvType::Q8);
    ember_test::expect_eq(q8.bytes_per_token(), uint64_t(11520), "35B q8 B/token");
    ember_test::expect_near(double(q8.bytes_per_token()) / 1024.0, 11.25, 0.001,
                             "DESIGN row: 11.25 KiB");
    const KvLayout nv = ember::kv_layout_for(s35, KvType::NVFP4);
    ember_test::expect_eq(nv.bytes_per_token(), uint64_t(6400), "35B nvfp4 B/token");
    ember_test::expect_near(double(nv.bytes_per_token()) / 1024.0, 6.25, 0.001,
                             "DESIGN row: 6.25 KiB");
    ember_test::expect_eq(uint64_t(nv.bkey_rec_bytes), uint64_t(256), "bf16 block key = 128 x 2 B");
    // int8 block keys: 128 int8 codes + fp32 scale, padded to 144 B -> 64 blocks x 144 B
    // = 9216 B/layer/page = 36 B/token/layer (vs 64) -> 6400 - 10 x 28 = 6120 B/token.
    const KvLayout nv8 = ember::kv_layout_for(s35, KvType::NVFP4, /*bkey_int8=*/true);
    ember_test::expect_eq(uint64_t(nv8.bkey_rec_bytes), uint64_t(144), "int8 block key = 144 B");
    ember_test::expect_eq(uint64_t(ember::kv_bkey_scale_off(128)), uint64_t(128), "int8 scale at +128");
    ember_test::expect_eq(nv8.bytes_per_token(), uint64_t(6120), "35B nvfp4 + int8 keys B/token");
    ember_test::expect_eq(nv8.page_bytes, uint64_t(6120) * 256, "int8-key page bytes");

    // Flash: 12 QSA layers, same per-layer dims
    const ModelSpec sf = spec_flash();
    const KvLayout fbf = ember::kv_layout_for(sf, KvType::BF16);
    ember_test::expect_eq(fbf.bytes_per_token(), uint64_t(25344), "Flash bf16 B/token");
    ember_test::expect_near(double(fbf.bytes_per_token()) / 1024.0, 24.75, 0.001,
                             "DESIGN row: 24.75 KiB");
    const double flash_pool = double(fbf.bytes_per_token()) * 262144.0 / (1024.0 * 1024.0 * 1024.0);
    ember_test::expect_near(flash_pool, 6.19, 0.01, "DESIGN row: Flash 256K pool 6.19 GiB");
}

EMBER_TEST(slot_state_layout_matches_design) {
    // 35B: ~66 MB per slot (DESIGN 4.3); the GDN state dominates. The MTP
    // double-buffer is "plus one of the same size" in DESIGN, so it is
    // excluded from the 66 MB figure but included in total_bytes.
    const ember::SlotStateLayout l35 = ember::slot_state_layout_for(spec_35b());
    const double mb35 = double(l35.total_bytes - l35.mtp_gdn_state_bytes) / 1e6;
    ember_test::expect_near(mb35, 66.2, 0.5, "35B per-slot state ~66 MB");
    ember_test::expect_eq(l35.gdn_state_bytes,
                          uint64_t(30) * 32 * 128 * 128 * 4, "35B GDN state bytes");
    ember_test::expect_eq(l35.ple_conv_len, 9u, "PLE conv state 9 tokens");
    ember_test::expect_eq(l35.ple_hist_len, 2u, "PLE token history 2");

    // Flash: ~118 MB per slot
    const ember::SlotStateLayout lf = ember::slot_state_layout_for(spec_flash());
    const double mbf = double(lf.total_bytes - lf.mtp_gdn_state_bytes) / 1e6;
    ember_test::expect_near(mbf, 118.0, 0.5, "Flash per-slot state ~118 MB");
    ember_test::expect_eq(lf.gdn_state_bytes,
                          uint64_t(36) * 48 * 128 * 128 * 4, "Flash GDN state bytes");
    // MTP double buffers match GDN state and open_keys exactly
    ember_test::expect_eq(lf.mtp_gdn_state_bytes, lf.gdn_state_bytes, "MTP buffer size");
    ember_test::expect_eq(lf.mtp_open_keys_bytes, lf.open_keys_bytes, "MTP open_keys buffer size");
    ember_test::expect_eq(lf.mtp_open_keys_bytes,
                          uint64_t(12) * 3 * 128 * 2, "Flash open_keys shadow bytes");
    // sections do not overlap
    ember_test::expect_true(lf.gdn_state_off + lf.gdn_state_bytes <= lf.total_bytes, "fits");
    ember_test::expect_true(lf.mtp_gdn_state_off + lf.mtp_gdn_state_bytes <= lf.total_bytes,
                            "mtp fits");
    ember_test::expect_true(lf.open_keys_off + lf.open_keys_bytes <= lf.mtp_open_keys_off,
                            "open keys before mtp shadow");
    ember_test::expect_true(lf.mtp_open_keys_off + lf.mtp_open_keys_bytes <= lf.total_bytes,
                            "mtp open keys fit");
}

// A tiny spec for behaviour tests: page = (kv + bkeys) small enough that a
// 4 KiB granule holds one page.
ModelSpec spec_tiny() {
    auto k = shape_kv(/*layers=*/8, /*H=*/64, /*q=*/2, /*kv=*/1, /*hd=*/32,
                      /*idx_heads=*/2, /*idx_dim=*/16, /*gdn_qk=*/2, /*gdn_v=*/3,
                      /*gdn_dim=*/16, /*experts=*/8, /*topk=*/2, /*F=*/16, /*Fs=*/16,
                      /*hc=*/4, /*hc_lr=*/8, /*ple=*/true, /*vocab=*/8, /*interval=*/4);
    return ember::build_model_spec(k, nullptr);
}

using ember::ArenaConfig;
using ember::TokenPool;
using ember::VramArena;

ArenaConfig pool_cfg(uint64_t n_gran) {
    ArenaConfig c;
    // the tiny spec's page is 69632 B, so one 128 KiB granule holds a page
    c.granule_bytes = 128ull << 10;
    c.n_granules = n_gran;
    return c;
}

EMBER_TEST(pool_append_rollback_free) {
    auto dev = ember::rt::Device::open_null();
    const ModelSpec s = spec_tiny();
    const KvLayout lay = ember::kv_layout_for(s, KvType::BF16);
    ember_test::expect_eq(lay.page_granules(128ull << 10), uint64_t(1), "tiny page = 1 granule");

    VramArena arena(*dev, pool_cfg(16), "pool_arena");
    TokenPool::Config pc;
    pc.kv = KvType::BF16;
    pc.n_slots = 2;
    pc.max_ctx_tokens = 16 * 256; // 16 pages of budget
    TokenPool pool(*dev, arena, s, pc);

    ember_test::expect_true(pool.append(0, 600), "append 600");
    ember_test::expect_eq(pool.pos(0), uint64_t(600), "pos");
    ember_test::expect_eq_i(pool.page_base(0, 0), 0, "first page at granule 0");
    ember_test::expect_eq_i(pool.page_base(0, 1), 1, "second page");
    ember_test::expect_eq_i(pool.page_base(0, 2), 2, "third page");
    ember_test::expect_eq_i(pool.page_base(0, 3), -1, "no fourth page yet");
    ember_test::expect_eq(arena.stats().kv_granules, uint64_t(3), "arena kv granules");

    // rollback into the second page: page 2 freed, page 1 stays (partial)
    pool.rollback(0, 300);
    ember_test::expect_eq(pool.pos(0), uint64_t(300), "rolled back");
    ember_test::expect_eq_i(pool.page_base(0, 2), -1, "page 2 freed");
    ember_test::expect_true(pool.page_base(0, 1) >= 0, "page 1 kept");
    ember_test::expect_eq(arena.stats().kv_granules, uint64_t(2), "one granule back");

    // re-append: refills page 1 (no new alloc), then page 2 again
    ember_test::expect_true(pool.append(0, 300), "append again");
    ember_test::expect_eq(pool.pos(0), uint64_t(600), "pos again");
    ember_test::expect_true(pool.page_base(0, 2) >= 0, "page 2 reallocated");
    ember_test::expect_eq(arena.stats().kv_granules, uint64_t(3), "back to 3");

    // free_slot returns everything
    pool.free_slot(0);
    ember_test::expect_eq(pool.pos(0), uint64_t(0), "pos reset");
    ember_test::expect_eq(arena.stats().kv_granules, uint64_t(0), "arena empty again");
    ember_test::expect_eq(arena.stats().free_granules, uint64_t(16), "all granules free");
}

EMBER_TEST(pool_append_fails_cleanly_when_full) {
    auto dev = ember::rt::Device::open_null();
    const ModelSpec s = spec_tiny();
    VramArena arena(*dev, pool_cfg(2), "small_arena"); // room for 2 pages
    TokenPool::Config pc;
    pc.kv = KvType::BF16;
    pc.n_slots = 1;
    pc.max_ctx_tokens = 4096; // budget larger than the arena on purpose
    TokenPool pool(*dev, arena, s, pc);

    ember_test::expect_true(pool.append(0, 500), "two pages fit");
    ember_test::expect_true(!pool.append(0, 100), "third page does not");
    ember_test::expect_eq(pool.pos(0), uint64_t(500), "pos unchanged after failure");
    ember_test::expect_eq_i(pool.page_base(0, 2), -1, "no phantom page");
    ember_test::expect_eq(arena.stats().kv_granules, uint64_t(2), "arena unchanged");
}

EMBER_TEST(pool_share_prefix_refcounts) {
    auto dev = ember::rt::Device::open_null();
    const ModelSpec s = spec_tiny();
    VramArena arena(*dev, pool_cfg(8), "share_arena");
    TokenPool::Config pc;
    pc.kv = KvType::BF16;
    pc.n_slots = 2;
    pc.max_ctx_tokens = 8 * 256;
    TokenPool pool(*dev, arena, s, pc);

    ember_test::expect_true(pool.append(0, 600), "slot0 600 tokens");
    const int32_t p0 = pool.page_base(0, 0);
    const int32_t p1 = pool.page_base(0, 1);

    // share the complete pages below 600: pages 0 and 1 (tokens 0..511)
    const uint64_t shared = pool.share_prefix(1, 0, 600);
    ember_test::expect_eq(shared, uint64_t(512), "two whole pages shared");
    ember_test::expect_eq(pool.pos(1), uint64_t(512), "dst pos at the page boundary");
    ember_test::expect_eq_i(pool.page_base(1, 0), p0, "same granule");
    ember_test::expect_eq_i(pool.page_base(1, 1), p1, "same granule");
    ember_test::expect_eq(pool.page_refcount(p0), 2u, "refcount 2");
    ember_test::expect_eq(pool.page_refcount(p1), 2u, "refcount 2");
    ember_test::expect_eq(arena.stats().kv_granules, uint64_t(3), "no extra granules");

    // dst continues on its own pages
    ember_test::expect_true(pool.append(1, 100), "dst appends the tail");
    ember_test::expect_eq(pool.pos(1), uint64_t(612), "dst pos");
    ember_test::expect_true(pool.page_base(1, 2) >= 0, "dst own page 2");

    // freeing the source keeps the shared pages alive for dst
    pool.free_slot(0);
    ember_test::expect_eq(pool.page_refcount(p0), 1u, "refcount drops to 1");
    ember_test::expect_eq_i(pool.page_base(1, 0), p0, "dst still has page 0");
    ember_test::expect_eq(arena.stats().kv_granules, uint64_t(3), "nothing freed yet");
    pool.free_slot(1);
    ember_test::expect_eq(arena.stats().kv_granules, uint64_t(0), "all freed at the end");
}

// Concurrency Phase 2: a forked slot that appends past the shared prefix, MTP-style
// verify-then-rollback on both slots, and frees in either order never touch the other
// slot's pages; page_stats/shared_pages report the sharing; rolling back INTO a still
// shared page and appending is refused (it would write into the other slot's KV).
EMBER_TEST(pool_share_prefix_rollback_free_safety) {
    auto dev = ember::rt::Device::open_null();
    const ModelSpec s = spec_tiny();
    VramArena arena(*dev, pool_cfg(16), "share_rb_arena");
    TokenPool::Config pc;
    pc.kv = KvType::BF16;
    pc.n_slots = 3;
    pc.max_ctx_tokens = 16 * 256;
    TokenPool pool(*dev, arena, s, pc);

    ember_test::expect_true(pool.append(0, 700), "src 700 tokens");
    const int32_t p0 = pool.page_base(0, 0);
    const int32_t p1 = pool.page_base(0, 1);
    const int32_t p2 = pool.page_base(0, 2); // src's private partial page
    const uint64_t granules0 = arena.stats().kv_granules;

    // two forks of the same 512-token prefix: zero new pages
    ember_test::expect_eq(pool.share_prefix(1, 0, 512), uint64_t(512), "fork 1");
    ember_test::expect_eq(pool.share_prefix(2, 0, 512), uint64_t(512), "fork 2");
    ember_test::expect_eq(arena.stats().kv_granules, granules0, "forks allocate nothing");
    ember_test::expect_eq(pool.page_refcount(p0), 3u, "p0 refcount 3");
    ember_test::expect_eq(pool.page_refcount(p1), 3u, "p1 refcount 3");
    ember_test::expect_eq(pool.page_refcount(p2), 1u, "src tail page private");
    {
        const TokenPool::PageStats st = pool.page_stats();
        ember_test::expect_eq(st.pages, 3u, "3 distinct pages");
        ember_test::expect_eq(st.shared_pages, 2u, "2 shared pages");
        ember_test::expect_eq(st.slot_refs, 7u, "3 + 3 + 1 references");
        ember_test::expect_eq(pool.shared_pages(1), 2u, "fork 1 shares 2 pages");
        ember_test::expect_eq(pool.shared_pages(0), 2u, "src shares 2 pages");
    }

    // MTP-style verify on fork 1: append 4 (a fresh private page), roll back to 513
    ember_test::expect_true(pool.append(1, 4), "fork1 verify window");
    const int32_t f1p2 = pool.page_base(1, 2);
    ember_test::expect_true(f1p2 >= 0 && f1p2 != p2, "fork1 own page 2");
    pool.rollback(1, 513);
    ember_test::expect_eq(pool.page_refcount(p0), 3u, "rollback keeps shared p0");
    ember_test::expect_eq(pool.page_refcount(p1), 3u, "rollback keeps shared p1");
    ember_test::expect_eq_i(pool.page_base(1, 2), f1p2, "partial private page kept");
    // rollback exactly to the shared boundary drops only the private page
    pool.rollback(1, 512);
    ember_test::expect_eq_i(pool.page_base(1, 2), -1, "private page dropped");
    ember_test::expect_eq(pool.page_refcount(p1), 3u, "shared p1 untouched");
    ember_test::expect_true(pool.append(1, 300), "fork1 regrows");

    // src verify/rollback in its own tail never drops shared pages
    ember_test::expect_true(pool.append(0, 4), "src verify");
    pool.rollback(0, 701);
    ember_test::expect_eq(pool.page_refcount(p0), 3u, "src rollback keeps p0");
    ember_test::expect_eq_i(pool.page_base(0, 2), p2, "src tail kept");

    // Rolling back INTO a shared page, then appending, is refused (never corrupt src/fork2)
    pool.rollback(2, 300);
    ember_test::expect_eq(pool.page_refcount(p1), 3u, "partial shared page still referenced");
    bool threw = false;
    try {
        (void)pool.append(2, 1);
    } catch (const std::logic_error&) {
        threw = true;
    }
    ember_test::expect_true(threw, "append into a shared page throws");
    ember_test::expect_eq(pool.pos(2), uint64_t(300), "refused append leaves pos");
    pool.rollback(2, 256); // to a page boundary: drops its reference to p1 only
    ember_test::expect_eq(pool.page_refcount(p1), 2u, "fork2 released p1");
    ember_test::expect_true(pool.append(2, 10), "fork2 appends onto a fresh page");
    ember_test::expect_true(pool.page_base(2, 1) != p1, "fresh page, not the shared one");

    // free in mixed order: shared pages live until the last reference goes
    pool.free_slot(0);
    ember_test::expect_eq(pool.page_refcount(p0), 2u, "p0 after src free");
    ember_test::expect_eq(pool.page_refcount(p1), 1u, "p1 after src free");
    pool.free_slot(2);
    ember_test::expect_eq(pool.page_refcount(p0), 1u, "p0 after fork2 free");
    ember_test::expect_eq_i(pool.page_base(1, 0), p0, "fork1 still maps p0");
    pool.free_slot(1);
    ember_test::expect_eq(arena.stats().kv_granules, uint64_t(0), "everything freed");
    ember_test::expect_eq(pool.page_stats().pages, 0u, "no live pages");
}

EMBER_TEST(pool_pages_from_kv_only_arena) {
    auto dev = ember::rt::Device::open_null();
    const ModelSpec s = spec_tiny();
    ArenaConfig ac = pool_cfg(10);
    VramArena arena(*dev, ac, "kv_arena");
    TokenPool::Config pc;
    pc.kv = KvType::BF16;
    pc.n_slots = 1;
    pc.max_ctx_tokens = 10 * 256;
    TokenPool pool(*dev, arena, s, pc);

    // append 600 tokens: 3 pages carved from the arena's free granules
    ember_test::expect_true(pool.append(0, 600), "append");
    auto st = arena.stats();
    ember_test::expect_eq(st.kv_granules, uint64_t(3), "3 pages");
    ember_test::expect_eq(st.free_granules, uint64_t(7), "7 granules left");

    pool.free_slot(0);
    ember_test::expect_eq(arena.stats().kv_granules, uint64_t(0), "pages freed");
    ember_test::expect_eq(arena.stats().free_granules, uint64_t(10), "granules back in pool");
    ember_test::expect_true(pool.append(0, 600), "freed granules reusable");
}

EMBER_TEST(slotstates_mtp_double_buffer) {
    auto dev = ember::rt::Device::open_null();
    const ModelSpec s = spec_tiny();
    ember::SlotStates states(*dev, s, /*n_slots=*/3);

    const ember::SlotStateLayout& lay = states.layout();
    ember_test::expect_eq(states.n_slots(), 3u, "slots");
    ember_test::expect_eq(states.slot_bytes(), lay.total_bytes, "slot size");
    // fill slot 1's GDN state with a pattern, snapshot to MTP, clobber the
    // live state, restore, verify (null device: direct memory)
    uint8_t* base = states.slot_ptr(1);
    uint8_t* gdn = base + lay.gdn_state_off;
    uint8_t* mtp = base + lay.mtp_gdn_state_off;
    for (uint64_t i = 0; i < lay.gdn_state_bytes; ++i) gdn[i] = uint8_t(i & 0xFF);
    std::memset(mtp, 0, size_t(lay.mtp_gdn_state_bytes));
    states.gdn_snapshot_to_mtp(1);
    ember_test::expect_true(std::memcmp(gdn, mtp, size_t(lay.gdn_state_bytes)) == 0,
                            "snapshot copied");
    std::memset(gdn, 0x5A, size_t(lay.gdn_state_bytes));
    states.gdn_restore_from_mtp(1);
    bool ok = true;
    for (uint64_t i = 0; i < lay.gdn_state_bytes; ++i) {
        ok = ok && gdn[i] == uint8_t(i & 0xFF);
    }
    ember_test::expect_true(ok, "restore brought the bits back");

    // Also test open_keys shadow snapshot & restore
    uint8_t* ok_live = base + lay.open_keys_off;
    uint8_t* ok_mtp = base + lay.mtp_open_keys_off;
    for (uint64_t i = 0; i < lay.open_keys_bytes; ++i) {
        ok_live[i] = uint8_t((i * 7 + 3) & 0xFF);
    }
    std::memset(ok_mtp, 0, size_t(lay.mtp_open_keys_bytes));
    states.open_keys_snapshot_to_mtp(1);
    ember_test::expect_true(std::memcmp(ok_live, ok_mtp, size_t(lay.open_keys_bytes)) == 0,
                            "open_keys snapshot copied");
    std::memset(ok_live, 0xA3, size_t(lay.open_keys_bytes));
    states.open_keys_restore_from_mtp(1);
    bool ok_restored = true;
    for (uint64_t i = 0; i < lay.open_keys_bytes; ++i) {
        ok_restored = ok_restored && ok_live[i] == uint8_t((i * 7 + 3) & 0xFF);
    }
    ember_test::expect_true(ok_restored, "open_keys restore brought the bits back");

    // slot 2 untouched
    uint8_t* gdn2 = states.slot_ptr(2) + lay.gdn_state_off;
    ember_test::expect_true(gdn2 != gdn, "per-slot storage");
    uint8_t* ok2 = states.slot_ptr(2) + lay.open_keys_off;
    ember_test::expect_true(ok2 != ok_live, "per-slot open_keys storage");
}

EMBER_TEST(slot_state_layout_without_mtp) {
    // with_mtp == false drops exactly the two MTP shadows: 60 MiB/slot on the 35B
    // (GDN double buffer) and ~108 MiB/slot on Flash-Next.
    for (int m = 0; m < 2; ++m) {
        const ModelSpec spec = (m == 0) ? spec_35b() : spec_flash();
        const ember::SlotStateLayout w = ember::slot_state_layout_for(spec, true);
        const ember::SlotStateLayout d = ember::slot_state_layout_for(spec); // default == with
        const ember::SlotStateLayout n = ember::slot_state_layout_for(spec, false);
        ember_test::expect_eq(d.total_bytes, w.total_bytes, "default keeps MTP shadows");
        ember_test::expect_eq(n.mtp_gdn_state_bytes, uint64_t(0), "no GDN shadow");
        ember_test::expect_eq(n.mtp_open_keys_bytes, uint64_t(0), "no open_keys shadow");
        ember_test::expect_eq(n.gdn_state_bytes, w.gdn_state_bytes, "live GDN state unchanged");
        ember_test::expect_eq(n.open_keys_bytes, w.open_keys_bytes, "live open_keys unchanged");
        ember_test::expect_eq(w.total_bytes - n.total_bytes,
                              w.mtp_gdn_state_bytes + w.mtp_open_keys_bytes,
                              "saving == both shadows");
        // every live section still fits and none overlap
        struct Sec { uint64_t off, bytes; };
        const Sec secs[] = {{n.position_off, 8}, {n.ple_hist_off, n.ple_hist_bytes},
                            {n.gdn_state_off, n.gdn_state_bytes}, {n.gdn_conv_off, n.gdn_conv_bytes},
                            {n.ple_conv_off, n.ple_conv_bytes}, {n.open_keys_off, n.open_keys_bytes}};
        for (const Sec& a : secs) {
            ember_test::expect_true(a.off + a.bytes <= n.total_bytes, "section fits");
            for (const Sec& b : secs) {
                if (&a == &b || a.bytes == 0 || b.bytes == 0) continue;
                ember_test::expect_true(a.off + a.bytes <= b.off || b.off + b.bytes <= a.off,
                                        "sections disjoint");
            }
        }
        const double saved_mib = double(w.total_bytes - n.total_bytes) / double(1ull << 20);
        std::printf("  [%s] per-slot state %.1f MiB with MTP, %.1f MiB without (saves %.1f MiB)\n",
                    m == 0 ? "35B" : "Flash", double(w.total_bytes) / double(1ull << 20),
                    double(n.total_bytes) / double(1ull << 20), saved_mib);
        if (m == 0) ember_test::expect_near(saved_mib, 60.0, 0.5, "35B saves ~60 MiB/slot");
        if (m == 1) ember_test::expect_near(saved_mib, 108.0, 0.5, "Flash saves ~108 MiB/slot");
    }
}

EMBER_TEST(slotstates_without_mtp_snapshot_is_noop) {
    auto dev = ember::rt::Device::open_null();
    const ModelSpec s = spec_tiny();
    ember::SlotStates with(*dev, s, 2, "with", true);
    ember::SlotStates without(*dev, s, 2, "without", false);
    ember_test::expect_true(without.slot_bytes() < with.slot_bytes(), "smaller record");
    const ember::SlotStateLayout& lay = without.layout();
    // pattern the whole buffer; snapshot/restore must not touch a single byte
    uint8_t* all = static_cast<uint8_t*>(without.buffer().dev);
    const uint64_t n = without.slot_bytes() * 2;
    for (uint64_t i = 0; i < n; ++i) all[i] = uint8_t((i * 13 + 1) & 0xFF);
    without.gdn_snapshot_to_mtp(1);
    without.gdn_restore_from_mtp(1);
    without.open_keys_snapshot_to_mtp(1);
    without.open_keys_restore_from_mtp(1);
    bool same = true;
    for (uint64_t i = 0; i < n; ++i) same = same && all[i] == uint8_t((i * 13 + 1) & 0xFF);
    ember_test::expect_true(same, "no-op without MTP shadows");
    ember_test::expect_true(lay.mtp_gdn_state_off <= lay.total_bytes &&
                                lay.mtp_open_keys_off <= lay.total_bytes,
                            "zero-length shadow offsets stay inside the record");
}

// The device page table must equal the host view after every mutation (the H2D updates are
// now one contiguous copy per call instead of one 4-byte copy per page).
void expect_table_synced(TokenPool& pool, const char* what) {
    const int32_t* dev_tab = static_cast<const int32_t*>(pool.page_table().dev);
    bool ok = true;
    for (uint32_t sl = 0; sl < pool.n_slots(); ++sl) {
        for (uint32_t p = 0; p < pool.max_pages_per_slot(); ++p) {
            ok = ok && dev_tab[size_t(sl) * pool.max_pages_per_slot() + p] == pool.page_base(sl, p);
        }
    }
    ember_test::expect_true(ok, what);
}

EMBER_TEST(pool_page_table_batched_publish) {
    auto dev = ember::rt::Device::open_null();
    const ModelSpec s = spec_tiny();
    VramArena arena(*dev, pool_cfg(16), "pt_arena");
    TokenPool::Config pc;
    pc.kv = KvType::BF16;
    pc.n_slots = 3;
    pc.max_ctx_tokens = 12 * 256;
    TokenPool pool(*dev, arena, s, pc);
    expect_table_synced(pool, "initial table");
    ember_test::expect_true(pool.append(0, 1000), "append 4 pages at once");
    expect_table_synced(pool, "after multi-page append");
    ember_test::expect_true(pool.append(1, 10), "slot 1 one page");
    ember_test::expect_true(pool.append(0, 300), "slot 0 crosses into pages 3..4");
    expect_table_synced(pool, "after partial-page append");
    pool.rollback(0, 260);
    expect_table_synced(pool, "after rollback");
    ember_test::expect_eq(pool.share_prefix(2, 0, 260), uint64_t(256), "share 1 page");
    expect_table_synced(pool, "after share_prefix");
    pool.free_slot(0);
    expect_table_synced(pool, "after free_slot");
    pool.free_slot(2);
    pool.free_slot(1);
    expect_table_synced(pool, "after freeing everything");
    ember_test::expect_eq(arena.stats().kv_granules, uint64_t(0), "arena empty");
}

EMBER_TEST(pool_capacity_and_append_cost) {
    auto dev = ember::rt::Device::open_null();
    const ModelSpec s = spec_tiny();
    VramArena arena(*dev, pool_cfg(16), "cap_arena");
    TokenPool::Config pc;
    pc.kv = KvType::BF16;
    pc.n_slots = 2;
    pc.max_ctx_tokens = 16 * 256;
    TokenPool pool(*dev, arena, s, pc);
    ember_test::expect_eq(pool.capacity_tokens(), uint64_t(16 * 256), "capacity");
    ember_test::expect_eq(pool.free_tokens(), uint64_t(16 * 256), "all free");
    ember_test::expect_eq(pool.append_cost_tokens(0, 1), uint64_t(256), "first token = 1 page");
    ember_test::expect_eq(pool.append_cost_tokens(0, 600), uint64_t(3 * 256), "600 = 3 pages");
    ember_test::expect_true(pool.append(0, 600), "append 600");
    ember_test::expect_eq(pool.free_tokens(), uint64_t(13 * 256), "13 pages free");
    ember_test::expect_eq(pool.append_cost_tokens(0, 168), uint64_t(0), "fits in tail page");
    ember_test::expect_eq(pool.append_cost_tokens(0, 169), uint64_t(256), "spills to a new page");
    ember_test::expect_eq(pool.append_cost_tokens(1, 0), uint64_t(0), "nothing to append");
    pool.rollback(0, 300); // page 1 stays (partial), page 2 freed
    ember_test::expect_eq(pool.append_cost_tokens(0, 200), uint64_t(0), "refills kept page");
    ember_test::expect_eq(pool.append_cost_tokens(0, 300), uint64_t(256), "one new page");
    pool.free_slot(0);
    ember_test::expect_eq(pool.free_tokens(), pool.capacity_tokens(), "all free again");
}

EMBER_TEST(pool_and_slotstates_free_device_buffers_on_destroy) {
    auto dev = ember::rt::Device::open_null();
    const ModelSpec s = spec_tiny();
    {
        VramArena arena(*dev, pool_cfg(8), "dtor_arena");
        TokenPool::Config pc;
        pc.kv = KvType::BF16;
        pc.n_slots = 2;
        pc.max_ctx_tokens = 8 * 256;
        TokenPool pool(*dev, arena, s, pc);
        ember::SlotStates states(*dev, s, 2, "dtor_states");
        ember_test::expect_true(dev->tracker().live_bytes() > 0, "buffers allocated");
    }
    ember_test::expect_eq(dev->tracker().live_bytes(), uint64_t(0),
                          "TokenPool & SlotStates release all tracked buffers on destroy");
}

} // namespace

int main() { return ember_test::run_all(); }
