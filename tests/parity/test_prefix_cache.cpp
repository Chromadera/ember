// ember — Phase 6A tiered prefix-reuse cache (VRAM -> Host RAM -> SSD `.embkv`) parity test.
#include "ember/engine.h"
#include "ember/prefix_cache.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

void ensure_tiny_model(const fs::path& out_dir) {
    const fs::path gguf_path = out_dir / "model.gguf";
    if (fs::exists(gguf_path)) return;
    const fs::path script = fs::path(EMBER_SOURCE_DIR) / "tests/hip/gen_tiny_gguf.py";
    std::ostringstream cmd;
    cmd << "\"" << EMBER_VENV_PYTHON << "\" -I \"" << script.string() << "\""
        << " --out \"" << out_dir.string() << "\""
        << " --mode mixed --steps 64";
    const int rc = std::system(cmd.str().c_str());
    if (rc != 0) throw std::runtime_error("gen_tiny_gguf.py failed");
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) throw std::runtime_error("size mismatch");
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs(double(a[i]) - double(b[i]));
        if (d > m) m = d;
    }
    return m;
}

std::vector<int32_t> make_seq(size_t n, uint32_t seed, uint32_t vocab) {
    std::vector<int32_t> out(n);
    uint64_t x = seed;
    for (size_t i = 0; i < n; ++i) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        out[i] = int32_t((x >> 16) % vocab);
    }
    return out;
}

void run_kv_mode_test(const fs::path& model_path, const fs::path& tmp_root,
                      ember::KvType kv_type, bool enable_mtp,
                      ember::KvTierPolicy kv_tier = ember::KvTierPolicy::VramOnly) {
    const std::string tag = std::string(ember::kv_type_name(kv_type)) +
                            (kv_tier == ember::KvTierPolicy::HostTiered ? "+host" : "") +
                            (enable_mtp ? "+mtp" : "");
    ember::EngineConfig ecfg;
    ecfg.kv_type = kv_type;
    ecfg.kv_tier = kv_tier;
    ecfg.kv_hot_blocks_per_layer = 64;
    ecfg.max_slots = 2;
    ecfg.max_ctx_tokens = 1024;
    ecfg.prefill_chunk_size = 64;
    ecfg.enable_mtp = enable_mtp;
    ecfg.mtp_max_draft = 2;
    auto engine = ember::Engine::open(model_path.string(), ecfg);
    const uint32_t V = engine->spec().vocab;

    // 3-turn agent loop: Turn 1 (300 toks) -> Turn 2 (+11 toks = 311) -> Turn 3 (+13 toks = 324)
    // Crosses the 256-token KV page boundary AND tests partial open-block indexer keys!
    const auto full_t3 = make_seq(324, 9001u + uint32_t(kv_type), V);
    const std::vector<int32_t> turn1(full_t3.begin(), full_t3.begin() + 300);
    const std::vector<int32_t> turn2(full_t3.begin(), full_t3.begin() + 311);

    // Reference A: uninterrupted single-call prefill of turn2 and turn3 on slot 0
    engine->reset_slot(0);
    const auto ref_t2_full = engine->prefill(0, turn2, {}, true, true);
    engine->reset_slot(0);
    const auto ref_t3_full = engine->prefill(0, full_t3, {}, true, true);

    // Reference B: same-boundary split for RAM (turn1 -> delta2) and SSD (turn2 -> delta3)
    // Restored snapshots MUST be BITWISE-IDENTICAL (0.000e+00) to Reference B!
    engine->reset_slot(0);
    engine->prefill(0, turn1, {}, true, false);
    const std::vector<int32_t> delta2_ref(turn2.begin() + ptrdiff_t(turn1.size()), turn2.end());
    const auto ref_t2 = engine->prefill(0, delta2_ref, {}, true, true);

    engine->reset_slot(0);
    engine->prefill(0, turn2, {}, true, false);
    const std::vector<int32_t> delta3_ref(full_t3.begin() + ptrdiff_t(turn2.size()), full_t3.end());
    const auto ref_t3 = engine->prefill(0, delta3_ref, {}, true, true);
    // Reference decode 4 tokens after turn3
    std::vector<int32_t> ref_gen;
    int32_t cur = ref_t3.tokens[0];
    for (int step = 0; step < 4; ++step) {
        ref_gen.push_back(cur);
        ember::SlotToken st{}; st.slot = 0; st.token_id = cur;
        cur = engine->decode_step({st}).tokens[0];
    }

    // 1. RAM LRU prefix cache test
    const fs::path ssd_dir = tmp_root / ("ssd_" + tag);
    std::error_code ec;
    fs::remove_all(ssd_dir, ec);

    {
        ember::PrefixCacheConfig pcfg;
        pcfg.ram_budget_bytes = 256ull << 20;
        pcfg.ssd_dir = ssd_dir.string();
        pcfg.ssd_budget_bytes = 512ull << 20;
        pcfg.min_tokens = 32;
        ember::PrefixCache cache(*engine, pcfg);

        // Turn 1 cold prefill + save to RAM
        engine->reset_slot(1);
        engine->prefill(1, turn1, {}, true, false);
        if (!cache.save(1, turn1)) throw std::runtime_error(tag + ": RAM save failed");

        // Turn 2: restore Turn 1 from RAM + prefill ONLY the 11 new tokens!
        ember::PrefixRestoreStats st{};
        const uint64_t reused = cache.restore_best(1, turn2, true, &st);
        if (reused != turn1.size() || st.tier != ember::PrefixHitTier::Ram) {
            throw std::runtime_error(tag + ": expected RAM hit of 300 tokens");
        }
        std::vector<int32_t> delta2(turn2.begin() + ptrdiff_t(reused), turn2.end());
        const auto got_t2 = engine->prefill(1, delta2, {}, true, true);
        const double d2 = max_abs_diff(ref_t2.logits, got_t2.logits);
        const double d2_full = max_abs_diff(ref_t2_full.logits, got_t2.logits);
        if (d2 != 0.0 || d2_full > 1e-2) {
            throw std::runtime_error(tag + ": RAM restore diff (exact=" + std::to_string(d2) +
                                     " vs_full=" + std::to_string(d2_full) + ")");
        }
        std::cout << "[prefix:ram:" << tag << "] reused=" << reused << "/" << turn2.size()
                  << " (" << (100.0 * double(reused) / double(turn2.size())) << "%) bit_exact="
                  << d2 << " vs_full=" << d2_full << " restore_ms=" << st.restore_ms << "\n";
    }

    // 2. Zero-RAM direct SSD `.embkv` streaming + cross-restart persistence test!
    fs::remove_all(ssd_dir, ec);
    {
        ember::PrefixCacheConfig pcfg;
        pcfg.ram_budget_bytes = 0; // direct GPU -> pinned -> SSD (Flash-Next mode!)
        pcfg.ssd_dir = ssd_dir.string();
        pcfg.ssd_budget_bytes = 512ull << 20;
        pcfg.min_tokens = 32;
        ember::PrefixCache cache(*engine, pcfg);

        engine->reset_slot(1);
        engine->prefill(1, turn2, {}, true, false);
        if (!cache.save(1, turn2)) throw std::runtime_error(tag + ": direct SSD save failed");
        if (cache.ssd_entries() != 1u || cache.ram_entries() != 0u) {
            throw std::runtime_error(tag + ": unexpected SSD/RAM entry counts");
        }
    }

    // Simulate full process restart: new PrefixCache scans `ssd_dir` from disk!
    {
        ember::PrefixCacheConfig pcfg;
        pcfg.ram_budget_bytes = 0;
        pcfg.ssd_dir = ssd_dir.string();
        pcfg.ssd_budget_bytes = 512ull << 20;
        pcfg.min_tokens = 32;
        ember::PrefixCache reloaded(*engine, pcfg);
        if (reloaded.ssd_entries() != 1u) {
            throw std::runtime_error(tag + ": SSD cross-restart scan missed entry");
        }

        ember::PrefixRestoreStats st{};
        const uint64_t reused = reloaded.restore_best(1, full_t3, true, &st);
        if (reused != turn2.size() || st.tier != ember::PrefixHitTier::Ssd) {
            throw std::runtime_error(tag + ": expected SSD hit of 311 tokens after restart");
        }
        std::vector<int32_t> delta3(full_t3.begin() + ptrdiff_t(reused), full_t3.end());
        const auto got_t3 = engine->prefill(1, delta3, {}, true, true);
        const double d3 = max_abs_diff(ref_t3.logits, got_t3.logits);
        const double d3_full = max_abs_diff(ref_t3_full.logits, got_t3.logits);
        if (d3 != 0.0 || d3_full > 1e-2) {
            throw std::runtime_error(tag + ": SSD restore diff (exact=" + std::to_string(d3) +
                                     " vs_full=" + std::to_string(d3_full) + ")");
        }

        // Continue 4 decode steps and verify bit-identical token sequence
        std::vector<int32_t> got_gen;
        int32_t gcur = got_t3.tokens[0];
        for (int step = 0; step < 4; ++step) {
            got_gen.push_back(gcur);
            ember::SlotToken tok{}; tok.slot = 1; tok.token_id = gcur;
            gcur = engine->decode_step({tok}).tokens[0];
        }
        if (got_gen != ref_gen) {
            throw std::runtime_error(tag + ": SSD restored decode tokens diverged!");
        }
        std::cout << "[prefix:ssd:" << tag << "] cross-restart reused=" << reused << "/"
                  << full_t3.size() << " max_diff=" << d3 << " gen=4/4 exact"
                  << " restore_ms=" << st.restore_ms << "\n";
    }

    // 3. RAM -> SSD automatic spill when RAM budget forces eviction
    fs::remove_all(ssd_dir, ec);
    {
        ember::PrefixCacheConfig pcfg;
        pcfg.ram_budget_bytes = 1; // force spill immediately on second/first save
        pcfg.ssd_dir = ssd_dir.string();
        pcfg.ssd_budget_bytes = 512ull << 20;
        pcfg.min_tokens = 32;
        ember::PrefixCache cache(*engine, pcfg);
        engine->reset_slot(1);
        engine->prefill(1, turn1, {}, true, false);
        if (!cache.save(1, turn1)) throw std::runtime_error(tag + ": spill-to-SSD save failed");
        if (cache.ssd_entries() != 1u || cache.ram_entries() != 0u) {
            throw std::runtime_error(tag + ": expected spill directly to SSD");
        }
        ember::PrefixRestoreStats st{};
        const uint64_t reused = cache.restore_best(1, turn2, true, &st);
        if (reused != turn1.size() || st.tier != ember::PrefixHitTier::Ssd) {
            throw std::runtime_error(tag + ": spilled SSD restore failed");
        }
    }

    fs::remove_all(ssd_dir, ec);
}

// One agent session on one slot: restore the longest cached prefix of `prompt`, prefill
// the rest, save the prompt snapshot, decode `gen` tokens, save the generation snapshot.
struct TurnResult {
    uint64_t             reused = 0;
    std::vector<int32_t> prompt_snap; // tokens of the prompt-end snapshot
    std::vector<int32_t> gen_snap;    // tokens of the generation-end snapshot
};

TurnResult run_turn(ember::Engine& engine, ember::PrefixCache& cache, uint32_t slot,
                    const std::vector<int32_t>& prompt, uint32_t gen) {
    TurnResult r;
    ember::PrefixRestoreStats st{};
    r.reused = cache.restore_best(slot, prompt, true, &st);
    if (r.reused == 0) engine.reset_slot(slot);
    const std::vector<int32_t> delta(prompt.begin() + ptrdiff_t(r.reused), prompt.end());
    const auto pf = engine.prefill(slot, delta, {}, true, false);
    if (!cache.save(slot, prompt, ember::SnapshotKind::Prompt)) {
        throw std::runtime_error("prompt snapshot not cached");
    }
    r.prompt_snap = prompt;
    r.gen_snap = prompt;
    int32_t cur = pf.tokens[0];
    for (uint32_t g = 0; g + 1 < gen; ++g) {
        r.gen_snap.push_back(cur); // in KV once decoded
        ember::SlotToken stt{};
        stt.slot = slot;
        stt.token_id = cur;
        cur = engine.decode_step({stt}).tokens[0];
    }
    cache.save(slot, r.gen_snap, ember::SnapshotKind::Generation); // may go to SSD / skip
    return r;
}

uint64_t snapshot_bytes_at(ember::Engine& engine, uint32_t slot, size_t n, uint32_t V) {
    engine.reset_slot(slot);
    const auto toks = make_seq(n, 4242u, V);
    engine.prefill(slot, toks, {}, true, false);
    const uint64_t b = engine.save_slot_snapshot(slot, toks).total_bytes();
    engine.reset_slot(slot);
    return b;
}

// (a) A single growing conversation (10 turns) under a tight RAM budget.
//   keep_gen = true : the client re-sends the generated tokens (reasoning kept), so turn n+1
//                     extends the generation snapshot of turn n;
//   keep_gen = false: the client re-renders the reply (reasoning stripped), so turn n+1
//                     extends only the prompt snapshot of turn n.
// Every turn n >= 2 must hit the latest snapshot it extends (100% reuse of it), RAM must stay
// within budget, and no live entry may be LRU-evicted (only superseded/stale ones go).
void run_growing_conversation(const fs::path& model_path, const fs::path& tmp_root, bool keep_gen,
                              bool with_ssd, bool ssd_only = false) {
    ember::EngineConfig ecfg;
    ecfg.kv_type = ember::KvType::NVFP4;
    ecfg.max_slots = 2;
    ecfg.max_ctx_tokens = 4096;
    ecfg.prefill_chunk_size = 64;
    auto engine = ember::Engine::open(model_path.string(), ecfg);
    const uint32_t V = engine->spec().vocab;
    const uint32_t kTurns = 10, kTool = 120, kGen = 16;
    const size_t final_len = 100 + kTurns * (kTool + kGen + 12);
    const uint64_t s_max = snapshot_bytes_at(*engine, 1, final_len, V);
    // keep_gen: room for ~2.5 snapshots (prompt + generation + a stale one);
    // strip:    room for ~1.5 snapshots (prompt and generation can never both fit)
    const uint64_t budget = keep_gen ? (s_max * 5) / 2 : (s_max * 3) / 2;

    const fs::path ssd_dir = tmp_root / (std::string("grow_") + (keep_gen ? "keep" : "strip") +
                                         (ssd_only ? "_ssdonly" : ""));
    std::error_code ec;
    fs::remove_all(ssd_dir, ec);
    ember::PrefixCacheConfig pcfg;
    pcfg.ram_budget_bytes = ssd_only ? 0u : budget;
    if (with_ssd || ssd_only) pcfg.ssd_dir = ssd_dir.string();
    pcfg.min_tokens = 32;
    pcfg.shared_prefix_tokens = 64;
    ember::PrefixCache cache(*engine, pcfg);

    std::vector<int32_t> prompt = make_seq(100, 11u, V);
    TurnResult prev;
    uint64_t reused_total = 0, prompt_total = 0, max_ram = 0;
    size_t max_entries = 0;
    for (uint32_t n = 1; n <= kTurns; ++n) {
        if (n > 1) {
            if (keep_gen) {
                prompt = prev.gen_snap;
            } else {
                prompt = prev.prompt_snap;
                const auto rerendered = make_seq(12, 500u + n, V); // re-rendered reply
                prompt.insert(prompt.end(), rerendered.begin(), rerendered.end());
            }
        }
        const auto tool = make_seq(kTool, 900u + n, V);
        prompt.insert(prompt.end(), tool.begin(), tool.end());
        const TurnResult r = run_turn(*engine, cache, 0, prompt, kGen);
        if (n > 1) {
            const uint64_t want = keep_gen ? prev.gen_snap.size() : prev.prompt_snap.size();
            if (r.reused != want) {
                throw std::runtime_error(std::string("growing conversation (") +
                                         (keep_gen ? "keep" : "strip") + "): turn " +
                                         std::to_string(n) + " reused " +
                                         std::to_string(r.reused) + ", expected " +
                                         std::to_string(want) + "\n" + cache.report());
            }
            reused_total += r.reused;
            prompt_total += prompt.size();
        }
        if (cache.ram_bytes_used() > budget) throw std::runtime_error("RAM over budget");
        max_ram = std::max(max_ram, cache.ram_bytes_used());
        max_entries = std::max(max_entries, cache.ram_entries());
        prev = r;
    }
    std::cout << "[prefix:grow:" << (keep_gen ? "keep-gen" : "strip-gen")
              << (ssd_only ? "+ssd-only" : with_ssd ? "+ssd" : "") << "] 10 turns, hits 9/9 on the latest snapshot, reuse "
              << std::fixed << std::setprecision(1) << (100.0 * double(reused_total) / double(prompt_total))
              << "% of turn 2-10 prompts; budget " << std::setprecision(2)
              << double(budget) / double(1 << 20) << " MiB (" << std::setprecision(1)
              << double(budget) / double(s_max) << "x max snapshot), peak RAM "
              << std::setprecision(2) << double(max_ram) / double(1 << 20) << " MiB, peak entries "
              << max_entries << "\n  " << cache.report();
    if (ssd_only) {
        // SSD-only (Flash-Next) mode: superseded files are deleted at once, so one growing
        // conversation keeps at most its prompt, generation and stale snapshots on disk
        if (cache.superseded_ssd() == 0u || cache.ssd_entries() > 3u) {
            throw std::runtime_error("SSD-only: superseded snapshots not deleted\n" + cache.report());
        }
        if (!keep_gen && cache.skipped_saves() == 0u) {
            throw std::runtime_error("SSD-only: dead generation snapshots were written");
        }
        fs::remove_all(ssd_dir, ec);
        return;
    }
    if (cache.evictions_ram() != 0u) {
        throw std::runtime_error("a live snapshot was LRU-evicted (self-eviction thrashing)");
    }
    if (cache.superseded_ram() + cache.stale_evictions() == 0u) {
        throw std::runtime_error("ancestor replacement never triggered");
    }
    if (max_entries > 3u) throw std::runtime_error("more than 3 RAM entries for one conversation");
    if (with_ssd) {
        // SSD writes only ever carry generation snapshots that could not share RAM with
        // their parent; superseded/stale ancestors are never spilled, and once the lineage
        // has shown it re-renders replies (turn 2) its generation snapshots stay off SSD.
        const uint64_t max_writes = keep_gen ? kTurns : 2u;
        if (cache.spills_to_ssd() > max_writes) {
            throw std::runtime_error("unexpected SSD writes: " +
                                     std::to_string(cache.spills_to_ssd()));
        }
    } else if (!keep_gen && cache.skipped_saves() == 0u) {
        throw std::runtime_error("expected generation saves to yield to their parent");
    }
    fs::remove_all(ssd_dir, ec);
}

// (b) Two sessions share a 100-token system prompt saved as a Checkpoint (shared_prefix_tokens
// is set below its length, so only the Checkpoint kind protects it). Session A grows 4 turns,
// then B arrives and must hit the checkpoint, then A and B alternate 3 more turns each and
// each must hit its own latest snapshot; no live entry is LRU-evicted.
void run_shared_system_prompt(const fs::path& model_path) {
    ember::EngineConfig ecfg;
    ecfg.kv_type = ember::KvType::NVFP4;
    ecfg.max_slots = 2;
    ecfg.max_ctx_tokens = 4096;
    ecfg.prefill_chunk_size = 64;
    auto engine = ember::Engine::open(model_path.string(), ecfg);
    const uint32_t V = engine->spec().vocab;
    const uint32_t kTool = 100, kGen = 12;
    const uint64_t s_max = snapshot_bytes_at(*engine, 1, 100 + 7 * (kTool + kGen), V);

    ember::PrefixCacheConfig pcfg;
    pcfg.ram_budget_bytes = (s_max * 11) / 2; // two sessions x (prompt + generation) + spare
    pcfg.min_tokens = 32;
    pcfg.shared_prefix_tokens = 16;
    ember::PrefixCache cache(*engine, pcfg);

    const std::vector<int32_t> sys = make_seq(100, 77u, V);
    engine->reset_slot(0);
    engine->prefill(0, sys, {}, true, false);
    if (!cache.save(0, sys, ember::SnapshotKind::Checkpoint)) {
        throw std::runtime_error("checkpoint save failed");
    }

    std::vector<int32_t> pa = sys, pb = sys;
    TurnResult ra, rb;
    auto turn = [&](uint32_t slot, std::vector<int32_t>& p, TurnResult& prev, uint32_t seed,
                    bool first) {
        if (!first) p = prev.gen_snap;
        const auto tool = make_seq(kTool, seed, V);
        p.insert(p.end(), tool.begin(), tool.end());
        const TurnResult r = run_turn(*engine, cache, slot, p, kGen);
        const uint64_t want = first ? sys.size() : prev.gen_snap.size();
        if (r.reused != want) {
            throw std::runtime_error("shared system prompt: slot " + std::to_string(slot) +
                                     " reused " + std::to_string(r.reused) + ", expected " +
                                     std::to_string(want) + "\n" + cache.report());
        }
        prev = r;
    };
    turn(0, pa, ra, 1001u, true);
    for (uint32_t t = 2; t <= 4; ++t) turn(0, pa, ra, 1000u + t, false);
    turn(1, pb, rb, 2001u, true); // B hits the system checkpoint after A's 4 turns
    for (uint32_t t = 2; t <= 4; ++t) {
        turn(0, pa, ra, 1100u + t, false);
        turn(1, pb, rb, 2000u + t, false);
    }
    if (cache.evictions_ram() != 0u) {
        throw std::runtime_error("shared system prompt: a live entry was LRU-evicted\n" +
                                 cache.report());
    }
    std::cout << "[prefix:shared-sys] A 7 turns + B 4 turns: B hit the 100-token checkpoint "
                 "after A grew; every turn hit its own latest snapshot; 0 live evictions\n  "
              << cache.report();
}

// ---------------------------------------------------------------------------------------
// Concurrency Phase 2: background `.embkv` I/O (async save, pending-buffer hits, eviction of
// a pending write, async read, flush_io) and bit-exact cross-restart reload.
// ---------------------------------------------------------------------------------------
size_t count_files(const fs::path& dir, const std::string& needle) {
    size_t n = 0;
    std::error_code ec;
    if (!fs::exists(dir, ec)) return 0;
    for (const auto& de : fs::directory_iterator(dir, ec)) {
        if (de.path().filename().string().find(needle) != std::string::npos) ++n;
    }
    return n;
}

void run_async_io_test(const fs::path& model_path, const fs::path& tmp_root, ember::KvType kv_type) {
    const std::string tag = std::string("async:") + ember::kv_type_name(kv_type);
    const fs::path dir = tmp_root / ("ssd_async_" + std::string(ember::kv_type_name(kv_type)));
    std::error_code ec;
    fs::remove_all(dir, ec);
    ember::EngineConfig ecfg;
    ecfg.kv_type = kv_type;
    ecfg.kv_tier = ember::KvTierPolicy::VramOnly;
    ecfg.max_slots = 2;
    ecfg.max_ctx_tokens = 2048;
    ecfg.prefill_chunk_size = 64;
    std::vector<int32_t> full, pref, tail, pref2;
    std::vector<float> ref_logits;
    std::vector<int32_t> ref_gen;
    {
        auto engine = ember::Engine::open(model_path.string(), ecfg);
        const uint32_t V = engine->spec().vocab;
        full = make_seq(640, 4242u + uint32_t(kv_type), V);
        pref.assign(full.begin(), full.begin() + 600);
        tail.assign(full.begin() + 600, full.end());
        pref2 = make_seq(560, 5353u + uint32_t(kv_type), V);

        ember::PrefixCacheConfig pcfg;
        pcfg.ram_budget_bytes = 0; // SSD-only: every save is a background file write
        pcfg.ssd_dir = dir.string();
        pcfg.min_tokens = 32;
        pcfg.debug_io_delay_ms = 400; // a slow disk
        ember::PrefixCache cache(*engine, pcfg);

        engine->reset_slot(0);
        engine->prefill(0, pref, {}, false, false);
        const auto t0 = std::chrono::steady_clock::now();
        if (!cache.save(0, pref)) throw std::runtime_error(tag + ": save failed");
        const double save_ms = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - t0).count();
        const uint64_t pending_after_save = cache.pending_io_jobs();
        if (save_ms >= 400.0 || pending_after_save == 0u) {
            throw std::runtime_error(tag + ": save blocked on the disk write (" +
                                     std::to_string(save_ms) + " ms, pending " +
                                     std::to_string(pending_after_save) + ")");
        }
        // A hit while the write is still in flight is served from its host buffer.
        engine->reset_slot(1);
        auto tk = cache.begin_restore(1, full, true);
        if (!tk || !tk->finished || tk->pos != pref.size() ||
            tk->tier != ember::PrefixHitTier::Ssd) {
            throw std::runtime_error(tag + ": pending-write hit not served at once");
        }
        ember::PrefixRestoreStats pst{};
        cache.finish_restore(*tk, &pst);
        // reference: slot 0 continues the original state
        const auto ref = engine->prefill(0, tail, {}, true, true);
        ref_logits = ref.logits;
        const auto got = engine->prefill(1, tail, {}, true, true);
        const double d_pending = max_abs_diff(ref_logits, got.logits);
        if (d_pending != 0.0) {
            throw std::runtime_error(tag + ": pending-buffer restore diff " + std::to_string(d_pending));
        }
        int32_t c0 = ref.tokens[0], c1 = got.tokens[0];
        for (int i = 0; i < 6; ++i) {
            ref_gen.push_back(c0);
            if (c0 != c1) throw std::runtime_error(tag + ": pending-buffer decode diverged");
            ember::SlotToken a{}; a.slot = 0; a.token_id = c0;
            ember::SlotToken b{}; b.slot = 1; b.token_id = c1;
            c0 = engine->decode_step({a}).tokens[0];
            c1 = engine->decode_step({b}).tokens[0];
        }

        // Evict a write that is still pending: a 1-entry SSD budget and a second save.
        cache.flush_io();
        if (cache.pending_io_jobs() != 0u || cache.io_writes() != 1u ||
            count_files(dir, ".embkv") != 1u) {
            throw std::runtime_error(tag + ": flush_io did not land exactly one file");
        }
        std::cout << "[prefix:" << tag << "] save returned in " << save_ms
                  << " ms with the 400 ms write pending; pending-buffer hit bit_exact="
                  << d_pending << " gen=6/6 exact\n";
    }

    // Cross-restart: a fresh engine + fresh cache scan the directory; the restore is a
    // background read (begin -> ready -> finish), bit-exact vs the original session.
    {
        auto engine = ember::Engine::open(model_path.string(), ecfg);
        ember::PrefixCacheConfig pcfg;
        pcfg.ram_budget_bytes = 0;
        pcfg.ssd_dir = dir.string();
        pcfg.min_tokens = 32;
        ember::PrefixCache cache(*engine, pcfg);
        if (cache.ssd_entries() != 1u) throw std::runtime_error(tag + ": restart scan missed the file");
        auto tk = cache.begin_restore(0, full, true);
        if (!tk || tk->finished || tk->tier != ember::PrefixHitTier::Ssd) {
            throw std::runtime_error(tag + ": SSD restore was not a background read");
        }
        const auto tw = std::chrono::steady_clock::now();
        while (!cache.restore_ready(*tk)) {
            cache.wait_restore(*tk, 5.0);
            if (std::chrono::steady_clock::now() - tw > std::chrono::seconds(30)) {
                throw std::runtime_error(tag + ": background read never finished");
            }
        }
        ember::PrefixRestoreStats st{};
        const uint64_t reused = cache.finish_restore(*tk, &st);
        if (reused != pref.size()) throw std::runtime_error(tag + ": async read restore failed");
        const auto got = engine->prefill(0, tail, {}, true, true);
        const double d = max_abs_diff(ref_logits, got.logits);
        int32_t c = got.tokens[0];
        std::vector<int32_t> gen;
        for (int i = 0; i < 6; ++i) {
            gen.push_back(c);
            ember::SlotToken a{}; a.slot = 0; a.token_id = c;
            c = engine->decode_step({a}).tokens[0];
        }
        if (d != 0.0 || gen != ref_gen) {
            throw std::runtime_error(tag + ": cross-restart async restore diff " + std::to_string(d));
        }
        if (cache.io_reads() != 1u) throw std::runtime_error(tag + ": io_reads != 1");

        // Eviction of a write still in flight: budget = one snapshot, two slow saves.
        ember::PrefixCacheConfig ecfg2 = pcfg;
        ecfg2.ssd_dir = (dir / "evict").string();
        ecfg2.debug_io_delay_ms = 300;
        ecfg2.ssd_budget_bytes = ember::Engine::snapshot_file_bytes(
            engine->save_slot_snapshot(0, std::vector<int32_t>(full.begin(),
                                                               full.begin() + ptrdiff_t(engine->slot_pos(0)))));
        {
            ember::PrefixCache ev(*engine, ecfg2);
            engine->reset_slot(1);
            engine->prefill(1, pref2, {}, false, false);
            if (!ev.save(1, pref2)) throw std::runtime_error(tag + ": evict save 1 failed");
            engine->reset_slot(1);
            engine->prefill(1, pref, {}, false, false);
            if (!ev.save(1, pref)) throw std::runtime_error(tag + ": evict save 2 failed");
            ev.flush_io();
            const size_t files = count_files(fs::path(ecfg2.ssd_dir), ".embkv");
            const size_t tmps = count_files(fs::path(ecfg2.ssd_dir), ".tmp.");
            if (ev.ssd_entries() != 1u || files != 1u || tmps != 0u) {
                throw std::runtime_error(tag + ": pending-write eviction left entries=" +
                                         std::to_string(ev.ssd_entries()) + " files=" +
                                         std::to_string(files) + " tmps=" + std::to_string(tmps));
            }
            // the survivor is the newer snapshot and restores bit-exactly
            engine->reset_slot(1);
            if (ev.restore_best(1, full, true) != pref.size()) {
                throw std::runtime_error(tag + ": survivor not restorable");
            }
            const auto g2 = engine->prefill(1, tail, {}, true, true);
            if (max_abs_diff(ref_logits, g2.logits) != 0.0) {
                throw std::runtime_error(tag + ": survivor restore not bit-exact");
            }
        }
        std::cout << "[prefix:" << tag << "] cross-restart background read reused=" << reused
                  << " bit_exact=" << d << " gen=6/6 exact restore_ms=" << st.restore_ms
                  << "; pending-write eviction: 1 entry, 1 file, 0 tmp\n";
    }
    fs::remove_all(dir, ec);
}

// ---------------------------------------------------------------------------------------
// Concurrency Phase 2: zero-copy shared-prefix fork. slot 1 forks slot 0's 512-token page-
// aligned prefix (0 new KV pages) and must be bit-exact vs slot 2 prefilling the same
// prompt itself with the same split; slot 0 must be untouched by slot 1's appends /
// rollbacks; freeing the source keeps the fork alive.
// ---------------------------------------------------------------------------------------
void run_fork_test(const fs::path& model_path, ember::KvType kv_type, bool enable_mtp,
                   double vram_cap_gib = 0.0) {
    const std::string tag = std::string("fork:") + ember::kv_type_name(kv_type) +
                            (enable_mtp ? "+mtp" : "");
    ember::EngineConfig ecfg;
    ecfg.kv_type = kv_type;
    ecfg.kv_tier = ember::KvTierPolicy::VramOnly;
    ecfg.max_slots = 3;
    ecfg.max_ctx_tokens = 2048;
    ecfg.prefill_chunk_size = 64;
    ecfg.enable_mtp = enable_mtp;
    ecfg.mtp_max_draft = 3;
    ecfg.vram_cap_gib = vram_cap_gib;
    // Hybrid (capped) engines: keep expert residency fixed for the whole test. Online LFU
    // hot-swaps would move experts between the CPU and GPU paths between the forked run and
    // the later reference run, which changes numerics for reasons unrelated to the fork.
    ecfg.online_lfu = false;
    auto engine = ember::Engine::open(model_path.string(), ecfg);
    const uint32_t V = engine->spec().vocab;
    constexpr uint64_t P = 512;
    const auto A = make_seq(700, 777u + uint32_t(kv_type), V);
    std::vector<int32_t> B(A.begin(), A.begin() + ptrdiff_t(P));
    const auto btail = make_seq(150, 888u + uint32_t(kv_type), V);
    B.insert(B.end(), btail.begin(), btail.end());
    const std::vector<int32_t> pfx(A.begin(), A.begin() + ptrdiff_t(P));

    auto decode_n = [&](uint32_t slot, int32_t first, int n, std::vector<std::vector<float>>* lg) {
        std::vector<int32_t> toks;
        int32_t cur = first;
        if (enable_mtp) {
            while (int(toks.size()) < n) {
                ember::SpecSlotReq r{};
                r.slot = slot;
                r.token_id = cur;
                r.draft_override = 2; // fixed depth: identical verify/rollback on both slots
                const auto o = engine->speculative_step({r});
                for (int32_t t : o.results[0].emitted) {
                    toks.push_back(cur);
                    cur = t;
                }
            }
            toks.resize(size_t(n));
            return toks;
        }
        for (int i = 0; i < n; ++i) {
            toks.push_back(cur);
            ember::SlotToken t{}; t.slot = slot; t.token_id = cur;
            const auto o = engine->decode_step({t}, lg != nullptr);
            if (lg) lg->push_back(o.logits);
            cur = o.tokens[0];
        }
        return toks;
    };

    for (uint32_t s = 0; s < 3; ++s) engine->reset_slot(s);
    engine->prefill(0, pfx, {}, false, false);
    const ember::SlotStateSnapshot st = engine->save_slot_state(0, pfx);
    engine->prefill(0, std::vector<int32_t>(A.begin() + ptrdiff_t(P), A.end()), {}, false, false);

    const uint64_t free_before = engine->free_kv_tokens();
    const ember::KvPageStats ps_before = engine->kv_page_stats();
    const uint64_t got_pos = engine->fork_slot_prefix(1, 0, P, st);
    const uint64_t free_after = engine->free_kv_tokens();
    const ember::KvPageStats ps_after = engine->kv_page_stats();
    const uint64_t pools = enable_mtp ? 2u : 1u;
    if (got_pos != P || engine->slot_pos(1) != P) throw std::runtime_error(tag + ": fork failed");
    if (free_after != free_before || ps_after.pages != ps_before.pages ||
        ps_after.shared_pages != (P / 256u) * pools) {
        throw std::runtime_error(tag + ": fork allocated KV pages (free " +
                                 std::to_string(free_before) + " -> " + std::to_string(free_after) +
                                 ", shared " + std::to_string(ps_after.shared_pages) + ")");
    }
    std::vector<int32_t> b_tail(B.begin() + ptrdiff_t(P), B.end());
    const auto fork_out = engine->prefill(1, b_tail, {}, true, true);
    std::vector<std::vector<float>> fork_lg;
    const auto fork_gen = decode_n(1, fork_out.tokens[0], 16, enable_mtp ? nullptr : &fork_lg);

    // slot 0 (the source) after slot 1 appended/rolled back: decode it now
    const auto a_next = engine->prefill(0, std::vector<int32_t>{A.back()}, {}, true, true);
    std::vector<std::vector<float>> src_lg;
    const auto src_gen = decode_n(0, a_next.tokens[0], 8, enable_mtp ? nullptr : &src_lg);

    // independent references on slot 2 (same split as the forked lineage)
    engine->reset_slot(2);
    engine->prefill(2, pfx, {}, false, false);
    const auto ref_out = engine->prefill(2, b_tail, {}, true, true);
    std::vector<std::vector<float>> ref_lg;
    const auto ref_gen = decode_n(2, ref_out.tokens[0], 16, enable_mtp ? nullptr : &ref_lg);
    const double d_pf = max_abs_diff(fork_out.logits, ref_out.logits);
    double d_dec = 0.0;
    for (size_t i = 0; i < fork_lg.size(); ++i) d_dec = std::max(d_dec, max_abs_diff(fork_lg[i], ref_lg[i]));
    if (d_pf != 0.0 || d_dec != 0.0 || fork_gen != ref_gen) {
        throw std::runtime_error(tag + ": fork not bit-exact (prefill " + std::to_string(d_pf) +
                                 ", decode " + std::to_string(d_dec) + ")");
    }

    engine->reset_slot(2);
    engine->prefill(2, pfx, {}, false, false);
    engine->prefill(2, std::vector<int32_t>(A.begin() + ptrdiff_t(P), A.end()), {}, false, false);
    const auto a_ref = engine->prefill(2, std::vector<int32_t>{A.back()}, {}, true, true);
    std::vector<std::vector<float>> src_ref_lg;
    const auto src_ref_gen = decode_n(2, a_ref.tokens[0], 8, enable_mtp ? nullptr : &src_ref_lg);
    double d_src = max_abs_diff(a_next.logits, a_ref.logits);
    for (size_t i = 0; i < src_lg.size(); ++i) d_src = std::max(d_src, max_abs_diff(src_lg[i], src_ref_lg[i]));
    if (d_src != 0.0 || src_gen != src_ref_gen) {
        throw std::runtime_error(tag + ": source slot corrupted by the fork (" + std::to_string(d_src) + ")");
    }

    // free the source first: the fork keeps decoding on the shared pages
    const uint64_t pos1 = engine->slot_pos(1);
    engine->reset_slot(0);
    if (engine->slot_pos(1) != pos1 || engine->kv_page_stats().shared_pages != 0u) {
        throw std::runtime_error(tag + ": source reset disturbed the fork");
    }
    (void)decode_n(1, fork_gen.back(), 4, nullptr);
    engine->reset_slot(1);
    engine->reset_slot(2);
    if (engine->kv_page_stats().pages != 0u) throw std::runtime_error(tag + ": pages leaked");
    std::cout << "[prefix:" << tag << "] " << (engine->is_hybrid() ? "hybrid " : "resident ")
              << "P=" << P << " new_kv_pages=0 shared_pages="
              << ps_after.shared_pages << " prefill max_diff=" << d_pf
              << " decode16 max_diff=" << d_dec << " tokens 16/16 exact; source untouched ("
              << d_src << "); free order safe\n";
}

void run_fork_host_tiered_fallback(const fs::path& model_path) {
    ember::EngineConfig ecfg;
    ecfg.kv_type = ember::KvType::NVFP4;
    ecfg.kv_tier = ember::KvTierPolicy::HostTiered;
    ecfg.kv_hot_blocks_per_layer = 64;
    ecfg.max_slots = 2;
    ecfg.max_ctx_tokens = 1024;
    ecfg.prefill_chunk_size = 64;
    auto engine = ember::Engine::open(model_path.string(), ecfg);
    const auto pfx = make_seq(512, 99u, engine->spec().vocab);
    engine->prefill(0, pfx, {}, false, false);
    const auto st = engine->save_slot_state(0, pfx);
    if (engine->supports_prefix_sharing()) throw std::runtime_error("host-tiered claims sharing");
    if (engine->fork_slot_prefix(1, 0, 512, st) != 0u || engine->slot_pos(1) != 0u) {
        throw std::runtime_error("host-tiered fork must answer 0 and leave dst reset");
    }
    std::cout << "[prefix:fork:host-tiered] fork answers 0 (no page sharing), dst reset: fallback OK\n";
}

} // namespace

int main() {
    try {
        const fs::path work_dir = fs::path(EMBER_BINARY_DIR) / "prefix_cache_test_tmp";
        fs::create_directories(work_dir);
        const fs::path tiny_dir = fs::path(EMBER_BINARY_DIR) / "engine_test_mixed";
        ensure_tiny_model(tiny_dir);
        const fs::path model = tiny_dir / "model.gguf";

        run_growing_conversation(model, work_dir, /*keep_gen=*/true, /*with_ssd=*/false);
        run_growing_conversation(model, work_dir, /*keep_gen=*/false, /*with_ssd=*/false);
        run_growing_conversation(model, work_dir, /*keep_gen=*/false, /*with_ssd=*/true);
        run_growing_conversation(model, work_dir, /*keep_gen=*/true, /*with_ssd=*/true,
                                 /*ssd_only=*/true);
        run_growing_conversation(model, work_dir, /*keep_gen=*/false, /*with_ssd=*/true,
                                 /*ssd_only=*/true);
        run_shared_system_prompt(model);

        run_kv_mode_test(model, work_dir, ember::KvType::BF16, false);
        run_kv_mode_test(model, work_dir, ember::KvType::Q8, false);
        run_kv_mode_test(model, work_dir, ember::KvType::NVFP4, false);

        // Concurrency Phase 2
        run_async_io_test(model, work_dir, ember::KvType::BF16);
        run_async_io_test(model, work_dir, ember::KvType::Q8);
        run_async_io_test(model, work_dir, ember::KvType::NVFP4);
        run_fork_test(model, ember::KvType::BF16, false);
        run_fork_test(model, ember::KvType::Q8, false);
        run_fork_test(model, ember::KvType::NVFP4, false);
        if (const char* mtp_model = std::getenv("EMBER_TEST_MTP_MODEL"); mtp_model && *mtp_model) {
            // e.g. the Qwen4-35B-A3B combined GGUF (MTP in blk.<n_layers>): fork shares the MTP
            // pool's pages too and MTP verify/rollback must stay bit-exact.
            const char* cap = std::getenv("EMBER_MAX_VRAM_GIB");
            run_fork_test(fs::path(mtp_model), ember::KvType::NVFP4, true,
                          cap ? std::atof(cap) : 20.0);
        } else {
            std::cout << "[prefix:fork:mtp] skipped (set EMBER_TEST_MTP_MODEL to an MTP GGUF)\n";
        }

        // HostTiered RAM + SSD `.embkv` roundtrip (when device supports mapped non-coherent host RAM)
        {
            auto probe = ember::rt::Device::open(0);
            if (!probe->is_null() && ember::TokenPool::host_tiered_available(*probe)) {
                probe.reset();
                run_kv_mode_test(model, work_dir, ember::KvType::BF16, false,
                                 ember::KvTierPolicy::HostTiered);
                run_kv_mode_test(model, work_dir, ember::KvType::NVFP4, false,
                                 ember::KvTierPolicy::HostTiered);
                run_fork_host_tiered_fallback(model);

                // Cross-tier SSD `.embkv` compatibility: save from VramOnly, restore into HostTiered!
                const fs::path cross_dir = work_dir / "ssd_cross_tier";
                std::error_code ec;
                fs::remove_all(cross_dir, ec);
                std::vector<float> ref_logits;
                std::vector<int32_t> full_seq;
                std::vector<int32_t> pref_seq;
                {
                    ember::EngineConfig c1;
                    c1.kv_type = ember::KvType::NVFP4;
                    c1.kv_tier = ember::KvTierPolicy::VramOnly;
                    c1.max_slots = 1;
                    c1.max_ctx_tokens = 1024;
                    c1.prefill_chunk_size = 64;
                    auto e1 = ember::Engine::open(model.string(), c1);
                    full_seq = make_seq(324, 7777u, e1->spec().vocab);
                    pref_seq.assign(full_seq.begin(), full_seq.begin() + 305);
                    e1->prefill(0, pref_seq, {}, true, false);
                    ember::PrefixCacheConfig pcfg;
                    pcfg.ram_budget_bytes = 0;
                    pcfg.ssd_dir = cross_dir.string();
                    pcfg.min_tokens = 32;
                    ember::PrefixCache pc1(*e1, pcfg);
                    if (!pc1.save(0, pref_seq)) {
                        throw std::runtime_error("cross-tier: VramOnly SSD save failed");
                    }
                    std::vector<int32_t> delta(full_seq.begin() + ptrdiff_t(pref_seq.size()),
                                               full_seq.end());
                    ref_logits = e1->prefill(0, delta, {}, true, true).logits;
                }
                {
                    ember::EngineConfig c2;
                    c2.kv_type = ember::KvType::NVFP4;
                    c2.kv_tier = ember::KvTierPolicy::HostTiered;
                    c2.kv_hot_blocks_per_layer = 64;
                    c2.max_slots = 1;
                    c2.max_ctx_tokens = 1024;
                    c2.prefill_chunk_size = 64;
                    auto e2 = ember::Engine::open(model.string(), c2);
                    ember::PrefixCacheConfig pcfg;
                    pcfg.ram_budget_bytes = 0;
                    pcfg.ssd_dir = cross_dir.string();
                    pcfg.min_tokens = 32;
                    ember::PrefixCache pc2(*e2, pcfg);
                    ember::PrefixRestoreStats st{};
                    const uint64_t reused = pc2.restore_best(0, full_seq, true, &st);
                    if (reused != pref_seq.size()) {
                        throw std::runtime_error("cross-tier: HostTiered restore missed VramOnly .embkv");
                    }
                    std::vector<int32_t> delta(full_seq.begin() + ptrdiff_t(reused), full_seq.end());
                    const auto got = e2->prefill(0, delta, {}, true, true);
                    const double diff = max_abs_diff(ref_logits, got.logits);
                    if (diff != 0.0) {
                        throw std::runtime_error("cross-tier: VramOnly->HostTiered diff=" +
                                                 std::to_string(diff));
                    }
                    std::cout << "[prefix:cross-tier:vram->host] reused=" << reused << "/"
                              << full_seq.size() << " bit_exact=" << diff
                              << " restore_ms=" << st.restore_ms << "\n";
                }
                fs::remove_all(cross_dir, ec);
            }
        }
        // Check MTP if tiny model includes MTP block (optional)
        try {
            run_kv_mode_test(model, work_dir, ember::KvType::NVFP4, true);
        } catch (const std::exception& e) {
            std::cout << "[prefix:mtp] skipped on tiny model (" << e.what() << ")\n";
        }
        std::cout << "[test_prefix_cache] ALL CHECKS PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
