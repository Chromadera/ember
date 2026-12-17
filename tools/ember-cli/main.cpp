// ember-cli — Inference CLI for Qwen4-35B-A3B and Qwen3.8-Flash-Next (GGUF / FITQ).
#include "ember/chat.h"
#include "ember/engine.h"
#include "ember/prefix_cache.h"
#include "ember/tokenizer.h"
#include "ember/version.h"
#include "ember/vision.h"

#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

uint64_t mix_cli_seed(uint64_t base, uint64_t step) {
    uint64_t x = (base ? base : 1ull) ^ ((step + 1ull) * 0x9E3779B97F4A7C15ull);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return x ? x : 1ull;
}

void print_usage(const char* argv0) {
    std::cerr << "Usage: " << argv0 << " --model <path.gguf|path.fitq|dir> [options]\n"
              << "  --prompt, -p <text>       UTF-8 prompt text\n"
              << "  --prompt-file <path>      Read UTF-8 prompt text from file (for >32K prompts)\n"
              << "  --mmproj <path.gguf>      Multimodal vision projector GGUF\n"
              << "  --image <path>            Image file (PNG/JPEG/BMP/WebP; repeatable, requires --mmproj)\n"
              << "  --vision-cpu              Encode images on the CPU only (no VRAM for the ViT)\n"
              << "  --tokens <id,id,...>      Explicit prompt token IDs\n"
              << "  --max-tokens <n>          Tokens to generate (default: 32)\n"
              << "  --kv-type <bf16|q8|nvfp4> KV cache format (default: bf16)\n"
              << "  --kv-tier <auto|host>     QSA KV placement (default: auto; vram is a deprecated alias)\n"
              << "  --kv-hot-blocks <n>       HostTiered VRAM hot blocks/layer (default: 4096)\n"
              << "  --temp <float>            Sampling temperature, 0=greedy (default: 0.0)\n"
              << "  --top-k <int>             Top-k candidates (default: 0)\n"
              << "  --top-p <float>           Top-p threshold (default: 1.0)\n"
              << "  --min-p <float>           Min-p threshold (default: 0.0)\n"
              << "  --presence-penalty <f>    Presence penalty (default: 0.0)\n"
              << "  --seed <uint64>           Base RNG seed (default: 1234)\n"
              << "  --max-ctx <n>             Max context tokens; 0 = auto (min(262144, model ctx_train))\n"
              << "  --prefill-chunk <n>       Prefill window chunk size (default: 512)\n"
              << "  --no-prefill              Force token-by-token decode_step for prompt\n"
              << "  --no-graph                Disable hipGraph capture/replay in decode_step\n"
              << "  --mtp                     Enable lossless MTP speculative decoding\n"
              << "  --mtp-model <path.gguf>   Standalone MTP GGUF (implies --mtp)\n"
              << "  --mtp-draft <1..5>        Max MTP draft tokens per round (default: 3)\n"
              << "  --mtp-fixed               Use fixed MTP draft depth (disable adaptive EMA)\n"
              << "  --mtp-draft-vocab <n>     Score only the first n LM-head rows in MTP draft steps (0 = full)\n"
              << "  --indexer-keys <int8|bf16> QSA indexer block-key storage (default: int8)\n"
              << "  --dflash2 <path>          Enable DFlash2 speculative decoding (HF dir or .fitq)\n"
              << "  --dflash2-block-size <N>  Max DFlash2 verify block width 2..8 (default: 8)\n"
              << "  --dflash2-codebooks-ram   Keep DFlash2 selector codebooks in pinned RAM\n"
              << "  --dflash2-fixed           Disable adaptive DFlash2 verify width\n"
              << "  --no-suffix-draft         Disable lossless 4-gram suffix-lookup drafter\n"
              << "  --ngram-table <path>      External PLE n-gram table override (sharded BF16/FP8 dir or .gguf)\n"
              << "  --slots <n>               Max concurrent slots (default: 1)\n"
              << "  --bench-batch <n>         Benchmark N concurrent slots in batched decode_step\n"
              << "  --device <id>             HIP device ordinal (default: -1 = auto best RDNA3+ GPU)\n"
              << "  --vram-cap-gib <float>    Cap VRAM budget in GiB (e.g. 16 for 16 GB sim)\n"
              << "  --vram-reserve-mib <n>    VRAM reserve in MiB (default: auto, up to 1024 native / 1536 WSL)\n"
              << "  --cpu-threads <n>         CPU threads for cold experts (default: auto)\n"
              << "  --expert-profile <path>   Routing profile for static hot-expert fill\n"
              << "  --dump-profile <path>     Write observed routing profile on exit\n"
              << "  --no-lfu                  Disable online LFU expert hot-swap\n"
              << "  --warm-cold               Pre-fault cold experts into host RAM after load\n"
              << "  --prefix-cache-dir <dir>  Persistent SSD KV+GDN prefix cache directory\n"
              << "  --prefix-cache-ram-mib <n>RAM prefix LRU MiB (default 0=direct SSD)\n"
              << "  --chat                    Apply detected chat template\n"
              << "  --no-think                Disable thinking in chat mode\n"
              << "  --ignore-eos              Do not stop on EOS token\n"
              << "  --print-ids               Print generated token IDs to stderr\n"
              << "  --print-mem               Print engine memory report\n"
              << "  --version, -V             Print version and exit\n";
}

ember::KvType parse_kv_type(const std::string& s) {
    if (s == "bf16" || s == "BF16") return ember::KvType::BF16;
    if (s == "q8" || s == "Q8" || s == "q8_0") return ember::KvType::Q8;
    if (s == "nvfp4" || s == "NVFP4") return ember::KvType::NVFP4;
    throw std::runtime_error("unknown --kv-type: " + s);
}

ember::KvTierPolicy parse_kv_tier(const std::string& s) {
    if (s == "auto" || s == "AUTO") return ember::KvTierPolicy::Auto;
    if (s == "vram" || s == "VRAM" || s == "vram_only") {
        std::cerr << "[ember-cli] warning: --kv-tier vram is deprecated and now "
                     "means auto (placement follows the shared pool)\n";
        return ember::KvTierPolicy::Auto;
    }
    if (s == "host" || s == "HOST" || s == "host_tiered") return ember::KvTierPolicy::HostTiered;
    throw std::runtime_error("unknown --kv-tier: " + s);
}

std::vector<uint32_t> parse_token_csv(const std::string& csv) {
    std::vector<uint32_t> out;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        const long long v = std::stoll(item);
        if (v < 0) throw std::runtime_error("negative token id in --tokens");
        out.push_back(uint32_t(v));
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string model_path;
        std::string mmproj_path;
        bool vision_cpu = false;
        std::vector<std::string> image_paths;
        std::string prompt;
        std::string tokens_csv;
        std::string tokens_u32_path;
        size_t prompt_len_target = 0;
        uint32_t max_tokens = 32;
        uint32_t bench_batch = 0;
        ember::EngineConfig ecfg;
        float temp = 0.0f;
        int32_t top_k = 0;
        float top_p = 1.0f;
        float min_p = 0.0f;
        float presence_penalty = 0.0f;
        uint64_t seed = 1234;
        bool use_chat = false;
        bool no_think = false;
        bool no_prefill = false;
        bool ignore_eos = false;
        bool print_ids = false;
        bool print_mem = false;
        std::string prefix_cache_dir;
        uint64_t prefix_cache_ram_mib = 0;

        auto need_arg = [&](int& i, const char* flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + flag);
            return argv[++i];
        };

        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--help" || a == "-h") {
                print_usage(argv[0]);
                return 0;
            } else if (a == "--version" || a == "-V") {
                std::cout << "ember-cli " << EMBER_VERSION << " (" << EMBER_GIT_SHA << ")\n";
                return 0;
            } else if (a == "--model") {
                model_path = need_arg(i, "--model");
            } else if (a == "--mmproj") {
                mmproj_path = need_arg(i, "--mmproj");
            } else if (a == "--image") {
                image_paths.push_back(need_arg(i, "--image"));
            } else if (a == "--vision-cpu") {
                vision_cpu = true;
            } else if (a == "--prompt" || a == "-p") {
                prompt = need_arg(i, "--prompt");
            } else if (a == "--prompt-file") {
                const std::string pf_path = need_arg(i, "--prompt-file");
                std::ifstream pin(pf_path, std::ios::binary);
                if (!pin) throw std::runtime_error("cannot open --prompt-file: " + pf_path);
                prompt.assign((std::istreambuf_iterator<char>(pin)),
                              std::istreambuf_iterator<char>());
            } else if (a == "--tokens") {
                tokens_csv = need_arg(i, "--tokens");
            } else if (a == "--tokens-u32") {
                tokens_u32_path = need_arg(i, "--tokens-u32");
            } else if (a == "--prompt-len") {
                prompt_len_target = std::stoull(need_arg(i, "--prompt-len"));
            } else if (a == "--max-tokens") {
                max_tokens = uint32_t(std::stoul(need_arg(i, "--max-tokens")));
            } else if (a == "--kv-type") {
                ecfg.kv_type = parse_kv_type(need_arg(i, "--kv-type"));
            } else if (a == "--kv-tier") {
                ecfg.kv_tier = parse_kv_tier(need_arg(i, "--kv-tier"));
            } else if (a == "--kv-hot-blocks") {
                ecfg.kv_hot_blocks_per_layer = uint32_t(std::stoul(need_arg(i, "--kv-hot-blocks")));
                ecfg.kv_hot_blocks_explicit = true;
            } else if (a == "--temp") {
                temp = std::stof(need_arg(i, "--temp"));
            } else if (a == "--top-k") {
                top_k = std::stoi(need_arg(i, "--top-k"));
            } else if (a == "--top-p") {
                top_p = std::stof(need_arg(i, "--top-p"));
            } else if (a == "--min-p") {
                min_p = std::stof(need_arg(i, "--min-p"));
            } else if (a == "--presence-penalty") {
                presence_penalty = std::stof(need_arg(i, "--presence-penalty"));
            } else if (a == "--seed") {
                seed = std::stoull(need_arg(i, "--seed"));
            } else if (a == "--max-ctx") {
                ecfg.max_ctx_tokens = std::stoull(need_arg(i, "--max-ctx"));
            } else if (a == "--prefill-chunk") {
                ecfg.prefill_chunk_size = uint32_t(std::stoul(need_arg(i, "--prefill-chunk")));
            } else if (a == "--no-prefill") {
                no_prefill = true;
            } else if (a == "--no-graph") {
                ecfg.use_hip_graph = false;
            } else if (a == "--mtp") {
                ecfg.enable_mtp = true;
            } else if (a == "--mtp-model") {
                ecfg.mtp_model_path = need_arg(i, "--mtp-model");
                ecfg.enable_mtp = true;
            } else if (a == "--mtp-draft") {
                ecfg.mtp_max_draft = uint32_t(std::stoul(need_arg(i, "--mtp-draft")));
            } else if (a == "--mtp-fixed") {
                ecfg.mtp_adaptive = false;
            } else if (a == "--mtp-draft-vocab") {
                ecfg.mtp_draft_vocab = uint32_t(std::stoul(need_arg(i, "--mtp-draft-vocab")));
            } else if (a == "--indexer-keys") {
                const std::string t = need_arg(i, "--indexer-keys");
                if (t == "int8") ecfg.indexer_int8 = true;
                else if (t == "bf16") ecfg.indexer_int8 = false;
                else throw std::runtime_error("bad --indexer-keys (int8|bf16)");
            } else if (a == "--dflash2") {
                ecfg.dflash2_model_path = need_arg(i, "--dflash2");
                ecfg.enable_dflash2 = true;
            } else if (a == "--dflash2-block-size") {
                ecfg.dflash2_max_verify = uint32_t(std::stoul(need_arg(i, "--dflash2-block-size")));
            } else if (a == "--dflash2-codebooks-ram") {
                ecfg.dflash2_codebooks_in_ram = true;
            } else if (a == "--dflash2-fixed") {
                ecfg.dflash2_adaptive = false;
            } else if (a == "--no-suffix-draft") {
                ecfg.enable_suffix_draft = false;
            } else if (a == "--ngram-table") {
                ecfg.ngram_table_path = need_arg(i, "--ngram-table");
            } else if (a == "--slots") {
                ecfg.max_slots = uint32_t(std::stoul(need_arg(i, "--slots")));
            } else if (a == "--bench-batch") {
                bench_batch = uint32_t(std::stoul(need_arg(i, "--bench-batch")));
            } else if (a == "--device") {
                ecfg.device_ordinal = std::stoi(need_arg(i, "--device"));
            } else if (a == "--vram-cap-gib") {
                ecfg.vram_cap_gib = std::stod(need_arg(i, "--vram-cap-gib"));
            } else if (a == "--vram-reserve-mib") {
                ecfg.vram_reserve_mib = std::stoull(need_arg(i, "--vram-reserve-mib"));
            } else if (a == "--cpu-threads") {
                ecfg.cpu_threads = uint32_t(std::stoul(need_arg(i, "--cpu-threads")));
            } else if (a == "--expert-profile") {
                ecfg.expert_profile_path = need_arg(i, "--expert-profile");
            } else if (a == "--dump-profile") {
                ecfg.dump_profile_path = need_arg(i, "--dump-profile");
            } else if (a == "--no-lfu") {
                ecfg.online_lfu = false;
            } else if (a == "--warm-cold") {
                ecfg.warm_cold_experts = true;
            } else if (a == "--prefix-cache-dir") {
                prefix_cache_dir = need_arg(i, "--prefix-cache-dir");
            } else if (a == "--prefix-cache-ram-mib") {
                prefix_cache_ram_mib = std::stoull(need_arg(i, "--prefix-cache-ram-mib"));
            } else if (a == "--chat") {
                use_chat = true;
            } else if (a == "--no-think") {
                no_think = true;
            } else if (a == "--ignore-eos") {
                ignore_eos = true;
            } else if (a == "--print-ids") {
                print_ids = true;
            } else if (a == "--print-mem") {
                print_mem = true;
            } else {
                throw std::runtime_error("unknown argument: " + a);
            }
        }

        if (model_path.empty()) {
            print_usage(argv[0]);
            return 1;
        }
        if (bench_batch > 0) {
            ecfg.max_slots = std::max(ecfg.max_slots, bench_batch);
            const uint32_t win_w = ecfg.enable_dflash2
                ? ecfg.dflash2_max_verify
                : (ecfg.enable_mtp ? (1u + ecfg.mtp_max_draft) : 1u);
            const uint32_t need_batch = std::min<uint32_t>(16u, bench_batch * win_w);
            ecfg.max_batch = std::max(ecfg.max_batch, need_batch);
        } else if (ecfg.enable_dflash2) {
            ecfg.max_batch = std::max<uint32_t>(ecfg.max_batch, ecfg.dflash2_max_verify);
        } else if (ecfg.enable_mtp) {
            ecfg.max_batch = std::max<uint32_t>(ecfg.max_batch, 1u + ecfg.mtp_max_draft);
        }

        if (!image_paths.empty() && mmproj_path.empty()) {
            throw std::runtime_error("--image requires --mmproj <path.gguf>");
        }

        auto engine = ember::Engine::open(model_path, ecfg);
        auto tok = engine->load_tokenizer();

        // Encode images on GPU if --mmproj + --image were provided, then release ViT VRAM.
        std::vector<ember::EncodedImage> encoded_images;
        if (!image_paths.empty()) {
            const auto t_v0 = std::chrono::steady_clock::now();
            ember::rt::StreamHandle vstream{};
            std::unique_ptr<ember::VisionEncoder> vis;
            if (vision_cpu) {
                vis = ember::VisionEncoder::open_cpu(mmproj_path, ecfg.cpu_threads);
            } else {
                vstream = engine->device().make_stream();
                vis = ember::VisionEncoder::open(mmproj_path, engine->device(), vstream);
            }
            vis->validate_for_model(engine->spec());
            std::vector<ember::PreprocessedImage> pre_batch;
            pre_batch.reserve(image_paths.size());
            for (const auto& ipath : image_paths) {
                pre_batch.push_back(ember::preprocess_image(ember::load_image_file(ipath),
                                                            vis->spec()));
            }
            encoded_images = vis->encode_batch(pre_batch);
            const auto t_v1 = std::chrono::steady_clock::now();
            const double vis_ms =
                std::chrono::duration<double, std::milli>(t_v1 - t_v0).count();
            uint64_t tot_img_tok = 0;
            for (const auto& ei : encoded_images) tot_img_tok += ei.n_tokens();
            std::cerr << "[ember-vision] images=" << encoded_images.size()
                      << " tokens=" << tot_img_tok
                      << " backend=" << (vis->is_cpu() ? "cpu" : "gpu")
                      << " vram_mib=" << (double(vis->vram_bytes()) / (1024.0 * 1024.0))
                      << " host_mib=" << (double(vis->host_bytes()) / (1024.0 * 1024.0))
                      << " elapsed_ms=" << vis_ms << "\n";
            vis.reset();
            if (vstream) engine->device().destroy_stream(vstream);
        }

        if (print_mem) {
            std::cerr << engine->memory_report() << "\n";
        }

        std::vector<uint32_t> prompt_ids;
        std::vector<ember::ImageEmbedSlice> image_slices;
        if (!tokens_u32_path.empty()) {
            FILE* f = std::fopen(tokens_u32_path.c_str(), "rb");
            if (!f) throw std::runtime_error("cannot open --tokens-u32: " + tokens_u32_path);
            std::fseek(f, 0, SEEK_END);
            const long nb = std::ftell(f);
            std::fseek(f, 0, SEEK_SET);
            if (nb <= 0 || nb % 4 != 0) {
                std::fclose(f);
                throw std::runtime_error("invalid .u32 token file: " + tokens_u32_path);
            }
            std::vector<uint32_t> raw(size_t(nb) / 4);
            if (std::fread(raw.data(), 4, raw.size(), f) != raw.size()) {
                std::fclose(f);
                throw std::runtime_error("short read on --tokens-u32: " + tokens_u32_path);
            }
            std::fclose(f);
            const size_t want = prompt_len_target > 0 ? prompt_len_target : raw.size();
            prompt_ids.reserve(want);
            while (prompt_ids.size() < want) {
                const size_t take = std::min(raw.size(), want - prompt_ids.size());
                prompt_ids.insert(prompt_ids.end(), raw.begin(), raw.begin() + ptrdiff_t(take));
            }
        } else if (!tokens_csv.empty()) {
            prompt_ids = parse_token_csv(tokens_csv);
        } else if (use_chat) {
            ember::ChatOptions copts;
            copts.chat_template = engine->detect_chat_template();
            if (no_think) copts.reasoning_effort = ember::ReasoningEffort::Off;
            ember::ChatMessage umsg{ember::ChatRole::User, prompt, "", {}, "", "", {}};
            for (const auto& ei : encoded_images) umsg.image_token_counts.push_back(ei.n_tokens());
            std::vector<ember::ChatMessage> msgs = {std::move(umsg)};
            prompt_ids = ember::format_chat(tok, msgs, copts);
        } else {
            if (tok.add_bos() && tok.has_bos()) prompt_ids.push_back(tok.bos_id());
            if (!encoded_images.empty()) {
                const int32_t vs = tok.token_id("<|vision_start|>");
                const int32_t ip = tok.token_id("<|image_pad|>");
                const int32_t ve = tok.token_id("<|vision_end|>");
                if (vs < 0 || ip < 0 || ve < 0) {
                    throw std::runtime_error(
                        "tokenizer missing <|vision_start|>/<|image_pad|>/<|vision_end|> tokens");
                }
                for (const auto& ei : encoded_images) {
                    prompt_ids.push_back(uint32_t(vs));
                    prompt_ids.insert(prompt_ids.end(), ei.n_tokens(), uint32_t(ip));
                    prompt_ids.push_back(uint32_t(ve));
                }
            }
            const auto enc = tok.encode(prompt, /*parse_special=*/true);
            prompt_ids.insert(prompt_ids.end(), enc.begin(), enc.end());
        }

        if (!encoded_images.empty()) {
            const int32_t ip = tok.token_id("<|image_pad|>");
            if (ip < 0) {
                throw std::runtime_error("tokenizer missing <|image_pad|> token");
            }
            size_t scan = 0;
            for (const auto& ei : encoded_images) {
                while (scan < prompt_ids.size() && int32_t(prompt_ids[scan]) != ip) ++scan;
                const size_t nt = ei.n_tokens();
                if (scan + nt > prompt_ids.size()) {
                    throw std::runtime_error(
                        "multimodal prompt missing expected <|image_pad|> tokens");
                }
                image_slices.push_back(ember::ImageEmbedSlice{
                    scan, ei.grid_t, ei.grid_h, ei.grid_w, ei.spatial_merge, ei.embeds.data()});
                scan += nt;
            }
        }

        if (prompt_ids.empty()) {
            if (tok.has_bos()) {
                prompt_ids.push_back(tok.bos_id());
            } else {
                prompt_ids.push_back(uint32_t(engine->spec().bos_token_id));
            }
        }

        auto make_sample = [&](uint64_t step_idx) {
            ember::kern::SampleParams sp;
            sp.temperature = temp;
            sp.top_k = top_k;
            sp.top_p = top_p;
            sp.min_p = min_p;
            sp.presence_penalty = presence_penalty;
            sp.seed = mix_cli_seed(seed, step_idx);
            return sp;
        };

        auto is_eos_id = [&](int32_t id) {
            return (int64_t(id) == engine->spec().eos_token_id) ||
                   (tok.has_eos() && uint32_t(id) == tok.eos_id());
        };

        ember::Tokenizer::StreamDecoder stream_dec(&tok);
        std::vector<int32_t> gen_ids;
        gen_ids.reserve(max_tokens);

        const auto t_start = std::chrono::steady_clock::now();
        std::chrono::steady_clock::time_point t_prefill_done;
        size_t decode_steps = 0;

        if (bench_batch > 0) {
            // Distinct prompt per slot (never repeat an identical prompt inside one timing cell).
            std::vector<int32_t> cur_tok(bench_batch, 0);
            for (uint32_t s = 0; s < bench_batch; ++s) {
                std::vector<int32_t> slot_prompt;
                slot_prompt.reserve(prompt_ids.size());
                const size_t shift = (prompt_ids.size() >= 64) ? (size_t(s) * 97u) : 0u;
                for (size_t i = 0; i < prompt_ids.size(); ++i) {
                    const size_t idx = (i + shift) % prompt_ids.size();
                    int32_t id = int32_t(prompt_ids[idx]);
                    if (i == 0 && prompt_ids.size() < 64) {
                        id = int32_t((uint32_t(id) + s * 131u + 17u) % engine->spec().vocab);
                    }
                    slot_prompt.push_back(id);
                }
                const ember::StepOutput pf_out = engine->prefill(
                    s, slot_prompt, make_sample(s), /*update_seen=*/true);
                cur_tok[s] = pf_out.tokens[0];
            }
            t_prefill_done = std::chrono::steady_clock::now();

            std::chrono::steady_clock::time_point t_steady_start = t_prefill_done;
            size_t steady_tokens = 0;
            size_t steady_rounds = 0;
            uint64_t mtp_rounds = 0, mtp_drafted = 0, mtp_accepted = 0;

            if (engine->has_speculative()) {
                std::vector<ember::SpecSlotReq> sbatch(bench_batch);
                std::vector<uint32_t> per_slot_gen(bench_batch, 0);
                uint64_t round = 0;
                const size_t target_total = size_t(bench_batch) * max_tokens;
                while (decode_steps < target_total) {
                    if (round == 2u) t_steady_start = std::chrono::steady_clock::now();
                    for (uint32_t s = 0; s < bench_batch; ++s) {
                        sbatch[s].slot = s;
                        sbatch[s].token_id = cur_tok[s];
                        sbatch[s].update_seen = true;
                        sbatch[s].sample = make_sample(round * bench_batch + s);
                        sbatch[s].draft_override = -1;
                    }
                    const auto sout = engine->speculative_step(sbatch);
                    size_t round_emitted = 0;
                    for (uint32_t s = 0; s < bench_batch; ++s) {
                        const auto& r = sout.results[s];
                        cur_tok[s] = r.emitted.back();
                        per_slot_gen[s] += uint32_t(r.emitted.size());
                        round_emitted += r.emitted.size();
                        mtp_drafted += r.drafted;
                        mtp_accepted += r.accepted;
                    }
                    decode_steps += round_emitted;
                    if (round >= 2u) {
                        steady_tokens += round_emitted;
                        ++steady_rounds;
                    }
                    ++mtp_rounds;
                    ++round;
                }
            } else {
                std::vector<ember::SlotToken> batch(bench_batch);
                for (uint32_t g = 0; g < max_tokens; ++g) {
                    if (g == 2u) t_steady_start = std::chrono::steady_clock::now();
                    for (uint32_t s = 0; s < bench_batch; ++s) {
                        batch[s].slot = s;
                        batch[s].token_id = cur_tok[s];
                        batch[s].update_seen = true;
                        batch[s].sample = make_sample(uint64_t(g) * bench_batch + s);
                    }
                    const auto step_out = engine->decode_step(batch);
                    for (uint32_t s = 0; s < bench_batch; ++s) cur_tok[s] = step_out.tokens[s];
                    decode_steps += bench_batch;
                    if (g >= 2u) {
                        steady_tokens += bench_batch;
                        ++steady_rounds;
                    }
                }
            }
            const auto t_end = std::chrono::steady_clock::now();
            const double prefill_s =
                std::chrono::duration<double>(t_prefill_done - t_start).count();
            const double decode_s =
                std::chrono::duration<double>(t_end - t_prefill_done).count();
            const double steady_s =
                std::chrono::duration<double>(t_end - t_steady_start).count();
            const double agg_tps = decode_s > 0.0 ? double(decode_steps) / decode_s : 0.0;
            const double steady_tps =
                (steady_s > 0.0 && steady_tokens > 0) ? double(steady_tokens) / steady_s : 0.0;
            std::cerr << "[ember-cli-batch] slots=" << bench_batch
                      << " prompt_per_slot=" << prompt_ids.size()
                      << " steps=" << max_tokens
                      << " total_gen=" << decode_steps
                      << " prefill_s=" << prefill_s
                      << " decode_s=" << decode_s
                      << " agg_tok_s=" << agg_tps
                      << " steady_agg_tok_s=" << steady_tps
                      << " steady_ms_per_step="
                      << (steady_rounds > 0 ? (steady_s * 1000.0 / double(steady_rounds)) : 0.0);
            if (engine->has_speculative()) {
                const double acc_rate =
                    mtp_drafted > 0 ? double(mtp_accepted) / double(mtp_drafted) : 0.0;
                const double tok_per_round =
                    mtp_rounds > 0 ? double(decode_steps) / double(mtp_rounds * bench_batch) : 0.0;
                const char* pfx = engine->has_dflash2() ? "dflash2" : "mtp";
                std::cerr << " " << pfx << "_rounds=" << mtp_rounds
                          << " " << pfx << "_drafted=" << mtp_drafted
                          << " " << pfx << "_accepted=" << mtp_accepted
                          << " " << pfx << "_accept_rate=" << acc_rate
                          << " " << pfx << "_tok_per_round=" << tok_per_round;
                if (engine->has_dflash2()) {
                    const auto ss = engine->speculative_stats();
                    std::cerr << " dflash2_draft_ms=" << ss.draft_ms
                              << " dflash2_verify_ms=" << ss.verify_ms
                              << " dflash2_commit_ms=" << ss.commit_ms;
                }
            }
            std::cerr << "\n";
            return 0;
        }

        uint64_t mtp_rounds = 0, mtp_drafted = 0, mtp_accepted = 0;
        if (!no_prefill || !image_slices.empty()) {
            std::vector<int32_t> prompt_i32;
            prompt_i32.reserve(prompt_ids.size());
            for (uint32_t id : prompt_ids) prompt_i32.push_back(int32_t(id));

            std::unique_ptr<ember::PrefixCache> pcache;
            uint64_t reused_toks = 0;
            if (!prefix_cache_dir.empty() && image_slices.empty()) {
                ember::PrefixCacheConfig pcfg;
                pcfg.ram_budget_bytes = prefix_cache_ram_mib << 20;
                pcfg.ssd_dir = prefix_cache_dir;
                pcache = std::make_unique<ember::PrefixCache>(*engine, pcfg);
                ember::PrefixRestoreStats pstats{};
                reused_toks = pcache->restore_best(0, prompt_i32, /*require_strict_prefix=*/true, &pstats);
                if (reused_toks > 0u) {
                    const char* tname = (pstats.tier == ember::PrefixHitTier::Ram) ? "ram" : "ssd";
                    std::cerr << "[prefix-cache] hit tier=" << tname
                              << " reused=" << reused_toks << "/" << prompt_i32.size()
                              << " (" << (100.0 * double(reused_toks) / double(prompt_i32.size()))
                              << "%) restore_ms=" << pstats.restore_ms << "\n";
                }
            }

            ember::StepOutput pf_out;
            if (!image_slices.empty()) {
                pf_out = engine->prefill_multimodal(
                    0, ember::PrefillInput{std::move(prompt_i32), std::move(image_slices)},
                    make_sample(0), /*update_seen=*/(max_tokens > 0));
            } else if (reused_toks > 0u) {
                std::vector<int32_t> delta(prompt_i32.begin() + ptrdiff_t(reused_toks), prompt_i32.end());
                pf_out = engine->prefill(0, delta, make_sample(0), /*update_seen=*/(max_tokens > 0));
            } else {
                pf_out = engine->prefill(0, prompt_i32, make_sample(0), /*update_seen=*/(max_tokens > 0));
            }
            t_prefill_done = std::chrono::steady_clock::now();

            if (pcache && image_slices.empty()) {
                const auto t_sv0 = std::chrono::steady_clock::now();
                const bool saved = pcache->save(0, prompt_i32);
                const double sv_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_sv0).count();
                if (saved) {
                    std::cerr << "[prefix-cache] saved prompt snapshot pos=" << prompt_i32.size()
                              << " save_ms=" << sv_ms << "\n";
                }
            }

            if (max_tokens > 0) {
                int32_t out_id = pf_out.tokens[0];
                gen_ids.push_back(out_id);
                bool stopped = (!ignore_eos && is_eos_id(out_id));
                if (!stopped) {
                    const std::string piece = stream_dec.feed(uint32_t(out_id));
                    if (!piece.empty()) std::cout << piece << std::flush;
                }
                int32_t next_in = out_id;
                if (engine->has_speculative()) {
                    while (!stopped && gen_ids.size() < max_tokens) {
                        ember::SpecSlotReq req;
                        req.slot = 0;
                        req.token_id = next_in;
                        req.update_seen = true;
                        req.sample = make_sample(uint64_t(gen_ids.size()));
                        req.draft_override = -1;

                        const auto sout = engine->speculative_step({req});
                        const auto& res = sout.results[0];
                        ++mtp_rounds;
                        mtp_drafted += res.drafted;
                        mtp_accepted += res.accepted;

                        for (int32_t tok_id : res.emitted) {
                            if (gen_ids.size() >= max_tokens) break;
                            ++decode_steps;
                            gen_ids.push_back(tok_id);
                            if (!ignore_eos && is_eos_id(tok_id)) {
                                stopped = true;
                                break;
                            }
                            const std::string piece = stream_dec.feed(uint32_t(tok_id));
                            if (!piece.empty()) std::cout << piece << std::flush;
                            next_in = tok_id;
                        }
                    }
                } else {
                    for (uint32_t g = 1; !stopped && g < max_tokens; ++g) {
                        ember::SlotToken st;
                        st.slot = 0;
                        st.token_id = next_in;
                        st.update_seen = true;
                        st.sample = make_sample(g);

                        const auto step_out = engine->decode_step({st});
                        ++decode_steps;
                        out_id = step_out.tokens[0];
                        gen_ids.push_back(out_id);

                        if (!ignore_eos && is_eos_id(out_id)) {
                            stopped = true;
                            break;
                        }
                        const std::string piece = stream_dec.feed(uint32_t(out_id));
                        if (!piece.empty()) std::cout << piece << std::flush;
                        next_in = out_id;
                    }
                }
            }
        } else {
            for (size_t i = 0; i + 1 < prompt_ids.size(); ++i) {
                ember::SlotToken st;
                st.slot = 0;
                st.token_id = int32_t(prompt_ids[i]);
                st.update_seen = false;
                engine->decode_step({st});
            }
            t_prefill_done = std::chrono::steady_clock::now();

            int32_t next_in = int32_t(prompt_ids.back());
            for (uint32_t g = 0; g < max_tokens; ++g) {
                ember::SlotToken st;
                st.slot = 0;
                st.token_id = next_in;
                st.update_seen = true;
                st.sample = make_sample(g);

                const auto step_out = engine->decode_step({st});
                ++decode_steps;
                const int32_t out_id = step_out.tokens[0];
                gen_ids.push_back(out_id);

                if (!ignore_eos && is_eos_id(out_id)) break;

                const std::string piece = stream_dec.feed(uint32_t(out_id));
                if (!piece.empty()) std::cout << piece << std::flush;
                next_in = out_id;
            }
        }

        const std::string tail = stream_dec.finish();
        if (!tail.empty()) std::cout << tail;
        std::cout << "\n";

        const auto t_end = std::chrono::steady_clock::now();
        const double prefill_s =
            std::chrono::duration<double>(t_prefill_done - t_start).count();
        const double decode_s =
            std::chrono::duration<double>(t_end - t_prefill_done).count();
        const double pf_tps = prefill_s > 0.0 ? double(prompt_ids.size()) / prefill_s : 0.0;
        const double dec_tps =
            (decode_s > 0.0 && decode_steps > 0) ? double(decode_steps) / decode_s : 0.0;

        std::cerr << "[ember-cli] prompt_tokens=" << prompt_ids.size()
                  << " generated=" << gen_ids.size()
                  << " prefill_s=" << prefill_s
                  << " prefill_tok_s=" << pf_tps
                  << " decode_s=" << decode_s
                  << " decode_tok_s=" << dec_tps;
        if (engine->has_speculative()) {
            const double acc_rate =
                mtp_drafted > 0 ? double(mtp_accepted) / double(mtp_drafted) : 0.0;
            const double tok_per_round =
                mtp_rounds > 0 ? double(decode_steps) / double(mtp_rounds) : 0.0;
            const char* pfx = engine->has_dflash2() ? "dflash2" : "mtp";
            std::cerr << " " << pfx << "_rounds=" << mtp_rounds
                      << " " << pfx << "_drafted=" << mtp_drafted
                      << " " << pfx << "_accepted=" << mtp_accepted
                      << " " << pfx << "_accept_rate=" << acc_rate
                      << " " << pfx << "_tok_per_round=" << tok_per_round;
            if (engine->has_dflash2()) {
                const auto ss = engine->speculative_stats();
                std::cerr << " dflash2_draft_ms=" << ss.draft_ms
                          << " dflash2_verify_ms=" << ss.verify_ms
                          << " dflash2_commit_ms=" << ss.commit_ms;
            }
        }
        std::cerr << "\n";

        if (print_ids) {
            std::cerr << "[ember-cli] gen_ids=";
            for (size_t i = 0; i < gen_ids.size(); ++i) {
                std::cerr << (i ? "," : "") << gen_ids[i];
            }
            std::cerr << "\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ember-cli error: " << e.what() << "\n";
        return 1;
    }
}
