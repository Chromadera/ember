// ember-inspect main (see placement.h for the synopsis).
#include "placement.h"
#include "ember/version.h"

#include <cstdio>
#include <cstring>
#include <string>

namespace {

void usage(const char* argv0) {
    std::fprintf(stderr,
                 "usage: %s <model.gguf|model.fitq|dir> [--vram-gib X] [--ram-gib Y] [--ctx N] [--reserve-gib R] [--kv-type nvfp4|bf16|q8] [--json]\n"
                 "  --kv-type     K/V cache element type: nvfp4 (server default; CLI default bf16), bf16 or q8\n"
                 "  --vram-gib    VRAM budget for the placement estimate (default 24)\n"
                 "  --ram-gib     system RAM budget (default 64)\n"
                 "  --ctx         context for the KV estimate (default: the model's train context)\n"
                 "  --reserve-gib VRAM reserve kept free (default 1.5, the WSL/WDDM value)\n"
                 "  --json        one JSON object with the same content\n"
                 "  --version,-V  print version and exit\n",
                 argv0);
}

bool parse_double(const char* s, double& out) {
    char* end = nullptr;
    out = std::strtod(s, &end);
    return end && *end == '\0';
}

bool parse_u64(const char* s, uint64_t& out) {
    char* end = nullptr;
    out = std::strtoull(s, &end, 10);
    return end && *end == '\0';
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        usage(argv[0]);
        return 2;
    }
    std::string path;
    ember::PlacementInput in;
    bool json = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            usage(argv[0]);
            return 0;
        } else if (a == "--version" || a == "-V") {
            std::printf("ember-inspect %s (%s)\n", EMBER_VERSION, EMBER_GIT_SHA);
            return 0;
        } else if (a == "--json") {
            json = true;
        } else if (a == "--vram-gib" && i + 1 < argc) {
            if (!parse_double(argv[++i], in.vram_gib) || in.vram_gib <= 0) {
                std::fprintf(stderr, "bad --vram-gib\n");
                return 2;
            }
        } else if (a == "--ram-gib" && i + 1 < argc) {
            if (!parse_double(argv[++i], in.ram_gib) || in.ram_gib <= 0) {
                std::fprintf(stderr, "bad --ram-gib\n");
                return 2;
            }
        } else if (a == "--ctx" && i + 1 < argc) {
            if (!parse_u64(argv[++i], in.ctx)) {
                std::fprintf(stderr, "bad --ctx\n");
                return 2;
            }
        } else if (a == "--reserve-gib" && i + 1 < argc) {
            if (!parse_double(argv[++i], in.reserve_gib) || in.reserve_gib < 0) {
                std::fprintf(stderr, "bad --reserve-gib\n");
                return 2;
            }
        } else if (a == "--kv-type" && i + 1 < argc) {
            const std::string t = argv[++i];
            if (t == "nvfp4" || t == "q4") { in.kv_type = "nvfp4"; in.kv_bytes_per_elem = 36.0 / 64.0; }
            else if (t == "bf16") { in.kv_type = "bf16"; in.kv_bytes_per_elem = 2.0; }
            else if (t == "q8" || t == "q8_0") { in.kv_type = "q8"; in.kv_bytes_per_elem = 34.0 / 32.0; }
            else { std::fprintf(stderr, "bad --kv-type (nvfp4|bf16|q8)\n"); return 2; }
        } else if (!path.empty()) {
            usage(argv[0]);
            return 2;
        } else {
            path = a;
        }
    }
    if (path.empty()) {
        usage(argv[0]);
        return 2;
    }

    try {
        auto ws = ember::open_weight_source(path);
        const ember::ModelSpec spec = ws->build_model_spec();
        const ember::Catalog cat = ws->as_gguf()
                                       ? ember::build_catalog(spec, ws->as_gguf()->tensors())
                                       : ember::build_catalog(spec, ws->tensors());
        const ember::PlacementEstimate est = ember::estimate_placement(spec, cat, in);
        if (json) {
            std::fputs(ember::render_report_json(spec, cat, *ws, est, in).c_str(), stdout);
        } else {
            std::fputs(ember::render_report(spec, cat, *ws, est, in).c_str(), stdout);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ember-inspect: %s\n", e.what());
        return 1;
    }
    return 0;
}
