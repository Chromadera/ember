<img src="assets/ember-logo.svg" width="240" alt="Ember">

# Ember (`0.2.0-beta.1`)

**A C++20/HIP inference engine for `Qwen4-35B-A3B` and `Qwen3.8-Flash-Next` (`qwen4exp`) on AMD RDNA 3, RDNA 3.5, and RDNA 4 GPUs.**

Licensed under the [Apache License 2.0](LICENSE) (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for bundled/adapted third-party components and [SECURITY.md](SECURITY.md) for deployment hardening).

Ember is **not** an official release of Qwen or RadixArk. Model weights used for benchmarking (`Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`) are Apache-2.0; see [docs/QUANTIZATION.md](docs/QUANTIZATION.md) for quantization format details and quality methodology.

---

## Key Capabilities

- **Multi-generation AMD RDNA fat binary:** Compiles in one build for RDNA 3 (`gfx1100`, `gfx1101`, `gfx1102`), RDNA 3.5 (`gfx1150`, `gfx1151`), and RDNA 4 (`gfx1200`, `gfx1201`), with generation-native WMMA (`wmma_traits.h`), automatic RDNA 3+ device selection, RDNA 4 auto `WAVE_PAD` and opt-in native FP8 WMMA (`EMBER_FP8_WMMA=1`), and runtime x86-64 SIMD dispatch (`AVX-512+VNNI`, `AVX2+VNNI`, `AVX2`, scalar — including zero-gather AVX-512 FITQ tile decode) for cold CPU experts.
- **Weight formats (`GGUF` & `FITQ v1.0`):** Supports the full 19-type GPU dispatch set (`F32`, `BF16`, `F16`, `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S`, `IQ1_M`, `Q2_0`, `NVFP4`, `F8_E4M3`) and `.fitq` containers, verified at load time by a role×type preflight.
- **Shared KV Pool, Tiered Memory & Hybrid Doorbell:**
  - **One shared KV pool** (`--max-ctx`, default `0 = auto: min(262144, ctx_train)`) with elastic per-slot span leases and up to 4 concurrent resident slots (`--slots 1..4`).
  - Automatic GPU+CPU hybridization for larger models or 16 GB cards: VRAM LFU expert cache, an **anonymous un-pinned host cold store** governed by `--host-budget` (`--no-host-anon-cold` for legacy file mmap, `EMBER_MLOCK_COLD=1` for opt-in `mlock`, `--warm-cold` to pre-fault), mapped GPU↔CPU doorbell enabling full hybrid `hipGraph` capture (`EMBER_HYBRID_DOORBELL=0` to disable), external `--ngram-table` support with multi-FD `io_uring` `O_DIRECT` streaming (`EMBER_PLE_IO=auto|uring|mmap`), and optional `--kv-tier host` shared host KV tiering (including live-probed WSL2 HostTiered support). QSA indexer block keys are stored as int8 + per-block scale by default (`--indexer-keys int8|bf16`): 144 B instead of 256 B per block, `sdot4` decode scoring and exact-int32 WMMA prefill scoring.
  - Default-on **2-bit screened LM head** (`EMBER_HEAD_SCREEN=0` to disable) and opt-in elastic prefill borrowing (`EMBER_ELASTIC_PREFILL=1`).
- **Multimodal Vision (Elastic VRAM by default):** Probes embedded FITQ vision first, then sibling/parent `mmproj*.gguf` ranked `FP8 > Q8 > BF16/F16` (supporting FP8 SideScale projectors generated via [scripts/quantize_mmproj_fp8.py](scripts/quantize_mmproj_fp8.py)). Runs **elastic on-demand** (0 MiB idle, borrowing ExpertCache slabs during encode) in hybrid/tight VRAM; use `--vision-resident` to pin in VRAM, `--vision-cpu` to run the whole ViT on the host (0 MiB VRAM, AVX-512/AVX2 GEMMs on `--cpu-threads`), or `--no-vision` for text-only serving. Accepts PNG, JPEG, BMP, TGA, PNM, GIF, and WebP inputs (WebP via libwebp, see [docs/BUILD.md](docs/BUILD.md)).
- **Lossless Speculative Decoding:** Choose **embedded MTP** (`--mtp`), **standalone MTP** (`--mtp-model <gguf>`), or **DFlash2** block diffusion (`--dflash2 <dir|.fitq>`, with automatic RAM codebooks when free VRAM < 1.5 GiB or explicit `--dflash2-codebooks-ram`). Adaptive draft depth/verify width and lossless 4-gram suffix lookup (`--no-suffix-draft` to disable) are on by default. `--mtp-draft-vocab N` restricts MTP *draft* steps to the first `N` LM-head rows (verify stays full-vocab, so still lossless; +6% decode at `65536` on a Q8 head with the screened head off).
- **Production Serving & Embedded Web UI (`ember-server`):** Continuous batching scheduler with strict FIFO admission, zero-copy shared-prefix KV forks (`--no-prefix-fork` to disable), RAM + async SSD `.embkv` prefix/GDN/MTP snapshots (`--prefix-cache-dir`), OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`) and Anthropic (`/v1/messages`) SSE APIs, tool calling, `reasoning_content` / thinking, `/health`, `/metrics`, and a built-in proxy-safe dashboard at `/`.
- **Hardened HTTP Trust Boundary:** Loopback bind by default (`127.0.0.1`), `Host`-header DNS-rebinding guard (`--allow-host`), same-origin + allowlisted CORS/CSRF protection (`--cors-origin`), optional Bearer/`x-api-key` auth (`--api-key` or `EMBER_API_KEY`), scoped `file://` image containment (`--image-root`, `--max-image-pixels`), and connection/read-timeout caps (`--max-connections`, `--read-timeout`).

---

## Hardware & Software Requirements

- **GPU:** AMD Radeon RX 7000 series (RDNA 3), RX 9000 series (RDNA 4), or Ryzen AI Max / Strix Point / Strix Halo (RDNA 3.5)
- **ROCm / HIP:** ROCm 7.2+ (tested on ROCm 7.x and 10.x at `/opt/rocm`)
- **OS & Build tools:** Linux `x86_64` (native Linux or WSL2 with ROCDXG), CMake `>= 3.24`, C++20 compiler (`g++` or `clang++`)

---

## Quick Build

```sh
# 7-arch RDNA 3 / 3.5 / 4 fat binary (or pass -DEMBER_GPU_TARGETS=gfx1100 for a single GPU)
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j"$(nproc)"
sudo cmake --install build --prefix /usr/local
```

Run the CPU verification suite (touches no GPU):

```sh
ctest --test-dir build --output-on-failure
./scripts/check_dispatch_tables.sh
```

Verify installed tool versions (with embedded commit SHA):

```sh
ember-cli --version
ember-server --version
ember-inspect --version
```

> CPU-only builds (`-DEMBER_ENABLE_HIP=OFF`) build `ember-inspect` and the CPU/tokenizer/FITQ/MoE unit tests without ROCm. For full CMake options, ROCm overrides, and GPU parity test suites, see [docs/BUILD.md](docs/BUILD.md).

---

## Quick Usage

### 1. Plan VRAM & RAM placement (`ember-inspect`)

```sh
./build/ember-inspect /path/to/qwen4-35b-a3b-nv4-q8dense.gguf \
  --vram-gib 24 --ram-gib 64 --ctx 262144 --kv-type nvfp4
```

### 2. Run a single prompt (`ember-cli`)

Note: `ember-cli` defaults to `--kv-type bf16`, whereas `ember-server` defaults to `--kv-type nvfp4`.

```sh
./build/ember-cli \
  --model /path/to/qwen4-35b-a3b-nv4-q8dense.gguf \
  --kv-type nvfp4 --kv-tier auto --max-ctx 262144 \
  --mtp-model /path/to/qwen4-35b-mtp-fp8.gguf \
  --chat --prompt "Write a lock-free SPSC ring buffer in C++20." --max-tokens 512
```

### 3. Start the HTTP/SSE API server & Web UI (`ember-server`)

```sh
./build/ember-server \
  --model /path/to/qwen4-35b-a3b-nv4-q8dense.gguf \
  --host 127.0.0.1 --port 7777 \
  --kv-type nvfp4 --kv-tier auto --max-ctx 262144 --slots 4 \
  --mtp-model /path/to/qwen4-35b-mtp-fp8.gguf \
  --prefix-cache-dir /var/cache/ember/35b
```

Open `http://127.0.0.1:7777/` for the embedded dashboard. See [docs/llama-swap-ember.yaml](docs/llama-swap-ember.yaml) for `llama-swap` service definitions and [SECURITY.md](SECURITY.md) before binding non-loopback addresses.

---

## Performance Benchmarks — RX 7900 XTX (`0.2.0-beta.1` / `1a9060e`)

Measured on **2026-12-15** on an **AMD Radeon RX 7900 XTX** (24 GB, RDNA 3 `gfx1100`, Ryzen 7 7800X3D, 60.9 GiB RAM, native Linux) using **BetterBench `26.12.1.1`** (corpus v1.0, `--slots 4`, `--max-ctx 262144`, `--kv-tier auto`, prefix cache off). Every row below is backed by preserved JSON and interactive HTML reports in [docs/rx7900xtx/](docs/rx7900xtx/README.md); reproduce locally with [scripts/bench.sh](scripts/bench.sh).

### Qwen4-35B-A3B — Thinking Sampling (`temp=1.0, top_p=0.95, top_k=20`, `--no-vision`)

| Config | KV | `c=1` Decode | `c=2` Agg | `c=4` Agg (`p50`/stream) | TTFT `p50` (`c=1` / `c=4`) | Prefill @256K |
|---|---|---:|---:|---:|---:|---:|
| **NV4 + Q8 dense + MTP** | `nvfp4` | **176.5 tok/s** | **213.5 tok/s** | **275.4 tok/s** (`82.8`) | 95 / 127 ms | 3,946 tok/s |
| **NV4 + Q8 dense + DFlash2** | `nvfp4` | 173.6 tok/s | 201.6 tok/s | 240.1 tok/s (`66.4`) | **91 / 124 ms** | **3,958 tok/s** |
| **NV4 + BF16 dense + MTP** | `nvfp4` | 145.5 tok/s | 183.3 tok/s | 233.6 tok/s (`71.8`) | 104 / 148 ms | 2,440 tok/s |
| **NV4 + BF16 dense + DFlash2** | `nvfp4` | 157.0 tok/s | 165.9 tok/s | 209.4 tok/s (`56.3`) | 101 / 134 ms | 2,461 tok/s |
| **FITQ 6.00bpw + DFlash2** (hybrid) | `nvfp4` | 115.7 tok/s | 114.1 tok/s | 157.6 tok/s (`43.3`) | 288 / 329 ms | 1,864 tok/s |
| **FP8 lossless + MTP** (hybrid) | `nvfp4` | 71.9 tok/s | 71.1 tok/s | 98.7 tok/s (`28.1`) | 678 / 768 ms | 1,505 tok/s |
| **FP8 lossless + MTP** (hybrid) | `q8` | 73.6 tok/s | 72.8 tok/s | 97.6 tok/s (`30.3`) | 684 / 764 ms | 1,246 tok/s |

### Greedy Single-Stream & Deep Prefill (`--greedy`, `c=1` only)

| Model / Config | KV | Vision | Weighted Decode | TTFT `p50` | Prefill @256K |
|---|---|---|---:|---:|---:|
| **35B NV4 + Q8 dense + MTP** | `nvfp4` | off | **189.2 tok/s** | 93 ms | 3,948 tok/s |
| **35B NV4 + Q8 dense + DFlash2** | `nvfp4` | off | 184.8 tok/s | **90 ms** | **3,959 tok/s** |
| **35B NV4 + BF16 dense + DFlash2** | `nvfp4` | off | 175.7 tok/s | 100 ms | 2,462 tok/s |
| **35B NV4 + BF16 dense + MTP** | `nvfp4` | off | 165.7 tok/s | 100 ms | 2,459 tok/s |
| **35B FITQ 6.00bpw + DFlash2** (hybrid) | `nvfp4` | off | 97.0 tok/s | 263 ms | 1,899 tok/s |
| **35B FP8 lossless + MTP** (hybrid) | `nvfp4` | on (`F8_E4M3`) | 80.3 tok/s | 681 ms | 1,505 tok/s |
| **35B FP8 lossless + MTP** (hybrid) | `q8` | on (`F8_E4M3`) | 79.2 tok/s | 713 ms | 1,256 tok/s |
| **Qwen3.8-Flash-Next `IQ3_S`** (hybrid, no spec, **200K**) | `nvfp4` | off | 26.1 tok/s | 1,118 ms | 1,275 tok/s (@199K) |

### Which configuration to pick on 24 GB

- **Best all-around & concurrency:** `NV4 + Q8 dense` + **MTP** (**189.2 tok/s** greedy, **275.4 tok/s** agg at `c=4`, **3,948 tok/s** @256K prefill).
- **Lowest TTFT / resident zero-cold:** `NV4 + Q8 dense` + **DFlash2** (**184.8 tok/s** greedy, **90 ms** TTFT, `0 GiB` cold experts).
- **Higher precision / larger models:** `FITQ 6.00bpw`, `FP8 lossless` (35B), and `Qwen3.8-Flash-Next IQ3_S` run seamlessly in hybrid mode with `--host-budget` automatic cold-expert management.

---

## Key Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `EMBER_API_KEY` | unset | Bearer / `x-api-key` secret for `ember-server` (preferred over `--api-key` argv) |
| `EMBER_HEAD_SCREEN` | `1` | 2-bit screened LM head (`0` to disable) |
| `EMBER_HYBRID_DOORBELL` | `1` | Mapped GPU↔CPU doorbell for hybrid `hipGraph` capture (`0` to disable) |
| `EMBER_ELASTIC_VISION` | auto | Force elastic on-demand vision VRAM (`1`) or disable (`0`) |
| `EMBER_ELASTIC_PREFILL` | `0` | Opt-in elastic prefill slab borrowing (`1` to enable) |
| `EMBER_PLE_IO` | `auto` | N-gram PLE table I/O backend (`auto`, `uring`, `mmap`) |
| `EMBER_MLOCK_COLD` | `0` | Opt-in `mlock` for cold host experts when RAM/swap headroom allows |
| `EMBER_WAVE_PAD` | auto | RDNA 4 wave padding (`0` / `1` override) |
| `EMBER_FP8_WMMA` | `0` | Opt-in RDNA 4 native FP8 WMMA path (`1` to enable) |
| `EMBER_WSL_HOST_TIERED` | auto | WSL2 mapped-host KV probe (`0` to force off) |
| `EMBER_CPU_ISA` / `EMBER_FITQ_ISA` | auto | Override runtime x86-64 SIMD dispatch (`avx512`, `avx2_vnni`, `avx2`, `scalar`) |

---

## Verifying a Build

```sh
./scripts/check_dispatch_tables.sh      # 19-type GPU/host dispatch parity check
./scripts/spill_audit.sh build --strict # RDNA 3/3.5/4 register spill + hollow-stub audit
ctest --test-dir build --output-on-failure
```

---

## Documentation

| Document | Contents |
|---|---|
| [docs/BUILD.md](docs/BUILD.md) | CMake flags, ROCm overrides, CPU-only builds, test suites, kernel audit |
| [docs/QUANTIZATION.md](docs/QUANTIZATION.md) | supported GGUF/`.fitq` types, loading flags, KLD methodology & precision trade-offs |
| [docs/rx7900xtx/](docs/rx7900xtx/README.md) | RX 7900 XTX (`0.2.0-beta.1`) benchmark tables with preserved BetterBench JSON/HTML |
| [docs/llama-swap-ember.yaml](docs/llama-swap-ember.yaml) | example `llama-swap` service definitions |
| [SECURITY.md](SECURITY.md) | trust-boundary defaults, remote deployment checklist, vulnerability reporting |
| [CHANGELOG.md](CHANGELOG.md) | release notes and known issues |
| [CONTRIBUTING.md](CONTRIBUTING.md) | engineering invariants, verification checklist, PR guidelines |
| [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | third-party attributions and licenses |
