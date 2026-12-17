# Building and Testing Ember

Ember targets Linux `x86_64` (native Linux and WSL2 with ROCDXG) with AMD ROCm 7.2+ (`7.x` / `10.x`, `hipcc`, C++20, CMake `>= 3.24`). A pure CPU build (`-DEMBER_ENABLE_HIP=OFF`) is also supported for `ember-inspect` and the CPU/tokenizer/FITQ/MoE/HTTP-security unit suites.

## Prerequisites

- **CMake:** `>= 3.24`
- **Compiler:** GCC or Clang supporting C++20
- **ROCm / HIP:** ROCm 7.2+ (`7.x` / `10.x`) installed under `/opt/rocm` (override via `-DEMBER_HIP_ROOT=...`)
- **Optional libwebp (WebP vision inputs):** `libwebp-dev` (Debian/Ubuntu) / `libwebp-devel` (Fedora). When the system library is missing, CMake downloads the pinned upstream `libwebp-1.6.0.tar.gz` (SHA-256 verified) at configure time and builds only its static decoder; pass `-DEMBER_WEBP=OFF` for an offline build without WebP support (WebP requests then fail with a clear "not supported by this build" error).
- **Optional Python test dependencies:** `numpy` + `gguf` (for `gen_dequant_vectors` / `test_quant`), `torch` + `transformers` (for `gen_ple_hash_golden` / `test_ple_hash` and GPU parity oracle scripts), and `tiktoken` + `tokenizers` + `transformers` + `EMBER_HF_DIR` (for HF tokenizer/chat parity vectors). When absent, CMake skips unavailable external CPU vector fixtures cleanly so `ctest` still passes.

## Configure, Build, and Install

```sh
# 7-arch GPU fat binary (gfx1100;gfx1101;gfx1102;gfx1150;gfx1151;gfx1200;gfx1201)
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j"$(nproc)"
./scripts/spill_audit.sh build --strict

# Install ember-cli, ember-server, and ember-inspect (HIP build)
sudo cmake --install build --prefix /usr/local
```

To target a single local GPU architecture for faster incremental builds (for example `gfx1100` for RX 7900 XTX or `gfx1201` for RX 9070 XT):

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DEMBER_GPU_TARGETS=gfx1100
cmake --build build -j"$(nproc)"
```

CPU-only build (no HIP required; builds and installs `ember-inspect` plus CPU test targets):

```sh
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=RelWithDebInfo -DEMBER_ENABLE_HIP=OFF
cmake --build build-cpu -j"$(nproc)"
ctest --test-dir build-cpu --output-on-failure
```

## CMake Options

| Option | Default | Description |
|---|---|---|
| `EMBER_VERSION_STRING` | `0.2.0-beta.1` | Version string reported by `--version` and `/health` |
| `EMBER_GIT_SHA` | auto (`git rev-parse --short HEAD`) | Commit SHA embedded in `--version` and `/health` |
| `EMBER_ENABLE_HIP` | `ON` | Build HIP kernels, runtime, `ember-cli`, and `ember-server` |
| `EMBER_GPU_TARGETS` | `gfx1100;gfx1101;gfx1102;gfx1150;gfx1151;gfx1200;gfx1201` | HIP fat-binary target architectures |
| `EMBER_HIP_ROOT` | `/opt/rocm` | ROCm install root |
| `EMBER_HIP_INCLUDE_DIR` | `${EMBER_HIP_ROOT}/include` | Passed via `-isystem` to both CXX and HIP compilers |
| `EMBER_WEBP` | `ON` | Decode WebP vision inputs via libwebp: system library if found, otherwise a pinned source fetch (decoder only, static) |
| `EMBER_WEBP_URL` / `EMBER_WEBP_SHA256` | libwebp 1.6.0 release tarball | Source tarball + SHA-256 used by the fetch fallback (point at a local mirror for air-gapped builds) |
| `EMBER_BUILD_TESTS` | `ON` | Build CPU and GPU test binaries |
| `EMBER_ENABLE_HIP_TESTS` | `OFF` | Register GPU binaries in `ctest` (kept `OFF` so `ctest` touches no GPU by default) |
| `EMBER_VENV_PYTHON` | auto (`Python3`) | Optional Python interpreter (`python -I`) for test vector generation |
| `EMBER_TEST_GGUF` | empty | Optional GGUF path enabling `test_gguf_real` and real-header tokenizer/chat checks |
| `EMBER_HF_DIR` | empty | Optional HF directory with `tokenizer.json` for `gen_tokenizer_vectors` / `gen_chat_vectors` |

## Running Tests

### CPU Test Suite (safe on headless / shared machines)

From the repository root (vector paths are compiled in):

```sh
ctest --test-dir build --output-on-failure
./scripts/check_dispatch_tables.sh
```

The CPU suite never touches a GPU. It covers model spec, tensor catalog, synthetic GGUF, runtime/arena, shared KV pool & span leases (`test_kv_lease`, `test_host_pool`, `test_mtp_mirror`), loader, PLE n-gram table, reset control, CPU MoE (`test_cpu_moe`), FITQ (`test_fitq`), DFlash2 loader (`test_dflash2_loader`), HTTP security (`test_http_security`), tokenizer/chat (`test_tokenizer`, `test_chat`), and dispatch-table parity (`check_dispatch_tables`). When built with HIP enabled, `test_host_cold_store` is also registered in `ctest` (host-only, touches no GPU).

Optional real-model checks accept `EMBER_TEST_GGUF`, `EMBER_TEST_QWEN4_GGUF`, `EMBER_NGRAM_GGUF`, `EMBER_TEST_MMPROJ`, and `EMBER_TEST_MTP_GGUF`, and skip cleanly when unset.

### GPU Test & Parity Suites (requires an idle AMD RDNA 3 / 3.5 / 4 GPU)

All GPU binaries are built whenever `EMBER_ENABLE_HIP=ON` and `EMBER_BUILD_TESTS=ON`:

```sh
./build/test_hip_kernels
./build/hip_test_gemv
./build/hip_test_moe
./build/hip_test_fitq_kernels
./build/hip_test_dflash2_kernels
./build/hip_test_prefill_gemm_moe
./build/hip_test_prefill_gdn
./build/hip_test_prefill_qsa
./build/hip_test_gdn build-gdn/vectors
./build/hip_test_qsa --vectors build-qsa/vectors
./build/test_engine
./build/test_mtp
./build/test_dflash2_engine
./build/test_prefix_cache
./build/test_scheduler
./build/test_vision
```

> **Vision without Python:** `./build/test_vision --cpu-parity --mmproj <mmproj.gguf>` compares the CPU ViT (`--vision-cpu`) against the HIP encoder on real weights with no Python oracle (`EMBER_VISION_CPU_ISA=avx2|scalar` forces a lower GEMM tier), and `./build/test_vision --decode-image <file>` smoke-tests the PNG/JPEG/WebP decoder.
>
> **Vector note:** `hip_test_gdn` and `hip_test_qsa` expect oracle reference vectors generated by `tests/hip/gen_gdn_vectors.py` (default `--out build-gdn/vectors`) and `tests/hip/gen_qsa_vectors.py` (default `--out build-qsa/vectors`). Several GPU parity binaries (`test_engine`, `test_vision`, `test_dflash2_engine`, `hip_test_dflash2_kernels`) invoke Python helpers requiring `gguf`, `numpy`, `torch`, and `transformers`.

## Kernel Spill & Stub Audit

```sh
./scripts/spill_audit.sh build          # fails on any VGPR spill or hollow stub
./scripts/spill_audit.sh build --strict # also fails on any SGPR spill or private-segment bytes
```

In `0.2.0-beta.1`, `./scripts/spill_audit.sh build --strict` passes with **0 VGPR spills, 0 SGPR spills, 0 private-segment bytes, and 0 hollow stubs** across all seven RDNA 3 / 3.5 / 4 targets (`gfx1100;gfx1101;gfx1102;gfx1150;gfx1151;gfx1200;gfx1201`).
