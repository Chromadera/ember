# Contributing to Ember

Thanks for contributing to **Ember**! Ember is a C++20 / HIP inference engine for **Qwen4-35B-A3B** and **Qwen3.8-Flash-Next** (`qwen4exp`) across AMD **RDNA 3 (`gfx1100;gfx1101;gfx1102`)**, **RDNA 3.5 (`gfx1150;gfx1151`)**, and **RDNA 4 (`gfx1200;gfx1201`)**, built for exact parity, predictable VRAM usage, and minimal dependencies.

## Building Locally

```sh
# 7-arch fat binary (RDNA 3 / 3.5 / 4)
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j"$(nproc)"
./build/ember-cli --version

# Single local GPU target (faster incremental rebuilds)
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DEMBER_GPU_TARGETS=gfx1100
cmake --build build -j"$(nproc)"
```

See [docs/BUILD.md](docs/BUILD.md) for CMake flags, ROCm include overrides (`-DEMBER_HIP_ROOT=...`), CPU-only builds (`-DEMBER_ENABLE_HIP=OFF`), and test vector options.

## Engineering Invariants

Before opening a pull request, please keep these invariants in mind:

1. **Zero compiler warnings** across all C++ (`-Wall -Wextra -Wshadow -Wconversion -Wpedantic`) and HIP (`-Wall -Wextra`) targets.
2. **Zero GPU register spills & zero hollow stubs:**
   - Any change to `src/hip/` must pass `./scripts/spill_audit.sh build --strict` (**0 VGPR spills, 0 SGPR spills, 0 private-segment bytes, and 0 hollow stubs** across all 7 RDNA 3/3.5/4 targets).
   - Do not use `<<<...>>>` with `hipLaunchKernelGGL` inside macros; use `EMBER_LAUNCH` and keep `__global__` entrypoints unguarded (`__GFX11__` / `__GFX12__` switched in the body via `src/hip/wmma_traits.h`) so no target produces an empty fatbin stub.
   - Wave32 everywhere (never `-mwavefrontsize64`).
3. **Dispatch-table parity:**
   - Any change to supported weight types must pass `./scripts/check_dispatch_tables.sh` (all 5 GPU/host dispatch tables in exact lockstep).
4. **Portability across CU counts & ROCm versions (`7.2+` / `10.x`):**
   - Do not hardcode high-CU (`gfx1100` 96-CU) assumptions or exceed 64 KiB LDS per workgroup.
   - Keep `cap <= 128` VGPRs/lane in mind for tight RDNA 3 parts (`gfx1102`) and test across RDNA 3 and RDNA 4 where possible.
5. **Strict parity & determinism:**
   - Kernel, decode, prefill, speculative decoding (`--mtp`, `--mtp-model`, `--dflash2`), FITQ, and vision changes must keep bit-exact determinism, `M=1 == M>1` invariance, and parity against CPU/Python references (`test_engine`, `test_mtp`, `test_dflash2_engine`, `test_vision`).
6. **Concurrent slot & prefix-cache isolation:**
   - Changes in `src/server/scheduler.cpp`, `src/kv/kv_pool.cpp`, or `src/model/prefix_cache.cpp` must preserve per-slot KV span leases, GDN recurrent state, conv history, PLE state, and shared-prefix fork safety under `--slots 4`.

## Verification Checklist

```sh
# 1. CPU, tokenizer, FITQ, MoE, HTTP security & dispatch-table suite (no GPU required)
ctest --test-dir build --output-on-failure
./scripts/check_dispatch_tables.sh

# 2. HIP register spill & stub audit (required whenever src/hip/* changes)
./scripts/spill_audit.sh build --strict

# 3. Core GPU kernel & parity suites (on an idle RDNA 3 / 3.5 / 4 GPU)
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

## Pull Request Process

- **Keep PRs focused:** Target one bug fix, feature, or kernel optimization per PR.
- **No external network dependencies or machine-specific paths:** Never commit local filesystem paths, node scripts, or large binaries/logs.
- **Include environment & reproducible numbers:** Include GPU model, `hipcc --version`, Linux kernel, exact CMake/CLI flags, and reproducible before/after measurements when claiming speedups.
