## Summary
- What does this PR change and why?
- Related issue (if any): Closes #

## Verification
Please check what you ran locally (and include GPU / ROCm / compiler versions):
- **Hardware / ROCm:** _(e.g. RX 7900 XTX `gfx1100` or RX 9070 XT `gfx1201`, `hipcc --version`, `amd-smi`, Linux kernel)_
- [ ] Clean multi-arch build with **0 compiler warnings** (`cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo && cmake --build build -j"$(nproc)"`)
- [ ] CPU test suite passes (`ctest --test-dir build --output-on-failure`)
- [ ] If `.hip` kernels or `src/hip/*` headers changed: `./scripts/spill_audit.sh build` passes (**0 VGPR spills, 0 hollow stubs**, and 0 new SGPR/private-segment regressions)
- [ ] GPU kernel & parity suites pass on hardware (`test_hip_kernels`, `hip_test_gemv`, `hip_test_moe`, `hip_test_fitq_kernels`, `hip_test_dflash2_kernels`, `hip_test_gdn`, `hip_test_qsa`, `hip_test_prefill_*`, `test_engine`, `test_mtp`, `test_dflash2_engine`, `test_prefix_cache`, `test_scheduler`, `test_vision`)
- [ ] If server / scheduler / KV cache changed: verified single-slot (`--slots 1`) and concurrent multi-slot (`--slots 4`) behavior

## Performance / Behavior Notes
_(Optional: reproducible before/after tok/s, TTFT, VRAM delta, or edge-case notes.)_
