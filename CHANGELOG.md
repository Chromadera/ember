# Changelog

All notable changes to Ember are recorded here. The project follows a pre-1.0 policy:
minor versions may change CLI flags or the API surface, and each release documents them.

## Unreleased

### Added
- **INT8 indexer block keys (`--indexer-keys int8`, default):** QSA indexer block keys are stored as 128 int8 codes + one fp32 scale per block (144 B instead of 256 B bf16; 44% less key VRAM and scan bandwidth at long context), in both the resident pages and the HostTiered key array. Decode scores with on-the-fly int8 query quantisation + `sdot4` (8 lanes per block); prefill scores with exact-int32 WMMA, bit-identical to decode. Measured vs bf16 keys on random streams: top-k set overlap 99.8–99.9%, attention output cosine ≥ 0.9997. Speed is unchanged on an RX 7900 XTX at 83K tokens (decode 137.0 vs 137.7 tok/s without MTP, prefill 4637 vs 4635 tok/s) — the win is memory: ~70 MiB less key VRAM at 262K context on 35B. `--indexer-keys bf16` (or `EMBER_INDEXER_INT8=0`) restores the legacy layout. 4×128 indexer shape only.
- **MTP draft-vocab cap (`--mtp-draft-vocab N`):** MTP *draft* steps score only LM-head rows `[0, N)` (verify always uses the full head, so decoding stays lossless; a target token ≥ N is simply never drafted). With `N=65536` on Dark-Frost-35B (Q8 head, screened head off): decode 185 tok/s vs 174 tok/s, same acceptance on English prompts. Off by default (0): low ids are the frequent BPE merges, so non-Latin scripts whose tokens sit above N lose draft acceptance.
- **Chained MTP round (`EMBER_MTP_CHAIN`, default on):** with a capped draft vocabulary (`--mtp-draft-vocab N`, table ≤ 1 GiB) every MTP draft step of a round runs in one captured graph: drafted tokens are embedded on the GPU from an fp32 row table in GPU-mapped pinned host memory (no VRAM), and stochastic rounds pick the draft on the device (`sample_sparse_pick`) while the host replays each pick with the slot Rng, so emitted tokens are unchanged. The target verify layers below the first PLE layer are queued behind the drafts, so the n-gram row gather overlaps GPU work. One host wait per round for the drafts instead of one per draft step. RX 7900 XTX, Dark-Frost-35B, `--mtp-draft-vocab 65536`, 4K–256K prompt tokens: decode +2.4% tok/s (15.18 → 14.89 ms per round), identical output at fixed draft depth, prefill unchanged, VRAM +1–2 MiB, pinned host RAM +`N × hidden × 4` bytes (0.5 GiB at `N=65536`). `EMBER_MTP_CHAIN=0` restores the per-step loop, `1` chains the draft only. Host sampling, presence penalty, the screened head, suffix drafts, hybrid experts and ragged per-slot depths keep the per-step loop.
- **Opt-in per-expert VRAM packing (`EMBER_EXPERT_PACK=1`):** all-resident experts can be laid out `[E][gate|up|down]` in one slab per layer instead of three merged tensors. Measured no decode difference on RX 7900 XTX (173.9 vs 175.2 tok/s, noise), so it stays an experiment switch.

## 0.2.0-beta.1 — 2026-12-15

Major architectural, performance, and hardening update (46+ commits past `0.1.0-beta.1`).

### Added
- **Shared KV Pool & Elastic Spans (Phase 1 / 2 / 2b):** Single shared resident KV pool (`--max-ctx`, auto `min(262144, ctx_train)`, max 4 concurrent resident slots) with per-slot span leases, strict FIFO admission, `waiting_expand` parking, deferred span claim for pending prefix forks, and shared host KV pool with lockstep MTP shadow mirroring.
- **Anonymous Cold-Expert Host Store & Budget (Phase 3):** Default anonymous un-pinned host cold-expert store governed by `--host-budget` (`0` = auto `min(32 GiB, MemAvailable - 4 GiB)`), `--no-host-anon-cold` fallback to file-backed mmap, and opt-in `EMBER_MLOCK_COLD=1`.
- **Tier 3A / 3B / 3CD GPU & CPU Optimizations:**
  - Mapped coherent GPU↔CPU hybrid doorbell enabling full hybrid decode/MTP/DFlash2 `hipGraph` capture (`EMBER_HYBRID_DOORBELL`).
  - Default-on 2-bit screened LM head (`EMBER_HEAD_SCREEN`), opt-in elastic prefill slab borrowing (`EMBER_ELASTIC_PREFILL=0` default), and WSL2 mapped-host live probe for HostTiered KV (`EMBER_WSL_HOST_TIERED`).
  - RDNA 3/4 prefill kernels, coalesced 128T GDN core & RDNA 3 Navi31 GDN 8-split scan, RDNA 4 auto `EMBER_WAVE_PAD` & opt-in native FP8 WMMA (`EMBER_FP8_WMMA=1`), double-buffered FITQ GEMM/MoE with L2 swizzle, and zero-gather AVX-512 / AVX2 batch CPU MoE/FITQ kernels (`EMBER_CPU_ISA`, `EMBER_FITQ_ISA`).
  - Zero-spill strict kernel audit across all 7 RDNA 3 / 3.5 / 4 targets (`scripts/spill_audit.sh --strict`: 0 VGPR spills, 0 SGPR spills, 0 private bytes, 0 hollow stubs).
- **Vision Pipeline Upgrades:** Native embedded FITQ vision detection, FP8 SideScale `mmproj` support ([scripts/quantize_mmproj_fp8.py](scripts/quantize_mmproj_fp8.py)), auto-detect precedence (embedded FITQ → sibling/parent `mmproj*.gguf` ranked `FP8 > Q8 > BF16/F16`), elastic on-demand vision VRAM lending (0 MiB idle; `--vision-resident` / `EMBER_ELASTIC_VISION` overrides), and chunked multimodal prefill with image-hash prefix keys (`--no-chunked-mm`).
- **External PLE N-Gram Tables:** `--ngram-table <path>` supporting sharded BF16/FP8 directories or `.gguf`, multi-FD `io_uring` `O_DIRECT` streaming, and `EMBER_PLE_IO=auto|uring|mmap`.
- **HTTP Trust Boundary & Hardening:** `Host`-header DNS-rebinding guard (`--allow-host`), same-origin + allowlisted CORS/CSRF enforcement (`--cors-origin`), constant-time Bearer/`x-api-key` auth (`--api-key` or `EMBER_API_KEY`), scoped `file://` image containment (`--image-root`, `--max-image-pixels`), `--read-timeout`, `--max-connections`, `X-Content-Type-Options: nosniff`, `X-Accel-Buffering: no`, and [SECURITY.md](SECURITY.md).
- **Observability & Tooling:** Embedded `EMBER_GIT_SHA` in `--version` and `/health` (`git_sha`), `--print-memory` placement probe, `/reset` alias for `/api/reset-kv`, `/api/clear-activity`, `/api/clear-logs`, `/outputs/{name}`, and 19-type dispatch-table parity guard ([scripts/check_dispatch_tables.sh](scripts/check_dispatch_tables.sh)) wired into CTest.

### Changed
- `--kv-tier vram` is now a deprecated alias for `--kv-tier auto` (forced-resident mode removed).
- `--mtp` selects an embedded MTP head inside the main GGUF; standalone MTP heads use `--mtp-model <path.gguf>`. MTP and DFlash2 are mutually exclusive.
- `ember-server` auto-tunes `--prefill-chunk` to `1024` on GPUs ≤17 GiB unless explicitly set, and reduces default RAM prefix cache from `2048` MiB to `1024` MiB in hybrid mode.
- Fixed Web UI preview iframe sandbox (removed `allow-same-origin`), wired Thinking Effort slider to `reasoning_effort`, and returned HTTP 503/500 JSON errors before SSE headers on immediate scheduler queue-overflow rejections.
- Fixed CPU-only CI build (`test_host_cold_store` moved to HIP-enabled builds, `test_cpu_moe` moved to unconditional CPU suite, `test_chat` skips cleanly without a GGUF fixture, `test_vision` uses `EMBER_RESOLVED_PYTHON`).

### Measured Performance (RX 7900 XTX 24 GB, RDNA 3 `gfx1100`, native Linux, BetterBench `26.12.1.1`)

Full thinking-sampling (`T=1.0`, `c=1`/`c=2`/`c=4`, 262K ctx), greedy single-stream, and deep-prefill tables with preserved JSON/HTML reports are in [docs/rx7900xtx/](docs/rx7900xtx/README.md):

| Config (35B-A3B, 262K ctx, `--slots 4`) | Thinking `c=1` | Thinking `c=4` Agg | Greedy `c=1` | Prefill @256K |
|---|---:|---:|---:|---:|
| `NV4 + Q8 dense` + MTP (`nvfp4` KV) | 176.5 tok/s | **275.4 tok/s** | **189.2 tok/s** | 3,948 tok/s |
| `NV4 + Q8 dense` + DFlash2 (`nvfp4` KV) | 173.6 tok/s | 240.1 tok/s | 184.8 tok/s | **3,959 tok/s** |
| `FITQ 6.00bpw` + DFlash2 (`nvfp4` KV, hybrid) | 115.7 tok/s | 157.6 tok/s | 97.0 tok/s | 1,899 tok/s |
| `FP8 lossless` + MTP (`nvfp4` KV, hybrid) | 71.9 tok/s | 98.7 tok/s | 80.3 tok/s* | 1,505 tok/s |

*\*Greedy FP8 run had elastic `mmproj-F8_E4M3` vision enabled.*

### Known Issues
- `stop` sequences in `ember-server` are detected after emitting the token piece, so matched stop strings can appear at the end of streamed/non-streamed text.
- Enabling `EMBER_API_KEY` / `--api-key` protects all non-`OPTIONS` routes including `/` and `/health`; the embedded Web UI does not prompt for an API key.
- `NVFP4` reference pack experts were calibrated for W4A4 upstream while Ember executes W4A16.
- Current `0.2.0-beta.1` benchmark reports cover native Linux RX 7900 XTX; other RDNA 3 / 3.5 / 4 cards have not yet been re-benchmarked on this build.

---

## 0.1.0-beta.1 — 2026-12-10

Initial internal/beta baseline: 7-arch RDNA 3/3.5/4 HIP fat binary, GGUF & FITQ v1.0 loaders, resident & hybrid VRAM/RAM/NVMe execution, MTP & DFlash2 speculative decoding, OpenAI/Anthropic SSE server, prefix cache, and embedded dashboard.
