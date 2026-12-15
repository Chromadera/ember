# RX 7900 XTX Benchmarks (`0.2.0-beta.1` / `1a9060e`)

**Date:** 2026-12-15  
**Engine build:** Ember `0.2.0-beta.1` (measured on commit `1a9060e`, Tier 3CD)  
**Hardware:** AMD Radeon RX 7900 XTX (`gfx1100`, 24 GB VRAM), AMD Ryzen 7 7800X3D (16 logical CPUs), 60.9 GiB RAM, native Linux (`7.0.0-48-generic`)  
**Benchmark harness:** BetterBench `26.12.1.1`, corpus v1.0, `--slots 4`, `--max-ctx 262144` (`200000` for `Qwen3.8-Flash-Next`), `--kv-tier auto`, prefix cache disabled (`--prefix-cache-ram-mib 0 --prefix-cache-ssd-gib 0`, cold nonce).

Every table row below links directly to its preserved BetterBench JSON and interactive HTML reports under `reports/` (sanitized only for machine hostname).

---

## 1. Qwen4-35B-A3B — Qwen Thinking Sampling (`temperature=1.0, top_p=0.95, top_k=20`, `--no-vision`)

Single-stream decode (8 categories × 5 passes, 1 warmup; 40/40 OK), deep prefill ladder (2K–256K, 2 measured runs + 1 warmup; 14/14 OK), and concurrency sweep (`c=2` and `c=4`, 48 requests/level; 48/48 OK, 0 errors).

| Config | KV | Placement (`host_cold`) | `c=1` Decode (tok/s) | `c=2` Agg (tok/s) | `c=4` Agg (tok/s) | `c=4` Per-Stream p50 (tok/s) | TTFT p50 (`c=1` / `c=4`) | Prefill @8K / @64K / @256K (tok/s) | Reports |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **NV4 + Q8 dense + MTP** | `nvfp4` | Resident (`1.18 GiB` cold) | **176.5** | **213.5** | **275.4** | **82.8** | 95 / 127 ms | 3,951 / 4,072 / 3,946 | [decode](reports/thinking/nv4-q8dense-mtp-nvfp4/decode.html) · [prefill](reports/thinking/nv4-q8dense-mtp-nvfp4/prefill.html) · [conc](reports/thinking/nv4-q8dense-mtp-nvfp4/concurrency.html) |
| **NV4 + Q8 dense + DFlash2** | `nvfp4` | Resident (`0 GiB`) | 173.6 | 201.6 | 240.1 | 66.4 | **91 / 124 ms** | 4,034 / 4,070 / **3,958** | [decode](reports/thinking/nv4-q8dense-dflash2-nvfp4/decode.html) · [prefill](reports/thinking/nv4-q8dense-dflash2-nvfp4/prefill.html) · [conc](reports/thinking/nv4-q8dense-dflash2-nvfp4/concurrency.html) |
| **NV4 + BF16 dense + MTP** | `nvfp4` | Host KV (`1.16 GiB` cold) | 145.5 | 183.3 | 233.6 | 71.8 | 104 / 148 ms | 4,237 / 3,544 / 2,440 | [decode](reports/thinking/nv4-bf16dense-mtp-nvfp4/decode.html) · [prefill](reports/thinking/nv4-bf16dense-mtp-nvfp4/prefill.html) · [conc](reports/thinking/nv4-bf16dense-mtp-nvfp4/concurrency.html) |
| **NV4 + BF16 dense + DFlash2** | `nvfp4` | Host KV (`0 GiB`) | 157.0 | 165.9 | 209.4 | 56.3 | 101 / 134 ms | 4,230 / 3,558 / 2,461 | [decode](reports/thinking/nv4-bf16dense-dflash2-nvfp4/decode.html) · [prefill](reports/thinking/nv4-bf16dense-dflash2-nvfp4/prefill.html) · [conc](reports/thinking/nv4-bf16dense-dflash2-nvfp4/concurrency.html) |
| **FITQ 6.00bpw + DFlash2** | `nvfp4` | Hybrid (`6.33 GiB` cold) | 115.7 | 114.1 | 157.6 | 43.3 | 288 / 329 ms | 2,537 / 2,414 / 1,864 | [decode](reports/thinking/fitq6-dflash2-nvfp4/decode.html) · [prefill](reports/thinking/fitq6-dflash2-nvfp4/prefill.html) · [conc](reports/thinking/fitq6-dflash2-nvfp4/concurrency.html) |
| **FP8 lossless + MTP** | `nvfp4` | Hybrid (`14.42 GiB` cold) | 71.9 | 71.1 | 98.7 | 28.1 | 678 / 768 ms | 1,765 / 1,914 / 1,505 | [decode](reports/thinking/fp8-lossless-mtp-nvfp4/decode.html) · [prefill](reports/thinking/fp8-lossless-mtp-nvfp4/prefill.html) · [conc](reports/thinking/fp8-lossless-mtp-nvfp4/concurrency.html) |
| **FP8 lossless + MTP** | `q8` | Hybrid (`14.51 GiB` cold) | 73.6 | 72.8 | 97.6 | 30.3 | 684 / 764 ms | 1,756 / 1,724 / 1,246 | [decode](reports/thinking/fp8-lossless-mtp-q8/decode.html) · [prefill](reports/thinking/fp8-lossless-mtp-q8/prefill.html) · [conc](reports/thinking/fp8-lossless-mtp-q8/concurrency.html) |

> **Note:** DFlash2 runs used the `Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw` drafter (`--dflash2`); MTP runs used the standalone FP8 MTP head (`--mtp-model`).

---

## 2. Greedy Decoding (`--greedy`, Single-Stream & Prefill)

Measured on the same `1a9060e` build (5 passes/category decode, 2 runs/depth prefill; concurrency was not run in greedy mode).

| Model / Config | KV | Vision | Placement (`host_cold`) | Weighted Decode (tok/s) | Update p99 (ms) | TTFT p50 (ms) | Prefill @8K / @64K / @256K (tok/s) | Reports |
|---|---|---|---:|---:|---:|---:|---:|---|
| **35B NV4 + Q8 dense + MTP** | `nvfp4` | off | Resident (`1.18 GiB`) | **189.2** | **17.4** | 93 | 4,126 / 4,113 / 3,948 | [decode](reports/greedy/nv4-q8dense-mtp-nvfp4/decode.html) · [prefill](reports/greedy/nv4-q8dense-mtp-nvfp4/prefill.html) |
| **35B NV4 + Q8 dense + DFlash2** | `nvfp4` | off | Resident (`0 GiB`) | 184.8 | 20.1 | **90** | 4,169 / 4,089 / **3,959** | [decode](reports/greedy/nv4-q8dense-dflash2-nvfp4/decode.html) · [prefill](reports/greedy/nv4-q8dense-dflash2-nvfp4/prefill.html) |
| **35B NV4 + BF16 dense + DFlash2** | `nvfp4` | off | Host KV (`0 GiB`) | 175.7 | 23.8 | 100 | 4,301 / 3,607 / 2,462 | [decode](reports/greedy/nv4-bf16dense-dflash2-nvfp4/decode.html) · [prefill](reports/greedy/nv4-bf16dense-dflash2-nvfp4/prefill.html) |
| **35B NV4 + BF16 dense + MTP** | `nvfp4` | off | Host KV (`1.16 GiB`) | 165.7 | 17.4 | 100 | 4,296 / 3,559 / 2,459 | [decode](reports/greedy/nv4-bf16dense-mtp-nvfp4/decode.html) · [prefill](reports/greedy/nv4-bf16dense-mtp-nvfp4/prefill.html) |
| **35B FITQ 6.00bpw + DFlash2** | `nvfp4` | off | Hybrid (`6.33 GiB`) | 97.0 | 29.7 | 263 | 2,585 / 2,454 / 1,899 | [decode](reports/greedy/fitq6-dflash2-nvfp4/decode.html) · [prefill](reports/greedy/fitq6-dflash2-nvfp4/prefill.html) |
| **35B FP8 lossless + MTP** | `nvfp4` | **on** (`mmproj-F8_E4M3`) | Hybrid (`14.42 GiB`) | 80.3 | 42.4 | 681 | 1,819 / 1,944 / 1,505 | [decode](reports/greedy/fp8-lossless-vision-mtp-nvfp4/decode.html) · [prefill](reports/greedy/fp8-lossless-vision-mtp-nvfp4/prefill.html) |
| **35B FP8 lossless + MTP** | `q8` | **on** (`mmproj-F8_E4M3`) | Hybrid (`14.51 GiB`) | 79.2 | 44.7 | 713 | 1,819 / 1,735 / 1,256 | [decode](reports/greedy/fp8-lossless-vision-mtp-q8/decode.html) · [prefill](reports/greedy/fp8-lossless-vision-mtp-q8/prefill.html) |
| **Qwen3.8-Flash-Next `IQ3_S`** (no spec, **200K ctx**) | `nvfp4` | off | Hybrid (`30.81 GiB`) | 26.1 | 53.7 | 1,118 | 1,145 / 1,406 / 1,275 (@199K) | [decode](reports/greedy/qwen38-flashnext-iq3s-200k/decode.html) · [prefill](reports/greedy/qwen38-flashnext-iq3s-200k/prefill.html) |

> **Comparability notes:**
> - **Greedy vs. thinking sampling:** Greedy runs (`--greedy`) and Qwen thinking-sampling runs (`temp=1.0, top_p=0.95, top_k=20`) differ in speculative acceptance length and output length; additionally, the two greedy FP8 runs had elastic `mmproj-F8_E4M3` vision enabled while the thinking FP8 runs passed `--no-vision`.
> - **`Qwen3.8-Flash-Next IQ3_S`:** Tested without speculative decoding (`draft_mode=off`) at 200K context across 4 slots.
> - **Metric definitions:** Weighted decode is BetterBench's category-weighted median (code `0.30`, reasoning `0.20`, prose `0.15`, json `0.15`, file_edit `0.10`, summarization `0.10`). `Update p99` is the inter-update wall interval (speculative updates can carry multiple tokens).

---

## 3. Reproducing Locally

Use [scripts/bench.sh](../../scripts/bench.sh) with BetterBench `26.12.1.1+`:

```sh
./scripts/bench.sh \
  --model /path/to/qwen4-35b-a3b-nv4-q8dense.gguf \
  --mtp-model /path/to/qwen4-35b-mtp-fp8.gguf \
  --kv-type nvfp4 --ctx 262144 --slots 4 \
  --out ./out/7900xtx_nv4_mtp
```
