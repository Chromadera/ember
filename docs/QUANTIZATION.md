# Quantization

How Ember stores weights, which quantization format to pick, and how precision trade-offs were measured.

## Weight Formats Ember Loads

| Container | Supported Types |
|---|---|
| **GGUF** | 19-type GPU dispatch set: `F32`, `BF16`, `F16`, `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S`, `IQ1_M`, `Q2_0`, `NVFP4`, `F8_E4M3` (with 128×128 block scales) |
| **`.fitq`** | FITQ v1.0 trellis-quantized containers (experts + FP16/BF16 dense tensors, optional embedded vision weights) |

`NVFP4` is the fastest format on RDNA 3/3.5/4: 36 bytes per 64 weights (four UE4M3 scales + 32 bytes of E2M1 nibbles) plus a per-expert FP32 scale, executed with 16-bit activations.

Dense and expert (including shared-expert) weights must use one of the 19 GPU-supported types above (verified across all 5 dispatch tables by [scripts/check_dispatch_tables.sh](../scripts/check_dispatch_tables.sh)). `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, and `MXFP4` have no GPU kernel: they are accepted only where a tensor is CPU-dequantized at load (such as norms or control tensors) and rejected by a load-time role×type preflight for dense/expert weights.

## Choosing a Pack (24 GB RX 7900 XTX Reference)

| Goal | Recommended Pack | Notes |
|---|---|---|
| **Fastest resident (24 GB)** | `Qwen4-35B-A3B` NVFP4 q8dense (~43.7 GB) | ~18.1 GB of experts fit in VRAM; the ~20.5 GB n-gram PLE table streams via `io_uring` `O_DIRECT` |
| **Higher dense precision (24 GB)** | `Qwen4-35B-A3B` NVFP4 bf16dense | Keeps dense layers in BF16; KV spills to host tier at 262K |
| **6-bit trellis (hybrid)** | `Qwen4-35B-A3B` FITQ 6.00bpw | ~6.3 GiB cold experts in anonymous host RAM |
| **Lossless FP8 (hybrid)** | `Qwen4-35B-A3B` FP8 lossless (~58.5 GB) | ~14.4 GiB cold experts in anonymous host RAM; lowest KLD |
| **125B-class hybrid** | `Qwen3.8-Flash-Next` GSQ-RCO `IQ3_S` | ~30.8 GiB cold experts in anonymous host RAM; 200K context |
| **16 GB cards** | Simulate or run with `--vram-cap-gib 16` | Elastic LFU VRAM expert cache + anonymous host cold store (`--host-budget`) |

Rule of thumb for `Qwen4-35B-A3B`: routed experts are ~41% of file size and the n-gram PLE table is ~47%. Because the n-gram table is a sparse lookup (16 rows/token), it streams on demand from RAM/NVMe rather than occupying VRAM.

## Loading Flags That Matter

```sh
ember-server --model qwen4-35b-a3b-nv4-q8dense.gguf \
  --kv-type nvfp4 --kv-tier auto \
  --max-ctx 262144 --slots 4 \
  --mtp-model qwen4-35b-mtp-fp8.gguf \
  --port 7777
```

| Flag | Default / Effect |
|---|---|
| `--kv-type bf16\|q8\|nvfp4` | KV cache precision (`ember-server` defaults to `nvfp4`; `ember-cli` defaults to `bf16`). `nvfp4` uses ~1.5 GiB at 262K ctx on 35B; `bf16` is ~4× that. |
| `--max-ctx N` | Shared KV pool budget across all active slots (`0` = auto: `min(262144, model ctx_train)`). |
| `--slots N` | Concurrent active slots (`1..4` on resident shared pool; default `4` on `ember-server`). |
| `--kv-tier auto\|host` | QSA KV placement (`auto` = pool decides; `host` = shared host KV pool, requires mapped non-coherent host memory; `vram` is a deprecated alias for `auto`). |
| `--vram-cap-gib N` | Cap engine VRAM budget in GiB; the elastic expert cache adapts. |
| `--vram-reserve-mib N` | VRAM reserve kept free (auto: up to 1024 MiB native Linux, 1536 MiB WSL2). |
| `--host-budget GiB` | Total host RAM budget for anonymous cold experts + host KV (`0` = auto: `min(32 GiB, MemAvailable - 4 GiB)`). |
| `--no-host-anon-cold` | Keep cold experts in legacy file-backed `mmap` instead of the default anonymous host copy. |
| `--warm-cold` | Pre-fault cold experts into host RAM after load (for opt-in `mlock`, set `EMBER_MLOCK_COLD=1`). |
| `--expert-profile FILE` | Pre-seed the hot-expert set from a routing profile. |
| `--ngram-table PATH` | Override the embedded PLE n-gram table with an external sharded BF16/FP8 directory or `.gguf`. |
| `--mtp` / `--mtp-model FILE` | Speculative MTP drafting: `--mtp` uses an embedded head inside the main GGUF; `--mtp-model` loads a standalone MTP GGUF. Mutually exclusive with `--dflash2`. |
| `--mtp-draft-vocab N` | Score only LM-head rows `[0, N)` in MTP *draft* steps (verify stays full-vocab, lossless). `65536` cut ~0.4 ms per draft step on a Q8 head with the screened head off (+6% decode on English); `0` (default) = full vocab. Ignored when the 2-bit screened head is active. |
| `--indexer-keys int8\|bf16` | QSA indexer block-key storage. `int8` (default): 128 int8 codes + fp32 scale per block (144 B vs 256 B), `sdot4` decode scoring, exact-int32 WMMA prefill scoring, bit-identical prefill/decode selections. `bf16`: legacy layout (`EMBER_INDEXER_INT8=0` does the same). |
| `--dflash2 PATH` | DFlash2 block-diffusion drafter (`.fitq` or HF directory); `--dflash2-codebooks-ram` pins codebooks in RAM (also auto-enabled when free VRAM < 1.5 GiB). |
| `--no-suffix-draft` | Disable the default-on lossless 4-gram suffix drafter. |
| `--mmproj FILE` / `--no-vision` / `--vision-resident` / `--vision-cpu` | Vision projector override, opt-out, permanent VRAM residency, or CPU-only encoding (weights in host RAM, 0 MiB VRAM, `--cpu-threads` pool). Default: auto-detect embedded FITQ vision → sibling/parent `mmproj*.gguf` ranked `FP8 > Q8 > BF16/F16`, elastic on-demand VRAM in hybrid/tight setups. |
| `--print-memory` | Print the engine placement/memory plan after loading and exit. |

Use `ember-inspect <model.gguf|model.fitq|dir>` to inspect tensor layout and estimate VRAM/RAM placement before loading.

To quantize a BF16/F16/F32 vision `mmproj*.gguf` projector to FP8 (`F8_E4M3` with side scales), use:

```sh
./scripts/quantize_mmproj_fp8.py --in mmproj-BF16.gguf --out mmproj-F8_E4M3.gguf
```

## Reference Pack Layouts

| Pack | Size (bytes) | Weight Layout |
|---|---:|---|
| `Qwen4-35B-A3B-NVFP4-q8dense` | 43,718,486,752 | NVFP4 experts (layers 0–39), Q8_0 dense, BF16 controls, F8_E4M3 n-gram |
| `Qwen4-35B-A3B-FP8-lossless` | 58,515,543,232 | F8_E4M3 experts with 128×128 block scales, F8_E4M3 n-gram, BF16 dense |

## Reference Quality Measurements (KLD)

> **Methodology disclosure:** The KLD figures below were measured externally against the BF16 teacher across 8,192 positions of a fixed wikitext stream (top-64 + aggregated tail, greedy, BF16 KV) during quantization development — using `vLLM` (W8A8) for the official FP8 reference row and `llama.cpp` for the NVFP4 / GSQ-RCO IQ3 rows, rather than inside Ember's own runtime. Treat them as quantization-format reference numbers, not Ember-executed end-to-end evals.

| Pack | KLD mean | KLD median | top-1 | top-5 | high-confidence top-1 ($p_1 > 0.8$) |
|---|---:|---:|---:|---:|---:|
| Qwen FP8 official (vLLM W8A8 ref) | 0.0623 | 0.0214 | 91.26% | 99.76% | 99.85% |
| NVFP4 q8dense | 0.1031 | 0.0372 | 88.35% | 99.48% | 99.19% |
| GSQ-RCO `IQ3_S` | 0.1842 | 0.0682 | 84.74% | 98.57% | 99.01% |
| GSQ-RCO `IQ3_XXS` | 0.2252 | 0.0852 | 83.25% | 98.11% | 98.23% |

### Precision Trade-Offs

| Choice | Footprint | Quality Effect |
|---|---|---|
| Experts NVFP4 vs FP8 | ~18.1 GB vs ~32.2 GB | KLD 0.1031 vs 0.0623 |
| Dense `Q8_0` vs `BF16` | ~2.6 GB vs ~7.3 GB | +0.0016 KLD, ~0.3 pt top-1 |
| n-gram `F8_E4M3` vs `IQ4_NL` | ~20.5 GB vs ~11.5 GB | `F8_E4M3` preserves higher quality |
| KV `nvfp4` vs `bf16` at 262K | ~1.5 GiB vs ~6 GiB | Workload-dependent; `nvfp4` enables 262K resident on 24 GB |

## Calibration Note

The NVFP4 experts in the reference pack were calibrated for W4A4 upstream while Ember executes W4A16; a W4A16-calibrated rebuild at the same layout is expected to lower KLD at identical size.
