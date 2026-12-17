# Third-Party Notices

Ember is licensed under the Apache License, Version 2.0 (see [LICENSE](LICENSE)).
It incorporates, adapts, or transcribes the following third-party components and data:

| Component | Paths in Ember | Upstream Source | License |
|---|---|---|---|
| **stb_image** | `third_party/stb_image.h` | Sean Barrett and contributors (`https://github.com/nothings/stb`) | Public Domain (Unlicense) or MIT License (embedded in header) |
| **libwebp** (WebP decoder; linked from the system package or fetched at configure time by CMake `EMBER_WEBP`, not vendored) | build-time dependency of `src/vision/vision_encoder.cpp` | Google Inc. and the WebM Project (`https://chromium.googlesource.com/webm/libwebp`) | BSD 3-Clause License ([third_party/licenses/BSD-3-libwebp.txt](third_party/licenses/BSD-3-libwebp.txt)) |
| **llama.cpp / ggml** (Unicode tables & helpers; GGUF block layouts, IQ lookup tables, dequantization references, RDNA4 WMMA reference notes) | `src/tokenizer/third_party/llama_unicode/`, `include/ember/iq_tables.h`, `include/ember/quant.h`, `src/core/quant_ref.cpp`, `src/cpu/cpu_moe.cpp`, `src/hip/wmma_traits.h` | `https://github.com/ggml-org/llama.cpp` (commit `3cf03257`) | MIT License — Copyright (c) 2023–2026 The ggml authors ([third_party/licenses/MIT-llama-cpp.txt](third_party/licenses/MIT-llama-cpp.txt)) |
| **Nib** (dashboard SPA layout & interaction patterns) | `src/server_ui.hpp` | `https://github.com/Chromadera/nib` | Apache License 2.0 (see [LICENSE](LICENSE)); Ember's branding, palette, copy, and server bindings are its own |
| **Hugging Face `transformers`** (reference Python op & PLE hash transcriptions for parity testing) | `ref/ember_ref/ops.py`, `ref/ember_ref/config.py` | `https://github.com/huggingface/transformers` | Apache License 2.0 (see [LICENSE](LICENSE)) |
| **SGLang & vLLM** (DFlash2 & MTP reference math transcriptions for parity testing) | `ref/ember_ref/dflash2.py`, `ref/ember_ref/mtp.py` | `https://github.com/sgl-project/sglang`, `https://github.com/vllm-project/vllm` | Apache License 2.0 (see [LICENSE](LICENSE)) |
| **Qwen4-35B-A3B tokenizer compatibility fixtures** | `tests/tokenizer/qwen4_35b_compat/` | Qwen Team, Alibaba Cloud (`Qwen/Qwen4-35B-A3B`) | Apache License 2.0 (see [LICENSE](LICENSE)) |
| **Unicode Character Database** (Unicode 15.0.0 NFC decomposition/composition tables) | `src/tokenizer/unicode_nfc_data.cpp` | Unicode, Inc. (`https://www.unicode.org`) via Python `unicodedata` | Unicode License v3 ([third_party/licenses/UNICODE-LICENSE.txt](third_party/licenses/UNICODE-LICENSE.txt)) |
