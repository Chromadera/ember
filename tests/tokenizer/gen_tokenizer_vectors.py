#!/usr/bin/env python3
"""Generate Stage-1 & P1t-c tokenizer test & benchmark vectors.

Writes into --out:
  1. tokenizer_vectors.bin       (Flash-Next HF oracle: NFC + merges)
  2. tokenizer_vectors_qwen4.bin (Qwen4 tiktoken oracle: no NFC + concat-rank + whole-chunk)
  3. test_tok_qwen.gguf          (minimal GGUF v3 fallback when EMBER_TEST_GGUF is unset)

Flash-Next oracle:
    parse_special=True : tokenizers.Tokenizer.from_file("<HF_MODEL_DIR>/tokenizer.json")
    parse_special=False: same config with added_tokens=[]

Qwen4 tiktoken oracle:
    tiktoken.Encoding built from base ranks derived from <HF_MODEL_DIR>/tokenizer.json
    (ByteLevel unicode string -> raw bytes -> token id) and special_tokens from added_tokens.
    pat_str copied verbatim from tokenization_qwen4.py lines 32-40.
    parse_special=True : enc.encode(text, allowed_special="all")
    parse_special=False: enc.encode(text, disallowed_special=())

Binary format (little-endian):
    magic: "EMBTKV01" (8 bytes)
    uint32: n_cases
    For each case:
        uint32: name_len, name_bytes
        uint32: text_len, text_bytes
        uint32: expected_decoded_len, expected_decoded_bytes  (NFC(text) for Flash, raw text for Qwen4)
        uint32: n_ids_plain,   uint32[n_ids_plain]   (parse_special=False)
        uint32: n_ids_special, uint32[n_ids_special] (parse_special=True)
"""
import argparse
import copy
import json
import os
import struct
import unicodedata

import tiktoken
from tokenizers import Tokenizer


HF_TOK_JSON = os.path.join(os.environ.get("EMBER_HF_DIR", ""), "tokenizer.json") if os.environ.get("EMBER_HF_DIR") else ""

# Copied verbatim from Qwen4 tokenization_qwen4.py lines 32-40 (Qwen4Tokenizer.pat_str).
QWEN4_PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def bytelevel_u2b() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def build_tiktoken_oracle(cfg: dict) -> tiktoken.Encoding:
    u2b = bytelevel_u2b()
    vocab = cfg["model"]["vocab"]
    mergeable_ranks = {
        bytes(u2b[ch] for ch in tok_str): int(tid)
        for tok_str, tid in vocab.items()
    }
    special_tokens = {
        at["content"]: int(at["id"])
        for at in cfg.get("added_tokens", [])
    }
    return tiktoken.Encoding(
        name="qwen4",
        pat_str=QWEN4_PAT_STR,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_tokens,
    )


def find_non_merge_vocab_words(cfg: dict, limit: int = 24) -> list[str]:
    """Scan vocab for real words that exist in vocab but are not produced by merges."""
    u2b = bytelevel_u2b()
    vocab = cfg["model"]["vocab"]
    merge_results = set()
    for m in cfg["model"]["merges"]:
        a, b = m.split(" ") if isinstance(m, str) else m
        merge_results.add(a + b)

    words = []
    for tok_str, tid in sorted(vocab.items(), key=lambda kv: kv[1]):
        if len(tok_str) <= 1 or tok_str in merge_results:
            continue
        raw = bytes(u2b[ch] for ch in tok_str)
        try:
            w = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        words.append(w)
        if len(words) >= limit:
            break
    return words


def build_cases(cfg: dict):
    cases = []

    def add(name, text):
        cases.append((name, text))

    # 1. Edge cases: empty, single chars, whitespace, newlines, tabs
    add("empty", "")
    add("single_space", " ")
    add("spaces_run", " " * 64)
    add("tabs_newlines", "\t\t  \n\r\n\r\n   \t \n\n\n")
    add("leading_trailing_ws", "   hello   world\t\n  ")
    add("ws_before_punct", "hello ! ? ... ---   \n\nworld")

    # 2. Contractions (case-insensitive)
    add("contractions", "I'm you're he's she'd we've they'll don't I'M YOU'RE HE'S WE'VE THEY'LL DON'T 's 'T 'Re 'vE 'm 'LL 'D")

    # 3. Numbers (single-digit split \p{N} + unicode numbers)
    add("numbers", "0 1 42 12345678901234567890 3.141592653589793 -1e-6 0xdeadbeef ²³½٠١٢٣")

    # 4. Prose
    prose = (
        "The Ember inference engine targets Qwen3.8-Flash-Next and Qwen4-35B-A3B on AMD RDNA 3, "
        "RDNA 3.5, and RDNA 4 GPUs. Notice how contractions like don't, I've, we'll, and IT'S "
        "behave alongside punctuation—em-dashes, curly quotes “like this”, ellipses…, and parentheses (a+b).\n\n"
    )
    add("prose", prose * 8)

    # 5. Code: Python, C++, JSON, YAML
    py_code = (
        "def quicksort(xs: list[int]) -> list[int]:\n"
        "    if len(xs) <= 1:\n"
        "        return xs\n"
        "    pivot = xs[len(xs) // 2]\n"
        "    return quicksort([x for x in xs if x < pivot]) + "
        "[x for x in xs if x == pivot] + quicksort([x for x in xs if x > pivot])\n\n"
    )
    cpp_code = (
        "template <typename T>\n"
        "constexpr auto clamp_val(T v, T lo, T hi) noexcept -> T {\n"
        "    return (v < lo) ? lo : (hi < v ? hi : v);\n"
        "}\n"
        "// bitmask: 0xFFu << 16 | (1u << 3)\n\n"
    )
    json_code = (
        '{"model":"qwen4exp","layers":48,"moe":{"experts":512,"top_k":10},'
        '"flags":[true,false,null],"escaped":"line1\\n\\t\\"quote\\""}\n'
    )
    yaml_code = (
        "server:\n"
        "  host: 127.0.0.1\n"
        "  port: 8080\n"
        "  slots:\n"
        "    - id: 0\n"
        "      max_ctx: 262144\n"
        "    - id: 1\n"
        "      kv_dtype: bf16\n\n"
    )
    add("code_mixed", (py_code + cpp_code + json_code + yaml_code) * 6)

    # 6. CJK (Chinese, Japanese, Korean)
    cjk = (
        "量子计算与大语言模型推理引擎优化：在AMD显卡上实现高效稀疏注意力机制。\n"
        "日本語のテキスト処理テスト：カタカナ、ひらがな、漢字（東京・大阪・京都）と半角ｶﾀｶﾅ。\n"
        "한국어 토크나이저 테스트: 가나다라마바사 아자차카타파하 12345!\n"
    )
    add("cjk", cjk * 8)

    # 7. Arabic + Devanagari + mixed RTL/LTR
    arabic_dev = (
        "مرحبا بكم في اختبار محرك الاستدلال اللغوي مع الأرقام ١٢٣٤٥ وعلامات الترقيم، والنصوص المختلطة Python3!\n"
        "नमस्ते दुनिया! देवनागरी लिपि में संयुक्ताक्षर और मात्राएँ: क्ष त्र ज्ञ श्री, हिंदी और संस्कृत परीक्षण।\n"
    )
    add("arabic_devanagari", arabic_dev * 8)

    # 8. Emoji incl. ZWJ, skin tones, flags, variation selectors
    emoji = (
        "😀😂🥹🤖🚀🔥✨🫶🏽👍🏻👍🏿 "
        "👨‍👩‍👧‍👦 👩‍🔬🏽‍💻 🧑‍🚀 🏳️‍🌈 🇺🇸 🇯🇵 "
        "❤️‍🔥 👁️‍🗨️ #️⃣ 1️⃣ ☀️⚡\n"
    )
    add("emoji", emoji * 8)

    # 9. URLs & paths
    urls = (
        "https://example.com:8443/v1/chat/completions?model=qwen4-35b-a3b&stream=true#section-2.1\n"
        "ssh://user@192.0.2.1/models/Qwen3.8-Flash-Next-00001-of-00002.gguf\n"
        "mailto:dev+test_01@sub.domain.org\n"
    )
    add("urls", urls * 8)

    # 10. NFC-changing combining sequences (NFD accents, Hangul Jamo, multi-mark reordering)
    nfc_tricky = (
        "Cafe\u0301 re\u0301sume\u0301 nai\u0308ve A\u030a\u0323 o\u031b\u0301 "
        "\u1100\u1161\u11a8 \u110c\u1169\u11bc "
        "q\u0307\u0323 q\u0323\u0307 "  # canonical reordering (ccc 230 vs 220)
        "\u03a9 \u2126 "  # Greek Omega vs Ohm sign (singleton decomp -> Omega)
        "\u0065\u0301\u0327 "
        "\u0915\u093c "   # Devanagari ka + nukta -> qa (U+0958)
        "\u304b\u3099 "   # Hiragana ka + dakuten -> ga
        "\n"
    )
    add("nfc_combining", nfc_tricky * 12)

    # 11. Mixed scripts in single words / lines
    mixed = "alphaΩbeta测试123مرحباनमस्ते🚀foo_bar's\n"
    add("mixed_scripts", mixed * 16)

    # 12. Literal added/special tokens & partial/overlapping sequences
    specials = (
        "Literal <|im_start|>system\nYou are helpful.<|im_end|>\n"
        "<|im_start|>user\nShow <think>reasoning</think> and <tool_call>fn</tool_call> "
        "and <tool_response>ok</tool_response> plus <|endoftext|> <|fim_prefix|><|fim_middle|><|fim_suffix|>!\n"
        "Partial <|im_star and <thin and <|im_start|><|im_end|><|im_start|>.\n"
        "lists. <think>\n"
    )
    add("literal_specials", specials * 8)

    # 13. Non-merge vocab words (whole-chunk shortcut vs merges BPE) + long (>64B) chunk
    non_merge = find_non_merge_vocab_words(cfg, limit=24)
    nm_block = "\n".join(non_merge) + "\n"
    nm_block += (
        "俱乐部 毛泽东 加拿大 新加坡 阿拉伯 各种各样的 为了解决 全心全意为人民 "
        "рассматривать Материалы Материал жидкости Negeri masyarakat.\n"
    )
    # Also test a >64-byte single regex pretoken (triggers heap BPE path in C++)
    nm_block += "supercalifragilisticexpialidocious" * 3 + "\n"
    add("whole_chunk_and_long", nm_block)

    # 14. Big >= 50k-token corpus combining all categories with per-iteration variation
    chunk = (
        prose
        + py_code
        + cpp_code
        + json_code
        + yaml_code
        + cjk
        + arabic_dev
        + emoji
        + urls
        + nfc_tricky
        + mixed
        + nm_block
        + ("    \t  \n\r\n" + "0123456789" * 6 + "\n")
        + specials
    )
    # Target >= 60k tokens (~185 KB)
    big_parts = []
    for i in range(65):
        big_parts.append(f"## Block {i} / {i * 7919 + 13} — tag_{i % 17}\n")
        big_parts.append(chunk)
    big_corpus = "".join(big_parts)
    add("corpus_50k", big_corpus)

    return cases


def write_minimal_gguf(out_dir: str, cfg: dict) -> str:
    """Write a minimal GGUF v3 with tokenizer metadata so CTest runs without EMBER_TEST_GGUF."""
    gguf_path = os.path.join(out_dir, "test_tok_qwen.gguf")
    vocab = cfg["model"]["vocab"]
    n_vocab = max(vocab.values()) + 1
    for at in cfg["added_tokens"]:
        n_vocab = max(n_vocab, int(at["id"]) + 1)

    tokens_list = [""] * n_vocab
    types_list = [1] * n_vocab
    for tok_s, tid in vocab.items():
        tokens_list[int(tid)] = tok_s
    for at in cfg["added_tokens"]:
        tid = int(at["id"])
        tokens_list[tid] = at["content"]
        types_list[tid] = 3 if at.get("special", False) else 4

    merges_raw = cfg["model"]["merges"]
    merges_list = [m if isinstance(m, str) else f"{m[0]} {m[1]}" for m in merges_raw]

    VT_UINT32 = 4
    VT_INT32 = 5
    VT_BOOL = 7
    VT_STRING = 8
    VT_ARRAY = 9

    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs = [
        pack_str("general.architecture") + struct.pack("<I", VT_STRING) + pack_str("qwen4exp"),
        pack_str("general.name") + struct.pack("<I", VT_STRING) + pack_str("Qwen3.8-Flash-Next"),
        pack_str("tokenizer.ggml.model") + struct.pack("<I", VT_STRING) + pack_str("gpt2"),
        pack_str("tokenizer.ggml.pre") + struct.pack("<I", VT_STRING) + pack_str("qwen35"),
        pack_str("tokenizer.ggml.bos_token_id") + struct.pack("<II", VT_UINT32, 248044),
        pack_str("tokenizer.ggml.eos_token_id") + struct.pack("<II", VT_UINT32, 248046),
        pack_str("tokenizer.ggml.add_bos_token") + struct.pack("<IB", VT_BOOL, 0),
        pack_str("tokenizer.ggml.tokens")
        + struct.pack("<IIQ", VT_ARRAY, VT_STRING, len(tokens_list))
        + b"".join(pack_str(t) for t in tokens_list),
        pack_str("tokenizer.ggml.token_type")
        + struct.pack("<IIQ", VT_ARRAY, VT_INT32, len(types_list))
        + struct.pack(f"<{len(types_list)}i", *types_list),
        pack_str("tokenizer.ggml.merges")
        + struct.pack("<IIQ", VT_ARRAY, VT_STRING, len(merges_list))
        + b"".join(pack_str(m) for m in merges_list),
    ]

    with open(gguf_path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, 0, len(kvs)))
        for entry in kvs:
            f.write(entry)
        pos = f.tell()
        pad = (32 - (pos % 32)) % 32
        if pad:
            f.write(b"\x00" * pad)
    return gguf_path


def write_vector_file(path: str, cases: list[tuple[str, str]], enc_fn, decode_fn):
    total_corpus_tokens = 0
    total_corpus_bytes = 0
    with open(path, "wb") as out:
        out.write(b"EMBTKV01")
        out.write(struct.pack("<I", len(cases)))
        for name, text in cases:
            name_b = name.encode("utf-8")
            text_b = text.encode("utf-8")
            dec_b = decode_fn(text).encode("utf-8")
            ids_plain, ids_special = enc_fn(text)
            if name == "corpus_50k":
                total_corpus_tokens = len(ids_plain)
                total_corpus_bytes = len(text_b)

            out.write(struct.pack("<I", len(name_b)))
            out.write(name_b)
            out.write(struct.pack("<I", len(text_b)))
            out.write(text_b)
            out.write(struct.pack("<I", len(dec_b)))
            out.write(dec_b)
            out.write(struct.pack("<I", len(ids_plain)))
            if ids_plain:
                out.write(struct.pack(f"<{len(ids_plain)}I", *ids_plain))
            out.write(struct.pack("<I", len(ids_special)))
            if ids_special:
                out.write(struct.pack(f"<{len(ids_special)}I", *ids_special))

    size_kb = os.path.getsize(path) / 1024.0
    print(f"Wrote {path} ({size_kb:.1f} KiB), {len(cases)} cases; "
          f"corpus_50k = {total_corpus_bytes} bytes, {total_corpus_tokens} tokens")
    assert total_corpus_tokens >= 50000, f"Corpus too small: {total_corpus_tokens} tokens"


def report_disagreements(label: str, cases: list[tuple[str, str]], ref_fn, other_fn):
    corpus_diffs = 0
    total_case_diffs = 0
    examples = []
    for name, text in cases:
        ref = ref_fn(text)
        oth = other_fn(text)
        if name == "corpus_50k":
            # Compare chunk-by-chunk across lines to count distinct line-level disagreements
            for line in text.splitlines():
                r_l = ref_fn(line)
                o_l = other_fn(line)
                if r_l != o_l:
                    corpus_diffs += 1
                    if len(examples) < 5:
                        examples.append((line[:72], r_l[:10], o_l[:10]))
        elif ref != oth:
            total_case_diffs += 1
    print(f"  {label}: corpus_50k diff_lines={corpus_diffs}, non-corpus diff_cases={total_case_diffs}")
    for ex_text, r_s, o_s in examples[:3]:
        print(f"    ex {ex_text!r}: tik={r_s} vs other={o_s}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--hf-dir", default=os.environ.get("EMBER_HF_DIR", ""), help="HF dir with tokenizer.json")
    args = ap.parse_args()

    hf_tok = os.path.join(args.hf_dir, "tokenizer.json") if args.hf_dir else HF_TOK_JSON
    if not hf_tok or not os.path.exists(hf_tok):
        raise SystemExit("Pass --hf-dir or set EMBER_HF_DIR to a directory containing tokenizer.json")

    os.makedirs(args.out, exist_ok=True)
    with open(hf_tok, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    tok_flash_special = Tokenizer.from_file(hf_tok)
    cfg_flash_plain = copy.deepcopy(cfg)
    cfg_flash_plain["added_tokens"] = []
    tok_flash_plain = Tokenizer.from_str(json.dumps(cfg_flash_plain))

    cfg_compat = copy.deepcopy(cfg)
    cfg_compat["normalizer"] = None
    cfg_compat["model"]["ignore_merges"] = True
    compat_specials = {
        "<tool_call>", "</tool_call>",
        "<tool_response>", "</tool_response>",
        "<think>", "</think>",
    }
    for at in cfg_compat["added_tokens"]:
        if at.get("content") in compat_specials:
            at["special"] = True
    tok_compat = Tokenizer.from_str(json.dumps(cfg_compat))

    tik_enc = build_tiktoken_oracle(cfg)
    cases = build_cases(cfg)

    write_vector_file(
        os.path.join(args.out, "tokenizer_vectors.bin"),
        cases,
        lambda t: (
            tok_flash_plain.encode(t, add_special_tokens=False).ids,
            tok_flash_special.encode(t, add_special_tokens=False).ids,
        ),
        lambda t: unicodedata.normalize("NFC", t),
    )

    write_vector_file(
        os.path.join(args.out, "tokenizer_vectors_qwen4.bin"),
        cases,
        lambda t: (
            tik_enc.encode(t, disallowed_special=()),
            tik_enc.encode(t, allowed_special="all"),
        ),
        lambda t: t,
    )

    gguf_path = write_minimal_gguf(args.out, cfg)
    print(f"Wrote {gguf_path} ({os.path.getsize(gguf_path)/(1024*1024):.1f} MiB)")

    print("Oracle disagreements vs tiktoken (disallowed_special=(), ordinary text):")
    report_disagreements(
        "HF compat (normalizer=None, ignore_merges=True, added_tokens intact, add_special_tokens=False)",
        cases,
        lambda t: tik_enc.encode(t, disallowed_special=()),
        lambda t: tok_compat.encode(t, add_special_tokens=False).ids,
    )
    report_disagreements(
        "HF Flash (NFC, ignore_merges=False, added_tokens=[], add_special_tokens=False)",
        cases,
        lambda t: tik_enc.encode(t, disallowed_special=()),
        lambda t: tok_flash_plain.encode(t, add_special_tokens=False).ids,
    )


if __name__ == "__main__":
    main()
