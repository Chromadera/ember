#include "ember/tokenizer.h"
#include "ember/chat.h"
#include "ember/mini_json.h"

#include "gguf_writer.h"
#include "harness.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

const char* env_gguf_path() {
#ifdef EMBER_TEST_GGUF
    const char* p = EMBER_TEST_GGUF;
    if (p && *p) return p;
#endif
    const char* e = std::getenv("EMBER_TEST_GGUF");
    return (e && *e) ? e : nullptr;
}

std::string vec_dir() {
    const char* d = std::getenv("EMBER_TEST_VECTOR_DIR");
    if (d && *d) return d;
#ifdef EMBER_TEST_VECTOR_DIR
    return EMBER_TEST_VECTOR_DIR;
#else
    return "vectors";
#endif
}

// Verify every byte in `s` forms complete, valid UTF-8 code points.
bool is_valid_utf8(const std::string& s) {
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const uint8_t c0 = uint8_t(s[i]);
        if (c0 < 0x80) {
            ++i;
            continue;
        }
        size_t need = 0;
        uint32_t cp = 0;
        if (c0 >= 0xC2 && c0 <= 0xDF) {
            need = 2;
            cp = c0 & 0x1F;
        } else if (c0 >= 0xE0 && c0 <= 0xEF) {
            need = 3;
            cp = c0 & 0x0F;
        } else if (c0 >= 0xF0 && c0 <= 0xF4) {
            need = 4;
            cp = c0 & 0x07;
        } else {
            return false;
        }
        if (i + need > n) return false;
        for (size_t k = 1; k < need; ++k) {
            const uint8_t ck = uint8_t(s[i + k]);
            if ((ck & 0xC0) != 0x80) return false;
            cp = (cp << 6) | (ck & 0x3F);
        }
        if ((need == 2 && cp < 0x80) || (need == 3 && (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF))) ||
            (need == 4 && (cp < 0x10000 || cp > 0x10FFFF))) {
            return false;
        }
        i += need;
    }
    return true;
}

struct VectorCase {
    std::string name;
    std::string text;
    std::string expected_decoded;
    std::vector<uint32_t> ids_plain;
    std::vector<uint32_t> ids_special;
};

std::vector<VectorCase> load_vectors(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open tokenizer vector file: " + path);

    auto read_u32 = [&]() -> uint32_t {
        uint32_t v = 0;
        if (!f.read(reinterpret_cast<char*>(&v), 4)) {
            throw std::runtime_error("unexpected EOF reading u32 from " + path);
        }
        return v;
    };
    auto read_str = [&]() -> std::string {
        uint32_t len = read_u32();
        std::string s(len, '\0');
        if (len > 0 && !f.read(s.data(), len)) {
            throw std::runtime_error("unexpected EOF reading string from " + path);
        }
        return s;
    };
    auto read_ids = [&]() -> std::vector<uint32_t> {
        uint32_t len = read_u32();
        std::vector<uint32_t> v(len);
        if (len > 0 && !f.read(reinterpret_cast<char*>(v.data()), std::streamsize(len) * 4)) {
            throw std::runtime_error("unexpected EOF reading ids from " + path);
        }
        return v;
    };

    char magic[8] = {};
    if (!f.read(magic, 8) || std::memcmp(magic, "EMBTKV01", 8) != 0) {
        throw std::runtime_error("bad magic in " + path);
    }
    uint32_t n_cases = read_u32();
    std::vector<VectorCase> out;
    out.reserve(n_cases);
    for (uint32_t i = 0; i < n_cases; ++i) {
        VectorCase c;
        c.name = read_str();
        c.text = read_str();
        c.expected_decoded = read_str();
        c.ids_plain = read_ids();
        c.ids_special = read_ids();
        out.push_back(std::move(c));
    }
    return out;
}

std::string byte_to_gpt2(uint8_t b) {
    uint32_t cp = 0;
    if ((b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE)) {
        cp = b;
    } else {
        uint32_t n = 0;
        for (int x = 0; x < int(b); ++x) {
            bool printable = (x >= '!' && x <= '~') || (x >= 0xA1 && x <= 0xAC) || (x >= 0xAE && x <= 0xFF);
            if (!printable) ++n;
        }
        cp = 256 + n;
    }
    std::string s;
    if (cp < 0x80) {
        s.push_back(char(cp));
    } else {
        s.push_back(char(0xC0 | (cp >> 6)));
        s.push_back(char(0x80 | (cp & 0x3F)));
    }
    return s;
}

void write_synth_gguf(const std::string& path,
                      const std::string& general_name,
                      const std::vector<std::string>& extra_tokens,
                      const std::vector<ember::TokenType>& extra_types,
                      const std::vector<std::string>& merges) {
    std::vector<std::string> tokens;
    std::vector<int64_t> types;
    for (int b = 0; b < 256; ++b) {
        tokens.push_back(byte_to_gpt2(uint8_t(b)));
        types.push_back(int64_t(ember::TokenType::Normal));
    }
    for (size_t i = 0; i < extra_tokens.size(); ++i) {
        tokens.push_back(extra_tokens[i]);
        types.push_back(int64_t(extra_types[i]));
    }

    ember_test::GgufBuilder gb;
    gb.kv_string("general.name", general_name);
    gb.kv_string("tokenizer.ggml.model", "gpt2");
    gb.kv_string("tokenizer.ggml.pre", "qwen35");
    gb.kv_array_string("tokenizer.ggml.tokens", tokens);
    gb.kv_array_i64("tokenizer.ggml.token_type", types);
    gb.kv_array_string("tokenizer.ggml.merges", merges);
    gb.kv_bool("tokenizer.ggml.add_bos_token", false);
    gb.finalize();
    gb.pad_to(32);
    ember_test::write_file(path, gb.bytes());
}

EMBER_TEST(synthetic_gguf_and_stream_decoder) {
    namespace fs = std::filesystem;
    fs::path tmp = fs::temp_directory_path() / "ember_test_tok_synth.gguf";

    // Named vectors, not braced temporaries: GCC 15 -O2 emits a false-positive
    // -Wfree-nonheap-object for an inlined initializer_list<std::string> here.
    const std::vector<std::string> synth_tokens = {"ab", "abc", "<|test|>"};
    const std::vector<ember::TokenType> synth_types = {
        ember::TokenType::Normal, ember::TokenType::Normal, ember::TokenType::Control};
    const std::vector<std::string> synth_merges = {"a b", "ab c"};
    write_synth_gguf(tmp.string(), "Qwen3.8-Flash-Next", synth_tokens, synth_types, synth_merges);
    const uint32_t sp_id = 258;

    ember::Tokenizer tok = ember::Tokenizer::load(tmp.string());
    fs::remove(tmp);

    ember_test::expect_true(tok.options() == ember::TokenizerOptions::FlashNext(), "auto flash preset");
    ember_test::expect_eq(tok.n_vocab(), size_t(259), "synth vocab");
    auto ids1 = tok.encode("abc <|test|>", false);
    ember_test::expect_true(ids1.size() > 2, "parse_special=false splits <|test|>");
    auto ids2 = tok.encode("abc <|test|>", true);
    ember_test::expect_eq(ids2.size(), 3u, "parse_special=true: 'abc', ' ', '<|test|>'");
    ember_test::expect_eq(ids2[0], 257u, "abc merged");
    ember_test::expect_eq(ids2[2], sp_id, "special token id");

    // StreamDecoder on a 4-byte emoji (F0 9F 98 80) split byte-by-byte
    std::vector<uint32_t> emoji_bytes = {0xF0, 0x9F, 0x98, 0x80};
    ember::Tokenizer::StreamDecoder sd(&tok);
    ember_test::expect_eq_str(sd.feed(emoji_bytes[0]), "", "byte 0 buffered");
    ember_test::expect_eq_str(sd.feed(emoji_bytes[1]), "", "byte 1 buffered");
    ember_test::expect_eq_str(sd.feed(emoji_bytes[2]), "", "byte 2 buffered");
    ember_test::expect_eq_str(sd.feed(emoji_bytes[3]), "\xF0\x9F\x98\x80", "byte 3 emits emoji");
    ember_test::expect_eq_str(sd.finish(), "", "finish empty");

    // Incomplete tail replaced with U+FFFD
    ember::Tokenizer::StreamDecoder sd2(&tok);
    ember_test::expect_eq_str(sd2.feed('A'), "A", "ASCII emitted");
    ember_test::expect_eq_str(sd2.feed(0xF0), "", "incomplete lead buffered");
    ember_test::expect_eq_str(sd2.feed(0x9F), "", "incomplete 2nd byte buffered");
    ember_test::expect_eq_str(sd2.finish(), "\xEF\xBF\xBD", "incomplete tail -> U+FFFD");
}

EMBER_TEST(options_and_tiktoken_unit) {
    namespace fs = std::filesystem;
    fs::path tmp_q4 = fs::temp_directory_path() / "ember_test_tok_q4_unit.gguf";
    fs::path tmp_fl = fs::temp_directory_path() / "ember_test_tok_fl_unit.gguf";

    // Adversarial synth vocab:
    //   256: "ab"    (merge rank 1: "a b")
    //   257: "bc"    (merge rank 0: "b c" -> lower merge rank than "a b", higher id!)
    //   258: "cd"    (merge rank 2: "c d")
    //   259: "abcdx" (NOT in merges -> whole-chunk shortcut only)
    //   260: "aaa"   (NOT in merges)
    //   261: "ef"    (merge rank 3: "e f")
    //   262: "gh"    (merge rank 4: "g h")
    //   263: "efgh"  (NOT in merges, but formed by concat("ef", "gh"))
    // On "abcd":
    //   Merges: rank 0 ("b c") -> [a, bc, d] = {'a', 257, 'd'}.
    //   Tiktoken: rank("ab")=256 < rank("bc")=257 -> "a b", then "c d" -> {256, 258}.
    // On "efghy" (suffix prevents whole-chunk):
    //   Merges: ("ef", "gh") not in merges -> {261, 262, 'y'}.
    //   Tiktoken: concat("ef", "gh")=="efgh" (263) -> {263, 'y'}.
    const std::vector<std::string> extra_toks = {
        "ab", "bc", "cd", "abcdx", "aaa", "ef", "gh", "efgh"};
    const std::vector<ember::TokenType> extra_types(extra_toks.size(), ember::TokenType::Normal);
    const std::vector<std::string> merges = {"b c", "a b", "c d", "e f", "g h"};

    write_synth_gguf(tmp_q4.string(), "Qwen4-35B-A3B", extra_toks, extra_types, merges);
    write_synth_gguf(tmp_fl.string(), "Qwen3.8-Flash-Next", extra_toks, extra_types, merges);

    ember::Tokenizer q4_auto = ember::Tokenizer::load(tmp_q4.string());
    ember::Tokenizer fl_auto = ember::Tokenizer::load(tmp_fl.string());
    ember::Tokenizer q4_ovr = ember::Tokenizer::load(tmp_fl.string(), ember::TokenizerOptions::Qwen4());
    ember::Tokenizer fl_ovr = ember::Tokenizer::load(tmp_q4.string(), ember::TokenizerOptions::FlashNext());
    fs::remove(tmp_q4);
    fs::remove(tmp_fl);

    ember_test::expect_true(q4_auto.options() == ember::TokenizerOptions::Qwen4(), "auto detect Qwen4");
    ember_test::expect_true(fl_auto.options() == ember::TokenizerOptions::FlashNext(), "auto detect FlashNext");
    ember_test::expect_true(q4_ovr.options() == ember::TokenizerOptions::Qwen4(), "explicit override Qwen4");
    ember_test::expect_true(fl_ovr.options() == ember::TokenizerOptions::FlashNext(), "explicit override FlashNext");

    // 1. Concat-rank BPE order vs merges-table order on "abcd"
    auto m_ids = fl_auto.encode("abcd", false);
    auto t_ids = q4_auto.encode("abcd", false);
    ember_test::expect_eq(m_ids.size(), 3u, "merges 'abcd' -> [a, bc, d]");
    ember_test::expect_eq(m_ids[0], uint32_t('a'), "merges[0] == 'a'");
    ember_test::expect_eq(m_ids[1], 257u, "merges[1] == 'bc'");
    ember_test::expect_eq(m_ids[2], uint32_t('d'), "merges[2] == 'd'");
    ember_test::expect_eq(t_ids.size(), 2u, "tiktoken 'abcd' -> [ab, cd]");
    ember_test::expect_eq(t_ids[0], 256u, "tiktoken[0] == 'ab'");
    ember_test::expect_eq(t_ids[1], 258u, "tiktoken[1] == 'cd'");
    ember_test::expect_true(q4_ovr.encode("abcd", false) == t_ids, "override Qwen4 matches");
    ember_test::expect_true(fl_ovr.encode("abcd", false) == m_ids, "override FlashNext matches");

    // 1b. Concat-rank merges two sub-tokens whose pair is absent from merges table
    auto m_efghy = fl_auto.encode("efghy", false);
    auto t_efghy = q4_auto.encode("efghy", false);
    ember_test::expect_eq(m_efghy.size(), 3u, "merges 'efghy' -> [ef, gh, y]");
    ember_test::expect_eq(t_efghy.size(), 2u, "tiktoken 'efghy' -> [efgh, y]");
    ember_test::expect_eq(t_efghy[0], 263u, "tiktoken 'efghy'[0] == 'efgh'");
    ember_test::expect_eq(t_efghy[1], uint32_t('y'), "tiktoken 'efghy'[1] == 'y'");

    // 2. Whole-chunk shortcut on non-merge token "abcdx"
    auto m_wc = fl_auto.encode("abcdx", false);
    auto t_wc = q4_auto.encode("abcdx", false);
    ember_test::expect_true(m_wc.size() > 1u, "merges does not shortcut 'abcdx'");
    ember_test::expect_eq(t_wc.size(), 1u, "tiktoken shortcuts whole chunk 'abcdx'");
    ember_test::expect_eq(t_wc[0], 259u, "tiktoken whole-chunk id 259");

    // 3. Long pretoken (> 64 bytes -> heap path) with concat-rank BPE on 70 'a's
    // "aaa" has id 260, not in merges, so no 3-byte merge happens until 'a'+'a' -> wait:
    // here "aaa" cannot form from single bytes without "aa" in vocab; verify it stays lossless and valid.
    std::string long70(70, 'a');
    auto t_long = q4_auto.encode(long70, false);
    ember_test::expect_eq(t_long.size(), 70u, "70 'a's lossless");
    ember_test::expect_eq_str(q4_auto.decode(t_long), long70, "70 'a's roundtrip");

    // 4. NFC vs no-NFC
    const std::string nfd = "Cafe\u0301";
    const std::string nfc = "Caf\u00e9";
    ember_test::expect_eq_str(fl_auto.decode(fl_auto.encode(nfd, false)), nfc, "FlashNext normalizes to NFC");
    ember_test::expect_eq_str(q4_auto.decode(q4_auto.encode(nfd, false)), nfd, "Qwen4 preserves NFD");
    ember_test::expect_eq(fl_auto.pre_tokenize(nfd).back().size(), nfc.size(), "Flash pre_tokenize NFC");
    ember_test::expect_eq(q4_auto.pre_tokenize(nfd).back().size(), nfd.size(), "Qwen4 pre_tokenize no NFC");
}

size_t verify_oracle_suite(const char* label,
                           const ember::Tokenizer& tok,
                           const std::vector<VectorCase>& cases,
                           std::string& corpus_text_out,
                           size_t& corpus_tokens_out) {
    size_t total_mismatches = 0;
    for (const auto& c : cases) {
        std::vector<uint32_t> got_plain = tok.encode(c.text, false);
        size_t case_mm_plain = 0;
        if (got_plain != c.ids_plain) {
            size_t min_len = std::min(got_plain.size(), c.ids_plain.size());
            size_t first_diff = min_len;
            for (size_t i = 0; i < min_len; ++i) {
                if (got_plain[i] != c.ids_plain[i]) {
                    first_diff = i;
                    break;
                }
            }
            std::fprintf(stderr,
                         "[%s] MISMATCH plain [%s]: got_len=%zu exp_len=%zu first_diff=%zu (got=%u exp=%u)\n",
                         label, c.name.c_str(), got_plain.size(), c.ids_plain.size(), first_diff,
                         first_diff < got_plain.size() ? got_plain[first_diff] : 0u,
                         first_diff < c.ids_plain.size() ? c.ids_plain[first_diff] : 0u);
            ++case_mm_plain;
            ++total_mismatches;
        }
        ember_test::expect_eq(case_mm_plain, 0u, (std::string(label) + " " + c.name + " plain").c_str());

        std::vector<uint32_t> got_spec = tok.encode(c.text, true);
        size_t case_mm_spec = 0;
        if (got_spec != c.ids_special) {
            size_t min_len = std::min(got_spec.size(), c.ids_special.size());
            size_t first_diff = min_len;
            for (size_t i = 0; i < min_len; ++i) {
                if (got_spec[i] != c.ids_special[i]) {
                    first_diff = i;
                    break;
                }
            }
            std::fprintf(stderr,
                         "[%s] MISMATCH special [%s]: got_len=%zu exp_len=%zu first_diff=%zu (got=%u exp=%u)\n",
                         label, c.name.c_str(), got_spec.size(), c.ids_special.size(), first_diff,
                         first_diff < got_spec.size() ? got_spec[first_diff] : 0u,
                         first_diff < c.ids_special.size() ? c.ids_special[first_diff] : 0u);
            ++case_mm_spec;
            ++total_mismatches;
        }
        ember_test::expect_eq(case_mm_spec, 0u, (std::string(label) + " " + c.name + " special").c_str());

        ember_test::expect_eq_str(tok.decode(got_plain), c.expected_decoded,
                                  (std::string(label) + " " + c.name + " decode(plain)").c_str());
        ember_test::expect_eq_str(tok.decode(got_spec), c.expected_decoded,
                                  (std::string(label) + " " + c.name + " decode(special)").c_str());

        if (c.name != "corpus_50k") {
            ember::Tokenizer::StreamDecoder sd(&tok);
            std::string streamed;
            for (uint32_t id : got_plain) {
                std::string chunk = sd.feed(id);
                if (!is_valid_utf8(chunk)) {
                    ember_test::fail(std::string(label) + " " + c.name + ": StreamDecoder partial UTF-8");
                    break;
                }
                streamed += chunk;
            }
            streamed += sd.finish();
            ember_test::expect_eq_str(streamed, c.expected_decoded,
                                      (std::string(label) + " " + c.name + " stream decode").c_str());
        } else {
            corpus_text_out = c.text;
            corpus_tokens_out = c.ids_plain.size();
        }
    }
    return total_mismatches;
}

void bench_preset(const char* label, const ember::Tokenizer& tok, const std::string& corpus_text) {
    volatile size_t sink = tok.encode(corpus_text, false).size();
    (void)sink;

    constexpr int kRuns = 5;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < kRuns; ++r) {
        auto ids = tok.encode(corpus_text, false);
        sink += ids.size();
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count() / kRuns;
    double mb_s = (double(corpus_text.size()) / (1024.0 * 1024.0)) / sec;

    auto t2 = std::chrono::steady_clock::now();
    for (int r = 0; r < kRuns; ++r) {
        auto ids = tok.encode(corpus_text, true);
        sink += ids.size();
    }
    auto t3 = std::chrono::steady_clock::now();
    double sec_sp = std::chrono::duration<double>(t3 - t2).count() / kRuns;
    double mb_s_sp = (double(corpus_text.size()) / (1024.0 * 1024.0)) / sec_sp;

    std::printf("  [%s] encode(parse_special=false): %.2f MB/s (%.2f ms)\n", label, mb_s, sec * 1000.0);
    std::printf("  [%s] encode(parse_special=true):  %.2f MB/s (%.2f ms)\n", label, mb_s_sp, sec_sp * 1000.0);
    ember_test::expect_true(mb_s >= 5.0, (std::string(label) + " encode(false) >= 5.0 MB/s").c_str());
    ember_test::expect_true(mb_s_sp >= 5.0, (std::string(label) + " encode(true) >= 5.0 MB/s").c_str());
}

EMBER_TEST(oracle_parity_and_throughput) {
    namespace fs = std::filesystem;
    const char* env_path = env_gguf_path();
    const std::string fallback_path = vec_dir() + "/test_tok_qwen.gguf";
    const std::string path = (env_path && *env_path) ? std::string(env_path) : fallback_path;
    const std::string fvec = vec_dir() + "/tokenizer_vectors.bin";
    const std::string qvec = vec_dir() + "/tokenizer_vectors_qwen4.bin";
    if (!fs::exists(path) || !fs::exists(fvec) || !fs::exists(qvec)) {
        std::printf("  [skip] tokenizer oracle vectors absent (configure -DEMBER_HF_DIR=... to generate)\n");
        return;
    }

    const auto cases_flash = load_vectors(fvec);
    const auto cases_qwen4 = load_vectors(qvec);

    ember::GgufFile gguf = ember::GgufFile::open(path);
    ember::Tokenizer tok_flash = ember::Tokenizer::from_gguf(gguf, ember::TokenizerOptions::FlashNext());
    ember::Tokenizer tok_qwen4 = ember::Tokenizer::from_gguf(gguf, ember::TokenizerOptions::Qwen4());
    ember_test::expect_true(tok_flash.options() == ember::TokenizerOptions::FlashNext(), "FlashNext preset");
    ember_test::expect_true(tok_qwen4.options() == ember::TokenizerOptions::Qwen4(), "Qwen4 preset");

    // Verify README-tokenizer.md reference tokenization for "... lists. <think>"
    {
        const std::string prompt = "Write a Python function to merge two sorted linked lists. <think>";
        auto plain = tok_qwen4.encode(prompt, false);
        ember_test::expect_true(plain.size() >= 4, "readme prompt plain len");
        // [..., 13 '.', 361 ' <', 26003 'think', 29 '>']
        ember_test::expect_eq(plain[plain.size() - 4], 13u, "readme '.' id");
        ember_test::expect_eq(plain[plain.size() - 3], 361u, "readme ' <' id");
        ember_test::expect_eq(plain[plain.size() - 2], 26003u, "readme 'think' id");
        ember_test::expect_eq(plain[plain.size() - 1], 29u, "readme '>' id");
        // With FlashNext + parse_special=false, same words but compat parse_special=true would split <think>.
        auto spec = tok_qwen4.encode(prompt, true);
        ember_test::expect_eq(spec.back(), 248068u, "readme <think> as special id 248068");
    }

    for (const auto& c : cases_flash) {
        ember_test::expect_eq_str(ember::Tokenizer::normalize(c.text), c.expected_decoded,
                                  (c.name + ": NFC match").c_str());
    }

    std::string corpus_flash, corpus_qwen4;
    size_t corpus_tokens_flash = 0, corpus_tokens_qwen4 = 0;
    size_t mm_flash = verify_oracle_suite("FlashNext", tok_flash, cases_flash, corpus_flash, corpus_tokens_flash);
    size_t mm_qwen4 = verify_oracle_suite("Qwen4", tok_qwen4, cases_qwen4, corpus_qwen4, corpus_tokens_qwen4);

    ember_test::expect_eq(mm_flash, 0u, "FlashNext total oracle mismatches");
    ember_test::expect_eq(mm_qwen4, 0u, "Qwen4 total oracle mismatches");
    ember_test::expect_true(corpus_tokens_flash >= 50000, "FlashNext corpus >= 50k tokens");
    ember_test::expect_true(corpus_tokens_qwen4 >= 50000, "Qwen4 corpus >= 50k tokens");

    std::printf("  corpus: %zu bytes, flash_tokens=%zu (mm=%zu), qwen4_tokens=%zu (mm=%zu)\n",
                corpus_qwen4.size(), corpus_tokens_flash, mm_flash, corpus_tokens_qwen4, mm_qwen4);
    bench_preset("FlashNext", tok_flash, corpus_flash);
    bench_preset("Qwen4", tok_qwen4, corpus_qwen4);
}

std::string b64_encode_bytes(std::string_view in) {
    static const char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((in.size() + 2) / 3) * 4);
    size_t i = 0;
    while (i + 3 <= in.size()) {
        const uint32_t v = (uint32_t(uint8_t(in[i])) << 16) |
                           (uint32_t(uint8_t(in[i + 1])) << 8) |
                           uint32_t(uint8_t(in[i + 2]));
        out.push_back(kB64[(v >> 18) & 63]);
        out.push_back(kB64[(v >> 12) & 63]);
        out.push_back(kB64[(v >> 6) & 63]);
        out.push_back(kB64[v & 63]);
        i += 3;
    }
    const size_t rem = in.size() - i;
    if (rem == 1) {
        const uint32_t v = uint32_t(uint8_t(in[i])) << 16;
        out.push_back(kB64[(v >> 18) & 63]);
        out.push_back(kB64[(v >> 12) & 63]);
        out.push_back('=');
        out.push_back('=');
    } else if (rem == 2) {
        const uint32_t v = (uint32_t(uint8_t(in[i])) << 16) | (uint32_t(uint8_t(in[i + 1])) << 8);
        out.push_back(kB64[(v >> 18) & 63]);
        out.push_back(kB64[(v >> 12) & 63]);
        out.push_back(kB64[(v >> 6) & 63]);
        out.push_back('=');
    }
    return out;
}

void write_text_file(const std::filesystem::path& p, const std::string& content) {
    std::ofstream out(p, std::ios::binary);
    ember_test::expect_true(bool(out), "open output text file");
    out.write(content.data(), std::streamsize(content.size()));
    ember_test::expect_true(bool(out), "write output text file");
}

EMBER_TEST(hf_dir_tiktoken_and_tokenizer_json) {
    namespace fs = std::filesystem;
    namespace mj = ember::mjson;
    const fs::path root = fs::temp_directory_path() / "ember_test_hf_tok_synth";
    fs::remove_all(root);
    const fs::path dir_tik = root / "qwen4_tiktoken_only";
    const fs::path dir_tj = root / "qwen4_tokjson_only";
    const fs::path dir_fl = root / "flash_tokjson";
    fs::create_directories(dir_tik);
    fs::create_directories(dir_tj);
    fs::create_directories(dir_fl);

    // Build 256 byte tokens + multi-byte tokens matching the adversarial suite ("ab"=256, "bc"=257, "cd"=258,
    // "abcdx"=259, "<|endoftext|>"=260, "<|im_start|>"=261, "<|im_end|>"=262, "<think>"=263).
    std::string tik_lines;
    mj::Value vocab = mj::make_object();
    for (uint32_t b = 0; b < 256; ++b) {
        std::string raw(1, char(b));
        tik_lines += b64_encode_bytes(raw) + " " + std::to_string(b) + "\n";
    }
    // We load GPT-2 escaped keys from a tiny reference gguf so both formats share identical vocab strings.
    const fs::path synth_gguf = root / "synth.gguf";
    {
        write_synth_gguf(synth_gguf.string(), "Qwen4-35B-A3B",
                         {"ab", "bc", "cd", "abcdx", "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>"},
                         {ember::TokenType::Normal, ember::TokenType::Normal, ember::TokenType::Normal,
                          ember::TokenType::Normal, ember::TokenType::Control, ember::TokenType::Control,
                          ember::TokenType::Control, ember::TokenType::Control},
                         {"b c", "a b", "c d"});
    }
    ember::Tokenizer ref_q4 = ember::Tokenizer::load(synth_gguf.string(), ember::TokenizerOptions::Qwen4());
    ember::Tokenizer ref_fl = ember::Tokenizer::load(synth_gguf.string(), ember::TokenizerOptions::FlashNext());
    for (uint32_t id = 256; id < 260; ++id) {
        tik_lines += b64_encode_bytes(ref_q4.decode({id})) + " " + std::to_string(id) + "\n";
    }
    for (uint32_t id = 0; id < 260; ++id) {
        mj::set(vocab, ref_q4.token_text(id), mj::make_int(int64_t(id)));
    }

    mj::Value atd = mj::make_object();
    mj::Value at_arr = mj::make_array();
    for (uint32_t id = 260; id < 264; ++id) {
        mj::Value item = mj::make_object();
        mj::set(item, "content", mj::make_string(ref_q4.token_text(id)));
        mj::set(item, "special", mj::make_bool(true));
        mj::set(atd, std::to_string(id), item);

        mj::Value item2 = mj::make_object();
        mj::set(item2, "id", mj::make_int(int64_t(id)));
        mj::set(item2, "content", mj::make_string(ref_q4.token_text(id)));
        mj::set(item2, "special", mj::make_bool(true));
        at_arr.arr.push_back(std::move(item2));
    }

    mj::Value tc = mj::make_object();
    mj::set(tc, "add_bos_token", mj::make_bool(false));
    mj::set(tc, "added_tokens_decoder", atd);
    mj::set(tc, "eos_token", mj::make_string("<|im_end|>"));
    mj::set(tc, "pad_token", mj::make_string("<|endoftext|>"));
    mj::set(tc, "bos_token", mj::make_null());
    const std::string tc_str = mj::canonical(tc);

    write_text_file(dir_tik / "tiktoken.model", tik_lines);
    write_text_file(dir_tik / "tokenizer_config.json", tc_str);

    // Modern tokenizer.json with array-form merges and chat_template.jinja for Qwen4 vs FlashNext.
    mj::Value merges_arr = mj::make_array();
    for (const auto& pair : std::vector<std::pair<const char*, const char*>>{{"b", "c"}, {"a", "b"}, {"c", "d"}}) {
        mj::Value pr = mj::make_array();
        pr.arr.push_back(mj::make_string(pair.first));
        pr.arr.push_back(mj::make_string(pair.second));
        merges_arr.arr.push_back(std::move(pr));
    }
    mj::Value model_obj = mj::make_object();
    mj::set(model_obj, "type", mj::make_string("BPE"));
    mj::set(model_obj, "vocab", vocab);
    mj::set(model_obj, "merges", merges_arr);

    mj::Value tj_q4 = mj::make_object();
    mj::set(tj_q4, "added_tokens", at_arr);
    mj::set(tj_q4, "normalizer", mj::make_null());
    mj::set(tj_q4, "model", model_obj);

    mj::Value norm_nfc = mj::make_object();
    mj::set(norm_nfc, "type", mj::make_string("NFC"));
    mj::Value tj_fl = tj_q4;
    mj::set(tj_fl, "normalizer", norm_nfc);

    write_text_file(dir_tj / "tokenizer.json", mj::canonical(tj_q4));
    write_text_file(dir_tj / "tokenizer_config.json", tc_str);
    write_text_file(dir_tj / "chat_template.jinja", "Supported efforts are xhigh, high, low and off");

    write_text_file(dir_fl / "tokenizer.json", mj::canonical(tj_fl));
    write_text_file(dir_fl / "tokenizer_config.json", tc_str);
    write_text_file(dir_fl / "chat_template.jinja", "<IMPORTANT> effort == 'medium'");

    ember::Tokenizer h_tik = ember::Tokenizer::from_hf_dir(dir_tik.string());
    ember::Tokenizer h_tj = ember::Tokenizer::from_hf_dir(dir_tj.string());
    ember::Tokenizer h_fl = ember::Tokenizer::from_hf_dir(dir_fl.string());

    ember_test::expect_true(h_tik.options() == ember::TokenizerOptions::Qwen4(), "tiktoken auto -> Qwen4");
    ember_test::expect_true(h_tj.options() == ember::TokenizerOptions::Qwen4(), "tokjson Qwen4 auto -> Qwen4");
    ember_test::expect_true(h_fl.options() == ember::TokenizerOptions::FlashNext(), "tokjson Flash auto -> FlashNext");

    ember_test::expect_true(h_tik.has_eos() && h_tik.eos_id() == 262u, "eos_id == 262");
    ember_test::expect_true(h_tik.has_pad() && h_tik.pad_id() == 260u, "pad_id == 260");
    ember_test::expect_true(!h_tik.has_bos(), "no bos");
    ember_test::expect_true(!h_tik.add_bos(), "add_bos false");

    const std::string sample = "<|im_start|>abcd abcdx Cafe\u0301 <think><|im_end|>";
    for (bool sp : {false, true}) {
        ember_test::expect_true(h_tik.encode(sample, sp) == ref_q4.encode(sample, sp), "tiktoken encode parity");
        ember_test::expect_true(h_tj.encode(sample, sp) == ref_q4.encode(sample, sp), "tokjson Q4 encode parity");
        ember_test::expect_true(h_fl.encode(sample, sp) == ref_fl.encode(sample, sp), "tokjson Flash encode parity");
        ember_test::expect_eq_str(h_tik.decode(h_tik.encode(sample, sp)), ref_q4.decode(ref_q4.encode(sample, sp)),
                                  "tiktoken decode parity");
    }

    fs::remove_all(root);
}

EMBER_TEST(hf_dir_real_qwen4_parity) {
    namespace fs = std::filesystem;
    namespace mj = ember::mjson;
    const char* q4_env = std::getenv("EMBER_TEST_QWEN4_GGUF");
    std::string gguf_path;
    if (q4_env && *q4_env && fs::exists(q4_env)) {
        gguf_path = q4_env;
    } else if (const char* ep = env_gguf_path(); ep && fs::exists(ep)) {
        gguf_path = ep;
    } else if (fs::exists(vec_dir() + "/test_tok_qwen.gguf")) {
        gguf_path = vec_dir() + "/test_tok_qwen.gguf";
    } else {
        std::printf("  [skip] no Qwen4 GGUF present for HF dir parity check\n");
        return;
    }

    ember::GgufFile gguf = ember::GgufFile::open(gguf_path);
    ember::Tokenizer ref = ember::Tokenizer::from_gguf(gguf, ember::TokenizerOptions::Qwen4());
    const auto* toks = gguf.get_array("tokenizer.ggml.tokens");
    const auto* tys = gguf.get_array("tokenizer.ggml.token_type");
    const auto* merges = gguf.get_array("tokenizer.ggml.merges");
    ember_test::expect_true(toks != nullptr && tys != nullptr, "gguf tokenizer arrays present");

    const fs::path root = fs::temp_directory_path() / "ember_test_hf_real_qwen4";
    fs::remove_all(root);
    const fs::path dir_tik = root / "morrowmake_layout";
    const fs::path dir_tj = root / "aktor_layout";
    fs::create_directories(dir_tik);
    fs::create_directories(dir_tj);

    // Export tiktoken.model + tokenizer_config.json (Morrowmake layout: NO tokenizer.json)
    // and tokenizer.json + tiktoken.model + tokenizer_config.json + chat_template.jinja (aktor-lab layout).
    std::string tik_lines;
    tik_lines.reserve(toks->size() * 24);
    mj::Value atd = mj::make_object();
    mj::Value vocab = mj::make_object();
    mj::Value at_arr = mj::make_array();
    for (size_t i = 0; i < toks->size(); ++i) {
        const int64_t ty = (*tys)[i].as_i64("token_type");
        const std::string& tok_s = (*toks)[i].s;
        if (ty == int64_t(ember::TokenType::Normal)) {
            tik_lines += b64_encode_bytes(ref.decode({uint32_t(i)})) + " " + std::to_string(i) + "\n";
            mj::set(vocab, tok_s, mj::make_int(int64_t(i)));
        } else if (ty == int64_t(ember::TokenType::Control) || ty == int64_t(ember::TokenType::UserDefined)) {
            const bool is_sp = (ty == int64_t(ember::TokenType::Control));
            mj::Value d = mj::make_object();
            mj::set(d, "content", mj::make_string(tok_s));
            mj::set(d, "special", mj::make_bool(is_sp));
            mj::set(atd, std::to_string(i), d);

            mj::Value a = mj::make_object();
            mj::set(a, "id", mj::make_int(int64_t(i)));
            mj::set(a, "content", mj::make_string(tok_s));
            mj::set(a, "special", mj::make_bool(is_sp));
            at_arr.arr.push_back(std::move(a));
        }
    }

    mj::Value tc = mj::make_object();
    mj::set(tc, "add_bos_token", mj::make_bool(ref.add_bos()));
    mj::set(tc, "added_tokens_decoder", atd);
    if (ref.has_eos()) mj::set(tc, "eos_token", mj::make_string(ref.token_text(ref.eos_id())));
    if (ref.has_pad()) mj::set(tc, "pad_token", mj::make_string(ref.token_text(ref.pad_id())));
    if (ref.has_bos()) mj::set(tc, "bos_token", mj::make_string(ref.token_text(ref.bos_id())));
    const std::string tc_str = mj::canonical(tc);

    write_text_file(dir_tik / "tiktoken.model", tik_lines);
    write_text_file(dir_tik / "tokenizer_config.json", tc_str);

    mj::Value merges_arr = mj::make_array();
    if (merges) {
        merges_arr.arr.reserve(merges->size());
        for (const auto& mv : *merges) merges_arr.arr.push_back(mj::make_string(mv.s));
    }
    mj::Value model_obj = mj::make_object();
    mj::set(model_obj, "type", mj::make_string("BPE"));
    mj::set(model_obj, "vocab", std::move(vocab));
    mj::set(model_obj, "merges", std::move(merges_arr));
    mj::Value tj = mj::make_object();
    mj::set(tj, "added_tokens", std::move(at_arr));
    mj::set(tj, "normalizer", mj::make_null());
    mj::set(tj, "model", std::move(model_obj));

    write_text_file(dir_tj / "tokenizer.json", mj::canonical(tj));
    write_text_file(dir_tj / "tokenizer_config.json", tc_str);
    write_text_file(dir_tj / "chat_template.jinja", "Supported efforts are xhigh, high, low and off");

    ember::Tokenizer h_tik = ember::Tokenizer::from_hf_dir(dir_tik.string());
    ember::Tokenizer h_tj = ember::Tokenizer::from_hf_dir(dir_tj.string());
    ember_test::expect_true(h_tik.options() == ember::TokenizerOptions::Qwen4(), "real dir_tik Qwen4 preset");
    ember_test::expect_true(h_tj.options() == ember::TokenizerOptions::Qwen4(), "real dir_tj Qwen4 preset");
    ember_test::expect_eq(h_tik.has_eos(), ref.has_eos(), "real has_eos");
    if (ref.has_eos()) ember_test::expect_eq(h_tik.eos_id(), ref.eos_id(), "real eos_id");
    ember_test::expect_eq(h_tik.has_pad(), ref.has_pad(), "real has_pad");
    if (ref.has_pad()) ember_test::expect_eq(h_tik.pad_id(), ref.pad_id(), "real pad_id");

    const std::vector<std::string> prompts = {
        "Hello world! The quick brown fox jumps over 12345 lazy dogs.",
        "def quicksort(xs):\n    return xs if len(xs) <= 1 else quicksort([x for x in xs[1:] if x < xs[0]]) + [xs[0]]\n",
        "$$\\int_{-\\infty}^{\\infty} e^{-x^2}\\,dx = \\sqrt{\\pi} \\approx 1.77245385$$",
        "日本語・中文・한국어・العربية・🚀✨ Cafe\u0301!",
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nWrite C++20 code.<|im_end|>\n<|im_start|>assistant\n<think>\nLet's think.</think>\nAnswer.<|im_end|>",
    };
    for (const auto& p : prompts) {
        for (bool sp : {false, true}) {
            const auto e_ref = ref.encode(p, sp);
            const auto e_tik = h_tik.encode(p, sp);
            const auto e_tj = h_tj.encode(p, sp);
            ember_test::expect_true(e_tik == e_ref, "real tiktoken encode parity");
            ember_test::expect_true(e_tj == e_ref, "real tokenizer.json encode parity");
            ember_test::expect_eq_str(h_tik.decode(e_tik), ref.decode(e_ref), "real tiktoken decode parity");
            ember_test::expect_eq_str(h_tj.decode(e_tj), ref.decode(e_ref), "real tokenizer.json decode parity");
        }
    }
    std::printf("  real Qwen4 HF dir parity verified on %s (%zu vocab entries)\n",
                gguf_path.c_str(), ref.n_vocab());
    fs::remove_all(root);
}

} // namespace

int main() {
    return ember_test::run_all();
}
