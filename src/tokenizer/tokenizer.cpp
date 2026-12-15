#include "ember/tokenizer.h"
#include "ember/chat.h"
#include "ember/mini_json.h"

#include "third_party/llama_unicode/unicode.h"
#include "unicode_nfc.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

namespace ember {

namespace {

// The HF Qwen3.5/Flash-Next pre-tokenizer regex, in the non-capturing form
// the vendored llama.cpp splitter dispatches to its specialised routine.
const char* kQwen35Regex =
    "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|"
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|"
    "\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

// GPT-2 byte <-> unicode mapping (the ByteLevel pre-tokenizer).
struct ByteMap {
    uint32_t cp[256];
    int16_t byte[0x150]; // cp -> byte, -1 = unused (all mapped cp < 0x150)

    ByteMap() {
        bool used[256] = {false};
        int n = 0;
        auto add = [&](int b) {
            cp[b] = uint32_t(b);
            used[b] = true;
        };
        for (int b = int('!'); b <= int('~'); ++b) add(b);
        for (int b = int(0xA1); b <= int(0xAC); ++b) add(b);
        for (int b = int(0xAE); b <= int(0xFF); ++b) add(b);
        for (int b = 0; b < 256; ++b) {
            if (!used[b]) {
                cp[b] = uint32_t(256 + n);
                ++n;
            }
        }
        std::fill(std::begin(byte), std::end(byte), int16_t(-1));
        for (int b = 0; b < 256; ++b) byte[cp[b]] = int16_t(b);
    }
};

const ByteMap& byte_map() {
    static const ByteMap m;
    return m;
}

inline uint64_t hash64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

struct MergeTable {
    struct Slot {
        uint64_t key = UINT64_MAX;
        uint32_t rank = 0;
        uint32_t merged_id = 0;
    };
    std::vector<Slot> slots;
    size_t mask = 0;

    void init(size_t expected_entries) {
        size_t cap = 1024;
        while (cap < expected_entries * 3) cap <<= 1;
        slots.assign(cap, Slot{});
        mask = cap - 1;
    }

    void insert(uint64_t key, uint32_t rank, uint32_t merged_id) {
        size_t idx = size_t(hash64(key)) & mask;
        while (slots[idx].key != UINT64_MAX) {
            if (slots[idx].key == key) return;
            idx = (idx + 1) & mask;
        }
        slots[idx] = {key, rank, merged_id};
    }

    inline bool find(uint64_t key, uint32_t& rank, uint32_t& merged_id) const {
        size_t idx = size_t(hash64(key)) & mask;
        for (;;) {
            const Slot& s = slots[idx];
            if (s.key == key) {
                rank = s.rank;
                merged_id = s.merged_id;
                return true;
            }
            if (s.key == UINT64_MAX) return false;
            idx = (idx + 1) & mask;
        }
    }
};

// Raw-byte -> token id (rank) table for tiktoken BPE semantics.
struct ByteRankTable {
    struct Slot {
        uint64_t hash = 0;
        uint32_t off = 0;
        uint32_t len = 0; // 0 = empty slot
        uint32_t id = 0;
    };
    std::string arena;
    std::vector<Slot> slots;
    size_t mask = 0;

    static inline uint64_t hash_sv(std::string_view sv) {
        uint64_t h = 14695981039346656037ULL;
        for (unsigned char c : sv) {
            h ^= c;
            h *= 1099511628211ULL;
        }
        return hash64(h);
    }

    void init(size_t expected_entries, size_t expected_bytes) {
        size_t cap = 1024;
        while (cap < expected_entries * 3) cap <<= 1;
        slots.assign(cap, Slot{});
        mask = cap - 1;
        arena.clear();
        arena.reserve(expected_bytes);
    }

    void insert(std::string_view bytes, uint32_t id) {
        if (bytes.empty()) return;
        const uint64_t h = hash_sv(bytes);
        size_t idx = size_t(h) & mask;
        while (slots[idx].len != 0) {
            if (slots[idx].hash == h && slots[idx].len == bytes.size() &&
                std::memcmp(arena.data() + slots[idx].off, bytes.data(), bytes.size()) == 0) {
                return;
            }
            idx = (idx + 1) & mask;
        }
        const uint32_t off = uint32_t(arena.size());
        arena.append(bytes.data(), bytes.size());
        slots[idx] = {h, off, uint32_t(bytes.size()), id};
    }

    inline bool find(std::string_view bytes, uint32_t& id) const {
        if (bytes.empty() || slots.empty()) return false;
        const uint64_t h = hash_sv(bytes);
        size_t idx = size_t(h) & mask;
        for (;;) {
            const Slot& s = slots[idx];
            if (s.len == 0) return false;
            if (s.hash == h && s.len == bytes.size() &&
                std::memcmp(arena.data() + s.off, bytes.data(), bytes.size()) == 0) {
                id = s.id;
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }
};

struct AddedTrieNode {
    int32_t tok_id = -1;
    uint32_t tok_len = 0;
    std::vector<std::pair<uint8_t, uint32_t>> children;
};

} // namespace

struct Tokenizer::Impl {
    TokenizerOptions opts;

    std::vector<std::string> tokens;
    std::vector<int32_t> types;
    std::unordered_map<std::string, uint32_t> vocab;
    std::vector<AddedToken> added;

    MergeTable merges;
    ByteRankTable byte_ranks;
    std::vector<AddedTrieNode> added_trie;
    uint8_t added_start[256] = {0};

    uint32_t byte_sym[256] = {0};

    std::string model, pre;
    bool has_bos_ = false, has_eos_ = false, has_pad_ = false;
    uint32_t bos_id_ = 0, eos_id_ = 0, pad_id_ = 0;
    bool add_bos_ = false;

    void build();
    void bpe_pretoken_merges(std::string_view pretoken, std::vector<uint32_t>& out) const;
    void bpe_pretoken_tiktoken(std::string_view pretoken, std::vector<uint32_t>& out) const;
    void encode_plain(const std::string& text, std::vector<uint32_t>& out) const;
};

namespace {

uint32_t optional_u32(const GgufFile& g, const char* key, bool* found) {
    bool f = false;
    uint64_t v = g.get_u64(key, &f);
    *found = f;
    return uint32_t(v);
}

} // namespace

void Tokenizer::Impl::build() {
    const ByteMap& bm = byte_map();
    for (int b = 0; b < 256; ++b) {
        std::string s = unicode_cpt_to_utf8(bm.cp[b]);
        auto it = vocab.find(s);
        if (it == vocab.end()) {
            throw std::runtime_error("tokenizer: vocab is missing byte token for byte " +
                                     std::to_string(b));
        }
        byte_sym[b] = it->second;
    }

    if (opts.bpe_mode == BpeMode::Tiktoken) {
        size_t total_bytes = 0;
        size_t normal_count = 0;
        for (size_t i = 0; i < tokens.size(); ++i) {
            int32_t t = types.empty() ? int32_t(TokenType::Normal) : types[i];
            if (t == int32_t(TokenType::Normal)) {
                total_bytes += tokens[i].size();
                ++normal_count;
            }
        }
        byte_ranks.init(normal_count, total_bytes);
        std::string raw;
        raw.reserve(128);
        for (size_t i = 0; i < tokens.size(); ++i) {
            int32_t t = types.empty() ? int32_t(TokenType::Normal) : types[i];
            if (t != int32_t(TokenType::Normal)) continue;
            raw.clear();
            const std::string& s = tokens[i];
            for (uint32_t cp : unicode_cpts_from_utf8(s)) {
                if (cp < 0x150 && bm.byte[cp] >= 0) {
                    raw.push_back(char(bm.byte[cp]));
                } else {
                    raw += unicode_cpt_to_utf8(cp);
                }
            }
            byte_ranks.insert(raw, uint32_t(i));
        }
    }

    // special / added tokens: CONTROL and USER_DEFINED are text-matchable.
    for (size_t i = 0; i < tokens.size(); ++i) {
        int32_t t = types.empty() ? int32_t(TokenType::Normal) : types[i];
        if (t == int32_t(TokenType::Control) || t == int32_t(TokenType::UserDefined)) {
            added.push_back({tokens[i], uint32_t(i), TokenType(t)});
        }
    }
    std::sort(added.begin(), added.end(), [](const AddedToken& a, const AddedToken& b) {
        if (a.text.size() != b.text.size()) return a.text.size() > b.text.size();
        return a.id < b.id;
    });

    // Build trie for O(N) leftmost-longest added-token scanning.
    added_trie.clear();
    added_trie.emplace_back();
    std::fill(std::begin(added_start), std::end(added_start), uint8_t(0));
    // Process in ascending id order so lowest id wins on identical strings.
    std::vector<const AddedToken*> by_id;
    by_id.reserve(added.size());
    for (const AddedToken& a : added) by_id.push_back(&a);
    std::sort(by_id.begin(), by_id.end(),
              [](const AddedToken* a, const AddedToken* b) { return a->id < b->id; });
    for (const AddedToken* a : by_id) {
        if (a->text.empty()) continue;
        added_start[uint8_t(a->text[0])] = 1;
        uint32_t node = 0;
        for (unsigned char ch : a->text) {
            uint32_t nxt = 0;
            for (const auto& kv : added_trie[node].children) {
                if (kv.first == ch) {
                    nxt = kv.second;
                    break;
                }
            }
            if (nxt == 0) {
                nxt = uint32_t(added_trie.size());
                added_trie[node].children.emplace_back(ch, nxt);
                added_trie.emplace_back();
            }
            node = nxt;
        }
        if (added_trie[node].tok_id < 0) {
            added_trie[node].tok_id = int32_t(a->id);
            added_trie[node].tok_len = uint32_t(a->text.size());
        }
    }
}

Tokenizer Tokenizer::load(const std::string& gguf_path) {
    GgufFile g = GgufFile::open(gguf_path);
    return from_gguf(g);
}

Tokenizer Tokenizer::load(const std::string& gguf_path, const TokenizerOptions& opts) {
    GgufFile g = GgufFile::open(gguf_path);
    return from_gguf(g, opts);
}

Tokenizer Tokenizer::from_gguf(const GgufFile& gguf) {
    const TokenizerOptions opts = (detect_chat_template(gguf) == ChatTemplate::Qwen4)
                                      ? TokenizerOptions::Qwen4()
                                      : TokenizerOptions::FlashNext();
    return from_gguf(gguf, opts);
}

Tokenizer Tokenizer::from_gguf(const GgufFile& gguf, const TokenizerOptions& opts) {
    Tokenizer t;
    auto& im = *t.impl_;
    im.opts = opts;
    im.model = gguf.get_string("tokenizer.ggml.model");
    bool has_pre = false;
    im.pre = gguf.get_string("tokenizer.ggml.pre", &has_pre);
    if (im.model != "gpt2") {
        throw std::runtime_error("tokenizer: unsupported tokenizer.ggml.model '" + im.model +
                                 "' (expected gpt2)");
    }
    if (!has_pre) im.pre = "qwen35";

    const std::vector<GgufValue>* toks = gguf.get_array("tokenizer.ggml.tokens");
    const std::vector<GgufValue>* tys = gguf.get_array("tokenizer.ggml.token_type");
    if (!toks) throw std::runtime_error("tokenizer: missing tokenizer.ggml.tokens");
    im.tokens.reserve(toks->size());
    for (const GgufValue& v : *toks) {
        if (v.type != GgufValueType::STRING) {
            throw std::runtime_error("tokenizer: non-string token entry");
        }
        im.tokens.push_back(v.s);
    }
    if (tys) {
        if (tys->size() != im.tokens.size()) {
            throw std::runtime_error("tokenizer: token_type array length mismatch");
        }
        im.types.reserve(tys->size());
        for (const GgufValue& v : *tys) im.types.push_back(int32_t(v.as_i64("token_type")));
    }
    im.vocab.reserve(im.tokens.size() * 2);
    for (size_t i = 0; i < im.tokens.size(); ++i) {
        im.vocab.emplace(im.tokens[i], uint32_t(i));
    }

    if (im.opts.bpe_mode == BpeMode::Merges) {
        const std::vector<GgufValue>* merges = gguf.get_array("tokenizer.ggml.merges");
        if (!merges) throw std::runtime_error("tokenizer: missing tokenizer.ggml.merges");
        im.merges.init(merges->size());
        for (size_t rank = 0; rank < merges->size(); ++rank) {
            const std::string& m = (*merges)[rank].s;
            size_t sp = m.find(' ');
            if (sp == std::string::npos) {
                throw std::runtime_error("tokenizer: malformed merge entry '" + m + "'");
            }
            std::string a = m.substr(0, sp);
            std::string b = m.substr(sp + 1);
            std::string c = a + b;
            auto ia = im.vocab.find(a);
            auto ib = im.vocab.find(b);
            auto ic = im.vocab.find(c);
            if (ia == im.vocab.end() || ib == im.vocab.end() || ic == im.vocab.end()) {
                // tokenizers ignores merges that do not resolve to vocabulary
                continue;
            }
            im.merges.insert((uint64_t(ia->second) << 32) | ib->second, uint32_t(rank), ic->second);
        }
    }

    im.has_bos_ = gguf.find("tokenizer.ggml.bos_token_id") != nullptr;
    im.has_eos_ = gguf.find("tokenizer.ggml.eos_token_id") != nullptr;
    im.has_pad_ = gguf.find("tokenizer.ggml.padding_token_id") != nullptr;
    if (im.has_bos_) im.bos_id_ = optional_u32(gguf, "tokenizer.ggml.bos_token_id", &im.has_bos_);
    if (im.has_eos_) im.eos_id_ = optional_u32(gguf, "tokenizer.ggml.eos_token_id", &im.has_eos_);
    if (im.has_pad_) im.pad_id_ = optional_u32(gguf, "tokenizer.ggml.padding_token_id", &im.has_pad_);
    bool has_add_bos = false;
    im.add_bos_ = gguf.get_bool("tokenizer.ggml.add_bos_token", &has_add_bos);

    im.build();
    return t;
}

namespace {

std::string read_file_str(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) throw std::runtime_error("tokenizer: cannot open '" + p.string() + "'");
    in.seekg(0, std::ios::end);
    const std::streamoff sz = in.tellg();
    if (sz < 0) throw std::runtime_error("tokenizer: cannot stat '" + p.string() + "'");
    in.seekg(0, std::ios::beg);
    std::string out(size_t(sz), '\0');
    if (sz > 0) in.read(out.data(), sz);
    out.resize(size_t(in.gcount()));
    return out;
}

std::string base64_decode_strict(std::string_view sv) {
    static const int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\r' || sv.back() == '\t')) {
        sv.remove_suffix(1);
    }
    if (sv.size() % 4 != 0) throw std::runtime_error("tokenizer: invalid base64 length in tiktoken.model");
    std::string out;
    out.reserve((sv.size() / 4) * 3);
    for (size_t i = 0; i < sv.size(); i += 4) {
        const unsigned char c0 = static_cast<unsigned char>(sv[i]);
        const unsigned char c1 = static_cast<unsigned char>(sv[i + 1]);
        const unsigned char c2 = static_cast<unsigned char>(sv[i + 2]);
        const unsigned char c3 = static_cast<unsigned char>(sv[i + 3]);
        const int v0 = kDec[c0];
        const int v1 = kDec[c1];
        if (v0 < 0 || v1 < 0) throw std::runtime_error("tokenizer: invalid base64 char in tiktoken.model");
        const uint32_t b01 = (uint32_t(v0) << 6) | uint32_t(v1);
        if (c2 == '=') {
            if (c3 != '=' || i + 4 != sv.size()) throw std::runtime_error("tokenizer: bad base64 padding");
            out.push_back(char(b01 >> 4));
        } else {
            const int v2 = kDec[c2];
            if (v2 < 0) throw std::runtime_error("tokenizer: invalid base64 char in tiktoken.model");
            const uint32_t b012 = (b01 << 6) | uint32_t(v2);
            if (c3 == '=') {
                if (i + 4 != sv.size()) throw std::runtime_error("tokenizer: bad base64 padding");
                out.push_back(char(b012 >> 10));
                out.push_back(char((b012 >> 2) & 0xFFu));
            } else {
                const int v3 = kDec[c3];
                if (v3 < 0) throw std::runtime_error("tokenizer: invalid base64 char in tiktoken.model");
                const uint32_t b0123 = (b012 << 6) | uint32_t(v3);
                out.push_back(char(b0123 >> 16));
                out.push_back(char((b0123 >> 8) & 0xFFu));
                out.push_back(char(b0123 & 0xFFu));
            }
        }
    }
    return out;
}

std::string raw_bytes_to_gpt2_token(std::string_view raw) {
    const ByteMap& bm = byte_map();
    std::string out;
    out.reserve(raw.size() * 2);
    for (unsigned char b : raw) {
        out += unicode_cpt_to_utf8(bm.cp[b]);
    }
    return out;
}

bool parse_uint32_str(const std::string& s, uint32_t* out) {
    if (s.empty()) return false;
    uint64_t acc = 0;
    for (unsigned char c : s) {
        if (c < '0' || c > '9') return false;
        acc = acc * 10u + uint64_t(c - '0');
        if (acc > UINT32_MAX) return false;
    }
    *out = uint32_t(acc);
    return true;
}

std::string extract_cfg_token_str(const mjson::Value* v) {
    if (!v || v->is_null()) return {};
    if (v->is_string()) return v->s;
    if (v->is_object()) {
        if (const mjson::Value* c = v->find("content")) {
            if (c->is_string()) return c->s;
        }
    }
    return {};
}

bool json_normalizer_is_nfc(const mjson::Value* norm) {
    if (!norm || norm->is_null()) return false;
    if (const mjson::Value* ty = norm->find("type")) {
        if (ty->is_string()) {
            if (ty->s == "NFC") return true;
            if (ty->s == "Sequence") {
                if (const mjson::Value* arr = norm->find("normalizers")) {
                    if (arr->is_array()) {
                        for (const auto& sub : arr->arr) {
                            if (json_normalizer_is_nfc(&sub)) return true;
                        }
                    }
                }
            }
        }
    }
    return false;
}

} // namespace

Tokenizer Tokenizer::from_hf_dir(const std::string& dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path base(dir);
    ChatTemplate ct = ChatTemplate::FlashNext;
    if (detect_chat_template_dir(dir, &ct)) {
        return from_hf_dir(dir, (ct == ChatTemplate::Qwen4)
                                    ? TokenizerOptions::Qwen4()
                                    : TokenizerOptions::FlashNext());
    }
    const bool has_tiktoken = fs::is_regular_file(base / "tiktoken.model", ec);
    const bool has_tokjson = fs::is_regular_file(base / "tokenizer.json", ec);
    if (has_tiktoken && !has_tokjson) {
        return from_hf_dir(dir, TokenizerOptions::Qwen4());
    }
    if (has_tokjson) {
        try {
            const mjson::Value tj = mjson::parse(read_file_str(base / "tokenizer.json"));
            if (json_normalizer_is_nfc(tj.find("normalizer"))) {
                return from_hf_dir(dir, TokenizerOptions::FlashNext());
            }
            const mjson::Value* m = tj.find("model");
            const mjson::Value* merges = m ? m->find("merges") : nullptr;
            if (!merges || !merges->is_array() || merges->arr.empty()) {
                return from_hf_dir(dir, TokenizerOptions::Qwen4());
            }
        } catch (...) {
        }
    }
    return from_hf_dir(dir, has_tiktoken ? TokenizerOptions::Qwen4() : TokenizerOptions::FlashNext());
}

Tokenizer Tokenizer::from_hf_dir(const std::string& dir, const TokenizerOptions& opts) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path base(dir);
    if (!fs::is_directory(base, ec)) {
        throw std::runtime_error("tokenizer: HF directory does not exist: '" + dir + "'");
    }

    const fs::path tik_path = base / "tiktoken.model";
    const fs::path tj_path = base / "tokenizer.json";
    const fs::path tc_path = base / "tokenizer_config.json";
    const fs::path cfg_path = base / "config.json";

    const bool has_tiktoken = fs::is_regular_file(tik_path, ec);
    const bool has_tokjson = fs::is_regular_file(tj_path, ec);
    const bool has_tokcfg = fs::is_regular_file(tc_path, ec);

    if (!has_tiktoken && !has_tokjson) {
        throw std::runtime_error("tokenizer: neither tiktoken.model nor tokenizer.json found in '" + dir + "'");
    }
    if (opts.bpe_mode == BpeMode::Merges && !has_tokjson) {
        throw std::runtime_error("tokenizer: tokenizer.json is required for BpeMode::Merges in '" + dir + "'");
    }

    Tokenizer t;
    auto& im = *t.impl_;
    im.opts = opts;
    im.model = "gpt2";
    im.pre = "qwen4";

    std::vector<uint8_t> seen;
    auto set_slot = [&](uint32_t id, std::string tok, TokenType ty) {
        if (id >= im.tokens.size()) {
            const size_t nsz = size_t(id) + 1;
            im.tokens.resize(nsz);
            im.types.resize(nsz, int32_t(TokenType::Unused));
            seen.resize(nsz, 0);
        }
        im.tokens[id] = std::move(tok);
        im.types[id] = int32_t(ty);
        seen[id] = 1;
    };

    mjson::Value tc_json;
    bool loaded_tc = false;
    if (has_tokcfg) {
        tc_json = mjson::parse(read_file_str(tc_path));
        if (!tc_json.is_object()) {
            throw std::runtime_error("tokenizer: tokenizer_config.json must be a JSON object");
        }
        loaded_tc = true;
    }

    mjson::Value tj_json;
    bool loaded_tj = false;
    auto ensure_tj = [&]() {
        if (!loaded_tj && has_tokjson) {
            tj_json = mjson::parse(read_file_str(tj_path));
            if (!tj_json.is_object()) {
                throw std::runtime_error("tokenizer: tokenizer.json must be a JSON object");
            }
            loaded_tj = true;
        }
    };

    const bool use_tiktoken_file = has_tiktoken && opts.bpe_mode == BpeMode::Tiktoken;
    if (use_tiktoken_file) {
        std::ifstream in(tik_path, std::ios::binary);
        if (!in) throw std::runtime_error("tokenizer: cannot open '" + tik_path.string() + "'");
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            const size_t sp = line.find_first_of(" \t");
            if (sp == std::string::npos || sp == 0 || sp + 1 >= line.size()) {
                throw std::runtime_error("tokenizer: malformed line in tiktoken.model");
            }
            const std::string_view b64(line.data(), sp);
            const std::string rank_s = line.substr(sp + 1);
            uint32_t id = 0;
            if (!parse_uint32_str(rank_s, &id)) {
                throw std::runtime_error("tokenizer: invalid rank in tiktoken.model: '" + rank_s + "'");
            }
            const std::string raw = base64_decode_strict(b64);
            set_slot(id, raw_bytes_to_gpt2_token(raw), TokenType::Normal);
        }

        if (loaded_tc) {
            if (const mjson::Value* atd = tc_json.find("added_tokens_decoder")) {
                if (!atd->is_object()) {
                    throw std::runtime_error("tokenizer: tokenizer_config.json added_tokens_decoder must be an object");
                }
                for (const auto& mem : atd->obj) {
                    uint32_t id = 0;
                    if (!parse_uint32_str(mem.key, &id)) {
                        throw std::runtime_error("tokenizer: non-integer id in added_tokens_decoder: '" + mem.key + "'");
                    }
                    const mjson::Value* c = mem.value.find("content");
                    if (!c || !c->is_string()) {
                        throw std::runtime_error("tokenizer: missing content in added_tokens_decoder");
                    }
                    const mjson::Value* sp = mem.value.find("special");
                    const bool is_special = (sp && sp->is_bool()) ? sp->b : true;
                    set_slot(id, c->s, is_special ? TokenType::Control : TokenType::UserDefined);
                }
            } else if (has_tokjson) {
                ensure_tj();
            }
        } else if (has_tokjson) {
            ensure_tj();
        }
        if (loaded_tj) {
            if (const mjson::Value* at = tj_json.find("added_tokens")) {
                if (at->is_array()) {
                    for (const auto& item : at->arr) {
                        const mjson::Value* iv = item.find("id");
                        const mjson::Value* cv = item.find("content");
                        if (!iv || !iv->is_int() || !iv->int_fits || iv->i < 0 || !cv || !cv->is_string()) continue;
                        const mjson::Value* sv = item.find("special");
                        const bool is_sp = (sv && sv->is_bool()) ? sv->b : true;
                        set_slot(uint32_t(iv->i), cv->s, is_sp ? TokenType::Control : TokenType::UserDefined);
                    }
                }
            }
        }
    } else {
        ensure_tj();
        const mjson::Value* model = tj_json.find("model");
        const mjson::Value* vocab = model ? model->find("vocab") : nullptr;
        if (!vocab || !vocab->is_object()) {
            throw std::runtime_error("tokenizer: tokenizer.json missing model.vocab object");
        }
        for (const auto& mem : vocab->obj) {
            if (!mem.value.is_int() || !mem.value.int_fits || mem.value.i < 0 || mem.value.i > UINT32_MAX) {
                throw std::runtime_error("tokenizer: invalid token id in tokenizer.json model.vocab");
            }
            set_slot(uint32_t(mem.value.i), mem.key, TokenType::Normal);
        }
        if (const mjson::Value* at = tj_json.find("added_tokens")) {
            if (!at->is_array()) throw std::runtime_error("tokenizer: tokenizer.json added_tokens must be array");
            for (const auto& item : at->arr) {
                const mjson::Value* iv = item.find("id");
                const mjson::Value* cv = item.find("content");
                if (!iv || !iv->is_int() || !iv->int_fits || iv->i < 0 || iv->i > UINT32_MAX ||
                    !cv || !cv->is_string()) {
                    throw std::runtime_error("tokenizer: invalid added_tokens entry in tokenizer.json");
                }
                const mjson::Value* sv = item.find("special");
                const bool is_sp = (sv && sv->is_bool()) ? sv->b : true;
                set_slot(uint32_t(iv->i), cv->s, is_sp ? TokenType::Control : TokenType::UserDefined);
            }
        }
    }

    for (size_t idx = 0; idx < im.tokens.size(); ++idx) {
        if (!seen[idx]) {
            im.tokens[idx] = "[PAD" + std::to_string(idx) + "]";
            im.types[idx] = int32_t(TokenType::Unused);
        }
    }

    im.vocab.reserve(im.tokens.size() * 2 + 16);
    for (size_t idx = 0; idx < im.tokens.size(); ++idx) {
        im.vocab.emplace(im.tokens[idx], uint32_t(idx));
    }

    if (im.opts.bpe_mode == BpeMode::Merges) {
        ensure_tj();
        const mjson::Value* model = tj_json.find("model");
        const mjson::Value* merges = model ? model->find("merges") : nullptr;
        if (!merges || !merges->is_array()) {
            throw std::runtime_error("tokenizer: tokenizer.json missing model.merges for BpeMode::Merges");
        }
        im.merges.init(merges->arr.size());
        for (size_t rank = 0; rank < merges->arr.size(); ++rank) {
            const mjson::Value& entry = merges->arr[rank];
            std::string a, b;
            if (entry.is_string()) {
                const size_t sp = entry.s.find(' ');
                if (sp == std::string::npos) continue;
                a = entry.s.substr(0, sp);
                b = entry.s.substr(sp + 1);
            } else if (entry.is_array() && entry.arr.size() == 2 &&
                       entry.arr[0].is_string() && entry.arr[1].is_string()) {
                a = entry.arr[0].s;
                b = entry.arr[1].s;
            } else {
                continue;
            }
            const std::string c = a + b;
            auto ia = im.vocab.find(a);
            auto ib = im.vocab.find(b);
            auto ic = im.vocab.find(c);
            if (ia == im.vocab.end() || ib == im.vocab.end() || ic == im.vocab.end()) {
                continue;
            }
            im.merges.insert((uint64_t(ia->second) << 32) | ib->second, uint32_t(rank), ic->second);
        }
    }

    auto resolve_cfg_special = [&](const char* key, bool* has_flag, uint32_t* out_id) {
        if (!loaded_tc) return;
        const mjson::Value* v = tc_json.find(key);
        const std::string tok = extract_cfg_token_str(v);
        if (tok.empty()) return;
        auto it = im.vocab.find(tok);
        if (it != im.vocab.end()) {
            *has_flag = true;
            *out_id = it->second;
        }
    };
    resolve_cfg_special("bos_token", &im.has_bos_, &im.bos_id_);
    resolve_cfg_special("eos_token", &im.has_eos_, &im.eos_id_);
    resolve_cfg_special("pad_token", &im.has_pad_, &im.pad_id_);
    if (loaded_tc) {
        if (const mjson::Value* ab = tc_json.find("add_bos_token")) {
            if (ab->is_bool()) im.add_bos_ = ab->b;
        }
    }

    if ((!im.has_bos_ || !im.has_eos_ || !im.has_pad_) && fs::is_regular_file(cfg_path, ec)) {
        try {
            const mjson::Value cfg = mjson::parse(read_file_str(cfg_path));
            auto read_cfg_id = [&](const char* key, bool* has_flag, uint32_t* out_id) {
                if (*has_flag) return;
                const mjson::Value* v = cfg.find(key);
                if (!v || v->is_null()) return;
                int64_t id = -1;
                if (v->is_int() && v->int_fits) id = v->i;
                else if (v->is_array() && !v->arr.empty() && v->arr[0].is_int() && v->arr[0].int_fits) id = v->arr[0].i;
                if (id >= 0 && uint64_t(id) < im.tokens.size()) {
                    *has_flag = true;
                    *out_id = uint32_t(id);
                }
            };
            read_cfg_id("bos_token_id", &im.has_bos_, &im.bos_id_);
            read_cfg_id("eos_token_id", &im.has_eos_, &im.eos_id_);
            read_cfg_id("pad_token_id", &im.has_pad_, &im.pad_id_);
        } catch (...) {
        }
    }

    im.build();
    return t;
}

Tokenizer::Tokenizer() : impl_(std::make_unique<Impl>()) {}
Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;

std::string Tokenizer::normalize(const std::string& text) { return tok::nfc::nfc(text); }

std::vector<std::string> Tokenizer::pre_tokenize(const std::string& text) const {
    if (impl_->opts.normalize_nfc) {
        std::string norm = normalize(text);
        return unicode_regex_split(norm, {kQwen35Regex}, /*byte_encode=*/false);
    }
    return unicode_regex_split(text, {kQwen35Regex}, /*byte_encode=*/false);
}

void Tokenizer::Impl::bpe_pretoken_merges(std::string_view pretoken, std::vector<uint32_t>& out) const {
    const size_t n = pretoken.size();
    if (n == 0) return;
    if (n == 1) {
        out.push_back(byte_sym[uint8_t(pretoken[0])]);
        return;
    }
    if (n == 2) {
        uint32_t a = byte_sym[uint8_t(pretoken[0])];
        uint32_t b = byte_sym[uint8_t(pretoken[1])];
        uint32_t rank = 0, merged = 0;
        if (merges.find((uint64_t(a) << 32) | b, rank, merged)) {
            out.push_back(merged);
        } else {
            out.push_back(a);
            out.push_back(b);
        }
        return;
    }

    if (n <= 32) {
        uint32_t syms[32];
        size_t len = n;
        for (size_t i = 0; i < n; ++i) syms[i] = byte_sym[uint8_t(pretoken[i])];
        while (len > 1) {
            uint32_t best_rank = UINT32_MAX;
            size_t best = size_t(-1);
            uint32_t best_id = 0;
            for (size_t i = 0; i + 1 < len; ++i) {
                uint32_t r = 0, mid = 0;
                if (merges.find((uint64_t(syms[i]) << 32) | syms[i + 1], r, mid) && r < best_rank) {
                    best_rank = r;
                    best = i;
                    best_id = mid;
                }
            }
            if (best == size_t(-1)) break;
            syms[best] = best_id;
            for (size_t i = best + 1; i + 1 < len; ++i) syms[i] = syms[i + 1];
            --len;
        }
        out.insert(out.end(), syms, syms + len);
        return;
    }

    // O(N log N) doubly-linked list + min-heap for long pretokens.
    struct Node {
        uint32_t sym;
        int32_t prev;
        int32_t next;
        uint32_t gen;
        bool alive;
    };
    struct HeapItem {
        uint32_t rank;
        uint32_t l;
        uint32_t r;
        uint32_t l_gen;
        uint32_t r_gen;
        uint32_t merged_id;
        bool operator>(const HeapItem& o) const {
            if (rank != o.rank) return rank > o.rank;
            return l > o.l;
        }
    };

    std::vector<Node> nodes(n);
    for (size_t i = 0; i < n; ++i) {
        nodes[i] = {byte_sym[uint8_t(pretoken[i])], int32_t(i) - 1,
                    (i + 1 < n) ? int32_t(i + 1) : -1, 0, true};
    }

    std::vector<HeapItem> heap;
    heap.reserve(n);
    auto push_pair = [&](uint32_t l, uint32_t r) {
        uint32_t rank = 0, mid = 0;
        if (merges.find((uint64_t(nodes[l].sym) << 32) | nodes[r].sym, rank, mid)) {
            heap.push_back({rank, l, r, nodes[l].gen, nodes[r].gen, mid});
        }
    };
    for (size_t i = 0; i + 1 < n; ++i) push_pair(uint32_t(i), uint32_t(i + 1));

    auto cmp = std::greater<HeapItem>{};
    std::make_heap(heap.begin(), heap.end(), cmp);

    while (!heap.empty()) {
        std::pop_heap(heap.begin(), heap.end(), cmp);
        HeapItem top = heap.back();
        heap.pop_back();

        if (!nodes[top.l].alive || !nodes[top.r].alive ||
            nodes[top.l].next != int32_t(top.r) ||
            nodes[top.l].gen != top.l_gen || nodes[top.r].gen != top.r_gen) {
            continue;
        }

        nodes[top.l].sym = top.merged_id;
        ++nodes[top.l].gen;
        nodes[top.r].alive = false;
        ++nodes[top.r].gen;
        int32_t rn = nodes[top.r].next;
        nodes[top.l].next = rn;
        if (rn >= 0) nodes[size_t(rn)].prev = int32_t(top.l);

        int32_t lp = nodes[top.l].prev;
        if (lp >= 0) {
            uint32_t rank = 0, mid = 0;
            if (merges.find((uint64_t(nodes[size_t(lp)].sym) << 32) | nodes[top.l].sym, rank, mid)) {
                heap.push_back({rank, uint32_t(lp), top.l, nodes[size_t(lp)].gen, nodes[top.l].gen, mid});
                std::push_heap(heap.begin(), heap.end(), cmp);
            }
        }
        if (rn >= 0) {
            uint32_t rank = 0, mid = 0;
            if (merges.find((uint64_t(nodes[top.l].sym) << 32) | nodes[size_t(rn)].sym, rank, mid)) {
                heap.push_back({rank, top.l, uint32_t(rn), nodes[top.l].gen, nodes[size_t(rn)].gen, mid});
                std::push_heap(heap.begin(), heap.end(), cmp);
            }
        }
    }

    for (int32_t i = 0; i >= 0; i = nodes[size_t(i)].next) {
        out.push_back(nodes[size_t(i)].sym);
    }
}

void Tokenizer::Impl::bpe_pretoken_tiktoken(std::string_view pretoken, std::vector<uint32_t>& out) const {
    const size_t n = pretoken.size();
    if (n == 0) return;
    if (n == 1) {
        out.push_back(byte_sym[uint8_t(pretoken[0])]);
        return;
    }

    // Whole-chunk shortcut: if the entire regex chunk is in the base vocab, emit it directly.
    uint32_t whole_id = 0;
    if (byte_ranks.find(pretoken, whole_id)) {
        out.push_back(whole_id);
        return;
    }
    if (n == 2) {
        out.push_back(byte_sym[uint8_t(pretoken[0])]);
        out.push_back(byte_sym[uint8_t(pretoken[1])]);
        return;
    }

    if (n <= 64) {
        uint32_t pos[65];
        uint32_t syms[64];
        uint32_t pair_rank[64];
        size_t len = n;
        for (size_t i = 0; i < n; ++i) {
            pos[i] = uint32_t(i);
            syms[i] = byte_sym[uint8_t(pretoken[i])];
        }
        pos[n] = uint32_t(n);
        for (size_t i = 0; i + 1 < n; ++i) {
            uint32_t r = UINT32_MAX;
            byte_ranks.find(pretoken.substr(pos[i], pos[i + 2] - pos[i]), r);
            pair_rank[i] = r;
        }
        while (len > 1) {
            uint32_t best_rank = UINT32_MAX;
            size_t best = size_t(-1);
            for (size_t i = 0; i + 1 < len; ++i) {
                if (pair_rank[i] < best_rank) {
                    best_rank = pair_rank[i];
                    best = i;
                }
            }
            if (best == size_t(-1)) break;
            syms[best] = best_rank; // rank == token id for base tokens
            for (size_t i = best + 1; i < len; ++i) {
                pos[i] = pos[i + 1];
            }
            for (size_t i = best + 1; i + 1 < len; ++i) {
                syms[i] = syms[i + 1];
            }
            for (size_t i = best + 1; i + 2 < len; ++i) {
                pair_rank[i] = pair_rank[i + 1];
            }
            --len;
            if (best + 1 < len) {
                uint32_t r = UINT32_MAX;
                byte_ranks.find(pretoken.substr(pos[best], pos[best + 2] - pos[best]), r);
                pair_rank[best] = r;
            }
            if (best > 0) {
                uint32_t r = UINT32_MAX;
                byte_ranks.find(pretoken.substr(pos[best - 1], pos[best + 1] - pos[best - 1]), r);
                pair_rank[best - 1] = r;
            }
        }
        out.insert(out.end(), syms, syms + len);
        return;
    }

    // O(N log N) doubly-linked list + min-heap for long pretokens.
    struct Node {
        uint32_t start;
        uint32_t end;
        uint32_t sym;
        int32_t prev;
        int32_t next;
        uint32_t gen;
        bool alive;
    };
    struct HeapItem {
        uint32_t rank;
        uint32_t l;
        uint32_t r;
        uint32_t l_gen;
        uint32_t r_gen;
        bool operator>(const HeapItem& o) const {
            if (rank != o.rank) return rank > o.rank;
            return l > o.l;
        }
    };

    std::vector<Node> nodes(n);
    for (size_t i = 0; i < n; ++i) {
        nodes[i] = {uint32_t(i), uint32_t(i + 1), byte_sym[uint8_t(pretoken[i])],
                    int32_t(i) - 1, (i + 1 < n) ? int32_t(i + 1) : -1, 0, true};
    }

    std::vector<HeapItem> heap;
    heap.reserve(n);
    auto push_pair = [&](uint32_t l, uint32_t r) {
        uint32_t rank = 0;
        if (byte_ranks.find(pretoken.substr(nodes[l].start, nodes[r].end - nodes[l].start), rank)) {
            heap.push_back({rank, l, r, nodes[l].gen, nodes[r].gen});
        }
    };
    for (size_t i = 0; i + 1 < n; ++i) push_pair(uint32_t(i), uint32_t(i + 1));

    auto cmp = std::greater<HeapItem>{};
    std::make_heap(heap.begin(), heap.end(), cmp);

    while (!heap.empty()) {
        std::pop_heap(heap.begin(), heap.end(), cmp);
        HeapItem top = heap.back();
        heap.pop_back();

        if (!nodes[top.l].alive || !nodes[top.r].alive ||
            nodes[top.l].next != int32_t(top.r) ||
            nodes[top.l].gen != top.l_gen || nodes[top.r].gen != top.r_gen) {
            continue;
        }

        nodes[top.l].end = nodes[top.r].end;
        nodes[top.l].sym = top.rank;
        ++nodes[top.l].gen;
        nodes[top.r].alive = false;
        ++nodes[top.r].gen;
        int32_t rn = nodes[top.r].next;
        nodes[top.l].next = rn;
        if (rn >= 0) nodes[size_t(rn)].prev = int32_t(top.l);

        int32_t lp = nodes[top.l].prev;
        if (lp >= 0) {
            uint32_t rank = 0;
            if (byte_ranks.find(pretoken.substr(nodes[size_t(lp)].start,
                                                nodes[top.l].end - nodes[size_t(lp)].start),
                                rank)) {
                heap.push_back({rank, uint32_t(lp), top.l, nodes[size_t(lp)].gen, nodes[top.l].gen});
                std::push_heap(heap.begin(), heap.end(), cmp);
            }
        }
        if (rn >= 0) {
            uint32_t rank = 0;
            if (byte_ranks.find(pretoken.substr(nodes[top.l].start,
                                                nodes[size_t(rn)].end - nodes[top.l].start),
                                rank)) {
                heap.push_back({rank, top.l, uint32_t(rn), nodes[top.l].gen, nodes[size_t(rn)].gen});
                std::push_heap(heap.begin(), heap.end(), cmp);
            }
        }
    }

    for (int32_t i = 0; i >= 0; i = nodes[size_t(i)].next) {
        out.push_back(nodes[size_t(i)].sym);
    }
}

void Tokenizer::Impl::encode_plain(const std::string& text, std::vector<uint32_t>& out) const {
    if (text.empty()) return;
    const std::string* src = &text;
    std::string norm;
    if (opts.normalize_nfc) {
        norm = tok::nfc::nfc(text);
        src = &norm;
    }
    const auto pieces = unicode_regex_split(*src, {kQwen35Regex}, /*byte_encode=*/false);
    if (opts.bpe_mode == BpeMode::Tiktoken) {
        for (const std::string& piece : pieces) {
            bpe_pretoken_tiktoken(piece, out);
        }
    } else {
        for (const std::string& piece : pieces) {
            bpe_pretoken_merges(piece, out);
        }
    }
}

std::vector<uint32_t> Tokenizer::encode(const std::string& text, bool parse_special) const {
    const Impl& im = *impl_;
    std::vector<uint32_t> out;
    if (text.empty()) return out;
    out.reserve(text.size() / 3 + 4);

    if (!parse_special || im.added.empty()) {
        im.encode_plain(text, out);
        return out;
    }

    // Split added tokens out first (leftmost-longest match via Trie), then
    // normalise + BPE the segments in between.
    size_t pos = 0;
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        if (!im.added_start[uint8_t(text[i])]) {
            ++i;
            continue;
        }
        uint32_t node = 0;
        int32_t best_id = -1;
        uint32_t best_len = 0;
        for (size_t j = i; j < n; ++j) {
            const uint8_t ch = uint8_t(text[j]);
            uint32_t nxt = 0;
            for (const auto& kv : im.added_trie[node].children) {
                if (kv.first == ch) {
                    nxt = kv.second;
                    break;
                }
            }
            if (nxt == 0) break;
            node = nxt;
            if (im.added_trie[node].tok_id >= 0) {
                best_id = im.added_trie[node].tok_id;
                best_len = im.added_trie[node].tok_len;
            }
        }
        if (best_id >= 0) {
            if (i > pos) {
                im.encode_plain(text.substr(pos, i - pos), out);
            }
            out.push_back(uint32_t(best_id));
            pos = i + best_len;
            i = pos;
        } else {
            ++i;
        }
    }
    if (pos < n) {
        im.encode_plain(pos == 0 ? text : text.substr(pos), out);
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<uint32_t>& ids) const {
    const Impl& im = *impl_;
    const ByteMap& bm = byte_map();
    std::string out;
    for (uint32_t id : ids) {
        if (id >= im.tokens.size()) {
            throw std::out_of_range("tokenizer: token id " + std::to_string(id) + " out of range");
        }
        const std::string& s = im.tokens[id];
        if (!im.types.empty() &&
            (im.types[id] == int32_t(TokenType::Control) ||
             im.types[id] == int32_t(TokenType::UserDefined))) {
            out += s;
            continue;
        }
        for (uint32_t cp : unicode_cpts_from_utf8(s)) {
            if (cp < 0x150 && bm.byte[cp] >= 0) {
                out.push_back(char(bm.byte[cp]));
            } else {
                out += unicode_cpt_to_utf8(cp);
            }
        }
    }
    return out;
}

std::string Tokenizer::StreamDecoder::feed(uint32_t id) {
    pending_ += tok_->decode({id});
    const size_t n = pending_.size();
    std::string out;
    out.reserve(n);
    size_t i = 0;
    while (i < n) {
        const uint8_t c0 = uint8_t(pending_[i]);
        if (c0 < 0x80) {
            out.push_back(char(c0));
            ++i;
            continue;
        }
        size_t need = 0;
        if (c0 >= 0xC2 && c0 <= 0xDF) need = 2;
        else if (c0 >= 0xE0 && c0 <= 0xEF) need = 3;
        else if (c0 >= 0xF0 && c0 <= 0xF4) need = 4;
        else {
            // Invalid leading/continuation byte
            out += "\xEF\xBF\xBD";
            ++i;
            continue;
        }
        // Check available continuation bytes for early invalid-sequence detection
        bool bad = false;
        const size_t avail = n - i;
        if (avail >= 2) {
            const uint8_t c1 = uint8_t(pending_[i + 1]);
            if ((c1 & 0xC0) != 0x80 ||
                (c0 == 0xE0 && c1 < 0xA0) ||
                (c0 == 0xED && c1 >= 0xA0) ||
                (c0 == 0xF0 && c1 < 0x90) ||
                (c0 == 0xF4 && c1 >= 0x90)) {
                bad = true;
            }
        }
        if (!bad && need >= 3 && avail >= 3) {
            if ((uint8_t(pending_[i + 2]) & 0xC0) != 0x80) bad = true;
        }
        if (!bad && need == 4 && avail >= 4) {
            if ((uint8_t(pending_[i + 3]) & 0xC0) != 0x80) bad = true;
        }
        if (bad) {
            out += "\xEF\xBF\xBD";
            ++i;
            continue;
        }
        if (avail < need) break; // valid prefix waiting for remaining bytes
        out.append(pending_, i, need);
        i += need;
    }
    pending_.erase(0, i);
    return out;
}

std::string Tokenizer::StreamDecoder::finish() {
    std::string out;
    if (!pending_.empty()) {
        out = "\xEF\xBF\xBD"; // replace incomplete tail with U+FFFD
        pending_.clear();
    }
    return out;
}

const TokenizerOptions& Tokenizer::options() const { return impl_->opts; }

size_t Tokenizer::n_vocab() const { return impl_->tokens.size(); }

const std::string& Tokenizer::token_text(uint32_t id) const {
    if (id >= impl_->tokens.size()) {
        throw std::out_of_range("tokenizer: token id " + std::to_string(id) + " out of range");
    }
    return impl_->tokens[id];
}

int32_t Tokenizer::token_id(const std::string& text) const {
    auto it = impl_->vocab.find(text);
    return it == impl_->vocab.end() ? -1 : int32_t(it->second);
}

const std::vector<AddedToken>& Tokenizer::added_tokens() const { return impl_->added; }
const std::string& Tokenizer::model() const { return impl_->model; }
const std::string& Tokenizer::pre() const { return impl_->pre; }
bool Tokenizer::has_bos() const { return impl_->has_bos_; }
bool Tokenizer::has_eos() const { return impl_->has_eos_; }
bool Tokenizer::has_pad() const { return impl_->has_pad_; }
uint32_t Tokenizer::bos_id() const { return impl_->bos_id_; }
uint32_t Tokenizer::eos_id() const { return impl_->eos_id_; }
uint32_t Tokenizer::pad_id() const { return impl_->pad_id_; }
bool Tokenizer::add_bos() const { return impl_->add_bos_; }

} // namespace ember
