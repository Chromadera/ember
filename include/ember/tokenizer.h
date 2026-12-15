// ember — GPT-2/Qwen byte-level BPE tokenizer loaded from GGUF metadata (P1t, P1t-c).
//
// Two presets via TokenizerOptions:
//   - FlashNext: NFC normalise -> Qwen3.5 regex pre-split -> HF merges-table BPE.
//   - Qwen4:     no NFC       -> Qwen3.5 regex pre-split -> tiktoken semantics
//                (whole-chunk vocab shortcut + concat-rank BPE, rank = token id).
// Added/special tokens can be parsed out of the input before normalisation
// (`parse_special = true`); with `parse_special = false` nothing in the text
// ever becomes a control token.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ember/gguf.h"

namespace ember {

// llama.cpp token_type values stored in tokenizer.ggml.token_type.
enum class TokenType : int32_t {
    Normal = 1,
    Unknown = 2,
    Control = 3,
    UserDefined = 4,
    Unused = 5,
    Byte = 6,
};

struct AddedToken {
    std::string text;
    uint32_t id = 0;
    TokenType type = TokenType::Control;
};

enum class BpeMode {
    Merges,   // HF merges-table lookup on (left_id, right_id)
    Tiktoken, // whole-chunk vocab lookup + byte-pair merge by rank of concatenated bytes
};

struct TokenizerOptions {
    bool normalize_nfc = true;
    BpeMode bpe_mode = BpeMode::Merges;

    static TokenizerOptions FlashNext() { return {true, BpeMode::Merges}; }
    static TokenizerOptions Qwen4()     { return {false, BpeMode::Tiktoken}; }

    bool operator==(const TokenizerOptions&) const = default;
};

class Tokenizer {
public:
    // Load from a GGUF file (opens the first shard, follows splits).
    // No-option overloads auto-select the preset using detect_chat_template().
    static Tokenizer load(const std::string& gguf_path);
    static Tokenizer load(const std::string& gguf_path, const TokenizerOptions& opts);
    // Build from an already-open GGUF (the reader keeps ownership of the mmap).
    static Tokenizer from_gguf(const GgufFile& gguf);
    static Tokenizer from_gguf(const GgufFile& gguf, const TokenizerOptions& opts);
    // Load from a HuggingFace tokenizer directory (tiktoken.model + tokenizer_config.json
    // and/or tokenizer.json + tokenizer_config.json).
    static Tokenizer from_hf_dir(const std::string& dir);
    static Tokenizer from_hf_dir(const std::string& dir, const TokenizerOptions& opts);

    Tokenizer();
    ~Tokenizer();
    Tokenizer(Tokenizer&&) noexcept;
    Tokenizer& operator=(Tokenizer&&) noexcept;

    // NFC = what the HF normalizer does before pre-tokenisation.
    static std::string normalize(const std::string& text);

    // Pre-tokenise (regex only, no BPE); applies NFC iff options().normalize_nfc.
    std::vector<std::string> pre_tokenize(const std::string& text) const;

    // Encode UTF-8 text. parse_special = false: everything (including text
    // such as "<|im_start|>") is ordinary BPE. parse_special = true: added
    // token strings are split out first (longest match), then the segments
    // are normalised/pre-tokenised/BPE'd.
    std::vector<uint32_t> encode(const std::string& text, bool parse_special = false) const;

    // Decode ids to raw bytes (no UTF-8 validation / replacement).
    std::string decode(const std::vector<uint32_t>& ids) const;
    // Incremental detokeniser: buffers bytes and only ever emits complete
    // UTF-8 code points. feed() returns the newly emitted bytes.
    class StreamDecoder {
    public:
        explicit StreamDecoder(const Tokenizer* tok) : tok_(tok) {}
        std::string feed(uint32_t id);
        std::string finish(); // flush: replaces an incomplete tail with U+FFFD
    private:
        const Tokenizer* tok_;
        std::string pending_;
    };

    // -- metadata ----------------------------------------------------------
    const TokenizerOptions& options() const;
    size_t n_vocab() const;
    const std::string& token_text(uint32_t id) const;
    // -1 when the id is out of range or not a text token.
    int32_t token_id(const std::string& text) const;
    const std::vector<AddedToken>& added_tokens() const;
    const std::string& model() const;
    const std::string& pre() const;

    bool has_bos() const;
    bool has_eos() const;
    bool has_pad() const;
    uint32_t bos_id() const;
    uint32_t eos_id() const;
    uint32_t pad_id() const;
    bool add_bos() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ember
