// Unicode NFC normalisation for the ember tokenizer.
//
// Table data is generated from Python's unicodedata (Unicode 15.0.0) by
// tests/tokenizer/gen_unicode_nfc.py; Hangul is handled algorithmically.
// No external runtime dependency (see THIRD_PARTY_NOTICES.md for Unicode data notice).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ember::tok::nfc {

struct NfcDecomp {
    uint32_t cp;
    uint8_t len;
    uint32_t cps[4];
};
struct NfcRange {
    uint32_t first;
    uint32_t last;
    uint8_t ccc;
};
struct NfcPair {
    uint32_t a;
    uint32_t b;
    uint32_t c;
};

extern const NfcDecomp kDecomp[];
extern const size_t kDecompCount;
extern const NfcRange kCcc[];
extern const size_t kCccCount;
extern const NfcPair kCompose[];
extern const size_t kComposeCount;

uint8_t combining_class(uint32_t cp);
bool compose_pair(uint32_t a, uint32_t b, uint32_t* out);

std::vector<uint32_t> decompose(uint32_t cp);
std::string nfc(const std::string& utf8);

} // namespace ember::tok::nfc
