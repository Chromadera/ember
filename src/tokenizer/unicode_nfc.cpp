// Unicode NFC normalisation (see unicode_nfc.h).
#include "unicode_nfc.h"

#include <algorithm>
#include <cstring>

namespace ember::tok::nfc {

namespace {

inline bool is_hangul_syllable(uint32_t cp) { return cp >= 0xAC00 && cp <= 0xD7A3; }

constexpr uint32_t SBase = 0xAC00, LBase = 0x1100, VBase = 0x1161, TBase = 0x11A7;
constexpr uint32_t LCount = 19, VCount = 21, TCount = 28;
constexpr uint32_t NCount = VCount * TCount;
constexpr uint32_t SCount = LCount * NCount;

void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back(char(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(char(0xC0 | (cp >> 6)));
        out.push_back(char(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(char(0xE0 | (cp >> 12)));
        out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(char(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(char(0xF0 | (cp >> 18)));
        out.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(char(0x80 | (cp & 0x3F)));
    }
}

bool decode_utf8(const std::string& s, std::vector<uint32_t>& out) {
    size_t i = 0, n = s.size();
    out.reserve(n);
    while (i < n) {
        uint8_t b = uint8_t(s[i]);
        uint32_t cp;
        size_t need;
        if (b < 0x80) {
            cp = b;
            need = 0;
        } else if ((b & 0xE0) == 0xC0) {
            cp = b & 0x1F;
            need = 1;
        } else if ((b & 0xF0) == 0xE0) {
            cp = b & 0x0F;
            need = 2;
        } else if ((b & 0xF8) == 0xF0) {
            cp = b & 0x07;
            need = 3;
        } else {
            return false;
        }
        if (i + need >= n) return false;
        for (size_t k = 1; k <= need; ++k) {
            uint8_t c = uint8_t(s[i + k]);
            if ((c & 0xC0) != 0x80) return false;
            cp = (cp << 6) | (c & 0x3F);
        }
        if ((need == 1 && cp < 0x80) || (need == 2 && cp < 0x800) ||
            (need == 3 && cp < 0x10000) || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
            return false;
        }
        out.push_back(cp);
        i += need + 1;
    }
    return true;
}

} // namespace

uint8_t combining_class(uint32_t cp) {
    size_t lo = 0, hi = kCccCount;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (cp < kCcc[mid].first) {
            hi = mid;
        } else if (cp > kCcc[mid].last) {
            lo = mid + 1;
        } else {
            return kCcc[mid].ccc;
        }
    }
    return 0;
}

bool compose_pair(uint32_t a, uint32_t b, uint32_t* out) {
    // Hangul: L + V, LV + T
    if (a >= LBase && a < LBase + LCount && b >= VBase && b < VBase + VCount) {
        *out = SBase + ((a - LBase) * VCount + (b - VBase)) * TCount;
        return true;
    }
    if (a >= SBase && a < SBase + SCount && (a - SBase) % TCount == 0 &&
        b > TBase && b < TBase + TCount) {
        *out = a + (b - TBase);
        return true;
    }
    size_t lo = 0, hi = kComposeCount;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        const NfcPair& p = kCompose[mid];
        if (a < p.a || (a == p.a && b < p.b)) {
            hi = mid;
        } else if (a > p.a || (a == p.a && b > p.b)) {
            lo = mid + 1;
        } else {
            *out = p.c;
            return true;
        }
    }
    return false;
}

std::vector<uint32_t> decompose(uint32_t cp) {
    std::vector<uint32_t> out;
    if (is_hangul_syllable(cp)) {
        uint32_t s = cp - SBase;
        out.push_back(LBase + s / NCount);
        out.push_back(VBase + (s % NCount) / TCount);
        if (s % TCount != 0) out.push_back(TBase + s % TCount);
        return out;
    }
    size_t lo = 0, hi = kDecompCount;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (kDecomp[mid].cp < cp) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo < kDecompCount && kDecomp[lo].cp == cp) {
        out.assign(kDecomp[lo].cps, kDecomp[lo].cps + kDecomp[lo].len);
    } else {
        out.push_back(cp);
    }
    return out;
}

std::string nfc(const std::string& utf8) {
    // ASCII fast path: NFC is the identity on ASCII.
    bool ascii = true;
    for (unsigned char c : utf8) {
        if (c >= 0x80) {
            ascii = false;
            break;
        }
    }
    if (ascii) return utf8;

    std::vector<uint32_t> cps;
    if (!decode_utf8(utf8, cps)) {
        // tokenizers would reject invalid UTF-8; ember keeps bytes verbatim
        return utf8;
    }

    std::vector<uint32_t> d;
    d.reserve(cps.size() * 2);
    for (uint32_t cp : cps) {
        for (uint32_t x : decompose(cp)) d.push_back(x);
    }

    // canonical ordering: stable sort of non-starters by combining class
    for (size_t i = 1; i < d.size(); ++i) {
        uint8_t cc = combining_class(d[i]);
        if (cc == 0) continue;
        size_t j = i;
        while (j > 0 && combining_class(d[j - 1]) > cc) {
            std::swap(d[j], d[j - 1]);
            --j;
        }
    }

    // canonical composition
    std::vector<uint32_t> out;
    out.reserve(d.size());
    size_t starter = size_t(-1);
    uint8_t last_cc = 0;
    for (uint32_t cp : d) {
        uint8_t cc = combining_class(cp);
        if (starter != size_t(-1) && (last_cc == 0 || last_cc < cc)) {
            uint32_t comp;
            if (compose_pair(out[starter], cp, &comp)) {
                out[starter] = comp;
                continue;
            }
        }
        if (cc == 0) starter = out.size();
        out.push_back(cp);
        last_cc = cc;
    }

    std::string res;
    res.reserve(utf8.size());
    for (uint32_t cp : out) append_utf8(res, cp);
    return res;
}

} // namespace ember::tok::nfc
