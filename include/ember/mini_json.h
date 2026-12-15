// ember — hardened zero-dependency JSON reader + canonical writer (FITQ §3.2, §11.1).
//
// Derived from src/server/mini_json.h (left untouched), hardened for the FITQ header:
//   * strict RFC 8259 grammar (no leading zeros, no bare '.', no trailing garbage),
//     UTF-8 validation of raw bytes, control characters refused inside strings,
//     lone UTF-16 surrogate escapes refused, nesting depth capped;
//   * DUPLICATE OBJECT KEYS ARE REFUSED (FITQ §3.2 "no object has two members with the
//     same key", §11.1 "a duplicate key");
//   * integers and reals stay distinct values (`30` != `30.0`); integers that do not
//     fit int64 keep their exact digits (`int_fits == false`, digits in `s`);
//   * every value records its byte range [begin, end) in the source text, so the FITQ
//     reader hashes `meta.tensor_sha256` and `tensors` over the STORED bytes
//     (§4.2.1 weights_sha256) without needing a canonical encoder;
//   * object members keep their stored order; lookups go through a hash index on
//     objects with more than 16 members (the `tensors` object has ~10^5 members).
//
// `canonical()` writes the FITQ canonical form (Python json.dumps(sort_keys=True,
// separators=(",", ":"), ensure_ascii=True, allow_nan=False)): used by the test writer
// and by readers that want to check the canonical spelling (FITQ §3.2 "MAY").
//
// Namespace ember::mjson (not ember::json) so it can never collide with the server's
// parser in one link.
#pragma once

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ember::mjson {

enum class Type : uint8_t { Null, Bool, Int, Real, String, Array, Object };

inline const char* type_name(Type t) {
    switch (t) {
        case Type::Null: return "null";
        case Type::Bool: return "bool";
        case Type::Int: return "integer";
        case Type::Real: return "real";
        case Type::String: return "string";
        case Type::Array: return "array";
        case Type::Object: return "object";
    }
    return "?";
}

struct Member;

struct Value {
    Type        type = Type::Null;
    bool        b = false;
    bool        int_fits = true; // Int only: false when the literal does not fit int64
    int64_t     i = 0;
    double      d = 0.0;
    std::string s;               // String: unescaped UTF-8; Int with !int_fits: exact digits
    std::vector<Value>  arr;
    std::vector<Member> obj;     // stored order
    std::shared_ptr<const std::unordered_map<std::string, uint32_t>> index; // big objects
    size_t      begin = 0;       // byte range of this value's text in the parsed source
    size_t      end = 0;

    bool is_null() const { return type == Type::Null; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_int() const { return type == Type::Int; }
    bool is_real() const { return type == Type::Real; }
    bool is_string() const { return type == Type::String; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    // Lookups are defined after Member is complete.
    const Value* find(std::string_view key) const;
    size_t size() const;
};

struct Member {
    std::string key;
    Value       value;
};

inline size_t Value::size() const {
    if (type == Type::Array) return arr.size();
    if (type == Type::Object) return obj.size();
    return 0;
}

inline const Value* Value::find(std::string_view key) const {
    if (type != Type::Object) return nullptr;
    if (index) {
        const auto it = index->find(std::string(key));
        return it == index->end() ? nullptr : &obj[it->second].value;
    }
    for (const auto& m : obj) {
        if (m.key == key) return &m.value;
    }
    return nullptr;
}

class ParseError : public std::runtime_error {
public:
    ParseError(const std::string& what, size_t at)
        : std::runtime_error("json: " + what + " at byte " + std::to_string(at)), offset(at) {}
    size_t offset;
};

class Parser {
public:
    static constexpr int kMaxDepth = 128;

    explicit Parser(std::string_view src) : s_(src) {}

    Value parse() {
        skip_ws();
        Value v = parse_value(0);
        skip_ws();
        if (i_ != s_.size()) throw ParseError("trailing characters", i_);
        return v;
    }

private:
    void skip_ws() {
        while (i_ < s_.size() &&
               (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' || s_[i_] == '\r')) {
            ++i_;
        }
    }
    char peek() const { return i_ < s_.size() ? s_[i_] : '\0'; }

    Value parse_value(int depth) {
        if (depth > kMaxDepth) throw ParseError("nesting too deep", i_);
        skip_ws();
        if (i_ >= s_.size()) throw ParseError("unexpected end of text", i_);
        const size_t start = i_;
        Value v;
        const char c = s_[i_];
        if (c == '{') {
            v = parse_object(depth);
        } else if (c == '[') {
            v = parse_array(depth);
        } else if (c == '"') {
            v.type = Type::String;
            v.s = parse_string();
        } else if (c == 't') {
            expect("true");
            v.type = Type::Bool;
            v.b = true;
        } else if (c == 'f') {
            expect("false");
            v.type = Type::Bool;
            v.b = false;
        } else if (c == 'n') {
            expect("null");
            v.type = Type::Null;
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            v = parse_number();
        } else {
            throw ParseError(std::string("unexpected character '") + c + "'", i_);
        }
        v.begin = start;
        v.end = i_;
        return v;
    }

    void expect(const char* lit) {
        const size_t at = i_;
        while (*lit) {
            if (i_ >= s_.size() || s_[i_] != *lit) throw ParseError("bad literal", at);
            ++i_;
            ++lit;
        }
    }

    static void append_utf8(uint32_t cp, std::string& out) {
        if (cp <= 0x7Fu) {
            out.push_back(char(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(char(0xC0u | (cp >> 6)));
            out.push_back(char(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(char(0xE0u | (cp >> 12)));
            out.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(char(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(char(0xF0u | (cp >> 18)));
            out.push_back(char(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(char(0x80u | (cp & 0x3Fu)));
        }
    }

    uint32_t parse_hex4() {
        if (i_ + 4u > s_.size()) throw ParseError("truncated \\u escape", i_);
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s_[i_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
            else throw ParseError("invalid hex digit in \\u escape", i_ - 1);
        }
        return v;
    }

    // Validates one raw UTF-8 sequence starting with lead byte `c0` (already consumed).
    void copy_utf8_tail(unsigned char c0, std::string& out) {
        const size_t at = i_ - 1;
        int n = 0;
        uint32_t cp = 0;
        if (c0 >= 0xC2u && c0 <= 0xDFu) { n = 1; cp = c0 & 0x1Fu; }
        else if (c0 >= 0xE0u && c0 <= 0xEFu) { n = 2; cp = c0 & 0x0Fu; }
        else if (c0 >= 0xF0u && c0 <= 0xF4u) { n = 3; cp = c0 & 0x07u; }
        else throw ParseError("invalid UTF-8 lead byte", at);
        out.push_back(char(c0));
        for (int k = 0; k < n; ++k) {
            if (i_ >= s_.size()) throw ParseError("truncated UTF-8 sequence", at);
            const unsigned char cc = static_cast<unsigned char>(s_[i_]);
            if ((cc & 0xC0u) != 0x80u) throw ParseError("invalid UTF-8 continuation byte", i_);
            cp = (cp << 6) | (cc & 0x3Fu);
            out.push_back(char(cc));
            ++i_;
        }
        const uint32_t min_cp = n == 1 ? 0x80u : (n == 2 ? 0x800u : 0x10000u);
        if (cp < min_cp || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
            throw ParseError("invalid UTF-8 code point", at);
        }
    }

    std::string parse_string() {
        const size_t at = i_;
        if (s_[i_++] != '"') throw ParseError("expected '\"'", at);
        std::string out;
        while (i_ < s_.size()) {
            const unsigned char c = static_cast<unsigned char>(s_[i_++]);
            if (c == '"') return out;
            if (c < 0x20u) throw ParseError("control character in string", i_ - 1);
            if (c >= 0x80u) {
                copy_utf8_tail(c, out);
                continue;
            }
            if (c != '\\') {
                out.push_back(char(c));
                continue;
            }
            if (i_ >= s_.size()) throw ParseError("truncated escape", i_);
            const char e = s_[i_++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = parse_hex4();
                    if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        throw ParseError("lone low surrogate escape", i_ - 6);
                    }
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (i_ + 2u > s_.size() || s_[i_] != '\\' || s_[i_ + 1u] != 'u') {
                            throw ParseError("lone high surrogate escape", i_ - 6);
                        }
                        i_ += 2u;
                        const uint32_t lo = parse_hex4();
                        if (lo < 0xDC00u || lo > 0xDFFFu) {
                            throw ParseError("invalid surrogate pair", i_ - 6);
                        }
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                    }
                    append_utf8(cp, out);
                    break;
                }
                default: throw ParseError("invalid escape", i_ - 1);
            }
        }
        throw ParseError("unterminated string", at);
    }

    static bool is_digit(char c) { return c >= '0' && c <= '9'; }

    Value parse_number() {
        const size_t start = i_;
        if (s_[i_] == '-') ++i_;
        if (i_ >= s_.size() || !is_digit(s_[i_])) throw ParseError("bad number", start);
        if (s_[i_] == '0') {
            ++i_;
            if (i_ < s_.size() && is_digit(s_[i_])) throw ParseError("leading zero in number", start);
        } else {
            while (i_ < s_.size() && is_digit(s_[i_])) ++i_;
        }
        bool is_real = false;
        if (i_ < s_.size() && s_[i_] == '.') {
            is_real = true;
            ++i_;
            if (i_ >= s_.size() || !is_digit(s_[i_])) throw ParseError("no digit after '.'", start);
            while (i_ < s_.size() && is_digit(s_[i_])) ++i_;
        }
        if (i_ < s_.size() && (s_[i_] == 'e' || s_[i_] == 'E')) {
            is_real = true;
            ++i_;
            if (i_ < s_.size() && (s_[i_] == '+' || s_[i_] == '-')) ++i_;
            if (i_ >= s_.size() || !is_digit(s_[i_])) throw ParseError("no digit in exponent", start);
            while (i_ < s_.size() && is_digit(s_[i_])) ++i_;
        }
        const char* b = s_.data() + start;
        const char* e = s_.data() + i_;
        Value v;
        if (is_real) {
            v.type = Type::Real;
            const auto r = std::from_chars(b, e, v.d);
            if (r.ec != std::errc() || r.ptr != e || !std::isfinite(v.d)) {
                throw ParseError("real number out of range", start);
            }
        } else {
            v.type = Type::Int;
            const auto r = std::from_chars(b, e, v.i);
            if (r.ec == std::errc::result_out_of_range) {
                v.int_fits = false;
                v.s.assign(b, e);
            } else if (r.ec != std::errc() || r.ptr != e) {
                throw ParseError("bad integer", start);
            }
        }
        return v;
    }

    Value parse_array(int depth) {
        ++i_; // '['
        Value v;
        v.type = Type::Array;
        skip_ws();
        if (peek() == ']') { ++i_; return v; }
        for (;;) {
            v.arr.push_back(parse_value(depth + 1));
            skip_ws();
            if (peek() == ',') { ++i_; continue; }
            if (peek() == ']') { ++i_; return v; }
            throw ParseError("expected ',' or ']'", i_);
        }
    }

    Value parse_object(int depth) {
        ++i_; // '{'
        Value v;
        v.type = Type::Object;
        std::unordered_set<std::string> seen;
        skip_ws();
        if (peek() == '}') { ++i_; return v; }
        for (;;) {
            skip_ws();
            if (peek() != '"') throw ParseError("expected object key", i_);
            const size_t key_at = i_;
            std::string key = parse_string();
            if (!seen.insert(key).second) {
                throw ParseError("duplicate object key \"" + key + "\"", key_at);
            }
            skip_ws();
            if (peek() != ':') throw ParseError("expected ':'", i_);
            ++i_;
            Member m;
            m.key = std::move(key);
            m.value = parse_value(depth + 1);
            v.obj.push_back(std::move(m));
            skip_ws();
            if (peek() == ',') { ++i_; continue; }
            if (peek() == '}') { ++i_; break; }
            throw ParseError("expected ',' or '}'", i_);
        }
        if (v.obj.size() > 16) {
            auto idx = std::make_shared<std::unordered_map<std::string, uint32_t>>();
            idx->reserve(v.obj.size());
            for (size_t k = 0; k < v.obj.size(); ++k) idx->emplace(v.obj[k].key, uint32_t(k));
            v.index = std::move(idx);
        }
        return v;
    }

    std::string_view s_;
    size_t           i_ = 0;
};

inline Value parse(std::string_view src) { return Parser(src).parse(); }

// ---------------------------------------------------------------------------
// Canonical writer (FITQ §3.2)
// ---------------------------------------------------------------------------

// Python repr() of a finite double: shortest round-trip digits, positional when the
// decimal exponent x (value = 0.d1..dn * 10^x) satisfies -4 < x <= 16, else d[.ddd]e±XX.
inline std::string real_repr(double d) {
    if (!std::isfinite(d)) throw std::runtime_error("json: NaN/inf has no canonical spelling");
    if (d == 0.0) return std::signbit(d) ? "-0.0" : "0.0";
    std::string out;
    if (d < 0) { out.push_back('-'); d = -d; }
    char buf[64];
    const auto r = std::to_chars(buf, buf + sizeof(buf), d, std::chars_format::scientific);
    const std::string sci(buf, r.ptr);
    const size_t epos = sci.find('e');
    std::string digits;
    for (size_t k = 0; k < epos; ++k) {
        if (sci[k] != '.') digits.push_back(sci[k]);
    }
    while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
    const int e10 = std::stoi(sci.substr(epos + 1)); // value = d1.d2.. * 10^e10
    const int x = e10 + 1;                            // value = 0.d1d2.. * 10^x
    const int n = int(digits.size());
    if (x > -4 && x <= 16) {
        if (x <= 0) {
            out += "0.";
            out.append(size_t(-x), '0');
            out += digits;
        } else if (x >= n) {
            out += digits;
            out.append(size_t(x - n), '0');
            out += ".0";
        } else {
            out += digits.substr(0, size_t(x));
            out.push_back('.');
            out += digits.substr(size_t(x));
        }
    } else {
        out.push_back(digits[0]);
        if (n > 1) {
            out.push_back('.');
            out += digits.substr(1);
        }
        const int ex = x - 1;
        char eb[16];
        std::snprintf(eb, sizeof(eb), "e%c%02d", ex < 0 ? '-' : '+', ex < 0 ? -ex : ex);
        out += eb;
    }
    return out;
}

inline void canonical_string(std::string_view s, std::string& out) {
    out.push_back('"');
    size_t k = 0;
    auto hex4 = [&out](uint32_t u) {
        char b[16];
        std::snprintf(b, sizeof(b), "\\u%04x", unsigned(u & 0xFFFFu));
        out += b;
    };
    while (k < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[k]);
        if (c < 0x80u) {
            ++k;
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case 0x08: out += "\\b"; break;
                case 0x09: out += "\\t"; break;
                case 0x0A: out += "\\n"; break;
                case 0x0C: out += "\\f"; break;
                case 0x0D: out += "\\r"; break;
                default:
                    if (c < 0x20u || c == 0x7Fu) hex4(c);
                    else out.push_back(char(c));
            }
            continue;
        }
        // decode one UTF-8 sequence (input already validated by the parser or by the caller)
        int n = c >= 0xF0u ? 3 : (c >= 0xE0u ? 2 : 1);
        uint32_t cp = c & (n == 3 ? 0x07u : (n == 2 ? 0x0Fu : 0x1Fu));
        ++k;
        for (int j = 0; j < n && k < s.size(); ++j, ++k) {
            cp = (cp << 6) | (static_cast<unsigned char>(s[k]) & 0x3Fu);
        }
        if (cp > 0xFFFFu) {
            const uint32_t v = cp - 0x10000u;
            hex4(0xD800u + (v >> 10));
            hex4(0xDC00u + (v & 0x3FFu));
        } else {
            hex4(cp);
        }
    }
    out.push_back('"');
}

inline void canonical_to(const Value& v, std::string& out) {
    switch (v.type) {
        case Type::Null: out += "null"; return;
        case Type::Bool: out += v.b ? "true" : "false"; return;
        case Type::Int:
            if (v.int_fits) out += std::to_string(v.i);
            else out += v.s;
            return;
        case Type::Real: out += real_repr(v.d); return;
        case Type::String: canonical_string(v.s, out); return;
        case Type::Array:
            out.push_back('[');
            for (size_t k = 0; k < v.arr.size(); ++k) {
                if (k) out.push_back(',');
                canonical_to(v.arr[k], out);
            }
            out.push_back(']');
            return;
        case Type::Object: {
            std::vector<const Member*> ms;
            ms.reserve(v.obj.size());
            for (const auto& m : v.obj) ms.push_back(&m);
            // UTF-8 byte order == Unicode code-point order
            std::sort(ms.begin(), ms.end(), [](const Member* a, const Member* b) {
                return a->key < b->key;
            });
            out.push_back('{');
            for (size_t k = 0; k < ms.size(); ++k) {
                if (k) out.push_back(',');
                canonical_string(ms[k]->key, out);
                out.push_back(':');
                canonical_to(ms[k]->value, out);
            }
            out.push_back('}');
            return;
        }
    }
}

inline std::string canonical(const Value& v) {
    std::string out;
    canonical_to(v, out);
    return out;
}

// ---------------------------------------------------------------------------
// Builders (writer side)
// ---------------------------------------------------------------------------
inline Value make_null() { return Value{}; }
inline Value make_bool(bool b) { Value v; v.type = Type::Bool; v.b = b; return v; }
inline Value make_int(int64_t i) { Value v; v.type = Type::Int; v.i = i; return v; }
inline Value make_real(double d) { Value v; v.type = Type::Real; v.d = d; return v; }
inline Value make_string(std::string s) { Value v; v.type = Type::String; v.s = std::move(s); return v; }
inline Value make_array() { Value v; v.type = Type::Array; return v; }
inline Value make_object() { Value v; v.type = Type::Object; return v; }
// Appends (or replaces) a member; the index is dropped (writer-side objects are small
// or serialised only).
inline Value& set(Value& obj, const std::string& key, Value val) {
    obj.index.reset();
    for (auto& m : obj.obj) {
        if (m.key == key) { m.value = std::move(val); return m.value; }
    }
    Member m;
    m.key = key;
    m.value = std::move(val);
    obj.obj.push_back(std::move(m));
    return obj.obj.back().value;
}

} // namespace ember::mjson
