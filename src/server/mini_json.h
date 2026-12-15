// ember — Minimal zero-dependency RFC-8259 JSON parser & serializer for ember-server.
#pragma once

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace ember::json {

struct Value;
using Object = std::map<std::string, Value>;
using Array = std::vector<Value>;

struct Value {
    using Storage = std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array, Object>;
    Storage data{nullptr};

    Value() = default;
    Value(std::nullptr_t) : data(nullptr) {}
    Value(bool b) : data(b) {}
    Value(int v) : data(int64_t(v)) {}
    Value(int64_t v) : data(v) {}
    Value(uint64_t v) : data(int64_t(v)) {}
    Value(double v) : data(v) {}
    Value(const char* s) : data(std::string(s ? s : "")) {}
    Value(std::string s) : data(std::move(s)) {}
    Value(Array a) : data(std::move(a)) {}
    Value(Object o) : data(std::move(o)) {}

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(data); }
    bool is_bool() const { return std::holds_alternative<bool>(data); }
    bool is_int() const { return std::holds_alternative<int64_t>(data); }
    bool is_double() const { return std::holds_alternative<double>(data); }
    bool is_number() const { return is_int() || is_double(); }
    bool is_string() const { return std::holds_alternative<std::string>(data); }
    bool is_array() const { return std::holds_alternative<Array>(data); }
    bool is_object() const { return std::holds_alternative<Object>(data); }

    bool as_bool(bool def = false) const {
        return is_bool() ? std::get<bool>(data) : def;
    }
    int64_t as_int(int64_t def = 0) const {
        if (is_int()) return std::get<int64_t>(data);
        if (is_double()) return int64_t(std::get<double>(data));
        return def;
    }
    double as_double(double def = 0.0) const {
        if (is_double()) return std::get<double>(data);
        if (is_int()) return double(std::get<int64_t>(data));
        return def;
    }
    const std::string& as_string() const {
        static const std::string kEmpty;
        return is_string() ? std::get<std::string>(data) : kEmpty;
    }
    const Array& as_array() const {
        static const Array kEmpty;
        return is_array() ? std::get<Array>(data) : kEmpty;
    }
    const Object& as_object() const {
        static const Object kEmpty;
        return is_object() ? std::get<Object>(data) : kEmpty;
    }
    const Value* find(const std::string& key) const {
        if (!is_object()) return nullptr;
        const auto& o = std::get<Object>(data);
        auto it = o.find(key);
        return it == o.end() ? nullptr : &it->second;
    }
};

// Fast direct JSON string append: writes a complete quoted, escaped JSON string
// (`"..."`) for `s` into `out`. Safe-byte runs are copied in one append instead
// of one push_back per character; escape mapping matches escape_string().
inline void append_escaped(std::string& out, std::string_view s) {
    out.push_back('"');
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        // Bulk-copy the next run of bytes that need no escaping.
        size_t start = i;
        while (i < n) {
            const unsigned char c = static_cast<unsigned char>(s[i]);
            if (c == '"' || c == '\\' || c < 0x20u) break;
            ++i;
        }
        if (i > start) out.append(s.data() + start, i - start);
        if (i >= n) break;
        const unsigned char c = static_cast<unsigned char>(s[i++]);
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: {
                static const char kHex[] = "0123456789abcdef";
                out += "\\u00";
                out.push_back(kHex[(c >> 4) & 0x0Fu]);
                out.push_back(kHex[c & 0x0Fu]);
                break;
            }
        }
    }
    out.push_back('"');
}

inline void escape_string(const std::string& s, std::string& out) {
    append_escaped(out, std::string_view(s));
}

inline void dump_to(const Value& v, std::string& out) {
    if (v.is_null()) {
        out += "null";
    } else if (v.is_bool()) {
        out += v.as_bool() ? "true" : "false";
    } else if (v.is_int()) {
        out += std::to_string(std::get<int64_t>(v.data));
    } else if (v.is_double()) {
        const double d = std::get<double>(v.data);
        if (!std::isfinite(d)) {
            out += "null";
        } else {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.6g", d);
            out += buf;
        }
    } else if (v.is_string()) {
        escape_string(std::get<std::string>(v.data), out);
    } else if (v.is_array()) {
        out.push_back('[');
        const auto& a = std::get<Array>(v.data);
        for (size_t i = 0; i < a.size(); ++i) {
            if (i) out.push_back(',');
            dump_to(a[i], out);
        }
        out.push_back(']');
    } else if (v.is_object()) {
        out.push_back('{');
        const auto& o = std::get<Object>(v.data);
        bool first = true;
        for (const auto& [k, val] : o) {
            if (!first) out.push_back(',');
            first = false;
            escape_string(k, out);
            out.push_back(':');
            dump_to(val, out);
        }
        out.push_back('}');
    }
}

inline std::string dump(const Value& v) {
    std::string out;
    out.reserve(256);
    dump_to(v, out);
    return out;
}

class Parser {
public:
    explicit Parser(const std::string& src) : s_(src) {}

    Value parse() {
        skip_ws();
        Value v = parse_value();
        skip_ws();
        if (i_ != s_.size()) throw std::runtime_error("json: trailing characters");
        return v;
    }

private:
    void skip_ws() {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' || s_[i_] == '\r')) {
            ++i_;
        }
    }

    char peek() const { return i_ < s_.size() ? s_[i_] : '\0'; }

    Value parse_value() {
        skip_ws();
        if (i_ >= s_.size()) throw std::runtime_error("json: unexpected EOF");
        const char c = s_[i_];
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') return Value(parse_string());
        if (c == 't') { expect("true"); return Value(true); }
        if (c == 'f') { expect("false"); return Value(false); }
        if (c == 'n') { expect("null"); return Value(nullptr); }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_number();
        throw std::runtime_error(std::string("json: unexpected char '") + c + "'");
    }

    void expect(const char* lit) {
        while (*lit) {
            if (i_ >= s_.size() || s_[i_] != *lit) throw std::runtime_error("json: bad literal");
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
        if (i_ + 4u > s_.size()) throw std::runtime_error("json: truncated \\u escape");
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s_[i_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
            else throw std::runtime_error("json: invalid hex digit");
        }
        return v;
    }

    std::string parse_string() {
        if (s_[i_++] != '"') throw std::runtime_error("json: expected '\"'");
        std::string out;
        while (i_ < s_.size()) {
            const char c = s_[i_++];
            if (c == '"') return out;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (i_ >= s_.size()) throw std::runtime_error("json: truncated escape");
            const char e = s_[i_++];
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = parse_hex4();
                    if (cp >= 0xD800u && cp <= 0xDBFFu && i_ + 2u <= s_.size() &&
                        s_[i_] == '\\' && s_[i_ + 1u] == 'u') {
                        i_ += 2u;
                        const uint32_t lo = parse_hex4();
                        if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        }
                    }
                    append_utf8(cp, out);
                    break;
                }
                default: throw std::runtime_error("json: invalid escape");
            }
        }
        throw std::runtime_error("json: unterminated string");
    }

    Value parse_number() {
        const size_t start = i_;
        if (s_[i_] == '-') ++i_;
        bool is_fp = false;
        while (i_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[i_]))) ++i_;
        if (i_ < s_.size() && s_[i_] == '.') {
            is_fp = true;
            ++i_;
            while (i_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[i_]))) ++i_;
        }
        if (i_ < s_.size() && (s_[i_] == 'e' || s_[i_] == 'E')) {
            is_fp = true;
            ++i_;
            if (i_ < s_.size() && (s_[i_] == '+' || s_[i_] == '-')) ++i_;
            while (i_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[i_]))) ++i_;
        }
        const std::string tok = s_.substr(start, i_ - start);
        if (is_fp) return Value(std::stod(tok));
        return Value(int64_t(std::stoll(tok)));
    }

    Value parse_array() {
        ++i_; // '['
        Array arr;
        skip_ws();
        if (peek() == ']') { ++i_; return Value(std::move(arr)); }
        for (;;) {
            arr.push_back(parse_value());
            skip_ws();
            if (peek() == ',') { ++i_; continue; }
            if (peek() == ']') { ++i_; return Value(std::move(arr)); }
            throw std::runtime_error("json: expected ',' or ']'");
        }
    }

    Value parse_object() {
        ++i_; // '{'
        Object obj;
        skip_ws();
        if (peek() == '}') { ++i_; return Value(std::move(obj)); }
        for (;;) {
            skip_ws();
            if (peek() != '"') throw std::runtime_error("json: expected object key");
            std::string key = parse_string();
            skip_ws();
            if (peek() != ':') throw std::runtime_error("json: expected ':'");
            ++i_;
            obj[std::move(key)] = parse_value();
            skip_ws();
            if (peek() == ',') { ++i_; continue; }
            if (peek() == '}') { ++i_; return Value(std::move(obj)); }
            throw std::runtime_error("json: expected ',' or '}'");
        }
    }

    const std::string& s_;
    size_t             i_ = 0;
};

inline Value parse(const std::string& src) { return Parser(src).parse(); }

} // namespace ember::json
