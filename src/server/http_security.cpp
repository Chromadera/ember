// ember — pure HTTP trust-boundary helpers for ember-server (see header).
#include "ember/http_security.h"
#include <filesystem>
#include <system_error>
namespace ember::http_security {
namespace {
std::string trim(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r')) --e;
    return s.substr(b, e - b);
}
std::string lower_ascii(std::string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    return s;
}
bool constant_time_eq(const std::string& a, const std::string& b) {
    const size_t n = a.size() > b.size() ? a.size() : b.size();
    volatile unsigned int diff = unsigned(a.size() ^ b.size());
    for (size_t i = 0; i < n; ++i) {  // constant-time over the longer input
        diff |= unsigned(static_cast<unsigned char>(i < a.size() ? a[i] : 0) ^
                         static_cast<unsigned char>(i < b.size() ? b[i] : 0));
    }
    return diff == 0;
}
// absolute() + canonicalize longest existing ancestor (resolves symlinks),
// then weakly_canonical the remainder: catches ".." and symlink escapes.
std::filesystem::path resolve_loose(const std::filesystem::path& p) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path cur = fs::absolute(p, ec);
    if (ec) cur = p;
    std::vector<fs::path> tail;
    while (!cur.empty() && !fs::exists(cur, ec)) {
        if (cur.has_filename()) tail.push_back(cur.filename());
        if (cur.parent_path() == cur) break;
        cur = cur.parent_path();
    }
    fs::path base = fs::canonical(cur, ec);
    if (ec) base = cur;
    for (size_t i = tail.size(); i-- > 0;) base /= tail[i];
    const fs::path out = fs::weakly_canonical(base, ec);
    return ec ? base : out;
}
bool strictly_inside(const std::filesystem::path& root, const std::filesystem::path& cand) {
    auto ri = root.begin();
    auto ci = cand.begin();
    for (; ri != root.end(); ++ri, ++ci) if (ci == cand.end() || *ci != *ri) return false;
    return ci != cand.end();  // cand == root is not a file inside root
}
}  // namespace
std::string normalize_host(const std::string& host) {
    std::string h = trim(host);
    if (!h.empty() && h.front() == '[') {
        const size_t close = h.find(']');
        if (close != std::string::npos) h = h.substr(1, close - 1);
    } else {
        const size_t first = h.find(':');
        if (first != std::string::npos && h.find(':', first + 1) == std::string::npos) h = h.substr(0, first);
    }
    h = lower_ascii(trim(h));
    if (h.size() > 1 && h.back() == '.') h.pop_back();
    return h;
}
bool host_allowed(const std::string& host_header, const std::string& bound_host,
                  const std::vector<std::string>& allow_hosts) {
    const std::string h = normalize_host(host_header), bound = normalize_host(bound_host);
    if (h.empty()) return false;
    if (h == "localhost" || h == "127.0.0.1" || h == "::1") return true;
    if (!bound.empty() && bound != "0.0.0.0" && bound != "::" && h == bound) return true;
    for (const std::string& a : allow_hosts) if (!normalize_host(a).empty() && h == normalize_host(a)) return true;
    return false;
}
bool origin_allowed(const std::string& origin, const std::vector<std::string>& allowed) {
    const std::string o = trim(origin);
    if (o.empty() || o == "null") return false;
    for (const std::string& a : allowed) if (!trim(a).empty() && o == trim(a)) return true;
    return false;
}
bool origin_is_same_host(const std::string& origin, const std::string& host_header) {
    const std::string o = lower_ascii(trim(origin));
    const std::string h = lower_ascii(trim(host_header));
    if (o.empty() || o == "null" || h.empty()) return false;
    std::string auth;
    if (o.rfind("http://", 0) == 0) auth = o.substr(7);
    else if (o.rfind("https://", 0) == 0) auth = o.substr(8);
    else return false;
    if (auth.empty() || auth.find_first_of("/?#@") != std::string::npos) return false;
    return auth == h;
}
bool api_key_ok(const std::string& expected, const std::string& auth, const std::string& api_key) {
    if (expected.empty()) return true;
    if (!api_key.empty() && constant_time_eq(expected, trim(api_key))) return true;
    const std::string a = trim(auth);
    const size_t sp = a.find(' ');
    if (sp == std::string::npos || lower_ascii(a.substr(0, sp)) != "bearer") return false;
    return constant_time_eq(expected, trim(a.substr(sp + 1)));
}
bool resolve_image_path(const std::string& root, const std::string& candidate, std::string& out) {
    if (root.empty() || candidate.empty()) return false;
    if (root.find('\0') != std::string::npos || candidate.find('\0') != std::string::npos) return false;
    const std::filesystem::path c = resolve_loose(candidate);
    if (!strictly_inside(resolve_loose(root), c)) return false;
    out = c.string();
    return true;
}
bool image_path_allowed(const std::string& root, const std::string& candidate) {
    std::string resolved;
    return resolve_image_path(root, candidate, resolved);
}
}  // namespace ember::http_security
