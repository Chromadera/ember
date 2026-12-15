// ember-server trust-boundary helpers: Host/Origin/API-key/file:// containment.
#include "ember/http_security.h"
#include <cstdint>
#include "harness.h"
#include <filesystem>
#include <string>
#include <vector>
namespace {
using ember::http_security::api_key_ok;
using ember::http_security::host_allowed;
using ember::http_security::image_path_allowed;
using ember::http_security::origin_allowed;
using ember::http_security::origin_is_same_host;
void ok(bool c, const char* w) { ember_test::expect_true(c, w); }
EMBER_TEST(host_allowed_rules) {
    const std::vector<std::string> none, allow{"proxy.example.com"};
    ok(host_allowed("localhost", "127.0.0.1", none), "localhost");
    ok(host_allowed("LOCALHOST", "127.0.0.1", none), "case-insensitive");
    ok(host_allowed("[::1]:7777", "127.0.0.1", none), "[::1]:port");
    ok(host_allowed("192.168.1.5:7777", "192.168.1.5", none), "bound host");
    ok(!host_allowed("192.168.1.5", "0.0.0.0", none), "wildcard bind invents nothing");
    ok(!host_allowed("", "127.0.0.1", none), "empty Host rejected");
    ok(!host_allowed("evil.example.com", "127.0.0.1", none), "foreign host");
    ok(host_allowed("proxy.example.com:443", "127.0.0.1", allow), "--allow-host with port");
}
EMBER_TEST(origin_allowed_rules) {
    const std::vector<std::string> origins{"https://app.example.com", "http://localhost:3000"};
    ok(origin_allowed("https://app.example.com", origins), "exact match");
    ok(!origin_allowed("https://evil.example.com", origins), "foreign origin");
    ok(!origin_allowed("https://app.example.com", {"*"}), "no wildcard semantics");
}
EMBER_TEST(origin_same_host_rules) {
    ok(origin_is_same_host("http://127.0.0.1:7777", "127.0.0.1:7777"), "same host:port");
    ok(origin_is_same_host("https://LOCALHOST:7777", "localhost:7777"), "case-insensitive");
    ok(origin_is_same_host("http://[::1]:7777", "[::1]:7777"), "IPv6 host:port");
    ok(!origin_is_same_host("null", "127.0.0.1:7777"), "opaque null origin rejected");
    ok(!origin_is_same_host("http://127.0.0.1:8080", "127.0.0.1:7777"), "port mismatch rejected");
    ok(!origin_is_same_host("https://evil.example.com", "127.0.0.1:7777"), "cross-origin rejected");
    ok(!origin_is_same_host("http://127.0.0.1:7777/path", "127.0.0.1:7777"), "path rejected");
    ok(!origin_is_same_host("http://user@127.0.0.1:7777", "127.0.0.1:7777"), "userinfo rejected");
    ok(!origin_is_same_host("file://127.0.0.1:7777", "127.0.0.1:7777"), "non-http scheme rejected");
}
EMBER_TEST(api_key_rules) {
    ok(api_key_ok("", "", ""), "unset key: unchanged");
    ok(api_key_ok("s3cret", "Bearer s3cret", ""), "Bearer match");
    ok(api_key_ok("s3cret", "bearer s3cret", ""), "scheme case-insensitive");
    ok(api_key_ok("s3cret", "", "s3cret"), "x-api-key match");
    ok(!api_key_ok("s3cret", "Bearer wrong", ""), "Bearer mismatch");
    ok(!api_key_ok("s3cret", "", ""), "missing credentials");
}
EMBER_TEST(image_path_containment) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path base = fs::temp_directory_path(ec) / "ember_http_security_test";
    ok(!ec, "temp dir available");
    fs::remove_all(base, ec);
    const fs::path root = base / "images", sub = root / "sub", evil = base / "images_evil";
    fs::create_directories(sub, ec);
    fs::create_directories(evil, ec);
    ok(!ec, "fixture dirs created");
    const std::string r = root.string();
    ok(image_path_allowed(r, (root / "a.png").string()), "direct child");
    ok(!image_path_allowed(r, (root / ".." / "secret.png").string()), "dotdot escape");
    ok(!image_path_allowed(r, (evil / "a.png").string()), "prefix-sibling escape");
    ok(!image_path_allowed(r, "/etc/passwd"), "absolute outside root");
    ok(!image_path_allowed("", (root / "a.png").string()), "no --image-root configured");
    const fs::path outside = base / "outside";
    fs::create_directories(outside, ec);
    fs::create_directory_symlink(outside, root / "link", ec);
    if (!ec) {
        ok(!image_path_allowed(r, (root / "link" / "secret.png").string()), "symlink escape");
        const fs::path inner = root / "inner_link";
        fs::create_directory_symlink(sub, inner, ec);
        if (!ec) ok(image_path_allowed(r, (inner / "b.png").string()), "symlink staying inside");
    }
    fs::remove_all(base, ec);
}
}  // namespace
int main() { return ember_test::run_all(); }
