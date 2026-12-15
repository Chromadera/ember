// ember — pure, socket-free HTTP trust-boundary helpers for ember-server.
#pragma once
#include <string>
#include <vector>
namespace ember::http_security {
// Trim, lowercase, strip :port / [..] brackets / trailing dot. Bare IPv6 kept.
std::string normalize_host(const std::string& host);
// localhost/127.0.0.1/::1, a non-wildcard bound host, or an --allow-host entry.
bool host_allowed(const std::string& host_header, const std::string& bound_host, const std::vector<std::string>& allow_hosts);
// Exact match only — no wildcard semantics ("*" matches only a literal "*").
bool origin_allowed(const std::string& origin, const std::vector<std::string>& allowed_origins);
// True when an http(s):// Origin's host[:port] matches the validated Host header.
bool origin_is_same_host(const std::string& origin, const std::string& host_header);
// Empty expected key passes (unchanged). Else Bearer/x-api-key constant-time match.
bool api_key_ok(const std::string& expected_key, const std::string& authorization_header, const std::string& api_key_header);
// Require candidate strictly inside canonicalized root; set resolved_out.
bool resolve_image_path(const std::string& root, const std::string& candidate, std::string& resolved_out);
bool image_path_allowed(const std::string& root, const std::string& candidate);
}  // namespace ember::http_security
