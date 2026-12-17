// ember-server — OpenAI- & Anthropic-compatible HTTP/SSE inference server.
//
// Features:
//   - Single-GPU-thread continuous-batching Scheduler with longest-prefix admission
//   - Tiered VRAM -> Host RAM LRU -> SSD `.embkv` KV+GDN PrefixCache
//   - Chunked-prefill interleave + lossless MTP speculative decode
//   - OpenAI: GET /health, GET /v1/models, GET /metrics,
//             POST /v1/chat/completions (SSE + non-streaming, reasoning_content, tools),
//             POST /v1/completions (SSE + non-streaming)
//   - Anthropic: POST /v1/messages (SSE thinking_delta + text_delta + non-streaming)
//   - Robustness: prompts longer than the context are rejected with HTTP 400 before they are
//     queued; a client that disconnects is detected within ~50 ms (MSG_PEEK probe) and its
//     request cancelled; live connections are capped (HTTP 503 beyond the cap); a client that
//     stops reading cannot grow a request's token queue without bound.
#include "ember/chat.h"
#include "ember/engine.h"
#include "ember/http_security.h"
#include "ember/prefix_cache.h"
#include "ember/runtime.h"
#include "ember/scheduler.h"
#include "ember/tokenizer.h"
#include "ember/version.h"
#include "../../src/server/mini_json.h"
#include "../../src/server_ui.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <ctime>
#include <deque>
#include <filesystem>
#include <mutex>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

using namespace ember;

std::atomic<bool> g_shutdown{false};
std::atomic<int>  g_listen_fd{-1};
std::atomic<int>  g_active_clients{0};
std::mutex              g_client_fds_mu;
std::unordered_set<int> g_client_fds;

struct ProcMemInfo {
    double mem_avail_gib = 0.0;
    double swap_total_gib = 0.0;
    double swap_used_gib = 0.0;
    double rss_anon_gib = 0.0;
    double rss_file_gib = 0.0;
};

ProcMemInfo read_proc_mem_info() {
    ProcMemInfo info{};
    uint64_t mem_avail_kib = 0, swap_total_kib = 0, swap_free_kib = 0;
    uint64_t rss_anon_kib = 0, rss_file_kib = 0;
    auto parse_line = [](const std::string& line, const char* key, uint64_t& dst) {
        const size_t klen = std::strlen(key);
        if (line.compare(0, klen, key) == 0) {
            const char* p = line.c_str() + klen;
            while (*p == ' ' || *p == '\t') ++p;
            dst = std::strtoull(p, nullptr, 10);
        }
    };
    {
        std::ifstream f("/proc/meminfo");
        std::string line;
        while (std::getline(f, line)) {
            parse_line(line, "MemAvailable:", mem_avail_kib);
            parse_line(line, "SwapTotal:", swap_total_kib);
            parse_line(line, "SwapFree:", swap_free_kib);
        }
    }
    {
        std::ifstream f("/proc/self/status");
        std::string line;
        while (std::getline(f, line)) {
            parse_line(line, "RssAnon:", rss_anon_kib);
            parse_line(line, "RssFile:", rss_file_kib);
        }
    }
    constexpr double kKibToGib = 1.0 / (1024.0 * 1024.0);
    info.mem_avail_gib = double(mem_avail_kib) * kKibToGib;
    info.swap_total_gib = double(swap_total_kib) * kKibToGib;
    info.swap_used_gib = double(swap_total_kib > swap_free_kib ? (swap_total_kib - swap_free_kib) : 0ull) * kKibToGib;
    info.rss_anon_gib = double(rss_anon_kib) * kKibToGib;
    info.rss_file_gib = double(rss_file_kib) * kKibToGib;
    return info;
}

void handle_signal(int) {
    // A second SIGINT/SIGTERM while shutting down exits at once (async-signal-safe).
    if (g_shutdown.exchange(true)) ::_exit(130);
    const int fd = g_listen_fd.exchange(-1);
    if (fd >= 0) {
        ::shutdown(fd, SHUT_RDWR);
        ::close(fd);
    }
}

uint64_t unix_now_sec() {
    return uint64_t(std::chrono::duration_cast<std::chrono::seconds>(
                        std::chrono::system_clock::now().time_since_epoch())
                        .count());
}

std::string make_req_id(const char* prefix) {
    static std::atomic<uint64_t> seq{1};
    const uint64_t id = seq.fetch_add(1u, std::memory_order_relaxed);
    return std::string(prefix) + "-" + std::to_string(unix_now_sec()) + "-" + std::to_string(id);
}

bool send_all(int fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        const ssize_t n = ::send(fd, data + off, len - off, MSG_NOSIGNAL);
        if (n <= 0) return false;
        off += size_t(n);
    }
    return true;
}

bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

// Per-thread validated Origin (empty = no CORS headers; never wildcard).
thread_local std::string g_cors_origin;
std::string cors_response_headers() {
    if (g_cors_origin.empty()) return "";
    return "Access-Control-Allow-Origin: " + g_cors_origin + "\r\nVary: Origin\r\n";
}

void send_json_response(int fd, int status, const char* reason, const std::string& body) {
    std::ostringstream hdr;
    hdr << "HTTP/1.1 " << status << " " << reason << "\r\n"
        << "Content-Type: application/json\r\n"
        << "X-Content-Type-Options: nosniff\r\n"
        << cors_response_headers()
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n";
    const std::string h = hdr.str();
    send_str(fd, h);
    send_str(fd, body);
}

bool send_sse_headers(int fd) {
    const std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "X-Accel-Buffering: no\r\n"
        "X-Content-Type-Options: nosniff\r\n"
        + cors_response_headers() +
        "Connection: close\r\n\r\n";
    return send_str(fd, hdr);
}


// ---------------------------------------------------------------- telemetry
// In-memory activity and log rings backing the embedded dashboard.
namespace tel {

struct Activity {
    uint64_t id = 0;
    uint64_t timestamp = 0;
    std::string model;
    int slot = 0;
    int slot_span = 1;
    bool stream = false;
    bool mtp = false;
    bool has_image = false;
    uint64_t prompt_tokens = 0;
    uint64_t cached_tokens = 0;
    uint64_t completion_tokens = 0;
    double prompt_ms = 0.0;
    double decode_ms = 0.0;
    double prompt_tps = 0.0;
    double decode_tps = 0.0;
    double mtp_tok_per_round = 0.0;
    double mtp_draft_ms = 0.0;
    double mtp_verify_ms = 0.0;
    double mtp_round_ms = 0.0;   // MTP: measured whole-round wall time
    std::string finish_reason;
};

struct LogLine { std::string ts, level, msg; };

inline std::mutex& mu() { static std::mutex m; return m; }
inline std::deque<Activity>& activity() { static std::deque<Activity> a; return a; }
inline std::deque<LogLine>& logs() { static std::deque<LogLine> l; return l; }
inline uint64_t& seq() { static uint64_t v = 0; return v; }

inline std::string now_ts() {
    const auto t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    char buf[32];
    std::strftime(buf, sizeof buf, "%H:%M:%S", std::localtime(&t));
    return std::string(buf);
}

inline void log(const std::string& level, const std::string& msg) {
    std::lock_guard<std::mutex> lk(mu());
    logs().push_back({now_ts(), level, msg});
    while (logs().size() > 500) logs().pop_front();
}

inline void record(const Activity& a) {
    std::lock_guard<std::mutex> lk(mu());
    activity().push_front(a);
    while (activity().size() > 500) activity().pop_back();
}

}  // namespace tel

struct HttpRequest {
    std::string method;
    std::string path;
    std::map<std::string, std::string> headers;
    std::string body;
};

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    }
    return s;
}

// 1 = ok, 0 = closed/bad, -1 = read timeout (clean close/408, no busy loop).
int read_http_request(int fd, HttpRequest& req) {
    std::string buf;
    buf.reserve(4096);
    char tmp[4096];
    size_t header_end = std::string::npos;
    const auto recv_step = [fd](char* p, size_t n) -> ssize_t {  // -2 on timeout
        for (;;) {
            const ssize_t r = ::recv(fd, p, n, 0);
            if (r < 0 && errno == EINTR) continue;
            if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return -2;
            return r;
        }
    };

    while (header_end == std::string::npos) {
        const ssize_t n = recv_step(tmp, sizeof(tmp));
        if (n == -2) return -1;
        if (n <= 0) return 0;
        buf.append(tmp, size_t(n));
        header_end = buf.find("\r\n\r\n");
        if (buf.size() > (1ull << 20) && header_end == std::string::npos) return 0;
    }

    const std::string hdr_block = buf.substr(0, header_end);
    std::istringstream iss(hdr_block);
    std::string line;
    if (!std::getline(iss, line)) return 0;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    {
        std::istringstream rl(line);
        std::string version;
        if (!(rl >> req.method >> req.path >> version)) return 0;
        const size_t q = req.path.find('?');
        if (q != std::string::npos) req.path.resize(q);
    }

    size_t content_length = 0;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string k = to_lower_ascii(line.substr(0, colon));
        std::string v = line.substr(colon + 1);
        while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
        req.headers[k] = v;
        if (k == "content-length") {
            content_length = std::stoull(v);
        }
    }

    req.body = buf.substr(header_end + 4u);
    if (content_length > (64ull << 20)) return 0; // 64 MiB request cap
    while (req.body.size() < content_length) {
        const size_t need = std::min<size_t>(sizeof(tmp), content_length - req.body.size());
        const ssize_t n = recv_step(tmp, need);
        if (n == -2) return -1;
        if (n <= 0) return 0;
        req.body.append(tmp, size_t(n));
    }
    if (req.body.size() > content_length) req.body.resize(content_length);
    return 1;
}

bool prompt_ends_in_think(const Tokenizer& tok, const std::vector<uint32_t>& ids) {
    const size_t n = ids.size();
    const size_t start = (n > 4u) ? (n - 4u) : 0u;
    bool open = false;
    for (size_t i = start; i < n; ++i) {
        const std::string& t = tok.token_text(ids[i]);
        if (t.find("<think>") != std::string::npos) open = true;
        if (t.find("</think>") != std::string::npos) open = false;
    }
    return open;
}

// Qwen4 / FlashNext chat template with thinking enabled opens `<think>\n` in the prompt
// or emits `<think>` in output; detect if prompt ends inside `<think>`.
// When `split_tool_call` is true (request provided tools), also close `<think>` if the
// model emits `<tool_call>` directly without an explicit `</think>` tag so the tool call
// is parsed instead of swallowed into reasoning_content.
// Largest cut <= `cut` that does not split a UTF-8 sequence (never moves past a lead byte),
// so text held back for tag lookahead never leaves half a code point in an emitted SSE event.
size_t utf8_cut(const std::string& s, size_t cut) {
    while (cut > 0 && cut < s.size() && (static_cast<unsigned char>(s[cut]) & 0xC0u) == 0x80u) --cut;
    return cut;
}

struct ThinkSplitter {
    bool in_think = false;
    bool think_closed = false;
    bool split_tool_call = false;
    std::string pending;

    explicit ThinkSplitter(bool starts_in_think = false, bool split_tool_call_in = false)
        : in_think(starts_in_think), split_tool_call(split_tool_call_in) {}

    void feed(const std::string& piece, std::string& out_reason, std::string& out_text) {
        pending += piece;
        for (;;) {
            if (!in_think && !think_closed) {
                const size_t p = pending.find("<think>");
                if (p != std::string::npos) {
                    if (p > 0) out_text.append(pending, 0, p);
                    pending.erase(0, p + 7u);
                    in_think = true;
                    continue;
                }
                // Hold trailing partial "<think" prefix (up to 6 chars)
                const size_t keep = std::min<size_t>(6u, pending.size());
                const size_t cut = utf8_cut(pending, pending.size() - keep);
                if (cut > 0) {
                    out_text.append(pending, 0, cut);
                    pending.erase(0, cut);
                }
                break;
            } else if (in_think) {
                const size_t p_end = pending.find("</think>");
                const size_t p_tc = split_tool_call ? pending.find("<tool_call>") : std::string::npos;
                if (p_end != std::string::npos && (p_tc == std::string::npos || p_end < p_tc)) {
                    if (p_end > 0) out_reason.append(pending, 0, p_end);
                    pending.erase(0, p_end + 8u);
                    in_think = false;
                    think_closed = true;
                    // Strip leading newline right after </think>
                    while (!pending.empty() && (pending.front() == '\n' || pending.front() == '\r')) {
                        pending.erase(pending.begin());
                    }
                    continue;
                }
                if (p_tc != std::string::npos) {
                    if (p_tc > 0) out_reason.append(pending, 0, p_tc);
                    pending.erase(0, p_tc);
                    in_think = false;
                    think_closed = true;
                    continue;
                }
                const size_t hold = split_tool_call ? 10u : 7u;
                const size_t keep = std::min<size_t>(hold, pending.size());
                const size_t cut = utf8_cut(pending, pending.size() - keep);
                if (cut > 0) {
                    out_reason.append(pending, 0, cut);
                    pending.erase(0, cut);
                }
                break;
            } else {
                out_text += pending;
                pending.clear();
                break;
            }
        }
    }

    void flush(std::string& out_reason, std::string& out_text) {
        if (pending.empty()) return;
        if (in_think) out_reason += pending;
        else out_text += pending;
        pending.clear();
    }
};

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string args_json;
};

std::string trim_single_edge_newlines(const std::string& s) {
    size_t a = 0, b = s.size();
    if (a < b && s[a] == '\r') ++a;
    if (a < b && s[a] == '\n') ++a;
    if (b > a && s[b - 1] == '\n') --b;
    if (b > a && s[b - 1] == '\r') --b;
    return s.substr(a, b - a);
}

std::string extract_tool_calls(const std::string& text, std::vector<ParsedToolCall>& out) {
    std::string clean;
    size_t cur = 0;
    while (cur < text.size()) {
        const size_t open = text.find("<tool_call>", cur);
        if (open == std::string::npos) {
            clean.append(text, cur, text.size() - cur);
            break;
        }
        clean.append(text, cur, open - cur);
        const size_t body_start = open + 11u;
        const size_t close = text.find("</tool_call>", body_start);
        const size_t body_end = (close == std::string::npos) ? text.size() : close;
        const std::string block = text.substr(body_start, body_end - body_start);

        ParsedToolCall tc{};
        tc.id = make_req_id("call");
        bool parsed = false;

        // Format A: Qwen4 / FlashNext XML `<function=NAME><parameter=KEY>VAL</parameter></function>`
        const size_t fn_pos = block.find("<function=");
        if (fn_pos != std::string::npos) {
            const size_t fn_gt = block.find('>', fn_pos + 10u);
            if (fn_gt != std::string::npos) {
                tc.name = block.substr(fn_pos + 10u, fn_gt - (fn_pos + 10u));
                json::Object args_obj;
                size_t pcur = fn_gt + 1u;
                while (true) {
                    const size_t pp = block.find("<parameter=", pcur);
                    if (pp == std::string::npos) break;
                    const size_t pgt = block.find('>', pp + 11u);
                    if (pgt == std::string::npos) break;
                    const std::string pname = block.substr(pp + 11u, pgt - (pp + 11u));
                    const size_t pend = block.find("</parameter>", pgt + 1u);
                    if (pend == std::string::npos) break;
                    const std::string pval = trim_single_edge_newlines(block.substr(pgt + 1u, pend - (pgt + 1u)));
                    // Preserve JSON numbers/bools/objects/arrays when valid JSON, else string
                    try {
                        args_obj[pname] = json::parse(pval);
                    } catch (...) {
                        args_obj[pname] = json::Value(pval);
                    }
                    pcur = pend + 12u;
                }
                tc.args_json = json::dump(args_obj);
                parsed = !tc.name.empty();
            }
        }

        // Format B: JSON `{"name": "...", "arguments": {...}}`
        if (!parsed) {
            try {
                const json::Value j = json::parse(block);
                if (j.is_object() && j.find("name")) {
                    tc.name = j.find("name")->as_string();
                    if (const auto* av = j.find("arguments")) {
                        tc.args_json = av->is_string() ? av->as_string() : json::dump(*av);
                    } else {
                        tc.args_json = "{}";
                    }
                    parsed = !tc.name.empty();
                }
            } catch (...) {}
        }

        if (parsed) {
            out.push_back(std::move(tc));
        } else {
            // Leave unrecognized markup in text
            clean.append(text, open, (close == std::string::npos ? text.size() : close + 12u) - open);
        }
        cur = (close == std::string::npos) ? text.size() : (close + 12u);
    }
    if (!out.empty()) {
        while (!clean.empty() && (clean.back() == '\n' || clean.back() == '\r' || clean.back() == ' ')) {
            clean.pop_back();
        }
    }
    return clean;
}

void parse_openai_tool_calls_to_msg(const json::Value* tcs_val, ChatMessage& cm) {
    if (!tcs_val || !tcs_val->is_array()) return;
    for (const auto& tcv : tcs_val->as_array()) {
        if (!tcv.is_object()) continue;
        ToolCall tc{};
        if (const auto* idv = tcv.find("id")) tc.id = idv->as_string();
        const json::Value* fn = tcv.find("function");
        const json::Value* src = (fn && fn->is_object()) ? fn : &tcv;
        if (const auto* nv = src->find("name")) tc.name = nv->as_string();
        if (const auto* av = src->find("arguments")) {
            json::Value aobj;
            bool ok = false;
            if (av->is_object()) { aobj = *av; ok = true; }
            else if (av->is_string()) {
                try { aobj = json::parse(av->as_string()); ok = aobj.is_object(); } catch (...) {}
            }
            if (ok) {
                for (const auto& [k, v] : aobj.as_object()) {
                    tc.arguments.push_back(ToolCallArg{k, v.is_string() ? v.as_string() : json::dump(v)});
                }
            }
        }
        if (!tc.name.empty()) cm.tool_calls.push_back(std::move(tc));
    }
}

struct StreamChannel {
    struct Event {
        bool        done = false;
        int32_t     tok_id = -1;
        std::string piece;
        InferSummary summary{};
    };
    // Backpressure: past kCoalesceAt queued events, new pieces are appended to the last queued
    // piece (bounded event count); past kMaxQueuedBytes of undelivered text the client is
    // considered stuck and push_piece() returns false (the caller cancels the request).
    static constexpr size_t kCoalesceAt = 256;
    static constexpr size_t kMaxQueuedBytes = 8u << 20;

    std::mutex              mu;
    std::condition_variable cv;
    std::deque<Event>       q;
    size_t                  queued_bytes = 0;

    bool push_piece(int32_t id, const std::string& piece) {
        {
            std::lock_guard<std::mutex> lk(mu);
            if (queued_bytes + piece.size() > kMaxQueuedBytes) return false;
            queued_bytes += piece.size();
            if (q.size() >= kCoalesceAt && !q.back().done) {
                q.back().piece += piece;
                q.back().tok_id = id;
            } else {
                q.push_back(Event{false, id, piece, {}});
            }
        }
        cv.notify_one();
        return true;
    }

    void push_done(const InferSummary& sum) {
        {
            std::lock_guard<std::mutex> lk(mu);
            q.push_back(Event{true, -1, {}, sum});
        }
        cv.notify_one();
    }

    bool take_immediate_error(InferSummary& out) {
        std::lock_guard<std::mutex> lk(mu);
        if (!q.empty() && q.front().done && q.front().summary.finish_reason == "error") {
            out = std::move(q.front().summary);
            q.pop_front();
            return true;
        }
        return false;
    }

    bool pop_for(std::chrono::milliseconds timeout, Event& out) {
        std::unique_lock<std::mutex> lk(mu);
        if (!cv.wait_for(lk, timeout, [&]() { return !q.empty(); })) return false;
        out = std::move(q.front());
        q.pop_front();
        queued_bytes -= std::min(queued_bytes, out.piece.size());
        return true;
    }

    // Wait up to `timeout` for at least one event, then drain ALL events that are
    // immediately available under the same lock. Lets an SSE handler serialize a
    // whole wakeup's tokens into one contiguous buffer and issue one send().
    bool pop_batch_for(std::chrono::milliseconds timeout, std::vector<Event>& out) {
        out.clear();
        std::unique_lock<std::mutex> lk(mu);
        if (!cv.wait_for(lk, timeout, [&]() { return !q.empty(); })) return false;
        while (!q.empty()) {
            out.push_back(std::move(q.front()));
            q.pop_front();
            queued_bytes -= std::min(queued_bytes, out.back().piece.size());
        }
        return true;
    }
};

// Scheduler callbacks feed the channel; a stuck client (queue overflow) cancels its request.
// The request is held weakly so the callbacks do not keep it alive in a cycle.
void wire_request(const std::shared_ptr<InferRequest>& req, const std::shared_ptr<StreamChannel>& ch) {
    std::weak_ptr<InferRequest> wr = req;
    req->on_piece = [ch, wr](int32_t id, const std::string& piece) {
        if (!ch->push_piece(id, piece)) {
            if (auto r = wr.lock()) r->cancelled.store(true);
        }
    };
    req->on_done = [ch](const InferSummary& sum) { ch->push_done(sum); };
}

// Non-blocking probe: true once the peer has closed (EOF) or the socket has failed.
bool client_disconnected(int fd) {
    char b = 0;
    const ssize_t n = ::recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) return true;
    if (n < 0) return !(errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR);
    return false; // pipelined bytes: still connected
}

constexpr auto kPollTick = std::chrono::milliseconds(50);
constexpr auto kSseKeepaliveEvery = std::chrono::seconds(8);

// Waits for the next scheduler event in 50 ms ticks, probing the client socket each tick so a
// disconnect cancels the request (and frees its slot) within ~one tick. When `keepalive` is
// set, it is called once the wire has been idle for 8 s. Returns false when the request was
// cancelled (client gone or keepalive send failed); the caller just returns.
bool wait_event(StreamChannel& ch, int fd, InferRequest& req, StreamChannel::Event& ev,
                std::chrono::steady_clock::time_point* last_wire,
                const std::function<bool()>& keepalive) {
    for (;;) {
        if (ch.pop_for(kPollTick, ev)) return true;
        if (client_disconnected(fd)) {
            req.cancelled.store(true);
            return false;
        }
        if (keepalive && last_wire &&
            std::chrono::steady_clock::now() - *last_wire >= kSseKeepaliveEvery) {
            if (!keepalive()) {
                req.cancelled.store(true);
                return false;
            }
            *last_wire = std::chrono::steady_clock::now();
        }
    }
}

// Batched variant: returns the next event batch (all events ready at wakeup).
bool wait_event_batch(StreamChannel& ch, int fd, InferRequest& req,
                      std::vector<StreamChannel::Event>& evs,
                      std::chrono::steady_clock::time_point* last_wire,
                      const std::function<bool()>& keepalive) {
    for (;;) {
        if (ch.pop_batch_for(kPollTick, evs)) return true;
        if (client_disconnected(fd)) {
            req.cancelled.store(true);
            return false;
        }
        if (keepalive && last_wire &&
            std::chrono::steady_clock::now() - *last_wire >= kSseKeepaliveEvery) {
            if (!keepalive()) {
                req.cancelled.store(true);
                return false;
            }
            *last_wire = std::chrono::steady_clock::now();
        }
    }
}

// HTTP 400 for a prompt that can never fit the per-slot context (checked before queueing).
bool reject_if_over_context(int fd, const Engine& engine, const InferRequest& req, bool anthropic) {
    const uint64_t n = req.prompt_tokens.size();
    const uint64_t max_ctx = engine.max_ctx_tokens();
    if (n <= max_ctx) return false;
    const std::string msg = "prompt is " + std::to_string(n) + " tokens, which exceeds the " +
                            std::to_string(max_ctx) + "-token context of this server";
    if (anthropic) {
        send_json_response(fd, 400, "Bad Request",
                           json::dump(json::Object{{"type", "error"},
                                                   {"error", json::Object{{"type", "invalid_request_error"},
                                                                          {"message", msg}}}}));
    } else {
        send_json_response(fd, 400, "Bad Request",
                           json::dump(json::Object{{"error", json::Object{
                               {"message", msg}, {"type", "invalid_request_error"},
                               {"code", "context_length_exceeded"}}}}));
    }
    return true;
}

std::string extract_content_text(const json::Value* v) {
    if (!v) return "";
    if (v->is_string()) return v->as_string();
    if (v->is_array()) {
        std::string out;
        for (const auto& item : v->as_array()) {
            if (item.is_string()) {
                out += item.as_string();
            } else if (item.is_object()) {
                if (const auto* t = item.find("text")) out += t->as_string();
            }
        }
        return out;
    }
    return "";
}

ReasoningEffort parse_effort(const std::string& s, ChatTemplate tmpl) {
    const std::string l = to_lower_ascii(s);
    if (l == "off" || l == "none" || l == "disabled") return ReasoningEffort::Off;
    if (l == "low") return ReasoningEffort::Low;
    if (l == "medium") {
        return (tmpl == ChatTemplate::FlashNext) ? ReasoningEffort::Medium : ReasoningEffort::High;
    }
    if (l == "xhigh") return ReasoningEffort::XHigh;
    return ReasoningEffort::High;
}

void apply_chat_thinking_options(const json::Value& body, ChatOptions& copts) {
    copts.reasoning_effort = ReasoningEffort::High;
    copts.preserve_thinking = true;
    auto apply_obj = [&](const json::Value& obj) {
        if (!obj.is_object()) return;
        if (const auto* re = obj.find("reasoning_effort"); re && re->is_string()) {
            copts.reasoning_effort = parse_effort(re->as_string(), copts.chat_template);
        }
        if (const auto* r = obj.find("reasoning"); r && r->is_object()) {
            if (const auto* ef = r->find("effort"); ef && ef->is_string()) {
                copts.reasoning_effort = parse_effort(ef->as_string(), copts.chat_template);
            }
        }
        if (const auto* th = obj.find("thinking"); th && th->is_object()) {
            if (const auto* tp = th->find("type"); tp && tp->is_string()) {
                const std::string l = to_lower_ascii(tp->as_string());
                if (l == "disabled") copts.reasoning_effort = ReasoningEffort::Off;
                else if (l == "enabled" && copts.reasoning_effort == ReasoningEffort::Off) {
                    copts.reasoning_effort = ReasoningEffort::High;
                }
            }
        }
        if (const auto* et = obj.find("enable_thinking"); et && et->is_bool()) {
            if (!et->as_bool()) copts.reasoning_effort = ReasoningEffort::Off;
            else if (copts.reasoning_effort == ReasoningEffort::Off) {
                copts.reasoning_effort = ReasoningEffort::High;
            }
        }
        if (const auto* pt = obj.find("preserve_thinking"); pt && pt->is_bool()) {
            copts.preserve_thinking = pt->as_bool();
        }
    };
    apply_obj(body);
    if (const auto* ctk = body.find("chat_template_kwargs"); ctk && ctk->is_object()) {
        apply_obj(*ctk);
    }
}

std::vector<uint8_t> decode_base64(const std::string& b64) {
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
    std::vector<uint8_t> out;
    out.reserve((b64.size() * 3u) / 4u);
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char c : b64) {
        if (c == '=') break;
        const int8_t v = kDec[c];
        if (v < 0) continue; // ignore whitespace
        acc = (acc << 6) | uint32_t(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(uint8_t((acc >> bits) & 0xFFu));
        }
    }
    return out;
}

// Base64 cap checked on encoded length before decoding allocates.
constexpr size_t kMaxDecodedImageBytes = 32u << 20;  // 32 MiB
std::vector<uint8_t> decode_base64_capped(const std::string& b64) {
    if (b64.size() > ((kMaxDecodedImageBytes + 2u) / 3u) * 4u + 8u) throw std::runtime_error("image data too large");
    return decode_base64(b64);
}

// file:// images are denied unless inside --image-root; errors name no paths.
RawImage load_image_from_url_or_b64(const std::string& url, const std::string& image_root,
                                    uint64_t max_image_pixels) {
    if (url.rfind("data:", 0) == 0) {
        const size_t comma = url.find(',');
        if (comma == std::string::npos) throw std::runtime_error("invalid data: image URI");
        const std::vector<uint8_t> bytes = decode_base64_capped(url.substr(comma + 1u));
        return load_image_memory(bytes.data(), bytes.size(), max_image_pixels);
    }
    if (url.rfind("file://", 0) == 0) {
        std::string path = url.substr(7u);
        if (path.rfind("localhost/", 0) == 0) path = path.substr(9u);  // file://localhost/<abs>
        std::string resolved;
        if (!http_security::resolve_image_path(image_root, path, resolved))
            throw std::runtime_error("file image_url is not allowed");
        return load_image_file(resolved, max_image_pixels);
    }
    throw std::runtime_error("unsupported image_url scheme (expected data:...;base64,...)");
}

struct ServerContext {
    Engine*        engine = nullptr;
    Tokenizer*     tok = nullptr;
    PrefixCache*   pcache = nullptr;
    VisionEncoder* vision = nullptr;
    Scheduler*     sched = nullptr;
    ChatTemplate   chat_tmpl = ChatTemplate::Qwen4;
    std::string    model_alias;
    uint32_t       default_max_tokens = 2048;
    std::string    kv_type_name = "bf16";
    uint32_t       max_slots = 1;
    bool           vision_enabled = false;
    // Trust boundary (http_security): empty api_key/image_root = feature off.
    std::string bound_host = "127.0.0.1", api_key, image_root;
    std::vector<std::string> allow_hosts, cors_origins;
    uint64_t max_image_pixels = 0;  // 0 = loader default
    int read_timeout_sec = 30;      // SO_RCVTIMEO; 0 = no timeout
    std::string    output_dir = "outputs";
    std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
};

// Prefill throughput over the tokens the GPU actually evaluated. prefill_ms
// excludes the prefix-cache restore, so dividing the *whole* prompt by it
// reports absurd rates (1e6 tok/s) on a cache hit that only prefills a tail.
static double prompt_tps_of(const InferSummary& s) {
    const uint64_t evaluated = s.prompt_tokens > s.cached_tokens ? s.prompt_tokens - s.cached_tokens : 0;
    return s.prefill_ms > 0.0 ? double(evaluated) * 1000.0 / s.prefill_ms : 0.0;
}

static json::Object timings_json(const ServerContext& ctx, const InferSummary& s, const SpeculativeStats& spec0) {
    const double ttft_ms = s.restore_ms + s.prefill_ms;
    const double decode_tps = s.decode_ms > 0.0 ? double(s.generated_tokens) * 1000.0 / s.decode_ms : 0.0;
    const double prompt_tps = prompt_tps_of(s);
    json::Object t{
        {"restore_ms", s.restore_ms},
        {"prefill_ms", s.prefill_ms},
        {"decode_ms", s.decode_ms},
        {"ttft_ms", ttft_ms},
        {"decode_tps", decode_tps},
        {"prompt_tps", prompt_tps},
        {"cached_tokens", double(s.cached_tokens)},
        {"prompt_tokens", double(s.prompt_tokens)},
        {"completion_tokens", double(s.generated_tokens)},
    };
    if (ctx.engine && (ctx.engine->has_mtp() || ctx.engine->has_dflash2())) {
        const SpeculativeStats spec1 = ctx.sched ? ctx.sched->speculative_stats() : SpeculativeStats{};
        const uint64_t drounds = spec1.rounds - spec0.rounds;
        t["spec_used"] = true;
        t["spec_tok_per_round"] = drounds > 0
            ? double(spec1.emitted_tokens - spec0.emitted_tokens) / double(drounds) : 0.0;
    } else {
        t["spec_used"] = false;
        t["spec_tok_per_round"] = 0.0;
    }
    return t;
}

static void record_activity(const ServerContext& ctx, const InferSummary& s, bool streamed, bool has_image,
                            const SpeculativeStats& spec0) {
    tel::Activity a;
    a.id = ++tel::seq();
    a.timestamp = uint64_t(std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
    a.model = ctx.model_alias;
    a.stream = streamed;
    a.has_image = has_image;
    const SpeculativeStats spec1 = ctx.sched ? ctx.sched->speculative_stats() : SpeculativeStats{};
    const uint64_t drounds = spec1.rounds - spec0.rounds;
    a.mtp = ctx.engine ? (ctx.engine->has_mtp() || ctx.engine->has_dflash2()) : false;
    if (drounds > 0) {
        a.mtp_tok_per_round = double(spec1.emitted_tokens - spec0.emitted_tokens) / double(drounds);
        a.mtp_draft_ms = (spec1.draft_ms - spec0.draft_ms) / double(drounds);
        a.mtp_verify_ms = (spec1.verify_ms - spec0.verify_ms) / double(drounds);
    }
    const uint64_t dtimed = spec1.timed_rounds - spec0.timed_rounds;
    if (dtimed > 0) {
        a.mtp_round_ms = (spec1.round_ms - spec0.round_ms) / double(dtimed);
    }
    a.prompt_tokens = s.prompt_tokens;
    a.cached_tokens = s.cached_tokens;
    a.completion_tokens = s.generated_tokens;
    a.prompt_ms = s.prefill_ms;
    a.decode_ms = s.decode_ms;
    a.prompt_tps = prompt_tps_of(s);
    a.decode_tps = s.decode_ms > 0.0 ? double(s.generated_tokens) * 1000.0 / s.decode_ms : 0.0;
    a.finish_reason = s.finish_reason;
    tel::record(a);
    tel::log(a.finish_reason == "error" ? "error" : "info",
            "req " + std::to_string(a.id) + " · " + std::to_string(a.prompt_tokens) + "p/"
            + std::to_string(a.completion_tokens) + "g · " + std::to_string(int(a.decode_tps)) + " tok/s · "
            + a.finish_reason);
}

void parse_sampling_params(const json::Value& body, kern::SampleParams& sp, uint32_t& max_tokens,
                           std::vector<std::string>& stops) {
    if (const auto* v = body.find("temperature")) sp.temperature = float(v->as_double(0.0));
    if (const auto* v = body.find("top_k")) sp.top_k = int32_t(v->as_int(0));
    if (const auto* v = body.find("top_p")) sp.top_p = float(v->as_double(1.0));
    if (const auto* v = body.find("min_p")) sp.min_p = float(v->as_double(0.0));
    if (const auto* v = body.find("presence_penalty")) sp.presence_penalty = float(v->as_double(0.0));
    if (const auto* v = body.find("seed")) sp.seed = uint64_t(v->as_int(1234));
    if (const auto* v = body.find("max_tokens")) {
        max_tokens = uint32_t(std::max<int64_t>(1, v->as_int(int64_t(max_tokens))));
    } else if (const auto* v2 = body.find("max_completion_tokens")) {
        max_tokens = uint32_t(std::max<int64_t>(1, v2->as_int(int64_t(max_tokens))));
    }
    if (const auto* sv = body.find("stop")) {
        if (sv->is_string() && !sv->as_string().empty()) stops.push_back(sv->as_string());
        else if (sv->is_array()) {
            for (const auto& item : sv->as_array()) {
                if (item.is_string() && !item.as_string().empty()) stops.push_back(item.as_string());
            }
        }
    }
    if (const auto* sv = body.find("stop_sequences"); sv && sv->is_array()) {
        for (const auto& item : sv->as_array()) {
            if (item.is_string() && !item.as_string().empty()) stops.push_back(item.as_string());
        }
    }
}

void handle_openai_chat(int fd, const ServerContext& ctx, const json::Value& body) {
    const SpeculativeStats spec0 = ctx.sched ? ctx.sched->speculative_stats() : SpeculativeStats{};
    const auto* msgs_val = body.find("messages");
    if (!msgs_val || !msgs_val->is_array() || msgs_val->as_array().empty()) {
        send_json_response(fd, 400, "Bad Request",
                           json::dump(json::Object{{"error", json::Object{{"message", "missing messages array"}}}}));
        return;
    }

    std::vector<ChatMessage> msgs;
    std::vector<PreprocessedImage> req_images;
    for (const auto& mv : msgs_val->as_array()) {
        if (!mv.is_object()) continue;
        ChatMessage cm{};
        const std::string role = mv.find("role") ? to_lower_ascii(mv.find("role")->as_string()) : "user";
        if (role == "system") cm.role = ChatRole::System;
        else if (role == "developer") cm.role = (ctx.chat_tmpl == ChatTemplate::Qwen4) ? ChatRole::Developer : ChatRole::System;
        else if (role == "assistant") cm.role = ChatRole::Assistant;
        else if (role == "tool") cm.role = ChatRole::Tool;
        else cm.role = ChatRole::User;
        const auto* cv = mv.find("content");
        cm.content = extract_content_text(cv);
        if (cv && cv->is_array()) {
            for (const auto& part : cv->as_array()) {
                if (!part.is_object()) continue;
                const std::string ptype = part.find("type") ? part.find("type")->as_string() : "";
                if (ptype == "image_url") {
                    if (!ctx.vision) throw std::runtime_error("image_url requires starting ember-server with --mmproj");
                    const auto* iu = part.find("image_url");
                    const std::string url = (iu && iu->is_object() && iu->find("url"))
                        ? iu->find("url")->as_string()
                        : (iu && iu->is_string() ? iu->as_string() : "");
                    PreprocessedImage pre = preprocess_image(load_image_from_url_or_b64(url, ctx.image_root, ctx.max_image_pixels), ctx.vision->spec());
                    const uint32_t sm = ctx.vision->spec().spatial_merge_size;
                    cm.image_token_counts.push_back(pre.grid_t * (pre.grid_h / sm) * (pre.grid_w / sm));
                    req_images.push_back(std::move(pre));
                }
            }
        }
        if (const auto* rc = mv.find("reasoning_content")) cm.reasoning_content = rc->as_string();
        if (const auto* tid = mv.find("tool_call_id")) cm.tool_call_id = tid->as_string();
        parse_openai_tool_calls_to_msg(mv.find("tool_calls"), cm);
        msgs.push_back(std::move(cm));
    }

    ChatOptions copts{};
    copts.chat_template = ctx.chat_tmpl;
    apply_chat_thinking_options(body, copts);
    if (const auto* tv = body.find("tools"); tv && tv->is_array()) {
        for (const auto& titem : tv->as_array()) {
            ChatTool ct{};
            ct.raw_json = json::dump(titem);
            copts.tools.push_back(std::move(ct));
        }
    }

    std::vector<uint32_t> prompt_u32 = format_chat(*ctx.tok, msgs, copts);
    auto req = std::make_shared<InferRequest>();
    req->prompt_tokens.reserve(prompt_u32.size());
    for (uint32_t id : prompt_u32) req->prompt_tokens.push_back(int32_t(id));
    req->images = std::move(req_images);
    const bool has_image = !req->images.empty();
    req->max_tokens = ctx.default_max_tokens;
    parse_sampling_params(body, req->sample, req->max_tokens, req->stop_sequences);

    const bool stream = body.find("stream") ? body.find("stream")->as_bool(false) : false;
    const std::string cid = make_req_id("chatcmpl");
    const uint64_t created = unix_now_sec();

    auto ch = std::make_shared<StreamChannel>();
    if (reject_if_over_context(fd, *ctx.engine, *req, /*anthropic=*/false)) return;
    wire_request(req, ch);
    ctx.sched->submit(req);

    const bool starts_in_think =
        (copts.reasoning_effort != ReasoningEffort::Off) && prompt_ends_in_think(*ctx.tok, prompt_u32);
    ThinkSplitter splitter(starts_in_think, !copts.tools.empty());

    if (stream) {
        InferSummary imm_err{};
        if (ch->take_immediate_error(imm_err)) {
            const bool is_busy = imm_err.error.rfind("busy", 0) == 0;
            const int status = is_busy ? 503 : 500;
            const char* reason = is_busy ? "Service Unavailable" : "Internal Server Error";
            send_json_response(fd, status, reason,
                json::dump(json::Object{{"error", json::Object{
                    {"message", imm_err.error.empty() ? "scheduler error" : imm_err.error},
                    {"type", is_busy ? "server_busy" : "server_error"}}}}));
            return;
        }
        if (!send_sse_headers(fd)) {
            req->cancelled.store(true);
            return;
        }
        // Direct string-buffer SSE serializer: the hot per-token delta chunks are
        // appended straight into `wire_buf` (no json::Object map + dump) and all
        // tokens drained in one wakeup are flushed with a single send().
        const char* const kChatHead = "data: {\"choices\":[{\"delta\":{";
        std::string chat_tail;
        chat_tail.reserve(192);
        chat_tail += "},\"finish_reason\":null,\"index\":0}],\"created\":";
        chat_tail += std::to_string(created);
        chat_tail += ",\"id\":";
        json::append_escaped(chat_tail, cid);
        chat_tail += ",\"model\":";
        json::append_escaped(chat_tail, ctx.model_alias);
        chat_tail += ",\"object\":\"chat.completion.chunk\"}\n\n";
        std::string wire_buf;
        wire_buf.reserve(1024 + chat_tail.size());
        auto flush_wire = [&]() -> bool {
            if (wire_buf.empty()) return true;
            const bool ok = send_str(fd, wire_buf);
            wire_buf.clear();
            return ok;
        };

        // Emit initial assistant role delta
        wire_buf += kChatHead;
        wire_buf += "\"role\":\"assistant\"";
        wire_buf += chat_tail;
        if (!flush_wire()) {
            req->cancelled.store(true);
            return;
        }

        const bool has_tools = !copts.tools.empty();
        bool in_tool_call = false;
        std::string tool_buf;
        std::string tc_pending;
        auto last_wire = std::chrono::steady_clock::now();
        constexpr auto kKeepaliveInterval = std::chrono::seconds(8);

        auto send_openai_keepalive = [&]() -> bool {
            std::string kb;
            kb.reserve(64 + chat_tail.size());
            kb += kChatHead;
            kb += chat_tail;
            last_wire = std::chrono::steady_clock::now();
            return send_str(fd, kb);
        };

        auto append_json_sse = [&](const json::Value& v) {
            wire_buf += "data: ";
            json::dump_to(v, wire_buf);
            wire_buf += "\n\n";
        };

        auto emit_openai_text = [&](const std::string& r_delta, const std::string& t_delta) -> bool {
            std::string emit_t;
            if (!t_delta.empty()) {
                if (!has_tools) {
                    emit_t = t_delta;
                } else if (in_tool_call) {
                    tool_buf += t_delta;
                } else {
                    tc_pending += t_delta;
                    const size_t p = tc_pending.find("<tool_call>");
                    if (p != std::string::npos) {
                        if (p > 0) emit_t.append(tc_pending, 0, p);
                        tool_buf.append(tc_pending, p, tc_pending.size() - p);
                        tc_pending.clear();
                        in_tool_call = true;
                    } else {
                        const size_t keep = std::min<size_t>(10u, tc_pending.size());
                        const size_t cut = utf8_cut(tc_pending, tc_pending.size() - keep);
                        if (cut > 0) {
                            emit_t.append(tc_pending, 0, cut);
                            tc_pending.erase(0, cut);
                        }
                    }
                }
            }
            if (r_delta.empty() && emit_t.empty()) {
                if (std::chrono::steady_clock::now() - last_wire >= kKeepaliveInterval) {
                    wire_buf += kChatHead;
                    wire_buf += chat_tail;
                    last_wire = std::chrono::steady_clock::now();
                }
                return true;
            }
            wire_buf += kChatHead;
            bool first = true;
            // Field order matches json::dump (Object is std::map): content before reasoning_content.
            if (!emit_t.empty()) {
                wire_buf += "\"content\":";
                json::append_escaped(wire_buf, emit_t);
                first = false;
            }
            if (!r_delta.empty()) {
                if (!first) wire_buf.push_back(',');
                wire_buf += "\"reasoning_content\":";
                json::append_escaped(wire_buf, r_delta);
            }
            wire_buf += chat_tail;
            last_wire = std::chrono::steady_clock::now();
            return true;
        };

        std::vector<StreamChannel::Event> evs;
        evs.reserve(16);
        for (;;) {
            if (!wait_event_batch(*ch, fd, *req, evs, &last_wire, send_openai_keepalive)) return;
            bool done_seen = false;
            for (auto& ev : evs) {
                if (!ev.done) {
                    std::string r_delta, t_delta;
                    splitter.feed(ev.piece, r_delta, t_delta);
                    if (!emit_openai_text(r_delta, t_delta)) {
                        req->cancelled.store(true);
                        return;
                    }
                } else {
                    std::string r_delta, t_delta;
                    splitter.flush(r_delta, t_delta);
                    emit_openai_text(r_delta, t_delta);
                    if (!tc_pending.empty()) {
                        json::Object chunk{
                            {"id", cid}, {"object", "chat.completion.chunk"}, {"created", created},
                            {"model", ctx.model_alias},
                            {"choices", json::Array{json::Object{
                                {"index", 0}, {"delta", json::Object{{"content", tc_pending}}}, {"finish_reason", nullptr}
                            }}}
                        };
                        append_json_sse(chunk);
                    }
                    std::string finish_r = ev.summary.finish_reason;
                    if (!tool_buf.empty()) {
                        std::vector<ParsedToolCall> tcs;
                        const std::string leftover = extract_tool_calls(tool_buf, tcs);
                        if (!leftover.empty()) {
                            json::Object chunk{
                                {"id", cid}, {"object", "chat.completion.chunk"}, {"created", created},
                                {"model", ctx.model_alias},
                                {"choices", json::Array{json::Object{
                                    {"index", 0}, {"delta", json::Object{{"content", leftover}}}, {"finish_reason", nullptr}
                                }}}
                            };
                            append_json_sse(chunk);
                        }
                        if (!tcs.empty()) {
                            finish_r = "tool_calls";
                            json::Array tc_arr;
                            for (size_t idx = 0; idx < tcs.size(); ++idx) {
                                tc_arr.push_back(json::Object{
                                    {"index", uint64_t(idx)},
                                    {"id", tcs[idx].id},
                                    {"type", "function"},
                                    {"function", json::Object{{"name", tcs[idx].name}, {"arguments", tcs[idx].args_json}}}
                                });
                            }
                            json::Object chunk{
                                {"id", cid}, {"object", "chat.completion.chunk"}, {"created", created},
                                {"model", ctx.model_alias},
                                {"choices", json::Array{json::Object{
                                    {"index", 0}, {"delta", json::Object{{"tool_calls", std::move(tc_arr)}}}, {"finish_reason", nullptr}
                                }}}
                            };
                            append_json_sse(chunk);
                        }
                    }
                    json::Object final_chunk{
                        {"id", cid}, {"object", "chat.completion.chunk"}, {"created", created},
                        {"model", ctx.model_alias},
                        {"choices", json::Array{json::Object{
                            {"index", 0}, {"delta", json::Object{}}, {"finish_reason", finish_r}
                        }}},
                        {"usage", json::Object{
                            {"prompt_tokens", ev.summary.prompt_tokens},
                            {"completion_tokens", ev.summary.generated_tokens},
                            {"total_tokens", ev.summary.prompt_tokens + ev.summary.generated_tokens},
                            {"prompt_tokens_details", json::Object{{"cached_tokens", ev.summary.cached_tokens}}}
                        }},
                        {"timings", timings_json(ctx, ev.summary, spec0)}
                    };
                    append_json_sse(final_chunk);
                    record_activity(ctx, ev.summary, true, has_image, spec0);
                    wire_buf += "data: [DONE]\n\n";
                    done_seen = true;
                    break;
                }
            }
            if (!flush_wire()) {
                req->cancelled.store(true);
                return;
            }
            if (done_seen) break;
        }
    } else {
        std::string full_reason, full_text;
        InferSummary summary{};
        for (;;) {
            StreamChannel::Event ev{};
            if (!wait_event(*ch, fd, *req, ev, nullptr, nullptr)) return;
            if (!ev.done) {
                splitter.feed(ev.piece, full_reason, full_text);
            } else {
                splitter.flush(full_reason, full_text);
                summary = ev.summary;
                break;
            }
        }
        if (summary.finish_reason == "error") {
            send_json_response(fd, 500, "Internal Server Error",
                               json::dump(json::Object{{"error", json::Object{{"message", summary.error}}}}));
            return;
        }
        std::vector<ParsedToolCall> tcs;
        std::string finish_r = summary.finish_reason;
        if (!copts.tools.empty()) {
            full_text = extract_tool_calls(full_text, tcs);
        }
        json::Object msg{{"role", "assistant"}, {"content", full_text}};
        if (!full_reason.empty()) msg["reasoning_content"] = full_reason;
        if (!tcs.empty()) {
            finish_r = "tool_calls";
            json::Array tc_arr;
            for (const auto& tc : tcs) {
                tc_arr.push_back(json::Object{
                    {"id", tc.id},
                    {"type", "function"},
                    {"function", json::Object{{"name", tc.name}, {"arguments", tc.args_json}}}
                });
            }
            msg["tool_calls"] = std::move(tc_arr);
        }
        json::Object resp{
            {"id", cid}, {"object", "chat.completion"}, {"created", created},
            {"model", ctx.model_alias},
            {"choices", json::Array{json::Object{
                {"index", 0}, {"message", std::move(msg)}, {"finish_reason", finish_r}
            }}},
            {"usage", json::Object{
                {"prompt_tokens", summary.prompt_tokens},
                {"completion_tokens", summary.generated_tokens},
                {"total_tokens", summary.prompt_tokens + summary.generated_tokens},
                {"prompt_tokens_details", json::Object{{"cached_tokens", summary.cached_tokens}}}
            }},
            {"timings", timings_json(ctx, summary, spec0)}
        };
        record_activity(ctx, summary, false, has_image, spec0);
        send_json_response(fd, 200, "OK", json::dump(resp));
    }
}

void handle_openai_completions(int fd, const ServerContext& ctx, const json::Value& body) {
    const auto* pv = body.find("prompt");
    if (!pv || !pv->is_string() || pv->as_string().empty()) {
        send_json_response(fd, 400, "Bad Request",
                           json::dump(json::Object{{"error", json::Object{{"message", "missing prompt"}}}}));
        return;
    }
    const std::vector<uint32_t> prompt_u32 = ctx.tok->encode(pv->as_string(), /*parse_special=*/true);
    auto req = std::make_shared<InferRequest>();
    req->prompt_tokens.reserve(prompt_u32.size());
    for (uint32_t id : prompt_u32) req->prompt_tokens.push_back(int32_t(id));
    req->max_tokens = ctx.default_max_tokens;
    parse_sampling_params(body, req->sample, req->max_tokens, req->stop_sequences);

    const bool stream = body.find("stream") ? body.find("stream")->as_bool(false) : false;
    const std::string cid = make_req_id("cmpl");
    const uint64_t created = unix_now_sec();

    auto ch = std::make_shared<StreamChannel>();
    if (reject_if_over_context(fd, *ctx.engine, *req, /*anthropic=*/false)) return;
    wire_request(req, ch);
    ctx.sched->submit(req);

    if (stream) {
        InferSummary imm_err{};
        if (ch->take_immediate_error(imm_err)) {
            const bool is_busy = imm_err.error.rfind("busy", 0) == 0;
            const int status = is_busy ? 503 : 500;
            const char* reason = is_busy ? "Service Unavailable" : "Internal Server Error";
            send_json_response(fd, status, reason,
                json::dump(json::Object{{"error", json::Object{
                    {"message", imm_err.error.empty() ? "scheduler error" : imm_err.error},
                    {"type", is_busy ? "server_busy" : "server_error"}}}}));
            return;
        }
        if (!send_sse_headers(fd)) { req->cancelled.store(true); return; }
        // Direct string-buffer SSE serializer for per-token text chunks (batching
        // all tokens drained per wakeup into one send()); field order matches
        // json::dump's sorted Object output.
        const char* const kCompletionsHead =
            "data: {\"choices\":[{\"finish_reason\":null,\"index\":0,\"text\":";
        std::string cmpl_tail;
        cmpl_tail.reserve(160);
        cmpl_tail += "}],\"created\":";
        cmpl_tail += std::to_string(created);
        cmpl_tail += ",\"id\":";
        json::append_escaped(cmpl_tail, cid);
        cmpl_tail += ",\"model\":";
        json::append_escaped(cmpl_tail, ctx.model_alias);
        cmpl_tail += ",\"object\":\"text_completion\"}\n\n";
        std::string wire_buf;
        wire_buf.reserve(1024 + cmpl_tail.size());
        auto last_wire = std::chrono::steady_clock::now();
        const std::function<bool()> sse_comment = [&]() { return send_str(fd, ": keepalive\n\n"); };
        std::vector<StreamChannel::Event> evs;
        evs.reserve(16);
        for (;;) {
            if (!wait_event_batch(*ch, fd, *req, evs, &last_wire, sse_comment)) return;
            last_wire = std::chrono::steady_clock::now();
            auto flush_wire = [&]() -> bool {
                if (wire_buf.empty()) return true;
                const bool ok = send_str(fd, wire_buf);
                wire_buf.clear();
                return ok;
            };
            bool done_seen = false;
            for (auto& ev : evs) {
                if (!ev.done) {
                    wire_buf += kCompletionsHead;
                    json::append_escaped(wire_buf, ev.piece);
                    wire_buf += cmpl_tail;
                } else {
                    json::Object final_chunk{
                        {"id", cid}, {"object", "text_completion"}, {"created", created},
                        {"model", ctx.model_alias},
                        {"choices", json::Array{json::Object{
                            {"index", 0}, {"text", ""}, {"finish_reason", ev.summary.finish_reason}
                        }}}
                    };
                    wire_buf += "data: ";
                    json::dump_to(final_chunk, wire_buf);
                    wire_buf += "\n\n";
                    wire_buf += "data: [DONE]\n\n";
                    done_seen = true;
                    break;
                }
            }
            if (!flush_wire()) {
                req->cancelled.store(true);
                return;
            }
            if (done_seen) break;
        }
    } else {
        std::string text;
        InferSummary summary{};
        for (;;) {
            StreamChannel::Event ev{};
            if (!wait_event(*ch, fd, *req, ev, nullptr, nullptr)) return;
            if (!ev.done) text += ev.piece;
            else { summary = ev.summary; break; }
        }
        json::Object resp{
            {"id", cid}, {"object", "text_completion"}, {"created", created},
            {"model", ctx.model_alias},
            {"choices", json::Array{json::Object{
                {"index", 0}, {"text", text}, {"finish_reason", summary.finish_reason}
            }}},
            {"usage", json::Object{
                {"prompt_tokens", summary.prompt_tokens},
                {"completion_tokens", summary.generated_tokens},
                {"total_tokens", summary.prompt_tokens + summary.generated_tokens},
                {"prompt_tokens_details", json::Object{{"cached_tokens", summary.cached_tokens}}}
            }}
        };
        send_json_response(fd, 200, "OK", json::dump(resp));
    }
}

void handle_anthropic_messages(int fd, const ServerContext& ctx, const json::Value& body) {
    const auto* msgs_val = body.find("messages");
    if (!msgs_val || !msgs_val->is_array() || msgs_val->as_array().empty()) {
        send_json_response(fd, 400, "Bad Request",
                           json::dump(json::Object{{"type", "error"},
                                                   {"error", json::Object{{"type", "invalid_request_error"},
                                                                          {"message", "missing messages"}}}}));
        return;
    }

    std::vector<ChatMessage> msgs;
    std::vector<PreprocessedImage> req_images;
    if (const auto* sys = body.find("system")) {
        const std::string stext = extract_content_text(sys);
        if (!stext.empty()) msgs.push_back(ChatMessage{ChatRole::System, stext, {}, {}, {}, {}, {}});
    }
    for (const auto& mv : msgs_val->as_array()) {
        if (!mv.is_object()) continue;
        const std::string role = mv.find("role") ? to_lower_ascii(mv.find("role")->as_string()) : "user";
        const auto* cv = mv.find("content");
        if (cv && cv->is_array()) {
            ChatMessage cm{};
            cm.role = (role == "assistant") ? ChatRole::Assistant : ChatRole::User;
            std::vector<ChatMessage> tool_results;
            for (const auto& blk : cv->as_array()) {
                if (!blk.is_object()) continue;
                const std::string btype = blk.find("type") ? blk.find("type")->as_string() : "";
                if (btype == "text" && blk.find("text")) {
                    if (!cm.content.empty()) cm.content += "\n";
                    cm.content += blk.find("text")->as_string();
                } else if (btype == "image") {
                    if (!ctx.vision) throw std::runtime_error("image block requires starting ember-server with --mmproj");
                    const auto* src = blk.find("source");
                    if (!src || !src->is_object() || !src->find("data")) {
                        throw std::runtime_error("Anthropic image block missing source.data");
                    }
                    const std::vector<uint8_t> bytes = decode_base64_capped(src->find("data")->as_string());
                    PreprocessedImage pre = preprocess_image(load_image_memory(bytes.data(), bytes.size(), ctx.max_image_pixels), ctx.vision->spec());
                    const uint32_t sm = ctx.vision->spec().spatial_merge_size;
                    cm.image_token_counts.push_back(pre.grid_t * (pre.grid_h / sm) * (pre.grid_w / sm));
                    req_images.push_back(std::move(pre));
                } else if (btype == "thinking" && blk.find("thinking")) {
                    if (!cm.reasoning_content.empty()) cm.reasoning_content += "\n";
                    cm.reasoning_content += blk.find("thinking")->as_string();
                } else if (btype == "tool_use" && blk.find("name")) {
                    ToolCall tc{};
                    tc.name = blk.find("name")->as_string();
                    if (const auto* idv = blk.find("id")) tc.id = idv->as_string();
                    if (const auto* inv = blk.find("input"); inv && inv->is_object()) {
                        for (const auto& [k, v] : inv->as_object()) {
                            tc.arguments.push_back(ToolCallArg{k, v.is_string() ? v.as_string() : json::dump(v)});
                        }
                    }
                    cm.tool_calls.push_back(std::move(tc));
                } else if (btype == "tool_result") {
                    ChatMessage tm{};
                    tm.role = ChatRole::Tool;
                    if (const auto* tid = blk.find("tool_use_id")) tm.tool_call_id = tid->as_string();
                    tm.content = extract_content_text(blk.find("content"));
                    tool_results.push_back(std::move(tm));
                }
            }
            if (!tool_results.empty() && cm.content.empty() && cm.tool_calls.empty()) {
                for (auto& tm : tool_results) msgs.push_back(std::move(tm));
            } else {
                msgs.push_back(std::move(cm));
                for (auto& tm : tool_results) msgs.push_back(std::move(tm));
            }
        } else {
            ChatMessage cm{};
            cm.role = (role == "assistant") ? ChatRole::Assistant : ChatRole::User;
            cm.content = extract_content_text(cv);
            msgs.push_back(std::move(cm));
        }
    }

    ChatOptions copts{};
    copts.chat_template = ctx.chat_tmpl;
    apply_chat_thinking_options(body, copts);
    if (const auto* tv = body.find("tools"); tv && tv->is_array()) {
        for (const auto& titem : tv->as_array()) {
            if (!titem.is_object() || !titem.find("name")) continue;
            json::Object fn{{"name", titem.find("name")->as_string()}};
            if (const auto* d = titem.find("description")) fn["description"] = *d;
            if (const auto* s = titem.find("input_schema")) fn["parameters"] = *s;
            ChatTool ct{};
            ct.raw_json = json::dump(json::Object{{"type", "function"}, {"function", std::move(fn)}});
            copts.tools.push_back(std::move(ct));
        }
    }

    std::vector<uint32_t> prompt_u32 = format_chat(*ctx.tok, msgs, copts);
    auto req = std::make_shared<InferRequest>();
    req->prompt_tokens.reserve(prompt_u32.size());
    for (uint32_t id : prompt_u32) req->prompt_tokens.push_back(int32_t(id));
    req->images = std::move(req_images);
    req->max_tokens = ctx.default_max_tokens;
    parse_sampling_params(body, req->sample, req->max_tokens, req->stop_sequences);

    const bool stream = body.find("stream") ? body.find("stream")->as_bool(false) : false;
    const std::string mid = make_req_id("msg");

    auto ch = std::make_shared<StreamChannel>();
    if (reject_if_over_context(fd, *ctx.engine, *req, /*anthropic=*/true)) return;
    wire_request(req, ch);
    ctx.sched->submit(req);

    const bool starts_in_think =
        (copts.reasoning_effort != ReasoningEffort::Off) && prompt_ends_in_think(*ctx.tok, prompt_u32);
    ThinkSplitter splitter(starts_in_think, !copts.tools.empty());

    if (stream) {
        InferSummary imm_err{};
        if (ch->take_immediate_error(imm_err)) {
            const bool is_busy = imm_err.error.rfind("busy", 0) == 0;
            const int status = is_busy ? 503 : 500;
            const char* reason = is_busy ? "Service Unavailable" : "Internal Server Error";
            send_json_response(fd, status, reason,
                json::dump(json::Object{
                    {"type", "error"},
                    {"error", json::Object{
                        {"type", is_busy ? "overloaded_error" : "api_error"},
                        {"message", imm_err.error.empty() ? "scheduler error" : imm_err.error}}}}));
            return;
        }
        if (!send_sse_headers(fd)) { req->cancelled.store(true); return; }
        std::string wire_buf;
        wire_buf.reserve(2048);
        auto flush_wire = [&]() -> bool {
            if (wire_buf.empty()) return true;
            const bool ok = send_str(fd, wire_buf);
            wire_buf.clear();
            return ok;
        };
        auto send_ev = [&](const char* ev_name, const json::Value& data) -> bool {
            wire_buf += "event: ";
            wire_buf += ev_name;
            wire_buf += "\ndata: ";
            json::dump_to(data, wire_buf);
            wire_buf += "\n\n";
            return true;
        };

        json::Object mstart{
            {"type", "message_start"},
            {"message", json::Object{
                {"id", mid}, {"type", "message"}, {"role", "assistant"}, {"model", ctx.model_alias},
                {"content", json::Array{}}, {"stop_reason", nullptr},
                {"usage", json::Object{{"input_tokens", uint64_t(prompt_u32.size())}, {"output_tokens", 0}}}
            }}
        };
        if (!send_ev("message_start", mstart) || !flush_wire()) {
            req->cancelled.store(true);
            return;
        }

        int cur_block = -1; // 0=thinking, 1=text
        int block_idx = 0;
        auto ensure_block = [&](int kind) -> bool {
            if (cur_block == kind) return true;
            if (cur_block >= 0) {
                if (!send_ev("content_block_stop", json::Object{{"type", "content_block_stop"}, {"index", block_idx}})) {
                    return false;
                }
                ++block_idx;
            }
            cur_block = kind;
            json::Object cb = (kind == 0)
                ? json::Object{{"type", "thinking"}, {"thinking", ""}}
                : json::Object{{"type", "text"}, {"text", ""}};
            return send_ev("content_block_start",
                           json::Object{{"type", "content_block_start"}, {"index", block_idx}, {"content_block", std::move(cb)}});
        };

        const bool has_tools = !copts.tools.empty();
        bool in_tool_call = false;
        std::string tool_buf;
        std::string tc_pending;
        auto last_wire = std::chrono::steady_clock::now();
        constexpr auto kKeepaliveInterval = std::chrono::seconds(8);

        auto send_anth_ping = [&]() -> bool {
            last_wire = std::chrono::steady_clock::now();
            return send_ev("ping", json::Object{{"type", "ping"}});
        };
        // Keepalive callback from the idle wait loop: no token batch is being
        // assembled there (wire_buf is empty), so send the ping immediately.
        auto send_anth_ping_now = [&]() -> bool {
            last_wire = std::chrono::steady_clock::now();
            send_ev("ping", json::Object{{"type", "ping"}});
            return flush_wire();
        };

        auto emit_anth_text = [&](const std::string& t_delta) -> bool {
            if (t_delta.empty()) {
                if (std::chrono::steady_clock::now() - last_wire >= kKeepaliveInterval) {
                    return send_anth_ping();
                }
                return true;
            }
            std::string emit_t;
            if (!has_tools) {
                emit_t = t_delta;
            } else if (in_tool_call) {
                tool_buf += t_delta;
            } else {
                tc_pending += t_delta;
                const size_t p = tc_pending.find("<tool_call>");
                if (p != std::string::npos) {
                    if (p > 0) emit_t.append(tc_pending, 0, p);
                    tool_buf.append(tc_pending, p, tc_pending.size() - p);
                    tc_pending.clear();
                    in_tool_call = true;
                } else {
                    const size_t keep = std::min<size_t>(10u, tc_pending.size());
                    const size_t cut = utf8_cut(tc_pending, tc_pending.size() - keep);
                    if (cut > 0) {
                        emit_t.append(tc_pending, 0, cut);
                        tc_pending.erase(0, cut);
                    }
                }
            }
            if (emit_t.empty()) {
                if (std::chrono::steady_clock::now() - last_wire >= kKeepaliveInterval) {
                    return send_anth_ping();
                }
                return true;
            }
            last_wire = std::chrono::steady_clock::now();
            return ensure_block(1) && send_ev("content_block_delta", json::Object{
                {"type", "content_block_delta"}, {"index", block_idx},
                {"delta", json::Object{{"type", "text_delta"}, {"text", emit_t}}}});
        };

        std::vector<StreamChannel::Event> evs;
        evs.reserve(16);
        for (;;) {
            if (!wait_event_batch(*ch, fd, *req, evs, &last_wire, send_anth_ping_now)) return;
            bool done_seen = false;
            for (auto& ev : evs) {
                if (!ev.done) {
                    std::string r_delta, t_delta;
                    splitter.feed(ev.piece, r_delta, t_delta);
                    if (!r_delta.empty()) {
                        last_wire = std::chrono::steady_clock::now();
                        if (!ensure_block(0) ||
                            !send_ev("content_block_delta", json::Object{
                                {"type", "content_block_delta"}, {"index", block_idx},
                                {"delta", json::Object{{"type", "thinking_delta"}, {"thinking", r_delta}}}})) {
                            req->cancelled.store(true);
                            return;
                        }
                    }
                    if (!emit_anth_text(t_delta)) {
                        req->cancelled.store(true);
                        return;
                    }
                } else {
                    std::string r_delta, t_delta;
                    splitter.flush(r_delta, t_delta);
                    if (!r_delta.empty() && ensure_block(0)) {
                        send_ev("content_block_delta", json::Object{
                            {"type", "content_block_delta"}, {"index", block_idx},
                            {"delta", json::Object{{"type", "thinking_delta"}, {"thinking", r_delta}}}});
                    }
                    emit_anth_text(t_delta);
                    if (!tc_pending.empty() && ensure_block(1)) {
                        send_ev("content_block_delta", json::Object{
                            {"type", "content_block_delta"}, {"index", block_idx},
                            {"delta", json::Object{{"type", "text_delta"}, {"text", tc_pending}}}});
                    }
                    std::string stop_r = (ev.summary.finish_reason == "stop") ? "end_turn" : "max_tokens";
                    std::vector<ParsedToolCall> tcs;
                    if (!tool_buf.empty()) {
                        const std::string leftover = extract_tool_calls(tool_buf, tcs);
                        if (!leftover.empty() && ensure_block(1)) {
                            send_ev("content_block_delta", json::Object{
                                {"type", "content_block_delta"}, {"index", block_idx},
                                {"delta", json::Object{{"type", "text_delta"}, {"text", leftover}}}});
                        }
                    }
                    if (cur_block >= 0) {
                        send_ev("content_block_stop", json::Object{{"type", "content_block_stop"}, {"index", block_idx}});
                        ++block_idx;
                        cur_block = -1;
                    }
                    if (!tcs.empty()) {
                        stop_r = "tool_use";
                        for (const auto& tc : tcs) {
                            send_ev("content_block_start", json::Object{
                                {"type", "content_block_start"}, {"index", block_idx},
                                {"content_block", json::Object{
                                    {"type", "tool_use"}, {"id", tc.id}, {"name", tc.name}, {"input", json::Object{}}
                                }}
                            });
                            send_ev("content_block_delta", json::Object{
                                {"type", "content_block_delta"}, {"index", block_idx},
                                {"delta", json::Object{{"type", "input_json_delta"}, {"partial_json", tc.args_json}}}
                            });
                            send_ev("content_block_stop", json::Object{{"type", "content_block_stop"}, {"index", block_idx}});
                            ++block_idx;
                        }
                    }
                    send_ev("message_delta", json::Object{
                        {"type", "message_delta"},
                        {"delta", json::Object{{"stop_reason", stop_r}, {"stop_sequence", nullptr}}},
                        {"usage", json::Object{
                            {"output_tokens", ev.summary.generated_tokens},
                            {"cache_read_input_tokens", ev.summary.cached_tokens}
                        }}
                    });
                    send_ev("message_stop", json::Object{{"type", "message_stop"}});
                    done_seen = true;
                    break;
                }
            }
            if (!flush_wire()) {
                req->cancelled.store(true);
                return;
            }
            if (done_seen) break;
        }
    } else {
        std::string full_reason, full_text;
        InferSummary summary{};
        for (;;) {
            StreamChannel::Event ev{};
            if (!wait_event(*ch, fd, *req, ev, nullptr, nullptr)) return;
            if (!ev.done) splitter.feed(ev.piece, full_reason, full_text);
            else { splitter.flush(full_reason, full_text); summary = ev.summary; break; }
        }
        std::vector<ParsedToolCall> tcs;
        if (!copts.tools.empty()) full_text = extract_tool_calls(full_text, tcs);
        json::Array content;
        if (!full_reason.empty()) content.push_back(json::Object{{"type", "thinking"}, {"thinking", full_reason}});
        if (!full_text.empty() || tcs.empty()) content.push_back(json::Object{{"type", "text"}, {"text", full_text}});
        for (const auto& tc : tcs) {
            json::Value in_obj = json::Object{};
            try { in_obj = json::parse(tc.args_json); } catch (...) {}
            content.push_back(json::Object{
                {"type", "tool_use"}, {"id", tc.id}, {"name", tc.name}, {"input", std::move(in_obj)}
            });
        }
        const std::string stop_r = !tcs.empty()
            ? "tool_use"
            : ((summary.finish_reason == "stop") ? "end_turn" : "max_tokens");
        json::Object resp{
            {"id", mid}, {"type", "message"}, {"role", "assistant"}, {"model", ctx.model_alias},
            {"content", std::move(content)}, {"stop_reason", stop_r}, {"stop_sequence", nullptr},
            {"usage", json::Object{
                {"input_tokens", summary.prompt_tokens},
                {"output_tokens", summary.generated_tokens},
                {"cache_read_input_tokens", summary.cached_tokens}
            }}
        };
        send_json_response(fd, 200, "OK", json::dump(resp));
    }
}

void handle_client(int fd, const ServerContext* ctx) {
    // g_active_clients was incremented and fd registered in g_client_fds by the accept loop.
    // Unregister BEFORE ::close(fd) so fd reuse can never race with shutdown().
    struct ActiveGuard {
        int fd;
        ~ActiveGuard() {
            {
                std::lock_guard<std::mutex> lk(g_client_fds_mu);
                g_client_fds.erase(fd);
            }
            ::close(fd);
            g_active_clients.fetch_sub(1);
        }
    } active_guard{fd};
    try {
        HttpRequest req;
        const auto reject = [fd](int status, const char* reason, const char* msg) {
            send_json_response(fd, status, reason, json::dump(json::Object{{"error", json::Object{{"message", msg}}}}));
        };
        const int read_rc = read_http_request(fd, req);
        if (read_rc == -1) { reject(408, "Request Timeout", "request timeout"); return; }
        if (read_rc != 1) { tel::log("warn", "bad request read"); return; }
        const auto header = [&req](const char* name) -> std::string {
            const auto it = req.headers.find(name);
            return it == req.headers.end() ? std::string() : it->second;
        };
        // CORS: echo Origin only when configured; set before any rejection.
        const std::string origin = header("origin");
        g_cors_origin = http_security::origin_allowed(origin, ctx->cors_origins) ? origin : "";
        // Host check (DNS-rebinding guard) before routing; reverse proxies
        // need their public hostname listed via --allow-host.
        if (!http_security::host_allowed(header("host"), ctx->bound_host, ctx->allow_hosts)) {
            std::cerr << "[ember-server] rejected request with disallowed Host header\n";
            reject(403, "Forbidden", "forbidden host");
            return;
        }
        if (req.path != "/health" && req.path != "/api/activity" && req.path != "/api/logs"
            && req.path.rfind("/outputs/", 0) != 0) {
            tel::log("debug", req.method + " " + req.path);
        }
        if (req.method == "OPTIONS") {
            if (g_cors_origin.empty()) {
                reject(403, "Forbidden", "forbidden origin");
            } else {
                const std::string resp =
                    "HTTP/1.1 204 No Content\r\n"
                    + cors_response_headers() +
                    "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version\r\n"
                    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                    "Connection: close\r\n\r\n";
                send_str(fd, resp);
            }
            return;
        }
        // CSRF guard on non-OPTIONS browser requests: if an Origin header is
        // present, require it to be either explicitly allowlisted via
        // --cors-origin or same-origin with the validated Host header.
        if (!origin.empty() && g_cors_origin.empty()
            && !http_security::origin_is_same_host(origin, header("host"))) {
            std::cerr << "[ember-server] rejected request with disallowed Origin header\n";
            reject(403, "Forbidden", "forbidden origin");
            return;
        }
        // API key on every non-OPTIONS route (preflight carries no credentials
        // by design, so it is exempt above). Unset key = no change.
        if (!http_security::api_key_ok(ctx->api_key, header("authorization"), header("x-api-key"))) {
            std::cerr << "[ember-server] rejected request with missing/invalid API key\n";
            reject(401, "Unauthorized", "unauthorized");
            return;
        }

        if (req.method == "GET" && (req.path == "/" || req.path == "/index.html")) {
            send_str(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n"
                         "X-Content-Type-Options: nosniff\r\n"
                         "Cache-Control: no-store\r\nConnection: close\r\n\r\n");
            send_str(fd, ember::kIndexHtml);
            return;
        }
        if (req.method == "GET" && req.path == "/logo.svg") {
            send_str(fd, "HTTP/1.1 200 OK\r\nContent-Type: image/svg+xml\r\n"
                         "X-Content-Type-Options: nosniff\r\n"
                         "Cache-Control: max-age=86400\r\nConnection: close\r\n\r\n");
            send_str(fd, ember::kLogo);
            return;
        }
        if (req.method == "GET" && (req.path == "/icon.svg" || req.path == "/favicon.svg")) {
            send_str(fd, "HTTP/1.1 200 OK\r\nContent-Type: image/svg+xml\r\n"
                         "X-Content-Type-Options: nosniff\r\n"
                         "Cache-Control: max-age=86400\r\nConnection: close\r\n\r\n");
            send_str(fd, ember::kIconSvg);
            return;
        }
        if (req.method == "GET" && req.path == "/health") {
            // Snapshot all scheduler-owned metrics under ONE scheduler lock.
            Scheduler::HealthSnapshot hs{};
            if (ctx->sched) hs = ctx->sched->health_snapshot();
            const SchedulerStats& st = hs.stats;
            uint64_t vfree = 0, vtotal = 0;
            if (ctx->engine) ctx->engine->device().vram_usage(vfree, vtotal);
            const double gib = 1024.0 * 1024.0 * 1024.0;
            const double vram_used = double(vtotal - vfree) / gib;
            const double vram_total = double(vtotal) / gib;
            const double vision_gib = ctx->vision ? double(ctx->vision->vram_bytes()) / gib : 0.0;
            const double llm_gib = std::max(0.0, vram_used - vision_gib);
            const auto uptime_s = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::steady_clock::now() - ctx->started).count();
            const ember::rt::DeviceInfo dinfo =
                ctx->engine ? ctx->engine->device().info() : ember::rt::DeviceInfo{};
            const char* draft_mode = "off";
            if (ctx->engine) {
                draft_mode = ctx->engine->has_dflash2() ? "dflash2"
                           : ctx->engine->has_mtp()     ? "mtp" : "off";
            }
            const auto& slots = hs.slots;
            json::Array kv_spans_json, span_ctx_json, waiting_expand_json;
            for (uint32_t v : hs.kv_spans) kv_spans_json.push_back(double(v));
            for (const auto& si : slots) {
                span_ctx_json.push_back(double(si.span_ctx));
                waiting_expand_json.push_back(si.waiting_expand);
            }
            const uint64_t kv_pool_tokens =
                ctx->engine ? ctx->engine->kv_pool_tokens() : 0ull;
            const uint64_t kv_default_span =
                ctx->engine ? ctx->engine->kv_span_tokens() : 0ull;
            const uint32_t kv_unit_tokens =
                ctx->sched ? hs.kv_unit_tokens
                           : (ctx->engine ? ctx->engine->kv_unit_tokens() : 0u);
            const uint32_t kv_used_units = ctx->sched ? hs.kv_used_units : 0u;
            const uint64_t kv_free_tokens = ctx->sched ? hs.free_kv_tokens : 0ull;
            const char* kv_unit =
                (kv_unit_tokens == 256u) ? "page" : "segment";
            // Phase 3 host-memory telemetry: effective total budget (engine plan;
            // falls back to the configured GiB when no plan was recorded), the
            // trunk+MTP host KV reservation, the cold-expert host store, and
            // whether that store is anonymous (actual store state when hybrid,
            // otherwise the configured intent).
            double host_budget_gib = 0.0, host_kv_gib = 0.0, host_cold_gib = 0.0;
            bool host_cold_anon = false;
            bool host_cold_mlocked = false;
            double host_pinned_gib = 0.0;
            const char* ngram_io = "none";
            if (ctx->engine) {
                host_budget_gib = double(ctx->engine->expert_host_budget_bytes()) / gib;
                if (host_budget_gib == 0.0)
                    host_budget_gib = ctx->engine->config().host_budget_gib;
                host_kv_gib = double(ctx->engine->host_kv_bytes()) / gib;
                host_cold_gib = double(ctx->engine->expert_cold_host_bytes()) / gib;
                host_cold_anon = ctx->engine->is_hybrid()
                    ? ctx->engine->expert_cold_store_anon()
                    : ctx->engine->config().host_cold_anon;
                host_cold_mlocked = ctx->engine->expert_cold_store_mlocked();
                host_pinned_gib = double(ctx->engine->host_pinned_bytes()) / gib;
                if (const char* nb = ctx->engine->ngram_io_backend()) ngram_io = nb;
            }
            const ProcMemInfo pmem = read_proc_mem_info();
            json::Array in_flight;
            double cur_pos = 0.0;
            for (const auto& si : slots) {
                if (!si.busy) continue;
                cur_pos = std::max(cur_pos, double(si.kv_position));
                const double slot_span = (kv_unit_tokens > 0u)
                    ? (double(si.span_ctx) / double(kv_unit_tokens))
                    : double(si.span_ctx);
                in_flight.push_back(json::Object{
                    {"slot", double(si.slot)},
                    {"span", slot_span},
                    {"state", si.prefilling ? "prefilling" : "decoding"},
                    {"mtp", ctx->engine ? (ctx->engine->has_mtp() || ctx->engine->has_dflash2()) : false},
                    {"id", "S" + std::to_string(si.slot)},
                    {"prompt_tokens", double(si.prompt_tokens)},
                    {"completion_tokens", double(si.generated_tokens)},
                    {"max_tokens", double(si.max_tokens)},
                    {"elapsed_ms", si.elapsed_ms}});
            }
            const SpeculativeStats& spec = hs.speculative;
            const double spec_rounds = double(spec.rounds);
            const uint32_t sparse_pages = ctx->engine ? ctx->engine->spec().indexer_top_k : 0u;
            send_json_response(fd, 200, "OK",
                               json::dump(json::Object{
                                   {"status", "ok"},
                                   {"version", EMBER_VERSION},
                                   {"git_sha", EMBER_GIT_SHA},
                                   {"model", ctx->model_alias},
                                   {"busy", st.requests_active > 0},
                                   {"max_ctx", ctx->engine ? ctx->engine->max_ctx_tokens() : 0},
                                   {"max_slots", double(ctx->max_slots)},
                                   {"kv_type", ctx->kv_type_name},
                                   {"mtp", ctx->engine ? ctx->engine->has_mtp() : false},
                                   {"vision", ctx->vision_enabled},
                                   {"vision_elastic", ctx->vision ? ctx->vision->is_elastic() : false},
                                   {"sparse_pages", double(sparse_pages)},
                                   {"active_requests", st.requests_active},
                                   {"queued_requests", st.requests_queued},
                                   {"in_flight", std::move(in_flight)},
                                   {"cur_pos", cur_pos},
                                   {"spec_rounds", spec_rounds},
                                   {"spec_acceptance", spec.acceptance_rate()},
                                   {"spec_accept_len", spec.acceptance_length()},
                                   {"spec_draft_ms", spec_rounds > 0 ? spec.draft_ms / spec_rounds : 0.0},
                                   {"spec_verify_ms", spec_rounds > 0 ? spec.verify_ms / spec_rounds : 0.0},
                                   {"spec_round_ms", spec.timed_rounds > 0 ? spec.round_ms / double(spec.timed_rounds) : 0.0},
                                   {"uptime_s", double(uptime_s)},
                                   {"gpu_name", dinfo.name},
                                   {"gpu_arch", dinfo.gcn_arch},
                                   {"vram_gib", vram_used},
                                   {"vram_total_gib", vram_total},
                                   {"llm_vram_gib", llm_gib},
                                   {"mtp_vram_gib", 0.0},
                                   {"vision_vram_gib", vision_gib},
                                   {"draft_mode", draft_mode},
                                   {"slot_ctx", ctx->engine ? double(ctx->engine->max_ctx_tokens()) : 0.0},
                                   {"request_max_ctx", ctx->engine ? double(ctx->engine->max_ctx_tokens()) : 0.0},
                                   {"kv_placement", ctx->engine ? std::string(ctx->engine->kv_placement()) : std::string("resident")},
                                   {"kv_pool_tokens", double(kv_pool_tokens)},
                                   {"kv_free_tokens", double(kv_free_tokens)},
                                   {"kv_used_units", double(kv_used_units)},
                                   {"kv_unit", std::string(kv_unit)},
                                   {"kv_spans", std::move(kv_spans_json)},
                                   {"span_ctx", std::move(span_ctx_json)},
                                   {"waiting_expand", std::move(waiting_expand_json)},
                                   {"default_span", double(kv_default_span)},
                                   {"used_segments", double(kv_used_units)},
                                   {"host_budget_gib", host_budget_gib},
                                   {"host_kv_gib", host_kv_gib},
                                   {"host_cold_gib", host_cold_gib},
                                   {"host_cold_anon", host_cold_anon},
                                   {"host_cold_mlocked", host_cold_mlocked},
                                   {"host_pinned_gib", host_pinned_gib},
                                   {"host_mem_avail_gib", pmem.mem_avail_gib},
                                   {"host_swap_used_gib", pmem.swap_used_gib},
                                   {"host_swap_total_gib", pmem.swap_total_gib},
                                   {"rss_anon_gib", pmem.rss_anon_gib},
                                   {"rss_file_gib", pmem.rss_file_gib},
                                   {"ngram_io", std::string(ngram_io)}}));
        } else if (req.method == "GET" && req.path == "/api/activity") {
            json::Array items;
            {
                std::lock_guard<std::mutex> lk(tel::mu());
                for (const auto& a : tel::activity()) {
                    items.push_back(json::Object{
                        {"id", a.id}, {"timestamp", a.timestamp}, {"model", a.model},
                        {"slot", a.slot}, {"slot_span", a.slot_span},
                        {"stream", a.stream}, {"mtp", a.mtp}, {"has_image", a.has_image},
                        {"prompt_tokens", a.prompt_tokens}, {"cached_tokens", a.cached_tokens},
                        {"completion_tokens", a.completion_tokens},
                        {"prompt_ms", a.prompt_ms}, {"decode_ms", a.decode_ms},
                        {"prompt_tps", a.prompt_tps}, {"decode_tps", a.decode_tps},
                        {"mtp_tok_per_round", a.mtp_tok_per_round},
                        {"mtp_draft_ms", a.mtp_draft_ms}, {"mtp_verify_ms", a.mtp_verify_ms},
                        {"mtp_round_ms", a.mtp_round_ms},
                        {"finish_reason", a.finish_reason}});
                }
            }
            send_json_response(fd, 200, "OK", json::dump(json::Object{{"items", std::move(items)}}));
        } else if (req.method == "GET" && req.path == "/api/logs") {
            json::Array lines;
            {
                std::lock_guard<std::mutex> lk(tel::mu());
                for (const auto& l : tel::logs()) {
                    lines.push_back(json::Object{{"ts", l.ts}, {"level", l.level}, {"msg", l.msg}});
                }
            }
            send_json_response(fd, 200, "OK", json::dump(json::Object{{"lines", std::move(lines)}}));
        } else if (req.method == "POST" && (req.path == "/api/clear-activity" || req.path == "/api/clear-logs")) {
            {
                std::lock_guard<std::mutex> lk(tel::mu());
                if (req.path == "/api/clear-activity") tel::activity().clear();
                else tel::logs().clear();
            }
            send_json_response(fd, 200, "OK", json::dump(json::Object{{"ok", true}}));
        } else if (req.method == "POST" && (req.path == "/api/reset-kv" || req.path == "/reset")) {
            // The worker owns the engine/HIP stream: enqueue there, never reset here.
            const bool has_sched = ctx->sched != nullptr;
            const bool reset_done = has_sched && ctx->sched->request_reset(5000);
            if (reset_done) {
                tel::log("info", "KV reset completed");
                send_json_response(fd, 200, "OK", json::dump(json::Object{{"status", "reset"}}));
            } else if (has_sched && ctx->sched->reset_failed()) {
                tel::log("error", "KV reset failed in engine");
                send_json_response(fd, 500, "Internal Server Error",
                                   json::dump(json::Object{{"status", "failed"}}));
            } else {
                tel::log("warn", "KV reset queued (not completed within timeout)");
                send_json_response(fd, 202, "Accepted", json::dump(json::Object{{"status", "queued"}}));
            }
        } else if (req.method == "GET" && req.path == "/api/outputs") {
            namespace fs = std::filesystem;
            json::Array files;
            std::error_code ec;
            const fs::path dir = fs::absolute(ctx->output_dir.empty() ? "outputs" : ctx->output_dir, ec);
            if (!ec && fs::exists(dir, ec) && fs::is_directory(dir, ec)) {
                for (const auto& de : fs::directory_iterator(dir, ec)) {
                    if (ec) break;
                    std::error_code fec;
                    if (!de.is_regular_file(fec)) continue;
                    const std::string name = de.path().filename().string();
                    const auto sz = de.file_size(fec);
                    const auto ft = de.last_write_time(fec);
                    const auto sctp = std::chrono::time_point_cast<std::chrono::seconds>(
                        ft - fs::file_time_type::clock::now() + std::chrono::system_clock::now());
                    files.push_back(json::Object{
                        {"filename", name}, {"bytes", double(sz)},
                        {"mtime", double(sctp.time_since_epoch().count())},
                        {"url", "/outputs/" + name}});
                }
            }
            json::Array presets;
            presets.push_back(json::Object{{"label", "Ember outputs"}, {"path", dir.string()}});
            send_json_response(fd, 200, "OK", json::dump(json::Object{
                {"dir", dir.string()},
                {"home_dir", ""},
                {"allow_custom_dir", false},
                {"presets", std::move(presets)},
                {"files", std::move(files)}}));
        } else if (req.method == "POST" && req.path == "/api/outputs") {
            namespace fs = std::filesystem;
            const json::Value body = json::parse(req.body);
            std::string name, content;
            if (const auto* f = body.find("filename"); f && f->is_string()) name = f->as_string();
            if (const auto* c = body.find("content"); c && c->is_string()) content = c->as_string();
            bool okname = !name.empty() && name.size() < 200
                          && name.find('/') == std::string::npos
                          && name.find("..") == std::string::npos
                          && name[0] != '.';
            if (!okname) {
                send_json_response(fd, 400, "Bad Request",
                                   json::dump(json::Object{{"error", "invalid filename"}}));
            } else {
                std::error_code ec;
                const fs::path dir = fs::absolute(ctx->output_dir.empty() ? "outputs" : ctx->output_dir, ec);
                fs::create_directories(dir, ec);
                std::FILE* fp = std::fopen((dir / name).string().c_str(), "wb");
                if (!fp) {
                    send_json_response(fd, 500, "Internal Server Error",
                                       json::dump(json::Object{{"error", "cannot write file"}}));
                } else {
                    std::fwrite(content.data(), 1, content.size(), fp);
                    std::fclose(fp);
                    send_json_response(fd, 200, "OK", json::dump(json::Object{
                        {"ok", true}, {"filename", name}, {"path", (dir / name).string()}}));
                }
            }
        } else if (req.method == "DELETE" && req.path.rfind("/api/outputs/", 0) == 0) {
            namespace fs = std::filesystem;
            const std::string name = req.path.substr(13);
            const bool okname = !name.empty() && name.find('/') == std::string::npos
                                && name.find("..") == std::string::npos;
            std::error_code ec;
            const fs::path f = fs::path(ctx->output_dir) / name;
            if (!okname || !fs::exists(f, ec)) {
                send_json_response(fd, 404, "Not Found",
                                   json::dump(json::Object{{"error", "not found"}}));
            } else {
                fs::remove(f, ec);
                send_json_response(fd, 200, "OK", json::dump(json::Object{{"ok", true}}));
            }
        } else if (req.method == "GET" && req.path.rfind("/outputs/", 0) == 0) {
            namespace fs = std::filesystem;
            const std::string name = req.path.substr(9);
            if (name.empty() || name.find('/') != std::string::npos || name.find("..") != std::string::npos) {
                send_json_response(fd, 400, "Bad Request", json::dump(json::Object{{"error", "bad name"}}));
            } else {
                std::error_code ec;
                const fs::path f = fs::path(ctx->output_dir) / name;
                if (!fs::exists(f, ec) || !fs::is_regular_file(f, ec)) {
                    send_json_response(fd, 404, "Not Found", json::dump(json::Object{{"error", "not found"}}));
                } else {
                    const auto sz = fs::file_size(f, ec);
                    std::string body;
                    body.resize(size_t(sz));
                    if (FILE* fp = std::fopen(f.string().c_str(), "rb")) {
                        const size_t rd = std::fread(body.data(), 1, body.size(), fp);
                        std::fclose(fp);
                        body.resize(rd);
                    }
                    std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\n";
                    resp += "Content-Length: " + std::to_string(body.size()) + "\r\n";
                    resp += "Connection: close\r\n\r\n";
                    resp += body;
                    send_str(fd, resp);
                }
            }
            return;
        } else if (req.method == "GET" && req.path == "/v1/models") {
            send_json_response(fd, 200, "OK",
                               json::dump(json::Object{
                                   {"object", "list"},
                                   {"data", json::Array{json::Object{
                                       {"id", ctx->model_alias},
                                       {"object", "model"},
                                       {"created", unix_now_sec()},
                                       {"owned_by", "ember"}
                                   }}}
                               }));
        } else if (req.method == "GET" && req.path == "/metrics") {
            const SchedulerStats st = ctx->sched->stats();
            json::Object m{
                {"model", ctx->model_alias},
                {"requests_total", st.requests_total},
                {"requests_active", st.requests_active},
                {"requests_queued", st.requests_queued},
                {"prompt_tokens_total", st.prompt_tokens_total},
                {"cached_tokens_total", st.cached_tokens_total},
                {"generated_tokens_total", st.generated_tokens_total},
                {"vram_slot_hits", st.vram_slot_hits},
                {"ram_cache_hits", st.ram_cache_hits},
                {"ssd_cache_hits", st.ssd_cache_hits},
                {"admission_skips", st.admission_skips},
                {"admission_holds", st.admission_holds},
                {"prefill_deferrals", st.prefill_deferrals},
                {"kv_overflow_finishes", st.kv_overflow_finishes},
                {"idle_kv_reclaims", st.idle_kv_reclaims},
                {"last_prefill_chunk", st.last_prefill_chunk},
                {"prefill_tok_s_ema", st.prefill_tok_s_ema},
                {"shared_prefix_forks", st.shared_prefix_forks},
                {"shared_prefix_pages", st.shared_prefix_pages},
                {"shared_prefix_tokens", st.shared_prefix_tokens},
                {"shared_kv_pages_live", st.shared_kv_pages_live},
                {"kv_pages_live", st.kv_pages_live},
                {"fork_waits", st.fork_waits},
                {"state_checkpoints", st.state_checkpoints},
                {"async_ssd_restores", st.async_ssd_restores},
                {"restoring_slots", st.restoring_slots},
                {"mm_prefill_chunks", st.mm_prefill_chunks},
                {"active_connections", uint64_t(std::max(0, g_active_clients.load()))},
                {"max_ctx_tokens", ctx->engine->max_ctx_tokens()},
                {"hybrid", ctx->engine->is_hybrid()},
                {"mtp", ctx->engine->has_mtp()},
                {"dflash2", ctx->engine->has_dflash2()},
                {"vision", ctx->vision != nullptr}
            };
            if (ctx->pcache) {
                m["prefix_ram_bytes"] = ctx->pcache->ram_bytes_used();
                m["prefix_ssd_bytes"] = ctx->pcache->ssd_bytes_used();
                m["prefix_ram_entries"] = uint64_t(ctx->pcache->ram_entries());
                m["prefix_ssd_entries"] = uint64_t(ctx->pcache->ssd_entries());
                m["prefix_async_io"] = ctx->pcache->async_io();
                m["prefix_io_pending_jobs"] = ctx->pcache->pending_io_jobs();
                m["prefix_io_pending_bytes"] = ctx->pcache->pending_io_bytes();
                m["prefix_io_writes"] = ctx->pcache->io_writes();
                m["prefix_io_reads"] = ctx->pcache->io_reads();
                m["prefix_io_backpressure_waits"] = ctx->pcache->io_backpressure_waits();
                m["prefix_pinned_pool_bytes"] = ctx->pcache->pinned_pool_bytes();
            }
            send_json_response(fd, 200, "OK", json::dump(m));
        } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
            handle_openai_chat(fd, *ctx, json::parse(req.body));
        } else if (req.method == "POST" && req.path == "/v1/completions") {
            handle_openai_completions(fd, *ctx, json::parse(req.body));
        } else if (req.method == "POST" && req.path == "/v1/messages") {
            handle_anthropic_messages(fd, *ctx, json::parse(req.body));
        } else {
            send_json_response(fd, 404, "Not Found",
                               json::dump(json::Object{{"error", json::Object{{"message", "not found"}}}}));
        }
    } catch (const std::exception& e) {
        // Detail stays in the server log; clients get a generic message.
        std::cerr << "[ember-server] request error: " << e.what() << "\n";
        send_json_response(fd, 400, "Bad Request",
                           json::dump(json::Object{{"error", json::Object{{"message", "invalid request"}}}}));
    }
}

void print_usage(const char* argv0) {
    std::cerr << "Usage: " << argv0 << " --model <path.gguf|path.fitq|dir> [options]\n"
              << "  --host <ip>                Bind address (default: 127.0.0.1)\n"
              << "  --port <n>                 Listen port (default: 7777)\n"
              << "  --cors-origin <origin>     Allow this Origin (repeatable; default: none)\n"
              << "  --allow-host <host>        Allow this Host too (repeatable; for reverse proxies)\n"
              << "  --api-key <token>          Require Bearer/x-api-key token on non-OPTIONS routes (or $EMBER_API_KEY)\n"
              << "  --image-root <dir>         Allow file:// image_url only inside this dir (default: deny)\n"
              << "  --max-image-pixels <n>     Reject images over this many pixels pre-decode (default: 33554432)\n"
              << "  --read-timeout <sec>       Accepted-socket read timeout (default: 30; 0 = off)\n"
              << "  --model-alias <name>       Model ID advertised in /v1/models (default: basename)\n"
              << "  --kv-type <bf16|q8|nvfp4>  KV cache format (default: nvfp4)\n"
              << "  --kv-tier <auto|host>      QSA KV placement (default: auto = pool decides; vram is a deprecated alias for auto)\n"
              << "  --kv-hot-blocks <n>        HostTiered VRAM hot blocks/layer (default: 4096)\n"
              << "  --indexer-keys <int8|bf16> QSA indexer block-key storage (default: int8 = 144 B/block + sdot4 scoring)\n"
              << "  --max-ctx <n>              Shared KV context budget; 0 = auto (min(262144, model ctx_train))\n"
              << "  --prefill-chunk <n>        Prefill chunk window W (default: 2048)\n"
              << "  --slots <n>                Concurrent active slots/streams, 1..4 (default: 4; --streams is an alias)\n"
              << "  --prefill-interleave-ms <ms> Target prefill-chunk time while other slots decode\n"
              << "                             (default: 200; 0 = always full --prefill-chunk)\n"
              << "  --max-connections <n>      Live HTTP connection cap, 503 beyond (default: max(64, 16 x slots))\n"
              << "  Speculative decoding (choose at most one):\n"
              << "  --dflash2 <path>           DFlash2 drafter (.fitq or HF dir); target may be any Qwen4 GGUF/FITQ\n"
              << "  --mtp                      MTP using the model's EMBEDDED head (a GGUF quant that has one)\n"
              << "  --mtp-model <path.gguf>    MTP using a SEPARATE head attached to the model (implies --mtp)\n"
              << "  --mtp-draft <1..5>         Max MTP draft tokens (default: 3)\n"
              << "  --mtp-fixed                Disable adaptive MTP draft depth (always use --mtp-draft)\n"
              << "  --mtp-draft-vocab <n>      Score only the first n LM-head rows in MTP draft steps (0 = full vocab;\n"
              << "                             verify stays full-vocab and lossless; ignored with the screened head)\n"
              << "  --dflash2-block-size <N>   Max DFlash2 verify block width 2..8 (default: 8)\n"
              << "  --dflash2-codebooks-ram    Keep DFlash2 selector codebooks in pinned RAM\n"
              << "  --dflash2-fixed            Disable adaptive DFlash2 verify width\n"
              << "  --no-suffix-draft          Disable lossless 4-gram suffix-lookup drafter\n"
              << "  --mmproj <path.gguf>       Vision mmproj GGUF (enables image_url / image inputs)\n"
              << "                             default: auto-detect mmproj*.gguf next to the model\n"
              << "  --no-vision                Disable mmproj auto-detection (text-only serving)\n"
              << "  --vision-resident          Keep vision projector permanently parked in VRAM\n"
              << "                             (default: elastic on-demand in hybrid/tight VRAM)\n"
              << "  --vision-cpu               Run the vision projector on the CPU only (0 MiB VRAM;\n"
              << "                             weights in host RAM, slower encode; uses --cpu-threads)\n"
              << "  --ngram-table <path>       External PLE n-gram table override (sharded BF16/FP8 dir or .gguf)\n"
              << "  --vram-cap-gib <float>     Cap engine VRAM budget in GiB\n"
              << "  --vram-reserve-mib <n>     VRAM reserve in MiB\n"
              << "  --cpu-threads <n>          CPU threads for cold experts and --vision-cpu encoding\n"
              << "  --warm-cold                Pre-fault cold experts into host RAM on load\n"
              << "  --host-budget <GiB>        Total host RAM budget for cold experts + host KV (default: 0 = auto)\n"
              << "  --no-host-anon-cold        Keep cold experts in file-backed mmap (legacy; default: anonymous host store)\n"
              << "  --expert-profile <path>    Static expert routing profile\n"
              << "  --dump-profile <path>      Dump routing profile on shutdown\n"
              << "  --prefix-cache-dir <dir>   Persistent SSD KV+GDN prefix cache directory\n"
              << "  --prefix-cache-ram-mib <n> Host RAM prefix LRU MiB (default: 2048; 1024 in hybrid mode; 0=SSD only)\n"
              << "  --prefix-cache-ssd-gib <n> SSD prefix LRU GiB (default: 32; 0 with --prefix-cache-dir = unbounded)\n"
              << "  --prefix-cache-sync-io     Write/read .embkv files on the GPU thread (pre-Phase-2 A/B)\n"
              << "  --no-prefix-fork           Disable zero-copy shared-prefix KV forks across slots\n"
              << "  --no-chunked-mm            Prefill image prompts in one blocking call (no interleave)\n"
              << "  --device <id>              HIP device ordinal (default: -1 = auto best RDNA3+ GPU)\n"
              << "  --print-memory             Print the engine placement/memory report after load and exit\n"
              << "  --version, -V              Print version and exit\n";
}

KvType parse_kv_type(const std::string& s) {
    if (s == "bf16" || s == "BF16") return KvType::BF16;
    if (s == "q8" || s == "Q8" || s == "q8_0") return KvType::Q8;
    if (s == "nvfp4" || s == "NVFP4") return KvType::NVFP4;
    throw std::runtime_error("unknown --kv-type: " + s);
}

KvTierPolicy parse_kv_tier(const std::string& s) {
    if (s == "auto" || s == "AUTO") return KvTierPolicy::Auto;
    if (s == "vram" || s == "VRAM" || s == "vram_only") {
        // Removed as a user-facing mode: placement now follows the shared pool.
        // Keep accepting the spelling so existing scripts do not break.
        std::cerr << "[ember-server] warning: --kv-tier vram is deprecated and now "
                     "means auto (placement follows the shared pool)\n";
        return KvTierPolicy::Auto;
    }
    if (s == "host" || s == "HOST" || s == "host_tiered") return KvTierPolicy::HostTiered;
    throw std::runtime_error("unknown --kv-tier: " + s);
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string model_path;
        std::string mmproj_path;
        bool vision_auto = true;   // auto-detect a sibling mmproj unless --no-vision
        bool vision_resident = false; // --vision-resident forces permanent VRAM residency
        bool vision_cpu = false;      // --vision-cpu runs the ViT on the host, no VRAM at all
        bool print_memory = false; // --print-memory: load, dump placement, exit
        std::string host = "127.0.0.1";
        int port = 7777;
        std::string model_alias;
        EngineConfig ecfg;
        ecfg.kv_type = KvType::NVFP4;
        ecfg.max_slots = 4;
        ecfg.max_ctx_tokens = 0; // auto: min(256K, model ctx_train)
        ecfg.prefill_chunk_size = 2048;
        bool prefill_chunk_explicit = false;
        SchedulerConfig scfg;
        uint32_t max_connections = 0; // 0 = max(64, 16 x slots)
        std::vector<std::string> cors_origins, allow_hosts;
        std::string api_key, image_root;
        if (const char* env_key = std::getenv("EMBER_API_KEY"); env_key && *env_key) {
            api_key = env_key;
        }
        uint64_t max_image_pixels = 0;  // 0 = loader default
        int read_timeout_sec = 30;
        PrefixCacheConfig pcfg;
        pcfg.ram_budget_bytes = 2048ull << 20;
        pcfg.ssd_budget_bytes = 32ull << 30;
        bool prefix_cache_ram_mib_set = false; // explicit --prefix-cache-ram-mib wins

        auto need_arg = [&](int& i, const char* flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + flag);
            return argv[++i];
        };

        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
            else if (a == "--version" || a == "-V") { std::cout << "ember-server " << EMBER_VERSION << " (" << EMBER_GIT_SHA << ")\n"; return 0; }
            else if (a == "--model") model_path = need_arg(i, "--model");
            else if (a == "--host") host = need_arg(i, "--host");
            else if (a == "--port") port = std::stoi(need_arg(i, "--port"));
            else if (a == "--model-alias") model_alias = need_arg(i, "--model-alias");
            else if (a == "--kv-type") ecfg.kv_type = parse_kv_type(need_arg(i, "--kv-type"));
            else if (a == "--kv-tier") ecfg.kv_tier = parse_kv_tier(need_arg(i, "--kv-tier"));
            else if (a == "--kv-hot-blocks") {
                ecfg.kv_hot_blocks_per_layer = uint32_t(std::stoul(need_arg(i, "--kv-hot-blocks")));
                ecfg.kv_hot_blocks_explicit = true;
            }
            else if (a == "--max-ctx") ecfg.max_ctx_tokens = std::stoull(need_arg(i, "--max-ctx"));
            else if (a == "--prefill-chunk") {
                ecfg.prefill_chunk_size = uint32_t(std::stoul(need_arg(i, "--prefill-chunk")));
                prefill_chunk_explicit = true;
            }
            else if (a == "--slots" || a == "--streams") ecfg.max_slots = uint32_t(std::stoul(need_arg(i, a.c_str())));
            else if (a == "--prefill-interleave-ms") {
                scfg.interleave_prefill_ms = std::stod(need_arg(i, "--prefill-interleave-ms"));
                if (scfg.interleave_prefill_ms < 0.0) throw std::runtime_error("--prefill-interleave-ms must be >= 0");
            }
            else if (a == "--max-connections") max_connections = uint32_t(std::stoul(need_arg(i, "--max-connections")));
            else if (a == "--cors-origin") cors_origins.push_back(need_arg(i, "--cors-origin"));
            else if (a == "--allow-host") allow_hosts.push_back(need_arg(i, "--allow-host"));
            else if (a == "--api-key") api_key = need_arg(i, "--api-key");
            else if (a == "--image-root") image_root = need_arg(i, "--image-root");
            else if (a == "--max-image-pixels") max_image_pixels = std::stoull(need_arg(i, "--max-image-pixels"));
            else if (a == "--read-timeout") {
                read_timeout_sec = std::stoi(need_arg(i, "--read-timeout"));
                if (read_timeout_sec < 0) throw std::runtime_error("--read-timeout must be >= 0");
            }
            else if (a == "--mtp") ecfg.enable_mtp = true;
            else if (a == "--mtp-model") { ecfg.mtp_model_path = need_arg(i, "--mtp-model"); ecfg.enable_mtp = true; }
            else if (a == "--mtp-draft") ecfg.mtp_max_draft = uint32_t(std::stoul(need_arg(i, "--mtp-draft")));
            else if (a == "--mtp-fixed") ecfg.mtp_adaptive = false;
            else if (a == "--mtp-draft-vocab") ecfg.mtp_draft_vocab = uint32_t(std::stoul(need_arg(i, "--mtp-draft-vocab")));
            else if (a == "--indexer-keys") {
                const std::string t = need_arg(i, "--indexer-keys");
                if (t == "int8") ecfg.indexer_int8 = true;
                else if (t == "bf16") ecfg.indexer_int8 = false;
                else { std::fprintf(stderr, "bad --indexer-keys (int8|bf16)\n"); return 2; }
            }
            else if (a == "--dflash2") { ecfg.dflash2_model_path = need_arg(i, "--dflash2"); ecfg.enable_dflash2 = true; }
            else if (a == "--dflash2-block-size") ecfg.dflash2_max_verify = uint32_t(std::stoul(need_arg(i, "--dflash2-block-size")));
            else if (a == "--dflash2-codebooks-ram") ecfg.dflash2_codebooks_in_ram = true;
            else if (a == "--dflash2-fixed") ecfg.dflash2_adaptive = false;
            else if (a == "--no-suffix-draft") ecfg.enable_suffix_draft = false;
            else if (a == "--mmproj") mmproj_path = need_arg(i, "--mmproj");
            else if (a == "--no-vision") vision_auto = false;
            else if (a == "--vision-resident") vision_resident = true;
            else if (a == "--vision-cpu") vision_cpu = true;
            else if (a == "--ngram-table") ecfg.ngram_table_path = need_arg(i, "--ngram-table");
            else if (a == "--print-memory") print_memory = true;
            else if (a == "--vram-cap-gib") ecfg.vram_cap_gib = std::stod(need_arg(i, "--vram-cap-gib"));
            else if (a == "--vram-reserve-mib") ecfg.vram_reserve_mib = std::stoull(need_arg(i, "--vram-reserve-mib"));
            else if (a == "--cpu-threads") ecfg.cpu_threads = uint32_t(std::stoul(need_arg(i, "--cpu-threads")));
            else if (a == "--warm-cold") ecfg.warm_cold_experts = true;
            else if (a == "--host-budget") {
                ecfg.host_budget_gib = std::stod(need_arg(i, "--host-budget"));
                if (ecfg.host_budget_gib < 0.0) throw std::runtime_error("--host-budget must be >= 0 (0 = auto)");
            }
            else if (a == "--no-host-anon-cold") ecfg.host_cold_anon = false;
            else if (a == "--expert-profile") ecfg.expert_profile_path = need_arg(i, "--expert-profile");
            else if (a == "--dump-profile") ecfg.dump_profile_path = need_arg(i, "--dump-profile");
            else if (a == "--no-lfu") ecfg.online_lfu = false;
            else if (a == "--prefix-cache-dir") pcfg.ssd_dir = need_arg(i, "--prefix-cache-dir");
            else if (a == "--prefix-cache-ram-mib") {
                pcfg.ram_budget_bytes = std::stoull(need_arg(i, "--prefix-cache-ram-mib")) << 20;
                prefix_cache_ram_mib_set = true;
            }
            else if (a == "--prefix-cache-ssd-gib") pcfg.ssd_budget_bytes = std::stoull(need_arg(i, "--prefix-cache-ssd-gib")) << 30;
            else if (a == "--prefix-cache-sync-io") pcfg.async_io = false;
            else if (a == "--no-prefix-fork") scfg.enable_prefix_fork = false;
            else if (a == "--no-chunked-mm") scfg.chunked_multimodal = false;
            else if (a == "--device") ecfg.device_ordinal = std::stoi(need_arg(i, "--device"));
            else throw std::runtime_error("unknown argument: " + a);
        }

        if (model_path.empty()) { print_usage(argv[0]); return 1; }
        if (vision_cpu && vision_resident) {
            throw std::runtime_error("--vision-cpu and --vision-resident are mutually exclusive");
        }
        if (model_alias.empty()) {
            const size_t sl = model_path.find_last_of('/');
            model_alias = (sl == std::string::npos) ? model_path : model_path.substr(sl + 1);
        }

        // Vision is on by default when the pack ships a projector: first check for
        // embedded FITQ vision tensors inside model_path, otherwise look for
        // mmproj*.gguf beside the model, then one directory up (preferring compact
        // FP8/Q8 projectors over BF16/F16 when multiple exist). An explicit
        // --mmproj always wins; --no-vision disables the probe entirely.
        bool mmproj_auto = false;
        uint64_t mmproj_est_bytes = 0ull;
        if (mmproj_path.empty() && vision_auto && !model_path.empty()) {
            if (VisionEncoder::has_embedded_vision(model_path, &mmproj_est_bytes)) {
                mmproj_path = model_path;
                mmproj_auto = true;
                std::cerr << "[ember-server] auto-detected embedded FITQ vision: "
                          << mmproj_path << " (~"
                          << (double(mmproj_est_bytes) / (1024.0 * 1024.0)) << " MiB VRAM)\n";
            } else {
                std::error_code ec;
                const std::filesystem::path mdir =
                    std::filesystem::path(model_path).parent_path();
                std::vector<std::filesystem::path> found;
                for (const auto& dir : {mdir, mdir.parent_path()}) {
                    if (dir.empty() || !std::filesystem::is_directory(dir, ec)) continue;
                    for (std::filesystem::directory_iterator it(dir, ec), end; it != end; it.increment(ec)) {
                        if (ec) break;
                        std::string low = it->path().filename().string();
                        std::transform(low.begin(), low.end(), low.begin(),
                                       [](unsigned char c) { return char(std::tolower(c)); });
                        if (low.rfind("mmproj", 0) != 0) continue;
                        if (low.size() < 11 || low.compare(low.size() - 5, 5, ".gguf") != 0) continue;
                        if (!it->is_regular_file(ec)) continue;
                        found.push_back(it->path());
                    }
                    if (!found.empty()) break;
                }
                if (!found.empty()) {
                    auto mmproj_rank = [](const std::filesystem::path& p) -> int {
                        std::string low = p.filename().string();
                        std::transform(low.begin(), low.end(), low.begin(),
                                       [](unsigned char c) { return char(std::tolower(c)); });
                        if (low.find("f8") != std::string::npos ||
                            low.find("fp8") != std::string::npos) return 0;
                        if (low.find("q8") != std::string::npos) return 1;
                        if (low.find("bf16") != std::string::npos ||
                            low.find("f16") != std::string::npos) return 2;
                        return 3;
                    };
                    std::sort(found.begin(), found.end(), [&](const auto& a, const auto& b) {
                        const int ra = mmproj_rank(a);
                        const int rb = mmproj_rank(b);
                        return (ra != rb) ? (ra < rb) : (a < b);
                    });
                    mmproj_path = found.front().string();
                    mmproj_auto = true;
                    std::cerr << "[ember-server] auto-detected vision mmproj: "
                              << mmproj_path << "\n";
                }
            }
        }

        const uint32_t win_w = ecfg.enable_dflash2
            ? ecfg.dflash2_max_verify
            : (ecfg.enable_mtp ? (1u + ecfg.mtp_max_draft) : 1u);
        const uint32_t need_batch = std::min<uint32_t>(16u, ecfg.max_slots * win_w);
        ecfg.max_batch = std::clamp<uint32_t>(need_batch, 1u, 16u);

        if (!prefill_chunk_explicit) {
            try {
                const int ord = (ecfg.device_ordinal >= 0) ? ecfg.device_ordinal
                                                           : rt::Device::pick_best_ordinal();
                for (const auto& di : rt::Device::enumerate()) {
                    if (di.ordinal == ord && di.vram_total > 0ull &&
                        di.vram_total <= (17ull << 30)) {
                        ecfg.prefill_chunk_size = 1024u;
                        std::cerr << "[ember-server] auto-tuned prefill-chunk=1024 for "
                                  << (double(di.vram_total) / (1024.0 * 1024.0 * 1024.0))
                                  << " GiB GPU\n";
                        break;
                    }
                }
            } catch (...) {
                // Keep default 2048 if device enumeration is unavailable here.
            }
        }

        // Elastic Vision VRAM policy: by default (EMBER_ELASTIC_VISION != 0 and
        // not --vision-resident), do NOT permanently reserve vision VRAM before
        // Engine::open() so ExpertCache claims maximum VRAM. After Engine::open(),
        // keep VisionEncoder resident if the LLM fits all-resident with plenty of
        // headroom, or open it in elastic on-demand mode (0 MiB idle VRAM; borrows
        // ExpertCache slabs temporarily only during encode_batch()).
        const char* ev_env = std::getenv("EMBER_ELASTIC_VISION");
        const bool elastic_vision_allowed =
            !vision_resident && !(ev_env && std::strcmp(ev_env, "0") == 0);
        const bool force_elastic_vision =
            !vision_resident && (ev_env && std::strcmp(ev_env, "1") == 0);

        uint64_t vis_est_bytes = mmproj_est_bytes;
        if (!mmproj_path.empty() && vis_est_bytes == 0ull) {
            if (!VisionEncoder::has_embedded_vision(mmproj_path, &vis_est_bytes)) {
                std::error_code fs_ec;
                const uint64_t fb = std::filesystem::file_size(mmproj_path, fs_ec);
                if (!fs_ec) vis_est_bytes = fb;
            }
        }

        // Only pre-reserve persistent VisionEncoder VRAM when elastic vision is disabled
        // (and never for --vision-cpu, which touches no VRAM).
        if (!mmproj_path.empty() && !elastic_vision_allowed && !vision_cpu && vis_est_bytes > 0ull) {
            const uint64_t mmproj_headroom_mib = ((vis_est_bytes + (1ull << 20) - 1ull) >> 20) + 192ull;
            const uint64_t base_res_mib = (ecfg.vram_reserve_mib > 0u) ? ecfg.vram_reserve_mib : 1024ull;
            ecfg.vram_reserve_mib = base_res_mib + mmproj_headroom_mib;
            if (ecfg.vram_cap_gib > 0.0) {
                const double mmproj_gib = double(mmproj_headroom_mib) / 1024.0;
                if (ecfg.vram_cap_gib > mmproj_gib + 2.0) {
                    ecfg.vram_cap_gib -= mmproj_gib;
                }
            }
            std::cerr << "[ember-server] reserving " << mmproj_headroom_mib
                      << " MiB VRAM headroom for resident vision before engine load\n";
        }

        std::cerr << "[ember-server] loading model: " << model_path << "\n";
        auto engine = Engine::open(model_path, ecfg);
        if (print_memory) {
            const std::string report = engine->memory_report();
            std::cout << report;
            if (report.empty() || report.back() != '\n') std::cout << '\n';
            return 0;
        }
        Tokenizer tok = engine->load_tokenizer();
        const ChatTemplate chat_tmpl = engine->detect_chat_template();

        rt::StreamHandle vstream{};
        std::unique_ptr<VisionEncoder> vision;
        if (!mmproj_path.empty()) {
            try {
                if (vision_cpu) {
                    vision = VisionEncoder::open_cpu(mmproj_path, ecfg.cpu_threads);
                    vision->validate_for_model(engine->spec());
                    std::cerr << "[ember-server] loaded vision mmproj on CPU ("
                              << vision->cpu_threads() << " threads, " << vision->cpu_isa()
                              << ", " << ((vision->host_bytes() + (1ull << 20) - 1ull) >> 20)
                              << " MiB host RAM, 0 MiB VRAM): " << mmproj_path << "\n";
                } else {
                    vstream = engine->device().make_stream();
                    uint64_t live_free = 0ull, live_total = 0ull;
                    engine->device().vram_usage(live_free, live_total);
                    const bool use_elastic =
                        force_elastic_vision ||
                        (elastic_vision_allowed &&
                         (engine->is_hybrid() || live_free < vis_est_bytes + (512ull << 20)));
                    if (use_elastic) {
                        VisionVramLender lender{};
                        Engine* eng_ptr = engine.get();
                        lender.borrow = [eng_ptr](uint64_t need_b) -> uint64_t {
                            return eng_ptr->borrow_vram_for_vision(need_b);
                        };
                        lender.restore = [eng_ptr]() {
                            eng_ptr->restore_vram_after_vision();
                        };
                        vision = VisionEncoder::open_elastic(mmproj_path, engine->device(), vstream,
                                                             std::move(lender));
                        vision->validate_for_model(engine->spec());
                        std::cerr << "[ember-server] loaded vision mmproj (elastic on-demand, 0 MiB idle VRAM, ~"
                                  << (double(vision->estimated_vram_bytes()) / (1024.0 * 1024.0))
                                  << " MiB on encode): " << mmproj_path << "\n";
                    } else {
                        vision = VisionEncoder::open(mmproj_path, engine->device(), vstream);
                        vision->validate_for_model(engine->spec());
                        std::cerr << "[ember-server] loaded vision mmproj: " << mmproj_path
                                  << " (" << (double(vision->vram_bytes()) / (1024.0 * 1024.0))
                                  << " MiB VRAM)\n";
                    }
                }
            } catch (const std::exception& e) {
                if (!mmproj_auto) throw;
                // An unrelated/mismatched projector beside the model must not stop the server.
                std::cerr << "[ember-server] WARNING: auto-detected mmproj unusable ("
                          << e.what() << "); serving text-only. Use --no-vision to skip the probe.\n";
                vision.reset();
                if (vstream) { engine->device().destroy_stream(vstream); vstream = nullptr; }
                mmproj_path.clear();
            }
        }

        // Hybrid models already depend on host RAM for cold experts. The 2 GiB
        // prefix-cache default competes with that working set and pushed the
        // 262K Q8 c=2 run below the 20 GiB MemAvailable floor; 1 GiB keeps the
        // cache useful without spending the headroom. An explicit
        // --prefix-cache-ram-mib still wins.
        if (!prefix_cache_ram_mib_set && engine->is_hybrid() &&
            pcfg.ram_budget_bytes > (1024ull << 20)) {
            pcfg.ram_budget_bytes = 1024ull << 20;
            std::cerr << "[ember-server] hybrid mode: prefix cache RAM capped at "
                         "1024 MiB (override with --prefix-cache-ram-mib)\n";
        }

        if (!pcfg.ssd_dir.empty() && pcfg.ssd_budget_bytes == 0u) {
            std::cerr << "[ember-server] note: --prefix-cache-dir is set with "
                         "--prefix-cache-ssd-gib 0 (SSD prefix cache is unbounded)\n";
        }
        std::unique_ptr<PrefixCache> pcache;
        if (pcfg.ram_budget_bytes > 0u || !pcfg.ssd_dir.empty()) {
            pcache = std::make_unique<PrefixCache>(*engine, pcfg);
            std::cerr << "[ember-server] " << pcache->report();
        }
        Scheduler sched(*engine, tok, pcache.get(), vision.get(), scfg);
        if (max_connections == 0u) max_connections = std::max<uint32_t>(64u, ecfg.max_slots * 16u);

        ServerContext ctx{};
        ctx.engine = engine.get();
        ctx.tok = &tok;
        ctx.pcache = pcache.get();
        ctx.vision = vision.get();
        ctx.sched = &sched;
        ctx.kv_type_name = kv_type_name(ecfg.kv_type);
        ctx.max_slots = ecfg.max_slots;
        ctx.vision_enabled = (vision != nullptr);
        ctx.bound_host = host; ctx.allow_hosts = allow_hosts; ctx.cors_origins = cors_origins;
        ctx.api_key = api_key; ctx.image_root = image_root;
        ctx.max_image_pixels = max_image_pixels; ctx.read_timeout_sec = read_timeout_sec;
        if (const char* od = std::getenv("EMBER_OUTPUT_DIR")) ctx.output_dir = od;
        ctx.chat_tmpl = chat_tmpl;
        ctx.model_alias = model_alias;

        struct sigaction sa{};
        sa.sa_handler = handle_signal;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = 0; // no SA_RESTART so accept() wakes immediately on SIGINT/SIGTERM
        ::sigaction(SIGINT, &sa, nullptr);
        ::sigaction(SIGTERM, &sa, nullptr);
        ::signal(SIGPIPE, SIG_IGN);

        const int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (lfd < 0) throw std::runtime_error("socket() failed");
        int opt = 1;
        ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(uint16_t(port));
        if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            ::close(lfd);
            throw std::runtime_error("invalid --host IP: " + host);
        }
        if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            ::close(lfd);
            throw std::runtime_error("bind() failed on " + host + ":" + std::to_string(port));
        }
        if (::listen(lfd, 64) < 0) {
            ::close(lfd);
            throw std::runtime_error("listen() failed");
        }
        g_listen_fd.store(lfd);

        const ProcMemInfo pmem = read_proc_mem_info();
        const char* ngram_io = engine->ngram_io_backend();
        std::cerr << "[ember-server] listening on http://" << host << ":" << port
                  << " version=" << EMBER_VERSION
                  << " model=" << model_alias
                  << " slots=" << ecfg.max_slots
                  << " kv=" << kv_type_name(ecfg.kv_type)
                  << " kv_placement=" << engine->kv_placement()
                  << " kv_pool=" << engine->kv_pool_tokens() << " tokens shared"
                  << " streams=" << ecfg.max_slots
                  << " default_span=" << engine->kv_span_tokens()
                  << " mtp=" << (engine->has_mtp() ? "on" : "off")
                  << " dflash2=" << (engine->has_dflash2() ? "on" : "off")
                  << " hybrid=" << (engine->is_hybrid() ? "yes" : "no")
                  << " host_budget_gib=" << (double(engine->expert_host_budget_bytes()) / 1073741824.0)
                  << " host_kv_gib=" << (double(engine->host_kv_bytes()) / 1073741824.0)
                  << " host_cold_gib=" << (double(engine->expert_cold_host_bytes()) / 1073741824.0)
                  << " host_cold_anon=" << ((engine->is_hybrid() ? engine->expert_cold_store_anon()
                                                                    : engine->config().host_cold_anon)
                                              ? "on" : "off")
                  << " host_cold_mlocked=" << (engine->expert_cold_store_mlocked() ? "on" : "off")
                  << " host_pinned_gib=" << (double(engine->host_pinned_bytes()) / 1073741824.0)
                  << " host_mem_avail_gib=" << pmem.mem_avail_gib
                  << " host_swap_used_gib=" << pmem.swap_used_gib
                  << " host_swap_total_gib=" << pmem.swap_total_gib
                  << " rss_anon_gib=" << pmem.rss_anon_gib
                  << " rss_file_gib=" << pmem.rss_file_gib
                  << " ngram_io=" << (ngram_io ? ngram_io : "none")
                  << " max_ctx=" << engine->max_ctx_tokens()
                  << " prefill_interleave_ms=" << scfg.interleave_prefill_ms
                  << " prefix_fork=" << (scfg.enable_prefix_fork ? "on" : "off")
                  << " chunked_mm=" << (scfg.chunked_multimodal ? "on" : "off")
                  << " prefix_io=" << (pcfg.async_io ? "async" : "sync")
                  << " max_connections=" << max_connections << "\n";
        tel::log("info", std::string("listening on http://") + host + ":" + std::to_string(port)
                 + " model=" + model_alias);

        while (!g_shutdown.load()) {
            sockaddr_in caddr{};
            socklen_t clen = sizeof(caddr);
            const int cfd = ::accept(lfd, reinterpret_cast<sockaddr*>(&caddr), &clen);
            if (cfd < 0) {
                if (g_shutdown.load()) break;
                continue;
            }
            int nodelay = 1;
            ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
            if (ctx.read_timeout_sec > 0) {
                const timeval tv{ctx.read_timeout_sec, 0};
                ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            }
            if (g_active_clients.load() >= int(max_connections)) {
                send_json_response(cfd, 503, "Service Unavailable",
                                   json::dump(json::Object{{"error", json::Object{
                                       {"message", "server at connection capacity, retry later"},
                                       {"type", "overloaded"}}}}));
                ::close(cfd);
                continue;
            }
            g_active_clients.fetch_add(1);
            {
                std::lock_guard<std::mutex> lk(g_client_fds_mu);
                g_client_fds.insert(cfd);
            }
            try {
                std::thread(handle_client, cfd, &ctx).detach();
            } catch (...) {
                {
                    std::lock_guard<std::mutex> lk(g_client_fds_mu);
                    g_client_fds.erase(cfd);
                }
                g_active_clients.fetch_sub(1);
                ::close(cfd);
            }
        }

        std::cerr << "[ember-server] shutting down...\n" << sched.status_report();
        // Close the listen socket if handle_signal did not already close it.
        if (const int rem_lfd = g_listen_fd.exchange(-1); rem_lfd >= 0) {
            ::shutdown(rem_lfd, SHUT_RDWR);
            ::close(rem_lfd);
        }
        // Wake every active client thread blocked in recv() / poll(), then cancel
        // in-flight and queued requests and wait cleanly for all detached handlers
        // to exit before tearing down `sched` / `pcache` / `engine`.
        const auto t_stop = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lk(g_client_fds_mu);
            for (int cfd : g_client_fds) {
                ::shutdown(cfd, SHUT_RDWR);
            }
        }
        sched.stop();
        {
            std::lock_guard<std::mutex> lk(g_client_fds_mu);
            for (int cfd : g_client_fds) {
                ::shutdown(cfd, SHUT_RDWR);
            }
        }
        while (g_active_clients.load() > 0 &&
               std::chrono::steady_clock::now() - t_stop < std::chrono::seconds(5)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (pcache) {
            // graceful shutdown: let queued `.embkv` writes land before exiting
            const auto t_flush = std::chrono::steady_clock::now();
            pcache->flush_io();
            std::cerr << "[ember-server] prefix-cache I/O flushed in "
                      << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                   t_flush).count()
                      << " ms\n";
        }
        std::cerr << "[ember-server] stopped in "
                  << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                               t_stop)
                         .count()
                  << " ms (" << g_active_clients.load() << " client handlers still open)\n";
        vision.reset();
        if (vstream) engine->device().destroy_stream(vstream);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ember-server error: " << e.what() << "\n";
        return 1;
    }
}
