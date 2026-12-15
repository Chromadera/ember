#include "ember/chat.h"

#include "third_party/llama_unicode/unicode.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string_view>

#include "ember/mini_json.h"

namespace ember {

namespace {

uint32_t require_token_id(const Tokenizer& tok, const char* text) {
    int32_t id = tok.token_id(text);
    if (id < 0) {
        throw std::runtime_error(std::string("chat: tokenizer is missing required token ") + text);
    }
    return uint32_t(id);
}

bool is_py_ws(uint32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f') {
        return true;
    }
    if (cp >= 0x1C && cp <= 0x1F) return true;
    if (cp == 0x85) return true;
    return unicode_cpt_flags_from_cpt(cp).is_whitespace != 0;
}

std::string trim_ws(const std::string& s) {
    if (s.empty()) return {};
    size_t start = 0;
    while (start < s.size()) {
        uint8_t b = uint8_t(s[start]);
        if (b < 0x80) {
            if (!is_py_ws(b)) break;
            ++start;
        } else {
            size_t off = start;
            uint32_t cp = 0;
            try {
                cp = unicode_cpt_from_utf8(s, off);
            } catch (...) {
                break;
            }
            if (!is_py_ws(cp)) break;
            start = off;
        }
    }
    if (start == s.size()) return {};

    // Walk forward recording the end of the last non-whitespace code point.
    size_t pos = start;
    size_t end = start;
    while (pos < s.size()) {
        uint8_t b = uint8_t(s[pos]);
        if (b < 0x80) {
            ++pos;
            if (!is_py_ws(b)) end = pos;
        } else {
            size_t off = pos;
            uint32_t cp = 0;
            try {
                cp = unicode_cpt_from_utf8(s, off);
            } catch (...) {
                end = s.size();
                break;
            }
            pos = off;
            if (!is_py_ws(cp)) end = pos;
        }
    }
    return s.substr(start, end - start);
}

std::string json_escape_str(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
        case '"':  out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b";  break;
        case '\f': out += "\\f";  break;
        case '\n': out += "\\n";  break;
        case '\r': out += "\\r";  break;
        case '\t': out += "\\t";  break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
                out += buf;
            } else {
                out.push_back(char(c));
            }
            break;
        }
    }
    out.push_back('"');
    return out;
}

std::string serialize_tool(const ChatTool& tool) {
    if (!tool.raw_json.empty()) return tool.raw_json;
    std::string out = "{\"type\": \"function\", \"function\": {\"name\": ";
    out += json_escape_str(tool.name);
    if (!tool.description.empty()) {
        out += ", \"description\": ";
        out += json_escape_str(tool.description);
    }
    out += ", \"parameters\": ";
    out += tool.parameters_json.empty() ? "{}" : tool.parameters_json;
    out += "}}";
    return out;
}

struct Sanitizer {
    const Tokenizer& tok;
    // tok.added_tokens() is sorted longest-first.
    const std::vector<AddedToken>& added;
    std::array<uint8_t, 256> start{};

    explicit Sanitizer(const Tokenizer& t) : tok(t), added(t.added_tokens()) {
        for (const AddedToken& a : added) {
            if (!a.text.empty()) start[uint8_t(a.text[0])] = 1;
        }
    }

    void append_plain(const std::string& seg, std::vector<uint32_t>& out) const {
        if (seg.empty()) return;
        std::vector<uint32_t> ids = tok.encode(seg, /*parse_special=*/false);
        out.insert(out.end(), ids.begin(), ids.end());
    }

    // Encode user-supplied text with parse_special=false, splitting on any
    // added-token substrings (longest match) to match HF encode_marked_chat.
    void append_sanitized(const std::string& text, std::vector<uint32_t>& out) const {
        append_sanitized_with_affixes({}, text, {}, out);
    }

    // Same added-token splitting as append_sanitized, but attaches `prefix` to
    // the leading plain chunk (unless `text` starts with an added token) and
    // `suffix` to the trailing plain chunk (unless `text` ends with an added token).
    // Empty `text` encodes `prefix + suffix` as a single plain call so BPE
    // merges across adjacent template delimiters (e.g., "tool\n\n") match HF.
    void append_sanitized_with_affixes(std::string_view prefix,
                                       const std::string& text,
                                       std::string_view suffix,
                                       std::vector<uint32_t>& out) const {
        if (text.empty()) {
            if (!prefix.empty() || !suffix.empty()) {
                std::string combined;
                combined.reserve(prefix.size() + suffix.size());
                combined.append(prefix);
                combined.append(suffix);
                append_plain(combined, out);
            }
            return;
        }
        if (added.empty()) {
            std::string combined;
            combined.reserve(prefix.size() + text.size() + suffix.size());
            combined.append(prefix);
            combined.append(text);
            combined.append(suffix);
            append_plain(combined, out);
            return;
        }
        const size_t n = text.size();
        size_t pos = 0;
        size_t i = 0;
        bool first_piece = true;
        while (i < n) {
            if (!start[uint8_t(text[i])]) {
                ++i;
                continue;
            }
            const AddedToken* match = nullptr;
            for (const AddedToken& a : added) {
                if (!a.text.empty() && i + a.text.size() <= n &&
                    text.compare(i, a.text.size(), a.text) == 0) {
                    match = &a; // added is sorted longest-first
                    break;
                }
            }
            if (match) {
                if (i > pos) {
                    if (first_piece && !prefix.empty()) {
                        std::string seg;
                        seg.reserve(prefix.size() + (i - pos));
                        seg.append(prefix);
                        seg.append(text, pos, i - pos);
                        append_plain(seg, out);
                    } else {
                        append_plain(text.substr(pos, i - pos), out);
                    }
                    first_piece = false;
                } else if (first_piece) {
                    if (!prefix.empty()) append_plain(std::string(prefix), out);
                    first_piece = false;
                }
                append_plain(match->text, out);
                pos = i + match->text.size();
                i = pos;
            } else {
                ++i;
            }
        }
        if (pos < n) {
            std::string seg;
            if (first_piece && !prefix.empty()) seg.append(prefix);
            seg.append(text, pos, n - pos);
            if (!suffix.empty()) seg.append(suffix);
            append_plain(seg, out);
        } else if (!suffix.empty()) {
            append_plain(std::string(suffix), out);
        }
    }

    bool has_added_token(const char* text) const {
        for (const AddedToken& a : added) {
            if (a.text == text) return true;
        }
        return false;
    }
};

std::vector<uint32_t> format_chat_flash(const Tokenizer& tok,
                                        const std::vector<ChatMessage>& messages,
                                        const ChatOptions& opts) {
    // Structural control tokens placed by chat_template.jinja.
    const uint32_t id_im_start      = require_token_id(tok, "<|im_start|>");
    const uint32_t id_im_end        = require_token_id(tok, "<|im_end|>");
    const uint32_t id_think_open    = require_token_id(tok, "<think>");
    const uint32_t id_think_close   = require_token_id(tok, "</think>");
    const uint32_t id_tool_call     = require_token_id(tok, "<tool_call>");
    const uint32_t id_tool_call_end = require_token_id(tok, "</tool_call>");
    const uint32_t id_tool_resp     = require_token_id(tok, "<tool_response>");
    const uint32_t id_tool_resp_end = require_token_id(tok, "</tool_response>");

    Sanitizer san(tok);

    // System message validation (must only appear at index 0).
    for (size_t i = 0; i < messages.size(); ++i) {
        if (messages[i].role == ChatRole::Developer) {
            throw std::runtime_error("chat: FlashNext template does not support ChatRole::Developer.");
        }
        if (i > 0 && messages[i].role == ChatRole::System) {
            throw std::runtime_error("chat: System message must be at the beginning.");
        }
    }

    // Find last non-tool-response user query index (matching chat_template.jinja).
    // When <tool_response> is in added_tokens, sanitize_control_tokens marks it
    // before Jinja executes, so no user string matches startswith("<tool_response>").
    const bool tool_resp_is_added = san.has_added_token("<tool_response>");
    size_t last_query_index = messages.size();
    bool found_user_query = false;
    for (size_t rev = messages.size(); rev > 0; --rev) {
        size_t idx = rev - 1;
        if (messages[idx].role == ChatRole::User) {
            if (!tool_resp_is_added) {
                std::string c = trim_ws(messages[idx].content);
                if (c.size() >= 30 &&
                    c.compare(0, 15, "<tool_response>") == 0 &&
                    c.compare(c.size() - 16, 16, "</tool_response>") == 0) {
                    continue;
                }
            }
            last_query_index = idx;
            found_user_query = true;
            break;
        }
    }
    if (!found_user_query) {
        throw std::runtime_error("chat: No user query found in messages.");
    }

    std::string reasoning_instructions;
    switch (opts.reasoning_effort) {
    case ReasoningEffort::XHigh:
    case ReasoningEffort::High:
        reasoning_instructions =
            "Reasoning effort is set to xhigh. Please think carefully through the task, "
            "validate key assumptions, consider plausible alternatives, and prioritize "
            "correctness, consistency, and clarity in the final answer.";
        break;
    case ReasoningEffort::Medium:
        break;
    case ReasoningEffort::Low:
        reasoning_instructions =
            "Reasoning effort is set to low. Keep your thinking brief and focused, "
            "moving directly to the conclusion without unnecessary elaboration.";
        break;
    case ReasoningEffort::Off:
        break;
    }

    std::vector<uint32_t> out;
    out.reserve(512);

    auto emit_plain = [&](const std::string& s) { san.append_plain(s, out); };
    auto emit_user_seg = [&](const std::string& s) { san.append_sanitized(s, out); };

    // 1. System / Tools header
    const std::string sys_content =
        (messages[0].role == ChatRole::System) ? trim_ws(messages[0].content) : std::string{};

    if (!opts.tools.empty()) {
        out.push_back(id_im_start);
        emit_plain("system\n");
        if (!reasoning_instructions.empty()) {
            emit_plain(reasoning_instructions + "\n\n");
        }
        emit_plain("# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for (const ChatTool& tool : opts.tools) {
            emit_plain("\n");
            emit_user_seg(serialize_tool(tool));
        }
        emit_plain(
            "\n</tools>\n\n"
            "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n");
        out.push_back(id_tool_call);
        emit_plain(
            "\n<function=example_function_name>\n"
            "<parameter=example_parameter_1>\n"
            "value_1\n"
            "</parameter>\n"
            "<parameter=example_parameter_2>\n"
            "This is the value for the second parameter\n"
            "that can span\n"
            "multiple lines\n"
            "</parameter>\n"
            "</function>\n");
        out.push_back(id_tool_call_end);
        emit_plain(
            "\n\n<IMPORTANT>\nReminder:\n"
            "- Function calls MUST follow the specified format: an inner <function=...></function> "
            "block must be nested within ");
        out.push_back(id_tool_call);
        out.push_back(id_tool_call_end);
        emit_plain(
            " XML tags\n"
            "- Required parameters MUST be specified\n"
            "- You may provide optional reasoning for your function call in natural language "
            "BEFORE the function call, but NOT after\n"
            "- If there is no function call available, answer the question like normal with your "
            "current knowledge and do not tell the user about function calls\n"
            "</IMPORTANT>");
        if (!sys_content.empty()) {
            emit_plain("\n\n");
            emit_user_seg(sys_content);
        }
        out.push_back(id_im_end);
        emit_plain("\n");
    } else if (!sys_content.empty() || !reasoning_instructions.empty()) {
        out.push_back(id_im_start);
        emit_plain("system\n");
        if (!reasoning_instructions.empty() && !sys_content.empty()) {
            emit_plain(reasoning_instructions + "\n\n");
            emit_user_seg(sys_content);
        } else if (!reasoning_instructions.empty()) {
            emit_plain(reasoning_instructions);
        } else {
            emit_user_seg(sys_content);
        }
        out.push_back(id_im_end);
        emit_plain("\n");
    }

    // 2. Conversation messages
    for (size_t i = 0; i < messages.size(); ++i) {
        const ChatMessage& msg = messages[i];
        const std::string content = trim_ws(msg.content);

        switch (msg.role) {
        case ChatRole::System:
        case ChatRole::Developer:
            break; // emitted above at index 0

        case ChatRole::User:
            out.push_back(id_im_start);
            emit_plain("user\n");
            if (!msg.image_token_counts.empty()) {
                const uint32_t id_vs = require_token_id(tok, "<|vision_start|>");
                const uint32_t id_ip = require_token_id(tok, "<|image_pad|>");
                const uint32_t id_ve = require_token_id(tok, "<|vision_end|>");
                for (uint32_t n_img : msg.image_token_counts) {
                    out.push_back(id_vs);
                    out.insert(out.end(), n_img, id_ip);
                    out.push_back(id_ve);
                }
            }
            emit_user_seg(content);
            out.push_back(id_im_end);
            emit_plain("\n");
            break;

        case ChatRole::Assistant: {
            out.push_back(id_im_start);
            emit_plain("assistant\n");
            const bool emit_think = opts.preserve_thinking || (i > last_query_index);
            if (emit_think) {
                const std::string rc = trim_ws(msg.reasoning_content);
                out.push_back(id_think_open);
                if (rc.empty()) {
                    emit_plain("\n\n");
                } else {
                    emit_plain("\n");
                    emit_user_seg(rc);
                    emit_plain("\n");
                }
                out.push_back(id_think_close);
                emit_plain("\n\n");
            }
            if (!content.empty()) {
                emit_user_seg(content);
            }
            for (size_t tc_idx = 0; tc_idx < msg.tool_calls.size(); ++tc_idx) {
                const ToolCall& tc = msg.tool_calls[tc_idx];
                if (tc_idx == 0) {
                    if (!content.empty()) emit_plain("\n\n");
                } else {
                    emit_plain("\n");
                }
                out.push_back(id_tool_call);
                std::string tc_body = "\n<function=" + tc.name + ">\n";
                for (const ToolCallArg& arg : tc.arguments) {
                    tc_body += "<parameter=" + arg.name + ">\n";
                    tc_body += arg.value;
                    tc_body += "\n</parameter>\n";
                }
                tc_body += "</function>\n";
                emit_user_seg(tc_body);
                out.push_back(id_tool_call_end);
            }
            out.push_back(id_im_end);
            emit_plain("\n");
            break;
        }

        case ChatRole::Tool: {
            const bool prev_is_tool = (i > 0 && messages[i - 1].role == ChatRole::Tool);
            const bool next_is_tool = (i + 1 < messages.size() && messages[i + 1].role == ChatRole::Tool);
            if (i > 0 && !prev_is_tool) {
                out.push_back(id_im_start);
                emit_plain("user");
            }
            emit_plain("\n");
            out.push_back(id_tool_resp);
            if (content.empty()) {
                emit_plain("\n\n");
            } else {
                emit_plain("\n");
                emit_user_seg(content);
                emit_plain("\n");
            }
            out.push_back(id_tool_resp_end);
            if (!next_is_tool) {
                out.push_back(id_im_end);
                emit_plain("\n");
            }
            break;
        }
        }
    }

    // 3. Generation prompt
    if (opts.add_generation_prompt) {
        out.push_back(id_im_start);
        emit_plain("assistant\n");
        out.push_back(id_think_open);
        if (opts.reasoning_effort == ReasoningEffort::Off) {
            emit_plain("\n\n");
            out.push_back(id_think_close);
            emit_plain("\n\n");
        } else {
            emit_plain("\n");
        }
    }

    return out;
}

std::vector<uint32_t> format_chat_qwen4(const Tokenizer& tok,
                                        const std::vector<ChatMessage>& messages,
                                        const ChatOptions& opts) {
    std::string_view effort_str;
    switch (opts.reasoning_effort) {
    case ReasoningEffort::XHigh: effort_str = "xhigh"; break;
    case ReasoningEffort::High:  effort_str = "high"; break;
    case ReasoningEffort::Medium:
        throw std::runtime_error(
            "chat: Qwen4 template does not support ReasoningEffort::Medium "
            "(supported: xhigh, high, low, off).");
    case ReasoningEffort::Low:   effort_str = "low"; break;
    case ReasoningEffort::Off:   effort_str = "off"; break;
    }

    const uint32_t id_im_start      = require_token_id(tok, "<|im_start|>");
    const uint32_t id_im_end        = require_token_id(tok, "<|im_end|>");
    const uint32_t id_think_open    = require_token_id(tok, "<think>");
    const uint32_t id_think_close   = require_token_id(tok, "</think>");
    const uint32_t id_tool_call     = require_token_id(tok, "<tool_call>");
    const uint32_t id_tool_call_end = require_token_id(tok, "</tool_call>");

    const bool is_ref = (opts.segment_mode == ChatSegmentMode::Reference);

    // Reorder consecutive tool-result runs by the preceding assistant's tool_calls[].id
    // only when every message in the run resolves. Reference mode falls back from empty
    // tool_call_id to legacy ChatMessage::id; Compat mode requires tool_call_id only.
    struct PendingTool {
        size_t position = 0;
        const ChatMessage* msg = nullptr;
    };
    std::vector<const ChatMessage*> ordered;
    ordered.reserve(messages.size());
    std::vector<std::string_view> call_ids;
    std::vector<PendingTool> pending;
    bool unresolved = false;

    auto flush_pending = [&]() {
        if (pending.empty()) return;
        if (!unresolved) {
            std::stable_sort(pending.begin(), pending.end(),
                             [](const PendingTool& a, const PendingTool& b) {
                                 return a.position < b.position;
                             });
        }
        for (const PendingTool& item : pending) ordered.push_back(item.msg);
        pending.clear();
        unresolved = false;
    };

    for (const ChatMessage& msg : messages) {
        if (msg.role != ChatRole::Tool) {
            flush_pending();
            if (msg.role == ChatRole::Assistant) {
                call_ids.clear();
                for (const ToolCall& tc : msg.tool_calls) {
                    if (!tc.id.empty()) call_ids.push_back(tc.id);
                }
            }
            ordered.push_back(&msg);
        } else {
            const std::string& cid = (!msg.tool_call_id.empty() || !is_ref) ? msg.tool_call_id : msg.id;
            size_t match_pos = size_t(-1);
            if (!cid.empty()) {
                for (size_t idx = 0; idx < call_ids.size(); ++idx) {
                    if (call_ids[idx] == cid) {
                        match_pos = idx;
                        break;
                    }
                }
            }
            if (match_pos == size_t(-1)) unresolved = true;
            pending.push_back(PendingTool{match_pos, &msg});
        }
    }
    flush_pending();

    // With preserve_thinking = false, reasoning survives only on and after last user turn.
    ptrdiff_t last_user = -1;
    if (!opts.preserve_thinking) {
        for (size_t i = 0; i < ordered.size(); ++i) {
            if (ordered[i]->role == ChatRole::User) last_user = ptrdiff_t(i);
        }
    }

    std::vector<uint32_t> out;
    out.reserve(512);

    if (is_ref) {
        auto sp = [&](const std::string& s) {
            if (s.empty()) return;
            std::vector<uint32_t> ids = tok.encode(s, /*parse_special=*/true);
            out.insert(out.end(), ids.begin(), ids.end());
        };
        auto dt = [&](const std::string& s) {
            if (s.empty()) return;
            std::vector<uint32_t> ids = tok.encode(s, /*parse_special=*/false);
            out.insert(out.end(), ids.begin(), ids.end());
        };

        // 1. Always-emitted system header (effort + optional tools).
        // Mirrors encoding_qwen4.py lines 275-296, 369-380, 640-669.
        sp("<|im_start|>system\n");
        std::string effort_inst = "Reasoning effort is set to ";
        effort_inst.append(effort_str);
        effort_inst.push_back('.');
        dt(effort_inst);
        if (!opts.tools.empty()) {
            sp("\n\n");
            sp("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
               "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            for (const ChatTool& tool : opts.tools) {
                dt(serialize_tool(tool));
                sp("\n");
            }
            sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
            sp("<tool_call>\n");
            dt("<function={function-name}>\n"
               "<parameter={parameter-name}>\n"
               "{parameter-value}\n"
               "</parameter>\n"
               "</function>\n");
            sp("</tool_call>");
        }
        sp("<|im_end|>\n");

        // 2. Conversation messages (encoding_qwen4.py lines 289-307, 369-482).
        for (size_t i = 0; i < ordered.size(); ++i) {
            const ChatMessage& msg = *ordered[i];
            switch (msg.role) {
            case ChatRole::System:
            case ChatRole::Developer:
                sp("<|im_start|>system\n");
                dt(msg.content);
                sp("<|im_end|>\n");
                break;

            case ChatRole::User:
                sp("<|im_start|>user\n");
                if (!msg.image_token_counts.empty()) {
                    const uint32_t id_vs = require_token_id(tok, "<|vision_start|>");
                    const uint32_t id_ip = require_token_id(tok, "<|image_pad|>");
                    const uint32_t id_ve = require_token_id(tok, "<|vision_end|>");
                    for (uint32_t n_img : msg.image_token_counts) {
                        out.push_back(id_vs);
                        out.insert(out.end(), n_img, id_ip);
                        out.push_back(id_ve);
                    }
                }
                dt(msg.content);
                sp("<|im_end|>\n");
                break;

            case ChatRole::Assistant: {
                sp("<|im_start|>assistant\n");
                sp("<think>");
                const std::string reasoning =
                    (!opts.preserve_thinking && ptrdiff_t(i) < last_user)
                        ? std::string{}
                        : trim_ws(msg.reasoning_content);
                dt(reasoning);
                sp("</think>");

                const std::string content = trim_ws(msg.content);
                dt(content);

                for (const ToolCall& tc : msg.tool_calls) {
                    sp("<tool_call>\n");
                    std::string tc_body = "<function=" + tc.name + ">\n";
                    for (const ToolCallArg& arg : tc.arguments) {
                        tc_body += "<parameter=" + arg.name + ">\n";
                        tc_body += arg.value;
                        tc_body += "\n</parameter>\n";
                    }
                    tc_body += "</function>\n";
                    dt(tc_body);
                    sp("</tool_call>");
                }
                sp("<|im_end|>");
                sp("\n");
                break;
            }

            case ChatRole::Tool:
                sp("<|im_start|>tool\n");
                dt(msg.content);
                sp("\n<|im_end|>\n");
                break;
            }
        }

        // 3. Generation prompt (encoding_qwen4.py lines 309-318).
        if (opts.add_generation_prompt) {
            sp("<|im_start|>assistant\n");
            sp("<think>");
            if (opts.reasoning_effort == ReasoningEffort::Off) {
                sp("</think>");
            }
        }
        return out;
    }

    // Compat mode: tokenizer-compat/chat_template.jinja + sanitize_control_tokens=True.
    Sanitizer san(tok);
    auto emit_plain = [&](const std::string& s) { san.append_plain(s, out); };
    auto emit_user_seg = [&](const std::string& s) { san.append_sanitized(s, out); };

    // 1. Always-emitted system header (effort + optional tools).
    out.push_back(id_im_start);
    {
        std::string hdr = "system\nReasoning effort is set to ";
        hdr.append(effort_str);
        hdr.push_back('.');
        if (!opts.tools.empty()) {
            hdr += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                   "You are provided with function signatures within <tools></tools> XML tags:\n<tools>";
            emit_plain(hdr);
            for (const ChatTool& tool : opts.tools) {
                san.append_sanitized_with_affixes("\n", serialize_tool(tool), "", out);
            }
            emit_plain("\n</tools>\n\nIf you choose to call a function, use exactly this format:\n");
            out.push_back(id_tool_call);
            emit_plain(
                "\n<function={function-name}>\n"
                "<parameter={parameter-name}>\n"
                "{parameter-value}\n"
                "</parameter>\n"
                "</function>\n");
            out.push_back(id_tool_call_end);
        } else {
            emit_plain(hdr);
        }
    }
    out.push_back(id_im_end);
    emit_plain("\n");

    // 2. Conversation messages (in order; developer maps to system; user/system/tool untrimmed).
    for (size_t i = 0; i < ordered.size(); ++i) {
        const ChatMessage& msg = *ordered[i];
        switch (msg.role) {
        case ChatRole::System:
        case ChatRole::Developer:
            out.push_back(id_im_start);
            san.append_sanitized_with_affixes("system\n", msg.content, "", out);
            out.push_back(id_im_end);
            emit_plain("\n");
            break;

        case ChatRole::User:
            out.push_back(id_im_start);
            if (!msg.image_token_counts.empty()) {
                emit_plain("user\n");
                const uint32_t id_vs = require_token_id(tok, "<|vision_start|>");
                const uint32_t id_ip = require_token_id(tok, "<|image_pad|>");
                const uint32_t id_ve = require_token_id(tok, "<|vision_end|>");
                for (uint32_t n_img : msg.image_token_counts) {
                    out.push_back(id_vs);
                    out.insert(out.end(), n_img, id_ip);
                    out.push_back(id_ve);
                }
                san.append_sanitized_with_affixes("", msg.content, "", out);
            } else {
                san.append_sanitized_with_affixes("user\n", msg.content, "", out);
            }
            out.push_back(id_im_end);
            emit_plain("\n");
            break;

        case ChatRole::Assistant: {
            out.push_back(id_im_start);
            emit_plain("assistant\n");
            out.push_back(id_think_open);
            const std::string reasoning =
                (!opts.preserve_thinking && ptrdiff_t(i) < last_user)
                    ? std::string{}
                    : trim_ws(msg.reasoning_content);
            if (!reasoning.empty()) emit_user_seg(reasoning);
            out.push_back(id_think_close);

            const std::string content = trim_ws(msg.content);
            if (!content.empty()) emit_user_seg(content);

            for (const ToolCall& tc : msg.tool_calls) {
                out.push_back(id_tool_call);
                std::string tc_body = "\n<function=" + tc.name + ">\n";
                for (const ToolCallArg& arg : tc.arguments) {
                    tc_body += "<parameter=" + arg.name + ">\n";
                    tc_body += arg.value;
                    tc_body += "\n</parameter>\n";
                }
                tc_body += "</function>\n";
                emit_user_seg(tc_body);
                out.push_back(id_tool_call_end);
            }
            out.push_back(id_im_end);
            emit_plain("\n");
            break;
        }

        case ChatRole::Tool:
            out.push_back(id_im_start);
            san.append_sanitized_with_affixes("tool\n", msg.content, "\n", out);
            out.push_back(id_im_end);
            emit_plain("\n");
            break;
        }
    }

    // 3. Generation prompt
    if (opts.add_generation_prompt) {
        out.push_back(id_im_start);
        emit_plain("assistant\n");
        out.push_back(id_think_open);
        if (opts.reasoning_effort == ReasoningEffort::Off) {
            out.push_back(id_think_close);
        }
    }

    return out;
}

bool classify_chat_template_text(const std::string& tmpl, ChatTemplate* out) {
    if (tmpl.empty()) return false;
    if (tmpl.find("<IMPORTANT>") != std::string::npos ||
        tmpl.find("You have access to the following functions:") != std::string::npos ||
        tmpl.find("effort == 'medium'") != std::string::npos) {
        *out = ChatTemplate::FlashNext;
        return true;
    }
    if (tmpl.find("Supported efforts are xhigh, high, low and off") != std::string::npos ||
        tmpl.find("You are provided with function signatures within <tools></tools> XML tags:") !=
            std::string::npos ||
        (tmpl.find("Reasoning effort is set to ") != std::string::npos &&
         tmpl.find("'high'") != std::string::npos)) {
        *out = ChatTemplate::Qwen4;
        return true;
    }
    return false;
}

bool classify_model_name_str(const std::string& name, ChatTemplate* out) {
    if (name.empty()) return false;
    std::string lower = name;
    for (char& c : lower) {
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    }
    if (lower.find("flash") != std::string::npos ||
        lower.find("qwen3.8") != std::string::npos ||
        lower.find("qwen3.5") != std::string::npos) {
        *out = ChatTemplate::FlashNext;
        return true;
    }
    if (lower.find("qwen4") != std::string::npos ||
        lower.find("35b-a3b") != std::string::npos) {
        *out = ChatTemplate::Qwen4;
        return true;
    }
    return false;
}

std::string read_small_text_file(const std::filesystem::path& p, size_t max_bytes = 4u << 20) {
    std::ifstream in(p, std::ios::binary);
    if (!in) return {};
    in.seekg(0, std::ios::end);
    const std::streamoff sz = in.tellg();
    if (sz <= 0 || size_t(sz) > max_bytes) return {};
    in.seekg(0, std::ios::beg);
    std::string s(size_t(sz), '\0');
    in.read(s.data(), sz);
    s.resize(size_t(in.gcount()));
    return s;
}

} // namespace

ChatTemplate detect_chat_template(const GgufFile& gguf) {
    bool has_tmpl = false;
    const std::string tmpl = gguf.get_string("tokenizer.chat_template", &has_tmpl);
    ChatTemplate ct = ChatTemplate::FlashNext;
    if (has_tmpl && classify_chat_template_text(tmpl, &ct)) {
        return ct;
    }

    bool has_name = false;
    const std::string name = gguf.get_string("general.name", &has_name);
    if (has_name && classify_model_name_str(name, &ct)) {
        return ct;
    }
    return ChatTemplate::FlashNext;
}

bool detect_chat_template_dir(const std::string& dir, ChatTemplate* out) {
    if (!out || dir.empty()) return false;
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path base(dir);
    if (!fs::is_directory(base, ec)) return false;

    if (fs::is_regular_file(base / "chat_template.jinja", ec)) {
        const std::string tmpl = read_small_text_file(base / "chat_template.jinja");
        if (classify_chat_template_text(tmpl, out)) return true;
    }

    const fs::path tc_path = base / "tokenizer_config.json";
    if (fs::is_regular_file(tc_path, ec)) {
        const std::string tc_str = read_small_text_file(tc_path);
        if (!tc_str.empty()) {
            try {
                const mjson::Value tc = mjson::parse(tc_str);
                if (const mjson::Value* ct = tc.find("chat_template")) {
                    if (ct->is_string() && classify_chat_template_text(ct->s, out)) return true;
                    if (ct->is_array()) {
                        for (const auto& item : ct->arr) {
                            const mjson::Value* t = item.find("template");
                            if (t && t->is_string() && classify_chat_template_text(t->s, out)) return true;
                        }
                    }
                }
                if (const mjson::Value* am = tc.find("auto_map")) {
                    const std::string dump = mjson::canonical(*am);
                    if (dump.find("encoding_qwen4") != std::string::npos) {
                        *out = ChatTemplate::Qwen4;
                        return true;
                    }
                }
                if (tc.find("tiktoken_file") != nullptr) {
                    *out = ChatTemplate::Qwen4;
                    return true;
                }
                if (const mjson::Value* np = tc.find("name_or_path")) {
                    if (np->is_string() && classify_model_name_str(np->s, out)) return true;
                }
            } catch (...) {
            }
        }
    }

    const fs::path cfg_path = base / "config.json";
    if (fs::is_regular_file(cfg_path, ec)) {
        const std::string cfg_str = read_small_text_file(cfg_path);
        if (!cfg_str.empty()) {
            try {
                const mjson::Value cfg = mjson::parse(cfg_str);
                if (const mjson::Value* np = cfg.find("_name_or_path")) {
                    if (np->is_string() && classify_model_name_str(np->s, out)) return true;
                }
                if (const mjson::Value* mt = cfg.find("model_type")) {
                    if (mt->is_string() && mt->s == "qwen4_moe") {
                        *out = ChatTemplate::Qwen4;
                        return true;
                    }
                }
            } catch (...) {
            }
        }
    }

    if (fs::is_regular_file(base / "tiktoken.model", ec) &&
        !fs::is_regular_file(base / "tokenizer.json", ec)) {
        *out = ChatTemplate::Qwen4;
        return true;
    }

    const std::string dir_name = fs::absolute(base, ec).filename().string();
    if (classify_model_name_str(dir_name, out)) return true;
    return false;
}

ChatTemplate detect_chat_template(const std::string& hf_dir) {
    ChatTemplate ct = ChatTemplate::FlashNext;
    detect_chat_template_dir(hf_dir, &ct);
    return ct;
}

std::vector<uint32_t> format_chat(const Tokenizer& tok,
                                  const std::vector<ChatMessage>& messages,
                                  const ChatOptions& opts) {
    if (messages.empty()) {
        throw std::runtime_error("chat: No messages provided.");
    }
    switch (opts.chat_template) {
    case ChatTemplate::FlashNext:
        return format_chat_flash(tok, messages, opts);
    case ChatTemplate::Qwen4:
        return format_chat_qwen4(tok, messages, opts);
    }
    throw std::runtime_error("chat: unknown ChatTemplate");
}

} // namespace ember
