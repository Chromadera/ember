// ember — Qwen4 / Qwen3.5 chat formatting into token IDs (P1t, P1u, P1t-c).
//
// Supports:
//   - ChatTemplate::FlashNext (upstream Qwen3.8-Flash-Next chat_template.jinja)
//   - ChatTemplate::Qwen4     (Qwen/Qwen4-35B-A3B):
//       * ChatSegmentMode::Reference (default): ports encoding_qwen4.py segment
//         rendering (control segments allow_special=true, data segments allow_special=false
//         without added-token splitting, exact segment boundaries, tool_call_id->id fallback).
//       * ChatSegmentMode::Compat: tokenizer-compat/chat_template.jinja paired with
//         sanitize_control_tokens=True (splits added tokens in user data).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "ember/gguf.h"
#include "ember/tokenizer.h"

namespace ember {

enum class ChatTemplate {
    FlashNext, // Qwen3.8-Flash-Next (efforts: xhigh/medium/low/off; high aliases xhigh)
    Qwen4,     // Qwen4-35B-A3B (efforts: xhigh, high [default], low, off)
};

enum class ChatSegmentMode {
    Reference, // Qwen4 encoding_qwen4.py segment rendering (default for Qwen4)
    Compat,    // Qwen4 tokenizer-compat/chat_template.jinja + sanitize_control_tokens=True
};

enum class ChatRole {
    System,
    Developer, // mapped to "system" in Qwen4; rejected in FlashNext
    User,
    Assistant,
    Tool,
};

enum class ReasoningEffort {
    XHigh,  // FlashNext default; Qwen4 highest effort
    High,   // Qwen4 default; aliases XHigh in FlashNext
    Medium, // FlashNext only (thinking enabled, no instruction); invalid for Qwen4
    Low,    // brief reasoning instruction / low effort
    Off,    // enable_thinking = false
};

struct ToolCallArg {
    std::string name;
    std::string value; // string value verbatim, or JSON-formatted value for non-strings
};

struct ToolCall {
    std::string name;
    std::vector<ToolCallArg> arguments;
    std::string id = {};
};

struct ChatMessage {
    ChatRole role = ChatRole::User;
    std::string content;
    std::string reasoning_content;
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id = {};
    std::string id = {}; // legacy fallback for tool_call_id in Qwen4 Reference mode
    // Optional multimodal image token counts for User messages: each entry `n` emits
    // `<|vision_start|>` + `n` copies of `<|image_pad|>` + `<|vision_end|>` before `content`.
    std::vector<uint32_t> image_token_counts = {};
};

struct ChatTool {
    // If `raw_json` is non-empty, it is emitted verbatim inside <tools>...</tools>.
    // Otherwise `name`, `description`, and `parameters_json` are serialized in
    // Python `tojson` format (": " and ", " separators).
    std::string raw_json;
    std::string name;
    std::string description;
    std::string parameters_json;
};

struct ChatOptions {
    ChatTemplate chat_template = ChatTemplate::FlashNext;
    ChatSegmentMode segment_mode = ChatSegmentMode::Reference; // used by Qwen4; FlashNext unchanged
    ReasoningEffort reasoning_effort = ReasoningEffort::High;
    bool preserve_thinking = true;
    bool add_generation_prompt = true;
    std::vector<ChatTool> tools;
};

// Detect ChatTemplate from GGUF metadata (`tokenizer.chat_template` first, then
// `general.name`). Defaults to ChatTemplate::FlashNext when ambiguous.
ChatTemplate detect_chat_template(const GgufFile& gguf);

// Inspect a HuggingFace model/tokenizer directory (chat_template.jinja,
// tokenizer_config.json, config.json, tiktoken.model).
// Writes *out and returns true when a clear signal is found; returns false if ambiguous.
bool detect_chat_template_dir(const std::string& dir, ChatTemplate* out);
ChatTemplate detect_chat_template(const std::string& hf_dir);

// Format `messages` + `opts` into token IDs using `tok`.
// Throws std::runtime_error on invalid message structure or missing control tokens.
std::vector<uint32_t> format_chat(const Tokenizer& tok,
                                  const std::vector<ChatMessage>& messages,
                                  const ChatOptions& opts = {});

} // namespace ember
