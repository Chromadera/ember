#include "ember/chat.h"

#include "gguf_writer.h"
#include "harness.h"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

std::string vec_dir() {
    const char* d = std::getenv("EMBER_TEST_VECTOR_DIR");
    if (d && *d) return d;
#ifdef EMBER_TEST_VECTOR_DIR
    return EMBER_TEST_VECTOR_DIR;
#else
    return "vectors";
#endif
}

std::string find_gguf_path() {
#ifdef EMBER_TEST_GGUF
    const char* p = EMBER_TEST_GGUF;
    if (p && *p) return p;
#endif
    if (const char* env_p = std::getenv("EMBER_TEST_GGUF")) {
        if (*env_p) return env_p;
    }
    const std::string fallback = vec_dir() + "/test_qwen_tok.gguf";
    if (std::filesystem::exists(fallback)) return fallback;
    return {};
}

struct ChatVectorCase {
    std::string name;
    ember::ChatOptions opts;
    std::vector<ember::ChatMessage> messages;
    std::vector<uint32_t> expected_ids;
};

std::vector<ChatVectorCase> load_chat_vectors(
    const std::string& path,
    ember::ChatTemplate tmpl,
    ember::ChatSegmentMode seg_mode = ember::ChatSegmentMode::Reference) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open chat vector file: " + path);

    auto read_u8 = [&]() -> uint8_t {
        uint8_t v = 0;
        if (!f.read(reinterpret_cast<char*>(&v), 1)) throw std::runtime_error("EOF u8");
        return v;
    };
    auto read_u32 = [&]() -> uint32_t {
        uint32_t v = 0;
        if (!f.read(reinterpret_cast<char*>(&v), 4)) throw std::runtime_error("EOF u32");
        return v;
    };
    auto read_str = [&]() -> std::string {
        uint32_t len = read_u32();
        std::string s(len, '\0');
        if (len > 0 && !f.read(s.data(), len)) throw std::runtime_error("EOF str");
        return s;
    };

    char magic[8] = {};
    if (!f.read(magic, 8)) throw std::runtime_error("EOF magic in " + path);
    int version = 0;
    if (std::memcmp(magic, "EMBCHV01", 8) == 0) {
        version = 1;
    } else if (std::memcmp(magic, "EMBCHV02", 8) == 0) {
        version = 2;
    } else if (std::memcmp(magic, "EMBCHV03", 8) == 0) {
        version = 3;
    } else {
        throw std::runtime_error("bad magic in " + path);
    }

    uint32_t n_cases = read_u32();
    std::vector<ChatVectorCase> out;
    out.reserve(n_cases);
    for (uint32_t i = 0; i < n_cases; ++i) {
        ChatVectorCase c;
        c.name = read_str();
        c.opts.chat_template = tmpl;
        c.opts.segment_mode = seg_mode;
        uint8_t eff = read_u8();
        switch (eff) {
        case 0: c.opts.reasoning_effort = ember::ReasoningEffort::XHigh; break;
        case 1: c.opts.reasoning_effort = ember::ReasoningEffort::High; break;
        case 2: c.opts.reasoning_effort = ember::ReasoningEffort::Medium; break;
        case 3: c.opts.reasoning_effort = ember::ReasoningEffort::Low; break;
        case 4: c.opts.reasoning_effort = ember::ReasoningEffort::Off; break;
        default: throw std::runtime_error("unknown effort");
        }
        c.opts.preserve_thinking = (read_u8() != 0);
        c.opts.add_generation_prompt = (read_u8() != 0);

        uint32_t n_tools = read_u32();
        for (uint32_t t = 0; t < n_tools; ++t) {
            ember::ChatTool ct;
            ct.raw_json = read_str();
            c.opts.tools.push_back(std::move(ct));
        }

        uint32_t n_msgs = read_u32();
        c.messages.reserve(n_msgs);
        for (uint32_t m = 0; m < n_msgs; ++m) {
            ember::ChatMessage msg;
            uint8_t role = read_u8();
            switch (role) {
            case 0: msg.role = ember::ChatRole::System; break;
            case 1: msg.role = ember::ChatRole::User; break;
            case 2: msg.role = ember::ChatRole::Assistant; break;
            case 3: msg.role = ember::ChatRole::Tool; break;
            case 4: msg.role = ember::ChatRole::Developer; break;
            default: throw std::runtime_error("unknown role");
            }
            msg.content = read_str();
            msg.reasoning_content = read_str();
            if (version >= 2) msg.tool_call_id = read_str();
            if (version >= 3) msg.id = read_str();
            uint32_t n_tc = read_u32();
            for (uint32_t k = 0; k < n_tc; ++k) {
                ember::ToolCall tc;
                if (version >= 2) tc.id = read_str();
                tc.name = read_str();
                uint32_t n_args = read_u32();
                for (uint32_t a = 0; a < n_args; ++a) {
                    ember::ToolCallArg arg;
                    arg.name = read_str();
                    arg.value = read_str();
                    tc.arguments.push_back(std::move(arg));
                }
                msg.tool_calls.push_back(std::move(tc));
            }
            c.messages.push_back(std::move(msg));
        }

        uint32_t n_ids = read_u32();
        c.expected_ids.resize(n_ids);
        if (n_ids > 0 &&
            !f.read(reinterpret_cast<char*>(c.expected_ids.data()), std::streamsize(n_ids) * 4)) {
            throw std::runtime_error("EOF ids");
        }
        out.push_back(std::move(c));
    }
    return out;
}

void verify_oracle_cases(const ember::Tokenizer& tok,
                         const std::vector<ChatVectorCase>& cases,
                         const char* label) {
    ember_test::expect_true(cases.size() >= 20, std::string(label) + ": >= 20 conversations");

    size_t mismatches = 0;
    for (const auto& c : cases) {
        auto got = ember::format_chat(tok, c.messages, c.opts);
        if (got != c.expected_ids) {
            size_t min_len = std::min(got.size(), c.expected_ids.size());
            size_t diff = min_len;
            for (size_t i = 0; i < min_len; ++i) {
                if (got[i] != c.expected_ids[i]) {
                    diff = i;
                    break;
                }
            }
            std::fprintf(stderr,
                         "CHAT MISMATCH [%s/%s]: got_len=%zu exp_len=%zu first_diff=%zu (got=%u '%s' exp=%u '%s')\n",
                         label, c.name.c_str(), got.size(), c.expected_ids.size(), diff,
                         diff < got.size() ? got[diff] : 0u,
                         diff < got.size() ? tok.token_text(got[diff]).c_str() : "",
                         diff < c.expected_ids.size() ? c.expected_ids[diff] : 0u,
                         diff < c.expected_ids.size() ? tok.token_text(c.expected_ids[diff]).c_str() : "");
            ++mismatches;
            ember_test::fail(std::string(label) + ":" + c.name + " mismatch");
        }
    }
    std::printf("  %s conversations verified: %zu, mismatches=%zu\n",
                label, cases.size(), mismatches);
    ember_test::expect_eq(mismatches, 0u, (std::string(label) + " oracle mismatches").c_str());
}

EMBER_TEST(chat_validation_and_efforts) {
    const std::string path = find_gguf_path();
    if (path.empty()) {
        std::printf("  [skip] no GGUF/fallback vocab present for chat_validation_and_efforts\n");
        return;
    }
    ember::Tokenizer tok = ember::Tokenizer::load(path);

    // Empty messages throws for both templates
    EXPECT_THROW_MSG(([&]() { ember::format_chat(tok, {}); }), "No messages", "empty messages");
    {
        ember::ChatOptions o;
        o.chat_template = ember::ChatTemplate::Qwen4;
        EXPECT_THROW_MSG(([&]() { ember::format_chat(tok, {}, o); }),
                         "No messages", "qwen4 empty messages");
    }

    // FlashNext: non-leading system message & missing user query & Developer role throw
    EXPECT_THROW_MSG(([&]() {
        ember::format_chat(tok, {
            {ember::ChatRole::User, "hi", "", {}},
            {ember::ChatRole::System, "late", "", {}},
        });
    }), "beginning", "late system message");

    EXPECT_THROW_MSG(([&]() {
        ember::format_chat(tok, {
            {ember::ChatRole::System, "sys", "", {}},
            {ember::ChatRole::Assistant, "hi", "", {}},
        });
    }), "No user query", "no user query");

    EXPECT_THROW_MSG(([&]() {
        ember::format_chat(tok, {{ember::ChatRole::Developer, "dev", "", {}}});
    }), "Developer", "FlashNext rejects Developer");

    // FlashNext: default ChatOptions and High both alias XHigh
    std::vector<ember::ChatMessage> msgs = {{ember::ChatRole::User, "hello", "", {}}};
    ember::ChatOptions o_xh, o_h, o_def;
    o_xh.reasoning_effort = ember::ReasoningEffort::XHigh;
    o_h.reasoning_effort = ember::ReasoningEffort::High;
    auto id_xh = ember::format_chat(tok, msgs, o_xh);
    auto id_h = ember::format_chat(tok, msgs, o_h);
    auto id_def = ember::format_chat(tok, msgs, o_def);
    ember_test::expect_true(id_xh == id_h, "FlashNext High aliases XHigh");
    ember_test::expect_true(id_xh == id_def, "FlashNext default aliases XHigh");

    // Qwen4: Medium throws; High is default; High != XHigh
    ember::ChatOptions q4_med, q4_h, q4_xh, q4_def;
    q4_med.chat_template = ember::ChatTemplate::Qwen4;
    q4_med.reasoning_effort = ember::ReasoningEffort::Medium;
    EXPECT_THROW_MSG(([&]() { ember::format_chat(tok, msgs, q4_med); }),
                     "Medium", "Qwen4 rejects Medium");

    q4_def.chat_template = ember::ChatTemplate::Qwen4;
    q4_h.chat_template = ember::ChatTemplate::Qwen4;
    q4_h.reasoning_effort = ember::ReasoningEffort::High;
    q4_xh.chat_template = ember::ChatTemplate::Qwen4;
    q4_xh.reasoning_effort = ember::ReasoningEffort::XHigh;
    auto q4_id_def = ember::format_chat(tok, msgs, q4_def);
    auto q4_id_h = ember::format_chat(tok, msgs, q4_h);
    auto q4_id_xh = ember::format_chat(tok, msgs, q4_xh);
    ember_test::expect_true(q4_id_def == q4_id_h, "Qwen4 default is High");
    ember_test::expect_true(q4_id_h != q4_id_xh, "Qwen4 High != XHigh");

    // Structured ChatTool matches raw_json ChatTool on both templates
    ember::ChatTool t_struct;
    t_struct.name = "get_weather";
    t_struct.description = "Get current weather for a city.";
    t_struct.parameters_json =
        "{\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}";
    ember::ChatTool t_raw;
    t_raw.raw_json =
        "{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", "
        "\"description\": \"Get current weather for a city.\", "
        "\"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}";
    ember::ChatOptions o1, o2;
    o1.tools = {t_struct};
    o2.tools = {t_raw};
    ember_test::expect_true(ember::format_chat(tok, msgs, o1) == ember::format_chat(tok, msgs, o2),
                            "FlashNext structured ChatTool matches raw_json");
    o1.chat_template = ember::ChatTemplate::Qwen4;
    o2.chat_template = ember::ChatTemplate::Qwen4;
    ember_test::expect_true(ember::format_chat(tok, msgs, o1) == ember::format_chat(tok, msgs, o2),
                            "Qwen4 structured ChatTool matches raw_json");
}

EMBER_TEST(chat_detect_template_from_gguf) {
    const std::string tmp_base = vec_dir() + "/tmp_detect_";
    auto check_meta = [&](const std::string& tag,
                          const std::string& gen_name,
                          const std::string& tmpl,
                          ember::ChatTemplate expected) {
        ember_test::GgufBuilder gb;
        if (!gen_name.empty()) gb.kv_string("general.name", gen_name);
        if (!tmpl.empty()) gb.kv_string("tokenizer.chat_template", tmpl);
        gb.finalize();
        const std::string p = tmp_base + tag + ".gguf";
        ember_test::write_file(p, gb.bytes());
        ember::GgufFile g = ember::GgufFile::open(p);
        ember_test::expect_true(ember::detect_chat_template(g) == expected,
                                "detect_chat_template: " + tag);
        std::filesystem::remove(p);
    };

    check_meta("name_qwen4", "Qwen4-35B-A3B", "", ember::ChatTemplate::Qwen4);
    check_meta("name_flash", "Qwen3.8-Flash-Next GSQ-RCO", "", ember::ChatTemplate::FlashNext);
    check_meta("tmpl_flash", "Qwen4-35B-A3B",
               "{% if effort == 'medium' %}<IMPORTANT>{% endif %}",
               ember::ChatTemplate::FlashNext);
    check_meta("tmpl_qwen4", "",
               "Supported efforts are xhigh, high, low and off.",
               ember::ChatTemplate::Qwen4);

    // Also test against the fallback/real GGUF metadata when available
    const std::string real_or_tok = find_gguf_path();
    if (!real_or_tok.empty()) {
        ember::GgufFile g_real = ember::GgufFile::open(real_or_tok);
        ember_test::expect_true(ember::detect_chat_template(g_real) == ember::ChatTemplate::FlashNext,
                                "loaded GGUF detected as FlashNext");
        if (const auto* q4_ref = g_real.find("tokenizer.chat_template.qwen4_ref")) {
            check_meta("real_qwen4_jinja", "", q4_ref->as_string("q4_ref"), ember::ChatTemplate::Qwen4);
        }
    }
}

EMBER_TEST(chat_oracle_parity_24_conversations) {
    const std::string path = find_gguf_path();
    const std::string vec_path = vec_dir() + "/chat_vectors.bin";
    if (path.empty() || !std::filesystem::exists(vec_path)) {
        std::printf("  [skip] FlashNext chat oracle vectors absent (configure -DEMBER_HF_DIR=... to generate)\n");
        return;
    }
    ember::Tokenizer tok = ember::Tokenizer::load(path, ember::TokenizerOptions::FlashNext());
    const auto cases = load_chat_vectors(vec_path, ember::ChatTemplate::FlashNext);
    verify_oracle_cases(tok, cases, "FlashNext");
}

EMBER_TEST(chat_qwen4_oracle_parity) {
    const std::string path = find_gguf_path();
    const std::string vec_path = vec_dir() + "/chat_vectors_qwen4.bin";
    if (path.empty() || !std::filesystem::exists(vec_path)) {
        std::printf("  [skip] Qwen4 compat chat oracle vectors absent (configure -DEMBER_HF_DIR=... to generate)\n");
        return;
    }
    ember::Tokenizer tok = ember::Tokenizer::load(path, ember::TokenizerOptions::Qwen4());
    const auto cases = load_chat_vectors(
        vec_path,
        ember::ChatTemplate::Qwen4,
        ember::ChatSegmentMode::Compat);
    verify_oracle_cases(tok, cases, "Qwen4-Compat");
}

EMBER_TEST(chat_qwen4_reference_unit_and_parity) {
    const std::string path = find_gguf_path();
    if (path.empty()) {
        std::printf("  [skip] no GGUF/fallback vocab present for Qwen4 reference chat parity\n");
        return;
    }
    ember::Tokenizer tok = ember::Tokenizer::load(path, ember::TokenizerOptions::Qwen4());

    // 1. Default ChatOptions::segment_mode is Reference
    ember::ChatOptions def_opts;
    ember_test::expect_true(def_opts.segment_mode == ember::ChatSegmentMode::Reference,
                            "default segment_mode is Reference");

    // 2. Exact README-tokenizer.md "<think>" sequence: Reference vs Compat
    const std::vector<ember::ChatMessage> readme_msgs = {
        {ember::ChatRole::User, "Write a Python function to merge two sorted linked lists. <think>", "", {}},
    };
    ember::ChatOptions ref_opts;
    ref_opts.chat_template = ember::ChatTemplate::Qwen4;
    auto got_ref = ember::format_chat(tok, readme_msgs, ref_opts);
    const std::vector<uint32_t> expected_readme = {
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198,
        248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278,
        11140, 13, 361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068,
    };
    ember_test::expect_true(got_ref == expected_readme, "README reference <think> token sequence");

    ember::ChatOptions compat_opts = ref_opts;
    compat_opts.segment_mode = ember::ChatSegmentMode::Compat;
    auto got_compat = ember::format_chat(tok, readme_msgs, compat_opts);
    ember_test::expect_true(got_compat != got_ref, "Compat differs from Reference on <think>");
    // Compat splits: [..., 13 '.', 220 ' ', 13314 '<th', 741 'ink', 29 '>', 248046, 198, 248045, 74455, 198, 248068]
    ember_test::expect_eq(got_compat[got_compat.size() - 10], 220u, "compat splits ' '");
    ember_test::expect_eq(got_compat[got_compat.size() - 9], 13314u, "compat splits '<th'");
    ember_test::expect_eq(got_compat[got_compat.size() - 8], 741u, "compat splits 'ink'");
    ember_test::expect_eq(got_compat[got_compat.size() - 7], 29u, "compat splits '>'");

    // 2b. Legacy ChatMessage::id fallback reorders in Reference mode, not in Compat mode
    ember::ChatMessage m_asst{ember::ChatRole::Assistant, "", "think", {}};
    m_asst.tool_calls.push_back({"fn_a", {}, "id_1"});
    m_asst.tool_calls.push_back({"fn_b", {}, "id_2"});
    ember::ChatMessage m_t2{ember::ChatRole::Tool, "second_val", "", {}};
    m_t2.id = "id_2";
    ember::ChatMessage m_t1{ember::ChatRole::Tool, "first_val", "", {}};
    m_t1.id = "id_1";
    const std::vector<ember::ChatMessage> id_msgs = {
        {ember::ChatRole::User, "go", "", {}},
        m_asst,
        m_t2,
        m_t1,
    };
    std::string ref_s = tok.decode(ember::format_chat(tok, id_msgs, ref_opts));
    std::string cmp_s = tok.decode(ember::format_chat(tok, id_msgs, compat_opts));
    ember_test::expect_true(ref_s.find("first_val") < ref_s.find("second_val"),
                            "Reference reorders via ChatMessage::id fallback");
    ember_test::expect_true(cmp_s.find("second_val") < cmp_s.find("first_val"),
                            "Compat does not fall back to ChatMessage::id");

    // 3. Full Qwen4 Reference oracle parity (>= 26 conversations when generated)
    const std::string ref_vec = vec_dir() + "/chat_vectors_qwen4_ref.bin";
    if (!std::filesystem::exists(ref_vec)) {
        std::printf("  [skip] Qwen4 reference oracle vectors absent (unit checks passed)\n");
        return;
    }
    const auto ref_cases = load_chat_vectors(
        ref_vec,
        ember::ChatTemplate::Qwen4,
        ember::ChatSegmentMode::Reference);
    ember_test::expect_true(ref_cases.size() >= 26, "Qwen4 Reference >= 26 conversations");
    verify_oracle_cases(tok, ref_cases, "Qwen4-Reference");
}

} // namespace

int main() {
    return ember_test::run_all();
}
