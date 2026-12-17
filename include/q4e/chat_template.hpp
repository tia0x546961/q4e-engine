#pragma once

#include "q4e/json.hpp"

#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace q4e {

// Map: tool_name -> (param_name -> JSON Schema "type", e.g. "string", "integer", "boolean", "array", "object")
using ToolSchemaMap = std::unordered_map<std::string, std::unordered_map<std::string, std::string>>;

struct RenderedPrompt {
    std::string prompt;
    bool enable_thinking = true;
    ToolSchemaMap tool_schemas;
    size_t system_prefix_bytes  = 0; // byte offset right after <|im_start|>system...<|im_end|> (BPE-safe!)
    size_t pre_gen_prefix_bytes = 0; // byte offset right before final <|im_start|>assistant\n (BPE-safe!)
};

// Render an OpenAI /v1/chat/completions JSON request body into Qwen4 ChatML prompt text.
// Matches Qwen4 chat_template.jinja (reasoning_effort, enable_thinking, <tools>, <tool_call>, <tool_response>).
RenderedPrompt render_openai_prompt(const Json& req);

// Render an Anthropic /v1/messages JSON request body into Qwen4 ChatML prompt text.
// Maps system, tools (input_schema), thinking/effort, text/thinking/tool_use/tool_result content blocks.
RenderedPrompt render_anthropic_prompt(const Json& req);

enum class DeltaKind {
    Thinking,
    Text,
    ToolCall,
};

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json; // valid compact JSON object string
};

struct StreamDelta {
    DeltaKind kind = DeltaKind::Text;
    std::string text;           // for Thinking / Text
    ParsedToolCall tool_call;   // for ToolCall
};

// Incremental stateful parser for Qwen4 assistant output:
// - Safely holds incomplete UTF-8 byte sequences across BPE token boundaries
// - Splits <think>...</think> reasoning from main text
// - Extracts <tool_call><function=NAME><parameter=K>V</parameter></function></tool_call> into JSON tool calls
// - Never leaks partial XML tag prefixes into SSE deltas
class Qwen4StreamParser {
public:
    Qwen4StreamParser(bool starts_in_thinking, ToolSchemaMap schemas = {}, std::string id_prefix = "call_");

    void feed(std::string_view raw_bytes, std::vector<StreamDelta>& out);
    void finish(std::vector<StreamDelta>& out, bool truncated = false);

    bool has_tool_calls() const { return tool_call_count_ > 0; }
    int  tool_call_count() const { return tool_call_count_; }

private:
    enum class State {
        Thinking,
        PostThinkSkipWs,
        Text,
        InToolCall,
    };

    State state_ = State::Text;
    ToolSchemaMap schemas_;
    std::string id_prefix_;
    std::string utf8_buf_;
    std::string buf_;
    std::string tc_buf_;
    int tool_call_count_ = 0;

    void process_valid_utf8(std::string_view chunk, std::vector<StreamDelta>& out);
    bool parse_tool_call_block(std::string_view body, ParsedToolCall& tc);
    static size_t trailing_prefix_match(std::string_view s, std::string_view tag);
};

} // namespace q4e
