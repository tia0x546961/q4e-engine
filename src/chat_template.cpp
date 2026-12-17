#include "q4e/chat_template.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>

namespace q4e {

namespace {

std::string trim_ws(std::string_view s) {
    size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return std::string(s.substr(b, e - b));
}

std::string render_openai_content(const Json* content) {
    if (!content || content->is_null()) return "";
    if (content->is_string()) return content->as_string();
    if (content->is_array()) {
        std::string out;
        for (const auto& item : content->aval) {
            if (item.is_string()) {
                out += item.as_string();
            } else if (item.is_object()) {
                const Json* type = item.find("type");
                std::string t = type ? type->as_string() : "";
                if (t == "image" || t == "image_url" || item.contains("image") || item.contains("image_url")) {
                    out += "<|vision_start|><|image_pad|><|vision_end|>";
                } else if (t == "video" || item.contains("video")) {
                    out += "<|vision_start|><|video_pad|><|vision_end|>";
                } else if (const Json* txt = item.find("text")) {
                    out += txt->as_string();
                }
            }
        }
        return out;
    }
    return content->dump();
}

void extract_tool_schema(const Json& fn_obj, ToolSchemaMap& schemas) {
    const Json* name_j = fn_obj.find("name");
    if (!name_j || !name_j->is_string()) return;
    const std::string& name = name_j->as_string();
    const Json* params = fn_obj.find("parameters");
    if (!params) params = fn_obj.find("input_schema");
    if (!params || !params->is_object()) return;
    const Json* props = params->find("properties");
    if (!props || !props->is_object()) return;
    auto& pmap = schemas[name];
    for (const auto& kv : props->oval) {
        if (kv.second.is_object()) {
            if (const Json* tj = kv.second.find("type")) {
                if (tj->is_string()) {
                    pmap[kv.first] = tj->as_string();
                } else if (tj->is_array() && !tj->aval.empty()) {
                    // e.g. ["string", "null"] -> pick first non-null type
                    for (const auto& titem : tj->aval) {
                        if (titem.is_string() && titem.as_string() != "null") {
                            pmap[kv.first] = titem.as_string();
                            break;
                        }
                    }
                }
            }
        }
    }
}

std::string normalize_reasoning_effort(std::string effort, bool enable_thinking) {
    if (!enable_thinking) return "off";
    for (char& c : effort) c = (char)std::tolower((unsigned char)c);
    if (effort == "off" || effort == "none" || effort == "disabled") return "off";
    if (effort == "low" || effort == "minimal" || effort == "medium") return "low";
    if (effort == "xhigh" || effort == "max") return "xhigh";
    // Official Qwen4 chat_template supports only ('xhigh', 'high', 'low', 'off'), defaulting to 'high'.
    return "high";
}

std::string reasoning_instruction_for_effort(const std::string& normalized_effort) {
    return "Reasoning effort is set to " + normalized_effort + ".";
}

void append_tools_system_block(std::string& out,
                               const std::string& reasoning_instructions,
                               const std::vector<Json>& openai_tools,
                               const std::string& merged_system) {
    if (!openai_tools.empty()) {
        out += "<|im_start|>system\n";
        if (!reasoning_instructions.empty()) {
            out += reasoning_instructions;
            out += "\n\n";
        }
        out += "# Tools\n\nYou have access to the following functions:\n\n<tools>";
        for (const auto& t : openai_tools) {
            out += "\n";
            t.dump_to(out);
        }
        out += "\n</tools>";
        out += "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
               "<tool_call>\n"
               "<function=example_function_name>\n"
               "<parameter=example_parameter_1>\n"
               "value_1\n"
               "</parameter>\n"
               "<parameter=example_parameter_2>\n"
               "This is the value for the second parameter\n"
               "that can span\n"
               "multiple lines\n"
               "</parameter>\n"
               "</function>\n"
               "</tool_call>\n\n"
               "<IMPORTANT>\n"
               "Reminder:\n"
               "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
               "- Required parameters MUST be specified\n"
               "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
               "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
               "</IMPORTANT>";
        if (!merged_system.empty()) {
            out += "\n\n";
            out += merged_system;
        }
        out += "<|im_end|>\n";
    } else {
        if (!merged_system.empty()) {
            out += "<|im_start|>system\n";
            if (!reasoning_instructions.empty()) {
                out += reasoning_instructions;
                out += "\n\n";
            }
            out += merged_system;
            out += "<|im_end|>\n";
        } else if (!reasoning_instructions.empty()) {
            out += "<|im_start|>system\n";
            out += reasoning_instructions;
            out += "<|im_end|>\n";
        }
    }
}

void append_tool_call_xml(std::string& out, const std::string& name, const Json& args_obj, bool is_first, bool has_prior_content) {
    if (is_first) {
        if (has_prior_content) out += "\n\n<tool_call>\n<function=";
        else                   out += "<tool_call>\n<function=";
    } else {
        out += "\n<tool_call>\n<function=";
    }
    out += name;
    out += ">\n";
    if (args_obj.is_object()) {
        for (const auto& kv : args_obj.oval) {
            out += "<parameter=";
            out += kv.first;
            out += ">\n";
            if (kv.second.is_string()) {
                out += kv.second.as_string();
            } else {
                kv.second.dump_to(out);
            }
            out += "\n</parameter>\n";
        }
    }
    out += "</function>\n</tool_call>";
}

void split_inline_think(const std::string& raw, std::string& reasoning_out, std::string& content_out) {
    std::string s = trim_ws(raw);
    if (s.rfind("<think>", 0) == 0) {
        size_t end = s.find("</think>");
        if (end != std::string::npos) {
            reasoning_out = trim_ws(s.substr(7, end - 7));
            content_out   = trim_ws(s.substr(end + 8));
            return;
        }
    }
    content_out = std::move(s);
}

// Convert a raw XML parameter string to a Json value using schema hints when available.
Json parse_param_value(const std::string& val, const std::string* schema_type) {
    if (schema_type && *schema_type == "string") {
        return Json(val);
    }
    std::string trimmed = trim_ws(val);
    if (schema_type) {
        if (*schema_type == "boolean" || *schema_type == "integer" || *schema_type == "number" ||
            *schema_type == "array" || *schema_type == "object") {
            Json parsed;
            if (Json::parse(trimmed, parsed)) return parsed;
            return Json(val);
        }
    }
    // No explicit schema type: parse obvious JSON structured/primitive values safely
    if (trimmed == "true")  return Json(true);
    if (trimmed == "false") return Json(false);
    if (trimmed == "null")  return Json(nullptr);
    if (!trimmed.empty() && (trimmed[0] == '{' || trimmed[0] == '[')) {
        Json parsed;
        if (Json::parse(trimmed, parsed)) return parsed;
    }
    if (!trimmed.empty() && (trimmed[0] == '-' || std::isdigit((unsigned char)trimmed[0]))) {
        // Avoid converting strings with leading zeros like "007" or phone numbers unless valid JSON number
        bool valid_num_prefix = !(trimmed.size() > 1 && trimmed[0] == '0' && std::isdigit((unsigned char)trimmed[1]));
        if (valid_num_prefix) {
            Json parsed;
            if (Json::parse(trimmed, parsed) && parsed.is_number()) return parsed;
        }
    }
    return Json(val);
}

} // namespace

RenderedPrompt render_openai_prompt(const Json& req) {
    RenderedPrompt res;
    res.enable_thinking = true;

    // 1. Resolve enable_thinking + reasoning_effort
    std::string effort = "high";
    if (const Json* kwargs = req.find("chat_template_kwargs"); kwargs && kwargs->is_object()) {
        if (const Json* et = kwargs->find("enable_thinking"); et && et->is_bool()) {
            res.enable_thinking = et->as_bool();
        }
        if (const Json* re = kwargs->find("reasoning_effort"); re && re->is_string()) {
            effort = re->as_string();
        }
    }
    if (const Json* et = req.find("enable_thinking"); et && et->is_bool()) {
        res.enable_thinking = et->as_bool();
    }
    if (const Json* re = req.find("reasoning_effort"); re && re->is_string()) {
        effort = re->as_string();
    }
    // Also support OpenAI `reasoning: {"effort": "..."}` object
    if (const Json* r = req.find("reasoning"); r && r->is_object()) {
        if (const Json* ef = r->find("effort"); ef && ef->is_string()) {
            effort = ef->as_string();
        }
    }

    std::string normalized_effort = normalize_reasoning_effort(effort, res.enable_thinking);
    res.enable_thinking = (normalized_effort != "off");

    std::string reasoning_instructions = reasoning_instruction_for_effort(normalized_effort);

    // 2. Collect tools & schemas
    std::vector<Json> openai_tools;
    if (const Json* tools = req.find("tools"); tools && tools->is_array()) {
        for (const auto& t : tools->aval) {
            if (!t.is_object()) continue;
            openai_tools.push_back(t);
            if (const Json* fn = t.find("function"); fn && fn->is_object()) {
                extract_tool_schema(*fn, res.tool_schemas);
            } else {
                extract_tool_schema(t, res.tool_schemas);
            }
        }
    }

    // 3. Merge leading system/developer messages
    const Json* msgs_j = req.find("messages");
    const std::vector<Json> empty_msgs;
    const auto& msgs = (msgs_j && msgs_j->is_array()) ? msgs_j->aval : empty_msgs;

    size_t num_sys = 0;
    std::string merged_system;
    while (num_sys < msgs.size()) {
        const auto& m = msgs[num_sys];
        const Json* rj = m.find("role");
        std::string role = rj ? rj->as_string() : "";
        if (role != "system" && role != "developer") break;
        std::string sc = trim_ws(render_openai_content(m.find("content")));
        if (!sc.empty()) {
            if (!merged_system.empty()) merged_system += '\n';
            merged_system += sc;
        }
        ++num_sys;
    }

    // 4. Emit system block (with reasoning instructions + tools)
    res.prompt.reserve(4096);
    append_tools_system_block(res.prompt, reasoning_instructions, openai_tools, merged_system);
    if (res.prompt.size() > 1 && res.prompt.back() == '\n') {
        res.system_prefix_bytes = res.prompt.size() - 1;
    }

    // 5. Render conversation turns
    bool in_tool_group = false;
    for (size_t i = num_sys; i < msgs.size(); ++i) {
        const auto& m = msgs[i];
        const Json* rj = m.find("role");
        std::string role = rj ? rj->as_string() : "user";
        std::string content = trim_ws(render_openai_content(m.find("content")));

        if (role != "tool" && in_tool_group) {
            res.prompt += "<|im_end|>\n";
            in_tool_group = false;
        }

        if (role == "system" || role == "developer") {
            res.prompt += "<|im_start|>system\n";
            res.prompt += content;
            res.prompt += "<|im_end|>\n";
        } else if (role == "user") {
            res.prompt += "<|im_start|>user\n";
            res.prompt += content;
            res.prompt += "<|im_end|>\n";
        } else if (role == "assistant") {
            std::string reasoning;
            if (const Json* rc = m.find("reasoning_content"); rc && rc->is_string()) {
                reasoning = trim_ws(rc->as_string());
            } else if (const Json* r2 = m.find("reasoning"); r2 && r2->is_string()) {
                reasoning = trim_ws(r2->as_string());
            }
            if (reasoning.empty() && content.rfind("<think>", 0) == 0) {
                std::string stripped;
                split_inline_think(content, reasoning, stripped);
                content = std::move(stripped);
            }
            res.prompt += "<|im_start|>assistant\n<think>\n";
            res.prompt += reasoning;
            res.prompt += "\n</think>\n\n";
            res.prompt += content;

            if (const Json* tcs = m.find("tool_calls"); tcs && tcs->is_array()) {
                bool first_tc = true;
                for (const auto& tc : tcs->aval) {
                    const Json* fn = tc.find("function");
                    const Json& fobj = (fn && fn->is_object()) ? *fn : tc;
                    const Json* nj = fobj.find("name");
                    if (!nj || !nj->is_string()) continue;

                    Json args_obj = Json::object();
                    if (const Json* aj = fobj.find("arguments")) {
                        if (aj->is_object()) {
                            args_obj = *aj;
                        } else if (aj->is_string()) {
                            std::string astr = trim_ws(aj->as_string());
                            if (!astr.empty()) {
                                Json parsed;
                                if (Json::parse(astr, parsed) && parsed.is_object()) {
                                    args_obj = std::move(parsed);
                                }
                            }
                        }
                    }
                    append_tool_call_xml(res.prompt, nj->as_string(), args_obj, first_tc, !content.empty());
                    first_tc = false;
                }
            }
            res.prompt += "<|im_end|>\n";
        } else if (role == "tool") {
            if (!in_tool_group) {
                res.prompt += "<|im_start|>user";
                in_tool_group = true;
            }
            res.prompt += "\n<tool_response>\n";
            res.prompt += content;
            res.prompt += "\n</tool_response>";
        }
    }
    if (in_tool_group) {
        res.prompt += "<|im_end|>\n";
    }

    // 6. Generation prompt
    if (res.prompt.size() > 1 && res.prompt.back() == '\n') {
        res.pre_gen_prefix_bytes = res.prompt.size() - 1;
    }
    res.prompt += "<|im_start|>assistant\n";
    if (res.enable_thinking) {
        res.prompt += "<think>\n";
    } else {
        res.prompt += "<think>\n\n</think>\n\n";
    }
    return res;
}

RenderedPrompt render_anthropic_prompt(const Json& req) {
    RenderedPrompt res;
    res.enable_thinking = true;

    // 1. Resolve thinking / effort from Anthropic request fields
    std::string effort = "high";
    if (const Json* th = req.find("thinking"); th && th->is_object()) {
        if (const Json* tj = th->find("type"); tj && tj->is_string()) {
            const std::string& tt = tj->as_string();
            if (tt == "disabled") {
                res.enable_thinking = false;
            } else {
                res.enable_thinking = true;
            }
        }
        if (const Json* bt = th->find("budget_tokens"); bt && bt->is_number()) {
            int64_t b = bt->as_int();
            if (b > 0 && b <= 4096) effort = "low";
            else if (b > 4096 && b <= 16384) effort = "high";
            else if (b > 16384) effort = "xhigh";
        }
    }
    if (const Json* oc = req.find("output_config"); oc && oc->is_object()) {
        if (const Json* ef = oc->find("effort"); ef && ef->is_string()) {
            effort = ef->as_string();
        }
    }
    if (const Json* re = req.find("reasoning_effort"); re && re->is_string()) {
        effort = re->as_string();
    }
    std::string normalized_effort = normalize_reasoning_effort(effort, res.enable_thinking);
    res.enable_thinking = (normalized_effort != "off");
    std::string reasoning_instructions = reasoning_instruction_for_effort(normalized_effort);

    // 2. Convert Anthropic tools -> OpenAI function tool JSON for Qwen4 <tools> block
    std::vector<Json> openai_tools;
    if (const Json* tools = req.find("tools"); tools && tools->is_array()) {
        for (const auto& t : tools->aval) {
            if (!t.is_object()) continue;
            const Json* name_j = t.find("name");
            if (!name_j || !name_j->is_string()) continue;
            Json fn = Json::object();
            fn["name"] = *name_j;
            if (const Json* dj = t.find("description"); dj && dj->is_string()) {
                fn["description"] = *dj;
            }
            if (const Json* sj = t.find("input_schema")) {
                fn["parameters"] = *sj;
            } else if (const Json* pj = t.find("parameters")) {
                fn["parameters"] = *pj;
            } else {
                Json empty_schema = Json::object();
                empty_schema["type"] = "object";
                empty_schema["properties"] = Json::object();
                fn["parameters"] = std::move(empty_schema);
            }
            extract_tool_schema(fn, res.tool_schemas);
            Json wrapper = Json::object();
            wrapper["type"] = "function";
            wrapper["function"] = std::move(fn);
            openai_tools.push_back(std::move(wrapper));
        }
    }

    // 3. Extract system string or block array
    std::string merged_system;
    if (const Json* sys = req.find("system")) {
        if (sys->is_string()) {
            merged_system = trim_ws(sys->as_string());
        } else if (sys->is_array()) {
            for (const auto& blk : sys->aval) {
                if (blk.is_object()) {
                    if (const Json* tj = blk.find("text"); tj && tj->is_string()) {
                        std::string s = trim_ws(tj->as_string());
                        if (!s.empty()) {
                            if (!merged_system.empty()) merged_system += '\n';
                            merged_system += s;
                        }
                    }
                } else if (blk.is_string()) {
                    std::string s = trim_ws(blk.as_string());
                    if (!s.empty()) {
                        if (!merged_system.empty()) merged_system += '\n';
                        merged_system += s;
                    }
                }
            }
        }
    }

    res.prompt.reserve(4096);
    append_tools_system_block(res.prompt, reasoning_instructions, openai_tools, merged_system);
    if (res.prompt.size() > 1 && res.prompt.back() == '\n') {
        res.system_prefix_bytes = res.prompt.size() - 1;
    }

    // 4. Render Anthropic messages
    const Json* msgs_j = req.find("messages");
    const std::vector<Json> empty_msgs;
    const auto& msgs = (msgs_j && msgs_j->is_array()) ? msgs_j->aval : empty_msgs;

    for (const auto& m : msgs) {
        const Json* rj = m.find("role");
        std::string role = rj ? rj->as_string() : "user";
        const Json* content = m.find("content");

        if (role == "user") {
            res.prompt += "<|im_start|>user\n";
            if (!content || content->is_null()) {
                // empty
            } else if (content->is_string()) {
                res.prompt += trim_ws(content->as_string());
            } else if (content->is_array()) {
                bool first = true;
                for (const auto& blk : content->aval) {
                    if (blk.is_string()) {
                        if (!first) res.prompt += '\n';
                        res.prompt += blk.as_string();
                        first = false;
                        continue;
                    }
                    if (!blk.is_object()) continue;
                    const Json* bt = blk.find("type");
                    std::string btype = bt ? bt->as_string() : "text";
                    if (btype == "tool_result") {
                        std::string tr_text;
                        if (const Json* tc = blk.find("content")) {
                            tr_text = trim_ws(render_openai_content(tc));
                        }
                        if (!first) res.prompt += '\n';
                        res.prompt += "<tool_response>\n";
                        res.prompt += tr_text;
                        res.prompt += "\n</tool_response>";
                        first = false;
                    } else if (btype == "text") {
                        if (const Json* tj = blk.find("text"); tj && tj->is_string()) {
                            if (!first) res.prompt += '\n';
                            res.prompt += tj->as_string();
                            first = false;
                        }
                    } else if (btype == "image") {
                        if (!first) res.prompt += '\n';
                        res.prompt += "<|vision_start|><|image_pad|><|vision_end|>";
                        first = false;
                    }
                }
            }
            res.prompt += "<|im_end|>\n";
        } else if (role == "assistant") {
            std::string reasoning;
            std::string text;
            std::vector<std::pair<std::string, Json>> tool_uses;

            if (content && content->is_string()) {
                text = trim_ws(content->as_string());
            } else if (content && content->is_array()) {
                for (const auto& blk : content->aval) {
                    if (!blk.is_object()) continue;
                    const Json* bt = blk.find("type");
                    std::string btype = bt ? bt->as_string() : "text";
                    if (btype == "thinking") {
                        if (const Json* tj = blk.find("thinking"); tj && tj->is_string()) {
                            if (!reasoning.empty()) reasoning += '\n';
                            reasoning += tj->as_string();
                        }
                    } else if (btype == "text") {
                        if (const Json* tj = blk.find("text"); tj && tj->is_string()) {
                            text += tj->as_string();
                        }
                    } else if (btype == "tool_use") {
                        const Json* nj = blk.find("name");
                        if (nj && nj->is_string()) {
                            Json inp = Json::object();
                            if (const Json* ij = blk.find("input"); ij && ij->is_object()) {
                                inp = *ij;
                            }
                            tool_uses.emplace_back(nj->as_string(), std::move(inp));
                        }
                    }
                }
            }
            reasoning = trim_ws(reasoning);
            text = trim_ws(text);

            res.prompt += "<|im_start|>assistant\n<think>\n";
            res.prompt += reasoning;
            res.prompt += "\n</think>\n\n";
            res.prompt += text;
            for (size_t ti = 0; ti < tool_uses.size(); ++ti) {
                append_tool_call_xml(res.prompt, tool_uses[ti].first, tool_uses[ti].second,
                                     ti == 0, !text.empty());
            }
            res.prompt += "<|im_end|>\n";
        }
    }

    // 5. Generation prompt
    if (res.prompt.size() > 1 && res.prompt.back() == '\n') {
        res.pre_gen_prefix_bytes = res.prompt.size() - 1;
    }
    res.prompt += "<|im_start|>assistant\n";
    if (res.enable_thinking) {
        res.prompt += "<think>\n";
    } else {
        res.prompt += "<think>\n\n</think>\n\n";
    }
    return res;
}

// ---------------------------------------------------------------------------
// Qwen4StreamParser
// ---------------------------------------------------------------------------

Qwen4StreamParser::Qwen4StreamParser(bool starts_in_thinking, ToolSchemaMap schemas, std::string id_prefix)
    : state_(starts_in_thinking ? State::Thinking : State::Text),
      schemas_(std::move(schemas)),
      id_prefix_(std::move(id_prefix)) {}

size_t Qwen4StreamParser::trailing_prefix_match(std::string_view s, std::string_view tag) {
    size_t max_k = std::min(s.size(), tag.size() - 1);
    for (size_t k = max_k; k > 0; --k) {
        if (s.compare(s.size() - k, k, tag.data(), k) == 0) {
            return k;
        }
    }
    return 0;
}

void Qwen4StreamParser::feed(std::string_view raw_bytes, std::vector<StreamDelta>& out) {
    if (raw_bytes.empty()) return;
    if (!utf8_buf_.empty() && (((unsigned char)raw_bytes[0] & 0xC0) != 0x80)) {
        // Previous buffered UTF-8 sequence was interrupted (e.g. forced </think>); drop orphaned bytes
        utf8_buf_.clear();
    }
    utf8_buf_.append(raw_bytes.data(), raw_bytes.size());

    // Find longest complete valid UTF-8 prefix (hold back incomplete trailing multi-byte char)
    size_t valid_len = utf8_buf_.size();
    if (valid_len > 0) {
        // Walk back at most 3 bytes to inspect the last leading byte
        size_t scan_start = (valid_len >= 4) ? (valid_len - 3) : 0;
        for (size_t i = valid_len; i > scan_start; --i) {
            unsigned char b = (unsigned char)utf8_buf_[i - 1];
            if ((b & 0x80) == 0) {
                // ASCII -> complete up to valid_len
                break;
            }
            if ((b & 0xC0) != 0x80) {
                // Found leading byte of last UTF-8 sequence at index (i - 1)
                size_t expected = 1;
                if ((b & 0xE0) == 0xC0) expected = 2;
                else if ((b & 0xF0) == 0xE0) expected = 3;
                else if ((b & 0xF8) == 0xF0) expected = 4;
                size_t avail = valid_len - (i - 1);
                if (avail < expected) {
                    valid_len = i - 1;
                }
                break;
            }
        }
    }

    if (valid_len > 0) {
        std::string ready = utf8_buf_.substr(0, valid_len);
        utf8_buf_.erase(0, valid_len);
        process_valid_utf8(ready, out);
    }
}

void Qwen4StreamParser::process_valid_utf8(std::string_view chunk, std::vector<StreamDelta>& out) {
    buf_.append(chunk.data(), chunk.size());

    static constexpr std::string_view kEndThink   = "</think>";
    static constexpr std::string_view kOpenTool   = "<tool_call>";
    static constexpr std::string_view kCloseTool  = "</tool_call>";

    while (!buf_.empty()) {
        if (state_ == State::Thinking) {
            size_t pos = buf_.find(kEndThink);
            if (pos != std::string::npos) {
                if (pos > 0) {
                    out.push_back(StreamDelta{DeltaKind::Thinking, buf_.substr(0, pos), {}});
                }
                buf_.erase(0, pos + kEndThink.size());
                state_ = State::PostThinkSkipWs;
                continue;
            }
            size_t hold = trailing_prefix_match(buf_, kEndThink);
            size_t emit_n = buf_.size() - hold;
            if (emit_n > 0) {
                out.push_back(StreamDelta{DeltaKind::Thinking, buf_.substr(0, emit_n), {}});
                buf_.erase(0, emit_n);
            }
            break;
        }

        if (state_ == State::PostThinkSkipWs) {
            size_t i = 0;
            while (i < buf_.size() && (buf_[i] == '\n' || buf_[i] == '\r')) ++i;
            buf_.erase(0, i);
            if (!buf_.empty()) {
                state_ = State::Text;
                continue;
            }
            break;
        }

        if (state_ == State::Text) {
            size_t pos = buf_.find(kOpenTool);
            if (pos != std::string::npos) {
                if (pos > 0) {
                    // Strip trailing blank lines immediately preceding a tool call only if nothing else
                    out.push_back(StreamDelta{DeltaKind::Text, buf_.substr(0, pos), {}});
                }
                buf_.erase(0, pos + kOpenTool.size());
                tc_buf_.clear();
                state_ = State::InToolCall;
                continue;
            }
            size_t hold = trailing_prefix_match(buf_, kOpenTool);
            size_t emit_n = buf_.size() - hold;
            if (emit_n > 0) {
                out.push_back(StreamDelta{DeltaKind::Text, buf_.substr(0, emit_n), {}});
                buf_.erase(0, emit_n);
            }
            break;
        }

        if (state_ == State::InToolCall) {
            tc_buf_ += buf_;
            buf_.clear();
            size_t pos = tc_buf_.find(kCloseTool);
            if (pos != std::string::npos) {
                std::string body = tc_buf_.substr(0, pos);
                std::string rem  = tc_buf_.substr(pos + kCloseTool.size());
                tc_buf_.clear();

                ParsedToolCall tc;
                if (parse_tool_call_block(body, tc)) {
                    out.push_back(StreamDelta{DeltaKind::ToolCall, "", std::move(tc)});
                } else {
                    // Fallback: emit raw block so no text is silently dropped
                    out.push_back(StreamDelta{DeltaKind::Text, "<tool_call>" + body + "</tool_call>", {}});
                }
                state_ = State::PostThinkSkipWs; // skip newline between back-to-back tool calls
                buf_ = std::move(rem);
                continue;
            }
            break;
        }
    }
}

void Qwen4StreamParser::finish(std::vector<StreamDelta>& out, bool truncated) {
    // Drop any incomplete trailing multi-byte UTF-8 fragment to keep emitted JSON valid UTF-8.
    utf8_buf_.clear();
    if (state_ == State::InToolCall) {
        tc_buf_ += buf_;
        buf_.clear();
        if (!tc_buf_.empty()) {
            ParsedToolCall tc;
            // Never emit an unclosed <tool_call> as a valid tool call when cut off by max_tokens.
            if (!truncated && parse_tool_call_block(tc_buf_, tc)) {
                out.push_back(StreamDelta{DeltaKind::ToolCall, "", std::move(tc)});
            } else {
                out.push_back(StreamDelta{DeltaKind::Text, "<tool_call>" + tc_buf_, {}});
            }
            tc_buf_.clear();
        }
    } else if (!buf_.empty()) {
        if (state_ == State::Thinking) {
            out.push_back(StreamDelta{DeltaKind::Thinking, buf_, {}});
        } else if (state_ == State::Text) {
            out.push_back(StreamDelta{DeltaKind::Text, buf_, {}});
        }
        buf_.clear();
    }
}

bool Qwen4StreamParser::parse_tool_call_block(std::string_view body, ParsedToolCall& tc) {
    // 1. Primary Qwen4 XML format:
    //    <function=NAME>
    //    <parameter=KEY>
    //    VALUE
    //    </parameter>
    //    </function>
    size_t fn_pos = body.find("<function=");
    if (fn_pos != std::string_view::npos) {
        size_t name_start = fn_pos + 10;
        size_t name_end = body.find('>', name_start);
        if (name_end == std::string_view::npos) return false;
        std::string fn_name = trim_ws(body.substr(name_start, name_end - name_start));
        if (fn_name.empty()) return false;

        size_t fn_close = body.find("</function>", name_end + 1);
        std::string_view params_area = (fn_close != std::string_view::npos)
                                           ? body.substr(name_end + 1, fn_close - (name_end + 1))
                                           : body.substr(name_end + 1);

        const std::unordered_map<std::string, std::string>* pmap = nullptr;
        auto sit = schemas_.find(fn_name);
        if (sit != schemas_.end()) pmap = &sit->second;

        Json args = Json::object();
        size_t cur = 0;
        while (true) {
            size_t p_start = params_area.find("<parameter=", cur);
            if (p_start == std::string_view::npos) break;
            size_t k_start = p_start + 11;
            size_t k_end = params_area.find('>', k_start);
            if (k_end == std::string_view::npos) return false;
            std::string key = trim_ws(params_area.substr(k_start, k_end - k_start));

            size_t v_start = k_end + 1;
            size_t v_end = params_area.find("</parameter>", v_start);
            if (v_end == std::string_view::npos) return false;

            std::string_view raw_val = params_area.substr(v_start, v_end - v_start);
            // Strip exactly one leading '\n' (or "\r\n") and one trailing '\n' (or "\r\n") added by template
            if (!raw_val.empty() && raw_val.front() == '\r') raw_val.remove_prefix(1);
            if (!raw_val.empty() && raw_val.front() == '\n') raw_val.remove_prefix(1);
            if (!raw_val.empty() && raw_val.back() == '\n') raw_val.remove_suffix(1);
            if (!raw_val.empty() && raw_val.back() == '\r') raw_val.remove_suffix(1);

            const std::string* stype = nullptr;
            if (pmap) {
                auto pit = pmap->find(key);
                if (pit != pmap->end()) stype = &pit->second;
            }
            args[key] = parse_param_value(std::string(raw_val), stype);
            cur = v_end + 12;
        }

        tc.id = id_prefix_ + std::to_string(++tool_call_count_);
        tc.name = std::move(fn_name);
        tc.arguments_json = args.dump();
        return true;
    }

    // 2. Fallback JSON tool call format: {"name": "...", "arguments": {...}}
    std::string trimmed = trim_ws(body);
    Json j;
    if (Json::parse(trimmed, j) && j.is_object()) {
        const Json* nj = j.find("name");
        if (nj && nj->is_string()) {
            tc.id = id_prefix_ + std::to_string(++tool_call_count_);
            tc.name = nj->as_string();
            const Json* aj = j.find("arguments");
            if (!aj) aj = j.find("input");
            if (aj && aj->is_object()) {
                tc.arguments_json = aj->dump();
            } else if (aj && aj->is_string()) {
                tc.arguments_json = aj->as_string();
            } else {
                tc.arguments_json = "{}";
            }
            return true;
        }
    }
    return false;
}

} // namespace q4e
