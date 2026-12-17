#include "q4e/chat_template.hpp"
#include "q4e/engine.hpp"
#include "q4e/json.hpp"
#include "q4e/prefix_cache.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

std::atomic<bool> g_shutdown{false};
std::atomic<uint64_t> g_req_seq{1};

void handle_signal(int) {
    g_shutdown.store(true, std::memory_order_relaxed);
}

std::string to_lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = (char)std::tolower((unsigned char)c);
    return out;
}

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        sent += (size_t)n;
    }
    return true;
}

bool send_str(int fd, std::string_view s) {
    return send_all(fd, s.data(), s.size());
}

bool is_client_disconnected(int fd) {
    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLRDHUP | POLLERR | POLLHUP;
    if (::poll(&pfd, 1, 0) > 0) {
        if (pfd.revents & (POLLRDHUP | POLLERR | POLLHUP | POLLNVAL)) return true;
    }
    return false;
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string query;
    std::unordered_map<std::string, std::string> headers; // lowercase keys
    std::string body;
};

bool read_http_request(int fd, HttpRequest& req, std::string& err_msg) {
    static constexpr size_t kMaxHeaderBytes = 256 * 1024;
    static constexpr size_t kMaxBodyBytes   = 64 * 1024 * 1024;

    std::string buf;
    buf.reserve(8192);
    char tmp[8192];

    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            err_msg = "connection closed before headers";
            return false;
        }
        buf.append(tmp, (size_t)n);
        if (buf.size() > kMaxHeaderBytes) {
            err_msg = "HTTP headers too large";
            return false;
        }
        hdr_end = buf.find("\r\n\r\n");
    }

    std::string_view hdr_block(buf.data(), hdr_end);
    size_t line_end = hdr_block.find("\r\n");
    std::string_view req_line = (line_end == std::string_view::npos) ? hdr_block : hdr_block.substr(0, line_end);

    size_t sp1 = req_line.find(' ');
    if (sp1 == std::string_view::npos) { err_msg = "malformed request line"; return false; }
    size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string_view::npos) { err_msg = "malformed request line"; return false; }

    req.method = std::string(req_line.substr(0, sp1));
    std::string_view raw_target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = raw_target.find('?');
    if (qpos != std::string_view::npos) {
        req.path  = std::string(raw_target.substr(0, qpos));
        req.query = std::string(raw_target.substr(qpos + 1));
    } else {
        req.path = std::string(raw_target);
    }

    size_t pos = (line_end == std::string_view::npos) ? hdr_block.size() : (line_end + 2);
    while (pos < hdr_block.size()) {
        size_t next = hdr_block.find("\r\n", pos);
        std::string_view line = (next == std::string_view::npos)
                                    ? hdr_block.substr(pos)
                                    : hdr_block.substr(pos, next - pos);
        pos = (next == std::string_view::npos) ? hdr_block.size() : (next + 2);
        size_t colon = line.find(':');
        if (colon != std::string_view::npos) {
            std::string k = to_lower_ascii(line.substr(0, colon));
            size_t vs = colon + 1;
            while (vs < line.size() && (line[vs] == ' ' || line[vs] == '\t')) ++vs;
            req.headers[std::move(k)] = std::string(line.substr(vs));
        }
    }

    std::string rem = buf.substr(hdr_end + 4);
    auto te_it = req.headers.find("transfer-encoding");
    bool is_chunked = (te_it != req.headers.end() && to_lower_ascii(te_it->second).find("chunked") != std::string::npos);

    if (is_chunked) {
        std::string raw = std::move(rem);
        size_t cur = 0;
        req.body.clear();
        while (true) {
            size_t crlf = raw.find("\r\n", cur);
            while (crlf == std::string::npos) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) {
                    if (n < 0 && errno == EINTR) continue;
                    err_msg = "truncated chunked body";
                    return false;
                }
                raw.append(tmp, (size_t)n);
                if (raw.size() > kMaxBodyBytes) { err_msg = "chunked body too large"; return false; }
                crlf = raw.find("\r\n", cur);
            }
            std::string hex_sz = raw.substr(cur, crlf - cur);
            size_t semi = hex_sz.find(';');
            if (semi != std::string::npos) hex_sz.resize(semi);
            size_t chunk_len = std::strtoull(hex_sz.c_str(), nullptr, 16);
            cur = crlf + 2;
            if (chunk_len == 0) break;
            if (req.body.size() + chunk_len > kMaxBodyBytes) { err_msg = "body exceeds 64MB"; return false; }
            while (raw.size() < cur + chunk_len + 2) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) {
                    if (n < 0 && errno == EINTR) continue;
                    err_msg = "truncated chunk payload";
                    return false;
                }
                raw.append(tmp, (size_t)n);
            }
            req.body.append(raw.data() + cur, chunk_len);
            cur += chunk_len + 2;
        }
        return true;
    }

    size_t content_len = 0;
    if (auto it = req.headers.find("content-length"); it != req.headers.end()) {
        content_len = std::strtoull(it->second.c_str(), nullptr, 10);
    }
    if (content_len > kMaxBodyBytes) {
        err_msg = "Content-Length exceeds 64MB";
        return false;
    }
    req.body = std::move(rem);
    req.body.reserve(content_len);
    while (req.body.size() < content_len) {
        ssize_t n = ::recv(fd, tmp, std::min(sizeof(tmp), content_len - req.body.size()), 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            err_msg = "truncated request body";
            return false;
        }
        req.body.append(tmp, (size_t)n);
    }
    if (req.body.size() > content_len) req.body.resize(content_len);
    return true;
}

void send_json_response(int fd, int status_code, const char* status_text, const std::string& json_body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Content-Length: " << json_body.size() << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: *\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Connection: close\r\n\r\n";
    std::string hdr = oss.str();
    send_str(fd, hdr);
    send_str(fd, json_body);
}

void send_error_openai(int fd, int status_code, const char* status_text, const std::string& msg, const char* type = "invalid_request_error") {
    q4e::Json root = q4e::Json::object();
    q4e::Json err = q4e::Json::object();
    err["message"] = msg;
    err["type"] = type;
    root["error"] = std::move(err);
    send_json_response(fd, status_code, status_text, root.dump());
}

void send_error_anthropic(int fd, int status_code, const char* status_text, const std::string& msg, const char* type = "invalid_request_error") {
    q4e::Json root = q4e::Json::object();
    root["type"] = "error";
    q4e::Json err = q4e::Json::object();
    err["type"] = type;
    err["message"] = msg;
    root["error"] = std::move(err);
    send_json_response(fd, status_code, status_text, root.dump());
}

bool send_sse_headers(int fd) {
    static constexpr const char* kHdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "X-Accel-Buffering: no\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Connection: close\r\n\r\n";
    return send_all(fd, kHdr, std::strlen(kHdr));
}

bool send_sse_data(int fd, const std::string& payload) {
    std::string msg;
    msg.reserve(payload.size() + 10);
    msg += "data: ";
    msg += payload;
    msg += "\n\n";
    return send_str(fd, msg);
}

bool send_sse_event(int fd, const char* event_name, const std::string& payload) {
    std::string msg;
    msg.reserve(payload.size() + 48);
    msg += "event: ";
    msg += event_name;
    msg += "\ndata: ";
    msg += payload;
    msg += "\n\n";
    return send_str(fd, msg);
}

struct ServerState {
    q4e::Qwen4Engine engine;
    std::unique_ptr<q4e::PrefixCache> prefix_cache;
    std::mutex engine_mu;
    std::atomic<bool> is_processing{false};
    std::atomic<int>  last_prompt_tokens{0};
    std::string default_model = "qwen4-35b-a3b";
    std::vector<std::string> model_aliases;
    std::vector<int32_t> default_stop_ids;
    int32_t think_end_token_id = -1;
    std::vector<int32_t> think_close_tokens;
};

struct BusyGuard {
    std::atomic<bool>& flag;
    explicit BusyGuard(std::atomic<bool>& f) : flag(f) { flag.store(true, std::memory_order_relaxed); }
    ~BusyGuard() { flag.store(false, std::memory_order_relaxed); }
};

q4e::SamplingParams parse_sampling_params(const q4e::Json& req, const ServerState& st,
                                          int prompt_len, bool enable_thinking,
                                          std::vector<std::string>& stop_strings) {
    q4e::SamplingParams sp;
    // Qwen4 default sampling params when omitted
    sp.temperature    = 0.6f;
    sp.top_p          = 0.95f;
    sp.top_k          = 20;
    sp.min_p          = 0.0f;
    sp.repeat_penalty = 1.0f;
    sp.max_tokens     = 16384;
    sp.seed           = (uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count();
    sp.stop_token_ids = st.default_stop_ids;

    if (const auto* j = req.find("temperature"); j && j->is_number()) sp.temperature = (float)j->as_double();
    if (const auto* j = req.find("top_p"); j && j->is_number())       sp.top_p       = (float)j->as_double();
    if (const auto* j = req.find("top_k"); j && j->is_number())       sp.top_k       = (int)j->as_int();
    if (const auto* j = req.find("min_p"); j && j->is_number())       sp.min_p       = (float)j->as_double();
    if (const auto* j = req.find("repeat_penalty"); j && j->is_number())     sp.repeat_penalty = (float)j->as_double();
    if (const auto* j = req.find("repetition_penalty"); j && j->is_number()) sp.repeat_penalty = (float)j->as_double();
    if (const auto* j = req.find("seed"); j && j->is_number()) {
        int64_t sd = j->as_int();
        if (sd >= 0 && sd != 4294967295LL) sp.seed = (uint64_t)sd;
    }

    int max_avail = std::max(1, st.engine.options().max_ctx - prompt_len - 1);
    if (const auto* j = req.find("max_completion_tokens"); j && j->is_number()) {
        int mt = (int)j->as_int();
        sp.max_tokens = (mt <= 0) ? max_avail : mt;
    } else if (const auto* j2 = req.find("max_tokens"); j2 && j2->is_number()) {
        int mt = (int)j2->as_int();
        sp.max_tokens = (mt <= 0) ? max_avail : mt;
    }

    sp.max_tokens = std::clamp(sp.max_tokens, 1, max_avail);

    // Optional hard cap on thinking tokens before forcing </think> so reasoning cannot consume all max_tokens
    int thinking_budget = 0;
    if (const auto* j = req.find("thinking_token_budget"); j && j->is_number()) {
        thinking_budget = (int)j->as_int();
    } else if (const auto* kw = req.find("chat_template_kwargs"); kw && kw->is_object()) {
        if (const auto* jb = kw->find("thinking_token_budget"); jb && jb->is_number()) {
            thinking_budget = (int)jb->as_int();
        }
    }
    if (thinking_budget <= 0) {
        if (const auto* th = req.find("thinking"); th && th->is_object()) {
            if (const auto* bt = th->find("budget_tokens"); bt && bt->is_number()) {
                thinking_budget = (int)bt->as_int();
            }
        } else if (const auto* rs = req.find("reasoning"); rs && rs->is_object()) {
            if (const auto* mt = rs->find("max_tokens"); mt && mt->is_number()) {
                thinking_budget = (int)mt->as_int();
            }
        }
    }
    const int close_len = (int)st.think_close_tokens.size();
    if (enable_thinking && thinking_budget > 0 && st.think_end_token_id >= 0 &&
        close_len > 0 && thinking_budget + close_len < sp.max_tokens) {
        sp.thinking_budget    = thinking_budget;
        sp.think_end_token_id = st.think_end_token_id;
        sp.think_close_tokens = st.think_close_tokens;
    }

    auto add_stop = [&](const q4e::Json* sj) {
        if (!sj) return;
        if (sj->is_string() && !sj->as_string().empty()) {
            stop_strings.push_back(sj->as_string());
        } else if (sj->is_array()) {
            for (const auto& item : sj->aval) {
                if (item.is_string() && !item.as_string().empty()) {
                    stop_strings.push_back(item.as_string());
                }
            }
        }
    };
    add_stop(req.find("stop"));
    add_stop(req.find("stop_sequences"));

    return sp;
}

q4e::Json build_timings_json(const q4e::StepTiming& st, int cached_tokens) {
    q4e::Json t = q4e::Json::object();
    t["cache_n"]              = cached_tokens;
    t["prompt_n"]             = st.prefill_tokens;
    t["prompt_ms"]            = st.prefill_ms;
    t["prompt_per_second"]    = (st.prefill_ms > 0.0) ? (st.prefill_tokens * 1000.0 / st.prefill_ms) : 0.0;
    t["predicted_n"]          = st.decode_tokens;
    t["predicted_ms"]         = st.decode_ms;
    t["predicted_per_second"] = (st.decode_ms > 0.0) ? (st.decode_tokens * 1000.0 / st.decode_ms) : 0.0;
    t["mtp_drafts"]           = st.mtp_drafts;
    t["mtp_accepted"]         = st.mtp_accepted;
    t["gpu_expert_hits"]      = st.gpu_expert_hits;
    t["cpu_expert_hits"]      = st.cpu_expert_hits;
    return t;
}

// Helper to check if any stop string occurs at the tail of `accum` and truncate if matched.
bool match_stop_string(std::string& accum, const std::vector<std::string>& stop_strings, std::string& matched_stop) {
    for (const auto& s : stop_strings) {
        if (s.empty()) continue;
        size_t pos = accum.find(s);
        if (pos != std::string::npos) {
            matched_stop = s;
            accum.resize(pos);
            return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Endpoint: GET /health
// ---------------------------------------------------------------------------
void handle_health(int fd, ServerState& st) {
    size_t vram_free = 0, vram_total = 0;
    cudaMemGetInfo(&vram_free, &vram_total);

    q4e::Json resp = q4e::Json::object();
    resp["status"] = "ok";
    resp["engine"] = "q4e";
    resp["model"] = st.default_model;
    resp["max_ctx"] = st.engine.options().max_ctx;
    resp["vram_kv_cap"] = st.engine.options().vram_kv_cap;
    resp["kv_quant"] = (st.engine.options().kv_quant == 2 ? "Q4_0" : (st.engine.options().kv_quant == 1 ? "Q8_0" : "FP16"));
    resp["mtp_enabled"] = st.engine.has_mtp() && st.engine.options().enable_mtp && st.engine.options().mtp_draft_k > 0;
    resp["mtp_draft_k"] = st.engine.options().mtp_draft_k;
    resp["dynamic_hot"] = st.engine.options().enable_dynamic_hot;
    resp["cold_skip_w"] = (double)st.engine.options().cold_skip_min_w;
    resp["dflash_adaptive"] = st.engine.has_dflash2() && st.engine.options().dflash_adaptive;
    resp["dflash_shortlist"] = st.engine.has_dflash2() ? st.engine.options().dflash_shortlist : 0;
    resp["lora"] = st.engine.options().lora_gguf_path;
    resp["lora_scale"] = (double)st.engine.options().lora_scale;
    resp["hot_experts"] = st.engine.num_hot_experts();
    resp["vram_used_mib"]  = (double)(vram_total - vram_free) / (1024.0 * 1024.0);
    resp["vram_total_mib"] = (double)vram_total / (1024.0 * 1024.0);
    resp["prefix_cache_entries"] = st.prefix_cache ? st.prefix_cache->num_entries() : (size_t)0;
    resp["prefix_cache_mib"] = st.prefix_cache ? ((double)st.prefix_cache->ram_bytes_used() / (1024.0 * 1024.0)) : 0.0;
    send_json_response(fd, 200, "OK", resp.dump());
}

// ---------------------------------------------------------------------------
// Endpoint: GET /props (llama.cpp WebUI / client compatibility)
// ---------------------------------------------------------------------------
void handle_props(int fd, ServerState& st) {
    const auto& opts = st.engine.options();
    bool mtp_on = st.engine.has_mtp() && opts.enable_mtp && opts.mtp_draft_k > 0;
    bool busy   = st.is_processing.load(std::memory_order_relaxed);

    q4e::Json params = q4e::Json::object();
    params["n_predict"]         = -1;
    params["seed"]              = (int64_t)4294967295LL;
    params["temperature"]       = 0.6;
    params["top_k"]             = 20;
    params["top_p"]             = 0.95;
    params["min_p"]             = 0.0;
    params["repeat_penalty"]    = 1.0;
    params["repeat_last_n"]     = 64;
    params["presence_penalty"]  = 0.0;
    params["frequency_penalty"] = 0.0;

    q4e::Json dgs = q4e::Json::object();
    dgs["id"]            = 0;
    dgs["id_task"]       = -1;
    dgs["n_ctx"]         = opts.max_ctx;
    dgs["speculative"]   = mtp_on;
    dgs["is_processing"] = busy;
    dgs["params"]        = std::move(params);

    q4e::Json modalities = q4e::Json::object();
    modalities["vision"] = false;
    modalities["audio"]  = false;

    q4e::Json efforts = q4e::Json::array();
    efforts.push_back("off");
    efforts.push_back("low");
    efforts.push_back("high");
    efforts.push_back("xhigh");

    q4e::Json caps = q4e::Json::object();
    caps["supports_tools"]               = true;
    caps["supports_tool_calls"]          = true;
    caps["supports_parallel_tool_calls"] = true;
    caps["supports_system_role"]         = true;
    caps["reasoning_effort_levels"]      = std::move(efforts);

    q4e::Json resp = q4e::Json::object();
    resp["default_generation_settings"] = std::move(dgs);
    resp["total_slots"]                 = 1;
    resp["model_alias"]                 = st.default_model;
    resp["model_path"]                  = opts.pack_dir;
    resp["modalities"]                  = std::move(modalities);
    resp["chat_template"]               = "{% if enable_thinking %}<think></think>{% endif %}{% if tools %}<tools><tool_call></tool_call></tools>{% endif %}";
    resp["chat_template_caps"]          = std::move(caps);
    resp["build_info"]                  = "q4e-server (Blackwell sm_120 + AVX-512)";
    resp["is_sleeping"]                 = false;
    resp["role"]                        = "model";
    send_json_response(fd, 200, "OK", resp.dump());
}

// ---------------------------------------------------------------------------
// Endpoint: GET /slots (llama.cpp WebUI / client compatibility)
// ---------------------------------------------------------------------------
void handle_slots(int fd, ServerState& st) {
    const auto& opts = st.engine.options();
    bool mtp_on = st.engine.has_mtp() && opts.enable_mtp && opts.mtp_draft_k > 0;
    bool busy   = st.is_processing.load(std::memory_order_relaxed);
    int  n_ptok = st.last_prompt_tokens.load(std::memory_order_relaxed);

    q4e::Json slot = q4e::Json::object();
    slot["id"]              = 0;
    slot["id_task"]         = -1;
    slot["n_ctx"]           = opts.max_ctx;
    slot["speculative"]     = mtp_on;
    slot["is_processing"]   = busy;
    slot["n_prompt_tokens"] = n_ptok;
    slot["state"]           = busy ? 1 : 0;

    q4e::Json arr = q4e::Json::array();
    arr.push_back(std::move(slot));
    send_json_response(fd, 200, "OK", arr.dump());
}

// ---------------------------------------------------------------------------
// Endpoint: GET /v1/models
// ---------------------------------------------------------------------------
void handle_models(int fd, ServerState& st) {
    int64_t now_ts = (int64_t)std::time(nullptr);
    q4e::Json arr = q4e::Json::array();
    for (const auto& id : st.model_aliases) {
        q4e::Json m = q4e::Json::object();
        m["id"] = id;
        m["object"] = "model";
        m["created"] = now_ts;
        m["owned_by"] = "q4e";
        m["context_window"] = st.engine.options().max_ctx;
        arr.push_back(std::move(m));
    }
    q4e::Json resp = q4e::Json::object();
    resp["object"] = "list";
    resp["data"] = std::move(arr);
    send_json_response(fd, 200, "OK", resp.dump());
}

// ---------------------------------------------------------------------------
// Endpoint: POST /v1/messages/count_tokens (Anthropic)
// ---------------------------------------------------------------------------
void handle_count_tokens(int fd, const HttpRequest& http_req, ServerState& st) {
    q4e::Json req;
    std::string jerr;
    if (!q4e::Json::parse(http_req.body, req, &jerr) || !req.is_object()) {
        send_error_anthropic(fd, 400, "Bad Request", "Invalid JSON: " + jerr);
        return;
    }
    auto rendered = q4e::render_anthropic_prompt(req);
    auto toks = st.engine.tokenizer().encode(rendered.prompt, true);

    q4e::Json resp = q4e::Json::object();
    resp["input_tokens"] = toks.size();
    send_json_response(fd, 200, "OK", resp.dump());
}

// Single-pass BPE-exact tokenization across special-token (<|im_end|>) checkpoint boundaries
static void encode_with_checkpoints(const q4e::Qwen4Tokenizer& tok,
                                    const q4e::RenderedPrompt& rendered,
                                    std::vector<int32_t>& out_tokens,
                                    int& sys_tok_len,
                                    int& pre_gen_tok_len) {
    out_tokens.clear();
    sys_tok_len = 0;
    pre_gen_tok_len = 0;
    const std::string& p = rendered.prompt;
    size_t b1 = rendered.system_prefix_bytes;
    size_t b2 = rendered.pre_gen_prefix_bytes;
    size_t cur = 0;
    if (b1 > 0 && b1 <= p.size()) {
        auto t1 = tok.encode(p.substr(0, b1), true);
        out_tokens.insert(out_tokens.end(), t1.begin(), t1.end());
        sys_tok_len = (int)out_tokens.size();
        cur = b1;
    }
    if (b2 > cur && b2 <= p.size()) {
        auto t2 = tok.encode(p.substr(cur, b2 - cur), true);
        out_tokens.insert(out_tokens.end(), t2.begin(), t2.end());
        pre_gen_tok_len = (int)out_tokens.size();
        cur = b2;
    }
    if (cur < p.size()) {
        auto t3 = tok.encode(p.substr(cur), true);
        out_tokens.insert(out_tokens.end(), t3.begin(), t3.end());
    }
}

// ---------------------------------------------------------------------------
// Endpoint: POST /v1/chat/completions (OpenAI — pi & standard OpenAI SDKs)
// ---------------------------------------------------------------------------
void handle_openai_chat(int fd, const HttpRequest& http_req, ServerState& st) {
    q4e::Json req;
    std::string jerr;
    if (!q4e::Json::parse(http_req.body, req, &jerr) || !req.is_object()) {
        send_error_openai(fd, 400, "Bad Request", "Invalid JSON: " + jerr);
        return;
    }

    std::string req_model = st.default_model;
    if (const auto* mj = req.find("model"); mj && mj->is_string() && !mj->as_string().empty()) {
        req_model = mj->as_string();
    }
    bool stream = false;
    if (const auto* sj = req.find("stream"); sj && sj->is_bool()) stream = sj->as_bool();

    auto rendered = q4e::render_openai_prompt(req);
    std::vector<int32_t> prompt_tokens;
    int sys_tok_len = 0, pre_gen_tok_len = 0;
    encode_with_checkpoints(st.engine.tokenizer(), rendered, prompt_tokens, sys_tok_len, pre_gen_tok_len);
    int total_prompt_tokens = (int)prompt_tokens.size();

    if (total_prompt_tokens >= st.engine.options().max_ctx - 1) {
        send_error_openai(fd, 400, "Bad Request",
                          "Prompt tokens (" + std::to_string(total_prompt_tokens) +
                          ") exceed max context (" + std::to_string(st.engine.options().max_ctx) + ").");
        return;
    }

    std::vector<std::string> stop_strings;
    q4e::SamplingParams sp = parse_sampling_params(req, st, total_prompt_tokens, rendered.enable_thinking, stop_strings);

    uint64_t seq = g_req_seq.fetch_add(1, std::memory_order_relaxed);
    int64_t created_ts = (int64_t)std::time(nullptr);
    std::string cmpl_id = "chatcmpl_q4e_" + std::to_string(created_ts) + "_" + std::to_string(seq);

    std::lock_guard<std::mutex> lock(st.engine_mu);
    BusyGuard busy_guard(st.is_processing);
    st.last_prompt_tokens.store(total_prompt_tokens, std::memory_order_relaxed);

    // Prefix snapshot lookup & restore
    int cached_tokens = 0;
    std::vector<int32_t> suffix_tokens;
    if (st.prefix_cache) {
        const q4e::PrefixSnapshot* hit = st.prefix_cache->find_best_prefix(prompt_tokens, 32);
        if (hit && hit->pos > 0 && hit->pos < total_prompt_tokens) {
            cached_tokens = hit->pos;
            st.engine.restore_snapshot(*hit);
            suffix_tokens.assign(prompt_tokens.begin() + cached_tokens, prompt_tokens.end());
        } else {
            st.engine.reset_state();
            suffix_tokens = prompt_tokens;
        }
    } else {
        st.engine.reset_state();
        suffix_tokens = prompt_tokens;
    }

    if (stream && !send_sse_headers(fd)) return;

    auto send_chunk = [&](q4e::Json delta, const char* finish_reason) -> bool {
        q4e::Json ch = q4e::Json::object();
        ch["index"] = 0;
        ch["delta"] = std::move(delta);
        ch["finish_reason"] = finish_reason ? q4e::Json(finish_reason) : q4e::Json(nullptr);

        q4e::Json choices = q4e::Json::array();
        choices.push_back(std::move(ch));

        q4e::Json chunk = q4e::Json::object();
        chunk["id"] = cmpl_id;
        chunk["object"] = "chat.completion.chunk";
        chunk["created"] = created_ts;
        chunk["model"] = req_model;
        chunk["choices"] = std::move(choices);
        return send_sse_data(fd, chunk.dump());
    };

    bool client_aborted = false;
    if (stream) {
        q4e::Json init_delta = q4e::Json::object();
        init_delta["role"] = "assistant";
        if (!send_chunk(std::move(init_delta), nullptr)) return;
    }

    q4e::Qwen4StreamParser parser(rendered.enable_thinking, std::move(rendered.tool_schemas),
                                  "call_q4e_" + std::to_string(seq) + "_");
    std::string full_reasoning;
    std::string full_content;
    std::vector<q4e::ParsedToolCall> all_tool_calls;
    std::string stop_check_buf;
    std::string matched_stop;
    bool hit_stop_str = false;
    int tc_emit_idx = 0;

    auto emit_deltas = [&](const std::vector<q4e::StreamDelta>& deltas) -> bool {
        for (const auto& d : deltas) {
            if (d.kind == q4e::DeltaKind::Thinking) {
                full_reasoning += d.text;
                if (stream) {
                    q4e::Json delta = q4e::Json::object();
                    delta["reasoning_content"] = d.text;
                    if (!send_chunk(std::move(delta), nullptr)) return false;
                }
            } else if (d.kind == q4e::DeltaKind::Text) {
                std::string piece = d.text;
                if (!stop_strings.empty()) {
                    stop_check_buf += piece;
                    if (match_stop_string(stop_check_buf, stop_strings, matched_stop)) {
                        hit_stop_str = true;
                        // Compute any prefix of `piece` before the stop string
                        if (stop_check_buf.size() > full_content.size()) {
                            piece = stop_check_buf.substr(full_content.size());
                        } else {
                            piece.clear();
                        }
                    }
                }
                if (!piece.empty()) {
                    full_content += piece;
                    if (stream) {
                        q4e::Json delta = q4e::Json::object();
                        delta["content"] = piece;
                        if (!send_chunk(std::move(delta), nullptr)) return false;
                    }
                }
                if (hit_stop_str) return false;
            } else if (d.kind == q4e::DeltaKind::ToolCall) {
                all_tool_calls.push_back(d.tool_call);
                if (stream) {
                    q4e::Json fn = q4e::Json::object();
                    fn["name"] = d.tool_call.name;
                    fn["arguments"] = d.tool_call.arguments_json;
                    q4e::Json tc = q4e::Json::object();
                    tc["index"] = tc_emit_idx++;
                    tc["id"] = d.tool_call.id;
                    tc["type"] = "function";
                    tc["function"] = std::move(fn);
                    q4e::Json tcs = q4e::Json::array();
                    tcs.push_back(std::move(tc));
                    q4e::Json delta = q4e::Json::object();
                    delta["tool_calls"] = std::move(tcs);
                    if (!send_chunk(std::move(delta), nullptr)) return false;
                }
            }
        }
        return true;
    };

    q4e::StepTiming timing{};
    std::vector<int> ckpt_offsets;
    int sys_rel_off = -1;
    if (st.prefix_cache) {
        if (sys_tok_len >= 256 && sys_tok_len > cached_tokens && sys_tok_len < total_prompt_tokens) {
            sys_rel_off = sys_tok_len - cached_tokens;
            ckpt_offsets.push_back(sys_rel_off);
        }
        if (pre_gen_tok_len >= 256 && pre_gen_tok_len > std::max(cached_tokens, sys_tok_len) + 128 && pre_gen_tok_len < total_prompt_tokens) {
            ckpt_offsets.push_back(pre_gen_tok_len - cached_tokens);
        }
    }
    auto on_ckpt = [&](int rel_off) {
        if (st.prefix_cache) {
            bool is_sys = (rel_off == sys_rel_off);
            st.prefix_cache->put(st.engine.save_snapshot(), /*also_persist=*/is_sys && st.engine.current_pos() >= 512);
            std::fprintf(stderr, "[q4e] Saved %s prefix snapshot at %d tokens%s\n",
                         is_sys ? "system+tools" : "pre-gen", st.engine.current_pos(),
                         (is_sys && st.engine.current_pos() >= 512) ? " (+NVMe)" : "");
        }
    };
    auto on_prefill_done = [&]() {
        if (st.prefix_cache && total_prompt_tokens >= 64 && (int)suffix_tokens.size() >= 128 && ckpt_offsets.empty()) {
            st.prefix_cache->put(st.engine.save_snapshot());
        }
    };
    auto on_prefill_chunk = [&](int done, int total) -> bool {
        if (g_shutdown.load(std::memory_order_relaxed) || is_client_disconnected(fd)) {
            client_aborted = true;
            return false;
        }
        if (total > 512 && (done == total || (done % 1024) < 512)) {
            std::fprintf(stderr, "[q4e] Prefill progress: %d / %d new tokens (cached=%d)\n", done, total, cached_tokens);
        }
        return true;
    };

    std::vector<q4e::StreamDelta> deltas;
    auto generated = st.engine.generate(
        suffix_tokens, sp, &timing,
        [&](int32_t tok) -> bool {
            if (g_shutdown.load(std::memory_order_relaxed)) { client_aborted = true; return false; }
            std::string piece = st.engine.tokenizer().decode_token(tok);
            deltas.clear();
            parser.feed(piece, deltas);
            if (!deltas.empty()) {
                if (!emit_deltas(deltas)) {
                    if (!hit_stop_str) client_aborted = true;
                    return false;
                }
            }
            return true;
        },
        on_prefill_done,
        on_prefill_chunk,
        ckpt_offsets.empty() ? nullptr : &ckpt_offsets,
        ckpt_offsets.empty() ? std::function<void(int)>{} : on_ckpt);

    const bool hit_length = (!client_aborted && !hit_stop_str && (int)generated.size() >= sp.max_tokens);
    if (!client_aborted && !hit_stop_str) {
        deltas.clear();
        parser.finish(deltas, hit_length);
        if (!deltas.empty()) {
            if (!emit_deltas(deltas) && !hit_stop_str) client_aborted = true;
        }
    }

    // Save end-of-turn snapshot for instant multi-turn prefix cache hit
    if (st.prefix_cache && !client_aborted && st.engine.current_pos() >= 64) {
        st.prefix_cache->put(st.engine.save_snapshot());
    }

    const char* finish_reason = "stop";
    if (hit_length) {
        finish_reason = "length";
    } else if (!all_tool_calls.empty()) {
        finish_reason = "tool_calls";
    }

    // Usage object
    q4e::Json ptd = q4e::Json::object();
    ptd["cached_tokens"] = cached_tokens;
    q4e::Json usage = q4e::Json::object();
    usage["prompt_tokens"] = total_prompt_tokens;
    usage["completion_tokens"] = (int)generated.size();
    usage["total_tokens"] = total_prompt_tokens + (int)generated.size();
    usage["prompt_tokens_details"] = std::move(ptd);

    q4e::Json timings_j = build_timings_json(timing, cached_tokens);

    if (stream) {
        if (!client_aborted) {
            send_chunk(q4e::Json::object(), finish_reason);

            // Final usage + timings chunk (compatible with OpenAI stream_options.include_usage)
            q4e::Json uchunk = q4e::Json::object();
            uchunk["id"] = cmpl_id;
            uchunk["object"] = "chat.completion.chunk";
            uchunk["created"] = created_ts;
            uchunk["model"] = req_model;
            uchunk["choices"] = q4e::Json::array();
            uchunk["usage"] = std::move(usage);
            uchunk["timings"] = std::move(timings_j);
            send_sse_data(fd, uchunk.dump());
            send_str(fd, "data: [DONE]\n\n");
        }
    } else {
        q4e::Json msg = q4e::Json::object();
        msg["role"] = "assistant";
        if (!full_content.empty() || all_tool_calls.empty()) {
            msg["content"] = full_content;
        } else {
            msg["content"] = nullptr;
        }
        if (!full_reasoning.empty()) {
            msg["reasoning_content"] = full_reasoning;
        }
        if (!all_tool_calls.empty()) {
            q4e::Json tcs = q4e::Json::array();
            for (const auto& tc : all_tool_calls) {
                q4e::Json fn = q4e::Json::object();
                fn["name"] = tc.name;
                fn["arguments"] = tc.arguments_json;
                q4e::Json item = q4e::Json::object();
                item["id"] = tc.id;
                item["type"] = "function";
                item["function"] = std::move(fn);
                tcs.push_back(std::move(item));
            }
            msg["tool_calls"] = std::move(tcs);
        }

        q4e::Json choice = q4e::Json::object();
        choice["index"] = 0;
        choice["message"] = std::move(msg);
        choice["finish_reason"] = finish_reason;
        q4e::Json choices = q4e::Json::array();
        choices.push_back(std::move(choice));

        q4e::Json resp = q4e::Json::object();
        resp["id"] = cmpl_id;
        resp["object"] = "chat.completion";
        resp["created"] = created_ts;
        resp["model"] = req_model;
        resp["choices"] = std::move(choices);
        resp["usage"] = std::move(usage);
        resp["timings"] = std::move(timings_j);
        send_json_response(fd, 200, "OK", resp.dump());
    }

    double pf_tps  = (timing.prefill_ms > 0) ? (timing.prefill_tokens * 1000.0 / timing.prefill_ms) : 0.0;
    double dec_tps = (timing.decode_ms  > 0) ? (timing.decode_tokens  * 1000.0 / timing.decode_ms)  : 0.0;
    double mtp_pct = (timing.mtp_drafts > 0) ? (100.0 * timing.mtp_accepted / timing.mtp_drafts) : 0.0;
    std::fprintf(stderr,
                 "[q4e] POST /v1/chat/completions | prompt=%d (cache=%d, new=%d @ %.1f t/s) | gen=%d @ %.1f t/s (MTP %.1f%%) | finish=%s%s%s\n",
                 total_prompt_tokens, cached_tokens, timing.prefill_tokens, pf_tps,
                 timing.decode_tokens, dec_tps, mtp_pct, finish_reason,
                 timing.thinking_budget_hit ? " [think_cap]" : "",
                 client_aborted ? " [aborted]" : "");
}

// ---------------------------------------------------------------------------
// Endpoint: POST /v1/messages (Anthropic — claude-qwen4 / Claude Code)
// ---------------------------------------------------------------------------
void handle_anthropic_messages(int fd, const HttpRequest& http_req, ServerState& st) {
    q4e::Json req;
    std::string jerr;
    if (!q4e::Json::parse(http_req.body, req, &jerr) || !req.is_object()) {
        send_error_anthropic(fd, 400, "Bad Request", "Invalid JSON: " + jerr);
        return;
    }

    std::string req_model = st.default_model;
    if (const auto* mj = req.find("model"); mj && mj->is_string() && !mj->as_string().empty()) {
        req_model = mj->as_string();
    }
    bool stream = false;
    if (const auto* sj = req.find("stream"); sj && sj->is_bool()) stream = sj->as_bool();

    auto rendered = q4e::render_anthropic_prompt(req);
    std::vector<int32_t> prompt_tokens;
    int sys_tok_len = 0, pre_gen_tok_len = 0;
    encode_with_checkpoints(st.engine.tokenizer(), rendered, prompt_tokens, sys_tok_len, pre_gen_tok_len);
    int total_prompt_tokens = (int)prompt_tokens.size();

    if (total_prompt_tokens >= st.engine.options().max_ctx - 1) {
        send_error_anthropic(fd, 400, "Bad Request",
                             "Prompt tokens (" + std::to_string(total_prompt_tokens) +
                             ") exceed max context (" + std::to_string(st.engine.options().max_ctx) + ").");
        return;
    }

    std::vector<std::string> stop_strings;
    q4e::SamplingParams sp = parse_sampling_params(req, st, total_prompt_tokens, rendered.enable_thinking, stop_strings);

    uint64_t seq = g_req_seq.fetch_add(1, std::memory_order_relaxed);
    int64_t created_ts = (int64_t)std::time(nullptr);
    std::string msg_id = "msg_q4e_" + std::to_string(created_ts) + "_" + std::to_string(seq);

    std::lock_guard<std::mutex> lock(st.engine_mu);
    BusyGuard busy_guard(st.is_processing);
    st.last_prompt_tokens.store(total_prompt_tokens, std::memory_order_relaxed);

    int cached_tokens = 0;
    std::vector<int32_t> suffix_tokens;
    if (st.prefix_cache) {
        const q4e::PrefixSnapshot* hit = st.prefix_cache->find_best_prefix(prompt_tokens, 32);
        if (hit && hit->pos > 0 && hit->pos < total_prompt_tokens) {
            cached_tokens = hit->pos;
            st.engine.restore_snapshot(*hit);
            suffix_tokens.assign(prompt_tokens.begin() + cached_tokens, prompt_tokens.end());
        } else {
            st.engine.reset_state();
            suffix_tokens = prompt_tokens;
        }
    } else {
        st.engine.reset_state();
        suffix_tokens = prompt_tokens;
    }

    int uncached_input_tokens = total_prompt_tokens - cached_tokens;

    if (stream && !send_sse_headers(fd)) return;

    if (stream) {
        q4e::Json u = q4e::Json::object();
        u["input_tokens"] = uncached_input_tokens;
        u["cache_creation_input_tokens"] = 0;
        u["cache_read_input_tokens"] = cached_tokens;
        u["output_tokens"] = 0;

        q4e::Json m = q4e::Json::object();
        m["id"] = msg_id;
        m["type"] = "message";
        m["role"] = "assistant";
        m["model"] = req_model;
        m["content"] = q4e::Json::array();
        m["stop_reason"] = nullptr;
        m["stop_sequence"] = nullptr;
        m["usage"] = std::move(u);

        q4e::Json ev = q4e::Json::object();
        ev["type"] = "message_start";
        ev["message"] = std::move(m);
        if (!send_sse_event(fd, "message_start", ev.dump())) return;
    }

    q4e::Qwen4StreamParser parser(rendered.enable_thinking, std::move(rendered.tool_schemas),
                                  "toolu_q4e_" + std::to_string(seq) + "_");

    enum class ActiveBlk { None, Thinking, Text };
    ActiveBlk active_blk = ActiveBlk::None;
    int next_blk_idx = 0;
    int cur_blk_idx = -1;

    auto close_active_block = [&]() -> bool {
        if (active_blk == ActiveBlk::None) return true;
        active_blk = ActiveBlk::None;
        if (!stream) return true;
        q4e::Json ev = q4e::Json::object();
        ev["type"] = "content_block_stop";
        ev["index"] = cur_blk_idx;
        return send_sse_event(fd, "content_block_stop", ev.dump());
    };

    std::string full_reasoning;
    std::string full_content;
    std::vector<q4e::ParsedToolCall> all_tool_calls;
    std::string stop_check_buf;
    std::string matched_stop;
    bool hit_stop_str = false;
    bool client_aborted = false;

    auto emit_deltas = [&](const std::vector<q4e::StreamDelta>& deltas) -> bool {
        for (const auto& d : deltas) {
            if (d.kind == q4e::DeltaKind::Thinking) {
                full_reasoning += d.text;
                if (stream) {
                    if (active_blk != ActiveBlk::Thinking) {
                        if (!close_active_block()) return false;
                        cur_blk_idx = next_blk_idx++;
                        active_blk = ActiveBlk::Thinking;
                        q4e::Json cb = q4e::Json::object();
                        cb["type"] = "thinking";
                        cb["thinking"] = "";
                        q4e::Json ev = q4e::Json::object();
                        ev["type"] = "content_block_start";
                        ev["index"] = cur_blk_idx;
                        ev["content_block"] = std::move(cb);
                        if (!send_sse_event(fd, "content_block_start", ev.dump())) return false;
                    }
                    q4e::Json dl = q4e::Json::object();
                    dl["type"] = "thinking_delta";
                    dl["thinking"] = d.text;
                    q4e::Json ev = q4e::Json::object();
                    ev["type"] = "content_block_delta";
                    ev["index"] = cur_blk_idx;
                    ev["delta"] = std::move(dl);
                    if (!send_sse_event(fd, "content_block_delta", ev.dump())) return false;
                }
            } else if (d.kind == q4e::DeltaKind::Text) {
                std::string piece = d.text;
                if (!stop_strings.empty()) {
                    stop_check_buf += piece;
                    if (match_stop_string(stop_check_buf, stop_strings, matched_stop)) {
                        hit_stop_str = true;
                        if (stop_check_buf.size() > full_content.size()) {
                            piece = stop_check_buf.substr(full_content.size());
                        } else {
                            piece.clear();
                        }
                    }
                }
                if (!piece.empty()) {
                    full_content += piece;
                    if (stream) {
                        if (active_blk != ActiveBlk::Text) {
                            if (!close_active_block()) return false;
                            cur_blk_idx = next_blk_idx++;
                            active_blk = ActiveBlk::Text;
                            q4e::Json cb = q4e::Json::object();
                            cb["type"] = "text";
                            cb["text"] = "";
                            q4e::Json ev = q4e::Json::object();
                            ev["type"] = "content_block_start";
                            ev["index"] = cur_blk_idx;
                            ev["content_block"] = std::move(cb);
                            if (!send_sse_event(fd, "content_block_start", ev.dump())) return false;
                        }
                        q4e::Json dl = q4e::Json::object();
                        dl["type"] = "text_delta";
                        dl["text"] = piece;
                        q4e::Json ev = q4e::Json::object();
                        ev["type"] = "content_block_delta";
                        ev["index"] = cur_blk_idx;
                        ev["delta"] = std::move(dl);
                        if (!send_sse_event(fd, "content_block_delta", ev.dump())) return false;
                    }
                }
                if (hit_stop_str) return false;
            } else if (d.kind == q4e::DeltaKind::ToolCall) {
                all_tool_calls.push_back(d.tool_call);
                if (stream) {
                    if (!close_active_block()) return false;
                    int idx = next_blk_idx++;
                    q4e::Json cb = q4e::Json::object();
                    cb["type"] = "tool_use";
                    cb["id"] = d.tool_call.id;
                    cb["name"] = d.tool_call.name;
                    cb["input"] = q4e::Json::object();
                    q4e::Json ev_s = q4e::Json::object();
                    ev_s["type"] = "content_block_start";
                    ev_s["index"] = idx;
                    ev_s["content_block"] = std::move(cb);
                    if (!send_sse_event(fd, "content_block_start", ev_s.dump())) return false;

                    q4e::Json dl = q4e::Json::object();
                    dl["type"] = "input_json_delta";
                    dl["partial_json"] = d.tool_call.arguments_json;
                    q4e::Json ev_d = q4e::Json::object();
                    ev_d["type"] = "content_block_delta";
                    ev_d["index"] = idx;
                    ev_d["delta"] = std::move(dl);
                    if (!send_sse_event(fd, "content_block_delta", ev_d.dump())) return false;

                    q4e::Json ev_e = q4e::Json::object();
                    ev_e["type"] = "content_block_stop";
                    ev_e["index"] = idx;
                    if (!send_sse_event(fd, "content_block_stop", ev_e.dump())) return false;
                }
            }
        }
        return true;
    };

    q4e::StepTiming timing{};
    std::vector<int> ckpt_offsets;
    int sys_rel_off = -1;
    if (st.prefix_cache) {
        if (sys_tok_len >= 256 && sys_tok_len > cached_tokens && sys_tok_len < total_prompt_tokens) {
            sys_rel_off = sys_tok_len - cached_tokens;
            ckpt_offsets.push_back(sys_rel_off);
        }
        if (pre_gen_tok_len >= 256 && pre_gen_tok_len > std::max(cached_tokens, sys_tok_len) + 128 && pre_gen_tok_len < total_prompt_tokens) {
            ckpt_offsets.push_back(pre_gen_tok_len - cached_tokens);
        }
    }
    auto on_ckpt = [&](int rel_off) {
        if (st.prefix_cache) {
            bool is_sys = (rel_off == sys_rel_off);
            st.prefix_cache->put(st.engine.save_snapshot(), /*also_persist=*/is_sys && st.engine.current_pos() >= 512);
            std::fprintf(stderr, "[q4e] Saved %s prefix snapshot at %d tokens%s\n",
                         is_sys ? "system+tools" : "pre-gen", st.engine.current_pos(),
                         (is_sys && st.engine.current_pos() >= 512) ? " (+NVMe)" : "");
        }
    };
    auto on_prefill_done = [&]() {
        if (st.prefix_cache && total_prompt_tokens >= 64 && (int)suffix_tokens.size() >= 128 && ckpt_offsets.empty()) {
            st.prefix_cache->put(st.engine.save_snapshot());
        }
    };
    auto on_prefill_chunk = [&](int done, int total) -> bool {
        if (g_shutdown.load(std::memory_order_relaxed) || is_client_disconnected(fd)) {
            client_aborted = true;
            return false;
        }
        if (total > 512 && (done == total || (done % 1024) < 512)) {
            std::fprintf(stderr, "[q4e] Prefill progress: %d / %d new tokens (cached=%d)\n", done, total, cached_tokens);
        }
        return true;
    };

    std::vector<q4e::StreamDelta> deltas;
    auto generated = st.engine.generate(
        suffix_tokens, sp, &timing,
        [&](int32_t tok) -> bool {
            if (g_shutdown.load(std::memory_order_relaxed)) { client_aborted = true; return false; }
            std::string piece = st.engine.tokenizer().decode_token(tok);
            deltas.clear();
            parser.feed(piece, deltas);
            if (!deltas.empty()) {
                if (!emit_deltas(deltas)) {
                    if (!hit_stop_str) client_aborted = true;
                    return false;
                }
            }
            return true;
        },
        on_prefill_done,
        on_prefill_chunk,
        ckpt_offsets.empty() ? nullptr : &ckpt_offsets,
        ckpt_offsets.empty() ? std::function<void(int)>{} : on_ckpt);

    const bool hit_length = (!client_aborted && !hit_stop_str && (int)generated.size() >= sp.max_tokens);
    if (!client_aborted && !hit_stop_str) {
        deltas.clear();
        parser.finish(deltas, hit_length);
        if (!deltas.empty()) {
            if (!emit_deltas(deltas) && !hit_stop_str) client_aborted = true;
        }
    }

    if (st.prefix_cache && !client_aborted && st.engine.current_pos() >= 64) {
        st.prefix_cache->put(st.engine.save_snapshot());
    }

    const char* stop_reason = "end_turn";
    if (hit_length) {
        stop_reason = "max_tokens";
    } else if (!all_tool_calls.empty()) {
        stop_reason = "tool_use";
    } else if (hit_stop_str) {
        stop_reason = "stop_sequence";
    }

    if (stream) {
        if (!client_aborted) {
            close_active_block();

            q4e::Json md = q4e::Json::object();
            md["stop_reason"] = stop_reason;
            md["stop_sequence"] = hit_stop_str ? q4e::Json(matched_stop) : q4e::Json(nullptr);
            q4e::Json mu = q4e::Json::object();
            mu["output_tokens"] = (int)generated.size();
            q4e::Json ev_md = q4e::Json::object();
            ev_md["type"] = "message_delta";
            ev_md["delta"] = std::move(md);
            ev_md["usage"] = std::move(mu);
            send_sse_event(fd, "message_delta", ev_md.dump());

            q4e::Json ev_stop = q4e::Json::object();
            ev_stop["type"] = "message_stop";
            send_sse_event(fd, "message_stop", ev_stop.dump());
        }
    } else {
        q4e::Json content_arr = q4e::Json::array();
        if (!full_reasoning.empty()) {
            q4e::Json blk = q4e::Json::object();
            blk["type"] = "thinking";
            blk["thinking"] = full_reasoning;
            content_arr.push_back(std::move(blk));
        }
        if (!full_content.empty() || (full_reasoning.empty() && all_tool_calls.empty())) {
            q4e::Json blk = q4e::Json::object();
            blk["type"] = "text";
            blk["text"] = full_content;
            content_arr.push_back(std::move(blk));
        }
        for (const auto& tc : all_tool_calls) {
            q4e::Json inp = q4e::Json::object();
            q4e::Json::parse(tc.arguments_json, inp);
            if (!inp.is_object()) inp = q4e::Json::object();
            q4e::Json blk = q4e::Json::object();
            blk["type"] = "tool_use";
            blk["id"] = tc.id;
            blk["name"] = tc.name;
            blk["input"] = std::move(inp);
            content_arr.push_back(std::move(blk));
        }

        q4e::Json usage = q4e::Json::object();
        usage["input_tokens"] = uncached_input_tokens;
        usage["cache_creation_input_tokens"] = 0;
        usage["cache_read_input_tokens"] = cached_tokens;
        usage["output_tokens"] = (int)generated.size();

        q4e::Json resp = q4e::Json::object();
        resp["id"] = msg_id;
        resp["type"] = "message";
        resp["role"] = "assistant";
        resp["model"] = req_model;
        resp["content"] = std::move(content_arr);
        resp["stop_reason"] = stop_reason;
        resp["stop_sequence"] = hit_stop_str ? q4e::Json(matched_stop) : q4e::Json(nullptr);
        resp["usage"] = std::move(usage);
        resp["timings"] = build_timings_json(timing, cached_tokens);
        send_json_response(fd, 200, "OK", resp.dump());
    }

    double pf_tps  = (timing.prefill_ms > 0) ? (timing.prefill_tokens * 1000.0 / timing.prefill_ms) : 0.0;
    double dec_tps = (timing.decode_ms  > 0) ? (timing.decode_tokens  * 1000.0 / timing.decode_ms)  : 0.0;
    double mtp_pct = (timing.mtp_drafts > 0) ? (100.0 * timing.mtp_accepted / timing.mtp_drafts) : 0.0;
    std::fprintf(stderr,
                 "[q4e] POST /v1/messages | prompt=%d (cache=%d, new=%d @ %.1f t/s) | gen=%d @ %.1f t/s (MTP %.1f%%) | stop=%s%s%s\n",
                 total_prompt_tokens, cached_tokens, timing.prefill_tokens, pf_tps,
                 timing.decode_tokens, dec_tps, mtp_pct, stop_reason,
                 timing.thinking_budget_hit ? " [think_cap]" : "",
                 client_aborted ? " [aborted]" : "");
}

void handle_client(int fd, ServerState* st) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    HttpRequest req;
    std::string err;
    if (!read_http_request(fd, req, err)) {
        ::close(fd);
        return;
    }

    if (req.method == "OPTIONS") {
        static constexpr const char* kOpt =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Headers: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Connection: close\r\n\r\n";
        send_all(fd, kOpt, std::strlen(kOpt));
        ::close(fd);
        return;
    }

    try {
        std::string_view path = req.path;
        while (path.size() > 1 && path.back() == '/') path.remove_suffix(1);

        if (req.method == "GET" && (path == "/health" || path == "/")) {
            handle_health(fd, *st);
        } else if (req.method == "GET" && (path == "/props" || path == "/v1/props")) {
            handle_props(fd, *st);
        } else if (req.method == "GET" && (path == "/slots" || path == "/v1/slots")) {
            handle_slots(fd, *st);
        } else if (req.method == "GET" && (path == "/v1/models" || path == "/models")) {
            handle_models(fd, *st);
        } else if (req.method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions")) {
            handle_openai_chat(fd, req, *st);
        } else if (req.method == "POST" && (path == "/v1/messages" || path == "/messages")) {
            handle_anthropic_messages(fd, req, *st);
        } else if (req.method == "POST" && (path == "/v1/messages/count_tokens" || path == "/messages/count_tokens")) {
            handle_count_tokens(fd, req, *st);
        } else {
            send_error_openai(fd, 404, "Not Found", "Unknown endpoint: " + req.method + " " + req.path, "not_found_error");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[q4e] Request error (%s %s): %s\n", req.method.c_str(), req.path.c_str(), e.what());
        send_error_openai(fd, 500, "Internal Server Error", e.what(), "server_error");
    }

    ::close(fd);
}

void print_usage(const char* prog) {
    std::printf(
        "q4e-server — Bespoke Qwen4-35B-A3B Dual-Protocol (OpenAI + Anthropic) Inference Server\n\n"
        "Usage: %s [options]\n\n"
        "Options:\n"
        "  --pack <dir>           Packed q4e model directory (default: /mnt/data/ai-models/engine/packs/qwen4-35b-a3b-ud-iq4_xs)\n"
        "  --host <ip>            Bind host (default: 127.0.0.1)\n"
        "  --port <port>          Bind port (default: 8080)\n"
        "  --model-name <id>      Primary model ID (default: qwen4-35b-a3b)\n"
        "  --ctx <N>              Max context length up to 262144 (default: 262144)\n"
        "  --vram-kv <N>          Tokens in VRAM KV before pinned RAM spill (default: 131072)\n"
        "  --kv-q8 / --kv-f16     KV cache quantization (default: --kv-q8)\n"
        "  --hot-mb <N>           Target VRAM MiB for exclusive hot experts (default: 3500)\n"
        "  --threads <N>          Pinned Zen 4 AVX-512 worker threads (default: 7)\n"
        "  --ple-cache-mb <N>     RAM LRU cache for PLE table rows (default: 256)\n"
        "  --mtp-k <0..4>         MTP blk.40 speculative draft tokens (default: 1; 0=off)\n"
        "  --no-mtp               Disable MTP speculative decoding\n"
        "  --dflash <dir>         DFlash 2 block-diffusion drafter directory (replaces blk.40 MTP!)\n"
        "  --dflash-block <2..8>  DFlash 2 block size B (default: 5 -> 4 parallel drafts/round)\n"
        "  --dflash-min-p <float> DFlash 2 lossless confidence truncation threshold (default: 0.0)\n"
        "  --dflash-adaptive / --no-dflash-adaptive  Adaptive DFlash 2 block size B (default: on)\n"
        "  --dflash-shortlist <K> DFlash 2 Q4_0 draft vocab shortlist size (default: 40960; 0=full)\n"
        "  --cold-skip-w <float>  Cache-aware cold expert skip weight threshold (default: 0.0)\n"
        "  --dynamic-hot / --no-dynamic-hot  Hysteretic VRAM<->RAM hot expert promotion (default: on)\n"
        "  --profile <path>       Optional expert heat map file\n"
        "  --lora <gguf>          Optional dynamic LoRA GGUF path\n"
        "  --lora-scale <float>   LoRA scale (default: 1.0)\n"
        "  --cvec <gguf>          Optional dynamic control vector GGUF path\n"
        "  --cvec-scale <float>   Control vector scale (default: 1.0)\n"
        "  --cache-mb <N>         Prefix Snapshot RAM cache MiB (default: 1024; 0=off)\n"
        "  --cache-dir <dir>      Prefix Snapshot NVMe spill dir (default: /mnt/data/ai-models/engine/cache)\n",
        prog);
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::setvbuf(stderr, nullptr, _IOLBF, 0);
    ::signal(SIGPIPE, SIG_IGN);

    q4e::EngineOptions opts;
    opts.pack_dir           = "/mnt/data/ai-models/engine/packs/qwen4-35b-a3b-ud-iq4_xs";
    opts.max_ctx            = 262144;
    opts.vram_kv_cap        = 65536;
    opts.kv_quant           = 2;
    opts.hot_vram_mb        = 5200;
    opts.ple_cache_mb       = 256;
    opts.cpu_threads        = 8;
    opts.enable_mtp         = true;
    opts.mtp_draft_k        = 1;
    opts.enable_dynamic_hot = true;

    std::string host = "127.0.0.1";
    int port = 8080;
    std::string model_name = "qwen4-35b-a3b";
    size_t cache_mb = 1024;
    std::string cache_dir = "/mnt/data/ai-models/engine/cache";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing argument for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else if (a == "--pack")           opts.pack_dir = need();
        else if (a == "--host")           host = need();
        else if (a == "--port")           port = std::atoi(need());
        else if (a == "--model-name")     model_name = need();
        else if (a == "--ctx")            opts.max_ctx = std::atoi(need());
        else if (a == "--vram-kv")        opts.vram_kv_cap = std::atoi(need());
        else if (a == "--kv-q8")          opts.kv_quant = 1;
        else if (a == "--kv-q4")          opts.kv_quant = 2;
        else if (a == "--kv-f16")         opts.kv_quant = 0;
        else if (a == "--hot-mb")         opts.hot_vram_mb = std::atoi(need());
        else if (a == "--threads")        opts.cpu_threads = std::atoi(need());
        else if (a == "--ple-cache-mb")   opts.ple_cache_mb = std::atoi(need());
        else if (a == "--mtp-k")          { opts.mtp_draft_k = std::atoi(need()); opts.enable_mtp = (opts.mtp_draft_k > 0); }
        else if (a == "--mtp-min-p")      opts.mtp_min_p = std::strtof(need(), nullptr);
        else if (a == "--dflash")         { opts.dflash_dir = need(); if (!opts.dflash_dir.empty()) opts.enable_mtp = false; }
        else if (a == "--dflash-block")   opts.dflash_block = std::atoi(need());
        else if (a == "--dflash-min-p")   opts.dflash_min_p = std::strtof(need(), nullptr);
        else if (a == "--dflash-adaptive")    opts.dflash_adaptive = true;
        else if (a == "--no-dflash-adaptive") opts.dflash_adaptive = false;
        else if (a == "--dflash-shortlist")   opts.dflash_shortlist = std::atoi(need());
        else if (a == "--cold-skip-w")        opts.cold_skip_min_w = std::strtof(need(), nullptr);
        else if (a == "--lookup-max-t")   opts.lookup_max_t = std::atoi(need());
        else if (a == "--no-mtp")         { opts.enable_mtp = false; opts.mtp_draft_k = 0; }
        else if (a == "--dynamic-hot")    opts.enable_dynamic_hot = true;
        else if (a == "--no-dynamic-hot") opts.enable_dynamic_hot = false;
        else if (a == "--cold-q3k")       opts.use_cold_q3k = true;
        else if (a == "--no-cold-q3k")    opts.use_cold_q3k = false;
        else if (a == "--profile")        opts.profile_path = need();
        else if (a == "--lora")           opts.lora_gguf_path = need();
        else if (a == "--lora-scale")     opts.lora_scale = std::strtof(need(), nullptr);
        else if (a == "--cvec")           opts.cvec_gguf_path = need();
        else if (a == "--cvec-scale")     opts.cvec_scale = std::strtof(need(), nullptr);
        else if (a == "--cache-mb")       cache_mb = (size_t)std::strtoull(need(), nullptr, 10);
        else if (a == "--cache-dir")      cache_dir = need();
        else {
            std::fprintf(stderr, "Unknown option: %s\n", a.c_str());
            return 2;
        }
    }

    if (opts.vram_kv_cap > opts.max_ctx) opts.vram_kv_cap = opts.max_ctx;

    ServerState st;
    st.default_model = model_name;
    st.model_aliases = {model_name};
    if (model_name != "qwen4-35b-a3b-ud-iq4_xs") st.model_aliases.push_back("qwen4-35b-a3b-ud-iq4_xs");
    if (model_name != "qwen4-35b-a3b")           st.model_aliases.push_back("qwen4-35b-a3b");

    std::fprintf(stderr, "[q4e-server] Loading pack: %s\n", opts.pack_dir.c_str());
    try {
        st.engine.load(opts);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[q4e-server] FATAL load error: %s\n", e.what());
        return 1;
    }

    // Collect stop token IDs (<|im_end|>, <|endoftext|>, eos)
    auto add_stop_tok = [&](const char* tok_str) {
        int32_t tid = st.engine.tokenizer().token_to_id(tok_str);
        if (tid >= 0 && std::find(st.default_stop_ids.begin(), st.default_stop_ids.end(), tid) == st.default_stop_ids.end()) {
            st.default_stop_ids.push_back(tid);
        }
    };
    add_stop_tok("<|im_end|>");
    add_stop_tok("<|endoftext|>");

    st.think_end_token_id = st.engine.tokenizer().token_to_id("</think>");
    if (st.think_end_token_id >= 0) {
        st.think_close_tokens = st.engine.tokenizer().encode("\n</think>\n\n", true);
        if (st.think_close_tokens.empty()) {
            st.think_close_tokens.push_back(st.think_end_token_id);
        }
    }

    if (cache_mb > 0) {
        // Stable model+config signature so persisted NVMe snapshots are only reused by compatible engine configs
        const char* kv_tag = (opts.kv_quant == 2 ? "q4r4" : (opts.kv_quant == 1 ? "q8r4" : "f16r4"));
        std::string spec_sig = st.engine.has_dflash2()
            ? ("df2:" + opts.dflash_dir)
            : ((st.engine.has_mtp() && opts.enable_mtp && opts.mtp_draft_k > 0) ? "mtp" : "nomtp");
        std::string sig_str = opts.pack_dir + "|" + kv_tag + "|" + spec_sig + "|" +
                              opts.lora_gguf_path + "|" + opts.cvec_gguf_path;
        uint64_t sig = 14695981039346656037ULL;
        for (unsigned char c : sig_str) { sig ^= c; sig *= 1099598103934665ULL; }
        st.prefix_cache = std::make_unique<q4e::PrefixCache>(cache_mb, cache_dir, sig);
    }

    int srv_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv_fd < 0) {
        std::perror("socket");
        return 1;
    }
    int yes = 1;
    setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) <= 0) {
        std::fprintf(stderr, "[q4e-server] Invalid host IP: %s\n", host.c_str());
        ::close(srv_fd);
        return 1;
    }
    if (::bind(srv_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::perror("bind");
        ::close(srv_fd);
        return 1;
    }
    if (::listen(srv_fd, 64) < 0) {
        std::perror("listen");
        ::close(srv_fd);
        return 1;
    }

    // Install graceful shutdown handlers AFTER model load finishes
    // (so SIGTERM during model load exits immediately instead of blocking 20s+)
    ::signal(SIGINT, handle_signal);
    ::signal(SIGTERM, handle_signal);

    std::string spec_banner = st.engine.has_dflash2()
        ? ("DFlash2 B=" + std::to_string(std::clamp(opts.dflash_block, 2, q4e::MAX_DFLASH_B)) +
           (opts.dflash_adaptive ? " (adaptive, min_p=" : " (min_p=") +
           std::to_string(opts.dflash_min_p).substr(0, 4) + ")")
        : ("MTP K=" + std::to_string((st.engine.has_mtp() && opts.enable_mtp) ? opts.mtp_draft_k : 0));
    std::fprintf(stderr,
                 "[q4e-server] READY on http://%s:%d\n"
                 "  OpenAI API   : http://%s:%d/v1/chat/completions  (pi)\n"
                 "  Anthropic API: http://%s:%d/v1/messages          (claude-qwen4)\n"
                 "  Health/Models: /health, /props, /slots, /v1/models, /v1/messages/count_tokens\n"
                 "  Config       : ctx=%d (vram_kv=%d, %s), %s, dynamic_hot=%s, prefix_cache=%zu MiB\n",
                 host.c_str(), port, host.c_str(), port, host.c_str(), port,
                 opts.max_ctx, opts.vram_kv_cap,
                 (opts.kv_quant == 2 ? "Q4_0" : (opts.kv_quant == 1 ? "Q8_0" : "FP16")),
                 spec_banner.c_str(),
                 opts.enable_dynamic_hot ? "on" : "off", cache_mb);
    std::fflush(stderr);

    while (!g_shutdown.load(std::memory_order_relaxed)) {
        pollfd pfd{};
        pfd.fd = srv_fd;
        pfd.events = POLLIN;
        int pr = ::poll(&pfd, 1, 200);
        if (pr <= 0) continue;

        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(srv_fd, reinterpret_cast<sockaddr*>(&cli), &clen);
        if (cfd < 0) continue;

        std::thread(handle_client, cfd, &st).detach();
    }

    std::fprintf(stderr, "\n[q4e-server] Shutting down cleanly...\n");
    ::close(srv_fd);
    {
        std::lock_guard<std::mutex> lock(st.engine_mu);
        if (st.prefix_cache) st.prefix_cache->persist_to_disk(512, 4);
        st.engine.unload();
    }
    return 0;
}
