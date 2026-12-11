#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace q4e {

struct Json {
    using Array  = std::vector<Json>;
    using Object = std::vector<std::pair<std::string, Json>>; // preserves insertion order!

    enum class Kind { Null, Bool, Int, Double, String, Array, Object };

    Kind kind = Kind::Null;
    bool bval = false;
    int64_t ival = 0;
    double dval = 0.0;
    std::string sval;
    Array aval;
    Object oval;

    Json() = default;
    Json(std::nullptr_t) : kind(Kind::Null) {}
    Json(bool b) : kind(Kind::Bool), bval(b) {}
    Json(int v) : kind(Kind::Int), ival(v) {}
    Json(int64_t v) : kind(Kind::Int), ival(v) {}
    Json(uint64_t v) : kind(Kind::Int), ival((int64_t)v) {}
    Json(double d) : kind(Kind::Double), dval(d) {}
    Json(const char* s) : kind(Kind::String), sval(s ? s : "") {}
    Json(std::string s) : kind(Kind::String), sval(std::move(s)) {}
    Json(Array a) : kind(Kind::Array), aval(std::move(a)) {}
    Json(Object o) : kind(Kind::Object), oval(std::move(o)) {}

    static Json array(Array a = {}) { return Json(std::move(a)); }
    static Json object(Object o = {}) { return Json(std::move(o)); }

    bool is_null()   const { return kind == Kind::Null; }
    bool is_bool()   const { return kind == Kind::Bool; }
    bool is_int()    const { return kind == Kind::Int; }
    bool is_number() const { return kind == Kind::Int || kind == Kind::Double; }
    bool is_string() const { return kind == Kind::String; }
    bool is_array()  const { return kind == Kind::Array; }
    bool is_object() const { return kind == Kind::Object; }

    double as_double(double def = 0.0) const {
        if (kind == Kind::Double) return dval;
        if (kind == Kind::Int)    return (double)ival;
        return def;
    }
    int64_t as_int(int64_t def = 0) const {
        if (kind == Kind::Int)    return ival;
        if (kind == Kind::Double) return (int64_t)dval;
        return def;
    }
    bool as_bool(bool def = false) const {
        return (kind == Kind::Bool) ? bval : def;
    }
    const std::string& as_string() const {
        static const std::string empty;
        return (kind == Kind::String) ? sval : empty;
    }

    const Json* find(std::string_view key) const {
        if (kind != Kind::Object) return nullptr;
        for (const auto& kv : oval) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }
    bool contains(std::string_view key) const { return find(key) != nullptr; }

    Json& operator[](const std::string& key) {
        if (kind != Kind::Object) { kind = Kind::Object; oval.clear(); }
        for (auto& kv : oval) {
            if (kv.first == key) return kv.second;
        }
        oval.emplace_back(key, Json());
        return oval.back().second;
    }

    void push_back(Json v) {
        if (kind != Kind::Array) { kind = Kind::Array; aval.clear(); }
        aval.push_back(std::move(v));
    }

    static void append_escaped(std::string& out, std::string_view s) {
        out.push_back('"');
        for (unsigned char c : s) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                        out += buf;
                    } else {
                        out.push_back((char)c);
                    }
            }
        }
        out.push_back('"');
    }

    void dump_to(std::string& out) const {
        switch (kind) {
            case Kind::Null: out += "null"; break;
            case Kind::Bool: out += (bval ? "true" : "false"); break;
            case Kind::Int:  out += std::to_string(ival); break;
            case Kind::Double: {
                if (!std::isfinite(dval)) { out += "null"; break; }
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.10g", dval);
                out += buf;
                break;
            }
            case Kind::String: append_escaped(out, sval); break;
            case Kind::Array:
                out.push_back('[');
                for (size_t i = 0; i < aval.size(); ++i) {
                    if (i > 0) out.push_back(',');
                    aval[i].dump_to(out);
                }
                out.push_back(']');
                break;
            case Kind::Object:
                out.push_back('{');
                for (size_t i = 0; i < oval.size(); ++i) {
                    if (i > 0) out.push_back(',');
                    append_escaped(out, oval[i].first);
                    out.push_back(':');
                    oval[i].second.dump_to(out);
                }
                out.push_back('}');
                break;
        }
    }

    std::string dump() const {
        std::string out;
        out.reserve(256);
        dump_to(out);
        return out;
    }

    static bool parse(std::string_view text, Json& out, std::string* err = nullptr) {
        size_t pos = 0;
        auto skip_ws = [&]() {
            while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\r' || text[pos] == '\n')) ++pos;
        };
        auto fail = [&](const char* msg) -> bool {
            if (err) *err = std::string(msg) + " at offset " + std::to_string(pos);
            return false;
        };
        auto parse_hex4 = [&](uint32_t& cp) -> bool {
            if (pos + 4 > text.size()) return false;
            cp = 0;
            for (int i = 0; i < 4; ++i) {
                char c = text[pos++];
                cp <<= 4;
                if (c >= '0' && c <= '9') cp |= (uint32_t)(c - '0');
                else if (c >= 'a' && c <= 'f') cp |= (uint32_t)(c - 'a' + 10);
                else if (c >= 'A' && c <= 'F') cp |= (uint32_t)(c - 'A' + 10);
                else return false;
            }
            return true;
        };
        auto append_utf8 = [](std::string& dst, uint32_t cp) {
            if (cp <= 0x7F) {
                dst.push_back((char)cp);
            } else if (cp <= 0x7FF) {
                dst.push_back((char)(0xC0 | (cp >> 6)));
                dst.push_back((char)(0x80 | (cp & 0x3F)));
            } else if (cp <= 0xFFFF) {
                dst.push_back((char)(0xE0 | (cp >> 12)));
                dst.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                dst.push_back((char)(0x80 | (cp & 0x3F)));
            } else {
                dst.push_back((char)(0xF0 | (cp >> 18)));
                dst.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
                dst.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                dst.push_back((char)(0x80 | (cp & 0x3F)));
            }
        };
        auto parse_str = [&](std::string& s) -> bool {
            if (pos >= text.size() || text[pos] != '"') return fail("expected '\"'");
            ++pos;
            s.clear();
            while (pos < text.size()) {
                char c = text[pos++];
                if (c == '"') return true;
                if (c == '\\') {
                    if (pos >= text.size()) return fail("truncated escape");
                    char e = text[pos++];
                    switch (e) {
                        case '"':  s.push_back('"'); break;
                        case '\\': s.push_back('\\'); break;
                        case '/':  s.push_back('/'); break;
                        case 'b':  s.push_back('\b'); break;
                        case 'f':  s.push_back('\f'); break;
                        case 'n':  s.push_back('\n'); break;
                        case 'r':  s.push_back('\r'); break;
                        case 't':  s.push_back('\t'); break;
                        case 'u': {
                            uint32_t cp = 0;
                            if (!parse_hex4(cp)) return fail("invalid \\uXXXX");
                            if (cp >= 0xD800 && cp <= 0xDBFF && pos + 6 <= text.size() && text[pos] == '\\' && text[pos + 1] == 'u') {
                                pos += 2;
                                uint32_t lo = 0;
                                if (!parse_hex4(lo)) return fail("invalid surrogate");
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                            append_utf8(s, cp);
                            break;
                        }
                        default: return fail("unknown escape");
                    }
                } else {
                    s.push_back(c);
                }
            }
            return fail("unterminated string");
        };

        auto parse_val = [&](auto& self, Json& v, int depth) -> bool {
            if (depth > 128) return fail("max JSON depth exceeded");
            skip_ws();
            if (pos >= text.size()) return fail("unexpected EOF");
            char c = text[pos];
            if (c == 'n') {
                if (text.substr(pos, 4) != "null") return fail("expected null");
                pos += 4; v = Json(nullptr); return true;
            }
            if (c == 't') {
                if (text.substr(pos, 4) != "true") return fail("expected true");
                pos += 4; v = Json(true); return true;
            }
            if (c == 'f') {
                if (text.substr(pos, 5) != "false") return fail("expected false");
                pos += 5; v = Json(false); return true;
            }
            if (c == '"') {
                std::string s;
                if (!parse_str(s)) return false;
                v = Json(std::move(s));
                return true;
            }
            if (c == '[') {
                ++pos;
                Array arr;
                skip_ws();
                if (pos < text.size() && text[pos] == ']') { ++pos; v = Json(std::move(arr)); return true; }
                while (true) {
                    Json item;
                    if (!self(self, item, depth + 1)) return false;
                    arr.push_back(std::move(item));
                    skip_ws();
                    if (pos >= text.size()) return fail("unterminated array");
                    if (text[pos] == ']') { ++pos; break; }
                    if (text[pos] != ',') return fail("expected ',' or ']'");
                    ++pos;
                }
                v = Json(std::move(arr));
                return true;
            }
            if (c == '{') {
                ++pos;
                Object obj;
                skip_ws();
                if (pos < text.size() && text[pos] == '}') { ++pos; v = Json(std::move(obj)); return true; }
                while (true) {
                    skip_ws();
                    std::string key;
                    if (!parse_str(key)) return false;
                    skip_ws();
                    if (pos >= text.size() || text[pos] != ':') return fail("expected ':'");
                    ++pos;
                    Json val;
                    if (!self(self, val, depth + 1)) return false;
                    obj.emplace_back(std::move(key), std::move(val));
                    skip_ws();
                    if (pos >= text.size()) return fail("unterminated object");
                    if (text[pos] == '}') { ++pos; break; }
                    if (text[pos] != ',') return fail("expected ',' or '}'");
                    ++pos;
                }
                v = Json(std::move(obj));
                return true;
            }
            if (c == '-' || (c >= '0' && c <= '9')) {
                size_t start = pos;
                if (text[pos] == '-') ++pos;
                bool is_float = false;
                while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') ++pos;
                if (pos < text.size() && text[pos] == '.') {
                    is_float = true; ++pos;
                    while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') ++pos;
                }
                if (pos < text.size() && (text[pos] == 'e' || text[pos] == 'E')) {
                    is_float = true; ++pos;
                    if (pos < text.size() && (text[pos] == '+' || text[pos] == '-')) ++pos;
                    while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') ++pos;
                }
                std::string num(text.substr(start, pos - start));
                if (is_float) {
                    v = Json(std::strtod(num.c_str(), nullptr));
                } else {
                    char* endp = nullptr;
                    long long iv = std::strtoll(num.c_str(), &endp, 10);
                    v = Json((int64_t)iv);
                }
                return true;
            }
            return fail("unexpected character");
        };

        if (!parse_val(parse_val, out, 0)) return false;
        skip_ws();
        return pos == text.size() ? true : fail("trailing garbage");
    }
};

} // namespace q4e
