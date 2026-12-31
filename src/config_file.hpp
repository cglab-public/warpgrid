#pragma once
#include "json.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ink {

enum class ConfigKeyKind {
    Unknown,
    Value,
    Bool,
    RepeatableValue,
};

struct ConfigEntry {
    std::string key;
    std::string value;
    bool is_bool = false;
    bool bool_val = false;
};

struct ParsedConfigFile {
    std::vector<ConfigEntry> entries;
};

namespace detail {

inline std::string trim_ws(std::string_view sv) {
    size_t b = 0;
    while (b < sv.size() && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
    size_t e = sv.size();
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
    return std::string(sv.substr(b, e - b));
}

inline std::string normalize_config_key(std::string_view raw) {
    std::string s = trim_ws(raw);
    while (s.size() >= 2 && s[0] == '-' && s[1] == '-') {
        s.erase(0, 2);
    }
    for (char& c : s) {
        if (c == '_') c = '-';
        else c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (s == "max-seq") s = "max-seq-len";
    return s;
}

inline const std::unordered_map<std::string, ConfigKeyKind>& config_key_schema() {
    static const std::unordered_map<std::string, ConfigKeyKind> schema = {
        {"model", ConfigKeyKind::Value},
        {"chat-template-file", ConfigKeyKind::Value},
        {"served-model-name", ConfigKeyKind::Value},
        {"host", ConfigKeyKind::Value},
        {"port", ConfigKeyKind::Value},
        {"max-seq-len", ConfigKeyKind::Value},
        {"max-chunk", ConfigKeyKind::Value},
        {"max-slots", ConfigKeyKind::Value},
        {"max-temp", ConfigKeyKind::Value},
        {"min-free-mem-gb", ConfigKeyKind::Value},
        {"thermal-cooldown-ms", ConfigKeyKind::Value},
        {"ssd-cache", ConfigKeyKind::Value},
        {"ssd-cache-gb", ConfigKeyKind::Value},
        {"drain-timeout-ms", ConfigKeyKind::Value},
        {"api-key", ConfigKeyKind::Value},
        {"api-key-file", ConfigKeyKind::Value},
        {"otlp-endpoint", ConfigKeyKind::Value},
        {"default-temp", ConfigKeyKind::Value},
        {"default-top-p", ConfigKeyKind::Value},
        {"default-top-k", ConfigKeyKind::Value},
        {"default-min-p", ConfigKeyKind::Value},
        {"dry-multiplier", ConfigKeyKind::Value},
        {"dry-base", ConfigKeyKind::Value},
        {"dry-allowed-length", ConfigKeyKind::Value},
        {"dry-penalty-last-n", ConfigKeyKind::Value},
        {"default-thinking-budget", ConfigKeyKind::Value},
        {"reserve-answer-tokens", ConfigKeyKind::Value},
        {"loop-tool-threshold", ConfigKeyKind::Value},
        {"loop-action", ConfigKeyKind::Value},
        {"draft-k", ConfigKeyKind::Value},
        {"draft-model", ConfigKeyKind::Value},
        {"draft-vocab-file", ConfigKeyKind::Value},
        {"draft-pca-head", ConfigKeyKind::Value},
        {"dflash2", ConfigKeyKind::Value},
        {"eagle3", ConfigKeyKind::Value},
        {"mtp-draft-vocab", ConfigKeyKind::Value},
        {"dspark", ConfigKeyKind::Value},
        {"engram", ConfigKeyKind::Value},
        {"router-top-p", ConfigKeyKind::Value},
        {"router-min-k", ConfigKeyKind::Value},
        {"loop-sidecar", ConfigKeyKind::Value},
        {"loop-mode", ConfigKeyKind::Value},
        {"prefill-mode", ConfigKeyKind::Value},
        {"kv-dtype", ConfigKeyKind::Value},
        {"tc-dtype", ConfigKeyKind::Value},
        {"moe-tc-dtype", ConfigKeyKind::Value},
        {"moe-tc-thresh", ConfigKeyKind::Value},
        {"num-loops", ConfigKeyKind::Value},
        {"kv-cache-mode", ConfigKeyKind::Value},
        {"rank-cache", ConfigKeyKind::Value},
        {"rank-cache-max-gb", ConfigKeyKind::Value},
        {"cold-moe-pct", ConfigKeyKind::Value},
        {"cold-moe-cache-mb", ConfigKeyKind::Value},
        {"moe-nvme-dir", ConfigKeyKind::Value},
        {"moe-nvme-max-gb", ConfigKeyKind::Value},
        {"cache-keep-latest", ConfigKeyKind::Value},
        {"dashboard-cors-origin", ConfigKeyKind::Value},
        {"tp-size", ConfigKeyKind::Value},
        {"tp-rank", ConfigKeyKind::Value},
        {"tp-master", ConfigKeyKind::Value},
        {"pp-role", ConfigKeyKind::Value},
        {"pp-layers", ConfigKeyKind::Value},
        {"pp-next", ConfigKeyKind::Value},
        {"pp-listen", ConfigKeyKind::Value},
        {"pp-timeout-ms", ConfigKeyKind::Value},
        {"pp-boot-timeout-ms", ConfigKeyKind::Value},
        {"pp-microbatches", ConfigKeyKind::Value},
        {"pp-wire-quant", ConfigKeyKind::Value},
        {"pp-hedge-peers", ConfigKeyKind::Value},
        {"pp-udp-port-offset", ConfigKeyKind::Value},
        {"ep-wire-quant", ConfigKeyKind::Value},
        {"ep-hedge-peers", ConfigKeyKind::Value},
        {"ep-udp-port-offset", ConfigKeyKind::Value},
        {"expert-peer-deadline-ms", ConfigKeyKind::Value},
        {"warplink-wire-quant", ConfigKeyKind::Value},
        {"warplink-hedge-peers", ConfigKeyKind::Value},
        {"warplink-udp-port-offset", ConfigKeyKind::Value},
        {"reap-profile-out", ConfigKeyKind::Value},
        {"auto", ConfigKeyKind::Bool},
        {"auto-optimize", ConfigKeyKind::Bool},
        {"verbose", ConfigKeyKind::Bool},
        {"no-loop-stop", ConfigKeyKind::Bool},
        {"loop-nudge", ConfigKeyKind::Bool},
        {"no-dashboard", ConfigKeyKind::Bool},
        {"dashboard", ConfigKeyKind::Bool},
        {"spec-ngram", ConfigKeyKind::Bool},
        {"dflash2-tree", ConfigKeyKind::Bool},
        {"mtp-tree", ConfigKeyKind::Bool},
        {"self-spec", ConfigKeyKind::Bool},
        {"draft-nvfp4", ConfigKeyKind::Bool},
        {"fast-fp8", ConfigKeyKind::Bool},
        {"kv-int4", ConfigKeyKind::Bool},
        {"kv-int2", ConfigKeyKind::Bool},
        {"prune-caches", ConfigKeyKind::Bool},
        {"head-screen", ConfigKeyKind::Bool},
        {"head-screen-offload", ConfigKeyKind::Bool},
        {"gumbo-tree", ConfigKeyKind::Bool},
        {"low-mem", ConfigKeyKind::Bool},
        {"discover", ConfigKeyKind::Bool},
        {"pp-local-fallback", ConfigKeyKind::Bool},
        {"pp-spec-batch", ConfigKeyKind::Bool},
        {"no-pp-spec-batch", ConfigKeyKind::Bool},
        {"pp-udp-fec", ConfigKeyKind::Bool},
        {"pp-ws", ConfigKeyKind::Bool},
        {"ep-udp-fec", ConfigKeyKind::Bool},
        {"ep-ws", ConfigKeyKind::Bool},
        {"warplink-udp-fec", ConfigKeyKind::Bool},
        {"warplink-ws", ConfigKeyKind::Bool},
        {"expert-peer", ConfigKeyKind::RepeatableValue},
    };
    return schema;
}

inline ConfigKeyKind lookup_config_key(const std::string& norm_key) {
    const auto& schema = config_key_schema();
    auto it = schema.find(norm_key);
    return (it == schema.end()) ? ConfigKeyKind::Unknown : it->second;
}

inline std::string format_json_number(double v) {
    if (std::isfinite(v) && std::floor(v) == v && std::fabs(v) < 9e15) {
        return std::to_string(static_cast<long long>(v));
    }
    std::ostringstream oss;
    oss << v;
    return oss.str();
}

inline std::string strip_kv_comment(std::string_view line) {
    bool in_quote = false;
    char quote_ch = 0;
    bool escaped = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (escaped) {
            escaped = false;
            continue;
        }
        if (in_quote) {
            if (c == '\\') escaped = true;
            else if (c == quote_ch) in_quote = false;
            continue;
        }
        if (c == '"' || c == '\'') {
            in_quote = true;
            quote_ch = c;
        } else if (c == '#') {
            return std::string(line.substr(0, i));
        }
    }
    return std::string(line);
}

inline bool unquote_scalar(const std::string& raw, std::string& out, std::string& out_err) {
    std::string s = trim_ws(raw);
    if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\''))) {
        char q = s.front();
        out.clear();
        for (size_t i = 1; i + 1 < s.size(); ++i) {
            if (q == '"' && s[i] == '\\' && i + 2 < s.size()) {
                char n = s[++i];
                if (n == 'n') out.push_back('\n');
                else if (n == 't') out.push_back('\t');
                else if (n == 'r') out.push_back('\r');
                else out.push_back(n);
            } else {
                out.push_back(s[i]);
            }
        }
        return true;
    }
    if (!s.empty() && (s.front() == '"' || s.front() == '\'')) {
        out_err = "unterminated quoted string: " + s;
        return false;
    }
    out = s;
    return true;
}

inline bool parse_bool_literal(const std::string& raw, bool& out_val) {
    std::string s = trim_ws(raw);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "true") { out_val = true; return true; }
    if (s == "false") { out_val = false; return true; }
    return false;
}

inline bool parse_kv_string_array(const std::string& raw, std::vector<std::string>& out, std::string& out_err) {
    std::string s = trim_ws(raw);
    if (s.size() < 2 || s.front() != '[' || s.back() != ']') {
        out_err = "expected array [...]";
        return false;
    }
    std::string inner = trim_ws(std::string_view(s).substr(1, s.size() - 2));
    if (inner.empty()) return true;
    std::string cur;
    bool in_q = false;
    char qch = 0;
    bool esc = false;
    auto flush_item = [&]() -> bool {
        std::string v;
        if (!unquote_scalar(cur, v, out_err)) return false;
        if (!v.empty()) out.push_back(std::move(v));
        cur.clear();
        return true;
    };
    for (char c : inner) {
        if (esc) { cur.push_back(c); esc = false; continue; }
        if (in_q) {
            cur.push_back(c);
            if (c == '\\') esc = true;
            else if (c == qch) in_q = false;
            continue;
        }
        if (c == '"' || c == '\'') { in_q = true; qch = c; cur.push_back(c); }
        else if (c == ',') { if (!flush_item()) return false; }
        else cur.push_back(c);
    }
    if (in_q) {
        out_err = "unterminated quoted string in array";
        return false;
    }
    return flush_item();
}

}

inline bool parse_config_content(const std::string& content,
                                 const std::string& filename_hint,
                                 ParsedConfigFile& out,
                                 std::string& out_err) {
    out.entries.clear();
    out_err.clear();
    std::string trimmed = detail::trim_ws(content);
    if (trimmed.empty()) return true;

    const bool looks_json = (trimmed.front() == '{') ||
        (filename_hint.size() >= 5 && filename_hint.substr(filename_hint.size() - 5) == ".json");

    if (looks_json) {
        json::Value root;
        try {
            root = json::parse(trimmed);
        } catch (const std::exception& e) {
            out_err = std::string("invalid JSON config: ") + e.what();
            return false;
        }
        if (!root.is_object()) {
            out_err = "JSON config root must be an object";
            return false;
        }
        for (const auto& [raw_key, val] : root.obj) {
            std::string key = detail::normalize_config_key(raw_key);
            ConfigKeyKind kind = detail::lookup_config_key(key);
            if (kind == ConfigKeyKind::Unknown) {
                out_err = "unknown config key '" + key + "'";
                return false;
            }
            if (val.is_null()) continue;
            if (kind == ConfigKeyKind::Bool) {
                if (!val.is_bool()) {
                    out_err = "config key '" + key + "' must be a boolean";
                    return false;
                }
                out.entries.push_back(ConfigEntry{key, "", true, val.b});
            } else if (kind == ConfigKeyKind::RepeatableValue) {
                if (val.is_array()) {
                    for (const auto& item : val.arr) {
                        if (!item.is_string()) {
                            out_err = "config key '" + key + "' array elements must be strings";
                            return false;
                        }
                        out.entries.push_back(ConfigEntry{key, item.as_str(), false, false});
                    }
                } else if (val.is_string()) {
                    out.entries.push_back(ConfigEntry{key, val.as_str(), false, false});
                } else {
                    out_err = "config key '" + key + "' must be a string or array of strings";
                    return false;
                }
            } else {
                if (val.is_string()) {
                    out.entries.push_back(ConfigEntry{key, val.as_str(), false, false});
                } else if (val.is_number()) {
                    out.entries.push_back(ConfigEntry{key, detail::format_json_number(val.num), false, false});
                } else {
                    out_err = "config key '" + key + "' must be a string or number";
                    return false;
                }
            }
        }
        return true;
    }

    std::istringstream iss(content);
    std::string line;
    int line_no = 0;
    while (std::getline(iss, line)) {
        ++line_no;
        std::string clean = detail::trim_ws(detail::strip_kv_comment(line));
        if (clean.empty()) continue;
        if (clean.front() == '[' && clean.back() == ']') continue;
        size_t eq = clean.find('=');
        if (eq == std::string::npos) {
            out_err = "line " + std::to_string(line_no) + ": expected 'key = value'";
            return false;
        }
        std::string key = detail::normalize_config_key(std::string_view(clean).substr(0, eq));
        std::string rhs = detail::trim_ws(std::string_view(clean).substr(eq + 1));
        ConfigKeyKind kind = detail::lookup_config_key(key);
        if (kind == ConfigKeyKind::Unknown) {
            out_err = "line " + std::to_string(line_no) + ": unknown config key '" + key + "'";
            return false;
        }
        if (kind == ConfigKeyKind::Bool) {
            bool bv = false;
            if (!detail::parse_bool_literal(rhs, bv)) {
                out_err = "line " + std::to_string(line_no) + ": config key '" + key + "' must be true or false";
                return false;
            }
            out.entries.push_back(ConfigEntry{key, "", true, bv});
        } else if (kind == ConfigKeyKind::RepeatableValue) {
            if (!rhs.empty() && rhs.front() == '[') {
                std::vector<std::string> items;
                if (!detail::parse_kv_string_array(rhs, items, out_err)) {
                    out_err = "line " + std::to_string(line_no) + ": " + out_err;
                    return false;
                }
                for (auto& item : items) {
                    out.entries.push_back(ConfigEntry{key, std::move(item), false, false});
                }
            } else {
                std::string v;
                if (!detail::unquote_scalar(rhs, v, out_err)) {
                    out_err = "line " + std::to_string(line_no) + ": " + out_err;
                    return false;
                }
                out.entries.push_back(ConfigEntry{key, std::move(v), false, false});
            }
        } else {
            std::string v;
            if (!detail::unquote_scalar(rhs, v, out_err)) {
                out_err = "line " + std::to_string(line_no) + ": " + out_err;
                return false;
            }
            out.entries.push_back(ConfigEntry{key, std::move(v), false, false});
        }
    }
    return true;
}

inline bool load_config_file(const std::string& path,
                             ParsedConfigFile& out,
                             std::string& out_err) {
    out.entries.clear();
    out_err.clear();
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        out_err = "cannot open config file '" + path + "'";
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return parse_config_content(oss.str(), path, out, out_err);
}

inline bool expand_config_argv(int argc,
                               char** argv,
                               std::vector<std::string>& out_args,
                               std::string& out_config_path,
                               bool& out_print_config,
                               std::string& out_err) {
    out_args.clear();
    out_config_path.clear();
    out_print_config = false;
    out_err.clear();
    if (argc <= 0 || !argv) return true;

    std::vector<std::string> cli_passthrough;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i] ? argv[i] : "";
        if (a == "--config") {
            if (i + 1 >= argc || !argv[i + 1] || argv[i + 1][0] == '\0') {
                out_err = "--config requires a file path";
                return false;
            }
            out_config_path = argv[++i];
        } else if (a.rfind("--config=", 0) == 0) {
            out_config_path = a.substr(9);
            if (out_config_path.empty()) {
                out_err = "--config requires a file path";
                return false;
            }
        } else if (a == "--print-config" || a == "--config-check") {
            out_print_config = true;
        } else {
            cli_passthrough.push_back(std::move(a));
        }
    }

    std::unordered_set<std::string> cli_shadowed_keys;
    for (size_t i = 0; i < cli_passthrough.size(); ++i) {
        const std::string& tok = cli_passthrough[i];
        if (tok.rfind("--", 0) != 0) continue;
        std::string key = detail::normalize_config_key(tok);
        ConfigKeyKind kind = detail::lookup_config_key(key);
        if (kind == ConfigKeyKind::Value) {
            cli_shadowed_keys.insert(key);
            if (i + 1 < cli_passthrough.size()) ++i;
        } else if (kind == ConfigKeyKind::Bool) {
            cli_shadowed_keys.insert(key);
            if (key == "pp-spec-batch") cli_shadowed_keys.insert("no-pp-spec-batch");
            else if (key == "no-pp-spec-batch") cli_shadowed_keys.insert("pp-spec-batch");
        } else if (kind == ConfigKeyKind::RepeatableValue) {
            if (i + 1 < cli_passthrough.size()) ++i;
        }
    }

    out_args.push_back(argv[0] ? argv[0] : "warpgrid");
    if (!out_config_path.empty()) {
        ParsedConfigFile cfg;
        if (!load_config_file(out_config_path, cfg, out_err)) {
            return false;
        }
        for (const auto& e : cfg.entries) {
            if (cli_shadowed_keys.count(e.key) > 0) continue;
            if (e.is_bool) {
                if (e.bool_val) {
                    out_args.push_back("--" + e.key);
                } else if (e.key == "pp-spec-batch") {
                    out_args.push_back("--no-pp-spec-batch");
                }
            } else {
                out_args.push_back("--" + e.key);
                out_args.push_back(e.value);
            }
        }
    }
    for (auto& tok : cli_passthrough) {
        out_args.push_back(std::move(tok));
    }
    return true;
}

inline std::string format_resolved_config_json(const std::vector<std::string>& resolved_args,
                                               const std::string& config_path) {
    std::map<std::string, std::string> scalars;
    std::map<std::string, bool> bools;
    std::map<std::string, std::vector<std::string>> lists;
    for (size_t i = 1; i < resolved_args.size(); ++i) {
        const std::string& tok = resolved_args[i];
        if (tok.rfind("--", 0) != 0) continue;
        std::string key = detail::normalize_config_key(tok);
        ConfigKeyKind kind = detail::lookup_config_key(key);
        if (kind == ConfigKeyKind::Bool) {
            bools[key] = true;
        } else if (kind == ConfigKeyKind::RepeatableValue && i + 1 < resolved_args.size()) {
            lists[key].push_back(resolved_args[++i]);
        } else if (kind == ConfigKeyKind::Value && i + 1 < resolved_args.size()) {
            std::string val = resolved_args[++i];
            if (key == "api-key" && !val.empty()) val = "***";
            scalars[key] = std::move(val);
        } else if (i + 1 < resolved_args.size() && resolved_args[i + 1].rfind("--", 0) != 0) {
            std::string val = resolved_args[++i];
            if (key == "api-key" && !val.empty()) val = "***";
            scalars[key] = std::move(val);
        } else {
            bools[key] = true;
        }
    }
    std::string out = "{";
    bool first = true;
    auto sep = [&]() { if (!first) out += ","; first = false; };
    if (!config_path.empty()) {
        sep();
        out += "\"config_file\":" + json::escape_str(config_path);
    }
    for (const auto& [k, v] : scalars) {
        sep();
        out += json::escape_str(k) + ":" + json::escape_str(v);
    }
    for (const auto& [k, v] : bools) {
        sep();
        out += json::escape_str(k) + ":" + (v ? "true" : "false");
    }
    for (const auto& [k, arr] : lists) {
        sep();
        out += json::escape_str(k) + ":[";
        for (size_t i = 0; i < arr.size(); ++i) {
            if (i > 0) out += ",";
            out += json::escape_str(arr[i]);
        }
        out += "]";
    }
    out += "}";
    return out;
}

}
