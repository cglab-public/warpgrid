#pragma once
// WarpGrid Dashboard Control Plane v2: Local Model Selector, Official Auto-Optimize
// Recommendations, Full Expert Parameter Lab, and Safe Process Relaunch.
// Pure C++20 header-only, zero external dependencies, strict path traversal & DNS-rebinding safety.

#include "auto_optimize.hpp"
#include "json.hpp"
#include "win32_compat.hpp"

#ifndef _WIN32
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#else
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#endif

#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace ink {

struct LocalModelEntry {
    std::string name;
    std::string path;
    std::string format;       // "safetensors" or "gguf"
    uint64_t size_bytes = 0;
    std::string family_guess; // "Qwen4", "DeepSeek-V4.1", "Ergo", "Inkling", "Llama", etc.
    std::string quant_hint;   // e.g. "Q3_G32", "UD-Q3_K_XL", "EXL3", ""
    bool has_vision = false;
    bool active = false;
};

struct ControlConfig {
    std::string mode = "auto"; // "auto" or "expert"

    // Context, batching & 3-tier memory / HiCache
    int max_seq_len = 0;       // 0 = auto / backend default
    int max_slots = 0;         // 0 = auto / backend default
    int max_chunk = 0;         // 0 = auto / backend default
    std::string kv_dtype;      // "", "bf16", "fp8", "f16", "q8", "q4"
    double hicache_ram_gb = -1.0; // -1 = auto, 0 = off, >0 = explicit host RAM GiB
    std::string ssd_cache_dir; // "" = off; validated against allowlisted roots
    double ssd_cache_gb = 0.0; // 0 = default quota
    double vram_budget_gb = 0.0;
    double ram_budget_gb = 0.0;
    bool low_mem = false;
    bool disable_vision = false;

    // Compute, kernels & speculative acceleration
    std::string prefill_mode = "exact"; // "exact", "fast", "turbo"
    std::string tc_dtype = "bf16";      // "bf16", "fp16", "tf32", "off"
    std::string moe_tc_dtype = "fp16";  // "fp16", "bf16", "off"
    int moe_tc_thresh = 8;              // [1, 65536]
    std::string head_screen = "off";    // "off", "on", "offload"
    int head_screen_bits = 0;           // 0 = auto, 6, 8
    bool hybrid_cpu_miss = false;
    bool fast_fp8 = false;
    bool spec_ngram = false;
    int draft_k = 0;                    // 0 = auto
    float router_top_p = 1.0f;          // (0, 1]
    int router_min_k = 0;               // [0, 64]

    // CPU & Vulkan execution
    int cpu_threads = 0;                // 0 = auto
    int decode_threads = 0;             // 0 = auto
    bool cpu_pin = true;
    std::string cpu_isa = "auto";       // auto|scalar|avx2|vnni|avx512|sdot|i8mm|sve2|sme2|rvv
    bool use_vulkan = false;
    std::string vulkan_device;
    std::string vulkan_devices;
    bool prewarm_mmap = false;

    // Sampling, reasoning & loop safety
    float default_temp = -1.0f;         // <0 = backend default
    float default_top_p = -1.0f;        // <=0 = backend default
    int default_top_k = 0;
    float default_min_p = 0.0f;
    float dry_multiplier = 0.0f;
    float dry_base = 1.75f;
    int dry_allowed_length = 3;
    int dry_penalty_last_n = 1024;
    int default_thinking_budget = 0;
    int reserve_answer_tokens = 0;
    bool loop_stop = true;
    std::string loop_action = "stop";   // "stop", "compact-hint", or "context-error"
    bool loop_nudge = false;
    int loop_tool_threshold = 3;
};

// Startup-only server flags preserved across dashboard-initiated relaunches.
struct ControlLaunchPreserveOpts {
    std::string dashboard_cors_origin;
    std::string served_name;
    std::string otlp_endpoint;
    std::string bind_host;
    std::string api_key_file;
    std::string plugin_path;
    std::string plugin_config;
    bool verbose = false;
    bool tp_force = false;
    std::string dflash2_dir;
    std::string dspark_path;
    std::string draft_model_path;
    std::string engram_path;
    std::string rank_cache_dir;
    double rank_cache_max_gb = 0.0;
    int cold_moe_pct = 0;
    std::string moe_nvme_dir;
    double moe_nvme_max_gb = 0.0;
    std::string startup_ssd_cache_spec;
    double kv_budget_gb = 0.0;
};

struct ControlPlaneContext {
    bool enabled = false;
    std::string exe_path;
    std::string active_model_path;
    std::vector<std::string> models_dirs;
    int port = 8888;
    bool dashboard_enabled = false;
    ControlConfig current;
    ControlLaunchPreserveOpts preserve;
};

// ============================================================================
// Security helpers: strict Host / Origin / loopback / allowlist validation
// ============================================================================

inline bool parse_port_str_strict(std::string_view p, int& out_port) {
    if (p.empty() || p.size() > 5) return false;
    int val = 0;
    for (char c : p) {
        if (c < '0' || c > '9') return false;
        val = val * 10 + (c - '0');
    }
    if (val < 1 || val > 65535) return false;
    out_port = val;
    return true;
}

inline bool parse_host_port_strict(std::string_view authority, std::string& out_host_lower, int& out_port) {
    out_host_lower.clear();
    out_port = -1;
    while (!authority.empty() && (authority.front() == ' ' || authority.front() == '\t')) authority.remove_prefix(1);
    while (!authority.empty() && (authority.back() == ' ' || authority.back() == '\t' || authority.back() == '\r')) authority.remove_suffix(1);
    if (authority.empty()) return false;
    for (char c : authority) {
        if (c == '/' || c == '\\' || c == '@' || c == '?' || c == '#' || static_cast<unsigned char>(c) <= 0x20) {
            return false;
        }
    }
    std::string_view host;
    if (authority.front() == '[') {
        size_t close = authority.find(']');
        if (close == std::string_view::npos || close == 1) return false;
        host = authority.substr(1, close - 1);
        std::string_view rest = authority.substr(close + 1);
        if (!rest.empty()) {
            if (rest.front() != ':') return false;
            if (!parse_port_str_strict(rest.substr(1), out_port)) return false;
        }
    } else {
        size_t first_colon = authority.find(':');
        if (first_colon != std::string_view::npos) {
            if (authority.find(':', first_colon + 1) != std::string_view::npos) return false;
            host = authority.substr(0, first_colon);
            if (!parse_port_str_strict(authority.substr(first_colon + 1), out_port)) return false;
        } else {
            host = authority;
        }
    }
    if (host.empty()) return false;
    out_host_lower.reserve(host.size());
    for (char c : host) out_host_lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    return true;
}

inline bool parse_origin_strict(std::string_view origin, std::string& out_scheme,
                                std::string& out_host_lower, int& out_port) {
    out_scheme.clear();
    out_host_lower.clear();
    out_port = -1;
    while (!origin.empty() && (origin.front() == ' ' || origin.front() == '\t')) origin.remove_prefix(1);
    while (!origin.empty() && (origin.back() == ' ' || origin.back() == '\t' || origin.back() == '\r')) origin.remove_suffix(1);
    size_t sep = origin.find("://");
    if (sep == std::string_view::npos || sep == 0) return false;
    std::string_view sc = origin.substr(0, sep);
    for (char c : sc) out_scheme.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    if (out_scheme != "http" && out_scheme != "https") return false;
    std::string_view auth = origin.substr(sep + 3);
    if (!parse_host_port_strict(auth, out_host_lower, out_port)) return false;
    if (out_port < 0) out_port = (out_scheme == "https") ? 443 : 80;
    return true;
}

inline bool is_loopback_host(std::string_view host_lower) {
    return host_lower == "localhost" || host_lower == "127.0.0.1" || host_lower == "::1";
}

inline bool is_loopback_host_header(std::string_view host_hdr) {
    std::string h;
    int p = -1;
    return parse_host_port_strict(host_hdr, h, p) && is_loopback_host(h);
}

inline bool origin_matches_host_header(std::string_view origin, std::string_view host_hdr) {
    std::string os, oh, hh;
    int op = -1, hp = -1;
    if (!parse_origin_strict(origin, os, oh, op)) return false;
    if (!parse_host_port_strict(host_hdr, hh, hp)) return false;
    if (hp < 0) hp = (os == "https") ? 443 : 80;
    return oh == hh && op == hp;
}

inline bool is_loopback_connection(socket_t fd) {
    struct sockaddr_storage addr{};
    socklen_t len = sizeof(addr);
    if (::getpeername(fd, reinterpret_cast<struct sockaddr*>(&addr), &len) != 0) return false;
    if (addr.ss_family == AF_INET) {
        auto* sin = reinterpret_cast<struct sockaddr_in*>(&addr);
        uint32_t ip = ntohl(sin->sin_addr.s_addr);
        return (ip >> 24) == 127u;
    }
    if (addr.ss_family == AF_INET6) {
        auto* sin6 = reinterpret_cast<struct sockaddr_in6*>(&addr);
        const uint8_t* b = sin6->sin6_addr.s6_addr;
        // ::1
        bool is_v6_lo = true;
        for (int i = 0; i < 15; ++i) {
            if (b[i] != 0) { is_v6_lo = false; break; }
        }
        if (is_v6_lo && b[15] == 1) return true;
        // ::ffff:127.x.x.x (IPv4-mapped IPv6)
        bool is_v4_mapped = true;
        for (int i = 0; i < 10; ++i) {
            if (b[i] != 0) { is_v4_mapped = false; break; }
        }
        if (is_v4_mapped && b[10] == 0xff && b[11] == 0xff && b[12] == 127) return true;
    }
    return false;
}

// RFC 9112 section 3.2: reject duplicate Host or Origin headers.
// Handles both \r\n and bare \n line endings consistently.
inline std::string extract_http_header_ci(std::string_view hdrs, std::string_view name,
                                           bool reject_duplicates = false) {
    size_t pos = hdrs.find('\n');
    if (pos == std::string_view::npos) return "";
    pos += 1;
    std::string result;
    bool found = false;
    while (pos < hdrs.size()) {
        size_t eol = hdrs.find('\n', pos);
        std::string_view line = (eol == std::string_view::npos)
            ? hdrs.substr(pos)
            : hdrs.substr(pos, eol - pos);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        size_t colon = line.find(':');
        if (colon != std::string_view::npos) {
            std::string_view k = line.substr(0, colon);
            if (k.size() == name.size()) {
                bool eq = true;
                for (size_t i = 0; i < k.size(); ++i) {
                    if (std::tolower(static_cast<unsigned char>(k[i])) !=
                        std::tolower(static_cast<unsigned char>(name[i]))) {
                        eq = false;
                        break;
                    }
                }
                if (eq) {
                    if (found && reject_duplicates) return "";
                    std::string_view v = line.substr(colon + 1);
                    while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.remove_prefix(1);
                    while (!v.empty() && (v.back() == ' ' || v.back() == '\t')) v.remove_suffix(1);
                    if (!found) {
                        result = std::string(v);
                        found = true;
                    }
                    if (!reject_duplicates) return result;
                }
            }
        }
        if (eol == std::string_view::npos) break;
        pos = eol + 1;
    }
    return result;
}

// Validates access to mutating/control endpoints:
// - ALWAYS enforce Host/Origin validation for browser requests (anti-DNS-rebinding, anti-CSRF).
// - Loopback-only by default. Non-loopback requires BOTH api_key AND allow_remote_control.
inline bool is_control_request_safe(socket_t fd, std::string_view hdrs, bool has_api_key,
                                     std::string& err, bool allow_remote_control = false) {
    const std::string host_hdr = extract_http_header_ci(hdrs, "Host", true);
    const std::string origin_hdr = extract_http_header_ci(hdrs, "Origin", true);
    if (!host_hdr.empty() && !is_loopback_host_header(host_hdr) && !allow_remote_control) {
        err = "control plane rejected non-loopback Host header (DNS-rebinding protection)";
        return false;
    }
    if (!origin_hdr.empty()) {
        if (host_hdr.empty()) {
            err = "control plane rejected request with Origin but no Host header";
            return false;
        }
        if (!origin_matches_host_header(origin_hdr, host_hdr)) {
            err = "control plane rejected cross-origin request";
            return false;
        }
    }
    if (!is_loopback_connection(fd)) {
        if (!has_api_key) {
            err = "control plane requires --api-key for non-loopback clients";
            return false;
        }
        if (!allow_remote_control) {
            err = "control plane is loopback-only; use --allow-remote-control to enable remote access";
            return false;
        }
    }
    if (!is_loopback_connection(fd) && !is_loopback_host_header(host_hdr)) {
        if (!allow_remote_control) {
            err = "control plane rejected non-loopback Host header (DNS-rebinding protection)";
            return false;
        }
    }
    return true;
}

inline bool is_safe_vulkan_device_str(const std::string& s) {
    if (s.empty() || s.size() > 128) return false;
    if (s[0] == '-') return false;
    for (unsigned char c : s) {
        if (!(std::isalnum(c) || c == ',' || c == '.' || c == '_' || c == ':' || c == '-')) {
            return false;
        }
    }
    return true;
}

inline bool is_strictly_inside_dir(const std::filesystem::path& base, const std::filesystem::path& p) {
    std::error_code ec1, ec2;
    auto cb = std::filesystem::weakly_canonical(base, ec1);
    auto cp = std::filesystem::weakly_canonical(p, ec2);
    if (ec1 || ec2 || cb.empty() || cp.empty()) return false;
    auto bit = cb.begin(), pit = cp.begin();
    for (; bit != cb.end(); ++bit, ++pit) {
        if (pit == cp.end() || *bit != *pit) return false;
    }
    return true;
}

inline std::vector<std::string> split_comma_paths(const std::string& spec) {
    std::vector<std::string> out;
    std::set<std::string> seen;
    size_t start = 0;
    while (start <= spec.size()) {
        size_t comma = spec.find(',', start);
        std::string item = (comma == std::string::npos) ? spec.substr(start) : spec.substr(start, comma - start);
        while (!item.empty() && std::isspace(static_cast<unsigned char>(item.front()))) item.erase(item.begin());
        while (!item.empty() && std::isspace(static_cast<unsigned char>(item.back()))) item.pop_back();
        if (!item.empty()) {
            std::error_code ec;
            auto norm = std::filesystem::weakly_canonical(item, ec);
            std::string key = (!ec && !norm.empty()) ? norm.string() : item;
            if (seen.insert(key).second) out.push_back(key);
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

inline bool validate_ssd_cache_spec(const std::string& req_spec,
                                    const std::string& startup_spec,
                                    const std::vector<std::string>& models_dirs,
                                    std::string& out_validated_spec,
                                    std::string& err) {
    out_validated_spec.clear();
    if (req_spec.empty()) return true;
    auto entries = split_comma_paths(req_spec);
    if (entries.empty()) return true;

    std::vector<std::filesystem::path> startup_canon;
    for (const auto& s : split_comma_paths(startup_spec)) {
        startup_canon.emplace_back(s);
    }
    std::vector<std::filesystem::path> safe_ssd_roots;
    for (const auto& md : models_dirs) {
        std::error_code ec;
        auto cm = std::filesystem::weakly_canonical(md, ec);
        if (!ec && !cm.empty()) {
            auto candidate_root = cm / ".warpgrid-ssd-cache";
            // Guard against a symlinked <models_dir>/.warpgrid-ssd-cache pointing outside models_dir
            if (is_strictly_inside_dir(cm, candidate_root)) {
                auto canon_root = std::filesystem::weakly_canonical(candidate_root, ec);
                if (!ec && !canon_root.empty() && is_strictly_inside_dir(cm, canon_root)) {
                    safe_ssd_roots.push_back(canon_root);
                }
            }
        }
    }

    std::vector<std::string> validated;
    for (const auto& raw_entry : entries) {
        std::filesystem::path ep(raw_entry);
        for (const auto& part : ep) {
            if (part == "..") {
                err = "ssd_cache_dir must not contain '..'";
                return false;
            }
        }
        std::error_code ec;
        auto canon = std::filesystem::weakly_canonical(ep, ec);
        if (ec || canon.empty()) {
            err = "ssd_cache_dir entry could not be canonicalized";
            return false;
        }
        bool allowed = false;
        for (const auto& sc : startup_canon) {
            if (canon == sc) { allowed = true; break; }
        }
        if (!allowed) {
            for (const auto& sr : safe_ssd_roots) {
                if (is_strictly_inside_dir(sr, canon)) { allowed = true; break; }
            }
        }
        if (!allowed) {
            err = "ssd_cache_dir not allowed: must match startup --ssd-cache or reside inside <models_dir>/.warpgrid-ssd-cache";
            return false;
        }
        validated.push_back(canon.string());
    }
    for (size_t i = 0; i < validated.size(); ++i) {
        if (i > 0) out_validated_spec += ",";
        out_validated_spec += validated[i];
    }
    return true;
}

inline bool validate_model_path_in_roots(const std::string& raw_model_path,
                                         const std::vector<std::string>& models_dirs,
                                         const std::string& active_model_path,
                                         std::string& out_canonical,
                                         std::string& err) {
    out_canonical.clear();
    if (raw_model_path.empty()) {
        err = "missing model_path";
        return false;
    }
    if (raw_model_path.find("..") != std::string::npos) {
        err = "model_path must not contain '..'";
        return false;
    }
    std::error_code ec;
    auto canon = std::filesystem::weakly_canonical(raw_model_path, ec);
    if (ec || canon.empty() || !std::filesystem::exists(canon, ec)) {
        err = "model_path does not exist";
        return false;
    }
    bool allowed = false;
    if (!active_model_path.empty()) {
        std::error_code ec_a;
        auto ca = std::filesystem::weakly_canonical(active_model_path, ec_a);
        if (!ec_a && !ca.empty() && canon == ca) allowed = true;
    }
    if (!allowed) {
        for (const auto& root : models_dirs) {
            if (is_strictly_inside_dir(root, canon)) {
                allowed = true;
                break;
            }
        }
    }
    if (!allowed) {
        err = "model_path is outside allowed --models-dir roots";
        return false;
    }
    // Verify it is either a .gguf regular file or a confined safetensors directory
    if (std::filesystem::is_regular_file(canon, ec)) {
        if (canon.extension() != ".gguf") {
            err = "model file must have .gguf extension";
            return false;
        }
    } else if (std::filesystem::is_directory(canon, ec)) {
        auto cfg_path = canon / "config.json";
        if (!is_strictly_inside_dir(canon, cfg_path) || !std::filesystem::is_regular_file(cfg_path, ec)) {
            err = "model directory must contain a confined config.json";
            return false;
        }
        bool has_confined_weight = false;
        std::error_code ec_it;
        for (const auto& entry : std::filesystem::directory_iterator(canon, ec_it)) {
            if (ec_it) break;
            const auto& ep = entry.path();
            const std::string ext = ep.extension().string();
            const std::string fn = ep.filename().string();
            const bool is_model_asset =
                (ext == ".safetensors" || ext == ".json" || ext == ".model" || ext == ".tiktoken");
            if (is_model_asset && !is_strictly_inside_dir(canon, ep)) {
                err = "model directory contains an asset symlink escaping the model root";
                return false;
            }
            std::error_code ec_f;
            if (ext == ".safetensors" && entry.is_regular_file(ec_f) && !ec_f) {
                has_confined_weight = true;
            }
        }
        if (!has_confined_weight) {
            err = "model directory must contain at least one confined .safetensors weight file";
            return false;
        }
    } else {
        err = "model_path must be a .gguf file or safetensors directory";
        return false;
    }
    out_canonical = canon.string();
    return true;
}

// ============================================================================
// Multi-root Local Model Scanner (SafeTensors + multi-shard GGUF, depth <= 3)
// ============================================================================

inline std::pair<int, int> parse_gguf_shard(const std::string& filename) {
    if (filename.size() < 20) return {0, 0};
    if (filename.substr(filename.size() - 5) != ".gguf") return {0, 0};
    size_t of_pos = filename.rfind("-of-");
    if (of_pos == std::string::npos || of_pos < 6) return {0, 0};
    if (of_pos + 14 != filename.size()) return {0, 0};
    size_t shard_dash = of_pos - 6;
    if (filename[shard_dash] != '-') return {0, 0};
    for (int i = 1; i <= 5; ++i) {
        if (!std::isdigit(static_cast<unsigned char>(filename[shard_dash + i]))) return {0, 0};
    }
    for (int i = 0; i < 5; ++i) {
        if (!std::isdigit(static_cast<unsigned char>(filename[of_pos + 4 + i]))) return {0, 0};
    }
    try {
        int si = std::stoi(filename.substr(shard_dash + 1, 5));
        int ts = std::stoi(filename.substr(of_pos + 4, 5));
        if (si >= 1 && ts >= 1 && si <= ts) return {si, ts};
    } catch (...) {}
    return {0, 0};
}

inline std::string guess_model_family(const std::string& path_str, const std::string& format,
                                      const std::string& config_content = "") {
    std::string s = auto_opt::detail::to_lower_ascii(path_str);
    if (!config_content.empty()) {
        try {
            auto j = json::parse(config_content);
            std::string mt;
            if (j.contains("model_type") && j["model_type"].is_string()) {
                mt = auto_opt::detail::to_lower_ascii(j["model_type"].as_str());
            }
            if (mt.find("qwen4") != std::string::npos || mt.find("qwen3_5") != std::string::npos ||
                mt.find("qwen3_next") != std::string::npos || mt.find("qwen") != std::string::npos) return "Qwen4";
            if (mt.find("deepseek") != std::string::npos) return "DeepSeek-V4.1";
            if (mt.find("ergo") != std::string::npos) return "Ergo";
            if (mt.find("inkling") != std::string::npos) return "Inkling";
            if (mt.find("llama") != std::string::npos) return "Llama";
            if (mt.find("gemma") != std::string::npos) return "Gemma";
            if (mt.find("mistral") != std::string::npos) return "Mistral";
        } catch (...) {}
    }
    if (s.find("qwen4") != std::string::npos || s.find("qwen") != std::string::npos) return "Qwen4";
    if (s.find("deepseek") != std::string::npos) return "DeepSeek-V4.1";
    if (s.find("ergo") != std::string::npos) return "Ergo";
    if (s.find("inkling") != std::string::npos) return "Inkling";
    if (s.find("llama") != std::string::npos) return "Llama";
    if (s.find("gemma") != std::string::npos) return "Gemma";
    if (s.find("mistral") != std::string::npos) return "Mistral";
    return format == "gguf" ? "GGUF" : "SafeTensors";
}

inline std::string guess_quant_hint(const std::string& name, const std::string& dir_path) {
    if (!dir_path.empty()) {
        std::ifstream qf(std::filesystem::path(dir_path) / "warpgrid_quant.json");
        if (qf) {
            std::ostringstream ss;
            ss << qf.rdbuf();
            try {
                auto j = json::parse(ss.str());
                if (j.contains("method") && j["method"].is_string()) return j["method"].as_str();
                if (j.contains("quant_type") && j["quant_type"].is_string()) return j["quant_type"].as_str();
            } catch (...) {}
        }
    }
    const std::string up = [&]() {
        std::string r = name;
        for (char& c : r) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        return r;
    }();
    static const char* kHints[] = {
        "UD-Q3_K_XL", "UD-Q4_K_XL", "IQ3_S", "IQ4_XS", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0",
        "Q3_K_M", "Q3_K_S", "Q2_K", "EXL3", "NVFP4", "FP8", "BF16", "Q3", "Q4"
    };
    for (const char* h : kHints) {
        if (up.find(h) != std::string::npos) return h;
    }
    return "";
}

inline std::vector<LocalModelEntry> scan_local_models(const std::vector<std::string>& models_dirs,
                                                      const std::string& active_model_path) {
    std::vector<LocalModelEntry> results;
    std::set<std::string> seen_paths;

    std::error_code ec_act;
    std::filesystem::path canon_active;
    if (!active_model_path.empty()) {
        canon_active = std::filesystem::weakly_canonical(active_model_path, ec_act);
    }

    std::map<std::string, size_t> primary_shard_idx;
    std::map<std::string, uint64_t> pending_shard_bytes;

    auto process_gguf = [&](const std::filesystem::path& file_path, uint64_t fsz) {
        std::string fname = file_path.filename().string();
        std::string low = auto_opt::detail::to_lower_ascii(fname);
        // Skip vision projector sidecars (mmproj-*.gguf) as standalone runnable models
        if (low.rfind("mmproj", 0) == 0 || low.find("-mmproj") != std::string::npos) return;

        auto [si, ts] = parse_gguf_shard(fname);
        if (si > 1) {
            std::string prefix = (file_path.parent_path() / fname.substr(0, fname.rfind("-of-") - 6)).string();
            auto it = primary_shard_idx.find(prefix);
            if (it != primary_shard_idx.end()) results[it->second].size_bytes += fsz;
            else pending_shard_bytes[prefix] += fsz;
            return;
        }

        std::error_code ec;
        auto canon = std::filesystem::weakly_canonical(file_path, ec);
        std::string key = (!ec && !canon.empty()) ? canon.string() : file_path.string();
        if (!seen_paths.insert(key).second) return;

        LocalModelEntry m;
        m.name = (si == 1)
            ? fname.substr(0, fname.rfind("-of-") - 6) + " (" + std::to_string(ts) + " shards)"
            : fname;
        m.path = key;
        m.format = "gguf";
        m.size_bytes = fsz;
        m.family_guess = guess_model_family(key, "gguf");
        m.quant_hint = guess_quant_hint(fname, "");
        if (!canon_active.empty() && !ec && canon == canon_active) m.active = true;

        if (si == 1) {
            std::string prefix = (file_path.parent_path() / fname.substr(0, fname.rfind("-of-") - 6)).string();
            auto pit = pending_shard_bytes.find(prefix);
            if (pit != pending_shard_bytes.end()) {
                m.size_bytes += pit->second;
                pending_shard_bytes.erase(pit);
            }
            primary_shard_idx[prefix] = results.size();
        }
        results.push_back(std::move(m));
    };

    auto try_safetensors_dir = [&](const std::filesystem::path& base, const std::filesystem::path& dir_path) -> bool {
        if (!is_strictly_inside_dir(base, dir_path)) return false;
        std::filesystem::path cfg_file = dir_path / "config.json";
        if (!is_strictly_inside_dir(base, cfg_file)) return false;
        std::error_code ec;
        if (!std::filesystem::is_regular_file(cfg_file, ec) || ec) return false;

        uint64_t total_bytes = 0;
        bool has_st = false;
        std::error_code ec_it;
        for (const auto& item : std::filesystem::directory_iterator(dir_path, ec_it)) {
            if (ec_it) break;
            std::error_code ec_f;
            if (!is_strictly_inside_dir(base, item.path())) continue;
            if (item.is_regular_file(ec_f) && !ec_f && item.path().extension() == ".safetensors") {
                has_st = true;
                std::error_code ec_sz;
                total_bytes += item.file_size(ec_sz);
            }
        }
        if (!has_st) return false;

        std::string cfg_text;
        std::ifstream f(cfg_file, std::ios::binary);
        if (f) {
            std::ostringstream ss;
            ss << f.rdbuf();
            cfg_text = ss.str();
        }
        if (cfg_text.find("DFlash2DraftModel") != std::string::npos ||
            cfg_text.find("DFlashDraftModel") != std::string::npos ||
            cfg_text.find("\"dflash_config\"") != std::string::npos) {
            return false;
        }

        auto canon = std::filesystem::weakly_canonical(dir_path, ec);
        std::string key = (!ec && !canon.empty()) ? canon.string() : dir_path.string();
        if (!seen_paths.insert(key).second) return true;

        LocalModelEntry e;
        e.name = dir_path.filename().string();
        e.path = key;
        e.format = "safetensors";
        e.size_bytes = total_bytes;
        e.family_guess = guess_model_family(key, "safetensors", cfg_text);
        e.quant_hint = guess_quant_hint(e.name, key);
        e.has_vision = (cfg_text.find("\"vision_config\"") != std::string::npos);
        if (!canon_active.empty() && !ec && canon == canon_active) e.active = true;
        results.push_back(std::move(e));
        return true;
    };

    auto scan_recursive = [&](auto&& self, const std::filesystem::path& base,
                              const std::filesystem::path& cur, int depth) -> void {
        if (depth > 3) return;
        if (try_safetensors_dir(base, cur)) return;
        std::error_code ec_it;
        for (const auto& entry : std::filesystem::directory_iterator(cur, ec_it)) {
            if (ec_it) break;
            const auto& p = entry.path();
            const std::string fn = p.filename().string();
            if (!fn.empty() && fn[0] == '.') continue; // skip .cache, .warpgrid-ssd-cache, etc.
            if (!is_strictly_inside_dir(base, p)) continue;
            std::error_code ec_t;
            if (entry.is_directory(ec_t) && !ec_t) {
                self(self, base, p, depth + 1);
            } else if (entry.is_regular_file(ec_t) && !ec_t && p.extension() == ".gguf") {
                std::error_code ec_sz;
                process_gguf(p, entry.file_size(ec_sz));
            }
        }
    };

    for (const auto& root_str : models_dirs) {
        std::error_code ec;
        auto base = std::filesystem::weakly_canonical(root_str, ec);
        if (ec || !std::filesystem::is_directory(base, ec)) continue;
        scan_recursive(scan_recursive, base, base, 0);
    }

    // Ensure active model always appears in selector even if launched outside models_dirs
    if (!canon_active.empty() && seen_paths.find(canon_active.string()) == seen_paths.end()) {
        std::error_code ec;
        if (std::filesystem::is_directory(canon_active, ec)) {
            try_safetensors_dir(canon_active, canon_active);
        } else if (std::filesystem::is_regular_file(canon_active, ec) && canon_active.extension() == ".gguf") {
            process_gguf(canon_active, std::filesystem::file_size(canon_active, ec));
        }
    }

    std::sort(results.begin(), results.end(), [](const LocalModelEntry& a, const LocalModelEntry& b) {
        if (a.active != b.active) return a.active > b.active;
        return a.name < b.name;
    });
    return results;
}

// Map compound probe_cpu_isa() output to the parse_control_request_json allowlist.
inline std::string normalize_cpu_isa_for_control(const std::string& probed) {
    if (probed.empty() || probed == "auto" || probed == "scalar") return probed;
    if (probed.find("sme2") != std::string::npos) return "sme2";
    if (probed.find("sve2") != std::string::npos) return "sve2";
    if (probed.find("i8mm") != std::string::npos) return "i8mm";
    if (probed.find("dotprod") != std::string::npos || probed.find("sdot") != std::string::npos) return "sdot";
    if (probed.find("avx512") != std::string::npos) return "avx512";
    if (probed == "vnni") return "vnni";
    if (probed.find("avx2") != std::string::npos) return "avx2";
    if (probed.find("rvv") != std::string::npos) return "rvv";
    return "auto";
}

// ============================================================================
// Recommendation Engine (Powered by official ink::auto_opt, zero silent lossy)
// ============================================================================

struct ControlRecommendation {
    auto_opt::HardwareProfile hw;
    auto_opt::ModelProfile model;
    auto_opt::AutoResolution resolution;
    ControlConfig recommended;
};

inline ControlRecommendation compute_control_recommendation(const std::string& model_path,
                                                            const std::string& ssd_probe_dir = "") {
    ControlRecommendation out;
    out.hw = auto_opt::probe_hardware(ssd_probe_dir.empty() ? model_path : ssd_probe_dir);
    out.model = auto_opt::probe_model(model_path, ssd_probe_dir);
    auto_opt::AutoConfig base_cfg;
    out.resolution = auto_opt::resolve_policy(out.hw, out.model, 0ULL, base_cfg);

    const auto& ac = out.resolution.config;
    ControlConfig& rc = out.recommended;
    rc.mode = "auto";
    rc.max_seq_len = ac.max_seq_len;
    rc.max_slots = ac.max_slots;
    rc.max_chunk = ac.max_chunk;
    rc.low_mem = ac.low_mem;
    rc.disable_vision = ac.disable_vision;
    rc.ssd_cache_dir = ac.ssd_cache_dir;
    rc.ssd_cache_gb = ac.ssd_cache_gb;
    rc.draft_k = ac.draft_k;
    rc.router_top_p = ac.router_top_p;
    rc.router_min_k = ac.router_min_k;
    rc.cpu_threads = out.hw.cpu_threads;
    rc.cpu_pin = true;
    rc.cpu_isa = normalize_cpu_isa_for_control(out.hw.cpu_isa);

    // Never silently force lossy KV quantization in Automatic mode for Qwen4/CUDA;
    // mirror official auto_opt decisions transparently.
    if (out.model.arch == auto_opt::ModelArch::Qwen4) {
        rc.kv_dtype = "bf16";
        rc.hicache_ram_gb = -1.0; // SPEC-23 auto Tier-2 Host RAM on <=16.5 GiB discrete GPUs
        rc.prefill_mode = "exact";
        rc.tc_dtype = "bf16";
        rc.moe_tc_dtype = "fp16";
        rc.moe_tc_thresh = 8;
        rc.head_screen = ac.low_mem ? "offload" : "off";
    } else if (ac.kv_int4) {
        rc.kv_dtype = "q4";
    } else if (ac.kv_q8) {
        rc.kv_dtype = "q8";
    } else {
        rc.kv_dtype = "f16";
    }
    return out;
}

// ============================================================================
// Safe Launch Argv Builder & Cross-Platform Relaunch (NO shell interpolation!)
// ============================================================================

inline std::string quote_win32_arg_utf8(const std::string& arg) {
    if (!arg.empty() && arg.find_first_of(" \t\n\v\"") == std::string::npos) return arg;
    std::string out = "\"";
    for (auto it = arg.begin(); ; ++it) {
        size_t backslashes = 0;
        while (it != arg.end() && *it == '\\') { ++it; ++backslashes; }
        if (it == arg.end()) {
            out.append(backslashes * 2, '\\');
            break;
        } else if (*it == '"') {
            out.append(backslashes * 2 + 1, '\\');
            out.push_back('"');
        } else {
            out.append(backslashes, '\\');
            out.push_back(*it);
        }
    }
    out.push_back('"');
    return out;
}

// Single canonical policy turning a validated request into the exact launch config
// used identically by both POST /api/control/preview and POST /api/control/launch.
inline ControlConfig resolve_effective_launch_config(const ControlConfig& req_cfg,
                                                     const std::string& validated_ssd_dir) {
    if (req_cfg.mode == "expert") {
        ControlConfig out = req_cfg;
        out.mode = "expert";
        out.ssd_cache_dir = validated_ssd_dir;
        return out;
    }
    ControlConfig out{};
    out.mode = "auto";
    out.ssd_cache_dir = validated_ssd_dir;
    out.ssd_cache_gb = req_cfg.ssd_cache_gb;
    out.use_vulkan = req_cfg.use_vulkan;
    out.vulkan_device = req_cfg.vulkan_device;
    out.vulkan_devices = req_cfg.vulkan_devices;
    return out;
}

inline std::vector<std::string> build_launch_argv(const std::string& exe_path,
                                                  const std::string& validated_model_path,
                                                  const ControlConfig& cfg,
                                                  int port,
                                                  bool dashboard_enabled,
                                                  const std::vector<std::string>& models_dirs,
                                                  const ControlLaunchPreserveOpts& preserve = {}) {
    std::vector<std::string> argv;
    argv.push_back(exe_path.empty() ? "./warpgrid" : exe_path);
    argv.push_back("--model");
    argv.push_back(validated_model_path);
    argv.push_back("--port");
    argv.push_back(std::to_string(std::clamp(port, 1, 65535)));

    if (dashboard_enabled) argv.push_back("--dashboard");
    if (!preserve.dashboard_cors_origin.empty()) {
        argv.push_back("--dashboard-cors-origin");
        argv.push_back(preserve.dashboard_cors_origin);
    }
    if (!models_dirs.empty()) {
        std::string joined;
        for (size_t i = 0; i < models_dirs.size(); ++i) {
            if (i > 0) joined += ",";
            joined += models_dirs[i];
        }
        argv.push_back("--models-dir");
        argv.push_back(joined);
    }

    const bool is_expert = (cfg.mode == "expert");
    argv.push_back("--control-mode");
    argv.push_back(is_expert ? "expert" : "auto");

    if (!is_expert) {
        // Automatic mode delegates optimization directly to official --auto-optimize!
        argv.push_back("--auto");
    }

    // Explicit parameters (in Auto mode, only emit user overrides that differ from neutral defaults;
    // in Expert mode, emit every configured knob explicitly!)
    if (cfg.max_seq_len > 0) {
        argv.push_back("--max-seq-len");
        argv.push_back(std::to_string(std::clamp(cfg.max_seq_len, 512, 1048576)));
    }
    if (cfg.max_slots > 0) {
        argv.push_back("--max-slots");
        argv.push_back(std::to_string(std::clamp(cfg.max_slots, 1, 64)));
    }
    if (cfg.max_chunk > 0) {
        argv.push_back("--max-chunk");
        argv.push_back(std::to_string(std::clamp(cfg.max_chunk, 128, 16384)));
    }

    if (cfg.kv_dtype == "fp8" || cfg.kv_dtype == "bf16") {
        if (is_expert || cfg.kv_dtype == "fp8") {
            argv.push_back("--kv-dtype");
            argv.push_back(cfg.kv_dtype);
        }
    } else if (cfg.kv_dtype == "q8") {
        argv.push_back("--kv-q8");
    } else if (cfg.kv_dtype == "q4") {
        argv.push_back("--kv-int4");
    }

    if (std::isfinite(cfg.hicache_ram_gb) && cfg.hicache_ram_gb >= 0.0) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.2f", std::clamp(cfg.hicache_ram_gb, 0.0, 4096.0));
        argv.push_back("--hicache-ram-gb");
        argv.push_back(buf);
    }
    if (!cfg.ssd_cache_dir.empty()) {
        argv.push_back("--ssd-cache");
        argv.push_back(cfg.ssd_cache_dir);
        if (std::isfinite(cfg.ssd_cache_gb) && cfg.ssd_cache_gb > 0.0) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%.2f", std::clamp(cfg.ssd_cache_gb, 0.1, 65536.0));
            argv.push_back("--ssd-cache-gb");
            argv.push_back(buf);
        }
    }
    if (std::isfinite(cfg.vram_budget_gb) && cfg.vram_budget_gb > 0.0) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.2f", std::clamp(cfg.vram_budget_gb, 0.1, 1024.0));
        argv.push_back("--vram-budget");
        argv.push_back(buf);
    }
    if (std::isfinite(cfg.ram_budget_gb) && cfg.ram_budget_gb > 0.0) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.2f", std::clamp(cfg.ram_budget_gb, 0.1, 4096.0));
        argv.push_back("--ram-budget");
        argv.push_back(buf);
    }
    if (cfg.low_mem) argv.push_back("--low-mem");
    if (cfg.disable_vision) argv.push_back("--no-vision");

    // Compute, kernels & speculative acceleration
    if (cfg.prefill_mode == "fast" || cfg.prefill_mode == "turbo" || (is_expert && cfg.prefill_mode == "exact")) {
        argv.push_back("--prefill-mode");
        argv.push_back(cfg.prefill_mode);
    }
    if (is_expert || cfg.tc_dtype != "bf16") {
        if (cfg.tc_dtype == "bf16" || cfg.tc_dtype == "fp16" || cfg.tc_dtype == "tf32" || cfg.tc_dtype == "off") {
            argv.push_back("--tc-dtype");
            argv.push_back(cfg.tc_dtype);
        }
    }
    if (is_expert || cfg.moe_tc_dtype != "fp16") {
        if (cfg.moe_tc_dtype == "fp16" || cfg.moe_tc_dtype == "bf16" || cfg.moe_tc_dtype == "off") {
            argv.push_back("--moe-tc-dtype");
            argv.push_back(cfg.moe_tc_dtype);
        }
    }
    if (is_expert || cfg.moe_tc_thresh != 8) {
        argv.push_back("--moe-tc-thresh");
        argv.push_back(std::to_string(std::clamp(cfg.moe_tc_thresh, 1, 65536)));
    }
    if (cfg.head_screen == "on") {
        argv.push_back("--head-screen");
    } else if (cfg.head_screen == "offload") {
        argv.push_back("--head-screen-offload");
    }
    if ((cfg.head_screen == "on" || cfg.head_screen == "offload") &&
        (cfg.head_screen_bits == 6 || cfg.head_screen_bits == 8)) {
        argv.push_back("--head-screen-bits");
        argv.push_back(std::to_string(cfg.head_screen_bits));
    }
    if (cfg.hybrid_cpu_miss) argv.push_back("--hybrid-cpu-miss");
    if (cfg.fast_fp8) argv.push_back("--fast-fp8");
    if (cfg.spec_ngram) argv.push_back("--spec-ngram");
    if (cfg.draft_k > 0) {
        argv.push_back("--draft-k");
        argv.push_back(std::to_string(std::clamp(cfg.draft_k, 1, 16)));
    }
    if (std::isfinite(cfg.router_top_p) && cfg.router_top_p > 0.0f && cfg.router_top_p < 0.9999f) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.4f", std::clamp(cfg.router_top_p, 0.01f, 1.0f));
        argv.push_back("--router-top-p");
        argv.push_back(buf);
    }
    if (cfg.router_min_k > 0) {
        argv.push_back("--router-min-k");
        argv.push_back(std::to_string(std::clamp(cfg.router_min_k, 0, 64)));
    }

    // CPU & Vulkan
    if (cfg.cpu_threads > 0 && is_expert) {
        argv.push_back("--cpu-threads");
        argv.push_back(std::to_string(std::clamp(cfg.cpu_threads, 1, 512)));
    }
    if (cfg.decode_threads > 0 && is_expert) {
        argv.push_back("--decode-threads");
        argv.push_back(std::to_string(std::clamp(cfg.decode_threads, 1, 512)));
    }
    if (is_expert) {
        argv.push_back(cfg.cpu_pin ? "--cpu-pin" : "--no-cpu-pin");
    }
    if (!cfg.cpu_isa.empty() && cfg.cpu_isa != "auto" && is_expert) {
        argv.push_back("--cpu-isa");
        argv.push_back(cfg.cpu_isa);
    }
    if (cfg.use_vulkan) {
        argv.push_back("--vulkan");
        if (!cfg.vulkan_device.empty()) {
            argv.push_back("--vulkan-device");
            argv.push_back(cfg.vulkan_device);
        }
        if (!cfg.vulkan_devices.empty()) {
            argv.push_back("--vulkan-devices");
            argv.push_back(cfg.vulkan_devices);
        }
    }
    if (cfg.prewarm_mmap) argv.push_back("--prewarm-mmap");

    // Sampling, reasoning & loop safety
    if (std::isfinite(cfg.default_temp) && cfg.default_temp >= 0.0f) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.2f", std::clamp(cfg.default_temp, 0.0f, 5.0f));
        argv.push_back("--default-temp");
        argv.push_back(buf);
    }
    if (std::isfinite(cfg.default_top_p) && cfg.default_top_p > 0.0f) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.2f", std::clamp(cfg.default_top_p, 0.01f, 1.0f));
        argv.push_back("--default-top-p");
        argv.push_back(buf);
    }
    if (is_expert || cfg.default_top_k > 0) {
        argv.push_back("--default-top-k");
        argv.push_back(std::to_string(std::clamp(cfg.default_top_k, 0, 1000)));
    }
    if (std::isfinite(cfg.default_min_p) && cfg.default_min_p > 0.0f) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.4f", std::clamp(cfg.default_min_p, 0.0f, 1.0f));
        argv.push_back("--default-min-p");
        argv.push_back(buf);
    }
    if (std::isfinite(cfg.dry_multiplier) && cfg.dry_multiplier > 0.0f) {
        char buf[32];
        argv.push_back("--dry-multiplier");
        std::snprintf(buf, sizeof(buf), "%.4f", std::clamp(cfg.dry_multiplier, 0.0f, 100.0f));
        argv.push_back(buf);
        argv.push_back("--dry-base");
        std::snprintf(buf, sizeof(buf), "%.4f", std::clamp(cfg.dry_base, 1.0f, 10.0f));
        argv.push_back(buf);
        argv.push_back("--dry-allowed-length");
        argv.push_back(std::to_string(std::clamp(cfg.dry_allowed_length, 1, 64)));
        argv.push_back("--dry-penalty-last-n");
        argv.push_back(std::to_string(std::clamp(cfg.dry_penalty_last_n, 0, 8192)));
    }
    if (cfg.default_thinking_budget > 0) {
        argv.push_back("--default-thinking-budget");
        argv.push_back(std::to_string(std::clamp(cfg.default_thinking_budget, 0, 1048576)));
    }
    if (cfg.reserve_answer_tokens > 0) {
        argv.push_back("--reserve-answer-tokens");
        argv.push_back(std::to_string(std::clamp(cfg.reserve_answer_tokens, 0, 65536)));
    }
    if (!cfg.loop_stop) argv.push_back("--no-loop-stop");
    if (cfg.loop_action == "compact-hint" || cfg.loop_action == "context-error") {
        argv.push_back("--loop-action");
        argv.push_back(cfg.loop_action);
    }
    if (cfg.loop_nudge) argv.push_back("--loop-nudge");
    if (cfg.loop_tool_threshold != 3 && cfg.loop_tool_threshold >= 2) {
        argv.push_back("--loop-tool-threshold");
        argv.push_back(std::to_string(std::clamp(cfg.loop_tool_threshold, 2, 64)));
    }

    // Preserved startup-only flags (never includes --api-key!)
    if (!preserve.served_name.empty()) {
        argv.push_back("--served-model-name");
        argv.push_back(preserve.served_name);
    }
    if (!preserve.otlp_endpoint.empty()) {
        argv.push_back("--otlp-endpoint");
        argv.push_back(preserve.otlp_endpoint);
    }
    if (preserve.verbose) argv.push_back("--verbose");
    if (preserve.tp_force) argv.push_back("--tp-force");
    if (!preserve.dflash2_dir.empty()) {
        argv.push_back("--dflash2");
        argv.push_back(preserve.dflash2_dir);
    }
    if (!preserve.dspark_path.empty()) {
        argv.push_back("--dspark");
        argv.push_back(preserve.dspark_path);
    }
    if (!preserve.draft_model_path.empty()) {
        argv.push_back("--draft-model");
        argv.push_back(preserve.draft_model_path);
    }
    if (!preserve.engram_path.empty()) {
        argv.push_back("--engram");
        argv.push_back(preserve.engram_path);
    }
    if (!preserve.rank_cache_dir.empty()) {
        argv.push_back("--rank-cache");
        argv.push_back(preserve.rank_cache_dir);
    }
    if (preserve.cold_moe_pct > 0) {
        argv.push_back("--cold-moe-pct");
        argv.push_back(std::to_string(std::clamp(preserve.cold_moe_pct, 0, 50)));
        if (!preserve.moe_nvme_dir.empty()) {
            argv.push_back("--moe-nvme-dir");
            argv.push_back(preserve.moe_nvme_dir);
        }
    }
    if (preserve.kv_budget_gb > 0.0) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.2f", std::clamp(preserve.kv_budget_gb, 0.1, 4096.0));
        argv.push_back("--kv-budget-gb");
        argv.push_back(buf);
    }
    if (preserve.rank_cache_max_gb > 0.0) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.2f", std::clamp(preserve.rank_cache_max_gb, 0.1, 4096.0));
        argv.push_back("--rank-cache-max-gb");
        argv.push_back(buf);
    }
    if (preserve.moe_nvme_max_gb > 0.0) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.2f", std::clamp(preserve.moe_nvme_max_gb, 0.1, 65536.0));
        argv.push_back("--moe-nvme-max-gb");
        argv.push_back(buf);
    }
    if (!preserve.plugin_path.empty()) {
        argv.push_back("--plugin");
        argv.push_back(preserve.plugin_path);
        if (!preserve.plugin_config.empty()) {
            argv.push_back("--plugin-config");
            argv.push_back(preserve.plugin_config);
        }
    }
    if (!preserve.bind_host.empty() && preserve.bind_host != "127.0.0.1") {
        argv.push_back("--host");
        argv.push_back(preserve.bind_host);
    }
    if (!preserve.api_key_file.empty()) {
        argv.push_back("--api-key-file");
        argv.push_back(preserve.api_key_file);
    }
    return argv;
}

inline std::string format_argv_preview(const std::vector<std::string>& argv) {
    std::string out;
    for (size_t i = 0; i < argv.size(); ++i) {
        if (i > 0) out += " ";
        out += auto_opt::detail::shell_quote_if_needed(argv[i]);
    }
    return out;
}

inline std::string resolve_self_exe(const char* argv0) {
#ifdef _WIN32
    char buf[MAX_PATH];
    DWORD len = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    if (len > 0 && len < MAX_PATH) return std::string(buf, len);
#elif defined(__APPLE__)
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    if (sz > 0) {
        std::string buf(sz, '\0');
        if (_NSGetExecutablePath(buf.data(), &sz) == 0) {
            std::error_code ec;
            auto c = std::filesystem::weakly_canonical(buf.c_str(), ec);
            return (!ec && !c.empty()) ? c.string() : std::string(buf.c_str());
        }
    }
#elif defined(__linux__)
    std::error_code ec;
    auto c = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (!ec && !c.empty()) return c.string();
#endif
    if (argv0 && argv0[0]) {
        std::error_code ec;
        auto c = std::filesystem::weakly_canonical(argv0, ec);
        return (!ec && !c.empty()) ? c.string() : std::string(argv0);
    }
    return "./warpgrid";
}

inline int exec_relaunch(const std::vector<std::string>& argv, const std::string& api_key) {
    if (argv.empty()) return 1;
#ifdef _WIN32
    if (!api_key.empty()) {
        SetEnvironmentVariableA("WARPGRID_API_KEY", api_key.c_str());
    }
    std::string cmdline;
    for (size_t i = 0; i < argv.size(); ++i) {
        if (i > 0) cmdline += " ";
        cmdline += quote_win32_arg_utf8(argv[i]);
    }
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    std::vector<char> mutable_cmd(cmdline.begin(), cmdline.end());
    mutable_cmd.push_back('\0');
    // On Windows, CreateProcessA spawns a new process with a different PID.
    // The calling process should exit after this returns; the new process takes over the port.
    if (!CreateProcessA(argv[0].c_str(), mutable_cmd.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) {
        fprintf(stderr, "[warpgrid-control] CreateProcessA failed (%lu)\n", (unsigned long)GetLastError());
        return 1;
    }
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    return 0;
#else
    if (!api_key.empty()) {
        ::setenv("WARPGRID_API_KEY", api_key.c_str(), 1);
    }
    std::vector<char*> c_argv;
    c_argv.reserve(argv.size() + 1);
    for (const auto& s : argv) c_argv.push_back(const_cast<char*>(s.c_str()));
    c_argv.push_back(nullptr);
    fprintf(stderr, "[warpgrid-control] Relaunching: %s\n", format_argv_preview(argv).c_str());
    fflush(stderr);
    ::execv(argv[0].c_str(), c_argv.data());
    perror("[warpgrid-control] execv failed");
    return 1;
#endif
}

// ============================================================================
// JSON Serialization & Strict Request Parsing
// ============================================================================

inline std::string local_models_to_json(const std::vector<std::string>& models_dirs,
                                        const std::vector<LocalModelEntry>& models) {
    std::string out = "{\"models_dirs\":[";
    for (size_t i = 0; i < models_dirs.size(); ++i) {
        if (i > 0) out += ",";
        out += json::escape_str(models_dirs[i]);
    }
    out += "],\"models\":[";
    for (size_t i = 0; i < models.size(); ++i) {
        if (i > 0) out += ",";
        const auto& m = models[i];
        out += "{\"name\":" + json::escape_str(m.name) +
               ",\"path\":" + json::escape_str(m.path) +
               ",\"format\":" + json::escape_str(m.format) +
               ",\"size_bytes\":" + std::to_string(m.size_bytes) +
               ",\"family_guess\":" + json::escape_str(m.family_guess) +
               ",\"quant_hint\":" + json::escape_str(m.quant_hint) +
               ",\"has_vision\":" + (m.has_vision ? "true" : "false") +
               ",\"active\":" + (m.active ? "true" : "false") + "}";
    }
    out += "]}";
    return out;
}

inline std::string control_config_fields_json(const ControlConfig& c) {
    auto fmt_d = [](double v) {
        if (!std::isfinite(v)) return std::string("0");
        char b[32];
        std::snprintf(b, sizeof(b), "%.4g", v);
        return std::string(b);
    };
    std::string out;
    out += "\"mode\":" + json::escape_str(c.mode);
    out += ",\"max_seq_len\":" + std::to_string(c.max_seq_len);
    out += ",\"max_slots\":" + std::to_string(c.max_slots);
    out += ",\"max_chunk\":" + std::to_string(c.max_chunk);
    out += ",\"kv_dtype\":" + json::escape_str(c.kv_dtype);
    out += ",\"hicache_ram_gb\":" + fmt_d(c.hicache_ram_gb);
    out += ",\"ssd_cache_dir\":" + json::escape_str(c.ssd_cache_dir);
    out += ",\"ssd_cache_gb\":" + fmt_d(c.ssd_cache_gb);
    out += ",\"vram_budget_gb\":" + fmt_d(c.vram_budget_gb);
    out += ",\"ram_budget_gb\":" + fmt_d(c.ram_budget_gb);
    out += ",\"low_mem\":" + std::string(c.low_mem ? "true" : "false");
    out += ",\"disable_vision\":" + std::string(c.disable_vision ? "true" : "false");
    out += ",\"prefill_mode\":" + json::escape_str(c.prefill_mode);
    out += ",\"tc_dtype\":" + json::escape_str(c.tc_dtype);
    out += ",\"moe_tc_dtype\":" + json::escape_str(c.moe_tc_dtype);
    out += ",\"moe_tc_thresh\":" + std::to_string(c.moe_tc_thresh);
    out += ",\"head_screen\":" + json::escape_str(c.head_screen);
    out += ",\"head_screen_bits\":" + std::to_string(c.head_screen_bits);
    out += ",\"hybrid_cpu_miss\":" + std::string(c.hybrid_cpu_miss ? "true" : "false");
    out += ",\"fast_fp8\":" + std::string(c.fast_fp8 ? "true" : "false");
    out += ",\"spec_ngram\":" + std::string(c.spec_ngram ? "true" : "false");
    out += ",\"draft_k\":" + std::to_string(c.draft_k);
    out += ",\"router_top_p\":" + fmt_d(c.router_top_p);
    out += ",\"router_min_k\":" + std::to_string(c.router_min_k);
    out += ",\"cpu_threads\":" + std::to_string(c.cpu_threads);
    out += ",\"decode_threads\":" + std::to_string(c.decode_threads);
    out += ",\"cpu_pin\":" + std::string(c.cpu_pin ? "true" : "false");
    out += ",\"cpu_isa\":" + json::escape_str(c.cpu_isa);
    out += ",\"use_vulkan\":" + std::string(c.use_vulkan ? "true" : "false");
    out += ",\"vulkan_device\":" + json::escape_str(c.vulkan_device);
    out += ",\"vulkan_devices\":" + json::escape_str(c.vulkan_devices);
    out += ",\"prewarm_mmap\":" + std::string(c.prewarm_mmap ? "true" : "false");
    out += ",\"default_temp\":" + fmt_d(c.default_temp);
    out += ",\"default_top_p\":" + fmt_d(c.default_top_p);
    out += ",\"default_top_k\":" + std::to_string(c.default_top_k);
    out += ",\"default_min_p\":" + fmt_d(c.default_min_p);
    out += ",\"dry_multiplier\":" + fmt_d(c.dry_multiplier);
    out += ",\"dry_base\":" + fmt_d(c.dry_base);
    out += ",\"dry_allowed_length\":" + std::to_string(c.dry_allowed_length);
    out += ",\"dry_penalty_last_n\":" + std::to_string(c.dry_penalty_last_n);
    out += ",\"default_thinking_budget\":" + std::to_string(c.default_thinking_budget);
    out += ",\"reserve_answer_tokens\":" + std::to_string(c.reserve_answer_tokens);
    out += ",\"loop_stop\":" + std::string(c.loop_stop ? "true" : "false");
    out += ",\"loop_action\":" + json::escape_str(c.loop_action);
    out += ",\"loop_nudge\":" + std::string(c.loop_nudge ? "true" : "false");
    out += ",\"loop_tool_threshold\":" + std::to_string(c.loop_tool_threshold);
    return out;
}

inline std::string control_recommendation_to_json(const ControlPlaneContext& ctx,
                                                  const ControlRecommendation& rec,
                                                  const std::string& cli_preview) {
    std::string out = "{";
    out += "\"control_enabled\":" + std::string(ctx.enabled ? "true" : "false") + ",";
    out += "\"mode\":" + json::escape_str(ctx.current.mode) + ",";
    out += "\"active_model\":" + json::escape_str(ctx.active_model_path) + ",";
    out += "\"port\":" + std::to_string(ctx.port) + ",";
    out += "\"cli_preview\":" + json::escape_str(cli_preview) + ",";
    out += "\"hardware\":{";
    out += "\"backend\":" + json::escape_str(rec.hw.backend) + ",";
    out += "\"gpu_count\":" + std::to_string(rec.hw.gpu_count) + ",";
    out += "\"gpu_name\":" + json::escape_str(rec.hw.gpu_name) + ",";
    out += "\"gpu_vram_bytes\":" + std::to_string(rec.hw.gpu_vram_bytes) + ",";
    out += "\"unified_memory\":" + std::string(rec.hw.unified_memory ? "true" : "false") + ",";
    out += "\"ram_total_bytes\":" + std::to_string(rec.hw.os_total_ram_bytes) + ",";
    out += "\"ram_avail_bytes\":" + std::to_string(rec.hw.os_avail_ram_bytes) + ",";
    out += "\"nvme_free_bytes\":" + std::to_string(rec.hw.nvme_free_bytes) + ",";
    out += "\"cpu_threads\":" + std::to_string(rec.hw.cpu_threads) + ",";
    out += "\"cpu_isa\":" + json::escape_str(rec.hw.cpu_isa);
    out += "},";
    out += "\"model_profile\":{";
    out += "\"arch\":" + json::escape_str(auto_opt::model_arch_name(rec.model.arch)) + ",";
    out += "\"quant_method\":" + json::escape_str(rec.model.quant_method) + ",";
    out += "\"weight_bytes\":" + std::to_string(rec.model.weight_bytes) + ",";
    out += "\"native_context_len\":" + std::to_string(rec.model.native_context_len) + ",";
    out += "\"num_layers\":" + std::to_string(rec.model.num_layers) + ",";
    out += "\"num_routed_experts\":" + std::to_string(rec.model.num_routed_experts) + ",";
    out += "\"is_moe\":" + std::string(rec.model.is_moe ? "true" : "false") + ",";
    out += "\"drafter\":" + json::escape_str(auto_opt::drafter_kind_name(rec.model.drafter_kind));
    out += "},";
    out += "\"decisions\":[";
    for (size_t i = 0; i < rec.resolution.decisions.size(); ++i) {
        if (i > 0) out += ",";
        const auto& d = rec.resolution.decisions[i];
        out += "{\"flag\":" + json::escape_str(d.flag) +
               ",\"value\":" + json::escape_str(d.value) +
               ",\"reason\":" + json::escape_str(d.reason) + "}";
    }
    out += "],\"warnings\":[";
    for (size_t i = 0; i < rec.resolution.warnings.size(); ++i) {
        if (i > 0) out += ",";
        out += json::escape_str(rec.resolution.warnings[i]);
    }
    out += "],";
    out += "\"recommended\":{" + control_config_fields_json(rec.recommended) + "},";
    out += "\"current\":{" + control_config_fields_json(ctx.current) + "}";
    out += "}";
    return out;
}

inline bool parse_control_request_json(const std::string& body,
                                       std::string& out_model_path,
                                       ControlConfig& out_cfg,
                                       std::string& err) {
    try {
        auto root = json::parse(body);
        if (!root.is_object()) {
            err = "expected JSON object";
            return false;
        }
        if (root.contains("model_path") && root["model_path"].is_string()) {
            out_model_path = root["model_path"].as_str();
        } else if (root.contains("model") && root["model"].is_string()) {
            out_model_path = root["model"].as_str();
        }
        if (out_model_path.empty()) {
            err = "missing or empty 'model_path'";
            return false;
        }

        auto get_finite_d = [&](const char* k, double lo, double hi, double& dst) -> bool {
            if (!root.contains(k) || !root[k].is_number()) return true;
            double v = root[k].as_double();
            if (!std::isfinite(v)) { err = std::string("non-finite number for '") + k + "'"; return false; }
            dst = std::clamp(v, lo, hi);
            return true;
        };
        auto get_finite_f = [&](const char* k, float lo, float hi, float& dst) -> bool {
            if (!root.contains(k) || !root[k].is_number()) return true;
            double v = root[k].as_double();
            if (!std::isfinite(v)) { err = std::string("non-finite number for '") + k + "'"; return false; }
            const double clamped = std::clamp(v, static_cast<double>(lo), static_cast<double>(hi));
            dst = static_cast<float>(clamped);
            return true;
        };
        auto get_int = [&](const char* k, int lo, int hi, int& dst) -> bool {
            if (!root.contains(k) || !root[k].is_number()) return true;
            double v = root[k].as_double();
            if (!std::isfinite(v)) { err = std::string("non-finite integer for '") + k + "'"; return false; }
            const double clamped = std::clamp(std::trunc(v), static_cast<double>(lo), static_cast<double>(hi));
            dst = static_cast<int>(clamped);
            return true;
        };
        auto get_bool = [&](const char* k, bool& dst) {
            if (root.contains(k) && root[k].is_bool()) dst = root[k].as_bool();
        };
        auto get_enum = [&](const char* k, const std::vector<std::string>& allowed, std::string& dst) -> bool {
            if (!root.contains(k) || !root[k].is_string()) return true;
            std::string v = root[k].as_str();
            for (const auto& a : allowed) {
                if (v == a) { dst = v; return true; }
            }
            err = std::string("invalid value for '") + k + "': " + v;
            return false;
        };

        if (!get_enum("mode", {"auto", "expert"}, out_cfg.mode)) return false;

        if (!get_int("max_seq_len", 0, 1048576, out_cfg.max_seq_len)) return false;
        if (out_cfg.max_seq_len > 0 && out_cfg.max_seq_len < 512) out_cfg.max_seq_len = 512;
        if (!get_int("max_slots", 0, 64, out_cfg.max_slots)) return false;
        if (!get_int("max_chunk", 0, 16384, out_cfg.max_chunk)) return false;
        if (out_cfg.max_chunk > 0 && out_cfg.max_chunk < 128) out_cfg.max_chunk = 128;

        if (!get_enum("kv_dtype", {"", "bf16", "fp8", "f16", "q8", "q4"}, out_cfg.kv_dtype)) return false;
        if (!get_finite_d("hicache_ram_gb", -1.0, 4096.0, out_cfg.hicache_ram_gb)) return false;
        if (root.contains("ssd_cache_dir") && root["ssd_cache_dir"].is_string()) {
            std::string scd = root["ssd_cache_dir"].as_str();
            if (scd.find("..") != std::string::npos) {
                err = "ssd_cache_dir must not contain '..'";
                return false;
            }
            out_cfg.ssd_cache_dir = scd;
        }
        if (!get_finite_d("ssd_cache_gb", 0.0, 65536.0, out_cfg.ssd_cache_gb)) return false;
        if (!get_finite_d("vram_budget_gb", 0.0, 1024.0, out_cfg.vram_budget_gb)) return false;
        if (!get_finite_d("ram_budget_gb", 0.0, 4096.0, out_cfg.ram_budget_gb)) return false;
        get_bool("low_mem", out_cfg.low_mem);
        get_bool("disable_vision", out_cfg.disable_vision);

        if (!get_enum("prefill_mode", {"exact", "fast", "turbo"}, out_cfg.prefill_mode)) return false;
        if (!get_enum("tc_dtype", {"bf16", "fp16", "tf32", "off"}, out_cfg.tc_dtype)) return false;
        if (!get_enum("moe_tc_dtype", {"fp16", "bf16", "off"}, out_cfg.moe_tc_dtype)) return false;
        if (!get_int("moe_tc_thresh", 1, 65536, out_cfg.moe_tc_thresh)) return false;
        if (!get_enum("head_screen", {"off", "on", "offload"}, out_cfg.head_screen)) return false;
        if (!get_int("head_screen_bits", 0, 8, out_cfg.head_screen_bits)) return false;
        if (out_cfg.head_screen_bits != 0 && out_cfg.head_screen_bits != 6 && out_cfg.head_screen_bits != 8) {
            err = "head_screen_bits must be 0 (auto), 6, or 8";
            return false;
        }
        get_bool("hybrid_cpu_miss", out_cfg.hybrid_cpu_miss);
        get_bool("fast_fp8", out_cfg.fast_fp8);
        get_bool("spec_ngram", out_cfg.spec_ngram);
        if (!get_int("draft_k", 0, 16, out_cfg.draft_k)) return false;
        if (!get_finite_f("router_top_p", 0.01f, 1.0f, out_cfg.router_top_p)) return false;
        if (!get_int("router_min_k", 0, 64, out_cfg.router_min_k)) return false;

        if (!get_int("cpu_threads", 0, 512, out_cfg.cpu_threads)) return false;
        if (!get_int("decode_threads", 0, 512, out_cfg.decode_threads)) return false;
        get_bool("cpu_pin", out_cfg.cpu_pin);
        if (!get_enum("cpu_isa", {"auto", "scalar", "avx2", "vnni", "avx512", "sdot", "i8mm", "sve2", "sme2", "rvv"},
                      out_cfg.cpu_isa)) return false;
        get_bool("use_vulkan", out_cfg.use_vulkan);
        if (root.contains("vulkan_device") && root["vulkan_device"].is_string()) {
            std::string dev = root["vulkan_device"].as_str();
            if (!dev.empty() && !is_safe_vulkan_device_str(dev)) {
                err = "invalid vulkan_device string";
                return false;
            }
            out_cfg.vulkan_device = dev;
        }
        if (root.contains("vulkan_devices") && root["vulkan_devices"].is_string()) {
            std::string devs = root["vulkan_devices"].as_str();
            if (!devs.empty() && !is_safe_vulkan_device_str(devs)) {
                err = "invalid vulkan_devices string";
                return false;
            }
            out_cfg.vulkan_devices = devs;
        }
        get_bool("prewarm_mmap", out_cfg.prewarm_mmap);

        if (!get_finite_f("default_temp", -1.0f, 5.0f, out_cfg.default_temp)) return false;
        if (!get_finite_f("default_top_p", -1.0f, 1.0f, out_cfg.default_top_p)) return false;
        if (!get_int("default_top_k", 0, 1000, out_cfg.default_top_k)) return false;
        if (!get_finite_f("default_min_p", 0.0f, 1.0f, out_cfg.default_min_p)) return false;
        if (!get_finite_f("dry_multiplier", 0.0f, 100.0f, out_cfg.dry_multiplier)) return false;
        if (!get_finite_f("dry_base", 1.0f, 10.0f, out_cfg.dry_base)) return false;
        if (!get_int("dry_allowed_length", 1, 64, out_cfg.dry_allowed_length)) return false;
        if (!get_int("dry_penalty_last_n", 0, 8192, out_cfg.dry_penalty_last_n)) return false;
        if (!get_int("default_thinking_budget", 0, 1048576, out_cfg.default_thinking_budget)) return false;
        if (!get_int("reserve_answer_tokens", 0, 65536, out_cfg.reserve_answer_tokens)) return false;
        get_bool("loop_stop", out_cfg.loop_stop);
        if (!get_enum("loop_action", {"stop", "compact-hint", "context-error"}, out_cfg.loop_action)) return false;
        get_bool("loop_nudge", out_cfg.loop_nudge);
        if (!get_int("loop_tool_threshold", 2, 64, out_cfg.loop_tool_threshold)) return false;

        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

} // namespace ink
