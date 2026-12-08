#pragma once
// WarpGrid Dashboard Control Plane: Model Selector, Automatic Mode & Expert Mode
// 100% pure C++20 header-only, zero external dependencies, strict path traversal safety.

#include "hw_affinity.hpp"
#include "json.hpp"
#include "model_family.hpp"
#include "telemetry.hpp"

#if defined(WARPGRID_VULKAN)
#include "vulkan/vulkan_runtime.hpp"
#endif
#if !defined(WARPGRID_NO_CUDA) && !defined(WARPGRID_METAL) && !defined(WARPGRID_ROCM)
#include <cuda_runtime.h>
#define WG_HAS_CUDA_PROBE 1
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <winsock2.h>
#include <ws2tcpip.h>
#endif

namespace ink {

struct LocalModelEntry {
    std::string name;
    std::string path;
    std::string format;
    uint64_t size_bytes = 0;
    std::string family_guess;
    bool active = false;
};

struct HardwareSnapshot {
    bool has_gpu = false;
    bool is_uma_igpu = false;
    bool is_windows = false;
    bool is_hybrid = false;
    int physical_cores = 1;
    int logical_cores = 1;
    uint64_t ram_total_bytes = 0;
    uint64_t ram_avail_bytes = 0;
    uint64_t vram_total_bytes = 0;
    uint64_t vram_avail_bytes = 0;
    std::string device_name;
    std::string cpu_brand;
};

struct HardwareAutoConfig {
    std::string mode = "auto"; // "auto" or "expert"
    int cpu_threads = 0;
    bool cpu_pin = true;
    bool use_vulkan = false;
    std::string vulkan_device;
    std::string vulkan_devices;
    int max_seq_len = 0; // 0 = auto / preserve current; otherwise [512, 1048576]
    std::string kv_type = "f16"; // "f16", "q8", "q4"
    bool kv_type_explicit = false;
    bool spec_ngram = false;
    std::string ssd_cache_dir;
    double vram_budget_gb = 0.0;
    double ram_budget_gb = 0.0;
    float default_temp = 0.0f;
    float default_top_p = 1.0f;
    int default_top_k = 0;
    std::vector<std::string> reasons;
};

// Server/runtime CLI flags preserved across dashboard-initiated relaunches.
struct ControlLaunchPreserveOpts {
    std::string dashboard_cors_origin;
    int max_seq_len = 0;
    int max_chunk = 0;
    int max_slots = 0;
    std::string served_name;         // Only set when user explicitly passed --served-model-name
    std::string otlp_endpoint;
    double ssd_cache_gb = 0.0;
    double kv_budget_gb = 0.0;
    bool verbose = false;
    bool loop_stop = true;
    std::string loop_action;         // "stop" | "compact-hint" | "context-error"
    bool loop_nudge = false;
    int loop_tool_threshold = 3;
    float default_min_p = 0.0f;
    float dry_multiplier = 0.0f;
    float dry_base = 1.75f;
    int dry_allowed_length = 3;
    int dry_penalty_last_n = 1024;
    int default_thinking_budget = 0;
    std::string prefill_mode;
    bool tp_force = false;
    std::string cpu_isa;
    std::string dflash2_dir;
    std::string draft_model_path;
    int draft_k = 0;
};

// Strict Origin / Host parsing helpers (prevents prefix-match bypasses like http://localhost.attacker.com
// and DNS-rebinding attacks against unauthenticated loopback endpoints).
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
    out_port = 0;
    if (authority.empty() || authority.size() > 260) return false;
    for (char c : authority) {
        if ((unsigned char)c <= 0x20 || c == '/' || c == '?' || c == '#' || c == '@' || c == '\\') {
            return false;
        }
    }
    std::string_view host_part;
    if (authority.front() == '[') {
        size_t close_br = authority.find(']');
        if (close_br == std::string_view::npos || close_br < 2) return false;
        host_part = authority.substr(0, close_br + 1);
        for (size_t i = 1; i < close_br; ++i) {
            char c = authority[i];
            bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
                      (c >= 'A' && c <= 'F') || c == ':' || c == '.';
            if (!ok) return false;
        }
        if (close_br + 1 < authority.size()) {
            if (authority[close_br + 1] != ':') return false;
            if (!parse_port_str_strict(authority.substr(close_br + 2), out_port)) return false;
        }
    } else {
        size_t colon = authority.find(':');
        if (colon != std::string_view::npos) {
            if (authority.find(':', colon + 1) != std::string_view::npos) return false;
            host_part = authority.substr(0, colon);
            if (!parse_port_str_strict(authority.substr(colon + 1), out_port)) return false;
        } else {
            host_part = authority;
        }
        if (host_part.empty()) return false;
        for (char c : host_part) {
            bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                      (c >= '0' && c <= '9') || c == '.' || c == '-';
            if (!ok) return false;
        }
    }
    out_host_lower.resize(host_part.size());
    for (size_t i = 0; i < host_part.size(); ++i) {
        out_host_lower[i] = (char)std::tolower((unsigned char)host_part[i]);
    }
    return true;
}

inline bool parse_origin_strict(std::string_view origin, std::string& out_scheme,
                                std::string& out_host_lower, int& out_port) {
    out_scheme.clear();
    out_host_lower.clear();
    out_port = 0;
    if (origin.empty()) return false;
    std::string_view rest;
    if (origin.size() > 7 &&
        std::tolower((unsigned char)origin[0]) == 'h' &&
        std::tolower((unsigned char)origin[1]) == 't' &&
        std::tolower((unsigned char)origin[2]) == 't' &&
        std::tolower((unsigned char)origin[3]) == 'p' &&
        origin.substr(4, 3) == "://") {
        out_scheme = "http";
        rest = origin.substr(7);
    } else if (origin.size() > 8 &&
        std::tolower((unsigned char)origin[0]) == 'h' &&
        std::tolower((unsigned char)origin[1]) == 't' &&
        std::tolower((unsigned char)origin[2]) == 't' &&
        std::tolower((unsigned char)origin[3]) == 'p' &&
        std::tolower((unsigned char)origin[4]) == 's' &&
        origin.substr(5, 3) == "://") {
        out_scheme = "https";
        rest = origin.substr(8);
    } else {
        return false;
    }
    return parse_host_port_strict(rest, out_host_lower, out_port);
}

inline bool is_loopback_host(std::string_view host_lower) {
    return host_lower == "localhost" || host_lower == "127.0.0.1" || host_lower == "[::1]";
}

inline bool is_loopback_host_header(std::string_view host_hdr) {
    std::string host_lower;
    int port = 0;
    if (!parse_host_port_strict(host_hdr, host_lower, port)) return false;
    return is_loopback_host(host_lower);
}

inline bool is_loopback_origin(std::string_view origin) {
    std::string scheme, host_lower;
    int port = 0;
    if (!parse_origin_strict(origin, scheme, host_lower, port)) return false;
    return is_loopback_host(host_lower);
}

inline bool origin_matches_host_header(std::string_view origin, std::string_view host_hdr) {
    std::string scheme, orig_host, req_host;
    int orig_port = 0, req_port = 0;
    if (!parse_origin_strict(origin, scheme, orig_host, orig_port)) return false;
    if (!parse_host_port_strict(host_hdr, req_host, req_port)) return false;
    if (orig_host != req_host) return false;
    int eff_orig_port = (orig_port != 0) ? orig_port : (scheme == "https" ? 443 : 80);
    int eff_req_port  = (req_port  != 0) ? req_port  : (scheme == "https" ? 443 : 80);
    return eff_orig_port == eff_req_port;
}

// Standard Win32 CommandLineToArgvW argument quoting (UTF-8 version so it is testable on all OSes).
// Never doubles ordinary path backslashes like C:\models\a.gguf; only doubles backslashes
// immediately preceding a quote or the closing quote.
inline std::string quote_win32_arg_utf8(const std::string& arg) {
    bool need_quote = arg.empty() || arg.find_first_of(" \t\"") != std::string::npos;
    if (!need_quote) return arg;
    std::string out;
    out.push_back('"');
    size_t bs_count = 0;
    for (char c : arg) {
        if (c == '\\') {
            ++bs_count;
        } else if (c == '"') {
            out.append(bs_count * 2 + 1, '\\');
            out.push_back('"');
            bs_count = 0;
        } else {
            if (bs_count > 0) {
                out.append(bs_count, '\\');
                bs_count = 0;
            }
            out.push_back(c);
        }
    }
    if (bs_count > 0) out.append(bs_count * 2, '\\');
    out.push_back('"');
    return out;
}

// Check if an accepted TCP file descriptor is from loopback
inline bool is_loopback_connection(int fd) {
#if defined(__linux__) || defined(__APPLE__)
    sockaddr_storage ss{};
    socklen_t slen = sizeof(ss);
    if (::getpeername(fd, (struct sockaddr*)&ss, &slen) != 0) return false;
    if (ss.ss_family == AF_INET) {
        auto* sin = reinterpret_cast<const sockaddr_in*>(&ss);
        uint32_t addr = ntohl(sin->sin_addr.s_addr);
        return (addr >> 24) == 127;
    } else if (ss.ss_family == AF_INET6) {
        auto* sin6 = reinterpret_cast<const sockaddr_in6*>(&ss);
        const unsigned char* b = sin6->sin6_addr.s6_addr;
        bool is_v6_loop = true;
        for (int i = 0; i < 15; ++i) {
            if (b[i] != 0) { is_v6_loop = false; break; }
        }
        if (is_v6_loop && b[15] == 1) return true;
        bool is_v4_mapped = true;
        for (int i = 0; i < 10; ++i) {
            if (b[i] != 0) { is_v4_mapped = false; break; }
        }
        if (is_v4_mapped && b[10] == 0xff && b[11] == 0xff && b[12] == 127) return true;
    }
    return false;
#elif defined(_WIN32)
    sockaddr_storage ss{};
    int slen = sizeof(ss);
    if (::getpeername(fd, (struct sockaddr*)&ss, &slen) != 0) return false;
    if (ss.ss_family == AF_INET) {
        auto* sin = reinterpret_cast<const sockaddr_in*>(&ss);
        uint32_t addr = ntohl(sin->sin_addr.s_addr);
        return (addr >> 24) == 127;
    } else if (ss.ss_family == AF_INET6) {
        auto* sin6 = reinterpret_cast<const sockaddr_in6*>(&ss);
        const unsigned char* b = sin6->sin6_addr.s6_addr;
        bool is_v6_loop = true;
        for (int i = 0; i < 15; ++i) {
            if (b[i] != 0) { is_v6_loop = false; break; }
        }
        if (is_v6_loop && b[15] == 1) return true;
        bool is_v4_mapped = true;
        for (int i = 0; i < 10; ++i) {
            if (b[i] != 0) { is_v4_mapped = false; break; }
        }
        if (is_v4_mapped && b[10] == 0xff && b[11] == 0xff && b[12] == 127) return true;
    }
    return false;
#else
    return false;
#endif
}

// Probes current system hardware state
inline HardwareSnapshot probe_hardware_snapshot() {
    HardwareSnapshot hw;
#if defined(_WIN32)
    hw.is_windows = true;
#else
    hw.is_windows = false;
#endif

    try {
        const auto& topo = hw::host_cpu_topology();
        hw.logical_cores = std::max(1, (int)topo.cores.size());
        hw.physical_cores = std::max(1, topo.physical_p_cores + topo.physical_e_cores);
        hw.is_hybrid = topo.is_hybrid;
    } catch (...) {
        unsigned int conc = std::thread::hardware_concurrency();
        hw.logical_cores = conc > 0 ? (int)conc : 1;
        hw.physical_cores = hw.logical_cores;
    }

    double tot_mib = 0.0, avail_mib = 0.0;
    if (read_host_memory_mib(tot_mib, avail_mib)) {
        hw.ram_total_bytes = static_cast<uint64_t>(tot_mib * 1024.0 * 1024.0);
        hw.ram_avail_bytes = static_cast<uint64_t>(avail_mib * 1024.0 * 1024.0);
    }
#if defined(_WIN32)
    if (hw.ram_total_bytes == 0) {
        MEMORYSTATUSEX ms;
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) {
            hw.ram_total_bytes = ms.ullTotalPhys;
            hw.ram_avail_bytes = ms.ullAvailPhys;
        }
    }
#endif

#if defined(WG_HAS_CUDA_PROBE)
    if (!hw.has_gpu) {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            hw.has_gpu = true;
            hw.device_name = prop.name;
            hw.is_uma_igpu = (prop.integrated != 0);
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                hw.vram_total_bytes = static_cast<uint64_t>(total_b);
                hw.vram_avail_bytes = static_cast<uint64_t>(free_b);
            } else {
                hw.vram_total_bytes = static_cast<uint64_t>(prop.totalGlobalMem);
                hw.vram_avail_bytes = hw.vram_total_bytes;
            }
        }
    }
#endif

#if defined(WARPGRID_VULKAN)
    try {
        warpgrid::vulkan::Instance inst("wg-probe");
        const auto& devs = inst.devices();
        if (!devs.empty()) {
            hw.has_gpu = true;
            const warpgrid::vulkan::DeviceInfo* chosen = &devs[0];
            for (const auto& d : devs) {
                if (d.type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                    chosen = &d;
                    break;
                }
            }
            hw.device_name = chosen->name;
            hw.is_uma_igpu = chosen->unified_memory || (chosen->type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);
            hw.vram_total_bytes = chosen->device_local_bytes;
            hw.vram_avail_bytes = chosen->device_local_budget > 0 ? chosen->device_local_budget : chosen->device_local_bytes;
        }
    } catch (...) {
        // Vulkan hardware not present or probe failed cleanly
    }
#endif

    return hw;
}

// Validates safety of vulkan_device / vulkan_devices strings: alphanumeric, comma, dot, underscore, colon, dash
// Rejects whitespace, quotes, control chars, and leading dash to prevent argument injection
inline bool is_safe_vulkan_device_str(const std::string& s) {
    if (s.empty() || s.size() > 64) return false;
    if (s[0] == '-') return false;
    for (char c : s) {
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
              c == ',' || c == '.' || c == '_' || c == ':' || c == '-')) {
            return false;
        }
    }
    return true;
}

// Checks if path `p` is strictly contained within canonical `base`
inline bool is_strictly_inside_dir(const std::filesystem::path& base, const std::filesystem::path& p) {
    std::error_code ec;
    auto canon_base = std::filesystem::weakly_canonical(base, ec);
    if (ec) return false;
    auto canon_p = std::filesystem::weakly_canonical(p, ec);
    if (ec) return false;

    auto b_it = canon_base.begin();
    auto p_it = canon_p.begin();
    for (; b_it != canon_base.end(); ++b_it, ++p_it) {
        if (p_it == canon_p.end() || *b_it != *p_it) return false;
    }
    return true;
}

// Portable mirror of ink::parse_ssd_cache_dirs: splits a comma-separated --ssd-cache spec,
// trims whitespace, drops empty entries and lexically normalized duplicates while keeping order.
inline std::vector<std::string> split_ssd_cache_spec(const std::string& spec) {
    std::vector<std::string> out;
    std::vector<std::string> keys;
    size_t pos = 0;
    while (pos <= spec.size()) {
        size_t comma = spec.find(',', pos);
        if (comma == std::string::npos) comma = spec.size();
        std::string item = spec.substr(pos, comma - pos);
        size_t b = item.find_first_not_of(" \t\r\n");
        size_t e = item.find_last_not_of(" \t\r\n");
        item = (b == std::string::npos) ? std::string() : item.substr(b, e - b + 1);
        if (!item.empty()) {
            std::string key = std::filesystem::path(item).lexically_normal().string();
            while (key.size() > 1 && (key.back() == '/' || key.back() == '\\')) key.pop_back();
            if (std::find(keys.begin(), keys.end(), key) == keys.end()) {
                keys.push_back(key);
                out.push_back(item);
            }
        }
        pos = comma + 1;
    }
    return out;
}

// Validates every comma-separated directory in req_spec individually against either
// an entry from startup_spec or safe_ssd_root (models_dir/.warpgrid-ssd-cache).
// Returns canonicalized comma-joined string in out_validated_spec.
inline bool validate_ssd_cache_spec_allowlist(
    const std::string& req_spec,
    const std::string& startup_spec,
    const std::filesystem::path& safe_ssd_root,
    std::string& out_validated_spec,
    std::string& err) {
    out_validated_spec.clear();
    if (req_spec.empty()) return true;

    std::vector<std::string> req_entries = split_ssd_cache_spec(req_spec);
    if (req_entries.empty()) {
        err = "ssd_cache_dir contains no valid directory entries";
        return false;
    }

    std::vector<std::filesystem::path> startup_canon;
    for (const auto& s : split_ssd_cache_spec(startup_spec)) {
        std::error_code ec;
        auto cs = std::filesystem::weakly_canonical(s, ec);
        if (!ec && !cs.empty()) startup_canon.push_back(cs);
    }

    std::vector<std::string> validated;
    validated.reserve(req_entries.size());
    for (const auto& entry : req_entries) {
        if (entry.find("..") != std::string::npos) {
            err = "ssd_cache_dir entry must not contain directory traversal '..'";
            return false;
        }
        for (char c : entry) {
            if ((unsigned char)c < 0x20 || c == 0x7f) {
                err = "ssd_cache_dir entry contains invalid control characters";
                return false;
            }
        }
        std::error_code ec;
        auto canon_entry = std::filesystem::weakly_canonical(entry, ec);
        if (ec || canon_entry.empty()) {
            err = "ssd_cache_dir entry could not be canonicalized";
            return false;
        }
        bool allowed = false;
        for (const auto& sc : startup_canon) {
            if (canon_entry == sc) {
                allowed = true;
                break;
            }
        }
        if (!allowed && !safe_ssd_root.empty() && is_strictly_inside_dir(safe_ssd_root, canon_entry)) {
            allowed = true;
        }
        if (!allowed) {
            err = "ssd_cache_dir not allowed: every entry must match a startup directory or reside inside models_dir/.warpgrid-ssd-cache";
            return false;
        }
        validated.push_back(canon_entry.string());
    }

    for (size_t i = 0; i < validated.size(); ++i) {
        if (i > 0) out_validated_spec += ",";
        out_validated_spec += validated[i];
    }
    return true;
}

// Extracts shard index and total shards if matching *-00001-of-00004.gguf
inline std::pair<int, int> parse_gguf_shard(const std::string& filename) {
    if (filename.size() < 20) return {0, 0};
    if (filename.substr(filename.size() - 5) != ".gguf") return {0, 0};
    size_t of_pos = filename.rfind("-of-");
    if (of_pos == std::string::npos || of_pos < 6) return {0, 0};
    if (of_pos + 14 != filename.size()) return {0, 0};
    size_t shard_dash = of_pos - 6;
    if (filename[shard_dash] != '-') return {0, 0};

    for (int i = 1; i <= 5; ++i) {
        if (!std::isdigit((unsigned char)filename[shard_dash + i])) return {0, 0};
    }
    for (int i = 0; i < 5; ++i) {
        if (!std::isdigit((unsigned char)filename[of_pos + 4 + i])) return {0, 0};
    }
    try {
        int shard_idx = std::stoi(filename.substr(shard_dash + 1, 5));
        int total_shards = std::stoi(filename.substr(of_pos + 4, 5));
        if (shard_idx >= 1 && total_shards >= 1 && shard_idx <= total_shards) {
            return {shard_idx, total_shards};
        }
    } catch (...) {}
    return {0, 0};
}

// Computes full on-disk model size, aggregating all shards for multi-shard GGUFs
// (*-00001-of-0000N.gguf) and all .safetensors files in a SafeTensors directory.
inline uint64_t compute_model_size_bytes(const std::string& model_path) {
    if (model_path.empty()) return 0;
    std::error_code ec;
    std::filesystem::path mp(model_path);
    if (std::filesystem::is_regular_file(mp, ec) && !ec) {
        std::string fname = mp.filename().string();
        auto [shard_idx, total_shards] = parse_gguf_shard(fname);
        if (shard_idx > 0 && total_shards > 1) {
            std::string prefix = fname.substr(0, fname.rfind("-of-") - 6);
            uint64_t total = 0;
            std::error_code ec_iter;
            for (const auto& item : std::filesystem::directory_iterator(mp.parent_path(), ec_iter)) {
                if (ec_iter) break;
                std::error_code ec_f;
                if (!item.is_regular_file(ec_f) || ec_f) continue;
                std::string fn = item.path().filename().string();
                auto [si, ts] = parse_gguf_shard(fn);
                if (si > 0 && ts == total_shards && fn.substr(0, fn.rfind("-of-") - 6) == prefix) {
                    std::error_code ec_sz;
                    total += item.file_size(ec_sz);
                }
            }
            if (total > 0) return total;
        }
        return std::filesystem::file_size(mp, ec);
    }
    if (std::filesystem::is_directory(mp, ec) && !ec) {
        uint64_t total = 0;
        std::error_code ec_iter;
        for (const auto& item : std::filesystem::directory_iterator(mp, ec_iter)) {
            if (ec_iter) break;
            std::error_code ec_f;
            if (!is_strictly_inside_dir(mp, item.path())) continue;
            if (item.is_regular_file(ec_f) && !ec_f && item.path().extension() == ".safetensors") {
                std::error_code ec_sz;
                total += item.file_size(ec_sz);
            }
        }
        return total;
    }
    return 0;
}

// Model family heuristic guessing
inline std::string guess_model_family(const std::string& path_str, const std::string& format, const std::string& config_content = "") {
    std::string s = path_str;
    for (char& c : s) c = (char)std::tolower((unsigned char)c);

    if (!config_content.empty()) {
        try {
            auto j = json::parse(config_content);
            std::string mt;
            if (j.contains("model_type") && j["model_type"].is_string()) mt = j["model_type"].as_str();
            for (char& c : mt) c = (char)std::tolower((unsigned char)c);
            if (mt.find("qwen4") != std::string::npos) return "Qwen4";
            if (mt.find("inkling") != std::string::npos) return "Inkling";
            if (mt.find("ergo") != std::string::npos) return "Ergo";
            if (mt.find("deepseek") != std::string::npos) return "DeepSeek-V4.1";
            if (mt.find("qwen") != std::string::npos) return "Qwen4";
            if (mt.find("llama") != std::string::npos) return "Llama";
        } catch (...) {}
    }

    if (s.find("qwen4") != std::string::npos || s.find("qwen") != std::string::npos) return "Qwen4";
    if (s.find("inkling") != std::string::npos) return "Inkling";
    if (s.find("deepseek") != std::string::npos) return "DeepSeek-V4.1";
    if (s.find("ergo") != std::string::npos) return "Ergo";
    if (s.find("llama") != std::string::npos) return "Llama";
    if (format == "gguf") return "GGUF";
    return "SafeTensors";
}

// Safely scans models_dir (and 1 level of subdirectories) for .gguf files and safetensors folders.
inline std::vector<LocalModelEntry> scan_local_models(const std::string& models_dir, const std::string& active_model_path) {
    std::vector<LocalModelEntry> results;
    if (models_dir.empty()) return results;

    std::error_code ec;
    std::filesystem::path base_path = std::filesystem::weakly_canonical(models_dir, ec);
    if (ec || !std::filesystem::is_directory(base_path, ec)) return results;

    std::filesystem::path canon_active;
    if (!active_model_path.empty()) {
        canon_active = std::filesystem::weakly_canonical(active_model_path, ec);
    }

    // Map to aggregate multi-shard GGUFs
    std::map<std::string, size_t> primary_shard_entry_index;
    std::map<std::string, uint64_t> pending_shard_bytes;

    auto process_gguf_file = [&](const std::filesystem::path& file_path, uint64_t fsz) {
        std::string fname = file_path.filename().string();
        auto [shard_idx, total_shards] = parse_gguf_shard(fname);

        if (shard_idx > 1) {
            std::string prefix = (file_path.parent_path() / fname.substr(0, fname.rfind("-of-") - 6)).string();
            auto it = primary_shard_entry_index.find(prefix);
            if (it != primary_shard_entry_index.end()) {
                results[it->second].size_bytes += fsz;
            } else {
                pending_shard_bytes[prefix] += fsz;
            }
            return;
        }

        LocalModelEntry m;
        m.name = (shard_idx == 1)
            ? fname.substr(0, fname.rfind("-of-") - 6) + " (" + std::to_string(total_shards) + " shards)"
            : fname;
        m.path = file_path.string();
        m.format = "gguf";
        m.size_bytes = fsz;
        m.family_guess = guess_model_family(file_path.string(), "gguf");
        if (!canon_active.empty()) {
            auto c = std::filesystem::weakly_canonical(file_path, ec);
            if (!ec && c == canon_active) m.active = true;
        }
        if (shard_idx == 1) {
            std::string prefix = (file_path.parent_path() / fname.substr(0, fname.rfind("-of-") - 6)).string();
            auto pit = pending_shard_bytes.find(prefix);
            if (pit != pending_shard_bytes.end()) {
                m.size_bytes += pit->second;
                pending_shard_bytes.erase(pit);
            }
            primary_shard_entry_index[prefix] = results.size();
        }
        results.push_back(std::move(m));
    };

    auto check_safetensors_dir = [&](const std::filesystem::path& dir_path) -> bool {
        if (!is_strictly_inside_dir(base_path, dir_path)) return false;
        std::filesystem::path cfg_file = dir_path / "config.json";
        if (!is_strictly_inside_dir(base_path, cfg_file)) return false;
        std::error_code ec_cfg;
        if (!std::filesystem::is_regular_file(cfg_file, ec_cfg) || ec_cfg) return false;

        uint64_t total_st_bytes = 0;
        bool has_st = false;
        std::error_code ec_iter;
        for (const auto& item : std::filesystem::directory_iterator(dir_path, ec_iter)) {
            if (ec_iter) break;
            std::error_code ec_item;
            if (!is_strictly_inside_dir(base_path, item.path())) continue;
            if (item.is_regular_file(ec_item) && !ec_item && item.path().extension() == ".safetensors") {
                has_st = true;
                std::error_code ec_sz;
                total_st_bytes += item.file_size(ec_sz);
            }
        }
        if (!has_st) return false;

        std::string cfg_text;
        std::ifstream f(cfg_file, std::ios::binary);
        if (f) {
            std::stringstream ss;
            ss << f.rdbuf();
            cfg_text = ss.str();
        }

        // Skip speculative draft-only checkpoints (e.g., DFlash2DraftModel) in standalone Model Selector
        if (cfg_text.find("DFlash2DraftModel") != std::string::npos ||
            cfg_text.find("DFlashDraftModel") != std::string::npos ||
            cfg_text.find("\"dflash_config\"") != std::string::npos) {
            return false;
        }

        LocalModelEntry entry;
        entry.name = dir_path.filename().string();
        entry.path = dir_path.string();
        entry.format = "safetensors";
        entry.size_bytes = total_st_bytes;
        entry.family_guess = guess_model_family(dir_path.string(), "safetensors", cfg_text);
        if (!canon_active.empty()) {
            std::error_code ec_act;
            auto c = std::filesystem::weakly_canonical(dir_path, ec_act);
            if (!ec_act && c == canon_active) entry.active = true;
        }
        results.push_back(std::move(entry));
        return true;
    };

    // First check if models_dir itself is a safetensors directory
    check_safetensors_dir(base_path);

    // Iterate models_dir (depth 1)
    std::error_code ec_dir;
    for (const auto& entry : std::filesystem::directory_iterator(base_path, ec_dir)) {
        if (ec_dir) break;
        const auto& p = entry.path();
        if (!is_strictly_inside_dir(base_path, p)) continue;

        std::error_code ec_type;
        if (entry.is_directory(ec_type)) {
            // Check if subfolder is safetensors
            if (!check_safetensors_dir(p)) {
                // Also scan .gguf files inside 1 level of subdirectory
                std::error_code ec_sub;
                for (const auto& sub : std::filesystem::directory_iterator(p, ec_sub)) {
                    if (ec_sub) break;
                    std::error_code ec_subf;
                    if (!sub.is_regular_file(ec_subf) || ec_subf) continue;
                    const auto& sub_p = sub.path();
                    if (!is_strictly_inside_dir(base_path, sub_p)) continue;
                    if (sub_p.extension() != ".gguf") continue;
                    std::error_code ec_fsz;
                    process_gguf_file(sub_p, sub.file_size(ec_fsz));
                }
            }
        } else if (entry.is_regular_file(ec_type)) {
            if (p.extension() == ".gguf") {
                std::error_code ec_fsz;
                process_gguf_file(p, entry.file_size(ec_fsz));
            }
        }
    }

    // Sort models by name
    std::sort(results.begin(), results.end(), [](const LocalModelEntry& a, const LocalModelEntry& b) {
        return a.name < b.name;
    });

    return results;
}

// Computes optimal recommended configuration given hardware snapshot and model specs
inline HardwareAutoConfig compute_recommended_config(
    const HardwareSnapshot& hw,
    uint64_t model_bytes,
    const std::string& family_guess) {
    HardwareAutoConfig cfg;
    cfg.mode = "auto";

    // 1. CPU Threads & Pinning
    int phys = std::max(1, hw.physical_cores);
    cfg.cpu_threads = phys;
    cfg.cpu_pin = (cfg.cpu_threads <= phys);
    if (cfg.cpu_pin) {
        cfg.reasons.push_back("Pinning " + std::to_string(cfg.cpu_threads) +
                              " CPU threads to physical cores for optimal cache locality");
    } else {
        cfg.reasons.push_back("Unpinning CPU workers because CPU threads exceed physical cores");
    }

    // 2. GPU Offloading (CUDA native vs Vulkan portable)
#if defined(WG_HAS_CUDA_PROBE)
    cfg.use_vulkan = false;
    if (hw.has_gpu) {
        cfg.reasons.push_back("CUDA native GPU active (" +
                              (hw.device_name.empty() ? std::string("NVIDIA GPU") : hw.device_name) +
                              ") with automatic 3-tier Hybrid MoE");
    } else {
        cfg.reasons.push_back("No CUDA GPU detected; falling back to CPU execution");
    }
#else
    cfg.use_vulkan = hw.has_gpu;
    if (hw.has_gpu) {
        if (hw.is_uma_igpu) {
            cfg.reasons.push_back("Vulkan enabled on UMA iGPU for unified-memory projection offload");
        } else {
            cfg.reasons.push_back("Vulkan enabled on discrete GPU for high-throughput GEMM offload");
        }
    } else {
        cfg.reasons.push_back("Vulkan disabled: pure CPU execution selected (no GPU detected)");
    }
#endif

    // 3. KV Cache Quantization
    std::string fam_lower = family_guess;
    for (char& c : fam_lower) c = (char)std::tolower((unsigned char)c);
    bool is_outlier = (fam_lower.find("qwen") != std::string::npos);

    // Prefer total VRAM * 0.85 when known: while WarpGrid is already serving a model,
    // cudaMemGetInfo reports artificially low free VRAM, but WarpGrid frees its own VRAM on relaunch.
    uint64_t gpu_mem = hw.vram_total_bytes > 0
        ? static_cast<uint64_t>(static_cast<double>(hw.vram_total_bytes) * 0.85)
        : hw.vram_avail_bytes;
    uint64_t target_mem = (hw.has_gpu && !hw.is_uma_igpu && gpu_mem > 0)
        ? gpu_mem
        : hw.ram_avail_bytes;

    double mem_ratio = target_mem > 0 ? (double)model_bytes / (double)target_mem : 1.0;

    if (mem_ratio > 0.85 || target_mem < 6ULL * 1024 * 1024 * 1024) {
        if (is_outlier) {
            cfg.kv_type = "q8";
            cfg.reasons.push_back("KV cache set to Q8: memory tight, but Qwen/outlier architecture requires Q8 precision to avoid perplexity collapse");
        } else {
            cfg.kv_type = "q4";
            cfg.reasons.push_back("KV cache set to Q4: memory is very tight, maximizing sequence length headroom");
        }
    } else if (mem_ratio > 0.50 || is_outlier) {
        cfg.kv_type = "q8";
        if (is_outlier) {
            cfg.reasons.push_back("KV cache set to Q8: recommended precision for Qwen architecture");
        } else {
            cfg.reasons.push_back("KV cache set to Q8: memory moderately constrained, saving 50% KV memory overhead");
        }
    } else {
        cfg.kv_type = "f16";
        cfg.reasons.push_back("KV cache set to F16: abundant memory headroom available for lossless precision");
    }

    // 3b. Recommended Context Window (max_seq_len)
    if (target_mem > 0 && target_mem < (uint64_t)(2.5 * 1024.0 * 1024.0 * 1024.0)) {
        cfg.max_seq_len = 8192;
        cfg.reasons.push_back("Context window set to 8K (8192 tokens): conservative limit for <2.5 GiB available memory");
    } else if (target_mem > 0 && target_mem < 4ULL * 1024 * 1024 * 1024) {
        cfg.max_seq_len = 16384;
        cfg.reasons.push_back("Context window set to 16K (16384 tokens): balanced for 2.5–4 GiB available memory");
    } else {
        cfg.max_seq_len = 32768;
        cfg.reasons.push_back("Context window set to 32K (32768 tokens): default balanced context window for detected hardware");
    }

    // 4. Speculative N-gram
    if (hw.has_gpu || phys >= 4) {
        cfg.spec_ngram = true;
        cfg.reasons.push_back("Speculative n-gram decoding enabled: zero-VRAM acceleration for repetitive tokens");
    }

    // 5. Sampling defaults
    if (is_outlier) {
        cfg.default_temp = 0.7f;
        cfg.default_top_p = 0.8f;
        cfg.default_top_k = 20;
    } else {
        cfg.default_temp = 0.0f;
        cfg.default_top_p = 1.0f;
        cfg.default_top_k = 0;
    }

    return cfg;
}

// Builds launch argv explicitly with bounded numeric fields and safe parameter passing (NO shell interpolation!)
// Note: Secret API keys are NEVER placed into argv (preventing /proc/PID/cmdline leakage).
// API keys are preserved across process relaunch via the WARPGRID_API_KEY environment variable.
inline std::vector<std::string> build_launch_argv(
    const std::string& exe_path,
    const std::string& validated_model_path,
    const HardwareAutoConfig& cfg,
    int port,
    bool dashboard_enabled,
    const std::string& models_dir,
    const std::string& /* api_key */ = "",
    const ControlLaunchPreserveOpts& preserve = {}) {
    std::vector<std::string> argv;
    argv.push_back(exe_path.empty() ? "./warpgrid" : exe_path);
    argv.push_back("--model");
    argv.push_back(validated_model_path);
    argv.push_back("--port");
    argv.push_back(std::to_string(std::clamp(port, 1, 65535)));

    if (dashboard_enabled) {
        argv.push_back("--dashboard");
    }
    if (!preserve.dashboard_cors_origin.empty()) {
        argv.push_back("--dashboard-cors-origin");
        argv.push_back(preserve.dashboard_cors_origin);
    }
    if (!models_dir.empty()) {
        argv.push_back("--models-dir");
        argv.push_back(models_dir);
    }
    const int effective_max_seq = (cfg.max_seq_len > 0)
        ? std::clamp(cfg.max_seq_len, 512, 1048576)
        : preserve.max_seq_len;
    if (effective_max_seq > 0) {
        argv.push_back("--max-seq-len");
        argv.push_back(std::to_string(std::clamp(effective_max_seq, 512, 1048576)));
    }
    if (preserve.max_chunk > 0) {
        argv.push_back("--max-chunk");
        argv.push_back(std::to_string(preserve.max_chunk));
    }
    if (preserve.max_slots > 0) {
        argv.push_back("--max-slots");
        argv.push_back(std::to_string(preserve.max_slots));
    }
    if (!preserve.served_name.empty()) {
        argv.push_back("--served-model-name");
        argv.push_back(preserve.served_name);
    }
    if (!preserve.otlp_endpoint.empty()) {
        argv.push_back("--otlp-endpoint");
        argv.push_back(preserve.otlp_endpoint);
    }
    if (preserve.verbose) {
        argv.push_back("--verbose");
    }
    if (!preserve.loop_stop) {
        argv.push_back("--no-loop-stop");
    }
    if (!preserve.loop_action.empty() && preserve.loop_action != "stop") {
        argv.push_back("--loop-action");
        argv.push_back(preserve.loop_action);
    }
    if (preserve.loop_nudge) {
        argv.push_back("--loop-nudge");
    }
    if (preserve.loop_tool_threshold != 3 && preserve.loop_tool_threshold >= 2) {
        argv.push_back("--loop-tool-threshold");
        argv.push_back(std::to_string(preserve.loop_tool_threshold));
    }
    if (preserve.default_min_p > 0.0f) {
        argv.push_back("--default-min-p");
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.4f", std::clamp(preserve.default_min_p, 0.0f, 1.0f));
        argv.push_back(buf);
    }
    if (preserve.dry_multiplier > 0.0f) {
        char buf[32];
        argv.push_back("--dry-multiplier");
        std::snprintf(buf, sizeof(buf), "%.4f", std::clamp(preserve.dry_multiplier, 0.0f, 100.0f));
        argv.push_back(buf);
        argv.push_back("--dry-base");
        std::snprintf(buf, sizeof(buf), "%.4f", std::clamp(preserve.dry_base, 1.0f, 10.0f));
        argv.push_back(buf);
        argv.push_back("--dry-allowed-length");
        argv.push_back(std::to_string(std::clamp(preserve.dry_allowed_length, 1, 64)));
        argv.push_back("--dry-penalty-last-n");
        argv.push_back(std::to_string(std::clamp(preserve.dry_penalty_last_n, 0, 8192)));
    }
    if (preserve.default_thinking_budget > 0) {
        argv.push_back("--default-thinking-budget");
        argv.push_back(std::to_string(preserve.default_thinking_budget));
    }
    if (!preserve.prefill_mode.empty() && preserve.prefill_mode != "exact") {
        argv.push_back("--prefill-mode");
        argv.push_back(preserve.prefill_mode);
    }
    if (preserve.tp_force) {
        argv.push_back("--tp-force");
    }
    if (!preserve.cpu_isa.empty() && preserve.cpu_isa != "auto") {
        argv.push_back("--cpu-isa");
        argv.push_back(preserve.cpu_isa);
    }
    if (!preserve.dflash2_dir.empty()) {
        argv.push_back("--dflash2");
        argv.push_back(preserve.dflash2_dir);
    }
    if (!preserve.draft_model_path.empty()) {
        argv.push_back("--draft-model");
        argv.push_back(preserve.draft_model_path);
    }
    if (preserve.draft_k > 0) {
        argv.push_back("--draft-k");
        argv.push_back(std::to_string(preserve.draft_k));
    }
    if (preserve.kv_budget_gb > 0.0) {
        argv.push_back("--kv-budget-gb");
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.2f", std::clamp(preserve.kv_budget_gb, 0.1, 4096.0));
        argv.push_back(buf);
    }

    argv.push_back("--control-mode");
    argv.push_back(cfg.mode == "expert" ? "expert" : "auto");
    if (cfg.cpu_threads > 0) {
        argv.push_back("--cpu-threads");
        argv.push_back(std::to_string(std::clamp(cfg.cpu_threads, 1, 256)));
    }
    if (cfg.cpu_pin) {
        argv.push_back("--cpu-pin");
    } else {
        argv.push_back("--no-cpu-pin");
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
    if (cfg.kv_type == "q8") {
        argv.push_back("--kv-q8");
    } else if (cfg.kv_type == "q4") {
        argv.push_back("--kv-int4");
    }
    if (cfg.spec_ngram) {
        argv.push_back("--spec-ngram");
    }
    if (!cfg.ssd_cache_dir.empty()) {
        argv.push_back("--ssd-cache");
        argv.push_back(cfg.ssd_cache_dir);
        if (preserve.ssd_cache_gb > 0.0) {
            argv.push_back("--ssd-cache-gb");
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%.2f", std::clamp(preserve.ssd_cache_gb, 0.1, 65536.0));
            argv.push_back(buf);
        }
    }
    if (cfg.vram_budget_gb > 0.0) {
        argv.push_back("--vram-budget");
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.2f", std::clamp(cfg.vram_budget_gb, 0.1, 1024.0));
        argv.push_back(buf);
    }
    if (cfg.ram_budget_gb > 0.0) {
        argv.push_back("--ram-budget");
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.2f", std::clamp(cfg.ram_budget_gb, 0.1, 4096.0));
        argv.push_back(buf);
    }
    if (cfg.default_temp >= 0.0f) {
        argv.push_back("--default-temp");
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.2f", std::clamp(cfg.default_temp, 0.0f, 5.0f));
        argv.push_back(buf);
    }
    if (cfg.default_top_p > 0.0f) {
        argv.push_back("--default-top-p");
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.2f", std::clamp(cfg.default_top_p, 0.01f, 1.0f));
        argv.push_back(buf);
    }
    if (cfg.default_top_k >= 0) {
        argv.push_back("--default-top-k");
        argv.push_back(std::to_string(std::clamp(cfg.default_top_k, 0, 1000)));
    }
    return argv;
}

// JSON Serializers & Parsers
inline std::string local_models_to_json(const std::string& models_dir, const std::vector<LocalModelEntry>& models) {
    std::string out = "{\"models_dir\":" + json::escape_str(models_dir) + ",\"models\":[";
    for (size_t i = 0; i < models.size(); ++i) {
        if (i > 0) out += ",";
        const auto& m = models[i];
        out += "{\"name\":" + json::escape_str(m.name) +
               ",\"path\":" + json::escape_str(m.path) +
               ",\"format\":" + json::escape_str(m.format) +
               ",\"size_bytes\":" + std::to_string(m.size_bytes) +
               ",\"family_guess\":" + json::escape_str(m.family_guess) +
               ",\"active\":" + (m.active ? "true" : "false") + "}";
    }
    out += "]}";
    return out;
}

inline std::string auto_config_to_json_fields(const HardwareAutoConfig& cfg) {
    std::string out = "\"mode\":" + json::escape_str(cfg.mode) +
        ",\"cpu_threads\":" + std::to_string(cfg.cpu_threads) +
        ",\"cpu_pin\":" + (cfg.cpu_pin ? "true" : "false") +
        ",\"use_vulkan\":" + (cfg.use_vulkan ? "true" : "false") +
        ",\"vulkan_device\":" + json::escape_str(cfg.vulkan_device) +
        ",\"vulkan_devices\":" + json::escape_str(cfg.vulkan_devices) +
        ",\"max_seq_len\":" + std::to_string(cfg.max_seq_len) +
        ",\"kv_type\":" + json::escape_str(cfg.kv_type) +
        ",\"spec_ngram\":" + (cfg.spec_ngram ? "true" : "false") +
        ",\"ssd_cache_dir\":" + json::escape_str(cfg.ssd_cache_dir) +
        ",\"vram_budget_gb\":" + std::to_string(cfg.vram_budget_gb) +
        ",\"ram_budget_gb\":" + std::to_string(cfg.ram_budget_gb) +
        ",\"default_temp\":" + std::to_string(cfg.default_temp) +
        ",\"default_top_p\":" + std::to_string(cfg.default_top_p) +
        ",\"default_top_k\":" + std::to_string(cfg.default_top_k) +
        ",\"reasons\":[";
    for (size_t i = 0; i < cfg.reasons.size(); ++i) {
        if (i > 0) out += ",";
        out += json::escape_str(cfg.reasons[i]);
    }
    out += "]";
    return out;
}

inline std::string control_config_to_json(
    const std::string& mode,
    const std::string& active_model,
    const HardwareSnapshot& hw,
    const HardwareAutoConfig& recommended,
    const HardwareAutoConfig& current) {
    std::string out = "{";
    out += "\"mode\":" + json::escape_str(mode) + ",";
    out += "\"active_model\":" + json::escape_str(active_model) + ",";
    out += "\"hardware\":{";
    out += "\"has_gpu\":" + std::string(hw.has_gpu ? "true" : "false") + ",";
    out += "\"is_uma_igpu\":" + std::string(hw.is_uma_igpu ? "true" : "false") + ",";
    out += "\"is_windows\":" + std::string(hw.is_windows ? "true" : "false") + ",";
    out += "\"is_hybrid\":" + std::string(hw.is_hybrid ? "true" : "false") + ",";
    out += "\"physical_cores\":" + std::to_string(hw.physical_cores) + ",";
    out += "\"logical_cores\":" + std::to_string(hw.logical_cores) + ",";
    out += "\"ram_total_bytes\":" + std::to_string(hw.ram_total_bytes) + ",";
    out += "\"ram_avail_bytes\":" + std::to_string(hw.ram_avail_bytes) + ",";
    out += "\"vram_total_bytes\":" + std::to_string(hw.vram_total_bytes) + ",";
    out += "\"vram_avail_bytes\":" + std::to_string(hw.vram_avail_bytes) + ",";
    out += "\"device_name\":" + json::escape_str(hw.device_name) + ",";
    out += "\"cpu_brand\":" + json::escape_str(hw.cpu_brand);
    out += "},";
    out += "\"recommended\":{" + auto_config_to_json_fields(recommended) + "},";
    out += "\"current\":{" + auto_config_to_json_fields(current) + "}";
    out += "}";
    return out;
}

inline bool parse_launch_request_json(
    const std::string& body,
    std::string& out_model_path,
    HardwareAutoConfig& out_cfg,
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

        if (root.contains("mode") && root["mode"].is_string()) {
            std::string m = root["mode"].as_str();
            out_cfg.mode = (m == "expert") ? "expert" : "auto";
        } else {
            out_cfg.mode = "auto";
        }

        if (root.contains("cpu_threads") && root["cpu_threads"].is_number()) {
            out_cfg.cpu_threads = std::clamp(root["cpu_threads"].as_int(), 0, 512);
        }
        if (root.contains("cpu_pin") && root["cpu_pin"].is_bool()) {
            out_cfg.cpu_pin = root["cpu_pin"].as_bool();
        }
        if (root.contains("use_vulkan") && root["use_vulkan"].is_bool()) {
            out_cfg.use_vulkan = root["use_vulkan"].as_bool();
        }
        if (root.contains("vulkan_device") && root["vulkan_device"].is_string()) {
            std::string dev = root["vulkan_device"].as_str();
            if (!dev.empty()) {
                if (!is_safe_vulkan_device_str(dev)) {
                    err = "invalid vulkan_device: only alphanumeric and [.,_:-] allowed, no leading dash or whitespace";
                    return false;
                }
                out_cfg.vulkan_device = dev;
            }
        }
        if (root.contains("vulkan_devices") && root["vulkan_devices"].is_string()) {
            std::string devs = root["vulkan_devices"].as_str();
            if (!devs.empty()) {
                if (!is_safe_vulkan_device_str(devs)) {
                    err = "invalid vulkan_devices: only alphanumeric and [.,_:-] allowed, no leading dash or whitespace";
                    return false;
                }
                out_cfg.vulkan_devices = devs;
            }
        }
        if (root.contains("max_seq_len") && root["max_seq_len"].is_number()) {
            int ms = root["max_seq_len"].as_int();
            out_cfg.max_seq_len = (ms > 0) ? std::clamp(ms, 512, 1048576) : 0;
        }
        if (root.contains("kv_type") && root["kv_type"].is_string()) {
            std::string kt = root["kv_type"].as_str();
            if (kt == "q8" || kt == "q4" || kt == "f16") {
                out_cfg.kv_type = kt;
                out_cfg.kv_type_explicit = true;
            }
        }
        if (root.contains("spec_ngram") && root["spec_ngram"].is_bool()) {
            out_cfg.spec_ngram = root["spec_ngram"].as_bool();
        }
        if (root.contains("ssd_cache_dir") && root["ssd_cache_dir"].is_string()) {
            std::string scd = root["ssd_cache_dir"].as_str();
            if (!scd.empty()) {
                if (scd.find("..") != std::string::npos) {
                    err = "ssd_cache_dir must not contain directory traversal '..'";
                    return false;
                }
                out_cfg.ssd_cache_dir = scd;
            }
        }
        if (root.contains("vram_budget_gb") && root["vram_budget_gb"].is_number()) {
            out_cfg.vram_budget_gb = std::clamp(root["vram_budget_gb"].as_double(), 0.0, 1024.0);
        }
        if (root.contains("ram_budget_gb") && root["ram_budget_gb"].is_number()) {
            out_cfg.ram_budget_gb = std::clamp(root["ram_budget_gb"].as_double(), 0.0, 4096.0);
        }
        if (root.contains("default_temp") && root["default_temp"].is_number()) {
            out_cfg.default_temp = (float)std::clamp(root["default_temp"].as_double(), 0.0, 5.0);
        }
        if (root.contains("default_top_p") && root["default_top_p"].is_number()) {
            out_cfg.default_top_p = (float)std::clamp(root["default_top_p"].as_double(), 0.01, 1.0);
        }
        if (root.contains("default_top_k") && root["default_top_k"].is_number()) {
            out_cfg.default_top_k = std::clamp(root["default_top_k"].as_int(), 0, 1000);
        }
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

} // namespace ink
