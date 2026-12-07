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
    int decode_threads = 0;
    bool cpu_pin = true;
    bool use_vulkan = false;
    std::string vulkan_device;
    std::string vulkan_devices;
    int vk_prefill_min_t = 0;
    std::string kv_type = "f16"; // "f16", "q8", "q4"
    bool prewarm_mmap = false;
    bool spec_ngram = false;
    bool turbo_max = false;
    std::string ssd_cache_dir;
    double vram_budget_gb = 0.0;
    double ram_budget_gb = 0.0;
    float default_temp = 0.0f;
    float default_top_p = 1.0f;
    int default_top_k = 0;
    std::vector<std::string> reasons;
};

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

    // 1. CPU & Decode Threads
    int phys = std::max(1, hw.physical_cores);
    cfg.cpu_threads = phys;
    cfg.decode_threads = phys;
    cfg.cpu_pin = (cfg.decode_threads <= phys);
    if (cfg.cpu_pin) {
        cfg.reasons.push_back("Pinning " + std::to_string(cfg.decode_threads) +
                              " decode threads to physical cores for optimal cache locality");
    } else {
        cfg.reasons.push_back("Unpinning CPU workers because decode threads exceed physical cores");
    }

    // 2. Vulkan GPU Offloading
    cfg.use_vulkan = hw.has_gpu;
    if (hw.has_gpu) {
        if (hw.is_uma_igpu) {
            cfg.vk_prefill_min_t = 64;
            cfg.reasons.push_back("Vulkan enabled on UMA iGPU: vk_prefill_min_t set to 64 to avoid small-tensor launch overhead");
        } else {
            cfg.vk_prefill_min_t = 16;
            cfg.reasons.push_back("Vulkan enabled on discrete GPU: vk_prefill_min_t set to 16 for high-throughput GEMM offload");
        }
    } else {
        cfg.vk_prefill_min_t = 0;
        cfg.reasons.push_back("Vulkan disabled: pure CPU execution selected (no GPU detected)");
    }

    // 3. KV Cache Quantization
    std::string fam_lower = family_guess;
    for (char& c : fam_lower) c = (char)std::tolower((unsigned char)c);
    bool is_outlier = (fam_lower.find("qwen") != std::string::npos);

    uint64_t target_mem = (hw.has_gpu && !hw.is_uma_igpu && hw.vram_avail_bytes > 0)
        ? hw.vram_avail_bytes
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

    // 4. Prewarm MMAP
    if (model_bytes > 0 && model_bytes < static_cast<uint64_t>(0.85 * (double)hw.ram_avail_bytes)) {
        cfg.prewarm_mmap = true;
        cfg.reasons.push_back("Prewarm mmap enabled: model fits comfortably in available RAM (<85% available)");
    } else {
        cfg.prewarm_mmap = false;
        cfg.reasons.push_back("Prewarm mmap disabled: memory budget tight, avoiding OS page cache pressure");
    }

    // 5. Windows Turbo Max
    cfg.turbo_max = hw.is_windows;
    if (cfg.turbo_max) {
        cfg.reasons.push_back("Turbo max enabled for Windows high-performance process scheduling");
    } else {
        cfg.reasons.push_back("Turbo max disabled on POSIX/Linux host");
    }

    // 6. Speculative N-gram
    if (hw.has_gpu || phys >= 4) {
        cfg.spec_ngram = true;
        cfg.reasons.push_back("Speculative n-gram decoding enabled: zero-VRAM acceleration for repetitive tokens");
    }

    // 7. Sampling defaults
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
    const std::string& /* api_key */ = "") {
    std::vector<std::string> argv;
    argv.push_back(exe_path.empty() ? "./warpgrid" : exe_path);
    argv.push_back("--model");
    argv.push_back(validated_model_path);
    argv.push_back("--port");
    argv.push_back(std::to_string(std::clamp(port, 1, 65535)));

    if (dashboard_enabled) {
        argv.push_back("--dashboard");
    }
    if (!models_dir.empty()) {
        argv.push_back("--models-dir");
        argv.push_back(models_dir);
    }
    argv.push_back("--control-mode");
    argv.push_back(cfg.mode == "expert" ? "expert" : "auto");
    if (cfg.cpu_threads > 0) {
        argv.push_back("--cpu-threads");
        argv.push_back(std::to_string(std::clamp(cfg.cpu_threads, 1, 256)));
    }
    if (cfg.decode_threads > 0) {
        argv.push_back("--decode-threads");
        argv.push_back(std::to_string(std::clamp(cfg.decode_threads, 1, 256)));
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
        if (cfg.vk_prefill_min_t > 0) {
            argv.push_back("--vk-prefill-min-t");
            argv.push_back(std::to_string(std::clamp(cfg.vk_prefill_min_t, 1, 8192)));
        }
    }
    if (cfg.kv_type == "q8") {
        argv.push_back("--kv-q8");
    } else if (cfg.kv_type == "q4") {
        argv.push_back("--kv-int4");
    }
    if (cfg.prewarm_mmap) {
        argv.push_back("--prewarm-mmap");
    } else {
        argv.push_back("--no-prewarm-mmap");
    }
    if (cfg.spec_ngram) {
        argv.push_back("--spec-ngram");
    }
    if (cfg.turbo_max) {
        argv.push_back("--turbo-max");
    }
    if (!cfg.ssd_cache_dir.empty()) {
        argv.push_back("--ssd-cache");
        argv.push_back(cfg.ssd_cache_dir);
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
        ",\"decode_threads\":" + std::to_string(cfg.decode_threads) +
        ",\"cpu_pin\":" + (cfg.cpu_pin ? "true" : "false") +
        ",\"use_vulkan\":" + (cfg.use_vulkan ? "true" : "false") +
        ",\"vulkan_device\":" + json::escape_str(cfg.vulkan_device) +
        ",\"vulkan_devices\":" + json::escape_str(cfg.vulkan_devices) +
        ",\"vk_prefill_min_t\":" + std::to_string(cfg.vk_prefill_min_t) +
        ",\"kv_type\":" + json::escape_str(cfg.kv_type) +
        ",\"prewarm_mmap\":" + (cfg.prewarm_mmap ? "true" : "false") +
        ",\"spec_ngram\":" + (cfg.spec_ngram ? "true" : "false") +
        ",\"turbo_max\":" + (cfg.turbo_max ? "true" : "false") +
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
        if (root.contains("decode_threads") && root["decode_threads"].is_number()) {
            out_cfg.decode_threads = std::clamp(root["decode_threads"].as_int(), 0, 512);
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
        if (root.contains("vk_prefill_min_t") && root["vk_prefill_min_t"].is_number()) {
            out_cfg.vk_prefill_min_t = std::clamp(root["vk_prefill_min_t"].as_int(), 0, 8192);
        }
        if (root.contains("kv_type") && root["kv_type"].is_string()) {
            std::string kt = root["kv_type"].as_str();
            if (kt == "q8" || kt == "q4" || kt == "f16") {
                out_cfg.kv_type = kt;
            }
        }
        if (root.contains("prewarm_mmap") && root["prewarm_mmap"].is_bool()) {
            out_cfg.prewarm_mmap = root["prewarm_mmap"].as_bool();
        }
        if (root.contains("spec_ngram") && root["spec_ngram"].is_bool()) {
            out_cfg.spec_ngram = root["spec_ngram"].as_bool();
        }
        if (root.contains("turbo_max") && root["turbo_max"].is_bool()) {
            out_cfg.turbo_max = root["turbo_max"].as_bool();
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
