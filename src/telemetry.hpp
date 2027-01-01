#pragma once
#include "cache_reclaim.hpp"
#include "json.hpp"
#include "memory_budget.hpp"
#include "runtime_profile.hpp"
#include "stress_guard.hpp"
#include "win32_compat.hpp"
#ifndef _WIN32
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
#include <cpuid.h>
#endif
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif
#if defined(WARPGRID_ROCM) && !defined(WARPGRID_NO_CUDA)
#include <hip/hip_runtime.h>
#elif !defined(WARPGRID_NO_CUDA) && !defined(WARPGRID_METAL)
#include <cuda_runtime.h>
#endif

namespace ink {

struct SlotTelemetry {
    int slot_id = 0;
    uint64_t req_id = 0;
    bool active = false;
    int pos = 0;
    int cached_tokens = 0;
    int generated = 0;
    bool dflash2_active = false;
    std::string elastic_mode;
    int elastic_k = 0;
    float temperature = 0.0f;
    std::string parse_mode;
    size_t tool_buf_bytes = 0;
    std::string recent_text;
};

inline std::string trim_utf8_tail(const std::string& s, size_t max_bytes = 256) {
    size_t start = (s.size() > max_bytes) ? (s.size() - max_bytes) : 0;
    while (start < s.size() && (static_cast<unsigned char>(s[start]) & 0xC0) == 0x80) {
        ++start;
    }
    std::string out;
    out.reserve(s.size() - start);
    for (size_t i = start; i < s.size(); ) {
        unsigned char b0 = static_cast<unsigned char>(s[i]);
        if (b0 < 0x80) {
            out.push_back(static_cast<char>(b0));
            ++i;
        } else if (b0 >= 0xC2 && b0 <= 0xDF) {
            if (i + 1 >= s.size()) break;
            unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
            if ((b1 & 0xC0) == 0x80) {
                out.append(s, i, 2);
                i += 2;
            } else {
                ++i;
            }
        } else if (b0 >= 0xE0 && b0 <= 0xEF) {
            if (i + 2 >= s.size()) break;
            unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
            unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
            bool valid = ((b1 & 0xC0) == 0x80) && ((b2 & 0xC0) == 0x80) &&
                         !(b0 == 0xE0 && b1 < 0xA0) &&
                         !(b0 == 0xED && b1 >= 0xA0);
            if (valid) {
                out.append(s, i, 3);
                i += 3;
            } else {
                ++i;
            }
        } else if (b0 >= 0xF0 && b0 <= 0xF4) {
            if (i + 3 >= s.size()) break;
            unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
            unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
            unsigned char b3 = static_cast<unsigned char>(s[i + 3]);
            bool valid = ((b1 & 0xC0) == 0x80) && ((b2 & 0xC0) == 0x80) && ((b3 & 0xC0) == 0x80) &&
                         !(b0 == 0xF0 && b1 < 0x90) &&
                         !(b0 == 0xF4 && b1 >= 0x90);
            if (valid) {
                out.append(s, i, 4);
                i += 4;
            } else {
                ++i;
            }
        } else {
            ++i;
        }
    }
    return out;
}

inline std::string format_log_snippet(const std::string& s, size_t max_bytes = 160) {
    std::string tail = trim_utf8_tail(s, max_bytes);
    std::string out;
    out.reserve(tail.size());
    for (unsigned char c : tail) {
        if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20 || c == 0x7F) out += '?';
        else out.push_back(static_cast<char>(c));
    }
    return out;
}

struct RequestSpan {
    uint64_t req_id = 0;
    std::string request_id;
    std::string model;
    int slot_id = -1;
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int completion_tokens = 0;
    double ttft_ms = 0.0;
    double total_ms = 0.0;
    double gen_tok_per_sec = 0.0;
    double spec_mean_a = 0.0;
    bool dflash2_active = false;
    std::string finish_reason;
    bool cancelled = false;
    std::string error;
    uint64_t start_unix_ns = 0;
    uint64_t end_unix_ns = 0;
};

struct ParsedHttpUrl {
    bool valid = false;
    std::string host;
    int port = 80;
    std::string path = "/v1/traces";
};

inline uint64_t now_unix_ns() {
    auto now = std::chrono::system_clock::now().time_since_epoch();
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
}

inline ParsedHttpUrl parse_http_url(const std::string& url) {
    ParsedHttpUrl out;
    const std::string prefix = "http://";
    if (url.rfind(prefix, 0) != 0) return out;
    std::string rest = url.substr(prefix.size());
    if (rest.empty()) return out;

    size_t slash = rest.find('/');
    std::string hostport = (slash == std::string::npos) ? rest : rest.substr(0, slash);
    std::string path = (slash == std::string::npos) ? "" : rest.substr(slash);

    if (hostport.empty()) return out;
    if (hostport[0] == '[') {
        size_t close = hostport.find(']');
        if (close == std::string::npos || close <= 1) return out;
        out.host = hostport.substr(1, close - 1);
        std::string tail = hostport.substr(close + 1);
        if (tail.empty()) {
            out.port = 80;
        } else if (tail[0] == ':' && tail.size() > 1) {
            try {
                int p = std::stoi(tail.substr(1));
                if (p <= 0 || p > 65535) return out;
                out.port = p;
            } catch (...) {
                return out;
            }
        } else {
            return out;
        }
    } else {
        size_t colon = hostport.rfind(':');
        if (colon != std::string::npos) {
            out.host = hostport.substr(0, colon);
            std::string pstr = hostport.substr(colon + 1);
            if (pstr.empty()) return out;
            try {
                int p = std::stoi(pstr);
                if (p <= 0 || p > 65535) return out;
                out.port = p;
            } catch (...) {
                return out;
            }
        } else {
            out.host = hostport;
            out.port = 80;
        }
    }

    if (out.host.empty()) return out;
    out.path = (path.empty() || path == "/") ? "/v1/traces" : path;
    out.valid = true;
    return out;
}

struct RequestLogEntry {
    int64_t ts_ms = 0;
    std::string req_id;
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int completion_tokens = 0;
    double ttft_ms = 0.0;
    double total_ms = 0.0;
    double decode_tps = 0.0;
    double mean_a = 0.0;
    std::string finish_reason;
    bool cancelled = false;
    std::string error;
};

struct ThroughputSample {
    int64_t ts_ms = 0;
    double tok_per_sec = 0.0;
    double tokens = 0.0;
    double elapsed_s = 0.0;
};

// Best host SIMD ISA available at runtime (startup only).
inline std::string detect_cpu_isa() {
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
    __builtin_cpu_init();
    unsigned a = 0, b = 0, c = 0, d = 0;
    const bool avx512_vnni = __get_cpuid_count(7, 0, &a, &b, &c, &d) && (c & (1u << 11));
    const bool avx_vnni = __get_cpuid_count(7, 1, &a, &b, &c, &d) && (a & (1u << 4));
    if (__builtin_cpu_supports("avx512f") && avx512_vnni) return "AVX-512 VNNI";
    if (__builtin_cpu_supports("avx2") && avx_vnni) return "AVX-VNNI";
    if (__builtin_cpu_supports("avx2")) return "AVX2";
    if (__builtin_cpu_supports("sse4.2")) return "SSE4.2";
    return "Scalar";
#elif defined(__aarch64__) || defined(__ARM_NEON)
    return "NEON";
#else
    return "Scalar";
#endif
}

// Poll-only (called from /status and /metrics, never during inference). 0 on non-Linux hosts.
inline bool read_host_memory_mib(double& total_mib, double& avail_mib) {
#if defined(__linux__)
    return parse_meminfo_file("/proc/meminfo", total_mib, avail_mib);
#elif defined(__APPLE__)
    uint64_t memsize = 0;
    size_t sz = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &sz, nullptr, 0) != 0 || memsize == 0) {
        total_mib = avail_mib = 0.0;
        return false;
    }
    mach_port_t host = mach_host_self();
    vm_size_t page_size = 0;
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    kern_return_t kr_ps = host_page_size(host, &page_size);
    kern_return_t kr_vm = host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count);
    mach_port_deallocate(mach_task_self(), host);
    if (kr_ps != KERN_SUCCESS || kr_vm != KERN_SUCCESS) {
        total_mib = avail_mib = 0.0;
        return false;
    }
    uint64_t avail_pages = static_cast<uint64_t>(vm.free_count) +
                           static_cast<uint64_t>(vm.inactive_count);
    total_mib = static_cast<double>(memsize) / (1024.0 * 1024.0);
    avail_mib = static_cast<double>(avail_pages) * static_cast<double>(page_size) / (1024.0 * 1024.0);
    if (avail_mib > total_mib) avail_mib = total_mib;
    return true;
#else
    total_mib = 0.0;
    avail_mib = 0.0;
    return false;
#endif
}

struct GpuMemoryInfo {
    bool available = false;
    bool process_budget = false;
    uint64_t vram_used_bytes = 0;
    uint64_t vram_total_bytes = 0;
    uint64_t gtt_used_bytes = 0;
    uint64_t gtt_total_bytes = 0;
};

struct ExpertPoolStatusNode {
    std::string address;
    std::string role = "peer";
    std::string backend = "unknown";
    std::string status = "offline";
    int32_t layer_start = 0;
    int32_t layer_end = -1;
    uint64_t gpu_mem_used_bytes = 0;
    uint64_t gpu_mem_total_bytes = 0;
    double bw_gbps = 0.0;
    uint64_t remote_hits = 0;
    uint64_t local_fallbacks = 0;
    uint64_t timeouts = 0;
    uint64_t reconnects = 0;
    uint64_t late_replies_dropped = 0;
    double exposed_wait_ms_ema = 0.0;
};

struct ExpertPoolStatusSnapshot {
    uint32_t online_peers = 0;
    uint32_t degraded_peers = 0;
    uint32_t offline_peers = 0;
    uint32_t total_peers = 0;
    uint64_t peers_gpu_mem_used_bytes = 0;
    uint64_t peers_gpu_mem_total_bytes = 0;
    double cluster_bw_gbps = 0.0;
    uint64_t remote_hits = 0;
    uint64_t local_fallbacks = 0;
    uint64_t timeouts = 0;
    uint64_t reconnects = 0;
    uint64_t late_replies_dropped = 0;
    double exposed_wait_ms_ema = 0.0;
    std::string wire_quant_mode = "none";
    uint64_t wire_bytes_raw = 0;
    uint64_t wire_bytes_sent = 0;
    uint64_t udp_fec_frames_sent = 0;
    uint64_t udp_fec_frames_recv = 0;
    uint64_t udp_fec_recoveries = 0;
    uint64_t udp_fec_tcp_fallbacks = 0;
    uint64_t hedge_sends = 0;
    uint64_t hedge_wins = 0;
    uint64_t hedge_dedup_drops = 0;
    double primary_rtt_ema_ms = 0.0;
    double hedge_rtt_ema_ms = 0.0;
    std::vector<ExpertPoolStatusNode> peers;
};

struct PipelineParallelStatusNode {
    uint32_t rank = 0;
    std::string role = "head";
    std::string endpoint = "local";
    std::string backend = "unknown";
    int32_t layer_start = 0;
    int32_t layer_end = -1;
    int32_t layer_count = 0;
    uint32_t tp_size = 1;
    std::string status = "READY";
    uint64_t gpu_mem_used_bytes = 0;
    uint64_t gpu_mem_total_bytes = 0;
    uint64_t handoffs = 0;
    uint64_t bytes_tx = 0;
    uint64_t bytes_rx = 0;
    double rtt_ema_ms = 0.0;
    uint64_t fallbacks = 0;
};

struct PipelineParallelStatusSnapshot {
    std::string split_mode = "dense";
    uint32_t stage_count = 0;
    uint32_t ready_stages = 0;
    uint32_t fallback_stages = 0;
    uint32_t total_layers = 0;
    uint64_t cluster_gpu_mem_used_bytes = 0;
    uint64_t cluster_gpu_mem_total_bytes = 0;
    uint64_t total_handoffs = 0;
    uint64_t activations_sent = 0;
    uint64_t activations_recv = 0;
    uint64_t total_bytes_tx = 0;
    uint64_t total_bytes_rx = 0;
    uint64_t total_fallbacks = 0;
    double stage_rtt_ema_ms = 0.0;
    uint64_t pp_spec_rounds = 0;
    uint64_t pp_spec_drafted = 0;
    uint64_t pp_spec_accepted = 0;
    double pp_spec_rtt_amortization = 0.0;
    uint64_t pp_microbatch_steps = 0;
    double pp_microbatch_overlap_ms = 0.0;
    std::string wire_quant_mode = "none";
    uint64_t wire_bytes_raw = 0;
    uint64_t wire_bytes_sent = 0;
    uint64_t hedge_sends = 0;
    uint64_t hedge_wins = 0;
    uint64_t hedge_dedup_drops = 0;
    double primary_rtt_ema_ms = 0.0;
    double hedge_rtt_ema_ms = 0.0;
    uint64_t udp_fec_frames_sent = 0;
    uint64_t udp_fec_frames_recv = 0;
    uint64_t udp_fec_recoveries = 0;
    uint64_t udp_fec_tcp_fallbacks = 0;
    std::vector<PipelineParallelStatusNode> nodes;
};

using GpuMemoryQueryFn = bool (*)(GpuMemoryInfo&);

inline std::atomic<GpuMemoryQueryFn>& gpu_memory_query_provider() {
    static std::atomic<GpuMemoryQueryFn> fn{nullptr};
    return fn;
}

inline void set_gpu_memory_query_provider(GpuMemoryQueryFn fn) {
    gpu_memory_query_provider().store(fn, std::memory_order_release);
}

inline bool parse_sysfs_u64_file(const std::string& path, uint64_t& out) {
    out = 0;
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return false;
    char buf[64] = {0};
    const bool got = (std::fgets(buf, sizeof(buf), f) != nullptr);
    std::fclose(f);
    if (!got) return false;
    char* p = buf;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p < '0' || *p > '9') return false;
    errno = 0;
    char* end = nullptr;
    unsigned long long val = std::strtoull(p, &end, 10);
    if (errno == ERANGE || end == p) return false;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
    if (*end != '\0') return false;
    out = static_cast<uint64_t>(val);
    return true;
}

inline bool read_drm_gtt_memory_bytes(const std::string& drm_root,
                                      const std::string& pci_prefix,
                                      uint64_t& gtt_used_bytes,
                                      uint64_t& gtt_total_bytes) {
    gtt_used_bytes = 0;
    gtt_total_bytes = 0;
    std::error_code ec;
    if (!std::filesystem::exists(drm_root, ec) || !std::filesystem::is_directory(drm_root, ec)) {
        return false;
    }
    std::vector<std::string> card_names;
    for (const auto& entry : std::filesystem::directory_iterator(drm_root, ec)) {
        if (ec) break;
        const std::string name = entry.path().filename().string();
        if (name.rfind("card", 0) != 0 || name.size() <= 4) continue;
        if (name.find('-') != std::string::npos) continue;
        bool all_digits = true;
        for (size_t i = 4; i < name.size(); ++i) {
            if (name[i] < '0' || name[i] > '9') {
                all_digits = false;
                break;
            }
        }
        if (!all_digits) continue;
        card_names.push_back(name);
    }
    std::sort(card_names.begin(), card_names.end());
    uint64_t fallback_total = 0;
    uint64_t fallback_used = 0;
    for (const auto& name : card_names) {
        const std::filesystem::path dev_dir = std::filesystem::path(drm_root) / name / "device";
        uint64_t tot = 0, used = 0;
        if (!parse_sysfs_u64_file((dev_dir / "mem_info_gtt_total").string(), tot) || tot == 0) continue;
        (void)parse_sysfs_u64_file((dev_dir / "mem_info_gtt_used").string(), used);
        if (fallback_total == 0) {
            fallback_total = tot;
            fallback_used = used;
        }
        if (!pci_prefix.empty()) {
            std::ifstream ue(dev_dir / "uevent");
            std::string line;
            while (std::getline(ue, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.rfind(pci_prefix, 0) == 0) {
                    gtt_total_bytes = tot;
                    gtt_used_bytes = used;
                    return true;
                }
            }
        }
    }
    if (pci_prefix.empty() && fallback_total > 0) {
        gtt_total_bytes = fallback_total;
        gtt_used_bytes = fallback_used;
        return true;
    }
    return false;
}

inline bool read_gpu_memory_info(GpuMemoryInfo& out) {
    out = GpuMemoryInfo{};
    if (auto fn = gpu_memory_query_provider().load(std::memory_order_acquire)) {
        if (fn(out) && (out.vram_total_bytes > 0 || out.gtt_total_bytes > 0)) {
            out.available = true;
            return true;
        }
        out = GpuMemoryInfo{};
        return false;
    }
#if defined(WARPGRID_ROCM) && !defined(WARPGRID_NO_CUDA)
    size_t free_b = 0, total_b = 0;
    if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b > 0) {
        out.vram_total_bytes = static_cast<uint64_t>(total_b);
        out.vram_used_bytes = (total_b >= free_b) ? static_cast<uint64_t>(total_b - free_b) : 0;
        out.available = true;
    } else {
        (void)hipGetLastError();
    }
#if defined(__linux__)
    std::string pci_prefix;
    int dev = 0;
    hipDeviceProp_t prop{};
    if (hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&prop, dev) == hipSuccess) {
        char buf[40];
        std::snprintf(buf, sizeof(buf), "PCI_SLOT_NAME=%04x:%02x:%02x.",
                      prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
        pci_prefix = buf;
    } else {
        (void)hipGetLastError();
    }
    if (read_drm_gtt_memory_bytes("/sys/class/drm", pci_prefix, out.gtt_used_bytes, out.gtt_total_bytes) &&
        out.gtt_total_bytes > 0) {
        out.available = true;
    }
#endif
    return out.available;
#elif !defined(WARPGRID_NO_CUDA) && !defined(WARPGRID_METAL)
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0) {
        out.vram_total_bytes = static_cast<uint64_t>(total_b);
        out.vram_used_bytes = (total_b >= free_b) ? static_cast<uint64_t>(total_b - free_b) : 0;
        out.available = true;
        return true;
    }
    (void)cudaGetLastError();
    return false;
#else
    return false;
#endif
}

inline std::string sanitize_checkpoint_basename(const std::string& model_path) {
    std::string p = model_path;
    while (!p.empty() && (p.back() == '/' || p.back() == '\\')) p.pop_back();
    if (p.empty()) return "";
    const size_t sep = p.find_last_of("/\\");
    std::string base = (sep == std::string::npos) ? p : p.substr(sep + 1);
    if (base == "." || base == "..") return "";
    std::string out;
    out.reserve(base.size());
    for (unsigned char c : base) {
        if (c < 0x20 || c == 0x7F) continue;
        out.push_back(static_cast<char>(c));
    }
    while (!out.empty() && (out.front() == ' ' || out.front() == '\t')) out.erase(out.begin());
    while (!out.empty() && (out.back() == ' ' || out.back() == '\t')) out.pop_back();
    return out;
}

inline std::string resolve_dashboard_model_name(const std::string& served_name,
                                                bool served_name_explicit,
                                                const std::string& model_path) {
    if (served_name_explicit && !served_name.empty()) {
        return served_name;
    }
    const std::string ckpt = sanitize_checkpoint_basename(model_path);
    if (!ckpt.empty()) {
        return ckpt;
    }
    return served_name;
}

// Nearest-rank percentile (p in [0,1]); sorts `v` in place. 0 for an empty sample.
inline double percentile_nearest_rank(std::vector<double>& v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double rank = std::ceil(std::clamp(p, 0.0, 1.0) * (double)v.size());
    size_t idx = rank < 1.0 ? 0 : std::min(v.size() - 1, (size_t)rank - 1);
    return v[idx];
}

// Prometheus label value escaping (\, ", newline) with other control bytes dropped.
inline std::string prom_label_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c < 0x20 || c == 0x7F) continue;
        else out.push_back(static_cast<char>(c));
    }
    return out;
}

// Backends that implement `fill_runtime_profile(RuntimeProfile&) const` report their profile;
// others (e.g. Metal / ROCm today) keep defaults. Host-side fields are filled here.
template <typename ModelT>
RuntimeProfile collect_runtime_profile(const ModelT& model) {
    RuntimeProfile p;
    if constexpr (requires { model.fill_runtime_profile(p); }) {
        model.fill_runtime_profile(p);
    }
    if (p.cpu_isa.empty()) p.cpu_isa = detect_cpu_isa();
    return p;
}

struct ColdMoeRankEntry {
    int32_t rank = 0;
    std::string hostname;
    bool available = false;
    bool active = false;
    bool stale = false;
    uint64_t total_expert_calls = 0;
    uint64_t vram_hits = 0;
    uint64_t cpu_executions = 0;
    uint64_t pcie_streams = 0;
    uint64_t vram_promotions = 0;
    uint64_t ram_lru_misses = 0;
    uint64_t lfu_decays = 0;
    uint64_t ghost_hits = 0;
    uint64_t scan_rejections = 0;
    uint64_t metal_hits = 0;
    uint64_t metal_misses = 0;
    uint64_t metal_evictions = 0;
    uint64_t nvme_bytes_read = 0;
    uint64_t graph_replays = 0;
    uint64_t graph_replays_suppressed = 0;
    uint64_t graph_segments_resumed = 0;
    uint64_t graph_replay_layers = 0;
};

struct ColdMoeMetrics {
    bool available = false;
    bool active = false;
    uint64_t total_expert_calls = 0;
    uint64_t vram_hits = 0;
    uint64_t cpu_executions = 0;
    uint64_t pcie_streams = 0;
    uint64_t vram_promotions = 0;
    uint64_t ram_lru_misses = 0;
    uint64_t lfu_decays = 0;
    uint64_t ghost_hits = 0;
    uint64_t scan_rejections = 0;
    uint64_t metal_hits = 0;
    uint64_t metal_misses = 0;
    uint64_t metal_evictions = 0;
    uint64_t nvme_bytes_read = 0;
    uint64_t graph_replays = 0;
    uint64_t graph_replays_suppressed = 0;
    uint64_t graph_segments_resumed = 0;
    uint64_t graph_replay_layers = 0;
    std::vector<ColdMoeRankEntry> ranks;

    template<class Stats>
    void set_tier_stats(const Stats& stats) {
        active = true;
        total_expert_calls = stats.total_expert_calls;
        vram_hits = stats.vram_hits;
        cpu_executions = stats.cpu_executions;
        pcie_streams = stats.pcie_streams;
        vram_promotions = stats.vram_promotions;
        ram_lru_misses = stats.ram_lru_misses;
        lfu_decays = stats.lfu_decays;
        nvme_bytes_read = stats.nvme_bytes_read;
    }
};

inline std::string local_telemetry_hostname() {
    char buf[129] = {0};
#ifdef _WIN32
    ink::win32::ensure_winsock();
#endif
    if (::gethostname(buf, 128) == 0 && buf[0] != '\0') {
        buf[128] = '\0';
        return std::string(buf);
    }
    return "unknown";
}

inline int64_t telemetry_steady_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline CacheStorageRankEntry make_cache_storage_rank_entry(
    int32_t rank, const std::string& hostname, const CacheStorageMetrics& cs) {
    CacheStorageRankEntry e;
    e.rank = rank;
    e.hostname = hostname;
    e.available = cs.available;
    e.stale = false;
    e.disk_free_known = cs.disk_free_known || cs.disk_free_bytes > 0;
    e.rank_cache_dir = cs.rank_cache_dir;
    e.moe_nvme_dir = cs.moe_nvme_dir;
    e.wgrc_files = cs.wgrc_files;
    e.wgrc_bytes = cs.wgrc_bytes;
    e.wgcm_files = cs.wgcm_files;
    e.wgcm_bytes = cs.wgcm_bytes;
    e.total_bytes = cs.total_bytes;
    e.disk_free_bytes = cs.disk_free_bytes;
    e.last_reclaim_files = cs.last_reclaim_files;
    e.last_reclaim_bytes = cs.last_reclaim_bytes;
    e.last_reclaim_tmps = cs.last_reclaim_tmps;
    e.last_reclaim_reason = cs.last_reclaim_reason;
    e.last_reclaim_ts_sec = cs.last_reclaim_ts_sec;
    e.total_reclaimed_files = cs.total_reclaimed_files;
    e.total_reclaimed_bytes = cs.total_reclaimed_bytes;
    return e;
}

inline ColdMoeRankEntry make_cold_moe_rank_entry(
    int32_t rank, const std::string& hostname, const ColdMoeMetrics& cm) {
    ColdMoeRankEntry e;
    e.rank = rank;
    e.hostname = hostname;
    e.available = cm.available;
    e.active = cm.active;
    e.stale = false;
    e.total_expert_calls = cm.total_expert_calls;
    e.vram_hits = cm.vram_hits;
    e.cpu_executions = cm.cpu_executions;
    e.pcie_streams = cm.pcie_streams;
    e.vram_promotions = cm.vram_promotions;
    e.ram_lru_misses = cm.ram_lru_misses;
    e.lfu_decays = cm.lfu_decays;
    e.ghost_hits = cm.ghost_hits;
    e.scan_rejections = cm.scan_rejections;
    e.metal_hits = cm.metal_hits;
    e.metal_misses = cm.metal_misses;
    e.metal_evictions = cm.metal_evictions;
    e.nvme_bytes_read = cm.nvme_bytes_read;
    e.graph_replays = cm.graph_replays;
    e.graph_replays_suppressed = cm.graph_replays_suppressed;
    e.graph_segments_resumed = cm.graph_segments_resumed;
    e.graph_replay_layers = cm.graph_replay_layers;
    return e;
}

namespace tp_telemetry_wire {

constexpr uint32_t kCacheStorageMagic = 0x53434757u;
constexpr uint32_t kColdMoeMagic = 0x4D434757u;
constexpr uint32_t kWireVersion = 1u;
constexpr size_t kMaxWireStringBytes = 4096u;

inline void append_u8(std::vector<uint8_t>& out, uint8_t v) {
    out.push_back(v);
}

inline void append_u16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

inline void append_u32(std::vector<uint8_t>& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}

inline void append_u64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}

inline void append_str(std::vector<uint8_t>& out, const std::string& s) {
    size_t n = std::min(s.size(), kMaxWireStringBytes);
    append_u16(out, static_cast<uint16_t>(n));
    out.insert(out.end(), s.data(), s.data() + n);
}

inline bool read_u8(const uint8_t* data, size_t len, size_t& off, uint8_t& out) {
    if (off + 1u > len) return false;
    out = data[off++];
    return true;
}

inline bool read_u16(const uint8_t* data, size_t len, size_t& off, uint16_t& out) {
    if (off + 2u > len) return false;
    out = static_cast<uint16_t>(data[off]) | (static_cast<uint16_t>(data[off + 1u]) << 8);
    off += 2u;
    return true;
}

inline bool read_u32(const uint8_t* data, size_t len, size_t& off, uint32_t& out) {
    if (off + 4u > len) return false;
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(data[off + (size_t)i]) << (8 * i);
    off += 4u;
    out = v;
    return true;
}

inline bool read_u64(const uint8_t* data, size_t len, size_t& off, uint64_t& out) {
    if (off + 8u > len) return false;
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(data[off + (size_t)i]) << (8 * i);
    off += 8u;
    out = v;
    return true;
}

inline bool read_str(const uint8_t* data, size_t len, size_t& off, std::string& out) {
    uint16_t n = 0;
    if (!read_u16(data, len, off, n)) return false;
    if (n > kMaxWireStringBytes || off + n > len) return false;
    out.assign(reinterpret_cast<const char*>(data + off), n);
    off += n;
    return true;
}

}

inline std::vector<uint8_t> serialize_tp_cache_storage_telemetry(const CacheStorageRankEntry& e) {
    using namespace tp_telemetry_wire;
    std::vector<uint8_t> buf;
    buf.reserve(160u + e.hostname.size() + e.rank_cache_dir.size() + e.moe_nvme_dir.size() + e.last_reclaim_reason.size());
    append_u32(buf, kCacheStorageMagic);
    append_u32(buf, kWireVersion);
    append_u32(buf, static_cast<uint32_t>(e.rank));
    const uint8_t flags = (e.available ? 1u : 0u) |
                          ((e.disk_free_known || e.disk_free_bytes > 0) ? 2u : 0u);
    append_u8(buf, flags);
    append_u64(buf, e.wgrc_files);
    append_u64(buf, e.wgrc_bytes);
    append_u64(buf, e.wgcm_files);
    append_u64(buf, e.wgcm_bytes);
    append_u64(buf, e.total_bytes);
    append_u64(buf, e.disk_free_bytes);
    append_u64(buf, e.last_reclaim_files);
    append_u64(buf, e.last_reclaim_bytes);
    append_u64(buf, e.last_reclaim_tmps);
    append_u64(buf, static_cast<uint64_t>(e.last_reclaim_ts_sec));
    append_u64(buf, e.total_reclaimed_files);
    append_u64(buf, e.total_reclaimed_bytes);
    append_str(buf, e.hostname);
    append_str(buf, e.rank_cache_dir);
    append_str(buf, e.moe_nvme_dir);
    append_str(buf, e.last_reclaim_reason);
    return buf;
}

inline bool deserialize_tp_cache_storage_telemetry(const uint8_t* data, size_t len, CacheStorageRankEntry& out) {
    using namespace tp_telemetry_wire;
    if (!data || len < 13u) return false;
    size_t off = 0;
    uint32_t magic = 0, ver = 0, rank_u = 0;
    uint8_t avail = 0;
    if (!read_u32(data, len, off, magic) || magic != kCacheStorageMagic) return false;
    if (!read_u32(data, len, off, ver) || ver != kWireVersion) return false;
    if (!read_u32(data, len, off, rank_u) || !read_u8(data, len, off, avail)) return false;
    CacheStorageRankEntry e;
    e.rank = static_cast<int32_t>(rank_u);
    e.available = (avail & 1u) != 0u;
    e.disk_free_known = (avail & 2u) != 0u;
    e.stale = false;
    uint64_t ts_u = 0;
    if (!read_u64(data, len, off, e.wgrc_files) ||
        !read_u64(data, len, off, e.wgrc_bytes) ||
        !read_u64(data, len, off, e.wgcm_files) ||
        !read_u64(data, len, off, e.wgcm_bytes) ||
        !read_u64(data, len, off, e.total_bytes) ||
        !read_u64(data, len, off, e.disk_free_bytes) ||
        !read_u64(data, len, off, e.last_reclaim_files) ||
        !read_u64(data, len, off, e.last_reclaim_bytes) ||
        !read_u64(data, len, off, e.last_reclaim_tmps) ||
        !read_u64(data, len, off, ts_u) ||
        !read_u64(data, len, off, e.total_reclaimed_files) ||
        !read_u64(data, len, off, e.total_reclaimed_bytes) ||
        !read_str(data, len, off, e.hostname) ||
        !read_str(data, len, off, e.rank_cache_dir) ||
        !read_str(data, len, off, e.moe_nvme_dir) ||
        !read_str(data, len, off, e.last_reclaim_reason)) {
        return false;
    }
    if (off != len) return false;
    e.last_reclaim_ts_sec = static_cast<int64_t>(ts_u);
    out = std::move(e);
    return true;
}

inline std::vector<uint8_t> serialize_tp_cold_moe_telemetry(const ColdMoeRankEntry& e) {
    using namespace tp_telemetry_wire;
    std::vector<uint8_t> buf;
    buf.reserve(160u + e.hostname.size());
    append_u32(buf, kColdMoeMagic);
    append_u32(buf, kWireVersion);
    append_u32(buf, static_cast<uint32_t>(e.rank));
    append_u8(buf, e.available ? 1u : 0u);
    append_u8(buf, e.active ? 1u : 0u);
    append_u64(buf, e.total_expert_calls);
    append_u64(buf, e.vram_hits);
    append_u64(buf, e.cpu_executions);
    append_u64(buf, e.pcie_streams);
    append_u64(buf, e.vram_promotions);
    append_u64(buf, e.ram_lru_misses);
    append_u64(buf, e.lfu_decays);
    append_u64(buf, e.ghost_hits);
    append_u64(buf, e.scan_rejections);
    append_u64(buf, e.metal_hits);
    append_u64(buf, e.metal_misses);
    append_u64(buf, e.metal_evictions);
    append_u64(buf, e.nvme_bytes_read);
    append_u64(buf, e.graph_replays);
    append_u64(buf, e.graph_replays_suppressed);
    append_u64(buf, e.graph_segments_resumed);
    append_u64(buf, e.graph_replay_layers);
    append_str(buf, e.hostname);
    return buf;
}

inline bool deserialize_tp_cold_moe_telemetry(const uint8_t* data, size_t len, ColdMoeRankEntry& out) {
    using namespace tp_telemetry_wire;
    if (!data || len < 14u) return false;
    size_t off = 0;
    uint32_t magic = 0, ver = 0, rank_u = 0;
    uint8_t avail = 0, active = 0;
    if (!read_u32(data, len, off, magic) || magic != kColdMoeMagic) return false;
    if (!read_u32(data, len, off, ver) || ver != kWireVersion) return false;
    if (!read_u32(data, len, off, rank_u) || !read_u8(data, len, off, avail) || !read_u8(data, len, off, active)) return false;
    ColdMoeRankEntry e;
    e.rank = static_cast<int32_t>(rank_u);
    e.available = (avail != 0u);
    e.active = (active != 0u);
    e.stale = false;
    if (!read_u64(data, len, off, e.total_expert_calls) ||
        !read_u64(data, len, off, e.vram_hits) ||
        !read_u64(data, len, off, e.cpu_executions) ||
        !read_u64(data, len, off, e.pcie_streams) ||
        !read_u64(data, len, off, e.vram_promotions) ||
        !read_u64(data, len, off, e.ram_lru_misses) ||
        !read_u64(data, len, off, e.lfu_decays) ||
        !read_u64(data, len, off, e.ghost_hits) ||
        !read_u64(data, len, off, e.scan_rejections) ||
        !read_u64(data, len, off, e.metal_hits) ||
        !read_u64(data, len, off, e.metal_misses) ||
        !read_u64(data, len, off, e.metal_evictions) ||
        !read_u64(data, len, off, e.nvme_bytes_read) ||
        !read_u64(data, len, off, e.graph_replays) ||
        !read_u64(data, len, off, e.graph_replays_suppressed) ||
        !read_u64(data, len, off, e.graph_segments_resumed) ||
        !read_u64(data, len, off, e.graph_replay_layers) ||
        !read_str(data, len, off, e.hostname)) {
        return false;
    }
    if (off != len) return false;
    out = std::move(e);
    return true;
}

class TpTelemetryAggregator {
    struct WorkerCacheSlot {
        bool reported = false;
        bool forced_stale = false;
        int64_t updated_ms = 0;
        CacheStorageRankEntry entry;
    };
    struct WorkerColdSlot {
        bool reported = false;
        bool forced_stale = false;
        int64_t updated_ms = 0;
        ColdMoeRankEntry entry;
    };

    mutable std::mutex mu_;
    int tp_size_ = 1;
    std::string rank0_hostname_;
    std::vector<WorkerCacheSlot> worker_cache_;
    std::vector<WorkerColdSlot> worker_cold_;

public:
    void configure(int tp_size, std::string rank0_hostname = local_telemetry_hostname()) {
        std::lock_guard<std::mutex> lk(mu_);
        tp_size_ = std::max(1, tp_size);
        rank0_hostname_ = std::move(rank0_hostname);
        worker_cache_.assign(static_cast<size_t>(tp_size_), WorkerCacheSlot{});
        worker_cold_.assign(static_cast<size_t>(tp_size_), WorkerColdSlot{});
    }

    int tp_size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return tp_size_;
    }

    void record_worker_cache_storage(const CacheStorageRankEntry& entry, int64_t now_ms = 0) {
        std::lock_guard<std::mutex> lk(mu_);
        if (entry.rank < 1 || entry.rank >= tp_size_) return;
        auto& slot = worker_cache_[static_cast<size_t>(entry.rank)];
        slot.reported = true;
        slot.forced_stale = false;
        slot.updated_ms = (now_ms > 0) ? now_ms : telemetry_steady_ms();
        slot.entry = entry;
        slot.entry.stale = false;
    }

    void record_worker_cold_moe(const ColdMoeRankEntry& entry, int64_t now_ms = 0) {
        std::lock_guard<std::mutex> lk(mu_);
        if (entry.rank < 1 || entry.rank >= tp_size_) return;
        auto& slot = worker_cold_[static_cast<size_t>(entry.rank)];
        slot.reported = true;
        slot.forced_stale = false;
        slot.updated_ms = (now_ms > 0) ? now_ms : telemetry_steady_ms();
        slot.entry = entry;
        slot.entry.stale = false;
    }

    void mark_worker_stale(int32_t rank) {
        std::lock_guard<std::mutex> lk(mu_);
        if (rank < 1 || rank >= tp_size_) return;
        worker_cache_[static_cast<size_t>(rank)].forced_stale = true;
        worker_cold_[static_cast<size_t>(rank)].forced_stale = true;
    }

    CacheStorageMetrics build_cache_storage(const CacheStorageMetrics& rank0_local,
                                            int64_t now_ms = 0,
                                            int64_t stale_after_ms = 0) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (tp_size_ <= 1) {
            return rank0_local;
        }
        const int64_t ts_now = (now_ms > 0) ? now_ms : telemetry_steady_ms();
        CacheStorageMetrics agg;
        agg.ranks.reserve(static_cast<size_t>(tp_size_));
        agg.ranks.push_back(make_cache_storage_rank_entry(0, rank0_hostname_, rank0_local));

        for (int r = 1; r < tp_size_; ++r) {
            const auto& slot = worker_cache_[static_cast<size_t>(r)];
            if (!slot.reported) {
                CacheStorageRankEntry missing;
                missing.rank = r;
                missing.available = false;
                missing.stale = true;
                agg.ranks.push_back(std::move(missing));
            } else {
                CacheStorageRankEntry e = slot.entry;
                const bool expired = (stale_after_ms > 0 && slot.updated_ms > 0 && (ts_now - slot.updated_ms) > stale_after_ms);
                e.stale = slot.forced_stale || expired;
                agg.ranks.push_back(std::move(e));
            }
        }

        bool have_min_free = false;
        uint64_t min_free = 0;
        uint64_t total_free = 0;
        int64_t best_reclaim_ts = 0;
        bool have_reclaim = false;
        std::vector<std::string> seen_shared_dirs;
        for (const auto& e : agg.ranks) {
            if (!e.available) continue;
            agg.available = true;
            if (agg.rank_cache_dir.empty() && !e.rank_cache_dir.empty()) agg.rank_cache_dir = e.rank_cache_dir;
            if (agg.moe_nvme_dir.empty() && !e.moe_nvme_dir.empty()) agg.moe_nvme_dir = e.moe_nvme_dir;
            bool duplicate_shared_dir = false;
            if (!e.hostname.empty() && (!e.rank_cache_dir.empty() || !e.moe_nvme_dir.empty())) {
                std::string dir_key = e.hostname + '\0' + e.rank_cache_dir + '\0' + e.moe_nvme_dir;
                if (std::find(seen_shared_dirs.begin(), seen_shared_dirs.end(), dir_key) != seen_shared_dirs.end()) {
                    duplicate_shared_dir = true;
                } else {
                    seen_shared_dirs.push_back(std::move(dir_key));
                }
            }
            if (!duplicate_shared_dir) {
                agg.wgrc_files += e.wgrc_files;
                agg.wgrc_bytes += e.wgrc_bytes;
                agg.wgcm_files += e.wgcm_files;
                agg.wgcm_bytes += e.wgcm_bytes;
                agg.total_bytes += e.total_bytes;
                agg.total_reclaimed_files += e.total_reclaimed_files;
                agg.total_reclaimed_bytes += e.total_reclaimed_bytes;
            }
            const bool free_known = e.disk_free_known || e.disk_free_bytes > 0;
            if (free_known) {
                if (!have_min_free || e.disk_free_bytes < min_free) {
                    min_free = e.disk_free_bytes;
                    have_min_free = true;
                }
                if (!duplicate_shared_dir) {
                    total_free += e.disk_free_bytes;
                }
            }
            if ((e.last_reclaim_ts_sec > best_reclaim_ts) ||
                (!have_reclaim && !e.last_reclaim_reason.empty())) {
                best_reclaim_ts = e.last_reclaim_ts_sec;
                have_reclaim = true;
                agg.last_reclaim_files = e.last_reclaim_files;
                agg.last_reclaim_bytes = e.last_reclaim_bytes;
                agg.last_reclaim_tmps = e.last_reclaim_tmps;
                agg.last_reclaim_reason = e.last_reclaim_reason;
                agg.last_reclaim_ts_sec = e.last_reclaim_ts_sec;
            }
        }
        agg.disk_free_known = have_min_free;
        agg.disk_free_bytes = have_min_free ? min_free : 0;
        agg.disk_free_total_bytes = total_free;
        return agg;
    }

    ColdMoeMetrics build_cold_moe(const ColdMoeMetrics& rank0_local,
                                  int64_t now_ms = 0,
                                  int64_t stale_after_ms = 0) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (tp_size_ <= 1) {
            return rank0_local;
        }
        const int64_t ts_now = (now_ms > 0) ? now_ms : telemetry_steady_ms();
        ColdMoeMetrics agg;
        agg.ranks.reserve(static_cast<size_t>(tp_size_));
        agg.ranks.push_back(make_cold_moe_rank_entry(0, rank0_hostname_, rank0_local));

        for (int r = 1; r < tp_size_; ++r) {
            const auto& slot = worker_cold_[static_cast<size_t>(r)];
            if (!slot.reported) {
                ColdMoeRankEntry missing;
                missing.rank = r;
                missing.available = false;
                missing.active = false;
                missing.stale = true;
                agg.ranks.push_back(std::move(missing));
            } else {
                ColdMoeRankEntry e = slot.entry;
                const bool expired = (stale_after_ms > 0 && slot.updated_ms > 0 && (ts_now - slot.updated_ms) > stale_after_ms);
                e.stale = slot.forced_stale || expired;
                agg.ranks.push_back(std::move(e));
            }
        }

        for (const auto& e : agg.ranks) {
            if (e.available) agg.available = true;
            if (e.active) agg.active = true;
            agg.total_expert_calls += e.total_expert_calls;
            agg.vram_hits += e.vram_hits;
            agg.cpu_executions += e.cpu_executions;
            agg.pcie_streams += e.pcie_streams;
            agg.vram_promotions += e.vram_promotions;
            agg.ram_lru_misses += e.ram_lru_misses;
            agg.lfu_decays += e.lfu_decays;
            agg.ghost_hits += e.ghost_hits;
            agg.scan_rejections += e.scan_rejections;
            agg.metal_hits += e.metal_hits;
            agg.metal_misses += e.metal_misses;
            agg.metal_evictions += e.metal_evictions;
            agg.nvme_bytes_read += e.nvme_bytes_read;
            agg.graph_replays += e.graph_replays;
            agg.graph_replays_suppressed += e.graph_replays_suppressed;
            agg.graph_segments_resumed += e.graph_segments_resumed;
            agg.graph_replay_layers += e.graph_replay_layers;
        }
        return agg;
    }
};

template <typename ModelT>
ColdMoeMetrics collect_cold_moe_metrics(const ModelT& model) {
    ColdMoeMetrics cm;
    if constexpr (requires { model.fill_cold_moe_metrics(cm); }) {
        cm.available = true;
        model.fill_cold_moe_metrics(cm);
    }
    return cm;
}

class ServerMetrics {
    std::string model_name_;
    std::string backend_;
    std::string version_;
    int max_slots_;
    int max_seq_len_;
    bool dflash2_enabled_;
    bool otlp_enabled_;
    std::atomic<bool> vision_enabled_{false};
    std::chrono::steady_clock::time_point start_time_;

    mutable std::mutex mu_;
    uint64_t requests_total_ = 0;
    int64_t requests_active_ = 0;
    int64_t requests_pending_ = 0;
    uint64_t requests_cancelled_ = 0;
    uint64_t requests_error_ = 0;
    uint64_t prompt_tokens_total_ = 0;
    uint64_t cached_tokens_total_ = 0;
    uint64_t generated_tokens_total_ = 0;
    uint64_t monotonic_generated_tokens_ = 0;
    uint64_t spec_steps_total_ = 0;
    uint64_t spec_drafted_total_ = 0;
    uint64_t spec_accepted_total_ = 0;
    double ttft_ms_sum_ = 0.0;
    uint64_t ttft_count_ = 0;
    uint64_t decode_tokens_total_ = 0;
    double decode_ms_sum_ = 0.0;
    int kv_blocks_used_ = 0;
    int kv_blocks_total_ = 0;
    std::vector<SlotTelemetry> slots_;
    mutable std::deque<RequestLogEntry> recent_requests_;
    mutable std::deque<ThroughputSample> history_;
    mutable uint64_t last_sample_tokens_ = 0;
    mutable std::chrono::steady_clock::time_point last_sample_time_ = std::chrono::steady_clock::now();
    mutable int64_t last_sample_wall_ms_ = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    mutable uint64_t live_rate_tokens_ = 0;
    mutable std::chrono::steady_clock::time_point live_rate_time_ = std::chrono::steady_clock::now();
    mutable double live_tok_per_sec_ = 0.0;
    std::unordered_map<uint64_t, int> req_observed_tokens_;
    std::deque<uint64_t> req_observed_order_;
    RuntimeProfile profile_;
    bool profile_set_ = false;
    ColdMoeMetrics cold_moe_;
    CacheStorageMetrics cache_storage_;
    std::string model_display_name_;
    std::function<bool(GpuMemoryInfo&)> gpu_mem_sampler_;
    std::function<bool(ExpertPoolStatusSnapshot&)> expert_pool_sampler_;
    std::function<bool(PipelineParallelStatusSnapshot&)> pipeline_parallel_sampler_;
    std::function<bool(StressGuardSnapshot&)> stress_guard_sampler_;

    bool sample_stress_guard(StressGuardSnapshot& out) const {
        std::function<bool(StressGuardSnapshot&)> sampler;
        {
            std::lock_guard<std::mutex> lk(mu_);
            sampler = stress_guard_sampler_;
        }
        if (!sampler) return false;
        return sampler(out);
    }

    bool sample_expert_pool(ExpertPoolStatusSnapshot& out) const {
        std::function<bool(ExpertPoolStatusSnapshot&)> sampler;
        {
            std::lock_guard<std::mutex> lk(mu_);
            sampler = expert_pool_sampler_;
        }
        if (!sampler) return false;
        out = ExpertPoolStatusSnapshot{};
        return sampler(out);
    }

    bool sample_pipeline_parallel(PipelineParallelStatusSnapshot& out) const {
        std::function<bool(PipelineParallelStatusSnapshot&)> sampler;
        {
            std::lock_guard<std::mutex> lk(mu_);
            sampler = pipeline_parallel_sampler_;
        }
        if (!sampler) return false;
        out = PipelineParallelStatusSnapshot{};
        return sampler(out);
    }

    GpuMemoryInfo sample_gpu_memory() const {
        std::function<bool(GpuMemoryInfo&)> sampler;
        {
            std::lock_guard<std::mutex> lk(mu_);
            sampler = gpu_mem_sampler_;
        }
        GpuMemoryInfo info;
        const bool ok = sampler ? sampler(info) : read_gpu_memory_info(info);
        if (!ok) {
            info = GpuMemoryInfo{};
        } else if (info.vram_total_bytes > 0 || info.gtt_total_bytes > 0) {
            info.available = true;
        }
        return info;
    }

    static constexpr size_t kMaxRecentRequests = 64;
    static constexpr size_t kMaxHistorySamples = 720;
    static constexpr size_t kMaxObservedReqs = 256;

    void account_req_tokens_locked(uint64_t req_id, int observed, bool completed = false) {
        if (observed > 0) {
            if (req_id == 0) {
                monotonic_generated_tokens_ += static_cast<uint64_t>(observed);
            } else {
                auto it = req_observed_tokens_.find(req_id);
                if (it == req_observed_tokens_.end()) {
                    req_observed_tokens_.emplace(req_id, observed);
                    monotonic_generated_tokens_ += static_cast<uint64_t>(observed);
                } else if (observed > it->second) {
                    monotonic_generated_tokens_ += static_cast<uint64_t>(observed - it->second);
                    it->second = observed;
                }
            }
        }
        if (completed && req_id != 0) {
            req_observed_order_.push_back(req_id);
            while (req_observed_order_.size() > kMaxObservedReqs) {
                uint64_t old_id = req_observed_order_.front();
                req_observed_order_.pop_front();
                req_observed_tokens_.erase(old_id);
            }
        }
    }

    uint64_t total_observed_tokens_locked() const {
        return monotonic_generated_tokens_;
    }

    // Point-in-time copy of everything /status and /metrics render. Taken under mu_ (plain copies only);
    // all sorting, JSON building and string formatting happen on this copy after mu_ is released.
    struct Snapshot {
        uint64_t requests_total = 0;
        int64_t requests_active = 0;
        int64_t requests_pending = 0;
        uint64_t requests_cancelled = 0;
        uint64_t requests_error = 0;
        uint64_t prompt_tokens_total = 0;
        uint64_t cached_tokens_total = 0;
        uint64_t generated_tokens_total = 0;
        uint64_t spec_steps_total = 0;
        uint64_t spec_drafted_total = 0;
        uint64_t spec_accepted_total = 0;
        double ttft_ms_sum = 0.0;
        uint64_t ttft_count = 0;
        uint64_t decode_tokens_total = 0;
        double decode_ms_sum = 0.0;
        int kv_blocks_used = 0;
        int kv_blocks_total = 0;
        double live_tok_per_sec = 0.0;
        RuntimeProfile profile;
        bool profile_set = false;
        ColdMoeMetrics cold_moe;
        CacheStorageMetrics cache_storage;
        std::string model_display_name;
        std::vector<SlotTelemetry> slots;
        std::vector<ThroughputSample> history;
        std::vector<RequestLogEntry> recent_requests;
    };

    Snapshot snapshot(bool record_sample, bool with_history) const {
        Snapshot s;
        std::unique_lock<std::mutex> lk(mu_);
        if (record_sample) record_throughput_sample_locked();
        s.requests_total = requests_total_;
        s.requests_active = requests_active_;
        s.requests_pending = requests_pending_;
        s.requests_cancelled = requests_cancelled_;
        s.requests_error = requests_error_;
        s.prompt_tokens_total = prompt_tokens_total_;
        s.cached_tokens_total = cached_tokens_total_;
        s.generated_tokens_total = generated_tokens_total_;
        s.spec_steps_total = spec_steps_total_;
        s.spec_drafted_total = spec_drafted_total_;
        s.spec_accepted_total = spec_accepted_total_;
        s.ttft_ms_sum = ttft_ms_sum_;
        s.ttft_count = ttft_count_;
        s.decode_tokens_total = decode_tokens_total_;
        s.decode_ms_sum = decode_ms_sum_;
        s.kv_blocks_used = kv_blocks_used_;
        s.kv_blocks_total = kv_blocks_total_;
        s.live_tok_per_sec = live_tok_per_sec_;
        s.profile = profile_;
        s.profile_set = profile_set_;
        s.cold_moe = cold_moe_;
        s.cache_storage = cache_storage_;
        s.model_display_name = model_display_name_;
        s.slots = slots_;
        s.recent_requests.assign(recent_requests_.begin(), recent_requests_.end());
        if (with_history) s.history.assign(history_.begin(), history_.end());
        lk.unlock();
        return s;
    }

    // Only finite, positive TTFTs count (0 = no first token; +Inf/NaN must never reach JSON/Prometheus).
    static bool valid_ttft(double t) { return std::isfinite(t) && t > 0.0; }

    static void ttft_percentiles(const std::vector<RequestLogEntry>& reqs, double& p50, double& p95) {
        std::vector<double> v;
        v.reserve(reqs.size());
        for (const auto& rq : reqs) {
            if (valid_ttft(rq.ttft_ms)) v.push_back(rq.ttft_ms);
        }
        p50 = percentile_nearest_rank(v, 0.50);
        p95 = percentile_nearest_rank(v, 0.95);
    }

    void record_throughput_sample_locked(bool force = false) const {
        auto now_steady = std::chrono::steady_clock::now();
        double dt_s = std::chrono::duration<double>(now_steady - last_sample_time_).count();
        if (!force && dt_s < 0.8 && !history_.empty()) return;
        uint64_t cur_toks = total_observed_tokens_locked();
        uint64_t delta = (cur_toks >= last_sample_tokens_) ? (cur_toks - last_sample_tokens_) : 0;
        double live_dt = std::chrono::duration<double>(now_steady - live_rate_time_).count();
        if (live_dt >= 0.5) {
            uint64_t live_delta = (cur_toks >= live_rate_tokens_) ? (cur_toks - live_rate_tokens_) : 0;
            live_tok_per_sec_ = static_cast<double>(live_delta) / live_dt;
            live_rate_tokens_ = cur_toks;
            live_rate_time_ = now_steady;
        }
        last_sample_tokens_ = cur_toks;
        last_sample_time_ = now_steady;
        int64_t ts_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        int64_t start_ms = last_sample_wall_ms_;
        if (start_ms <= 0 || start_ms > ts_ms) start_ms = ts_ms;
        last_sample_wall_ms_ = ts_ms;
        int64_t cur_bucket = (ts_ms / 5000) * 5000;
        int64_t cutoff_ts = cur_bucket - 60LL * 60LL * 1000LL;
        while (!history_.empty() && history_.front().ts_ms < cutoff_ts) history_.pop_front();
        int64_t total_ms = ts_ms - start_ms;
        if (total_ms <= 0) {
            if (!history_.empty() && history_.back().ts_ms == cur_bucket) {
                auto& cur = history_.back();
                cur.tokens += static_cast<double>(delta);
                if (cur.elapsed_s > 0.05) cur.tok_per_sec = cur.tokens / cur.elapsed_s;
            } else {
                history_.push_back(ThroughputSample{cur_bucket, 0.0, static_cast<double>(delta), 0.0});
                while (history_.size() > kMaxHistorySamples) history_.pop_front();
            }
            return;
        }
        int64_t first_ms = std::max(start_ms, cutoff_ts);
        if (delta == 0 && (ts_ms - first_ms) > 5000) {
            if (!history_.empty() && history_.back().ts_ms < cur_bucket) {
                history_.back().elapsed_s = 5.0;
                history_.back().tok_per_sec = history_.back().tokens / 5.0;
            }
            first_ms = cur_bucket;
        }
        for (int64_t b = (first_ms / 5000) * 5000; b <= cur_bucket; b += 5000) {
            int64_t seg_start = std::max(first_ms, b);
            int64_t seg_end = std::min(ts_ms, b + 5000);
            if (seg_end <= seg_start) continue;
            double seg_s = static_cast<double>(seg_end - seg_start) / 1000.0;
            double seg_toks = static_cast<double>(delta) *
                (static_cast<double>(seg_end - seg_start) / static_cast<double>(total_ms));
            if (!history_.empty() && history_.back().ts_ms == b) {
                auto& cur = history_.back();
                cur.tokens += seg_toks;
                cur.elapsed_s += seg_s;
                cur.tok_per_sec = (cur.elapsed_s > 0.05) ? (cur.tokens / cur.elapsed_s) : 0.0;
            } else {
                double rate = (seg_s > 0.05) ? (seg_toks / seg_s) : 0.0;
                history_.push_back(ThroughputSample{b, rate, seg_toks, seg_s});
                while (history_.size() > kMaxHistorySamples) history_.pop_front();
            }
        }
    }

public:
    ServerMetrics(std::string model_name, std::string backend, int max_slots,
                  int max_seq_len, bool dflash2_enabled, bool otlp_enabled,
                  std::string version = "")
        : model_name_(std::move(model_name)),
          backend_(std::move(backend)),
          version_(std::move(version)),
          max_slots_(std::max(1, max_slots)),
          max_seq_len_(max_seq_len),
          dflash2_enabled_(dflash2_enabled),
          otlp_enabled_(otlp_enabled),
          start_time_(std::chrono::steady_clock::now()),
          slots_(max_slots_)
    {
        for (int i = 0; i < max_slots_; ++i) slots_[i].slot_id = i;
    }

    void on_enqueue() {
        std::lock_guard<std::mutex> lk(mu_);
        ++requests_pending_;
    }

    void on_requeue() {
        std::lock_guard<std::mutex> lk(mu_);
        if (requests_active_ > 0) --requests_active_;
        ++requests_pending_;
    }

    void on_dequeue() {
        std::lock_guard<std::mutex> lk(mu_);
        if (requests_pending_ > 0) --requests_pending_;
        ++requests_active_;
    }

    void on_request_complete(const RequestSpan& sp, int spec_steps, int spec_drafted, int spec_accepted) {
        std::lock_guard<std::mutex> lk(mu_);
        ++requests_total_;
        if (requests_active_ > 0) --requests_active_;
        if (sp.cancelled) ++requests_cancelled_;
        if (!sp.error.empty()) ++requests_error_;
        prompt_tokens_total_ += (uint64_t)std::max(0, sp.prompt_tokens);
        cached_tokens_total_ += (uint64_t)std::max(0, sp.cached_tokens);
        generated_tokens_total_ += (uint64_t)std::max(0, sp.completion_tokens);
        account_req_tokens_locked(sp.req_id, sp.completion_tokens, true);
        spec_steps_total_ += (uint64_t)std::max(0, spec_steps);
        spec_drafted_total_ += (uint64_t)std::max(0, spec_drafted);
        spec_accepted_total_ += (uint64_t)std::max(0, spec_accepted);
        if (valid_ttft(sp.ttft_ms)) {
            ttft_ms_sum_ += sp.ttft_ms;
            ++ttft_count_;
        }
        double dec_ms = std::max(0.0, sp.total_ms - sp.ttft_ms);
        double req_tps = 0.0;
        if (sp.completion_tokens > 1 && dec_ms > 0.0) {
            decode_tokens_total_ += (uint64_t)(sp.completion_tokens - 1);
            decode_ms_sum_ += dec_ms;
            req_tps = (double)(sp.completion_tokens - 1) / (dec_ms / 1000.0);
        }
        RequestLogEntry entry;
        entry.ts_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        entry.req_id = sp.request_id.empty() ? ("req-" + std::to_string(requests_total_)) : sp.request_id;
        entry.prompt_tokens = sp.prompt_tokens;
        entry.cached_tokens = sp.cached_tokens;
        entry.completion_tokens = sp.completion_tokens;
        entry.ttft_ms = sp.ttft_ms;
        entry.total_ms = sp.total_ms;
        entry.decode_tps = req_tps;
        entry.mean_a = spec_steps > 0 ? (double)(spec_accepted + spec_steps) / (double)spec_steps : 0.0;
        entry.finish_reason = sp.finish_reason;
        entry.cancelled = sp.cancelled;
        entry.error = sp.error;
        recent_requests_.push_front(std::move(entry));
        while (recent_requests_.size() > kMaxRecentRequests) recent_requests_.pop_back();
        record_throughput_sample_locked(true);
    }

    void set_runtime_profile(const RuntimeProfile& p) {
        std::lock_guard<std::mutex> lk(mu_);
        profile_ = p;
        profile_set_ = true;
    }

    void set_stress_guard_sampler(std::function<bool(StressGuardSnapshot&)> fn) {
        std::lock_guard<std::mutex> lk(mu_);
        stress_guard_sampler_ = std::move(fn);
    }

    void update_cold_moe_metrics(const ColdMoeMetrics& cm) {
        std::lock_guard<std::mutex> lk(mu_);
        cold_moe_ = cm;
    }

    void update_cache_storage_metrics(const CacheStorageMetrics& cs) {
        std::lock_guard<std::mutex> lk(mu_);
        cache_storage_ = cs;
    }

    void update_kv_usage(int blocks_used, int blocks_total) {
        std::lock_guard<std::mutex> lk(mu_);
        kv_blocks_used_ = std::max(0, blocks_used);
        kv_blocks_total_ = std::max(0, blocks_total);
    }

    void on_request_error() {
        std::lock_guard<std::mutex> lk(mu_);
        ++requests_total_;
        ++requests_error_;
    }

    int64_t active_requests() const {
        std::lock_guard<std::mutex> lk(mu_);
        return requests_active_ + requests_pending_;
    }

    uint64_t total_requests() const {
        std::lock_guard<std::mutex> lk(mu_);
        return requests_total_;
    }

    void update_slot(const SlotTelemetry& st) {
        std::lock_guard<std::mutex> lk(mu_);
        if (st.slot_id >= 0 && st.slot_id < max_slots_) {
            auto& cur = slots_[st.slot_id];
            bool same_req = cur.active && st.active && st.req_id != 0 && cur.req_id == st.req_id;
            if (st.active && st.generated > 0) {
                account_req_tokens_locked(st.req_id, st.generated);
            }
            std::string prev_mode = same_req ? std::move(cur.parse_mode) : std::string{};
            size_t prev_tool_bytes = same_req ? cur.tool_buf_bytes : 0;
            std::string prev_recent = same_req ? std::move(cur.recent_text) : std::string{};
            cur = st;
            if (same_req) {
                cur.parse_mode = std::move(prev_mode);
                cur.tool_buf_bytes = prev_tool_bytes;
                cur.recent_text = std::move(prev_recent);
            }
            record_throughput_sample_locked();
        }
    }

    void update_slot_stream(int slot_id, uint64_t req_id, const std::string& parse_mode,
                            size_t tool_buf_bytes, const std::string& recent_text) {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot_id >= 0 && slot_id < max_slots_) {
            auto& cur = slots_[slot_id];
            if (cur.active && (req_id == 0 || cur.req_id == req_id)) {
                cur.parse_mode = parse_mode;
                cur.tool_buf_bytes = tool_buf_bytes;
                cur.recent_text = trim_utf8_tail(recent_text, 256);
            }
        }
    }

    void set_vision_enabled(bool enabled) {
        vision_enabled_.store(enabled, std::memory_order_relaxed);
    }

    void set_gpu_memory_sampler(std::function<bool(GpuMemoryInfo&)> fn) {
        std::lock_guard<std::mutex> lk(mu_);
        gpu_mem_sampler_ = std::move(fn);
    }

    void set_expert_pool_sampler(std::function<bool(ExpertPoolStatusSnapshot&)> fn) {
        std::lock_guard<std::mutex> lk(mu_);
        expert_pool_sampler_ = std::move(fn);
    }

    void set_pipeline_parallel_sampler(std::function<bool(PipelineParallelStatusSnapshot&)> fn) {
        std::lock_guard<std::mutex> lk(mu_);
        pipeline_parallel_sampler_ = std::move(fn);
    }

    void set_model_display_name(std::string display_name) {
        std::lock_guard<std::mutex> lk(mu_);
        model_display_name_ = std::move(display_name);
    }

    void clear_slot(int slot_id) {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot_id >= 0 && slot_id < max_slots_) {
            slots_[slot_id] = SlotTelemetry{};
            slots_[slot_id].slot_id = slot_id;
        }
    }

    std::string format_status_json() const {
        double host_total_mib = 0.0, host_avail_mib = 0.0;
        if (!read_host_memory_mib(host_total_mib, host_avail_mib)) host_total_mib = host_avail_mib = 0.0;
        const GpuMemoryInfo gpu_mem = sample_gpu_memory();
        const Snapshot s = snapshot(/*record_sample=*/true, /*with_history=*/true); // mu_ held only here
        double ttft_p50 = 0.0, ttft_p95 = 0.0;
        ttft_percentiles(s.recent_requests, ttft_p50, ttft_p95);
        double uptime_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time_).count();
        double cache_ratio = s.prompt_tokens_total > 0
            ? (double)s.cached_tokens_total / (double)s.prompt_tokens_total : 0.0;
        double accept_ratio = s.spec_drafted_total > 0
            ? (double)s.spec_accepted_total / (double)s.spec_drafted_total : 0.0;
        double mean_a = s.spec_steps_total > 0
            ? (double)(s.spec_accepted_total + s.spec_steps_total) / (double)s.spec_steps_total : 0.0;
        double ttft_avg = s.ttft_count > 0 ? s.ttft_ms_sum / (double)s.ttft_count : 0.0;
        double dec_tps = s.decode_ms_sum > 0.0 ? (double)s.decode_tokens_total / (s.decode_ms_sum / 1000.0) : 0.0;
        double kv_util_pct = s.kv_blocks_total > 0
            ? (100.0 * (double)s.kv_blocks_used / (double)s.kv_blocks_total) : 0.0;

        json::Value root;
        root["version"] = json::Value{json::Value::String, false, 0, version_};
        root["model"] = json::Value{json::Value::String, false, 0, model_name_};
        root["model_display_name"] = json::Value{json::Value::String, false, 0,
            s.model_display_name.empty() ? model_name_ : s.model_display_name};
        root["backend"] = json::Value{json::Value::String, false, 0, backend_};
        root["uptime_s"] = json::Value{json::Value::Number, false, uptime_s};
        root["max_slots"] = json::Value{json::Value::Number, false, (double)max_slots_};
        root["max_seq_len"] = json::Value{json::Value::Number, false, (double)max_seq_len_};
        root["dflash2_enabled"] = json::Value{json::Value::Bool, dflash2_enabled_, 0};
        root["otlp_enabled"] = json::Value{json::Value::Bool, otlp_enabled_, 0};
        root["vision_enabled"] = json::Value{json::Value::Bool, vision_enabled_.load(std::memory_order_relaxed), 0};

        root["requests"]["total"] = json::Value{json::Value::Number, false, (double)s.requests_total};
        root["requests"]["active"] = json::Value{json::Value::Number, false, (double)s.requests_active};
        root["requests"]["pending"] = json::Value{json::Value::Number, false, (double)s.requests_pending};
        root["requests"]["cancelled"] = json::Value{json::Value::Number, false, (double)s.requests_cancelled};
        root["requests"]["error"] = json::Value{json::Value::Number, false, (double)s.requests_error};

        root["tokens"]["prompt_total"] = json::Value{json::Value::Number, false, (double)s.prompt_tokens_total};
        root["tokens"]["cached_total"] = json::Value{json::Value::Number, false, (double)s.cached_tokens_total};
        root["tokens"]["generated_total"] = json::Value{json::Value::Number, false, (double)s.generated_tokens_total};
        root["tokens"]["cache_hit_ratio"] = json::Value{json::Value::Number, false, cache_ratio};

        root["latency"]["ttft_ms_avg"] = json::Value{json::Value::Number, false, ttft_avg};
        root["latency"]["ttft_count"] = json::Value{json::Value::Number, false, (double)s.ttft_count};
        root["latency"]["decode_tok_per_sec"] = json::Value{json::Value::Number, false, dec_tps};
        root["latency"]["live_tok_per_sec"] = json::Value{json::Value::Number, false, s.live_tok_per_sec};
        root["latency"]["ttft_p50_ms"] = json::Value{json::Value::Number, false, ttft_p50};
        root["latency"]["ttft_p95_ms"] = json::Value{json::Value::Number, false, ttft_p95};

        root["host_memory"]["total_mib"] = json::Value{json::Value::Number, false, host_total_mib};
        root["host_memory"]["available_mib"] = json::Value{json::Value::Number, false, host_avail_mib};

        constexpr double kMiB = 1024.0 * 1024.0;
        root["gpu_memory"]["available"] = json::Value{json::Value::Bool, gpu_mem.available, 0};
        root["gpu_memory"]["process_budget"] = json::Value{json::Value::Bool, gpu_mem.process_budget, 0};
        root["gpu_memory"]["vram_used_bytes"] = json::Value{json::Value::Number, false, static_cast<double>(gpu_mem.vram_used_bytes)};
        root["gpu_memory"]["vram_total_bytes"] = json::Value{json::Value::Number, false, static_cast<double>(gpu_mem.vram_total_bytes)};
        root["gpu_memory"]["vram_used_mib"] = json::Value{json::Value::Number, false, static_cast<double>(gpu_mem.vram_used_bytes) / kMiB};
        root["gpu_memory"]["vram_total_mib"] = json::Value{json::Value::Number, false, static_cast<double>(gpu_mem.vram_total_bytes) / kMiB};
        root["gpu_memory"]["gtt_used_bytes"] = json::Value{json::Value::Number, false, static_cast<double>(gpu_mem.gtt_used_bytes)};
        root["gpu_memory"]["gtt_total_bytes"] = json::Value{json::Value::Number, false, static_cast<double>(gpu_mem.gtt_total_bytes)};
        root["gpu_memory"]["gtt_used_mib"] = json::Value{json::Value::Number, false, static_cast<double>(gpu_mem.gtt_used_bytes) / kMiB};
        root["gpu_memory"]["gtt_total_mib"] = json::Value{json::Value::Number, false, static_cast<double>(gpu_mem.gtt_total_bytes) / kMiB};

        {
            const RuntimeProfile& p = s.profile;
            json::Value& rp = root["runtime_profile"];
            auto str = [](const std::string& s) { return json::Value{json::Value::String, false, 0, s}; };
            auto n = [](double v) { return json::Value{json::Value::Number, false, std::isfinite(v) ? v : 0.0}; };
            auto b = [](bool v) { return json::Value{json::Value::Bool, v, 0}; };
            rp["available"] = b(s.profile_set);
            rp["kv_format"] = str(p.kv_format);
            rp["kv_compression_ratio"] = n(p.kv_compression_ratio);
            rp["kv_bytes_per_token"] = n(p.kv_bytes_per_token);
            rp["kv_total_mib"] = n(p.kv_total_mib);
            rp["weight_format"] = str(p.weight_format);
            rp["model_load_s"] = n(p.model_load_s);
            rp["gpu_name"] = str(p.gpu_name);
            rp["vram_total_mib"] = n(p.vram_total_mib);
            rp["low_mem"] = b(p.low_mem);
            rp["hybrid_moe"] = b(p.hybrid_moe);
            rp["unified_memory"] = b(p.unified_memory);
            rp["vram_expert_slots"] = n(p.vram_expert_slots);
            rp["total_experts"] = n(p.total_experts);
            rp["cal_h2d_ms"] = n(p.cal_h2d_ms);
            rp["cal_cpu_m1_ms"] = n(p.cal_cpu_m1_ms);
            rp["cal_cpu_m4_ms"] = n(p.cal_cpu_m4_ms);
            rp["cpu_pcie_threshold"] = n(p.cpu_pcie_threshold);
            rp["parallel_cpu_split"] = b(p.parallel_cpu_split);
            rp["cpu_threads"] = n(p.cpu_threads);
            rp["cpu_isa"] = str(p.cpu_isa);
            rp["prefix_snapshots"] = n(p.prefix_snapshots);
            rp["ssd_cache_enabled"] = b(p.ssd_cache_enabled);
            rp["ssd_cache_dirs"] = n(p.ssd_cache_dirs);
        }

        root["kv_cache"]["blocks_used"] = json::Value{json::Value::Number, false, (double)s.kv_blocks_used};
        root["kv_cache"]["blocks_total"] = json::Value{json::Value::Number, false, (double)s.kv_blocks_total};
        root["kv_cache"]["utilization_pct"] = json::Value{json::Value::Number, false, kv_util_pct};

        {
            StressGuardSnapshot sg{};
            sample_stress_guard(sg);
            json::Value& jsg = root["stress_guard"];
            jsg["enabled"] = json::Value{json::Value::Bool, sg.enabled, 0};
            jsg["throttled"] = json::Value{json::Value::Bool, sg.throttled, 0};
            jsg["thermal_active"] = json::Value{json::Value::Bool, sg.thermal_active, 0};
            jsg["mem_active"] = json::Value{json::Value::Bool, sg.mem_active, 0};
            jsg["temp_c"] = json::Value{json::Value::Number, false, std::isfinite(sg.temp_c) ? sg.temp_c : -1.0};
            jsg["free_mem_gb"] = json::Value{json::Value::Number, false, std::isfinite(sg.free_mem_gb) ? sg.free_mem_gb : -1.0};
            jsg["max_temp_c"] = json::Value{json::Value::Number, false, sg.max_temp_c};
            jsg["min_free_mem_gb"] = json::Value{json::Value::Number, false, sg.min_free_mem_gb};
            jsg["thermal_cooldown_ms"] = json::Value{json::Value::Number, false, static_cast<double>(sg.thermal_cooldown_ms)};
            jsg["thermal_events"] = json::Value{json::Value::Number, false, static_cast<double>(sg.thermal_events)};
            jsg["mem_events"] = json::Value{json::Value::Number, false, static_cast<double>(sg.mem_events)};
        }

        {
            const ColdMoeMetrics& cm = s.cold_moe;
            json::Value& jc = root["cold_moe"];
            jc["available"] = json::Value{json::Value::Bool, cm.available, 0};
            jc["active"] = json::Value{json::Value::Bool, cm.active, 0};
            jc["total_expert_calls"] = json::Value{json::Value::Number, false, (double)cm.total_expert_calls};
            jc["vram_hits"] = json::Value{json::Value::Number, false, (double)cm.vram_hits};
            jc["cpu_executions"] = json::Value{json::Value::Number, false, (double)cm.cpu_executions};
            jc["pcie_streams"] = json::Value{json::Value::Number, false, (double)cm.pcie_streams};
            jc["vram_promotions"] = json::Value{json::Value::Number, false, (double)cm.vram_promotions};
            jc["ram_lru_misses"] = json::Value{json::Value::Number, false, (double)cm.ram_lru_misses};
            jc["lfu_decays"] = json::Value{json::Value::Number, false, (double)cm.lfu_decays};
            jc["ghost_hits"] = json::Value{json::Value::Number, false, (double)cm.ghost_hits};
            jc["scan_rejections"] = json::Value{json::Value::Number, false, (double)cm.scan_rejections};
            jc["metal_hits"] = json::Value{json::Value::Number, false, (double)cm.metal_hits};
            jc["metal_misses"] = json::Value{json::Value::Number, false, (double)cm.metal_misses};
            jc["metal_evictions"] = json::Value{json::Value::Number, false, (double)cm.metal_evictions};
            jc["nvme_bytes_read"] = json::Value{json::Value::Number, false, (double)cm.nvme_bytes_read};
            jc["graph_replays"] = json::Value{json::Value::Number, false, (double)cm.graph_replays};
            jc["graph_replays_suppressed"] = json::Value{json::Value::Number, false, (double)cm.graph_replays_suppressed};
            jc["graph_segments_resumed"] = json::Value{json::Value::Number, false, (double)cm.graph_segments_resumed};
            jc["graph_replay_layers"] = json::Value{json::Value::Number, false, (double)cm.graph_replay_layers};
            if (!cm.ranks.empty()) {
                jc["ranks"].type = json::Value::Array;
                for (const auto& rk : cm.ranks) {
                    json::Value jr;
                    jr["rank"] = json::Value{json::Value::Number, false, (double)rk.rank};
                    jr["hostname"] = json::Value{json::Value::String, false, 0, rk.hostname};
                    jr["available"] = json::Value{json::Value::Bool, rk.available, 0};
                    jr["active"] = json::Value{json::Value::Bool, rk.active, 0};
                    jr["stale"] = json::Value{json::Value::Bool, rk.stale, 0};
                    jr["total_expert_calls"] = json::Value{json::Value::Number, false, (double)rk.total_expert_calls};
                    jr["vram_hits"] = json::Value{json::Value::Number, false, (double)rk.vram_hits};
                    jr["cpu_executions"] = json::Value{json::Value::Number, false, (double)rk.cpu_executions};
                    jr["pcie_streams"] = json::Value{json::Value::Number, false, (double)rk.pcie_streams};
                    jr["vram_promotions"] = json::Value{json::Value::Number, false, (double)rk.vram_promotions};
                    jr["ram_lru_misses"] = json::Value{json::Value::Number, false, (double)rk.ram_lru_misses};
                    jr["lfu_decays"] = json::Value{json::Value::Number, false, (double)rk.lfu_decays};
                    jr["ghost_hits"] = json::Value{json::Value::Number, false, (double)rk.ghost_hits};
                    jr["scan_rejections"] = json::Value{json::Value::Number, false, (double)rk.scan_rejections};
                    jr["metal_hits"] = json::Value{json::Value::Number, false, (double)rk.metal_hits};
                    jr["metal_misses"] = json::Value{json::Value::Number, false, (double)rk.metal_misses};
                    jr["metal_evictions"] = json::Value{json::Value::Number, false, (double)rk.metal_evictions};
                    jr["nvme_bytes_read"] = json::Value{json::Value::Number, false, (double)rk.nvme_bytes_read};
                    jr["graph_replays"] = json::Value{json::Value::Number, false, (double)rk.graph_replays};
                    jr["graph_replays_suppressed"] = json::Value{json::Value::Number, false, (double)rk.graph_replays_suppressed};
                    jr["graph_segments_resumed"] = json::Value{json::Value::Number, false, (double)rk.graph_segments_resumed};
                    jr["graph_replay_layers"] = json::Value{json::Value::Number, false, (double)rk.graph_replay_layers};
                    jc["ranks"].arr.push_back(std::move(jr));
                }
            }
        }

        {
            const CacheStorageMetrics& cs = s.cache_storage;
            json::Value& jcs = root["cache_storage"];
            jcs["available"] = json::Value{json::Value::Bool, cs.available, 0};
            jcs["rank_cache_dir"] = json::Value{json::Value::String, false, 0, cs.rank_cache_dir};
            jcs["moe_nvme_dir"] = json::Value{json::Value::String, false, 0, cs.moe_nvme_dir};
            jcs["wgrc_files"] = json::Value{json::Value::Number, false, (double)cs.wgrc_files};
            jcs["wgrc_bytes"] = json::Value{json::Value::Number, false, (double)cs.wgrc_bytes};
            jcs["wgcm_files"] = json::Value{json::Value::Number, false, (double)cs.wgcm_files};
            jcs["wgcm_bytes"] = json::Value{json::Value::Number, false, (double)cs.wgcm_bytes};
            jcs["total_bytes"] = json::Value{json::Value::Number, false, (double)cs.total_bytes};
            jcs["disk_free_bytes"] = json::Value{json::Value::Number, false, (double)cs.disk_free_bytes};
            jcs["disk_free_known"] = json::Value{json::Value::Bool, cs.disk_free_known || cs.disk_free_bytes > 0, 0};
            if (cs.disk_free_total_bytes > 0 || !cs.ranks.empty()) {
                jcs["disk_free_total_bytes"] = json::Value{json::Value::Number, false, (double)cs.disk_free_total_bytes};
            }
            jcs["last_reclaim_files"] = json::Value{json::Value::Number, false, (double)cs.last_reclaim_files};
            jcs["last_reclaim_bytes"] = json::Value{json::Value::Number, false, (double)cs.last_reclaim_bytes};
            jcs["last_reclaim_tmps"] = json::Value{json::Value::Number, false, (double)cs.last_reclaim_tmps};
            jcs["last_reclaim_reason"] = json::Value{json::Value::String, false, 0, cs.last_reclaim_reason};
            jcs["last_reclaim_ts_sec"] = json::Value{json::Value::Number, false, (double)cs.last_reclaim_ts_sec};
            jcs["total_reclaimed_files"] = json::Value{json::Value::Number, false, (double)cs.total_reclaimed_files};
            jcs["total_reclaimed_bytes"] = json::Value{json::Value::Number, false, (double)cs.total_reclaimed_bytes};
            if (!cs.ranks.empty()) {
                jcs["ranks"].type = json::Value::Array;
                for (const auto& rk : cs.ranks) {
                    json::Value jr;
                    jr["rank"] = json::Value{json::Value::Number, false, (double)rk.rank};
                    jr["hostname"] = json::Value{json::Value::String, false, 0, rk.hostname};
                    jr["available"] = json::Value{json::Value::Bool, rk.available, 0};
                    jr["stale"] = json::Value{json::Value::Bool, rk.stale, 0};
                    jr["rank_cache_dir"] = json::Value{json::Value::String, false, 0, rk.rank_cache_dir};
                    jr["moe_nvme_dir"] = json::Value{json::Value::String, false, 0, rk.moe_nvme_dir};
                    jr["wgrc_files"] = json::Value{json::Value::Number, false, (double)rk.wgrc_files};
                    jr["wgrc_bytes"] = json::Value{json::Value::Number, false, (double)rk.wgrc_bytes};
                    jr["wgcm_files"] = json::Value{json::Value::Number, false, (double)rk.wgcm_files};
                    jr["wgcm_bytes"] = json::Value{json::Value::Number, false, (double)rk.wgcm_bytes};
                    jr["total_bytes"] = json::Value{json::Value::Number, false, (double)rk.total_bytes};
                    jr["disk_free_bytes"] = json::Value{json::Value::Number, false, (double)rk.disk_free_bytes};
                    jr["disk_free_known"] = json::Value{json::Value::Bool, rk.disk_free_known || rk.disk_free_bytes > 0, 0};
                    jr["last_reclaim_files"] = json::Value{json::Value::Number, false, (double)rk.last_reclaim_files};
                    jr["last_reclaim_bytes"] = json::Value{json::Value::Number, false, (double)rk.last_reclaim_bytes};
                    jr["last_reclaim_tmps"] = json::Value{json::Value::Number, false, (double)rk.last_reclaim_tmps};
                    jr["last_reclaim_reason"] = json::Value{json::Value::String, false, 0, rk.last_reclaim_reason};
                    jr["last_reclaim_ts_sec"] = json::Value{json::Value::Number, false, (double)rk.last_reclaim_ts_sec};
                    jr["total_reclaimed_files"] = json::Value{json::Value::Number, false, (double)rk.total_reclaimed_files};
                    jr["total_reclaimed_bytes"] = json::Value{json::Value::Number, false, (double)rk.total_reclaimed_bytes};
                    jcs["ranks"].arr.push_back(std::move(jr));
                }
            }
        }

        root["speculative"]["steps"] = json::Value{json::Value::Number, false, (double)s.spec_steps_total};
        root["speculative"]["drafted"] = json::Value{json::Value::Number, false, (double)s.spec_drafted_total};
        root["speculative"]["accepted"] = json::Value{json::Value::Number, false, (double)s.spec_accepted_total};
        root["speculative"]["accept_ratio"] = json::Value{json::Value::Number, false, accept_ratio};
        root["speculative"]["mean_tokens_per_step"] = json::Value{json::Value::Number, false, mean_a};

        root["history"].type = json::Value::Array;
        for (const auto& hs : s.history) {
            json::Value hv;
            hv["ts_ms"] = json::Value{json::Value::Number, false, (double)hs.ts_ms};
            hv["tok_per_sec"] = json::Value{json::Value::Number, false, hs.tok_per_sec};
            root["history"].arr.push_back(std::move(hv));
        }

        root["recent_requests"].type = json::Value::Array;
        for (const auto& rq : s.recent_requests) {
            json::Value rv;
            rv["ts_ms"] = json::Value{json::Value::Number, false, (double)rq.ts_ms};
            rv["req_id"] = json::Value{json::Value::String, false, 0, rq.req_id};
            rv["prompt_tokens"] = json::Value{json::Value::Number, false, (double)rq.prompt_tokens};
            rv["cached_tokens"] = json::Value{json::Value::Number, false, (double)rq.cached_tokens};
            rv["completion_tokens"] = json::Value{json::Value::Number, false, (double)rq.completion_tokens};
            rv["ttft_ms"] = json::Value{json::Value::Number, false, valid_ttft(rq.ttft_ms) ? rq.ttft_ms : 0.0};
            rv["total_ms"] = json::Value{json::Value::Number, false, rq.total_ms};
            rv["decode_tps"] = json::Value{json::Value::Number, false, rq.decode_tps};
            rv["mean_a"] = json::Value{json::Value::Number, false, rq.mean_a};
            rv["finish_reason"] = json::Value{json::Value::String, false, 0, rq.finish_reason};
            rv["cancelled"] = json::Value{json::Value::Bool, rq.cancelled, 0};
            rv["error"] = json::Value{json::Value::String, false, 0, rq.error};
            root["recent_requests"].arr.push_back(std::move(rv));
        }

        root["slots"].type = json::Value::Array;
        for (const auto& sl : s.slots) {
            json::Value sv;
            sv["slot_id"] = json::Value{json::Value::Number, false, (double)sl.slot_id};
            sv["active"] = json::Value{json::Value::Bool, sl.active, 0};
            sv["pos"] = json::Value{json::Value::Number, false, (double)sl.pos};
            sv["cached_tokens"] = json::Value{json::Value::Number, false, (double)sl.cached_tokens};
            sv["generated"] = json::Value{json::Value::Number, false, (double)sl.generated};
            sv["dflash2_active"] = json::Value{json::Value::Bool, sl.dflash2_active, 0};
            sv["elastic_mode"] = json::Value{json::Value::String, false, 0, sl.elastic_mode.empty() ? std::string("off") : sl.elastic_mode};
            sv["elastic_k"] = json::Value{json::Value::Number, false, (double)sl.elastic_k};
            sv["temperature"] = json::Value{json::Value::Number, false, (double)sl.temperature};
            sv["parse_mode"] = json::Value{json::Value::String, false, 0, sl.parse_mode};
            sv["tool_buf_bytes"] = json::Value{json::Value::Number, false, (double)sl.tool_buf_bytes};
            sv["recent_text"] = json::Value{json::Value::String, false, 0, sl.recent_text};
            root["slots"].arr.push_back(std::move(sv));
        }

        ExpertPoolStatusSnapshot ep_snap;
        if (sample_expert_pool(ep_snap) && ep_snap.total_peers > 0) {
            const uint64_t primary_used = gpu_mem.vram_used_bytes + gpu_mem.gtt_used_bytes;
            const uint64_t primary_total = gpu_mem.vram_total_bytes + gpu_mem.gtt_total_bytes;
            json::Value& jep = root["expert_pool"];
            jep["split_mode"] = json::Value{json::Value::String, false, 0, "moe"};
            json::Value& jt = jep["totals"];
            jt["split_mode"] = json::Value{json::Value::String, false, 0, "moe"};
            jt["online_peers"] = json::Value{json::Value::Number, false, static_cast<double>(ep_snap.online_peers)};
            jt["degraded_peers"] = json::Value{json::Value::Number, false, static_cast<double>(ep_snap.degraded_peers)};
            jt["offline_peers"] = json::Value{json::Value::Number, false, static_cast<double>(ep_snap.offline_peers)};
            jt["total_peers"] = json::Value{json::Value::Number, false, static_cast<double>(ep_snap.total_peers)};
            jt["cluster_gpu_mem_used_bytes"] = json::Value{json::Value::Number, false, static_cast<double>(primary_used + ep_snap.peers_gpu_mem_used_bytes)};
            jt["cluster_gpu_mem_total_bytes"] = json::Value{json::Value::Number, false, static_cast<double>(primary_total + ep_snap.peers_gpu_mem_total_bytes)};
            jt["cluster_bw_gbps"] = json::Value{json::Value::Number, false, ep_snap.cluster_bw_gbps};
            jt["remote_hits"] = json::Value{json::Value::Number, false, static_cast<double>(ep_snap.remote_hits)};
            jt["local_fallbacks"] = json::Value{json::Value::Number, false, static_cast<double>(ep_snap.local_fallbacks)};
            jt["timeouts"] = json::Value{json::Value::Number, false, static_cast<double>(ep_snap.timeouts)};
            jt["reconnects"] = json::Value{json::Value::Number, false, static_cast<double>(ep_snap.reconnects)};
            jt["late_replies_dropped"] = json::Value{json::Value::Number, false, static_cast<double>(ep_snap.late_replies_dropped)};
            jt["exposed_wait_ms_ema"] = json::Value{json::Value::Number, false, ep_snap.exposed_wait_ms_ema};
            jt["wire_quant_mode"] = json::Value{json::Value::String, false, 0,
                ep_snap.wire_quant_mode.empty() ? std::string("none") : ep_snap.wire_quant_mode};
            jt["wire_bytes_raw"] = json::Value{json::Value::Number, false, static_cast<double>(ep_snap.wire_bytes_raw)};
            jt["wire_bytes_sent"] = json::Value{json::Value::Number, false, static_cast<double>(ep_snap.wire_bytes_sent)};
            jt["udp_fec_frames_sent"] = json::Value{json::Value::Number, false, static_cast<double>(ep_snap.udp_fec_frames_sent)};
            jt["udp_fec_frames_recv"] = json::Value{json::Value::Number, false, static_cast<double>(ep_snap.udp_fec_frames_recv)};
            jt["udp_fec_recoveries"] = json::Value{json::Value::Number, false, static_cast<double>(ep_snap.udp_fec_recoveries)};
            jt["udp_fec_tcp_fallbacks"] = json::Value{json::Value::Number, false, static_cast<double>(ep_snap.udp_fec_tcp_fallbacks)};
            jt["hedge_sends"] = json::Value{json::Value::Number, false, static_cast<double>(ep_snap.hedge_sends)};
            jt["hedge_wins"] = json::Value{json::Value::Number, false, static_cast<double>(ep_snap.hedge_wins)};
            jt["hedge_dedup_drops"] = json::Value{json::Value::Number, false, static_cast<double>(ep_snap.hedge_dedup_drops)};
            jt["primary_rtt_ema_ms"] = json::Value{json::Value::Number, false,
                std::isfinite(ep_snap.primary_rtt_ema_ms) ? ep_snap.primary_rtt_ema_ms : 0.0};
            jt["hedge_rtt_ema_ms"] = json::Value{json::Value::Number, false,
                std::isfinite(ep_snap.hedge_rtt_ema_ms) ? ep_snap.hedge_rtt_ema_ms : 0.0};

            jep["nodes"].type = json::Value::Array;
            {
                json::Value pnode;
                pnode["address"] = json::Value{json::Value::String, false, 0, "local"};
                pnode["role"] = json::Value{json::Value::String, false, 0, "primary"};
                pnode["backend"] = json::Value{json::Value::String, false, 0, backend_};
                pnode["status"] = json::Value{json::Value::String, false, 0, "online"};
                pnode["layer_start"] = json::Value{json::Value::Number, false, 0.0};
                pnode["layer_end"] = json::Value{json::Value::Number, false, -1.0};
                pnode["gpu_mem_used_bytes"] = json::Value{json::Value::Number, false, static_cast<double>(primary_used)};
                pnode["gpu_mem_total_bytes"] = json::Value{json::Value::Number, false, static_cast<double>(primary_total)};
                pnode["bw_gbps"] = json::Value{json::Value::Number, false, 0.0};
                pnode["remote_hits"] = json::Value{json::Value::Number, false, 0.0};
                pnode["local_fallbacks"] = json::Value{json::Value::Number, false, static_cast<double>(ep_snap.local_fallbacks)};
                pnode["timeouts"] = json::Value{json::Value::Number, false, 0.0};
                pnode["reconnects"] = json::Value{json::Value::Number, false, 0.0};
                pnode["late_replies_dropped"] = json::Value{json::Value::Number, false, 0.0};
                pnode["exposed_wait_ms_ema"] = json::Value{json::Value::Number, false, ep_snap.exposed_wait_ms_ema};
                jep["nodes"].arr.push_back(std::move(pnode));
            }
            for (const auto& pn : ep_snap.peers) {
                json::Value jn;
                jn["address"] = json::Value{json::Value::String, false, 0, pn.address};
                jn["role"] = json::Value{json::Value::String, false, 0, pn.role};
                jn["backend"] = json::Value{json::Value::String, false, 0, pn.backend};
                jn["status"] = json::Value{json::Value::String, false, 0, pn.status};
                jn["layer_start"] = json::Value{json::Value::Number, false, static_cast<double>(pn.layer_start)};
                jn["layer_end"] = json::Value{json::Value::Number, false, static_cast<double>(pn.layer_end)};
                jn["gpu_mem_used_bytes"] = json::Value{json::Value::Number, false, static_cast<double>(pn.gpu_mem_used_bytes)};
                jn["gpu_mem_total_bytes"] = json::Value{json::Value::Number, false, static_cast<double>(pn.gpu_mem_total_bytes)};
                jn["bw_gbps"] = json::Value{json::Value::Number, false, pn.bw_gbps};
                jn["remote_hits"] = json::Value{json::Value::Number, false, static_cast<double>(pn.remote_hits)};
                jn["local_fallbacks"] = json::Value{json::Value::Number, false, static_cast<double>(pn.local_fallbacks)};
                jn["timeouts"] = json::Value{json::Value::Number, false, static_cast<double>(pn.timeouts)};
                jn["reconnects"] = json::Value{json::Value::Number, false, static_cast<double>(pn.reconnects)};
                jn["late_replies_dropped"] = json::Value{json::Value::Number, false, static_cast<double>(pn.late_replies_dropped)};
                jn["exposed_wait_ms_ema"] = json::Value{json::Value::Number, false, pn.exposed_wait_ms_ema};
                jep["nodes"].arr.push_back(std::move(jn));
            }
        }

        PipelineParallelStatusSnapshot pp_snap;
        if (sample_pipeline_parallel(pp_snap) && pp_snap.stage_count > 0) {
            const uint64_t local_gpu_used = gpu_mem.vram_used_bytes + gpu_mem.gtt_used_bytes;
            const uint64_t local_gpu_total = gpu_mem.vram_total_bytes + gpu_mem.gtt_total_bytes;
            const bool have_live_local_gpu = gpu_mem.available && local_gpu_total > 0u;
            const std::string mode = pp_snap.split_mode.empty() ? std::string("dense") : pp_snap.split_mode;
            json::Value& jpp = root["pipeline_parallel"];
            jpp["split_mode"] = json::Value{json::Value::String, false, 0, mode};
            json::Value& jt = jpp["totals"];
            jt["split_mode"] = json::Value{json::Value::String, false, 0, mode};
            jt["stage_count"] = json::Value{json::Value::Number, false, static_cast<double>(pp_snap.stage_count)};
            jt["ready_stages"] = json::Value{json::Value::Number, false, static_cast<double>(pp_snap.ready_stages)};
            jt["fallback_stages"] = json::Value{json::Value::Number, false, static_cast<double>(pp_snap.fallback_stages)};
            jt["total_layers"] = json::Value{json::Value::Number, false, static_cast<double>(pp_snap.total_layers)};
            jt["total_handoffs"] = json::Value{json::Value::Number, false, static_cast<double>(pp_snap.total_handoffs)};
            jt["activations_sent"] = json::Value{json::Value::Number, false, static_cast<double>(pp_snap.activations_sent)};
            jt["activations_recv"] = json::Value{json::Value::Number, false, static_cast<double>(pp_snap.activations_recv)};
            jt["total_bytes_tx"] = json::Value{json::Value::Number, false, static_cast<double>(pp_snap.total_bytes_tx)};
            jt["total_bytes_rx"] = json::Value{json::Value::Number, false, static_cast<double>(pp_snap.total_bytes_rx)};
            jt["total_fallbacks"] = json::Value{json::Value::Number, false, static_cast<double>(pp_snap.total_fallbacks)};
            jt["stage_rtt_ema_ms"] = json::Value{json::Value::Number, false,
                std::isfinite(pp_snap.stage_rtt_ema_ms) ? pp_snap.stage_rtt_ema_ms : 0.0};
            jt["pp_spec_rounds"] = json::Value{json::Value::Number, false, static_cast<double>(pp_snap.pp_spec_rounds)};
            jt["pp_spec_drafted"] = json::Value{json::Value::Number, false, static_cast<double>(pp_snap.pp_spec_drafted)};
            jt["pp_spec_accepted"] = json::Value{json::Value::Number, false, static_cast<double>(pp_snap.pp_spec_accepted)};
            jt["pp_spec_rtt_amortization"] = json::Value{json::Value::Number, false,
                std::isfinite(pp_snap.pp_spec_rtt_amortization) ? pp_snap.pp_spec_rtt_amortization : 0.0};
            jt["pp_microbatch_steps"] = json::Value{json::Value::Number, false, static_cast<double>(pp_snap.pp_microbatch_steps)};
            jt["pp_microbatch_overlap_ms"] = json::Value{json::Value::Number, false,
                std::isfinite(pp_snap.pp_microbatch_overlap_ms) ? pp_snap.pp_microbatch_overlap_ms : 0.0};
            jt["wire_quant_mode"] = json::Value{json::Value::String, false, 0,
                pp_snap.wire_quant_mode.empty() ? std::string("none") : pp_snap.wire_quant_mode};
            jt["wire_bytes_raw"] = json::Value{json::Value::Number, false, static_cast<double>(pp_snap.wire_bytes_raw)};
            jt["wire_bytes_sent"] = json::Value{json::Value::Number, false, static_cast<double>(pp_snap.wire_bytes_sent)};
            jt["hedge_sends"] = json::Value{json::Value::Number, false, static_cast<double>(pp_snap.hedge_sends)};
            jt["hedge_wins"] = json::Value{json::Value::Number, false, static_cast<double>(pp_snap.hedge_wins)};
            jt["hedge_dedup_drops"] = json::Value{json::Value::Number, false, static_cast<double>(pp_snap.hedge_dedup_drops)};
            jt["primary_rtt_ema_ms"] = json::Value{json::Value::Number, false,
                std::isfinite(pp_snap.primary_rtt_ema_ms) ? pp_snap.primary_rtt_ema_ms : 0.0};
            jt["hedge_rtt_ema_ms"] = json::Value{json::Value::Number, false,
                std::isfinite(pp_snap.hedge_rtt_ema_ms) ? pp_snap.hedge_rtt_ema_ms : 0.0};
            jt["udp_fec_frames_sent"] = json::Value{json::Value::Number, false, static_cast<double>(pp_snap.udp_fec_frames_sent)};
            jt["udp_fec_frames_recv"] = json::Value{json::Value::Number, false, static_cast<double>(pp_snap.udp_fec_frames_recv)};
            jt["udp_fec_recoveries"] = json::Value{json::Value::Number, false, static_cast<double>(pp_snap.udp_fec_recoveries)};
            jt["udp_fec_tcp_fallbacks"] = json::Value{json::Value::Number, false, static_cast<double>(pp_snap.udp_fec_tcp_fallbacks)};

            uint64_t cluster_gpu_used = 0u;
            uint64_t cluster_gpu_total = 0u;
            jpp["nodes"].type = json::Value::Array;
            for (const auto& sn : pp_snap.nodes) {
                const bool use_live_local = (sn.endpoint == "local") && have_live_local_gpu &&
                    (sn.tp_size <= 1u || sn.gpu_mem_total_bytes == 0u || local_gpu_total >= sn.gpu_mem_total_bytes);
                const uint64_t node_used = use_live_local ? local_gpu_used : sn.gpu_mem_used_bytes;
                const uint64_t node_total = use_live_local ? local_gpu_total : sn.gpu_mem_total_bytes;
                if (sn.status == "READY") {
                    cluster_gpu_used += node_used;
                    cluster_gpu_total += node_total;
                }
                json::Value jn;
                jn["stage"] = json::Value{json::Value::Number, false, static_cast<double>(sn.rank)};
                jn["rank"] = json::Value{json::Value::Number, false, static_cast<double>(sn.rank)};
                jn["role"] = json::Value{json::Value::String, false, 0, sn.role};
                jn["endpoint"] = json::Value{json::Value::String, false, 0, sn.endpoint};
                jn["backend"] = json::Value{json::Value::String, false, 0, sn.backend};
                jn["layer_start"] = json::Value{json::Value::Number, false, static_cast<double>(sn.layer_start)};
                jn["layer_end"] = json::Value{json::Value::Number, false, static_cast<double>(sn.layer_end)};
                jn["layer_count"] = json::Value{json::Value::Number, false, static_cast<double>(sn.layer_count)};
                jn["status"] = json::Value{json::Value::String, false, 0, sn.status};
                jn["gpu_mem_used_bytes"] = json::Value{json::Value::Number, false, static_cast<double>(node_used)};
                jn["gpu_mem_total_bytes"] = json::Value{json::Value::Number, false, static_cast<double>(node_total)};
                jn["handoffs"] = json::Value{json::Value::Number, false, static_cast<double>(sn.handoffs)};
                jn["bytes_tx"] = json::Value{json::Value::Number, false, static_cast<double>(sn.bytes_tx)};
                jn["bytes_rx"] = json::Value{json::Value::Number, false, static_cast<double>(sn.bytes_rx)};
                jn["rtt_ema_ms"] = json::Value{json::Value::Number, false,
                    std::isfinite(sn.rtt_ema_ms) ? sn.rtt_ema_ms : 0.0};
                jn["fallbacks"] = json::Value{json::Value::Number, false, static_cast<double>(sn.fallbacks)};
                jpp["nodes"].arr.push_back(std::move(jn));
            }
            if (pp_snap.nodes.empty()) {
                cluster_gpu_used = pp_snap.cluster_gpu_mem_used_bytes;
                cluster_gpu_total = pp_snap.cluster_gpu_mem_total_bytes;
            }
            jt["cluster_gpu_mem_used_bytes"] = json::Value{json::Value::Number, false, static_cast<double>(cluster_gpu_used)};
            jt["cluster_gpu_mem_total_bytes"] = json::Value{json::Value::Number, false, static_cast<double>(cluster_gpu_total)};
        }
        return json::dump(root);
    }

    std::string format_prometheus() const {
        double host_total_mib = 0.0, host_avail_mib = 0.0;
        if (!read_host_memory_mib(host_total_mib, host_avail_mib)) host_total_mib = host_avail_mib = 0.0;
        const GpuMemoryInfo gpu_mem = sample_gpu_memory();
        const Snapshot s = snapshot(/*record_sample=*/false, /*with_history=*/false); // mu_ held only here
        double ttft_p50 = 0.0, ttft_p95 = 0.0;
        ttft_percentiles(s.recent_requests, ttft_p50, ttft_p95);
        double uptime_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time_).count();
        int active_slots = 0;
        int64_t kv_tokens_in_use = 0;
        for (const auto& sl : s.slots) {
            if (sl.active) {
                ++active_slots;
                kv_tokens_in_use += sl.pos;
            }
        }
        double cache_ratio = s.prompt_tokens_total > 0
            ? (double)s.cached_tokens_total / (double)s.prompt_tokens_total : 0.0;
        double accept_ratio = s.spec_drafted_total > 0
            ? (double)s.spec_accepted_total / (double)s.spec_drafted_total : 0.0;
        double mean_a = s.spec_steps_total > 0
            ? (double)(s.spec_accepted_total + s.spec_steps_total) / (double)s.spec_steps_total : 0.0;
        double ttft_avg = s.ttft_count > 0 ? s.ttft_ms_sum / (double)s.ttft_count : 0.0;
        double dec_tps = s.decode_ms_sum > 0.0 ? (double)s.decode_tokens_total / (s.decode_ms_sum / 1000.0) : 0.0;

        std::ostringstream o;
        o << std::fixed << std::setprecision(4);
        o << "# HELP warpgrid_uptime_seconds Server uptime in seconds.\n"
          << "# TYPE warpgrid_uptime_seconds gauge\n"
          << "warpgrid_uptime_seconds " << uptime_s << "\n"
          << "# HELP warpgrid_requests_total Total completed requests.\n"
          << "# TYPE warpgrid_requests_total counter\n"
          << "warpgrid_requests_total " << s.requests_total << "\n"
          << "# HELP warpgrid_requests_active Currently executing requests.\n"
          << "# TYPE warpgrid_requests_active gauge\n"
          << "warpgrid_requests_active " << s.requests_active << "\n"
          << "# HELP warpgrid_pending_requests Queued requests awaiting a free slot.\n"
          << "# TYPE warpgrid_pending_requests gauge\n"
          << "warpgrid_pending_requests " << s.requests_pending << "\n"
          << "# HELP warpgrid_requests_cancelled_total Total client-cancelled requests.\n"
          << "# TYPE warpgrid_requests_cancelled_total counter\n"
          << "warpgrid_requests_cancelled_total " << s.requests_cancelled << "\n"
          << "# HELP warpgrid_requests_errors_total Total failed requests.\n"
          << "# TYPE warpgrid_requests_errors_total counter\n"
          << "warpgrid_requests_errors_total " << s.requests_error << "\n"
          << "# HELP warpgrid_active_slots Currently occupied KV slots.\n"
          << "# TYPE warpgrid_active_slots gauge\n"
          << "warpgrid_active_slots " << active_slots << "\n"
          << "# HELP warpgrid_max_slots Configured maximum concurrent KV slots.\n"
          << "# TYPE warpgrid_max_slots gauge\n"
          << "warpgrid_max_slots " << max_slots_ << "\n"
          << "# HELP warpgrid_kv_tokens_in_use Total KV cache tokens held by active slots.\n"
          << "# TYPE warpgrid_kv_tokens_in_use gauge\n"
          << "warpgrid_kv_tokens_in_use " << kv_tokens_in_use << "\n"
          << "# HELP warpgrid_prompt_tokens_total Total prompt tokens processed.\n"
          << "# TYPE warpgrid_prompt_tokens_total counter\n"
          << "warpgrid_prompt_tokens_total " << s.prompt_tokens_total << "\n"
          << "# HELP warpgrid_prefix_cache_hit_tokens_total Total prompt tokens served from prefix cache.\n"
          << "# TYPE warpgrid_prefix_cache_hit_tokens_total counter\n"
          << "warpgrid_prefix_cache_hit_tokens_total " << s.cached_tokens_total << "\n"
          << "# HELP warpgrid_prefix_cache_hit_ratio Ratio of cached prompt tokens to total prompt tokens.\n"
          << "# TYPE warpgrid_prefix_cache_hit_ratio gauge\n"
          << "warpgrid_prefix_cache_hit_ratio " << cache_ratio << "\n"
          << "# HELP warpgrid_generated_tokens_total Total completion tokens generated.\n"
          << "# TYPE warpgrid_generated_tokens_total counter\n"
          << "warpgrid_generated_tokens_total " << s.generated_tokens_total << "\n"
          << "# HELP warpgrid_spec_steps_total Total speculative verification steps.\n"
          << "# TYPE warpgrid_spec_steps_total counter\n"
          << "warpgrid_spec_steps_total " << s.spec_steps_total << "\n"
          << "# HELP warpgrid_spec_drafted_tokens_total Total speculative tokens drafted.\n"
          << "# TYPE warpgrid_spec_drafted_tokens_total counter\n"
          << "warpgrid_spec_drafted_tokens_total " << s.spec_drafted_total << "\n"
          << "# HELP warpgrid_spec_accepted_tokens_total Total speculative tokens accepted.\n"
          << "# TYPE warpgrid_spec_accepted_tokens_total counter\n"
          << "warpgrid_spec_accepted_tokens_total " << s.spec_accepted_total << "\n"
          << "# HELP warpgrid_spec_accept_ratio Speculative draft token acceptance ratio.\n"
          << "# TYPE warpgrid_spec_accept_ratio gauge\n"
          << "warpgrid_spec_accept_ratio " << accept_ratio << "\n"
          << "# HELP warpgrid_spec_mean_tokens_per_step Mean tokens emitted per speculative step.\n"
          << "# TYPE warpgrid_spec_mean_tokens_per_step gauge\n"
          << "warpgrid_spec_mean_tokens_per_step " << mean_a << "\n"
          << "# HELP warpgrid_ttft_ms_avg Mean time-to-first-token in milliseconds.\n"
          << "# TYPE warpgrid_ttft_ms_avg gauge\n"
          << "warpgrid_ttft_ms_avg " << ttft_avg << "\n"
          << "# HELP warpgrid_decode_tok_per_sec Cumulative decode throughput in tokens per second.\n"
          << "# TYPE warpgrid_decode_tok_per_sec gauge\n"
          << "warpgrid_decode_tok_per_sec " << dec_tps << "\n"
          << "# HELP warpgrid_kv_cache_utilization_ratio Fraction of KV cache blocks currently allocated.\n"
          << "# TYPE warpgrid_kv_cache_utilization_ratio gauge\n"
          << "warpgrid_kv_cache_utilization_ratio " << (s.kv_blocks_total > 0 ? (double)s.kv_blocks_used / (double)s.kv_blocks_total : 0.0) << "\n";

        auto gauge = [&o](const char* name, const char* help, double v) {
            o << "# HELP " << name << " " << help << "\n"
              << "# TYPE " << name << " gauge\n"
              << name << " " << (std::isfinite(v) ? v : 0.0) << "\n";
        };
        const RuntimeProfile& p = s.profile;
        gauge("warpgrid_ttft_ms_p50", "Median time-to-first-token over recent requests (ms).", ttft_p50);
        gauge("warpgrid_ttft_ms_p95", "95th percentile time-to-first-token over recent requests (ms).", ttft_p95);
        gauge("warpgrid_kv_compression_ratio", "KV cache compression ratio vs a BF16 baseline.", p.kv_compression_ratio);
        gauge("warpgrid_kv_bytes_per_token", "KV cache bytes per cached context token.", p.kv_bytes_per_token);
        gauge("warpgrid_model_load_seconds", "Model load time at startup in seconds.", p.model_load_s);
        gauge("warpgrid_calibration_h2d_ms", "Startup PCIe H2D time per MoE expert (ms).", p.cal_h2d_ms);
        gauge("warpgrid_calibration_cpu_m1_ms", "Startup CPU MoE expert time at M=1 (ms).", p.cal_cpu_m1_ms);
        gauge("warpgrid_calibration_cpu_m4_ms", "Startup CPU MoE expert time at M=4 (ms).", p.cal_cpu_m4_ms);
        gauge("warpgrid_vram_expert_slots", "Hybrid MoE VRAM hot-pool expert slots.", (double)p.vram_expert_slots);
        gauge("warpgrid_unified_memory", "1 when the CUDA GPU is integrated and shares system memory with the CPU.", p.unified_memory ? 1.0 : 0.0);
        gauge("warpgrid_host_mem_available_bytes", "Host MemAvailable in bytes.", host_avail_mib * 1024.0 * 1024.0);
        gauge("warpgrid_host_mem_total_bytes", "Host MemTotal in bytes.", host_total_mib * 1024.0 * 1024.0);
        gauge("warpgrid_gpu_mem_used_bytes", "GPU VRAM used in bytes.", static_cast<double>(gpu_mem.vram_used_bytes));
        gauge("warpgrid_gpu_mem_total_bytes", "GPU VRAM total in bytes.", static_cast<double>(gpu_mem.vram_total_bytes));
        if (gpu_mem.gtt_total_bytes > 0) {
            gauge("warpgrid_gpu_gtt_used_bytes", "GPU UMA GTT used in bytes.", static_cast<double>(gpu_mem.gtt_used_bytes));
            gauge("warpgrid_gpu_gtt_total_bytes", "GPU UMA GTT total in bytes.", static_cast<double>(gpu_mem.gtt_total_bytes));
        }
        auto counter = [&o](const char* name, const char* help, uint64_t v) {
            o << "# HELP " << name << " " << help << "\n"
              << "# TYPE " << name << " counter\n"
              << name << " " << v << "\n";
        };
        const ColdMoeMetrics& cm = s.cold_moe;
        counter("warpgrid_cold_moe_vram_hits_total", "Cold-MoE Tier-1 VRAM expert cache hits.", cm.vram_hits);
        counter("warpgrid_cold_moe_ram_lru_misses_total", "Cold-MoE Tier-2 RAM LRU expert cache misses.", cm.ram_lru_misses);
        counter("warpgrid_cold_moe_vram_promotions_total", "Cold-MoE Tier-1 VRAM expert promotions.", cm.vram_promotions);
        counter("warpgrid_cold_moe_lfu_decays_total", "Cold-MoE LFU frequency decay epochs.", cm.lfu_decays);
        counter("warpgrid_cold_moe_ghost_hits_total", "Cold-MoE W-TinyLFU ghost list hits.", cm.ghost_hits);
        counter("warpgrid_cold_moe_scan_rejections_total", "Cold-MoE one-off scan admission rejections or probationary demotions.", cm.scan_rejections);
        counter("warpgrid_cold_moe_metal_hits_total", "Cold-MoE Metal expert pool hits.", cm.metal_hits);
        counter("warpgrid_cold_moe_metal_misses_total", "Cold-MoE Metal expert pool misses.", cm.metal_misses);
        counter("warpgrid_cold_moe_metal_evictions_total", "Cold-MoE Metal expert pool evictions.", cm.metal_evictions);
        counter("warpgrid_cold_moe_nvme_bytes_read_total", "Cold-MoE NVMe expert bytes read from storage.", cm.nvme_bytes_read);
        counter("warpgrid_cold_moe_graph_replays_total", "Cold-MoE CUDA Graph forward replays triggered by uncached cold misses.", cm.graph_replays);
        counter("warpgrid_cold_moe_graph_replays_suppressed_total", "Cold-MoE CUDA Graph forward steps hitting dynamic VRAM cache with zero replay.", cm.graph_replays_suppressed);
        counter("warpgrid_cold_moe_graph_segments_resumed_total", "Cold-MoE CUDA Graph segments resumed after eager replay of a missed segment.", cm.graph_segments_resumed);
        counter("warpgrid_cold_moe_graph_replay_layers_total", "Cold-MoE transformer layers executed eagerly during segmented graph replay.", cm.graph_replay_layers);
        PipelineParallelStatusSnapshot pp_snap;
        const bool has_pp = sample_pipeline_parallel(pp_snap);
        ExpertPoolStatusSnapshot ep_snap;
        const bool has_ep = sample_expert_pool(ep_snap);
        auto wire_quant_code = [](const std::string& m) -> double {
            if (m == "int8") return 1.0;
            if (m == "fp8") return 2.0;
            return 0.0;
        };
        double wl_wire_quant_mode = 0.0;
        if (has_pp && !pp_snap.wire_quant_mode.empty() && pp_snap.wire_quant_mode != "none") {
            wl_wire_quant_mode = wire_quant_code(pp_snap.wire_quant_mode);
        } else if (has_ep && !ep_snap.wire_quant_mode.empty() && ep_snap.wire_quant_mode != "none") {
            wl_wire_quant_mode = wire_quant_code(ep_snap.wire_quant_mode);
        }
        const uint64_t wl_wire_raw =
            (has_pp ? pp_snap.wire_bytes_raw : 0ull) + (has_ep ? ep_snap.wire_bytes_raw : 0ull);
        const uint64_t wl_wire_sent =
            (has_pp ? pp_snap.wire_bytes_sent : 0ull) + (has_ep ? ep_snap.wire_bytes_sent : 0ull);
        const uint64_t wl_hedge_wins =
            (has_pp ? pp_snap.hedge_wins : 0ull) + (has_ep ? ep_snap.hedge_wins : 0ull);
        const uint64_t wl_udp_fec_recovered =
            (has_pp ? pp_snap.udp_fec_recoveries : 0ull) + (has_ep ? ep_snap.udp_fec_recoveries : 0ull);
        const double wl_spec_rtt_amort = has_pp ? pp_snap.pp_spec_rtt_amortization : 0.0;
        gauge("warpgrid_warplink_wire_quant_mode", "Active WarpLink activation wire quantization mode (0=none, 1=int8, 2=fp8).", wl_wire_quant_mode);
        counter("warpgrid_warplink_wire_bytes_raw_total", "Total raw pre-quantization WarpLink activation bytes.", wl_wire_raw);
        counter("warpgrid_warplink_wire_bytes_sent_total", "Total wire-transmitted WarpLink activation bytes.", wl_wire_sent);
        counter("warpgrid_warplink_hedge_wins_total", "Total WarpLink multi-path hedge race wins.", wl_hedge_wins);
        counter("warpgrid_warplink_udp_fec_recovered_total", "Total WarpLink UDP XOR-FEC packet recoveries.", wl_udp_fec_recovered);
        gauge("warpgrid_warplink_spec_rtt_amortization", "WarpLink speculative batching RTT amortization factor.", wl_spec_rtt_amort);
        {
            StressGuardSnapshot sg{};
            sample_stress_guard(sg);
            gauge("warpgrid_stress_throttled", "1 when thermal or memory stress guard throttling is active.", sg.throttled ? 1.0 : 0.0);
            gauge("warpgrid_stress_thermal_active", "1 when thermal stress guard throttling is active.", sg.thermal_active ? 1.0 : 0.0);
            gauge("warpgrid_stress_mem_active", "1 when unified-memory stress guard throttling is active.", sg.mem_active ? 1.0 : 0.0);
            gauge("warpgrid_stress_temp_celsius", "Last GPU temperature observed by stress guard in Celsius (-1 if unavailable).", sg.temp_c);
            gauge("warpgrid_stress_free_mem_gb", "Last available memory observed by stress guard in GiB (-1 if unavailable).", sg.free_mem_gb);
            counter("warpgrid_stress_thermal_events_total", "Total thermal stress guard throttle activation transitions.", sg.thermal_events);
            counter("warpgrid_stress_mem_events_total", "Total memory stress guard throttle activation transitions.", sg.mem_events);
        }
        if (s.profile_set) {
            o << "# HELP warpgrid_runtime_info Static runtime profile (labels only).\n"
              << "# TYPE warpgrid_runtime_info gauge\n"
              << "warpgrid_runtime_info{kv_format=\"" << prom_label_escape(p.kv_format)
              << "\",weight_format=\"" << prom_label_escape(p.weight_format)
              << "\",gpu_name=\"" << prom_label_escape(p.gpu_name)
              << "\",cpu_isa=\"" << prom_label_escape(p.cpu_isa) << "\"} 1\n";
        }
        return o.str();
    }
};

class OtlpExporter {
    ParsedHttpUrl url_;
    bool enabled_ = false;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<RequestSpan> queue_;
    bool stop_ = false;
    std::thread worker_;
    static constexpr size_t kMaxQueue = 256;

    static std::string random_hex(size_t n_bytes) {
        static thread_local std::mt19937_64 rng(std::random_device{}());
        static const char* hex = "0123456789abcdef";
        std::string out;
        out.resize(n_bytes * 2);
        for (size_t i = 0; i < n_bytes; ++i) {
            uint8_t b = (uint8_t)(rng() & 0xFF);
            out[2 * i] = hex[b >> 4];
            out[2 * i + 1] = hex[b & 0xF];
        }
        return out;
    }

    static json::Value kv_str(const std::string& k, const std::string& v) {
        json::Value o;
        o["key"] = json::Value{json::Value::String, false, 0, k};
        o["value"]["stringValue"] = json::Value{json::Value::String, false, 0, v};
        return o;
    }

    static json::Value kv_int(const std::string& k, int64_t v) {
        json::Value o;
        o["key"] = json::Value{json::Value::String, false, 0, k};
        o["value"]["intValue"] = json::Value{json::Value::String, false, 0, std::to_string(v)};
        return o;
    }

    static json::Value kv_double(const std::string& k, double v) {
        json::Value o;
        o["key"] = json::Value{json::Value::String, false, 0, k};
        o["value"]["doubleValue"] = json::Value{json::Value::Number, false, v};
        return o;
    }

    static json::Value kv_bool(const std::string& k, bool v) {
        json::Value o;
        o["key"] = json::Value{json::Value::String, false, 0, k};
        o["value"]["boolValue"] = json::Value{json::Value::Bool, v, 0};
        return o;
    }

    void post_json(const std::string& body) const {
#ifdef _WIN32
        ink::win32::ensure_winsock();
#endif
        addrinfo hints{};
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        addrinfo* res = nullptr;
        std::string port_str = std::to_string(url_.port);
        if (::getaddrinfo(url_.host.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) {
            return;
        }
        socket_t fd = kInvalidSocket;
        for (addrinfo* p = res; p != nullptr; p = p->ai_next) {
            fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
            if (fd == kInvalidSocket) continue;
#ifdef _WIN32
            DWORD tv_ms = 2000;
            ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv_ms), sizeof(tv_ms));
            ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv_ms), sizeof(tv_ms));
#else
            timeval tv{};
            tv.tv_sec = 2;
            ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
            ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
#endif
#ifdef SO_NOSIGPIPE
            int nosig = 1;
            ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif
            if (::connect(fd, p->ai_addr, static_cast<int>(p->ai_addrlen)) == 0) break;
            ink::win32::close_socket(fd);
            fd = kInvalidSocket;
        }
        ::freeaddrinfo(res);
        if (fd == kInvalidSocket) return;

        std::string host_hdr = (url_.host.find(':') != std::string::npos)
            ? ("[" + url_.host + "]") : url_.host;
        std::string req = "POST " + url_.path + " HTTP/1.1\r\n"
            + "Host: " + host_hdr + ":" + port_str + "\r\n"
            + "Content-Type: application/json\r\n"
            + "Content-Length: " + std::to_string(body.size()) + "\r\n"
            + "Connection: close\r\n\r\n" + body;
        size_t sent = 0;
        while (sent < req.size()) {
#ifdef MSG_NOSIGNAL
            int flags = MSG_NOSIGNAL;
#else
            int flags = 0;
#endif
            ssize_t n = ::send(fd, req.data() + sent, static_cast<int>(req.size() - sent), flags);
            if (n <= 0) break;
            sent += (size_t)n;
        }
        char drain[256];
        (void)::recv(fd, drain, sizeof(drain), 0);
        ink::win32::close_socket(fd);
    }

    void run_loop() {
        while (true) {
            RequestSpan sp;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stop_ || !queue_.empty(); });
                if (queue_.empty()) {
                    if (stop_) break;
                    continue;
                }
                sp = std::move(queue_.front());
                queue_.pop_front();
            }
            post_json(build_otlp_span_json(sp));
        }
    }

public:
    explicit OtlpExporter(const std::string& endpoint) {
        if (endpoint.empty()) return;
        url_ = parse_http_url(endpoint);
        if (!url_.valid) {
            fprintf(stderr, "[warpgrid] Invalid --otlp-endpoint '%s' (expected http://host:port[/path]); OTLP disabled\n",
                    endpoint.c_str());
            return;
        }
        enabled_ = true;
        worker_ = std::thread(&OtlpExporter::run_loop, this);
    }

    ~OtlpExporter() {
        if (!enabled_) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

    bool enabled() const { return enabled_; }

    static std::string build_otlp_span_json(const RequestSpan& sp) {
        json::Value attrs;
        attrs.type = json::Value::Array;
        attrs.arr.push_back(kv_str("gen_ai.system", "warpgrid"));
        attrs.arr.push_back(kv_str("gen_ai.request.model", sp.model));
        attrs.arr.push_back(kv_int("gen_ai.usage.input_tokens", sp.prompt_tokens));
        attrs.arr.push_back(kv_int("gen_ai.usage.output_tokens", sp.completion_tokens));
        attrs.arr.push_back(kv_int("warpgrid.cached_tokens", sp.cached_tokens));
        attrs.arr.push_back(kv_double("warpgrid.ttft_ms", sp.ttft_ms));
        attrs.arr.push_back(kv_double("warpgrid.gen_tok_per_sec", sp.gen_tok_per_sec));
        attrs.arr.push_back(kv_double("warpgrid.spec_mean_a", sp.spec_mean_a));
        attrs.arr.push_back(kv_bool("warpgrid.dflash2_active", sp.dflash2_active));
        attrs.arr.push_back(kv_int("warpgrid.slot_id", sp.slot_id));
        attrs.arr.push_back(kv_str("warpgrid.finish_reason", sp.finish_reason));
        attrs.arr.push_back(kv_bool("warpgrid.cancelled", sp.cancelled));

        json::Value span;
        span["traceId"] = json::Value{json::Value::String, false, 0, random_hex(16)};
        span["spanId"] = json::Value{json::Value::String, false, 0, random_hex(8)};
        span["name"] = json::Value{json::Value::String, false, 0, "chat.completions"};
        span["kind"] = json::Value{json::Value::Number, false, 2};
        span["startTimeUnixNano"] = json::Value{json::Value::String, false, 0, std::to_string(sp.start_unix_ns)};
        span["endTimeUnixNano"] = json::Value{json::Value::String, false, 0, std::to_string(sp.end_unix_ns)};
        span["attributes"] = std::move(attrs);
        span["status"]["code"] = json::Value{json::Value::Number, false, sp.error.empty() ? 1.0 : 2.0};
        if (!sp.error.empty()) {
            span["status"]["message"] = json::Value{json::Value::String, false, 0, sp.error};
        }

        json::Value scope_span;
        scope_span["scope"]["name"] = json::Value{json::Value::String, false, 0, "warpgrid"};
        scope_span["spans"].type = json::Value::Array;
        scope_span["spans"].arr.push_back(std::move(span));

        json::Value res_attrs;
        res_attrs.type = json::Value::Array;
        res_attrs.arr.push_back(kv_str("service.name", "warpgrid"));

        json::Value res_span;
        res_span["resource"]["attributes"] = std::move(res_attrs);
        res_span["scopeSpans"].type = json::Value::Array;
        res_span["scopeSpans"].arr.push_back(std::move(scope_span));

        json::Value root;
        root["resourceSpans"].type = json::Value::Array;
        root["resourceSpans"].arr.push_back(std::move(res_span));
        return json::dump(root);
    }

    void emit(const RequestSpan& sp) {
        if (!enabled_) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (queue_.size() >= kMaxQueue) queue_.pop_front();
            queue_.push_back(sp);
        }
        cv_.notify_one();
    }
};

}
