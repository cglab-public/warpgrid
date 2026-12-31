#pragma once
#include "win32_compat.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#if defined(__linux__)
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#elif defined(__APPLE__)
#include <mach/mach.h>
#endif

namespace ink {

struct StressGuardConfig {
    double max_temp_c = 0.0;
    double min_free_mem_gb = 0.0;
    int thermal_cooldown_ms = 50;
    double thermal_hysteresis_c = 5.0;
    double mem_hysteresis_gb = 0.5;
    int poll_interval_ms = 1000;

    bool enabled() const {
        return (std::isfinite(max_temp_c) && max_temp_c > 0.0) ||
               (std::isfinite(min_free_mem_gb) && min_free_mem_gb > 0.0);
    }
};

struct StressGuardSnapshot {
    bool enabled = false;
    bool throttled = false;
    bool thermal_active = false;
    bool mem_active = false;
    double temp_c = -1.0;
    double free_mem_gb = -1.0;
    double max_temp_c = 0.0;
    double min_free_mem_gb = 0.0;
    int thermal_cooldown_ms = 50;
    uint64_t thermal_events = 0;
    uint64_t mem_events = 0;
};

namespace detail {

#if defined(__linux__)
inline double probe_nvml_temp_c() {
    struct NvmlHandle {
        std::mutex mu;
        bool attempted = false;
        void* lib = nullptr;
        void* dev0 = nullptr;
        int (*get_temp)(void*, unsigned int, unsigned int*) = nullptr;

        double read() {
            std::lock_guard<std::mutex> lk(mu);
            if (!attempted) {
                attempted = true;
                lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
                if (lib) {
                    using InitFn = int (*)();
                    using HandleFn = int (*)(unsigned int, void**);
                    using UuidFn = int (*)(const char*, void**);
                    using TempFn = int (*)(void*, unsigned int, unsigned int*);
                    auto init_fn = reinterpret_cast<InitFn>(dlsym(lib, "nvmlInit_v2"));
                    auto handle_fn = reinterpret_cast<HandleFn>(dlsym(lib, "nvmlDeviceGetHandleByIndex_v2"));
                    auto uuid_fn = reinterpret_cast<UuidFn>(dlsym(lib, "nvmlDeviceGetHandleByUUID"));
                    auto temp_fn = reinterpret_cast<TempFn>(dlsym(lib, "nvmlDeviceGetTemperature"));
                    if (init_fn && handle_fn && temp_fn && init_fn() == 0) {
                        bool got_dev = false;
                        const char* vis = std::getenv("CUDA_VISIBLE_DEVICES");
                        if (vis && vis[0] != '\0') {
                            std::string first(vis);
                            const size_t comma = first.find(',');
                            if (comma != std::string::npos) first.resize(comma);
                            size_t b = 0;
                            while (b < first.size() && (first[b] == ' ' || first[b] == '\t')) ++b;
                            size_t e = first.size();
                            while (e > b && (first[e - 1] == ' ' || first[e - 1] == '\t')) --e;
                            first = first.substr(b, e - b);
                            if (!first.empty()) {
                                if ((first.rfind("GPU-", 0) == 0 || first.rfind("MIG-", 0) == 0) && uuid_fn) {
                                    got_dev = (uuid_fn(first.c_str(), &dev0) == 0 && dev0 != nullptr);
                                } else {
                                    char* endp = nullptr;
                                    long idx = std::strtol(first.c_str(), &endp, 10);
                                    if (endp && *endp == '\0' && idx >= 0) {
                                        got_dev = (handle_fn(static_cast<unsigned int>(idx), &dev0) == 0 && dev0 != nullptr);
                                    }
                                }
                            }
                        }
                        if (!got_dev) {
                            got_dev = (handle_fn(0u, &dev0) == 0 && dev0 != nullptr);
                        }
                        if (got_dev) {
                            get_temp = temp_fn;
                        }
                    }
                }
            }
            if (!get_temp || !dev0) return -1.0;
            unsigned int temp = 0;
            if (get_temp(dev0, 0u, &temp) != 0) return -1.0;
            return static_cast<double>(temp);
        }
    };
    static NvmlHandle nvml;
    return nvml.read();
}

inline double probe_sysfs_drm_temp_c() {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path drm_root("/sys/class/drm");
    if (!fs::exists(drm_root, ec)) return -1.0;
    double best = -1.0;
    for (const auto& card_entry : fs::directory_iterator(drm_root, ec)) {
        if (ec) break;
        const std::string cname = card_entry.path().filename().string();
        if (cname.rfind("card", 0) != 0 || cname.find('-') != std::string::npos) continue;
        const fs::path hwmon_root = card_entry.path() / "device" / "hwmon";
        if (!fs::exists(hwmon_root, ec)) continue;
        for (const auto& hw_entry : fs::directory_iterator(hwmon_root, ec)) {
            if (ec) break;
            for (const auto& f_entry : fs::directory_iterator(hw_entry.path(), ec)) {
                if (ec) break;
                const std::string fname = f_entry.path().filename().string();
                if (fname.rfind("temp", 0) != 0 || fname.size() < 11 ||
                    fname.compare(fname.size() - 6, 6, "_input") != 0) {
                    continue;
                }
                std::ifstream ifs(f_entry.path());
                long long millideg = -1;
                if (ifs >> millideg && millideg > 0) {
                    const double deg = static_cast<double>(millideg) / 1000.0;
                    if (deg >= 0.0 && deg <= 150.0 && deg > best) {
                        best = deg;
                    }
                }
            }
        }
    }
    return best;
}
#endif

}

inline double probe_free_mem_gb() {
#if defined(__linux__)
    std::ifstream ifs("/proc/meminfo");
    if (!ifs.is_open()) return -1.0;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            const char* p = line.c_str() + 13;
            char* endp = nullptr;
            unsigned long long kb = std::strtoull(p, &endp, 10);
            if (endp != p) {
                return static_cast<double>(kb) / (1024.0 * 1024.0);
            }
        }
    }
    return -1.0;
#elif defined(__APPLE__)
    mach_port_t host = mach_host_self();
    vm_size_t page_size = 0;
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    const kern_return_t kr_ps = host_page_size(host, &page_size);
    const kern_return_t kr_vm = host_statistics64(
        host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count);
    mach_port_deallocate(mach_task_self(), host);
    if (kr_ps != KERN_SUCCESS || kr_vm != KERN_SUCCESS || page_size == 0) {
        return -1.0;
    }
    const uint64_t avail_pages = static_cast<uint64_t>(vm.free_count) +
                                 static_cast<uint64_t>(vm.inactive_count) +
                                 static_cast<uint64_t>(vm.purgeable_count);
    return (static_cast<double>(avail_pages) * static_cast<double>(page_size)) /
           (1024.0 * 1024.0 * 1024.0);
#elif defined(_WIN32)
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (!GlobalMemoryStatusEx(&st)) return -1.0;
    return static_cast<double>(st.ullAvailPhys) / (1024.0 * 1024.0 * 1024.0);
#else
    return -1.0;
#endif
}

inline double probe_gpu_temp_c() {
#if defined(__linux__)
    const double nvml_t = detail::probe_nvml_temp_c();
    if (nvml_t >= 0.0) return nvml_t;
    return detail::probe_sysfs_drm_temp_c();
#else
    return -1.0;
#endif
}

class StressGuard {
public:
    using TempProbeFn = std::function<double()>;
    using MemProbeFn = std::function<double()>;

private:
    StressGuardConfig cfg_{};
    TempProbeFn temp_probe_;
    MemProbeFn mem_probe_;
    std::function<void()> on_mem_pressure_;

    std::atomic<bool> enabled_{false};
    std::atomic<bool> thermal_active_{false};
    std::atomic<bool> mem_active_{false};
    std::atomic<double> last_temp_c_{-1.0};
    std::atomic<double> last_free_mem_gb_{-1.0};
    std::atomic<double> max_temp_c_{0.0};
    std::atomic<double> min_free_mem_gb_{0.0};
    std::atomic<int> thermal_cooldown_ms_{50};
    std::atomic<uint64_t> thermal_events_{0};
    std::atomic<uint64_t> mem_events_{0};

    std::mutex poll_mu_;
    std::mutex thread_mu_;
    std::condition_variable cv_;
    bool stop_requested_ = false;
    bool running_ = false;
    std::thread worker_;

    static StressGuardConfig sanitize(const StressGuardConfig& in) {
        StressGuardConfig out;
        out.max_temp_c = (std::isfinite(in.max_temp_c) && in.max_temp_c > 0.0) ? in.max_temp_c : 0.0;
        out.min_free_mem_gb = (std::isfinite(in.min_free_mem_gb) && in.min_free_mem_gb > 0.0) ? in.min_free_mem_gb : 0.0;
        out.thermal_cooldown_ms = std::clamp(in.thermal_cooldown_ms, 0, 5000);
        out.thermal_hysteresis_c = (std::isfinite(in.thermal_hysteresis_c) && in.thermal_hysteresis_c >= 0.0)
            ? in.thermal_hysteresis_c : 5.0;
        out.mem_hysteresis_gb = (std::isfinite(in.mem_hysteresis_gb) && in.mem_hysteresis_gb >= 0.0)
            ? in.mem_hysteresis_gb : 0.5;
        out.poll_interval_ms = std::clamp(in.poll_interval_ms, 10, 60000);
        return out;
    }

public:
    StressGuard() = default;

    explicit StressGuard(const StressGuardConfig& cfg,
                         TempProbeFn temp_probe = {},
                         MemProbeFn mem_probe = {}) {
        configure(cfg, std::move(temp_probe), std::move(mem_probe));
    }

    StressGuard(const StressGuard&) = delete;
    StressGuard& operator=(const StressGuard&) = delete;

    ~StressGuard() {
        stop();
    }

    void configure(const StressGuardConfig& cfg,
                   TempProbeFn temp_probe = {},
                   MemProbeFn mem_probe = {}) {
        stop();
        std::lock_guard<std::mutex> lk(poll_mu_);
        cfg_ = sanitize(cfg);
        temp_probe_ = std::move(temp_probe);
        mem_probe_ = std::move(mem_probe);
        enabled_.store(cfg_.enabled(), std::memory_order_release);
        thermal_active_.store(false, std::memory_order_release);
        mem_active_.store(false, std::memory_order_release);
        last_temp_c_.store(-1.0, std::memory_order_relaxed);
        last_free_mem_gb_.store(-1.0, std::memory_order_relaxed);
        max_temp_c_.store(cfg_.max_temp_c, std::memory_order_relaxed);
        min_free_mem_gb_.store(cfg_.min_free_mem_gb, std::memory_order_relaxed);
        thermal_cooldown_ms_.store(cfg_.thermal_cooldown_ms, std::memory_order_relaxed);
        thermal_events_.store(0, std::memory_order_relaxed);
        mem_events_.store(0, std::memory_order_relaxed);
    }

    void start() {
        if (!enabled_.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(thread_mu_);
        if (running_) return;
        stop_requested_ = false;
        running_ = true;
        const int interval_ms = cfg_.poll_interval_ms;
        worker_ = std::thread([this, interval_ms]() {
            while (true) {
                poll_once();
                std::unique_lock<std::mutex> tlk(thread_mu_);
                if (cv_.wait_for(tlk, std::chrono::milliseconds(interval_ms),
                                 [this]() { return stop_requested_; })) {
                    break;
                }
            }
        });
    }

    void stop() {
        std::thread to_join;
        {
            std::lock_guard<std::mutex> lk(thread_mu_);
            if (!running_) return;
            stop_requested_ = true;
            running_ = false;
            to_join = std::move(worker_);
        }
        cv_.notify_all();
        if (to_join.joinable()) to_join.join();
    }

    void set_mem_pressure_callback(std::function<void()> cb) {
        std::lock_guard<std::mutex> lk(poll_mu_);
        on_mem_pressure_ = std::move(cb);
    }

    void poll_once() {
        if (!enabled_.load(std::memory_order_acquire)) return;
        std::function<void()> fire_mem_cb;
        {
            std::lock_guard<std::mutex> lk(poll_mu_);
            if (cfg_.max_temp_c > 0.0) {
                const double t = temp_probe_ ? temp_probe_() : probe_gpu_temp_c();
                last_temp_c_.store(t, std::memory_order_relaxed);
                if (std::isfinite(t) && t >= 0.0) {
                    const bool was = thermal_active_.load(std::memory_order_relaxed);
                    if (!was && t >= cfg_.max_temp_c) {
                        thermal_active_.store(true, std::memory_order_release);
                        thermal_events_.fetch_add(1, std::memory_order_relaxed);
                    } else if (was && t <= (cfg_.max_temp_c - cfg_.thermal_hysteresis_c)) {
                        thermal_active_.store(false, std::memory_order_release);
                    }
                }
            }
            if (cfg_.min_free_mem_gb > 0.0) {
                const double m = mem_probe_ ? mem_probe_() : probe_free_mem_gb();
                last_free_mem_gb_.store(m, std::memory_order_relaxed);
                if (std::isfinite(m) && m >= 0.0) {
                    const bool was = mem_active_.load(std::memory_order_relaxed);
                    if (!was && m <= cfg_.min_free_mem_gb) {
                        mem_active_.store(true, std::memory_order_release);
                        mem_events_.fetch_add(1, std::memory_order_relaxed);
                        fire_mem_cb = on_mem_pressure_;
                    } else if (was && m >= (cfg_.min_free_mem_gb + cfg_.mem_hysteresis_gb)) {
                        mem_active_.store(false, std::memory_order_release);
                    }
                }
            }
        }
        if (fire_mem_cb) fire_mem_cb();
    }

    bool enabled() const { return enabled_.load(std::memory_order_relaxed); }
    bool thermal_throttled() const { return thermal_active_.load(std::memory_order_acquire); }
    bool mem_throttled() const { return mem_active_.load(std::memory_order_acquire); }
    bool throttled() const { return thermal_throttled() || mem_throttled(); }
    int thermal_cooldown_ms() const { return thermal_cooldown_ms_.load(std::memory_order_relaxed); }
    double last_temp_c() const { return last_temp_c_.load(std::memory_order_relaxed); }
    double last_free_mem_gb() const { return last_free_mem_gb_.load(std::memory_order_relaxed); }
    uint64_t thermal_events() const { return thermal_events_.load(std::memory_order_relaxed); }
    uint64_t mem_events() const { return mem_events_.load(std::memory_order_relaxed); }

    int effective_prefill_chunk(int base_chunk) const {
        if (base_chunk <= 0 || !enabled()) return base_chunk;
        int out = base_chunk;
        if (mem_throttled()) {
            out = std::min(out, std::max(128, base_chunk / 4));
        }
        if (thermal_throttled()) {
            out = std::min(out, std::max(128, base_chunk / 2));
        }
        return std::min(base_chunk, out);
    }

    bool allow_slot_admission(size_t active_count) const {
        if (!enabled()) return true;
        if (mem_throttled() && active_count > 0) return false;
        return true;
    }

    void cooldown_if_thermal(const std::atomic<bool>& stop_flag) const {
        if (!thermal_throttled()) return;
        const int ms = thermal_cooldown_ms_.load(std::memory_order_relaxed);
        if (ms <= 0) return;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
        while (!stop_flag.load(std::memory_order_acquire)) {
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) break;
            const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
            const auto slice = std::min(rem, std::chrono::milliseconds(5));
            std::this_thread::sleep_for(slice);
        }
    }

    StressGuardSnapshot snapshot() const {
        StressGuardSnapshot s;
        s.enabled = enabled_.load(std::memory_order_relaxed);
        s.thermal_active = thermal_active_.load(std::memory_order_acquire);
        s.mem_active = mem_active_.load(std::memory_order_acquire);
        s.throttled = s.thermal_active || s.mem_active;
        s.temp_c = last_temp_c_.load(std::memory_order_relaxed);
        s.free_mem_gb = last_free_mem_gb_.load(std::memory_order_relaxed);
        s.max_temp_c = max_temp_c_.load(std::memory_order_relaxed);
        s.min_free_mem_gb = min_free_mem_gb_.load(std::memory_order_relaxed);
        s.thermal_cooldown_ms = thermal_cooldown_ms_.load(std::memory_order_relaxed);
        s.thermal_events = thermal_events_.load(std::memory_order_relaxed);
        s.mem_events = mem_events_.load(std::memory_order_relaxed);
        return s;
    }
};

}
