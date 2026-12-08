#pragma once
// WarpGrid Mobile C Embedding API (Android / Embedded ARM64 / Desktop Host-Testable).
//
// Zero external SDK dependencies: wraps WarpGrid's pure C++20 GenericTransformerModel,
// GGUF loader, Tokenizer, Sampler, hybrid big.LITTLE thread pool, and optional Vulkan
// compute backend behind a stable C ABI suitable for JNI (libwarpgrid_android.so),
// Kotlin/Java, Swift, Flutter FFI, or C/C++ mobile apps.
//
// Desktop CLI builds (warpgrid / warpgrid-nocuda) do NOT include this header unless
// explicitly enabled (ANDROID_JNI=1 or unit tests), adding zero bytes to CLI binaries.

#include <stddef.h>
#include <stdint.h>

#if defined(__GNUC__) || defined(__clang__)
#define WG_MOBILE_API __attribute__((visibility("default")))
#else
#define WG_MOBILE_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Streaming token callback invoked during wg_mobile_generate().
// `utf8_piece` is a NUL-terminated valid UTF-8 string chunk.
// Return 0 to continue generation, or non-zero to request immediate cancellation.
typedef int (*wg_mobile_token_cb)(const char* utf8_piece, void* user_data);

// Initialize WarpGrid mobile runtime & probe host CPU/RAM/Vulkan topology.
// Idempotent; returns 0 on success, negative on error.
WG_MOBILE_API int wg_mobile_init(void);

// Load a GGUF model for single-user mobile inference.
//   model_path : absolute path to a .gguf file
//   max_seq    : context length (<= 0 defaults to 2048)
//   threads    : worker thread count (<= 0 uses topology-recommended P-cores)
//   use_vulkan : non-zero to enable Vulkan GPU offload (graceful CPU fallback if unavailable)
//   kv_q8      : 0 = F16 KV, 1 = Q8_0 (INT8) KV, 2 = Q4 (K=Q8_0, V=Q4_1) KV
// Returns 0 on success, negative error code on failure (see wg_mobile_last_error()).
WG_MOBILE_API int wg_mobile_load_model(const char* model_path,
                                       int max_seq,
                                       int threads,
                                       int use_vulkan,
                                       int kv_q8);

// Run prefill + streaming autoregressive decode for `prompt`.
//   prompt     : UTF-8 prompt text (formatted with model chat template when applicable)
//   max_tokens : maximum tokens to generate (<= 0 defaults to 256)
//   temp       : <= 0.0f for greedy decoding; > 0.0f for top-k/top-p temperature sampling
//   callback   : optional streaming token callback (may be NULL)
//   user_data  : opaque pointer passed back to `callback`
// Returns number of generated tokens (>= 0) on success, or negative error code on failure.
WG_MOBILE_API int wg_mobile_generate(const char* prompt,
                                     int max_tokens,
                                     float temp,
                                     wg_mobile_token_cb callback,
                                     void* user_data);

// Thread-safe, lock-free cancellation signal for an in-flight wg_mobile_generate().
// Safe to call from Android UI / main thread while generation runs on a background thread.
WG_MOBILE_API void wg_mobile_cancel(void);

// Unload the active model and immediately release mmap + KV buffers (LMK-friendly).
WG_MOBILE_API void wg_mobile_unload(void);

// Returns 1 if a model is currently loaded, 0 otherwise.
WG_MOBILE_API int wg_mobile_is_loaded(void);

// Returns JSON describing CPU topology, ISA, RAM budget, and Vulkan devices.
// Pointer remains valid until the next call to wg_mobile_hw_info_json().
WG_MOBILE_API const char* wg_mobile_hw_info_json(void);

// Returns JSON describing loaded model state, memory usage (RSS/KV), and last-run tok/s metrics.
// Pointer remains valid until the next call to wg_mobile_metrics_json().
WG_MOBILE_API const char* wg_mobile_metrics_json(void);

// Returns the last error message (empty string if last call succeeded).
WG_MOBILE_API const char* wg_mobile_last_error(void);

#ifdef __cplusplus
}  // extern "C"
#endif

// ============================================================================
// Header-only C++20 implementation (compiled into libwarpgrid_android.so or tests)
// ============================================================================
#if defined(__cplusplus) && defined(WARPGRID_MOBILE_API_IMPLEMENTATION)

#include "../generic_model.hpp"
#include "../hw_affinity.hpp"
#include "../json.hpp"
#include "../model_family.hpp"
#include "../sampling.hpp"
#include "../tokenizer.hpp"
#include "../version_stamp.hpp"
#ifdef WARPGRID_VULKAN
#include "../vulkan/vulkan_runtime.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#if defined(__ANDROID__)
#include <android/log.h>
#define WG_MOBILE_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "WarpGrid", __VA_ARGS__)
#define WG_MOBILE_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "WarpGrid", __VA_ARGS__)
#else
#define WG_MOBILE_LOGI(...) ((void)0)
#define WG_MOBILE_LOGE(...) ((void)0)
#endif

namespace warpgrid::mobile::detail {

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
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
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

inline const char* platform_name() {
#if defined(__ANDROID__)
    return "android";
#elif defined(__APPLE__)
    return "darwin";
#elif defined(__linux__)
    return "linux";
#elif defined(_WIN32)
    return "windows";
#else
    return "unknown";
#endif
}

inline const char* arch_name() {
#if defined(__aarch64__) || defined(_M_ARM64)
    return "aarch64";
#elif defined(__x86_64__) || defined(_M_X64)
    return "x86_64";
#elif defined(__riscv) && (__riscv_xlen == 64)
    return "riscv64";
#elif defined(__arm__)
    return "armv7";
#else
    return "unknown";
#endif
}

struct MemStats {
    double ram_total_mb = 0.0;
    double ram_available_mb = 0.0;
    double process_rss_mb = 0.0;
};

inline MemStats read_mem_stats() {
    MemStats st;
#if defined(__linux__)
    {
        std::ifstream f("/proc/meminfo");
        std::string key;
        uint64_t kb = 0;
        std::string unit;
        while (f >> key >> kb) {
            std::getline(f, unit);
            if (key == "MemTotal:") st.ram_total_mb = (double)kb / 1024.0;
            else if (key == "MemAvailable:") st.ram_available_mb = (double)kb / 1024.0;
        }
    }
    {
        std::ifstream f("/proc/self/status");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("VmRSS:", 0) == 0) {
                const char* p = line.c_str() + 6;
                while (*p == ' ' || *p == '\t') ++p;
                unsigned long long kb = std::strtoull(p, nullptr, 10);
                st.process_rss_mb = (double)kb / 1024.0;
                break;
            }
        }
    }
#endif
    return st;
}

inline std::string read_cpu_brand() {
#if defined(__linux__)
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("Hardware", 0) == 0 || line.rfind("model name", 0) == 0 || line.rfind("Model", 0) == 0) {
            auto colon = line.find(':');
            if (colon != std::string::npos) {
                std::string v = line.substr(colon + 1);
                while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
                if (!v.empty()) return v;
            }
        }
    }
#endif
    return {};
}

// Buffers incomplete trailing UTF-8 sequences across byte-level BPE tokens so
// mobile callbacks (and JNI NewString) always receive complete UTF-8 chunks.
struct Utf8StreamBuffer {
    std::string pending;

    std::string push(const std::string& piece) {
        pending += piece;
        size_t valid_end = 0;
        const size_t n = pending.size();
        while (valid_end < n) {
            const unsigned char b = static_cast<unsigned char>(pending[valid_end]);
            size_t need = 1;
            if ((b & 0x80u) == 0) need = 1;
            else if ((b & 0xE0u) == 0xC0u) need = 2;
            else if ((b & 0xF0u) == 0xE0u) need = 3;
            else if ((b & 0xF8u) == 0xF0u) need = 4;
            else {
                // Invalid leading/continuation byte: emit as-is to avoid stalling forever.
                valid_end += 1;
                continue;
            }
            if (valid_end + need > n) break;
            valid_end += need;
        }
        std::string out = pending.substr(0, valid_end);
        pending.erase(0, valid_end);
        return out;
    }

    std::string flush() {
        std::string out;
        out.swap(pending);
        return out;
    }
};

struct MobileMetrics {
    double load_time_ms = 0.0;
    int last_prompt_tokens = 0;
    int last_generated_tokens = 0;
    double last_prefill_ms = 0.0;
    double last_decode_ms = 0.0;
    double last_ttft_ms = 0.0;
    double last_prefill_tps = 0.0;
    double last_decode_tps = 0.0;
    bool last_cancelled = false;
    bool vulkan_requested = false;
    bool vulkan_fallback = false;
    uint64_t total_requests = 0;
    uint64_t total_generated_tokens = 0;
};

struct MobileEngine {
    std::mutex mu;
    std::mutex str_mu;
    std::atomic<bool> initialized{false};
    std::atomic<bool> loaded{false};
    std::atomic<bool> cancel_flag{false};

    std::unique_ptr<ink::GenericTransformerModel> model;
    std::unique_ptr<ink::Tokenizer> tok;
    std::string model_path;
    MobileMetrics metrics;

    std::string hw_info_cache;
    std::string metrics_cache;
    std::string last_error;

    void set_error(const std::string& msg) {
        std::lock_guard<std::mutex> lk(str_mu);
        last_error = msg;
        if (!msg.empty()) {
            WG_MOBILE_LOGE("%s", msg.c_str());
        }
    }

    std::string build_hw_info_json() {
        const auto& topo = ink::hw::host_cpu_topology();
        const std::string brand = read_cpu_brand();
        const auto plan = ink::hw::classify_portable_soc_profile(arch_name(), brand, topo, ink::gguf::cpu_has_riscv_rvv());
        const auto mem = read_mem_stats();
        const char* isa = ink::gguf::q8_isa_name(ink::gguf::q8_active_isa());

        std::ostringstream os;
        os << "{";
        os << "\"version\":\"" << json_escape(WARPGRID_VERSION) << "\",";
        os << "\"platform\":\"" << platform_name() << "\",";
        os << "\"arch\":\"" << arch_name() << "\",";
        os << "\"cpu_brand\":\"" << json_escape(brand) << "\",";
        os << "\"cpu_isa\":\"" << json_escape(isa) << "\",";
        os << "\"cpu_logical_cores\":" << topo.cores.size() << ",";
        os << "\"cpu_p_cores\":" << topo.physical_p_cores << ",";
        os << "\"cpu_e_cores\":" << topo.physical_e_cores << ",";
        os << "\"is_hybrid\":" << (topo.is_hybrid ? "true" : "false") << ",";
        os << "\"soc_class\":\"" << ink::hw::portable_soc_class_name(plan.soc_class) << "\",";
        os << "\"recommended_threads\":" << plan.recommended_decode_threads << ",";
        os << "\"ram_total_mb\":" << (int64_t)(mem.ram_total_mb + 0.5) << ",";
        os << "\"ram_available_mb\":" << (int64_t)(mem.ram_available_mb + 0.5) << ",";
        os << "\"process_rss_mb\":" << (int64_t)(mem.process_rss_mb + 0.5) << ",";
#ifdef WARPGRID_VULKAN
        os << "\"vulkan_compiled\":true,\"vulkan_devices\":[";
        try {
            warpgrid::vulkan::Instance inst;
            const auto& devs = inst.devices();
            for (size_t i = 0; i < devs.size(); ++i) {
                if (i) os << ",";
                os << "{\"index\":" << devs[i].index
                   << ",\"name\":\"" << json_escape(devs[i].name) << "\""
                   << ",\"vendor\":\"" << warpgrid::vulkan::vendor_name(devs[i].vendor) << "\""
                   << ",\"type\":\"" << warpgrid::vulkan::device_type_name(devs[i].type) << "\""
                   << ",\"vram_mb\":" << (devs[i].device_local_bytes / (1024ull * 1024ull))
                   << ",\"is_uma\":" << (devs[i].unified_memory ? "true" : "false")
                   << "}";
            }
        } catch (...) {
            // Device without Vulkan driver or disabled in emulator: keep empty list cleanly.
        }
        os << "]";
#else
        os << "\"vulkan_compiled\":false,\"vulkan_devices\":[]";
#endif
        os << "}";
        return os.str();
    }

    std::string build_metrics_json_unlocked() {
        const auto mem = read_mem_stats();
        std::ostringstream os;
        os.setf(std::ios::fixed);
        os.precision(2);
        const bool is_ld = (model != nullptr && tok != nullptr);
        os << "{";
        os << "\"loaded\":" << (is_ld ? "true" : "false") << ",";
        os << "\"version\":\"" << json_escape(WARPGRID_VERSION) << "\",";
        os << "\"process_rss_mb\":" << mem.process_rss_mb << ",";
        os << "\"ram_available_mb\":" << mem.ram_available_mb << ",";
        if (is_ld) {
            ink::RuntimeProfile rp;
            model->fill_runtime_profile(rp);
            os << "\"model_name\":\"" << json_escape(model->cfg.name) << "\",";
            os << "\"model_arch\":\"" << json_escape(model->cfg.arch) << "\",";
            os << "\"model_family\":\"" << ink::model_family_name(model->family_info.family) << "\",";
            os << "\"backend\":\"" << model->backend_name() << "\",";
            os << "\"cpu_isa\":\"" << json_escape(rp.cpu_isa) << "\",";
            os << "\"threads\":" << rp.cpu_threads << ",";
            os << "\"max_seq_len\":" << model->max_seq_len << ",";
            os << "\"kv_format\":\"" << json_escape(rp.kv_format) << "\",";
            os << "\"kv_allocated_mb\":" << ((double)model->kv_bytes_allocated() / (1024.0 * 1024.0)) << ",";
            os << "\"model_file_mb\":" << ((double)model->gguf.file_size() / (1024.0 * 1024.0)) << ",";
            os << "\"vulkan_offloaded_matrices\":" << model->vulkan_offloaded_matrices() << ",";
            os << "\"vulkan_resident_layers\":" << model->vulkan_resident_layers() << ",";
        } else {
            os << "\"model_name\":\"\",\"model_arch\":\"\",\"model_family\":\"None\",\"backend\":\"none\",";
            os << "\"cpu_isa\":\"" << json_escape(ink::gguf::q8_isa_name(ink::gguf::q8_active_isa())) << "\",";
            os << "\"threads\":0,\"max_seq_len\":0,\"kv_format\":\"none\",\"kv_allocated_mb\":0.00,";
            os << "\"model_file_mb\":0.00,\"vulkan_offloaded_matrices\":0,\"vulkan_resident_layers\":0,";
        }
        os << "\"vulkan_requested\":" << (metrics.vulkan_requested ? "true" : "false") << ",";
        os << "\"vulkan_fallback\":" << (metrics.vulkan_fallback ? "true" : "false") << ",";
        os << "\"load_time_ms\":" << metrics.load_time_ms << ",";
        os << "\"last_prompt_tokens\":" << metrics.last_prompt_tokens << ",";
        os << "\"last_generated_tokens\":" << metrics.last_generated_tokens << ",";
        os << "\"last_prefill_ms\":" << metrics.last_prefill_ms << ",";
        os << "\"last_decode_ms\":" << metrics.last_decode_ms << ",";
        os << "\"last_ttft_ms\":" << metrics.last_ttft_ms << ",";
        os << "\"last_prefill_tps\":" << metrics.last_prefill_tps << ",";
        os << "\"last_decode_tps\":" << metrics.last_decode_tps << ",";
        os << "\"last_cancelled\":" << (metrics.last_cancelled ? "true" : "false") << ",";
        os << "\"total_requests\":" << metrics.total_requests << ",";
        os << "\"total_generated_tokens\":" << metrics.total_generated_tokens;
        os << "}";
        return os.str();
    }
};

inline MobileEngine& engine() {
    static MobileEngine inst;
    return inst;
}

}  // namespace warpgrid::mobile::detail

extern "C" {

WG_MOBILE_API int wg_mobile_init(void) {
    using namespace warpgrid::mobile::detail;
    try {
        auto& eng = engine();
        (void)ink::hw::host_cpu_topology();
        (void)ink::gguf::q8_active_isa();
        eng.initialized.store(true, std::memory_order_release);
        eng.set_error("");
        WG_MOBILE_LOGI("WarpGrid mobile initialized (%s, %s, ISA=%s)",
                       WARPGRID_VERSION, arch_name(),
                       ink::gguf::q8_isa_name(ink::gguf::q8_active_isa()));
        return 0;
    } catch (const std::exception& e) {
        engine().set_error(e.what());
        return -1;
    } catch (...) {
        engine().set_error("unknown error in wg_mobile_init");
        return -1;
    }
}

WG_MOBILE_API int wg_mobile_load_model(const char* model_path,
                                       int max_seq,
                                       int threads,
                                       int use_vulkan,
                                       int kv_q8) {
    using namespace warpgrid::mobile::detail;
    if (!model_path || model_path[0] == '\0') {
        engine().set_error("model_path is null or empty");
        return -1;
    }
    auto& eng = engine();
    if (!eng.initialized.load(std::memory_order_acquire)) {
        wg_mobile_init();
    }
    std::lock_guard<std::mutex> lk(eng.mu);
    eng.cancel_flag.store(false, std::memory_order_relaxed);
    // Release any previous model first so peak RAM never doubles on Android LMK.
    eng.model.reset();
    eng.tok.reset();
    eng.loaded.store(false, std::memory_order_release);
    eng.model_path.clear();

    const int eff_seq = (max_seq > 0) ? max_seq : 2048;
    const int eff_chunk = std::min(256, eff_seq);
    const ink::KvCacheType kv_type =
        (kv_q8 >= 2) ? ink::KvCacheType::Q4 : ((kv_q8 == 1) ? ink::KvCacheType::Q8 : ink::KvCacheType::F16);

    auto try_load = [&](bool enable_vk) -> std::unique_ptr<ink::GenericTransformerModel> {
        auto m = std::make_unique<ink::GenericTransformerModel>();
        m->quiet = true;
        m->kv_type = kv_type;
        m->n_threads = (threads > 0) ? threads : 0;
        m->cpu_pin = true;
        m->use_vulkan = enable_vk;
        m->load(model_path, eff_seq, eff_chunk, /*n_slots=*/1);
        return m;
    };

    try {
        const auto t0 = std::chrono::steady_clock::now();
        bool vk_req = (use_vulkan != 0);
        bool vk_fallback = false;
        std::unique_ptr<ink::GenericTransformerModel> m;

#ifdef WARPGRID_VULKAN
        if (vk_req) {
            try {
                m = try_load(true);
            } catch (const std::exception& vk_err) {
                WG_MOBILE_LOGI("Vulkan load unavailable (%s); falling back to ARM/CPU backend", vk_err.what());
                vk_fallback = true;
                m = try_load(false);
            }
        } else {
            m = try_load(false);
        }
#else
        if (vk_req) vk_fallback = true;
        m = try_load(false);
#endif
        auto tk = std::make_unique<ink::Tokenizer>();
        ink::configure_tokenizer_from_gguf(m->gguf, m->family_info, *tk, /*quiet=*/true);

        const auto t1 = std::chrono::steady_clock::now();
        eng.model = std::move(m);
        eng.tok = std::move(tk);
        eng.model_path = model_path;
        eng.metrics = MobileMetrics{};
        eng.metrics.load_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        eng.metrics.vulkan_requested = vk_req;
        eng.metrics.vulkan_fallback = vk_fallback;
        eng.loaded.store(true, std::memory_order_release);
        eng.set_error("");
        WG_MOBILE_LOGI("Loaded model '%s' (%s, backend=%s, seq=%d, kv=%s) in %.1f ms",
                       eng.model->cfg.name.c_str(), eng.model->cfg.arch.c_str(),
                       eng.model->backend_name(), eng.model->max_seq_len,
                       ink::kv_cache_type_name(eng.model->kv_type), eng.metrics.load_time_ms);
        return 0;
    } catch (const std::exception& e) {
        eng.model.reset();
        eng.tok.reset();
        eng.loaded.store(false, std::memory_order_release);
        eng.set_error(e.what());
        return -2;
    } catch (...) {
        eng.model.reset();
        eng.tok.reset();
        eng.loaded.store(false, std::memory_order_release);
        eng.set_error("unknown error in wg_mobile_load_model");
        return -2;
    }
}

WG_MOBILE_API int wg_mobile_generate(const char* prompt,
                                     int max_tokens,
                                     float temp,
                                     wg_mobile_token_cb callback,
                                     void* user_data) {
    using namespace warpgrid::mobile::detail;
    if (!prompt) {
        engine().set_error("prompt is null");
        return -1;
    }
    auto& eng = engine();
    std::lock_guard<std::mutex> lk(eng.mu);
    if (!eng.model || !eng.tok) {
        eng.set_error("no model loaded");
        return -1;
    }

    eng.cancel_flag.store(false, std::memory_order_release);
    const int limit_tokens = (max_tokens > 0) ? max_tokens : 256;

    try {
        auto& model = *eng.model;
        auto& tok = *eng.tok;
        const std::string prompt_str(prompt);

        std::vector<int32_t> ids;
        const bool looks_formatted =
            (prompt_str.rfind("<|", 0) == 0 || prompt_str.rfind("<bos>", 0) == 0 ||
             prompt_str.rfind("<start_of_turn>", 0) == 0);
        if (!looks_formatted) {
            json::Value req;
            req["messages"].type = json::Value::Array;
            json::Value m;
            m["role"] = json::Value{json::Value::String, false, 0, "user"};
            m["content"] = json::Value{json::Value::String, false, 0, prompt_str};
            req["messages"].arr.push_back(std::move(m));
            ids = tok.encode_chat(req);
        }
        if (ids.empty()) {
            ids = tok.encode(prompt_str, /*allow_special=*/true);
        }
        if (ids.empty()) {
            ids.push_back(tok.bos_id >= 0 ? tok.bos_id : 0);
        }

        if ((int)ids.size() >= model.max_seq_len) {
            eng.set_error("prompt token count exceeds max_seq_len");
            return -2;
        }

        model.reset_cache(0);
        std::mt19937 rng(static_cast<uint32_t>(
            std::chrono::steady_clock::now().time_since_epoch().count() ^ 0x9e3779b9u));
        std::vector<float> logits;

        const auto t_start = std::chrono::steady_clock::now();
        int32_t next_tok = 0;
        const int prompt_len = static_cast<int>(ids.size());
        bool cancelled = false;

        for (int p = 0; p < prompt_len;) {
            if (eng.cancel_flag.load(std::memory_order_acquire)) {
                cancelled = true;
                break;
            }
            const int n = std::min(model.max_batch_tokens, prompt_len - p);
            const bool is_last_chunk = (p + n >= prompt_len);
            if (is_last_chunk && temp > 0.0f) {
                model.forward_logits(ids.data() + p, n, p, logits, 0);
                next_tok = ink::sample_token(logits, temp, /*top_p=*/0.95f, rng, 0.0f, -1, 0.0f, /*top_k=*/40);
            } else {
                next_tok = model.forward_and_greedy(ids.data() + p, n, p, 0);
            }
            p += n;
        }
        const auto t_prefill = std::chrono::steady_clock::now();

        Utf8StreamBuffer utf8;
        int generated = 0;
        int pos = prompt_len;

        auto emit_token = [&](int32_t tid) -> bool {
            if (callback == nullptr) return true;
            std::string piece = tok.decode_token(tid, /*skip_special=*/true);
            std::string ready = utf8.push(piece);
            if (!ready.empty()) {
                if (callback(ready.c_str(), user_data) != 0) {
                    cancelled = true;
                    return false;
                }
            }
            return true;
        };

        if (!cancelled && !tok.is_stop_token(next_tok)) {
            generated = 1;
            emit_token(next_tok);
            while (!cancelled && generated < limit_tokens && pos < model.max_seq_len) {
                if (eng.cancel_flag.load(std::memory_order_acquire)) {
                    cancelled = true;
                    break;
                }
                if (temp > 0.0f) {
                    model.forward_logits(&next_tok, 1, pos++, logits, 0);
                    next_tok = ink::sample_token(logits, temp, /*top_p=*/0.95f, rng, 0.0f, -1, 0.0f, /*top_k=*/40);
                } else {
                    next_tok = model.forward_and_greedy(&next_tok, 1, pos++, 0);
                }
                if (tok.is_stop_token(next_tok)) break;
                ++generated;
                if (!emit_token(next_tok)) break;
            }
            if (!cancelled && callback != nullptr) {
                std::string tail = utf8.flush();
                if (!tail.empty()) {
                    (void)callback(tail.c_str(), user_data);
                }
            }
        }

        const auto t_end = std::chrono::steady_clock::now();
        const double prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t_start).count();
        const double decode_ms = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
        const int decode_steps = std::max(0, generated - 1);

        eng.metrics.last_prompt_tokens = prompt_len;
        eng.metrics.last_generated_tokens = generated;
        eng.metrics.last_prefill_ms = prefill_ms;
        eng.metrics.last_decode_ms = decode_ms;
        eng.metrics.last_ttft_ms = prefill_ms;
        eng.metrics.last_prefill_tps = (prefill_ms > 1e-6) ? ((double)prompt_len * 1000.0 / prefill_ms) : 0.0;
        eng.metrics.last_decode_tps = (decode_steps > 0 && decode_ms > 1e-6) ? ((double)decode_steps * 1000.0 / decode_ms) : 0.0;
        eng.metrics.last_cancelled = cancelled;
        eng.metrics.total_requests += 1;
        eng.metrics.total_generated_tokens += static_cast<uint64_t>(generated);
        eng.set_error("");
        return generated;
    } catch (const std::exception& e) {
        eng.set_error(e.what());
        return -3;
    } catch (...) {
        eng.set_error("unknown error in wg_mobile_generate");
        return -3;
    }
}

WG_MOBILE_API void wg_mobile_cancel(void) {
    warpgrid::mobile::detail::engine().cancel_flag.store(true, std::memory_order_release);
}

WG_MOBILE_API void wg_mobile_unload(void) {
    auto& eng = warpgrid::mobile::detail::engine();
    eng.cancel_flag.store(true, std::memory_order_release);
    std::lock_guard<std::mutex> lk(eng.mu);
    eng.model.reset();
    eng.tok.reset();
    eng.model_path.clear();
    eng.loaded.store(false, std::memory_order_release);
    eng.set_error("");
}

WG_MOBILE_API int wg_mobile_is_loaded(void) {
    return warpgrid::mobile::detail::engine().loaded.load(std::memory_order_acquire) ? 1 : 0;
}

WG_MOBILE_API const char* wg_mobile_hw_info_json(void) {
    auto& eng = warpgrid::mobile::detail::engine();
    std::string j = eng.build_hw_info_json();
    std::lock_guard<std::mutex> lk(eng.str_mu);
    eng.hw_info_cache = std::move(j);
    return eng.hw_info_cache.c_str();
}

WG_MOBILE_API const char* wg_mobile_metrics_json(void) {
    auto& eng = warpgrid::mobile::detail::engine();
    std::string j;
    {
        std::lock_guard<std::mutex> lk(eng.mu);
        j = eng.build_metrics_json_unlocked();
    }
    std::lock_guard<std::mutex> slk(eng.str_mu);
    eng.metrics_cache = std::move(j);
    return eng.metrics_cache.c_str();
}

WG_MOBILE_API const char* wg_mobile_last_error(void) {
    auto& eng = warpgrid::mobile::detail::engine();
    std::lock_guard<std::mutex> lk(eng.str_mu);
    return eng.last_error.c_str();
}

}  // extern "C"

#endif  // defined(__cplusplus) && defined(WARPGRID_MOBILE_API_IMPLEMENTATION)
