#pragma once

#include "auto_optimize.hpp"
#include "json.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

namespace ink::diag {

enum class Severity {
    Ok,
    Info,
    Warning,
    Error,
};

inline const char* severity_tag(Severity s) noexcept {
    switch (s) {
        case Severity::Ok: return "OK";
        case Severity::Info: return "INFO";
        case Severity::Warning: return "WARN";
        case Severity::Error: return "ERROR";
        default: return "INFO";
    }
}

struct DiagnosticFinding {
    Severity severity = Severity::Info;
    std::string code;
    std::string title;
    std::string detail;
    std::string remediation;
};

struct DiagnosticReport {
    ink::auto_opt::HardwareProfile hw;
    ink::auto_opt::ModelProfile model;
    std::vector<DiagnosticFinding> findings;

    bool has_errors() const noexcept {
        for (const auto& f : findings) {
            if (f.severity == Severity::Error) return true;
        }
        return false;
    }

    bool has_warnings() const noexcept {
        for (const auto& f : findings) {
            if (f.severity == Severity::Warning) return true;
        }
        return false;
    }
};

inline uint64_t estimate_kv_cache_bytes(const ink::auto_opt::ModelProfile& model,
                                        const ink::auto_opt::AutoConfig& cfg) noexcept {
    const int layers = model.num_layers > 0 ? model.num_layers : 32;
    const int kv_layers = (model.arch == ink::auto_opt::ModelArch::Qwen4)
        ? std::max(1, layers / 4)
        : layers;
    const uint64_t slots = static_cast<uint64_t>(std::max(1, cfg.max_slots));
    const uint64_t seq = static_cast<uint64_t>(std::max(1024, cfg.max_seq_len));
    uint64_t bytes_per_tok_layer = (model.arch == ink::auto_opt::ModelArch::DeepSeekV41Exl3 ||
                                    model.arch == ink::auto_opt::ModelArch::DeepSeekV41Gguf)
        ? 1152ull
        : 2048ull;
    if (cfg.kv_int4) {
        bytes_per_tok_layer /= 4ull;
    } else if (cfg.kv_q8 || cfg.kv_dtype == "fp8" || cfg.kv_dtype == "q8") {
        bytes_per_tok_layer /= 2ull;
    }
    const uint64_t total_kv = slots * seq * static_cast<uint64_t>(kv_layers) * bytes_per_tok_layer;
    const uint64_t tp = static_cast<uint64_t>(std::max(1, cfg.tp_size));
    return (total_kv + tp - 1ull) / tp;
}

inline uint64_t recommended_macos_wired_limit_mb(uint64_t total_ram_bytes, uint64_t needed_bytes) noexcept {
    const uint64_t total_mb = total_ram_bytes / (1024ull * 1024ull);
    const uint64_t max_safe_mb = (total_mb * 85ull) / 100ull;
    const uint64_t needed_mb = (needed_bytes + (1024ull * 1024ull) - 1ull) / (1024ull * 1024ull);
    const uint64_t floor_mb = (total_mb * uint64_t{75}) / uint64_t{100};
    const uint64_t target_mb = std::min<uint64_t>(max_safe_mb, std::max<uint64_t>(needed_mb, floor_mb));
    return ((target_mb + 1023ull) / 1024ull) * 1024ull;
}

inline DiagnosticReport run_preflight_diagnostics(const ink::auto_opt::HardwareProfile& hw,
                                                  const ink::auto_opt::ModelProfile& model,
                                                  const ink::auto_opt::AutoConfig& cfg) {
    DiagnosticReport report;
    report.hw = hw;
    report.model = model;

    const int tp = std::max(1, cfg.tp_size);
    const uint64_t mem_per_rank = hw.effective_memory_per_rank_bytes();
    const uint64_t raw_weights_per_rank = model.weight_bytes > 0
        ? ((model.weight_bytes + static_cast<uint64_t>(tp) - 1ull) / static_cast<uint64_t>(tp))
        : 0ull;
    const int cold_pct = std::clamp(cfg.cold_moe_pct, 0, 50);
    const uint64_t weights_per_rank = (raw_weights_per_rank * static_cast<uint64_t>(100 - cold_pct)) / 100ull;
    const uint64_t est_kv_bytes = model.weight_bytes > 0 ? estimate_kv_cache_bytes(model, cfg) : 0ull;
    const uint64_t runtime_headroom = hw.unified_memory ? (8ull * ink::auto_opt::kGiB) : (3ull * ink::auto_opt::kGiB);
    const uint64_t required_bytes = weights_per_rank + est_kv_bytes + runtime_headroom;

    if (hw.backend == "metal" && hw.unified_memory && hw.os_total_ram_bytes > 0) {
        const uint64_t default_wired_bytes = (hw.os_total_ram_bytes * 66ull) / 100ull;
        const uint64_t effective_wired_bytes = hw.macos_wired_limit_mb > 0
            ? (hw.macos_wired_limit_mb * 1024ull * 1024ull)
            : default_wired_bytes;

        if (weights_per_rank > 0 && required_bytes > effective_wired_bytes) {
            const uint64_t rec_mb = recommended_macos_wired_limit_mb(hw.os_total_ram_bytes, required_bytes);
            const Severity sev = (weights_per_rank > effective_wired_bytes) ? Severity::Error : Severity::Warning;
            std::ostringstream det;
            det << "Estimated wired footprint " << ink::auto_opt::detail::format_gib(required_bytes)
                << " (weights " << ink::auto_opt::detail::format_gib(weights_per_rank)
                << " + KV " << ink::auto_opt::detail::format_gib(est_kv_bytes)
                << " + runtime headroom) exceeds macOS iogpu.wired_limit_mb ("
                << ink::auto_opt::detail::format_gib(effective_wired_bytes)
                << (hw.macos_wired_limit_mb == 0 ? ", OS default" : "") << ").";
            report.findings.push_back({
                sev,
                "MACOS_WIRED_LIMIT",
                "macOS Apple Silicon iogpu.wired_limit_mb shortfall",
                det.str(),
                "sudo sysctl iogpu.wired_limit_mb=" + std::to_string(rec_mb),
            });
        } else {
            report.findings.push_back({
                Severity::Ok,
                "MACOS_WIRED_LIMIT",
                "macOS Apple Silicon wired memory limit sufficient",
                "Wired GPU budget " + ink::auto_opt::detail::format_gib(effective_wired_bytes) +
                    " covers estimated footprint " + ink::auto_opt::detail::format_gib(required_bytes) + ".",
                {},
            });
        }
    }

    if (hw.backend == "rocm" && hw.unified_memory) {
        const uint64_t gtt_total = hw.rocm_gtt_total_bytes > 0 ? hw.rocm_gtt_total_bytes : mem_per_rank;
        const uint64_t gtt_avail = gtt_total > hw.rocm_gtt_used_bytes ? (gtt_total - hw.rocm_gtt_used_bytes) : 0ull;
        const uint64_t safe_gtt = gtt_avail > (4ull * ink::auto_opt::kGiB) ? (gtt_avail - 4ull * ink::auto_opt::kGiB) : 0ull;
        if (weights_per_rank > 0 && (weights_per_rank + est_kv_bytes > safe_gtt)) {
            const Severity sev = (weights_per_rank > gtt_avail) ? Severity::Error : Severity::Warning;
            std::ostringstream det;
            det << "ROCm UMA GTT pool (" << ink::auto_opt::detail::format_gib(gtt_avail)
                << " available of " << ink::auto_opt::detail::format_gib(gtt_total)
                << ") is tight for " << ink::auto_opt::detail::format_gib(weights_per_rank + est_kv_bytes)
                << " (weights + KV); risk of hipMallocManaged spill or GPU page faults.";
            report.findings.push_back({
                sev,
                "ROCM_UMA_GTT",
                "ROCm UMA GTT / VRAM headroom constraint",
                det.str(),
                "Set kernel param amdgpu.gttsize=<MiB> ttm.pages_limit=<pages>, or pass --kv-dtype fp8 --max-seq-len 131072",
            });
        } else {
            report.findings.push_back({
                Severity::Ok,
                "ROCM_UMA_GTT",
                "ROCm UMA GTT headroom sufficient",
                "Available GTT " + ink::auto_opt::detail::format_gib(gtt_avail) + " fits model and KV budget.",
                {},
            });
        }
    }

    if (hw.backend == "cuda" || hw.backend == "rocm") {
        if (!hw.graph_capture_supported) {
            report.findings.push_back({
                Severity::Warning,
                "GRAPH_CAPTURE_UNSUPPORTED",
                "GPU graph capture unavailable on current driver/runtime",
                "Backend " + hw.backend + " reported graph capture unsupported; full-step decode graphs will fail.",
                "Pass --no-graph or upgrade the " + hw.backend + " driver/runtime",
            });
        } else {
            report.findings.push_back({
                Severity::Ok,
                "DRIVER_GRAPH_COMPAT",
                "Driver and graph capture ready",
                "Backend " + hw.backend + (!hw.gpu_arch.empty() ? (" (" + hw.gpu_arch + ")") : "") +
                    (!hw.driver_version.empty() ? (", driver " + hw.driver_version) : "") +
                    " supports graph capture.",
                {},
            });
        }
    }

    if (weights_per_rank > 0 && mem_per_rank > 0) {
        const uint64_t usable_mem = hw.unified_memory
            ? (mem_per_rank > 14ull * ink::auto_opt::kGiB ? (mem_per_rank - 14ull * ink::auto_opt::kGiB) : (mem_per_rank * 66ull) / 100ull)
            : (mem_per_rank > 4ull * ink::auto_opt::kGiB ? (mem_per_rank - 4ull * ink::auto_opt::kGiB) : (mem_per_rank * 85ull) / 100ull);

        if (weights_per_rank > mem_per_rank) {
            if (cfg.low_mem) {
                std::ostringstream det;
                det << "Resident weight footprint (" << ink::auto_opt::detail::format_gib(weights_per_rank)
                    << ") exceeds per-rank memory (" << ink::auto_opt::detail::format_gib(mem_per_rank)
                    << "), but --low-mem streaming offload is enabled.";
                report.findings.push_back({
                    Severity::Warning,
                    "MEMORY_LOW_MEM_OFFLOAD",
                    "Running with --low-mem streaming offload",
                    det.str(),
                    "For full residency without offload overhead, use --tp-size 2 or a tighter quantization",
                });
            } else {
                std::ostringstream det;
                det << "Resident weights per rank (" << ink::auto_opt::detail::format_gib(weights_per_rank)
                    << ") exceed total per-rank memory (" << ink::auto_opt::detail::format_gib(mem_per_rank)
                    << "); guaranteed OOM at load.";
                std::string fix = cold_pct > 0
                    ? "Use --tp-size 2 across two nodes/GPUs, increase --cold-moe-pct, or select a tighter quantization"
                    : "Use --tp-size 2 across two nodes/GPUs, enable --cold-moe-pct 10, or select a tighter quantization";
                report.findings.push_back({
                    Severity::Error,
                    "MEMORY_OOM_RISK",
                    "Model weights exceed per-rank memory",
                    det.str(),
                    fix,
                });
            }
        } else if (weights_per_rank + est_kv_bytes > usable_mem) {
            std::ostringstream det;
            det << "Memory budget tight: weights " << ink::auto_opt::detail::format_gib(weights_per_rank)
                << " + KV " << ink::auto_opt::detail::format_gib(est_kv_bytes)
                << " exceeds usable headroom " << ink::auto_opt::detail::format_gib(usable_mem)
                << " (of " << ink::auto_opt::detail::format_gib(mem_per_rank) << ").";
            report.findings.push_back({
                Severity::Warning,
                "MEMORY_OOM_RISK",
                "High OOM risk under configured slots and context",
                det.str(),
                "Pass --kv-dtype fp8 (or --kv-int4), enable --cold-moe-pct 5, or lower --max-slots / --max-seq-len",
            });
        } else {
            std::ostringstream det;
            det << "Memory budget fits: weights " << ink::auto_opt::detail::format_gib(weights_per_rank)
                << " + KV " << ink::auto_opt::detail::format_gib(est_kv_bytes)
                << " <= usable " << ink::auto_opt::detail::format_gib(usable_mem)
                << " (total " << ink::auto_opt::detail::format_gib(mem_per_rank) << ").";
            report.findings.push_back({
                Severity::Ok,
                "MEMORY_FIT",
                "Model and KV cache fit within memory budget",
                det.str(),
                {},
            });
        }
    }

    if (hw.nvme_is_tmpfs && (!cfg.ssd_cache_dir.empty() || cfg.cold_moe_pct > 0)) {
        report.findings.push_back({
            Severity::Warning,
            "NVME_TMPFS",
            "Cache directory resolves to RAM-backed tmpfs",
            "Configured NVMe cache path " + hw.nvme_probe_path + " is tmpfs and will consume host RAM.",
            "Point --ssd-cache and --moe-nvme-dir to a physical NVMe mount",
        });
    }

    return report;
}

inline std::string format_diagnostic_report(const DiagnosticReport& report) {
    std::ostringstream oss;
    auto plat = ink::auto_opt::classify_hardware_platform(report.hw);
    oss << "[warpgrid-doctor] Platform: " << ink::auto_opt::hardware_platform_name(plat)
        << " (backend=" << report.hw.backend
        << ", gpu=" << (report.hw.gpu_name.empty() ? "none" : report.hw.gpu_name)
        << ", x" << report.hw.gpu_count
        << ", mem=" << ink::auto_opt::detail::format_gib(report.hw.effective_memory_per_rank_bytes())
        << (report.hw.unified_memory ? " unified" : " dedicated") << ")\n";
    if (!report.model.model_path.empty() || report.model.weight_bytes > 0) {
        oss << "[warpgrid-doctor] Model: " << ink::auto_opt::model_arch_name(report.model.arch)
            << " (" << ink::auto_opt::detail::format_gib(report.model.weight_bytes) << ")\n";
    }
    for (const auto& f : report.findings) {
        oss << "[" << severity_tag(f.severity) << "] " << f.code << ": " << f.title << "\n";
        if (!f.detail.empty()) {
            oss << "  " << f.detail << "\n";
        }
        if (!f.remediation.empty()) {
            oss << "  Fix: " << f.remediation << "\n";
        }
    }
    return oss.str();
}

inline std::string format_diagnostic_report_json(const DiagnosticReport& report) {
    auto mk_str = [](const std::string& s) {
        json::Value v;
        v.type = json::Value::String;
        v.str = s;
        return v;
    };
    auto mk_bool = [](bool b) {
        json::Value v;
        v.type = json::Value::Bool;
        v.b = b;
        return v;
    };
    auto mk_num = [](double n) {
        json::Value v;
        v.type = json::Value::Number;
        v.num = n;
        return v;
    };

    json::Value root;
    root.type = json::Value::Object;
    root["platform"] = mk_str(ink::auto_opt::hardware_platform_name(
        ink::auto_opt::classify_hardware_platform(report.hw)));
    root["backend"] = mk_str(report.hw.backend);
    root["gpu_name"] = mk_str(report.hw.gpu_name);
    root["gpu_arch"] = mk_str(report.hw.gpu_arch);
    root["gpu_count"] = mk_num(static_cast<double>(report.hw.gpu_count));
    root["unified_memory"] = mk_bool(report.hw.unified_memory);
    root["has_errors"] = mk_bool(report.has_errors());
    root["has_warnings"] = mk_bool(report.has_warnings());

    json::Value arr;
    arr.type = json::Value::Array;
    for (const auto& f : report.findings) {
        json::Value item;
        item.type = json::Value::Object;
        item["severity"] = mk_str(severity_tag(f.severity));
        item["code"] = mk_str(f.code);
        item["title"] = mk_str(f.title);
        item["detail"] = mk_str(f.detail);
        item["remediation"] = mk_str(f.remediation);
        arr.arr.push_back(std::move(item));
    }
    root["findings"] = std::move(arr);
    return json::dump(root);
}

inline std::string format_remediation_hint(const std::string& raw_error,
                                           const ink::auto_opt::HardwareProfile& hw,
                                           const ink::auto_opt::ModelProfile& model) {
    const bool is_wired = ink::auto_opt::detail::icontains(raw_error, "wired_limit") ||
                          ink::auto_opt::detail::icontains(raw_error, "kiogpu") ||
                          (hw.backend == "metal" && ink::auto_opt::detail::icontains(raw_error, "mtlbuffer"));
    if (is_wired) {
        const uint64_t total_ram = hw.os_total_ram_bytes > 0 ? hw.os_total_ram_bytes : hw.effective_memory_per_rank_bytes();
        const uint64_t needed = model.weight_bytes + (12ull * ink::auto_opt::kGiB);
        const uint64_t rec_mb = recommended_macos_wired_limit_mb(total_ram > 0 ? total_ram : (64ull * ink::auto_opt::kGiB), needed);
        return "Hint: macOS Metal wired memory limit reached. Raise it with: sudo sysctl iogpu.wired_limit_mb=" +
               std::to_string(rec_mb);
    }

    const bool is_oom = ink::auto_opt::detail::icontains(raw_error, "out of memory") ||
                        ink::auto_opt::detail::icontains(raw_error, "memoryallocation") ||
                        ink::auto_opt::detail::icontains(raw_error, "oom");
    if (is_oom) {
        std::ostringstream oss;
        oss << "Hint: Memory budget exceeded (model weights "
            << ink::auto_opt::detail::format_gib(model.weight_bytes)
            << ", rank memory " << ink::auto_opt::detail::format_gib(hw.effective_memory_per_rank_bytes())
            << "). Try --kv-dtype fp8, --cold-moe-pct 10, --tp-size 2, or --low-mem.";
        return oss.str();
    }

    const bool is_graph = ink::auto_opt::detail::icontains(raw_error, "cudagraph") ||
                          ink::auto_opt::detail::icontains(raw_error, "hipgraph") ||
                          ink::auto_opt::detail::icontains(raw_error, "graphcapture");
    if (is_graph) {
        return "Hint: GPU graph capture failed on this driver/workload. Re-run with --no-graph to fall back to eager kernel launch.";
    }

    const bool is_mtp_or_quant = ink::auto_opt::detail::icontains(raw_error, "mtp") ||
                                 ink::auto_opt::detail::icontains(raw_error, "dflash") ||
                                 ink::auto_opt::detail::icontains(raw_error, "quant_method") ||
                                 ink::auto_opt::detail::icontains(raw_error, "nvfp4");
    if (is_mtp_or_quant) {
        return "Hint: Missing or incompatible quant/MTP/drafter asset in the model directory. Verify config.json and safetensors shards, or disable drafting with --draft-k 0.";
    }

    return {};
}

}
