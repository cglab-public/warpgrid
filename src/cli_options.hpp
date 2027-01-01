#pragma once
#include <cstddef>
#include <span>
#include <string>
#include <string_view>

namespace ink {

enum class CliOptionKind {
    Unknown,
    Value,
    Bool,
    RepeatableValue,
};

struct CliOptionDescriptor {
    std::string_view name;
    CliOptionKind kind;
    bool allow_in_toml;
    std::string_view canonical_name = {};
    std::string_view negated_pair = {};
    std::string_view short_flag = {};
};

inline constexpr CliOptionDescriptor kCliOptionDescriptors[] = {
    {"config", CliOptionKind::Value, false},
    {"print-config", CliOptionKind::Bool, false},
    {"config-check", CliOptionKind::Bool, false, "print-config"},
    {"list-recipes", CliOptionKind::Bool, false},
    {"help", CliOptionKind::Bool, false, {}, {}, "-h"},
    {"version", CliOptionKind::Bool, false, {}, {}, "-V"},

    {"model", CliOptionKind::Value, true},
    {"recipe", CliOptionKind::Value, true},
    {"mmproj", CliOptionKind::Value, true},
    {"chat-template-file", CliOptionKind::Value, true},
    {"served-model-name", CliOptionKind::Value, true},
    {"host", CliOptionKind::Value, true},
    {"port", CliOptionKind::Value, true},
    {"drain-timeout-ms", CliOptionKind::Value, true},
    {"max-seq-len", CliOptionKind::Value, true},
    {"max-seq", CliOptionKind::Value, true, "max-seq-len"},
    {"max-chunk", CliOptionKind::Value, true},
    {"max-slots", CliOptionKind::Value, true},
    {"max-temp", CliOptionKind::Value, true},
    {"min-free-mem-gb", CliOptionKind::Value, true},
    {"thermal-cooldown-ms", CliOptionKind::Value, true},
    {"num-loops", CliOptionKind::Value, true},
    {"kv-cache-mode", CliOptionKind::Value, true},
    {"api-key", CliOptionKind::Value, true},
    {"api-key-file", CliOptionKind::Value, true},
    {"otlp-endpoint", CliOptionKind::Value, true},
    {"default-temp", CliOptionKind::Value, true},
    {"default-top-p", CliOptionKind::Value, true},
    {"default-top-k", CliOptionKind::Value, true},
    {"default-min-p", CliOptionKind::Value, true},
    {"dry-multiplier", CliOptionKind::Value, true},
    {"dry-base", CliOptionKind::Value, true},
    {"dry-allowed-length", CliOptionKind::Value, true},
    {"dry-penalty-last-n", CliOptionKind::Value, true},
    {"default-thinking-budget", CliOptionKind::Value, true},
    {"reserve-answer-tokens", CliOptionKind::Value, true},
    {"pap-ace-interval", CliOptionKind::Value, true},
    {"pap-ace-threshold", CliOptionKind::Value, true},
    {"pap-ace-max-probe-tokens", CliOptionKind::Value, true},
    {"loop-tool-threshold", CliOptionKind::Value, true},
    {"loop-action", CliOptionKind::Value, true},
    {"dashboard-cors-origin", CliOptionKind::Value, true},
    {"bench-tokens", CliOptionKind::Value, true},
    {"bench-prefill", CliOptionKind::Value, true},
    {"prompt", CliOptionKind::Value, true},
    {"draft-k", CliOptionKind::Value, true},
    {"draft-model", CliOptionKind::Value, true},
    {"draft-vocab-file", CliOptionKind::Value, true},
    {"draft-pca-head", CliOptionKind::Value, true},
    {"dflash2", CliOptionKind::Value, true},
    {"dspine2", CliOptionKind::Value, true},
    {"kvqsa-dir", CliOptionKind::Value, true},
    {"kvqsa-topk", CliOptionKind::Value, true},
    {"kvqsa-pin-recent", CliOptionKind::Value, true},
    {"block-sparse-block-size", CliOptionKind::Value, true},
    {"block-sparse-topk", CliOptionKind::Value, true},
    {"block-sparse-sink", CliOptionKind::Value, true},
    {"block-sparse-local", CliOptionKind::Value, true},
    {"eagle3", CliOptionKind::Value, true},
    {"mtp-draft-vocab", CliOptionKind::Value, true},
    {"dspark", CliOptionKind::Value, true},
    {"dspark-conf", CliOptionKind::Value, true},
    {"spec-pend-margin", CliOptionKind::Value, true},
    {"engram", CliOptionKind::Value, true},
    {"ple", CliOptionKind::Value, true, "engram"},
    {"router-top-p", CliOptionKind::Value, true},
    {"router-min-k", CliOptionKind::Value, true},
    {"loop-sidecar", CliOptionKind::Value, true},
    {"loop-mode", CliOptionKind::Value, true},
    {"dump-imatrix", CliOptionKind::Value, true},
    {"calib-file", CliOptionKind::Value, true},
    {"reap-profile-out", CliOptionKind::Value, true},
    {"prefill-mode", CliOptionKind::Value, true},
    {"kv-dtype", CliOptionKind::Value, true},
    {"tc-dtype", CliOptionKind::Value, true},
    {"moe-tc-dtype", CliOptionKind::Value, true},
    {"moe-tc-thresh", CliOptionKind::Value, true},
    {"moe-group-thresh", CliOptionKind::Value, true},
    {"head-screen-bits", CliOptionKind::Value, true},
    {"kv-budget-gb", CliOptionKind::Value, true},
    {"vram-budget", CliOptionKind::Value, true},
    {"ram-budget", CliOptionKind::Value, true},
    {"backend", CliOptionKind::Value, true},
    {"vulkan-device", CliOptionKind::Value, true},
    {"vulkan-devices", CliOptionKind::Value, true},
    {"vk-prefill-min-t", CliOptionKind::Value, true},
    {"cpu-threads", CliOptionKind::Value, true},
    {"decode-threads", CliOptionKind::Value, true},
    {"plugin", CliOptionKind::Value, true},
    {"plugin-config", CliOptionKind::Value, true},
    {"cpu-isa", CliOptionKind::Value, true},
    {"cpu-moe-max-m", CliOptionKind::Value, true},
    {"ssd-cache", CliOptionKind::Value, true},
    {"ssd-cache-gb", CliOptionKind::Value, true},
    {"hicache-ram-gb", CliOptionKind::Value, true},
    {"rank-cache", CliOptionKind::Value, true},
    {"rank-cache-max-gb", CliOptionKind::Value, true},
    {"cold-moe-pct", CliOptionKind::Value, true},
    {"cold-moe-cache-mb", CliOptionKind::Value, true},
    {"moe-nvme-dir", CliOptionKind::Value, true},
    {"moe-nvme-max-gb", CliOptionKind::Value, true},
    {"cache-keep-latest", CliOptionKind::Value, true},
    {"hot-experts", CliOptionKind::Value, true},
    {"export-expert-profile", CliOptionKind::Value, true},
    {"tp-size", CliOptionKind::Value, true},
    {"tp-rank", CliOptionKind::Value, true},
    {"tp-master", CliOptionKind::Value, true},
    {"seed", CliOptionKind::Value, true},
    {"seed-serve", CliOptionKind::Value, true},
    {"discover-wait-ms", CliOptionKind::Value, true},
    {"expert-peer-deadline-ms", CliOptionKind::Value, true},
    {"expert-bank-serve", CliOptionKind::Value, true},
    {"expert-bank-layers", CliOptionKind::Value, true},
    {"pp-role", CliOptionKind::Value, true},
    {"pp-layers", CliOptionKind::Value, true},
    {"pp-next", CliOptionKind::Value, true},
    {"pp-listen", CliOptionKind::Value, true},
    {"pp-timeout-ms", CliOptionKind::Value, true},
    {"pp-boot-timeout-ms", CliOptionKind::Value, true},
    {"pp-microbatches", CliOptionKind::Value, true},
    {"pp-wire-quant", CliOptionKind::Value, true},
    {"pp-hedge-peers", CliOptionKind::Value, true},
    {"pp-udp-port-offset", CliOptionKind::Value, true},
    {"ep-wire-quant", CliOptionKind::Value, true},
    {"ep-hedge-peers", CliOptionKind::Value, true},
    {"ep-udp-port-offset", CliOptionKind::Value, true},
    {"warplink-wire-quant", CliOptionKind::Value, true},
    {"warplink-hedge-peers", CliOptionKind::Value, true},
    {"warplink-udp-port-offset", CliOptionKind::Value, true},
    {"proxy-backends", CliOptionKind::Value, true},
    {"proxy-failover-timeout-ms", CliOptionKind::Value, true},
    {"proxy-health-interval-ms", CliOptionKind::Value, true},
    {"proxy-prefix-ttl-ms", CliOptionKind::Value, true},
    {"proxy-prefill-backends", CliOptionKind::Value, true},
    {"proxy-decode-backends", CliOptionKind::Value, true},
    {"proxy-drafter-backends", CliOptionKind::Value, true},
    {"proxy-prefill-min-bytes", CliOptionKind::Value, true},

    {"auto", CliOptionKind::Bool, true},
    {"auto-optimize", CliOptionKind::Bool, true, "auto"},
    {"auto-dry-run", CliOptionKind::Bool, true},
    {"bench", CliOptionKind::Bool, true},
    {"canary", CliOptionKind::Bool, true},
    {"session", CliOptionKind::Bool, true},
    {"profile", CliOptionKind::Bool, true},
    {"verbose", CliOptionKind::Bool, true, {}, {}, "-v"},
    {"no-loop-stop", CliOptionKind::Bool, true},
    {"no-loop-guard", CliOptionKind::Bool, true, "no-loop-stop"},
    {"loop-nudge", CliOptionKind::Bool, true},
    {"adaptive-spec", CliOptionKind::Bool, true},
    {"pap-ace", CliOptionKind::Bool, true},
    {"dashboard", CliOptionKind::Bool, true, {}, "no-dashboard"},
    {"no-dashboard", CliOptionKind::Bool, true, {}, "dashboard"},
    {"spec-ngram", CliOptionKind::Bool, true},
    {"spec-pend", CliOptionKind::Bool, true},
    {"dflash2-tree", CliOptionKind::Bool, true},
    {"mtp-tree", CliOptionKind::Bool, true},
    {"self-spec", CliOptionKind::Bool, true},
    {"draft-nvfp4", CliOptionKind::Bool, true},
    {"head-nvfp4", CliOptionKind::Bool, true},
    {"dense-nvfp4", CliOptionKind::Bool, true},
    {"moe-nvfp4", CliOptionKind::Bool, true},
    {"fast-fp8", CliOptionKind::Bool, true},
    {"local-kv-fp8", CliOptionKind::Bool, true, {}, "no-local-kv-fp8"},
    {"no-local-kv-fp8", CliOptionKind::Bool, true, {}, "local-kv-fp8"},
    {"kv-int4", CliOptionKind::Bool, true},
    {"kv-int2", CliOptionKind::Bool, true},
    {"kv-q8", CliOptionKind::Bool, true},
    {"block-sparse", CliOptionKind::Bool, true},
    {"prune-caches", CliOptionKind::Bool, true},
    {"head-screen", CliOptionKind::Bool, true},
    {"head-screen-offload", CliOptionKind::Bool, true},
    {"gumbo-tree", CliOptionKind::Bool, true},
    {"hybrid-cpu-miss", CliOptionKind::Bool, true},
    {"low-mem", CliOptionKind::Bool, true},
    {"no-vision", CliOptionKind::Bool, true},
    {"hybrid", CliOptionKind::Bool, true, {}, "no-hybrid"},
    {"no-hybrid", CliOptionKind::Bool, true, {}, "hybrid"},
    {"no-gemv", CliOptionKind::Bool, true},
    {"no-graph", CliOptionKind::Bool, true},
    {"no-prefix-cache", CliOptionKind::Bool, true},
    {"vulkan", CliOptionKind::Bool, true},
    {"tp-force", CliOptionKind::Bool, true},
    {"vulkan-kv-fp16", CliOptionKind::Bool, true},
    {"no-prewarm", CliOptionKind::Bool, true},
    {"cpu-pin", CliOptionKind::Bool, true, {}, "no-cpu-pin"},
    {"no-cpu-pin", CliOptionKind::Bool, true, {}, "cpu-pin"},
    {"prewarm-mmap", CliOptionKind::Bool, true},
    {"turbo-max", CliOptionKind::Bool, true},
    {"discover", CliOptionKind::Bool, true},
    {"proxy", CliOptionKind::Bool, true},
    {"proxy-prefix-dir", CliOptionKind::Bool, true},
    {"proxy-role-disagg", CliOptionKind::Bool, true},
    {"pp-local-fallback", CliOptionKind::Bool, true},
    {"pp-spec-batch", CliOptionKind::Bool, true, {}, "no-pp-spec-batch"},
    {"no-pp-spec-batch", CliOptionKind::Bool, true, {}, "pp-spec-batch"},
    {"pp-udp-fec", CliOptionKind::Bool, true},
    {"pp-ws", CliOptionKind::Bool, true},
    {"ep-udp-fec", CliOptionKind::Bool, true},
    {"ep-ws", CliOptionKind::Bool, true},
    {"warplink-udp-fec", CliOptionKind::Bool, true},
    {"warplink-ws", CliOptionKind::Bool, true},

    {"expert-peer", CliOptionKind::RepeatableValue, true},
};

constexpr std::span<const CliOptionDescriptor> cli_option_descriptors() {
    return std::span<const CliOptionDescriptor>(kCliOptionDescriptors);
}

constexpr const CliOptionDescriptor* find_cli_option(std::string_view token) {
    if (token.empty()) return nullptr;
    std::string_view stripped = token;
    if (stripped.size() >= 2 && stripped[0] == '-' && stripped[1] == '-') {
        stripped.remove_prefix(2);
    }
    for (const auto& opt : kCliOptionDescriptors) {
        if (opt.name == stripped) return &opt;
        if (!opt.short_flag.empty() && opt.short_flag == token) return &opt;
    }
    return nullptr;
}

constexpr const CliOptionDescriptor* find_toml_option(std::string_view norm_name) {
    const auto* opt = find_cli_option(norm_name);
    if (!opt || !opt->allow_in_toml) return nullptr;
    return opt;
}

constexpr std::string_view canonical_cli_option_name(std::string_view norm_name) {
    const auto* opt = find_cli_option(norm_name);
    if (opt && !opt->canonical_name.empty()) return opt->canonical_name;
    return norm_name;
}

inline bool validate_cli_option_arity(int argc, const char* const* argv, int idx, std::string& out_err) {
    out_err.clear();
    if (idx < 0 || idx >= argc || !argv || !argv[idx]) return true;
    const std::string_view tok(argv[idx]);
    const auto* opt = find_cli_option(tok);
    if (!opt) return true;
    if ((opt->kind == CliOptionKind::Value || opt->kind == CliOptionKind::RepeatableValue) && idx + 1 >= argc) {
        out_err = std::string(tok) + " requires a value";
        return false;
    }
    return true;
}

}
