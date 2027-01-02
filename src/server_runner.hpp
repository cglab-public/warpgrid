#pragma once
#include "http_server_common.hpp"
#include "loop_guard.hpp"
#include "pap_ace.hpp"
#include "prefill_scout.hpp"
#include "reap_profile.hpp"
#include "stress_guard.hpp"
#include <algorithm>
#include <cstdio>
#include <string>
#include <type_traits>
#include <utility>

namespace ink {

enum class DispatchBackend {
    Cpu,
    Cuda,
    Rocm,
    Metal,
};

inline constexpr DispatchBackend active_dispatch_backend() {
#if defined(WARPGRID_NO_CUDA)
    return DispatchBackend::Cpu;
#elif defined(WARPGRID_METAL)
    return DispatchBackend::Metal;
#elif defined(WARPGRID_ROCM)
    return DispatchBackend::Rocm;
#else
    return DispatchBackend::Cuda;
#endif
}

struct NemoChonkDispatchOptions {
    int prefill_chunk = 2048;
    int slots = 1;
    int draft_k = 0;
    std::string dflash2_dir;
    std::string mtp_model_dir;
    std::string rank_cache_dir;
};

inline NemoChonkDispatchOptions resolve_nemochonk_dispatch(
    DispatchBackend backend,
    int requested_chunk,
    bool max_chunk_explicit,
    int requested_slots,
    bool max_slots_explicit,
    bool bench_mode,
    int requested_draft_k,
    const std::string& dflash2_dir,
    bool is_dflash2_dir,
    const std::string& eagle3_path,
    bool mtp_tree,
    const std::string& rank_cache_dir) {
    NemoChonkDispatchOptions out;
    const int default_chunk = (backend == DispatchBackend::Metal) ? 1024 : 2048;
    out.prefill_chunk = max_chunk_explicit ? requested_chunk : default_chunk;
    out.slots = (bench_mode && !max_slots_explicit) ? 1 : requested_slots;
    out.draft_k = (requested_draft_k > 0)
        ? requested_draft_k
        : ((!dflash2_dir.empty() || !eagle3_path.empty() || mtp_tree) ? 3 : 0);
    if (backend != DispatchBackend::Rocm) {
        out.rank_cache_dir = rank_cache_dir;
    }
    if (!dflash2_dir.empty()) {
        if (backend == DispatchBackend::Cuda && !is_dflash2_dir) {
            out.mtp_model_dir = dflash2_dir;
        } else {
            out.dflash2_dir = dflash2_dir;
        }
    }
    return out;
}

struct MuseGlimmerDispatchOptions {
    int prefill_chunk = 2048;
    int draft_k = 0;
    bool use_cuda_graph = false;
    bool use_hip_graph = false;
};

inline MuseGlimmerDispatchOptions resolve_muse_glimmer_dispatch(
    DispatchBackend backend,
    int requested_chunk,
    bool max_chunk_explicit,
    bool bench_mode,
    int bench_prefill,
    int requested_draft_k,
    const std::string& dflash2_dir,
    bool spec_ngram,
    bool no_graph,
    int max_draft_tokens) {
    MuseGlimmerDispatchOptions out;
    const int default_chunk = (backend == DispatchBackend::Rocm) ? 4096 : 2048;
    out.prefill_chunk = max_chunk_explicit ? requested_chunk : default_chunk;
    if (backend == DispatchBackend::Rocm) {
        out.use_hip_graph = !no_graph;
    } else if (backend == DispatchBackend::Cuda) {
        out.use_cuda_graph = !no_graph;
    }
    if (backend == DispatchBackend::Metal) {
        const int max_server_k = !dflash2_dir.empty() ? (max_draft_tokens - 1) : 7;
        const int default_k = !dflash2_dir.empty()
            ? (bench_mode ? 15 : max_server_k)
            : (spec_ngram ? 5 : 0);
        out.draft_k = (requested_draft_k > 0) ? requested_draft_k : default_k;
        if (!bench_mode && bench_prefill == 0 && out.draft_k > max_server_k) {
            out.draft_k = max_server_k;
        }
    } else {
        out.draft_k = (requested_draft_k > 0)
            ? requested_draft_k
            : (!dflash2_dir.empty() ? 3 : (spec_ngram ? 5 : 0));
    }
    return out;
}

struct ServerLaunchConfig {
    std::string served_name;
    bool served_name_explicit = false;
    std::string model_dir;
    std::string bind_host = "127.0.0.1";
    int port = 8080;
    std::string otlp_endpoint;
    std::string api_key;
    float default_temp = 0.0f;
    float default_top_p = 1.0f;
    bool verbose = false;
    bool loop_stop = false;
    int default_thinking_budget = -1;
    float default_min_p = 0.0f;
    float default_dry_multiplier = 0.0f;
    float default_dry_base = 1.75f;
    int default_dry_allowed_length = 2;
    int default_dry_penalty_last_n = 256;
    bool dashboard = true;
    std::string dashboard_cors_origin;
    LoopAction loop_action = LoopAction::Stop;
    bool loop_nudge = false;
    int loop_tool_threshold = 3;
    int default_top_k = 0;
    int default_reserve_answer_tokens = 256;
    int drain_timeout_ms = kDefaultDrainTimeoutMs;
    PrefillScoutConfig scout_cfg;
    PapAceConfig pap_ace_cfg;
    StressGuardConfig stress_guard_cfg;

    void apply_sampling_defaults(
        bool temp_explicit, float model_temp,
        bool top_p_explicit, float model_top_p,
        bool top_k_explicit = true, int model_top_k = 0) {
        if (!temp_explicit) default_temp = model_temp;
        if (!top_p_explicit) default_top_p = model_top_p;
        if (!top_k_explicit) default_top_k = model_top_k;
    }
};

template <typename ServerT, typename ModelT, typename TokenizerT, typename ConfigureFn>
inline void run_openai_server(
    ModelT& model,
    TokenizerT& tok,
    const ServerLaunchConfig& cfg,
    ConfigureFn&& configure) {
    ServerT server(
        model, tok, cfg.served_name, cfg.port, cfg.otlp_endpoint, cfg.api_key,
        cfg.default_temp, cfg.default_top_p, cfg.verbose, cfg.loop_stop,
        cfg.default_thinking_budget, cfg.default_min_p, cfg.default_dry_multiplier,
        cfg.default_dry_base, cfg.default_dry_allowed_length, cfg.default_dry_penalty_last_n,
        cfg.dashboard, cfg.dashboard_cors_origin, cfg.loop_action, cfg.loop_nudge,
        cfg.loop_tool_threshold, cfg.default_top_k, cfg.default_reserve_answer_tokens);
    server.set_bind_host(cfg.bind_host);
    if constexpr (requires(ServerT& s, int ms) { s.set_drain_timeout_ms(ms); }) {
        server.set_drain_timeout_ms(cfg.drain_timeout_ms);
    }
    server.set_model_display_name(resolve_dashboard_model_name(
        cfg.served_name, cfg.served_name_explicit, cfg.model_dir));
    server.set_prefill_scout(cfg.scout_cfg);
    if constexpr (requires(ServerT& s, const PapAceConfig& c) { s.set_pap_ace(c); }) {
        server.set_pap_ace(cfg.pap_ace_cfg);
    }
    if constexpr (requires(ServerT& s, const StressGuardConfig& c) { s.set_stress_guard(c); }) {
        server.set_stress_guard(cfg.stress_guard_cfg);
    }
    configure(server);
    if constexpr (std::is_base_of_v<HttpServerBase, ServerT>) {
        SignalShutdownGuard sig_guard(server);
        server.run();
    } else {
        server.run();
    }
}

template <typename ServerT, typename ModelT, typename TokenizerT>
inline void run_openai_server(
    ModelT& model,
    TokenizerT& tok,
    const ServerLaunchConfig& cfg) {
    run_openai_server<ServerT>(model, tok, cfg, [](ServerT&) {});
}

template <typename ModelT>
inline void maybe_write_reap_profile(ModelT& model, const std::string& reap_profile_out) {
    if (!reap_profile_out.empty() && model.supports_reap_profile()) {
        std::string tsv = model.dump_reap_profile_tsv(false);
        if (write_reap_tsv_file(reap_profile_out, tsv)) {
            fprintf(stderr, "[warpgrid] wrote REAP profile to %s\n", reap_profile_out.c_str());
        } else {
            fprintf(stderr, "[warpgrid] warning: failed to write REAP profile to %s\n", reap_profile_out.c_str());
        }
    }
}

}
